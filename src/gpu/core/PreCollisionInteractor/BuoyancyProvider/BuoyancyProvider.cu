//=======================================================================================
// ____          ____    __    ______     __________   __      __       __        __
// \    \       |    |  |  |  |   _   \  |___    ___| |  |    |  |     /  \      |  |
//  \    \      |    |  |  |  |  |_)   |     |  |     |  |    |  |    /    \     |  |
//   \    \     |    |  |  |  |   _   /      |  |     |  |    |  |   /  /\  \    |  |
//    \    \    |    |  |  |  |  | \  \      |  |     |   \__/   |  /  ____  \   |  |____
//     \    \   |    |  |__|  |__|  \__\     |__|      \________/  /__/    \__\  |_______|
//      \    \  |    |   ________________________________________________________________
//       \    \ |    |  |  ______________________________________________________________|
//        \    \|    |  |  |         __          __     __     __     ______      _______
//         \         |  |  |_____   |  |        |  |   |  |   |  |   |   _  \    /  _____)
//          \        |  |   _____|  |  |        |  |   |  |   |  |   |  | \  \   \_______
//           \       |  |  |        |  |_____   |   \_/   |   |  |   |  |_/  /    _____  |
//            \ _____|  |__|        |________|   \_______/    |__|   |______/    (_______/
//
//  This file is part of VirtualFluids. VirtualFluids is free software: you can
//  redistribute it and/or modify it under the terms of the GNU General Public
//  License as published by the Free Software Foundation, either version 3 of
//  the License, or (at your option) any later version.
//
//  VirtualFluids is distributed in the hope that it will be useful, but WITHOUT
//  ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
//  FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
//  for more details.
//
//  SPDX-License-Identifier: GPL-3.0-or-later
//  SPDX-FileCopyrightText: Copyright © VirtualFluids Project contributors, see AUTHORS.md in root folder
//
//! \author Henry Korb
//=======================================================================================
#include "BuoyancyProvider.h"

#include <algorithm>
#include <stdexcept>

#include <cub/cub.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <helper_cuda.h>

#include <basics/DataTypes.h>
#include <basics/constants/NumericConstants.h>

#include <parallel/MPICommunicator.h>

#include "gpu/cuda_helper/CudaGrid.h"
#include "gpu/cuda_helper/CudaIndexCalculation.h"

#include "gpu/core/Calculation/Calculation.h"
#include "gpu/core/Cuda/CudaMemoryManager.h"
#include "gpu/core/Cuda/CudaStreamManager.h"
#include "gpu/core/DataStructureInitializer/GridProvider.h"
#include "gpu/core/Parameter/Parameter.h"

using namespace vf::basics::constant;

namespace vf::gpu {

// Cao patch (SI4, 2026-11-08): node i belongs to plane p if referenceIndices[p] <= i < referenceIndices[p+1]
// (same segments as the cub segmented reduction). The former "index = nodeIndex + 1" moved the last node of each
// plane to the next plane and let the last node(s) walk past referenceIndices[numberOfPlanes].
constexpr uint getPlaneIndex(uint nodeIndex, const uint* referenceIndices, uint numberOfPlanes)
{
    const uint index = nodeIndex;
    const uint indicesPerLayer = referenceIndices[1] > 0 ? referenceIndices[1] : 1;
    uint valueIndex = index / indicesPerLayer;
    if (valueIndex >= numberOfPlanes)
        valueIndex = numberOfPlanes - 1;

    while (valueIndex + 1 < numberOfPlanes && index >= referenceIndices[valueIndex + 1]) {
        valueIndex++;
    }
    while (valueIndex > 0 && index < referenceIndices[valueIndex]) {
        valueIndex--;
    }
    return valueIndex;
}

constexpr real computeBuoyancyForce(real buoyancyFactor, real referenceTemperature, real temperature)
{
    return buoyancyFactor * (temperature - referenceTemperature);
}

__global__ void computeBuoyancyConstantValue(real* referenceTemperature, const real* temperature, real buoyancyFactor,
                                             real* forceZ, unsigned long long numberOfNodes)
{
    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();
    if (nodeIndex >= numberOfNodes)
        return;

    forceZ[nodeIndex] += computeBuoyancyForce(buoyancyFactor, referenceTemperature[nodeIndex], temperature[nodeIndex]);
}

__global__ void computeBuoyancyPlanarAverage(BuoyancyProviderPlanarAverage::ProfileParameters profileParameters,
                                             const real* temperature, real* referenceTemperature,
                                             const uint* numberOfNodesPerPlane, real buoyancyFactor, real* forceZ,
                                             unsigned long long numberOfNodes)
{
    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();
    if (nodeIndex >= numberOfNodes)
        return;

    const uint planeIndex = getPlaneIndex(nodeIndex, profileParameters.indicesDevice, profileParameters.numberOfPlanes);
    const real numberOfNodesInPlane = static_cast<real>(numberOfNodesPerPlane[planeIndex]);

    const real newReferenceTemperature = profileParameters.referenceTemperaturesDevice[planeIndex] / numberOfNodesInPlane;
    referenceTemperature[nodeIndex] = newReferenceTemperature;

    forceZ[nodeIndex] += computeBuoyancyForce(buoyancyFactor, newReferenceTemperature, temperature[nodeIndex]);
}

//! WiValdi patch P6: planar-average buoyancy on refined grids. The original version summed the temperature over all
//! nodes of a z layer (including interface / stopper nodes) but divided by the number of GEO_FLUID nodes only, and
//! divided by zero in layers without fluid nodes (top layers of a fine grid) -> NaN (smoke test 2026-11-12). Each level
//! also used its own (partial-domain) average. Now: level 0 sums the temperature of fluid nodes only, layers without
//! fluid nodes take the profile value of the nearest layer below, and finer levels interpolate the level-0 profile.
__global__ void maskFluidTemperatureKernel(const real* temperature, const uint* typeOfGridNode, real* masked,
                                           unsigned long long numberOfNodes)
{
    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();
    if (nodeIndex >= numberOfNodes)
        return;
    masked[nodeIndex] = typeOfGridNode[nodeIndex] == GEO_FLUID ? temperature[nodeIndex] : c0o1;
}

__global__ void meanProfileKernel(const real* sums, const uint* counts, real* meanProfile, uint numberOfPlanes)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    real last = c0o1;
    bool haveLast = false;
    for (uint k = 0; k < numberOfPlanes; k++) {
        if (counts[k] > 0) {
            last = sums[k] / static_cast<real>(counts[k]);
            haveLast = true;
            meanProfile[k] = last;
        } else {
            meanProfile[k] = haveLast ? last : c0o1;
        }
    }
    // leading layers without fluid nodes (e.g. the ground layer): take the first valid value
    uint first = 0;
    while (first < numberOfPlanes && counts[first] == 0)
        first++;
    for (uint k = 0; k < first && first < numberOfPlanes; k++)
        meanProfile[k] = meanProfile[first];
}

__global__ void buoyancyLevel0Kernel(BuoyancyProviderPlanarAverage::ProfileParameters profileParameters,
                                     const real* temperature, real* referenceTemperature, real buoyancyFactor,
                                     real* forceZ, unsigned long long numberOfNodes)
{
    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();
    if (nodeIndex >= numberOfNodes)
        return;
    const uint planeIndex = getPlaneIndex(nodeIndex, profileParameters.indicesDevice, profileParameters.numberOfPlanes);
    const real reference = profileParameters.meanProfileDevice[planeIndex];
    referenceTemperature[nodeIndex] = reference;
    forceZ[nodeIndex] += computeBuoyancyForce(buoyancyFactor, reference, temperature[nodeIndex]);
}

__global__ void buoyancyFineLevelKernel(const real* coarseMeanProfile, const real* coarsePlaneZ, uint numberOfCoarsePlanes,
                                        const real* coordinateZ, const real* temperature, real* referenceTemperature,
                                        real buoyancyFactor, real* forceZ, unsigned long long numberOfNodes)
{
    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();
    if (nodeIndex >= numberOfNodes)
        return;
    const real z = coordinateZ[nodeIndex];
    uint lo = 0, hi = numberOfCoarsePlanes - 1;
    real reference;
    if (z <= coarsePlaneZ[0]) {
        reference = coarseMeanProfile[0];
    } else if (z >= coarsePlaneZ[hi]) {
        reference = coarseMeanProfile[hi];
    } else {
        while (hi - lo > 1) {
            const uint mid = (lo + hi) / 2;
            if (coarsePlaneZ[mid] <= z) lo = mid; else hi = mid;
        }
        const real w = (z - coarsePlaneZ[lo]) / (coarsePlaneZ[hi] - coarsePlaneZ[lo]);
        reference = (c1o1 - w) * coarseMeanProfile[lo] + w * coarseMeanProfile[hi];
    }
    referenceTemperature[nodeIndex] = reference;
    forceZ[nodeIndex] += computeBuoyancyForce(buoyancyFactor, reference, temperature[nodeIndex]);
}

void findFirstIndicesInZDirection(std::vector<uint>& referenceStateIndices, std::vector<real>& referenceStateCoordsZ,
                                  const real* coordinatesZ, const unsigned long long numberOfNodes)
{
    real lastZ = coordinatesZ[1];
    referenceStateCoordsZ.push_back(lastZ);
    referenceStateIndices.push_back(c0o1);

    for (unsigned long long i = 1; i < numberOfNodes; i++) {
        const real currentZ = coordinatesZ[i];
        if (currentZ <= lastZ) continue;

        lastZ = currentZ;
        referenceStateCoordsZ.push_back(lastZ);
        referenceStateIndices.push_back(i);
    }
    referenceStateIndices.push_back(numberOfNodes);
}

std::vector<uint> countNodesPerPlane(LBMSimulationParameter* para, const uint* indices, uint numberOfPlanes)
{
    std::vector<uint> nodesPerPlane;
    nodesPerPlane.reserve(numberOfPlanes);
    for (uint plane = 0; plane < numberOfPlanes; plane++) {
        nodesPerPlane.emplace_back(std::count_if(para->typeOfGridNode + indices[plane],
                                                 para->typeOfGridNode + indices[plane + 1],
                                                 [](auto type) { return type == GEO_FLUID; }));
    }
    return nodesPerPlane;
}

void BuoyancyProviderConstantValue::interact(int level, uint /**/)
{
    auto& parD = para->getParDeviceAsReference(level);

    vf::cuda::CudaGrid grid(parD.numberofthreads, uint(parD.numberOfNodes));

    computeBuoyancyConstantValue<<<grid.grid, grid.threads>>>(parD.localReferenceTemperature, parD.concentration,
                                                              para->getScaledBuoyancyFactor(level), parD.forceZ_SP,
                                                              parD.numberOfNodes);
}

void BuoyancyProviderPlanarAverage::init()
{
    auto communicator = vf::parallel::MPICommunicator::getInstance();

    for (int level = 0; level <= para->getMaxLevel(); level++) {
        std::vector<uint> referenceStateIndices;
        std::vector<real> referenceStateCoordsZ;
        findFirstIndicesInZDirection(referenceStateIndices, referenceStateCoordsZ, para->getParH(level)->coordinateZ,
                                     para->getParH(level)->numberOfNodes);
        const uint numberOfPlanes = uint(referenceStateIndices.size()) - 1;
        if (communicator->getNumberOfProcesses() > 1) {
            std::vector<real> otherCoords;
            communicator->allGather(referenceStateCoordsZ, otherCoords);
            for (uint plane = 0; plane < numberOfPlanes; plane++) {
                for (int proc = 0; proc < communicator->getNumberOfProcesses(); proc++) {
                    if (referenceStateCoordsZ[plane] != otherCoords[proc * numberOfPlanes + plane]) {
                        throw std::runtime_error(
                            "BuoyancyProviderPlanarAverage: not all processes have planes at same z coordinates");
                    }
                }
            }
        }

        profileParameters.emplace_back(numberOfPlanes);

        cudaMemoryManager->cudaAllocBuoyancyProviderProfileParameters(this, level);
        std::copy(referenceStateIndices.begin(), referenceStateIndices.end(), profileParameters.back().indicesHost);
        cudaMemoryManager->cudaCopyBuoyancyProviderProfileParametersHtoD(this, level);

        std::vector<uint> nodesPerPlane =
            countNodesPerPlane(para->getParH(level).get(), profileParameters[level].indicesHost, numberOfPlanes);
        reductionParameters.emplace_back(numberOfPlanes);

        CubDebug(cub::DeviceSegmentedReduce::Sum(
            reductionParameters[level].temporaryMemory, reductionParameters[level].sizeOfTemporaryMemory,
            para->getParD(level)->concentration, profileParameters[level].referenceTemperaturesDevice,
            reductionParameters[level].numberOfPlanes, profileParameters[level].indicesDevice,
            profileParameters[level].indicesDevice + 1));

        cudaMemoryManager->cudaAllocBuoyancyProviderReductionParameters(this, level);

        if (communicator->getNumberOfProcesses() > 1)
            communicator->allReduceSum(nodesPerPlane);

        std::copy(nodesPerPlane.begin(), nodesPerPlane.end(), reductionParameters[level].numberOfNodesPerPlaneHost);
        cudaMemoryManager->cudaCopyBuoyancyProviderReductionParametersHtoD(this, level);

        // WiValdi patch P6
        auto& pp = profileParameters[level];
        checkCudaErrors(cudaMalloc((void**)&pp.planeCoordinatesZDevice, sizeof(real) * numberOfPlanes));
        checkCudaErrors(cudaMemcpy(pp.planeCoordinatesZDevice, referenceStateCoordsZ.data(), sizeof(real) * numberOfPlanes,
                                   cudaMemcpyHostToDevice));
        checkCudaErrors(cudaMalloc((void**)&pp.meanProfileDevice, sizeof(real) * numberOfPlanes));
        checkCudaErrors(cudaMalloc((void**)&pp.maskedTemperatureDevice, sizeof(real) * para->getParH(level)->numberOfNodes));
        if (level == 0)
            computeLevel0Profile(nullptr);
        VF_LOG_INFO("BuoyancyProviderPlanarAverage level {}: {} planes, {} with fluid nodes{}", level, numberOfPlanes,
                    std::count_if(nodesPerPlane.begin(), nodesPerPlane.end(), [](uint n) { return n > 0; }),
                    level > 0 ? " (reference profile interpolated from level 0)" : "");
    }

    streamIndex = para->getStreamManager()->registerAndLaunchStream(CudaStreamIndex::BuoyancyProvider);
}

void BuoyancyProviderPlanarAverage::computeLevel0Profile(CUstream_st* stream)
{
    auto& reductionParams = this->reductionParameters[0];
    const auto& profileParams = this->profileParameters[0];
    auto& parD = para->getParDeviceAsReference(0);
    auto communicator = vf::parallel::MPICommunicator::getInstance();
    vf::cuda::CudaGrid grid(parD.numberofthreads, uint(parD.numberOfNodes));
    maskFluidTemperatureKernel<<<grid.grid, grid.threads, 0, stream>>>(parD.concentration, parD.typeOfGridNode,
                                                                       profileParams.maskedTemperatureDevice, parD.numberOfNodes);
    cub::DeviceSegmentedReduce::Sum(reductionParams.temporaryMemory, reductionParams.sizeOfTemporaryMemory,
                                    profileParams.maskedTemperatureDevice, profileParams.referenceTemperaturesDevice,
                                    static_cast<int>(reductionParams.numberOfPlanes), profileParams.indicesDevice,
                                    profileParams.indicesDevice + 1, stream);
    if (communicator->getNumberOfProcesses() > 1) {
        cudaMemoryManager->cudaCopyBuoyancyProviderReferenceTemperaturesDtoHAsync(this, 0);
        cudaStreamSynchronize(stream);
        std::vector<real> temperatureSums(profileParams.referenceTemperaturesHost,
                                          profileParams.referenceTemperaturesHost + profileParams.numberOfPlanes);
        communicator->allReduceSum(temperatureSums);
        std::copy(temperatureSums.begin(), temperatureSums.end(), profileParams.referenceTemperaturesHost);
        cudaMemoryManager->cudaCopyBuoyancyProviderReferenceTemperaturesHtoDAsync(this, 0);
    }
    meanProfileKernel<<<1, 1, 0, stream>>>(profileParams.referenceTemperaturesDevice,
                                           reductionParams.numberOfNodesPerPlaneDevice, profileParams.meanProfileDevice,
                                           profileParams.numberOfPlanes);
    cudaStreamSynchronize(stream);
    getLastCudaError("BuoyancyProviderPlanarAverage::computeLevel0Profile failed");
}

void BuoyancyProviderPlanarAverage::interact(int level, uint /**/)
{
    // WiValdi patch P6: level 0 builds the reference profile from its fluid nodes; finer levels interpolate it
    {
        auto& parD = para->getParDeviceAsReference(level);
        auto* stream = para->getStreamManager()->getStream(CudaStreamIndex::BuoyancyProvider, streamIndex);
        vf::cuda::CudaGrid grid(parD.numberofthreads, uint(parD.numberOfNodes));
        if (level == 0) {
            computeLevel0Profile(stream);
            buoyancyLevel0Kernel<<<grid.grid, grid.threads, 0, stream>>>(
                profileParameters[0], parD.concentration, parD.localReferenceTemperature,
                para->getScaledBuoyancyFactor(level), parD.forceZ_SP, parD.numberOfNodes);
        } else {
            const auto& coarse = profileParameters[0];
            buoyancyFineLevelKernel<<<grid.grid, grid.threads, 0, stream>>>(
                coarse.meanProfileDevice, coarse.planeCoordinatesZDevice, coarse.numberOfPlanes, parD.coordinateZ,
                parD.concentration, parD.localReferenceTemperature, para->getScaledBuoyancyFactor(level), parD.forceZ_SP,
                parD.numberOfNodes);
        }
        cudaStreamSynchronize(stream);
        getLastCudaError("BuoyancyProviderPlanarAverage::interact (P6) failed");
        return;
    }

    auto& reductionParams = this->reductionParameters[level]; // must not be const
    const auto& profileParams = this->profileParameters[level];
    auto& parD = para->getParDeviceAsReference(level);
    auto communicator = vf::parallel::MPICommunicator::getInstance();

    auto* stream = para->getStreamManager()->getStream(CudaStreamIndex::BuoyancyProvider, streamIndex);
    cub::DeviceSegmentedReduce::Sum(reductionParams.temporaryMemory, reductionParams.sizeOfTemporaryMemory,
                                    parD.concentration, profileParams.referenceTemperaturesDevice,
                                    static_cast<int>(reductionParams.numberOfPlanes), profileParams.indicesDevice,
                                    profileParams.indicesDevice + 1, stream);
    if (communicator->getNumberOfProcesses() > 1) {
        cudaMemoryManager->cudaCopyBuoyancyProviderReferenceTemperaturesDtoHAsync(this, level);
        cudaStreamSynchronize(stream);

        std::vector<real> temperatureSums(profileParams.referenceTemperaturesHost,
                                          profileParams.referenceTemperaturesHost + profileParams.numberOfPlanes);
        communicator->allReduceSum(temperatureSums);
        cudaMemoryManager->cudaCopyBuoyancyProviderReferenceTemperaturesHtoDAsync(this, level);
    }
    vf::cuda::CudaGrid grid(parD.numberofthreads, uint(parD.numberOfNodes));
    computeBuoyancyPlanarAverage<<<grid.grid, grid.threads, 0, stream>>>(
        profileParameters[level], parD.concentration, parD.localReferenceTemperature,
        reductionParams.numberOfNodesPerPlaneDevice, para->getScaledBuoyancyFactor(level), parD.forceZ_SP, parD.numberOfNodes);
    cudaStreamSynchronize(stream);
    getLastCudaError("computeBuoyancyPlanarAverage kernel failed");
}

BuoyancyProviderPlanarAverage::~BuoyancyProviderPlanarAverage()
{
    for (int level = 0; level <= para->getMaxLevel(); level++) {
        cudaFree(profileParameters[level].planeCoordinatesZDevice);
        cudaFree(profileParameters[level].meanProfileDevice);
        cudaFree(profileParameters[level].maskedTemperatureDevice);
        cudaMemoryManager->cudaFreeBuoyancyProviderProfileParameters(this, level);
        cudaMemoryManager->cudaFreeBuoyancyProviderReductionParameters(this, level);
    }
}

}
