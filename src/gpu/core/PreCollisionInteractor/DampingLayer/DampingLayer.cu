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
#include "Axis.h"
#include "DampingLayer.h"

#include <cmath>
#include <stdexcept>

#include <cuda.h>

#include <basics/DataTypes.h>

#include <cuda_helper/CudaIndexCalculation.h>

#include "gpu/core/Cuda/CudaMemoryManager.h"
#include "gpu/core/DataStructureInitializer/GridProvider.h"
#include "gpu/core/Parameter/Parameter.h"
#include "gpu/core/Utilities/KernelUtilities.h"

#include <lbm/MacroscopicQuantities.h>
#include <lbm/constants/D3Q27.h>
#include "gpu/cuda_helper/CudaGrid.h"

namespace vf::gpu {

__global__ void rayleighDampingLayerKernel(const real* coefficients, const real* velocity, real* force, const uint* indices,
                                           uint numberOfNodes)
{
    const uint localIndex = vf::cuda::get1DIndexFrom2DBlock();
    if (localIndex >= numberOfNodes)
        return;
    const uint globalIndex = indices[localIndex];
    force[globalIndex] -= velocity[globalIndex] * coefficients[localIndex];
}

//! lag-free implicit Rayleigh damping: velocity from the current pre-collision distributions (read exactly as the next
//! collision reads them), trapezoidal coefficient c/(1+c/2), all three components relaxed towards (uRefX, uRefY, 0).
//! K17 adds F/2 before and F/2 after collision (Geier et al. 2015), so the velocity changes by F per step and
//! (u - u_ref)^{n+1} = (1 - c/2)/(1 + c/2) (u - u_ref)^n for this force alone.
__global__ void rayleighDampingLayerImplicitKernel(const real* coefficients, real* distributions, const uint* neighborX,
                                                   const uint* neighborY, const uint* neighborZ,
                                                   unsigned long long numberOfLBnodes, bool isEvenTimestep, real uRefX,
                                                   real uRefY, real* forceX, real* forceY, real* forceZ,
                                                   const uint* indices, uint numberOfNodes)
{
    const uint localIndex = vf::cuda::get1DIndexFrom2DBlock();
    if (localIndex >= numberOfNodes)
        return;
    const uint k = indices[localIndex];

    Distributions27 dist;
    getPointersToDistributions(dist, distributions, numberOfLBnodes, isEvenTimestep);
    const ListIndices listIndices(k, neighborX, neighborY, neighborZ);
    real f[27];
    getPreCollisionDistribution(f, dist, listIndices);

    real drho, oneOverRho, vx, vy, vz;
    vf::lbm::getCompressibleMacroscopicValues(f, drho, oneOverRho, vx, vy, vz);

    const real c = coefficients[localIndex];
    const real alpha = c / (1.0f + 0.5f * c);
    forceX[k] -= alpha * (vx - uRefX);
    forceY[k] -= alpha * (vy - uRefY);
    forceZ[k] -= alpha * vz;
}

void DampingLayer::init()
{
    if (!para->getIsBodyForce()) {
        throw std::runtime_error("Rayleigh damping requires body force to be enabled");
    }
    for (int level = 0; level <= para->getMaxLevel(); level++) {
        makeDampingLayerData(level);
    }
}

void DampingLayer::makeDampingLayerData(int level)
{
    DampingLayerData& data = dampingLayerData.emplace_back();
    real* coordinate;
    std::vector<uint> indices;
    std::vector<real> dampingFactor, minimumValue;
    switch (direction) {
        case Axis::x:
            coordinate = para->getParH(level)->coordinateX;
            break;
        case Axis::y:
            coordinate = para->getParH(level)->coordinateY;
            break;
        case Axis::z:
            coordinate = para->getParH(level)->coordinateZ;
            break;
        default:
            throw std::runtime_error("Direction not implemented");
    }

    real start = startPosition, end = endPosition;
   
    for (uint index = 1; index < para->getParH(level)->numberOfNodes; index++) {
        const real coord = coordinate[index];
        if (coord < endPosition && coord > startPosition) {
            const real normalizedCoordinate = (coord - start) / (end - start);
            indices.push_back(index);
            dampingFactor.push_back(dampingFunction(normalizedCoordinate));
        }
    }

    data.numberOfNodes = static_cast<uint>(indices.size());

    cudaMemoryManager->cudaAllocDampingLayerData(this, level);
    std::copy(indices.begin(), indices.end(), data.indicesH);
    std::copy(dampingFactor.begin(), dampingFactor.end(), data.dampingCoefficientsH);
    cudaMemoryManager->cudaCopyDampingLayerDataHtoD(this, level);
}

void DampingLayer::interact(int level, uint t)
{
    auto& data = getDampingLayerData(level);
    if (data.numberOfNodes == 0)
        return;

    vf::cuda::CudaGrid grid(para->getParH(level)->numberofthreads, data.numberOfNodes);
    switch (dampingLayerType) {
        case DampingLayerType::Rayleigh:
            rayleighDampingLayerKernel<<<grid.grid, grid.threads>>>(
                data.dampingCoefficientsD, para->getParD(level)->velocityZ, para->getParD(level)->forceZ_SP, data.indicesD,
                data.numberOfNodes);
            break;
        case DampingLayerType::RayleighImplicit: {
            auto& parD = para->getParDeviceAsReference(level);
            rayleighDampingLayerImplicitKernel<<<grid.grid, grid.threads>>>(
                data.dampingCoefficientsD, parD.distributions.f[0], parD.neighborX, parD.neighborY, parD.neighborZ,
                parD.numberOfNodes, parD.isEvenTimestep, referenceVelocityX, referenceVelocityY, parD.forceX_SP,
                parD.forceY_SP, parD.forceZ_SP, data.indicesD, data.numberOfNodes);
            break;
        }
        default:
            throw std::runtime_error("DampingLayerType not implemented");
    }
}

DampingLayer::~DampingLayer()
{
    for (int level = 0; level <= para->getMaxLevel(); level++) {
        cudaMemoryManager->cudaFreeDampingLayerData(this, level);
    }
}

void DampingLayer::getTaggedFluidNodes(GridProvider* gridProvider)
{
    for (int level = 0; level <= para->getMaxLevel(); level++) {
        auto& data = getDampingLayerData(level);
        std::vector<uint> dampingIndices(data.indicesH, data.indicesH + data.numberOfNodes);
        gridProvider->tagFluidNodeIndices(dampingIndices, CollisionTemplate::WriteMacroVars, level);
    }
}

}
