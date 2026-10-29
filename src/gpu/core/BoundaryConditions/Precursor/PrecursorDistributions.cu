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
//! \addtogroup gpu_BoundaryConditions BoundaryConditions
//! \ingroup gpu_core core
//! \{
//! \author Henry Korb, Henrik Asmuth, Martin Schoenherr
//======================================================================================
#include "Calculation/Calculation.h"
#include <basics/constants/NumericConstants.h>
#include <lbm/MacroscopicQuantities.h>
#include <lbm/constants/D3Q27.h>

#include "UbMath.h"
#include "Utilities/KernelUtilities.h"
#include "cuda_helper/CudaIndexCalculation.h"

using namespace vf::basics::constant;
using namespace vf::lbm::dir;

namespace vf::gpu
{

constexpr void getInterpolatedDistributions(real fLastInterpolated[9], real fNextInterpolated[9], const real* fLast[9],
                                            const real* fNext[9], real weightY, real weightZ, uint neighbor0MM,
                                            uint neighbor0MP, uint neighbor0PM, uint neighbor0PP)
{
    compileTimeFor<0, 9>([&](auto dir) {
        fLastInterpolated[dir] = ub_math::lerp2(fLast[dir][neighbor0MM], fLast[dir][neighbor0PM], fLast[dir][neighbor0MP],
                                                fLast[dir][neighbor0PP], weightY, weightZ);
        fNextInterpolated[dir] = ub_math::lerp2(fNext[dir][neighbor0MM], fNext[dir][neighbor0PM], fNext[dir][neighbor0MP],
                                                fNext[dir][neighbor0PP], weightY, weightZ);
    });
}
constexpr void setDistributions(Distributions27& dist, const ListIndices& indices, real fLast[9], real fNext[9],
                                real timeRatio)
{
    dist.f[dP00][indices.kP00()] = ub_math::lerp(fLast[0], fNext[0], timeRatio);
    dist.f[dPP0][indices.kPP0()] = ub_math::lerp(fLast[1], fNext[1], timeRatio);
    dist.f[dPM0][indices.kPM0()] = ub_math::lerp(fLast[2], fNext[2], timeRatio);
    dist.f[dP0P][indices.kP0P()] = ub_math::lerp(fLast[3], fNext[3], timeRatio);
    dist.f[dP0M][indices.kP0M()] = ub_math::lerp(fLast[4], fNext[4], timeRatio);
    dist.f[dPPP][indices.kPPP()] = ub_math::lerp(fLast[5], fNext[5], timeRatio);
    dist.f[dPMP][indices.kPMP()] = ub_math::lerp(fLast[6], fNext[6], timeRatio);
    dist.f[dPPM][indices.kPPM()] = ub_math::lerp(fLast[7], fNext[7], timeRatio);
    dist.f[dPMM][indices.kPMM()] = ub_math::lerp(fLast[8], fNext[8], timeRatio);
}

__global__ void PrecursorDistributions_Device(const uint* subgridDistanceIndices, const uint numberOfBCnodes,
                                              const uint numberOfPrecursorNodes, real* distributions, const uint* neighborX,
                                              const uint* neighborY, const uint* neighborZ, const uint* neighbors0MM,
                                              const uint* neighbors0PM, const uint* neighbors0MP, const uint* neighbors0PP,
                                              const real* weightsY, const real* weightsZ, const real* fsLast,
                                              const real* fsNext, const real timeRatio,
                                              const unsigned long long numberOfLBnodes, const bool isEvenTimestep)
{
    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();

    if (nodeIndex >= numberOfBCnodes)
        return;

    const uint neighbor0PP = neighbors0PP[nodeIndex];
    const real weightY = weightsY[nodeIndex];
    const real weightZ = weightsZ[nodeIndex];

    real fLastInterpolated[9], fNextInterpolated[9];
    const real *fLast[9], *fNext[9];
    compileTimeFor<0, 9>([&](auto dir) {
        fLast[dir] = &fsLast[dir * numberOfPrecursorNodes];
        fNext[dir] = &fsNext[dir * numberOfPrecursorNodes];
    });

    if (weightY == c1o1 && weightZ == c1o1) {
        compileTimeFor<0, 9>([&](auto dir) {
            fLastInterpolated[dir] = fLast[dir][neighbor0PP];
            fNextInterpolated[dir] = fNext[dir][neighbor0PP];
        });
    } else {
        const uint neighbor0PM = neighbors0PM[nodeIndex];
        const uint neighbor0MP = neighbors0MP[nodeIndex];
        const uint neighbor0MM = neighbors0MM[nodeIndex];

        getInterpolatedDistributions(fLastInterpolated, fNextInterpolated, fLast, fNext, weightY, weightZ, neighbor0MM,
                                     neighbor0MP, neighbor0PM, neighbor0PP);
    }
    vf::gpu::ListIndices indices(subgridDistanceIndices[nodeIndex], neighborX, neighborY, neighborZ);

    Distributions27 dist;
    getPointersToDistributions(dist, distributions, numberOfLBnodes, !isEvenTimestep);
    setDistributions(dist, indices, fLastInterpolated, fNextInterpolated, timeRatio);
}

__global__ void PrecursorTemperatureDistributions_Device(
    const uint* subgridDistanceIndices, const uint numberOfBCnodes, const uint numberOfPrecursorNodes, real* distributions,
    real* temperatureDistributions, const uint* neighborX, const uint* neighborY, const uint* neighborZ,
    const uint* neighbors0MM, const uint* neighbors0PM, const uint* neighbors0MP, const uint* neighbors0PP, const real* weightsY,
    const real* weightsZ, const real* last, const real* next, const real timeRatio, const unsigned long long numberOfLBnodes,
    const bool isEvenTimestep)
{
    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();

    if (nodeIndex >= numberOfBCnodes)
        return;

    const uint neighbor0PP = neighbors0PP[nodeIndex];
    const real weightY = weightsY[nodeIndex];
    const real weightZ = weightsZ[nodeIndex];

    real fLastInterpolated[9], fNextInterpolated[9];
    real gLastInterpolated[9], gNextInterpolated[9];
    const real *fLast[9], *fNext[9], *gLast[9], *gNext[9];
    compileTimeFor<0, 9>([&](auto dir) {
        fLast[dir] = &last[dir * numberOfPrecursorNodes];
        fNext[dir] = &next[dir * numberOfPrecursorNodes];
        gLast[dir] = &last[(dir + 9) * numberOfPrecursorNodes];
        gNext[dir] = &next[(dir + 9) * numberOfPrecursorNodes];
    });

    if (weightY == c1o1 && weightZ == c1o1) {
        compileTimeFor<0, 9>([&](auto dir) {
            fLastInterpolated[dir] = fLast[dir][neighbor0PP];
            fNextInterpolated[dir] = fNext[dir][neighbor0PP];
            gLastInterpolated[dir] = gLast[dir][neighbor0PP];
            gNextInterpolated[dir] = gNext[dir][neighbor0PP];
        });
    } else {
        const uint neighbor0PM = neighbors0PM[nodeIndex];
        const uint neighbor0MP = neighbors0MP[nodeIndex];
        const uint neighbor0MM = neighbors0MM[nodeIndex];

        getInterpolatedDistributions(fLastInterpolated, fNextInterpolated, fLast, fNext, weightY, weightZ, neighbor0MM,
                                     neighbor0MP, neighbor0PM, neighbor0PP);
        getInterpolatedDistributions(gLastInterpolated, gNextInterpolated, gLast, gNext, weightY, weightZ, neighbor0MM,
                                     neighbor0MP, neighbor0PM, neighbor0PP);
    }

    const ListIndices listIndices(subgridDistanceIndices[nodeIndex], neighborX, neighborY, neighborZ);

    Distributions27 dist;
    getPointersToDistributions(dist, distributions, numberOfLBnodes, !isEvenTimestep);
    setDistributions(dist, listIndices, fLastInterpolated, fNextInterpolated, timeRatio);

    Distributions27 distTemperature;
    getPointersToDistributions(distTemperature, temperatureDistributions, numberOfLBnodes, !isEvenTimestep);
    setDistributions(distTemperature, listIndices, gLastInterpolated, gNextInterpolated, timeRatio);
}

} // namespace vf::gpu
//! \}
