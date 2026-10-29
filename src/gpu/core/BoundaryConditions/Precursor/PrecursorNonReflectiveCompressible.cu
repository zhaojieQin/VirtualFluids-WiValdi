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

__global__ void PrecursorNonReflectiveCompressible_Device(
    const uint* subgridDistanceIndices, const uint numberOfBCnodes, const uint numberOfPrecursorNodes, const real omega,
    real* distributions, real* subgridDistances, const uint* neighborX, const uint* neighborY, const uint* neighborZ,
    const uint* neighbors0MM, const uint* neighbors0PM, const uint* neighbors0MP, const uint* neighbors0PP, const real* weightsY,
    const real* weightsZ, const real* vLast, const real* vNext, const real velocityX, const real velocityY,
    const real velocityZ, const real timeRatio, const real velocityRatio, const unsigned long long numberOfLBnodes,
    const bool isEvenTimestep)
{

    const uint nodeIndex = vf::cuda::get1DIndexFrom2DBlock();

    if (nodeIndex >= numberOfBCnodes)
        return;

    real vxLastInterpd, vyLastInterpd, vzLastInterpd;
    real vxNextInterpd, vyNextInterpd, vzNextInterpd;

    const uint neighbor0PP = neighbors0PP[nodeIndex];
    const real weightY = weightsY[nodeIndex];
    const real weightZ = weightsZ[nodeIndex];

    const real* vxLast = vLast;
    const real* vyLast = &vLast[numberOfPrecursorNodes];
    const real* vzLast = &vLast[2 * numberOfPrecursorNodes];

    const real* vxNext = vNext;
    const real* vyNext = &vNext[numberOfPrecursorNodes];
    const real* vzNext = &vNext[2 * numberOfPrecursorNodes];

    if (weightY == c1o1 && weightZ == c1o1) {
        vxLastInterpd = vxLast[neighbor0PP];
        vyLastInterpd = vyLast[neighbor0PP];
        vzLastInterpd = vzLast[neighbor0PP];

        vxNextInterpd = vxNext[neighbor0PP];
        vyNextInterpd = vyNext[neighbor0PP];
        vzNextInterpd = vzNext[neighbor0PP];
    } else {
        const uint neighbor0PM = neighbors0PM[nodeIndex];
        const uint neighbor0MP = neighbors0MP[nodeIndex];
        const uint neighbor0MM = neighbors0MM[nodeIndex];

        vxLastInterpd =
            ub_math::lerp2(vxLast[neighbor0MM], vxLast[neighbor0PM], vxLast[neighbor0MP], vxLast[neighbor0MM], weightY, weightZ);
        vyLastInterpd =
            ub_math::lerp2(vyLast[neighbor0MM], vyLast[neighbor0PM], vyLast[neighbor0MP], vyLast[neighbor0MM], weightY, weightZ);
        vzLastInterpd =
            ub_math::lerp2(vzLast[neighbor0MM], vzLast[neighbor0PM], vzLast[neighbor0MP], vzLast[neighbor0MM], weightY, weightZ);

        vxNextInterpd =
            ub_math::lerp2(vxNext[neighbor0MM], vxNext[neighbor0PM], vxNext[neighbor0MP], vxNext[neighbor0PP], weightY, weightZ);
        vyNextInterpd =
            ub_math::lerp2(vyNext[neighbor0MM], vyNext[neighbor0PM], vyNext[neighbor0MP], vyNext[neighbor0PP], weightY, weightZ);
        vzNextInterpd =
            ub_math::lerp2(vzNext[neighbor0MM], vzNext[neighbor0PM], vzNext[neighbor0MP], vzNext[neighbor0PP], weightY, weightZ);
    }
    
    const real vxBC = (velocityX + ub_math::lerp(vxLastInterpd, vxNextInterpd, timeRatio)) / velocityRatio;
    const real vyBC = (velocityY + ub_math::lerp(vyLastInterpd, vyNextInterpd, timeRatio)) / velocityRatio;
    const real vzBC = (velocityZ + ub_math::lerp(vzLastInterpd, vzNextInterpd, timeRatio)) / velocityRatio;

    Distributions27 populationReferences;
    getPointersToDistributions(populationReferences, distributions, numberOfLBnodes, isEvenTimestep);

    vf::gpu::ListIndices listIndices(subgridDistanceIndices[nodeIndex], neighborX, neighborY, neighborZ);

    real populations[NUMBER_Of_DIRECTIONS];
    getPostCollisionDistribution(populations, populationReferences, listIndices);

    SubgridDistances27 subgridD;
    getPointersToSubgridDistances(subgridD, subgridDistances, numberOfBCnodes);

    ////////////////////////////////////////////////////////////////////////////////
    const real drho = vf::lbm::getDensity(populations);
    const real vx1 = vf::lbm::getCompressibleVelocityX1(populations, drho);
    const real vx2 = vf::lbm::getCompressibleVelocityX2(populations, drho);
    const real vx3 = vf::lbm::getCompressibleVelocityX3(populations, drho);

    const real cu_sq = c3o2 * (vx1 * vx1 + vx2 * vx2 + vx3 * vx3) * (c1o1 + drho);
    //////////////////////////////////////////////////////////////////////////

    forEachNonRestDirection([&](auto dir) {
        const real q = (subgridD.q[dir])[nodeIndex];
        if (q < c0o1 || q > c1o1)
            return;
        const real velocityLB = vf::lbm::dir::getVelocity<dir>(vx1, vx2, vx3);
        const real velocityBC = vf::lbm::dir::getVelocity<dir>(vxBC, vyBC, vzBC);
        const real weight = getWeight<dir>();
        const real feq = getEquilibriumForBC(drho, velocityLB, cu_sq, weight);
        const size_t inverserDir = inverseDir<dir>();
        const real population = getInterpolatedDistributionForVeloWithPressureBC(
            q, populations[dir], populations[inverserDir], feq, omega, drho, velocityBC, weight);
        writeInInverseDirection<dir>(population, listIndices, populationReferences);
    });
}

} // namespace vf::gpu

//! \}
