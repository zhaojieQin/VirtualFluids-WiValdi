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
//! \author Martin Schoenherr
//=======================================================================================
#ifndef Precursor_Device_H
#define Precursor_Device_H

#include "Calculation/Calculation.h"

namespace vf::gpu {

__global__ void PrecursorNonReflectiveCompressible_Device(
    const uint* subgridDistanceIndices,
    uint numberOfBCnodes,
    uint numberOfPrecursorNodes,
    real omega,
    real* distributions,
    real* subgridDistances,
    const uint* neighborX,
    const uint* neighborY,
    const uint* neighborZ,
    const uint* neighbors0MM,
    const uint* neighbors0PM, 
    const uint* neighbors0MP, 
    const uint* neighbors0PP, 
    const real* weightsY,
    const real* weightsZ,
    const real* vLast,
    const real* vNext,
    real velocityX,
    real velocityY,
    real velocityZ,
    real timeRatio,
    real velocityRatio,
    unsigned long long numberOfLBnodes,
    bool isEvenTimestep);

__global__ void PrecursorDistributions_Device(
    const uint* subgridDistanceIndices,
    uint numberOfBCNodes,
    uint numberOfPrecursorNodes,
    real* distributions,
    const uint* neighborX,
    const uint* neighborY,
    const uint* neighborZ,
    const uint* neighbors0MM,
    const uint* neighbors0PM, 
    const uint* neighbors0MP, 
    const uint* neighbors0PP, 
    const real* weightsY,
    const real* weightsZ,
    const real* fsLast,
    const real* fsNext,
    real timeRatio,
    unsigned long long numberOfLBnodes,
    bool isEvenTimestep);

__global__ void PrecursorTemperatureDistributions_Device(
    const uint *subgridDistanceIndices,
    uint numberOfBCnodes,
    uint numberOfPrecursorNodes,
    real* distributions,
    real* temperatureDistributions,
    const uint* neighborX,
    const uint* neighborY,
    const uint* neighborZ,
    const uint* neighbors0MM,
    const uint* neighbors0PM, 
    const uint* neighbors0MP, 
    const uint* neighbors0PP, 
    const real* weightsY,
    const real* weightsZ,
    const real* last,
    const real* current,
    real timeRatio,
    unsigned long long numberOfLBnodes,
    bool isEvenTimestep);

}
#endif

//! \}
