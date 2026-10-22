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
//! \addtogroup AtmosphericBoundaryLayer
//! \ingroup gpu_apps
//! \{
//! \author Jean Bastin
//=======================================================================================
#ifndef ABL_UTILS_H
#define ABL_UTILS_H

#include "DataTypes.h"
#include "GbSpatialData3D.h"
#include <memory>
#include <string>

inline void readHeterogeneousPlantAreaDensityFile(const std::string& filename,
                                                  std::shared_ptr<GbSpatialData3D<real>>& plantAreaDensityMap,
                                                  real& minXForest, real& maxXForest, real& minYForest, real& maxYForest)
{
    std::ifstream file(filename, std::ios::binary | std::ios::ate);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open heterogeneous forest file: " + filename);
    }

    const size_t fileSize = file.tellg();

    if (fileSize % (4 * sizeof(float)) != 0)
        throw std::runtime_error("Invalid heterogeneous forest file: " + filename);

    const size_t nPoints = fileSize / (4 * sizeof(float));

    std::vector<float> buffer(4 * nPoints);

    file.seekg(0);
    file.read(reinterpret_cast<char*>(buffer.data()), fileSize);

    std::vector<real3> points(nPoints);
    std::vector<real> plantAreaDensity(nPoints);

    for (size_t i = 0; i < nPoints; ++i) {
        points[i] = { buffer[4 * i + 0], buffer[4 * i + 1], buffer[4 * i + 2] };

        plantAreaDensity[i] = buffer[4 * i + 3];
    }

    plantAreaDensityMap = std::make_shared<GbPointCloud3D<real>>(points, plantAreaDensity,
                                                                 GbPointCloud3D<real>::InverseDistanceWeighing::make(2));

    const auto [minX, maxX] = std::minmax_element(points.begin(), points.end(), [](auto a, auto b) { return a.x < b.x; });
    const auto [minY, maxY] = std::minmax_element(points.begin(), points.end(), [](auto a, auto b) { return a.y < b.y; });

    minXForest = minX->x;
    maxXForest = maxX->x;
    minYForest = minY->y;
    maxYForest = maxY->y;
}

#endif