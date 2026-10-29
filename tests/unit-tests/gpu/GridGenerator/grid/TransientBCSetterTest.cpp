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
//! \addtogroup gpu_grid_tests grid
//! \ingroup gpu_GridGenerator_tests GridGenerator
//! \{
//! \author Henry Korb
//=======================================================================================
#include "DataTypes.h"
#include "UbTuple.h"
#include "tests/testUtilities.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <basics/constants/NumericConstants.h>
#include <basics/writer/WbWriterVtkXmlImageBinary.h>
#include <filesystem>
#include <limits>

#include <TransientBCSetter/TransientBCSetter.h>
#include <memory>
#include <stdexcept>

using namespace vf::gpu;
using namespace vf::basics::constant;

TEST(VTKFile, fileNotFound)
{
    EXPECT_THROW(VTKFile file("random_file.vti"), std::runtime_error);
}

const uint nx = 10;
const uint ny = 11;
const uint nz = 12;
const uint totalSize = nx * ny * nz;
const real dx = c1o3;
const real dy = c2o1 * c1o10;
const real dz = c1o100;
const real startX = c0o1;
const real startY = c0o1;
const real startZ = c0o1;
const real endX = (nx - 1) * dx;
const real endY = (ny - 1) * dy;
const real endZ = (nz - 1) * dz;
const real cNearly1o2 = c1o2 - c1o100;

class TestVTKFile : public testing::Test
{
protected:
    std::filesystem::path directory = std::filesystem::temp_directory_path();
    std::string prefix {"test"};
    std::string testFile = (directory / (prefix + "_lev_0_ID_0_File_0.bin.vti")).string();
    std::vector<std::vector<double>> nodeData;
    std::vector<std::vector<double>> cellData;
    std::vector<std::string> cellDataNames;
    std::vector<std::string> names { "data", "data1" };
    UbTupleInt6 extent { 0, nx - 1, 0, ny - 1, 0, nz - 1 };
    UbTupleFloat3 origin { float(c0o1), float(c0o1), float(c0o1) };
    UbTupleFloat3 spacing { float(dx), float(dy), float(dz) };

    void SetUp() override
    {
        auto* writer = WbWriterVtkXmlImageBinary::getInstance();
        nodeData.resize(names.size());
        for (uint i = 0; i < totalSize; i++) {
            for (auto& data : nodeData)
                data.emplace_back(double(i));
        }
        writer->writeData(testFile, names, cellDataNames, nodeData, cellData, extent, origin, spacing, extent);
    }
};

TEST_F(TestVTKFile, readFile)
{
    VTKFile file(testFile);
    EXPECT_THAT(file.getSpacingX(), RealNear(dx,dx*real(1e-5) ));
    EXPECT_THAT(file.getSpacingY(), RealNear(dy,dy*real(1e-5) ));
    EXPECT_THAT(file.getSpacingZ(), RealNear(dz,dz*real(1e-5) ));

    EXPECT_EQ(file.getNumberOfPointsX(), nx);
    EXPECT_EQ(file.getNumberOfPointsY(), ny);
    EXPECT_EQ(file.getNumberOfPointsZ(), nz);

    EXPECT_EQ(file.getNumberOfPointsInXYPlane(), nx * ny);
    EXPECT_EQ(file.getNumberOfPointsInXZPlane(), nx * nz);
    EXPECT_EQ(file.getNumberOfPointsInYZPlane(), ny * nz);
    EXPECT_EQ(file.getNumberOfPoints(), totalSize);

    EXPECT_EQ(file.getNumberOfQuantities(), 2);
}

void testNeighbors(VTKFile& file, real coordX, real coordY, real coordZ, uint indexMMM)
{
    EXPECT_EQ(file.findNeighborMMM(coordX, coordY, coordZ), indexMMM + 0);
    EXPECT_EQ(file.findNeighborPMM(coordX, coordY, coordZ), indexMMM + 1);
    EXPECT_EQ(file.findNeighborMPM(coordX, coordY, coordZ), indexMMM + nx);
    EXPECT_EQ(file.findNeighborMMP(coordX, coordY, coordZ), indexMMM + nx * ny);
    EXPECT_EQ(file.findNeighborPPM(coordX, coordY, coordZ), indexMMM + 1 + nx);
    EXPECT_EQ(file.findNeighborPMP(coordX, coordY, coordZ), indexMMM + 1 + nx * ny);
    EXPECT_EQ(file.findNeighborMPP(coordX, coordY, coordZ), indexMMM + nx + nx * ny);
    EXPECT_EQ(file.findNeighborPPP(coordX, coordY, coordZ), indexMMM + 1 + nx + nx * ny);
}

TEST_F(TestVTKFile, findNeighbors)
{

    VTKFile file(testFile);
    EXPECT_FALSE(file.inBoundingBox(startX - dx, startY, startZ));
    EXPECT_FALSE(file.inBoundingBox(startX, startY - dy, startZ));
    EXPECT_FALSE(file.inBoundingBox(startX, startY, startZ - dz));
    EXPECT_FALSE(file.inBoundingBox(endX + dx, startY, startZ));
    EXPECT_FALSE(file.inBoundingBox(startX, endY + dy, startZ));
    EXPECT_FALSE(file.inBoundingBox(startX, startY, endZ + dz));
    EXPECT_TRUE(file.inBoundingBox(startX, startY, startZ));
    EXPECT_TRUE(file.inBoundingBox(startX - cNearly1o2 * dx, startY - cNearly1o2 * dy, startZ - cNearly1o2 * dz));
    EXPECT_TRUE(file.inBoundingBox(endX, endY, endZ));
    EXPECT_TRUE(file.inBoundingBox(endX + dx * cNearly1o2, endY + dy * cNearly1o2, endZ + dz * cNearly1o2));

    EXPECT_EQ(file.findClosestNeighbor(startX, startY, startZ), 0U);
    EXPECT_EQ(file.findClosestNeighbor(endX, endY, endZ), totalSize - 1);
    EXPECT_EQ(file.findClosestNeighbor(endX - dx * c1o3, endY - dy * c1o3, endZ - dz * c1o3), totalSize - 1);
    EXPECT_EQ(file.findClosestNeighbor(endX + dx * c1o3, endY + dy * c1o3, endZ + dz * c1o3), totalSize - 1);

    EXPECT_EQ(file.findClosestNeighbor(endX + dx * c1o2, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findClosestNeighbor(endX, endY + dy * c2o3, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findClosestNeighbor(endX, endY, endZ + dz * c1o2), INVALID_INDEX);
    EXPECT_EQ(file.findClosestNeighbor(endX + dx * c1o2, endY + dy * c1o2, endZ + dz * c1o3), INVALID_INDEX);

    EXPECT_EQ(file.findNeighborMMM(endX, endY, endZ), totalSize - 1);
    EXPECT_EQ(file.findNeighborPMM(endX, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPM(endX, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMMP(endX, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPM(endX, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPMP(endX, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPP(endX, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPP(endX, endY, endZ), INVALID_INDEX);

    EXPECT_EQ(file.findNeighborMMM(endX + cNearly1o2 * dx, endY, endZ), totalSize - 1);
    EXPECT_EQ(file.findNeighborPMM(endX + cNearly1o2 * dx, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPM(endX + cNearly1o2 * dx, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMMP(endX + cNearly1o2 * dx, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPM(endX + cNearly1o2 * dx, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPMP(endX + cNearly1o2 * dx, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPP(endX + cNearly1o2 * dx, endY, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPP(endX + cNearly1o2 * dx, endY, endZ), INVALID_INDEX);

    EXPECT_EQ(file.findNeighborMMM(endX, endY + cNearly1o2 * dy, endZ), totalSize - 1);
    EXPECT_EQ(file.findNeighborPMM(endX, endY + cNearly1o2 * dy, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPM(endX, endY + cNearly1o2 * dy, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMMP(endX, endY + cNearly1o2 * dy, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPM(endX, endY + cNearly1o2 * dy, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPMP(endX, endY + cNearly1o2 * dy, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPP(endX, endY + cNearly1o2 * dy, endZ), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPP(endX, endY + cNearly1o2 * dy, endZ), INVALID_INDEX);

    EXPECT_EQ(file.findNeighborMMM(endX, endY, endZ + cNearly1o2 * dz), totalSize - 1);
    EXPECT_EQ(file.findNeighborPMM(endX, endY, endZ + cNearly1o2 * dz), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPM(endX, endY, endZ + cNearly1o2 * dz), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMMP(endX, endY, endZ + cNearly1o2 * dz), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPM(endX, endY, endZ + cNearly1o2 * dz), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPMP(endX, endY, endZ + cNearly1o2 * dz), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborMPP(endX, endY, endZ + cNearly1o2 * dz), INVALID_INDEX);
    EXPECT_EQ(file.findNeighborPPP(endX, endY, endZ + cNearly1o2 * dz), INVALID_INDEX);

    testNeighbors(file, startX, startY, startZ, 0);
    testNeighbors(file, startX - cSmallSingle * dx, startY, startZ, 0);
    testNeighbors(file, startX, startY - cSmallSingle * dy, startZ, 0);
    testNeighbors(file, startX, startY, startZ - cSmallSingle * dz, 0);
    testNeighbors(file, startX + 9 * c1o10 * dx, startY, startZ, 0);
    testNeighbors(file, startX, startY + 9 * c1o10 * dy, startZ, 0);
    testNeighbors(file, startX, startY, startZ + 9 * c1o10 * dz, 0);
}

TEST_F(TestVTKFile, getData)
{
    VTKFile file(testFile);
    const uint nPoints = 10;
    std::vector<real> data(names.size() * nPoints);
    std::vector<uint> readIndices { 0, 1, nx, nx + 1, nx * ny, nx * ny + 1, nx + nx * ny, 1 + nx + nx * ny };
    std::vector<uint> writeIndices { 0, 1, 2, 3, 4, 5, 6, 9 };
    std::vector<real> ref(names.size() * nPoints);
    for(size_t i=0; i<names.size(); i++){
        for(size_t j=0;j<readIndices.size(); j++)
            ref[writeIndices[j] + i*nPoints] = real(readIndices[j]);
    }
    file.getData(data.data(), nPoints, readIndices, writeIndices, 0);
    EXPECT_EQ(data, ref);
}

class TestFileCollection : public TestVTKFile
{
protected:
    std::shared_ptr<FileCollection> collection;
    void SetUp() override
    {
        TestVTKFile::SetUp();

        collection = createFileCollection(directory.string(), prefix, TransientBCFileType::VTK);
    }
};
TEST_F(TestFileCollection, findFiles)
{
    EXPECT_EQ(collection->getFileType(), TransientBCFileType::VTK);
    auto collectionVTK = std::static_pointer_cast<VTKFileCollection>(collection);
    EXPECT_EQ(collectionVTK->files.size(), 1);
    EXPECT_EQ(collectionVTK->files[0].size(), 1);
}

TEST_F(TestFileCollection, fillArraysPerfectMatch)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX, endX }, coordsZ { startY, endY };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 2);
    std::vector<uint> neighbor0PP(2), neighbor0PM(2), neighbor0MP(2), neighbor0MM(2);
    reader->getNeighbors(neighbor0MM.data(), neighbor0PM.data(), neighbor0MP.data(), neighbor0PP.data());
    EXPECT_THAT(neighbor0MM, testing::Eq(std::vector<uint> { 0, 1 }));
    EXPECT_THAT(neighbor0PM, testing::Eq(std::vector<uint> { 0, 1 }));
    EXPECT_THAT(neighbor0MP, testing::Eq(std::vector<uint> { 0, 1 }));
    EXPECT_THAT(neighbor0PP, testing::Eq(std::vector<uint> { 0, 1 }));
    std::vector<real> weightY(2), weightZ(2);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealEq(c1o1));
    EXPECT_THAT(weightZ[0], RealEq(c1o1));
    EXPECT_THAT(weightY[1], RealEq(c1o1));
    EXPECT_THAT(weightZ[1], RealEq(c1o1));
}

TEST_F(TestFileCollection, fillArraysClosePerfectMatch)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX + cSmallSingle * dx, endX - cSmallSingle * dx },
        coordsZ { startY + cSmallSingle * dy, endY - cSmallSingle * dy };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 2);
    std::vector<uint> neighbor0PP(2), neighbor0PM(2), neighbor0MP(2), neighbor0MM(2);
    reader->getNeighbors(neighbor0MM.data(), neighbor0PM.data(), neighbor0MP.data(), neighbor0PP.data());
    EXPECT_THAT(neighbor0MM, testing::Eq(std::vector<uint> { 0, 1 }));
    EXPECT_THAT(neighbor0PM, testing::Eq(std::vector<uint> { 0, 1 }));
    EXPECT_THAT(neighbor0MP, testing::Eq(std::vector<uint> { 0, 1 }));
    EXPECT_THAT(neighbor0PP, testing::Eq(std::vector<uint> { 0, 1 }));
    std::vector<real> weightY(2), weightZ(2);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealEq(c1o1));
    EXPECT_THAT(weightZ[0], RealEq(c1o1));
    EXPECT_THAT(weightY[1], RealEq(c1o1));
    EXPECT_THAT(weightZ[1], RealEq(c1o1));
}

TEST_F(TestFileCollection, fillArraysNotPerfectMatch)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX + c1o2 * dx }, coordsZ { startY + c1o2 * dy };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 4);
    std::vector<uint> neighbor0MM(1), neighbor0PM(1), neighbor0MP(1), neighbor0PP(1);
    reader->getNeighbors(neighbor0MM.data(), neighbor0PM.data(), neighbor0MP.data(), neighbor0PP.data());
    EXPECT_EQ(neighbor0MM[0], 0);
    EXPECT_EQ(neighbor0PM[0], 1);
    EXPECT_EQ(neighbor0MP[0], 2);
    EXPECT_EQ(neighbor0PP[0], 3);
    std::vector<real> weightY(1), weightZ(1);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealNear(c1o2, c1o2*real(1e-5)));
    EXPECT_THAT(weightZ[0], RealNear(c1o2, c1o2*real(1e-5)));
}

TEST_F(TestFileCollection, fillArraysAsymmetricWeights)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX + c1o4 * dx }, coordsZ { startY + c3o4 * dy };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 4);

    std::vector<real> weightY(1), weightZ(1);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealNear(c1o4, c1o4 * real(1e-5)));
    EXPECT_THAT(weightZ[0], RealNear(c3o4, c3o4 * real(1e-5)));
}

TEST_F(TestFileCollection, fillArraysUpperBoundWithFractionalCoordinate)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { endX }, coordsZ { startY + c1o2 * dy };
    EXPECT_THROW(reader->fillArrays(coordsY, coordsZ), std::runtime_error);

    reader = createReaderForCollection(collection, 0, false);
    coordsY = { startX + c1o2 * dx };
    coordsZ = { endY };
    EXPECT_THROW(reader->fillArrays(coordsY, coordsZ), std::runtime_error);
}

TEST_F(TestFileCollection, fillArraysOutsideUpperBoundingBox)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { endX + (c1o2 + c1o100) * dx }, coordsZ { startY + c1o2 * dy };
    EXPECT_THROW(reader->fillArrays(coordsY, coordsZ), std::runtime_error);
}

TEST_F(TestFileCollection, fillArraysHonorsNearExactMatchTolerance)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX + real(0.009) * dx, startX + real(0.011) * dx };
    std::vector<real> coordsZ { startY, startY };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 4);

    std::vector<real> weightY(2), weightZ(2);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealEq(c1o1));
    EXPECT_THAT(weightZ[0], RealEq(c1o1));
    EXPECT_THAT(weightY[1], RealNear(real(0.011), real(1e-5)));
    EXPECT_THAT(weightZ[1], RealEq(c0o1));
}

TEST_F(TestFileCollection, fillArraysPeriodicCoordinatesWrapAcrossMultiplePeriods)
{
    auto periodicCollection = createFileCollection(directory.string(), prefix, TransientBCFileType::VTK, true, true);
    auto reader = createReaderForCollection(periodicCollection, 0, false);
    const real lengthY = dx * nx;
    const real lengthZ = dy * ny;
    std::vector<real> coordsY { startX + 2 * dx + 3 * lengthY };
    std::vector<real> coordsZ { startY + 3 * dy - 2 * lengthZ };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 1);
    std::vector<uint> neighbor0MM(1), neighbor0PM(1), neighbor0MP(1), neighbor0PP(1);
    reader->getNeighbors(neighbor0MM.data(), neighbor0PM.data(), neighbor0MP.data(), neighbor0PP.data());
    const uint expectedSourceIndex = 2 + nx * 3;
    EXPECT_EQ(neighbor0MM[0], 0U);
    EXPECT_EQ(neighbor0PM[0], 0U);
    EXPECT_EQ(neighbor0MP[0], 0U);
    EXPECT_EQ(neighbor0PP[0], 0U);

    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    reader->getNextData(data.data());
    EXPECT_THAT(data, testing::ContainerEq(std::vector<real> { real(expectedSourceIndex), real(expectedSourceIndex) }));
}

std::vector<real> getDataForAllQuantities(TransientBCInputFileReader& reader, const std::vector<real>& expectedPerQuantity)
{
    std::vector<real> data;
    for (size_t i = 0; i < reader.getNumberOfQuantities(); i++)
        data.insert(data.end(), expectedPerQuantity.begin(), expectedPerQuantity.end());
    return data;
}

TEST_F(TestFileCollection, fillArraysPeriodicYWrapsNeighborsAcrossSeam)
{
    auto periodicCollection = createFileCollection(directory.string(), prefix, TransientBCFileType::VTK, true, false);
    auto reader = createReaderForCollection(periodicCollection, 0, false);
    std::vector<real> coordsY { startX + (nx - c1o2) * dx }, coordsZ { startY + c1o2 * dy };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 4);
    std::vector<real> weightY(1), weightZ(1);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealNear(c1o2, real(1e-4)));
    EXPECT_THAT(weightZ[0], RealNear(c1o2, real(1e-4)));

    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    reader->getNextData(data.data());
    // MM, PM, MP, PP
    EXPECT_THAT(data, testing::ContainerEq(getDataForAllQuantities(*reader, { real(nx - 1), c0o1, real(2 * nx - 1), real(nx) })));
}

TEST_F(TestFileCollection, fillArraysPeriodicYWithShiftWrapsNeighborsAcrossSeam)
{
    auto periodicCollection = createFileCollection(directory.string(), prefix, TransientBCFileType::VTK, true, false);
    auto reader = createReaderForCollection(periodicCollection, 0, false);
    reader->addShift(c1o2 * dx, c0o1);
    std::vector<real> coordsY { startX }, coordsZ { startY + c1o2 * dy };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 4);

    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    reader->getNextData(data.data());
    EXPECT_THAT(data, testing::ContainerEq(getDataForAllQuantities(*reader, { real(nx - 1), c0o1, real(2 * nx - 1), real(nx) })));
}

TEST_F(TestFileCollection, fillArraysPeriodicZWrapsNeighborsAcrossSeam)
{
    auto periodicCollection = createFileCollection(directory.string(), prefix, TransientBCFileType::VTK, false, true);
    auto reader = createReaderForCollection(periodicCollection, 0, false);
    std::vector<real> coordsY { startX + c1o2 * dx }, coordsZ { startY + (ny - c1o2) * dy };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 4);

    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    reader->getNextData(data.data());
    const real lastRow = real(nx * (ny - 1));
    EXPECT_THAT(data, testing::ContainerEq(getDataForAllQuantities(*reader, { lastRow, lastRow + 1, c0o1, c1o1 })));
}

TEST_F(TestFileCollection, fillArraysPeriodicYExactMatchJustBeforeSeam)
{
    auto periodicCollection = createFileCollection(directory.string(), prefix, TransientBCFileType::VTK, true, false);
    auto reader = createReaderForCollection(periodicCollection, 0, false);
    std::vector<real> coordsY { startX + (nx - real(0.005)) * dx }, coordsZ { startY + 3 * dy };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 1);

    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    reader->getNextData(data.data());
    EXPECT_THAT(data, testing::ContainerEq(getDataForAllQuantities(*reader, { real(3 * nx) })));
}

class TestFileCollectionTwoIDs : public TestVTKFile
{
protected:
    std::string prefixTwoIDs { "testTwoIDs" };
    const double offsetID1 = 1000.0;
    std::shared_ptr<FileCollection> collection;
    void SetUp() override
    {
        auto* writer = WbWriterVtkXmlImageBinary::getInstance();
        std::vector<std::vector<double>> nodeDataID1(names.size());
        for (uint i = 0; i < totalSize; i++) {
            for (auto& data : nodeDataID1)
                data.emplace_back(double(i) + offsetID1);
        }
        nodeData.resize(names.size());
        for (uint i = 0; i < totalSize; i++) {
            for (auto& data : nodeData)
                data.emplace_back(double(i));
        }
        // ID 1 starts 0.4 grid spacings after the last point of ID 0, i.e. inside the bounding box of ID 0
        UbTupleFloat3 originID1 { float(endX + c4o10 * dx), float(c0o1), float(c0o1) };
        writer->writeData((directory / (prefixTwoIDs + "_lev_0_ID_0_File_0.bin.vti")).string(), names, cellDataNames,
                          nodeData, cellData, extent, origin, spacing, extent);
        writer->writeData((directory / (prefixTwoIDs + "_lev_0_ID_1_File_0.bin.vti")).string(), names, cellDataNames,
                          nodeDataID1, cellData, extent, originID1, spacing, extent);
        collection = createFileCollection(directory.string(), prefixTwoIDs, TransientBCFileType::VTK);
    }
};

TEST_F(TestFileCollectionTwoIDs, exactMatchInSecondIDAfterPartialMatchInFirstIDAddsPointOnce)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { endX + c4o10 * dx }, coordsZ { startY };

    reader->fillArrays(coordsY, coordsZ);
    EXPECT_EQ(reader->getNPointsRead(), 1);
    EXPECT_EQ(reader->planeNeighbors0MM.size(), 1);
    EXPECT_EQ(reader->planeNeighbors0PM.size(), 1);
    EXPECT_EQ(reader->planeNeighbors0MP.size(), 1);
    EXPECT_EQ(reader->planeNeighbors0PP.size(), 1);
    EXPECT_EQ(reader->weightsY.size(), 1);
    EXPECT_EQ(reader->weightsZ.size(), 1);

    std::vector<uint> neighbor0MM(1), neighbor0PM(1), neighbor0MP(1), neighbor0PP(1);
    reader->getNeighbors(neighbor0MM.data(), neighbor0PM.data(), neighbor0MP.data(), neighbor0PP.data());
    EXPECT_EQ(neighbor0MM[0], 0U);
    EXPECT_EQ(neighbor0PM[0], 0U);
    EXPECT_EQ(neighbor0MP[0], 0U);
    EXPECT_EQ(neighbor0PP[0], 0U);

    std::vector<real> weightY(1), weightZ(1);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealEq(c1o1));
    EXPECT_THAT(weightZ[0], RealEq(c1o1));

    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    reader->getNextData(data.data());
    EXPECT_THAT(data, testing::ContainerEq(std::vector<real> { real(offsetID1), real(offsetID1) }));
}

TEST_F(TestFileCollection, fillArraysCanBeCalledAgain)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> firstY { startX + c1o2 * dx }, firstZ { startY + c1o2 * dy };
    reader->fillArrays(firstY, firstZ);
    ASSERT_EQ(reader->getNPointsRead(), 4);

    std::vector<real> secondY { startX + 2 * dx }, secondZ { startY + 3 * dy };
    reader->fillArrays(secondY, secondZ);

    EXPECT_EQ(reader->getNPointsRead(), 1);
    std::vector<uint> neighbor0MM(1), neighbor0PM(1), neighbor0MP(1), neighbor0PP(1);
    reader->getNeighbors(neighbor0MM.data(), neighbor0PM.data(), neighbor0MP.data(), neighbor0PP.data());
    EXPECT_EQ(neighbor0MM[0], 0U);
    EXPECT_EQ(neighbor0PM[0], 0U);
    EXPECT_EQ(neighbor0MP[0], 0U);
    EXPECT_EQ(neighbor0PP[0], 0U);

    std::vector<real> weightY(1), weightZ(1);
    reader->getWeights(weightY.data(), weightZ.data());
    EXPECT_THAT(weightY[0], RealEq(c1o1));
    EXPECT_THAT(weightZ[0], RealEq(c1o1));

    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    reader->getNextData(data.data());
    const real expectedValue = real(2 + nx * 3);
    EXPECT_THAT(data, testing::ContainerEq(std::vector<real> { expectedValue, expectedValue }));
}

TEST_F(TestFileCollection, fillArraysRequiresMatchingCoordinateCounts)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX, startX + dx }, coordsZ { startY };
    EXPECT_THROW(reader->fillArrays(coordsY, coordsZ), std::invalid_argument);
}

TEST_F(TestFileCollection, fillArraysRejectsNonFiniteCoordinates)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { std::numeric_limits<real>::quiet_NaN() }, coordsZ { startY };
    EXPECT_THROW(reader->fillArrays(coordsY, coordsZ), std::runtime_error);
}

TEST_F(TestFileCollection, fillArrayMissing)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX - c1o2 * dx }, coordsZ { startY + c1o2 * dy };

    EXPECT_THROW(reader->fillArrays(coordsY, coordsZ), std::runtime_error);
}

TEST_F(TestFileCollection, getNextData)
{
    auto reader = createReaderForCollection(collection, 0, false);
    std::vector<real> coordsY { startX + c1o2 * dx }, coordsZ { startY + c1o2 * dy };
    reader->fillArrays(coordsY, coordsZ);
    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    real nextTime = reader->getNextData(data.data());
    EXPECT_THAT(data, testing::ContainerEq(std::vector<real> { c0o1, c1o1, nx, nx + 1, c0o1, c1o1, nx, nx + 1 }));
    EXPECT_EQ(nextTime, c0o1);
    nextTime = reader->getNextData(data.data());
    const uint off1 = nx * ny;
    const std::vector<real> res1 { c0o1 + off1, c1o1 + off1, nx + off1, nx + 1 + off1,
                                   c0o1 + off1, c1o1 + off1, nx + off1, nx + 1 + off1 };
    EXPECT_THAT(data, testing::ContainerEq(res1));
    EXPECT_THAT(nextTime, RealEq(dz));
    for (uint t = 0; t < nz - 2; t++)
        reader->getNextData(data.data());
    const uint off2 = nx * ny * (nz - 1);
    const std::vector<real> res2 { c0o1 + off2, c1o1 + off2, nx + off2, nx + 1 + off2,
                                   c0o1 + off2, c1o1 + off2, nx + off2, nx + 1 + off2 };
    EXPECT_THAT(data, testing::ContainerEq(res2));

    EXPECT_THROW(reader->getNextData(data.data()), std::runtime_error);
}

TEST_F(TestFileCollection, cyclicFiles)
{
    auto reader = createReaderForCollection(collection, 0, true);
    std::vector<real> coordsY { startX + c1o2 * dx }, coordsZ { startY + c1o2 * dy };
    reader->fillArrays(coordsY, coordsZ);
    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    for (uint t = 0; t < nz; t++)
        reader->getNextData(data.data());
    auto nextTime = reader->getNextData(data.data());
    EXPECT_THAT(nextTime, RealEq(nz * dz));
    EXPECT_THAT(data, testing::ContainerEq(std::vector<real> { c0o1, c1o1, nx, nx + 1, c0o1, c1o1, nx, nx + 1 }));
    nextTime = reader->getNextData(data.data());
    EXPECT_THAT(nextTime, RealEq((nz + 1) * dz));
}

TEST_F(TestVTKFile, getNextDataReturnsTimeRelativeToTimeOriginOfFirstFile)
{
    const std::string prefixWithTimeOrigin { "testTimeOrigin" };
    const real timeOrigin = 5 * dz;
    UbTupleFloat3 originWithTime { float(c0o1), float(c0o1), float(timeOrigin) };
    WbWriterVtkXmlImageBinary::getInstance()->writeData(
        (directory / (prefixWithTimeOrigin + "_lev_0_ID_0_File_0.bin.vti")).string(), names, cellDataNames, nodeData,
        cellData, extent, originWithTime, spacing, extent);
    auto collection = createFileCollection(directory.string(), prefixWithTimeOrigin, TransientBCFileType::VTK);
    auto reader = createReaderForCollection(collection, 0, true);
    std::vector<real> coordsY { startX }, coordsZ { startY };
    reader->fillArrays(coordsY, coordsZ);
    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());

    for (uint t = 0; t < 2 * nz; t++) {
        const real nextTime = reader->getNextData(data.data());
        EXPECT_THAT(nextTime, RealNear(t * dz, real(1e-5))) << "at read " << t;
    }
}

TEST_F(TestFileCollection, cyclicFilesTimeKeepsIncreasingAfterSeveralCycles)
{
    auto reader = createReaderForCollection(collection, 0, true);
    std::vector<real> coordsY { startX + c1o2 * dx }, coordsZ { startY + c1o2 * dy };
    reader->fillArrays(coordsY, coordsZ);
    std::vector<real> data(reader->getNumberOfQuantities() * reader->getNPointsRead());
    for (uint t = 0; t < 3 * nz; t++) {
        const real nextTime = reader->getNextData(data.data());
        EXPECT_THAT(nextTime, RealNear(t * dz, real(1e-5))) << "at read " << t;
    }
}