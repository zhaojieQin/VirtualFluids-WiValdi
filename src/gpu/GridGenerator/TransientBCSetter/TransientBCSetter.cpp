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
//! \addtogroup gpu_TransientBCSetter TransientBCSetter
//! \ingroup gpu_GridGenerator GridGenerator
//! \{
#include "TransientBCSetter.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include <basics/constants/NumericConstants.h>
#include <logger/Logger.h>

#include "DataTypes.h"
#include "GridGenerator/grid/BoundaryConditions/BoundaryCondition.h"

using namespace vf::basics::constant;

namespace vf::gpu
{

SPtr<FileCollection> createFileCollection(const std::string& path, const std::string& prefix, TransientBCFileType type, bool periodicY, bool periodicZ)
{
    switch (type) {
        case TransientBCFileType::VTK:
            return std::make_shared<VTKFileCollection>(path, prefix, periodicY, periodicZ);
            break;
        default:
            throw std::runtime_error("createFileCollection: Unknown file type");
    }
}

SPtr<TransientBCInputFileReader> createReaderForCollection(const SPtr<FileCollection>& fileCollection, uint readLevel,
                                                           bool cycleFiles)
{
    switch (fileCollection->getFileType()) {
        case TransientBCFileType::VTK: {
            auto fileCollectionVTK = std::static_pointer_cast<VTKFileCollection>(fileCollection);
            if (readLevel >= fileCollectionVTK->files.size())
                throw std::runtime_error("createReaderForCollection: FileCollection has no files on level " +
                                         std::to_string(readLevel) + ", it only has " +
                                         std::to_string(fileCollectionVTK->files.size()) + " level(s)");
            return std::make_shared<VTKReader>(fileCollectionVTK->files[readLevel], cycleFiles, fileCollection->isPeriodicY(), fileCollection->isPeriodicZ());
        }
        default:
            throw std::runtime_error("createReaderForCollection: No reader available for this file type");
    }
}

template <typename T>
std::vector<T> readStringToVector(const std::string& s)
{
    std::vector<T> out;
    std::stringstream input(s);
    T num;
    while (input >> num) {
        out.push_back(num);
    }
    return out;
}
std::string getTag(std::ifstream& input)
{
    // find beginning of tag
    std::string tag;
    char firstChar = input.get();
    while (firstChar != '<')
        firstChar = input.get();
    tag += firstChar;
    char nextChar = input.get();
    while (nextChar != '>') {
        tag += nextChar;
        nextChar = input.get();
    }
    tag += nextChar;
    return tag;
}

std::string readElement(const std::string& line)
{
    const size_t elemStart = line.find('<') + 1;
    // size_t elemEnd = line.find("/>", elemStart);
    const size_t nameLen = line.find(' ', elemStart) - elemStart;
    return line.substr(elemStart, nameLen);
}

std::string readAttribute(const std::string& line, const std::string& attributeName)
{
    const size_t start = line.find(attributeName);
    if (start == std::string::npos)
        return "";
    const size_t attributeStart = line.find(attributeName) + attributeName.size() + 2; // add 2 for '="'
    const size_t attributeLen = line.find('\"', attributeStart) - attributeStart;
    return line.substr(attributeStart, attributeLen);
}

void VTKFile::readHeader()
{
    // TODO make this more flexible
    std::ifstream file(this->fileName, std::ios::binary);
    if (!file.is_open())
        throw std::runtime_error("Could not open file " + this->fileName);

    const std::string firstTag = getTag(file);                                // VTKFile
    const std::string vtkLine = firstTag[1] == '?' ? getTag(file) : firstTag; // ignore first line if xml version

    const uint headerSize = readAttribute(vtkLine, "header_type") == "UInt64" ? 8 : 4;

    const std::string imageData = getTag(file);
    std::vector<int> wholeExtent = readStringToVector<int>(readAttribute(imageData, "WholeExtent"));
    std::vector<real> origin = readStringToVector<real>(readAttribute(imageData, "Origin"));
    std::vector<real> spacing = readStringToVector<real>(readAttribute(imageData, "Spacing"));

    const std::string piece = getTag(file);
    std::vector<int> pieceExtent = readStringToVector<int>(readAttribute(piece, "Extent"));
    getTag(file); // PointData

    std::string dataArray = getTag(file);
    while (readElement(dataArray) == "DataArray") {
        Quantity quant = Quantity();
        quant.name = readAttribute(dataArray, "Name");
        quant.offset = std::stoi(readAttribute(dataArray, "offset"));
        if (readAttribute(dataArray, "type") != "Float64")
            throw std::runtime_error("All data arrays need to be float64");
        this->quantities.push_back(quant);
        dataArray = getTag(file);
    }
    getTag(file); // </Piece
    getTag(file); // </ImageData
    getTag(file); // AppendedData
    while (file.get() != '_') {} // go until underscore
    const int binaryDataStart = int(file.tellg()); // position right after underscore

    // Convert relative offsets (from XML) to absolute file positions.
    // Each quantity's XML offset is relative to the underscore and already accounts
    // for the headers of all preceding data blocks.
    for (auto& quantity : this->quantities) {
        quantity.offset = binaryDataStart + quantity.offset + headerSize;
    }

    this->deltaX = spacing[0];
    this->deltaY = spacing[1];
    this->deltaZ = spacing[2];

    this->nx = pieceExtent[1] - pieceExtent[0] + 1;
    this->ny = pieceExtent[3] - pieceExtent[2] + 1;
    this->nz = pieceExtent[5] - pieceExtent[4] + 1;

    this->minX = origin[0] + this->deltaX * pieceExtent[0];
    this->maxX = origin[0] + this->deltaX * pieceExtent[1];
    this->minY = origin[1] + this->deltaY * pieceExtent[2];
    this->maxY = origin[1] + this->deltaY * pieceExtent[3];
    this->minZ = origin[2] + this->deltaZ * pieceExtent[4];
    this->maxZ = origin[2] + this->deltaZ * pieceExtent[5];
    // printFileInfo();
}

std::vector<double> readData(const std::string& fileName, uint offset, uint nValues)
{
    std::vector<double> data(nValues);
    std::ifstream buf(fileName.c_str(), std::ios::binary);
    if (!buf.is_open())
        throw std::runtime_error("Could not open file " + fileName);
    buf.seekg(offset);
    if (!buf.read((char*)data.data(), sizeof(double) * nValues))
        throw std::runtime_error("Failed to read data from file " + fileName);
    buf.close();
    return data;
}

bool VTKFile::markNANs(const std::vector<uint>& readIndices) const
{
    std::vector<double> tmp = readData(this->fileName, this->quantities[0].offset, getNumberOfPoints());
    const auto firstNAN = std::find_if(readIndices.begin(), readIndices.end(), [&](auto it) { return std::isnan(tmp[it]); });

    return firstNAN != readIndices.end();
}

void VTKFile::loadFile()
{
    for (auto& quantity : this->quantities)
        quantity.values = readData(this->fileName, quantity.offset, getNumberOfPoints());
    this->loaded = true;
}

void VTKFile::unloadFile()
{
    for (auto& quantity : this->quantities)
        std::vector<double>().swap(quantity.values);
    this->loaded = false;
}

bool VTKFile::inBoundingBox(real posX, real posY, real posZ) const
{
    return inXBounds(posX) && inYBounds(posY) && inZBounds(posZ);
}
bool VTKFile::inXBounds(real posX) const
{
    return posX <= maxX + c1o2 * deltaX && posX >= minX - c1o2 * deltaX;
}
bool VTKFile::inYBounds(real posY) const
{
    return posY <= maxY + c1o2 * deltaY && posY >= minY - c1o2 * deltaY;
}
bool VTKFile::inZBounds(real posZ) const
{
    return posZ <= maxZ + c1o2 * deltaZ && posZ >= minZ - c1o2 * deltaZ;
}
uint VTKFile::findClosestNeighbor(real posX, real posY, real posZ) const
{
    return getLinearIndex(std::round((posX - minX) / deltaX), std::round((posY - minY) / deltaY),
                          std::round((posZ - minZ) / deltaZ));
}

uint VTKFile::findNeighborMMM(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX), getIdx0M0(posY), getIdx00M(posZ));
}
uint VTKFile::findNeighborMMP(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX), getIdx0M0(posY), getIdx00M(posZ) + 1);
}
uint VTKFile::findNeighborMPM(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX), getIdx0M0(posY) + 1, getIdx00M(posZ));
}
uint VTKFile::findNeighborMPP(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX), getIdx0M0(posY) + 1, getIdx00M(posZ) + 1);
}
uint VTKFile::findNeighborPMM(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX) + 1, getIdx0M0(posY), getIdx00M(posZ));
}
uint VTKFile::findNeighborPMP(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX) + 1, getIdx0M0(posY), getIdx00M(posZ) + 1);
}
uint VTKFile::findNeighborPPM(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX) + 1, getIdx0M0(posY) + 1, getIdx00M(posZ));
}
uint VTKFile::findNeighborPPP(real posX, real posY, real posZ) const
{
    return getLinearIndex(getIdxM00(posX) + 1, getIdx0M0(posY) + 1, getIdx00M(posZ) + 1);
}
uint VTKFile::getIdxX(uint linearIdx) const
{
    return linearIdx % nx;
}
uint VTKFile::getIdxY(uint linearIdx) const
{
    return (linearIdx / nx) % ny;
}
uint VTKFile::getIdxZ(uint linearIdx) const
{
    return linearIdx / (nx * ny);
}
real VTKFile::getX(uint linearIdx) const
{
    return getIdxX(linearIdx) * deltaX + minX;
}
real VTKFile::getY(uint linearIdx) const
{
    return getIdxY(linearIdx) * deltaY + minY;
}
real VTKFile::getZ(uint linearIdx) const
{
    return getIdxZ(linearIdx) * deltaZ + minZ;
}

uint getFuzzyIndex(real pos, real min, real max, real delta)
{
    const real roundOff = c1o100;
    if (pos < min - roundOff * delta)
        return INVALID_INDEX;
    if (pos > max + (c1o1 - roundOff) * delta)
        return INVALID_INDEX;
    const real idx = (pos - min) / delta;
    return idx - uint(idx) > (c1o1 - roundOff) ? uint(idx) + 1U : uint(idx);
}

uint VTKFile::getIdxM00(real posX) const
{
    return getFuzzyIndex(posX, minX, maxX, deltaX);
}
uint VTKFile::getIdx0M0(real posY) const
{
    return getFuzzyIndex(posY, minY, maxY, deltaY);
}
uint VTKFile::getIdx00M(real posZ) const
{
    return getFuzzyIndex(posZ, minZ, maxZ, deltaZ);
}

uint VTKFile::getLinearIndex(uint idxX, uint idxY, uint idxZ) const
{
    if (idxX >= nx || idxY >= ny || idxZ >= nz)
        return INVALID_INDEX;
    return idxX + nx * (idxY + ny * idxZ);
}
uint VTKFile::getNumberOfPointsInXYPlane() const
{
    return nx * ny;
}
uint VTKFile::getNumberOfPointsInYZPlane() const
{
    return ny * nz;
}
uint VTKFile::getNumberOfPointsInXZPlane() const
{
    return nx * nz;
}
uint VTKFile::getNumberOfPoints() const
{
    return nx * ny * nz;
}

void VTKFile::getData(real* data, uint numberOfNodes, const std::vector<uint>& readIndices,
                      const std::vector<uint>& writeIndices, uint offsetRead)
{
    if (!this->loaded)
        loadFile();

    const size_t nPoints = readIndices.size();

    if (writeIndices.size() != readIndices.size())
        throw std::runtime_error("Number of read and write indices must be the same");

    for (size_t j = 0; j < this->quantities.size(); j++) {
        real* quant = &data[j * numberOfNodes];
        for (size_t i = 0; i < nPoints; i++)
            quant[writeIndices[i]] = this->quantities[j].values[readIndices[i] + offsetRead];
    }
}

void VTKFile::printFileInfo()
{
    VF_LOG_INFO("file {} with \n nx {} ny {} nz {]} \n origin {} {} {}\n spacing {} {} {} ", fileName, nx, ny, nz, minX,
                minY, minZ, deltaX, deltaY, deltaZ);
    for (const auto& quantity : this->quantities) {
        VF_LOG_INFO("\t quantity {} offset {}", quantity.name, quantity.offset);
    }
}

void VTKFileCollection::findFiles()
{
    bool foundLastLevel = false;

    while (!foundLastLevel) {
        bool foundLastID = false;
        std::vector<std::vector<VTKFile>> filesOnThisLevel;
        while (!foundLastID) {
            bool foundLastPart = false;
            std::vector<VTKFile> filesWithThisId;
            while (!foundLastPart) {
                const std::string fname =
                    path + makeFileName((int)files.size(), (int)filesOnThisLevel.size(), (int)filesWithThisId.size());
                const std::ifstream f(fname);
                if (f.good())
                    filesWithThisId.emplace_back(fname);
                else
                    foundLastPart = true;
            }
            if (!filesWithThisId.empty()) {
                VF_LOG_INFO("VTKFileCollection found {} files with ID {} level {}", filesWithThisId.size(),
                            filesOnThisLevel.size(), files.size());
                filesOnThisLevel.push_back(filesWithThisId);
            } else
                foundLastID = true;
        }

        if (!filesOnThisLevel.empty())
            files.push_back(filesOnThisLevel);
        else
            foundLastLevel = true;
    }

    if (files.empty())
        throw std::runtime_error("VTKFileCollection found no files!");
}

void TransientBCInputFileReader::getNeighbors(uint* neighbors0MM, uint* neighbors0PM, uint* neighbors0MP, uint* neighbors0PP)
{
    std::copy(planeNeighbors0MM.begin(), planeNeighbors0MM.end(), neighbors0MM);
    std::copy(planeNeighbors0MP.begin(), planeNeighbors0MP.end(), neighbors0MP);
    std::copy(planeNeighbors0PM.begin(), planeNeighbors0PM.end(), neighbors0PM);
    std::copy(planeNeighbors0PP.begin(), planeNeighbors0PP.end(), neighbors0PP);
}

void TransientBCInputFileReader::getWeights(real* weightsY, real* weightsZ)
{
    std::copy(this->weightsY.begin(), this->weightsY.end(), weightsY);
    std::copy(this->weightsZ.begin(), this->weightsZ.end(), weightsZ);
}

void VTKReader::addPoint(const std::array<FileIndex, 4>& neighbors, real weightY, real weightZ, uint& globalWriteIndex)
{
    this->planeNeighbors0MM.push_back(getWriteIndex(neighbors[0].fileID, neighbors[0].linearIndex, globalWriteIndex));
    this->planeNeighbors0PM.push_back(getWriteIndex(neighbors[1].fileID, neighbors[1].linearIndex, globalWriteIndex));
    this->planeNeighbors0MP.push_back(getWriteIndex(neighbors[2].fileID, neighbors[2].linearIndex, globalWriteIndex));
    this->planeNeighbors0PP.push_back(getWriteIndex(neighbors[3].fileID, neighbors[3].linearIndex, globalWriteIndex));
    this->weightsY.push_back(weightY);
    this->weightsZ.push_back(weightZ);
}

struct AxisNeighbors
{
    uint closest, lower, upper;
    bool isExactMatch;
    real weight; //!> normalized distance to the lower neighbor
};

//! \brief find the neighbors of a position along one axis of a file
//! On periodic axes, the indices are wrapped around, e.g. the upper neighbor of the last point is the first point.
//! On non-periodic axes, indices outside of the file are INVALID_INDEX.
AxisNeighbors findAxisNeighbors(real pos, real origin, real spacing, uint numberOfPoints, bool periodic)
{
    const real roundOff = c1o100;
    const real maximumDistanceForExactMatch = c1o100;
    const real index = (pos - origin) / spacing;
    const real closest = std::round(index);
    real lower = std::floor(index);
    if (index - lower > c1o1 - roundOff)
        lower += c1o1;

    const auto toValidIndex = [&](real idx) {
        const auto size = static_cast<long long>(numberOfPoints);
        const auto signedIndex = static_cast<long long>(idx);
        if (periodic)
            return uint((signedIndex % size + size) % size);
        return (signedIndex < 0 || signedIndex >= size) ? uint(INVALID_INDEX) : uint(signedIndex);
    };
    return { toValidIndex(closest), toValidIndex(lower), toValidIndex(lower + c1o1),
             std::abs(index - closest) < maximumDistanceForExactMatch, index - lower };
}

bool VTKReader::searchAndAddPoint(real posX, real posY, uint& globalWriteIndex)
{
    // neighbors in order MM, PM, MP, PP; they are only added once all of them are found,
    // so that neighbors found in one file can be discarded if a later file contains an exact match
    std::array<FileIndex, 4> neighbors {};
    std::array<bool, 4> found {};
    real weightY {}, weightZ {};

    for (size_t fileID = 0; fileID < files.size(); fileID++) {
        VTKFile& file = files[fileID][0];
        const bool inBounds = (periodicY || file.inXBounds(posX)) && (periodicZ || file.inYBounds(posY));
        if (!inBounds)
            continue;

        // y in simulation is x in precursor/file, z in simulation is y in precursor/file
        const AxisNeighbors neighborsX =
            findAxisNeighbors(posX, file.getOriginX(), file.getSpacingX(), file.getNumberOfPointsX(), periodicY);
        const AxisNeighbors neighborsY =
            findAxisNeighbors(posY, file.getOriginY(), file.getSpacingY(), file.getNumberOfPointsY(), periodicZ);
        // neighbors are searched in the first plane, later planes are read with an offset
        const uint indexZ = 0;

        const uint closestIndex = file.getLinearIndex(neighborsX.closest, neighborsY.closest, indexZ);
        if (closestIndex != INVALID_INDEX && neighborsX.isExactMatch && neighborsY.isExactMatch) {
            const FileIndex closest { fileID, closestIndex };
            addPoint({ closest, closest, closest, closest }, c1o1, c1o1, globalWriteIndex);
            return true;
        }

        const std::array<uint, 4> indices { file.getLinearIndex(neighborsX.lower, neighborsY.lower, indexZ),
                                            file.getLinearIndex(neighborsX.upper, neighborsY.lower, indexZ),
                                            file.getLinearIndex(neighborsX.lower, neighborsY.upper, indexZ),
                                            file.getLinearIndex(neighborsX.upper, neighborsY.upper, indexZ) };
        for (size_t i = 0; i < indices.size(); i++) {
            if (found[i] || indices[i] == INVALID_INDEX)
                continue;
            neighbors[i] = { fileID, indices[i] };
            found[i] = true;
            if (i == 0) {
                weightY = neighborsX.weight;
                weightZ = neighborsY.weight;
            }
        }

        if (std::all_of(found.begin(), found.end(), [](bool f) { return f; })) {
            addPoint(neighbors, weightY, weightZ, globalWriteIndex);
            return false;
        }
    }

    VF_LOG_CRITICAL("Found no matching precursor neighbors for point at y={}, z={}", posX, posY);
    throw std::runtime_error("VTKReader::fillArrays(): Did not find neighbors in the FileCollection for all points");
}

void VTKReader::fillArrays(std::vector<real>& coordsY, std::vector<real>& coordsZ)
{
    if (coordsY.size() != coordsZ.size())
        throw std::invalid_argument("coordsY and coordsZ must have the same number of elements");

    const uint nPoints = (uint)coordsY.size();
    this->readIndices.assign(files.size(), {});
    this->writeIndices.assign(files.size(), {});
    this->weightsY.clear();
    this->weightsZ.clear();
    this->planeNeighbors0MM.clear();
    this->planeNeighbors0PM.clear();
    this->planeNeighbors0MP.clear();
    this->planeNeighbors0PP.clear();
    bool perfect_match = true;
    uint globalWriteIndex = 0;

    this->weightsY.reserve(nPoints);
    this->weightsZ.reserve(nPoints);

    this->planeNeighbors0MM.reserve(nPoints);
    this->planeNeighbors0MP.reserve(nPoints);
    this->planeNeighbors0PM.reserve(nPoints);
    this->planeNeighbors0PP.reserve(nPoints);

    const real lengthY = getSpacingX() * getNumberOfPointsX();
    const real lengthZ = getSpacingY() * getNumberOfPointsY();
    const real originX = files[0][0].getOriginX();
    const real originY = files[0][0].getOriginY();

    for (uint i = 0; i < nPoints; i++) {
        // y in simulation is x in precursor/file, z in simulation is y in precursor/file
        const real posX = periodicY ? std::fmod(std::fmod((coordsY[i] - shiftY - originX), lengthY) + lengthY, lengthY) + originX : coordsY[i] - shiftY;
        const real posY = periodicZ ? std::fmod(std::fmod((coordsZ[i] - shiftZ - originY), lengthZ) + lengthZ, lengthZ) + originY : coordsZ[i] - shiftZ;
        perfect_match &= searchAndAddPoint(posX, posY, globalWriteIndex);
    }

    if (perfect_match)
        VF_LOG_INFO("Precursor was a perfect match");

    for (size_t id = 0; id < files.size(); id++) {
        if (files[id][0].markNANs(this->readIndices[id]))
            throw std::runtime_error("Found a NAN in the precursor where a velocity is needed");
    }
    this->nPointsRead = globalWriteIndex;
}

uint VTKReader::getWriteIndex(size_t id, uint linearIndex, uint& globalWriteIndex)
{
    const auto iterRead = std::find(this->readIndices[id].begin(), this->readIndices[id].end(), linearIndex);
    const uint idx = iterRead - this->readIndices[id].begin();
    if (iterRead == readIndices[id].end()) {
        this->writeIndices[id].push_back(globalWriteIndex);
        globalWriteIndex++;
        this->readIndices[id].push_back(linearIndex);
    }
    return writeIndices[id][idx];
}

size_t VTKReader::getNextFileIndex()
{
    const size_t nextFileIndex = currentFileIndex + 1;
    if (cycleFiles && nextFileIndex == files[0].size())
        return 0;
    return nextFileIndex;
}

real VTKReader::getNextData(real* data)
{
    const size_t nextFileIndex = getNextFileIndex();
    if (!nextFileIsLoading)
        loadNextFile();
    if (files[0][currentFileIndex].getNumberOfPointsZ() == nextTimestepInFile) {
        if (readingThread.joinable())
            readingThread.join();
        if (currentFileIndex != nextFileIndex) {
            for (auto& fileVec : this->files)
                fileVec[currentFileIndex].unloadFile();
        }
        if (nextFileIndex >= files[0].size())
            throw std::runtime_error("Not enough precursor files to read");
        VF_LOG_INFO("VTKReader: switching from file {} to {}", currentFileIndex, nextFileIndex);
        if (nextFileIndex == 0)
            startTime += files[0][currentFileIndex].getPosZ(nextTimestepInFile) - files[0][0].getOriginZ();
        currentFileIndex = nextFileIndex;
        nextFileIsLoading = false;
        nextTimestepInFile = 0;
    }

    for (size_t id = 0; id < files.size(); id++) {
        VTKFile& file = files[id][currentFileIndex];
        const uint off = nextTimestepInFile * file.getNumberOfPointsInXYPlane();
        file.getData(data, this->nPointsRead, this->readIndices[id], this->writeIndices[id], off);
    }
    const real nextTime = files[0][currentFileIndex].getPosZ(nextTimestepInFile) - files[0][0].getOriginZ() + startTime;
    nextTimestepInFile++;
    return nextTime;
}

void VTKReader::loadNextFile()
{
    nextFileIsLoading = true;
    const size_t nextFileIndex = getNextFileIndex();
    if (nextFileIndex == currentFileIndex)
        return;

    if (nextFileIndex < files[0].size()) {
        VF_LOG_INFO("VTKReader: loading file {}", nextFileIndex, currentFileIndex);
        readingThread = std::thread(
            [=](std::vector<std::vector<VTKFile>>* allFiles) {
                for (auto& fileVec : *allFiles) {
                    VTKFile& nextFile = fileVec[nextFileIndex];
                    if (!nextFile.isLoaded())
                        nextFile.loadFile();
                }
                VF_LOG_INFO("VTKReader: finished reading file {}", nextFileIndex);
            },
            &this->files);
    }
}

} // namespace vf::gpu

//! \}
