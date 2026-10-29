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
//=======================================================================================
#ifndef TRANSIENTBCSETTER_H_
#define TRANSIENTBCSETTER_H_

#include <array>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <basics/DataTypes.h>
#include <basics/PointerDefinitions.h>
#include <StringUtilities/StringUtil.h>

namespace vf::gpu {

class Grid;
namespace grid_generator
{
    class BoundaryCondition;
}

enum class TransientBCFileType
{
    VTK
};

struct Quantity
{
    std::string name;
    int offset;
    std::vector<double> values;
};

class VTKFile
{
public: 
    explicit VTKFile(std::string fileName): 
    fileName(std::move(fileName))
    {
        readHeader();
        // printFileInfo();
    };

    void getData(real* data, uint numberOfNodes, const std::vector<uint>& readIndices, const std::vector<uint>& writeIndices, uint offsetRead);
    bool markNANs(const std::vector<uint>& readIndices) const;
    bool inBoundingBox(real posX, real posY, real posZ) const;
    bool inXBounds(real posX) const;
    bool inYBounds(real posY) const;
    bool inZBounds(real posZ) const;
    uint findClosestNeighbor(real posX, real posY, real posZ) const ;
    uint findNeighborMMM(real posX, real posY, real posZ) const;
    uint findNeighborMMP(real posX, real posY, real posZ) const;
    uint findNeighborMPM(real posX, real posY, real posZ) const;
    uint findNeighborMPP(real posX, real posY, real posZ) const;
    uint findNeighborPMM(real posX, real posY, real posZ) const;
    uint findNeighborPMP(real posX, real posY, real posZ) const;
    uint findNeighborPPM(real posX, real posY, real posZ) const;
    uint findNeighborPPP(real posX, real posY, real posZ) const;
    uint getIdxX(uint linearIdx) const;
    uint getIdxY(uint linearIdx) const;
    uint getIdxZ(uint linearIdx) const;
    real getX(uint linearIdx) const;
    real getY(uint linearIdx) const;
    real getZ(uint linearIdx) const;
    real getOriginX() const { return minX; }
    real getOriginY() const { return minY; }
    real getOriginZ() const { return minZ; }
    real getPosX(uint indexX) const { return minX + indexX * deltaX;};
    real getPosY(uint indexY) const { return minY + indexY * deltaY;};
    real getPosZ(uint indexZ) const { return minZ + indexZ * deltaZ;};
    uint getIdxM00(real posX) const;
    uint getIdx0M0(real posY) const;
    uint getIdx00M(real posZ) const;
    real getSpacingX() const { return deltaX; };
    real getSpacingY() const { return deltaY; };
    real getSpacingZ() const { return deltaZ; };
    uint getNumberOfPointsX() const { return nx; };
    uint getNumberOfPointsY() const { return ny; };
    uint getNumberOfPointsZ() const { return nz; };
    uint getLinearIndex(uint idxX, uint idxY, uint idxZ) const;
    uint getNumberOfPointsInXYPlane() const;
    uint getNumberOfPointsInYZPlane() const;
    uint getNumberOfPointsInXZPlane() const;
    uint getNumberOfPoints() const;
    size_t getNumberOfQuantities(){ return quantities.size(); }
    void loadFile();
    void unloadFile();
    bool isLoaded() const{return loaded;};


private:
    void readHeader();
    void printFileInfo();

private:
    std::string fileName;
    real minX, maxX, minY, maxY, minZ, maxZ;
    real deltaX, deltaY, deltaZ;
    uint nx, ny, nz;
    std::vector<Quantity> quantities;
    bool loaded{};
};

class FileCollection
{
public:
    FileCollection(std::string path, std::string prefix, bool periodicY = false, bool periodicZ = false)
        : path(fixPath(std::move(path))), prefix(std::move(prefix)), periodicY(periodicY), periodicZ(periodicZ) {};
    virtual ~FileCollection() = default;

    virtual TransientBCFileType getFileType() = 0;
    bool isPeriodicY() const { return periodicY; }
    bool isPeriodicZ() const { return periodicZ; }
protected:
    const std::string path, prefix;
    const bool periodicY, periodicZ;
private:
    static std::string fixPath(std::string path)
    {
        if(path.back() == '/')
            return path;
        return path + '/';
    }
};


class VTKFileCollection : public FileCollection
{
public:
    VTKFileCollection(const std::string& path, const std::string& prefix, bool periodicY, bool periodicZ): 
    FileCollection(path, prefix, periodicY, periodicZ)
    {
        findFiles();
    };

    TransientBCFileType getFileType() override{ return TransientBCFileType::VTK; };

private:
    void findFiles();
    std::string makeFileName(int level, int id, int part)
    { 
        return prefix + "_lev_" + StringUtil::toString<int>(level)
                    + "_ID_" +    StringUtil::toString<int>(id)
                    + "_File_" +  StringUtil::toString<int>(part) 
                    + ".bin." + suffix;
    };


public:
    static const inline std::string suffix = "vti";
    std::vector<std::vector<std::vector<VTKFile>>> files;
};


class TransientBCInputFileReader
{
public:
    TransientBCInputFileReader(size_t nQuantities, bool cycleFiles, bool periodicY, bool periodicZ) : nQuantities(nQuantities), cycleFiles(cycleFiles), periodicY(periodicY), periodicZ(periodicZ) {};
    virtual ~TransientBCInputFileReader() = default;

    virtual real getNextData(real* data)=0;
    virtual void fillArrays(std::vector<real>& coordsY, std::vector<real>& coordsZ)=0;
    uint getNPointsRead() const{ return nPointsRead; };
    size_t getNumberOfQuantities() const{ return nQuantities; };
    void getNeighbors(uint* neighbors0MM, uint* neighbors0PM, uint* neighbors0MP, uint* neighbors0PP);
    void getWeights(real* weightsY, real* weightsZ);
    virtual real getSpacingX() = 0;
    virtual real getSpacingY() = 0;
    virtual real getSpacingZ() = 0;
    virtual uint getNumberOfPointsX()= 0;
    virtual uint getNumberOfPointsY()= 0;
    virtual uint getNumberOfPointsZ()= 0;
    void addShift(real shiftInY, real shiftInZ) { shiftY=shiftInY;  shiftZ=shiftInZ;}
public:
    std::vector<uint> planeNeighbors0MM, planeNeighbors0PM, planeNeighbors0MP, planeNeighbors0PP;
    std::vector<real> weightsY, weightsZ;

protected:
    uint nPointsRead {};
    const size_t nQuantities;
    const bool cycleFiles;
    real shiftY{}, shiftZ{};
    const bool periodicY, periodicZ;
};


class VTKReader : public TransientBCInputFileReader
{
public:
    VTKReader(std::vector<std::vector<VTKFile>> files, bool cycleFiles, bool periodicY, bool periodicZ)
        : TransientBCInputFileReader(files[0][0].getNumberOfQuantities(), cycleFiles, periodicY, periodicZ), files(files) {
            if(files.empty())
                throw std::runtime_error("Files passed to VTKReader is empty!");
            if(files[0].empty())
                throw std::runtime_error("No timesteps for ID 0");
            if((this->periodicY || this->periodicZ) && files.size() > 1)
                throw std::runtime_error("For now, only one ID per level allowed for periodic VTKFileCollection!");
        };
    ~VTKReader(){
        if(readingThread.joinable())
            readingThread.join();
    }
    real getNextData(real* data) override;
    void fillArrays(std::vector<real>& coordsY, std::vector<real>& coordsZ) override;
    real getSpacingX() override { return files[0][0].getSpacingX(); }
    real getSpacingY() override { return files[0][0].getSpacingY(); }
    real getSpacingZ() override { return files[0][0].getSpacingZ(); }
    uint getNumberOfPointsX() override { return files[0][0].getNumberOfPointsX(); }
    uint getNumberOfPointsY() override { return files[0][0].getNumberOfPointsY(); }
    uint getNumberOfPointsZ() override { return std::accumulate(files[0].begin(), files[0].end(), uint{}, [](uint sum, const VTKFile& file){return sum+file.getNumberOfPointsZ();});}
    
private:
    struct FileIndex
    {
        size_t fileID;
        uint linearIndex;
    };

    uint getWriteIndex(size_t id, uint linearIndex, uint& globalWriteIndex);
    void initializeIndexVectors();
    void loadNextFile();
    bool searchAndAddPoint(real posX, real posY, uint& globalWriteIndex);
    void addPoint(const std::array<FileIndex, 4>& neighbors, real weightY, real weightZ, uint& globalWriteIndex);
    size_t getNextFileIndex();

private:
    std::vector<std::vector<uint>> readIndices, writeIndices;
    size_t currentFileIndex {};
    std::vector<std::vector<VTKFile>> files;
    uint nextTimestepInFile{};
    real startTime{};
    std::thread readingThread;
    bool nextFileIsLoading {};
};

SPtr<FileCollection> createFileCollection(const std::string& path, const std::string& prefix, TransientBCFileType type, bool periodicY=false, bool periodicZ=false);
SPtr<TransientBCInputFileReader> createReaderForCollection(const SPtr<FileCollection>& fileCollection, uint readLevel,
                                                           bool cycleFiles);

}

#endif //TRANSIENTBCSETTER_H_

//! \}
