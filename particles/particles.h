#pragma once

#include <string>
#include <cstddef>
#include <vector>

#include <CL/cl.h>

#include "geometry.h"
#include "OpenCLContext.h"

struct ParticleSnapshot
{
    float3 position;
    int type;
};

class ParticleSimulator
{
public:
    ParticleSimulator(int particleCount, Grid grid);
    ~ParticleSimulator();

    ParticleSimulator(const ParticleSimulator&) = delete;
    ParticleSimulator& operator=(const ParticleSimulator&) = delete;

    bool initialize(unsigned int seed, std::string* errorText = nullptr);
    void resetScore();
    bool simulateStep(float dt, const SceneObjects& scene, const SimulationSettings& settings, const Emitter& emitter);
    int getScore() const;
    std::vector<ParticleSnapshot> downloadActiveParticles() const;

private:
    int particleCount = 0;
    Grid grid{};
    int cellTotal = 0;
    int threads = 128;

    OpenCLContext opencl;

    cl_kernel initKernel = nullptr;
    cl_kernel clearGridKernel = nullptr;
    cl_kernel buildGridKernel = nullptr;
    cl_kernel collideKernel = nullptr;
    cl_kernel updateKernel = nullptr;
    cl_kernel compactKernel = nullptr;

    cl_mem dPos = nullptr;
    cl_mem dVel = nullptr;
    cl_mem dVelNext = nullptr;
    cl_mem dLife = nullptr;
    cl_mem dType = nullptr;
    cl_mem dRng = nullptr;
    cl_mem dCellCount = nullptr;
    cl_mem dCellParticles = nullptr;
    cl_mem dScore = nullptr;
    cl_mem dRenderPos = nullptr;
    cl_mem dRenderType = nullptr;
    cl_mem dActiveCount = nullptr;

    std::string lastErrorText;

    bool initializeOpenCL();
    bool buildOpenCLProgram();
    bool createBuffers();
    void clearGridCells(std::size_t local, std::size_t global);
    void buildParticleGrid(std::size_t local, std::size_t global, float4 gridOrigin, int4 gridDims);
    void collideDifferentTypes(std::size_t local, std::size_t global, float4 gridOrigin, int4 gridDims, float radius);
    void updateParticles(std::size_t local, std::size_t global, const SceneObjects& scene, const SimulationSettings& settings, const Emitter& emitter, float dt);
    void compactActiveParticles();
    void releaseAll();
    bool setError(const std::string& message);
};
