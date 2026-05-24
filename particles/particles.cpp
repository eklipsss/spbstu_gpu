#include "particles.h"

#include "OpenCLException.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>


namespace
{
    std::string readTextFile(const std::string& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open())
            throw std::runtime_error("Failed to open file: " + path);

        std::ostringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }

    std::string loadKernelSource()
    {
        return readTextFile("particles.cl");
    }

    std::size_t roundUp(std::size_t value, std::size_t multiple)
    {
        return ((value + multiple - 1) / multiple) * multiple;
    }

}

ParticleSimulator::ParticleSimulator(int particleCount, Grid grid)
    : particleCount(particleCount), grid(grid)
{
    cellTotal = grid.dims.x * grid.dims.y * grid.dims.z;
}

ParticleSimulator::~ParticleSimulator()
{
    releaseAll();
}

bool ParticleSimulator::setError(const std::string& message)
{
    lastErrorText = message;
    std::cerr << message << '\n';
    return false;
}

bool ParticleSimulator::initializeOpenCL()
{
    try
    {
        return opencl.initialize();
    }
    catch (const std::exception& e)
    {
        return setError(e.what());
    }
}
bool ParticleSimulator::buildOpenCLProgram()
{
    try
    {
        const std::string kernelSource = loadKernelSource();

        const std::string buildOptions =
            "-cl-std=CL1.2"
            " -DMAX_PARTICLES_PER_CELL=" + std::to_string(MAX_PARTICLES_PER_CELL) + 
            " -DBOUNCE=" + std::to_string(BOUNCE) +
            " -DROLL=" + std::to_string(ROLL) +
            " -DEMISSION_RATE=" + std::to_string(EMISSION_RATE) + "f";

        opencl.buildProgram(kernelSource, buildOptions);

        initKernel = opencl.createKernel("initParticles");
        clearGridKernel = opencl.createKernel("clearGrid");
        buildGridKernel = opencl.createKernel("buildGrid");
        collideKernel = opencl.createKernel("collideDifferentTypes");
        updateKernel = opencl.createKernel("updateParticles");
        compactKernel = opencl.createKernel("compactActiveParticles");

        return true;
    }
    catch (const std::exception& e)
    {
        return setError(e.what());
    }
}
bool ParticleSimulator::createBuffers()
{
    try
    {
        const std::size_t n = static_cast<std::size_t>(particleCount);
        const std::size_t cells = static_cast<std::size_t>(cellTotal);

        dPos = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(float4), nullptr, "positions");
        dVel = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(float4), nullptr, "velocities");
        dVelNext = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(float4), nullptr, "nextVelocities");
        dLife = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(float), nullptr, "life");
        dType = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(int), nullptr, "type");
        dRng = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(unsigned int), nullptr, "rng");
        dCellCount = opencl.createBuffer(CL_MEM_READ_WRITE, cells * sizeof(int), nullptr, "cellCount");
        dCellParticles = opencl.createBuffer(CL_MEM_READ_WRITE, cells * MAX_PARTICLES_PER_CELL * sizeof(int), nullptr, "cellParticles");
        dScore = opencl.createBuffer(CL_MEM_READ_WRITE, sizeof(int), nullptr, "score");
        dRenderPos = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(float4), nullptr, "renderPos");
        dRenderType = opencl.createBuffer(CL_MEM_READ_WRITE, n * sizeof(int), nullptr, "renderType");
        dActiveCount = opencl.createBuffer(CL_MEM_READ_WRITE, sizeof(int), nullptr, "activeCount");

        return true;
    }
    catch (const std::exception& e)
    {
        return setError(e.what());
    }
}

bool ParticleSimulator::initialize(unsigned int seed, std::string* errorText)
{
    if (!initializeOpenCL() || !buildOpenCLProgram() || !createBuffers())
    {
        if (errorText)
            *errorText = lastErrorText;

        return false;
    }

    try
    {
        resetScore();

        int arg = 0;

        OPENCL_FAIL(clSetKernelArg(initKernel, arg++, sizeof(cl_mem), &dPos));
        OPENCL_FAIL(clSetKernelArg(initKernel, arg++, sizeof(cl_mem), &dVel));
        OPENCL_FAIL(clSetKernelArg(initKernel, arg++, sizeof(cl_mem), &dLife));
        OPENCL_FAIL(clSetKernelArg(initKernel, arg++, sizeof(cl_mem), &dType));
        OPENCL_FAIL(clSetKernelArg(initKernel, arg++, sizeof(cl_mem), &dRng));
        OPENCL_FAIL(clSetKernelArg(initKernel, arg++, sizeof(int), &particleCount));
        OPENCL_FAIL(clSetKernelArg(initKernel, arg++, sizeof(unsigned int), &seed));

        const std::size_t local = static_cast<std::size_t>(threads);
        const std::size_t global = roundUp(static_cast<std::size_t>(particleCount), local);
        OPENCL_FAIL(clEnqueueNDRangeKernel(opencl.queue(), initKernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
        OPENCL_FAIL(clFinish(opencl.queue()));
        return true;
    }
    catch (const std::exception& e)
    {
        if (errorText)
            *errorText = e.what();

        return setError(e.what());
    }
}

void ParticleSimulator::resetScore()
{
    if (!opencl.queue() || !dScore)
        return;

    int zero = 0;
    clEnqueueWriteBuffer(opencl.queue(), dScore, CL_TRUE, 0, sizeof(int), &zero, 0, nullptr, nullptr);
}

bool ParticleSimulator::simulateStep(float dt, const SceneObjects& scene, const SimulationSettings& settings, const Emitter& emitter)
{
    if (!opencl.queue())
        return false;

    try
    {
        const std::size_t local = static_cast<std::size_t>(threads);
        const std::size_t particleGlobal = roundUp(static_cast<std::size_t>(particleCount), local);
        const std::size_t gridGlobal = roundUp(static_cast<std::size_t>(cellTotal), local);
        float4 gridOrigin = make_float4(grid.origin);
        int4 gridDims = make_int4(grid.dims);

        clearGridCells(local, gridGlobal);
        buildParticleGrid(local, particleGlobal, gridOrigin, gridDims);
        collideDifferentTypes(local, particleGlobal, gridOrigin, gridDims, settings.particleRadius);
        updateParticles(local, particleGlobal, scene, settings, emitter, dt);
        compactActiveParticles();
        return true;
    }
    catch (const std::exception& e)
    {
        return setError(e.what());
    }
}

void ParticleSimulator::clearGridCells(std::size_t local, std::size_t global)
{
    int arg = 0;
    OPENCL_FAIL(clSetKernelArg(clearGridKernel, arg++, sizeof(cl_mem), &dCellCount));
    OPENCL_FAIL(clSetKernelArg(clearGridKernel, arg++, sizeof(int), &cellTotal));
    OPENCL_FAIL(clEnqueueNDRangeKernel(opencl.queue(), clearGridKernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
}

void ParticleSimulator::buildParticleGrid(std::size_t local, std::size_t global, float4 gridOrigin, int4 gridDims)
{
    int arg = 0;
    OPENCL_FAIL(clSetKernelArg(buildGridKernel, arg++, sizeof(cl_mem), &dPos));
    OPENCL_FAIL(clSetKernelArg(buildGridKernel, arg++, sizeof(int), &particleCount));
    OPENCL_FAIL(clSetKernelArg(buildGridKernel, arg++, sizeof(cl_mem), &dCellCount));
    OPENCL_FAIL(clSetKernelArg(buildGridKernel, arg++, sizeof(cl_mem), &dCellParticles));
    OPENCL_FAIL(clSetKernelArg(buildGridKernel, arg++, sizeof(float4), &gridOrigin));
    OPENCL_FAIL(clSetKernelArg(buildGridKernel, arg++, sizeof(float), &grid.cellSize));
    OPENCL_FAIL(clSetKernelArg(buildGridKernel, arg++, sizeof(int4), &gridDims));
    OPENCL_FAIL(clEnqueueNDRangeKernel(opencl.queue(), buildGridKernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
}

void ParticleSimulator::collideDifferentTypes(std::size_t local, std::size_t global, float4 gridOrigin, int4 gridDims, float radius)
{
    int arg = 0;
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(cl_mem), &dPos));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(cl_mem), &dVel));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(cl_mem), &dVelNext));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(cl_mem), &dType));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(int), &particleCount));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(cl_mem), &dCellCount));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(cl_mem), &dCellParticles));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(float4), &gridOrigin));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(float), &grid.cellSize));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(int4), &gridDims));
    OPENCL_FAIL(clSetKernelArg(collideKernel, arg++, sizeof(float), &radius));
    OPENCL_FAIL(clEnqueueNDRangeKernel(opencl.queue(), collideKernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
    std::swap(dVel, dVelNext);
}

void ParticleSimulator::updateParticles(std::size_t local, std::size_t global, const SceneObjects& scene, const SimulationSettings& settings, const Emitter& emitter, float dt)
{
    float4 sphereCenter = make_float4(scene.sphere.center);
    float4 blockCenter = make_float4(scene.block1.center);
    float4 blockHalf = make_float4(scene.block1.halfSize);
    float4 block2Center = make_float4(scene.block2.center);
    float4 block2Half = make_float4(scene.block2.halfSize);
    float4 basketMin = make_float4(scene.basket.minPoint);
    float4 basketMax = make_float4(scene.basket.maxPoint);
    float4 emitterCenter = make_float4(emitter.center);
    float4 emitterSize = make_float4(emitter.size);
    float4 emitterVelocity = make_float4(emitter.spawnVelocity);
    float4 planePoint = make_float4(scene.plane.point);
    float4 planeNormal = make_float4(scene.plane.normal);

    int arg = 0;
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(cl_mem), &dPos));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(cl_mem), &dVel));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(cl_mem), &dLife));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(cl_mem), &dType));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(cl_mem), &dRng));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(cl_mem), &dScore));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(int), &particleCount));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &dt));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &emitterCenter));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &emitterSize));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &emitterVelocity));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &sphereCenter));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &scene.sphere.radius));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &blockCenter));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &blockHalf));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &block2Center));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &block2Half));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &planePoint));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &planeNormal));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &PLANE_HALF_SIZE));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &basketMin));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float4), &basketMax));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &settings.particleRadius));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &settings.respawnY));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &settings.damping));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &settings.surfaceFriction));
    OPENCL_FAIL(clSetKernelArg(updateKernel, arg++, sizeof(float), &settings.gravity));
    OPENCL_FAIL(clEnqueueNDRangeKernel(opencl.queue(), updateKernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
}

int ParticleSimulator::getScore() const
{
    int value = 0;
    if (opencl.queue() && dScore)
        clEnqueueReadBuffer(opencl.queue(), dScore, CL_TRUE, 0, sizeof(int), &value, 0, nullptr, nullptr);
    
    return value;
}

void ParticleSimulator::compactActiveParticles()
{
    if (!opencl.queue() || !compactKernel)
        return;

    int zero = 0;
    OPENCL_FAIL(clEnqueueWriteBuffer(opencl.queue(), dActiveCount, CL_FALSE, 0, sizeof(int), &zero, 0, nullptr, nullptr));

    int arg = 0;
    OPENCL_FAIL(clSetKernelArg(compactKernel, arg++, sizeof(cl_mem), &dPos));
    OPENCL_FAIL(clSetKernelArg(compactKernel, arg++, sizeof(cl_mem), &dType));
    OPENCL_FAIL(clSetKernelArg(compactKernel, arg++, sizeof(cl_mem), &dLife));
    OPENCL_FAIL(clSetKernelArg(compactKernel, arg++, sizeof(cl_mem), &dRenderPos));
    OPENCL_FAIL(clSetKernelArg(compactKernel, arg++, sizeof(cl_mem), &dRenderType));
    OPENCL_FAIL(clSetKernelArg(compactKernel, arg++, sizeof(cl_mem), &dActiveCount));
    OPENCL_FAIL(clSetKernelArg(compactKernel, arg++, sizeof(int), &particleCount));

    const std::size_t local = static_cast<std::size_t>(threads);
    const std::size_t global = roundUp(static_cast<std::size_t>(particleCount), local);
    OPENCL_FAIL(clEnqueueNDRangeKernel(opencl.queue(), compactKernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
}

std::vector<ParticleSnapshot> ParticleSimulator::downloadActiveParticles() const
{
    std::vector<ParticleSnapshot> out;
    if (!opencl.queue() || !dRenderPos || !dRenderType || !dActiveCount)
        return out;

    int activeCount = 0;
    OPENCL_FAIL(clEnqueueReadBuffer(opencl.queue(), dActiveCount, CL_TRUE, 0, sizeof(int), &activeCount, 0, nullptr, nullptr));
    activeCount = std::clamp(activeCount, 0, particleCount);

    if (activeCount <= 0)
        return out;
    
    std::vector<float4> positions(activeCount);
    std::vector<int> types(activeCount);

    OPENCL_FAIL(clEnqueueReadBuffer(opencl.queue(), dRenderPos, CL_TRUE, 0, sizeof(float4) * activeCount, positions.data(), 0, nullptr, nullptr));
    OPENCL_FAIL(clEnqueueReadBuffer(opencl.queue(), dRenderType, CL_TRUE, 0, sizeof(int) * activeCount, types.data(), 0, nullptr, nullptr));

    out.reserve(activeCount);
    for (int i = 0; i < activeCount; ++i)
    {
        ParticleSnapshot particle{};
        particle.position = float3{positions[i].x, positions[i].y, positions[i].z};
        particle.type = types[i];
        out.push_back(particle);
    }

    return out;
}

void ParticleSimulator::releaseAll()
{
    auto releaseMem = [](cl_mem& mem)
    {
        if (mem)
        {
            clReleaseMemObject(mem);
            mem = nullptr;
        }
    };

    releaseMem(dPos);
    releaseMem(dVel);
    releaseMem(dVelNext);
    releaseMem(dLife);
    releaseMem(dType);
    releaseMem(dRng);
    releaseMem(dCellCount);
    releaseMem(dCellParticles);
    releaseMem(dScore);
    releaseMem(dRenderPos);
    releaseMem(dRenderType);
    releaseMem(dActiveCount);

    if (initKernel)
    {
        clReleaseKernel(initKernel);
        initKernel = nullptr;
    }
    if (clearGridKernel)
    {
        clReleaseKernel(clearGridKernel);
        clearGridKernel = nullptr;
    }
    if (buildGridKernel)
    {
        clReleaseKernel(buildGridKernel);
        buildGridKernel = nullptr;
    }
    if (collideKernel)
    {
        clReleaseKernel(collideKernel);
        collideKernel = nullptr;
    }
    if (updateKernel)
    {
        clReleaseKernel(updateKernel);
        updateKernel = nullptr;
    }
    if (compactKernel)
    {
        clReleaseKernel(compactKernel);
        compactKernel = nullptr;
    }
    opencl.release();
}
