#include "OpenCLContext.h"

#include "OpenCLException.h"

#include <iostream>
#include <sstream>
#include <stdexcept>

namespace
{
    std::string getPlatformInfoString(cl_platform_id platform, cl_platform_info param)
    {
        std::size_t size = 0;
        OPENCL_FAIL(clGetPlatformInfo(platform, param, 0, nullptr, &size));
        std::string value(size, '\0');
        OPENCL_FAIL(clGetPlatformInfo(platform, param, size, value.data(), nullptr));
        if (!value.empty() && value.back() == '\0')
            value.pop_back();

        return value;
    }

    std::string getDeviceInfoString(cl_device_id device, cl_device_info param)
    {
        std::size_t size = 0;
        OPENCL_FAIL(clGetDeviceInfo(device, param, 0, nullptr, &size));
        std::string value(size, '\0');
        OPENCL_FAIL(clGetDeviceInfo(device, param, size, value.data(), nullptr));
        if (!value.empty() && value.back() == '\0')
            value.pop_back();

        return value;
    }
}

OpenCLContext::~OpenCLContext()
{
    release();
}

bool OpenCLContext::findDevice(const std::vector<cl_platform_id>& platforms, cl_device_type type)
{
    for (cl_platform_id candidatePlatform : platforms)
    {
        cl_uint deviceCount = 0;
        cl_int status = clGetDeviceIDs(candidatePlatform, type, 0, nullptr, &deviceCount);

        if (status == CL_DEVICE_NOT_FOUND || deviceCount == 0)
            continue;

        OPENCL_FAIL(status);

        std::vector<cl_device_id> devices(deviceCount);
        OPENCL_FAIL(clGetDeviceIDs(candidatePlatform, type, deviceCount, devices.data(), nullptr));

        platform = candidatePlatform;
        openclDevice = devices.front();
        return true;
    }

    return false;
}

bool OpenCLContext::initialize()
{
    cl_uint platformCount = 0;
    OPENCL_FAIL(clGetPlatformIDs(0, nullptr, &platformCount));
    if (platformCount == 0)
        throw std::runtime_error("OpenCL platforms not found");

    std::vector<cl_platform_id> platforms(platformCount);
    OPENCL_FAIL(clGetPlatformIDs(platformCount, platforms.data(), nullptr));

    if (!findDevice(platforms, CL_DEVICE_TYPE_GPU))
        throw std::runtime_error("OpenCL GPU device not found");

    cl_context_properties props[] = {CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0};

    cl_int error = CL_SUCCESS;
    openclContext = clCreateContext(props, 1, &openclDevice, nullptr, nullptr, &error);
    OPENCL_FAIL(error);

    commandQueue = clCreateCommandQueue(openclContext, openclDevice, 0, &error);
    OPENCL_FAIL(error);

    const std::string platformName = getPlatformInfoString(platform, CL_PLATFORM_NAME);
    deviceName = getDeviceInfoString(openclDevice, CL_DEVICE_NAME);
    const std::string openclCVersion = getDeviceInfoString(openclDevice, CL_DEVICE_OPENCL_C_VERSION);

    std::cout << "OpenCL platform: " << platformName << '\n';
    std::cout << "OpenCL device: " << deviceName << '\n';
    std::cout << "OpenCL C version: " << openclCVersion << '\n';

    return true;
}

void OpenCLContext::buildProgram(const std::string& sourceText, const std::string& buildOptions)
{
    const char* source = sourceText.c_str();
    const std::size_t sourceLength = sourceText.size();

    cl_int error = CL_SUCCESS;
    openclProgram = clCreateProgramWithSource(openclContext, 1, &source, &sourceLength, &error);
    OPENCL_FAIL(error);

    error = clBuildProgram(openclProgram, 1, &openclDevice, buildOptions.c_str(), nullptr, nullptr);
    if (error != CL_SUCCESS)
    {
        std::size_t logSize = 0;
        clGetProgramBuildInfo(openclProgram, openclDevice, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::string buildLog(logSize, '\0');

        if (logSize > 0)
            clGetProgramBuildInfo(openclProgram, openclDevice, CL_PROGRAM_BUILD_LOG, logSize, buildLog.data(), nullptr);

        std::ostringstream oss;
        oss << "Failed to build OpenCL program";

        if (!buildLog.empty())
            oss << "\nBuild log:\n" << buildLog;

        throw OpenCLException(oss.str());
    }
}

cl_kernel OpenCLContext::createKernel(const char* kernelName) const
{
    cl_int kernelError = CL_SUCCESS;
    cl_kernel kernel = clCreateKernel(openclProgram, kernelName, &kernelError);
    OPENCL_FAIL(kernelError);
    return kernel;
}

cl_mem OpenCLContext::createBuffer(cl_mem_flags flags, std::size_t bytes, void* hostPtr, const char* label) const
{
    cl_int error = CL_SUCCESS;
    cl_mem mem = clCreateBuffer(openclContext, flags, bytes, hostPtr, &error);
    if (error != CL_SUCCESS)
    {
        std::ostringstream oss;
        oss << "Failed to create OpenCL buffer: " << label;
        throw OpenCLException(oss.str());
    }
    return mem;
}

void OpenCLContext::release()
{
    if (openclProgram)
    {
        clReleaseProgram(openclProgram);
        openclProgram = nullptr;
    }
    if (commandQueue)
    {
        clReleaseCommandQueue(commandQueue);
        commandQueue = nullptr;
    }
    if (openclContext)
    {
        clReleaseContext(openclContext);
        openclContext = nullptr;
    }

    openclDevice = nullptr;
    platform = nullptr;
    deviceName.clear();
}
