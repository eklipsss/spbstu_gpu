#pragma once

#include <CL/cl.h>

#include <cstddef>
#include <string>
#include <vector>

class OpenCLContext
{
public:
    OpenCLContext() = default;
    ~OpenCLContext();

    OpenCLContext(const OpenCLContext&) = delete;
    OpenCLContext& operator=(const OpenCLContext&) = delete;

    bool initialize();
    void release();

    void buildProgram(const std::string& source, const std::string& buildOptions);
    cl_kernel createKernel(const char* kernelName) const;
    cl_mem createBuffer(cl_mem_flags flags, std::size_t bytes, void* hostPtr, const char* label) const;

    cl_command_queue queue() const { return commandQueue; }

private:
    cl_platform_id platform = nullptr;
    cl_device_id openclDevice = nullptr;
    cl_context openclContext = nullptr;
    cl_command_queue commandQueue = nullptr;
    cl_program openclProgram = nullptr;

    std::string deviceName;

    bool findDevice(const std::vector<cl_platform_id>& platforms, cl_device_type type);
};
