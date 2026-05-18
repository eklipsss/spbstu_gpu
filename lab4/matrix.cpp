#include "matrix.h"

#include <CL/cl.h>

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>

#include "OpenCLException.h"


namespace
{
    constexpr std::size_t TILE_SIZE = 16;
    constexpr std::size_t WARP_SIZE = 32;

    std::string readTextFile(const std::string& path)
    {
        std::ifstream file(path);
        if (!file.is_open())
            throw std::runtime_error("Failed to open file: " + path);

        std::ostringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }

    class OpenCLContext
    {
    public:
        OpenCLContext()
            : m_platform(nullptr), m_device(nullptr), m_context(nullptr), m_queue(nullptr), m_program(nullptr), 
            m_simpleKernel(nullptr), m_tiledKernel(nullptr), m_warpKernel(nullptr), m_warpBroadcastKernel(nullptr),
            m_subgroupsSupported(false)
        {
            initialize();
        }

        ~OpenCLContext()
        {
            if (m_simpleKernel) clReleaseKernel(m_simpleKernel);
            if (m_tiledKernel) clReleaseKernel(m_tiledKernel);
            if (m_warpKernel) clReleaseKernel(m_warpKernel);
            if (m_warpBroadcastKernel) clReleaseKernel(m_warpBroadcastKernel);
            if (m_program) clReleaseProgram(m_program);
            if (m_queue) clReleaseCommandQueue(m_queue);
            if (m_context) clReleaseContext(m_context);
        }

        cl_context context() const { return m_context; }
        cl_command_queue queue() const { return m_queue; }
        cl_device_id device() const { return m_device; }
        cl_kernel kernelForMode(Matrix::MulMode mode) const
        {
            switch (mode)
            {
            case Matrix::MulMode::SIMPLE:
                return m_simpleKernel;

            case Matrix::MulMode::SHARED:
                return m_tiledKernel;

            case Matrix::MulMode::WARP:
                if (!m_subgroupsSupported)
                    throw std::runtime_error("WARP modes require OpenCL sub-groups, device does not support them");
                
                return m_warpKernel;

            case Matrix::MulMode::WARP_BROADCAST:
                if (!m_subgroupsSupported)
                    throw std::runtime_error("WARP modes require OpenCL sub-groups, device does not support them");
                
                return m_warpBroadcastKernel;

            default:
                throw std::invalid_argument("Unsupported multiplication mode");
            }
        }

    private:
        static std::string getPlatformInfoString(cl_platform_id platform, cl_platform_info param)
        {
            std::size_t size = 0;
            OPENCL_FAIL(clGetPlatformInfo(platform, param, 0, nullptr, &size));
            std::string value(size, '\0');
            OPENCL_FAIL(clGetPlatformInfo(platform, param, size, value.data(), nullptr));
            if (!value.empty() && value.back() == '\0') 
                value.pop_back();

            return value;
        }

        static std::string getDeviceInfoString(cl_device_id device, cl_device_info param)
        {
            std::size_t size = 0;
            OPENCL_FAIL(clGetDeviceInfo(device, param, 0, nullptr, &size));
            std::string value(size, '\0');
            OPENCL_FAIL(clGetDeviceInfo(device, param, size, value.data(), nullptr));
            if (!value.empty() && value.back() == '\0') 
                value.pop_back();

            return value;
        }

        static bool hasExtension(const std::string& text, const std::string& substr)
        {
            std::size_t pos = text.find(substr);
            while (pos != std::string::npos)
            {
                const bool leftOk = pos == 0 || text[pos - 1] == ' ';
                const std::size_t end = pos + substr.size();
                const bool rightOk = end == text.size() || text[end] == ' ';

                if (leftOk && rightOk)
                    return true;

                pos = text.find(substr, pos + 1);
            }

            return false;
        }

        static bool supportsCoreSubgroups(const std::string& openclCVersion)
        {
            return openclCVersion.find("OpenCL C 2.1") != std::string::npos
                || openclCVersion.find("OpenCL C 2.2") != std::string::npos
                || openclCVersion.find("OpenCL C 3.") != std::string::npos;
        }

        bool findDevice(const std::vector<cl_platform_id>& platforms, cl_device_type type)
        {
            for (cl_platform_id platform : platforms)
            {
                cl_uint deviceCount = 0;
                cl_int status = clGetDeviceIDs(platform, type, 0, nullptr, &deviceCount);

                if (status == CL_DEVICE_NOT_FOUND || deviceCount == 0)
                    continue;

                OPENCL_FAIL(status);

                std::vector<cl_device_id> devices(deviceCount);
                OPENCL_FAIL(clGetDeviceIDs(platform, type, deviceCount, devices.data(), nullptr));

                m_platform = platform;
                m_device = devices.front();

                return true;
            }

            return false;
        }

        void initialize()
        {
            cl_uint platformCount = 0;
            OPENCL_FAIL(clGetPlatformIDs(0, nullptr, &platformCount));
            if (platformCount == 0) 
                throw std::runtime_error("OpenCL platforms not found");
            
            std::vector<cl_platform_id> platforms(platformCount);
            OPENCL_FAIL(clGetPlatformIDs(platformCount, platforms.data(), nullptr));

            if (!findDevice(platforms, CL_DEVICE_TYPE_GPU))
                findDevice(platforms, CL_DEVICE_TYPE_CPU);

            if (m_device == nullptr)
                throw std::runtime_error("OpenCL device not found");

            cl_int error = CL_SUCCESS;
            m_context = clCreateContext(nullptr, 1, &m_device, nullptr, nullptr, &error);
            OPENCL_FAIL(error);

            m_queue = clCreateCommandQueue(m_context, m_device, 0, &error);
            OPENCL_FAIL(error);

            const std::string kernelSource = readTextFile("kernels/matmul.cl");
            const char* source = kernelSource.c_str();
            const std::size_t sourceLength = kernelSource.size();
            m_program = clCreateProgramWithSource(m_context, 1, &source, &sourceLength, &error);
            OPENCL_FAIL(error);

            const std::string deviceExtensions = getDeviceInfoString(m_device, CL_DEVICE_EXTENSIONS);
            const std::string openclCVersion = getDeviceInfoString(m_device, CL_DEVICE_OPENCL_C_VERSION);
            const bool hasKhrSubgroups = hasExtension(deviceExtensions, "cl_khr_subgroups");
            const bool hasCoreSubgroups = supportsCoreSubgroups(openclCVersion);
            const bool hasSubgroups = hasKhrSubgroups || hasCoreSubgroups;

            m_subgroupsSupported = hasSubgroups;

            std::string buildOptions = "-DTILE_SIZE=" + std::to_string(TILE_SIZE)
                + " -DCL_HAS_SUBGROUPS=" + std::string(hasSubgroups ? "1" : "0")
                + " -DCL_ENABLE_KHR_SUBGROUPS=" + std::string(hasKhrSubgroups ? "1" : "0");
            error = clBuildProgram(m_program, 1, &m_device, buildOptions.c_str(), nullptr, nullptr);
            if (error != CL_SUCCESS)
            {
                std::size_t logSize = 0;
                clGetProgramBuildInfo(m_program, m_device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
                std::string buildLog(logSize, '\0');

                if (logSize > 0)
                    clGetProgramBuildInfo(m_program, m_device, CL_PROGRAM_BUILD_LOG, logSize, buildLog.data(), nullptr);
                
                std::ostringstream oss;
                oss << "Failed to build OpenCL program";
                if (!buildLog.empty()) 
                    oss << "\nBuild log:\n" << buildLog;

                throw OpenCLException(error, oss.str(), __LINE__);
            }

            m_simpleKernel = clCreateKernel(m_program, "simpleMatMul", &error);
            OPENCL_FAIL(error);
            m_tiledKernel = clCreateKernel(m_program, "tiledMatMul", &error);
            OPENCL_FAIL(error);

            if (m_subgroupsSupported)
            {
                m_warpKernel = clCreateKernel(m_program, "warpMatMul", &error);
                OPENCL_FAIL(error);
                m_warpBroadcastKernel = clCreateKernel(m_program, "warpBroadcastMatMul", &error);
                OPENCL_FAIL(error);
            }

            std::cout << "OpenCL platform: " << getPlatformInfoString(m_platform, CL_PLATFORM_NAME) << '\n';
            std::cout << "OpenCL device: " << getDeviceInfoString(m_device, CL_DEVICE_NAME) << '\n';
            std::cout << "OpenCL C version: " << openclCVersion << '\n';
            std::cout << "Sub-groups for WARP mode: " << (hasSubgroups ? "enabled" : "not supported") << '\n';
        }

        cl_platform_id m_platform;
        cl_device_id m_device;
        cl_context m_context;
        cl_command_queue m_queue;
        cl_program m_program;
        cl_kernel m_simpleKernel;
        cl_kernel m_tiledKernel;
        cl_kernel m_warpKernel;
        cl_kernel m_warpBroadcastKernel;

        bool m_subgroupsSupported;
    };

    OpenCLContext& getOpenCLContext()
    {
        static OpenCLContext context;
        return context;
    }

    class ClBuffer
    {
    public:
        explicit ClBuffer(cl_mem mem = nullptr) : mem_(mem) {}

        ~ClBuffer()
        {
            if (mem_)
                clReleaseMemObject(mem_);
        }

        cl_mem get() const { return mem_; }

    private:
        cl_mem mem_;
    };

    std::size_t roundUp(std::size_t value, std::size_t multiple)
    {
        return ((value + multiple - 1) / multiple) * multiple;
    }

    void matrixMultiplication(const float* a, const float* b, float* c,
        std::size_t l, std::size_t m, std::size_t n, Matrix::MulMode mode)
    {
        if (l > UINT32_MAX || m > UINT32_MAX || n > UINT32_MAX)
            throw std::overflow_error("OpenCL kernels in this sample use 32-bit dimensions");

        OpenCLContext& ctx = getOpenCLContext();
        cl_int error = CL_SUCCESS;

        const std::size_t sizeA = l * m * sizeof(float);
        const std::size_t sizeB = m * n * sizeof(float);
        const std::size_t sizeC = l * n * sizeof(float);

        ClBuffer aBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeA, const_cast<float*>(a), &error));
        OPENCL_FAIL(error);
        ClBuffer bBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeB, const_cast<float*>(b), &error));
        OPENCL_FAIL(error);
        ClBuffer cBuffer(clCreateBuffer(ctx.context(), CL_MEM_WRITE_ONLY, sizeC, nullptr, &error));
        OPENCL_FAIL(error);

        cl_kernel kernel = ctx.kernelForMode(mode);
        const cl_uint l32 = static_cast<cl_uint>(l);
        const cl_uint m32 = static_cast<cl_uint>(m);
        const cl_uint n32 = static_cast<cl_uint>(n);

        cl_mem aMem = aBuffer.get();
        cl_mem bMem = bBuffer.get();
        cl_mem cMem = cBuffer.get();

        OPENCL_FAIL(clSetKernelArg(kernel, 0, sizeof(cl_mem), &aMem));
        OPENCL_FAIL(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bMem));
        OPENCL_FAIL(clSetKernelArg(kernel, 2, sizeof(cl_mem), &cMem));
        OPENCL_FAIL(clSetKernelArg(kernel, 3, sizeof(cl_uint), &l32));
        OPENCL_FAIL(clSetKernelArg(kernel, 4, sizeof(cl_uint), &m32));
        OPENCL_FAIL(clSetKernelArg(kernel, 5, sizeof(cl_uint), &n32));

        std::size_t localWorkSize[2] = { TILE_SIZE, TILE_SIZE };
        std::size_t globalWorkSize[2] = { roundUp(n, TILE_SIZE), roundUp(l, TILE_SIZE) };

        if (mode == Matrix::MulMode::WARP)
        {
            localWorkSize[0] = WARP_SIZE;
            localWorkSize[1] = 1;
            globalWorkSize[0] = n * WARP_SIZE;
            globalWorkSize[1] = l;
        }
        else if (mode == Matrix::MulMode::WARP_BROADCAST)
        {
            localWorkSize[0] = WARP_SIZE;
            localWorkSize[1] = 1;
            globalWorkSize[0] = roundUp(n, WARP_SIZE);
            globalWorkSize[1] = l;
        }

        std::size_t maxWorkGroupSize = 0;
        OPENCL_FAIL(clGetDeviceInfo(ctx.device(), CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(maxWorkGroupSize), &maxWorkGroupSize, nullptr));

        const std::size_t workGroupItems = localWorkSize[0] * localWorkSize[1];
        if (workGroupItems > maxWorkGroupSize)
            throw std::runtime_error("Work-group size is too large for this OpenCL device");

        OPENCL_FAIL(clEnqueueNDRangeKernel(ctx.queue(), kernel, 2, nullptr, globalWorkSize, localWorkSize, 0, nullptr, nullptr));
        OPENCL_FAIL(clFinish(ctx.queue()));
        OPENCL_FAIL(clEnqueueReadBuffer(ctx.queue(), cBuffer.get(), CL_TRUE, 0, sizeC, c, 0, nullptr, nullptr));
    }
}

Matrix::Matrix(std::size_t h, std::size_t w)
    : m_data(h* w, 0.0f), m_h(h), m_w(w) {}

Matrix Matrix::full(float val, std::size_t h, std::size_t w)
{
    Matrix fullMatrix(h, w);

    for (std::size_t i = 0; i < h * w; ++i)
        fullMatrix.m_data[i] = val;

    return fullMatrix;
}

Matrix Matrix::mul(const Matrix& other, MulMode mode) const
{
    if (m_w != other.m_h)
        throw std::invalid_argument("Matrix dimension mismatch");

    Matrix productMatrix(m_h, other.m_w);
    matrixMultiplication(m_data.data(), other.m_data.data(), productMatrix.m_data.data(), m_h, m_w, other.m_w, mode);
    return productMatrix;
}

std::size_t Matrix::height() const
{
    return m_h;
}

std::size_t Matrix::width() const
{
    return m_w;
}

float Matrix::at(std::size_t i, std::size_t j) const
{
    if (i >= m_h || j >= m_w)
        throw std::out_of_range("Matrix index out of range");

    return m_data[i * m_w + j];
}

float& Matrix::at(std::size_t i, std::size_t j)
{
    if (i >= m_h || j >= m_w)
        throw std::out_of_range("Matrix index out of range");

    return m_data[i * m_w + j];
}

