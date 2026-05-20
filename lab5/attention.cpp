#include <CL/cl.h>

#include "OpenCLException.h"
#include "attention.h"


namespace
{
    constexpr std::size_t TILE_SIZE = 16;
    constexpr std::size_t SOFTMAX_WORKGROUP_SIZE = 256;
    constexpr std::size_t FLASH_WORKGROUP_SIZE = 128;
    constexpr std::size_t MAX_HEAD_DIM = 128;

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
            m_scoresKernel(nullptr), m_softmaxKernel(nullptr), m_outputKernel(nullptr), m_flashKernel(nullptr)
        {
            initialize();
        }

        ~OpenCLContext()
        {
            if (m_scoresKernel) clReleaseKernel(m_scoresKernel);
            if (m_softmaxKernel) clReleaseKernel(m_softmaxKernel);
            if (m_outputKernel) clReleaseKernel(m_outputKernel);
            if (m_flashKernel) clReleaseKernel(m_flashKernel);
            if (m_program) clReleaseProgram(m_program);
            if (m_queue) clReleaseCommandQueue(m_queue);
            if (m_context) clReleaseContext(m_context);
        }

        cl_context context() const { return m_context; }
        cl_command_queue queue() const { return m_queue; }
        cl_device_id device() const { return m_device; }
        cl_kernel scoresKernel() const { return m_scoresKernel; }
        cl_kernel softmaxKernel() const { return m_softmaxKernel; }
        cl_kernel outputKernel() const { return m_outputKernel; }
        cl_kernel flashKernel() const { return m_flashKernel; }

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

            const std::string kernelSource = readTextFile("kernels/attention.cl");
            const char* source = kernelSource.c_str();
            const std::size_t sourceLength = kernelSource.size();
            m_program = clCreateProgramWithSource(m_context, 1, &source, &sourceLength, &error);
            OPENCL_FAIL(error);

            const std::string buildOptions = "-DTILE_SIZE=" + std::to_string(TILE_SIZE)
                + " -DSOFTMAX_WORKGROUP_SIZE=" + std::to_string(SOFTMAX_WORKGROUP_SIZE)
                + " -DFLASH_WORKGROUP_SIZE=" + std::to_string(FLASH_WORKGROUP_SIZE)
                + " -DMAX_HEAD_DIM=" + std::to_string(MAX_HEAD_DIM);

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

            m_scoresKernel = clCreateKernel(m_program, "computeAttentionScores", &error);
            OPENCL_FAIL(error);
            m_softmaxKernel = clCreateKernel(m_program, "softmaxRows", &error);
            OPENCL_FAIL(error);
            m_outputKernel = clCreateKernel(m_program, "multiplyProbabilitiesByValue", &error);
            OPENCL_FAIL(error);
            m_flashKernel = clCreateKernel(m_program, "flashAttentionForward", &error);
            OPENCL_FAIL(error);

            std::cout << "OpenCL platform: " << getPlatformInfoString(m_platform, CL_PLATFORM_NAME) << '\n';
            std::cout << "OpenCL device: " << getDeviceInfoString(m_device, CL_DEVICE_NAME) << '\n';
            std::cout << "OpenCL C version: " << getDeviceInfoString(m_device, CL_DEVICE_OPENCL_C_VERSION) << '\n';
        }

        cl_platform_id m_platform;
        cl_device_id m_device;
        cl_context m_context;
        cl_command_queue m_queue;
        cl_program m_program;
        cl_kernel m_scoresKernel;
        cl_kernel m_softmaxKernel;
        cl_kernel m_outputKernel;
        cl_kernel m_flashKernel;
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

        ClBuffer(const ClBuffer&) = delete;
        ClBuffer& operator=(const ClBuffer&) = delete;

        cl_mem get() const { return mem_; }

    private:
        cl_mem mem_;
    };

    std::size_t roundUp(std::size_t value, std::size_t multiple)
    {
        return ((value + multiple - 1) / multiple) * multiple;
    }

    void validateAttentionArguments(const Matrix& query, const Matrix& key, const Matrix& value, AttentionMode mode)
    {
        if (query.width() != key.width())
            throw std::invalid_argument("Q and K must have the same head dimension");

        if (key.height() != value.height())
            throw std::invalid_argument("K and V must have the same sequence length");

        if (query.height() != key.height())
            throw std::invalid_argument("Q, K, V must have the same sequence length");

        if (query.width() != value.width())
            throw std::invalid_argument("The dimension of V must be equal to the dimension of Q/K");

        if (mode == AttentionMode::FLASH && query.width() > MAX_HEAD_DIM)
            throw std::invalid_argument("Flash kernel supports head dimension up to MAX_HEAD_DIM");

        if (query.height() > UINT32_MAX || query.width() > UINT32_MAX)
            throw std::overflow_error("OpenCL kernels in this sample use 32-bit dimensions");
    }

    void runSimpleAttention(const Matrix& query, const Matrix& key, const Matrix& value, Matrix& output)
    {
        OpenCLContext& ctx = getOpenCLContext();
        cl_int error = CL_SUCCESS;

        const std::size_t n = query.height();
        const std::size_t d = query.width();
        const std::size_t matrixBytes = n * d * sizeof(float);
        const std::size_t scoreBytes = n * n * sizeof(float);
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));

        ClBuffer qBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, matrixBytes, const_cast<float*>(query.data()), &error));
        OPENCL_FAIL(error);
        ClBuffer kBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, matrixBytes, const_cast<float*>(key.data()), &error));
        OPENCL_FAIL(error);
        ClBuffer vBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, matrixBytes, const_cast<float*>(value.data()), &error));
        OPENCL_FAIL(error);
        ClBuffer scoreBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_WRITE, scoreBytes, nullptr, &error));
        OPENCL_FAIL(error);
        ClBuffer outBuffer(clCreateBuffer(ctx.context(), CL_MEM_WRITE_ONLY, matrixBytes, nullptr, &error));
        OPENCL_FAIL(error);

        const cl_uint n32 = static_cast<cl_uint>(n);
        const cl_uint d32 = static_cast<cl_uint>(d);
        cl_mem qMem = qBuffer.get();
        cl_mem kMem = kBuffer.get();
        cl_mem vMem = vBuffer.get();
        cl_mem scoreMem = scoreBuffer.get();
        cl_mem outMem = outBuffer.get();

        cl_kernel scoresKernel = ctx.scoresKernel();
        OPENCL_FAIL(clSetKernelArg(scoresKernel, 0, sizeof(cl_mem), &qMem));
        OPENCL_FAIL(clSetKernelArg(scoresKernel, 1, sizeof(cl_mem), &kMem));
        OPENCL_FAIL(clSetKernelArg(scoresKernel, 2, sizeof(cl_mem), &scoreMem));
        OPENCL_FAIL(clSetKernelArg(scoresKernel, 3, sizeof(cl_uint), &n32));
        OPENCL_FAIL(clSetKernelArg(scoresKernel, 4, sizeof(cl_uint), &d32));
        OPENCL_FAIL(clSetKernelArg(scoresKernel, 5, sizeof(float), &scale));

        const std::size_t scoreLocal[2] = { TILE_SIZE, TILE_SIZE };
        const std::size_t scoreGlobal[2] = { roundUp(n, TILE_SIZE), roundUp(n, TILE_SIZE) };
        OPENCL_FAIL(clEnqueueNDRangeKernel(ctx.queue(), scoresKernel, 2, nullptr, scoreGlobal, scoreLocal, 0, nullptr, nullptr));

        cl_kernel softmaxKernel = ctx.softmaxKernel();
        OPENCL_FAIL(clSetKernelArg(softmaxKernel, 0, sizeof(cl_mem), &scoreMem));
        OPENCL_FAIL(clSetKernelArg(softmaxKernel, 1, sizeof(cl_uint), &n32));

        const std::size_t softmaxLocal[1] = { SOFTMAX_WORKGROUP_SIZE };
        const std::size_t softmaxGlobal[1] = { n * SOFTMAX_WORKGROUP_SIZE };
        OPENCL_FAIL(clEnqueueNDRangeKernel(ctx.queue(), softmaxKernel, 1, nullptr, softmaxGlobal, softmaxLocal, 0, nullptr, nullptr));

        cl_kernel outputKernel = ctx.outputKernel();
        OPENCL_FAIL(clSetKernelArg(outputKernel, 0, sizeof(cl_mem), &scoreMem));
        OPENCL_FAIL(clSetKernelArg(outputKernel, 1, sizeof(cl_mem), &vMem));
        OPENCL_FAIL(clSetKernelArg(outputKernel, 2, sizeof(cl_mem), &outMem));
        OPENCL_FAIL(clSetKernelArg(outputKernel, 3, sizeof(cl_uint), &n32));
        OPENCL_FAIL(clSetKernelArg(outputKernel, 4, sizeof(cl_uint), &d32));

        const std::size_t outLocal[2] = { TILE_SIZE, TILE_SIZE };
        const std::size_t outGlobal[2] = { roundUp(d, TILE_SIZE), roundUp(n, TILE_SIZE) };
        OPENCL_FAIL(clEnqueueNDRangeKernel(ctx.queue(), outputKernel, 2, nullptr, outGlobal, outLocal, 0, nullptr, nullptr));

        OPENCL_FAIL(clFinish(ctx.queue()));
        OPENCL_FAIL(clEnqueueReadBuffer(ctx.queue(), outBuffer.get(), CL_TRUE, 0, matrixBytes, output.data(), 0, nullptr, nullptr));
    }

    void runFlashAttention(const Matrix& query, const Matrix& key, const Matrix& value, Matrix& output)
    {
        OpenCLContext& ctx = getOpenCLContext();
        cl_int error = CL_SUCCESS;

        const std::size_t n = query.height();
        const std::size_t d = query.width();
        const std::size_t matrixBytes = n * d * sizeof(float);
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));

        ClBuffer qBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, matrixBytes, const_cast<float*>(query.data()), &error));
        OPENCL_FAIL(error);
        ClBuffer kBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, matrixBytes, const_cast<float*>(key.data()), &error));
        OPENCL_FAIL(error);
        ClBuffer vBuffer(clCreateBuffer(ctx.context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, matrixBytes, const_cast<float*>(value.data()), &error));
        OPENCL_FAIL(error);
        ClBuffer outBuffer(clCreateBuffer(ctx.context(), CL_MEM_WRITE_ONLY, matrixBytes, nullptr, &error));
        OPENCL_FAIL(error);

        const cl_uint n32 = static_cast<cl_uint>(n);
        const cl_uint d32 = static_cast<cl_uint>(d);
        cl_mem qMem = qBuffer.get();
        cl_mem kMem = kBuffer.get();
        cl_mem vMem = vBuffer.get();
        cl_mem outMem = outBuffer.get();

        cl_kernel flashKernel = ctx.flashKernel();
        OPENCL_FAIL(clSetKernelArg(flashKernel, 0, sizeof(cl_mem), &qMem));
        OPENCL_FAIL(clSetKernelArg(flashKernel, 1, sizeof(cl_mem), &kMem));
        OPENCL_FAIL(clSetKernelArg(flashKernel, 2, sizeof(cl_mem), &vMem));
        OPENCL_FAIL(clSetKernelArg(flashKernel, 3, sizeof(cl_mem), &outMem));
        OPENCL_FAIL(clSetKernelArg(flashKernel, 4, sizeof(cl_uint), &n32));
        OPENCL_FAIL(clSetKernelArg(flashKernel, 5, sizeof(cl_uint), &d32));
        OPENCL_FAIL(clSetKernelArg(flashKernel, 6, sizeof(float), &scale));

        const std::size_t local[1] = { FLASH_WORKGROUP_SIZE };
        const std::size_t global[1] = { n * FLASH_WORKGROUP_SIZE };
        OPENCL_FAIL(clEnqueueNDRangeKernel(ctx.queue(), flashKernel, 1, nullptr, global, local, 0, nullptr, nullptr));

        OPENCL_FAIL(clFinish(ctx.queue()));
        OPENCL_FAIL(clEnqueueReadBuffer(ctx.queue(), outBuffer.get(), CL_TRUE, 0, matrixBytes, output.data(), 0, nullptr, nullptr));
    }
}


Matrix attention(const Matrix& query, const Matrix& key, const Matrix& value, AttentionMode mode)
{
    validateAttentionArguments(query, key, value, mode);

    Matrix output(query.height(), value.width());

    switch (mode)
    {
    case AttentionMode::SIMPLE:
        runSimpleAttention(query, key, value, output);
        break;

    case AttentionMode::FLASH:
        runFlashAttention(query, key, value, output);
        break;

    default:
        throw std::invalid_argument("Unsupported attention mode");
    }

    return output;
}