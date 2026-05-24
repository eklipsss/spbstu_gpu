#pragma once

#include <CL/cl.h>
#include <stdexcept>
#include <string>

class OpenCLException : public std::runtime_error
{
public:
    explicit OpenCLException(const std::string& message);

    static void throwIfFailed(cl_int error, const char* expression, unsigned int line);
    static const char* errorToString(cl_int error) noexcept;
};

#define OPENCL_FAIL(expr) OpenCLException::throwIfFailed((expr), #expr, __LINE__)
