#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "Matrix.h"


Matrix cpuMul(const Matrix& a, const Matrix& b)
{
    Matrix c(a.height(), b.width());

    for (std::size_t i = 0; i < a.height(); ++i)
    {
        for (std::size_t j = 0; j < b.width(); ++j)
        {
            float sum = 0.0f;

            for (std::size_t k = 0; k < a.width(); ++k)
                sum += a.at(i, k) * b.at(k, j);

            c.at(i, j) = sum;
        }
    }

    return c;
}

bool areEqual(const Matrix& a, const Matrix& b, float eps = 1e-4f)
{
    if (a.height() != b.height() || a.width() != b.width())
        return false;

    for (std::size_t i = 0; i < a.height(); ++i)
    {
        for (std::size_t j = 0; j < a.width(); ++j)
        {
            if (std::abs(a.at(i, j) - b.at(i, j)) > eps)
                return false;
        }
    }

    return true;
}

void printMatrix(const Matrix& matrix, std::size_t visibleRows = 2, std::size_t visibleCols = 2)
{
    const std::size_t rows = matrix.height();
    const std::size_t cols = matrix.width();

    for (std::size_t i = 0; i < rows; ++i)
    {
        const bool skipRow = rows > visibleRows * 2 && i >= visibleRows && i < rows - visibleRows;

        if (skipRow)
        {
            if (i == visibleRows)
                std::cout << std::setw(8 + 10 * visibleCols) << "..." << "\n";

            continue;
        }

        for (std::size_t j = 0; j < cols; ++j)
        {
            const bool skipCol = cols > visibleCols * 2 && j >= visibleCols && j < cols - visibleCols;

            if (skipCol)
            {
                if (j == visibleCols)
                    std::cout << std::setw(8) << "...";

                continue;
            }

            std::cout << std::setw(8) << matrix.at(i, j);

            if (j + 1 < cols)
                std::cout << " |";
        }

        std::cout << '\n';
    }
}

void printMatrixSize(const char* name, const Matrix& matrix)
{
    std::cout << name << ": " << matrix.height() << " x " << matrix.width() << '\n';
}

template <typename Func>
double measureTime(Func func)
{
    const auto start = std::chrono::high_resolution_clock::now();

    func();

    const auto end = std::chrono::high_resolution_clock::now();

    const std::chrono::duration<double, std::milli> elapsed = end - start;
    return elapsed.count();
}

void runTest(const char* testName, std::size_t aHeight, std::size_t commonSize, std::size_t bWidth)
{
    Matrix a = Matrix::full(1.0f, aHeight, commonSize);
    Matrix b = Matrix::full(1.0f, commonSize, bWidth);

    Matrix gpuSimpleResult(1, 1);
    Matrix gpuSharedResult(1, 1);
    Matrix gpuWarpResult(1, 1);
    Matrix gpuWarpBroadcastResult(1, 1);
    Matrix cpuResult(1, 1);

    //чтобы при оценке времени работы не учитывалась инициализация OpenCL
    gpuSimpleResult = a.mul(b, Matrix::MulMode::SIMPLE);

    const double simpleTime = measureTime([&]() { gpuSimpleResult = a.mul(b, Matrix::MulMode::SIMPLE); });
    const double sharedTime = measureTime([&]() { gpuSharedResult = a.mul(b, Matrix::MulMode::SHARED); });
    const double warpTime = measureTime([&]() { gpuWarpResult = a.mul(b, Matrix::MulMode::WARP); });
    const double warpBroadcastTime = measureTime([&]() { gpuWarpBroadcastResult = a.mul(b, Matrix::MulMode::WARP_BROADCAST); });
    const double cpuTime = measureTime([&]() { cpuResult = cpuMul(a, b); });

    std::cout << "\n\n" << testName << "\n\n";

    printMatrixSize("A", a);
    printMatrixSize("B", b);
    printMatrixSize("CPU result C", cpuResult);
    printMatrixSize("GPU Simple result C", gpuSimpleResult);
    printMatrixSize("GPU Shared result C", gpuSharedResult);
    printMatrixSize("GPU Warp result C", gpuWarpResult);
    printMatrixSize("GPU Warp Broadcast result C", gpuWarpBroadcastResult);
    

    std::cout << "\nGPU Simple result C:\n";
    printMatrix(gpuSimpleResult);

    std::cout << "\nGPU Shared result C:\n";
    printMatrix(gpuSharedResult);

    std::cout << "\nGPU Warp result C:\n";
    printMatrix(gpuWarpResult);

    std::cout << "\nGPU Warp Broadcast result C:\n";
    printMatrix(gpuWarpBroadcastResult);

    std::cout << "\nCPU result C:\n";
    printMatrix(cpuResult);

    std::cout << '\n';

    const bool simpleVsCpu = areEqual(gpuSimpleResult, cpuResult);
    const bool sharedVsCpu = areEqual(gpuSharedResult, cpuResult);
    const bool warpVsCpu = areEqual(gpuWarpResult, cpuResult);
    const bool warpBroadcastVsCpu = areEqual(gpuWarpBroadcastResult, cpuResult);

    std::cout << "\nCorrectness:\n";
    std::cout << "GPU Simple vs CPU:         " << (simpleVsCpu ? "equal" : "NOT equal") << '\n';
    std::cout << "GPU Shared vs CPU:         " << (sharedVsCpu ? "equal" : "NOT equal") << '\n';
    std::cout << "GPU Warp vs CPU:           " << (warpVsCpu ? "equal" : "NOT equal") << '\n';
    std::cout << "GPU Warp Broadcast vs CPU: " << (warpBroadcastVsCpu ? "equal" : "NOT equal") << '\n';

    std::cout << "\nTime:\n";
    std::cout << "CPU:                " << cpuTime << " ms\n";
    std::cout << "GPU Simple:         " << simpleTime << " ms\n";
    std::cout << "GPU Shared:         " << sharedTime << " ms\n";
    std::cout << "GPU Warp:           " << warpTime << " ms\n";
    std::cout << "GPU Warp Broadcast: " << warpBroadcastTime << " ms\n";
}

void runGpuСomparisonTest(const char* testName, std::size_t aHeight, std::size_t commonSize, std::size_t bWidth)
{
    Matrix a = Matrix::full(1.0f, aHeight, commonSize);
    Matrix b = Matrix::full(1.0f, commonSize, bWidth);

    Matrix gpuSimpleResult(1, 1);
    Matrix gpuSharedResult(1, 1);
    Matrix gpuWarpResult(1, 1);
    Matrix gpuWarpBroadcastResult(1, 1);

    const double simpleTime = measureTime([&]() { gpuSimpleResult = a.mul(b, Matrix::MulMode::SIMPLE); });
    const double sharedTime = measureTime([&]() { gpuSharedResult = a.mul(b, Matrix::MulMode::SHARED); });
    const double warpTime = measureTime([&]() { gpuWarpResult = a.mul(b, Matrix::MulMode::WARP); });
    const double warpBroadcastTime = measureTime([&]() { gpuWarpBroadcastResult = a.mul(b, Matrix::MulMode::WARP_BROADCAST); });

    std::cout << "\n\n" << testName << "\n\n";

    printMatrixSize("A", a);
    printMatrixSize("B", b);
    printMatrixSize("GPU Simple result C", gpuSimpleResult);
    printMatrixSize("GPU Shared result C", gpuSharedResult);
    printMatrixSize("GPU Warp result C", gpuWarpResult);
    printMatrixSize("GPU Warp Broadcast result C", gpuWarpBroadcastResult);

    std::cout << "\nGPU Simple result C:\n";
    printMatrix(gpuSimpleResult);

    std::cout << "\nGPU Shared result C:\n";
    printMatrix(gpuSharedResult);

    std::cout << "\nGPU Warp result C:\n";
    printMatrix(gpuWarpResult);

    std::cout << "\nGPU Warp Broadcast result C:\n";
    printMatrix(gpuWarpBroadcastResult);

    const bool simpleVsShared = areEqual(gpuSimpleResult, gpuSharedResult);
    const bool simpleVsWarp = areEqual(gpuSimpleResult, gpuWarpResult);
    const bool simpleVsWarpBroadcast = areEqual(gpuSimpleResult, gpuWarpBroadcastResult);

    std::cout << "\nCorrectness:\n";
    std::cout << "GPU Simple vs GPU Shared:         " << (simpleVsShared ? "equal" : "NOT equal") << '\n';
    std::cout << "GPU Simple vs GPU Warp:           " << (simpleVsWarp ? "equal" : "NOT equal") << '\n';
    std::cout << "GPU Simple vs GPU Warp Broadcast: " << (simpleVsWarpBroadcast ? "equal" : "NOT equal") << '\n';

    std::cout << "\nTime:\n";
    std::cout << "GPU Simple:         " << simpleTime << " ms\n";
    std::cout << "GPU Shared:         " << sharedTime << " ms\n";
    std::cout << "GPU Warp:           " << warpTime << " ms\n";
    std::cout << "GPU Warp Broadcast: " << warpBroadcastTime << " ms\n";
}

int main()
{
    try
    {
        // TILE_SIZE = 16
        // A: 512 x 256, B: 256 x 512, C: 512 x 512
        runTest("Test 1: sizes are multiples of TILE_SIZE", 512, 256, 512);

        // A: 513 x 257, B: 257 x 511, C: 513 x 511
        runTest("Test 2: sizes are not multiples of TILE_SIZE", 513, 257, 511);

        // A: 1024 x 1024, B: 1024 x 1024, C: 1024 x 1024
        runGpuСomparisonTest("Test 3: GPU Simple vs Shared vs Warp vs Warp Broadcast Comparison (large matrices)", 1024, 1024, 1024);

        // A: 32 x 65536, B: 65536 x 32, C: 32 x 32
        runGpuСomparisonTest("Test 4: GPU Simple vs Shared vs Warp vs Warp Broadcast Comparison (long dot products, small output matrix)", 32, 65536, 32);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return -1;
    }

    return 0;
}
