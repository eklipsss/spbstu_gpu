#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "matrix.h"
#include "attention.h"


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

double toMB(std::size_t bytes)
{
    return static_cast<double>(bytes) / 1024.0 / 1024.0;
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
                std::cout << std::setw(16 + 12 * visibleCols) << "..." << "\n";

            continue;
        }

        for (std::size_t j = 0; j < cols; ++j)
        {
            const bool skipCol = cols > visibleCols * 2 && j >= visibleCols && j < cols - visibleCols;

            if (skipCol)
            {
                if (j == visibleCols)
                    std::cout << std::setw(12) << "...";

                continue;
            }

            std::cout << std::setw(12) << std::setprecision(5) << std::fixed << matrix.at(i, j);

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

void printMemoryEstimate(std::size_t n, std::size_t d)
{
    const std::size_t qkvBytes = 3 * n * d * sizeof(float);
    const std::size_t outputBytes = n * d * sizeof(float);
    const std::size_t attentionMatrixBytes = n * n * sizeof(float);

    std::cout << "\nEstimated GPU memory:\n";
    std::cout << "Q, K, V:                   " << toMB(qkvBytes) << " MB\n";
    std::cout << "Output:                    " << toMB(outputBytes) << " MB\n";
    std::cout << "Simple attention scores:   " << toMB(attentionMatrixBytes) << " MB\n";
    std::cout << "Flash attention scores:    0 MB\n";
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

void runAttentionTest(const char* testName, std::size_t n, std::size_t d)
{
    Matrix query = Matrix::random(n, d, 1);
    Matrix key = Matrix::random(n, d, 2);
    Matrix value = Matrix::random(n, d, 3);

    Matrix simpleResult;
    Matrix flashResult;

    // чтобы при оценке времени работы не учитывалась инициализация OpenCL
    Matrix warmupQ = Matrix::random(32, d, 11);
    Matrix warmupK = Matrix::random(32, d, 12);
    Matrix warmupV = Matrix::random(32, d, 13);
    Matrix warmupResult = attention(warmupQ, warmupK, warmupV, AttentionMode::FLASH);

    std::cout << "\n\n" << testName << "\n\n";
    std::cout << "N = " << n << ", D = " << d << '\n';
    printMemoryEstimate(n, d);

    const double simpleTime = measureTime([&]() {
        simpleResult = attention(query, key, value, AttentionMode::SIMPLE);
    });

    const double flashTime = measureTime([&]() {
        flashResult = attention(query, key, value, AttentionMode::FLASH);
    });

    const bool vs = areEqual(simpleResult, flashResult);

    std::cout << "\nSize:\n";
    printMatrixSize("Simple Attention output", simpleResult);
    printMatrixSize("Flash Attention output", flashResult);

    std::cout << "\nSimple Attention output:\n\n";
    printMatrix(simpleResult);
    std::cout << "\nFlash Attention output:\n\n";
    printMatrix(flashResult);

    std::cout << "\nCorrectness:\n";
    std::cout << "Simple vs Flash: " << (vs ? "equal" : "NOT equal") << '\n';

    std::cout << "\nTime:\n";
    std::cout << "Simple Attention: " << simpleTime << " ms\n";
    std::cout << "Flash Attention: " << flashTime << " ms\n";
    
    if (flashTime > 0.0)
        std::cout << "Speedup: " << flashTime / simpleTime << "x\n";
}

int main()
{
    try
    {
        std::size_t n = 10000;
        std::size_t d = 64;

        runAttentionTest("Test 1: small input", 512, d);
        runAttentionTest("Test 2: large input", n, d);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return -1;
    }

    return 0;
}
