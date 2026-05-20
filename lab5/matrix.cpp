#include "matrix.h"


Matrix::Matrix()
    : m_data(), m_h(0), m_w(0) {}

Matrix::Matrix(std::size_t h, std::size_t w)
    : m_data(h * w, 0.0f), m_h(h), m_w(w) {}

Matrix Matrix::full(float val, std::size_t h, std::size_t w)
{
    Matrix fullMatrix(h, w);

    for (std::size_t i = 0; i < h * w; ++i)
        fullMatrix.m_data[i] = val;

    return fullMatrix;
}

Matrix Matrix::random(std::size_t h, std::size_t w, std::uint32_t seed)
{
    Matrix result(h, w);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (float& x : result.m_data)
        x = distribution(generator);

    return result;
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

const float* Matrix::data() const
{
    return m_data.data();
}

float* Matrix::data()
{
    return m_data.data();
}

std::size_t Matrix::height() const
{
    return m_h;
}

std::size_t Matrix::width() const
{
    return m_w;
}
