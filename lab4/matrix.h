#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

class Matrix {
public:
    enum MulMode
    {
        SIMPLE,
        SHARED,
        WARP,
        WARP_BROADCAST
    };

    Matrix(std::size_t h, std::size_t w);

    static Matrix full(float val, std::size_t h, std::size_t w);
    Matrix mul(const Matrix& other, MulMode mode) const;

    float at(std::size_t i, std::size_t j) const;
    float& at(std::size_t i, std::size_t j);

    std::size_t height() const;
    std::size_t width() const;

private:
    std::vector<float> m_data;
    std::size_t m_h;
    std::size_t m_w;
};

