#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

class Matrix
{
public:

    Matrix();
    Matrix(std::size_t h, std::size_t w);

    static Matrix full(float val, std::size_t h, std::size_t w);
    static Matrix random(std::size_t h, std::size_t w, std::uint32_t seed = 42);

    float at(std::size_t i, std::size_t j) const;
    float& at(std::size_t i, std::size_t j);

    const float* data() const;
    float* data();

    std::size_t height() const;
    std::size_t width() const;

private:
    std::vector<float> m_data;
    std::size_t m_h;
    std::size_t m_w;
};