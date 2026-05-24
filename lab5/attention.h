#pragma once

#include "matrix.h"

enum class AttentionMode
{
    SIMPLE,
    FLASH
};

Matrix attention(
    const Matrix& query,
    const Matrix& key,
    const Matrix& value,
    AttentionMode mode
);