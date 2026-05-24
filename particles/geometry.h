#pragma once

#include <cmath>


constexpr int BOUNCE = 0; 
constexpr int ROLL = 1; 
constexpr int MAX_PARTICLES_PER_CELL = 64;
constexpr float EMISSION_RATE = 160.0f;
constexpr float PLANE_HALF_SIZE = 7.0f;

struct float3
{
    float x, y, z;
};

struct int3
{
    int x, y, z;
};

struct float4
{
    float x, y, z, w;
};

struct int4
{
    int x, y, z, w;
};

inline float4 make_float4(float3 v, float w = 0.0f)
{
    return float4{v.x, v.y, v.z, w};
}

inline int4 make_int4(int3 v, int w = 0)
{
    return int4{v.x, v.y, v.z, w};
}

inline float3 operator+(float3 a, float3 b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline float3 operator-(float3 a, float3 b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline float3 operator*(float3 a, float s)
{
    return {a.x * s, a.y * s, a.z * s};
}

inline float3 operator/(float3 a, float s)
{
    return {a.x / s, a.y / s, a.z / s};
}

inline float3 normalize(float3 a)
{
    float length = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    return length < 1e-6f ? float3{0.0f, 1.0f, 0.0f} : a / length;
}

inline float3 cross(float3 a, float3 b)
{
    return float3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

struct Sphere
{
    float3 center;
    float radius;
};

struct Block
{
    float3 center;
    float3 halfSize;
};

struct Plane
{
    float3 point;
    float3 normal;
};

struct Basket
{
    float3 minPoint;
    float3 maxPoint;
};

struct Emitter
{
    float3 center;
    float3 size;
    float3 spawnVelocity;
};

struct SceneObjects
{
    Sphere sphere;
    Block block1;
    Block block2;
    Plane plane;
    Basket basket;
};

struct SimulationSettings
{
    int particleCount;
    int targetScore;
    float gameDuration;
    float particleRadius;
    float respawnY;
    float damping;
    float surfaceFriction;
    float gravity;
};

struct Grid
{
    float3 origin;
    float cellSize;
    int3 dims;
};
