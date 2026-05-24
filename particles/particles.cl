typedef struct
{
    int x;
    int y;
    int z;
    int w;
} Int4;

uint xorshift(uint* state)
{
    uint x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

float rand01(uint* state)
{
    return (float)(xorshift(state) & 0x00ffffff) / 16777216.0f;
}

float4 respawnPos(uint* rng, float4 center, float4 size)
{
    float rx = rand01(rng) - 0.5f;
    float ry = rand01(rng) - 0.5f;
    float rz = rand01(rng) - 0.5f;
    return (float4)(center.x + rx * size.x, center.y + ry * size.y, center.z + rz * size.z, 0.0f);
}

float4 respawnVel(uint* rng, float4 baseVel)
{
    return (float4)(
        baseVel.x + (rand01(rng) - 0.5f) * 0.65f,
        baseVel.y,
        baseVel.z + (rand01(rng) - 0.5f) * 0.65f,
        0.0f
        );
}

float4 reflectVelocity(float4 v, float4 n, float damping)
{
    return (v - 2.0f * dot(v.xyz, n.xyz) * n) * damping;
}

float4 slideVelocity(float4 v, float4 n, float friction)
{
    float4 normalPart = dot(v.xyz, n.xyz) * n;
    float4 tangentPart = v - normalPart;
    return tangentPart * friction;
}

int3 getCellCoord(float4 p, float4 origin, float cellSize)
{
    return (int3)(
        (int)floor((p.x - origin.x) / cellSize),
        (int)floor((p.y - origin.y) / cellSize),
        (int)floor((p.z - origin.z) / cellSize)
        );
}

int getCellIdCoord(int3 c, Int4 dims)
{
    if (c.x < 0 || c.y < 0 || c.z < 0 || c.x >= dims.x || c.y >= dims.y || c.z >= dims.z)
        return -1;

    return (c.z * dims.y + c.y) * dims.x + c.x;
}

int getCellId(float4 p, float4 origin, float cellSize, Int4 dims)
{
    return getCellIdCoord(getCellCoord(p, origin, cellSize), dims);
}

__kernel void initParticles(
    __global float4* pos,
    __global float4* vel,
    __global float* life,
    __global int* type,
    __global uint* rng,
    int n,
    uint seed)
{
    int i = get_global_id(0);
    if (i >= n)
        return;

    uint state = seed ^ (uint)(i * 747796405u + 2891336453u);
    state = xorshift(&state);

    pos[i] = (float4)(0.0f, -10000.0f, 0.0f, 0.0f);
    vel[i] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    life[i] = -((float)i / EMISSION_RATE);
    type[i] = (i & 1) == 0 ? BOUNCE : ROLL;
    rng[i] = state;
}

__kernel void clearGrid(__global int* cellCount, int cellTotal)
{
    int i = get_global_id(0);
    if (i < cellTotal)
        cellCount[i] = 0;
}

__kernel void buildGrid(
    __global const float4* pos,
    int n,
    __global int* cellCount,
    __global int* cellParticles,
    float4 origin,
    float cellSize,
    Int4 dims)
{
    int i = get_global_id(0);
    if (i >= n)
        return;

    int cellId = getCellId(pos[i], origin, cellSize, dims);
    if (cellId < 0)
        return;

    int index = atomic_inc(&cellCount[cellId]);
    if (index < MAX_PARTICLES_PER_CELL)
        cellParticles[cellId * MAX_PARTICLES_PER_CELL + index] = i;
}

__kernel void collideDifferentTypes(
    __global const float4* pos,
    __global const float4* vel,
    __global float4* nextVel,
    __global const int* type,
    int n,
    __global const int* cellCount,
    __global const int* cellParticles,
    float4 origin,
    float cellSize,
    Int4 dims,
    float radius)
{
    int i = get_global_id(0);
    if (i >= n)
        return;

    float4 p = pos[i];
    float4 v = vel[i];
    float4 impulse = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    int t = type[i];
    int3 c = getCellCoord(p, origin, cellSize);
    float minDist = radius * 2.0f;

    for (int dz = -1; dz <= 1; ++dz)
    {
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                int3 nc = (int3)(c.x + dx, c.y + dy, c.z + dz);
                int cellId = getCellIdCoord(nc, dims);
                if (cellId < 0)
                    continue;

                int count = cellCount[cellId];
                if (count > MAX_PARTICLES_PER_CELL)
                    count = MAX_PARTICLES_PER_CELL;

                for (int k = 0; k < count; ++k)
                {
                    int j = cellParticles[cellId * MAX_PARTICLES_PER_CELL + k];
                    if (j == i || type[j] == t)
                        continue;

                    float4 delta = p - pos[j];
                    float dist = length(delta.xyz);
                    if (dist > 0.0001f && dist < minDist)
                    {
                        float4 normal = delta / dist;
                        float4 otherVel = vel[j];
                        float relNormal = dot((v - otherVel).xyz, normal.xyz);
                        if (relNormal < 0.0f)
                            impulse -= normal * relNormal;
                    }
                }
            }
        }
    }

    v += impulse;
    v.w = 0.0f;
    nextVel[i] = v;
}

bool insideBasket(float4 p, float4 bmin, float4 bmax)
{
    return p.x >= bmin.x && p.x <= bmax.x &&
    p.y >= bmin.y && p.y <= bmax.y &&
    p.z >= bmin.z && p.z <= bmax.z;
}

float4 collideSphere(float4 p, float4* v, int t, float4 center, float radius, float damping, float friction)
{
    float4 delta = p - center;
    float dist = length(delta.xyz);
    if (dist > 0.0001f && dist < radius)
    {
        float4 n = delta / dist;
        p = center + n * radius;
        *v = t == BOUNCE ? reflectVelocity(*v, n, damping) : slideVelocity(*v, n, friction);
    }

    return p;
}

float4 collidePlane(float4 p, float4* v, int t, float4 point, float4 normal, float halfSize, float radius, float damping, float friction)
{
    float3 n3 = normalize(normal.xyz);
    float3 helper = fabs(n3.y) < 0.9f ? (float3)(0.0f, 1.0f, 0.0f) : (float3)(1.0f, 0.0f, 0.0f);
    float3 u = normalize(cross(helper, n3));
    float3 planeV = normalize(cross(n3, u));
    float3 rel = (p - point).xyz;

    float alongU = dot(rel, u);
    float alongV = dot(rel, planeV);
    if (fabs(alongU) > halfSize || fabs(alongV) > halfSize)
        return p;

    float dist = dot(rel, n3);
    if (fabs(dist) < radius)
    {
        float sign = dist >= 0.0f ? 1.0f : -1.0f;
        float4 n = (float4)(n3.x * sign, n3.y * sign, n3.z * sign, 0.0f);
        p += n * (radius - fabs(dist));
        *v = t == BOUNCE ? reflectVelocity(*v, n, damping) : slideVelocity(*v, n, friction);
    }

    return p;
}

float4 collideBlock(float4 p, float4* v, int t, float4 center, float4 halfSize, float damping, float friction)
{
    float4 rel = p - center;
    if (fabs(rel.x) > halfSize.x || fabs(rel.y) > halfSize.y || fabs(rel.z) > halfSize.z)
        return p;

    float dx = halfSize.x - fabs(rel.x);
    float dy = halfSize.y - fabs(rel.y);
    float dz = halfSize.z - fabs(rel.z);
    float4 n = (float4)(0.0f, 1.0f, 0.0f, 0.0f);

    if (dx < dy && dx < dz)
    {
        n = (float4)((rel.x > 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f, 0.0f);
        p.x = center.x + n.x * halfSize.x;
    }
    else if (dy < dz)
    {
        n = (float4)(0.0f, (rel.y > 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f);
        p.y = center.y + n.y * halfSize.y;
    }
    else
    {
        n = (float4)(0.0f, 0.0f, (rel.z > 0.0f) ? 1.0f : -1.0f, 0.0f);
        p.z = center.z + n.z * halfSize.z;
    }

    *v = t == BOUNCE ? reflectVelocity(*v, n, damping) : slideVelocity(*v, n, friction);
    return p;
}

__kernel void updateParticles(
    __global float4* pos,
    __global float4* vel,
    __global float* life,
    __global int* type,
    __global uint* rng,
    volatile __global int* score,
    int n,
    float dt,
    float4 emitterCenter,
    float4 emitterSize,
    float4 emitterVelocity,
    float4 sphereCenter,
    float sphereRadius,
    float4 blockCenter,
    float4 blockHalfSize,
    float4 block2Center,
    float4 block2HalfSize,
    float4 planePoint,
    float4 planeNormal,
    float planeHalfSize,
    float4 basketMin,
    float4 basketMax,
    float particleRadius,
    float respawnY,
    float damping,
    float surfaceFriction,
    float gravity)
{
    int i = get_global_id(0);
    if (i >= n)
        return;

    float4 p = pos[i];
    float4 v = vel[i];
    int t = type[i];
    uint state = rng[i];

    if (life[i] < 0.0f)
    {
        life[i] += dt;
        if (life[i] < 0.0f)
        {
            pos[i] = (float4)(0.0f, -10000.0f, 0.0f, 0.0f);
            vel[i] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
            rng[i] = state;
            return;
        }

        p = respawnPos(&state, emitterCenter, emitterSize);
        v = respawnVel(&state, emitterVelocity);
        life[i] = 4.0f + rand01(&state) * 2.0f;
    }

    v.y -= gravity * dt;
    p += v * dt;
    p.w = 0.0f;
    v.w = 0.0f;
    life[i] -= dt;

    p = collideSphere(p, &v, t, sphereCenter, sphereRadius + particleRadius, damping, surfaceFriction);
    p = collideBlock(p, &v, t, blockCenter, blockHalfSize + (float4)(particleRadius, particleRadius, particleRadius, 0.0f), damping, surfaceFriction);
    p = collideBlock(p, &v, t, block2Center, block2HalfSize + (float4)(particleRadius, particleRadius, particleRadius, 0.0f), damping, surfaceFriction);
    p = collidePlane(p, &v, t, planePoint, planeNormal, planeHalfSize, particleRadius, damping, surfaceFriction);

    bool scored = insideBasket(p, basketMin, basketMax);
    if (scored)
        atomic_inc(score);

    if (scored || life[i] <= 0.0f || p.y < respawnY)
    {
        p = (float4)(0.0f, -10000.0f, 0.0f, 0.0f);
        v = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        life[i] = -(0.35f + rand01(&state) * 2.20f);
    }

    pos[i] = p;
    vel[i] = v;
    rng[i] = state;
}

__kernel void compactActiveParticles(
    __global const float4* pos,
    __global const int* type,
    __global const float* life,
    __global float4* renderPos,
    __global int* renderType,
    __global int* activeCount,
    int n)
{
    int i = get_global_id(0);
    if (i >= n || life[i] <= 0.0f)
        return;

    int outIndex = atomic_inc(activeCount);
    renderPos[outIndex] = pos[i];
    renderType[outIndex] = type[i];
}
