#if CL_ENABLE_KHR_SUBGROUPS
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

__kernel void simpleMatMul(
    __global const float* a,
    __global const float* b,
    __global float* c,
    const uint l,
    const uint m,
    const uint n)
{
    const uint cCol = get_global_id(0);
    const uint cRow = get_global_id(1);

    if (cRow >= l || cCol >= n)
        return;

    float sum = 0.0f;
    for (uint i = 0; i < m; ++i)
        sum += a[cRow * m + i] * b[i * n + cCol];

    c[cRow * n + cCol] = sum;
}

__kernel void tiledMatMul(
    __global const float* a,
    __global const float* b,
    __global float* c,
    const uint l,
    const uint m,
    const uint n)
{
    const uint cCol = get_global_id(0);
    const uint cRow = get_global_id(1);
    const uint tileCol = get_local_id(0);
    const uint tileRow = get_local_id(1);

    __local float aTile[TILE_SIZE][TILE_SIZE];
    __local float bTile[TILE_SIZE][TILE_SIZE + 1];

    float cVal = 0.0f;
    const uint tileCount = (m + TILE_SIZE - 1) / TILE_SIZE;

    for (uint tileId = 0; tileId < tileCount; ++tileId)
    {
        const uint aCol = tileId * TILE_SIZE + tileCol;
        const uint bRow = tileId * TILE_SIZE + tileRow;

        aTile[tileRow][tileCol] = (cRow < l && aCol < m) ? a[cRow * m + aCol] : 0.0f;
        bTile[tileRow][tileCol] = (bRow < m && cCol < n) ? b[bRow * n + cCol] : 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint i = 0; i < TILE_SIZE; ++i)
            cVal += aTile[tileRow][i] * bTile[i][tileCol];

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (cRow < l && cCol < n)
        c[cRow * n + cCol] = cVal;
}

#if CL_HAS_SUBGROUPS

__kernel void warpMatMul(
    __global const float* a,
    __global const float* b,
    __global float* c,
    const uint l,
    const uint m,
    const uint n)
{
    const uint cCol = get_group_id(0);
    const uint cRow = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    const uint laneCount = get_sub_group_size();

    float sum = 0.0f;

    if (cRow < l && cCol < n)
    {
        for (uint i = lane; i < m; i += laneCount)
            sum += a[cRow * m + i] * b[i * n + cCol];
    }

    sum = sub_group_reduce_add(sum);

    if (lane == 0 && cRow < l && cCol < n)
        c[cRow * n + cCol] = sum;
}

__kernel void warpBroadcastMatMul(
    __global const float* a,
    __global const float* b,
    __global float* c,
    const uint l,
    const uint m,
    const uint n)
{
    const uint cCol = get_global_id(0);
    const uint cRow = get_global_id(1);
    const uint lane = get_sub_group_local_id();

    float cVal = 0.0f;

    for (uint i = 0; i < m; ++i)
    {
        float aVal = 0.0f;

        if (lane == 0 && cRow < l)
            aVal = a[cRow * m + i];

        aVal = sub_group_broadcast(aVal, 0);

        if (cRow < l && cCol < n)
            cVal += aVal * b[i * n + cCol];
    }

    if (cRow < l && cCol < n)
        c[cRow * n + cCol] = cVal;
}

#endif
