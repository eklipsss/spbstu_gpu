#define NEG_INF (-3.4028234663852886e38f)

__kernel void computeAttentionScores(
    __global const float* q,
    __global const float* k,
    __global float* scores,
    const uint n,
    const uint d,
    const float scale)
{
    const uint col = get_global_id(0);
    const uint row = get_global_id(1);

    if (row >= n || col >= n)
        return;

    float sum = 0.0f;
    for (uint t = 0; t < d; ++t)
        sum += q[row * d + t] * k[col * d + t];

    scores[row * n + col] = sum * scale;
}

__kernel void softmaxRows(
    __global float* scores,
    const uint n)
{
    const uint row = get_group_id(0);
    const uint tid = get_local_id(0);
    const uint localSize = get_local_size(0);

    __local float localData[SOFTMAX_WORKGROUP_SIZE];

    float maxValue = NEG_INF;
    for (uint col = tid; col < n; col += localSize)
        maxValue = fmax(maxValue, scores[row * n + col]);

    localData[tid] = maxValue;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = localSize / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            localData[tid] = fmax(localData[tid], localData[tid + stride]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float rowMax = localData[0];

    float sumValue = 0.0f;
    for (uint col = tid; col < n; col += localSize)
        sumValue += exp(scores[row * n + col] - rowMax);

    localData[tid] = sumValue;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = localSize / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            localData[tid] += localData[tid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float rowSum = localData[0];

    for (uint col = tid; col < n; col += localSize)
        scores[row * n + col] = exp(scores[row * n + col] - rowMax) / rowSum;
}

__kernel void multiplyProbabilitiesByValue(
    __global const float* probabilities,
    __global const float* v,
    __global float* out,
    const uint n,
    const uint d)
{
    const uint dim = get_global_id(0);
    const uint row = get_global_id(1);

    if (row >= n || dim >= d)
        return;

    float sum = 0.0f;
    for (uint col = 0; col < n; ++col)
        sum += probabilities[row * n + col] * v[col * d + dim];

    out[row * d + dim] = sum;
}

__kernel void flashAttentionForward(
    __global const float* q,
    __global const float* k,
    __global const float* v,
    __global float* out,
    const uint n,
    const uint d,
    const float scale)
{
    const uint row = get_group_id(0);
    const uint tid = get_local_id(0);
    const uint localSize = get_local_size(0);

    __local float qTile[MAX_HEAD_DIM];
    __local float reduction[FLASH_WORKGROUP_SIZE];

    if (row >= n || d > MAX_HEAD_DIM)
        return;

    if (tid < d)
        qTile[tid] = q[row * d + tid];
    barrier(CLK_LOCAL_MEM_FENCE);

    float m = NEG_INF;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint col = 0; col < n; ++col)
    {
        float part = 0.0f;
        if (tid < d)
            part = qTile[tid] * k[col * d + tid];

        reduction[tid] = part;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint stride = localSize / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                reduction[tid] += reduction[tid + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        const float score = reduction[0] * scale;
        const float newM = fmax(m, score);
        const float oldScale = exp(m - newM);
        const float newScale = exp(score - newM);
        const float newL = l * oldScale + newScale;

        if (tid < d)
            acc = acc * oldScale + newScale * v[col * d + tid];

        m = newM;
        l = newL;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid < d)
        out[row * d + tid] = acc / l;
}
