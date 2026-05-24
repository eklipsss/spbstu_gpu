cbuffer SceneCB : register(b0)
{
    row_major float4x4 gMvp;
    float gPointSize;
    float3 gLightDir;
};

struct VSInput
{
    float3 localPos : POSITION;
    float4 color : COLOR0;
    float3 normal : NORMAL0;
    float3 instancePos : INSTANCEPOS0;
    int instanceType : INSTANCETYPE0;
};

struct PSInput
{
    float4 pos : SV_POSITION;
    float4 color : COLOR0;
    float3 normal : NORMAL0;
};

PSInput main(VSInput input)
{
    PSInput output;

    float3 worldPos = input.instancePos + input.localPos * gPointSize;
    output.pos = mul(float4(worldPos, 1.0f), gMvp);

    if (input.instanceType == 0)
        output.color = float4(1.0f, 20.0f / 255.0f, 147.0f / 255.0f, 0.92f) * input.color;

    else
        output.color = float4(173.0f / 255.0f, 1.0f, 47.0f / 255.0f, 0.92f) * input.color;

    output.normal = input.normal;
    return output;
}
