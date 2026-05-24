cbuffer SceneCB : register(b0)
{
    row_major float4x4 gMvp;
    float gPointSize;
    float3 gLightDir;
};

struct VSInput
{
    float3 pos : POSITION;
    float4 color : COLOR0;
    float3 normal : NORMAL0;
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
    output.pos = mul(float4(input.pos, 1.0f), gMvp);
    output.color = input.color;
    output.normal = input.normal;
    return output;
}
