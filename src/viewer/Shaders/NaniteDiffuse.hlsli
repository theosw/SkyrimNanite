// SATL uses one logical slice index across two SM5 texture arrays.
// Only logical slice zero is reserved. The second array starts with real data.
Texture2DArray<float4> DiffuseAtlas : register(t10);
Texture2DArray<float4> OverflowAtlas : register(t11);
SamplerState LinearWrap : register(s0);

#ifdef SNAN_NANITE_COMMON_HLSLI
#if !defined(FX_PASS)
#include "DistantSun.hlsli"
#endif
Texture2D<float> TerrainCurrent : register(t14);
Texture2D<float> TerrainPrevious : register(t15);

float TerrainLight(float3 worldPos, float2 edge, float horizonDrop)
{
    const float2 uv = worldPos.xy * TerrainScaleBias.xy + TerrainScaleBias.zw;
    float light = 1.0f;
    // Avoid sampling the other side of the map with the shared wrap sampler.
    [branch]
    if (TerrainScaleBias.x > 0.0f && all(abs(uv - 0.5f) <= 0.5f - 128.0f * TerrainScaleBias.xy))
    {
        const float current = TerrainCurrent.SampleLevel(LinearWrap, uv, 0) * 131070.0f - 65536.0f;
        // A grass bias belongs only to the coarse terrain horizon. Moving
        // the receiver in light space would displace nearby caster shadows.
        const float height = worldPos.z - horizonDrop;
        light = 1.0f - smoothstep(edge.x, edge.y, current - height);
        [branch]
        if (TerrainBlend < 1.0f)
        {
            const float previous = TerrainPrevious.SampleLevel(LinearWrap, uv, 0) * 131070.0f - 65536.0f;
            light = lerp(1.0f - smoothstep(edge.x, edge.y, previous - height), light, TerrainBlend);
        }
    }
#if !defined(FX_PASS) && !defined(DISTANT_SUN_CASTER)
    light = min(light, DistantSunLight(worldPos));
#endif
    return light;
}

float TerrainLight(float3 worldPos)
{
    return TerrainLight(worldPos, float2(32.0f, 224.0f), 0.0f);
}
#endif

float4 SampleDiffuseAtlasGrad(float2 uv, uint slice, float2 dx, float2 dy)
{
    float4 texel;
    [branch]
    if (slice >= 2048u)
        texel = OverflowAtlas.SampleGrad(LinearWrap, float3(uv, slice - 2048u), dx, dy);
    else
        texel = DiffuseAtlas.SampleGrad(LinearWrap, float3(uv, slice), dx, dy);
    return texel;
}

float4 SampleDiffuseAtlas(float2 uv, uint slice, float footprint = 1.0f)
{
    // Adjacent pixels can use different arrays. Compute gradients before branching.
    return SampleDiffuseAtlasGrad(uv, slice, ddx(uv) * footprint, ddy(uv) * footprint);
}
