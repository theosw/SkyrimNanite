// SkyrimNanite - distant transparent & emissive FX overlay pass (vs_5_0 / ps_5_0).
// Renders water, fire, lamp and window effects strictly depth-read-only
// after CompositeIntoSkyrim (standard-Z) or standalone opaque/grass pass (reverse-Z).

#include "NaniteCommon.hlsli"
#include "NaniteDiffuse.hlsli"

#define FX_FLAG_ADDITIVE        1u
#define FX_FLAG_DOUBLE_SIDED    2u
#define FX_FLAG_GREYSCALE_COLOR 4u
#define FX_FLAG_GREYSCALE_ALPHA 8u
#define FX_FLAG_USE_FALLOFF     16u
#define FX_FLAG_FALLOFF_COLOR   32u
#define FX_FLAG_LIT             64u
#define FX_FLAG_CLAMP_U         128u
#define FX_FLAG_CLAMP_V         256u
#define FX_FLAG_VERTEX_COLOR    512u
#define FX_FLAG_VERTEX_ALPHA    1024u
#define FX_FLAG_OPAQUE_EMISSIVE 2048u
#define FX_FLAG_GLOW_MAP        4096u
#define FX_FLAG_BILLBOARD_Z     8192u
#define FX_FLAG_EXTERNAL_WINDOW 16384u
#define FX_FLAG_LAMP_GLOW       32768u

struct FxGpuVertex // 36 bytes (mirrors world::FxVertex)
{
    float3 pos;
    float3 normal;
    float2 uv;
    uint   colorRgba8;
};

struct FxGpuMaterial // 64 bytes (mirrors world::FxMaterial)
{
    uint   flags;
    uint   sourceSlice;
    uint   greyscaleSlice;
    float  alphaThreshold;
    float4 baseColor;
    float  baseColorScale;
    float2 uvScroll;
    float  pad;
    float4 falloff; // startAngleCos, stopAngleCos, startOpacity, stopOpacity
};

struct FxDrawInstance // 64 bytes (mirrors viewer::FxDrawInstanceGpu)
{
    float4 world0;
    float4 world1;
    float4 world2;
    float3 pivot;
    uint   materialAndFade; // low 16: materialIndex, high 16: f16 maxDistance
};

StructuredBuffer<FxDrawInstance> FxInstances : register(t2);
#if FX_CULL
#include "StereoCommon.hlsli"
struct FxBatch
{
    float3 lo; uint first;
    float3 hi; uint count;
    uint indices; uint offset; uint2 pad;
};
cbuffer FxCullCB : register(b2)
{
    row_major float4x4 FxViewProj;
    float3 FxOrigin;
    uint FxReversed;
    float2 FxSize;
    float2 FxCorner;
    FxBatch Batches[64];
};
Texture2D<float> MainDepth : register(t0);
Texture2D<float> CopyDepth : register(t1);
RWStructuredBuffer<uint4> VisibleFx : register(u0);
RWByteAddressBuffer FxArgs : register(u1);

bool CanSeeFx(FxBatch batch, FxDrawInstance inst)
{
    float2 lo = FxSize, hi = 0;
    float nearest = FxReversed ? 0 : 1;
    [unroll] for (uint i = 0; i < 8; ++i)
    {
        const float4 v = float4((i & 1) ? batch.hi.x : batch.lo.x,
                                (i & 2) ? batch.hi.y : batch.lo.y,
                                (i & 4) ? batch.hi.z : batch.lo.z, 1);
        const float3 world = float3(dot(inst.world0,v), dot(inst.world1,v), dot(inst.world2,v));
        const float4 clip = mul(float4(world - FxOrigin, 1), FxViewProj);
        if (clip.w < 8192 || clip.z < 0 || clip.z > clip.w) return true;
        const float3 ndc = clip.xyz / clip.w;
        const float2 p = (ndc.xy * float2(.5, -.5) + .5) * FxSize;
        lo = min(lo, p);
        hi = max(hi, p);
        nearest = FxReversed ? max(nearest, ndc.z) : min(nearest, ndc.z);
    }
    // Bound the scan for large effects. Keep a pixel border and a generous
    // depth tolerance for raster snapping, transforms, and D24 quantization.
    const int2 start = int2(max(0, floor(lo) - 1));
    const int2 end = int2(min(FxSize, ceil(hi) + 1));
    if (any(end - start > 16)) return true;
    [loop] for (int y = start.y; y < end.y; ++y)
        [loop] for (int x = start.x; x < end.x; ++x)
        {
            const int3 at = EyeDepthTexel(int2(x, y), int2(FxCorner));
            const float a = MainDepth.Load(at), b = CopyDepth.Load(at);
            if (FxReversed ? min(a,b) <= nearest + 2e-6f : max(a,b) >= nearest - 2e-6f)
                return true;
        }
    return false;
}

// One group per expensive submesh. A prefix popcount retains blend order.
groupshared uint visible[4];
[numthreads(128, 1, 1)]
void CSCullFx(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
    const FxBatch batch = Batches[gid.x];
    if (lane < 4) visible[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint word = lane >> 5, bit = 1u << (lane & 31);
    bool keep = false;
    [branch] if (lane < batch.count)
        keep = CanSeeFx(batch, FxInstances[batch.first + lane]);
    if (keep) InterlockedOr(visible[word], bit);
    GroupMemoryBarrierWithGroupSync();
    uint total = 0, rank = countbits(visible[word] & (bit - 1u));
    [unroll] for (uint i = 0; i < 4; ++i)
    {
        const uint n = countbits(visible[i]);
        if (i < word) rank += n;
        total += n;
    }
    if (keep) VisibleFx[batch.first + rank] = uint4(batch.first + lane, 0, 0, 0);
    if (!lane)
    {
        FxArgs.Store4(gid.x * 20, uint4(batch.indices, total, batch.offset, 0));
        FxArgs.Store(gid.x * 20 + 16, 0);
    }
}
#else
cbuffer NaniteEmittanceCB : register(b3)
{
    float4 EmittanceColors[256];
};

cbuffer FxPassCB : register(b2)
{
    row_major float4x4 FxViewProj; // Camera-relative (around FxOrigin) when FxCameraRelative != 0, else world-space
    float3 FxOrigin;
    float  FxTime;
    uint   FxCameraRelative;
    uint   FxVertexOffset;
    uint   FxInstanceBase;
    uint   FxCompacted;
};

StructuredBuffer<FxGpuVertex>    FxVertices  : register(t0);
StructuredBuffer<FxGpuMaterial>  FxMaterials : register(t1);
StructuredBuffer<uint4> FxVisible : register(t3);
StructuredBuffer<NaniteInstance> Instances : register(t4);
StructuredBuffer<InstanceBounds> Bounds : register(t5);
StructuredBuffer<uint> CellMask : register(t6);
#include "NanitePlacement.hlsli"
Texture2DArray<float4>           FxAtlas     : register(t3);
SamplerState                     LinearClamp : register(s1);

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 normal   : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    float4 color    : TEXCOORD3;
    nointerpolation uint matIdx : TEXCOORD4;
    nointerpolation float maxDist : TEXCOORD5;
    float  clipDist : SV_ClipDistance0;
};

VSOut VSMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    const FxGpuVertex v = FxVertices[FxVertexOffset + vertexId];
    uint slot = FxInstanceBase + instanceId;
    [branch] if (FxCompacted) slot = FxVisible[slot].x;
    const FxDrawInstance inst = FxInstances[slot];
    const uint matIdx = inst.materialAndFade & 0xFFFFu;
    const FxGpuMaterial mat = FxMaterials[matIdx];

    float3 localPos = v.pos;
    float3 localNorm = v.normal;

    float3 worldPos;
    float3 worldNorm;
    [branch]
    if ((mat.flags & FX_FLAG_BILLBOARD_Z) != 0u)
    {
        const float4 pPivot = float4(inst.pivot, 1.0f);
        const float3 worldPivot = float3(dot(inst.world0, pPivot), dot(inst.world1, pPivot), dot(inst.world2, pPivot));
        const float sx = length(inst.world0.xyz);
        const float sz = length(inst.world2.xyz);
        const float3 rel = localPos - inst.pivot;
        float2 toCam = CameraPos.xy - worldPivot.xy;
        const float len2 = dot(toCam, toCam);
        const float2 fwd = len2 > 1e-6f ? (toCam * rsqrt(len2)) : float2(0.0f, -1.0f);
        // Rotate authored -Y toward the camera. Keep a right-handed basis:
        // mirroring X culls single-sided flames and flattening Y loses discs.
        const float2 right = float2(-fwd.y, fwd.x);
        worldPos = worldPivot + float3((right * rel.x - fwd * rel.y) * sx, rel.z * sz);
        worldNorm = float3(right * localNorm.x - fwd * localNorm.y, localNorm.z);
    }
    else
    {
        const float4 p1 = float4(localPos, 1.0f);
        worldPos = float3(dot(inst.world0, p1), dot(inst.world1, p1), dot(inst.world2, p1));
        worldNorm = float3(dot(inst.world0.xyz, localNorm), dot(inst.world1.xyz, localNorm), dot(inst.world2.xyz, localNorm));
        const float nLen = dot(worldNorm, worldNorm);
        worldNorm = nLen > 1e-8f ? worldNorm * rsqrt(nLen) : float3(0.0f, 0.0f, 1.0f);
    }

    const float3 projPos = FxCameraRelative != 0u ? (worldPos - FxOrigin) : worldPos;
    VSOut o;
    o.position = mul(float4(projPos, 1.0f), FxViewProj);
    o.worldPos = worldPos;
    o.normal = worldNorm;
    o.uv = v.uv;
    o.color = UnpackRgba8(v.colorRgba8);
    // A window has no billboard transform. Its spare pivot.x carries the
    // same placement index as NaniteDraw's textured panes.
    if (mat.flags & FX_FLAG_EXTERNAL_WINDOW)
    {
        const int source = int(inst.pivot.x);
        o.color.rgb *= source < 0 ? WindowGlow.rgb : EmittanceColors[source & 255].rgb;
        // The textured overlay is for night only. Some XEMI regions have
        // non-black daytime colours for the glass beneath it.
        if (mat.sourceSlice != 0u)
            o.color.rgb *= saturate(WindowGlow.r);
        const uint owner = asuint(inst.pivot.y);
        [branch] if (owner < InstanceCount)
        {
            const InstanceBounds b = Bounds[owner];
            const bool enabled = b.condition == 0u || (CellMask[b.condition >> 5] & (1u << (b.condition & 31u))) != 0u;
            o.color.rgb *= enabled ? OwnerWeight(b, owner) : 0.0f;

            // Match NaniteDraw's 0.2% depth pull in the target projection.
            // Moving only the wall brings it through the recessed glow panes.
            // Projecting the eye gives the correct sign for either Z direction.
            const float closer = ObjectDepthPull(worldPos);
            const float3 eye = FxCameraRelative != 0u ? CameraPos - FxOrigin : CameraPos;
            o.position.z += mul(float4(eye, 1.0f), FxViewProj).z * closer / (1.0f - closer);
        }
    }
    o.matIdx = matIdx;
    o.maxDist = max(f16tof32(inst.materialAndFade >> 16u) * 16.0f, 10000.0f);
    o.clipDist = EnableClipPlane != 0u ? dot(float4(worldPos, 1.0f), ClipPlane) : 1.0f;
    return o;
}

float ComputeFogFactor(float dist)
{
    if (FogMode == FOG_MODE_SKYRIM)
    {
        const float t = saturate((dist - FogNear) / max(FogFar - FogNear, 1e-3f));
        return min(pow(abs(t), max(FogPower, 1e-3f)), FogClamp);
    }
    return saturate(1.0f - exp(-dist * FogDensity));
}

float4 PSMain(VSOut input, bool frontFace : SV_IsFrontFace) : SV_Target0
{
    const FxGpuMaterial mat = FxMaterials[input.matIdx];
    const uint flags = mat.flags;

    float2 uv = input.uv + mat.uvScroll * FxTime;
    if ((flags & FX_FLAG_CLAMP_U) != 0u) uv.x = saturate(uv.x);
    if ((flags & FX_FLAG_CLAMP_V) != 0u) uv.y = saturate(uv.y);
    const float2 uvDx = ddx(uv);
    const float2 uvDy = ddy(uv);

    const float4 srcTex = mat.sourceSlice > 0u
        ? FxAtlas.SampleGrad(LinearWrap, float3(uv, float(mat.sourceSlice)), uvDx, uvDy)
        : float4(1.0f, 1.0f, 1.0f, 1.0f);

    float3 rgb = float3(1.0f, 1.0f, 1.0f);
    float alpha = 1.0f;

    [branch]
    if ((flags & FX_FLAG_OPAQUE_EMISSIVE) != 0u)
    {
        if (mat.alphaThreshold > 0.0f && srcTex.a < mat.alphaThreshold)
            discard;
        float3 emitMask = srcTex.rgb;
        if ((flags & FX_FLAG_GLOW_MAP) != 0u && mat.greyscaleSlice > 0u)
        {
            const float3 gTex = FxAtlas.SampleGrad(LinearWrap, float3(uv, float(mat.greyscaleSlice)), uvDx, uvDy).rgb;
            emitMask = saturate((gTex - 0.04f) * (1.0f / 0.96f));
        }
        const float3 litDiff = (flags & FX_FLAG_LAMP_GLOW) ? 0.f :
            srcTex.rgb * (EvaluateAmbient(normalize(input.normal), 0.5f) * AmbientStrength);
        rgb = litDiff + min(mat.baseColor.rgb * mat.baseColorScale * emitMask, float3(3.5f, 3.5f, 3.5f));
        alpha = mat.baseColor.a;
    }
    else
    {
        rgb = srcTex.rgb * mat.baseColor.rgb;
        alpha = srcTex.a * mat.baseColor.a;
        if ((flags & (FX_FLAG_VERTEX_COLOR | FX_FLAG_EXTERNAL_WINDOW)) != 0u)
            rgb *= input.color.rgb;
        if ((flags & FX_FLAG_VERTEX_ALPHA) != 0u)
            alpha *= input.color.a;

        if (((flags & (FX_FLAG_GREYSCALE_COLOR | FX_FLAG_GREYSCALE_ALPHA)) != 0u) && mat.greyscaleSlice > 0u)
        {
            const float palU = saturate(srcTex.g);
            const float palV = saturate(alpha);
            const float4 pal = FxAtlas.SampleLevel(LinearClamp, float3(palU, palV, float(mat.greyscaleSlice)), 0.0f);
            if ((flags & FX_FLAG_GREYSCALE_COLOR) != 0u)
                rgb = pal.rgb * mat.baseColor.rgb * ((flags & FX_FLAG_VERTEX_COLOR) != 0u ? input.color.rgb : 1.0f);
            if ((flags & FX_FLAG_GREYSCALE_ALPHA) != 0u)
                alpha = pal.a * mat.baseColor.a * ((flags & FX_FLAG_VERTEX_ALPHA) != 0u ? input.color.a : 1.0f);
        }
        rgb *= mat.baseColorScale;
    }

    float3 n = normalize(input.normal);
    if (!frontFace) n = -n;
    const float3 toCam = CameraPos - input.worldPos;
    const float dist = length(toCam);
    const float3 viewDir = dist > 1e-4f ? (toCam / dist) : float3(0.0f, 0.0f, 1.0f);

    if ((flags & FX_FLAG_USE_FALLOFF) != 0u)
    {
        const float ndv = abs(dot(n, viewDir));
        const float denom = mat.falloff.y - mat.falloff.x;
        const float t = abs(denom) > 1e-4f ? saturate((ndv - mat.falloff.x) / denom) : 0.0f;
        const float fo = lerp(mat.falloff.z, mat.falloff.w, t);
        alpha *= fo;
        if ((flags & FX_FLAG_FALLOFF_COLOR) != 0u)
            rgb *= fo;
    }

    // Distance fade-out near max range so distant waterfalls and fires dissolve smoothly.
    const float distFade = 1.0f - smoothstep(input.maxDist * 0.78f, input.maxDist, dist);
    alpha *= distFade;
    if (alpha <= 0.002f)
        discard;

    // Waterfalls and rapids respond to exterior Sun + Ambient + Terrain shadow;
    // fires and glowing ember beds remain self-emissive at night.
    if ((flags & FX_FLAG_LIT) != 0u)
    {
        const float terrain = TerrainLight(input.worldPos);
        const float ndl = saturate(dot(n, SunDir)) * 0.65f + 0.35f;
        const float3 ambient = EvaluateAmbient(n, n.z * 0.5f + 0.5f);
        rgb *= (SunColor * (ndl * terrain) + ambient * AmbientStrength);
    }

    const float fogF = ComputeFogFactor(dist);
    if ((flags & FX_FLAG_ADDITIVE) != 0u)
    {
        // Additive light attenuates through atmospheric fog instead of adding fog radiance.
        // SRC_ALPHA, ONE already applies the distance fade via alpha.
        rgb *= 1.0f - fogF;
        rgb = min(rgb, float3(4.0f, 4.0f, 4.0f));
    }
    else
    {
        const float3 fogCol = FogMode == FOG_MODE_SKYRIM ? lerp(FogColor, FogFarColor, fogF) : FogColor;
        rgb = lerp(rgb, fogCol, fogF);
    }
    return float4(max(rgb, 0.0f), saturate(alpha));
}
#endif
