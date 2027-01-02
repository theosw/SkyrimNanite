// SkyrimNanite - Track A M1: Indexed Cluster-DAG shadow cascade draw (vs_5_0 / ps_5_0).
//
// Strictly opt-in (NaniteShadowLod=true). Existing NaniteShadowDraw.hlsl remains untouched for default-OFF parity.
// Drawn via DrawIndexedInstancedIndirect with DXGI_FORMAT_R32_UINT index buffer storing (survivorSlot << 8) | localVert.
// Post-transform vertex cache reuses ~55 vertices per ~110-triangle cluster (~6x fewer VS invocations vs flat chunks).
//
// Compile-time defines:
//   SHADOW_ALPHA_TEST = 1 -> emits uv + (diffuseSlice, alphaThreshold) for PSShadowDagAlphaTest.
//   SHADOW_PARABOLOID = 1 -> dual-paraboloid omni shadow projection + SV_ClipDistance0 hemisphere clip.

#ifndef SHADOW_ALPHA_TEST
#define SHADOW_ALPHA_TEST 0
#endif
#ifndef SHADOW_PARABOLOID
#define SHADOW_PARABOLOID 0
#endif
#ifndef NANITE_SHADOW_WPO
#define NANITE_SHADOW_WPO 0
#endif

#if NANITE_SHADOW_WPO
#define SHADOW_DAG_INST_TREE_SWAY 8u
#endif

struct ShadowDagInstanceGpu // 80 bytes
{
    float4 worldRow0;
    float4 worldRow1;
    float4 worldRow2;
    float4 worldSphere;
    uint   assetIndex;
    uint   flags;
    float  maxScale;
    uint   pad;
};

struct ShadowDagAssetGpu    // 64 bytes
{
    uint   levelOffset;
    uint   levelCount;
    uint   groupOffset;
    uint   groupCount;
    uint   clusterOffset;
    uint   clusterCount;
    uint   materialBase;
    uint   materialCount;
    float4 localSphere;
    float4 lodSphere;
};

struct ShadowDagClusterGpu  // 80 bytes
{
    float3 center;
    float  radius;
    float3 aabbMin;
    uint   vertexOffset;
    float3 aabbMax;
    uint   triangleOffset;
    int    refinedGroup;
    uint   parentGroup;
    uint   packedCounts;
    uint   packedMeta;
    float3 coneApex;
    uint   packedCone;
};

struct ShadowDagVertexGpu   // 16 bytes (compact shadow vertex: pos + half2 uv)
{
    float3 pos;
    uint   uvHalf;
};

struct ShadowDagMaterialGpu // 16 bytes
{
    uint  flags;
    uint  diffuseSlice;
    float alphaThreshold;
    uint  pad;
};

cbuffer ShadowDagCascadeCB : register(b1)
{
    row_major float4x4 CascadeViewProjRel;
    float3 PosAdjust;
    uint   ClampedPancake;
    float4 ClipPlanes[6];
    uint   HasClipPlanes;
    uint   ActiveIndexCount;
    uint   ActiveDispatchRowGroups;
    uint   IsParabolic;
    float4 ParabolaParam;
    float3 LightEyeWorld;
    float  ZNear;
    float  OrthoErrorWorld;
    float  PerspProjScale;
    float  ErrorTexels;
    uint   EnableConeCull;
    float3 LightRayDir;
    uint   CascadeFlags;
#if NANITE_SHADOW_WPO
    // M2 VSM + SW raster padding fields (bytes 256..367) so TreeWind aligns to byte 368
    uint4  PageDirtyMask0;
    uint4  PageDirtyMask1;
    float  QuadWidth;
    float  QuadHeight;
    float  SwMaxClusterExtentPx;
    uint   SwFlags;
    float  DepthBias;
    float  DepthBiasClamp;
    float  SlopeScaledDepthBias;
    uint   SwSurvivorCapacity;
    uint4  VsmExposeRect0;
    uint4  VsmExposeRect1;
    int4   SwClipRect;
    // M0 UE 5.8 WPO Disable Distance + Tree Wind (bytes 368..399)
    float4 TreeWind;            // xy = normalized wind dir, z = sway amplitude (0 = off), w = time (s)
    float4 WpoCameraAndCutoff;  // xy = camera XY, z = TreeSwayDisableDistance (0 = no cutoff), w = 0
#endif
};

StructuredBuffer<ShadowDagInstanceGpu> ShadowDagInstances  : register(t0);
StructuredBuffer<ShadowDagClusterGpu>  ShadowDagClusters   : register(t1);
StructuredBuffer<ShadowDagVertexGpu>   ShadowDagVertices   : register(t2);
StructuredBuffer<ShadowDagMaterialGpu> ShadowDagMaterials  : register(t3);
StructuredBuffer<uint4>                VisibleSurvivorsSrv : register(t4);
StructuredBuffer<ShadowDagAssetGpu>    ShadowDagAssets     : register(t5);
#include "NaniteDiffuse.hlsli"

struct ShadowDagVSOut
{
    float4 position : SV_Position;
#if SHADOW_ALPHA_TEST
    float2 uv : TEXCOORD0;
    nointerpolation uint2 mat : TEXCOORD1;
#endif
#if SHADOW_PARABOLOID
    float hemiClip : SV_ClipDistance0;
#endif
};

#if NANITE_SHADOW_WPO
uint ShadowHashU32(uint x)
{
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

float3 ComputeShadowTreeSwayDelta(ShadowDagInstanceGpu inst, float3 worldPos)
{
    const float amp = TreeWind.z;
    if (amp <= 0.0f) return float3(0.0f, 0.0f, 0.0f);
    const float3 origin = float3(inst.worldRow0.w, inst.worldRow1.w, inst.worldRow2.w);
    const float heightAboveBase = max(0.0f, worldPos.z - origin.z);
    if (heightAboveBase <= 1.0f) return float3(0.0f, 0.0f, 0.0f);
    const float wpoFade = WpoCameraAndCutoff.z > 1e-3f
        ? (1.0f - smoothstep(WpoCameraAndCutoff.z * 0.80f, WpoCameraAndCutoff.z, length(origin.xy - WpoCameraAndCutoff.xy)))
        : 1.0f;
    if (wpoFade <= 0.0f) return float3(0.0f, 0.0f, 0.0f);
    const float distFade = 1.0f - smoothstep(48000.0f, 80000.0f, length(worldPos.xy - WpoCameraAndCutoff.xy));
    if (distFade <= 0.0f) return float3(0.0f, 0.0f, 0.0f);
    const float h = saturate(heightAboveBase / 900.0f);
    const float bend = h * h;
    const float2 windDir = TreeWind.xy;
    const float2 perpDir = float2(-windDir.y, windDir.x);
    const float t = TreeWind.w;
    const int2 cellKey = (int2)round(origin.xy * 0.125f);
    const uint hash = ShadowHashU32(asuint(cellKey.x) ^ (ShadowHashU32(asuint(cellKey.y)) * 0x9e3779b9u));
    const float phase = float(hash & 65535u) * (6.2831853f / 65536.0f);
    const float freqScale = 0.85f + 0.30f * float((hash >> 16u) & 255u) * (1.0f / 255.0f);
    const float gustWave = 0.65f + 0.35f * sin(t * 0.55f - dot(origin.xy, windDir) * 0.00055f);
    const float primary = sin(t * 1.15f * freqScale + phase) + 0.35f * sin(t * 2.35f * freqScale + phase * 1.7f);
    const float crossSway = 0.30f * sin(t * 0.88f * freqScale + phase * 2.3f + 1.1f);
    const float scaledAmp = amp * distFade * wpoFade * gustWave;
    const float2 deltaXY = (windDir * (primary * 0.72f + 0.28f) + perpDir * crossSway) * (scaledAmp * bend);
    const float deltaZ = -abs(primary) * (scaledAmp * bend * 0.06f);
    return float3(deltaXY, deltaZ);
}
#endif

ShadowDagVSOut VSShadowDagMain(uint vertexId : SV_VertexID)
{
    ShadowDagVSOut o = (ShadowDagVSOut)0;
    const uint slot = vertexId >> 8u;
    const uint localVert = vertexId & 255u;
    const uint4 sv = VisibleSurvivorsSrv[slot];
    const ShadowDagInstanceGpu inst = ShadowDagInstances[sv.x];
    const ShadowDagClusterGpu cl = ShadowDagClusters[sv.y];
    const ShadowDagVertexGpu v = ShadowDagVertices[cl.vertexOffset + localVert];

#if NANITE_SHADOW_WPO
    float3 rel = float3(dot(v.pos, inst.worldRow0.xyz) + (inst.worldRow0.w - PosAdjust.x),
                        dot(v.pos, inst.worldRow1.xyz) + (inst.worldRow1.w - PosAdjust.y),
                        dot(v.pos, inst.worldRow2.xyz) + (inst.worldRow2.w - PosAdjust.z));
    [branch]
    if ((inst.flags & SHADOW_DAG_INST_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
    {
        rel += ComputeShadowTreeSwayDelta(inst, rel + PosAdjust);
    }
#else
    const float3 rel = float3(dot(v.pos, inst.worldRow0.xyz) + (inst.worldRow0.w - PosAdjust.x),
                              dot(v.pos, inst.worldRow1.xyz) + (inst.worldRow1.w - PosAdjust.y),
                              dot(v.pos, inst.worldRow2.xyz) + (inst.worldRow2.w - PosAdjust.z));
#endif
    float4 clip = mul(float4(rel, 1.0f), CascadeViewProjRel);
#if SHADOW_PARABOLOID
    const float invW = abs(clip.w) > 1e-6f ? (1.0f / clip.w) : 1.0f;
    const float3 posP = clip.xyz * invW;
    const float lenP = length(posP);
    const float3 dirN = lenP > 1e-6f ? (posP / lenP) : float3(0.0f, 0.0f, ParabolaParam.y);
    const float3 shadowDir = dirN + float3(0.0f, 0.0f, ParabolaParam.y);
    const float denom = abs(shadowDir.z) > 1e-5f ? shadowDir.z : (ParabolaParam.y * 1e-5f);
    o.position.xy = shadowDir.xy / denom;
    o.position.z = ParabolaParam.x * lenP;
    o.position.w = clip.w;
    o.hemiClip = (ParabolaParam.y * clip.z) * 0.5f + 0.5f;
#else
    if (ClampedPancake != 0u)
    {
        clip.z = max(clip.z, 0.0f);
    }
    o.position = clip;
#endif
#if SHADOW_ALPHA_TEST
    o.uv = float2(f16tof32(v.uvHalf & 0xFFFFu), f16tof32(v.uvHalf >> 16u));
    const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
    const uint matLocal = min(cl.packedMeta & 0xFFFFu, max(asset.materialCount, 1u) - 1u);
    const ShadowDagMaterialGpu mat = ShadowDagMaterials[asset.materialBase + matLocal];
    o.mat = uint2(mat.diffuseSlice, asuint(mat.alphaThreshold));
#endif
    return o;
}

#if SHADOW_ALPHA_TEST
void PSShadowDagAlphaTest(ShadowDagVSOut input)
{
    const uint slice = input.mat.x;
    const float4 texel = SampleDiffuseAtlas(input.uv, slice);
    if (!slice) discard;
    clip(texel.a - asfloat(input.mat.y));
}
#endif
