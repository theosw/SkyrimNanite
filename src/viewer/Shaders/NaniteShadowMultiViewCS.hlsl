// SkyrimNanite - Track A M3: Opt-in Multi-View Single-Pass GPU Culling & Index Emission (cs_5_0).
//
// Strictly opt-in (MultiViewCull=true). Existing single-view shaders remain untouched for default-OFF parity.
// Collapses 1..4 shadow cascades (or generic ortho/perspective views such as VR stereo left/right eyes) into ONE
// unified compute cull phase with view-masked shared-level packets, 12-bucket (4 views x 3 buckets) prefix sums,
// crack-free on-GPU coarse root fallback on overflow, and unified triangle index emission feeding existing
// NaniteShadowDagDraw.hlsl (VSShadowDagMain / PSShadowDagAlphaTest) back-to-back with zero CS<->VS ping-pong.
//
// Pipeline per multi-view batch (7 dispatches total for up to 4 views instead of 4 x 7 = 28):
//   1. CSMultiViewInstanceCull     1 thread / unique instance   multi-view frustum + shared O(levels) -> GroupChunks
//   2. CSMultiViewBuildGroupArgs   1 thread                     GroupChunks count -> DispatchIndirect args
//   3. CSMultiViewGroupClusterCull 1 group / 16 4-group pkts    exact per-view DAG cut + frustum + cone -> Survivors
//   4. CSMultiViewPrefixAndArgs    1 thread                     12-bucket prefix -> 12 DrawIndirect + Emit/Retry args
//   5. CSMultiViewCoarseFallback   0 groups on normal frames    root-only crack-free fallback on overflow
//   6. CSMultiViewFinalizeRetry    1 thread (no-op normal)      recomputes 12-bucket args after fallback
//   7. CSMultiViewEmitIndices      1 warp / surviving cluster   unpacks triangles -> VisibleShadowIndices

#define SHADOW_DAG_FLAG_ALPHA_TEST   1u
#define SHADOW_DAG_FLAG_DOUBLE_SIDED 2u
#define SHADOW_DAG_FLAG_ALPHA_BLEND  64u

#ifndef NANITE_SHADOW_WPO
#define NANITE_SHADOW_WPO 0
#endif

#define SHADOW_DAG_INST_NON_UNIFORM  1u
#define SHADOW_DAG_INST_DOUBLE_SIDED 2u
#define SHADOW_DAG_INST_ALPHA_TEST   4u
#if NANITE_SHADOW_WPO
#define SHADOW_DAG_INST_TREE_SWAY    8u
#endif

#define MV_FLAG_PACKED_VIEW_MASK     1u  // ActiveShadowIndices[tid] = (viewMask << 24) | instIdx

#define MV_VIEW_FLAG_VSM_MASK        1u  // view uses partial VSM dirty-region culling
#define MV_VIEW_FLAG_VSM_PAGE_MASK   2u  // view's PageDirtyMask0/1 has non-zero evicted 64x64 pages
#define MV_VIEW_FLAG_SKIP_INST_CULL  4u  // caller supplied active indices for this view (skip instance sphere cull)

#define SHADOW_DAG_ROW_GROUPS        32768u
#define MV_MAX_VIEWS                 4u
#define MV_TOTAL_BUCKETS             12u // 4 views x 3 buckets (opaque, double-sided, alpha-test)

// MvWorkCounters byte offsets (192 bytes total, cleared to 0 once per batch):
#define MV_CNT_GROUP_CHUNKS          0u
#define MV_CNT_TOTAL_SURVIVORS       4u
#define MV_CNT_OVERFLOW              8u   // bit0: chunks, bit1: survivors, bit2: indices, bit3: fallback ok
#define MV_CNT_RETRY_ACTIVE          12u
#define MV_CNT_VIEW_VIS_INST         16u  // + 4 * v  (v = 0..3)   [16..31]
#define MV_CNT_BUCKET_CLUSTERS       32u  // + 4 * vb (vb = 0..11) [32..79]
#define MV_CNT_BUCKET_TRIS           80u  // + 4 * vb (vb = 0..11) [80..127]
#define MV_CNT_BUCKET_TRI_BASE       128u // + 4 * vb (vb = 0..11) [128..175]

// MvIndirectArgs byte offsets (272 bytes total):
//   [0..239]   12 x 20B DrawIndexedInstancedIndirect args (vb = view * 3 + bucket)
//   [240..251] DispatchIndirect args (group cull in pass 2, index emit in pass 4/6)
//   [256..267] DispatchIndirect args for coarse root-only fallback on overflow (0,0,0 on normal frames)
#define MV_ARGS_DRAW_BASE            0u
#define MV_ARGS_DISPATCH             240u
#define MV_ARGS_RETRY_DISPATCH       256u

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

struct ShadowDagAssetGpu // 64 bytes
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

struct ShadowDagLevelGpu // 16 bytes
{
    uint  groupListOffset;
    uint  groupCount;
    float maxGroupError;
    float minRefinedError;
};

struct ShadowDagGroupGpu // 32 bytes
{
    float3 center;
    float  radius;
    float  error;
    uint   clusterOffset;
    uint   clusterCount;
    uint   depth;
};

struct ShadowDagClusterGpu // 80 bytes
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

struct ShadowDagMaterialGpu // 16 bytes
{
    uint  flags;
    uint  diffuseSlice;
    float alphaThreshold;
    uint  pad;
};

struct ShadowViewParams // 320 bytes default (352 bytes with NANITE_SHADOW_WPO=1; 16-byte aligned)
{
    row_major float4x4 ViewProjRel;
    float3 PosAdjust;
    uint   ClampedPancake;
    float4 ClipPlanes[6];
    uint   HasClipPlanes;
    uint   IsParabolic;
    float2 ParabolaParam;
    float3 LightEyeWorld;
    float  ZNear;
    float  OrthoErrorWorld;     // > 0: orthographic world-space error threshold; <= 0: perspective/VR eye mode
    float  PerspProjScale;      // 0.5 * viewportHeight * projY (perspective / VR stereo eyes)
    float  ErrorTexels;         // texel error threshold (perspective mode)
    uint   EnableConeCull;
    float3 LightRayDir;         // unit light travel direction (ortho mode)
    uint   ViewFlags;           // MV_VIEW_FLAG_*
    uint4  PageDirtyMask0;      // evicted 64x64 pages rows 0..7
    uint4  PageDirtyMask1;      // evicted 64x64 pages rows 8..15
    uint4  VsmExposeRect0;      // [x0, y0, x1, y1] pixel-exact pan strip 0
    uint4  VsmExposeRect1;      // [x0, y0, x1, y1] pixel-exact pan strip 1
    float  QuadWidth;
    float  QuadHeight;
    uint   ViewPad0;
    uint   ViewPad1;
#if NANITE_SHADOW_WPO
    float4 TreeWind;            // xy = wind dir, z = sway amplitude (0 = off), w = time (s)
    float4 WpoCameraAndCutoff;  // xy = camera XY, z = TreeSwayDisableDistance (0 = no cutoff), w = 0
#endif
};

cbuffer ShadowDagSceneCB : register(b0)
{
    uint InstanceCount;
    uint DispatchRowGroups;
    uint AssetCount;
    uint GroupChunkCapacity;
    uint SurvivorCapacity;
    uint IndexTriCapacity;
    uint ScenePad0;
    uint ScenePad1;
};

cbuffer ShadowMultiViewCB : register(b1)
{
    uint             ViewCount;              // 1..4
    uint             ActiveViewsMask;        // bit v = 1 if view v needs GPU culling (0 for VSM stationary hits)
    uint             SharedActiveCount;      // > 0: iterate ActiveShadowIndices[0..SharedActiveCount-1]
    uint             SharedActiveRowGroups;
    uint             MultiViewFlags;         // bit0: MV_FLAG_PACKED_VIEW_MASK
    uint             MvPad0;
    uint             MvPad1;
    uint             MvPad2;
    ShadowViewParams Views[MV_MAX_VIEWS];
};

StructuredBuffer<ShadowDagInstanceGpu> ShadowDagInstances       : register(t0);
StructuredBuffer<ShadowDagAssetGpu>    ShadowDagAssets          : register(t1);
StructuredBuffer<uint>                 InstanceHiddenMask       : register(t2);
StructuredBuffer<ShadowDagLevelGpu>    ShadowDagLevels          : register(t3);
StructuredBuffer<uint>                 ShadowDagSortedGroups    : register(t4);
StructuredBuffer<ShadowDagGroupGpu>    ShadowDagGroups          : register(t5);
StructuredBuffer<uint>                 ActiveShadowIndices      : register(t6);
StructuredBuffer<ShadowDagClusterGpu>  ShadowDagClusters        : register(t7);
StructuredBuffer<ShadowDagMaterialGpu> ShadowDagMaterials       : register(t8);
StructuredBuffer<uint>                 ShadowDagPackedTriangles : register(t9);
StructuredBuffer<uint4>                ShadowDagWorkInput       : register(t10);

RWStructuredBuffer<uint4>              ShadowDagWorkOutput      : register(u0);
RWByteAddressBuffer                    MvWorkCounters           : register(u1);
RWByteAddressBuffer                    MvIndirectArgs           : register(u2);
RWByteAddressBuffer                    VisibleShadowIndices     : register(u3);

uint3 MakeDispatchDims(uint groups)
{
    if (groups <= 65535u)
    {
        return uint3(groups, 1u, 1u);
    }
    return uint3(SHADOW_DAG_ROW_GROUPS, (groups + SHADOW_DAG_ROW_GROUPS - 1u) / SHADOW_DAG_ROW_GROUPS, 1u);
}

uint LinearGid(uint3 gid)
{
    return gid.y * SHADOW_DAG_ROW_GROUPS + gid.x;
}

float3 TransformDagPoint(ShadowDagInstanceGpu inst, float3 p)
{
    const float4 p1 = float4(p, 1.0f);
    return float3(dot(inst.worldRow0, p1), dot(inst.worldRow1, p1), dot(inst.worldRow2, p1));
}

#if NANITE_SHADOW_WPO
float ShadowSwayPadInView(uint v, ShadowDagInstanceGpu inst)
{
    if ((inst.flags & SHADOW_DAG_INST_TREE_SWAY) == 0u || Views[v].TreeWind.z <= 0.0f)
    {
        return 0.0f;
    }
    float fade = 1.0f;
    if (Views[v].WpoCameraAndCutoff.z > 1e-3f)
    {
        const float2 originXY = float2(inst.worldRow0.w, inst.worldRow1.w);
        fade = 1.0f - smoothstep(Views[v].WpoCameraAndCutoff.z * 0.80f, Views[v].WpoCameraAndCutoff.z,
                                 length(originXY - Views[v].WpoCameraAndCutoff.xy));
        if (fade <= 0.0f)
        {
            return 0.0f;
        }
    }
    return 1.6f * Views[v].TreeWind.z * fade;
}
#endif

float3 TransformDagDir(ShadowDagInstanceGpu inst, float3 d)
{
    return float3(dot(inst.worldRow0.xyz, d), dot(inst.worldRow1.xyz, d), dot(inst.worldRow2.xyz, d));
}

bool SphereInView(uint v, float3 center, float radius)
{
    if (Views[v].HasClipPlanes == 0u)
    {
        return true;
    }
    [unroll]
    for (uint p = 0u; p < 6u; ++p)
    {
        if (dot(Views[v].ClipPlanes[p].xyz, center) + Views[v].ClipPlanes[p].w < -radius)
        {
            return false;
        }
    }
    return true;
}

uint GetViewPageDirtyRow(uint v, uint gy)
{
    const uint wordIdx = gy >> 1u;
    const uint word = wordIdx < 4u ? Views[v].PageDirtyMask0[wordIdx] : Views[v].PageDirtyMask1[wordIdx - 4u];
    return ((gy & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
}

bool AnyDirtyInView(uint v, float pxMin, float pyMin, float pxMax, float pyMax)
{
    if (pxMax < 0.0f || pxMin >= Views[v].QuadWidth || pyMax < 0.0f || pyMin >= Views[v].QuadHeight)
    {
        return false;
    }
    const uint4 r0 = Views[v].VsmExposeRect0;
    if (r0.x < r0.z && r0.y < r0.w)
    {
        if (pxMax >= (float)r0.x - 1.0f && pxMin <= (float)r0.z + 1.0f &&
            pyMax >= (float)r0.y - 1.0f && pyMin <= (float)r0.w + 1.0f)
        {
            return true;
        }
    }
    const uint4 r1 = Views[v].VsmExposeRect1;
    if (r1.x < r1.z && r1.y < r1.w)
    {
        if (pxMax >= (float)r1.x - 1.0f && pxMin <= (float)r1.z + 1.0f &&
            pyMax >= (float)r1.y - 1.0f && pyMin <= (float)r1.w + 1.0f)
        {
            return true;
        }
    }
    if ((Views[v].ViewFlags & MV_VIEW_FLAG_VSM_PAGE_MASK) == 0u)
    {
        return false;
    }
    const uint shiftX = (Views[v].QuadWidth > 1024.5f) ? 7u : 6u;
    const uint shiftY = (Views[v].QuadHeight > 1024.5f) ? 7u : 6u;
    const uint gx0 = (uint)clamp((int)floor(pxMin - 1.0f) >> shiftX, 0, 15);
    const uint gx1 = (uint)clamp((int)floor(pxMax + 1.0f) >> shiftX, 0, 15);
    const uint gy0 = (uint)clamp((int)floor(pyMin - 1.0f) >> shiftY, 0, 15);
    const uint gy1 = (uint)clamp((int)floor(pyMax + 1.0f) >> shiftY, 0, 15);
    const uint rowMask = (((2u << (gx1 - gx0)) - 1u) << gx0) & 0xFFFFu;
    [loop]
    for (uint gy = gy0; gy <= gy1; ++gy)
    {
        if ((GetViewPageDirtyRow(v, gy) & rowMask) != 0u)
        {
            return true;
        }
    }
    return false;
}

bool OrthoSphereTouchesDirtyView(uint v, float3 centerW, float radiusW)
{
    if ((Views[v].ViewFlags & MV_VIEW_FLAG_VSM_MASK) == 0u || Views[v].OrthoErrorWorld <= 0.0f || Views[v].IsParabolic != 0u)
    {
        return true;
    }
    const float4x4 vp = Views[v].ViewProjRel;
    const float invW = rcp(max(abs(vp._44), 1e-6f)) * (vp._44 < 0.0f ? -1.0f : 1.0f);
    const float3 cNdc = mul(float4(centerW - Views[v].PosAdjust, 1.0f), vp).xyz * invW;
    const float rx = length(float3(vp._11, vp._21, vp._31)) * abs(invW) * radiusW;
    const float ry = length(float3(vp._12, vp._22, vp._32)) * abs(invW) * radiusW;
    const float pxMin = ((cNdc.x - rx) * 0.5f + 0.5f) * Views[v].QuadWidth;
    const float pxMax = ((cNdc.x + rx) * 0.5f + 0.5f) * Views[v].QuadWidth;
    const float pyMin = (-(cNdc.y + ry) * 0.5f + 0.5f) * Views[v].QuadHeight;
    const float pyMax = (-(cNdc.y - ry) * 0.5f + 0.5f) * Views[v].QuadHeight;
    return AnyDirtyInView(v, pxMin, pyMin, pxMax, pyMax);
}

bool GroupExceedsErrorInView(uint v, float grpError, float3 grpCenterW, float grpRadiusW, float maxScale)
{
    if (grpError >= 1e20f)
    {
        return true;
    }
    const float worldErr = grpError * maxScale;
    if (Views[v].OrthoErrorWorld > 0.0f)
    {
        return worldErr > Views[v].OrthoErrorWorld;
    }
    const float d = max(length(grpCenterW - Views[v].LightEyeWorld) - grpRadiusW, Views[v].ZNear);
    return (worldErr / d) * Views[v].PerspProjScale > Views[v].ErrorTexels;
}

void UnpackShadowCone(uint packed, out float3 axis, out int cutoffS8)
{
    const int ax = ((int)(packed << 24)) >> 24;
    const int ay = ((int)(packed << 16)) >> 24;
    const int az = ((int)(packed << 8)) >> 24;
    cutoffS8 = ((int)packed) >> 24;
    axis = float3(ax, ay, az) / 127.0f;
}

// ---------------------------------------------------------------------------
// 1. Multi-View Instance Cull: 1 read/instance across all V views -> coalesced view-masked 4-group packets
// ---------------------------------------------------------------------------
groupshared uint gsInstAlloc;
groupshared uint gsInstBase;
groupshared uint gsVisInst[MV_MAX_VIEWS];

[numthreads(64, 1, 1)]
void CSMultiViewInstanceCull(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gi == 0u)
    {
        gsInstAlloc = 0u;
        gsInstBase = 0u;
    }
    if (gi < MV_MAX_VIEWS)
    {
        gsVisInst[gi] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint rowGroups = SharedActiveCount > 0u ? SharedActiveRowGroups : DispatchRowGroups;
    const uint tid = (gid.y * rowGroups + gid.x) * 64u + gi;
    const uint limit = SharedActiveCount > 0u ? SharedActiveCount : InstanceCount;

    uint idx = 0u;
    uint levelOffset = 0u;
    uint viewLevelMask[MV_MAX_VIEWS] = { 0u, 0u, 0u, 0u };
    uint unionLevelMask = 0u;
    uint groupWorkCount = 0u;
    uint visInstMask = 0u;

    if (tid < limit && ActiveViewsMask != 0u)
    {
        uint allowedViews = ActiveViewsMask;
        if (SharedActiveCount > 0u)
        {
            const uint raw = ActiveShadowIndices[tid];
            if ((MultiViewFlags & MV_FLAG_PACKED_VIEW_MASK) != 0u)
            {
                idx = raw & 0x00FFFFFFu;
                allowedViews &= (raw >> 24u) & 0xFu;
            }
            else
            {
                idx = raw;
            }
        }
        else
        {
            idx = tid;
        }

        if (allowedViews != 0u && idx < InstanceCount && (((InstanceHiddenMask[idx >> 5u] >> (idx & 31u)) & 1u) == 0u))
        {
            const ShadowDagInstanceGpu inst = ShadowDagInstances[idx];
            if (inst.assetIndex < AssetCount)
            {
                const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
                levelOffset = asset.levelOffset;
                const uint levelCount = min(asset.levelCount, 32u);
                const float maxScale = inst.maxScale;

                // Evaluate frustum + VSM dirty-region visibility across all allowed views, loading inst/asset ONCE.
                uint candViews = 0u;
                float dMinV[MV_MAX_VIEWS] = { 1.0f, 1.0f, 1.0f, 1.0f };
                float dMaxV[MV_MAX_VIEWS] = { 1.0f, 1.0f, 1.0f, 1.0f };
                bool needLodSphere = false;

                [unroll]
                for (uint v0 = 0u; v0 < MV_MAX_VIEWS; ++v0)
                {
                    if (v0 >= ViewCount || ((allowedViews & (1u << v0)) == 0u))
                    {
                        continue;
                    }
                    const bool skipInstSphere = (Views[v0].ViewFlags & MV_VIEW_FLAG_SKIP_INST_CULL) != 0u;
#if NANITE_SHADOW_WPO
                    const float swayPad0 = ShadowSwayPadInView(v0, inst);
                    if ((skipInstSphere || SphereInView(v0, inst.worldSphere.xyz, inst.worldSphere.w + swayPad0)) &&
                        OrthoSphereTouchesDirtyView(v0, inst.worldSphere.xyz, inst.worldSphere.w + swayPad0))
#else
                    if ((skipInstSphere || SphereInView(v0, inst.worldSphere.xyz, inst.worldSphere.w)) &&
                        OrthoSphereTouchesDirtyView(v0, inst.worldSphere.xyz, inst.worldSphere.w))
#endif
                    {
                        candViews |= 1u << v0;
                        if (Views[v0].OrthoErrorWorld <= 0.0f)
                        {
                            needLodSphere = true;
                        }
                    }
                }

                if (candViews != 0u)
                {
                    if (needLodSphere)
                    {
                        const float3 lodCenterW = TransformDagPoint(inst, asset.lodSphere.xyz);
                        const float lodRadiusW = asset.lodSphere.w * maxScale;
                        [unroll]
                        for (uint vp = 0u; vp < MV_MAX_VIEWS; ++vp)
                        {
                            if ((candViews & (1u << vp)) != 0u && Views[vp].OrthoErrorWorld <= 0.0f)
                            {
                                const float dist = length(lodCenterW - Views[vp].LightEyeWorld);
                                dMinV[vp] = max(dist - lodRadiusW, Views[vp].ZNear);
                                dMaxV[vp] = max(dist + lodRadiusW, Views[vp].ZNear);
                            }
                        }
                    }

                    // Single pass over asset levels: load each ShadowDagLevelGpu ONCE across all visible views!
                    [loop]
                    for (uint l = 0u; l < levelCount; ++l)
                    {
                        const ShadowDagLevelGpu lv = ShadowDagLevels[levelOffset + l];
                        if (lv.groupCount == 0u)
                        {
                            continue;
                        }
                        bool anyViewAtLevel = false;
                        [unroll]
                        for (uint v = 0u; v < MV_MAX_VIEWS; ++v)
                        {
                            if ((candViews & (1u << v)) == 0u)
                            {
                                continue;
                            }
                            bool parentOver = false;
                            bool refinedUnder = false;
                            if (Views[v].OrthoErrorWorld > 0.0f)
                            {
                                parentOver = (l + 1u == levelCount) || (lv.maxGroupError >= 1e20f) ||
                                             (lv.maxGroupError * maxScale > Views[v].OrthoErrorWorld * 0.99f);
                                refinedUnder = (lv.minRefinedError < 1e20f) &&
                                               (lv.minRefinedError * maxScale <= Views[v].OrthoErrorWorld * 1.01f);
                            }
                            else
                            {
                                const float perspK = maxScale * Views[v].PerspProjScale;
                                parentOver = (l + 1u == levelCount) || (lv.maxGroupError >= 1e20f) ||
                                             ((lv.maxGroupError * perspK) / dMinV[v] > Views[v].ErrorTexels * 0.99f);
                                refinedUnder = (lv.minRefinedError < 1e20f) &&
                                               ((lv.minRefinedError * perspK) / dMaxV[v] <= Views[v].ErrorTexels * 1.01f);
                            }
                            if (parentOver && refinedUnder)
                            {
                                viewLevelMask[v] |= 1u << l;
                                visInstMask |= 1u << v;
                                anyViewAtLevel = true;
                            }
                        }
                        if (anyViewAtLevel)
                        {
                            unionLevelMask |= 1u << l;
                            groupWorkCount += (lv.groupCount + 3u) >> 2u;
                        }
                    }
                }
            }
        }
    }

    uint localOff = 0u;
    if (groupWorkCount != 0u)
    {
        InterlockedAdd(gsInstAlloc, groupWorkCount, localOff);
    }
    if (visInstMask != 0u)
    {
        [unroll]
        for (uint v = 0u; v < MV_MAX_VIEWS; ++v)
        {
            if ((visInstMask & (1u << v)) != 0u)
            {
                InterlockedAdd(gsVisInst[v], 1u);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u && gsInstAlloc != 0u)
    {
        uint base = 0u;
        MvWorkCounters.InterlockedAdd(MV_CNT_GROUP_CHUNKS, gsInstAlloc, base);
        gsInstBase = base;
    }
    if (gi < MV_MAX_VIEWS && gsVisInst[gi] != 0u)
    {
        MvWorkCounters.InterlockedAdd(MV_CNT_VIEW_VIS_INST + gi * 4u, gsVisInst[gi]);
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupWorkCount != 0u)
    {
        uint dst = gsInstBase + localOff;
        uint mask = unionLevelMask;
        [loop]
        while (mask != 0u)
        {
            const uint l = firstbitlow(mask);
            mask &= mask - 1u;
            const uint lvViewMask =
                (((viewLevelMask[0] >> l) & 1u) << 0u) |
                (((viewLevelMask[1] >> l) & 1u) << 1u) |
                (((viewLevelMask[2] >> l) & 1u) << 2u) |
                (((viewLevelMask[3] >> l) & 1u) << 3u);
            const ShadowDagLevelGpu lv = ShadowDagLevels[levelOffset + l];
            [loop]
            for (uint c = 0u; c < lv.groupCount; c += 4u)
            {
                if (dst < GroupChunkCapacity)
                {
                    // Pack 4-bit group count (bits 0..3) and 4-bit active view mask (bits 4..7) into z.
                    ShadowDagWorkOutput[dst] = uint4(idx, lv.groupListOffset + c, min(4u, lv.groupCount - c) | (lvViewMask << 4u), 0u);
                }
                else
                {
                    MvWorkCounters.InterlockedOr(MV_CNT_OVERFLOW, 1u);
                }
                ++dst;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Build DispatchIndirect args for multi-view group/cluster culling
// ---------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSMultiViewBuildGroupArgs()
{
    const uint packets = min(MvWorkCounters.Load(MV_CNT_GROUP_CHUNKS), GroupChunkCapacity);
    MvIndirectArgs.Store3(MV_ARGS_DISPATCH, MakeDispatchDims((packets + 15u) >> 4u));
}

// ---------------------------------------------------------------------------
// 3. Multi-View Group & Cluster Exact Crack-Free DAG Cut + Frustum + Cone + VSM Dirty-Region Cull
// ---------------------------------------------------------------------------
groupshared uint gsSurvCount;
groupshared uint gsSurvBase;
groupshared uint gsBucketClusters[MV_TOTAL_BUCKETS];
groupshared uint gsBucketTris[MV_TOTAL_BUCKETS];
groupshared uint gsBucketTriBase[MV_TOTAL_BUCKETS];

[numthreads(64, 1, 1)]
void CSMultiViewGroupClusterCull(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gi == 0u)
    {
        gsSurvCount = 0u;
        gsSurvBase = 0u;
    }
    if (gi < MV_TOTAL_BUCKETS)
    {
        gsBucketClusters[gi] = 0u;
        gsBucketTris[gi] = 0u;
        gsBucketTriBase[gi] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint packetIdx = LinearGid(gid) * 16u + (gi >> 2u);
    const uint subLane = gi & 3u;
    const uint packetCount = min(MvWorkCounters.Load(MV_CNT_GROUP_CHUNKS), GroupChunkCapacity);

    uint outClusterIdx[24];
    uint outVB[24];
    uint outTris[24];
    uint outCount = 0u;
    uint instIdx = 0u;

    uint myBucketClusters[MV_TOTAL_BUCKETS];
    uint myBucketTris[MV_TOTAL_BUCKETS];
    [unroll]
    for (uint ib = 0u; ib < MV_TOTAL_BUCKETS; ++ib)
    {
        myBucketClusters[ib] = 0u;
        myBucketTris[ib] = 0u;
    }

    if (packetIdx < packetCount)
    {
        const uint4 chunk = ShadowDagWorkInput[packetIdx];
        instIdx = chunk.x;
        const uint grpCnt = chunk.z & 15u;
        const uint pktViewMask = (chunk.z >> 4u) & 15u;
        if (subLane < grpCnt && pktViewMask != 0u)
        {
            const ShadowDagInstanceGpu inst = ShadowDagInstances[instIdx];
            const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
            const uint groupIdx = ShadowDagSortedGroups[chunk.y + subLane];
            const ShadowDagGroupGpu grp = ShadowDagGroups[groupIdx];
            const float3 grpCenterW = TransformDagPoint(inst, grp.center);
            const float grpRadiusW = grp.radius * inst.maxScale;

            uint grpViewMask = 0u;
            [unroll]
            for (uint vg = 0u; vg < MV_MAX_VIEWS; ++vg)
            {
                if ((pktViewMask & (1u << vg)) == 0u)
                {
                    continue;
                }
                if (GroupExceedsErrorInView(vg, grp.error, grpCenterW, grpRadiusW, inst.maxScale) &&
#if NANITE_SHADOW_WPO
                    SphereInView(vg, grpCenterW, grpRadiusW + ShadowSwayPadInView(vg, inst)) &&
                    OrthoSphereTouchesDirtyView(vg, grpCenterW, grpRadiusW + ShadowSwayPadInView(vg, inst)))
#else
                    SphereInView(vg, grpCenterW, grpRadiusW) &&
                    OrthoSphereTouchesDirtyView(vg, grpCenterW, grpRadiusW))
#endif
                {
                    grpViewMask |= 1u << vg;
                }
            }

            if (grpViewMask != 0u)
            {
                const bool uniformInst = ((inst.flags & SHADOW_DAG_INST_NON_UNIFORM) == 0u) && (inst.maxScale > 1e-6f);
                const uint cCount = grp.clusterCount;
                [loop]
                for (uint k = 0u; k < cCount; ++k)
                {
                    const uint cid = grp.clusterOffset + k;
                    const ShadowDagClusterGpu cl = ShadowDagClusters[cid];
                    const uint triCount = cl.packedCounts >> 16u;
                    if (triCount == 0u)
                    {
                        continue;
                    }
                    const uint matLocal = min(cl.packedMeta & 0xFFFFu, max(asset.materialCount, 1u) - 1u);
                    const ShadowDagMaterialGpu mat = ShadowDagMaterials[asset.materialBase + matLocal];
                    const bool isAlphaTest = ((mat.flags & SHADOW_DAG_FLAG_ALPHA_TEST) != 0u) ||
                                             ((inst.flags & SHADOW_DAG_INST_ALPHA_TEST) != 0u);
                    if ((mat.flags & SHADOW_DAG_FLAG_ALPHA_BLEND) != 0u && !isAlphaTest)
                    {
                        continue;
                    }
                    const bool isDoubleSided = ((mat.flags & SHADOW_DAG_FLAG_DOUBLE_SIDED) != 0u) ||
                                               (((cl.packedMeta >> 24u) & SHADOW_DAG_FLAG_DOUBLE_SIDED) != 0u) ||
                                               ((inst.flags & SHADOW_DAG_INST_DOUBLE_SIDED) != 0u);
                    const uint bucket = isAlphaTest ? 2u : (isDoubleSided ? 1u : 0u);

                    // Compute cluster world sphere, refined group, and cone axis ONCE across all surviving views!
                    const float3 clCenterW = TransformDagPoint(inst, cl.center);
                    const float clRadiusW = cl.radius * inst.maxScale;

                    float refErr = 0.0f;
                    float3 refCenterW = float3(0.0f, 0.0f, 0.0f);
                    float refRadiusW = 0.0f;
                    const bool hasRefined = (cl.refinedGroup >= 0);
                    if (hasRefined)
                    {
                        const ShadowDagGroupGpu rgrp = ShadowDagGroups[(uint)cl.refinedGroup];
                        refErr = rgrp.error;
                        refCenterW = TransformDagPoint(inst, rgrp.center);
                        refRadiusW = rgrp.radius * inst.maxScale;
                    }

                    bool hasCone = false;
                    float3 coneAxisW = float3(0.0f, 0.0f, 0.0f);
                    float coneCutoff = 1.0f;
                    float3 coneApexW = float3(0.0f, 0.0f, 0.0f);
                    if (bucket == 0u && uniformInst)
                    {
                        float3 axisL;
                        int cutoffS8;
                        UnpackShadowCone(cl.packedCone, axisL, cutoffS8);
                        if (cutoffS8 < 127)
                        {
                            hasCone = true;
                            coneAxisW = TransformDagDir(inst, axisL) / inst.maxScale;
                            coneCutoff = (float)cutoffS8 / 127.0f;
                            coneApexW = TransformDagPoint(inst, cl.coneApex);
                        }
                    }

                    uint vm = grpViewMask;
                    [loop]
                    while (vm != 0u)
                    {
                        const uint v = firstbitlow(vm);
                        vm &= vm - 1u;

                        if (hasRefined && GroupExceedsErrorInView(v, refErr, refCenterW, refRadiusW, inst.maxScale))
                        {
                            continue;
                        }
#if NANITE_SHADOW_WPO
                        const float swayPadV = ShadowSwayPadInView(v, inst);
                        if (!SphereInView(v, clCenterW, clRadiusW + swayPadV))
#else
                        if (!SphereInView(v, clCenterW, clRadiusW))
#endif
                        {
                            continue;
                        }
                        if ((Views[v].ViewFlags & MV_VIEW_FLAG_VSM_MASK) != 0u &&
                            Views[v].OrthoErrorWorld > 0.0f && Views[v].IsParabolic == 0u)
                        {
                            const float4x4 vp = Views[v].ViewProjRel;
                            const float invW = rcp(max(abs(vp._44), 1e-6f)) * (vp._44 < 0.0f ? -1.0f : 1.0f);
                            const float3 ax0 = mul(float4(inst.worldRow0.x, inst.worldRow1.x, inst.worldRow2.x, 0.0f), vp).xyz * invW;
                            const float3 ax1 = mul(float4(inst.worldRow0.y, inst.worldRow1.y, inst.worldRow2.y, 0.0f), vp).xyz * invW;
                            const float3 ax2 = mul(float4(inst.worldRow0.z, inst.worldRow1.z, inst.worldRow2.z, 0.0f), vp).xyz * invW;
                            const float3 localC = 0.5f * (cl.aabbMin + cl.aabbMax);
                            const float3 localE = 0.5f * (cl.aabbMax - cl.aabbMin);
                            const float3 worldC = TransformDagPoint(inst, localC);
                            const float3 ndcC = mul(float4(worldC - Views[v].PosAdjust, 1.0f), vp).xyz * invW;
#if NANITE_SHADOW_WPO
                            float3 ndcE = abs(ax0) * localE.x + abs(ax1) * localE.y + abs(ax2) * localE.z;
                            if (swayPadV > 0.0f)
                            {
                                ndcE += swayPadV * float3(length(vp._11_21_31), length(vp._12_22_32), length(vp._13_23_33)) * abs(invW);
                            }
#else
                            const float3 ndcE = abs(ax0) * localE.x + abs(ax1) * localE.y + abs(ax2) * localE.z;
#endif
                            const float3 ndcMin = ndcC - ndcE;
                            const float3 ndcMax = ndcC + ndcE;
                            const float pxMin = (ndcMin.x * 0.5f + 0.5f) * Views[v].QuadWidth;
                            const float pxMax = (ndcMax.x * 0.5f + 0.5f) * Views[v].QuadWidth;
                            const float pyMin = (-ndcMax.y * 0.5f + 0.5f) * Views[v].QuadHeight;
                            const float pyMax = (-ndcMin.y * 0.5f + 0.5f) * Views[v].QuadHeight;
                            if (pxMax < 0.0f || pxMin >= Views[v].QuadWidth || pyMax < 0.0f || pyMin >= Views[v].QuadHeight ||
                                (Views[v].ClampedPancake == 0u && ndcMax.z < 0.0f) || ndcMin.z > 1.0f ||
                                !AnyDirtyInView(v, pxMin, pyMin, pxMax, pyMax))
                            {
                                continue;
                            }
                        }
#if NANITE_SHADOW_WPO
                        if (hasCone && swayPadV == 0.0f && Views[v].EnableConeCull != 0u)
#else
                        if (hasCone && Views[v].EnableConeCull != 0u)
#endif
                        {
                            const float3 viewDir = Views[v].OrthoErrorWorld > 0.0f
                                ? Views[v].LightRayDir
                                : normalize(coneApexW - Views[v].LightEyeWorld);
                            if (dot(viewDir, coneAxisW) >= coneCutoff)
                            {
                                continue;
                            }
                        }

                        const uint vb = v * 3u + bucket;
                        if (outCount < 24u)
                        {
                            outClusterIdx[outCount] = cid;
                            outVB[outCount] = vb;
                            outTris[outCount] = triCount;
                            ++outCount;
                            ++myBucketClusters[vb];
                            myBucketTris[vb] += triCount;
                        }
                        else
                        {
                            uint slot = 0u;
                            MvWorkCounters.InterlockedAdd(MV_CNT_TOTAL_SURVIVORS, 1u, slot);
                            if (slot < SurvivorCapacity)
                            {
                                uint triOff = 0u;
                                MvWorkCounters.InterlockedAdd(MV_CNT_BUCKET_CLUSTERS + vb * 4u, 1u);
                                MvWorkCounters.InterlockedAdd(MV_CNT_BUCKET_TRIS + vb * 4u, triCount, triOff);
                                ShadowDagWorkOutput[slot] = uint4(instIdx, cid, vb | (triCount << 4u), triOff);
                            }
                            else
                            {
                                MvWorkCounters.InterlockedOr(MV_CNT_OVERFLOW, 2u);
                            }
                        }
                    }
                }
            }
        }
    }

    uint localSlotBase = 0u;
    if (outCount != 0u)
    {
        InterlockedAdd(gsSurvCount, outCount, localSlotBase);
    }
    uint localTriOff[MV_TOTAL_BUCKETS];
    [unroll]
    for (uint b0 = 0u; b0 < MV_TOTAL_BUCKETS; ++b0)
    {
        localTriOff[b0] = 0u;
        if (myBucketClusters[b0] != 0u)
        {
            InterlockedAdd(gsBucketClusters[b0], myBucketClusters[b0]);
        }
        if (myBucketTris[b0] != 0u)
        {
            InterlockedAdd(gsBucketTris[b0], myBucketTris[b0], localTriOff[b0]);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u && gsSurvCount != 0u)
    {
        uint base = 0u;
        MvWorkCounters.InterlockedAdd(MV_CNT_TOTAL_SURVIVORS, gsSurvCount, base);
        gsSurvBase = base;
    }
    if (gi < MV_TOTAL_BUCKETS)
    {
        if (gsBucketClusters[gi] != 0u)
        {
            MvWorkCounters.InterlockedAdd(MV_CNT_BUCKET_CLUSTERS + gi * 4u, gsBucketClusters[gi]);
        }
        if (gsBucketTris[gi] != 0u)
        {
            uint tbase = 0u;
            MvWorkCounters.InterlockedAdd(MV_CNT_BUCKET_TRIS + gi * 4u, gsBucketTris[gi], tbase);
            gsBucketTriBase[gi] = tbase;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint cursor[MV_TOTAL_BUCKETS];
    [unroll]
    for (uint b1 = 0u; b1 < MV_TOTAL_BUCKETS; ++b1)
    {
        cursor[b1] = gsBucketTriBase[b1] + localTriOff[b1];
    }
    [loop]
    for (uint e = 0u; e < outCount; ++e)
    {
        const uint slot = gsSurvBase + localSlotBase + e;
        const uint vb = outVB[e];
        const uint tc = outTris[e];
        if (slot < SurvivorCapacity)
        {
            ShadowDagWorkOutput[slot] = uint4(instIdx, outClusterIdx[e], vb | (tc << 4u), cursor[vb]);
        }
        else
        {
            MvWorkCounters.InterlockedOr(MV_CNT_OVERFLOW, 2u);
        }
        cursor[vb] += tc;
    }
}

// ---------------------------------------------------------------------------
// 4. 12-Bucket Prefix Sum -> 12 DrawIndexedInstancedIndirect + Emit / Fallback args
// ---------------------------------------------------------------------------
void WriteMultiViewArgs(bool allowRetry)
{
    const uint chunks = MvWorkCounters.Load(MV_CNT_GROUP_CHUNKS);
    uint ovf = MvWorkCounters.Load(MV_CNT_OVERFLOW);
    if (allowRetry && chunks > GroupChunkCapacity)
    {
        ovf |= 1u;
    }
    const uint totalSurvivors = MvWorkCounters.Load(MV_CNT_TOTAL_SURVIVORS);
    if (totalSurvivors > SurvivorCapacity)
    {
        ovf |= 2u;
    }

    uint counts[MV_TOTAL_BUCKETS];
    uint bases[MV_TOTAL_BUCKETS];
    uint running = 0u;
    [unroll]
    for (uint vb = 0u; vb < MV_TOTAL_BUCKETS; ++vb)
    {
        counts[vb] = MvWorkCounters.Load(MV_CNT_BUCKET_TRIS + vb * 4u);
        bases[vb] = running;
        if (counts[vb] > IndexTriCapacity - min(running, IndexTriCapacity))
        {
            ovf |= 4u;
        }
        running += min(counts[vb], IndexTriCapacity - min(running, IndexTriCapacity));
    }

    if (ovf != 0u && allowRetry)
    {
        // Trigger on-GPU coarse root-only fallback across all active views.
        // Clear MV_CNT_OVERFLOW to 0 so the retry tracks its own overflow cleanly, stashing
        // the trigger bits in MV_CNT_RETRY_ACTIVE[1..7]. Explicit ascending Store4 writes
        // prevent FXC 10.1 /O3 raw-UAV store coalescing drops.
        MvWorkCounters.Store4(0u,   uint4(chunks, 0u, 0u, 1u | (ovf << 1u)));
        MvWorkCounters.Store4(32u,  uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(48u,  uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(64u,  uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(80u,  uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(96u,  uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(112u, uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(128u, uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(144u, uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(160u, uint4(0u, 0u, 0u, 0u));

        const uint limit = SharedActiveCount > 0u ? SharedActiveCount : InstanceCount;
        [unroll]
        for (uint bz = 0u; bz < MV_TOTAL_BUCKETS; ++bz)
        {
            const uint addr = MV_ARGS_DRAW_BASE + bz * 20u;
            MvIndirectArgs.Store4(addr, uint4(0u, 0u, 0u, 0u));
            MvIndirectArgs.Store(addr + 16u, 0u);
        }
        MvIndirectArgs.Store3(MV_ARGS_DISPATCH, uint3(0u, 0u, 0u));
        MvIndirectArgs.Store3(MV_ARGS_RETRY_DISPATCH, MakeDispatchDims((limit + 63u) >> 6u));
        return;
    }

    const uint prevOvf = allowRetry ? 0u : (MvWorkCounters.Load(MV_CNT_RETRY_ACTIVE) >> 1u);
    if (ovf != 0u)
    {
        // Fail-safe: even root-only overflowed; zero all draws so stale indices are never read.
        MvWorkCounters.Store(MV_CNT_OVERFLOW, prevOvf | ovf);
        MvWorkCounters.Store4(128u, uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(144u, uint4(0u, 0u, 0u, 0u));
        MvWorkCounters.Store4(160u, uint4(0u, 0u, 0u, 0u));
        [unroll]
        for (uint b2 = 0u; b2 < MV_TOTAL_BUCKETS; ++b2)
        {
            const uint addr = MV_ARGS_DRAW_BASE + b2 * 20u;
            MvIndirectArgs.Store4(addr, uint4(0u, 0u, 0u, 0u));
            MvIndirectArgs.Store(addr + 16u, 0u);
        }
        MvIndirectArgs.Store3(MV_ARGS_DISPATCH, uint3(0u, 0u, 0u));
        return;
    }

    if (allowRetry)
    {
        MvWorkCounters.Store(MV_CNT_RETRY_ACTIVE, 0u);
        MvIndirectArgs.Store3(MV_ARGS_RETRY_DISPATCH, uint3(0u, 0u, 0u));
    }
    else
    {
        MvWorkCounters.Store(MV_CNT_OVERFLOW, prevOvf | 8u);
    }

    MvWorkCounters.Store4(128u, uint4(bases[0], bases[1], bases[2], bases[3]));
    MvWorkCounters.Store4(144u, uint4(bases[4], bases[5], bases[6], bases[7]));
    MvWorkCounters.Store4(160u, uint4(bases[8], bases[9], bases[10], bases[11]));
    [unroll]
    for (uint b3 = 0u; b3 < MV_TOTAL_BUCKETS; ++b3)
    {
        const uint addr = MV_ARGS_DRAW_BASE + b3 * 20u;
        MvIndirectArgs.Store4(addr, uint4(counts[b3] * 3u, counts[b3] > 0u ? 1u : 0u, bases[b3] * 3u, 0u));
        MvIndirectArgs.Store(addr + 16u, 0u);
    }
    MvIndirectArgs.Store3(MV_ARGS_DISPATCH, MakeDispatchDims(totalSurvivors));
}

[numthreads(1, 1, 1)]
void CSMultiViewPrefixAndArgs()
{
    WriteMultiViewArgs(true);
}

// ---------------------------------------------------------------------------
// 5. Overflow-Only Multi-View Coarse Root Fallback (0 groups on normal frames)
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSMultiViewCoarseFallback(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint tid = LinearGid(gid) * 64u + gi;
    const uint limit = SharedActiveCount > 0u ? SharedActiveCount : InstanceCount;
    if (tid >= limit || ActiveViewsMask == 0u)
    {
        return;
    }
    uint allowedViews = ActiveViewsMask;
    uint idx = tid;
    if (SharedActiveCount > 0u)
    {
        const uint raw = ActiveShadowIndices[tid];
        if ((MultiViewFlags & MV_FLAG_PACKED_VIEW_MASK) != 0u)
        {
            idx = raw & 0x00FFFFFFu;
            allowedViews &= (raw >> 24u) & 0xFu;
        }
        else
        {
            idx = raw;
        }
    }
    if (allowedViews == 0u || idx >= InstanceCount || (((InstanceHiddenMask[idx >> 5u] >> (idx & 31u)) & 1u) != 0u))
    {
        return;
    }
    const ShadowDagInstanceGpu inst = ShadowDagInstances[idx];
    if (inst.assetIndex >= AssetCount)
    {
        return;
    }
    uint instViews = 0u;
    [unroll]
    for (uint vi = 0u; vi < MV_MAX_VIEWS; ++vi)
    {
        if (vi >= ViewCount || ((allowedViews & (1u << vi)) == 0u))
        {
            continue;
        }
        const bool skipInstSphere = (Views[vi].ViewFlags & MV_VIEW_FLAG_SKIP_INST_CULL) != 0u;
#if NANITE_SHADOW_WPO
        const float swayPadI = ShadowSwayPadInView(vi, inst);
        if ((skipInstSphere || SphereInView(vi, inst.worldSphere.xyz, inst.worldSphere.w + swayPadI)) &&
            OrthoSphereTouchesDirtyView(vi, inst.worldSphere.xyz, inst.worldSphere.w + swayPadI))
#else
        if ((skipInstSphere || SphereInView(vi, inst.worldSphere.xyz, inst.worldSphere.w)) &&
            OrthoSphereTouchesDirtyView(vi, inst.worldSphere.xyz, inst.worldSphere.w))
#endif
        {
            instViews |= 1u << vi;
        }
    }
    if (instViews == 0u)
    {
        return;
    }
    const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
    const bool uniformInst = ((inst.flags & SHADOW_DAG_INST_NON_UNIFORM) == 0u) && (inst.maxScale > 1e-6f);
    [loop]
    for (uint j = 0u; j < asset.groupCount; ++j)
    {
        const ShadowDagGroupGpu grp = ShadowDagGroups[asset.groupOffset + j];
        if ((grp.depth & 0x80000000u) == 0u)
        {
            continue;
        }
        const float3 grpCenterW = TransformDagPoint(inst, grp.center);
        const float grpRadiusW = grp.radius * inst.maxScale;
        uint grpViews = 0u;
        [unroll]
        for (uint vg = 0u; vg < MV_MAX_VIEWS; ++vg)
        {
            if ((instViews & (1u << vg)) != 0u &&
#if NANITE_SHADOW_WPO
                SphereInView(vg, grpCenterW, grpRadiusW + ShadowSwayPadInView(vg, inst)) &&
                OrthoSphereTouchesDirtyView(vg, grpCenterW, grpRadiusW + ShadowSwayPadInView(vg, inst)))
#else
                SphereInView(vg, grpCenterW, grpRadiusW) &&
                OrthoSphereTouchesDirtyView(vg, grpCenterW, grpRadiusW))
#endif
            {
                grpViews |= 1u << vg;
            }
        }
        if (grpViews == 0u)
        {
            continue;
        }
        [loop]
        for (uint k = 0u; k < grp.clusterCount; ++k)
        {
            const uint cid = grp.clusterOffset + k;
            const ShadowDagClusterGpu cl = ShadowDagClusters[cid];
            const uint triCount = cl.packedCounts >> 16u;
            if (triCount == 0u)
            {
                continue;
            }
            const uint matLocal = min(cl.packedMeta & 0xFFFFu, max(asset.materialCount, 1u) - 1u);
            const ShadowDagMaterialGpu mat = ShadowDagMaterials[asset.materialBase + matLocal];
            const bool isAlphaTest = ((mat.flags & SHADOW_DAG_FLAG_ALPHA_TEST) != 0u) ||
                                     ((inst.flags & SHADOW_DAG_INST_ALPHA_TEST) != 0u);
            if ((mat.flags & SHADOW_DAG_FLAG_ALPHA_BLEND) != 0u && !isAlphaTest)
            {
                continue;
            }
            const bool isDoubleSided = ((mat.flags & SHADOW_DAG_FLAG_DOUBLE_SIDED) != 0u) ||
                                       (((cl.packedMeta >> 24u) & SHADOW_DAG_FLAG_DOUBLE_SIDED) != 0u) ||
                                       ((inst.flags & SHADOW_DAG_INST_DOUBLE_SIDED) != 0u);
            const uint bucket = isAlphaTest ? 2u : (isDoubleSided ? 1u : 0u);
            const float3 clCenterW = TransformDagPoint(inst, cl.center);
            const float clRadiusW = cl.radius * inst.maxScale;

            bool hasCone = false;
            float3 coneAxisW = float3(0.0f, 0.0f, 0.0f);
            float coneCutoff = 1.0f;
            float3 coneApexW = float3(0.0f, 0.0f, 0.0f);
            if (bucket == 0u && uniformInst)
            {
                float3 axisL;
                int cutoffS8;
                UnpackShadowCone(cl.packedCone, axisL, cutoffS8);
                if (cutoffS8 < 127)
                {
                    hasCone = true;
                    coneAxisW = TransformDagDir(inst, axisL) / inst.maxScale;
                    coneCutoff = (float)cutoffS8 / 127.0f;
                    coneApexW = TransformDagPoint(inst, cl.coneApex);
                }
            }

            uint vm = grpViews;
            [loop]
            while (vm != 0u)
            {
                const uint v = firstbitlow(vm);
                vm &= vm - 1u;
#if NANITE_SHADOW_WPO
                const float swayPadV = ShadowSwayPadInView(v, inst);
                if (!SphereInView(v, clCenterW, clRadiusW + swayPadV))
#else
                if (!SphereInView(v, clCenterW, clRadiusW))
#endif
                {
                    continue;
                }
#if NANITE_SHADOW_WPO
                if (hasCone && swayPadV == 0.0f && Views[v].EnableConeCull != 0u)
#else
                if (hasCone && Views[v].EnableConeCull != 0u)
#endif
                {
                    const float3 viewDir = Views[v].OrthoErrorWorld > 0.0f
                        ? Views[v].LightRayDir
                        : normalize(coneApexW - Views[v].LightEyeWorld);
                    if (dot(viewDir, coneAxisW) >= coneCutoff)
                    {
                        continue;
                    }
                }
                const uint vb = v * 3u + bucket;
                uint slot = 0u;
                MvWorkCounters.InterlockedAdd(MV_CNT_TOTAL_SURVIVORS, 1u, slot);
                if (slot < SurvivorCapacity)
                {
                    uint triOff = 0u;
                    MvWorkCounters.InterlockedAdd(MV_CNT_BUCKET_CLUSTERS + vb * 4u, 1u);
                    MvWorkCounters.InterlockedAdd(MV_CNT_BUCKET_TRIS + vb * 4u, triCount, triOff);
                    ShadowDagWorkOutput[slot] = uint4(idx, cid, vb | (triCount << 4u), triOff);
                }
                else
                {
                    MvWorkCounters.InterlockedOr(MV_CNT_OVERFLOW, 2u);
                }
            }
        }
    }
}

[numthreads(1, 1, 1)]
void CSMultiViewFinalizeRetry()
{
    if (MvWorkCounters.Load(MV_CNT_RETRY_ACTIVE) == 0u)
    {
        return;
    }
    WriteMultiViewArgs(false);
}

// ---------------------------------------------------------------------------
// 7. Unified Multi-View Triangle Index Emission: 1 warp (32 threads) / surviving cluster
// ---------------------------------------------------------------------------
[numthreads(32, 1, 1)]
void CSMultiViewEmitIndices(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint slot = LinearGid(gid);
    const uint totalSurvivors = min(MvWorkCounters.Load(MV_CNT_TOTAL_SURVIVORS), SurvivorCapacity);
    if (slot >= totalSurvivors)
    {
        return;
    }
    const uint4 sv = ShadowDagWorkInput[slot];
    const uint vb = sv.z & 15u;
    const uint triCount = min(sv.z >> 4u, 128u);
    const uint bucketBase = MvWorkCounters.Load(MV_CNT_BUCKET_TRI_BASE + vb * 4u);
    const uint dstBase = bucketBase + sv.w;
    const ShadowDagClusterGpu cl = ShadowDagClusters[sv.y];
    const uint encodedSlot = slot << 8u;

    [loop]
    for (uint lane = gi; lane < triCount; lane += 32u)
    {
        const uint dstTri = dstBase + lane;
        if (dstTri >= IndexTriCapacity)
        {
            continue;
        }
        const uint packed = ShadowDagPackedTriangles[cl.triangleOffset + lane];
        const uint3 localIdx = uint3(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
        VisibleShadowIndices.Store3(dstTri * 12u, encodedSlot | localIdx);
    }
}
