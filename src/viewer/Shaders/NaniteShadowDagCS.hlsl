// SkyrimNanite - Track A M1: Cluster-DAG texel/error-driven shadow culling & index emission (cs_5_0).
//
// Strictly opt-in (NaniteShadowLod=true). Existing NaniteShadowCS.hlsl remains untouched for default-OFF parity.
//
// Pipeline per cascade:
//   1. CSShadowDagInstanceCull     1 thread / instance      frustum + O(levels) error window -> GroupChunks
//   2. CSShadowDagBuildGroupArgs   1 thread                 GroupChunks count -> DispatchIndirect args
//   3. CSShadowDagGroupClusterCull 1 group / 64 groups      exact crack-free DAG cut + frustum + cone -> VisibleSurvivors
//   4. CSShadowDagPrefixAndArgs    1 thread                 3-bucket prefix -> DrawIndexedInstancedIndirect + Emit args
//   5. CSShadowDagEmitIndices      1 group / survivor       unpacks cluster triangles -> R32_UINT index buffer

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

#define SHADOW_SW_FLAG_ENABLE        1u
#define SHADOW_SW_FLAG_VSM_MASK      2u
#define SHADOW_SW_FLAG_REVERSE_Z     4u
#define SHADOW_SW_FLAG_FRONT_CCW     8u
#define SHADOW_SW_FLAG_VSM_PAGE_MASK 16u

#define SHADOW_DAG_ROW_GROUPS        32768u

// DagWorkCounters byte offsets (112 bytes total, cleared to 0 each cascade):
#define DAG_CNT_GROUP_CHUNKS         0u
#define DAG_CNT_VISIBLE_INST         4u
#define DAG_CNT_BUCKET_CLUSTERS      8u   // + 4 * b (b = 0,1,2)
#define DAG_CNT_BUCKET_TRIS          20u  // + 4 * b (b = 0,1,2)
#define DAG_CNT_OVERFLOW             32u  // bit0: chunks, bit1: survivors, bit2: indices, bit3: fallback ok, bit4: sw ovf
#define DAG_CNT_BUCKET_TRI_BASE      36u  // + 4 * b (b = 0,1,2)
#define DAG_CNT_TOTAL_SURVIVORS      48u
#define DAG_CNT_RETRY_ACTIVE         52u
#define DAG_CNT_SW_SURVIVORS         56u
#define DAG_CNT_SW_TRIS              60u
#define DAG_CNT_SW_TILE_MASK         80u  // 8 uints (bytes 80..111): 256-bit 64x64 tile mask touched by SW clusters

// DagIndirectArgs byte offsets (128 bytes total):
//   [0..19]    Bucket 0 DrawIndexedInstancedIndirect (opaque single-sided, PS=nullptr, CULL_BACK)
//   [20..39]   Bucket 1 DrawIndexedInstancedIndirect (opaque double-sided, PS=nullptr, CULL_NONE)
//   [40..59]   Bucket 2 DrawIndexedInstancedIndirect (alpha-tested, PS=alpha, CULL_NONE)
//   [64..75]   DispatchIndirect args (group cull in pass 2, index emit in pass 4/6)
//   [80..91]   DispatchIndirect args for coarse root-only fallback on overflow (0,0,0 on normal frames)
//   [96..107]  DispatchIndirect args for M2 SW micro-tri shadow raster (0,0,0 when disabled/empty)
//   [112..127] DrawInstancedIndirect args for M2 SW depth copy (3, swCount>0 ? 1 : 0, 0, 0)
#define DAG_ARGS_DRAW_BASE           0u
#define DAG_ARGS_DISPATCH            64u
#define DAG_ARGS_RETRY_DISPATCH      80u
#define DAG_ARGS_SW_DISPATCH         96u
#define DAG_ARGS_SW_COPY_DRAW        112u

struct ShadowDagInstanceGpu // 80 bytes
{
    float4 worldRow0;
    float4 worldRow1;
    float4 worldRow2;
    float4 worldSphere; // center.xyz, radius
    uint   assetIndex;
    uint   flags;       // bit 0: non-uniform or negative-det scale (disables cone cull)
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
    float4 lodSphere;   // encloses all vertices, clusters, AND DAG group spheres (for conservative dMin/dMax)
};

struct ShadowDagLevelGpu    // 16 bytes
{
    uint  groupListOffset;
    uint  groupCount;
    float maxGroupError;
    float minRefinedError;
};

struct ShadowDagGroupGpu    // 32 bytes (exact mirror of SnanGpuGroup)
{
    float3 center;
    float  radius;
    float  error;
    uint   clusterOffset;
    uint   clusterCount;
    uint   depth;
};

struct ShadowDagClusterGpu  // 80 bytes (exact mirror of SnanGpuCluster)
{
    float3 center;
    float  radius;
    float3 aabbMin;
    uint   vertexOffset;
    float3 aabbMax;
    uint   triangleOffset;
    int    refinedGroup;
    uint   parentGroup;
    uint   packedCounts;    // low 16: vertexCount, high 16: triangleCount
    uint   packedMeta;      // 0..15 material, 16..23 lodLevel, 24..31 flags
    float3 coneApex;
    uint   packedCone;      // int8x3 axis + int8 cutoff
};

struct ShadowDagMaterialGpu // 16 bytes
{
    uint  flags;            // low bits: ALPHA_TEST | DOUBLE_SIDED | ALPHA_BLEND
    uint  diffuseSlice;
    float alphaThreshold;
    uint  pad;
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
    float  OrthoErrorWorld;     // > 0: orthographic world-space error threshold; <= 0: perspective mode
    float  PerspProjScale;      // 0.5 * viewportHeight * projY (perspective spotlights)
    float  ErrorTexels;         // texel error threshold (perspective mode)
    uint   EnableConeCull;      // 1 only when ortho/persp front-face winding matches CULL_BACK
    float3 LightRayDir;         // unit light travel direction (ortho mode)
    uint   CascadeFlags;
    // Track A M2: VSM-Lite dirty-page mask + SW micro-tri shadow raster settings (bytes 256..367)
    uint4  PageDirtyMask0;      // rows 0..7  (16 bits/row, 2 rows/uint) - evicted 64x64 pages
    uint4  PageDirtyMask1;      // rows 8..15 (16 bits/row, 2 rows/uint)
    float  QuadWidth;
    float  QuadHeight;
    float  SwMaxClusterExtentPx;
    uint   SwFlags;             // bit0: SwEnable, bit1: VsmMask, bit2: ReverseZ, bit3: FrontCCW, bit4: VsmPageMask
    float  DepthBias;
    float  DepthBiasClamp;
    float  SlopeScaledDepthBias;
    uint   SwSurvivorCapacity;
    uint4  VsmExposeRect0;      // [x0, y0, x1, y1] exact exposed pan strip 0 (empty if x0 >= x1 || y0 >= y1)
    uint4  VsmExposeRect1;      // [x0, y0, x1, y1] exact exposed pan strip 1
    int4   SwClipRect;          // [minX, minY, maxX, maxY] inclusive local clip bounds for SW raster
#if NANITE_SHADOW_WPO
    // M0 UE 5.8 WPO Disable Distance + Tree Wind (bytes 368..399)
    float4 TreeWind;            // xy = normalized wind dir, z = sway amplitude (0 = off), w = time (s)
    float4 WpoCameraAndCutoff;  // xy = camera XY, z = TreeSwayDisableDistance (0 = no cutoff), w = 0
#endif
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
RWByteAddressBuffer                    DagWorkCounters          : register(u1);
RWByteAddressBuffer                    DagIndirectArgs          : register(u2);
RWByteAddressBuffer                    VisibleShadowIndices     : register(u3);
RWStructuredBuffer<uint4>              ShadowDagSwSurvivors     : register(u4);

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

float3 TransformDagDir(ShadowDagInstanceGpu inst, float3 d)
{
    return float3(dot(inst.worldRow0.xyz, d), dot(inst.worldRow1.xyz, d), dot(inst.worldRow2.xyz, d));
}

#if NANITE_SHADOW_WPO
float ShadowSwayPad(ShadowDagInstanceGpu inst)
{
    if ((inst.flags & SHADOW_DAG_INST_TREE_SWAY) == 0u || TreeWind.z <= 0.0f)
    {
        return 0.0f;
    }
    float fade = 1.0f;
    if (WpoCameraAndCutoff.z > 1e-3f)
    {
        const float2 originXY = float2(inst.worldRow0.w, inst.worldRow1.w);
        fade = 1.0f - smoothstep(WpoCameraAndCutoff.z * 0.80f, WpoCameraAndCutoff.z, length(originXY - WpoCameraAndCutoff.xy));
        if (fade <= 0.0f)
        {
            return 0.0f;
        }
    }
    return 1.6f * TreeWind.z * fade;
}
#endif

bool SphereInCascade(float3 center, float radius)
{
    if (HasClipPlanes == 0u)
    {
        return true;
    }
    [unroll]
    for (uint p = 0u; p < 6u; ++p)
    {
        if (dot(ClipPlanes[p].xyz, center) + ClipPlanes[p].w < -radius)
        {
            return false;
        }
    }
    return true;
}

uint GetPageDirtyRow(uint gy)
{
    const uint wordIdx = gy >> 1u;
    const uint word = wordIdx < 4u ? PageDirtyMask0[wordIdx] : PageDirtyMask1[wordIdx - 4u];
    return ((gy & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
}

bool AnyDirtyPageInRect(float pxMin, float pyMin, float pxMax, float pyMax)
{
    if (pxMax < 0.0f || pxMin >= QuadWidth || pyMax < 0.0f || pyMin >= QuadHeight)
    {
        return false;
    }
    // Pixel-exact pan exposed border strips (checked in O(1) before any 64x64 page bitmask loop).
    if (VsmExposeRect0.x < VsmExposeRect0.z && VsmExposeRect0.y < VsmExposeRect0.w)
    {
        if (pxMax >= (float)VsmExposeRect0.x - 1.0f && pxMin <= (float)VsmExposeRect0.z + 1.0f &&
            pyMax >= (float)VsmExposeRect0.y - 1.0f && pyMin <= (float)VsmExposeRect0.w + 1.0f)
        {
            return true;
        }
    }
    if (VsmExposeRect1.x < VsmExposeRect1.z && VsmExposeRect1.y < VsmExposeRect1.w)
    {
        if (pxMax >= (float)VsmExposeRect1.x - 1.0f && pxMin <= (float)VsmExposeRect1.z + 1.0f &&
            pyMax >= (float)VsmExposeRect1.y - 1.0f && pyMin <= (float)VsmExposeRect1.w + 1.0f)
        {
            return true;
        }
    }
    if ((SwFlags & SHADOW_SW_FLAG_VSM_PAGE_MASK) == 0u)
    {
        return false;
    }
    const uint shiftX = (QuadWidth > 1024.5f) ? 7u : 6u;
    const uint shiftY = (QuadHeight > 1024.5f) ? 7u : 6u;
    const uint gx0 = (uint)clamp((int)floor(pxMin - 1.0f) >> shiftX, 0, 15);
    const uint gx1 = (uint)clamp((int)floor(pxMax + 1.0f) >> shiftX, 0, 15);
    const uint gy0 = (uint)clamp((int)floor(pyMin - 1.0f) >> shiftY, 0, 15);
    const uint gy1 = (uint)clamp((int)floor(pyMax + 1.0f) >> shiftY, 0, 15);
    const uint rowMask = (((2u << (gx1 - gx0)) - 1u) << gx0) & 0xFFFFu;
    [loop]
    for (uint gy = gy0; gy <= gy1; ++gy)
    {
        if ((GetPageDirtyRow(gy) & rowMask) != 0u)
        {
            return true;
        }
    }
    return false;
}

bool OrthoSphereTouchesDirtyPages(float3 centerW, float radiusW)
{
    if ((SwFlags & SHADOW_SW_FLAG_VSM_MASK) == 0u || OrthoErrorWorld <= 0.0f || IsParabolic != 0u)
    {
        return true;
    }
    const float invW = rcp(max(abs(CascadeViewProjRel._44), 1e-6f)) * (CascadeViewProjRel._44 < 0.0f ? -1.0f : 1.0f);
    const float3 cNdc = mul(float4(centerW - PosAdjust, 1.0f), CascadeViewProjRel).xyz * invW;
    const float rx = length(float3(CascadeViewProjRel._11, CascadeViewProjRel._21, CascadeViewProjRel._31)) * abs(invW) * radiusW;
    const float ry = length(float3(CascadeViewProjRel._12, CascadeViewProjRel._22, CascadeViewProjRel._32)) * abs(invW) * radiusW;
    const float pxMin = ((cNdc.x - rx) * 0.5f + 0.5f) * QuadWidth;
    const float pxMax = ((cNdc.x + rx) * 0.5f + 0.5f) * QuadWidth;
    const float pyMin = (-(cNdc.y + ry) * 0.5f + 0.5f) * QuadHeight;
    const float pyMax = (-(cNdc.y - ry) * 0.5f + 0.5f) * QuadHeight;
    return AnyDirtyPageInRect(pxMin, pyMin, pxMax, pyMax);
}

bool GroupExceedsError(ShadowDagGroupGpu grp, ShadowDagInstanceGpu inst)
{
    if (grp.error >= 1e20f)
    {
        return true;
    }
    const float worldErr = grp.error * inst.maxScale;
    if (OrthoErrorWorld > 0.0f)
    {
        return worldErr > OrthoErrorWorld;
    }
    const float3 worldC = TransformDagPoint(inst, grp.center);
    const float d = max(length(worldC - LightEyeWorld) - grp.radius * inst.maxScale, ZNear);
    return (worldErr / d) * PerspProjScale > ErrorTexels;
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
// 1. Instance cull + O(levels) DAG level windowing -> GroupChunks
// ---------------------------------------------------------------------------
groupshared uint gsInstAlloc;
groupshared uint gsInstBase;
groupshared uint gsVisInstCount;

[numthreads(64, 1, 1)]
void CSShadowDagInstanceCull(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gi == 0u)
    {
        gsInstAlloc = 0u;
        gsInstBase = 0u;
        gsVisInstCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint rowGroups = ActiveIndexCount > 0u ? ActiveDispatchRowGroups : DispatchRowGroups;
    const uint tid = (gid.y * rowGroups + gid.x) * 64u + gi;
    const uint limit = ActiveIndexCount > 0u ? ActiveIndexCount : InstanceCount;

    uint idx = 0u;
    uint levelOffset = 0u;
    uint levelMask = 0u;
    uint groupWorkCount = 0u;
    bool visible = false;

    if (tid < limit)
    {
        idx = ActiveIndexCount > 0u ? ActiveShadowIndices[tid] : tid;
        if (idx < InstanceCount && (((InstanceHiddenMask[idx >> 5u] >> (idx & 31u)) & 1u) == 0u))
        {
            const ShadowDagInstanceGpu inst = ShadowDagInstances[idx];
#if NANITE_SHADOW_WPO
            const float swayPad = ShadowSwayPad(inst);
            // When ActiveIndexCount > 0, instances already passed Skyrim's own cascade culling; skip instance-level
            // world-sphere rejection so nothing is over-culled, while keeping group & cluster frustum culling active.
            if (inst.assetIndex < AssetCount &&
                (ActiveIndexCount != 0u || SphereInCascade(inst.worldSphere.xyz, inst.worldSphere.w + swayPad)) &&
                OrthoSphereTouchesDirtyPages(inst.worldSphere.xyz, inst.worldSphere.w + swayPad))
#else
            // When ActiveIndexCount > 0, instances already passed Skyrim's own cascade culling; skip instance-level
            // world-sphere rejection so nothing is over-culled, while keeping group & cluster frustum culling active.
            if (inst.assetIndex < AssetCount &&
                (ActiveIndexCount != 0u || SphereInCascade(inst.worldSphere.xyz, inst.worldSphere.w)) &&
                OrthoSphereTouchesDirtyPages(inst.worldSphere.xyz, inst.worldSphere.w))
#endif
            {
                const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
                levelOffset = asset.levelOffset;
                const uint levelCount = min(asset.levelCount, 32u);
                const float maxScale = inst.maxScale;
                // Use the group-enclosing lodSphere (never a tighter caller-supplied worldSphere) so dMin/dMax
                // strictly bracket every group's distance under perspective and paraboloid lights.
                const float3 lodCenterW = TransformDagPoint(inst, asset.lodSphere.xyz);
                const float lodRadiusW = asset.lodSphere.w * maxScale;
                const float dist = length(lodCenterW - LightEyeWorld);
                const float dMin = max(dist - lodRadiusW, ZNear);
                const float dMax = max(dist + lodRadiusW, ZNear);
                const float perspK = maxScale * PerspProjScale;

                [loop]
                for (uint l = 0u; l < levelCount; ++l)
                {
                    const ShadowDagLevelGpu lv = ShadowDagLevels[levelOffset + l];
                    if (lv.groupCount == 0u)
                    {
                        continue;
                    }
                    bool parentOver = false;
                    bool refinedUnder = false;
                    if (OrthoErrorWorld > 0.0f)
                    {
                        parentOver = (l + 1u == levelCount) || (lv.maxGroupError >= 1e20f) || (lv.maxGroupError * maxScale > OrthoErrorWorld * 0.99f);
                        refinedUnder = (lv.minRefinedError < 1e20f) && (lv.minRefinedError * maxScale <= OrthoErrorWorld * 1.01f);
                    }
                    else
                    {
                        parentOver = (l + 1u == levelCount) || (lv.maxGroupError >= 1e20f) || ((lv.maxGroupError * perspK) / dMin > ErrorTexels * 0.99f);
                        refinedUnder = (lv.minRefinedError < 1e20f) && ((lv.minRefinedError * perspK) / dMax <= ErrorTexels * 1.01f);
                    }
                    if (parentOver && refinedUnder)
                    {
                        levelMask |= 1u << l;
                        groupWorkCount += (lv.groupCount + 3u) >> 2u; // pack up to 4 groups per uint4 (256 groups/WG, ~4x occupancy)
                    }
                }
                visible = (groupWorkCount > 0u);
            }
        }
    }

    uint localOff = 0u;
    if (visible)
    {
        InterlockedAdd(gsVisInstCount, 1u);
        InterlockedAdd(gsInstAlloc, groupWorkCount, localOff);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u)
    {
        if (gsVisInstCount != 0u)
        {
            DagWorkCounters.InterlockedAdd(DAG_CNT_VISIBLE_INST, gsVisInstCount);
        }
        uint base = 0u;
        if (gsInstAlloc != 0u)
        {
            DagWorkCounters.InterlockedAdd(DAG_CNT_GROUP_CHUNKS, gsInstAlloc, base);
        }
        gsInstBase = base;
    }
    GroupMemoryBarrierWithGroupSync();

    if (visible)
    {
        uint dst = gsInstBase + localOff;
        uint mask = levelMask;
        [loop]
        while (mask != 0u)
        {
            const uint l = firstbitlow(mask);
            mask &= mask - 1u;
            const ShadowDagLevelGpu lv = ShadowDagLevels[levelOffset + l];
            [loop]
            for (uint c = 0u; c < lv.groupCount; c += 4u)
            {
                if (dst < GroupChunkCapacity)
                {
                    ShadowDagWorkOutput[dst] = uint4(idx, lv.groupListOffset + c, min(4u, lv.groupCount - c), 0u);
                }
                else
                {
                    DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, 1u);
                }
                ++dst;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Build DispatchIndirect args for group/cluster culling (16 packets x 4 groups = 64 threads/WG)
// ---------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSShadowDagBuildGroupArgs()
{
    const uint packets = min(DagWorkCounters.Load(DAG_CNT_GROUP_CHUNKS), GroupChunkCapacity);
    DagIndirectArgs.Store3(DAG_ARGS_DISPATCH, MakeDispatchDims((packets + 15u) >> 4u));
}

// ---------------------------------------------------------------------------
// 3. Group & Cluster exact crack-free DAG cut + frustum + cone cull
// ---------------------------------------------------------------------------
groupshared uint gsSurvCount;
groupshared uint gsSurvBase;
groupshared uint gsSwCount;
groupshared uint gsSwBase;
groupshared uint gsSwTris;
groupshared uint gsBucketClusters[3];
groupshared uint gsBucketTris[3];
groupshared uint gsBucketTriBase[3];
groupshared uint gsSwTileMask[8];

[numthreads(64, 1, 1)]
void CSShadowDagGroupClusterCull(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gi == 0u)
    {
        gsSurvCount = 0u;
        gsSurvBase = 0u;
        gsSwCount = 0u;
        gsSwBase = 0u;
        gsSwTris = 0u;
    }
    if (gi < 3u)
    {
        gsBucketClusters[gi] = 0u;
        gsBucketTris[gi] = 0u;
        gsBucketTriBase[gi] = 0u;
    }
    if (gi < 8u)
    {
        gsSwTileMask[gi] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint packetIdx = LinearGid(gid) * 16u + (gi >> 2u);
    const uint subLane = gi & 3u;
    const uint packetCount = min(DagWorkCounters.Load(DAG_CNT_GROUP_CHUNKS), GroupChunkCapacity);

    uint outClusterIdx[16];
    uint outBucket[16];
    uint outTris[16];
    uint outCount = 0u;
    uint swClusterIdx[16];
    uint swFlagsLocal[16];
    uint swTileBoundsLocal[16];
    uint swOutCount = 0u;
    uint mySwTris = 0u;
    uint instIdx = 0u;

    uint myBucketClusters[3] = { 0u, 0u, 0u };
    uint myBucketTris[3] = { 0u, 0u, 0u };

    const bool useOrthoProj = (OrthoErrorWorld > 0.0f && IsParabolic == 0u);
    const bool enableSw = ((SwFlags & SHADOW_SW_FLAG_ENABLE) != 0u) && useOrthoProj && (SwSurvivorCapacity > 0u);
    const bool enableVsm = ((SwFlags & SHADOW_SW_FLAG_VSM_MASK) != 0u) && useOrthoProj;
    const float orthoInvW = useOrthoProj
        ? (rcp(max(abs(CascadeViewProjRel._44), 1e-6f)) * (CascadeViewProjRel._44 < 0.0f ? -1.0f : 1.0f))
        : 1.0f;

    if (packetIdx < packetCount)
    {
        const uint4 chunk = ShadowDagWorkInput[packetIdx];
        instIdx = chunk.x;
        if (subLane < chunk.z)
        {
            const ShadowDagInstanceGpu inst = ShadowDagInstances[instIdx];
            const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
            const uint groupIdx = ShadowDagSortedGroups[chunk.y + subLane];
            const ShadowDagGroupGpu grp = ShadowDagGroups[groupIdx];

            if (GroupExceedsError(grp, inst))
            {
#if NANITE_SHADOW_WPO
                const float swayPad = ShadowSwayPad(inst);
#endif
                const float3 grpCenterW = TransformDagPoint(inst, grp.center);
                const float grpRadiusW = grp.radius * inst.maxScale;
#if NANITE_SHADOW_WPO
                if (SphereInCascade(grpCenterW, grpRadiusW + swayPad) && OrthoSphereTouchesDirtyPages(grpCenterW, grpRadiusW + swayPad))
#else
                if (SphereInCascade(grpCenterW, grpRadiusW) && OrthoSphereTouchesDirtyPages(grpCenterW, grpRadiusW))
#endif
                {
                    // Precompute world-to-NDC linear axes once per group when SW or VSM tight OBB projection is active.
                    float3 ax0 = float3(0.0f, 0.0f, 0.0f);
                    float3 ax1 = float3(0.0f, 0.0f, 0.0f);
                    float3 ax2 = float3(0.0f, 0.0f, 0.0f);
#if NANITE_SHADOW_WPO
                    float3 swayNdcPad = float3(0.0f, 0.0f, 0.0f);
#endif
                    if (enableSw || enableVsm)
                    {
                        ax0 = mul(float4(inst.worldRow0.x, inst.worldRow1.x, inst.worldRow2.x, 0.0f), CascadeViewProjRel).xyz * orthoInvW;
                        ax1 = mul(float4(inst.worldRow0.y, inst.worldRow1.y, inst.worldRow2.y, 0.0f), CascadeViewProjRel).xyz * orthoInvW;
                        ax2 = mul(float4(inst.worldRow0.z, inst.worldRow1.z, inst.worldRow2.z, 0.0f), CascadeViewProjRel).xyz * orthoInvW;
#if NANITE_SHADOW_WPO
                        if (swayPad > 0.0f)
                        {
                            swayNdcPad = swayPad * float3(
                                length(CascadeViewProjRel._11_21_31),
                                length(CascadeViewProjRel._12_22_32),
                                length(CascadeViewProjRel._13_23_33)) * abs(orthoInvW);
                        }
#endif
                    }

                    const uint cCount = grp.clusterCount;
                    [loop]
                    for (uint k = 0u; k < cCount; ++k)
                    {
                        const uint cid = grp.clusterOffset + k;
                        const ShadowDagClusterGpu cl = ShadowDagClusters[cid];
                        if (cl.refinedGroup >= 0)
                        {
                            if (GroupExceedsError(ShadowDagGroups[(uint)cl.refinedGroup], inst))
                            {
                                continue;
                            }
                        }
                        const uint triCount = cl.packedCounts >> 16u;
                        if (triCount == 0u)
                        {
                            continue;
                        }
                        const float3 clCenterW = TransformDagPoint(inst, cl.center);
                        const float clRadiusW = cl.radius * inst.maxScale;
#if NANITE_SHADOW_WPO
                        if (!SphereInCascade(clCenterW, clRadiusW + swayPad))
#else
                        if (!SphereInCascade(clCenterW, clRadiusW))
#endif
                        {
                            continue;
                        }

                        bool routeSw = false;
                        float clPxMin = 0.0f, clPxMax = 0.0f, clPyMin = 0.0f, clPyMax = 0.0f;
                        if (enableSw || enableVsm)
                        {
                            const float3 localC = 0.5f * (cl.aabbMin + cl.aabbMax);
                            const float3 localE = 0.5f * (cl.aabbMax - cl.aabbMin);
                            const float3 worldC = TransformDagPoint(inst, localC);
                            const float3 ndcC = mul(float4(worldC - PosAdjust, 1.0f), CascadeViewProjRel).xyz * orthoInvW;
#if NANITE_SHADOW_WPO
                            const float3 ndcE = abs(ax0) * localE.x + abs(ax1) * localE.y + abs(ax2) * localE.z + swayNdcPad;
#else
                            const float3 ndcE = abs(ax0) * localE.x + abs(ax1) * localE.y + abs(ax2) * localE.z;
#endif
                            const float3 ndcMin = ndcC - ndcE;
                            const float3 ndcMax = ndcC + ndcE;
                            clPxMin = (ndcMin.x * 0.5f + 0.5f) * QuadWidth;
                            clPxMax = (ndcMax.x * 0.5f + 0.5f) * QuadWidth;
                            clPyMin = (-ndcMax.y * 0.5f + 0.5f) * QuadHeight;
                            clPyMax = (-ndcMin.y * 0.5f + 0.5f) * QuadHeight;
                            if (clPxMax < 0.0f || clPxMin >= QuadWidth || clPyMax < 0.0f || clPyMin >= QuadHeight ||
                                (ClampedPancake == 0u && ndcMax.z < 0.0f) || ndcMin.z > 1.0f)
                            {
                                continue;
                            }
                            if (enableVsm && !AnyDirtyPageInRect(clPxMin, clPyMin, clPxMax, clPyMax))
                            {
                                continue;
                            }
#if NANITE_SHADOW_WPO
                            if (enableSw && swayPad == 0.0f && ndcMin.z >= 0.0f && ndcMax.z <= 1.0f)
#else
                            if (enableSw && ndcMin.z >= 0.0f && ndcMax.z <= 1.0f)
#endif
                            {
                                const float extentPx = max(clPxMax - clPxMin, clPyMax - clPyMin);
                                routeSw = (extentPx <= SwMaxClusterExtentPx);
                            }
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

                        // Normal-cone backface cull for opaque single-sided clusters only (matches HW CULL_BACK).
#if NANITE_SHADOW_WPO
                        if (bucket == 0u && swayPad == 0.0f && EnableConeCull != 0u && (inst.flags & SHADOW_DAG_INST_NON_UNIFORM) == 0u &&
                            inst.maxScale > 1e-6f)
#else
                        if (bucket == 0u && EnableConeCull != 0u && (inst.flags & SHADOW_DAG_INST_NON_UNIFORM) == 0u &&
                            inst.maxScale > 1e-6f)
#endif
                        {
                            float3 axis;
                            int cutoffS8;
                            UnpackShadowCone(cl.packedCone, axis, cutoffS8);
                            if (cutoffS8 < 127)
                            {
                                const float3 axisW = TransformDagDir(inst, axis) / inst.maxScale;
                                float3 viewDir;
                                if (OrthoErrorWorld > 0.0f)
                                {
                                    viewDir = LightRayDir;
                                }
                                else
                                {
                                    viewDir = normalize(TransformDagPoint(inst, cl.coneApex) - LightEyeWorld);
                                }
                                if (dot(viewDir, axisW) >= (float)cutoffS8 / 127.0f)
                                {
                                    continue;
                                }
                            }
                        }

                        if (routeSw && bucket != 2u)
                        {
                            // Mark touched 64x64 tiles so VSShadowSwCopyTiles only shades/clears active tiles.
                            const uint sgx0 = (uint)clamp((int)floor(clPxMin - 2.0f) >> 6, 0, 15);
                            const uint sgx1 = (uint)clamp((int)floor(clPxMax + 2.0f) >> 6, 0, 15);
                            const uint sgy0 = (uint)clamp((int)floor(clPyMin - 2.0f) >> 6, 0, 15);
                            const uint sgy1 = (uint)clamp((int)floor(clPyMax + 2.0f) >> 6, 0, 15);
                            const uint sRowBits = (((2u << (sgx1 - sgx0)) - 1u) << sgx0) & 0xFFFFu;
                            [loop]
                            for (uint sgy = sgy0; sgy <= sgy1; ++sgy)
                            {
                                InterlockedOr(gsSwTileMask[sgy >> 1u], sRowBits << ((sgy & 1u) << 4u));
                            }
                            const uint tileBoundsPacked = sgx0 | (sgx1 << 4u) | (sgy0 << 8u) | (sgy1 << 12u);
                            if (swOutCount < 16u)
                            {
                                swClusterIdx[swOutCount] = cid;
                                swFlagsLocal[swOutCount] = isDoubleSided ? 1u : 0u;
                                swTileBoundsLocal[swOutCount] = tileBoundsPacked;
                                ++swOutCount;
                                mySwTris += triCount;
                            }
                            else
                            {
                                uint swSlot = 0u;
                                DagWorkCounters.InterlockedAdd(DAG_CNT_SW_SURVIVORS, 1u, swSlot);
                                if (swSlot < SwSurvivorCapacity)
                                {
                                    DagWorkCounters.InterlockedAdd(DAG_CNT_SW_TRIS, triCount);
                                    ShadowDagSwSurvivors[swSlot] = uint4(instIdx, cid, isDoubleSided ? 1u : 0u, tileBoundsPacked);
                                }
                                else
                                {
                                    DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, 16u);
                                }
                            }
                            continue;
                        }

                        if (outCount < 16u)
                        {
                            outClusterIdx[outCount] = cid;
                            outBucket[outCount] = bucket;
                            outTris[outCount] = triCount;
                            ++outCount;
                            ++myBucketClusters[bucket];
                            myBucketTris[bucket] += triCount;
                        }
                        else
                        {
                            // Rare fallback for groups with > 16 surviving clusters: emit directly.
                            uint slot = 0u;
                            DagWorkCounters.InterlockedAdd(DAG_CNT_TOTAL_SURVIVORS, 1u, slot);
                            if (slot < SurvivorCapacity)
                            {
                                uint triOff = 0u;
                                DagWorkCounters.InterlockedAdd(DAG_CNT_BUCKET_CLUSTERS + bucket * 4u, 1u);
                                DagWorkCounters.InterlockedAdd(DAG_CNT_BUCKET_TRIS + bucket * 4u, triCount, triOff);
                                ShadowDagWorkOutput[slot] = uint4(instIdx, cid, bucket | (triCount << 2u), triOff);
                            }
                            else
                            {
                                DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, 2u);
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
    uint localSwBase = 0u;
    if (swOutCount != 0u)
    {
        InterlockedAdd(gsSwCount, swOutCount, localSwBase);
        InterlockedAdd(gsSwTris, mySwTris);
    }
    uint localTriOff[3] = { 0u, 0u, 0u };
    [unroll]
    for (uint b = 0u; b < 3u; ++b)
    {
        if (myBucketClusters[b] != 0u)
        {
            InterlockedAdd(gsBucketClusters[b], myBucketClusters[b]);
        }
        if (myBucketTris[b] != 0u)
        {
            InterlockedAdd(gsBucketTris[b], myBucketTris[b], localTriOff[b]);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u)
    {
        if (gsSurvCount != 0u)
        {
            uint base = 0u;
            DagWorkCounters.InterlockedAdd(DAG_CNT_TOTAL_SURVIVORS, gsSurvCount, base);
            gsSurvBase = base;
        }
        if (gsSwCount != 0u)
        {
            uint swBase = 0u;
            DagWorkCounters.InterlockedAdd(DAG_CNT_SW_SURVIVORS, gsSwCount, swBase);
            gsSwBase = swBase;
            DagWorkCounters.InterlockedAdd(DAG_CNT_SW_TRIS, gsSwTris);
        }
    }
    if (gi < 3u)
    {
        if (gsBucketClusters[gi] != 0u)
        {
            DagWorkCounters.InterlockedAdd(DAG_CNT_BUCKET_CLUSTERS + gi * 4u, gsBucketClusters[gi]);
        }
        if (gsBucketTris[gi] != 0u)
        {
            uint tbase = 0u;
            DagWorkCounters.InterlockedAdd(DAG_CNT_BUCKET_TRIS + gi * 4u, gsBucketTris[gi], tbase);
            gsBucketTriBase[gi] = tbase;
        }
    }
    if (gi < 8u && gsSwTileMask[gi] != 0u)
    {
        DagWorkCounters.InterlockedOr(DAG_CNT_SW_TILE_MASK + gi * 4u, gsSwTileMask[gi]);
    }
    GroupMemoryBarrierWithGroupSync();

    uint cursor[3] = {
        gsBucketTriBase[0] + localTriOff[0],
        gsBucketTriBase[1] + localTriOff[1],
        gsBucketTriBase[2] + localTriOff[2]
    };
    [loop]
    for (uint e = 0u; e < outCount; ++e)
    {
        const uint slot = gsSurvBase + localSlotBase + e;
        const uint b = outBucket[e];
        const uint tc = outTris[e];
        if (slot < SurvivorCapacity)
        {
            ShadowDagWorkOutput[slot] = uint4(instIdx, outClusterIdx[e], b | (tc << 2u), cursor[b]);
        }
        else
        {
            DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, 2u);
        }
        cursor[b] += tc;
    }
    [loop]
    for (uint s = 0u; s < swOutCount; ++s)
    {
        const uint swSlot = gsSwBase + localSwBase + s;
        if (swSlot < SwSurvivorCapacity)
        {
            ShadowDagSwSurvivors[swSlot] = uint4(instIdx, swClusterIdx[s], swFlagsLocal[s], swTileBoundsLocal[s]);
        }
        else
        {
            DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, 16u);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Bucket prefix sum -> DrawIndexedInstancedIndirect args + Emit / SW / Coarse Fallback args
// ---------------------------------------------------------------------------
void WriteShadowDagArgs(bool allowRetry)
{
    uint ovf = DagWorkCounters.Load(DAG_CNT_OVERFLOW);
    if (allowRetry && DagWorkCounters.Load(DAG_CNT_GROUP_CHUNKS) > GroupChunkCapacity)
    {
        ovf |= 1u;
    }
    const uint totalSurvivors = DagWorkCounters.Load(DAG_CNT_TOTAL_SURVIVORS);
    if (totalSurvivors > SurvivorCapacity)
    {
        ovf |= 2u;
    }
    const uint swSurvivors = allowRetry ? DagWorkCounters.Load(DAG_CNT_SW_SURVIVORS) : 0u;
    if (allowRetry && swSurvivors > SwSurvivorCapacity)
    {
        ovf |= 16u;
    }

    uint counts[3];
    uint bases[3];
    uint running = 0u;
    [unroll]
    for (uint b = 0u; b < 3u; ++b)
    {
        counts[b] = DagWorkCounters.Load(DAG_CNT_BUCKET_TRIS + b * 4u);
        bases[b] = running;
        if (counts[b] > IndexTriCapacity - min(running, IndexTriCapacity))
        {
            ovf |= 4u;
        }
        running += min(counts[b], IndexTriCapacity - min(running, IndexTriCapacity));
    }

    if (ovf != 0u && allowRetry)
    {
        // Trigger on-GPU coarse root-only fallback instead of dropping shadows when fine detail overflows.
        // Use explicit ascending Store4 calls (offsets 8..68) so FXC 10.1 /O3 store coalescing never drops stores.
        DagWorkCounters.Store4(DAG_CNT_BUCKET_CLUSTERS, uint4(0u, 0u, 0u, 0u)); // 8, 12, 16, 20
        DagWorkCounters.Store4(DAG_CNT_BUCKET_TRIS + 4u, uint4(0u, 0u, 0u, 0u)); // 24, 28, 32, 36
        DagWorkCounters.Store4(DAG_CNT_BUCKET_TRI_BASE + 4u, uint4(0u, 0u, 0u, 1u)); // 40, 44, 48, 52 (retryActive=1)
        DagWorkCounters.Store4(DAG_CNT_SW_SURVIVORS, uint4(0u, 0u, 0u, 0u)); // 56, 60, 64, 68 (swSurvivors, swTris)
        const uint limit = ActiveIndexCount > 0u ? ActiveIndexCount : InstanceCount;
        DagIndirectArgs.Store3(DAG_ARGS_RETRY_DISPATCH, MakeDispatchDims((limit + 63u) >> 6u));
        DagIndirectArgs.Store3(DAG_ARGS_DISPATCH, uint3(0u, 0u, 0u));
        DagIndirectArgs.Store3(DAG_ARGS_SW_DISPATCH, uint3(0u, 0u, 0u));
        DagIndirectArgs.Store4(DAG_ARGS_SW_COPY_DRAW, uint4(0u, 0u, 0u, 0u));
        [unroll]
        for (uint bz = 0u; bz < 3u; ++bz)
        {
            const uint addr = DAG_ARGS_DRAW_BASE + bz * 20u;
            DagIndirectArgs.Store4(addr, uint4(0u, 0u, 0u, 0u));
            DagIndirectArgs.Store(addr + 16u, 0u);
        }
        return;
    }

    if (ovf != 0u)
    {
        // Fail-safe: even root-only overflowed; zero all draws so stale indices are never read.
        DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, ovf);
        [unroll]
        for (uint b2 = 0u; b2 < 3u; ++b2)
        {
            DagWorkCounters.Store(DAG_CNT_BUCKET_TRI_BASE + b2 * 4u, 0u);
            const uint addr = DAG_ARGS_DRAW_BASE + b2 * 20u;
            DagIndirectArgs.Store4(addr, uint4(0u, 0u, 0u, 0u));
            DagIndirectArgs.Store(addr + 16u, 0u);
        }
        DagIndirectArgs.Store3(DAG_ARGS_DISPATCH, uint3(0u, 0u, 0u));
        DagIndirectArgs.Store3(DAG_ARGS_SW_DISPATCH, uint3(0u, 0u, 0u));
        DagIndirectArgs.Store4(DAG_ARGS_SW_COPY_DRAW, uint4(0u, 0u, 0u, 0u));
        return;
    }

    if (allowRetry)
    {
        DagWorkCounters.Store(DAG_CNT_RETRY_ACTIVE, 0u);
        DagIndirectArgs.Store3(DAG_ARGS_RETRY_DISPATCH, uint3(0u, 0u, 0u));
    }
    else
    {
        // Bit 3 reports that the coarse root-only fallback succeeded cleanly.
        DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, 8u);
    }

    [unroll]
    for (uint b3 = 0u; b3 < 3u; ++b3)
    {
        DagWorkCounters.Store(DAG_CNT_BUCKET_TRI_BASE + b3 * 4u, bases[b3]);
        const uint addr = DAG_ARGS_DRAW_BASE + b3 * 20u;
        // DrawIndexedInstancedIndirect: IndexCountPerInstance, InstanceCount, StartIndexLocation, BaseVertexLocation, StartInstanceLocation
        DagIndirectArgs.Store4(addr, uint4(counts[b3] * 3u, counts[b3] > 0u ? 1u : 0u, bases[b3] * 3u, 0u));
        DagIndirectArgs.Store(addr + 16u, 0u);
    }
    DagIndirectArgs.Store3(DAG_ARGS_DISPATCH, MakeDispatchDims(totalSurvivors));
    DagIndirectArgs.Store3(DAG_ARGS_SW_DISPATCH, MakeDispatchDims(swSurvivors));
    DagIndirectArgs.Store4(DAG_ARGS_SW_COPY_DRAW, uint4(256u * 6u, swSurvivors > 0u ? 1u : 0u, 0u, 0u));
}

[numthreads(1, 1, 1)]
void CSShadowDagPrefixAndArgs()
{
    WriteShadowDagArgs(true);
}

// ---------------------------------------------------------------------------
// 4b. Overflow-only coarse root fallback (0 groups dispatched on normal frames!)
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSShadowDagCoarseFallback(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint tid = LinearGid(gid) * 64u + gi;
    const uint limit = ActiveIndexCount > 0u ? ActiveIndexCount : InstanceCount;
    if (tid >= limit)
    {
        return;
    }
    const uint idx = ActiveIndexCount > 0u ? ActiveShadowIndices[tid] : tid;
    if (idx >= InstanceCount || (((InstanceHiddenMask[idx >> 5u] >> (idx & 31u)) & 1u) != 0u))
    {
        return;
    }
    const ShadowDagInstanceGpu inst = ShadowDagInstances[idx];
#if NANITE_SHADOW_WPO
    const float swayPad = ShadowSwayPad(inst);
    if (inst.assetIndex >= AssetCount ||
        (ActiveIndexCount == 0u && !SphereInCascade(inst.worldSphere.xyz, inst.worldSphere.w + swayPad)) ||
        !OrthoSphereTouchesDirtyPages(inst.worldSphere.xyz, inst.worldSphere.w + swayPad))
#else
    if (inst.assetIndex >= AssetCount ||
        (ActiveIndexCount == 0u && !SphereInCascade(inst.worldSphere.xyz, inst.worldSphere.w)) ||
        !OrthoSphereTouchesDirtyPages(inst.worldSphere.xyz, inst.worldSphere.w))
#endif
    {
        return;
    }
    const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
    [loop]
    for (uint j = 0u; j < asset.groupCount; ++j)
    {
        const ShadowDagGroupGpu grp = ShadowDagGroups[asset.groupOffset + j];
        if ((grp.depth & 0x80000000u) == 0u)
        {
            continue; // coarsest crack-free DAG roots only
        }
        const float3 grpCenterW = TransformDagPoint(inst, grp.center);
#if NANITE_SHADOW_WPO
        if (!SphereInCascade(grpCenterW, grp.radius * inst.maxScale + swayPad))
#else
        if (!SphereInCascade(grpCenterW, grp.radius * inst.maxScale))
#endif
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
            const float3 clCenterW = TransformDagPoint(inst, cl.center);
#if NANITE_SHADOW_WPO
            if (!SphereInCascade(clCenterW, cl.radius * inst.maxScale + swayPad))
#else
            if (!SphereInCascade(clCenterW, cl.radius * inst.maxScale))
#endif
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
#if NANITE_SHADOW_WPO
            if (bucket == 0u && swayPad == 0.0f && EnableConeCull != 0u && (inst.flags & SHADOW_DAG_INST_NON_UNIFORM) == 0u &&
                inst.maxScale > 1e-6f)
#else
            if (bucket == 0u && EnableConeCull != 0u && (inst.flags & SHADOW_DAG_INST_NON_UNIFORM) == 0u &&
                inst.maxScale > 1e-6f)
#endif
            {
                float3 axis;
                int cutoffS8;
                UnpackShadowCone(cl.packedCone, axis, cutoffS8);
                if (cutoffS8 < 127)
                {
                    const float3 axisW = TransformDagDir(inst, axis) / inst.maxScale;
                    const float3 viewDir = OrthoErrorWorld > 0.0f
                        ? LightRayDir
                        : normalize(TransformDagPoint(inst, cl.coneApex) - LightEyeWorld);
                    if (dot(viewDir, axisW) >= (float)cutoffS8 / 127.0f)
                    {
                        continue;
                    }
                }
            }
            uint slot = 0u;
            DagWorkCounters.InterlockedAdd(DAG_CNT_TOTAL_SURVIVORS, 1u, slot);
            if (slot < SurvivorCapacity)
            {
                uint triOff = 0u;
                DagWorkCounters.InterlockedAdd(DAG_CNT_BUCKET_CLUSTERS + bucket * 4u, 1u);
                DagWorkCounters.InterlockedAdd(DAG_CNT_BUCKET_TRIS + bucket * 4u, triCount, triOff);
                ShadowDagWorkOutput[slot] = uint4(idx, cid, bucket | (triCount << 2u), triOff);
            }
            else
            {
                DagWorkCounters.InterlockedOr(DAG_CNT_OVERFLOW, 2u);
            }
        }
    }
}

[numthreads(1, 1, 1)]
void CSShadowDagFinalizeRetry()
{
    if (DagWorkCounters.Load(DAG_CNT_RETRY_ACTIVE) == 0u)
    {
        return;
    }
    WriteShadowDagArgs(false);
}

// ---------------------------------------------------------------------------
// 5. Compact triangle index emission: 1 warp (32 threads) / surviving cluster (up to 128 tris)
// ---------------------------------------------------------------------------
[numthreads(32, 1, 1)]
void CSShadowDagEmitIndices(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint slot = LinearGid(gid);
    const uint totalSurvivors = min(DagWorkCounters.Load(DAG_CNT_TOTAL_SURVIVORS), SurvivorCapacity);
    if (slot >= totalSurvivors)
    {
        return;
    }
    const uint4 sv = ShadowDagWorkInput[slot];
    const uint bucket = sv.z & 3u;
    const uint triCount = min(sv.z >> 2u, 128u);
    const uint bucketBase = DagWorkCounters.Load(DAG_CNT_BUCKET_TRI_BASE + bucket * 4u);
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
