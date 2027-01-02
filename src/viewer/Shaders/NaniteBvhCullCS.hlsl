// SkyrimNanite - Experimental GPU BVH instance cull + stack-based BVH traversal (cs_5_0).
//
// Pure SM 5.0: no wave intrinsics, no 64-bit atomics, ZERO GroupMemoryBarrierWithGroupSync()
// inside the BVH traversal loop.
//
// Per phase (phase 1 = previous-frame Hi-Z, phase 2 = current-frame Hi-Z re-test):
//   BvhInstanceCullCS  1 thread / instance   small assets -> flat chunks upward in ClusterScratch[0..];
//                                            large assets (>= Param0) -> BVH roots downward in ClusterScratch[cap-1..].
//   BvhBuildArgsCS     1 thread              overlap check + DispatchIndirect args for GroupCullCS & BvhTraverseCS.
//   BvhTraverseCS      1 thread / root item  thread-local stack BVH walk + bounded 8-leaf spill & TG-coalesced flush.
//
// BvhStats (u7) raw UAV byte offsets (32 bytes total):
//   [0]  rootsEmitted
//   [4]  nodesVisited
//   [8]  nodesPrunedError
//   [12] nodesPrunedFrustum
//   [16] leavesVisited
//   [20] candidatesEmitted
//   [24] phase1BvhRoots
//   [28] phase2BvhRoots

#include "NaniteCommon.hlsli"

struct SnanGpuBvhNode           // 32 bytes
{
    float3 center;
    float  radius;
    float  error;
    int    groupIndex;          // >= 0 leaf group, -1 internal
    uint   childOffset;
    uint   childCount;
};

StructuredBuffer<NaniteInstance> Instances       : register(t0);
StructuredBuffer<NaniteAsset>    Assets          : register(t1);
StructuredBuffer<NaniteLevel>    Levels          : register(t2);
StructuredBuffer<uint>           SortedGroups    : register(t3);
StructuredBuffer<SnanGpuGroup>   Groups          : register(t4);
StructuredBuffer<SnanGpuCluster> Clusters        : register(t5);
StructuredBuffer<uint>           CellMask        : register(t7);
Texture2D<float>                 HiZ             : register(t8);
StructuredBuffer<uint>           Residency       : register(t9);  // GroupResidentBits[StreamGroupWords] + asset bits
StructuredBuffer<InstanceBounds> Bounds          : register(t11);
StructuredBuffer<SnanGpuBvhNode> BvhNodes        : register(t12);
StructuredBuffer<uint2>          BvhRoots        : register(t13); // .x = rootNodeIndex, .y = asuint(minRefinedError)
StructuredBuffer<uint2>          AssetBvhMeta    : register(t14); // .x = rootOffset, .y = rootCount

RWByteAddressBuffer              WorkState       : register(u0);
RWByteAddressBuffer              Stats           : register(u1);
RWByteAddressBuffer              BvhIndirectArgs : register(u2);
RWStructuredBuffer<uint2>        Candidates      : register(u3);  // [2][CandidateCapacity] (instance, cluster | ownerDrop<<24)
RWStructuredBuffer<uint4>        ClusterScratch  : register(u4);  // [0..flat-1] flat chunks, [cap-1..cap-bvh] BVH roots
RWStructuredBuffer<uint>         Phase2Instances : register(u5);  // [Phase2InstanceCapacity]
RWByteAddressBuffer              IndirectArgs    : register(u6);
RWByteAddressBuffer              BvhStats        : register(u7);

#include "NanitePlacement.hlsli"

bool PlacementAllowed(InstanceBounds b, uint index)
{
    if (b.condition != 0u && ((CellMask[b.condition >> 5] >> (b.condition & 31u)) & 1u) == 0u) return false;
    bool allowed = BeyondNativeShadows(b.worldSphere, index) > 0.0f || MasksAllowInstance(b.cellIndex, index);
    [branch] if (GeometryOptions & 256u)
        allowed = allowed && !TouchesChild(b.worldSphere, CellMask);
    return allowed;
}

// ---------------------------------------------------------------------------
// Group-shared allocation & telemetry
// ---------------------------------------------------------------------------
groupshared uint gsStat[NANITE_STAT_COUNT];
groupshared uint gsAlloc[3];
groupshared uint gsAllocBase[3];
groupshared uint gsBvh[5];

void InitGroupShared(uint gi)
{
    if (gi < NANITE_STAT_COUNT)
    {
        gsStat[gi] = 0u;
    }
    if (gi < 3u)
    {
        gsAlloc[gi] = 0u;
        gsAllocBase[gi] = 0u;
    }
    if (gi < 5u)
    {
        gsBvh[gi] = 0u;
    }
}

uint3 DispatchDims(uint groups)
{
    if (groups <= 65535u)
    {
        return uint3(groups, 1u, 1u);
    }
    return uint3(NANITE_DISPATCH_ROW_GROUPS, (groups + NANITE_DISPATCH_ROW_GROUPS - 1u) / NANITE_DISPATCH_ROW_GROUPS, 1u);
}

void AddStat(uint index, uint value)
{
    if (value != 0u)
    {
        InterlockedAdd(gsStat[index], value);
    }
}

void AddOverflow(uint flag)
{
    InterlockedOr(gsStat[STAT_OVERFLOW_FLAGS], flag);
}

void FlushStats(uint gi)
{
    if (gi < NANITE_STAT_COUNT)
    {
        const uint v = gsStat[gi];
        if (v != 0u)
        {
            if (gi == STAT_OVERFLOW_FLAGS)
            {
                Stats.InterlockedOr(gi * 4u, v);
            }
            else
            {
                Stats.InterlockedAdd(gi * 4u, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GPU paged geometry streaming helpers (parity with NaniteCullCS.hlsl)
// ---------------------------------------------------------------------------
bool IsGroupResident(uint g)
{
    return StreamingEnabled == 0u || ((Residency[g >> 5] >> (g & 31u)) & 1u) != 0u;
}

bool IsAssetFullyResident(uint a)
{
    return StreamingEnabled == 0u || ((Residency[AssetResidentWordOffset + (a >> 5)] >> (a & 31u)) & 1u) != 0u;
}

void MarkGroupFeedback(uint wordBase, uint g)
{
    const uint addr = STREAM_FEEDBACK_BASE + (wordBase + (g >> 5u)) * 4u;
    const uint bit = 1u << (g & 31u);
    if ((Stats.Load(addr) & bit) == 0u)
    {
        Stats.InterlockedOr(addr, bit);
    }
}

void RequestVisibleRefinement(uint groupIndex, NaniteInstance inst)
{
    [branch] if (StreamingEnabled != 0u && groupIndex != NANITE_INVALID_CELL)
    {
        const SnanGpuGroup child = Groups[groupIndex];
        if (SphereInFrustum(TransformPoint(inst, child.center), child.radius * inst.maxScale))
        {
            MarkGroupFeedback(0u, groupIndex);
        }
    }
}

// ---------------------------------------------------------------------------
// Hi-Z screen-space AABB occlusion test (exact parity with NaniteCullCS.hlsl)
// ---------------------------------------------------------------------------
uint HiZTestBox(float3 bmin, float3 bmax, NaniteInstance inst, float4x4 viewProj)
{
#if NANITE_WPO_CUTOFF
    const float swayPad = TreeSwayPad(inst);
#else
    const float swayPad = ((inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
        ? (1.6f * TreeWind.z) : 0.0f;
#endif
    [branch] if (swayPad > 0.0f)
    {
        const float3 rx = float3(inst.world0.x, inst.world1.x, inst.world2.x);
        const float3 ry = float3(inst.world0.y, inst.world1.y, inst.world2.y);
        const float3 rz = float3(inst.world0.z, inst.world1.z, inst.world2.z);
        const float3 pad = float3(swayPad * rsqrt(max(dot(rx, rx), 1e-8f)),
                                  swayPad * rsqrt(max(dot(ry, ry), 1e-8f)),
                                  swayPad * rsqrt(max(dot(rz, rz), 1e-8f)));
        bmin -= pad;
        bmax += pad;
    }
    const bool reverseZ = ReverseZ != 0u;
    float2 ndcMin = float2(1e30f, 1e30f);
    float2 ndcMax = float2(-1e30f, -1e30f);
    float zClosest = reverseZ ? 0.0f : 1.0f;
    float minW = 1e30f;
    float maxW = -1e30f;

    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        const float3 lp = float3((i & 1u) ? bmax.x : bmin.x, (i & 2u) ? bmax.y : bmin.y, (i & 4u) ? bmax.z : bmin.z);
        const float4 clip = mul(float4(TransformPoint(inst, lp), 1.0f), viewProj);
        minW = min(minW, clip.w);
        maxW = max(maxW, clip.w);
        const float3 ndc = clip.xyz / max(clip.w, 1e-4f);
        ndcMin = min(ndcMin, ndc.xy);
        ndcMax = max(ndcMax, ndc.xy);
        zClosest = reverseZ ? max(zClosest, ndc.z) : min(zClosest, ndc.z);
    }

    if (maxW <= 1e-4f)
    {
        return HIZ_OFFSCREEN;
    }
    if (minW <= 1e-4f)
    {
        return HIZ_VISIBLE;
    }
    if (reverseZ ? (zClosest > 1.0f) : (zClosest < 0.0f))
    {
        return HIZ_VISIBLE;
    }
    if (ndcMax.x < -1.0f || ndcMax.y < -1.0f || ndcMin.x > 1.0f || ndcMin.y > 1.0f)
    {
        return HIZ_OFFSCREEN;
    }

    const float2 size = float2(ScreenWidth, ScreenHeight);
    const float2 uvMin = float2(ndcMin.x, -ndcMax.y) * 0.5f + 0.5f;
    const float2 uvMax = float2(ndcMax.x, -ndcMin.y) * 0.5f + 0.5f;
    const float inset = minW >= 8192.0f ? 0.45f : 0.0f;
    const uint2 pMin = (uint2)clamp(floor(uvMin * size + inset), 0.0f, size - 1.0f);
    const uint2 pMax = (uint2)clamp(floor(uvMax * size - inset), 0.0f, size - 1.0f);
    return HiddenByHiZ(HiZ, pMin, pMax, zClosest) ? HIZ_OCCLUDED : HIZ_VISIBLE;
}

// ---------------------------------------------------------------------------
// LOD / transition helpers (exact parity with NaniteCullCS.hlsl)
// ---------------------------------------------------------------------------
static const float FoliageBand = 0.04f;
static const float TreeSupportCapPx = 1.0f;

bool BlendFoliage(NaniteInstance inst)
{
#if NANITE_INDEXED
    return (inst.flags & INSTANCE_FLAG_FOLIAGE_TRANSITION) != 0u && (DebugMode == DEBUG_LIT || DebugMode == DEBUG_RASTER || DebugMode == DEBUG_TRIANGLES || DebugMode == DEBUG_CLUSTER_ID);
#else
    return false;
#endif
}

uint ActiveSupportSplit(NaniteInstance inst)
{
#if NANITE_INDEXED
    return ReverseZ != 0u && (DebugMode == DEBUG_LIT || DebugMode == DEBUG_RASTER || DebugMode == DEBUG_TRIANGLES || DebugMode == DEBUG_CLUSTER_ID) ? inst.treeSupportSplit : 0u;
#else
    return 0u;
#endif
}

float PlacementLimit(NaniteInstance inst)
{
    if (ErrorThresholdPx <= 1.0f) return ErrorThresholdPx;
    const float3 pivot = float3(inst.world0.w, inst.world1.w, inst.world2.w);
    if ((GeometryOptions & 1u) != 0u)
    {
        const float2 delta = abs(pivot.xy - CameraPos.xy);
        return lerp(1.0f, ErrorThresholdPx, smoothstep(45056.0f, 51200.0f, max(delta.x, delta.y)));
    }
    return lerp(ErrorThresholdPx, 1.0f, NearDetailWeight(pivot));
}

uint GroupWeight(float projectedPx, NaniteInstance inst, uint groupIndex)
{
    const float threshold = PlacementLimit(inst);
    uint weight = 0u;
    if (!BlendFoliage(inst))
    {
        const uint split = ActiveSupportSplit(inst);
        const bool support = (groupIndex < (split >> 1u)) != ((split & 1u) != 0u);
        const float limit = support ? min(threshold, TreeSupportCapPx) : threshold;
        weight = projectedPx > limit ? 127u : 0u;
    }
    else
    {
        const float blendFactor = saturate((projectedPx / threshold - (1.0f - FoliageBand)) / FoliageBand);
        weight = uint(round(blendFactor * 127.0f));
    }
    return weight;
}

float InstanceSwayPad(NaniteInstance inst)
{
#if NANITE_WPO_CUTOFF
    return TreeSwayPad(inst);
#else
    return ((inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
        ? (1.6f * TreeWind.z) : 0.0f;
#endif
}

uint SelectLevels(NaniteInstance inst, NaniteAsset asset, float4 worldSphere, out uint chunkCount)
{
    const float dist = length(worldSphere.xyz - CameraPos);
    const float dMin = max(dist - worldSphere.w, ZNear);
    const float dMax = max(dist + worldSphere.w, ZNear);
    const float k = inst.maxScale * ProjY * 0.5f * ScreenHeight;

    uint mask = 0u;
    chunkCount = 0u;
    const bool assetResident = IsAssetFullyResident(inst.assetIndex);
    const float ownerMin = BlendFoliage(inst) ? (1.0f - FoliageBand) : 1.0f;
    const float threshold = PlacementLimit(inst);
    const float ownerLimit = ActiveSupportSplit(inst) != 0u
        ? min(threshold, TreeSupportCapPx) : threshold * ownerMin;
    const uint levelCount = min(asset.levelCount, 32u);
    [loop]
    for (uint l = 0u; l < levelCount; ++l)
    {
        const NaniteLevel lv = Levels[asset.levelOffset + l];
        const bool parentOver = (lv.maxGroupError * k) / dMin > ownerLimit * 0.99f;
        const bool refinedUnder = (lv.minRefinedError * k) / dMax <= threshold * 1.01f;
        if (parentOver && (refinedUnder || !assetResident) && lv.groupCount > 0u)
        {
            mask |= 1u << l;
            chunkCount += (lv.groupCount + 63u) / 64u;
        }
    }
    return mask;
}

// Conservative test for a BVH root subtree.
// Returns: 0 = surviving (in-frustum), 1 = pruned by frustum (streaming off),
//          2 = pruned by error, 3 = out-of-frustum but passes error while streaming is on
//          (must walk to record streaming "used" feedback parity with NaniteCullCS.hlsl).
uint TestBvhRoot(
    uint2 root,
    NaniteInstance inst,
    float swayPad,
    float ownerLimit,
    float threshold,
    bool assetResident)
{
    const SnanGpuBvhNode rootNode = BvhNodes[root.x];
    const float3 worldC = TransformPoint(inst, rootNode.center);
    const float worldR = rootNode.radius * inst.maxScale;
    const bool inFrustum = SphereInFrustum(worldC, worldR + swayPad);
    if (!inFrustum && StreamingEnabled == 0u)
    {
        return 1u;
    }

    const bool parentOver = ProjectedErrorPx(rootNode.center, rootNode.radius, rootNode.error, inst) > ownerLimit * 0.99f;
    const float minRefinedErr = asfloat(root.y);
    const float dist = length(worldC - CameraPos);
    const float dMax = max(dist + worldR, ZNear);
    const float k = inst.maxScale * ProjY * 0.5f * ScreenHeight;
    const bool refinedUnder = !assetResident || ((minRefinedErr * k) / dMax <= threshold * 1.01f);
    if (!(parentOver && refinedUnder))
    {
        return 2u;
    }
    return inFrustum ? 0u : 3u;
}

// ---------------------------------------------------------------------------
// 1. BVH instance cull: parity with InstanceCullCS, emits (instanceIndex, rootNodeIndex)
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void BvhInstanceCullCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    InitGroupShared(gi);
    GroupMemoryBarrierWithGroupSync();

    const bool phase2 = (Phase == 2u);
    const uint slot = LinearGroupIndex(gid) * 64u + gi;

    bool active = false;
    uint instanceIndex = 0u;
    [branch] if (phase2)
    {
        const uint n = min(WorkState.Load(WS_P2_INSTANCES), Phase2InstanceCapacity);
        active = slot < n;
        if (active)
        {
            instanceIndex = Phase2Instances[slot];
        }
    }
    else
    {
        active = slot < InstanceCount;
        instanceIndex = slot;
    }

    bool defer = false;
    bool assetResident = false;
    uint levelMask = 0u;
    uint flatChunkCount = 0u;
    uint levelOffset = 0u;
    uint rootKeepCount = 0u;
    uint rootOffset = 0u;
    uint rootCount = 0u;
    uint keepMask = 0u;
    uint frustMask = 0u;
    uint localPrunedErr = 0u;
    uint localPrunedFrust = 0u;

    [branch] if (active && !phase2)
    {
        const InstanceBounds b = Bounds[instanceIndex];
        if (!PlacementAllowed(b, instanceIndex))
        {
            active = false;
            AddStat(STAT_CELL_CULLED_INSTANCES, 1u);
        }
        else if (!SphereInFrustum(b.worldSphere.xyz, b.worldSphere.w + 1.6f * TreeWind.z))
        {
            active = false;
            AddStat(STAT_FRUSTUM_CULLED_INSTANCES, 1u);
        }
    }

    [branch] if (active)
    {
        const NaniteInstance inst = Instances[instanceIndex];
        const NaniteAsset asset = Assets[inst.assetIndex];
        levelOffset = asset.levelOffset;
        uint result = HIZ_VISIBLE;
        [branch] if (phase2 || (EnableHiZ != 0u && PrevHiZValid != 0u))
            result = HiZTestBox(asset.aabbMin, asset.aabbMax, inst, phase2 ? ViewProj : PrevViewProj);
        defer = !phase2 && result != HIZ_VISIBLE;
        if (phase2 && result == HIZ_OCCLUDED)
        {
            AddStat(STAT_HIZ_CULLED_INSTANCES, 1u);
        }
        else if (!defer)
        {
            if (phase2)
                AddStat(STAT_PHASE2_RESCUED_INSTANCES, 1u);
            AddStat(STAT_VISIBLE_INSTANCES, 1u);

            const uint2 meta = AssetBvhMeta[inst.assetIndex];
            const bool useBvh = (meta.y > 0u) && (asset.clusterCount >= Param0);
            if (!useBvh)
            {
                levelMask = SelectLevels(inst, asset, Bounds[instanceIndex].worldSphere, flatChunkCount);
            }
            else
            {
                rootOffset = meta.x;
                rootCount = meta.y;
                assetResident = IsAssetFullyResident(inst.assetIndex);

                const float ownerMin = BlendFoliage(inst) ? (1.0f - FoliageBand) : 1.0f;
                const float threshold = PlacementLimit(inst);
                const float ownerLimit = ActiveSupportSplit(inst) != 0u
                    ? min(threshold, TreeSupportCapPx) : threshold * ownerMin;
                const float swayPad = InstanceSwayPad(inst);

                [loop]
                for (uint r = 0u; r < rootCount; ++r)
                {
                    const uint test = TestBvhRoot(BvhRoots[rootOffset + r], inst, swayPad, ownerLimit, threshold, assetResident);
                    if (test == 0u)
                    {
                        ++rootKeepCount;
                        if (r < 32u) keepMask |= (1u << r);
                    }
                    else if (test == 3u)
                    {
                        ++localPrunedFrust;
                        ++rootKeepCount;
                        if (r < 32u)
                        {
                            keepMask |= (1u << r);
                            frustMask |= (1u << r);
                        }
                    }
                    else if (test == 1u)
                    {
                        ++localPrunedFrust;
                    }
                    else
                    {
                        ++localPrunedErr;
                    }
                }
            }
        }
    }

    uint localFlatChunk = 0u;
    uint localDefer = 0u;
    uint localBvhRoot = 0u;
    if (flatChunkCount != 0u)
    {
        InterlockedAdd(gsAlloc[0], flatChunkCount, localFlatChunk);
    }
    if (defer)
    {
        InterlockedAdd(gsAlloc[1], 1u, localDefer);
    }
    if (rootKeepCount != 0u)
    {
        InterlockedAdd(gsAlloc[2], rootKeepCount, localBvhRoot);
        InterlockedAdd(gsBvh[0], rootKeepCount);
    }
    if (localPrunedErr != 0u)
    {
        InterlockedAdd(gsBvh[1], localPrunedErr);
    }
    if (localPrunedFrust != 0u)
    {
        InterlockedAdd(gsBvh[2], localPrunedFrust);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u)
    {
        uint base = 0u;
        if (gsAlloc[0] != 0u)
        {
            WorkState.InterlockedAdd(phase2 ? WS_P2_CHUNKS : WS_P1_CHUNKS, gsAlloc[0], base);
        }
        gsAllocBase[0] = base;
        base = 0u;
        if (gsAlloc[1] != 0u)
        {
            WorkState.InterlockedAdd(WS_P2_INSTANCES, gsAlloc[1], base);
        }
        gsAllocBase[1] = base;
        base = 0u;
        if (gsAlloc[2] != 0u)
        {
            BvhStats.InterlockedAdd(phase2 ? 28u : 24u, gsAlloc[2], base);
        }
        gsAllocBase[2] = base;
    }
    GroupMemoryBarrierWithGroupSync();

    if (defer)
    {
        const uint d = gsAllocBase[1] + localDefer;
        if (d < Phase2InstanceCapacity)
        {
            Phase2Instances[d] = instanceIndex;
        }
        else
        {
            AddOverflow(OVERFLOW_P2_INSTANCES);
        }
    }

    if (flatChunkCount != 0u)
    {
        uint dst = gsAllocBase[0] + localFlatChunk;
        uint mask = levelMask;
        [loop]
        while (mask != 0u)
        {
            const uint l = firstbitlow(mask);
            mask &= mask - 1u;
            const NaniteLevel lv = Levels[levelOffset + l];
            [loop]
            for (uint c = 0u; c < lv.groupCount; c += 64u)
            {
                if (dst < ChunkCapacity)
                {
                    ClusterScratch[dst] = uint4(instanceIndex, lv.groupListOffset + c, min(64u, lv.groupCount - c), 0u);
                }
                else
                {
                    AddOverflow(OVERFLOW_CHUNKS);
                }
                ++dst;
            }
        }
    }

    if (rootKeepCount != 0u)
    {
        uint bvhPos = gsAllocBase[2] + localBvhRoot;
        uint km = keepMask;
        [loop]
        while (km != 0u)
        {
            const uint r = firstbitlow(km);
            km &= km - 1u;
            const uint2 root = BvhRoots[rootOffset + r];
            if (bvhPos < ChunkCapacity)
            {
                ClusterScratch[ChunkCapacity - 1u - bvhPos] = uint4(instanceIndex, root.x, (frustMask >> r) & 1u, 0u);
            }
            else
            {
                AddOverflow(OVERFLOW_CHUNKS);
            }
            ++bvhPos;
        }

        [branch] if (rootCount > 32u)
        {
            const NaniteInstance inst = Instances[instanceIndex];
            const float ownerMin = BlendFoliage(inst) ? (1.0f - FoliageBand) : 1.0f;
            const float threshold = PlacementLimit(inst);
            const float ownerLimit = ActiveSupportSplit(inst) != 0u
                ? min(threshold, TreeSupportCapPx) : threshold * ownerMin;
            const float swayPad = InstanceSwayPad(inst);

            [loop]
            for (uint r = 32u; r < rootCount; ++r)
            {
                const uint2 root = BvhRoots[rootOffset + r];
                const uint test = TestBvhRoot(root, inst, swayPad, ownerLimit, threshold, assetResident);
                if (test == 0u || test == 3u)
                {
                    if (bvhPos < ChunkCapacity)
                    {
                        ClusterScratch[ChunkCapacity - 1u - bvhPos] = uint4(instanceIndex, root.x, test == 3u ? 1u : 0u, 0u);
                    }
                    else
                    {
                        AddOverflow(OVERFLOW_CHUNKS);
                    }
                    ++bvhPos;
                }
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();
    FlushStats(gi);
    if (gi == 0u)
    {
        if (gsBvh[0] != 0u) BvhStats.InterlockedAdd(0u, gsBvh[0]);
        if (gsBvh[1] != 0u) BvhStats.InterlockedAdd(8u, gsBvh[1]);
        if (gsBvh[2] != 0u) BvhStats.InterlockedAdd(12u, gsBvh[2]);
    }
}

// ---------------------------------------------------------------------------
// 2. Hybrid indirect-args builder + fail-closed bidirectional overlap guard.
// ---------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void BvhBuildArgsCS()
{
    const uint phaseIdx = Phase - 1u;
    const uint flatOff = phaseIdx == 0u ? WS_P1_CHUNKS : WS_P2_CHUNKS;
    const uint bvhOff = phaseIdx == 0u ? 24u : 28u;
    const uint flatRaw = WorkState.Load(flatOff);
    const uint bvhRaw = BvhStats.Load(bvhOff);

    // Fail-closed: if upward flat chunks and downward BVH roots overlapped in ClusterScratch,
    // zero both counters and both dispatches so neither shader decodes the opposite item type.
    if (flatRaw > ChunkCapacity || bvhRaw > ChunkCapacity || flatRaw > ChunkCapacity - bvhRaw)
    {
        Stats.InterlockedOr(STAT_OVERFLOW_FLAGS * 4u, OVERFLOW_CHUNKS);
        WorkState.Store(flatOff, 0u);
        BvhStats.Store(bvhOff, 0u);
        IndirectArgs.Store3(phaseIdx == 0u ? ARGS_P1_GROUPCULL : ARGS_P2_GROUPCULL, uint3(0u, 0u, 0u));
        BvhIndirectArgs.Store3(0u, uint3(0u, 0u, 0u));
        return;
    }

    IndirectArgs.Store3(phaseIdx == 0u ? ARGS_P1_GROUPCULL : ARGS_P2_GROUPCULL, DispatchDims(flatRaw));
    const uint bvhGroups = (bvhRaw + 63u) / 64u;
    BvhIndirectArgs.Store3(0u, DispatchDims(bvhGroups));
}

// ---------------------------------------------------------------------------
// 3. BVH traversal: one thread per (instanceIndex, rootNodeIndex) work item.
//    ZERO GroupMemoryBarrierWithGroupSync() inside the traversal loop.
//    Buffers up to 8 visible leaves per thread with explicit spill flush on full,
//    then coalesces all remaining leaves into ONE global atomic per threadgroup.
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void BvhTraverseCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    InitGroupShared(gi);
    GroupMemoryBarrierWithGroupSync();

    const uint phaseIdx = Phase - 1u;
    const uint itemIdx = LinearGroupIndex(gid) * 64u + gi;
    const uint itemCount = min(BvhStats.Load(phaseIdx == 0u ? 24u : 28u), ChunkCapacity);

    uint localNodes = 0u;
    uint localPrunedErr = 0u;
    uint localPrunedFrust = 0u;
    uint localLeaves = 0u;
    uint localCands = 0u;

    uint2 localLeaf[8]; // .x = clusterOffset, .y = (clusterCount & 0xFFFFu) | (ownerDrop << 16u)
    uint leafCount = 0u;
    uint localLeafClusters = 0u;
    uint leafInstanceIndex = 0u;

    if (itemIdx < itemCount)
    {
        const uint4 item = ClusterScratch[ChunkCapacity - 1u - itemIdx];
        const uint instanceIndex = item.x;
        const uint rootNodeIdx = item.y;
        leafInstanceIndex = instanceIndex;

        const NaniteInstance inst = Instances[instanceIndex];
        const float ownerMin = BlendFoliage(inst) ? (1.0f - FoliageBand) : 1.0f;
        const float threshold = PlacementLimit(inst);
        const float ownerLimit = ActiveSupportSplit(inst) != 0u
            ? min(threshold, TreeSupportCapPx) : threshold * ownerMin;
        const float swayPad = InstanceSwayPad(inst);

        uint stack[64];
        uint sp = 0u;
        stack[sp++] = rootNodeIdx | (item.z != 0u ? 0x80000000u : 0u);

        [loop]
        while (sp > 0u)
        {
            const uint entry = stack[--sp];
            const uint nodeIdx = entry & 0x7FFFFFFFu;
            bool nodeFrustCulled = (entry & 0x80000000u) != 0u;
            ++localNodes;
            const SnanGpuBvhNode node = BvhNodes[nodeIdx];

            if (node.groupIndex >= 0)
            {
                ++localLeaves;
                const uint gIdx = (uint)node.groupIndex;
                const SnanGpuGroup grp = Groups[gIdx];
                const uint weight = GroupWeight(ProjectedErrorPx(grp.center, grp.radius, grp.error, inst), inst, gIdx);
                if (weight != 0u && IsGroupResident(gIdx))
                {
                    const uint n = grp.clusterCount;
                    const uint ownerDrop = 127u - weight;
                    if (n != 0u)
                    {
                        if (!nodeFrustCulled)
                        {
                            if (leafCount == 8u)
                            {
                                // Explicit spill flush: never drop geometry on deep multi-leaf subtrees.
                                uint base = 0u;
                                WorkState.InterlockedAdd(phaseIdx == 0u ? WS_P1_CANDIDATES : WS_P2_CANDIDATES, localLeafClusters, base);
                                const uint regionBase = phaseIdx * CandidateCapacity;
                                uint cur = base;
                                bool overflowed = false;
                                [loop]
                                for (uint lf = 0u; lf < 8u && !overflowed; ++lf)
                                {
                                    const uint cOff = localLeaf[lf].x;
                                    const uint cCnt = localLeaf[lf].y & 0xFFFFu;
                                    const uint cDrop = localLeaf[lf].y >> 16u;
                                    [loop]
                                    for (uint j = 0u; j < cCnt; ++j)
                                    {
                                        if (cur < CandidateCapacity)
                                        {
                                            Candidates[regionBase + cur] = uint2(instanceIndex, (cOff + j) | (cDrop << 24u));
                                        }
                                        else
                                        {
                                            AddOverflow(OVERFLOW_CANDIDATES);
                                            overflowed = true;
                                            break;
                                        }
                                        ++cur;
                                    }
                                }
                                localCands += localLeafClusters;
                                leafCount = 0u;
                                localLeafClusters = 0u;
                            }
                            localLeaf[leafCount++] = uint2(grp.clusterOffset, (n & 0xFFFFu) | (ownerDrop << 16u));
                            localLeafClusters += n;
                        }
                        else
                        {
                            // H1: out-of-frustum subtree under streaming still records cut "used" feedback
                            // and STAT_DAG_SELECTED_CLUSTERS parity without emitting candidates.
                            [loop]
                            for (uint j = 0u; j < n; ++j)
                            {
                                const SnanGpuCluster cl = Clusters[grp.clusterOffset + j];
                                bool refinedResident = false;
                                uint requestGroup = NANITE_INVALID_CELL;
                                if (cl.refinedGroup >= 0)
                                {
                                    const uint rg = (uint)cl.refinedGroup;
                                    const SnanGpuGroup refined = Groups[rg];
                                    const uint rWeight = GroupWeight(ProjectedErrorPx(refined.center, refined.radius, refined.error, inst), inst, rg);
                                    if (rWeight != 0u)
                                    {
                                        if (IsGroupResident(rg))
                                        {
                                            refinedResident = (rWeight + ownerDrop >= 127u);
                                        }
                                        else
                                        {
                                            requestGroup = rg;
                                        }
                                    }
                                }
                                if (!refinedResident)
                                {
                                    MarkGroupFeedback(StreamGroupWords, gIdx);
                                    RequestVisibleRefinement(requestGroup, inst);
                                    AddStat(STAT_DAG_SELECTED_CLUSTERS, 1u);
                                    AddStat(STAT_FRUSTUM_CULLED_CLUSTERS, 1u);
                                }
                            }
                        }
                    }
                }
            }
            else if (node.childCount > 0u)
            {
                if (nodeIdx != rootNodeIdx)
                {
                    if (ProjectedErrorPx(node.center, node.radius, node.error, inst) <= ownerLimit * 0.99f)
                    {
                        ++localPrunedErr;
                        continue;
                    }
                    if (!nodeFrustCulled)
                    {
                        const float3 wc = TransformPoint(inst, node.center);
                        const float wr = node.radius * inst.maxScale;
                        if (!SphereInFrustum(wc, wr + swayPad))
                        {
                            ++localPrunedFrust;
                            if (StreamingEnabled == 0u)
                            {
                                continue;
                            }
                            nodeFrustCulled = true;
                        }
                    }
                }

                if (node.childCount > 64u - sp)
                {
                    AddOverflow(OVERFLOW_CHUNKS);
                    break;
                }
                const uint frustBit = nodeFrustCulled ? 0x80000000u : 0u;
                [loop]
                for (uint c = 0u; c < node.childCount; ++c)
                {
                    stack[sp++] = (node.childOffset + c) | frustBit;
                }
            }
        }
    }

    // Post-loop threadgroup-coalesced candidate flush (uniform sync, 1 global atomic / 64 threads).
    uint localBaseOffset = 0u;
    if (localLeafClusters != 0u)
    {
        InterlockedAdd(gsAlloc[0], localLeafClusters, localBaseOffset);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u)
    {
        uint base = 0u;
        if (gsAlloc[0] != 0u)
        {
            WorkState.InterlockedAdd(phaseIdx == 0u ? WS_P1_CANDIDATES : WS_P2_CANDIDATES, gsAlloc[0], base);
        }
        gsAllocBase[0] = base;
    }
    GroupMemoryBarrierWithGroupSync();

    if (leafCount != 0u)
    {
        const uint regionBase = phaseIdx * CandidateCapacity;
        uint cur = gsAllocBase[0] + localBaseOffset;
        bool overflowed = false;
        [loop]
        for (uint lf = 0u; lf < leafCount && !overflowed; ++lf)
        {
            const uint cOff = localLeaf[lf].x;
            const uint cCnt = localLeaf[lf].y & 0xFFFFu;
            const uint cDrop = localLeaf[lf].y >> 16u;
            [loop]
            for (uint j = 0u; j < cCnt; ++j)
            {
                if (cur < CandidateCapacity)
                {
                    Candidates[regionBase + cur] = uint2(leafInstanceIndex, (cOff + j) | (cDrop << 24u));
                }
                else
                {
                    AddOverflow(OVERFLOW_CANDIDATES);
                    overflowed = true;
                    break;
                }
                ++cur;
            }
        }
        localCands += localLeafClusters;
    }

    AddStat(STAT_CANDIDATE_CLUSTERS, localCands);
    if (localNodes != 0u)       InterlockedAdd(gsBvh[0], localNodes);
    if (localPrunedErr != 0u)   InterlockedAdd(gsBvh[1], localPrunedErr);
    if (localPrunedFrust != 0u) InterlockedAdd(gsBvh[2], localPrunedFrust);
    if (localLeaves != 0u)      InterlockedAdd(gsBvh[3], localLeaves);
    if (localCands != 0u)       InterlockedAdd(gsBvh[4], localCands);

    GroupMemoryBarrierWithGroupSync();
    FlushStats(gi);
    if (gi < 5u)
    {
        const uint v = gsBvh[gi];
        if (v != 0u)
        {
            BvhStats.InterlockedAdd((gi + 1u) * 4u, v);
        }
    }
}
