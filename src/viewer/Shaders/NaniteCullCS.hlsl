// SkyrimNanite - Path 1 GPU-driven culling, DAG cut & per-material-bucket triangle compaction (cs_5_0).
//
// Pure SM 5.0: no wave intrinsics, no 64-bit atomics. Every append uses a two-level allocator
// (groupshared InterlockedAdd per thread, ONE global InterlockedAdd per thread group).
//
// Per phase (phase 1 = previous-frame Hi-Z, phase 2 = current-frame Hi-Z re-test):
//   InstanceCullCS   1 thread / instance        cell mask + frustum + Hi-Z, DAG level window -> group chunks
//   BuildArgsCS      1 thread                   counter -> DispatchIndirect args (2D for > 32768 groups)
//   GroupCullCS      1 group / chunk of 64 grps ProjectedError(group) > threshold -> candidate clusters
//   ClusterCullCS    1 thread / candidate       exact DAG cut, frustum, normal cone, Hi-Z -> survivors
//   BucketPrefixCS   1 group of 64 (1/bucket)   bucket prefix sum -> DrawInstancedIndirect args + emit args
//   EmitTrianglesCS  1 group / survivor         writes indices or uint2(instance, cluster << 8 | tri)
//
// One draw per material bucket and index window each phase. Indexed draws reuse cluster-local vertices.

#include "NaniteCommon.hlsli"

StructuredBuffer<InstanceBounds> Bounds       : register(t11);
StructuredBuffer<NaniteInstance> Instances    : register(t0);
StructuredBuffer<NaniteAsset>    Assets       : register(t1);
StructuredBuffer<NaniteLevel>    Levels       : register(t2);
StructuredBuffer<uint>           SortedGroups : register(t3);
StructuredBuffer<SnanGpuGroup>   Groups       : register(t4);
StructuredBuffer<SnanGpuCluster> Clusters     : register(t5);
StructuredBuffer<NaniteMaterial> Materials    : register(t6);
StructuredBuffer<uint>           CellMask     : register(t7);
Texture2D<float>                 HiZ          : register(t8);
StructuredBuffer<uint>           Residency    : register(t9);  // GroupResidentBits[StreamGroupWords] + asset bits

#ifdef NANITE_HYBRID
RWStructuredBuffer<uint2>  SwSurvivors     : register(u2);
#endif
RWByteAddressBuffer        WorkState       : register(u0);
RWByteAddressBuffer        Stats           : register(u1);  // counters + streaming feedback (STREAM_FEEDBACK_BASE)
RWStructuredBuffer<uint2>  Candidates      : register(u3);  // [2][CandidateCapacity] (instance, cluster | deferredBit)
RWStructuredBuffer<uint4>  ClusterScratch  : register(u4);  // Chunks then survivors, recycled after each draw phase
RWStructuredBuffer<uint>   Phase2Instances : register(u5);  // [Phase2InstanceCapacity]
RWByteAddressBuffer        IndirectArgs    : register(u6);
#if NANITE_INDEXED
StructuredBuffer<uint>     PackedTriangles : register(t10);
RWByteAddressBuffer        VisibleIndices  : register(u7);  // 3 R32 indices per visible triangle
#else
RWStructuredBuffer<uint2>  VisibleTris     : register(u7);  // [VisibleTriCapacity]
#endif


#define OUT_NONE  0
#define OUT_DRAW  1
#define OUT_DEFER 2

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
#ifdef SW_MASKED
groupshared uint gsAlloc[4];
groupshared uint gsAllocBase[4];
#else
groupshared uint gsAlloc[3];
groupshared uint gsAllocBase[3];
#endif
groupshared uint gsBucketTris[NANITE_MAX_BUCKETS];
groupshared uint gsBucketBase[NANITE_MAX_BUCKETS];
#ifdef NANITE_INDEX_COVERAGE
groupshared uint gsTailBase[NANITE_MAX_BUCKETS];
#endif

void InitGroupShared(uint gi)
{
    if (gi < NANITE_STAT_COUNT)
    {
        gsStat[gi] = 0;
    }
#ifdef SW_MASKED
    if (gi < 4)
    {
        gsAlloc[gi] = 0;
        gsAllocBase[gi] = 0;
    }
#else
    if (gi < 3)
    {
        gsAlloc[gi] = 0;
        gsAllocBase[gi] = 0;
    }
#endif
    if (gi < NANITE_MAX_BUCKETS)
    {
        gsBucketTris[gi] = 0;
        gsBucketBase[gi] = 0;
    }
}

void AddStat(uint index, uint value)
{
    if (value != 0)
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
        if (v != 0)
        {
            if (gi == STAT_OVERFLOW_FLAGS)
            {
                Stats.InterlockedOr(gi * 4, v);
            }
            else
            {
                Stats.InterlockedAdd(gi * 4, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GPU paged geometry streaming.
// Residency is down-closed: a group is only resident while every coarser group holding clusters simplified from it
// is resident, and every root group is pinned. The cut below therefore equals the static DAG cut evaluated with
// err'(G) = residentG ? err(G) : 0, which is still monotonic along every refinement edge -> crack-free by induction.
// ---------------------------------------------------------------------------
bool IsGroupResident(uint g)
{
    return StreamingEnabled == 0 || ((Residency[g >> 5] >> (g & 31)) & 1) != 0;
}

bool IsAssetFullyResident(uint a)
{
    return StreamingEnabled == 0 || ((Residency[AssetResidentWordOffset + (a >> 5)] >> (a & 31)) & 1) != 0;
}

void MarkGroupFeedback(uint wordBase, uint g)
{
    const uint addr = STREAM_FEEDBACK_BASE + (wordBase + (g >> 5)) * 4;
    const uint bit = 1u << (g & 31);
    if ((Stats.Load(addr) & bit) == 0)
    {
        Stats.InterlockedOr(addr, bit);
    }
}

uint3 DispatchDims(uint groups)
{
    // A single row needs no stride. Only the 2D case must agree with
    // LinearGroupIndex, so avoid padding dispatches of 32769..65535 groups.
    if (groups <= 65535u)
    {
        return uint3(groups, 1, 1);
    }
    return uint3(NANITE_DISPATCH_ROW_GROUPS, (groups + NANITE_DISPATCH_ROW_GROUPS - 1) / NANITE_DISPATCH_ROW_GROUPS, 1);
}

uint3 EmitDispatchDims(uint groups)
{
#if NANITE_INDEXED
    if (groups > 65535u)
    {
        return uint3(NANITE_INDEX_ROW_GROUPS, (groups + NANITE_INDEX_ROW_GROUPS - 1u) / NANITE_INDEX_ROW_GROUPS, 1u);
    }
    return uint3(groups, 1u, 1u);
#else
    return DispatchDims(groups);
#endif
}

// ---------------------------------------------------------------------------
// Hi-Z screen-space AABB occlusion test.
// Projects the 8 corners of a mesh-space AABB, picks a mip based on extent and alignment so the rect spans
// at most 4x4 texels, and compares the CLOSEST box depth with the FARTHEST Hi-Z depth in the footprint.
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
    const bool reverseZ = ReverseZ != 0;
    float2 ndcMin = float2(1e30f, 1e30f);
    float2 ndcMax = float2(-1e30f, -1e30f);
    float zClosest = reverseZ ? 0.0f : 1.0f;
    float minW = 1e30f;
    float maxW = -1e30f;

    [unroll]
    for (uint i = 0; i < 8; ++i)
    {
        const float3 lp = float3((i & 1) ? bmax.x : bmin.x, (i & 2) ? bmax.y : bmin.y, (i & 4) ? bmax.z : bmin.z);
        const float4 clip = mul(float4(TransformPoint(inst, lp), 1.0f), viewProj);
        minW = min(minW, clip.w);
        maxW = max(maxW, clip.w);
        // Only boxes entirely in front of the eye ever consume the bounds.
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
        return HIZ_VISIBLE;             // straddles the camera plane: cannot be tested conservatively
    }
    if (reverseZ ? (zClosest > 1.0f) : (zClosest < 0.0f))
    {
        return HIZ_VISIBLE;             // crosses the near plane
    }
    if (ndcMax.x < -1.0f || ndcMax.y < -1.0f || ndcMin.x > 1.0f || ndcMin.y > 1.0f)
    {
        return HIZ_OFFSCREEN;
    }

    const float2 size = float2(ScreenWidth, ScreenHeight);
    const float2 uvMin = float2(ndcMin.x, -ndcMax.y) * 0.5f + 0.5f;
    const float2 uvMax = float2(ndcMax.x, -ndcMin.y) * 0.5f + 0.5f;
    // This pass is enabled only on the renderer's single-sample depth buffer.
    // Include a 0.05 pixel margin for raster snapping. At the near plane keep
    // full pixel edges to tolerate amplified world-to-clip rounding.
    const float inset = minW >= 8192.0f ? 0.45f : 0.0f;
    const uint2 pMin = (uint2)clamp(floor(uvMin * size + inset), 0.0f, size - 1.0f);
    const uint2 pMax = (uint2)clamp(floor(uvMax * size - inset), 0.0f, size - 1.0f);
    return HiddenByHiZ(HiZ, pMin, pMax, zClosest) ? HIZ_OCCLUDED : HIZ_VISIBLE;
}

// ---------------------------------------------------------------------------
// Instance-level DAG level window. A DAG level can only contribute clusters if some group in it is still
// over the error threshold AND some refined group referenced from it is already under the threshold.
// Both tests are bounded with the instance LOD sphere (which contains every group sphere), so the window is
// conservative; the exact per-cluster test runs in ClusterCullCS.
// ---------------------------------------------------------------------------
// Each pixel chooses one threshold in [0.96T, T]. Quantize a group's
// projected error once on either side of a DAG edge. The owning group
// must exceed the pixel threshold and the refined group must not.
static const float FoliageBand = 0.04f;

bool BlendFoliage(NaniteInstance inst)
{
#if NANITE_INDEXED
    return (inst.flags & INSTANCE_FLAG_FOLIAGE_TRANSITION) != 0 && (DebugMode == DEBUG_LIT || DebugMode == DEBUG_RASTER || DebugMode == DEBUG_TRIANGLES || DebugMode == DEBUG_CLUSTER_ID);
#else
    return false;
#endif
}

// Only eligible real-world TREE placements carry this tag. Reflections
// (standard Z) and debug views retain their original error thresholds.
uint ActiveSupportSplit(NaniteInstance inst)
{
#if NANITE_INDEXED
    return ReverseZ != 0u && (DebugMode == DEBUG_LIT || DebugMode == DEBUG_RASTER || DebugMode == DEBUG_TRIANGLES || DebugMode == DEBUG_CLUSTER_ID) ? inst.treeSupportSplit : 0u;
#else
    return 0u;
#endif
}

static const float TreeSupportCapPx = 1.0f;

// Use the same placement pivot on every edge of the DAG. A different
// owner/refinement threshold at either end of an edge can open cracks.
float PlacementLimit(NaniteInstance inst)
{
    if (ErrorThresholdPx <= 1.0f) return ErrorThresholdPx;
    float3 pivot = float3(inst.world0.w, inst.world1.w, inst.world2.w);
    if ((GeometryOptions & 1u) != 0u)
    {
        // A continuous 25-cell square around the eye. Keep the outer 1.5 cells
        // for the return to the configured limit, including at the corners.
        float2 delta = abs(pivot.xy - CameraPos.xy);
        return lerp(1.0f, ErrorThresholdPx, smoothstep(45056.0f, 51200.0f, max(delta.x, delta.y)));
    }
    return lerp(ErrorThresholdPx, 1.0f, NearDetailWeight(pivot));
}

uint GroupWeight(float projectedPx, NaniteInstance inst, uint groupIndex)
{
    const float threshold = PlacementLimit(inst);
    if (!BlendFoliage(inst))
    {
        // The same global group index is passed for ownership and refinement.
        // Split zero cannot match an unsigned index on the lower side.
        const uint split = ActiveSupportSplit(inst);
        const bool support = (groupIndex < (split >> 1u)) != ((split & 1u) != 0u);
        const float limit = support ? min(threshold, TreeSupportCapPx) : threshold;
        return projectedPx > limit ? 127u : 0u;
    }
    const float mix = saturate((projectedPx / threshold - (1.0f - FoliageBand)) / FoliageBand);
    return uint(round(mix * 127.0f));
}

// This pass only writes hints. It cannot emit candidates, raise draw counts,
// mark anything used, or change the visible cut. Rotate the future view back
// to today's frustum and leave a small guard band for an unanticipated pan.
[numthreads(64, 1, 1)]
void PredictGroupsCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint index = LinearGroupIndex(gid) * 64u + gi;
    if (index >= InstanceCount) return;
    const InstanceBounds b = Bounds[index];
    const float3 travel = asfloat(uint3(Param0, Param1, Param2));
    const float3 delta = b.worldSphere.xyz - CameraPos - travel;
    const float radius = b.worldSphere.w;
    if (max(abs(delta.x), abs(delta.y)) > 51200.0f + radius) return;
    if (SphereInFrustum(b.worldSphere.xyz, radius)) return;
    const float4 turn = asfloat(uint4(Param3, Param4, Param5, Param6));
    const float3 twice = 2.0f * cross(turn.xyz, delta);
    const float3 lead = delta + turn.w * twice + cross(turn.xyz, twice);
    const float distance = length(delta);
    if (!SphereInFrustum(CameraPos + lead, radius + 0.05f * distance)) return;

    if (!PlacementAllowed(b, index)) return;

    const NaniteInstance inst = Instances[index];
    if (IsAssetFullyResident(inst.assetIndex)) return;
    const NaniteAsset asset = Assets[inst.assetIndex];
    const float scale = inst.maxScale * ProjY * 0.5f * ScreenHeight;
    // Coarsest first. Bound work for very large meshes. The normal request
    // path covers all groups once the placement actually enters the view.
    uint remaining = 32u;
    [loop] for (uint level = asset.levelCount; level > 0u && remaining != 0u; --level)
    {
        const NaniteLevel lv = Levels[asset.levelOffset + level - 1u];
        const uint n = min(lv.groupCount, remaining);
        remaining -= n;
        [loop] for (uint i = 0u; i < n; ++i)
        {
            const uint g = SortedGroups[lv.groupListOffset + i];
            if (IsGroupResident(g)) continue;
            const SnanGpuGroup group = Groups[g];
            const float d = length(TransformPoint(inst, group.center) - CameraPos - travel);
            const float px = group.error * scale / max(d - group.radius * inst.maxScale, ZNear);
            if (GroupWeight(px, inst, g) != 0u)
                MarkGroupFeedback(2u * StreamGroupWords, g);
        }
    }
}

uint SelectLevels(NaniteInstance inst, NaniteAsset asset, float4 worldSphere, out uint chunkCount)
{
    const float dist = length(worldSphere.xyz - CameraPos);
    const float dMin = max(dist - worldSphere.w, ZNear);
    const float dMax = max(dist + worldSphere.w, ZNear);
    const float k = inst.maxScale * ProjY * 0.5f * ScreenHeight;

    uint mask = 0;
    chunkCount = 0;
    const bool assetResident = IsAssetFullyResident(inst.assetIndex);
    const float ownerMin = BlendFoliage(inst) ? (1.0f - FoliageBand) : 1.0f;
    // Mixed levels may include either DAG. Test the smallest possible
    // owner threshold, but retain the leaf upper bound and fallback rule.
    const float threshold = PlacementLimit(inst);
    const float ownerLimit = ActiveSupportSplit(inst) != 0u
        ? min(threshold, TreeSupportCapPx) : threshold * ownerMin;
    const uint levelCount = min(asset.levelCount, 32);
    [loop]
    for (uint l = 0; l < levelCount; ++l)
    {
        const NaniteLevel lv = Levels[asset.levelOffset + l];
        const bool parentOver = (lv.maxGroupError * k) / dMin > ownerLimit * 0.99f;
        const bool refinedUnder = (lv.minRefinedError * k) / dMax <= threshold * 1.01f;
        // Streaming: a level whose refined groups are not resident still renders as the crack-free fallback.
        if (parentOver && (refinedUnder || !assetResident) && lv.groupCount > 0)
        {
            mask |= 1u << l;
            chunkCount += (lv.groupCount + 63) / 64;
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------
// Photo mode. One group per placement in a bounded range of a static scene.
// The extra list after the DAG group indices contains only original clusters.
// Their owner weight is 127, there is no simplified parent or transition, and
// the normal cluster cull, bucket prefix, vertex path and lighting follow.
// Do the same visibility checks as InstanceCullCS, including live parent bits.
// No previous-frame Hi-Z or feedback is consumed here.
[numthreads(64, 1, 1)]
void OriginalCullCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint slot = LinearGroupIndex(gid);
    const uint index = Param0 + slot;
    if (gi == 0)
    {
        gsAlloc[0] = 0;
        gsAlloc[1] = 0;
        gsAllocBase[0] = 0;
        if (slot < Param1 && index < InstanceCount && StreamingEnabled == 0)
        {
            const InstanceBounds box = Bounds[index];
            if (!PlacementAllowed(box, index))
            {
                Stats.InterlockedAdd(STAT_CELL_CULLED_INSTANCES * 4, 1u);
            }
            else if (!SphereInFrustum(box.worldSphere.xyz, box.worldSphere.w))
            {
                Stats.InterlockedAdd(STAT_FRUSTUM_CULLED_INSTANCES * 4, 1u);
            }
            else
            {
                const NaniteInstance inst = Instances[index];
                uint base = 0;
                WorkState.InterlockedAdd(WS_P1_CANDIDATES, inst.originalCount, base);
                Stats.InterlockedAdd(STAT_VISIBLE_INSTANCES * 4, 1u);
                Stats.InterlockedAdd(STAT_CANDIDATE_CLUSTERS * 4, inst.originalCount);
                if (base + inst.originalCount > CandidateCapacity)
                    Stats.InterlockedOr(STAT_OVERFLOW_FLAGS * 4, OVERFLOW_CANDIDATES);
                gsAllocBase[0] = base;
                gsAlloc[0] = inst.originalOffset;
                gsAlloc[1] = min(inst.originalCount, CandidateCapacity - min(base, CandidateCapacity));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = gi; i < gsAlloc[1]; i += 64u)
        Candidates[gsAllocBase[0] + i] = uint2(index, SortedGroups[gsAlloc[0] + i]);
}

// 1. Instance cull
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void InstanceCullCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    InitGroupShared(gi);
    GroupMemoryBarrierWithGroupSync();

    const bool phase2 = Phase == 2;
    const uint slot = LinearGroupIndex(gid) * 64 + gi;

    bool active = false;
    uint instanceIndex = 0;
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
    uint levelMask = 0;
    uint chunkCount = 0;
    uint levelOffset = 0;

    // Reject before fetching transform rows, LOD metadata and asset bounds.
    [branch] if (active && !phase2)
    {
        // Phase 2 only receives survivors of this same frame's test.
        const InstanceBounds b = Bounds[instanceIndex];
        if (!PlacementAllowed(b, instanceIndex))
        {
            active = false;
            AddStat(STAT_CELL_CULLED_INSTANCES, 1);
        }
        else if (!SphereInFrustum(b.worldSphere.xyz, b.worldSphere.w + 1.6f * TreeWind.z))
        {
            active = false;
            AddStat(STAT_FRUSTUM_CULLED_INSTANCES, 1);
        }
    }

    [branch] if (active)
    {
        const NaniteInstance inst = Instances[instanceIndex];
        const NaniteAsset asset = Assets[inst.assetIndex];
        levelOffset = asset.levelOffset;
        uint result = HIZ_VISIBLE;
        [branch] if (phase2 || (EnableHiZ != 0 && PrevHiZValid != 0))
            result = HiZTestBox(asset.aabbMin, asset.aabbMax, inst, phase2 ? ViewProj : PrevViewProj);
        defer = !phase2 && result != HIZ_VISIBLE;
        if (phase2 && result == HIZ_OCCLUDED)
        {
            AddStat(STAT_HIZ_CULLED_INSTANCES, 1);
        }
        else if (!defer)
        {
            if (phase2)
                AddStat(STAT_PHASE2_RESCUED_INSTANCES, 1);
            AddStat(STAT_VISIBLE_INSTANCES, 1);
            levelMask = SelectLevels(inst, asset, Bounds[instanceIndex].worldSphere, chunkCount);
        }
    }

    uint localChunk = 0;
    uint localDefer = 0;
    if (chunkCount != 0)
    {
        InterlockedAdd(gsAlloc[0], chunkCount, localChunk);
    }
    if (defer)
    {
        InterlockedAdd(gsAlloc[1], 1, localDefer);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0)
    {
        uint base = 0;
        if (gsAlloc[0] != 0)
        {
            WorkState.InterlockedAdd(phase2 ? WS_P2_CHUNKS : WS_P1_CHUNKS, gsAlloc[0], base);
        }
        gsAllocBase[0] = base;
        base = 0;
        if (gsAlloc[1] != 0)
        {
            WorkState.InterlockedAdd(WS_P2_INSTANCES, gsAlloc[1], base);
        }
        gsAllocBase[1] = base;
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

    if (chunkCount != 0)
    {
        uint dst = gsAllocBase[0] + localChunk;
        uint mask = levelMask;
        [loop]
        while (mask != 0)
        {
            const uint l = firstbitlow(mask);
            mask &= mask - 1;
            const NaniteLevel lv = Levels[levelOffset + l];
            [loop]
            for (uint c = 0; c < lv.groupCount; c += 64)
            {
                if (dst < ChunkCapacity)
                {
                    ClusterScratch[dst] = uint4(instanceIndex, lv.groupListOffset + c, min(64u, lv.groupCount - c), 0);
                }
                else
                {
                    AddOverflow(OVERFLOW_CHUNKS);
                }
                ++dst;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();
    FlushStats(gi);
}

// ---------------------------------------------------------------------------
// 2. Indirect argument builder: Param0 = counter byte offset, Param1 = capacity,
//    Param2 = items per thread group, Param3 = destination args byte offset.
// ---------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void BuildArgsCS()
{
    const uint count = min(WorkState.Load(Param0), Param1);
    const uint groups = (count + Param2 - 1) / Param2;
    IndirectArgs.Store3(Param3, DispatchDims(groups));
}

// ---------------------------------------------------------------------------
// 3. Group cull: one thread group per chunk of up to 64 DAG groups of one instance.
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void GroupCullCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    InitGroupShared(gi);
    GroupMemoryBarrierWithGroupSync();

    const uint phaseIdx = Phase - 1;
    const uint chunkIndex = LinearGroupIndex(gid);
    const uint chunkCount = min(WorkState.Load(phaseIdx == 0 ? WS_P1_CHUNKS : WS_P2_CHUNKS), ChunkCapacity);

    uint n = 0;
    uint instanceIndex = 0;
    uint clusterOffset = 0;
    uint ownerDrop = 0;
    if (chunkIndex < chunkCount)
    {
        const uint4 chunk = ClusterScratch[chunkIndex];
        if (gi < chunk.z)
        {
            const uint groupIndex = SortedGroups[chunk.y + gi];
            const SnanGpuGroup grp = Groups[groupIndex];
            const NaniteInstance inst = Instances[chunk.x];
            const uint weight = GroupWeight(ProjectedErrorPx(grp.center, grp.radius, grp.error, inst), inst, groupIndex);
            if (weight && IsGroupResident(groupIndex))
            {
                ownerDrop = 127u - weight;
                n = grp.clusterCount;
                clusterOffset = grp.clusterOffset;
                instanceIndex = chunk.x;
            }
        }
    }

    uint local = 0;
    if (n != 0)
    {
        InterlockedAdd(gsAlloc[0], n, local);
        AddStat(STAT_CANDIDATE_CLUSTERS, n);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0)
    {
        uint base = 0;
        if (gsAlloc[0] != 0)
        {
            WorkState.InterlockedAdd(phaseIdx == 0 ? WS_P1_CANDIDATES : WS_P2_CANDIDATES, gsAlloc[0], base);
        }
        gsAllocBase[0] = base;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint base = gsAllocBase[0] + local;
    const uint regionBase = phaseIdx * CandidateCapacity;
    [loop]
    for (uint j = 0; j < n; ++j)
    {
        const uint idx = base + j;
        if (idx < CandidateCapacity)
        {
            // Bits 24..30 are free. Bit 31 remains the phase-2 flag.
            Candidates[regionBase + idx] = uint2(instanceIndex, (clusterOffset + j) | (ownerDrop << 24));
        }
        else
        {
            AddOverflow(OVERFLOW_CANDIDATES);
            break;
        }
    }

    GroupMemoryBarrierWithGroupSync();
    FlushStats(gi);
}

// ---------------------------------------------------------------------------
// 4. Cluster cull: exact crack-free DAG cut + frustum + normal cone + Hi-Z.
// ---------------------------------------------------------------------------
// A simplified cluster's frustum and cone tests do not bound its
// refinement. Examples include a silhouette that crosses the screen
// edge, and a folded surface whose finer faces point at the camera.
// Check the missing group's conservative sphere before rejecting work.
void RequestVisibleRefinement(uint groupIndex, NaniteInstance inst)
{
    [branch] if (StreamingEnabled != 0 && groupIndex != NANITE_INVALID_CELL)
    {
        const SnanGpuGroup child = Groups[groupIndex];
        if (SphereInFrustum(TransformPoint(inst, child.center), child.radius * inst.maxScale))
        {
            MarkGroupFeedback(0, groupIndex);
        }
    }
}

#if defined(NANITE_HYBRID) || defined(NANITE_INDEX_COVERAGE)
// Project the untrimmed box. A sliver at the edge of the viewport must
// never turn a screen-filling triangle into a compute workload. Bound
// the worst dimension and the box area per triangle independently. This
// keeps small but sparsely tessellated surfaces on hardware.
bool SmallOpaque(SnanGpuCluster c, NaniteInstance inst, NaniteMaterial material)
{
#ifdef SW_MASKED
    if (MaterialFlags(material) & MATERIAL_FLAG_ALPHA_BLEND)
        return false;
#else
    if (MaterialFlags(material) & (MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_FOLIAGE))
        return false;
#endif
    if (ClusterVertexCount(c) > 64u || ClusterTriangleCount(c) > 128u) return false;
#if defined(NANITE_INDEX_COVERAGE) && !defined(NANITE_HYBRID)
    // The box is used only to select conservative indexed triangle filtering.
    // Both routing choices end in identical hardware vertex and pixel shaders.
    const float3 extent = 0.5f * (c.aabbMax - c.aabbMin);
    const float3 localCenter = c.aabbMin + extent;
    const float4 p = mul(float4(TransformPoint(inst, localCenter), 1.0f), ViewProj);
    const float3 vx = float3(inst.world0.x, inst.world1.x, inst.world2.x) * extent.x;
    const float3 vy = float3(inst.world0.y, inst.world1.y, inst.world2.y) * extent.y;
    const float3 vz = float3(inst.world0.z, inst.world1.z, inst.world2.z) * extent.z;
    const float4 a = mul(float4(vx, 0.0f), ViewProj);
    const float4 b = mul(float4(vy, 0.0f), ViewProj);
    const float4 d = mul(float4(vz, 0.0f), ViewProj);
    const float4 halfClip = abs(a) + abs(b) + abs(d);
    const float wMin = p.w - halfClip.w;
    // All three clip tests are linear in the corner signs.
    const float zMargin = abs(0.997f * a.w - a.z) + abs(0.997f * b.w - b.z) + abs(0.997f * d.w - d.z);
    const bool inside = wMin > 1e-4f && p.z > halfClip.z && 0.997f * p.w - p.z > zMargin;
    const float2 ndc = p.xy / max(p.w, 1e-4f);
    // For each clip offset h, the projected displacement is
    // (h.xy - ndc * h.w) / (p.w + h.w). Bound its numerator on the
    // three box axes and its positive denominator on the full box.
    const float2 delta = abs(a.xy - ndc * a.w) + abs(b.xy - ndc * b.w) + abs(d.xy - ndc * d.w);
    const float2 radius = delta / max(wMin, 1e-4f);
    const float2 span = radius * float2(ScreenWidth, ScreenHeight);
    return inside && all(abs(ndc) + radius <= 4.0f) && all(span <= 20.0f) &&
           span.x * span.y <= ClusterTriangleCount(c) * 4.0f;
#else
#ifdef SW_MASKED
#if NANITE_WPO_CUTOFF
    const float swayPad = TreeSwayPad(inst);
#else
    const float swayPad = ((inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
        ? (1.6f * TreeWind.z) : 0.0f;
#endif
    float2 lo = 1e30f, hi = -1e30f;
    bool inside = true;
    if (swayPad > 0.0f)
    {
        float3 wMin = 1e30f, wMax = -1e30f;
        [unroll] for (uint i = 0; i < 8; ++i)
        {
            const float3 local = float3(i & 1 ? c.aabbMax.x : c.aabbMin.x, i & 2 ? c.aabbMax.y : c.aabbMin.y,
                                        i & 4 ? c.aabbMax.z : c.aabbMin.z);
            const float3 wp = TransformPoint(inst, local);
            wMin = min(wMin, wp);
            wMax = max(wMax, wp);
        }
        wMin -= swayPad;
        wMax += swayPad;
        [unroll] for (uint j = 0; j < 8; ++j)
        {
            const float3 wp = float3(j & 1 ? wMax.x : wMin.x, j & 2 ? wMax.y : wMin.y,
                                     j & 4 ? wMax.z : wMin.z);
            const float4 p = mul(float4(wp, 1.f), ViewProj);
            // Allow for the optional native shadow overlap bias (<= 0.00201 near planes).
            inside = inside && p.w > 1e-4f && p.z > 0.f && p.z < 0.997f * p.w;
            const float2 xy = p.xy / max(p.w, 1e-4f);
            lo = min(lo, xy);
            hi = max(hi, xy);
        }
    }
    else
    {
        [unroll] for (uint i = 0; i < 8; ++i)
        {
            const float3 local = float3(i & 1 ? c.aabbMax.x : c.aabbMin.x, i & 2 ? c.aabbMax.y : c.aabbMin.y,
                                        i & 4 ? c.aabbMax.z : c.aabbMin.z);
            const float4 p = mul(float4(TransformPoint(inst, local), 1.f), ViewProj);
            // Allow for the optional native shadow overlap bias (<= 0.00201 near planes).
            inside = inside && p.w > 1e-4f && p.z > 0.f && p.z < 0.997f * p.w;
            const float2 xy = p.xy / max(p.w, 1e-4f);
            lo = min(lo, xy);
            hi = max(hi, xy);
        }
    }
    const float2 span = (hi - lo) * float2(ScreenWidth, ScreenHeight) * .5f;
    // Reject pathological off-axis inputs before converting to a
    // signed subpixel grid. The ordinary hardware draw clips them.
    return inside && all(abs(lo) <= 4.f) && all(abs(hi) <= 4.f) && all(span <= 20.0f) &&
           span.x * span.y <= ClusterTriangleCount(c) * 4.0f;
#else
    float2 lo = 1e30f, hi = -1e30f;
    bool inside = true;
    [unroll] for (uint i = 0; i < 8; ++i)
    {
        const float3 local = float3(i & 1 ? c.aabbMax.x : c.aabbMin.x, i & 2 ? c.aabbMax.y : c.aabbMin.y,
                                    i & 4 ? c.aabbMax.z : c.aabbMin.z);
        const float4 p = mul(float4(TransformPoint(inst, local), 1.f), ViewProj);
        // Allow for the optional native shadow overlap bias (<= 0.00201 near planes).
        inside = inside && p.w > 1e-4f && p.z > 0.f && p.z < 0.997f * p.w;
        const float2 xy = p.xy / max(p.w, 1e-4f);
        lo = min(lo, xy);
        hi = max(hi, xy);
    }
    const float2 span = (hi - lo) * float2(ScreenWidth, ScreenHeight) * .5f;
    // Reject pathological off-axis inputs before converting to a
    // signed subpixel grid. The ordinary hardware draw clips them.
    return inside && all(abs(lo) <= 4.f) && all(abs(hi) <= 4.f) && all(span <= 20.0f) &&
           span.x * span.y <= ClusterTriangleCount(c) * 4.0f;
#endif
#endif
}
#endif

uint EvaluateCluster(uint instanceIndex, uint clusterIndex, bool deferredFromPhase1, bool phase2,
                     out uint bucket, out uint triCount, out uint lodLevel, out uint requestGroup,
                     uint ownerDrop, out uint coverage, out bool software)
{
    software = false;
    coverage = ownerDrop << 8;
    bucket = 0;
    triCount = 0;
    lodLevel = 0;
    requestGroup = NANITE_INVALID_CELL;

    const NaniteInstance inst = Instances[instanceIndex];
    const SnanGpuCluster c = Clusters[clusterIndex];

    // GroupCullCS already required a resident owner above the error threshold.
    // CommitScene verifies ownership. Deferred candidates remain in this frame
    // with the same camera, LOD threshold and residency buffer.
    bool refinedResident = false;
    if (c.refinedGroup >= 0)
    {
        const SnanGpuGroup refined = Groups[(uint)c.refinedGroup];
        const uint weight = GroupWeight(ProjectedErrorPx(refined.center, refined.radius, refined.error, inst), inst, (uint)c.refinedGroup);
        if (weight)
        {
            if (IsGroupResident((uint)c.refinedGroup))
            {
                refinedResident = weight + ownerDrop >= 127u;
                coverage |= weight;
            }
            else
            {
                // A missing child owns no pixels, even inside the transition.
                requestGroup = (uint)c.refinedGroup;
            }
        }
    }
    if (refinedResident) return OUT_NONE;
    // Streaming LRU: the parent group is part of a visible instance's cut, even if this cluster is culled below.
    // (Marking only drawn clusters would let a freshly streamed group whose finer clusters are all occluded be
    // evicted and re-requested by its coarser fallback every few frames.)
    if (StreamingEnabled != 0)
    {
        MarkGroupFeedback(StreamGroupWords, c.parentGroup);
    }
    const bool countStats = !deferredFromPhase1;
    if (countStats)
    {
        AddStat(STAT_DAG_SELECTED_CLUSTERS, 1);
    }

    const float3 centerW = TransformPoint(inst, c.center);
#if NANITE_WPO_CUTOFF
    const float swayPad = TreeSwayPad(inst);
#else
    const float swayPad = ((inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
        ? (1.6f * TreeWind.z) : 0.0f;
#endif
    if (!SphereInFrustum(centerW, c.radius * inst.maxScale + swayPad))
    {
        RequestVisibleRefinement(requestGroup, inst);
        if (countStats)
        {
            AddStat(STAT_FRUSTUM_CULLED_CLUSTERS, 1);
        }
        return OUT_NONE;
    }

    const uint materialIndex = min(ClusterMaterial(c), max(inst.materialCount, 1u) - 1);
    const NaniteMaterial material = Materials[inst.materialBase + materialIndex];

    if (EnableBackfaceCone != 0 &&
        (ClusterFlags(c) & CLUSTER_FLAG_DOUBLE_SIDED) == 0 &&
        (MaterialFlags(material) & MATERIAL_FLAG_DOUBLE_SIDED) == 0 &&
        (inst.flags & INSTANCE_FLAG_NON_UNIFORM) == 0)
    {
        float3 axis;
        int cutoffS8;
        UnpackCone(c.packedCone, axis, cutoffS8);
        if (cutoffS8 < 127)
        {
            // Normal rows hold R / s for uniform scale s: rescale to a pure rotation so the s8 axis length
            // (and therefore meshopt's conservative cutoff quantization) is preserved.
            const float3 axisW = TransformNormal(inst, axis) * inst.maxScale;
            const float3 apexW = TransformPoint(inst, c.coneApex);
            const float3 view = normalize(apexW - CameraPos);
            if (dot(view, axisW) >= (float)cutoffS8 / 127.0f)
            {
                RequestVisibleRefinement(requestGroup, inst);
                if (countStats)
                {
                    AddStat(STAT_CONE_CULLED_CLUSTERS, 1);
                }
                return OUT_NONE;
            }
        }
    }

    [branch] if (EnableHiZ != 0 && (phase2 || PrevHiZValid != 0))
    {
        const uint result = HiZTestBox(c.aabbMin, c.aabbMax, inst, phase2 ? ViewProj : PrevViewProj);
        if (!phase2 && result != HIZ_VISIBLE)
        {
            AddStat(STAT_PHASE1_DEFERRED_CLUSTERS, 1);
            return OUT_DEFER;
        }
        if (phase2 && result == HIZ_OCCLUDED)
        {
            // A hidden simplified cluster does not bound its finer geometry.
            // Ask for the missing group if its own bounds reach around the
            // occluder. Keep the current coarse cluster culled either way.
            [branch] if (StreamingEnabled != 0 && requestGroup != NANITE_INVALID_CELL)
            {
                const SnanGpuGroup child = Groups[requestGroup];
                if (HiZTestBox(child.center - child.radius, child.center + child.radius, inst, ViewProj) == HIZ_VISIBLE)
                {
                    MarkGroupFeedback(0, requestGroup);
                }
            }
            AddStat(STAT_HIZ_CULLED_CLUSTERS, 1);
            return OUT_NONE;
        }
    }

#if defined(NANITE_HYBRID) || defined(NANITE_INDEX_COVERAGE)
    software = SmallOpaque(c, inst, material);
#ifdef SW_MASKED
    // Keep actively cross-fading foliage clusters on HW where IGN dither endpoints live.
    if ((coverage & 0xFFFFu) != 0u)
        software = false;
#endif
#endif
    bucket = min(material.bucketAndNormal & 0xFFFFu, NANITE_MAX_BUCKETS - 1);
    triCount = ClusterTriangleCount(c);
#if defined(NANITE_HYBRID) || defined(NANITE_INDEX_COVERAGE)
    if (software && (MaterialFlags(material) & MATERIAL_FLAG_DOUBLE_SIDED)) coverage |= 0x80000000u;
#ifdef SW_MASKED
    if (software && (MaterialFlags(material) & (MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_FOLIAGE)) != 0u)
        coverage |= 0x40000000u;
#endif
#endif
    lodLevel = ClusterLodLevel(c);
    return OUT_DRAW;
}

[numthreads(64, 1, 1)]
void ClusterCullCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    InitGroupShared(gi);
    GroupMemoryBarrierWithGroupSync();

    const uint phaseIdx = Phase - 1;
    const bool phase2 = phaseIdx == 1;
    const uint slot = LinearGroupIndex(gid) * 64 + gi;
    const uint count = min(WorkState.Load(phase2 ? WS_P2_CANDIDATES : WS_P1_CANDIDATES), CandidateCapacity);

    uint outcome = OUT_NONE;
    uint instanceIndex = 0;
    uint clusterIndex = 0;
    uint bucket = 0;
    uint triCount = 0;
    uint lodLevel = 0;
    uint requestGroup = NANITE_INVALID_CELL;
    bool software = false;
    uint coverage = 0;
    uint ownerDrop = 0;
    if (slot < count)
    {
        const uint2 cand = Candidates[phaseIdx * CandidateCapacity + slot];
        instanceIndex = cand.x;
        clusterIndex = cand.y & NANITE_CLUSTER_INDEX_MASK;
        const bool deferred = (cand.y & NANITE_CANDIDATE_DEFERRED) != 0;
        ownerDrop = (cand.y >> 24) & 127u;
        outcome = EvaluateCluster(instanceIndex, clusterIndex, deferred, phase2, bucket, triCount, lodLevel,
                                  requestGroup, ownerDrop, coverage, software);
    }

    // Visible fallback clusters always request their wanted refinement.
    if (StreamingEnabled != 0 && outcome == OUT_DRAW && requestGroup != NANITE_INVALID_CELL)
    {
        MarkGroupFeedback(0, requestGroup);
        // Prioritize the central 30-degree half-angle among requests at the
        // same depth. The periphery always requests its full target detail.
        [branch] if ((GeometryOptions & 2u) != 0u)
        {
            const float3 v = Bounds[instanceIndex].worldSphere.xyz - CameraPos;
            const float3 forward = float3(ViewProj._14, ViewProj._24, ViewProj._34);
            if (dot(v, forward) > 0.8660254f * length(v) * length(forward))
                MarkGroupFeedback(3u * StreamGroupWords, requestGroup);
        }
    }

    // Only per-pixel raster needs a separate queue. Indexed coverage
    // preserves the unfiltered offsets for a multi-window fallback.
#if defined(NANITE_HYBRID) && defined(SW_MASKED)
    const bool visibility = software;
    const bool visMasked = software && ((coverage & 0x40000000u) != 0u);
    const uint allocIdx = visibility ? (visMasked ? 3u : 2u) : 0u;
#elif defined(NANITE_HYBRID)
    const bool visibility = software;
#else
    const bool visibility = false;
#endif
    // Round 1: survivor slots + phase-2 deferrals.
    uint localSurvivor = 0;
    uint localDefer = 0;
    if (outcome == OUT_DRAW)
    {
#if defined(NANITE_HYBRID) && defined(SW_MASKED)
        InterlockedAdd(gsAlloc[allocIdx], 1, localSurvivor);
#else
        InterlockedAdd(gsAlloc[visibility ? 2 : 0], 1, localSurvivor);
#endif
    }
    else if (outcome == OUT_DEFER)
    {
        InterlockedAdd(gsAlloc[1], 1, localDefer);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0)
    {
        uint base = 0;
        if (gsAlloc[0] != 0)
        {
            WorkState.InterlockedAdd(phase2 ? WS_P2_SURVIVORS : WS_P1_SURVIVORS, gsAlloc[0], base);
        }
        gsAllocBase[0] = base;
        base = 0;
        if (gsAlloc[1] != 0)
        {
            WorkState.InterlockedAdd(WS_P2_CANDIDATES, gsAlloc[1], base);
        }
        gsAllocBase[1] = base;
    }
#ifdef NANITE_HYBRID
    if (gi == 2 && gsAlloc[2])
    {
        uint start;
        WorkState.InterlockedAdd(WS_SW_TOTAL, gsAlloc[2], start);
        gsAllocBase[2] = start;
    }
#ifdef SW_MASKED
    if (gi == 3 && gsAlloc[3])
    {
        uint start;
        WorkState.InterlockedAdd(WS_SW_MASKED_TOTAL, gsAlloc[3], start);
        gsAllocBase[3] = start;
    }
#endif
#endif
    GroupMemoryBarrierWithGroupSync();

    // Round 2: bucket-local triangle ranges (only for survivors that actually own a slot).
#if defined(NANITE_HYBRID) && defined(SW_MASKED)
    const uint survivorSlot = gsAllocBase[allocIdx] + localSurvivor;
    const bool emit = outcome == OUT_DRAW && survivorSlot < SurvivorCapacity;
#else
    const uint survivorSlot = gsAllocBase[visibility ? 2 : 0] + localSurvivor;
    const bool emit = outcome == OUT_DRAW && survivorSlot < (visibility ? 2u : 1u) * SurvivorCapacity;
#endif
    uint localTri = 0;
    if (emit)
    {
        if (software)
        {
#if defined(NANITE_HYBRID) && defined(SW_MASKED)
            SwSurvivors[(visMasked ? SurvivorCapacity : 0u) + survivorSlot] =
                uint2(instanceIndex, clusterIndex | (coverage & 0x80000000u));
#elif defined(NANITE_HYBRID)
            SwSurvivors[survivorSlot] = uint2(instanceIndex, clusterIndex | (coverage & 0x80000000u));
#endif
            AddStat(STAT_SOFTWARE_CLUSTERS, 1);
            AddStat(STAT_SOFTWARE_TRIANGLES, triCount);
        }
        // A group reserves at most 64 * 128 triangles, so the low
        // counter cannot carry into the high one.
        if (!visibility)
            InterlockedAdd(gsBucketTris[bucket], software ? triCount << 16u : triCount, localTri);
        AddStat(STAT_DRAWN_CLUSTERS, 1);
        AddStat(STAT_VISIBLE_TRIANGLES, triCount);
        AddStat(STAT_LOD_LEVEL_SUM, lodLevel);
        if (phase2)
        {
            AddStat(STAT_PHASE2_RESCUED_CLUSTERS, 1);
        }
    }
    else if (outcome == OUT_DRAW)
    {
        AddOverflow(OVERFLOW_SURVIVORS);
    }

    if (outcome == OUT_DEFER)
    {
        const uint d = gsAllocBase[1] + localDefer;
        if (d < CandidateCapacity)
        {
            Candidates[CandidateCapacity + d] = uint2(instanceIndex, clusterIndex | (ownerDrop << 24) | NANITE_CANDIDATE_DEFERRED);
        }
        else
        {
            AddOverflow(OVERFLOW_CANDIDATES);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    {
#ifdef NANITE_INDEX_COVERAGE
        const uint tail = gsBucketTris[gi] >> 16u;
        uint offset = 0;
        // These prefix slots are zeroed at the beginning of the frame.
        // BucketPrefixCS consumes the reservations before storing bases.
        if (tail) WorkState.InterlockedAdd(WS_BUCKET_BASE + gi * 4u, tail, offset);
        gsTailBase[gi] = offset;
#endif
        const uint total = gsBucketTris[gi] & 65535u;
        uint base = 0;
        if (total != 0)
        {
            WorkState.InterlockedAdd(WS_BUCKET_TRIS + (phaseIdx * NANITE_MAX_BUCKETS + gi) * 4, total, base);
        }
        gsBucketBase[gi] = base;
    }
    GroupMemoryBarrierWithGroupSync();

    if (emit && !visibility)
    {
        uint flags = bucket | (triCount << 8) | (coverage << 16);
        uint offset = gsBucketBase[bucket] + (localTri & 65535u);
#ifdef NANITE_INDEX_COVERAGE
        if (software)
        {
            flags |= SURVIVOR_MICRO | ((coverage & 0x80000000u) ? SURVIVOR_TWO_SIDED : 0u);
            offset = gsTailBase[bucket] + (localTri >> 16u);
        }
#endif
        ClusterScratch[survivorSlot] = uint4(instanceIndex, clusterIndex, flags, offset);
    }

    FlushStats(gi);
}

// ---------------------------------------------------------------------------
// 5. Bucket prefix sum -> DrawInstancedIndirect args { visibleTris * 3, 1, 0, 0 } + emit dispatch args.
// ---------------------------------------------------------------------------
groupshared uint gsPrefix[NANITE_MAX_BUCKETS];
groupshared uint gsTotal;

#ifdef NANITE_COMPACT_INDEX
// One phase consumes all tables before the next phase reuses them.
uint IndexWindowSize()
{
    return (VisibleTriCapacity + NANITE_COMPACT_INDEX - 1u) / NANITE_COMPACT_INDEX;
}
void StoreIndexWindowArgs(uint table, uint bucket, uint first, uint n)
{
    const uint address = ARGS_DRAW_BASE + (table * NANITE_MAX_BUCKETS + bucket) * 20u;
    IndirectArgs.Store4(address, uint4(n * 3u, 1u, first * 3u, 0u));
    IndirectArgs.Store(address + 16u, 0u);
}
#endif

[numthreads(NANITE_MAX_BUCKETS, 1, 1)]
void BucketPrefixCS(uint gi : SV_GroupIndex)
{
    const uint phaseIdx = Phase - 1;
    const uint ordinary = WorkState.Load(WS_BUCKET_TRIS + (phaseIdx * NANITE_MAX_BUCKETS + gi) * 4);
#if defined(NANITE_HYBRID) && NANITE_INDEXED
    const uint tail = Param3 ? WorkState.Load(WS_BUCKET_BASE + gi * 4u) : 0u;
#else
    const uint tail = 0u;
#endif
    gsPrefix[gi] = ordinary + tail;
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0)
    {
        uint running = 0;
#ifdef NANITE_COMPACT_INDEX
        // Match the opaque-before-alpha draw order even when the physical
        // index buffer ends in the middle of a bucket.
        [unroll] for (uint alphaStep = 0; alphaStep < 2; ++alphaStep)
#endif
        [loop]
        for (uint b = 0; b < NANITE_MAX_BUCKETS; ++b)
        {
#ifdef NANITE_COMPACT_INDEX
            const uint alpha = ((b < 32u ? Param1 : Param2) >> (b & 31u)) & 1u;
            if (alpha != alphaStep) continue;
#endif
            const uint c = gsPrefix[b];
            gsPrefix[b] = running;
            running += c;
        }
        gsTotal = running;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint phaseBase = phaseIdx == 0 ? 0 : WorkState.Load(WS_P1_TOTAL_TRIS);
    // Compaction appends to the first window. A stale scheduling hint
    // cannot make that buffer overflow. When the full stream does not
    // fit, emit the original indices with the full set of window draws.
#if defined(NANITE_HYBRID) && NANITE_INDEXED
#ifdef NANITE_COMPACT_INDEX
    const bool compact = Param3 != 0 && gsTotal <= IndexWindowSize();
#else
    const bool compact = Param3 != 0 && gsTotal <= VisibleTriCapacity;
#endif
#else
    const bool compact = false;
#endif
    const uint base = phaseBase + gsPrefix[gi];
    // Only the filtered tail is appended at run time. Fall back to
    // drawing both ranges in full when the stream spans windows.
    const uint count = compact ? ordinary : ordinary + tail;
#if defined(NANITE_HYBRID) && NANITE_INDEXED
    // In a fallback, emit the reserved tail through the regular index
    // windows. Phase one owns both tables until its final draw completes.
    if (Param3 && !compact)
        WorkState.Store(WS_BUCKET_BASE + (NANITE_MAX_BUCKETS + gi) * 4u, base + ordinary);
#endif
    uint drawCount = 0;
    if (base < VisibleTriCapacity)
    {
        drawCount = min(count, VisibleTriCapacity - base);
    }
    if (drawCount < count)
    {
        Stats.InterlockedOr(STAT_OVERFLOW_FLAGS * 4, OVERFLOW_TRIANGLES);
    }

#ifdef NANITE_COMPACT_INDEX
    // The phase-1 total still bounds phase 2's logical budget above. Phase 2
    // starts at physical offset 0 because phase 1's draws are finished.
    const uint localBase = gsPrefix[gi];
    const uint split = IndexWindowSize();
    WorkState.Store(WS_BUCKET_BASE + (phaseIdx * NANITE_MAX_BUCKETS + gi) * 4, localBase);
    [unroll] for (uint w = 0; w < NANITE_COMPACT_INDEX; ++w)
    {
        const uint start = w * split;
        const uint first = clamp(localBase, start, start + split);
        const uint last = clamp(localBase + drawCount, start, start + split);
        StoreIndexWindowArgs(w, gi, first - start, last - first);
    }
#else
    WorkState.Store(WS_BUCKET_BASE + (phaseIdx * NANITE_MAX_BUCKETS + gi) * 4, base);
#if NANITE_INDEXED
    const uint args = ARGS_DRAW_BASE + (phaseIdx * NANITE_MAX_BUCKETS + gi) * 20u;
    IndirectArgs.Store4(args, uint4(drawCount * 3u, 1u, base * 3u, 0u));
    IndirectArgs.Store(args + 16u, 0u);
#else
    IndirectArgs.Store4(ARGS_DRAW_BASE + (phaseIdx * NANITE_MAX_BUCKETS + gi) * 16, uint4(drawCount * 3, 1, 0, 0));
#endif
#endif

    if (gi == 0)
    {
        if (phaseIdx == 0)
        {
            WorkState.Store(WS_P1_TOTAL_TRIS, min(gsTotal, VisibleTriCapacity));
        }
#ifdef NANITE_HYBRID
#ifdef SW_MASKED
        const uint swOp = min(WorkState.Load(WS_SW_TOTAL), SurvivorCapacity);
        const uint swMask = min(WorkState.Load(WS_SW_MASKED_TOTAL), SurvivorCapacity);
        WorkState.Store(WS_SW_TOTAL, swOp);
        WorkState.Store(WS_SW_MASKED_TOTAL, swMask);
        IndirectArgs.Store3(ARGS_SW_DEPTH, DispatchDims(swOp));
        WorkState.Store3(WS_SW_MASKED_ARGS, DispatchDims(swMask));
#else
        const uint sw = min(WorkState.Load(WS_SW_TOTAL), SurvivorCapacity * 2u);
        IndirectArgs.Store3(ARGS_SW_DEPTH, DispatchDims(sw));
#endif
#endif
        const uint survivors = min(WorkState.Load(phaseIdx == 0 ? WS_P1_SURVIVORS : WS_P2_SURVIVORS), SurvivorCapacity);
#if defined(NANITE_HYBRID) && NANITE_INDEXED
        if (Param3)
        {
#ifdef NANITE_COMPACT_INDEX
            const uint limit = split;
#else
            const uint limit = VisibleTriCapacity;
#endif
            WorkState.Store4(WS_COVERAGE_ARGS, uint4(EmitDispatchDims(survivors), compact ? 0u : limit));
            // A camera cut can invalidate the predicted window size.
            // No software triangles ran in the full-window fallback.
            if (!compact)
            {
                Stats.Store(STAT_SOFTWARE_CLUSTERS * 4u, 0u);
                Stats.Store(STAT_SOFTWARE_TRIANGLES * 4u, 0u);
            }
        }
#endif
        IndirectArgs.Store3(phaseIdx == 0 ? ARGS_P1_EMIT : ARGS_P2_EMIT, EmitDispatchDims(survivors));
#ifdef NANITE_COMPACT_INDEX
        [unroll] for (uint i = 1; i < NANITE_COMPACT_INDEX; ++i)
        {
            const bool more = min(gsTotal, VisibleTriCapacity - phaseBase) > i * split;
            IndirectArgs.Store3(ARGS_SECOND_INDEX_WINDOW_EMIT + (i - 1u) * 12u, EmitDispatchDims(more ? survivors : 0u));
        }
#endif
    }
}

// ---------------------------------------------------------------------------
// 6. Triangle emission: one thread group per surviving cluster, up to 128 triangles per group.
// ---------------------------------------------------------------------------
#if NANITE_INDEXED
[numthreads(32, 1, 1)]
#else
[numthreads(128, 1, 1)]
#endif
void EmitTrianglesCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint phaseIdx = Phase - 1;
    const uint s = EmitGroupIndex(gid);
    const uint n = min(WorkState.Load(phaseIdx == 0 ? WS_P1_SURVIVORS : WS_P2_SURVIVORS), SurvivorCapacity);
    if (s >= n)
    {
        return;
    }
    const uint4 sv = ClusterScratch[s];
    const uint triCount = (sv.z >> 8) & 255u; // clusters contain at most 128 triangles
#if NANITE_INDEXED
    // In the phase-one fallback the micro bit addresses the tail base.
    // Phase two uses only ordinary buckets and overwrites these slots.
    const uint bucket = sv.z & (SURVIVOR_BUCKET_MASK | SURVIVOR_MICRO);
    const uint first = WorkState.Load(WS_BUCKET_BASE + (phaseIdx * NANITE_MAX_BUCKETS + bucket) * 4) + sv.w;
    const uint stop = min(triCount, 128u);
    [loop] for (uint lane = gi; lane < stop; lane += 32u)
    {
#ifdef NANITE_COMPACT_INDEX
        const uint dst = first + lane - Param0; // uint underflow also rejects every triangle before this window
        if (dst >= IndexWindowSize()) continue;
#else
        const uint dst = first + lane;
        if (dst >= VisibleTriCapacity) continue;
#endif
        const uint tri = PackedTriangles[Clusters[sv.y].triangleOffset + lane];
        // Unique corners recover barycentrics and per-cluster triangle identity.
        const uint3 local = (DebugMode == DEBUG_WIREFRAME || DebugMode == DEBUG_TRIANGLES)
            ? uint3(0u, 1u, 2u) + lane * 3u
            : (uint3(tri, tri >> 8u, tri >> 16u) & 255u);
        VisibleIndices.Store3(dst * 12u, (s << 10u) | local);
    }
#else
    if (gi >= triCount)
    {
        return;
    }
    // In the phase-one fallback the micro bit addresses the tail base.
    // Phase two uses only ordinary buckets and overwrites these slots.
    const uint bucket = sv.z & (SURVIVOR_BUCKET_MASK | SURVIVOR_MICRO);
    uint dst = WorkState.Load(WS_BUCKET_BASE + (phaseIdx * NANITE_MAX_BUCKETS + bucket) * 4) + sv.w + gi;
#ifdef NANITE_COMPACT_INDEX
    dst -= Param0; // uint underflow also rejects every triangle before this window
    if (dst < IndexWindowSize())
#else
    if (dst < VisibleTriCapacity)
#endif
    {
        VisibleTris[dst] = uint2(sv.x, (sv.y << 8) | gi);
    }
#endif
}
