// SkyrimNanite - SM5.0 GPU 2-Tier Compressed VRAM Pool & Decoded Active-Cut LRU Cache (cs_5_0).
//
// Clean-room GPLv3 implementation of docs/SNAN_V2_FORMAT.md §4.3-§4.4.
// Strictly opt-in (CompressedVramPool=true). Zero modifications to NaniteCommon.hlsli or any
// default-OFF shader (40/40 DXBC SHA-256 bit-exact parity vs 834c9cb preserved).
//
// 11 compute entry points, each <= 7 UAVs, zero SRV/UAV aliasing:
//   1. CompressedUploadCS              - Tier-1 compressed SNBC word scatter + metadata write
//   2. DecodedCacheResetPassCS         - Reset per-pass transient counters in CacheState
//   3. DecodedCacheBuildCollectArgsCS  - Clamp survivor count from WorkState/SunArgs -> 2D dispatch args
//   4. DecodedCacheCollectU4CS         - Collect unique active clusters from ClusterScratch (uint4)
//   5. DecodedCacheCollectU2CS         - Collect unique active clusters from SwSurvivors/SunChunks/SunSurvivors (uint2)
//   6. DecodedCacheBuildScanArgsCS     - Clamp missCount <= MaxMisses -> Scan/Prefix/Assign indirect args
//   7. DecodedCacheCountVictimsCS      - 6-bucket age-ordered LRU victim histogram over slots 1..UsableSlots
//   8. DecodedCachePrefixVictimsCS     - Compute per-bucket quotas & output bases up to missCount
//   9. DecodedCacheGatherVictimsCS     - Clock-rotated victim gather into VictimSlots
//  10. DecodedCacheAssignCS            - Evict old owners, assign slots, emit 64 B BitstreamDecodeCmds
//  11. DecodedCacheBuildDecodeArgsCS   - Write exact 1D DecodeIndirectArgs + fail-closed sun overflow zeroing

#include "NaniteCommon.hlsli"

// Local overflow flag bit (OR'd into Stats[STAT_OVERFLOW_FLAGS]; NOT in NaniteCommon.hlsli to keep default-OFF DXBC bit-exact).
#define OVERFLOW_DECODED_CACHE          32u
#define DECODE_FLAG_PATCH_CLUSTER       1u
#define BITSTREAM_FIXED_HEADER_WORDS    10u

// Pass flags in DC_PassFlags.
#define DC_PASS_FLAG_SUN                1u
#define DC_PASS_FLAG_SUN_DAG            2u

// CacheState (RWByteAddressBuffer, 144 bytes) byte offsets:
#define CS_MISS_COUNT                   0u
#define CS_GRANTED_VICTIMS              4u
#define CS_DECODE_CMD_COUNT             8u
#define CS_PASS_OVERFLOWS               12u
#define CS_COLLECT_COUNT                16u
#define CS_STAT_HITS                    20u
#define CS_STAT_MISSES                  24u
#define CS_STAT_EVICTIONS               28u
#define CS_STAT_OVERFLOWS               32u
#define CS_STAT_SLOTS_USED              36u
#define CS_BUCKET_TOTALS                40u  // 6 uints: 40..63
#define CS_BUCKET_BASE                  64u  // 6 uints: 64..87
#define CS_BUCKET_QUOTA                 88u  // 6 uints: 88..111
#define CS_BUCKET_CURSOR                112u // 6 uints: 112..135

// CacheIndirectArgs (RWByteAddressBuffer, 64 bytes, DRAWINDIRECT_ARGS) byte offsets:
#define DC_ARGS_COLLECT                 0u   // [0..11]  2D CollectU4/CollectU2
#define DC_ARGS_SCAN                    12u  // [12..23] 1D CountVictims / GatherVictims
#define DC_ARGS_PREFIX                  24u  // [24..35] 1D PrefixVictims (1 or 0)
#define DC_ARGS_ASSIGN                  36u  // [36..47] 1D Assign
#define DC_ARGS_DECODE                  48u  // [48..59] 1D NaniteBitstreamDecodeCS (<= 65535)

struct BitstreamDecodeCmd
{
    uint4  dst;                 // x=clusterIndex, y=dstVertexOffset, z=dstTriangleOffset, w=srcWordOffset
    uint4  limits;              // x=srcWordLimit, y=dstVertexCapacity, z=dstTriangleCapacity, w=flags
    float4 canopyCenterDensity; // xyz=center, w=density (<=0 disables canopy encode)
    float4 canopyInverse;       // xyz=inverse, w=pad
};

cbuffer DecodedCacheCB : register(b4)
{
    uint DC_CurrentEpoch;
    uint DC_TotalClusters;
    uint DC_UsableSlots;        // S - 1 (slots 1..S-1 are usable; slot 0 is permanently zeroed sentinel)
    uint DC_MaxMisses;          // min(DC_UsableSlots, 65535u)
    uint DC_SlotVertices;
    uint DC_SlotTriangles;
    uint DC_TotalPoolVertices;
    uint DC_TotalPoolTriangles;
    uint DC_ClockOffset;
    uint DC_CountByteOffset;
    uint DC_CountCap;
    uint DC_PassFlags;
    uint DC_UploadCmdCount;
    uint DC_Pad0;
    uint DC_Pad1;
    uint DC_Pad2;
};

// ---------------------------------------------------------------------------
// Entry 1: CompressedUploadCS (Tier-1 compressed SNBC word upload + meta update)
//   t0: UploadCmds (uint4: clusterIndex, dstWordOffset, srcWordOffset, wordCount:12 | assetIndex:20)
//   t1: UploadData (uint)
//   u0: CompressedVramWordsRW (uint)
//   u1: CompressedClusterMetaRW (uint2: srcWordOffset, wordCount:12 | assetIndex:20)
// ---------------------------------------------------------------------------
StructuredBuffer<uint4>          UploadCmds              : register(t0);
StructuredBuffer<uint>           UploadData              : register(t1);
RWStructuredBuffer<uint>         CompressedVramWordsRW   : register(u0);
RWStructuredBuffer<uint2>        CompressedClusterMetaRW : register(u1);

[numthreads(64, 1, 1)]
void CompressedUploadCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint cmdCap = 0u, cmdStride = 0u;
    UploadCmds.GetDimensions(cmdCap, cmdStride);
    const uint cmdIndex = LinearGroupIndex(gid);
    if (cmdIndex >= DC_UploadCmdCount || cmdIndex >= cmdCap)
    {
        return;
    }

    const uint4 cmd = UploadCmds[cmdIndex];
    const uint clusterIndex = cmd.x;
    const uint dstWordOffset = cmd.y;
    const uint srcWordOffset = cmd.z;
    const uint wordCountAndAsset = cmd.w;
    const uint wordCount = wordCountAndAsset & 0xFFFu;

    uint srcCap = 0u, srcStride = 0u;
    UploadData.GetDimensions(srcCap, srcStride);
    uint dstCap = 0u, dstStride = 0u;
    CompressedVramWordsRW.GetDimensions(dstCap, dstStride);
    uint metaCap = 0u, metaStride = 0u;
    CompressedClusterMetaRW.GetDimensions(metaCap, metaStride);

    if (clusterIndex >= metaCap ||
        srcWordOffset > srcCap || wordCount > (srcCap - srcWordOffset) ||
        dstWordOffset > dstCap || wordCount > (dstCap - dstWordOffset))
    {
        return;
    }

    [loop]
    for (uint i = gi; i < wordCount; i += 64u)
    {
        CompressedVramWordsRW[dstWordOffset + i] = UploadData[srcWordOffset + i];
    }

    if (gi == 0u)
    {
        CompressedClusterMetaRW[clusterIndex] = uint2(dstWordOffset, wordCountAndAsset);
    }
}

// ---------------------------------------------------------------------------
// Entry 2: DecodedCacheResetPassCS (u0 = CacheStateRW)
// ---------------------------------------------------------------------------
RWByteAddressBuffer CacheStateResetRW : register(u0);

[numthreads(1, 1, 1)]
void DecodedCacheResetPassCS()
{
    CacheStateResetRW.Store(CS_MISS_COUNT, 0u);
    CacheStateResetRW.Store(CS_GRANTED_VICTIMS, 0u);
    CacheStateResetRW.Store(CS_DECODE_CMD_COUNT, 0u);
    CacheStateResetRW.Store(CS_PASS_OVERFLOWS, 0u);
    CacheStateResetRW.Store(CS_COLLECT_COUNT, 0u);
    [unroll]
    for (uint b = 0u; b < 6u; ++b)
    {
        CacheStateResetRW.Store(CS_BUCKET_TOTALS + b * 4u, 0u);
        CacheStateResetRW.Store(CS_BUCKET_BASE + b * 4u, 0u);
        CacheStateResetRW.Store(CS_BUCKET_QUOTA + b * 4u, 0u);
        CacheStateResetRW.Store(CS_BUCKET_CURSOR + b * 4u, 0u);
    }
}

// ---------------------------------------------------------------------------
// Entry 3: DecodedCacheBuildCollectArgsCS
//   u0: CacheStateRW
//   u1: CountBufRW (WorkState or SunArgs - UAV so m_indirectArgs needs no SRV)
//   u2: CacheIndirectArgsRW
// ---------------------------------------------------------------------------
RWByteAddressBuffer BuildCollectStateRW : register(u0);
RWByteAddressBuffer BuildCollectCountRW : register(u1);
RWByteAddressBuffer BuildCollectArgsRW  : register(u2);

[numthreads(1, 1, 1)]
void DecodedCacheBuildCollectArgsCS()
{
    const uint rawCount = BuildCollectCountRW.Load(DC_CountByteOffset);
    const uint clamped = min(rawCount, DC_CountCap);
    BuildCollectStateRW.Store(CS_COLLECT_COUNT, clamped);

    if (clamped == 0u)
    {
        BuildCollectArgsRW.Store3(DC_ARGS_COLLECT, uint3(0u, 0u, 0u));
        return;
    }

    const uint totalGroups = (clamped + 63u) >> 6u;
    const uint gx = (totalGroups > NANITE_DISPATCH_ROW_GROUPS) ? NANITE_DISPATCH_ROW_GROUPS : totalGroups;
    const uint gy = (totalGroups + NANITE_DISPATCH_ROW_GROUPS - 1u) / NANITE_DISPATCH_ROW_GROUPS;
    BuildCollectArgsRW.Store3(DC_ARGS_COLLECT, uint3(gx, gy, 1u));
}

// ---------------------------------------------------------------------------
// Entries 4 & 5: DecodedCacheCollectU4CS & DecodedCacheCollectU2CS
//   t0: SurvivorsU4 (uint4) or SurvivorsU2 (uint2)
//   t1: ClusterCacheSlotSRV (uint)
//   u0: ClusterTouchStampRW (uint)
//   u1: SlotLastUsedEpochRW (uint)
//   u2: MissListRW (uint)
//   u3: CacheStateRW (raw)
//   u4: ClustersRW (SnanGpuCluster)
//   u5: StatsRW (raw)
// ---------------------------------------------------------------------------
StructuredBuffer<uint4>              SurvivorsU4         : register(t0);
StructuredBuffer<uint2>              SurvivorsU2         : register(t0);
StructuredBuffer<uint>               ClusterCacheSlotSRV : register(t1);
RWStructuredBuffer<uint>             ClusterTouchStampRW : register(u0);
RWStructuredBuffer<uint>             SlotLastUsedEpochRW : register(u1);
RWStructuredBuffer<uint>             MissListRW          : register(u2);
RWByteAddressBuffer                  CollectStateRW      : register(u3);
RWStructuredBuffer<SnanGpuCluster>   CollectClustersRW   : register(u4);
RWByteAddressBuffer                  CollectStatsRW      : register(u5);

void CollectClusterCommon(uint rawY)
{
    const uint clusterIndex = rawY & NANITE_CLUSTER_INDEX_MASK;
    if (clusterIndex >= DC_TotalClusters)
    {
        return;
    }

    uint prevEpoch = 0u;
    InterlockedExchange(ClusterTouchStampRW[clusterIndex], DC_CurrentEpoch, prevEpoch);
    if (prevEpoch == DC_CurrentEpoch)
    {
        return;
    }

    const uint slot = ClusterCacheSlotSRV[clusterIndex];
    if (slot != 0u && slot <= DC_UsableSlots)
    {
        SlotLastUsedEpochRW[slot] = DC_CurrentEpoch;
        CollectStateRW.InterlockedAdd(CS_STAT_HITS, 1u);
        return;
    }

    CollectStateRW.InterlockedAdd(CS_STAT_MISSES, 1u);
    uint missIdx = 0u;
    CollectStateRW.InterlockedAdd(CS_MISS_COUNT, 1u, missIdx);
    if (missIdx < DC_MaxMisses)
    {
        MissListRW[missIdx] = clusterIndex;
    }
    else
    {
        CollectStateRW.InterlockedAdd(CS_STAT_OVERFLOWS, 1u);
        CollectStateRW.InterlockedAdd(CS_PASS_OVERFLOWS, 1u);
        CollectClustersRW[clusterIndex].vertexOffset = 0u;
        CollectClustersRW[clusterIndex].triangleOffset = 0u;
        if ((DC_PassFlags & DC_PASS_FLAG_SUN) == 0u)
        {
            CollectStatsRW.InterlockedOr(STAT_OVERFLOW_FLAGS * 4u, OVERFLOW_DECODED_CACHE);
        }
    }
}

[numthreads(64, 1, 1)]
void DecodedCacheCollectU4CS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint idx = LinearGroupIndex(gid) * 64u + gi;
    const uint count = CollectStateRW.Load(CS_COLLECT_COUNT);
    if (idx >= count)
    {
        return;
    }
    CollectClusterCommon(SurvivorsU4[idx].y);
}

[numthreads(64, 1, 1)]
void DecodedCacheCollectU2CS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint idx = LinearGroupIndex(gid) * 64u + gi;
    const uint count = CollectStateRW.Load(CS_COLLECT_COUNT);
    if (idx >= count)
    {
        return;
    }
    CollectClusterCommon(SurvivorsU2[idx].y);
}

// ---------------------------------------------------------------------------
// Entry 6: DecodedCacheBuildScanArgsCS
//   u0: CacheStateRW
//   u1: CacheIndirectArgsRW
// ---------------------------------------------------------------------------
RWByteAddressBuffer BuildScanStateRW : register(u0);
RWByteAddressBuffer BuildScanArgsRW  : register(u1);

[numthreads(1, 1, 1)]
void DecodedCacheBuildScanArgsCS()
{
    const uint rawMiss = BuildScanStateRW.Load(CS_MISS_COUNT);
    const uint missCount = min(rawMiss, DC_MaxMisses);
    if (missCount == 0u || DC_UsableSlots == 0u)
    {
        BuildScanArgsRW.Store3(DC_ARGS_SCAN, uint3(0u, 0u, 0u));
        BuildScanArgsRW.Store3(DC_ARGS_PREFIX, uint3(0u, 0u, 0u));
        BuildScanArgsRW.Store3(DC_ARGS_ASSIGN, uint3(0u, 0u, 0u));
        BuildScanArgsRW.Store3(DC_ARGS_DECODE, uint3(0u, 0u, 0u));
        return;
    }
    BuildScanArgsRW.Store3(DC_ARGS_SCAN, uint3((DC_UsableSlots + 63u) >> 6u, 1u, 1u));
    BuildScanArgsRW.Store3(DC_ARGS_PREFIX, uint3(1u, 1u, 1u));
    BuildScanArgsRW.Store3(DC_ARGS_ASSIGN, uint3((missCount + 63u) >> 6u, 1u, 1u));
}

// ---------------------------------------------------------------------------
// Entries 7, 8, 9: 6-Bucket Age-Ordered Clock-LRU Eviction
//   t0: SlotOwnerSRV (uint)
//   t1: SlotLastUsedEpochSRV (uint)
//   u0: CacheStateRW (raw)
//   u1: VictimSlotsRW (uint) [Gather only]
// ---------------------------------------------------------------------------
StructuredBuffer<uint>   SlotOwnerSRV         : register(t0);
StructuredBuffer<uint>   SlotLastUsedEpochSRV : register(t1);
RWByteAddressBuffer      EvictStateRW         : register(u0);
RWStructuredBuffer<uint> VictimSlotsRW        : register(u1);

groupshared uint gBucketCounts[6];

// Returns bucket in [0..5] if evictable, or 0xFFFFFFFFu if pinned in CurrentEpoch.
uint ClassifyVictimSlot(uint slot)
{
    const uint owner = SlotOwnerSRV[slot];
    if (owner == 0xFFFFFFFFu)
    {
        return 0u; // Free slot -> highest priority
    }
    const uint lastEpoch = SlotLastUsedEpochSRV[slot];
    if (lastEpoch == DC_CurrentEpoch)
    {
        return 0xFFFFFFFFu; // Active in current pass -> strictly unevictable
    }
    // Safe unsigned age: CurrentEpoch strictly increases across passes (and wraps reset to 0).
    const uint age = (DC_CurrentEpoch > lastEpoch) ? (DC_CurrentEpoch - lastEpoch) : 1u;
    if (age >= 64u) return 1u;
    if (age >= 16u) return 2u;
    if (age >= 4u)  return 3u;
    if (age >= 2u)  return 4u;
    return 5u;
}

[numthreads(64, 1, 1)]
void DecodedCacheCountVictimsCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gi < 6u)
    {
        gBucketCounts[gi] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint sIdx = gid.x * 64u + gi;
    if (sIdx < DC_UsableSlots)
    {
        const uint bucket = ClassifyVictimSlot(1u + sIdx);
        if (bucket < 6u)
        {
            InterlockedAdd(gBucketCounts[bucket], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi < 6u && gBucketCounts[gi] != 0u)
    {
        EvictStateRW.InterlockedAdd(CS_BUCKET_TOTALS + gi * 4u, gBucketCounts[gi]);
    }
}

[numthreads(1, 1, 1)]
void DecodedCachePrefixVictimsCS()
{
    const uint need = min(EvictStateRW.Load(CS_MISS_COUNT), DC_MaxMisses);
    uint granted = 0u;
    [unroll]
    for (uint b = 0u; b < 6u; ++b)
    {
        const uint avail = EvictStateRW.Load(CS_BUCKET_TOTALS + b * 4u);
        const uint remain = (need > granted) ? (need - granted) : 0u;
        const uint take = min(avail, remain);
        EvictStateRW.Store(CS_BUCKET_BASE + b * 4u, granted);
        EvictStateRW.Store(CS_BUCKET_QUOTA + b * 4u, take);
        EvictStateRW.Store(CS_BUCKET_CURSOR + b * 4u, 0u);
        granted += take;
    }
    EvictStateRW.Store(CS_GRANTED_VICTIMS, granted);
}

[numthreads(64, 1, 1)]
void DecodedCacheGatherVictimsCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint sIdx = gid.x * 64u + gi;
    if (sIdx >= DC_UsableSlots)
    {
        return;
    }
    // Rotating clock offset gives fair intra-bucket victim selection without bias toward slot 1.
    const uint slot = 1u + ((sIdx + DC_ClockOffset) % DC_UsableSlots);
    const uint bucket = ClassifyVictimSlot(slot);
    if (bucket >= 6u)
    {
        return;
    }
    const uint quota = EvictStateRW.Load(CS_BUCKET_QUOTA + bucket * 4u);
    if (quota == 0u)
    {
        return;
    }
    uint pos = 0u;
    EvictStateRW.InterlockedAdd(CS_BUCKET_CURSOR + bucket * 4u, 1u, pos);
    if (pos < quota)
    {
        const uint baseIdx = EvictStateRW.Load(CS_BUCKET_BASE + bucket * 4u);
        VictimSlotsRW[baseIdx + pos] = slot;
    }
}

// ---------------------------------------------------------------------------
// Entry 10: DecodedCacheAssignCS (7 UAVs, 4 SRVs)
//   t0: MissListSRV (uint)
//   t1: VictimSlotsSRV (uint)
//   t2: CompressedClusterMetaSRV (uint2)
//   t3: AssetCanopiesSRV (float4: 2 per asset)
//   u0: ClusterCacheSlotRW (uint)
//   u1: SlotOwnerRW (uint)
//   u2: SlotLastUsedEpochRW (uint)
//   u3: ClustersRW (SnanGpuCluster)
//   u4: DecodeCmdsRW (BitstreamDecodeCmd)
//   u5: CacheStateRW (raw)
//   u6: StatsRW (raw)
// ---------------------------------------------------------------------------
StructuredBuffer<uint>                 MissListSRV              : register(t0);
StructuredBuffer<uint>                 VictimSlotsSRV           : register(t1);
StructuredBuffer<uint2>                CompressedClusterMetaSRV : register(t2);
StructuredBuffer<float4>               AssetCanopiesSRV         : register(t3);
RWStructuredBuffer<uint>               AssignClusterSlotRW      : register(u0);
RWStructuredBuffer<uint>               AssignSlotOwnerRW        : register(u1);
RWStructuredBuffer<uint>               AssignSlotEpochRW        : register(u2);
RWStructuredBuffer<SnanGpuCluster>     AssignClustersRW         : register(u3);
RWStructuredBuffer<BitstreamDecodeCmd> AssignDecodeCmdsRW       : register(u4);
RWByteAddressBuffer                    AssignStateRW            : register(u5);
RWByteAddressBuffer                    AssignStatsRW            : register(u6);

[numthreads(64, 1, 1)]
void DecodedCacheAssignCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint m = gid.x * 64u + gi;
    const uint missCount = min(AssignStateRW.Load(CS_MISS_COUNT), DC_MaxMisses);
    if (m >= missCount)
    {
        return;
    }

    const uint clusterIndex = MissListSRV[m];
    if (clusterIndex >= DC_TotalClusters)
    {
        return;
    }

    const uint granted = AssignStateRW.Load(CS_GRANTED_VICTIMS);
    if (m >= granted)
    {
        // Cache overflow: point cluster at permanently zeroed sentinel slot 0 (fail-closed).
        AssignStateRW.InterlockedAdd(CS_STAT_OVERFLOWS, 1u);
        AssignStateRW.InterlockedAdd(CS_PASS_OVERFLOWS, 1u);
        AssignClustersRW[clusterIndex].vertexOffset = 0u;
        AssignClustersRW[clusterIndex].triangleOffset = 0u;
        if ((DC_PassFlags & DC_PASS_FLAG_SUN) == 0u)
        {
            AssignStatsRW.InterlockedOr(STAT_OVERFLOW_FLAGS * 4u, OVERFLOW_DECODED_CACHE);
        }
        return;
    }

    const uint2 meta = CompressedClusterMetaSRV[clusterIndex];
    const uint srcWordOffset = meta.x;
    const uint wordCount = meta.y & 0xFFFu;
    const uint assetIndex = meta.y >> 12u;
    if (srcWordOffset == 0xFFFFFFFFu || wordCount < BITSTREAM_FIXED_HEADER_WORDS)
    {
        // Defensive guard: missing Tier-1 compressed record fails closed to sentinel slot 0.
        AssignStateRW.InterlockedAdd(CS_STAT_OVERFLOWS, 1u);
        AssignStateRW.InterlockedAdd(CS_PASS_OVERFLOWS, 1u);
        AssignClustersRW[clusterIndex].vertexOffset = 0u;
        AssignClustersRW[clusterIndex].triangleOffset = 0u;
        if ((DC_PassFlags & DC_PASS_FLAG_SUN) == 0u)
        {
            AssignStatsRW.InterlockedOr(STAT_OVERFLOW_FLAGS * 4u, OVERFLOW_DECODED_CACHE);
        }
        return;
    }

    const uint slot = VictimSlotsSRV[m];
    if (slot == 0u || slot > DC_UsableSlots)
    {
        return;
    }

    // Evict previous owner (strictly disjoint from all missed clusters in this pass).
    const uint oldOwner = AssignSlotOwnerRW[slot];
    if (oldOwner != 0xFFFFFFFFu && oldOwner < DC_TotalClusters)
    {
        AssignClusterSlotRW[oldOwner] = 0u;
        AssignClustersRW[oldOwner].vertexOffset = 0u;
        AssignClustersRW[oldOwner].triangleOffset = 0u;
        AssignStateRW.InterlockedAdd(CS_STAT_EVICTIONS, 1u);
    }
    else
    {
        AssignStateRW.InterlockedAdd(CS_STAT_SLOTS_USED, 1u);
    }

    AssignSlotOwnerRW[slot] = clusterIndex;
    AssignSlotEpochRW[slot] = DC_CurrentEpoch;
    AssignClusterSlotRW[clusterIndex] = slot;

    uint cmdIdx = 0u;
    AssignStateRW.InterlockedAdd(CS_DECODE_CMD_COUNT, 1u, cmdIdx);
    if (cmdIdx < DC_MaxMisses)
    {
        BitstreamDecodeCmd cmd;
        cmd.dst = uint4(clusterIndex, slot * DC_SlotVertices, slot * DC_SlotTriangles, srcWordOffset);
        cmd.limits = uint4(srcWordOffset + wordCount, DC_TotalPoolVertices, DC_TotalPoolTriangles, DECODE_FLAG_PATCH_CLUSTER);
        uint canopyCount = 0u, canopyStride = 0u;
        AssetCanopiesSRV.GetDimensions(canopyCount, canopyStride);
        if (assetIndex * 2u + 1u < canopyCount)
        {
            cmd.canopyCenterDensity = AssetCanopiesSRV[assetIndex * 2u + 0u];
            cmd.canopyInverse = AssetCanopiesSRV[assetIndex * 2u + 1u];
        }
        else
        {
            cmd.canopyCenterDensity = float4(0.0f, 0.0f, 0.0f, 0.0f);
            cmd.canopyInverse = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        AssignDecodeCmdsRW[cmdIdx] = cmd;
    }
}

// ---------------------------------------------------------------------------
// Entry 11: DecodedCacheBuildDecodeArgsCS
//   u0: CacheStateRW
//   u1: CacheIndirectArgsRW
//   u2: SunArgsRW (m_indirectArgs, touched ONLY when DC_PASS_FLAG_SUN is set and overflow > 0)
// ---------------------------------------------------------------------------
RWByteAddressBuffer BuildDecodeStateRW   : register(u0);
RWByteAddressBuffer BuildDecodeArgsRW    : register(u1);
RWByteAddressBuffer BuildDecodeSunArgsRW : register(u2);

[numthreads(1, 1, 1)]
void DecodedCacheBuildDecodeArgsCS()
{
    const uint cmdCount = min(BuildDecodeStateRW.Load(CS_DECODE_CMD_COUNT), DC_MaxMisses);
    const bool sunOverflow = ((DC_PassFlags & DC_PASS_FLAG_SUN) != 0u) &&
                             (BuildDecodeStateRW.Load(CS_PASS_OVERFLOWS) > 0u);
    if (sunOverflow)
    {
        // Fail-closed sun overflow: zero draw/emit args (DistantSun.hlsl:120-121 clear-map contract),
        // while STILL decoding granted commands below so ClusterCacheSlot remains coherent for main passes!
        if ((DC_PassFlags & DC_PASS_FLAG_SUN_DAG) != 0u)
        {
            // Zero opaque + alpha DrawIndexedInstancedIndirect args [0, 40) + emit dispatch [48, 60), set overflow flag [68].
            BuildDecodeSunArgsRW.Store4(0u, uint4(0u, 0u, 0u, 0u));
            BuildDecodeSunArgsRW.Store4(16u, uint4(0u, 0u, 0u, 0u));
            BuildDecodeSunArgsRW.Store2(32u, uint2(0u, 0u));
            BuildDecodeSunArgsRW.Store3(48u, uint3(0u, 0u, 0u));
            BuildDecodeSunArgsRW.Store(68u, 1u);
        }
        else
        {
            // Zero legacy DrawInstancedIndirect args [0, 16) and set overflow flag [20].
            BuildDecodeSunArgsRW.Store4(0u, uint4(0u, 0u, 0u, 0u));
            BuildDecodeSunArgsRW.Store(20u, 1u);
        }
    }

    if (cmdCount == 0u)
    {
        BuildDecodeArgsRW.Store3(DC_ARGS_DECODE, uint3(0u, 0u, 0u));
    }
    else
    {
        BuildDecodeArgsRW.Store3(DC_ARGS_DECODE, uint3(cmdCount, 1u, 1u));
    }
}
