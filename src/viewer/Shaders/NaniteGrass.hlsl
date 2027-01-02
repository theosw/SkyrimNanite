// SkyrimNanite - GPU distant grass (cs_5_0 / vs_5_0 / ps_5_0), Stage 2e-B.
//
// Source data: the cooked NGIO grass cache (.sgrs). The CPU keeps all placement boxes within GrassMaxDistance
// of any camera position in the current cell and uploads only when the camera enters a new cell:
//   GrassInstances[i]  window instances (float3 world position + packed mesh / yaw / scale / brightness)
//   GrassDescriptors[c] uint4(firstInstance, count <= 64, ActiveCellMask bit index, packed cell sphere) per cull workgroup
//
// CSGrassCull  1 thread per window instance:
//   1. Skip loaded cells unless a calibrated native fade endpoint leaves a gap there.
//   2. distance: dist >= GrassMaxDistance is culled. Fade smoothly over the outer tenth.
//   3. frustum sphere test, then (optional) the current frame's Hi-Z pyramid
//   4. survivors append an index to each selected topology (two only during an SLOD transition). On oversized
//      windows or unsupported meshes, append ceil(triangles / 32) packed chunk records instead.
// CSGrassArgs  finishes indexed draw records or a single fallback draw.
// CSGrassCardArgs / CSGrassCardScatter  when SLOD fits the object scratch buffer,
//   prefix-sum visible counts and emit tied cards in placement order.
// VSIndexedGrass/VSGrass/PSGrass  rasterize into the Reverse-Z distant targets (double-sided, alpha
//   tested against the BC3 diffuse atlas slice, lit with Skyrim's sun / ambient / fog like every Nanite pixel).
//
// Compile-time define: GRASS_GBUFFER = 1 -> SV_Target1 world normal (external distant G-buffer).

#include "NaniteCommon.hlsli"

#ifndef GRASS_GBUFFER
#define GRASS_GBUFFER 0
#endif
// 1 -> surface data only, lit later by the installed renderer's own grass shader.
#ifndef GRASS_MATERIAL
#define GRASS_MATERIAL 0
#endif
#ifndef GRASS_STATS
#define GRASS_STATS 1
#endif

#define GRASS_CHUNK_TRIS 32
#define GRASS_CHUNK_VERTS (GRASS_CHUNK_TRIS * 3)

#define GRASS_STAT_TESTED        0
#define GRASS_STAT_ACTIVE_CELL   4
#define GRASS_STAT_DISTANCE      8
#define GRASS_STAT_FRUSTUM       12
#define GRASS_STAT_HIZ           16
#define GRASS_STAT_VISIBLE       20
#define GRASS_STAT_CHUNKS        24
#define GRASS_STAT_OVERFLOW      28

struct GrassInstance        // 16 bytes, SgrsGrassInstance
{
    float3 pos;
    uint   packed;          // 0..7 mesh, 8..15 yaw, 16..23 scale, 24..31 brightness
};

struct GrassMesh            // 52 bytes, GrassMeshGpu
{
    // The indexed source VS needs just these first three words.
    uint  vertexOffset;
    uint  diffuseSlice;
    float alphaThreshold;
    uint  indexOffset;
    uint  triangleCount;
    float boundingRadius;
    uint  chunkCount;
    uint  topology;         // low half the source draw, high half the thinned draw or zero
    uint  lodSlice; // bytes: slice + 1, alpha drops to mips 2 and 3, zero
    float lodRadius;
    float lodZCenter;
    float lodHalfHeight;
    uint  materialFlags; // kSgrsMesh*
};

struct GrassVertex          // 28 bytes, SgrsGrassVertex
{
    float3 pos;
    uint   uvHalf;
    uint   color;           // painted RGB, height within the clump
    uint   normal;          // octahedral snorm16x2
    uint   clump;           // octahedral snorm16x2
};

cbuffer GrassCB : register(b3)
{
    float GrassMaxDistance;
    float GrassFadeStart;
    float GrassNativeLimit;
    uint  GrassWorkgroupCount;
    uint  GrassChunkCapacity;
    uint  GrassHiZValid;  // bit 0 valid, 1 yaw bounds, 2 pixel centers, 3 SLOD, 4 heights, 5 ordered SLOD
    uint  GrassMeshCount;
    uint  GrassTopologyCount;
    float4 GrassPixelToNdc;
    float  GrassFullDistance; // 0 keeps every plant at any distance
    float  GrassThinPixels;   // plants with a smaller radius on screen use the thinned draw
    uint   GrassLeavingCount;
    uint   GrassMipBiasIndex;
    uint4  GrassLeaving[8];   // cell << 16 | share of its plants still drawn
    float  GrassBrightnessScale;
    float  GrassSaturationScale;
};

// Optional SKSE NativeGrassBuffer. The viewer, replay, photo comparisons and
// strict mode leave this slot empty. They continue to use GrassCB alone.
cbuffer NativeGrassCB : register(b13)
{
    float NativeGrassEnd;
    float NativeGrassRange;
    uint NativeGrassTag;
    uint NativeGrassAuto;
};

uint  GrassMeshIndex(uint packed)   { return packed & 0xFF; }
float GrassYaw(uint packed)         { return (float)((packed >> 8) & 0xFF) * (6.28318530718f / 255.0f); }
float GrassScale(uint packed)       { return 0.25f + (float)((packed >> 16) & 0xFF) * (2.0f / 255.0f); }
float GrassBrightness(uint packed)  { return (float)(packed >> 24) * (1.5f / 255.0f); }
float GrassFade(float dist)
{
    const float start = lerp(GrassFadeStart, GrassMaxDistance, 2.0f / 3.0f);
    // Keep the outer blades upright longer without changing either end
    // of the fade. Culling and both vertex paths use the same height.
    const float t = saturate((dist - start) / max(1.0e-6f, GrassMaxDistance - start));
    return 1.0f - smoothstep(0.0f, 1.0f, t * t);
}

// ---------------------------------------------------------------------------------------------------------------
// Cull
// ---------------------------------------------------------------------------------------------------------------
StructuredBuffer<GrassInstance> GrassInstances : register(t0);
StructuredBuffer<GrassMesh>     GrassMeshes    : register(t1);
StructuredBuffer<uint4>         GrassDescriptors : register(t2);
struct GrassYawBounds { float3 lo; float3 hi; };
StructuredBuffer<GrassYawBounds> GrassBounds   : register(t3);
StructuredBuffer<uint>          CellMask       : register(t7);
Texture2D<float>                HiZ            : register(t8);
RWStructuredBuffer<uint>        VisibleGrass   : register(u0);
RWByteAddressBuffer             GrassStats     : register(u1);
RWByteAddressBuffer             GrassArgs      : register(u2);
RWStructuredBuffer<uint2>       CardQueue      : register(u3);

void CountGrass(uint offset, uint count)
{
#if !GRASS_STATS
    // Keep the overflow diagnostics alongside the fallback's allocator.
    if (GrassTopologyCount != 0) return;
#endif
    GrassStats.InterlockedAdd(offset, count);
}

float GrassCardAngle(float2 position)
{
    const float2 toEye = CameraPos.xy - position;
    const float halfAngle = atan(toEye.y / max(0.001f, abs(toEye.x)));
    return toEye.x >= 0 ? halfAngle : 3.14159265f - halfAngle;
}

bool GrassHiZOccluded(float4 xs, float4 ys, float2 zs)
{
    const bool reverseZ = ReverseZ != 0;
    float2 ndcMin = float2(1e30f, 1e30f);
    float2 ndcMax = float2(-1e30f, -1e30f);
    float zClosest = reverseZ ? 0.0f : 1.0f;
    [unroll]
    for (uint i = 0; i < 8; ++i)
    {
        const float3 p = float3(xs[i & 3], ys[i & 3], zs[i >> 2]);
        const float4 clip = mul(float4(p, 1.0f), ViewProj);
        if (clip.w <= 1e-4f)
        {
            return false;   // straddles the camera plane: cannot be tested conservatively
        }
        const float3 ndc = clip.xyz / clip.w;
        ndcMin = min(ndcMin, ndc.xy);
        ndcMax = max(ndcMax, ndc.xy);
        zClosest = reverseZ ? max(zClosest, ndc.z) : min(zClosest, ndc.z);
    }
    if (reverseZ ? (zClosest > 1.0f) : (zClosest < 0.0f))
    {
        return false;
    }
    const float2 size = float2(ScreenWidth, ScreenHeight);
    const float2 uvMin = float2(ndcMin.x, -ndcMax.y) * 0.5f + 0.5f;
    const float2 uvMax = float2(ndcMax.x, -ndcMin.y) * 0.5f + 0.5f;
    // A 1x pixel is covered only at its center. Keep 0.05 px extra for subpixel snapping.
    // Use full pixel edges for any other target or viewport.
    const float inset = (GrassHiZValid & 4u) ? 0.45f : 0.0f;
    const uint2 pMin = (uint2)clamp(floor(uvMin * size + inset), 0.0f, size - 1.0f);
    const uint2 pMax = (uint2)clamp(floor(uvMax * size - inset), 0.0f, size - 1.0f);
    return HiddenByHiZ(HiZ, pMin, pMax, zClosest);
}

// The transition is driven by projected diameter, not by placement density. More
// geometry is retained when looking down onto the tuft. Near vertical, cards
// would become edge-on, so use the source mesh throughout.
uint FarWeight(GrassInstance inst, GrassMesh mesh, float distance)
{
    const float invDistance = rcp(max(1.0f, distance));
    const float elevation = abs(CameraPos.z - inst.pos.z) * invDistance;
    const float diameter = mesh.lodRadius * GrassScale(inst.packed) * ScreenHeight * ProjY * invDistance;
    const float limit = lerp(17.70f, 8.65f, smoothstep(0.27f, 0.43f, elevation));
    const float farWeight = (1.0f - smoothstep(limit - 0.45f, limit + 0.45f, diameter))
                         * (1.0f - smoothstep(0.55f, 0.8f, elevation));
    return uint(round(255.0f * farWeight));
}

void AppendGrass(uint topology, uint record)
{
    uint base;
    const uint4 draw = GrassDescriptors[GrassWorkgroupCount + topology];
    GrassArgs.InterlockedAdd(20 * topology + 4, 1, base);
    VisibleGrass[draw.x + base * draw.y] = record; // draw.y is 1, or -1 for a thinned draw
}

[numthreads(64, 1, 1)]
void CSGrassCull(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint group = LinearGroupIndex(gid);
    if (group >= GrassWorkgroupCount)
    {
        return;
    }
    const uint4 work = GrassDescriptors[group];
    if (gi == 0) CountGrass(GRASS_STAT_TESTED, work.y);
    const uint cellBit = work.z;
    const uint cellWord = cellBit == NANITE_INVALID_CELL ? 0u : cellBit >> 5;
    const bool loaded = cellBit != NANITE_INVALID_CELL && ((CellMask[cellWord] >> (cellBit & 31)) & 1) == 0;
    const bool live = NativeGrassTag == 0x534E4752u;
    const float end = live ? NativeGrassEnd : GrassNativeLimit;
    const float range = live ? NativeGrassRange : 0.0f;
    if (loaded && end <= 0.0f)
    {
        if (gi == 0) CountGrass(GRASS_STAT_ACTIVE_CELL, work.y);
        return;
    }
#if !GRASS_STATS
    // The fourth word is zero outside the cell mask or packed range.
    // Keep all original predicates for counters and the chunk allocator.
    [branch] if (GrassTopologyCount != 0u && work.w != 0u)
    {
        const float3 center = float3((float2(cellBit & 255u, cellBit >> 8u) - 127.5f) * 4096.0f,
                                     float(work.w >> 16u) * 4.0f - 65536.0f);
        const float radius = float(work.w & 65535u);
        const float d = length(CameraPos - center);
        // A high alpha threshold can end coverage as early as the fade start.
        [branch] if (d > GrassMaxDistance + radius || (loaded && d + radius < end - range)
                     || !SphereInFrustum(center, radius))
            return;
    }
#endif
    if (gi >= work.y) return;
    // The game's finished grass takes over plant by plant. Neighbours go at different times.
    float leaving = 1.0f;
    for (uint cell = 0u; cell < GrassLeavingCount; ++cell)
    {
        const uint packed = GrassLeaving[cell >> 2u][cell & 3u];
        if (packed >> 16u == cellBit) leaving = float(packed & 0xffffu) * (1.0f / 65535.0f);
    }
    const uint idx = work.x + gi;
    const GrassInstance inst = GrassInstances[idx];
    const bool handedOff = leaving < 1.0f && frac(dot(floor(inst.pos.xy), float2(0.754877f, 0.569840f))) >= leaving;
    if (handedOff && end <= 0.0f)
    {
        CountGrass(GRASS_STAT_ACTIVE_CELL, 1);
        return;
    }
    const uint meshIndex = GrassMeshIndex(inst.packed);
    if (meshIndex >= GrassMeshCount)
    {
        return;
    }
    const GrassMesh mesh = GrassMeshes[meshIndex];
    const float dist = length(inst.pos - CameraPos);
    // A transitioning cell is still visible in CellMask. Only thin the roots
    // Skyrim can take over, or the far ones vanish and pop back one second later.
    [branch] if (loaded || handedOff)
    {
        // Native fade can use the length of projected xyz, even at the
        // edges of an ultrawide display. Require both distances to clear
        // the calibrated endpoint. Bound the projected footprint with the
        // Frobenius norm and keep an extra margin for wind displacement.
        const float3 x = ViewProj._m00_m10_m20;
        const float3 y = ViewProj._m01_m11_m21;
        // The private depth target uses reverse Z. Native distance is
        // evaluated before the depth reversal, in ordinary clip space.
        const float3 z = ReverseZ != 0u ? ViewProj._m03_m13_m23 - ViewProj._m02_m12_m22 : ViewProj._m02_m12_m22;
        const float projection = sqrt(dot(x, x) + dot(y, y) + dot(z, z));
        const float radius = mesh.boundingRadius * GrassScale(inst.packed) + 32.0f;
        const float4 clip = mul(float4(inst.pos, 1.0f), ViewProj);
        const float3 nativeClip = float3(clip.xy, ReverseZ != 0u ? clip.w - clip.z : clip.z);
        const float nearest = min(dist - radius, length(nativeClip) - projection * radius);
        // Fade in by root with a stable, grid-free rank while the player approaches
        // the boundary. A streaming slot or a draw index can be recycled.
        uint rh = uint(int(floor(inst.pos.x))) * 73856093u ^ uint(int(floor(inst.pos.y))) * 19349663u;
        rh = (rh ^ (rh >> 16u)) * 0x45d9f3bu;
        const float rank = float((rh ^ (rh >> 16u)) & 0xffffu) * (1.0f / 65536.0f);
        // Skyrim multiplies texture alpha by (1 - saturate((length(clip.xyz)
        // - start) / range)) and a separate per-instance fade. Mip-filtered grass
        // blades visually thin out well before tex.a == 1.0 clips at hardLimit, so
        // auto mode smoothly cross-fades across [start, fadeEnd] instead of leaving
        // a bare ring followed by a sharp 512-unit wall. Manual limits (range == 0)
        // retain their exact cutoff + 512-unit ramp.
        const float hardLimit = end - range * saturate(mesh.alphaThreshold);
        const bool autoCrossFade = live && NativeGrassAuto != 0u && range > 0.0f;
        bool culledByNative = false;
        if (live && NativeGrassAuto != 0u && mesh.alphaThreshold <= 0.0f)
        {
            // A zero alpha reference can pass even with a fully faded vertex.
            culledByNative = true;
        }
        else if (autoCrossFade)
        {
            const float fadeStart = max(end - range, 0.0f);
            const float fadeSpan = max(hardLimit - fadeStart, 0.0f);
            const float fadeEnd = max(fadeStart + 0.65f * fadeSpan, fadeStart + 512.0f);
            culledByNative = smoothstep(fadeStart, fadeEnd, nearest) <= rank;
        }
        else
        {
            culledByNative = nearest <= hardLimit + 512.0f * rank;
        }
        if (culledByNative)
        {
            CountGrass(GRASS_STAT_ACTIVE_CELL, 1);
            return;
        }
    }
    if (dist >= GrassMaxDistance)
    {
        CountGrass(GRASS_STAT_DISTANCE, 1);
        return;
    }
    // Every plant up to the full distance, a third of them from 1.5 times that. The choice depends
    // on the root alone, so a plant never flickers and never depends on its streaming slot.
    [branch] if (GrassFullDistance > 0.0f && dist > GrassFullDistance)
    {
        uint h = uint(int(floor(inst.pos.x))) * 73856093u ^ uint(int(floor(inst.pos.y))) * 19349663u;
        h = (h ^ (h >> 16u)) * 0x45d9f3bu;
        const float keep = lerp(1.0f, 1.0f / 3.0f, saturate(2.0f * (dist / GrassFullDistance - 1.0f)));
        if (float((h ^ (h >> 16u)) & 0xffffu) * (1.0f / 65536.0f) >= keep)
        {
            CountGrass(GRASS_STAT_DISTANCE, 1);
            return;
        }
    }
    const bool lod = (GrassHiZValid & 8u) != 0;
    const uint weight = lod && mesh.lodSlice != 0u ? FarWeight(inst, mesh, dist) : 0u;
    // The last draw is the SLOD topology while the LOD bit is set. Read its
    // actual index count, as VSGrassLod does. The two planes lie at +/-0.295.
    // sqrt(.84^2 + .295^2) < .891 and sqrt(.84^2 + (2/3)^2) < 1.073.
    bool dual = false;
    [branch] if (lod)
        dual = GrassDescriptors[GrassWorkgroupCount + GrassTopologyCount - 1u].z == 12u;
    const float cardXY = (dual ? 0.90f : 1.08f) * mesh.lodRadius;
    const float cardZ = abs(mesh.lodZCenter) + mesh.lodHalfHeight;
    const float cardRadius = weight ? length(float2(cardXY, cardZ)) : 0.0f;
    // Few plants past the loaded cells are more than some pixels tall. Those get the thinned draw. Spread
    // the switch over a tenth of the size, by root, so a field never changes at one line.
    const float pixels = mesh.boundingRadius * GrassScale(inst.packed) * ScreenHeight * ProjY * 0.5f / max(dist, 1.0f);
    const bool thin = (mesh.topology >> 16) != 0u &&
        pixels * (0.95f + 0.1f * frac(dot(floor(inst.pos.xy), float2(0.754877f, 0.569840f)))) < GrassThinPixels;
    const float spread = thin ? 1.5f : 1.0f; // kThinGrassSpread
    const float radius = max(mesh.boundingRadius * spread, cardRadius) * GrassScale(inst.packed);
    if (!SphereInFrustum(inst.pos, radius))
    {
        CountGrass(GRASS_STAT_FRUSTUM, 1);
        return;
    }
    float3 lo = inst.pos - radius;
    float3 hi = inst.pos + radius;
    if ((GrassHiZValid & 2u) != 0)
    {
        const float scale = GrassScale(inst.packed);
        const float3 extentScale = float3(scale, scale, scale * GrassFade(dist));
        const float3 margin = max(0.03125f, abs(inst.pos) * 4.8e-7f + radius * 1e-5f);
        // The source mesh contributes only for weights < 255. Retain the
        // union during cross-fades and the source alone at weight zero.
        float3 extents = float3(cardXY, cardXY, mesh.lodHalfHeight);
        const float3 center = float3(0, 0, mesh.lodZCenter);
        float3 low = center - extents, high = center + extents;
        [branch] if (weight < 255u)
        {
            const GrassYawBounds bounds = GrassBounds[meshIndex * 256u + ((inst.packed >> 8) & 255u)];
            low = weight ? min(low, bounds.lo) : bounds.lo;
            high = weight ? max(high, bounds.hi) : bounds.hi;
        }
        lo = inst.pos + low * extentScale - margin;
        hi = inst.pos + high * extentScale + margin;
    }
    float4 xs = float4(lo.x, hi.x, lo.x, hi.x);
    float4 ys = float4(lo.y, lo.y, hi.y, hi.y);
    float2 zs = float2(lo.z, hi.z);
    [branch] if (weight == 255u && (GrassHiZValid & 1u))
    {
        // The four horizontal support corners of the card stack, swept
        // between the faded bottom and top, contain all rendered planes.
        float s, c;
        sincos(GrassCardAngle(inst.pos.xy), s, c);
        const float r = GrassScale(inst.packed) * mesh.lodRadius;
        const float pad = max(0.0625f, max(abs(inst.pos.x), abs(inst.pos.y)) * 1e-6f + r * 0.01f);
        const float4 depth = float4(-1, -1, 1, 1) * ((dual ? 0.295f : 2.0f / 3.0f) * r + pad);
        const float4 side = float4(-1, 1, -1, 1) * (0.84f * r + pad);
        xs = inst.pos.x + c * depth - s * side;
        ys = inst.pos.y + s * depth + c * side;
    }
    if ((GrassHiZValid & 1u) != 0 && GrassHiZOccluded(xs, ys, zs))
    {
        CountGrass(GRASS_STAT_HIZ, 1);
        return;
    }
    CountGrass(GRASS_STAT_VISIBLE, 1);
    const uint chunks = mesh.chunkCount;
    uint base;
    if (GrassTopologyCount != 0)
    {
        // When LOD is active the spare high byte holds a shared transition
        // weight. Otherwise keep the independent mesh fetch of the original VS.
        const uint record = idx | ((lod ? weight : meshIndex) << 24);
        if (weight < 255u)
            AppendGrass(thin ? mesh.topology >> 16 : mesh.topology & 0xffffu, record);
        if (weight > 0u)
        {
            [branch] if ((GrassHiZValid & 32u) != 0u)
            {
                // Descriptor order is stable even when cached cells move
                // to other physical slots. Each key emits at most one card.
                const uint key = group * 64u + gi;
                uint slot;
                GrassArgs.InterlockedAdd(20u * GrassTopologyCount + 4u * (key >> 8), 1u, slot);
                CardQueue[(key & ~255u) + slot] = uint2(record, key & 255u);
            }
            else AppendGrass(GrassTopologyCount - 1u, record);
        }
        const uint emitted = (weight < 255u ? chunks : 0u) + (weight > 0u ? 1u : 0u);
        CountGrass(GRASS_STAT_CHUNKS, emitted);
        return;
    }
    GrassStats.InterlockedAdd(GRASS_STAT_CHUNKS, chunks, base);
    for (uint k = 0; k < chunks; ++k)
    {
        if (base + k >= GrassChunkCapacity)
        {
            GrassStats.InterlockedOr(GRASS_STAT_OVERFLOW, 1);
            break;
        }
        VisibleGrass[base + k] = (idx << 8) | k;
    }
}

[numthreads(64, 1, 1)]
void CSGrassArgs(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < GrassTopologyCount)
    {
        const uint4 draw = GrassDescriptors[GrassWorkgroupCount + tid.x];
        GrassArgs.Store(20 * tid.x, draw.z);
        GrassArgs.Store(20 * tid.x + 8, draw.w);
    }
    else if (GrassTopologyCount == 0 && tid.x == 0)
    {
        const uint chunks = min(GrassStats.Load(GRASS_STAT_CHUNKS), GrassChunkCapacity);
        GrassArgs.Store4(0, uint4(GRASS_CHUNK_VERTS, chunks, 0, 0));
    }
}

#ifdef GRASS_CARD_COMPACTION
// Coincident roots with different colours can produce identical card geometry.
// InterlockedAdd alone arbitrarily changes which colour wins the depth test.
// Process at most 16,384 tiles in a single group. Each lane owns a contiguous
// span, so no other lane can overwrite a count before its final read.
groupshared uint CardSums[512];

[numthreads(512, 1, 1)]
void CSGrassCardArgs(uint gi : SV_GroupIndex)
{
    if (gi < GrassTopologyCount)
    {
        const uint4 draw = GrassDescriptors[GrassWorkgroupCount + gi];
        GrassArgs.Store(20u * gi, draw.z);
        GrassArgs.Store(20u * gi + 8u, draw.w);
    }
    const uint tiles = (GrassWorkgroupCount + 3u) / 4u;
    const uint span = (tiles + 511u) / 512u;
    const uint start = span * gi;
    const uint end = min(start + span, tiles);
    const uint table = 20u * GrassTopologyCount;
    uint sum = 0u;
    for (uint i = start; i < end; ++i)
        sum += GrassArgs.Load(table + i * 4u);
    CardSums[gi] = sum;
    [unroll] for (uint step = 1u; step < 512u; step <<= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        const uint carry = gi >= step ? CardSums[(gi - step) & 511u] : 0u;
        GroupMemoryBarrierWithGroupSync();
        CardSums[gi] += carry;
    }
    uint offset = CardSums[gi] - sum;
    for (uint j = start; j < end; ++j)
    {
        const uint count = GrassArgs.Load(table + j * 4u);
        GrassArgs.Store(table + j * 4u, offset);
        offset += count;
    }
    if (gi == 511u)
    {
        GrassArgs.Store(table + tiles * 4u, offset);
        GrassArgs.Store(table - 20u + 4u, offset);
    }
}

groupshared uint CardMask[8];

[numthreads(256, 1, 1)]
void CSGrassCardScatter(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint2 extent = GrassArgs.Load2(20u * GrassTopologyCount + gid.x * 4u);
    const uint n = extent.y - extent.x;
    if (gi < 8u) CardMask[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint2 item = 0;
    if (gi < n)
    {
        item = CardQueue[gid.x * 256u + gi];
        InterlockedOr(CardMask[item.y >> 5], 1u << (item.y & 31u));
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi >= n) return;
    const uint word = item.y >> 5;
    uint rank = countbits(CardMask[word] & ((1u << (item.y & 31u)) - 1u));
    [unroll] for (uint i = 0u; i < 7u; ++i)
        rank += i < word ? countbits(CardMask[i]) : 0u;
    const uint base = GrassDescriptors[GrassWorkgroupCount + GrassTopologyCount - 1u].x;
    VisibleGrass[base + extent.x + rank] = item.x;
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Draw
// ---------------------------------------------------------------------------------------------------------------
StructuredBuffer<GrassVertex>   GrassVertices   : register(t3);
StructuredBuffer<uint>          GrassIndices    : register(t4);
StructuredBuffer<uint>          VisibleGrassSrv : register(t5);
#include "NaniteDiffuse.hlsli"

struct GrassVSOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint2 mat : TEXCOORD1;   // slice + packed instance brightness, asuint(alphaThreshold)
    float4 color : TEXCOORD2;                // painted color, linear unless GRASS_MATERIAL
#if GRASS_MATERIAL
    float3 normal : TEXCOORD3;
    float3 clump : TEXCOORD4;
#endif
    nointerpolation uint flags : TEXCOORD5;  // kSgrsMesh*
};

GrassVSOut TransformGrassVertex(GrassInstance inst, GrassMesh mesh, uint index)
{
    GrassVSOut o;
    const GrassVertex v = GrassVertices[mesh.vertexOffset + index];

    float s, c;
    sincos(GrassYaw(inst.packed), s, c);
    float3 local = v.pos * GrassScale(inst.packed);
    // Apply the same outer fade as the culler and the distant cards.
    local.z *= GrassFade(length(inst.pos - CameraPos));
    const float3 worldPos = inst.pos + float3(c * local.x - s * local.y, s * local.x + c * local.y, local.z);
    o.position = mul(float4(worldPos, 1.0f), ViewProj);
    o.uv = UnpackHalf2(v.uvHalf);
    // When a complex grass sheet is shared with a world object, diffuse.satl keeps full height;
    // SampleGrass also guards the filter footprint at the actual pixel mip.
    if ((mesh.materialFlags & 4u) != 0u)
        o.uv.y = clamp(o.uv.y * 0.5f, 0.004f, 0.496f);
    o.mat = uint2(mesh.diffuseSlice | (inst.packed & 0xff000000u), asuint(mesh.alphaThreshold));
    o.color = UnpackRgba8(v.color);
#if !GRASS_MATERIAL
    o.color.rgb = pow(max(o.color.rgb, 0.0f), 2.2f);
#else
    const float3 n = DecodeOctahedralSnorm16(v.normal), up = DecodeOctahedralSnorm16(v.clump);
    o.normal = float3(c * n.x - s * n.y, s * n.x + c * n.y, n.z);
    o.clump = float3(c * up.x - s * up.y, s * up.x + c * up.y, up.z);
#endif
    o.flags = mesh.materialFlags;
    return o;
}

GrassVSOut VSIndexedGrass(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    // Encoded at upload. Instance IDs start at zero in every draw.
    const uint4 draw = GrassDescriptors[GrassWorkgroupCount + (vertexId >> 23)];
    const uint rec = VisibleGrassSrv[draw.x + instanceId * draw.y];
    const GrassInstance inst = GrassInstances[rec & 0xffffffu];
    const bool lod = (GrassHiZValid & 8u) != 0;
    const uint meshIndex = lod ? GrassMeshIndex(inst.packed) : (rec >> 24);
    GrassVSOut o = TransformGrassVertex(inst, GrassMeshes[meshIndex], vertexId & 0x7fffffu);
    if (lod) o.mat.x |= (rec >> 24) << 16;
    return o;
}

GrassVSOut VSGrass(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    const uint rec = VisibleGrassSrv[instanceId];
    const GrassInstance inst = GrassInstances[rec >> 8];
    const GrassMesh mesh = GrassMeshes[GrassMeshIndex(inst.packed)];
    const uint tri = (rec & 0xFF) * GRASS_CHUNK_TRIS + vertexId / 3;
    if (tri >= mesh.triangleCount)
        return (GrassVSOut)0;    // clipped degenerate triangle
    const uint corner = vertexId - (vertexId / 3) * 3;
    return TransformGrassVertex(inst, mesh, GrassIndices[mesh.indexOffset + tri * 3 + corner]);
}

// Recover the camera-relative position from perspective clip X/Y/W after alpha testing.
// Keep the actual viewport, jitter and projection axes. No assumption of a centered camera
// or symmetric frustum. This avoids exporting world XYZ for millions of tiny triangles.
float3 GrassPixelOffset(float4 pixel)
{
    const float2 ndc = pixel.xy * GrassPixelToNdc.xy + GrassPixelToNdc.zw;
    const float3 delta = float3(ndc, 1.0f) * pixel.w - mul(float4(CameraPos, 1.0f), ViewProj).xyw;
    const float3 x = ViewProj._m00_m10_m20;
    const float3 y = ViewProj._m01_m11_m21;
    const float3 w = ViewProj._m03_m13_m23;
    const float3 cx = cross(y, w), cy = cross(w, x), cw = cross(x, y);
    const float det = dot(x, cx);
    // The whole draw uses one projection. Do not evaluate both inverses.
    float3 offset = 0.0f;
    [branch] if (abs(det) > 1e-12f)
        offset = (delta.x * cx + delta.y * cy + delta.z * cw) / det;
    else
    {
        // Orthographic views have constant W. Use clip Z as the third axis.
        const float3 z = ViewProj._m02_m12_m22;
        const float dz = pixel.z * pixel.w - mul(float4(CameraPos, 1.0f), ViewProj).z;
        const float dzDet = dot(z, cw);
        if (abs(dzDet) > 1e-12f)
            offset = (delta.x * cross(y, z) + delta.y * cross(z, x) + dz * cw) / dzDet;
    }
    return offset;
}

float3 GrassFog(float3 color, float dist)
{
    [branch] if (FogMode == FOG_MODE_SKYRIM)
    {
        const float t = saturate((dist - FogNear) / max(FogFar - FogNear, 1e-3f));
        const float f = min(pow(abs(t), max(FogPower, 1e-3f)), FogClamp);
        color = lerp(color, lerp(FogColor, FogFarColor, f), f);
    }
    else
    {
        const float fog = 1.0f - exp(-dist * FogDensity);
        color = lerp(color, FogColor, saturate(fog));
    }
    return color;
}

struct GrassPSOut
{
    float4 color  : SV_Target0;
#if GRASS_GBUFFER
    float4 normal : SV_Target1;
#endif
};

// Complementary screen-space masks. Both representations receive exactly the
// same quantized weight from the one cull thread that owns their placement.
bool UseFarSample(float2 pixel, uint weight)
{
    const float noise = frac(52.982f * frac(dot(floor(pixel), float2(.06711056f, .00583715f))));
    return noise >= (1.0f - weight * (1.0f / 255.0f));
}

// The game lights a whole tuft by the ground it stands on, not by its blades. t14/15 contain cast
// shadows and cannot supply the slope, so take it from the immutable heightfield, one sample on each
// side of the fragment in its 256-unit lattice.
Texture2D<float> GrassHeights : register(t13);

float3 GrassGround(float3 offset)
{
    float3 ground = float3(0.0f, 0.0f, 1.0f);
    const float3 p = CameraPos + offset;
    const float2 uv = p.xy * TerrainScaleBias.xy + TerrainScaleBias.zw;
    // Keep both bilinear footprints inside the field when using LinearWrap.
    [branch]
    if ((GrassHiZValid & 16u) && all(abs(uv - 0.5f) <= 0.5f - 384.0f * TerrainScaleBias.xy))
    {
        const float2 dx = float2(256.0f * TerrainScaleBias.x, 0.0f), dy = float2(0.0f, 256.0f * TerrainScaleBias.y);
        const float4 h = float4(GrassHeights.SampleLevel(LinearWrap, uv - dx, 0), GrassHeights.SampleLevel(LinearWrap, uv + dx, 0),
                                GrassHeights.SampleLevel(LinearWrap, uv - dy, 0), GrassHeights.SampleLevel(LinearWrap, uv + dy, 0)) * 131070.0f - 65536.0f;
        // The zero code marks holes. Reject implausible interpolants at holes and cliffs.
        if (all(abs(h - p.z) < 512.0f))
            ground = normalize(float3(h.x - h.y, h.z - h.w, 512.0f));
    }
    return ground;
}

// Fitted to the game's own grass beyond 8,000 units under ENB: two places, twelve weathers and hours each.
// Each place alone gives nearly the same pair. The preset's [GRASS] multipliers do not act on this grass.
static const float kGrassSun = 0.39f;
static const float kGrassAmbient = 1.35f;
// The far cards were captured without the painted color. This is its mean over the plants.
static const float3 kGrassMeanPaint = float3(0.68f, 0.66f, 0.58f);

// diffuse is linear, paint the plant's painted vertex color in linear light.
GrassPSOut ShadeGrass(float3 diffuse, float3 paint, uint packed, float4 position)
{
    const float3 albedo = AdjustFoliageColor(diffuse * paint * GrassBrightness(packed),
                                             GrassBrightnessScale, GrassSaturationScale);
    const float3 offset = GrassPixelOffset(position);
    const float3 ground = GrassGround(offset);
    // Short blades need a contact transition near the actual horizon.
    // On level ground one 256-unit step toward the sun drops the horizon
    // by at least 256 * SunDir.z. Reserve a height code for R16 rounding.
    const float penumbra = clamp(256.0f * SunDir.z - 2.0f, 0.0f, 32.0f);
    const float ndl = saturate(dot(ground, SunDir)) * TerrainLight(CameraPos + offset, float2(0.0f, 64.0f), penumbra);
    float3 color = albedo * (SunColor * (ndl * kGrassSun) +
                             EvaluateAmbient(0.0f, 0.5f) * (AmbientStrength * kGrassAmbient));
    // With deferred image fog, the external pass uses zero exponential
    // density. Skip the distance and both fog functions for the whole draw.
    [branch] if (FogMode == FOG_MODE_SKYRIM || FogDensity != 0.0f)
        color = GrassFog(color, length(offset));
    GrassPSOut o;
#if GRASS_GBUFFER
    // Private color only. PSComposite writes opaque alpha to the game.
    // Grass retains native grading when the image pass supplies the fog.
    o.color = float4(color, 0.0f);
    // Use the same normal on source geometry and cards. No sun or alpha term.
    o.normal = float4(ground * 0.5f + 0.5f, 1.0f);
#else
    o.color = float4(color, 1.0f);
#endif
    return o;
}

// Below 16 texels a blade is narrower than one, and none of its alpha passes the test any more. The atlas keeps
// the area of the whole sheet, not of the strips a mesh uses, so distant fields went bare. Stop at that level.
float4 SampleGrass(float2 uv, uint slice, float footprint, uint flags)
{
    const float2 dx = ddx(uv), dy = ddy(uv);
    const float size = sqrt(max(dot(dx, dx), dot(dy, dy)));
    footprint = min(footprint, 1.0f / max(16.0f * size, 1.0e-6f));
    float4 texel;
    float2 fineBounds = 0.0f;
    [branch] if ((flags & 4u) != 0u)
    {
        // Shared complex sheets keep normals below the diffuse. The base tap
        // controls alpha even when the four fine samples replace its color.
        // Clamp to texel centers at the coarser of the two trilinear levels.
        uint w, h, layers;
        if (slice >= 2048u) OverflowAtlas.GetDimensions(w, h, layers);
        else DiffuseAtlas.GetDimensions(w, h, layers);
        h = max(h, 2u);
        const float lod = log2(max(1.0f, size * footprint * h));
        const uint rows = h >> (uint)ceil(lod);
        const float2 bounds = float2(0.5f, float(rows / 2u) - 0.5f) / rows;
        const float2 base = float2(uv.x, clamp(uv.y, bounds.x, bounds.y));
        if (slice >= 2048u) texel = OverflowAtlas.SampleLevel(LinearWrap, float3(base, slice - 2048u), lod);
        else texel = DiffuseAtlas.SampleLevel(LinearWrap, float3(base, slice), lod);
        const uint fineRows = h >> (uint)ceil(log2(max(1.0f, h / 64.0f)));
        fineBounds = float2(0.5f, float(fineRows / 2u) - 0.5f) / fineRows;
    }
    else texel = SampleDiffuseAtlasGrad(uv, slice, dx * footprint, dy * footprint);
    // Below 64 texels a level also mixes the blades with the empty sheet around them, often brown, and green fields
    // faded to its color. Keep the alpha, but take the color from what is solid within the pixel at that level.
    const float fine = 1.0f / max(64.0f * size, 1.0e-6f);
    [branch] if (fine < footprint)
    {
        const float2 gx = dx * fine, gy = dy * fine;
        const float2 a = (dx + dy) * (0.25f * footprint), b = (dx - dy) * (0.25f * footprint);
        float2 taps[4] = {uv + a, uv - a, uv + b, uv - b};
        float4 sum = float4(texel.rgb, 1.0f) * 0.02f; // nothing solid there
        [unroll] for (uint i = 0; i < 4; ++i)
        {
            // The lower half of a stacked sheet holds normals, not color. Stay inside the 64-texel mip half-texel
            // centers (0.5/64 = 0.0078125) so LinearWrap bilinear filtering never crosses y=0 or y=0.5.
            if ((flags & 4u) != 0u) taps[i].y = clamp(taps[i].y, fineBounds.x, fineBounds.y);
            const float4 tap = SampleDiffuseAtlasGrad(taps[i], slice, gx, gy);
            sum += float4(tap.rgb, 1.0f) * tap.a;
        }
        texel.rgb = sum.rgb / sum.a;
    }
    return texel;
}

#if GRASS_MATERIAL
// Layout read by tools/native_lighting/NativeGrass.hlsl. The emission target stays clear.
struct GrassMaterialOut
{
    float4 albedo   : SV_Target0; // sheet color; A class: 0.25 basic, 0.50 complex, 0.65 complex+sphere, 0.80 basic+sphere
    float4 normals  : SV_Target1; // octahedral vertex and clump normals
    float4 emission : SV_Target2;
    float4 vertex   : SV_Target3; // painted color, height within the clump
    float2 specular : SV_Target4;
};

// SharedData layout checked when the resolve shader is loaded.
cbuffer HostSharedCB : register(b5)
{
    float4 HostShared[37];
};

GrassMaterialOut PSGrassMaterial(GrassVSOut input, bool frontFace : SV_IsFrontFace)
{
    const uint slice = input.mat.x & 0xffffu;
    // Blades darken with every mip, so the level must be the one native grass reads.
    // Older CS releases (e.g. 1.0.0) have no MipBias in b5 and pass GrassMipBiasIndex >= 148.
    const float mipScale = GrassMipBiasIndex < 148u ? exp2(HostShared[GrassMipBiasIndex >> 2][GrassMipBiasIndex & 3]) : 1.0f;
    const float4 texel = SampleGrass(input.uv, slice, mipScale, input.flags);
    const float4 tex = slice > 0 ? texel : float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (tex.a < asfloat(input.mat.y)) discard;
    const uint weight = (input.mat.x >> 16) & 255u;
    if (weight != 0u && UseFarSample(input.position.xy, weight)) discard;
    const bool complex = (input.flags & 1u) != 0u;
    const bool sphere = (input.flags & 2u) != 0u;
    const float3 n = normalize(input.normal);
    GrassMaterialOut o;
    o.albedo = float4(tex.rgb, sphere ? (complex ? 0.65f : 0.80f) : (complex ? 0.50f : 0.25f));
    o.normals = float4(EncodeOctahedral(sphere || frontFace ? n : -n),
                       EncodeOctahedral(normalize(input.clump)));
    o.emission = 0.0f;
    o.vertex = input.color;
    o.specular = 0.0f;
    return o;
}
#endif

GrassPSOut PSGrass(GrassVSOut input)
{
    const uint slice = input.mat.x & 0xffffu;
    const float4 texel = SampleGrass(input.uv, slice, 1.0f, input.flags);
    const float4 tex = slice > 0 ? texel : float4(1.0f, 1.0f, 1.0f, 1.0f);
    const uint weight = (input.mat.x >> 16) & 255u;
    // Keep the atlas gradients before any discard. Outside the transition,
    // a source pixel is selected solely by the original texture alpha test.
    if (tex.a < asfloat(input.mat.y)) discard;
    [branch] if (weight != 0u)
    {
        if (UseFarSample(input.position.xy, weight)) discard;
    }
    // Source textures already resolve individual blades after the alpha test.
    return ShadeGrass(tex.rgb, input.color.rgb, input.mat.x, input.position);
}

// Each azimuth has four tile slots. The two-layer recipe uses the center pair.
Texture2DArray<float4> GrassLodAtlas : register(t12);
struct GrassLodVSOut
{
    float4 position : SV_Position;
    float3 coords : TEXCOORD0;
    nointerpolation float4 parameters : TEXCOORD1; // angle blend, texels/unit, two occupancy thresholds
    nointerpolation uint2 material : TEXCOORD2; // slice + brightness, tile + transition weight
    float alphaBound : SV_CullDistance0;
};

GrassLodVSOut VSGrassLod(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    const uint4 draw = GrassDescriptors[GrassWorkgroupCount + (vertexId >> 23)];
    const uint rec = VisibleGrassSrv[draw.x + instanceId];
    const GrassInstance inst = GrassInstances[rec & 0xffffffu];
    const GrassMesh mesh = GrassMeshes[GrassMeshIndex(inst.packed)];
    // The checked SLOD recipe supplies either 12 or 24 indices in this draw.
    const bool dual = draw.z == 12u;
    const uint layer = ((vertexId >> 2) & 3u) + (dual ? 1u : 0u);
    const float invRadius = rcp(mesh.lodRadius);
    const float yaw = GrassYaw(inst.packed);
    const float angle = GrassCardAngle(inst.pos.xy);
    const float sector = (angle - yaw) * (16.0f / 6.28318530718f);
    const uint tile = (uint(int(floor(sector)) & 15)) * 4u + layer;
    const float blend = frac(sector);
    float s, c;
    sincos(angle, s, c);
    const float scale = GrassScale(inst.packed);
    // The paired planes use opacity-weighted depth and the original center seeds.
    const float depth = (float(layer) - 1.5f) * (dual ? 0.59f : (4.0f / 9.0f));
    const float x = ((vertexId + 1u) & 2u) ? 0.84f : -0.84f;
    const float z = (vertexId & 2u) ? mesh.lodHalfHeight : -mesh.lodHalfHeight;
    const float dist = length(inst.pos - CameraPos);
    const float fade = GrassFade(dist);
    const float3 local = float3((c * depth - s * x) * mesh.lodRadius, (s * depth + c * x) * mesh.lodRadius,
                                (mesh.lodZCenter + z) * fade);
    GrassLodVSOut o;
    o.position = mul(float4(inst.pos + local * scale, 1.0f), ViewProj);
    // Rotate the layer's physical position into both neighboring capture spaces.
    float2 sn, cs;
    sincos((blend - float2(0, 1)) * (6.28318530718f / 16.0f), sn, cs);
    o.coords = float3(x * cs + depth * sn, -z * invRadius);
    // Stable per-placement and per-layer threshold. No time or screen seed.
    uint h = asuint(inst.pos.x) * 1597334677u ^ asuint(inst.pos.y) * 3812015801u ^ layer * 2798796415u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float threshold = (float(h & 65535u) + 0.5f) / 65536.0f;
    // Swap neighboring quartiles within each half of the distribution. Both
    // ranks are uniform, but one tuft no longer appears/disappears as a unit.
    // Reduce the excess occupancy of the coarse mips progressively.
    const float farMix = smoothstep(10000.0f, 29000.0f, dist);
    const float alternate = threshold + (frac(threshold * 2.0f) < 0.5f ? 0.25f : -0.25f);
    const float2 rank = float2(threshold, alternate);
    const float2 cutoff = rank * lerp(0.55f, rank, farMix) * (1.0f + 0.26f * farMix);
    o.parameters = float4(blend, 16.0f * invRadius / scale, max(1e-6f, cutoff));
    o.material = uint2(((mesh.lodSlice - 1u) & 255u) | (inst.packed & 0xff000000u),
                       tile | ((rec >> 24) << 8) | ((mesh.materialFlags & 1u) << 16));

    // W at a covered point lies between the vertex extrema. Each linear ramp
    // is a lower bound for the corresponding log2 filter weight by concavity.
    // Bias the ramps toward the finer mip and retain 2/255 alpha headroom.
    // CullDistance rejects only when all corners fail. No polygon is trimmed.
    const float width = o.position.w * o.parameters.y / (ScreenHeight * ProjY * 0.5f);
    const float2 coarse = saturate(width * float2(0.5f, 0.25f) - 1.03125f);
    const float2 drops = float2((mesh.lodSlice >> 8) & 255u, (mesh.lodSlice >> 16) & 255u);
    const float minCutoff = min(o.parameters.z, o.parameters.w);
    o.alphaBound = (GrassHiZValid & 4u) ? (257.0f - dot(drops, coarse)) * (1.0f / 255.0f) - minCutoff : 1.0f;
    return o;
}

#if GRASS_MATERIAL
GrassMaterialOut PSGrassLod(GrassLodVSOut input)
#else
GrassPSOut PSGrassLod(GrassLodVSOut input)
#endif
{
    // At weight 255 every pixel selects the far representation. Within the
    // fade, reject source pixels before the two explicit-LOD atlas samples.
    const uint weight = (input.material.y >> 8) & 255u;
    [branch] if (weight != 255u)
    {
        if (!UseFarSample(input.position.xy, weight)) discard;
    }
    const uint tile = input.material.y & 63u;
    const uint next = (tile + 4u) & 63u;
    const float slice = float(input.material.x & 255u);
    const float lod = min(3.0f, log2(max(1.0f, input.position.w * input.parameters.y / (ScreenHeight * ProjY * 0.5f))));
    // Bound both trilinear footprints inside one tile, including at the coarsest mip.
    const float edge = max(.75f, 1.0f - exp2(lod) / 16.0f);
    const float3 q = clamp(input.coords, -edge, edge) * 0.5f + 0.5f;
    const float2 uvA = (float2(tile & 7u, tile >> 3) + q.xz) / 8.0f;
    const float2 uvB = (float2(next & 7u, next >> 3) + q.yz) / 8.0f;
    const float4 a = GrassLodAtlas.SampleLevel(LinearWrap, float3(uvA, slice), lod);
    const float4 b = GrassLodAtlas.SampleLevel(LinearWrap, float3(uvB, slice), lod);
    const float t = input.parameters.x;
    const float2 mass = float2(1.0f-t, t) * float2(a.a, b.a) * saturate((.945f-abs(input.coords.xy))*18.0f);
    const float coverage = mass.x + mass.y;
    // Choose a rank on the plant, before clipping to the atlas footprint.
    // Both angle endpoints map back to the same plane at a sector boundary.
    const float2 region = float2(lerp(input.coords.x, input.coords.y, t), input.coords.z);
    const float2 cells = floor(region * float2(5.0f, 3.75f));
    const float phase = frac(dot(cells, float2(0.359375f, 0.7578125f)));
    if (coverage < (phase < 0.5f ? input.parameters.z : input.parameters.w)) discard;
    const float3 diffuse = (mass.x*a.rgb + mass.y*b.rgb) / max(coverage, 1e-8f);
#if GRASS_MATERIAL
    GrassMaterialOut o = (GrassMaterialOut)0;
    const float2 ground = EncodeOctahedral(GrassGround(GrassPixelOffset(input.position)));
    o.albedo = float4(diffuse, (input.material.y & 0x10000u) != 0u ? 0.50f : 0.25f);
    o.normals = ground.xyxy;
    // Cards have no per-blade paint. Supply the same mean as forward grass, in authored space.
    o.vertex = float4(pow(kGrassMeanPaint, 1.0f / 2.2f), 1);
    return o;
#else
    return ShadeGrass(diffuse, kGrassMeanPaint, input.material.x, input.position);
#endif
}
