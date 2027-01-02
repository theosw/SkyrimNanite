// The first phase chooses per-triangle coverage or per-pixel visibility. The
// portable path replays against the winning software depth. Disocclusions
// in the second phase use hardware, which already has the resolved depth.
#include "NaniteCommon.hlsli"

#ifdef SW_COVERAGE
StructuredBuffer<uint4>          Survivors   : register(t0);
#else
StructuredBuffer<uint2>          SwSurvivors : register(t0);
#endif
StructuredBuffer<SnanGpuCluster> Clusters    : register(t1);
StructuredBuffer<SnanGpuVertex>  Vertices    : register(t2);
StructuredBuffer<uint>           Triangles   : register(t3);
StructuredBuffer<NaniteInstance> Instances   : register(t4);
ByteAddressBuffer                WorkState   : register(t6);
groupshared int2 Screen[64];

int Edge(int2 ab, int2 ap)
{
    return ab.x * ap.y - ab.y * ap.x;
}

float3 ProjectSample(NaniteInstance inst, uint vertex)
{
    float3 wp = TransformPoint(inst, Vertices[vertex].pos);
    if ((inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
        wp = ApplyTreeSway(inst, wp, 0.0f, false);
    const float4 clip = ObjectClip(wp);
    // Match the rasterizer's multiply by 1/w. A direct divide can
    // shift a constant-depth plane by one D32 value on WARP.
    const float3 ndc = clip.xyz * rcp(clip.w);
    return float3(SnapRasterPosition(ndc.xy), ndc.z);
}

#ifdef SW_COVERAGE
// When only a minority of clusters are dense, cull their empty triangles in
// compute and append indices to the ordinary material draw. Hardware still
// owns winding, D32, derivatives and every output of the installed shaders.
groupshared uint Keep[4];
groupshared uint ClusterStart;
RWByteAddressBuffer Indices : register(u0);
RWByteAddressBuffer DrawArgs : register(u1);

bool MayCover(uint tri, bool twoSided)
{
    const uint3 idx = (tri >> uint3(0,8,16)) & 255u;
    const int2 a = Screen[idx.x], b = Screen[idx.y], c = Screen[idx.z];
    const int2 low = min(a, min(b, c)), high = max(a, max(b, c));
    // Allow two subpixel units for disagreement with the fixed-function
    // projection. Keep any triangle whose winding could flip. Displacing
    // each coordinate by <= 2 changes twice the area by at most twice
    // the L1 perimeter plus two 4-by-4 cross products.
    const int2 span = high - low;
    const int area = Edge(b - a, c - a);
    const bool back = (area < 0) != (Param0 != 0);
    const bool facing = twoSided || !back || abs(area) <= 4 * (span.x + span.y) + 32;
    const int2 lo = max((low + 125) >> 8, 0);
    const int2 hi = min((high - 126) >> 8, int2(ScreenWidth, ScreenHeight) - 1);
    // A clamped box with no centers has zero area. Reject empty
    // boxes and stable backfaces at the same branch as large boxes.
    const int2 spanPx = hi - lo;
    const int2 shape = max(spanPx + 1, 0);
    const uint samples = facing ? uint(shape.x * shape.y) : 0u;
    if (samples - 1u >= 4u) return samples > 4u;

    // Keep triangles that could cover any center under the same
    // two-subpixel projection uncertainty as the single-center test.
    const int orient = area > 0 ? 1 : -1;
    const int2 ab = (b - a) * orient, bc = (c - b) * orient, ca = (a - c) * orient;
    const int2 p = (lo << 8) + 128 - a;
    const int2 yz = int2(Edge(ca, p), Edge(ab, p));
    const int3 margin = 2 * (abs(int3(bc.x, ca.x, ab.x)) + abs(int3(bc.y, ca.y, ab.y)));
    const int3 e = int3(abs(area) - yz.x - yz.y, yz) + margin;
    // Every remaining box is either a line of at most four
    // centers or a 2x2 square. One stride from each opposite corner
    // visits both interior points of a line, or both other corners.
    const int3 gx = -int3(bc.y, ca.y, ab.y);
    const int3 gy =  int3(bc.x, ca.x, ab.x);
    const int3 last = e + (gx * spanPx.x + gy * spanPx.y) * 256;
    const int3 stride = (spanPx.x != 0 ? gx : (spanPx.y != 0 ? gy : 0)) * 256;
    const int3 mid0 = e + stride, mid1 = last - stride;
    return ((e.x | e.y | e.z) & (last.x | last.y | last.z) &
            (mid0.x | mid0.y | mid0.z) & (mid1.x | mid1.y | mid1.z)) >= 0;
}

void StoreTriangle(uint dst, uint slot, uint tri)
{
    const uint3 local = (tri >> uint3(0,8,16)) & 255u;
    Indices.Store3(dst * 4u, (slot << 10u) | local);
}

[numthreads(32, 1, 1)]
void EmitCoveredCS(uint3 gid : SV_GroupID, uint thread : SV_GroupIndex)
{
    const uint slot = EmitGroupIndex(gid);
    const uint count = min(WorkState.Load(WS_P1_SURVIVORS), SurvivorCapacity);
    const uint4 sv = Survivors[min(slot, count - 1u)];
    const uint bucket = sv.z & SURVIVOR_BUCKET_MASK;
    const uint args = ARGS_DRAW_BASE + bucket * 20u;
    const uint limit = WorkState.Load(WS_COVERAGE_LIMIT);
    const uint baseSlot = limit ? (sv.z & (SURVIVOR_BUCKET_MASK | SURVIVOR_MICRO)) : bucket;
    const uint first = WorkState.Load(WS_BUCKET_BASE + baseSlot * 4u);
    const bool micro = (sv.z & SURVIVOR_MICRO) != 0;
    const bool twoSided = (sv.z & SURVIVOR_TWO_SIDED) != 0;
    const SnanGpuCluster cluster = Clusters[sv.y];
    const uint n = ClusterTriangleCount(cluster);
    // Each group owns a single cluster. This branch is uniform.
    if (slot >= count) return;
    [branch] if (!micro || limit)
    {
        // The unfiltered fallback must stop at the first physical window.
        const uint start = first + sv.w;
        const uint emit = limit ? min(n, limit - min(start, limit)) : n;
        [unroll] for (uint i = 0; i < 4; ++i)
        {
            const uint lane = thread + 32u * i;
            if (lane < emit)
                StoreTriangle((start + lane) * 3u, slot, Triangles[cluster.triangleOffset + lane]);
        }
        return;
    }
    // Issue independent reads before projecting the vertices.
    uint4 packed = 0u;
    [unroll] for (uint fetch = 0; fetch < 4u; ++fetch)
    {
        const uint fetchLane = thread + fetch * 32u;
        [branch] if (fetchLane < n) packed[fetch] = Triangles[cluster.triangleOffset + fetchLane];
    }
    const NaniteInstance inst = Instances[sv.x];
    const uint nv = ClusterVertexCount(cluster);
    [unroll] for (uint j = 0; j < 2; ++j)
    {
        const uint v = thread + j * 32u;
        if (v < nv) Screen[v] = int2(ProjectSample(inst, cluster.vertexOffset + v).xy);
    }
    // Exactly one block of 32 lanes processes each consecutive word.
    if (thread < 4u) Keep[thread] = 0u;
    GroupMemoryBarrierWithGroupSync();
    const uint bit = 1u << thread;
    const uint stop = min(n, 128u);
    [loop] for (uint lane = thread; lane < stop; lane += 32u)
    {
        const uint i = lane >> 5;
        const uint tri = packed[i];
        if (MayCover(tri, twoSided)) InterlockedOr(Keep[i], bit);
    }
    GroupMemoryBarrierWithGroupSync();
    const uint4 kept = uint4(Keep[0], Keep[1], Keep[2], Keep[3]);
    if (!any(kept)) return;
    const uint4 votes = countbits(kept);
    const uint head = votes.x + votes.y;
    if (thread == 0u)
    {
        uint start;
        DrawArgs.InterlockedAdd(args, (head + votes.z + votes.w) * 3u, start);
        ClusterStart = start;
    }
    GroupMemoryBarrierWithGroupSync();
    const uint startIndex = first * 3u + ClusterStart;
    const uint4 ranks = countbits(kept & (bit - 1u)) + uint4(0u, votes.x, head, head + votes.z);
    [unroll] for (uint k = 0; k < 4; ++k)
        if (kept[k] & bit) StoreTriangle(startIndex + 3u * ranks[k], slot, packed[k]);
}

#else
#ifdef SW_MASKED
StructuredBuffer<NaniteMaterial> Materials     : register(t5);
Texture2DArray<float4>           DiffuseAtlas  : register(t10);
Texture2DArray<float4>           OverflowAtlas : register(t11);
SamplerState                     SwAlphaLinear : register(s0);
SamplerState                     SwAlphaSingle : register(s1);
SamplerState                     SwLeafAniso   : register(s2);
#define SW_MATERIAL_MISSING_DIFFUSE 1024u

float4 SampleSwDiffuse(uint slice, float2 uv, float2 dx, float2 dy, SamplerState state)
{
    float4 texel;
    [branch] if (slice >= 2048u)
        texel = OverflowAtlas.SampleGrad(state, float3(uv, float(slice - 2048u)), dx, dy);
    else
        texel = DiffuseAtlas.SampleGrad(state, float3(uv, float(slice)), dx, dy);
    return texel;
}
#endif
StructuredBuffer<uint>           VisDepth    : register(t7);
Texture2D<float>                 SceneZ      : register(t8);
#ifdef SW_ATOMIC64
#include "NvAtomic64.hlsli"
RWByteAddressBuffer              PackedVis   : register(u0);
#else
RWStructuredBuffer<uint>         Result      : register(u0);
#endif

groupshared float Depth[64];
#ifdef SW_MASKED
groupshared float  InvW[64];
groupshared float2 VertUv[64];
groupshared float  VertAlpha[64];
groupshared float2 VertWorldXY[64];
#endif

#if defined(SW_ATOMIC64) || defined(SW_PAYLOAD)
// Visibility IDs are one-based and survivor slots are not stable across
// frames. Use the same total order for both implementations.
bool Precedes(uint id, uint2 key, uint tri)
{
    uint2 other = SwSurvivors[(id - 1u) >> 8u];
    other.y &= NANITE_CLUSTER_INDEX_MASK;
    return other.x < key.x || (other.x == key.x &&
        (other.y < key.y || (other.y == key.y && ((id - 1u) & 255u) <= tri)));
}
#endif

#ifdef SW_ATOMIC64
void Publish(uint address, uint id, uint depth, uint2 key)
{
    // MAX orders reverse Z first. Usually the returned depth differs and
    // we're done. Only exact ties need to order by identity, not append slot.
    const uint2 old = NvInterlockedMaxUint64(PackedVis, address, uint2(id, depth));
    if (old.y != depth || old.x == id || !old.x) return;

    // MAX left the larger ID installed. Carry the smaller one forward if
    // it has the better key, even if another thread intervenes. CAS must
    // include depth so a nearer winner can never be overwritten.
    uint expected = max(old.x, id);
    const uint candidate = min(old.x, id);
    if (candidate != id) key = SwSurvivors[(candidate - 1u) >> 8u];
    key.y &= NANITE_CLUSTER_INDEX_MASK;
    [allow_uav_condition] for (;;)
    {
        if (Precedes(expected, key, (candidate - 1u) & 255u)) return;
        const uint2 seen = NvCompareExchangeUint64(PackedVis, address, uint2(expected, depth), uint2(candidate, depth));
        if (seen.y != depth || seen.x == expected) return;
        expected = seen.x;
    }
}
#elif defined(SW_PAYLOAD)
void Claim(uint pixel, uint slot, uint tri, uint2 key)
{
    // Zero means empty. Slots are allocated in arbitrary order, so even
    // atomic max(slot) would flicker on coplanar instances. A failed CAS
    // always observes a strictly better (instance, cluster, triangle).
    const uint id = ((slot << 8u) | tri) + 1u;
    uint expected = 0;
    [allow_uav_condition] for (;;)
    {
        uint old;
        InterlockedCompareExchange(Result[pixel], expected, id, old);
        if (old == expected) return;
        if (Precedes(old, key, tri)) return;
        expected = old;
    }
}
#endif

#ifdef SW_MASKED
void RasterTriangle(uint slot, uint lane, uint2 key, SnanGpuCluster c, bool twoSided,
                    bool isAlphaTest, bool isTreeLeaf, uint diffuseSlice, float baseAlpha, float alphaThreshold)
#else
void RasterTriangle(uint slot, uint lane, uint2 key, SnanGpuCluster c, bool twoSided)
#endif
{
    const uint packed = Triangles[c.triangleOffset + lane];
    const uint3 idx = (packed >> uint3(0,8,16)) & 255u;
    const int2 a = Screen[idx.x], b = Screen[idx.y], d = Screen[idx.z];
    const int area = Edge(b - a, d - a);
    if (!area) return;
    const bool back = (area < 0) != (Param0 != 0);
    if (back && !twoSided) return;

    const int2 lo = max((min(a, min(b, d)) + 127) >> 8, 0);
    const int2 hi = min((max(a, max(b, d)) - 128) >> 8, int2(ScreenWidth, ScreenHeight) - 1);
    if (any(lo > hi)) return;
    const int signArea = area > 0 ? 1 : -1;
    const int2 ab = (b - a) * signArea, bd = (d - b) * signArea, da = (a - d) * signArea;
    // Top-left rule in y-down space. The projected span bound keeps
    // abs(dx) below 32768, so dy decides the sign except on horizontal
    // edges. Apply the bias only to coverage, never to the depth plane.
    const int3 order = (int3(bd.y, da.y, ab.y) << 15) - int3(bd.x, da.x, ab.x);
    const int3 tie = order > 0 ? 1 : 0;
    const float za = Depth[idx.x];
    const float2 dz = (float2(Depth[idx.y], Depth[idx.z]) - za) / float(abs(area));
#ifdef SW_MASKED
    precise float depthBias = 0.0f;
    float3 iw = 0.0f;
    float2 uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f;
    float va0 = 1.0f, va1 = 1.0f, va2 = 1.0f;
    float2 wxy0 = 0.0f, wxy1 = 0.0f, wxy2 = 0.0f;
    precise float2 dU_dx = 0.0f, dU_dy = 0.0f;
    precise float dS_dx = 0.0f, dS_dy = 0.0f;
    float footprint = 1.0f;
    float leafFootprint = 1.0f;
    [branch] if (isAlphaTest)
    {
        // Match D3D11 D32_FLOAT constant DepthBias = 8 (m_rsCullNoneAlpha / m_rsCullBackCWAlpha).
        const float maxTriZ = max(za, max(Depth[idx.y], Depth[idx.z]));
        const uint expMax = asuint(max(maxTriZ, 0.0f)) & 0x7F800000u;
        const float unit = (expMax > (23u << 23u)) ? asfloat(expMax - (23u << 23u))
                         : (expMax >= (1u << 23u) ? asfloat(1u << ((expMax >> 23u) - 1u)) : asfloat(1u));
        depthBias = 8.0f * unit;
        iw = float3(InvW[idx.x], InvW[idx.y], InvW[idx.z]);
        uv0 = VertUv[idx.x]; uv1 = VertUv[idx.y]; uv2 = VertUv[idx.z];
        va0 = VertAlpha[idx.x]; va1 = VertAlpha[idx.y]; va2 = VertAlpha[idx.z];
        wxy0 = VertWorldXY[idx.x]; wxy1 = VertWorldXY[idx.y]; wxy2 = VertWorldXY[idx.z];
        const float3 dw_dx = float3(-bd.y, -da.y, -ab.y) * 256.0f * iw;
        const float3 dw_dy = float3(bd.x, da.x, ab.x) * 256.0f * iw;
        dU_dx = uv0 * dw_dx.x + uv1 * dw_dx.y + uv2 * dw_dx.z;
        dU_dy = uv0 * dw_dy.x + uv1 * dw_dy.y + uv2 * dw_dy.z;
        dS_dx = dw_dx.x + dw_dx.y + dw_dx.z;
        dS_dy = dw_dy.x + dw_dy.y + dw_dy.z;
        footprint = isTreeLeaf ? NeedleFootprint(Param5, 0.55f) : 1.0f;
        leafFootprint = NeedleFootprint(Param5, 1.0f);
    }
#endif
    [loop] for (int y = lo.y; y <= hi.y; ++y)
    {
        [loop] for (int x = lo.x; x <= hi.x; ++x)
        {
            const int2 p = int2(x,y) * 256 + 128;
            // Edge functions sum to the unsigned triangle area.
            const int2 fromA = p - a;
            const int2 yz = int2(Edge(da, fromA), Edge(ab, fromA));
            const int3 e = int3(abs(area) - yz.x - yz.y, yz);
            const int3 biased = e - tie;
            if ((biased.x | biased.y | biased.z) < 0) continue;
            const uint pixel = uint(y) * uint(ScreenWidth) + uint(x);
            precise float z = za + dot(float2(e.yz), dz);
#ifdef SW_MASKED
            if (isAlphaTest) z = min(z + depthBias, 1.0f);
#if defined(SW_PAYLOAD)
            if (asuint(z) != VisDepth[pixel]) continue;
            if (Param1)
            {
                const float scene = SceneZ[int2(x,y)];
                if (scene > 0.f && scene < 1.f &&
                    z < mad(scene, asfloat(Param2), asfloat(Param3)) - 2e-6f) continue;
            }
#elif defined(SW_ATOMIC64)
            // Keep the pure NVAPI UAV pattern (no raw PackedVis.Load on the
            // same UAV marked with dummy stores).
            if (Param1)
            {
                const float scene = SceneZ[int2(x,y)];
                if (scene > 0.f && scene < 1.f &&
                    z < mad(scene, asfloat(Param2), asfloat(Param3)) - 2e-6f) continue;
            }
#else
            if (asuint(z) <= Result[pixel]) continue;
#endif
            [branch] if (isAlphaTest)
            {
                precise float3 w = float3(e) * iw;
                precise float sumW = w.x + w.y + w.z;
                precise float invS = rcp(max(sumW, 1e-20f));
                // Constant-preserving barycentric interpolation matches NaniteVisResolve::Interpolate
                // so flat vertex alpha (e.g. 1.0) never rounds to 0.99999994 at an exact threshold.
                precise float2 b = w.yz * invS;
                precise float2 uv = uv0 + (uv1 - uv0) * b.x + (uv2 - uv0) * b.y;
                precise float vAlpha = va0 + (va1 - va0) * b.x + (va2 - va0) * b.y;
                precise float2 dx = (dU_dx - uv * dS_dx) * invS;
                precise float2 dy = (dU_dy - uv * dS_dy) * invS;
                precise float4 texel = float4(1.0f, 1.0f, 1.0f, 1.0f);
                [branch] if (diffuseSlice > 0u)
                {
                    if (twoSided)
                        texel = SampleSwDiffuse(diffuseSlice, uv, dx * footprint, dy * footprint, SwAlphaLinear);
                    else
                        texel = SampleSwDiffuse(diffuseSlice, uv, dx * footprint, dy * footprint, SwAlphaSingle);
                    [branch] if (isTreeLeaf && NativeDetail > 0.0f)
                    {
                        precise float2 wxy = wxy0 + (wxy1 - wxy0) * b.x + (wxy2 - wxy0) * b.y;
                        precise float leafDetail = NearDetailWeight(float3(wxy, 0.0f));
                        [branch] if (leafDetail > 0.0f)
                        {
                            precise float roundness = 2.0f * abs(dx.x * dy.y - dx.y * dy.x) /
                                max(dot(dx, dx) + dot(dy, dy), 1e-20f);
                            precise float weight = leafDetail * (1.0f - smoothstep(0.8f, 1.0f, roundness));
                            [branch] if (weight > 0.0f)
                            {
                                precise float4 leaf = SampleSwDiffuse(
                                    diffuseSlice, uv, dx * leafFootprint, dy * leafFootprint, SwLeafAniso);
                                texel = lerp(texel, leaf, weight);
                            }
                        }
                    }
                }
                precise float alphaOut = baseAlpha * vAlpha * texel.a;
                if (alphaOut < alphaThreshold) continue;
            }
            // Coplanar masked-on-masked ties resolve deterministically by Precedes()
            // (lowest instance, cluster, triangle), whereas coplanar masked-over-opaque
            // decals beat opaque strictly via DepthBias = 8 above.
#ifdef SW_ATOMIC64
            Publish(pixel * 8u, ((slot << 8u) | lane) + 1u, asuint(z), key);
#elif defined(SW_PAYLOAD)
            Claim(pixel, slot, lane, key);
#else
            InterlockedMax(Result[pixel], asuint(z));
#endif
#else
#if defined(SW_PAYLOAD) || defined(SW_ATOMIC64)
#ifdef SW_PAYLOAD
            if (asuint(z) != VisDepth[pixel]) continue;
#endif
            if (Param1)
            {
                const float scene = SceneZ[int2(x,y)];
                if (scene > 0.f && scene < 1.f &&
                    z < mad(scene, asfloat(Param2), asfloat(Param3)) - 2e-6f) continue;
            }
#ifdef SW_ATOMIC64
            Publish(pixel * 8u, ((slot << 8u) | lane) + 1u, asuint(z), key);
#else
            Claim(pixel, slot, lane, key);
#endif
#else
            InterlockedMax(Result[pixel], asuint(z));
#endif
#endif
        }
    }
}

[numthreads(64, 1, 1)]
void SwRasterCS(uint3 gid : SV_GroupID, uint thread : SV_GroupIndex)
{
#ifdef SW_MASKED
    const uint localSlot = LinearGroupIndex(gid);
    const uint count = min(WorkState.Load(WS_SW_MASKED_TOTAL), SurvivorCapacity);
    const uint slot = SurvivorCapacity + min(localSlot, max(count, 1u) - 1u);
    // The padded tail of a 2D dispatch still participates in the sync.
    uint2 key = SwSurvivors[slot];
#else
    const uint slot = LinearGroupIndex(gid);
    const uint count = min(WorkState.Load(WS_SW_TOTAL), SurvivorCapacity * 2u);
    // The padded tail of a 2D dispatch still participates in the sync.
    uint2 key = SwSurvivors[min(slot, count - 1u)];
#endif
    const bool twoSided = (key.y & 0x80000000u) != 0;
    key.y &= NANITE_CLUSTER_INDEX_MASK;
    const SnanGpuCluster c = Clusters[key.y];
    const NaniteInstance inst = Instances[key.x];
#ifdef SW_MASKED
    const uint materialIndex = min(ClusterMaterial(c), max(inst.materialCount, 1u) - 1u);
    const NaniteMaterial material = Materials[inst.materialBase + materialIndex];
    const uint matFlags = MaterialFlags(material);
    const bool isAlphaTest = (matFlags & MATERIAL_FLAG_ALPHA_TEST) != 0u;
    const bool isFoliage = (matFlags & MATERIAL_FLAG_FOLIAGE) != 0u;
    const uint diffuseSlice = MaterialDiffuseSlice(material);
    const bool missingDiffuse = !diffuseSlice && ((matFlags & SW_MATERIAL_MISSING_DIFFUSE) != 0u);
    const bool isTree = (inst.flags & INSTANCE_FLAG_TREE_PLACEMENT) != 0u;
    const uint leafFlags = MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_FOLIAGE;
    const bool leafCard = (matFlags & (leafFlags | MATERIAL_FLAG_ALPHA_BLEND)) == leafFlags;
    const bool isTreeLeaf = isAlphaTest && isTree && leafCard;
    if (thread < ClusterVertexCount(c))
    {
        const SnanGpuVertex v = Vertices[c.vertexOffset + thread];
        const float vertexAlpha = UnpackRgba8(v.colorRgba8).a;
        float3 wp = TransformPoint(inst, v.pos);
        if ((inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
            wp = ApplyTreeSway(inst, wp, vertexAlpha, isTreeLeaf);
        const float4 clip = ObjectClip(wp);
        const float invW = rcp(clip.w);
        const float3 ndc = clip.xyz * invW;
        Screen[thread] = int2(SnapRasterPosition(ndc.xy));
        Depth[thread] = ndc.z;
        InvW[thread] = invW;
        VertUv[thread] = UnpackHalf2(v.uvHalf);
        VertAlpha[thread] = vertexAlpha;
        VertWorldXY[thread] = wp.xy;
    }
    GroupMemoryBarrierWithGroupSync();
    if (localSlot >= count || (missingDiffuse && (isAlphaTest || isFoliage))) return;
    // The cluster can have twice as many triangles as vertices.
    [loop] for (uint tri = thread; tri < ClusterTriangleCount(c); tri += 64u)
        RasterTriangle(slot, tri, key, c, twoSided, isAlphaTest, isTreeLeaf,
                       diffuseSlice, material.baseColor.a, material.alphaThreshold);
#else
    if (thread < ClusterVertexCount(c))
    {
        const float3 samplePoint = ProjectSample(inst, c.vertexOffset + thread);
        Screen[thread] = int2(samplePoint.xy);
        Depth[thread] = samplePoint.z;
    }
    GroupMemoryBarrierWithGroupSync();
    if (slot >= count) return;
    // The cluster can have twice as many triangles as vertices.
    [loop] for (uint tri = thread; tri < ClusterTriangleCount(c); tri += 64u)
        RasterTriangle(slot, tri, key, c, twoSided);
#endif
}
#endif // SW_COVERAGE
