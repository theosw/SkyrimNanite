// SkyrimNanite - shared HLSL declarations (Shader Model 5.0).
//
// Every struct in this file is a bit-for-bit mirror of a C++ struct:
//   SnanGpuVertex / SnanGpuGroup / SnanGpuCluster -> src/core/SnanFormat.h
//   NaniteInstance / NaniteAsset / NaniteLevel / NaniteMaterial    -> src/viewer/D3D11NaniteRenderer.h
//   NaniteFrameCB / NaniteDispatchCB / NaniteDrawCB                -> src/viewer/D3D11NaniteRenderer.h
// StructuredBuffer elements are tightly packed (4-byte granularity), which matches the C++ layouts.

#ifndef SNAN_NANITE_COMMON_HLSLI
#define SNAN_NANITE_COMMON_HLSLI

#ifndef NANITE_INDEXED
#define NANITE_INDEXED 0
#endif

// ---------------------------------------------------------------------------
// Limits & buffer layouts (mirrored in D3D11NaniteRenderer.h)
// ---------------------------------------------------------------------------
#define NANITE_MAX_BUCKETS          64
#define NANITE_DISPATCH_ROW_GROUPS  32768
// Indexed emission has at most 2^21 survivors. Narrow rows limit idle
// groups to 255 when an indirect dispatch overflows the first dimension.
#define NANITE_INDEX_ROW_GROUPS     256u
#define NANITE_INVALID_CELL         0xFFFFFFFF
#define NANITE_CLUSTER_INDEX_MASK   0x00FFFFFF
#define NANITE_CANDIDATE_DEFERRED   0x80000000

// Indexed coverage shares the regular survivor queue. The low byte
// stores one of 64 buckets, with two bits left for coverage metadata.
#define SURVIVOR_BUCKET_MASK (NANITE_MAX_BUCKETS - 1u)
#define SURVIVOR_MICRO       NANITE_MAX_BUCKETS
#define SURVIVOR_TWO_SIDED   128u

// WorkState (raw UAV) byte offsets.
#define WS_P1_CHUNKS        0
#define WS_P2_CHUNKS        4
#define WS_P1_CANDIDATES    8
#define WS_P2_CANDIDATES    12
#define WS_P1_SURVIVORS     16
#define WS_P2_SURVIVORS     20
#define WS_P2_INSTANCES     24
#define WS_P1_TOTAL_TRIS    28
#define WS_SW_TOTAL         32     // software survivors in phase 1 (opaque half when SW_MASKED=1)
#define WS_COVERAGE_ARGS    36     // 3 dispatch words, disjoint from the draw UAV
#define WS_SW_MASKED_ARGS   36     // 3 dispatch words for masked SW raster (disjoint from SW_COVERAGE)
#define WS_COVERAGE_LIMIT   48     // zero for filtered output, otherwise one index window
#define WS_SW_MASKED_TOTAL  52     // masked/foliage software survivors in phase 1 (SW_MASKED=1)
#define WS_BUCKET_TRIS      64     // uint[2][64]
#define WS_BUCKET_BASE      576    // uint[2][64]
#define WS_SIZE_BYTES       1088

// IndirectArgs (raw UAV, DRAWINDIRECT_ARGS) byte offsets.
#define ARGS_P1_GROUPCULL     0
#define ARGS_P1_CLUSTERCULL   12
#define ARGS_P1_EMIT          24
#define ARGS_P2_INSTANCECULL  36
#define ARGS_P2_GROUPCULL     48
#define ARGS_P2_CLUSTERCULL   60
#define ARGS_P2_EMIT          72
#define ARGS_SECOND_INDEX_WINDOW_EMIT 84 // seven additional DispatchIndirect records
#define ARGS_DRAW_BASE        168  // [8][64], 20 bytes indexed or 16 bytes non-indexed
#define ARGS_SW_DEPTH         (ARGS_DRAW_BASE + 8 * 64 * 20)
#define ARGS_SIZE_BYTES       (ARGS_SW_DEPTH + 12)

// GPU telemetry counters (raw UAV, uint each).
#define STAT_VISIBLE_INSTANCES          0
#define STAT_DAG_SELECTED_CLUSTERS      1
#define STAT_HIZ_CULLED_CLUSTERS        2
#define STAT_CONE_CULLED_CLUSTERS       3
#define STAT_FRUSTUM_CULLED_CLUSTERS    4
#define STAT_VISIBLE_TRIANGLES          5
#define STAT_PHASE2_RESCUED_CLUSTERS    6
#define STAT_DRAWN_CLUSTERS             7
#define STAT_HIZ_CULLED_INSTANCES       8
#define STAT_CELL_CULLED_INSTANCES      9
#define STAT_FRUSTUM_CULLED_INSTANCES   10
#define STAT_LOD_LEVEL_SUM              11
#define STAT_CANDIDATE_CLUSTERS         12
#define STAT_PHASE1_DEFERRED_CLUSTERS   13
#define STAT_PHASE2_RESCUED_INSTANCES   14
#define STAT_OVERFLOW_FLAGS             15
#define STAT_SOFTWARE_CLUSTERS          16
#define STAT_SOFTWARE_TRIANGLES         17
#define NANITE_STAT_COUNT               18

// GPU paged geometry streaming feedback, appended to the Stats raw UAV (byte offsets):
//   [STREAM_FEEDBACK_BASE + w * 4]                          RequestedGroupBits[w]
//   [STREAM_FEEDBACK_BASE + (StreamGroupWords + w) * 4]     UsedGroupBits[w]
//   Two optional masks follow: speculative requests, then central visible demand.
#define STREAM_FEEDBACK_BASE  72

#define OVERFLOW_CHUNKS       1
#define OVERFLOW_CANDIDATES   2
#define OVERFLOW_SURVIVORS    4
#define OVERFLOW_P2_INSTANCES 8
#define OVERFLOW_TRIANGLES    16

#define CLUSTER_FLAG_DOUBLE_SIDED  2
#define INSTANCE_FLAG_NON_UNIFORM  1
#define INSTANCE_FLAG_FOLIAGE_TRANSITION 2
#define INSTANCE_FLAG_TREE_PLACEMENT 4
#define INSTANCE_FLAG_ANIMATED 8
#define INSTANCE_FLAG_FULL_LOD 16u
#define INSTANCE_FLAG_SHADOW_OVERLAP 32u
#define INSTANCE_FLAG_TREE_SWAY 64u
#define INSTANCE_FLAG_EMITTANCE_SHIFT 8

#define DEBUG_LIT        0
#define DEBUG_CLUSTER_ID 1
#define DEBUG_LOD_LEVEL  2
#define DEBUG_NORMALS    3
#define DEBUG_OVERDRAW   4
#define DEBUG_WIREFRAME  5
#define DEBUG_RASTER     6
#define DEBUG_TRIANGLES  7

uint HashU32(uint x)
{
    x ^= x >> 16;
    x *= 0x7FEB352D;
    x ^= x >> 15;
    x *= 0x846CA68B;
    x ^= x >> 16;
    return x;
}

float3 HashColor(uint x)
{
    const uint h = HashU32(x);
    return float3(h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF) / 255.0f * 0.8f + 0.2f;
}

float3 TriangleColor(uint3 id, float ndl)
{
    const uint h = HashU32(HashU32(id.x) ^ (id.y * 0x9e3779b9u) ^ (id.z * 0x85ebca6bu));
    const float hue = float(h & 65535u) * (6.f / 65536.f);
    const float3 rgb = saturate(abs(fmod(hue + float3(0, 4, 2), 6.f) - 3.f) - 1.f);
    const float floorColor = 0.12f + 0.18f * float((h >> 16u) & 255u) / 255.f;
    return lerp(floorColor.xxx, 1.f.xxx, rgb) * (0.73f + 0.27f * saturate(ndl));
}

#define HIZ_VISIBLE   0
#define HIZ_OCCLUDED  1
#define HIZ_OFFSCREEN 2

// ---------------------------------------------------------------------------
// SnanFormat.h mirrors
// ---------------------------------------------------------------------------
struct SnanGpuVertex            // 32 bytes
{
    float3 pos;
    uint   octNormal;
    uint   octTangent;
    uint   uvHalf;
    uint   colorRgba8;
    uint   aux;
};

struct SnanGpuGroup             // 32 bytes
{
    float3 center;
    float  radius;
    float  error;
    uint   clusterOffset;
    uint   clusterCount;
    uint   depth;
};

struct SnanGpuCluster           // 80 bytes
{
    float3 center;
    float  radius;
    float3 aabbMin;
    uint   vertexOffset;
    float3 aabbMax;
    uint   triangleOffset;
    int    refinedGroup;
    uint   parentGroup;
    uint   packedCounts;        // low 16: vertexCount, high 16: triangleCount
    uint   packedMeta;          // 0..15 material, 16..23 lodLevel, 24..31 flags
    float3 coneApex;
    uint   packedCone;          // int8x3 axis + int8 cutoff
};

// ---------------------------------------------------------------------------
// Renderer structures
// ---------------------------------------------------------------------------
struct NaniteInstance           // 128 bytes
{
    float4 world0;              // object->world 3x4 rows (column-vector form)
    float4 world1;
    float4 world2;
    float4 normal0;             // xyz inverse transpose. Row w components hold encoded snow projection and mirror sign.
    float4 normal1;
    float4 normal2;
    float maxScale;
    uint   assetIndex;
    uint   materialBase;
    uint   materialCount;
    uint   treeSupportSplit; // zero disables. Otherwise (global group boundary << 1) | supportIsUpper.
    uint   flags;
    uint   originalOffset;
    uint   originalCount;
};

struct InstanceBounds           // 24 bytes
{
    float4 worldSphere;
    uint   cellIndex;
    uint   condition;        // Absolute bit in CellMask, or zero for unconditional placements.
};

struct NaniteAsset              // 64 bytes
{
    float3 aabbMin;
    uint   levelOffset;
    float3 aabbMax;
    uint   levelCount;
    float4 lodSphere;
    uint   groupOffset;
    uint   groupCount;
    uint   clusterOffset;
    uint   clusterCount;
};

struct NaniteLevel              // 16 bytes: all groups of one DAG depth for one asset
{
    uint  groupListOffset;      // into SortedGroups[]
    uint  groupCount;
    float maxGroupError;        // max error of any group in the level (FLT_MAX for terminal)
    float minRefinedError;      // min error of any refined group referenced by the level's clusters (0 if leaf)
};

struct NaniteMaterial           // 32 bytes
{
    float4 baseColor;
    uint   flags;               // low 16: SnanMaterialFlags, high 16: diffuse Texture2DArray slice (0 = white fallback)
    uint   bucketAndNormal;     // low 16: bucket, high 16: normal atlas slice
    float  alphaThreshold;      // [0,1], used when MATERIAL_FLAG_ALPHA_TEST is set
    uint   specGlossHalf;       // f16x2 (specularStrength, glossiness)
};

#define MATERIAL_FLAG_ALPHA_TEST    1
#define MATERIAL_FLAG_DOUBLE_SIDED  2
#define MATERIAL_FLAG_FOLIAGE       32
#define MATERIAL_FLAG_ALPHA_BLEND   64
#define MATERIAL_FLAG_EXTERNAL_GLOW 128
#define MATERIAL_FLAG_PROJECTION_ALPHA 256
#define MATERIAL_FLAG_OWN_EMIT      512
#define MATERIAL_SLICE_SHIFT        16

uint MaterialFlags(NaniteMaterial m)        { return m.flags & 0xFFFF; }
uint MaterialDiffuseSlice(NaniteMaterial m) { return m.flags >> MATERIAL_SLICE_SHIFT; }

cbuffer NaniteFrameCB : register(b0)
{
    row_major float4x4 ViewProj;
    row_major float4x4 PrevViewProj;
    float4 FrustumPlanes[6];
    float3 CameraPos;
    float  ProjY;               // proj[1][1]
    float  ZNear;
    float  ZFar;
    float  ScreenWidth;
    float  ScreenHeight;
    float  ErrorThresholdPx;
    uint   ReverseZ;
    uint   EnableHiZ;
    uint   EnableBackfaceCone;
    uint   DebugMode;
    uint   PrevHiZValid;
    uint   HiZMipCount;
    uint   InstanceCount;
    float3 SunDir;              // direction towards the sun (normalized)
    float  FogDensity;          // FOG_MODE_EXP only
    float3 SunColor;
    float  AmbientStrength;
    float3 SkyColor;            // hemispherical ambient (up)
    uint   FogMode;             // FOG_MODE_EXP (viewer) or FOG_MODE_SKYRIM (live Skyrim BSFogProperty)
    float3 GroundColor;         // hemispherical ambient (down)
    float  FogNear;
    float3 FogColor;            // exp fog color / Skyrim fog near color
    float  FogFar;
    float3 FogFarColor;
    float  FogPower;
    float4 ClipPlane;           // world space: keep dot(float4(worldPos, 1), ClipPlane) >= 0
    uint   ChunkCapacity;
    uint   CandidateCapacity;
    uint   SurvivorCapacity;
    uint   VisibleTriCapacity;
    uint   Phase2InstanceCapacity;
    uint   EnableClipPlane;
    float  FogClamp;
    float  TerrainBlend;
    uint   StreamingEnabled;        // 1: GPU paged geometry streaming (GroupResidentBits gate the DAG cut)
    uint   StreamGroupWords;        // uint words per group bitmask
    uint   AssetResidentWordOffset; // first "asset fully resident" word in the residency buffer
    uint   UseAmbientMatrix;
    row_major float3x4 AmbientMatrix; // RGB rows in world space. No camera or object transform.
    float4 TerrainScaleBias; // World XY -> heightfield UV. Zero disables terrain shadows.
    float4 WindowGlow;       // rgb = night external-emittance window radiance, w = the game's sun shadow range (option 64)
    uint   InstanceMaskWordOffset; // Word offset in CellMask for per-instance live-3D exclusion bits (0 = disabled)
    float  NativeDetail;
    uint   GeometryOptions;       // 1 = wide placement limit, 2 = prediction, 4 = object handoff, 8 = lamps, 16 = specular masks, 64 = cover unshadowed native copies, 128 = some objects blend out
    uint   HasDistantSun;
    float4 FrameSun[4];           // DistantSunCB for the surfaces. In slot 4 they had no effect under ENB.
    float  DissolveWeight;        // of the objects in the third instance bit plane (option 128)
#if NANITE_INSPECT
    uint   InspectionMode;        // live overlay only, never changes the lit DAG cut
#else
    float  FramePad0;
#endif
    float  FrameSunBlend;         // from the previous sun map to this one, 1 = only this one
#if NANITE_WPO_CUTOFF
    float  TreeSwayDisableDist;   // world units, >0 = smooth fade to static past this distance (UE 5.8 WPO disable distance)
#else
    float  FramePad1;
#endif
    float4 FrameSunPrevious[4];
    float4 TreeWind;              // xy = normalized wind dir, z = sway amplitude (world units, 0 = off), w = time (s)
    float4 FoliageColorAdjust;    // x = treeBrightness, y = treeSaturation, z = grassBrightness, w = grassSaturation
    float4 ObjectColorAdjust;     // x = objectBrightness, y = objectSaturation, zw = unused
};

// Render distance follows the camera in world space. No dependency on
// player-cell index, camera heading, terrain height or simulation radius.
float NearLandWeight(float3 worldPos)
{
    return 1.0f - smoothstep(20480.0f, 22528.0f, length(worldPos.xy - CameraPos.xy));
}

// Finer needles moves both the regular and grazing-angle taps one mip closer.
// The software coverage test and the material pass must sample the same mip.
float NeedleFootprint(uint options, float standard)
{
    return (options & 8u) != 0u ? standard * 0.5f : standard;
}

float NearDetailWeight(float3 worldPos)
{
    // Cover the corners of the normal active grid even from the edge of
    // its middle cell. Ease down over the remainder of the visual ring.
    return NativeDetail * (1.0f - smoothstep(17408.0f, 22528.0f, length(worldPos.xy - CameraPos.xy)));
}

float3 EvaluateAmbient(float3 n, float legacySkyWeight)
{
    if (UseAmbientMatrix != 0u)
        return max(0.0f, mul(AmbientMatrix, float4(n, 1.0f)));
    return lerp(GroundColor, SkyColor, legacySkyWeight);
}

float3 AdjustFoliageColor(float3 color, float brightness, float saturation)
{
    if (brightness != 1.0f || saturation != 1.0f)
    {
        const float luma = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
        color = max(0.0f, lerp(luma.xxx, color, saturation)) * brightness;
    }
    return color;
}

#define FOG_MODE_EXP    0
#define FOG_MODE_SKYRIM 1

cbuffer NaniteDispatchCB : register(b1)
{
    uint Phase;                 // 1 or 2
    uint Param0;
    uint Param1;
    uint Param2;
    uint Param3;
    uint Param4;
    uint Param5;
    uint Param6;
};

// In a child world the parent has no native counterpart to hand off to.
// Reject a whole placement if its conservative XY bounds enter the footprint.
// This also covers the independent houses and quest trees (INVALID_CELL),
// and walls whose placement origin belongs to a neighbouring cell.
bool TouchesChild(float4 sphere, StructuredBuffer<uint> cells)
{
    float2 center = sphere.xy / 4096.0f + 128.0f;
    float radius = sphere.w / 4096.0f;
    int2 lo = max(0, (int2)floor(center - radius));
    int2 hi = min(255, (int2)floor(center + radius));
    bool hit = false;
    [loop] for (int y = lo.y; y <= hi.y && !hit; ++y)
    {
        [loop] for (int x = lo.x; x <= hi.x; ++x)
        {
            if ((cells[y * 8 + (x >> 5)] & (1u << (x & 31))) != 0u) continue;
            float2 d = max(0.0f, abs(center - (float2(x,y) + 0.5f)) - 0.5f);
            if (dot(d,d) <= radius * radius) { hit = true; break; }
        }
    }
    return hit;
}

// Inclusive full-resolution rectangle. Pick the finest stored level spanning up to four texels
// on each axis. The first level covers two pixels per axis, so shift by
// level+1. Odd trailing pixels are folded into the last texel.
// A partial pyramid cannot prove occlusion if the footprint still exceeds 4x4.
bool HiddenByHiZ(Texture2D<float> pyramid, uint2 pMin, uint2 pMax, float zClosest, bool reverseZ)
{
    if (any(pMin > pMax)) return true; // No covered pixel centers.
    if (HiZMipCount == 0u) return false;
    const uint2 span = pMax - pMin;
    const uint fine = firstbithigh(max(2u, max(span.x, span.y))) - 1u;
    const uint2 fineSpan = (pMax >> fine) - (pMin >> fine);
    const uint mip = clamp(fine + (any(fineSpan > 3u) ? 1u : 0u), 1u, HiZMipCount);
    const uint2 last = max(uint2(1, 1), uint2(ScreenWidth, ScreenHeight) >> mip) - 1u;
    const uint2 tMin = min(pMin >> mip, last);
    const uint2 tMax = min(pMax >> mip, last);
    if (any(tMax - tMin > 3u)) return false; // truncated pyramid
    float farthest = reverseZ ? 1.0f : 0.0f;
    [unroll]
    for (uint ty = 0; ty < 4; ++ty)
    {
        [unroll]
        for (uint tx = 0; tx < 4; ++tx)
        {
            const uint2 t = min(tMin + uint2(tx, ty), tMax);
            const float d = pyramid.Load(int3(t, mip - 1u));
            farthest = reverseZ ? min(farthest, d) : max(farthest, d);
        }
    }
    return reverseZ ? (zClosest < farthest) : (zClosest > farthest);
}

bool HiddenByHiZ(Texture2D<float> pyramid, uint2 pMin, uint2 pMax, float zClosest)
{
    return HiddenByHiZ(pyramid, pMin, pMax, zClosest, ReverseZ != 0);
}

// ---------------------------------------------------------------------------
// Decoding helpers (bit-exact with Quantization.h)
// ---------------------------------------------------------------------------
float Snorm16ToFloat(int v)
{
    return max(-1.0f, (float)v / 32767.0f);
}

float3 DecodeOctahedralSnorm16(uint packed)
{
    const int sx = ((int)(packed << 16)) >> 16;
    const int sy = ((int)packed) >> 16;
    float ox = Snorm16ToFloat(sx);
    float oy = Snorm16ToFloat(sy);
    const float oz = 1.0f - abs(ox) - abs(oy);
    if (oz < 0.0f)
    {
        const float oldX = ox;
        const float oldY = oy;
        ox = (1.0f - abs(oldY)) * (oldX >= 0.0f ? 1.0f : -1.0f);
        oy = (1.0f - abs(oldX)) * (oldY >= 0.0f ? 1.0f : -1.0f);
    }
    float3 n = float3(ox, oy, oz);
    const float len = sqrt(dot(n, n));
    if (len > 1e-8f)
    {
        n /= len;
    }
    return n;
}

float2 UnpackHalf2(uint packed)
{
    return float2(f16tof32(packed & 0xFFFF), f16tof32(packed >> 16));
}

float2 EncodeOctahedral(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    return n.z >= 0.0f ? n.xy
        : (1.0f - abs(n.yx)) * float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f);
}

float4 UnpackRgba8(uint packed)
{
    return float4(packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF, packed >> 24) / 255.0f;
}

uint ClusterVertexCount(SnanGpuCluster c)   { return c.packedCounts & 0xFFFF; }
uint ClusterTriangleCount(SnanGpuCluster c) { return c.packedCounts >> 16; }
uint ClusterMaterial(SnanGpuCluster c)      { return c.packedMeta & 0xFFFF; }
uint ClusterLodLevel(SnanGpuCluster c)      { return (c.packedMeta >> 16) & 0xFF; }
uint ClusterFlags(SnanGpuCluster c)         { return c.packedMeta >> 24; }

// int8x3 axis + int8 cutoff, meshopt_Bounds::cone_axis_s8 / cone_cutoff_s8 convention.
void UnpackCone(uint packed, out float3 axis, out int cutoffS8)
{
    const int ax = ((int)(packed << 24)) >> 24;
    const int ay = ((int)(packed << 16)) >> 24;
    const int az = ((int)(packed << 8)) >> 24;
    cutoffS8 = ((int)packed) >> 24;
    axis = float3(ax, ay, az) / 127.0f;
}

// ---------------------------------------------------------------------------
// Transform helpers
// ---------------------------------------------------------------------------
float3 TransformPoint(NaniteInstance inst, float3 p)
{
    const float4 p1 = float4(p, 1.0f);
    return float3(dot(inst.world0, p1), dot(inst.world1, p1), dot(inst.world2, p1));
}

#if NANITE_WPO_CUTOFF
float TreeSwayFade(NaniteInstance inst)
{
    if (TreeSwayDisableDist <= 1e-3f) return 1.0f;
    const float2 originXY = float2(inst.world0.w, inst.world1.w);
    return 1.0f - smoothstep(TreeSwayDisableDist * 0.80f, TreeSwayDisableDist, length(originXY - CameraPos.xy));
}

float TreeSwayPad(NaniteInstance inst)
{
    if ((inst.flags & INSTANCE_FLAG_TREE_SWAY) == 0u || TreeWind.z <= 0.0f) return 0.0f;
    return 1.6f * TreeWind.z * TreeSwayFade(inst);
}
#endif

// Smooth, root-pinned wind sway for distant 3D TREE placements. Uses only the quantized placement
// origin and world position so adjacent LOD clusters move in lockstep without seams.
float3 ApplyTreeSway(NaniteInstance inst, float3 worldPos, float vertexAlpha, bool isTreeLeaf)
{
    const float amp = TreeWind.z;
    if (amp <= 0.0f) return worldPos;
    const float3 origin = float3(inst.world0.w, inst.world1.w, inst.world2.w);
    const float heightAboveBase = max(0.0f, worldPos.z - origin.z);
    if (heightAboveBase <= 1.0f) return worldPos;
#if NANITE_WPO_CUTOFF
    const float wpoFade = TreeSwayFade(inst);
    if (wpoFade <= 0.0f) return worldPos;
#endif
    const float distFade = 1.0f - smoothstep(48000.0f, 80000.0f, length(worldPos.xy - CameraPos.xy));
    if (distFade <= 0.0f) return worldPos;
    const float h = saturate(heightAboveBase / 900.0f);
    const float bend = h * h;
    const float2 windDir = TreeWind.xy;
    const float2 perpDir = float2(-windDir.y, windDir.x);
    const float t = TreeWind.w;
    const int2 cellKey = (int2)round(origin.xy * 0.125f);
    const uint hash = HashU32(asuint(cellKey.x) ^ (HashU32(asuint(cellKey.y)) * 0x9e3779b9u));
    const float phase = float(hash & 65535u) * (6.2831853f / 65536.0f);
    const float freqScale = 0.85f + 0.30f * float((hash >> 16u) & 255u) * (1.0f / 255.0f);
    const float gustWave = 0.65f + 0.35f * sin(t * 0.55f - dot(origin.xy, windDir) * 0.00055f);
    const float primary = sin(t * 1.15f * freqScale + phase) + 0.35f * sin(t * 2.35f * freqScale + phase * 1.7f);
    const float crossSway = 0.30f * sin(t * 0.88f * freqScale + phase * 2.3f + 1.1f);
#if NANITE_WPO_CUTOFF
    const float scaledAmp = amp * distFade * wpoFade * gustWave;
#else
    const float scaledAmp = amp * distFade * gustWave;
#endif
    float2 deltaXY = (windDir * (primary * 0.72f + 0.28f) + perpDir * crossSway) * (scaledAmp * bend);
    float deltaZ = -abs(primary) * (scaledAmp * bend * 0.06f);
    if (isTreeLeaf)
    {
        const float flutterMask = saturate(h * 1.4f) * (0.45f + 0.55f * vertexAlpha);
        const float leafPhase = dot(worldPos, float3(0.037f, 0.029f, 0.053f)) + phase;
        const float f1 = sin(t * 3.1f * freqScale + leafPhase);
        const float f2 = cos(t * 2.4f * freqScale + leafPhase * 1.37f);
        deltaXY += (windDir * f1 + perpDir * (f2 * 0.7f)) * (scaledAmp * 0.22f * flutterMask);
        deltaZ += f2 * (scaledAmp * 0.10f * flutterMask);
    }
    return worldPos + float3(deltaXY, deltaZ);
}

// Shared D3D screen coordinates in units of 1/256 pixel. Match the
// viewport multiply-add in both rasterization and attribute reconstruction.
float2 SnapRasterPosition(float2 ndc)
{
    const float2 scale = float2(ScreenWidth, ScreenHeight) * 128.f;
    const float2 signedScale = float2(scale.x, -scale.y);
    return round(mad(ndc, signedScale, scale));
}

static const float DepthPullFadeStart = 24000.0f;
static const float DepthPullFadeEnd = 32000.0f;
float ObjectDepthPull(float3 worldPos)
{
    return 0.002f * (1.0f - smoothstep(DepthPullFadeStart, DepthPullFadeEnd, length(worldPos - CameraPos)));
}

float4 ObjectClip(float3 worldPos)
{
    float4 position = mul(float4(worldPos, 1.0f), ViewProj);
    // Beyond its own shadow range the game's copy of an object takes no shadow. Ours has the same shape
    // and must win there: move its depth, and only that, a little closer.
    [branch] if (GeometryOptions & 64u)
    {
        const float closer = ObjectDepthPull(worldPos);
        position.z += mul(float4(CameraPos, 1.0f), ViewProj).z * closer / (1.0f - closer);
    }
    return position;
}

float3 TransformNormal(NaniteInstance inst, float3 n)
{
    return float3(dot(inst.normal0.xyz, n), dot(inst.normal1.xyz, n), dot(inst.normal2.xyz, n));
}

uint LinearGroupIndex(uint3 groupId)
{
    return groupId.y * NANITE_DISPATCH_ROW_GROUPS + groupId.x;
}

uint EmitGroupIndex(uint3 groupId)
{
#if NANITE_INDEXED
    return groupId.y * NANITE_INDEX_ROW_GROUPS + groupId.x;
#else
    return LinearGroupIndex(groupId);
#endif
}

// ---------------------------------------------------------------------------
// LOD: rotationally invariant screen-space error (clusterlod.h boundsError),
// with the mesh-space bounds scaled by the instance transform.
// ---------------------------------------------------------------------------
float ProjectedErrorPx(float3 centerLocal, float radiusLocal, float errorLocal, NaniteInstance inst)
{
    const float3 worldCenter = TransformPoint(inst, centerLocal);
    const float  worldRadius = radiusLocal * inst.maxScale;
    const float  worldError = errorLocal * inst.maxScale;
    const float  d = length(worldCenter - CameraPos) - worldRadius;
    return (worldError / max(d, ZNear)) * (ProjY * 0.5f * ScreenHeight);
}

// ---------------------------------------------------------------------------
// Culling helpers
// ---------------------------------------------------------------------------
bool SphereInFrustum(float3 c, float r)
{
#ifdef NANITE_REUSE
    // DistantReuse.h: planes 0 and 1 bound one section of the view. Also keep what is close to the
    // camera (WindowGlow.w) and what lies outside the stored coverage (ClipPlane, in clip space).
    const float4 p = float4(c, 1.0f);
    bool vertical = true;
    [unroll] for (uint j = 2; j < 6; ++j)
        vertical = vertical && dot(FrustumPlanes[j], p) >= -r;
    bool horizontal = dot(FrustumPlanes[0], p) >= -r && dot(FrustumPlanes[1], p) >= -r;
    [branch] if ((GeometryOptions & 32u) != 0u && vertical && !horizontal)
    {
        const float4 q = mul(p, ViewProj);
        const float2 f = ProjY * float2(ScreenHeight / ScreenWidth, 1.0f);
        const float2 dr = r * sqrt(f * f + 1.01f);
        horizontal = abs(q.x) <= q.w + dr.x &&
            (q.w - r <= WindowGlow.w ||
             q.x - dr.x <= ClipPlane.x * q.w || q.x + dr.x >= ClipPlane.y * q.w ||
             q.y - dr.y <= ClipPlane.z * q.w || q.y + dr.y >= ClipPlane.w * q.w);
    }
    return vertical && horizontal;
#else
    [unroll]
    for (uint i = 0; i < 6; ++i)
    {
        if (dot(FrustumPlanes[i].xyz, c) + FrustumPlanes[i].w < -r)
        {
            return false;
        }
    }
    return true;
#endif
}

#endif // SNAN_NANITE_COMMON_HLSLI
