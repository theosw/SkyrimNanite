// SkyrimNanite - distant-world composite into Skyrim's G-buffer (vs_5_0 / ps_5_0).
//
// The distant Nanite world is rasterized into private targets with a private Reverse-Z D32_FLOAT depth buffer
// (zero Z-fighting out to the far plane). This single fullscreen pass then binds Skyrim's own targets and
// Skyrim's native depth-stencil (LESS_EQUAL or reversed GREATER_EQUAL, depth write ON):
//   * background pixels (private Reverse-Z depth == 0) are discarded,
//   * every other pixel reconstructs its camera-relative position from the private Reverse-Z depth and
//     re-projects it with Skyrim's own (jittered) view-projection to produce the exact SV_Depth Skyrim would
//     have written, so the hardware depth test keeps every active-grid / terrain-LOD pixel in front of it,
//   * lit HDR color, encoded view-space normal and screen-space motion are written into Skyrim's targets.
// Skyrim depth is read only with the DSV detached. The optional native tie
// precheck runs once, before any of the three borrowed targets can change.
//
// Compile-time defines select the bound target set (outputs are packed in slot order):
//   COMPOSITE_NORMAL = 1 -> normal target bound after main color
//   COMPOSITE_MOTION = 1 -> motion target bound after main color (and after normal when present)

#ifndef COMPOSITE_NORMAL
#define COMPOSITE_NORMAL 0
#endif
#ifndef COMPOSITE_MOTION
#define COMPOSITE_MOTION 0
#endif

#if REPAIR_WATER_HORIZON
cbuffer NaniteCompositeCB : register(b7)
#else
cbuffer NaniteCompositeCB : register(b0)
#endif
{
    row_major float4x4 InvViewProjRel;      // inverse of the private Reverse-Z view-projection (camera-relative)
    row_major float4x4 SkyViewProjRel;      // Skyrim jittered view-projection (camera-relative, native Z)
    row_major float4x4 SkyCurUnjitteredRel; // Skyrim current unjittered view-projection (camera-relative)
    row_major float4x4 SkyPrevUnjitteredRel;// Skyrim previous unjittered view-projection, posAdjust delta folded in
    row_major float4x4 WorldToView;         // world -> view rotation (normal encoding)
    float2 ViewportOrigin;
    float2 ViewportSize;
    float  MaxDepth;                        // keep standard-Z results in front of sky at 1
    float  SourceScaleX;
    float  SourceScaleY;
    float  MinDepth;                        // keep reverse-Z results in front of sky / unowned mask at 0
    float4 LodWaterDepth; // NDC plane coefficients xyz, depth tolerance w (zero disables)
    uint GrassOnly;       // the installed renderer already lit every other surface
    uint3 CompositePad;
    float4 ScreenShade;   // sun shadow strength, occlusion exponent, scene depth a and b (b = 0 without scene depth)
    float4 ScreenSun;     // unit direction towards the sun, pixels per unit at view depth 1
    float4 PrivateDepth;  // private depth a and b, z = 1 with the sun map, w = sky light lost under full cover
    float4 ShadeSun[4];   // DistantSunCB, camera-relative
    float4 CellWaterEye;  // world-space eye, depth tolerance w (zero disables)
    float4 CellWaterDepth; // native depth is 1 + x + y / view depth
};

Texture2D<float4> DistantColor  : register(t0);
Texture2D<float4> DistantNormal : register(t1);
Texture2D<float>  DistantDepth  : register(t2);
Texture2D<float>  OwnedDepth    : register(t3);
Texture2D<float>  CurrentDepth  : register(t4);
#if PACKED_PRECHECK
Texture2D<uint>   FogMask       : register(t5);

bool TestMask(uint2 q)
{
    const uint bit = (q.x & 1u) + (q.y & 1u) * 2u;
    return (FogMask.Load(int3(q >> 1u, 0)) & (1u << bit)) != 0u;
}
#else
Texture2D<float4> BeforeFog     : register(t5);
#endif
Texture2D<float>  PostZ         : register(t6);
Texture2D<float>  CellWater     : register(t11); // world height of the native water, one texel per exterior cell

float4 VSFullscreen(uint id : SV_VertexID) : SV_Position
{
    const float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
}

// Lambert azimuthal (spheremap) view-space normal encoding used by Skyrim's normal/TAA/SSR target.
float2 EncodeViewNormal(float3 n)
{
    // Guard the pole without flattening the entire negative hemisphere.
    return n.xy / sqrt(8.0f * max(1.0e-6f, 1.0f + n.z)) + 0.5f;
}

struct CompositeOut
{
    float4 color  : SV_Target0;
#if COMPOSITE_NORMAL
    float4 normal : SV_Target1;
#if COMPOSITE_MOTION
    float2 motion : SV_Target2;
#endif
#elif COMPOSITE_MOTION
    float2 motion : SV_Target1;
#endif
#if COMPOSITE_OWNERSHIP
#if COMPOSITE_NORMAL && COMPOSITE_MOTION
    float owned : SV_Target3;
#elif COMPOSITE_NORMAL || COMPOSITE_MOTION
    float owned : SV_Target2;
#else
    float owned : SV_Target1;
#endif
#endif
    float  depth  : SV_Depth;
};

float4 Reproject(float2 center, float revZ, out float3 rel)
{
    const float2 uv = (center - ViewportOrigin) / ViewportSize;
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 h = mul(float4(ndc, revZ, 1.0f), InvViewProjRel);
    rel = h.xyz / h.w;
    return mul(float4(rel, 1.0f), SkyViewProjRel);
}

#if INSPECTION_WIPE
// Final framebuffer pixels, after host lighting, AO, image fog and temporal filtering.
// Inspection uses its own CB upload. ScreenShade.xy = split and feather in output pixels,
// ScreenShade.zw = ownership and overdraw flags, ScreenSun.xy = reciprocal output size.
float4 PSInspection(float4 pos : SV_Position) : SV_Target0
{
    const float x = pos.x - ScreenShade.x;
    const float width = ScreenShade.y;
    float weight = 1.f;
    if (ScreenShade.x > 0.f)
    {
        if (width <= 0.f && x >= -1.f && x < 1.f)
            return float4(0.92f, 0.95f, 1.f, 0.65f);
        weight = width > 0.f ? smoothstep(-width * 0.5f, width * 0.5f, x) : step(0.f, x);
        if (weight <= 0.f) discard;
    }
    const float2 center = floor(ViewportOrigin + pos.xy * ScreenSun.xy * ViewportSize) + 0.5f;
    const int3 pixel = int3(center, 0);
    const int3 texel = int3(center * float2(SourceScaleX, SourceScaleY), 0);
    const float4 marked = DistantColor.Load(texel);
    const float z = DistantDepth.Load(texel);
    // Land and grass run after meshlets. Only display the actual private winner.
    // SV_Position and the stored hardware depth can differ by a few ulps.
    if (z <= 0.f || marked.a <= 0.f || (ScreenShade.w == 0.f && abs(marked.a - z) > z * 1.e-6f)) discard;
    if (ScreenShade.z != 0.f)
    {
        if (OwnedDepth.Load(pixel) <= 0.f) discard;
    }
    else
    {
        // The native material resolve has no spare ownership attachment.
        float3 rel;
        const float4 clip = Reproject(center, z, rel);
        const float projected = clamp(clip.z / clip.w, MinDepth, MaxDepth);
        if (abs(CurrentDepth.Load(pixel) - projected) > 1.f / 16777215.f) discard;
    }
    return float4(marked.rgb, weight);
}
#endif

#if SCREEN_SHADE
#define DISTANT_SUN_FILTER_ONLY
#define DISTANT_SUN_ROWS ShadeSun
#include "DistantSun.hlsli"
#if SCREEN_SHADE_NEAR_SHADOWS
cbuffer NearShadowCB : register(b1)
{
    row_major float4x4 NearRelToLight[3];
    float4 NearUvBounds[3];
    float4 NearCascadeParams[3]; // x=startSplit, y=endSplit, z=texelWorldSize, w=arraySlice
    float4 NearShadowMeta;       // x=maxSplitDistance, y=rcpTexW, z=rcpTexH, w=shadowStrength
    uint   NearCascadeCount;
    uint   NearShadowFlags;      // bit0=isArray
    float2 NearShadowPad;
};
Texture2D<float>         NearShadowAtlas  : register(t8);
Texture2DArray<float>    NearShadowArray  : register(t9);
SamplerComparisonState   NearShadowCmp    : register(s1);

float SampleNearCascadePcf(uint idx, float3 rel, float3 normal, out bool inside)
{
    const float4 params = NearCascadeParams[idx];
    const float4 bounds = NearUvBounds[idx];
    const float3 biasedRel = rel + normal * (params.z * 1.5f);
    const float3 ls = mul(float4(biasedRel, 1.0f), NearRelToLight[idx]).xyz;
    inside = all(ls.xy >= bounds.xy) && all(ls.xy <= bounds.zw) && ls.z > 0.0f && ls.z < 1.0f;
    if (!inside)
        return 1.0f;
    const float cmpZ = saturate(ls.z - 0.00045f);
    const float2 ts = NearShadowMeta.yz;
    [branch] if ((NearShadowFlags & 1u) != 0u)
    {
        const float slice = params.w;
        const float c0 = NearShadowArray.SampleCmpLevelZero(NearShadowCmp, float3(ls.xy, slice), cmpZ);
        const float c1 = NearShadowArray.SampleCmpLevelZero(NearShadowCmp, float3(ls.xy + float2(ts.x, 0.0f), slice), cmpZ);
        const float c2 = NearShadowArray.SampleCmpLevelZero(NearShadowCmp, float3(ls.xy - float2(ts.x, 0.0f), slice), cmpZ);
        const float c3 = NearShadowArray.SampleCmpLevelZero(NearShadowCmp, float3(ls.xy + float2(0.0f, ts.y), slice), cmpZ);
        const float c4 = NearShadowArray.SampleCmpLevelZero(NearShadowCmp, float3(ls.xy - float2(0.0f, ts.y), slice), cmpZ);
        return (c0 * 4.0f + c1 + c2 + c3 + c4) * 0.125f;
    }
    const float c0 = NearShadowAtlas.SampleCmpLevelZero(NearShadowCmp, ls.xy, cmpZ);
    const float c1 = NearShadowAtlas.SampleCmpLevelZero(NearShadowCmp, ls.xy + float2(ts.x, 0.0f), cmpZ);
    const float c2 = NearShadowAtlas.SampleCmpLevelZero(NearShadowCmp, ls.xy - float2(ts.x, 0.0f), cmpZ);
    const float c3 = NearShadowAtlas.SampleCmpLevelZero(NearShadowCmp, ls.xy + float2(0.0f, ts.y), cmpZ);
    const float c4 = NearShadowAtlas.SampleCmpLevelZero(NearShadowCmp, ls.xy - float2(0.0f, ts.y), cmpZ);
    return (c0 * 4.0f + c1 + c2 + c3 + c4) * 0.125f;
}

float SampleNearCascadeShadow(float3 rel, float3 normal, float viewDepth)
{
    if (NearCascadeCount == 0u || NearShadowMeta.x <= 0.0f || viewDepth >= NearShadowMeta.x)
        return 1.0f;
    uint primary = 0u;
    if (NearCascadeCount > 1u && viewDepth >= NearCascadeParams[0].y)
        primary = 1u;
    if (NearCascadeCount > 2u && viewDepth >= NearCascadeParams[1].y)
        primary = 2u;

    bool inside = false;
    float vis = SampleNearCascadePcf(primary, rel, normal, inside);
    if (!inside && primary + 1u < NearCascadeCount)
    {
        primary += 1u;
        vis = SampleNearCascadePcf(primary, rel, normal, inside);
    }
    if (!inside)
        return 1.0f;

    [branch] if (primary + 1u < NearCascadeCount)
    {
        const float nextStart = NearCascadeParams[primary + 1u].x;
        const float curEnd = NearCascadeParams[primary].y;
        if (viewDepth > nextStart && curEnd > nextStart + 1.0f)
        {
            bool nextInside = false;
            const float nextVis = SampleNearCascadePcf(primary + 1u, rel, normal, nextInside);
            if (nextInside)
            {
                const float blend = smoothstep(nextStart, curEnd, viewDepth);
                vis = lerp(vis, nextVis, blend);
            }
        }
    }
    const float fade = 1.0f - smoothstep(NearShadowMeta.x * 0.88f, NearShadowMeta.x, viewDepth);
    return lerp(1.0f, vis, fade);
}
#endif
// ENB shadows and occludes the game's own objects while it draws them, so a later
// draw gets neither. Work both out from depth and darken our private colour, before
// any other pass reads it. Fitted offline to the game's objects under Nolvus' preset.
float ViewDepth(int2 p)
{
    const float rev = DistantDepth.Load(int3(p, 0));
    float w = rev > 0.0f ? PrivateDepth.y / (rev - PrivateDepth.x) : 1.0e9f;
    if (ScreenShade.w != 0.0f)
        w = min(w, ScreenShade.w / (CurrentDepth.Load(int3(p, 0)) - ScreenShade.z));
    return w;
}

// From the pixel to its nearer neighbour along one screen axis, toward +axis.
// bend is near 0 on a smooth surface and above 1 across leaves and edges.
float3 SurfaceStep(float2 center, int2 axis, float3 rel, inout float bend)
{
    const float revA = DistantDepth.Load(int3((int2)center - axis, 0));
    const float revB = DistantDepth.Load(int3((int2)center + axis, 0));
    if (revA <= 0.0f || revB <= 0.0f)
    {
        bend = 2.0f;
        return 0.0f;
    }
    float3 a, b;
    Reproject(center - float2(axis), revA, a);
    Reproject(center + float2(axis), revB, b);
    bend = max(bend, length(a + b - 2.0f * rel) / max(length(b - a), 0.001f));
    a = rel - a;
    b = b - rel;
    return dot(a, a) < dot(b, b) ? a : b;
}

float4 PSScreenShade(float4 svPos : SV_Position) : SV_Target0
{
    const int2 pixel = (int2)svPos.xy;
    const float revZ = DistantDepth.Load(int3(pixel, 0));
    if (revZ <= 0.0f)
        discard;
    float3 rel;
    const float4 clip = Reproject(svPos.xy, revZ, rel);
    const float w = clip.w;
    // The native effect has faded out at the edge of its own range.
    const float fade = saturate((40000.0f - length(rel)) / 15000.0f);
    if (fade <= 0.0f || ViewDepth(pixel) < w * 0.999f)
        discard;
    const float noise = frac(52.9829189f * frac(dot(float2(pixel), float2(0.06711056f, 0.00583715f))));

    float shadow = 0.0f;
    [branch] if (ScreenShade.x > 0.0f)
    {
        const float4 ray = mul(float4(ScreenSun.xyz * (300.0f + 0.05f * w), 0.0f), SkyViewProjRel);
        const float bias = w * 0.0015f + 2.0f;
        [loop] for (uint i = 0u; i < 8u; ++i)
        {
            const float4 q = clip + ray * ((i + noise) / 8.0f);
            if (q.w <= 1.0f)
                break;
            const float2 uv = q.xy / q.w * float2(0.5f, -0.5f) + 0.5f;
            if (any(uv != saturate(uv)))
                break;
            const int2 at = (int2)min(uv * ViewportSize, ViewportSize - 1.0f);
            const float gap = q.w - ViewDepth(at);
            if (gap > bias && gap < 150.0f + bias && any(at != pixel))
            {
                const float t = i / 8.0f;
                shadow = 1.0f - t * t * t * t;
                break;
            }
        }
    }

    // A face turned away from the sun has no sunlight to lose. Leaves have no such
    // face at this size and let light through, so they keep the plain shadow.
    [branch] if (shadow > 0.0f)
    {
        float bend = 0.0f;
        float3 n = cross(SurfaceStep(svPos.xy, int2(1, 0), rel, bend), SurfaceStep(svPos.xy, int2(0, 1), rel, bend));
        n *= dot(n, rel) > 0.0f ? -1.0f : 1.0f;
        const float facing = saturate((dot(n, ScreenSun.xyz) / max(length(n), 1.0e-6f) + 0.1f) / 0.4f);
        shadow *= lerp(facing, 1.0f, saturate(bend - 0.5f));
        // Nor has one the sun map already keeps in shadow. Same fade as DistantSunLight.
        const float3 p = SunClip(rel);
        [branch] if (PrivateDepth.z > 0.0f && max(abs(p.x), abs(p.y)) < 0.99f && p.z > 0.0f && p.z < 1.0f)
            shadow *= lerp(1.0f, FilterDistantSun(p), (1.0f - smoothstep(17408.0f, 22528.0f, length(rel))) *
                                                      smoothstep(0.04f, 0.10f, ScreenSun.z));
    }

    float open = 1.0f;
    [branch] if (ScreenShade.y > 0.0f)
    {
        const float radius = 160.0f;
#if SCREEN_SHADE_NEAR_SHADOWS
        // Cap foreground AO disk spread to prevent 400x400 px L1/L2 cache thrashing on Ring-0 boulders.
        const float spread = clamp(ScreenSun.w * radius / w, 2.0f, 48.0f);
#else
        const float spread = clamp(ScreenSun.w * radius / w, 2.0f, 200.0f);
#endif
        const float ring = frac(noise * 7.31f + 0.37f);
        float covered = 0.0f;
        [unroll] for (uint a = 0u; a < 4u; ++a)
        {
            float s, c;
            sincos(6.2831853f * (a + noise) / 4.0f, s, c);
            [unroll] for (uint j = 0u; j < 2u; ++j)
            {
                const float r = spread * (j + 0.3f + 0.7f * ring) * 0.5f;
                const int2 at = clamp((int2)(float2(pixel) + float2(c, s) * r), 0, (int2)ViewportSize - 1);
                const float gap = w - ViewDepth(at);
                const float across = r * w / ScreenSun.w;
                const float height = max(sqrt(max(radius * radius - across * across, 0.0f)), 0.001f);
                covered += gap < 2.0f * radius ? saturate((gap + height) / (2.0f * height)) : 0.5f;
            }
        }
        open = pow(max(1.0f - saturate(covered * 0.25f - 1.0f), 1.0e-3f), ScreenShade.y);
    }
#if SCREEN_SHADE_NEAR_SHADOWS
    float nearDarken = 0.0f;
    float nearCoverage = 0.0f;
    [branch] if (NearCascadeCount > 0u && NearShadowMeta.x > 0.0f && NearShadowMeta.w > 0.0f && w < NearShadowMeta.x)
    {
        nearCoverage = 1.0f - smoothstep(NearShadowMeta.x * 0.85f, NearShadowMeta.x, w);
        float3 worldN = DistantNormal.Load(int3(pixel, 0)).xyz * 2.0f - 1.0f;
        const float nLenSq = dot(worldN, worldN);
        worldN = nLenSq > 1.0e-4f ? worldN * rsqrt(nLenSq) : ScreenSun.xyz;
        const float sunFacing = saturate((dot(worldN, ScreenSun.xyz) + 0.08f) / 0.35f);
        const float cascadeVis = SampleNearCascadeShadow(rel, worldN, w);
        nearDarken = (1.0f - cascadeVis) * sunFacing * NearShadowMeta.w;
        // Guard against removing direct sunlight twice when DistantSunLight already shadowed this
        // surface during NaniteDraw.hlsl (matches the screen-shadow DistantSun guard above).
        const float3 pSun = SunClip(rel);
        [branch] if (nearDarken > 0.0f && PrivateDepth.z > 0.0f &&
                     max(abs(pSun.x), abs(pSun.y)) < 0.99f && pSun.z > 0.0f && pSun.z < 1.0f)
        {
            nearDarken *= lerp(1.0f, FilterDistantSun(pSun),
                               (1.0f - smoothstep(17408.0f, 22528.0f, length(rel))) *
                               smoothstep(0.04f, 0.10f, ScreenSun.z));
        }
    }
#endif
    // ENB takes sky light away under trees and roofs, but only from what the game draws near the camera.
    // The sun map seen from well above the surface is a fair measure of that cover.
    [branch] if (PrivateDepth.w > 0.0f)
    {
        const float3 p = SunClip(rel);
#if SCREEN_SHADE_NEAR_SHADOWS
        // Inside native cascade range, real directional shadow cascades + AO handle near-field occlusion,
        // avoiding 68 uncached DistantSunDepth loads per foreground pixel under MinRing=0.
        const float weight = PrivateDepth.w * (1.0f - smoothstep(17408.0f, 22528.0f, length(rel))) * (1.0f - nearCoverage);
#else
        const float weight = PrivateDepth.w * (1.0f - smoothstep(17408.0f, 22528.0f, length(rel)));
#endif
        [branch] if (weight > 0.0f && max(abs(p.x), abs(p.y)) < 0.9f && p.z > 0.0f && p.z < 1.0f)
        {
            const float reach = 1600.0f;
            float sky = 0.0f;
            [loop] for (uint i = 0u; i < 16u; ++i)
            {
                float s, c;
                sincos(2.3999632f * (i + 16.0f * noise), s, c);
                const float r = reach * sqrt((i + 0.5f) / 16.0f);
                const float3 q = SunClip(rel + float3(c * r, s * r, reach));
                sky += q.z <= 0.0f ? 1.0f : FilterDistantSun(q);
            }
            // About a fifth of what a sunlit surface shows is sky light.
            open *= 1.0f - weight * (1.0f - sky / 16.0f) * lerp(1.0f, 0.2f, FilterDistantSun(p));
        }
    }
#if SCREEN_SHADE_NEAR_SHADOWS
    const float totalShadow = max(shadow * ScreenShade.x, nearDarken);
    const float light = lerp(1.0f, open * (1.0f - totalShadow), fade);
#else
    const float light = lerp(1.0f, open * (1.0f - shadow * ScreenShade.x), fade);
#endif
    return float4(light.xxx, 1.0f);
}
#endif

CompositeOut PSComposite(float4 svPos : SV_Position)
{
    // All attributes must come from the same surface. Filtering across a
    // foreground edge would mix sky colour with a nonzero distant depth.
    const int3 texel = int3((int2)(svPos.xy * float2(SourceScaleX, SourceScaleY)), 0);
    const float revZ = DistantDepth.Load(texel);
    if (revZ <= 0.0f)
    {
        discard;            // no distant geometry: keep Skyrim's sky / foreground untouched
    }
    [branch] if (GrassOnly != 0u)
    {
        if (DistantColor.Load(texel).a != 0.0f) discard;
    }

#if PACKED_PRECHECK && !REPAIR_WATER_HORIZON
    // Keep the same native pixel in the main MRTs, the two scene copies
    // and the ownership map. Skipping only the final color would let the
    // later water or fog pass pick up a different depth owner.
    if (TestMask((uint2)svPos.xy))
        discard;
#endif
    float3 rel;
    const float4 skyClip = Reproject(svPos.xy, revZ, rel);

    CompositeOut o;
    const float4 winner = DistantColor.Load(texel);
    o.color = float4(winner.rgb, winner.a == 0.0f ? 1.0f : winner.a);
    o.depth = clamp(skyClip.z / skyClip.w, MinDepth, MaxDepth);
#if COMPOSITE_OWNERSHIP
    // Only private R32_FLOAT ownership uses the sign bit. The hardware
    // depth test, borrowed color and native alpha keep their original values.
    o.owned = winner.a == 0.0f ? -o.depth : o.depth;
#endif
#if COMPOSITE_NORMAL
    const float3 worldN = normalize(DistantNormal.Load(texel).xyz * 2.0f - 1.0f);
    const float3 viewN = normalize(mul(worldN, (float3x3)WorldToView));
    // CS packs its early water coverage into B. Clearing B in this
    // depth-tested MRT also occludes water behind a winning surface.
    o.normal = float4(EncodeViewNormal(viewN), 0.0f, 0.0f);
#endif
#if COMPOSITE_MOTION
    const float4 cur = mul(float4(rel, 1.0f), SkyCurUnjitteredRel);
    const float4 prev = mul(float4(rel, 1.0f), SkyPrevUnjitteredRel);
    o.motion = float2(-0.5f, 0.5f) * (cur.xy / cur.w - prev.xy / prev.w);
#endif
    return o;
}

// The depth snapshots have no color attachment. Reuse the same projection
// and rejection rules, allowing FXC to remove all color loads and outputs.
float PSDepthCopy(float4 svPos : SV_Position) : SV_Depth
{
    return PSComposite(svPos).depth;
}

bool HitsWaterCell(int2 cell, float3 ray, float z, bool adjacent)
{
    if (any(cell < 0) || any(cell > 255))
        return false;
    const float height = CellWater.Load(int3(cell, 0)) - CellWaterEye.z;
    if (!(height < 0.0f && abs(z - CellWaterDepth.y * ray.z / height) <= CellWaterEye.w))
        return false;
    if (!adjacent)
        return true;
    // A neighbouring plane can explain a rounded depth only if the ray
    // actually hits its quad. Never extend a river across a dry bank.
    const float2 hit = CellWaterEye.xy + ray.xy * (height / ray.z);
    return all((int2)floor(hit / 4096.0f) + 128 == cell);
}

// The sea has one height per worldspace, rivers and lakes one per cell.
bool OnCellWater(float3 ray, float mainZ)
{
    bool onWater = false;
    [branch] if (CellWaterEye.w > 0.0f && ray.z < 0.0f)
    {
        const float z = (mainZ - 1.0f) - CellWaterDepth.x;
        const float2 offset = ray.xy * (CellWaterDepth.y / z);
        const float2 grid = (CellWaterEye.xy + offset) / 4096.0f;
        const int2 cell = (int2)floor(grid) + 128;
        onWater = HitsWaterCell(cell, ray, z, false);
        // At a cell edge, D24 projection error can select the dry side or the
        // next step in the river. Bound the search by the same depth tolerance,
        // using the larger XY displacement at the far end of that interval.
        [branch] if (!onWater && -z > CellWaterEye.w)
        {
            const float2 radius = abs(offset) * (CellWaterEye.w / (-z - CellWaterEye.w)) / 4096.0f;
            const float2 center = frac(grid) - 0.5f;
            const int2 delta = abs(center) + radius >= 0.5f ? (int2)sign(center) : 0;
            [branch] if (delta.x != 0)
                onWater = HitsWaterCell(cell + int2(delta.x, 0), ray, z, true);
            [branch] if (delta.y != 0 && !onWater)
                onWater = HitsWaterCell(cell + int2(0, delta.y), ray, z, true);
            [branch] if (all(delta != 0) && !onWater)
                onWater = HitsWaterCell(cell + delta, ray, z, true);
        }
    }
    return onWater;
}

// A pre-water snapshot can be clear where the main DSV already contains
// water. A submerged rock must not replace that background just because it
// passes the snapshot's own depth test. The main MRT records only winners,
// in standard Z before rounding. Grass uses the sign bit for the fog pass.
// For PostZCopy (the pre-water depth snapshot), also propagate Nanite's depth
// behind distant native overlays (>= 6000 units, such as DynDOLOD glow windows
// that skipped Z-prepass). Exclude native LOD water from this exception:
// a submerged rock behind the surface can make deep water appear shallow.
float PSVisibleDepth(float4 svPos : SV_Position) : SV_Depth
{
    const int3 pixel = int3((int2)svPos.xy, 0);
    const float depth = abs(OwnedDepth.Load(pixel));
    if (depth > 0.0f)
        return depth;
    const float mainZ = CurrentDepth.Load(pixel);
    const float revZ = DistantDepth.Load(int3((int2)(svPos.xy * float2(SourceScaleX, SourceScaleY)), 0));
    const float projB = SkyViewProjRel._44 - SkyViewProjRel._43;
    if (MinDepth == 0.0f && revZ > 0.0f && mainZ > 0.0f && mainZ < MaxDepth && projB > 0.0f)
    {
        float3 rel;
        const float4 projected = Reproject(svPos.xy, revZ, rel);
        if (projected.w >= 6000.0f)
        {
            const float candZ = clamp(projected.z / projected.w, 0.0f, MaxDepth);
            const uint current = (uint)round(mainZ * 16777215.0f);
            const uint candidate = (uint)round(candZ * 16777215.0f);
            const float invMainW = rcp(projected.w) + (candZ - mainZ) / projB;
            if (candidate > current && invMainW > 0.0f && invMainW <= (1.0f / 6000.0f))
            {
                const float2 ndc = (svPos.xy - ViewportOrigin) / ViewportSize * float2(2,-2) + float2(-1,1);
                const float waterZ = dot(LodWaterDepth.xyz, float3(ndc, 1));
                if (LodWaterDepth.w > 0 && abs(mainZ - waterZ) <= LodWaterDepth.w)
                    discard;
                if (OnCellWater(rel / projected.w, mainZ))
                    discard;
                return candZ;
            }
        }
    }
    discard;
    return 0.0f;
}

float4 PSVisibleCopy(float4 svPos : SV_Position, out float depth : SV_Depth) : SV_Target0
{
    depth = abs(OwnedDepth.Load(int3((int2)svPos.xy, 0)));
    if (depth == 0.0f)
        discard;
    const int3 texel = int3((int2)(svPos.xy * float2(SourceScaleX, SourceScaleY)), 0);
    const float4 winner = DistantColor.Load(texel);
    return float4(winner.rgb, winner.a == 0.0f ? 1.0f : winner.a);
}

// Restore only unaltered distant surfaces. The classic path has BSFogProperty
// shading baked into HDR. MATCH_IMAGE_FOG applies it here instead.
// RGB-only writes preserve native alpha.
// No view-ray cutoff: the measured tint crossed both roofs and lower trees.
#if MATCH_IMAGE_FOG
cbuffer ImageFogCB : register(b8)
{
    float4 ImageFogNear;   // RGB and distance
    float4 ImageFogFar;
    float4 ImageFogCurve;  // power, clamp, projection A, projection B
    float4 ImageFogSunViewAmount; // towards the sun. Zero w selects the original repair.
    float4 ImageFogSunColor;
    float4 ImageFogAmbientBase; // w is the near backdrop range or zero
};
Texture2D<float3> ImageFogSource : register(t7);
Texture2D<float4> ImageFogAO : register(t8);
Texture2D<float4> ImageFogNormals : register(t9);
Texture2D<float2> ImageFogSnow : register(t10);
SamplerState BackdropLinear : register(s0);
#endif

#if FOG_BACKDROP_COMPUTE
// Standard Z. Keep the farthest sample so even a thin strip of sky behind a
// foreground object prevents the image pass from tinting just part of it.
RWTexture2D<float> Backdrop : register(u0);
groupshared float NativeZ[64];

[numthreads(8, 8, 1)]
void CSFogBackdrop(uint3 id : SV_DispatchThreadID, uint3 tile : SV_GroupID, uint lane : SV_GroupIndex)
{
    // An out-of-bounds Load on partial tiles returns zero, neutral for max.
    NativeZ[lane] = CurrentDepth.Load(int3(id.xy, 0));
    GroupMemoryBarrierWithGroupSync();
    if (lane < 8u)
    {
        float z = NativeZ[lane];
        [unroll] for (uint i = 8u; i < 64u; i += 8u)
            z = max(z, NativeZ[lane + i]);
        NativeZ[lane] = z;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float z = NativeZ[0];
        [unroll] for (uint i = 1u; i < 8u; ++i)
            z = max(z, NativeZ[i]);
        // Filter the small difference directly to preserve precision near 1.
        Backdrop[tile.xy] = 1.0f - z;
    }
}
#endif

// Match an R11G11B10_FLOAT sample against the FP16 winner from DistantColor,
// accepting either round-to-zero (truncation) or round-to-nearest-even (1 ULP up).
bool SameColorR11(float3 sampleRgb, float3 original)
{
    const uint3 fp16 = f32tof16(max(original, 0.0f));
    const uint3 mask = uint3(0x7ff0u, 0x7ff0u, 0x7fe0u);
    const uint3 step = uint3(0x0010u, 0x0010u, 0x0020u);
    const uint3 maxFinite = uint3(0x7bf0u, 0x7bf0u, 0x7be0u);
    const uint3 lo = fp16 & mask;
    const uint3 hi = ((fp16 & ~mask) != 0u) ? min(lo + step, maxFinite) : lo;
    return all(sampleRgb == f16tof32(lo) || sampleRgb == f16tof32(hi));
}

bool SameBeforeFogColor(float3 before, float3 original)
{
    return CompositePad.x != 0u ? SameColorR11(before, original) : all(before == original);
}

#if FOG_MASK_COMPUTE
// The pre-composite and pre-fog predicates have separate lifetimes.
// A thread owns one byte for its entire 2x2 quad.
RWTexture2D<uint> MaskOutput : register(u0);

uint NativeTie(int3 p, float revZ, uint bit)
{
    uint keep = 0u;
    const float nativeZ = CurrentDepth.Load(p);
    [branch] if (revZ > 0.0f && nativeZ > 0.0f && nativeZ < 1.0f)
    {
        float3 rel;
        const float4 projected = Reproject(float2(p.xy) + 0.5f, revZ, rel);
        const float z = projected.z / projected.w;
        // Limit the test to the measured exterior range. At greater distances
        // a single D24 code can represent widely separated surfaces.
        const bool inRange = projected.w >= 6000.0f && projected.w <= 32000.0f && z > 0.0f && z < MaxDepth;
        const uint current = (uint)round(nativeZ * 16777215.0f);
        const uint candidate = (uint)round(saturate(z) * 16777215.0f);
        [branch] if (inRange && current >= candidate && current - candidate <= 2u)
        {
            // Equal depth alone includes depth-only draws with black color. Keep
            // them eligible for the regular composite, as well as private grass.
            const float4 src = BeforeFog.Load(p);
            const bool colored = src.a == 1.0f && all(src.rgb >= 0.0f) &&
                                 any(src.rgb > 1.0f / 255.0f) && all(src.rgb < 4096.0f / 255.0f);
            keep = colored && DistantColor.Load(p).a == 1.0f ? 1u << bit : 0u;
        }
    }
    return keep;
}

[numthreads(8, 8, 1)]
void CSNativeTies(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    DistantDepth.GetDimensions(w, h);
    const int3 p = int3(2u * id.xy, 0);
    if (id.x * 2u >= w || id.y * 2u >= h)
        return;
    const int3 dx = int3(1, 0, 0), dy = int3(0, 1, 0);
    const float4 z = float4(DistantDepth.Load(p), DistantDepth.Load(p + dx),
                            DistantDepth.Load(p + dy), DistantDepth.Load(p + dx + dy));
    uint bits = 0u;
    [branch] if (any(z > 0.0f))
        bits = NativeTie(p, z.x, 0u) | NativeTie(p + dx, z.y, 1u) |
               NativeTie(p + dy, z.z, 2u) | NativeTie(p + dx + dy, z.w, 3u);
    MaskOutput[id.xy] = bits;
}

uint Unchanged(int3 p, uint bit)
{
    const float4 winner = DistantColor.Load(p);
    // Blended over the game's copy, so the scene holds the mix. PSRepair takes only our share of it.
    if (winner.a > 0.0f && winner.a < 1.0f)
        return 1u << bit;
    return winner.a != 0.0f && SameBeforeFogColor(BeforeFog.Load(p).rgb, winner.rgb) ? 1u << bit : 0u;
}

[numthreads(8, 8, 1)]
void CSCompareRGB(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    OwnedDepth.GetDimensions(w, h);
    const int3 p = int3(2u * id.xy, 0);
    if (id.x * 2u >= w || id.y * 2u >= h)
        return;
    // Out-of-range loads on odd edges return zero. Negative ownership
    // denotes grass, which keeps the native image-space grade.
    const float4 owned = float4(OwnedDepth.Load(p),
                                OwnedDepth.Load(p + int3(1, 0, 0)),
                                OwnedDepth.Load(p + int3(0, 1, 0)),
                                OwnedDepth.Load(p + int3(1, 1, 0)));
    uint bits = 0u;
    [branch] if (any(owned > 0.0f))
    {
        bits = Unchanged(p, 0u) | Unchanged(p + int3(1, 0, 0), 1u) |
               Unchanged(p + int3(0, 1, 0), 2u) | Unchanged(p + int3(1, 1, 0), 3u);
    }
    MaskOutput[id.xy] = bits;
}
#endif

float4 PSRepair(float4 svPos : SV_Position) : SV_Target0
{
    const int3 pixel = int3((int2)svPos.xy, 0);
#if PACKED_PRECHECK
    [branch] if (!TestMask((uint2)pixel.xy))
        discard;
#endif
#if MATCH_IMAGE_FOG
    const float owned = OwnedDepth.Load(pixel);
#else
    const float owned = abs(OwnedDepth.Load(pixel)); // Classic repair includes grass.
#endif
    if (owned <= 0.0f)
        discard;
    // The original depth winner was written to R32 before D24 rounding.
    const float tolerance = 1.0f / 16777215.0f;
    if (abs(CurrentDepth.Load(pixel) - owned) > tolerance ||
        abs(PostZ.Load(pixel) - owned) > tolerance)
        discard;

#if MATCH_IMAGE_FOG
    // Opaque fog has already replaced every underlying surface with the
    // same fog color. Preserve native grading on both sides of a silhouette.
    const float distanceZ = ImageFogCurve.w / max(ImageFogCurve.z - PostZ.Load(pixel), 1e-7f);
    if (ImageFogCurve.y >= 1.0f && distanceZ >= ImageFogFar.w)
        discard;
#endif
    const float2 scale = float2(SourceScaleX, SourceScaleY);
    if (any(scale <= 0.0f))
        discard;
    const float4 winner = DistantColor.Load(int3((int2)(svPos.xy * scale), 0));
#if MATCH_IMAGE_FOG
    // Ground cover already received the game's image-space grade. Only
    // the private grass shader tags its pixels with zero alpha. Classic
    // repair must still restore grass that was shaded with baked fog.
    if (winner.a == 0.0f)
        discard;
#endif
    const float3 original = winner.rgb;
    const bool blended = winner.a > 0.0f && winner.a < 1.0f;
    // Transparent water and mist can change color without writing depth.
#if !PACKED_PRECHECK
    if (!blended && !SameBeforeFogColor(BeforeFog.Load(pixel).rgb, original))
        discard;
#endif
#if MATCH_IMAGE_FOG
    // Leave any actual AO, reflection, TAA or snow contribution intact.
    // The measured response is for the neutral channels only.
    const float4 channels = ImageFogNormals.Load(pixel);
    if (any(ImageFogAO.Load(pixel) != 0.0f) || any(channels.zw != 0.0f) ||
        any(ImageFogSnow.Load(pixel) != 0.0f))
        discard;
    float3 source = ImageFogSource.Load(pixel);
    // In the supported path, t0 is the unmodified R11G11B10 representation
    // of the FP16 winner. Keep any other intervening content.
    const uint3 bits = f32tof16(max(original, 0.0f)) & uint3(0x7ff0u, 0x7ff0u, 0x7fe0u);
    if (blended)
        source = f16tof32(bits);
    else if (!SameColorR11(source, original))
        discard;
    float3 scene = source;
    float depthZ = distanceZ;
    const bool enbFog = ImageFogSunViewAmount.w > 0.0f;
    [branch] if (enbFog)
    {
        // Invert EncodeViewNormal. The matched t3 view uses positive Z towards the eye.
        // The guard admits 8-bit rounding of a unit-disk rim, but rejects cleared XY.
        const float2 p = channels.xy - 0.5f;
        const float nz = 1.0f - 8.0f * dot(p, p);
        if (nz < -1.025f)
            discard;
        [branch] if (ImageFogSunColor.w == 0.0f)
        {
            const float3 n = float3(p * sqrt(max(0.0f, 8.0f * (1.0f + nz))), max(-1.0f, nz));
            const float lambert = saturate(dot(n, ImageFogSunViewAmount.xyz));
            const float3 light = ImageFogAmbientBase.rgb + ImageFogSunColor.rgb * lambert;
            // Subtle pre-fog sky fill matching ENB IBL without washing out shadowed foliage and rocks.
            scene += 0.12f * saturate(ImageFogFar.rgb) * saturate(source / max(0.7f, light));
        }
        depthZ *= ImageFogSunViewAmount.w;
    }
    const float t = saturate((depthZ - ImageFogNear.w) / (ImageFogFar.w - ImageFogNear.w));
    const float f = min(pow(t, ImageFogCurve.x), ImageFogCurve.y);
    const float3 fog = lerp(ImageFogNear.rgb, ImageFogFar.rgb, f);
    // During repair t2 holds the reduced native backdrop, never private depth.
    // Preserve native grading where the original surface was close behind.
    // At twice the foreground distance or beyond, use the full ribbon repair.
    float repair = 1.0f;
    [branch] if (ImageFogAmbientBase.w > 0.0f)
    {
        const float2 tiles = ceil(ViewportSize / 8.0f);
        const float2 uv = clamp(svPos.xy / 8.0f, 0.5f, tiles - 0.5f) / tiles;
        const float gap = DistantDepth.SampleLevel(BackdropLinear, uv, 0.0f);
        // A much nearer surface in an adjacent tile must not lend its
        // lighting to a distant pixel, even through bilinear filtering.
        const float invBackground = min(((ImageFogCurve.z - 1.0f) + gap) / ImageFogCurve.w, rcp(distanceZ));
        const float ratio = min(distanceZ, ImageFogAmbientBase.w) * invBackground;
        repair = 1.0f - smoothstep(0.5f, 1.0f, ratio);
    }
    [branch] if (enbFog)
    {
        // As ENB distance fog becomes heavy or opaque, ENB's own ISSAOCompositeFog pass
        // matches vanilla across per-weather curves, HDR weighting and live GUI edits, while
        // any pre-fog sky-haze bias vanishes with (1 - f). Fade repair smoothly back into
        // ENB's native result so foggy silhouettes and weather transitions stay seamless.
        repair *= 1.0f - smoothstep(0.75f, 0.96f, f);
        if (repair <= 0.0f)
            discard;
    }
    // Neutral image-space gain observed in the offscreen native PS replay.
    return float4(lerp(scene, fog, f) * (5.0f / 6.0f), blended ? repair * winner.a : repair);
#else
    return float4(original, blended ? winner.a : 1.0f);
#endif
}
