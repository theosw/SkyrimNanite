/* Resolve our private surface into the installed renderer's opaque G-buffer.
   Host includes come from Data/Shaders, never from a bundled shader cache. */
#include "NativeSurface.hlsli"
#if defined(SNAN_DYNAMIC_LL) && defined(SNAN_SNOW_COVER)
// Open Shaders guards the snow fields in FeatureData with its own switch.
#define SNOW_COVER 1
#endif
#include "Common/SharedData.hlsli"
#include "Common/GBuffer.hlsli"
#include "Common/MotionBlur.hlsli"
#include "Common/Permutation.hlsli"
#ifdef SNAN_SNOW_COVER
#define COLOR_HSV
#endif
#ifdef SNAN_COLOR_MANAGEMENT
#include "Common/ColorManagement.hlsli"
#else
#include "Common/Color.hlsli"
#endif
SamplerState LinearSampler : register(s0);
#define SampColorSampler LinearSampler

// Native directional shadow cascades (bound only when active-cell whitelist receivers are enabled;
// NearShadowFlags == 0 skips all loads with zero overhead on the default distant-world path).
cbuffer NativeNearShadowCB : register(b7)
{
    row_major float4x4 NearRelToLight[3];
    float4 NearUvBounds[3];
    float4 NearCascadeParams[3]; // x=startSplit, y=endSplit, z=texelWorldSize, w=arraySlice
    float4 NearShadowMeta;       // x=maxSplitDistance, y=rcpTexW, z=rcpTexH, w=unused
    uint   NearCascadeCount;
    uint   NearCascadeFlags;     // bit0=isArray
    float2 NearCascadePad;
};
Texture2D<float>         NearShadowAtlas  : register(t6);
Texture2DArray<float>    NearShadowArray  : register(t7);
SamplerComparisonState   NearShadowCmp    : register(s15);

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
    [branch] if ((NearCascadeFlags & 1u) != 0u)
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

float SampleNativeNearShadow(float3 rel, float3 normal, float viewDepth)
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
#ifdef EXP_HEIGHT_FOG
#include "ExponentialHeightFog/ExponentialHeightFog.hlsli"
#endif
#ifdef PHYSICAL_SKY
#include "PhysicalSky/Common.hlsli"
#endif
#ifdef SNAN_LEGACY_IBL
#include "IBL/IBL.hlsli"
#endif
#ifdef SNAN_INCLUDE_TERRAIN_SHADOWS
#include "TerrainShadows/TerrainShadows.hlsli"
#endif
#ifdef SNAN_INCLUDE_CLOUD_SHADOWS
#include "CloudShadows/CloudShadows.hlsli"
#endif
#include "Common/ShadowSampling.hlsli"
#ifdef GRASS_LIGHTING
#include "GrassLighting/GrassLighting.hlsli"
#endif
#ifdef SNAN_SNOW_COVER
#define SampNormalSampler LinearSampler
float3 TransformNormal(float3 normal) { return normal * 2.0f - 1.0f; }
float3 SnanReorientNormal(float3 n1, float3 n2)
{
    n1 += float3(0.0f, 0.0f, 1.0f);
    n2 *= float3(-1.0f, -1.0f, 1.0f);
    return normalize(n1 * (dot(n1, n2) / max(n1.z, 1e-4f)) - n2);
}
#ifndef LOD
#define SNAN_DEFINED_LOD_FOR_SNOW 1
#define LOD 1
#endif
#include "SnowCover/SnowCover.hlsli"
#ifdef SNAN_DEFINED_LOD_FOR_SNOW
#undef LOD
#undef SNAN_DEFINED_LOD_FOR_SNOW
#endif
#endif

#ifdef SNAN_TERRAIN_PAGES
#include "Common/BRDF.hlsli"
#include "Common/LightDisk.hlsli"
#include "Common/Shading.hlsli"
#include "ExtendedMaterials/ExtendedMaterialsTerrainVT.hlsli"

// Consume only the host's resident LOD material. Keep the LAND position and
// reverse depth, including when the active grid or the host's page tags move.
struct LandscapePage
{
    float coverage, pbr, roughness, ao;
    float shininess, gloss;
    float3 f0;
};

LandscapePage ReadLandscapePage(NaniteSurface p, bool landscape, float3 offset, bool linearLighting,
                                inout float3 albedo, inout float3 n, out float3 ambientNormal)
{
    ambientNormal = n;
    LandscapePage layer = (LandscapePage)0;
    // Derivatives of relative coordinates avoid adding a large origin before differencing.
    float2 dx = ddx(p.rel.xy), dy = ddy(p.rel.xy);
    [branch] if (NaniteTerrainPages && landscape)
    {
        TerrainVT::Result tile = TerrainVT::Sample(p.rel.xy + offset.xy, dx, dy);
        [branch] if (tile.hit && tile.albedo.a > 0)
        {
            // The page already includes the landscape tint. Unpremultiply before decoding it.
            float coverage = tile.albedo.a;
            float3 base = tile.albedo.rgb / coverage;
            if (linearLighting) base = TerrainVT::DecodeAlbedo(base);
            albedo = lerp(albedo, Color::Albedo(base), coverage);

            // Rebuild a world-space tangent frame around the geometric normal.
            // A vertical cliff can be parallel to +X. Use a second axis there.
            float3 up = p.surface;
            float3 axis = abs(up.x) < .99999 ? float3(1,0,0) : float3(0,1,0);
            float3 tangent = normalize(axis - up * dot(axis, up));
            float2 xy = tile.normalGloss.xy * 2 - 1;
            float3 detail = tangent * xy.x + cross(up, tangent) * xy.y + up * sqrt(saturate(1 - dot(xy, xy)));
            float3 mixed = lerp(n, normalize(detail), coverage);
            if (dot(mixed, mixed) > 1e-8)
            {
                // The host passes the unnormalized model-space blend to ambient/IBL.
                // Direct lighting and the encoded view normal each use a unit vector.
                ambientNormal = mixed;
                n = normalize(mixed);
            }

            layer.coverage = coverage;
            layer.pbr = coverage * TerrainVT::PbrShare(tile.normalGloss.z);
            layer.f0 = lerp(tile.rmaos.www, albedo, tile.rmaos.y);
            layer.roughness = lerp(1, max(.04, tile.rmaos.x), layer.pbr);
            layer.ao = lerp(1, tile.rmaos.z, layer.pbr);
            TerrainVT::LegacySpecular(tile, layer.shininess, layer.gloss);
            layer.shininess *= coverage;
            layer.gloss *= coverage;
        }
    }
    return layer;
}

// Distant land combines a legacy gloss lobe with the resident fraction of
// TruePBR. Both use the installed sun disk and the same terrain/cloud shadow.
float3 LightLandscapePage(LandscapePage page, float3 n, float3 v, float3 sun, float normalization,
                          float3 ambient, inout float3 albedo, out float3 specular)
{
    float3 dir = SharedData::DirLightDirection.xyz;
    float2 disk = LightDisk::DirectionalSource();
    float3 l = LightDisk::SpecularDirection(n, v, dir, disk);
    float3 h = l + v;
    float nh = saturate(dot(n, h) * rsqrt(max(dot(h, h), 1e-8)));
    float nl = dot(n, dir);
    float legacy = page.shininess > 0 ? pow(nh, page.shininess) : 1;
    legacy *= page.gloss * LightDisk::PowerLobeNormalization(.25 * page.shininess, disk);
    specular = sun * (legacy * saturate(nl));
    float3 energy = 1;
    [branch] if (page.pbr > 0)
    {
        float r = page.roughness;
        float nv = clamp(dot(n, v), EPSILON_DOT_CLAMP, 1);
        float specNL = saturate(dot(n, l));
        float3 f = BRDF::F_Schlick(page.f0, saturate(dot(v, h) * rsqrt(max(dot(h, h), 1e-8))));
        float d = BRDF::D_GGX(r, nh) * LightDisk::GGXNormalization(r, disk);
        float visibility = BRDF::Vis_SmithJoint(r, nv, max(specNL, EPSILON_DOT_CLAMP));
        float shadow = 1;
        if (SharedData::truePBRSettings.EnableMicroShadows)
            shadow = lerp(1, ApproximateDirectOcculusion(page.ao, nl), SharedData::truePBRSettings.MicroShadowStrength);
        float factor = Color::PBRLightingCompensation * Color::PBRLightingScale / normalization;
        specular = lerp(specular, sun * f * (factor * specNL * d * visibility * shadow), page.pbr);
        energy = lerp(1, (1 - f) * shadow, page.pbr);
    }
    float3 direct = albedo * energy * sun * LightDisk::DiffuseCosine(nl, disk);
    albedo *= MultiBounceAO(albedo, page.ao);
    float scale = lerp(1, Color::PBRLightingScale, page.pbr);
    albedo *= scale;
    return direct * scale + ambient * albedo;
}
#endif

struct OpaqueSurface
{
    float4 diffuse : SV_Target0;
    float4 motion : SV_Target1;
    float4 normal : SV_Target2;
    float4 albedo : SV_Target3;
    float4 specular : SV_Target4;
    float4 reflectance : SV_Target5;
    float4 masks : SV_Target6;
    float4 masks2 : SV_Target7;
    float depth : SV_Depth;
};

OpaqueSurface Resolve(float4 position : SV_Position)
{
    const NaniteSurface p = NaniteLoadSurface(position);
    const bool grass = p.albedo.a < 0.9;
    const bool grassSphere = grass && p.albedo.a > 0.6;
    const bool grassComplex = grass && abs(p.albedo.a - 0.575) < 0.11;
    const bool grassClumpOcc = grass && p.albedo.a < 0.4;
    const bool treeLeaf = abs(p.albedo.a - 248.0 / 255.0) < 0.5 / 255.0;
#ifdef SNAN_VIRTUAL_TERRAIN
    const bool landscape = abs(p.albedo.a - 242.0 / 255.0) < 0.5 / 255.0;
#endif
    const bool distantObject = abs(p.albedo.a - 1.0) < 0.5 / 255.0;
    float3 n = p.shading;
    float3 tint = p.vertexColor.rgb;
#ifdef GRASS_LIGHTING
    if (grass)
    {
        if (SharedData::lodBlendingSettings.DisableTerrainVertexColors) tint = 1;
        // The sphere-normal grass class opts out of clump normal bending.
        if (!grassSphere) n = GrassLighting::GetClumpBlendedNormal(n, p.surface);
    }
#endif
#ifdef SNAN_EYE_ARRAY
    const float3 offset = FrameBuffer::CameraPosAdjust[NaniteEyeIndex].xyz;
    const float3 previousOffset = FrameBuffer::CameraPreviousPosAdjust[NaniteEyeIndex].xyz;
#else
    const float3 offset = FrameBuffer::CameraPosAdjust.xyz;
    const float3 previousOffset = FrameBuffer::CameraPreviousPosAdjust.xyz;
#endif
    float vertexAO = max(tint.r, max(tint.g, tint.b));
#if defined(SNAN_DYNAMIC_LL)
    // Open Shaders selects linear lighting inside these functions, per frame. Like its RunGrass.hlsl, keep the
    // occlusion of Masks2 as authored and convert only the tint that is left.
    float3 albedo = Color::Diffuse(p.albedo.rgb);
    float normalization = Color::VanillaNormalization();
    if (grass) tint /= max(vertexAO, EPSILON_DIVISION);
    tint = Color::AuthoredColor(tint);
#elif defined(SNAN_COLOR_MANAGEMENT)
    // On CS 2.x the same installation can render in Vanilla, Effects 11 or
    // Post Processing mode. Only the last uses linear materials and a 1/pi BRDF.
#if !defined(ENABLE_LL)
    const bool linearLighting = false;
#elif defined(SNAN_TONEMAP_OWNER)
    const bool linearLighting = SharedData::TonemapOwner == SharedData::TonemapOwnerPostProcessing ||
                                SharedData::TonemapOwner == SharedData::TonemapOwnerPostProcessingFallback;
#else
    const bool linearLighting = true;
#endif
    float3 albedo = Color::Albedo(linearLighting ? ColorManagement::DiffuseToWorking(p.albedo.rgb) : p.albedo.rgb);
    float normalization = linearLighting ? Color::BRDFScale : 1.0;
    if (linearLighting)
    {
        tint = ColorManagement::SRGBToWorking(tint);
#ifdef SNAN_TONEMAP_OWNER
        // AO is the brightest authored channel, before any ACEScg gamut transform.
        vertexAO = ColorManagement::SRGBToWorking(vertexAO);
#else
        vertexAO = max(tint.r, max(tint.g, tint.b));
#endif
    }
#ifdef GRASS_LIGHTING
    // RunGrass separates the clump's tint from the occlusion stored in Masks2.
    if (grass) tint /= max(vertexAO, EPSILON_DIVISION);
#endif
#else
#ifdef SNAN_LEGACY_CS_DIFFUSE
    float3 albedo = p.albedo.rgb;
#else
    float3 albedo = Color::Diffuse(p.albedo.rgb);
#endif
#ifdef SNAN_LEGACY_CS_NORM
    float normalization = 1.0f;
#else
    float normalization = Color::VanillaNormalization();
#endif
#ifdef SNAN_LEGACY_GRASS_TINT
    // CS 1.x selects the vertex colour gamma at runtime, independently
    // of the diffuse texture multiplier. Keep occlusion in Masks2.
    if (grass)
    {
        tint = SharedData::lodBlendingSettings.DisableTerrainVertexColors ? 1 : Color::ColorToLinear(tint);
        vertexAO = max(tint.r, max(tint.g, tint.b));
        tint /= max(vertexAO, EPSILON_DIVISION);
    }
#endif
#endif
#ifdef SNAN_LOD_OBJECT
    // As in the installed Lighting.hlsl: after the colour conversion and before the vertex colour. Its separate
    // values for projected snow cannot apply here, because the private surface has the snow blended in.
    // Applies to distant LOD objects only (never grass, trees, or Virtual Terrain landscape).
#ifdef SNAN_VIRTUAL_TERRAIN
    if (!grass && !treeLeaf && !landscape)
#else
    if (!grass && !treeLeaf)
#endif
        albedo = pow(abs(albedo), SharedData::lodBlendingSettings.LODObjectGamma) * SharedData::lodBlendingSettings.LODObjectBrightness;
#endif
    if (grass && (!grassComplex || SharedData::grassLightingSettings.OverrideComplexGrassSettings))
        albedo *= SharedData::grassLightingSettings.BasicGrassBrightness;
#ifdef SNAN_TERRAIN_LOD_BLEND
    // Lighting.hlsl applies the far-land controls after texture conversion. An unbound
    // feature buffer reads as zero and must leave the fallback material usable.
    const float terrainGamma = SharedData::lodBlendingSettings.LODTerrainGamma;
    const float terrainBrightness = SharedData::lodBlendingSettings.LODTerrainBrightness;
    if (landscape && terrainGamma > 0 && (terrainGamma != 1 || terrainBrightness != 1))
        albedo = pow(abs(albedo), terrainGamma) * terrainBrightness;
#endif
    albedo *= tint;
#ifdef SNAN_TERRAIN_PAGES
    float3 ambientNormal;
    LandscapePage page = ReadLandscapePage(p, landscape, offset, linearLighting, albedo, n, ambientNormal);
#else
    float3 ambientNormal = n;
#endif
    // The private albedo is UNORM. Adjust in the host's working space to preserve highlights.
    if (grass)
        albedo = NaniteAdjustFoliageColor(albedo, GrassBrightnessScale, GrassSaturationScale);
    else if (treeLeaf)
        albedo = NaniteAdjustFoliageColor(albedo, TreeBrightnessScale, TreeSaturationScale);
    else if (distantObject)
        albedo = NaniteAdjustFoliageColor(albedo, ObjectBrightnessScale, ObjectSaturationScale);

    float snowGloss = p.vertexColor.a;
#ifdef SNAN_SNOW_COVER
    [branch]
    if ((SnowCoverFlags & 1u) != 0u && SharedData::snowCoverSettings.EnableSnowCover != 0)
    {
        const float3 worldPos = p.rel + offset;
        const float viewDist = length(p.rel);
#ifdef SNAN_SNOW_WATER
        const float waterHeight = SharedData::GetWaterData(p.rel).w;
#else
        const float waterHeight = -1000000.0f;
#endif
        const float waterDist = p.rel.z - waterHeight;
        // Compute snow environment, UV gradients, and solid ApplySnowBase in uniform control flow
        // so derivative ops never execute inside per-pixel grass/treeLeaf branches.
        const float snowEnv = SnowCover::GetEnvironmentalMultiplier(worldPos);
        const float2 snowUvRaw = SharedData::snowCoverSettings.UVScale * (worldPos.xy * 0.01f);
        const float2 snowUvDdxBase = ddx(snowUvRaw);
        const float2 snowUvDdyBase = ddy(snowUvRaw);
        float2 snowUv = float2(0.0f, 0.0f);
        bool alt = false;
#if SNAN_SNOW_BASE_STYLE == 2
        float2 snowUvDdx = snowUvDdxBase;
        float2 snowUvDdy = snowUvDdyBase;
        const float solidSnowFactor = SnowCover::ApplySnowBase(
            n, snowUv, snowUvDdx, snowUvDdy, alt, 0.0f, worldPos, snowEnv, 1.0f, waterDist, viewDist, 0.0f, 0.0f);
#elif SNAN_SNOW_BASE_STYLE == 1 || SNAN_SNOW_BASE_STYLE == 3
        float2 snowUvDdx = snowUvDdxBase;
        float2 snowUvDdy = snowUvDdyBase;
#if SNAN_SNOW_BASE_STYLE == 3
        const float solidSnowFactor = SnowCover::ApplySnowBase(
            n, snowUv, alt, snowUvDdx, snowUvDdy, 0.0f, worldPos, 1.0f, waterDist, viewDist, 0.0f, 0.0f);
#else
        const float solidSnowFactor = SnowCover::ApplySnowBase(
            n, snowUv, alt, snowUvDdx, snowUvDdy, 0.0f, worldPos, 1.0f, waterDist, viewDist, 0.0f);
#endif
#else
#if SNAN_SNOW_BASE_STYLE == 4
        const float solidSnowFactor = SnowCover::ApplySnowBase(
            n, snowUv, alt, 0.0f, worldPos, 1.0f, waterDist, viewDist, 0.0f);
#else
        const float solidSnowFactor = SnowCover::ApplySnowBase(
            n, snowUv, alt, 0.0f, worldPos, 1.0f, waterDist, viewDist);
#endif
        const float2 snowUvDdx = snowUvDdxBase;
        const float2 snowUvDdy = snowUvDdyBase;
#endif
        if (grass || treeLeaf)
        {
            // NaniteDraw preserves the authored canopy normal on both faces. Use CS's
            // outdoor TREE_ANIM visibility without skylighting, not the billboard fallback.
            const float baseVis = grass ? 0.55f : 1.0f;
            const float skylight = baseVis * saturate(waterDist);
            const float3 snowNormal = normalize(n + float3(0.0f, 0.0f, 0.5f));
            const float snowAngleZ = grass ? (0.5f * n.z + 0.5f) : snowNormal.z;
            const float distMult = grass ? 1.0f : SnowCover::GetObjectFade(viewDist);
            const float weatherMult = SnowCover::GetWeatherRange(worldPos, viewDist) *
                SharedData::snowCoverSettings.TimeSnowing *
                max(500.0f, SharedData::snowCoverSettings.SnowingDensity) / 500.0f;
            float mult = SharedData::snowCoverSettings.MainTint.a * saturate(snowEnv);
            mult = distMult * skylight * saturate(mult + weatherMult) *
                smoothstep(SharedData::snowCoverSettings.minAngle, SharedData::snowCoverSettings.maxAngle, snowAngleZ);
            if (grass ? (SharedData::snowCoverSettings.AffectGrassTint != 0)
                      : (SharedData::snowCoverSettings.AffectTreeTint != 0))
            {
                SnowCover::ApplyFoliageColor(albedo, snowEnv);
            }
            if (mult >= 0.01f)
            {
#ifdef SNAN_SNOW_FIRE_MELT
                mult *= 1.0f - SnowCover::GetFireMelt(worldPos);
#elif defined(SNAN_SNOW_FIRE_ATTEN)
                mult *= SnowCover::GetFireAttenuation(worldPos);
#endif
                if (mult >= 0.01f)
                {
                    const float2 foliageUv = frac(SharedData::snowCoverSettings.UVScale * (worldPos.xy + snowNormal.xy) * 0.01f);
                    const float3 snowSample = SnowCover::SnowAlbedo.SampleGrad(
                        SampColorSampler, foliageUv, snowUvDdxBase, snowUvDdyBase).rgb;
#if defined(SNAN_SNOW_GAMMA22) && defined(SNAN_COLOR_MANAGEMENT)
                    const float3 gammaSnow = TransferFunctions::LinearToGamma22(snowSample);
                    const float3 snowDiffuse = Color::Albedo(
                        linearLighting ? ColorManagement::DiffuseToWorking(gammaSnow) : gammaSnow) *
                        SharedData::snowCoverSettings.MainTint.rgb * Color::PBRLightingScale;
#elif defined(SNAN_DYNAMIC_LL)
                    const float3 snowDiffuse = Color::Diffuse(snowSample) *
                        SharedData::snowCoverSettings.MainTint.rgb;
#elif defined(SNAN_SNOW_LINEAR_SRGB)
                    const float3 snowDiffuse = Color::LinearToSrgb(snowSample) *
                        SharedData::snowCoverSettings.MainTint.rgb * Color::PBRLightingScale;
#else
                    const float3 snowDiffuse = Color::TrueLinearToGamma(snowSample) *
                        SharedData::snowCoverSettings.MainTint.rgb * Color::PBRLightingScale;
#endif
                    albedo = lerp(albedo, snowDiffuse, saturate(mult));
                }
            }
        }
        else if (solidSnowFactor > 0.0f)
        {
            const float3 sampleColor = alt
                ? SnowCover::IceAlbedo.SampleGrad(SampColorSampler, snowUv, snowUvDdx, snowUvDdy).rgb
                : SnowCover::SnowAlbedo.SampleGrad(SampColorSampler, snowUv, snowUvDdx, snowUvDdy).rgb;
            const float4 rmaos = alt
                ? SnowCover::IceRmaos.SampleGrad(SampColorSampler, snowUv, snowUvDdx, snowUvDdy)
                : SnowCover::SnowRmaos.SampleGrad(SampColorSampler, snowUv, snowUvDdx, snowUvDdy);
            const float3 snowTexN = TransformNormal(alt
                ? SnowCover::IceNormal.SampleGrad(SampNormalSampler, snowUv, snowUvDdx, snowUvDdy).rgb
                : SnowCover::SnowNormal.SampleGrad(SampNormalSampler, snowUv, snowUvDdx, snowUvDdy).rgb);
            const float4 snowTint = alt ? SharedData::snowCoverSettings.AltTint : SharedData::snowCoverSettings.MainTint;
#if defined(SNAN_SNOW_GAMMA22) && defined(SNAN_COLOR_MANAGEMENT)
            const float3 gammaSnow = TransferFunctions::LinearToGamma22(sampleColor);
            const float3 baseSnow = Color::Albedo(
                linearLighting ? ColorManagement::DiffuseToWorking(gammaSnow) : gammaSnow);
#ifdef SNAN_SNOW_SURFACE_ALBEDO
            const float3 snowAlbedo = SnowCover::SurfaceSnowAlbedo(sampleColor, baseSnow, worldPos.xy) *
                snowTint.rgb * Color::PBRLightingScale;
#else
            const float3 snowAlbedo = baseSnow * snowTint.rgb * Color::PBRLightingScale;
#endif
#elif defined(SNAN_DYNAMIC_LL)
            const float3 snowAlbedo = Color::Diffuse(sampleColor) * snowTint.rgb;
#elif defined(SNAN_SNOW_LINEAR_SRGB)
            const float3 snowAlbedo = Color::LinearToSrgb(sampleColor) *
                snowTint.rgb * Color::PBRLightingScale;
#else
            const float3 snowAlbedo = Color::TrueLinearToGamma(sampleColor) *
                snowTint.rgb * Color::PBRLightingScale;
#endif
            albedo = lerp(albedo, rmaos.z * snowAlbedo, saturate(solidSnowFactor * snowTint.w));
            const float3 snowShadingNormal = SnanReorientNormal(n, snowTexN);
            n = normalize(lerp(n, snowShadingNormal, solidSnowFactor * 0.75f));
            ambientNormal = normalize(lerp(ambientNormal, snowShadingNormal, solidSnowFactor * 0.75f));
            snowGloss = lerp(snowGloss, saturate(1.0f - rmaos.x), solidSnowFactor);
        }
    }
#endif
#ifdef SNAN_EYE_ARRAY
    const float3x3 cameraView = (float3x3)FrameBuffer::CameraView[NaniteEyeIndex];
#else
    const float3x3 cameraView = (float3x3)FrameBuffer::CameraView;
#endif
    const float3 viewNormal = mul(cameraView, n);
    // Match CS Lighting.hlsl TREE_ANIM: keep two-sided leaf G-buffer normals facing the camera
    // so DeferredCompositeCS / SSGI never hit EncodeNormal singularity or rear-hemisphere occlusion.
    const float3 gbufViewNormal = treeLeaf
        ? float3(viewNormal.x, viewNormal.y, -abs(viewNormal.z))
        : viewNormal;

#ifdef SNAN_DYNAMIC_LL
    if (treeLeaf)
    {
        // Open Shaders' non-PBR TREE_ANIM evaluates DALC and IBL with the
        // camera-facing normal in world space. VR skips this view-space fold.
        // Keep the authored normal for Nanite's direct wrap and transmission.
#ifndef VR
        ambientNormal = normalize(mul(gbufViewNormal, cameraView));
#endif
#ifdef SNAN_FOLIAGE_AMBIENT_FLIP
        // At grazing angles the folded normal may still face away from the eye.
        if (SharedData::foliageLightingSettings.EnableFoliageAmbientFlip != 0 && dot(ambientNormal, p.rel) > 0)
            ambientNormal = -ambientNormal;
#endif
    }
#endif

#ifdef SNAN_LEGACY_CS_DIR_LIGHT
    float3 sun = SharedData::DirLightColor.xyz * normalization;
#else
    float3 sun = ShadowSampling::GetDirectionalLighting() * normalization;
#endif
#ifdef EXP_HEIGHT_FOG
    if (SharedData::exponentialHeightFogSettings.enabled)
        sun *= ExponentialHeightFog::GetSunlightFogAttenuation(p.rel, offset);
#endif
#ifdef PHYSICAL_SKY
    if (SharedData::physSkyData.enabled)
    {
#ifdef SNAN_EYE_ARRAY
        sun *= PhysSky::SampleTr(normalize(SharedData::DirLightDirection.xyz), LinearSampler);
#else
        sun *= PhysSky::SampleDirLightTr(LinearSampler);
        sun *= PhysSky::GetDirlightTransmittance(p.rel + offset, LinearSampler, true);
#endif
    }
#endif
#ifdef SNAN_WORLD_SHADOW_4ARG
    sun *= ShadowSampling::GetWorldShadow(p.rel, length(p.rel), float3(0.0f, 0.0f, 0.0f), NaniteEyeIndex);
#elif defined(SNAN_EYE_ARRAY)
    sun *= ShadowSampling::GetWorldShadow(p.rel, offset, NaniteEyeIndex);
#else
    sun *= ShadowSampling::GetWorldShadow(p.rel, offset);
#endif
    [branch] if (NearShadowFlags != 0u && p.albedo.a > 0.98f && p.clip.w < NearShadowMeta.x)
    {
        sun *= SampleNativeNearShadow(p.rel, p.surface, p.clip.w);
    }
#ifdef SNAN_LEGACY_CS_AMBIENT
    float3 rawAmbient = max(0, mul(SharedData::DirectionalAmbient, float4(ambientNormal, 1.0f)));
#else
    float3 rawAmbient = max(0, SharedData::GetAmbient(ambientNormal));
#endif
#ifdef SNAN_LEGACY_CS_AMBIENT_COLOR
    float3 ambient = rawAmbient;
#else
    float3 ambient = Color::Ambient(rawAmbient);
#endif
#ifdef IBL
#if defined(SNAN_LEGACY_IBL)
    if (SharedData::iblSettings.EnableDiffuseIBL)
    {
#if SNAN_LEGACY_IBL >= 2
        float3 iblColor = Color::Saturation(ImageBasedLighting::GetIBLColor(-ambientNormal),
            SharedData::iblSettings.IBLSaturation) * SharedData::iblSettings.DiffuseIBLScale;
#if SNAN_LEGACY_IBL >= 3
        iblColor = Color::IrradianceToGamma(iblColor);
#else
        iblColor = Color::LinearToGamma(iblColor);
#endif
        ambient = ambient * SharedData::iblSettings.DALCAmount + iblColor;
#else
        ambient = ambient * SharedData::iblSettings.DALCAmount +
            Color::Saturation(ImageBasedLighting::GetDiffuseIBL(-ambientNormal),
                SharedData::iblSettings.IBLSaturation) * SharedData::iblSettings.DiffuseIBLScale;
#endif
    }
#else
    if (SharedData::iblSettings.EnableIBL)
#ifdef SNAN_COLOR_MANAGEMENT
        ambient = ImageBasedLighting::GetDiffuseIBL(ambient, -ambientNormal, p.rel);
#else
        ambient = ImageBasedLighting::GetDiffuseIBL(ambient, -ambientNormal);
#endif
#endif
#endif
    bool ssgiReplacesAmbient = false;
#ifdef SNAN_SSGI
    if (SharedData::ssgiSettings.ReplaceAmbient)
    {
        ambient = 0;
        ssgiReplacesAmbient = true;
    }
#elif defined(SNAN_LEGACY_SSGI)
    ambient = 0;
    ssgiReplacesAmbient = true;
#endif
#ifdef GRASS_LIGHTING
    if (grass)
    {
        const float canopy = GrassLighting::GetCanopyVisibility(p.vertexColor.a);
        const float clump = grassClumpOcc ? GrassLighting::GetClumpLightVisibility(p.surface, SharedData::DirLightDirection.xyz) : 1;
        ambient *= canopy;
        sun *= canopy * clump;
    }
#endif
    float cosine = dot(n, SharedData::DirLightDirection.xyz);
    // Attenuate back-lit grass blades (subsurface translucency) instead of full abs(cosine) mirror sun.
    float direct = grass ? (saturate(cosine) + 0.45f * saturate(-cosine)) : saturate(cosine);
    if (treeLeaf)
    {
        // Soft foliage wrap and backlit needle transmission keep distant pine crowns aligned with
        // CS DistantTree/live trees instead of crushing backlit pines toward black.
        const float wrap = saturate((cosine + 0.5f) / 1.5f);
        const float back = saturate(-cosine);
        // Keep the host's snow and colour conversion. Occlude incoming light
        // separately, retaining some transmission even in a shaded crown.
        ambient *= p.crown.y;
        direct = (0.70f * saturate(cosine) + 0.30f * wrap) * p.crown.x
               + 0.22f * back * lerp(0.35f, 1.0f, p.crown.x);
    }
    float3 radiance = albedo * (ambient + sun * direct) + NaniteEmission.Load(int3(position.xy, 0)).rgb;
#ifdef SNAN_TERRAIN_PAGES
    float3 pageSpecular = 0;
    [branch] if (page.coverage > 0)
        radiance = LightLandscapePage(page, n, normalize(-p.rel), sun, normalization, ambient, albedo, pageSpecular);
#endif
#ifdef SNAN_PREEXPOSURE
    radiance = PreExposure::Encode(radiance);
#ifdef SNAN_TERRAIN_PAGES
    pageSpecular = PreExposure::Encode(pageSpecular);
#endif
#endif
    // The deferred composite adds aerial perspective. The later image pass
    // applies height fog to the synchronized scene depth, once.
    OpaqueSurface o = (OpaqueSurface)0;
    o.diffuse = float4(radiance, 1);
    float3 previous = p.rel + offset - previousOffset;
#ifdef SNAN_VIRTUAL_TERRAIN
    // A large CELL origin can round away the subpixel part of p.rel.
    // Subtract the frame origins before applying their delta to landscape.
    precise float3 originDelta = offset - previousOffset;
    if (landscape) previous = p.rel + originDelta;
#endif
#if defined(SNAN_EYE_ARRAY) && defined(VR)
    o.motion = float4(MotionBlur::GetSSMotionVector(float4(p.rel, 1), float4(previous, 1), NaniteEyeIndex), 0, 1);
#else
    o.motion = float4(MotionBlur::GetSSMotionVector(float4(p.rel, 1), float4(previous, 1)), 0, 1);
#endif
    o.normal = float4(GBuffer::EncodeNormal(gbufViewNormal), grass ? 0 : snowGloss, 1);
    // When SSGI replaces ambient (ambient == 0 in o.diffuse), DeferredCompositeCS multiplies
    // ssgiIl by o.albedo. Carry tree crown sky-occlusion on o.albedo once so distant trees keep
    // canopy self-shadowing in overcast/foggy and shadowed CS+SSGI scenes without double-applying.
    o.albedo = float4((treeLeaf && ssgiReplacesAmbient) ? (albedo * p.crown.y) : albedo, 1);
#ifdef SNAN_VIRTUAL_TERRAIN
    // The host carries opaque coverage even on land with no specular lobe.
    o.specular.a = o.reflectance.a = landscape ? 1 : 0;
#endif
#ifdef SNAN_TERRAIN_PAGES
    if (page.coverage > 0) o.normal.z = 1 - page.roughness;
    o.specular.rgb = pageSpecular;
#endif
#ifdef SNAN_NO_YCOCG
    o.masks = float4(0, 0, 0, 1);
#else
    o.masks = float4(0, 0, Color::RGBToYCoCg(ambient * albedo).x, 1);
#endif
    o.masks2 = float4(1 - vertexAO, 0, 0, 1);
#ifdef SNAN_LANDSCAPE_MASK
    o.masks2.y = landscape ? GBuffer::LandscapeMask : 0;
#endif
    o.depth = clamp(p.clip.z / p.clip.w, MinDepth, MaxDepth);
    return o;
}
