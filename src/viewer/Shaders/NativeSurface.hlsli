// Inputs shared by the native resolves. Reads one pixel of the private material buffer.
cbuffer NaniteResolveCB : register(b0)
{
    row_major float4x4 InvViewProjRel; // private reverse-Z clip -> camera-relative world
    row_major float4x4 SkyViewProjRel; // jittered native clip, native depth convention
    row_major float3x4 NaniteAmbient;
    float2 ViewportOrigin;
    float2 ViewportSize;
    float2 SourceScale;
    float  MinDepth;
    float  MaxDepth;
    float3 NaniteSunDirection;
    float  EmissionScale;
    float3 NaniteSunColor;
    float  SpecularScale;
    float  GrassBrightnessScale;
    uint   SnowCoverFlags;
    uint   NaniteTerrainPages;
    float  GrassSaturationScale;
    float  TreeBrightnessScale;
    float  TreeSaturationScale;
    float  ObjectBrightnessScale;
    float  ObjectSaturationScale;
    uint   NearShadowFlags;
    uint   NaniteEyeIndex; // 0 outside VR
    uint2  NearShadowPad;
};

// Slots the static permutation declares but this wrapper never samples.
Texture2D<float4> NaniteAlbedo   : register(t0); // RGB, class in A (distant objects 255, other solids 252, treeLeaf 248, landscape 242, grass < 230)
Texture2D<float4> NaniteNormals  : register(t1); // octahedral shading normal, vertex normal
Texture2D<float4> NaniteEmission : register(t2);
Texture2D<float4> NaniteVertex   : register(t3); // vertex colour, gloss
Texture2D<float2> NaniteSpecular : register(t4); // specular scale, shininess OR leaf sun, sky visibility
Texture2D<float>  NaniteDepth    : register(t5);

float3 NaniteUnpackNormal(float2 e)
{
    float3 n = float3(e, 1.0f - abs(e.x) - abs(e.y));
    if (n.z < 0.0f)
        n.xy = (1.0f - abs(n.yx)) * float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f);
    return normalize(n);
}

struct NaniteSurface
{
    float4 albedo, vertexColor, clip;
    float2 specular, crown;
    float3 rel, shading, surface;
};

NaniteSurface NaniteLoadSurface(float4 position)
{
    NaniteSurface pixel;
    const int3 texel = int3(int2(position.xy * SourceScale), 0);
    const float reverseDepth = NaniteDepth.Load(texel);
    const float4 albedo = NaniteAlbedo.Load(texel);
    if (reverseDepth <= 0.0f)
        discard;
    pixel.albedo = albedo;

    const float2 uv = (position.xy - ViewportOrigin) / ViewportSize;
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    // Keep the empty neighbours of a silhouette finite for the quad derivatives.
    const float4 h = mul(float4(ndc, max(reverseDepth, 1e-6f), 1.0f), InvViewProjRel);
    pixel.rel = h.xyz / h.w;
    pixel.clip = mul(float4(pixel.rel, 1.0f), SkyViewProjRel);

    const float4 packedNormals = NaniteNormals.Load(texel);
    pixel.vertexColor = NaniteVertex.Load(texel);
    const float2 lobes = NaniteSpecular.Load(texel);
    const bool leaf = abs(albedo.a - 248.0 / 255.0) < 0.5 / 255.0;
    pixel.specular = leaf ? 0.0f : lobes;
    pixel.crown = leaf ? lobes : 1.0f;
    pixel.shading = NaniteUnpackNormal(packedNormals.xy);
    pixel.surface = NaniteUnpackNormal(packedNormals.zw);
    return pixel;
}

NaniteSurface NaniteLoadSurface(float4 position, bool grass)
{
    NaniteSurface pixel = NaniteLoadSurface(position);
    if ((pixel.albedo.a < 0.9f) != grass) discard;
    return pixel;
}

float3 NaniteAdjustFoliageColor(float3 color, float brightness, float saturation)
{
    if (brightness != 1.0f || saturation != 1.0f)
    {
        const float luma = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
        color = max(0.0f, lerp(luma.xxx, color, saturation)) * brightness;
    }
    return color;
}
