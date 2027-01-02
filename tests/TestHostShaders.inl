#pragma once
#include <filesystem>
#include <fstream>
#include <string>

// The parts of an installed Community Shaders that our resolve includes, with fixed lighting.
static void WriteTestHostShaders(const std::filesystem::path& common)
{
    std::filesystem::create_directory(common);
    for (const auto* file : {"GBuffer", "MotionBlur", "Permutation", "ShadowSampling", "Color"})
        std::ofstream(common / (std::string(file) + ".hlsli")) << '\n';
    std::ofstream(common / "SharedData.hlsli") << R"(
namespace SharedData {
    struct LODBlendingSettings {
        float LODTerrainBrightness;
        float LODObjectBrightness;
        float LODObjectSnowBrightness;
        bool DisableTerrainVertexColors;
        float LODTerrainGamma;
        float LODObjectGamma;
        float LODObjectSnowGamma;
        float pad0;
    };
    cbuffer Shared : register(b5) { float3 DirLightDirection; float MipBias; LODBlendingSettings lodBlendingSettings; };
    struct Grass { bool OverrideComplexGrassSettings; float BasicGrassBrightness; };
    static const Grass grassLightingSettings = {false, 0.8};
    float3 GetAmbient(float3 n) { return 1 + MipBias; }
}
namespace FrameBuffer {
    static const float3 CameraPosAdjust = 0, CameraPreviousPosAdjust = 0;
    static const float3x3 CameraView = float3x3(1,0,0, 0,1,0, 0,0,1);
}
namespace Color {
    float3 Diffuse(float3 v) { return v; }
    float VanillaNormalization() { return 1; }
    float3 Ambient(float3 v) { return v; }
    float3 RGBToYCoCg(float3 v) { return v; }
    float3 Albedo(float3 v) { return v; }
    static const float BRDFScale = 1;
}
namespace ColorManagement {
    float3 DiffuseToWorking(float3 v) { return saturate(v) * saturate(v); }
    float3 SRGBToWorking(float3 v) { return v * v; }
}
namespace ShadowSampling {
    float3 GetDirectionalLighting() { return 0; }
    float GetWorldShadow(float3 pos, float3 offset) { return 1; }
}
namespace MotionBlur { float2 GetSSMotionVector(float4 a, float4 b) { return 0; } }
namespace GBuffer { float2 EncodeNormal(float3 n) { return n.xy; } }
)";
}

// A host with one camera per eye. Its motion vector tells the eye and the camera position it was called with.
[[maybe_unused]] static void WriteStereoHost(const std::filesystem::path& common)
{
    std::ofstream(common / "FrameBuffer.hlsli") << R"(
namespace FrameBuffer {
#if defined(VR)
    static const float4 CameraPosAdjust[2] = { float4(20,0,0,0), float4(40,0,0,0) };
    static const float4 CameraPreviousPosAdjust[2] = { float4(0,0,0,0), float4(0,0,0,0) };
    static const row_major float4x4 CameraView[2] = { float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1), float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1) };
#endif
}
)";
    std::ifstream in(common / "SharedData.hlsli");
    std::string text{std::istreambuf_iterator<char>(in), {}};
    in.close();
    const auto replace = [&](std::string_view from, std::string_view to) {
        const auto at = text.find(from);
        if (at != text.npos) text.replace(at, from.size(), to);
    };
    replace("    static const float3 CameraPosAdjust = 0, CameraPreviousPosAdjust = 0;\n"
            "    static const float3x3 CameraView = float3x3(1,0,0, 0,1,0, 0,0,1);\n", "");
    replace("float GetWorldShadow(float3 pos, float3 offset) { return 1; }", "float GetWorldShadow(float3 pos, float3 offset, uint eye) { return 1; }");
    replace("float2 GetSSMotionVector(float4 a, float4 b) { return 0; }",
            "float2 GetSSMotionVector(float4 a, float4 b, uint eye = 0) { return float2(eye + 1, round(b.x - a.x)); }");
    std::ofstream(common / "SharedData.hlsli") << "#include \"Common/FrameBuffer.hlsli\"\n" << text;
}

// The structure of Open Shaders 2.29.0. It has the file names of Community Shaders 2.x, but Color.hlsli holds the
// conversions and defines ENABLE_LL as a setting in b5. ColorManagement.hlsli is a thin adapter without
// DiffuseToWorking or a scalar SRGBToWorking, and Color::BRDFScale does not exist.
[[maybe_unused]] static void WriteOpenShadersHost(const std::filesystem::path& host)
{
    const auto common = host / "Common";
    WriteTestHostShaders(common);
    std::filesystem::create_directory(host / "GrassLighting");
    std::filesystem::create_directory(host / "IBL");
    std::ofstream(common / "SharedData.hlsli") << R"(
#ifndef __SHARED_DATA_DEPENDENCY_HLSL__
#define __SHARED_DATA_DEPENDENCY_HLSL__
namespace SharedData {
    struct GrassLightingSettings { bool OverrideComplexGrassSettings; float BasicGrassBrightness; float ClumpShading; float pad0; };
    struct LODBlendingSettings {
        float LODTerrainBrightness;
        float LODObjectBrightness;
        float LODObjectSnowBrightness;
        bool DisableTerrainVertexColors;
        float LODTerrainGamma;
        float LODObjectGamma;
        float LODObjectSnowGamma;
        float pad0;
    };
    struct LinearLightingSettings { bool enableLinearLighting; bool enableACEScg; float2 pad0; };
    struct IBLSettings { uint EnableIBL; float3 pad0; };
    struct FoliageLightingSettings { uint EnableFoliageAmbientFlip; uint3 pad; };
    cbuffer FeatureData : register(b6) {
        FoliageLightingSettings foliageLightingSettings;
        float WorldShadow;
        float AmbientSlope;
    };
    cbuffer SharedData : register(b5) {
        float3 DirLightDirection;
        float MipBias;
        LODBlendingSettings lodBlendingSettings;
        LinearLightingSettings linearLightingSettings;
        IBLSettings iblSettings;
        uint TonemapOwner;
    };
    static const uint TonemapOwnerPostProcessing = 1;
    static const uint TonemapOwnerPostProcessingFallback = 3;
    static const GrassLightingSettings grassLightingSettings = {false, 0.8, 0, 0};
    float3 GetAmbient(float3 n) { return 1 + MipBias - AmbientSlope * float3(1, n.y, n.x); }
}
namespace FrameBuffer {
    static const float3 CameraPosAdjust = 0, CameraPreviousPosAdjust = 0;
    static const float3x3 CameraView = float3x3(1,0,0, 0,0,-1, 0,1,0);
}
#endif
)";
    std::ofstream(common / "Color.hlsli") << R"(
#ifndef __COLOR_DEPENDENCY_HLSL__
#define __COLOR_DEPENDENCY_HLSL__
#include "Common/SharedData.hlsli"
#define EPSILON_DIVISION 1e-6f
#define ENABLE_LL SharedData::linearLightingSettings.enableLinearLighting
#define ENABLE_ACEScg SharedData::linearLightingSettings.enableACEScg
namespace Color {
    float3 DecodeAuthoredColor(float3 color) { return pow(abs(color), 2.2); }
    float3 AuthoredColor(float3 color) { return ENABLE_LL ? DecodeAuthoredColor(color) : color; }
    float3 DiffuseToWorking(float3 color, bool linearInput = false)
    {
        if (!ENABLE_LL)
            return color;
        return linearInput ? color : DecodeAuthoredColor(color);
    }
    float4 DiffuseToWorking(float4 color, bool linearInput = false) { return float4(DiffuseToWorking(color.rgb, linearInput), color.a); }
    float3 Albedo(float3 color) { return color; }
    float3 Diffuse(float3 color) { return Albedo(DiffuseToWorking(color)); }
    float3 Ambient(float3 color) { return color; }
    float3 RGBToYCoCg(float3 color) { return color; }
    float VanillaNormalization() { return ENABLE_LL ? 1.0 / 3.14159265 : 1.0f; }
}
#endif
)";
    std::ofstream(common / "ColorManagement.hlsli") << R"(
#ifndef __COLOR_MANAGEMENT_DEPENDENCY_HLSL__
#define __COLOR_MANAGEMENT_DEPENDENCY_HLSL__
#include "Common/Color.hlsli"
namespace ColorManagement {
    float3 SRGBToWorking(float3 color) { return ENABLE_LL ? Color::DecodeAuthoredColor(color) : color; }
    float4 SRGBToWorking(float4 color) { return float4(SRGBToWorking(color.rgb), color.a); }
}
#endif
)";
    std::ofstream(common / "ShadowSampling.hlsli") << R"(
#ifdef IBL
#include "IBL/IBL.hlsli"
#endif
namespace ShadowSampling {
    float3 GetDirectionalLighting() { return float3(1, 0, 0); }
    float GetWorldShadow(float3 pos, float3 offset) { return SharedData::WorldShadow; }
}
)";
    std::ofstream(common / "MotionBlur.hlsli") << "namespace MotionBlur { float2 GetSSMotionVector(float4 a, float4 b) { return 0; } }\n";
    std::ofstream(common / "GBuffer.hlsli") << "namespace GBuffer { float2 EncodeNormal(float3 n) { return n.xy; } }\n";
    std::ofstream(host / "GrassLighting/GrassLighting.hlsli") << R"(
namespace GrassLighting {
    float3 GetClumpBlendedNormal(float3 bladeNormal, float3 clumpNormal) { return bladeNormal; }
    float GetCanopyVisibility(float height) { return 1; }
    float GetClumpLightVisibility(float3 clumpNormal, float3 light) { return 1; }
}
)";
    std::ofstream(host / "IBL/IBL.hlsli") << R"(
namespace ImageBasedLighting {
    float3 GetDiffuseIBL(float3 vanillaDALC, float3 rayDir, float3 positionMS = float3(0, 0, 0)) { return vanillaDALC; }
}
)";
}
