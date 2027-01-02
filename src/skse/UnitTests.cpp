#include "GroundFade.h"
#include "HookTargets.h"
#include "autocook/AutoCook.h"
#include "tools/ActiveCellReplay.h"
#include <random>
#include "viewer/ThinGrass.h"
#include "ActiveCellMask.h"
#include "ActiveCellWhitelist.h"
#include "ActiveCellWhitelistCensus.h"
#include "EarlySuppressTable.h"
#include "OnVisibleHook.h"
#include <RE/F/FormTypes.h>
#include "viewer/NativeNearShadows.h"
#include "ActiveCellPass.h"
#include "ActiveCellPair.h"
#include "ActiveCellProbe.h"
#include "ActiveCellQuality.h"
#include "ActiveCellSurface.h"
#include "ActiveIndexCache.h"
#include "ParentLod.h"
#include "Config.h"
#include "Startup.h"
#include "DistantHandoff.h"
#include "FrameBenchmark.h"
#include "FrameHitch.h"
#include "GrassHandoff.h"
#include "SkyrimHookLayer.h"
#include "ObjectHandoff.h"
#include "SeasonTracker.h"
#include "SettingsPanel.h"
#include <imgui.h>
#include "SessionDiagnostics.h"
#include "ReadbackBudget.h"
#include "WorldLoader.h"
#include <atomic>
#include <bit>
#include <semaphore>
#include <thread>
#include "ImageFogHistory.h"
#include "EnbExterior.h"
#include <limits>
#include "ActiveStaticShadowRegistry.h"
#include "D3D11StateGuard.h"
#include "RuntimeBackend.h"
#include "NaniteRuntimeBackend.h"
#include "pipeline/BinaryFile.h"
#include "pipeline/LandscapeMaterials.h"
#include "pipeline/WorldCooker.h"
#include "viewer/ExclusionRules.h"
#include "viewer/SceneBuilder.h"
#include "world/EnableParents.h"
#include "world/FxCatalog.h"
#include "world/WorldCacheFormat.h"
#include <bit>
#include "PhotoControls.h"
#include "../../tests/TestDevice.h"
#include "../../tests/TestHostShaders.inl"
#include "RuntimeProfiles.h"
#include "TerrainNodeGuards.h"
#include "TerrainOwnership.h"
#include "VrStereo.h"
#include "WaterReflection.h"
#include "WorldMapPolicy.h"
#include "viewer/NativeLighting.h"
#include "viewer/TerrainLighting.h"
#include <catch2/catch_test_macros.hpp>
#include <d3dcompiler.h>
#include <format>
#include <fstream>
#include <spdlog/sinks/ringbuffer_sink.h>
#include <spdlog/spdlog.h>
#include <sstream>
#include <stdexcept>

using namespace snan::skse;
using Microsoft::WRL::ComPtr;

TEST_CASE("The installed lighting is used only with the host buffer sizes it was compiled for", "[deferred-ownership][host-buffers]") {
    // A live change in the host's menu must never hand the compiled lighting a buffer of another layout.
    snan::viewer::HostBufferSizes sizes;
    CHECK(sizes.Check({0, 0, 0}) == -1);
    CHECK(sizes.Check({256, 0, 1024}) == -1); // The first sizes seen are the compiled ones.
    CHECK(sizes.Check({256, 512, 1024}) == -1); // b6 bound for the first time.
    CHECK(sizes.Check({256, 512, 1024}) == -1);
    CHECK(sizes.Check({256, 0, 1024}) == -1); // Unbound is the caller's to judge.
    CHECK(sizes.Check({256, 528, 1024}) == 6);
    CHECK(sizes.Check({272, 512, 1024}) == 5);
    CHECK(sizes.Check({256, 512, 1040}) == 12);
    CHECK(sizes.Check({256, 512, 1024}) == -1); // The old layout is still the compiled one.
    CHECK(sizes.First(1) == 512);
}

TEST_CASE("Deferred pass ownership survives only a verified Community Shaders chain", "[deferred-ownership]") {
    // Only module identities are used. No shader loader, trampoline or device.
    int modules[4]{};
    const auto cs = reinterpret_cast<HMODULE>(&modules[0]);
    const auto terrain = reinterpret_cast<HMODULE>(&modules[1]);
    const auto game = reinterpret_cast<HMODULE>(&modules[2]);
    const auto self = reinterpret_cast<HMODULE>(&modules[3]);
    snan::viewer::DeferredPassOwnership pass;
    // The anchor stays with the game unless a section says otherwise, so only the call itself counts.
    const auto owns = [&](HMODULE renderer, HMODULE site, bool plugin, HMODULE anchor) {
        return pass.OwnsCall({.renderer = renderer, .game = game, .self = self, .site = site, .anchor = anchor, .sitePlugin = plugin});
    };
    const auto dormant = [&](HMODULE renderer, HMODULE site, HMODULE anchor) {
        return pass.Dormant({.renderer = renderer, .game = game, .self = self, .site = site, .anchor = anchor});
    };
    SECTION("Direct CS at DataLoaded also works without the earlier observation") {
        CHECK(owns(cs, cs, true, cs));
        CHECK(owns(cs, cs, false, game));
        CHECK_FALSE(owns(cs, terrain, true, game));
        CHECK_FALSE(dormant(cs, cs, cs));
    }
    SECTION("A later SKSE plugin wraps the CS call observed at PostPostLoad") {
        pass.ObservePostPostLoad(cs, cs);
        CHECK(owns(cs, terrain, true, game));
        CHECK_FALSE(owns(cs, game, false, game));
        CHECK_FALSE(owns(cs, nullptr, true, game));
        CHECK_FALSE(owns(nullptr, terrain, true, game));
        CHECK_FALSE(owns(game, terrain, true, terrain));
    }
    SECTION("The other call that CS patches shows that it is behind a third mod") {
        // Also for a mod that was there before our own look at PostPostLoad, and for one that is no SKSE plugin.
        pass.ObservePostPostLoad(cs, terrain);
        CHECK(owns(cs, terrain, true, cs));
        CHECK(owns(cs, terrain, false, cs));
        CHECK_FALSE(owns(cs, terrain, true, terrain));
        CHECK_FALSE(owns(cs, terrain, true, nullptr));
        // Not for a call that went back to the game, our own hook, an unknown stub or a missing renderer.
        CHECK_FALSE(owns(cs, game, false, cs));
        CHECK_FALSE(owns(cs, self, true, cs));
        CHECK_FALSE(owns(cs, nullptr, false, cs));
        CHECK_FALSE(owns(nullptr, terrain, true, nullptr));
        CHECK_FALSE(dormant(cs, terrain, cs));
        CHECK_FALSE(dormant(cs, game, cs));
    }
    SECTION("CS that turned its own hooks off is refused and recognized") {
        // As without EngineFixes.dll: it is loaded, and both calls are still the game's.
        pass.ObservePostPostLoad(cs, game);
        CHECK_FALSE(owns(cs, game, false, game));
        CHECK(dormant(cs, game, game));
        CHECK_FALSE(dormant(nullptr, game, game));
        CHECK_FALSE(dormant(cs, nullptr, nullptr));
        // Another mod at the call does not make it a deferred pass.
        CHECK_FALSE(owns(cs, terrain, true, game));
    }
    SECTION("ENB with a dormant CS DLL has no deferred pass") {
        pass.ObservePostPostLoad(cs, game);
        const bool owned = owns(cs, terrain, true, game);
        CHECK_FALSE(owned);
        LightingFallback lighting;
        lighting.SetHost({.loaded = true, .enb = true, .ownsPass = owned});
        CHECK_FALSE(lighting.CommunityShaders());
    }
}

TEST_CASE("A hooked call is followed to its module through every known kind of stub", "[deferred-ownership]") {
    using namespace snan::skse::safe_hook;
    constexpr std::size_t size = 4096;
    struct Code {
        std::uint8_t* at = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
        ~Code() { VirtualFree(at, 0, MEM_RELEASE); }
        std::uintptr_t Address(std::size_t offset) const { return reinterpret_cast<std::uintptr_t>(at + offset); }
        void Write(std::size_t offset, std::initializer_list<int> bytes) {
            for (const int b : bytes) at[offset++] = static_cast<std::uint8_t>(b);
        }
        void Relative(std::size_t offset, int opcode, std::size_t to) {
            const auto rel = static_cast<std::int32_t>(to) - static_cast<std::int32_t>(offset + 5);
            Write(offset, {opcode});
            std::memcpy(at + offset + 1, &rel, 4);
        }
        void Absolute(std::size_t offset, std::initializer_list<int> before, std::uintptr_t to, std::initializer_list<int> after = {}) {
            Write(offset, before);
            std::memcpy(at + offset + before.size(), &to, 8);
            Write(offset + before.size() + 8, after);
        }
    } code;
    REQUIRE(code.at);
    const auto system = GetModuleHandleW(L"ntdll.dll");
    const auto target = reinterpret_cast<std::uintptr_t>(GetProcAddress(system, "NtClose"));
    REQUIRE(target);
    code.Relative(0, 0xE8, 64);
    CHECK(DirectCallTarget(code.Address(0)) == code.Address(64));
    CHECK(CallOwner(code.Address(0)) == nullptr); // Nothing at the stub yet.

    SECTION("jmp [rip], as SKSE's trampoline and Community Shaders write it") {
        code.Absolute(64, {0xFF, 0x25, 0, 0, 0, 0}, target);
        CHECK(EntryJumpTarget(code.Address(64)) == target);
    }
    SECTION("mov rax, imm64; jmp rax") { code.Absolute(64, {0x48, 0xB8}, target, {0xFF, 0xE0}); }
    SECTION("mov r10, imm64; jmp r10") { code.Absolute(64, {0x49, 0xBA}, target, {0x41, 0xFF, 0xE2}); }
    SECTION("mov r11, imm64; jmp r11") { code.Absolute(64, {0x49, 0xBB}, target, {0x41, 0xFF, 0xE3}); }
    SECTION("the shortest form at the very end of its memory") {
        code.Relative(0, 0xE8, size - 12);
        code.Absolute(size - 12, {0x48, 0xB8}, target, {0xFF, 0xE0});
    }
    SECTION("one mod in front of another") {
        code.Relative(64, 0xE9, 128);
        code.Absolute(128, {0x49, 0xBB}, code.Address(192), {0x41, 0xFF, 0xE3});
        code.Absolute(192, {0xFF, 0x25, 0, 0, 0, 0}, target);
    }
    CHECK(CallOwner(code.Address(0)) == system);

    // What is not such a call or stub has no owner, and a circle ends.
    code.Relative(0, 0xE8, 64);
    code.Absolute(64, {0x48, 0xB8}, target, {0xFF, 0xE1}); // jmp rcx
    CHECK(CallOwner(code.Address(0)) == nullptr);
    code.Absolute(64, {0x49, 0xBA}, target, {0x41, 0xFF, 0xE3}); // loads r10, jumps to r11
    CHECK(CallOwner(code.Address(0)) == nullptr);
    code.Absolute(64, {0x48, 0xB8}, 16, {0xFF, 0xE0});
    CHECK(CallOwner(code.Address(0)) == nullptr);
    code.Relative(64, 0xE9, 128);
    code.Relative(128, 0xE9, 64);
    CHECK(CallOwner(code.Address(0)) == nullptr);
    code.Relative(0, 0xE9, 64);
    CHECK(CallOwner(code.Address(0)) == nullptr);
    CHECK(CallOwner(0) == nullptr);
    CHECK(FormatEntryBytesHex(code.Address(0), 2) == "E9 3B");
    CHECK(FormatEntryBytesHex(16, 2) == "<unreadable>");
}

TEST_CASE("Open Shaders keeps its runtime switch for linear lighting and compiles without a warning", "[community-lighting]") {
    namespace fs = std::filesystem;
    struct Folder {
        fs::path path = fs::current_path() / ("open-shaders-" + std::to_string(GetCurrentProcessId()));
        ~Folder() { std::error_code ec; fs::remove_all(path, ec); }
    } folder;
    const auto host = folder.path / "Shaders", plugin = folder.path / "SKSE/SkyrimNanite";
    const auto settings = folder.path / "SKSE/CommunityShaders/SettingsUser.json";
    const auto shaders = fs::path(PROJECT_ROOT) / "src/viewer/Shaders";
    fs::create_directories(host);
    fs::create_directories(plugin / "Shaders");
    fs::create_directories(settings.parent_path());
    fs::copy_file(shaders / "NativeSurface.hlsli", plugin / "Shaders/NativeSurface.hlsli");
    WriteOpenShadersHost(host);
    std::string error, warnings;
    UINT mipBiasIndex = 0;
    // The macros of the real build, checked in front of the real shader.
    const auto compile = [&](std::string_view contract) {
        std::ofstream(plugin / "Shaders/CommunityLighting.hlsl") << contract << '\n' << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
        error = warnings = {};
        return snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings).has_value();
    };
    constexpr auto dynamic = R"(
#if !defined(SNAN_DYNAMIC_LL) || !defined(SNAN_COLOR_MANAGEMENT) || !defined(SNAN_TONEMAP_OWNER) || !defined(GRASS_LIGHTING) || !defined(IBL)
#error Expected Open Shaders with all of its features
#endif
#ifndef SNAN_FOLIAGE_AMBIENT_FLIP
#error Missing the host's TREE_ANIM ambient control
#endif
#if defined(ENABLE_LL) || defined(ENABLE_ACESCG)
#error The host defines these itself
#endif)";
    for (const auto* json : {"{}", R"({"General":{"Post Processing Mode":"PostProcessing"},"Linear Lighting":{"enableACEScg":true}})",
                             R"({"Disable at Boot":{"LinearLighting":true}})"}) {
        CAPTURE(json);
        std::ofstream(settings) << json;
        const bool compiled = compile(dynamic);
        INFO(error);
        REQUIRE(compiled);
        CHECK(warnings == "");
        CHECK(error == "");
        CHECK(mipBiasIndex == 3);
    }
    // Before 2.27 there was no adapter.
    fs::rename(host / "Common/ColorManagement.hlsli", host / "adapter");
    const bool older = compile("#if !defined(SNAN_DYNAMIC_LL) || defined(SNAN_COLOR_MANAGEMENT)\n#error Expected Open Shaders without the adapter\n#endif");
    INFO(error);
    REQUIRE(older);
    CHECK(warnings == "");
    fs::rename(host / "adapter", host / "Common/ColorManagement.hlsli");
    // Keep the dynamic color API usable without the optional foliage control.
    const auto sharedFile = host / "Common/SharedData.hlsli";
    std::string layout{std::istreambuf_iterator<char>(std::ifstream(sharedFile).rdbuf()), {}};
    const auto flip = layout.find("EnableFoliageAmbientFlip");
    REQUIRE(flip != layout.npos);
    std::ofstream(sharedFile) << layout.insert(flip, "Unused");
    REQUIRE(compile("#ifdef SNAN_FOLIAGE_AMBIENT_FLIP\n#error No foliage control in this layout\n#endif"));
    CHECK(warnings.empty());
    // The same headers taken for Community Shaders 2.x. This is what 0.2.4 did.
    std::string color{std::istreambuf_iterator<char>(std::ifstream(host / "Common/Color.hlsli").rdbuf()), {}};
    const auto name = color.find("float3 DiffuseToWorking(");
    REQUIRE(name != color.npos);
    std::ofstream(host / "Common/Color.hlsli") << color.insert(name + 6, " ");
    std::ofstream(settings) << "{}";
    CHECK_FALSE(compile("#if defined(SNAN_DYNAMIC_LL) || !defined(ENABLE_LL)\n#error Expected the compile time switch\n#endif"));
    CHECK(error.contains("ENABLE_LL"));
    CHECK(error.contains("DiffuseToWorking"));
    // Community Shaders 2.x itself keeps its compile time switch.
    for (const auto* feature : {"IBL", "GrassLighting"}) fs::remove_all(host / feature);
    WriteTestHostShaders(host / "Common");
    std::ofstream(host / "Common/ColorManagement.hlsli") << '\n'; // Its Color.hlsli has everything.
    const bool community = compile("#if defined(SNAN_DYNAMIC_LL) || !defined(ENABLE_LL)\n#error Expected Community Shaders\n#endif");
    INFO(error);
    CHECK(community);
    CHECK(mipBiasIndex == 3);
    // CSX for Skyrim VR has it in the middle of a row.
    std::string shared{std::istreambuf_iterator<char>(std::ifstream(host / "Common/SharedData.hlsli").rdbuf()), {}};
    const std::string_view usual = "float3 DirLightDirection; float MipBias;";
    REQUIRE(shared.find(usual) != shared.npos);
    std::ofstream(host / "Common/SharedData.hlsli")
        << shared.replace(shared.find(usual), usual.size(), "float3 DirLightDirection; uint InMapMenu; bool HideSky; uint pad1; float MipBias; float pad2;");
    const bool expanded = compile("");
    INFO(error);
    CHECK(expanded);
    CHECK(mipBiasIndex == 6);
}

TEST_CASE("Community Shaders 1.0.0 headers compile cleanly without MipBias or newer Color helpers", "[community-lighting]") {
    namespace fs = std::filesystem;
    struct Folder {
        fs::path path = fs::current_path() / ("cs-100-" + std::to_string(GetCurrentProcessId()));
        ~Folder() { std::error_code ec; fs::remove_all(path, ec); }
    } folder;
    const auto host = folder.path / "Shaders", common = host / "Common", plugin = folder.path / "SKSE/SkyrimNanite";
    const auto settings = folder.path / "SKSE/CommunityShaders/SettingsUser.json";
    const auto shaders = fs::path(PROJECT_ROOT) / "src/viewer/Shaders";
    fs::create_directories(common);
    fs::create_directories(host / "TerrainShadows");
    fs::create_directories(host / "CloudShadows");
    fs::create_directories(host / "Features");
    fs::create_directories(plugin / "Shaders");
    fs::create_directories(settings.parent_path());
    fs::copy_file(shaders / "NativeSurface.hlsli", plugin / "Shaders/NativeSurface.hlsli");

    // Faithful CS v1.0.0 header contract: no ColorManagement.hlsli, no Color::Diffuse/Ambient/RGBToYCoCg,
    // no SharedData::GetAmbient or MipBias, no ShadowSampling::GetDirectionalLighting, 4-arg GetWorldShadow
    // calling TerrainShadows/CloudShadows WITHOUT including them (and unguarded feature headers!),
    // plus CameraView[1] eye-array FrameBuffer.
    std::ofstream(common / "Permutation.hlsli") << '\n';
    std::ofstream(common / "FrameBuffer.hlsli") << R"(
#ifndef __FRAMEBUFFER_DEPENDENCY_HLSL__
#define __FRAMEBUFFER_DEPENDENCY_HLSL__
namespace FrameBuffer {
    cbuffer PerFrame : register(b12) {
        row_major float4x4 CameraView[1];
        float4 CameraPosAdjust[1];
        float4 CameraPreviousPosAdjust[1];
    };
}
#endif
)";
    std::ofstream(common / "SharedData.hlsli") << R"(
#ifndef __SHARED_DATA_DEPENDENCY_HLSL__
#define __SHARED_DATA_DEPENDENCY_HLSL__
#include "Common/FrameBuffer.hlsli"
namespace SharedData {
    cbuffer SharedData : register(b5) {
        float4 WaterData[25];
        row_major float3x4 DirectionalAmbient;
        float4 DirLightDirection;
        float4 DirLightColor;
        float4 CameraData;
        float4 BufferDim;
        float Timer;
        uint FrameCount;
        uint FrameCountAlwaysActive;
        bool InInterior;
        bool InMapMenu;
    };
    struct GrassLightingSettings {
        float Glossiness;
        float SpecularStrength;
        float SubsurfaceScatteringAmount;
        bool OverrideComplexGrassSettings;
        float BasicGrassBrightness;
        float3 pad0;
    };
    struct TerraOccSettings {
        bool EnableTerrainShadow;
        float3 Scale;
        float2 ZRange;
        float2 Offset;
    };
    cbuffer FeatureData : register(b6) {
        GrassLightingSettings grassLightingSettings;
        TerraOccSettings terraOccSettings;
    };
}
#endif
)";
    std::ofstream(common / "Color.hlsli") << R"(
namespace Color {
    float RGBToLuminance(float3 color) { return dot(color, float3(0.2125, 0.7154, 0.0721)); }
    float3 GammaToLinear(float3 color) { return pow(abs(color), 2.2); }
    float3 LinearToGamma(float3 color) { return pow(abs(color), 1.0 / 2.2); }
}
)";
    // Intentionally NO include guards, matching real CS v1.0.0 feature headers.
    std::ofstream(host / "TerrainShadows/TerrainShadows.hlsli") << R"(
namespace TerrainShadows {
    Texture2D<float2> ShadowHeightTexture : register(t60);
    float GetTerrainShadow(const float3 worldPos, SamplerState samp) {
        return SharedData::terraOccSettings.EnableTerrainShadow ? saturate(ShadowHeightTexture.SampleLevel(samp, worldPos.xy * 0.0, 0).x) : 1.0;
    }
}
)";
    std::ofstream(host / "CloudShadows/CloudShadows.hlsli") << R"(
namespace CloudShadows {
    TextureCube<float4> CloudShadowsTexture : register(t25);
    float GetCloudShadowMult(float3 worldPosition, SamplerState samp) {
        return 1.0 - saturate(CloudShadowsTexture.SampleLevel(samp, worldPosition, 0).w);
    }
}
)";
    std::ofstream(common / "ShadowSampling.hlsli") << R"(
#include "Common/SharedData.hlsli"
namespace ShadowSampling {
    float GetWorldShadow(float3 positionWS, float depth, float3 offset, uint eyeIndex) {
        float worldShadow = 1.0 + depth * 0.0;
#if defined(TERRAIN_SHADOWS)
        worldShadow = TerrainShadows::GetTerrainShadow(positionWS + offset + FrameBuffer::CameraPosAdjust[eyeIndex].xyz, LinearSampler);
        if (worldShadow == 0.0) return 0.0;
#endif
#if defined(CLOUD_SHADOWS)
        worldShadow *= CloudShadows::GetCloudShadowMult(positionWS + offset, LinearSampler);
#endif
        return worldShadow;
    }
}
)";
    std::ofstream(common / "MotionBlur.hlsli") << R"(
namespace MotionBlur {
    float2 GetSSMotionVector(float4 a_wsPosition, float4 a_previousWSPosition, uint a_eyeIndex = 0) {
        return (a_wsPosition.xy - a_previousWSPosition.xy) * 0.0 + float(a_eyeIndex) * 0.0;
    }
}
)";
    std::ofstream(common / "GBuffer.hlsli") << R"(
namespace GBuffer {
    half2 EncodeNormal(half3 n) { return n.xy; }
}
)";
    std::ofstream(host / "AmbientCompositeCS.hlsl") << "// CS 1.0.0 SSGI ambient composite\n";
    std::ofstream(host / "Lighting.hlsl") << "#if !(defined(DEFERRED) && defined(SSGI))\n// CS 1.0.0-1.3.6 ambient path\n#endif\n";
    std::ofstream(host / "Features/ScreenSpaceGI.ini") << "[Info]\nVersion = 1-0-0\n";

    constexpr auto contract = R"(
#if !defined(SNAN_LEGACY_CS_DIFFUSE) || !defined(SNAN_LEGACY_CS_NORM) || !defined(SNAN_LEGACY_CS_AMBIENT_COLOR) || !defined(SNAN_NO_YCOCG) || !defined(SNAN_LEGACY_CS_AMBIENT) || !defined(SNAN_LEGACY_CS_DIR_LIGHT) || !defined(SNAN_WORLD_SHADOW_4ARG) || !defined(SNAN_EYE_ARRAY) || !defined(TERRAIN_SHADOWS) || !defined(CLOUD_SHADOWS) || !defined(SNAN_INCLUDE_TERRAIN_SHADOWS) || !defined(SNAN_INCLUDE_CLOUD_SHADOWS) || !defined(SNAN_LEGACY_SSGI)
#error Expected Community Shaders 1.0.0 compatibility macros (with TerrainShadows, CloudShadows, and legacy SSGI)
#endif
#if defined(SNAN_DYNAMIC_LL) || defined(SNAN_COLOR_MANAGEMENT) || defined(ENABLE_LL)
#error Unexpected modern color pipeline macros on CS 1.0.0
#endif)";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << contract << '\n' << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();

    std::string error, warnings;
    UINT mipBiasIndex = 36;
    const auto compiled = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(compiled.has_value());
    CHECK(error.empty());
    CHECK(warnings.empty());
    CHECK(mipBiasIndex == UINT_MAX);

    // Disabling ScreenSpaceGI at boot must turn off SNAN_LEGACY_SSGI.
    std::ofstream(settings) << R"({"Disable at Boot":{"ScreenSpaceGI":true}})";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#ifdef SNAN_LEGACY_SSGI\n#error Expected legacy SSGI disabled at boot\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    const auto noSsgi = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(noSsgi.has_value());
    CHECK(warnings.empty());

    // CS 1.2.0–1.4.7: Color::Diffuse exists without VanillaNormalization.
    std::ofstream(common / "Color.hlsli") << R"(
namespace Color {
    float3 Diffuse(float3 v) { return v; }
    float3 Saturation(float3 color, float saturation) { return color * saturation; }
    float RGBToLuminance(float3 color) { return dot(color, float3(0.2125, 0.7154, 0.0721)); }
}
)";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#if defined(SNAN_LEGACY_CS_DIFFUSE) || !defined(SNAN_LEGACY_CS_NORM)\n#error Expected CS 1.2 diffuse + legacy norm\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    const auto cs12 = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(cs12.has_value());
    CHECK(warnings.empty());

    // CS 1.3.0–1.4.11: legacy IBL uses EnableDiffuseIBL + 1-arg GetDiffuseIBL (v1.3) or GetIBLColor (v1.4).
    fs::create_directories(host / "IBL");
    std::ofstream(common / "SharedData.hlsli") << R"(
#ifndef __SHARED_DATA_DEPENDENCY_HLSL__
#define __SHARED_DATA_DEPENDENCY_HLSL__
#include "Common/FrameBuffer.hlsli"
namespace SharedData {
    cbuffer SharedData : register(b5) {
        row_major float3x4 DirectionalAmbient;
        float4 DirLightDirection;
        float4 DirLightColor;
        float3 padMip;
        float MipBias;
    };
    struct GrassLightingSettings { bool OverrideComplexGrassSettings; float BasicGrassBrightness; float2 pad0; };
    struct TerraOccSettings { bool EnableTerrainShadow; float3 Scale; float2 ZRange; float2 Offset; };
    struct IBLSettings { uint EnableDiffuseIBL; float DiffuseIBLScale; float DALCAmount; float IBLSaturation; };
    cbuffer FeatureData : register(b6) {
        GrassLightingSettings grassLightingSettings;
        TerraOccSettings terraOccSettings;
        IBLSettings iblSettings;
    };
}
#endif
)";
    std::ofstream(host / "IBL/IBL.hlsli") << R"(
#ifndef __IBL_HLSLI__
#define __IBL_HLSLI__
namespace ImageBasedLighting {
    float3 GetDiffuseIBL(float3 rayDir) { return abs(rayDir) * 0.25; }
}
#endif
)";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#if !defined(IBL) || !defined(SNAN_LEGACY_IBL) || SNAN_LEGACY_IBL != 1\n#error Expected CS 1.3 legacy IBL level 1\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    mipBiasIndex = 36;
    const auto cs13Ibl = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(cs13Ibl.has_value());
    CHECK(warnings.empty());
    CHECK(mipBiasIndex == 5 * 4 + 3);

    std::ofstream(host / "IBL/IBL.hlsli") << R"(
#ifndef __IBL_HLSLI__
#define __IBL_HLSLI__
namespace ImageBasedLighting {
    float3 GetDiffuseIBL(float3 rayDir) { return abs(rayDir) * 0.25; }
    float3 GetIBLColor(float3 rayDir) { return abs(rayDir) * 0.5; }
}
#endif
)";
    // CS 1.4.0–1.4.6 (level 2): must call Color::LinearToGamma (fails if LinearToGamma is absent).
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#if !defined(IBL) || !defined(SNAN_LEGACY_IBL) || SNAN_LEGACY_IBL != 2\n#error Expected CS 1.4.0-1.4.6 legacy IBL level 2\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    CHECK_FALSE(snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings).has_value());
    CHECK(error.contains("LinearToGamma"));

    std::ofstream(common / "Color.hlsli") << R"(
namespace Color {
    float3 Diffuse(float3 v) { return v; }
    float3 Saturation(float3 color, float saturation) { return color * saturation; }
    float3 LinearToGamma(float3 color) { return pow(abs(color), 1.0 / 1.8); }
    float RGBToLuminance(float3 color) { return dot(color, float3(0.2125, 0.7154, 0.0721)); }
}
)";
    error.clear();
    warnings.clear();
    const auto cs140Ibl = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(cs140Ibl.has_value());
    CHECK(warnings.empty());

    // CS 1.4.7–1.4.11 (level 3): must call Color::IrradianceToGamma (LinearToGamma intentionally absent).
    std::ofstream(common / "Color.hlsli") << R"(
namespace Color {
    float3 Diffuse(float3 v) { return v; }
    float3 Saturation(float3 color, float saturation) { return color * saturation; }
    float3 IrradianceToGamma(float3 color) { return pow(abs(color), 1.0 / 1.6); }
    float RGBToLuminance(float3 color) { return dot(color, float3(0.2125, 0.7154, 0.0721)); }
}
)";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#if !defined(IBL) || !defined(SNAN_LEGACY_IBL) || SNAN_LEGACY_IBL != 3\n#error Expected CS 1.4.7-1.4.11 legacy IBL level 3\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    const auto cs147Ibl = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(cs147Ibl.has_value());
    CHECK(warnings.empty());
    fs::remove_all(host / "IBL");

    // CS 1.3.6: Lighting.hlsl still strips ambient under defined(SSGI), so AmbientCompositeCS.hlsl enables SNAN_LEGACY_SSGI.
    std::ofstream(settings) << R"({"Disable at Boot":{"ScreenSpaceGI":false}})";
    std::ofstream(host / "Lighting.hlsl") << "#if defined(DEFERRED) && defined(SSGI)\n#else\n// CS 1.3.6 ambient\n#endif\n";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#if !defined(SNAN_LEGACY_SSGI)\n#error Expected CS 1.3.6 legacy SSGI active when Lighting.hlsl has defined(SSGI)\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    const auto cs136Ssgi = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(cs136Ssgi.has_value());
    CHECK(warnings.empty());

    // CS 1.4.x with a stale leftover AmbientCompositeCS.hlsl: Lighting.hlsl no longer checks defined(SSGI),
    // so SNAN_LEGACY_SSGI must NOT be set.
    std::ofstream(host / "Lighting.hlsl") << "// CS 1.4+ Lighting.hlsl handles ambient unconditionally\n";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#ifdef SNAN_LEGACY_SSGI\n#error Stale AmbientCompositeCS.hlsl must not trigger SNAN_LEGACY_SSGI on CS 1.4+\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    const auto cs14Stale = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(cs14Stale.has_value());
    CHECK(warnings.empty());

    // CS 2.x (TonemapOwnerPostProcessingFallback, no SSGISettings in SharedData) with a stale leftover
    // AmbientCompositeCS.hlsl (and even a stale Lighting.hlsl) must never enable SNAN_LEGACY_SSGI.
    std::ofstream(host / "Lighting.hlsl") << "#if defined(DEFERRED) && defined(SSGI)\n#endif\n";
    std::ofstream(common / "Color.hlsli") << "namespace Color { float3 Albedo(float3 v) { return v; } float3 Diffuse(float3 v) { return v; } float VanillaNormalization() { return 1.0; } float3 RGBToYCoCg(float3 v) { return v; } static const float BRDFScale = 1.0; }\n";
    std::ofstream(common / "ColorManagement.hlsli") << R"(
#include "Common/Color.hlsli"
namespace Color { float3 Ambient(float3 v) { return v; } }
namespace ColorManagement {
    float3 DiffuseToWorking(float3 v) { return v; }
    float3 SRGBToWorking(float3 v) { return v; }
    float SRGBToWorking(float v) { return v; }
}
)";
    std::ofstream(common / "SharedData.hlsli") << R"(
#ifndef __SHARED_DATA_DEPENDENCY_HLSL__
#define __SHARED_DATA_DEPENDENCY_HLSL__
#include "Common/FrameBuffer.hlsli"
namespace SharedData {
    static const uint TonemapOwnerPostProcessing = 1;
    static const uint TonemapOwnerPostProcessingFallback = 2;
    cbuffer SharedData : register(b5) {
        row_major float3x4 DirectionalAmbient;
        float4 DirLightDirection;
        float4 DirLightColor;
        float3 padMip;
        float MipBias;
        uint TonemapOwner;
    };
    struct GrassLightingSettings { bool OverrideComplexGrassSettings; float BasicGrassBrightness; float2 pad0; };
    struct TerraOccSettings { bool EnableTerrainShadow; float3 Scale; float2 ZRange; float2 Offset; };
    cbuffer FeatureData : register(b6) {
        GrassLightingSettings grassLightingSettings;
        TerraOccSettings terraOccSettings;
    };
    float3 GetAmbient(float3 n) { return max(0, mul(DirectionalAmbient, float4(n, 1.0))); }
}
#endif
)";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#ifdef SNAN_LEGACY_SSGI\n#error Stale AmbientCompositeCS.hlsl must not trigger SNAN_LEGACY_SSGI on CS 2.x\n#endif\n"
        << "#ifdef SNAN_LEGACY_CS_AMBIENT_COLOR\n#error Expected Color::Ambient detected in ColorManagement.hlsli\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    const auto cs2Stale = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(cs2Stale.has_value());
    CHECK(warnings.empty());

    // Open Shaders (dynamic Linear Lighting via Color::DiffuseToWorking) with stale AmbientCompositeCS.hlsl
    // must likewise never enable SNAN_LEGACY_SSGI.
    fs::remove(common / "ColorManagement.hlsli");
    std::ofstream(common / "Color.hlsli") << R"(
#define EPSILON_DIVISION 1e-6f
namespace Color {
    float3 DiffuseToWorking(float3 v) { return v; }
    float3 AuthoredColor(float3 v) { return v; }
    float3 Diffuse(float3 v) { return v; }
    float3 Ambient(float3 v) { return v; }
    float VanillaNormalization() { return 1.0; }
    float3 RGBToYCoCg(float3 v) { return v; }
    static const float BRDFScale = 1.0;
}
)";
    std::ofstream(common / "SharedData.hlsli") << R"(
#ifndef __SHARED_DATA_DEPENDENCY_HLSL__
#define __SHARED_DATA_DEPENDENCY_HLSL__
#include "Common/FrameBuffer.hlsli"
namespace SharedData {
    cbuffer SharedData : register(b5) {
        row_major float3x4 DirectionalAmbient;
        float4 DirLightDirection;
        float4 DirLightColor;
        float3 padMip;
        float MipBias;
    };
    struct GrassLightingSettings { bool OverrideComplexGrassSettings; float BasicGrassBrightness; float2 pad0; };
    struct TerraOccSettings { bool EnableTerrainShadow; float3 Scale; float2 ZRange; float2 Offset; };
    cbuffer FeatureData : register(b6) {
        GrassLightingSettings grassLightingSettings;
        TerraOccSettings terraOccSettings;
    };
    float3 GetAmbient(float3 n) { return max(0, mul(DirectionalAmbient, float4(n, 1.0))); }
}
#endif
)";
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl")
        << "#ifdef SNAN_LEGACY_SSGI\n#error Stale AmbientCompositeCS.hlsl must not trigger SNAN_LEGACY_SSGI on Open Shaders\n#endif\n"
        << "#ifndef SNAN_DYNAMIC_LL\n#error Expected SNAN_DYNAMIC_LL for Open Shaders\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    error.clear();
    warnings.clear();
    const auto openShadersStale = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    REQUIRE(openShadersStale.has_value());
    CHECK(warnings.empty());

    // An unrelated b5 layout with neither MipBias nor DirectionalAmbient must still be rejected.
    fs::remove(common / "ColorManagement.hlsli");
    std::ofstream(common / "Color.hlsli") << "namespace Color { float RGBToLuminance(float3 c) { return c.x; } }\n";
    std::ofstream(common / "SharedData.hlsli") << R"(
#ifndef __SHARED_DATA_DEPENDENCY_HLSL__
#define __SHARED_DATA_DEPENDENCY_HLSL__
#include "Common/FrameBuffer.hlsli"
namespace SharedData {
    cbuffer SharedData : register(b5) {
        float4 DirLightDirection;
        float4 DirLightColor;
    };
    struct GrassLightingSettings { bool OverrideComplexGrassSettings; float BasicGrassBrightness; float2 pad0; };
    struct TerraOccSettings { bool EnableTerrainShadow; float3 Scale; float2 ZRange; float2 Offset; };
    cbuffer FeatureData : register(b6) { GrassLightingSettings grassLightingSettings; TerraOccSettings terraOccSettings; };
    float3 GetAmbient(float3 n) { return float3(0.5, 0.5, 0.5) + DirLightColor.xyz * 0.0; }
}
#endif
)";
    {
        std::ofstream out(plugin / "Shaders/CommunityLighting.hlsl");
        std::ifstream in(shaders / "CommunityLighting.hlsl");
        out << in.rdbuf();
    }
    error.clear();
    warnings.clear();
    mipBiasIndex = 36;
    const auto rejected = snan::viewer::CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings);
    INFO(error);
    CHECK_FALSE(rejected.has_value());
    CHECK(error.contains("unrecognized SharedData layout for grass"));
}

TEST_CASE("Session support block contains the selected renderer and excludes profile paths", "[stability]") {
    diagnostics::Session session;
    session.runtime = "1.6.1170.0 (AE)";
    session.gpu = "RTX test";
    session.vramMiB = 16384;
    session.world = 60;
    session.dataset = 60;
    session.worldName = "Tamriel";
    session.host = "CS 2.1.3.0";
    session.lighting = "Linear Lighting=runtime ACEScg=true";
    session.recipe = R"(C:\Users\private user\cache\High)";
    session.bos = "3.4.1.1";
    session.swaps = 18742;
    for (const auto* mode : {"HW", "NVAPI", "SM5"}) {
        session.raster = mode;
        const auto message = session.Format();
        CHECK(message.starts_with("[Session Summary]\n"));
        CHECK(message.find("[Session Summary]", 1) == message.npos);
        CHECK(message.contains("SkyrimNanite " + diagnostics::Version()));
        CHECK(message.contains("Skyrim 1.6.1170.0 (AE)"));
        CHECK(message.contains("GPU RTX test | VRAM 16384 MiB"));
        CHECK(message.contains("CS 2.1.3.0 | Linear Lighting=runtime ACEScg=true"));
        CHECK(message.contains(std::string("SoftwareRaster=") + mode));
        CHECK(message.contains("High | World Tamriel (0000003C)"));
        CHECK(message.contains("BOS 3.4.1.1 | Active swaps (registered rules)=18742"));
        CHECK_FALSE(message.contains("private user"));
        CHECK_FALSE(message.contains("C:"));
    }
    session.recipe = "C:/Users/Alice/build\nfake";
    session.swaps.reset();
    CHECK(session.Format().contains("build fake"));
    CHECK_FALSE(session.Format().contains("Alice"));
    CHECK(diagnostics::Label("C:/Users/Alice") == "<redacted>");
    CHECK(session.Format().ends_with("=unknown"));
    CHECK(diagnostics::RedactProfiles(R"(C:\Users\Test User\file and D:/USERS/Other/log)") ==
          R"(C:\Users\<redacted>\file and D:/USERS/<redacted>/log)");
    CHECK(diagnostics::RedactProfiles("Data/SKSE/Plugins") == "Data/SKSE/Plugins");
    CHECK(diagnostics::RedactProfiles(R"(C:\\Users\\Private\\log)") == R"(C:\\Users\\<redacted>\\log)");
}

TEST_CASE("Community Shaders settings distinguish disabled, dynamic, and unavailable lighting", "[stability]") {
    using diagnostics::HostLighting;
    CHECK(HostLighting("") == "Linear Lighting=unknown ACEScg=unknown");
    CHECK(HostLighting(R"({"General":{"Post Processing Mode":"PostProcessing"}})") ==
          "Linear Lighting=runtime ACEScg=false (settings)");
    CHECK(HostLighting(R"({"Linear Lighting":{"enableACEScg": true}})") ==
          "Linear Lighting=runtime ACEScg=true (settings)");
    CHECK(HostLighting(R"({"Disable at Boot":{"LinearLighting":1},"Linear Lighting":{"enableACEScg":true}})") ==
          "Linear Lighting=disabled ACEScg=false (settings)");
    CHECK(HostLighting(R"({"Disable at Boot":{"PostProcessing":true}})") ==
          "Linear Lighting=disabled ACEScg=false (settings)");
}

TEST_CASE("Community Shaders resolves ACEScg from ordered baselines and user differences", "[stability][acescg]") {
    namespace fs = std::filesystem;
    const auto root = fs::current_path() / ("snan-acescg-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};
    const auto on = root / "Presets/Bottled/Baseline";
    const auto off = root / "Presets/Other/Baseline";
    REQUIRE(fs::create_directories(on));
    REQUIRE(fs::create_directories(off));
    auto check = [&](std::string_view json, bool expected) {
        CAPTURE(json);
        CHECK(snan::viewer::ResolveACEScg(json, root) == expected);
        CHECK(diagnostics::HostLighting(json, root) ==
              std::format("Linear Lighting=runtime ACEScg={} (settings)", expected));
    };
    constexpr auto bottled = R"({"Presets":{"baselinePackIds":["Bottled"]}})";
    check("{}", false);
    check("{", false);
    check(R"({"Presets":{"baselinePackIds":["Missing"]}})", false);
    check(bottled, false);
    std::ofstream(on / "LinearLighting.json") << R"({"enableACEScg":1})";
    std::ofstream(off / "LinearLighting.json") << R"({"enableACEScg":0})";
    check(bottled, true);
    check(R"({"Presets":{"baselinePackIds":["Bottled"]},"Linear Lighting":{"enableACEScg":0}})", false);
    check(R"({"Presets":{"baselinePackIds":["Bottled"]},"Linear Lighting":{"enableACEScg":false}})", false);
    check(R"({"Presets":{"baselinePackIds":["Other"]},"Linear Lighting":{"enableACEScg":true}})", true);
    check(R"({"Presets":{"baselinePackIds":["Bottled","Other"]}})", false);
    check(R"({"Presets":{"baselinePackIds":["Other","Bottled","Missing"]}})", true);
    std::ofstream(on / "z_LINEARLIGHTING.JSON") << R"({"enableACEScg":false})";
    std::ofstream(on / "x_LinearLighting.json") << R"({"enableACEScg":true})";
    check(bottled, false);
    std::ofstream(on / "z_LINEARLIGHTING.JSON") << R"({"_metadata":{"enabled":false},"enableACEScg":0})";
    std::ofstream(on / "zz_LinearLighting.json") << R"({"enableACEScg":false)";
    std::ofstream(on / "zzzLinearLighting.json") << R"({"enableACEScg":false})";
    check(bottled, true);
    std::ofstream(on / "zz_LinearLighting.json") << R"({"Linear Lighting":{"enableACEScg":0}})";
    check(bottled, false);
}

TEST_CASE("BOS support counts resolved swaps only, and never invents a missing count", "[stability]") {
    constexpr auto log = "[time] 777 swaps found\r\n[time] ************RESULT************\r\n"
                         "[time] 507 form-form swaps\r\n[time] 509 conditional form swaps\r\n"
                         "[time] 17726 ref-form swaps\r\n[time] 1065 ref property overrides\r\n"
                         "[time] **********CONFLICTS***********\r\n[time] 88 swaps\r\n";
    CHECK(diagnostics::RegisteredSwaps(log) == 18742);
    CHECK_FALSE(diagnostics::RegisteredSwaps("10 swaps found"));
    CHECK_FALSE(diagnostics::RegisteredSwaps("**RESULT**\n100 form-form swaps\n"));
    CHECK_FALSE(diagnostics::RegisteredSwaps("**RESULT**\ninvalid swaps\n****END****"));
    CHECK(diagnostics::RegisteredSwaps("**RESULT**\n0 ref-form swaps\n****END****") == 0);
}

TEST_CASE("The stall timer emits once after twelve seconds and rearms on progress", "[stability]") {
    using namespace diagnostics;
    StallDetector detector;
    const auto stalled = StallDetector::Sample(2000, Phase::Cells);
    CHECK_FALSE(detector.Poll(30000, 0, false));
    CHECK_FALSE(detector.Poll(1999, stalled, false));
    CHECK_FALSE(detector.Poll(14000, stalled, false));
    CHECK(detector.Poll(14001, stalled, false));
    CHECK_FALSE(detector.Poll(54000, stalled, false));
    const auto menu = StallDetector::Sample(54000, Phase::Between);
    CHECK_FALSE(detector.Poll(99000, menu, true));
    const auto loading = StallDetector::Sample(99001, Phase::Transition);
    CHECK_FALSE(detector.Poll(150000, loading, true));
    const auto resumed = StallDetector::Sample(150000, Phase::Upload);
    CHECK_FALSE(detector.Poll(150001, resumed, false));
    CHECK(detector.Poll(162001, resumed, false));
    CHECK_FALSE(detector.Poll(180000, resumed, false));
}

TEST_CASE("A background or minimized game gets a full stall timeout on return", "[stability]") {
    using namespace diagnostics;
    StallDetector detector;
    const auto sample = StallDetector::Sample(1000, Phase::Between);
    CHECK_FALSE(detector.Poll(2000, sample, false, true));
    CHECK_FALSE(detector.Poll(3000, sample, false, false));
    CHECK_FALSE(detector.Poll(60000, sample, false, false));
    CHECK_FALSE(detector.Poll(61000, sample, false, true));
    CHECK_FALSE(detector.Poll(73000, sample, false, true));
    CHECK(detector.Poll(73001, sample, false, true));
    CHECK_FALSE(detector.Poll(74000, sample, false, false));
    CHECK_FALSE(detector.Poll(80000, sample, false, true));
    CHECK_FALSE(detector.Poll(93000, sample, false, true));
    CHECK(detector.Poll(106000, StallDetector::Sample(93500, Phase::Render), false, true));
}

TEST_CASE("Frame ownership and form-map lifetime are preserved across worker callbacks", "[stability]") {
    CHECK(diagnostics::OwnsFrame(7, 7, 3));
    CHECK_FALSE(diagnostics::OwnsFrame(3, 7, 3));
    CHECK(diagnostics::OwnsFrame(3, 0, 3));
    CHECK_FALSE(diagnostics::OwnsFrame(4, 0, 3));
    struct Guard {
        bool& held;
        explicit Guard(bool& value) : held(value) { held = true; }
        ~Guard() { held = false; }
    };
    bool held{};
    auto owner = std::make_shared<int>(42);
    const auto ref = diagnostics::PinUnderLock<Guard>(held, [&] {
        CHECK(held);
        return owner.get();
    }, [&](int* raw) {
        CHECK(held);
        CHECK(raw == owner.get());
        return owner;
    });
    owner.reset();
    CHECK_FALSE(held);
    CHECK(*ref == 42);
}

TEST_CASE("A blocked world load cannot accumulate workers or publish a superseded request", "[stability]") {
    using namespace std::chrono_literals;
    std::binary_semaphore entered(0), resume(0), done(0);
    std::atomic<bool> cancelled{}, ranObsolete{};
    WorldLoader loader;
    loader.Submit([&](std::stop_token stop) {
        entered.release();
        (void)resume.try_acquire_for(5s);
        cancelled = stop.stop_requested();
    });
    REQUIRE(entered.try_acquire_for(5s));
    for (int i = 0; i < 32; ++i)
        loader.Submit([&](std::stop_token) { ranObsolete = true; });
    loader.Submit([&](std::stop_token stop) { if (!stop.stop_requested()) done.release(); });
    resume.release();
    REQUIRE(done.try_acquire_for(5s));
    loader.Shutdown();
    CHECK(cancelled.load());
    CHECK_FALSE(ranObsolete.load());
    loader.Submit([&](std::stop_token) { done.release(); });
    REQUIRE(done.try_acquire_for(5s));
    loader.Shutdown();
}

TEST_CASE("Queued object finish must never install null over an existing layer", "[stability]") {
    int oldLayer{}, replacement{};
    struct Node { int* objects; } node{&oldLayer};
    struct Task { Node* terrainNode; int* objectLayer; } task{&node, nullptr};
    CHECK_FALSE(guards::CanFinishQueuedObject<Task>(nullptr));
    CHECK_FALSE(guards::CanFinishQueuedObject(&task));
    node.objects = nullptr;
    CHECK_FALSE(guards::CanFinishQueuedObject(&task));
    task.objectLayer = &replacement;
    CHECK(guards::CanFinishQueuedObject(&task));
    node.objects = &oldLayer;
    CHECK(guards::CanFinishQueuedObject(&task));
    task.terrainNode = nullptr;
    CHECK_FALSE(guards::CanFinishQueuedObject(&task));
}

TEST_CASE("A busy GPU query slot stays in flight in the plugin", "[stability]") {
    snan::viewer::RendererConfig config;
    CHECK(config.CanRecord(true));
    config.nonblockingReadback = true;
    CHECK(config.CanRecord(false));
    CHECK_FALSE(config.CanRecord(true));
}

TEST_CASE("A stuck staging copy exhausts one budget across all optional readbacks", "[stability]") {
    struct Context {
        unsigned polls{}, flushes{};
        HRESULT result{DXGI_ERROR_WAS_STILL_DRAWING};
        HRESULT Map(ID3D11Resource*, UINT, D3D11_MAP, UINT flags, D3D11_MAPPED_SUBRESOURCE*) {
            CHECK(flags == D3D11_MAP_FLAG_DO_NOT_WAIT);
            ++polls;
            return result;
        }
        void Flush() { ++flushes; }
    } ctx;
    ReadbackBudget budget;
    D3D11_MAPPED_SUBRESOURCE mapped{};
    std::chrono::steady_clock::time_point time{};
    const auto now = [&] { return time += std::chrono::milliseconds(100); };
    CHECK_FALSE(budget.Map(&ctx, nullptr, mapped, now));
    CHECK(ctx.flushes == 1);
    const auto polls = ctx.polls;
    CHECK(polls == 5);
    CHECK_FALSE(budget.Map(&ctx, nullptr, mapped, now));
    CHECK(ctx.polls == polls);
    ctx.result = S_OK;
    CHECK(ReadbackBudget{}.Map(&ctx, nullptr, mapped, now));
    CHECK(ctx.flushes == 1);
}

TEST_CASE("Active-cell submission leaves other executables and modified sites alone", "[active-cell]") {
    using namespace activecell;
    auto bytes = submitSequence;
    REQUIRE(SupportsSubmission(1, 6, 1170, 0, bytes));
    CHECK_FALSE(SupportsSubmission(1, 6, 1130, 0, bytes));
    CHECK_FALSE(SupportsSubmission(1, 6, 1179, 0, bytes));
    CHECK_FALSE(SupportsSubmission(1, 5, 97, 0, bytes));
    CHECK_FALSE(SupportsSubmission(1, 6, 1170, 1, bytes));
    for (auto& byte : bytes) {
        byte ^= 1;
        CHECK_FALSE(SupportsSubmission(1, 6, 1170, 0, bytes));
        byte ^= 1;
    }
}

TEST_CASE("Near index streaming keeps native draws until complete and bounds upload work", "[active-cell]") {
    using namespace activecell;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                       D3D11_SDK_VERSION, &dev, nullptr, &ctx)));
    auto make = [&](const void* data, unsigned size, unsigned bind) {
        D3D11_SUBRESOURCE_DATA init{data, 0, 0};
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = size;
        d.BindFlags = bind;
        d.Usage = D3D11_USAGE_IMMUTABLE;
        ComPtr<ID3D11Buffer> result;
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&d, &init, &result)));
        return result;
    };
    const float vertices[]{-1, 5, 0, 1, 1, 5, 0, 1, 0, 5, 1, 1};
    const std::uint16_t indices[]{0, 1, 2};
    auto vb = make(vertices, sizeof(vertices), D3D11_BIND_VERTEX_BUFFER);
    auto ib = make(indices, sizeof(indices), D3D11_BIND_INDEX_BUFFER);
    const Geometry g{vb.Get(), ib.Get(), 3, 1, 16};
    auto view = snan::active::Project({1, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 0}, {}, 128, 128, .1f);
    REQUIRE(view);
    IndexCache::Limits limits;
    // Returning from a Catch SECTION before discovering its siblings can
    // silently omit tests. Any early exit stays inside these helpers.
    enum class Sharing { Reuse, Overflow, MeshLimit, Whole, Large };
    auto placements = [&](Sharing mode) {
        // Opposite winding separates the triangles into two fine clusters.
        const float pair[]{-1, 5, 0, 1, 1, 5, 0, 1, 0, 5, 1, 1,
                           99, 5, 0, 1, 101, 5, 0, 1, 100, 5, 1, 1};
        const std::uint16_t faces[]{0, 1, 2, 3, 5, 4};
        auto v = make(pair, sizeof(pair), D3D11_BIND_VERTEX_BUFFER);
        auto i = make(faces, sizeof(faces), D3D11_BIND_INDEX_BUFFER);
        const Geometry shared{v.Get(), i.Get(), 6, 2, 16, 0, 0, false, true};
        auto right = snan::active::Project({1, 0, 0, -100}, {0, 0, 1, 0}, {0, 1, 0, 0},
                                            {100, 0, 0}, 128, 128, .1f);
        REQUIRE(right);
        if (mode == Sharing::Whole || mode == Sharing::Large) {
            limits.indexBytes = limits.perFrame = 0;
            const auto policy = mode == Sharing::Whole ? IndexCache::Mode::WholeDraws : IndexCache::Mode::LargeCuts;
            IndexCache whole(limits, policy);
            for (unsigned tick = 0; tick < 400 && !whole.Resident(shared); ++tick) {
                whole.Begin(*ctx.Get(), tick);
                const auto native = whole.Prepare(shared, *view, {true}, false);
                CHECK_FALSE(native);
                CHECK_FALSE(native.empty);
                ctx->Flush();
                Sleep(1);
            }
            REQUIRE(whole.Resident(shared));
            using Forecast = IndexCache::Forecast;
            CHECK(whole.Predict(v.Get(), i.Get(), true, &*right, false) == Forecast::Full);
            CHECK(whole.Prepare(shared, *right, {true}, false).full);
            CHECK(whole.Prepare(shared, *view, {true}, false).full);
            const auto away = snan::active::Project({1, 0, 0, -500}, {0, 0, 1, 0}, {0, 1, 0, 0},
                                                      {500, 0, 0}, 128, 128, .1f);
            REQUIRE(away);
            CHECK(whole.Predict(v.Get(), i.Get(), true, &*away, false) == Forecast::Inspect);
            // A forecast with an obsolete pose never authorizes an omission.
            CHECK(whole.Prepare(shared, *view, {true}, false).full);
            const auto emptyCut = whole.Prepare(shared, *away, {true}, false);
            REQUIRE(emptyCut.empty);
            CHECK_FALSE(emptyCut.full);
            CHECK_FALSE(emptyCut);
            CHECK(std::ranges::equal(whole.Omitted(shared, emptyCut), faces));
            CHECK_FALSE(whole.Prepare(shared, *away, {true}, true).empty);
            CHECK_FALSE(whole.Prepare(shared, *away, {}, false).empty);
            CHECK_FALSE(whole.Prepare(shared, *away, {true, true, 1.f}, false).empty);
            auto invalid = *away;
            invalid.pad = 0;
            CHECK_FALSE(whole.Prepare(shared, invalid, {true}, false).empty);
            CHECK(whole.Counters().indexBytes == 0);
            CHECK(whole.Counters().uploaded == 0);
            CHECK(whole.Counters().uploads == 0);
            CHECK(whole.Counters().overflow == 0);
            whole.Reset();
            CHECK_FALSE(whole.Resident(shared));
            CHECK_FALSE(whole.Prepare(shared, *away, {true}, false).empty);
            return;
        }
        const bool capped = mode == Sharing::Overflow || mode == Sharing::MeshLimit;
        if (mode == Sharing::Overflow) limits.indexBytes = sizeof(faces);
        if (mode == Sharing::MeshLimit) {
            // Measure the exact charge for this build and a single page.
            IndexCache sample;
            for (unsigned frame = 0; frame < 400 && !sample.Resident(shared); ++frame) {
                sample.Begin(*ctx.Get(), frame);
                sample.Prepare(shared, *view, {true}, false);
                ctx->Flush();
                Sleep(1);
            }
            REQUIRE(sample.Resident(shared));
            limits.meshBytes = sample.Counters().meshBytes;
        }
        IndexCache sharedCache(limits);
        Ready left;
        unsigned tick = 0;
        for (; tick < 400 && !left; ++tick) {
            sharedCache.Begin(*ctx.Get(), tick);
            left = sharedCache.Prepare(shared, *view, {true}, false);
            ctx->Flush();
            Sleep(1);
        }
        REQUIRE(left);
        CHECK(left.count == 3);
        CHECK(std::ranges::equal(sharedCache.Omitted(shared, left), std::span(faces).subspan(3)));
        auto second = sharedCache.Prepare(shared, *right, {true}, false);
        CHECK(sharedCache.Omitted(shared, left).empty());
        if (!capped) CHECK(std::ranges::equal(sharedCache.Omitted(shared, second), std::span(faces).first(3)));
        CHECK(sharedCache.Prepare(shared, *view, {true}, false).index == left.index);
        if (capped) {
            CHECK_FALSE(second);
            CHECK_FALSE(second.empty);
            CHECK(sharedCache.Counters().overflow == 1);
            CHECK(sharedCache.Counters().indexBytes == sizeof(faces));
        } else {
            REQUIRE(second);
            CHECK(second.index != left.index);
            CHECK(second.count == 3);
            CHECK(sharedCache.Counters().indexBytes == 2 * sizeof(faces));
            sharedCache.Begin(*ctx.Get(), tick);
            CHECK(sharedCache.Prepare(shared, *right, {true}, false).index == second.index);
            CHECK(sharedCache.Prepare(shared, *view, {true}, false).index == left.index);
            CHECK(sharedCache.Counters().uploaded == 0);
            CHECK(sharedCache.Counters().uploads == 2);
            CHECK(sharedCache.Counters().identical == 3);
            CHECK(sharedCache.Counters().rechecked == 0);
            auto jitter = *view;
            jitter.sides[0][3] += .0001f;
            CHECK(sharedCache.Prepare(shared, jitter, {true}, false).index == left.index);
            CHECK(sharedCache.Counters().rechecked == 1);
            // Keep the same eye and W but widen X until the omitted face
            // is in view. Reusing either old page here would make a hole.
            const auto wide = snan::active::Project({.025f, 0, 0, 0}, {0, 0, 1, 0},
                                                     {0, 1, 0, 0}, {}, 128, 128, .1f);
            REQUIRE(wide);
            CHECK(sharedCache.Prepare(shared, *wide, {true}, false).full);
            CHECK(sharedCache.Counters().rechecked == 1);
            CHECK(sharedCache.Omitted(shared, left).empty());
            CHECK(sharedCache.Prepare(shared, jitter, {true}, false).index == left.index);
            CHECK(sharedCache.Counters().identical == 4);
            CHECK(sharedCache.Counters().uploads == 2);
            CHECK(std::ranges::equal(sharedCache.Omitted(shared, left), std::span(faces).subspan(3)));
        }
    };
    SECTION("two placements reuse independent pages of the same mesh") { placements(Sharing::Reuse); }
    SECTION("overflow retains the first page and keeps the second draw native") { placements(Sharing::Overflow); }
    SECTION("the mesh budget can deny a second page without affecting the first") { placements(Sharing::MeshLimit); }
    SECTION("whole draw filter has no result buffer even for partial geometry") { placements(Sharing::Whole); }
    SECTION("small filtered placements do not allocate result pages") { placements(Sharing::Large); }

    SECTION("a full page set keeps every earlier placement intact until the next frame") {
        // One fine leaf at each placement. Sharing 32 copies of a
        // triangle fills one leaf without relying on spatial grouping.
        constexpr unsigned placementsCount = 17;
        std::vector<float> points;
        std::vector<std::uint16_t> faces;
        std::array<snan::active::View, placementsCount> cameras{};
        for (unsigned j = 0; j < placementsCount; ++j) {
            const float x = 100.f * j;
            points.insert(points.end(), {x - 1, 5, 0, 1, x + 1, 5, 0, 1, x, 5, 1, 1});
            for (unsigned k = 0; k < 32 * 3; ++k) faces.push_back(std::uint16_t(3 * j + k % 3));
            const auto camera = snan::active::Project({1, 0, 0, -x}, view->y, view->forward,
                                                       {x, 0, 0}, 128, 128, .1f);
            REQUIRE(camera);
            cameras[j] = *camera;
        }
        const auto bytes = unsigned(faces.size() * sizeof(std::uint16_t));
        auto v = make(points.data(), unsigned(points.size() * sizeof(float)), D3D11_BIND_VERTEX_BUFFER);
        auto i = make(faces.data(), bytes, D3D11_BIND_INDEX_BUFFER);
        const Geometry model{v.Get(), i.Get(), 3 * placementsCount, 32 * placementsCount, 16, 0, 0, false, true};
        IndexCache cache;
        unsigned tick = 0;
        while (!cache.Resident(model) && tick < 1000) {
            cache.Begin(*ctx.Get(), ++tick);
            if (!cache.Resident(model)) {
                CHECK_FALSE(cache.Prepare(model, cameras.front(), {true}, false));
                ctx->Flush();
                Sleep(1);
            }
        }
        REQUIRE(cache.Resident(model));
        std::array<ID3D11Buffer*, 16> pages{};
        for (unsigned j = 0; j < pages.size(); ++j) {
            const auto cut = cache.Prepare(model, cameras[j], {true}, false);
            REQUIRE(cut);
            REQUIRE(cut.count == 32 * 3);
            CHECK(std::ranges::find(pages, cut.index) == pages.end());
            pages[j] = cut.index;
        }
        const auto& stats = cache.Counters();
        const auto meshBytes = stats.meshBytes;
        const auto rejected = cache.Prepare(model, cameras.back(), {true}, false);
        CHECK_FALSE(rejected);
        CHECK_FALSE(rejected.empty);
        CHECK_FALSE(rejected.full);
        CHECK(stats.overflow == 1);
        CHECK(stats.pageLimit == 1);
        for (unsigned j = 0; j < pages.size(); ++j)
            CHECK(cache.Prepare(model, cameras[j], {true}, false).index == pages[j]);
        CHECK(stats.uploads == 16);
        CHECK(stats.uploaded == 16 * 32 * 6);
        CHECK(stats.indexBytes == 16 * bytes);
        CHECK(stats.meshBytes == meshBytes);
        cache.Begin(*ctx.Get(), ++tick);
        const auto next = cache.Prepare(model, cameras.back(), {true}, false);
        REQUIRE(next);
        CHECK(std::ranges::find(pages, next.index) != pages.end());
        CHECK(stats.uploads == 17);
        CHECK(stats.uploaded == 32 * 6);
        CHECK(stats.indexBytes == 16 * bytes);
        CHECK(stats.meshBytes == meshBytes);
    }

    SECTION("a larger page lasts only while the new view advances and covers the current cut") {
        // The three normals occupy different fine-cluster bins. A lateral
        // step hides the one edge triangle, then a reverse step reveals it.
        const float positions[]{-1, 5, 0, 1, 1, 5, 0, 1, 0, 5, 1, 1,
                                6.f, 5, 0, 1, 6.f, 5.1f, 0, 1, 6.f, 5, 1, 1,
                                99, 5, 0, 1, 101, 5, 0, 1, 100, 5, 1, 1};
        std::vector<std::uint16_t> faces{3, 4, 5};
        for (unsigned j = 0; j < 60; ++j) faces.insert(faces.end(), {0, 1, 2});
        for (unsigned j = 0; j < 59; ++j) faces.insert(faces.end(), {6, 8, 7});
        auto v = make(positions, sizeof(positions), D3D11_BIND_VERTEX_BUFFER);
        auto i = make(faces.data(), unsigned(faces.size() * sizeof(std::uint16_t)), D3D11_BIND_INDEX_BUFFER);
        const Geometry model{v.Get(), i.Get(), 9, 120, 16, 0, 0, false, true};
        const auto camera = [](float x) {
            return snan::active::Project({1, 0, 0, -x}, {0, 0, 1, 0}, {0, 1, 0, 0},
                                         {x, 0, 0}, 128, 128, .1f, {0, 0, 0, 1});
        };
        const auto edge = camera(1.5f);
        const auto center = camera(0.f);
        REQUIRE(edge);
        REQUIRE(center);
        // Verify the boundary independently of page reuse. The guard for
        // jitter plus the world-space padding still admits x = 5.5 here.
        const auto mesh = snan::active::Build({std::as_bytes(std::span(positions)), std::as_bytes(std::span(faces)),
                                                16, 0, 0, true}, false);
        REQUIRE(mesh);
        snan::active::Cut fresh;
        REQUIRE(snan::active::Select(*mesh, *edge, {true}, fresh));
        REQUIRE(fresh.count == 61 * 3);
        REQUIRE(snan::active::Select(*mesh, *center, {true}, fresh));
        REQUIRE(fresh.count == 60 * 3);
        IndexCache cache(limits);
        Ready first;
        unsigned tick = 0;
        for (; tick < 400 && !first; ++tick) {
            cache.Begin(*ctx.Get(), tick);
            first = cache.Prepare(model, *edge, {true}, false);
            ctx->Flush();
            Sleep(1);
        }
        REQUIRE(first);
        REQUIRE(first.count == 61 * 3);
        const auto hidden = std::span(faces).subspan(first.count);
        REQUIRE(std::ranges::equal(cache.Omitted(model, first), hidden));

        cache.Begin(*ctx.Get(), tick++);
        for (unsigned placement = 0; placement < 2; ++placement) {
            const auto moved = cache.Prepare(model, *center, {true}, false);
            REQUIRE(moved.index == first.index);
            REQUIRE(moved.count == first.count);
            CHECK(std::ranges::equal(cache.Omitted(model, moved), hidden));
            CHECK(cache.Counters().uploads == 1);
            CHECK(cache.Counters().uploaded == 0);
        }

        cache.Begin(*ctx.Get(), tick++);
        const auto still = cache.Prepare(model, *center, {true}, false);
        REQUIRE(still);
        CHECK(still.count == 60 * 3);
        const auto omitted = cache.Omitted(model, still);
        REQUIRE(omitted.size() == hidden.size() + 3);
        CHECK(std::ranges::equal(omitted.first(3), std::span(faces).first(3)));
        CHECK(std::ranges::equal(omitted.subspan(3), hidden));
        CHECK(cache.Counters().uploads == 2);

        cache.Begin(*ctx.Get(), tick++);
        const auto revealed = cache.Prepare(model, *edge, {true}, false);
        REQUIRE(revealed);
        CHECK(revealed.count == first.count);
        CHECK(cache.Counters().uploads == 3);
        cache.Begin(*ctx.Get(), tick + 1);
        CHECK(cache.Prepare(model, *center, {true}, false).count == still.count);
        CHECK(cache.Counters().uploads == 4);
    }

    SECTION("an exhausted upload budget keeps the previous multi-block index page intact") {
        const float pair[]{3, 5, 0, 1, 5, 5, 0, 1, 4, 5, 1, 1,
                           99, 5, 0, 1, 101, 5, 0, 1, 100, 5, 1, 1};
        const std::uint16_t a[]{0, 1, 2}, b[]{3, 5, 4};
        std::vector<std::uint16_t> faces, left, right;
        for (unsigned i = 0; i < 97; ++i) {
            const bool other = i < 32 ? i % 4 == 3 : i < 64 || i == 96;
            for (unsigned j = 0; j < 3; ++j) {
                const auto ix = (other ? b : a)[(i + j) % 3];
                faces.push_back(ix);
                (other ? right : left).push_back(ix);
            }
        }
        const auto bytes = unsigned(faces.size() * sizeof(std::uint16_t));
        auto v = make(pair, sizeof(pair), D3D11_BIND_VERTEX_BUFFER);
        auto i = make(faces.data(), bytes, D3D11_BIND_INDEX_BUFFER);
        const Geometry model{v.Get(), i.Get(), 6, 97, 16, 0, 0, false, true};
        const auto second = snan::active::Project({1, 0, 0, -100}, {0, 0, 1, 0}, {0, 1, 0, 0},
                                                   {100, 0, 0}, 128, 128, .1f);
        REQUIRE(second);
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = bytes;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Buffer> copy;
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&desc, nullptr, &copy)));
        auto verify = [&](const Ready& result, const auto& expected) {
            REQUIRE(result);
            REQUIRE(result.count == expected.size());
            ctx->CopyResource(copy.Get(), result.index);
            D3D11_MAPPED_SUBRESOURCE mapped{};
            REQUIRE(SUCCEEDED(ctx->Map(copy.Get(), 0, D3D11_MAP_READ, 0, &mapped)));
            const auto* data = static_cast<const std::uint16_t*>(mapped.pData);
            const bool same = std::ranges::equal(std::span(data, result.count), expected);
            ctx->Unmap(copy.Get(), 0);
            CHECK(same);
        };
        limits.perFrame = bytes - 2;
        IndexCache cache(limits);
        Ready first;
        unsigned tick = 0;
        for (; tick < 400 && !first; ++tick) {
            cache.Begin(*ctx.Get(), tick);
            first = cache.Prepare(model, *view, {true}, false);
            ctx->Flush();
            Sleep(1);
        }
        verify(first, left);
        CHECK(std::ranges::equal(cache.Omitted(model, first), right));
        // A narrower view would reject even the retained side. A reused
        // page may keep extra triangles after rechecking every omission.
        const auto narrow = snan::active::Project({2, 0, 0, 0}, view->y, view->forward, {}, 128, 128, .1f);
        REQUIRE(narrow);
        const auto fresh = snan::active::Build({std::as_bytes(std::span(pair)), std::as_bytes(std::span(faces)),
                                                 16, 0, 0, true}, false);
        REQUIRE(fresh);
        CHECK_FALSE(snan::active::AnyLeafVisible(*fresh, *narrow, false));
        const auto reused = cache.Prepare(model, *narrow, {true}, false);
        REQUIRE(reused.index == first.index);
        verify(reused, left);
        CHECK(std::ranges::equal(cache.Omitted(model, reused), right));
        CHECK(cache.Counters().uploads == 1);
        CHECK(cache.Counters().rechecked == 1);
        const auto fallback = cache.Prepare(model, *second, {true}, false);
        CHECK_FALSE(fallback);
        CHECK_FALSE(fallback.empty);
        CHECK(cache.Counters().overflow == 1);
        CHECK(cache.Counters().indexBytes == bytes);
        CHECK(cache.Counters().uploaded == 2 * left.size());
        verify(first, left);
        cache.Begin(*ctx.Get(), tick);
        const auto next = cache.Prepare(model, *second, {true}, false);
        REQUIRE(next.index == first.index);
        verify(next, right);
        CHECK(cache.Omitted(model, first).empty());
        CHECK(std::ranges::equal(cache.Omitted(model, next), left));
        CHECK(cache.Counters().indexBytes == bytes);
        CHECK(cache.Counters().uploaded == 2 * right.size());
        CHECK(cache.Counters().uploads == 2);
    }

    SECTION("a changed depth row invalidates a previously hidden cone") {
        const std::uint16_t both[]{0, 1, 2, 0, 2, 1};
        auto buffer = make(both, sizeof(both), D3D11_BIND_INDEX_BUFFER);
        const Geometry shared{vb.Get(), buffer.Get(), 3, 2, 16, 0, 0, false, true};
        const auto camera = [&](float z) {
            return snan::active::Project(view->x, view->y, view->forward, {}, 128, 128, .1f, {0, 0, 0, z});
        };
        const auto clear = camera(1);
        const auto clipped = camera(4.9f);
        REQUIRE(clear);
        REQUIRE(clipped);
        REQUIRE(clear->sides == clipped->sides);
        REQUIRE(clear->altitudeScale == clipped->altitudeScale);
        IndexCache cache(limits);
        Ready cut;
        unsigned tick{};
        for (; tick < 400 && !cut; ++tick) {
            cache.Begin(*ctx.Get(), tick);
            cut = cache.Prepare(shared, *clear, {true, true}, false);
            ctx->Flush();
            Sleep(1);
        }
        REQUIRE(cut);
        REQUIRE(cut.count == 3);
        REQUIRE(cut.backface == 1);
        cache.Begin(*ctx.Get(), tick);
        const auto changed = cache.Prepare(shared, *clipped, {true, true}, false);
        CHECK(changed.full);
        CHECK_FALSE(changed.empty);
        CHECK_FALSE(changed.index);
        CHECK(cache.Counters().identical == 0);
        CHECK(cache.Counters().uploads == 1);
        CHECK(cache.Prepare(shared, *clear, {true, true}, false).index == cut.index);
        CHECK(cache.Counters().identical == 1);
    }

    SECTION("large partial filter tests the number saved and retains whole culling") {
        // The opposing windings keep the two placements in separate
        // fine clusters even if meshoptimizer combines two short runs.
        const float data[]{-1, 5, 0, 1, 1, 5, 0, 1, 0, 5, 1, 1,
                           99, 5, 0, 1, 101, 5, 0, 1, 100, 5, 1, 1};
        auto v = make(data, sizeof(data), D3D11_BIND_VERTEX_BUFFER);
        const auto right = snan::active::Project({1, 0, 0, -100}, {0, 0, 1, 0}, {0, 1, 0, 0},
                                                  {100, 0, 0}, 128, 128, .1f);
        const auto away = snan::active::Project({1, 0, 0, -500}, {0, 0, 1, 0}, {0, 1, 0, 0},
                                                 {500, 0, 0}, 128, 128, .1f);
        REQUIRE(right);
        REQUIRE(away);
        constexpr auto threshold = IndexCache::minTrianglesSaved;
        for (auto hidden : {threshold - 2, threshold - 1, threshold, threshold + 1,
                            4 * threshold - 2, 4 * threshold - 1}) {
            CAPTURE(hidden);
            std::vector<std::uint16_t> faces{0, 1, 2, 0, 1, 2};
            for (unsigned n = 0; n < hidden; ++n) faces.insert(faces.end(), {3, 5, 4});
            auto i = make(faces.data(), unsigned(faces.size() * 2), D3D11_BIND_INDEX_BUFFER);
            const Geometry shared{v.Get(), i.Get(), 6, hidden + 2, 16, 0, 0, false, true};
            IndexCache cache(limits, IndexCache::Mode::LargeCuts);
            unsigned tick{};
            // In the reverse view only two triangles would be removed.
            for (; tick < 400 && !cache.Resident(shared); ++tick) {
                cache.Begin(*ctx.Get(), tick);
                const auto native = cache.Prepare(shared, *right, {true}, false);
                CHECK_FALSE(native);
                CHECK_FALSE(native.empty);
                ctx->Flush();
                Sleep(1);
            }
            REQUIRE(cache.Resident(shared));
            using Forecast = IndexCache::Forecast;
            const auto predict = [&](const snan::active::View* estimate) {
                return cache.Predict(v.Get(), i.Get(), shared.fine, estimate, false);
            };
            CHECK(predict(nullptr) == Forecast::Inspect);
            CHECK(predict(&*away) == Forecast::Inspect);
            CHECK(predict(&*view) == (hidden < threshold ? Forecast::Full : Forecast::Inspect));
            CHECK(predict(&*right) == (shared.triangles <= 4 * threshold ? Forecast::Full : Forecast::Inspect));
            CHECK(cache.Prepare(shared, *right, {true}, false).full);
            CHECK(cache.Counters().uploads == 0);
            cache.Begin(*ctx.Get(), ++tick);
            const auto left = cache.Prepare(shared, *view, {true}, false);
            if (hidden < threshold) {
                CHECK(left.full);
                CHECK_FALSE(left);
                CHECK_FALSE(left.empty);
                CHECK(cache.Counters().uploads == 0);
            } else {
                REQUIRE(left);
                CHECK(left.count == 6);
                CHECK(std::ranges::equal(cache.Omitted(shared, left), std::span(faces).subspan(6)));
                CHECK(cache.Counters().uploaded == 12);
                CHECK(cache.Prepare(shared, *view, {true}, false).index == left.index);
                CHECK(cache.Counters().uploads == 1);
            }
            CHECK(cache.Prepare(shared, *right, {true}, false).full);
            CHECK(cache.Prepare(shared, *away, {true}, false).empty);
            CHECK(cache.Counters().overflow == 0);
        }
    }

    SECTION("native fallbacks cannot keep a failed cache entry alive") {
        enum class Failure { Rejected, Exception, MemoryLimit, Timeout };
        for (auto reason : {Failure::Rejected, Failure::Exception, Failure::MemoryLimit, Failure::Timeout}) {
            CAPTURE(static_cast<unsigned>(reason));
            auto budget = limits;
            budget.entries = 1;
            if (reason == Failure::MemoryLimit) budget.meshBytes = 0;
            IndexCache::Builder build = snan::active::Build;
            if (reason == Failure::Rejected)
                build = +[](const snan::active::Source&, bool) -> std::optional<snan::active::Mesh> { return {}; };
            if (reason == Failure::Exception)
                build = +[](const snan::active::Source&, bool) -> std::optional<snan::active::Mesh> {
                    throw std::runtime_error("test builder");
                };
            IndexCache cache(budget, IndexCache::Mode::Cuts, build);
            auto fallback = [&] {
                const auto result = cache.Prepare(g, *view, {}, true);
                CHECK_FALSE(result);
                CHECK_FALSE(result.full);
                CHECK_FALSE(result.empty);
            };
            cache.Begin(*ctx.Get(), 1);
            fallback();
            ctx->Flush();
            const unsigned tick = reason == Failure::Timeout ? 182 : 2;
            const auto& stats = cache.Counters();
            for (unsigned i = 0; i < 1000 && !stats.failed && !stats.overflow; ++i) {
                Sleep(1);
                cache.Begin(*ctx.Get(), tick);
            }
            REQUIRE(stats.failed + stats.overflow == 1);
            CHECK(stats.completed == 0);
            CHECK(stats.overflow == unsigned(reason == Failure::MemoryLimit));
            REQUIRE_FALSE(cache.Resident(g));
            // Keep the negative result until expiry, even under direct
            // requests that bypass Predict. Never retry it every frame.
            for (auto now : {tick, budget.keepFrames, budget.keepFrames + 1}) {
                cache.Begin(*ctx.Get(), now);
                fallback();
                CHECK(stats.entries == 1);
                CHECK(stats.nativeBytes == sizeof(vertices) + sizeof(indices));
                CHECK(stats.indexBytes == 0);
                CHECK(stats.meshBytes == 0);
                CHECK(stats.uploads == 0);
            }
            cache.Begin(*ctx.Get(), budget.keepFrames + 2);
            CHECK(stats.submitted == 1);
            CHECK(stats.entries == 0);
            CHECK(stats.evicted == 1);
            CHECK(stats.nativeBytes == 0);
            CHECK(cache.Predict(g.vertex, g.index, false, nullptr, false) == IndexCache::Forecast::Inspect);
        }
    }

    SECTION("zero idle retention still allows the newly published page in its first frame") {
        limits.keepFrames = 0;
        IndexCache cache(limits);
        cache.Begin(*ctx.Get(), 1);
        CHECK_FALSE(cache.Prepare(g, *view, {}, true));
        ctx->Flush();
        const auto& stats = cache.Counters();
        for (unsigned i = 0; i < 1000 && !stats.completed; ++i) {
            Sleep(1);
            cache.Begin(*ctx.Get(), 2);
        }
        REQUIRE(stats.completed == 1);
        REQUIRE(cache.Resident(g));
        const auto first = cache.Prepare(g, *view, {}, true);
        REQUIRE(first);
        CHECK(first.count == 3);
        CHECK(stats.uploads == 1);
        cache.Begin(*ctx.Get(), 3);
        CHECK(stats.evicted == 1);
        CHECK(stats.nativeBytes == 0);
        CHECK(stats.indexBytes == 0);
        CHECK(stats.meshBytes == 0);
    }

    SECTION("Cold restart leaves an unfinished build on its worker and drops all prior bindings") {
        using namespace std::chrono_literals;
        static std::binary_semaphore entered(0), resume(0);
        static std::atomic<bool> hold, timedOut;
        hold = true;
        timedOut = false;
        // No input except the private copied bytes crosses to the worker.
        // A bounded escape keeps a blocking regression from hanging the suite.
        const auto build = +[](const snan::active::Source& source, bool hierarchy) {
            if (hold.exchange(false)) {
                entered.release();
                if (!resume.try_acquire_for(5s)) timedOut = true;
            }
            return snan::active::Build(source, hierarchy);
        };
        IndexCache cache(limits, IndexCache::Mode::Cuts, build);
        unsigned tick = 1;
        cache.Begin(*ctx.Get(), tick);
        CHECK_FALSE(cache.Prepare(g, *view, {}, true));
        ctx->Flush();
        while (tick < 1000 && hold) {
            Sleep(1);
            cache.Begin(*ctx.Get(), ++tick);
        }
        REQUIRE(entered.try_acquire_for(1s));
        cache.Reset();
        CHECK_FALSE(cache.Released());
        CHECK_FALSE(cache.Resident(g));
        CHECK(cache.Counters().entries == 0);
        CHECK(cache.Counters().nativeBytes == 0);
        CHECK(cache.Counters().stagingBytes == 0);
        CHECK(cache.Counters().indexBytes == 0);
        cache.Restart(IndexCache::Mode::WholeDraws);
        cache.Begin(*ctx.Get(), ++tick);
        CHECK(cache.Predict(g.vertex, g.index, false, &*view, false) == IndexCache::Forecast::Busy);
        CHECK_FALSE(cache.Prepare(g, *view, {true}, false));
        CHECK(cache.Counters().submitted == 0);
        cache.Reset();
        CHECK_FALSE(cache.Released());
        CHECK_FALSE(timedOut.load());
        resume.release();
        for (unsigned retry = 0; retry < 1000 && !cache.Released(); ++retry) Sleep(1);
        REQUIRE(cache.Released());
        CHECK_FALSE(timedOut.load());
        CHECK(cache.Counters().completed == 0);
        CHECK_FALSE(cache.Resident(g));
        cache.Restart(IndexCache::Mode::WholeDraws);
        for (unsigned retry = 0; retry < 1000 && !cache.Resident(g); ++retry) {
            cache.Begin(*ctx.Get(), ++tick);
            const auto cut = cache.Prepare(g, *view, {true}, false);
            CHECK_FALSE(cut);
            CHECK_FALSE(cut.empty);
            ctx->Flush();
            Sleep(1);
        }
        REQUIRE(cache.Resident(g));
        CHECK(cache.Counters().completed == 1);
        CHECK(cache.Counters().submitted == 1);
        CHECK(cache.Counters().indexBytes == 0);
        CHECK(cache.Counters().uploaded == 0);
        CHECK(cache.Prepare(g, *view, {true}, false).full);
        cache.Reset();
        CHECK(cache.Released());
    }

    SECTION("Facing leaves require private paired selection and do not reuse stale omissions") {
        const std::uint16_t both[]{0, 1, 2, 0, 2, 1};
        auto bothIB = make(both, sizeof(both), D3D11_BIND_INDEX_BUFFER);
        Geometry model{vb.Get(), bothIB.Get(), 3, 2, 16};
        const snan::active::Policy policy{true, true};
        auto camera = *view;
        camera.z[3] = 1.5f;
        IndexCache cache(limits, IndexCache::Mode::Facing);
        unsigned tick = 1;
        cache.Begin(*ctx.Get(), tick);
        CHECK_FALSE(cache.Prepare(model, *view, policy, true));
        CHECK_FALSE(cache.Prepare(model, camera, policy, false));
        CHECK_FALSE(cache.Prepare(model, camera, {true, true, 1}, true));
        CHECK_FALSE(cache.Prepare(model, camera, {true}, true));
        auto invalid = model;
        invalid.hierarchy = true;
        CHECK_FALSE(cache.Prepare(invalid, camera, policy, true));
        CHECK(cache.Counters().submitted == 0);
        CHECK_FALSE(cache.Prepare(model, camera, policy, true));
        ctx->Flush();
        while (!cache.Resident(model) && tick < 1000) {
            Sleep(1);
            cache.Begin(*ctx.Get(), ++tick);
        }
        REQUIRE(cache.Resident(model));
        const auto initial = cache.Prepare(model, camera, policy, true);
        REQUIRE(initial);
        CHECK(initial.count == 3);
        CHECK(initial.backface == 1);
        CHECK(initial.simplified == 0);
        CHECK(cache.Counters().uploads == 1);
        CHECK_FALSE(cache.Prepare(model, camera, policy, false));
        CHECK(cache.Omitted(model, initial).empty());
        CHECK(cache.Predict(model.vertex, model.index, false, &camera, true) == IndexCache::Forecast::Busy);
        auto reverse = snan::active::Project({-1, 0, 0, 0}, camera.y, {0, -1, 0, 10},
                                              {0, 10, 0}, 128, 128, .1f, camera.z);
        REQUIRE(reverse);
        const auto other = cache.Prepare(model, *reverse, policy, true);
        REQUIRE(other);
        CHECK(other.count == 6);
        CHECK(other.index != initial.index);
        CHECK(cache.Prepare(model, camera, policy, true).index == initial.index);
        CHECK(cache.Counters().uploads == 2);
        cache.Restart(IndexCache::Mode::Cuts);
        CHECK_FALSE(cache.Resident(model));
        CHECK(cache.Counters().entries == 0);
        CHECK(cache.Counters().indexBytes == 0);
    }

    SECTION("Contour submissions are private to one model-space eye and restart cold") {
        struct Vertex { float x, y, z, w; std::uint32_t uv{}, normal{0xff800080u}; };
        const Vertex tri[]{{-1, 5, 0, 1}, {1, 5, 0, 1}, {0, 5, 1, 1}};
        auto meshVB = make(tri, sizeof(tri), D3D11_BIND_VERTEX_BUFFER);
        Geometry model{meshVB.Get(), ib.Get(), 3, 1, sizeof(Vertex), 16, 20, true};
        const snan::active::Policy policy{false, false, 1};
        IndexCache cache(limits, IndexCache::Mode::Contour);
        unsigned tick = 1;
        cache.Begin(*ctx.Get(), tick);
        CHECK_FALSE(cache.Prepare(g, *view, policy, true));
        CHECK_FALSE(cache.Prepare(model, *view, policy, false));
        CHECK_FALSE(cache.Prepare(model, *view, {}, true));
        CHECK(cache.Counters().submitted == 0);
        CHECK_FALSE(cache.Prepare(model, *view, policy, true));
        ctx->Flush();
        while (!cache.Resident(model) && tick < 1000) {
            Sleep(1);
            cache.Begin(*ctx.Get(), ++tick);
        }
        REQUIRE(cache.Resident(model));
        const auto first = cache.Prepare(model, *view, policy, true);
        REQUIRE(first);
        CHECK(first.lockedVertices == 3);
        auto other = *view;
        other.eye[0] += 1;
        CHECK_FALSE(cache.Prepare(model, other, policy, true));
        cache.Restart(IndexCache::Mode::Cuts);
        CHECK_FALSE(cache.Resident(model));
        CHECK(cache.Counters().entries == 0);
        CHECK(cache.Counters().indexBytes == 0);
    }

    enum class Single { Reuse, Reset, Deny };
    auto checkSingle = [&](Single mode) {
        limits.entries = 1;
        limits.keepFrames = 16;
        const bool reset = mode == Single::Reset;
        IndexCache cache(limits);
        CHECK_FALSE(cache.Prepare(g, *view, {}, true));
        cache.Begin(*ctx.Get(), 1);
        using Forecast = IndexCache::Forecast;
        CHECK(cache.Predict(g.vertex, g.index, false, &*view, false) == Forecast::Inspect);
        CHECK_FALSE(cache.Prepare(g, *view, {}, true));
        if (cache.Counters().submitted) {
            CHECK(cache.Predict(g.vertex, g.index, false, &*view, false) == Forecast::Busy);
            CHECK(cache.Predict(g.vertex, g.index, true, &*view, true) == Forecast::Busy);
        }
        if (reset) {
            cache.Reset();
            CHECK(cache.Counters().nativeBytes == 0);
            CHECK(cache.Counters().stagingBytes == 0);
            CHECK_FALSE(cache.Prepare(g, *view, {}, true));
        }
        Ready ready;
        unsigned frame = 2;
        for (; frame < 1000 && !ready && !cache.Counters().overflow; ++frame) {
            ctx->Flush(); // Test device has no Present.
            Sleep(1);
            cache.Begin(*ctx.Get(), frame);
            ready = cache.Prepare(g, *view, {}, true);
        }
        CHECK(cache.Counters().failed == 0);
        if (mode == Single::Deny) {
            CHECK_FALSE(ready);
            CHECK(cache.Counters().overflow > 0);
            CHECK(cache.Counters().uploads == 0);
            return;
        }
        REQUIRE(ready);
        CHECK(cache.Predict(g.vertex, g.index, false, nullptr, false) == Forecast::Inspect);
        CHECK(cache.Predict(g.vertex, g.index, false, &*view, false) == Forecast::Full);
        CHECK(cache.Resident(g));
        CHECK(ready.index != g.index);
        D3D11_BUFFER_DESC page{};
        ready.index->GetDesc(&page);
        CHECK(page.ByteWidth == sizeof(indices));
        CHECK(page.Usage == D3D11_USAGE_DEFAULT);
        CHECK(page.BindFlags == D3D11_BIND_INDEX_BUFFER);
        CHECK(page.CPUAccessFlags == 0);
        CHECK(cache.Counters().stagingBytes == std::bit_ceil(sizeof(vertices)) + std::bit_ceil(sizeof(indices)));
        CHECK(ready.count == 3);
        CHECK(cache.Counters().indexBytes == sizeof(indices));
        CHECK(cache.Counters().nativeBytes == sizeof(vertices) + sizeof(indices));
        CHECK(cache.Counters().uploaded == 6);
        CHECK(cache.Counters().submitted == (reset ? 2 : 1));
        CHECK_FALSE(cache.Prepare(g, *view, {}, false));
        CHECK(cache.Prepare(g, *view, {}, false).full);
        CHECK(cache.Omitted(g, ready).empty());
        CHECK(cache.Prepare(g, *view, {}, true).index == ready.index);
        CHECK(cache.Counters().uploads == 1);
        auto side = snan::active::Project({1, 0, 0, -100}, {0, 0, 1, 0}, {0, 1, 0, 0},
                                           {100, 0, 0}, 128, 128, .1f);
        REQUIRE(side);
        CHECK(cache.Predict(g.vertex, g.index, false, &*side, false) == Forecast::Inspect);
        CHECK(cache.Counters().uploads == 1);
        const auto invisible = cache.Prepare(g, *side, {true}, false);
        CHECK_FALSE(invisible);
        CHECK(invisible.empty);
        CHECK(invisible.outside == 1);
        CHECK(std::ranges::equal(cache.Omitted(g, invisible), indices));
        auto wrong = invisible;
        ++wrong.backface;
        CHECK(cache.Omitted(g, wrong).empty());
        CHECK_FALSE(cache.Prepare(g, *side, {true}, true).empty);
        CHECK_FALSE(cache.Prepare(g, *side, {true, false, 1}, false).empty);
        side->z[3] = std::numeric_limits<float>::infinity();
        CHECK_FALSE(cache.Prepare(g, *side, {true}, false).empty);
        CHECK_FALSE(cache.Prepare(g, {}, {true}, false).empty);
        CHECK_FALSE(cache.Prepare(g, *view, {true}, false).empty);
        CHECK(cache.Prepare(g, *view, {}, true).index == ready.index);
        CHECK(cache.Counters().reused == 2);
        CHECK(cache.Counters().uploads == 1);
        Geometry other = g;
        other.vertices += 1;
        CHECK_FALSE(cache.Resident(other));
        CHECK_FALSE(cache.Prepare(other, *view, {}, true));
        auto second = make(indices, sizeof(indices), D3D11_BIND_INDEX_BUFFER);
        other = g;
        other.index = second.Get();
        CHECK_FALSE(cache.Prepare(other, *view, {}, true));
        CHECK(cache.Counters().overflow == 1);
        cache.Begin(*ctx.Get(), frame + limits.keepFrames);
        CHECK_FALSE(cache.Resident(g));
        CHECK(cache.Counters().entries == 0);
        CHECK(cache.Counters().indexBytes == 0);
        CHECK(cache.Counters().evicted == 1);
        // A second fetch can be in flight when a cell detaches. No GPU
        // handle remains admissible while the copied bytes finish building.
        CHECK_FALSE(cache.Prepare(g, *view, {}, true));
        ctx->Flush();
        Sleep(5);
        cache.Begin(*ctx.Get(), frame + limits.keepFrames + 1);
        cache.Reset();
        CHECK_FALSE(cache.Resident(g));
        CHECK(cache.Counters().resets == (reset ? 2 : 1));
        CHECK(cache.Counters().entries == 0);
        CHECK(cache.Counters().indexBytes == 0);
        CHECK(cache.Counters().nativeBytes == 0);
        for (unsigned j = 2; j <= 5; ++j) cache.Begin(*ctx.Get(), frame + limits.keepFrames + j);
        CHECK_FALSE(cache.Resident(g));
        CHECK(cache.Counters().completed == 1);
    };
    SECTION("CPU-writable geometry falls back before staging either input") {
        for (auto bind : {D3D11_BIND_VERTEX_BUFFER, D3D11_BIND_INDEX_BUFFER}) {
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = sizeof(vertices);
            desc.BindFlags = bind;
            desc.Usage = D3D11_USAGE_DYNAMIC;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            ComPtr<ID3D11Buffer> dynamic;
            REQUIRE(SUCCEEDED(dev->CreateBuffer(&desc, nullptr, &dynamic)));
            auto inputs = g;
            if (bind == D3D11_BIND_VERTEX_BUFFER) inputs.vertex = dynamic.Get();
            else inputs.index = dynamic.Get();
            IndexCache cache;
            cache.Begin(*ctx.Get(), 1);
            const auto result = cache.Prepare(inputs, *view, {}, true);
            CHECK_FALSE(result);
            CHECK_FALSE(result.empty);
            CHECK(cache.Counters().failed == 1);
            CHECK(cache.Counters().submitted == 0);
            CHECK(cache.Counters().nativeBytes == 0);
            CHECK(cache.Counters().stagingBytes == 0);
            CHECK(cache.Counters().indexBytes == 0);
        }
    }
    SECTION("normal reuse") { checkSingle(Single::Reuse); }
    SECTION("reset during GPU readback") { checkSingle(Single::Reset); }
    SECTION("native byte cap") { limits.nativeBytes = 0; checkSingle(Single::Deny); }
    SECTION("index byte cap") { limits.indexBytes = 0; checkSingle(Single::Deny); }
    SECTION("mesh byte cap") { limits.meshBytes = 0; checkSingle(Single::Deny); }
    SECTION("per-frame upload cap") { limits.perFrame = 5; checkSingle(Single::Deny); }
}

TEST_CASE("Active-cell output recognition requires all eight actual MRTs and primary depth", "[active-cell]") {
    activecell::Outputs o{};
    o.format = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16_FLOAT,
                DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM,
                DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT,
                DXGI_FORMAT_R16_UNORM};
    o.depth = DXGI_FORMAT_D32_FLOAT;
    o.compare = D3D11_COMPARISON_GREATER_EQUAL;
    o.viewport = {0, 0, 3413, 960, 0, 1};
    o.width = 5120;
    o.height = 1440;
    o.sameTargets = o.mainDepth = o.singleSample = o.writesColor = o.testDepth = true;
    REQUIRE(o.Opaque());
    for (auto& channel : o.format) {
        const auto saved = channel;
        channel = DXGI_FORMAT_UNKNOWN;
        CHECK_FALSE(o.Opaque());
        channel = saved;
    }
    SECTION("reflection") { o.sameTargets = false; }
    SECTION("non-main DSV") { o.mainDepth = false; }
    SECTION("MSAA") { o.singleSample = false; }
    SECTION("prepass") { o.writesColor = false; }
    SECTION("sky") { o.compare = D3D11_COMPARISON_ALWAYS; }
    SECTION("depth off") { o.testDepth = false; }
    SECTION("malformed viewport") { o.viewport.Width = std::numeric_limits<float>::quiet_NaN(); }
    SECTION("partial viewport") { o.viewport.TopLeftX = 10; }
    SECTION("excess height") { o.viewport.Height = 1555; }
    CHECK_FALSE(o.Opaque());
}

TEST_CASE("Binding opportunities respect intervening draws, both shader stages and mesh identity", "[active-cell]") {
    activecell::Opportunities m;
    activecell::MaterialKey key{};
    key.vs = 1; key.ps = 2; key.material = 3; key.textures[0] = 4;
    m.Add(key, 1, 10);
    m.Add(key, 2, 10);
    key.material = 5;
    m.Add(key, 3, 10);
    m.Add(key, 19, 10);
    m.Add(key, 36, 10);
    key.textures[86] = 42;
    m.Add(key, 37, 10);
    key.samplers[5] = 2;
    m.Add(key, 38, 10);
    CHECK(m.eligible == 7);
    CHECK(m.triangles == 70);
    CHECK(m.adjacent == 2);
    CHECK(m.nearby == 3);
    CHECK(m.sameMaterialAdjacent == 1);
    CHECK(m.sameMaterialNearby == 2);
    key.vb = 7;
    key.ib = 8;
    m.Add(key, 64, 11);
    m.Add(key, 65, 11);
    ++key.ib;
    m.Add(key, 66, 11);
    key.vsTextures[127] = 9;
    m.Add(key, 67, 11);
    key.vsSamplers[15] = 10;
    m.Add(key, 68, 11);
    CHECK(m.adjacent == 4);
    CHECK(m.sameMaterialAdjacent == 3);
    CHECK(m.sameMeshAdjacent == 1);
    CHECK(m.sameMeshNearby == 1);
}

TEST_CASE("Isolated active-cell replay rejects partial grids and unsafe cached forms", "[active-cell]") {
    using namespace snan;
    std::vector<std::uint32_t> mask(viewer::kCellMaskWords + 1, ~0u);
    mask.back() = 0; // parent words
    const auto toggle = [&](int x, int y) {
        auto cell = viewer::CellGridIndex(x, y);
        mask[cell / 32] ^= 1u << (cell % 32);
    };
    for (int y = -6; y <= -2; ++y)
        for (int x = -3; x <= 1; ++x) toggle(x, y);
    CHECK(active::LoadedCenter(mask) == std::pair{-1, -4});
    toggle(-1, -4);
    CHECK_THROWS(active::LoadedCenter(mask));
    toggle(2, -4);
    CHECK_THROWS(active::LoadedCenter(mask));
    CHECK_THROWS(active::LoadedCenter({}));
    world::WorldInstance r;
    viewer::SceneInstance i;
    SnanAsset asset;
    auto& m = asset.materials.emplace_back();
    m.diffusePath = "stone.dds";
    m.normalPath = "stone_n.dds";
    r.formId = i.formId = 42;
    r.cellX = i.cellX = 1;
    r.cellY = i.cellY = -2;
    i.cellIndex = viewer::CellGridIndex(1, -2);
    constexpr auto path = "meshes\\landscape\\rocks\\cliff01.nif";
    const auto eligible = [&] { return active::Candidate(r, path, i, asset, -1, -4); };
    CHECK(eligible());
    m.flags = kMaterialFlagEmissive | kMaterialFlagSnow | kMaterialFlagVertexColor;
    CHECK(eligible());
    CHECK_FALSE(active::Candidate(r, path, i, asset, -2, -4));
    CHECK_FALSE(active::Candidate(r, "meshes\\architecture\\house.nif", i, asset, -1, -4));
    SECTION("same mesh but different base type") { r.type = world::FormType::MovableStatic; }
    SECTION("parent") { r.enableParentFormId = 7; }
    SECTION("persistent") { r.flags = 0x400; }
    SECTION("animation") { i.spin.omega = 1; }
    SECTION("projected snow") { i.snow.x = 1; }
    SECTION("cutout") { m.flags |= kMaterialFlagAlphaTest; }
    SECTION("actual emission") { m.flags |= kMaterialFlagOwnEmit; }
    SECTION("environment map") { m.envMapPath = "cube.dds"; }
    SECTION("missing normal") { m.normalPath.clear(); }
    CHECK_FALSE(eligible());
}

TEST_CASE("LOD follows only opted-in parent links and prefers an own cache", "[parentlod]") {
    struct Space {
        unsigned id;
        Space* parentWorld{};
        bool inherits{true};
        unsigned GetFormID() const { return id; }
    };
    Space parent{60}, middle{77, &parent}, city{99, &middle};
    const auto resolve = [&](unsigned own = 0) {
        return LodDataset(&city, [](const auto& w) { return w.inherits ? w.parentWorld : nullptr; },
                          [&](unsigned id) { return id == 60 || id == own; });
    };
    CHECK(resolve() == &parent);
    CHECK(resolve(77) == &middle);
    CHECK(resolve(99) == &city);
    middle.inherits = false;
    CHECK(resolve() == &city);
    middle.inherits = true;
    middle.parentWorld = nullptr;
    CHECK(resolve() == &city);
    middle.parentWorld = &city;
    CHECK(resolve() == &city);
    middle.parentWorld = &middle;
    CHECK(resolve() == &city);
    CHECK_FALSE(UsesMarkarthExterior(99, 60, 0x44, true));
    CHECK(UsesMarkarthExterior(0x16d71, 60, 0x44, true));
    CHECK(UsesMarkarthExterior(0x16d71, 0, 0, true));
    CHECK_FALSE(UsesMarkarthExterior(0x16d71, 0, 0, false));
    CHECK_FALSE(UsesMarkarthExterior(0x16d71, 60, 1, true));
    CHECK_FALSE(UsesMarkarthExterior(0x16d71, 77, 0x44, true));
}

TEST_CASE("Only low warm directional light fades below the distant sun shadow cutoff", "[lighting]") {
    using snan::viewer::HorizonSunlight;
    // Nolvus ENB at the Whiterun vista, plus cool moonlight for comparison.
    const DirectX::XMFLOAT3 dusk{.84741f, .42082f, .07494f}, moon{.22103f, .29931f, .36838f};
    const auto horizon = HorizonSunlight(dusk, 0.f);
    CHECK(horizon.x >= dusk.z);
    CHECK(horizon.x < .2f * dusk.x);
    CHECK(std::abs(horizon.x * dusk.y - horizon.y * dusk.x) < 1.e-6f);
    CHECK(HorizonSunlight(dusk, -.01f).x == horizon.x);
    CHECK(HorizonSunlight(dusk, .04f).x == dusk.x);
    CHECK(HorizonSunlight(dusk, .8f).y == dusk.y);
    CHECK(HorizonSunlight(moon, 0.f).z == moon.z);
    CHECK(HorizonSunlight({1.f, 0.f, 0.f}, 0.f).x == 1.f);
    CHECK(HorizonSunlight({1.f, 1.f, 0.f}, 0.f).x == 1.f);
    CHECK(HorizonSunlight({}, 0.f).x == 0.f);
    float last = horizon.x;
    for (int i = 1; i <= 40; ++i) {
        const float next = HorizonSunlight(dusk, float(i) * .001f).x;
        CHECK(next >= last);
        CHECK(next - last < .03f);
        last = next;
    }
}

TEST_CASE("Generated Whiterun cells do not hide Tamriel's foothills", "[parentlod]") {
    ActiveCellMask city, generated;
    city.Reset(60);
    generated.Reset(60);
    // Fourteen authored WhiterunWorld navigation cells, plus the wall margin.
    for (int y = -3; y <= 0; ++y)
        for (int x = 4; x <= 7; ++x)
            if (!(x == 4 && y == 0) && !(x == 7 && y == -3))
                city.ExcludeGrid(x, y, 3);
    CHECK(city.excludedCount == 34);
    generated.ExcludeGrid(5, -2, 15);
    // The summit and its small rocks share (-2,-11). Only MountainPeak02's
    // conservative bounds reach the generated fringe during TouchesChild.
    CHECK(generated.IsVisible(-2, -11));
    CHECK_FALSE(generated.IsVisible(-2, -9));
    for (auto plugins : {1u, 2u, 7u}) {
        auto mask = generated;
        ResolveWhiterunFootprint(mask, city, 0x1a26f, plugins);
        CHECK(mask.IsVisible(-2, -9));
        CHECK(mask.IsVisible(2, -8));
        CHECK_FALSE(mask.IsVisible(5, -4));
        CHECK_FALSE(mask.IsVisible(6, 0));
        mask.ExcludeGrid(6, 0, 5);
        CHECK_FALSE(mask.IsVisible(8, 2));
        CHECK(mask.excludedCount == 39);
    }
    auto mask = generated;
    ResolveWhiterunFootprint(mask, city, 0x1a26f, 4);
    ResolveWhiterunFootprint(mask, city, 0x16d71, 7);
    ActiveCellMask incomplete;
    incomplete.Reset(60);
    incomplete.ExcludeGrid(6, 0, 3);
    ResolveWhiterunFootprint(mask, incomplete, 0x1a26f, 7);
    CHECK(mask.cellVisibleBitmask == generated.cellVisibleBitmask);
    auto ordinary = city;
    ordinary.ExcludeGrid(4, -5, 3);
    ResolveWhiterunFootprint(ordinary, city, 0x1a26f, 7);
    CHECK_FALSE(ordinary.IsVisible(4, -6));
}

TEST_CASE("Child city footprints filter provably generated-only LOD cells while preventing duplicates and guarding Markarth",
          "[parentlod]") {
    CHECK(IsDynDolodPluginName("DynDOLOD.esm"));
    CHECK(IsDynDolodPluginName("Data\\dyndolod.ESP"));
    CHECK_FALSE(IsDynDolodPluginName("Occlusion.esp"));
    CHECK(IsGeneratedLodPluginName("Occlusion.esp"));
    CHECK_FALSE(IsGeneratedLodPluginName("Skyrim.esm"));
    CHECK_FALSE(IsGeneratedLodPluginName("JK's Whiterun's Outskirts.esp"));

    SECTION("Solitude swamp canopy stays visible when DynDOLOD adds generated-only south cells (Nexus #183008055)") {
        ChildFootprintBuilder builder;
        builder.Reset(0x3c);

        // Authored SolitudeWorld core LAND/NAVM cells: x in [-17..-13], y in [23..27] (navmesh y >= 24).
        for (int x = -17; x <= -13; ++x)
            for (int y = 23; y <= 27; ++y)
                builder.Add(x, y,
                            {.hasLand = true, .hasNavMesh = (y >= 24), .hasTempData = true,
                             .hasSourceFiles = true, .hasNonGeneratedSource = true});
        // Real Skyrim.esm west-approach cell (-18, 24) touched by Occlusion.esp only (NOT DynDOLOD): MUST stay excluded!
        builder.Add(-18, 24,
                    {.hasTempData = true, .hasSourceFiles = true,
                     .hasNonGeneratedSource = true, .hasGeneratedSource = true, .hasDynDolodSource = false});
        // Mixed cell (-19, 24) with both an authored cliff ref and a generated LOD ref: MUST stay excluded (no duplicates!).
        builder.Add(-19, 24,
                    {.hasTempData = true, .hasNonGeneratedRefs = true, .hasGeneratedRefs = true,
                     .hasSourceFiles = true, .hasNonGeneratedSource = true,
                     .hasGeneratedSource = true, .hasDynDolodSource = true});
        // 104 fresh DynDOLOD-only cells over Hjaalmarch swamp south of Solitude (y in [14..21], x in [-22..-10]).
        for (int x = -22; x <= -10; ++x)
            for (int y = 14; y <= 21; ++y)
                builder.Add(x, y,
                            {.hasTempData = true, .hasGeneratedRefs = true,
                             .hasSourceFiles = true, .hasNonGeneratedSource = false,
                             .hasGeneratedSource = true, .hasDynDolodSource = true});

        const auto footprint = builder.Finalize(0x37edf, 3u);
        CHECK(builder.stats.core == 25u);
        CHECK(builder.stats.navMesh == 20u);
        CHECK(builder.stats.authoredTemp == 1u);
        CHECK(builder.stats.authoredRefs == 1u);
        CHECK(builder.stats.generatedOnly == 104u);
        CHECK_FALSE(builder.stats.fallbackApplied);

        // Swamp canopy south of Solitude (y <= 21) and beyond non-navmesh y=23 edge MUST remain visible (zero holes!).
        CHECK(footprint.IsVisible(-16, 22));
        CHECK(footprint.IsVisible(-16, 20));
        CHECK(footprint.IsVisible(-15, 19));
        CHECK(footprint.IsVisible(-14, 17));
        // Actual Solitude arch/walls/city + navmesh 1-cell margin + mixed/authored cells MUST stay excluded (zero duplicates!).
        CHECK_FALSE(footprint.IsVisible(-16, 25));
        CHECK_FALSE(footprint.IsVisible(-14, 25));
        CHECK_FALSE(footprint.IsVisible(-16, 23)); // 1-cell wall margin south of (-16,24) navmesh preserved
        CHECK_FALSE(footprint.IsVisible(-18, 24)); // Occlusion-only Skyrim.esm temp cell preserved
        CHECK_FALSE(footprint.IsVisible(-19, 24)); // Mixed authored+DynDOLOD cell preserved
    }

    SECTION("Shared empty-shell blowup falls back cleanly via ChildFootprintBuilder for major cities, never Markarth") {
        const auto checkCityFallback = [](std::uint32_t world, int ax, int ay, int bx, int by,
                                          int farX, int farY, bool expectFallback) {
            ChildFootprintBuilder builder;
            builder.Reset(0x3c);
            builder.Add(ax, ay,
                        {.hasLand = true, .hasNavMesh = true, .hasSourceFiles = true, .hasNonGeneratedSource = true});
            builder.Add(bx, by,
                        {.hasLand = true, .hasNavMesh = true, .hasSourceFiles = true, .hasNonGeneratedSource = true});
            // Simulate a large 11x11 square of empty Skyrim.esm shell cells overridden by DynDOLOD.esm.
            for (int dx = -5; dx <= 5; ++dx)
                for (int dy = -5; dy <= 5; ++dy)
                    if (!((ax + dx == ax && ay + dy == ay) || (ax + dx == bx && ay + dy == by)))
                        builder.Add(ax + dx, ay + dy,
                                    {.hasTempData = true, .hasSourceFiles = true,
                                     .hasNonGeneratedSource = true, .hasGeneratedSource = true,
                                     .hasDynDolodSource = true});
            CHECK(builder.stats.sharedWithGenerated == 119u);
            CHECK_FALSE(builder.footprint.IsVisible(farX, farY));
            // SharedTempWithGenerated uses 1x1 exclusion on navmeshed worlds (conservative 3x3 only on Markarth).
            CHECK(builder.footprint.IsVisible(ax - 6, ay - 6));
            CHECK_FALSE(builder.conservativeFootprint.IsVisible(ax - 6, ay - 6));

            const auto footprint = builder.Finalize(world, 3u);
            CHECK(builder.stats.fallbackApplied == expectFallback);
            CHECK(footprint.IsVisible(farX, farY) == expectFallback);
            CHECK(footprint.IsVisible(ax - 6, ay - 6) == (world != 0x16d71));
            // Core anchors + their 1-cell wall margin are ALWAYS excluded (never duplicate city geometry).
            CHECK_FALSE(footprint.IsVisible(ax, ay));
            CHECK_FALSE(footprint.IsVisible(bx, by));
            CHECK_FALSE(footprint.IsVisible(ax, ay - 1));
        };
        checkCityFallback(0x1a26f, 6, 0, 5, -3, 1, -5, true);      // Whiterun
        checkCityFallback(0x37edf, -16, 25, -14, 25, -16, 20, true); // Solitude
        checkCityFallback(0x1691d, 32, 9, 33, 9, 27, 4, true);     // Windhelm
        checkCityFallback(0x16bb4, 42, -24, 43, -24, 37, -29, true); // Riften
        // Explicit Markarth guard: NEVER drops shared footprint and keeps conservative 3x3 even under huge blowup.
        checkCityFallback(0x16d71, -43, 1, -44, 0, -48, -4, false);
        // Unknown modded worldspace: stays conservative (no fallback) while still keeping 1x1 on shared temp fringe.
        checkCityFallback(0x05001234u, 10, 10, 11, 10, 5, 5, false);
    }

    SECTION("Unknown provenance falls back conservatively and opt-in TightCityExteriorFootprint preserves walls and Markarth") {
        // Empty sourceFiles (unknown provenance) with kHasTempData -> conservative AuthoredTemp (never drops!).
        CHECK(ClassifyChildCell({.hasTempData = true, .hasSourceFiles = false}) == ChildCellKind::AuthoredTemp);
        // Mixed cell (non-generated ref even when sourceFiles looks generated) -> AuthoredRefs (never duplicates!).
        CHECK(ClassifyChildCell({.hasTempData = true, .hasNonGeneratedRefs = true,
                                 .hasSourceFiles = true, .hasGeneratedSource = true, .hasDynDolodSource = true}) ==
              ChildCellKind::AuthoredRefs);

        // Opt-in tight live-grid helper: empty placeholder cell (e.g. (5,-5) JK's Whiterun Outskirts outside gate)
        // is NOT excluded in Whiterun, while occupied/wall/mixed cells ARE excluded, and Markarth ALWAYS excludes!
        const ChildCellEvidence emptyCell{};
        const ChildCellEvidence genOnlyCell{.hasTempData = true, .hasGeneratedRefs = true,
                                            .hasSourceFiles = true, .hasGeneratedSource = true, .hasDynDolodSource = true};
        const ChildCellEvidence wallCell{.hasTempData = true, .hasSourceFiles = true, .hasNonGeneratedSource = true};
        const ChildCellEvidence landCell{.hasLand = true, .hasSourceFiles = true, .hasNonGeneratedSource = true};
        const ChildCellEvidence mixedCell{.hasNonGeneratedRefs = true, .hasGeneratedRefs = true,
                                          .hasSourceFiles = true, .hasNonGeneratedSource = true, .hasGeneratedSource = true};
        CHECK_FALSE(ShouldExcludeChildLiveGridCell(0x1a26f, emptyCell));
        CHECK_FALSE(ShouldExcludeChildLiveGridCell(0x1a26f, genOnlyCell));
        CHECK(ShouldExcludeChildLiveGridCell(0x1a26f, wallCell));
        CHECK(ShouldExcludeChildLiveGridCell(0x1a26f, landCell));
        CHECK(ShouldExcludeChildLiveGridCell(0x1a26f, mixedCell));
        // Markarth ALWAYS keeps every live-grid cell excluded even under opt-in tight mode.
        CHECK(ShouldExcludeChildLiveGridCell(0x16d71, emptyCell));
        CHECK(ShouldExcludeChildLiveGridCell(0x16d71, genOnlyCell));
    }

    SECTION("ChildFootprintBuilder keeps 3x3 wall margins around navmeshed city cells while unmasking swamp past outer dock cells") {
        // Reproduces SolitudeWorld with outer dock-overhaul cells:
        // Walkable city cells (y=24..27) have navmesh -> 3x3 halo covers city walls down to y=23.
        // Outer dock cells in y=22 (-17..-15, 22) have LAND/refs without navmesh -> 1x1 self-exclusion
        // prevents duplicate dock buildings without carving a 3x3 hole into Hjaalmarch swamp row y=21 or (-14, 22).
        ChildFootprintBuilder sol;
        sol.Reset(0x3c);
        for (int x = -17; x <= -13; ++x)
            for (int y = 24; y <= 27; ++y)
                sol.Add(x, y, {.hasLand = true, .hasNavMesh = true, .hasTempData = true,
                               .hasSourceFiles = true, .hasNonGeneratedSource = true});
        // Outer dock cells at y=22 (no navmesh):
        sol.Add(-17, 22, {.hasLand = true, .hasNavMesh = false, .hasNonGeneratedRefs = true,
                          .hasSourceFiles = true, .hasNonGeneratedSource = true});
        sol.Add(-16, 22, {.hasLand = true, .hasNavMesh = false, .hasNonGeneratedRefs = true,
                          .hasSourceFiles = true, .hasNonGeneratedSource = true});
        sol.Add(-15, 22, {.hasLand = false, .hasNavMesh = false, .hasNonGeneratedRefs = true,
                          .hasSourceFiles = true, .hasNonGeneratedSource = true});
        // USSEP outer cell (-12, 26) with refs only:
        sol.Add(-12, 26, {.hasNonGeneratedRefs = true, .hasSourceFiles = true, .hasNonGeneratedSource = true});

        const auto mask = sol.Finalize(0x37edf, 3u);
        CHECK(sol.stats.navMesh == 20u);
        CHECK_FALSE(sol.stats.fallbackApplied);
        // Walkable city + 1-cell wall margin down to y=23 stay excluded:
        CHECK_FALSE(mask.IsVisible(-16, 25));
        CHECK_FALSE(mask.IsVisible(-14, 25));
        CHECK_FALSE(mask.IsVisible(-16, 23));
        CHECK_FALSE(mask.IsVisible(-14, 23));
        // Outer dock cells themselves stay excluded (zero duplicate docks):
        CHECK_FALSE(mask.IsVisible(-17, 22));
        CHECK_FALSE(mask.IsVisible(-16, 22));
        CHECK_FALSE(mask.IsVisible(-15, 22));
        CHECK_FALSE(mask.IsVisible(-12, 26));
        // Hjaalmarch swamp row y=21 and (-14, 22) stay visible (zero bald swamp gap):
        CHECK(mask.IsVisible(-18, 21));
        CHECK(mask.IsVisible(-17, 21));
        CHECK(mask.IsVisible(-16, 21));
        CHECK(mask.IsVisible(-15, 21));
        CHECK(mask.IsVisible(-14, 21));
        CHECK(mask.IsVisible(-14, 22));
        CHECK(mask.IsVisible(-11, 26)); // stray outer ref does not carve 3x3 halo

        // Whiterun walled-city control with a stray outer non-navmesh ref at (3, -4):
        ChildFootprintBuilder wr;
        wr.Reset(0x3c);
        for (int y = -3; y <= 0; ++y)
            for (int x = 4; x <= 7; ++x)
                wr.Add(x, y, {.hasLand = true, .hasNavMesh = true, .hasSourceFiles = true, .hasNonGeneratedSource = true});
        wr.Add(3, -4, {.hasNonGeneratedRefs = true, .hasSourceFiles = true, .hasNonGeneratedSource = true});
        const auto wrMask = wr.Finalize(0x1a26f, 3u);
        CHECK_FALSE(wrMask.IsVisible(5, -4)); // 1-cell south wall margin preserved
        CHECK_FALSE(wrMask.IsVisible(3, -4)); // stray ref cell itself excluded
        CHECK(wrMask.IsVisible(2, -4));       // stray ref does not carve plains crater
        CHECK(wrMask.IsVisible(3, -5));

        // Markarth (0x16d71) stays 100% conservative (3x3 halo even on non-navmesh Reach terrain):
        ChildFootprintBuilder mk;
        mk.Reset(0x3c);
        mk.Add(-43, 1, {.hasLand = true, .hasNavMesh = true, .hasSourceFiles = true, .hasNonGeneratedSource = true});
        mk.Add(-46, -2, {.hasLand = true, .hasNavMesh = false, .hasSourceFiles = true, .hasNonGeneratedSource = true});
        const auto mkMask = mk.Finalize(0x16d71, 3u);
        CHECK_FALSE(mkMask.IsVisible(-47, -3)); // 3x3 conservative margin kept for Markarth

        // Custom modded child worldspace with ZERO navmesh cells anywhere falls back conservatively to 3x3:
        ChildFootprintBuilder custom;
        custom.Reset(0x3c);
        custom.Add(10, 10, {.hasLand = true, .hasNavMesh = false, .hasSourceFiles = true, .hasNonGeneratedSource = true});
        const auto customMask = custom.Finalize(0x05009999u, 0u);
        CHECK(custom.stats.navMesh == 0u);
        CHECK_FALSE(customMask.IsVisible(9, 9));
        CHECK_FALSE(customMask.IsVisible(11, 11));
        CHECK(customMask.excludedCount == 9u);
    }
}

TEST_CASE("A child's footprint survives rolling and partially filled grids", "[parentlod]") {
    ActiveCellMask authored;
    authored.Reset(60);
    authored.Exclude(-13, 24);
    authored.Exclude(-15, 26);
    auto current = authored;
    current.ExcludeGrid(-16, 26, 5);
    CHECK(current.excludedCount == 26);
    CHECK_FALSE(current.IsVisible(-13, 24)); // beyond this grid
    CHECK_FALSE(current.IsVisible(-18, 28)); // empty corner
    CHECK(current.IsVisible(-19, 28));
    current = authored;
    current.ExcludeGrid(-14, 24, 5);
    CHECK(current.excludedCount == 25);
    CHECK(current.IsVisible(-18, 28));
    CHECK_FALSE(current.IsVisible(-15, 26));
    current.Reset(60);
    CHECK(current.IsVisible(-15, 26));
}

TEST_CASE("The season follows the save until the calendar is checked", "[seasons]") {
    const std::string settings = "\xEF\xBB\xBF[Settings]\r\n;5 - seasonal\r\nSeason Type = 5\r\nLast Seed = 3\r\n"
                                 "Hearthfire = 4\r\nFrost Fall = 1\r\nSun's Dusk = 9\r\n[Winter]\r\nLast Seed = 1\r\n";
    constexpr unsigned august = 7, september = 8, october = 9, november = 10, january = 0;
    SeasonTracker t;
    CHECK(t.Current(october) == SeasonTracker::None); // Without the mod there are no seasons.
    t.Settings(settings);
    CHECK(t.Current(august) == SeasonTracker::Summer); // A new game asks the calendar.
    CHECK(t.Current(october) == SeasonTracker::Summer); // Nothing changes while you stay outdoors.
    t.Check(1, october);
    CHECK(t.Current(october) == SeasonTracker::Winter);
    t.Check(2, november);
    CHECK(t.Current(november) == SeasonTracker::None); // An invalid season means none.
    t.Check(3, january);
    CHECK(t.Current(january) == SeasonTracker::Winter); // Missing months keep the mod's defaults.

    const std::string saves = "[Game]\nSave5 = 2\n[Saves]\nSave5_1 = 4|0\nSave6 = 4|1\nSave7 = 1\n";
    const auto load = [&](const char* name) { t.LoadSave(SeasonTracker::Value(saves, "Saves", name)); };
    load("Save5_1");
    CHECK(t.Current(october) == SeasonTracker::Autumn); // The save's season, not October's.
    t.Check(4, october); // The end of that loading screen.
    t.Check(4, october);
    CHECK(t.Current(october) == SeasonTracker::Autumn);
    t.Check(5, october); // The next loading screen.
    CHECK(t.Current(october) == SeasonTracker::Winter);
    load("Save6");
    CHECK(t.Current(august) == SeasonTracker::Winter); // Forced by another mod.
    t.Force(0);
    CHECK(t.Current(august) == SeasonTracker::Autumn);
    load("Save7");
    CHECK(t.Current(august) == SeasonTracker::Winter);
    load("Save5"); // Another section's value does not count. Unknown saves are in summer.
    CHECK(t.Current(october) == SeasonTracker::Summer);
    t.Save(september);
    CHECK(t.Current(september) == SeasonTracker::Autumn);

    t.Settings("[Settings]\nSeason Type = 1\n");
    t.LoadSave("");
    CHECK(t.Current(august) == SeasonTracker::Summer);
    t.Save(august);
    CHECK(t.Current(august) == SeasonTracker::Winter);
    t.Settings("[Settings]\nSeason Type = 0\n");
    CHECK(t.Current(october) == SeasonTracker::None);
    CHECK(SeasonTracker::Folder(SeasonTracker::Autumn) == "aut");
    CHECK(SeasonTracker::Folder(9).empty());
}

TEST_CASE("Seasons status follows displayed distance while the outdoor calendar advances", "[seasons]") {
    SeasonTracker t;
    constexpr unsigned august = 7, january = 0;
    CHECK(t.Status(august, 0, 60, "", "").empty());
    t.Settings("");
    const auto displayed = t.Current(august);
    CHECK(t.Status(august, displayed, 60, "sum", "win, sum, aut") ==
          "Active: Summer (sum)    Cached: win, sum, aut");
    CHECK(t.Status(august, displayed, 60, "", "win, aut") ==
          "Active: Summer (base Tamriel)    Cached: win, aut");
    CHECK(t.Status(august, displayed, 42, "", "") == "Active: Summer (base world)    Cached: none");
    const auto pending = t.Status(january, displayed, 60, "", "win");
    CHECK(pending == "Active: Summer (base Tamriel)    Cached: win\nCalendar: Winter (applies on next door or fast travel)");
    CHECK(t.Current(january) == displayed);
    t.Save(january);
    CHECK(t.Status(january, displayed, 60, "", "win") == pending);
    t.Check(1, january);
    CHECK(t.Status(january, t.Current(january), 60, "win", "win") == "Active: Winter (win)    Cached: win");
    t.LoadSave("4|2");
    CHECK(t.Status(january, 0, 0, "", "") ==
          "Active: Spring (no exterior loaded)\nCalendar: Winter (season override active)");
    CHECK(t.Status(january, SeasonTracker::Autumn, 0, "", "", true) ==
          "Active: Autumn (no exterior loaded)\nCalendar: Winter (season override active)");
    CHECK(t.Status(january, SeasonTracker::Winter, 0, "", "", true) == "Active: Winter (no exterior loaded)");
    CHECK(t.Status(january, SeasonSession::Base, 0, "", "", true).starts_with("Active: Base (no exterior loaded)"));
    CHECK(t.Status(january, t.Current(january), 60, "", "").contains("Calendar: Winter (season override active)"));
    t.Check(2, january);
    t.Force(0);
    CHECK(t.Current(january) == SeasonTracker::Autumn);
    t.Settings("[Settings]\nSeason Type=0");
    CHECK(t.Status(january, 0, 60, "", "") == "Active: None (base Tamriel)    Cached: none");
}

TEST_CASE("SoS calendar exports do not turn an outdoor month change into an override", "[seasons]") {
    SeasonTracker t;
    t.Settings("[Settings]\nSeason Type=5\n");
    constexpr auto legacy = SeasonTracker::HasOverrideGetter(1, 8);
    constexpr auto fixed = SeasonTracker::HasOverrideGetter(1, 9);
    CHECK_FALSE(legacy);
    CHECK(fixed);
    t.ObserveExport(SeasonTracker::Summer, 7, legacy);
    CHECK_FALSE(t.Forced());
    const auto summer = t.Current(7);
    CHECK(t.Status(0, summer, 60, "sum", "win, sum").contains("Calendar: Winter (applies on next door or fast travel)"));
    CHECK(t.Status(0, SeasonSession::Base, 60, "", "win", true).starts_with("Active: Base (base Tamriel)"));
    t.ObserveExport(SeasonTracker::Winter, 7, legacy);
    CHECK(t.Forced());
    t.ObserveExport(5, 7, fixed); // Calendar mode is not a season ID.
    CHECK_FALSE(t.Forced());
    CHECK(t.Current(7) == summer);
    t.ObserveExport(SeasonTracker::Summer, 7, fixed);
    CHECK(t.Forced());
    CHECK(t.Status(0, summer, 60, "sum", "sum").contains("season override active"));
    t.ObserveExport(0, 7, fixed);
    CHECK_FALSE(t.Forced());
    t.LoadSave("4|3");
    t.ObserveExport(SeasonTracker::Summer, 7, legacy);
    CHECK(t.Forced());
}

TEST_CASE("Season controls request one frame transition without persistent changes", "[seasons]") {
    SeasonSession session;
    SeasonTracker sos;
    sos.Settings("");
    sos.LoadSave("3|3"); // Saved override stays intact while the player previews January.
    session.Follow(sos.Current(0));
    CHECK(session.choice == SeasonSession::Auto);
    CHECK(session.CanApply(sos.Calendar(0), true));
    CHECK_FALSE(session.CanApply(sos.Calendar(0), false));
    session.pending = SeasonSession::Apply;
    CHECK_FALSE(session.Consume(sos.Calendar(0), false));
    session.pending = SeasonSession::Apply;
    CHECK(session.Consume(sos.Calendar(0), true));
    CHECK(session.Displayed() == SeasonTracker::Winter);
    CHECK(sos.Current(0) == SeasonTracker::Summer);
    CHECK_FALSE(session.Consume(SeasonTracker::Winter, true));
    CHECK_FALSE(session.CanApply(SeasonTracker::Winter, true));
    CHECK(session.Target(false) == SeasonTracker::Winter);
    session.pending = SeasonSession::Auto;
    CHECK(session.Consume(SeasonTracker::Winter, true));
    CHECK(session.Displayed() == SeasonTracker::Summer);
    CHECK(session.Target(false) == SeasonTracker::None);
    CHECK(SeasonSession::Available(SeasonTracker::Autumn, "win, aut"));
    CHECK_FALSE(SeasonSession::Available(SeasonTracker::Spring, "win, aut"));
    CHECK(SeasonSession::Available(SeasonSession::Base, ""));
    CHECK(SeasonSession::Available(SeasonSession::Auto, ""));
    SettingsPanel::Result action;
    action.seasonAction = SeasonTracker::Autumn;
    session.pending = action.seasonAction;
    CHECK(session.Consume(SeasonTracker::Winter, true));
    CHECK(session.Manual());
    CHECK(session.Displayed() == SeasonTracker::Autumn);
    CHECK_FALSE(session.CanApply(SeasonTracker::Winter, true));
    session.pending = SeasonSession::Base;
    CHECK(session.Consume(SeasonTracker::Winter, true));
    CHECK(session.Displayed() == SeasonTracker::None);
    session.Follow(SeasonTracker::Spring);
    CHECK(session.Displayed() == SeasonTracker::None); // A loading screen preserves the manual Base choice.
    session.pending = SeasonSession::Auto;
    CHECK(session.Consume(SeasonTracker::Winter, true));
    CHECK(session.Displayed() == SeasonTracker::Spring);
    CHECK(action.changes.empty());
    CHECK_FALSE(action.reset);
    CHECK(SeasonPanel::NeedsRebuild("", true));
    CHECK(SeasonPanel::NeedsRebuild("Winter has no cached folder (win).", false));
    CHECK(SeasonPanel::NeedsRebuild("Missing MainFormSwap_WIN.ini", false));
    CHECK_FALSE(SeasonPanel::NeedsRebuild("Generate terrain with xLODGen", false));
    action.ToggleRebuild(false);
    CHECK(action.rebuild);
    CHECK_FALSE(action.keepBuild);
    action.ToggleRebuild(true);
    CHECK(action.keepBuild);
    CHECK_FALSE(action.rebuild);
}

TEST_CASE("Native grass auto follows live shader distances independently of cell fade", "[native-grass]") {
    Config cfg;
    REQUIRE(cfg.autoNativeGrassLimit);
    NativeGrassSettings live{6144.f, 7000.f, 0, 2, 1.8f}; // LoreRim Ultra, before plugin overrides
    const auto resolve = [&](unsigned length = 5) {
        cfg.ResolveNativeGrass(live, length);
        return cfg.nativeGrassLimit;
    };
    CHECK(resolve() == 13144.f);
    CHECK(cfg.nativeGrassFadeRange == 7000.f);
    CHECK(cfg.UsesGrassHandoff());
    CHECK(live.FadeInSeconds() == 0.);
    live.enableFade = 1;
    CHECK(resolve() == 13144.f);
    CHECK(live.FadeInSeconds() == double(1.8f));
    live = {7000.f, 1000.f, 1, 2, 1.8f}; // stock AE defaults
    CHECK(resolve() == 8000.f);
    live = {6144.f, 14128.f, 0, 2}; // Grass Cache Helper NG 1.0.1, uGrids=5
    CHECK(resolve() == 20272.f);
    CHECK(cfg.nativeGrassFadeRange == 14128.f);
    live = {7000.f, 7000.f, 0, 2}; // NGIO overwrites both live values
    CHECK(resolve() == 14000.f);
    const auto preset = cfg.BenchmarkPreset();
    live = {12000.f, 2000.f, 0, 5};
    CHECK(resolve() == 14000.f);
    CHECK(cfg.BenchmarkPreset() != preset);
    live.range = 0.f;
    CHECK(resolve() == 12000.f);
    live.start = 18000.f;
    CHECK(resolve() == 0.f); // full 5x5 grid, even from a corner of the player cell
    CHECK(resolve(7) == 18000.f);
    cfg.grassMaxDistance = 47000.f;
    live = {45000.f, 1000.f, 0, 2};
    CHECK(resolve() == 0.f);
    CHECK(cfg.nativeGrassFadeRange == 0.f);
    CHECK(cfg.UsesGrassHandoff());
    cfg.objectHandoff = false;
    CHECK_FALSE(cfg.UsesGrassHandoff());
    live = {7000.f, 40000.f};
    CHECK(resolve() == 0.f);
    live = {};
    CHECK(resolve() == 0.f);
    for (const float bad : {-1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        live = {bad, 1000.f};
        CHECK(resolve() == 0.f);
        live = {7000.f, bad};
        CHECK(resolve() == 0.f);
    }
    live = {7000.f, 1000.f, 1, 2, 9.f};
    CHECK(resolve(0) == 0.f);
    CHECK(live.FadeInSeconds() == 3.);
    CHECK(resolve() == 8000.f); // a later valid update recovers
}

TEST_CASE("WARP grass culling preserves the gap fill through the entire cell handoff", "[native-grass][grass-handoff]") {
    using namespace snan::viewer;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION,
                                        &device, nullptr, &context)));
    D3D11PassContext pass;
    REQUIRE(SUCCEEDED(pass.Initialize(device.Get(), context.Get())));
    SkyrimFrameSnapshot frame;
    frame.device = device.Get();
    frame.context = context.Get();
    frame.settings.enableDistantGrass = true;
    NativeGrassBuffer native;
    const NativeGrassSettings live{6144.f, 7000.f, 0, 2};
    frame.settings.ResolveNativeGrass(live, 5);

    ComPtr<ID3DBlob> code, errors;
    const auto shader = std::filesystem::path(PROJECT_ROOT) / "src/viewer/Shaders/NaniteGrass.hlsl";
    const auto hr = D3DCompileFromFile(shader.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, "CSGrassCull",
                                       "cs_5_0", D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, &code, &errors);
    INFO((errors ? static_cast<const char*>(errors->GetBufferPointer()) : ""));
    REQUIRE(SUCCEEDED(hr));
    ComPtr<ID3D11ComputeShader> cull;
    REQUIRE(SUCCEEDED(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &cull)));
    const auto buffer = [&](D3D11_BUFFER_DESC desc, const void* data = nullptr) {
        ComPtr<ID3D11Buffer> b;
        const D3D11_SUBRESOURCE_DATA src{data};
        REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, data ? &src : nullptr, &b)));
        return b;
    };
    const auto input = [&](UINT slot, const auto& rows) {
        auto b = buffer({sizeof(rows), D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0,
                         D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, sizeof(rows[0])}, rows.data());
        ComPtr<ID3D11ShaderResourceView> srv;
        REQUIRE(SUCCEEDED(device->CreateShaderResourceView(b.Get(), nullptr, &srv)));
        context->CSSetShaderResources(slot, 1, srv.GetAddressOf());
    };
    GrassFrameStats stats;
    auto counters = buffer({sizeof(stats.raw), D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0,
                            D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS});
    auto readback = buffer({sizeof(stats.raw), D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ});
    D3D11_UNORDERED_ACCESS_VIEW_DESC view{};
    view.Format = DXGI_FORMAT_R32_TYPELESS;
    view.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    view.Buffer.NumElements = kGrassStatCount;
    view.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    ComPtr<ID3D11UnorderedAccessView> uav;
    REQUIRE(SUCCEEDED(device->CreateUnorderedAccessView(counters.Get(), &view, &uav)));

    // With smooth auto cross-fade across [start, start + 0.65*(hardLimit - start)]:
    //   live = {6144, 7000} -> end=13144:
    //     mesh 0 (alpha=0.5): hardLimit=9644, fadeSpan=3500 -> fadeEnd=8419.
    //     mesh 1 (alpha=0.125): hardLimit=12269, fadeSpan=6125 -> fadeEnd=10125.
    //   Roots at 5500 (inside start=6144) stay culled; 8000 is inside mesh 0's ramp;
    //   9696 clears mesh 0's fadeEnd; 10800 clears both meshes' fadeEnd.
    const std::array<snan::SgrsGrassInstance, 4> roots{{
        {{5500, 0, 0}, 0}, {{8800, 0, 0}, 0}, {{10800, 0, 0}, 0}, {{10800, 0, 0}, 1}}};
    std::array<GrassMeshGpu, 2> meshes{};
    meshes[0].alphaThreshold = .5f;
    meshes[1].alphaThreshold = .125f;
    meshes[0].boundingRadius = meshes[1].boundingRadius = 32.f;
    const auto cell = static_cast<unsigned>(ActiveCellMask::BitIndex(2, 0));
    const std::array<std::array<unsigned, 4>, 1> groups{{{0, 4, cell, 0}}};
    GrassHandoff tracker;
    tracker.fadeOutSeconds = 1.;
    const std::array cells{GrassHandoff::Cell{2, 0, true, 1}};
    const auto visible = [&](double now, float height = 0.f, float projection = 1.f, bool reverse = false) {
        ActiveCellMask mask;
        tracker.Update(now, cells, live.FadeInSeconds(), mask);
        D3D11StateGuard guard(pass);
        REQUIRE(guard);
        REQUIRE(native.Bind(frame));
        NaniteFrameConstants camera{};
        camera.cameraPos.z = height;
        camera.viewProj._11 = projection;
        camera.viewProj._22 = camera.viewProj._33 = camera.viewProj._44 = 1.f;
        camera.viewProj._43 = -height;
        if (reverse) {
            camera.reverseZ = 1;
            camera.viewProj._33 = -1.f;
            camera.viewProj._43 = 1.f + height;
        }
        GrassConstants grass{};
        grass.maxDistance = 36000.f;
        grass.meshCount = 2;
        grass.workgroupCount = 1;
        // Simulate a split from the object mask. GrassCB.nativeLimit is zero.
        for (const auto& c : tracker.Leaving()) grass.leaving[grass.leavingCount++] = c.cell << 16 | UINT(c.keep * 65535.f);
        auto b0 = buffer({sizeof(camera), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER}, &camera);
        auto b3 = buffer({sizeof(grass), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER}, &grass);
        context->CSSetConstantBuffers(0, 1, b0.GetAddressOf());
        context->CSSetConstantBuffers(3, 1, b3.GetAddressOf());
        input(0, roots);
        input(1, meshes);
        input(2, groups);
        input(7, mask.cellVisibleBitmask);
        const UINT zero[4]{};
        context->ClearUnorderedAccessViewUint(uav.Get(), zero);
        context->CSSetUnorderedAccessViews(1, 1, uav.GetAddressOf(), nullptr);
        context->CSSetShader(cull.Get(), nullptr, 0);
        context->Dispatch(1, 1, 1);
        context->CopyResource(readback.Get(), counters.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        REQUIRE(SUCCEEDED(context->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &map)));
        std::memcpy(stats.raw.data(), map.pData, sizeof(stats.raw));
        context->Unmap(readback.Get(), 0);
        REQUIRE(stats.Tested() == roots.size());
        CHECK(stats.Visible() + stats.ActiveCellCulled() == roots.size());
        return stats.Visible();
    };
    CHECK(visible(0.) == 4);
    CHECK(visible(.2) == 4);
    CHECK(visible(1.1999) == 3); // last frame of the fade: 5500 culled, 8800/10800/10800 past fadeEnd
    CHECK(visible(1.3) == 3);    // loaded mask owns the cell: 5500 stays culled inside start=6144
    CHECK(visible(1.4, 3000.f) == 3);
    CHECK(visible(1.45, 3000.f, 1.f, true) == 3);
    CHECK(visible(1.5, 0.f, .5f) == 0); // projected distance pulls all roots inside start=6144
    frame.parentLod = true;
    CHECK(visible(1.6) == 0);
    frame.parentLod = false;
    frame.settings.ResolveNativeGrass({6144.f, 14128.f, 0, 2}, 5);
    // LoreRim extended fade (start=6144, range=14128): mesh 0 (alpha=0.5) fadeEnd=10736 (10800 passes),
    // mesh 1 (alpha=0.125) fadeEnd=14180 (10800 is mid-ramp), 5500 stays 0% culled inside start.
    const auto loreVis = visible(1.62);
    CHECK(loreVis >= 1);
    CHECK(loreVis <= 3);
    meshes[0].alphaThreshold = .75f; // fadeEnd=8440 -> both 8800 and 10800 on mesh 0 clear fadeEnd
    CHECK(visible(1.64) >= 2);
    frame.settings.ResolveNativeGrass({7000.f, 1000.f, 1, 2}, 5);
    CHECK(visible(1.7) == 3); // 5500 inside start=7000 stays culled, 8800/10800/10800 clear fadeEnd
    meshes[1].alphaThreshold = 0.f;
    CHECK(visible(1.75) == 2); // a zero alpha reference never discards
    frame.settings.ResolveNativeGrass({45000.f, 1000.f, 0, 2}, 5);
    CHECK(visible(1.8) == 0);
    frame.settings.autoNativeGrassLimit = false;
    frame.settings.nativeGrassLimit = 512.f;
    CHECK(visible(1.9) == 4); // explicit distances below the viewer's 1024 minimum
}

TEST_CASE("Our grass stays until the game has placed its own", "[grass-handoff]") {
    GrassHandoff tracker;
    std::vector<GrassHandoff::Cell> cells{{0, 0, true, 5}, {1, 0, false, 0}};
    ActiveCellMask mask;
    auto step = [&](double now, double fade = 0.) {
        mask.Reset(0x3c);
        tracker.Update(now, cells, fade, mask);
    };
    step(0.);
    CHECK(mask.IsVisible(0, 0));
    step(.2);
    CHECK_FALSE(mask.IsVisible(0, 0));
    CHECK(mask.IsVisible(1, 0));
    CHECK(mask.IsVisible(5, 5));
    SECTION("objects first") {
        cells[1].complete = true;
        step(3.);
        CHECK(mask.IsVisible(1, 0));
        cells[1].native = 2;
        step(4.);
        cells[1].native = 6;
        step(4.09);
        step(4.15);
        CHECK(mask.IsVisible(1, 0));
        step(4.3);
        CHECK_FALSE(mask.IsVisible(1, 0));
        REQUIRE(tracker.Events().size() == 1);
        CHECK(tracker.Events()[0].complete == 3.);
        CHECK(tracker.Events()[0].native == 4.09);
    }
    SECTION("grass first") {
        cells[1].native = 3;
        step(1.);
        step(1.2);
        CHECK_FALSE(mask.IsVisible(1, 0));
        cells[1].native = 0; // never brings ours back while the cell is loaded
        step(1.3);
        CHECK_FALSE(mask.IsVisible(1, 0));
        cells.pop_back();
        step(1.4);
        CHECK(mask.IsVisible(1, 0));
    }
    SECTION("waits for the game's fade") {
        cells[1].native = 3;
        step(1., 1.8);
        step(2.5, 1.8);
        CHECK(mask.IsVisible(1, 0));
        step(3., 1.8);
        CHECK_FALSE(mask.IsVisible(1, 0));
    }
    SECTION("bare ground") {
        cells[1].complete = true;
        step(1.);
        step(1. + GrassHandoff::maxWaitSeconds - .1);
        CHECK(mask.IsVisible(1, 0));
        step(1. + GrassHandoff::maxWaitSeconds);
        CHECK_FALSE(mask.IsVisible(1, 0));
    }
}

TEST_CASE("Our grass thins out once the game has its own", "[grass-handoff]") {
    GrassHandoff tracker;
    tracker.fadeOutSeconds = 1.;
    std::vector<GrassHandoff::Cell> cells{{0, 0, true, 5}, {1, 0, true, 0}};
    ActiveCellMask mask;
    auto step = [&](double now) {
        mask.Reset(0x3c);
        tracker.Update(now, cells, 0., mask);
    };
    step(0.);
    CHECK(tracker.Leaving().empty());
    step(1.);
    REQUIRE(tracker.Leaving().size() == 1);
    CHECK(tracker.Leaving()[0].cell == unsigned(ActiveCellMask::BitIndex(0, 0)));
    CHECK(tracker.Leaving()[0].keep == 1.f);
    CHECK(mask.IsVisible(0, 0));
    cells[1].native = 4;
    step(1.4);
    const float first = tracker.Leaving()[0].keep;
    CHECK(first < 1.f);
    step(1.6);
    // Each cell keeps its own clock.
    REQUIRE(tracker.Leaving().size() == 2);
    CHECK(tracker.Leaving()[0].keep < first);
    CHECK(tracker.Leaving()[1].keep == 1.f);
    step(2.1);
    REQUIRE(tracker.Leaving().size() == 1);
    CHECK_FALSE(mask.IsVisible(0, 0));
    CHECK(mask.IsVisible(1, 0));
    step(3.);
    CHECK(tracker.Leaving().empty());
    CHECK_FALSE(mask.IsVisible(1, 0));
}

TEST_CASE("A mixed first grass update does not depend on grid order", "[grass-handoff]") {
    for (bool reverse : {false, true}) {
        GrassHandoff tracker;
        tracker.fadeOutSeconds = 1.;
        ActiveCellMask mask;
        std::array cells{GrassHandoff::Cell{0, 0, true, 0}, GrassHandoff::Cell{1, 0, true, 3}};
        if (reverse) std::swap(cells[0], cells[1]);
        auto step = [&](double now) {
            mask.Reset(0x3c);
            tracker.Update(now, cells, 0., mask);
        };
        step(0.);
        CHECK(tracker.Events().empty());
        CHECK(tracker.Leaving().empty());
        step(.2);
        step(1.3);
        CHECK(mask.IsVisible(0, 0));
        CHECK_FALSE(mask.IsVisible(1, 0));
        step(GrassHandoff::maxWaitSeconds);
        REQUIRE(tracker.Events().size() == 1);
        CHECK(tracker.Events()[0].x == 0);
        step(GrassHandoff::maxWaitSeconds + 1.);
        CHECK_FALSE(mask.IsVisible(0, 0));
    }
}

TEST_CASE("Without native grass ours follows the objects", "[grass-handoff]") {
    GrassHandoff tracker;
    ActiveCellMask mask;
    mask.Reset(0x3c);
    const std::array cells{GrassHandoff::Cell{0, 0, true, 0}, GrassHandoff::Cell{1, 0, false, 0}};
    tracker.Update(0., cells, 0., mask);
    CHECK_FALSE(mask.IsVisible(0, 0));
    CHECK(mask.IsVisible(1, 0));
}

TEST_CASE("A live Dragonsreach proxy hides every replaced piece until it detaches", "[object-handoff][city-handoff]") {
    constexpr std::uint32_t proxy = 0x5d2be;
    constexpr std::array pieces{0x56abfu, 0x56ac0u, 0x56ac2u, 0x8fc42u};
    std::array<snan::viewer::SceneInstance, 5> scene{};
    for (size_t i = 0; i < pieces.size(); ++i) scene[i].formId = pieces[i];
    scene.back().formId = 0x5d2bf; // The tower base stays in Tamriel.
    const auto report =
        "City buildings: 1 of 2 proxies replaced with 4 detailed placements\n"
        "0005D2BE meshes\\castle lod.nif replaced 00056AC0 hall.nif 00056ABF entrance.nif "
        "00056AC2 wood tower.nif 0008FC42 top.nif\r\n"
        "0005D2C0 porch.nif retained (changed dependency)\n"
        "0005D2C1 anchor.nif supplemented 0005D2BF tower.nif\n"
        "0005D2C2 broken.nif replaced 0005D2BF tower.nif BAD\n"
        "0005D2C3 stale.nif replaced 00001234 missing.nif\n"
        "0005D2BF kept.nif replaced 00056AC0 hall.nif\n";
    std::istringstream input(report);
    const auto bindings = BindSpins(0x3c, scene, {}, &input);
    REQUIRE(bindings.replacements.size() == pieces.size());
    CHECK(bindings.originals.empty());
    SpinHandoff handoff;
    bool visible = false;
    const auto live = [&](const SpinReplacement& pair) { return visible && pair.cityBuilding && pair.live == proxy; };
    CHECK(handoff.Hidden({}, bindings.replacements, live).empty());
    visible = true;
    CHECK(std::ranges::equal(handoff.Hidden({}, bindings.replacements, live), pieces));
    const std::array native{pieces[0], proxy};
    CHECK(std::ranges::equal(handoff.Hidden(native, bindings.replacements, live),
                             std::array{pieces[0], pieces[1], pieces[2], proxy, pieces[3]}));
    visible = false;
    CHECK(std::ranges::equal(handoff.Hidden(native, bindings.replacements, live), native));
    std::istringstream otherWorld(report);
    CHECK(BindSpins(0x1a26f, scene, {}, &otherWorld).replacements.empty());
    CHECK(BindSpins(0x3c, scene, {}).replacements.empty());
}

TEST_CASE("DynDOLOD windmill fans hand off only while their replacement is live", "[object-handoff][spin-handoff]") {
    using snan::viewer::MakeSkyrimRefTransform;
    using snan::viewer::SceneInstance;
    // Tamriel Pelagia and Battle-Born. DynDOLOD.esm replaces these temporary
    // REFRs with buried XMarkers. The ESP's new FullLOD refs retain their poses
    // (including Pelagia's .81 scale), with slightly rounded angles.
    constexpr std::uint32_t tamriel = 0x3c, pelagia = 0x96272, battleBorn = 0xc8e6b;
    constexpr std::uint32_t livePelagia = 0xae0e6147, liveBattleBorn = 0xae0e5da9;
    const float p[]{19353.375f, -18577.371f, -3727.9143f}, b[]{33187.56f, -7081.2446f, -3632.9368f};
    const auto pose = [](const float* position, float angle, float scale) {
        const float rotation[]{0.f, 0.f, angle};
        return MakeSkyrimRefTransform(position, rotation, scale);
    };
    SceneInstance fan, other, tower;
    fan.formId = pelagia;
    fan.world = pose(p, 4.35058975f, .81f);
    fan.spin.omega = 1.f;
    other.formId = battleBorn;
    other.world = pose(b, 2.41318703f, 1.f);
    other.spin.omega = -.3f;
    tower.formId = 0x5ca6c;
    tower.world = fan.world; // Even a static sharing the origin must not be matched.
    const std::array cooked{other, fan, tower, fan}; // includes a split animated placement
    const std::array proxies{DynamicLodPlacement{tamriel, liveBattleBorn, pose(b, 2.41318631f, 1.f)},
                             DynamicLodPlacement{tamriel, livePelagia, pose(p, 4.35058928f, .81f)}};
    const auto bound = BindSpins(tamriel, cooked, proxies).replacements;
    REQUIRE(bound.size() == 2);
    CHECK(bound[0].cooked == pelagia);
    CHECK(bound[0].live == livePelagia);
    CHECK(bound[1].cooked == battleBorn);
    CHECK(bound[1].live == liveBattleBorn);

    SpinHandoff handoff;
    const std::array native{tower.formId, 0xf0000u};
    const auto one = handoff.Hidden(native, bound, [](auto pair) { return !pair.cityBuilding && pair.live == livePelagia; });
    CHECK(std::ranges::equal(one, std::array{tower.formId, pelagia, 0xf0000u}));
    // A city using the parent dataset has no ordinary live-reference scan.
    const auto both = handoff.Hidden({}, bound, [](auto) { return true; });
    CHECK(std::ranges::equal(both, std::array{pelagia, battleBorn}));
    const auto distant = handoff.Hidden(native, bound, [](auto) { return false; });
    CHECK(std::ranges::equal(distant, native));
    CHECK(handoff.Hidden({}, bound, [](auto) { return false; }).empty());
    const std::array alreadyHidden{pelagia, battleBorn};
    CHECK(std::ranges::equal(handoff.Hidden(alreadyHidden, bound, [](auto) { return true; }), alreadyHidden));

    CHECK(BindSpins(0x1a26f, cooked, proxies).replacements.empty());
    const auto vanilla = BindSpins(tamriel, cooked, {});
    CHECK(vanilla.replacements.empty());
    CHECK(vanilla.Spinning(pelagia));
    CHECK(vanilla.Spinning(battleBorn));
    CHECK_FALSE(vanilla.Spinning(tower.formId));
    CHECK(vanilla.originals.size() == 2);
    auto regenerated = proxies;
    regenerated[0].form = 0xac0c957d;
    regenerated[1].form = 0xac0c98ea;
    const auto rebound = BindSpins(tamriel, cooked, regenerated).replacements;
    REQUIRE(rebound.size() == 2);
    CHECK(rebound[0].live == regenerated[1].form);
    CHECK(rebound[1].live == regenerated[0].form);
    auto unrelated = proxies;
    unrelated[0].transform._43 += 1.f;
    unrelated[1].transform = pose(p, 4.f, .81f);
    CHECK(BindSpins(tamriel, cooked, unrelated).replacements.empty());
    auto ambiguous = cooked;
    ambiguous[3].formId = 0x1234;
    CHECK(BindSpins(tamriel, ambiguous, proxies).replacements.size() == 1);
}

TEST_CASE("HasVisibleScenePath rejects detached buffered-cell subtrees while accepting live scene roots",
          "[object-handoff][scene-path]") {
    struct FakeNode {
        const FakeNode* parent{};
        bool culled{};
    };
    const auto culled = [](const FakeNode& n) { return n.culled; };

    FakeNode worldRoot{};
    FakeNode shadowScene{};
    FakeNode skyCellNode{&worldRoot, false};
    FakeNode attachedCellNode{&worldRoot, false};
    FakeNode attachedRef{&attachedCellNode, false};
    FakeNode skyRef{&skyCellNode, false};
    FakeNode shadowBranch{&shadowScene, false};
    FakeNode shadowRef{&shadowBranch, false};

    // Attached to WorldRootNode or shadowSceneNode[0]: live visible native 3D.
    CHECK(HasVisibleScenePath(&attachedRef, &shadowScene, &worldRoot, culled));
    CHECK(HasVisibleScenePath(&skyRef, &shadowScene, &worldRoot, culled));
    CHECK(HasVisibleScenePath(&shadowRef, &shadowScene, &worldRoot, culled));

    // Detached Exterior Cell Buffer subtree (cellState 4): non-null parent chain, unculled,
    // but root is an orphan cell container rather than WorldRootNode or shadowSceneNode[0].
    // Reproduces detached FullLOD static structures missing an upper piece while adjacent pieces render.
    FakeNode detachedCellRoot{nullptr, false};
    FakeNode detachedCellStaticGroup{&detachedCellRoot, false};
    FakeNode detachedFullLodShaft{&detachedCellStaticGroup, false};
    CHECK_FALSE(HasVisibleScenePath(&detachedFullLodShaft, &shadowScene, &worldRoot, culled));

    // Culled leaf, culled ancestor, null node, orphan leaf, or missing scene roots must all fail closed.
    FakeNode culledLeaf{&attachedCellNode, true};
    CHECK_FALSE(HasVisibleScenePath(&culledLeaf, &shadowScene, &worldRoot, culled));
    attachedCellNode.culled = true;
    CHECK_FALSE(HasVisibleScenePath(&attachedRef, &shadowScene, &worldRoot, culled));
    attachedCellNode.culled = false;
    worldRoot.culled = true;
    CHECK_FALSE(HasVisibleScenePath(&attachedRef, &shadowScene, &worldRoot, culled));
    worldRoot.culled = false;

    FakeNode orphanLeaf{nullptr, false};
    CHECK_FALSE(HasVisibleScenePath(&orphanLeaf, &shadowScene, &worldRoot, culled));
    const FakeNode* noRoot = nullptr;
    CHECK_FALSE(HasVisibleScenePath(noRoot, &shadowScene, &worldRoot, culled));
    CHECK_FALSE(HasVisibleScenePath(&attachedRef, noRoot, noRoot, culled));

    // Cycle or depth > 128 terminates safely and returns false.
    FakeNode cycA{}, cycB{&cycA, false};
    cycA.parent = &cycB;
    CHECK_FALSE(HasVisibleScenePath(&cycA, &shadowScene, &worldRoot, culled));
}

TEST_CASE("SettingsPanel layout metrics preserve pinned header, tabs, and footer across normal and scaled displays",
          "[panel-layout]") {
    for (float height : {720.f, 1080.f, 1440.f, 2160.f}) {
        const auto m = SettingsPanel::ComputeLayoutMetrics(height);
        CHECK(m.uiScale >= 0.8f);
        CHECK(m.uiScale <= 3.0f);
        CHECK(std::abs(m.topY - height * 0.06f) < 0.01f);
        CHECK(std::abs(m.panelWidth - 520.f * m.uiScale) < 0.01f);
        CHECK(std::abs(m.maxWindowHeight - height * 0.88f) < 0.01f);
        // Top-anchored window must always leave both top and bottom screen margin (never clip Undo/Close).
        CHECK(m.topY + m.maxWindowHeight <= height * 0.941f);
        CHECK(m.maxBodyHeight >= 160.f * m.uiScale);
        CHECK(m.maxBodyHeight + 240.f * m.uiScale <= m.maxWindowHeight + 0.01f);
        // Dynamic body budget shrinks cleanly for a tall 4-line wrapped CS status/error message so the footer stays pinned.
        const float tallHeaderY = 260.f * m.uiScale;
        const float footerReserve = 77.f * m.uiScale;
        const float dynamicBodyH = SettingsPanel::ComputeMaxBodyHeight(m.maxWindowHeight, m.uiScale, tallHeaderY, footerReserve);
        CHECK(dynamicBodyH >= 80.f * m.uiScale);
        CHECK(tallHeaderY + dynamicBodyH + footerReserve <= m.maxWindowHeight + 0.01f);
    }
    // 1440p (uiScale = 1.333) and 1080p (uiScale = 1.0) leave ample scrollable body room while capping total height.
    const auto hd = SettingsPanel::ComputeLayoutMetrics(1080.f);
    CHECK(std::abs(hd.uiScale - 1.0f) < 0.001f);
    CHECK(std::abs(hd.maxBodyHeight - 710.4f) < 0.05f);
    const auto qhd = SettingsPanel::ComputeLayoutMetrics(1440.f);
    CHECK(std::abs(qhd.uiScale - (1440.f / 1080.f)) < 0.001f);
    CHECK(qhd.maxBodyHeight > 940.f);
    CHECK(std::abs(qhd.maxWindowHeight - 1267.2f) < 0.05f);
}

TEST_CASE("SettingsPanel ImGui layout pins footer under wrapped status text and supports keyboard nav across scrolled tabs",
          "[panel-layout]") {
    const std::string longStatus =
        "You see the game's own distance. Community Shaders deferred hook reported an unavailable shader stage after "
        "compiling distant terrain lighting: error X3004 undeclared identifier in AmbientCompositeCS.hlsl while "
        "checking ReplaceAmbient compatibility across installed presets.";

    struct FrameObs {
        float winPosY{};
        float winHeight{};
        float outerScrollMaxY{};
        float childScrollY{};
        float childScrollMaxY{};
        float undoRectMaxY{};
        bool undoFocused{};
        bool undoTriggered{};
        bool pictureTabFocused{};
        bool buildTabSelected{};
    };

    const auto runLayoutCheck = [&](float displayW, float displayH, bool runNavSequence) {
        ImGuiContext* ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(ctx);
        auto& io = ImGui::GetIO();
        io.IniFilename = io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.DisplaySize = {displayW, displayH};
        io.DeltaTime = 1.f / 60.f;

        const auto layout = SettingsPanel::ComputeLayoutMetrics(displayH);
        ImFontConfig fontCfg;
        fontCfg.SizePixels = 16.f * layout.uiScale;
        io.Fonts->AddFontDefault(&fontCfg);
        unsigned char* pixels = nullptr;
        int texW = 0, texH = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &texW, &texH);

        auto& style = ImGui::GetStyle();
        style = {};
        ImGui::StyleColorsDark();
        style.WindowPadding = {18, 16};
        style.FramePadding = {10, 5};
        style.ItemSpacing = {10, 8};
        style.WindowBorderSize = 1;
        style.ScrollbarSize = 14;
        style.ScaleAllSizes(layout.uiScale);

        bool enabled = true;
        std::array<bool, 24> toggles{};
        FrameObs obs{};

        auto drawOnce = [&]() {
            ImGui::NewFrame();
            ImGui::SetNextWindowPos({displayW * .5f, layout.topY}, ImGuiCond_Appearing, {.5f, 0.f});
            ImGui::SetNextWindowSizeConstraints({layout.panelWidth, 0.f}, {layout.panelWidth, layout.maxWindowHeight});
            const bool prevUndo = obs.undoTriggered;
            obs = {};
            obs.undoTriggered = prevUndo;
            if (ImGui::Begin("SkyrimNanite", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse)) {
                const auto& st = ImGui::GetStyle();
                const float footerReserve = st.ItemSpacing.y * 3.f + ImGui::GetFrameHeight() + st.WindowPadding.y + 8.f * layout.uiScale;
                ImGui::Checkbox("Draw the new distance", &enabled);
                ImGui::PushTextWrapPos(0);
                ImGui::TextDisabled("%s", longStatus.c_str());
                ImGui::PopTextWrapPos();
                ImGui::Spacing();
                if (ImGui::BeginTabBar("##SkyrimNaniteTabs")) {
                    const bool picOpen = ImGui::BeginTabItem("Picture");
                    obs.pictureTabFocused = ImGui::IsItemFocused();
                    if (picOpen) {
                        const float maxBody = SettingsPanel::ComputeMaxBodyHeight(
                            layout.maxWindowHeight, layout.uiScale, ImGui::GetCursorPosY(), footerReserve);
                        ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, {FLT_MAX, maxBody});
                        if (ImGui::BeginChild("##TabPicture", {0.f, 0.f}, ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NavFlattened)) {
                            for (std::size_t i = 0; i < toggles.size(); ++i) {
                                const auto label = std::format("Option {}", i);
                                ImGui::Checkbox(label.c_str(), &toggles[i]);
                            }
                            obs.childScrollY = ImGui::GetScrollY();
                            obs.childScrollMaxY = ImGui::GetScrollMaxY();
                        }
                        ImGui::EndChild();
                        ImGui::EndTabItem();
                    }
                    if (ImGui::BeginTabItem("Build & Cache")) {
                        obs.buildTabSelected = true;
                        const float maxBody = SettingsPanel::ComputeMaxBodyHeight(
                            layout.maxWindowHeight, layout.uiScale, ImGui::GetCursorPosY(), footerReserve);
                        ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, {FLT_MAX, maxBody});
                        if (ImGui::BeginChild("##TabBuild", {0.f, 0.f}, ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NavFlattened)) {
                            ImGui::Button("Rebuild at the next launch");
                        }
                        ImGui::EndChild();
                        ImGui::EndTabItem();
                    }
                    ImGui::EndTabBar();
                }
                ImGui::Separator();
                if (ImGui::Button("Undo my changes")) obs.undoTriggered = true;
                obs.undoFocused = ImGui::IsItemFocused();
                obs.undoRectMaxY = ImGui::GetItemRectMax().y;
                ImGui::SameLine();
                ImGui::Button("Close");
                obs.winPosY = ImGui::GetWindowPos().y;
                obs.winHeight = ImGui::GetWindowHeight();
                obs.outerScrollMaxY = ImGui::GetScrollMaxY();
            }
            ImGui::End();
            ImGui::Render();
        };

        auto stepFrame = [&](ImGuiKey tapKey) {
            obs.undoTriggered = false;
            if (tapKey != ImGuiKey_None) io.AddKeyEvent(tapKey, true);
            drawOnce();
            if (tapKey != ImGuiKey_None) {
                io.AddKeyEvent(tapKey, false);
                drawOnce();
            }
        };

        // Stabilize auto-resize over 4 frames.
        for (int f = 0; f < 4; ++f) stepFrame(ImGuiKey_None);
        INFO("display=" << displayW << "x" << displayH << " winH=" << obs.winHeight
                        << " maxWinH=" << layout.maxWindowHeight << " outerScrollMax=" << obs.outerScrollMaxY
                        << " childScrollMax=" << obs.childScrollMaxY << " undoMaxY=" << obs.undoRectMaxY);
        CHECK(obs.winHeight <= layout.maxWindowHeight + 1.f);
        CHECK(obs.outerScrollMaxY == 0.f);
        CHECK(obs.childScrollMaxY > 0.f);
        CHECK(obs.undoRectMaxY <= obs.winPosY + layout.maxWindowHeight + 0.5f);

        if (runNavSequence) {
            bool sawScrolledChild = false;
            bool reachedUndo = false;
            for (int step = 0; step < 40; ++step) {
                stepFrame(ImGuiKey_DownArrow);
                if (obs.childScrollY > 0.f) sawScrolledChild = true;
                if (obs.undoFocused) {
                    reachedUndo = true;
                    break;
                }
            }
            CHECK(sawScrolledChild);
            CHECK(reachedUndo);

            // Activate Undo from keyboard focus.
            stepFrame(ImGuiKey_Space);
            CHECK(obs.undoTriggered);

            // Navigate back UP out of the scrolled child to the tab header bar.
            bool returnedToPictureTab = false;
            for (int step = 0; step < 40; ++step) {
                stepFrame(ImGuiKey_UpArrow);
                if (obs.pictureTabFocused) {
                    returnedToPictureTab = true;
                    break;
                }
            }
            CHECK(returnedToPictureTab);

            // Switch to Build & Cache tab via RightArrow + Space from the tab header.
            stepFrame(ImGuiKey_RightArrow);
            stepFrame(ImGuiKey_Space);
            CHECK(obs.buildTabSelected);
        }

        ImGui::DestroyContext(ctx);
    };

    runLayoutCheck(1280.f, 720.f, true);
    runLayoutCheck(1920.f, 1080.f, true);
    runLayoutCheck(2560.f, 1440.f, false);
    runLayoutCheck(3840.f, 2160.f, false);
}

TEST_CASE("Object handoff follows each eligible REFR including split geometry", "[object-handoff]") {
    using State = ObjectHandoff::State;
    using Piece = ObjectHandoff::Piece;
    ObjectHandoff tracker;
    ActiveCellMask cells;
    cells.Reset(0x3c);
    cells.Exclude(0, 0);
    constexpr unsigned cell = 128 * 256 + 127;
    const std::array rows{Piece{cell, 11, 3}, Piece{cell, 11, 33}, Piece{cell, 12, 7}, Piece{cell, 13, 8}};
    auto candidates = [&](unsigned key) {
        CHECK(key == cell);
        return std::span(rows);
    };
    auto late = State::Waiting;
    auto probe = [&](unsigned form, unsigned key) {
        CHECK(key == cell);
        return form == 11 ? late : form == 12 ? State::Ready : State::Ignore;
    };
    const std::array partial{cell};
    CHECK(tracker.Update(1, 0., cells, {}, candidates, probe).probes == 0);
    const auto early = tracker.Update(2, .02, cells, partial, candidates, probe);
    CHECK(early.probes == 3);
    CHECK(early.early == 1);
    REQUIRE(tracker.Exceptions().size() == 1);
    CHECK(tracker.Exceptions()[0].form == 12);
    cells.Exclude(-1, 0);
    const auto joined = tracker.Update(3, .04, cells, {}, candidates, probe);
    CHECK(joined.joined == 1);
    CHECK(joined.probes == 3);
    CHECK(joined.held == 1);
    REQUIRE(tracker.Exceptions().size() == 2);
    CHECK(tracker.Exceptions()[0].instance == 3);
    CHECK(tracker.Exceptions()[1].instance == 33);
    CHECK(tracker.Update(4, .07, cells, {}, candidates, probe).probes == 1);
    late = State::Ready;
    CHECK(tracker.Update(5, .10, cells, {}, candidates, probe).released == 1);
    CHECK(tracker.Exceptions().empty());
    late = State::Waiting;
    CHECK(tracker.Update(6, .12, cells, {}, candidates, probe).probes == 0);
    CHECK(tracker.Exceptions().empty());
}

TEST_CASE("Ready objects blend out together before the game's copy stands alone", "[object-handoff]") {
    using State = ObjectHandoff::State;
    using Piece = ObjectHandoff::Piece;
    ObjectHandoff tracker;
    tracker.dissolveSeconds = .6;
    ActiveCellMask cells;
    cells.Reset(0x3c);
    cells.Exclude(0, 0);
    constexpr unsigned cell = 128 * 256 + 129;
    const std::array rows{Piece{cell, 11, 3}, Piece{cell, 12, 7}, Piece{cell, 13, 8}};
    std::array states{State::Fading, State::Fading, State::Ready};
    const std::array partial{cell};
    const std::array<std::uint32_t, 1> native{13};
    unsigned frame = 0;
    bool joined = false;
    auto run = [&](double now) {
        return tracker.Update(++frame, now, cells, joined ? std::span<const unsigned>{} : std::span<const unsigned>(partial),
                              [&](unsigned) { return std::span(rows); }, [&](unsigned form, unsigned) { return states[form - 11]; }, native);
    };
    run(0.);
    run(.01);
    // Already on screen as a large reference: ours was hidden, so there is nothing to blend.
    REQUIRE(tracker.Exceptions().size() == 1);
    CHECK(tracker.Exceptions()[0].form == 13);
    states[0] = states[1] = State::Ready;
    double now = .02;
    float last = 1.f;
    unsigned blended = 0;
    for (; now < 1.2; now += .02) {
        if (now > .5 && !joined) {
            cells.Exclude(1, 0); // The cell completes in the middle of the fade.
            joined = true;
        }
        run(now);
        if (tracker.Dissolving().empty()) continue;
        CHECK(tracker.Dissolving().size() == 2);
        CHECK(tracker.DissolveWeight() <= last);
        CHECK(last - tracker.DissolveWeight() < .06f);
        last = tracker.DissolveWeight();
        ++blended;
        // Ours must stay visible: no exception while the cell is ours, one each once it is the game's.
        const auto ours = std::ranges::count_if(tracker.Exceptions(), [](auto& p) { return p.form != 13; });
        CHECK(ours == (joined ? 2 : 0));
    }
    CHECK(blended >= 28);
    CHECK(last < .01f);
    CHECK(tracker.Exceptions().empty());
    CHECK(tracker.Dissolving().empty());
    for (int i = 0; i < 5; ++i) run(now += .02);
    CHECK(tracker.Exceptions().empty());
}

TEST_CASE("Nothing blends out twice after a break", "[object-handoff]") {
    ObjectHandoff tracker;
    tracker.dissolveSeconds = .6;
    ActiveCellMask cells;
    cells.Reset(0x3c);
    cells.Exclude(0, 0);
    const std::array partial{128u * 256u + 129u};
    const std::array rows{ObjectHandoff::Piece{partial[0], 7, 55}};
    auto run = [&](unsigned frame, double now) {
        tracker.Update(frame, now, cells, partial, [&](auto) { return std::span(rows); },
                       [](auto, auto) { return ObjectHandoff::State::Ready; });
    };
    run(1, 0.);
    for (unsigned i = 2; i < 6; ++i) {
        run(i, i * .02);
        CHECK(tracker.Exceptions().size() == 1);
        CHECK(tracker.Dissolving().empty());
    }
}

TEST_CASE("Object probes have a per-frame budget and never split a reference", "[object-handoff]") {
    using State = ObjectHandoff::State;
    ObjectHandoff tracker;
    ActiveCellMask cells;
    cells.Reset(0x3c);
    cells.Exclude(0, 0);
    constexpr unsigned cell = 128 * 256 + 129;
    constexpr auto limit = ObjectHandoff::maxProbes;
    std::vector<ObjectHandoff::Piece> rows;
    for (unsigned i = 0; i <= limit; ++i) {
        rows.push_back({cell, i + 1, 2 * i});
        rows.push_back({cell, i + 1, 2 * i + 1});
    }
    unsigned calls = 0;
    auto candidates = [&](unsigned) { return std::span(rows); };
    auto probe = [&](unsigned, unsigned) { ++calls; return State::Waiting; };
    tracker.Update(1, .01, cells, {}, candidates, probe);
    cells.Exclude(1, 0);
    const auto started = tracker.Update(2, .02, cells, {}, candidates, probe);
    CHECK(started.held == limit);
    CHECK(started.skipped == 2);
    CHECK(calls == limit);
    REQUIRE(tracker.Exceptions().size() == 2 * limit);
    CHECK(tracker.Exceptions().back().instance == 2 * limit - 1);
    tracker.Update(2, .02, cells, {}, candidates, probe);
    CHECK(calls == limit);
    CHECK(tracker.Exceptions().size() == 2 * limit);
    CHECK(tracker.Update(3, .03, cells, {}, candidates, probe).probes == limit);
    CHECK(calls == 2 * limit);
    CHECK(tracker.Exceptions().size() == 2 * limit);
}

TEST_CASE("Object handoff follows diagonal steps of a large loaded grid", "[object-handoff]") {
    using State = ObjectHandoff::State;
    using Piece = ObjectHandoff::Piece;
    const auto grid = [](int size, int x, int y) {
        ActiveCellMask cells;
        cells.Reset(0x3c, 0, 0, unsigned(size));
        cells.ExcludeGrid(x, y, unsigned(size));
        return cells;
    };
    // As many objects in each new cell as a cell of the default grid may have.
    constexpr unsigned perCell = ObjectHandoff::maxProbes / 9;
    std::vector<Piece> rows;
    const auto candidates = [&](std::uint32_t cell) {
        rows.clear();
        for (unsigned i = 0; i < perCell; ++i) rows.push_back({cell, cell * perCell + i + 1, i});
        return std::span<const Piece>(rows);
    };
    const auto waiting = [](auto, auto) { return State::Waiting; };
    for (const int size : {5, 7, 9, 11}) {
        CAPTURE(size);
        const unsigned edge = unsigned(2 * size - 1);
        ObjectHandoff tracker;
        tracker.Update(1, .01, grid(size, 0, 0), {}, candidates, waiting);
        const auto step = tracker.Update(2, .02, grid(size, 1, 1), {}, candidates, waiting);
        CHECK(step.joined == edge);
        CHECK(step.held == edge * perCell);
        CHECK(step.skipped == 0);
        CHECK(tracker.Update(3, .03, grid(size, 2, 1), {}, candidates, waiting).joined == unsigned(size));
        // Travel to another place still starts over.
        CHECK(tracker.Update(4, .04, grid(size, 40, 0), {}, candidates, waiting).probes == 0);
        CHECK(tracker.Exceptions().empty());
        tracker.Update(5, .05, grid(size, 40, 0), {}, candidates, waiting);
        CHECK(tracker.Update(6, .06, grid(size, 43, 3), {}, candidates, waiting).joined == 0);
    }
    // The default grid keeps its limits.
    CHECK(ObjectHandoff::ProbeBudget(grid(5, 0, 0)) == ObjectHandoff::maxProbes);
    CHECK(ObjectHandoff::ProbeBudget(ActiveCellMask{}) == ObjectHandoff::maxProbes);
    CHECK(2 * ObjectHandoff::EdgeCells(ActiveCellMask{}) == 18);
}

TEST_CASE("Only the game's own distant objects count as LOD draws", "[object-handoff][lod-filter]") {
    struct Node {
        const Node* parent{};
        bool reference{};
    };
    const Node scene, objects{&scene}, trees{&scene}, land{&scene}, cellNode{&scene};
    const auto kind = [&](const Node& shape, bool lodMaterial) {
        return ClassifyLodDraw(&shape, lodMaterial, &objects, &trees, &land, [](const Node& n) { return n.reference; });
    };
    // A full model with a LOD material, as the aqueduct of Northern Scenery. The owner is on its root.
    const Node model{&cellNode, true}, part{&model}, shape{&part};
    CHECK(kind(shape, true) == LodDraw::None);
    CHECK(kind(shape, false) == LodDraw::None);
    CHECK(kind(Node{&cellNode, true}, true) == LodDraw::None); // A model of one shape

    const Node block{&objects}, lodShape{&block}, treeBlock{&trees}, treeShape{&treeBlock}, landBlock{&land}, landShape{&landBlock};
    for (const bool lodMaterial : {false, true}) {
        CAPTURE(lodMaterial);
        CHECK(kind(lodShape, lodMaterial) == LodDraw::Objects);
        CHECK(kind(treeShape, lodMaterial) == (lodMaterial ? LodDraw::Objects : LodDraw::Trees));
        CHECK(kind(landShape, lodMaterial) == (lodMaterial ? LodDraw::Objects : LodDraw::None));
    }
    // Not attached anywhere yet: only the material can tell.
    const Node loose;
    CHECK(kind(loose, true) == LodDraw::Objects);
    CHECK(kind(loose, false) == LodDraw::None);
    CHECK(ClassifyLodDraw<Node>(nullptr, true, nullptr, nullptr, nullptr, [](const Node&) { return true; }) == LodDraw::Objects);
    CHECK(ClassifyLodDraw<Node>(&shape, true, nullptr, nullptr, nullptr, [](const Node& n) { return n.reference; }) == LodDraw::None);
    // Deep models still find their owner.
    std::vector<Node> chain(60);
    chain[0] = {&model};
    for (std::size_t i = 1; i < chain.size(); ++i) chain[i] = {&chain[i - 1]};
    CHECK(kind(chain.back(), true) == LodDraw::None);
}

TEST_CASE("Object holds end on cancellation, timeout or discontinuity", "[object-handoff]") {
    using State = ObjectHandoff::State;
    ObjectHandoff tracker;
    ActiveCellMask cells;
    cells.Reset(0x3c);
    cells.Exclude(0, 0);
    const auto before = cells;
    const std::array rows{ObjectHandoff::Piece{128 * 256 + 129, 7, 55}};
    State state = State::Waiting;
    auto step = [&](unsigned frame, double now) {
        return tracker.Update(frame, now, cells, {}, [&](auto) { return std::span(rows); },
                              [&](auto, auto) { return state; });
    };
    step(1, 0.);
    cells.Exclude(1, 0);
    REQUIRE(step(2, .01).held == 1);
    SECTION("no second hold after timeout") {
        CHECK(step(3, .40).held == 1);
        CHECK(step(4, .80).held == 1);
        CHECK(step(5, 1.02).expired == 1);
        CHECK(step(6, 1.04).probes == 0);
    }
    SECTION("a fade that is not finished never leaves a gap") {
        state = State::Fading;
        CHECK(step(3, .40).held == 1);
        unsigned probes = 0;
        for (unsigned i = 4; i < 84; ++i) {
            const auto s = step(i, .40 + i * .1);
            CHECK(s.held == 1);
            CHECK(s.expired == 0);
            probes += s.probes;
        }
        CHECK(probes == 80 / ObjectHandoff::fadeProbeFrames);
        state = State::Ready;
        unsigned released = 0;
        for (unsigned i = 84; i < 92; ++i) released += step(i, .40 + i * .1).released;
        CHECK(released == 1);
        CHECK(tracker.Exceptions().empty());
    }
    SECTION("a held object is not hidden either, until the game's own is there") {
        const std::array<std::uint32_t, 3> hidden{3, 7, 9};
        state = State::Fading;
        for (unsigned i = 3; i < 20; ++i) {
            CHECK(step(i, i * .02).held == 1);
            CHECK(std::ranges::equal(tracker.WithoutHeld(hidden), std::array{3u, 9u}));
        }
        state = State::Ready;
        for (unsigned i = 20; i < 28; ++i) step(i, i * .02);
        CHECK(std::ranges::equal(tracker.WithoutHeld(hidden), hidden));
    }
    SECTION("disabled or removed") {
        state = State::Ignore;
        CHECK(step(3, .10).held == 0);
    }
    SECTION("reverse across boundary") {
        cells = before;
        CHECK(step(3, .10).probes == 0);
    }
    SECTION("world change") {
        cells.worldspaceFormId = 0x04000800;
        CHECK(step(3, .10).probes == 0);
    }
    SECTION("skipped main pass") { CHECK(step(4, .1).probes == 0); }
    SECTION("long stall") { CHECK(step(3, 2.).probes == 0); }
    SECTION("camera cut across multiple cells") {
        for (int i = 1; i <= 20; ++i) cells.Exclude(i, 1);
        CHECK(step(3, .02).probes == 0);
    }
    SECTION("feature switched off") {
        tracker.Reset();
        CHECK(step(3, .10).probes == 0);
    }
    CHECK(tracker.Exceptions().empty());
}

TEST_CASE("The handoff checks live Seasons even when the backend has no season folder",
          "[seasons][object-handoff][season-return]") {
    using Model = ObjectHandoff::Model;
    using State = ObjectHandoff::State;
    using Match = snan::viewer::CookedMatchStatus;
    SeasonTracker seasons;
    snan::viewer::CookedPlacementQuery cooked{};
    cooked.cookedBaseFormId = 0x1001;
    cooked.instanceCount = 2;
    cooked.inObjectPlacements = true;
    unsigned queries{};
    auto check = [&](Model model, unsigned liveBase, std::string_view folder = {}, bool blend = false) {
        const ObjectHandoff::PlacementPolicy policy(seasons, folder, blend);
        return policy.Check(RE::FormType::Tree, liveBase, model, false, [&] {
            ++queries;
            cooked.status = liveBase == cooked.cookedBaseFormId ? Match::Matched : Match::BaseMismatch;
            return cooked;
        }).state;
    };
    // Save metadata alone must not enable the exception or extra ready lookups.
    seasons.LoadSave("1");
    CHECK_FALSE(seasons.Detected());
    CHECK(check(Model::Ready, 0x2001) == State::Ready);
    CHECK(queries == 0);
    CHECK(check(Model::Ready, 0x2001, {}, true) == State::Hidden);
    CHECK(queries == 1);
    CHECK(check(Model::Missing, 0x2001) == State::Hidden);
    CHECK(check(Model::Missing, 0x2001, "win") == State::Waiting);
    seasons.Settings("[Settings]\nSeason Type=0");
    CHECK(seasons.Detected());
    CHECK(check(Model::Missing, 0x2001) == State::Hidden);

    // Winter without a bake. The ordinary model initially matches. The swap
    // may happen before 3D arrives, but an actual different model wins.
    seasons.Settings("");
    seasons.Check(1, 0);
    REQUIRE(seasons.Current(0) == SeasonTracker::Winter);
    CHECK(check(Model::Missing, 0x1001) == State::Waiting);
    CHECK(check(Model::Missing, 0x2001) == State::Waiting);
    CHECK(check(Model::Detached, 0x2001) == State::Hidden);
    CHECK(check(Model::Fading, 0x2001) == State::Hidden);
    CHECK(check(Model::Ready, 0x2001) == State::Hidden);
    CHECK(check(Model::Ready, 0x1001) == State::Ready);
}

TEST_CASE("Returning from winter clears partial or held pieces before the ordinary base is restored",
          "[seasons][object-handoff][season-return]") {
    using Model = ObjectHandoff::Model;
    using Match = snan::viewer::CookedMatchStatus;
    constexpr unsigned cell = 128 * 256 + 129;
    const std::array partial{cell}, large{7u};
    for (bool held : {false, true}) {
        CAPTURE(held);
        SeasonTracker seasons;
        seasons.Settings("[Settings]\nSeason Type=5");
        seasons.Check(1, 0);
        REQUIRE(seasons.Current(0) == SeasonTracker::Winter);
        ObjectHandoff tracker;
        ActiveCellMask cells;
        cells.Reset(0x3Cu);
        cells.Exclude(0, 0);
        const auto distant = cells;
        std::array pieces{ObjectHandoff::Piece{cell, 7, 55}, ObjectHandoff::Piece{cell, 7, 56}};
        std::string_view folder = "win";
        auto step = [&](unsigned frame, bool joined, unsigned liveBase, Model model) {
            cells = distant;
            if (joined) cells.Exclude(1, 0);
            const ObjectHandoff::PlacementPolicy policy(seasons, folder, false);
            auto probe = [&](unsigned, unsigned) {
                return policy.Check(RE::FormType::Tree, liveBase, model, false, [&] {
                    snan::viewer::CookedPlacementQuery q{};
                    q.cookedBaseFormId = folder.empty() ? 0x1001u : 0x2001u;
                    q.status = liveBase == q.cookedBaseFormId ? Match::Matched : Match::BaseMismatch;
                    q.inObjectPlacements = true;
                    q.instanceCount = 2;
                    return q;
                });
            };
            auto eye = [&] {
                return tracker.Update(frame, frame * .1, cells, joined ? std::span<const unsigned>{} : partial,
                                      [&](unsigned) { return std::span(pieces); }, probe, large);
            };
            const auto stats = eye();
            CHECK(eye().probes == 0);
            return stats;
        };
        step(1, false, 0x1001, Model::Missing);
        CHECK(step(2, held, 0x1001, Model::Missing).firstWait);
        CHECK(tracker.WithoutHeld(large).empty());
        CHECK(tracker.Exceptions().size() == (held ? 2u : 0u));
        // SetSeason changed the dataset. ClearLiveNativeRefs resets the
        // tracker even when the new dataset has the same worldspace ID.
        seasons.Check(2, 7);
        REQUIRE(seasons.Current(7) == SeasonTracker::Summer);
        folder = {};
        tracker.Reset();
        CHECK(tracker.Exceptions().empty());
        CHECK(tracker.WithoutHeld(large).size() == 1);
        pieces[0].instance = 81;
        pieces[1].instance = 82;
        CHECK(step(3, false, 0x2001, Model::Missing).probes == 0);
        const auto returning = step(4, false, 0x2001, Model::Missing);
        CHECK(returning.liveBase == 0x2001u);
        CHECK(returning.cookedBase == 0x1001u);
        CHECK(returning.early == 0);
        CHECK(tracker.WithoutHeld(large).empty());
        CHECK(step(5, true, 0x2001, Model::Missing).held == 1);
        CHECK(std::ranges::equal(tracker.Exceptions(), pieces));
        CHECK(step(6, true, 0x1001, Model::Missing).held == 1);
        CHECK(step(7, true, 0x1001, Model::Ready).released == 1);
        CHECK(tracker.Exceptions().empty());
    }
}

TEST_CASE("A rejected held mismatch cannot mask a waiting partial reference in the summary",
          "[object-handoff][season-return]") {
    using Model = ObjectHandoff::Model;
    SeasonTracker seasons;
    seasons.Settings("");
    const ObjectHandoff::PlacementPolicy policy(seasons, {}, false);
    ObjectHandoff tracker;
    ActiveCellMask cells;
    cells.Reset(0x3Cu);
    cells.Exclude(0, 0);
    constexpr unsigned joined = 128 * 256 + 129, loading = joined + 1;
    const std::array rows{ObjectHandoff::Piece{joined, 7, 1}, ObjectHandoff::Piece{loading, 8, 2},
                          ObjectHandoff::Piece{loading, 8, 3}};
    const std::array partial{loading};
    auto step = [&](unsigned frame, std::span<const unsigned> pending = {}) {
        return tracker.Update(frame, frame * .1, cells, pending, [&](unsigned cell) {
            const std::span<const ObjectHandoff::Piece> all(rows);
            return cell == joined ? all.first(1) : all.subspan(1);
        }, [&](unsigned form, unsigned) {
            const bool changed = form == 7 && frame > 2;
            return policy.Check(RE::FormType::Tree, 0x2000 + form, changed ? Model::Ready : Model::Missing, false, [&] {
                snan::viewer::CookedPlacementQuery cooked{};
                cooked.status = snan::viewer::CookedMatchStatus::BaseMismatch;
                cooked.cookedBaseFormId = 0x1000 + form;
                cooked.instanceCount = form == 7 ? 1 : 2;
                cooked.inObjectPlacements = true;
                return cooked;
            });
        });
    };
    step(1);
    cells.Exclude(1, 0);
    CHECK(step(2).mismatches.waiting == 1);
    const auto mixed = step(3, partial);
    CHECK(mixed.firstRef == 7);
    CHECK_FALSE(mixed.firstWait);
    CHECK(mixed.mismatches.held == 1);
    CHECK(mixed.mismatches.partial == 1);
    CHECK(mixed.mismatches.waiting == 1);
    CHECK(tracker.Exceptions().empty());
    CHECK(step(4).mismatches.waiting == 0);
}

TEST_CASE("A seasonal placement stays covered while its live base catches up at model queue time",
          "[object-handoff][pop-in][seasonal-handoff]") {
    using Form = RE::FormType;
    using State = ObjectHandoff::State;
    using Model = ObjectHandoff::Model;
    using Match = snan::viewer::CookedMatchStatus;
    constexpr unsigned cell = 128 * 256 + 129;
    const std::array rows{ObjectHandoff::Piece{cell, 7, 55}, ObjectHandoff::Piece{cell, 7, 56}};
    const std::array partial{cell}, large{7u};
    for (bool stereo : {false, true}) {
        Config cfg;
        if (stereo) cfg.RestrictToStereoSurfaces();
        REQUIRE(cfg.objectHandoff);
        for (auto base : {Form::Tree, Form::Static, Form::Activator, Form::Furniture, Form::MovableStatic}) {
            CAPTURE(stereo, static_cast<unsigned>(base));
            const bool rigid = base == Form::Static;
            ObjectHandoff tracker;
            ActiveCellMask cells;
            cells.Reset(0x3Cu);
            cells.Exclude(0, 0);
            const auto distant = cells;
            snan::viewer::CookedPlacementQuery cooked{};
            cooked.cookedBaseFormId = 0x2001;
            cooked.instanceCount = 2;
            cooked.inObjectPlacements = true;
            auto step = [&](unsigned frame, Match match, Model model, bool joined, bool showCooked) {
                CAPTURE(frame);
                cooked.status = match;
                const auto state = ObjectHandoff::Classify(base, model, cooked, rigid, true);
                if (match == Match::BaseMismatch && model == Model::Missing) CHECK(state == State::Waiting);
                if (match == Match::Matched && model == Model::Missing)
                    CHECK(state == (rigid ? State::Streaming : State::Waiting));
                cells = distant;
                if (joined) cells.Exclude(1, 0);
                auto update = [&] {
                    return tracker.Update(frame, frame * .125, cells, joined ? std::span<const unsigned>{} : partial,
                        [&](unsigned) { return std::span(rows); }, [&](unsigned, unsigned) {
                            return ObjectHandoff::ProbeResult{state, 0x1001, cooked};
                        }, large);
                };
                auto stats = update();
                const bool mismatch = match == Match::BaseMismatch;
                CHECK(stats.mismatches.partial == (mismatch && !joined ? 1u : 0u));
                CHECK(stats.mismatches.joined == (mismatch && stats.joined ? 1u : 0u));
                CHECK(stats.mismatches.held == (mismatch && joined && !stats.joined ? 1u : 0u));
                CHECK(stats.firstRef == (mismatch ? 7u : 0u));
                CHECK(stats.liveBase == (mismatch ? 0x1001u : 0u));
                CHECK(stats.cookedBase == (mismatch ? 0x2001u : 0u));
                CHECK(stats.firstWait == mismatch);
                for (unsigned eye = 0; eye < (cfg.stereo ? 2u : 1u); ++eye) {
                    if (eye) CHECK(update().probes == 0);
                    // Partial cells draw by default. Joined cells require the opposite XOR.
                    if (joined == showCooked) CHECK(std::ranges::equal(tracker.Exceptions(), rows));
                    else CHECK(tracker.Exceptions().empty());
                    CHECK(tracker.WithoutHeld(large).empty() == showCooked);
                    CHECK(tracker.Dissolving().empty());
                }
                return stats;
            };
            auto start = [&](unsigned frame) {
                tracker.Reset();
                tracker.Update(frame, frame * .125, distant, {}, [&](unsigned) { return std::span(rows); },
                               [](unsigned, unsigned) { return State::Ignore; });
            };
            start(1);
            CHECK(step(2, Match::BaseMismatch, Model::Missing, false, true).early == 0);
            step(3, Match::Matched, Model::Missing, false, true);
            step(4, Match::Matched, Model::Fading, false, true);
            CHECK(step(5, Match::Matched, Model::Ready, false, false).early == 1);
            // On a new approach the cell joins before the swap. Static fades are staggered,
            // so the next probe after frame 9 is frame 17 for form 7.
            start(4);
            step(5, Match::BaseMismatch, Model::Missing, false, true);
            CHECK(step(6, Match::BaseMismatch, Model::Missing, true, true).held == 1);
            CHECK(step(7, Match::BaseMismatch, Model::Missing, true, true).held == 1);
            CHECK(step(8, Match::Matched, Model::Missing, true, true).held == 1);
            CHECK(step(9, Match::Matched, Model::Fading, true, true).held == 1);
            const unsigned ready = ObjectHandoff::Interactive(base) ? 10 : 17;
            for (unsigned i = 10; i < ready; ++i) step(i, Match::Matched, Model::Fading, true, true);
            CHECK(step(ready, Match::Matched, Model::Ready, true, false).released == 1);
        }
    }
}

TEST_CASE("Only an unresolved seasonal base can borrow the ordinary join deadline",
          "[object-handoff][pop-in][seasonal-handoff]") {
    using Form = RE::FormType;
    using Model = ObjectHandoff::Model;
    using State = ObjectHandoff::State;
    using Match = snan::viewer::CookedMatchStatus;
    snan::viewer::CookedPlacementQuery cooked{};
    cooked.status = Match::BaseMismatch;
    cooked.cookedBaseFormId = 0x2001;
    cooked.instanceCount = 1;
    cooked.inObjectPlacements = true;
    for (auto base : {Form::Door, Form::Container, Form::StaticCollection, Form::NPC})
        CHECK(ObjectHandoff::Classify(base, Model::Missing, cooked, false, true) == State::Hidden);
    for (auto base : {Form::Tree, Form::Static, Form::Activator}) {
        CAPTURE(static_cast<unsigned>(base));
        const bool rigid = base == Form::Static;
        CHECK(ObjectHandoff::Classify(base, Model::Missing, cooked, rigid, false) == State::Hidden);
        CHECK(ObjectHandoff::Classify(base, Model::Missing, cooked, false, true) == State::Waiting);
        for (auto model : {Model::Detached, Model::Fading, Model::Ready})
            CHECK(ObjectHandoff::Classify(base, model, cooked, rigid, true) == State::Hidden);
        auto invalid = cooked;
        invalid.status = Match::TransformMismatch;
        CHECK(ObjectHandoff::Classify(base, Model::Missing, invalid, rigid, true) == State::Hidden);
        invalid = cooked;
        invalid.inObjectPlacements = false;
        CHECK(ObjectHandoff::Classify(base, Model::Missing, invalid, rigid, true) == State::Hidden);
        invalid = cooked;
        invalid.cookedBaseFormId = 0;
        CHECK(ObjectHandoff::Classify(base, Model::Missing, invalid, rigid, true) == State::Hidden);

        ObjectHandoff tracker;
        tracker.dissolveSeconds = .6;
        ActiveCellMask cells;
        cells.Reset(0x3Cu);
        cells.Exclude(0, 0);
        const auto distant = cells;
        constexpr unsigned cell = 128 * 256 + 129;
        const std::array rows{ObjectHandoff::Piece{cell, 7, 55}};
        const std::array large{7u};
        auto step = [&](unsigned frame, Model model, Match match = Match::BaseMismatch) {
            auto live = cooked;
            live.status = match;
            return tracker.Update(frame, frame * .125, cells, {}, [&](unsigned) { return std::span(rows); },
                [&](unsigned, unsigned) {
                    const auto state = ObjectHandoff::Classify(base, model, live, rigid, true);
                    return ObjectHandoff::ProbeResult{state, 0x1001, live};
                }, large);
        };
        step(1, Model::Missing);
        cells.Exclude(1, 0);
        CHECK(step(2, Model::Missing).held == 1);
        // A different native model cancels the hold without a dissolve.
        CHECK(step(3, Model::Ready).held == 0);
        CHECK(tracker.Dissolving().empty());
        CHECK(tracker.Exceptions().empty());
        // On reload, a permanent mismatch cannot renew the one-second deadline.
        cells = distant;
        step(4, Model::Missing);
        cells.Exclude(1, 0);
        for (unsigned i = 5; i < 13; ++i) CHECK(step(i, Model::Missing).held == 1);
        CHECK(step(13, Model::Missing).expired == 1);
        CHECK(step(14, Model::Missing).probes == 0);
        CHECK(tracker.Exceptions().empty());
        // A later script change must not revive an already resolved hold
        // or start a new one during the large-reference watch.
        cells = distant;
        step(15, Model::Missing);
        cells.Exclude(1, 0);
        CHECK(step(16, Model::Missing).held == 1);
        CHECK(step(17, Model::Missing, Match::Matched).held == 1);
        CHECK(step(18, Model::Missing).held == 0);
        CHECK(tracker.Exceptions().empty());
        cells = distant;
        step(19, Model::Missing);
        cells.Exclude(1, 0);
        CHECK(step(20, Model::Ready, Match::Matched).held == 0);
        const auto changed = step(21, Model::Missing);
        CHECK(changed.mismatches.held == 1);
        CHECK(changed.mismatches.waiting == 0);
        CHECK_FALSE(changed.firstWait);
        CHECK(changed.held == 0);
        CHECK(tracker.Exceptions().empty());
    }
}

TEST_CASE("Cooked non-static placements bridge delayed native 3D in partial cells",
          "[object-handoff][pop-in][partial-cell]") {
    using Form = RE::FormType;
    using State = ObjectHandoff::State;
    using Model = ObjectHandoff::Model;
    using Match = snan::viewer::CookedMatchStatus;
    for (bool stereo : {false, true}) {
        Config cfg;
        if (stereo) cfg.RestrictToStereoSurfaces();
        REQUIRE(cfg.objectHandoff);
        if (stereo) CHECK_FALSE(cfg.activeCellWhitelist);
        for (auto base : {Form::Door, Form::MovableStatic, Form::Activator, Form::Furniture, Form::Container}) {
            CAPTURE(stereo, static_cast<unsigned>(base));
            ObjectHandoff tracker;
            if (!stereo) tracker.dissolveSeconds = .6;
            ActiveCellMask cells;
            cells.Reset(0x220A764Bu);
            cells.Exclude(0, 0);
            constexpr unsigned cell = 128 * 256 + 129;
            const std::array rows{ObjectHandoff::Piece{cell, 7, 55}, ObjectHandoff::Piece{cell, 7, 56}};
            const std::array partial{cell};
            const std::array large{7u};
            snan::viewer::CookedPlacementQuery cooked{};
            cooked.status = Match::Matched;
            cooked.instanceCount = 2;
            cooked.inObjectPlacements = true;
            auto model = Model::Missing;
            auto classify = [&](unsigned, unsigned) {
                return ObjectHandoff::Classify(base, model, cooked, false);
            };
            auto step = [&](unsigned frame, std::span<const unsigned> loading = {}) {
                auto update = [&] {
                    return tracker.Update(frame, frame * .1, cells, loading,
                        [&](unsigned) { return std::span(rows); }, classify, large);
                };
                auto stats = update();
                if (cfg.stereo) CHECK(update().probes == 0);
                return stats;
            };
            step(1);
            CHECK(step(2, partial).early == 0);
            CHECK(tracker.Exceptions().empty());
            CHECK(tracker.WithoutHeld(large).empty());
            CHECK(classify(7, cell) == State::Waiting);
            CHECK(ObjectHandoff::Classify(base, model, cooked, true) == State::Waiting);
            CHECK(ObjectHandoff::Classify(Form::Static, model, cooked, false) == State::Waiting);
            CHECK(ObjectHandoff::Classify(Form::Static, model, cooked, true) == State::Streaming);
            CHECK(ObjectHandoff::Classify(Form::NPC, model, cooked, false) == State::Hidden);
            CHECK(ObjectHandoff::Classify(Form::Weapon, model, cooked, false) == State::Hidden);
            model = Model::Fading;
            CHECK(step(3, partial).early == 0);
            CHECK(tracker.Exceptions().empty());
            CHECK(tracker.WithoutHeld(large).empty());
            model = Model::Ready;
            CHECK(classify(7, cell) == State::Native);
            CHECK(step(4, partial).early == 1);
            CHECK(tracker.Exceptions().size() == 2);
            CHECK(tracker.Dissolving().empty());
            CHECK(tracker.WithoutHeld(large).size() == 1);
            model = Model::Missing;
            for (auto mismatch : {Match::BaseMismatch, Match::TransformMismatch}) {
                cooked.status = mismatch;
                CHECK(classify(7, cell) == State::Hidden);
                CHECK(ObjectHandoff::Classify(base, Model::Fading, cooked, false) == State::Hidden);
            }
            cooked.status = Match::Matched;
            cells.Exclude(1, 0);
            CHECK(step(5).held == 1);
            CHECK(tracker.Exceptions().size() == 2);
            unsigned expired{};
            for (unsigned i = 6; i <= 17; ++i) expired += step(i).expired;
            CHECK(expired == 1);
            CHECK(tracker.Exceptions().empty());
            // Reload into an ongoing fade. A ready door may start moving on
            // the very next frame, before the next staggered static probe.
            cells.Reset(0x220A764Bu);
            cells.Exclude(0, 0);
            model = Model::Fading;
            CHECK(step(18, partial).early == 0);
            cells.Exclude(1, 0);
            CHECK(step(19).held == 1);
            CHECK(tracker.Exceptions().size() == 2);
            model = Model::Ready;
            CHECK(step(20).released == 1);
            CHECK(tracker.Exceptions().empty());
            CHECK(tracker.Dissolving().empty());
        }
    }
}

TEST_CASE("A verified delayed static keeps one owner across the partial and loaded cell boundary",
          "[object-handoff][pop-in]") {
    using State = ObjectHandoff::State;
    using Match = snan::viewer::CookedMatchStatus;
    snan::viewer::CookedPlacementQuery match{};
    match.status = Match::Matched;
    match.inObjectPlacements = true;
    match.instanceCount = 2;
    REQUIRE(ObjectHandoff::PendingStatic(match) == State::Streaming);
    auto rejected = match;
    rejected.instanceCount = 0;
    CHECK(ObjectHandoff::PendingStatic(rejected) == State::Waiting);
    rejected = match;
    rejected.inObjectPlacements = false;
    CHECK(ObjectHandoff::PendingStatic(rejected) == State::Waiting);
    for (auto status : {Match::Missing, Match::AnimatedOrQuest, Match::DisabledCondition}) {
        rejected.status = status;
        CHECK(ObjectHandoff::PendingStatic(rejected) == State::Waiting);
    }
    for (auto status : {Match::BaseMismatch, Match::TransformMismatch}) {
        rejected.status = status;
        CHECK(ObjectHandoff::PendingStatic(rejected) == State::Hidden);
    }
    ObjectHandoff tracker;
    ActiveCellMask cells;
    cells.Reset(0x220A764Bu);
    cells.Exclude(0, 0);
    const auto distantCells = cells;
    constexpr unsigned cell = 128 * 256 + 129;
    const std::array rows{ObjectHandoff::Piece{cell, 7, 55}, ObjectHandoff::Piece{cell, 7, 56}};
    const std::array partial{cell};
    const std::array staleLarge{7u};
    auto state = ObjectHandoff::PendingStatic(match);
    auto step = [&](unsigned frame, std::span<const unsigned> loading = {}) {
        return tracker.Update(frame, frame * .1, cells, loading, [&](unsigned) { return std::span(rows); },
                              [&](unsigned, unsigned) { return state; }, staleLarge);
    };
    step(1);
    step(2, partial);
    CHECK(tracker.Exceptions().empty());
    CHECK(tracker.WithoutHeld(staleLarge).empty());
    SECTION("partial cell with disabled, deleted, moved or unsupported replacement") {
        state = State::Hidden;
        CHECK(step(3, partial).early == 1);
        CHECK(tracker.Exceptions().size() == 2);
        state = State::Ready;
        CHECK(step(4, partial).early == 1);
        CHECK(tracker.Exceptions().size() == 2);
    }
    SECTION("old unverified wait expires while 3D is still absent") {
        state = State::Waiting;
        cells.Exclude(1, 0);
        unsigned expired{};
        for (unsigned i = 3; i <= 15; ++i) expired += step(i).expired;
        CHECK(expired == 1);
        CHECK(tracker.Exceptions().empty());
    }
    SECTION("model arrives several seconds late and takes over both pieces at once") {
        cells.Exclude(1, 0);
        for (unsigned i = 3; i <= 35; ++i) {
            CHECK(step(i).held == 1);
            REQUIRE(tracker.Exceptions().size() == 2);
            CHECK(tracker.WithoutHeld(staleLarge).empty());
        }
        state = State::Ready;
        CHECK(step(36).released == 1);
        CHECK(tracker.Exceptions().empty());
        CHECK(tracker.WithoutHeld(staleLarge).size() == 1);
        cells = distantCells;
        CHECK(step(37).held == 0);
        cells.Exclude(1, 0);
        state = State::Streaming;
        CHECK(step(38).held == 1);
        state = State::Hidden;
        CHECK(step(39).held == 0);
        CHECK(tracker.Exceptions().empty());
    }
    SECTION("a script cancels the queued dissolve") {
        cells.Exclude(1, 0);
        tracker.dissolveSeconds = .6;
        CHECK(step(3).held == 1);
        state = State::Ready;
        CHECK(step(4).held == 1);
        state = State::Hidden;
        CHECK(step(5).held == 0);
        CHECK(tracker.Dissolving().empty());
        CHECK(tracker.Exceptions().empty());
    }
}

TEST_CASE("A large reference that fades in again is covered from the first frame of its fade", "[object-handoff]") {
    using State = ObjectHandoff::State;
    ObjectHandoff tracker;
    ActiveCellMask cells;
    cells.Reset(0x3c);
    cells.Exclude(0, 0);
    constexpr unsigned cell = 128 * 256 + 129;
    const std::array rows{ObjectHandoff::Piece{cell, 7, 55}, ObjectHandoff::Piece{cell, 8, 56}};
    const std::array<std::uint32_t, 2> native{3, 7};
    const std::array partial{cell};
    State state = State::Ready;
    auto step = [&](unsigned frame, double now, std::span<const unsigned> loading = {}) {
        return tracker.Update(frame, now, cells, loading, [&](auto) { return std::span(rows); },
                              [&](auto form, auto) { return form == 7 ? state : State::Ready; }, native);
    };
    auto hidden = [&] { return std::ranges::equal(tracker.WithoutHeld(native), native); };
    step(1, 0.);
    SECTION("the fade starts some frames after the cell joins") {
        cells.Exclude(1, 0);
        CHECK(step(2, .02).held == 0);
        CHECK(step(3, .04).probes == 1);
        CHECK(tracker.Exceptions().empty());
        CHECK(hidden());
        state = State::Fading;
        CHECK(step(4, .06).held == 1);
        REQUIRE(tracker.Exceptions().size() == 1);
        CHECK(tracker.Exceptions()[0].form == 7);
        CHECK_FALSE(hidden());
        for (unsigned i = 5; i < 100; ++i) CHECK(step(i, i * .02).held == 1);
        state = State::Ready;
        for (unsigned i = 100; i < 108; ++i) step(i, i * .02);
        CHECK(tracker.Exceptions().empty());
        CHECK(hidden());
    }
    SECTION("no fade, so it is left alone after a moment") {
        cells.Exclude(1, 0);
        for (unsigned i = 2; i < 40; ++i) CHECK(step(i, i * .02).held == 0);
        CHECK(step(40, .8).probes == 0);
        state = State::Fading;
        CHECK(step(41, .82).probes == 0);
        CHECK(hidden());
    }
    SECTION("the fade starts while its cell is still loading") {
        state = State::Fading;
        CHECK(step(2, .02, partial).early == 1);
        REQUIRE(tracker.Exceptions().size() == 1);
        CHECK(tracker.Exceptions()[0].form == 8);
        CHECK_FALSE(hidden());
        state = State::Ready;
        CHECK(step(3, .04, partial).early == 2);
        CHECK(hidden());
    }
}

TEST_CASE("Photo commands stay on the current main pass and reset on loss of the exterior", "[photo][controls]") {
    using namespace snan::skse::photo;
    Session session;
    Config cfg;
    auto step = [&](Command op, bool active = true, unsigned batches = 32, std::uint64_t ms = 2000) {
        return session.Advance(op, cfg, active, batches, ms);
    };
    CHECK(step(Command::ToggleGeometry, false) != nullptr);
    CHECK_FALSE(session.state.full);
    step(Command::ToggleNeedles, false);
    CHECK_FALSE(session.state.finer);
    step(Command::ToggleGeometry, true, 0);
    CHECK_FALSE(session.state.available);
    cfg.distantRenderScale = .5f;
    step(Command::ToggleGeometry);
    CHECK_FALSE(session.state.full);
    cfg.distantRenderScale = 1;
    step(Command::ToggleGeometry);
    CHECK(session.state.full);
    REQUIRE(step(Command::None, false) != nullptr);
    CHECK_FALSE(session.state.full);
    CHECK(std::string_view(session.state.message) == "Full geometry off");
    step(Command::ToggleGeometry);
    CHECK(session.state.message[0] == 0);
    step(Command::ToggleNeedles);
    CHECK(session.state.full);
    CHECK(session.state.finer);
    step(Command::ToggleGeometry);
    CHECK_FALSE(session.state.full);
    CHECK(session.state.finer);
    step(Command::ToggleGeometry);
    REQUIRE(step(Command::Capture) == nullptr);
    REQUIRE(session.state.busy);
    auto* record = session.BeginCapture();
    REQUIRE(record);
    CHECK_FALSE(session.BeginCapture());
    record->Set(true, "test");
    REQUIRE(step(Command::None) != nullptr);
    CHECK(session.state.saved == 1);
    CHECK_FALSE(session.state.busy);
    CHECK(step(Command::Capture) != nullptr); // rate limit
    CHECK_FALSE(session.BeginCapture());
    step(Command::Capture, true, 12, 4000);
    CHECK(session.state.busy);
    CHECK(step(Command::None, false) != nullptr); // missing callback
    CHECK_FALSE(session.BeginCapture());
    CHECK_FALSE(session.state.full);
    CHECK(session.state.saved == 1);
    cfg.benchmarkRun = 42;
    step(Command::ToggleGeometry);
    CHECK(session.state.locked);
    CHECK_FALSE(session.state.full);
    CHECK_FALSE(session.state.finer);
    cfg.benchmarkRun = 0;
    cfg.enabled = false;
    step(Command::Capture);
    CHECK_FALSE(session.BeginCapture());
    CHECK_FALSE(session.state.active);
    Publish(session.state);
    CHECK(Read().saved == 1);
    Request(Command::ToggleGeometry);
    Request(Command::Capture);
    CHECK(Consume().command == Command::ToggleGeometry);
    CHECK(Consume().command == Command::None);
    Publish({});
}

TEST_CASE("Photo handoff grows from Nanite everywhere to the full loaded grid", "[photo][controls]") {
    using namespace snan::skse::photo;
    CHECK(NormalizeGridLength(0) == 5);
    CHECK(NormalizeGridLength(256) == 255);
    CHECK(NormalizeGridLength(UINT32_MAX) == 255);
    CHECK(HandoffMaxStep(0) == 3);
    CHECK(HandoffKeepGrid(1, 0) == 3);
    for (int length = 1; length <= 255; ++length) {
        CAPTURE(length);
        const auto grid = static_cast<std::uint8_t>(length);
        REQUIRE(NormalizeGridLength(grid) == grid);
        const int maxStep = HandoffMaxStep(grid);
        REQUIRE(maxStep == length / 2 + 1);
        CHECK(HandoffKeepGrid(255, grid) == 0);
        char label[48];
        FormatHandoffLabel(0, grid, label, sizeof(label));
        CHECK(std::string_view(label) == std::format("Normal ({}x{} native)", length, length));
        CHECK(HandoffKeepGrid(0, grid) == grid);
        CHECK_FALSE(OverrideCell(0, grid, length, -length));
        const float range = static_cast<float>(length) * 4096.f;
        CHECK_FALSE(OverridePersistentRef(0, range, -range, 0, 0, grid));

        // Count native squares in slider order, independently of how the hook removes rings.
        for (int pos = 0; pos < maxStep; ++pos) {
            CAPTURE(pos);
            const auto mode = static_cast<std::uint8_t>(maxStep - pos);
            const int keep = pos ? 2 * pos - 1 : 0;
            CHECK(HandoffKeepGrid(mode, grid) == keep);
            FormatHandoffLabel(mode, grid, label, sizeof(label));
            if (pos)
                CHECK(std::string_view(label) == std::format("{}x{} native / outer Nanite", keep, keep));
            else
                CHECK(std::string_view(label) == "0x0 (Nanite everywhere)");

            const float edge = static_cast<float>(pos) * 4096.f;
            if (pos) {
                CHECK_FALSE(OverrideCell(mode, grid, 1 - pos, pos - 1));
                CHECK_FALSE(OverridePersistentRef(mode, edge - 1.f, 0.f, 0, 0, grid));
            }
            CHECK(OverrideCell(mode, grid, 0, -pos));
            CHECK(OverridePersistentRef(mode, edge, 0.f, 0, 0, grid));
            CHECK(OverridePersistentRef(mode, range, -range, 0, 0, grid));
            CHECK_FALSE(OverridePersistentRef(mode, range, -range - 1.f, 0, 0, grid));
        }
    }
}

TEST_CASE("Photo freeze is opt-in and skips inactive, diagnostic and benchmark loads", "[photo][controls]") {
    Config cfg;
    CHECK_FALSE(photo::FreezeOnLoad(cfg));
    cfg.freezeHandoffOnLoad = true;
    CHECK(photo::FreezeOnLoad(cfg));
    cfg.enabled = false;
    CHECK_FALSE(photo::FreezeOnLoad(cfg));
    cfg.enabled = true;
    cfg.benchmarkRun = 1;
    CHECK_FALSE(photo::FreezeOnLoad(cfg));
    cfg.benchmarkRun = 0;
    cfg.debugMode = 1;
    CHECK_FALSE(photo::FreezeOnLoad(cfg));
    cfg.debugMode = 0;
    cfg.captureImageStages = ImageTraceMode::Reference;
    CHECK_FALSE(photo::FreezeOnLoad(cfg));
}

TEST_CASE("Photo handoff suppresses only normal and main depth passes through the shadow mask", "[photo][controls]") {
    CHECK(photo::ShouldSuppressHandoffRenderMode(0x00u));
    for (std::uint32_t mode = 0x01u; mode <= 0x0Bu; ++mode) {
        CAPTURE(mode);
        CHECK(photo::ShouldSuppressHandoffRenderMode(mode));
    }
    CHECK(photo::ShouldSuppressHandoffRenderMode(0x0Cu));
    for (std::uint32_t mode = 0x0Du; mode <= 0x1Cu; ++mode) {
        CAPTURE(mode);
        CHECK_FALSE(photo::ShouldSuppressHandoffRenderMode(mode));
    }
    CHECK_FALSE(photo::ShouldSuppressHandoffRenderMode(0xFFFFFFFFu));
}

TEST_CASE("Photo handoff keeps concentric native squares within a loaded grid", "[photo][controls]") {
    constexpr std::array nativeCounts{25u, 9u, 1u, 0u};
    constexpr int cx = -7, cy = 12;
    for (std::uint8_t mode = 0; mode < nativeCounts.size(); ++mode) {
        CAPTURE(mode);
        ActiveCellMask real, objects;
        for (int x = cx - 2; x <= cx + 2; ++x) {
            for (int y = cy - 2; y <= cy + 2; ++y) {
                real.Exclude(x, y);
                if (!photo::OverrideCell(mode, 5, x - cx, y - cy)) objects.Exclude(x, y);
                const bool outer = x == cx - 2 || x == cx + 2 || y == cy - 2 || y == cy + 2;
                const bool center = x == cx && y == cy;
                CHECK(objects.IsVisible(x, y) == (mode == 3 || (mode == 2 && !center) || (mode == 1 && outer)));
                CHECK_FALSE(real.IsVisible(x, y));
            }
        }
        CHECK(real.excludedCount == 25);
        CHECK(objects.excludedCount == nativeCounts[mode]);
    }
}

TEST_CASE("Photo handoff keeps the player native while the loaded grid lags", "[photo][controls][object-handoff]") {
    const photo::Cell loaded{6, -5}, player{7, -5};
    const auto center = photo::HandoffCenter(2, 5, loaded, 30208.f, -16400.f);
    REQUIRE(center == player);
    CHECK_FALSE(photo::OverrideCell(2, 5, player.first - center->first, player.second - center->second));
    CHECK(photo::OverrideCell(2, 5, loaded.first - center->first, loaded.second - center->second));
    CHECK(photo::HandoffCenter(3, 5, loaded, 30208.f, -16400.f) == loaded); // explicit 0x0
    // The 3x3 square must fit the 5x5 even when the player is on its very edge.
    CHECK(photo::HandoffCenter(1, 5, loaded, 8.f * 4096, -16400.f) == player);
    CHECK_FALSE(photo::HandoffCenter(2, 5, loaded, 9.f * 4096, -16400.f));
    CHECK_FALSE(photo::HandoffCenter(2, 5, loaded, std::numeric_limits<float>::quiet_NaN(), 0.f));
    CHECK_FALSE(photo::HandoffCenter(0, 5, loaded, 30208.f, -16400.f));

    ActiveCellMask real, objects;
    real.Reset(0x3c);
    objects.Reset(0x3c);
    real.Exclude(7, -5);
    objects.Exclude(7, -5);
    real.Exclude(6, -5);
    CHECK_FALSE(photo::SwitchedCell(30208.f, -16400.f, real, objects));
    CHECK(photo::SwitchedCell(6.f * 4096, -16400.f, real, objects) == loaded);
    CHECK_FALSE(photo::SwitchedCell(6.f * 4096, -16384.f, real, objects)); // partial or unloaded
    CHECK_FALSE(photo::SwitchedCell(128.f * 4096, -16400.f, real, objects));
    CHECK_FALSE(photo::SwitchedCell(0.f, std::numeric_limits<float>::infinity(), real, objects));
    objects.Reset(0x04000800);
    CHECK_FALSE(photo::SwitchedCell(6.f * 4096, -16400.f, real, objects));
}

TEST_CASE("Persistent handoff uses world position and stays within the grid search range", "[photo][controls]") {
    using photo::OverridePersistentRef;
    // The native 1x1 square is cell (-1, 1), including its lower edges.
    CHECK_FALSE(OverridePersistentRef(2, -1.f, 4096.f, -1, 1, 5));
    CHECK_FALSE(OverridePersistentRef(2, -4096.f, 8191.f, -1, 1, 5));
    CHECK(OverridePersistentRef(2, -4097.f, 4096.f, -1, 1, 5));
    CHECK(OverridePersistentRef(2, 0.f, 4095.f, -1, 1, 5));
    CHECK_FALSE(OverridePersistentRef(1, 0.f, 4095.f, -1, 1, 5));
    CHECK(OverridePersistentRef(1, 4096.f, 4095.f, -1, 1, 5));
    CHECK_FALSE(OverridePersistentRef(0, 4096.f, 4095.f, -1, 1, 5));
    CHECK(OverridePersistentRef(3, 0.f, 0.f, 0, 0, 5));
    CHECK(OverridePersistentRef(3, 5 * 4096.f, -5 * 4096.f, 0, 0, 5));
    CHECK_FALSE(OverridePersistentRef(3, 6 * 4096.f, 0.f, 0, 0, 5));
    CHECK_FALSE(OverridePersistentRef(3, 0.f, -5 * 4096.f - 1.f, 0, 0, 5));
    CHECK_FALSE(OverridePersistentRef(3, 4096.f, 0.f, 0, 0, 0));
    CHECK_FALSE(OverridePersistentRef(3, 0.f, 0.f, 0, 0, -1));
    CHECK(OverridePersistentRef(128, 256 * 4096.f, 0.f, 0, 0, 256));
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::max()}) {
        CHECK_FALSE(OverridePersistentRef(3, invalid, 0.f, 0, 0, 5));
        CHECK_FALSE(OverridePersistentRef(3, 0.f, invalid, 0, 0, 5));
    }
}

TEST_CASE("Photo handoff hotkey defaults to one native cell and clamps on grid changes", "[photo][controls]") {
    using namespace snan::skse::photo;
    Config cfg;
    for (int length = 1; length <= 255; ++length) {
        CAPTURE(length);
        Session s;
        const auto grid = static_cast<std::uint8_t>(length);
        auto advance = [&](Requests requests) { return s.Advance(requests, cfg, true, 0, 1000, {}, true, grid); };
        REQUIRE(advance(Command::ToggleHandoff) == s.state.message);
        CHECK(s.state.loadedGridLength == grid);
        const int defaultMode = length == 1 ? 1 : length / 2;
        CHECK(s.state.handoffMode == defaultMode);
        CHECK(std::string_view(s.state.message) ==
              (length == 1 ? "0x0 (Nanite everywhere)" : "1x1 native / outer Nanite"));
        REQUIRE(advance(Command::ToggleHandoff) == s.state.message);
        CHECK(s.state.handoffMode == 0);
        CHECK(std::string_view(s.state.message) == std::format("Normal ({}x{} native)", length, length));
        Requests slider;
        slider.handoffMode = 256;
        advance(slider);
        CHECK(s.state.handoffMode == HandoffMaxStep(grid));
        slider.handoffMode = -1;
        advance(slider);
        CHECK(s.state.handoffMode == 0);
        advance(Command::ToggleHandoff);
        CHECK(s.state.handoffMode == HandoffMaxStep(grid));
        CHECK(std::string_view(s.state.message) == "0x0 (Nanite everywhere)");
        s.ResetHandoff();
        CHECK(s.state.handoffMode == 0);
        CHECK(s.lastActiveHandoffMode == defaultMode);
    }

    Session s;
    auto step = [&](std::uint8_t grid, Requests requests = {}) {
        s.Advance(requests, cfg, true, 0, 1000, {}, true, grid);
    };
    step(0);
    CHECK(s.state.loadedGridLength == 5);
    Requests slider;
    slider.handoffMode = 9;
    step(25, slider);
    step(15); // No slider event on the frame that shrinks the grid.
    CHECK(s.state.handoffMode == 8);
    step(15, Command::ToggleHandoff);
    CHECK(s.state.handoffMode == 0);
    step(7, Command::ToggleHandoff);
    CHECK(s.state.handoffMode == 4);
    CHECK(s.lastActiveHandoffMode == 4);
    step(15);
    CHECK(s.state.handoffMode == 4);
    step(15, Command::ToggleHandoff);
    step(15, Command::ToggleHandoff);
    CHECK(std::string_view(s.state.message) == "7x7 native / outer Nanite");
}

TEST_CASE("Photo comparison sliders coalesce independently and the hotkey remembers the override", "[photo][controls]") {
    using namespace snan::skse::photo;
    Session s;
    Config cfg;
    auto advance = [&](bool active = true) { s.Advance(Consume(), cfg, active, 0, 1000); };
    CHECK(s.state.handoffMode == 0);
    Request(Command::ToggleHandoff);
    advance();
    CHECK(s.state.handoffMode == 2);
    SetHandoffMode(1);
    SetNativeDetailBoost(32);
    SetNativeDetailBoost(64);
    Request(Command::ToggleNeedles);
    advance();
    CHECK(s.state.finer);
    CHECK(s.state.handoffMode == 1);
    CHECK(s.state.nativeDetailBoost == 64);
    Request(Command::ToggleHandoff);
    advance();
    CHECK(s.state.handoffMode == 0);
    CHECK(s.state.nativeDetailBoost == 64);
    Request(Command::ToggleHandoff);
    advance();
    CHECK(s.state.handoffMode == 1);
    SetHandoffMode(4);
    SetNativeDetailBoost(101);
    advance();
    CHECK(s.state.handoffMode == 3);
    CHECK(s.state.nativeDetailBoost == 100);
    SetHandoffMode(0);
    advance();
    Request(Command::ToggleHandoff);
    advance();
    CHECK(s.state.handoffMode == 3);
    CHECK_FALSE(s.state.busy);

    SECTION("renderer disabled preserves native boost while resetting handoff") {
        cfg.enabled = false;
        s.Advance(Consume(), cfg, false, 0, 1000, {}, /*exterior=*/true);
        CHECK(s.state.handoffMode == 0);
        CHECK(s.state.nativeDetailBoost == 100);
        CHECK(s.lastActiveHandoffMode == 2);
        return;
    }
    SECTION("diagnostics lock") { cfg.debugMode = 1; advance(); }
    SECTION("left exterior") { s.Advance(Consume(), cfg, false, 0, 1000, {}, /*exterior=*/false); }
    SECTION("explicit reset") { s.Reset(); }
    CHECK(s.state.handoffMode == 0);
    CHECK(s.state.nativeDetailBoost == 0);
    CHECK(s.lastActiveHandoffMode == 2);
}

TEST_CASE("Native detail boost captures once, never lowers higher values and restores exactly", "[photo][controls]") {
    using namespace snan::skse::photo;
    struct Setting {
        struct { float f{}; std::uint32_t u{}; } data;
    };
    Setting fade{{5000.f}}, high{{70000.f}}, mesh{{1024.f}}, trees{{0.f, 120u}};
    unsigned lookups{};
    auto find = [&](std::string_view key) -> Setting* {
        ++lookups;
        if (key == "fTreeLoadDistance:TerrainManager") return &fade;
        if (key == "fMeshLODLevel2FadeDist:Display") return &mesh;
        if (key == "fMeshLODLevel2FadeTreeDistance:Display") return &high;
        if (key == "uiMaxSkinnedTreesToRender:Trees") return &trees;
        return nullptr;
    };
    Config cfg;
    Session s;
    auto apply = [&](int percent, bool active = true, bool exterior = true) {
        SetNativeDetailBoost(percent);
        s.Advance(Consume(), cfg, active, 0, 1000, {}, exterior, 25);
        s.nativeDetail.Apply(s.state.nativeDetailBoost, find);
    };
    apply(0);
    CHECK(lookups == 0);
    apply(100);
    CHECK(fade.data.f == 100000.f);
    CHECK(mesh.data.f == 65536.f);
    CHECK(high.data.f == 70000.f);
    CHECK(trees.data.u == 4000u);
    apply(50);
    CHECK(fade.data.f == 52500.f);
    CHECK(mesh.data.f == 33280.f);
    CHECK(high.data.f == 70000.f);
    CHECK(trees.data.u == 2060u);
    CHECK(lookups == 12);
    apply(0);
    CHECK(fade.data.f == 5000.f);
    CHECK(mesh.data.f == 1024.f);
    CHECK(high.data.f == 70000.f);
    CHECK(trees.data.u == 120u);
    fade.data.f = 6000.f;
    trees.data.u = UINT32_MAX;
    apply(100);
    CHECK(lookups == 24);
    CHECK(fade.data.f == 100000.f);
    CHECK(trees.data.u == UINT32_MAX);
    // Toggling SkyrimNanite off via F9 in an exterior keeps native detail boost alive.
    cfg.enabled = false;
    apply(100, false, true);
    CHECK(fade.data.f == 100000.f);
    CHECK(s.state.nativeDetailBoost == 100);
    cfg.enabled = true;
    SECTION("reset") { s.Reset(); }
    SECTION("left exterior restores") { apply(99, false, false); }
    SECTION("locked requests are ignored") { cfg.debugMode = 1; apply(90, true, true); }
    CHECK(fade.data.f == 6000.f);
    CHECK(mesh.data.f == 1024.f);
    CHECK(high.data.f == 70000.f);
    CHECK(trees.data.u == UINT32_MAX);
    CHECK(s.state.nativeDetailBoost == 0);
}

TEST_CASE("Original texture requests require full geometry and never mislabel a pending shot", "[photo][controls]") {
    using namespace snan::skse::photo;
    Session s;
    Config cfg;
    s.Advance(Command::ToggleSources, cfg, true, 0, 1000);
    REQUIRE_FALSE(s.state.sources);
    REQUIRE_FALSE(s.state.full);
    s.Advance(Command::ToggleSources, cfg, true, 32, 1200);
    CHECK(s.state.sources);
    CHECK(s.state.full);
    s.Advance(Command::Capture, cfg, true, 32, 1400, {TextureState::Loading});
    CHECK_FALSE(s.state.busy);
    CHECK_FALSE(s.BeginCapture());
    const TextureStatus ready{TextureState::Ready, 100, 101, 400};
    REQUIRE(s.Advance(Command::None, cfg, true, 32, 1500, ready));
    CHECK(s.state.textures.loaded == 100);
    CHECK(std::string_view(s.state.message).contains("fallback"));
    s.Advance(Command::Capture, cfg, true, 32, 1700, ready);
    REQUIRE(s.BeginCapture());
    s.Advance(Command::None, cfg, true, 32, 1800, ready);
    s.Advance(Command::ToggleSources, cfg, true, 32, 2000, ready);
    CHECK_FALSE(s.state.sources);
    CHECK(s.state.full);
    const auto* reused = s.Advance(Command::ToggleSources, cfg, true, 32, 2200, ready);
    REQUIRE(reused);
    CHECK(std::string_view(reused) == "Source textures on with atlas fallbacks");
    CHECK(s.state.textures.state == TextureState::Ready);
    CHECK_FALSE(s.Advance(Command::None, cfg, true, 32, 2210, ready));
    s.Advance(Command::ToggleGeometry, cfg, true, 32, 2400, ready);
    CHECK_FALSE(s.state.sources);
    CHECK_FALSE(s.state.full);
    s.Advance(Command::ToggleSources, cfg, true, 32, 2600);
    s.Advance(Command::None, cfg, true, 32, 2700, {TextureState::Failed});
    CHECK_FALSE(s.state.sources);
    CHECK(s.state.full);
    s.Advance(Command::ToggleSources, cfg, true, 32, 2800);
    s.Advance(Command::None, cfg, false, 32, 3000, ready);
    CHECK_FALSE(s.state.sources);
    CHECK_FALSE(s.state.full);
    CHECK(s.state.textures.state == TextureState::Off);
}

TEST_CASE("The one-pixel photo comparison never changes configured detail", "[photo][controls]") {
    using namespace snan::skse::photo;
    Session s;
    Config cfg;
    cfg.errorThresholdPx = 2.f;
    s.Advance(Command::ToggleDetail, cfg, true, 0, 1000);
    CHECK(s.state.AdaptiveErrorPx() == 1.f);
    CHECK(cfg.errorThresholdPx == 2.f);
    s.Advance(Command::ToggleGeometry, cfg, true, 32, 1020);
    CHECK(s.state.full);
    CHECK(s.state.AdaptiveErrorPx() == 2.f);
    s.Advance(Command::ToggleGeometry, cfg, true, 32, 1040);
    CHECK(s.state.AdaptiveErrorPx() == 1.f);
    s.Advance(Command::None, cfg, false, 0, 1060);
    CHECK_FALSE(s.state.detailed);
    CHECK(s.state.AdaptiveErrorPx() == 2.f);
    cfg.errorThresholdPx = .8f;
    s.Advance(Command::ToggleDetail, cfg, true, 0, 1080);
    CHECK_FALSE(s.state.detailed);
    CHECK(s.state.AdaptiveErrorPx() == .8f);
}

TEST_CASE("Only the next exterior traversal can take over from private feedback", "[prewarm]") {
    const BenchmarkPose pose{{10, 20, 30, 0, 1, 0, 0, 0, 1}, 65.f};
    Config cfg;
    CHECK_FALSE(cfg.UsesPrewarm());
    const auto normal = cfg.BenchmarkPreset();
    cfg.backgroundUpload = false;
    CHECK(cfg.BenchmarkPreset() != normal);
    cfg.backgroundUpload = true;
    cfg.prewarmBeforeSuppression = true;
    CHECK(cfg.UsesPrewarm());
    CHECK(cfg.BenchmarkPreset() != normal);
    DistantHandoff h;
    CHECK(h.Begin(10, 60, cfg, pose, true, true)); // unknown prior state
    CHECK_FALSE(h.Visible());
    CHECK(h.Matches(10, 60));
    CHECK_FALSE(h.Matches(11, 60));
    CHECK_FALSE(h.Matches(10, 61));
    h.warmed = true;
    CHECK_FALSE(h.Begin(11, 60, cfg, pose, false, false)); // still streaming
    CHECK_FALSE(h.Visible());
    h.warmed = true;
    CHECK_FALSE(h.Visible()); // no same-frame switch
    const auto pending = h;
    CHECK(h.Begin(12, 60, cfg, pose, false, true)); // reset Hi-Z at transfer
    CHECK(h.Visible());
    auto moved = pose;
    moved.values[1] += 60;
    CHECK_FALSE(h.Begin(13, 60, cfg, moved, true, false)); // ongoing streaming does not flap
    CHECK(h.Visible());
    CHECK(h.Begin(14, 60, cfg, moved, false, true)); // no live main, even if reflections ran
    CHECK_FALSE(h.Visible());
    CHECK(h.Begin(15, 60, cfg, moved, false, true)); // stale feedback alone cannot hand off
    CHECK_FALSE(h.Visible());

    auto reject = [&](std::uint64_t frame, std::uint32_t world, const Config& settings, const BenchmarkPose& camera) {
        auto interrupted = pending;
        CHECK(interrupted.Begin(frame, world, settings, camera, false, true));
        CHECK_FALSE(interrupted.Visible());
        CHECK_FALSE(interrupted.warmed);
    };
    reject(13, 60, cfg, pose); // gap
    reject(12, 61, cfg, pose);
    reject(12, 0, cfg, pose); // loading or map
    reject(12, 60, cfg, {});
    moved.values[1] += 4096;
    reject(12, 60, cfg, moved);
    moved = pose;
    moved.values[4] = -1;
    reject(12, 60, cfg, moved);
    moved = pose;
    moved.fov += 25;
    reject(12, 60, cfg, moved);
    auto settings = cfg;
    settings.errorThresholdPx = 1.f;
    reject(12, 60, settings, pose);
    settings = cfg;
    settings.distantRenderScale = .75f;
    reject(12, 60, settings, pose);
    settings = cfg;
    settings.wideDetail = true;
    reject(12, 60, settings, pose);
    settings = cfg;
    settings.forceVanillaLODSuppression = true;
    CHECK_FALSE(settings.UsesPrewarm());
    settings = cfg;
    settings.LockBenchmarkMode(true);
    CHECK_FALSE(settings.UsesPrewarm());
    settings = cfg;
    settings.suppressVanillaTreeLOD = settings.suppressVanillaObjectLOD = false;
    CHECK_FALSE(settings.UsesPrewarm());
    settings.captureImageStages = ImageTraceMode::Reference;
    settings.captureSceneColor = settings.matchImageFog = true;
    CHECK(settings.ImageTrace() == ImageTraceMode::Reference);
    reject(12, 60, settings, pose);
}

TEST_CASE("A visible exterior keeps its roots on turns but discards old occlusion", "[prewarm]") {
    const BenchmarkPose pose{{10, 20, 30, 0, 1, 0, 0, 0, 1}, 65.f};
    Config cfg;
    cfg.prewarmBeforeSuppression = true;
    DistantHandoff h;
    REQUIRE(h.Begin(1, 60, cfg, pose, false, false));
    h.warmed = true;
    const auto pending = h;
    REQUIRE(h.Begin(2, 60, cfg, pose, false, true));
    REQUIRE(h.Visible());

    auto checkTurn = [&](const BenchmarkPose& camera) {
        auto cold = pending;
        CHECK(cold.Begin(2, 60, cfg, camera, false, true));
        CHECK_FALSE(cold.Visible()); // old private result does not authorize this view
        auto visible = h;
        CHECK(visible.Begin(3, 60, cfg, camera, true, false)); // invalidate Hi-Z
        CHECK(visible.Visible());
        CHECK_FALSE(visible.Begin(4, 60, cfg, camera, true, false)); // new history is usable
        CHECK(visible.Visible());
        CHECK(visible.Begin(5, 60, cfg, pose, false, true));
        CHECK_FALSE(visible.Visible()); // missed main pass still revokes the handoff
    };
    auto next = pose;
    next.values[4] = -1;
    checkTurn(next);
    next = pose;
    next.values[8] = -1;
    checkTurn(next);
    next = pose;
    next.fov += 10;
    checkTurn(next);

    auto reject = [&](std::uint64_t frame, std::uint32_t world, const Config& settings, const BenchmarkPose& camera) {
        auto visible = h;
        CHECK(visible.Begin(frame, world, settings, camera, true, true));
        CHECK_FALSE(visible.Visible());
    };
    reject(4, 60, cfg, next);
    reject(3, 61, cfg, next);
    reject(3, 0, cfg, next);
    next.values[0] += 4096;
    reject(3, 60, cfg, next);
    next = pose;
    next.values[4] = 0;
    reject(3, 60, cfg, next);
    next.values[5] = 1; // coincident up and forward
    reject(3, 60, cfg, next);
    next = pose;
    next.values[1] = std::numeric_limits<float>::quiet_NaN();
    reject(3, 60, cfg, next);
    cfg.enableHiZ = !cfg.enableHiZ;
    reject(3, 60, cfg, pose);
}

TEST_CASE("Native fog can take over only after the same targets and the immediately previous pass", "[fog]") {
    int objects[6]{};
    SkyrimFrameSnapshot f;
    f.frameNumber = 113;
    f.worldspaceFormId = 0x3c;
    f.rtWidth = 3413;
    f.rtHeight = 960;
    f.viewport = {0, 0, 3413, 960, 0, 1};
    f.settings.matchImageFog = true;
    f.mainRTV = reinterpret_cast<ID3D11RenderTargetView*>(&objects[0]);
    f.mainDSV = reinterpret_cast<ID3D11DepthStencilView*>(&objects[1]);
    f.postZCopyDSV = reinterpret_cast<ID3D11DepthStencilView*>(&objects[2]);
    f.depthSRV = reinterpret_cast<ID3D11ShaderResourceView*>(&objects[3]);
    const auto prior = ImageFogHistory::Candidate(f, true, true);
    CHECK_FALSE(prior.Follows({}));
    CHECK_FALSE(prior.Follows(prior));
    ++f.frameNumber;
    CHECK(ImageFogHistory::Candidate(f, true, true).Follows(prior));
    CHECK_FALSE(ImageFogHistory::Candidate(f, false, true).Follows(prior));
    CHECK_FALSE(ImageFogHistory::Candidate(f, true, false).Follows(prior));
    auto reject = [&](auto change) {
        auto frame = f;
        change(frame);
        CHECK_FALSE(ImageFogHistory::Candidate(frame, true, true).Follows(prior));
    };
    reject([](auto& q) { ++q.frameNumber; });
    reject([](auto& q) { ++q.worldspaceFormId; });
    reject([](auto& q) { q.settings.enabled = false; });
    reject([](auto& q) { q.isWaterReflectionPass = true; });
    reject([](auto& q) { q.settings.syncMainCopies = false; });
    reject([](auto& q) { q.settings.matchImageFog = false; });
    reject([](auto& q) { q.settings.repairWaterHorizon = false; });
    reject([](auto& q) { q.settings.debugMode = 1; });
    auto split = f;
    split.settings.debugMode = 1;
    split.settings.debugSplit = .5f;
    CHECK(ImageFogHistory::Candidate(split, true, true).Follows(prior));
    reject([](auto& q) { q.depthSRV = nullptr; });
    reject([](auto& q) { q.postZCopyDSV = nullptr; });
    reject([](auto& q) { q.mainDSV = q.postZCopyDSV; });
    reject([](auto& q) { q.postZCopyDSV = q.mainDSV; });
    reject([&](auto& q) { q.mainRTV = reinterpret_cast<ID3D11RenderTargetView*>(&objects[4]); });
    reject([](auto& q) { q.viewport.TopLeftX = 1; });
    reject([](auto& q) { q.viewport.MaxDepth = .5f; });
    reject([](auto& q) { q.viewport.Width -= 1; });
    reject([](auto& q) { q.viewport.Width = float(++q.rtWidth); });

    CHECK_FALSE(ImageFogHistory::Candidate(f, true, true, true).Follows(prior));
    f.rtWidth = 5120;
    f.rtHeight = 1440;
    const auto cs = ImageFogHistory::Candidate(f, true, true, true);
    ++f.frameNumber;
    CHECK(ImageFogHistory::Candidate(f, true, true, true).Follows(cs));
    CHECK_FALSE(ImageFogHistory::Candidate(f, true, true).Follows(cs));
    CHECK_FALSE(ImageFogHistory::Candidate(f, false, true, true).Follows(cs));
    --f.viewport.Width;
    CHECK_FALSE(ImageFogHistory::Candidate(f, true, true, true).Follows(cs));
    f.viewport.Width = 5121;
    CHECK_FALSE(ImageFogHistory::Candidate(f, true, true, true).world);
    f.viewport.Width = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(ImageFogHistory::Candidate(f, true, true, true).world);
    f.viewport.Width = 3413;
    f.viewport.Height = 0;
    CHECK_FALSE(ImageFogHistory::Candidate(f, true, true, true).world);
}

TEST_CASE("Image-space sunlight affects exterior direct light independently of ENB", "[sunlight]") {
    SkyrimFrameSnapshot f;
    f.sunColor = {0.5f, 0.25f, 2.f};
    f.sunAmbient = {0.3f, 0.4f, 0.5f};
    f.directionalAmbientTransform[0].w = 0.4f;
    f.fogPower = 0.625f;
    for (float invalid : {-1.f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max()}) {
        f.ApplyImageSpaceSunlight(invalid);
        CHECK(f.sunColor.x == 0.5f);
        CHECK(f.sunColor.z == 2.f);
    }
    for (float scale : {0.f, 0.5f, 1.f, 1.5f, 2.2f, 4.f}) {
        auto frame = f;
        frame.ApplyImageSpaceSunlight(scale);
        CHECK(frame.sunColor.x == 0.5f * scale);
        CHECK(frame.sunColor.y == 0.25f * scale);
        CHECK(frame.sunColor.z == 2.f * scale);
        CHECK(frame.sunAmbient.x == 0.3f);
        CHECK(frame.directionalAmbientTransform[0].w == 0.4f);
        CHECK(frame.fogPower == 0.625f);
        ExteriorLighting{0.5f, 0.75f, 1.f, 1.f}.Apply(frame);
        CHECK(frame.sunColor.x == 0.5f * scale * 0.75f);
        CHECK(frame.directionalAmbientTransform[0].w == 0.2f);
    }
}

TEST_CASE("Independent launches agree on every retained engine slot", "[benchmark]") {
    const auto base = BenchmarkPlugins::FromSlots({"skyrim.esm", "a.esp", "b.esp"}, {"c.esl"});
    const auto generated = BenchmarkPlugins::FromSlots(
        {"skyrim.esm", "dyndolod.esm", "a.esp", "b.esp", "dyndolod.esp"}, {"occlusion.esp", "c.esl"});
    CHECK(base.generatedMask == 0);
    CHECK(generated.generatedMask == 7);
    CHECK(base.commonOrder != 0);
    CHECK(base.commonOrder == generated.commonOrder);
    CHECK(base.commonOrder != BenchmarkPlugins::FromSlots({"skyrim.esm", "b.esp", "a.esp"}, {"c.esl"}).commonOrder);
    CHECK(base.commonOrder != BenchmarkPlugins::FromSlots({"skyrim.esm", "a.esp"}, {"b.esp", "c.esl"}).commonOrder);
    CHECK(base.commonOrder != BenchmarkPlugins::FromSlots({"skyrim.esm", "a.esp", "d.esp"}, {"c.esl"}).commonOrder);
    CHECK(BenchmarkPlugins::FromSlots({"skyrim.esm", ""}, {}).commonOrder == 0);
    CHECK(BenchmarkPlugins::FromSlots({"skyrim.esm"}, {"skyrim.esm"}).commonOrder == 0);
}

TEST_CASE("Frame audit detects camera movement even if both endpoints match", "[benchmark]") {
    BenchmarkPose pose{{10, 20, 30, 0, 1, 0, 0, 0, 1}, 65.f};
    WindowAudit audit;
    audit.Add(pose);
    auto shifted = pose;
    shifted.values[1] += 17.f;
    shifted.values[4] = .5f;
    audit.Add(shifted);
    audit.Add(pose);
    CHECK(audit.Span(0, 3) == 17);
    CHECK(audit.Span(3, 9) == .5f);
    CHECK(audit.invalidPose == 0);
    audit.Add({});
    shifted.fov = 71.f;
    audit.Add(shifted);
    shifted.values[2] = std::numeric_limits<float>::quiet_NaN();
    audit.Add(shifted);
    CHECK(audit.invalidPose == 3);
    audit.ObserveMemory(2048, 8000);
    audit.ObserveMemory(1024, 7500);
    CHECK(audit.peakLocal == 2048);
    CHECK(audit.budget == 7500);
    FrameBenchmark b;
    b.Record(1, true, 17.);
    b.Record(1, false, 120.);
    CHECK(b.audit.resets == 1);
    CHECK(b.audit.skipped == 1);
    b.Record(2, true, 25.);
    CHECK(b.audit.resets == 0);
    CHECK(b.audit.skipped == 0);
}

TEST_CASE("Hitch timing charges nested scans once and keeps the completed frame's metadata", "[hitch][benchmark]") {
    using Part = FrameHitch::Part;
    const auto at = [](int ms) { return FrameHitch::Time{} + std::chrono::milliseconds(ms); };
    FrameHitch trace;
    CHECK_FALSE(trace.Boundary(20, true, at(0)));
    const auto outer = trace.Enter(Part::Prepare, at(1));
    trace.Enter(outer, at(4));
    trace.Enter(Part::Main, at(14));
    const auto mainPass = trace.Enter(Part::Cells, at(17));
    const auto cells = trace.Enter(Part::Refs, at(18));
    trace.Enter(cells, at(88));
    trace.Enter(mainPass, at(89));
    trace.NoteGrass(9, 10, 2.5);
    trace.NoteGrass(10, 10, 2.5); // a later pass sees the same last-window time
    trace.NoteStreaming(3.5, 1.75, 6, 12, true);
    trace.Enter(outer, at(99));
    trace.Enter(Part::End, at(100));
    trace.Enter(outer, at(109));
    auto hit = trace.Boundary(21, true, at(120));
    REQUIRE(hit);
    CHECK(hit->frame == 20);
    CHECK(hit->totalMs == 120);
    CHECK((*hit)[Part::Prepare] == 3);
    CHECK((*hit)[Part::Main] == 13);
    CHECK((*hit)[Part::Cells] == 2);
    CHECK((*hit)[Part::Refs] == 70);
    CHECK((*hit)[Part::End] == 9);
    CHECK((*hit)[Part::Other] == 23);
    CHECK(hit->scans == 1);
    CHECK(hit->grassUpdates == 1);
    CHECK(hit->grassMs == 2.5);
    CHECK(hit->streamMs == 3.5);
    CHECK(hit->streamWaitMs == 1.75);
    CHECK(hit->streamed == 6);
    CHECK(hit->pending == 12);
    CHECK(hit->poolBlocked);
    hit = trace.Boundary(22, true, at(230));
    REQUIRE(hit);
    CHECK(hit->frame == 21);
    CHECK(hit->scans == 0);
    CHECK(hit->grassMs == 0);
    CHECK(hit->streamed == 0);
    CHECK_FALSE(hit->poolBlocked);
    CHECK((*hit)[Part::Other] == 110);
}

TEST_CASE("Hitch timing ignores interruptions and steady low FPS and limits bursts", "[hitch][benchmark]") {
    FrameHitch trace;
    unsigned frame{};
    FrameHitch::Time now{};
    auto step = [&](int ms, bool enabled = true) {
        now += std::chrono::milliseconds(ms);
        return trace.Boundary(++frame, enabled, now);
    };
    CHECK_FALSE(step(2000));
    CHECK_FALSE(step(49));
    CHECK(step(50));
    CHECK_FALSE(step(4000, false));
    CHECK_FALSE(trace.Active());
    CHECK_FALSE(step(4000));
    ++frame;
    CHECK_FALSE(step(4000));
    for (int i = 0; i < 4; ++i) CHECK(step(120));
    CHECK_FALSE(step(120));
    CHECK_FALSE(step(120));
    const auto next = step(450);
    REQUIRE(next);
    CHECK(next->skipped == 2);
    for (int i = 0; i < 60; ++i) CHECK_FALSE(step(55));
    CHECK(step(110));
}

TEST_CASE("Traversal counts stalls and loading even when no scene can be drawn", "[benchmark]") {
    TraversalBenchmark t;
    BenchmarkPose eye{{10, 20, 30, 0, 1, 0, 0, 0, 1}, 65.f};
    t.Start(9, 60, eye);
    eye.values[0] += 30;
    t.Record(20, 60, true, false, false, eye, true);
    t.Record(310, 0, false, false, true, {}, true);
    CHECK(t.fallback == 1);
    CHECK(t.disabled == 1);
    CHECK(t.inactive == 0);
    t.Record(55, 0, true, true, true, {}, true);
    eye.values[1] += 100000;
    t.Record(120, 60, true, false, true, eye, true);
    CHECK(t.disabled == 1);
    CHECK(t.distance == 30);
    CHECK(t.fallback == 1);
    CHECK(t.inactive == 1);
    CHECK(t.interiors == 1);
    CHECK(t.transitions == 2);
    CHECK(t.over50 == 3);
    CHECK(t.over100 == 2);
    CHECK(t.worst == 310);
    CHECK(t.elapsed == 505);
    CHECK(t.P99() == 310);
    t.Start(10, 60, eye);
    CHECK(t.disabled == 0);
    for (size_t i = 0; i <= TraversalBenchmark::maxFrames; ++i)
        t.Record(16, 60, true, false, false, eye);
    CHECK(t.overflow == 1);
    CHECK(t.intervals.size() == TraversalBenchmark::maxFrames);
    CHECK(t.inactive == 0);
    t.Start(0, 0, {});
    CHECK(t.intervals.empty());
}

TEST_CASE("Traversal associates completion with the preceding frame across an interior", "[benchmark]") {
    TraversalBenchmark t;
    BenchmarkPose eye{{10, 20, 30, 0, 1, 0, 0, 0, 1}, 65.f};
    t.Start(8, 60, eye);
    t.Record(11, 0, true, true, false, {});
    t.Record(90, 0, false, false, true, {});
    t.Record(120, 60, true, false, true, eye);
    t.Record(13, 60, true, false, false, eye);
    CHECK(t.transitions == 2);
    CHECK(t.interiors == 1);
    CHECK(t.inactive == 1);
    CHECK(t.fallback == 0);
    CHECK(t.audit.poses == 2);
    CHECK(t.audit.invalidPose == 0);
    CHECK(t.elapsed == 234);
}

TEST_CASE("Traversal retains every private frame as a timed fallback", "[benchmark][prewarm]") {
    TraversalBenchmark t;
    BenchmarkPose eye{{10, 20, 30, 0, 1, 0, 0, 0, 1}, 65.f};
    t.Start(8, 60, eye);
    eye.values[1] += 100;
    t.Record(300, 60, true, false, true, eye);
    CHECK(t.fallback == 1);
    CHECK(t.elapsed == 300);
    CHECK(t.distance == 100);
    t.Record(12, 60, true, false, false, eye);
    CHECK(t.intervals.size() == 2);
    CHECK(t.fallback == 1);
    CHECK(t.worst == 300);
    CHECK(t.elapsed == 312);
}

TEST_CASE("Traversal classifies non-world transition frames as timed inactive while preserving real fallbacks",
          "[benchmark]") {
    TraversalBenchmark t;
    BenchmarkPose eye{{10, 20, 30, 0, 1, 0, 0, 0, 1}, 65.f};
    t.Start(601, 60, eye);
    // Mid-frame LoadingMenu entry: previous frame skipped exterior world draw (exteriorRendered=false).
    t.Record(40, 0, false, false, true, {}, false, false);
    // Loading screen frame + interior frame.
    t.Record(120, 0, true, true, true, {}, false, false);
    t.Record(25, 0, false, false, true, {}, false, false);
    // LoadingMenu closes (active=true, world=60), but Skyrim draws loading camera for 2 frames before WorldRootCamera.
    t.Record(18, 60, true, false, true, eye, false, false);
    t.Record(19, 60, true, false, true, eye, false, false);
    t.Record(17, 60, true, false, true, eye, false, false);
    // First real exterior WorldRootCamera frame draws replacement cleanly (missed=false, exteriorRendered=true).
    eye.values[0] += 50;
    t.Record(32, 60, true, false, false, eye, false, true);
    CHECK(t.transitions == 2);
    CHECK(t.interiors == 1);
    CHECK(t.inactive == 5);
    CHECK(t.fallback == 0);
    CHECK(t.elapsed == 271);
    CHECK(t.worst == 120);
    CHECK(t.over100 == 1);
    CHECK(t.distance == 50);
    // A real exterior frame that fails to draw replacement still counts as fallback.
    t.Record(33, 60, true, false, true, eye, false, true);
    CHECK(t.fallback == 1);
}

TEST_CASE("Run markers and observer roles are not quality settings", "[benchmark]") {
    Config c;
    const auto base = c.BenchmarkPreset();
    c.benchmarkRun = 101;
    c.LockBenchmarkMode(true);
    REQUIRE_FALSE(c.enabled);
    CHECK(c.BenchmarkPreset() == base);
    c.traversalRun = 502;
    CHECK(c.BenchmarkPreset() == base);
    CHECK(c.grassBrightness == 1.f);
    c.grassBrightness = 1.5f;
    CHECK(c.BenchmarkPreset() != base);
    c.grassBrightness = 1.f;
    CHECK(c.BenchmarkPreset() == base);
    CHECK(c.directionalSnowStrength == 1.f);
    CHECK(c.treeCanopyFadeDistance == 0.f);
    c.directionalSnowStrength = 0.35f;
    const auto softerSnow = c.BenchmarkPreset();
    CHECK(softerSnow != base);
    c.directionalSnowStrength = 1.f;
    c.treeCanopyFadeDistance = 8145.f;
    CHECK(c.BenchmarkPreset() != base);
    CHECK(c.BenchmarkPreset() != softerSnow);
    c.treeCanopyFadeDistance = 0.f;
    CHECK(c.BenchmarkPreset() == base);
    for (auto option : {&Config::enbShading, &Config::nativeDetail, &Config::distantSunShadows, &Config::landSurface,
                        &Config::virtualTerrain,
                        &Config::smoothCellHandoff, &Config::wideDetail, &Config::predictiveStreaming,
                        &Config::shadowOverlap, &Config::staticLights, &Config::surfaceMasks, &Config::compactWorkBuffers,
                        &Config::doubleTriangleCapacity, &Config::nativeLighting, &Config::groundShadows}) {
        CHECK_FALSE(c.*option);
        c.*option = true;
        CHECK(c.BenchmarkPreset() != base);
        c.*option = false;
    }
    c.enableDistantFx = false;
    CHECK(c.BenchmarkPreset() != base);
    c.enableDistantFx = true;
    c.objectHandoff = false;
    CHECK(c.BenchmarkPreset() != base);
    c.objectHandoff = true;
    c.preserveNativeDepthTies = !c.preserveNativeDepthTies;
    CHECK(c.BenchmarkPreset() != base);
    c.preserveNativeDepthTies = !c.preserveNativeDepthTies;
    c.geometryPoolMB = 64;
    CHECK(c.BenchmarkPreset() != base);
    WindowAudit a;
    a.ObservePreset(base, true);
    a.ObservePreset(base, true);
    CHECK(a.changes == 0);
    a.ObservePreset(c.BenchmarkPreset(), true);
    a.ObservePreset(base, true);
    a.ObservePreset(base, false);
    CHECK(a.changes == 3);
}

TEST_CASE("Reference-only benchmark mode cannot toggle replacement geometry or diagnostic effects", "[benchmark]") {
    Config c;
    c.forceVanillaLODSuppression = c.enableShadowCascadeBatching = c.enablePointSpotShadowBatching = true;
    c.captureFrame = c.benchmarkRun = 32;
    c.captureImageStages = ImageTraceMode::Replacement;
    c.ribbonProbe = RibbonProbe::HideNamed;
    c.LockBenchmarkMode(true);
    CHECK(c.benchmarkReferenceOnly);
    CHECK_FALSE(c.enabled);
    CHECK_FALSE(c.forceVanillaLODSuppression);
    CHECK_FALSE(c.enableShadowCascadeBatching);
    CHECK_FALSE(c.enablePointSpotShadowBatching);
    CHECK(c.benchmarkRun == 32);
    CHECK(c.captureFrame == 0);
    CHECK(c.captureImageStages == ImageTraceMode::Off);
    CHECK(c.ribbonProbe == RibbonProbe::Off);
}

TEST_CASE("Frame benchmark requires a warm contiguous window and includes long frames") {
    FrameBenchmark b;
    for (unsigned i = 0; i < 600; ++i)
        REQUIRE_FALSE(b.Record(0, true, 12));
    for (unsigned i = 0; i < 250; ++i)
        REQUIRE_FALSE(b.Record(1, true, 12));
    REQUIRE_FALSE(b.Record(1, false, 15));
    for (unsigned i = 0; i < FrameBenchmark::warmup; ++i)
        REQUIRE_FALSE(b.Record(1, true, 100));
    for (unsigned i = 0; i < 499; ++i)
        REQUIRE_FALSE(b.Record(1, true, i < 4 ? 100 : 10));
    const auto result = b.Record(1, true, 600);
    REQUIRE(result);
    CHECK(result->medianMs == 10);
    CHECK(result->p99Ms == 10);
    CHECK(result->meanMs == 11.9);
    CHECK(result->lowFps == 5);
    CHECK_FALSE(b.Record(1, true, 10));
    CHECK_FALSE(b.Record(2, true, 10));
    CHECK(b.count == 1);
}

TEST_CASE("Lighting captures require a coherent reference or replacement view", "[fog]") {
    Config settings;
    CHECK(settings.ImageTrace() == ImageTraceMode::Off);
    settings.captureImageStages = ImageTraceMode::Reference;
    settings.matchImageFog = settings.captureSceneColor = true;
    CHECK(settings.ImageTrace() == ImageTraceMode::Off);
    settings.suppressVanillaObjectLOD = false;
    CHECK(settings.ImageTrace() == ImageTraceMode::Off);
    settings.suppressVanillaTreeLOD = false;
    CHECK(settings.ImageTrace() == ImageTraceMode::Reference);
    settings.captureFrame = 3;
    CHECK(settings.ImageTrace() == ImageTraceMode::Reference);
    settings.benchmarkRun = 8;
    CHECK(settings.ImageTrace() == ImageTraceMode::Off);
    settings.benchmarkRun = 0;
    settings.captureImageStages = ImageTraceMode::Replacement;
    CHECK(settings.ImageTrace() == ImageTraceMode::Off);
    settings.suppressVanillaTreeLOD = settings.suppressVanillaObjectLOD = true;
    CHECK(settings.ImageTrace() == ImageTraceMode::Replacement);
    settings.ribbonProbe = RibbonProbe::Trace;
    CHECK(settings.ImageTrace() == ImageTraceMode::Off);
    settings.ribbonProbe = RibbonProbe::Off;
    settings.repairWaterHorizon = false;
    CHECK(settings.ImageTrace() == ImageTraceMode::Off);
}

TEST_CASE("Live inspection modes, split limits and the disabled fast path", "[inspection]") {
    const auto path = std::filesystem::current_path() / ("inspection-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    const auto read = [&](std::string values) {
        std::ofstream(path) << "[SkyrimNanite]\n" << values;
        const auto loaded = Config::Load(path);
        REQUIRE(loaded);
        return *loaded;
    };
    const auto defaults = read("");
    CHECK(defaults.debugMode == 0);
    CHECK(defaults.debugSplit == 0.f);
    CHECK(defaults.debugSplitFeatherPx == 0.f);
    CHECK_FALSE(defaults.debugSplitSweep);
    for (unsigned mode = 0; mode < Config::debugModeCount; ++mode) {
        const auto plain = read("DebugMode=" + std::to_string(mode));
        CHECK(plain.debugMode == mode);
        CHECK(plain.UsesLitView() == (mode == 0));
        auto c = read("DebugMode=" + std::to_string(mode) +
                      "\nDebugSplit=.48\nDebugSplitFeatherPx=182.75\nDebugSplitSweep=true\n");
        CHECK(c.UsesLitView());
        CHECK(c.debugSplit == .48f);
        CHECK(c.debugSplitFeatherPx == 182.75f);
        CHECK(c.debugSplitSweep);
        if (mode == 0) {
            CHECK(c.BenchmarkPreset() == defaults.BenchmarkPreset());
            CHECK(c.DebugPosition(3.5) == 0.f);
        } else {
            CHECK(c.DebugPosition(0) == .08f);
            CHECK(c.DebugPosition(3.5) == .92f);
            CHECK(c.DebugPosition(7) == .08f);
            c.debugSplitSweep = false;
            CHECK(c.DebugPosition(3.5) == .48f);
        }
    }
    const auto high = read("DebugMode=8\nDebugSplit=1.3\nDebugSplitFeatherPx=480\n");
    CHECK(high.debugMode == 0);
    CHECK(high.debugSplit == 1.f);
    CHECK(high.debugSplitFeatherPx == 400.f);
    for (auto bad : {"-1", "nan", "inf", "foo"}) {
        const auto c = read(std::string("DebugSplit=") + bad + "\nDebugSplitFeatherPx=" + bad);
        CHECK(c.debugSplit == 0.f);
        CHECK(c.debugSplitFeatherPx == 0.f);
    }
}

TEST_CASE("Native grass accepts auto, strict and measured cutoffs in either INI", "[config][native-grass]") {
    namespace fs = std::filesystem;
    const auto ini = fs::current_path() / ("grass-limit-" + std::to_string(GetCurrentProcessId()) + ".ini");
    const auto custom = CustomIni(ini);
    struct Cleanup {
        fs::path ini, custom;
        ~Cleanup() { std::error_code ec; fs::remove(ini, ec); fs::remove(custom, ec); }
    } cleanup{ini, custom};
    const auto read = [&](std::string_view value, std::string_view overrideValue = {}) {
        std::ofstream(ini) << "[SkyrimNanite]\n" << value;
        if (overrideValue.empty()) fs::remove(custom);
        else std::ofstream(custom) << "[SkyrimNanite]\nNativeGrassLimit=" << overrideValue;
        auto cfg = Config::Load(ini);
        REQUIRE(cfg);
        cfg->ResolveNativeGrass({6144.f, 7000.f, 0, 2}, 5);
        return *cfg;
    };
    const auto shipped = Config::Load(fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini");
    REQUIRE(shipped);
    CHECK(shipped->autoNativeGrassLimit);
    CHECK_FALSE(shipped->softwareRaster);
    CHECK_FALSE(shipped->softwareRasterMasked);
    CHECK_FALSE(shipped->unifiedVisBuffer);
    CHECK_FALSE(shipped->streamedMaterials);
    CHECK(shipped->materialStreamPoolMB == 256u);
    CHECK(shipped->materialStreamBudgetMBPerFrame == 4u);
    CHECK_FALSE(shipped->gpuBvhCull);
    CHECK_FALSE(shipped->compactStreamingPool);
    CHECK_FALSE(shipped->naniteBitstreamCompression);
    CHECK_FALSE(shipped->snanV2Format);
    CHECK_FALSE(shipped->compressedVramPool);
    CHECK(shipped->decodedCacheMB == 32u);
    CHECK_FALSE(shipped->naniteShadowLod);
    CHECK(shipped->naniteShadowErrorTexels == 1.0f);
    CHECK_FALSE(shipped->naniteShadowSwRaster);
    CHECK_FALSE(shipped->naniteVsmPageCache);
    CHECK_FALSE(shipped->multiViewCull);
    CHECK(read("SoftwareRasterMasked=false").softwareRasterMasked == false);
    CHECK(read("SoftwareRasterMasked=true").softwareRasterMasked == true);
    CHECK(read("UnifiedVisBuffer=false").unifiedVisBuffer == false);
    CHECK(read("UnifiedVisBuffer=true").unifiedVisBuffer == true);
    CHECK(read("StreamedMaterials=false").streamedMaterials == false);
    CHECK(read("StreamedMaterials=true\nMaterialStreamPoolMB=512\nMaterialStreamBudgetMBPerFrame=8").streamedMaterials == true);
    CHECK(read("StreamedMaterials=true\nMaterialStreamPoolMB=512\nMaterialStreamBudgetMBPerFrame=8").materialStreamPoolMB == 512u);
    CHECK(read("StreamedMaterials=true\nMaterialStreamPoolMB=512\nMaterialStreamBudgetMBPerFrame=8").materialStreamBudgetMBPerFrame == 8u);
    CHECK(read("GpuBvhCull=false").gpuBvhCull == false);
    CHECK(read("GpuBvhCull=true").gpuBvhCull == true);
    CHECK(read("CompactStreamingPool=false").compactStreamingPool == false);
    CHECK(read("CompactStreamingPool=true").compactStreamingPool == true);
    CHECK(read("NaniteBitstreamCompression=false").naniteBitstreamCompression == false);
    CHECK(read("NaniteBitstreamCompression=true").naniteBitstreamCompression == true);
    CHECK(read("SnanV2Format=false").snanV2Format == false);
    CHECK(read("SnanV2Format=true").snanV2Format == true);
    CHECK(read("CompressedVramPool=false").compressedVramPool == false);
    CHECK(read("CompressedVramPool=true\nDecodedCacheMB=64").compressedVramPool == true);
    CHECK(read("CompressedVramPool=true\nDecodedCacheMB=64").decodedCacheMB == 64u);
    CHECK(read("DecodedCacheMB=2").decodedCacheMB == 8u);
    CHECK(read("DecodedCacheMB=999").decodedCacheMB == 256u);
    CHECK(read("NaniteShadowLod=false").naniteShadowLod == false);
    CHECK(read("NaniteShadowLod=true\nNaniteShadowErrorTexels=2.5").naniteShadowLod == true);
    CHECK(read("NaniteShadowLod=true\nNaniteShadowErrorTexels=2.5").naniteShadowErrorTexels == 2.5f);
    CHECK(read("NaniteShadowErrorTexels=0.05").naniteShadowErrorTexels == 0.25f);
    CHECK(read("NaniteShadowErrorTexels=99.0").naniteShadowErrorTexels == 8.0f);
    CHECK(read("NaniteShadowSwRaster=true").naniteShadowSwRaster == true);
    CHECK(read("NaniteVsmPageCache=true").naniteVsmPageCache == true);
    CHECK(read("MultiViewCull=true").multiViewCull == true);
    {
        const auto baseHash = read("").BenchmarkPreset();
        const auto offHash = read("UnifiedVisBuffer=false").BenchmarkPreset();
        const auto onHash = read("UnifiedVisBuffer=true").BenchmarkPreset();
        const auto smOffHash = read("StreamedMaterials=false").BenchmarkPreset();
        const auto smOnHash = read("StreamedMaterials=true").BenchmarkPreset();
        const auto bvhOffHash = read("GpuBvhCull=false").BenchmarkPreset();
        const auto bvhOnHash = read("GpuBvhCull=true").BenchmarkPreset();
        const auto cspOffHash = read("CompactStreamingPool=false").BenchmarkPreset();
        const auto cspOnHash = read("CompactStreamingPool=true").BenchmarkPreset();
        const auto bcOffHash = read("NaniteBitstreamCompression=false").BenchmarkPreset();
        const auto bcOnHash = read("NaniteBitstreamCompression=true").BenchmarkPreset();
        const auto v2OffHash = read("SnanV2Format=false").BenchmarkPreset();
        const auto v2OnHash = read("SnanV2Format=true").BenchmarkPreset();
        const auto cvpOffHash = read("CompressedVramPool=false\nDecodedCacheMB=16").BenchmarkPreset();
        const auto cvpOnHash = read("CompressedVramPool=true\nDecodedCacheMB=32").BenchmarkPreset();
        const auto cvp16Hash = read("CompressedVramPool=true\nDecodedCacheMB=16").BenchmarkPreset();
        const auto swBaseHash = read("SoftwareRaster=true").BenchmarkPreset();
        const auto swMaskedOffHash = read("SoftwareRaster=true\nSoftwareRasterMasked=false").BenchmarkPreset();
        const auto swMaskedOnHash = read("SoftwareRaster=true\nSoftwareRasterMasked=true").BenchmarkPreset();
        const auto shLodOffHash = read("NaniteShadowLod=false\nNaniteShadowSwRaster=false\nNaniteVsmPageCache=false\nMultiViewCull=false").BenchmarkPreset();
        const auto shLodOnHash = read("NaniteShadowLod=true").BenchmarkPreset();
        const auto shLodErrHash = read("NaniteShadowLod=true\nNaniteShadowErrorTexels=2.5").BenchmarkPreset();
        const auto shSwOnHash = read("NaniteShadowSwRaster=true").BenchmarkPreset();
        const auto shSwErrHash = read("NaniteShadowSwRaster=true\nNaniteShadowErrorTexels=2.5").BenchmarkPreset();
        const auto shVsmOnHash = read("NaniteVsmPageCache=true").BenchmarkPreset();
        const auto shMvOnHash = read("MultiViewCull=true").BenchmarkPreset();
        const auto shMvErrHash = read("MultiViewCull=true\nNaniteShadowErrorTexels=2.0").BenchmarkPreset();
        CHECK(offHash == baseHash);
        CHECK(onHash != baseHash);
        CHECK(smOffHash == baseHash);
        CHECK(smOnHash != baseHash);
        CHECK(bvhOffHash == baseHash);
        CHECK(bvhOnHash != baseHash);
        CHECK(cspOffHash == baseHash);
        CHECK(cspOnHash != baseHash);
        CHECK(bcOffHash == baseHash);
        CHECK(bcOnHash != baseHash);
        CHECK(bcOnHash != cspOnHash);
        CHECK(v2OffHash == baseHash);
        CHECK(v2OnHash != baseHash);
        CHECK(cvpOffHash == baseHash);
        CHECK(cvpOnHash != baseHash);
        CHECK(cvpOnHash != bcOnHash);
        CHECK(cvp16Hash != cvpOnHash);
        CHECK(bvhOnHash != cspOnHash);
        CHECK(swMaskedOffHash == swBaseHash);
        CHECK(swMaskedOnHash != swBaseHash);
        CHECK(shLodOffHash == baseHash);
        CHECK(shLodOnHash != baseHash);
        CHECK(shLodErrHash != shLodOnHash);
        CHECK(shSwOnHash != baseHash);
        CHECK(shSwErrHash != shSwOnHash);
        CHECK(shVsmOnHash != baseHash);
        CHECK(shSwOnHash != shVsmOnHash);
        CHECK(shMvOnHash != baseHash);
        CHECK(shMvErrHash != shMvOnHash);
    }
    for (const auto& cfg : {read(""), read("NativeGrassLimit=aUtO ; live"), read("NativeGrassLimit=0", "AUTO"),
                            read("NativeGrassLimit=14500", "auto")}) {
        CHECK(cfg.autoNativeGrassLimit);
        CHECK(cfg.nativeGrassLimit == 13144.f);
        CHECK(cfg.UsesGrassHandoff());
    }
    for (const auto& cfg : {read("NativeGrassLimit=0"), read("NativeGrassLimit=auto", "0 ; strict"),
                            read("NativeGrassLimit=14500", "0")}) {
        CHECK_FALSE(cfg.autoNativeGrassLimit);
        CHECK(cfg.nativeGrassLimit == 0.f);
        CHECK(cfg.UsesGrassHandoff());
    }
    for (const auto& cfg : {read("NativeGrassLimit=13750.5"), read("NativeGrassLimit=auto", "13750.5")}) {
        CHECK_FALSE(cfg.autoNativeGrassLimit);
        CHECK(cfg.nativeGrassLimit == 13750.5f);
        CHECK(cfg.nativeGrassFadeRange == 0.f);
        CHECK_FALSE(cfg.UsesGrassHandoff());
    }
    CHECK(read("NativeGrassLimit=512").nativeGrassLimit == 512.f);
    for (const auto bad : {"-1", "inf", "nan", "36000", "14000x", "automatic", "1e99"})
        CHECK(read("NativeGrassLimit=auto", bad).nativeGrassLimit == 0.f);
}

TEST_CASE("INI overrides, defaults and invalid numeric settings") {
    CHECK_FALSE(Config{}.activeCellStaticNanite);
    const auto path = std::filesystem::current_path() / ("skse-unit-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{path};
    REQUIRE_FALSE(Config::Load(path));
    std::ofstream(path)
        << "[SkyrimNanite]\nEnabled=false\nErrorThresholdPx=3.25\nDebugMode=5\n"
           "SuppressVanillaObjectLOD=false\nSuppressVanillaTreeLOD=false\nGuardNullObjectLodBlocks=false\nSuppressObjectLODViaDrawFilter=true\nPreserveTerrainLOD=false\n"
           "EnableHiZ=false\nSoftwareRaster=true\nForceSM5Raster=true\nEnableReverseZ=false\nEnableWaterReflections=false\nHotkeysRequireCtrlShift=false\nFreezeHandoffOnLoad=true\n"
           "GeometryPoolMB=0\nStreamBudgetMBPerFrame=16\nDiskBackedStreaming=false\nEnableDistantGrass=false\nEnableDistantNormals=false\nEnableDirectionalSnow=false\n"
           "DirectionalSnowStrength=0.35\nTreeCanopyFadeDistance=8145\n"
           "GrassMaxDistance=16000.5\nGrassBrightness=1.35\nEnableShadowCascadeBatching=true\nEnablePointSpotShadowBatching=true\n"
           "ShadowBatchIncludeTrees=false\nShadowBatchIncludeAlphaTest=true\nSyncMainCopies=false\n"
           "CaptureFrame=27\nPrewarmBeforeSuppression=true\nBackgroundUpload=false\n"
           "CaptureSceneColor=true\nCaptureImageStages=2\n"
           "EnableGrassLOD=true\n"
           "NativeGrassLimit=13750\nGrassFullDistance=20000\nGroundFadeSeconds=6\nTrackEnableParents=false\n"
           "ENBLighting=true\nENBShading=true\n"
           "TerrainShadows=true\nEnableDistantFX=false\n"
           "NativeDetail=true\nLandSurface=true\nVirtualTerrain=true\nDistantSunShadows=true\nGroundShadows=true\nSmoothCellHandoff=true\n"
           "ShadowOverlap=true\nStaticLights=true\nSurfaceMasks=true\nCompactWorkBuffers=true\n"
           "WideDetail=true\nPredictiveStreaming=true\nObjectHandoff=true\n"
           "OpaqueDetail=2\nHalfSizeTextures=1\n"
           "DistantRenderScale=0.75\nBenchmarkRun=9\nSceneDepthHiZ=true\nRepairWaterHorizon=false\nMatchImageFog=true\n"
           "TraversalRun=42\nBenchmarkReferenceOnly=true\nActiveCellStaticNanite=true\nPreserveNativeDepthTies=true\n";
    auto config = Config::Load(path, {}, {.enb = true});
    REQUIRE(config);
    CHECK(config->activeCellStaticNanite);
    CHECK(config->geometryPoolMB == 0);
    CHECK(config->streamBudgetMBPerFrame == 16);
    CHECK_FALSE(config->diskBackedStreaming);
    CHECK_FALSE(config->enableDistantGrass);
    CHECK_FALSE(config->enableDistantNormals);
    CHECK_FALSE(config->enableDistantFx);
    CHECK_FALSE(config->enableDirectionalSnow);
    CHECK(config->directionalSnowStrength == 0.35f);
    CHECK(config->treeCanopyFadeDistance == 8145.f);
    CHECK(config->grassMaxDistance == 16000.5f);
    CHECK(config->grassBrightness == 1.35f);
    CHECK(config->nativeGrassLimit == 13750.f);
    CHECK(config->grassFullDistance == 20000.f);
    CHECK(config->groundFadeSeconds == 6.f);
    CHECK_FALSE(config->trackEnableParents);
    CHECK(config->enableShadowCascadeBatching);
    CHECK(config->enablePointSpotShadowBatching);
    CHECK_FALSE(config->shadowBatchIncludeTrees);
    CHECK(config->shadowBatchIncludeAlphaTest);
    CHECK_FALSE(config->syncMainCopies);
    CHECK_FALSE(config->enabled);
    CHECK_FALSE(config->suppressVanillaObjectLOD);
    CHECK_FALSE(config->suppressVanillaTreeLOD);
    CHECK_FALSE(config->guardNullObjectLodBlocks);
    CHECK(config->suppressObjectLODViaDrawFilter);
    CHECK_FALSE(config->preserveTerrainLOD);
    CHECK_FALSE(config->enableHiZ);
    CHECK(config->softwareRaster);
    CHECK(config->forceSm5Raster);
    CHECK_FALSE(config->enableReverseZ);
    CHECK_FALSE(config->enableWaterReflections);
    CHECK_FALSE(config->hotkeysRequireCtrlShift);
    CHECK(config->freezeHandoffOnLoad);
    CHECK(config->errorThresholdPx == 3.25f);
    CHECK(config->distantRenderScale == 0.75f);
    CHECK(config->captureFrame == 27);
    CHECK(config->prewarmBeforeSuppression);
    CHECK_FALSE(config->backgroundUpload);
    CHECK(config->captureSceneColor);
    CHECK(config->captureImageStages == ImageTraceMode::Reference);
    CHECK(config->ImageTrace() == ImageTraceMode::Off);
    CHECK(config->enableGrassLod);
    CHECK(config->enbLighting);
    CHECK(config->enbShading);
    CHECK(config->terrainShadows);
    CHECK(config->nativeDetail);
    CHECK(config->wideDetail);
    CHECK(config->predictiveStreaming);
    CHECK(config->landSurface);
    CHECK(config->virtualTerrain);
    CHECK(config->distantSunShadows);
    CHECK(config->groundShadows);
    CHECK(config->smoothCellHandoff);
    CHECK(config->objectHandoff);
    CHECK(config->shadowOverlap);
    CHECK(config->staticLights);
    CHECK(config->surfaceMasks);
    CHECK(config->compactWorkBuffers);
    CHECK_FALSE(config->doubleTriangleCapacity);
    CHECK(config->opaqueDetail == 2);
    CHECK(config->halfTextures == Config::HalfTextures::Always);
    CHECK(config->benchmarkRun == 9);
    CHECK(config->traversalRun == 0);
    CHECK(config->benchmarkReferenceOnly);
    CHECK(config->preserveNativeDepthTies);
    CHECK(config->sceneDepthHiZ);
    CHECK_FALSE(config->repairWaterHorizon);
    CHECK(config->matchImageFog);
    CHECK(config->debugMode == 5);
    std::ofstream(path) << "[SkyrimNanite]\nCompactWorkBuffers=false\nDoubleTriangleCapacity=true\n";
    config = Config::Load(path);
    REQUIRE(config);
    CHECK(config->doubleTriangleCapacity);
    CHECK(config->compactWorkBuffers);
    std::ofstream(path) << "[SkyrimNanite]\nErrorThresholdPx=-1\nDebugMode=70\nGeometryPoolMB=-5\nStreamBudgetMBPerFrame=0\n"
                           "DirectionalSnowStrength=1.01\nTreeCanopyFadeDistance=-1\n"
                           "GrassMaxDistance=-3\nNativeGrassLimit=36000\nGrassFullDistance=-1\nGroundFadeSeconds=-2\nDistantRenderScale=0.1\nBenchmarkRun=-1\nTraversalRun=13\n";
    config = Config::Load(path);
    REQUIRE(config);
    CHECK(config->enabled);
    CHECK(config->distantRenderScale == 1.0f);
    CHECK(config->directionalSnowStrength == 1.f);
    CHECK(config->treeCanopyFadeDistance == 0.f);
    CHECK(config->benchmarkRun == 0);
    CHECK(config->traversalRun == 13);
    CHECK_FALSE(config->compactWorkBuffers);
    CHECK_FALSE(config->doubleTriangleCapacity);
    CHECK_FALSE(config->benchmarkReferenceOnly);
    CHECK_FALSE(config->preserveNativeDepthTies);
    CHECK(config->captureFrame == 0);
    CHECK_FALSE(config->prewarmBeforeSuppression);
    CHECK_FALSE(config->freezeHandoffOnLoad);
    CHECK(config->backgroundUpload);
    CHECK_FALSE(config->captureSceneColor);
    CHECK(config->captureImageStages == ImageTraceMode::Off);
    CHECK_FALSE(config->enableGrassLod);
    CHECK_FALSE(config->enbLighting);
    CHECK_FALSE(config->enbShading);
    CHECK_FALSE(config->terrainShadows);
    CHECK(config->opaqueDetail == 0);
    CHECK(config->halfTextures == Config::HalfTextures::SmallCards);
    CHECK_FALSE(config->sceneDepthHiZ);
    CHECK(config->repairWaterHorizon);
    CHECK_FALSE(config->matchImageFog);
    CHECK(config->geometryPoolMB == 256);
    CHECK(config->streamBudgetMBPerFrame == 8);
    CHECK(config->diskBackedStreaming);
    CHECK(config->enableDistantGrass);
    CHECK(config->nativeGrassLimit == 0.f);
    CHECK(config->grassFullDistance == 0.f);
    CHECK(config->groundFadeSeconds == 0.f);
    CHECK(config->trackEnableParents);
    CHECK(config->enableDistantNormals);
    CHECK(config->enableDistantFx);
    CHECK(config->enableDirectionalSnow);
    CHECK(config->grassMaxDistance == 36000.0f);
    CHECK(config->grassBrightness == 1.f);
    CHECK(config->grassSaturation == 1.f);
    CHECK(config->treeBrightness == 1.f);
    CHECK(config->treeSaturation == 1.f);
    CHECK(config->objectBrightness == 1.f);
    CHECK(config->objectSaturation == 1.f);
    CHECK_FALSE(config->enableShadowCascadeBatching);
    CHECK_FALSE(config->enablePointSpotShadowBatching);
    CHECK(config->shadowBatchIncludeTrees);
    CHECK_FALSE(config->shadowBatchIncludeAlphaTest);
    CHECK(config->syncMainCopies);
    CHECK(config->guardNullObjectLodBlocks);
    CHECK_FALSE(config->suppressObjectLODViaDrawFilter);
    CHECK(config->errorThresholdPx == 2.f);
    CHECK_FALSE(config->softwareRaster);
    CHECK_FALSE(config->forceSm5Raster);
    CHECK(config->debugMode == 0);
    CHECK(config->ribbonProbe == RibbonProbe::Off);
    for (const auto* value : {"0.249", "2.001", "-1", "nan", "inf", "-inf", "bad"}) {
        CAPTURE(value);
        std::ofstream(path) << "[SkyrimNanite]\nGrassBrightness=" << value
                            << "\nTreeBrightness=" << value
                            << "\nObjectBrightness=" << value << '\n';
        config = Config::Load(path);
        REQUIRE(config);
        CHECK(config->grassBrightness == 1.f);
        CHECK(config->treeBrightness == 1.f);
        CHECK(config->objectBrightness == 1.f);
    }
    for (const auto* value : {"-0.01", "2.001", "-1", "nan", "inf", "-inf", "bad"}) {
        CAPTURE(value);
        std::ofstream(path) << "[SkyrimNanite]\nGrassSaturation=" << value
                            << "\nTreeSaturation=" << value
                            << "\nObjectSaturation=" << value << '\n';
        config = Config::Load(path);
        REQUIRE(config);
        CHECK(config->grassSaturation == 1.f);
        CHECK(config->treeSaturation == 1.f);
        CHECK(config->objectSaturation == 1.f);
    }
    for (const auto value : {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8}) {
        std::ofstream(path) << "[SkyrimNanite]\nRibbonProbe=" << value << "\nRibbonProbeGeometry=misttest_1d.nif:4\n";
        config = Config::Load(path);
        REQUIRE(config);
        CHECK(config->ribbonProbe == (value >= 1 && value <= 5 ? static_cast<RibbonProbe>(value) : RibbonProbe::Off));
        CHECK(config->ribbonProbeGeometry == (value == 5 ? "misttest_1d.nif:4" : ""));
    }
    std::ofstream(path) << "[SkyrimNanite]\nRibbonProbe=5\nRibbonProbeGeometry=\n";
    config = Config::Load(path);
    REQUIRE(config);
    CHECK(config->ribbonProbe == RibbonProbe::Off);
}

TEST_CASE("The shipped INI picks settings for the renderer and the build, and the player's choices win") {
    const auto shipped = std::filesystem::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini";
    const auto own = std::filesystem::current_path() / ("skse-own-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{own};
    auto enb = Config::Load(shipped, own, {true, false});
    REQUIRE(enb);
    CHECK(enb->enbLighting);
    CHECK(enb->enbShading);
    CHECK(enb->groundShadows);
    CHECK_FALSE(enb->enableGrassLod);
    CHECK(enb->grassFullDistance == 20000.f);
    CHECK(enb->grassMaxDistance == 47000.f);
    CHECK(enb->grassBrightness == 1.f);
    CHECK(enb->grassSaturation == 1.f);
    CHECK(enb->treeBrightness == 1.f);
    CHECK(enb->treeSaturation == 1.f);
    CHECK(enb->objectBrightness == 1.f);
    CHECK(enb->objectSaturation == 1.f);
    CHECK_FALSE(enb->tightCityExteriorFootprint);
    CHECK(enb->opaqueDetail == 2);
    CHECK(enb->doubleTriangleCapacity);
    CHECK(enb->compactWorkBuffers);
    CHECK((enb->sceneDepthHiZ && enb->terrainShadows && enb->matchImageFog && enb->preserveNativeDepthTies));
    CHECK(enb->menuKey == Hotkey{VK_HOME, false, true, false});
    CHECK(enb->toggleKey == Hotkey{VK_F9, true, true, false});
    CHECK(enb->evenGroundNoise);
    // Nothing that is only tried out ships switched on.
    CHECK_FALSE((enb->nativeLighting || enb->nativeDetail || enb->wideDetail || enb->landSurface || enb->walkTrace));
    CHECK_FALSE(enb->virtualTerrain);
    const auto plain = Config::Load(shipped, own, {false, true});
    REQUIRE(plain);
    CHECK_FALSE((plain->enbLighting || plain->enbShading || plain->groundShadows || plain->nativeLighting));
    const auto cs = Config::Load(shipped, own, {false, false, true});
    REQUIRE(cs);
    CHECK(cs->nativeLighting);
    CHECK_FALSE((cs->groundShadows || cs->enbShading || cs->enbLighting));
    CHECK_FALSE(Config::Load(shipped, own, {true, false, true})->nativeLighting);
    std::ofstream(own) << "[SkyrimNanite]\nNativeLighting=false\n";
    CHECK_FALSE(Config::Load(shipped, own, {false, false, true})->nativeLighting);
    CHECK(plain->enableGrassLod);
    CHECK(plain->grassFullDistance == 0.f);
    CHECK(plain->sceneDepthHiZ);
    std::ofstream(own) << "[SkyrimNanite]\nGroundShadows=false\nGrassMaxDistance=20480\nMenuKey=Home\nEvenGroundNoise=false\n";
    const auto chosen = Config::Load(shipped, own, {true, false});
    REQUIRE(chosen);
    CHECK_FALSE(chosen->groundShadows);
    CHECK(chosen->enbLighting);
    CHECK(chosen->grassMaxDistance == 20480.f);
    CHECK(chosen->menuKey == Hotkey{VK_HOME});
    CHECK_FALSE(chosen->evenGroundNoise);
    for (const float brightness : {0.25f, 0.5f, 1.5f, 2.f}) {
        std::ofstream(own) << "[SkyrimNanite]\nGrassBrightness=" << brightness << '\n';
        const auto adjusted = Config::Load(shipped, own, {true, false});
        REQUIRE(adjusted);
        CHECK(adjusted->grassBrightness == brightness);
    }
    std::ofstream(own) << "[SkyrimNanite]\nSoftwareRaster=true\nGrassBrightness=1.35\n"
                          "GrassSaturation=0.65\nTreeBrightness=0.85\nTreeSaturation=1.45\n"
                          "ObjectBrightness=1.25\nObjectSaturation=0.75\n"
                          "DebugSplit=.42\nDebugSplitFeatherPx=300\nDebugSplitSweep=true\n";
    const auto combined = Config::Load(shipped, own, {true, false});
    REQUIRE(combined);
    CHECK(combined->debugMode == 0); // Selecting a debug view is still session only.
    CHECK(combined->softwareRaster);
    CHECK(combined->grassBrightness == 1.35f);
    CHECK(combined->grassSaturation == 0.65f);
    CHECK(combined->treeBrightness == 0.85f);
    CHECK(combined->treeSaturation == 1.45f);
    CHECK(combined->objectBrightness == 1.25f);
    CHECK(combined->objectSaturation == 0.75f);
    CHECK(combined->BenchmarkPreset() != enb->BenchmarkPreset());
    CHECK(combined->debugSplit == .42f);
    CHECK(combined->debugSplitFeatherPx == 300.f);
    CHECK(combined->debugSplitSweep);
    // Neutral ObjectBrightness/ObjectSaturation keep BenchmarkPreset invariant; non-neutral changes it.
    std::ofstream(own) << "[SkyrimNanite]\nObjectBrightness=1.0\nObjectSaturation=1.0\n";
    const auto neutralObj = Config::Load(shipped, own, {true, false});
    REQUIRE(neutralObj);
    CHECK(neutralObj->objectBrightness == 1.f);
    CHECK(neutralObj->objectSaturation == 1.f);
    CHECK(neutralObj->BenchmarkPreset() == enb->BenchmarkPreset());
    std::ofstream(own) << "[SkyrimNanite]\nObjectBrightness=1.2\nObjectSaturation=0.8\n";
    const auto tunedObj = Config::Load(shipped, own, {true, false});
    REQUIRE(tunedObj);
    CHECK(tunedObj->objectBrightness == 1.2f);
    CHECK(tunedObj->objectSaturation == 0.8f);
    CHECK(tunedObj->BenchmarkPreset() != enb->BenchmarkPreset());
    // Undo my changes saves an empty user INI, then reads the shipped settings again.
    std::ofstream(own).close();
    const auto reset = Config::Load(shipped, own, {true, false});
    REQUIRE(reset);
    CHECK(reset->grassBrightness == 1.f);
    CHECK(reset->grassSaturation == 1.f);
    CHECK(reset->treeBrightness == 1.f);
    CHECK(reset->treeSaturation == 1.f);
    CHECK(reset->objectBrightness == 1.f);
    CHECK(reset->objectSaturation == 1.f);
    CHECK_FALSE(reset->softwareRaster);
    CHECK(reset->debugSplit == 0.f);
    CHECK(reset->debugSplitFeatherPx == 0.f);
    CHECK_FALSE(reset->debugSplitSweep);
    CHECK(reset->BenchmarkPreset() == enb->BenchmarkPreset());
}

TEST_CASE("SkyrimNanite_Custom.ini wins over the shipped INI, and the panel's choices win over both", "[config]") {
    namespace fs = std::filesystem;
    struct Folder {
        fs::path path = fs::current_path() / ("custom-ini-" + std::to_string(GetCurrentProcessId()));
        ~Folder() { std::error_code ec; fs::remove_all(path, ec); }
    } folder;
    const auto text = [](const fs::path& file) {
        std::ifstream in(file, std::ios::binary);
        return std::string{std::istreambuf_iterator<char>(in), {}};
    };
    const auto shipped = fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini";
    CHECK(CustomIni(L"D:/Data/SKSE/Plugins/SkyrimNanite.ini") == L"D:/Data/SKSE/Plugins/SkyrimNanite_Custom.ini");
    CHECK(CustomIni({}).empty());
    CHECK_FALSE(fs::exists(CustomIni(shipped))); // A release with this file would replace the user's.

    const auto ini = folder.path / "Data/SkyrimNanite.ini", custom = CustomIni(ini);
    const auto own = folder.path / "user/profile.ini"; // Nobody has made this folder yet.
    fs::create_directories(ini.parent_path());
    fs::copy_file(shipped, ini);
    const auto load = [&] {
        auto config = Config::Load(ini, own, {.enb = true});
        REQUIRE(config);
        return *config;
    };
    const auto before = load();
    CHECK(before.grassBrightness == 1.f);
    CHECK(before.groundShadows);

    const std::string mine = "; my values\r\n[SkyrimNanite]\r\nGrassBrightness=1.4\r\nGroundShadows=false\r\nToggleKey=Ctrl+F6\r\n"
                             "GrassMaxDistance=auto\r\n[Cache]\r\nCachePath=D:\\Mine\r\n";
    std::ofstream(custom, std::ios::binary) << mine;
    auto config = load();
    CHECK(config.grassBrightness == 1.4f);
    CHECK_FALSE(config.groundShadows);
    CHECK(config.toggleKey == Hotkey{VK_F6, true, false, false});
    CHECK(config.grassMaxDistance == 47000.f); // auto means the same in every file.
    CHECK(config.enbLighting);                 // Not in the file, so as shipped.
    CHECK(config.menuKey == before.menuKey);

    // Saving from the panel. An update may replace the first file, and the second is the user's alone.
    const std::vector<Config::Change> first{{"SkyrimNanite", "GrassBrightness", "0.80"}, {"Cache", "Detail", "high"}};
    REQUIRE(Config::Save(own, first));
    CHECK(load().grassBrightness == .8f);
    CHECK_FALSE(load().groundShadows);
    const std::vector<Config::Change> second{{"SkyrimNanite", "GroundShadows", "true"}};
    REQUIRE(Config::Save(own, second));
    CHECK(load().groundShadows);
    CHECK(load().grassBrightness == .8f); // Earlier choices stay.
    CHECK(text(custom) == mine);
    CHECK(text(ini) == text(shipped));
    const std::vector<Config::Change> back{{"SkyrimNanite", "GrassBrightness", ""}};
    REQUIRE(Config::Save(own, back));
    CHECK(load().grassBrightness == 1.4f);

    // Only explicit panel choices override the shipped experimental defaults.
    const std::vector<Config::Change> experimental{
        {"SkyrimNanite", "ActiveCellWhitelist", "true"}, {"SkyrimNanite", "NaniteBitstreamCompression", "true"},
        {"SkyrimNanite", "CompressedVramPool", "true"},
        {"SkyrimNanite", "NaniteShadowLod", "true"},
        {"SkyrimNanite", "EnableShadowCascadeBatching", "true"}, {"SkyrimNanite", "NaniteVsmPageCache", "true"},
        {"SkyrimNanite", "NaniteShadowSwRaster", "true"}};
    for (const auto& choice : experimental) CHECK(text(own).find(choice.key) == std::string::npos);
    REQUIRE(Config::Save(own, experimental));
    config = load();
    CHECK(config.activeCellWhitelist);
    CHECK(config.naniteBitstreamCompression);
    CHECK(config.compressedVramPool);
    CHECK_FALSE(config.activeCellWhitelistCensus);
    CHECK(config.naniteShadowLod);
    CHECK(config.enableShadowCascadeBatching);
    CHECK(config.naniteVsmPageCache);
    CHECK(config.naniteShadowSwRaster);
    CHECK(text(ini) == text(shipped));
    CHECK(text(custom) == mine);

    // Undo my changes goes back to the user's file, not past it.
    REQUIRE(Config::Save(own, {}, true));
    config = load();
    CHECK_FALSE(config.activeCellWhitelist);
    CHECK_FALSE(config.naniteBitstreamCompression);
    CHECK_FALSE(config.compressedVramPool);
    CHECK_FALSE(config.naniteShadowLod);
    CHECK_FALSE(config.enableShadowCascadeBatching);
    CHECK_FALSE(config.naniteVsmPageCache);
    CHECK_FALSE(config.naniteShadowSwRaster);
    CHECK(config.grassBrightness == 1.4f);
    CHECK_FALSE(config.groundShadows);
    CHECK(text(custom) == mine);
    // It does not stand in for a missing INI.
    fs::remove(ini);
    CHECK_FALSE(Config::Load(ini, own));
    fs::copy_file(shipped, ini);
    fs::remove(custom);
    CHECK(load().BenchmarkPreset() == before.BenchmarkPreset());
}

TEST_CASE("Two keys open the settings, and the second gives way to an older one", "[config]") {
    const auto path = std::filesystem::current_path() / ("menu-keys-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    const auto load = [&](std::string_view keys) {
        std::ofstream(path) << "[SkyrimNanite]\n" << keys;
        auto config = Config::Load(path);
        REQUIRE(config);
        return *config;
    };
    const Hotkey home{VK_HOME, false, true, false}, compact{'N', true, true, false};
    for (const auto& c : {Config{}, load(""), *Config::Load(std::filesystem::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini")}) {
        CHECK(c.menuKey == home);
        CHECK(c.compactMenuKey == compact);
        CHECK(c.MenuKeys() == "Shift+Home or Ctrl+Shift+N");
    }
    CHECK(load("CompactMenuKey=Alt+Shift+P\n").compactMenuKey == Hotkey{'P', false, true, true});
    CHECK(load("CompactMenuKey=nonsense\n").compactMenuKey == compact);
    CHECK(load("CompactMenuKey=none\n").MenuKeys() == "Shift+Home");
    CHECK(load("MenuKey=none\n").MenuKeys() == "Ctrl+Shift+N");
    CHECK(load("MenuKey=none\nCompactMenuKey=none\n").MenuKeys().empty());
    // Someone may have these keys in use since before there was a second one.
    CHECK(load("MenuKey=Ctrl+Shift+N\n").MenuKeys() == "Ctrl+Shift+N");
    const auto taken = load("ToggleKey=Ctrl+Shift+N\n");
    CHECK(taken.toggleKey == compact);
    CHECK(taken.compactMenuKey == Hotkey{});
    CHECK(load("ToggleKey=Shift+Home\n").toggleKey == Hotkey{});

    // A keyboard with these keys down.
    std::vector<int> keys;
    const auto down = [&](int key) { return std::ranges::find(keys, key) != keys.end(); };
    bool homeHeld{}, compactHeld{};
    const auto press = [&](std::vector<int> now) {
        keys = std::move(now);
        const bool first = home.Pressed(down, homeHeld), second = compact.Pressed(down, compactHeld);
        return std::pair{first, second};
    };
    using Result = std::pair<bool, bool>;
    CHECK(press({VK_SHIFT, VK_HOME}) == Result{true, false});
    CHECK(press({VK_SHIFT, VK_HOME}) == Result{false, false}); // Once for each press.
    CHECK(press({VK_SHIFT}) == Result{false, false});
    CHECK(press({VK_SHIFT, VK_HOME}) == Result{true, false});
    CHECK(press({}) == Result{false, false});
    CHECK(press({VK_CONTROL, VK_SHIFT}) == Result{false, false});
    CHECK(press({VK_CONTROL, VK_SHIFT, 'N'}) == Result{false, true});
    CHECK(press({}) == Result{false, false});
    // Other modifiers belong to other mods. Adding the right ones later is no new press.
    for (const auto& other : std::vector<std::vector<int>>{{'N'}, {VK_SHIFT, 'N'}, {VK_CONTROL, 'N'}, {VK_CONTROL, VK_SHIFT, VK_MENU, 'N'},
                                                           {VK_HOME}, {VK_CONTROL, VK_SHIFT, VK_HOME}, {VK_SHIFT, VK_MENU, VK_HOME}}) {
        CHECK(press(other) == Result{false, false});
        CHECK(press({VK_CONTROL, VK_SHIFT, other.back()}) == Result{false, false});
        CHECK(press({}) == Result{false, false});
    }
    bool held{};
    keys = {0};
    CHECK_FALSE(Hotkey{}.Pressed(down, held)); // A key that is switched off.
}

TEST_CASE("Hotkeys are read as they are written", "[hotkey]") {
    CHECK(Hotkey::Parse("Shift+F10") == Hotkey{VK_F10, false, true, false});
    CHECK(Hotkey::Parse(" ctrl + alt + n ") == Hotkey{'N', true, false, true});
    CHECK(Hotkey::Parse("Insert") == Hotkey{VK_INSERT});
    CHECK(Hotkey::Parse("none") == Hotkey{});
    for (const auto* wrong : {"", "Shift", "F25", "F0", "F1x", "Shift+Q+W", "Escape", "LeftClick", "Ctrl+none",
                              "none+Q", "Shift++I", "N+", "Alt+alt+X", "H ome", "F 1", "Ctrl+Shift+Alt"})
        CHECK_FALSE(Hotkey::Parse(wrong));
    for (const auto* text : {"Shift+F10", "Ctrl+Shift+Alt+F24", "Home", "7", "none"}) CHECK(Hotkey::Parse(text)->Text() == text);
    for (int vk = 1; vk <= 255; ++vk) {
        if (!Hotkey::Supported(vk)) {
            CHECK(Hotkey{vk}.Text() == "none");
            continue;
        }
        for (unsigned mods = 0; mods < 8; ++mods) {
            Hotkey key{vk, bool(mods & 1), bool(mods & 2), bool(mods & 4)};
            CHECK(Hotkey::Parse(key.Text()) == key);
        }
    }
}

TEST_CASE("Shortcut capture consumes the finishing press until release", "[hotkey][panel]") {
    CHECK(ShortcutCapture::VirtualKey(0x01) == VK_ESCAPE);
    CHECK(ShortcutCapture::VirtualKey(0xC7) == VK_HOME);
    CHECK(ShortcutCapture::VirtualKey(0xCF) == VK_END);
    CHECK(ShortcutCapture::VirtualKey(0xD2) == VK_INSERT);
    for (const auto scan : {0x47, 0x4F, 0x52})
        CHECK_FALSE(Hotkey::Supported(ShortcutCapture::VirtualKey(scan)));
    CHECK(ShortcutCapture::ScanCode(VK_HOME) == 0xC7);
    CHECK(ShortcutCapture::ScanCode(VK_END) == 0xCF);
    CHECK(ShortcutCapture::ScanCode(VK_INSERT) == 0xD2);
    for (int vk : {VK_F1, VK_F9, VK_F12, int('N'), int('7')})
        CHECK(ShortcutCapture::VirtualKey(ShortcutCapture::ScanCode(vk)) == vk);
    for (const auto scan : {0x1D, 0x9D, 0x2A, 0x36, 0x38, 0xB8}) {
        const int vk = ShortcutCapture::VirtualKey(scan);
        CHECK((vk == VK_SHIFT || vk == VK_MENU || vk == VK_CONTROL));
    }
    ShortcutCapture capture;
    Config config;
    capture.Start(0);
    CHECK(capture.BlockActions());
    for (int mod : {VK_SHIFT, VK_MENU, VK_CONTROL}) {
        capture.Press({mod});
        CHECK_FALSE(capture.Collect(config));
        CHECK(capture.error == nullptr);
    }
    capture.Press({'K', true, false, true});
    capture.Press({'S'}); // One event batch can contain multiple key-downs.
    REQUIRE(capture.BlockActions());
    auto change = capture.Collect(config);
    REQUIRE(change);
    CHECK(std::string_view(change->key) == "MenuKey");
    CHECK(change->value == "Ctrl+Alt+K");
    config.menuKey = *Hotkey::Parse(change->value);
    bool held{};
    const auto poll = [&](bool pressed) {
        const bool blocked = capture.BlockActions();
        const auto down = [&](int vk) { return vk == VK_CONTROL || vk == VK_MENU || (vk == 'K' && pressed); };
        return config.menuKey.Pressed(down, held) && !blocked;
    };
    CHECK_FALSE(poll(true));
    CHECK_FALSE(poll(true));
    CHECK_FALSE(poll(false));
    CHECK(poll(true));
    capture.Start(1);
    capture.Press({VK_ESCAPE});
    CHECK_FALSE(capture.Collect(config));
    CHECK_FALSE(capture.BlockActions());
    capture.Start(2);
    capture.Press({'Q'});
    capture.Cancel();
    CHECK_FALSE(capture.Collect(config));
}

TEST_CASE("Shortcut capture rejects collisions and allows a retry", "[hotkey][panel]") {
    ShortcutCapture capture;
    Config config;
    capture.Start(1);
    const auto reject = [&](Hotkey key) {
        capture.Press(key);
        CHECK_FALSE(capture.Collect(config));
        CHECK(capture.error != nullptr);
        CHECK(capture.BlockActions());
    };
    reject(config.menuKey);
    reject(config.toggleKey);
    reject({VK_LBUTTON});
    reject({'E'});
    reject({'7'});
    reject({VK_F4, false, false, true});
    for (int vk : ShortcutCapture::runtimeKeys)
        if (vk != VK_F9) reject({vk, true, true, true});
    config.hotkeysRequireCtrlShift = false;
    for (int vk : {VK_F8, VK_F9, VK_F10}) reject({vk});
    capture.Press({VK_F6});
    const auto fnKey = capture.Collect(config);
    REQUIRE(fnKey);
    CHECK(fnKey->value == "F6");
    capture.Start(1);
    capture.Press({'N', true, false, false});
    const auto retry = capture.Collect(config);
    REQUIRE(retry);
    CHECK(retry->value == "Ctrl+N");
    CHECK(capture.error == nullptr);
}

namespace {
struct ExclusionFolder {
    std::filesystem::path root = std::filesystem::current_path() / ("exclusions-" + std::to_string(GetCurrentProcessId()));
    ExclusionFolder() { REQUIRE(std::filesystem::create_directory(root)); }
    ~ExclusionFolder() { std::error_code ec; std::filesystem::remove_all(root, ec); }

    // A tiny SWLD/SMAN fixture exercises the same validations as a packaged
    // world, with no game files or external texture dependencies.
    void Save(const snan::world::ScannedWorldspace& scan, std::vector<snan::SnanAsset> assets) const {
        using namespace snan;
        REQUIRE(scan.meshes.size() == assets.size());
        world::SaveSwldFile(root / "world.swld", scan);
        REQUIRE(std::filesystem::create_directory(root / "meshes"));
        pipeline::io::Writer writer(root / "world.sman");
        writer.number(0x4e414d53u);
        writer.number(1u);
        writer.number(std::uint32_t(assets.size()));
        std::uint64_t hash = 100;
        for (auto& asset : assets) {
            asset.sourceHash = hash++;
            const auto file = std::format("meshes/{:016x}-rest.snan", asset.sourceHash);
            REQUIRE(SaveSnanFile(root / file, asset));
            writer.number(0u);
            writer.number(asset.sourceHash);
            writer.number(7ull);
            writer.number(std::uint64_t(asset.packedTriangles.size()));
            writer.number(std::uint64_t(std::filesystem::file_size(root / file)));
            writer.number(std::uint32_t(asset.submeshes.size()));
            writer.number(std::uint32_t(asset.clusters.size()));
            writer.string(file);
            writer.string("");
            writer.number(1u);
            writer.string("textures\\valid.dds");
            writer.number(0u);
        }
        writer.finish();
        pipeline::SnanTextureAtlas atlas;
        atlas.sliceSize = 1;
        atlas.paths = {"", "textures\\valid.dds"};
        atlas.pixels.resize(8, 255);
        atlas.Save(root / "diffuse.satl");
    }

    bool Load(snan::viewer::Scene& scene, const snan::viewer::RealTamrielLoadOptions& options, std::string& error) const {
        return snan::viewer::BuildRealTamrielScene(root / "world.swld", root / "world.sman", root / "diffuse.satl",
                                                   scene, nullptr, &error, options);
    }
};

struct SceneLogs {
    std::shared_ptr<spdlog::sinks::ringbuffer_sink_mt> sink = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(128);
    SceneLogs() { spdlog::default_logger()->sinks().push_back(sink); }
    ~SceneLogs() { spdlog::default_logger()->sinks().pop_back(); }
    auto Count(std::string_view part) const {
        return std::ranges::count_if(sink->last_formatted(), [&](const auto& s) { return s.contains(part); });
    }
};
}

TEST_CASE("Exclusions combine repeated keys and lists without changing normal INI precedence", "[config][exclusions]") {
    ExclusionFolder folder;
    const auto ini = folder.root / "SkyrimNanite.ini";
    std::ofstream(ini) << "[SkyrimNanite]\nEnabled=true\nExcludeNif=ignored.nif\n";
    const auto initial = Config::Load(ini);
    REQUIRE(initial);
    CHECK_FALSE(initial->exclusions);
    std::ofstream(CustomIni(ini)) <<
        "[Exclusions]\n; ExcludeNif=ignored.nif\nExcludeNif=Meshes\\Landscape/Trees\\MyBadTree.NIF, BadBush; ; \n"
        "excludenif=wrhouse??.nif; meshes/trees/*pine*.nif\n"
        "ExcludeBaseFormID=0004620F, 0Xfe012ABC; 0; 0x; -1; 123456789; ca00tail\n"
        "ExcludeRefFormID=0x00000d12; 123g; 0; 100000000\n"
        "[SkyrimNanite]\nEnabled=false\n";
    std::ofstream(folder.root / "SkyrimNanite_Exclude.ini") <<
        "\xef\xbb\xbf[exclusions]\nExcludeNif=BADBUSH, Other Tree.nif\n"
        "ExcludeBase=4620f\nExcludeRef=00000D12, ffffFFFF\nExcludeRef=ACE\n"
        "[SkyrimNanite]\nEnabled=true\n";
    const auto config = Config::Load(ini);
    REQUIRE(config);
    CHECK_FALSE(config->enabled);
    REQUIRE(config->exclusions);
    const auto& rules = *config->exclusions;
    CHECK(rules.Size() == 10);
    CHECK(rules.MatchesNif("meshes/landscape\\trees/mybadtree.nif"));
    CHECK_FALSE(rules.MatchesNif("meshes/mod/mybadtree.nif"));
    CHECK(rules.MatchesNif("meshes/mod/mybadbush02.nif"));
    CHECK(rules.MatchesNif("MESHES\\Other Tree.NIF"));
    CHECK(rules.MatchesNif("meshes/trees/snow/whitePine42.nif"));
    CHECK_FALSE(rules.MatchesNif("meshes/trees/pine.nif.bak"));
    CHECK(rules.MatchesNif("meshes\\architecture\\WRHOUSE12.NIF"));
    CHECK_FALSE(rules.MatchesNif("meshes\\architecture\\wrhouse1.nif"));
    CHECK_FALSE(rules.MatchesNif("ignored.nif"));
    CHECK(rules.MatchesBase(0x4620f));
    CHECK(rules.MatchesBase(0xfe012abcu));
    CHECK_FALSE(rules.MatchesBase(0xabc));
    CHECK_FALSE(rules.MatchesRef(0x4620f));
    CHECK_FALSE(rules.MatchesBase(0xd12));
    CHECK(rules.MatchesRef(0xd12));
    CHECK(rules.MatchesRef(0xace));
    CHECK(rules.MatchesRef(0xffffffffu));
    CHECK_FALSE(rules.MatchesRef(0));
    CHECK_FALSE(rules.MatchesBase(0));
    CHECK_FALSE(rules.MatchesRef(0x123));
    CHECK_FALSE(rules.ExcludeTrees());

    // ExcludeTrees=true excludes all FormType::Tree placements (last file wins).
    std::ofstream(CustomIni(ini)) << "[Exclusions]\nExcludeTrees=true\n";
    std::ofstream(folder.root / "SkyrimNanite_Exclude.ini") << "[Exclusions]\nExcludeNif=other.nif\n";
    const auto withTreesOff = Config::Load(ini);
    REQUIRE(withTreesOff);
    REQUIRE(withTreesOff->exclusions);
    CHECK(withTreesOff->exclusions->ExcludeTrees());
    CHECK(withTreesOff->exclusions->Size() == 2);
    CHECK_FALSE(withTreesOff->suppressVanillaTreeLOD);
    std::ofstream(CustomIni(ini), std::ios::app) << "[SkyrimNanite]\nSuppressVanillaTreeLOD=true\n";
    CHECK_FALSE(Config::Load(ini)->suppressVanillaTreeLOD);

    std::ofstream(folder.root / "SkyrimNanite_Exclude.ini") << "[Exclusions]\nExcludeTrees=false\n";
    const auto overridden = Config::Load(ini);
    REQUIRE(overridden);
    CHECK_FALSE(overridden->exclusions);
}

TEST_CASE("Panel shortcuts and tree ownership persist over overrides and undo cleanly", "[hotkey][panel][exclusions]") {
    ExclusionFolder folder;
    const auto ini = folder.root / "SkyrimNanite.ini", own = folder.root / "profile.ini";
    std::ofstream(ini) << "[SkyrimNanite]\nSuppressVanillaTreeLOD=true\n";
    std::ofstream(CustomIni(ini)) << "[SkyrimNanite]\nMenuKey=Alt+P\n[Exclusions]\nExcludeTrees=true\n";
    std::ofstream(folder.root / "SkyrimNanite_Exclude.ini") << "[Exclusions]\nExcludeTrees=false\nExcludeRef=123\n";
    const auto read = [&] {
        const auto c = Config::Load(ini, own);
        REQUIRE(c);
        REQUIRE(c->exclusions);
        CHECK(c->exclusions->MatchesRef(0x123));
        return *c;
    };
    const auto original = read();
    CHECK_FALSE(original.ExcludesTrees());
    CHECK(original.LodFilter(true, 1, 2) == 3);
    ShortcutCapture capture;
    const std::array shortcuts{Hotkey{'B', true}, Hotkey{VK_END, false, true, true}, Hotkey{VK_F6, true, true}};
    std::vector<Config::Change> changes;
    for (std::size_t i = 0; i < shortcuts.size(); ++i) {
        capture.Start(i);
        capture.Press(shortcuts[i]);
        auto edit = capture.Collect(original);
        REQUIRE(edit);
        changes.push_back(*edit);
    }
    changes.push_back({"Exclusions", "ExcludeTrees", "true"});
    REQUIRE(Config::Save(own, changes));
    auto changed = read();
    CHECK(changed.menuKey == shortcuts[0]);
    CHECK(changed.compactMenuKey == shortcuts[1]);
    CHECK(changed.toggleKey == shortcuts[2]);
    CHECK(changed.ExcludesTrees());
    CHECK_FALSE(changed.suppressVanillaTreeLOD);
    CHECK(changed.LodFilter(false, 1, 2) == 0);
    CHECK(changed.LodFilter(true, 1, 2) == 1);
    CHECK(changed.DrawFilterReady(changed.LodFilter(true, 1, 2), 1, 2));
    changed.RestrictToStereoSurfaces();
    CHECK(changed.MenuKeys().empty());
    CHECK(changed.LodFilter(true, 1, 2) == 1);
    changes.clear();
    for (const auto* name : ShortcutCapture::keys) changes.push_back({"SkyrimNanite", name, ""});
    REQUIRE(Config::Save(own, changes));
    CHECK(read().MenuKeys() == original.MenuKeys());
    CHECK(read().toggleKey == original.toggleKey);
    CHECK(read().ExcludesTrees());
    std::ofstream(folder.root / "SkyrimNanite_Exclude.ini", std::ios::app) << "ExcludeTrees=true\n";
    const std::array restore{Config::Change{"Exclusions", "ExcludeTrees", "false"}};
    REQUIRE(Config::Save(own, restore));
    CHECK(read().LodFilter(true, 1, 2) == 3);
    REQUIRE(Config::Save(own, {}, true));
    CHECK(read().ExcludesTrees());
    CHECK(read().LodFilter(true, 1, 2) == 1);
}

TEST_CASE("Exclusions filter placements, city houses and their FX without dropping shared geometry",
          "[exclusions][city-house][fx]") {
    using namespace snan;
    using Rules = viewer::ExclusionRules;
    ExclusionFolder folder;
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.meshes = {{"meshes\\architecture\\whiterun\\wrbuildings\\wrhouseexample01.nif"},
                   {"meshes\\landscape\\fixture.nif"}, {"meshes\\other.nif"}};
    scan.instances = {{0x901, 0x820, 0, 60}, {0x902, 0x821, 1, 60}, {0x903, 0x822, 2, 60}, {0x904, 0x823, 2, 60}};
    world::WorldInstance child{0x910, 0x820, 0, 0x1a26f};
    child.pos = {1800.f, 1400.f, -12.f};
    scan.cityHouses = {{child, 0x901, 100}};
    auto tower = viewer::GenerateProceduralAsset(viewer::ProceduralShape::Tower, 2u, 12u);
    for (auto& mat : tower.materials) mat.diffusePath = "textures\\valid.dds";
    auto land = tower;
    land.materials[0].diffusePath = "textures\\missing.dds";
    folder.Save(scan, {tower, land, tower});
    const auto manifest = pipeline::LoadWorldCookManifest(folder.root / "world.sman");
    pipeline::SaveLandscapeTextures(folder.root / "world.smtl",
        {{0x821, 1, 101, 0, 2, "textures\\valid.dds", "textures\\valid_n.dds"}}, scan, manifest);
    world::FxCatalog fx;
    fx.worldspaceFormId = 60;
    fx.materials.emplace_back();
    fx.vertices.resize(3);
    fx.indices = {0, 1, 2};
    fx.submeshes.push_back({0, 0, 3, 0, 3});
    fx.assets.push_back({0, std::uint32_t(world::DistantFxKind::Window), 0, 1});
    for (const auto ref : {0x901u, 0x901u, 0x902u, 0x903u, 0x904u, 0x910u, 0x920u, 0u})
        fx.instances.push_back({ref});
    world::SaveFxCatalog(folder.root / "world.sfx", fx);
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    viewer::Scene scene;
    std::string error;
    REQUIRE(folder.Load(scene, options, error));
    REQUIRE(scene.instances.size() == 5);
    REQUIRE(scene.fx);
    CHECK(*scene.fx == fx);
    CHECK((scene.assets[1].materials[0].flags & viewer::kMissingDiffuse) != 0);
    CHECK((scene.assets[1].materials[2].flags & viewer::kMissingDiffuse) == 0);
    auto rules = std::make_shared<Rules>();
    rules->Add(Rules::Kind::Nif, "wrhouse*.nif, landscape/fixture");
    rules->Add(Rules::Kind::Base, "822");
    rules->Add(Rules::Kind::Ref, "920");
    options.exclusions = rules;
    for (bool disk : {false, true}) {
        SceneLogs logs;
        options.diskBackedGeometry = disk;
        REQUIRE(folder.Load(scene, options, error));
        REQUIRE(scene.instances.size() == 1);
        CHECK(scene.instances.front().formId == 0x904);
        CHECK(scene.assets.size() == 3);
        CHECK(scene.requiredLandscapeNormals.size() == 1);
        REQUIRE(scene.fx);
        REQUIRE(scene.fx->instances.size() == 2);
        CHECK(scene.fx->instances[0].formId == 0x904);
        CHECK(scene.fx->instances[1].formId == 0);
        CHECK(logs.Count("[Exclusions]") == 1);
        CHECK(logs.Count("rules=4 placementsSkipped=4 distantFxSkipped=6") == 1);
    }
    // A skipped child need not pass the standalone source/material check.
    scan.cityHouses.front().sourceHash ^= 1;
    world::SaveSwldFile(folder.root / "world.swld", scan);
    options.exclusions.reset();
    REQUIRE_FALSE(folder.Load(scene, options, error));
    CHECK(error.contains("Standalone house"));
    rules = std::make_shared<Rules>();
    rules->Add(Rules::Kind::Ref, "910,904");
    options.exclusions = rules;
    REQUIRE(folder.Load(scene, options, error));
    REQUIRE(scene.instances.size() == 3);
    CHECK(scene.instances.front().formId == 0x901);
    CHECK(scene.instances.back().formId == 0x903);
    REQUIRE(scene.fx);
    CHECK(scene.fx->instances.size() == 6);
}

TEST_CASE("ExcludeTrees skips FormType::Tree placements while keeping statics", "[exclusions][trees]") {
    using namespace snan;
    using Rules = viewer::ExclusionRules;
    ExclusionFolder folder;
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.meshes = {{"meshes\\landscape\\trees\\pine01.nif", world::FormType::Tree},
                   {"meshes\\landscape\\rocks\\rock01.nif", world::FormType::Static}};
    scan.instances = {{0x901, 0x820, 0, 60}, {0x902, 0x821, 1, 60}, {0x903, 0x822, 0, 60}};
    scan.instances[0].type = world::FormType::Tree;
    scan.instances[1].type = world::FormType::Static;
    // A static reuses the first mesh. Its own placement type still wins.
    scan.instances[2].type = world::FormType::Static;
    auto asset = viewer::GenerateProceduralAsset(viewer::ProceduralShape::Tower, 2u, 12u);
    for (auto& mat : asset.materials) mat.diffusePath = "textures\\valid.dds";
    folder.Save(scan, {asset, asset});
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    auto rules = std::make_shared<Rules>();
    rules->SetExcludeTrees(true);
    options.exclusions = rules;
    viewer::Scene scene;
    std::string error;
    REQUIRE(folder.Load(scene, options, error));
    REQUIRE(scene.instances.size() == 2);
    CHECK(scene.instances.front().formId == 0x902);
    CHECK(scene.instances.back().formId == 0x903);
    CHECK_FALSE(scene.instances.back().treePlacement);

    // Re-enable using the same cooked files. The native filter can only take
    // the tree bit back once the replacement is active.
    options.exclusions.reset();
    viewer::Scene restored;
    REQUIRE(folder.Load(restored, options, error));
    REQUIRE(restored.instances.size() == 3);
    CHECK(restored.instances.front().treePlacement);
    CHECK(restored.instances.front().formId == 0x901);
    CHECK(Config{}.LodFilter(false, 1, 2) == 0);
    CHECK(Config{}.LodFilter(true, 1, 2) == 3);
}

TEST_CASE("Even overlapping NIF, base and REFR exclusions preserve all six SPAR quest trees", "[exclusions][quest-tree]") {
    using namespace snan;
    using Rules = viewer::ExclusionRules;
    ExclusionFolder folder;
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.loadOrderHash = 123;
    scan.meshes = {{"meshes\\winter.nif", world::FormType::Tree}, {"meshes\\summer.nif", world::FormType::Tree},
                   {"meshes\\little.nif", world::FormType::Tree}};
    scan.instances = {{0x901, 0x822, 2, 60}};
    scan.instances.front().type = world::FormType::Tree;
    auto tree = viewer::GenerateProceduralAsset(viewer::ProceduralShape::PineTree, 2u, 12u);
    tree.flags |= kAssetFlagFoliage;
    tree.materials[1].flags |= kMaterialFlagAlphaTest;
    for (auto& mat : tree.materials) mat.diffusePath = "textures\\valid.dds";
    folder.Save(scan, {tree, tree, tree});
    world::ParentCatalog parents;
    parents.loadOrderHash = scan.loadOrderHash;
    parents.worldspaceFormId = 60;
    parents.questMeshCount = 3;
    parents.owners = {{0, "skyrim.esm"}, {0xfe004000u, "the gildergreen grows.esp"}};
    constexpr std::array<unsigned, 6> slots{0, 1, 2, 2, 1, 1};
    constexpr std::array<float, 6> sizes{1, 1, 1, 1.3f, .62f, .82f};
    for (std::uint32_t i = 0; i < slots.size(); ++i) {
        const auto owner = i < 3 ? 0u : 0xfe004000u;
        const auto marker = owner + 0x830 + i, slot = slots[i];
        const auto hash = 100ull + slot;
        parents.parents.push_back({marker, 0x3bu, std::uint32_t(i != 0)});
        parents.questTrees.push_back({i, owner + 0x840 + i, 0x820u + slot, marker, slot, 0x1a26fu,
            owner, 0u, 0, 0, {500.f, 120.f, -3.f}, .5f, sizes[i], 0, hash, world::QuestPathHash(scan.meshes[slot].path, hash)});
    }
    world::SaveParentCatalog(folder.root / "world.spar", parents);
    auto rules = std::make_shared<Rules>();
    rules->Add(Rules::Kind::Nif, "*.nif");
    rules->Add(Rules::Kind::Base, "820,821,822");
    rules->Add(Rules::Kind::Ref, "840,FE004845");
    rules->SetExcludeTrees(true);
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    options.exclusions = rules;
    for (bool disk : {false, true}) {
        options.diskBackedGeometry = disk;
        viewer::Scene scene;
        std::string error;
        REQUIRE(folder.Load(scene, options, error));
        REQUIRE(scene.instances.size() == 6);
        CHECK(scene.worldExtent == 0.f);
        for (std::size_t i = 0; i < scene.instances.size(); ++i) {
            CHECK(scene.instances[i].questTree);
            CHECK(scene.instances[i].condition == 33 + i);
            CHECK(scene.instances[i].assetIndex == slots[i]);
        }
    }
}

TEST_CASE("Missing diffuse paths are logged once per mesh and texture, capped at 25", "[exclusions][atlas]") {
    using namespace snan;
    ExclusionFolder folder;
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.meshes = {{"meshes\\tree.nif"}};
    scan.instances = {{0x901, 0x820, 0, 60}};
    auto tree = viewer::GenerateProceduralAsset(viewer::ProceduralShape::PineTree, 2u, 12u);
    tree.materials[0].diffusePath = "textures\\valid.dds";
    tree.materials[1].diffusePath = "textures\\missing.dds";
    tree.materials.push_back(tree.materials.back());
    tree.materials.emplace_back();
    for (unsigned i = 0; i < 30; ++i)
        tree.materials.emplace_back().diffusePath = std::format("textures\\absent{}.dds", i);
    folder.Save(scan, {tree});
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    viewer::Scene scene;
    std::string error;
    SceneLogs logs;
    REQUIRE(folder.Load(scene, options, error));
    CHECK(logs.Count("[MissingDiffuse] mesh=") == 25);
    CHECK(logs.Count("mesh='meshes\\tree.nif' diffuse='textures\\missing.dds'") == 1);
    CHECK(logs.Count("diffuse='<empty>'") == 1);
    CHECK(logs.Count("slice=0 materials=33 uniquePairsShown=25") == 1);
    CHECK(logs.Count("rules=0 placementsSkipped=0 distantFxSkipped=0") == 1);
    CHECK(scene.assets.front().materials[0].flags == tree.materials[0].flags);
    CHECK(scene.assets.front().materials[1].flags == (tree.materials[1].flags | viewer::kMissingDiffuse));
}

TEST_CASE("Only failed slice-zero lookups hide cutouts or tint opaque surfaces", "[exclusions][atlas][gpu]") {
    using namespace snan;
    using namespace snan::viewer;
    auto renderer = std::make_unique<D3D11NaniteRenderer>();
    RendererConfig cfg;
    cfg.width = cfg.height = 96;
    cfg.chunkCapacity = cfg.candidateCapacity = cfg.survivorCapacity = 4096;
    cfg.visibleTriangleCapacity = cfg.grassChunkCapacity = 65536;
    std::string error;
    REQUIRE(renderer->Initialize(cfg, &error));
    Scene scene;
    auto& rock = scene.assets.emplace_back(GenerateProceduralAsset(ProceduralShape::Rock, 1, 12));
    REQUIRE(rock.materials.size() == 1);
    for (auto& vertex : rock.vertices) vertex.colorRgba8 = 0xffffffffu;
    auto& material = rock.materials.front();
    material.alphaThreshold = 0.f; // Missing alpha must discard even when clip(alpha - threshold) would pass.
    scene.instances.push_back({0, MakeInstanceTransform(0, 0, 0, 0, 1)});
    Camera camera;
    const auto& bounds = rock.boundingSphere;
    camera.position = {bounds[0], bounds[1] - 2.5f * bounds[3], bounds[2]};
    RenderSettings settings;
    settings.enableHiZ = settings.enableBackfaceCone = false;
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {"", "textures\\white.dds"};
    atlas.pixels.resize(8, 255);
    const auto views = atlas.UploadToD3D11TextureArrays(renderer->Device());
    const auto draw = [&](std::uint32_t flags, std::uint32_t slice, bool brown = false) {
        material.flags = flags | kMaterialFlagDoubleSided;
        material.baseColor[0] = brown ? .18f : 1.f;
        material.baseColor[1] = brown ? .17f : 1.f;
        material.baseColor[2] = brown ? .15f : 1.f;
        scene.assetDiffuseSlices = {{slice}};
        REQUIRE(UploadScene(*renderer, scene, &error));
        // Reuse white in bank two to exercise logical slice 2048 (physical 0).
        renderer->SetDiffuseAtlas(views[0].Get(), views[0].Get());
        renderer->RenderFrame(camera, settings);
        std::pair<std::vector<std::uint32_t>, std::vector<float>> frame;
        REQUIRE(renderer->ReadbackColorRgba8(frame.first));
        REQUIRE(renderer->ReadbackDepth(frame.second));
        return frame;
    };
    const auto white = draw(0, 0);
    REQUIRE(std::ranges::any_of(white.second, [](float z) { return z > 0.f; }));
    const auto tinted = draw(kMissingDiffuse, 0);
    CHECK(tinted.second == white.second);
    CHECK(tinted.first != white.first);
    CHECK(tinted.first == draw(0, 1, true).first);
    constexpr std::array<std::uint32_t, 4> modes{0, kMaterialFlagAlphaTest, kMaterialFlagFoliage,
                                                  kMaterialFlagAlphaTest | kMaterialFlagFoliage};
    for (const auto flags : modes) {
        CAPTURE(flags);
        if (flags) {
            const auto hidden = draw(flags | kMissingDiffuse, 0);
            CHECK(std::ranges::all_of(hidden.second, [](float z) { return z == 0.f; }));
        }
        const auto valid = draw(flags, 1);
        // The alpha bucket has a deliberate reverse-Z bias. Compare colour
        // and depth within each bucket, including the first overflow slice.
        REQUIRE(std::ranges::any_of(valid.second, [](float z) { return z > 0.f; }));
        CHECK((valid == draw(flags, 0)));
        CHECK((valid == draw(flags | kMissingDiffuse, 1)));
        CHECK((valid == draw(flags | kMissingDiffuse, 2048)));
    }
}

TEST_CASE("Unicode runtime caches reject broken diffuse data and skip old flight placements", "[atlas][birds]") {
    namespace fs = std::filesystem;
    using namespace snan;
    const auto temp = fs::current_path() / ("cache-test-" + std::to_string(GetCurrentProcessId()));
    REQUIRE(fs::create_directory(temp));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{temp};
    const auto cache = temp / L"François-Игрок-遊戲";
    const auto dir = cache / "0000003C";
    REQUIRE(fs::create_directories(dir));
    const auto data = temp / "Data";
    REQUIRE(fs::create_directories(data / "meshes/crow"));
    const auto nif = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    fs::copy_file(nif, data / "meshes/rock.nif");
    fs::copy_file(nif, data / "meshes/crow/flyingcrow.nif");
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(data);
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.meshes = {{"meshes\\rock.nif"}, {"meshes\\crow\\flyingcrow.nif", world::FormType::MovableStatic}};
    scan.instances = {{1, 101, 0, 60}, {2, 102, 1, 60}};
    scan.instances.back().type = world::FormType::MovableStatic;
    world::SaveSwldFile(dir / "world.swld", scan);
    pipeline::WorldCookManifest manifest;
    pipeline::CookWorld(scan, vfs, dir, {}, manifest);
    fs::copy_file(dir / "tamriel.sman", dir / "world.sman");
    REQUIRE_FALSE(manifest.diffusePaths.empty());
    auto backend = std::make_unique<NaniteRuntimeBackend>(data);
    backend->UseCache(cache, {});
    const auto diffuse = dir / "diffuse.satl";
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    viewer::Scene scene;
    std::string error;
    const auto load = [&] {
        error.clear();
        return viewer::BuildRealTamrielScene(dir / "world.swld", dir / "world.sman", diffuse, scene, nullptr, &error, options);
    };
    const auto rejected = [&] {
        REQUIRE_FALSE(load());
        CHECK(error.contains("diffuse.satl"));
    };
    CHECK_FALSE(backend->HasWorld(60));
    rejected();
    std::ofstream(diffuse, std::ios::binary).close();
    CHECK_FALSE(backend->HasWorld(60));
    rejected();
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {""};
    atlas.pixels.resize(4, 255);
    atlas.Save(diffuse);
    rejected();
    atlas.paths.push_back("textures\\unrelated.dds");
    atlas.pixels.resize(8, 125);
    atlas.Save(diffuse);
    rejected();
    atlas.paths.back() = manifest.diffusePaths.front();
    atlas.Save(diffuse);
    REQUIRE(backend->HasWorld(60));
    for (bool disk : {false, true}) {
        options.diskBackedGeometry = disk;
        INFO(error);
        REQUIRE(load());
        REQUIRE(scene.instances.size() == 1);
        REQUIRE(scene.assetNames.size() == 1);
        CHECK(scene.assetNames.front() == "meshes\\rock.nif");
        CHECK(scene.texturedMaterials > 0);
    }
    fs::resize_file(diffuse, fs::file_size(diffuse) - 1);
    rejected();
    CHECK(error.contains("payload length"));
}

TEST_CASE("ENB live toggle gates SDK time reads and per-frame settings without changing preferences", "[ambient][enb]") {
    static unsigned reads;
    reads = 0;
    const auto time = +[](long slot) -> long {
        ++reads;
        return std::bit_cast<long>(slot == 14 ? 1.f : 0.f);
    };
    const auto on = +[](const char* file, const char* section, const char* name, EnbFrame::Parameter* out) {
        *out = {{1}, 4, 4};
        return std::string_view(file) == "enbseries.ini" && std::string_view(section) == "GLOBAL" &&
               std::string_view(name) == "UseEffect";
    };
    const auto off = +[](const char*, const char*, const char*, EnbFrame::Parameter* out) {
        *out = {{0}, 4, 4};
        return true;
    };
    const auto invalid = +[](const char*, const char*, const char*, EnbFrame::Parameter* out) {
        *out = {{1}, 4, 1};
        return true;
    };
    const auto unavailable = +[](const char*, const char*, const char*, EnbFrame::Parameter*) { return false; };
    Config prefs;
    prefs.enbLighting = prefs.enbShading = prefs.groundShadows = true;
    for (const auto probe : {on, off, invalid, unavailable, EnbFrame::GetParameter{}, on}) {
        const auto before = reads;
        const auto sample = EnbFrame::Read(probe, time);
        const bool enabled = probe == on;
        CHECK(sample.active == enabled);
        CHECK(sample.weights[2] == (enabled ? 1.f : 0.f));
        CHECK(reads == before + (enabled ? 6u : 0u));
        SkyrimFrameSnapshot f;
        f.settings = prefs;
        f.settings.ApplyEnbAvailability(sample.active);
        CHECK(f.settings.enbLighting == enabled);
        CHECK(f.settings.enbShading == enabled);
        f.settings.sceneDepthHiZ = true;
        f.screenShadow = f.screenOcclusion = 1.f;
        const auto params = NaniteRuntimeBackend::MakeRenderParams(f, false);
        CHECK(params.groundShadows == enabled);
        CHECK_FALSE(params.sceneDepthHiZ);
        CHECK(params.screenShadow == 0.f);
        CHECK(params.screenOcclusion == 0.f);
    }
    CHECK(EnbFrame::Read(on, nullptr).active); // Ground shadows only.
    CHECK(reads == 12);
}

TEST_CASE("Saved ENB controls are gated after removal and independent on reload", "[ambient][enb]") {
    const auto shipped = std::filesystem::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini";
    const auto own = std::filesystem::current_path() / ("enb-toggle-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{own};
    for (const auto bits : {7, 6, 5, 3, 0, 7}) {
        std::ofstream(own) << "[SkyrimNanite]\nENBLighting=" << bool(bits & 1)
                           << "\nENBShading=" << bool(bits & 2) << "\nGroundShadows=" << bool(bits & 4) << "\n";
        auto plain = Config::Load(shipped, own, {});
        REQUIRE(plain);
        CHECK_FALSE((plain->enbLighting || plain->enbShading || plain->groundShadows));
        auto enb = Config::Load(shipped, own, {.enb = true});
        REQUIRE(enb);
        CHECK(enb->enbLighting == bool(bits & 1));
        CHECK(enb->enbShading == ((bits & 3) == 3));
        CHECK(enb->groundShadows == bool(bits & 4));
    }
}

TEST_CASE("Only complete ENB exterior settings and valid time weights change lighting", "[ambient]") {
    auto path = std::filesystem::current_path() / ("atmosphere-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    auto write = [&](bool enabled, bool global, std::string_view last) {
        std::ofstream out(path);
        out << "[GLOBAL]\nUseEffect=" << enabled << "\n[ENVIRONMENT]\nIgnoreWeatherSystem=" << global << '\n';
        int i = 0;
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            out << "AmbientLightingIntensity" << time << "=" << i++ * .125 << '\n'
                << "DirectLightingIntensity" << time << "=0.75\n"
                << "FogColorMultiplier" << time << "=0.5\n";
            if (i != 6 || !last.empty())
                out << "FogCurveMultiplier" << time << '=' << (i == 6 ? last : "1.5") << '\n';
        }
    };
    CHECK_FALSE(ExteriorPreset::Load(path));
    write(false, true, "1");
    CHECK_FALSE(ExteriorPreset::Load(path));
    write(true, false, "1");
    CHECK_FALSE(ExteriorPreset::Load(path));
    for (const auto* invalid : {"", "oops", "-1", "nan", "inf", "17"}) {
        write(true, true, invalid);
        CHECK_FALSE(ExteriorPreset::Load(path));
    }
    write(true, true, "1.25");
    auto preset = ExteriorPreset::Load(path);
    REQUIRE(preset);
    CHECK_FALSE(preset->shading.shadows);
    CHECK(preset->shading.occlusion == 0.f);
    const auto shading = [&](const char* extra) {
        write(true, true, "1.25");
        std::ofstream(path, std::ios::app) << extra;
        const auto loaded = ExteriorPreset::Load(path);
        REQUIRE(loaded);
        return loaded->shading;
    };
    CHECK(shading("[EFFECT]\nEnableDetailedShadow=true\n").shadows);
    CHECK(shading("[EFFECT]\nEnableDistantShadow=true\n").shadows);
    CHECK(shading("[SSAO_SSIL]\nAOAmount=1.5\n").occlusion == 0.f);
    CHECK(shading("[EFFECT]\nEnableAmbientOcclusion=true\n[SSAO_SSIL]\nAOAmount=1.5\nAOIntensity=0.5\n").occlusion == .75f);
    CHECK(shading("[EFFECT]\nEnableAmbientOcclusion=true\n[SSAO_SSIL]\nAOAmount=9\n").occlusion == 2.f);
    CHECK(shading("[SKYLIGHTING]\nAmbientMinLevelDay=0.5\n").skyCover == 0.f);
    CHECK(shading("[EFFECT]\nEnableSkylighting=true\n[SKYLIGHTING]\nAmbientMinLevelDay=0.5\n").skyCover == .5f);
    CHECK(shading("[EFFECT]\nEnableSkylighting=true\n").skyCover == 0.f);
    CHECK_FALSE(preset->Sample({}));
    CHECK_FALSE(preset->Sample({0, 0, .8f, 0, 0, 0}));
    CHECK_FALSE(preset->Sample({0, 0, 1.5f, -.5f, 0, 0}));
    CHECK_FALSE(preset->Sample({0, 0, 1, 0, std::numeric_limits<float>::quiet_NaN(), 0}));
    const auto light = preset->Sample({0, 0, .5f, .5f, 0, 0});
    REQUIRE(light);
    SkyrimFrameSnapshot f;
    f.sunColor = {1, .5f, .25f};
    f.sunAmbient = {1, 1, 1};
    f.directionalAmbient[2][1] = {1, 1, 1};
    f.directionalAmbientTransform[1] = {-1, 0, .5f, .5f};
    f.fogNearColor = f.fogFarColor = {1, 1, .25f};
    f.fogPower = f.fogClamp = .5f;
    light->Apply(f);
    CHECK(f.sunColor.x == .75f);
    CHECK(f.sunAmbient.x == .3125f);
    CHECK(f.directionalAmbient[2][1].x == .3125f);
    CHECK(f.directionalAmbientTransform[1].x == -.3125f);
    CHECK(f.directionalAmbientTransform[1].w == .15625f);
    CHECK(f.fogNearColor.z == .125f);
    CHECK(f.fogFarColor.x == .5f);
    CHECK(f.fogClamp == .5f);
    CHECK(f.fogPower == .75f);
    CHECK_FALSE(light->HasImageFog()); // Extra controls are optional for legacy lighting.

    CHECK_FALSE(light->HasDirectColor());
    const auto sunlight = [&](const char* tint, const char* weight, const char* amount, const char* strength) {
        write(true, true, "1.25");
        std::ofstream out(path, std::ios::app);
        out << "DirectLightingColorFilterHDRWeighting=" << weight << '\n';
        int index = 0;
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            ++index;
            out << "DirectLightingColorFilter" << time << '=' << (index == 1 ? "0,0,0" : tint) << '\n'
                << "DirectLightingColorFilterAmount" << time << '=' << (index == 6 ? amount : "0") << '\n'
                << "DirectLightingDesaturation" << time << '=' << (index == 6 ? strength : ".5") << '\n'
                << "DirectLightingCurve" << time << '=' << (index == 1 ? ".95" : "1") << '\n';
        }
        out.close();
        const auto candidate = ExteriorPreset::Load(path);
        REQUIRE(candidate);
        auto sample = candidate->Sample({.5f, .5f, 0.f, 0.f, 0.f, 0.f});
        REQUIRE(sample);
        return *sample;
    };
    for (const char* tint : {"", "1,1,1?", "1,1,1.1", "0,0,inf", "0,0,nan"})
        CHECK_FALSE(sunlight(tint, "false", "0", ".25").HasDirectColor());
    CHECK_FALSE(sunlight("1,1,1", "true", "0", "0").HasDirectColor());
    CHECK_FALSE(sunlight("1,1,1", "false", ".1", "0").HasDirectColor());
    CHECK_FALSE(sunlight("1,1,1", "false", "0", "-1").HasDirectColor());
    const auto direct = sunlight("1,.5,0", "false", "0", ".25");
    REQUIRE(direct.HasDirectColor());
    CHECK_FALSE(direct.HasImageFog());
    CHECK(direct.desaturation == .25f);
    CHECK(direct.directFilter == std::array<float, 3>{1.f, .75f, .5f});
    SkyrimFrameSnapshot sun{};
    sun.sunColor = {4.f, 2.f, 0.f};
    sun.sunAmbient = {1.f, 2.f, 3.f};
    direct.Apply(sun);
    CHECK(sun.sunColor.x == 2.625f);
    CHECK(sun.sunColor.y == 1.125f);
    CHECK(sun.sunColor.z == .1875f);
    CHECK(sun.sunAmbient.x == direct.ambient);

    const auto image = [&](const char* tint, const char* weight, const char* amount) {
        write(true, true, "1.25");
        std::ofstream out(path, std::ios::app);
        out << "FogColorFilterHDRWeighting=" << weight << '\n';
        int index = 0;
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            ++index;
            out << "FogColorFilter" << time << '=' << (index == 6 ? tint : "1.0, 1, 0.0") << '\n'
                << "FogColorFilterAmount" << time << "=0.1\n"
                << "FogAmountMultiplier" << time << '=' << (index == 6 ? amount : "1") << '\n'
                << "FogColorCurve" << time << "=1.5\n";
        }
        out << "[EFFECT]\nEnableSkylighting=true\nEnableImageBasedLighting=true\n";
        out.close();
        const auto candidate = ExteriorPreset::Load(path);
        REQUIRE(candidate);
        const auto sample = candidate->Sample({0, 0, 0, 0, .5f, .5f});
        REQUIRE(sample);
        return *sample;
    };
    for (const char* tint : {"", "1,2", "1,1,1x", "-.1,0,0", "0,0,nan", "1,1,1,0", "0,,0", "1,1,1.01"})
        CHECK_FALSE(image(tint, "false", "1").HasImageFog());
    // FogColorFilterHDRWeighting=true with non-zero FogColorFilterAmount (0.1 here) stays uncalibrated
    // so deferred mode preserves ENB's native ISSAOCompositeFog pass.
    CHECK_FALSE(image("0,0,1", "true", "1").HasImageFog());
    CHECK_FALSE(image("0,0,1", "false", "nan").HasImageFog());
    CHECK_FALSE(image("0,0,1", "false", "-0.1").HasImageFog());
    CHECK_FALSE(image("0,0,1", "false", "21").HasImageFog());
    CHECK(image("0,0,1", "false", "0").HasImageFog());
    auto sample = image("0, 0.5, 1", "false", ".5");
    REQUIRE(sample.HasImageFog());
    CHECK(sample.enableIBL);
    CHECK(sample.filter[0] == .5f);
    CHECK(sample.filter[1] == .75f);
    CHECK(sample.filter[2] == .5f);
    CHECK(sample.fogAmount == .75f);

    // FogColorFilterHDRWeighting=true with FogColorFilterAmount=0 is calibrated even with IBL/Skylighting off.
    {
        write(true, true, "1.25");
        std::ofstream out(path, std::ios::app);
        out << "FogColorFilterHDRWeighting=true\n";
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            out << "FogColorFilter" << time << "=0.8, 0.9, 1.0\n"
                << "FogColorFilterAmount" << time << "=0.0\n"
                << "FogAmountMultiplier" << time << "=6.0\n"
                << "FogColorCurve" << time << "=8.0\n";
        }
        out << "[EFFECT]\nEnableSkylighting=false\nEnableImageBasedLighting=false\n";
        out.close();
        const auto loaded = ExteriorPreset::Load(path);
        REQUIRE(loaded);
        const auto day = loaded->Sample({0, 0, 1, 0, 0, 0});
        REQUIRE(day);
        CHECK(day->HasImageFog());
        CHECK_FALSE(day->enableIBL);
        CHECK(day->fogAmount == 6.f);
        CHECK(day->colorCurve == 8.f);

        // Blend propagates enableIBL conservatively (both endpoints must have IBL enabled).
        auto withIbl = *day;
        withIbl.enableIBL = true;
        CHECK_FALSE(ExteriorPreset::Blend(*day, withIbl, 0.5f).enableIBL);
        CHECK(ExteriorPreset::Blend(withIbl, withIbl, 0.5f).enableIBL);
    }

    // High-intensity presets (Silent Horizons 2 / Kauz) and an invalid unused Night slot keep daytime imageFog usable.
    {
        std::ofstream out(path);
        out << "[GLOBAL]\nUseEffect=true\n[ENVIRONMENT]\nIgnoreWeatherSystem=true\n";
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            const bool night = std::string_view(time) == "Night";
            out << "AmbientLightingIntensity" << time << "=7.5\n"
                << "DirectLightingIntensity" << time << "=20.0\n"
                << "FogColorMultiplier" << time << "=6.0\n"
                << "FogCurveMultiplier" << time << "=5.0\n"
                << "FogColorFilter" << time << "=0.882, 0.914, 1.0\n"
                << "FogColorFilterAmount" << time << "=0.0\n"
                << "FogAmountMultiplier" << time << "=" << (night ? "99.0" : "10.0") << '\n'
                << "FogColorCurve" << time << "=0.35\n";
        }
        out.close();
        const auto loaded = ExteriorPreset::Load(path);
        REQUIRE(loaded);
        const auto day = loaded->Sample({0, 0, 1, 0, 0, 0});
        REQUIRE(day);
        CHECK(day->HasImageFog());
        CHECK(day->direct == 20.f);
        CHECK(day->fogAmount == 10.f);
        const auto night = loaded->Sample({0, 0, 0, 0, 0, 1});
        REQUIRE(night);
        CHECK_FALSE(night->HasImageFog());
    }
}

TEST_CASE("Exterior neutral fog preserves raw data on fallback and matches the composite normal sign", "[fog]") {
    struct Fog {
        DirectX::XMFLOAT4 nearColorDistance{0, 0, 0, 100};
        DirectX::XMFLOAT4 farColorDistance{1, 1, 1, 9000};
        DirectX::XMFLOAT4 curve{.5f, .8f, 1.00004f, 15.f}, sunViewAmount{}, sunColor{}, ambientBase{};
    };
    ExteriorLighting light{.5f, .75f, .5f, 1.5f, .75f, 2.f, .5f, {.5f, 1.f, .5f}};
    SkyrimFrameSnapshot f{};
    f.sunDir = {0, 0, -1};
    f.sunColor = {1, 1, 1};
    f.viewMat._11 = f.viewMat._22 = f.viewMat._33 = f.viewMat._44 = 1.f;
    f.viewProjMat._34 = 1.f;
    f.directionalAmbientTransform[0].w = .25f;
    light.Apply(f);
    Fog raw;
    REQUIRE(light.PrepareImageFog(f, raw));
    CHECK(raw.sunViewAmount.z == -1.f);
    CHECK(raw.sunViewAmount.w == 1.f); // Only the switch for the ENB repair path.
    CHECK(raw.sunColor.x == .75f);
    CHECK(raw.sunColor.w == 0.f); // enableIBL=true leaves sunColor.w zero so the IBL fill runs.
    CHECK(raw.ambientBase.x == .125f);
    // Tint multiplies after FogColorCurve: 0.5 * 0.5 * (0 + 0.5)^2 = 0.0625.
    CHECK(std::abs(raw.nearColorDistance.x - .0625f) < 1e-6f);
    CHECK(std::abs(raw.farColorDistance.x - .25f) < 1e-6f);
    CHECK(raw.farColorDistance.y == .5f);
    // FogAmountMultiplier .75 reaches each fog distance later: depth * .75 == distance / .75.
    CHECK(raw.nearColorDistance.w == 100.f / .75f);
    CHECK(raw.farColorDistance.w == 9000.f / .75f);
    CHECK(raw.curve.x == .75f);
    CHECK(raw.curve.y == .8f);
    CHECK(raw.curve.w == 15.f);
    CHECK_FALSE(light.PrepareImageFog(f, raw)); // Never apply the transfer twice.

    // FogAmountMultiplier == 0 disables distance fog cleanly without dividing by zero,
    // rejects negative raw near distance, and enableIBL=false sets sunColor.w = 1.
    {
        auto fogOffLight = light;
        fogOffLight.fogAmount = 0.f;
        fogOffLight.enableIBL = false;
        Fog off;
        REQUIRE(fogOffLight.PrepareImageFog(f, off));
        CHECK(off.nearColorDistance.w == 1.0e9f);
        CHECK(off.farColorDistance.w == 2.0e9f);
        CHECK(off.sunColor.w == 1.f);
        CHECK(off.sunViewAmount.w == 1.f);

        Fog negNear;
        negNear.nearColorDistance.w = -10.f;
        CHECK_FALSE(fogOffLight.PrepareImageFog(f, negNear));
        CHECK(negNear.sunViewAmount.w == 0.f);
    }
    f.viewProjMat._34 = -1.f;
    Fog rh;
    REQUIRE(light.PrepareImageFog(f, rh));
    CHECK(rh.sunViewAmount.z == 1.f);
    // Foggy weathers clamp at 1. Grade them as well, or our distance shows ungraded fog
    // next to ENB's near scene. The opaque test then uses ENB's scaled far distance.
    Fog opaque;
    opaque.curve.y = 1.f;
    REQUIRE(light.PrepareImageFog(f, opaque));
    CHECK(opaque.curve.y == 1.f);
    CHECK(opaque.farColorDistance.y == .5f);
    CHECK(opaque.farColorDistance.w == 9000.f / .75f);
    CHECK(opaque.sunViewAmount.w == 1.f);
    for (const float clamp : {0.f, 1.0001f, std::numeric_limits<float>::quiet_NaN()}) {
        Fog odd;
        odd.curve.y = clamp;
        CHECK_FALSE(light.PrepareImageFog(f, odd));
        CHECK(odd.sunViewAmount.w == 0.f);
    }
    Fog inverted; // A far distance before the near one stays raw.
    inverted.farColorDistance.w = 50.f;
    CHECK_FALSE(light.PrepareImageFog(f, inverted));
    CHECK(inverted.farColorDistance.w == 50.f);
    Fog bad;
    f.sunDir = {};
    CHECK_FALSE(light.PrepareImageFog(f, bad));
    CHECK(bad.farColorDistance.x == 1.f);
    f.sunDir = {0, 0, 1};
    bad.farColorDistance.z = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(light.PrepareImageFog(f, bad));
    CHECK(bad.nearColorDistance.x == 0.f);
    CHECK(bad.sunViewAmount.w == 0.f);
}

TEST_CASE("Exterior mask packs signed cells in GPU word order") {
    ActiveCellMask m;
    static_assert(sizeof(m.cellVisibleBitmask) == 8192);
    m.Reset(42, -2048, 6144, 5);
    m.Exclude(-128, -128);
    m.Exclude(-97, -128);
    m.Exclude(-96, -128);
    m.Exclude(127, 127);
    m.Exclude(127, 127);
    m.Exclude(128, 127);
    m.Exclude(INT_MIN, INT_MAX);
    CHECK(m.cellVisibleBitmask.front() == 0x7ffffffeu);
    CHECK(m.cellVisibleBitmask[1] == 0xfffffffeu);
    CHECK(m.cellVisibleBitmask.back() == 0x7fffffffu);
    CHECK(m.excludedCount == 4);
    CHECK(m.IsVisible(-129, 0));
    CHECK_FALSE(m.IsVisible(127, 127));
    CHECK(m.gridCenterX == -2048);
    CHECK(m.gridCenterY == 6144);
    CHECK(m.loadedHalfExtentUnits == 10240);
    m.Reset(43);
    CHECK(m.worldspaceFormId == 43);
    CHECK(m.IsVisible(127, 127));
    CHECK(m.excludedCount == 0);
}

TEST_CASE("Clip projection uses each frame's camera origin and row-vector matrix") {
    SkyrimFrameSnapshot frame;
    frame.posAdjust = {1024, 0, -2};
    frame.prevPosAdjust = {1023, 0, -2};
    DirectX::XMStoreFloat4x4(&frame.viewProjUnjittered, DirectX::XMMatrixScaling(2, 3, 4));
    DirectX::XMStoreFloat4x4(&frame.prevViewProjUnjittered, DirectX::XMMatrixTranslation(1, 2, 3));
    auto clip = frame.WorldToClip({1025, 3, 0});
    CHECK(clip.x == 2);
    CHECK(clip.y == 9);
    CHECK(clip.z == 8);
    CHECK(clip.w == 1);
    clip = frame.WorldToClip({1025, 3, 0}, true);
    CHECK(clip.x == 3);
    CHECK(clip.y == 5);
    CHECK(clip.z == 5);
}

namespace {
template <class T> ULONG References(T* object) {
    object->AddRef();
    return object->Release();
}

ComPtr<ID3DBlob> Compile(const char* source, const char* target) {
    ComPtr<ID3DBlob> code;
    REQUIRE(
        SUCCEEDED(D3DCompile(source, strlen(source), nullptr, nullptr, nullptr, "main", target, 0, 0, &code, nullptr)));
    return code;
}
} // namespace

TEST_CASE("Active-cell private MRT comparison detects a missing triangle and restores live state", "[active-cell]") {
    using namespace activecell;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                       D3D11_SDK_VERSION, &dev, nullptr, &ctx)));
    Bindings live;
    auto& o = live.outputs;
    o.format = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16_FLOAT,
                DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM,
                DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT,
                DXGI_FORMAT_R16_UNORM};
    o.depth = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    o.compare = D3D11_COMPARISON_EQUAL;
    o.width = o.height = 32;
    o.viewport = {0, 0, 16, 16, 0, 1};
    o.sameTargets = o.mainDepth = o.singleSample = o.writesColor = o.testDepth = true;
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = desc.Height = 32;
    desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
    desc.BindFlags = D3D11_BIND_RENDER_TARGET;
    ID3D11RenderTargetView* raw[8]{};
    const float black[4]{};
    for (unsigned i = 0; i < live.rt.size(); ++i) {
        desc.Format = o.format[i];
        ComPtr<ID3D11Texture2D> texture;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, nullptr, &texture)));
        REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(texture.Get(), nullptr, &live.rt[i])));
        raw[i] = live.rt[i].Get();
        ctx->ClearRenderTargetView(raw[i], black);
    }
    desc.Format = DXGI_FORMAT_R32G8X24_TYPELESS;
    desc.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    ComPtr<ID3D11Texture2D> depth;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, nullptr, &depth)));
    D3D11_DEPTH_STENCIL_VIEW_DESC dsv{};
    dsv.Format = o.depth;
    dsv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(depth.Get(), &dsv, &live.dsv)));
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, .5f, 79);
    live.ds = CD3D11_DEPTH_STENCIL_DESC(D3D11_DEFAULT);
    live.ds.DepthFunc = o.compare;
    live.ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    live.stencil = 123;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&live.ds, &live.dss)));
    ctx->RSSetViewports(1, &o.viewport);
    ctx->OMSetRenderTargets(8, raw, live.dsv.Get());
    ctx->OMSetDepthStencilState(live.dss.Get(), live.stencil);
    auto vs = Compile("float4 main(uint v : SV_VertexID) : SV_Position { "
                      "return float4((v & 1) ? 1 : -1, (v & 2) ? -1 : 1, 0.5, 1); }", "vs_5_0");
    auto ps = Compile("void main(out float4 col : SV_Target0, out float3 light : SV_Target4, out float ao : SV_Target7) {"
                      "col = float4(0,0,0,1); light = float3(0.25,0.5,1); ao = 0.5; }", "ps_5_0");
    ComPtr<ID3D11VertexShader> vertex;
    ComPtr<ID3D11PixelShader> pixel;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vertex)));
    REQUIRE(SUCCEEDED(dev->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, &pixel)));
    ctx->VSSetShader(vertex.Get(), nullptr, 0);
    ctx->PSSetShader(pixel.Get(), nullptr, 0);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const std::uint16_t indices[]{0, 1, 2, 2, 1, 3};
    D3D11_SUBRESOURCE_DATA init{indices, 0, 0};
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = sizeof(indices);
    bd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    bd.Usage = D3D11_USAGE_IMMUTABLE;
    ComPtr<ID3D11Buffer> substitute;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, &init, &live.ib)));
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, &init, &substitute)));
    live.indexFormat = DXGI_FORMAT_R16_UINT;
    ctx->IASetIndexBuffer(live.ib.Get(), live.indexFormat, 0);
    Pair result;
    const Submission a{live.ib.Get(), 6};
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 6}, result));
    CHECK_FALSE(result.translated);
    CHECK(result.surfaceMismatch[0] == 0);
    CHECK(result.surfaceMismatch[1] == 0);
    CHECK(std::ranges::all_of(result.changed, [](unsigned n) { return n == 0; }));
    CHECK(result.isolatedDepth == 0);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result));
    CHECK(result.changed[0] > 100);
    CHECK(result.changed[0] == result.changed[7]);
    CHECK(result.changed[0] == result.isolatedDepth);
    CHECK(result.visibleDepth == result.isolatedDepth);
    CHECK(result.depth == 0);
    CHECK(result.stencil == 0);
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH, .75f, 0);
    snan::active::DepthPyramid occluder;
    auto stale = live;
    --stale.outputs.width;
    REQUIRE(stale.outputs.Opaque());
    CHECK_FALSE(ReadCurrentDepth(*ctx.Get(), stale, occluder));
    REQUIRE(ReadCurrentDepth(*ctx.Get(), live, occluder));
    {
        ComPtr<ID3D11DepthStencilView> current;
        ComPtr<ID3D11RenderTargetView> color;
        ctx->OMGetRenderTargets(1, &color, &current);
        CHECK(current.Get() == live.dsv.Get());
        CHECK(color.Get() == live.rt[0].Get());
    }
    const auto camera = snan::active::Project({1, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 0}, {}, 16, 16, .1f,
                                              {0, 0, 0, 10});
    REQUIRE(camera);
    snan::active::Meshlet box;
    box.low = {-2, 20, -2};
    box.high = {2, 24, 2};
    CHECK(occluder.Occluded(box, *camera));
    CHECK_FALSE(ReadCurrentDepth(*ctx.Get(), stale, occluder));
    CHECK_FALSE(occluder.Occluded(box, *camera));
    // Read the same resource again with a different depth and stencil.
    // A stale depth or an accidental stencil contribution would hide this box.
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, .25f, 255);
    REQUIRE(ReadCurrentDepth(*ctx.Get(), live, occluder));
    CHECK_FALSE(occluder.Occluded(box, *camera));
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, .75f, 0);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result));
    CHECK(result.changed[0] == 0);
    CHECK(result.isolatedDepth > 100);
    CHECK(result.visibleDepth == 0);
    // A simplified cut only covers half the square. If both prepass and
    // EQUAL receive that same cut there are no holes within its silhouette.
    auto writer = live;
    writer.rt = {};
    writer.ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    writer.ds.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&writer.ds, writer.dss.ReleaseAndGetAddressOf())));
    ctx->OMSetRenderTargets(0, nullptr, writer.dsv.Get());
    ctx->OMSetDepthStencilState(writer.dss.Get(), writer.stencil);
    ctx->PSSetShader(nullptr, nullptr, 0);
    PairedDepth dual;
    REQUIRE(dual.Capture(*ctx.Get(), writer, a, {substitute.Get(), 3}));
    REQUIRE(dual.Compatible(live));
    auto other = live;
    other.outputs.viewport.MaxDepth = .9f;
    CHECK_FALSE(dual.Compatible(other));
    other = live;
    other.dsv.Reset();
    CHECK_FALSE(dual.Compatible(other));
    ctx->OMSetRenderTargets(8, raw, live.dsv.Get());
    ctx->OMSetDepthStencilState(live.dss.Get(), live.stencil);
    ctx->PSSetShader(pixel.Get(), nullptr, 0);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual));
    CHECK(result.depth == result.isolatedDepth);
    CHECK(result.depth > 100);
    // The native square reaches the last pixel of this integral viewport.
    REQUIRE(result.images[0].prepass.size() == 16 * 16 * sizeof(float));
    float cornerDepth{};
    std::memcpy(&cornerDepth, result.images[0].prepass.data() + 255 * sizeof(float), sizeof(float));
    CHECK(cornerDepth == .5f);
    for (const auto& image : result.images) {
        CHECK(image.mismatch == 0);
        CHECK(image.holes == 0);
        CHECK(image.extra == 0);
    }
    CHECK_FALSE(result.HasSpecular());
    CHECK_FALSE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, nullptr, nullptr, nullptr, true));
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, nullptr, nullptr, true));
    CHECK(result.changed[4] == result.changed[0]);
    REQUIRE(result.changed[4] > 100);
    result.zOffset = 15;
    Quality measured;
    REQUIRE(measured.Measure(result));
    CHECK(measured.tightWithSpecular == 0);
    CHECK(measured.unionWithSpecular > .2);
    CHECK(measured.unionMae == 0);
    {
        const auto path = std::filesystem::current_path() /
                          ("skse-direct-" + std::to_string(GetCurrentProcessId()) + ".acpair");
        auto temp = path;
        temp += L".tmp";
        REQUIRE_FALSE(std::filesystem::exists(path));
        REQUIRE_FALSE(std::filesystem::exists(temp));
        struct Cleanup {
            std::filesystem::path path, temp;
            ~Cleanup() {
                std::error_code ec;
                std::filesystem::remove(path, ec);
                std::filesystem::remove(temp, ec);
            }
        } cleanup{path, temp};
        const auto area = result.width * result.height;
        auto& second = result.images[1].specular;
        REQUIRE(second.size() == area * 4);
        const auto lastByte = second.back();
        second.pop_back();
        CHECK_FALSE(result.Write(path));
        second.push_back(lastByte);
        REQUIRE(result.Write(path));
        CHECK_FALSE(result.Write(path));
        CHECK(std::filesystem::file_size(path) == 92 + 40 * area);
        std::ifstream file(path, std::ios::binary);
        std::uint32_t magic{};
        REQUIRE(file.read(reinterpret_cast<char*>(&magic), 4).good());
        CHECK(magic == 0x35474341u);
        for (unsigned arm = 0; arm < 2; ++arm) {
            file.seekg(68 + (12 + 20 * area) * arm + 12 + 16 * area);
            std::vector<std::byte> packed(area * 4);
            REQUIRE(file.read(reinterpret_cast<char*>(packed.data()), std::streamsize(packed.size())).good());
            REQUIRE(packed == result.images[arm].specular);
            for (unsigned i = 0; i < area; ++i) {
                std::uint32_t word{};
                float z{};
                std::memcpy(&word, packed.data() + i * 4, 4);
                std::memcpy(&z, result.images[arm].z.data() + i * 4, 4);
                CHECK(word == (z ? (13u << 6) | (14u << 17) | (15u << 27) : 0u));
            }
        }
    }
    {
        // Seeing two equal specular images is insufficient if the previous
        // scene survived the comparison draw on both arms.
        const float prior[]{.125f, .0625f, .03125f, 1.f};
        ctx->ClearRenderTargetView(raw[4], prior);
        auto direct = [&] {
            return Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, nullptr, nullptr, true);
        };
        for (const auto mask : {0, 5, 7, 15}) {
            D3D11_BLEND_DESC state = CD3D11_BLEND_DESC(D3D11_DEFAULT);
            state.IndependentBlendEnable = TRUE;
            state.RenderTarget[4].RenderTargetWriteMask = UINT8(mask);
            if (mask == 15) {
                state.RenderTarget[4].BlendEnable = TRUE;
                state.RenderTarget[4].DestBlend = D3D11_BLEND_ONE;
            }
            REQUIRE(SUCCEEDED(dev->CreateBlendState(&state, live.blend.ReleaseAndGetAddressOf())));
            ctx->OMSetBlendState(live.blend.Get(), nullptr, UINT_MAX);
            CHECK(direct() == (mask == 7));
        }
        live.blend.Reset();
        ctx->OMSetBlendState(nullptr, nullptr, UINT_MAX);
        auto shade = [&](const char* shader) {
            auto code = Compile(shader, "ps_5_0");
            ComPtr<ID3D11PixelShader> replacement;
            REQUIRE(SUCCEEDED(dev->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(),
                                                     nullptr, &replacement)));
            ctx->PSSetShader(replacement.Get(), nullptr, 0);
        };
        shade("float4 main():SV_Target0{return 1;}");
        REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual));
        CHECK_FALSE(result.HasSpecular());
        CHECK_FALSE(direct());
        shade("void main(out float4 m:SV_Target0,out float3 s:SV_Target4){m=1;s=float3(0,32768,1);}");
        CHECK_FALSE(direct());
        shade("void main(out float4 m:SV_Target0,out float3 s:SV_Target4){m=1;s=0;}");
        REQUIRE(direct());
        for (const auto& image : result.images)
            CHECK(std::ranges::all_of(image.specular, [](auto value) { return value == std::byte{}; }));
        ctx->PSSetShader(pixel.Get(), nullptr, 0);
        ctx->ClearRenderTargetView(raw[4], black);
    }
    // Private depths and color targets must share the rounded extent.
    // A full live depth copy still uses its original 32 by 32 allocation.
    {
        auto privateArea = live;
        privateArea.outputs.viewport.Width = 14.75f;
        privateArea.outputs.viewport.Height = 10.75f;
        auto smallWriter = writer;
        smallWriter.outputs.viewport = privateArea.outputs.viewport;
        ctx->RSSetViewports(1, &privateArea.outputs.viewport);
        ctx->OMSetRenderTargets(0, nullptr, writer.dsv.Get());
        ctx->OMSetDepthStencilState(writer.dss.Get(), writer.stencil);
        ctx->PSSetShader(nullptr, nullptr, 0);
        PairedDepth smallDepth;
        REQUIRE(smallDepth.Capture(*ctx.Get(), smallWriter, a, {substitute.Get(), 6}));
        REQUIRE(smallDepth.Compatible(privateArea));
        CHECK_FALSE(smallDepth.Compatible(live));
        for (const auto& surface : smallDepth.surface) {
            D3D11_TEXTURE2D_DESC depthInfo{};
            surface->GetDesc(&depthInfo);
            CHECK(depthInfo.Width == 15);
            CHECK(depthInfo.Height == 11);
            CHECK(depthInfo.BindFlags == D3D11_BIND_DEPTH_STENCIL);
            CHECK(depthInfo.CPUAccessFlags == 0);
        }
        CHECK(smallDepth.SameCoverage(*ctx.Get(), true));
        ctx->OMSetRenderTargets(8, raw, live.dsv.Get());
        ctx->OMSetDepthStencilState(live.dss.Get(), live.stencil);
        ctx->PSSetShader(pixel.Get(), nullptr, 0);
        Pair smallPair;
        REQUIRE(Compare(*ctx.Get(), privateArea, a, {substitute.Get(), 6}, smallPair, &smallDepth));
        CHECK(smallPair.width == 15);
        CHECK(smallPair.height == 11);
        // A fractional edge may be clear. Use the independent 32 by 32
        // depth pass as the reference for every pixel, including the edge.
        Pair fullExtent;
        REQUIRE(Compare(*ctx.Get(), privateArea, a, {substitute.Get(), 6}, fullExtent));
        CHECK(fullExtent.width == 15);
        CHECK(fullExtent.height == 11);
        for (unsigned pass = 0; pass < 2; ++pass) {
            const auto& plane = smallPair.images[pass];
            REQUIRE(plane.prepass.size() == 15 * 11 * sizeof(float));
            CHECK(fullExtent.images[pass].prepass.empty());
            CHECK(plane.prepass == fullExtent.images[pass].z);
            float interior{};
            std::memcpy(&interior, plane.prepass.data() + (9 * 15 + 13) * sizeof(float), sizeof(float));
            CHECK(interior == .5f);
            CHECK(plane.mismatch == 0);
            CHECK(plane.holes == 0);
            CHECK(plane.extra == 0);
        }
        // A NULL source box copies a whole depth subresource. Reject either
        // direction of a size mismatch before attempting the copy.
        auto tooSmall = dual;
        tooSmall.surface[1] = smallDepth.surface[1];
        ctx->RSSetViewports(1, &o.viewport);
        CHECK_FALSE(Compare(*ctx.Get(), live, a, {substitute.Get(), 6}, smallPair, &tooSmall));
        ctx->RSSetViewports(1, &privateArea.outputs.viewport);
        smallDepth.surface[0] = dual.surface[0];
        CHECK_FALSE(Compare(*ctx.Get(), privateArea, a, {substitute.Get(), 6}, smallPair, &smallDepth));
        ctx->RSSetViewports(1, &o.viewport);
    }
    // Verify the actual committed surface. Corrupt just the AO attachment
    // and then change the depth. Both failures must be distinguishable
    // from a legitimate closer occluder.
    LiveSurface committed;
    // A fractional viewport needs its final row and column. Unused
    // pixels in the allocation are irrelevant to the color comparison.
    BeforeColor cropped;
    auto fractional = live;
    fractional.outputs.viewport.Width = 15.25f;
    fractional.outputs.viewport.Height = 11.75f;
    REQUIRE(cropped.Reserve(*ctx.Get(), fractional));
    for (unsigned i = 0; i < cropped.original.size(); ++i) {
        D3D11_TEXTURE2D_DESC d{};
        cropped.original[i]->GetDesc(&d);
        CHECK(d.Width == (i == 8 ? 32u : 16u));
        CHECK(d.Height == (i == 8 ? 32u : 12u));
        CHECK(d.Usage == D3D11_USAGE_DEFAULT);
        CHECK(d.CPUAccessFlags == 0);
    }
    cropped.Capture(*ctx.Get(), fractional);
    REQUIRE(cropped.ready);
    CHECK(cropped.width == 16);
    CHECK(cropped.height == 12);
    CHECK_FALSE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &cropped));
    cropped.Capture(*ctx.Get(), live);
    CHECK_FALSE(cropped.ready);
    fractional.outputs.viewport.TopLeftX = 1;
    cropped.Capture(*ctx.Get(), fractional);
    CHECK_FALSE(cropped.ready);
    CHECK_FALSE(cropped.Reserve(*ctx.Get(), fractional));

    BeforeColor snapshot;
    REQUIRE(snapshot.Reserve(*ctx.Get(), live));
    CHECK_FALSE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot));
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH, .5f, 0);
    snapshot.Capture(*ctx.Get(), live);
    REQUIRE(snapshot.ready);
    ctx->IASetIndexBuffer(substitute.Get(), live.indexFormat, 0);
    ctx->DrawIndexed(3, 0, 0);
    ctx->IASetIndexBuffer(live.ib.Get(), live.indexFormat, 0);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot, true));
    CHECK(result.HasSpecular());
    CHECK(result.changed[4] == result.changed[0]);
    CHECK(committed.visible > 100);
    CHECK(committed.occluded == 0);
    CHECK(committed.behind == 0);
    CHECK(committed.holes == 0);
    CHECK(std::ranges::all_of(committed.mismatch, [](unsigned n) { return n == 0; }));
    CHECK(committed.writeMask == 15);
    CHECK(committed.changedDepth == 0);
    CHECK(committed.changedStencil == 0);
    // RGB-only leaves the destination alpha untouched. Use a nonzero
    // inherited value that differs from the shader and coverage clear.
    D3D11_BLEND_DESC rgbOnly = CD3D11_BLEND_DESC(D3D11_DEFAULT);
    rgbOnly.RenderTarget[0].RenderTargetWriteMask = 7;
    REQUIRE(SUCCEEDED(dev->CreateBlendState(&rgbOnly, &live.blend)));
    ctx->OMSetBlendState(live.blend.Get(), nullptr, UINT_MAX);
    const float inherited[]{.5f, .5f, .5f, .25f};
    ctx->ClearRenderTargetView(raw[0], inherited);
    snapshot.Capture(*ctx.Get(), live);
    REQUIRE(snapshot.ready);
    ctx->IASetIndexBuffer(substitute.Get(), live.indexFormat, 0);
    ctx->DrawIndexed(3, 0, 0);
    ctx->IASetIndexBuffer(live.ib.Get(), live.indexFormat, 0);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot));
    CHECK(committed.writeMask == 7);
    CHECK(committed.mismatch[0] == 0);
    ctx->ClearRenderTargetView(raw[0], black);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot));
    CHECK(committed.rgba[0] == 0);
    CHECK(committed.rgba[3] == committed.visible);
    CHECK(committed.mismatch[0] == committed.visible);
    const float expected[]{0, 0, 0, .25f};
    ctx->ClearRenderTargetView(raw[0], expected);
    ctx->ClearRenderTargetView(raw[7], black);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot));
    CHECK(committed.mismatch[7] == committed.visible);
    CHECK(committed.mismatch[0] == 0);
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH, .25f, 0);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot));
    CHECK(committed.behind > 100);
    CHECK(committed.changedDepth == 16 * 16);
    CHECK(committed.visible == 0);
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH, .75f, 0);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot));
    CHECK(committed.occluded > 100);
    CHECK(committed.behind == 0);
    CHECK(committed.mismatch[7] == 0);
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, .5f, 113);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual, &committed, &snapshot));
    CHECK(committed.changedDepth == 0);
    CHECK(committed.changedStencil == 16 * 16);
    ctx->OMSetBlendState(nullptr, nullptr, UINT_MAX);
    live.blend.Reset();
    // Deliberately mismatch the candidate and prove a gap is detected.
    REQUIRE(dual.Capture(*ctx.Get(), writer, a, {substitute.Get(), 6}));
    ctx->OMSetRenderTargets(8, raw, live.dsv.Get());
    ctx->OMSetDepthStencilState(live.dss.Get(), live.stencil);
    REQUIRE(Compare(*ctx.Get(), live, a, {substitute.Get(), 3}, result, &dual));
    CHECK(result.images[0].mismatch == 0);
    CHECK(result.images[1].mismatch > 100);
    CHECK(result.images[1].holes == result.images[1].mismatch);

    // A copied EQUAL surface can still shade the far layer while a wrong
    // private comparison silently chooses a different one. Matching color
    // and identical A/B depths alone do not validate the calibration.
    auto layered = Compile("float4 main(uint v : SV_VertexID) : SV_Position { "
                           "return float4((v & 1) ? 1 : -1, (v & 2) ? -1 : 1, v < 4 ? 0.5 : 0.75, 1); }",
                           "vs_5_0");
    ComPtr<ID3D11VertexShader> layers;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(layered->GetBufferPointer(), layered->GetBufferSize(), nullptr, &layers)));
    ctx->VSSetShader(layers.Get(), nullptr, 0);
    const std::uint16_t faces[]{0, 1, 2, 4, 5, 6};
    init.pSysMem = faces;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, &init, &live.ib)));
    ctx->IASetIndexBuffer(live.ib.Get(), live.indexFormat, 0);
    const Submission both{live.ib.Get(), 6};
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, .75f, 79);
    REQUIRE(Compare(*ctx.Get(), live, both, both, result));
    CHECK(result.surfaceMismatch[0] == 0);
    CHECK(result.surfaceMismatch[1] == 0);
    ctx->ClearDepthStencilView(live.dsv.Get(), D3D11_CLEAR_DEPTH, .5f, 0);
    REQUIRE(Compare(*ctx.Get(), live, both, both, result));
    CHECK(result.changed[0] == 0);
    CHECK(result.isolatedDepth == 0);
    CHECK(result.surfaceMismatch[0] > 100);
    CHECK(result.surfaceMismatch[0] == result.surfaceMismatch[1]);
    UINT offset{}, ref{};
    DXGI_FORMAT fmt{};
    ComPtr<ID3D11Buffer> actual;
    ComPtr<ID3D11DepthStencilState> state;
    ComPtr<ID3D11DepthStencilView> restored;
    ctx->IAGetIndexBuffer(&actual, &fmt, &offset);
    ctx->OMGetDepthStencilState(&state, &ref);
    ctx->OMGetRenderTargets(8, raw, &restored);
    CHECK(restored.Get() == live.dsv.Get());
    CHECK(actual.Get() == live.ib.Get());
    CHECK(fmt == live.indexFormat);
    CHECK(offset == 0);
    CHECK(state.Get() == live.dss.Get());
    CHECK(ref == live.stencil);
    for (unsigned i = 0; i < live.rt.size(); ++i) {
        CHECK(raw[i] == live.rt[i].Get());
        if (raw[i]) raw[i]->Release();
    }
}

namespace {
void ExerciseContext(const ComPtr<ID3D11Device>& dev, const ComPtr<ID3D11DeviceContext>& ctx) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = td.Height = 16;
    td.MipLevels = td.ArraySize = td.SampleDesc.Count = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &tex)));
    REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(tex.Get(), nullptr, &rtv)));
    const auto surface = GameSurface::Inspect(rtv.Get(), tex.Get());
    CHECK(surface.Contains({0, 0, 16, 16, 0, 1}));
    CHECK(surface.Contains({0, 0, 12, 12, 0, 1}));
    CHECK_FALSE(surface.Contains({0, 0, 17, 16, 0, 1}));
    CHECK_FALSE(surface.Contains({0, 0, std::numeric_limits<float>::quiet_NaN(), 16, 0, 1}));
    CHECK_FALSE(surface.Matches(GameSurface::Inspect(rtv.Get(), nullptr)));
    CHECK_FALSE(surface.Matches(GameSurface::Inspect(static_cast<ID3D11RenderTargetView*>(nullptr), tex.Get())));
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf())));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv)));
    // The old RTV has the right dimensions but belongs to a replaced target.
    CHECK_FALSE(surface.Matches(GameSurface::Inspect(rtv.Get(), tex.Get())));
    CHECK(surface.Matches(GameSurface::Inspect(srv.Get(), tex.Get())));
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf())));
    REQUIRE(SUCCEEDED(dev->CreateUnorderedAccessView(tex.Get(), nullptr, &uav)));
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    td.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf())));
    ComPtr<ID3D11DepthStencilView> dsv;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(tex.Get(), nullptr, &dsv)));
    CHECK(surface.Matches(GameSurface::Inspect(dsv.Get(), tex.Get())));
    CHECK_FALSE(surface.Matches(GameSurface::Inspect(srv.Get(), tex.Get())));
    D3D11_DEPTH_STENCIL_VIEW_DESC readOnly{};
    dsv->GetDesc(&readOnly);
    readOnly.Flags = D3D11_DSV_READ_ONLY_DEPTH;
    ComPtr<ID3D11DepthStencilView> protectedDepth;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(tex.Get(), &readOnly, &protectedDepth)));
    CHECK_FALSE(surface.Matches(GameSurface::Inspect(protectedDepth.Get(), tex.Get())));
    td.Width = 8;
    ComPtr<ID3D11Texture2D> smallerTexture;
    ComPtr<ID3D11DepthStencilView> smallDepth;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &smallerTexture)));
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(smallerTexture.Get(), nullptr, &smallDepth)));
    CHECK_FALSE(surface.Matches(GameSurface::Inspect(smallDepth.Get(), smallerTexture.Get())));

    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = 64;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    ComPtr<ID3D11Buffer> cb, vb;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, nullptr, &cb)));
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_INDEX_BUFFER;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, nullptr, &vb)));
    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    ComPtr<ID3D11SamplerState> sampler;
    REQUIRE(SUCCEEDED(dev->CreateSamplerState(&sd, &sampler)));
    auto bytecode = Compile("[numthreads(1,1,1)] void main() {}", "cs_5_0");
    ComPtr<ID3D11ComputeShader> cs;
    REQUIRE(SUCCEEDED(dev->CreateComputeShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(), nullptr, &cs)));
    auto vsCode = Compile("float4 main(float4 pos:POSITION):SV_POSITION {return pos;}", "vs_5_0");
    auto psCode = Compile("float4 main():SV_TARGET {return 1;}", "ps_5_0");
    auto gsCode = Compile("struct V {float4 p:SV_POSITION;}; [maxvertexcount(1)] "
                          "void main(point V v[1], inout PointStream<V> s) {s.Append(v[0]);}",
                          "gs_5_0");
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    ComPtr<ID3D11GeometryShader> gs;
    ComPtr<ID3D11InputLayout> layout;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vsCode->GetBufferPointer(), vsCode->GetBufferSize(), nullptr, &vs)));
    REQUIRE(SUCCEEDED(dev->CreatePixelShader(psCode->GetBufferPointer(), psCode->GetBufferSize(), nullptr, &ps)));
    REQUIRE(SUCCEEDED(dev->CreateGeometryShader(gsCode->GetBufferPointer(), gsCode->GetBufferSize(), nullptr, &gs)));
    D3D11_INPUT_ELEMENT_DESC element{"POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA,
                                     0};
    REQUIRE(
        SUCCEEDED(dev->CreateInputLayout(&element, 1, vsCode->GetBufferPointer(), vsCode->GetBufferSize(), &layout)));
    ctx->VSSetShader(vs.Get(), nullptr, 0);
    ctx->PSSetShader(ps.Get(), nullptr, 0);
    ctx->GSSetShader(gs.Get(), nullptr, 0);
    ctx->IASetInputLayout(layout.Get());
    ID3D11RenderTargetView* targets[8]{};
    targets[7] = rtv.Get();
    ctx->OMSetRenderTargets(8, targets, dsv.Get());
    ctx->CSSetUnorderedAccessViews(7, 1, uav.GetAddressOf(), nullptr);
    ctx->PSSetShaderResources(127, 1, srv.GetAddressOf());
    ctx->GSSetSamplers(15, 1, sampler.GetAddressOf());
    ctx->CSSetShader(cs.Get(), nullptr, 0);
    ctx->VSSetConstantBuffers(13, 1, cb.GetAddressOf());
    UINT stride = 16, offset = 4;
    ctx->IASetVertexBuffers(31, 1, vb.GetAddressOf(), &stride, &offset);
    ctx->IASetIndexBuffer(vb.Get(), DXGI_FORMAT_R16_UINT, 2);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINESTRIP);
    std::array<D3D11_VIEWPORT, 16> vp{};
    std::array<D3D11_RECT, 16> rect{};
    for (unsigned i = 0; i < vp.size(); ++i) {
        vp[i] = {static_cast<float>(i), 2, 13, 14, 0.2f, 0.8f};
        rect[i] = {2, 3, 11, 12 + static_cast<LONG>(i)};
    }
    ctx->RSSetViewports(16, vp.data());
    ctx->RSSetScissorRects(16, rect.data());
    D3D11_RASTERIZER_DESC rasterDesc{};
    rasterDesc.FillMode = D3D11_FILL_WIREFRAME;
    rasterDesc.CullMode = D3D11_CULL_FRONT;
    rasterDesc.ScissorEnable = true;
    ComPtr<ID3D11RasterizerState> raster;
    REQUIRE(SUCCEEDED(dev->CreateRasterizerState(&rasterDesc, &raster)));
    ctx->RSSetState(raster.Get());
    D3D11_BLEND_DESC blendDesc{};
    blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED;
    ComPtr<ID3D11BlendState> blendState;
    REQUIRE(SUCCEEDED(dev->CreateBlendState(&blendDesc, &blendState)));
    D3D11_DEPTH_STENCIL_DESC depthDesc{};
    depthDesc.DepthEnable = true;
    depthDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    depthDesc.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
    ComPtr<ID3D11DepthStencilState> depthState;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&depthDesc, &depthState)));
    float blend[4]{0.2f, 0.3f, 0.4f, 1};
    ctx->OMSetBlendState(blendState.Get(), blend, 0x12345678);
    ctx->OMSetDepthStencilState(depthState.Get(), 17);

    auto refs = References(rtv.Get());
    {
        // A geometry shader would swallow the draw, so the lighter guard stays out of the way.
        D3D11DrawGuard refused(ctx.Get());
        CHECK_FALSE(static_cast<bool>(refused));
    }
    ctx->GSSetShader(nullptr, nullptr, 0);
    ctx->PSSetShaderResources(7, 1, srv.GetAddressOf());
    ctx->PSSetConstantBuffers(0, 1, cb.GetAddressOf());
    {
        D3D11DrawGuard guard(ctx.Get());
        REQUIRE(static_cast<bool>(guard));
        const D3D11_VIEWPORT other{0, 0, 4, 4, 0, 1};
        ID3D11ShaderResourceView* none[3]{};
        ID3D11Buffer* noBuffer{};
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        ctx->OMSetDepthStencilState(nullptr, 0);
        ctx->OMSetBlendState(nullptr, nullptr, ~0u);
        ctx->RSSetViewports(1, &other);
        ctx->RSSetState(nullptr);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(nullptr, nullptr, 0);
        ctx->PSSetShader(nullptr, nullptr, 0);
        ctx->PSSetConstantBuffers(0, 1, &noBuffer);
        ctx->PSSetShaderResources(7, 3, none);
    }
    ComPtr<ID3D11ShaderResourceView> keptSRV;
    ComPtr<ID3D11Buffer> keptBuffer;
    ctx->PSGetShaderResources(7, 1, &keptSRV);
    ctx->PSGetConstantBuffers(0, 1, &keptBuffer);
    CHECK(keptSRV.Get() == srv.Get());
    CHECK(keptBuffer.Get() == cb.Get());
    // The checks below cover the rest for both guards.
    ctx->GSSetShader(gs.Get(), nullptr, 0);
    {
        D3D11PassContext pass;
        REQUIRE(SUCCEEDED(pass.Initialize(dev.Get(), ctx.Get())));
        for (int i = 0; i < 3; ++i) {
            D3D11StateGuard guard(pass);
            REQUIRE(static_cast<bool>(guard));
            D3D11_PRIMITIVE_TOPOLOGY empty;
            ctx->IAGetPrimitiveTopology(&empty);
            CHECK(empty == D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED);
            ctx->ClearState();
            const D3D11_VIEWPORT other{0, 0, 7, 9, 0, 1};
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            ctx->OMSetDepthStencilState(nullptr, 0);
            ctx->OMSetBlendState(nullptr, nullptr, ~0u);
            ctx->RSSetState(nullptr);
            ctx->RSSetViewports(1, &other);
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
    }
    CHECK(References(rtv.Get()) == refs);
    ComPtr<ID3D11DepthStencilView> restoredDepth;
    ID3D11RenderTargetView* restored[8]{};
    ctx->OMGetRenderTargets(8, restored, &restoredDepth);
    CHECK(restored[7] == rtv.Get());
    for (auto* view : restored)
        if (view)
            view->Release();
    CHECK(restoredDepth.Get() == dsv.Get());
    ComPtr<ID3D11ShaderResourceView> readSRV;
    ctx->PSGetShaderResources(127, 1, &readSRV);
    CHECK(readSRV.Get() == srv.Get());
    ComPtr<ID3D11UnorderedAccessView> readUAV;
    ctx->CSGetUnorderedAccessViews(7, 1, &readUAV);
    CHECK(readUAV.Get() == uav.Get());
    ComPtr<ID3D11ComputeShader> readCS;
    ctx->CSGetShader(&readCS, nullptr, nullptr);
    CHECK(readCS.Get() == cs.Get());
    ComPtr<ID3D11SamplerState> readSampler;
    ctx->GSGetSamplers(15, 1, &readSampler);
    CHECK(readSampler.Get() == sampler.Get());
    ComPtr<ID3D11Buffer> readBuffer;
    ctx->VSGetConstantBuffers(13, 1, &readBuffer);
    CHECK(readBuffer.Get() == cb.Get());
    ctx->IAGetVertexBuffers(31, 1, readBuffer.ReleaseAndGetAddressOf(), &stride, &offset);
    CHECK(readBuffer.Get() == vb.Get());
    CHECK(stride == 16);
    CHECK(offset == 4);
    DXGI_FORMAT format;
    ctx->IAGetIndexBuffer(readBuffer.ReleaseAndGetAddressOf(), &format, &offset);
    CHECK(readBuffer.Get() == vb.Get());
    CHECK(format == DXGI_FORMAT_R16_UINT);
    CHECK(offset == 2);
    D3D11_PRIMITIVE_TOPOLOGY topology;
    ctx->IAGetPrimitiveTopology(&topology);
    CHECK(topology == D3D11_PRIMITIVE_TOPOLOGY_LINESTRIP);
    ComPtr<ID3D11VertexShader> readVS;
    ComPtr<ID3D11PixelShader> readPS;
    ComPtr<ID3D11GeometryShader> readGS;
    ComPtr<ID3D11InputLayout> readLayout;
    ctx->VSGetShader(&readVS, nullptr, nullptr);
    ctx->PSGetShader(&readPS, nullptr, nullptr);
    ctx->GSGetShader(&readGS, nullptr, nullptr);
    ctx->IAGetInputLayout(&readLayout);
    CHECK(readVS.Get() == vs.Get());
    CHECK(readPS.Get() == ps.Get());
    CHECK(readGS.Get() == gs.Get());
    CHECK(readLayout.Get() == layout.Get());
    ComPtr<ID3D11RasterizerState> readRaster;
    ctx->RSGetState(&readRaster);
    CHECK(readRaster.Get() == raster.Get());
    UINT count = 16;
    decltype(vp) readVP{};
    ctx->RSGetViewports(&count, readVP.data());
    CHECK(count == 16);
    CHECK(memcmp(&vp, &readVP, sizeof(vp)) == 0);
    decltype(rect) readRect{};
    ctx->RSGetScissorRects(&count, readRect.data());
    CHECK(count == 16);
    CHECK(memcmp(&rect, &readRect, sizeof(rect)) == 0);
    UINT mask{}, stencil{};
    float readBlend[4]{};
    ComPtr<ID3D11BlendState> readBlendState;
    ctx->OMGetBlendState(&readBlendState, readBlend, &mask);
    CHECK(readBlendState.Get() == blendState.Get());
    CHECK(mask == 0x12345678u);
    CHECK(memcmp(blend, readBlend, sizeof(blend)) == 0);
    ComPtr<ID3D11DepthStencilState> readDepthState;
    ctx->OMGetDepthStencilState(&readDepthState, &stencil);
    CHECK(readDepthState.Get() == depthState.Get());
    CHECK(stencil == 17);
    // Also exercise the zero-viewport and null blend/rasterizer round-trip.
    ctx->RSSetViewports(0, nullptr);
    ctx->RSSetState(nullptr);
    ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    {
        D3D11PassContext emptyPass;
        REQUIRE(SUCCEEDED(emptyPass.Initialize(dev.Get(), ctx.Get())));
        D3D11StateGuard guard(emptyPass);
        REQUIRE(static_cast<bool>(guard));
        ctx->RSSetViewports(1, vp.data());
        ctx->RSSetState(raster.Get());
        ctx->OMSetBlendState(blendState.Get(), blend, 0x12345678u);
    }
    count = 16;
    ctx->RSGetViewports(&count, readVP.data());
    CHECK(count == 0);
    readRaster.Reset();
    ctx->RSGetState(&readRaster);
    CHECK(readRaster.Get() == nullptr);
    readBlendState.Reset();
    ctx->OMGetBlendState(&readBlendState, readBlend, &mask);
    CHECK(readBlendState.Get() == nullptr);
    CHECK(mask == 0xFFFFFFFFu);
    ctx->ClearState();
    ctx->Flush();
}
void TestDevice(D3D_DRIVER_TYPE driver) {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const auto hr = D3D11CreateDevice(nullptr, driver, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    REQUIRE(SUCCEEDED(hr));
    ExerciseContext(dev, ctx);
    ctx.Reset();
    CHECK(dev.Detach()->Release() == 0);
}
} // namespace

TEST_CASE("WARP immediate context restores bindings and releases the device") {
    TestDevice(D3D_DRIVER_TYPE_WARP);
}
#ifdef SNAN_HARDWARE_TESTS
TEST_CASE("Hardware immediate context restores bindings and releases the device") {
    TestDevice(D3D_DRIVER_TYPE_HARDWARE);
}
#endif

TEST_CASE("Only a rooted incoming strip can keep a drawn terrain view while references attach", "[terrain][handoff]") {
    using Grid = terrain::Ownership::Grid;
    terrain::Ownership state;
    const int main{}, camera{}, root{}, other{};
    const terrain::Ownership::View view{&root, &camera};
    const Grid oldCenter{7, -5}, west{6, -5}, entry{4, -5};
    CHECK_FALSE(state.Incoming(1, view, west, entry));
    state.Begin(1, view, oldCenter);
    state.End(1, &main, true);
    CHECK_FALSE(state.Incoming(2, view, west, entry));  // No virtual draw yet.
    state.Begin(2, view, oldCenter);
    REQUIRE(state.Selected(2, &main) == oldCenter);
    state.End(2, &main, true);
    CHECK(state.Incoming(3, view, west, entry));
    CHECK(state.Incoming(3, view, {6, -6}, {4, -8}));  // Diagonal corner.
    CHECK_FALSE(state.Incoming(3, view, west, {5, -5}));  // Existing cell.
    CHECK_FALSE(state.Incoming(3, view, west, {3, -5}));  // Too far out.
    CHECK_FALSE(state.Incoming(3, view, {5, -5}, entry));  // Skipped a grid.
    CHECK_FALSE(state.Incoming(3, {&other, &camera}, west, entry));
    CHECK_FALSE(state.Incoming(3, {&root, &other}, west, entry));
    CHECK_FALSE(state.Incoming(4, view, west, entry));
    state.Begin(3, view, west, true);
    CHECK(state.Selected(3, &main) == west);
    state.End(3, &main, true);
    CHECK(state.Incoming(4, view, west, entry));
    CHECK_FALSE(state.Incoming(4, view, {8, -5}, {10, -5}));  // Across the original anchor.
    CHECK_FALSE(state.Incoming(4, view, {6, -6}, {4, -8}));  // Second pending destination.
    CHECK_FALSE(state.Incoming(4, view, {5, -5}, {3, -5}));
    state.Begin(4, view, west);
    state.End(4, &main, true);
    CHECK_FALSE(state.Incoming(5, view, west, entry));
    CHECK(state.Incoming(5, view, {5, -5}, {3, -5}));
    state.Begin(5, view, Grid{5, -5}, true);
    state.End(5, &main, false);
    CHECK_FALSE(state.Incoming(6, view, {5, -5}, {3, -5}));
    state.Reset();
    CHECK_FALSE(state.Incoming(6, view, west, entry));

    // Changing the accumulator at composition cannot establish an anchor.
    state.Begin(7, view, oldCenter);
    state.End(7, &main, true);
    state.Begin(8, view, oldCenter);
    CHECK_FALSE(state.Selected(8, &other));
    state.End(8, &other, true);
    CHECK_FALSE(state.Incoming(9, view, west, entry));
    state.Begin(9, view, oldCenter);
    CHECK(state.Selected(9, &other) == oldCenter);
    state.End(9, &other, true);
    CHECK(state.Incoming(10, view, west, entry));
    state.Begin(10, view, west, true);
    state.End(10, &main, true);
    CHECK_FALSE(state.Incoming(11, view, west, entry));

    // Losing coverage cancels even the previous frame's attachment
    // permission. An End arriving after Close must fail in the same way.
    state.Begin(11, view, oldCenter);
    state.End(11, &main, true);
    CHECK(state.Incoming(12, view, west, entry));
    state.Begin(12, view, std::nullopt);
    CHECK_FALSE(state.Incoming(12, view, west, entry));
    state.End(12, &main, true);
    state.Begin(13, view, oldCenter);
    CHECK_FALSE(state.Selected(13, &main));
    state.End(13, &main, true);
    state.Begin(14, view, oldCenter);
    CHECK(state.Selected(14, &main) == oldCenter);
    state.Close();
    state.End(14, &main, true);
    CHECK_FALSE(state.Incoming(15, view, west, entry));
}

TEST_CASE("Incoming LAND requires four visible live mesh children under the same cell", "[terrain][handoff]") {
    struct Node;
    struct Link {
        Node* value;
        Node* get() const { return value; }
    };
    struct Node {
        Node* parent{};
        std::vector<Link> children;
        bool hidden{}, landscape{}, isShape{};
        bool GetAppCulled() const { return hidden; }
        Node* AsNode() { return isShape ? nullptr : this; }
        const auto& GetChildren() const { return children; }
    };
    Node cell, group, other, unrelated, meshes[4], shapes[4];
    Node* quadrants[4]{};
    cell.children = {{&other}, {&group}};
    group.parent = other.parent = &cell;
    for (int i = 0; i < 4; ++i) {
        quadrants[i] = &meshes[i];
        group.children.push_back({&meshes[i]});
        meshes[i].parent = &group;
        meshes[i].children = {{&shapes[i]}};
        shapes[i].parent = &meshes[i];
        shapes[i].landscape = true;
    }
    const auto isLand = [](const Node& n) { return n.landscape; };
    const auto mask = [&] { return terrain::RootedQuadrants(&cell, quadrants, isLand); };
    CHECK(mask() == 15);
    CHECK(terrain::RootedQuadrants<Node>(nullptr, quadrants, isLand) == 0);
    unrelated.parent = &meshes[2];
    meshes[2].children.insert(meshes[2].children.begin(), {&unrelated});
    CHECK(mask() == 15);
    unrelated.landscape = true;
    CHECK(mask() == 11);
    unrelated.landscape = false;
    for (unsigned i = 0; i < 4; ++i) {
        const auto incomplete = 15u ^ (1u << i);
        shapes[i].hidden = true;
        CHECK(mask() == incomplete);
        shapes[i].hidden = false;
        shapes[i].landscape = false;
        CHECK(mask() == incomplete);
        shapes[i].landscape = true;
        shapes[i].parent = &other;
        CHECK(mask() == incomplete);
        shapes[i].parent = &meshes[i];
        meshes[i].hidden = true;
        CHECK(mask() == incomplete);
        meshes[i].hidden = false;
        meshes[i].isShape = true;
        CHECK(mask() == incomplete);
        meshes[i].isShape = false;
        meshes[i].parent = &other;
        CHECK(mask() == 0);
        meshes[i].parent = &group;
        quadrants[i] = nullptr;
        CHECK(mask() == 0);
        quadrants[i] = quadrants[(i + 1) % 4];
        CHECK(mask() == 0);
        quadrants[i] = &meshes[i];
    }
    cell.hidden = true;
    CHECK(mask() == 0);
    cell.hidden = false;
    group.hidden = true;
    CHECK(mask() == 0);
    group.hidden = false;
    group.parent = &group;
    CHECK(mask() == 0);
    group.parent = &cell;
    CHECK(mask() == 15);
    group.children[0] = {&meshes[1]};
    CHECK(mask() == 0);
    group.children.clear();
    CHECK(mask() == 0);
}

TEST_CASE("An incomplete terrain move can only finish its own incoming strip", "[terrain][handoff]") {
    using Grid = terrain::Ownership::Grid;
    const int main{}, camera{}, root{};
    const terrain::Ownership::View view{&root, &camera};
    const Grid origin{-12, 8};
    const auto admitted = [&](const terrain::Ownership& state, unsigned frame, Grid center) {
        unsigned count{};
        for (int x = -3; x <= 3; ++x) for (int y = -3; y <= 3; ++y) {
            const Grid cell{center.first + x, center.second + y};
            if (state.Incoming(frame, view, center, cell)) {
                ++count;
                CHECK(std::abs(x) <= 2);
                CHECK(std::abs(y) <= 2);
                CHECK((std::abs(cell.first - origin.first) > 2 || std::abs(cell.second - origin.second) > 2));
            }
        }
        return count;
    };
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) {
        if (!dx && !dy) continue;
        CAPTURE(dx, dy);
        terrain::Ownership state;
        state.Begin(1, view, origin);
        state.End(1, &main, true);
        state.Begin(2, view, origin);
        state.End(2, &main, true);
        const Grid dest{origin.first + dx, origin.second + dy};
        const unsigned size = dx && dy ? 9u : 5u;
        const unsigned initial = admitted(state, 3, dest);
        REQUIRE(initial == size);
        state.Begin(3, view, dest, true);
        state.End(3, &main, true);
        for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) {
            const Grid candidate{origin.first + x, origin.second + y};
            const unsigned count = admitted(state, 4, candidate);
            CHECK(count == (candidate == dest ? size : 0u));
        }
        state.Begin(4, view, dest);
        state.End(4, &main, true);
        const unsigned remaining = admitted(state, 5, dest);
        CHECK(remaining == 0);
        CHECK(state.Incoming(5, view, {dest.first + dx, dest.second + dy},
                             {dest.first + 3 * dx, dest.second + 3 * dy}));
    }
}

TEST_CASE("Only a stable world camera can exchange a validated terrain grid", "[terrain][handoff]") {
    using Grid = terrain::Ownership::Grid;
    terrain::Ownership state;
    const int main{}, other{}, camera{}, reflection{}, root{}, replacement{};
    const terrain::Ownership::View view{&root, &camera};
    const Grid first{4, -5}, next{5, -5};
    state.Begin(1, view, first);
    CHECK_FALSE(state.OwnsCamera(&camera));
    CHECK_FALSE(state.Selected(1, &main));
    state.End(1, &main, true);
    state.Begin(2, view, first);
    CHECK(state.OwnsCamera(&camera));
    CHECK_FALSE(state.OwnsCamera(nullptr));
    CHECK_FALSE(state.OwnsCamera(&reflection));
    CHECK(state.Selected(2, &main) == first);
    CHECK_FALSE(state.Selected(2, &other));
    CHECK_FALSE(state.Selected(2, nullptr));
    CHECK_FALSE(state.Selected(3, &main));
    state.End(2, &main, true);
    CHECK_FALSE(state.OwnsCamera(&camera));
    state.Begin(3, view, next);
    CHECK(state.Selected(3, &main) == next);
    state.Close(); // Engine skipped the rest of the view.
    CHECK_FALSE(state.OwnsCamera(&camera));
    CHECK_FALSE(state.Selected(3, &main));
    state.Begin(4, view, next);
    CHECK_FALSE(state.OwnsCamera(&camera));
    state.End(4, &main, true);
    state.Begin(5, view, {}); // Detached cell or failed perimeter check.
    CHECK_FALSE(state.OwnsCamera(&camera));
    state.End(5, &main, true);
    state.Begin(6, view, next);
    CHECK_FALSE(state.OwnsCamera(&camera));
    state.End(6, &main, true);
    state.Begin(7, {&replacement, &camera}, next);
    CHECK_FALSE(state.OwnsCamera(&camera));
    state.End(7, &main, true);
    const terrain::Ownership::View changed{&replacement, &reflection};
    state.Begin(8, changed, next);
    CHECK_FALSE(state.OwnsCamera(&reflection));
    state.End(8, &main, false);
    state.Begin(9, changed, next);
    CHECK_FALSE(state.OwnsCamera(&reflection));
    state.End(9, &other, true);
    state.Begin(10, changed, next);
    CHECK(state.OwnsCamera(&reflection));
    CHECK_FALSE(state.Selected(10, &main));
    CHECK(state.Selected(10, &other) == next);
    state.Reset(); // Hot disable, teardown or menu transition.
    CHECK_FALSE(state.Selected(10, &other));
    CHECK_FALSE(state.OwnsCamera(&reflection));
    state.Begin(11, changed, next);
    CHECK_FALSE(state.OwnsCamera(&reflection));
    state.End(11, &main, true);
    state.Begin(12, {nullptr, &reflection}, next);
    CHECK_FALSE(state.OwnsCamera(&reflection));
    state.End(12, &main, true);
    state.Begin(13, {&replacement, nullptr}, next);
    CHECK_FALSE(state.Selected(13, &main));
}

TEST_CASE("Terrain visibility requires a bounded path to the distant root", "[terrain][handoff]") {
    struct Node { Node* parent{}; };
    Node root{}, local{}, tile{&root}, parent{&tile};
    CHECK_FALSE(terrain::BelowRoot<Node>(nullptr, &root));
    CHECK_FALSE(terrain::BelowRoot<Node>(&parent, nullptr));
    CHECK(terrain::BelowRoot(&parent, &root));
    CHECK_FALSE(terrain::BelowRoot(&parent, &local));
    tile.parent = &parent;
    CHECK_FALSE(terrain::BelowRoot(&parent, &root));
}

TEST_CASE("Hills keep their shadows while the sun touches the horizon", "[terrain]") {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx)));
    // A ridge 2,000 units high at x = 7 over flat ground, with the sun low in the east.
    snan::world::TerrainHeightfield land{0, 0, 9, 3, std::vector<std::uint16_t>(27, 32768)};
    for (std::size_t y = 0; y < 3; ++y) land.samples[y * 9 + 7] = 33768;
    snan::viewer::TerrainLighting lighting(land, true);
    const auto shadowAtWest = [&](float height) {
        const float n = std::sqrt(1.f - height * height);
        const auto binding = lighting.Prepare(dev.Get(), {n, 0.f, height});
        if (!binding.current) return -1.f;
        ComPtr<ID3D11Resource> texture;
        binding.current->GetResource(&texture);
        D3D11_TEXTURE2D_DESC desc{};
        ComPtr<ID3D11Texture2D> source, copy;
        REQUIRE(SUCCEEDED(texture.As(&source)));
        source->GetDesc(&desc);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, nullptr, &copy)));
        ctx->CopyResource(copy.Get(), source.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        REQUIRE(SUCCEEDED(ctx->Map(copy.Get(), 0, D3D11_MAP_READ, 0, &map)));
        const float z = (float(static_cast<const std::uint16_t*>(map.pData)[0]) - 32768.f) * 2.f;
        ctx->Unmap(copy.Get(), 0);
        return z;
    };
    const float low = shadowAtWest(.07f);
    CHECK(low > 1800.f);
    CHECK(low < 2000.f);
    CHECK(shadowAtWest(0.f) == low);
    CHECK(shadowAtWest(-.05f) == low);
    CHECK(shadowAtWest(.3f) < low);
    CHECK(shadowAtWest(-.5f) == -1.f); // Well below the horizon there is no sun to shade.
}
TEST_CASE("Exterior transitions count consecutive null frames only outside loading screens") {
    unsigned frames{};
    auto warm = [&](bool hasWorld = false, bool interior = false, bool main = false, bool loading = false) {
        return shadow::KeepExteriorWarm(true, hasWorld, interior, main, loading, frames);
    };
    for (unsigned i = 0; i < 119; ++i)
        REQUIRE(warm());
    CHECK_FALSE(warm());
    CHECK(warm(false, false, false, true));
    CHECK(frames == 0);
    CHECK(warm());
    CHECK_FALSE(warm(true));
    CHECK(frames == 0);
    CHECK_FALSE(warm(false, true, false, true));
    CHECK_FALSE(warm(false, false, true, true));
    CHECK_FALSE(shadow::KeepExteriorWarm(false, false, false, false, true, frames));
}

TEST_CASE("Static shadow registration accepts only stationary allowed references and casters") {
    using R = shadow::ReferenceEligibility;
    R r{shadow::Base::Static, true};
    CHECK(r.Allows(false));
    for (auto field :
         {&R::actor, &R::dynamic, &R::disabled, &R::deleted, &R::destroyed, &R::pendingDelete, &R::unsafeExtra}) {
        r.*field = true;
        CHECK_FALSE(r.Allows(true));
        r.*field = false;
    }
    r.reference = false;
    CHECK_FALSE(r.Allows(true));
    r.reference = true;
    r.base = shadow::Base::Collection;
    CHECK(r.Allows(false));
    r.base = shadow::Base::Tree;
    CHECK_FALSE(r.Allows(false));
    CHECK(r.Allows(true));
    r.base = shadow::Base::Other;
    CHECK_FALSE(r.Allows(true));

    using Collision = shadow::Collision;
    CHECK(shadow::AllowsBranch(false, false, false, Collision::None));
    CHECK(shadow::AllowsBranch(false, false, false, Collision::Fixed));
    CHECK_FALSE(shadow::AllowsBranch(false, false, false, Collision::UnverifiedOrMoving));
    CHECK_FALSE(shadow::AllowsBranch(false, true, false, Collision::Fixed));
    CHECK_FALSE(shadow::AllowsBranch(true, false, false, Collision::None));
    CHECK_FALSE(shadow::AllowsBranch(false, false, true, Collision::None));

    using S = shadow::ShapeEligibility;
    S s{true, true, true};
    CHECK(s.Allows(false));
    for (auto field : {&S::staticTriangles, &S::lighting, &S::castsShadow}) {
        s.*field = false;
        CHECK_FALSE(s.Allows(true));
        s.*field = true;
    }
    s.unsupportedFlags = true;
    CHECK_FALSE(s.Allows(true));
    s.unsupportedFlags = false;
    s.blend = true;
    CHECK_FALSE(s.Allows(true));
    s.test = true;
    CHECK_FALSE(s.Allows(false));
    CHECK(s.Allows(true));
    s.blend = false;
    CHECK_FALSE(s.Allows(false));
    CHECK(s.Allows(true));
}

TEST_CASE("Baked transform rows rotate and scale the center; drift evicts exactly once") {
    shadow::Transform t{{10, 20, 30}, {0, -1, 0, 1, 0, 0, 0, 0, 1}, 2};
    auto instance = shadow::MakeInstance(t, {1, 2, 3, 4});
    CHECK(instance.worldSphere == std::array<float, 4>{6, 22, 36, 8});
    CHECK(instance.worldRow0 == std::array<float, 4>{0, -2, 0, 10});
    for (unsigned component = 0; component < 14; ++component) {
        shadow::Registration entry{t, 42};
        std::uint32_t output{};
        auto current = t;
        current.rotate[0] += 0.0009f;
        CHECK(entry.TrySuppress(true, current, output));
        CHECK(output == UINT32_MAX);
        if (component < 3)
            current.translate[component] += 0.002f;
        else if (component < 12)
            current.rotate[component - 3] += 0.002f;
        else if (component == 12)
            current.scale += 0.002f;
        CHECK_FALSE(entry.TrySuppress(component != 13, current, output));
        CHECK(output == 42);
        CHECK_FALSE(entry.TrySuppress(true, t, output));
        CHECK(output == UINT32_MAX);
    }
}
TEST_CASE("Shadow vertex decoding respects encoded offsets, precision and byte bounds") {
    std::array<std::uint16_t, 8> halves{0, 0, 0xbc00, 0x0001, 0x7bff, 0x7c00, 0x3800, 0xc000};
    auto bytes = std::as_bytes(std::span(halves));
    snan::ShadowVertex v;
    REQUIRE(shadow::DecodeVertex(bytes, 4, false, true, 12, v));
    CHECK(v.x == -1);
    CHECK(v.y == std::ldexp(1.0f, -24));
    CHECK(v.z == 65504);
    CHECK(v.u == .5f);
    CHECK(v.v == -2);
    CHECK_FALSE(shadow::DecodeVertex(bytes.first(15), 4, false, true, 12, v));
    CHECK_FALSE(shadow::DecodeVertex(bytes.first(11), 4, false, false, 0, v));
    halves[2] = 0x7e00;
    CHECK_FALSE(shadow::DecodeVertex(bytes, 4, false, false, 0, v));
    std::array<float, 4> floats{0, 1.25f, -118.5f, 4097.f};
    REQUIRE(shadow::DecodeVertex(std::as_bytes(std::span(floats)), 4, true, false, 0, v));
    CHECK(v.x == 1.25f);
    CHECK(v.y == -118.5f);
    CHECK(v.z == 4097.f);
}

TEST_CASE("NiPlane constant is subtracted on the positive side and normalized with the normal") {
    DirectX::XMFLOAT4 p;
    REQUIRE(shadow::WorldPlane(0, -2, 0, 6, p));
    auto distance = [&](float y) { return p.y * y + p.w; };
    CHECK(distance(-3) == 0);
    CHECK(distance(-4) == 1);
    CHECK(distance(0) == -3);
    CHECK_FALSE(shadow::WorldPlane(0, 0, 0, 2, p));
    CHECK_FALSE(shadow::WorldPlane(0, 1, 0, std::numeric_limits<float>::infinity(), p));
}

TEST_CASE("A thinned grass plant keeps a third of its cards over about the same area", "[grass]") {
    std::vector<snan::SgrsGrassVertex> v;
    std::vector<std::uint32_t> x;
    for (std::uint32_t i = 0; i < 9; ++i) {
        const float a = i * .7f, c = std::cos(a) * 20.f, s = std::sin(a) * 20.f, ox = float(i % 3) * 30.f - 30.f, oy = float(i / 3) * 30.f - 30.f;
        for (auto [side, z] : {std::pair{-1.f, 0.f}, {1.f, 0.f}, {1.f, 50.f}, {-1.f, 50.f}})
            v.push_back({{ox + side * c, oy + side * s, z}});
        for (auto k : {0u, 1u, 2u, 2u, 3u, 0u}) x.push_back(i * 4 + k);
    }
    const auto t = snan::viewer::MakeThinGrass(v, x);
    REQUIRE(t);
    CHECK(t->vertices.size() == v.size());
    CHECK(t->indices.size() == x.size() / 3);
    const auto area = [](const auto& p, const auto& idx) {
        float sum = 0;
        for (std::size_t i = 0; i < idx.size(); i += 6)
            sum += std::hypot(p[idx[i + 1]].pos[0] - p[idx[i]].pos[0], p[idx[i + 1]].pos[1] - p[idx[i]].pos[1]) * 50.f;
        return sum;
    };
    CHECK(area(t->vertices, t->indices) > .5f * area(v, x));
    float radius = 0;
    for (auto& p : v) radius = std::max(radius, std::hypot(p.pos[0], p.pos[1]));
    for (auto& p : t->vertices) CHECK(std::hypot(p.pos[0], p.pos[1]) <= radius * snan::viewer::kThinGrassSpread * 1.0001f);
    // Two cards leave nothing to thin, and a bad index is refused.
    CHECK_FALSE(snan::viewer::MakeThinGrass(std::span(v).first(8), std::span(x).first(12)));
    x[0] = 99;
    CHECK_FALSE(snan::viewer::MakeThinGrass(v, x));
}
TEST_CASE("ENB ambient follows AmbientLightingIntensity at every hour, whatever the image-based lighting settings", "[ambient]") {
    auto path = std::filesystem::current_path() / ("ibl-ambient-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    {
        std::ofstream out(path);
        out << "[GLOBAL]\nUseEffect=true\n"
            << "[EFFECT]\nEnableImageBasedLighting=true\nEnableSkylighting=true\n"
            << "[ENVIRONMENT]\nIgnoreWeatherSystem=true\n";
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            out << "AmbientLightingIntensity" << time << "=1.0\n"
                << "DirectLightingIntensity" << time << "=0.8\n"
                << "FogColorMultiplier" << time << "=1.0\n"
                << "FogCurveMultiplier" << time << "=1.0\n";
        }
        out << "[SKY]\n"
            << "GradientIntensityDawn=0.25\nGradientIntensitySunrise=0.8\nGradientIntensityDay=1.5\n"
            << "GradientIntensitySunset=0.8\nGradientIntensityDusk=0.2\nGradientIntensityNight=0.12\n"
            << "[IMAGEBASEDLIGHTING]\n"
            << "MultiplicativeAmountDawn=0.6\nMultiplicativeAmountSunrise=0.6\nMultiplicativeAmountDay=0.45\n"
            << "MultiplicativeAmountSunset=0.6\nMultiplicativeAmountDusk=0.6\nMultiplicativeAmountNight=1.0\n"
            << "[WINDOWLIGHT]\nIgnoreWeatherSystem=true\n"
            << "IntensityDawn=0.1\nIntensitySunrise=0.35\nIntensityDay=1.1\n"
            << "IntensitySunset=1.2\nIntensityDusk=1.7\nIntensityNight=1.7\n";
    }
    const auto preset = ExteriorPreset::Load(path);
    REQUIRE(preset);
    const auto sunrise = preset->Sample({0, 1, 0, 0, 0, 0});
    const auto day = preset->Sample({0, 0, 1, 0, 0, 0});
    const auto sunset = preset->Sample({0, 0, 0, 1, 0, 0});
    const auto dusk = preset->Sample({0, 0, 0, 0, 1, 0});
    const auto night = preset->Sample({0, 0, 0, 0, 0, 1});
    REQUIRE((sunrise && day && sunset && dusk && night));
    for (const auto& light : {sunrise, day, sunset, dusk, night})
        CHECK(light->ambient == 1.0f);
    CHECK(day->HasWindowLight());
    CHECK(night->windowLightIntensity == 1.7f);

    SkyrimFrameSnapshot nightFrame{};
    nightFrame.sunColor = {1.f, 1.f, 1.f};
    nightFrame.sunAmbient = {1.f, 1.f, 1.f};
    nightFrame.directionalAmbient[2][0] = {1.f, 1.f, 1.f};
    nightFrame.directionalAmbientTransform[0] = {0.f, 0.f, 0.f, 1.f};
    night->Apply(nightFrame);
    CHECK(nightFrame.sunColor.x == 0.8f);
    CHECK(nightFrame.sunAmbient.x == 1.f);
    CHECK(nightFrame.directionalAmbient[2][0].x == 1.f);
    CHECK(nightFrame.directionalAmbientTransform[0].w == 1.f);
}

TEST_CASE("Exterior panes keep the same depth handoff at night and during the day", "[ambient][fx]") {
    SkyrimFrameSnapshot frame{};
    frame.settings.groundShadows = frame.settings.objectHandoff = frame.settings.enableDistantFx = true;
    frame.nativeShadowRange = 8145.f;
    DirectX::XMStoreFloat4x4(&frame.projMat, DirectX::XMMatrixPerspectiveFovLH(1.f, 1.f, 15.f, 353840.f));
    frame.viewProjMat = frame.projMat;
    // Default (ShadowRangeHandoff=false): GroundShadows keeps distant sun shadows active without
    // overdrawing loaded active cells via nativeShadowRange / ObjectDepthPull.
    {
        const auto p = NaniteRuntimeBackend::MakeRenderParams(frame, false);
        CHECK(p.groundShadows);
        CHECK(p.distantSunShadows);
        CHECK(p.nativeShadowRange == 0.f);
    }
    frame.settings.shadowRangeHandoff = true;
    for (const auto eye : {DirectX::XMFLOAT3{2500, -24000, 1500}, DirectX::XMFLOAT3{15250, -11000, -1100}}) {
        frame.posAdjust = eye;
        for (const float hour : {14.1f, 23.f}) {
            frame.gameHour = hour;
            const auto p = NaniteRuntimeBackend::MakeRenderParams(frame, false);
            CHECK(p.enableDistantFx);
            CHECK(p.nativeShadowRange == frame.nativeShadowRange);
            CHECK(p.windowGlowColor.x == (hour == 23.f ? 1.9f : 0.f));
        }
    }
    CHECK(NaniteRuntimeBackend::MakeRenderParams(frame, true).nativeShadowRange == 0.f);
    frame.parentLod = true;
    CHECK(NaniteRuntimeBackend::MakeRenderParams(frame, false).nativeShadowRange == 0.f);
}

TEST_CASE("Exterior window glow schedule is off during midday and ramps across dusk and dawn", "[ambient]") {
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(-1.f) == 0.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(25.f) == 0.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(std::numeric_limits<float>::quiet_NaN()) == 0.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(7.5f) == 0.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(11.0f) == 0.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(18.0f) == 0.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(19.0f) == 0.5f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(20.0f) == 1.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(23.0f) == 1.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(0.0f) == 1.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(5.0f) == 1.f);
    CHECK(SkyrimFrameSnapshot::ComputeWindowGlowFactor(6.25f) == 0.5f);
}

TEST_CASE("Per-weather ENB presets load _weatherlist.ini, match 24-bit form IDs, inherit global flags, and blend transitions", "[ambient]") {
    const auto dir = std::filesystem::current_path() / ("enb-weather-" + std::to_string(GetCurrentProcessId()));
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } cleanup{dir};
    std::error_code ec;
    std::filesystem::create_directories(dir / "enbseries" / "Weather", ec);

    const auto mainIni = dir / "enbseries.ini";
    {
        std::ofstream out(mainIni);
        out << "[GLOBAL]\nUseEffect=true\n"
            << "[WEATHER]\nEnableMultipleWeathers=true\n"
            << "[EFFECT]\nEnableImageBasedLighting=true\nEnableSkylighting=true\n"
            << "[ENVIRONMENT]\nIgnoreWeatherSystem=false\n"
            << "DirectLightingColorFilterHDRWeighting=false\n"
            << "FogColorFilterHDRWeighting=false\n";
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            out << "AmbientLightingIntensity" << time << "=0.9\n"
                << "DirectLightingIntensity" << time << "=1.0\n"
                << "FogColorMultiplier" << time << "=1.0\n"
                << "FogCurveMultiplier" << time << "=1.0\n"
                << "FogAmountMultiplier" << time << "=1.0\n"
                << "FogColorCurve" << time << "=1.0\n"
                << "FogColorFilterAmount" << time << "=0.0\n"
                << "FogColorFilter" << time << "=1, 1, 1\n";
        }
        out << "[SKY]\nIgnoreWeatherSystem=false\n"
            << "GradientIntensityDawn=0.25\nGradientIntensitySunrise=0.8\nGradientIntensityDay=1.5\n"
            << "GradientIntensitySunset=0.8\nGradientIntensityDusk=0.2\nGradientIntensityNight=0.12\n"
            << "[IMAGEBASEDLIGHTING]\nIgnoreWeatherSystem=false\n"
            << "MultiplicativeAmountDawn=0.6\nMultiplicativeAmountSunrise=0.6\nMultiplicativeAmountDay=0.35\n"
            << "MultiplicativeAmountSunset=0.6\nMultiplicativeAmountDusk=0.6\nMultiplicativeAmountNight=1.0\n"
            << "[WINDOWLIGHT]\nIgnoreWeatherSystem=true\n"
            << "IntensityDawn=0.1\nIntensitySunrise=0.35\nIntensityDay=1.1\n"
            << "IntensitySunset=1.2\nIntensityDusk=1.7\nIntensityNight=0.45\n";
    }
    // Missing _weatherlist.ini must fail cleanly.
    CHECK_FALSE(ExteriorPreset::Load(mainIni));

    {
        std::ofstream out(dir / "enbseries" / "_weatherlist.ini");
        out << "[WEATHER001]\nFileName=Weather/Clear_PF.ini\nWeatherIDs=81a, 10a234,\n"
            << "[WEATHER002]\nFileName=Weather/Storm.ini\nWeatherIDs=0x10a242\n"
            << "[WEATHER003]\nFileName=\nWeatherIDs=12345\n"
            << "[WEATHER004]\nFileName=Weather/Missing.ini\nWeatherIDs=99999\n";
    }
    {
        std::ofstream out(dir / "enbseries" / "Weather" / "Clear_PF.ini");
        out << "[ENVIRONMENT]\n";
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            const bool night = std::string_view(time) == "Night";
            out << "AmbientLightingIntensity" << time << "=" << (night ? "0.24" : "1.05") << '\n'
                << "DirectLightingIntensity" << time << "=" << (night ? "0.5" : "1.0") << '\n'
                << "FogColorMultiplier" << time << "=" << (night ? "0.2" : "1.85") << '\n'
                << "FogCurveMultiplier" << time << "=" << (night ? "0.7" : "0.9") << '\n'
                << "FogAmountMultiplier" << time << "=" << (night ? "2.0" : "1.25") << '\n'
                << "FogColorCurve" << time << "=" << (night ? "1.0" : "1.4") << '\n'
                << "FogColorFilterAmount" << time << "=" << (night ? "0.02" : "0.0") << '\n'
                << "FogColorFilter" << time << "=" << (night ? "0.275, 0.275, 0.275" : "0.294, 0.412, 0.765") << '\n';
        }
        out << "[SKY]\n"
            << "GradientIntensityDawn=1.15\nGradientIntensitySunrise=1.2\nGradientIntensityDay=1.65\n"
            << "GradientIntensitySunset=1.2\nGradientIntensityDusk=1.0\nGradientIntensityNight=0.400001\n"
            << "[IMAGEBASEDLIGHTING]\n"
            << "MultiplicativeAmountDawn=0.5\nMultiplicativeAmountSunrise=0.5\nMultiplicativeAmountDay=0.15\n"
            << "MultiplicativeAmountSunset=0.55\nMultiplicativeAmountDusk=1.0\nMultiplicativeAmountNight=1.0\n"
            << "[WINDOWLIGHT]\n"
            << "IntensityDawn=0.85\nIntensitySunrise=0.85\nIntensityDay=0.7\n"
            << "IntensitySunset=0.85\nIntensityDusk=0.85\nIntensityNight=0.9\n";
    }
    {
        std::ofstream out(dir / "enbseries" / "Weather" / "Storm.ini");
        out << "[ENVIRONMENT]\n";
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            out << "AmbientLightingIntensity" << time << "=0.44\n"
                << "DirectLightingIntensity" << time << "=0.30\n"
                << "FogColorMultiplier" << time << "=0.60\n"
                << "FogCurveMultiplier" << time << "=1.10\n"
                << "FogAmountMultiplier" << time << "=1.0\n"
                << "FogColorCurve" << time << "=1.0\n"
                << "FogColorFilterAmount" << time << "=0.0\n"
                << "FogColorFilter" << time << "=1, 1, 1\n";
        }
    }

    const auto preset = ExteriorPreset::Load(mainIni);
    REQUIRE(preset);
    CHECK(preset->HasWeatherPresets());
    CHECK(preset->WeatherPresetCount() == 2);
    CHECK(preset->WeatherIdCount() == 3);
    CHECK(preset->MatchesWeather(0x0000081Au));
    CHECK(preset->MatchesWeather(0x0510A234u)); // Matches lower 24-bit form ID across load-order prefix.
    CHECK(preset->MatchesWeather(0x0010A242u));
    CHECK_FALSE(preset->MatchesWeather(0x00099999u));

    const auto clearNight = preset->SampleWeather({0, 0, 0, 0, 0, 1}, 0x0000081Au);
    REQUIRE(clearNight);
    CHECK(std::abs(clearNight->ambient - 0.24f) < 1e-5f);
    CHECK(std::abs(clearNight->direct - 0.50f) < 1e-5f);
    CHECK(std::abs(clearNight->fogColor - 0.20f) < 1e-5f);
    CHECK(clearNight->HasImageFog());
    // Global [WINDOWLIGHT] IgnoreWeatherSystem=true must win over Clear_PF.ini's 0.9.
    CHECK(clearNight->HasWindowLight());
    CHECK(std::abs(clearNight->windowLightIntensity - 0.45f) < 1e-5f);

    const auto clearDay = preset->SampleWeather({0, 0, 1, 0, 0, 0}, 0x0510A234u);
    REQUIRE(clearDay);
    CHECK(std::abs(clearDay->ambient - 1.05f) < 1e-5f);

    // Unmapped weather falls back cleanly to global enbseries.ini slots.
    const auto fallbackNight = preset->SampleWeather({0, 0, 0, 0, 0, 1}, 0x00099999u);
    REQUIRE(fallbackNight);
    CHECK(std::abs(fallbackNight->ambient - 0.90f) < 1e-5f);
    CHECK(std::abs(fallbackNight->direct - 1.00f) < 1e-5f);

    // 50% transition from Storm (0x10a242) to Clear_PF (0x81a) blends smoothly.
    const auto blended = preset->SampleWeather({0, 0, 0, 0, 0, 1}, 0x0000081Au, 0x0010A242u, 0.5f);
    REQUIRE(blended);
    CHECK(std::abs(blended->ambient - 0.34f) < 1e-5f);
    CHECK(std::abs(blended->direct - 0.40f) < 1e-5f);
    CHECK(std::abs(blended->fogColor - 0.40f) < 1e-5f);

    // A weather INI that omits fog keys falls back cleanly to global enbseries.ini fog controls.
    {
        std::ofstream out(dir / "enbseries" / "Weather" / "Storm.ini");
        out << "[ENVIRONMENT]\n";
        for (auto time : {"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"}) {
            out << "AmbientLightingIntensity" << time << "=0.44\n"
                << "DirectLightingIntensity" << time << "=0.30\n";
        }
    }
    const auto partialPreset = ExteriorPreset::Load(mainIni);
    REQUIRE(partialPreset);
    const auto stormFallback = partialPreset->SampleWeather({0, 0, 1, 0, 0, 0}, 0x0010A242u);
    REQUIRE(stormFallback);
    CHECK(stormFallback->HasImageFog());
    CHECK(stormFallback->fogColor == 1.f);
    CHECK(stormFallback->fogAmount == 1.f);
}

TEST_CASE("Each eye gets its half of the viewport that the game chose", "[vr]") {
    const D3D11_VIEWPORT whole{0.f, 0.f, 1635.f, 857.f, 0.f, 1.f};
    const auto left = vr::HalfOf(whole, 0), right = vr::HalfOf(whole, 1);
    CHECK((left.TopLeftX == 0.f && left.Width == 817.f && left.Height == 857.f));
    CHECK((right.TopLeftX == 817.f && right.Width == 818.f && right.MaxDepth == 1.f));
}

TEST_CASE("Stereo finish draws surfaces once and respects host lighting fallback", "[vr][stereo][fallback]") {
    using vr::Stage;
    struct Lighting {
        bool host{};
        bool UsesHost() const { return host; }
    } lighting;
    const auto unexpected = [] { FAIL("No host pass to finish"); return false; };
    CHECK(vr::LateStage(lighting, true, true, true, unexpected) == Stage::Complete);
    CHECK(vr::LateStage(lighting, true, false, true, unexpected) == Stage::Skip);
    lighting.host = true;
    CHECK(vr::LateStage(lighting, false, true, true, unexpected) == Stage::Complete);
    const auto drawn = [] { return true; };
    CHECK(vr::LateStage(lighting, true, true, true, drawn) == Stage::Overlays);
    CHECK(vr::LateStage(lighting, true, true, false, drawn) == Stage::Skip);
    CHECK(vr::LateStage(lighting, true, true, true, [] { return false; }) == Stage::Skip);
    const auto fallback = [&] { lighting.host = false; return false; };
    CHECK(vr::LateStage(lighting, true, true, true, fallback) == Stage::Complete);
    CHECK(vr::LateStage(lighting, true, true, true, unexpected) == Stage::Complete);
}

TEST_CASE("Skyrim VR turns off everything that knows only one camera", "[vr][config]") {
    Config c;
    CHECK_FALSE(c.stereo);
    c.predictiveStreaming = c.groundShadows = c.distantSunShadows = c.landSurface = c.nativeLighting = true;
    c.distantRenderScale = .67f;
    c.softwareRaster = c.softwareRasterMasked = c.forceSm5Raster = c.unifiedVisBuffer = c.streamedMaterials = true;
    c.gpuBvhCull = c.sceneDepthHiZ = c.debugSplitSweep = true;
    c.doubleTriangleCapacity = c.compactWorkBuffers = c.compactStreamingPool = c.naniteBitstreamCompression = true;
    c.nativeDetail = c.wideDetail = c.staticLights = c.surfaceMasks = true;
    c.naniteShadowLod = c.naniteShadowSwRaster = c.naniteVsmPageCache = c.multiViewCull = true;
    c.activeCellWhitelist = c.activeCellWhitelistCensus = c.activeCellWhitelistAllowEnvMap = true;
    c.activeCellEarlySuppress = c.activeCellNearShadows = true;
    c.tightCityExteriorFootprint = true;
    c.treeSwayDisableDistance = 24000.f;
    c.debugSplit = 0.5f;
    c.debugSplitFeatherPx = 32.f;
    c.ribbonProbe = RibbonProbe::HideNamed;
    c.ribbonProbeGeometry = "TestShape";
    c.shadowBatchIncludeAlphaTest = c.terrainShadows = true;
    c.freezeHandoffOnLoad = c.activeCellWhitelistAllowTwoSided = true;
    c.RestrictToStereoSurfaces();
    CHECK_FALSE(c.freezeHandoffOnLoad);
    CHECK_FALSE(c.activeCellWhitelistAllowTwoSided);
    CHECK_FALSE((c.softwareRaster || c.softwareRasterMasked || c.forceSm5Raster || c.unifiedVisBuffer || c.streamedMaterials));
    CHECK_FALSE((c.gpuBvhCull || c.sceneDepthHiZ || c.debugSplitSweep));
    CHECK_FALSE((c.doubleTriangleCapacity || c.compactWorkBuffers || c.compactStreamingPool || c.naniteBitstreamCompression));
    CHECK_FALSE((c.nativeDetail || c.wideDetail || c.staticLights || c.surfaceMasks));
    CHECK_FALSE((c.naniteShadowLod || c.naniteShadowSwRaster || c.naniteVsmPageCache || c.multiViewCull));
    CHECK_FALSE((c.activeCellWhitelist || c.activeCellWhitelistCensus || c.activeCellWhitelistAllowEnvMap));
    CHECK_FALSE((c.activeCellEarlySuppress || c.activeCellNearShadows || c.tightCityExteriorFootprint));
    CHECK(c.treeSwayDisableDistance == 0.f);
    CHECK(c.debugSplit == 0.f);
    CHECK(c.debugSplitFeatherPx == 0.f);
    CHECK(c.ribbonProbe == RibbonProbe::Off);
    CHECK(c.ribbonProbeGeometry.empty());
    CHECK_FALSE((c.shadowBatchIncludeAlphaTest || c.terrainShadows));
    CHECK(c.stereo);
    CHECK(c.MenuKeys().empty());
    CHECK(c.distantRenderScale == 1.f);
    CHECK_FALSE((c.predictiveStreaming || c.UsesPrewarm() || c.worldMap || c.virtualTerrain || c.enableWaterReflections));
    CHECK_FALSE((c.groundShadows || c.distantSunShadows || c.landSurface || c.matchImageFog || c.reuseDistantGrass));
    CHECK((c.enabled && c.nativeLighting && c.objectHandoff && c.enableDistantGrass && c.enableDistantFx));

    // Shared desktop-default INI + hostile Custom.ini + hot reload:
    // Desktop preserves auto resolution (DoubleTriangleCapacity=auto -> true + CompactWorkBuffers=true) and overrides;
    // VR enforces RestrictToStereoSurfaces() on both initial load and hot reload without touching desktop behavior.
    const auto tmp = std::filesystem::temp_directory_path() / "snan_vr_shared_ini_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code e; std::filesystem::remove_all(p, e); }
    } cleanup{tmp};
    const auto ini = tmp / "SkyrimNanite.ini";
    const auto custom = CustomIni(ini);
    std::filesystem::copy_file(std::filesystem::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini", ini);

    const Environment env{.enb = true, .balanced = false, .communityShaders = true, .flatWorldMap = false};
    const auto desktopAuto = Config::Load(ini, {}, env);
    REQUIRE(desktopAuto);
    CHECK(desktopAuto->doubleTriangleCapacity);
    CHECK(desktopAuto->compactWorkBuffers);
    CHECK(desktopAuto->worldMap);
    CHECK_FALSE(desktopAuto->stereo);

    auto vrAuto = *desktopAuto;
    vrAuto.RestrictToStereoSurfaces();
    CHECK(vrAuto.stereo);
    CHECK_FALSE((vrAuto.doubleTriangleCapacity || vrAuto.compactWorkBuffers || vrAuto.compactStreamingPool ||
                 vrAuto.naniteBitstreamCompression || vrAuto.worldMap || vrAuto.enbLighting || vrAuto.enbShading ||
                 vrAuto.groundShadows || vrAuto.terrainShadows || vrAuto.sceneDepthHiZ || vrAuto.matchImageFog ||
                 vrAuto.preserveNativeDepthTies || vrAuto.repairWaterHorizon || vrAuto.enableWaterReflections));

    auto writeCustom = [&](const char* content) {
        std::ofstream out(custom, std::ios::binary | std::ios::trunc);
        out << content;
    };
    writeCustom(
        "[SkyrimNanite]\n"
        "DoubleTriangleCapacity=true\n"
        "CompactWorkBuffers=true\n"
        "CompactStreamingPool=true\n"
        "NaniteBitstreamCompression=true\n"
        "SnanV2Format=true\n"
        "CompressedVramPool=true\n"
        "DecodedCacheMB=64\n"
        "NativeDetail=true\n"
        "WideDetail=true\n"
        "StaticLights=true\n"
        "SurfaceMasks=true\n"
        "ActiveCellWhitelist=true\n"
        "ActiveCellEarlySuppress=true\n"
        "ActiveCellNearShadows=true\n"
        "TightCityExteriorFootprint=true\n"
        "TreeSwayDisableDistance=25000\n"
        "DebugSplit=0.45\n"
        "DebugSplitFeatherPx=48\n"
        "RibbonProbe=5\n"
        "RibbonProbeGeometry=TestShape\n"
        "WorldMap=true\n");
    const auto desktopCustom = Config::Load(ini, {}, env);
    REQUIRE(desktopCustom);
    CHECK(desktopCustom->doubleTriangleCapacity);
    CHECK(desktopCustom->compactWorkBuffers);
    CHECK(desktopCustom->compactStreamingPool);
    CHECK(desktopCustom->naniteBitstreamCompression);
    CHECK(desktopCustom->snanV2Format);
    CHECK(desktopCustom->compressedVramPool);
    CHECK(desktopCustom->decodedCacheMB == 64u);
    CHECK(desktopCustom->nativeDetail);
    CHECK(desktopCustom->wideDetail);
    CHECK(desktopCustom->staticLights);
    CHECK(desktopCustom->surfaceMasks);
    CHECK(desktopCustom->activeCellEarlySuppress);
    CHECK(desktopCustom->activeCellNearShadows);
    CHECK(desktopCustom->tightCityExteriorFootprint);
    CHECK(desktopCustom->treeSwayDisableDistance == 25000.f);
    CHECK(desktopCustom->debugSplit == 0.45f);
    CHECK(desktopCustom->ribbonProbe == RibbonProbe::HideNamed);

    auto vrCustom = *desktopCustom;
    vrCustom.RestrictToStereoSurfaces();
    CHECK_FALSE((vrCustom.doubleTriangleCapacity || vrCustom.compactWorkBuffers || vrCustom.compactStreamingPool ||
                 vrCustom.naniteBitstreamCompression || vrCustom.snanV2Format || vrCustom.compressedVramPool ||
                 vrCustom.nativeDetail || vrCustom.wideDetail ||
                 vrCustom.staticLights || vrCustom.surfaceMasks || vrCustom.activeCellWhitelist ||
                 vrCustom.activeCellEarlySuppress || vrCustom.activeCellNearShadows ||
                 vrCustom.tightCityExteriorFootprint || vrCustom.worldMap));
    CHECK(vrCustom.decodedCacheMB == 32u);
    CHECK(vrCustom.treeSwayDisableDistance == 0.f);
    CHECK(vrCustom.debugSplit == 0.f);
    CHECK(vrCustom.debugSplitFeatherPx == 0.f);
    CHECK(vrCustom.ribbonProbe == RibbonProbe::Off);
    CHECK(vrCustom.ribbonProbeGeometry.empty());

    // Simulated hot reload after user changes Custom.ini to re-enable auto/overrides + keep stereo-safe tuning.
    writeCustom(
        "[SkyrimNanite]\n"
        "DoubleTriangleCapacity=auto\n"
        "CompactStreamingPool=true\n"
        "NaniteBitstreamCompression=true\n"
        "SnanV2Format=true\n"
        "CompressedVramPool=true\n"
        "DecodedCacheMB=96\n"
        "TightCityExteriorFootprint=true\n"
        "TreeSwayDisableDistance=18000\n"
        "TreeBrightness=1.15\n"
        "ObjectBrightness=0.9\n");
    auto vrReloaded = Config::Load(ini, {}, env);
    REQUIRE(vrReloaded);
    vrReloaded->RestrictToStereoSurfaces();
    CHECK(vrReloaded->stereo);
    CHECK_FALSE((vrReloaded->doubleTriangleCapacity || vrReloaded->compactWorkBuffers || vrReloaded->compactStreamingPool ||
                 vrReloaded->naniteBitstreamCompression || vrReloaded->snanV2Format || vrReloaded->compressedVramPool ||
                 vrReloaded->tightCityExteriorFootprint || vrReloaded->worldMap));
    CHECK(vrReloaded->decodedCacheMB == 32u);
    CHECK(vrReloaded->treeSwayDisableDistance == 0.f);
    CHECK(std::fabs(vrReloaded->treeBrightness - 1.15f) < 1e-4f);
    CHECK(std::fabs(vrReloaded->objectBrightness - 0.9f) < 1e-4f);
}

TEST_CASE("The null object block branch of Skyrim VR is patched past both arms", "[vr][guards]") {
    using namespace snan::skse::guards;
    // SkyrimVR.exe 1.4.15 at 0x4C4658.
    constexpr std::array<std::uint8_t, 38> code{
        0x48, 0x8B, 0x40, 0x28, 0x48, 0x85, 0xC0, 0x74, 0x12, 0x45, 0x84, 0xED, 0x74, 0x0D, 0x48, 0x8B, 0x40, 0x08, 0x83,
        0xA0, 0x0C, 0x01, 0x00, 0x00, 0xFE, 0xEB, 0x0B, 0x48, 0x8B, 0x40, 0x08, 0x83, 0x88, 0x0C, 0x01, 0x00, 0x00, 0x01};
    CHECK(kVrUpdateObjectsNullBranch == code);
    CHECK_FALSE(PlanUniqueBytePatch(code, kAeUpdateObjectsNullBranch, kAeUpdateObjectsPatchOffset, kAeUpdateObjectsPatchedDisp));
    const auto plan = PlanUniqueBytePatch(code, kVrUpdateObjectsNullBranch, kAeUpdateObjectsPatchOffset, kAeUpdateObjectsPatchedDisp);
    REQUIRE(plan);
    CHECK(plan->expectedByte == 0x12u);
    CHECK(plan->offset + 1u + plan->replacementByte == code.size());
}

TEST_CASE("VR stereo cameras are checked before anything uses them", "[vr]") {
    const auto camera = [](float x) {
        vr::EyeCamera eye;
        // Looks along +Y: camera right is +X, up is +Z.
        eye.view = {1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, -x, 0, 0, 1};
        eye.proj = {1.1f, 0, 0, 0, 0, 1.f, 0, 0, .2f, 0, 1.0001f, 1, 0, 0, -15.f, 0};
        eye.posAdjust = {1000.f, 2000.f, 300.f};
        return eye;
    };
    const DirectX::XMFLOAT3 world{1000.f, 2000.f, 300.f};
    const auto left = camera(-2.25f), right = camera(2.25f);
    CHECK_FALSE(vr::Problem(left, right, world));
    CHECK(vr::Problem(left, left, world));
    CHECK(vr::Problem(left, camera(200.f), world));
    CHECK(vr::Problem(left, right, {0.f, 0.f, 0.f}));
    CHECK(vr::Problem(left, vr::EyeCamera{}, world));
    auto broken = right;
    broken.view._41 = std::numeric_limits<float>::quiet_NaN();
    CHECK(vr::Problem(left, broken, world));
}

TEST_CASE("Runtime profiles admit exact Steam and GOG pairs only", "[guards][runtime]") {
    using namespace snan::skse::profiles;
    // What SKSE reports, as decoded by CommonLib's QueryInterface::RuntimeVersion(): GOG sets the fourth field.
    struct Case { Version skse, file; const char* label; bool experimental; Evidence evidence; };
    constexpr Case cases[]{
        {{1, 5, 97, 0}, {1, 5, 97, 0}, "Steam 1.5.97", false, Evidence::Played},
        {{1, 6, 640, 0}, {1, 6, 640, 0}, "Steam 1.6.640", true, Evidence::AddressLibrary},
        {{1, 6, 659, 1}, {1, 6, 659, 0}, "GOG 1.6.659", true, Evidence::AddressLibrary},
        {{1, 6, 1130, 0}, {1, 6, 1130, 0}, "Steam 1.6.1130", true, Evidence::Executable},
        {{1, 6, 1170, 0}, {1, 6, 1170, 0}, "Steam 1.6.1170", false, Evidence::Played},
        {{1, 6, 1179, 1}, {1, 6, 1179, 0}, "GOG 1.6.1179", true, Evidence::Executable},
        {{1, 7, 104, 0}, {1, 7, 104, 0}, "Steam 1.7.104", true, Evidence::Executable},
    };
    REQUIRE(kProfiles.size() == std::size(cases));
    for (const auto& c : cases) {
        INFO(c.label);
        const auto* profile = Admit(c.skse, c.file);
        REQUIRE(profile);
        CHECK(profile->label == c.label);
        CHECK(profile->IsExperimental() == c.experimental);
        CHECK(profile->evidence == c.evidence);
        CHECK(FindSkse(c.skse) == profile);
        CHECK(FindFile(c.file) == profile);
        CHECK((profile->store == Store::GOG) == (c.skse.build == 1));
        for (const auto& other : cases)
            CHECK(Admit(c.skse, other.file) == (c.file == other.file ? profile : nullptr));
    }
    // The distribution field is never masked: GOG's own executable version is not what GOG SKSE reports,
    // and a Steam SKSE never runs a GOG executable.
    CHECK_FALSE(FindSkse({1, 6, 1179, 0}));
    CHECK_FALSE(FindSkse({1, 6, 659, 0}));
    CHECK_FALSE(FindSkse({1, 6, 640, 1}));
    CHECK_FALSE(FindSkse({1, 6, 1130, 1}));
    CHECK_FALSE(FindSkse({1, 6, 1170, 1}));
    CHECK_FALSE(Admit({1, 6, 1179, 1}, {1, 6, 1179, 1}));
    CHECK_FALSE(Admit({1, 6, 659, 1}, {1, 6, 659, 1}));
    // Other releases have Address Library tables but no profile.
    for (const auto v : {Version{1, 5, 80, 0}, Version{1, 6, 317, 0}, Version{1, 6, 353, 0}, Version{1, 6, 629, 0},
                         Version{1, 6, 1129, 0}, Version{1, 6, 1131, 0}, Version{1, 7, 99, 0},
                         Version{1, 7, 103, 0}, Version{1, 7, 104, 1},
                         Version{1, 7, 105, 0}, Version{1, 4, 15, 0}, Version{2, 0, 0, 0}}) {
        CHECK_FALSE(FindSkse(v));
        CHECK_FALSE(FindFile(v));
    }
}

TEST_CASE("Only a build for Skyrim VR admits Skyrim VR", "[guards][runtime][vr]") {
    using namespace snan::skse::profiles;
    constexpr Version vr{1, 4, 15, 1}, file{1, 4, 15, 0}, flat{1, 5, 97, 0};
    CHECK_FALSE(Admit(vr, file));
    CHECK(Admit(vr, file, true) == &kVrProfile);
    CHECK_FALSE(Admit(file, file, true));
    CHECK(kVrProfile.IsExperimental());
    CHECK(kVrProfile.evidence == Evidence::VrPort);
    CHECK(kVrProfile.CallSitesChecked());
    CHECK(TrustCallSite(kVrProfile, 0x140123450u, 0x140999990u));
    CHECK(EvidenceName(kVrProfile.evidence) == "experimental VR port, headset validation pending");
    CHECK(EvidenceName(kVrProfile.evidence) != "tested in game");
    CHECK(EvidenceName(kVrProfile.evidence) != "executable checked offline");
    CHECK_FALSE(Admit(vr, flat, true));
    CHECK_FALSE(Admit(flat, file, true));
    CHECK_FALSE(FindSkse({1, 4, 14, 1}, true));
    CHECK(Admit(flat, flat, true) == Admit(flat, flat));
}

TEST_CASE("Unchecked runtimes hook fixed call sites only with the expected callee", "[guards][runtime]") {
    using namespace snan::skse::profiles;
    const auto& steam640 = *FindFile({1, 6, 640, 0});
    const auto& gog659 = *FindFile({1, 6, 659, 0});
    const auto& steam1130 = *FindFile({1, 6, 1130, 0});
    const auto& gog1179 = *FindFile({1, 6, 1179, 0});
    const auto& steam1170 = *FindFile({1, 6, 1170, 0});
    const auto& steam17104 = *FindFile({1, 7, 104, 0});
    const auto& steam1597 = *FindFile({1, 5, 97, 0});
    for (const auto* p : {&steam640, &gog659}) {
        INFO(p->label);
        CHECK(p->evidence == Evidence::AddressLibrary);
        CHECK_FALSE(p->CallSitesChecked());
        CHECK(TrustCallSite(*p, 0x140123450u, 0x140123450u));
        CHECK_FALSE(TrustCallSite(*p, 0x140123450u, 0x140999990u)); // another function, or another plugin's stub
        CHECK_FALSE(TrustCallSite(*p, 0u, 0u));                      // not a call at all
    }
    for (const auto* p : {&steam1597, &steam1130, &steam1170, &gog1179, &steam17104}) {
        INFO(p->label);
        CHECK(p->CallSitesChecked());
        CHECK(TrustCallSite(*p, 0x140123450u, 0x140999990u)); // chains whatever is there, as before
    }
    CHECK(EvidenceName(Evidence::Executable) == "executable checked offline");
    CHECK(EvidenceName(Evidence::AddressLibrary) == "Address Library only");
    CHECK(kAeDeferredCalleeId == 106587u);
    CHECK(kAeAnchorCalleeId == 106609u);
    CHECK(kAePresentCalleeId == 109135u);
    CHECK(kAeLayerReleaseId == 31633u);
}

TEST_CASE("AE 1.7.99+ subsegment guard selection", "[guards][se-parity]") {
    using namespace snan::skse::guards;
    const auto ae1170 = SelectAeSubsegmentsGuard(1, 6, 1170);
    CHECK(ae1170.addressLibId == kAeUpdateSubsegIdPre1799);
    CHECK(ae1170.prologue.size() == kAeSubsegProloguePre1799.size());

    for (const std::uint16_t patch : {std::uint16_t{640}, std::uint16_t{659}, std::uint16_t{1130}}) {
        const auto older = SelectAeSubsegmentsGuard(1, 6, patch);
        CHECK(older.addressLibId == kAeUpdateSubsegIdPre1799);
        CHECK(older.prologue.data() == kAeSubsegProloguePre1799.data());
    }

    const auto gog1179 = SelectAeSubsegmentsGuard(1, 6, 1179);
    CHECK(gog1179.addressLibId == kAeUpdateSubsegIdPre1799);
    CHECK(gog1179.prologue.size() == kAeSubsegProloguePre1799.size());

    const auto ae17104 = SelectAeSubsegmentsGuard(1, 7, 104);
    CHECK(ae17104.addressLibId == kAeUpdateSubsegId1799Plus);
    CHECK(ae17104.prologue.size() == kAeSubsegPrologue1799Plus.size());

    // Every SE 1.5.97 and AE 1.6.1170/1.7.104 guarded prologue must satisfy SafePrologueLength >= 5.
    CHECK(SafePrologueLength(kSeFinishPrologue.data(), kSeFinishPrologue.size()) >= 5u);
    CHECK(SafePrologueLength(kSeSubsegPrologue.data(), kSeSubsegPrologue.size()) >= 5u);
    CHECK(SafePrologueLength(kAeFinishPrologue.data(), kAeFinishPrologue.size()) >= 5u);
    CHECK(SafePrologueLength(kAeSubsegProloguePre1799.data(), kAeSubsegProloguePre1799.size()) >= 5u);
    CHECK(SafePrologueLength(kAeSubsegPrologue1799Plus.data(), kAeSubsegPrologue1799Plus.size()) >= 5u);
    CHECK(SafePrologueLength(kAeDetachAllPrologue.data(), kAeDetachAllPrologue.size()) >= 5u);
    CHECK(SafePrologueLength(kAeEnterMapPrologue.data(), kAeEnterMapPrologue.size()) >= 5u);
    CHECK(SafePrologueLength(kAeExitMapPrologue.data(), kAeExitMapPrologue.size()) >= 5u);
    CHECK(SafePrologueLength(kAeSetVisiblePrologue.data(), kAeSetVisiblePrologue.size()) >= 5u);
}

TEST_CASE("Terrain-node byte scanners require unique matches and decode SE/AE release sites fail-closed",
          "[guards][se-parity]") {
    using namespace snan::skse::guards;
    // UpdateObjects null-branch patch planner (same 38-byte bug at SE +0x1D8 and AE +0x2A5).
    std::vector<std::uint8_t> buf(0x300, 0x90u);
    CHECK_FALSE(PlanUniqueBytePatch(buf, kAeUpdateObjectsNullBranch, kAeUpdateObjectsPatchOffset,
                                    kAeUpdateObjectsPatchedDisp).has_value());
    std::copy(kAeUpdateObjectsNullBranch.begin(), kAeUpdateObjectsNullBranch.end(), buf.begin() + 0x1D8);
    const auto plan = PlanUniqueBytePatch(buf, kAeUpdateObjectsNullBranch, kAeUpdateObjectsPatchOffset,
                                          kAeUpdateObjectsPatchedDisp);
    REQUIRE(plan.has_value());
    CHECK(plan->offset == 0x1D8u + 8u);
    CHECK(plan->expectedByte == 0x12u);
    CHECK(plan->replacementByte == 0x1Du);

    // Ambiguous duplicate match must fail closed.
    std::copy(kAeUpdateObjectsNullBranch.begin(), kAeUpdateObjectsNullBranch.end(), buf.begin() + 0x240);
    CHECK_FALSE(PlanUniqueBytePatch(buf, kAeUpdateObjectsNullBranch, kAeUpdateObjectsPatchOffset,
                                    kAeUpdateObjectsPatchedDisp).has_value());

    // AE DetachAll direct call resolution (+0x17D prefix -> +0x18A E8 rel32).
    std::vector<std::uint8_t> aeDetach(0x1FB, 0x90u);
    std::copy(kAeDetachAllReleaseSite.begin(), kAeDetachAllReleaseSite.end(), aeDetach.begin() + 0x17D);
    CHECK_FALSE(FindUniqueDirectCallAfterPattern(aeDetach, kAeDetachAllReleaseSite, kAeDetachAllReleaseSite.size())
                    .has_value());
    aeDetach[0x18A] = 0xE8u;
    const auto aeCall = FindUniqueDirectCallAfterPattern(aeDetach, kAeDetachAllReleaseSite,
                                                         kAeDetachAllReleaseSite.size());
    REQUIRE(aeCall.has_value());
    CHECK(*aeCall == 0x18Au);

    // SE 1.5.97 DetachAll inlined release sequence (+0x1C5..+0x1E4).
    static constexpr std::array<std::uint8_t, 32> kSeDetachSite{
        0x48, 0x8B, 0x53, 0x28, 0x48, 0x85, 0xD2, 0x74, 0x17, 0x48, 0x89, 0x6B, 0x28,
        0x48, 0x8B, 0x0D, 0x7F, 0xA9, 0xA5, 0x02,
        0x48, 0x81, 0xC1, 0xD0, 0x00, 0x00, 0x00,
        0xE8, 0x7B, 0x13, 0xFF, 0xFF,
    };
    std::vector<std::uint8_t> seDetach(0x265, 0x90u);
    std::copy(kSeDetachSite.begin(), kSeDetachSite.end(), seDetach.begin() + 0x1C5);
    const auto seSite = FindSeDetachAllReleaseSite(seDetach);
    REQUIRE(seSite.has_value());
    CHECK(seSite->ripLoadOffset == 0x1D2u);
    CHECK(seSite->callOffset == 0x1E0u);

    // Mutating pool offset or call opcode must reject cleanly.
    auto badPool = seDetach;
    badPool[0x1DC] = 0xC0u;
    CHECK_FALSE(FindSeDetachAllReleaseSite(badPool).has_value());
    auto badCall = seDetach;
    badCall[0x1E0] = 0xE9u;
    CHECK_FALSE(FindSeDetachAllReleaseSite(badCall).has_value());
}

TEST_CASE("Water reflection classification distinguishes planar, cubemap, interior and invalid planes",
          "[water-reflection]") {
    using namespace snan::skse::water;
    const auto planar = ClassifyReflection(0u, {0.f, 0.f, 2.f}, 200.f, false);
    CHECK(planar.kind == ReflectionKind::Planar);
    CHECK(planar.hasClipPlane);
    CHECK_FALSE(planar.invalidPlane);
    CHECK(std::abs(planar.clipPlane.z - 1.f) < 1e-6f);
    CHECK(std::abs(planar.clipPlane.w + 100.f) < 1e-5f);

    const auto worldOrigin = ClassifyReflection(kFlagWorldOrigin, {0.f, 0.f, -1.f}, -50.f, false);
    CHECK(worldOrigin.kind == ReflectionKind::Planar);
    CHECK(worldOrigin.hasClipPlane);
    CHECK(std::abs(worldOrigin.clipPlane.z + 1.f) < 1e-6f);
    CHECK(std::abs(worldOrigin.clipPlane.w - 50.f) < 1e-5f);

    const auto staticCube = ClassifyReflection(kFlagStaticCubemap, {0.f, 0.f, 1.f}, 100.f, false);
    CHECK(staticCube.kind == ReflectionKind::Cubemap);
    CHECK_FALSE(staticCube.hasClipPlane);

    const auto dynCube = ClassifyReflection(kFlagDynamicCubemap, {0.f, 0.f, 1.f}, 100.f, false);
    CHECK(dynCube.kind == ReflectionKind::Cubemap);
    CHECK_FALSE(dynCube.hasClipPlane);

    const auto boundCube = ClassifyReflection(0u, {0.f, 0.f, 1.f}, 100.f, true);
    CHECK(boundCube.kind == ReflectionKind::Cubemap);
    CHECK_FALSE(boundCube.hasClipPlane);

    CHECK(ClassifyReflection(kFlagInterior, {0.f, 0.f, 1.f}, 0.f, false).kind == ReflectionKind::Skip);
    CHECK(ClassifyReflection(kFlagDontUpdate, {0.f, 0.f, 1.f}, 0.f, false).kind == ReflectionKind::Skip);

    const auto zeroNorm = ClassifyReflection(0u, {0.f, 0.f, 0.f}, 100.f, false);
    CHECK(zeroNorm.kind == ReflectionKind::Planar);
    CHECK_FALSE(zeroNorm.hasClipPlane);
    CHECK(zeroNorm.invalidPlane);

    const auto nanPlane = ClassifyReflection(0u, {0.f, 0.f, 1.f}, std::numeric_limits<float>::quiet_NaN(), false);
    CHECK(nanPlane.invalidPlane);
    CHECK_FALSE(nanPlane.hasClipPlane);
}

TEST_CASE("Water reflection camera, viewport, targets, suppression gate, and parent water world",
          "[water-reflection]") {
    using namespace snan::skse::water;
    DirectX::XMFLOAT4X4 validMat{};
    DirectX::XMStoreFloat4x4(&validMat, DirectX::XMMatrixPerspectiveFovLH(1.2f, 16.f / 9.f, 15.f, 100000.f));
    CHECK(ValidateReflectionCamera(validMat, {1.f, 2.f, 3.f}, {1.f, 2.f, 3.f}));
    DirectX::XMFLOAT4X4 zeroMat{};
    CHECK_FALSE(ValidateReflectionCamera(zeroMat, {1.f, 2.f, 3.f}, {1.f, 2.f, 3.f}));
    auto nanMat = validMat;
    nanMat._43 = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(ValidateReflectionCamera(nanMat, {1.f, 2.f, 3.f}, {1.f, 2.f, 3.f}));
    CHECK_FALSE(ValidateReflectionCamera(validMat, {std::numeric_limits<float>::infinity(), 0.f, 0.f}, {0.f, 0.f, 0.f}));

    // Viewport fallback chain: bound -> shadow -> RT dims -> reject.
    const D3D11_VIEWPORT goodBound{0.f, 0.f, 512.f, 512.f, 0.f, 1.f};
    auto vp = ResolveReflectionViewport(1u, goodBound, 256.f, 256.f, 512u, 512u);
    CHECK(vp.valid);
    CHECK_FALSE(vp.synthesized);
    CHECK(vp.viewport.Width == 512.f);

    const D3D11_VIEWPORT emptyBound{};
    vp = ResolveReflectionViewport(0u, emptyBound, 256.f, 256.f, 512u, 512u);
    CHECK(vp.valid);
    CHECK(vp.synthesized);
    CHECK(vp.viewport.Width == 256.f);

    vp = ResolveReflectionViewport(0u, emptyBound, 0.f, 0.f, 512u, 512u);
    CHECK(vp.valid);
    CHECK(vp.synthesized);
    CHECK(vp.viewport.Width == 512.f);

    const D3D11_VIEWPORT oversized{0.f, 0.f, 1024.f, 1024.f, 0.f, 1.f};
    vp = ResolveReflectionViewport(1u, oversized, 0.f, 0.f, 512u, 512u);
    CHECK(vp.valid);
    CHECK(vp.synthesized);
    CHECK(vp.viewport.Width == 512.f);
    CHECK_FALSE(ResolveReflectionViewport(0u, emptyBound, 0.f, 0.f, 0u, 0u).valid);

    // Target compatibility checks.
    const ReflectionTargetDesc rt512{512u, 512u, 1u, false};
    CHECK(AreReflectionTargetsCompatible(true, false, rt512, true, rt512));
    CHECK(AreReflectionTargetsCompatible(true, false, rt512, false, {}));
    CHECK_FALSE(AreReflectionTargetsCompatible(false, false, rt512, false, {}));
    CHECK_FALSE(AreReflectionTargetsCompatible(true, true, rt512, true, rt512));
    CHECK_FALSE(AreReflectionTargetsCompatible(true, false, rt512, true, {512u, 512u, 1u, true}));
    CHECK_FALSE(AreReflectionTargetsCompatible(true, false, rt512, true, {256u, 256u, 1u, false}));
    CHECK_FALSE(AreReflectionTargetsCompatible(true, false, rt512, true, {512u, 512u, 4u, false}));

    // Reflection suppression hysteresis gate.
    ReflectionSuppressionGate gate;
    CHECK(gate.ShouldSuppress(true, true, true, false, false, false));
    CHECK_FALSE(gate.ShouldSuppress(true, false, true, false, false, false));
    CHECK_FALSE(gate.ShouldSuppress(true, true, true, true, false, false));
    CHECK_FALSE(gate.ShouldSuppress(true, true, true, false, true, false));
    CHECK_FALSE(gate.ShouldSuppress(true, true, true, false, false, true));
    gate.OnReflectionResult(false);
    gate.OnReflectionResult(false);
    CHECK(gate.ShouldSuppress(true, true, true, false, false, false));
    gate.OnReflectionResult(false);
    CHECK_FALSE(gate.ShouldSuppress(true, true, true, false, false, false));
    gate.OnReflectionResult(true);
    CHECK(gate.ShouldSuppress(true, true, true, false, false, false));

    // Parent worldspace kUseWaterData walk with cycle guard.
    struct FakeWorld {
        const FakeWorld* parent{};
        bool useWater{};
        float waterHeight{};
    };
    FakeWorld root{nullptr, false, -14000.f};
    FakeWorld mid{&root, true, 0.f};
    FakeWorld leaf{&mid, true, 0.f};
    FakeWorld overrideLeaf{&mid, false, -500.f};
    auto resolve = [](const FakeWorld* w) {
        return ResolveWaterOwnerWorld(w, [](const FakeWorld& x) { return x.parent; },
                                      [](const FakeWorld& x) { return x.useWater; });
    };
    CHECK(resolve(nullptr) == nullptr);
    CHECK(resolve(&leaf) == &root);
    CHECK(resolve(&overrideLeaf) == &overrideLeaf);
    FakeWorld cycA{nullptr, true, 1.f}, cycB{&cycA, true, 2.f};
    cycA.parent = &cycB;
    CHECK(resolve(&cycA) == &cycB);
}

TEST_CASE("ground blend moves between cells in real time") {
    GroundFade fade;
    CHECK(fade.Update(2048, 2048, 10, 4).x == 2048.f); // nothing to fade from yet
    CHECK(fade.Update(6144, 2048, 20, 4).x == 2048.f);
    CHECK(fade.Update(6144, 2048, 22, 4).x == 4096.f);
    // A second border during the fade goes on from where the first one had got to.
    auto b = fade.Update(6144, 6144, 22, 4);
    CHECK(b.x == 4096.f);
    CHECK(b.y == 2048.f);
    b = fade.Update(6144, 6144, 27, 4);
    CHECK(b.x == 6144.f);
    CHECK(b.y == 6144.f);
    CHECK(fade.Update(90112, 6144, 30, 4).x == 90112.f); // a teleport
}

TEST_CASE("GroundFadeSession yields to continuous controllers and restores cleanly on disable", "[groundfade]") {
    using Session = GroundFadeSession;
    using Outcome = Session::Outcome;

    SECTION("Vanilla/ENB grid-aligned cell transitions fade and restore target when disabled or zeroed") {
        Session session;
        Session::State s{{2048.f, 2048.f}, {2048.f, 2048.f}};
        CHECK(session.Step(s, true, 10.0, 4.0f) == Outcome::Fading);
        CHECK(session.Active());
        CHECK(s.center == GroundFade::Point{2048.f, 2048.f});

        // Engine moves to the adjacent cell center.
        s.center = {6144.f, 2048.f};
        CHECK(session.Step(s, true, 20.0, 4.0f) == Outcome::Fading);
        CHECK(s.center == GroundFade::Point{2048.f, 2048.f});
        CHECK(s.oldCenter == s.center);

        // Mid-fade our own off-grid shown_ value (2688.0 at t=1/4) must not trigger a false yield.
        CHECK(session.Step(s, true, 21.0, 4.0f) == Outcome::Fading);
        CHECK(s.center == GroundFade::Point{2688.f, 2048.f});
        CHECK(session.Step(s, true, 22.0, 4.0f) == Outcome::Fading);
        CHECK(s.center == GroundFade::Point{4096.f, 2048.f});

        // Disabling mid-fade restores the engine's true cell center and resets the session.
        CHECK(session.Step(s, false, 22.5, 4.0f) == Outcome::Restored);
        CHECK_FALSE(session.Active());
        CHECK(s.center == GroundFade::Point{6144.f, 2048.f});
        CHECK(s.oldCenter == GroundFade::Point{6144.f, 2048.f});
        CHECK(session.Step(s, false, 23.0, 4.0f) == Outcome::Inactive);

        // Setting GroundFadeSeconds=0 mid-fade also restores the real cell center.
        CHECK(session.Step(s, true, 30.0, 4.0f) == Outcome::Fading);
        s.center = {10240.f, 2048.f};
        CHECK(session.Step(s, true, 31.0, 4.0f) == Outcome::Fading);
        CHECK(session.Step(s, true, 33.0, 4.0f) == Outcome::Fading);
        CHECK(s.center == GroundFade::Point{8192.f, 2048.f});
        CHECK(session.Step(s, true, 33.5, 0.0f) == Outcome::Restored);
        CHECK_FALSE(session.Active());
        CHECK(s.center == GroundFade::Point{10240.f, 2048.f});
    }

    SECTION("LODBlendRingFix post-Present crossing frame and 0.25s slide stay untouched across 6000 frames") {
        Session session;
        Session::State s{};
        constexpr float maxOffset = 614.4f; // LeanSlack(5) = 5 * 2048 - 9625.6
        float x = 22398.4f, y = -8125.2f;
        GroundFade::Point gridCenter{22528.f, -6144.f};
        GroundFade::Point ringCenter{22398.4f, -6758.4f};
        GroundFade::Point slideOrigin = ringCenter;
        bool sliding = false;
        float slideProgress = 0.f;
        int crossingsObserved = 0;

        // Seed state from Present 0 (LODBlendRingFix ran after Present 0).
        s.oldCenter = s.center = ringCenter;
        s.lerpStart = std::numeric_limits<float>::max();

        for (int frame = 0; frame < 6000; ++frame) {
            x += 2.75f;
            y += 2.20f;
            const GroundFade::Point realCenter{
                std::floor(x / 4096.f) * 4096.f + 2048.f,
                std::floor(y / 4096.f) * 4096.f + 2048.f,
            };
            // On a cell crossing, engine updates BEFORE ShadowMasks: old = previous ring, center = aligned new cell,
            // lerpStart = game time (not FLT_MAX).
            const bool crossed = realCenter != gridCenter;
            if (crossed) {
                s.oldCenter = s.center;
                s.center = realCenter;
                s.lerpStart = static_cast<float>(frame) / 60.f;
                ++crossingsObserved;
            }
            const auto beforeShadow = s;
            const auto out = session.Step(s, true, frame / 60.0, 4.0f, true);
            CHECK(out == Outcome::Yielded);
            CHECK_FALSE(session.Active());
            // Critical: on the crossing frame, BOTH oldCenter and center must stay untouched for post-Present Update().
            CHECK(s.oldCenter == beforeShadow.oldCenter);
            CHECK(s.center == beforeShadow.center);

            // Simulate LODBlendRingFix::Update() running AFTER Present.
            if (s.center != ringCenter) {
                gridCenter = s.center;
                const bool startedSlide = s.oldCenter != s.center;
                if (crossed) CHECK(startedSlide); // must NOT be cancelled!
                sliding = startedSlide;
                slideOrigin = ringCenter;
                slideProgress = 0.f;
            }
            const GroundFade::Point desired{
                gridCenter.x + std::clamp(x - gridCenter.x, -maxOffset, maxOffset),
                gridCenter.y + std::clamp(y - gridCenter.y, -maxOffset, maxOffset),
            };
            if (sliding) {
                slideProgress = std::min(1.f, slideProgress + (1.f / 60.f) / 0.25f);
                const float t = slideProgress * slideProgress * (3.f - 2.f * slideProgress);
                ringCenter = {slideOrigin.x + (desired.x - slideOrigin.x) * t,
                              slideOrigin.y + (desired.y - slideOrigin.y) * t};
                if (slideProgress >= 1.f) sliding = false;
            } else {
                ringCenter = desired;
            }
            s.oldCenter = s.center = ringCenter;
            s.lerpStart = std::numeric_limits<float>::max();
            CHECK(std::fabs(s.center.x - realCenter.x) <= 4096.f + maxOffset);
            CHECK(std::fabs(s.center.y - realCenter.y) <= 4096.f + maxOffset);
        }
        CHECK(crossingsObserved >= 6);
    }

    SECTION("uGridsToLoad=3 resting aligned center with FLT_MAX yields, and removing controller reclaims after 1 frame") {
        Session session;
        // Under CS with uGridsToLoad=3, LODBlendRingFix rests at aligned cell center with lerpStart == FLT_MAX.
        Session::State s{{2048.f, 2048.f}, {2048.f, 2048.f}, std::numeric_limits<float>::max()};
        CHECK(session.Step(s, true, 1.0, 4.0f, true) == Outcome::Yielded);
        CHECK_FALSE(session.Active());

        // Cell crossing frame: engine writes old=2048, center=6144, lerpStart=gameTime -> still yields 1 frame!
        s.oldCenter = {2048.f, 2048.f};
        s.center = {6144.f, 2048.f};
        s.lerpStart = 12.5f;
        CHECK(session.Step(s, true, 1.02, 4.0f, true) == Outcome::Yielded);
        CHECK(s.oldCenter == GroundFade::Point{2048.f, 2048.f});
        CHECK(s.center == GroundFade::Point{6144.f, 2048.f});
        CHECK(session.NeedsInactiveStep());

        // If the external controller is turned off (next frame stays aligned with normal lerpStart), reclaim cleanly.
        CHECK(session.Step(s, true, 1.04, 4.0f, true) == Outcome::Fading);
        CHECK(session.Active());
        CHECK(s.center == GroundFade::Point{6144.f, 2048.f});

        // Vanilla/ENB (externalHost=false) ignores FLT_MAX on aligned centers and fades normally.
        Session enbSession;
        Session::State enb{{2048.f, 2048.f}, {2048.f, 2048.f}, std::numeric_limits<float>::max()};
        CHECK(enbSession.Step(enb, true, 1.0, 4.0f, false) == Outcome::Fading);
        CHECK(enbSession.Active());
    }

    SECTION("Mid-fade external takeover does not clobber fresh external coordinates on yield or disable") {
        Session session;
        Session::State s{{2048.f, 2048.f}, {2048.f, 2048.f}};
        CHECK(session.Step(s, true, 10.0, 4.0f) == Outcome::Fading);
        s.center = {6144.f, 2048.f};
        CHECK(session.Step(s, true, 12.0, 4.0f) == Outcome::Fading);
        CHECK(session.Step(s, true, 14.0, 4.0f) == Outcome::Fading);
        CHECK(s.center == GroundFade::Point{4096.f, 2048.f});

        // External controller takes over with continuous coordinates; we yield without touching s.
        const GroundFade::Point fresh{6012.3f, 2215.7f};
        s.oldCenter = s.center = fresh;
        CHECK(session.Step(s, true, 14.1, 4.0f) == Outcome::Yielded);
        CHECK(s.center == fresh);
        CHECK(s.oldCenter == fresh);

        // If disabled right after another writer replaced s.center during our fade, do not overwrite it.
        Session disableSession;
        Session::State d{{6144.f, 2048.f}, {6144.f, 2048.f}};
        CHECK(disableSession.Step(d, true, 20.0, 4.0f) == Outcome::Fading);
        d.center = {10240.f, 2048.f};
        CHECK(disableSession.Step(d, true, 21.0, 4.0f) == Outcome::Fading);
        d.oldCenter = d.center = {10111.5f, 2345.2f};
        CHECK(disableSession.Step(d, false, 21.5, 4.0f) == Outcome::Inactive);
        CHECK_FALSE(disableSession.Active());
        CHECK(d.center == GroundFade::Point{10111.5f, 2345.2f});
    }
}

TEST_CASE("Hitch timing partitions BeginHook, ReflectionFinish, OtherFinish, and Between intervals cleanly",
          "[hitch][benchmark]") {
    using Part = FrameHitch::Part;
    const auto at = [](int ms) { return FrameHitch::Time{} + std::chrono::milliseconds(ms); };
    FrameHitch trace;
    CHECK_FALSE(trace.Boundary(10, true, at(0)));
    auto prev = trace.Enter(Part::Prepare, at(2));
    trace.Enter(prev, at(5));
    prev = trace.Enter(Part::ReflectionFinish, at(10));
    trace.Enter(prev, at(45)); // 35 ms water reflection finish
    prev = trace.Enter(Part::OtherFinish, at(50));
    trace.Enter(prev, at(62)); // 12 ms other finish
    prev = trace.Enter(Part::End, at(65));
    trace.Enter(prev, at(75)); // 10 ms End
    trace.MarkBetween(at(75));
    prev = trace.Enter(Part::BeginHook, at(115)); // 40 ms Between
    trace.Enter(prev, at(123));                   // 8 ms BeginHook -> returns to Between
    const auto hit = trace.Boundary(11, true, at(125)); // +2 ms Between
    REQUIRE(hit.has_value());
    CHECK(hit->frame == 10);
    CHECK(hit->totalMs == 125.0);
    CHECK((*hit)[Part::Prepare] == 3.0);
    CHECK((*hit)[Part::ReflectionFinish] == 35.0);
    CHECK((*hit)[Part::OtherFinish] == 12.0);
    CHECK((*hit)[Part::End] == 10.0);
    CHECK((*hit)[Part::Between] == 42.0);
    CHECK((*hit)[Part::BeginHook] == 8.0);
    CHECK((*hit)[Part::Other] == 15.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(Part::Count); ++i)
        sum += hit->time[i];
    CHECK(sum == hit->totalMs);
}

TEST_CASE("an active draw permits only subpixel jitter in the qualification camera", "[active-cell]") {
    using namespace snan::skse::activecell;
    snan::active::View view{};
    view.width = 3413;
    view.height = 960;
    view.projection = 1017;
    view.forward = {0, .6f, .8f, 1600};
    view.x = {1, 0, 0, 40};
    view.y = {0, -.8f, .6f, 80};
    view.z = {0, 0, 0, 15};
    auto jitter = view;
    for (unsigned i = 0; i < 4; ++i) {
        jitter.x[i] += 1.9f / view.width * view.forward[i];
        jitter.y[i] -= 1.6f / view.height * view.forward[i];
    }
    jitter.projection = std::nextafter(view.projection, 2000.f);
    CHECK(SameCamera(view, jitter));
    auto moved = jitter;
    moved.eye[2] = .001f;
    CHECK_FALSE(SameCamera(view, moved));
    moved = jitter;
    moved.z[3] = 14.999f;
    CHECK_FALSE(SameCamera(view, moved));
    moved = jitter;
    moved.x[0] -= .001f;
    CHECK_FALSE(SameCamera(view, moved));
    moved = view;
    for (unsigned i = 0; i < 4; ++i)
        moved.x[i] += 2.1f / view.width * view.forward[i];
    CHECK_FALSE(SameCamera(view, moved));
    moved = jitter;
    moved.y[3] += .5f;
    CHECK_FALSE(SameCamera(view, moved));
    moved = jitter;
    moved.forward[1] *= .9999f;
    CHECK_FALSE(SameCamera(view, moved));
    moved = jitter;
    moved.width = 3414;
    CHECK_FALSE(SameCamera(view, moved));
}

TEST_CASE("A facing command can request only both geometric tests and zero error", "[active-cell]") {
    snan::skse::activecell::Target target;
    for (unsigned flags = 0; flags < 16; ++flags) {
        target.cull = flags;
        for (float budget : {-1.f, 0.f, 1.f, 4096.f, 4097.f, std::numeric_limits<float>::quiet_NaN()}) {
            target.maxPixels = budget;
            for (const auto action : {"depth", "once", "contour", "contourOnce", "facing", "facingOnce", "other"}) {
                const auto name = std::string_view(action);
                const bool leaves = name.starts_with("facing"), contour = name.starts_with("contour");
                const bool valid = name != "other" && flags <= 3 && budget >= 0 && budget <= 4096 &&
                                   (!contour || budget > 0) && (!leaves || (flags == 3 && budget == 0));
                CAPTURE(flags, budget, name);
                CHECK(target.SetPairedMode(name) == valid);
                CHECK(target.paired == valid);
                CHECK(target.contour == (valid && contour));
                CHECK(target.facing == (valid && leaves));
                CHECK(target.once == (valid && (name == "once" || name.ends_with("Once"))));
                CHECK_FALSE(target.specular);
                const auto original = target;
                CHECK(target.SetPairedMode(std::string(action) + "+specular") == valid);
                CHECK(target.specular == valid);
                if (valid) {
                    CHECK_FALSE(original == target);
                    target.specular = false;
                    CHECK(original == target);
                }
                CHECK_FALSE(target.SetPairedMode(std::string(action) + "+specular+specular"));
                CHECK_FALSE(target.specular);
                CHECK_FALSE(target.paired);
            }
        }
    }
}

TEST_CASE("A contour permit checks the current prepass mask before writing depth", "[active-cell]") {
    using namespace snan::skse::activecell;
    const std::array<float, 6> native{.25f, 0, 0, 0, .5f, 0};
    auto candidate = native;
    candidate[4] = .51f;
    auto bytes = [](const auto& v) { return std::as_bytes(std::span(v)); };
    CHECK(PairedDepth::SameCoverage(bytes(native), bytes(candidate)));
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate), true));
    candidate = native;
    CHECK(PairedDepth::SameCoverage(bytes(native), bytes(candidate), true));
    std::as_writable_bytes(std::span(candidate))[5] = std::byte{0xff};
    CHECK(PairedDepth::SameCoverage(bytes(native), bytes(candidate), true));
    std::as_writable_bytes(std::span(candidate))[4] = std::byte{1};
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate), true));
    candidate = native;
    candidate[2] = -0.f;
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate), true));
    candidate = native;
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate).first(8)));
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native).first(12), bytes(candidate).first(12)));
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native).subspan(8, 8), bytes(candidate).subspan(8, 8)));
    candidate[2] = .1f;
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate)));
    candidate[2] = 0;
    candidate[4] = 0;
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate)));
    candidate[4] = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate)));
    candidate = native;
    std::as_writable_bytes(std::span(candidate))[12] = std::byte{1};
    CHECK_FALSE(PairedDepth::SameCoverage(bytes(native), bytes(candidate)));
}

TEST_CASE("A mirrored viewport can move a far sample outside one forward unit", "[active-cell]") {
    using namespace snan::skse::activecell;
    Pair pair;
    pair.width = 2;
    pair.height = 1;
    pair.zOffset = 15.00060654f;
    pair.zScale = -4.2438456e-5f;
    for (unsigned i = 0; i < 2; ++i) {
        auto& image = pair.images[i];
        const float depth[]{.5f, i ? .0036209512f : .0036218455f};
        image.z.resize(sizeof(depth));
        std::memcpy(image.z.data(), depth, sizeof(depth));
        image.prepass = image.z;
        image.rgba.resize(16);
    }
    Quality q;
    REQUIRE(q.Measure(pair));
    CHECK(q.tight == 2);
    CHECK(q.Accept());
    pair.zScale += 1.f - .9999979734420776f;
    REQUIRE(q.Measure(pair));
    CHECK(q.shared == 2);
    CHECK(q.tight == 1);
    CHECK_FALSE(q.Accept());
}

TEST_CASE("The paired gate sees direct specular even when MAIN is black", "[active-cell]") {
    using namespace snan::skse::activecell;
    for (unsigned channel = 0; channel < 3; ++channel) {
        const unsigned n = channel == 2 ? 5 : 6;
        for (unsigned encoded = 0; encoded < (32u << n); ++encoded) {
            const double value = Quality::Direct(encoded << (11 * channel), channel);
            const int exp = int(encoded >> n);
            const int mantissa = int(encoded & ((1u << n) - 1));
            if (exp == 31) {
                CHECK(std::isfinite(value) == false);
            } else {
                const double expected = std::ldexp(double(mantissa + (exp ? 1 << n : 0)),
                                                   (exp ? exp : 1) - 15 - int(n));
                CHECK(value == expected);
            }
        }
    }
    Pair pair;
    pair.width = 2;
    pair.height = 1;
    pair.zOffset = 15;
    const float z[]{.5f, 0};
    const std::uint16_t rgba[]{0, 0, 0, 0, 0xfbff, 0, 0, 0};
    const std::uint32_t blank[]{0, 0xffffffffu}; // Outside coverage, inherited scene data may be nonfinite.
    for (auto& image : pair.images) {
        image.z.resize(sizeof(z));
        std::memcpy(image.z.data(), z, sizeof(z));
        image.prepass = image.z;
        image.rgba.resize(sizeof(rgba));
        std::memcpy(image.rgba.data(), rgba, sizeof(rgba));
        image.specular.resize(sizeof(blank));
        std::memcpy(image.specular.data(), blank, sizeof(blank));
    }
    Quality q;
    auto& b = pair.images[1];
    REQUIRE(q.Measure(pair));
    CHECK(q.Accept(true, true));
    auto direct = [&](std::uint32_t word) { std::memcpy(b.specular.data(), &word, 4); };
    direct(1u | (1u << 11) | (1u << 22));
    REQUIRE(q.Measure(pair));
    CHECK(q.Accept());
    CHECK_FALSE(q.Accept(true, true));
    CHECK(q.tightWithSpecular == std::ldexp(4., -20) / 3.);
    direct((13u << 6) | (14u << 17) | (15u << 27));
    REQUIRE(q.Measure(pair));
    CHECK(q.tightMae == 0);
    CHECK(q.tightWithSpecular == q.overlapWithSpecular);
    CHECK(q.tightWithSpecular == q.unionWithSpecular);
    CHECK(std::abs(q.tightWithSpecular - 1.75 / 3) < 1e-12);
    CHECK_FALSE(q.Accept());
    // A signed cancellation must not mask a failure of the original MAIN gate.
    direct(15u << 6);
    const auto white = snan::FloatToHalf(1);
    std::memcpy(pair.images[0].rgba.data(), &white, 2);
    REQUIRE(q.Measure(pair));
    CHECK(q.tightWithSpecular == 0);
    CHECK_FALSE(q.Accept());
    for (const auto invalid : {31u << 6, 31u << 17, (31u << 27) | (1u << 22)}) {
        direct(invalid);
        CHECK_FALSE(q.Measure(pair));
    }
    direct(0);
    b.specular.pop_back();
    CHECK_FALSE(q.Measure(pair));
    b.specular.clear();
    CHECK_FALSE(q.Measure(pair));
}

TEST_CASE("one-shot adaptive gate checks scene depth and each visible MRT", "[active-cell]") {
    using namespace snan::skse::activecell;
    using namespace snan;
    Pair pair;
    pair.width = 4;
    pair.height = 1;
    pair.zOffset = 15;
    const std::array<float, 4> z{.5f, .25f, .125f, 0};
    const std::array<float, 8> scene{.5f, 0, .75f, 0, .125f, 0, 0, 0};
    for (auto& image : pair.images) {
        image.z.resize(sizeof(z));
        std::memcpy(image.z.data(), z.data(), sizeof(z));
        image.prepass = image.z;
        image.rgba.resize(sizeof(z) * 2);
        std::uint16_t red[]{FloatToHalf(.25f), FloatToHalf(.125f), FloatToHalf(.5f), 0xfbff};
        for (unsigned i = 0; i < 4; ++i)
            std::memcpy(image.rgba.data() + i * 8, red + i, 2);
    }
    Quality q;
    auto& b = pair.images[1];
    REQUIRE(q.Measure(pair));
    CHECK(q.Accept());
    CHECK(q.Accept(true));
    CHECK(q.Accept(false, true));
    for (auto& count : pair.changed) {
        count = 1;
        REQUIRE(q.Measure(pair));
        CHECK(q.Accept(true));
        CHECK_FALSE(q.Accept(false, true));
        count = 0;
    }
    // Opposite signs have the same linear magnitude under this host's
    // transfer. Only the exact comparison can detect the changed bit.
    b.rgba[1] ^= std::byte{0x80};
    REQUIRE(q.Measure(pair));
    CHECK(q.Accept(true));
    CHECK_FALSE(q.Accept(false, true));
    b.rgba = pair.images[0].rgba;
    b.z[0] ^= std::byte{1};
    b.prepass = b.z;
    REQUIRE(q.Measure(pair));
    CHECK(q.Accept(true));
    CHECK_FALSE(q.Accept(false, true));
    b.z = b.prepass = pair.images[0].z;
    REQUIRE(q.Measure(pair));
    CHECK(q.Accept(false, true));
    Quality oneLost{1000, 999, 999};
    CHECK(oneLost.Accept());
    CHECK_FALSE(oneLost.Accept(true));
    CHECK(q.tight == 3);
    const auto white = FloatToHalf(1);
    std::memcpy(b.rgba.data(), &white, 2);
    REQUIRE(q.Measure(pair));
    CHECK_FALSE(q.Accept());
    CHECK(q.tightMae > .05);
    b.rgba = pair.images[0].rgba;
    const float nearZ = .75f;
    std::memcpy(b.z.data(), &nearZ, 4);
    CHECK_FALSE(q.Measure(pair));
    b.prepass = b.z;
    REQUIRE(q.Measure(pair));
    CHECK(q.tight == 2);
    CHECK_FALSE(q.Accept());
    LiveSurface test;
    const auto bytes = std::as_bytes(std::span(scene));
    std::array<float, 8> object{nearZ, 3, .25f, 4, .125f, 5, 0, 6};
    const auto cut = std::as_bytes(std::span(object));
    std::array<std::uint8_t, 4> mask{1, 1, 0, 1};
    REQUIRE(test.Classify(cut, bytes, mask));
    CHECK(test.visible == 1);
    CHECK(test.occluded == 1);
    CHECK(test.behind == 1);
    CHECK((mask == std::array<std::uint8_t, 4>{0, 0, 1, 0}));
    test.writeMask = 15;
    REQUIRE(test.Compare(0, 8, mask, b.rgba, b.rgba));
    CHECK(test.holes == 0);
    const std::uint16_t clear = 0xfbff;
    std::memcpy(b.rgba.data() + 16, &clear, 2);
    REQUIRE(test.Compare(0, 8, mask, b.rgba, b.rgba));
    CHECK(test.holes == 1);
    // Reusing the same buffers must not accumulate earlier holes or
    // mismatches. A clear red value on a hidden pixel is harmless.
    auto restored = b.rgba;
    std::memcpy(restored.data() + 16, pair.images[0].rgba.data() + 16, 2);
    std::memcpy(restored.data() + 8, &clear, 2);
    REQUIRE(test.Compare(0, 8, mask, restored, b.rgba));
    CHECK(test.holes == 0);
    CHECK(test.rgba[0] == 1);
    CHECK(test.mismatch[0] == 1);
    REQUIRE(test.Compare(0, 8, mask, restored, restored));
    CHECK(test.rgba[0] == 0);
    CHECK(test.mismatch[0] == 0);
    test.writeMask = 7;
    CHECK_FALSE(test.Compare(0, 8, mask, restored, restored));
    auto inherited = restored;
    inherited[22] ^= std::byte{1};
    REQUIRE(test.Compare(0, 8, mask, restored, restored, inherited));
    CHECK(test.rgba[3] == 1);
    REQUIRE(test.Compare(0, 8, mask, restored, inherited, inherited));
    CHECK(test.rgba[3] == 0);
    CHECK(test.mismatch[0] == 0);
    CHECK_FALSE(test.Compare(0, 8, std::span(mask).first(3), restored, restored, inherited));
    std::array<std::byte, 8> scratch{}, live{};
    live[0] = live[2] = live[6] = std::byte{1};
    REQUIRE(test.Compare(7, 2, mask, scratch, live));
    CHECK(test.mismatch[7] == 0);
    live[5] = std::byte{1};
    REQUIRE(test.Compare(7, 2, mask, scratch, live));
    CHECK(test.mismatch[7] == 1);
    CHECK_FALSE(test.Compare(8, 2, mask, scratch, live));
    CHECK_FALSE(test.Compare(0, 8, mask, scratch, live));
    CHECK_FALSE(test.Classify(cut, bytes.first(12), mask));
    CHECK_FALSE(test.Classify(cut, bytes, std::span(mask).first(3)));
    object[1] = std::numeric_limits<float>::quiet_NaN(); // D32S8 stencil and padding.
    REQUIRE(test.Classify(cut, bytes, mask));
    object[6] = object[1];
    CHECK_FALSE(test.Classify(cut, bytes, mask));
}

TEST_CASE("0.3.0 coexistence: shipped INI defaults are OFF and cache-compatible", "[coexistence][0.3.0][config]") {
    namespace fs = std::filesystem;
    const fs::path shippedIni = fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini";
    REQUIRE(fs::exists(shippedIni));

    for (const bool enb : {false, true}) {
        CAPTURE(enb);
        const auto cfg = Config::Load(shippedIni, {}, {.enb = enb});
        REQUIRE(cfg.has_value());
        CHECK_FALSE(cfg->softwareRaster);
        CHECK_FALSE(cfg->forceSm5Raster);
        CHECK_FALSE(cfg->activeCellStaticNanite);
        CHECK_FALSE(cfg->virtualTerrain);
        CHECK(cfg->preserveTerrainLOD);
        CHECK_FALSE(cfg->shadowRangeHandoff);
    }

    const auto defaults = Config{};
    CHECK_FALSE(defaults.softwareRaster);
    CHECK_FALSE(defaults.forceSm5Raster);
    CHECK_FALSE(defaults.activeCellStaticNanite);
    CHECK_FALSE(defaults.virtualTerrain);
    CHECK(defaults.preserveTerrainLOD);
    CHECK_FALSE(defaults.shadowRangeHandoff);

    // Empty-default InputKey compatibility: VirtualTerrain=false & ExcludeWorlds empty
    // must match the default Plan hash exactly.
    const auto root = fs::temp_directory_path() / ("snan-coexist-key-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directories(root / "Data"));
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{root};
    snan::autocook::Game game{root / "Data", {}, {}};
    const auto acShipped = snan::autocook::Settings::Load(shippedIni, {});
    CHECK_FALSE(acShipped.virtualTerrain);
    CHECK(acShipped.excludeWorlds.empty());

    snan::autocook::Plan basePlan{};
    basePlan.detail = acShipped.detail;
    basePlan.worlds = acShipped.worlds;
    basePlan.discover = acShipped.discover;
    basePlan.visited = acShipped.visited;
    basePlan.virtualTerrain = false;
    basePlan.excludeWorlds.clear();

    snan::autocook::Plan shippedPlan = basePlan;
    shippedPlan.virtualTerrain = acShipped.virtualTerrain;
    shippedPlan.excludeWorlds = acShipped.excludeWorlds;
    CHECK(snan::autocook::InputKey(game, shippedPlan) == snan::autocook::InputKey(game, basePlan));

    snan::autocook::Plan vtPlan = basePlan;
    vtPlan.virtualTerrain = true;
    CHECK(snan::autocook::InputKey(game, vtPlan) != snan::autocook::InputKey(game, basePlan));

    snan::autocook::Plan exPlan = basePlan;
    exPlan.excludeWorlds = {"DLC2SolstheimWorld"};
    CHECK(snan::autocook::InputKey(game, exPlan) != snan::autocook::InputKey(game, basePlan));
}

TEST_CASE("0.3.0 coexistence: pairwise and ALL-3-ON config combinations load cleanly", "[coexistence][0.3.0][config]") {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("snan-coexist-cfg-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directories(dir));
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{dir};

    std::vector<std::uint64_t> hashes;
    for (const bool sw : {false, true}) {
        for (const bool active : {false, true}) {
            for (const bool vt : {false, true}) {
                CAPTURE(sw, active, vt);
                const auto ini = dir / "SkyrimNanite.ini";
                std::ofstream(ini)
                    << "[SkyrimNanite]\n"
                    << "SoftwareRaster=" << (sw ? "true" : "false") << "\n"
                    << "ForceSM5Raster=false\n"
                    << "ActiveCellStaticNanite=" << (active ? "true" : "false") << "\n"
                    << "VirtualTerrain=" << (vt ? "true" : "false") << "\n"
                    << "PreserveTerrainLOD=true\n"
                    << "ShadowRangeHandoff=false\n"
                    << "[Cache]\n"
                    << "ExcludeWorlds=DLC2SolstheimWorld\n";
                const auto cfg = Config::Load(ini, {}, {.enb = true});
                REQUIRE(cfg.has_value());
                CHECK(cfg->softwareRaster == sw);
                CHECK_FALSE(cfg->forceSm5Raster);
                CHECK(cfg->activeCellStaticNanite == active);
                CHECK(cfg->virtualTerrain == vt);
                CHECK(cfg->preserveTerrainLOD);
                CHECK_FALSE(cfg->shadowRangeHandoff);
                if (!active) hashes.push_back(cfg->BenchmarkPreset());

                const auto ac = snan::autocook::Settings::Load(ini, {});
                CHECK(ac.virtualTerrain == vt);
                REQUIRE(ac.excludeWorlds.size() == 1);
                CHECK(ac.excludeWorlds.front() == "DLC2SolstheimWorld");
            }
        }
    }
    // All 4 (SoftwareRaster, VirtualTerrain) combinations produce distinct settings hashes.
    REQUIRE(hashes.size() == 4);
    std::sort(hashes.begin(), hashes.end());
    CHECK(std::unique(hashes.begin(), hashes.end()) == hashes.end());
}

TEST_CASE("SamePlace matches unique DynDOLOD duplicate cliff by transform and rejects ambiguous colocated candidates",
          "[handoff][sameplace]") {
    using snan::viewer::PersistentRefCandidate;
    using snan::viewer::SamePlace;
    constexpr float kTwoPi = 6.28318530717958647692f;

    std::vector<PersistentRefCandidate> candidates{
        // Solitude cliff original under FormID 0x00018A01
        PersistentRefCandidate{0x00018A01u, -16, 25, 0, {}, 0x00045B10u, {-65400.0f, 102400.0f, -1200.0f}, {0.0f, 0.0f, 1.25f}, 1.50f},
        // Two colocated stacked pillars with identical base and transform (ambiguous!)
        PersistentRefCandidate{0x00020001u, 1, 1, 0, {}, 0x00050001u, {1000.0f, 2000.0f, 300.0f}, {0.0f, 0.0f, 0.0f}, 1.0f},
        PersistentRefCandidate{0x00020002u, 1, 1, 0, {}, 0x00050001u, {1000.1f, 2000.0f, 300.0f}, {0.0f, 0.0f, 0.0f}, 1.0f},
    };
    SamePlace index;
    index.Reset(candidates);
    REQUIRE(index.Size() == 3u);

    // Exact DynDOLOD clone under a different FormID (including 2*pi rotation wraparound) matches uniquely.
    CHECK(index.FindUnique(0xFE012345u, 0x00045B10u, {-65399.8f, 102400.2f, -1200.1f}, {0.0f, 0.0f, 1.25f + kTwoPi}, 1.505f) == 0x00018A01u);
    // Same FormID does not self-match.
    CHECK_FALSE(index.FindUnique(0x00018A01u, 0x00045B10u, {-65400.0f, 102400.0f, -1200.0f}, {0.0f, 0.0f, 1.25f}, 1.50f).has_value());
    // Different base, rotation, scale, or position rejects.
    CHECK_FALSE(index.FindUnique(0xFE012345u, 0x00099999u, {-65400.0f, 102400.0f, -1200.0f}, {0.0f, 0.0f, 1.25f}, 1.50f).has_value());
    CHECK_FALSE(index.FindUnique(0xFE012345u, 0x00045B10u, {-65400.0f, 102400.0f, -1200.0f}, {0.0f, 0.0f, 1.40f}, 1.50f).has_value());
    CHECK_FALSE(index.FindUnique(0xFE012345u, 0x00045B10u, {-65400.0f, 102400.0f, -1200.0f}, {0.0f, 0.0f, 1.25f}, 1.80f).has_value());
    CHECK_FALSE(index.FindUnique(0xFE012345u, 0x00045B10u, {-65390.0f, 102400.0f, -1200.0f}, {0.0f, 0.0f, 1.25f}, 1.50f).has_value());
    // Ambiguous colocated pair returns nullopt (keeps both rather than hiding two objects for one live ref).
    CHECK_FALSE(index.FindUnique(0xFE099999u, 0x00050001u, {1000.05f, 2000.0f, 300.0f}, {0.0f, 0.0f, 0.0f}, 1.0f).has_value());
}

TEST_CASE("HotkeyModifierTracker clears stuck Alt after Alt-Tab and bounds stale DirectInput modifiers",
          "[hotkey][input]") {
    HotkeyModifierTracker mods;
    // Alt-Tab: DirectInput receives Left Alt down, then the game loses focus so Alt-up never arrives.
    mods.Observe(0x38, true, 1000);
    CHECK(mods.Alt(false, 1050));
    mods.Sync(false, false, false, false, 1100);
    // Focus returns; user presses Ctrl+Shift+F9. Alt must NOT stay stuck.
    mods.Sync(true, true, true, false, 1500);
    mods.Observe(0x1D, true, 1500);
    mods.Observe(0x2A, true, 1500);
    CHECK(mods.Ctrl(true, 1505));
    CHECK(mods.Shift(true, 1505));
    CHECK_FALSE(mods.Alt(false, 1505));

    // Even without focus loss (e.g. overlay eats Alt-up), repeated "held" DirectInput events
    // must not refresh the stale timestamp forever; Sync handles genuine long holds.
    mods.Observe(0x38, true, 2000);
    CHECK(mods.Alt(false, 2200));
    mods.Observe(0x38, true, 2200);
    mods.Observe(0x38, true, 2300);
    CHECK_FALSE(mods.Alt(false, 2000 + HotkeyModifierTracker::kMaxStaleMs + 1));

    // Holding Ctrl+Shift for 10 seconds with normal Sync ticks, then lifting 20 ms before F9 dispatches,
    // still recognizes Ctrl+Shift so F9 does not leak Quick Load.
    mods.Clear();
    mods.Observe(0x1D, true, 5000);
    mods.Observe(0x2A, true, 5000);
    mods.Sync(true, true, true, false, 15000);
    CHECK(mods.Ctrl(false, 15020));
    CHECK(mods.Shift(false, 15020));
    CHECK_FALSE(mods.Ctrl(false, 15000 + HotkeyModifierTracker::kMaxStaleMs + 1));
}

TEST_CASE("Config::DrawFilterReady keeps per-object handoff active when ExcludeTrees pairs with vanilla tree LOD",
          "[exclusions][handoff][config]") {
    constexpr std::uint32_t kObjects = 1u;
    constexpr std::uint32_t kTrees = 2u;
    Config cfg;
    CHECK_FALSE(cfg.DrawFilterReady(kObjects, kObjects, kTrees));
    CHECK(cfg.DrawFilterReady(kObjects | kTrees, kObjects, kTrees));

    auto rules = std::make_shared<snan::viewer::ExclusionRules>();
    rules->SetExcludeTrees(true);
    cfg.exclusions = rules;
    CHECK(cfg.DrawFilterReady(kObjects, kObjects, kTrees));
    CHECK(cfg.DrawFilterReady(kObjects | kTrees, kObjects, kTrees));
    CHECK_FALSE(cfg.DrawFilterReady(kTrees, kObjects, kTrees));
    CHECK_FALSE(cfg.DrawFilterReady(0u, kObjects, kTrees));
}

TEST_CASE("Config loads TreeSway, TreeSwayStrength, and CSSnowCover with bounds and preset hashing",
          "[config][sway][snow]") {
    const auto dir = std::filesystem::temp_directory_path() / ("snan_cfg_sway_snow_" + std::to_string(::GetCurrentProcessId()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto ini = dir / "SkyrimNanite.ini";
    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\n";
    }
    const auto def = Config::Load(ini);
    REQUIRE(def.has_value());
    CHECK(def->treeSway);
    CHECK(def->treeSwayStrength == 1.0f);
    CHECK(def->treeSwayDisableDistance == 0.0f);
    CHECK(def->csSnowCover);
    const auto defaultHash = def->BenchmarkPreset();

    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nTreeSwayDisableDistance=0\n";
    }
    const auto zeroDist = Config::Load(ini);
    REQUIRE(zeroDist.has_value());
    CHECK(zeroDist->treeSwayDisableDistance == 0.0f);
    CHECK(zeroDist->BenchmarkPreset() == defaultHash);

    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nTreeSwayDisableDistance=15000\n";
    }
    const auto cutoffCfg = Config::Load(ini);
    REQUIRE(cutoffCfg.has_value());
    CHECK(cutoffCfg->treeSwayDisableDistance == 15000.0f);
    CHECK(cutoffCfg->BenchmarkPreset() != defaultHash);

    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nTreeSwayDisableDistance=-100\n";
    }
    const auto negDist = Config::Load(ini);
    REQUIRE(negDist.has_value());
    CHECK(negDist->treeSwayDisableDistance == 0.0f);

    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nTreeSwayDisableDistance=999999\n";
    }
    const auto hugeDist = Config::Load(ini);
    REQUIRE(hugeDist.has_value());
    CHECK(hugeDist->treeSwayDisableDistance == 0.0f);

    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nTreeSway=false\nTreeSwayStrength=2.25\nCSSnowCover=false\n";
    }
    const auto modified = Config::Load(ini);
    REQUIRE(modified.has_value());
    CHECK_FALSE(modified->treeSway);
    CHECK(modified->treeSwayStrength == 2.25f);
    CHECK_FALSE(modified->csSnowCover);
    CHECK(modified->BenchmarkPreset() != defaultHash);

    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nTreeSwayStrength=99.0\n";
    }
    const auto clamped = Config::Load(ini);
    REQUIRE(clamped.has_value());
    CHECK(clamped->treeSwayStrength == 1.0f);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("NGIO-NG checks the GrassConfig section using its SimpleIni settings", "[config][grass][ngio]") {
    const std::string prefix = "[GrassConfig]\nExtend-grass-distance=true\nDynDOLOD-Grass-Mode=";
    CHECK_FALSE(DetectNgioNgOverlap(prefix + "0").empty());
    CHECK(DetectNgioNgOverlap(prefix + "1").empty());
    CHECK(DetectNgioNgOverlap(prefix + "0x01").empty());
    CHECK_FALSE(DetectNgioNgOverlap("[GrassConfig]\nDynDOLOD-Grass-Mode=2\n").empty());
    CHECK_FALSE(DetectNgioNgOverlap(prefix + "1 ; comment").empty());
    CHECK_FALSE(DetectNgioNgOverlap(prefix + "0\n[Debug]\nDynDOLOD-Grass-Mode=1").empty());
    CHECK(DetectNgioNgOverlap("[Debug]\nDynDOLOD-Grass-Mode=2\n").empty());
    CHECK_FALSE(DetectNgioNgOverlap(prefix + "0\nDynDOLODGrassMode=1").empty());
    CHECK(DetectNgioNgOverlap("[GrassConfig]\nExtend-grass-distance=false\n").empty());
    CHECK(DetectNgioNgOverlap(prefix + "0" + '\0').empty());
    CHECK(DetectNgioNgOverlap("").empty());
}

TEST_CASE("DetectNgioExtendedGrassOverlap flags overlapping NGIO AE and SE configs only",
          "[config][grass][ngio]") {
    // NGIO AE (GrassControl.ini): mode 1 is safe (no extended native grass).
    CHECK(DetectNgioExtendedGrassOverlap("DynDOLOD-Grass-Mode = 1\nExtend-grass-distance = true\n").empty());
    // Mode 2 overlaps regardless of Extend-grass-distance.
    CHECK_FALSE(DetectNgioExtendedGrassOverlap("DynDOLOD-Grass-Mode = 2\nExtend-grass-distance = false\n").empty());
    // Mode 0 overlaps when Extend-grass-distance is true, safe when false.
    CHECK_FALSE(DetectNgioExtendedGrassOverlap("\xEF\xBB\xBF; comment\nDynDOLOD-Grass-Mode = 0\nExtend-grass-distance = True\n").empty());
    CHECK(DetectNgioExtendedGrassOverlap("DynDOLOD-Grass-Mode = 0\nExtend-grass-distance = False\n").empty());
    // NGIO SE (GrassControl.config.txt) camelCase keys.
    CHECK_FALSE(DetectNgioExtendedGrassOverlap("DynDOLODGrassMode = 2\n").empty());
    CHECK_FALSE(DetectNgioExtendedGrassOverlap("DynDOLODGrassMode = 0\nExtendGrassDistance = 1\n").empty());
    CHECK(DetectNgioExtendedGrassOverlap("DynDOLODGrassMode = 1\nExtendGrassDistance = 1\n").empty());
    // Missing/empty config stays quiet.
    CHECK(DetectNgioExtendedGrassOverlap("").empty());
}

TEST_CASE("ParseBackgroundProgress parses clamped percentages and trimmed steps",
          "[startup][autocook]") {
    int pct = -1;
    std::string step = "old";
    CHECK(ParseBackgroundProgress("SNAN_BG_PROGRESS 42 Preparing textures\r\n", pct, step));
    CHECK(pct == 42);
    CHECK(step == "Preparing textures");

    CHECK(ParseBackgroundProgress("SNAN_BG_PROGRESS 150 Done   ", pct, step));
    CHECK(pct == 100);
    CHECK(step == "Done");

    CHECK(ParseBackgroundProgress("SNAN_BG_PROGRESS -5 Starting", pct, step));
    CHECK(pct == 0);
    CHECK(step == "Starting");

    CHECK_FALSE(ParseBackgroundProgress("Building abc into D:\\cache", pct, step));
    CHECK_FALSE(ParseBackgroundProgress("SNAN_BG_PROGRESS notanumber step", pct, step));
}

TEST_CASE("DetectFlatWorldMap flags FWMF and paper maps while allowing 3D map mods", "[world-map][config]") {
    const std::vector<std::string> empty;
    CHECK(DetectFlatWorldMap(true, empty, empty) == "FlatMapMarkersSSE.dll");

    // 3D map mods and marker packs must NOT be flagged as flat/paper maps.
    const std::vector<std::string> threeDMaps{
        "Skyrim.esm",
        "IcePenguinWorldMap.esp",
        "Clear Map of Skyrim.esp",
        "A Clear Map of Skyrim and Other Worlds.esp",
        "CoMAP - Shrines and Altars.esp",
        "Atlas Map Markers.esp",
        "Kanjs - Dragon Stone and Map of Dragon Burials.esp",
    };
    CHECK(DetectFlatWorldMap(false, threeDMaps, empty).empty());

    // FWMF and classic paper maps must be detected across full and light slots.
    for (const char* plugin : {
             "FWMF for Fantasy Paper Maps.esp",
             "Solstheim Map by Duncan for FWMF.esp",
             "IcePenguinWorldMapPaper.esp",
             "Paper World Map.esp",
             "FlatWorldMapFramework.esp",
             "SkyrimPaperMap.esl",
         }) {
        const std::vector<std::string> one{plugin};
        CHECK_FALSE(DetectFlatWorldMap(false, one, empty).empty());
        CHECK_FALSE(DetectFlatWorldMap(false, empty, one).empty());
    }
}

TEST_CASE("WorldMap policy enforces Local Map, worldspace match, depth planes, and draw suppression", "[world-map]") {
    WorldMapFrameInputs base{};
    base.featureEnabled = true;
    base.rendererEnabled = true;
    base.mapMenuOpen = true;
    base.localMapShowing = false;
    base.terrainMapMode = true;
    base.loadingOrMainMenu = false;
    base.transitioning = false;
    base.lightingReady = true;
    base.benchmarkOrTrace = false;
    base.mapWorldId = 0x3cu;
    base.loadedWorldId = 0x3cu;
    CHECK(ShouldRenderWorldMap(base));

    auto flip = [&](auto field) {
        auto copy = base;
        field(copy);
        CHECK_FALSE(ShouldRenderWorldMap(copy));
    };
    flip([](auto& x) { x.featureEnabled = false; });
    flip([](auto& x) { x.rendererEnabled = false; });
    flip([](auto& x) { x.mapMenuOpen = false; });
    flip([](auto& x) { x.localMapShowing = true; });
    flip([](auto& x) { x.terrainMapMode = false; });
    flip([](auto& x) { x.loadingOrMainMenu = true; });
    flip([](auto& x) { x.transitioning = true; });
    flip([](auto& x) { x.lightingReady = false; });
    flip([](auto& x) { x.benchmarkOrTrace = true; });
    flip([](auto& x) { x.mapWorldId = 0u; });
    flip([](auto& x) { x.loadedWorldId = 0u; });
    flip([](auto& x) { x.mapWorldId = 0x04000800u; }); // Solstheim map while Tamriel is loaded

    // Depth planes preserve large high-altitude MapCamera near/far planes.
    const auto mapPlanes = ResolveMapDepthPlanes(0.f, 0.f, 2500.f, 650000.f);
    CHECK(mapPlanes.zNear == 2500.f);
    CHECK(mapPlanes.zFar == 1500000.f);

    const auto hugeFar = ResolveMapDepthPlanes(1500.f, 2200000.f, 0.f, 0.f);
    CHECK(hugeFar.zNear == 1500.f);
    CHECK(hugeFar.zFar == 2200000.f);

    const auto fallback = ResolveMapDepthPlanes(-5.f, 0.f, std::numeric_limits<float>::quiet_NaN(), 0.f);
    CHECK(fallback.zNear == 15.f);
    CHECK(fallback.zFar == 1500000.f);

    CHECK(ResolveMapErrorThresholdPx(2.0f) == 3.0f);
    CHECK(ResolveMapErrorThresholdPx(4.0f) == 6.0f);
    CHECK(ResolveMapErrorThresholdPx(20.0f) == 16.0f);
    CHECK(ResolveMapErrorThresholdPx(0.0f) == 3.0f);

    // Draw suppression in mapMode allows depth prepass through kShadowMask (<= 0x0C) on non-first-person passes
    // when mapAllow is armed, and excludes shadow maps (0x0D+), kLocalMap (0x12), kLodLandscapePass (0x14), reflections.
    constexpr std::uint32_t kObj = 1u, kTree = 2u, kMapAllow = 4u;
    CHECK(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, true, false, 0x00u));
    CHECK(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kTree, kMapAllow, true, false, 0x00u));
    CHECK(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, true, false, 0x0Cu)); // depth prepass / kShadowMask
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree, kObj, kMapAllow, true, false, 0x00u)); // mapAllow missing
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree, kObj, kMapAllow, true, false, 0x0Cu)); // mapAllow missing
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kMapAllow, kTree, kMapAllow, true, false, 0x00u)); // trees not suppressed
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, false, false, 0x00u)); // not in mapMode
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, true, true, 0x00u)); // first person
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, true, false, 0x12u)); // kLocalMap
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, true, false, 0x14u)); // kLodLandscapePass
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, true, false, 0x15u)); // kWaterReflectionPass
    CHECK_FALSE(ShouldSuppressWorldMapDraw(kObj | kTree | kMapAllow, kObj, kMapAllow, true, false, 0x0Du)); // kShadowMapPlain
}

TEST_CASE("WorldMap INI auto resolution and MakeRenderParams isolation", "[world-map][config]") {
    const auto dir = std::filesystem::temp_directory_path() / "snan_worldmap_cfg_test";
    std::filesystem::create_directories(dir);
    const auto ini = dir / "SkyrimNanite.ini";
    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nWorldMap=auto\n";
    }
    const auto def3d = Config::Load(ini, {}, Environment{.flatWorldMap = false});
    REQUIRE(def3d.has_value());
    CHECK(def3d->worldMap);

    const auto defFlat = Config::Load(ini, {}, Environment{.flatWorldMap = true});
    REQUIRE(defFlat.has_value());
    CHECK_FALSE(defFlat->worldMap);
    CHECK(defFlat->BenchmarkPreset() != def3d->BenchmarkPreset());

    // Missing WorldMap key (e.g. older full SkyrimNanite.ini override) behaves identically to WorldMap=auto.
    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nEnabled=true\n";
    }
    const auto missingFlat = Config::Load(ini, {}, Environment{.flatWorldMap = true});
    REQUIRE(missingFlat.has_value());
    CHECK_FALSE(missingFlat->worldMap);
    const auto missing3d = Config::Load(ini, {}, Environment{.flatWorldMap = false});
    REQUIRE(missing3d.has_value());
    CHECK(missing3d->worldMap);

    // Explicit WorldMap=true overrides auto flat-map detection.
    {
        std::ofstream out(ini);
        out << "[SkyrimNanite]\nWorldMap=true\n";
    }
    const auto forcedOn = Config::Load(ini, {}, Environment{.flatWorldMap = true});
    REQUIRE(forcedOn.has_value());
    CHECK(forcedOn->worldMap);

    // MakeRenderParams on a WorldMap snapshot forces exterior-only features off, removes active-cell cutouts,
    // and keeps large high-altitude MapCamera near/far planes intact.
    SkyrimFrameSnapshot snap{};
    snap.isWorldMap = true;
    snap.worldspaceFormId = 0x3cu;
    snap.parentLod = true;
    snap.blendNearFog = true;
    snap.lodWaterHeight = -14000.f;
    snap.screenShadow = 0.8f;
    snap.screenOcclusion = 0.7f;
    snap.skyCover = 0.5f;
    snap.nativeShadowRange = 10000.f;
    snap.virtualTerrainGrid = std::pair{0, 0};
    snap.settings.enableDistantGrass = true;
    snap.settings.enableDistantFx = true;
    snap.settings.repairWaterHorizon = true;
    snap.settings.sceneDepthHiZ = true;
    snap.settings.terrainShadows = true;
    snap.settings.distantSunShadows = true;
    snap.settings.groundShadows = true;
    snap.settings.nativeDetail = true;
    snap.settings.wideDetail = true;
    snap.settings.predictiveStreaming = true;
    snap.settings.staticLights = true;
    snap.settings.surfaceMasks = true;
    snap.settings.landSurface = true;
    snap.settings.virtualTerrain = true;
    snap.settings.smoothCellHandoff = true;
    snap.settings.reuseDistantGrass = true;
    snap.settings.errorThresholdPx = 2.0f;

    // Exclude player's 5x5 grid in snap.activeCells; MakeRenderParams must override it with an all-visible mask.
    ActiveCellMask playerGrid;
    playerGrid.Reset(0x3cu);
    playerGrid.ExcludeGrid(0, 0, 5);
    REQUIRE(playerGrid.excludedCount == 25u);
    snap.activeCells = &playerGrid;
    snap.grassActiveCells = &playerGrid;

    // Standard-Z perspective projection with zNear=2000, zFar=600000.
    constexpr float zNear = 2000.f, zFar = 600000.f;
    const auto proj = DirectX::XMMatrixPerspectiveFovLH(1.0f, 16.f / 9.f, zNear, zFar);
    DirectX::XMStoreFloat4x4(&snap.projMat, proj);
    DirectX::XMStoreFloat4x4(&snap.viewProjMat, proj);

    const auto p = NaniteRuntimeBackend::MakeRenderParams(snap, false);
    CHECK(p.isWorldMap);
    CHECK_FALSE(p.enableGrass);
    CHECK_FALSE(p.reuseGrass);
    CHECK_FALSE(p.enableDistantFx);
    CHECK_FALSE(p.repairWaterHorizon);
    CHECK_FALSE(p.lodWaterHeight.has_value());
    CHECK_FALSE(p.blendNearFog);
    CHECK_FALSE(p.sceneDepthHiZ);
    CHECK_FALSE(p.preserveNativeDepthTies);
    CHECK_FALSE(p.terrainShadows);
    CHECK_FALSE(p.distantSunShadows);
    CHECK_FALSE(p.groundShadows);
    CHECK_FALSE(p.shadowOverlap);
    CHECK_FALSE(p.parentLod);
    CHECK_FALSE(p.nativeDetail);
    CHECK_FALSE(p.wideDetail);
    CHECK_FALSE(p.predictiveStreaming);
    CHECK_FALSE(p.staticLights);
    CHECK_FALSE(p.surfaceMasks);
    CHECK_FALSE(p.landSurface);
    CHECK_FALSE(p.virtualTerrainGrid.has_value());
    CHECK_FALSE(p.smoothCellHandoff);
    CHECK(p.screenShadow == 0.f);
    CHECK(p.screenOcclusion == 0.f);
    CHECK(p.skyCover == 0.f);
    CHECK(p.nativeShadowRange == 0.f);
    CHECK(p.grassCellVisibleBitmask.empty());
    REQUIRE(p.cellVisibleBitmask.size() == snan::viewer::kCellMaskWords);
    CHECK(std::ranges::all_of(p.cellVisibleBitmask, [](std::uint32_t w) { return w == 0xFFFFFFFFu; }));
    CHECK(std::abs(p.zNear - zNear) < 1.0f);
    CHECK(p.zFar >= 1500000.f);
    CHECK(p.errorThresholdPx == 3.0f);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("ActiveCellWhitelistCensus classifies static exterior categories and defaults off", "[active-cell][whitelist-census]") {
    using Cat = snan::skse::whitelist_census::StaticCategory;
    using snan::skse::whitelist_census::ClassifyStaticCategory;
    using snan::skse::whitelist_census::IsPrimaryTarget;

    CHECK(ClassifyStaticCategory("meshes\\landscape\\mountains\\mountainpeak01.nif") == Cat::Mountain);
    CHECK(ClassifyStaticCategory("Landscape/Mountains/MountainCliff02.nif") == Cat::Mountain);
    CHECK(ClassifyStaticCategory("dlc02\\landscape\\mountains\\dlc2mountainridge01.nif") == Cat::Mountain);
    CHECK(ClassifyStaticCategory("meshes\\landscape\\rocks\\rockl01.nif") == Cat::RockCliff);
    CHECK(ClassifyStaticCategory("landscape\\cliffs\\cliffpile03.nif") == Cat::RockCliff);
    CHECK(ClassifyStaticCategory("dlc01\\landscape\\glaciers\\glacierwall01.nif") == Cat::RockCliff);
    CHECK(ClassifyStaticCategory("meshes\\architecture\\whiterun\\wrwall01.nif") == Cat::Architecture);
    CHECK(ClassifyStaticCategory("DLC01/Architecture/Castle/CasWall01.nif") == Cat::Architecture);
    CHECK(ClassifyStaticCategory("meshes\\dungeons\\nordic\\exterior\\norruins01.nif") == Cat::DungeonExt);

    // Strictly excluded non-static/foliage/LOD/animated/clutter paths
    CHECK(ClassifyStaticCategory("meshes\\landscape\\trees\\treepineforest01.nif") == Cat::Other);
    CHECK(ClassifyStaticCategory("meshes\\landscape\\plants\\mountainflower01.nif") == Cat::Other);
    CHECK(ClassifyStaticCategory("meshes\\landscape\\rocks\\rockl01_lod_0.nif") == Cat::Other);
    CHECK(ClassifyStaticCategory("meshes\\architecture\\whiterun\\wrwindmill_anim.nif") == Cat::Other);
    CHECK(ClassifyStaticCategory("meshes\\clutter\\barrels\\barrel01.nif") == Cat::Other);

    CHECK(IsPrimaryTarget(Cat::Mountain));
    CHECK(IsPrimaryTarget(Cat::RockCliff));
    CHECK(IsPrimaryTarget(Cat::Architecture));
    CHECK_FALSE(IsPrimaryTarget(Cat::DungeonExt));
    CHECK_FALSE(IsPrimaryTarget(Cat::Other));

    Config cfg;
    CHECK_FALSE(cfg.activeCellWhitelistCensus);
}

TEST_CASE("ActiveCellWhitelist enforces fail-closed scope, shape, cooked parity, and default-OFF INI", "[active-cell][whitelist]") {
    using namespace snan::skse::whitelist;
    using S = snan::viewer::CookedMatchStatus;

    using Form = RE::FormType;
    CHECK(IsStaticPlacement(Form::Reference, Form::Static, false));
    CHECK_FALSE(IsStaticPlacement(Form::Reference, Form::Static, true));
    CHECK_FALSE(IsStaticPlacement(Form::ActorCharacter, Form::Static, false));
    for (auto base : {Form::Door, Form::Activator, Form::MovableStatic, Form::Tree, Form::Furniture})
        CHECK_FALSE(IsStaticPlacement(Form::Reference, base, false));

    // Scope 1: primary static-opaque exterior meshes only; excludes foliage, water, decals, glass, LOD, animated
    CHECK(ModelEligibleForScope("meshes\\landscape\\rocks\\rockl02.nif", 1u));
    CHECK(ModelEligibleForScope("meshes\\landscape\\mountains\\mountainpeak01.nif", 1u));
    CHECK(ModelEligibleForScope("meshes\\architecture\\whiterun\\wrfarmfence\\wrfencebaseend01.nif", 1u));
    CHECK_FALSE(ModelEligibleForScope("meshes\\dungeons\\dwemer\\exteriors\\dweexttower01.nif", 1u));
    CHECK(ModelEligibleForScope("meshes\\dungeons\\dwemer\\exteriors\\dweexttower01.nif", 2u));

    // Excluded across ALL scopes
    CHECK_FALSE(ModelEligibleForScope("meshes\\landscape\\trees\\treepineforest01.nif", 2u));
    CHECK_FALSE(ModelEligibleForScope("meshes\\architecture\\whiterun\\wrwindowglow01.nif", 2u));
    CHECK_FALSE(ModelEligibleForScope("meshes\\landscape\\water\\waterfall01.nif", 2u));
    CHECK_FALSE(ModelEligibleForScope("meshes\\architecture\\whiterun\\wrwindmill_anim.nif", 2u));
    CHECK_FALSE(ModelEligibleForScope("meshes\\landscape\\rocks\\rockl01_lod_0.nif", 2u));
    CHECK_FALSE(ModelEligibleForScope("meshes\\clutter\\banners\\bannerwhiterun01.nif", 2u));

    // Shape flags: fail-closed on every unsupported feature
    ShapeEligibilityFlags clean{};
    clean.rigid = true;
    CHECK(ShapeEligible(clean, false));
    CHECK(ShapeEligible(clean, true));

    ShapeEligibilityFlags env = clean;
    env.envMap = true;
    CHECK_FALSE(ShapeEligible(env, false));
    CHECK(ShapeEligible(env, true));

    ShapeEligibilityFlags snow = clean;
    snow.projectedSnow = true;
    CHECK_FALSE(ShapeEligible(snow, false));
    CHECK(ShapeEligible(snow, true));

    for (auto fail : {&ShapeEligibilityFlags::skinned, &ShapeEligibilityFlags::alphaBlend,
                      &ShapeEligibilityFlags::alphaTest, &ShapeEligibilityFlags::decal,
                      &ShapeEligibilityFlags::twoSided, &ShapeEligibilityFlags::nonLightingOrLod,
                      &ShapeEligibilityFlags::parallax, &ShapeEligibilityFlags::truePbr,
                      &ShapeEligibilityFlags::vertexAlpha, &ShapeEligibilityFlags::glowOrActiveEmit}) {
        ShapeEligibilityFlags bad = clean;
        bad.*fail = true;
        CHECK_FALSE(ShapeEligible(bad, false));
        CHECK_FALSE(ShapeEligible(bad, true));
    }
    ShapeEligibilityFlags nonRigid = clean;
    nonRigid.rigid = false;
    CHECK_FALSE(ShapeEligible(nonRigid, true));

    // Opt-in twoSided: allowed ONLY when allowTwoSided=true, still fail-closed on alpha/decal/parallax/pbr,
    // and restricted strictly to Mountain / RockCliff categories.
    ShapeEligibilityFlags twoSided = clean;
    twoSided.twoSided = true;
    CHECK_FALSE(ShapeEligible(twoSided, true, false));
    CHECK(ShapeEligible(twoSided, true, true));
    CHECK(ShapeEligible(twoSided, false, true));
    for (auto unsafe : {&ShapeEligibilityFlags::alphaTest, &ShapeEligibilityFlags::alphaBlend,
                        &ShapeEligibilityFlags::decal, &ShapeEligibilityFlags::parallax,
                        &ShapeEligibilityFlags::truePbr, &ShapeEligibilityFlags::vertexAlpha,
                        &ShapeEligibilityFlags::skinned, &ShapeEligibilityFlags::glowOrActiveEmit}) {
        ShapeEligibilityFlags bad2s = twoSided;
        bad2s.*unsafe = true;
        CHECK_FALSE(ShapeEligible(bad2s, true, true));
    }
    using Cat = snan::skse::whitelist_census::StaticCategory;
    CHECK(CategoryAllowsTwoSided(Cat::Mountain));
    CHECK(CategoryAllowsTwoSided(Cat::RockCliff));
    CHECK_FALSE(CategoryAllowsTwoSided(Cat::Architecture));
    CHECK_FALSE(CategoryAllowsTwoSided(Cat::DungeonExt));
    CHECK_FALSE(CategoryAllowsTwoSided(Cat::Other));

    // Small-card 8 GB rock/cliff/mountain/glacier texture-path promotion classifier
    CHECK(snan::viewer::IsNearFieldCliffOrRockTexturePath("textures\\landscape\\mountains\\mountainslab01.dds"));
    CHECK(snan::viewer::IsNearFieldCliffOrRockTexturePath("Textures/Landscape/Rocks/RockCliff02_n.dds"));
    CHECK(snan::viewer::IsNearFieldCliffOrRockTexturePath("textures\\dlc02\\landscape\\ashcliff01.dds"));
    CHECK(snan::viewer::IsNearFieldCliffOrRockTexturePath("textures\\landscape\\glaciers\\glacierice01.dds"));
    CHECK_FALSE(snan::viewer::IsNearFieldCliffOrRockTexturePath("textures\\architecture\\whiterun\\wrstonewall01.dds"));
    CHECK_FALSE(snan::viewer::IsNearFieldCliffOrRockTexturePath("textures\\landscape\\trees\\treepinebark01.dds"));
    CHECK_FALSE(snan::viewer::IsNearFieldCliffOrRockTexturePath("textures\\landscape\\mountains\\mtn_lod_0.dds"));
    CHECK_FALSE(snan::viewer::IsNearFieldCliffOrRockTexturePath("textures\\effects\\rockdecal01.dds"));
    CHECK_FALSE(snan::viewer::IsNearFieldCliffOrRockTexturePath(""));

    // Cooked parity: requires Matched + instanceCount > 0 + zero disallowed material flags
    snan::viewer::CookedPlacementQuery q{};
    q.status = S::Matched;
    q.instanceCount = 1u;
    q.materialFlagsOr = 0u;
    constexpr std::uint32_t kBadMat = 0x1u | 0x2u;
    CHECK(CookedPlacementEligible(q, kBadMat));
    q.materialFlagsOr = 0x2u;
    CHECK_FALSE(CookedPlacementEligible(q, kBadMat));
    q.materialFlagsOr = 0u;
    q.status = S::BaseMismatch;
    CHECK_FALSE(CookedPlacementEligible(q, kBadMat));
    q.status = S::TransformMismatch;
    CHECK_FALSE(CookedPlacementEligible(q, kBadMat));

    // Default-OFF INI & BenchmarkPreset parity
    Config def;
    CHECK_FALSE(def.activeCellWhitelist);
    CHECK(def.activeCellWhitelistScope == 1u);
    CHECK(def.activeCellWhitelistAllowEnvMap);
    CHECK(def.activeCellWhitelistMinRing == 1u);
    CHECK_FALSE(def.activeCellWhitelistAllowTwoSided);
    CHECK_FALSE(def.activeCellEarlySuppress);
    CHECK_FALSE(def.activeCellNearShadows);
    const auto baseHash = def.BenchmarkPreset();

    // Toggling ActiveCellWhitelistAllowTwoSided, ActiveCellEarlySuppress, or ActiveCellNearShadows while
    // ActiveCellWhitelist is OFF must not change BenchmarkPreset.
    Config off2s = def;
    off2s.activeCellWhitelistAllowTwoSided = true;
    off2s.activeCellEarlySuppress = true;
    off2s.activeCellNearShadows = true;
    CHECK(off2s.BenchmarkPreset() == baseHash);

    Config on = def;
    on.activeCellWhitelist = true;
    CHECK(on.BenchmarkPreset() != baseHash);
    Config onEarly = on;
    onEarly.activeCellEarlySuppress = true;
    CHECK(onEarly.BenchmarkPreset() != on.BenchmarkPreset());
    Config onNear = on;
    onNear.activeCellNearShadows = true;
    CHECK(onNear.BenchmarkPreset() != on.BenchmarkPreset());
    CHECK(onNear.BenchmarkPreset() != onEarly.BenchmarkPreset());
    Config onScope2 = on;
    onScope2.activeCellWhitelistScope = 2u;
    CHECK(onScope2.BenchmarkPreset() != on.BenchmarkPreset());
    Config onRing0 = on;
    onRing0.activeCellWhitelistMinRing = 0u;
    CHECK(onRing0.BenchmarkPreset() != on.BenchmarkPreset());
    Config on2s = on;
    on2s.activeCellWhitelistAllowTwoSided = true;
    CHECK(on2s.BenchmarkPreset() != on.BenchmarkPreset());

    // Passive reference benchmark forces ActiveCellWhitelist, ActiveCellEarlySuppress, ActiveCellNearShadows,
    // and ActiveCellWhitelistCensus off.
    on.activeCellEarlySuppress = true;
    on.activeCellNearShadows = true;
    on.activeCellWhitelistCensus = true;
    on.LockBenchmarkMode(true);
    CHECK_FALSE(on.activeCellWhitelist);
    CHECK_FALSE(on.activeCellEarlySuppress);
    CHECK_FALSE(on.activeCellNearShadows);
    CHECK_FALSE(on.activeCellWhitelistCensus);
    CHECK(on.BenchmarkPreset() == baseHash);
}

TEST_CASE("NaniteRuntimeBackend M1 async shadow DAG build publishes flat immediately and preserves mid-flight evictions",
          "[shadow-dag-async]") {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                       D3D11_SDK_VERSION, &dev, nullptr, &ctx)));
    const auto viewerDir = std::filesystem::path(PROJECT_ROOT) / "src/viewer";
    NaniteRuntimeBackend backend(viewerDir);
    Config cfg{};
    backend.OnDeviceReady(dev.Get(), ctx.Get(), cfg);
    REQUIRE(backend.IsShadowBatcherReady() == false);

    // Build a moderate tessellated sphere mesh (> 128 tris -> exercises BuildSnanAsset on the background worker).
    snan::ShadowMeshData sphere{};
    constexpr int segU = 24, segV = 16;
    constexpr float kPi = 3.14159265358979323846f;
    for (int v = 0; v <= segV; ++v) {
        const float phi = kPi * static_cast<float>(v) / static_cast<float>(segV);
        for (int u = 0; u <= segU; ++u) {
            const float theta = 2.0f * kPi * static_cast<float>(u) / static_cast<float>(segU);
            snan::ShadowVertex sv{};
            sv.x = std::sin(phi) * std::cos(theta) * 50.0f;
            sv.y = std::sin(phi) * std::sin(theta) * 50.0f;
            sv.z = std::cos(phi) * 50.0f;
            sv.u = static_cast<float>(u) / static_cast<float>(segU);
            sv.v = static_cast<float>(v) / static_cast<float>(segV);
            sphere.vertices.push_back(sv);
        }
    }
    const int stride = segU + 1;
    for (int v = 0; v < segV; ++v) {
        for (int u = 0; u < segU; ++u) {
            const auto a = static_cast<std::uint32_t>(v * stride + u);
            const auto b = a + 1u;
            const auto c = a + static_cast<std::uint32_t>(stride);
            const auto d = c + 1u;
            if (v > 0) { sphere.indices.push_back(a); sphere.indices.push_back(b); sphere.indices.push_back(d); }
            if (v + 1 < segV) { sphere.indices.push_back(a); sphere.indices.push_back(d); sphere.indices.push_back(c); }
        }
    }
    sphere.localSphere = {0.f, 0.f, 0.f, 50.f};

    std::vector<snan::ShadowInstanceData> instances(2);
    instances[0].meshIndex = 0u;
    instances[0].worldSphere = {0.f, 0.f, 100.f, 50.f};
    instances[0].worldRow2[3] = 100.f;
    instances[0].flags = snan::kShadowFlagDoubleSided; // live-registry per-instance flag (C1)
    instances[1].meshIndex = 0u;
    instances[1].worldSphere = {200.f, 0.f, 100.f, 50.f};
    instances[1].worldRow0[3] = 200.f;
    instances[1].worldRow2[3] = 100.f;

    // 1. Immediate flat publish on render thread before worker finishes.
    backend.OnActiveShadowSceneChanged({sphere}, instances, true);
    CHECK(backend.IsShadowBatcherReady());
    CHECK_FALSE(backend.IsShadowDagMode());

    // 2. Evict instance 0 while DAG worker is in flight; swap must preserve eviction!
    backend.OnShadowInstanceEvicted(0u);
    REQUIRE(backend.WaitForPendingShadowDagForTests());
    CHECK(backend.IsShadowDagMode());
    CHECK(backend.IsShadowInstanceHiddenForTests(0u));
    CHECK_FALSE(backend.IsShadowInstanceHiddenForTests(1u));

    // 3. Second scene rebuild with identical mesh hits the content-addressed DAG cache cleanly.
    backend.OnActiveShadowSceneChanged({sphere}, instances, true);
    CHECK(backend.IsShadowBatcherReady());
    CHECK_FALSE(backend.IsShadowDagMode());
    REQUIRE(backend.WaitForPendingShadowDagForTests());
    CHECK(backend.IsShadowDagMode());

    // 4. Live rapid-fire toggles of SW / VSM / MultiView / DistantSun prepare & install ALL shaders off-thread!
    CHECK_FALSE(backend.HasShadowSwShadersForTests());
    CHECK_FALSE(backend.HasShadowVsmShadersForTests());
    CHECK_FALSE(backend.HasShadowMultiViewShadersForTests());
    CHECK_FALSE(backend.HasSunDagShadersForTests());
    backend.OnShadowModeChanged(true, false, true, false);
    backend.OnShadowModeChanged(true, true, true, false);
    backend.OnShadowModeChanged(true, true, true, true);
    REQUIRE(backend.WaitForPendingShadowDagForTests());
    CHECK(backend.HasShadowSwShadersForTests());
    CHECK(backend.HasShadowVsmShadersForTests());
    CHECK(backend.HasShadowMultiViewShadersForTests());
    CHECK(backend.HasSunDagShadersForTests());

    backend.OnActiveShadowSceneCleared();
    CHECK_FALSE(backend.IsShadowBatcherReady());
    backend.OnShutdown();
}

TEST_CASE("ShadowRebuildDebounce uses monotonic time for FPS-independent ~300 ms coalescing, max-wait cap, immediate bypass, and clock-anomaly safety",
          "[shadow-debounce]") {
    using snan::skse::shadow::ShadowRebuildDebounce;

    // 1. Initial dirty state is immediate (startup / first enable).
    ShadowRebuildDebounce db;
    CHECK(db.IsPending());
    CHECK(db.IsImmediatePending());
    std::uint32_t coalesced = 99u;
    CHECK(db.ConsumeReady(1000u, ShadowRebuildDebounce::kDefaultQuietMs, ShadowRebuildDebounce::kDefaultMaxWaitMs,
                          &coalesced));
    CHECK(coalesced == 0u);
    CHECK_FALSE(db.IsPending());
    CHECK_FALSE(db.IsImmediatePending());

    // 2. Identical ~300 ms quiet coalescing across 30 FPS, 60 FPS, and 144 FPS:
    //    7 cell attach/load events spaced 140 ms apart over 840 ms (t = 0, 140, ..., 840 ms).
    //    Frame-based 18-frame debounce would break at 144 FPS (18 frames = 125 ms < 140 ms -> 7 rebuilds!);
    //    time-based 300 ms debounce coalesces all 7 events into ONE rebuild right after t = 1140 ms at all FPS!
    for (const double fps : {30.0, 60.0, 144.0}) {
        CAPTURE(fps);
        db.Reset(false);
        const double frameMs = 1000.0 / fps;
        constexpr std::array<std::uint64_t, 7> kEventTimes{1000u, 1140u, 1280u, 1420u, 1560u, 1700u, 1840u};
        std::size_t nextEv = 0u;
        int rebuilds = 0;
        std::uint32_t lastCoalesced = 0u;
        std::uint64_t fireMs = 0u;

        for (int frame = 0; frame < 400; ++frame) {
            const auto nowMs = static_cast<std::uint64_t>(1000.0 + static_cast<double>(frame) * frameMs);
            while (nextEv < kEventTimes.size() && nowMs >= kEventTimes[nextEv]) {
                db.MarkCellEvent(nowMs);
                CHECK_FALSE(db.IsImmediatePending()); // debounced cell events must NOT disable live batching!
                ++nextEv;
            }
            std::uint32_t c = 0u;
            if (db.ConsumeReady(nowMs, ShadowRebuildDebounce::kDefaultQuietMs, ShadowRebuildDebounce::kDefaultMaxWaitMs,
                                &c)) {
                ++rebuilds;
                lastCoalesced = c;
                fireMs = nowMs;
            }
            if (nowMs > 2600u)
                break;
        }
        CHECK(nextEv == kEventTimes.size());
        CHECK(rebuilds == 1);
        CHECK(lastCoalesced == 6u); // 7 events -> 1 rebuild (6 coalesced)
        // Fires ~300 ms after last event (1840 ms) within one frame interval regardless of framerate!
        CHECK(fireMs >= 2140u);
        CHECK(fireMs <= 2140u + static_cast<std::uint64_t>(std::ceil(frameMs)) * 2u);
    }

    // 3. Explicit worldspace / interior / config scene change flushes immediately without waiting;
    //    a cell event arriving while immediate is pending never downgrades immediate!
    db.Reset(false);
    db.MarkCellEvent(5000u);
    CHECK_FALSE(db.ConsumeReady(5100u));
    db.MarkImmediate();
    db.MarkCellEvent(5100u);
    CHECK(db.IsImmediatePending());
    CHECK(db.ConsumeReady(5100u));
    CHECK_FALSE(db.IsPending());

    // 4. Max wait cap (1500 ms) prevents starvation under continuous high-speed cell events.
    db.Reset(false);
    int cappedRebuilds = 0;
    std::vector<std::uint64_t> capFireTimes;
    for (std::uint64_t t = 0u; t <= 3200u; t += 100u) {
        db.MarkCellEvent(t);
        if (db.ConsumeReady(t, ShadowRebuildDebounce::kDefaultQuietMs, ShadowRebuildDebounce::kDefaultMaxWaitMs)) {
            ++cappedRebuilds;
            capFireTimes.push_back(t);
        }
    }
    REQUIRE(cappedRebuilds == 2);
    CHECK(capFireTimes[0] == 1500u);
    CHECK(capFireTimes[1] == 3100u);

    // 5. Clock anomaly (backward timestamp jump) re-anchors cleanly without unsigned underflow or early fire.
    db.Reset(false);
    db.MarkCellEvent(5000u);
    CHECK_FALSE(db.ConsumeReady(1000u)); // backwards jump -> re-anchors at 1000 ms instead of firing!
    CHECK(db.IsPending());
    CHECK_FALSE(db.ConsumeReady(1299u));
    CHECK(db.ConsumeReady(1300u));
    CHECK_FALSE(db.IsPending());

    // 6. Reset(true) restores immediate pending state; SteadyNowMs() is monotonic.
    db.Reset(true);
    CHECK(db.IsPending());
    CHECK(db.IsImmediatePending());
    const auto t0 = ShadowRebuildDebounce::SteadyNowMs();
    const auto t1 = ShadowRebuildDebounce::SteadyNowMs();
    CHECK(t1 >= t0);
}

TEST_CASE("Shadow batched staging readback plans chunks cleanly and decodes multi-mesh D3D11 buffers in 1 map per chunk",
          "[shadow-batch-readback]") {
    using namespace snan::skse::shadow;

    // 1. Pure chunk planner tests: alignment, splitting, oversized single mesh, and invalid/empty spans.
    {
        const auto emptyPlan = PlanBatchedReadback({});
        CHECK(emptyPlan.chunks.empty());
        CHECK(emptyPlan.placements.empty());
        CHECK(emptyPlan.maxChunkBytes == 0u);

        // Unaligned sizes (36B VB, 6B IB -> aligned 48 + 16 = 64B per mesh) under 192B budget -> 3 per chunk.
        std::vector<BatchReadbackSpan> spans(7u, BatchReadbackSpan{36u, 6u});
        const auto plan = PlanBatchedReadback(spans, 192u);
        REQUIRE(plan.chunks.size() == 3u);
        CHECK(plan.chunks[0].begin == 0u);
        CHECK(plan.chunks[0].end == 3u);
        CHECK(plan.chunks[0].totalBytes == 192u);
        CHECK(plan.chunks[1].begin == 3u);
        CHECK(plan.chunks[1].end == 6u);
        CHECK(plan.chunks[1].totalBytes == 192u);
        CHECK(plan.chunks[2].begin == 6u);
        CHECK(plan.chunks[2].end == 7u);
        CHECK(plan.chunks[2].totalBytes == 64u);
        CHECK(plan.maxChunkBytes == 192u);
        for (const auto& p : plan.placements) {
            CHECK((p.vbOffset & 15u) == 0u);
            CHECK((p.ibOffset & 15u) == 0u);
        }

        // Oversized single mesh (> maxChunkBytes) gets its own exact-fit chunk; zero-byte item is skipped cleanly.
        const std::array<BatchReadbackSpan, 4> mixed{{{36u, 6u}, {512u, 256u}, {0u, 12u}, {24u, 6u}}};
        const auto mplan = PlanBatchedReadback(mixed, 128u);
        REQUIRE(mplan.chunks.size() == 3u);
        CHECK(mplan.chunks[0].begin == 0u);
        CHECK(mplan.chunks[0].end == 1u);
        CHECK(mplan.chunks[1].begin == 1u);
        CHECK(mplan.chunks[1].end == 2u);
        CHECK(mplan.chunks[1].totalBytes == 768u);
        CHECK(mplan.chunks[2].begin == 3u);
        CHECK(mplan.chunks[2].end == 4u);
        CHECK(mplan.maxChunkBytes == 768u);
    }

    // 2. Real D3D11 WARP + Debug Layer multi-mesh batched readback (24 meshes in 2 chunks = 2 Map calls vs 48!).
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const UINT flags = snan::test::MakeDevice(dev, ctx, D3D11_CREATE_DEVICE_DEBUG);
    ComPtr<ID3D11InfoQueue> infoQueue;
    if ((flags & D3D11_CREATE_DEVICE_DEBUG) != 0u && SUCCEEDED(dev.As(&infoQueue))) {
        infoQueue->SetMessageCountLimit(1024);
        infoQueue->ClearStoredMessages();
    }

    struct RawMeshBuf {
        ComPtr<ID3D11Buffer> vb;
        ComPtr<ID3D11Buffer> ib;
        UINT vbBytes{};
        UINT ibBytes{};
        unsigned stride{};
        unsigned verts{};
        unsigned tris{};
        bool needUV{};
        unsigned uvOff{};
        float expectedX{};
        float expectedU{};
    };

    constexpr std::size_t kMeshes = 24u;
    std::vector<RawMeshBuf> bufs;
    bufs.reserve(kMeshes);
    std::vector<BatchReadbackSpan> spans;
    spans.reserve(kMeshes);

    for (std::size_t i = 0; i < kMeshes; ++i) {
        const bool withUV = (i % 2u) == 1u;
        const unsigned stride = withUV ? 20u : 16u; // 12B float3 pos + 4B pad (+ 4B half2 UV)
        const unsigned verts = 3u + static_cast<unsigned>(i % 5u);
        const unsigned tris = 1u + static_cast<unsigned>(i % 3u);
        std::vector<std::byte> vbRaw(static_cast<std::size_t>(stride) * verts, std::byte{0});
        const float baseX = static_cast<float>(i) * 10.0f + 1.5f;
        const float uvVal = withUV ? (0.25f + 0.01f * static_cast<float>(i)) : 0.0f;
        for (unsigned v = 0; v < verts; ++v) {
            const float xyz[3] = {baseX + static_cast<float>(v), static_cast<float>(v) * 2.0f, -3.0f};
            std::memcpy(vbRaw.data() + static_cast<std::size_t>(v) * stride, xyz, sizeof(xyz));
            if (withUV) {
                const std::uint16_t hu = DirectX::PackedVector::XMConvertFloatToHalf(uvVal);
                const std::uint16_t hv = DirectX::PackedVector::XMConvertFloatToHalf(0.5f);
                std::memcpy(vbRaw.data() + static_cast<std::size_t>(v) * stride + 16u, &hu, 2u);
                std::memcpy(vbRaw.data() + static_cast<std::size_t>(v) * stride + 18u, &hv, 2u);
            }
        }
        std::vector<std::uint16_t> ibRaw(static_cast<std::size_t>(tris) * 3u);
        for (unsigned t = 0; t < tris; ++t) {
            ibRaw[t * 3u + 0u] = 0u;
            ibRaw[t * 3u + 1u] = static_cast<std::uint16_t>((t + 1u) % verts);
            ibRaw[t * 3u + 2u] = static_cast<std::uint16_t>((t + 2u) % verts);
        }

        D3D11_BUFFER_DESC vbd{};
        vbd.ByteWidth = static_cast<UINT>(vbRaw.size());
        vbd.Usage = D3D11_USAGE_IMMUTABLE;
        vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        D3D11_SUBRESOURCE_DATA vInit{vbRaw.data(), 0u, 0u};
        ComPtr<ID3D11Buffer> vb;
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&vbd, &vInit, vb.GetAddressOf())));

        D3D11_BUFFER_DESC ibd{};
        ibd.ByteWidth = static_cast<UINT>(ibRaw.size() * sizeof(std::uint16_t));
        ibd.Usage = D3D11_USAGE_IMMUTABLE;
        ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
        D3D11_SUBRESOURCE_DATA iInit{ibRaw.data(), 0u, 0u};
        ComPtr<ID3D11Buffer> ib;
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&ibd, &iInit, ib.GetAddressOf())));

        spans.push_back({vbd.ByteWidth, ibd.ByteWidth});
        bufs.push_back({std::move(vb), std::move(ib), vbd.ByteWidth, ibd.ByteWidth, stride, verts, tris, withUV, 16u,
                        baseX, uvVal});
    }

    // Budget 2048B forces 24 meshes into 2 chunks -> 2 Map() calls instead of 48!
    const auto plan = PlanBatchedReadback(spans, 2048u);
    REQUIRE(plan.chunks.size() == 2u);
    D3D11_BUFFER_DESC sd{};
    sd.ByteWidth = plan.maxChunkBytes;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Buffer> staging;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&sd, nullptr, staging.GetAddressOf())));

    snan::skse::ReadbackBudget budget;
    std::uint32_t mapCount = 0u;
    std::uint32_t decodedCount = 0u;
    for (const auto& chunk : plan.chunks) {
        for (std::size_t i = chunk.begin; i < chunk.end; ++i) {
            const D3D11_BOX vbBox{0u, 0u, 0u, bufs[i].vbBytes, 1u, 1u};
            ctx->CopySubresourceRegion(staging.Get(), 0u, plan.placements[i].vbOffset, 0u, 0u, bufs[i].vb.Get(), 0u,
                                       &vbBox);
            const D3D11_BOX ibBox{0u, 0u, 0u, bufs[i].ibBytes, 1u, 1u};
            ctx->CopySubresourceRegion(staging.Get(), 0u, plan.placements[i].ibOffset, 0u, 0u, bufs[i].ib.Get(), 0u,
                                       &ibBox);
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        REQUIRE(budget.Map(ctx.Get(), staging.Get(), mapped));
        ++mapCount;
        const auto* base = static_cast<const std::byte*>(mapped.pData);
        for (std::size_t i = chunk.begin; i < chunk.end; ++i) {
            DecodedShadowGeometry geo;
            bool failedVb = false;
            REQUIRE(DecodeShadowGeometryFromBytes(base + plan.placements[i].vbOffset, bufs[i].stride, bufs[i].verts,
                                                  bufs[i].needUV, bufs[i].uvOff, base + plan.placements[i].ibOffset,
                                                  bufs[i].tris, geo, failedVb));
            CHECK_FALSE(failedVb);
            REQUIRE(geo.vertices.size() == bufs[i].verts);
            REQUIRE(geo.indices.size() == bufs[i].tris * 3u);
            CHECK(geo.vertices[0].x == bufs[i].expectedX);
            if (bufs[i].needUV) {
                CHECK(std::abs(geo.vertices[0].u - bufs[i].expectedU) < 1e-2f);
                CHECK(std::abs(geo.vertices[0].v - 0.5f) < 1e-3f);
            }
            CHECK(geo.localSphere[3] > 0.0f);
            ++decodedCount;
        }
        ctx->Unmap(staging.Get(), 0u);
    }
    CHECK(mapCount == 2u);
    CHECK(decodedCount == kMeshes);

    // 3. Decode error attribution: NaN vertex -> failedVb=true; out-of-range index -> failedVb=false.
    {
        const float badVert[3] = {std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f};
        const std::uint16_t goodIdx[3] = {0u, 0u, 0u};
        DecodedShadowGeometry geo;
        bool failedVb = false;
        CHECK_FALSE(DecodeShadowGeometryFromBytes(reinterpret_cast<const std::byte*>(badVert), 12u, 1u, false, 0u,
                                                  reinterpret_cast<const std::byte*>(goodIdx), 1u, geo, failedVb));
        CHECK(failedVb);

        const float goodVert[3] = {1.f, 2.f, 3.f};
        const std::uint16_t badIdx[3] = {0u, 1u, 0u}; // index 1 >= vertexCount 1
        CHECK_FALSE(DecodeShadowGeometryFromBytes(reinterpret_cast<const std::byte*>(goodVert), 12u, 1u, false, 0u,
                                                  reinterpret_cast<const std::byte*>(badIdx), 1u, geo, failedVb));
        CHECK_FALSE(failedVb);
    }

    if (infoQueue) {
        std::uint64_t badMsgs = 0u;
        const UINT64 n = infoQueue->GetNumStoredMessages();
        for (UINT64 i = 0; i < n; ++i) {
            SIZE_T len = 0;
            if (SUCCEEDED(infoQueue->GetMessage(i, nullptr, &len)) && len > 0) {
                std::vector<std::uint8_t> storage(len);
                auto* msg = reinterpret_cast<D3D11_MESSAGE*>(storage.data());
                if (SUCCEEDED(infoQueue->GetMessage(i, msg, &len)) &&
                    msg->Severity <= D3D11_MESSAGE_SEVERITY_WARNING) {
                    ++badMsgs;
                }
            }
        }
        CHECK(badMsgs == 0u);
    }
}

TEST_CASE("BoundedGeoCache reuses geometry, drops detached pins immediately on prune, and enforces byte/entry caps",
          "[shadow-geo-cache]") {
    using snan::skse::shadow::BoundedGeoCache;
    using snan::skse::shadow::DecodedShadowGeometry;

    struct Key {
        std::uint64_t vb{}, ib{};
        bool needUV{};
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return static_cast<std::size_t>(k.vb * 1315423911ull ^ (k.ib << 7u) ^ static_cast<std::uint64_t>(k.needUV));
        }
    };
    auto makeGeo = [](std::size_t verts, std::size_t tris) {
        DecodedShadowGeometry g;
        g.vertices.resize(verts);
        g.indices.resize(tris * 3u);
        g.localSphere = {0.f, 0.f, 0.f, 10.f};
        return g;
    };

    BoundedGeoCache<Key, std::shared_ptr<int>, KeyHash> cache(/*maxEntries=*/4u, /*maxBytes=*/2048u);

    auto pinA = std::make_shared<int>(1);
    auto pinB = std::make_shared<int>(2);
    auto pinC = std::make_shared<int>(3);

    // Gen 1: populate A and B (both strongly pinned -> use_count == 2).
    cache.BeginGeneration();
    REQUIRE(cache.Find({1u, 10u, false}) == nullptr);
    REQUIRE(cache.Insert({1u, 10u, false}, pinA, makeGeo(10u, 8u)) != nullptr);
    REQUIRE(cache.Insert({2u, 20u, false}, pinB, makeGeo(10u, 8u)) != nullptr);
    CHECK(cache.Size() == 2u);
    CHECK(pinA.use_count() == 2);
    CHECK(pinB.use_count() == 2);
    // Distinct needUV key must NOT collide with UV-less entry!
    CHECK(cache.Find({1u, 10u, true}) == nullptr);
    CHECK(cache.PruneUnseen() == 0u);

    // Gen 2: A stays in active grid (cache hit!), B detached (unseen), C attaches -> PruneUnseen drops B immediately!
    cache.BeginGeneration();
    const auto* hitA = cache.Find({1u, 10u, false});
    REQUIRE(hitA != nullptr);
    CHECK(hitA->vertices.size() == 10u);
    REQUIRE(cache.Insert({3u, 30u, false}, pinC, makeGeo(12u, 10u)) != nullptr);
    CHECK(cache.PruneUnseen() == 1u);
    CHECK(cache.Size() == 2u);
    CHECK(pinA.use_count() == 2);
    CHECK(pinB.use_count() == 1); // detached cell GPU buffer pin released immediately!
    CHECK(pinC.use_count() == 2);

    // Cap enforcement & non-thrashing over-cap behavior (Opus M4 regression):
    // Even at 1.25x and 2.0x capacity, repeated rebuilds MUST keep >= cap/scene hit rate (never 0%!).
    cache.Clear();
    CHECK(pinA.use_count() == 1);
    CHECK(pinC.use_count() == 1);
    {
        // Cap = 4 entries / 2048 bytes; each mesh is ~592 bytes (3 fit under 2048 bytes).
        // Simulate a 6-mesh scene (2.0x cap) rebuilt 3 times in the same scan order.
        std::vector<std::shared_ptr<int>> pins;
        for (int i = 0; i < 6; ++i) pins.push_back(std::make_shared<int>(100 + i));
        for (int gen = 0; gen < 3; ++gen) {
            cache.BeginGeneration();
            int hits = 0;
            for (std::uint64_t i = 0; i < 6; ++i) {
                const Key k{100u + i, 200u + i, false};
                if (cache.Find(k) != nullptr) {
                    ++hits;
                } else {
                    (void)cache.Insert(k, pins[i], makeGeo(20u, 16u));
                }
                CHECK(cache.Bytes() <= 2048u);
                CHECK(cache.Size() <= 4u);
            }
            (void)cache.PruneUnseen();
            if (gen >= 1) {
                CHECK(hits == 3); // 3/6 = 50% hit rate preserved every rebuild (never drops to 0%!)
            }
        }
        // Detach mesh 0, attach mesh 6 -> PruneUnseen immediately frees slot 0 for mesh 6 on next rebuild!
        cache.BeginGeneration();
        for (std::uint64_t i = 1; i < 7; ++i) {
            const Key k{100u + i, 200u + i, false};
            if (!cache.Find(k))
                (void)cache.Insert(k, std::make_shared<int>(200 + static_cast<int>(i)), makeGeo(20u, 16u));
        }
        CHECK(cache.PruneUnseen() == 1u);
        CHECK(pins[0].use_count() == 1); // detached pin released immediately!
    }

    // Clear releases every remaining pin immediately (worldspace change / shutdown).
    cache.Clear();
    CHECK(cache.Size() == 0u);
    CHECK(cache.Bytes() == 0u);
}

TEST_CASE("Config LockBenchmarkMode clears all 4 Track A shadow flags and MultiViewCull participates in BenchmarkPreset",
          "[config][shadow-m3]") {
    Config def;
    CHECK_FALSE(def.naniteShadowLod);
    CHECK_FALSE(def.naniteShadowSwRaster);
    CHECK_FALSE(def.naniteVsmPageCache);
    CHECK_FALSE(def.multiViewCull);
    const auto baseHash = def.BenchmarkPreset();

    Config mv = def;
    mv.multiViewCull = true;
    CHECK(mv.BenchmarkPreset() != baseHash);
    Config mvErr = mv;
    mvErr.naniteShadowErrorTexels = 2.0f;
    CHECK(mvErr.BenchmarkPreset() != mv.BenchmarkPreset());

    Config all = def;
    all.naniteShadowLod = true;
    all.naniteShadowSwRaster = true;
    all.naniteVsmPageCache = true;
    all.multiViewCull = true;
    all.naniteBitstreamCompression = true;
    all.snanV2Format = true;
    all.compressedVramPool = true;
    all.LockBenchmarkMode(true);
    CHECK_FALSE(all.naniteShadowLod);
    CHECK_FALSE(all.naniteShadowSwRaster);
    CHECK_FALSE(all.naniteVsmPageCache);
    CHECK_FALSE(all.multiViewCull);
    CHECK_FALSE(all.naniteBitstreamCompression);
    CHECK_FALSE(all.snanV2Format);
    CHECK_FALSE(all.compressedVramPool);
    CHECK(all.BenchmarkPreset() == baseHash);
}

TEST_CASE("ResolveShadowDepthTargetIndex and CanDeferMultiViewCascade handle kSHADOWMAPS_ESRAM, array slices, sub-quadrants, and ENB guard",
          "[shadow-m3][shadow-m3-defer]") {
    using snan::skse::shadow::CanDeferMultiViewCascade;
    using snan::skse::shadow::MultiViewDeferCheck;
    using snan::skse::shadow::MultiViewDeferredSlot;
    using snan::skse::shadow::ResolveShadowDepthTargetIndex;

    constexpr std::int32_t kEsram = 2;      // RE::RENDER_TARGETS_DEPTHSTENCIL::kSHADOWMAPS_ESRAM
    constexpr std::int32_t kShadowMaps = 4; // RE::RENDER_TARGETS_DEPTHSTENCIL::kSHADOWMAPS
    constexpr std::int32_t kTotalSse = 12;

    // 1. Target index resolution: directional descriptor uses kSHADOWMAPS_ESRAM (2), local uses kSHADOWMAPS (4).
    CHECK(ResolveShadowDepthTargetIndex(true, kEsram, true, kEsram, kShadowMaps, kTotalSse) == kEsram);
    CHECK(ResolveShadowDepthTargetIndex(true, kShadowMaps, false, kEsram, kShadowMaps, kTotalSse) == kShadowMaps);
    CHECK(ResolveShadowDepthTargetIndex(false, -1, true, kEsram, kShadowMaps, kTotalSse) == kEsram);
    CHECK(ResolveShadowDepthTargetIndex(false, -1, false, kEsram, kShadowMaps, kTotalSse) == kShadowMaps);
    // Out-of-bounds matched descriptor target must fail safely (-1 -> matchesDescriptorTarget=false).
    CHECK(ResolveShadowDepthTargetIndex(true, -1, true, kEsram, kShadowMaps, kTotalSse) == -1);
    CHECK(ResolveShadowDepthTargetIndex(true, kTotalSse, true, kEsram, kShadowMaps, kTotalSse) == -1);
    CHECK(ResolveShadowDepthTargetIndex(true, 99, true, kEsram, kShadowMaps, kTotalSse) == -1);

    const int dummyTexA = 1;
    const int dummyTexB = 2;

    // 2. Non-ENB 4-slice Texture2DArray on kSHADOWMAPS_ESRAM (e.g. 2048x2048 slices 0..3): all 4 defer!
    std::vector<MultiViewDeferredSlot> slots;
    for (std::uint32_t slice = 0; slice < 4u; ++slice) {
        MultiViewDeferCheck c{};
        c.isDirectional = true;
        c.multiViewEnabled = true;
        c.matchesDescriptorTarget = true;
        c.isSingleArraySliceTarget = true;
        c.resource = &dummyTexA;
        c.firstSlice = slice;
        c.rect = {0, 0, 2048, 2048};
        REQUIRE(CanDeferMultiViewCascade(c, slots));
        slots.push_back({c.resource, c.firstSlice, c.rect});
    }
    // 5th cascade exceeds maxDeferred (4), and duplicate slice overlaps.
    {
        MultiViewDeferCheck c5{true, true, false, false, true, false, true, &dummyTexA, 4u, {0, 0, 2048, 2048}};
        CHECK_FALSE(CanDeferMultiViewCascade(c5, slots));
        std::span<const MultiViewDeferredSlot> firstTwo{slots.data(), 2u};
        MultiViewDeferCheck dupSlice{true, true, false, false, true, false, true, &dummyTexA, 1u, {0, 0, 2048, 2048}};
        CHECK_FALSE(CanDeferMultiViewCascade(dupSlice, firstTwo));
    }

    // 3. Non-ENB 2x2 2D atlas proper sub-quadrants on slice 0: all 4 defer, overlapping rect rejected.
    slots.clear();
    const std::array<snan::skse::shadow::MultiViewRect, 4> quads{{
        {0, 0, 1024, 1024},
        {1024, 0, 2048, 1024},
        {0, 1024, 1024, 2048},
        {1024, 1024, 2048, 2048},
    }};
    for (const auto& q : quads) {
        MultiViewDeferCheck c{true, true, false, false, true, true, false, &dummyTexB, 0u, q};
        REQUIRE(CanDeferMultiViewCascade(c, slots));
        slots.push_back({c.resource, c.firstSlice, c.rect});
    }
    {
        std::span<const MultiViewDeferredSlot> firstOne{slots.data(), 1u};
        MultiViewDeferCheck overlap{true, true, false, false, true, true, false, &dummyTexB, 0u, {512, 512, 1536, 1536}};
        CHECK_FALSE(CanDeferMultiViewCascade(overlap, firstOne));
    }

    // 4. ENB guard, single-slice full-DSV target, mismatched target, non-directional, nested, disabled, null resource.
    MultiViewDeferCheck base{true, true, false, false, true, false, true, &dummyTexA, 0u, {0, 0, 2048, 2048}};
    CHECK(CanDeferMultiViewCascade(base, {}));
    { auto c = base; c.isEnb = true; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
    { auto c = base; c.isSingleArraySliceTarget = false; c.isProperSubRect = false; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
    { auto c = base; c.matchesDescriptorTarget = false; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
    { auto c = base; c.isDirectional = false; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
    { auto c = base; c.multiViewEnabled = false; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
    { auto c = base; c.isNestedCascade = true; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
    { auto c = base; c.resource = nullptr; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
    { auto c = base; c.rect = {0, 0, 0, 2048}; CHECK_FALSE(CanDeferMultiViewCascade(c, {})); }
}

TEST_CASE("Track 8 M0: GpuBvhMinClusters config, paired-benchmark LockBenchmarkMode parity, and FeatureStateSnapshot observability",
          "[config][default-on-polish]") {
    const auto shipped = Config::Load(std::filesystem::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini");
    REQUIRE(shipped);
    CHECK_FALSE(shipped->softwareRaster);
    CHECK_FALSE(shipped->softwareRasterMasked);
    CHECK_FALSE(shipped->unifiedVisBuffer);
    CHECK_FALSE(shipped->streamedMaterials);
    CHECK_FALSE(shipped->gpuBvhCull);
    CHECK(shipped->gpuBvhMinClusters == 64u);
    CHECK_FALSE(shipped->compactStreamingPool);
    CHECK_FALSE(shipped->naniteShadowLod);

    namespace fs = std::filesystem;
    const auto ini = fs::temp_directory_path() / ("t8-m0-cfg-" + std::to_string(GetCurrentProcessId()) + ".ini");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove(path, ec); }
    } cleanup{ini};
    auto load = [&](std::string_view text) {
        std::ofstream(ini) << "[SkyrimNanite]\n" << text << "\n";
        auto cfg = Config::Load(ini);
        REQUIRE(cfg);
        return *cfg;
    };
    CHECK(load("").gpuBvhMinClusters == 64u);
    CHECK(load("GpuBvhMinClusters=0").gpuBvhMinClusters == 0u);
    CHECK(load("GpuBvhMinClusters=128").gpuBvhMinClusters == 128u);
    CHECK(load("GpuBvhMinClusters=-10").gpuBvhMinClusters == 0u);
    CHECK(load("GpuBvhMinClusters=99999").gpuBvhMinClusters == 4096u);

    // GpuBvhMinClusters only affects BenchmarkPreset when GpuBvhCull=true (100% default-OFF parity).
    const auto baseHash = load("").BenchmarkPreset();
    CHECK(load("GpuBvhMinClusters=128").BenchmarkPreset() == baseHash);
    const auto bvh64 = load("GpuBvhCull=true\nGpuBvhMinClusters=64").BenchmarkPreset();
    const auto bvh0 = load("GpuBvhCull=true\nGpuBvhMinClusters=0").BenchmarkPreset();
    const auto bvh128 = load("GpuBvhCull=true\nGpuBvhMinClusters=128").BenchmarkPreset();
    CHECK(bvh64 != baseHash);
    CHECK(bvh0 != bvh64);
    CHECK(bvh128 != bvh64);
    CHECK(bvh0 != bvh128);

    // Paired passive-vs-candidate benchmark contract: LockBenchmarkMode(true) preserves BenchmarkPreset()
    // across all graduating parity flags so compare_independent.py paired_launches() matches.
    for (const char* setting : {
             "SoftwareRaster=true",
             "SoftwareRaster=true\nSoftwareRasterMasked=true",
             "SoftwareRaster=true\nForceSM5Raster=true",
             "UnifiedVisBuffer=true",
             "StreamedMaterials=true",
             "GpuBvhCull=true\nGpuBvhMinClusters=64",
             "GpuBvhCull=true\nGpuBvhMinClusters=128",
             "CompactStreamingPool=true",
         }) {
        Config cand = load(setting);
        Config passive = cand;
        cand.LockBenchmarkMode(false);
        passive.LockBenchmarkMode(true);
        INFO("setting=" << setting);
        CHECK_FALSE(passive.enabled);
        CHECK(passive.BenchmarkPreset() == cand.BenchmarkPreset());
    }

    // FeatureStateSnapshot equality catches raster backend changes (Coverage vs SM5), error texels, and point/spot shadows.
    {
        FeatureStateSnapshot a{};
        FeatureStateSnapshot b = a;
        CHECK(a == b);
        b.activeSw = true;
        b.activeRasterBackend = static_cast<std::uint8_t>(snan::viewer::RasterBackend::Coverage);
        FeatureStateSnapshot c = b;
        c.activeRasterBackend = static_cast<std::uint8_t>(snan::viewer::RasterBackend::Sm5);
        CHECK(b != c);
        CHECK(std::string_view(b.ActiveRasterModeName()) == "Coverage");
        CHECK(std::string_view(c.ActiveRasterModeName()) == "SM5");
        FeatureStateSnapshot d = a;
        d.reqShadowErrorTexels = 2.0f;
        CHECK(d != a);
        FeatureStateSnapshot e = a;
        e.reqPointSpotShadowBatch = true;
        CHECK(e != a);

        // N7: verify true active states for SunDAG, ShadowSW/VSM/MV, and GpuBvh format & compare distinctly.
        FeatureStateSnapshot activeAll = a;
        activeAll.activeSunDag = true;
        activeAll.activeShadowBatcher = true;
        activeAll.activeShadowDag = true;
        activeAll.activeShadowSw = true;
        activeAll.activeShadowVsm = true;
        activeAll.activeMultiView = true;
        activeAll.readyGpuBvh = true;
        activeAll.activeGpuBvh = true;
        CHECK(activeAll != a);
        const auto activeTxt = activeAll.Format();
        CHECK(activeTxt.find("sunDag=1") != std::string::npos);
        CHECK(activeTxt.find("shSw=1") != std::string::npos);
        CHECK(activeTxt.find("shVsm=1") != std::string::npos);
        CHECK(activeTxt.find("shMv=1") != std::string::npos);
        CHECK(activeTxt.find("bvh=1(rdy=1,min=0)") != std::string::npos);
    }

    // Live WARP backend reports both requested and true executed active states (never conflating compiled with active).
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                       D3D11_SDK_VERSION, &dev, nullptr, &ctx)));
    NaniteRuntimeBackend backend(std::filesystem::path(PROJECT_ROOT) / "src/viewer");
    Config initCfg{};
    backend.OnDeviceReady(dev.Get(), ctx.Get(), initCfg);
    const auto offSnap = backend.DescribeFeatureState(initCfg);
    CHECK_FALSE(offSnap.reqSwMasked);
    CHECK_FALSE(offSnap.activeSwMasked);
    CHECK_FALSE(offSnap.reqGpuBvh);
    CHECK_FALSE(offSnap.activeGpuBvh);
    CHECK(offSnap.reqGpuBvhMinClusters == 64u);
    CHECK(offSnap.activeGpuBvhMinClusters == 0u);
    const auto offText = offSnap.Format();
    CHECK(offText.find("req(") != std::string::npos);
    CHECK(offText.find("active(") != std::string::npos);
    CHECK(offText.find("bvhMin=64") != std::string::npos);
    CHECK(offText.find("min=0") != std::string::npos);

    // Requesting features without active execution keeps active* false (including shVsm/shSw/sunDag).
    Config reqCfg = initCfg;
    reqCfg.softwareRaster = true;
    reqCfg.softwareRasterMasked = true;
    reqCfg.gpuBvhCull = true;
    reqCfg.gpuBvhMinClusters = 128u;
    reqCfg.compactStreamingPool = true;
    reqCfg.naniteShadowLod = true;
    reqCfg.naniteShadowSwRaster = true;
    reqCfg.naniteVsmPageCache = true;
    reqCfg.multiViewCull = true;
    const auto mismatchSnap = backend.DescribeFeatureState(reqCfg);
    CHECK(mismatchSnap.reqSwMasked);
    CHECK_FALSE(mismatchSnap.activeSwMasked);
    CHECK(mismatchSnap.reqGpuBvh);
    CHECK_FALSE(mismatchSnap.activeGpuBvh);
    CHECK(mismatchSnap.reqGpuBvhMinClusters == 128u);
    CHECK(mismatchSnap.activeGpuBvhMinClusters == 0u);
    CHECK(mismatchSnap.reqCompactPool);
    CHECK_FALSE(mismatchSnap.activeCompactPool);
    CHECK(mismatchSnap.reqShadowLod);
    CHECK_FALSE(mismatchSnap.activeShadowDag);
    CHECK_FALSE(mismatchSnap.activeSunDag);
    CHECK_FALSE(mismatchSnap.activeShadowSw);
    CHECK_FALSE(mismatchSnap.activeShadowVsm);
    CHECK_FALSE(mismatchSnap.activeMultiView);
    CHECK(mismatchSnap != offSnap);
    const auto tCold0 = std::chrono::steady_clock::now();
    backend.OnConfigReloaded(reqCfg);
    const double coldQueueMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tCold0).count();
    // Coarse regression guard catching synchronous FXC stalls (~6-7 s); G3's <= 2 ms budget is audited via the logged timing value below.
    CHECK(coldQueueMs < 100.0);
    std::printf("[Track8M2] cold_async_sw_masked_queue_ms=%.3f\n", coldQueueMs);

    // Verify true active shadow batcher & Cluster-DAG state once a shadow scene is uploaded.
    snan::ShadowMeshData quad{};
    quad.vertices = {
        {-10.f, -10.f, 0.f, 0.f, 0.f},
        { 10.f, -10.f, 0.f, 1.f, 0.f},
        { 10.f,  10.f, 0.f, 1.f, 1.f},
        {-10.f,  10.f, 0.f, 0.f, 1.f},
    };
    quad.indices = {0u, 1u, 2u, 0u, 2u, 3u};
    snan::ShadowInstanceData inst{};
    inst.meshIndex = 0u;
    inst.worldRow0 = {1.f, 0.f, 0.f, 0.f};
    inst.worldRow1 = {0.f, 1.f, 0.f, 0.f};
    inst.worldRow2 = {0.f, 0.f, 1.f, 0.f};
    inst.worldSphere = {0.f, 0.f, 0.f, 20.f};
    backend.OnActiveShadowSceneChanged({quad}, {inst}, true);
    REQUIRE(backend.WaitForPendingShadowDagForTests());
    Config shadowOn = initCfg;
    shadowOn.enableShadowCascadeBatching = true;
    shadowOn.naniteShadowLod = true;
    const auto shadowSnap = backend.DescribeFeatureState(shadowOn);
    CHECK(shadowSnap.activeShadowBatcher);
    CHECK(shadowSnap.activeShadowDag);
    CHECK_FALSE(shadowSnap.activeShadowSw);
    CHECK_FALSE(shadowSnap.activeShadowVsm);
    CHECK_FALSE(shadowSnap.activeMultiView);
    CHECK(shadowSnap != offSnap);
    backend.OnActiveShadowSceneCleared();

    // Track 8 M1: async SW_MASKED off-thread precompile (zero render-thread compile hitch) + ShouldLogParityStateChange hysteresis (L3).
    {
        Config swCfg = initCfg;
        swCfg.softwareRaster = true;
        swCfg.softwareRasterMasked = true;
        const auto t0 = std::chrono::steady_clock::now();
        backend.OnConfigReloaded(swCfg, 42u);
        const auto t1 = std::chrono::steady_clock::now();
        const double reloadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        // Coarse regression guard catching synchronous FXC stalls (~6-7 s); G3's <= 2 ms budget is audited via the logged timing value below.
        CHECK(reloadMs < 100.0);
        const auto pendSnap = backend.DescribeFeatureState(swCfg, 42u);
        // Either still pending off-thread or already finished if cached, never crashing.
        REQUIRE(backend.WaitForPendingSwRasterForTests());
        const double waitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        std::printf("[Track8M2] async_sw_masked_reload_ms=%.3f offthread_wait_ms=%.3f\n", reloadMs, waitMs);
        const auto doneSnap = backend.DescribeFeatureState(swCfg, 42u);
        CHECK_FALSE(doneSnap.pendingSwMasked);
        (void)pendSnap;

        // L3: pure ShouldLogParityStateChange hysteresis tests.
        FeatureStateSnapshot base{};
        base.reqSw = true;
        base.activeSw = true;
        base.activeRasterBackend = static_cast<std::uint8_t>(snan::viewer::RasterBackend::Coverage);
        base.reqShadowBatch = true;
        base.reqShadowLod = true;
        base.reqShadowSw = true;
        base.reqShadowVsm = true;
        base.activeShadowBatcher = true;
        base.activeShadowDag = true;
        base.activeShadowSw = true;
        base.activeShadowVsm = true;

        std::uint32_t shStreak = 0u, rasStreak = 0u;
        // Transient VSM clean-cache drop (shSw 1->0) does not spam for <120 frames, then logs at frame 120.
        FeatureStateSnapshot vsmHit = base;
        vsmHit.activeShadowSw = false;
        for (int i = 0; i < 119; ++i) {
            CHECK_FALSE(ShouldLogParityStateChange(base, vsmHit, shStreak, rasStreak, 120u, 30u));
        }
        CHECK(ShouldLogParityStateChange(base, vsmHit, shStreak, rasStreak, 120u, 30u));
        // 0->1 activation logs immediately!
        CHECK(ShouldLogParityStateChange(vsmHit, base, shStreak, rasStreak, 120u, 30u));
        // Coverage <-> SM5 boundary jitter suppressed for <30 frames, logs at frame 30; NVAPI change logs immediately.
        FeatureStateSnapshot sm5 = base;
        sm5.activeRasterBackend = static_cast<std::uint8_t>(snan::viewer::RasterBackend::Sm5);
        for (int i = 0; i < 29; ++i) {
            CHECK_FALSE(ShouldLogParityStateChange(base, sm5, shStreak, rasStreak, 120u, 30u));
        }
        CHECK(ShouldLogParityStateChange(base, sm5, shStreak, rasStreak, 120u, 30u));
        FeatureStateSnapshot nvapi = base;
        nvapi.activeRasterBackend = static_cast<std::uint8_t>(snan::viewer::RasterBackend::Nvapi);
        nvapi.activeNvapi = true;
        CHECK(ShouldLogParityStateChange(base, nvapi, shStreak, rasStreak, 120u, 30u));
    }

    backend.OnShutdown();
}

TEST_CASE("EarlySuppressTable enforces camera, frustum, alpha-group, and wait-free snapshot invariants",
          "[active-cell][early-suppress]") {
    using namespace snan::skse::early_suppress;
    EarlySuppressTable tbl;
    const int worldCamTag = 1, shadowCamTag = 2, reflCamTag = 3;
    const void* worldCam = &worldCamTag;
    const void* shadowCam = &shadowCamTag;
    const void* reflCam = &reflCamTag;

    const std::array<std::uintptr_t, 4> ptrs{0x1000u, 0x2000u, 0x3500u, 0x9000u};
    const void* hitA = reinterpret_cast<const void*>(ptrs[0]);
    const void* hitB = reinterpret_cast<const void*>(ptrs[2]);
    const void* missLow = reinterpret_cast<const void*>(0x0800u);
    const void* missMid = reinterpret_cast<const void*>(0x2500u);
    const void* missHigh = reinterpret_cast<const void*>(0x9008u);

    // Unarmed / unpublished rejects everything.
    CHECK_FALSE(tbl.IsArmed());
    CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));

    tbl.PublishSnapshot(ptrs);
    CHECK_FALSE(tbl.IsArmed()); // Still disarmed until camera is published.
    CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));

    // Arm for 16:9 main camera.
    tbl.ArmCamera(worldCam, true);
    CHECK(tbl.IsArmed());
    CHECK(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK(tbl.ShouldSuppress(hitB, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(missLow, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(missMid, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(missHigh, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(nullptr, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));

    // Shadow cameras, water reflections, alpha groups, virtual-append, ortho, and 1:1 cubemap frustums stay native.
    CHECK_FALSE(tbl.ShouldSuppress(hitA, shadowCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(hitA, reflCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, 0, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, -1, true, -1.77f, 1.77f, 1.0f, -1.0f, false));
    CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, true));
    CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.0f, 1.0f, 1.0f, -1.0f, false));

    // On a genuine 1:1 square viewport, nonSquareViewport=false allows square perspective frustum.
    tbl.ArmCamera(worldCam, false);
    CHECK(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.0f, 1.0f, 1.0f, -1.0f, false));

    // Disarm / Clear / ring turnover.
    tbl.Disarm();
    CHECK_FALSE(tbl.IsArmed());
    CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));

    for (std::uintptr_t epoch = 0; epoch < 8u; ++epoch) {
        const std::array<std::uintptr_t, 2> next{0x10000u + epoch * 0x100u, 0x20000u + epoch * 0x100u};
        tbl.PublishSnapshot(next);
        tbl.ArmCamera(worldCam, true);
        CHECK(tbl.ShouldSuppress(reinterpret_cast<const void*>(next[0]), worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
        CHECK_FALSE(tbl.ShouldSuppress(hitA, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
        tbl.Disarm();
    }
    tbl.Clear();
    CHECK_FALSE(tbl.IsArmed());

    // Multi-threaded concurrent worker-reader test modeling the exact frame-boundary contract:
    // publish while workers are quiesced between frames, then hammer ShouldSuppress concurrently across
    // 4 threads with both published hits and never-published sentinels across 8 ring-buffer epochs.
    std::vector<std::uintptr_t> stressPtrsA, stressPtrsB;
    for (std::uintptr_t i = 0; i < 512u; ++i) {
        stressPtrsA.push_back(0x40000u + i * 0x40u);
        stressPtrsB.push_back(0x80000u + i * 0x40u);
    }
    const void* neverPublishedLo = reinterpret_cast<const void*>(0x10000u);
    const void* neverPublishedMid = reinterpret_cast<const void*>(0x40020u);
    const void* neverPublishedHi = reinterpret_cast<const void*>(0xF0000u);
    std::uint64_t totalHits = 0, totalFalsePositives = 0;
    for (int frame = 0; frame < 8; ++frame) {
        const auto& active = (frame & 1) ? stressPtrsB : stressPtrsA;
        const auto& inactive = (frame & 1) ? stressPtrsA : stressPtrsB;
        tbl.Disarm();
        tbl.PublishSnapshot(active);
        tbl.ArmCamera(worldCam, true);
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<std::uint64_t> frameHits{0}, frameFalsePos{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                std::uint64_t localHit = 0, localFp = 0;
                for (std::size_t iter = 0; iter < 512u; ++iter) {
                    const std::size_t idx = (iter + static_cast<std::size_t>(t) * 37u) % active.size();
                    const void* hitPtr = reinterpret_cast<const void*>(active[idx]);
                    const void* missPtr = reinterpret_cast<const void*>(inactive[idx]);
                    if (tbl.ShouldSuppress(hitPtr, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false))
                        ++localHit;
                    if (tbl.ShouldSuppress(missPtr, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false) ||
                        tbl.ShouldSuppress(neverPublishedLo, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false) ||
                        tbl.ShouldSuppress(neverPublishedMid, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false) ||
                        tbl.ShouldSuppress(neverPublishedHi, worldCam, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false)) {
                        ++localFp;
                    }
                }
                frameHits.fetch_add(localHit, std::memory_order_relaxed);
                frameFalsePos.fetch_add(localFp, std::memory_order_relaxed);
            });
        }
        while (ready.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();
        totalHits += frameHits.load();
        totalFalsePositives += frameFalsePos.load();
    }
    tbl.Disarm();
    CHECK(totalHits == 8u * 4u * 512u);
    CHECK(totalFalsePositives == 0u);
}

TEST_CASE("NativeNearShadows normalizes row/col, abs/rel, NDC Y-flip, atlas-port, and Texture2DArray shadow cascades",
          "[active-cell][near-shadows]") {
    using namespace snan::viewer;
    const auto nearEq = [](double a, double b, double tol = 1e-3) { return std::abs(a - b) <= tol; };
    // Far-from-origin camera to prove double-precision posAdjust folding.
    const DirectX::XMFLOAT3 posAdjust{120000.0f, -90000.0f, 4000.0f};
    const DirectX::XMFLOAT3 eyeWorld{120000.0f, -90000.0f, 4000.0f};
    const DirectX::XMFLOAT3 camForward{0.0f, 1.0f, 0.0f};

    // Orthographic cascade covering 4000x4000 units around (120000, -89000, 4000) -> UV [u0,u1]x[v0,v1], depth [0,1].
    auto makeRowAbsUvMat = [&](float u0, float u1, float v0, float v1) {
        const float invW = (u1 - u0) / 4000.0f;
        const float invH = (v1 - v0) / 4000.0f;
        const float invD = 1.0f / 8000.0f;
        DirectX::XMFLOAT4X4 m{};
        m.m[0][0] = invW;
        m.m[1][1] = invH;
        m.m[2][2] = invD;
        m.m[3][0] = (u0 + u1) * 0.5f - 120000.0f * invW;
        m.m[3][1] = (v0 + v1) * 0.5f - (-89000.0f) * invH;
        m.m[3][2] = 0.5f - 4000.0f * invD;
        m.m[3][3] = 1.0f;
        return m;
    };

    // 1. Texture2DArray cascade (CS Bottled 2.0.17 style), row-vector absolute world matrix.
    {
        const auto m = makeRowAbsUvMat(0.0f, 1.0f, 0.0f, 1.0f);
        const auto c = BuildNativeNearShadowCascade(m, 0, 2048, 0, 2048, 2048u, 2048u, true, 1u,
                                                    0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        REQUIRE(c.valid);
        CHECK_FALSE(c.wasTransposed);
        CHECK(c.wasAbsolute);
        CHECK(c.arraySlice == 1u);
        CHECK(nearEq(c.texelWorldSize, 4000.0 / 2048.0, 0.05));
        const auto v = near_shadow_detail::TransformRowVecD(0.0, 1000.0, 0.0, c.relToLight);
        CHECK(nearEq(v.x, 0.5));
        CHECK(nearEq(v.y, 0.5));
        CHECK(nearEq(v.z, 0.5));
    }

    // 2. Camera-relative matrix (wasAbsolute == false) keeps relToLight without folding posAdjust.
    {
        const float invW = 1.0f / 4000.0f;
        const float invD = 1.0f / 8000.0f;
        DirectX::XMFLOAT4X4 mRel{};
        mRel.m[0][0] = invW;
        mRel.m[1][1] = invW;
        mRel.m[2][2] = invD;
        mRel.m[3][0] = 0.5f;
        mRel.m[3][1] = 0.5f - 1000.0f * invW;
        mRel.m[3][2] = 0.5f;
        mRel.m[3][3] = 1.0f;
        const auto c = BuildNativeNearShadowCascade(mRel, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                    0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        REQUIRE(c.valid);
        CHECK_FALSE(c.wasAbsolute);
        const auto v = near_shadow_detail::TransformRowVecD(0.0, 1000.0, 0.0, c.relToLight);
        CHECK(nearEq(v.x, 0.5));
        CHECK(nearEq(v.y, 0.5));
        CHECK(nearEq(v.z, 0.5));
    }

    // 3. Column-vector transposed matrix auto-detection.
    {
        const auto m = near_shadow_detail::Transpose4x4(makeRowAbsUvMat(0.0f, 1.0f, 0.0f, 1.0f));
        const auto c = BuildNativeNearShadowCascade(m, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                    0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        REQUIRE(c.valid);
        CHECK(c.wasTransposed);
        const auto v = near_shadow_detail::TransformRowVecD(0.0, 1000.0, 0.0, c.relToLight);
        CHECK(nearEq(v.x, 0.5));
        CHECK(nearEq(v.y, 0.5));
    }

    // 4. NDC [-1, 1] matrix auto-detection + D3D11 Y-flip (v = -0.5*y + 0.5).
    {
        const float invW = 2.0f / 4000.0f; // maps 4000 world units across [-1, 1] (span = 2)
        const float invD = 1.0f / 8000.0f;
        DirectX::XMFLOAT4X4 mNdc{};
        mNdc.m[0][0] = invW;
        mNdc.m[1][1] = invW;
        mNdc.m[2][2] = invD;
        mNdc.m[3][0] = -120000.0f * invW;
        mNdc.m[3][1] = -(-89000.0f) * invW;
        mNdc.m[3][2] = 0.5f - 4000.0f * invD;
        mNdc.m[3][3] = 1.0f;
        const auto c = BuildNativeNearShadowCascade(mNdc, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                    0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        REQUIRE(c.valid);
        // rel = (1000, 2000, 0) -> NDC x=+0.5, y=+0.5 -> UV u=0.75, v=0.25 (Y flipped!).
        const auto v = near_shadow_detail::TransformRowVecD(1000.0, 2000.0, 0.0, c.relToLight);
        CHECK(nearEq(v.x, 0.75));
        CHECK(nearEq(v.y, 0.25));
        CHECK(nearEq(v.z, 0.5));
    }

    // 5. Texture2D 2x2 atlas with port ALREADY baked into lightTransform (quadrant [0.5..1.0, 0.0..0.5]).
    {
        const auto m = makeRowAbsUvMat(0.5f, 1.0f, 0.0f, 0.5f);
        const auto c = BuildNativeNearShadowCascade(m, 2048, 4096, 0, 2048, 4096u, 4096u, false, 0u,
                                                    0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        REQUIRE(c.valid);
        CHECK(c.portWasBaked);
        CHECK(c.uvBounds.x > 0.5f);
        CHECK(c.uvBounds.z < 1.0f);
        CHECK(c.uvBounds.y > 0.0f);
        CHECK(c.uvBounds.w < 0.5f);
        const auto v = near_shadow_detail::TransformRowVecD(0.0, 1000.0, 0.0, c.relToLight);
        CHECK(nearEq(v.x, 0.75));
        CHECK(nearEq(v.y, 0.25));
    }

    // 6. Texture2D 2x2 atlas with unbaked [0,1] lightTransform -> auto-remapped into quadrant [0.5..1.0, 0.5..1.0].
    {
        const auto m = makeRowAbsUvMat(0.0f, 1.0f, 0.0f, 1.0f);
        const auto c = BuildNativeNearShadowCascade(m, 2048, 4096, 2048, 4096, 4096u, 4096u, false, 0u,
                                                    0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        REQUIRE(c.valid);
        CHECK_FALSE(c.portWasBaked);
        const auto v = near_shadow_detail::TransformRowVecD(0.0, 1000.0, 0.0, c.relToLight);
        CHECK(nearEq(v.x, 0.75));
        CHECK(nearEq(v.y, 0.75));
    }

    // 7. Short endSplit (< 133.3) must not hit inverted clamp UB, and missing/mismatched orthoWidth must fail closed.
    {
        const auto okMat = makeRowAbsUvMat(0.0f, 1.0f, 0.0f, 1.0f);
        const auto shortSplit = BuildNativeNearShadowCascade(okMat, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                             0.0f, 80.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        CHECK(shortSplit.valid);
        // Missing orthoWidth (0.0f) fails closed — never guesses UV vs NDC from one probe point.
        CHECK_FALSE(BuildNativeNearShadowCascade(okMat, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                 0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 0.0f).valid);
        // Mismatched orthoWidth (span = 0.25 != 1.0, != 2.0) fails closed.
        CHECK_FALSE(BuildNativeNearShadowCascade(okMat, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                 0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 1000.0f).valid);
        DirectX::XMFLOAT4X4 bad{};
        bad.m[0][0] = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(BuildNativeNearShadowCascade(bad, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                 0.0f, 2000.0f, posAdjust, eyeWorld, camForward, 4000.0f).valid);
        CHECK_FALSE(BuildNativeNearShadowCascade(okMat, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                 0.0f, 0.0f, posAdjust, eyeWorld, camForward, 4000.0f).valid);

        NativeNearShadows ns{};
        NativeNearShadowCB cb{};
        FillNativeNearShadowCB(ns, 0.6f, cb);
        CHECK(cb.cascadeCount == 0u);

        int dummySrv1 = 1;
        ns.primarySrv = reinterpret_cast<ID3D11ShaderResourceView*>(&dummySrv1);
        ns.isTextureArray = true;
        ns.width = ns.height = 2048u;
        ns.cascadeCount = 1u;
        ns.maxSplitDistance = 3000.0f;
        ns.cascades[0] = BuildNativeNearShadowCascade(okMat, 0, 2048, 0, 2048, 2048u, 2048u, true, 0u,
                                                      0.0f, 3000.0f, posAdjust, eyeWorld, camForward, 4000.0f);
        ns.active = true;
        FillNativeNearShadowCB(ns, 0.65f, cb);
        CHECK(cb.cascadeCount == 1u);
        CHECK(cb.flags == 1u);
        CHECK(nearEq(cb.shadowMeta.x, 3000.0, 1e-2));
        CHECK(nearEq(cb.shadowMeta.y, 1.0 / 2048.0, 1e-6));
        CHECK(nearEq(cb.shadowMeta.w, 0.65, 1e-4));

        // 8. N1 regression: ENB dusk/night strength must stay 0 across the sun luma 0.25 cutoff (zero pop!),
        //    while non-ENB daytime computes a smooth physical sun share.
        const DirectX::XMFLOAT3 sunDir{0.0f, 0.866f, 0.5f};
        const DirectX::XMFLOAT3 skyAmb{0.15f, 0.15f, 0.15f};
        const DirectX::XMFLOAT3 gndAmb{0.10f, 0.10f, 0.10f};
        const DirectX::XMFLOAT3 duskSun{0.25f, 0.25f, 0.25f};
        const DirectX::XMFLOAT3 nightSun{0.19f, 0.19f, 0.19f};
        const DirectX::XMFLOAT3 daySun{1.2f, 1.15f, 1.0f};
        // Under ENB shading, screenShadow==0 at sun luma <= 0.25 must return 0 (no jump to ~0.44!).
        CHECK(ComputeNearShadowStrength(0.0f, true, sunDir, duskSun, skyAmb, gndAmb) == 0.0f);
        CHECK(ComputeNearShadowStrength(0.0f, true, sunDir, nightSun, skyAmb, gndAmb) == 0.0f);
        // Slightly above threshold: tiny positive screenShadow stays tiny (continuous across 0.25).
        CHECK(ComputeNearShadowStrength(0.0003f, true, sunDir, {0.26f, 0.26f, 0.26f}, skyAmb, gndAmb) < 0.001f);
        // Full daytime ENB shading scales screenShadow cleanly up to 0.72.
        CHECK(nearEq(ComputeNearShadowStrength(0.50f, true, sunDir, daySun, skyAmb, gndAmb), 0.575, 1e-4));
        // Non-ENB daytime falls back to physical sun share; horizon/night stays 0.
        CHECK(ComputeNearShadowStrength(0.0f, false, sunDir, daySun, skyAmb, gndAmb) > 0.4f);
        CHECK(ComputeNearShadowStrength(0.0f, false, {0.0f, 1.0f, 0.02f}, daySun, skyAmb, gndAmb) == 0.0f);
    }

    SECTION("Periodic admitted-only validity cadence stays <= 180 frames across fade-in, empty, and steady states") {
        CHECK(snan::skse::whitelist::ValidityPassIntervalFrames(0u, false) <= 180u);
        CHECK(snan::skse::whitelist::ValidityPassIntervalFrames(1u, false) <= 180u);
        CHECK(snan::skse::whitelist::ValidityPassIntervalFrames(24u, false) <= 180u);
        CHECK(snan::skse::whitelist::ValidityPassIntervalFrames(0u, true) <= 180u);
        CHECK(snan::skse::whitelist::ValidityPassIntervalFrames(1u, false) <
              snan::skse::whitelist::ValidityPassIntervalFrames(0u, false));
    }
}

TEST_CASE("SCREEN_SHADE_NEAR_SHADOWS applies near cascade shadows without double-darkening DistantSun on WARP",
          "[active-cell][near-shadows][warp]") {
    using namespace snan::viewer;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                        D3D11_SDK_VERSION, &dev, nullptr, &ctx)));

    const auto shaderPath = std::filesystem::path(PROJECT_ROOT) / "src/viewer/Shaders/NaniteComposite.hlsl";
    ComPtr<ID3DBlob> vsBlob, psBlob, errBlob;
    REQUIRE(SUCCEEDED(D3DCompileFromFile(shaderPath.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                         "VSFullscreen", "vs_5_0", D3DCOMPILE_WARNINGS_ARE_ERRORS, 0,
                                         &vsBlob, &errBlob)));
    const D3D_SHADER_MACRO macros[]{
        {"SCREEN_SHADE", "1"},
        {"COMPOSITE_NORMAL", "0"},
        {"SCREEN_SHADE_NEAR_SHADOWS", "1"},
        {nullptr, nullptr},
    };
    REQUIRE(SUCCEEDED(D3DCompileFromFile(shaderPath.c_str(), macros, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                         "PSScreenShade", "ps_5_0", D3DCOMPILE_WARNINGS_ARE_ERRORS, 0,
                                         &psBlob, &errBlob)));

    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs)));
    REQUIRE(SUCCEEDED(dev->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &ps)));

    constexpr UINT kW = 4u, kH = 4u;
    auto makeTex2D = [&](DXGI_FORMAT fmt, const void* init, UINT rowPitch, UINT bindFlags,
                         ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11ShaderResourceView>* srv = nullptr,
                         ComPtr<ID3D11RenderTargetView>* rtv = nullptr) {
        D3D11_TEXTURE2D_DESC d{};
        d.Width = kW;
        d.Height = kH;
        d.MipLevels = 1u;
        d.ArraySize = 1u;
        d.Format = fmt;
        d.SampleDesc.Count = 1u;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = bindFlags;
        D3D11_SUBRESOURCE_DATA sd{init, rowPitch, 0u};
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, init ? &sd : nullptr, &tex)));
        if (srv) REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), nullptr, srv->ReleaseAndGetAddressOf())));
        if (rtv) REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(tex.Get(), nullptr, rtv->ReleaseAndGetAddressOf())));
    };

    // Private reverse-Z depth: revZ = 15.0 / 400.0 = 0.0375 (foreground boulder at w = 400 units).
    std::array<float, kW * kH> distDepth;
    distDepth.fill(0.0375f);
    std::array<float, kW * kH> sceneDepth;
    sceneDepth.fill(0.9999f); // Native background far behind the boulder.
    std::array<std::array<float, 4>, kW * kH> distNormals;
    for (auto& n : distNormals) n = {0.5f, 0.5f, 1.0f, 1.0f}; // World +Z normal facing sun.
    // Near shadow atlas depth = 0.2 (< receiver light-space z = 0.5) => OCCLUDED by overhead tree!
    std::array<float, kW * kH> nearShadowDepth;
    nearShadowDepth.fill(0.20f);

    ComPtr<ID3D11Texture2D> outTex, stageTex, distDepthTex, sceneDepthTex, normalTex, nearAtlasTex;
    ComPtr<ID3D11RenderTargetView> outRtv;
    ComPtr<ID3D11ShaderResourceView> distDepthSrv, sceneDepthSrv, normalSrv, nearAtlasSrv;
    makeTex2D(DXGI_FORMAT_R32G32B32A32_FLOAT, nullptr, 0u, D3D11_BIND_RENDER_TARGET, outTex, nullptr, &outRtv);
    makeTex2D(DXGI_FORMAT_R32_FLOAT, distDepth.data(), kW * sizeof(float), D3D11_BIND_SHADER_RESOURCE, distDepthTex, &distDepthSrv);
    makeTex2D(DXGI_FORMAT_R32_FLOAT, sceneDepth.data(), kW * sizeof(float), D3D11_BIND_SHADER_RESOURCE, sceneDepthTex, &sceneDepthSrv);
    makeTex2D(DXGI_FORMAT_R32G32B32A32_FLOAT, distNormals.data(), kW * 16u, D3D11_BIND_SHADER_RESOURCE, normalTex, &normalSrv);
    makeTex2D(DXGI_FORMAT_R32_FLOAT, nearShadowDepth.data(), kW * sizeof(float), D3D11_BIND_SHADER_RESOURCE, nearAtlasTex, &nearAtlasSrv);

    D3D11_TEXTURE2D_DESC stDesc{};
    outTex->GetDesc(&stDesc);
    stDesc.Usage = D3D11_USAGE_STAGING;
    stDesc.BindFlags = 0u;
    stDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&stDesc, nullptr, &stageTex)));

    // Build simple perspective camera looking along +Y (w = rel.y = 400, revZ = 15 / w).
    struct alignas(16) CompositeCB {
        DirectX::XMFLOAT4X4 invViewProjRel{}, skyViewProjRel{}, skyCur{}, skyPrev{}, worldToView{};
        float viewportOrigin[2]{}, viewportSize[2]{}, maxDepth{1.f}, sourceScaleX{1.f}, sourceScaleY{1.f}, minDepth{0.f};
        DirectX::XMFLOAT4 lodWaterDepth{};
        std::uint32_t grassOnly{}, pad[3]{};
        DirectX::XMFLOAT4 screenShade{}, screenSun{}, privateDepth{};
        DirectX::XMFLOAT4 shadeSun[4]{};
        DirectX::XMFLOAT4 cellWaterEye{}, cellWaterDepth{};
    };
    static_assert(sizeof(CompositeCB) == 528u);

    const DirectX::XMMATRIX view = DirectX::XMMatrixLookToLH(
        DirectX::XMVectorZero(), DirectX::XMVectorSet(0.f, 1.f, 0.f, 0.f), DirectX::XMVectorSet(0.f, 0.f, 1.f, 0.f));
    const float zNear = 15.0f, zFar = 100000.0f;
    // Standard Z projection (Skyrim) and Reverse-Z projection (private).
    const DirectX::XMMATRIX projStd = DirectX::XMMatrixPerspectiveFovLH(DirectX::XM_PIDIV2, 1.0f, zNear, zFar);
    DirectX::XMFLOAT4X4 projRevF{};
    DirectX::XMStoreFloat4x4(&projRevF, projStd);
    projRevF.m[2][2] = -zNear / (zFar - zNear);
    projRevF.m[3][2] = (zNear * zFar) / (zFar - zNear);
    const DirectX::XMMATRIX vpStd = view * projStd;
    const DirectX::XMMATRIX vpRev = view * DirectX::XMLoadFloat4x4(&projRevF);
    DirectX::XMVECTOR det{};
    CompositeCB cb0{};
    DirectX::XMStoreFloat4x4(&cb0.invViewProjRel, DirectX::XMMatrixInverse(&det, vpRev));
    DirectX::XMStoreFloat4x4(&cb0.skyViewProjRel, vpStd);
    cb0.viewportSize[0] = static_cast<float>(kW);
    cb0.viewportSize[1] = static_cast<float>(kH);
    // Disable screen-space raymarch & AO so output isolates exact near-cascade darkening + DistantSun guard.
    cb0.screenShade = {0.0f, 0.0f, projStd.r[2].m128_f32[2], projStd.r[3].m128_f32[2]};
    cb0.screenSun = {0.0f, 0.0f, 1.0f, 2.0f};
    cb0.privateDepth = {projRevF.m[2][2], projRevF.m[3][2], 1.0f, 0.0f};
    // DistantSun maps any rel near (0, 400, 0) to clip (0, 0, 0.5).
    cb0.shadeSun[0] = {0.0f, 0.0f, 0.0f, 0.0f};
    cb0.shadeSun[1] = {0.0f, 0.0f, 0.0f, 0.0f};
    cb0.shadeSun[2] = {0.0f, 0.0f, 0.0f, 0.5f};
    cb0.shadeSun[3] = {1.0f, 0.0f, 0.01f, static_cast<float>(kW)};

    // NearShadowCB maps any rel near (0, 400, 0) to UV (0.5, 0.5), depth 0.5, strength = 0.60.
    NativeNearShadowCB cb1{};
    cb1.cascadeCount = 1u;
    cb1.flags = 0u;
    cb1.shadowMeta = {3000.0f, 1.0f / static_cast<float>(kW), 1.0f / static_cast<float>(kH), 0.60f};
    cb1.relToLight[0].m[3][0] = 0.5f;
    cb1.relToLight[0].m[3][1] = 0.5f;
    cb1.relToLight[0].m[3][2] = 0.5f;
    cb1.relToLight[0].m[3][3] = 1.0f;
    cb1.uvBounds[0] = {0.0f, 0.0f, 1.0f, 1.0f};
    cb1.cascadeParams[0] = {0.0f, 3000.0f, 1.0f, 0.0f};

    auto makeCb = [&](const void* data, UINT size, ComPtr<ID3D11Buffer>& buf) {
        D3D11_BUFFER_DESC bd{size, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0u, 0u, 0u};
        D3D11_SUBRESOURCE_DATA sd{data, 0u, 0u};
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, &sd, &buf)));
    };
    ComPtr<ID3D11Buffer> buf0, buf1;
    makeCb(&cb0, sizeof(cb0), buf0);
    makeCb(&cb1, sizeof(cb1), buf1);

    D3D11_SAMPLER_DESC cmpDesc{};
    cmpDesc.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
    cmpDesc.AddressU = cmpDesc.AddressV = cmpDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    cmpDesc.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
    cmpDesc.MaxLOD = D3D11_FLOAT32_MAX;
    ComPtr<ID3D11SamplerState> cmpSamp;
    REQUIRE(SUCCEEDED(dev->CreateSamplerState(&cmpDesc, &cmpSamp)));

    auto runWithDistantSunDepth = [&](float distantSunVal) -> float {
        std::array<float, kW * kH> dsData;
        dsData.fill(distantSunVal);
        D3D11_TEXTURE2D_DESC d{};
        d.Width = kW;
        d.Height = kH;
        d.MipLevels = 1u;
        d.ArraySize = 1u;
        d.Format = DXGI_FORMAT_R32_FLOAT;
        d.SampleDesc.Count = 1u;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA sd{dsData.data(), kW * sizeof(float), 0u};
        ComPtr<ID3D11Texture2D> dsTex;
        ComPtr<ID3D11ShaderResourceView> dsSrv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, &sd, &dsTex)));
        D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Format = DXGI_FORMAT_R32_FLOAT;
        srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        srvd.Texture2DArray.MipLevels = 1u;
        srvd.Texture2DArray.ArraySize = 1u;
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(dsTex.Get(), &srvd, &dsSrv)));

        const float clearVal[4]{1.0f, 1.0f, 1.0f, 1.0f};
        ctx->ClearRenderTargetView(outRtv.Get(), clearVal);
        ID3D11RenderTargetView* rtv = outRtv.Get();
        ctx->OMSetRenderTargets(1u, &rtv, nullptr);
        D3D11_VIEWPORT vp{0.f, 0.f, static_cast<float>(kW), static_cast<float>(kH), 0.f, 1.f};
        ctx->RSSetViewports(1u, &vp);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs.Get(), nullptr, 0u);
        ctx->PSSetShader(ps.Get(), nullptr, 0u);
        ID3D11Buffer* cbs[2]{buf0.Get(), buf1.Get()};
        ctx->PSSetConstantBuffers(0u, 2u, cbs);
        ID3D11ShaderResourceView* srvs[9]{
            nullptr, normalSrv.Get(), distDepthSrv.Get(), nullptr, sceneDepthSrv.Get(),
            nullptr, nullptr, dsSrv.Get(), nearAtlasSrv.Get()};
        ctx->PSSetShaderResources(0u, 9u, srvs);
        ID3D11SamplerState* smp = cmpSamp.Get();
        ctx->PSSetSamplers(1u, 1u, &smp);
        ctx->Draw(3u, 0u);

        ctx->CopyResource(stageTex.Get(), outTex.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        REQUIRE(SUCCEEDED(ctx->Map(stageTex.Get(), 0u, D3D11_MAP_READ, 0u, &map)));
        const float* row1 = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(map.pData) + map.RowPitch);
        const float val = row1[4]; // pixel (1, 1).r
        ctx->Unmap(stageTex.Get(), 0u);
        return val;
    };

    // Case A: Sunlit in DistantSunDepth (0.9 >= 0.5) & occluded in NearShadowAtlas (0.2 < 0.5)
    // => receives crisp near-range cast tree shadow: light == 1.0 - 0.60 == 0.40!
    const float sunlitOccluded = runWithDistantSunDepth(0.90f);
    CHECK(std::abs(sunlitOccluded - 0.40f) < 0.02f);

    // Case B (B2 regression): Already shadowed in DistantSunDepth (0.1 < 0.5) & occluded in NearShadowAtlas
    // => must NOT remove sunlight twice: light == 1.00!
    const float alreadyShadowed = runWithDistantSunDepth(0.10f);
    CHECK(alreadyShadowed > 0.98f);
}

TEST_CASE("NativeResolveCB preserves ObjectBrightness/ObjectSaturation at 264/268 with aligned NearShadowFlags at 272 and classifies albedo tags 255/252/248/242",
          "[active-cell][near-shadows][object-color][warp]") {
    using namespace snan::viewer;
    static_assert(offsetof(NativeResolveConstants, objectBrightnessScale) == 264u);
    static_assert(offsetof(NativeResolveConstants, objectSaturationScale) == 268u);
    static_assert(offsetof(NativeResolveConstants, nearShadowFlags) == 272u);
    static_assert(offsetof(NativeResolveConstants, eyeIndex) == 276u);
    static_assert(sizeof(NativeResolveConstants) == 288u);

    // 1. Compile a shader that includes the real NativeSurface.hlsli and verify D3D11 shader reflection
    //    matches C++ NativeResolveConstants byte-for-byte, plus evaluates the exact CommunityLighting
    //    albedo class-tag predicates for 255 (distant object), 252 (other/active solid), 248 (treeLeaf), 242 (landscape).
    const std::string stubHlsl = R"(
#include "NativeSurface.hlsli"
float4 VSMain(uint id : SV_VertexID) : SV_Position {
    const float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
}
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    NaniteSurface p = NaniteLoadSurface(pos);
    const bool treeLeaf = abs(p.albedo.a - 248.0f / 255.0f) < 0.5f / 255.0f;
    const bool distantObject = abs(p.albedo.a - 1.0f) < 0.5f / 255.0f;
    const bool nearShadowEligible = (NearShadowFlags != 0u) && (p.albedo.a > 0.98f);
    float3 c = p.albedo.rgb;
    if (treeLeaf)
        c = NaniteAdjustFoliageColor(c, TreeBrightnessScale, TreeSaturationScale);
    else if (distantObject)
        c = NaniteAdjustFoliageColor(c, ObjectBrightnessScale, ObjectSaturationScale);
    const float sun = nearShadowEligible ? 0.4f : 1.0f;
    return float4(c * sun, nearShadowEligible ? 1.0f : 0.0f);
}
)";
    const auto shaderDir = std::filesystem::path(PROJECT_ROOT) / "src/viewer/Shaders";
    struct LocalInclude final : ID3DInclude {
        explicit LocalInclude(std::filesystem::path d) : dir(std::move(d)) {}
        std::filesystem::path dir;
        HRESULT __stdcall Open(D3D_INCLUDE_TYPE, LPCSTR fileName, LPCVOID, LPCVOID* ppData, UINT* pBytes) override {
            std::ifstream in(dir / fileName, std::ios::binary);
            if (!in) return E_FAIL;
            std::string buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            auto* mem = new char[buf.size()];
            std::memcpy(mem, buf.data(), buf.size());
            *ppData = mem;
            *pBytes = static_cast<UINT>(buf.size());
            return S_OK;
        }
        HRESULT __stdcall Close(LPCVOID pData) override {
            delete[] static_cast<const char*>(pData);
            return S_OK;
        }
    } inc{shaderDir};

    ComPtr<ID3DBlob> vsBlob, psBlob, errBlob;
    REQUIRE(SUCCEEDED(D3DCompile(stubHlsl.data(), stubHlsl.size(), "NativeResolveStub.hlsl", nullptr, &inc,
                                 "VSMain", "vs_5_0", D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, &vsBlob, &errBlob)));
    REQUIRE(SUCCEEDED(D3DCompile(stubHlsl.data(), stubHlsl.size(), "NativeResolveStub.hlsl", nullptr, &inc,
                                 "PSMain", "ps_5_0", D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, &psBlob, &errBlob)));

    ComPtr<ID3D11ShaderReflection> refl;
    REQUIRE(SUCCEEDED(D3DReflect(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), IID_PPV_ARGS(&refl))));
    ID3D11ShaderReflectionConstantBuffer* cb = refl->GetConstantBufferByName("NaniteResolveCB");
    REQUIRE(cb != nullptr);
    D3D11_SHADER_BUFFER_DESC cbDesc{};
    REQUIRE(SUCCEEDED(cb->GetDesc(&cbDesc)));
    CHECK(cbDesc.Size == sizeof(NativeResolveConstants));
    auto checkVar = [&](const char* name, UINT expectedOffset, UINT expectedSize) {
        ID3D11ShaderReflectionVariable* var = cb->GetVariableByName(name);
        REQUIRE(var != nullptr);
        D3D11_SHADER_VARIABLE_DESC vd{};
        REQUIRE(SUCCEEDED(var->GetDesc(&vd)));
        CHECK(vd.StartOffset == expectedOffset);
        CHECK(vd.Size == expectedSize);
    };
    checkVar("ObjectBrightnessScale", static_cast<UINT>(offsetof(NativeResolveConstants, objectBrightnessScale)), 4u);
    checkVar("ObjectSaturationScale", static_cast<UINT>(offsetof(NativeResolveConstants, objectSaturationScale)), 4u);
    checkVar("NearShadowFlags", static_cast<UINT>(offsetof(NativeResolveConstants, nearShadowFlags)), 4u);
    checkVar("NaniteEyeIndex", static_cast<UINT>(offsetof(NativeResolveConstants, eyeIndex)), 4u);
    checkVar("NearShadowPad", 280u, 8u);

    // 2. WARP execution over 4 pixels with albedo class tags: [0]=255, [1]=252, [2]=248, [3]=242.
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                        D3D11_SDK_VERSION, &dev, nullptr, &ctx)));
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs)));
    REQUIRE(SUCCEEDED(dev->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &ps)));

    constexpr UINT kW = 4u, kH = 1u;
    auto makeTex = [&](DXGI_FORMAT fmt, const void* init, UINT pitch, UINT bind,
                       ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11ShaderResourceView>* srv,
                       ComPtr<ID3D11RenderTargetView>* rtv = nullptr) {
        D3D11_TEXTURE2D_DESC d{};
        d.Width = kW; d.Height = kH; d.MipLevels = 1u; d.ArraySize = 1u;
        d.Format = fmt; d.SampleDesc.Count = 1u; d.Usage = D3D11_USAGE_DEFAULT; d.BindFlags = bind;
        D3D11_SUBRESOURCE_DATA sd{init, pitch, 0u};
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, init ? &sd : nullptr, &tex)));
        if (srv) REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), nullptr, srv->ReleaseAndGetAddressOf())));
        if (rtv) REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(tex.Get(), nullptr, rtv->ReleaseAndGetAddressOf())));
    };

    const std::uint8_t albedoBytes[4 * 4]{
        128, 128, 128, 255, // pixel 0: distant non-foliage object (255)
        128, 128, 128, 252, // pixel 1: active-cell/near solid or tree trunk (252)
        128, 128, 128, 248, // pixel 2: treeLeaf (248)
        128, 128, 128, 242, // pixel 3: landscape (242)
    };
    const float normals[4 * 4]{
        0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0
    };
    const std::uint8_t zeroRgba[4 * 4]{};
    const float spec[4 * 2]{0, 0, 0, 0, 0, 0, 0, 0};
    const float depth[4]{0.5f, 0.5f, 0.5f, 0.5f};

    ComPtr<ID3D11Texture2D> tAlb, tNorm, tEmit, tVert, tSpec, tDep, tOut, tStage;
    ComPtr<ID3D11ShaderResourceView> sAlb, sNorm, sEmit, sVert, sSpec, sDep;
    ComPtr<ID3D11RenderTargetView> outRtv;
    makeTex(DXGI_FORMAT_R8G8B8A8_UNORM, albedoBytes, 16u, D3D11_BIND_SHADER_RESOURCE, tAlb, &sAlb);
    makeTex(DXGI_FORMAT_R32G32B32A32_FLOAT, normals, 64u, D3D11_BIND_SHADER_RESOURCE, tNorm, &sNorm);
    makeTex(DXGI_FORMAT_R8G8B8A8_UNORM, zeroRgba, 16u, D3D11_BIND_SHADER_RESOURCE, tEmit, &sEmit);
    makeTex(DXGI_FORMAT_R8G8B8A8_UNORM, zeroRgba, 16u, D3D11_BIND_SHADER_RESOURCE, tVert, &sVert);
    makeTex(DXGI_FORMAT_R32G32_FLOAT, spec, 32u, D3D11_BIND_SHADER_RESOURCE, tSpec, &sSpec);
    makeTex(DXGI_FORMAT_R32_FLOAT, depth, 16u, D3D11_BIND_SHADER_RESOURCE, tDep, &sDep);
    makeTex(DXGI_FORMAT_R32G32B32A32_FLOAT, nullptr, 0u, D3D11_BIND_RENDER_TARGET, tOut, nullptr, &outRtv);
    D3D11_TEXTURE2D_DESC sd{};
    tOut->GetDesc(&sd);
    sd.Usage = D3D11_USAGE_STAGING; sd.BindFlags = 0u; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&sd, nullptr, &tStage)));

    auto runCase = [&](std::uint32_t nearFlags, float objBright, float treeBright) {
        NativeResolveConstants c{};
        c.invViewProjRel._11 = c.invViewProjRel._22 = c.invViewProjRel._33 = c.invViewProjRel._44 = 1.0f;
        c.skyViewProjRel._11 = c.skyViewProjRel._22 = c.skyViewProjRel._33 = c.skyViewProjRel._44 = 1.0f;
        c.viewportSize[0] = static_cast<float>(kW);
        c.viewportSize[1] = static_cast<float>(kH);
        c.sourceScale[0] = c.sourceScale[1] = 1.0f;
        c.minDepth = 0.0f; c.maxDepth = 1.0f;
        c.objectBrightnessScale = objBright;
        c.objectSaturationScale = 1.0f;
        c.treeBrightnessScale = treeBright;
        c.treeSaturationScale = 1.0f;
        c.nearShadowFlags = nearFlags;
        D3D11_BUFFER_DESC bd{sizeof(c), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0u, 0u, 0u};
        D3D11_SUBRESOURCE_DATA init{&c, 0u, 0u};
        ComPtr<ID3D11Buffer> cbBuf;
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, &init, &cbBuf)));

        ID3D11RenderTargetView* rtv = outRtv.Get();
        ctx->OMSetRenderTargets(1u, &rtv, nullptr);
        D3D11_VIEWPORT vp{0.f, 0.f, static_cast<float>(kW), static_cast<float>(kH), 0.f, 1.f};
        ctx->RSSetViewports(1u, &vp);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs.Get(), nullptr, 0u);
        ctx->PSSetShader(ps.Get(), nullptr, 0u);
        ID3D11Buffer* cbs[1]{cbBuf.Get()};
        ctx->PSSetConstantBuffers(0u, 1u, cbs);
        ID3D11ShaderResourceView* srvs[6]{sAlb.Get(), sNorm.Get(), sEmit.Get(), sVert.Get(), sSpec.Get(), sDep.Get()};
        ctx->PSSetShaderResources(0u, 6u, srvs);
        ctx->Draw(3u, 0u);

        ctx->CopyResource(tStage.Get(), tOut.Get());
        D3D11_MAPPED_SUBRESOURCE m{};
        REQUIRE(SUCCEEDED(ctx->Map(tStage.Get(), 0u, D3D11_MAP_READ, 0u, &m)));
        std::array<std::array<float, 4>, 4> px{};
        std::memcpy(px.data(), m.pData, sizeof(px));
        ctx->Unmap(tStage.Get(), 0u);
        return px;
    };

    const float base = 128.0f / 255.0f;
    // Near shadows ON (flags=4), ObjectBrightness=1.5, TreeBrightness=0.5:
    const auto on = runCase(4u, 1.5f, 0.5f);
    // Tag 255 (distant object): BOTH nearShadowEligible (a==1) AND ObjectBrightness 1.5x applied!
    CHECK(on[0][3] == 1.0f);
    CHECK(std::abs(on[0][0] - base * 1.5f * 0.4f) < 0.01f);
    // Tag 252 (active-cell/near solid): nearShadowEligible (a==1) AND ObjectBrightness NOT applied!
    CHECK(on[1][3] == 1.0f);
    CHECK(std::abs(on[1][0] - base * 0.4f) < 0.01f);
    // Tag 248 (treeLeaf): NOT nearShadowEligible (a==0) AND TreeBrightness 0.5x applied!
    CHECK(on[2][3] == 0.0f);
    CHECK(std::abs(on[2][0] - base * 0.5f) < 0.01f);
    // Tag 242 (landscape): NOT nearShadowEligible (a==0) AND untouched!
    CHECK(on[3][3] == 0.0f);
    CHECK(std::abs(on[3][0] - base) < 0.01f);

    // Near shadows OFF (flags=0), neutral ObjectBrightness=1.0, TreeBrightness=1.0:
    const auto off = runCase(0u, 1.0f, 1.0f);
    for (int i = 0; i < 4; ++i) {
        CHECK(off[i][3] == 0.0f);
        CHECK(std::abs(off[i][0] - base) < 0.01f);
    }
}

TEST_CASE("A stationary whitelist recovers settled distance fades after two off/on cycles",
          "[active-cell][whitelist][incremental][pop-in]") {
    using namespace snan::skse::whitelist;
    IncrementalWhitelistIndex index;
    const std::array cells{ActiveCellDesc{CellKey::Exterior(27, 40), 1u, 0x1234u, 1u}};
    std::array<FadeStability, 86> history{};
    std::uint64_t frame = 785;
    // Reproduce the recorded counts, with synthetic values (the log has no per-node samples).
    auto value = [&](unsigned id) { return frame == 785 || id <= 49 ? 1.f : id % 2 ? .4f : 0.f; };
    auto evaluate = [&](CellKey, unsigned id) {
        RefEvalOutcome result;
        result.admitted.shapePtrs = {0x2000u + id};
        if (id <= 5) result.admitted.shapePtrs.push_back(0x3000u + id);
        if (!history[id].Ready(0x1000u + id, value(id), frame, result.admitted.shapePtrs)) {
            result.status = RefEvalStatus::PendingFading;
            return result;
        }
        result.status = RefEvalStatus::Admitted;
        result.admitted.formId = id;
        return result;
    };
    unsigned scans{};
    auto scan = [&](const ActiveCellDesc& cell) {
        ++scans;
        CellScanResult out;
        for (unsigned id = 1; id <= 85; ++id) {
            auto result = evaluate(cell.key, id);
            if (result.status == RefEvalStatus::Admitted) out.admitted.push_back(std::move(result.admitted));
            else out.pendingFading.push_back(id);
        }
        return out;
    };
    auto enable = [&] {
        index.SyncActiveCells(0x220A764Bu, 1, {}, {26, 40}, 5, {}, cells, {}, false,
                              scan, evaluate, [](unsigned) { return std::optional<CellKey>{}; });
    };
    auto validate = [&] {
        return index.RunValidityPass([&](CellKey, const CachedAdmittedRef& entry, CachedAdmittedRef&) {
            return history[entry.formId].Ready(0x1000u + entry.formId, value(entry.formId), frame, entry.shapePtrs)
                ? AdmittedValidity::ValidUnchanged : AdmittedValidity::EvictToPendingFading;
        }, evaluate);
    };
    enable();
    const auto original = index.Assemble();
    REQUIRE(original.formIds.size() == 85);
    REQUIRE(original.sortedShapePtrs.size() == 90);
    for (auto reenable : {4087u, 4162u}) {
        index.Clear();
        history = {};
        CHECK(index.Assemble().formIds.empty());
        frame = reenable;
        enable();
        const auto after = index.Assemble();
        CHECK(after.formIds.size() == 49);
        CHECK(after.sortedShapePtrs.size() == 54);
        CHECK(after.stats.refsFadingIn == 36);
        frame += 60;
        CHECK_FALSE(validate().snapshotChanged);
    }
    // The old absolute threshold remains stuck on the same input, even after 6,600 frames.
    for (unsigned i = 0; i < 110; ++i) {
        frame += 60;
        unsigned oldCount{};
        for (unsigned id = 1; id <= 85; ++id) oldCount += !(value(id) < .99f);
        REQUIRE(oldCount == 49);
        const auto pass = validate();
        CHECK(pass.validityPromoted == (i == 0 ? 36u : 0u));
        CHECK(pass.snapshotChanged == (i == 0));
        CHECK(pass.validityEvicted == 0);
    }
    CHECK(index.Assemble().formIds == original.formIds);
    CHECK(index.Assemble().sortedShapePtrs == original.sortedShapePtrs);
    CHECK(scans == 3);
}

TEST_CASE("Turning back to a paused fade keeps the admitted copy until native is opaque",
          "[active-cell][whitelist][pop-in][turn-back]") {
    using namespace snan::skse::whitelist;
    FadeStability fade;
    const std::array<std::uintptr_t, 2> shapes{11, 12}, changed{11, 13};
    CHECK_FALSE(fade.Ready(1, .2f, 0, shapes));
    CHECK_FALSE(fade.Ready(1, .4f, 60, shapes));
    CHECK_FALSE(fade.Ready(1, .4f, 120, shapes));
    REQUIRE(fade.Ready(1, .4f, 180, shapes));
    SECTION("the same eligible geometry resumes fading") {
        CHECK(fade.Ready(1, .55f, 300, shapes));
        CHECK(fade.Ready(1, .85f, 420, shapes));
        CHECK(fade.Ready(1, .99f, 540, shapes));
        CHECK_FALSE(fade.Ready(1, .5f, 660, shapes));
    }
    SECTION("replaced shape") {
        CHECK_FALSE(fade.Ready(1, .4f, 300, changed));
        CHECK_FALSE(fade.Ready(1, .55f, 420, changed));
    }
    SECTION("replaced root") { CHECK_FALSE(fade.Ready(2, .4f, 300, shapes)); }
    SECTION("rewound frame") { CHECK_FALSE(fade.Ready(1, .4f, 1, shapes)); }
    SECTION("lost eligibility") {
        CHECK_FALSE(fade.Ready(1, -1.f, 300, shapes));
        CHECK_FALSE(fade.Ready(1, .55f, 420, shapes));
    }
}

TEST_CASE("Fade evidence belongs to one root and never advances on moving or invalid samples",
          "[active-cell][whitelist][pop-in]") {
    using namespace snan::skse::whitelist;
    FadeStability fade;
    const std::array<std::uintptr_t, 1> shapes{11};
    auto ready = [&](std::uintptr_t root, float value, unsigned frame) {
        return fade.Ready(root, value, frame, shapes);
    };
    for (unsigned i = 0; i < 40; ++i) CHECK_FALSE(ready(1, .01f * i, i * 60));
    CHECK_FALSE(ready(1, .39f, 2400));
    CHECK_FALSE(ready(2, .39f, 2460));
    // Rendered frames behind a pause menu cannot count down a frozen fade.
    for (int i = 0; i < 240; ++i) REQUIRE_FALSE(ready(2, .39f, 2460));
    CHECK_FALSE(ready(2, .39f, 2520));
    CHECK_FALSE(ready(2, .38999f, 2580));
    CHECK_FALSE(ready(2, .38999f, 2640));
    CHECK_FALSE(ready(2, .38f, 2700));
    CHECK(ready(2, 1.f, 2701));
    for (auto v : {-1.f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
        for (unsigned i = 0; i < 5; ++i) CHECK_FALSE(ready(2, v, 2800 + i * 60));
    }
    CHECK_FALSE(ready(0, 1.f, 3300));
    CHECK_FALSE(fade.Ready(2, 1.f, 3300, {}));
}

TEST_CASE("IncrementalWhitelistIndex matches full rebuild across attach, detach, grid shifts, and ring changes",
          "[active-cell][incremental]") {
    using namespace snan::skse::whitelist;
    using namespace snan::skse::early_suppress;

    struct FakeRef {
        std::uint32_t formId{};
        std::uint32_t baseFormId{0x100u};
        CellKey cell{};
        bool eligible{true};
        bool fading{false};
        bool has3d{true};
        bool skyRef{false};
        std::array<float, 3> pos{};
        std::array<float, 3> rot{};
        float scale{1.0f};
        std::uint8_t category{1u};
        std::uintptr_t rootPtr{};
        std::vector<std::uintptr_t> shapes;
    };

    // Synthetic 7x7 world (-3..+3) + skyCell with admitted, rejected, and duplicate exterior+sky refs.
    std::map<CellKey, std::vector<FakeRef>> worldCells;
    std::unordered_map<std::uint32_t, FakeRef*> refById;
    auto makeCellFormId = [](int cx, int cy) -> std::uint32_t {
        return 0x500000u + static_cast<std::uint32_t>((cx + 10) * 100 + (cy + 10));
    };
    std::uint32_t nextFormId = 0x10000u;
    std::uintptr_t nextShapePtr = 0x100000u;
    for (int cx = -3; cx <= 3; ++cx) {
        for (int cy = -3; cy <= 3; ++cy) {
            const CellKey key = CellKey::Exterior(cx, cy);
            auto& list = worldCells[key];
            for (int i = 0; i < 4; ++i) {
                FakeRef r{};
                r.formId = nextFormId++;
                r.cell = key;
                r.eligible = (i < 2); // 2 admitted + 2 rejected per cell
                r.pos = {static_cast<float>(cx) * 4096.0f + 512.0f + static_cast<float>(i) * 10.0f,
                         static_cast<float>(cy) * 4096.0f + 512.0f, 100.0f};
                r.category = static_cast<std::uint8_t>((i % 3) + 1);
                r.rootPtr = nextShapePtr;
                r.shapes = {nextShapePtr + 0x10u, nextShapePtr + 0x20u};
                nextShapePtr += 0x100u;
                list.push_back(std::move(r));
            }
        }
    }
    // Add 4 skyCell large refs: 1 duplicate of exterior cell (1,1), 3 pure skyCell refs at various cells.
    {
        auto& skyList = worldCells[CellKey::Sky()];
        FakeRef dup = worldCells[CellKey::Exterior(1, 1)][0];
        dup.skyRef = true;
        skyList.push_back(dup);
        const std::array<std::pair<int, int>, 3> skyCoords{{{0, 0}, {1, 0}, {3, 0}}};
        for (const auto& [cx, cy] : skyCoords) {
            FakeRef r{};
            r.formId = nextFormId++;
            r.cell = CellKey::Sky();
            r.skyRef = true;
            r.eligible = true;
            r.pos = {static_cast<float>(cx) * 4096.0f + 100.0f,
                     static_cast<float>(cy) * 4096.0f + 100.0f, 200.0f};
            r.category = 1u;
            r.rootPtr = nextShapePtr;
            r.shapes = {nextShapePtr + 0x10u};
            nextShapePtr += 0x100u;
            skyList.push_back(std::move(r));
        }
    }

    auto rebuildLookup = [&]() {
        refById.clear();
        for (auto& [key, list] : worldCells) {
            if (key.isSky) continue;
            for (auto& r : list) refById[r.formId] = &r;
        }
        for (auto& r : worldCells[CellKey::Sky()]) {
            refById.try_emplace(r.formId, &r);
        }
    };
    rebuildLookup();

    auto buildActiveDescs = [&](std::pair<int, int> center, const Options& opts) {
        std::vector<ActiveCellDesc> descs;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                const int radius = std::max(std::abs(dx), std::abs(dy));
                if (radius < static_cast<int>(opts.minRing)) continue;
                const int cx = center.first + dx;
                const int cy = center.second + dy;
                const CellKey key = CellKey::Exterior(cx, cy);
                const std::uint32_t cfid = makeCellFormId(cx, cy);
                const std::uint8_t zone = radius == 0 ? 0u : (radius == 1 ? 1u : 2u);
                descs.push_back({key, cfid, static_cast<std::uintptr_t>(cfid) * 0x10u, zone});
            }
        }
        descs.push_back({CellKey::Sky(), 0x0D74u, 0x0D740u, 3u});
        return descs;
    };

    auto makeScanFn = [&](std::pair<int, int> center, const Options& opts,
                          std::span<const std::uint32_t> spins) {
        return [&, center, opts, spins](const ActiveCellDesc& desc) -> CellScanResult {
            CellScanResult res{};
            const auto it = worldCells.find(desc.key);
            if (it == worldCells.end()) return res;
            for (const auto& r : it->second) {
                if (desc.key.isSky) {
                    const int cx = static_cast<int>(std::floor(r.pos[0] / 4096.0f));
                    const int cy = static_cast<int>(std::floor(r.pos[1] / 4096.0f));
                    const int radius = std::max(std::abs(cx - center.first), std::abs(cy - center.second));
                    if (radius < static_cast<int>(opts.minRing) || radius > 3) continue;
                }
                ++res.refsScanned;
                if (!desc.key.isSky) res.allSeenForms.push_back(r.formId);
                if (!r.eligible) continue;
                if (std::binary_search(spins.begin(), spins.end(), r.formId)) continue;
                if (r.fading) {
                    res.pendingFading.push_back(r.formId);
                    continue;
                }
                if (!r.has3d) {
                    res.pendingNo3d.push_back(r.formId);
                    continue;
                }
                CachedAdmittedRef c{};
                c.formId = r.formId;
                c.baseFormId = r.baseFormId;
                c.pos = r.pos;
                c.rot = r.rot;
                c.scale = r.scale;
                c.category = r.category;
                c.rootPtr = r.rootPtr;
                c.shapePtrs = r.shapes;
                res.admitted.push_back(std::move(c));
            }
            return res;
        };
    };

    auto makeEvalSingleFn = [&](std::pair<int, int> center, const Options& opts,
                                std::span<const std::uint32_t> spins) {
        return [&, center, opts, spins](CellKey key, std::uint32_t formId) -> RefEvalOutcome {
            RefEvalOutcome out{};
            const auto it = refById.find(formId);
            if (it == refById.end() || !it->second) {
                out.permanentlyDeleted = true;
                return out;
            }
            const auto& r = *it->second;
            if (key.isSky) {
                const int cx = static_cast<int>(std::floor(r.pos[0] / 4096.0f));
                const int cy = static_cast<int>(std::floor(r.pos[1] / 4096.0f));
                const int radius = std::max(std::abs(cx - center.first), std::abs(cy - center.second));
                if (radius < static_cast<int>(opts.minRing) || radius > 3) return out;
            }
            if (!r.eligible || std::binary_search(spins.begin(), spins.end(), r.formId)) return out;
            if (r.fading) {
                out.status = RefEvalStatus::PendingFading;
                return out;
            }
            if (!r.has3d) {
                out.status = RefEvalStatus::PendingNo3d;
                return out;
            }
            out.status = RefEvalStatus::Admitted;
            out.admitted.formId = r.formId;
            out.admitted.baseFormId = r.baseFormId;
            out.admitted.pos = r.pos;
            out.admitted.rot = r.rot;
            out.admitted.scale = r.scale;
            out.admitted.category = r.category;
            out.admitted.rootPtr = r.rootPtr;
            out.admitted.shapePtrs = r.shapes;
            return out;
        };
    };

    auto resolveBucket = [&](std::uint32_t formId) -> std::optional<CellKey> {
        const auto it = refById.find(formId);
        if (it == refById.end() || !it->second) return std::nullopt;
        return it->second->cell;
    };

    // Independent flat single-pass oracle mirroring whitelist::Build() verbatim (global seenForms BEFORE eval,
    // exterior cells scanned first, skyCell scanned last) — does NOT use IncrementalWhitelistIndex!
    auto runFlatBuildOracle = [&](const Options& opts, std::pair<int, int> center, int largeRefMaxR,
                                  std::span<const std::uint32_t> spins) -> AssembledSnapshot {
        AssembledSnapshot ref{};
        std::unordered_set<std::uint32_t> seenForms;
        std::unordered_set<std::uintptr_t> seenShapes;
        const auto descs = buildActiveDescs(center, opts);
        for (const auto& desc : descs) {
            const auto it = worldCells.find(desc.key);
            if (it == worldCells.end()) continue;
            for (const auto& r : it->second) {
                if (desc.key.isSky) {
                    const int cx = static_cast<int>(std::floor(r.pos[0] / 4096.0f));
                    const int cy = static_cast<int>(std::floor(r.pos[1] / 4096.0f));
                    const int radius = std::max(std::abs(cx - center.first), std::abs(cy - center.second));
                    if (radius < static_cast<int>(opts.minRing) || radius > largeRefMaxR) continue;
                }
                if (!r.formId || !seenForms.insert(r.formId).second) continue;
                if (!r.eligible || std::binary_search(spins.begin(), spins.end(), r.formId)) continue;
                if (r.fading) {
                    ++ref.stats.refsFadingIn;
                    continue;
                }
                if (!r.has3d) {
                    ++ref.stats.refsPendingNo3d;
                    continue;
                }
                std::uint32_t added = 0u;
                for (const std::uintptr_t p : r.shapes) {
                    if (p != 0u && seenShapes.insert(p).second) {
                        ref.sortedShapePtrs.push_back(p);
                        ++added;
                    }
                }
                if (added == 0u) continue;
                ref.formIds.push_back(r.formId);
                ++ref.stats.refsAdmitted;
                if (desc.zone == 3u) ++ref.stats.skyRefsAdmitted;
                ref.stats.shapesAdmitted += added;
                ++ref.stats.refsByCat[r.category];
                ++ref.stats.refsByZone[desc.zone];
            }
        }
        std::sort(ref.formIds.begin(), ref.formIds.end());
        std::sort(ref.sortedShapePtrs.begin(), ref.sortedShapePtrs.end());
        return ref;
    };

    auto assertEquivalentToFull = [&](const IncrementalWhitelistIndex& inc, std::uint32_t,
                                      std::uint64_t, const Options& opts, std::pair<int, int> center,
                                      std::span<const std::uint32_t> spins, int largeRefMaxR = 3) {
        const auto a = inc.Assemble();
        const auto b = runFlatBuildOracle(opts, center, largeRefMaxR, spins);
        CHECK(a.formIds == b.formIds);
        CHECK(a.sortedShapePtrs == b.sortedShapePtrs);
        CHECK(a.stats.refsAdmitted == b.stats.refsAdmitted);
        CHECK(a.stats.skyRefsAdmitted == b.stats.skyRefsAdmitted);
        CHECK(a.stats.shapesAdmitted == b.stats.shapesAdmitted);
        CHECK(a.stats.refsFadingIn == b.stats.refsFadingIn);
        CHECK(a.stats.refsPendingNo3d == b.stats.refsPendingNo3d);
        CHECK(a.stats.refsByCat == b.stats.refsByCat);
        CHECK(a.stats.refsByZone == b.stats.refsByZone);

        // Published EarlySuppressTable snapshots are also identical.
        EarlySuppressTable tblInc, tblFull;
        const int camTag = 1;
        tblInc.PublishSnapshot(a.sortedShapePtrs);
        tblInc.ArmCamera(&camTag, true);
        tblFull.PublishSnapshot(b.sortedShapePtrs);
        tblFull.ArmCamera(&camTag, true);
        for (const std::uintptr_t ptr : b.sortedShapePtrs) {
            const void* p = reinterpret_cast<const void*>(ptr);
            CHECK(tblInc.ShouldSuppress(p, &camTag, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false) ==
                  tblFull.ShouldSuppress(p, &camTag, -1, false, -1.77f, 1.77f, 1.0f, -1.0f, false));
        }
    };

    IncrementalWhitelistIndex inc;
    Options opts{};
    opts.minRing = 1u;
    const std::vector<std::uint32_t> noSpins;

    // 1. Cold full build at (0,0), minRing=1 -> 24 exterior + 1 sky = 25 buckets.
    {
        const auto descs = buildActiveDescs({0, 0}, opts);
        const auto rep = inc.SyncActiveCells(0x3Cu, 1u, opts, {0, 0}, 3, noSpins, descs, {}, false,
                                             makeScanFn({0, 0}, opts, noSpins),
                                             makeEvalSingleFn({0, 0}, opts, noSpins), resolveBucket);
        CHECK(rep.mode == UpdateMode::Full);
        CHECK(rep.cellsScanned == 25u);
        CHECK(rep.cellsReused == 0u);
        CHECK(rep.snapshotChanged);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {0, 0}, noSpins);
    }

    // 2. Steady-state incremental sync with no events reuses all 25 cells (0 scanned).
    {
        const auto descs = buildActiveDescs({0, 0}, opts);
        const auto rep = inc.SyncActiveCells(0x3Cu, 1u, opts, {0, 0}, 3, noSpins, descs, {}, false,
                                             makeScanFn({0, 0}, opts, noSpins),
                                             makeEvalSingleFn({0, 0}, opts, noSpins), resolveBucket);
        CHECK(rep.mode == UpdateMode::Incremental);
        CHECK(rep.cellsScanned == 0u);
        CHECK(rep.cellsReused == 25u);
        CHECK(rep.cellsEvicted == 0u);
        CHECK_FALSE(rep.snapshotChanged);
    }

    // 3. Walk 1 cell East: (0,0) -> (1,0) with realistic H1 cell-crossing event storm (~200 refs/cell * 10 cells * 2 events = 4,000 events).
    //    Queue must NOT overflow, must deduplicate by formId, and Sync MUST stay UpdateMode::Incremental!
    {
        DirtyEventQueue q;
        for (std::uint32_t i = 0u; i < 2000u; ++i) {
            const std::uint32_t fid = 0x800000u + i;
            // Simulate both TESObjectLoadedEvent and TESCellAttachDetachEvent for every ref across 10 cells.
            q.MarkRefEvent(fid, (i & 1u) != 0u);
            q.MarkRefEvent(fid, (i & 1u) != 0u);
        }
        CHECK_FALSE(q.HasImmediateFullRebuild());
        CHECK_FALSE(q.HasOverflowRescan());
        const auto stormBatch = q.Drain();
        CHECK_FALSE(stormBatch.immediateFullRebuild);
        CHECK_FALSE(stormBatch.overflowRescanCells);
        CHECK(stormBatch.refEvents.size() == 2000u);

        const auto descs = buildActiveDescs({1, 0}, opts);
        const auto rep = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, stormBatch, false,
                                             makeScanFn({1, 0}, opts, noSpins),
                                             makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(rep.mode == UpdateMode::Incremental);
        CHECK(rep.cellsEvicted == 6u);
        CHECK(rep.cellsScanned == 7u);
        CHECK(rep.cellsReused == 18u);
        CHECK(rep.snapshotChanged);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);
    }

    // 3b. M1 regression: Sky-to-exterior re-parenting where exterior copy is PendingFading (new 3D) or Rejected.
    //     Sky's stale admitted copy MUST be purged and never shadow the exterior bucket!
    {
        // Pick the pure Sky large ref at (3, 0) (which is currently admitted in Sky at center=(1,0), radius=2).
        auto& skyList = worldCells[CellKey::Sky()];
        FakeRef skyOnly = skyList.back(); // at (3, 0)
        REQUIRE(skyOnly.skyRef);
        const auto beforeSnap = inc.Assemble();
        REQUIRE(std::binary_search(beforeSnap.formIds.begin(), beforeSnap.formIds.end(), skyOnly.formId));
        const std::uintptr_t oldSkyShape = skyOnly.shapes[0];
        REQUIRE(std::binary_search(beforeSnap.sortedShapePtrs.begin(), beforeSnap.sortedShapePtrs.end(), oldSkyShape));

        // Now cell (3, 0) attaches (or re-parents) that ref as PendingFading with new 3D!
        FakeRef reparented = skyOnly;
        reparented.cell = CellKey::Exterior(3, 0);
        reparented.skyRef = false;
        reparented.fading = true;
        reparented.rootPtr = nextShapePtr;
        reparented.shapes = {nextShapePtr + 0x10u};
        nextShapePtr += 0x100u;
        worldCells[CellKey::Exterior(3, 0)].push_back(reparented);
        rebuildLookup();

        // Fire BOTH cell-dirty on (3,0) AND attach event for reparented.formId in the same batch.
        DirtyEventQueue q;
        q.MarkCellDirty(makeCellFormId(3, 0));
        q.MarkRefEvent(reparented.formId, true);
        const auto descs = buildActiveDescs({1, 0}, opts);
        const auto rep = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, q.Drain(), false,
                                             makeScanFn({1, 0}, opts, noSpins),
                                             makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(rep.mode == UpdateMode::Incremental);
        CHECK(rep.cellsScanned == 1u); // ONLY cell (3,0) scanned (Sky NOT rescanned, yet purged!)
        const auto afterSnap = inc.Assemble();
        CHECK_FALSE(std::binary_search(afterSnap.formIds.begin(), afterSnap.formIds.end(), reparented.formId));
        CHECK_FALSE(std::binary_search(afterSnap.sortedShapePtrs.begin(), afterSnap.sortedShapePtrs.end(), oldSkyShape));
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);

        // Also test Sky-to-exterior re-parent where exterior copy is Rejected (eligible=false) via single-ref attach only!
        worldCells[CellKey::Exterior(3, 0)].back().fading = false;
        worldCells[CellKey::Exterior(3, 0)].back().eligible = false;
        q.MarkRefEvent(reparented.formId, true);
        inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, q.Drain(), false,
                            makeScanFn({1, 0}, opts, noSpins),
                            makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);
    }

    // 4. DirtyEventQueue: single cell dirty scans ONLY that 1 cell; detach of rejected ref is O(1) no-op;
    //    detach/attach of admitted ref updates in O(1) with 0 cell scans!
    {
        DirtyEventQueue q;
        const CellKey cell21 = CellKey::Exterior(2, 1);
        FakeRef added{};
        added.formId = nextFormId++;
        added.cell = cell21;
        added.eligible = true;
        added.pos = {2.0f * 4096.0f + 700.0f, 1.0f * 4096.0f + 700.0f, 120.0f};
        added.category = 2u;
        added.rootPtr = nextShapePtr;
        added.shapes = {nextShapePtr + 0x10u};
        nextShapePtr += 0x100u;
        worldCells[cell21].push_back(added);
        rebuildLookup();

        q.MarkCellDirty(makeCellFormId(2, 1));
        const auto batch = q.Drain();
        const auto descs = buildActiveDescs({1, 0}, opts);
        const auto rep = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, batch, false,
                                             makeScanFn({1, 0}, opts, noSpins),
                                             makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(rep.mode == UpdateMode::Incremental);
        CHECK(rep.cellsScanned == 1u);
        CHECK(rep.cellsReused == 24u);
        CHECK(rep.snapshotChanged);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);

        // Detach a rejected ref -> 0 cells scanned, 0 ref events processed, snapshot unchanged.
        const std::uint32_t rejectedId = worldCells[CellKey::Exterior(2, 0)][3].formId;
        q.MarkRefEvent(rejectedId, false);
        const auto repRej = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, q.Drain(), false,
                                                makeScanFn({1, 0}, opts, noSpins),
                                                makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repRej.cellsScanned == 0u);
        CHECK(repRej.singleRefEvents == 0u);
        CHECK_FALSE(repRej.snapshotChanged);

        // Detach an admitted ref's 3D -> 0 cells scanned, 1 single-ref eviction to PendingNo3d, matches flat Build().
        auto& victim = worldCells[CellKey::Exterior(2, 0)][0];
        victim.has3d = false;
        q.MarkRefEvent(victim.formId, false);
        CHECK(q.TouchesPublished(inc.Assemble().formIds));
        const auto repDet = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, q.Drain(), false,
                                                makeScanFn({1, 0}, opts, noSpins),
                                                makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repDet.cellsScanned == 0u);
        CHECK(repDet.singleRefEvents == 1u);
        CHECK(repDet.snapshotChanged);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);

        // Cell-detach and object-unload can arrive in separate batches. Do not
        // discard the pending retry if the second notification has no new 3D.
        q.MarkRefEvent(victim.formId, false);
        CHECK_FALSE(q.TouchesPublished(inc.Assemble().formIds));
        inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, q.Drain(), false,
                            makeScanFn({1, 0}, opts, noSpins),
                            makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(inc.TracksForm(victim.formId));
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);

        // Re-attach that ref's 3D -> 0 cells scanned, 1 single-ref admit, matches flat Build().
        victim.has3d = true;
        q.MarkRefEvent(victim.formId, true);
        const auto repAtt = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, q.Drain(), false,
                                                makeScanFn({1, 0}, opts, noSpins),
                                                makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repAtt.cellsScanned == 0u);
        CHECK(repAtt.singleRefEvents == 1u);
        CHECK(repAtt.snapshotChanged);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);
    }

    // 5. H1 overflow degrades to debounced overflowRescanCells (NOT immediateFullRebuild!),
    //    and M2 topology mismatch + deferred dirty cell IDs catch late-ready cells even when Sky exists.
    {
        DirtyEventQueue q;
        for (std::uint32_t i = 1u; i <= DirtyEventQueue::kMaxQueuedRefEvents + 10u; ++i) {
            q.MarkRefEvent(0x900000u + i, true);
        }
        CHECK(q.HasOverflowRescan());
        CHECK_FALSE(q.HasImmediateFullRebuild());
        const auto batch = q.Drain();
        CHECK(batch.overflowRescanCells);
        CHECK_FALSE(batch.immediateFullRebuild);
        CHECK_FALSE(q.HasPending());

        const auto descs = buildActiveDescs({1, 0}, opts);
        const auto rep = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, batch, false,
                                             makeScanFn({1, 0}, opts, noSpins),
                                             makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(rep.mode == UpdateMode::Incremental);
        CHECK(rep.cellsScanned == 25u);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);

        // M2 + LOW 2 + LOW 5: Topology readiness, genuine deferred dirty-cell retention, notReady handling,
        // and pendingOverflowed single-bucket rescan (even when Sky bucket already exists).
        IncrementalWhitelistIndex lateIdx;
        const std::array<ActiveCellDesc, 1> skyOnlyDesc{{{CellKey::Sky(), 0x0D74u, 0x0D740u, 3u}}};
        // Step A: Initialize lateIdx FIRST so the next sync takes the incremental path (not full-rebuild clear!).
        const auto repInitLate = lateIdx.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, skyOnlyDesc, {}, false,
                                                         makeScanFn({1, 0}, opts, noSpins),
                                                         makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repInitLate.mode == UpdateMode::Full);
        CHECK(lateIdx.BucketCount() == 1u); // Sky exists, so BucketCount() != 0!

        // Step B: Incremental sync receives MarkCellDirty for unready cell (2,0) -> retained in deferredDirtyCellIds_!
        DirtyEventQueue lateQ;
        lateQ.MarkCellDirty(makeCellFormId(2, 0));
        const auto repDefer = lateIdx.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, skyOnlyDesc, lateQ.Drain(), false,
                                                      makeScanFn({1, 0}, opts, noSpins),
                                                      makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repDefer.mode == UpdateMode::Incremental);
        CHECK(repDefer.cellsScanned == 0u);
        CHECK_FALSE(lateIdx.HasActiveCellMismatch(skyOnlyDesc));

        // Step C (LOW 5): If cell (2,0) loses readiness mid-scan (notReady=true), it is NOT cached as empty!
        const ActiveCellDesc desc20{CellKey::Exterior(2, 0), makeCellFormId(2, 0),
                                    static_cast<std::uintptr_t>(makeCellFormId(2, 0)) * 0x10u, 1u};
        const std::array<ActiveCellDesc, 2> skyPlus20{desc20, skyOnlyDesc[0]};
        CHECK(lateIdx.HasActiveCellMismatch(skyPlus20));
        auto notReadyScan = [&](const ActiveCellDesc& d) -> CellScanResult {
            if (d.key == CellKey::Exterior(2, 0)) {
                CellScanResult nr{};
                nr.notReady = true;
                return nr;
            }
            return makeScanFn({1, 0}, opts, noSpins)(d);
        };
        lateIdx.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, skyPlus20, {}, false,
                                notReadyScan, makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK_FALSE(lateIdx.HasBucket(CellKey::Exterior(2, 0)));
        CHECK(lateIdx.HasActiveCellMismatch(skyPlus20));

        // Step D: Now all exterior cells finish refsFullyLoaded with ZERO further events -> scanned incrementally!
        CHECK(lateIdx.HasActiveCellMismatch(descs));
        const auto repLate = lateIdx.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, {}, false,
                                                     makeScanFn({1, 0}, opts, noSpins),
                                                     makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repLate.mode == UpdateMode::Incremental);
        CHECK(repLate.cellsReused == 1u); // Sky reused, only newly-ready exterior cells scanned!
        CHECK(repLate.cellsScanned == 24u);
        CHECK_FALSE(lateIdx.HasActiveCellMismatch(descs));
        assertEquivalentToFull(lateIdx, 0x3Cu, 1u, opts, {1, 0}, noSpins);

        // Step E (M2 pendingOverflowed): A bucket that hits pendingNo3d overflow flags HasActiveCellMismatch and
        // rescans ONLY that 1 overflowed bucket on the next incremental Sync!
        auto overflowScanOnce = [&](const ActiveCellDesc& d) -> CellScanResult {
            auto r = makeScanFn({1, 0}, opts, noSpins)(d);
            if (d.key == CellKey::Exterior(2, 0)) r.pendingOverflowed = true;
            return r;
        };
        DirtyEventQueue ovQ;
        ovQ.MarkCellDirty(makeCellFormId(2, 0));
        lateIdx.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, ovQ.Drain(), false,
                                overflowScanOnce, makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(lateIdx.HasOverflowedPendingBucket());
        CHECK(lateIdx.HasActiveCellMismatch(descs));
        const auto repOvRecover = lateIdx.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descs, {}, false,
                                                          makeScanFn({1, 0}, opts, noSpins),
                                                          makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repOvRecover.mode == UpdateMode::Incremental);
        CHECK(repOvRecover.cellsScanned == 1u);
        CHECK(repOvRecover.cellsReused == 24u);
        CHECK_FALSE(lateIdx.HasOverflowedPendingBucket());
        CHECK_FALSE(lateIdx.HasActiveCellMismatch(descs));

        // Step F (M-1 ErrorBackoff): survives ClearActiveCellWhitelist() zeroing cached world/sceneGen,
        // skips retries for kErrorBackoffFrames on the same (worldId, sceneGen, opts), and resets on any change.
        ErrorBackoff backoff{};
        CHECK_FALSE(backoff.ShouldSkip(100u, 0x3Cu, 7u, opts));
        backoff.Arm(100u, 0x3Cu, 7u, opts);
        CHECK(backoff.ShouldSkip(100u, 0x3Cu, 7u, opts));
        CHECK(backoff.ShouldSkip(100u + kErrorBackoffFrames - 1u, 0x3Cu, 7u, opts));
        CHECK_FALSE(backoff.ShouldSkip(100u + kErrorBackoffFrames, 0x3Cu, 7u, opts));
        CHECK_FALSE(backoff.ShouldSkip(110u, 0x40u, 7u, opts));  // world change breaks backoff
        CHECK_FALSE(backoff.ShouldSkip(110u, 0x3Cu, 8u, opts));  // sceneGen change breaks backoff
        Options optsDiff = opts;
        optsDiff.minRing = 0u;
        CHECK_FALSE(backoff.ShouldSkip(110u, 0x3Cu, 7u, optsDiff)); // opts change breaks backoff
        backoff.Clear();
        CHECK_FALSE(backoff.ShouldSkip(110u, 0x3Cu, 7u, opts));

        // MinRing 1 -> 0 triggers clean Full rebuild including center cell (1,0).
        opts.minRing = 0u;
        const auto descsR0 = buildActiveDescs({1, 0}, opts);
        const auto repR0 = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 3, noSpins, descsR0, {}, false,
                                               makeScanFn({1, 0}, opts, noSpins),
                                               makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repR0.mode == UpdateMode::Full);
        CHECK(repR0.cellsScanned == 26u); // all 25 exterior + 1 sky
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, noSpins);

        // LargeRefMaxRadius change (L3) triggers clean Full rebuild.
        const auto repRad = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 5, noSpins, descsR0, {}, false,
                                                makeScanFn({1, 0}, opts, noSpins),
                                                makeEvalSingleFn({1, 0}, opts, noSpins), resolveBucket);
        CHECK(repRad.mode == UpdateMode::Full);

        // Spin exclusion change triggers clean Full rebuild.
        const std::vector<std::uint32_t> spins{worldCells[CellKey::Exterior(1, 0)][0].formId};
        const auto repSpin = inc.SyncActiveCells(0x3Cu, 1u, opts, {1, 0}, 5, spins, descsR0, {}, false,
                                                 makeScanFn({1, 0}, opts, spins),
                                                 makeEvalSingleFn({1, 0}, opts, spins), resolveBucket);
        CHECK(repSpin.mode == UpdateMode::Full);
        assertEquivalentToFull(inc, 0x3Cu, 1u, opts, {1, 0}, spins);
    }
}

TEST_CASE("IncrementalWhitelistIndex validity pass catches script disable, move, enable-parent, and fade-in within <= 180 frames without touching rejected refs",
          "[active-cell][incremental]") {
    using namespace snan::skse::whitelist;

    struct SimRef {
        std::uint32_t formId{};
        std::uint32_t baseFormId{0x200u};
        bool rejectedStatic{false}; // represents the ~5,000 rejected refs in active cells
        bool disabled{false};
        bool hasEnableParent{false};
        bool fading{false};
        bool has3d{true};
        std::array<float, 3> pos{100.0f, 200.0f, 50.0f};
        std::array<float, 3> rot{0.0f, 0.0f, 0.0f};
        float scale{1.0f};
        std::uintptr_t rootPtr{};
        std::vector<std::uintptr_t> shapes;
    };

    std::unordered_map<std::uint32_t, SimRef> simRefs;
    std::map<CellKey, std::vector<std::uint32_t>> cellRefIds;
    std::vector<ActiveCellDesc> descs;

    std::uint32_t nextId = 0x20000u;
    std::uintptr_t nextPtr = 0x500000u;
    std::vector<std::uint32_t> admittedIds;
    std::uint32_t fadingId = 0u, no3dId = 0u;

    for (int cx = -2; cx <= 2; ++cx) {
        for (int cy = -2; cy <= 2; ++cy) {
            const int radius = std::max(std::abs(cx), std::abs(cy));
            if (radius == 0) continue;
            const CellKey key = CellKey::Exterior(cx, cy);
            const std::uint32_t cfid = 0x700000u + static_cast<std::uint32_t>((cx + 5) * 10 + (cy + 5));
            descs.push_back({key, cfid, static_cast<std::uintptr_t>(cfid) * 0x10u,
                             static_cast<std::uint8_t>(radius == 1 ? 1u : 2u)});
            auto& ids = cellRefIds[key];

            // 2 admitted refs per cell (48 total) + 200 rejected refs per cell (4,800 total!).
            for (int i = 0; i < 2; ++i) {
                SimRef r{};
                r.formId = nextId++;
                r.rootPtr = nextPtr;
                r.shapes = {nextPtr + 0x10u};
                nextPtr += 0x100u;
                admittedIds.push_back(r.formId);
                ids.push_back(r.formId);
                simRefs.emplace(r.formId, std::move(r));
            }
            for (int i = 0; i < 200; ++i) {
                SimRef r{};
                r.formId = nextId++;
                r.rejectedStatic = true;
                ids.push_back(r.formId);
                simRefs.emplace(r.formId, std::move(r));
            }
        }
    }
    // Add 1 pending fading ref and 1 pending no-3D ref in cell (1, 1).
    {
        SimRef rf{};
        rf.formId = nextId++;
        rf.fading = true;
        rf.rootPtr = nextPtr;
        rf.shapes = {nextPtr + 0x10u};
        nextPtr += 0x100u;
        fadingId = rf.formId;
        cellRefIds[CellKey::Exterior(1, 1)].push_back(fadingId);
        simRefs.emplace(fadingId, std::move(rf));

        SimRef rn{};
        rn.formId = nextId++;
        rn.has3d = false;
        rn.rootPtr = nextPtr;
        rn.shapes = {nextPtr + 0x10u};
        nextPtr += 0x100u;
        no3dId = rn.formId;
        cellRefIds[CellKey::Exterior(1, 1)].push_back(no3dId);
        simRefs.emplace(no3dId, std::move(rn));
    }

    IncrementalWhitelistIndex inc;
    Options opts{};
    opts.minRing = 1u;
    const std::vector<std::uint32_t> noSpins;

    auto scanCell = [&](const ActiveCellDesc& desc) -> CellScanResult {
        CellScanResult res{};
        for (const std::uint32_t id : cellRefIds[desc.key]) {
            const auto& r = simRefs.at(id);
            ++res.refsScanned;
            if (r.rejectedStatic || r.disabled || r.hasEnableParent) continue;
            if (!r.has3d) {
                res.pendingNo3d.push_back(id);
                continue;
            }
            if (r.fading) {
                res.pendingFading.push_back(id);
                continue;
            }
            CachedAdmittedRef c{};
            c.formId = r.formId;
            c.baseFormId = r.baseFormId;
            c.pos = r.pos;
            c.rot = r.rot;
            c.scale = r.scale;
            c.category = 1u;
            c.rootPtr = r.rootPtr;
            c.shapePtrs = r.shapes;
            res.admitted.push_back(std::move(c));
        }
        return res;
    };
    auto unusedEval = [](CellKey, std::uint32_t) -> RefEvalOutcome { return {}; };
    auto unusedResolve = [](std::uint32_t) -> std::optional<CellKey> { return std::nullopt; };

    // Initial build: 48 admitted, 1 fading, 1 no-3D, 4,800 rejected.
    inc.SyncActiveCells(0x3Cu, 1u, opts, {0, 0}, 3, noSpins, descs, {}, false,
                        scanCell, unusedEval, unusedResolve);
    const auto initSnap = inc.Assemble();
    REQUIRE(initSnap.stats.refsAdmitted == 48u);
    REQUIRE(initSnap.stats.refsFadingIn == 1u);
    REQUIRE(initSnap.stats.refsPendingNo3d == 1u);

    // Simulate script mutations with ZERO SKSE cell/object events:
    const std::uint32_t disabledVictim = admittedIds[0];
    const std::uint32_t movedVictim = admittedIds[1];
    const std::uint32_t enableParentVictim = admittedIds[2];
    const std::uint32_t swappedShapesRef = admittedIds[3];
    simRefs.at(disabledVictim).disabled = true;
    simRefs.at(movedVictim).pos[0] += 32.0f; // script MoveTo/SetPosition
    simRefs.at(enableParentVictim).hasEnableParent = true;
    simRefs.at(swappedShapesRef).rootPtr = nextPtr;
    simRefs.at(swappedShapesRef).shapes = {nextPtr + 0x40u};
    nextPtr += 0x100u;
    simRefs.at(fadingId).fading = false;
    simRefs.at(no3dId).has3d = true;

    std::uint32_t rejectedRefsTouched = 0u;
    auto validateAdmitted = [&](CellKey, const CachedAdmittedRef& entry,
                                CachedAdmittedRef& outUpdated) -> AdmittedValidity {
        const auto& r = simRefs.at(entry.formId);
        if (r.rejectedStatic) ++rejectedRefsTouched;
        if (r.hasEnableParent) return AdmittedValidity::EvictPermanent;
        if (r.disabled || !r.has3d) return AdmittedValidity::EvictToPendingNo3d;
        if (!TransformMatches(entry, r.pos, r.rot, r.scale)) return AdmittedValidity::EvictToPendingNo3d;
        if (r.fading) return AdmittedValidity::EvictToPendingFading;
        if (r.rootPtr != entry.rootPtr || r.shapes != entry.shapePtrs) {
            outUpdated = entry;
            outUpdated.rootPtr = r.rootPtr;
            outUpdated.shapePtrs = r.shapes;
            return AdmittedValidity::ValidShapesUpdated;
        }
        return AdmittedValidity::ValidUnchanged;
    };
    auto evalPending = [&](CellKey, std::uint32_t formId) -> RefEvalOutcome {
        const auto& r = simRefs.at(formId);
        if (r.rejectedStatic) ++rejectedRefsTouched;
        RefEvalOutcome out{};
        if (r.hasEnableParent) return out;
        if (r.disabled || !r.has3d) {
            out.status = RefEvalStatus::PendingNo3d;
            return out;
        }
        if (r.fading) {
            out.status = RefEvalStatus::PendingFading;
            return out;
        }
        // The original placement must stay hidden until a script restores the transform.
        if (std::abs(r.pos[0] - 100.0f) > 0.05f) {
            out.status = CookedRejection(snan::viewer::CookedMatchStatus::TransformMismatch);
            return out;
        }
        out.status = RefEvalStatus::Admitted;
        out.admitted.formId = r.formId;
        out.admitted.baseFormId = r.baseFormId;
        out.admitted.pos = r.pos;
        out.admitted.rot = r.rot;
        out.admitted.scale = r.scale;
        out.admitted.category = 1u;
        out.admitted.rootPtr = r.rootPtr;
        out.admitted.shapePtrs = r.shapes;
        return out;
    };

    // Frame cadence check: must trigger within <= 180 frames!
    const std::uint64_t interval1 = ValidityPassIntervalFrames(initSnap.stats.refsFadingIn, false);
    REQUIRE(interval1 <= 180u);
    const auto rep1 = inc.RunValidityPass(validateAdmitted, evalPending);
    CHECK(rep1.mode == UpdateMode::ValidityOnly);
    CHECK(rep1.snapshotChanged);
    CHECK(rejectedRefsTouched == 0u); // NEVER touched any of the 4,800 rejected refs!
    CHECK(rep1.validityCheckedAdmitted == 48u);
    CHECK(rep1.validityCheckedPending == 2u); // freshly evicted refs were NOT redundantly re-probed in same pass!
    CHECK(rep1.validityEvicted == 3u);
    CHECK(rep1.validityUpdatedShapes == 1u);
    CHECK(rep1.validityPromoted == 2u);

    const auto snap1 = inc.Assemble();
    CHECK(snap1.stats.refsAdmitted == 47u); // 48 - 3 + 2
    CHECK(snap1.stats.refsFadingIn == 0u);
    CHECK_FALSE(std::binary_search(snap1.formIds.begin(), snap1.formIds.end(), disabledVictim));
    CHECK_FALSE(std::binary_search(snap1.formIds.begin(), snap1.formIds.end(), movedVictim));
    CHECK_FALSE(std::binary_search(snap1.formIds.begin(), snap1.formIds.end(), enableParentVictim));
    CHECK(std::binary_search(snap1.formIds.begin(), snap1.formIds.end(), fadingId));
    CHECK(std::binary_search(snap1.formIds.begin(), snap1.formIds.end(), no3dId));
    CHECK(std::binary_search(snap1.sortedShapePtrs.begin(), snap1.sortedShapePtrs.end(),
                             simRefs.at(swappedShapesRef).shapes[0]));

    // Next validity pass (still <= 180 frames at steady state): script re-enables disabledVictim -> promotes back,
    // while movedVictim still fails cooked match, with 0 rejected refs touched.
    const std::uint64_t interval2 = ValidityPassIntervalFrames(snap1.stats.refsFadingIn, false);
    REQUIRE(interval2 <= 180u);
    simRefs.at(disabledVictim).disabled = false;
    const auto rep2 = inc.RunValidityPass(validateAdmitted, evalPending);
    CHECK(rejectedRefsTouched == 0u);
    CHECK(rep2.validityEvicted == 0u);
    CHECK(rep2.validityPromoted == 1u);
    const auto snap2 = inc.Assemble();
    CHECK(snap2.stats.refsAdmitted == 48u);
    CHECK(std::binary_search(snap2.formIds.begin(), snap2.formIds.end(), disabledVictim));
    CHECK_FALSE(std::binary_search(snap2.formIds.begin(), snap2.formIds.end(), movedVictim));
    CHECK(inc.TracksForm(movedVictim));
    simRefs.at(movedVictim).pos[0] -= 32.f;
    CHECK(inc.RunValidityPass(validateAdmitted, evalPending).validityPromoted == 1u);
    const auto restored = inc.Assemble();
    CHECK(std::binary_search(restored.formIds.begin(), restored.formIds.end(), movedVictim));
    for (auto status : {snan::viewer::CookedMatchStatus::Missing, snan::viewer::CookedMatchStatus::BaseMismatch,
                        snan::viewer::CookedMatchStatus::AnimatedOrQuest, snan::viewer::CookedMatchStatus::DisabledCondition})
        CHECK(CookedRejection(status) == RefEvalStatus::RejectedCooked);

    // L8: TransformMatches handles 2*pi angle wrap cleanly, and ValidMetadataUpdated avoids snapshot churn.
    CachedAdmittedRef wrapRef{};
    wrapRef.pos = {100.0f, 200.0f, 50.0f};
    wrapRef.rot = {0.0f, -3.14159265f, 6.28318530f};
    wrapRef.scale = 1.0f;
    CHECK(TransformMatches(wrapRef, {100.01f, 200.0f, 50.0f}, {6.28318530f, 3.14159265f, 0.0f}, 1.0f));
    CHECK_FALSE(TransformMatches(wrapRef, {105.0f, 200.0f, 50.0f}, {0.0f, -3.14159265f, 0.0f}, 1.0f));

    simRefs.at(admittedIds[4]).pos[0] += 0.25f; // tiny nudge within cooked tolerance -> ValidMetadataUpdated!
    auto validateMicroNudge = [&](CellKey, const CachedAdmittedRef& entry,
                                  CachedAdmittedRef& outUpdated) -> AdmittedValidity {
        const auto& r = simRefs.at(entry.formId);
        if (!TransformMatches(entry, r.pos, r.rot, r.scale)) {
            outUpdated = entry;
            outUpdated.pos = r.pos;
            outUpdated.rot = r.rot;
            outUpdated.scale = r.scale;
            return AdmittedValidity::ValidMetadataUpdated;
        }
        return AdmittedValidity::ValidUnchanged;
    };
    const auto repNudge = inc.RunValidityPass(validateMicroNudge, evalPending);
    CHECK_FALSE(repNudge.snapshotChanged);
    CHECK(repNudge.validityEvicted == 0u);
    CHECK(rejectedRefsTouched == 0u);
}

TEST_CASE("OnVisible installation requires a desktop consumer and rejects either VR signal",
          "[vr][router][early-suppress]") {
    using snan::skse::on_visible::CanInstall;
    for (bool terrain : {false, true}) for (bool whitelist : {false, true}) for (bool early : {false, true}) {
        CHECK(CanInstall(false, false, terrain, whitelist, early) == (terrain || (whitelist && early)));
        CHECK_FALSE(CanInstall(true, false, terrain, whitelist, early));
        CHECK_FALSE(CanInstall(false, true, terrain, whitelist, early));
        CHECK_FALSE(CanInstall(true, true, terrain, whitelist, early));
    }
}

TEST_CASE("OnVisibleRouter unifies Terrain, StaticWhitelist, and Track-5 Skinned channels with aux-pass guard and worker stress",
          "[active-cell][early-suppress][router]") {
    using namespace snan::skse::early_suppress;

    OnVisibleRouter router;
    const int worldCamTag = 1, shadowCamTag = 2, reflCamTag = 3;
    const void* worldCam = &worldCamTag;
    const void* shadowCam = &shadowCamTag;
    const void* reflCam = &reflCamTag;

    const void* terrainShape = reinterpret_cast<const void*>(0x10000u);
    const void* staticShape = reinterpret_cast<const void*>(0x20000u);
    const void* skinnedShape = reinterpret_cast<const void*>(0x30000u);
    const void* normalShape = reinterpret_cast<const void*>(0x90000u);

    auto makeQuery = [&](const void* shape, const void* cam, bool tlsAux = false) {
        VisibilityQuery q{};
        q.shape = shape;
        q.camera = cam;
        q.alphaGroupIndex = -1;
        q.useVirtualAppend = false;
        q.frustumLeft = -1.77f;
        q.frustumRight = 1.77f;
        q.frustumTop = 1.0f;
        q.frustumBottom = -1.0f;
        q.frustumOrtho = false;
        q.tlsAuxWorldPass = tlsAux;
        return q;
    };

    // 1. Default-OFF fast path: zero active channels, passes everything through.
    CHECK_FALSE(router.AnyChannelActive());
    CHECK(router.ActiveChannelMask() == 0u);
    CHECK_FALSE(router.Evaluate(makeQuery(terrainShape, worldCam)));
    CHECK_FALSE(router.Evaluate(makeQuery(staticShape, worldCam)));
    CHECK_FALSE(router.Evaluate(makeQuery(skinnedShape, worldCam)));
    CHECK(router.AuxPassSkips() == 0u);

    // 2. Register & arm all 3 channels: Terrain predicate + StaticWhitelist table + SkinnedDynamic table.
    struct TerrainCtx { const void* target{}; } terrainCtx{terrainShape};
    auto terrainPred = [](const void* shape, void* user) noexcept -> bool {
        return shape == static_cast<const TerrainCtx*>(user)->target;
    };
    router.RegisterTerrainPredicate(terrainPred, &terrainCtx);
    router.ArmTerrain(worldCam, true);

    const std::array<std::uintptr_t, 1> staticPtrs{reinterpret_cast<std::uintptr_t>(staticShape)};
    router.PublishStaticWhitelist(staticPtrs);
    router.ArmStaticWhitelist(worldCam, true);

    const std::array<std::uintptr_t, 1> skinnedPtrs{reinterpret_cast<std::uintptr_t>(skinnedShape)};
    router.PublishSkinnedSnapshot(skinnedPtrs);
    router.ArmSkinned(worldCam, true);

    CHECK(router.IsTerrainArmed());
    CHECK(router.IsStaticWhitelistArmed());
    CHECK(router.IsSkinnedArmed());
    CHECK(router.ActiveChannelMask() ==
          (OnVisibleRouter::kBitTerrain | OnVisibleRouter::kBitStaticWhitelist | OnVisibleRouter::kBitSkinnedDynamic));

    // Each channel suppresses ONLY its own shape on WorldRootCamera.
    CHECK(router.Evaluate(makeQuery(terrainShape, worldCam)));
    CHECK(router.Evaluate(makeQuery(staticShape, worldCam)));
    CHECK(router.Evaluate(makeQuery(skinnedShape, worldCam)));
    CHECK_FALSE(router.Evaluate(makeQuery(normalShape, worldCam)));
    CHECK(router.ChannelSuppressed(Channel::Terrain) == 1u);
    CHECK(router.ChannelSuppressed(Channel::StaticWhitelist) == 1u);
    CHECK(router.ChannelSuppressed(Channel::SkinnedDynamic) == 1u);

    // Shadow cameras, water reflections, alpha groups, virtual-append, ortho, and transitioning stay untouched.
    static std::atomic<int> transCalls{0};
    transCalls.store(0);
    auto countingTransFalse = []() noexcept -> bool {
        transCalls.fetch_add(1, std::memory_order_relaxed);
        return false;
    };
    auto qShadow = makeQuery(staticShape, shadowCam);
    qShadow.isTransitioning = countingTransFalse;
    CHECK_FALSE(router.Evaluate(qShadow));
    CHECK_FALSE(router.Evaluate(makeQuery(terrainShape, reflCam)));
    CHECK_FALSE(router.Evaluate(makeQuery(skinnedShape, shadowCam)));
    CHECK(transCalls.load() == 0); // Non-main cameras skip transitioning check completely!

    {
        auto qAlpha = makeQuery(staticShape, worldCam);
        qAlpha.alphaGroupIndex = 0;
        CHECK_FALSE(router.Evaluate(qAlpha));
    }
    {
        auto qVirt = makeQuery(terrainShape, worldCam);
        qVirt.useVirtualAppend = true;
        CHECK_FALSE(router.Evaluate(qVirt));
    }
    {
        auto qOrtho = makeQuery(staticShape, worldCam);
        qOrtho.frustumOrtho = true;
        CHECK_FALSE(router.Evaluate(qOrtho));
    }
    {
        auto qTrans = makeQuery(staticShape, worldCam);
        qTrans.transitioning = true;
        CHECK_FALSE(router.Evaluate(qTrans));
    }

    // 3. Unified aux-pass guard: tlsAuxWorldPass, re-entrant AuxWorldPassScope, and 1:1 cubemap frustum
    //    prevent false drops across ALL 3 channels and count exact AuxPassSkips (non-matches do not inflate it).
    CHECK_FALSE(router.Evaluate(makeQuery(staticShape, worldCam, /*tlsAux=*/true)));
    CHECK(router.AuxPassSkips() == 1u);
    {
        OnVisibleRouter::AuxWorldPassScope outer(router, true);
        CHECK(router.InAuxWorldPass());
        {
            OnVisibleRouter::AuxWorldPassScope inner(router, true);
            CHECK_FALSE(router.Evaluate(makeQuery(terrainShape, worldCam)));
            CHECK_FALSE(router.Evaluate(makeQuery(staticShape, worldCam)));
            CHECK_FALSE(router.Evaluate(makeQuery(skinnedShape, worldCam)));
            CHECK_FALSE(router.Evaluate(makeQuery(normalShape, worldCam))); // non-match does not inflate auxSkips
        }
        CHECK(router.InAuxWorldPass()); // outer scope still active after inner exits
        CHECK_FALSE(router.Evaluate(makeQuery(staticShape, worldCam)));
    }
    CHECK_FALSE(router.InAuxWorldPass());
    CHECK(router.AuxPassSkips() == 5u);
    CHECK(router.ChannelAuxPassSkips(Channel::Terrain) == 1u);
    CHECK(router.ChannelAuxPassSkips(Channel::StaticWhitelist) == 3u);
    CHECK(router.ChannelAuxPassSkips(Channel::SkinnedDynamic) == 1u);

    // 1:1 cubemap frustum on non-square viewport rejects suppression and increments AuxPassSkips.
    {
        auto qCube = makeQuery(staticShape, worldCam);
        qCube.frustumLeft = -1.0f;
        qCube.frustumRight = 1.0f;
        qCube.frustumTop = 1.0f;
        qCube.frustumBottom = -1.0f;
        CHECK_FALSE(router.Evaluate(qCube));
        CHECK(router.AuxPassSkips() == 6u);
        CHECK(router.ChannelAuxPassSkips(Channel::StaticWhitelist) == 4u);
    }

    // Suppression resumes immediately once aux-pass scope exits.
    CHECK(router.Evaluate(makeQuery(staticShape, worldCam)));
    CHECK(router.ChannelSuppressed(Channel::StaticWhitelist) == 2u);

    // 4. Multi-threaded BSCullingJob worker stress:
    //    4 worker threads across 8 frame epochs validating Terrain + StaticWhitelist + SkinnedDynamic coexistence,
    //    zero false positives on sentinels, and zero false drops across workers during AuxWorldPassScope!
    router.DisarmAll();
    router.ResetDiagnostics();
    std::vector<std::uintptr_t> staticA, staticB, skinnedA, skinnedB;
    for (std::uintptr_t i = 0; i < 256u; ++i) {
        staticA.push_back(0x100000u + i * 0x40u);
        staticB.push_back(0x200000u + i * 0x40u);
        skinnedA.push_back(0x300000u + i * 0x40u);
        skinnedB.push_back(0x400000u + i * 0x40u);
    }
    const void* sentinelLo = reinterpret_cast<const void*>(0x008000u);
    const void* sentinelMid = reinterpret_cast<const void*>(0x100020u);
    const void* sentinelHi = reinterpret_cast<const void*>(0x900000u);

    std::uint64_t normalStaticHits = 0, normalSkinnedHits = 0, normalTerrainHits = 0, falsePos = 0, auxFalseDrops = 0;
    for (int epoch = 0; epoch < 8; ++epoch) {
        const auto& sAct = (epoch & 1) ? staticB : staticA;
        const auto& sInact = (epoch & 1) ? staticA : staticB;
        const auto& kAct = (epoch & 1) ? skinnedB : skinnedA;
        const auto& kInact = (epoch & 1) ? skinnedA : skinnedB;
        const bool isAuxEpoch = (epoch == 3 || epoch == 6);

        router.DisarmAll();
        router.PublishStaticWhitelist(sAct);
        router.PublishSkinnedSnapshot(kAct);
        router.ArmTerrain(worldCam, true);
        router.ArmStaticWhitelist(worldCam, true);
        router.ArmSkinned(worldCam, true);

        OnVisibleRouter::AuxWorldPassScope auxScope(router, isAuxEpoch);
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<std::uint64_t> eSHit{0}, eKHit{0}, eTHit{0}, eFp{0}, eAuxDrop{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                std::uint64_t lS = 0, lK = 0, lT = 0, lFp = 0, lAux = 0;
                for (std::size_t i = 0; i < 256u; ++i) {
                    const std::size_t idx = (i + static_cast<std::size_t>(t) * 29u) % sAct.size();
                    const void* sp = reinterpret_cast<const void*>(sAct[idx]);
                    const void* kp = reinterpret_cast<const void*>(kAct[idx]);
                    const void* sMiss = reinterpret_cast<const void*>(sInact[idx]);
                    const void* kMiss = reinterpret_cast<const void*>(kInact[idx]);
                    const bool hitS = router.Evaluate(makeQuery(sp, worldCam));
                    const bool hitK = router.Evaluate(makeQuery(kp, worldCam));
                    const bool hitT = router.Evaluate(makeQuery(terrainShape, worldCam));
                    if (isAuxEpoch) {
                        if (hitS || hitK || hitT) ++lAux;
                    } else {
                        if (hitS) ++lS;
                        if (hitK) ++lK;
                        if (hitT) ++lT;
                    }
                    if (router.Evaluate(makeQuery(sMiss, worldCam)) ||
                        router.Evaluate(makeQuery(kMiss, worldCam)) ||
                        router.Evaluate(makeQuery(sentinelLo, worldCam)) ||
                        router.Evaluate(makeQuery(sentinelMid, worldCam)) ||
                        router.Evaluate(makeQuery(sentinelHi, worldCam)) ||
                        router.Evaluate(makeQuery(sp, shadowCam))) {
                        ++lFp;
                    }
                }
                eSHit.fetch_add(lS, std::memory_order_relaxed);
                eKHit.fetch_add(lK, std::memory_order_relaxed);
                eTHit.fetch_add(lT, std::memory_order_relaxed);
                eFp.fetch_add(lFp, std::memory_order_relaxed);
                eAuxDrop.fetch_add(lAux, std::memory_order_relaxed);
            });
        }
        while (ready.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();
        normalStaticHits += eSHit.load();
        normalSkinnedHits += eKHit.load();
        normalTerrainHits += eTHit.load();
        falsePos += eFp.load();
        auxFalseDrops += eAuxDrop.load();
    }
    router.DisarmAll();

    // 6 normal epochs * 4 workers * 256 iterations = 6,144 exact hits per channel; 0 false positives; 0 aux drops!
    CHECK(normalStaticHits == 6u * 4u * 256u);
    CHECK(normalSkinnedHits == 6u * 4u * 256u);
    CHECK(normalTerrainHits == 6u * 4u * 256u);
    CHECK(falsePos == 0u);
    CHECK(auxFalseDrops == 0u);
    CHECK(router.ChannelSuppressed(Channel::Terrain) == 6u * 4u * 256u);
    CHECK(router.ChannelSuppressed(Channel::StaticWhitelist) == 6u * 4u * 256u);
    CHECK(router.ChannelSuppressed(Channel::SkinnedDynamic) == 6u * 4u * 256u);
    // 2 aux epochs * 4 workers * 256 iterations * 3 channels = 6,144 exact aux-pass saves!
    CHECK(router.AuxPassSkips() == 2u * 4u * 256u * 3u);
    CHECK(router.ChannelAuxPassSkips(Channel::Terrain) == 2u * 4u * 256u);
    CHECK(router.ChannelAuxPassSkips(Channel::StaticWhitelist) == 2u * 4u * 256u);
    CHECK(router.ChannelAuxPassSkips(Channel::SkinnedDynamic) == 2u * 4u * 256u);

    // 5. True concurrent writer + 4-reader race stress: writer continuously toggles arm/disarm and aux scope
    //    while 4 worker threads hammer Evaluate() without joining between toggles -> 0 false positives!
    {
        router.DisarmAll();
        router.ResetDiagnostics();
        router.PublishStaticWhitelist(staticA);
        router.PublishSkinnedSnapshot(skinnedA);
        std::atomic<bool> startRace{false};
        std::atomic<bool> stopRace{false};
        std::atomic<int> raceReady{0};
        std::atomic<std::uint64_t> raceFalsePos{0}, raceNormalHits{0};
        std::vector<std::thread> readers;
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&, t] {
                raceReady.fetch_add(1, std::memory_order_acq_rel);
                while (!startRace.load(std::memory_order_acquire)) std::this_thread::yield();
                std::uint64_t lFp = 0, lHits = 0;
                std::size_t step = 0;
                while (!stopRace.load(std::memory_order_acquire)) {
                    const std::size_t idx = (step + static_cast<std::size_t>(t) * 19u) % staticA.size();
                    const void* sp = reinterpret_cast<const void*>(staticA[idx]);
                    const void* kp = reinterpret_cast<const void*>(skinnedA[idx]);
                    if (router.Evaluate(makeQuery(sp, worldCam))) ++lHits;
                    if (router.Evaluate(makeQuery(kp, worldCam))) ++lHits;
                    if (router.Evaluate(makeQuery(terrainShape, worldCam))) ++lHits;
                    if (router.Evaluate(makeQuery(sentinelLo, worldCam)) ||
                        router.Evaluate(makeQuery(sentinelMid, worldCam)) ||
                        router.Evaluate(makeQuery(sentinelHi, worldCam)) ||
                        router.Evaluate(makeQuery(sp, shadowCam)) ||
                        router.Evaluate(makeQuery(sp, worldCam, /*tlsAux=*/true))) {
                        ++lFp;
                    }
                    ++step;
                }
                raceFalsePos.fetch_add(lFp, std::memory_order_relaxed);
                raceNormalHits.fetch_add(lHits, std::memory_order_relaxed);
            });
        }
        while (raceReady.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        startRace.store(true, std::memory_order_release);
        for (int iter = 0; iter < 1200; ++iter) {
            // Recycle the ring while readers are live, including Clear and differently sized snapshots.
            if ((iter & 7) == 0) router.ClearStaticWhitelist();
            const auto n = 1u + static_cast<unsigned>(iter) % staticA.size();
            router.PublishStaticWhitelist(std::span(staticA).first(n));
            router.PublishSkinnedSnapshot(std::span(skinnedA).first(n));
            router.ArmTerrain(worldCam, true);
            router.ArmStaticWhitelist(worldCam, true);
            router.ArmSkinned(worldCam, true);
            if ((iter & 3) == 0) {
                OnVisibleRouter::AuxWorldPassScope aux(router, true);
                std::this_thread::yield();
            }
            if ((iter & 1) == 0) {
                router.DisarmTerrain();
                router.DisarmStaticWhitelist();
                router.DisarmSkinned();
            }
        }
        stopRace.store(true, std::memory_order_release);
        for (auto& w : readers) w.join();
        router.DisarmAll();
        CHECK(raceFalsePos.load() == 0u);
        CHECK(raceNormalHits.load() > 0u);
    }
}
