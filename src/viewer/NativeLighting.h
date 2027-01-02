#pragma once
// Resolves private surfaces into the installed Community Shaders opaque G-buffer.
// Compile against the installed headers at startup. No host shaders are distributed.
#include <d3d11.h>
#include <wrl/client.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>
#include <DirectXMath.h>

namespace snan::viewer
{
    // Reserve 65 D24 codes (~3.874e-6) from the far plane so distant geometry beyond zFar
    // stays inside geometry depth for vanilla/CS fog, atmosphere, sun-rays, and ExtendedHorizon
    // (1e-6 ISSAOComposite/DeferredCompositeCS/ViewAtmosphere, 2.03e-6 Skyrim worldMaxDepth,
    // 3e-6 SunRaysPS, and 64/16777216 ExtendedHorizon::EmptyDepthThreshold).
    inline constexpr float kSkyDepthMargin = 65.f / 16777216.f;

    // The modules behind the two calls that Community Shaders replaces for its deferred pass. It patches both in
    // one go, or neither if something keeps it from starting. Null is no module.
    struct DeferredCalls
    {
        HMODULE renderer{}; // CommunityShaders.dll
        HMODULE game{}, self{};
        HMODULE site{};     // Before the blended decals. This plugin and others chain it.
        HMODULE anchor{};   // At the start of the world. Nothing of ours is there.
        bool sitePlugin{};  // `site` is an SKSE plugin
    };

    // Remember the renderer's identity, never a call target. A later plugin
    // may wrap the deferred pass and must remain first in the call chain.
    class DeferredPassOwnership
    {
    public:
        void ObservePostPostLoad(HMODULE renderer, HMODULE owner);
        bool OwnsCall(const DeferredCalls& calls) const;
        // Community Shaders is loaded and left both calls to the game.
        static bool Dormant(const DeferredCalls& calls);

    private:
        HMODULE confirmedRenderer_{};
    };

    // Needs no device. `directory` is the plugin's folder, `host` the installed Data/Shaders. `mipBiasIndex` receives
    // which float of the host's b5 is MipBias, or UINT_MAX when an older CS b5 has none. `warnings` is what the compiler
    // said about an accepted shader. `stereo` is for Skyrim VR, where the host keeps two cameras.
    std::optional<std::vector<char>> CompileCommunityLighting(const std::filesystem::path& directory,
        const std::filesystem::path& host, UINT& mipBiasIndex, std::string* error, std::string* warnings = nullptr,
        bool* outSnowCover = nullptr, bool virtualTerrain = false, bool* usesPages = nullptr,
        bool stereo = false);

    namespace community
    {
        // Shared by startup and the optional WARP material comparisons against installed host shaders.
        std::optional<std::vector<char>> CompileLighting(const std::filesystem::path& directory,
            const std::filesystem::path& host, bool virtualTerrain, UINT& mipBiasIndex, std::string* error,
            bool* usesPages = nullptr);
    }

    // The resolve is compiled once, at startup, for the layout of the host's shared (b5), feature (b6) and
    // per-frame (b12) buffers. They keep their size while the game runs. A new size means a new layout, for
    // example after a live change in the host's menu, and the installed lighting could then read light counts
    // from the wrong place and run long enough for a driver reset. Such frames keep the built-in lighting.
    class HostBufferSizes
    {
    public:
        static constexpr std::array<std::size_t, 3> slots{5, 6, 12};
        // Sizes in bytes of b5, b6 and b12, zero for an unbound slot. Returns the slot whose size differs
        // from the first one seen, or -1. Unbound slots are left for the caller to judge.
        int Check(const std::array<std::uint32_t, 3>& now) noexcept
        {
            for (std::size_t i = 0; i < now.size(); ++i) {
                if (!now[i]) continue;
                if (!first_[i]) first_[i] = now[i];
                else if (first_[i] != now[i]) return int(slots[i]);
            }
            return -1;
        }
        std::uint32_t First(std::size_t index) const noexcept { return first_[index]; }

    private:
        std::array<std::uint32_t, 3> first_{};
    };

    // Captured in the middle of the host's opaque pass, before any state guard replaces its bindings.
    struct NativeLightingInputs
    {
        template <class T> using ComPtr = Microsoft::WRL::ComPtr<T>;
        std::array<ID3D11RenderTargetView*, 8> targets{};
        std::array<ComPtr<ID3D11ShaderResourceView>, 128> textures;
        std::array<ComPtr<ID3D11Buffer>, 14> constants;
        // Optional host depth-copy SRVs (e.g. CS TerrainBlending's R32_FLOAT blendedDepthTexture installed on
        // kPOST_ZPREPASS_COPY/kMAIN while Standard-Z CS binds the R16_UNORM blendedDepthTexture16 copy to t17).
        ComPtr<ID3D11ShaderResourceView> hostDepthPostZ;
        ComPtr<ID3D11ShaderResourceView> hostDepthMain;

        void Capture(ID3D11DeviceContext& context);
        [[nodiscard]] bool HasTerrainPages() const noexcept;
    };

    struct NativeResolveConstants
    {
        DirectX::XMFLOAT4X4 invViewProjRel, skyViewProjRel;
        std::array<DirectX::XMFLOAT4, 3> ambient;
        float viewportOrigin[2], viewportSize[2];
        float sourceScale[2], minDepth, maxDepth;
        DirectX::XMFLOAT3 sunDirection;
        float emissionScale;
        DirectX::XMFLOAT3 sunColor;
        float specularScale;
        float grassBrightnessScale = 1.f;
        std::uint32_t snowCoverFlags = 0; // bit 0: CS Snow Cover active and required SRVs (t38, t44) bound
        std::uint32_t terrainPages = 0;   // non-zero when CS ExtendedMaterials TerrainVT pages are bound
        float grassSaturationScale = 1.f;
        float treeBrightnessScale = 1.f;
        float treeSaturationScale = 1.f;
        float objectBrightnessScale = 1.f;
        float objectSaturationScale = 1.f;
        std::uint32_t nearShadowFlags = 0; // non-zero when active-cell native directional shadow cascades are bound
        std::uint32_t eyeIndex = 0;        // 0 outside VR
        std::uint32_t nearShadowPad[2]{};
    };
    static_assert(offsetof(NativeResolveConstants, grassBrightnessScale) == 240);
    static_assert(offsetof(NativeResolveConstants, grassSaturationScale) == 252);
    static_assert(offsetof(NativeResolveConstants, treeBrightnessScale) == 256);
    static_assert(offsetof(NativeResolveConstants, treeSaturationScale) == 260);
    static_assert(offsetof(NativeResolveConstants, objectBrightnessScale) == 264);
    static_assert(offsetof(NativeResolveConstants, objectSaturationScale) == 268);
    static_assert(offsetof(NativeResolveConstants, nearShadowFlags) == 272);
    static_assert(sizeof(NativeResolveConstants) == 288);
}
