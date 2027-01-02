#pragma once

#include "core/SnanFormat.h"

#include <DirectXMath.h>
#include <d3d11.h>
#include <wrl/client.h>
#include <array>
#include <cstdint>
#include <vector>

namespace snan::viewer
{
    // One of the game's own targets and the view it was made for. The shadow mask must be full but not read yet.
    struct NativeSunView
    {
        ID3D11RenderTargetView* target = nullptr; // the mask, or the colour for the ground
        ID3D11ShaderResourceView* depth = nullptr;
        D3D11_VIEWPORT viewport{};
        DirectX::XMFLOAT4X4 viewProj{}; // relative to eye, matches depth
        DirectX::XMFLOAT3 eye{};
        float nativeRange = 0.0f; // the game's own sun shadows end here
        bool ground = false;      // shade the coarse ground, already drawn, outside the loaded cells
        std::int32_t loadedOrigin[2]{};
        std::uint32_t loadedCells[2]{}; // 8 x 8 bits from there, x first

        // Attachment starts streaming the row. Only completed cells have
        // handed the ground over to the game's shadow-receiving terrain.
        void MarkAttachedCell(int cellX, int cellY, bool refsFullyLoaded) noexcept
        {
            const int x = cellX - loadedOrigin[0], y = cellY - loadedOrigin[1];
            if (refsFullyLoaded && x >= 0 && x < 8 && y >= 0 && y < 8)
                loadedCells[y >> 2] |= 1u << ((y & 3) * 8 + x);
        }
    };

    // One stable orthographic sun view for the detailed outer grid. Coarse DAG
    // roots remain addressable even if the camera looks away from the caster.
    struct DistantSun
    {
        static constexpr std::uint32_t resolution = 2048;
        static constexpr float halfWidth = 24576.0f; // six cells each side
        static constexpr float halfDepth = 65536.0f;
        static constexpr float texel = 2 * halfWidth / resolution;

        // The coarsest copy of a cliff can be over a thousand units off: it then blackens the sunny face, or stands
        // behind it and shades nothing. That of an oak is a few sheets right through its crown. Whatever is further
        // off than this stays loaded in a finer copy as well.
        static constexpr float keptError = 100.0f;
        // World units the copy in the map may be off, for solid surfaces and for leaves.
        static constexpr float solidError = 200.0f, leafError = 100.0f;
        // Unused high bits of a group's depth, on the GPU only.
        static constexpr std::uint32_t rootGroup = 1u << 31, keptGroup = 1u << 30, leafGroup = 1u << 29;

        // Groups that are never streamed out: the roots, and all with an error above keptError. The error never
        // falls towards the roots, so every parent of such a group is one too.
        [[nodiscard]] static std::vector<std::uint8_t> KeptGroups(const SnanAsset& asset)
        {
            std::vector<std::uint8_t> kept(asset.groups.size(), 1u);
            for (const auto& c : asset.clusters)
                if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < kept.size())
                    kept[c.refinedGroup] = asset.groups[c.refinedGroup].error > keptError;
            return kept;
        }

        // A turn of the sun moves every shadow edge at once. Go from the last map to the new one over this time,
        // about how long the sun takes to turn far enough for the next at the usual timescale of 20.
        static constexpr float fadeSeconds = 1.25f;
        // Cosine of 2 degrees. After a wait or a jump in time the new light applies at once.
        static constexpr float fadeTurn = 0.99939f;

        struct Projection {
            DirectX::XMFLOAT4 x, y, z; // world -> D3D clip, w = 1
            DirectX::XMFLOAT4 scale;   // radius scale across, which of the two maps, radius scale in depth, texture dimension
        };
        static_assert(sizeof(Projection) == 64);
        struct Constants {
            Projection projection;
            std::uint32_t allCast;
            float solidError, leafError;
            std::uint32_t indexTriCapacity; // Ignored by legacy DistantSun.hlsl; used by NaniteSunShadowDag.hlsl
        };
        static_assert(sizeof(Constants) == 80);
        struct Timings {
            double cullMs = 0.0;
            double drawMs = 0.0;
            double rangeMs = 0.0;
            double totalMs = 0.0;
            std::uint32_t chunks = 0u;
            std::uint32_t draws = 0u;
            std::uint64_t refreshIndex = 0u;
            bool valid = false;
        };
        struct TimingSlot {
            Microsoft::WRL::ComPtr<ID3D11Query> disjoint;
            Microsoft::WRL::ComPtr<ID3D11Query> t0, t1, t2, t3;
            Microsoft::WRL::ComPtr<ID3D11Buffer> counters;
            std::uint64_t refreshIndex = 0u;
            std::uint32_t draws = 0u;
            bool pending = false;
        };
        static constexpr std::uint32_t timingRingSize = 4u;
        static bool Project(Projection& out, const DirectX::XMFLOAT3& camera,
                            const DirectX::XMFLOAT3& sun, const Projection* cached) noexcept;
        bool Allocate(ID3D11Device* device) noexcept;

        Microsoft::WRL::ComPtr<ID3D11DepthStencilView> dsv[2], rangeDsv[2]; // the map and the depth range of its blocks
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> mapSrv[2];         // the map alone, to work out the range
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;               // everything
        Microsoft::WRL::ComPtr<ID3D11Buffer> cb;
        Microsoft::WRL::ComPtr<ID3D11Buffer> counters;
        Microsoft::WRL::ComPtr<ID3D11RasterizerState> raster;
        std::array<TimingSlot, timingRingSize> timingRing{};
        std::uint32_t nextTimingSlot = 0u;
        Timings latestTimings{};
        Projection projection{}, previous{};
        static constexpr double never = -1.0e9;
        double turned = never; // when the current map began to replace the previous one
        float blend = 1.0f;    // from the previous map to the current one
        bool hasProjection{}, valid{}, failed{}; // Caster changes invalidate depth only.
        bool dagLod = false;                     // Track A M1: requested Cluster-DAG shadow LOD cache key (default OFF)
        bool drawnWithDag = false;               // True iff the currently cached sun map was drawn by DrawDistantSunDag()
        float errorTexels = 1.0f;
        HRESULT failHr = S_OK;
        const char* failStage = nullptr;
        enum class Casters : std::uint8_t { Distant, Overlap, All, Parent } casters{};
        std::uint64_t refreshes{};
    };
}
