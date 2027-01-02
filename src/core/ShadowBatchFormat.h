#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace snan {

// Shared POD types for Stage 3a/3b: Active-Grid & Interior Static Shadow Batching (directional, frustum, parabolic).
// Used by both the SKSE active-scene extractor (src/skse/ActiveStaticShadowRegistry.*)
// and the D3D11 SM5.0 GPU shadow batcher (src/viewer/ShadowCascadeBatcher.*).

inline constexpr std::uint32_t kMaxShadowCascades = 12u; // 0..3 directional, 4..7 frustum spots, 8..11 parabolic omni
inline constexpr std::uint32_t kShadowChunkTriangles = 64u;
inline constexpr std::uint32_t kShadowChunkVertices = kShadowChunkTriangles * 3u;

enum ShadowInstanceFlags : std::uint32_t {
    kShadowFlagNone        = 0u,
    kShadowFlagAlphaTest   = 1u << 0u,
    kShadowFlagDoubleSided = 1u << 1u,
    kShadowFlagHidden      = 1u << 2u, // Dynamically evicted/disabled; culled on GPU without re-upload
    kShadowFlagNonUniform  = 1u << 3u, // Non-uniform or mirrored transform (disables normal-cone cull)
    kShadowFlagTreeSway    = 1u << 4u, // Swaying TREE caster subject to TreeWind + UE 5.8 WPO Disable Distance
};

struct ShadowVertex {
    float x{}, y{}, z{};
    float u{}, v{}; // Used only when kShadowFlagAlphaTest is set
};
static_assert(sizeof(ShadowVertex) == 20);

struct ShadowMeshData {
    std::vector<ShadowVertex> vertices;
    std::vector<std::uint32_t> indices; // 3 * triangleCount
    std::array<float, 4> localSphere{}; // center.xyz, radius
    std::uint32_t diffuseAtlasSlice{};  // 0 = opaque / untextured; > 0 = DiffuseAtlas slice
    float alphaThreshold{0.5f};
    bool isAlphaTest{};
    bool isDoubleSided{};
};

struct ShadowInstanceData {
    std::uint32_t meshIndex{};
    // Row-major 3x4 local -> world affine transform (matches Skyrim NiTransform -> row-vector mul).
    // Row 0: (m00, m10, m20, tx)? No — explicit row-vector convention matching NaniteInstanceGpu:
    //   world.x = dot(local, worldRow0.xyz) + worldRow0.w
    //   world.y = dot(local, worldRow1.xyz) + worldRow1.w
    //   world.z = dot(local, worldRow2.xyz) + worldRow2.w
    std::array<float, 4> worldRow0{1.f, 0.f, 0.f, 0.f};
    std::array<float, 4> worldRow1{0.f, 1.f, 0.f, 0.f};
    std::array<float, 4> worldRow2{0.f, 0.f, 1.f, 0.f};
    std::array<float, 4> worldSphere{}; // center.xyz, radius
    std::uint32_t flags{kShadowFlagNone};
};

// Cluster-DAG shadow instance (Track A M1, opt-in via NaniteShadowLod=true).
struct ShadowDagInstanceData {
    std::uint32_t assetIndex{};
    std::array<float, 4> worldRow0{1.f, 0.f, 0.f, 0.f};
    std::array<float, 4> worldRow1{0.f, 1.f, 0.f, 0.f};
    std::array<float, 4> worldRow2{0.f, 0.f, 1.f, 0.f};
    std::array<float, 4> worldSphere{}; // center.xyz, radius (optional; derived from asset sphere if radius <= 0)
    float maxScale{1.f};                // <= 0 -> derived from worldRow0..2
    std::uint32_t flags{kShadowFlagNone}; // kShadowFlagHidden | kShadowFlagNonUniform | kShadowFlagDoubleSided | kShadowFlagAlphaTest
};

} // namespace snan
