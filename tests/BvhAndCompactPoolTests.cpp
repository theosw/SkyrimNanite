// Milestone 3 — Opt-in GPU hierarchical BVH traversal (GpuBvhCull=false) and
// segregated page-slab geometry streaming pool packing (CompactStreamingPool=false).
// Runs strictly on non-debug D3D11 WARP via tests/D3D11TestMain.cpp.

#include "TestDevice.h"
#include "core/DagBuilder.h"
#include "core/Quantization.h"
#include "viewer/CompactPoolAllocator.h"
#include "viewer/D3D11NaniteRenderer.h"

#include <DirectXMath.h>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace
{
using namespace DirectX;
using namespace snan;
using namespace snan::viewer;
namespace fs = std::filesystem;

XMFLOAT4X4 StoreM(XMMATRIX m)
{
    XMFLOAT4X4 out;
    XMStoreFloat4x4(&out, m);
    return out;
}

double ColorMae(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b)
{
    REQUIRE(a.size() == b.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (int c = 0; c < 4; ++c) {
            sum += std::abs(double((a[i] >> (c * 8)) & 0xFFu) - double((b[i] >> (c * 8)) & 0xFFu)) / 255.0;
        }
    }
    return a.empty() ? 0.0 : sum / static_cast<double>(a.size() * 4u);
}

float MaxDepthDiff(const std::vector<float>& a, const std::vector<float>& b)
{
    REQUIRE(a.size() == b.size());
    float best = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        best = std::max(best, std::abs(a[i] - b[i]));
    }
    return best;
}

// High-detail tessellated sphere built via real DagBuilder (4-ary clodBuildHierarchy).
SnanAsset MakeDagSphere(float radius, int rings, int segs, std::uint32_t matFlags = kMaterialFlagNone,
                        float r = 0.72f, float g = 0.68f, float b = 0.62f)
{
    RawSubmeshInput sm;
    sm.name = "bvh_sphere";
    sm.material.flags = matFlags;
    sm.material.baseColor[0] = r;
    sm.material.baseColor[1] = g;
    sm.material.baseColor[2] = b;
    sm.material.baseColor[3] = 1.0f;
    sm.material.alphaThreshold = (matFlags & kMaterialFlagAlphaTest) ? 0.5f : 0.0f;

    for (int y = 0; y <= rings; ++y) {
        const float v = float(y) / float(rings);
        const float phi = v * XM_PI;
        for (int x = 0; x <= segs; ++x) {
            const float u = float(x) / float(segs);
            const float theta = u * XM_2PI;
            const float sx = std::sin(phi) * std::cos(theta);
            const float sy = std::sin(phi) * std::sin(theta);
            const float sz = std::cos(phi);
            RawVertex rv{};
            rv.position = { sx * radius, sy * radius, sz * radius };
            rv.normal = { sx, sy, sz };
            rv.uv = { u * 2.0f, v * 2.0f };
            sm.vertices.push_back(rv);
        }
    }
    for (int y = 0; y < rings; ++y) {
        for (int x = 0; x < segs; ++x) {
            const std::uint32_t i0 = static_cast<std::uint32_t>(y * (segs + 1) + x);
            const std::uint32_t i1 = i0 + 1u;
            const std::uint32_t i2 = i0 + static_cast<std::uint32_t>(segs + 1);
            const std::uint32_t i3 = i2 + 1u;
            if (y != 0) {
                sm.indices.push_back(i0); sm.indices.push_back(i2); sm.indices.push_back(i1);
            }
            if (y != rings - 1) {
                sm.indices.push_back(i1); sm.indices.push_back(i2); sm.indices.push_back(i3);
            }
        }
    }
    DagBuildConfig cfg;
    SnanAsset asset;
    std::string err;
    REQUIRE(BuildSnanAsset({ sm }, cfg, asset, &err));
    REQUIRE(!asset.bvhNodes.empty());
    return asset;
}

// Synthetic MiniDagBuilder-style asset with 8-ary internal root, single-group level wrapped in 1-child internal root,
// and an explicit empty level node (groupIndex=-1, childCount=0).
SnanAsset MakeMiniDag8AryAsset()
{
    SnanAsset a;
    a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    m.baseColor[0] = 0.45f; m.baseColor[1] = 0.75f; m.baseColor[2] = 0.55f; m.baseColor[3] = 1.0f;
    a.materials.push_back(m);

    // 10 groups at depth 0 (forces 8-ary internal grouping + 2-child tail) + 1 group at depth 2 (skips empty depth 1).
    auto addQuadGroup = [&](float cx, float cz, float halfW, std::uint32_t depth, float errVal, std::int32_t refined) {
        const std::uint32_t vBase = static_cast<std::uint32_t>(a.vertices.size());
        const std::uint32_t tBase = static_cast<std::uint32_t>(a.packedTriangles.size());
        const std::uint32_t cBase = static_cast<std::uint32_t>(a.clusters.size());
        const std::uint32_t gIdx = static_cast<std::uint32_t>(a.groups.size());
        const std::array<std::array<float, 3>, 4> pts{{
            { cx - halfW, 0.0f, cz - halfW }, { cx + halfW, 0.0f, cz - halfW },
            { cx + halfW, 0.0f, cz + halfW }, { cx - halfW, 0.0f, cz + halfW }
        }};
        for (int k = 0; k < 4; ++k) {
            SnanGpuVertex v{};
            v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
            v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
            v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
            v.uvHalf = PackHalf2(float(k & 1), float(k >> 1));
            v.colorRgba8 = 0xFFFFFFFFu;
            a.vertices.push_back(v);
        }
        a.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
        a.packedTriangles.push_back(0u | (2u << 8) | (3u << 16));
        SnanGpuCluster c{};
        c.center[0] = cx; c.center[1] = 0.0f; c.center[2] = cz;
        c.radius = halfW * 1.5f;
        c.aabbMin[0] = cx - halfW; c.aabbMin[1] = -1.0f; c.aabbMin[2] = cz - halfW;
        c.aabbMax[0] = cx + halfW; c.aabbMax[1] = 1.0f; c.aabbMax[2] = cz + halfW;
        c.vertexOffset = vBase;
        c.triangleOffset = tBase;
        c.refinedGroup = refined;
        c.parentGroup = static_cast<std::int32_t>(gIdx);
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, static_cast<std::uint8_t>(depth), kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        a.clusters.push_back(c);

        SnanGpuGroup g{};
        g.center[0] = cx; g.center[1] = 0.0f; g.center[2] = cz;
        g.radius = halfW * 1.5f;
        g.error = errVal;
        g.clusterOffset = cBase;
        g.clusterCount = 1u;
        g.depth = depth;
        a.groups.push_back(g);
    };

    for (int i = 0; i < 10; ++i) {
        addQuadGroup((float(i) - 4.5f) * 28.0f, 0.0f, 10.0f, 0u, 10.0f, -1);
    }
    // Depth-2 root group 10 holds 10 coarse clusters refining to depth-0 groups 0..9 (keeps parentGroup == 10 and makes all 10 streamable).
    {
        const std::uint32_t vBase = static_cast<std::uint32_t>(a.vertices.size());
        const std::uint32_t tBase = static_cast<std::uint32_t>(a.packedTriangles.size());
        const std::uint32_t cBase = static_cast<std::uint32_t>(a.clusters.size());
        const std::array<std::array<float, 3>, 4> pts{{
            { -20.0f, 0.0f, -20.0f }, { 20.0f, 0.0f, -20.0f },
            { 20.0f, 0.0f, 20.0f }, { -20.0f, 0.0f, 20.0f }
        }};
        for (int k = 0; k < 4; ++k) {
            SnanGpuVertex v{};
            v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
            v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
            v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
            v.uvHalf = PackHalf2(float(k & 1), float(k >> 1));
            v.colorRgba8 = 0xFFFFFFFFu;
            a.vertices.push_back(v);
        }
        a.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
        a.packedTriangles.push_back(0u | (2u << 8) | (3u << 16));
        for (int i = 0; i < 10; ++i) {
            const float cx = (float(i) - 4.5f) * 28.0f;
            SnanGpuCluster c{};
            c.center[0] = cx; c.center[1] = 0.0f; c.center[2] = 0.0f;
            c.radius = 25.0f;
            c.aabbMin[0] = cx - 10.0f; c.aabbMin[1] = -1.0f; c.aabbMin[2] = -10.0f;
            c.aabbMax[0] = cx + 10.0f; c.aabbMax[1] = 1.0f; c.aabbMax[2] = 10.0f;
            c.vertexOffset = vBase; c.triangleOffset = tBase;
            c.refinedGroup = i; c.parentGroup = 10;
            c.packedCounts = PackClusterCounts(4u, 2u);
            c.packedMeta = PackClusterMeta(0u, 2u, kClusterFlagDoubleSided);
            c.packedCone = 0x7F000000u;
            a.clusters.push_back(c);
        }
        SnanGpuGroup g{};
        g.center[0] = 0.0f; g.center[1] = 0.0f; g.center[2] = 0.0f;
        g.radius = 160.0f; g.error = 1.0e20f;
        g.clusterOffset = cBase; g.clusterCount = 10u; g.depth = 2u;
        a.groups.push_back(g);
    }

    // 3 level roots at indices 0, 1, 2.
    a.bvhNodes.resize(3u);
    auto pushLeaf = [&](std::uint32_t gIdx) {
        const auto& g = a.groups[gIdx];
        SnanGpuBvhNode n{};
        n.center[0] = g.center[0]; n.center[1] = g.center[1]; n.center[2] = g.center[2];
        n.radius = g.radius; n.error = g.error;
        n.groupIndex = static_cast<std::int32_t>(gIdx);
        a.bvhNodes.push_back(n);
    };
    // Level 0: 10 leaves -> 2 tight internal 8-ary nodes (8 left + 2 right) -> root 0.
    const std::uint32_t l0LeafStart = static_cast<std::uint32_t>(a.bvhNodes.size());
    for (std::uint32_t i = 0u; i < 10u; ++i) pushLeaf(i);
    const std::uint32_t l0IntStart = static_cast<std::uint32_t>(a.bvhNodes.size());
    SnanGpuBvhNode i0{}; i0.center[0] = -28.0f; i0.radius = 115.0f; i0.error = 10.0f; i0.groupIndex = -1; i0.childOffset = l0LeafStart; i0.childCount = 8u;
    SnanGpuBvhNode i1{}; i1.center[0] = 112.0f; i1.radius = 30.0f; i1.error = 10.0f; i1.groupIndex = -1; i1.childOffset = l0LeafStart + 8u; i1.childCount = 2u;
    a.bvhNodes.push_back(i0);
    a.bvhNodes.push_back(i1);
    a.bvhNodes[0] = { { 0.0f, 0.0f, 0.0f }, 155.0f, 10.0f, -1, l0IntStart, 2u };
    // Level 1: explicit empty root.
    a.bvhNodes[1] = { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f, -1, 0u, 0u };
    // Level 2: single-group level wrapped in a 1-child internal root (MiniDagBuilder layout).
    const std::uint32_t l2LeafIdx = static_cast<std::uint32_t>(a.bvhNodes.size());
    pushLeaf(10u);
    a.bvhNodes[2] = { { 0.0f, 0.0f, 0.0f }, 40.0f, 1.0e20f, -1, l2LeafIdx, 1u };

    SnanSubmeshRecord sm{};
    sm.materialIndex = 0u;
    sm.groupOffset = 0u; sm.groupCount = static_cast<std::uint32_t>(a.groups.size());
    sm.clusterOffset = 0u; sm.clusterCount = static_cast<std::uint32_t>(a.clusters.size());
    sm.bvhNodeOffset = 0u; sm.bvhNodeCount = static_cast<std::uint32_t>(a.bvhNodes.size());
    sm.levelCount = 3u;
    sm.aabbMin[0] = -150.0f; sm.aabbMin[1] = -2.0f; sm.aabbMin[2] = -25.0f;
    sm.aabbMax[0] = 150.0f; sm.aabbMax[1] = 2.0f; sm.aabbMax[2] = 25.0f;
    a.submeshes.push_back(sm);
    for (int k = 0; k < 3; ++k) { a.aabbMin[k] = sm.aabbMin[k]; a.aabbMax[k] = sm.aabbMax[k]; }
    a.boundingSphere[3] = 160.0f;
    return a;
}

// Synthetic single-level asset with controllable per-cluster (vertexCount, triangleCount) for CompactStreamingPool density tests.
SnanAsset MakeMixedClusterAsset(int groupCount, std::uint16_t vertsPerCluster, std::uint16_t trisPerCluster, float yBase)
{
    SnanAsset a;
    a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    m.baseColor[0] = 0.7f; m.baseColor[1] = 0.55f; m.baseColor[2] = 0.35f; m.baseColor[3] = 1.0f;
    a.materials.push_back(m);

    // Pinned root group (depth 1, parentGroup chain keeps streaming monotonic).
    auto addCluster = [&](std::uint32_t gIdx, float cx, float cz, std::uint16_t vc, std::uint16_t tc, std::int32_t refined) {
        const std::uint32_t vBase = static_cast<std::uint32_t>(a.vertices.size());
        const std::uint32_t tBase = static_cast<std::uint32_t>(a.packedTriangles.size());
        for (std::uint16_t i = 0; i < vc; ++i) {
            const float ang = float(i) * XM_2PI / float(std::max<std::uint16_t>(vc, 1u));
            SnanGpuVertex v{};
            v.pos[0] = cx + std::cos(ang) * 4.0f;
            v.pos[1] = yBase;
            v.pos[2] = cz + std::sin(ang) * 4.0f;
            v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
            v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
            v.uvHalf = PackHalf2(float(i % 2u), float((i / 2u) % 2u));
            v.colorRgba8 = 0xFFFFFFFFu;
            a.vertices.push_back(v);
        }
        for (std::uint16_t t = 0; t < tc; ++t) {
            const std::uint32_t i0 = 0u;
            const std::uint32_t i1 = static_cast<std::uint32_t>(1u + (t % std::max<std::uint16_t>(vc - 2u, 1u)));
            const std::uint32_t i2 = static_cast<std::uint32_t>(1u + ((t + 1u) % std::max<std::uint16_t>(vc - 2u, 1u)));
            a.packedTriangles.push_back(i0 | (i1 << 8) | (i2 << 16));
        }
        SnanGpuCluster c{};
        c.center[0] = cx; c.center[1] = yBase; c.center[2] = cz; c.radius = 6.0f;
        c.aabbMin[0] = cx - 5.0f; c.aabbMin[1] = yBase - 1.0f; c.aabbMin[2] = cz - 5.0f;
        c.aabbMax[0] = cx + 5.0f; c.aabbMax[1] = yBase + 1.0f; c.aabbMax[2] = cz + 5.0f;
        c.vertexOffset = vBase; c.triangleOffset = tBase;
        c.parentGroup = static_cast<std::int32_t>(gIdx);
        c.refinedGroup = refined;
        c.packedCounts = PackClusterCounts(vc, tc);
        c.packedMeta = PackClusterMeta(0u, refined >= 0 ? 1u : 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        a.clusters.push_back(c);
    };

    // Group 0 is the root (depth 1, high error) with `groupCount` clusters refining to groups 1..groupCount.
    const int cols = std::min(groupCount, 20);
    const int rows = (groupCount + cols - 1) / cols;
    auto groupCenter = [&](int i) {
        const float cx = (float(i % cols) - 0.5f * float(cols - 1)) * 5.0f;
        const float cz = (float(i / cols) - 0.5f * float(rows - 1)) * 5.0f;
        return std::pair{ cx, cz };
    };
    const std::uint32_t rootClusterBase = static_cast<std::uint32_t>(a.clusters.size());
    for (int i = 0; i < groupCount; ++i) {
        const auto [cx, cz] = groupCenter(i);
        addCluster(0u, cx, cz, 6u, 4u, i + 1);
    }
    SnanGpuGroup root{};
    root.center[0] = 0.0f; root.center[1] = yBase; root.center[2] = 0.0f;
    root.radius = 120.0f; root.error = 1.0e20f;
    root.clusterOffset = rootClusterBase; root.clusterCount = static_cast<std::uint32_t>(groupCount);
    root.depth = 1u;
    a.groups.push_back(root);

    for (int i = 0; i < groupCount; ++i) {
        const auto [cx, cz] = groupCenter(i);
        const std::uint32_t gIdx = static_cast<std::uint32_t>(a.groups.size());
        const std::uint32_t cBase = static_cast<std::uint32_t>(a.clusters.size());
        addCluster(gIdx, cx, cz, vertsPerCluster, trisPerCluster, -1);
        SnanGpuGroup g{};
        g.center[0] = cx; g.center[1] = yBase; g.center[2] = cz;
        g.radius = 6.0f; g.error = 50.0f; // > threshold so GPU requests refinement, <= DistantSun::keptError (100) so streamable.
        g.clusterOffset = cBase; g.clusterCount = 1u;
        g.depth = 0u;
        a.groups.push_back(g);
    }
    SnanSubmeshRecord sm{};
    sm.materialIndex = 0u; sm.groupCount = static_cast<std::uint32_t>(a.groups.size());
    sm.clusterCount = static_cast<std::uint32_t>(a.clusters.size()); sm.levelCount = 2u;
    sm.aabbMin[0] = -80.0f; sm.aabbMin[1] = yBase - 2.0f; sm.aabbMin[2] = -80.0f;
    sm.aabbMax[0] = 80.0f; sm.aabbMax[1] = yBase + 2.0f; sm.aabbMax[2] = 80.0f;
    a.submeshes.push_back(sm);
    for (int k = 0; k < 3; ++k) { a.aabbMin[k] = sm.aabbMin[k]; a.aabbMax[k] = sm.aabbMax[k]; }
    a.boundingSphere[3] = 120.0f;
    return a;
}

} // namespace

TEST_CASE("Milestone 3 options default OFF in configs and shipped INI", "[stage1][gpu-bvh][compact-pool][default-off]")
{
    const RendererConfig cfg{};
    CHECK_FALSE(cfg.gpuBvhCull);
    CHECK_FALSE(cfg.compactStreamingPool);
    CHECK_FALSE(cfg.naniteBitstreamCompression);
    CHECK_FALSE(cfg.compressedVramPool);
    CHECK(cfg.decodedCacheMB == 32u);

    const fs::path iniPath = fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini";
    std::ifstream in(iniPath);
    REQUIRE(in.is_open());
    const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(content.find("GpuBvhCull=false") != std::string::npos);
    CHECK(content.find("CompactStreamingPool=false") != std::string::npos);
    CHECK(content.find("NaniteBitstreamCompression=false") != std::string::npos);
    CHECK(content.find("SnanV2Format=false") != std::string::npos);
    CHECK(content.find("CompressedVramPool=false") != std::string::npos);
    CHECK(content.find("DecodedCacheMB=32") != std::string::npos);
}

TEST_CASE("CompressedVramPool staged fallback reason survives background AdoptUpload", "[stage1][default-off][compressed-vram]")
{
    D3D11NaniteRenderer live;
    RendererConfig cfg{};
    cfg.width = 64u;
    cfg.height = 64u;
    cfg.compressedVramPool = true;
    cfg.decodedCacheMB = 16u;
    std::string err;
    test::CheckInitialized(live.Initialize(cfg, &err), err);

    auto upload = live.NewUploadTarget();
    REQUIRE(upload != nullptr);
    SnanAsset wall;
    {
        SnanMaterialRecord m;
        m.flags = kMaterialFlagDoubleSided;
        wall.materials.push_back(m);
        for (int k = 0; k < 3; ++k) {
            SnanGpuVertex v{};
            v.pos[0] = k == 1 ? 10.f : 0.f;
            v.pos[1] = k == 2 ? 10.f : 0.f;
            v.octNormal = EncodeOctahedralSnorm16(0.f, 0.f, 1.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.colorRgba8 = 0xFFFFFFFFu;
            v.aux = 0x0000FF00u;
            wall.vertices.push_back(v);
        }
        wall.packedTriangles.push_back(PackTriangle(0, 1, 2));
        SnanGpuGroup g{};
        g.radius = 15.f;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        wall.groups.push_back(g);
        SnanGpuCluster c{};
        c.radius = 15.f;
        c.aabbMax[0] = c.aabbMax[1] = 10.f;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(3, 1);
        c.packedMeta = PackClusterMeta(0, 0, kClusterFlagDoubleSided | kClusterFlagTerminalRoot);
        c.packedCone = PackConeSnorm8(0, 0, 0, 127);
        wall.clusters.push_back(c);
        SnanSubmeshRecord sm{};
        sm.groupCount = sm.clusterCount = sm.levelCount = 1u;
        sm.aabbMax[0] = sm.aabbMax[1] = 10.f;
        wall.submeshes.push_back(sm);
        wall.aabbMax[0] = wall.aabbMax[1] = 10.f;
        wall.boundingSphere[3] = 15.f;
    }
    const std::uint32_t assetIdx = upload->AddAsset(wall);
    DirectX::XMFLOAT4X4 id{};
    DirectX::XMStoreFloat4x4(&id, DirectX::XMMatrixIdentity());
    upload->AddInstance(assetIdx, id);
    REQUIRE(upload->CommitScene(&err));
    CHECK(upload->UsingCompressedVramPool());
    CHECK(upload->CompressedVramPoolFallbackReason().empty());
    REQUIRE(live.AdoptUpload(*upload));
    CHECK(live.UsingCompressedVramPool());
    CHECK(live.CompressedVramPoolFallbackReason().empty());
    CHECK(live.StreamingStats().compressedVramPool);
    CHECK(live.StreamingStats().decodedCacheSlotsTotal >= 1u);

    // Also verify fallback reason survives background AdoptUpload when an empty scene falls back.
    live.ReleaseSceneBuffers();
    auto emptyUpload = live.NewUploadTarget();
    REQUIRE(emptyUpload != nullptr);
    REQUIRE(emptyUpload->CommitScene(&err));
    CHECK_FALSE(emptyUpload->UsingCompressedVramPool());
    CHECK_FALSE(emptyUpload->CompressedVramPoolFallbackReason().empty());
    REQUIRE(live.AdoptUpload(*emptyUpload));
    CHECK_FALSE(live.UsingCompressedVramPool());
    CHECK(live.CompressedVramPoolFallbackReason().find("empty scene") != std::string::npos);
}

SnanAsset MakeOccluderWall(float halfW, float halfH)
{
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided;
    m.baseColor[0] = 0.25f; m.baseColor[1] = 0.28f; m.baseColor[2] = 0.32f; m.baseColor[3] = 1.0f;
    SnanAsset a;
    a.materials.push_back(m);
    const std::array<std::array<float, 3>, 4> pts{{
        { -halfW, 0.0f, -halfH }, { halfW, 0.0f, -halfH },
        { halfW, 0.0f, halfH }, { -halfW, 0.0f, halfH }
    }};
    for (int k = 0; k < 4; ++k) {
        SnanGpuVertex v{};
        v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
        v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
        v.uvHalf = PackHalf2(float(k & 1), float(k >> 1));
        v.colorRgba8 = 0xFFFFFFFFu;
        a.vertices.push_back(v);
    }
    a.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
    a.packedTriangles.push_back(0u | (2u << 8) | (3u << 16));
    SnanGpuCluster c{};
    c.radius = std::sqrt(halfW * halfW + halfH * halfH);
    c.aabbMin[0] = -halfW; c.aabbMin[1] = -1.0f; c.aabbMin[2] = -halfH;
    c.aabbMax[0] = halfW; c.aabbMax[1] = 1.0f; c.aabbMax[2] = halfH;
    c.refinedGroup = -1; c.parentGroup = 0;
    c.packedCounts = PackClusterCounts(4u, 2u);
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u;
    a.clusters.push_back(c);
    SnanGpuGroup g{};
    g.radius = c.radius; g.error = 1.0e20f; g.clusterCount = 1u;
    a.groups.push_back(g);
    SnanSubmeshRecord sm{};
    sm.groupCount = 1u; sm.clusterCount = 1u; sm.levelCount = 1u;
    std::copy_n(c.aabbMin, 3, sm.aabbMin);
    std::copy_n(c.aabbMax, 3, sm.aabbMax);
    a.submeshes.push_back(sm);
    std::copy_n(c.aabbMin, 3, a.aabbMin);
    std::copy_n(c.aabbMax, 3, a.aabbMax);
    a.boundingSphere[3] = c.radius;
    return a;
}

TEST_CASE("GpuBvhCull matches flat SelectLevels across 4-ary DagBuilder, 8-ary MiniDag, frustum pruning, AlphaTest foliage sway, and Phase 2 Hi-Z", "[stage1][gpu][gpu-bvh][parity]")
{
    constexpr UINT w = 320, h = 240;
    const auto sphereA = MakeDagSphere(40.0f, 36, 48, kMaterialFlagNone, 0.8f, 0.6f, 0.45f);
    const auto sphereFoliage = MakeDagSphere(30.0f, 24, 32,
        kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage, 0.3f, 0.7f, 0.35f);
    const auto mini8 = MakeMiniDag8AryAsset();
    const auto occluder = MakeOccluderWall(45.0f, 45.0f);

    auto runScene = [&](bool useBvh, bool stream) {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w; cfg.height = h;
        cfg.gpuBvhCull = useBvh;
        cfg.gpuBvhMinClusters = 0u; // Always-on BVH parity across small synthetic assets.
        if (stream) {
            cfg.geometryPoolMB = 1u;
            cfg.streamBudgetMBPerFrame = 1u;
        }
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto aS = r.AddAsset(sphereA);
        const auto aF = r.AddAsset(sphereFoliage);
        const auto aM = r.AddAsset(mini8);
        const auto aO = r.AddAsset(occluder);
        // Occluder blocks sphere at (0, 220, 0) on frame 0; lateral jump on frame 1 triggers Phase 2 rescue!
        r.AddInstance(aO, StoreM(XMMatrixTranslation(0.0f, 110.0f, 0.0f)));
        r.AddInstance(aS, StoreM(XMMatrixTranslation(0.0f, 220.0f, 0.0f)));
        r.AddInstance(aS, StoreM(XMMatrixTranslation(-110.0f, 320.0f, 20.0f)));
        r.AddInstance(aS, StoreM(XMMatrixTranslation(900.0f, 300.0f, 0.0f)));   // instance frustum culled
        r.AddInstance(aS, StoreM(XMMatrixTranslation(0.0f, 950.0f, 0.0f)));     // distant LOD
        // Real AlphaTest|DoubleSided|Foliage + treePlacement enables BlendFoliage & swayPad.
        r.AddInstance(aF, StoreM(XMMatrixTranslation(115.0f, 260.0f, -15.0f)), kInvalidCell, {}, 0u, true, false);
        // Shifted right so root + left i0 subtree stay visible across frame 0 (camX=0) and frame 1 (camX=95)
        // while right i1 subtree stays strictly outside the right frustum plane (H1/H2).
        r.AddInstance(aM, StoreM(XMMatrixTranslation(225.0f, 190.0f, 0.0f)));
        REQUIRE(r.CommitScene(&err));
        REQUIRE(r.UsingGpuBvhCull() == useBvh);

        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs;
        rs.reverseZ = true; rs.enableHiZ = true; rs.errorThresholdPx = 1.5f;
        rs.treeWind = { 1.0f, 0.0f, 1.5f, 1.25f };

        // Frame 0: verify partial residency before flush when streaming is enabled.
        r.RenderFrame(cam, rs);
        const auto sPreFlush = r.StreamingStats();
        if (stream) {
            CHECK(sPreFlush.residentGroups < sPreFlush.totalGroups);
            r.FlushStreamingSync();
            CHECK(r.ValidateStreamingInvariants().empty());
            r.RenderFrame(cam, rs); // Populate Hi-Z with flushed geometry at frame 0 pose.
        }
        const auto s0 = r.ReadbackLastFrameStats();
        const auto b0 = r.ReadbackBvhCullStats();
        // Frame 1: jump laterally to trigger Phase 2 disocclusion rescue (read immediately, no extra same-pose frame!).
        cam.position = { 95.0f, 0.0f, 0.0f };
        r.RenderFrame(cam, rs);
        const auto s1 = r.ReadbackLastFrameStats();
        const auto b1 = r.ReadbackBvhCullStats();
        const auto gs1 = r.StreamingStats();
        std::vector<std::uint32_t> color;
        std::vector<float> depth;
        REQUIRE(r.ReadbackColorRgba8(color));
        REQUIRE(r.ReadbackDepth(depth));
        return std::tuple{ std::move(color), std::move(depth), s0, s1, b0, b1, gs1 };
    };

    for (bool stream : { false, true }) {
        CAPTURE(stream);
        auto [cF, dF, s0F, s1F, b0F, b1F, gsF] = runScene(false, stream);
        auto [cB, dB, s0B, s1B, b0B, b1B, gsB] = runScene(true, stream);
        (void)b0F; (void)b1F;
        REQUIRE(s0F.valid); REQUIRE(s0B.valid);
        REQUIRE(s1F.valid); REQUIRE(s1B.valid);
        REQUIRE(b0B.active); REQUIRE(b1B.active);
        const double mae = ColorMae(cF, cB);
        const float dDiff = MaxDepthDiff(dF, dB);
        const std::uint32_t p2F = s1F.raw[kStatPhase2RescuedInstances] + s1F.Phase2RescuedClusters();
        const std::uint32_t p2B = s1B.raw[kStatPhase2RescuedInstances] + s1B.Phase2RescuedClusters();
        std::printf("[gpu-bvh] stream=%d vis=%u/%u dagSel=%u/%u fCull=%u/%u drawn=%u/%u tris=%u/%u p2=%u/%u res=%u/%u ev=%llu/%llu bvh(r=%u n=%u pe=%u pf=%u l=%u c=%u) MAE=%.6e depthDiff=%.6e\n",
            int(stream), s1B.VisibleInstances(), s1F.VisibleInstances(),
            s1B.DagSelectedClusters(), s1F.DagSelectedClusters(),
            s1B.FrustumCulledClusters(), s1F.FrustumCulledClusters(),
            s1B.DrawnClusters(), s1F.DrawnClusters(),
            s1B.VisibleTriangles(), s1F.VisibleTriangles(),
            p2B, p2F,
            gsB.residentGroups, gsF.residentGroups,
            (unsigned long long)gsB.totalEvicted, (unsigned long long)gsF.totalEvicted,
            b1B.rootsEmitted, b1B.nodesVisited, b1B.nodesPrunedError, b1B.nodesPrunedFrustum,
            b1B.leavesVisited, b1B.candidatesEmitted, mae, dDiff);
        CHECK(s1B.VisibleInstances() == s1F.VisibleInstances());
        if (stream) {
            // H1: out-of-frustum subtree still records cut-used feedback, exact residency/eviction & DAG/frustum counts!
            CHECK(s1B.DagSelectedClusters() == s1F.DagSelectedClusters());
            CHECK(s1B.FrustumCulledClusters() == s1F.FrustumCulledClusters());
            CHECK(gsB.residentGroups == gsF.residentGroups);
            CHECK(gsB.totalEvicted == gsF.totalEvicted);
        } else {
            CHECK(s1B.DagSelectedClusters() <= s1F.DagSelectedClusters());
        }
        CHECK(s1B.DrawnClusters() == s1F.DrawnClusters());
        CHECK(s1B.VisibleTriangles() == s1F.VisibleTriangles());
        CHECK(p2B > 0u);
        CHECK(p2B == p2F);
        CHECK(b1B.nodesPrunedFrustum > 0u);
        CHECK(mae == 0.0);
        CHECK(dDiff == 0.0f);
    }

    // Pure 4-ary DagBuilder deep internal-node walk verification (no MiniDag instances present).
    {
        const auto fineSphere = MakeDagSphere(40.0f, 64, 96, kMaterialFlagNone, 0.7f, 0.6f, 0.5f);
        auto runPure4Ary = [&](bool useBvh) {
            D3D11NaniteRenderer r;
            RendererConfig cfg; cfg.width = w; cfg.height = h; cfg.gpuBvhCull = useBvh; cfg.gpuBvhMinClusters = 0u;
            std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
            r.AddInstance(r.AddAsset(fineSphere), StoreM(XMMatrixTranslation(0.0f, 110.0f, 0.0f)));
            REQUIRE(r.CommitScene(&err));
            Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = 0.5f;
            r.RenderFrame(cam, rs);
            std::vector<std::uint32_t> color; std::vector<float> depth;
            REQUIRE(r.ReadbackColorRgba8(color)); REQUIRE(r.ReadbackDepth(depth));
            return std::tuple{ std::move(color), std::move(depth), r.ReadbackLastFrameStats(), r.ReadbackBvhCullStats() };
        };
        auto [cF, dF, sF, bF] = runPure4Ary(false);
        auto [cB, dB, sB, bB] = runPure4Ary(true);
        (void)bF;
        const double mae = ColorMae(cF, cB);
        const float dDiff = MaxDepthDiff(dF, dB);
        std::printf("[gpu-bvh] pure-4ary drawn=%u/%u bvh(r=%u n=%u l=%u pe=%u pf=%u) MAE=%.6e depthDiff=%.6e\n",
            sB.DrawnClusters(), sF.DrawnClusters(), bB.rootsEmitted, bB.nodesVisited, bB.leavesVisited,
            bB.nodesPrunedError, bB.nodesPrunedFrustum, mae, dDiff);
        CHECK(bB.active);
        CHECK(bB.nodesVisited > bB.leavesVisited);
        CHECK(sB.DrawnClusters() == sF.DrawnClusters());
        CHECK(mae == 0.0);
        CHECK(dDiff == 0.0f);
    }

    // NEW-2 (H1 resident-subtree eviction parity): load i1 (groups 8 & 9) while in view on step 1, then
    // stream Z-separated compTop (+165) on step 2 and compBot (-165) on step 3 (250+250+10 = 510 > 409 slots)
    // so cold compTop groups evict (>= 50) while i1 stays frustum-pruned and protected by H1 feedback.
    // Step 4 snaps back to mini8 with NO flush, proving i1 was never evicted in step 3.
    {
        const auto compTop = MakeMixedClusterAsset(250, 64u, 128u, 0.0f);
        const auto compBot = MakeMixedClusterAsset(250, 64u, 128u, 0.0f);
        auto runH1Evict = [&](bool useBvh) {
            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = w; cfg.height = h;
            cfg.gpuBvhCull = useBvh;
            cfg.gpuBvhMinClusters = 0u;
            cfg.geometryPoolMB = 1u;
            cfg.streamBudgetMBPerFrame = 1u;
            std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
            r.AddInstance(r.AddAsset(mini8), StoreM(XMMatrixTranslation(225.0f, 190.0f, 0.0f)));
            r.AddInstance(r.AddAsset(compTop), StoreM(XMMatrixTranslation(-60.0f, 180.0f, 165.0f)));
            r.AddInstance(r.AddAsset(compBot), StoreM(XMMatrixTranslation(-60.0f, 180.0f, -165.0f)));
            REQUIRE(r.CommitScene(&err));
            REQUIRE(r.UsingGpuBvhCull() == useBvh);

            Camera cam;
            cam.forward = { 0.0f, 1.0f, 0.0f };
            cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs;
            rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = 1.5f;

            // Step 1: only mini8 is visible (compTop/compBot strictly left of +121.4); load all 10 groups (incl. i1).
            cam.position = { 260.0f, 0.0f, 0.0f };
            for (int f = 0; f < 2; ++f) {
                r.RenderFrame(cam, rs);
                r.FlushStreamingSync();
            }
            const auto gs0 = r.StreamingStats();

            // Step 2: stream compTop (250 clusters) while mini8 i0 stays visible and i1 is frustum-pruned (H1 refreshes i1).
            cam.position = { 0.0f, 0.0f, 100.0f };
            for (int f = 0; f < 2; ++f) {
                r.RenderFrame(cam, rs);
                r.FlushStreamingSync();
            }

            // Step 3: compTop goes off-screen top (cold); compBot streams in and overflows 409 slots, evicting compTop.
            cam.position = { 0.0f, 0.0f, -100.0f };
            for (int f = 0; f < 3; ++f) {
                r.RenderFrame(cam, rs);
                r.FlushStreamingSync();
            }
            std::vector<std::uint32_t> c3;
            std::vector<float> d3;
            REQUIRE(r.ReadbackColorRgba8(c3));
            REQUIRE(r.ReadbackDepth(d3));
            const auto gs3 = r.StreamingStats();
            const auto s3 = r.ReadbackLastFrameStats();
            const auto b3 = r.ReadbackBvhCullStats();

            // Step 4: look straight back at mini8 with NO FlushStreamingSync — proves i1 stayed resident.
            cam.position = { 260.0f, 0.0f, 0.0f };
            r.RenderFrame(cam, rs);
            std::vector<std::uint32_t> c4;
            std::vector<float> d4;
            REQUIRE(r.ReadbackColorRgba8(c4));
            REQUIRE(r.ReadbackDepth(d4));
            const auto s4 = r.ReadbackLastFrameStats();

            return std::tuple{ std::move(c3), std::move(d3), std::move(c4), std::move(d4), gs0, gs3, s3, s4, b3 };
        };

        auto [c3F, d3F, c4F, d4F, gs0F, gs3F, s3F, s4F, b3F] = runH1Evict(false);
        auto [c3B, d3B, c4B, d4B, gs0B, gs3B, s3B, s4B, b3B] = runH1Evict(true);
        (void)b3F;
        const double mae3 = ColorMae(c3F, c3B);
        const float dDiff3 = MaxDepthDiff(d3F, d3B);
        const double mae4 = ColorMae(c4F, c4B);
        const float dDiff4 = MaxDepthDiff(d4F, d4B);
        std::printf("[gpu-bvh] h1-evict res0=%u/%u res3=%u/%u ev3=%llu/%llu dagSel=%u/%u fCull=%u/%u bvh(pf=%u n=%u l=%u) s4Drawn=%u/%u MAE3=%.6e MAE4=%.6e\n",
            gs0B.residentGroups, gs0F.residentGroups,
            gs3B.residentGroups, gs3F.residentGroups,
            (unsigned long long)gs3B.totalEvicted, (unsigned long long)gs3F.totalEvicted,
            s3B.DagSelectedClusters(), s3F.DagSelectedClusters(),
            s3B.FrustumCulledClusters(), s3F.FrustumCulledClusters(),
            b3B.nodesPrunedFrustum, b3B.nodesVisited, b3B.leavesVisited,
            s4B.DrawnClusters(), s4F.DrawnClusters(), mae3, mae4);
        CHECK(gs0B.residentGroups >= 10u);
        CHECK(gs0B.residentGroups == gs0F.residentGroups);
        CHECK(b3B.active);
        CHECK(b3B.nodesPrunedFrustum > 0u);
        CHECK(gs3F.totalEvicted >= 50ull);
        CHECK(gs3B.totalEvicted == gs3F.totalEvicted);
        CHECK(gs3B.residentGroups == gs3F.residentGroups);
        CHECK(s3B.DagSelectedClusters() == s3F.DagSelectedClusters());
        CHECK(s3B.FrustumCulledClusters() == s3F.FrustumCulledClusters());
        CHECK(mae3 == 0.0);
        CHECK(dDiff3 == 0.0f);
        CHECK(s4B.DrawnClusters() == s4F.DrawnClusters());
        CHECK(s4B.VisibleTriangles() == s4F.VisibleTriangles());
        CHECK(mae4 == 0.0);
        CHECK(dDiff4 == 0.0f);
    }
}

TEST_CASE("Negative controls: malformed bvhNodes fall back safely to flat culling (M3-M5/L3) and errPrune sensitivity", "[stage1][gpu][gpu-bvh][neg-ctrl]")
{
    auto expectFallback = [](SnanAsset bad, const char* expectedSubstr, const char* label) {
        D3D11NaniteRenderer r; RendererConfig cfg; cfg.width = 128; cfg.height = 128; cfg.gpuBvhCull = true; cfg.gpuBvhMinClusters = 0u;
        std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
        r.AddInstance(r.AddAsset(std::move(bad)), StoreM(XMMatrixTranslation(0, 200, 0)));
        INFO("case=" << label);
        REQUIRE(r.CommitScene(&err));
        CHECK_FALSE(r.UsingGpuBvhCull());
        CHECK(r.GpuBvhFallbackReason().find(expectedSubstr) != std::string::npos);
        Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false;
        r.RenderFrame(cam, rs);
        CHECK(r.ReadbackLastFrameStats().DrawnClusters() > 0u);
        CHECK_FALSE(r.ReadbackBvhCullStats().active);
    };

    // 1. Out-of-bounds groupIndex.
    { auto bad = MakeMiniDag8AryAsset(); bad.bvhNodes[3].groupIndex = 999; expectFallback(std::move(bad), "leaf node", "oob-group"); }
    // 2. Out-of-bounds childOffset.
    { auto bad = MakeMiniDag8AryAsset(); bad.bvhNodes[0].childOffset = 999u; expectFallback(std::move(bad), "child range", "oob-child"); }
    // 3. Cycle in internal nodes.
    { auto bad = MakeMiniDag8AryAsset(); bad.bvhNodes[0].childOffset = 0u; bad.bvhNodes[0].childCount = 1u; expectFallback(std::move(bad), "cycle", "cycle"); }
    // 4. Shared node / duplicate visit.
    {
        auto bad = MakeMiniDag8AryAsset();
        const std::uint32_t intStart = bad.bvhNodes[0].childOffset;
        bad.bvhNodes[intStart + 1u].childCount = 1u;
        bad.bvhNodes[intStart + 1u].childOffset = bad.bvhNodes[intStart].childOffset;
        expectFallback(std::move(bad), "duplicate visit", "shared-node");
    }
    // 5. Missing group coverage (drop last leaf child so group 9 is never visited).
    {
        auto bad = MakeMiniDag8AryAsset();
        bad.bvhNodes[bad.bvhNodes[0].childOffset + 1u].childCount = 1u;
        expectFallback(std::move(bad), "coverage", "missing-group");
    }
    // 6. Non-finite (NaN) radius (M3).
    {
        auto bad = MakeMiniDag8AryAsset();
        bad.bvhNodes[0].radius = std::numeric_limits<float>::quiet_NaN();
        expectFallback(std::move(bad), "non-finite", "nan-radius");
    }
    // 7. Lowered internal node error < child error (M3).
    {
        auto bad = MakeMiniDag8AryAsset();
        bad.bvhNodes[0].error = 0.0f;
        expectFallback(std::move(bad), "lower than child", "lowered-error");
    }
    // 8. Excess peak traversal stack occupancy (root with 65 children > SM5.0 stack limit of 64) (M4).
    {
        auto bad = MakeMiniDag8AryAsset();
        const std::uint32_t wideStart = static_cast<std::uint32_t>(bad.bvhNodes.size());
        for (int i = 0; i < 65; ++i) {
            SnanGpuBvhNode leaf{};
            leaf.radius = 10.0f; leaf.error = 10.0f; leaf.groupIndex = 0;
            bad.bvhNodes.push_back(leaf);
        }
        bad.bvhNodes[0].childOffset = wideStart;
        bad.bvhNodes[0].childCount = 65u;
        bad.submeshes[0].bvhNodeCount = static_cast<std::uint32_t>(bad.bvhNodes.size());
        expectFallback(std::move(bad), "stack limit", "stack-65");
    }
    // 9. GPU shader sensitivity check: raising errorThresholdPx increases nodesPrunedError and reduces drawn clusters.
    {
        auto asset = MakeMiniDag8AryAsset();
        auto runAtThresh = [&](float thresh) {
            D3D11NaniteRenderer r; RendererConfig cfg; cfg.width = 320; cfg.height = 240; cfg.gpuBvhCull = true; cfg.gpuBvhMinClusters = 0u;
            std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
            r.AddInstance(r.AddAsset(asset), StoreM(XMMatrixTranslation(0, 180, 0)));
            REQUIRE(r.CommitScene(&err));
            Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = thresh;
            r.RenderFrame(cam, rs);
            return std::pair{ r.ReadbackLastFrameStats(), r.ReadbackBvhCullStats() };
        };
        const auto [sFine, bFine] = runAtThresh(1.0f);
        const auto [sCoarse, bCoarse] = runAtThresh(50.0f);
        std::printf("[gpu-bvh] neg-ctrl errPrune fine(drawn=%u avgLod=%.2f pe=%u) coarse(drawn=%u avgLod=%.2f pe=%u)\n",
            sFine.DrawnClusters(), sFine.AverageLodLevel(), bFine.nodesPrunedError,
            sCoarse.DrawnClusters(), sCoarse.AverageLodLevel(), bCoarse.nodesPrunedError);
        CHECK(sCoarse.AverageLodLevel() > sFine.AverageLodLevel());
        CHECK(bCoarse.nodesPrunedError > bFine.nodesPrunedError);
    }
}

TEST_CASE("CompactPoolAllocator randomized fuzz, overlap check, cap=64/cap=1, borrow, double-free, and exactUnits Validate (L2/L4)", "[stage1][compact-pool][unit]")
{
    CompactPoolAllocator alloc;
    alloc.Initialize(4096u, 256u, 64u);
    REQUIRE(alloc.Validate().empty());

    std::mt19937 rng(0xC0FFEE42u);
    std::vector<CompactAllocHandle> live;
    std::uniform_int_distribution<std::uint32_t> sizeDist(1u, 64u);
    std::uniform_int_distribution<int> opDist(0, 2);

    auto checkNoOverlap = [&]() {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> iv;
        iv.reserve(live.size());
        for (const auto& h : live) {
            iv.emplace_back(h.offset, h.offset + h.exactCount);
        }
        std::sort(iv.begin(), iv.end());
        for (std::size_t i = 1; i < iv.size(); ++i) {
            REQUIRE(iv[i - 1].second <= iv[i].first);
        }
    };

    for (int step = 0; step < 4000; ++step) {
        if (live.empty() || opDist(rng) != 0) {
            const std::uint32_t sz = sizeDist(rng);
            std::array<std::uint32_t, 1> req{ sz };
            const bool can = alloc.CanAllocate(req);
            CompactAllocHandle h{};
            const bool got = alloc.Allocate(sz, h);
            REQUIRE(got == can);
            if (got) {
                REQUIRE(h.Valid());
                live.push_back(h);
            }
        } else {
            const std::size_t idx = std::uniform_int_distribution<std::size_t>(0u, live.size() - 1u)(rng);
            alloc.Free(live[idx]);
            live[idx] = live.back();
            live.pop_back();
        }
        if ((step & 63) == 0) {
            const std::string err = alloc.Validate();
            INFO("step=" << step << " err=" << err);
            REQUIRE(err.empty());
            checkNoOverlap();
        }
    }
    for (auto& h : live) alloc.Free(h);
    CHECK(alloc.ActivePages() == 0u);
    CHECK(alloc.UsedSlottedUnits() == 0u);
    CHECK(alloc.UsedExactUnits() == 0u);
    CHECK(alloc.LiveAllocations() == 0u);
    CHECK(alloc.Validate().empty());

    // Actual double-free safety (copy handle before Free, then Free copy).
    CompactAllocHandle hOrig{};
    REQUIRE(alloc.Allocate(17u, hOrig));
    CompactAllocHandle hCopy = hOrig;
    alloc.Free(hOrig);
    CHECK(alloc.LiveAllocations() == 0u);
    alloc.Free(hCopy);
    CHECK(alloc.LiveAllocations() == 0u);
    CHECK(alloc.UsedExactUnits() == 0u);
    CHECK(alloc.Validate().empty());

    // cap == 64 (full 64-bit freeMask boundary) and cap == 1.
    {
        CompactPoolAllocator a64;
        a64.Initialize(512u, 512u, 64u);
        CHECK(a64.ClassCapacity(a64.ClassForCount(8u)) == 64u);
        std::vector<CompactAllocHandle> hs(64u);
        for (std::uint32_t i = 0u; i < 64u; ++i) REQUIRE(a64.Allocate(8u, hs[i]));
        CHECK_FALSE(a64.CanAllocate(std::array<std::uint32_t, 1>{ 8u }));
        CHECK(a64.Validate().empty());
        for (auto& h : hs) a64.Free(h);
        CHECK(a64.ActivePages() == 0u);
        CHECK(a64.Validate().empty());

        CompactPoolAllocator a1;
        a1.Initialize(128u, 64u, 64u);
        CompactAllocHandle h1{}, h2{}, h3{};
        REQUIRE(a1.Allocate(64u, h1));
        REQUIRE(a1.Allocate(64u, h2));
        CHECK_FALSE(a1.Allocate(64u, h3));
        CHECK(a1.Validate().empty());
        a1.Free(h1);
        a1.Free(h2);
        CHECK(a1.ActivePages() == 0u);
    }

    // Multi-item CanAllocate + larger-class borrow when free pages are exhausted (M2).
    {
        CompactPoolAllocator aBorrow;
        aBorrow.Initialize(256u, 256u, 64u);
        CompactAllocHandle big{};
        REQUIRE(aBorrow.Allocate(64u, big));
        std::array<std::uint32_t, 2> mixed{ 48u, 12u };
        CHECK(aBorrow.CanAllocate(mixed));
        CompactAllocHandle hA{}, hB{};
        REQUIRE(aBorrow.Allocate(48u, hA));
        REQUIRE(aBorrow.Allocate(12u, hB));
        CHECK(aBorrow.Validate().empty());
        CHECK(aBorrow.UsedExactUnits() == 124u);
        aBorrow.Free(hB);
        aBorrow.Free(hA);
        aBorrow.Free(big);
        CHECK(aBorrow.ActivePages() == 0u);
        CHECK(aBorrow.UsedExactUnits() == 0u);
    }

    // Out-of-range & zero-count negative controls.
    CompactAllocHandle hOver{};
    CHECK_FALSE(alloc.Allocate(512u, hOver));
    CompactAllocHandle hZero{};
    REQUIRE(alloc.Allocate(0u, hZero));
    alloc.Free(hZero);
    CHECK(alloc.Validate().empty());
}

static void CheckStereoPressure(bool dropRight)
{
    for (bool compact : {false, true}) {
        for (bool stereo : {false, true}) {
            if (dropRight && !stereo) continue;
            CAPTURE(compact, stereo);
            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = cfg.height = 256;
            cfg.geometryPoolMB = cfg.streamBudgetMBPerFrame = 1;
            cfg.compactStreamingPool = compact;
            cfg.stereoFeedback = stereo;
            std::string err;
            test::CheckInitialized(r.Initialize(cfg, &err), err);
            // Disjoint views exaggerate eye separation. Each fits alone, both exceed 1 MiB.
            for (float z : {165.f, -165.f}) {
                const auto asset = r.AddAsset(MakeMixedClusterAsset(250, 64u, 128u, 0.f));
                r.AddInstance(asset, StoreM(XMMatrixTranslation(-60.f, 180.f, z)));
            }
            REQUIRE(r.CommitScene(&err));
            REQUIRE(r.UsingCompactStreamingPool() == compact);
            Camera cam;
            cam.forward = {0.f, 1.f, 0.f};
            cam.zNear = 10.f;
            cam.zFar = 5000.f;
            RenderSettings rs;
            rs.enableHiZ = false;
            rs.errorThresholdPx = 1.5f;
            auto submit = [&](float z, bool rightEye = false, bool drop = false) {
                cam.position = {0.f, 0.f, z};
                r.RenderFrame(cam, rs);
                REQUIRE(r.SetFeedbackForTests(rightEye, drop));
                r.FlushStreamingSync();
                REQUIRE(r.ValidateStreamingInvariants().empty());
                return r.StreamingStats();
            };
            if (dropRight) {
                submit(100.f);
                const auto warm = submit(100.f, true);
                REQUIRE(warm.residentGroups >= 250u);
                const auto pressure = submit(-100.f);
                REQUIRE(pressure.totalStreamedIn > warm.totalStreamedIn);
                REQUIRE(pressure.totalEvicted == warm.totalEvicted);
                const auto dropped = submit(100.f, true, true);
                REQUIRE(dropped.feedbackDropped == pressure.feedbackDropped + 1);
                const auto nextLeft = submit(-100.f);
                REQUIRE(nextLeft.feedbackFrame == warm.feedbackFrame + 3);
                REQUIRE(nextLeft.totalEvicted == warm.totalEvicted);
                CHECK(submit(-100.f, true).totalEvicted > nextLeft.totalEvicted);
                continue;
            }
            submit(100.f, true); // warm up
            const auto left = submit(100.f);
            REQUIRE(left.residentGroups >= 250u);
            const auto right = submit(-100.f, true);
            REQUIRE(right.feedbackFrame == left.feedbackFrame + 1);
            REQUIRE(right.totalStreamedIn > left.totalStreamedIn);
            if (stereo) {
                CHECK(right.totalEvicted == left.totalEvicted);
                CHECK(submit(-100.f).totalEvicted > right.totalEvicted);
            } else {
                CHECK(right.totalEvicted > left.totalEvicted);
            }
        }
    }
}

TEST_CASE("Stereo streaming keeps left-only geometry through right-eye pool pressure", "[stage1][gpu][vr][stereo-pool]")
{
    CheckStereoPressure(false);
}

TEST_CASE("Dropped right-eye feedback keeps right-only groups resident under pool pressure", "[stage1][gpu][vr][stereo-pool]")
{
    CheckStereoPressure(true);
}

TEST_CASE("CompactStreamingPool increases resident cluster density inside tight VRAM pool and survives eviction stress", "[stage1][gpu][compact-pool]")
{
    constexpr UINT w = 256, h = 256;
    // Part A (parity + density): Asset 1 has 1 max-size cluster (64x128) setting worst-case fixed slot size = 2,560 B.
    // Asset 2 has 64 compact clusters (20x28 = 752 B exact -> 3.4x smaller than worst-case slot!).
    {
        const auto bigAsset = MakeMixedClusterAsset(1, 64u, 128u, 0.0f);
        const auto smallAsset = MakeMixedClusterAsset(64, 20u, 28u, 0.0f);

        auto run = [&](bool compact) {
            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = w; cfg.height = h;
            cfg.compactStreamingPool = compact;
            cfg.geometryPoolMB = 1u;
            cfg.streamBudgetMBPerFrame = 1u;
            std::string err;
            test::CheckInitialized(r.Initialize(cfg, &err), err);
            const auto aBig = r.AddAsset(bigAsset);
            const auto aSmall = r.AddAsset(smallAsset);
            r.AddInstance(aBig, StoreM(XMMatrixTranslation(0.0f, 160.0f, 0.0f)));
            for (int i = 0; i < 4; ++i) {
                r.AddInstance(aSmall, StoreM(XMMatrixTranslation((float(i) - 1.5f) * 90.0f, 200.0f, 0.0f)));
            }
            REQUIRE(r.CommitScene(&err));
            REQUIRE(r.UsingCompactStreamingPool() == compact);

            Camera cam;
            cam.position = { 0.0f, 0.0f, 0.0f };
            cam.forward = { 0.0f, 1.0f, 0.0f };
            cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs;
            rs.reverseZ = true; rs.enableHiZ = false;

            for (int f = 0; f < 40; ++f) {
                cam.position.x = std::sin(float(f) * 0.25f) * 200.0f;
                r.RenderFrame(cam, rs);
                r.FlushStreamingSync();
                const std::string invErr = r.ValidateStreamingInvariants();
                INFO("parity compact=" << compact << " frame=" << f << " inv=" << invErr);
                REQUIRE(invErr.empty());
            }
            std::vector<std::uint32_t> color;
            std::vector<float> depth;
            REQUIRE(r.ReadbackColorRgba8(color));
            REQUIRE(r.ReadbackDepth(depth));
            return std::tuple{ std::move(color), std::move(depth), r.StreamingStats(), r.Summary() };
        };

        auto [cFix, dFix, sFix, sumFix] = run(false);
        auto [cCmp, dCmp, sCmp, sumCmp] = run(true);
        std::printf("[compact-pool] parity fixed(geoMB=%.3f res=%u/%u slots=%u/%u) compact(geoMB=%.3f res=%u/%u live=%u exactKB=%.1f slottedKB=%.1f vPages=%u/%u tPages=%u/%u)\n",
            double(sumFix.geometryBytes) / 1048576.0, sFix.residentGroups, sFix.totalGroups, sFix.poolSlotsUsed, sFix.poolSlotsTotal,
            double(sumCmp.geometryBytes) / 1048576.0, sCmp.residentGroups, sCmp.totalGroups, sCmp.poolSlotsUsed,
            double(sCmp.compactExactBytes) / 1024.0, double(sCmp.compactSlottedBytes) / 1024.0,
            sCmp.compactVertexPagesUsed, sCmp.compactVertexPagesTotal,
            sCmp.compactTrianglePagesUsed, sCmp.compactTrianglePagesTotal);
        CHECK_FALSE(sFix.compactPool);
        CHECK(sCmp.compactPool);
        CHECK(sFix.poolSlotsTotal > 0u);
        CHECK(sFix.poolSlotsUsed == 65u);
        CHECK(sCmp.poolSlotsUsed == 65u);
        CHECK(sCmp.residentGroups == sCmp.totalGroups);
        CHECK(sCmp.compactVertexPagesTotal > 0u);
        CHECK(sCmp.compactTrianglePagesTotal > 0u);
        const std::uint64_t fixedSlottedBytes = static_cast<std::uint64_t>(sFix.poolSlotsUsed) * (64ull * 32ull + 128ull * 4ull);
        CHECK(sCmp.compactSlottedBytes * 2ull < fixedSlottedBytes);
        CHECK(ColorMae(cFix, cCmp) == 0.0);
        CHECK(MaxDepthDiff(dFix, dCmp) == 0.0f);
    }

    // Part B (tight 1 MiB overflow & eviction stress): 1 max cluster + 4 * 320 = 1,281 streamable clusters (~1.22 MiB compact vs ~3.2 MiB fixed).
    {
        const auto bigAsset = MakeMixedClusterAsset(1, 64u, 128u, 0.0f);
        std::array<SnanAsset, 4> smallAssets;
        for (auto& sa : smallAssets) {
            sa = MakeMixedClusterAsset(320, 20u, 28u, 0.0f);
        }

        auto runStress = [&](bool compact) {
            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = w; cfg.height = h;
            cfg.compactStreamingPool = compact;
            cfg.geometryPoolMB = 1u;
            cfg.streamBudgetMBPerFrame = 1u;
            std::string err;
            test::CheckInitialized(r.Initialize(cfg, &err), err);
            const auto aBig = r.AddAsset(bigAsset);
            r.AddInstance(aBig, StoreM(XMMatrixTranslation(0.0f, 160.0f, 0.0f)));
            constexpr std::array<float, 4> xs{ -210.0f, -70.0f, 70.0f, 210.0f };
            for (std::size_t i = 0; i < smallAssets.size(); ++i) {
                const auto aSmall = r.AddAsset(smallAssets[i]);
                r.AddInstance(aSmall, StoreM(XMMatrixTranslation(xs[i], 180.0f, 0.0f)));
            }
            REQUIRE(r.CommitScene(&err));
            REQUIRE(r.UsingCompactStreamingPool() == compact);

            Camera cam;
            cam.position = { 0.0f, 0.0f, 0.0f };
            cam.forward = { 0.0f, 1.0f, 0.0f };
            cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs;
            rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = 0.5f;
            std::uint32_t peakLive = 0u;
            for (int f = 0; f < 40; ++f) {
                cam.position.x = std::sin(float(f) * 0.35f) * 280.0f;
                r.RenderFrame(cam, rs);
                r.FlushStreamingSync();
                const std::string invErr = r.ValidateStreamingInvariants();
                INFO("stress compact=" << compact << " frame=" << f << " inv=" << invErr);
                REQUIRE(invErr.empty());
                peakLive = std::max(peakLive, r.StreamingStats().poolSlotsUsed);
            }
            return std::pair{ r.StreamingStats(), peakLive };
        };

        auto [sFix, peakFix] = runStress(false);
        auto [sCmp, peakCmp] = runStress(true);
        std::printf("[compact-pool] stress1MB fixed(res=%u/%u peak=%u/%u evicted=%llu) compact(res=%u/%u peak=%u exactKB=%.1f slottedKB=%.1f vPages=%u/%u tPages=%u/%u evicted=%llu)\n",
            sFix.residentGroups, sFix.totalGroups, peakFix, sFix.poolSlotsTotal, (unsigned long long)sFix.totalEvicted,
            sCmp.residentGroups, sCmp.totalGroups, peakCmp,
            double(sCmp.compactExactBytes) / 1024.0, double(sCmp.compactSlottedBytes) / 1024.0,
            sCmp.compactVertexPagesUsed, sCmp.compactVertexPagesTotal,
            sCmp.compactTrianglePagesUsed, sCmp.compactTrianglePagesTotal,
            (unsigned long long)sCmp.totalEvicted);
        CHECK(sFix.poolSlotsTotal < 1281u);
        CHECK(sFix.totalEvicted > 0ull);
        CHECK(sCmp.totalEvicted > 0ull);
        CHECK(peakCmp > peakFix * 2u);
    }

    // Part C (M2 mixed-size thrashing stress): hot 16-vert clusters pin pages while 24/48/64-vert clusters churn in 1 MiB.
    {
        const auto hotSmall = MakeMixedClusterAsset(160, 16u, 16u, 0.0f);
        const auto churn24 = MakeMixedClusterAsset(320, 24u, 32u, 0.0f);
        const auto churn48 = MakeMixedClusterAsset(240, 48u, 64u, 0.0f);
        const auto churn64 = MakeMixedClusterAsset(160, 64u, 96u, 0.0f);

        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w; cfg.height = h;
        cfg.compactStreamingPool = true;
        cfg.geometryPoolMB = 1u;
        cfg.streamBudgetMBPerFrame = 1u;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        r.AddInstance(r.AddAsset(hotSmall), StoreM(XMMatrixTranslation(0.0f, 170.0f, 0.0f)));
        r.AddInstance(r.AddAsset(churn24), StoreM(XMMatrixTranslation(-180.0f, 190.0f, 0.0f)));
        r.AddInstance(r.AddAsset(churn48), StoreM(XMMatrixTranslation(180.0f, 190.0f, 0.0f)));
        r.AddInstance(r.AddAsset(churn64), StoreM(XMMatrixTranslation(0.0f, 240.0f, 45.0f)));
        REQUIRE(r.CommitScene(&err));
        REQUIRE(r.UsingCompactStreamingPool());

        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs;
        rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = 0.5f;
        for (int f = 0; f < 40; ++f) {
            cam.position.x = std::sin(float(f) * 0.4f) * 240.0f;
            r.RenderFrame(cam, rs);
            r.FlushStreamingSync();
            const std::string invErr = r.ValidateStreamingInvariants();
            INFO("mixed-thrash frame=" << f << " inv=" << invErr);
            REQUIRE(invErr.empty());
        }
        const auto st = r.StreamingStats();
        std::printf("[compact-pool] mixed-thrash res=%u/%u streamed=%llu evicted=%llu vPages=%u/%u tPages=%u/%u\n",
            st.residentGroups, st.totalGroups,
            (unsigned long long)st.totalStreamedIn, (unsigned long long)st.totalEvicted,
            st.compactVertexPagesUsed, st.compactVertexPagesTotal,
            st.compactTrianglePagesUsed, st.compactTrianglePagesTotal);
        CHECK(st.totalStreamedIn > 0ull);
        CHECK(st.totalEvicted > 0ull);
        CHECK(r.ReadbackLastFrameStats().DrawnClusters() > 0u);
    }
}

TEST_CASE("Track 8 M1: Hybrid GpuBvhMinClusters routing, >16-leaf BVH spill, bidirectional ClusterScratch overlap, and deep cold compact eviction",
          "[stage1][gpu][gpu-bvh][compact-pool][track8-m1]")
{
    constexpr UINT w = 256, h = 256;

    // 1. Hybrid GpuBvhMinClusters=64 routes small assets (<64 clusters) to flat GroupCullCS and large assets (>=64 clusters)
    //    to BvhTraverseCS with 0.0 MAE / 0.0 depthDiff, and honors live runtime threshold increases.
    {
        const auto smallAsset = MakeMiniDag8AryAsset();                           // 20 clusters (< 64)
        const auto largeAsset = MakeDagSphere(40.0f, 56, 72, kMaterialFlagNone);  // >= 64 clusters
        REQUIRE(smallAsset.clusters.size() < 64u);
        REQUIRE(largeAsset.clusters.size() >= 64u);

        auto renderHybrid = [&](bool useBvh, std::uint32_t cfgMin, std::uint32_t rtMin) {
            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = w; cfg.height = h;
            cfg.gpuBvhCull = useBvh;
            cfg.gpuBvhMinClusters = cfgMin;
            std::string err;
            test::CheckInitialized(r.Initialize(cfg, &err), err);
            const auto aSmall = r.AddAsset(smallAsset);
            const auto aLarge = r.AddAsset(largeAsset);
            r.AddInstance(aSmall, StoreM(XMMatrixTranslation(-110.0f, 220.0f, 0.0f)));
            r.AddInstance(aLarge, StoreM(XMMatrixTranslation(70.0f, 180.0f, 0.0f)));
            REQUIRE(r.CommitScene(&err));
            if (useBvh) {
                CHECK(r.UsingGpuBvhCull());
                CHECK(r.GpuBvhEligibleAssetCount() == (cfgMin == 0u ? 2u : 1u));
            }
            Camera cam;
            cam.position = { 0.0f, 0.0f, 0.0f };
            cam.forward = { 0.0f, 1.0f, 0.0f };
            cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs;
            rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = 1.0f;
            rs.gpuBvhCull = useBvh;
            rs.gpuBvhMinClusters = rtMin;
            r.RenderFrame(cam, rs);
            std::vector<std::uint32_t> color;
            std::vector<float> depth;
            REQUIRE(r.ReadbackColorRgba8(color));
            REQUIRE(r.ReadbackDepth(depth));
            return std::tuple{ std::move(color), std::move(depth), r.ReadbackLastFrameStats(),
                               r.ReadbackBvhCullStats(), r.GpuBvhMinClusters() };
        };

        auto [cFlat, dFlat, sFlat, bFlat, minFlat] = renderHybrid(false, 64u, 64u);
        auto [cAll,  dAll,  sAll,  bAll,  minAll]  = renderHybrid(true,  0u,  0u);
        auto [cHyb,  dHyb,  sHyb,  bHyb,  minHyb]  = renderHybrid(true,  64u, 64u);
        auto [cLive, dLive, sLive, bLive, minLive] = renderHybrid(true,  64u, 4096u);
        (void)bFlat; (void)minFlat;

        CHECK(minAll == 0u);
        CHECK(minHyb == 64u);
        CHECK(minLive == 4096u);
        CHECK(bHyb.active);
        CHECK(bHyb.rootsEmitted > 0u);
        CHECK(bHyb.rootsEmitted < bAll.rootsEmitted); // small asset skipped BVH root emission!
        CHECK(bLive.rootsEmitted == 0u);              // live raise routed even large asset to flat!
        CHECK(sHyb.DrawnClusters() == sFlat.DrawnClusters());
        CHECK(sHyb.VisibleTriangles() == sFlat.VisibleTriangles());
        CHECK(sLive.DrawnClusters() == sFlat.DrawnClusters());
        CHECK(ColorMae(cFlat, cHyb) == 0.0);
        CHECK(MaxDepthDiff(dFlat, dHyb) == 0.0f);
        CHECK(ColorMae(cFlat, cLive) == 0.0);
        CHECK(MaxDepthDiff(dFlat, dLive) == 0.0f);

        // C1 regression test: BackgroundUpload path (NewUploadTarget -> CommitScene -> AdoptUpload -> RenderFrame)
        // must transfer m_bvhIndirectArgs cleanly so >=64-cluster assets render bit-exact via GPU BVH.
        {
            D3D11NaniteRenderer liveR;
            RendererConfig cfg;
            cfg.width = w; cfg.height = h;
            cfg.gpuBvhCull = true;
            cfg.gpuBvhMinClusters = 64u;
            std::string err;
            test::CheckInitialized(liveR.Initialize(cfg, &err), err);
            auto uploadR = liveR.NewUploadTarget();
            REQUIRE(uploadR != nullptr);
            const auto aS = uploadR->AddAsset(smallAsset);
            const auto aL = uploadR->AddAsset(largeAsset);
            uploadR->AddInstance(aS, StoreM(XMMatrixTranslation(-110.0f, 220.0f, 0.0f)));
            uploadR->AddInstance(aL, StoreM(XMMatrixTranslation(70.0f, 180.0f, 0.0f)));
            REQUIRE(uploadR->CommitScene(&err));
            REQUIRE(liveR.AdoptUpload(*uploadR));
            uploadR.reset(); // Destroy temporary upload renderer before rendering!
            CHECK(liveR.UsingGpuBvhCull());
            CHECK(liveR.GpuBvhEligibleAssetCount() == 1u);
            CHECK(liveR.GpuBvhMinClusters() == 64u);

            Camera cam;
            cam.position = { 0.0f, 0.0f, 0.0f };
            cam.forward = { 0.0f, 1.0f, 0.0f };
            cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs;
            rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = 1.0f;
            rs.gpuBvhCull = true;
            liveR.RenderFrame(cam, rs);
            std::vector<std::uint32_t> cAdopt;
            std::vector<float> dAdopt;
            REQUIRE(liveR.ReadbackColorRgba8(cAdopt));
            REQUIRE(liveR.ReadbackDepth(dAdopt));
            const auto sAdopt = liveR.ReadbackLastFrameStats();
            const auto bAdopt = liveR.ReadbackBvhCullStats();
            CHECK(bAdopt.active);
            CHECK(bAdopt.rootsEmitted > 0u);
            CHECK(sAdopt.OverflowFlags() == 0u);
            CHECK(sAdopt.DrawnClusters() == sFlat.DrawnClusters());
            CHECK(sAdopt.VisibleTriangles() == sFlat.VisibleTriangles());
            CHECK(ColorMae(cFlat, cAdopt) == 0.0);
            CHECK(MaxDepthDiff(dFlat, dAdopt) == 0.0f);
        }
    }

    // 2. Single-root >16-leaf BVH spill test (Opus M6): 20 visible leaf groups under ONE BVH root
    //    forces BvhTraverseCS's uint2 localLeaf[8] buffer to spill twice in-loop + once post-loop.
    {
        SnanAsset spillAsset;
        spillAsset.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
        SnanMaterialRecord mat;
        mat.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        mat.baseColor[0] = 0.65f; mat.baseColor[1] = 0.50f; mat.baseColor[2] = 0.80f; mat.baseColor[3] = 1.0f;
        spillAsset.materials.push_back(mat);

        constexpr int kLeaves = 20;
        for (int i = 0; i < kLeaves; ++i) {
            const float cx = (float(i % 5) - 2.0f) * 26.0f;
            const float cz = (float(i / 5) - 1.5f) * 26.0f;
            const std::uint32_t vBase = static_cast<std::uint32_t>(spillAsset.vertices.size());
            const std::uint32_t tBase = static_cast<std::uint32_t>(spillAsset.packedTriangles.size());
            const std::uint32_t cBase = static_cast<std::uint32_t>(spillAsset.clusters.size());
            const std::uint32_t gIdx = static_cast<std::uint32_t>(spillAsset.groups.size());
            const float hw = 9.0f;
            const std::array<std::array<float, 3>, 4> pts{{
                { cx - hw, 0.0f, cz - hw }, { cx + hw, 0.0f, cz - hw },
                { cx + hw, 0.0f, cz + hw }, { cx - hw, 0.0f, cz + hw }
            }};
            for (int k = 0; k < 4; ++k) {
                SnanGpuVertex v{};
                v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
                v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
                v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
                v.uvHalf = PackHalf2(float(k & 1), float(k >> 1));
                v.colorRgba8 = 0xFFFFFFFFu;
                spillAsset.vertices.push_back(v);
            }
            spillAsset.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
            spillAsset.packedTriangles.push_back(0u | (2u << 8) | (3u << 16));
            SnanGpuCluster c{};
            c.center[0] = cx; c.center[2] = cz; c.radius = 15.0f;
            c.aabbMin[0] = cx - hw; c.aabbMin[1] = -1.0f; c.aabbMin[2] = cz - hw;
            c.aabbMax[0] = cx + hw; c.aabbMax[1] = 1.0f; c.aabbMax[2] = cz + hw;
            c.vertexOffset = vBase; c.triangleOffset = tBase;
            c.refinedGroup = -1; c.parentGroup = static_cast<std::int32_t>(gIdx);
            c.packedCounts = PackClusterCounts(4u, 2u);
            c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
            c.packedCone = 0x7F000000u;
            spillAsset.clusters.push_back(c);
            SnanGpuGroup g{};
            g.center[0] = cx; g.center[2] = cz; g.radius = 15.0f; g.error = 1.0e20f;
            g.clusterOffset = cBase; g.clusterCount = 1u; g.depth = 0u;
            spillAsset.groups.push_back(g);
        }
        // Single level-0 root -> 3 internal nodes (8 + 8 + 4 leaves = 20 leaves under 1 root!).
        spillAsset.bvhNodes.resize(1u);
        const std::uint32_t leafBase = static_cast<std::uint32_t>(spillAsset.bvhNodes.size());
        for (int i = 0; i < kLeaves; ++i) {
            const auto& g = spillAsset.groups[static_cast<std::size_t>(i)];
            SnanGpuBvhNode leaf{};
            std::copy_n(g.center, 3, leaf.center);
            leaf.radius = g.radius; leaf.error = g.error; leaf.groupIndex = i;
            spillAsset.bvhNodes.push_back(leaf);
        }
        const std::uint32_t intBase = static_cast<std::uint32_t>(spillAsset.bvhNodes.size());
        auto pushInt = [&](std::uint32_t off, std::uint32_t cnt) {
            SnanGpuBvhNode n{}; n.radius = 120.0f; n.error = 1.0e20f; n.groupIndex = -1;
            n.childOffset = off; n.childCount = cnt;
            spillAsset.bvhNodes.push_back(n);
        };
        pushInt(leafBase, 8u);
        pushInt(leafBase + 8u, 8u);
        pushInt(leafBase + 16u, 4u);
        spillAsset.bvhNodes[0] = { { 0.0f, 0.0f, 0.0f }, 150.0f, 1.0e20f, -1, intBase, 3u };
        SnanSubmeshRecord sm{};
        sm.groupCount = kLeaves; sm.clusterCount = kLeaves; sm.levelCount = 1u;
        sm.bvhNodeOffset = 0u; sm.bvhNodeCount = static_cast<std::uint32_t>(spillAsset.bvhNodes.size());
        sm.aabbMin[0] = -80.0f; sm.aabbMin[1] = -2.0f; sm.aabbMin[2] = -60.0f;
        sm.aabbMax[0] = 80.0f; sm.aabbMax[1] = 2.0f; sm.aabbMax[2] = 60.0f;
        spillAsset.submeshes.push_back(sm);
        std::copy_n(sm.aabbMin, 3, spillAsset.aabbMin);
        std::copy_n(sm.aabbMax, 3, spillAsset.aabbMax);
        spillAsset.boundingSphere[3] = 150.0f;

        auto runSpill = [&](bool useBvh) {
            D3D11NaniteRenderer r;
            RendererConfig cfg; cfg.width = w; cfg.height = h; cfg.gpuBvhCull = useBvh; cfg.gpuBvhMinClusters = 0u;
            std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
            r.AddInstance(r.AddAsset(spillAsset), StoreM(XMMatrixTranslation(0.0f, 180.0f, 0.0f)));
            REQUIRE(r.CommitScene(&err));
            Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
            RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false;
            r.RenderFrame(cam, rs);
            std::vector<std::uint32_t> color; std::vector<float> depth;
            REQUIRE(r.ReadbackColorRgba8(color)); REQUIRE(r.ReadbackDepth(depth));
            return std::tuple{ std::move(color), std::move(depth), r.ReadbackLastFrameStats(), r.ReadbackBvhCullStats() };
        };
        auto [cF, dF, sF, bF] = runSpill(false);
        auto [cB, dB, sB, bB] = runSpill(true);
        (void)bF;
        CHECK(bB.active);
        CHECK(bB.rootsEmitted == 1u);
        CHECK(bB.leavesVisited == static_cast<std::uint32_t>(kLeaves));
        CHECK(bB.candidatesEmitted == static_cast<std::uint32_t>(kLeaves));
        CHECK(sB.DrawnClusters() == static_cast<std::uint32_t>(kLeaves));
        CHECK(sB.DrawnClusters() == sF.DrawnClusters());
        CHECK(ColorMae(cF, cB) == 0.0);
        CHECK(MaxDepthDiff(dF, dB) == 0.0f);
    }

    // 3. Fail-closed bidirectional ClusterScratch overlap test (Opus N5): flat chunks + BVH roots > ChunkCapacity.
    {
        const auto smallAsset = MakeMiniDag8AryAsset();                           // 20 clusters (< 64)
        const auto largeAsset = MakeDagSphere(40.0f, 56, 72, kMaterialFlagNone);  // >= 64 clusters
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = 128; cfg.height = 128;
        cfg.gpuBvhCull = true;
        cfg.gpuBvhMinClusters = 64u;
        cfg.chunkCapacity = 2u; // Intentionally tiny so flat + BVH overlap!
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto aS = r.AddAsset(smallAsset);
        const auto aL = r.AddAsset(largeAsset);
        r.AddInstance(aS, StoreM(XMMatrixTranslation(-60.0f, 200.0f, 0.0f)));
        r.AddInstance(aS, StoreM(XMMatrixTranslation(-20.0f, 200.0f, 0.0f)));
        r.AddInstance(aL, StoreM(XMMatrixTranslation(50.0f, 200.0f, 0.0f)));
        REQUIRE(r.CommitScene(&err));
        Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false;
        r.RenderFrame(cam, rs);
        const auto st = r.ReadbackLastFrameStats();
        REQUIRE(st.valid);
        CHECK((st.OverflowFlags() & 1u) != 0u); // OVERFLOW_CHUNKS set fail-closed!
        CHECK(st.DrawnClusters() == 0u);        // Both flat & BVH zero-dispatched so neither decoded opposite record type!
    }

    // 4. Deep depth-5 cold DAG eviction (>2 sweeps) in CompactStreamingPool: verifies EvictForClosure
    //    reclaims an entire 5-level cold chain instead of stranding ancestors after 2 sweeps.
    {
        auto makeDeepChainAsset = [&](int depthLevels, int clustersPerGroup) {
            SnanAsset a;
            a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
            SnanMaterialRecord m;
            m.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
            m.baseColor[0] = 0.6f; m.baseColor[1] = 0.65f; m.baseColor[2] = 0.5f; m.baseColor[3] = 1.0f;
            a.materials.push_back(m);
            // Build groups 0 (coarsest root, depth = depthLevels-1) down to depthLevels-1 (finest leaf, depth = 0).
            for (int lv = 0; lv < depthLevels; ++lv) {
                const std::uint32_t gIdx = static_cast<std::uint32_t>(lv);
                const std::uint32_t cBase = static_cast<std::uint32_t>(a.clusters.size());
                const std::int32_t childGroup = (lv + 1 < depthLevels) ? (lv + 1) : -1;
                const int nCl = (lv == 0) ? 1 : clustersPerGroup;
                for (int c = 0; c < nCl; ++c) {
                    const std::uint32_t vBase = static_cast<std::uint32_t>(a.vertices.size());
                    const std::uint32_t tBase = static_cast<std::uint32_t>(a.packedTriangles.size());
                    const std::uint16_t vc = (lv == 0) ? 4u : 64u;
                    const std::uint16_t tc = (lv == 0) ? 2u : 128u;
                    for (std::uint16_t vi = 0; vi < vc; ++vi) {
                        const float ang = float(vi) * XM_2PI / float(vc);
                        SnanGpuVertex v{};
                        v.pos[0] = std::cos(ang) * 12.0f; v.pos[1] = 0.0f; v.pos[2] = std::sin(ang) * 12.0f;
                        v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
                        v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
                        v.uvHalf = PackHalf2(0.0f, 0.0f);
                        v.colorRgba8 = 0xFFFFFFFFu;
                        a.vertices.push_back(v);
                    }
                    for (std::uint16_t ti = 0; ti < tc; ++ti) {
                        const std::uint32_t i1 = 1u + (ti % (vc - 2u));
                        const std::uint32_t i2 = 1u + ((ti + 1u) % (vc - 2u));
                        a.packedTriangles.push_back(0u | (i1 << 8) | (i2 << 16));
                    }
                    SnanGpuCluster cl{};
                    cl.radius = 16.0f;
                    cl.aabbMin[0] = -14.0f; cl.aabbMin[1] = -2.0f; cl.aabbMin[2] = -14.0f;
                    cl.aabbMax[0] = 14.0f; cl.aabbMax[1] = 2.0f; cl.aabbMax[2] = 14.0f;
                    cl.vertexOffset = vBase; cl.triangleOffset = tBase;
                    cl.parentGroup = static_cast<std::int32_t>(gIdx);
                    cl.refinedGroup = childGroup;
                    cl.packedCounts = PackClusterCounts(vc, tc);
                    cl.packedMeta = PackClusterMeta(0u, static_cast<std::uint8_t>(depthLevels - 1 - lv), kClusterFlagDoubleSided);
                    cl.packedCone = 0x7F000000u;
                    a.clusters.push_back(cl);
                }
                SnanGpuGroup g{};
                g.radius = 16.0f;
                // Root gets 1e20 (pinned), non-root levels get descending error <= 90 so all 5 levels are streamable.
                g.error = (lv == 0) ? 1.0e20f : (90.0f - float(lv) * 10.0f);
                g.clusterOffset = cBase; g.clusterCount = static_cast<std::uint32_t>(nCl);
                g.depth = static_cast<std::uint32_t>(depthLevels - 1 - lv);
                a.groups.push_back(g);
            }
            SnanSubmeshRecord sm{};
            sm.groupCount = static_cast<std::uint32_t>(a.groups.size());
            sm.clusterCount = static_cast<std::uint32_t>(a.clusters.size());
            sm.levelCount = static_cast<std::uint32_t>(depthLevels);
            sm.aabbMin[0] = -16.0f; sm.aabbMin[1] = -2.0f; sm.aabbMin[2] = -16.0f;
            sm.aabbMax[0] = 16.0f; sm.aabbMax[1] = 2.0f; sm.aabbMax[2] = 16.0f;
            a.submeshes.push_back(sm);
            std::copy_n(sm.aabbMin, 3, a.aabbMin);
            std::copy_n(sm.aabbMax, 3, a.aabbMax);
            a.boundingSphere[3] = 20.0f;
            return a;
        };

        // 5-level cold chain (4 non-root levels * 75 clusters = 300 clusters) vs hot challenger (350 clusters)
        // in a tight 1 MiB compact pool (~409 slots): evicting 3 levels frees 225 (300 - 225 + 350 = 425 > 409),
        // requiring ALL 4 sweeps to reclaim the full depth-5 chain cleanly!
        const auto coldChain = makeDeepChainAsset(5, 75);
        const auto hotChallenger = MakeMixedClusterAsset(350, 64u, 128u, 0.0f);

        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = 128; cfg.height = 128;
        cfg.compactStreamingPool = true;
        cfg.geometryPoolMB = 1u;
        cfg.streamBudgetMBPerFrame = 2u;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        r.AddInstance(r.AddAsset(coldChain), StoreM(XMMatrixTranslation(-600.0f, 150.0f, 0.0f)));
        r.AddInstance(r.AddAsset(hotChallenger), StoreM(XMMatrixTranslation(600.0f, 150.0f, 0.0f)));
        REQUIRE(r.CommitScene(&err));
        REQUIRE(r.UsingCompactStreamingPool());

        Camera cam; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.errorThresholdPx = 0.25f;

        // Stream all 5 levels of coldChain while looking at x=-600.
        cam.position = { -600.0f, 0.0f, 0.0f };
        for (int f = 0; f < 8; ++f) {
            r.RenderFrame(cam, rs);
            r.FlushStreamingSync();
            REQUIRE(r.ValidateStreamingInvariants().empty());
        }
        const auto afterCold = r.StreamingStats();
        REQUIRE(afterCold.residentGroups >= 6u); // 2 pinned roots + 4 non-root chain levels

        // Pan to x=+600 so coldChain goes completely off-screen (cold) and hotChallenger demands all pool space.
        cam.position = { 600.0f, 0.0f, 0.0f };
        for (int f = 0; f < 6; ++f) {
            r.RenderFrame(cam, rs);
            r.FlushStreamingSync();
            REQUIRE(r.ValidateStreamingInvariants().empty());
        }
        const auto afterHot = r.StreamingStats();
        CHECK(afterHot.totalEvicted >= 4ull); // All 4 non-root levels of the depth-5 chain evicted (previously stranded at 2)!
        CHECK(afterHot.residentGroups >= 280u);
    }
}
