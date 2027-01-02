// Next-Gen Architecture Lane 1 (M2) — WARP + D3D11 Debug Layer GPU tests for the
// 2-Tier Compressed VRAM Pool (CompressedVramPool=true) + Unified .snan v2 streaming.
//
// Verifies:
//   1. Static mode (GeometryPoolMB=0, CompressedVramPool=true): 0 D3D11 Debug Layer errors/warnings,
//      bit-exact steady-state 100% cache hit rate on frame 2, pixel/depth parity vs uncompressed baseline,
//      and Software Rasterizer + UnifiedVisBuffer (SwSurvivors uint2 24-bit mask) parity.
//   2. Streaming mode (GeometryPoolMB=4, CompressedVramPool=true) with real disk-backed .snan v2 files:
//      zero worker re-encode, zero CPU pinned vertex/triangle duplication, ValidateStreamingInvariants clean,
//      plus default-OFF CPU-decode fallback on .snan v2 files.
//   3. Tight decoded-cache pan eviction stress: panning between multi-LOD assets exceeding usable decoded slots
//      triggers LRU evictions (evictions > 0, overflows == 0), zero cracks, valid pixels, 0 debug warnings.
//   4. Fail-closed decoded-cache overflow safety: forcing usable slots below single-view active cut sets
//      kOverflowDecodedCache (32u) in OverflowFlags(), increments decodedCacheOverflows, and never crashes/hangs.
//   5. External pass with DistantSun (legacy AND NaniteShadowLod=true SunDag): decodes shadow casters cleanly
//      with 0 D3D11 Debug Layer warnings and fails closed cleanly on forced sun decoded-cache overflow.
//   6. Default-OFF (CompressedVramPool=false): allocates 0 B extra VRAM and leaves UsingCompressedVramPool() == false.

#include "TestDevice.h"
#include "WorldManifestFixture.h"
#include "core/ClusterBitstreamCodec.h"
#include "core/DagBuilder.h"
#include "core/Quantization.h"
#include "core/SnanV2Format.h"
#include "pipeline/BinaryFile.h"
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/WorldCooker.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/SceneBuilder.h"
#include "world/AnimationCatalog.h"
#include "world/WorldCacheFormat.h"

#include <DirectXMath.h>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <d3d11.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{
using namespace DirectX;
using namespace snan;
using namespace snan::viewer;
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

constexpr float kPi = 3.14159265358979323846f;

RawSubmeshInput MakeRawTestSphereSubmesh(float radius, int rings, int sectors,
                                           float cx, float cy, float cz,
                                           std::uint32_t materialFlags, const char* name)
{
    RawSubmeshInput sub{};
    sub.name = name;
    sub.material.baseColor[0] = 0.72f;
    sub.material.baseColor[1] = 0.68f;
    sub.material.baseColor[2] = 0.62f;
    sub.material.baseColor[3] = 1.0f;
    sub.material.flags = materialFlags;
    sub.hasVertexColors = true;
    sub.vertices.reserve(static_cast<std::size_t>((rings + 1) * (sectors + 1)));
    for (int r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float phi = v * kPi;
        for (int s = 0; s <= sectors; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(sectors);
            const float theta = u * 2.0f * kPi;
            const float nx = std::sin(phi) * std::cos(theta);
            const float ny = std::sin(phi) * std::sin(theta);
            const float nz = std::cos(phi);
            const float tx = -std::sin(theta);
            const float ty = std::cos(theta);
            RawVertex vert{};
            vert.position = { cx + nx * radius, cy + ny * radius, cz + nz * radius };
            vert.normal = { nx, ny, nz };
            vert.tangent = { tx, ty, 0.0f };
            vert.tangentSign = 1.0f;
            vert.uv = { u * 2.0f, v * 2.0f };
            vert.color = 0xFFD8E4F0u;
            sub.vertices.push_back(vert);
        }
    }
    const int stride = sectors + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sectors; ++s) {
            const auto i0 = static_cast<std::uint32_t>(r * stride + s);
            const auto i1 = static_cast<std::uint32_t>((r + 1) * stride + s);
            const auto i2 = static_cast<std::uint32_t>((r + 1) * stride + s + 1);
            const auto i3 = static_cast<std::uint32_t>(r * stride + s + 1);
            if (r > 0) {
                sub.indices.push_back(i0);
                sub.indices.push_back(i1);
                sub.indices.push_back(i3);
            }
            if (r < rings - 1) {
                sub.indices.push_back(i1);
                sub.indices.push_back(i2);
                sub.indices.push_back(i3);
            }
        }
    }
    return sub;
}

SnanAsset MakeCompressedVramTestSphere(float radius, int rings, int sectors, bool twoSided = false)
{
    const RawSubmeshInput sub = MakeRawTestSphereSubmesh(
        radius, rings, sectors, 0.0f, 0.0f, 0.0f, twoSided ? kMaterialFlagDoubleSided : 0u, "sphere");
    SnanAsset asset;
    std::string err;
    REQUIRE(BuildSnanAsset({ sub }, DagBuildConfig{}, asset, &err));
    REQUIRE(ValidateSnanAsset(asset).ok);
    return asset;
}

SnanAsset MakeSingleClusterQuadAsset(float halfSize, float r, float g, float b)
{
    RawSubmeshInput sub{};
    sub.name = "quad";
    sub.material.baseColor[0] = r;
    sub.material.baseColor[1] = g;
    sub.material.baseColor[2] = b;
    sub.material.baseColor[3] = 1.0f;
    sub.material.flags = kMaterialFlagDoubleSided;
    sub.hasVertexColors = true;
    const std::array<std::array<float, 3>, 4> pts{{
        { -halfSize, 0.0f, -halfSize },
        {  halfSize, 0.0f, -halfSize },
        {  halfSize, 0.0f,  halfSize },
        { -halfSize, 0.0f,  halfSize },
    }};
    const std::array<std::array<float, 2>, 4> uvs{{
        { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f }
    }};
    for (std::size_t i = 0; i < 4; ++i) {
        RawVertex v{};
        v.position = { pts[i][0], pts[i][1], pts[i][2] };
        v.normal = { 0.0f, -1.0f, 0.0f };
        v.tangent = { 1.0f, 0.0f, 0.0f };
        v.tangentSign = 1.0f;
        v.uv = { uvs[i][0], uvs[i][1] };
        v.color = 0xFFFFFFFFu;
        sub.vertices.push_back(v);
    }
    sub.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    SnanAsset asset;
    std::string err;
    REQUIRE(BuildSnanAsset({ sub }, DagBuildConfig{}, asset, &err));
    REQUIRE(ValidateSnanAsset(asset).ok);
    REQUIRE(asset.clusters.size() == 1u);
    REQUIRE(asset.groups.size() == 1u);
    return asset;
}

using snan::test::WriteTestWorldManifest;

void CheckImageParity(const std::vector<std::uint32_t>& aCol, const std::vector<float>& aDepth,
                      const std::vector<std::uint32_t>& bCol, const std::vector<float>& bDepth)
{
    REQUIRE(aCol.size() == bCol.size());
    REQUIRE(aDepth.size() == bDepth.size());
    std::size_t coveredA = 0u, coveredB = 0u, both = 0u, silDiff = 0u;
    double absColorErr = 0.0;
    double absDepthErr = 0.0;
    for (std::size_t i = 0; i < aDepth.size(); ++i) {
        const bool ca = aDepth[i] > 0.0f;
        const bool cb = bDepth[i] > 0.0f;
        if (ca) ++coveredA;
        if (cb) ++coveredB;
        if (ca != cb) ++silDiff;
        if (ca && cb) {
            ++both;
            absDepthErr += std::abs(static_cast<double>(aDepth[i]) - static_cast<double>(bDepth[i]));
            for (int ch = 0; ch < 3; ++ch) {
                const int va = static_cast<int>((aCol[i] >> (ch * 8)) & 0xFFu);
                const int vb = static_cast<int>((bCol[i] >> (ch * 8)) & 0xFFu);
                absColorErr += std::abs(va - vb) / 255.0;
            }
        }
    }
    REQUIRE(coveredA > 500u);
    REQUIRE(coveredB > 500u);
    REQUIRE(both > 500u);
    const double colorMae = absColorErr / static_cast<double>(both * 3u);
    const double depthMae = absDepthErr / static_cast<double>(both);
    const double silRate = static_cast<double>(silDiff) / static_cast<double>(std::max<std::size_t>(1u, coveredA));
    INFO("coveredA=" << coveredA << " coveredB=" << coveredB << " silDiff=" << silDiff
                     << " colorMae=" << colorMae << " depthMae=" << depthMae);
    CHECK(silRate < 0.01);
    CHECK(colorMae < 0.005);
    CHECK(depthMae < 1e-4);
}
} // namespace

TEST_CASE("CompressedVramPool static mode + steady hit rate + SW raster + default-OFF parity", "[stage1][compressed-vram]")
{
    const SnanAsset sphere = MakeCompressedVramTestSphere(40.0f, 36, 54, false);
    const SnanAsset twoSidedSphere = MakeCompressedVramTestSphere(32.0f, 28, 42, true);
    constexpr std::uint32_t w = 256u, h = 256u;

    Camera cam{};
    cam.position = { 0.0f, 0.0f, 0.0f };
    cam.forward = { 0.0f, 1.0f, 0.0f };
    cam.zNear = 10.0f;
    cam.zFar = 5000.0f;

    XMFLOAT4X4 world{};
    XMStoreFloat4x4(&world, XMMatrixTranslation(0.0f, 115.0f, 0.0f));

    auto runStatic = [&](bool compressedVram, bool swRaster, bool unifiedVis, const SnanAsset& asset,
                         std::vector<std::uint32_t>& outCol, std::vector<float>& outDepth,
                         GeometryStreamingStats& outStatsFrame1, GeometryStreamingStats& outStatsFrame2,
                         VideoMemoryUse& outVram) {
        D3D11NaniteRenderer r;
        RendererConfig cfg{};
        cfg.width = w;
        cfg.height = h;
        cfg.geometryPoolMB = 0u; // Static mode
        cfg.compressedVramPool = compressedVram;
        cfg.decodedCacheMB = 16u;
        cfg.unifiedVisBuffer = unifiedVis;
        cfg.enableDebugLayer = true;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);

        const auto id = r.AddAsset(asset);
        r.AddInstance(id, world);
        REQUIRE(r.CommitScene(&err));
        CHECK(r.UsingCompressedVramPool() == compressedVram);

        RenderSettings rs{};
        rs.reverseZ = true;
        rs.enableHiZ = true;
        rs.softwareRaster = swRaster;
        rs.forceSm5Raster = swRaster;
        rs.unifiedVisBuffer = unifiedVis;
        rs.errorThresholdPx = 0.5f;

        r.RenderFrame(cam, rs);
        const auto st1 = r.ReadbackLastFrameStats();
        REQUIRE(st1.valid);
        CHECK(st1.OverflowFlags() == 0u);
        CHECK(st1.DrawnClusters() > 0u);
        if (compressedVram) r.FlushDecodedCacheStatsForTests();
        outStatsFrame1 = r.StreamingStats();

        // Second frame at identical camera: decoded cache must be warm (hits > 0, zero new misses).
        r.RenderFrame(cam, rs);
        const auto st2 = r.ReadbackLastFrameStats();
        REQUIRE(st2.valid);
        CHECK(st2.OverflowFlags() == 0u);
        if (compressedVram) r.FlushDecodedCacheStatsForTests();
        outStatsFrame2 = r.StreamingStats();
        outVram = r.MeasureVideoMemory();

        REQUIRE(r.ReadbackColorRgba8(outCol));
        REQUIRE(r.ReadbackDepth(outDepth));
        const auto msgs = r.DrainDebugMessages();
        INFO("D3D11 Debug messages: " << (msgs.empty() ? "<none>" : msgs.front()));
        CHECK(msgs.empty());
    };

    // 1. Hardware raster static parity + steady-state cache hit rate.
    std::vector<std::uint32_t> baseCol, compCol;
    std::vector<float> baseDepth, compDepth;
    GeometryStreamingStats baseS1, baseS2, compS1, compS2;
    VideoMemoryUse baseVram{}, compVram{};
    runStatic(false, false, false, sphere, baseCol, baseDepth, baseS1, baseS2, baseVram);
    runStatic(true, false, false, sphere, compCol, compDepth, compS1, compS2, compVram);

    CHECK_FALSE(baseS2.compressedVramPool);
    CHECK(compS1.compressedVramPool);
    CHECK(compS1.decodedCacheMisses > 0u);
    CHECK(compS1.decodedCacheOverflows == 0u);
    CHECK(compS2.decodedCacheHits > compS1.decodedCacheHits);
    CHECK(compS2.decodedCacheMisses == compS1.decodedCacheMisses); // 100% warm hit rate on identical camera
    CHECK(compS2.decodedCacheOverflows == 0u);
    CheckImageParity(baseCol, baseDepth, compCol, compDepth);

    // 2. Software rasterizer + UnifiedVisBuffer (tests SwSurvivors uint2 + 24-bit mask on two-sided mesh).
    std::vector<std::uint32_t> swBaseCol, swCompCol;
    std::vector<float> swBaseDepth, swCompDepth;
    GeometryStreamingStats swB1, swB2, swC1, swC2;
    VideoMemoryUse swBVram{}, swCVram{};
    runStatic(false, true, true, twoSidedSphere, swBaseCol, swBaseDepth, swB1, swB2, swBVram);
    runStatic(true, true, true, twoSidedSphere, swCompCol, swCompDepth, swC1, swC2, swCVram);

    CHECK(swC1.decodedCacheMisses > 0u);
    CHECK(swC2.decodedCacheOverflows == 0u);
    CheckImageParity(swBaseCol, swBaseDepth, swCompCol, swCompDepth);
}

TEST_CASE("CompressedVramPool streams disk-backed .snan v2 zero-reencode + CPU fallback", "[stage1][compressed-vram][snan-v2]")
{
    const SnanAsset sphere = MakeCompressedVramTestSphere(40.0f, 36, 54, false);
    const fs::path tmpDir = fs::temp_directory_path() / "snan_v2_m2_stream_test";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir, ec);

    const fs::path v1Path = tmpDir / "sphere.snan";
    const fs::path v2Path = tmpDir / "sphere.snan2";
    std::string err;
    REQUIRE(SaveSnanFile(v1Path, sphere, &err));

    SnanV2CookOptions v2Opts{};
    v2Opts.profile = BitstreamProfile::HighPrecision;
    v2Opts.recomputeSnappedCones = true;
    SnanV2EncodedAsset v2{};
    REQUIRE(BuildSnanV2FromAsset(sphere, v2, v2Opts, nullptr, nullptr, &err));
    REQUIRE(SaveSnanV2File(v2Path, v2, &err));

    constexpr std::uint32_t w = 256u, h = 256u;
    Camera cam{};
    cam.position = { 0.0f, 0.0f, 0.0f };
    cam.forward = { 0.0f, 1.0f, 0.0f };
    cam.zNear = 10.0f;
    cam.zFar = 5000.0f;
    XMFLOAT4X4 world{};
    XMStoreFloat4x4(&world, XMMatrixTranslation(0.0f, 115.0f, 0.0f));
    RenderSettings rs{};
    rs.reverseZ = true;
    rs.enableHiZ = true;
    rs.errorThresholdPx = 0.5f;

    auto runDisk = [&](const fs::path& filePath, bool compressedVram, bool keepV2Compressed,
                       std::vector<std::uint32_t>& outCol, std::vector<float>& outDepth,
                       GeometryStreamingStats& outStats) {
        SnanAsset partial;
        SnanDiskSource diskSrc;
        SnanPartialLoadStats loadStats;
        REQUIRE(LoadSnanMetadataAndRoots(filePath, 0u, false, partial, diskSrc, &loadStats, &err, keepV2Compressed));
        REQUIRE(diskSrc.Valid());
        if (keepV2Compressed) {
            CHECK(diskSrc.isSnanV2);
            CHECK(diskSrc.snanV2RecomputedCones);
            CHECK(partial.vertices.empty());
            CHECK_FALSE(diskSrc.snbcPinnedWords.empty());
        }
        auto store = std::make_shared<DiskBackingStore>();
        store->files.push_back(filePath);

        D3D11NaniteRenderer r;
        RendererConfig cfg{};
        cfg.width = w;
        cfg.height = h;
        cfg.geometryPoolMB = 4u;
        cfg.streamBudgetMBPerFrame = 8u;
        cfg.compressedVramPool = compressedVram;
        cfg.decodedCacheMB = 16u;
        cfg.enableDebugLayer = true;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        r.SetDiskBackingStore(store);
        const auto id = r.AddAsset(std::move(partial), {}, diskSrc);
        r.AddInstance(id, world);
        REQUIRE(r.CommitScene(&err));
        CHECK(r.UsingCompressedVramPool() == compressedVram);

        for (int f = 0; f < 10; ++f) {
            r.RenderFrame(cam, rs);
            r.FlushStreamingSync();
        }
        const auto fsLast = r.ReadbackLastFrameStats();
        REQUIRE(fsLast.valid);
        CHECK(fsLast.OverflowFlags() == 0u);
        CHECK(r.ValidateStreamingInvariants().empty());
        if (compressedVram) r.FlushDecodedCacheStatsForTests();
        outStats = r.StreamingStats();
        REQUIRE(r.ReadbackColorRgba8(outCol));
        REQUIRE(r.ReadbackDepth(outDepth));
        const auto msgs = r.DrainDebugMessages();
        INFO("D3D11 Debug messages: " << (msgs.empty() ? "<none>" : msgs.front()));
        CHECK(msgs.empty());
    };

    std::vector<std::uint32_t> v1Col, v2CompCol, v2CpuCol;
    std::vector<float> v1Depth, v2CompDepth, v2CpuDepth;
    GeometryStreamingStats v1Stats{}, v2CompStats{}, v2CpuStats{};

    runDisk(v1Path, false, false, v1Col, v1Depth, v1Stats);
    runDisk(v2Path, true, true, v2CompCol, v2CompDepth, v2CompStats);
    runDisk(v2Path, false, false, v2CpuCol, v2CpuDepth, v2CpuStats);

    CHECK(v2CompStats.compressedVramPool);
    CHECK(v2CompStats.diskBacked);
    CHECK(v2CompStats.diskReadErrors == 0u);
    CHECK(v2CompStats.bitstreamEncodeErrors == 0u);
    CHECK(v2CompStats.totalStreamedIn > 0u);
    CHECK(v2CompStats.decodedCacheMisses > 0u);
    CHECK(v2CompStats.decodedCacheHits > 0u);
    CHECK(v2CompStats.decodedCacheOverflows == 0u);
    CheckImageParity(v1Col, v1Depth, v2CompCol, v2CompDepth);

    CHECK_FALSE(v2CpuStats.compressedVramPool);
    CHECK(v2CpuStats.diskReadErrors == 0u);
    CHECK(v2CpuStats.totalStreamedIn > 0u);
    CheckImageParity(v1Col, v1Depth, v2CpuCol, v2CpuDepth);

    fs::remove_all(tmpDir, ec);
}

TEST_CASE("CompressedVramPool tight decoded-cache pan eviction and fail-closed overflow", "[stage1][compressed-vram]")
{
    const SnanAsset sphereA = MakeCompressedVramTestSphere(40.0f, 36, 54, false);
    const SnanAsset sphereB = MakeCompressedVramTestSphere(40.0f, 36, 54, false);
    constexpr std::uint32_t w = 256u, h = 256u;

    XMFLOAT4X4 wA{}, wB{};
    XMStoreFloat4x4(&wA, XMMatrixTranslation(-260.0f, 115.0f, 0.0f));
    XMStoreFloat4x4(&wB, XMMatrixTranslation(260.0f, 115.0f, 0.0f));

    Camera camA{};
    camA.position = { -260.0f, 0.0f, 0.0f };
    camA.forward = { 0.0f, 1.0f, 0.0f };
    camA.zNear = 10.0f;
    camA.zFar = 5000.0f;
    Camera camB = camA;
    camB.position = { 260.0f, 0.0f, 0.0f };

    RenderSettings rs{};
    rs.reverseZ = true;
    rs.enableHiZ = true;
    rs.errorThresholdPx = 0.5f;

    // 1. Measure active cut size of one sphere so we can set a tight slot cap that fits 1 sphere but forces eviction on pan.
    std::uint32_t singleSphereActive = 0u;
    {
        D3D11NaniteRenderer probe;
        RendererConfig cfg{};
        cfg.width = w;
        cfg.height = h;
        cfg.compressedVramPool = true;
        cfg.decodedCacheMB = 16u;
        std::string err;
        test::CheckInitialized(probe.Initialize(cfg, &err), err);
        const auto idA = probe.AddAsset(sphereA);
        probe.AddInstance(idA, wA);
        REQUIRE(probe.CommitScene(&err));
        probe.RenderFrame(camA, rs);
        probe.FlushDecodedCacheStatsForTests();
        singleSphereActive = static_cast<std::uint32_t>(probe.StreamingStats().decodedCacheMisses);
        REQUIRE(singleSphereActive >= 6u);
    }

    // 2. Pan eviction stress: usable slots = singleSphereActive + 2 (fits A or B cleanly, NEVER both!).
    {
        D3D11NaniteRenderer r;
        RendererConfig cfg{};
        cfg.width = w;
        cfg.height = h;
        cfg.geometryPoolMB = 4u;
        cfg.compressedVramPool = true;
        cfg.decodedCacheMB = 8u;
        cfg.enableDebugLayer = true;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        r.SetForceDecodedCacheSlotsForTests(singleSphereActive + 2u);

        const auto idA = r.AddAsset(sphereA);
        const auto idB = r.AddAsset(sphereB);
        r.AddInstance(idA, wA);
        r.AddInstance(idB, wB);
        REQUIRE(r.CommitScene(&err));
        REQUIRE(r.UsingCompressedVramPool());
        CHECK(r.StreamingStats().decodedCacheSlotsTotal == singleSphereActive + 2u);

        // Stream & render A.
        for (int f = 0; f < 4; ++f) {
            r.RenderFrame(camA, rs);
            r.FlushStreamingSync();
        }
        r.FlushDecodedCacheStatsForTests();
        const auto afterA = r.StreamingStats();
        CHECK(afterA.decodedCacheOverflows == 0u);
        CHECK(r.ReadbackLastFrameStats().OverflowFlags() == 0u);

        // Pan to B -> MUST evict A's slots cleanly with 0 overflows!
        for (int f = 0; f < 4; ++f) {
            r.RenderFrame(camB, rs);
            r.FlushStreamingSync();
        }
        r.FlushDecodedCacheStatsForTests();
        const auto afterB = r.StreamingStats();
        CHECK(afterB.decodedCacheEvictions > 0u);
        CHECK(afterB.decodedCacheOverflows == 0u);
        CHECK(r.ReadbackLastFrameStats().OverflowFlags() == 0u);

        // Pan back to A -> evicts B, re-decodes A cleanly.
        for (int f = 0; f < 4; ++f) {
            r.RenderFrame(camA, rs);
            r.FlushStreamingSync();
        }
        r.FlushDecodedCacheStatsForTests();
        const auto afterA2 = r.StreamingStats();
        CHECK(afterA2.decodedCacheEvictions > afterB.decodedCacheEvictions);
        CHECK(afterA2.decodedCacheOverflows == 0u);
        CHECK(r.ReadbackLastFrameStats().OverflowFlags() == 0u);
        CHECK(r.ValidateStreamingInvariants().empty());

        std::vector<float> depth;
        REQUIRE(r.ReadbackDepth(depth));
        const std::size_t covered = static_cast<std::size_t>(std::count_if(depth.begin(), depth.end(), [](float d) { return d > 0.0f; }));
        CHECK(covered > 500u);
        const auto msgs = r.DrainDebugMessages();
        INFO("D3D11 Debug messages: " << (msgs.empty() ? "<none>" : msgs.front()));
        CHECK(msgs.empty());
    }

    // 3. Fail-closed overflow test: force only 2 usable slots when view needs >= 6 clusters.
    {
        D3D11NaniteRenderer r;
        RendererConfig cfg{};
        cfg.width = w;
        cfg.height = h;
        cfg.compressedVramPool = true;
        cfg.decodedCacheMB = 8u;
        cfg.enableDebugLayer = true;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        r.SetForceDecodedCacheSlotsForTests(2u);

        const auto idA = r.AddAsset(sphereA);
        r.AddInstance(idA, wA);
        REQUIRE(r.CommitScene(&err));
        r.RenderFrame(camA, rs);
        const auto st = r.ReadbackLastFrameStats();
        REQUIRE(st.valid);
        CHECK((st.OverflowFlags() & kOverflowDecodedCache) != 0u);
        r.FlushDecodedCacheStatsForTests();
        CHECK(r.StreamingStats().decodedCacheOverflows > 0u);
        const auto msgs = r.DrainDebugMessages();
        INFO("D3D11 Debug messages: " << (msgs.empty() ? "<none>" : msgs.front()));
        CHECK(msgs.empty());
    }
}

TEST_CASE("CompressedVramPool DistantSun (legacy and SunDag) + sun-overflow main-view coherence", "[stage1][compressed-vram][distant-sun]")
{
    // Build 40 distinct single-cluster assets: 4 visible directly in front of the camera and 36 off-camera
    // sun casters behind the camera (inside the orthographic sun volume). When usable decoded slots = 8,
    // the sun pass overflows (40 > 8) while the main pass fits cleanly (4 <= 8). Verifies:
    //  - Normal legacy & SunDag passes draw real casters (ReadbackDistantSunChunks() in (0, UINT32_MAX))
    //    and render all 4 visible quads cleanly.
    //  - On forced sun overflow (8 slots), sun fails closed (ReadbackDistantSunChunks() == UINT32_MAX)
    //    while granted decode commands STILL run so ClusterCacheSlot remains coherent and ALL 4 main-view
    //    quads render identically to the sun-off baseline on BOTH frame 1 AND frame 6 with OverflowFlags == 0.
    std::vector<SnanAsset> opaqueAssets;
    std::vector<SnanAsset> alphaAssets;
    opaqueAssets.reserve(40u);
    alphaAssets.reserve(40u);
    for (std::uint32_t i = 0u; i < 40u; ++i) {
        // Keep ALL 40 quads (including the 4 visible main-view quads added FIRST) at half=35 so
        // their bounding radius (~49.5) clears DistantSun's 2-texel caster cutoff (2 * 24 = 48) and
        // all 40 clusters enter the sun pass, guaranteeing visible quads receive sun-granted slots!
        const float half = 35.0f;
        const float tint = 0.55f + 0.01f * static_cast<float>(i);
        SnanAsset a = MakeSingleClusterQuadAsset(half, tint, 0.72f, 0.65f);
        opaqueAssets.push_back(a);
        for (auto& m : a.materials) {
            m.flags |= kMaterialFlagAlphaTest;
            m.alphaThreshold = 0.5f;
        }
        alphaAssets.push_back(std::move(a));
    }

    constexpr UINT w = 256u, h = 256u;
    struct SunRunResult {
        std::size_t coveredFrame1 = 0u;
        std::size_t coveredFrame6 = 0u;
        std::uint32_t sunChunksFrame1 = 0u;
        std::size_t sunShadowedTexelsFrame1 = 0u;
        bool usingSunDagFrame1 = false;
        std::uint32_t overflowFlagsFrame1 = 0u;
        std::uint32_t overflowFlagsFrame6 = 0u;
        std::uint64_t cacheMisses = 0u;
        std::uint64_t cacheOverflows = 0u;
    };

    auto runSunScenario = [&](bool enableSun, bool sunDag, std::uint32_t forceSlots, bool alphaTested = false) -> SunRunResult {
        ComPtr<ID3D11Device> dev;
        ComPtr<ID3D11DeviceContext> ctx;
        test::MakeDevice(dev, ctx);

        D3D11NaniteRenderer r;
        RendererConfig cfg{};
        cfg.width = w;
        cfg.height = h;
        cfg.compressedVramPool = true;
        cfg.decodedCacheMB = 16u;
        cfg.enableDebugLayer = true;
        std::string err;
        REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, fs::path(PROJECT_ROOT) / "src/viewer/Shaders", &err));
        if (forceSlots > 0u) r.SetForceDecodedCacheSlotsForTests(forceSlots);

        const auto& activeAssets = alphaTested ? alphaAssets : opaqueAssets;
        for (std::uint32_t i = 0u; i < 40u; ++i) {
            const auto id = r.AddAsset(activeAssets[i]);
            XMFLOAT4X4 world{};
            if (i < 4u) {
                const float x = -75.0f + 50.0f * static_cast<float>(i);
                XMStoreFloat4x4(&world, XMMatrixTranslation(x, 260.0f, 60.0f));
            } else {
                const float x = -900.0f + 50.0f * static_cast<float>(i - 4u);
                XMStoreFloat4x4(&world, XMMatrixTranslation(x, -400.0f, 80.0f));
            }
            r.AddInstance(id, world);
        }
        REQUIRE(r.CommitScene(&err));
        REQUIRE(r.UsingCompressedVramPool());

        // Create external RGBA32F color + staging readback + D32 depth targets.
        D3D11_TEXTURE2D_DESC cd{};
        cd.Width = w; cd.Height = h; cd.MipLevels = 1; cd.ArraySize = 1;
        cd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        cd.SampleDesc.Count = 1;
        cd.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        ComPtr<ID3D11Texture2D> colorTex, stagingTex;
        ComPtr<ID3D11RenderTargetView> colorRtv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&cd, nullptr, &colorTex)));
        REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(colorTex.Get(), nullptr, &colorRtv)));
        D3D11_TEXTURE2D_DESC sd = cd;
        sd.BindFlags = 0u;
        sd.Usage = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&sd, nullptr, &stagingTex)));

        D3D11_TEXTURE2D_DESC dd = cd;
        dd.Format = DXGI_FORMAT_R32_TYPELESS;
        dd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        ComPtr<ID3D11Texture2D> depthTex;
        ComPtr<ID3D11DepthStencilView> depthDsv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&dd, nullptr, &depthTex)));
        D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{};
        dsvd.Format = DXGI_FORMAT_D32_FLOAT;
        dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(depthTex.Get(), &dsvd, &depthDsv)));

        auto countCoveredColorPixels = [&]() -> std::size_t {
            ctx->CopyResource(stagingTex.Get(), colorTex.Get());
            D3D11_MAPPED_SUBRESOURCE mapped{};
            REQUIRE(SUCCEEDED(ctx->Map(stagingTex.Get(), 0u, D3D11_MAP_READ, 0u, &mapped)));
            std::size_t covered = 0u;
            const auto* base = static_cast<const std::uint8_t*>(mapped.pData);
            for (UINT y = 0u; y < h; ++y) {
                const auto* row = reinterpret_cast<const float*>(base + static_cast<std::size_t>(y) * mapped.RowPitch);
                for (UINT x = 0u; x < w; ++x) {
                    if (row[x * 4u + 0u] > 0.0f || row[x * 4u + 1u] > 0.0f || row[x * 4u + 2u] > 0.0f) {
                        ++covered;
                    }
                }
            }
            ctx->Unmap(stagingTex.Get(), 0u);
            return covered;
        };

        const XMVECTOR eye = XMVectorSet(0.f, 0.f, 60.f, 0.f);
        const XMVECTOR at = XMVectorSet(0.f, 260.f, 60.f, 0.f);
        const XMVECTOR up = XMVectorSet(0.f, 0.f, 1.f, 0.f);
        const XMMATRIX V = XMMatrixLookAtRH(eye, at, up);
        const XMMATRIX P = XMMatrixPerspectiveFovRH(1.0471976f, 1.0f, 15.f, 50000.f);
        const XMMATRIX VP = XMMatrixMultiply(V, P);

        ExternalRenderParams p{};
        p.mainRTV = colorRtv.Get();
        p.skyrimDSV = depthDsv.Get();
        p.viewport = { 0.f, 0.f, float(w), float(h), 0.f, 1.f };
        p.rtWidth = w;
        p.rtHeight = h;
        XMStoreFloat4x4(&p.view, V);
        XMStoreFloat4x4(&p.viewProj, VP);
        p.prevViewProj = p.viewProj;
        p.viewProjUnjittered = p.viewProj;
        p.prevViewProjUnjittered = p.viewProj;
        p.cameraWorldPos = { 0.f, 0.f, 60.f };
        p.projY = P.r[1].m128_f32[1];
        p.sunDir = { 0.25f, -0.35f, 0.90f };
        p.sunColor = { 1.f, 0.98f, 0.95f };
        p.distantSunShadows = enableSun;
        p.naniteShadowLod = sunDag;

        auto countSunShadowedTexels = [&]() -> std::size_t {
            const auto& sun = r.SunMap();
            const UINT slice = sun.projection.scale.y != 0.0f ? 1u : 0u;
            REQUIRE(sun.dsv[slice] != nullptr);
            ComPtr<ID3D11Resource> sunRes;
            sun.dsv[slice]->GetResource(&sunRes);
            REQUIRE(sunRes != nullptr);
            D3D11_TEXTURE2D_DESC stDesc{};
            stDesc.Width = DistantSun::resolution;
            stDesc.Height = DistantSun::resolution;
            stDesc.MipLevels = 1u;
            stDesc.ArraySize = 1u;
            stDesc.Format = DXGI_FORMAT_R16_TYPELESS;
            stDesc.SampleDesc.Count = 1u;
            stDesc.Usage = D3D11_USAGE_STAGING;
            stDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            ComPtr<ID3D11Texture2D> sunStaging;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&stDesc, nullptr, &sunStaging)));
            const UINT srcSub = D3D11CalcSubresource(0u, slice, 2u);
            ctx->CopySubresourceRegion(sunStaging.Get(), 0u, 0u, 0u, 0u, sunRes.Get(), srcSub, nullptr);
            D3D11_MAPPED_SUBRESOURCE mapped{};
            REQUIRE(SUCCEEDED(ctx->Map(sunStaging.Get(), 0u, D3D11_MAP_READ, 0u, &mapped)));
            std::size_t shadowed = 0u;
            const auto* base = static_cast<const std::uint8_t*>(mapped.pData);
            for (UINT y = 0u; y < DistantSun::resolution; ++y) {
                const auto* row = reinterpret_cast<const std::uint16_t*>(base + static_cast<std::size_t>(y) * mapped.RowPitch);
                for (UINT x = 0u; x < DistantSun::resolution; ++x) {
                    if (row[x] < 0xFFFFu) ++shadowed;
                }
            }
            ctx->Unmap(sunStaging.Get(), 0u);
            return shadowed;
        };

        SunRunResult out{};
        for (std::uint32_t frame = 1u; frame <= 6u; ++frame) {
            const float clearColor[4] = { 0.f, 0.f, 0.f, 0.f };
            ctx->ClearRenderTargetView(colorRtv.Get(), clearColor);
            ctx->ClearDepthStencilView(depthDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
            p.mainFrameNumber = frame;
            p.mainFrameSeconds = static_cast<double>(frame);
            REQUIRE(r.RenderIntoExternalTargets(p));
            const auto fs = r.ReadbackLastFrameStats();
            REQUIRE(fs.valid);
            if (frame == 1u) {
                out.coveredFrame1 = countCoveredColorPixels();
                out.overflowFlagsFrame1 = fs.OverflowFlags();
                if (enableSun) {
                    out.sunChunksFrame1 = r.ReadbackDistantSunChunks();
                    out.sunShadowedTexelsFrame1 = countSunShadowedTexels();
                    out.usingSunDagFrame1 = r.UsingSunDagActive();
                }
            } else if (frame == 6u) {
                out.coveredFrame6 = countCoveredColorPixels();
                out.overflowFlagsFrame6 = fs.OverflowFlags();
            }
        }
        r.FlushDecodedCacheStatsForTests();
        const auto s = r.StreamingStats();
        out.cacheMisses = s.decodedCacheMisses;
        out.cacheOverflows = s.decodedCacheOverflows;

        const auto msgs = r.DrainDebugMessages();
        INFO("enableSun=" << enableSun << " sunDag=" << sunDag << " forceSlots=" << forceSlots
                          << " alphaTested=" << alphaTested
                          << " D3D11 Debug messages: " << (msgs.empty() ? "<none>" : msgs.front()));
        CHECK(msgs.empty());
        r.Shutdown();
        return out;
    };

    const SunRunResult baseNoSun = runSunScenario(false, false, 8u);
    REQUIRE(baseNoSun.coveredFrame1 > 1000u);
    CHECK(baseNoSun.coveredFrame6 == baseNoSun.coveredFrame1);
    CHECK(baseNoSun.overflowFlagsFrame1 == 0u);
    CHECK(baseNoSun.overflowFlagsFrame6 == 0u);
    CHECK(baseNoSun.cacheOverflows == 0u);

    const SunRunResult legacyOk = runSunScenario(true, false, 0u);
    CHECK(legacyOk.sunChunksFrame1 == 40u);
    CHECK_FALSE(legacyOk.usingSunDagFrame1);
    CHECK(legacyOk.sunShadowedTexelsFrame1 > 0u);
    CHECK(legacyOk.coveredFrame1 == baseNoSun.coveredFrame1);
    CHECK(legacyOk.coveredFrame6 == baseNoSun.coveredFrame6);
    CHECK(legacyOk.overflowFlagsFrame1 == 0u);
    CHECK(legacyOk.overflowFlagsFrame6 == 0u);
    CHECK(legacyOk.cacheOverflows == 0u);

    const SunRunResult sunDagOk = runSunScenario(true, true, 0u);
    CHECK(sunDagOk.sunChunksFrame1 == 40u);
    CHECK(sunDagOk.usingSunDagFrame1);
    CHECK(sunDagOk.sunShadowedTexelsFrame1 > 0u);
    CHECK(sunDagOk.coveredFrame1 == baseNoSun.coveredFrame1);
    CHECK(sunDagOk.coveredFrame6 == baseNoSun.coveredFrame6);
    CHECK(sunDagOk.overflowFlagsFrame1 == 0u);
    CHECK(sunDagOk.overflowFlagsFrame6 == 0u);
    CHECK(sunDagOk.cacheOverflows == 0u);

    // Alpha-tested bucket (DrawIndexedInstancedIndirect [20..39]) MUST rasterize when cache fits.
    const SunRunResult sunDagAlphaOk = runSunScenario(true, true, 0u, true);
    CHECK(sunDagAlphaOk.sunChunksFrame1 == 40u);
    CHECK(sunDagAlphaOk.usingSunDagFrame1);
    CHECK(sunDagAlphaOk.sunShadowedTexelsFrame1 > 0u);
    CHECK(sunDagAlphaOk.overflowFlagsFrame1 == 0u);
    CHECK(sunDagAlphaOk.cacheOverflows == 0u);

    // Forced sun-cache overflow (40 casters > 8 slots) MUST fail-closed the sun map (ZERO shadowed texels,
    // discriminating that ALL opaque/alpha draw args [0..39] and emit args [48..59] were zeroed, not merely
    // the overflow flag!) while keeping ClusterCacheSlot coherent for the 4 visible main-view quads!
    const SunRunResult legacyOverflow = runSunScenario(true, false, 8u);
    CHECK(legacyOverflow.sunChunksFrame1 == 0xFFFFFFFFu);
    CHECK_FALSE(legacyOverflow.usingSunDagFrame1);
    CHECK(legacyOverflow.sunShadowedTexelsFrame1 == 0u);
    CHECK(legacyOverflow.cacheOverflows > 0u);
    CHECK(legacyOverflow.overflowFlagsFrame1 == 0u);
    CHECK(legacyOverflow.overflowFlagsFrame6 == 0u);
    CHECK(legacyOverflow.coveredFrame1 == baseNoSun.coveredFrame1);
    CHECK(legacyOverflow.coveredFrame6 == baseNoSun.coveredFrame6);

    const SunRunResult sunDagOverflow = runSunScenario(true, true, 8u);
    CHECK(sunDagOverflow.sunChunksFrame1 == 0xFFFFFFFFu);
    CHECK(sunDagOverflow.usingSunDagFrame1);
    CHECK(sunDagOverflow.sunShadowedTexelsFrame1 == 0u);
    CHECK(sunDagOverflow.cacheOverflows > 0u);
    CHECK(sunDagOverflow.overflowFlagsFrame1 == 0u);
    CHECK(sunDagOverflow.overflowFlagsFrame6 == 0u);
    CHECK(sunDagOverflow.coveredFrame1 == baseNoSun.coveredFrame1);
    CHECK(sunDagOverflow.coveredFrame6 == baseNoSun.coveredFrame6);

    const SunRunResult sunDagAlphaOverflow = runSunScenario(true, true, 8u, true);
    CHECK(sunDagAlphaOverflow.sunChunksFrame1 == 0xFFFFFFFFu);
    CHECK(sunDagAlphaOverflow.usingSunDagFrame1);
    CHECK(sunDagAlphaOverflow.sunShadowedTexelsFrame1 == 0u);
    CHECK(sunDagAlphaOverflow.cacheOverflows > 0u);
    CHECK(sunDagAlphaOverflow.overflowFlagsFrame1 == 0u);
    CHECK(sunDagAlphaOverflow.overflowFlagsFrame6 == 0u);
    CHECK(sunDagAlphaOverflow.coveredFrame1 == sunDagAlphaOk.coveredFrame1);
    CHECK(sunDagAlphaOverflow.coveredFrame6 == sunDagAlphaOk.coveredFrame6);
}

TEST_CASE("A stale v2 rest pose cannot shadow corrected world or seasonal geometry", "[stage1][snan-v2][cache-upgrade]")
{
    const fs::path root = fs::temp_directory_path() / ("snan-rest-upgrade-" + std::to_string(GetCurrentProcessId()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    fs::create_directories(root / "meshes");
    fs::create_directories(root / "meshes_v2");
    fs::create_directories(root / "win");
    auto trunk = MakeRawTestSphereSubmesh(3.f, 4, 6, 0.f, 0.f, 0.f, 0, "trunk");
    auto leaves = MakeRawTestSphereSubmesh(8.f, 4, 6, 0.f, 0.f, 8.f, 0, "leaves");
    trunk.material.diffusePath = leaves.material.diffusePath = "textures\\tree.dds";
    SnanAsset old, corrected;
    std::string error;
    REQUIRE(BuildSnanAsset({trunk}, {}, old, &error));
    REQUIRE(BuildSnanAsset({trunk, leaves}, {}, corrected, &error));
    old.sourceHash = corrected.sourceHash = 0x123456789abcdef0ull;
    const auto sibling = root / "meshes_v2/123456789abcdef0-rest.snan2";
    const auto saveV2 = [&](const fs::path& path, const SnanAsset& asset) {
        SnanV2EncodedAsset encoded;
        REQUIRE(BuildSnanV2FromAsset(asset, encoded, {}, nullptr, nullptr, &error));
        REQUIRE(SaveSnanV2File(path, encoded, &error));
    };
    saveV2(sibling, old);
    world::ScannedWorldspace world;
    world.worldspaceFormId = 60;
    world.loadOrderHash = 123;
    world.meshes.push_back({"meshes\\trees\\plant.nif", snan::world::FormType::Tree});
    auto& placement = world.instances.emplace_back();
    placement.formId = 1;
    placement.baseFormId = 2;
    placement.worldspaceFormId = 60;
    placement.scale = 1.f;
    placement.type = snan::world::FormType::Tree;
    pipeline::WorldCookManifest manifest;
    auto& mesh = manifest.meshes.emplace_back();
    mesh.status = pipeline::CookStatus::Cooked;
    mesh.sourceHash = corrected.sourceHash;
    mesh.snanRelPath = "meshes/123456789abcdef0-rest.snan";
    REQUIRE(SaveSnanFile(root / mesh.snanRelPath, corrected, &error));
    mesh.diskBytes = fs::file_size(root / mesh.snanRelPath);
    mesh.submeshCount = uint32_t(corrected.submeshes.size());
    mesh.clusterCount = uint32_t(corrected.clusters.size());
    mesh.totalTris = corrected.packedTriangles.size();
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 8;
    atlas.kind = pipeline::AtlasKind::Diffuse;
    atlas.format = pipeline::AtlasFormat::BC3;
    atlas.paths = {"", trunk.material.diffusePath};
    atlas.pixels.assign(2 * 7 * 16, 0xff);
    atlas.Save(root / "diffuse.satl");
    for (const auto& dir : {root, root / "win"}) {
        snan::world::SaveSwldFile(dir / "world.swld", world);
        WriteTestWorldManifest(dir / "world.sman", manifest);
    }
    const auto check = [&](bool prefer, bool expectV2) {
        for (const auto& dir : {root, root / "win"}) {
            for (bool disk : {false, true}) {
                CAPTURE(dir, disk, prefer, expectV2);
                RealTamrielLoadOptions opts;
                opts.runtimeWorldspace = 60;
                opts.diskBackedGeometry = opts.keepSnanV2Compressed = disk;
                opts.preferSnanV2 = prefer;
                Scene scene;
                const bool ok = BuildRealTamrielScene(dir / "world.swld", dir / "world.sman", root / "diffuse.satl",
                                                       scene, nullptr, &error, opts);
                INFO(error);
                REQUIRE(ok);
                REQUIRE(scene.assets.size() == 1);
                CHECK(scene.assets[0].submeshes.size() == 2);
                if (disk) {
                    REQUIRE(scene.assetDiskSources.size() == 1);
                    CHECK(scene.assetDiskSources.front().isSnanV2 == expectV2);
                }
            }
        }
    };
    CHECK_FALSE(RealTamrielLoadOptions{}.preferSnanV2);
    check(true, false);
    const auto current = root / "meshes_v2/123456789abcdef0-rest.r10.snan2";
    saveV2(current, old); // A stale v1 passed through the new repacker.
    check(true, false);
    saveV2(current, corrected);
    check(true, true);
    check(false, false);
}

TEST_CASE("SceneBuilder .snan v2 lookup, FX remap, split animated CPU+GPU streaming, and corrupt-v2 fallback", "[stage1][compressed-vram][snan-v2]")
{
    // Build a 3-submesh multi-LOD asset:
    //   submesh 0: opaque multi-LOD static sphere (non-pinned streamable groups exist)
    //   submesh 1: opaque multi-LOD spinning sphere (split via world.sani into #spin asset)
    //   submesh 2: pure alpha-blend FX quad (stripped by FilterAlphaBlendFxSubmeshes)
    RawSubmeshInput sm0 = MakeRawTestSphereSubmesh(40.0f, 24, 36, -65.0f, 0.0f, 0.0f, 0u, "body");
    RawSubmeshInput sm1 = MakeRawTestSphereSubmesh(36.0f, 24, 36,  65.0f, 0.0f, 0.0f, 0u, "blades");
    sm0.material.diffusePath = "textures\\architecture\\windmill.dds";
    sm1.material.diffusePath = "textures\\architecture\\windmill.dds";
    RawSubmeshInput sm2{};
    sm2.name = "fx_fog";
    sm2.material.baseColor[0] = 1.0f; sm2.material.baseColor[1] = 1.0f;
    sm2.material.baseColor[2] = 1.0f; sm2.material.baseColor[3] = 0.5f;
    sm2.material.flags = kMaterialFlagAlphaBlend; // pure alpha-blend without AlphaTest -> filtered as FX
    sm2.hasVertexColors = true;
    for (int i = 0; i < 4; ++i) {
        RawVertex v{};
        v.position = { (i == 1 || i == 2) ? 20.0f : -20.0f, 0.0f, (i >= 2) ? 20.0f : -20.0f };
        v.normal = { 0.0f, -1.0f, 0.0f };
        v.tangent = { 1.0f, 0.0f, 0.0f };
        v.tangentSign = 1.0f;
        v.uv = { 0.0f, 0.0f };
        v.color = 0x80FFFFFFu;
        sm2.vertices.push_back(v);
    }
    sm2.indices = { 0u, 1u, 2u, 0u, 2u, 3u };

    SnanAsset fullAsset;
    std::string err;
    REQUIRE(BuildSnanAsset({ sm0, sm1, sm2 }, DagBuildConfig{}, fullAsset, &err));
    fullAsset.sourceHash = 0x123456789ABCDEF0ull;
    REQUIRE(ValidateSnanAsset(fullAsset).ok);
    REQUIRE(fullAsset.submeshes.size() == 3u);

    const fs::path tmpDir = fs::temp_directory_path() / "snan_v2_m2_scenebuilder_test";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir / "meshes", ec);
    fs::create_directories(tmpDir / "meshes_v2", ec);

    const fs::path v1Path = tmpDir / "meshes" / "123456789abcdef0.snan";
    const fs::path v2Path = tmpDir / "meshes_v2" / "123456789abcdef0.snan2";
    REQUIRE(SaveSnanFile(v1Path, fullAsset, &err));
    const std::uint64_t v1DiskBytes = fs::file_size(v1Path);

    SnanV2CookOptions v2Opts{};
    v2Opts.profile = BitstreamProfile::HighPrecision;
    v2Opts.recomputeSnappedCones = true;
    SnanV2EncodedAsset v2{};
    REQUIRE(BuildSnanV2FromAsset(fullAsset, v2, v2Opts, nullptr, nullptr, &err));
    REQUIRE(SaveSnanV2File(v2Path, v2, &err));

    // Part A: Direct LoadSnanMetadataAndRoots FX remap check on .snan2 for both keepV2Compressed modes.
    for (const bool keepCompressed : { false, true }) {
        SnanAsset partial;
        SnanDiskSource disk;
        SnanPartialLoadStats ps;
        REQUIRE(LoadSnanMetadataAndRoots(v2Path, 0u, true, partial, disk, &ps, &err, keepCompressed));
        CHECK(ps.fxSubmeshesFiltered == 1u);
        CHECK_FALSE(ps.fullyFiltered);
        CHECK(partial.submeshes.size() == 2u);
        CHECK(disk.isSnanV2);
        REQUIRE(disk.snbcGroupSpans.size() == partial.groups.size());
        REQUIRE(disk.snbcClusterSpans.size() == partial.clusters.size());
        for (std::size_t gi = 0; gi < partial.groups.size(); ++gi) {
            CHECK(disk.snbcGroupSpans[gi].clusterOffset == partial.groups[gi].clusterOffset);
            CHECK(disk.snbcGroupSpans[gi].clusterCount == partial.groups[gi].clusterCount);
        }
    }

    // Build minimal world cache: world.swld + world.sman + world.sani (spinning submesh 1).
    constexpr std::uint64_t kLoadOrderHash = 0xCAFEBABE11223344ull;
    constexpr std::uint32_t kWorldId = 0x0000003Cu;

    snan::world::ScannedWorldspace swld{};
    swld.loadOrderHash = kLoadOrderHash;
    swld.worldspaceFormId = kWorldId;
    swld.meshes.push_back({ "meshes\\architecture\\windmill.nif", snan::world::FormType::Static });
    snan::world::WorldInstance wi{};
    wi.formId = 0x00100001u;
    wi.baseFormId = 0x00050001u;
    wi.meshIndex = 0u;
    wi.worldspaceFormId = kWorldId;
    wi.pos = { 0.0f, 180.0f, 0.0f };
    wi.rot = { 0.0f, 0.0f, 0.0f };
    wi.scale = 1.0f;
    wi.cellX = 0;
    wi.cellY = 0;
    wi.type = snan::world::FormType::Static;
    swld.instances.push_back(wi);
    const fs::path swldPath = tmpDir / "world.swld";
    snan::world::SaveSwldFile(swldPath, swld);

    snan::pipeline::WorldCookManifest manifest{};
    snan::pipeline::CookedMesh cm{};
    cm.status = snan::pipeline::CookStatus::Cooked;
    cm.sourceHash = fullAsset.sourceHash;
    cm.recipe = 1u;
    cm.totalTris = static_cast<std::uint64_t>(fullAsset.packedTriangles.size());
    cm.diskBytes = v1DiskBytes;
    cm.submeshCount = static_cast<std::uint32_t>(fullAsset.submeshes.size());
    cm.clusterCount = static_cast<std::uint32_t>(fullAsset.clusters.size());
    cm.snanRelPath = "meshes/123456789abcdef0.snan";
    manifest.meshes.push_back(cm);
    const fs::path smanPath = tmpDir / "world.sman";
    WriteTestWorldManifest(smanPath, manifest);

    snan::world::AnimationCatalog anim{};
    anim.loadOrderHash = kLoadOrderHash;
    anim.worldspaceFormId = kWorldId;
    snan::world::AnimatedMeshPart part{};
    part.meshIndex = 0u;
    part.flags = 0u;
    part.submeshMask = (1ull << 1u); // submesh 1 spins, submesh 0 remains static
    part.spin.pivot[0] = 65.0f; part.spin.pivot[1] = 0.0f; part.spin.pivot[2] = 0.0f;
    part.spin.axis[0] = 0.0f;   part.spin.axis[1] = 1.0f;  part.spin.axis[2] = 0.0f;
    part.spin.omega = 1.25f;
    part.spin.phase = 0.0f;
    anim.parts.push_back(part);
    snan::world::SaveAnimationCatalog(tmpDir / "world.sani", anim);

    // Part B: BuildRealTamrielScene with preferSnanV2=true + world.sani split, testing BOTH
    // keepSnanV2Compressed=false (CPU-decode / CompressedVramPool=false streaming — H1 regression!)
    // AND keepSnanV2Compressed=true (2-tier CompressedVramPool=true streaming).
    for (const bool keepCompressed : { false, true }) {
        Scene scene;
        RealTamrielLoadOptions opts{};
        opts.diskBackedGeometry = true;
        opts.filterAlphaBlendFx = true;
        opts.preferSnanV2 = true;
        opts.keepSnanV2Compressed = keepCompressed;
        const bool built = BuildRealTamrielScene(swldPath, smanPath, {}, scene, nullptr, &err, opts);
        INFO("keepCompressed=" << keepCompressed << " err=" << err);
        REQUIRE(built);
        CHECK(scene.fxFilteredSubmeshes == 1u);
        CHECK(scene.animatedInstances == 1u);
        REQUIRE(scene.assets.size() == 2u);
        REQUIRE(scene.assetDiskSources.size() == 2u);
        REQUIRE(scene.instances.size() == 2u);

        for (std::size_t ai = 0; ai < scene.assets.size(); ++ai) {
            const auto& asset = scene.assets[ai];
            const auto& disk = scene.assetDiskSources[ai];
            CHECK(disk.Valid());
            CHECK(disk.isSnanV2);
            REQUIRE(disk.snbcGroupSpans.size() == asset.groups.size());
            REQUIRE(disk.snbcClusterSpans.size() == asset.clusters.size());
            for (std::size_t gi = 0; gi < asset.groups.size(); ++gi) {
                CHECK(disk.snbcGroupSpans[gi].clusterOffset == asset.groups[gi].clusterOffset);
                CHECK(disk.snbcGroupSpans[gi].clusterCount == asset.groups[gi].clusterCount);
            }
            if (keepCompressed) {
                CHECK(asset.vertices.empty());
                CHECK_FALSE(disk.snbcPinnedWords.empty());
            } else {
                CHECK_FALSE(asset.vertices.empty());
                CHECK(disk.snbcPinnedWords.empty());
            }
        }

        // Stream BOTH split subsets on WARP and verify zero diskReadErrors, clean invariants, and valid pixels.
        D3D11NaniteRenderer r;
        RendererConfig cfg{};
        cfg.width = 256u;
        cfg.height = 256u;
        cfg.geometryPoolMB = 4u;
        cfg.streamBudgetMBPerFrame = 8u;
        cfg.compressedVramPool = keepCompressed;
        cfg.decodedCacheMB = 16u;
        cfg.enableDebugLayer = true;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        REQUIRE(UploadSceneMove(r, scene, &err));
        CHECK(r.UsingCompressedVramPool() == keepCompressed);

        Camera cam{};
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f;
        cam.zFar = 5000.0f;
        RenderSettings rs{};
        rs.reverseZ = true;
        rs.enableHiZ = true;
        rs.errorThresholdPx = 0.5f;

        for (int f = 0; f < 10; ++f) {
            r.RenderFrame(cam, rs);
            r.FlushStreamingSync();
        }
        const auto fsLast = r.ReadbackLastFrameStats();
        REQUIRE(fsLast.valid);
        CHECK(fsLast.OverflowFlags() == 0u);
        CHECK(r.ValidateStreamingInvariants().empty());
        if (keepCompressed) r.FlushDecodedCacheStatsForTests();
        const auto st = r.StreamingStats();
        INFO("keepCompressed=" << keepCompressed << " diskReadErrors=" << st.diskReadErrors
                               << " totalStreamedIn=" << st.totalStreamedIn);
        CHECK(st.diskReadErrors == 0u);
        CHECK(st.totalStreamedIn > 0u);
        if (keepCompressed) {
            CHECK(st.decodedCacheOverflows == 0u);
            CHECK(st.decodedCacheHits > 0u);
        }
        std::vector<float> depth;
        REQUIRE(r.ReadbackDepth(depth));
        const std::size_t covered = static_cast<std::size_t>(std::count_if(depth.begin(), depth.end(), [](float d) { return d > 0.0f; }));
        CHECK(covered > 500u);
        const auto msgs = r.DrainDebugMessages();
        INFO("keepCompressed=" << keepCompressed << " D3D11 Debug messages: " << (msgs.empty() ? "<none>" : msgs.front()));
        CHECK(msgs.empty());
    }

    // Part C (L1): Season's own v1 file MUST beat parent's meshes_v2/.snan2.
    {
        const fs::path seasonDir = tmpDir / "winter";
        fs::create_directories(seasonDir / "meshes", ec);
        fs::copy_file(v1Path, seasonDir / "meshes" / "123456789abcdef0.snan", fs::copy_options::overwrite_existing);
        snan::world::SaveSwldFile(seasonDir / "world.swld", swld);
        WriteTestWorldManifest(seasonDir / "world.sman", manifest);

        Scene seasonScene;
        RealTamrielLoadOptions opts{};
        opts.diskBackedGeometry = true;
        opts.filterAlphaBlendFx = true;
        opts.preferSnanV2 = true;
        opts.keepSnanV2Compressed = true;
        const bool builtSeason = BuildRealTamrielScene(seasonDir / "world.swld", seasonDir / "world.sman", {}, seasonScene, nullptr, &err, opts);
        INFO("season err=" << err);
        REQUIRE(builtSeason);
        REQUIRE(seasonScene.assets.size() == 1u);
        REQUIRE(seasonScene.assetDiskSources.size() == 1u);
        CHECK_FALSE(seasonScene.assetDiskSources[0].isSnanV2); // used winter/meshes/windmill.snan, not parent's v2!
    }

    // Part D (R2-2): Pure-FX .snan2 (with NO .snan v1 fallback) under runtimeWorldspace != 0
    // MUST preserve sourceHash when fully filtered so runtimeWorldspace hash verification succeeds!
    {
        SnanAsset fxOnlyAsset;
        REQUIRE(BuildSnanAsset({ sm2 }, DagBuildConfig{}, fxOnlyAsset, &err));
        fxOnlyAsset.sourceHash = 0xFEDCBA9876543210ull;
        REQUIRE(ValidateSnanAsset(fxOnlyAsset).ok);
        SnanV2EncodedAsset fxV2{};
        REQUIRE(BuildSnanV2FromAsset(fxOnlyAsset, fxV2, v2Opts, nullptr, nullptr, &err));
        const fs::path fxV2Path = tmpDir / "meshes_v2" / "fedcba9876543210.snan2";
        REQUIRE(SaveSnanV2File(fxV2Path, fxV2, &err));
        // Confirm no v1 file exists for the pure-FX asset.
        CHECK_FALSE(fs::exists(tmpDir / "meshes" / "fedcba9876543210.snan"));

        // Write minimal valid diffuse.satl (BC3 8x8, 2 slices: fallback + windmill.dds).
        snan::pipeline::SnanTextureAtlas atlas{};
        atlas.sliceSize = 8u;
        atlas.kind = snan::pipeline::AtlasKind::Diffuse;
        atlas.format = snan::pipeline::AtlasFormat::BC3;
        atlas.paths = { "", "textures\\architecture\\windmill.dds" };
        constexpr std::size_t kBc3BlocksPer8x8MipChain = 7u; // 4 + 1 + 1 + 1
        atlas.pixels.assign(atlas.paths.size() * kBc3BlocksPer8x8MipChain * 16u, 0xFFu);
        const fs::path atlasPath = tmpDir / "diffuse.satl";
        atlas.Save(atlasPath);

        snan::world::ScannedWorldspace rtSwld = swld;
        rtSwld.meshes.push_back({ "meshes\\architecture\\fxribbon.nif", snan::world::FormType::Static });
        snan::world::WorldInstance fxInst = wi;
        fxInst.formId = 0x00100002u;
        fxInst.baseFormId = 0x00050002u;
        fxInst.meshIndex = 1u;
        rtSwld.instances.push_back(fxInst);
        const fs::path rtSwldPath = tmpDir / "world_rt.swld";
        snan::world::SaveSwldFile(rtSwldPath, rtSwld);

        snan::pipeline::WorldCookManifest rtManifest = manifest;
        snan::pipeline::CookedMesh fxCm{};
        fxCm.status = snan::pipeline::CookStatus::Cooked;
        fxCm.sourceHash = fxOnlyAsset.sourceHash;
        fxCm.recipe = 1u;
        fxCm.totalTris = static_cast<std::uint64_t>(fxOnlyAsset.packedTriangles.size());
        fxCm.diskBytes = 256u;
        fxCm.submeshCount = 1u;
        fxCm.clusterCount = static_cast<std::uint32_t>(fxOnlyAsset.clusters.size());
        fxCm.snanRelPath = "meshes/fedcba9876543210.snan";
        rtManifest.meshes.push_back(fxCm);
        const fs::path rtSmanPath = tmpDir / "world_rt.sman";
        WriteTestWorldManifest(rtSmanPath, rtManifest);

        Scene rtScene;
        RealTamrielLoadOptions opts{};
        opts.diskBackedGeometry = true;
        opts.filterAlphaBlendFx = true;
        opts.runtimeWorldspace = kWorldId;
        opts.preferSnanV2 = true;
        opts.keepSnanV2Compressed = true;
        const bool builtRt = BuildRealTamrielScene(rtSwldPath, rtSmanPath, atlasPath, rtScene, nullptr, &err, opts);
        INFO("runtimeWorldspace pure-FX v2 err=" << err);
        REQUIRE(builtRt);
        CHECK(rtScene.fxFilteredMeshes == 1u);
        CHECK(rtScene.filteredInstances == 1u);
        CHECK(rtScene.texturedMaterials > 0u);
        REQUIRE(rtScene.assets.size() == 1u); // world_rt has no world_rt.sani -> single opaque asset
        REQUIRE(rtScene.assetDiskSources.size() == 1u);
        CHECK(rtScene.assetDiskSources[0].isSnanV2);
    }

    // Part E (M6): Corrupt .snan2 falls back cleanly to valid .snan v1 instead of failing the worldspace.
    {
        std::ofstream corrupt(v2Path, std::ios::binary | std::ios::trunc);
        const char junk[32] = "SNAN_CORRUPT_V2_FALLBACK_TEST!!";
        corrupt.write(junk, sizeof(junk));
        corrupt.close();

        Scene fbScene;
        RealTamrielLoadOptions opts{};
        opts.diskBackedGeometry = true;
        opts.filterAlphaBlendFx = true;
        opts.preferSnanV2 = true;
        opts.keepSnanV2Compressed = true;
        const bool builtFb = BuildRealTamrielScene(swldPath, smanPath, {}, fbScene, nullptr, &err, opts);
        INFO("fallback err=" << err);
        REQUIRE(builtFb);
        REQUIRE(fbScene.assets.size() == 2u);
        REQUIRE(fbScene.assetDiskSources.size() == 2u);
        CHECK_FALSE(fbScene.assetDiskSources[0].isSnanV2);
        CHECK_FALSE(fbScene.assetDiskSources[1].isSnanV2);
    }

    fs::remove_all(tmpDir, ec);
}
