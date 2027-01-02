// SkyrimNanite Stage 1 - headless D3D11 tests. They run on the software device unless TestDevice.h is told otherwise.

#include "viewer/BenchmarkSamples.h"
#include "viewer/MaterialDetail.h"
#include "viewer/SurfaceLighting.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/SceneBuilder.h"
#include "world/FxCatalog.h"
#include "world/EmittanceCatalog.h"
#include "world/EsmWorldScanner.h"
#include "TestDevice.h"
#include "viewer/ReplayFrame.h"
#include "viewer/TreeCanopy.h"
#include "viewer/TreeSupport.h"
#include "tools/ReferenceGeometry.h"
#include "core/Quantization.h"

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace DirectX;
using namespace snan;
using namespace snan::viewer;

namespace
{
    std::unique_ptr<D3D11NaniteRenderer> MakeRenderer(std::uint32_t w, std::uint32_t h, bool indexedObjects = true)
    {
        auto r = std::make_unique<D3D11NaniteRenderer>();
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.indexedObjects = indexedObjects;
        std::string err;
        test::CheckInitialized(r->Initialize(cfg, &err), err);
        return r;
    }

    Camera MakeCamera(XMFLOAT3 pos, XMFLOAT3 forward, float zFar = 1000000.0f)
    {
        Camera c;
        c.position = pos;
        c.forward = forward;
        c.zFar = zFar;
        return c;
    }

    Camera CameraFromScene(const Scene& s)
    {
        XMFLOAT3 f;
        XMStoreFloat3(&f, XMVector3Normalize(XMLoadFloat3(&s.cameraTarget) - XMLoadFloat3(&s.cameraPosition)));
        return MakeCamera(s.cameraPosition, f, s.zFar);
    }

    double ImageMismatch(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b, int tolerance = 3)
    {
        if (a.size() != b.size() || a.empty()) {
            return 1.0;
        }
        std::size_t diff = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            for (int c = 0; c < 3; ++c) {
                const int ca = static_cast<int>((a[i] >> (c * 8)) & 0xFFu);
                const int cb = static_cast<int>((b[i] >> (c * 8)) & 0xFFu);
                if (std::abs(ca - cb) > tolerance) {
                    ++diff;
                    break;
                }
            }
        }
        return static_cast<double>(diff) / static_cast<double>(a.size());
    }

    GpuFrameStats RenderAndRead(D3D11NaniteRenderer& r, const Camera& cam, const RenderSettings& s, int frames = 1)
    {
        for (int i = 0; i < frames; ++i) {
            r.RenderFrame(cam, s);
        }
        return r.ReadbackLastFrameStats();
    }

    // SNAN_REQUIRE_NVAPI=1 makes a fallback to SM5 a failure. The software device never has the extension.
    void CheckRequiredNvapi(D3D11NaniteRenderer& r)
    {
        if (!GetEnvironmentVariableW(L"SNAN_REQUIRE_NVAPI", nullptr, 0)) return;
        if (test::IsSoftware(r.Device())) {
            CHECK_FALSE(r.UsingNvapiRaster());
            WARN("SNAN_REQUIRE_NVAPI skipped: NVAPI needs the real adapter. Set SNAN_TEST_D3D11_HW=1 as well.");
            return;
        }
        REQUIRE(r.UsingNvapiRaster());
    }
}

TEST_CASE("Tests get software devices without the debug layer unless told otherwise", "[stage1][test-device]")
{
    struct Switch
    {
        const wchar_t* name;
        wchar_t before[32]{};
        DWORD length;
        explicit Switch(const wchar_t* n) : name(n), length(GetEnvironmentVariableW(n, before, ARRAYSIZE(before))) {}
        ~Switch() { SetEnvironmentVariableW(name, length ? before : nullptr); }
        void operator=(const wchar_t* value) { REQUIRE(SetEnvironmentVariableW(name, value)); }
    } warp(L"SNAN_TEST_D3D11_WARP"), hardware(L"SNAN_TEST_D3D11_HW"), debug(L"SNAN_TEST_D3D11_DEBUG");
    const bool realHardware = test::HardwareTests(), realDebug = TestSwitch(L"SNAN_TEST_D3D11_DEBUG");
    const auto choose = [&](const wchar_t* w, const wchar_t* h, const wchar_t* d) {
        warp = w;
        hardware = h;
        debug = d;
        const auto c = ChooseStandaloneDevice(D3D11_CREATE_DEVICE_DEBUG | D3D11_CREATE_DEVICE_BGRA_SUPPORT);
        CHECK((c.flags & D3D11_CREATE_DEVICE_BGRA_SUPPORT) != 0);
        return std::pair{ c.software, (c.flags & D3D11_CREATE_DEVICE_DEBUG) != 0 };
    };
    CHECK(choose(nullptr, nullptr, nullptr) == std::pair{ false, true }); // the viewer and tools
    CHECK(choose(nullptr, nullptr, L"1") == std::pair{ false, true });
    CHECK(choose(L"1", nullptr, nullptr) == std::pair{ true, false });
    CHECK(choose(L"1", nullptr, L"1") == std::pair{ true, true });
    CHECK(choose(L"1", L"1", nullptr) == std::pair{ false, false });
    CHECK(choose(nullptr, L"1", L"1") == std::pair{ false, true });
    CHECK(choose(L"1", L"0", L"0") == std::pair{ true, false });
    CHECK(choose(L"1", L"10", L"yes") == std::pair{ true, false });

    // Code that asks D3D11 itself is refused before any driver loads, whatever the switches say by now.
    ComPtr<ID3D11Device> device;
    const auto ask = [&](D3D_DRIVER_TYPE type, UINT flags) {
        return D3D11CreateDevice(nullptr, type, nullptr, flags, nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, nullptr);
    };
    choose(nullptr, L"1", L"1");
    if (!realHardware) {
        CHECK(ask(D3D_DRIVER_TYPE_HARDWARE, 0) == DXGI_ERROR_UNSUPPORTED);
        CHECK(ask(D3D_DRIVER_TYPE_HARDWARE, D3D11_CREATE_DEVICE_DEBUG) == DXGI_ERROR_UNSUPPORTED);
        CHECK(ask(D3D_DRIVER_TYPE_UNKNOWN, 0) == DXGI_ERROR_UNSUPPORTED);
    }
    if (!realDebug) CHECK(ask(D3D_DRIVER_TYPE_WARP, D3D11_CREATE_DEVICE_DEBUG) == DXGI_ERROR_SDK_COMPONENT_MISSING);
    CHECK_FALSE(device);
}

TEST_CASE("Offline finest cut keeps every original cluster in both pine materials", "[stage1][cpu][reference-still]")
{
    auto a = GenerateProceduralAsset(ProceduralShape::PineTree, 4, 32);
    REQUIRE(a.submeshes.size() >= 2);
    // Screen error alone cannot distinguish exact planar simplifications.
    for (auto& group : a.groups) group.error = 0;
    const auto originals = [](const SnanAsset& mesh) {
        std::vector<std::array<std::uint32_t, 4>> result;
        for (const auto& c : mesh.clusters)
            if (c.refinedGroup == -1)
                result.push_back({c.vertexOffset, c.triangleOffset, c.packedCounts, c.packedMeta});
        return result;
    };
    const auto expected = originals(a);
    REQUIRE(expected.size() < a.clusters.size());
    auto truncated = a;
    truncated.vertices.clear();
    REQUIRE_THROWS(reference::KeepOriginalClusters(truncated));
    auto missing = a;
    missing.submeshes.back().clusterCount = 0;
    REQUIRE_THROWS(reference::KeepOriginalClusters(missing));
    reference::KeepOriginalClusters(a);
    REQUIRE(ValidateSnanAsset(a).ok);
    REQUIRE(a.clusters.size() == expected.size());
    REQUIRE(originals(a) == expected);
    REQUIRE(a.bvhNodes.empty());
    for (const auto& sub : a.submeshes) {
        REQUIRE(sub.levelCount == 1);
        REQUIRE(sub.clusterCount > 0);
        std::size_t next = sub.clusterOffset;
        for (auto n = sub.groupOffset; n < sub.groupOffset + sub.groupCount; ++n) {
            const auto& group = a.groups[n];
            REQUIRE(group.clusterOffset == next);
            REQUIRE(group.depth == 0);
            REQUIRE(group.error == std::numeric_limits<float>::max());
            for (auto i = 0u; i < group.clusterCount; ++i) {
                const auto& c = a.clusters.at(next++);
                REQUIRE(c.parentGroup == n);
                REQUIRE(UnpackClusterMaterial(c.packedMeta) == sub.materialIndex);
            }
        }
        REQUIRE(next == sub.clusterOffset + sub.clusterCount);
    }
}

TEST_CASE("Offline batches partition enabled placements and retain the real cells", "[stage1][cpu][reference-still]")
{
    Scene scene;
    auto& a = scene.assets.emplace_back();
    a.clusters.resize(2);
    for (auto& c : a.clusters) c.packedCounts = PackClusterCounts(3, 1);
    for (const auto id : {0u, 1u, 2u, 32u, 33u, 34u}) {
        auto& p = scene.instances.emplace_back();
        p.cellIndex = id + 100;
        p.condition = id;
    }
    const std::array<std::uint32_t, 2> input{0x80000002u, 1u};
    auto invalid = scene;
    REQUIRE_THROWS(reference::PlanBatches(invalid, {}));
    invalid = scene;
    REQUIRE_THROWS(reference::PlanBatches(invalid, input, {1, 100}));
    invalid = scene;
    REQUIRE_THROWS(reference::PlanBatches(invalid, input, {100, 1}));
    for (const auto limit : {reference::Cost{4, 100}, reference::Cost{100, 4}}) {
        auto copy = scene;
        REQUIRE(reference::PlanBatches(copy, input, limit) == 2);
        REQUIRE(copy.instances.size() == 4);
        const std::array<unsigned, 4> cells{100, 102, 132, 133};
        for (std::size_t i = 0; i < cells.size(); ++i) {
            REQUIRE(copy.instances[i].cellIndex == cells[i]);
            REQUIRE(copy.instances[i].condition == 1 + i / 2);
        }
    }
}

TEST_CASE("Timestamp readback requires a complete monotonic interval", "[stage1][cpu][benchmark-samples]")
{
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock{ 1000, FALSE };
    std::array<UINT64, 10> ticks{ 4000, 4001, 4001, 4001, 4002, 4002, 4002, 4003, 4003, 4005 };
    auto read = [&](bool complete = true) { return GpuPassTimings::FromTimestamps(9, complete, clock, ticks); };
    REQUIRE(read().valid);
    CHECK(read().frameIndex == 9);
    CHECK(read().totalMs == 5);
    CHECK(read().phase1DrawMs == 0);
    CHECK(read().landMs == 1);
    CHECK(read().grassMs == 0);
    CHECK(read().compositeMs == 2);
    CHECK_FALSE(read(false).valid);
    clock.Disjoint = TRUE;
    CHECK_FALSE(read().valid);
    benchmark::GpuSamples samples;
    samples.Add(read(), 9);
    CHECK(samples.disjoint == 1);
    CHECK(samples.Rejected() == 1);
    clock.Disjoint = FALSE;
    clock.Frequency = 0;
    CHECK_FALSE(read().valid);
    clock.Frequency = 1000;
    ticks[2] = 3999;
    CHECK_FALSE(read().valid);
    ticks.fill(4000);
    CHECK_FALSE(read().valid);
}

TEST_CASE("Viewer benchmark excludes unusable GPU timing frames from every pass", "[stage1][cpu][benchmark-samples]")
{
    benchmark::GpuSamples samples;
    GpuPassTimings t{};
    t.frameIndex = 7;
    t.phase1CullMs = 0.25;
    t.totalMs = 0.25;
    samples.Add(t, 7); // GPU reported a disjoint or missing sample.
    t.valid = true;
    samples.Add(t, 8); // Stale query slot.
    REQUIRE(samples.unavailable == 2);
    REQUIRE(samples.total.count == 0);

    samples.Add(t, 7); // Zero-length inactive passes are allowed.
    t.phase1CullMs = 0.0;
    t.totalMs = 0.0;
    samples.Add(t, 7);
    t.phase1CullMs = 0.5;
    t.totalMs = std::numeric_limits<double>::infinity();
    samples.Add(t, 7);
    t.totalMs = 0.375; // An interval exceeded the total.
    samples.Add(t, 7);
    t.totalMs = 0.625;
    t.grassMs = std::numeric_limits<double>::quiet_NaN();
    samples.Add(t, 7);
    t.grassMs = -0.125;
    samples.Add(t, 7);
    t.grassMs = 0.125;
    samples.Add(t, 7);

    CHECK(samples.malformed == 5);
    CHECK(samples.Rejected() == 7);
    REQUIRE(samples.total.count == 2);
    CHECK(samples.total.Mean() == 0.4375);
    CHECK(samples.total.mn == 0.25);
    CHECK(samples.total.mx == 0.625);
    CHECK(samples.p1c.Mean() == 0.375);
    CHECK(samples.grass.Mean() == 0.0625);
    CHECK(samples.h2.count == 2);
}

// -----------------------------------------------------------------------------------------------
// 1. Shader compilation, renderer init, procedural DAG assets
// -----------------------------------------------------------------------------------------------
TEST_CASE("Stage1: shaders compile and renderer initializes on the test device", "[stage1][gpu]")
{
    auto r = MakeRenderer(640, 360);
    std::printf("[init] adapter: %s\n", r->AdapterName().c_str());
    REQUIRE(r->Device() != nullptr);
    CHECK((test::HardwareTests() || test::IsSoftware(r->Device())));

    for (ProceduralShape shape : { ProceduralShape::Rock, ProceduralShape::Boulder, ProceduralShape::Mountain, ProceduralShape::Tower,
                                   ProceduralShape::PineTree, ProceduralShape::TerrainTile, ProceduralShape::Wall, ProceduralShape::HeroRock }) {
        const SnanAsset& a = GetCachedProceduralAsset(shape, 1u);
        const auto v = ValidateSnanAsset(a);
        INFO(ProceduralShapeName(shape) << ": " << v.error);
        REQUIRE(v.ok);
        std::uint32_t maxDepth = 0;
        std::size_t leafTris = 0;
        for (const auto& c : a.clusters) {
            maxDepth = std::max<std::uint32_t>(maxDepth, UnpackClusterLodLevel(c.packedMeta));
            if (c.refinedGroup < 0) {
                leafTris += UnpackClusterTriangleCount(c.packedCounts);
            }
        }
        std::printf("[init] %-12s clusters=%zu groups=%zu leafTris=%zu lodLevels=%u\n", ProceduralShapeName(shape), a.clusters.size(),
            a.groups.size(), leafTris, maxDepth + 1u);
        CHECK(maxDepth + 1u >= 3u);   // genuine multi-level DAG
        // Monotonic group errors along every refinement edge.
        for (const auto& c : a.clusters) {
            if (c.refinedGroup >= 0) {
                CHECK(a.groups[c.parentGroup].error >= a.groups[static_cast<std::size_t>(c.refinedGroup)].error);
            }
        }
    }

    const Scene scene = BuildSingleHeroFlyInScene();
    std::string err;
    REQUIRE(UploadScene(*r, scene, &err));
    RenderSettings s;
    const GpuFrameStats st = RenderAndRead(*r, CameraFromScene(scene), s, 2);
    REQUIRE(st.valid);
    CHECK(st.VisibleTriangles() > 0u);
    CHECK(st.OverflowFlags() == 0u);
}

// -----------------------------------------------------------------------------------------------
// 2. Continuous LOD distance sweep 200,000 -> 500 units
// -----------------------------------------------------------------------------------------------
TEST_CASE("Stage1: continuous LOD distance sweep 200000 -> 500 units", "[stage1][gpu][lod]")
{
    auto r = MakeRenderer(1920, 1080);
    const Scene scene = BuildSingleHeroFlyInScene();
    std::string err;
    REQUIRE(UploadScene(*r, scene, &err));

    RenderSettings s;
    s.enableHiZ = false;
    s.enableBackfaceCone = false;
    s.errorThresholdPx = 1.0f;

    const int steps = 48;
    std::vector<std::uint32_t> tris;
    std::vector<double> lods;
    std::set<int> roundedLods;
    for (int i = 0; i < steps; ++i) {
        const double t = static_cast<double>(i) / (steps - 1);
        const float dist = static_cast<float>(200000.0 * std::pow(500.0 / 200000.0, t));
        const Camera cam = MakeCamera({ 0.0f, -dist, 0.0f }, { 0.0f, 1.0f, 0.0f });
        const GpuFrameStats st = RenderAndRead(*r, cam, s);
        REQUIRE(st.valid);
        tris.push_back(st.VisibleTriangles());
        lods.push_back(st.AverageLodLevel());
        roundedLods.insert(static_cast<int>(std::lround(st.AverageLodLevel())));
        if (i % 6 == 0 || i == steps - 1) {
            std::printf("[lod] dist=%9.0f tris=%7u clusters=%5u avgLod=%.2f\n", dist, st.VisibleTriangles(), st.DrawnClusters(), st.AverageLodLevel());
        }
        INFO("distance " << dist);
        CHECK(st.VisibleTriangles() > 0u);   // zero dropout frames
        CHECK(st.OverflowFlags() == 0u);
    }

    int nonMonotonicTris = 0;
    int nonMonotonicLod = 0;
    for (int i = 1; i < steps; ++i) {
        if (static_cast<double>(tris[static_cast<std::size_t>(i)]) < 0.97 * static_cast<double>(tris[static_cast<std::size_t>(i - 1)])) {
            ++nonMonotonicTris;
        }
        if (lods[static_cast<std::size_t>(i)] > lods[static_cast<std::size_t>(i - 1)] + 0.05) {
            ++nonMonotonicLod;
        }
    }
    CHECK(nonMonotonicTris == 0);
    CHECK(nonMonotonicLod == 0);
    CHECK(tris.back() > tris.front() * 20u);
    CHECK(lods.front() > lods.back() + 2.0);
    CHECK(roundedLods.size() >= 4u);
}

// -----------------------------------------------------------------------------------------------
// 3. Draw-call collapse at 100,000 instances, 2560x1440
// -----------------------------------------------------------------------------------------------
TEST_CASE("Stage1: draw-call collapse at 100,000 instances (2560x1440)", "[stage1][gpu][perf]")
{
    auto r = MakeRenderer(2560, 1440);
    const Scene scene = BuildTamrielScaleBenchmarkScene(100000);
    REQUIRE(scene.instances.size() >= 100000u);
    std::string err;
    REQUIRE(UploadScene(*r, scene, &err));

    RenderSettings s;
    const Camera cam = CameraFromScene(scene);
    for (int i = 0; i < 10; ++i) {
        r->RenderFrame(cam, s);
    }
    double total = 0.0, p1c = 0.0, p1d = 0.0, p2c = 0.0, p2d = 0.0, hiz = 0.0;
    GpuFrameStats st;
    const int frames = 10;
    for (int i = 0; i < frames; ++i) {
        r->RenderFrame(cam, s);
        const GpuPassTimings t = r->ReadbackLastFrameTimings();
        st = r->ReadbackLastFrameStats();
        REQUIRE(t.valid);
        total += t.totalMs;
        p1c += t.phase1CullMs;
        p1d += t.phase1DrawMs;
        p2c += t.phase2CullMs;
        p2d += t.phase2DrawMs;
        hiz += t.hizBuild1Ms + t.hizBuild2Ms;
    }
    std::printf("[100k] instances=%u drawCalls=%u visibleInst=%u drawnClusters=%u tris=%u hizCulledInst=%u hizCulledClusters=%u\n",
        r->Summary().instanceCount, r->IndirectDrawCallsLastFrame(), st.VisibleInstances(), st.DrawnClusters(), st.VisibleTriangles(),
        st.HiZCulledInstances(), st.HiZCulledClusters());
    std::printf("[100k] GPU ms: total=%.3f p1cull=%.3f p1draw=%.3f hiz=%.3f p2cull=%.3f p2draw=%.3f (target < 2.0 ms)\n",
        total / frames, p1c / frames, p1d / frames, hiz / frames, p2c / frames, p2d / frames);

    CHECK(r->IndirectDrawCallsLastFrame() < 100u);
    CHECK(st.VisibleTriangles() > 0u);
    CHECK(st.VisibleInstances() > 1000u);
    CHECK(st.OverflowFlags() == 0u);
}

// -----------------------------------------------------------------------------------------------
// 4. 2-phase Hi-Z occlusion culling
// -----------------------------------------------------------------------------------------------
TEST_CASE("Mixed tree support is a validated whole DAG in either material order", "[stage1][cpu][tree-support]")
{
    // This fixture has no resident vertex data, like a metadata-only page.
    SnanAsset a;
    a.materials.resize(2);
    a.materials[1].flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    for (std::uint32_t side = 0; side < 2u; ++side) {
        auto& sub = a.submeshes.emplace_back();
        sub.materialIndex = side;
        sub.groupOffset = sub.clusterOffset = 2u * side;
        sub.groupCount = sub.clusterCount = 2u;
        for (std::uint32_t level = 0; level < 2u; ++level) {
            const auto n = sub.groupOffset + level;
            auto& group = a.groups.emplace_back();
            group.clusterOffset = n;
            group.clusterCount = 1;
            group.error = level ? 1000.0f : 1.25f;
            group.depth = level;
            auto& c = a.clusters.emplace_back();
            c.parentGroup = n;
            c.refinedGroup = level ? static_cast<std::int32_t>(n - 1u) : -1;
            c.packedMeta = PackClusterMeta(static_cast<std::uint16_t>(side), static_cast<std::uint8_t>(level),
                                          side ? kClusterFlagFoliage : kClusterFlagNone);
        }
    }
    constexpr std::uint32_t base = 37u;
    const auto split = [&] { return TreeSupportSplit(a, base, 512.0f); };
    const auto support = [](std::uint32_t tag, std::uint32_t group) {
        return (group < (tag >> 1u)) != ((tag & 1u) != 0u);
    };
    REQUIRE(split() == 78u);
    CHECK(support(split(), base));
    CHECK(support(split(), base + 1u));
    CHECK_FALSE(support(split(), base + 2u));
    CHECK_FALSE(support(0u, base));
    CHECK(TreeSupportSplit(a, 0u, 1536.0f) == 4u);
    CHECK(TreeSupportSplit(a, base, 511.99f) == 0u);
    CHECK(TreeSupportSplit(a, base, std::nanf("")) == 0u);
    CHECK(TreeSupportSplit(a, 0x7FFFFFFEu, 900.0f) == 0u);

    SECTION("Material order is independent of group order, including alpha-tested bark") {
        a.materials[0].flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided;
        CHECK(split() == 78u);
        std::swap(a.submeshes[0].materialIndex, a.submeshes[1].materialIndex);
        for (auto& c : a.clusters)
            c.packedMeta ^= 1u | (std::uint32_t(kClusterFlagFoliage) << 24u);
        REQUIRE(split() == 79u);
        CHECK_FALSE(support(split(), base + 1u));
        CHECK(support(split(), base + 2u));
        CHECK(support(split(), base + 3u));
    }
    SECTION("Unrelated materials remain on the original cut") {
        a.materials[0].flags = kMaterialFlagAlphaBlend;
        CHECK(split() == 0u);
        a.materials[0].flags = kMaterialFlagFoliage;
        CHECK(split() == 0u);
        a.materials[0].flags = 0u;
        a.materials[1].flags = kMaterialFlagFoliage | kMaterialFlagDoubleSided;
        CHECK(split() == 0u);
        a.materials.clear();
        CHECK(split() == 0u);
    }
    SECTION("No crossing, reverse or non-monotonic edges") {
        a.clusters[3].refinedGroup = 1;
        CHECK(split() == 0u);
        a.clusters[3].refinedGroup = 3;
        CHECK(split() == 0u);
        a.clusters[3].refinedGroup = 2;
        a.groups[2].error = 2000.0f;
        CHECK(split() == 0u);
    }
    SECTION("Inconsistent group and cluster metadata disable the tighter cut") {
        a.clusters[0].parentGroup = 1;
        CHECK(split() == 0u);
        a.clusters[0].parentGroup = 0;
        a.clusters[0].packedMeta ^= 1u;
        CHECK(split() == 0u);
        a.clusters[0].packedMeta ^= 1u | (std::uint32_t(kClusterFlagFoliage) << 24u);
        CHECK(split() == 0u);
        a.clusters[0].packedMeta = 0u;
        a.groups[0].clusterCount = 0xFFFFFFFFu;
        CHECK(split() == 0u);
        a.groups[0].clusterCount = 1;
        a.submeshes[1].groupOffset = 0;
        CHECK(split() == 0u);
    }
}

TEST_CASE("TREE canopy uses finest leaf bounds independently of page residency", "[stage1][cpu][foliage]")
{
    SnanAsset asset;
    constexpr auto leaf = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    asset.materials.emplace_back().flags = leaf;
    asset.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    SnanGpuCluster c{};
    c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(64, 128);
    c.aabbMin[0] = -100; c.aabbMax[0] = 300;
    c.aabbMin[1] = -200; c.aabbMax[1] = 200;
    c.aabbMin[2] = 256; c.aabbMax[2] = 768;
    asset.clusters.assign(16, c);
    // A loose parent and the trunk must not affect the crown.
    c.aabbMin[2] = -2000;
    c.refinedGroup = 0;
    asset.clusters.push_back(c);
    c.refinedGroup = -1;
    c.packedMeta = PackClusterMeta(1, 0, 0);
    asset.clusters.push_back(c);
    const auto canopy = TreeCanopy::Measure(asset);
    CHECK(canopy.center[0] == 100.f);
    CHECK(canopy.center[2] == 512.f);
    CHECK(canopy.density == 1.f);
    const auto inner = canopy.Encode(100, 0, 256, 0x1234ab01u);
    const auto outer = canopy.Encode(300, 0, 768, inner);
    // Upper nibbles are density, Z, Y, X. The original low half survives every upload.
    CHECK(inner == 0xf088ab01u);
    CHECK(outer == 0xff8fab01u);
    CHECK(canopy.Encode(200, -100, 512, 0xffff4321u) == 0xf84b4321u);
    CHECK(canopy.Encode(100, 0, 256, inner) == inner);
    CHECK(canopy.Encode(100, 0, 256, outer) == inner);
    CHECK(canopy.Encode(700, -900, 1024, outer) == 0xff0fab01u);
    CHECK(canopy.Encode(-700, 900, -1024, outer) == 0xf0f0ab01u);
    SECTION("Invalid inputs clear stale canopy data") {
        auto invalid = canopy;
        for (float d : {0.f, -1.f, std::nanf(""), std::numeric_limits<float>::infinity()}) {
            invalid.density = d;
            CHECK(invalid.Encode(100, 0, 256, outer) == 0xab01u);
        }
        for (float p : {std::nanf(""), std::numeric_limits<float>::infinity()}) {
            CHECK(canopy.Encode(p, 0, 256, outer) == 0xab01u);
            CHECK(canopy.Encode(100, p, 256, outer) == 0xab01u);
            CHECK(canopy.Encode(100, 0, p, outer) == 0xab01u);
        }
    }
    SECTION("Shrubs and sparse trees admit more direct sun") {
        asset.clusters.resize(1);
        CHECK(TreeCanopy::Measure(asset).density == 1.f / 16);
        CHECK((TreeCanopy::Measure(asset).Encode(100, 0, 256, outer) >> 28) == 1u);
        asset.clusters[0].aabbMax[2] = 384;
        CHECK(TreeCanopy::Measure(asset).density == 1.f / 64);
        CHECK((TreeCanopy::Measure(asset).Encode(100, 0, 256, outer) >> 28) == 0u);
    }
    SECTION("Non-leaf and blended surfaces are excluded") {
        for (const auto flag : { kMaterialFlagAlphaTest, kMaterialFlagDoubleSided, kMaterialFlagFoliage, kMaterialFlagAlphaBlend }) {
            asset.materials[0].flags = leaf ^ flag;
            CHECK(TreeCanopy::Measure(asset).density == 0.f);
        }
        asset.materials.clear();
        CHECK(TreeCanopy::Measure(asset).density == 0.f);
    }
    SECTION("Unusable finest bounds fail closed") {
        asset.clusters.front().aabbMin[2] = std::nanf("");
        CHECK(TreeCanopy::Measure(asset).density == 0.f);
        asset.clusters.front().aabbMin[2] = 800;
        CHECK(TreeCanopy::Measure(asset).density == 0.f);
        asset.clusters.resize(1);
        asset.clusters.front().aabbMin[2] = 768;
        CHECK(TreeCanopy::Measure(asset).density == 0.f);
    }
}

TEST_CASE("Only TREE placements light both leaf faces with the authored normal", "[stage1][gpu][foliage]")
{
    constexpr unsigned w = 321, h = 179;
    const bool indexed = GENERATE(true, false);
    CAPTURE(indexed);
    auto renderer = MakeRenderer(w, h, indexed);
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    auto& group = asset.groups.emplace_back();
    group.clusterCount = 1;
    group.error = 1.e20f;
    auto& c = asset.clusters.emplace_back();
    group.radius = c.radius = 550.f;
    c.refinedGroup = -1;
    c.packedCone = 0x7f000000u;
    c.packedMeta = PackClusterMeta(0, 0, kClusterFlagAlphaTest | kClusterFlagDoubleSided | kClusterFlagFoliage);
    c.packedCounts = PackClusterCounts(6, 128);
    c.aabbMin[0] = c.aabbMin[2] = -360;
    c.aabbMax[0] = c.aabbMax[2] = 360;
    c.aabbMin[1] = -10;
    c.aabbMax[1] = 10;
    // Mirrored leaf cards with the same +Z normal and opposite winding.
    for (const float side : { -1.f, 1.f }) {
        for (const auto point : { XMFLOAT3{ 0, -10, -360 }, XMFLOAT3{ 360, -10, -360 }, XMFLOAT3{ 180, 10, 360 } }) {
            auto& v = asset.vertices.emplace_back();
            v.pos[0] = side * point.x;
            v.pos[1] = point.y;
            v.pos[2] = point.z;
            v.colorRgba8 = 0xff808080u;
        }
    }
    // Enough triangle density for the canopy term to survive RGBA8 readback.
    for (int i = 0; i < 64; ++i) {
        asset.packedTriangles.push_back(0x020100u);
        asset.packedTriangles.push_back(0x050403u);
    }
    scene.instances.push_back({ 0, MakeInstanceTransform(-420, 0, 0, 0, 1) });
    scene.instances.push_back({ 0, MakeInstanceTransform(420, 0, 0, 0, 1) });
    scene.instances.back().treePlacement = true;
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    for (const bool reverse : { false, true }) {
        for (const bool hiz : { false, true }) {
            CAPTURE(reverse, hiz);
            // The canopy term is evaluated per vertex. For the fade test, keep
            // even the upper tips below the backlit underside threshold.
            auto sample = [&](DebugMode mode, float eyeZ = 320.f) {
                RenderSettings settings;
                settings.reverseZ = reverse;
                settings.enableHiZ = hiz;
                settings.debugMode = mode;
                const auto pose = MakeCamera({ 0.f, -1000.f, eyeZ }, { 0.f, 1.f, -eyeZ / 1000.f });
                const auto stats = RenderAndRead(*renderer, pose, settings, hiz ? 3 : 1);
                REQUIRE(stats.valid);
                REQUIRE(stats.OverflowFlags() == 0u);
                REQUIRE(stats.VisibleTriangles() == 256u);
                std::vector<std::uint32_t> pixels;
                REQUIRE(renderer->ReadbackColorRgba8(pixels));
                REQUIRE(pixels.size() == w * h);
                std::array<int, 4> blue{};
                // Centers are +/-420 and cards are offset by +/-180, projected at 60 degrees.
                constexpr unsigned screenX[] = { 71, 125, 195, 249 };
                constexpr unsigned tiltedX[] = { 86, 130, 190, 234 };
                for (std::size_t i = 0; i < blue.size(); ++i) {
                    const auto x = eyeZ == 320.f ? screenX[i] : tiltedX[i];
                    blue[i] = (pixels[w * (h / 2) + x] >> 16) & 255u;
                }
                return blue;
            };
            const auto normal = sample(DebugMode::Normals);
            CHECK(std::min(normal[0], normal[1]) == 0);
            CHECK(std::max(normal[0], normal[1]) == 255);
            CHECK(normal[2] == 255);
            CHECK(normal[3] == 255);
            const auto lit = sample(DebugMode::Lit);
            CHECK(std::abs(lit[2] - lit[3]) <= 1);
            CHECK(std::min(lit[2], lit[3]) > std::min(lit[0], lit[1]) + 25);
            CHECK(std::max(lit[2], lit[3]) < std::max(lit[0], lit[1]));

            // Move the fade through the cards without changing any geometry.
            // Only the TREE instances may brighten. Near shadows and the
            // normal of each shared STAT and TREE face must survive.
            renderer->SetMaterialDetail(true, true, 0, 1.f, 2000.f);
            CHECK(sample(DebugMode::Lit) == lit);
            renderer->SetMaterialDetail(true, true, 0, 1.f, 1180.f);
            const auto transition = sample(DebugMode::Lit);
            renderer->SetMaterialDetail(true, true, 0, 1.f, 500.f);
            const auto distant = sample(DebugMode::Lit);
            for (unsigned i = 0; i < 2; ++i) {
                CHECK(transition[i] == lit[i]);
                CHECK(distant[i] == lit[i]);
                CHECK(transition[i + 2] >= lit[i + 2]);
                CHECK(transition[i + 2] <= distant[i + 2]);
                CHECK(distant[i + 2] > lit[i + 2]);
            }
            CHECK(transition != lit);
            CHECK(transition != distant);
            CHECK(std::abs(distant[2] - distant[3]) <= 1);
            CHECK(sample(DebugMode::Normals) == normal);
            renderer->SetMaterialDetail(true, true);
            CHECK(sample(DebugMode::Lit) == lit);

            // Looking up through a backlit crown must keep both underside
            // windings in shade. Looking down must still ease the occlusion.
            for (const float z : { -750.f, 750.f }) {
                CAPTURE(z);
                const auto before = sample(DebugMode::Lit, z);
                const auto normals = sample(DebugMode::Normals, z);
                renderer->SetMaterialDetail(true, true, 0, 1.f, 2000.f);
                CHECK(sample(DebugMode::Lit, z) == before);
                renderer->SetMaterialDetail(true, true, 0, 1.f, 500.f);
                const auto after = sample(DebugMode::Lit, z);
                CHECK(sample(DebugMode::Normals, z) == normals);
                CHECK(after[0] == before[0]);
                CHECK(after[1] == before[1]);
                for (unsigned i : { 2u, 3u }) {
                    if (z < 0.f)
                        CHECK(after[i] < before[i]);
                    else
                        CHECK(after[i] > before[i]);
                }
                renderer->SetMaterialDetail(true, true);
            }
        }
    }
}

TEST_CASE("Stage1: group ownership is verified before GPU group selection", "[stage1][gpu][lod]")
{
    auto r = MakeRenderer(321, 179);
    Scene scene = BuildSingleHeroFlyInScene();
    auto& asset = scene.assets.front();
    REQUIRE(asset.groups.size() > 1u);
    REQUIRE_FALSE(asset.clusters.empty());
    auto& owner = asset.clusters.front().parentGroup;
    owner = owner == 0u ? 1u : 0u;
    std::string error;
    REQUIRE_FALSE(UploadScene(*r, scene, &error));
    CHECK(error.find("parentGroup") != std::string::npos);
}

TEST_CASE("Stage1: complementary foliage cut masks partition both windings through Hi-Z", "[stage1][gpu][lod][foliage]")
{
    constexpr unsigned w = 321, h = 179;
    auto renderer = MakeRenderer(w, h);
    if (!renderer->IndexedObjects()) {
        SKIP("Indexed geometry unavailable");
    }
    const auto camera = MakeCamera({ 0, -1000, 0 }, { 0, 1, 0 });
    Scene scene;
    SnanAsset& asset = scene.assets.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    // The same solid triangle, opposite windings and different colors at each level.
    // The camera and projected depth stay fixed while error thresholds move across the edge.
    constexpr float radius = 600.0f;
    const float focal = h * 0.5f / std::tan(camera.fovYRadians * 0.5f);
    for (unsigned level : { 0u, 1u }) {
        auto& group = asset.groups.emplace_back();
        group.clusterOffset = level;
        group.clusterCount = 1;
        group.depth = level;
        group.radius = radius;
        group.error = level ? 1.0e20f : 1.96f * (1000.0f - radius) / focal;
        auto& cluster = asset.clusters.emplace_back();
        cluster.parentGroup = level;
        cluster.refinedGroup = level ? 0 : -1;
        cluster.radius = radius;
        cluster.aabbMin[0] = cluster.aabbMin[2] = -400.0f;
        cluster.aabbMax[0] = cluster.aabbMax[2] = 400.0f;
        cluster.vertexOffset = level * 3;
        cluster.triangleOffset = level;
        cluster.packedCounts = PackClusterCounts(3, 1);
        cluster.packedMeta = PackClusterMeta(0, static_cast<std::uint8_t>(level), kClusterFlagAlphaTest | kClusterFlagDoubleSided);
        cluster.packedCone = 0x7f000000u;
        for (const auto point : { XMFLOAT2{ -400, -400 }, XMFLOAT2{ 400, -400 }, XMFLOAT2{ 0, 400 } }) {
            auto& vertex = asset.vertices.emplace_back();
            vertex.pos[0] = point.x;
            vertex.pos[2] = point.y;
            vertex.colorRgba8 = level ? 0xff0000ffu : 0xff00ff00u;
        }
        asset.packedTriangles.push_back(level ? 0x010200u : 0x020100u);
    }
    scene.instances.push_back({ 0, MakeInstanceTransform(0, 0, 0, 0, 1) });
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    for (const bool reverse : { false, true }) {
        auto render = [&](float threshold, bool hiz) {
            RenderSettings settings;
            settings.reverseZ = reverse;
            settings.errorThresholdPx = threshold;
            settings.enableHiZ = hiz;
            auto stats = RenderAndRead(*renderer, camera, settings, hiz ? 3 : 1);
            REQUIRE(stats.valid);
            REQUIRE(stats.OverflowFlags() == 0u);
            std::vector<std::uint32_t> pixels;
            REQUIRE(renderer->ReadbackColorRgba8(pixels));
            REQUIRE(pixels.size() == w * h);
            return pixels;
        };
        const auto coarse = render(2.2f, false);
        const auto fine = render(1.8f, false);
        const auto mixed = render(2.0f, false);
        CHECK(mixed == render(2.0f, true));
        std::size_t nCoarse = 0, nFine = 0, nOther = 0;
        for (std::size_t i = 0; i < mixed.size(); ++i) {
            if (coarse[i] == fine[i]) {
                nOther += mixed[i] != coarse[i];
            } else if (mixed[i] == coarse[i]) {
                ++nCoarse;
            } else if (mixed[i] == fine[i]) {
                ++nFine;
            } else {
                ++nOther;
            }
        }
        CHECK(nOther == 0u);
        CHECK(nFine > 1000u);
        CHECK(nCoarse > 1000u);
        CHECK(nFine * 10u > 9u * nCoarse);
        CHECK(nFine * 10u < 11u * nCoarse);
    }
}

TEST_CASE("Mixed TREE support refines just the trunk through both Hi-Z phases", "[stage1][gpu][tree-support]")
{
    constexpr unsigned w = 321, h = 179;
    auto renderer = MakeRenderer(w, h);
    if (!renderer->IndexedObjects()) {
        SKIP("Indexed geometry unavailable");
    }
    const auto camera = MakeCamera({ 0, -1000, 0 }, { 0, 1, 0 });
    constexpr float radius = 600.0f;
    const float focal = h * 0.5f / std::tan(camera.fovYRadians * 0.5f);
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    // Left triangle is bark, right triangle is foliage. Both have the same
    // 1.5px error. Different vertex colors make the selected level observable.
    for (unsigned side : { 0u, 1u }) {
        asset.materials.emplace_back().flags = kMaterialFlagDoubleSided |
            (side ? kMaterialFlagFoliage | kMaterialFlagAlphaTest : 0u);
        auto& sub = asset.submeshes.emplace_back();
        sub.materialIndex = side;
        sub.groupOffset = sub.clusterOffset = 2u * side;
        sub.groupCount = sub.clusterCount = sub.levelCount = 2;
        const float cx = side ? 220.0f : -220.0f;
        for (unsigned level : { 0u, 1u }) {
            const auto idx = sub.groupOffset + level;
            auto& group = asset.groups.emplace_back();
            group.clusterOffset = idx;
            group.clusterCount = 1;
            group.depth = level;
            group.radius = radius;
            group.error = level ? 1.0e20f : 1.5f * (1000.0f - radius) / focal;
            auto& c = asset.clusters.emplace_back();
            c.parentGroup = idx;
            c.refinedGroup = level ? static_cast<int>(idx - 1u) : -1;
            c.radius = radius;
            c.aabbMin[0] = cx - 180.0f;
            c.aabbMax[0] = cx + 180.0f;
            c.aabbMin[2] = -360.0f;
            c.aabbMax[2] = 360.0f;
            c.vertexOffset = idx * 3;
            c.triangleOffset = idx;
            c.packedCounts = PackClusterCounts(3, 1);
            c.packedMeta = PackClusterMeta(static_cast<std::uint16_t>(side), static_cast<std::uint8_t>(level),
                kClusterFlagDoubleSided | (side ? kClusterFlagFoliage | kClusterFlagAlphaTest : 0u));
            c.packedCone = 0x7f000000u;
            for (const auto p : { XMFLOAT2{ -180, -360 }, XMFLOAT2{ 180, -360 }, XMFLOAT2{ 0, 360 } }) {
                auto& v = asset.vertices.emplace_back();
                v.pos[0] = cx + p.x;
                v.pos[2] = p.y;
                v.colorRgba8 = level ? 0xff0000ffu : 0xff00ff00u;
            }
            asset.packedTriangles.push_back(0x020100u);
        }
    }
    scene.instances.push_back({ 0, MakeInstanceTransform(0, 0, 0, 0, 1), 0, {}, 0, false });
    auto render = [&](float error, bool reverse, bool hiz) {
        RenderSettings settings;
        settings.reverseZ = reverse;
        settings.errorThresholdPx = error;
        settings.enableHiZ = hiz;
        const auto stats = RenderAndRead(*renderer, camera, settings, hiz ? 3 : 1);
        REQUIRE(stats.valid);
        REQUIRE(stats.OverflowFlags() == 0u);
        REQUIRE(stats.VisibleTriangles() == 2u);
        std::vector<std::uint32_t> pixels;
        REQUIRE(renderer->ReadbackColorRgba8(pixels));
        REQUIRE(pixels.size() == w * h);
        return pixels;
    };
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    const auto coarse = render(2.0f, true, false);
    const auto fine = render(0.8f, true, false);
    const auto reflection = render(2.0f, false, false);
    scene.instances[0].treePlacement = true;
    REQUIRE(UploadSceneMove(*renderer, scene, &error));
    const auto mixed = render(2.0f, true, false);
    CHECK(mixed == render(2.0f, true, true));
    CHECK(fine == render(0.8f, true, true));
    CHECK(reflection == render(2.0f, false, true));
    std::size_t left = 0, right = 0, different = 0;
    for (std::size_t i = 0; i < mixed.size(); ++i) {
        const bool bark = i % w < w / 2u;
        if (coarse[i] != fine[i]) {
            ++(bark ? left : right);
        }
        different += mixed[i] != (bark ? fine[i] : coarse[i]);
    }
    CHECK(left > 500u);
    CHECK(right > 500u);
    CHECK(different == 0u);
}

TEST_CASE("Stage1: aligned Hi-Z footprints preserve pixels around a partial wall at odd sizes", "[stage1][gpu][hiz]")
{
    auto r = MakeRenderer(997, 563);
    Scene scene = BuildOcclusionWallScene();
    // Narrow the wall so AABBs cross the wall silhouette as well as the
    // trailing odd row and column folded into the pyramid's edge texels.
    scene.instances.front().world = MakeInstanceTransform(0.0f, 2500.0f, 0.0f, 0.0f, 0.14f);
    std::string error;
    REQUIRE(UploadScene(*r, scene, &error));
    for (bool reverseZ : { false, true }) {
        for (float offset : { -1137.0f, 1137.0f }) {
            CAPTURE(reverseZ, offset);
            auto camera = CameraFromScene(scene);
            camera.position.x = offset;
            RenderSettings settings;
            settings.reverseZ = reverseZ;
            settings.errorThresholdPx = 2.0f;
            settings.enableHiZ = false;
            const auto all = RenderAndRead(*r, camera, settings, 2);
            std::vector<std::uint32_t> reference, occluded;
            REQUIRE(r->ReadbackColorRgba8(reference));
            settings.enableHiZ = true;
            const auto cut = RenderAndRead(*r, camera, settings, 4);
            REQUIRE(r->ReadbackColorRgba8(occluded));
            REQUIRE(all.valid);
            REQUIRE(cut.valid);
            CHECK(cut.OverflowFlags() == 0u);
            CHECK(cut.HiZCulledInstances() > 0u);
            CHECK(cut.VisibleTriangles() < all.VisibleTriangles());
            // Equal-depth triangles can resolve in either order across indirect draws.
            CHECK(ImageMismatch(reference, occluded) < 0.002);
        }
    }
}

TEST_CASE("Stage1: 2-phase Hi-Z occlusion culling and same-frame disocclusion rescue", "[stage1][gpu][hiz]")
{
    auto r = MakeRenderer(1920, 1080);
    const Scene scene = BuildOcclusionWallScene();
    std::string err;
    REQUIRE(UploadScene(*r, scene, &err));

    const Camera front = MakeCamera(scene.cameraPosition, { 0.0f, 1.0f, 0.0f }, scene.zFar);
    const Camera back = MakeCamera(scene.cameraPosition, { 0.0f, -1.0f, 0.0f }, scene.zFar);

    RenderSettings off;
    off.enableHiZ = false;
    RenderSettings on;
    on.enableHiZ = true;

    const GpuFrameStats sOff = RenderAndRead(*r, front, off, 3);
    const GpuFrameStats sOn = RenderAndRead(*r, front, on, 4);
    REQUIRE(sOff.valid);
    REQUIRE(sOn.valid);
    const double reduction = 1.0 - static_cast<double>(sOn.DrawnClusters()) / std::max(1.0, static_cast<double>(sOff.DrawnClusters()));
    std::printf("[hiz] Hi-Z off: clusters=%u tris=%u | Hi-Z on: clusters=%u tris=%u hizCulledInst=%u hizCulledClusters=%u -> %.1f%% cluster reduction\n",
        sOff.DrawnClusters(), sOff.VisibleTriangles(), sOn.DrawnClusters(), sOn.VisibleTriangles(), sOn.HiZCulledInstances(),
        sOn.HiZCulledClusters(), reduction * 100.0);
    CHECK(reduction > 0.60);
    CHECK(sOn.VisibleTriangles() > 0u);

    // Steady-state reference image looking backwards.
    std::vector<std::uint32_t> steadyBack, turnFrame;
    {
        RenderAndRead(*r, back, on, 4);
        REQUIRE(r->ReadbackColorRgba8(steadyBack));
    }
    // Re-establish the front-facing pyramid, then turn 180 degrees in ONE frame.
    RenderAndRead(*r, front, on, 3);
    const GpuFrameStats sTurn = RenderAndRead(*r, back, on, 1);
    REQUIRE(r->ReadbackColorRgba8(turnFrame));
    const double turnMismatch = ImageMismatch(turnFrame, steadyBack);
    std::printf("[hiz] 180-degree turn frame: phase2Rescued=%u drawnClusters=%u mismatch vs steady=%.4f%%\n",
        sTurn.Phase2RescuedClusters(), sTurn.DrawnClusters(), turnMismatch * 100.0);
    CHECK(sTurn.Phase2RescuedClusters() > 0u);
    CHECK(turnMismatch < 0.002);   // zero 1-frame pop-in

    // Sudden occluder removal (wall cell toggled off) in a single frame.
    RenderAndRead(*r, front, on, 3);
    r->SetCellVisible(scene.occluderCell, false);
    std::vector<std::uint32_t> removalFrame, removalSteady;
    const GpuFrameStats sRemoval = RenderAndRead(*r, front, on, 1);
    REQUIRE(r->ReadbackColorRgba8(removalFrame));
    RenderAndRead(*r, front, on, 3);
    REQUIRE(r->ReadbackColorRgba8(removalSteady));
    const double removalMismatch = ImageMismatch(removalFrame, removalSteady);
    std::printf("[hiz] occluder removal frame: phase2Rescued=%u (instances %u) mismatch vs steady=%.4f%%\n", sRemoval.Phase2RescuedClusters(),
        sRemoval.raw[kStatPhase2RescuedInstances], removalMismatch * 100.0);
    CHECK(sRemoval.Phase2RescuedClusters() > 0u);
    CHECK(removalMismatch < 0.002);
    r->SetCellVisible(scene.occluderCell, true);
}

// -----------------------------------------------------------------------------------------------
// 5. Reverse-Z D32_FLOAT vs Standard-Z D24
// -----------------------------------------------------------------------------------------------
TEST_CASE("Stage1: paired depth reductions preserve every texel including odd edges", "[stage1][gpu][depth][hiz-levels]")
{
    auto r = MakeRenderer(321, 189);
    const Scene hero = BuildSingleHeroFlyInScene();
    std::string err;
    REQUIRE(UploadScene(*r, hero, &err));
    const auto camera = CameraFromScene(hero);
    // Exercise odd trailing pixels, partial groups, paired and unpaired
    // levels, power-of-two boundaries, and a degenerate single-texel axis.
    struct Size { UINT w, h; };
    for (const auto [w, h] : { Size{321, 189}, Size{319, 181}, Size{256, 128},
                               Size{65, 1}, Size{1, 18}, Size{8, 7}, Size{1, 1} }) {
        REQUIRE(r->Resize(w, h, &err));
        for (bool reverse : {true, false}) {
            CAPTURE(w, h, reverse);
            RenderSettings settings;
            settings.enableHiZ = true;
            settings.reverseZ = reverse;
            RenderAndRead(*r, camera, settings, 2);
            std::vector<float> depth;
            REQUIRE(r->ReadbackDepth(depth));
            REQUIRE(depth.size() == size_t(w) * h);
            ID3D11Texture2D* pyramid = r->HiZTexture();
            REQUIRE(pyramid);
            D3D11_TEXTURE2D_DESC desc{};
            pyramid->GetDesc(&desc);
            REQUIRE(desc.Width == std::max(1u, w >> 1u));
            REQUIRE(desc.Height == std::max(1u, h >> 1u));
            UINT levels = 1;
            while (((std::max(w, h) - 1u) >> levels) > 3u) ++levels;
            REQUIRE(desc.MipLevels == levels);
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            desc.BindFlags = desc.MiscFlags = 0;
            ComPtr<ID3D11Texture2D> readback;
            REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&desc, nullptr, &readback)));
            auto* ctx = r->Context();
            ctx->CopyResource(readback.Get(), pyramid);
            for (UINT i = 0; i < levels; ++i) {
                CAPTURE(i);
                // Directly map each full-res pixel using the consumer's footprint.
                // This does not repeat the GPU's sequence of 2x2 reductions.
                const auto dw = std::max(1u, w >> (i + 1)), dh = std::max(1u, h >> (i + 1));
                std::vector<float> ref(dw * dh, reverse ? 1.f : 0.f);
                for (UINT y = 0; y < h; ++y) {
                    const auto row = std::min(dh - 1u, y >> (i + 1)) * dw;
                    for (UINT x = 0; x < w; ++x) {
                        auto& z = ref[row + std::min(dw - 1u, x >> (i + 1))];
                        const auto d = depth[y * w + x];
                        z = reverse ? std::min(z, d) : std::max(z, d);
                    }
                }
                D3D11_MAPPED_SUBRESOURCE data{};
                REQUIRE(SUCCEEDED(ctx->Map(readback.Get(), i, D3D11_MAP_READ, 0, &data)));
                UINT errors = 0;
                for (UINT y = 0; y < dh; ++y) {
                    const auto* bytes = static_cast<const std::uint8_t*>(data.pData) + size_t(y) * data.RowPitch;
                    const auto* row = reinterpret_cast<const float*>(bytes);
                    for (UINT x = 0; x < dw; ++x) {
                        // Allow one D24 code for GPU UNORM conversion, exact D32 otherwise.
                        errors += !(std::abs(row[x] - ref[y * dw + x]) <= (reverse ? 0.f : 1.f / 16777215.f));
                    }
                }
                ctx->Unmap(readback.Get(), i);
                CHECK(errors == 0);
            }
        }
    }
}

TEST_CASE("Stage1: Reverse-Z D32_FLOAT vs Standard-Z D24 depth modes", "[stage1][gpu][depth]")
{
    auto r = MakeRenderer(1920, 1080);

    // Detailed rock scaled to ~3,000 units radius, 150,000 units away.
    Scene scene;
    scene.assets.push_back(GetCachedProceduralAsset(ProceduralShape::HeroRock, 1u));
    scene.assetNames.push_back("HeroRock");
    SceneInstance inst;
    inst.assetIndex = 0;
    inst.world = MakeInstanceTransform(0.0f, 150000.0f, 0.0f, 0.4f, 15.0f);
    scene.instances.push_back(inst);
    std::string err;
    REQUIRE(UploadScene(*r, scene, &err));

    const Camera cam = MakeCamera({ 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, 1000000.0f);
    struct Result
    {
        std::size_t covered = 0;
        std::size_t distinctDepths = 0;
        std::size_t litPixels = 0;
        std::uint32_t tris = 0;
    };
    auto run = [&](bool reverse) {
        RenderSettings s;
        s.reverseZ = reverse;
        const GpuFrameStats st = RenderAndRead(*r, cam, s, 3);
        std::vector<float> depth;
        std::vector<std::uint32_t> color;
        REQUIRE(r->ReadbackDepth(depth));
        REQUIRE(r->ReadbackColorRgba8(color));
        Result res;
        res.tris = st.VisibleTriangles();
        std::set<float> distinct;
        const float clearDepth = reverse ? 0.0f : 1.0f;
        for (float d : depth) {
            if (d != clearDepth) {
                ++res.covered;
                distinct.insert(d);
            }
        }
        res.distinctDepths = distinct.size();
        const std::uint32_t sky = color.empty() ? 0u : color[0];
        for (std::uint32_t c : color) {
            if (c != sky) {
                ++res.litPixels;
            }
        }
        return res;
    };
    const Result rev = run(true);
    const Result std24 = run(false);
    std::printf("[depth] @150k units: Reverse-Z D32 covered=%zu distinctDepths=%zu tris=%u | Standard-Z D24 covered=%zu distinctDepths=%zu tris=%u\n",
        rev.covered, rev.distinctDepths, rev.tris, std24.covered, std24.distinctDepths, std24.tris);
    CHECK(rev.covered > 500u);
    CHECK(std24.covered > 500u);
    CHECK(rev.litPixels > 500u);
    CHECK(std24.litPixels > 500u);
    CHECK(rev.distinctDepths >= 200u);                       // no precision collapse under Reverse-Z
    CHECK(rev.distinctDepths > std24.distinctDepths * 4u);   // D24 standard-Z quantizes the same surface

    // Both modes on a near-field scene.
    const Scene hero = BuildSingleHeroFlyInScene();
    REQUIRE(UploadScene(*r, hero, &err));
    for (bool reverse : { true, false }) {
        RenderSettings s;
        s.reverseZ = reverse;
        const GpuFrameStats st = RenderAndRead(*r, CameraFromScene(hero), s, 3);
        std::vector<float> depth;
        REQUIRE(r->ReadbackDepth(depth));
        const float clearDepth = reverse ? 0.0f : 1.0f;
        const auto covered = std::count_if(depth.begin(), depth.end(), [&](float d) { return d != clearDepth && d >= 0.0f && d <= 1.0f; });
        INFO("reverseZ=" << reverse);
        CHECK(st.VisibleTriangles() > 0u);
        CHECK(covered > 10000);
    }
}

// -----------------------------------------------------------------------------------------------
// 6. Cell visibility bitmask (Scope A prep)
// -----------------------------------------------------------------------------------------------
TEST_CASE("Stage1: cell visibility bitmask toggles instances on the GPU without a rebuild", "[stage1][gpu][cells]")
{
    auto r = MakeRenderer(1280, 720);
    RenderSettings s;
    s.enableHiZ = false;

    // Single hero instance in cell 0.
    const Scene hero = BuildSingleHeroFlyInScene();
    std::string err;
    REQUIRE(UploadScene(*r, hero, &err));
    const Camera heroCam = CameraFromScene(hero);
    const GpuFrameStats a = RenderAndRead(*r, heroCam, s);
    REQUIRE(a.VisibleTriangles() > 0u);
    r->SetCellVisible(0, false);
    const GpuFrameStats b = RenderAndRead(*r, heroCam, s);
    CHECK(b.VisibleTriangles() == 0u);
    CHECK(b.VisibleInstances() == 0u);
    CHECK(b.CellCulledInstances() == 1u);
    r->SetCellVisible(0, true);
    const GpuFrameStats c = RenderAndRead(*r, heroCam, s);
    CHECK(c.VisibleTriangles() == a.VisibleTriangles());

    // The appended mask must remain independent of every cell update,
    // including an oversized setter. Use a bit past the first 32 parents.
    r->ClearScene();
    const auto& inst = hero.instances.at(0);
    r->AddAsset(hero.assets.at(inst.assetIndex));
    r->AddInstance(0, inst.world, 0, inst.snow, 66);
    std::uint32_t states[3]{0, 0, 2};
    REQUIRE(r->CommitScene(&err, states));
    CHECK(RenderAndRead(*r, heroCam, s).VisibleTriangles() == a.VisibleTriangles());
    states[2] = 1;
    REQUIRE(r->SetConditionVisibilityMask(states));
    r->SetCellVisible(kCellMaskWords * 32u + 65, true);
    std::vector<std::uint32_t> all(kCellMaskWords + 3, 0xffffffffu);
    r->SetCellVisibilityMask(all);
    CHECK(RenderAndRead(*r, heroCam, s).VisibleInstances() == 0);
    CHECK_FALSE(r->SetConditionVisibilityMask(all));
    states[2] = 2;
    REQUIRE(r->SetConditionVisibilityMask(states));
    r->SetCellVisible(0, false);
    CHECK(RenderAndRead(*r, heroCam, s).VisibleInstances() == 0);
    r->SetCellVisible(0, true);
    CHECK(RenderAndRead(*r, heroCam, s).VisibleTriangles() == a.VisibleTriangles());
    r->ClearScene();
    r->AddAsset(hero.assets.at(inst.assetIndex));
    r->AddInstance(0, inst.world, 0, {}, 97);
    CHECK_FALSE(r->CommitScene(&err, states));
    err.clear();

    // Cross the 64-lane group boundary with separate bounds and transform
    // records. An unowned placement still obeys its condition, independently
    // of its neighbors' cell, the first mask word and the last cell bit.
    r->ClearScene();
    r->AddAsset(hero.assets.at(inst.assetIndex));
    constexpr auto lastCell = kCellMaskWords * 32u - 1u;
    for (unsigned i = 0; i < 64; ++i) r->AddInstance(0, inst.world, lastCell, {}, 1);
    r->AddInstance(0, inst.world, kInvalidCell, {}, 96);
    std::uint32_t edgeBits[3]{1u, 0u, 0x80000000u};
    REQUIRE(r->CommitScene(&err, edgeBits));
    r->SetCellVisible(lastCell, false);
    CHECK(RenderAndRead(*r, heroCam, s).VisibleInstances() == 1);
    edgeBits[2] = 0;
    REQUIRE(r->SetConditionVisibilityMask(edgeBits));
    CHECK(RenderAndRead(*r, heroCam, s).VisibleInstances() == 0);
    r->SetCellVisible(lastCell, true);
    CHECK(RenderAndRead(*r, heroCam, s).VisibleInstances() == 64);

    // Multi-cell scene: hide only the rear field the camera is looking at.
    const Scene wall = BuildOcclusionWallScene();
    REQUIRE(UploadScene(*r, wall, &err));
    const Camera back = MakeCamera(wall.cameraPosition, { 0.0f, -1.0f, 0.0f }, wall.zFar);
    const GpuFrameStats d = RenderAndRead(*r, back, s);
    REQUIRE(d.VisibleTriangles() > 0u);
    r->SetCellVisible(wall.rearFieldCell, false);
    const GpuFrameStats e = RenderAndRead(*r, back, s);
    std::printf("[cells] rear field visible: tris=%u inst=%u | hidden: tris=%u inst=%u cellCulled=%u\n", d.VisibleTriangles(), d.VisibleInstances(),
        e.VisibleTriangles(), e.VisibleInstances(), e.CellCulledInstances());
    CHECK(e.VisibleTriangles() == 0u);              // every instance of the hidden cell is gone on the GPU
    CHECK(e.CellCulledInstances() == 400u);         // exactly the 400 rear-field instances were rejected by the bitmask
    r->SetCellVisible(wall.rearFieldCell, true);
    const GpuFrameStats f = RenderAndRead(*r, back, s);
    CHECK(f.VisibleTriangles() == d.VisibleTriangles());
}

// ===============================================================================================
// Grand integration: winding, Skyrim transforms, external (borrowed-device) rendering
// ===============================================================================================
#include "core/Quantization.h"
#include "pipeline/DistantTextureAtlas.h"

#include <DirectXPackedVector.h>
#include <d3dcompiler.h>

#include <filesystem>

namespace
{
    XMFLOAT4X4 Store(FXMMATRIX m)
    {
        XMFLOAT4X4 f;
        XMStoreFloat4x4(&f, m);
        return f;
    }

    XMFLOAT3 Apply(const XMFLOAT4X4& m, XMFLOAT3 p)
    {
        XMFLOAT3 o;
        XMStoreFloat3(&o, XMVector3TransformCoord(XMLoadFloat3(&p), XMLoadFloat4x4(&m)));
        return o;
    }
}

// -----------------------------------------------------------------------------------------------
// 7. Winding / handedness: projection-derived front faces and Skyrim REFR rotations
// -----------------------------------------------------------------------------------------------
TEST_CASE("Grand: projection-derived winding and Skyrim REFR Euler transform", "[stage2][winding]")
{
    const XMVECTOR eye = XMVectorSet(100.0f, -500.0f, 50.0f, 0.0f);
    const XMVECTOR fwd = XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
    const XMVECTOR up = XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
    const XMFLOAT3 eyeF{ 100.0f, -500.0f, 50.0f };
    // Right-handed (non-mirrored) view of Skyrim's right-handed world: cross(b-a,c-a)-outward faces are CCW.
    const auto rh = Store(XMMatrixLookToRH(eye, fwd, up) * XMMatrixPerspectiveFovRH(1.0f, 1.6f, 10.0f, 100000.0f));
    const auto rhRev = Store(XMMatrixLookToRH(eye, fwd, up) * XMMatrixPerspectiveFovRH(1.0f, 1.6f, 100000.0f, 10.0f));
    const auto lh = Store(XMMatrixLookToLH(eye, fwd, up) * XMMatrixPerspectiveFovLH(1.0f, 1.6f, 10.0f, 100000.0f));
    CHECK(D3D11NaniteRenderer::ProjectionKeepsCounterClockwise(rh, eyeF));
    CHECK(D3D11NaniteRenderer::ProjectionKeepsCounterClockwise(rhRev, eyeF));    // Reverse-Z does not flip XY winding
    CHECK_FALSE(D3D11NaniteRenderer::ProjectionKeepsCounterClockwise(lh, eyeF)); // LH LookTo mirrors a RH world

    // RH view: east (+X) is on the right of the screen when looking north.
    const XMVECTOR east = XMVector3TransformCoord(XMVectorSet(1100.0f, 1000.0f, 50.0f, 1.0f), XMLoadFloat4x4(&rh));
    CHECK(XMVectorGetX(east) > 0.0f);

    // Water reflection (mirror about z = 0) flips the winding again.
    const auto mirror = Store(XMMatrixScaling(1.0f, 1.0f, -1.0f) * XMLoadFloat4x4(&rh));
    CHECK_FALSE(D3D11NaniteRenderer::ProjectionKeepsCounterClockwise(mirror, { eyeF.x, eyeF.y, -eyeF.z }));

    const XMFLOAT3 recovered = D3D11NaniteRenderer::EyeFromViewProj(rh);
    CHECK(std::abs(recovered.x - eyeF.x) < 0.05f);
    CHECK(std::abs(recovered.y - eyeF.y) < 0.05f);
    CHECK(std::abs(recovered.z - eyeF.z) < 0.05f);

    // Skyrim REFR: positive Z rotation turns north (+Y) to east (+X); X/Y/Z order per NiMatrix3::SetEulerAnglesXYZ.
    const float pos[3] = { 1000.0f, 2000.0f, 300.0f };
    const float rotZ[3] = { 0.0f, 0.0f, 1.5707963f };
    const auto mz = MakeSkyrimRefTransform(pos, rotZ, 2.0f);
    const XMFLOAT3 north = Apply(mz, { 0.0f, 1.0f, 0.0f });
    CHECK(std::abs(north.x - 1002.0f) < 1e-3f);
    CHECK(std::abs(north.y - 2000.0f) < 1e-3f);
    CHECK(std::abs(north.z - 300.0f) < 1e-3f);
    // Positive X rotation is clockwise about +X seen from +X: the top (+Z) tips north (+Y).
    const float rotX[3] = { 1.5707963f, 0.0f, 0.0f };
    const XMFLOAT3 top = Apply(MakeSkyrimRefTransform(pos, rotX, 1.0f), { 0.0f, 0.0f, 1.0f });
    CHECK(std::abs(top.y - (2000.0f + 1.0f)) < 1e-3f);
    CHECK(std::abs(top.z - 300.0f) < 1e-3f);
    // Composite order: Rx(-x) Ry(-y) Rz(-z) applied to column vectors (Z first).
    const float rotXZ[3] = { 0.3f, -0.7f, 1.1f };
    const XMFLOAT3 probe{ 3.0f, -2.0f, 5.0f };
    const XMMATRIX expect = XMMatrixRotationZ(-1.1f) * XMMatrixRotationY(0.7f) * XMMatrixRotationX(-0.3f) * XMMatrixTranslation(pos[0], pos[1], pos[2]);
    const XMFLOAT3 a = Apply(MakeSkyrimRefTransform(pos, rotXZ, 1.0f), probe);
    const XMFLOAT3 b = Apply(Store(expect), probe);
    CHECK(std::abs(a.x - b.x) < 1e-3f);
    CHECK(std::abs(a.y - b.y) < 1e-3f);
    CHECK(std::abs(a.z - b.z) < 1e-3f);

    CHECK(CellGridIndex(0, 0) == 128u * 256u + 128u);
    CHECK(CellGridIndex(5, -2) == 126u * 256u + 133u);
    CHECK(CellGridIndex(-128, -128) == 0u);
    CHECK(CellGridIndex(128, 0) == kInvalidCell);
}

// -----------------------------------------------------------------------------------------------
// 8. Real cooked Skyrim meshes: triangle winding agrees with the authored NIF normals
// -----------------------------------------------------------------------------------------------
TEST_CASE("Grand: real Tamriel .snan winding is cross(b-a,c-a)-outward (matches vertex normals)", "[stage2][winding][corpus]")
{
    const std::filesystem::path dir = std::filesystem::path(PROJECT_ROOT) / "out/build/stage2_pipeline/tamriel_cache/meshes";
    if (!std::filesystem::is_directory(dir)) {
        SKIP("Cooked Tamriel cache not present: " << dir.string());
    }
    std::size_t files = 0, agree = 0, disagree = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() != ".snan" || files >= 300) {
            continue;
        }
        SnanAsset asset;
        if (!LoadSnanFile(entry.path(), asset)) {
            continue;
        }
        ++files;
        for (const auto& c : asset.clusters) {
            if (c.refinedGroup >= 0) {
                continue;   // leaf geometry only: the original NIF triangles
            }
            const std::uint32_t triCount = UnpackClusterTriangleCount(c.packedCounts);
            for (std::uint32_t t = 0; t < triCount; ++t) {
                const std::uint32_t packed = asset.packedTriangles[c.triangleOffset + t];
                const SnanGpuVertex* v[3];
                for (int k = 0; k < 3; ++k) {
                    v[k] = &asset.vertices[c.vertexOffset + ((packed >> (k * 8)) & 0xFFu)];
                }
                const XMVECTOR p0 = XMLoadFloat3(reinterpret_cast<const XMFLOAT3*>(v[0]->pos));
                const XMVECTOR p1 = XMLoadFloat3(reinterpret_cast<const XMFLOAT3*>(v[1]->pos));
                const XMVECTOR p2 = XMLoadFloat3(reinterpret_cast<const XMFLOAT3*>(v[2]->pos));
                const XMVECTOR face = XMVector3Cross(XMVectorSubtract(p1, p0), XMVectorSubtract(p2, p0));
                if (XMVectorGetX(XMVector3LengthSq(face)) < 1e-8f) {
                    continue;
                }
                XMVECTOR n = XMVectorZero();
                for (int k = 0; k < 3; ++k) {
                    const auto d = DecodeOctahedralSnorm16(v[k]->octNormal);
                    n = XMVectorAdd(n, XMVectorSet(d[0], d[1], d[2], 0.0f));
                }
                const float dp = XMVectorGetX(XMVector3Dot(XMVector3Normalize(face), XMVector3Normalize(n)));
                if (dp > 0.2f) {
                    ++agree;
                } else if (dp < -0.2f) {
                    ++disagree;
                }
            }
        }
    }
    const double ratio = static_cast<double>(agree) / std::max<std::size_t>(1u, agree + disagree);
    std::printf("[winding] %zu real .snan files: %zu triangles agree / %zu disagree -> %.2f%% cross(b-a,c-a)-outward\n", files, agree,
        disagree, ratio * 100.0);
    REQUIRE(files > 50u);
    CHECK(ratio > 0.95);
}

// -----------------------------------------------------------------------------------------------
// 9. External mode: borrowed device + simulated Skyrim G-buffer, Reverse-Z composite, atlas, reflections
// -----------------------------------------------------------------------------------------------
namespace
{
    struct SimTarget
    {
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11RenderTargetView> rtv;
        ComPtr<ID3D11DepthStencilView> dsv;
        ComPtr<ID3D11ShaderResourceView> srv;
    };

    SimTarget MakeColorTarget(ID3D11Device* dev, UINT w, UINT h, DXGI_FORMAT fmt)
    {
        SimTarget t;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = w;
        d.Height = h;
        d.MipLevels = d.ArraySize = 1;
        d.Format = fmt;
        d.SampleDesc.Count = 1;
        d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &t.tex)));
        REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(t.tex.Get(), nullptr, &t.rtv)));
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(t.tex.Get(), nullptr, &t.srv)));
        return t;
    }

    // Reproduce the native pass inputs, including the truncation of the
    // winning FP16 colors and neutral auxiliary channels.
    struct SimImagePass
    {
        snan::viewer::NativeFogInput fog{};
        SimTarget inputs[4];

        SimImagePass(ID3D11Device* dev, UINT w, UINT h)
        {
            fog.constants.nearColorDistance = {0.12f, 0.15f, 0.20f, 200.f};
            fog.constants.farColorDistance = {0.55f, 0.65f, 0.75f, 1700.f};
            fog.constants.curve = {0.65f, 0.85f, 1.000042439f, 15.000636f};
            constexpr DXGI_FORMAT formats[] = {DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
                                               DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8_UNORM};
            for (int j = 0; j < 4; ++j) {
                inputs[j] = MakeColorTarget(dev, w, h, formats[j]);
                fog.views[j] = inputs[j].srv.Get();
            }
        }

        void Prepare(ID3D11DeviceContext* ctx, const std::vector<std::uint32_t>& pristine, int changed = 0)
        {
            D3D11_TEXTURE2D_DESC d{};
            inputs[0].tex->GetDesc(&d);
            REQUIRE(pristine.size() == 2ull * d.Width * d.Height);
            std::vector<std::uint32_t> packed(pristine.size() / 2);
            for (std::size_t i = 0; i < packed.size(); ++i) {
                const auto rg = pristine[2*i];
                const auto ba = pristine[2*i+1];
                packed[i] = ((rg >> 4) & 0x7ffu) | (((rg >> 20) & 0x7ffu) << 11) | (((ba >> 5) & 0x3ffu) << 22);
            }
            ctx->UpdateSubresource(inputs[0].tex.Get(), 0, nullptr, packed.data(), d.Width * 4u, 0);
            const float zero[4]{};
            const float signal[4] = {1.f, 1.f, 1.f, 1.f};
            for (int j = 1; j < 4; ++j)
                ctx->ClearRenderTargetView(inputs[j].rtv.Get(), changed == j ? signal : zero);
            if (changed == 4)
                ctx->ClearRenderTargetView(inputs[0].rtv.Get(), signal);
        }
    };

    SimTarget MakeDepthTarget(ID3D11Device* dev, UINT w, UINT h, bool floatStencil = false)
    {
        SimTarget t;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = w;
        d.Height = h;
        d.MipLevels = d.ArraySize = 1;
        d.Format = floatStencil ? DXGI_FORMAT_R32G8X24_TYPELESS : DXGI_FORMAT_R24G8_TYPELESS;
        d.SampleDesc.Count = 1;
        d.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &t.tex)));
        D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
        dd.Format = floatStencil ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : DXGI_FORMAT_D24_UNORM_S8_UINT;
        dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(t.tex.Get(), &dd, &t.dsv)));
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = floatStencil ? DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS : DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sd.Texture2D.MipLevels = 1;
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(t.tex.Get(), &sd, &t.srv)));
        return t;
    }

    UINT TexelBytesPerPixel32(DXGI_FORMAT format)
    {
        switch (format) {
        case DXGI_FORMAT_R8G8B8A8_TYPELESS:
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        case DXGI_FORMAT_R8G8B8A8_UINT:
        case DXGI_FORMAT_R8G8B8A8_SNORM:
        case DXGI_FORMAT_R8G8B8A8_SINT:
        case DXGI_FORMAT_B8G8R8A8_TYPELESS:
        case DXGI_FORMAT_B8G8R8A8_UNORM:
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        case DXGI_FORMAT_R10G10B10A2_TYPELESS:
        case DXGI_FORMAT_R10G10B10A2_UNORM:
        case DXGI_FORMAT_R10G10B10A2_UINT:
        case DXGI_FORMAT_R11G11B10_FLOAT:
        case DXGI_FORMAT_R16G16_TYPELESS:
        case DXGI_FORMAT_R16G16_FLOAT:
        case DXGI_FORMAT_R16G16_UNORM:
        case DXGI_FORMAT_R16G16_UINT:
        case DXGI_FORMAT_R16G16_SNORM:
        case DXGI_FORMAT_R16G16_SINT:
        case DXGI_FORMAT_R32_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT:
        case DXGI_FORMAT_R32_FLOAT:
        case DXGI_FORMAT_R32_UINT:
        case DXGI_FORMAT_R32_SINT:
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
            return 4u;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS:
        case DXGI_FORMAT_R16G16B16A16_FLOAT:
        case DXGI_FORMAT_R16G16B16A16_UNORM:
        case DXGI_FORMAT_R16G16B16A16_UINT:
        case DXGI_FORMAT_R16G16B16A16_SNORM:
        case DXGI_FORMAT_R16G16B16A16_SINT:
        case DXGI_FORMAT_R32G32_TYPELESS:
        case DXGI_FORMAT_R32G32_FLOAT:
        case DXGI_FORMAT_R32G32_UINT:
        case DXGI_FORMAT_R32G32_SINT:
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
            return 8u;
        case DXGI_FORMAT_R32G32B32A32_TYPELESS:
        case DXGI_FORMAT_R32G32B32A32_FLOAT:
        case DXGI_FORMAT_R32G32B32A32_UINT:
        case DXGI_FORMAT_R32G32B32A32_SINT:
            return 16u;
        default:
            FAIL("ReadTexels32: unsupported DXGI_FORMAT " << static_cast<UINT>(format));
            return 0u;
        }
    }

    std::vector<std::uint32_t> ReadTexels32(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* tex)
    {
        D3D11_TEXTURE2D_DESC d{};
        tex->GetDesc(&d);
        const UINT bpp = TexelBytesPerPixel32(d.Format);
        REQUIRE(bpp >= 4u);
        REQUIRE((bpp % 4u) == 0u);
        d.BindFlags = 0;
        d.Usage = D3D11_USAGE_STAGING;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> staging;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &staging)));
        ctx->CopyResource(staging.Get(), tex);
        D3D11_MAPPED_SUBRESOURCE m{};
        REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m)));
        const std::size_t rowBytes = static_cast<std::size_t>(d.Width) * bpp;
        const std::size_t rowWords = rowBytes / sizeof(std::uint32_t);
        if (m.RowPitch < rowBytes) {
            ctx->Unmap(staging.Get(), 0);
            FAIL("ReadTexels32: staging RowPitch (" << m.RowPitch << ") < rowBytes (" << rowBytes << ")");
        }
        std::vector<std::uint32_t> out(static_cast<std::size_t>(d.Height) * rowWords);
        for (UINT y = 0; y < d.Height; ++y) {
            std::memcpy(out.data() + static_cast<std::size_t>(y) * rowWords,
                        static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch,
                        rowBytes);
        }
        ctx->Unmap(staging.Get(), 0);
        return out;
    }

    float HalfAt(const std::vector<std::uint32_t>& rgba16, std::size_t pixel, int channel)
    {
        const std::uint32_t word = rgba16[pixel * 2u + static_cast<std::size_t>(channel / 2)];
        const auto h = static_cast<PackedVector::HALF>((channel & 1) ? (word >> 16) : (word & 0xFFFFu));
        return PackedVector::XMConvertHalfToFloat(h);
    }

    void CheckNearFog(ID3D11Device* dev, ID3D11DeviceContext* ctx, D3D11NaniteRenderer& renderer, ExternalRenderParams p)
    {
        // Odd dimensions exercise partial tiles. Alternate solid backdrop columns
        // with tiles that each contain exactly one clear native depth sample.
        constexpr UINT w = 329, h = 187, d24 = 0xffffffu;
        auto color = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        auto depth = MakeDepthTarget(dev, w, h);
        auto post = MakeDepthTarget(dev, w, h);
        p.rtWidth = w;
        p.rtHeight = h;
        p.viewport = {0, 0, float(w), float(h), 0, 1};
        p.enableHiZ = p.sceneDepthHiZ = false;
        p.repairWaterHorizon = true;
        p.mainRTV = color.rtv.Get();
        p.normalRTV = p.motionRTV = nullptr;
        p.skyrimDSV = depth.dsv.Get();
        p.skyrimDepthSRV = depth.srv.Get();
        p.postZCopyDSV = post.dsv.Get();
        p.fogNear = p.fogFar = 0.f;

        SimImagePass image(dev, w, h);
        auto& fog = image.fog;
        auto& curve = fog.constants.curve;
        const UINT soil = UINT((curve.z - curve.w / 1000.f) * d24);
        constexpr float tint[4]{0.9f, 0.1f, 0.8f, 0.375f};
        const auto skyTile = [](UINT column) { return column % 5u == 2u; };
        std::vector<UINT> old(w * h, soil | (39u << 24));
        for (UINT y = 0; y < h; y += 8)
            for (UINT x = 0; x < w; x += 8)
                if (skyTile(x / 8))
                    old[y * w + x] |= d24;
        D3D11_TEXTURE2D_DESC desc{};
        depth.tex->GetDesc(&desc);
        desc.BindFlags = 0;
        D3D11_SUBRESOURCE_DATA seed{old.data(), w * 4, 0};
        ComPtr<ID3D11Texture2D> initial;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, &seed, &initial)));

        std::vector<UINT> z;
        auto run = [&](bool active, bool packed, bool exterior) {
            ctx->ClearState();
            ctx->CopyResource(depth.tex.Get(), initial.Get());
            ctx->CopyResource(post.tex.Get(), initial.Get());
            ctx->ClearRenderTargetView(color.rtv.Get(), tint);
            p.blendNearFog = active;
            REQUIRE(renderer.RenderIntoExternalTargets(p));
            ctx->ClearState();
            const auto before = ReadTexels32(dev, ctx, depth.tex.Get());
            if (z.empty()) z = before;
            REQUIRE(z == before);
            image.Prepare(ctx, ReadTexels32(dev, ctx, color.tex.Get()));
            const float normal[4]{.5f, .5f, 0, 0};
            ctx->ClearRenderTargetView(image.inputs[2].rtv.Get(), normal);
            fog.constants.sunViewAmount = {0, 0, 1, exterior ? 1.f : 0.f};
            REQUIRE(renderer.CaptureBeforeFog(color.rtv.Get(), packed ? color.srv.Get() : nullptr));
            REQUIRE(renderer.HasFogMask() == packed);
            ctx->ClearRenderTargetView(color.rtv.Get(), tint);
            REQUIRE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &fog));
            CHECK_FALSE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &fog));
            REQUIRE(z == ReadTexels32(dev, ctx, depth.tex.Get()));
            REQUIRE(z == ReadTexels32(dev, ctx, post.tex.Get()));
            return ReadTexels32(dev, ctx, color.tex.Get());
        };
        const auto full = run(false, true, true);
        const auto mixed = run(true, true, true);
        CHECK(mixed == run(true, false, true));
        CHECK(full == run(false, true, true)); // no reuse across frames
        const auto fallback = run(false, false, false);
        CHECK(fallback == run(true, true, false));

        UINT partial = 0, nearby = 0, sky = 0, errors = 0;
        for (UINT i = 0; i < w * h; ++i) {
            const auto gap = [&](int tile) {
                return skyTile(UINT(std::clamp(tile, 0, int((w - 1) / 8)))) ? 0.f : 1.f - float(soil) / d24;
            };
            const float x = (float(i % w) + .5f) / 8.f - .5f;
            const int left = int(std::floor(x));
            const float background = curve.z - 1.f + std::lerp(gap(left), gap(left + 1), x - float(left));
            const float ratio = background / (curve.z - float(z[i] & d24) / d24);
            const float t = std::clamp(2.f * ratio - 1.f, 0.f, 1.f);
            const float native = t * t * (3.f - 2.f * t);
            if (z[i] != old[i]) {
                partial += native > .05f && native < .95f;
                nearby += native > .6f;
                sky += native == 0.f;
            }
            for (int ch = 0; ch < 3; ++ch) {
                const float expected = std::lerp(HalfAt(full, i, ch), tint[ch], native);
                errors += !(std::abs(HalfAt(mixed, i, ch) - expected) < .002f);
            }
            errors += HalfAt(mixed, i, 3) != tint[3];
        }
        CHECK(partial > 100);
        CHECK(nearby > 100);
        CHECK(sky > 100);
        CHECK(errors == 0);
    }
}

#include "TestHostShaders.inl"
namespace {
    struct TempDir
    {
        std::filesystem::path path;
        explicit TempDir(const char* name)
        {
            path = std::filesystem::temp_directory_path() / (std::string(name) + "_" + std::to_string(GetCurrentProcessId()));
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
            std::filesystem::create_directories(path);
        }
        ~TempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

}

TEST_CASE("TREE crowns shade ambient and rotated sunlight before exterior fog repair", "[stage1][gpu][foliage][external]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const UINT flags = test::MakeDevice(dev, ctx);
    constexpr UINT w = 512, h = 256;
    auto color = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto depth = MakeDepthTarget(dev.Get(), w, h);
    auto post = MakeDepthTarget(dev.Get(), w, h);
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    std::string err;
    REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));

    // Three +Z leaf cards, opaque bark, and alpha-tested non-foliage bark, shared by STAT and TREE placements.
    SnanAsset asset;
    asset.materials.emplace_back().flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    asset.materials.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided;
    auto& group = asset.groups.emplace_back();
    group.clusterCount = 16;
    group.error = 1.e20f;
    SnanGpuCluster c{};
    group.radius = c.radius = 400.f;
    c.refinedGroup = -1;
    c.packedCone = 0x7f000000u;
    c.packedMeta = PackClusterMeta(0, 0, kClusterFlagAlphaTest | kClusterFlagDoubleSided | kClusterFlagFoliage);
    c.packedCounts = PackClusterCounts(9, 126);
    c.aabbMin[0] = -288; c.aabbMax[0] = 288;
    c.aabbMin[1] = -16;  c.aabbMax[1] = 16;
    c.aabbMin[2] = -256; c.aabbMax[2] = 256;
    asset.clusters.assign(group.clusterCount, c);
    // The opaque and alpha-tested bark use the same triangle indices as the first leaf, inside the crown.
    auto& bark = asset.clusters.emplace_back(c);
    ++group.clusterCount;
    bark.vertexOffset = 9;
    bark.packedCounts = PackClusterCounts(3, 1);
    bark.packedMeta = PackClusterMeta(1, 0, 0);
    auto& atBark = asset.clusters.emplace_back(c);
    ++group.clusterCount;
    atBark.vertexOffset = 12;
    atBark.packedCounts = PackClusterCounts(3, 1);
    atBark.packedMeta = PackClusterMeta(2, 0, kClusterFlagAlphaTest | kClusterFlagDoubleSided);
    for (auto center : {XMFLOAT2{-256, 192}, XMFLOAT2{0, -128}, XMFLOAT2{256, 192}, XMFLOAT2{0, 0}, XMFLOAT2{0, 128}}) {
        for (auto offset : {XMFLOAT2{-32, -32}, XMFLOAT2{32, -32}, XMFLOAT2{0, 32}}) {
            auto& v = asset.vertices.emplace_back();
            v.pos[0] = center.x + offset.x;
            v.pos[2] = center.y + offset.y;
            v.uvHalf = PackHalf2(offset.x / 8.f, offset.y / 8.f);
            v.colorRgba8 = 0xffffffffu;
        }
    }
    for (int i = 0; i < 42; ++i)
        asset.packedTriangles.insert(asset.packedTriangles.end(), {0x020100u, 0x050403u, 0x080706u});
    // Only mip zero contains blue. At unit scale each pixel spans two texels.
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 4;
    atlas.kind = pipeline::AtlasKind::Diffuse;
    atlas.paths = {"", "textures\\leaf.dds"};
    constexpr UINT sliceBytes = (16 + 4 + 1) * 4;
    atlas.pixels.assign(2 * sliceBytes, 255);
    for (UINT i = sliceBytes + 16 * 4 + 2; i < atlas.pixels.size(); i += 4) atlas.pixels[i] = 0;
    const auto views = atlas.UploadToD3D11TextureArrays(dev.Get());
    renderer.SetDiffuseAtlas(views[0].Get());
    renderer.AddAsset(std::move(asset), std::array{1u, 0u, 0u});
    renderer.AddInstance(0, MakeInstanceTransform(-704, 0, 0, 0, 1));
    renderer.AddInstance(0, MakeInstanceTransform(0, 0, 0, 0, 1), kInvalidCell, {}, 0, true);
    renderer.AddInstance(0, MakeInstanceTransform(704, 0, 0, XM_PI, .5f), kInvalidCell, {}, 0, true);
    REQUIRE(renderer.CommitScene(&err));

    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    p.view = Store(view);
    // Keep the same four world units per pixel while varying the angle to the sun.
    const auto setCamera = [&](float zoom) {
        p.projY = zoom;
        const auto proj = XMMatrixPerspectiveFovRH(2.f * std::atan(1.f / zoom), 2.f, p.zNear, 353840.f);
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {0, -512.f * zoom, 0};
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    };
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.postZCopyDSV = post.dsv.Get();
    p.repairWaterHorizon = true;
    p.enableHiZ = false;
    p.sunDir = {.8f, 0, .6f};
    p.sunColor = {1, 0, 1}; // Red isolates direct sun, green isolates ambient.
    p.skyAmbient = p.groundAmbient = {0, .14f, 0};
    auto draw = [&] {
        const float black[4]{};
        ctx->ClearRenderTargetView(color.rtv.Get(), black);
        for (auto* target : {&depth, &post})
            ctx->ClearDepthStencilView(target->dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        return ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
    };
    // Narrow the view to isolate crown rotation from forward scattering.
    // A half turn swaps the local cards. The right edge still faces the sun.
    setCamera(4.f);
    const auto lit = draw();
    for (UINT pixel : {80 * w + 16, 160 * w + 80, 80 * w + 144}) {
        CHECK(std::abs(HalfAt(lit, pixel, 0) - .6f) < .001f);
        CHECK(std::abs(HalfAt(lit, pixel, 1) - .14f) < .001f);
    }
    const auto checkTree = [&](UINT left, UINT inner, UINT right) {
        CHECK(HalfAt(lit, right, 0) > HalfAt(lit, left, 0) + .2f);
        CHECK(HalfAt(lit, right, 0) > HalfAt(lit, inner, 0) + .3f);
        CHECK(HalfAt(lit, left, 1) > HalfAt(lit, inner, 1) + .03f);
        CHECK(std::abs(HalfAt(lit, left, 1) - HalfAt(lit, right, 1)) < .002f);
    };
    constexpr UINT core = 160 * w + 256;
    checkTree(80 * w + 192, core, 80 * w + 320);
    checkTree(104 * w + 400, 144 * w + 432, 104 * w + 464);
    CHECK(std::abs(HalfAt(lit, 80 * w + 192, 0) - HalfAt(lit, 104 * w + 400, 0)) < .005f);

    // Both placements carry the same packed crown data. Only TREE bark (opaque and alpha-tested) loses sun and sky.
    constexpr UINT statBark = 128 * w + 80, treeBark = 128 * w + 256;
    constexpr UINT statAtBark = 96 * w + 80, treeAtBark = 96 * w + 256;
    for (auto [sPix, tPix] : {std::pair{statBark, treeBark}, std::pair{statAtBark, treeAtBark}}) {
        CHECK(std::abs(HalfAt(lit, sPix, 0) - .6f) < .001f);
        CHECK(std::abs(HalfAt(lit, sPix, 1) - .14f) < .001f);
        CHECK(HalfAt(lit, tPix, 0) > .03f);
        CHECK(HalfAt(lit, tPix, 0) < HalfAt(lit, sPix, 0) * .5f);
        CHECK(HalfAt(lit, tPix, 1) > .04f);
        CHECK(HalfAt(lit, tPix, 1) < HalfAt(lit, sPix, 1) * .75f);
    }

    // Default needles blend mips 0 and 1. Finer needles reach mip 0 and STATs stay at mip 1.
    constexpr UINT rim = 80 * w + 320, stat = 80 * w + 144;
    const float mipZero = 1.f - std::log2(2.f * .55f);
    CHECK(std::abs(HalfAt(lit, rim, 2) - HalfAt(lit, rim, 0) * mipZero) < .03f);
    p.nativeDetail = true;
    const auto nearLeaves = draw();
    // Face-on coverage stays at the established mip even inside the ring.
    CHECK(HalfAt(nearLeaves, rim, 2) == HalfAt(lit, rim, 2));
    CHECK(HalfAt(nearLeaves, stat, 2) == 0.f);
    p.nativeDetail = false;
    p.finerNeedles = true;
    const auto fine = draw();
    CHECK(std::abs(HalfAt(fine, rim, 2) - HalfAt(lit, rim, 0)) < .01f);
    CHECK(HalfAt(lit, stat, 2) == 0.f);
    CHECK(HalfAt(fine, stat, 2) == 0.f);
    // Half-scale tree spans four texels. One full mip finer must match
    // the unit-scale default blend, not just clamp to mip zero.
    constexpr UINT smallRim = 104 * w + 464;
    REQUIRE(HalfAt(fine, smallRim, 0) > .2f);
    CHECK(std::abs(HalfAt(fine, smallRim, 2) / HalfAt(fine, smallRim, 0) - mipZero) < .04f);

    // In the original wide view the rotated tree lies closer to the sun direction.
    setCamera(1.f);
    p.finerNeedles = false;
    const auto wide = draw();
    CHECK(HalfAt(wide, 104 * w + 400, 0) > HalfAt(wide, 80 * w + 192, 0) + .02f);

    // No sun or distance fog. Check the bounded sky fill on a dark green leaf
    // after the native R11G11B10 truncation and the repair's neutral gain.
    p.sunColor = {};
    const auto shadow = draw();
    REQUIRE(HalfAt(shadow, core, 1) > .05f);
    CHECK(HalfAt(shadow, core, 1) + .03f < HalfAt(shadow, rim, 1));
    SimImagePass image(dev.Get(), w, h);
    image.Prepare(ctx.Get(), shadow);
    const float normal[4]{.5f, .5f, 0, 0};
    ctx->ClearRenderTargetView(image.inputs[2].rtv.Get(), normal);
    image.fog.constants.nearColorDistance.w = 600.f;
    image.fog.constants.sunViewAmount = {0, 0, 1, 1};
    REQUIRE(renderer.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
    ctx->ClearRenderTargetView(color.rtv.Get(), normal);
    REQUIRE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &image.fog));
    const auto repaired = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
    const auto bits = PackedVector::XMConvertFloatToHalf(HalfAt(shadow, core, 1));
    const float source = PackedVector::XMConvertHalfToFloat(static_cast<PackedVector::HALF>(bits & 0x7ff0u));
    const float expected = (source + .12f * image.fog.constants.farColorDistance.y * source / .7f) / 1.2f;
    CHECK(std::abs(HalfAt(repaired, core, 1) - expected) < .0002f);
    CHECK(HalfAt(repaired, core, 0) == 0.f);
    CHECK(HalfAt(repaired, core, 2) == 0.f);

    // sunColor.w != 0 disables the pre-fog IBL sky fill while keeping the neutral gain.
    {
        auto noIblFog = image.fog;
        noIblFog.constants.sunColor.w = 1.f;
        const auto s2 = draw();
        image.Prepare(ctx.Get(), s2);
        ctx->ClearRenderTargetView(image.inputs[2].rtv.Get(), normal);
        REQUIRE(renderer.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
        ctx->ClearRenderTargetView(color.rtv.Get(), normal);
        REQUIRE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &noIblFog));
        const auto noIblOut = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        CHECK(std::abs(HalfAt(noIblOut, core, 1) - source / 1.2f) < .0002f);
    }

    // Heavy/opaque ENB fog (f >= 0.96, including transition clamp=0.998 < 1.0) preserves
    // ENB's native ISSAOCompositeFog output untouched, whereas non-ENB (sunViewAmount.w == 0)
    // retains classic repair.
    {
        const float nativeEnb[4]{0.26f, 0.275f, 0.313f, 0.5f};
        auto heavyFog = image.fog;
        heavyFog.constants.nearColorDistance = {0.9f, 0.9f, 0.9f, 10.f};
        heavyFog.constants.farColorDistance = {0.99f, 0.99f, 0.99f, 100.f};
        heavyFog.constants.curve.x = 1.f;
        heavyFog.constants.curve.y = 0.998f; // Simulates a weather transition with clamp < 1.
        heavyFog.constants.sunViewAmount = {0, 0, 1, 1};
        const auto s3 = draw();
        image.Prepare(ctx.Get(), s3);
        ctx->ClearRenderTargetView(image.inputs[2].rtv.Get(), normal);
        REQUIRE(renderer.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
        ctx->ClearRenderTargetView(color.rtv.Get(), nativeEnb);
        REQUIRE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &heavyFog));
        const auto enbOut = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        for (int ch = 0; ch < 4; ++ch)
            CHECK(std::abs(HalfAt(enbOut, core, ch) - nativeEnb[ch]) < .001f);

        // Mid-fade ENB fog (f = 0.855, midpoint of smoothstep(0.75, 0.96, f) => repair = 0.5)
        // must actually alpha-blend 50/50 over nativeEnb even with default blendNearFog=false
        // and ShadowRangeHandoff=false, while leaving destination alpha unchanged.
        auto midFog = heavyFog;
        midFog.constants.curve.y = 0.855f;
        midFog.constants.sunColor.w = 1.f; // no IBL fill for exact analytical check
        const auto sMid = draw();
        image.Prepare(ctx.Get(), sMid);
        ctx->ClearRenderTargetView(image.inputs[2].rtv.Get(), normal);
        REQUIRE(renderer.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
        ctx->ClearRenderTargetView(color.rtv.Get(), nativeEnb);
        REQUIRE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &midFog));
        const auto midOut = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        const float fogRgb = std::lerp(0.9f, 0.99f, 0.855f);
        const float repairedR = std::lerp(0.f, fogRgb, 0.855f) * (5.f / 6.f);
        const float expectedMidR = 0.5f * repairedR + 0.5f * nativeEnb[0];
        CHECK(std::abs(HalfAt(midOut, core, 0) - expectedMidR) < .002f);
        CHECK(std::abs(HalfAt(midOut, core, 3) - nativeEnb[3]) < .001f);

        // Vanilla (sunViewAmount.w == 0) with clamp=0.998 still runs full repair.
        auto vanillaFog = heavyFog;
        vanillaFog.constants.sunViewAmount = {};
        const auto s4 = draw();
        image.Prepare(ctx.Get(), s4);
        REQUIRE(renderer.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
        ctx->ClearRenderTargetView(color.rtv.Get(), nativeEnb);
        REQUIRE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &vanillaFog));
        const auto vanOut = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        CHECK(HalfAt(vanOut, core, 0) > 0.75f);
        CHECK(std::abs(HalfAt(vanOut, core, 3) - nativeEnb[3]) < .001f);
    }

    // Identical green albedo at every mip. With the sun below the +Z cards and
    // no ambient, transmission must enrich green beyond the albedo's 3:1 ratio.
    for (UINT i = sliceBytes; i < atlas.pixels.size(); i += 4)
        atlas.pixels[i] = atlas.pixels[i + 2] = 85;
    const auto green = atlas.UploadToD3D11TextureArrays(dev.Get());
    renderer.SetDiffuseAtlas(green[0].Get());
    p.sunDir = {0, 0, -1};
    p.sunColor = {1, 1, 1};
    p.skyAmbient = p.groundAmbient = {};
    const auto backlit = draw();
    for (int ch = 0; ch < 3; ++ch) {
        CHECK(HalfAt(backlit, stat, ch) == 0.f);
        CHECK(HalfAt(backlit, treeAtBark, ch) == 0.f);
    }
    CHECK(HalfAt(backlit, rim, 1) > .1f);
    // Isolate the sky-fill correction on back-facing branches. The sun
    // has no green component, so transmission cannot affect this channel.
    p.sunColor = {1, 0, 0};
    p.skyAmbient = p.groundAmbient = {0, .5f, 0};
    const auto filled = draw();
    p.nativeDetail = true;
    const auto covered = draw();
    CHECK(HalfAt(covered, core, 1) < HalfAt(filled, core, 1) - .01f);
    CHECK(HalfAt(covered, stat, 1) == HalfAt(filled, stat, 1));
    // The rim triangle interpolates a small amount of cover from its
    // inner vertex. Allow <0.4% movement here, well below the core change.
    CHECK(std::abs(HalfAt(covered, rim, 1) - HalfAt(filled, rim, 1)) < .002f);
    for (int ch : {0, 2}) {
        CHECK(HalfAt(backlit, rim, ch) > 0.f);
        CHECK(HalfAt(backlit, rim, 1) > 3.5f * HalfAt(backlit, rim, ch));
    }
    // Real material pass and CS resolve. Isolate sky (green) and sun (red)
    // on identical white leaf cards at the top and inside the same crown.
    TempDir host("snan_cs_crown");
    WriteTestHostShaders(host.path / "Common");
    const auto path = host.path / "Common/SharedData.hlsli";
    std::ifstream file(path);
    std::string sourceText{std::istreambuf_iterator<char>(file), {}};
    file.close();
    const std::string dark = "float3 GetDirectionalLighting() { return 0; }";
    REQUIRE(sourceText.contains(dark));
    sourceText.replace(sourceText.find(dark), dark.size(), "float3 GetDirectionalLighting() { return float3(1,0,0); }");
    std::ofstream(path) << sourceText;
    REQUIRE(renderer.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &err));
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    const float shared[37 * 4]{.8f, 0, .6f};
    const D3D11_BUFFER_DESC desc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA data{shared, 0, 0};
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&desc, &data, &native.constants[5])));
    renderer.SetDiffuseAtlas(views[0].Get());
    p.nativeLighting = &native;
    p.sunDir = {.8f, 0, .6f};
    p.repairWaterHorizon = false;
    p.nativeDetail = false;
    setCamera(4.f);
    const auto cs = draw();
    REQUIRE(renderer.NativeLightingResolved());
    const auto sky = [&](UINT i) { return HalfAt(cs, i, 1); };
    const auto direct = [&](UINT i) { return HalfAt(cs, i, 0) - sky(i); };
    CHECK(sky(rim) > sky(core) + .1f);
    CHECK(sky(core) > .55f);
    CHECK(direct(rim) > direct(core) + .1f);
    CHECK(direct(core) > .05f);
    CHECK(std::abs(sky(stat) - sky(160 * w + 80)) < .002f);
    CHECK(std::abs(sky(statBark) - 1.f) < .002f);
    if (flags) CHECK(renderer.DrainDebugMessages().empty());
}

TEST_CASE("Directional snow respects the static's maximum projection angle", "[materials][snow]")
{
    constexpr auto slice = pipeline::kMaxAtlasSlices - 1;
    const auto bias = [](XMFLOAT2 p) { return static_cast<std::uint32_t>(p.x) & 4095u; };
    const auto unrestricted = EncodeSnowProjection({}, true, slice);
    const auto heavy = EncodeSnowProjection({}, false, slice);
    CHECK(unrestricted.y < 0.f);
    CHECK(heavy.y == -unrestricted.y);
    REQUIRE(bias(unrestricted) == 1536u);
    REQUIRE(bias(EncodeSnowProjection({}, false, slice)) == 1280u);
    for (const auto degrees : {90.f, 120.f, 180.f}) {
        const auto p = EncodeSnowProjection({}, true, slice, degrees);
        CHECK(p.x == unrestricted.x);
        CHECK(p.y == unrestricted.y);
    }
    const auto restricted = EncodeSnowProjection({}, true, slice, 55.f);
    CHECK(bias(restricted) == 1830u);
    CHECK((static_cast<std::uint32_t>(restricted.x) >> 12) == slice);
    CHECK(restricted.y == unrestricted.y);
    CHECK(bias(EncodeSnowProjection({}, true, slice, 60.f)) == 1792u);
    CHECK(bias(EncodeSnowProjection({}, false, slice, 60.f)) == 1664u);
    CHECK(bias(EncodeSnowProjection({1.f, -1.f, 1.f}, false, 0, 60.f)) == 1024u);
    CHECK(bias(EncodeSnowProjection({1.f, 1.f, 1.f}, true, 0, 45.f)) == 2304u);
    for (const auto degrees : {-1.f, 0.f, 181.f, std::numeric_limits<float>::quiet_NaN()}) {
        const auto p = EncodeSnowProjection({}, true, slice, degrees);
        CHECK(p.x == 0.f);
        CHECK(p.y == 0.f);
    }
    CHECK(EncodeSnowProjection({}, true, slice + 1, 55.f).y == 0.f);
    CHECK(EncodeSnowProjection({-1.f, 1.f, 1.f}, true, 0, 55.f).y == 0.f);
}

TEST_CASE("Two-sided normals, normal atlas and per-instance snow survive draw bucketing", "[gpu][materials][snow]")
{
    auto r = MakeRenderer(480, 320);
    // A heightfield viewed from above has only front faces. Enabling back faces cannot
    // expose additional triangles as it could on an irregular closed rock.
    Scene scene;
    scene.assets.push_back(GenerateProceduralAsset(ProceduralShape::TerrainTile, 1));
    scene.instances.push_back({0, Store(XMMatrixIdentity()), 0});
    scene.cameraPosition = { 0.f, 0.f, 6500.f };
    auto& asset = scene.assets.at(0);
    REQUIRE_FALSE(asset.materials.empty());
    for (auto& m : asset.materials) {
        m.flags = 0;
        m.normalPath = "test/rock_n.dds";
    }
    RenderSettings settings;
    settings.enableHiZ = false;
    settings.debugMode = DebugMode::Normals;
    std::string error;
    std::uint32_t lastTriangles = 0;
    const auto capture = [&] {
        const auto stats = RenderAndRead(*r, CameraFromScene(scene), settings);
        REQUIRE(stats.VisibleTriangles() > 0);
        lastTriangles = stats.VisibleTriangles();
        REQUIRE(stats.OverflowFlags() == 0);
        std::vector<std::uint32_t> pixels;
        REQUIRE(r->ReadbackColorRgba8(pixels));
        return pixels;
    };
    REQUIRE(UploadScene(*r, scene, &error));
    const auto single = capture();
    for (auto& m : asset.materials) m.flags |= kMaterialFlagDoubleSided;
    REQUIRE(UploadScene(*r, scene, &error));
    const auto twoSided = capture();
    CHECK(ImageMismatch(single, twoSided) < 0.001);

    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.kind = pipeline::AtlasKind::Normal;
    atlas.paths = { "", "textures\\test\\rock_n.dds" };
    atlas.pixels = { 128, 128, 255, 255, 225, 128, 210, 255 };
    {
        auto& m = asset.materials.front();
        const auto previous = m.flags;
        m.flags = kMaterialFlagAlphaTest | kMaterialFlagEmissive;
        ResolveNormalAtlas(scene, atlas);
        CHECK(scene.assetNormalSlices[0][0] == 1u);
        for (auto excluded : { kMaterialFlagDoubleSided, kMaterialFlagFoliage, kMaterialFlagAlphaBlend }) {
            m.flags = kMaterialFlagAlphaTest | excluded;
            ResolveNormalAtlas(scene, atlas);
            CHECK(scene.assetNormalSlices[0][0] == 0u);
        }
        m.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        ResolveNormalAtlas(scene, atlas);
        CHECK(scene.assetNormalSlices[0][0] == 1u);
        m.flags |= kMaterialFlagAlphaBlend;
        ResolveNormalAtlas(scene, atlas);
        CHECK(scene.assetNormalSlices[0][0] == 0u);
        m.flags = previous;
    }
    ResolveNormalAtlas(scene, atlas);
    REQUIRE(scene.normalMaterials == asset.materials.size());
    REQUIRE(UploadScene(*r, scene, &error));
    CHECK(ImageMismatch(twoSided, capture()) == 0.0); // no SRV
    const auto views = atlas.UploadToD3D11TextureArrays(r->Device());
    r->SetNormalAtlas(views[0].Get());
    CHECK(ImageMismatch(twoSided, capture()) > 0.01);
    r->SetMaterialDetail(false, true);
    CHECK(ImageMismatch(twoSided, capture()) == 0.0);

    settings.debugMode = DebugMode::Lit;
    const auto bare = capture();
    scene.instances[0].snow = EncodeSnowProjection({}, false, 0);
    REQUIRE(UploadScene(*r, scene, &error));
    CHECK(ImageMismatch(bare, capture()) > 0.005);
    r->SetMaterialDetail(false, false);
    CHECK(ImageMismatch(bare, capture()) == 0.0);

    // A white projected-noise texture at unit scale should eliminate snow even on flat surfaces.
    // Replacing it with black restores full coverage without changing the material or mesh.
    scene.instances[0].snow = EncodeSnowProjection({1.f, 0.25f, 50.f}, true, 1);
    REQUIRE(UploadScene(*r, scene, &error));
    r->SetMaterialDetail(false, true);
    atlas.kind = pipeline::AtlasKind::Diffuse;
    atlas.paths[1] = world::projectedNoisePath;
    atlas.pixels.assign(8, 255);
    const auto white = atlas.UploadToD3D11TextureArrays(r->Device());
    r->SetDiffuseAtlas(white[0].Get());
    CHECK(ImageMismatch(bare, capture()) == 0.0);
    atlas.pixels[4] = 0;
    const auto black = atlas.UploadToD3D11TextureArrays(r->Device());
    r->SetDiffuseAtlas(black[0].Get());
    const auto snow = capture();
    CHECK(ImageMismatch(bare, snow) > 0.005);

    r->SetMaterialDetail(false, true, 0, 0.0f);
    CHECK(ImageMismatch(bare, capture(), 0) == 0.0);
    r->SetMaterialDetail(false, true, 0, 0.35f);
    const auto dusting = capture();
    CHECK(ImageMismatch(bare, dusting) > 0.005);
    CHECK(ImageMismatch(snow, dusting) > 0.005);
    // Preserve every uncovered channel and blend between the endpoints
    // even when a brighter base texture would make the snow darker.
    REQUIRE(dusting.size() == snow.size());
    REQUIRE(dusting.size() == bare.size());
    unsigned outside = 0;
    for (std::size_t i = 0; i < snow.size(); ++i) {
        for (unsigned shift : {0u, 8u, 16u}) {
            const auto a = (bare[i] >> shift) & 255u;
            const auto b = (snow[i] >> shift) & 255u;
            const auto v = (dusting[i] >> shift) & 255u;
            outside += v + 1 < std::min(a, b) || v > std::max(a, b) + 1;
        }
    }
    CHECK(outside == 0);
    // Two materials can have the same final slope bias but different
    // amounts of snow. Keep that distinction through upload and draw.
    const auto light = scene.instances[0].snow;
    scene.instances[0].snow = EncodeSnowProjection({1.f, 0.50f, 50.f}, false, 1);
    CHECK(scene.instances[0].snow.x == light.x);
    REQUIRE(UploadScene(*r, scene, &error));
    const auto heavy = capture();
    CHECK(ImageMismatch(heavy, dusting) > 0.005);
    r->SetMaterialDetail(false, true);
    CHECK(ImageMismatch(snow, capture(), 0) == 0.0);
    scene.instances[0].snow = light;
    REQUIRE(UploadScene(*r, scene, &error));
    r->SetMaterialDetail(false, true, 0, 0.35f * 1.65f);
    CHECK(ImageMismatch(heavy, capture(), 1) == 0.0);
    r->SetMaterialDetail(false, true);
    CHECK(ImageMismatch(snow, capture(), 0) == 0.0);

    // Zero vertex alpha masks snow only when the source explicitly uses it.
    // The underlying opaque surface must remain visible in every case.
    for (auto& v : asset.vertices) v.colorRgba8 &= 0x00ffffffu;
    REQUIRE(UploadScene(*r, scene, &error));
    CHECK(ImageMismatch(snow, capture()) == 0.0);
    for (auto& m : asset.materials) m.flags |= kMaterialFlagProjectionAlpha | kMaterialFlagVertexColor;
    REQUIRE(UploadScene(*r, scene, &error));
    CHECK(ImageMismatch(bare, capture()) == 0.0);
    for (auto& v : asset.vertices) v.colorRgba8 |= 0xff000000u;
    REQUIRE(UploadScene(*r, scene, &error));
    CHECK(ImageMismatch(snow, capture()) == 0.0);

    // Compare each cut with its own bare and fully covered endpoints. Changes in
    // tessellation or lighting alone must not count as changes in the mask.
    std::vector<int> previous;
    std::uint32_t fineTriangles = 0;
    for (float threshold : {0.1f, 8.f}) {
        settings.errorThresholdPx = threshold;
        for (auto& v : asset.vertices) v.colorRgba8 |= 0xff000000u;
        REQUIRE(UploadScene(*r, scene, &error));
        const auto full = capture();
        r->SetMaterialDetail(false, false);
        const auto off = capture();
        r->SetMaterialDetail(false, true);
        // A continuous ramp in world X, including the shared vertices of coarse clusters.
        for (auto& v : asset.vertices) {
            const float t = std::clamp(0.5f + v.pos[0] / 8192.f, 0.f, 1.f);
            const auto alpha = static_cast<std::uint32_t>(std::round(t * 255.f));
            v.colorRgba8 = (v.colorRgba8 & 0xffffffu) | (alpha << 24);
        }
        REQUIRE(UploadScene(*r, scene, &error));
        const auto ramp = capture();
        REQUIRE(full.size() == 480u * 320u);
        REQUIRE(off.size() == full.size());
        REQUIRE(ramp.size() == full.size());
        const auto triangles = lastTriangles;
        if (previous.empty()) fineTriangles = triangles;
        else CHECK(triangles < fineTriangles);
        std::vector<int> mask(full.size(), -1);
        int inverted = 0;
        int bareCount = 0, blendCount = 0, covered = 0, compared = 0, changed = 0;
        for (std::size_t i = 0; i < full.size(); ++i) {
            const int a = off[i] & 255, b = full[i] & 255, c = ramp[i] & 255;
            if (std::abs(a - b) < 12) continue;
            if (std::abs(c - a) <= 2) { mask[i] = 0; ++bareCount; }
            else if (std::abs(c - b) <= 2) { mask[i] = 2; ++covered; }
            else { mask[i] = 1; ++blendCount; }
            // The right-handed, top-down camera puts east on the right.
            const auto x = i % 480;
            inverted += (x < 150 && mask[i] == 2) || (x >= 330 && mask[i] == 0);
            if (!previous.empty() && previous[i] != -1) {
                ++compared;
                changed += previous[i] != mask[i];
            }
        }
        CAPTURE(threshold, triangles, bareCount, blendCount, covered, compared, changed);
        CHECK(inverted == 0);
        CHECK(bareCount > 1000);
        CHECK(covered > 1000);
        CHECK(blendCount > 1000);
        if (!previous.empty()) {
            REQUIRE(compared > 5000);
            CHECK(100 * changed < 3 * compared);
        }
        previous = std::move(mask);
    }
}

TEST_CASE("Terrain lighting updates on a worker and hides stale masks after a time jump", "[stage2][gpu][external][terrain]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    world::TerrainHeightfield ridge{-512, -256, 5, 3, std::vector<std::uint16_t>(15, 32768)};
    for (int i : {4, 9, 14}) ridge.samples[i] = 36000;
    TerrainLighting lighting(std::move(ridge), false);
    const XMFLOAT3 east{.8f, 0, .6f}, west{-.8f, 0, .6f};
    auto waitForMask = [&](XMFLOAT3 direction) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        TerrainLighting::Binding b{};
        do {
            b = lighting.Prepare(dev.Get(), direction);
            if (b.current) break;
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < limit);
        REQUIRE(b.current != nullptr);
        CHECK(b.previous == b.current);
        CHECK(b.blend == 1.f);
        CHECK(std::abs(b.scaleBias.z - .5f) < 1e-6f);
        CHECK(std::abs(b.scaleBias.w - .5f) < 1e-6f);
        return ComPtr<ID3D11ShaderResourceView>(b.current);
    };
    const auto first = waitForMask(east);
    CHECK(lighting.Prepare(dev.Get(), east).current == first.Get());
    CHECK_FALSE(lighting.Prepare(dev.Get(), west).current);
    const auto second = waitForMask(west);
    CHECK(second.Get() != first.Get());
    CHECK_FALSE(lighting.Prepare(dev.Get(), {.8f, 0, -.6f}).current);
    CHECK_FALSE(lighting.Prepare(dev.Get(), {0, 0, 1}).current);
    CHECK_FALSE(lighting.Prepare(nullptr, east).current);
}

TEST_CASE("Prewarm requires new GPU and streaming evidence after the latest change", "[streaming][prewarm]")
{
    PrewarmProgress w;
    GeometryStreamingStats s;
    s.enabled = s.diskBacked = true;
    GpuFrameStats gpu;
    w.Begin(0);
    for (unsigned i = 0; i < 12; ++i)
        w.Observe(i, s, gpu);
    CHECK_FALSE(w.Ready());
    CHECK_FALSE(w.failed);
    gpu.valid = true;
    s.feedbackReadbacks = 2;
    // Feedback from frame 0 is valid, multiple completions in one poll count once.
    for (unsigned i = 0; i < 12; ++i)
        w.Observe(i, s, gpu);
    CHECK(w.quietBatches == 1u);
    gpu.frameIndex = s.feedbackFrame = 3;
    w.Observe(4, s, gpu);
    REQUIRE(w.quietBatches == 2u);
    s.streamedInThisFrame = 1;
    w.Observe(5, s, gpu);
    s.streamedInThisFrame = 0;
    gpu.frameIndex = s.feedbackFrame = 4;
    w.Observe(6, s, gpu);
    CHECK(w.quietBatches == 0u);
    s.diskPayloadsReady = 37; // stale read-ahead need not be used
    for (std::uint64_t i = 5; i < 5 + kQueryRingSize; ++i) {
        CHECK_FALSE(w.Ready());
        gpu.frameIndex = s.feedbackFrame = i;
        w.Observe(i + 1, s, gpu);
    }
    REQUIRE(w.Ready());
    SECTION("read failure") { s.diskReadErrors = 1; }
    SECTION("feedback dropped") { s.feedbackDropped = 1; }
    SECTION("in flight") { s.diskReadsInFlight = 1; }
    SECTION("old demand") { s.pendingRequests = 1; }
    SECTION("oversized") { s.tooLargeThisFrame = 1; }
    SECTION("blocked") { s.poolBlockedThisFrame = true; }
    SECTION("evicted") { s.evictedThisFrame = 1; }
    SECTION("overflow") { gpu.raw[kStatOverflowFlags] = 1; }
    SECTION("GPU read failed") { gpu.valid = false; w.CheckGpu(gpu); }
    SECTION("new epoch") { w.Begin(15); }
    w.Observe(16, s, gpu);
    CHECK_FALSE(w.Ready());
}

TEST_CASE("Full geometry accumulates original clusters, honors both masks and returns to adaptive",
          "[stage2][gpu][external][photo][compact-work]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    const UINT flags = test::MakeDevice(device, context);
    const auto scene = BuildSingleHeroFlyInScene();
    const auto& rock = scene.assets.front();
    UINT original = 0;
    for (const auto& c : rock.clusters)
        if (c.refinedGroup == -1) original += UnpackClusterTriangleCount(c.packedCounts);
    REQUIRE(original > 1);
    constexpr UINT w = 384, h = 192;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.visibleTriangleCapacity = original; // exactly one placement per batch
    cfg.compactWorkBuffers = GENERATE(false, true);
    CAPTURE(cfg.compactWorkBuffers);
    cfg.chunkCapacity = cfg.survivorCapacity = cfg.candidateCapacity = UINT(rock.clusters.size());
    D3D11NaniteRenderer r;
    std::string err;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto depth = MakeDepthTarget(device.Get(), w, h);
    auto normals = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    const auto& s = rock.boundingSphere;
    r.AddAsset(rock);
    r.AddInstance(0, Store(XMMatrixTranslation(-1.3f * s[3], 0, 0)), 12);
    r.AddInstance(0, Store(XMMatrixTranslation( 1.3f * s[3], 0, 0)), 13, {}, 33);
    const std::array visible{0u, 1u};
    REQUIRE(r.CommitScene(&err, visible));
    r.ReleaseSceneSourceData();
    REQUIRE(r.FullGeometryBatches() == 2u);
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0,1,0,0), XMVectorSet(0,0,1,0));
    const auto proj = XMMatrixPerspectiveFovRH(1.f, 2.f, 1.f, 353840.f);
    p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {s[0], s[1] - 6 * s[3], s[2]};
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 1;
    p.errorThresholdPx = 24;
    p.mainRTV = color.rtv.Get();
    p.normalRTV = normals.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.sceneDepthHiZ = true;
    auto draw = [&](bool full) {
        const float zero[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), zero);
        context->ClearRenderTargetView(normals.rtv.Get(), zero);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 7);
        p.fullGeometry = full;
        REQUIRE(r.RenderIntoExternalTargets(p));
        const auto stats = r.ReadbackLastFrameStats();
        REQUIRE(stats.valid);
        REQUIRE(stats.OverflowFlags() == 0);
        return stats.VisibleTriangles();
    };
    const auto adaptive = draw(false);
    REQUIRE(adaptive > 0);
    CHECK(adaptive < 2 * original);
    CHECK(draw(true) == 2 * original);
    auto both = ReadTexels32(device.Get(), context.Get(), depth.tex.Get());
    REQUIRE(r.SetConditionVisibilityMask(std::array{0u, 0u}));
    CHECK(draw(true) == original);
    auto left = ReadTexels32(device.Get(), context.Get(), depth.tex.Get());
    r.SetCellVisible(12, false);
    CHECK(draw(true) == 0);
    REQUIRE(r.SetConditionVisibilityMask(visible));
    CHECK(draw(true) == original);
    const auto right = ReadTexels32(device.Get(), context.Get(), depth.tex.Get());
    CHECK(left != both);
    CHECK(right != both);
    for (std::size_t i = 0; i < both.size(); ++i) left[i] = std::min(left[i], right[i]);
    CHECK(std::ranges::equal(left, both));
    r.SetCellVisible(12, true);
    CHECK(draw(false) == adaptive);
    CHECK_FALSE(r.RejectedMainFrame());
    r.ClearScene();
    CHECK(r.FullGeometryBatches() == 0);
    if (flags) CHECK(r.DrainDebugMessages().empty());
}

static void AddGrassAndRocks(D3D11NaniteRenderer& r)
{
    std::string err;
    const auto scene = BuildSingleHeroFlyInScene();
    const auto& rock = scene.assets.front();
    const auto& s = rock.boundingSphere;
    r.AddAsset(rock);
    // Rocks behind the grass. They are drawn in full every frame.
    constexpr float radius = 2500.f, distance = 20000.f;
    const float scale = radius / s[3];
    for (int i = -4; i <= 4; ++i)
        r.AddInstance(0, Store(XMMatrixScaling(scale, scale, scale) *
                               XMMatrixTranslation(1.6f * i * radius - scale * s[0], distance - scale * s[1], -scale * s[2])), 20 + i);
    REQUIRE(r.CommitScene(&err));
    // A row of cards facing the camera, far enough away to be reused: nothing within 6144 units is.
    SgrsGrassCache grass;
    SgrsMeshRecord mesh;
    mesh.nifPath = "meshes\\landscape\\grass\\testcard.nif";
    // Four separate blades. Small plants keep a third of theirs, and these must not count as small.
    for (std::uint32_t blade = 0; blade < 4; ++blade) {
        const float left = -100.f + 55.f * blade, right = left + 35.f;
        for (const auto [y, z] : {std::pair{left, -300.f}, {right, -300.f}, {right, 300.f}, {left, 300.f}}) {
            SgrsGrassVertex v{};
            v.pos[1] = y;
            v.pos[2] = z;
            grass.vertices.push_back(v);
        }
        for (const auto corner : {0u, 1u, 2u, 0u, 2u, 3u}) grass.indices.push_back(4 * blade + corner);
    }
    mesh.vertexCount = std::uint32_t(grass.vertices.size());
    mesh.indexCount = std::uint32_t(grass.indices.size());
    mesh.boundingRadius = std::hypot(100.f, 300.f);
    grass.meshes.push_back(mesh);
    for (int x = -2; x < 2; ++x) {
        SgrsCellRecord c;
        c.cellX = x;
        c.cellY = 1;
        c.instanceOffset = std::uint32_t(grass.instances.size());
        c.instanceCount = 8;
        for (int i = 0; i < 8; ++i) {
            SgrsGrassInstance g{};
            g.pos[0] = 4096.f * x + 512.f * i + 100.f;
            g.pos[1] = 7600.f;
            g.packed = PackGrassInstanceMeta(0, 1.5707963f, 1.f, 1.f);
            grass.instances.push_back(g);
        }
        grass.cells.push_back(c);
    }
    const std::uint32_t untextured = 0;
    REQUIRE(r.UploadGrassCache(std::move(grass), {&untextured, 1}, &err));
    r.SetDistantGrass(true, 12000.f);
}

// The atlas keeps the area of a whole sheet at every level. The strips of one mesh can still end up without any.
struct BladeView {
    unsigned emptyBelow = 0; // texture levels smaller than this are transparent
    bool lit = false;
    float distance = 10000.f;
    int plants = 16;
    bool striped = false; // green blades on a brown sheet, which plain averages mix in the small levels
    bool stacked = false; // the lower half of that sheet holds normals, here solid red
    bool pureStackedBoundary = false; // upper half pure green, lower half pure red
    bool testStackedAlpha = false; // diffuse just above cutout, normal alpha zero
    float vMin = 0.f;
    float vMax = 1.f;
    double* greenToRed = nullptr; // of what was drawn
    double* maxRedShare = nullptr; // max per-pixel R/(R+G)
    double* meanRedShare = nullptr; // mean per-pixel R/(R+G)
};
static std::size_t CountBladePixels(const BladeView& v)
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    constexpr UINT w = 400, h = 200;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    const auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto depth = MakeDepthTarget(device.Get(), w, h);
    TempDir host("snan_blades");
    WriteTestHostShaders(host.path / "Common");
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC desc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA data{shared, 0, 0};
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, &data, &native.constants[5])));

    {
        D3D11NaniteRenderer r;
        std::string error;
        REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
        pipeline::SnanTextureAtlas atlas;
        atlas.sliceSize = (v.striped || v.pureStackedBoundary) ? 256 : 64;
        atlas.kind = pipeline::AtlasKind::Diffuse;
        atlas.paths = {"", "textures\\blade.dds"};
        for (int slice = 0; slice < 2; ++slice)
            for (unsigned size = atlas.sliceSize; size; size /= 2)
                for (unsigned i = 0; i < size * size; ++i) {
                    if (v.pureStackedBoundary) {
                        const bool lowerHalf = (i / size >= std::max(size / 2, 1u));
                        if (lowerHalf) atlas.pixels.insert(atlas.pixels.end(), {255, 0, 0, std::uint8_t(v.testStackedAlpha ? 0 : 255)});
                        else atlas.pixels.insert(atlas.pixels.end(), {0, 255, 0, std::uint8_t(v.testStackedAlpha ? 160 : 255)});
                        continue;
                    }
                    if (!v.striped) {
                        atlas.pixels.insert(atlas.pixels.end(), {255, 255, 255, std::uint8_t(size < v.emptyBelow ? 0 : 255)});
                        continue;
                    }
                    if (v.stacked && i / size >= std::max(size / 2, 1u)) {
                        atlas.pixels.insert(atlas.pixels.end(), {255, 0, 0, 255});
                        continue;
                    }
                    // A quarter of each 16 texels is blade. The small levels keep their area, as in a DDS.
                    const unsigned period = size / 16, x = i % size;
                    const float blade = period >= 4 ? float(x % period < period / 4) : period == 2 ? (x % 2 ? 0.f : .5f) : .25f;
                    const auto mix = [&](float green, float brown) { return std::uint8_t(brown + (green - brown) * blade); };
                    atlas.pixels.insert(atlas.pixels.end(), {mix(60, 120), mix(160, 100), mix(40, 80), std::uint8_t(size >= 64 ? 255 * blade : 160)});
                }
        const auto views = atlas.UploadToD3D11TextureArrays(device.Get());
        r.SetDiffuseAtlas(views[0].Get());
        const auto scene = BuildSingleHeroFlyInScene();
        r.AddAsset(scene.assets.front());
        r.AddInstance(0, Store(XMMatrixTranslation(0, -50000.f, 0)), 20); // behind the camera
        REQUIRE(r.CommitScene(&error));

        SgrsGrassCache grass;
        SgrsMeshRecord mesh;
        mesh.nifPath = "meshes\\landscape\\grass\\blade.nif";
        mesh.alphaThreshold = .5f;
        if (v.stacked) mesh.flags = 4u;
        for (const auto [y, z] : {std::pair{-60.f, 0.f}, {60.f, 0.f}, {60.f, 120.f}, {-60.f, 120.f}}) {
            SgrsGrassVertex q{};
            q.pos[1] = y;
            q.pos[2] = z;
            const float vt = v.vMin + (v.vMax - v.vMin) * (z / 120.f);
            q.uvHalf = PackHalf2((y + 60.f) / 120.f, vt);
            grass.vertices.push_back(q);
        }
        grass.indices = {0, 1, 2, 0, 2, 3};
        mesh.vertexCount = 4;
        mesh.indexCount = 6;
        mesh.boundingRadius = std::hypot(60.f, 120.f);
        grass.meshes.push_back(mesh);
        SgrsCellRecord cell;
        cell.cellX = 0;
        cell.cellY = int(v.distance / 4096.f);
        cell.instanceCount = std::uint32_t(v.plants);
        for (int i = 0; i < v.plants; ++i) {
            SgrsGrassInstance g{};
            g.pos[0] = 200.f + 3840.f / v.plants * i;
            g.pos[1] = v.distance;
            g.packed = PackGrassInstanceMeta(0, 1.5707963f, 1.f, 1.f);
            grass.instances.push_back(g);
        }
        grass.cells.push_back(cell);
        const std::uint32_t slice = 1;
        REQUIRE(r.UploadGrassCache(std::move(grass), {&slice, 1}, &error));
        r.SetDistantGrass(true, 20000.f);
        r.SetGrassThinning(0.f);

        ExternalRenderParams p;
        p.rtWidth = w;
        p.rtHeight = h;
        p.viewport = {0, 0, float(w), float(h), 0, 1};
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
        const auto proj = XMMatrixPerspectiveFovRH(.5f, float(w) / h, 15.f, 353840.f);
        p.view = Store(view);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.projY = XMVectorGetY(proj.r[1]);
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {2000.f, 0, 60.f};
        p.mainRTV = color.rtv.Get();
        p.skyrimDSV = depth.dsv.Get();
        p.sunColor = {};
        p.skyAmbient = p.groundAmbient = {.6f, .6f, .6f};
        p.enableGrass = true;
        if (v.lit) {
            const bool loaded = r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
            INFO(error);
            REQUIRE(loaded);
            p.nativeLighting = &native;
        }
        const float clear[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), clear);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        REQUIRE(r.RenderIntoExternalTargets(p));
        REQUIRE(r.NativeLightingResolved() == v.lit);
        const auto pixels = ReadTexels32(device.Get(), context.Get(), color.tex.Get());
        std::size_t drawn = 0;
        double red = 0, green = 0, maxShare = 0, sumShare = 0;
        for (UINT i = 0; i < w * h; ++i) {
            const float pr = HalfAt(pixels, i, 0), pg = HalfAt(pixels, i, 1);
            if (pg <= .01f && pr <= .01f) continue;
            ++drawn;
            red += pr;
            green += pg;
            const double share = double(pr) / std::max(double(pr) + double(pg), 1e-9);
            maxShare = std::max(maxShare, share);
            sumShare += share;
        }
        if (v.greenToRed) *v.greenToRed = green / std::max(red, 1e-9);
        if (v.maxRedShare) *v.maxRedShare = maxShare;
        if (v.meanRedShare) *v.meanRedShare = drawn ? sumShare / double(drawn) : 0.0;
        return drawn;
    }
}

TEST_CASE("Distant grass keeps the color of its blades, not of the sheet around them", "[gpu][external][grass]")
{
    for (const bool lit : {false, true}) {
        CAPTURE(lit);
        double close = 0, distant = 0;
        CHECK(CountBladePixels({.lit = lit, .distance = 800.f, .plants = 32, .striped = true, .greenToRed = &close}) > 200);
        CHECK(CountBladePixels({.lit = lit, .plants = 32, .striped = true, .greenToRed = &distant}) > 200);
        CAPTURE(close, distant);
        CHECK(close > 1.7); // 1.03 for an even mix of the sheet
        CHECK(distant > .7 * close);
        // Half of the sheet is color, so the color stays green only if the samples for it stay in that half.
        double stacked = 0;
        CHECK(CountBladePixels({.lit = lit, .plants = 32, .striped = true, .stacked = true, .greenToRed = &stacked}) > 200);
        CAPTURE(stacked);
        CHECK(stacked > 1.2);
    }
}

TEST_CASE("Distant grass keeps its blades when the last levels of a texture have none", "[gpu][external][grass]")
{
    for (const bool lit : {false, true}) {
        CAPTURE(lit);
        const auto whole = CountBladePixels({.lit = lit}); // each plant is five pixels tall
        CHECK(whole > 200);
        CHECK(CountBladePixels({.emptyBelow = 16, .lit = lit}) == whole);
        CHECK(CountBladePixels({.emptyBelow = 65, .lit = lit}) == 0); // nothing left to draw at any level
    }
}

TEST_CASE("Distant grass stacked sheet fine color taps do not bleed across normal boundary", "[gpu][external][grass][stacked-boundary]")
{
    for (const bool lit : {false, true}) {
        for (const auto [label, v0, v1] : {
                 std::tuple{"full", 0.f, 1.f},
                 std::tuple{"top-seam", 0.96f, 1.0f},
                 std::tuple{"bottom-wrap", 0.0f, 0.04f},
             }) {
            double maxRed = 0, meanRed = 0;
            const auto px = CountBladePixels({
                .lit = lit,
                .plants = 32,
                .stacked = true,
                .pureStackedBoundary = true,
                .vMin = v0,
                .vMax = v1,
                .maxRedShare = &maxRed,
                .meanRedShare = &meanRed,
            });
            INFO("lit=" << lit << " band=" << label << " px=" << px << " meanRed=" << meanRed << " maxRed=" << maxRed);
            CHECK(px > 200);
            // Base 16-texel fallback weight is 0.02 / 4.02 (~0.005); any bleed > 0.015 comes from the 4 fine 64-texel taps.
            CHECK(maxRed < 0.015);
        }
    }
}

TEST_CASE("Stacked grass keeps diffuse alpha at both ends of the sheet", "[gpu][external][grass][stacked-boundary]")
{
    for (const bool lit : {false, true}) {
        const auto whole = CountBladePixels({.lit = lit});
        REQUIRE(whole > 200);
        for (const float v : {0.f, 1.f}) {
            CAPTURE(lit, v);
            // U selects a coarse mip. V sits at the seam, so only the base sample's
            // alpha can remove these blades even when all four color taps are clean.
            CHECK(CountBladePixels({.lit = lit, .stacked = true, .pureStackedBoundary = true,
                                    .testStackedAlpha = true, .vMin = v, .vMax = v}) == whole);
        }
    }
}

TEST_CASE("Reused grass matches a full draw of a still view and follows visible changes at once", "[gpu][external][grass][reuse]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    const UINT flags = test::MakeDevice(device, context);
    constexpr UINT w = 961, h = 301;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.reuseGrass = true;
    D3D11NaniteRenderer r;
    std::string err;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    AddGrassAndRocks(r);
    const auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto normals = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    const auto depth = MakeDepthTarget(device.Get(), w, h);
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0,1,0,0), XMVectorSet(0,0,1,0));
    const auto proj = XMMatrixPerspectiveFovRH(.5f, float(w) / h, 15.f, 353840.f);
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 15;
    p.errorThresholdPx = 2;
    p.mainRTV = color.rtv.Get();
    p.normalRTV = normals.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.sceneDepthHiZ = true;
    std::uint32_t triangles{};
    const auto draw = [&](bool reuse) {
        const float zero[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), zero);
        context->ClearRenderTargetView(normals.rtv.Get(), zero);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 7);
        p.reuseGrass = reuse;
        ++p.mainFrameNumber;
        REQUIRE(r.RenderIntoExternalTargets(p));
        const auto stats = r.ReadbackLastFrameStats();
        REQUIRE(stats.valid);
        REQUIRE(stats.OverflowFlags() == 0);
        triangles = stats.VisibleTriangles();
        const auto g = r.ReadbackGrassStats();
        REQUIRE(g.valid);
        return g.Visible();
    };
    struct Picture { std::vector<std::uint32_t> depth, normals; bool operator==(const Picture&) const = default; };
    const auto read = [&] {
        return Picture{ReadTexels32(device.Get(), context.Get(), depth.tex.Get()),
                       ReadTexels32(device.Get(), context.Get(), normals.tex.Get())};
    };
    draw(false);
    const auto full = draw(false);
    const auto allTriangles = triangles;
    CHECK(full > 20);
    const auto reference = read();
    REQUIRE(std::ranges::any_of(reference.normals, [](auto v){ return v != 0; }));
    CHECK(r.ReuseCounts().first == 0);

    std::uint32_t least = UINT_MAX;
    for (int i = 0; i < 27; ++i) {
        least = std::min(least, draw(true));
        CHECK(triangles == allTriangles);
        CHECK(read() == reference);
    }
    CHECK(least < full / 3);
    CHECK(r.ReuseCounts() == std::pair<std::uint64_t, std::uint64_t>{27, 1});

    // A cell that is handed to the game takes its grass out of every section in the same frame.
    const auto cell = CellGridIndex(0, 1);
    r.SetCellVisible(cell, false);
    draw(true);
    const auto hidden = read();
    CHECK(hidden != reference);
    CHECK(r.ReuseCounts().second == 2);
    draw(false);
    CHECK(read() == hidden);
    r.SetCellVisible(cell, true);
    draw(true);
    CHECK(read() == reference);

    // A slow turn keeps using older grass. Holding still afterwards gives the exact picture again.
    const auto before = r.ReuseCounts().second;
    const auto turn = [&](float angle) {
        const auto rotated = XMMatrixRotationZ(angle) * view;
        p.prevViewProj = p.prevViewProjUnjittered = p.viewProj;
        p.view = Store(rotated);
        p.viewProj = p.viewProjUnjittered = Store(rotated * proj);
    };
    for (int i = 1; i <= 24; ++i) {
        turn(.004f * float(i <= 12 ? i : 24 - i));
        draw(true);
    }
    CHECK(r.ReuseCounts().second == before);
    for (int i = 0; i < 9; ++i) draw(true);
    CHECK(read() == reference);

    // A jump and a pause both start over.
    p.posAdjust.x += 1024.f;
    p.cameraWorldPos = p.prevPosAdjust = p.posAdjust;
    draw(true);
    const auto moved = read();
    CHECK(r.ReuseCounts().second == before + 1);
    draw(false);
    CHECK(read() == moved);
    p.mainFrameNumber += 100;
    draw(true);
    CHECK(r.ReuseCounts().second == before + 2);
    CHECK_FALSE(r.RejectedMainFrame());
    if (flags) CHECK(r.DrainDebugMessages().empty());
}

TEST_CASE("Rocks below an elevated creek stay out of the pre-water depth copy", "[stage1][gpu][external][water]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    constexpr UINT W = 640, H = 360;
    constexpr UINT kClear = 0x00ffffffu;
    const auto color = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto normal = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM);
    const auto motion = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16_FLOAT);
    const auto copyColor = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto depth = MakeDepthTarget(dev.Get(), W, H);
    const auto copyZ = MakeDepthTarget(dev.Get(), W, H);
    const auto postZ = MakeDepthTarget(dev.Get(), W, H);

    // The game's own surfaces: camera-relative quads with its depth range.
    struct Quad { XMFLOAT4X4 viewProj; XMFLOAT4 corners[4]; };
    const char* source = R"(
        cbuffer Quad : register(b0) { row_major float4x4 ViewProj; float4 Corners[4]; };
        float4 VS(uint id : SV_VertexID) : SV_Position { return mul(float4(Corners[id].xyz, 1), ViewProj); }
        float4 PS() : SV_Target { return float4(0.1, 0.3, 0.6, 1); })";
    ComPtr<ID3DBlob> vsCode, psCode;
    REQUIRE(SUCCEEDED(D3DCompile(source, std::strlen(source), nullptr, nullptr, nullptr, "VS", "vs_5_0", 0, 0, &vsCode, nullptr)));
    REQUIRE(SUCCEEDED(D3DCompile(source, std::strlen(source), nullptr, nullptr, nullptr, "PS", "ps_5_0", 0, 0, &psCode, nullptr)));
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vsCode->GetBufferPointer(), vsCode->GetBufferSize(), nullptr, &vs)));
    REQUIRE(SUCCEEDED(dev->CreatePixelShader(psCode->GetBufferPointer(), psCode->GetBufferSize(), nullptr, &ps)));
    const CD3D11_BUFFER_DESC quadDesc(sizeof(Quad), D3D11_BIND_CONSTANT_BUFFER);
    ComPtr<ID3D11Buffer> quadBuffer;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&quadDesc, nullptr, &quadBuffer)));
    CD3D11_RASTERIZER_DESC rasterDesc{D3D11_DEFAULT};
    rasterDesc.CullMode = D3D11_CULL_NONE;
    ComPtr<ID3D11RasterizerState> raster;
    REQUIRE(SUCCEEDED(dev->CreateRasterizerState(&rasterDesc, &raster)));

    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = W;
    cfg.height = H;
    std::string err;
    REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));

    // Whiterun's creek is at -4700 around cell (6,-4) and at -4500 behind a step at x = 8. The sea is far below.
    constexpr float kSea = -14000.f, kDry = std::numeric_limits<float>::lowest();
    constexpr int kFirstX = 4, kLastX = 10, kFirstY = -4, kLastY = 2;
    const auto creek = [](int x) { return x < 8 ? -4700.f : -4500.f; };
    std::vector<float> table(std::size_t(kCellGridSide) * kCellGridSide, kDry);
    // In every second cell the rock stays below the surface. In the others its top sticks out.
    const auto& rock = GetCachedProceduralAsset(ProceduralShape::HeroRock, 1u);
    r.ClearScene();
    r.AddAsset(rock);
    for (int y = kFirstY; y <= kLastY; ++y)
        for (int x = kFirstX; x <= kLastX; ++x) {
            const float scale = y == kFirstY ? 1.5f : 4.f;
            const float top = (x + y) % 2 ? .4f * rock.aabbMax[2] * scale : -45.f;
            r.AddInstance(0, MakeInstanceTransform(x * 4096.f + 2048, y * 4096.f + 2048, creek(x) + top - rock.aabbMax[2] * scale,
                                                   float(x * 3 + y), scale), CellGridIndex(x, y));
            table[CellGridIndex(x, y)] = creek(x);
        }
    // A wall on the bank with a glow window just in front of it.
    const XMFLOAT3 wall{5 * 4096.f + 3300, -4 * 4096.f + 1500, -3900.f};
    r.AddInstance(0, MakeInstanceTransform(wall.x, wall.y, wall.z, 0.f, 1.5f), CellGridIndex(5, -4));
    REQUIRE(r.CommitScene(&err));

    CHECK_FALSE(r.SetCellWater(std::span(table).first(100)));
    CHECK_FALSE(r.CellWaterReady());

    struct Images { std::vector<std::uint32_t> main, copy, post, color, copyColor; };
    const auto read = [&](const SimTarget& target, UINT mask) {
        auto pixels = ReadTexels32(dev.Get(), ctx.Get(), target.tex.Get());
        for (auto& p : pixels) p &= mask;
        return pixels;
    };
    const auto proj = XMMatrixPerspectiveFovRH(.9f, float(W) / H, 15.f, 353840.f);
    std::size_t blue = 0, visible = 0, window = 0;
    struct View { XMFLOAT3 eye, target; float jitter, scale; bool ties; bool edge = false; };
    // Row 213 hits the first wet cell one unit inside its edge. At 10k units
    // a few codes of raster depth error place the reconstructed sample in the
    // dry cell in front, even though the ray intersects the known water quad.
    const float edgeZ = creek(6) + 10001.f * 33.5f / (H / 2.f * XMVectorGetY(proj.r[1]));
    // The far view uses the normal rasterizer throughout, including the height step at x=8.
    const float farZ = creek(6) + 20001.4f * 33.5f / (H / 2.f * XMVectorGetY(proj.r[1]));
    // Model a five-code projection error on the near water tiles only.
    ComPtr<ID3D11RasterizerState> edgeRaster;
    rasterDesc.DepthBias = -5;
    REQUIRE(SUCCEEDED(dev->CreateRasterizerState(&rasterDesc, &edgeRaster)));
    for (const auto& v : {View{{26000, -24500, -2900}, {27500, -13000, -4700}, 0.f, 1.f, true},
                          View{{22000, -26000, -1200}, {27000, -10000, -4700}, .62f, 1.f, false},
                          View{{26000, -26384, edgeZ}, {26000, -16384, edgeZ}, 0.f, 1.f, false, true},
                          View{{26000, -36384, farZ}, {26000, -16384, farZ}, 0.f, 1.f, false},
                          View{{35000, -25500, -3300}, {27000, -11000, -4650}, -.41f, .73f, true}}) {
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVector3Normalize(XMLoadFloat3(&v.target) - XMLoadFloat3(&v.eye)),
                                           XMVectorSet(0, 0, 1, 0));
        auto jittered = Store(proj);
        jittered._31 += v.jitter / W;
        jittered._32 += v.jitter / H;
        ExternalRenderParams p;
        p.view = Store(view);
        p.viewProj = Store(view * XMLoadFloat4x4(&jittered));
        p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = v.eye;
        p.projY = XMVectorGetY(proj.r[1]);
        p.zNear = 15.f;
        p.zFar = 1000000.f;
        p.errorThresholdPx = 1.f;
        p.viewport = {0, 0, float(W), float(H), 0, 1};
        p.rtWidth = W;
        p.rtHeight = H;
        p.distantRenderScale = v.scale;
        p.mainRTV = color.rtv.Get();
        p.normalRTV = normal.rtv.Get();
        p.motionRTV = motion.rtv.Get();
        p.skyrimDSV = depth.dsv.Get();
        p.skyrimDepthSRV = depth.srv.Get();
        p.mainColorSRV = color.srv.Get();
        p.mainCopyRTV = copyColor.rtv.Get();
        p.mainCopyDSV = copyZ.dsv.Get();
        p.postZCopyDSV = postZ.dsv.Get();
        p.repairWaterHorizon = true;
        p.preserveNativeDepthTies = v.ties;
        p.lodWaterHeight = kSea;

        // Both copies predate the game's water. It wins the main depth buffer before we draw.
        const auto native = [&](bool withWindow) {
            ctx->ClearState();
            const float sky[4]{.5f, .6f, .7f, 1.f};
            for (const auto* target : {&color, &copyColor, &normal, &motion}) ctx->ClearRenderTargetView(target->rtv.Get(), sky);
            for (const auto* target : {&depth, &copyZ, &postZ})
                ctx->ClearDepthStencilView(target->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 39);
            ctx->OMSetRenderTargets(1, color.rtv.GetAddressOf(), depth.dsv.Get());
            ctx->RSSetViewports(1, &p.viewport);
            ctx->RSSetState(raster.Get());
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx->VSSetShader(vs.Get(), nullptr, 0);
            ctx->PSSetShader(ps.Get(), nullptr, 0);
            ctx->VSSetConstantBuffers(0, 1, quadBuffer.GetAddressOf());
            const auto draw = [&](XMFLOAT3 a, XMFLOAT3 b, XMFLOAT3 c, XMFLOAT3 d) {
                Quad quad{p.viewProj, {}};
                int i = 0;
                for (const auto& corner : {a, b, c, d})
                    quad.corners[i++] = {corner.x - v.eye.x, corner.y - v.eye.y, corner.z - v.eye.z, 1};
                ctx->UpdateSubresource(quadBuffer.Get(), 0, nullptr, &quad, 0, 0);
                ctx->Draw(4, 0);
            };
            for (int y = kFirstY; y <= kLastY; ++y)
                for (int x = kFirstX; x <= kLastX; ++x) {
                    const float x0 = x * 4096.f, y0 = y * 4096.f, z = creek(x);
                    if (v.edge) ctx->RSSetState(y == kFirstY && x < 8 ? edgeRaster.Get() : raster.Get());
                    draw({x0, y0, z}, {x0 + 4096, y0, z}, {x0, y0 + 4096, z}, {x0 + 4096, y0 + 4096, z});
                }
            if (withWindow) {
                const float front = wall.y - 330;
                draw({wall.x - 120, front, wall.z - 90}, {wall.x + 120, front, wall.z - 90},
                     {wall.x - 120, front, wall.z + 90}, {wall.x + 120, front, wall.z + 90});
            }
            ctx->ClearState();
        };
        native(false);
        const auto water = read(depth, kClear);
        native(true);
        const auto game = read(depth, kClear);
        const auto render = [&](std::span<const float> heights) {
            REQUIRE(r.SetCellWater(heights));
            CHECK(r.CellWaterReady() == !heights.empty());
            native(true);
            REQUIRE(r.RenderIntoExternalTargets(p));
            ctx->ClearState();
            return Images{read(depth, kClear), read(copyZ, kClear), read(postZ, kClear), read(color, ~0u), read(copyColor, ~0u)};
        };
        const auto before = render({});
        const auto after = render(table);

        // Only the pre-water depth copy may change.
        CHECK(after.main == before.main);
        CHECK(after.copy == before.copy);
        CHECK(after.color == before.color);
        CHECK(after.copyColor == before.copyColor);
        std::size_t left = 0, lost = 0, edgeSamples = 0;
        for (std::size_t i = 0; i < game.size(); ++i) {
            if (after.main[i] < game[i]) { // our surface is in front, above the water
                ++visible;
                lost += after.post[i] != after.main[i];
            } else if (game[i] < water[i]) { // the window
                window += after.post[i] != kClear;
                lost += after.post[i] != before.post[i];
            } else if (water[i] != kClear) {
                blue += before.post[i] != kClear;
                edgeSamples += i / W == 213 && before.post[i] != kClear && before.post[i] != game[i];
                left += after.post[i] != kClear && after.post[i] != game[i]; // equal is the rock's own waterline
            } else {
                lost += after.post[i] != before.post[i];
            }
        }
        CAPTURE(v.eye.x, v.eye.y, v.jitter, v.scale, v.edge, edgeSamples, blue, visible, window);
        if (v.edge) {
            CHECK(edgeSamples > 100);
            // A plane just above the river also matches within eight codes,
            // but intersects the ray outside the wet cell. Keep the overlay.
            auto outside = table;
            for (int x = kFirstX; x < 8; ++x) outside[CellGridIndex(x, kFirstY)] += .2f;
            const auto control = render(outside);
            CHECK(std::equal(before.post.begin() + 213 * W, before.post.begin() + 214 * W,
                             control.post.begin() + 213 * W));
        }
        CHECK(left == 0);
        CHECK(lost == 0);

        // Heights that do not match the visible water change nothing: dry cells, another level, or above the eye.
        for (const float other : {kDry, -5000.f, v.eye.z + 200.f}) {
            CAPTURE(other);
            CHECK(render(std::vector<float>(table.size(), other)).post == before.post);
        }
        // Without the option the water copies are not repaired at all, so the table has no effect either.
        p.repairWaterHorizon = false;
        CHECK(render(table).post == render({}).post);
    }
    std::printf("[water] %zu submerged, %zu visible, %zu window pixels\n", blue, visible, window);
    CHECK(blue > 3000);
    CHECK(visible > 3000);
    CHECK(window > 100);
    REQUIRE(r.SetCellWater(table));
    r.ClearScene();
    CHECK_FALSE(r.CellWaterReady());
}

TEST_CASE("Grand: InitializeExternal + RenderIntoExternalTargets composite into simulated Skyrim targets", "[stage2][gpu][external]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const UINT flags = test::MakeDevice(dev, ctx);
    const bool debugLayer = flags != 0;
    std::printf("[external] borrowed device, debug layer %s\n", debugLayer ? "ON" : "OFF");

    constexpr UINT W = 640, H = 360;
    SimTarget color = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
    SimTarget normal = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM);
    SimTarget motion = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16_FLOAT);
    SimTarget depth = MakeDepthTarget(dev.Get(), W, H);

    // Simulated Skyrim foreground: a red near-field occluder covering the left half at standard-Z depth 0.2.
    const char* occluderSrc = R"(
        float4 VS(uint id : SV_VertexID) : SV_Position { float2 uv = float2((id << 1) & 2, id & 2); return float4(uv * float2(2, -2) + float2(-1, 1), 0.2, 1); }
        float4 PS(float4 p : SV_Position) : SV_Target { return float4(1, 0, 0, 1); })";
    ComPtr<ID3DBlob> vsBlob, psBlob;
    REQUIRE(SUCCEEDED(D3DCompile(occluderSrc, std::strlen(occluderSrc), nullptr, nullptr, nullptr, "VS", "vs_5_0", 0, 0, &vsBlob, nullptr)));
    REQUIRE(SUCCEEDED(D3DCompile(occluderSrc, std::strlen(occluderSrc), nullptr, nullptr, nullptr, "PS", "ps_5_0", 0, 0, &psBlob, nullptr)));
    ComPtr<ID3D11VertexShader> occVs;
    ComPtr<ID3D11PixelShader> occPs;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &occVs)));
    REQUIRE(SUCCEEDED(dev->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &occPs)));
    D3D11_DEPTH_STENCIL_DESC dsd{};
    dsd.DepthEnable = TRUE;
    dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dsd.DepthFunc = D3D11_COMPARISON_LESS;
    ComPtr<ID3D11DepthStencilState> occDs;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&dsd, &occDs)));
    const float sky[4] = { 0.1f, 0.2f, 0.9f, 1.0f };
    auto prepareSkyrimFrame = [&] {
        // A preceding reflection can leave the opposite front-face winding bound.
        ctx->ClearState();
        const float zero[4] = {};
        ctx->ClearRenderTargetView(color.rtv.Get(), sky);
        ctx->ClearRenderTargetView(normal.rtv.Get(), zero);
        ctx->ClearRenderTargetView(motion.rtv.Get(), zero);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);
        ctx->OMSetRenderTargets(1, color.rtv.GetAddressOf(), depth.dsv.Get());
        ctx->OMSetDepthStencilState(occDs.Get(), 0);
        const D3D11_VIEWPORT left{ 0.0f, 0.0f, W / 2.0f, static_cast<float>(H), 0.0f, 1.0f };
        ctx->RSSetViewports(1, &left);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->IASetInputLayout(nullptr);
        ctx->VSSetShader(occVs.Get(), nullptr, 0);
        ctx->PSSetShader(occPs.Get(), nullptr, 0);
        ctx->Draw(3, 0);
        ctx->ClearState();   // the hook layer hands the backend a clean pipeline
    };

    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = 64;     // deliberately wrong: RenderIntoExternalTargets must auto-resize to rtWidth x rtHeight
    cfg.height = 64;
    cfg.visibleTriangleCapacity = 2u << 20;
    std::string err;
    REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    REQUIRE(r.IsExternal());

    // Only the selected slice is green. Exercise both sides of the array boundary.
    std::uint32_t greenSlice = 1;
    SECTION("Single array") {}
    SECTION("Last primary slice") { greenSlice = snan::pipeline::kAtlasBankSize - 1; }
    SECTION("First overflow slice") { greenSlice = snan::pipeline::kAtlasBankSize; }
    SECTION("Last overflow slice") { greenSlice = snan::pipeline::kMaxAtlasSlices - 1; }
    const Scene hero = BuildSingleHeroFlyInScene();
    r.ClearScene();
    const SnanAsset& rock = hero.assets[0];
    const std::vector<std::uint32_t> slices(std::max<std::size_t>(rock.materials.size(), 1u), greenSlice);
    r.AddAsset(rock, slices);
    r.AddInstance(0, hero.instances[0].world, CellGridIndex(0, 0));
    REQUIRE(r.CommitScene(&err));

    snan::pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 4;
    atlas.kind = snan::pipeline::AtlasKind::Diffuse;
    atlas.paths.resize(greenSlice + 1u);
    atlas.paths.back() = "textures\\test\\green.dds";
    const std::size_t sliceBytes = (16u + 4u + 1u) * 4u;
    atlas.pixels.assign(sliceBytes * atlas.paths.size(), 255u);
    for (std::size_t i = sliceBytes * greenSlice; i < atlas.pixels.size(); i += 4) {
        atlas.pixels[i + 0] = 0u;
        atlas.pixels[i + 2] = 0u;
    }
    const auto views = atlas.UploadToD3D11TextureArrays(dev.Get());
    CHECK((views[1].Get() != nullptr) == (greenSlice >= snan::pipeline::kAtlasBankSize));
    r.SetDiffuseAtlas(views[0].Get(), views[1].Get());

    // Skyrim-like camera: standard-Z, camera-relative matrices (posAdjust = eye), TAA jitter, moving camera.
    const float aspect = static_cast<float>(W) / H;
    const XMMATRIX proj = XMMatrixPerspectiveFovRH(1.0471976f, aspect, 15.0f, 353840.0f);
    auto makeFrame = [&](XMFLOAT3 eyePos, XMFLOAT3 prevEye, float jitter) {
        ExternalRenderParams p;
        const XMVECTOR target = XMVectorSet(0.0f, 0.0f, 0.0f, 0.0f);
        auto viewAt = [&](XMFLOAT3 e) {
            const XMVECTOR ev = XMLoadFloat3(&e);
            const XMVECTOR f = XMVector3Normalize(XMVectorSubtract(target, ev));
            return XMMatrixLookToRH(XMVectorZero(), f, XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f));   // camera-relative
        };
        XMFLOAT4X4 projJ;
        XMStoreFloat4x4(&projJ, proj);
        projJ._31 += jitter / W;
        projJ._32 += jitter / H;
        p.viewProj = Store(viewAt(eyePos) * XMLoadFloat4x4(&projJ));
        p.viewProjUnjittered = Store(viewAt(eyePos) * proj);
        p.prevViewProj = Store(viewAt(prevEye) * proj);
        p.prevViewProjUnjittered = p.prevViewProj;
        p.view = Store(viewAt(eyePos));
        p.cameraWorldPos = eyePos;
        p.posAdjust = eyePos;
        p.prevPosAdjust = prevEye;
        p.projY = XMVectorGetY(proj.r[1]);
        p.zNear = 15.0f;
        p.zFar = 1000000.0f;
        p.mainRTV = color.rtv.Get();
        p.normalRTV = normal.rtv.Get();
        p.motionRTV = motion.rtv.Get();
        p.skyrimDSV = depth.dsv.Get();
        p.skyrimDepthSRV = depth.srv.Get();
        p.sceneDepthHiZ = true;
        p.viewport = { 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f };
        p.rtWidth = W;
        p.rtHeight = H;
        p.sunDir = { 0.3f, -0.4f, 0.85f };
        p.sunColor = { 1.0f, 1.0f, 1.0f };
        p.skyAmbient = { 0.4f, 0.4f, 0.4f };
        p.groundAmbient = { 0.2f, 0.2f, 0.2f };
        p.fogNearColor = { 0.5f, 0.5f, 0.6f };
        p.fogFarColor = { 0.6f, 0.6f, 0.7f };
        p.fogNear = 50000.0f;
        p.fogFar = 300000.0f;
        p.fogPower = 1.0f;
        p.fogClamp = 1.0f;
        p.errorThresholdPx = 1.0f;
        return p;
    };

    std::vector<std::uint32_t> cellWords(kCellMaskWords, 0xFFFFFFFFu);
    ExternalRenderParams params;
    if (greenSlice == 1) {
        const XMFLOAT3 eye{ 0, -900, 150 };
        params = makeFrame(eye, eye, 0);
        params.cellVisibleBitmask = cellWords;
        prepareSkyrimFrame();
        // With no history, the current native DSV can reject the whole
        // instance before drawing a single triangle. A different DSV's
        // read view is never a valid seed, even with identical dimensions.
        auto foreign = MakeDepthTarget(dev.Get(), W, H);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, .2f, 0);
        ctx->ClearDepthStencilView(foreign.dsv.Get(), D3D11_CLEAR_DEPTH, .2f, 0);
        REQUIRE(r.RenderIntoExternalTargets(params));
        const auto seeded = r.ReadbackLastFrameStats();
        REQUIRE(seeded.valid);
        CHECK(seeded.HiZCulledInstances() == 1u);
        CHECK(seeded.VisibleTriangles() == 0u);
        r.InvalidateHiZHistory();
        params.skyrimDepthSRV = foreign.srv.Get();
        REQUIRE(r.RenderIntoExternalTargets(params));
        CHECK(r.ReadbackLastFrameStats().VisibleTriangles() > 0u);
        params.skyrimDepthSRV = depth.srv.Get();
        // Keep the fully occluding depth for the private pass. It includes
        // native objects about to disappear and must not block requests.
        auto colorCopy = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
        auto depthCopy = MakeDepthTarget(dev.Get(), W, H);
        auto post = MakeDepthTarget(dev.Get(), W, H);
        auto reflection = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
        auto reflDepth = MakeDepthTarget(dev.Get(), W, H);
        params.mainCopyRTV = colorCopy.rtv.Get();
        params.mainCopyDSV = depthCopy.dsv.Get();
        params.postZCopyDSV = post.dsv.Get();
        params.passRTV = reflection.rtv.Get();
        params.passDSV = reflDepth.dsv.Get();
        params.repairWaterHorizon = true;
        for (auto* t : { &colorCopy, &reflection })
            ctx->ClearRenderTargetView(t->rtv.Get(), sky);
        for (auto* t : { &depthCopy, &post, &reflDepth })
            ctx->ClearDepthStencilView(t->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, .99f, 63);
        std::array targets{ &color, &normal, &motion, &depth, &colorCopy, &depthCopy, &post, &reflection, &reflDepth };
        auto snapshot = [&](SimTarget* t) { return ReadTexels32(dev.Get(), ctx.Get(), t->tex.Get()); };
        std::vector<std::vector<std::uint32_t>> initial;
        for (auto* t : targets)
            initial.push_back(snapshot(t));
        params.isWaterReflection = true;
        const auto start = r.NextFrameIndex();
        CHECK_FALSE(r.PrewarmExternalView(params));
        CHECK(r.NextFrameIndex() == start);
        params.isWaterReflection = false;
        for (unsigned j = 0; j < 16 && !r.PrewarmReady(); ++j) {
            REQUIRE(r.PrewarmExternalView(params));
            const auto stat = r.ReadbackLastFrameStats();
            REQUIRE(stat.valid);
            CHECK(stat.VisibleTriangles() > 0);
            CHECK_FALSE(r.HasFogMask());
        }
        REQUIRE(r.PrewarmReady());
        CHECK(r.NextFrameIndex() >= start + kQueryRingSize + 1);
        for (std::size_t i = 0; i < targets.size(); ++i) {
            CAPTURE(i);
            CHECK((snapshot(targets[i]) == initial[i]));
        }
        params.skyrimDSV = nullptr;
        CHECK_FALSE(r.PrewarmExternalView(params));
        CHECK_FALSE(r.PrewarmReady());
        r.ResetPrewarm();
    }
    for (int frame = 0; frame < 4; ++frame) {
        const XMFLOAT3 eyeNow{ 40.0f * frame, -900.0f, 150.0f };
        const XMFLOAT3 eyePrev{ 40.0f * (frame - 1), -900.0f, 150.0f };
        params = makeFrame(eyeNow, eyePrev, (frame & 1) ? 0.5f : -0.5f);
        params.cellVisibleBitmask = cellWords;
        prepareSkyrimFrame();
        REQUIRE(r.RenderIntoExternalTargets(params));
    }
    CHECK(r.Width() == W);
    CHECK(r.Height() == H);
    const GpuFrameStats st = r.ReadbackLastFrameStats();
    REQUIRE(st.valid);
    CHECK(st.VisibleTriangles() > 0u);
    CHECK(st.OverflowFlags() == 0u);
    CHECK(r.LastFrontCounterClockwise());   // RH Skyrim-style camera
    CHECK(r.IndirectDrawCallsLastFrame() <= 4u);

    const auto colorPx = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
    const auto depthPx = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
    {
        const auto path = std::filesystem::temp_directory_path() /
            ("snan_replay_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(GetTickCount64()) + ".snview");
        CaptureReplay(path, *ctx.Get(), params, 0x3c, 36000);
        const auto recorded = ReadReplay(path);
        CHECK(recorded.world == 0x3c);
        CHECK(recorded.params.rtWidth == W);
        CHECK(recorded.params.rtHeight == H);
        CHECK(recorded.params.cameraWorldPos.x == params.cameraWorldPos.x);
        CHECK(recorded.params.viewProj._33 == params.viewProj._33);
        CHECK(recorded.params.mainRTV == nullptr);
        CHECK(recorded.cellMask == cellWords);
        CHECK(recorded.depth == depthPx);
        CHECK_THROWS(SaveReplay(path, recorded));
        auto colorFile = path;
        colorFile.replace_extension(".rgba16f");
        auto invalid = params;
        invalid.mainRTV = normal.rtv.Get();
        CHECK_THROWS(CaptureSceneColor(colorFile, *ctx.Get(), invalid));
        CHECK_FALSE(std::filesystem::exists(colorFile));
        CaptureSceneColor(colorFile, *ctx.Get(), params);
        CHECK_THROWS(CaptureSceneColor(colorFile, *ctx.Get(), params));
        REQUIRE(std::filesystem::file_size(colorFile) == colorPx.size() * sizeof(std::uint32_t));
        std::vector<std::uint32_t> stored(colorPx.size());
        {
            std::ifstream stream(colorFile, std::ios::binary);
            REQUIRE(stream.read(reinterpret_cast<char*>(stored.data()), stored.size() * sizeof(std::uint32_t)).good());
        }
        CHECK(stored == colorPx);
        std::filesystem::remove(colorFile);
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
        CHECK_THROWS(ReadReplay(path));
        std::filesystem::remove(path);
    }
    const auto normalPx = ReadTexels32(dev.Get(), ctx.Get(), normal.tex.Get());
    const auto motionPx = ReadTexels32(dev.Get(), ctx.Get(), motion.tex.Get());

    if (greenSlice == 1) {
        // A high ridge to the south should remove exactly the direct sunlight.
        // A second draw with the sun turned off is an independent reference.
        world::TerrainHeightfield ridge{-2048, -2048, 17, 17, std::vector<std::uint16_t>(17 * 17, 32768)};
        std::fill_n(ridge.samples.begin(), 17, std::uint16_t(40000));
        REQUIRE(r.SetTerrain(std::move(ridge), true));
        auto draw = [&](ExternalRenderParams p) {
            prepareSkyrimFrame();
            REQUIRE(r.RenderIntoExternalTargets(p));
            CHECK(ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get()) == depthPx);
            CHECK(ReadTexels32(dev.Get(), ctx.Get(), normal.tex.Get()) == normalPx);
            CHECK(ReadTexels32(dev.Get(), ctx.Get(), motion.tex.Get()) == motionPx);
            return ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        };
        auto blocked = params;
        blocked.terrainShadows = true;
        const auto shadow = draw(blocked);
        CHECK(r.TerrainShadowReady());
        auto ambient = params;
        ambient.sunColor = {};
        CHECK(draw(ambient) == shadow);
        CHECK_FALSE(r.TerrainShadowReady());
        CHECK(shadow != colorPx);
        CHECK(draw(params) == colorPx);
        REQUIRE(r.SetTerrain({}));
        CHECK(draw(blocked) == colorPx);
        CHECK_FALSE(r.TerrainShadowReady());
    }

    std::size_t leftViolations = 0, rockPixels = 0, greenPixels = 0, rockDepthOk = 0, normalWritten = 0, motionWritten = 0, skyIntact = 0;
    for (UINT y = 0; y < H; ++y) {
        for (UINT x = 0; x < W; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * W + x;
            const float cr = HalfAt(colorPx, i, 0), cg = HalfAt(colorPx, i, 1), cb = HalfAt(colorPx, i, 2);
            const float d = static_cast<float>(depthPx[i] & 0x00FFFFFFu) / 16777215.0f;
            if (x < W / 2) {
                // Foreground occluder must win everywhere (hardware LESS_EQUAL against Skyrim's D24 depth).
                if (!(cr == 1.0f && cg == 0.0f && cb == 0.0f) || std::abs(d - 0.2f) > 1e-4f) {
                    ++leftViolations;
                }
                continue;
            }
            const bool isSky = std::abs(cr - sky[0]) < 1e-3f && std::abs(cg - sky[1]) < 1e-3f && std::abs(cb - sky[2]) < 1e-3f;
            if (isSky) {
                skyIntact += (d == 1.0f) ? 1u : 0u;
                continue;
            }
            ++rockPixels;
            if (cg > cr * 1.5f && cg > cb * 1.5f) {
                ++greenPixels;
            }
            if (d > 0.95f && d < 1.0f) {
                ++rockDepthOk;
            }
            if ((normalPx[i] & 0x000FFFFFu) != 0u) {
                ++normalWritten;
            }
            const std::uint32_t mv = motionPx[i];
            const float mx = PackedVector::XMConvertHalfToFloat(static_cast<PackedVector::HALF>(mv & 0xFFFFu));
            const float my = PackedVector::XMConvertHalfToFloat(static_cast<PackedVector::HALF>(mv >> 16));
            if (std::abs(mx) + std::abs(my) > 1e-4f) {
                ++motionWritten;
            }
        }
    }
    std::printf("[external] composite %ux%u: rock px=%zu green=%zu depthOk=%zu normal=%zu motion=%zu skyIntact=%zu leftViolations=%zu tris=%u\n",
        W, H, rockPixels, greenPixels, rockDepthOk, normalWritten, motionWritten, skyIntact, leftViolations, st.VisibleTriangles());
    CHECK(leftViolations == 0u);
    CHECK(rockPixels > 5000u);
    CHECK(greenPixels > rockPixels * 9 / 10);      // selected diffuse slice applied
    CHECK(rockDepthOk == rockPixels);              // exact Skyrim standard-Z depth written via SV_Depth
    CHECK(normalWritten > rockPixels * 9 / 10);
    CHECK(motionWritten > rockPixels * 9 / 10);    // camera moved 40 units: non-zero screen motion
    CHECK(skyIntact > 1000u);                      // background pixels untouched (Reverse-Z depth == 0 discarded)

    // Foreground-only occlusion should remove even the private geometry workload
    // once history settles. Revealing the rock must recover it in the same frame.
    for (int frame = 0; frame < 2; ++frame) {
        prepareSkyrimFrame();
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 0.2f, 0);
        REQUIRE(r.RenderIntoExternalTargets(params));
    }
    CHECK(r.ReadbackLastFrameStats().VisibleTriangles() == 0u);
    prepareSkyrimFrame();
    REQUIRE(r.RenderIntoExternalTargets(params));
    CHECK(r.ReadbackLastFrameStats().VisibleTriangles() > 0u);
    const auto revealed = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
    CHECK(std::equal(revealed.begin(), revealed.end(), depthPx.begin(), depthPx.end()));

    // Hidden cell -> nothing composited.
    std::vector<std::uint32_t> hidden = cellWords;
    const std::uint32_t cell = CellGridIndex(0, 0);
    hidden[cell / 32u] &= ~(1u << (cell % 32u));
    params.cellVisibleBitmask = hidden;
    prepareSkyrimFrame();
    REQUIRE(r.RenderIntoExternalTargets(params));
    CHECK(r.ReadbackLastFrameStats().VisibleTriangles() == 0u);
    params.cellVisibleBitmask = cellWords;

    // Water reflection: straight into passRTV/passDSV, coarse LOD, clip plane z >= 0 removes the lower half.
    SimTarget reflColor = MakeColorTarget(dev.Get(), 256, 256, DXGI_FORMAT_R16G16B16A16_FLOAT);
    SimTarget reflDepth = MakeDepthTarget(dev.Get(), 256, 256);
    auto reflectionCoverage = [&](bool clip) {
        ctx->ClearRenderTargetView(reflColor.rtv.Get(), sky);
        ctx->ClearDepthStencilView(reflDepth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ExternalRenderParams rp = params;
        rp.isWaterReflection = true;
        rp.preserveNativeDepthTies = true;
        rp.mainColorSRV = color.srv.Get();
        rp.passRTV = reflColor.rtv.Get();
        rp.passDSV = reflDepth.dsv.Get();
        rp.viewport = { 0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f };
        rp.hasClipPlane = clip;
        rp.clipPlane = { 0.0f, 0.0f, 1.0f, 0.0f };
        REQUIRE(r.RenderIntoExternalTargets(rp));
        CHECK_FALSE(r.NativeDepthTiesActive());
        const auto px = ReadTexels32(dev.Get(), ctx.Get(), reflDepth.tex.Get());
        return static_cast<std::size_t>(std::count_if(px.begin(), px.end(), [](std::uint32_t v) { return (v & 0x00FFFFFFu) != 0x00FFFFFFu; }));
    };
    const std::size_t fullCover = reflectionCoverage(false);
    const std::size_t clipCover = reflectionCoverage(true);
    std::printf("[external] water reflection coverage: unclipped=%zu clipped(z>=0)=%zu\n", fullCover, clipCover);
    CHECK(fullCover > 1000u);
    CHECK(clipCover > 100u);
    CHECK(clipCover < fullCover * 8 / 10);
    CHECK(r.Width() == W);   // reflection passes never resize the private targets

    // Rescale only the private geometry targets, then return to native size.
    for (const float scale : {0.5f, 0.73f, 1.0f}) {
        params.distantRenderScale = scale;
        prepareSkyrimFrame();
        REQUIRE(r.RenderIntoExternalTargets(params));
        CHECK(r.Width() == static_cast<UINT>(std::ceil(W * scale)));
        CHECK(r.Height() == static_cast<UINT>(std::ceil(H * scale)));
        const auto scaledDepth = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
        std::size_t changedForeground = 0, coverage = 0;
        for (std::size_t i = 0; i < scaledDepth.size(); ++i) {
            if (i % W < W / 2)
                changedForeground += scaledDepth[i] != depthPx[i];
            else
                coverage += (scaledDepth[i] & 0x00FFFFFFu) < 0x00FFFFFFu;
        }
        CHECK(changedForeground == 0);
        CHECK(coverage > rockPixels * 9 / 10);
        CHECK(coverage < rockPixels * 11 / 10);
    }

    // Three independent native targets can contain different occluders.
    // Exercise the depth-first path with real MRTs and both source scales.
    {
        auto copyZ = MakeDepthTarget(dev.Get(), W, H);
        auto postZ = MakeDepthTarget(dev.Get(), W, H);
        auto copyColor = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
        for (float scale : {1.f, 0.73f}) {
            auto level = makeFrame({0, -900, 0}, {0, -900, 0}, 0);
            level.cellVisibleBitmask = cellWords;
            level.distantRenderScale = scale;
            level.enableHiZ = false;
            level.sceneDepthHiZ = false;
            auto draw = [&] {
                REQUIRE(r.RenderIntoExternalTargets(level));
                ctx->ClearState();
            };
            prepareSkyrimFrame();
            draw();
            const auto main = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            const auto z = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
            const auto n = ReadTexels32(dev.Get(), ctx.Get(), normal.tex.Get());
            const auto v = ReadTexels32(dev.Get(), ctx.Get(), motion.tex.Get());
            level.repairWaterHorizon = true;
            level.mainCopyDSV = copyZ.dsv.Get();
            level.postZCopyDSV = postZ.dsv.Get();
            level.mainCopyRTV = copyColor.rtv.Get();
            for (int blocked = 0; blocked < 3; ++blocked) {
                prepareSkyrimFrame();
                ctx->CopyResource(copyColor.tex.Get(), color.tex.Get());
                ctx->CopyResource(copyZ.tex.Get(), depth.tex.Get());
                ctx->CopyResource(postZ.tex.Get(), depth.tex.Get());
                if (blocked)
                    ctx->ClearDepthStencilView(blocked == 1 ? copyZ.dsv.Get() : postZ.dsv.Get(),
                        D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 0.1f, 39);
                auto same = [&](const SimTarget& s, const auto& reference) {
                    const auto pixels = ReadTexels32(dev.Get(), ctx.Get(), s.tex.Get());
                    CHECK(std::equal(pixels.begin(), pixels.end(), reference.begin(), reference.end()));
                };
                const auto before = ReadTexels32(dev.Get(), ctx.Get(), copyColor.tex.Get());
                REQUIRE(before != main);
                const auto locked = ReadTexels32(dev.Get(), ctx.Get(),
                    blocked == 1 ? copyZ.tex.Get() : postZ.tex.Get());
                draw();
                same(color, main);
                same(depth, z);
                same(normal, n);
                same(motion, v);
                same(copyColor, blocked == 1 ? before : main);
                same(copyZ, blocked == 1 ? locked : z);
                same(postZ, blocked == 2 ? locked : z);
            }

            // Water has written the left half of the main DSV. Both snapshots
            // predate it. Hidden geometry must not make the water look shallow.
            for (bool protect : {false, true}) {
                prepareSkyrimFrame();
                ctx->CopyResource(copyColor.tex.Get(), color.tex.Get());
                for (auto* d : {&copyZ, &postZ})
                    ctx->ClearDepthStencilView(d->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0xa5);
                level.repairWaterHorizon = protect;
                draw();
                const auto saved = ReadTexels32(dev.Get(), ctx.Get(), copyZ.tex.Get());
                const auto after = ReadTexels32(dev.Get(), ctx.Get(), postZ.tex.Get());
                const auto copied = ReadTexels32(dev.Get(), ctx.Get(), copyColor.tex.Get());
                REQUIRE(saved.size() == z.size());
                REQUIRE(saved == after);
                CHECK(ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get()) == z);
                CHECK(ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get()) == main);
                CHECK(ReadTexels32(dev.Get(), ctx.Get(), normal.tex.Get()) == n);
                CHECK(ReadTexels32(dev.Get(), ctx.Get(), motion.tex.Get()) == v);
                std::size_t leftChanges = 0, rightErrors = 0;
                for (std::size_t i = 0; i < saved.size(); ++i) {
                    if (i % W < W / 2)
                        leftChanges += saved[i] != 0xa5ffffffu;
                    else
                        rightErrors += saved[i] != (0xa5000000u | (z[i] & 0x00ffffffu));
                }
                CHECK(rightErrors == 0);
                if (protect) {
                    CHECK(leftChanges == 0);
                    CHECK(copied == main);
                } else {
                    // Positive control. Independent depth tests alone let
                    // the same submerged geometry into both snapshots.
                    CHECK(leftChanges > 0);
                    CHECK(copied != main);
                }
            }
        }

        // Use the hardware's actual stored D24 value. A strict LESS test
        // would keep black depth-only surfaces and lose the distant color.
        if (greenSlice == 1) {
            auto level = makeFrame({0, -9000, 0}, {0, -9000, 0}, 0);
            level.cellVisibleBitmask = cellWords;
            level.enableHiZ = level.sceneDepthHiZ = false;
            level.mainColorSRV = color.srv.Get();
            level.mainCopyDSV = copyZ.dsv.Get();
            level.postZCopyDSV = postZ.dsv.Get();
            level.mainCopyRTV = copyColor.rtv.Get();
            constexpr UINT maxD24 = 0x00ffffffu;
            const float lit[4]{0.25f, 0.5f, 0.75f, 1.f};
            const float black[4]{0.f, 0.f, 0.f, 1.f};
            const float alphaZero[4]{0.25f, 0.5f, 0.75f, 0.f};
            const float marker[4]{1.f, 1.f, 1.f, 1.f};
            auto seed = [&](UINT code, const float* rgb) {
                ctx->ClearState();
                for (auto* target : {&depth, &copyZ, &postZ})
                    ctx->ClearDepthStencilView(target->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL,
                                               float(code) / float(maxD24), 39);
                for (auto* target : {&color, &copyColor})
                    ctx->ClearRenderTargetView(target->rtv.Get(), rgb);
                ctx->ClearRenderTargetView(normal.rtv.Get(), marker);
                ctx->ClearRenderTargetView(motion.rtv.Get(), marker);
            };
            auto read = [&](const SimTarget& target) {
                return ReadTexels32(dev.Get(), ctx.Get(), target.tex.Get());
            };
            seed(maxD24, lit);
            REQUIRE(r.RenderIntoExternalTargets(level));
            CHECK_FALSE(r.NativeDepthTiesActive());
            const auto unguarded = read(color);
            const auto baselineZ = read(depth);
            const auto hit = std::find_if(baselineZ.begin(), baselineZ.end(), [&](auto d) {
                return (d & maxD24) < maxD24 - 8u;
            });
            REQUIRE(hit != baselineZ.end());
            const auto pixel = static_cast<std::size_t>(hit - baselineZ.begin());
            const UINT z = *hit & maxD24;
            REQUIRE(HalfAt(unguarded, pixel, 2) != lit[2]);
            auto checkTie = [&](ExternalRenderParams frame, UINT delta, const float* rgb, bool active, bool keep) {
                CAPTURE(delta, active, keep);
                seed(z + delta, rgb);
                REQUIRE(r.RenderIntoExternalTargets(frame));
                CHECK(r.NativeDepthTiesActive() == active);
                for (auto* target : {&color, &copyColor}) {
                    const auto result = read(*target);
                    for (int c = 0; c < 4; ++c)
                        CHECK(HalfAt(result, pixel, c) == (keep ? rgb[c] : HalfAt(unguarded, pixel, c)));
                }
                const UINT expected = (39u << 24) | (keep ? z + delta : z);
                for (auto* target : {&depth, &copyZ, &postZ})
                    CHECK(read(*target)[pixel] == expected);
                const auto normals = read(normal);
                const auto velocity = read(motion);
                CHECK((normals[pixel] == 0xffffffffu) == keep);
                CHECK((velocity[pixel] == 0x3c003c00u) == keep);
            };
            checkTie(level, 0, lit, false, false);
            level.preserveNativeDepthTies = true;
            for (UINT delta : {0u, 1u, 2u, 3u})
                checkTie(level, delta, lit, true, delta <= 2u);
            checkTie(level, 0, black, true, false);
            checkTie(level, 0, alphaZero, true, false);
            auto wrong = level;
            wrong.mainColorSRV = copyColor.srv.Get();
            checkTie(wrong, 0, lit, false, false);
            wrong = level;
            wrong.skyrimDepthSRV = copyZ.srv.Get();
            checkTie(wrong, 0, lit, false, false);
            wrong = level;
            wrong.distantRenderScale = 0.73f;
            seed(z, lit);
            REQUIRE(r.RenderIntoExternalTargets(wrong));
            CHECK_FALSE(r.NativeDepthTiesActive());

            // A colored native tie won the main surface. The pre-water
            // snapshots started clear, so neither may acquire its depth.
            for (UINT delta : {0u, 1u, 2u}) {
                CAPTURE(delta);
                seed(z + delta, lit);
                for (auto* target : {&copyZ, &postZ})
                    ctx->ClearDepthStencilView(target->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 39);
                auto water = level;
                water.repairWaterHorizon = true;
                REQUIRE(r.RenderIntoExternalTargets(water));
                REQUIRE(r.NativeDepthTiesActive());
                CHECK((read(depth)[pixel] & maxD24) == z + delta);
                for (auto* target : {&copyZ, &postZ})
                    CHECK(read(*target)[pixel] == ((39u << 24) | maxD24));
            }

            // Distant native overlays (e.g. glow windows) can sit in front
            // of Nanite in MainDSV without writing PostZPrepass.
            // Verify PSVisibleDepth writes Nanite's deeper depth (candZ > mainZ)
            // into PostZCopy for distant overlays (>= 6000 units) so fog behind glow
            // windows is fixed when the overlay is not on a known water plane,
            // while rejecting foreground water (< 6000) and leaving MainCopy untouched.
            // A pane just one D24 step in front of the wall must get that
            // wall's depth even with native ties enabled. At exactly equal
            // depths it is indistinguishable from the water case above.
            for (bool preserve : {false, true}) {
                for (const auto [offset, expectPropagate] :
                     std::initializer_list<std::pair<UINT, bool>>{{1u, true}, {2u, true}, {4u, true},
                                                                  {4000u, true}, {150000u, false}}) {
                    CAPTURE(preserve, offset, expectPropagate);
                    REQUIRE(z > offset);
                    const UINT overlayCode = z - offset;
                    seed(overlayCode, lit);
                    for (auto* target : {&copyZ, &postZ})
                        ctx->ClearDepthStencilView(target->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 39);
                    auto overlayFrame = level;
                    overlayFrame.repairWaterHorizon = true;
                    overlayFrame.preserveNativeDepthTies = preserve;
                    REQUIRE(r.RenderIntoExternalTargets(overlayFrame));
                    CHECK(r.NativeDepthTiesActive() == preserve);
                    CHECK(read(depth)[pixel] == ((39u << 24) | overlayCode));
                    CHECK(read(postZ)[pixel] == ((39u << 24) | (expectPropagate ? z : maxD24)));
                    CHECK(read(copyZ)[pixel] == ((39u << 24) | maxD24));
                    CHECK(HalfAt(read(color), pixel, 2) == lit[2]);
                }
            }
            // Solitude: native water in front of a submerged rock with a
            // clear pre-water copy. Use a tilted, jittered camera, and
            // derive the height from the stored surface at a pixel center.
            auto river = makeFrame({1100, -17000, 9600}, {1100, -17000, 9600}, .62f);
            river.cellVisibleBitmask = cellWords;
            river.enableHiZ = river.sceneDepthHiZ = false;
            river.mainColorSRV = color.srv.Get();
            river.mainCopyDSV = copyZ.dsv.Get();
            river.postZCopyDSV = postZ.dsv.Get();
            river.mainCopyRTV = copyColor.rtv.Get();
            river.repairWaterHorizon = true;
            seed(maxD24, lit);
            REQUIRE(r.RenderIntoExternalTargets(river));
            const auto rockDepth = read(depth);
            const auto rockHit = std::find_if(rockDepth.begin(), rockDepth.end(), [&](auto d) {
                return (d & maxD24) < maxD24 - 8u;
            });
            REQUIRE(rockHit != rockDepth.end());
            const auto i = static_cast<UINT>(rockHit - rockDepth.begin());
            const UINT bed = rockDepth[i] & maxD24;
            REQUIRE(bed > 33u);
            const UINT surface = bed - 33u;
            const auto clip = XMVectorSet(2.f * (float(i % W) + .5f) / W - 1.f,
                                           1.f - 2.f * (float(i / W) + .5f) / H, float(surface) / maxD24, 1.f);
            const auto inv = XMMatrixInverse(nullptr, XMLoadFloat4x4(&river.viewProj));
            const float waterZ = XMVectorGetZ(XMVector3TransformCoord(clip, inv)) + river.posAdjust.z;
            for (const bool preserve : {false, true}) {
                for (const float offset : {0.f, -500.f}) {
                    CAPTURE(preserve, offset, waterZ, surface, bed);
                    river.preserveNativeDepthTies = preserve;
                    river.lodWaterHeight = waterZ + offset;
                    seed(surface, lit);
                    for (auto* target : {&copyZ, &postZ})
                        ctx->ClearDepthStencilView(target->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 39);
                    REQUIRE(r.RenderIntoExternalTargets(river));
                    CHECK(read(postZ)[i] == ((39u << 24) | (offset == 0.f ? maxD24 : bed)));
                    CHECK(read(depth)[i] == ((39u << 24) | surface));
                    CHECK(read(copyZ)[i] == ((39u << 24) | maxD24));
                    CHECK(HalfAt(read(color), i, 2) == lit[2]);
                }
            }
            // The same water in a river far above the sea. Its height comes from the cell under the visible surface.
            const auto surfacePoint = XMVector3TransformCoord(clip, inv);
            const auto waterCell = CellGridIndex(int(std::floor((XMVectorGetX(surfacePoint) + river.posAdjust.x) / 4096.f)),
                                                 int(std::floor((XMVectorGetY(surfacePoint) + river.posAdjust.y) / 4096.f)));
            REQUIRE(waterCell != kInvalidCell);
            struct Level { float sea, here, elsewhere; bool excluded; };
            constexpr float dry = std::numeric_limits<float>::lowest();
            for (const auto& c : {Level{waterZ - 9000.f, waterZ, dry, true}, Level{waterZ - 9000.f, dry, waterZ, false},
                                  Level{waterZ - 9000.f, waterZ - 500.f, waterZ, false}, Level{waterZ, dry, dry, true}}) {
                CAPTURE(c.sea, c.here, c.elsewhere, waterZ, surface, bed);
                std::vector<float> heights(std::size_t(kCellGridSide) * kCellGridSide, c.elsewhere);
                heights[waterCell] = c.here;
                REQUIRE(r.SetCellWater(heights));
                river.lodWaterHeight = c.sea;
                seed(surface, lit);
                for (auto* target : {&copyZ, &postZ})
                    ctx->ClearDepthStencilView(target->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 39);
                REQUIRE(r.RenderIntoExternalTargets(river));
                CHECK(read(postZ)[i] == ((39u << 24) | (c.excluded ? maxD24 : bed)));
                CHECK(read(depth)[i] == ((39u << 24) | surface));
                CHECK(read(copyZ)[i] == ((39u << 24) | maxD24));
            }
            REQUIRE(r.SetCellWater({}));
            // Reuse packed storage for deferred fog. A native pixel never acquires ownership.
            level.repairWaterHorizon = true;
            checkTie(level, 1, lit, true, true);
            SimImagePass image(dev.Get(), W, H);
            image.Prepare(ctx.Get(), read(color));
            REQUIRE(r.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
            REQUIRE(r.HasFogMask());
            ctx->ClearRenderTargetView(color.rtv.Get(), marker);
            REQUIRE(r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), level.viewport, postZ.srv.Get(), &image.fog));
            const auto repaired = read(color);
            for (int c = 0; c < 4; ++c)
                CHECK(HalfAt(repaired, pixel, c) == marker[c]);
        }
    }

    // The native image-space draw changes RGB without a DSV. Only an
    // unchanged winner of the original main composite may be restored.
    if (greenSlice == 1) {
        auto exterior = makeFrame({0, -900, 0}, {0, -900, 0}, 0);
        exterior.cellVisibleBitmask = cellWords;
        CheckNearFog(dev.Get(), ctx.Get(), r, exterior);
    }
    auto post = MakeDepthTarget(dev.Get(), W, H);
    const float tint[4]{0.f, 0.f, 1.f, 0.5f};
    const float transparent[4]{1.f, 0.f, 1.f, 1.f};
    for (float scale : {1.f, 0.73f}) {
        auto level = makeFrame({0, -900, 0}, {0, -900, 0}, 0);
        level.cellVisibleBitmask = cellWords;
        level.distantRenderScale = scale;
        level.enableHiZ = false;
        level.sceneDepthHiZ = false;
        level.repairWaterHorizon = true;
        level.postZCopyDSV = post.dsv.Get();
        auto composite = [&] {
            prepareSkyrimFrame();
            ctx->CopyResource(post.tex.Get(), depth.tex.Get());
            REQUIRE(r.RenderIntoExternalTargets(level));
            ctx->ClearState();
        };
        auto repair = [&] {
            return r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), level.viewport, post.srv.Get());
        };
        composite();
        const auto clean = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        const auto beforeZ = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
        REQUIRE(r.CaptureBeforeFog(color.rtv.Get()));
        ctx->ClearRenderTargetView(color.rtv.Get(), tint);
        REQUIRE(repair());
        CHECK_FALSE(repair());
        const auto result = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        const auto afterZ = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
        CHECK(std::equal(beforeZ.begin(), beforeZ.end(), afterZ.begin(), afterZ.end()));
        std::size_t above = 0, below = 0, errors = 0;
        for (std::size_t i = 0; i < beforeZ.size(); ++i) {
            const bool distant = i % W >= W / 2 && (beforeZ[i] & 0x00FFFFFFu) < 0x00FFFFFFu;
            if (distant) {
                if (i / W < H / 2) ++above;
                else ++below;
            }
            for (int c = 0; c < 4; ++c)
                errors += HalfAt(result, i, c) != (distant && c < 3 ? HalfAt(clean, i, c) : tint[c]);
        }
        CHECK(above > 500u);
        CHECK(below > 500u);
        CHECK(errors == 0u);

        // Intervening transparent RGB, changed main Z and changed post-Z
        // are independent reasons to leave the native image-space pass alone.
        for (int changed = 0; changed < 3; ++changed) {
            composite();
            if (changed == 0)
                ctx->ClearRenderTargetView(color.rtv.Get(), transparent);
            else
                ctx->ClearDepthStencilView(changed == 1 ? depth.dsv.Get() : post.dsv.Get(), D3D11_CLEAR_DEPTH, 0.2f, 0);
            REQUIRE(r.CaptureBeforeFog(color.rtv.Get()));
            ctx->ClearRenderTargetView(color.rtv.Get(), tint);
            const auto untouched = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            REQUIRE(repair());
            const auto actual = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            CHECK(std::equal(actual.begin(), actual.end(), untouched.begin(), untouched.end()));
        }

        // Match the controlled native draw on untouched depth winners.
        // A real AO, mask, snow or unrelated t0 contribution must survive.
        SimImagePass image(dev.Get(), W, H);
        auto& imageFog = image.fog;
        for (int variant = 0; variant < 6; ++variant) {
            if (variant == 5) {
                // Fully opaque climate: the game's graded tint must survive.
                imageFog.constants.nearColorDistance.w = 0.f;
                imageFog.constants.farColorDistance.w = 1.f;
                imageFog.constants.curve.y = 1.f;
            }
            composite();
            const auto pristine = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            image.Prepare(ctx.Get(), pristine, variant);
            REQUIRE(r.CaptureBeforeFog(color.rtv.Get()));
            ctx->ClearRenderTargetView(color.rtv.Get(), tint);
            REQUIRE(r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), level.viewport, post.srv.Get(), &imageFog));
            const auto adjusted = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            std::size_t mismatch = 0;
            for (std::size_t i = 0; i < beforeZ.size(); ++i) {
                const auto z = beforeZ[i] & 0xffffffu;
                const bool winner = variant == 0 && i % W >= W/2 && z < 0xffffffu;
                const float distance = 15.000636f / (1.000042439f - static_cast<float>(z) / 16777215.f);
                const float t = std::clamp((distance - 200.f) / 1500.f, 0.f, 1.f);
                const float f = std::min(std::pow(t, 0.65f), 0.85f);
                const float nearRgb[]{0.12f, 0.15f, 0.20f};
                const float farRgb[]{0.55f, 0.65f, 0.75f};
                for (int ch = 0; ch < 4; ++ch) {
                    float expected = tint[ch];
                    if (winner && ch < 3) {
                        const auto bits = PackedVector::XMConvertFloatToHalf(HalfAt(pristine, i, ch));
                        const float src = PackedVector::XMConvertHalfToFloat(static_cast<PackedVector::HALF>(
                            bits & (ch == 2 ? 0x7fe0u : 0x7ff0u)));
                        const float fog = nearRgb[ch] + f * (farRgb[ch] - nearRgb[ch]);
                        expected = ((1.f-f)*src + f*fog) / 1.2f;
                    }
                    mismatch += !(std::abs(HalfAt(adjusted, i, ch) - expected) < 0.002f);
                }
            }
            CHECK(mismatch == 0u);

            // The packed comparison must reproduce the FP16 snapshot exactly.
            // Scaled views deliberately take the full copy fallback.
            composite();
            REQUIRE(r.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
            CHECK(r.HasFogMask() == (scale == 1.f));
            ctx->ClearRenderTargetView(color.rtv.Get(), tint);
            REQUIRE(r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), level.viewport, post.srv.Get(), &imageFog));
            CHECK_FALSE(r.HasFogMask());
            CHECK(ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get()) == adjusted);
        }

        // A different texture cannot certify this view. The classic repair
        // remains valid after falling back to the full snapshot.
        composite();
        REQUIRE(r.CaptureBeforeFog(color.rtv.Get(), reflColor.srv.Get()));
        CHECK_FALSE(r.HasFogMask());
        CHECK(repair());
        if (scale == 1.f) {
            composite();
            REQUIRE(r.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
            REQUIRE(r.HasFogMask());
            CHECK_FALSE(repair()); // A deferred-only mask cannot restore classic grass.
            CHECK_FALSE(r.HasFogMask());

            // A tiny intervening HDR change can disappear in the native
            // R11G11B10 source. Exercise all four lane positions separately.
            SimImagePass neutral(dev.Get(), W, H);
            for (unsigned lane = 0; lane < 4; ++lane) {
                composite();
                auto raw = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
                neutral.Prepare(ctx.Get(), raw);
                for (UINT y = lane >> 1; y < H; y += 2)
                    for (UINT x = lane & 1u; x < W; x += 2)
                        raw[(size_t(y) * W + x) * 2] ^= 1u;
                ctx->UpdateSubresource(color.tex.Get(), 0, nullptr, raw.data(), W * 8, 0);
                REQUIRE(r.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
                REQUIRE(r.HasFogMask());
                ctx->ClearRenderTargetView(color.rtv.Get(), tint);
                REQUIRE(r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), level.viewport, post.srv.Get(), &neutral.fog));
                const auto graded = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
                std::size_t wrong = 0, protectedPixels = 0, repairedPixels = 0;
                for (std::size_t i = 0; i < beforeZ.size(); ++i) {
                    if (i % W < W / 2 || (beforeZ[i] & 0xffffffu) == 0xffffffu) continue;
                    const bool changed = ((i % W & 1u) | ((i / W & 1u) << 1)) == lane;
                    const bool untouched = HalfAt(graded, i, 0) == tint[0] && HalfAt(graded, i, 2) == tint[2];
                    if (changed) ++protectedPixels;
                    else ++repairedPixels;
                    wrong += (changed != untouched) || HalfAt(graded, i, 3) != tint[3];
                }
                CHECK(protectedPixels > 100u);
                CHECK(repairedPixels > 100u);
                CHECK(wrong == 0u);
            }
        }

        // A deferred pass has raw surface lighting in the private buffer.
        // Losing any fog input must leave the native image untouched.
        for (int slot = 0; slot < 4; ++slot) {
            auto incomplete = imageFog;
            incomplete.views[slot] = nullptr;
            composite();
            REQUIRE(r.CaptureBeforeFog(color.rtv.Get(), color.srv.Get()));
            ctx->ClearRenderTargetView(color.rtv.Get(), tint);
            const auto native = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            CHECK_FALSE(r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), level.viewport, post.srv.Get(),
                                              &incomplete));
            CHECK_FALSE(repair());
            const auto retained = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            CHECK(std::equal(native.begin(), native.end(), retained.begin(), retained.end()));
        }

        // An absent, incompatible, duplicate or prior-frame snapshot fails closed.
        composite();
        CHECK_FALSE(repair());
        composite();
        CHECK_FALSE(r.CaptureBeforeFog(reflColor.rtv.Get()));
        CHECK_FALSE(repair());
        composite();
        REQUIRE(r.CaptureBeforeFog(color.rtv.Get()));
        CHECK_FALSE(r.CaptureBeforeFog(color.rtv.Get()));
        CHECK_FALSE(repair());
        composite();
        REQUIRE(r.CaptureBeforeFog(color.rtv.Get()));
        composite();
        CHECK_FALSE(repair());
        composite();
        REQUIRE(r.CaptureBeforeFog(color.rtv.Get()));
        CHECK_FALSE(r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), level.viewport, depth.srv.Get()));
        CHECK_FALSE(repair());
    }

    // Atlas removal falls back to the white single-slice array (t10 always valid).
    r.SetDiffuseAtlas(nullptr);
    prepareSkyrimFrame();
    REQUIRE(r.RenderIntoExternalTargets(params));

    // The native G-buffer uses positive Z toward the eye. Skyrim's view
    // matrix can instead store the forward axis in column three. Render
    // the same tilted surface under both conventions, including the
    // oblique hemisphere where clamping Z to zero loses information.
    if (greenSlice == 1u) {
        for (const float toward : { .8f, -.8f }) {
            auto tilted = hero;
            for (auto& v : tilted.assets.front().vertices)
                v.octNormal = EncodeOctahedralSnorm16(.6f, -toward, 0.f);
            REQUIRE(UploadSceneMove(r, tilted, &err));
            auto view = makeFrame({0, -900, 0}, {0, -900, 0}, 0);
            const float expected = (.5f + .6f / std::sqrt(8.f * (1.f + toward))) * 1023.f;
            for (int orientation = 0; orientation < 2; ++orientation) {
                CAPTURE(toward, orientation);
                prepareSkyrimFrame();
                REQUIRE(r.RenderIntoExternalTargets(view));
                const auto normals = ReadTexels32(dev.Get(), ctx.Get(), normal.tex.Get());
                size_t written = 0, matched = 0;
                for (const auto code : normals) {
                    if (code == 0) continue;
                    ++written;
                    const float x = float(code & 1023u), y = float((code >> 10u) & 1023u);
                    matched += std::abs(x - expected) <= 3.f && std::abs(y - 511.5f) <= 3.f;
                }
                CHECK(written > 5000u);
                CHECK(matched == written);
                view.view._13 *= -1.f;
                view.view._23 *= -1.f;
                view.view._33 *= -1.f;
            }
        }
    }

    if (debugLayer) {
        const auto msgs = r.DrainDebugMessages();
        for (std::size_t i = 0; i < msgs.size() && i < 10; ++i) {
            std::printf("  D3D11: %s\n", msgs[i].c_str());
        }
        CHECK(msgs.empty());
    }
    r.Shutdown();
    // The borrowed device and context survive the renderer.
    CHECK(dev.Get() != nullptr);
    ctx->ClearState();
}

// -----------------------------------------------------------------------------------------------
// Stage 2d-B: GPU paged cluster geometry streaming (fixed-budget VRAM pool)
// -----------------------------------------------------------------------------------------------
namespace
{
    std::unique_ptr<D3D11NaniteRenderer> MakeStreamingRenderer(std::uint32_t w, std::uint32_t h, std::uint64_t poolBytes,
        bool& debugLayer, std::uint64_t budgetBytes = 8ull << 20u)
    {
        auto r = std::make_unique<D3D11NaniteRenderer>();
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.enableDebugLayer = true;   // only with SNAN_TEST_D3D11_DEBUG=1 and the SDK layers
        std::string err;
        test::CheckInitialized(r->Initialize(cfg, &err), err);
        ComPtr<ID3D11InfoQueue> queue;
        debugLayer = SUCCEEDED(r->Device()->QueryInterface(IID_PPV_ARGS(&queue)));
        r->SetGeometryStreaming(poolBytes, budgetBytes);
        return r;
    }

    SceneInstance PlaceInstance(std::uint32_t asset, float x, float y, float z, float yaw, float scale)
    {
        SceneInstance i;
        i.assetIndex = asset;
        i.world = MakeInstanceTransform(x, y, z, yaw, scale);
        return i;
    }

    void CheckNoDebugMessages(D3D11NaniteRenderer& r, bool debugLayer)
    {
        if (!debugLayer) {
            return;
        }
        const auto msgs = r.DrainDebugMessages();
        for (std::size_t i = 0; i < msgs.size() && i < 10; ++i) {
            std::printf("  D3D11: %s\n", msgs[i].c_str());
        }
        CHECK(msgs.empty());
    }

    struct StreamTickResult
    {
        std::uint32_t ticks = 0;
        GpuFrameStats stats{};
        bool converged = false;
    };

    // tick = FlushStreamingSync (wait for every in-flight feedback readback, service every request that fits) + one
    // frame. Converged when a tick uploads and evicts nothing. Every tick re-checks the residency invariant.
    StreamTickResult TickUntilConverged(D3D11NaniteRenderer& r, const Camera& cam, const RenderSettings& s, std::uint32_t maxTicks,
        const char* label)
    {
        StreamTickResult out;
        for (out.ticks = 1; out.ticks <= maxTicks; ++out.ticks) {
            const auto before = r.StreamingStats();
            r.FlushStreamingSync();
            const auto flushed = r.StreamingStats();
            out.stats = RenderAndRead(r, cam, s, 1);
            const auto& ss = r.StreamingStats();
            const std::string inv = r.ValidateStreamingInvariants();
            std::printf("[stream] %-8s tick %2u: +%3llu groups -%3llu evicted, resident %4u / %4u, pool %6.3f / %6.3f MiB, pending %3u, tris %8u\n",
                label, out.ticks, static_cast<unsigned long long>(flushed.totalStreamedIn - before.totalStreamedIn),
                static_cast<unsigned long long>(flushed.totalEvicted - before.totalEvicted), ss.residentGroups, ss.totalGroups, ss.poolUsedMB,
                ss.poolBudgetMB, ss.pendingRequests, out.stats.VisibleTriangles());
            INFO(label << " tick " << out.ticks << ": " << inv);
            REQUIRE(inv.empty());
            CHECK(ss.poolUsedMB <= ss.poolBudgetMB + 1e-9);
            CHECK(out.stats.VisibleTriangles() > 0u);
            if (flushed.totalStreamedIn == before.totalStreamedIn && flushed.totalEvicted == before.totalEvicted && out.ticks > 1) {
                out.converged = true;
                break;
            }
        }
        return out;
    }

    double RelativeDiff(double a, double b)
    {
        return std::abs(a - b) / std::max(1.0, std::max(a, b));
    }

    void AddRefinementQuad(SnanAsset& asset, float y, float z, float half, float radius, int child, float error,
        bool backFacing = false)
    {
        const auto i = static_cast<unsigned>(asset.groups.size());
        auto& g = asset.groups.emplace_back();
        g.clusterOffset = i;
        g.clusterCount = 1;
        g.depth = child >= 0 ? 1u : 0u;
        g.center[1] = y;
        g.center[2] = z;
        g.radius = radius;
        g.error = error;
        auto& c = asset.clusters.emplace_back();
        c.parentGroup = i;
        c.refinedGroup = child;
        c.center[1] = c.aabbMin[1] = c.aabbMax[1] = y;
        c.radius = half * 1.42f;
        c.aabbMin[0] = -half;
        c.aabbMax[0] = half;
        c.center[2] = z;
        c.aabbMin[2] = z - half;
        c.aabbMax[2] = z + half;
        c.vertexOffset = i * 4;
        c.triangleOffset = i * 2;
        c.packedCounts = PackClusterCounts(4, 2);
        const bool doubleSided = (asset.materials.front().flags & kMaterialFlagDoubleSided) != 0;
        c.packedMeta = PackClusterMeta(0, static_cast<std::uint8_t>(g.depth), doubleSided ? kClusterFlagDoubleSided : kClusterFlagNone);
        c.coneApex[1] = y;
        c.coneApex[2] = z;
        c.packedCone = backFacing ? PackConeSnorm8(0, 127, 0, 1) : PackConeSnorm8(0, 0, 0, 127);
        for (unsigned corner = 0; corner < 4; ++corner) {
            auto& v = asset.vertices.emplace_back();
            v.pos[0] = corner & 1u ? half : -half;
            v.pos[1] = y;
            v.pos[2] = z + (corner & 2u ? half : -half);
            v.colorRgba8 = 0xffffffffu;
        }
        asset.packedTriangles.push_back(backFacing ? 0x010200u : 0x020100u);
        asset.packedTriangles.push_back(backFacing ? 0x030201u : 0x020301u);
    }

    // Recreating a hardware device for each budget and Catch2 generator
    // can exhaust driver resources. Run the portable suite on WARP unless
    // the caller explicitly requests a real NVAPI validation run.
    ID3D11Device* RasterTestDevice()
    {
        static const auto device = [] {
            ComPtr<ID3D11Device> dev;
            ComPtr<ID3D11DeviceContext> ctx;
            if (GetEnvironmentVariableW(L"SNAN_REQUIRE_NVAPI", nullptr, 0)) {
                UINT flags = 0;
                REQUIRE(SUCCEEDED(CreateStandaloneDevice(flags, &dev, &ctx)));
            } else {
                REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                    D3D11_SDK_VERSION, &dev, nullptr, &ctx)));
            }
            REQUIRE(dev->GetFeatureLevel() >= D3D_FEATURE_LEVEL_11_0);
            return dev;
        }();
        return device.Get();
    }

    std::unique_ptr<D3D11NaniteRenderer> MakeRasterRenderer(std::uint32_t w, std::uint32_t h, bool indexed = true)
    {
        auto renderer = std::make_unique<D3D11NaniteRenderer>();
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.indexedObjects = indexed;
        std::string error;
        const bool initialized = renderer->Initialize(cfg, &error, RasterTestDevice());
        INFO(error);
        REQUIRE(initialized);
        return renderer;
    }

    void CheckRasterDepth(const std::vector<float>& reference, const std::vector<float>& actual)
    {
        REQUIRE(reference.size() == actual.size());
        const auto [a, b] = std::mismatch(reference.begin(), reference.end(), actual.begin(),
            [](float x, float y) { return std::isfinite(x) && std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y); });
        if (a != reference.end()) {
            const auto pixel = a - reference.begin();
            CAPTURE(pixel);
            CHECK(std::isfinite(*a));
            CHECK(std::bit_cast<std::uint32_t>(*a) == std::bit_cast<std::uint32_t>(*b));
        }
    }

    // Exercise shared edges and triangle indices above 63. Vertex
    // positions, UVs and cluster bounds describe a single continuous plane.
    void MakeRasterGrid(SnanAsset& asset, float half, bool backFacing = false, float x = 0.f, float z = 0.f)
    {
        const auto baseV = asset.vertices.size(), baseT = asset.packedTriangles.size();
        AddRefinementQuad(asset, 0, z, half, half * 1.42f, -1, FLT_MAX, backFacing);
        asset.vertices.resize(baseV);
        asset.packedTriangles.resize(baseT);
        auto& cluster = asset.clusters.back();
        cluster.center[0] = cluster.coneApex[0] = asset.groups.back().center[0] = x;
        cluster.aabbMin[0] = x - half;
        cluster.aabbMax[0] = x + half;
        cluster.vertexOffset = static_cast<unsigned>(baseV);
        cluster.triangleOffset = static_cast<unsigned>(baseT);
        constexpr unsigned side = 8;
        for (unsigned row = 0; row < side; ++row) {
            for (unsigned col = 0; col < side; ++col) {
                auto& v = asset.vertices.emplace_back();
                const float u = float(col) / (side - 1), t = float(row) / (side - 1);
                v.pos[0] = x + half * (2.f * u - 1.f);
                v.pos[2] = z + half * (2.f * t - 1.f);
                v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
                v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
                v.uvHalf = PackHalf2(u, t);
                v.colorRgba8 = 0xffffffffu;
                if (col + 1 == side || row + 1 == side) continue;
                const auto base = row * side + col;
                auto triangle = [&](unsigned a, unsigned b, unsigned c) {
                    if (backFacing) std::swap(b, c);
                    asset.packedTriangles.push_back(a | (b << 8) | (c << 16));
                };
                triangle(base, base + 1, base + side);
                triangle(base + 1, base + side + 1, base + side);
            }
        }
        cluster.packedCounts = PackClusterCounts(side * side, 2 * (side - 1) * (side - 1));
    }
}

TEST_CASE("Micro triangles keep their IDs and show the active rasterizer", "[stage1][gpu][sw-raster][raster-debug]")
{
    auto renderer = MakeRasterRenderer(481, 271);
    Scene scene;
    for (unsigned i = 0; i < 3; ++i) {
        auto& asset = scene.assets.emplace_back();
        auto& m = asset.materials.emplace_back();
        m.flags = kMaterialFlagDoubleSided | (i == 1 ? kMaterialFlagAlphaTest : 0u);
        m.baseColor[3] = 1.f;
        // Same projected box. Only the dense, opaque patch belongs in SW.
        if (i < 2) MakeRasterGrid(asset, 18.f);
        else AddRefinementQuad(asset, 0, 0, 18.f, 26.f, -1, FLT_MAX);
        scene.instances.push_back(PlaceInstance(i, i == 2 ? -160.f : i == 1 ? 160.f : 0.f, 0, 0, 0, 1));
    }
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    RenderSettings settings;
    settings.enableHiZ = false;
    for (auto mode : {DebugMode::Triangles, DebugMode::ClusterId, DebugMode::Raster}) {
        CAPTURE(int(mode));
        settings.debugMode = mode;
        settings.softwareRaster = false;
        std::vector<std::uint32_t> hw, sw;
        std::vector<float> reference, actual;
        REQUIRE(RenderAndRead(*renderer, camera, settings).DrawnClusters() == 3);
        REQUIRE(renderer->ReadbackColorRgba8(hw));
        REQUIRE(renderer->ReadbackDepth(reference));
        const auto center = hw.size() / 2;
        REQUIRE(reference[center] > 0.f);
        for (bool sm5 : {true, false}) {
            CAPTURE(sm5);
            settings.softwareRaster = true;
            settings.forceSm5Raster = sm5;
            const auto stats = RenderAndRead(*renderer, camera, settings);
            REQUIRE(stats.raw[kStatSoftwareTriangles] == 98);
            REQUIRE(stats.VisibleTriangles() == 198);
            REQUIRE(renderer->ReadbackColorRgba8(sw));
            REQUIRE(renderer->ReadbackDepth(actual));
            CheckRasterDepth(reference, actual);
            if (mode == DebugMode::Raster) {
                auto red = [](std::uint32_t c) { return c & 255u; };
                auto blue = [](std::uint32_t c) { return (c >> 16) & 255u; };
                CHECK(blue(hw[center]) > red(hw[center]));
                CHECK(red(sw[center]) > blue(sw[center]));
                // The alpha-tested and low-density patches must remain blue.
                for (int sign : {-1, 1}) {
                    std::size_t other = 0;
                    while (other < actual.size() && (actual[other] == 0 || sign * (int(other % 481) - 240) < 12)) ++other;
                    REQUIRE(other < actual.size());
                    CHECK(blue(sw[other]) > red(sw[other]));
                    CHECK(sw[other] == hw[other]);
                }
            } else {
                CHECK(ImageMismatch(hw, sw, 1) == 0.);
            }
        }
    }
}

TEST_CASE("Thin single-sided micro triangles cannot add a backface over an opaque surface",
          "[stage1][gpu][sw-raster][raster-winding]")
{
    constexpr unsigned w = 481, h = 271;
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    const float pixel = 2000.f * std::tan(camera.fovYRadians * .5f) / h;
    auto renderer = MakeRasterRenderer(w, h);
    Scene scene;
    for (unsigned i = 0; i < 3; ++i) {
        auto& asset = scene.assets.emplace_back();
        asset.materials.emplace_back().flags = i == 2 ? kMaterialFlagDoubleSided : 0u;
        MakeRasterGrid(asset, .45f * pixel, i != 0);
        // Flatten the grid to five subpixels. Some rows collapse after
        // snapping, and the remaining edges straddle a sample center.
        for (auto& v : asset.vertices) v.pos[2] *= .02f;
        scene.instances.push_back(PlaceInstance(i, (float(i) - 1.f) * 13.f * pixel, 0, 0, 0, 1));
    }
    auto& background = scene.assets.emplace_back();
    background.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    AddRefinementQuad(background, 0, 0, 36.f * pixel, 52.f * pixel, -1, FLT_MAX);
    for (float y : {100.f, 250.f})
        scene.instances.push_back(PlaceInstance(3, 0, y, 0, 0, 1));

    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    RenderSettings settings;
    settings.enableHiZ = false;
    settings.enableBackfaceCone = false;
    std::vector<float> reference, actual;
    REQUIRE(RenderAndRead(*renderer, camera, settings).DrawnClusters() == 5);
    REQUIRE(renderer->ReadbackDepth(reference));
    const auto center = reference.size() / 2;
    const float backgroundZ = reference[center + 3];
    REQUIRE(backgroundZ > 0.f);
    // One of the two single-sided patches and the two-sided patch face us.
    REQUIRE(std::count_if(reference.begin(), reference.end(), [=](float z) { return z > backgroundZ; }) == 2);
    for (bool sm5 : {true, false}) {
        CAPTURE(sm5);
        settings.forceSm5Raster = sm5;
        // A hardware frame clears the scheduling hint. The next two
        // frames then exercise per-pixel visibility and indexed coverage.
        settings.softwareRaster = false;
        REQUIRE(RenderAndRead(*renderer, camera, settings).rasterBackend == RasterBackend::Hardware);
        settings.softwareRaster = true;
        for (bool coverage : {false, true}) {
            CAPTURE(coverage);
            const auto stats = RenderAndRead(*renderer, camera, settings);
            REQUIRE(stats.valid);
            if (coverage) CHECK(stats.rasterBackend == RasterBackend::Coverage);
            else if (sm5) CHECK(stats.rasterBackend == RasterBackend::Sm5);
            else if (GetEnvironmentVariableW(L"SNAN_REQUIRE_NVAPI", nullptr, 0)) CHECK(stats.rasterBackend == RasterBackend::Nvapi);
            CHECK(stats.OverflowFlags() == 0);
            CHECK(stats.raw[kStatSoftwareTriangles] == 3u * 98u);
            REQUIRE(renderer->ReadbackDepth(actual));
            CheckRasterDepth(reference, actual);
        }
    }
}

TEST_CASE("Mixed coverage fits an exact index window and falls back one triangle beyond it",
          "[stage1][gpu][sw-raster][raster-coverage]")
{
    Scene scene;
    for (unsigned i = 0; i < 4; ++i) {
        auto& asset = scene.assets.emplace_back();
        auto& material = asset.materials.emplace_back();
        material.flags = kMaterialFlagDoubleSided | (i == 3 ? kMaterialFlagAlphaTest : 0u);
        material.baseColor[0] = i == 0 ? 1.f : 0.1f;
        material.baseColor[1] = i == 1 ? 1.f : 0.2f;
        material.baseColor[2] = i == 2 ? 1.f : 0.3f;
        material.baseColor[3] = 1.f;
        if (i < 2) MakeRasterGrid(asset, 18.f, i != 0);
        else {
            const float half = i == 2 ? 260.f : 38.f;
            AddRefinementQuad(asset, 0, 0, half, half * 1.42f, -1, FLT_MAX);
        }
    }
    scene.instances.push_back(PlaceInstance(0, -100, 0, 0, 0, 1));
    scene.instances.push_back(PlaceInstance(1, 100, 0, 0, 0, 1));
    scene.instances.push_back(PlaceInstance(2, 0, 120, 0, 0, 1));
    scene.instances.push_back(PlaceInstance(3, 165, -30, 0, 0, 1));
    // Separate 4-triangle view for the scheduling hint. Its tiny
    // opaque quad and regular cutout fit even the smallest window.
    scene.instances.push_back(PlaceInstance(2, -4000, 0, 0, 0, .004f));
    scene.instances.push_back(PlaceInstance(3, -4100, 0, 0, 0, 1));
    const auto partial = MakeCamera({-4000, -1000, 0}, {0, 1, 0});
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    const auto away = MakeCamera({0, -1000, 0}, {0, -1, 0});

    struct Budget { unsigned windows, triangles; bool live = false; };
    constexpr Budget budgets[] = {
        {1, 200}, {2, 400}, {2, 398}, {2, 274}, {2, 200}, {4, 201}, {8, 200},
        {1, 200, true}, {4, 201, true}
    };
    for (const auto budget : budgets) {
        CAPTURE(budget.windows, budget.triangles, budget.live);
        D3D11NaniteRenderer renderer;
        RendererConfig cfg;
        cfg.width = 481;
        cfg.height = 271;
        cfg.profileRaster = true;
        cfg.indexedObjects = true;
        cfg.nonblockingReadback = budget.live;
        cfg.compactWorkBuffers = budget.windows > 1;
        cfg.compactIndexWindows = budget.windows;
        cfg.visibleTriangleCapacity = budget.triangles;
        cfg.candidateCapacity = cfg.chunkCapacity = cfg.survivorCapacity = 64;
        std::string error;
        REQUIRE(renderer.Initialize(cfg, &error, RasterTestDevice()));
        REQUIRE(renderer.IndexedObjects());
        REQUIRE(renderer.IndexWindowCount() == budget.windows);
        REQUIRE(UploadScene(renderer, scene, &error));
        RenderSettings settings;
        settings.enableHiZ = false;
        settings.enableBackfaceCone = false;
        std::vector<float> reference, depth;
        std::vector<std::uint32_t> original, actual;
        REQUIRE(RenderAndRead(renderer, camera, settings).VisibleTriangles() == 200u);
        REQUIRE(renderer.ReadbackDepth(reference));
        REQUIRE(renderer.ReadbackColorRgba8(original));
        const auto center = reference.size() / 2;
        REQUIRE(reference[center] > 0.f);
        REQUIRE(*std::max_element(reference.begin(), reference.end()) > reference[center]);

        settings.softwareRaster = true;
        for (bool sm5 : {true, false}) {
            CAPTURE(sm5);
            settings.forceSm5Raster = sm5;
            // A hardware or empty previous frame has no density estimate.
            // The new view can split the alpha bucket, either grid or
            // both grids across the same physical index buffer.
            const auto start = RenderAndRead(renderer, partial, settings);
            REQUIRE(start.VisibleTriangles() == 4u);
            REQUIRE(start.raw[kStatSoftwareTriangles] == 2u);
            if (budget.live) {
                CHECK(start.rasterBackend == RasterBackend::Coverage);
                if (sm5) CHECK(renderer.VisibilityStorageBytes() == 0u);
            } else {
                CHECK(start.rasterBackend != RasterBackend::Coverage);
                if (sm5) CHECK(start.rasterBackend == RasterBackend::Sm5);
                else if (GetEnvironmentVariableW(L"SNAN_REQUIRE_NVAPI", nullptr, 0)) CHECK(start.rasterBackend == RasterBackend::Nvapi);
            }
            const auto mixed = RenderAndRead(renderer, camera, settings);
            REQUIRE(mixed.valid);
            const bool fits = cfg.PhysicalTriangleCapacity() >= 200u;
            CHECK(mixed.rasterBackend == (fits ? RasterBackend::Coverage : RasterBackend::Hardware));
            CHECK(mixed.raw[kStatSoftwareClusters] == (fits ? 2u : 0u));
            CHECK(mixed.raw[kStatSoftwareTriangles] == (fits ? 196u : 0u));
            CHECK(mixed.VisibleTriangles() == 200u);
            CHECK(mixed.OverflowFlags() == 0u);
            const auto timings = renderer.ReadbackLastFrameTimings();
            CHECK(timings.frameIndex == mixed.frameIndex);
            if (timings.valid) {
                const auto& pass = timings.raster;
                CHECK(pass.clearMs == 0.);
                CHECK(pass.replayMs == 0.);
                CHECK(pass.resolveMs == 0.);
                CHECK(pass.emptyMs == 0.);
                CHECK(std::abs(pass.hardware1Ms + pass.software1Ms - timings.phase1DrawMs) < 1e-9);
            }
            REQUIRE(renderer.ReadbackDepth(depth));
            REQUIRE(renderer.ReadbackColorRgba8(actual));
            CHECK(depth == reference);
            CHECK(ImageMismatch(original, actual, 1) == 0.);

            // A cold live view, even one falling back to all windows,
            // has used only the existing index buffer up to this point.
            if (budget.live && sm5) CHECK(renderer.VisibilityStorageBytes() == 0u);
            settings.debugMode = DebugMode::Raster;
            const auto overlay = RenderAndRead(renderer, camera, settings);
            CHECK(overlay.rasterBackend != RasterBackend::Coverage);
            if (sm5) CHECK(overlay.rasterBackend == RasterBackend::Sm5);
            else if (GetEnvironmentVariableW(L"SNAN_REQUIRE_NVAPI", nullptr, 0)) CHECK(overlay.rasterBackend == RasterBackend::Nvapi);
            // Raw UAVs are padded to 16 bytes. The two SM5 structured
            // buffers have exactly one element per pixel, even at odd sizes.
            const auto imageBytes = 8ull * cfg.width * cfg.height;
            const auto bytes = overlay.rasterBackend == RasterBackend::Nvapi ? (imageBytes + 15ull) & ~15ull : imageBytes;
            CHECK(renderer.VisibilityStorageBytes() == 16ull * cfg.survivorCapacity + bytes);
            CHECK(overlay.raw[kStatSoftwareTriangles] == 196u);
            settings.debugMode = DebugMode::Lit;
            const auto empty = RenderAndRead(renderer, away, settings);
            CHECK(empty.DrawnClusters() == 0);
            REQUIRE(renderer.ReadbackDepth(depth));
            CHECK(std::none_of(depth.begin(), depth.end(), [](float d) { return d != 0.f; }));
        }
    }
}

TEST_CASE("A sparse scheduling hint cannot hide geometry after a camera cut",
          "[stage1][gpu][sw-raster][raster-coverage]")
{
    Scene scene;
    for (unsigned i = 0; i < 2; ++i) {
        auto& asset = scene.assets.emplace_back();
        auto& material = asset.materials.emplace_back();
        material.flags = kMaterialFlagDoubleSided;
        material.baseColor[3] = 1.f;
        if (i == 0) MakeRasterGrid(asset, 16.f);
        else AddRefinementQuad(asset, 0, 0, 36.f, 52.f, -1, FLT_MAX);
        scene.instances.push_back(PlaceInstance(i, i == 0 ? -140.f : 140.f, 0, 0, 0, 1));
    }
    const auto both = MakeCamera({0, -1000, 0}, {0, 1, 0});
    auto grid = both;
    grid.position.x = -1000.f * std::tan(both.fovYRadians * .5f) * 481.f / 271.f;

    for (bool indexed : {false, true}) {
        CAPTURE(indexed);
        auto renderer = MakeRasterRenderer(481, 271, indexed);
        std::string error;
        REQUIRE(UploadScene(*renderer, scene, &error));
        RenderSettings settings;
        settings.enableHiZ = false;
        settings.enableBackfaceCone = false;
        settings.forceSm5Raster = true;
        std::vector<float> complete, left, depth;
        REQUIRE(RenderAndRead(*renderer, grid, settings).DrawnClusters() == 1u);
        REQUIRE(renderer->ReadbackDepth(left));
        REQUIRE(RenderAndRead(*renderer, both, settings).DrawnClusters() == 2u);
        REQUIRE(renderer->ReadbackDepth(complete));
        REQUIRE(std::count_if(left.begin(), left.end(), [](float z) { return z > 0.f; }) > 0);

        settings.softwareRaster = true;
        // The first frame after a cut still uses the previous density.
        // The second sees the new queue. Non-indexed draws always replay.
        auto check = [&](bool allVisible, bool sparseHint) {
            CAPTURE(allVisible, sparseHint);
            const auto stats = RenderAndRead(*renderer, allVisible ? both : grid, settings);
            REQUIRE(stats.valid);
            CHECK(stats.OverflowFlags() == 0u);
            CHECK(stats.DrawnClusters() == (allVisible ? 2u : 1u));
            CHECK(stats.raw[kStatSoftwareTriangles] == 98u);
            const bool coverage = indexed && sparseHint;
            CHECK(stats.rasterBackend == (coverage ? RasterBackend::Coverage : RasterBackend::Sm5));
            REQUIRE(renderer->ReadbackDepth(depth));
            const auto& expected = allVisible ? complete : left;
            REQUIRE(depth.size() == expected.size());
            CHECK(std::equal(depth.begin(), depth.end(), expected.begin(), [](float a, float b) {
                return (a > 0.f) == (b > 0.f);
            }));
            if (coverage) CHECK(depth == expected);
        };
        check(true, false);
        check(true, true);
        check(false, true);
        check(false, false);
        check(true, false);
        check(true, true);

        // A visible draw without micro triangles still provides a
        // density estimate. Do not alternate between an empty resolve
        // and an ordinary indexed draw as long as this view holds.
        auto large = both;
        large.position.x = -grid.position.x;
        for (unsigned i = 0; i < 3; ++i) {
            CAPTURE(i);
            const auto hwOnly = RenderAndRead(*renderer, large, settings);
            REQUIRE(hwOnly.valid);
            CHECK(hwOnly.classifiedForRaster);
            CHECK(hwOnly.DrawnClusters() == 1u);
            CHECK(hwOnly.raw[kStatSoftwareTriangles] == 0u);
            CHECK(hwOnly.OverflowFlags() == 0u);
            if (indexed) {
                CHECK(renderer->ActiveRasterBackend() == RasterBackend::Coverage);
                CHECK(hwOnly.rasterBackend == RasterBackend::Hardware);
            }
        }
        check(true, true);
    }
}

TEST_CASE("Indexed coverage preserves clipped, rotated grids at large world coordinates",
          "[stage1][gpu][sw-raster][raster-coverage]")
{
    constexpr unsigned w = 641, h = 359;
    auto renderer = MakeRasterRenderer(w, h);
    if (!renderer->IndexedObjects()) SKIP("Indexed geometry unavailable");
    const auto camera = MakeCamera({131072.f, -65536.f, 24576.f}, {0, 1, 0});
    const float pixel = 2000.f * std::tan(camera.fovYRadians * .5f) / h;
    Scene scene;
    for (unsigned i = 0; i < 5; ++i) {
        auto& asset = scene.assets.emplace_back();
        asset.materials.emplace_back().flags = i >= 2 ? kMaterialFlagDoubleSided : 0u;
        if (i < 4) MakeRasterGrid(asset, pixel, (i & 1) != 0u);
        else AddRefinementQuad(asset, 0, 0, 14.f * pixel, 20.f * pixel, -1, FLT_MAX);
    }
    // The outside rows and columns straddle the first and last sample.
    // Put a larger hardware surface behind each patch so a lost sample
    // is visible in D32 even when the binary coverage mask is unchanged.
    const auto& p = camera.position;
    for (unsigned i = 0; i < 13 * 9; ++i) {
        const float x = (float(i % 13) - 6.f) * (320.f / 6.f) * pixel;
        const float z = (float(i / 13) - 4.f) * (179.f / 4.f) * pixel;
        const float yaw = (float((i * 71) % 101) - 50.f) * .0314f;
        const float scale = .45f + float((i * 41) % 71) * .059f;
        scene.instances.push_back(PlaceInstance(i % 4, p.x + x, p.y + 1000, p.z + z, yaw, scale));
        scene.instances.push_back(PlaceInstance(4, p.x + 1.2f * x, p.y + 1200, p.z + 1.2f * z, 0, 1));
    }
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    RenderSettings settings;
    settings.enableHiZ = false;
    settings.enableBackfaceCone = false;
    settings.forceSm5Raster = true;
    std::vector<float> hw, mixed;
    for (float offset : {-.5f, -.00390625f, 0.f, .00390625f, .5f}) {
        CAPTURE(offset);
        auto view = camera;
        view.position.x += offset * pixel;
        view.position.z -= offset * pixel;
        settings.softwareRaster = false;
        const auto ordinary = RenderAndRead(*renderer, view, settings);
        REQUIRE(ordinary.valid);
        REQUIRE(ordinary.OverflowFlags() == 0u);
        REQUIRE(renderer->ReadbackDepth(hw));
        const auto behind = hw[hw.size() / 2 + 8];
        REQUIRE(behind > 0.f);
        REQUIRE(std::count_if(hw.begin(), hw.end(), [=](float z) { return z > behind * 1.05f; }) > 300);
        settings.softwareRaster = true;
        REQUIRE(RenderAndRead(*renderer, view, settings).rasterBackend == RasterBackend::Sm5);
        const auto filtered = RenderAndRead(*renderer, view, settings);
        REQUIRE(filtered.valid);
        REQUIRE(filtered.rasterBackend == RasterBackend::Coverage);
        CHECK(filtered.raw[kStatSoftwareClusters] > 50u);
        CHECK(filtered.OverflowFlags() == 0u);
        CHECK(filtered.VisibleTriangles() == ordinary.VisibleTriangles());
        REQUIRE(renderer->ReadbackDepth(mixed));
        CHECK(mixed == hw);
    }
}

TEST_CASE("Competing nearer samples and exact ties agree on depth and identity", "[stage1][gpu][sw-raster][raster-contention]")
{
    auto renderer = MakeRasterRenderer(481, 271, false);
    Scene scene;
    for (unsigned i = 0; i < 2; ++i) {
        auto& asset = scene.assets.emplace_back();
        auto& m = asset.materials.emplace_back();
        m.flags = kMaterialFlagDoubleSided;
        m.baseColor[0] = i ? 0.f : 1.f;
        m.baseColor[1] = i ? 1.f : 0.f;
        MakeRasterGrid(asset, 16.f, true);
    }
    // Distribute equal winners across many thread groups. The first near
    // instance is green, even though lower numbered red instances also cover it.
    for (unsigned i = 0; i < 769; ++i) {
        const bool nearPlane = i % 31 == 7;
        const auto y = nearPlane ? 0.f : 2.f + float((i * 37) % 97);
        scene.instances.push_back(PlaceInstance(i == 7 ? 1 : 0, 0, y, 0, 0, 1));
    }
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    RenderSettings settings;
    settings.softwareRaster = true;
    settings.enableHiZ = false;
    std::vector<std::uint32_t> reference, color;
    std::vector<float> z, depth;
    for (int i = 0; i < 18; ++i) {
        CAPTURE(i);
        settings.forceSm5Raster = i % 3 != 2;
        const auto stats = RenderAndRead(*renderer, camera, settings);
        REQUIRE(stats.raw[kStatSoftwareClusters] == scene.instances.size());
        REQUIRE(renderer->ReadbackColorRgba8(color));
        REQUIRE(renderer->ReadbackDepth(depth));
        const auto center = color[color.size()/2];
        REQUIRE(((center >> 8) & 255u) > (center & 255u));
        if (i == 0) {
            reference = color;
            z = depth;
        }
        CHECK(color == reference);
        CHECK(depth == z);
    }
}

TEST_CASE("Software raster covers every group on both sides of the dispatch row limit", "[stage1][gpu][sw-raster][raster-dispatch]")
{
    constexpr unsigned extent = 258;
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    const float pixel = 2000.f * std::tan(camera.fovYRadians * .5f) / extent;
    auto renderer = MakeRasterRenderer(extent, extent);
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    MakeRasterGrid(asset, pixel * .4f);
    // One disjoint, centered sample per group. A missing or repeated row
    // changes the number of nonzero pixels even with unordered cull output.
    for (unsigned i = 0; i < 65536; ++i) {
        const float x = (float(i % 256) - 127.5f) * pixel;
        const float z = (float(i / 256) - 127.5f) * pixel;
        scene.instances.push_back(PlaceInstance(0, x, 0, z, 0, 1));
    }
    RenderSettings settings;
    settings.enableHiZ = false;
    settings.softwareRaster = true;
    std::string error;
    std::vector<float> depth;
    for (unsigned count : {65536u, 65535u}) {
        CAPTURE(count);
        scene.instances.resize(count);
        REQUIRE(UploadScene(*renderer, scene, &error));
        for (bool sm5 : {true, false}) {
            CAPTURE(sm5);
            settings.forceSm5Raster = sm5;
            const auto stats = RenderAndRead(*renderer, camera, settings);
            REQUIRE(stats.OverflowFlags() == 0);
            REQUIRE(stats.raw[kStatSoftwareClusters] == count);
            REQUIRE(renderer->ReadbackDepth(depth));
            CHECK(std::count_if(depth.begin(), depth.end(), [](float z) { return z > 0; }) == count);
        }
    }
}

TEST_CASE("Visibility from moving and empty views never survives a frame boundary", "[stage1][gpu][sw-raster][raster-history]")
{
    auto renderer = MakeRasterRenderer(321, 189);
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    MakeRasterGrid(asset, 21.f);
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0, 1));
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    RenderSettings settings;
    settings.enableHiZ = false;
    const Camera views[]{MakeCamera({-200, -1000, 0}, {0, 1, 0}),
                         MakeCamera({200, -1050, 0}, {0, 1, 0}),
                         MakeCamera({0, -1000, 0}, {0, -1, 0})};
    std::vector<float> reference[3], depth;
    for (unsigned i = 0; i < 3; ++i) {
        REQUIRE(RenderAndRead(*renderer, views[i], settings).DrawnClusters() == (i != 2 ? 1u : 0u));
        REQUIRE(renderer->ReadbackDepth(reference[i]));
    }
    REQUIRE(reference[0] != reference[1]);
    settings.softwareRaster = true;
    for (bool sm5 : {true, false, true}) {
        settings.forceSm5Raster = sm5;
        for (unsigned frame = 0; frame < 34; ++frame) {
            const unsigned i = (frame / 4 + frame) % 3;
            CAPTURE(sm5, frame, i);
            auto stats = RenderAndRead(*renderer, views[i], settings);
            REQUIRE(stats.raw[kStatSoftwareClusters] == (i != 2 ? 1u : 0u));
            REQUIRE(renderer->ReadbackDepth(depth));
            CheckRasterDepth(reference[i], depth);
        }
    }
}

TEST_CASE("Hybrid D32 coverage, HW cutouts and phase-two disocclusion", "[stage1][gpu][sw-raster]")
{
    const bool forceSm5 = GENERATE(true, false);
    CAPTURE(forceSm5);
    constexpr UINT w = 481, h = 271;
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    auto renderer = MakeRasterRenderer(w, h);
    Scene scene;
    auto quad = [&](float half, unsigned flags, float red, float green) {
        auto& asset = scene.assets.emplace_back();
        auto& m = asset.materials.emplace_back();
        m.flags = flags;
        m.baseColor[0] = red;
        m.baseColor[1] = green;
        m.baseColor[2] = 0.15f;
        m.baseColor[3] = 1.f;
        if (!flags) MakeRasterGrid(asset, half);
        else AddRefinementQuad(asset, 0, 0, half, half * 1.42f, -1, FLT_MAX);
        for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
    };
    quad(22.f, 0, 1.f, 0.1f);
    quad(200.f, kMaterialFlagDoubleSided, 0.1f, 0.1f);
    quad(8.f, kMaterialFlagDoubleSided | kMaterialFlagAlphaTest, 0.1f, 1.f);
    // Shared edges and a half-pixel center at an odd resolution. The cutout
    // covers a portion of the software quad and a second copy lies behind it.
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0, 1));
    scene.instances.push_back(PlaceInstance(1, 0, 500, 0, 0, 1));
    scene.instances.push_back(PlaceInstance(2, 12, -50, 0, 0, 1));
    scene.instances.push_back(PlaceInstance(0, 0, 250, 0, 0, 0.25f));
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    std::vector<float> referenceZ, actualZ;
    std::vector<std::uint32_t> reference, actual;
    RenderSettings settings;
    settings.enableHiZ = false;
    REQUIRE(RenderAndRead(*renderer, camera, settings).DrawnClusters() == 4);
    REQUIRE(renderer->ReadbackDepth(referenceZ));
    REQUIRE(renderer->ReadbackColorRgba8(reference));
    settings.softwareRaster = true;
    settings.forceSm5Raster = forceSm5;
    const auto mixed = RenderAndRead(*renderer, camera, settings);
    if (forceSm5) REQUIRE_FALSE(renderer->UsingNvapiRaster());
    else CheckRequiredNvapi(*renderer);
    REQUIRE(mixed.raw[kStatSoftwareClusters] == 2);
    REQUIRE(mixed.raw[kStatSoftwareTriangles] == 196);
    REQUIRE(mixed.VisibleTriangles() == 200);
    auto compare = [&] {
        REQUIRE(renderer->ReadbackDepth(actualZ));
        REQUIRE(renderer->ReadbackColorRgba8(actual));
        CHECK(ImageMismatch(reference, actual, 1) == 0.);
        double maxDepthError = 0.;
        for (std::size_t i = 0; i < actualZ.size(); ++i)
            maxDepthError = std::max(maxDepthError, std::abs(double(actualZ[i]) - referenceZ[i]));
        CHECK(maxDepthError < 1e-7);
    };
    compare();
    settings.enableHiZ = true;
    const auto occluded = RenderAndRead(*renderer, camera, settings, 3);
    CHECK(occluded.raw[kStatSoftwareClusters] == 1);
    compare();
    // A live switch keeps the same device, scene and two-phase Hi-Z history.
    // The first frame after each switch must use the new path, even on replay.
    const bool nvapi = mixed.rasterBackend == RasterBackend::Nvapi;
    for (bool hybrid : {false, true, false, true}) {
        settings.softwareRaster = hybrid;
        const auto toggled = RenderAndRead(*renderer, camera, settings);
        CHECK(renderer->UsingNvapiRaster() == (hybrid && nvapi));
        CHECK(toggled.raw[kStatSoftwareTriangles] == (hybrid ? occluded.raw[kStatSoftwareTriangles] : 0u));
        CHECK(toggled.VisibleTriangles() == occluded.VisibleTriangles());
        CHECK(toggled.OverflowFlags() == 0);
        compare();
    }
    // Force previous-frame offscreen deferrals. Phase two uses hardware even
    // for the dense grid. It must recover all the previously hidden samples.
    RenderAndRead(*renderer, MakeCamera({0, -1000, 0}, {0, -1, 0}), settings);
    const auto rescued = RenderAndRead(*renderer, camera, settings);
    CHECK(rescued.Phase2RescuedClusters() > 0);
    CHECK(rescued.raw[kStatSoftwareClusters] == 0);
    compare();
    settings.enableHiZ = false;
    settings.debugMode = DebugMode::Triangles;
    settings.softwareRaster = false;
    RenderAndRead(*renderer, camera, settings);
    REQUIRE(renderer->ReadbackColorRgba8(reference));
    REQUIRE(std::set<std::uint32_t>(reference.begin(), reference.end()).size() >= 5);
    settings.softwareRaster = true;
    REQUIRE(RenderAndRead(*renderer, camera, settings).raw[kStatSoftwareClusters] == 2);
    REQUIRE(renderer->ReadbackColorRgba8(actual));
    CHECK(ImageMismatch(reference, actual, 1) == 0.);
    settings.reverseZ = false;
    CHECK(RenderAndRead(*renderer, camera, settings).raw[kStatSoftwareClusters] == 0);
}

TEST_CASE("Live inspection preserves lit pixels and blends only visible meshlets", "[stage1][gpu][inspection]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const UINT flags = test::MakeDevice(dev, ctx);
    constexpr UINT w = 480, h = 270;
    auto hdr = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto target = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    auto depth = MakeDepthTarget(dev.Get(), w, h);
    auto post = MakeDepthTarget(dev.Get(), w, h);
    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    std::string err;
    REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    Scene scene;
    {
        auto& asset = scene.assets.emplace_back();
        asset.materials.emplace_back();
        // Dense micro-grid so the foreground object routes through SW raster / VisResolve inspection too.
        MakeRasterGrid(asset, 24.f);
    }
    {
        auto& asset = scene.assets.emplace_back();
        asset.materials.emplace_back();
        AddRefinementQuad(asset, 0, 0, 250.f, 250.f * 1.42f, -1, FLT_MAX);
        for (auto& vertex : asset.vertices) vertex.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
    }
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0, 1));
    scene.instances.push_back(PlaceInstance(1, 0, 500, 0, 0, 1));
    REQUIRE(UploadScene(r, scene, &err));
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {0, -1000, 0};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0,1,0,0), XMVectorSet(0,0,1,0));
    const auto proj = XMMatrixPerspectiveFovRH(XM_PI / 3.f, float(w) / h, 10.f, 100000.f);
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 10;
    p.zFar = 100000;
    p.skyAmbient = p.groundAmbient = {.1f, .15f, .2f};
    p.mainRTV = hdr.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.enableHiZ = false;
    p.inspectAtPresent = true;
    std::vector<std::uint32_t> reference;
    auto render = [&](DebugMode mode, float split, float width) {
        p.debugMode = mode;
        p.debugSplit = split;
        p.debugSplitFeatherPx = width;
        ++p.mainFrameNumber;
        const float zero[4]{};
        ctx->ClearState();
        ctx->ClearRenderTargetView(hdr.rtv.Get(), zero);
        for (auto* z : {depth.dsv.Get(), post.dsv.Get()})
            ctx->ClearDepthStencilView(z, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);
        REQUIRE(r.RenderIntoExternalTargets(p));
        const auto sceneColor = ReadTexels32(dev.Get(), ctx.Get(), hdr.tex.Get());
        if (mode == DebugMode::Lit) reference = sceneColor;
        else CHECK(std::ranges::equal(sceneColor, reference));
        // Simulate grading into a different framebuffer. Neither sky nor lit
        // samples may be overwritten with the ungraded intermediate color.
        const float graded[4]{.07f, .13f, .19f, .35f};
        ctx->ClearRenderTargetView(target.rtv.Get(), graded);
        CHECK_FALSE(r.DrawInspection(target.rtv.Get(), p.mainFrameNumber - 1));
        const bool shown = r.DrawInspection(target.rtv.Get(), p.mainFrameNumber);
        REQUIRE(shown == (mode != DebugMode::Lit && split < 1.f));
        CHECK_FALSE(r.DrawInspection(target.rtv.Get(), p.mainFrameNumber));
        return ReadTexels32(dev.Get(), ctx.Get(), target.tex.Get());
    };
    const auto center = w * (h / 2) + w / 2;
    for (bool software : {false, true}) {
        CAPTURE(software);
        p.softwareRaster = software;
        p.repairWaterHorizon = software;
        p.postZCopyDSV = software ? post.dsv.Get() : nullptr;
        const auto lit = render(DebugMode::Lit, 0, 0);
        const auto full = render(DebugMode::Triangles, 0, 80);
        if (software) CHECK(r.ReadbackLastFrameStats().raw[kStatSoftwareTriangles] > 0);
        REQUIRE(full[center] != lit[center]);
        CHECK(full[0] == lit[0]);
        const auto allLit = render(DebugMode::Triangles, 1.f, 80);
        CHECK(std::ranges::equal(allLit, lit));
        const auto hard = render(DebugMode::Triangles, .5f, 0);
        CHECK(hard[w / 2 - 1] != lit[w / 2 - 1]);
        CHECK(hard[w / 2] != lit[w / 2]);
        CHECK(hard[w / 2 + 1] == lit[w / 2 + 1]);
        CHECK(hard[center - 2] == lit[center - 2]);
        CHECK(hard[center + 2] == full[center + 2]);
        const auto fade = render(DebugMode::Triangles, .5f, 32);
        CHECK(fade[center - 17] == lit[center - 17]);
        CHECK(fade[center + 17] == full[center + 17]);
        CHECK(fade[center] != lit[center]);
        CHECK(fade[center] != full[center]);
        CHECK((fade[center] >> 24) == (lit[center] >> 24));
        for (unsigned i = 1; i <= 6; ++i) {
            CAPTURE(i);
            const auto other = render(DebugMode(i), .5f, 0);
            CHECK(other[center - 4] == lit[center - 4]);
            CHECK(other[center + 4] != lit[center + 4]);
        }
    }
    CheckNoDebugMessages(r, flags != 0);
}

TEST_CASE("Perspective gradients select the same atlas mip on a tilted quad", "[stage1][gpu][sw-raster][materials]")
{
    auto r = MakeRasterRenderer(321, 189);
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    // Preserve the original footprint and [0,1] UV gradient with four dense
    // clusters. Adjacent pixels can now change both triangle and cluster.
    for (float z : {-35.f, 35.f})
        for (float x : {-35.f, 35.f})
            MakeRasterGrid(asset, 35.f, false, x, z);
    for (auto& v : asset.vertices)
        v.uvHalf = PackHalf2((v.pos[0] + 70.f) / 140.f, (v.pos[2] + 70.f) / 140.f);
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0.62f, 1.f));
    scene.assetDiffuseSlices = {{1}};
    std::string error;
    REQUIRE(UploadScene(*r, scene, &error));

    // Give every level a distinct color. A derivative crossing a visibility
    // edge would read a completely different level at the silhouette.
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = desc.Height = 64;
    desc.MipLevels = 7;
    desc.ArraySize = 2;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<std::uint32_t> data[7];
    D3D11_SUBRESOURCE_DATA initial[14]{};
    for (unsigned mip = 0; mip < 7; ++mip) {
        const auto size = 64u >> mip;
        data[mip].assign(size * size, 0xff000000u | (mip * 40u) | ((6u - mip) * 40u << 8));
        initial[mip] = initial[7 + mip] = {data[mip].data(), size * 4, 0};
    }
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&desc, initial, &tex)));
    REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(tex.Get(), nullptr, &srv)));
    r->SetDiffuseAtlas(srv.Get());
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    RenderSettings settings;
    settings.enableHiZ = false;
    std::vector<float> hwZ, swZ;
    std::vector<std::uint32_t> hw, sw;
    REQUIRE(RenderAndRead(*r, camera, settings).VisibleTriangles() == 392);
    REQUIRE(r->ReadbackColorRgba8(hw));
    REQUIRE(r->ReadbackDepth(hwZ));
    settings.softwareRaster = true;
    REQUIRE(RenderAndRead(*r, camera, settings).raw[kStatSoftwareTriangles] == 392);
    REQUIRE(r->ReadbackColorRgba8(sw));
    REQUIRE(r->ReadbackDepth(swZ));
    CHECK(ImageMismatch(hw, sw, 2) == 0.);
    REQUIRE(std::count_if(hwZ.begin(), hwZ.end(), [](float z) { return z > 0; }) > 300);
    double worst = 0;
    for (std::size_t i = 0; i < hwZ.size(); ++i)
        worst = std::max(worst, std::abs(double(hwZ[i]) - swZ[i]));
    CHECK(worst < 5e-7);

    // A dense single cluster straddling the near plane must still clip
    // in fixed function, even though its projected extent would fit.
    asset = {};
    asset.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    MakeRasterGrid(asset, 35.f);
    scene.instances[0] = PlaceInstance(0, 0, -990, 0, 0.62f, 0.01f);
    REQUIRE(UploadScene(*r, scene, &error));
    const auto clipped = RenderAndRead(*r, camera, settings);
    CHECK(clipped.DrawnClusters() == 1);
    CHECK(clipped.raw[kStatSoftwareClusters] == 0);
}

TEST_CASE("Cooked Tamriel meshes resolve into borrowed color, normal and depth targets", "[stage2][gpu][sw-raster][external][corpus]")
{
    namespace fs = std::filesystem;
    const auto meshes = fs::path(PROJECT_ROOT) / "out/build/stage2_pipeline/tamriel_cache/meshes";
    if (!fs::is_directory(meshes)) SKIP("Cooked Tamriel cache not present");
    Scene scene;
    std::set<fs::path> files;
    for (const auto& file : fs::directory_iterator(meshes))
        if (file.path().extension() == ".snan") files.insert(file.path());
    for (const auto& file : files) {
        SnanAsset asset;
        if (!LoadSnanFile(file, asset) || asset.clusters.empty() || asset.boundingSphere[3] <= 0) continue;
        const auto i = static_cast<unsigned>(scene.assets.size());
        const auto& center = asset.boundingSphere;
        const float scale = 48.f / center[3];
        scene.instances.push_back(PlaceInstance(i, (float(i%16)-7.5f)*132.f - center[0]*scale, -center[1]*scale,
            (float(i/16)-3.5f)*132.f - center[2]*scale, 0, scale));
        scene.assets.emplace_back(std::move(asset));
        if (scene.assets.size() == 128) break;
    }
    REQUIRE(scene.assets.size() == 128);
    ComPtr<ID3D11Device> dev = RasterTestDevice();
    ComPtr<ID3D11DeviceContext> ctx;
    dev->GetImmediateContext(&ctx);
    ctx->ClearState();
    constexpr UINT w = 640, h = 320;
    auto color = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    auto normal = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    auto depth = MakeDepthTarget(dev.Get(), w, h);
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.visibilityOnly = true; // Compare the two actual visibility implementations.
    std::string err;
    REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    REQUIRE(UploadScene(renderer, scene, &err));
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0,1,0,0), XMVectorSet(0,0,1,0));
    const auto proj = XMMatrixPerspectiveFovRH(XM_PI / 3.f, 2.f, 10.f, 100000.f);
    p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {0, -1000, 0};
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 10;
    p.zFar = 100000;
    p.skyAmbient = {0.7f, 0.7f, 0.7f};
    p.groundAmbient = {0.3f, 0.3f, 0.3f};
    p.mainRTV = color.rtv.Get();
    p.normalRTV = normal.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.sceneDepthHiZ = true;
    auto capture = [&](bool software, std::vector<float>& z, std::vector<std::uint32_t>& normals) {
        renderer.InvalidateHiZHistory();
        const float zero[4]{};
        ctx->ClearRenderTargetView(color.rtv.Get(), zero);
        ctx->ClearRenderTargetView(normal.rtv.Get(), zero);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);
        p.softwareRaster = software;
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        auto stats = renderer.ReadbackLastFrameStats();
        REQUIRE(stats.valid);
        REQUIRE(stats.OverflowFlags() == 0);
        if (software) REQUIRE(stats.raw[kStatSoftwareClusters] > 50);
        REQUIRE(renderer.ReadbackDepth(z));
        normals = ReadTexels32(dev.Get(), ctx.Get(), normal.tex.Get());
        return ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
    };
    std::vector<float> hwZ, swZ;
    std::vector<std::uint32_t> hwN, swN;
    const auto hw = capture(false, hwZ, hwN);
    p.forceSm5Raster = true;
    const auto sw = capture(true, swZ, swN);
    REQUIRE_FALSE(renderer.UsingNvapiRaster());
    p.forceSm5Raster = false;
    std::vector<float> autoZ;
    std::vector<std::uint32_t> autoN;
    const auto automatic = capture(true, autoZ, autoN);
    if (GetEnvironmentVariableW(L"SNAN_REQUIRE_NVAPI", nullptr, 0)) CHECK(renderer.UsingNvapiRaster());
    CHECK(autoZ == swZ);
    CHECK(automatic == sw);
    CHECK(autoN == swN);
    std::size_t covered = 0, different = 0;
    double depthError = 0;
    for (std::size_t i = 0; i < hwZ.size(); ++i) {
        covered += hwZ[i] > 0;
        different += (hwZ[i] > 0) != (swZ[i] > 0);
        if (hwZ[i] > 0 && swZ[i] > 0) depthError += std::abs(double(hwZ[i]) - swZ[i]);
    }
    REQUIRE(covered > 1000);
    const double rgbDiff = ImageMismatch(hw, sw) * double(hw.size()) / double(covered);
    const double normalDiff = ImageMismatch(hwN, swN) * double(hw.size()) / double(covered);
    std::printf("[sw corpus] %zu covered, %zu coverage differences, mean depth %.9g, RGB >3 %.5f%%, normals >3 %.5f%%\n",
                covered, different, depthError / double(covered), rgbDiff * 100., normalDiff * 100.);
    CHECK(different * 1000 < covered);
    CHECK(depthError / double(covered) < 1e-6);
    CHECK(rgbDiff < 0.01);
    CHECK(normalDiff < 0.01);
    ctx->ClearState();
}

TEST_CASE("Raster subpasses partition draws and the empty control leaves D32 intact", "[stage1][gpu][sw-raster][benchmark-samples]")
{
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = 481;
    cfg.height = 271;
    cfg.profileRaster = true;
    std::string error;
    REQUIRE(renderer.Initialize(cfg, &error, RasterTestDevice()));
    Scene scene;
    auto& mesh = scene.assets.emplace_back();
    mesh.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    MakeRasterGrid(mesh, 18.f);
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0, 1));
    REQUIRE(UploadScene(renderer, scene, &error));
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    RenderSettings settings;
    std::vector<float> reference, depth;
    REQUIRE(RenderAndRead(renderer, camera, settings).DrawnClusters() == 1);
    REQUIRE(renderer.ReadbackDepth(reference));
    REQUIRE(reference[reference.size() / 2] > 0);
    for (bool hiz : {false, true}) {
        for (bool sm5 : {true, false}) {
            CAPTURE(hiz, sm5);
            settings.enableHiZ = hiz;
            settings.softwareRaster = true;
            settings.forceSm5Raster = sm5;
            renderer.InvalidateHiZHistory();
            GpuPassTimings t;
            for (int attempt = 0; attempt < 4 && !t.valid; ++attempt) {
                const auto frame = RenderAndRead(renderer, camera, settings, 2);
                REQUIRE(frame.raw[kStatSoftwareClusters] == 1);
                t = renderer.ReadbackLastFrameTimings();
                REQUIRE(t.frameIndex == frame.frameIndex);
            }
            REQUIRE(t.valid);
            const auto& p = t.raster;
            CHECK(p.clearMs <= t.phase1CullMs);
            CHECK(std::abs(p.hardware1Ms + p.software1Ms + p.hardware2Ms + p.software2Ms +
                p.replayMs + p.resolveMs - t.phase1DrawMs - t.phase2DrawMs) < 1e-9);
            CHECK(p.software2Ms == 0.0);
            if (renderer.UsingNvapiRaster()) CHECK(p.replayMs == 0.0);
            REQUIRE(renderer.ReadbackDepth(depth));
            CheckRasterDepth(reference, depth);
        }
    }
    // The oldest submission must remain readable until its slot is reused.
    // Alternate paths to catch stale data leaking from a different slot.
    const auto before = renderer.ReadbackLastFrameStats().frameIndex;
    GpuFrameStats frame;
    GpuPassTimings timings;
    CHECK_FALSE(renderer.ReadbackFrame(before + 1, frame, timings));
    for (unsigned i = 0; i < kQueryRingSize; ++i) {
        settings.softwareRaster = (i & 1u) != 0;
        renderer.RenderFrame(camera, settings);
    }
    CHECK_FALSE(renderer.ReadbackFrame(before, frame, timings));
    for (unsigned i = 0; i < kQueryRingSize; ++i) {
        REQUIRE(renderer.ReadbackFrame(before + 1 + i, frame, timings));
        CHECK(frame.frameIndex == before + 1 + i);
        CHECK(frame.raw[kStatSoftwareClusters] == (i & 1u));
        if (timings.valid) CHECK(timings.frameIndex == frame.frameIndex);
    }
    renderer.RenderFrame(camera, settings);
    CHECK_FALSE(renderer.ReadbackFrame(before + 1, frame, timings));
    CHECK_FALSE(frame.valid);
    CHECK_FALSE(timings.valid);
    REQUIRE(renderer.ReadbackFrame(before + 2, frame, timings));
}

TEST_CASE("Dense subpixel grid covers the same samples across both DAG cuts", "[stage1][gpu][sw-raster][perf]")
{
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = 1920;
    cfg.height = 1080;
    cfg.compactWorkBuffers = true;
    cfg.compactIndexWindows = 4;
    cfg.visibleTriangleCapacity = 4u << 20;
    std::string error;
    REQUIRE(renderer.Initialize(cfg, &error, RasterTestDevice()));
    const auto scene = BuildMicroTriangleScene();
    REQUIRE(UploadScene(renderer, scene, &error));
    const auto camera = CameraFromScene(scene);
    RenderSettings settings;
    for (float threshold : {2.f, 1.f}) {
        CAPTURE(threshold);
        settings.errorThresholdPx = threshold;
        std::vector<float> hwZ, swZ;
        std::vector<std::uint32_t> hw, sw;
        settings.softwareRaster = false;
        const auto baseline = RenderAndRead(renderer, camera, settings, 3);
        const auto hwTime = renderer.ReadbackLastFrameTimings();
        REQUIRE(renderer.ReadbackDepth(hwZ));
        REQUIRE(renderer.ReadbackColorRgba8(hw));
        settings.softwareRaster = true;
        settings.forceSm5Raster = true;
        const auto hybrid = RenderAndRead(renderer, camera, settings, 3);
        REQUIRE_FALSE(renderer.UsingNvapiRaster());
        const auto dispatches = renderer.ComputeDispatchesLastFrame();
        const auto swTime = renderer.ReadbackLastFrameTimings();
        REQUIRE(renderer.ReadbackDepth(swZ));
        REQUIRE(renderer.ReadbackColorRgba8(sw));
        REQUIRE(baseline.OverflowFlags() == 0);
        REQUIRE(hybrid.OverflowFlags() == 0);
        REQUIRE(hybrid.raw[kStatSoftwareTriangles] == baseline.VisibleTriangles());
        REQUIRE(hybrid.raw[kStatSoftwareClusters] > 32768);
        settings.forceSm5Raster = false;
        const auto automatic = RenderAndRead(renderer, camera, settings, 3);
        REQUIRE(automatic.OverflowFlags() == 0);
        REQUIRE(automatic.raw[kStatSoftwareTriangles] == hybrid.raw[kStatSoftwareTriangles]);
        CheckRequiredNvapi(renderer);
        CHECK(renderer.ComputeDispatchesLastFrame() + unsigned(renderer.UsingNvapiRaster()) == dispatches);
        std::vector<float> autoZ;
        std::vector<std::uint32_t> autoColor;
        REQUIRE(renderer.ReadbackDepth(autoZ));
        REQUIRE(renderer.ReadbackColorRgba8(autoColor));
        CHECK(autoZ == swZ);
        CHECK(autoColor == sw);
        REQUIRE(baseline.VisibleTriangles() > (threshold == 1.f ? 3000000u : 1000000u));
        std::size_t covered = 0, coverageError = 0;
        double worst = 0;
        for (std::size_t i = 0; i < hwZ.size(); ++i) {
            covered += hwZ[i] != 0;
            coverageError += (hwZ[i] == 0) != (swZ[i] == 0);
            worst = std::max(worst, std::abs(double(hwZ[i]) - swZ[i]));
        }
        const double mismatch = ImageMismatch(hw, sw, 1);
        std::printf("[micro] %.1f px, %u triangles, %zu covered, %zu coverage differences, max depth %.9g, "
                    "RGB >1 %.6f%%, last frame HW %.3f / hybrid %.3f ms\n",
            threshold, baseline.VisibleTriangles(), covered, coverageError, worst, mismatch*100., hwTime.totalMs, swTime.totalMs);
        CHECK(covered > hwZ.size() * 99 / 100);
        CHECK(coverageError == 0);
        CHECK(worst < 1e-7);
        CHECK(mismatch == 0.);
    }
}

TEST_CASE("Equal-depth software ties use stable instance identity", "[stage1][gpu][sw-raster]")
{
    auto renderer = MakeRasterRenderer(319, 179, false);
    Scene scene;
    for (unsigned i = 0; i < 2; ++i) {
        auto& asset = scene.assets.emplace_back();
        auto& m = asset.materials.emplace_back();
        m.flags = kMaterialFlagDoubleSided;
        m.baseColor[0] = i ? 0.f : 1.f;
        m.baseColor[1] = i ? 1.f : 0.f;
        MakeRasterGrid(asset, 22.f, true);
    }
    for (unsigned i = 0; i < 257; ++i)
        scene.instances.push_back(PlaceInstance(i % 2, 0, 0, 0, 0, 1));
    std::string error;
    REQUIRE(UploadScene(*renderer, scene, &error));
    RenderSettings settings;
    settings.softwareRaster = true;
    settings.enableHiZ = false;
    std::vector<std::uint32_t> reference;
    for (int i = 0; i < 12; ++i) {
        settings.forceSm5Raster = i == 0;
        auto stats = RenderAndRead(*renderer, MakeCamera({0, -1000, 0}, {0, 1, 0}), settings);
        REQUIRE(stats.raw[kStatSoftwareClusters] == 257);
        std::vector<std::uint32_t> pixels;
        REQUIRE(renderer->ReadbackColorRgba8(pixels));
        const auto center = pixels[pixels.size()/2];
        CHECK((center & 255u) > ((center >> 8) & 255u));
        if (i == 0) reference = pixels;
        CHECK(pixels == reference);
    }
}

TEST_CASE("Stage2d: a hidden coarse cluster can refine beyond an occluder", "[stage2d][gpu][streaming][refine-edge]")
{
    const bool reverse = GENERATE(false, true);
    CAPTURE(reverse);
    constexpr unsigned w = 481, h = 271;
    const auto camera = MakeCamera({ 0, -1000, 0 }, { 0, 1, 0 });
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    // The front wall hides both coarse quads. One fine quad extends past
    // the wall. The other fine group fits entirely inside its silhouette.
    AddRefinementQuad(asset, -200, 0, 160, 230, -1, 1.e20f);
    AddRefinementQuad(asset, 0, 0, 300, 430, -1, 90);
    AddRefinementQuad(asset, 0, 0, 20, 430, 1, 1.e20f);
    AddRefinementQuad(asset, 40, 0, 24, 35, -1, 12);
    AddRefinementQuad(asset, 40, 0, 18, 35, 3, 1.e20f);
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0, 1));
    std::string error;
    RenderSettings s;
    s.reverseZ = reverse;
    s.enableHiZ = true;
    s.errorThresholdPx = 1.f;
    bool debug = false;
    auto ref = MakeStreamingRenderer(w, h, 0, debug);
    REQUIRE(UploadScene(*ref, scene, &error));
    const auto full = RenderAndRead(*ref, camera, s, 3);
    REQUIRE(full.VisibleTriangles() == 4u);
    std::vector<std::uint32_t> reference, coarse, streamed;
    REQUIRE(ref->ReadbackColorRgba8(reference));
    CheckNoDebugMessages(*ref, debug);
    ref.reset();

    auto r = MakeStreamingRenderer(w, h, 1u << 20, debug);
    REQUIRE(UploadScene(*r, scene, &error));
    // Three pinned roots own no slots. Both refinements fit in two, even
    // though the configured budget and the minimum group reserve allow more.
    CHECK(r->StreamingStats().poolSlotsTotal == 2u);
    // Establish the pyramid before requesting either child. A cold first
    // frame without Hi-Z would request both through the normal draw path.
    s.errorThresholdPx = 1000.f;
    const auto warm = RenderAndRead(*r, camera, s, 3);
    REQUIRE(warm.HiZCulledClusters() == 2u);
    REQUIRE(r->ReadbackColorRgba8(coarse));
    REQUIRE(ImageMismatch(coarse, reference) > 0.01);
    REQUIRE(r->StreamingStats().residentGroups == 3u);
    s.errorThresholdPx = 1.f;
    const auto result = TickUntilConverged(*r, camera, s, 6, "silhouette");
    REQUIRE(result.converged);
    CHECK(r->StreamingStats().residentGroups == 4u);
    CHECK(result.stats.VisibleTriangles() == full.VisibleTriangles());
    REQUIRE(r->ReadbackColorRgba8(streamed));
    CHECK(ImageMismatch(streamed, reference, 0) == 0.0);
    CheckNoDebugMessages(*r, debug);
}

TEST_CASE("Stage2d: a frustum or cone rejection can still expose a finer silhouette", "[stage2d][gpu][streaming][refine-edge]")
{
    const bool reverse = GENERATE(false, true);
    const bool cone = GENERATE(false, true);
    CAPTURE(reverse, cone);
    constexpr unsigned w = 481, h = 271;
    const auto camera = MakeCamera({ 0, -1000, 0 }, { 0, 1, 0 });
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.emplace_back();
    // At y=0 the upper frustum plane crosses z=577. The small parent is
    // wholly above it, but the fine quad reaches down into the image.
    // The cone variant instead puts a +Y facing parent at screen center.
    const float z = cone ? 0.f : 690.f;
    AddRefinementQuad(asset, 0, z, 300, 430, -1, 90);
    AddRefinementQuad(asset, 0, z, 20, 430, 0, 1.e20f, cone);
    // In the same visible instance, both bounds of this pair miss the view.
    AddRefinementQuad(asset, 0, 1000, 24, 35, -1, 80);
    AddRefinementQuad(asset, 0, 1000, 18, 35, 2, 1.e20f);
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0, 1));
    RenderSettings s;
    s.reverseZ = reverse;
    s.enableHiZ = false;
    s.enableBackfaceCone = cone;
    bool debug = false;
    std::string error;
    std::vector<std::uint32_t> reference, coarse, streamed;
    auto ref = MakeStreamingRenderer(w, h, 0, debug);
    REQUIRE(UploadScene(*ref, scene, &error));
    const auto full = RenderAndRead(*ref, camera, s);
    REQUIRE(full.VisibleTriangles() == 2u);
    REQUIRE(ref->ReadbackColorRgba8(reference));
    CheckNoDebugMessages(*ref, debug);
    ref.reset();

    auto r = MakeStreamingRenderer(w, h, 1u << 20, debug);
    REQUIRE(UploadScene(*r, scene, &error));
    const auto first = RenderAndRead(*r, camera, s);
    REQUIRE(first.VisibleTriangles() == 0u);
    REQUIRE(first.FrustumCulledClusters() == (cone ? 1u : 2u));
    REQUIRE(first.ConeCulledClusters() == (cone ? 1u : 0u));
    REQUIRE(r->ReadbackColorRgba8(coarse));
    REQUIRE(ImageMismatch(coarse, reference) > 0.01);
    REQUIRE(r->StreamingStats().residentGroups == 2u);
    r->FlushStreamingSync();
    CHECK(r->StreamingStats().totalStreamedIn == 1u);
    CHECK(r->StreamingStats().residentGroups == 3u);
    CHECK(RenderAndRead(*r, camera, s).VisibleTriangles() == full.VisibleTriangles());
    REQUIRE(r->ReadbackColorRgba8(streamed));
    CHECK(ImageMismatch(streamed, reference, 0) == 0.0);
    CHECK(r->ValidateStreamingInvariants().empty());
    CheckNoDebugMessages(*r, debug);
}

TEST_CASE("Stage2d: tiny-budget GPU paged streaming renders pinned roots on frame 1 and converges crack-free", "[stage2d][gpu][streaming]")
{
    // Multi-LOD scene: a dense hero rock flanked by boulders, pines and a tower (every asset is a multi-level DAG).
    Scene scene;
    scene.name = "Streaming multi-LOD";
    scene.assets = { GetCachedProceduralAsset(ProceduralShape::HeroRock, 1u), GetCachedProceduralAsset(ProceduralShape::Boulder, 3u),
                     GetCachedProceduralAsset(ProceduralShape::PineTree, 5u), GetCachedProceduralAsset(ProceduralShape::Tower, 7u) };
    scene.assetNames = { "HeroRock", "Boulder", "PineTree", "Tower" };
    scene.instances = { PlaceInstance(0, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f), PlaceInstance(1, -1500.0f, 700.0f, 0.0f, 0.4f, 1.0f),
                        PlaceInstance(1, 1500.0f, 900.0f, 0.0f, 1.9f, 1.0f), PlaceInstance(2, -700.0f, 1600.0f, 0.0f, 0.0f, 1.0f),
                        PlaceInstance(3, 900.0f, 2300.0f, 0.0f, 0.7f, 1.0f) };
    const Camera cam = MakeCamera({ 0.0f, -5200.0f, 600.0f }, { 0.0f, 0.99f, -0.12f });
    RenderSettings s;
    s.enableHiZ = false;            // deterministic cut for the exact static comparison
    s.enableBackfaceCone = false;
    s.errorThresholdPx = 1.0f;
    std::string err;

    // Static reference (every vertex & triangle uploaded).
    bool debugRef = false;
    auto ref = MakeStreamingRenderer(1280, 720, 0, debugRef);
    REQUIRE(UploadScene(*ref, scene, &err));
    REQUIRE_FALSE(ref->IsStreamingGeometry());
    const GpuFrameStats refStats = RenderAndRead(*ref, cam, s, 2);
    std::vector<std::uint32_t> refImage;
    REQUIRE(ref->ReadbackColorRgba8(refImage));
    const std::uint64_t staticBytes = ref->Summary().staticGeometryBytes;
    ref.reset();

    // 2 MiB pool: far smaller than the scene.
    constexpr std::uint64_t kPool = 2ull << 20u;
    bool debugLayer = false;
    auto r = MakeStreamingRenderer(1280, 720, kPool, debugLayer);
    REQUIRE(UploadScene(*r, scene, &err));
    REQUIRE(r->IsStreamingGeometry());
    const auto& ss0 = r->StreamingStats();
    std::printf("[stream] scene %.2f MiB static geometry, pool %.2f MiB (%u slots), pinned roots %u / %u groups (%.3f MiB), debug layer %s\n",
        static_cast<double>(staticBytes) / 1048576.0, ss0.poolBudgetMB, ss0.poolSlotsTotal, ss0.pinnedRootGroups, ss0.totalGroups, ss0.pinnedMB,
        debugLayer ? "ON" : "OFF");
    CHECK(staticBytes > kPool);
    CHECK(ss0.poolBudgetMB <= 2.0 + 1e-9);
    CHECK(ss0.residentGroups == ss0.pinnedRootGroups);
    CHECK(r->Summary().geometryBytes < staticBytes);

    // Frame 1: only the pinned roots are resident, and they already cover every instance.
    const GpuFrameStats first = RenderAndRead(*r, cam, s, 1);
    REQUIRE(first.valid);
    std::printf("[stream] frame 1 (roots only): tris=%u clusters=%u | static full-detail cut: tris=%u clusters=%u\n", first.VisibleTriangles(),
        first.DrawnClusters(), refStats.VisibleTriangles(), refStats.DrawnClusters());
    CHECK(first.VisibleInstances() == refStats.VisibleInstances());
    CHECK(first.VisibleTriangles() > 0u);
    CHECK(first.VisibleTriangles() < refStats.VisibleTriangles());
    CHECK(first.OverflowFlags() == 0u);
    CHECK(r->ValidateStreamingInvariants().empty());
    CheckNoDebugMessages(*r, debugLayer);

    // Streaming ticks (FlushStreamingSync + 1 frame): one DAG level per tick, since requests come from the visible
    // fallback clusters of the deepest resident level.
    std::uint32_t prevTris = first.VisibleTriangles();
    int regressions = 0;
    StreamTickResult res;
    for (res.ticks = 1; res.ticks <= 10; ++res.ticks) {
        const std::uint64_t streamedBefore = r->StreamingStats().totalStreamedIn;
        r->FlushStreamingSync();
        const std::uint64_t streamedNow = r->StreamingStats().totalStreamedIn - streamedBefore;
        res.stats = RenderAndRead(*r, cam, s, 1);
        const auto& ss = r->StreamingStats();
        std::printf("[stream] tick %2u: +%3llu groups, resident %3u / %3u groups, pool %.3f / %.3f MiB, tris %u\n", res.ticks,
            static_cast<unsigned long long>(streamedNow), ss.residentGroups, ss.totalGroups, ss.poolUsedMB, ss.poolBudgetMB,
            res.stats.VisibleTriangles());
        const std::string inv = r->ValidateStreamingInvariants();
        INFO("tick " << res.ticks << ": " << inv);
        REQUIRE(inv.empty());
        CHECK(ss.poolUsedMB <= ss.poolBudgetMB + 1e-9);
        if (res.stats.VisibleTriangles() + res.stats.VisibleTriangles() / 100u < prevTris) {
            ++regressions;   // refining never removes detail (frustum culling of finer bounds aside)
        }
        prevTris = res.stats.VisibleTriangles();
        if (streamedNow == 0 && ss.pendingRequests == 0) {
            res.converged = true;   // the GPU asked for nothing new: the cut is the full-detail cut
            break;
        }
    }
    const auto& ss = r->StreamingStats();
    std::vector<std::uint32_t> image;
    REQUIRE(r->ReadbackColorRgba8(image));
    const double mismatch = ImageMismatch(image, refImage);
    std::printf("[stream] converged=%d after %u ticks: tris %u vs static %u (%.3f%%), image mismatch %.4f%%, resident %u / %u, pool %.3f / %.3f MiB, "
                "streamed %llu\n",
        res.converged ? 1 : 0, res.ticks, res.stats.VisibleTriangles(), refStats.VisibleTriangles(),
        100.0 * RelativeDiff(res.stats.VisibleTriangles(), refStats.VisibleTriangles()), mismatch * 100.0, ss.residentGroups, ss.totalGroups,
        ss.poolUsedMB, ss.poolBudgetMB, static_cast<unsigned long long>(ss.totalStreamedIn));
    CHECK(res.converged);
    CHECK(regressions == 0);
    CHECK(res.stats.VisibleTriangles() > first.VisibleTriangles() * 3u);
    CHECK(RelativeDiff(res.stats.VisibleTriangles(), refStats.VisibleTriangles()) < 0.005);
    CHECK(mismatch < 0.005);
    CHECK(res.stats.OverflowFlags() == 0u);
    CHECK(ss.residentGroups < ss.totalGroups);   // the pool never held the whole scene
    CHECK(ss.poolUsedMB <= ss.poolBudgetMB + 1e-9);
    CHECK(r->ValidateStreamingInvariants().empty());
    CheckNoDebugMessages(*r, debugLayer);
}

TEST_CASE("Stage2d: LRU eviction on a 180-degree turn keeps the monotonic residency invariant and reconverges", "[stage2d][gpu][streaming]")
{
    // Two disjoint fields of different assets: north (hero rocks) and south (towers + boulders). Turning 180 degrees
    // swaps the whole working set, so a pool that fits one side but not both must evict.
    Scene scene;
    scene.name = "Streaming north/south";
    scene.assets = { GetCachedProceduralAsset(ProceduralShape::HeroRock, 1u), GetCachedProceduralAsset(ProceduralShape::HeroRock, 2u),
                     GetCachedProceduralAsset(ProceduralShape::Tower, 11u), GetCachedProceduralAsset(ProceduralShape::Boulder, 13u),
                     GetCachedProceduralAsset(ProceduralShape::HeroRock, 3u) };
    scene.assetNames = { "HeroRockA", "HeroRockB", "Tower", "Boulder", "HeroRockC" };
    scene.instances = { PlaceInstance(0, -900.0f, 3500.0f, 0.0f, 0.0f, 1.0f), PlaceInstance(1, 900.0f, 4200.0f, 0.0f, 1.0f, 1.0f),
                        PlaceInstance(2, -800.0f, -3600.0f, 0.0f, 0.3f, 1.0f), PlaceInstance(3, 600.0f, -3000.0f, 0.0f, 0.0f, 1.0f),
                        PlaceInstance(4, 1200.0f, -4300.0f, 0.0f, 2.0f, 1.0f) };
    const Camera north = MakeCamera({ 0.0f, 0.0f, 300.0f }, { 0.0f, 1.0f, -0.05f });
    const Camera south = MakeCamera({ 0.0f, 0.0f, 300.0f }, { 0.0f, -1.0f, -0.05f });
    RenderSettings s;
    s.enableHiZ = false;
    s.enableBackfaceCone = false;
    s.errorThresholdPx = 1.0f;
    std::string err;

    // Static references for both views.
    bool debugRef = false;
    auto ref = MakeStreamingRenderer(1280, 720, 0, debugRef);
    REQUIRE(UploadScene(*ref, scene, &err));
    const GpuFrameStats refNorth = RenderAndRead(*ref, north, s, 2);
    std::vector<std::uint32_t> refNorthImg, refSouthImg;
    REQUIRE(ref->ReadbackColorRgba8(refNorthImg));
    const GpuFrameStats refSouth = RenderAndRead(*ref, south, s, 2);
    REQUIRE(ref->ReadbackColorRgba8(refSouthImg));
    const std::uint64_t staticBytes = ref->Summary().staticGeometryBytes;
    ref.reset();

    // Working sets (pool large enough for everything).
    double wsNorth = 0.0, wsBoth = 0.0;
    {
        bool dbg = false;
        auto big = MakeStreamingRenderer(1280, 720, 256ull << 20u, dbg);
        REQUIRE(UploadScene(*big, scene, &err));
        RenderAndRead(*big, north, s, 1);
        REQUIRE(TickUntilConverged(*big, north, s, 40, "size-N").converged);
        wsNorth = big->StreamingStats().poolUsedMB;
        RenderAndRead(*big, south, s, 1);
        REQUIRE(TickUntilConverged(*big, south, s, 40, "size-S").converged);
        wsBoth = big->StreamingStats().poolUsedMB;
        CHECK(big->StreamingStats().totalEvicted == 0u);
    }
    const double wsSouth = wsBoth - wsNorth;
    const double poolMB = std::max(wsNorth, wsSouth) * 1.15;
    std::printf("[stream] static %.2f MiB; working sets north %.3f MiB, south %.3f MiB -> pool %.3f MiB (< %.3f MiB for both)\n",
        static_cast<double>(staticBytes) / 1048576.0, wsNorth, wsSouth, poolMB, wsBoth);
    REQUIRE(wsNorth > 0.0);
    REQUIRE(wsSouth > 0.0);
    REQUIRE(poolMB < wsBoth);

    bool debugLayer = false;
    auto r = MakeStreamingRenderer(1280, 720, static_cast<std::uint64_t>(poolMB * 1048576.0), debugLayer);
    REQUIRE(UploadScene(*r, scene, &err));

    // 1. Converge looking north.
    RenderAndRead(*r, north, s, 1);
    const StreamTickResult n1 = TickUntilConverged(*r, north, s, 40, "north");
    REQUIRE(n1.converged);
    CHECK(r->StreamingStats().totalEvicted == 0u);
    CHECK(RelativeDiff(n1.stats.VisibleTriangles(), refNorth.VisibleTriangles()) < 0.005);

    // 2. Instant 180-degree turn: frame 1 shows the pinned coarse south field (no blank view), then LRU eviction
    //    of the now-invisible north groups makes room for the south working set.
    const GpuFrameStats turn = RenderAndRead(*r, south, s, 1);
    std::printf("[stream] turn frame: tris=%u (static south %u)\n", turn.VisibleTriangles(), refSouth.VisibleTriangles());
    CHECK(turn.VisibleTriangles() > 0u);
    CHECK(turn.VisibleInstances() == refSouth.VisibleInstances());
    const StreamTickResult s1 = TickUntilConverged(*r, south, s, 40, "south");
    REQUIRE(s1.converged);
    const auto& afterSouth = r->StreamingStats();
    std::vector<std::uint32_t> southImg;
    REQUIRE(r->ReadbackColorRgba8(southImg));
    const double southMismatch = ImageMismatch(southImg, refSouthImg);
    std::printf("[stream] south settled: tris %u vs static %u, mismatch %.4f%%, evicted %llu groups, pool %.3f / %.3f MiB\n",
        s1.stats.VisibleTriangles(), refSouth.VisibleTriangles(), southMismatch * 100.0,
        static_cast<unsigned long long>(afterSouth.totalEvicted), afterSouth.poolUsedMB, afterSouth.poolBudgetMB);
    CHECK(afterSouth.totalEvicted > 0u);
    CHECK(afterSouth.poolUsedMB <= afterSouth.poolBudgetMB + 1e-9);
    CHECK(RelativeDiff(s1.stats.VisibleTriangles(), refSouth.VisibleTriangles()) < 0.005);
    CHECK(southMismatch < 0.005);

    // 3. Turn back north: reconverges to the static cut again (south evicted in turn).
    const std::uint64_t evictedBefore = afterSouth.totalEvicted;
    RenderAndRead(*r, north, s, 1);
    const StreamTickResult n2 = TickUntilConverged(*r, north, s, 40, "north-2");
    REQUIRE(n2.converged);
    std::vector<std::uint32_t> northImg;
    REQUIRE(r->ReadbackColorRgba8(northImg));
    const double northMismatch = ImageMismatch(northImg, refNorthImg);
    std::printf("[stream] north again: tris %u vs static %u, mismatch %.4f%%, evicted +%llu\n", n2.stats.VisibleTriangles(),
        refNorth.VisibleTriangles(), northMismatch * 100.0,
        static_cast<unsigned long long>(r->StreamingStats().totalEvicted - evictedBefore));
    CHECK(r->StreamingStats().totalEvicted > evictedBefore);
    CHECK(RelativeDiff(n2.stats.VisibleTriangles(), refNorth.VisibleTriangles()) < 0.005);
    CHECK(northMismatch < 0.005);
    CHECK(r->ValidateStreamingInvariants().empty());
    CheckNoDebugMessages(*r, debugLayer);
}

namespace {
// A headless D3D11 driver may complete multiple staging copies together.
// An empty poll is neither proof of convergence nor a residency change.
// Demand eight different completed feedback batches with no outstanding
// requests or intervening uploads, evictions, disk reads or dropped frames.
struct SettledFeedback {
    std::uint32_t quiet{}, lastBusy{};
    std::uint64_t lastFrame{};
    bool observed{};
    void observe(const GeometryStreamingStats& s, std::uint32_t frame) {
        const bool fresh = s.feedbackReadbacks && (!observed || s.feedbackFrame > lastFrame);
        if (fresh) {
            observed = true;
            lastFrame = s.feedbackFrame;
        }
        if (s.streamedInThisFrame || s.evictedThisFrame || s.pendingRequests || s.diskReadsInFlight ||
            s.diskReadsThisFrame || s.diskDeferredThisFrame || s.feedbackDropped) {
            quiet = 0;
            lastBusy = frame + 1;
        } else if (fresh) {
            ++quiet;
        }
    }
};
}

TEST_CASE("Streaming needs fresh feedback and resets on work between polls", "[streaming][feedback]")
{
    SettledFeedback state;
    GeometryStreamingStats sample{};
    for (unsigned i = 0; i < 8; ++i) {
        sample.feedbackFrame = 2 * i;
        sample.feedbackReadbacks = 2;
        state.observe(sample, 2 * i);
        state.observe(sample, 2 * i);
        sample.feedbackReadbacks = 0;
        state.observe(sample, 2 * i + 1);
        CHECK(state.quiet == i + 1);
    }
    sample.pendingRequests = 1;
    state.observe(sample, 16);
    CHECK(state.quiet == 0);
    sample.pendingRequests = 0;
    sample.feedbackReadbacks = 1;
    state.observe(sample, 17);
    CHECK(state.quiet == 0);
    ++sample.feedbackFrame;
    state.observe(sample, 18);
    CHECK(state.quiet == 1);
    sample.feedbackReadbacks = 0;
    sample.diskReadsInFlight = 1;
    state.observe(sample, 19);
    CHECK(state.quiet == 0);
}

TEST_CASE("Stage2d: non-stalling streaming with Hi-Z and a per-frame upload budget", "[stage2d][gpu][streaming]")
{
    // Production path: no FlushStreamingSync, 2-phase Hi-Z + cone culling on, 256 KiB upload budget per frame.
    const Scene scene = BuildTamrielScaleBenchmarkScene(5000);
    bool debugLayer = false;
    auto r = MakeStreamingRenderer(1280, 720, 24ull << 20u, debugLayer, 256ull << 10u);
    std::string err;
    REQUIRE(UploadScene(*r, scene, &err));
    REQUIRE(r->IsStreamingGeometry());
    RenderSettings s;
    const Camera cam = CameraFromScene(scene);
    std::uint32_t maxUploaded = 0;
    double maxUploadMB = 0.0;
    SettledFeedback settled;
    for (std::uint32_t frame = 0; frame < 600 && settled.quiet < 8; ++frame) {
        r->RenderFrame(cam, s);
        const auto& ss = r->StreamingStats();
        maxUploaded = std::max(maxUploaded, ss.streamedInThisFrame);
        maxUploadMB = std::max(maxUploadMB, ss.uploadedMBThisFrame);
        settled.observe(ss, frame);
        REQUIRE(r->ValidateStreamingInvariants().empty());
    }
    const GpuFrameStats st = r->ReadbackLastFrameStats();
    const auto& ss = r->StreamingStats();
    std::printf("[stream] Hi-Z budgeted: settled after %u frames, peak %u groups / %.3f MiB per frame, resident %u / %u, pool %.2f / %.2f MiB, "
                "tris %u, readback drops %u\n",
        settled.lastBusy, maxUploaded, maxUploadMB, ss.residentGroups, ss.totalGroups, ss.poolUsedMB, ss.poolBudgetMB, st.VisibleTriangles(),
        ss.feedbackDropped);
    CHECK(settled.quiet >= 8u);
    CHECK(maxUploadMB <= 0.25 + 0.1);   // budget honoured (one closure may overshoot by at most a few groups)
    CHECK(st.VisibleTriangles() > 0u);
    CHECK(st.OverflowFlags() == 0u);
    CHECK(ss.feedbackDropped == 0u);
    CheckNoDebugMessages(*r, debugLayer);
}

// -----------------------------------------------------------------------------------------------
// Stage 2e-B: disk-backed cluster streaming (metadata + roots in RAM, every other DAG group read from .snan on a
// background DiskPageLoader thread) and the GPU distant grass renderer.
// -----------------------------------------------------------------------------------------------
namespace
{
    std::uint64_t GeometryBytes(const SnanAsset& a)
    {
        return a.vertices.size() * sizeof(SnanGpuVertex) + a.packedTriangles.size() * 4ull;
    }

    // Saves every asset of `scene` to <dir>/asset<i>.snan and reloads them with the metadata + roots reader.
    Scene MakeDiskBackedScene(const Scene& scene, const std::filesystem::path& dir, std::uint64_t& fullBytes, std::uint64_t& rootBytes)
    {
        Scene disk = scene;
        disk.assets.clear();
        auto store = std::make_shared<DiskBackingStore>();
        fullBytes = rootBytes = 0;
        for (std::size_t i = 0; i < scene.assets.size(); ++i) {
            const auto file = dir / ("asset" + std::to_string(i) + ".snan");
            std::string err;
            REQUIRE(SaveSnanFile(file, scene.assets[i], &err));
            SnanAsset partial;
            SnanDiskSource source;
            SnanPartialLoadStats stats;
            INFO(file.string() << ": " << err);
            REQUIRE(LoadSnanMetadataAndRoots(file, static_cast<std::uint32_t>(i), true, partial, source, &stats, &err));
            REQUIRE(source.Valid());
            REQUIRE_FALSE(stats.fullyFiltered);
            CHECK(partial.clusters.size() == scene.assets[i].clusters.size());
            CHECK(partial.groups.size() == scene.assets[i].groups.size());
            // Only the coarse root groups' geometry is in RAM; the fine LODs stay in the file.
            CHECK(partial.vertices.size() < scene.assets[i].vertices.size());
            CHECK(stats.rootGeometryBytes == GeometryBytes(partial));
            CHECK(stats.rootGeometryBytes + stats.diskGeometryBytes == GeometryBytes(scene.assets[i]));
            CHECK(stats.bytesRead < std::filesystem::file_size(file));
            fullBytes += GeometryBytes(scene.assets[i]);
            rootBytes += GeometryBytes(partial);
            store->files.push_back(file);
            disk.assets.push_back(std::move(partial));
            disk.assetDiskSources.push_back(source);
        }
        disk.diskStore = store;
        return disk;
    }
}

TEST_CASE("A detached upload can replace an empty scene without changing the rendered image", "[gpu][upload]")
{
    bool debug = false;
    auto r = MakeStreamingRenderer(512, 256, 0, debug);
    D3D11_FEATURE_DATA_THREADING caps{};
    const bool allowed = !(r->Device()->GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED) &&
        SUCCEEDED(r->Device()->CheckFeatureSupport(D3D11_FEATURE_THREADING, &caps, sizeof(caps))) && caps.DriverConcurrentCreates;
    auto target = r->NewUploadTarget();
    REQUIRE(bool(target) == allowed);
    if (!allowed) return;
    CHECK_FALSE(target->NewUploadTarget());
    CHECK_FALSE(r->AdoptUpload(*target));
    const auto scene = BuildSingleHeroFlyInScene();
    const auto cam = MakeCamera({0, -1800, 0}, {0, 1, 0});
    RenderSettings settings;
    settings.enableHiZ = false;
    std::string err;
    REQUIRE(UploadScene(*r, scene, &err));
    const auto stats = RenderAndRead(*r, cam, settings, 2);
    REQUIRE(stats.VisibleTriangles() > 0);
    std::vector<std::uint32_t> original;
    REQUIRE(r->ReadbackColorRgba8(original));
    TempDir dir("snan_upload_test");
    for (const bool stream : {true, false}) {
        CAPTURE(stream);
        std::uint64_t full{}, roots{};
        auto source = stream ? MakeDiskBackedScene(scene, dir.path, full, roots) : scene;
        target = r->NewUploadTarget();
        REQUIRE(target);
        target->SetGeometryStreamingMB(stream ? 8 : 0, 8);
        bool uploaded = false;
        std::exception_ptr failure;
        std::jthread worker([&] {
            try {
                uploaded = UploadSceneMove(*target, source, &err);
                target->ReleaseSceneSourceData();
            } catch (...) { failure = std::current_exception(); }
        });
        const auto stillActive = RenderAndRead(*r, cam, settings, 1);
        worker.join();
        if (failure) std::rethrow_exception(failure);
        INFO(err);
        REQUIRE(uploaded);
        CHECK(stillActive.VisibleTriangles() == stats.VisibleTriangles());
        CHECK_FALSE(r->AdoptUpload(*target));
        r->ReleaseSceneBuffers();
        REQUIRE(r->AdoptUpload(*target));
        CHECK_FALSE(r->AdoptUpload(*target));
        target.reset();
        CHECK(r->StreamingStats().diskBacked == stream);
        CHECK(r->FullGeometryBatches() == (stream ? 0u : 1u));
        if (stream) {
            const auto result = TickUntilConverged(*r, cam, settings, 20, "upload");
            REQUIRE(result.converged);
            CHECK(r->StreamingStats().diskReadsTotal > 0);
            CHECK(r->StreamingStats().diskReadErrors == 0);
        } else {
            CHECK(RenderAndRead(*r, cam, settings, 2).VisibleTriangles() == stats.VisibleTriangles());
        }
        std::vector<std::uint32_t> image;
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(ImageMismatch(original, image, 0) == 0.0);
        if (debug) CHECK(r->DrainDebugMessages().empty());
    }
}

TEST_CASE("Stage2e: disk-backed streaming loads roots only, streams fine LODs from .snan and converges to the static image",
    "[stage2e][gpu][streaming][disk]")
{
    Scene scene;
    scene.name = "Disk-backed multi-LOD";
    scene.assets = { GetCachedProceduralAsset(ProceduralShape::HeroRock, 1u), GetCachedProceduralAsset(ProceduralShape::Boulder, 3u),
                     GetCachedProceduralAsset(ProceduralShape::PineTree, 5u), GetCachedProceduralAsset(ProceduralShape::Tower, 7u) };
    scene.assetNames = { "HeroRock", "Boulder", "PineTree", "Tower" };
    scene.instances = { PlaceInstance(0, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f), PlaceInstance(1, -1500.0f, 700.0f, 0.0f, 0.4f, 1.0f),
                        PlaceInstance(1, 1500.0f, 900.0f, 0.0f, 1.9f, 1.0f), PlaceInstance(2, -700.0f, 1600.0f, 0.0f, 0.0f, 1.0f),
                        PlaceInstance(3, 900.0f, 2300.0f, 0.0f, 0.7f, 1.0f) };
    const Camera cam = MakeCamera({ 0.0f, -5200.0f, 600.0f }, { 0.0f, 0.99f, -0.12f });
    RenderSettings s;
    s.enableHiZ = false;
    s.enableBackfaceCone = false;
    s.errorThresholdPx = 1.0f;
    std::string err;

    // Static reference: every vertex and triangle uploaded from RAM.
    bool debugRef = false;
    auto ref = MakeStreamingRenderer(1280, 720, 0, debugRef);
    REQUIRE(UploadScene(*ref, scene, &err));
    const GpuFrameStats refStats = RenderAndRead(*ref, cam, s, 2);
    std::vector<std::uint32_t> refImage;
    REQUIRE(ref->ReadbackColorRgba8(refImage));
    ref.reset();

    TempDir dir("snan_disk_stream_test");
    std::uint64_t fullBytes = 0, rootBytes = 0;
    Scene disk = MakeDiskBackedScene(scene, dir.path, fullBytes, rootBytes);
    std::printf("[disk] %zu .snan files: geometry %.3f MiB total, %.3f MiB (roots) loaded into RAM = %.1f%%\n", disk.assets.size(),
        static_cast<double>(fullBytes) / 1048576.0, static_cast<double>(rootBytes) / 1048576.0, 100.0 * static_cast<double>(rootBytes) / static_cast<double>(fullBytes));
    CHECK(rootBytes * 3u < fullBytes);

    // A partial asset can never be committed without a streaming pool.
    {
        bool dbg = false;
        auto noPool = MakeStreamingRenderer(320, 180, 0, dbg);
        CHECK_FALSE(UploadScene(*noPool, disk, &err));
    }

    // 1. Deterministic path: FlushStreamingSync waits for the background reads.
    constexpr std::uint64_t kPool = 2ull << 20u;
    bool debugLayer = false;
    auto r = MakeStreamingRenderer(1280, 720, kPool, debugLayer);
    std::weak_ptr<const DiskBackingStore> oldStore = disk.diskStore;
    REQUIRE(UploadSceneMove(*r, disk, &err));
    disk.diskStore.reset();
    CHECK_FALSE(oldStore.expired());
    r->ReleaseSceneSourceData();
    CHECK(disk.assets.empty());
    REQUIRE(r->IsStreamingGeometry());
    const auto& ss0 = r->StreamingStats();
    CHECK(ss0.diskBacked);
    CHECK(ss0.diskBackedAssets == 4u);
    CHECK(ss0.cpuBackingStoreMB == 0.0);   // the fine LOD vertex / triangle arrays are NOT retained in RAM
    CHECK(ss0.residentGroups == ss0.pinnedRootGroups);

    const GpuFrameStats first = RenderAndRead(*r, cam, s, 1);
    CHECK(first.VisibleInstances() == refStats.VisibleInstances());
    CHECK(first.VisibleTriangles() > 0u);
    CHECK(first.VisibleTriangles() < refStats.VisibleTriangles());
    const StreamTickResult res = TickUntilConverged(*r, cam, s, 20, "disk");
    REQUIRE(res.converged);
    std::vector<std::uint32_t> image;
    REQUIRE(r->ReadbackColorRgba8(image));
    const double mismatch = ImageMismatch(image, refImage, 0);
    const auto& ss = r->StreamingStats();
    std::printf("[disk] sync: converged after %u ticks, tris %u vs static %u, image mismatch %.4f%%, %llu disk reads (%.3f MiB, %.2f ms worker I/O),"
                " errors %llu, open handles %u, CPU backing store %.1f MiB, payload cache %.3f MiB\n",
        res.ticks, res.stats.VisibleTriangles(), refStats.VisibleTriangles(), mismatch * 100.0, static_cast<unsigned long long>(ss.diskReadsTotal),
        ss.diskReadMBTotal, ss.diskReadMsTotal, static_cast<unsigned long long>(ss.diskReadErrors), ss.openFileHandles, ss.cpuBackingStoreMB,
        ss.diskReadyMB);
    CHECK(res.stats.VisibleTriangles() == refStats.VisibleTriangles());
    CHECK(mismatch == 0.0);
    CHECK(ss.diskReadsTotal > 0u);
    CHECK(ss.diskReadErrors == 0u);
    CHECK(ss.cpuBackingStoreMB == 0.0);
    CHECK(ss.residentGroups < ss.totalGroups);
    CHECK(r->ValidateStreamingInvariants().empty());
    r->RenderFrame(cam, s); // unresolved query from the previous world
    const auto resumeFrame = r->NextFrameIndex();
    r->InvalidateExternalHistory();
    CHECK(r->HasScene());
    CHECK(r->IsStreamingGeometry());
    CHECK_FALSE(r->ReadbackLastFrameStats().valid);
    CHECK_FALSE(r->ReadbackLastFrameTimings().valid);
    CHECK_FALSE(oldStore.expired());
    CHECK(RenderAndRead(*r, cam, s, 1).VisibleTriangles() == refStats.VisibleTriangles());
    r->ReleaseSceneBuffers();
    r->ReleaseSceneBuffers();
    CHECK(oldStore.expired());
    CHECK_FALSE(r->HasScene());
    CHECK_FALSE(r->IsStreamingGeometry());
    CHECK_FALSE(r->ReadbackLastFrameStats().valid);
    CHECK_FALSE(r->LatestTimings().valid);
    CHECK(r->NextFrameIndex() == resumeFrame + 1);
    CHECK(r->StreamingStats().openFileHandles == 0);
    CHECK(r->Summary().gpuBytes == 0);
    CHECK_FALSE(r->SetConditionVisibilityMask({}));
    r->SetCellVisible(0, false);
    REQUIRE(UploadScene(*r, scene, &err));
    REQUIRE(TickUntilConverged(*r, cam, s, 20, "reload").converged);
    REQUIRE(r->ReadbackColorRgba8(image));
    CHECK(ImageMismatch(image, refImage, 0) == 0.0);
    CheckNoDebugMessages(*r, debugLayer);
    r.reset();

    // 2. Production path: no flush, async reads land over later frames (render thread never touches the disk).
    std::uint64_t fb = 0, rb = 0;
    Scene disk2 = MakeDiskBackedScene(scene, dir.path, fb, rb);
    bool debugAsync = false;
    auto ra = MakeStreamingRenderer(1280, 720, kPool, debugAsync, 256ull << 10u);
    REQUIRE(UploadSceneMove(*ra, disk2, &err));
    SettledFeedback settled;
    std::uint32_t deferredFrames = 0;
    for (std::uint32_t frame = 0; frame < 600 && settled.quiet < 8; ++frame) {
        // Headless rendering has no Present to pace submissions. Give the GPU
        // time to return feedback under load without forcing a readback.
        const auto nextFrame = std::chrono::steady_clock::now() + std::chrono::milliseconds(8);
        ra->RenderFrame(cam, s);
        const auto& as = ra->StreamingStats();
        deferredFrames += as.diskDeferredThisFrame > 0 ? 1u : 0u;
        settled.observe(as, frame);
        REQUIRE(ra->ValidateStreamingInvariants().empty());
        std::this_thread::sleep_until(nextFrame);
    }
    CHECK(ra->StreamingStats().diskReadErrors == 0u);
    CHECK(ra->StreamingStats().pendingRequests == 0u);
    CHECK(ra->StreamingStats().diskReadsInFlight == 0u);
    CHECK(ra->StreamingStats().feedbackDropped == 0u);
    const GpuFrameStats asyncStats = RenderAndRead(*ra, cam, s, 1);
    std::vector<std::uint32_t> asyncImage;
    REQUIRE(ra->ReadbackColorRgba8(asyncImage));
    const double asyncMismatch = ImageMismatch(asyncImage, refImage, 0);
    std::printf("[disk] async: settled after %u frames (%u frames waited on disk), tris %u vs static %u, mismatch %.4f%%, %llu reads\n", settled.lastBusy,
        deferredFrames, asyncStats.VisibleTriangles(), refStats.VisibleTriangles(), asyncMismatch * 100.0,
        static_cast<unsigned long long>(ra->StreamingStats().diskReadsTotal));
    CHECK(settled.quiet >= 8u);
    CHECK(deferredFrames > 0u);   // requests genuinely waited for the background reader
    CHECK(asyncStats.VisibleTriangles() == refStats.VisibleTriangles());
    CHECK(asyncMismatch == 0.0);
    CheckNoDebugMessages(*ra, debugAsync);
    ra.reset();

    // 3. A vanished .snan file degrades to its resident coarse LOD (no crash, residency invariant intact).
    std::uint64_t fc = 0, rc = 0;
    Scene disk3 = MakeDiskBackedScene(scene, dir.path, fc, rc);
    bool debugMissing = false;
    auto rm = MakeStreamingRenderer(1280, 720, kPool, debugMissing);
    REQUIRE(UploadSceneMove(*rm, disk3, &err));
    std::filesystem::remove(dir.path / "asset0.snan");   // the hero rock's fine LODs are gone
    RenderAndRead(*rm, cam, s, 1);
    for (int tick = 0; tick < 12; ++tick) {
        rm->FlushStreamingSync();
        RenderAndRead(*rm, cam, s, 1);
        REQUIRE(rm->ValidateStreamingInvariants().empty());
    }
    const GpuFrameStats missingStats = rm->ReadbackLastFrameStats();
    std::printf("[disk] missing file: %llu read errors, tris %u (static %u)\n", static_cast<unsigned long long>(rm->StreamingStats().diskReadErrors),
        missingStats.VisibleTriangles(), refStats.VisibleTriangles());
    CHECK(rm->StreamingStats().diskReadErrors > 0u);
    CHECK(missingStats.VisibleTriangles() > first.VisibleTriangles());   // the other assets still refined
    CHECK(missingStats.VisibleInstances() == refStats.VisibleInstances());
    CheckNoDebugMessages(*rm, debugMissing);
}

TEST_CASE("Stage2e: alpha-blend FX submeshes are filtered while alpha-tested foliage stays", "[stage2e][fx]")
{
    // Two-submesh asset: duplicate a tower and mark the second half's material as pure alpha-blend.
    SnanAsset a = GetCachedProceduralAsset(ProceduralShape::Tower, 7u);
    REQUIRE(!a.submeshes.empty());
    SnanAsset fx = a;
    const std::size_t groups0 = a.groups.size(), clusters0 = a.clusters.size();
    // Asset with an extra FX material on a copied submesh range.
    SnanAsset combo = a;
    const auto gBase = static_cast<std::uint32_t>(combo.groups.size());
    const auto cBase = static_cast<std::uint32_t>(combo.clusters.size());
    const auto bBase = static_cast<std::uint32_t>(combo.bvhNodes.size());
    const auto vBase = static_cast<std::uint32_t>(combo.vertices.size());
    const auto tBase = static_cast<std::uint32_t>(combo.packedTriangles.size());
    const auto fxMat = static_cast<std::uint32_t>(combo.materials.size());
    SnanMaterialRecord blend = combo.materials.empty() ? SnanMaterialRecord{} : combo.materials[0];
    blend.flags = kMaterialFlagAlphaBlend;
    combo.materials.push_back(blend);
    combo.vertices.insert(combo.vertices.end(), fx.vertices.begin(), fx.vertices.end());
    combo.packedTriangles.insert(combo.packedTriangles.end(), fx.packedTriangles.begin(), fx.packedTriangles.end());
    for (SnanGpuGroup g : fx.groups) {
        g.clusterOffset += cBase;
        combo.groups.push_back(g);
    }
    for (SnanGpuCluster c : fx.clusters) {
        c.vertexOffset += vBase;
        c.triangleOffset += tBase;
        c.parentGroup += gBase;
        if (c.refinedGroup >= 0) {
            c.refinedGroup += static_cast<std::int32_t>(gBase);
        }
        c.packedMeta = PackClusterMeta(static_cast<std::uint16_t>(fxMat), UnpackClusterLodLevel(c.packedMeta), UnpackClusterFlags(c.packedMeta));
        combo.clusters.push_back(c);
    }
    for (SnanGpuBvhNode n : fx.bvhNodes) {
        if (n.groupIndex >= 0) {
            n.groupIndex += static_cast<std::int32_t>(gBase);
        } else {
            n.childOffset += bBase;
        }
        combo.bvhNodes.push_back(n);
    }
    for (SnanSubmeshRecord sm : fx.submeshes) {
        sm.materialIndex = fxMat;
        sm.groupOffset += gBase;
        sm.clusterOffset += cBase;
        sm.bvhNodeOffset += bBase;
        combo.submeshes.push_back(sm);
    }
    REQUIRE(ValidateSnanAsset(combo).ok);

    SnanAsset filtered = combo;
    bool fully = false;
    CHECK(FilterAlphaBlendFxSubmeshes(filtered, &fully) == fx.submeshes.size());
    CHECK_FALSE(fully);
    CHECK(filtered.groups.size() == groups0);
    CHECK(filtered.clusters.size() == clusters0);
    CHECK(ValidateSnanAsset(filtered).ok);

    // Alpha-tested + alpha-blended (foliage) is NOT FX.
    SnanAsset foliage = combo;
    foliage.materials[fxMat].flags = kMaterialFlagAlphaBlend | kMaterialFlagAlphaTest;
    CHECK(FilterAlphaBlendFxSubmeshes(foliage, &fully) == 0u);
    CHECK(foliage.clusters.size() == combo.clusters.size());

    // Everything FX -> fully filtered.
    SnanAsset allFx = fx;
    for (auto& m : allFx.materials) {
        m.flags = kMaterialFlagAlphaBlend;
    }
    CHECK(FilterAlphaBlendFxSubmeshes(allFx, &fully) == allFx.submeshes.size());
    CHECK(fully);

    // The disk reader applies the same filter.
    TempDir dir("snan_fx_filter_test");
    std::string err;
    REQUIRE(SaveSnanFile(dir.path / "combo.snan", combo, &err));
    SnanAsset partial;
    SnanDiskSource src;
    SnanPartialLoadStats stats;
    REQUIRE(LoadSnanMetadataAndRoots(dir.path / "combo.snan", 0u, true, partial, src, &stats, &err));
    CHECK(stats.fxSubmeshesFiltered == fx.submeshes.size());
    CHECK(partial.clusters.size() == clusters0);
}

TEST_CASE("Stage2e: GPU distant grass culls active cells and max distance, alpha-tests and composites with one indirect draw",
    "[stage2e][gpu][grass]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const UINT flags = test::MakeDevice(dev, ctx);
    const bool debugLayer = flags != 0;

    constexpr UINT W = 641, H = 361;
    SimTarget color = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
    SimTarget normal = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R10G10B10A2_UNORM);
    SimTarget motion = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16_FLOAT);
    SimTarget depth = MakeDepthTarget(dev.Get(), W, H);

    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = W;
    cfg.grassChunkCapacity = 1024;
    cfg.height = H;
    cfg.visibleTriangleCapacity = 1u << 20;
    std::string err;
    REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));

    // Pair an opaque primary slice with a cut-out in the first overflow slot.
    constexpr std::uint32_t cutoutSlice = snan::pipeline::kAtlasBankSize;
    snan::pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 4;
    atlas.kind = snan::pipeline::AtlasKind::Diffuse;
    atlas.paths.resize(cutoutSlice + 1u);
    atlas.paths[1] = "textures\\landscape\\grass\\opaque.dds";
    atlas.paths[cutoutSlice] = "textures\\landscape\\grass\\cutout.dds";
    const std::size_t sliceTexels = 16u + 4u + 1u;
    atlas.pixels.assign(sliceTexels * 4u * atlas.paths.size(), 255u);
    for (const auto slice : { 1u, cutoutSlice }) {
        for (std::size_t t = 0; t < sliceTexels; ++t) {
            std::uint8_t* px = atlas.pixels.data() + (slice * sliceTexels + t) * 4u;
            px[0] = 20;
            px[1] = 200;
            px[2] = 30;
            if (slice == cutoutSlice) {
                // mip 0 (4x4): rows 0-1 transparent; mip 1 (2x2): row 0 transparent; mip 2: opaque.
                const bool transparent = (t < 16u && t / 4u < 2u) || (t >= 16u && t < 20u && (t - 16u) / 2u < 1u);
                px[3] = transparent ? 0u : 255u;
            }
        }
    }
    const auto views = atlas.UploadToD3D11TextureArrays(dev.Get());
    r.SetDiffuseAtlas(views[0].Get(), views[1].Get());

    // One grass card: a 200 x 300 vertical quad in the YZ plane (faces +X at yaw 0), UV v = 0 at the top.
    auto makeGrass = [&](const char* diffuse) {
        SgrsGrassCache g;
        SgrsMeshRecord m;
        m.nifPath = "meshes\\landscape\\grass\\testcard.nif";
        m.diffusePath = diffuse;
        m.alphaThreshold = 0.5f;
        m.vertexOffset = 0;
        m.vertexCount = 4;
        m.indexOffset = 0;
        m.indexCount = 6;
        m.boundingRadius = std::hypot(100.0f, 300.0f);
        g.meshes.push_back(m);
        const float quad[4][5] = { { 0, -100, 0, 0, 1 }, { 0, 100, 0, 1, 1 }, { 0, 100, 300, 1, 0 }, { 0, -100, 300, 0, 0 } };
        for (const auto& q : quad) {
            SgrsGrassVertex v{};
            v.pos[0] = q[0];
            v.pos[1] = q[1];
            v.pos[2] = q[2];
            v.uvHalf = snan::PackHalf2(q[3], q[4]);
            g.vertices.push_back(v);
        }
        g.indices = { 0, 1, 2, 0, 2, 3 };
        auto addCell = [&](std::int32_t cx, std::int32_t cy, float x, std::uint32_t count) {
            SgrsCellRecord c;
            c.cellX = cx;
            c.cellY = cy;
            c.instanceOffset = static_cast<std::uint32_t>(g.instances.size());
            c.instanceCount = count;
            for (std::uint32_t i = 0; i < count; ++i) {
                SgrsGrassInstance inst{};
                inst.pos[0] = x;
                inst.pos[1] = 1100.0f + 1800.0f * static_cast<float>(i) / static_cast<float>(std::max(count - 1u, 1u));
                inst.pos[2] = 0.0f;
                inst.packed = PackGrassInstanceMeta(0, 0.0f, 1.0f, 1.0f);
                g.instances.push_back(inst);
            }
            g.cells.push_back(c);
        };
        addCell(0, 0, 1500.0f, 10);    // inside a loaded (active) Skyrim cell -> never drawn by us
        addCell(1, 0, 5500.0f, 12);    // distant, in view -> drawn
        addCell(2, 0, 11800.0f, 5);    // in the sliding window but beyond GrassMaxDistance (12000) -> culled
        addCell(8, 0, 34000.0f, 5);    // far outside the window -> never uploaded
        return g;
    };

    const XMFLOAT3 eye{ -500.0f, 2000.0f, 150.0f };
    const float aspect = static_cast<float>(W) / H;
    const XMMATRIX proj = XMMatrixPerspectiveFovRH(1.0471976f, aspect, 15.0f, 353840.0f);
    const XMMATRIX view = XMMatrixLookToRH(XMVectorZero(), XMVector3Normalize(XMVectorSet(1.0f, 0.0f, -0.01f, 0.0f)), XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f));
    ExternalRenderParams p;
    p.viewProj = Store(view * proj);
    p.viewProjUnjittered = p.viewProj;
    p.prevViewProj = p.viewProj;
    p.prevViewProjUnjittered = p.viewProj;
    p.view = Store(view);
    p.cameraWorldPos = eye;
    p.posAdjust = eye;
    p.prevPosAdjust = eye;
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 15.0f;
    p.zFar = 1000000.0f;
    p.mainRTV = color.rtv.Get();
    p.normalRTV = normal.rtv.Get();
    p.motionRTV = motion.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.viewport = { 0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f };
    p.rtWidth = W;
    p.rtHeight = H;
    p.sunDir = { 0.2f, 0.1f, 0.95f };
    p.sunColor = { 1.0f, 1.0f, 1.0f };
    p.skyAmbient = { 0.4f, 0.4f, 0.4f };
    p.groundAmbient = { 0.2f, 0.2f, 0.2f };
    p.errorThresholdPx = 1.0f;
    std::vector<std::uint32_t> activeMask(kCellMaskWords, 0xFFFFFFFFu);
    const std::uint32_t activeCell = CellGridIndex(0, 0);
    activeMask[activeCell / 32u] &= ~(1u << (activeCell % 32u));
    const std::vector<std::uint32_t> allVisible(kCellMaskWords, 0xFFFFFFFFu);

    const float sky[4] = { 0.1f, 0.2f, 0.9f, 1.0f };
    struct GrassRun
    {
        GrassFrameStats stats;
        std::size_t green = 0, greenDepthOk = 0, otherChanged = 0;
        double greenSum = 0;
        std::uint32_t draws = 0;
    };
    auto render = [&](const std::vector<std::uint32_t>& mask, ID3D11Texture2D* seed = nullptr) {
        ctx->ClearRenderTargetView(color.rtv.Get(), sky);
        const float zero[4] = {};
        ctx->ClearRenderTargetView(normal.rtv.Get(), zero);
        ctx->ClearRenderTargetView(motion.rtv.Get(), zero);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);
        if (seed) ctx->CopyResource(depth.tex.Get(), seed);
        ctx->ClearState();
        ExternalRenderParams pp = p;
        pp.cellVisibleBitmask = mask;
        REQUIRE(r.RenderIntoExternalTargets(pp));
        GrassRun run;
        run.stats = r.ReadbackGrassStats();
        run.draws = r.IndirectDrawCallsLastFrame();
        const auto colorPx = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        const auto depthPx = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
        for (std::size_t i = 0; i < static_cast<std::size_t>(W) * H; ++i) {
            const float cr = HalfAt(colorPx, i, 0), cg = HalfAt(colorPx, i, 1), cb = HalfAt(colorPx, i, 2);
            const bool isSky = std::abs(cr - sky[0]) < 1e-3f && std::abs(cg - sky[1]) < 1e-3f && std::abs(cb - sky[2]) < 1e-3f;
            if (isSky) {
                continue;
            }
            if (cg > 0.05f && cg > cr * 2.0f && cg > cb * 2.0f) {
                ++run.green;
                run.greenSum += cg;
                const float d = static_cast<float>(depthPx[i] & 0x00FFFFFFu) / 16777215.0f;
                run.greenDepthOk += (d > 0.0f && d < 1.0f) ? 1u : 0u;
            } else {
                ++run.otherChanged;
            }
        }
        return run;
    };

    // Opaque cards.
    {
        SgrsGrassCache grass = makeGrass("landscape\\grass\\opaque.dds");
        const std::vector<std::uint32_t> slices = ResolveGrassDiffuseSlices(grass, atlas);
        REQUIRE(slices.size() == 1u);
        CHECK(slices[0] == 1u);
        REQUIRE(r.UploadGrassCache(std::move(grass), slices, &err));
    }
    r.SetDistantGrass(true, 12000.0f);
    // Feed exactly the neutral winner that normally qualifies for RGB
    // repair. Only the deferred path should keep the game's grading here.
    auto checkGrassFog = [&] {
        const auto saved = p;
        auto post = MakeDepthTarget(dev.Get(), W, H);
        auto copyZ = MakeDepthTarget(dev.Get(), W, H);
        auto copyColor = MakeColorTarget(dev.Get(), W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
        p.mainCopyDSV = copyZ.dsv.Get();
        p.mainCopyRTV = copyColor.rtv.Get();
        p.repairWaterHorizon = true;
        p.skyrimDepthSRV = depth.srv.Get();
        p.postZCopyDSV = post.dsv.Get();
        SimImagePass image(dev.Get(), W, H);
        const float tint[] = {0.5f, 0.375f, 0.625f, 0.25f};
        for (int mode : {0, 1, 2, 3}) {
            const bool deferred = mode != 0;
            p.blendNearFog = mode == 3;
            ctx->ClearDepthStencilView(post.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);
            ctx->ClearDepthStencilView(copyZ.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);
            ctx->ClearRenderTargetView(copyColor.rtv.Get(), sky);
            const auto grass = render(activeMask);
            REQUIRE(grass.greenDepthOk > 0);
            ctx->ClearState();
            const auto pristine = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            const auto before = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
            // Grass winners have a negative ownership tag. Both snapshots
            // still receive standard positive depth and opaque color.
            CHECK(ReadTexels32(dev.Get(), ctx.Get(), copyZ.tex.Get()) == before);
            CHECK(ReadTexels32(dev.Get(), ctx.Get(), post.tex.Get()) == before);
            CHECK(ReadTexels32(dev.Get(), ctx.Get(), copyColor.tex.Get()) == pristine);
            image.Prepare(ctx.Get(), pristine);
            if (p.blendNearFog) {
                image.fog.constants.sunViewAmount = {0, 0, 1, 1};
                const float surface[]{.5f, .5f, 0.f, 0.f};
                ctx->ClearRenderTargetView(image.inputs[2].rtv.Get(), surface);
            }
            REQUIRE(r.CaptureBeforeFog(color.rtv.Get(), mode >= 2 ? color.srv.Get() : nullptr));
            CHECK(r.HasFogMask() == (mode >= 2));
            ctx->ClearRenderTargetView(color.rtv.Get(), tint);
            REQUIRE(r.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(),
                                         deferred ? &image.fog : nullptr));
            const auto after = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
            const auto final = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
            CHECK(std::equal(before.begin(), before.end(), after.begin(), after.end()));
            std::size_t errors = 0;
            for (std::size_t i = 0; i < before.size(); ++i) {
                const bool hit = (before[i] & 0xffffffu) != 0xffffffu;
                if (hit)
                    errors += HalfAt(pristine, i, 3) != 1.f;
                for (int c = 0; c < 4; ++c) {
                    const float expected = !deferred && hit && c < 3 ? HalfAt(pristine, i, c) : tint[c];
                    errors += HalfAt(final, i, c) != expected;
                }
            }
            CHECK(errors == 0u);
        }
        p = saved;
    };
    checkGrassFog();
    const GrassRun opaque = render(activeMask);
    const auto& info = r.GrassInfo();
    std::printf("[grass] window %u cells / %u instances; tested %u, active-cell culled %u, distance culled %u, frustum %u, Hi-Z %u, visible %u, "
                "chunks %u, draws %u; green px %zu (depth ok %zu), other %zu\n",
        info.windowCells, info.windowInstances, opaque.stats.Tested(), opaque.stats.ActiveCellCulled(), opaque.stats.DistanceCulled(),
        opaque.stats.FrustumCulled(), opaque.stats.HiZCulled(), opaque.stats.Visible(), opaque.stats.Chunks(), opaque.draws, opaque.green,
        opaque.greenDepthOk, opaque.otherChanged);
    REQUIRE(opaque.stats.valid);
    CHECK(info.windowCells == 3u);                    // cell (8, 0) is out of reach throughout the camera cell
    CHECK(info.windowInstances == 27u);
    CHECK(opaque.stats.Tested() == 27u);
    CHECK(opaque.stats.ActiveCellCulled() == 10u);    // 100% of the loaded-cell grass excluded
    CHECK(opaque.stats.DistanceCulled() == 5u);       // 100% of the grass beyond GrassMaxDistance culled
    CHECK(opaque.stats.Visible() == 12u);
    CHECK(opaque.stats.Chunks() == 12u);
    CHECK(opaque.stats.Overflow() == 0u);
    CHECK(opaque.draws == 1u);
    CHECK(opaque.green > 300u);
    CHECK(opaque.greenDepthOk == opaque.green);       // Skyrim depth written through the Reverse-Z composite

    // Same grass with the active cell released: its (closer, larger) cards appear too.
    const GrassRun released = render(allVisible);
    CHECK(released.stats.ActiveCellCulled() == 0u);
    CHECK(released.stats.Visible() == 22u);
    CHECK(released.green > opaque.green);

    // Pull objects into a loaded cell without admitting its grass. Change the
    // grass mask alone, then verify both ways back to the shared t7 binding.
    {
        p.grassCellVisibleBitmask = activeMask;
        const auto split = render(allVisible);
        CHECK(r.IsCellVisible(activeCell));
        CHECK(split.stats.ActiveCellCulled() == 10u);
        CHECK(split.stats.Visible() == 12u);
        CHECK(split.green == opaque.green);
        auto bothLoaded = activeMask;
        const auto next = CellGridIndex(1, 0);
        bothLoaded[next / 32u] &= ~(1u << (next % 32u));
        r.SetDistantGrass(true, 12000.f, 3500.f);
        p.grassCellVisibleBitmask = bothLoaded;
        const auto hidden = render(allVisible);
        CHECK(hidden.stats.ActiveCellCulled() == 22u);
        CHECK(hidden.green == 0);
        CHECK(r.IsCellVisible(next));
        r.SetDistantGrass(true, 12000.f);
        p.grassCellVisibleBitmask = allVisible;
        CHECK(render(activeMask).green == released.green);
        CHECK_FALSE(r.IsCellVisible(activeCell));
        p.grassCellVisibleBitmask = activeMask;
        CHECK(render(activeMask).green == opaque.green);
        p.grassCellVisibleBitmask = {};
        CHECK(render(allVisible).green == released.green);
        // The plants of a cell the game takes over go one by one, and only those.
        std::vector<GrassLeaving> leaving{{activeCell, 1.f}};
        p.grassLeaving = leaving;
        CHECK(render(allVisible).green == released.green);
        auto last = released.stats.Visible();
        for (const float keep : {.75f, .5f, .25f, 0.f}) {
            leaving[0].keep = keep;
            const auto some = render(allVisible);
            CHECK(some.stats.Visible() + some.stats.ActiveCellCulled() == 22u);
            CHECK(some.stats.Visible() <= last);
            if (keep == .5f) CHECK((some.stats.Visible() > 12u && some.stats.Visible() < 22u));
            last = some.stats.Visible();
        }
        CHECK(last == 12u);
        p.grassLeaving = {};
    }

    // Depth and fog must use real world distance on both sides of the
    // transition. At 2k the green source cards are clear, at 6k fully red.
    {
        const auto saved = p;
        p.fogNear = 3000.f;
        p.fogFar = 5000.f;
        p.fogNearColor = p.fogFarColor = {1.f, 0.f, 0.f};
        p.fogPower = p.fogClamp = 1.f;
        const auto fogged = render(activeMask);
        CHECK(fogged.green == 0);
        CHECK(fogged.otherChanged == opaque.green);
        auto nearMask = allVisible;
        const auto next = CellGridIndex(1, 0);
        nearMask[next / 32u] &= ~(1u << (next % 32u));
        const auto clear = render(nearMask);
        CHECK(clear.green > 0);
        CHECK(clear.otherChanged == 0);
        p = saved;
    }

    // Two loaded cells, one beyond the calibrated reach of native grass.
    // The nearer ten roots remain excluded. The far twelve must give
    // exactly the coverage of the original outside-grid render.
    {
        auto expanded = activeMask;
        const auto next = CellGridIndex(1, 0);
        expanded[next / 32u] &= ~(1u << (next % 32u));
        const auto updates = info.windowUpdates;
        const auto strict = render(expanded);
        REQUIRE(strict.stats.ActiveCellCulled() == 22);
        REQUIRE(strict.green == 0);
        r.SetDistantGrass(true, 12000.f, 3500.f);
        const auto filled = render(expanded);
        CHECK(filled.stats.ActiveCellCulled() == 10);
        CHECK(filled.stats.Visible() == 12);
        CHECK(filled.green == opaque.green);
        CHECK(filled.greenDepthOk == filled.green);
        CHECK(filled.stats.Overflow() == 0);
        CHECK(render(activeMask).green == opaque.green);
        for (float limit : {0.f, 1.f, -200.f, 12000.f, std::numeric_limits<float>::infinity()}) {
            r.SetDistantGrass(true, 12000.f, limit);
            CHECK(render(expanded).stats.ActiveCellCulled() == 22);
        }
        r.SetDistantGrass(true, 12000.f);
        CHECK(info.windowUpdates == updates);
    }

    // Reuse the physical slots across camera-cell changes, including a sparse
    // range of retained slots, eviction, and a teleport past the whole cache.
    {
        auto moveTo = [&](float x) {
            p.cameraWorldPos.x = p.posAdjust.x = p.prevPosAdjust.x = x;
            r.InvalidateHiZHistory();
            return render(activeMask);
        };
        const auto initialUpdates = info.windowUpdates;
        CHECK(moveTo(500.0f).stats.Tested() == 27u);
        CHECK(info.windowUpdates == initialUpdates + 1u);
        CHECK(info.windowUploadCalls == 0u);
        CHECK(info.windowMB == 0.0);
        CHECK(info.windowDescriptorBytes > 0u);
        CHECK(moveTo(19000.0f).stats.Tested() == 17u);
        CHECK(info.windowUploadCalls == 0u);
        const auto newCell = moveTo(23000.0f);
        CHECK(newCell.stats.Tested() == 10u);
        CHECK(newCell.stats.Visible() == 5u);
        CHECK(newCell.green > 0u);
        CHECK(info.windowUploadCalls == 1u);
        CHECK(info.windowMB == 64.0 * sizeof(SgrsGrassInstance) / 1048576.0);
        const auto back = moveTo(eye.x);
        CHECK(back.green == opaque.green);
        CHECK(back.stats.ActiveCellCulled() == 10u);
        CHECK(info.windowMB == 128.0 * sizeof(SgrsGrassInstance) / 1048576.0);
        CHECK(moveTo(95000.0f).green == 0u);
        CHECK(info.windowInstances == 0u);
        CHECK(info.windowDescriptorBytes == 0u);
        CHECK(moveTo(eye.x).green == opaque.green);
        CHECK(info.windowMB == 192.0 * sizeof(SgrsGrassInstance) / 1048576.0);
    }

    // Alpha-tested cut-out texture: the transparent upper half of every card is discarded.
    {
        SgrsGrassCache grass = makeGrass("textures\\landscape\\grass\\cutout.dds");
        const std::vector<std::uint32_t> slices = ResolveGrassDiffuseSlices(grass, atlas);
        CHECK(slices[0] == cutoutSlice);
        REQUIRE(r.UploadGrassCache(std::move(grass), slices, &err));
    }
    const GrassRun cutout = render(activeMask);
    const double ratio = opaque.green ? static_cast<double>(cutout.green) / static_cast<double>(opaque.green) : 0.0;
    std::printf("[grass] alpha-test cut-out: %zu green px vs %zu opaque (%.2f)\n", cutout.green, opaque.green, ratio);
    CHECK(cutout.stats.Visible() == 12u);
    CHECK(ratio > 0.3);
    CHECK(ratio < 0.7);

    // Some caches contain roots well outside the nominal cell. Keep the
    // runtime owner even though the upload window follows placement bounds.
    {
        auto grass = makeGrass("landscape\\grass\\opaque.dds");
        grass.cells[1].cellX = 30;
        const std::vector<std::uint32_t> slices{ 1u };
        REQUIRE(r.UploadGrassCache(std::move(grass), slices, &err));
        CHECK(render(activeMask).green == opaque.green);
        auto mask = activeMask;
        const auto owner = CellGridIndex(30, 0);
        mask[owner >> 5] &= ~(1u << (owner & 31u));
        CHECK(render(mask).green == 0);
    }

    // Production skips the per-root diagnostic counters. Check the cell
    // sphere, detached owners, native handoff and the zero-code fallback
    // against the original per-root coverage, including depth.
    {
        const auto saved = p;
        const std::vector<std::uint32_t> referenceSlices{1u};
        REQUIRE(r.UploadGrassCache(makeGrass("landscape\\grass\\opaque.dds"), referenceSlices, &err));
        const auto canonical = render(activeMask);
        REQUIRE(canonical.green == opaque.green);
        const auto expected = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
        D3D11NaniteRenderer production;
        auto live = cfg;
        live.collectGrassStats = false;
        live.candidateCapacity = 64; // Less than one 256-lane tile of scratch for ordered cards.
        REQUIRE(production.InitializeExternal(dev.Get(), ctx.Get(), live, StandaloneShaders(SNAN_SHADER_DIR), &err));
        production.SetDiffuseAtlas(views[0].Get(), views[1].Get());
        for (int owner : {1, -5, 30, 190}) {
            auto grass = makeGrass("landscape\\grass\\opaque.dds");
            grass.cells[1].cellX = owner;
            // The nominally nearby owner at -5 is behind the camera.
            const std::vector<std::uint32_t> slices{1u};
            REQUIRE(production.UploadGrassCache(std::move(grass), slices, &err));
            production.SetDistantGrass(true, 12000.f);
            auto run = [&](const std::vector<UINT>& mask) {
                auto frame = saved;
                frame.cellVisibleBitmask = mask;
                ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);
                REQUIRE(production.RenderIntoExternalTargets(frame));
                ctx->ClearState();
                return ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
            };
            const auto visible = run(activeMask);
            CHECK(std::equal(visible.begin(), visible.end(), expected.begin(), expected.end()));
            const auto bit = CellGridIndex(owner, 0);
            if (bit == kInvalidCell) continue;
            auto loaded = activeMask;
            loaded[bit >> 5] &= ~(1u << (bit & 31u));
            const auto hidden = run(loaded);
            CHECK(std::all_of(hidden.begin(), hidden.end(), [](auto d) { return d == 0x00ffffffu; }));
            production.SetDistantGrass(true, 12000.f, 3500.f);
            const auto filled = run(loaded);
            CHECK(std::equal(filled.begin(), filled.end(), expected.begin(), expected.end()));
        }
        snan::pipeline::GrassLod fallbackLod;
        fallbackLod.entries.push_back({ 0, 1, 151, 150, 150 });
        fallbackLod.rgba.resize(snan::pipeline::GrassLod::sliceBytes);
        REQUIRE(production.UploadGrassCache(makeGrass("landscape\\grass\\opaque.dds"), referenceSlices, &err, &fallbackLod));
        production.SetDistantGrass(true, 12000.f);
        auto frame = saved;
        frame.cellVisibleBitmask = activeMask;
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);
        REQUIRE(production.RenderIntoExternalTargets(frame));
        CHECK(production.GrassInfo().cardOrder == GrassCardOrder::Append);
        CHECK(production.IndirectDrawCallsLastFrame() == 2);
        const auto transparent = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
        CHECK(std::all_of(transparent.begin(), transparent.end(), [](auto d) { return d == 0x00ffffffu; }));
        ctx->ClearState();
        if (debugLayer) CHECK(production.DrainDebugMessages().empty());
        production.Shutdown();
    }

    // Two material variants with one topology share a draw. Include an unreferenced gap and a second
    // topology beyond the first CSGrassArgs workgroup. Every card must cover exactly the original pixels.
    {
        auto grass = makeGrass("landscape\\grass\\opaque.dds");
        const auto base = grass.meshes[0];
        grass.meshes.push_back(base);
        for (unsigned j = 1; j <= 66; ++j) {
            auto variant = base;
            variant.indexOffset = static_cast<std::uint32_t>(grass.indices.size());
            grass.indices.insert(grass.indices.end(), j * 3u, 0u);
            grass.indices.insert(grass.indices.end(), { 0, 1, 2, 0, 2, 3 });
            variant.indexCount = j * 3u + 6u;
            grass.meshes.push_back(variant);
        }
        for (std::size_t i = 0; i < grass.instances.size(); ++i) {
            grass.instances[i].packed |= (i % 3 == 0 ? 67u : static_cast<std::uint32_t>(i % 2u));
        }
        const std::vector<std::uint32_t> slices(grass.meshes.size(), 1u);
        REQUIRE(r.UploadGrassCache(std::move(grass), slices, &err));
        const auto indexed = render(activeMask);
        CHECK(indexed.stats.Visible() == opaque.stats.Visible());
        CHECK(indexed.green == opaque.green);
        CHECK(indexed.greenDepthOk == opaque.greenDepthOk);
        CHECK(indexed.draws == 3u); // two triangle lists, and the thinned draw of the longer one
        // The coarse hull of a flat card is that card. Its plants fill the shared range from the other end.
        r.SetGrassThinning(1e6f);
        const auto thinned = render(activeMask);
        CHECK(thinned.stats.Visible() == opaque.stats.Visible());
        CHECK(thinned.green == opaque.green);
        CHECK(thinned.greenDepthOk == opaque.greenDepthOk);
        r.SetGrassThinning(0.0f);
        CHECK(render(activeMask).green == opaque.green);
        const auto again = render(allVisible);
        CHECK(again.green == released.green);
        CHECK(again.stats.Visible() == released.stats.Visible());
    }

    // A transparent SLOD makes the far representation distinguishable from the
    // opaque source. The loaded cell is never drawn, even when both draws exist.
    for (const auto layers : { 4u, 2u }) {
        snan::pipeline::GrassLod lod;
        lod.layerCount = layers;
        lod.entries.push_back({ 0, 1, 151, 150, 150 });
        lod.rgba.resize(snan::pipeline::GrassLod::sliceBytes);
        if (layers == 2) {
            // Make both unused slots opaque. A wrong slot, draw count or azimuth
            // wrap must be visible against the otherwise transparent proxy.
            std::size_t pixel = 0;
            for (UINT w = 256; w >= 32; w >>= 1) {
                for (UINT y = 0; y < w; ++y) {
                    for (UINT x = 0; x < w; ++x, pixel += 4) {
                        const UINT slot = x / (w / 8u) % 4u;
                        if (slot == 0u || slot == 3u) {
                            lod.rgba[pixel + 1] = 200;
                            lod.rgba[pixel + 3] = 255;
                        }
                    }
                }
            }
        }
        const std::vector<std::uint32_t> slices{ 1 };
        auto grass = makeGrass("landscape\\grass\\opaque.dds");
        REQUIRE(r.UploadGrassCache(grass, slices, &err, &lod));
        REQUIRE(r.GrassInfo().lodMeshes == 1);
        const auto proxy = render(activeMask);
        CHECK(proxy.draws == 2);
        CHECK(r.GrassInfo().cardOrder == GrassCardOrder::Ordered);
        CHECK(proxy.stats.Visible() == opaque.stats.Visible());
        CHECK(proxy.green == 0);
        CHECK(render(allVisible).green > 0);
        auto oblique = [&] {
            // Keep this camera in the fully distant band while interpolating
            // between azimuths at both a horizontal and a vertical angle.
            const auto saved = p;
            const auto tilted = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(6000.f, 2050.f, -1400.f, 0.f),
                                                 XMVectorSet(0.f, 0.f, 1.f, 0.f));
            p.view = Store(tilted);
            p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(tilted * proj);
            p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = XMFLOAT3{ -500.f, -50.f, 1550.f };
            auto pixels = render(activeMask);
            p = saved;
            return pixels;
        };
        const auto emptyTilted = oblique();
        CHECK(emptyTilted.stats.Visible() == 12u);
        CHECK(emptyTilted.green == 0u);
        // A live INI reload reuses this window and the original SGRS allocations.
        r.SetGrassLod(false);
        const auto reverted = render(activeMask);
        CHECK(reverted.draws == 1);
        CHECK(r.GrassInfo().cardOrder == GrassCardOrder::Off);
        CHECK(reverted.green == opaque.green);
        CHECK(reverted.greenDepthOk == opaque.greenDepthOk);
        r.SetGrassLod(true);
        CHECK(render(activeMask).green == 0);

        for (std::size_t i = 0; i < lod.rgba.size(); i += 4) {
            lod.rgba[i + 1] = 200;
            lod.rgba[i + 3] = 255;
        }
        REQUIRE(r.UploadGrassCache(grass, slices, &err, &lod));
        const auto solid = render(activeMask);
        CHECK(solid.green > 0);
        CHECK(solid.greenDepthOk == solid.green);
        CHECK(!solid.stats.Overflow());
        r.SetGrassBrightness(1.5f);
        const auto brighter = render(activeMask);
        CHECK(brighter.green == solid.green);
        CHECK(std::abs(brighter.greenSum - 1.5 * solid.greenSum) < .002 * solid.greenSum);
        r.SetGrassBrightness(1.f);
        checkGrassFog();
        const auto solidTilted = oblique();
        CHECK(solidTilted.green > 0u);
        CHECK(solidTilted.greenDepthOk == solidTilted.green);

        // Some NGIO cells place different plants at exactly the same root.
        // Their distant cards can tie in depth. The earliest surviving
        // placement must win independently of the GPU workgroup schedule.
        {
            auto tied = grass;
            auto pair = lod;
            tied.meshes.push_back(grass.meshes.front());
            pair.entries.push_back({ 1, 1, 151, 150, 150 });
            const auto stride = pair.rgba.size();
            pair.rgba.resize(2 * stride);
            for (std::size_t i = stride; i < pair.rgba.size(); i += 4) {
                pair.rgba[i] = 200;
                pair.rgba[i + 3] = 255;
            }
            const auto root = grass.instances[12];
            tied.cells = { grass.cells[1] };
            tied.cells[0].instanceOffset = 0;
            tied.cells[0].instanceCount = 512;
            const std::vector<std::uint32_t> pairSlices{ 1, 1 };
            std::vector<UINT> refDepth;
            for (const auto first : { 0u, 31u, 32u, 63u, 64u, 255u, 256u, 511u }) {
                CAPTURE(first, layers);
                tied.instances.assign(512, root);
                for (UINT i = 0; i < first; ++i) tied.instances[i].pos[0] = 14000.f;
                for (UINT i = first + 1; i < tied.instances.size(); ++i) tied.instances[i].packed |= 1u;
                REQUIRE(r.UploadGrassCache(tied, pairSlices, &err, &pair));
                REQUIRE(r.GrassInfo().lodMeshes == 2);
                for (int repeat = 0; repeat < 3; ++repeat) {
                    const auto out = render(activeMask);
                    REQUIRE(out.stats.Visible() == 512 - first);
                    REQUIRE(out.green > 0);
                    CHECK(out.otherChanged == 0);
                    CHECK(out.draws == 2);
                    const auto z = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
                    if (refDepth.empty()) refDepth = z;
                    CHECK(bool(refDepth == z));
                }
            }
        }

        // One malformed slice invalidates the companion without losing native grass.
        lod.entries[0].diffuse = 2;
        REQUIRE(r.UploadGrassCache(grass, slices, &err, &lod));
        REQUIRE(r.GrassInfo().lodMeshes == 0);
        CHECK(render(activeMask).green == opaque.green);

        // The visible list starts too small for both representations and grows to hold them.
        lod.entries[0].diffuse = 1;
        std::fill(lod.rgba.begin(), lod.rgba.end(), 0);
        auto tuft = grass.instances[10];
        auto cell = grass.cells[1];
        cell.instanceOffset = 0;
        cell.instanceCount = 600;
        grass.cells.assign(1, cell);
        grass.instances.assign(600, tuft);
        REQUIRE(r.UploadGrassCache(std::move(grass), slices, &err, &lod));
        REQUIRE(r.GrassInfo().lodMeshes == 1);
        const auto grown = render(activeMask);
        CHECK(grown.stats.Visible() == 600u);
        CHECK(grown.draws == 2);
        CHECK(!grown.stats.Overflow());
        CHECK(grown.green == 0); // every plant took its card, which is transparent here
    }

    // Rotate an off-center card into a single uncovered pixel in the trailing odd column.
    // A missing yaw, a wrong high-byte mesh ID or a dropped Hi-Z edge must not hide it.
    {
        auto grass = makeGrass("landscape\\grass\\opaque.dds");
        grass.cells.resize(1);
        grass.cells[0].instanceCount = 1;
        grass.instances.resize(1);
        for (auto& v : grass.vertices) v.pos[0] += 400.0f;
        grass.meshes[0].boundingRadius = 550.0f;
        const auto card = grass.meshes[0];
        grass.meshes.resize(202, card);
        std::vector<std::uint32_t> slices(202, 0u);
        slices.back() = 1u;

        const float z = XMVectorGetZ(XMVector3TransformCoord(XMVectorSet(6000, 0, 0, 1), view * proj));
        const auto point = XMVector3Unproject(XMVectorSet(W - 0.5f, H * 0.5f, z, 1), 0, 0, W, H, 0, 1, proj, view, XMMatrixIdentity());
        auto& tuft = grass.instances[0];
        tuft.packed = PackGrassInstanceMeta(201, 4.712389f, 1.0f, 1.0f);
        const float angle = float((tuft.packed >> 8) & 255) * (6.28318530718f / 255.0f);
        const float offset = 400.0f * (0.25f + float((tuft.packed >> 16) & 255) * (2.0f / 255.0f));
        tuft.pos[0] = eye.x + XMVectorGetX(point) - offset * std::cos(angle);
        tuft.pos[1] = eye.y + XMVectorGetY(point) - offset * std::sin(angle);
        tuft.pos[2] = eye.z + XMVectorGetZ(point) - 50.0f;
        REQUIRE(r.UploadGrassCache(std::move(grass), slices, &err));

        p.skyrimDepthSRV = depth.srv.Get();
        p.sceneDepthHiZ = true;
        std::vector<UINT> pixels(W * H, 0x00800000u);
        auto seeded = [&]() {
            D3D11_TEXTURE2D_DESC desc{};
            depth.tex->GetDesc(&desc);
            const D3D11_SUBRESOURCE_DATA init{ pixels.data(), W * 4u, 0 };
            ComPtr<ID3D11Texture2D> seed;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, &init, &seed)));
            return render(allVisible, seed.Get());
        };
        const auto hidden = seeded();
        CHECK(hidden.stats.HiZCulled() == 1u);
        CHECK(hidden.green == 0u);
        pixels[(H / 2) * W + W - 1] = 0x00FFFFFFu;
        p.enableHiZ = false;
        const auto reference = seeded();
        REQUIRE(reference.green == 1u);
        p.enableHiZ = true;
        const auto visible = seeded();
        CHECK(visible.stats.Visible() == 1u);
        CHECK(visible.green == reference.green);
        CHECK(visible.greenDepthOk == 1u);
    }

    // Disabled grass draws nothing and issues no draw.
    r.SetDistantGrass(false, 12000.0f);
    const GrassRun off = render(activeMask);
    CHECK(off.green == 0u);
    CHECK(off.draws == 0u);
    CHECK_FALSE(off.stats.valid);

    // Even with stale grass counters from a public frame, a private prewarm should only
    // gather the new window. The next public draw must consume that same window.
    {
        r.ClearScene();
        const Scene hero = BuildSingleHeroFlyInScene();
        r.AddAsset(hero.assets[0]);
        r.AddInstance(0, hero.instances[0].world, activeCell);
        REQUIRE(r.CommitScene(&err));
        r.SetDiffuseAtlas(views[0].Get(), views[1].Get());
        const std::vector<std::uint32_t> slices{1};
        REQUIRE(r.UploadGrassCache(makeGrass("landscape\\grass\\opaque.dds"), slices, &err));
        r.SetDistantGrass(true, 12000.f);
        p.sceneDepthHiZ = false;
        p.skyrimDepthSRV = nullptr;
        REQUIRE(render(activeMask).stats.valid);
        REQUIRE(r.ReadbackLastFrameStats().valid);
        const auto updates = r.GrassInfo().windowUpdates;
        r.SetDistantGrass(true, 13000.f);
        auto frame = p;
        frame.cellVisibleBitmask = activeMask;
        REQUIRE(r.PrewarmExternalView(frame));
        REQUIRE(r.ReadbackLastFrameStats().valid);
        CHECK(r.GrassInfo().windowUpdates == updates + 1);
        CHECK(r.GrassInfo().windowInstances > 0);
        CHECK_FALSE(r.ReadbackGrassStats().valid);
        CHECK(r.GrassInfo().cardOrder == GrassCardOrder::Off);
        r.ResetPrewarm();
        const auto first = render(activeMask);
        REQUIRE(first.stats.valid);
        CHECK(first.stats.Visible() > 0);
        CHECK(r.GrassInfo().windowUpdates == updates + 1);
    }

    if (debugLayer) {
        const auto msgs = r.DrainDebugMessages();
        for (std::size_t i = 0; i < msgs.size() && i < 10; ++i) {
            std::printf("  D3D11: %s\n", msgs[i].c_str());
        }
        CHECK(msgs.empty());
    }
    r.Shutdown();
    ctx->ClearState();
}

TEST_CASE("ReloadShaders atomically recompiles and rolls back on compile error", "[stage1][gpu][shader-reload]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const UINT flags = test::MakeDevice(dev, ctx);

    namespace fs = std::filesystem;
    const fs::path srcDir = StandaloneShaders(SNAN_SHADER_DIR);
    const fs::path tempDir = fs::temp_directory_path() /
        ("snan_shader_reload_" + std::to_string(GetCurrentProcessId()) + "_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{tempDir};

    std::error_code ec;
    fs::create_directories(tempDir, ec);
    REQUIRE_FALSE(ec);
    for (const auto& entry : fs::directory_iterator(srcDir, ec)) {
        REQUIRE_FALSE(ec);
        if (entry.is_regular_file()) {
            fs::copy_file(entry.path(), tempDir / entry.path().filename(), fs::copy_options::overwrite_existing, ec);
            REQUIRE_FALSE(ec);
        }
    }

    constexpr UINT w = 256, h = 160;
    auto color = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto depth = MakeDepthTarget(dev.Get(), w, h);
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    std::string err;
    REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, tempDir, &err));

    const Scene scene = BuildSingleHeroFlyInScene();
    REQUIRE(UploadScene(renderer, scene, &err));

    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const Camera cam = CameraFromScene(scene);
    const auto eye = XMLoadFloat3(&cam.position);
    const auto fwd = XMVector3Normalize(XMLoadFloat3(&cam.forward));
    const auto view = XMMatrixLookToRH(eye, fwd, XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(XMConvertToRadians(60.f), float(w) / float(h), p.zNear, cam.zFar);
    p.view = Store(view);
    p.projY = 1.f / std::tan(XMConvertToRadians(30.f));
    p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = cam.position;
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.enableHiZ = false;
    p.sunDir = {.5f, .5f, .7071f};
    p.sunColor = {1.f, 1.f, 1.f};
    p.skyAmbient = {.2f, .2f, .25f};
    p.groundAmbient = {.1f, .1f, .1f};

    auto draw = [&] {
        const float clear[4]{};
        ctx->ClearRenderTargetView(color.rtv.Get(), clear);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        const auto stats = renderer.ReadbackLastFrameStats();
        REQUIRE(stats.valid);
        REQUIRE(stats.VisibleTriangles() > 0u);
        return ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
    };

    const auto baseline = draw();
    REQUIRE(renderer.ReloadShaders(&err));
    const auto afterValidReload = draw();
    CHECK(ImageMismatch(afterValidReload, baseline, 0) == 0.0);

    // Edit NaniteDraw.hlsl selectively and verify live shader output visibly changes.
    {
        std::string code;
        {
            std::ifstream in(tempDir / "NaniteDraw.hlsl", std::ios::binary);
            code.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }
        const std::string needle = "o.color = float4(color, 1.0f);";
        const auto pos = code.find(needle);
        REQUIRE(pos != std::string::npos);
        code.replace(pos, needle.size(), "o.color = float4(0.0f, 1.0f, 0.0f, 1.0f);");
        std::ofstream out(tempDir / "NaniteDraw.hlsl", std::ios::binary | std::ios::trunc);
        out << code;
    }
    err.clear();
    REQUIRE(renderer.ReloadShaders(&err));
    const auto afterEditReload = draw();
    CHECK(ImageMismatch(afterEditReload, baseline, 0) > 0.001);

    // Corrupt NaniteDraw.hlsl and verify ReloadShaders fails cleanly without breaking subsequent draws.
    {
        std::ofstream bad(tempDir / "NaniteDraw.hlsl", std::ios::binary | std::ios::trunc);
        bad << "THIS IS INTENTIONAL SYNTAX ERROR FOR RELOAD TEST;\n";
    }
    err.clear();
    CHECK_FALSE(renderer.ReloadShaders(&err));
    CHECK_FALSE(err.empty());
    const auto afterFailedReload = draw();
    CHECK(ImageMismatch(afterFailedReload, afterEditReload, 0) == 0.0);

    // Restore valid NaniteDraw.hlsl and verify ReloadShaders recovers exact baseline output.
    fs::copy_file(srcDir / "NaniteDraw.hlsl", tempDir / "NaniteDraw.hlsl", fs::copy_options::overwrite_existing, ec);
    REQUIRE_FALSE(ec);
    err.clear();
    REQUIRE(renderer.ReloadShaders(&err));
    const auto afterRecovery = draw();
    CHECK(ImageMismatch(afterRecovery, baseline, 0) == 0.0);

    // An unavailable optional extension must not spoil startup or reload.
    // On supported GPUs the restored header must re-enable single pass.
    p.softwareRaster = true;
    p.forceSm5Raster = true;
    const auto portable = draw();
    CHECK_FALSE(renderer.UsingNvapiRaster());
    p.forceSm5Raster = false;
    REQUIRE(fs::remove(tempDir / "NvAtomic64.hlsli"));
    REQUIRE(renderer.ReloadShaders(&err));
    CHECK(draw() == portable);
    CHECK_FALSE(renderer.UsingNvapiRaster());
    fs::copy_file(srcDir / "NvAtomic64.hlsli", tempDir / "NvAtomic64.hlsli");
    REQUIRE(renderer.ReloadShaders(&err));
    CHECK(draw() == portable);
    CheckRequiredNvapi(renderer);

    if (flags) CHECK(renderer.DrainDebugMessages().empty());
    renderer.Shutdown();
    ctx->ClearState();
}

TEST_CASE("Stage1: opaque external-glow windows emit warm radiance at night and stay unchanged by day", "[stage1][gpu]")
{
    auto r = MakeRenderer(192, 128);
    Scene plain = BuildSingleHeroFlyInScene();
    REQUIRE_FALSE(plain.assets.empty());
    REQUIRE_FALSE(plain.assets[0].materials.empty());
    // Darken base albedo so night window emission stands out clearly without clipping.
    plain.assets[0].materials[0].baseColor[0] = 0.25f;
    plain.assets[0].materials[0].baseColor[1] = 0.25f;
    plain.assets[0].materials[0].baseColor[2] = 0.25f;

    Scene glowing = plain;
    glowing.assets[0].materials[0].flags |= kMaterialFlagExternalGlow;
    glowing.assets[0].materials[0].emissiveMultiple = 2.0f;

    const Camera cam = CameraFromScene(plain);
    RenderSettings daySettings;
    daySettings.enableHiZ = false;
    daySettings.windowGlowColor = { 0.0f, 0.0f, 0.0f };
    RenderSettings nightSettings = daySettings;
    nightSettings.windowGlowColor = { 0.42f, 0.235f, 0.076f };

    auto renderImage = [&](const Scene& sc, const RenderSettings& s) {
        std::string err;
        REQUIRE(UploadScene(*r, sc, &err));
        const auto stats = RenderAndRead(*r, cam, s, 1);
        REQUIRE(stats.valid);
        REQUIRE(stats.VisibleTriangles() > 0u);
        std::vector<std::uint32_t> rgba;
        REQUIRE(r->ReadbackColorRgba8(rgba));
        return rgba;
    };

    const auto plainDay = renderImage(plain, daySettings);
    const auto plainNight = renderImage(plain, nightSettings);
    const auto glowDay = renderImage(glowing, daySettings);
    const auto glowNight = renderImage(glowing, nightSettings);

    CHECK(ImageMismatch(glowDay, plainDay, 0) == 0.0);
    CHECK(ImageMismatch(plainNight, plainDay, 0) == 0.0);
    CHECK(ImageMismatch(glowNight, glowDay, 5) > 0.01);

    // Count pixels that became noticeably warmer/brighter (R gain > G gain > B gain).
    std::size_t warmLitPixels = 0;
    for (std::size_t i = 0; i < glowNight.size(); ++i) {
        const int r0 = static_cast<int>(glowDay[i] & 0xFFu);
        const int g0 = static_cast<int>((glowDay[i] >> 8) & 0xFFu);
        const int b0 = static_cast<int>((glowDay[i] >> 16) & 0xFFu);
        const int r1 = static_cast<int>(glowNight[i] & 0xFFu);
        const int g1 = static_cast<int>((glowNight[i] >> 8) & 0xFFu);
        const int b1 = static_cast<int>((glowNight[i] >> 16) & 0xFFu);
        const int dr = r1 - r0, dg = g1 - g0, db = b1 - b0;
        if (dr > 30 && dr > dg && dg > db) {
            ++warmLitPixels;
        }
    }
    CHECK(warmLitPixels > 200u);

    // Bind a real 2-slice GlowAtlas where slice 1 is solid black (simulating wooden gable trim
    // inside WRWoodLattice01_g.dds) and verify zero night emission leaks onto unlit pixels.
    D3D11_TEXTURE2D_DESC gd{};
    gd.Width = gd.Height = 4;
    gd.MipLevels = 1;
    gd.ArraySize = 2;
    gd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    gd.SampleDesc.Count = 1;
    gd.Usage = D3D11_USAGE_IMMUTABLE;
    gd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const std::array<std::uint32_t, 16> blackPixels{};
    const D3D11_SUBRESOURCE_DATA init[2] = {
        { blackPixels.data(), 16u, 64u },
        { blackPixels.data(), 16u, 64u }
    };
    Microsoft::WRL::ComPtr<ID3D11Texture2D> blackTex;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> blackSrv;
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&gd, init, &blackTex)));
    D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
    srvd.Format = gd.Format;
    srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    srvd.Texture2DArray.MipLevels = 1;
    srvd.Texture2DArray.ArraySize = 2;
    REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(blackTex.Get(), &srvd, &blackSrv)));

    r->SetGlowAtlas(blackSrv.Get());
    glowing.assetGlowSlices = { { 1u } };
    const auto maskedBlackNight = renderImage(glowing, nightSettings);
    CHECK(ImageMismatch(maskedBlackNight, glowDay, 0) == 0.0);
    r->SetGlowAtlas(nullptr);
}

namespace
{
    // An uncompressed DDS file with one level. Pixels are 0xAABBGGRR.
    std::vector<std::uint8_t> MakeRgbaDds(UINT w, UINT h, const std::vector<std::uint32_t>& pixels)
    {
        REQUIRE(pixels.size() == std::size_t(w) * h);
        std::array<std::uint32_t, 32> head{};
        head[0] = 0x20534444; // "DDS "
        head[1] = 124;
        head[2] = 0x100f; // size, pitch and pixel format are given
        head[3] = h;
        head[4] = w;
        head[5] = w * 4;
        head[19] = 32;
        head[20] = 0x41; // RGB with alpha
        head[22] = 32;
        head[23] = 0xff;
        head[24] = 0xff00;
        head[25] = 0xff0000;
        head[26] = 0xff000000;
        head[27] = 0x1000;
        std::vector<std::uint8_t> file(sizeof(head) + pixels.size() * 4);
        std::memcpy(file.data(), head.data(), sizeof(head));
        std::memcpy(file.data() + sizeof(head), pixels.data(), pixels.size() * 4);
        return file;
    }

    constexpr int kDarkWood = 8; // of 255. The shader takes everything up to 0.04 as unlit.

    // Warm panes with a gradient behind dark mullions that do not line up with 4x4 blocks.
    std::vector<std::uint32_t> WindowPattern(UINT w, UINT h)
    {
        std::vector<std::uint32_t> pixels(std::size_t(w) * h);
        for (UINT y = 0; y < h; ++y)
            for (UINT x = 0; x < w; ++x) {
                const float u = (x + 0.5f) / w, v = (y + 0.5f) / h;
                const bool frame = std::fmod(u * 7.f + 0.13f, 1.f) < 0.14f || std::fmod(v * 5.f + 0.29f, 1.f) < 0.11f;
                const float glow = 0.35f + 0.6f * (1.f - v) * (0.7f + 0.3f * std::sin(u * 21.f));
                const auto level = [&](float c, int dark) { return frame ? std::uint32_t(dark) : std::uint32_t(255.f * c * glow + 0.5f); };
                pixels[std::size_t(y) * w + x] = level(1.f, kDarkWood) | level(0.68f, 6) << 8 | level(0.27f, 3) << 16 | 0xff000000u;
            }
        return pixels;
    }

    using Rgb = std::array<float, 3>; // 0..255

    // What the glow atlas samples for its largest level: linear and repeating.
    std::vector<Rgb> SampleTo512(UINT w, UINT h, const std::vector<std::uint32_t>& pixels)
    {
        std::vector<Rgb> out(512u * 512u);
        const auto wrap = [](int i, UINT n) { return UINT((i + int(n)) % int(n)); };
        for (UINT y = 0; y < 512; ++y)
            for (UINT x = 0; x < 512; ++x) {
                const float fx = (x + 0.5f) * w / 512.f - 0.5f, fy = (y + 0.5f) * h / 512.f - 0.5f;
                const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                for (int c = 0; c < 3; ++c) {
                    const auto at = [&](int dx, int dy) {
                        return float((pixels[std::size_t(wrap(iy + dy, h)) * w + wrap(ix + dx, w)] >> (8 * c)) & 255u);
                    };
                    out[y * 512u + x][c] = std::lerp(std::lerp(at(0, 0), at(1, 0), fx - ix), std::lerp(at(0, 1), at(1, 1), fx - ix), fy - iy);
                }
            }
        return out;
    }

    std::vector<Rgb> HalfSize(const std::vector<Rgb>& in, UINT size)
    {
        const UINT n = size / 2;
        std::vector<Rgb> out(std::size_t(n) * n);
        for (UINT y = 0; y < n; ++y)
            for (UINT x = 0; x < n; ++x)
                for (int c = 0; c < 3; ++c)
                    out[y * n + x][c] = (in[2 * y * size + 2 * x][c] + in[2 * y * size + 2 * x + 1][c] +
                                         in[(2 * y + 1) * size + 2 * x][c] + in[(2 * y + 1) * size + 2 * x + 1][c]) / 4.f;
        return out;
    }

    // One level of an RGBA8 array, read back to 0..255 floats.
    std::vector<Rgb> DecodeRgba8(const D3D11_MAPPED_SUBRESOURCE& map, UINT size)
    {
        std::vector<Rgb> out(std::size_t(size) * size);
        for (UINT y = 0; y < size; ++y) {
            const auto* row = static_cast<const std::uint8_t*>(map.pData) + y * map.RowPitch;
            for (UINT x = 0; x < size; ++x)
                out[std::size_t(y) * size + x] = { float(row[x * 4 + 0]), float(row[x * 4 + 1]), float(row[x * 4 + 2]) };
        }
        return out;
    }

    std::uint64_t TextureBytes(ID3D11ShaderResourceView* view)
    {
        ComPtr<ID3D11Resource> resource;
        view->GetResource(&resource);
        return VideoMemoryBytes(resource.Get());
    }
}

TEST_CASE("Glow maps build an RGBA8 atlas with adaptive resolution and zero dark-frame bleed", "[stage1][gpu][glow][vram]")
{
    auto r = MakeRenderer(64, 64);
    struct Source
    {
        UINT w, h;
    };
    // The usual size, smaller, larger, and one that is neither square nor a multiple of four.
    constexpr Source sources[]{ { 512, 512 }, { 128, 128 }, { 1024, 1024 }, { 301, 170 } };
    std::vector<std::vector<std::uint8_t>> files;
    std::vector<std::vector<Rgb>> expected;
    for (const auto& s : sources) {
        const auto pixels = WindowPattern(s.w, s.h);
        files.push_back(MakeRgbaDds(s.w, s.h, pixels));
        expected.push_back(SampleTo512(s.w, s.h, pixels));
    }
    files.push_back({});                              // a map that was not found
    files.push_back(std::vector<std::uint8_t>(200, 7)); // and one that is no texture
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(r->UploadGlowAtlas(files, &error));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    REQUIRE(r->GlowAtlas());

    ComPtr<ID3D11Resource> resource;
    r->GlowAtlas()->GetResource(&resource);
    ComPtr<ID3D11Texture2D> atlas;
    REQUIRE(SUCCEEDED(resource.As(&atlas)));
    D3D11_TEXTURE2D_DESC d{};
    atlas->GetDesc(&d);
    CHECK(d.Format == DXGI_FORMAT_R8G8B8A8_UNORM);
    CHECK(d.Width == 512u);
    CHECK(d.Height == 512u);
    CHECK(d.MipLevels == 10u);
    REQUIRE(d.ArraySize == files.size() + 1);
    D3D11_SHADER_RESOURCE_VIEW_DESC view{};
    r->GlowAtlas()->GetDesc(&view);
    CHECK(view.Texture2DArray.MipLevels == 10u);
    CHECK(view.Texture2DArray.ArraySize == d.ArraySize);

    std::uint64_t plain512 = 0;
    for (UINT size = 512; size; size /= 2) plain512 += 4ull * size * size;
    const auto bytes = r->MeasureVideoMemory().glow;
    CHECK(bytes == VideoMemoryBytes(atlas.Get()));
    CHECK(bytes == plain512 * d.ArraySize);

    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.MiscFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> copy;
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&d, nullptr, &copy)));
    r->Context()->CopyResource(copy.Get(), atlas.Get());
    const auto level = [&](UINT slice, UINT mip) {
        D3D11_MAPPED_SUBRESOURCE map{};
        const auto index = D3D11CalcSubresource(mip, slice, d.MipLevels);
        REQUIRE(SUCCEEDED(r->Context()->Map(copy.Get(), index, D3D11_MAP_READ, 0, &map)));
        auto texels = DecodeRgba8(map, 512u >> mip);
        r->Context()->Unmap(copy.Get(), index);
        return texels;
    };
    for (UINT slice : { 0u, 5u, 6u })
        for (UINT mip = 0; mip < d.MipLevels; ++mip)
            for (const auto& texel : level(slice, mip)) REQUIRE(texel == Rgb{});

    for (UINT i = 0; i < std::size(sources); ++i) {
        CAPTURE(sources[i].w, sources[i].h);
        auto reference = expected[i];
        double worst = 0;
        for (UINT mip = 0; mip < d.MipLevels; ++mip) {
            CAPTURE(mip);
            const auto texels = level(i + 1, mip);
            REQUIRE(texels.size() == reference.size());
            double square = 0, brightest = 0;
            std::size_t dark = 0;
            Rgb mean{};
            for (std::size_t t = 0; t < texels.size(); ++t) {
                const bool off = std::ranges::all_of(reference[t], [](float c) { return c <= kDarkWood + 0.5f; });
                dark += off;
                for (int c = 0; c < 3; ++c) {
                    const double e = double(texels[t][c]) - reference[t][c];
                    square += e * e;
                    mean[c] += float(e / double(texels.size()));
                    if (off) brightest = std::max(brightest, double(texels[t][c]));
                }
            }
            const double rms = std::sqrt(square / double(3 * texels.size()));
            worst = std::max(worst, rms);
            CHECK(rms < 2.0);
            for (float c : mean) CHECK(std::abs(c) < 1.5f);
            if (mip == 0) CHECK(dark > texels.size() / 8);
            CHECK(brightest / 255.0 < 0.04);
            if (mip + 1 < d.MipLevels) reference = HalfSize(reference, 512u >> mip);
        }
        std::printf("[glow] %ux%u -> RGBA8 512x512, worst level rms %.2f/255\n", sources[i].w, sources[i].h, worst);
    }
    std::printf("[glow] %zu maps in %.1f ms, %.2f MiB\n", files.size(), ms, bytes / 1048576.);

    // Heavy modlists (>16 maps) automatically step down to 256x256 RGBA8 to cap VRAM (17.3 MiB for 51 maps).
    std::vector<std::vector<std::uint8_t>> many(17, files[0]);
    REQUIRE(r->UploadGlowAtlas(many, &error));
    REQUIRE(r->GlowAtlas());
    resource.Reset();
    atlas.Reset();
    r->GlowAtlas()->GetResource(&resource);
    REQUIRE(SUCCEEDED(resource.As(&atlas)));
    atlas->GetDesc(&d);
    CHECK(d.Format == DXGI_FORMAT_R8G8B8A8_UNORM);
    CHECK(d.Width == 256u);
    CHECK(d.Height == 256u);
    CHECK(d.MipLevels == 9u);
    CHECK(d.ArraySize == 18u);
    std::uint64_t plain256 = 0;
    for (UINT size = 256; size; size /= 2) plain256 += 4ull * size * size;
    CHECK(r->MeasureVideoMemory().glow == plain256 * 18u);
    CHECK((plain256 * 52u) >> 20 == 17u);

    // No maps at all, and an atlas from outside, replace it.
    REQUIRE(r->UploadGlowAtlas({}, &error));
    CHECK_FALSE(r->GlowAtlas());
    CHECK(r->MeasureVideoMemory().glow == 0u);
    CHECK(r->DrainDebugMessages().empty());
}

TEST_CASE("Compressed window glow renders like the uncompressed map", "[stage1][gpu][glow]")
{
    auto r = MakeRenderer(384, 256);
    Scene scene = BuildSingleHeroFlyInScene();
    for (auto& c : scene.assets.at(0).materials.at(0).baseColor) c = 0.25f;
    scene.assets[0].materials[0].flags |= kMaterialFlagExternalGlow;
    scene.assets[0].materials[0].emissiveMultiple = 1.f;
    scene.assetGlowSlices = { { 1u } };
    const auto pixels = WindowPattern(512, 512);

    // The same levels without compression, as the atlas was stored before.
    ComPtr<ID3D11Texture2D> plain;
    ComPtr<ID3D11ShaderResourceView> plainSrv;
    const CD3D11_TEXTURE2D_DESC desc(DXGI_FORMAT_R8G8B8A8_UNORM, 512, 512, 2, 10, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
        D3D11_USAGE_DEFAULT, 0, 1, 0, D3D11_RESOURCE_MISC_GENERATE_MIPS);
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&desc, nullptr, &plain)));
    REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(plain.Get(), nullptr, &plainSrv)));
    const std::vector<std::uint32_t> black(512 * 512);
    r->Context()->UpdateSubresource(plain.Get(), D3D11CalcSubresource(0, 0, 10), nullptr, black.data(), 2048, 0);
    r->Context()->UpdateSubresource(plain.Get(), D3D11CalcSubresource(0, 1, 10), nullptr, pixels.data(), 2048, 0);
    r->Context()->GenerateMips(plainSrv.Get());

    std::string error;
    RenderSettings night;
    night.enableHiZ = false;
    night.windowGlowColor = { 0.6f, 0.6f, 0.6f };
    auto day = night;
    day.windowGlowColor = {};
    const auto draw = [&](const Camera& camera, const RenderSettings& settings) {
        REQUIRE(RenderAndRead(*r, camera, settings).VisibleTriangles() > 0u);
        std::vector<std::uint32_t> image;
        REQUIRE(r->ReadbackColorRgba8(image));
        return image;
    };
    // Close, and so far away that a small level is read.
    const auto& s = scene.assets[0].boundingSphere;
    scene.instances.at(0) = PlaceInstance(0, -s[0], -s[1], -s[2], 0, 1.f);
    REQUIRE(UploadScene(*r, scene, &error));
    const auto from = [&](float radii) { return MakeCamera({ 0, -radii * s[3], 0 }, { 0, 1, 0 }); };
    const auto camera = from(2.f);
    for (const float away : { 2.f, 10.f }) {
        CAPTURE(away);
        const auto at = from(away);
        r->SetGlowAtlas(plainSrv.Get());
        const auto dark = draw(at, day), reference = draw(at, night);
        const std::vector<std::vector<std::uint8_t>> files{ MakeRgbaDds(512, 512, pixels) };
        REQUIRE(r->UploadGlowAtlas(files, &error));
        const auto compressed = draw(at, night);
        const double lit = ImageMismatch(reference, dark, 12);
        std::printf("[glow] %.0f radii away: %.2f%% lit, %.3f%% off by more than 6, %.3f%% by more than 12\n", away, lit * 100.,
                    ImageMismatch(compressed, reference, 6) * 100., ImageMismatch(compressed, reference, 12) * 100.);
        CHECK(lit > (away < 5.f ? 0.15 : 0.005));
        CHECK(ImageMismatch(compressed, reference, 6) < 0.05 * lit);
        CHECK(ImageMismatch(compressed, reference, 12) < 0.001 * lit);
        CHECK(ImageMismatch(draw(at, day), dark, 0) == 0.);
    }
    // An unreadable map leaves its surface unlit instead of glowing all over.
    REQUIRE(r->UploadGlowAtlas(std::vector<std::vector<std::uint8_t>>(1), &error));
    CHECK(ImageMismatch(draw(camera, night), draw(camera, day), 0) == 0.);
    CHECK(r->DrainDebugMessages().empty());
}

TEST_CASE("Cards with up to 12 GiB draw through smaller index windows at the same triangle limit", "[stage1][cpu][vram]")
{
    constexpr std::uint64_t gib = 1ull << 30;
    struct Card
    {
        std::uint64_t memory, budget;
        std::uint32_t capacity; // in Mi triangles
        std::uint32_t windows;
        std::uint64_t mib;
    };
    // The shipped settings use the doubled limit in two windows: 384 MiB.
    constexpr Card doubled[]{
        { 4 * gib, 0, 64, 8, 96 },        { 8 * gib, 7 * gib, 64, 8, 96 },   { 8 * gib + 1, 7 * gib, 64, 4, 192 },
        { 10 * gib, 9 * gib, 64, 4, 192 }, { 12 * gib, 11 * gib, 64, 4, 192 }, { 12 * gib + 1, 11 * gib, 64, 2, 384 },
        { 16 * gib, 15 * gib, 64, 2, 384 }, { 16 * gib, 11 * gib, 64, 2, 384 }, { 16 * gib, 11 * gib - 1, 64, 4, 192 },
        { 24 * gib, 23 * gib, 64, 2, 384 },
        { 12 * gib, 0, 64, 2, 384 },      { 0, 6 * gib, 64, 2, 384 }, // no budget known, and the software device
    };
    for (const auto& c : doubled) {
        CAPTURE(c.memory, c.budget);
        RendererConfig cfg;
        cfg.compactWorkBuffers = true;
        cfg.visibleTriangleCapacity = c.capacity << 20;
        cfg.ApplyIndexBudget(c.memory, c.budget);
        CHECK(cfg.compactIndexWindows == c.windows);
        CHECK((12ull * cfg.PhysicalTriangleCapacity()) >> 20 == c.mib);
        CHECK(cfg.visibleTriangleCapacity == c.capacity << 20);
    }
    // DoubleTriangleCapacity and CompactWorkBuffers off: one window of 32 Mi triangles.
    for (const auto& c : { Card{ 8 * gib, 0, 32, 4, 96 }, Card{ 12 * gib, 11 * gib, 32, 4, 96 }, Card{ 16 * gib, 15 * gib, 32, 1, 384 } }) {
        CAPTURE(c.memory);
        RendererConfig cfg;
        cfg.ApplyIndexBudget(c.memory, c.budget);
        CHECK(cfg.compactWorkBuffers == (c.windows > 1));
        CHECK((cfg.compactWorkBuffers ? cfg.compactIndexWindows : 1u) == c.windows);
        CHECK((12ull * cfg.PhysicalTriangleCapacity()) >> 20 == c.mib);
    }
    // A choice for even smaller windows stays, small buffers and vertex pulling have nothing to gain.
    RendererConfig eight;
    eight.compactWorkBuffers = true;
    eight.compactIndexWindows = 8;
    eight.ApplyIndexBudget(12 * gib, 11 * gib);
    CHECK(eight.compactIndexWindows == 8u);
    RendererConfig little;
    little.visibleTriangleCapacity = 16u << 20;
    little.ApplyIndexBudget(8 * gib);
    CHECK_FALSE(little.compactWorkBuffers);
    RendererConfig pulled;
    pulled.indexedObjects = false;
    pulled.ApplyIndexBudget(8 * gib);
    CHECK_FALSE(pulled.compactWorkBuffers);
}

TEST_CASE("Any number of index windows draws the same picture without losing a triangle", "[stage1][gpu][compact-work][vram]")
{
    // Leaves come first in the bucket order and must still be drawn after the rocks, across every window.
    Scene scene;
    scene.assets.push_back(GenerateProceduralAsset(ProceduralShape::PineTree, 4, 32));
    scene.assets.push_back(BuildSingleHeroFlyInScene().assets.at(0));
    for (std::uint32_t i = 0; i < 12; ++i) {
        const auto& s = scene.assets[i % 2].boundingSphere;
        const float scale = 100.f / s[3];
        const float x = -330.f + 60.f * i, y = (i % 3) * 90.f;
        scene.instances.push_back(PlaceInstance(i % 2, x - scale * s[0], y - scale * s[1], -scale * s[2], 0, scale));
    }
    const auto camera = MakeCamera({ 0, -700, 40 }, { 0, 1, 0 });
    RenderSettings settings;
    struct Result
    {
        std::vector<std::uint32_t> color, dispatches, draws;
        std::vector<float> depth;
        std::uint32_t triangles{}, most{}, overflow{};
        std::uint64_t indexBytes{}, work{};
    };
    const auto run = [&](std::uint32_t windows, std::uint32_t capacity) {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = 640;
        cfg.height = 240;
        cfg.visibleTriangleCapacity = capacity;
        cfg.compactWorkBuffers = windows > 1;
        cfg.compactIndexWindows = std::max(windows, 2u);
        std::string error;
        test::CheckInitialized(r.Initialize(cfg, &error), error);
        REQUIRE(UploadScene(r, scene, &error));
        CHECK(r.IndexWindowCount() == windows);
        Result result;
        // The first frame has no occlusion history, later ones draw in two phases.
        for (int frame = 0; frame < 3; ++frame) {
            const auto stats = RenderAndRead(r, camera, settings);
            REQUIRE(stats.valid);
            result.triangles = stats.VisibleTriangles();
            result.most = std::max(result.most, stats.VisibleTriangles());
            result.overflow |= stats.OverflowFlags();
            result.dispatches.push_back(r.ComputeDispatchesLastFrame());
            result.draws.push_back(r.IndirectDrawCallsLastFrame());
        }
        REQUIRE(r.ReadbackColorRgba8(result.color));
        REQUIRE(r.ReadbackDepth(result.depth));
        result.indexBytes = r.Summary().visibleTriangleBytes;
        result.work = r.MeasureVideoMemory().work;
        CHECK(r.DrainDebugMessages().empty());
        return result;
    };
    const auto whole = run(1, 4u << 20);
    REQUIRE(whole.overflow == 0);
    REQUIRE(whole.most > 4000);
    // Exactly enough room, so every window gets filled.
    const auto capacity = whole.most;
    const auto single = run(1, capacity);
    REQUIRE(single.overflow == 0);
    CHECK(single.color == whole.color);
    for (const std::uint32_t windows : { 2u, 4u, 8u }) {
        CAPTURE(windows, capacity);
        const auto split = run(windows, capacity);
        CHECK(split.overflow == 0);
        CHECK(split.triangles == single.triangles);
        CHECK(split.color == single.color);
        CHECK(split.depth == single.depth);
        CHECK(split.indexBytes == 12ull * ((capacity + windows - 1) / windows));
        // Raw buffers are a multiple of 16 bytes.
        const auto stored = [](std::uint64_t bytes) { return (bytes + 15u) & ~15ull; };
        CHECK(single.work - split.work == stored(single.indexBytes) - stored(split.indexBytes));
        for (std::size_t i = 0; i < split.dispatches.size(); ++i) {
            // One more emission per phase and further window. Each window has its own draws.
            const auto phases = i ? 2u : split.dispatches[0] - single.dispatches[0] == windows - 1 ? 1u : 2u;
            CHECK(split.dispatches[i] == single.dispatches[i] + phases * (windows - 1));
            CHECK(split.draws[i] == single.draws[i] * windows);
        }
        std::printf("[windows] %u: %.1f KiB of indices, %u dispatches, %u draws, %u triangles\n", windows, split.indexBytes / 1024.,
                    split.dispatches.back(), split.draws.back(), split.triangles);
    }
    // The limit itself is still enforced.
    CHECK((run(4, capacity / 2).overflow & 0x10u) != 0);
}

TEST_CASE("Video memory telemetry adds up every resource once", "[stage1][gpu][external][vram]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    const auto texture = [&](DXGI_FORMAT format, UINT w, UINT h, UINT slices, UINT mips) {
        const CD3D11_TEXTURE2D_DESC desc(format, w, h, slices, mips);
        ComPtr<ID3D11Texture2D> t;
        REQUIRE(SUCCEEDED(device->CreateTexture2D(&desc, nullptr, &t)));
        return VideoMemoryBytes(t.Get());
    };
    CHECK(texture(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 32, 3, 1) == 64u * 32 * 4 * 3);
    CHECK(texture(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 3) == (16u + 4 + 1) * 4);
    CHECK(texture(DXGI_FORMAT_R16G16B16A16_FLOAT, 10, 10, 1, 1) == 800u);
    CHECK(texture(DXGI_FORMAT_R11G11B10_FLOAT, 10, 10, 1, 1) == 400u);
    CHECK(texture(DXGI_FORMAT_R16_UNORM, 10, 10, 1, 1) == 200u);
    CHECK(texture(DXGI_FORMAT_R8_UINT, 10, 10, 1, 1) == 100u);
    CHECK(texture(DXGI_FORMAT_R32G32B32A32_FLOAT, 10, 10, 1, 1) == 1600u);
    CHECK(texture(DXGI_FORMAT_BC1_UNORM, 8, 8, 2, 4) == (4u + 1 + 1 + 1) * 8 * 2); // blocks, also below 4x4
    CHECK(texture(DXGI_FORMAT_BC3_UNORM, 8, 8, 2, 4) == (4u + 1 + 1 + 1) * 16 * 2);
    CHECK(texture(DXGI_FORMAT_BC7_UNORM, 16, 8, 1, 1) == 128u);
    CHECK(VideoMemoryBytes(nullptr) == 0u);
    const CD3D11_BUFFER_DESC staging(4096, 0, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ);
    ComPtr<ID3D11Buffer> buffer;
    REQUIRE(SUCCEEDED(device->CreateBuffer(&staging, nullptr, &buffer)));
    CHECK(VideoMemoryBytes(buffer.Get()) == 0u); // system memory

    constexpr UINT w = 320, h = 192;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.visibleTriangleCapacity = 1u << 20;
    cfg.compactWorkBuffers = true;
    cfg.compactIndexWindows = 4;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
    const auto before = r.MeasureVideoMemory();
    CHECK(before.geometry == 0u);
    CHECK(before.diffuse + before.normals + before.glow + before.grass == 0u);
    // Two 8 and 4 byte targets, 4 bytes of depth and the Hi-Z levels from half size down.
    std::uint64_t targets = w * h * (8ull + 4 + 4);
    D3D11_TEXTURE2D_DESC pyramid{};
    r.HiZTexture()->GetDesc(&pyramid);
    for (UINT m = 0; m < pyramid.MipLevels; ++m)
        targets += 4ull * std::max(1u, (w / 2) >> m) * std::max(1u, (h / 2) >> m);
    CHECK(before.targets == targets);

    AddGrassAndRocks(r);
    const auto atlas = MakeColorTarget(device.Get(), 256, 256, DXGI_FORMAT_R8G8B8A8_UNORM);
    const auto normals = MakeColorTarget(device.Get(), 128, 128, DXGI_FORMAT_R8G8B8A8_UNORM);
    r.SetDiffuseAtlas(atlas.srv.Get(), atlas.srv.Get()); // the same texture twice counts once
    r.SetNormalAtlas(normals.srv.Get());
    const std::vector<std::vector<std::uint8_t>> glow{ MakeRgbaDds(16, 16, WindowPattern(16, 16)) };
    REQUIRE(r.UploadGlowAtlas(glow, &error));
    const auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto depth = MakeDepthTarget(device.Get(), w, h);
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = { 0, 0, float(w), float(h), 0, 1 };
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(.5f, float(w) / h, 15.f, 353840.f);
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 15;
    p.errorThresholdPx = 2;
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
    REQUIRE(r.RenderIntoExternalTargets(p));
    REQUIRE(r.ReadbackLastFrameStats().OverflowFlags() == 0);

    const auto use = r.MeasureVideoMemory();
    const auto& s = r.Summary();
    CHECK(use.geometry == s.geometryBytes);
    CHECK(use.scene > s.clusterCount * sizeof(SnanGpuCluster) + s.groupCount * sizeof(SnanGpuGroup));
    CHECK(use.diffuse == 256u * 256 * 4);
    CHECK(use.normals == 128u * 128 * 4);
    CHECK(use.glow == TextureBytes(r.GlowAtlas()));
    CHECK(use.grass >= r.GrassInfo().gpuBytes);
    CHECK(use.grass < r.GrassInfo().gpuBytes + (256u << 10));
    const auto queues = s.visibleTriangleBytes + s.candidateBytes + s.clusterScratchBytes;
    CHECK(s.visibleTriangleBytes == 3u << 20); // a quarter of 1 Mi triangles
    CHECK(use.work >= queues);
    CHECK(use.work < queues + (256u << 10));
    CHECK(use.targets >= targets);
    CHECK(use.other > 0u);
    CHECK(use.Total() == use.geometry + use.scene + use.diffuse + use.normals + use.glow + use.grass + use.work + use.targets + use.other);
    const auto process = r.QueryVideoMemory();
    CHECK(process.usage == r.QueryProcessVideoMemoryBytes());

    // Indoors under memory pressure: everything of the exterior goes, the shared buffers stay.
    r.SetDiffuseAtlas(nullptr);
    r.SetNormalAtlas(nullptr);
    r.SetGlowAtlas(nullptr);
    r.ClearGrass();
    r.ReleaseSceneBuffers();
    const auto after = r.MeasureVideoMemory();
    CHECK(after.geometry + after.scene + after.diffuse + after.normals + after.glow + after.grass == 0u);
    CHECK(after.work >= queues);
    CHECK(after.targets == use.targets);
    CHECK(after.Total() < use.Total());
    r.Shutdown();
    CHECK(r.MeasureVideoMemory().Total() == 0u);
}

TEST_CASE("Stage1: coplanar alpha-tested decals render over opaque geometry in Reverse-Z", "[stage1][gpu]")
{
    auto r = MakeRenderer(192, 128);
    // Build a 2-submesh scene with an opaque grey quad and an exact coplanar green alpha-tested decal quad.
    auto makeQuad = [&](float rCol, float gCol, float bCol, std::uint32_t matFlags) {
        SnanAsset a;
        SnanMaterialRecord m;
        m.flags = matFlags;
        m.alphaThreshold = 0.5f;
        m.baseColor[0] = rCol;
        m.baseColor[1] = gCol;
        m.baseColor[2] = bCol;
        m.baseColor[3] = 1.0f;
        a.materials.push_back(m);

        const float coords[4][3] = {
            { -100.f, 0.f, -100.f },
            {  100.f, 0.f, -100.f },
            {  100.f, 0.f,  100.f },
            { -100.f, 0.f,  100.f }
        };
        for (int i = 0; i < 4; ++i) {
            SnanGpuVertex v{};
            v.pos[0] = coords[i][0];
            v.pos[1] = coords[i][1];
            v.pos[2] = coords[i][2];
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.colorRgba8 = 0xFFFFFFFFu;
            a.vertices.push_back(v);
        }
        a.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };

        SnanGpuGroup g{};
        g.center[0] = g.center[1] = g.center[2] = 0.f;
        g.radius = 150.f;
        g.error = FLT_MAX;
        g.clusterOffset = 0u;
        g.clusterCount = 1u;
        g.depth = 0u;
        a.groups.push_back(g);

        SnanGpuCluster c{};
        c.center[0] = c.center[1] = c.center[2] = 0.f;
        c.radius = 150.f;
        c.aabbMin[0] = -100.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -100.f;
        c.aabbMax[0] =  100.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  100.f;
        c.refinedGroup = -1;
        c.parentGroup = 0u;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u,
            (matFlags & kMaterialFlagDoubleSided) ? kClusterFlagDoubleSided : kClusterFlagNone);
        c.packedCone = 0x7F000000u; // int8 cutoff=127 disables backface cone culling
        a.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.materialIndex = 0u;
        sub.groupOffset = 0u; sub.groupCount = 1u;
        sub.clusterOffset = 0u; sub.clusterCount = 1u;
        sub.levelCount = 1u;
        sub.aabbMin[0] = -100.f; sub.aabbMin[1] = -1.f; sub.aabbMin[2] = -100.f;
        sub.aabbMax[0] =  100.f; sub.aabbMax[1] =  1.f; sub.aabbMax[2] =  100.f;
        a.submeshes.push_back(sub);
        a.aabbMin[0] = -100.f; a.aabbMin[1] = -1.f; a.aabbMin[2] = -100.f;
        a.aabbMax[0] =  100.f; a.aabbMax[1] =  1.f; a.aabbMax[2] =  100.f;
        a.boundingSphere[3] = 150.f;
        return a;
    };

    Scene sc;
    sc.assets.push_back(makeQuad(0.55f, 0.55f, 0.55f, kMaterialFlagDoubleSided));
    sc.assets.push_back(makeQuad(0.10f, 0.85f, 0.10f, kMaterialFlagDoubleSided | kMaterialFlagAlphaTest));
    for (std::uint32_t i = 0; i < 2; ++i) {
        SceneInstance inst{};
        inst.assetIndex = i;
        XMStoreFloat4x4(&inst.world, XMMatrixIdentity());
        sc.instances.push_back(inst);
    }

    std::string err;
    REQUIRE(UploadScene(*r, sc, &err));
    const Camera cam = MakeCamera({ 0.f, -350.f, 0.f }, { 0.f, 1.f, 0.f });
    RenderSettings s;
    s.reverseZ = true;
    s.enableHiZ = false;
    s.enableBackfaceCone = false;
    const auto stats = RenderAndRead(*r, cam, s, 1);
    REQUIRE(stats.valid);
    REQUIRE(stats.VisibleTriangles() == 4u);

    std::vector<std::uint32_t> rgba;
    REQUIRE(r->ReadbackColorRgba8(rgba));
    std::size_t greenDecalPixels = 0;
    for (std::uint32_t px : rgba) {
        const int rv = static_cast<int>(px & 0xFFu);
        const int gv = static_cast<int>((px >> 8) & 0xFFu);
        const int bv = static_cast<int>((px >> 16) & 0xFFu);
        if (gv > rv + 40 && gv > bv + 40) {
            ++greenDecalPixels;
        }
    }
    CHECK(greenDecalPixels > 1000u);
}

TEST_CASE("Stage1: per-instance XEMI emittance palette drives distinct hold glow colors while slot 0 stays dark", "[stage1][gpu]")
{
    auto r = MakeRenderer(240, 120);
    auto makeGlowQuad = [&]() {
        SnanAsset a;
        SnanMaterialRecord m;
        m.flags = kMaterialFlagDoubleSided | kMaterialFlagExternalGlow;
        m.emissiveMultiple = 1.0f;
        m.baseColor[0] = 0.18f;
        m.baseColor[1] = 0.18f;
        m.baseColor[2] = 0.18f;
        m.baseColor[3] = 1.0f;
        a.materials.push_back(m);

        const float coords[4][3] = {
            { -60.f, 0.f, -60.f },
            {  60.f, 0.f, -60.f },
            {  60.f, 0.f,  60.f },
            { -60.f, 0.f,  60.f }
        };
        for (int i = 0; i < 4; ++i) {
            SnanGpuVertex v{};
            v.pos[0] = coords[i][0];
            v.pos[1] = coords[i][1];
            v.pos[2] = coords[i][2];
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.colorRgba8 = 0xFFFFFFFFu;
            a.vertices.push_back(v);
        }
        a.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };

        SnanGpuGroup g{};
        g.radius = 100.f;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        a.groups.push_back(g);

        SnanGpuCluster c{};
        c.radius = 100.f;
        c.aabbMin[0] = -60.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -60.f;
        c.aabbMax[0] =  60.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  60.f;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        a.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        sub.aabbMin[0] = -60.f; sub.aabbMin[1] = -1.f; sub.aabbMin[2] = -60.f;
        sub.aabbMax[0] =  60.f; sub.aabbMax[1] =  1.f; sub.aabbMax[2] =  60.f;
        a.submeshes.push_back(sub);
        a.aabbMin[0] = -60.f; a.aabbMin[1] = -1.f; a.aabbMin[2] = -60.f;
        a.aabbMax[0] =  60.f; a.aabbMax[1] =  1.f; a.aabbMax[2] =  60.f;
        a.boundingSphere[3] = 100.f;
        return a;
    };

    Scene sc;
    sc.assets.push_back(makeGlowQuad());
    const float xs[3] = { -160.f, 0.f, 160.f };
    for (std::uint32_t i = 0; i < 3; ++i) {
        SceneInstance inst{};
        inst.assetIndex = 0u;
        inst.emittanceIndex = static_cast<std::uint8_t>(i); // 0=none, 1=Whiterun gold, 2=Winterhold cyan
        XMStoreFloat4x4(&inst.world, XMMatrixTranslation(xs[i], 0.f, 0.f));
        sc.instances.push_back(inst);
    }

    std::string err;
    REQUIRE(UploadScene(*r, sc, &err));
    const Camera cam = MakeCamera({ 0.f, -420.f, 0.f }, { 0.f, 1.f, 0.f });

    RenderSettings baseSettings;
    baseSettings.enableHiZ = false;
    baseSettings.enableBackfaceCone = false;
    baseSettings.windowGlowColor = { 0.f, 0.f, 0.f };

    auto sampleRegionAvg = [](const std::vector<std::uint32_t>& img, int x0, int x1) {
        double rSum = 0.0, gSum = 0.0, bSum = 0.0;
        int n = 0;
        for (int y = 45; y < 75; ++y) {
            for (int x = x0; x < x1; ++x) {
                const std::uint32_t px = img[static_cast<std::size_t>(y) * 240u + static_cast<std::size_t>(x)];
                rSum += static_cast<double>(px & 0xFFu);
                gSum += static_cast<double>((px >> 8) & 0xFFu);
                bSum += static_cast<double>((px >> 16) & 0xFFu);
                ++n;
            }
        }
        return std::array<double, 3>{ rSum / n, gSum / n, bSum / n };
    };

    const auto stats0 = RenderAndRead(*r, cam, baseSettings, 1);
    REQUIRE(stats0.valid);
    REQUIRE(stats0.VisibleTriangles() == 6u);
    std::vector<std::uint32_t> unlitImg;
    REQUIRE(r->ReadbackColorRgba8(unlitImg));
    const auto leftUnlit   = sampleRegionAvg(unlitImg, 70, 90);
    const auto centerUnlit = sampleRegionAvg(unlitImg, 110, 130);
    const auto rightUnlit  = sampleRegionAvg(unlitImg, 150, 170);

    std::array<XMFLOAT4, 256> palette{};
    palette[0] = { 0.f, 0.f, 0.f, 0.f };       // Unlinked XEMI stays dark
    palette[1] = { 0.35f, 0.14f, 0.02f, 0.f }; // Whiterun warm gold (unsaturated so R > G > B cleanly)
    palette[2] = { 0.02f, 0.16f, 0.35f, 0.f }; // Winterhold arcane cyan

    RenderSettings paletteSettings = baseSettings;
    paletteSettings.emittancePalette = &palette;
    const auto stats1 = RenderAndRead(*r, cam, paletteSettings, 1);
    REQUIRE(stats1.valid);
    std::vector<std::uint32_t> xemiImg;
    REQUIRE(r->ReadbackColorRgba8(xemiImg));

    const auto leftXemi   = sampleRegionAvg(xemiImg, 70, 90);
    const auto centerXemi = sampleRegionAvg(xemiImg, 110, 130);
    const auto rightXemi  = sampleRegionAvg(xemiImg, 150, 170);

    // Left quad (emittanceIndex = 0) stays completely unlit.
    CHECK(std::abs(leftXemi[0] - leftUnlit[0]) < 1.0);
    CHECK(std::abs(leftXemi[1] - leftUnlit[1]) < 1.0);
    CHECK(std::abs(leftXemi[2] - leftUnlit[2]) < 1.0);

    // Center quad (Whiterun warm gold): strong warm gain (dR > dG > dB).
    const double cDr = centerXemi[0] - centerUnlit[0];
    const double cDg = centerXemi[1] - centerUnlit[1];
    const double cDb = centerXemi[2] - centerUnlit[2];
    CHECK(cDr > 40.0);
    CHECK(cDr > cDg + 15.0);
    CHECK(cDg > cDb + 15.0);

    // Right quad (Winterhold cyan): strong cool gain (dB > dG > dR).
    const double rDr = rightXemi[0] - rightUnlit[0];
    const double rDg = rightXemi[1] - rightUnlit[1];
    const double rDb = rightXemi[2] - rightUnlit[2];
    CHECK(rDb > 40.0);
    CHECK(rDg > 25.0);
    CHECK(rDb > rDr + 20.0);
    CHECK(rDg > rDr + 10.0);

    // Legacy fallback: null emittancePalette routes windowGlowColor into slot 0.
    RenderSettings legacySettings = baseSettings;
    legacySettings.windowGlowColor = { 0.35f, 0.14f, 0.02f };
    const auto stats2 = RenderAndRead(*r, cam, legacySettings, 1);
    REQUIRE(stats2.valid);
    std::vector<std::uint32_t> legacyImg;
    REQUIRE(r->ReadbackColorRgba8(legacyImg));
    const auto leftLegacy = sampleRegionAvg(legacyImg, 70, 90);
    CHECK(leftLegacy[0] - leftUnlit[0] > 35.0);
}

TEST_CASE("Stage1: rigid cyclic spin animation rotates geometry cleanly across 360 degrees with backface cone culling", "[stage1][gpu]")
{
    auto r = MakeRenderer(192, 192);
    // Build a single arm quad extending along +X from pivot (0, 0, 0): x in [20, 140], z in [-20, 20].
    SnanAsset arm;
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided;
    m.baseColor[0] = 0.90f;
    m.baseColor[1] = 0.20f;
    m.baseColor[2] = 0.20f;
    m.baseColor[3] = 1.0f;
    arm.materials.push_back(m);

    const float coords[4][3] = {
        {  20.f, 0.f, -20.f },
        { 140.f, 0.f, -20.f },
        { 140.f, 0.f,  20.f },
        {  20.f, 0.f,  20.f }
    };
    for (int i = 0; i < 4; ++i) {
        SnanGpuVertex v{};
        v.pos[0] = coords[i][0];
        v.pos[1] = coords[i][1];
        v.pos[2] = coords[i][2];
        v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
        v.colorRgba8 = 0xFFFFFFFFu;
        arm.vertices.push_back(v);
    }
    arm.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };

    SnanGpuGroup g{};
    g.center[0] = 80.f; g.center[1] = 0.f; g.center[2] = 0.f;
    g.radius = 70.f;
    g.error = FLT_MAX;
    g.clusterCount = 1u;
    arm.groups.push_back(g);

    SnanGpuCluster c{};
    c.center[0] = 80.f; c.center[1] = 0.f; c.center[2] = 0.f;
    c.radius = 70.f;
    c.aabbMin[0] =  20.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -20.f;
    c.aabbMax[0] = 140.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  20.f;
    c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(4u, 2u);
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u;
    arm.clusters.push_back(c);

    SnanSubmeshRecord sub{};
    sub.groupCount = 1u;
    sub.clusterCount = 1u;
    sub.levelCount = 1u;
    std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    arm.submeshes.push_back(sub);
    std::memcpy(arm.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(arm.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    arm.boundingSphere[0] = 80.f;
    arm.boundingSphere[3] = 70.f;

    Scene sc;
    sc.assets.push_back(std::move(arm));
    SceneInstance inst{};
    inst.assetIndex = 0u;
    XMStoreFloat4x4(&inst.world, XMMatrixIdentity());
    // Spin around +Y at -pi/2 rad/s (4 s/rev): t=0 -> +X (right), t=1 -> +Z (top), t=2 -> -X (left), t=4 -> +X.
    inst.spin = {{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, -1.57079632679f, 0.f};
    sc.instances.push_back(inst);

    std::string err;
    REQUIRE(UploadScene(*r, sc, &err));
    REQUIRE(r->AnimatedInstanceCount() == 1u);
    const Camera cam = MakeCamera({ 0.f, -380.f, 0.f }, { 0.f, 1.f, 0.f });

    auto renderAt = [&](float tSec) {
        RenderSettings s;
        s.enableHiZ = false;
        s.enableBackfaceCone = true;
        s.animationTimeSeconds = tSec;
        const auto st = RenderAndRead(*r, cam, s, 1);
        REQUIRE(st.valid);
        REQUIRE(st.VisibleTriangles() == 2u);
        std::vector<std::uint32_t> rgba;
        REQUIRE(r->ReadbackColorRgba8(rgba));
        return rgba;
    };

    auto countRed = [](const std::vector<std::uint32_t>& img, int x0, int x1, int y0, int y1) {
        std::size_t hits = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const std::uint32_t px = img[static_cast<std::size_t>(y) * 192u + static_cast<std::size_t>(x)];
                const int rv = static_cast<int>(px & 0xFFu);
                const int gv = static_cast<int>((px >> 8) & 0xFFu);
                const int bv = static_cast<int>((px >> 16) & 0xFFu);
                if (rv > gv + 40 && rv > bv + 40) ++hits;
            }
        }
        return hits;
    };

    const auto img0 = renderAt(0.0f); // +X (right half, middle Y)
    const auto img1 = renderAt(1.0f); // +Z (top half, middle X)
    const auto img2 = renderAt(2.0f); // -X (left half, middle Y)
    const auto img4 = renderAt(4.0f); // Full 360 deg return

    CHECK(countRed(img0, 110, 175, 80, 112) > 400u);
    CHECK(countRed(img0,  16,  82, 80, 112) == 0u);

    CHECK(countRed(img1,  80, 112, 16,  82) > 400u);
    CHECK(countRed(img1, 110, 175, 80, 112) == 0u);

    CHECK(countRed(img2,  16,  82, 80, 112) > 400u);
    CHECK(countRed(img2, 110, 175, 80, 112) == 0u);

    CHECK(ImageMismatch(img4, img0, 1) == 0.0);
}

TEST_CASE("Stage1: SetHiddenFormIds hides split LargeRef instances without disturbing cell or condition masks (including after AdoptUpload)", "[stage1][gpu][object-handoff]")
{
    auto r = MakeRenderer(192, 128);
    SnanAsset quad;
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided;
    m.baseColor[0] = 0.20f;
    m.baseColor[1] = 0.85f;
    m.baseColor[2] = 0.25f;
    m.baseColor[3] = 1.0f;
    quad.materials.push_back(m);

    const float coords[4][3] = {
        { -28.f, 0.f, -28.f },
        {  28.f, 0.f, -28.f },
        {  28.f, 0.f,  28.f },
        { -28.f, 0.f,  28.f }
    };
    for (int i = 0; i < 4; ++i) {
        SnanGpuVertex v{};
        v.pos[0] = coords[i][0];
        v.pos[1] = coords[i][1];
        v.pos[2] = coords[i][2];
        v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
        v.colorRgba8 = 0xFFFFFFFFu;
        quad.vertices.push_back(v);
    }
    quad.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };
    SnanGpuGroup g{};
    g.radius = 45.f;
    g.error = FLT_MAX;
    g.clusterCount = 1u;
    quad.groups.push_back(g);
    SnanGpuCluster c{};
    c.radius = 45.f;
    c.aabbMin[0] = -28.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -28.f;
    c.aabbMax[0] =  28.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  28.f;
    c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(4u, 2u);
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u;
    quad.clusters.push_back(c);
    SnanSubmeshRecord sub{};
    sub.groupCount = 1u;
    sub.clusterCount = 1u;
    sub.levelCount = 1u;
    std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    quad.submeshes.push_back(sub);
    std::memcpy(quad.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(quad.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    quad.boundingSphere[3] = 45.f;

    auto uploadInto = [&](D3D11NaniteRenderer& target) {
        target.ClearScene();
        const std::uint32_t assetIdx = target.AddAsset(quad);
        const std::uint32_t cell = CellGridIndex(8, -2);
        XMFLOAT4X4 w0{}, w1{}, w2{};
        XMStoreFloat4x4(&w0, XMMatrixTranslation(-110.f, 0.f, 0.f));
        XMStoreFloat4x4(&w1, XMMatrixTranslation( -35.f, 0.f, 0.f));
        XMStoreFloat4x4(&w2, XMMatrixTranslation( +95.f, 0.f, 0.f));
        // Two split instances share formId 0x000C8E6B (IsFullLOD flag 0x10000).
        target.AddInstance(assetIdx, w0, cell, {}, 0u, false, false, {}, 0u, {}, 0x000C8E6Bu, 0x10000u, 8, -2);
        target.AddInstance(assetIdx, w1, cell, {}, 0u, false, false, {}, 0u, {}, 0x000C8E6Bu, 0x10000u, 8, -2);
        // Control instance on the right with condition bit 1 (unhidden by formId).
        target.AddInstance(assetIdx, w2, cell, {}, 1u, false, false, {}, 0u, {}, 0x00011111u, 0u, 8, -2);
        const std::array<std::uint32_t, 1> initCond{ 0xFFFFFFFFu };
        std::string err;
        REQUIRE(target.CommitScene(&err, initCond));
    };

    // Exercise AdoptUpload when driver supports concurrent creates; otherwise upload directly.
    if (auto staged = r->NewUploadTarget()) {
        uploadInto(*staged);
        REQUIRE(r->AdoptUpload(*staged));
    } else {
        uploadInto(*r);
    }

    const auto cands = r->PersistentRefCandidates();
    REQUIRE(cands.size() == 1u);
    CHECK(cands[0].formId == 0x000C8E6Bu);
    const auto ordinary = r->ObjectPlacements(CellGridIndex(8, -2));
    REQUIRE(ordinary.size() == 1);
    CHECK(ordinary.front().form == 0x00011111u);
    CHECK(ordinary.front().instance == 2u);
    CHECK(r->ObjectPlacements(kInvalidCell).empty());
    // The photo pass must find committed pieces in the switched cell before
    // it suppresses native shapes, including after a background upload.
    const auto photoCell = CellGridIndex(8, -2);
    CHECK(r->PhotoCoverage(0x000C8E6Bu, photoCell) == PlacementCoverage::Eligible);
    CHECK(r->PhotoCoverage(0x000C8E6Bu, CellGridIndex(8, -1)) == PlacementCoverage::Unavailable);
    CHECK(r->PhotoCoverage(0x000C8E6Bu, kInvalidCell) == PlacementCoverage::Unavailable);
    CHECK(r->PhotoCoverage(0x000C8E6Cu, photoCell) == PlacementCoverage::Missing);
    CHECK(r->PhotoCoverage(0x00011111u, photoCell) == PlacementCoverage::Eligible);
    CHECK(cands[0].cellX == 8);
    CHECK(cands[0].cellY == -2);
    CHECK(cands[0].isFullLod == 1u);

    const Camera cam = MakeCamera({ 0.f, -380.f, 0.f }, { 0.f, 1.f, 0.f });
    RenderSettings s;
    s.enableHiZ = false;
    s.enableBackfaceCone = false;

    auto countGreen = [](const std::vector<std::uint32_t>& img, int x0, int x1) {
        std::size_t hits = 0;
        for (int y = 20; y < 108; ++y) {
            for (int x = x0; x < x1; ++x) {
                const std::uint32_t px = img[static_cast<std::size_t>(y) * 192u + static_cast<std::size_t>(x)];
                const int rv = static_cast<int>(px & 0xFFu);
                const int gv = static_cast<int>((px >> 8) & 0xFFu);
                const int bv = static_cast<int>((px >> 16) & 0xFFu);
                if (gv > rv + 35 && gv > bv + 35) ++hits;
            }
        }
        return hits;
    };

    // 1. Baseline: all 3 instances visible.
    const auto st0 = RenderAndRead(*r, cam, s, 1);
    REQUIRE(st0.valid);
    CHECK(st0.VisibleInstances() == 3u);
    CHECK(r->HiddenInstanceCount() == 0u);
    std::vector<std::uint32_t> img0;
    REQUIRE(r->ReadbackColorRgba8(img0));
    CHECK(countGreen(img0, 10, 95) > 200u);
    CHECK(countGreen(img0, 105, 185) > 100u);

    // 2. Hide formId 0x000C8E6B -> both left instances disappear; right instance & condition mask intact.
    const std::array<std::uint32_t, 1> hideWindmill{ 0x000C8E6Bu };
    r->SetHiddenFormIds(hideWindmill);
    CHECK(r->HiddenInstanceCount() == 2u);
    CHECK(r->PhotoCoverage(0x000C8E6Bu, photoCell) == PlacementCoverage::Eligible);
    REQUIRE(r->ConditionVisibilityMask().size() == 1u);
    CHECK(r->ConditionVisibilityMask()[0] == 0xFFFFFFFFu);

    const auto st1 = RenderAndRead(*r, cam, s, 1);
    REQUIRE(st1.valid);
    CHECK(st1.VisibleInstances() == 1u);
    CHECK(st1.CellCulledInstances() == 2u);
    std::vector<std::uint32_t> img1;
    REQUIRE(r->ReadbackColorRgba8(img1));
    CHECK(countGreen(img1, 10, 95) == 0u);
    CHECK(countGreen(img1, 105, 185) > 100u);

    // 3. Condition bit 1 still works independently while hidden instances are active.
    const std::array<std::uint32_t, 1> condOff{ 0u };
    REQUIRE(r->SetConditionVisibilityMask(condOff));
    CHECK(r->PhotoCoverage(0x00011111u, photoCell) == PlacementCoverage::Unavailable);
    const auto st2 = RenderAndRead(*r, cam, s, 1);
    REQUIRE(st2.valid);
    CHECK(st2.VisibleInstances() == 0u);
    const std::array<std::uint32_t, 1> condOn{ 0xFFFFFFFFu };
    REQUIRE(r->SetConditionVisibilityMask(condOn));
    CHECK(r->PhotoCoverage(0x00011111u, photoCell) == PlacementCoverage::Eligible);

    // 4. Clearing hidden formIds restores both split instances seamlessly.
    r->SetHiddenFormIds({});
    CHECK(r->HiddenInstanceCount() == 0u);
    const auto st3 = RenderAndRead(*r, cam, s, 1);
    REQUIRE(st3.valid);
    CHECK(st3.VisibleInstances() == 3u);
    std::vector<std::uint32_t> img3;
    REQUIRE(r->ReadbackColorRgba8(img3));
    CHECK(ImageMismatch(img3, img0, 1) == 0.0);
    r->ClearScene();
    CHECK(r->PhotoCoverage(0x000C8E6Bu, photoCell) == PlacementCoverage::Missing);
}

TEST_CASE("Stage1: Own-emissive opaque coals and distant FX overlay render, UV-scroll, depth-occlude, and cull cleanly", "[stage1][gpu][fx]")
{
    auto r = MakeRenderer(192, 128);

    auto makeQuadAsset = [](float halfW, float halfH, float rCol, float gCol, float bCol,
                            std::uint32_t matFlags, float emissiveMultiple, std::uint32_t vtxColor) {
        SnanAsset quad;
        SnanMaterialRecord m{};
        m.flags = matFlags;
        m.baseColor[0] = rCol;
        m.baseColor[1] = gCol;
        m.baseColor[2] = bCol;
        m.baseColor[3] = 1.0f;
        m.emissiveMultiple = emissiveMultiple;
        quad.materials.push_back(m);

        const float coords[4][3] = {
            { -halfW, 0.f, -halfH },
            {  halfW, 0.f, -halfH },
            {  halfW, 0.f,  halfH },
            { -halfW, 0.f,  halfH }
        };
        for (int i = 0; i < 4; ++i) {
            SnanGpuVertex v{};
            v.pos[0] = coords[i][0];
            v.pos[1] = coords[i][1];
            v.pos[2] = coords[i][2];
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.colorRgba8 = vtxColor;
            quad.vertices.push_back(v);
        }
        quad.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };
        const float rad = std::hypot(halfW, halfH);
        SnanGpuGroup g{};
        g.radius = rad;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        quad.groups.push_back(g);
        SnanGpuCluster c{};
        c.radius = rad;
        c.aabbMin[0] = -halfW; c.aabbMin[1] = -1.f; c.aabbMin[2] = -halfH;
        c.aabbMax[0] =  halfW; c.aabbMax[1] =  1.f; c.aabbMax[2] =  halfH;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        quad.clusters.push_back(c);
        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        quad.submeshes.push_back(sub);
        std::memcpy(quad.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(quad.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        quad.boundingSphere[3] = rad;
        return quad;
    };

    auto makeTranslation = [](float x, float y, float z) {
        XMFLOAT4X4 xf{};
        XMStoreFloat4x4(&xf, XMMatrixTranslation(x, y, z));
        return xf;
    };

    // 1. Piece 1: Opaque self-emissive material (kMaterialFlagOwnEmit) glows bright orange even with black vertex albedo.
    SnanAsset coalBox = makeQuadAsset(42.f, 42.f, 1.0f, 0.25f, 0.0f, kMaterialFlagOwnEmit, 0.85f, 0xFF000000u);
    // Same stale OwnEmit record in a pre-0.4.0 PBR cache, with no glow map.
    SnanAsset darkBox = coalBox;
    darkBox.materials.front().diffusePath = "textures\\pbr\\wrwoodlattice01.dds";

    r->ClearScene();
    const auto coalAsset = r->AddAsset(coalBox);
    const auto darkAsset = r->AddAsset(darkBox);
    r->AddInstance(coalAsset, makeTranslation(-100.f, 0.f, 0.f));
    r->AddInstance(darkAsset, makeTranslation( 100.f, 0.f, 0.f));
    std::string err;
    REQUIRE(r->CommitScene(&err));

    Camera cam = MakeCamera({ 0.f, -380.f, 0.f }, { 0.f, 1.f, 0.f });
    RenderSettings s;
    s.enableHiZ = false;
    s.enableBackfaceCone = false;

    REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
    std::vector<std::uint32_t> imgOwn;
    REQUIRE(r->ReadbackColorRgba8(imgOwn));
    auto countOrange = [](const std::vector<std::uint32_t>& img, int x0, int x1) {
        std::size_t hits = 0;
        for (int y = 16; y < 112; ++y) {
            for (int x = x0; x < x1; ++x) {
                const std::uint32_t px = img[static_cast<std::size_t>(y) * 192u + static_cast<std::size_t>(x)];
                const int rv = static_cast<int>(px & 0xFFu);
                const int gv = static_cast<int>((px >> 8) & 0xFFu);
                const int bv = static_cast<int>((px >> 16) & 0xFFu);
                if (rv > 120 && rv > gv + 30 && gv > bv + 15) ++hits;
            }
        }
        return hits;
    };
    auto countBrightCyan = [](const std::vector<std::uint32_t>& img, int x0, int x1) {
        std::size_t hits = 0;
        for (int y = 16; y < 112; ++y) {
            for (int x = x0; x < x1; ++x) {
                const std::uint32_t px = img[static_cast<std::size_t>(y) * 192u + static_cast<std::size_t>(x)];
                const int rv = static_cast<int>(px & 0xFFu);
                const int gv = static_cast<int>((px >> 8) & 0xFFu);
                const int bv = static_cast<int>((px >> 16) & 0xFFu);
                if (bv > 110 && gv > 100 && rv + gv + bv > 280) ++hits;
            }
        }
        return hits;
    };
    // Left coal box glows warm orange even with black vertex color. Right PBR box stays dark.
    CHECK(countOrange(imgOwn, 10, 92) > 150u);
    CHECK(countOrange(imgOwn, 100, 182) == 0u);

    // 2. Piece 2: Distant FX overlay (alpha-blended UV-scrolling waterfall + additive fire).
    snan::world::FxCatalog fx;
    fx.loadOrderHash = 42u;
    fx.worldspaceFormId = 0x3Cu;
    fx.textureSize = 4u;
    // Slice 1: horizontal stripe texture (top half bright cyan-white, bottom half transparent) for UV-scroll proof.
    snan::world::FxTextureSlice wfTex;
    wfTex.path = "textures\\effects\\nwf_falls.dds";
    wfTex.rgba.resize(4u * 4u * 4u, 0u);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 4; ++x) {
            const size_t off = (static_cast<size_t>(y) * 4u + static_cast<size_t>(x)) * 4u;
            wfTex.rgba[off + 0] = 190u;
            wfTex.rgba[off + 1] = 240u;
            wfTex.rgba[off + 2] = 255u;
            wfTex.rgba[off + 3] = 230u;
        }
    }
    fx.textures.push_back(std::move(wfTex));
    // Slice 2: solid bright orange-red fire texture.
    snan::world::FxTextureSlice fireTex;
    fireTex.path = "textures\\embershd\\mx_fireatlas02.dds";
    fireTex.rgba.resize(4u * 4u * 4u, 0u);
    for (size_t i = 0; i < 16u; ++i) {
        fireTex.rgba[i * 4 + 0] = 255u;
        fireTex.rgba[i * 4 + 1] = 75u;
        fireTex.rgba[i * 4 + 2] = 10u;
        fireTex.rgba[i * 4 + 3] = 245u;
    }
    fx.textures.push_back(std::move(fireTex));

    snan::world::FxMaterial wfMat;
    wfMat.flags = snan::world::kFxFlagDoubleSided | snan::world::kFxFlagLit;
    wfMat.sourceSlice = 1u;
    wfMat.uvScroll[1] = -1.0f;
    fx.materials.push_back(wfMat);

    snan::world::FxMaterial fireMat;
    // A single-sided cylindrical card catches a reflected billboard basis.
    fireMat.flags = snan::world::kFxFlagAdditive | snan::world::kFxFlagBillboardZ;
    fireMat.sourceSlice = 2u;
    fireMat.baseColorScale = 0.90f;
    fx.materials.push_back(fireMat);

    // Simple vertical quad in XZ plane facing -Y.
    auto addQuad = [&](std::uint32_t matIdx, float halfW, float halfH) {
        const std::uint32_t vOff = static_cast<std::uint32_t>(fx.vertices.size());
        const std::uint32_t iOff = static_cast<std::uint32_t>(fx.indices.size());
        fx.vertices.push_back({{-halfW, 0.f, -halfH}, {0.f, -1.f, 0.f}, {0.f, 0.f}, 0xFFFFFFFFu});
        fx.vertices.push_back({{ halfW, 0.f, -halfH}, {0.f, -1.f, 0.f}, {1.f, 0.f}, 0xFFFFFFFFu});
        fx.vertices.push_back({{ halfW, 0.f,  halfH}, {0.f, -1.f, 0.f}, {1.f, 1.f}, 0xFFFFFFFFu});
        fx.vertices.push_back({{-halfW, 0.f,  halfH}, {0.f, -1.f, 0.f}, {0.f, 1.f}, 0xFFFFFFFFu});
        fx.indices.insert(fx.indices.end(), {0u, 1u, 2u, 0u, 2u, 3u});
        fx.submeshes.push_back({matIdx, vOff, 4u, iOff, 6u, {0, 0, 0}, {-halfW, -1.f, -halfH}, {halfW, 1.f, halfH}});
        fx.assets.push_back({matIdx, static_cast<std::uint32_t>(matIdx == 0 ? snan::world::DistantFxKind::Waterfall : snan::world::DistantFxKind::Fire),
                             static_cast<std::uint32_t>(fx.submeshes.size() - 1u), 1u, {0, 0, 0}, std::hypot(halfW, halfH)});
    };
    addQuad(0u, 45.f, 55.f);
    addQuad(1u, 35.f, 45.f);

    // Waterfall on the left (cell 2, 3), fire on the right (formId 0xBEEF, cell 4, 5).
    fx.instances.push_back({0xCAFEu, 0u, {-90.f, 0.f, 0.f}, {0, 0, 0}, 1.f, 2, 3, 0u, 0u});
    fx.instances.push_back({0xBEEFu, 1u, { 90.f, 0.f, 0.f}, {0, 0, 0}, 1.f, 4, 5, 0u, 0u});

    // Large dark opaque backdrop behind both FX quads (y = +120) so background pixels are strictly dark,
    // making both cyan waterfall and additive orange fire unambiguous against black.
    r->ClearScene();
    const auto backdropAsset = r->AddAsset(makeQuadAsset(600.f, 400.f, 0.01f, 0.01f, 0.01f, 0u, 0.0f, 0xFF000000u));
    r->AddInstance(backdropAsset, makeTranslation(0.f, 120.f, 0.f), kInvalidCell);
    r->AddInstance(backdropAsset, makeTranslation(0.f, -2000.f, 0.f), CellGridIndex(4, 5));
    REQUIRE(r->CommitScene(&err));
    REQUIRE(r->UploadFxCatalog(&fx, nullptr, &err));
    CHECK(r->FxInstanceCount() == 2u);

    s.animationTimeSeconds = 0.0f;
    REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
    CHECK(r->FxDrawnInstancesLastFrame() == 2u);
    std::vector<std::uint32_t> imgFx0;
    REQUIRE(r->ReadbackColorRgba8(imgFx0));
    CHECK(countBrightCyan(imgFx0, 10, 92) > 80u);  // lit waterfall visible on left
    CHECK(countOrange(imgFx0, 100, 182) > 80u);    // additive fire visible on right

    // Untextured panes follow per-placement emittance and reject unlinked copies.
    {
        auto panes = fx;
        panes.assets[1].kind = static_cast<std::uint32_t>(snan::world::DistantFxKind::Window);
        panes.materials[1].flags = snan::world::kFxFlagAdditive | snan::world::kFxFlagExternalWindow;
        panes.materials[1].sourceSlice = 0;
        panes.instances[0].fxAssetIndex = 1;
        snan::world::EmittanceCatalog links;
        links.sources.resize(2);
        links.assignments.push_back({0xBEEFu, 2u});
        REQUIRE(r->UploadFxCatalog(&panes, nullptr, &err, &links));
        CHECK(r->FxInstanceCount() == 1u);
        std::array<XMFLOAT4, 256> colors{};
        colors[1] = {0.f, 1.f, 1.f, 0.f};
        colors[2] = {1.f, .2f, .01f, 0.f};
        s.emittancePalette = &colors;
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        std::vector<std::uint32_t> image;
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 100, 182) > 80u);
        CHECK(countOrange(image, 10, 92) == 0u);
        // Textured additive panes use the same XEMI/owner lookup, but
        // even a bright daytime region must not light the night overlay.
        std::ranges::fill(panes.textures[1].rgba, 255u);
        panes.materials[1].sourceSlice = 2;
        REQUIRE(r->UploadFxCatalog(&panes, nullptr, &err, &links));
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 100, 182) == 0u);
        s.windowGlowColor = {1.9f, 1.1f, .38f};
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 100, 182) > 80u);
        CHECK(countOrange(image, 10, 92) == 0u);
        // No matching solid owner in this scene. A native LargeRef must
        // still suppress the textured overlay through the form mask.
        const std::array<std::uint32_t, 1> nativeWindow{0xBEEFu};
        r->SetHiddenFormIds(nativeWindow);
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        CHECK(r->FxDrawnInstancesLastFrame() == 0u);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 100, 182) == 0u);
        r->SetHiddenFormIds({});
        std::ranges::fill(panes.textures[1].rgba, 0u);
        for (std::size_t i = 3; i < panes.textures[1].rgba.size(); i += 4)
            panes.textures[1].rgba[i] = 255u;
        REQUIRE(r->UploadFxCatalog(&panes, nullptr, &err, &links));
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        CHECK(r->FxDrawnInstancesLastFrame() == 1u);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 100, 182) == 0u);
        s.windowGlowColor = {};
        panes.materials[1].sourceSlice = 0;
        REQUIRE(r->UploadFxCatalog(&panes, nullptr, &err, &links));
        colors[2] = {};
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 100, 182) == 0u);
        // Nolvus keeps the authored panes on the exterior Dragonsreach
        // proxy without XEMI. The existing game clock drives those panes
        // alone, even with an active palette and a dark linked neighbor.
        panes.instances[0].formId = 0x5d2beu;
        REQUIRE(r->UploadFxCatalog(&panes, nullptr, &err, &links));
        REQUIRE(r->FxInstanceCount() == 2u);
        s.windowGlowColor = {1.f, .2f, .01f};
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 10, 92) > 80u);
        CHECK(countOrange(image, 100, 182) == 0u);
        s.windowGlowColor = {};
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 10, 92) == 0u);
        s.emittancePalette = nullptr;

        // A cutout lamp should emit through the opaque half of its
        // diffuse texture, with no additive copy of the cyan housing.
        auto lamp = fx;
        lamp.assets[1].kind = static_cast<std::uint32_t>(snan::world::DistantFxKind::Lamp);
        auto& wick = lamp.materials[1];
        wick.flags = snan::world::kFxFlagLampGlow | snan::world::kFxFlagOpaqueEmissive |
                     snan::world::kFxFlagAdditive | snan::world::kFxFlagGlowMap;
        wick.alphaThreshold = .5f;
        wick.sourceSlice = 1;
        wick.greyscaleSlice = 2;
        REQUIRE(r->UploadFxCatalog(&lamp, nullptr, &err));
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        REQUIRE(r->ReadbackColorRgba8(image));
        const auto bright = countOrange(image, 100, 182);
        CHECK(bright > 20u);
        CHECK(bright < countOrange(imgFx0, 100, 182));
        std::ranges::fill(lamp.textures[1].rgba, 0u);
        REQUIRE(r->UploadFxCatalog(&lamp, nullptr, &err));
        REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
        REQUIRE(r->ReadbackColorRgba8(image));
        CHECK(countOrange(image, 100, 182) == 0u);
        CHECK(countBrightCyan(image, 100, 182) == 0u);
        REQUIRE(r->UploadFxCatalog(&fx, nullptr, &err));
    }

    s.enableDistantFx = false;
    REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
    CHECK(r->FxDrawnInstancesLastFrame() == 0u);
    CHECK(r->FxInstanceCount() == 2u);
    std::vector<std::uint32_t> imgNoFx;
    REQUIRE(r->ReadbackColorRgba8(imgNoFx));
    CHECK(countBrightCyan(imgNoFx, 10, 92) == 0u);
    CHECK(countOrange(imgNoFx, 100, 182) == 0u);
    s.enableDistantFx = true;

    // Advance animationTimeSeconds by 0.5s -> waterfall stripes scroll vertically!
    s.animationTimeSeconds = 0.5f;
    REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
    std::vector<std::uint32_t> imgFxScroll;
    REQUIRE(r->ReadbackColorRgba8(imgFxScroll));
    CHECK(ImageMismatch(imgFx0, imgFxScroll, 8) > 0.01);

    // Live-3D hidden formId hides the fire while waterfall stays visible.
    const std::array<std::uint32_t, 1> hideFire{ 0xBEEFu };
    r->SetHiddenFormIds(hideFire);
    REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
    CHECK(r->FxDrawnInstancesLastFrame() == 1u);
    std::vector<std::uint32_t> imgNoFire;
    REQUIRE(r->ReadbackColorRgba8(imgNoFire));
    CHECK(countOrange(imgNoFire, 100, 182) == 0u);
    CHECK(countBrightCyan(imgNoFire, 10, 92) > 80u);

    // ActiveCellMask hides the waterfall when cell (2, 3) enters the active grid.
    r->SetCellVisible(CellGridIndex(2, 3), false);
    REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
    CHECK(r->FxDrawnInstancesLastFrame() == 0u);
    std::vector<std::uint32_t> imgHiddenAll;
    REQUIRE(r->ReadbackColorRgba8(imgHiddenAll));
    CHECK(countBrightCyan(imgHiddenAll, 10, 92) == 0u);
    CHECK(countOrange(imgHiddenAll, 100, 182) == 0u);

    // Restore both and verify depth occlusion: place large opaque black wall in front of fire (y = -80).
    r->SetHiddenFormIds({});
    r->SetCellVisible(CellGridIndex(2, 3), true);
    r->ClearScene();
    const auto back2 = r->AddAsset(makeQuadAsset(600.f, 400.f, 0.01f, 0.01f, 0.01f, 0u, 0.0f, 0xFF000000u));
    const auto occAsset = r->AddAsset(makeQuadAsset(65.f, 65.f, 0.02f, 0.02f, 0.02f, 0u, 0.0f, 0xFF000000u));
    r->AddInstance(back2, makeTranslation(0.f, 120.f, 0.f), kInvalidCell);
    r->AddInstance(occAsset, makeTranslation(90.f, -80.f, 0.f), kInvalidCell);
    REQUIRE(r->CommitScene(&err));
    REQUIRE(RenderAndRead(*r, cam, s, 1).valid);
    std::vector<std::uint32_t> imgOccluded;
    REQUIRE(r->ReadbackColorRgba8(imgOccluded));
    CHECK(countBrightCyan(imgOccluded, 10, 92) > 80u); // Waterfall still visible!
    CHECK(countOrange(imgOccluded, 100, 182) == 0u);   // Fire behind opaque wall is depth-occluded!

    // Center the fire at 89% of its 110,000-unit range (the midpoint of
    // smoothstep). Use the same card at the same distance with a longer
    // range as control, so fog and the background cancel out.
    r->ClearScene();
    const auto wall = r->AddAsset(makeQuadAsset(200000.f, 150000.f, 0.f, 0.f, 0.f, 0u, 0.f, 0xFF000000u));
    r->AddInstance(wall, makeTranslation(0.f, 20000.f, 0.f), kInvalidCell);
    REQUIRE(r->CommitScene(&err));
    fx.instances.erase(fx.instances.begin());
    fx.instances.front().pos[0] = 0.f;
    fx.instances.front().scale = 128.f;
    const auto farCam = MakeCamera({0.f, -97900.f, 0.f}, {0.f, 1.f, 0.f});
    auto readRed = [&]() {
        REQUIRE(RenderAndRead(*r, farCam, s, 1).valid);
        std::vector<std::uint32_t> image;
        REQUIRE(r->ReadbackColorRgba8(image));
        return int(image[64 * 192 + 96] & 255u);
    };
    r->ClearFxCatalog();
    const int background = readRed();
    REQUIRE(r->UploadFxCatalog(&fx, nullptr, &err));
    const int half = readRed() - background;
    fx.assets[1].kind = static_cast<std::uint32_t>(snan::world::DistantFxKind::Rapids);
    REQUIRE(r->UploadFxCatalog(&fx, nullptr, &err));
    const int full = readRed() - background;
    REQUIRE(full > 60);
    CHECK(std::abs(2 * half - full) <= 4);
}

TEST_CASE("Dense FX skip only instances hidden in both depth targets", "[stage1][gpu][fx][external]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    RendererConfig cfg;
    cfg.width = 512;
    cfg.height = 256;
    cfg.chunkCapacity = cfg.survivorCapacity = cfg.candidateCapacity = cfg.visibleTriangleCapacity = 256;
    D3D11NaniteRenderer r;
    std::string err;
    REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    auto color = MakeColorTarget(dev.Get(), cfg.width, cfg.height, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto copy = MakeColorTarget(dev.Get(), cfg.width, cfg.height, DXGI_FORMAT_R16G16B16A16_FLOAT);
    snan::world::FxCatalog fx;
    fx.textureSize = 1;
    fx.materials.emplace_back().flags = snan::world::kFxFlagDoubleSided;
    for (const auto [x,z] : {std::pair{-200.f,-200.f}, {200.f,-200.f}, {200.f,200.f}, {-200.f,200.f}})
        fx.vertices.push_back({{x,0,z}, {0,-1,0}});
    fx.indices = {0,1,2,0,2,3};
    fx.indices.resize(512 * 3, 0); // one dense batch, with a single non-degenerate quad
    fx.submeshes.push_back({0,0,4,0,512 * 3});
    fx.assets.push_back({0,1,0,1,{0,0,0},300.f});
    // Two survivors among three 32-bit mask words, at opposite sides of the viewport.
    for (UINT i = 0; i < 70; ++i)
        fx.instances.push_back({i + 1,0,{i == 32 ? -3000.f : 3000.f, i == 32 || i == 69 ? 10000.f : 30000.f,0},
                                {0,0,0},1.f,2,3,0,0});
    REQUIRE(r.UploadFxCatalog(&fx, nullptr, &err));
    ExternalRenderParams p;
    p.rtWidth = cfg.width;
    p.rtHeight = cfg.height;
    p.viewport = {0,0,400,200,0,1}; // dynamic resolution inside a larger allocation
    p.mainRTV = color.rtv.Get();
    p.mainCopyRTV = copy.rtv.Get();
    p.enableHiZ = false;
    p.zFar = 100000.f;
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0,1,0,0), XMVectorSet(0,0,1,0));
    p.view = Store(view);
    for (bool reversed : {false,true}) {
        CAPTURE(reversed);
        auto depth = MakeDepthTarget(dev.Get(), cfg.width, cfg.height, reversed);
        auto other = MakeDepthTarget(dev.Get(), cfg.width, cfg.height, reversed);
        p.skyrimDSV = depth.dsv.Get();
        p.mainCopyDSV = other.dsv.Get();
        auto proj = XMMatrixPerspectiveFovRH(1.f, 2.f, reversed ? p.zFar : p.zNear, reversed ? p.zNear : p.zFar);
        p.projY = XMVectorGetY(proj.r[1]);
        p.viewProj = p.prevViewProj = p.viewProjUnjittered = p.prevViewProjUnjittered = Store(view * proj);
        REQUIRE(p.ReversedSceneDepth() == reversed);
        const float wall = reversed ? 1.f : 0.f;
        const float middle = reversed ? .0007f : .9993f;
        auto run = [&](float mainZ, float copyZ, bool cull) {
            const float black[4]{};
            ctx->ClearRenderTargetView(color.rtv.Get(), black);
            ctx->ClearRenderTargetView(copy.rtv.Get(), black);
            ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, mainZ, 0);
            ctx->ClearDepthStencilView(other.dsv.Get(), D3D11_CLEAR_DEPTH, copyZ, 0);
            p.skyrimDepthSRV = cull ? depth.srv.Get() : nullptr;
            ComPtr<ID3D11Query> query;
            const D3D11_QUERY_DESC desc{D3D11_QUERY_PIPELINE_STATISTICS, 0};
            REQUIRE(SUCCEEDED(dev->CreateQuery(&desc, &query)));
            ctx->Begin(query.Get());
            REQUIRE(r.RenderIntoExternalTargets(p));
            ctx->End(query.Get());
            auto pixels = std::pair{ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get()),
                                    ReadTexels32(dev.Get(), ctx.Get(), copy.tex.Get())};
            D3D11_QUERY_DATA_PIPELINE_STATISTICS stats{};
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            HRESULT hr;
            while ((hr = ctx->GetData(query.Get(), &stats, sizeof(stats), 0)) == S_FALSE &&
                   std::chrono::steady_clock::now() < limit)
                std::this_thread::yield();
            REQUIRE(hr == S_OK);
            return std::pair{stats.IAPrimitives, std::move(pixels)};
        };
        const auto hidden = run(wall, wall, true);
        for (bool copyOnly : {false,true}) {
            const float a = copyOnly ? wall : middle, b = copyOnly ? middle : wall;
            const auto direct = run(a,b,false);
            const auto compact = run(a,b,true);
            REQUIRE(direct.first == hidden.first + 2 * 70 * 512);
            CHECK(compact.first == hidden.first + 2 * 2 * 512);
            CHECK((direct.second == compact.second));
            CHECK((compact.second.first != compact.second.second));
        }
    }
    CHECK(r.DrainDebugMessages().empty());
}

TEST_CASE("Native materials retain normal alpha before atlas repacking", "[stage1][cpu][native-materials]")
{
    pipeline::SnanTextureAtlas atlas;
    atlas.kind = pipeline::AtlasKind::Normal;
    atlas.format = pipeline::AtlasFormat::BC3;
    atlas.sliceSize = 4;
    atlas.paths = {"", "textures\\test_n.dds"};
    atlas.pixels.assign(2 * 3 * 16, 255);
    auto* alpha = atlas.pixels.data() + atlas.pixels.size() - 16;
    alpha[0] = 190;
    alpha[1] = 50;
    alpha[2] = 0xfau; // selector 2 in the 8-value ramp
    CHECK(std::abs(NormalMaskMean(atlas, 1) - 170.f / 255.f) < 1.e-6f);
    std::swap(alpha[0], alpha[1]);
    CHECK(std::abs(NormalMaskMean(atlas, 1) - 78.f / 255.f) < 1.e-6f);
    alpha[2] = 6;
    CHECK(NormalMaskMean(atlas, 1) == 0.f);
    alpha[2] = 7;
    CHECK(NormalMaskMean(atlas, 1) == 1.f);
    CHECK(NormalMaskMean(atlas, 0) == 0.f);
    CHECK(NormalMaskMean(atlas, 2) == 0.f);
    atlas.pixels.pop_back();
    CHECK(NormalMaskMean(atlas, 1) == 0.f);
    CHECK(PackSurfaceHighlight(1.f, 32.f, .25f) == PackHalf2(.25f, 32.f));
    CHECK(PackSurfaceHighlight(0.f, 32.f, 1.f) == 0u);
    CHECK(PackSurfaceHighlight(4.f, 32.f, 0.f) == 0u);
    CHECK(PackSurfaceHighlight(1.f, std::numeric_limits<float>::quiet_NaN(), 1.f) == 0u);
    CHECK(PackSurfaceHighlight(100.f, 512.f, 1.f) == PackHalf2(4.f, 128.f));
}

TEST_CASE("Surface lighting validates spatial bins and copies just the BC3 alpha mip tail",
          "[stage1][cpu][static-lights][surface-masks]")
{
    std::array<world::StaticLight, 1> sources{{{1,2,{-8,1,0},128,{255,1,2,255},1}}};
    LightGrid grid(sources);
    for (int x : {255, 256}) for (int y : {255, 256}) {
        const auto header = grid.words[y*512+x];
        REQUIRE(header >> 24 == 1);
        const auto start = grid.words.at(header & 0xffffffu);
        CHECK(std::bit_cast<float>(grid.words.at(start)) == -8.f);
        CHECK(grid.words.at(start+4) == 0x0201ffu);
    }
    CHECK(grid.words[257*512+256] == 0u);
    sources[0].radius = std::numeric_limits<float>::infinity();
    CHECK_THROWS(LightGrid{sources});
    pipeline::SnanTextureAtlas a;
    a.kind = pipeline::AtlasKind::Normal;
    a.format = pipeline::AtlasFormat::BC3;
    a.sliceSize = 128;
    a.paths = {"", "x"};
    constexpr unsigned blocks = 256+64+16+4+1+1+1;
    a.pixels.resize((1024+blocks)*16*2);
    for (unsigned j=0;j<2;++j) {
        auto* data = a.pixels.data()+((1024+blocks)*j+1024)*16;
        for (unsigned i=0;i<blocks;++i) std::fill_n(data+16*i,8,std::uint8_t(j+1));
    }
    const SurfaceMasks masks(a);
    CHECK(masks.levels == 7);
    REQUIRE(masks.pixels.size() == blocks*8*2);
    CHECK(std::count(masks.pixels.begin(), masks.pixels.end(),1) == blocks*8);
    CHECK(std::count(masks.pixels.begin(), masks.pixels.end(),2) == blocks*8);
    a.pixels.pop_back();
    CHECK_THROWS(SurfaceMasks{a});
}

TEST_CASE("Native detail fades authored highlights and grazing leaf filtering in camera space",
          "[stage1][gpu][native-materials][external]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    constexpr UINT w = 256, h = 128;
    auto color = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto depth = MakeDepthTarget(dev.Get(), w, h);
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    std::string err;
    REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));

    pipeline::SnanTextureAtlas normals;
    normals.kind = pipeline::AtlasKind::Normal;
    normals.sliceSize = 1;
    normals.paths = {"", "textures\\dark_n.dds", "textures\\mid_n.dds", "textures\\bright_n.dds", "textures\\leaf_n.dds"};
    for (auto mask : {255, 0, 128, 255})
        normals.pixels.insert(normals.pixels.end(), {128, 128, 255, static_cast<std::uint8_t>(mask)});
    normals.pixels.insert(normals.pixels.end(), {240, 128, 188, 255});
    pipeline::SnanTextureAtlas leaves;
    leaves.sliceSize = 8;
    leaves.paths = {"", "textures\\leaf.dds"};
    // Only mip zero reflects blue. Keep red and green equal so the twig and
    // needle lighting heuristics do not change the interpolated ambient term.
    constexpr UINT texels = 64 + 16 + 4 + 1;
    leaves.pixels.assign(2 * texels * 4, 255);
    for (UINT i = texels + 64; i < 2 * texels; ++i) leaves.pixels[i * 4 + 2] = 0;

    // Four opaque surfaces (black, mid, white mask, and specular disabled),
    // an elongated TREE card, an identical STAT and a face-on TREE card.
    Scene scene;
    for (unsigned i = 0; i < 7; ++i) {
        auto& asset = scene.assets.emplace_back();
        auto& mat = asset.materials.emplace_back();
        if (i < 4) {
            mat.normalPath = normals.paths[std::min(i + 1, 3u)];
            mat.specularStrength = i == 3 ? 0.f : 1.f;
            mat.baseColor[0] = .15f;
        } else {
            mat.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
            mat.normalPath = normals.paths.back();
        }
        scene.assetDiffuseSlices.push_back({i < 4 ? 0u : 1u});
        auto& group = asset.groups.emplace_back();
        group.clusterCount = 1;
        group.error = 1.e20f;
        auto& c = asset.clusters.emplace_back();
        c.radius = group.radius = 150.f;
        c.refinedGroup = -1;
        c.packedCone = 0x7f000000u;
        c.packedCounts = PackClusterCounts(4, 2);
        c.packedMeta = PackClusterMeta(0, 0, i < 4 ? 0 :
            kClusterFlagAlphaTest | kClusterFlagDoubleSided | kClusterFlagFoliage);
        c.aabbMin[0] = c.aabbMin[2] = -96.f;
        c.aabbMax[0] = c.aabbMax[2] = 96.f;
        c.aabbMin[1] = -1.f;
        c.aabbMax[1] = 1.f;
        for (const auto corner : {XMFLOAT2{-96,-96}, XMFLOAT2{96,-96}, XMFLOAT2{96,96}, XMFLOAT2{-96,96}}) {
            auto& v = asset.vertices.emplace_back();
            v.pos[0] = corner.x;
            v.pos[2] = corner.y;
            v.colorRgba8 = 0xffffffffu;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(corner.x / 16.f, corner.y / (i == 6 ? 16.f : 256.f));
        }
        asset.packedTriangles = {0x020100u, 0x030200u};
        auto& instance = scene.instances.emplace_back();
        instance.world = MakeInstanceTransform((float(i) - 3.f) * 256.f, 0, 0, 0, 1);
        instance.assetIndex = i;
        instance.treePlacement = i == 4 || i == 6;
    }
    ResolveNormalAtlas(scene, normals);
    REQUIRE(scene.normalMaterials == 7u);
    REQUIRE(UploadScene(renderer, scene, &err));
    const auto nViews = normals.UploadToD3D11TextureArrays(dev.Get());
    const auto lViews = leaves.UploadToD3D11TextureArrays(dev.Get());
    renderer.SetNormalAtlas(nViews[0].Get());
    renderer.SetDiffuseAtlas(lViews[0].Get());
    renderer.SetMaterialDetail(true, false);
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.enableHiZ = false;
    p.sunDir = {0, -1, 0};
    p.sunColor = {1, 0, 0};
    p.skyAmbient = p.groundAmbient = {0, 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    p.view = Store(view);
    const auto sample = [&](float d, bool enabled, bool direct = false) {
        p.nativeDetail = enabled;
        p.projY = d / 512.f; // same eight world units per pixel at every distance
        const auto proj = XMMatrixPerspectiveFovRH(2.f * std::atan(1.f / p.projY), 2.f, p.zNear, 353840.f);
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {0, -d, 0};
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        const float black[4]{};
        ctx->ClearRenderTargetView(color.rtv.Get(), black);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        const auto pixels = ReadTexels32(dev.Get(), ctx.Get(), color.tex.Get());
        std::array<float, 7> result{};
        for (UINT i = 0; i < result.size(); ++i)
            result[i] = HalfAt(pixels, 64 * w + (i + 1) * 32, i < 4 || direct ? 0 : 2);
        return result;
    };
    const auto base = sample(12288.f, false);
    const auto detailed = sample(12288.f, true);
    const auto mid = sample(19968.f, true);
    const auto distant = sample(24576.f, true);
    const auto distantBase = sample(24576.f, false);
    const auto restored = sample(12288.f, false);
    REQUIRE(base[0] > .14f);
    CHECK(detailed[0] == base[0]);
    CHECK(detailed[3] == base[3]);
    CHECK(std::abs((detailed[1] - base[1]) - .02f) < .004f);
    CHECK(std::abs((detailed[2] - base[2]) - .04f) < .004f);
    CHECK(std::abs((mid[2] - base[2]) - .02f) < .004f);
    CHECK(detailed[4] > base[4] + .1f);
    CHECK(detailed[5] == base[5]);
    CHECK(detailed[6] == base[6]);
    CHECK(std::abs(mid[4] - (detailed[4] + base[4]) * .5f) < .04f);
    CHECK(distant == distantBase);
    CHECK(base == restored);

    // Use a second set of masks with the opposite pattern from the mean
    // stored on the material. Verify the shaders actually sample the BC4 array.
    pipeline::SnanTextureAtlas bc;
    bc.kind = pipeline::AtlasKind::Normal;
    bc.format = pipeline::AtlasFormat::BC3;
    bc.sliceSize = 4;
    bc.paths = normals.paths;
    constexpr unsigned maskBytes = 3 * 16; // 4x4, 2x2, 1x1
    bc.pixels.resize(bc.paths.size() * maskBytes);
    for (unsigned offset = 0; offset < maskBytes; offset += 16)
        bc.pixels[maskBytes + offset] = 255;
    const auto maskViews = SurfaceMasks(bc).Upload(dev.Get());
    // Light across y=0 from the neighbouring bin, a back-facing lamp, and
    // one too far away to affect the surface. No shadow or geometry changes.
    const std::array<world::StaticLight,3> sources{{
        {1,10,{-768,-100,0},180,{255,0,0,255},1},
        {2,10,{-512,100,0},180,{255,0,0,255},1},
        {3,10,{-256,-200,0},100,{255,0,0,255},1}}};
    const auto lamps = LightGrid(sources).Upload(dev.Get());
    const auto referenceDepth = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
    renderer.SetSurfaceLighting(lamps.Get(), maskViews[0].Get(), nullptr);
    p.surfaceMasks = true;
    const auto spatial = sample(12288.f, true);
    CHECK(renderer.SurfaceMasksActive());
    CHECK(std::abs(spatial[0] - base[0] - .04f) < .004f);
    CHECK(spatial[1] == base[1]);
    CHECK(spatial[2] == base[2]);
    CHECK(spatial[3] == base[3]);
    p.surfaceMasks = false;
    p.staticLights = true;
    const auto nearby = sample(12288.f, true);
    CHECK(renderer.StaticLightsActive());
    CHECK(nearby[0] > detailed[0] + .04f);
    CHECK(nearby[1] == detailed[1]);
    CHECK(nearby[2] == detailed[2]);
    CHECK(ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get()) == referenceDepth);
    CHECK(sample(24576.f, true) == distant);
    renderer.SetSurfaceLighting(nullptr, nullptr, nullptr);
    CHECK(sample(12288.f, true) == detailed);
    CHECK_FALSE(renderer.StaticLightsActive());
    p.staticLights = false;
    for (const auto& message : renderer.DrainDebugMessages()) FAIL_CHECK(message);

    // The normal map tilts the leaf away from the red light. It is shared
    // with an ordinary STAT, which must not inherit either leaf treatment.
    const auto flat = sample(12288.f, false, true);
    const auto tilted = sample(12288.f, true, true);
    const auto partial = sample(19968.f, true, true);
    for (unsigned i : {4u, 6u}) {
        CHECK(tilted[i] + .08f < flat[i]);
        CHECK(partial[i] > tilted[i]);
        CHECK(partial[i] < flat[i]);
    }
    CHECK(tilted[5] == flat[5]);
    CHECK(sample(24576.f, true, true) == sample(24576.f, false, true));
    renderer.SetMaterialDetail(false, false);
    const auto noMap = sample(12288.f, true, true);
    CHECK(noMap[4] == flat[4]);
    CHECK(noMap[6] == flat[6]);
}

TEST_CASE("Native detail selects one DAG level by camera distance at a fixed projected error",
          "[stage1][gpu][near-ring][external]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    constexpr UINT size = 128;
    auto color = MakeColorTarget(dev.Get(), size, size, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto depth = MakeDepthTarget(dev.Get(), size, size);
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = cfg.height = size;
    std::string err;
    REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    AddRefinementQuad(asset, 0, 0, 96, 150, -1, 12);
    AddRefinementQuad(asset, 0, 0, 32, 150, 0, 1.e20f);
    // A nonzero pivot catches a ring computed from the world origin.
    scene.instances.push_back(PlaceInstance(0, -49152, 65536, 0, 0, 1));
    REQUIRE(UploadScene(renderer, scene, &err));
    ExternalRenderParams p;
    p.rtWidth = p.rtHeight = size;
    p.viewport = {0, 0, float(size), float(size), 0, 1};
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.enableHiZ = p.enableBackfaceCone = false;
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    p.view = Store(view);
    auto fine = [&](float distance, bool active, float threshold = 2.f) {
        CAPTURE(distance, active, threshold);
        p.nativeDetail = active;
        p.errorThresholdPx = threshold;
        // Hold the two candidate footprints constant at 24 and 8 pixels.
        p.projY = distance / 512.f;
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {-49152, 65536 - distance, 0};
        const auto proj = XMMatrixPerspectiveFovRH(2.f * std::atan(1.f / p.projY), 1.f, p.zNear, 353840.f);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        CHECK(renderer.ReadbackLastFrameStats().VisibleTriangles() == 2u);
        auto pixels = ReadTexels32(dev.Get(), ctx.Get(), depth.tex.Get());
        CHECK((pixels[64 * size + 64] & 0xffffffu) < 0xffffffu);
        return (pixels[64 * size + 72] & 0xffffffu) < 0xffffffu;
    };
    CHECK_FALSE(fine(12288, false));
    CHECK(fine(12288, true));
    CHECK(fine(18432, true));
    CHECK_FALSE(fine(21504, true));
    CHECK_FALSE(fine(24576, true));
    CHECK(fine(24576, true, .75f)); // Never coarsen a stricter user target.
    p.wideDetail = true;
    CHECK(fine(32768, false));
    CHECK(fine(45056, true));
    CHECK(fine(46080, false));
    CHECK_FALSE(fine(50176, true));
    CHECK_FALSE(fine(51200, false));
    CHECK(fine(57344, false, .75f));
    p.wideDetail = false;
    CHECK_FALSE(fine(12288, false));
}

#include "ShadowOverlapTests.inl"
#include "CompactWorkTests.inl"
#include "ReverseSceneDepthTests.inl"

TEST_CASE("Software material resolve preserves the eight Community Lighting outputs", "[stage1][gpu][sw-raster][external][raster-material]")
{
    ComPtr<ID3D11Device> dev = RasterTestDevice();
    ComPtr<ID3D11DeviceContext> ctx;
    dev->GetImmediateContext(&ctx);
    ctx->ClearState();
    constexpr UINT w = 641, h = 321;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    D3D11NaniteRenderer renderer;
    std::string error;
    REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
    Scene scene;
    for (unsigned i = 0; i < 4; ++i) {
        auto& asset = scene.assets.emplace_back();
        auto& m = asset.materials.emplace_back();
        m.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        m.baseColor[0] = .25f + .125f * float(i);
        m.baseColor[1] = .6f;
        m.baseColor[2] = .75f;
        m.baseColor[3] = 1.f;
        MakeRasterGrid(asset, 18.f, i % 2 != 0);
        for (auto& v : asset.vertices) v.colorRgba8 = 0xff90c0d0u;
        scene.instances.push_back(PlaceInstance(i, 110.f * (float(i) - 1.5f), 0, 0, 0, 1));
    }
    // Two sparse quads share the draw with the micro grids. Their
    // presence selects indexed coverage on the second hybrid frame.
    auto& quad = scene.assets.emplace_back();
    quad.materials.push_back(scene.assets.front().materials.front());
    AddRefinementQuad(quad, 0, 0, 18.f, 26.f, -1, FLT_MAX);
    for (auto& v : quad.vertices) {
        v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
    }
    for (float x : {-110.f, 110.f})
        scene.instances.push_back(PlaceInstance(4, x, 0, 100.f, 0, 1));
    REQUIRE(UploadScene(renderer, scene, &error));
    TempDir host("snan_sw_lighting");
    WriteTestHostShaders(host.path / "Common");
    NativeLightingInputs native;
    std::array<SimTarget, 8> surfaces;
    for (std::size_t i = 0; i < surfaces.size(); ++i) {
        surfaces[i] = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        native.targets[i] = surfaces[i].rtv.Get();
    }
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC desc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA data{shared, 0, 0};
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&desc, &data, &native.constants[5])));
    const auto depth = MakeDepthTarget(dev.Get(), w, h);
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(XM_PI / 3.f, float(w) / h, 10.f, 100000.f);
    p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {0, -1000, 0};
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 10;
    p.zFar = 100000;
    p.mainRTV = surfaces[0].rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.nativeLighting = &native;
    p.enableGrass = false;
    for (bool linear : {false, true}) {
        CAPTURE(linear);
        if (linear) std::ofstream(host.path / "Common/ColorManagement.hlsli") << '\n';
        const bool loaded = renderer.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
        INFO(error);
        REQUIRE(loaded);
        std::array<std::vector<std::uint32_t>, 8> expected;
        std::vector<float> hw, sm5;
        for (int mode : {0, 1, 3, 0, 2, 3}) {
            CAPTURE(mode);
            // A nonzero sentinel also exercises targets whose expected output is black.
            const float clear[]{.125f, .25f, .5f, .5f};
            for (const auto& t : surfaces) ctx->ClearRenderTargetView(t.rtv.Get(), clear);
            ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
            p.softwareRaster = mode != 0;
            p.forceSm5Raster = mode == 1;
            ++p.mainFrameNumber;
            renderer.InvalidateHiZHistory();
            REQUIRE(renderer.RenderIntoExternalTargets(p));
            REQUIRE(renderer.NativeLightingResolved());
            const auto stats = renderer.ReadbackLastFrameStats();
            REQUIRE(stats.valid);
            REQUIRE(stats.OverflowFlags() == 0);
            REQUIRE(stats.raw[kStatSoftwareClusters] == (mode == 0 ? 0u : 4u));
            CHECK(stats.DrawnClusters() == 6u);
            if (mode == 1) CHECK(stats.rasterBackend == RasterBackend::Sm5);
            if (mode == 2 && GetEnvironmentVariableW(L"SNAN_REQUIRE_NVAPI", nullptr, 0))
                CHECK(stats.rasterBackend == RasterBackend::Nvapi);
            if (mode == 3) CHECK(stats.rasterBackend == RasterBackend::Coverage);
            std::vector<float> z;
            REQUIRE(renderer.ReadbackDepth(z));
            if (mode == 0) hw = z;
            if (mode == 1) sm5 = z;
            if (mode == 2) CHECK(z == sm5);
            if (mode == 3) CHECK(z == hw);
            REQUIRE(z.size() == hw.size());
            std::size_t pixels = 0, different = 0;
            for (std::size_t i = 0; i < z.size(); ++i) {
                pixels += hw[i] > 0;
                different += (z[i] > 0) != (hw[i] > 0) || !(std::abs(hw[i] - z[i]) < 1.e-6f);
            }
            REQUIRE(pixels > 250);
            REQUIRE(different == 0);
            for (std::size_t i = 0; i < surfaces.size(); ++i) {
                CAPTURE(i);
                auto actual = ReadTexels32(dev.Get(), ctx.Get(), surfaces[i].tex.Get());
                REQUIRE(actual.size() == z.size() * 2);
                if (mode == 0) {
                    std::size_t written = 0;
                    for (std::size_t j = 0; j < z.size(); ++j)
                        written += HalfAt(actual, j, 3) != clear[3];
                    CHECK(written == pixels);
                    expected[i] = std::move(actual);
                } else {
                    CHECK(actual == expected[i]);
                }
            }
        }
    }
    ctx->ClearState();
}

TEST_CASE("Grass brightness and the host's LOD sliders each scale only their own surfaces in HDR", "[gpu][external][grass][brightness]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    constexpr UINT w = 961, h = 301; // wide enough for the renderer to reuse distant grass
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.reuseGrass = true;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
    AddGrassAndRocks(r);
    const auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto depth = MakeDepthTarget(device.Get(), w, h);
    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0,1,0,0), XMVectorSet(0,0,1,0));
    const auto proj = XMMatrixPerspectiveFovRH(.5f, float(w) / h, 15.f, 353840.f);
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.sunColor = {};
    p.skyAmbient = p.groundAmbient = {.6f, .6f, .6f};
    p.reuseGrass = true;

    // Run the real material pass and CommunityLighting resolve with deterministic host lighting.
    // A white sheet already fills the private UNORM albedo, so scaling it there would fail at 1.5x.
    TempDir host("snan_brightness");
    const auto common = host.path / "Common";
    WriteTestHostShaders(common);
    TempDir openHost("snan_brightness_open");
    WriteOpenShadersHost(openHost.path);
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC desc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA data{shared, 0, 0};
    REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, &data, &native.constants[5])));

    struct Picture { std::vector<std::uint32_t> color, depth; };
    const auto draw = [&] {
        const float clear[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), clear);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        ++p.mainFrameNumber;
        REQUIRE(r.RenderIntoExternalTargets(p));
        REQUIRE(r.NativeLightingResolved() == bool(p.nativeLighting));
        return Picture{ReadTexels32(device.Get(), context.Get(), color.tex.Get()),
                       ReadTexels32(device.Get(), context.Get(), depth.tex.Get())};
    };
    for (const auto mode : {"forward", "legacy", "linear", "open"}) {
        CAPTURE(mode);
        if (std::string_view(mode) != "forward") {
            if (std::string_view(mode) == "linear") std::ofstream(common / "ColorManagement.hlsli") << '\n';
            const bool loaded = r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer",
                                                     std::string_view(mode) == "open" ? openHost.path : host.path, &error);
            INFO(error);
            REQUIRE(loaded);
            p.nativeLighting = &native;
        }
        p.enableGrass = false;
        const auto rocks = draw();
        p.enableGrass = true;
        const auto baseline = draw();
        if (!p.nativeLighting) REQUIRE(r.ReuseCounts().first > 0);
        for (const float scale : {.5f, 1.5f, 1.f}) {
            CAPTURE(scale);
            r.SetGrassBrightness(scale);
            const auto changed = draw();
            REQUIRE(changed.depth == baseline.depth);
            if (scale == 1.f) CHECK(changed.color == baseline.color);
            std::size_t grassPixels{}, rockPixels{}, errors{};
            for (std::size_t i = 0; i < baseline.depth.size(); ++i) {
                if (baseline.depth[i] == rocks.depth[i]) {
                    if ((rocks.depth[i] & 0xffffffu) != 0xffffffu) ++rockPixels;
                    errors += changed.color[i*2] != baseline.color[i*2] || changed.color[i*2+1] != baseline.color[i*2+1];
                    continue;
                }
                ++grassPixels;
                // White grass in uniform ambient light. Forward has a 1.35 ambient factor.
                const float expected = p.nativeLighting ? .8f : .6f * 1.35f;
                for (int channel = 0; channel < 3; ++channel)
                    errors += !(std::abs(HalfAt(changed.color, i, channel) - scale * expected) < .002f);
            }
            CHECK(grassPixels > 100);
            CHECK(rockPixels > 100);
            CHECK(errors == 0);
        }
    }

    // White surfaces come out of the host's colour conversion at one half here, so a gamma shows.
    std::ifstream original(common / "SharedData.hlsli");
    std::string shaders{std::istreambuf_iterator<char>(original), {}};
    original.close();
    for (const std::string name : {"Diffuse", "Albedo"}) {
        const auto at = shaders.find("float3 " + name + "(float3 v) { return v; }");
        REQUIRE(at != shaders.npos);
        shaders.replace(at, name.size() + 31, "float3 " + name + "(float3 v) { return v * .5; }");
    }
    std::ofstream(common / "SharedData.hlsli") << shaders;
    const auto feature = host.path / "Features/LODBlending.ini";
    std::filesystem::create_directory(feature.parent_path());
    const auto reload = [&](bool installed) {
        std::filesystem::remove(feature);
        if (installed) std::ofstream(feature) << '\n';
        const bool loaded = r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
        INFO(error);
        REQUIRE(loaded);
    };
    const auto set = [&](float brightness, float gamma) {
        float values[37 * 4]{};
        values[5] = brightness;
        values[9] = gamma;
        const D3D11_SUBRESOURCE_DATA changed{values, 0, 0};
        REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, &changed, native.constants[5].ReleaseAndGetAddressOf())));
    };
    for (const bool linear : {false, true}) {
        CAPTURE(linear);
        std::filesystem::remove(common / "ColorManagement.hlsli");
        if (linear) std::ofstream(common / "ColorManagement.hlsli") << '\n';
        reload(false);
        set(.25f, 3.f);
        p.enableGrass = false;
        const auto rocks = draw();
        p.enableGrass = true;
        const auto baseline = draw(); // a host without the feature leaves its values alone
        reload(true);
        for (const auto [brightness, gamma] : {std::pair{1.f, 1.f}, {.5f, 1.f}, {1.5f, 1.f}, {1.f, 2.f}, {1.5f, 2.f}}) {
            CAPTURE(brightness, gamma);
            set(brightness, gamma);
            const auto changed = draw();
            REQUIRE(changed.depth == baseline.depth);
            const float factor = brightness * std::pow(.5f, gamma - 1.f);
            std::size_t grassPixels{}, rockPixels{}, errors{};
            for (std::size_t i = 0; i < baseline.depth.size(); ++i) {
                if (baseline.depth[i] != rocks.depth[i]) {
                    ++grassPixels;
                    errors += changed.color[i*2] != baseline.color[i*2] || changed.color[i*2+1] != baseline.color[i*2+1];
                    continue;
                }
                if ((rocks.depth[i] & 0xffffffu) == 0xffffffu) continue;
                ++rockPixels;
                for (int channel = 0; channel < 3; ++channel)
                    errors += !(std::abs(HalfAt(changed.color, i, channel) - factor * HalfAt(baseline.color, i, channel)) < .002f);
            }
            CHECK(grassPixels > 100);
            CHECK(rockPixels > 100);
            CHECK(errors == 0);
        }
    }
}

TEST_CASE("Incompatible PhysicalSky shader retries native lighting without PHYSICAL_SKY", "[stage1][gpu][external][lighting]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);

    TempDir host("snan_physsky_retry");
    WriteTestHostShaders(host.path / "Common");
    std::filesystem::create_directories(host.path / "PhysicalSky");
    std::ofstream(host.path / "PhysicalSky/Common.hlsli") << "#error incompatible PhysicalSky API\n";

    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = cfg.height = 64;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    error.clear();
    const bool loaded = r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
    INFO(error);
    REQUIRE(loaded);
    CHECK(r.NativeLightingLoaded());
    CHECK(error.contains("PhysicalSky skipped"));
}

TEST_CASE("Incompatible SnowCover shader retries native lighting without SNAN_SNOW_COVER", "[stage1][gpu][external][lighting]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);

    TempDir host("snan_snowcover_retry");
    WriteTestHostShaders(host.path / "Common");
    {
        std::ofstream shared(host.path / "Common/SharedData.hlsli", std::ios::app);
        shared << "\n// SnowCoverSettings snowCoverSettings;\n";
    }
    std::filesystem::create_directories(host.path / "SnowCover");
    std::ofstream(host.path / "SnowCover/SnowCover.hlsli")
        << "// ApplySnowBase( ApplySnowFoliage(\n#error incompatible SnowCover API\n";

    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = cfg.height = 64;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    error.clear();
    const bool loaded = r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
    INFO(error);
    REQUIRE(loaded);
    CHECK(r.NativeLightingLoaded());
    CHECK_FALSE(r.NativeSnowCoverCompiled());
    CHECK(error.contains("SnowCover skipped"));
}

TEST_CASE("Stage1: distant tree sway bends TREE crowns above base while keeping roots and statics fixed", "[stage1][gpu][sway]")
{
    auto r = MakeRenderer(192, 192);
    // Vertical trunk strip: x in [-16, 16], z in [0, 900] (base pinned at z = 0, crown at z = 900).
    SnanAsset post;
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided;
    m.baseColor[0] = 0.20f;
    m.baseColor[1] = 0.85f;
    m.baseColor[2] = 0.25f;
    m.baseColor[3] = 1.0f;
    post.materials.push_back(m);

    const float coords[4][3] = {
        { -16.f, 0.f,   0.f },
        {  16.f, 0.f,   0.f },
        {  16.f, 0.f, 900.f },
        { -16.f, 0.f, 900.f }
    };
    for (int i = 0; i < 4; ++i) {
        SnanGpuVertex v{};
        v.pos[0] = coords[i][0];
        v.pos[1] = coords[i][1];
        v.pos[2] = coords[i][2];
        v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
        v.colorRgba8 = 0xFFFFFFFFu;
        post.vertices.push_back(v);
    }
    post.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };

    SnanGpuGroup g{};
    g.center[0] = 0.f; g.center[1] = 0.f; g.center[2] = 450.f;
    g.radius = 460.f;
    g.error = FLT_MAX;
    g.clusterCount = 1u;
    post.groups.push_back(g);

    SnanGpuCluster c{};
    c.center[0] = 0.f; c.center[1] = 0.f; c.center[2] = 450.f;
    c.radius = 460.f;
    c.aabbMin[0] = -16.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = 0.f;
    c.aabbMax[0] =  16.f; c.aabbMax[1] =  1.f; c.aabbMax[2] = 900.f;
    c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(4u, 2u);
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u;
    post.clusters.push_back(c);

    SnanSubmeshRecord sub{};
    sub.groupCount = 1u;
    sub.clusterCount = 1u;
    sub.levelCount = 1u;
    std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    post.submeshes.push_back(sub);
    std::memcpy(post.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(post.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    post.boundingSphere[2] = 450.f;
    post.boundingSphere[3] = 460.f;

    Scene sc;
    sc.assets.push_back(std::move(post));
    // Left: non-tree static post at x = -220. Right: TREE placement at x = +220.
    SceneInstance statInst{};
    statInst.assetIndex = 0u;
    XMStoreFloat4x4(&statInst.world, XMMatrixTranslation(-220.f, 0.f, 0.f));
    statInst.treePlacement = false;
    sc.instances.push_back(statInst);

    SceneInstance treeInst{};
    treeInst.assetIndex = 0u;
    XMStoreFloat4x4(&treeInst.world, XMMatrixTranslation(220.f, 0.f, 0.f));
    treeInst.treePlacement = true;
    sc.instances.push_back(treeInst);

    std::string err;
    REQUIRE(UploadScene(*r, sc, &err));
    const Camera cam = MakeCamera({ 0.f, -1500.f, 450.f }, { 0.f, 1.f, 0.f });

    auto renderWind = [&](XMFLOAT4 wind) {
        RenderSettings s;
        s.enableHiZ = false;
        s.enableBackfaceCone = false;
        s.treeWind = wind;
        const auto st = RenderAndRead(*r, cam, s, 1);
        REQUIRE(st.valid);
        REQUIRE(st.VisibleTriangles() == 4u);
        std::vector<std::uint32_t> rgba;
        REQUIRE(r->ReadbackColorRgba8(rgba));
        return rgba;
    };

    auto diffRegion = [](const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b,
                         int x0, int x1, int y0, int y1) {
        std::size_t changed = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x)
                if (a[static_cast<std::size_t>(y) * 192u + static_cast<std::size_t>(x)] !=
                    b[static_cast<std::size_t>(y) * 192u + static_cast<std::size_t>(x)])
                    ++changed;
        return changed;
    };

    const auto imgStill = renderWind({ 0.f, 0.f, 0.f, 0.f });
    const auto imgZeroAmp = renderWind({ 1.f, 0.f, 0.f, 2.5f });
    const auto imgWind1 = renderWind({ 1.f, 0.f, 80.f, 1.2f });
    const auto imgWind2 = renderWind({ 1.f, 0.f, 80.f, 3.8f });

    // Zero amplitude produces a bit-exact static frame.
    CHECK(diffRegion(imgStill, imgZeroAmp, 0, 192, 0, 192) == 0u);
    // Left half (static post, treePlacement=false) is completely untouched by wind.
    CHECK(diffRegion(imgStill, imgWind1, 0, 96, 0, 192) == 0u);
    CHECK(diffRegion(imgStill, imgWind2, 0, 96, 0, 192) == 0u);
    // Right half upper crown (TREE placement) visibly sways and varies over time (either time sample
    // may be near a zero-crossing of the tree's deterministic phase, so check peak displacement too).
    const auto d1 = diffRegion(imgStill, imgWind1, 96, 192, 0, 110);
    const auto d2 = diffRegion(imgStill, imgWind2, 96, 192, 0, 110);
    CHECK(std::max(d1, d2) > 40u);
    CHECK(diffRegion(imgWind1, imgWind2, 96, 192, 0, 110) > 40u);
    // Right half root rows at z ~ 0 stay pinned with zero detachment even at peak deflection.
    CHECK(diffRegion(imgStill, imgWind1, 96, 192, 165, 192) == 0u);
    CHECK(diffRegion(imgStill, imgWind2, 96, 192, 165, 192) == 0u);

    // With Hi-Z enabled across consecutive frames, swaying crowns must never be culled by rest-pose bounds.
    RenderSettings hiZSettings;
    hiZSettings.enableHiZ = true;
    hiZSettings.enableBackfaceCone = false;
    hiZSettings.treeWind = { 1.f, 0.f, 80.f, 1.2f };
    REQUIRE(RenderAndRead(*r, cam, hiZSettings, 1).VisibleTriangles() == 4u);
    hiZSettings.treeWind.w = 3.8f;
    const auto stHiZ = RenderAndRead(*r, cam, hiZSettings, 1);
    REQUIRE(stHiZ.valid);
    CHECK(stHiZ.VisibleTriangles() == 4u);
}

TEST_CASE("Stage1: UE 5.8 WPO Disable Distance smoothly fades sway to 100% static past cutoff",
          "[stage1][gpu][sway][wpo-cutoff]")
{
    RendererConfig cfg;
    cfg.width = 256u;
    cfg.height = 192u;
    cfg.unifiedVisBuffer = true;
    cfg.gpuBvhCull = true;
    cfg.gpuBvhMinClusters = 0u;
    cfg.prewarmWpoCutoff = true;
    auto r = std::make_unique<D3D11NaniteRenderer>();
    std::string initErr;
    REQUIRE(r->Initialize(cfg, &initErr));

    // Vertical tree strip: x in [-18, 18], z in [0, 900], base pinned at z = 0.
    SnanAsset tree;
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided;
    m.baseColor[0] = 0.18f;
    m.baseColor[1] = 0.80f;
    m.baseColor[2] = 0.22f;
    m.baseColor[3] = 1.0f;
    tree.materials.push_back(m);

    const float coords[4][3] = {
        { -18.f, 0.f,   0.f },
        {  18.f, 0.f,   0.f },
        {  18.f, 0.f, 900.f },
        { -18.f, 0.f, 900.f }
    };
    for (int i = 0; i < 4; ++i) {
        SnanGpuVertex v{};
        std::memcpy(v.pos, coords[i], sizeof(v.pos));
        v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
        v.colorRgba8 = 0xFFFFFFFFu;
        tree.vertices.push_back(v);
    }
    tree.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };

    SnanGpuGroup g{};
    g.center[2] = 450.f;
    g.radius = 460.f;
    g.error = FLT_MAX;
    g.clusterCount = 1u;
    tree.groups.push_back(g);

    SnanGpuCluster c{};
    c.center[2] = 450.f;
    c.radius = 460.f;
    c.aabbMin[0] = -18.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = 0.f;
    c.aabbMax[0] =  18.f; c.aabbMax[1] =  1.f; c.aabbMax[2] = 900.f;
    c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(4u, 2u);
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u;
    tree.clusters.push_back(c);

    SnanSubmeshRecord sub{};
    sub.groupCount = 1u;
    sub.clusterCount = 1u;
    sub.levelCount = 1u;
    std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    tree.submeshes.push_back(sub);
    std::memcpy(tree.aabbMin, c.aabbMin, sizeof(c.aabbMin));
    std::memcpy(tree.aabbMax, c.aabbMax, sizeof(c.aabbMax));
    tree.boundingSphere[2] = 450.f;
    tree.boundingSphere[3] = 460.f;

    // Camera at (0, 0, 450) looking +Y.
    // Cutoff D = 2000 -> fade band [1600, 2000]:
    //   Tree 0 (left):   origin XY = (-380, 1200) -> dist = 1258.7 < 1600 (100% full sway)
    //   Tree 1 (center): origin XY = (   0, 1800) -> dist = 1800.0 in (1600, 2000) (50% smooth fade)
    //   Tree 2 (right):  origin XY = (+680, 2200) -> dist = 2302.7 >= 2000 (0% -> 100% static!)
    Scene sc;
    sc.assets.push_back(std::move(tree));
    auto addTree = [&](float x, float y) {
        SceneInstance inst{};
        inst.assetIndex = 0u;
        XMStoreFloat4x4(&inst.world, XMMatrixTranslation(x, y, 0.f));
        inst.treePlacement = true;
        sc.instances.push_back(inst);
    };
    addTree(-380.f, 1200.f);
    addTree(   0.f, 1800.f);
    addTree(+680.f, 2200.f);

    std::string err;
    REQUIRE(UploadScene(*r, sc, &err));
    const Camera cam = MakeCamera({ 0.f, 0.f, 450.f }, { 0.f, 1.f, 0.f });

    auto render = [&](XMFLOAT4 wind, float disableDist, bool unifiedVis, bool hiZ) {
        RenderSettings s;
        s.enableHiZ = hiZ;
        s.enableBackfaceCone = false;
        s.unifiedVisBuffer = unifiedVis;
        s.gpuBvhCull = true;
        s.treeWind = wind;
        s.treeSwayDisableDistance = disableDist;
        const auto st = RenderAndRead(*r, cam, s, 1);
        REQUIRE(st.valid);
        REQUIRE(st.VisibleTriangles() == 6u);
        std::vector<std::uint32_t> rgba;
        REQUIRE(r->ReadbackColorRgba8(rgba));
        return rgba;
    };

    auto diffCols = [](const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b, int x0, int x1) {
        std::size_t n = 0;
        for (int y = 0; y < 192; ++y)
            for (int x = x0; x < x1; ++x)
                if (a[static_cast<std::size_t>(y) * 256u + static_cast<std::size_t>(x)] !=
                    b[static_cast<std::size_t>(y) * 256u + static_cast<std::size_t>(x)])
                    ++n;
        return n;
    };

    const XMFLOAT4 stillWind{ 0.f, 0.f, 0.f, 0.f };
    const XMFLOAT4 gustA{ 1.f, 0.f, 100.f, 1.2f };
    const XMFLOAT4 gustB{ 1.f, 0.f, 100.f, 3.8f };

    const auto imgStill = render(stillWind, 0.f, false, false);
    const auto imgDefaultA = render(gustA, 0.f, false, false);
    const auto imgDefaultB = render(gustB, 0.f, false, false);
    const auto imgCutoffA = render(gustA, 2000.f, false, false);
    const auto imgCutoffB = render(gustB, 2000.f, false, false);

    // 1. Default (0.0): all three trees sway (near, mid, AND far).
    CHECK(std::max(diffCols(imgStill, imgDefaultA, 0, 96), diffCols(imgStill, imgDefaultB, 0, 96)) > 30u);
    CHECK(std::max(diffCols(imgStill, imgDefaultA, 96, 160), diffCols(imgStill, imgDefaultB, 96, 160)) > 20u);
    CHECK(std::max(diffCols(imgStill, imgDefaultA, 160, 256), diffCols(imgStill, imgDefaultB, 160, 256)) > 15u);

    // 2. With TreeSwayDisableDistance=2000:
    //    - Near tree (< 1600): bit-exact identical to default full sway!
    CHECK(diffCols(imgDefaultA, imgCutoffA, 0, 96) == 0u);
    CHECK(diffCols(imgDefaultB, imgCutoffB, 0, 96) == 0u);
    //    - Mid-ramp tree (1800 in [1600, 2000]): smooth intermediate fade (differs from BOTH still AND full sway).
    CHECK(std::max(diffCols(imgStill, imgCutoffA, 96, 160), diffCols(imgStill, imgCutoffB, 96, 160)) > 5u);
    CHECK(std::max(diffCols(imgDefaultA, imgCutoffA, 96, 160), diffCols(imgDefaultB, imgCutoffB, 96, 160)) > 5u);
    //    - Far tree (>= 2000): 100% bit-exact static across BOTH wind timestamps!
    CHECK(diffCols(imgStill, imgCutoffA, 160, 256) == 0u);
    CHECK(diffCols(imgStill, imgCutoffB, 160, 256) == 0u);

    // 3. UnifiedVisBuffer + Hi-Z + BVH parity under WPO cutoff: far tree stays 100% static and zero trees culled.
    const auto imgVisStill = render(stillWind, 0.f, true, false);
    const auto imgVisCutA = render(gustA, 2000.f, true, true);
    const auto imgVisCutB = render(gustB, 2000.f, true, true);
    CHECK(diffCols(imgVisStill, imgVisCutA, 160, 256) == 0u);
    CHECK(diffCols(imgVisStill, imgVisCutB, 160, 256) == 0u);
    CHECK(diffCols(imgCutoffA, imgVisCutA, 0, 256) == 0u);

    // 4. World map disables WPO cutoff & sway cleanly (matches still image).
    {
        RenderSettings wm;
        wm.enableHiZ = false;
        wm.enableBackfaceCone = false;
        wm.gpuBvhCull = true;
        wm.isWorldMap = true;
        wm.treeWind = gustA;
        wm.treeSwayDisableDistance = 2000.f;
        const auto stWm = RenderAndRead(*r, cam, wm, 1);
        REQUIRE(stWm.valid);
        REQUIRE(stWm.VisibleTriangles() == 6u);
        std::vector<std::uint32_t> imgWm;
        REQUIRE(r->ReadbackColorRgba8(imgWm));
        CHECK(diffCols(imgStill, imgWm, 0, 256) == 0u);
    }

    // 5. Shader hot reload resets WPO cutoff shaders cleanly and recompiles on demand with identical output.
    {
        std::string reloadErr;
        REQUIRE(r->ReloadShaders(&reloadErr));
        const auto imgAfterReload = render(gustA, 2000.f, false, false);
        CHECK(diffCols(imgCutoffA, imgAfterReload, 0, 256) == 0u);
        const auto imgVisAfterReload = render(gustA, 2000.f, true, true);
        CHECK(diffCols(imgVisCutA, imgVisAfterReload, 0, 256) == 0u);
    }

    // 6. SM5 Software Raster (depth+payload AND masked SW) with WPO cutoff on small distant trees:
    //    Route clusters through SW compute rasterizer (swClusters >= 2 opaque / >= 4 masked) and prove
    //    near SW trees sway while far SW trees stay 100% static.
    {
        SnanAsset swOpaqueTree;
        swOpaqueTree.materials = sc.assets[0].materials;
        // 24-segment vertical strip (50 verts, 48 tris -> SW area budget 192 px^2) so both near swaying and far static trees route to SW.
        constexpr int kSegs = 24;
        for (int s = 0; s <= kSegs; ++s) {
            const float z = 700.f * (float(s) / float(kSegs));
            for (int side = 0; side < 2; ++side) {
                SnanGpuVertex v{};
                v.pos[0] = side ? 36.f : -36.f;
                v.pos[1] = 0.f;
                v.pos[2] = z;
                v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
                v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
                v.colorRgba8 = 0xFFFFFFFFu;
                swOpaqueTree.vertices.push_back(v);
            }
        }
        for (int s = 0; s < kSegs; ++s) {
            const std::uint32_t i0 = static_cast<std::uint32_t>(s * 2);
            const std::uint32_t i1 = i0 + 1u;
            const std::uint32_t i2 = i0 + 2u;
            const std::uint32_t i3 = i0 + 3u;
            swOpaqueTree.packedTriangles.push_back(i0 | (i1 << 8) | (i3 << 16));
            swOpaqueTree.packedTriangles.push_back(i0 | (i3 << 8) | (i2 << 16));
        }
        SnanGpuGroup sg{};
        sg.center[2] = 350.f; sg.radius = 360.f; sg.error = FLT_MAX; sg.clusterCount = 1u;
        swOpaqueTree.groups.push_back(sg);
        SnanGpuCluster sc0{};
        sc0.center[2] = 350.f; sc0.radius = 360.f;
        sc0.aabbMin[0] = -36.f; sc0.aabbMin[1] = -1.f; sc0.aabbMin[2] = 0.f;
        sc0.aabbMax[0] =  36.f; sc0.aabbMax[1] =  1.f; sc0.aabbMax[2] = 700.f;
        sc0.refinedGroup = -1;
        sc0.packedCounts = PackClusterCounts(static_cast<std::uint16_t>(swOpaqueTree.vertices.size()),
                                             static_cast<std::uint16_t>(swOpaqueTree.packedTriangles.size()));
        sc0.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        sc0.packedCone = 0x7F000000u;
        swOpaqueTree.clusters.push_back(sc0);
        SnanSubmeshRecord ssub{};
        ssub.groupCount = 1u; ssub.clusterCount = 1u; ssub.levelCount = 1u;
        std::memcpy(ssub.aabbMin, sc0.aabbMin, sizeof(sc0.aabbMin));
        std::memcpy(ssub.aabbMax, sc0.aabbMax, sizeof(sc0.aabbMax));
        swOpaqueTree.submeshes.push_back(ssub);
        std::memcpy(swOpaqueTree.aabbMin, sc0.aabbMin, sizeof(sc0.aabbMin));
        std::memcpy(swOpaqueTree.aabbMax, sc0.aabbMax, sizeof(sc0.aabbMax));
        swOpaqueTree.boundingSphere[2] = 350.f; swOpaqueTree.boundingSphere[3] = 360.f;

        SnanAsset swMaskedTree = swOpaqueTree;
        swMaskedTree.materials[0].flags |= kMaterialFlagAlphaTest;
        swMaskedTree.materials[0].alphaThreshold = 0.25f;
        swMaskedTree.clusters[0].packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided | kClusterFlagAlphaTest);

        Scene swSc;
        swSc.assets.push_back(std::move(swOpaqueTree));
        swSc.assets.push_back(std::move(swMaskedTree));
        auto addSwTree = [&](std::uint32_t assetIdx, float x, float y) {
            SceneInstance inst{};
            inst.assetIndex = assetIdx;
            XMStoreFloat4x4(&inst.world, XMMatrixTranslation(x, y, 100.f));
            inst.treePlacement = true;
            swSc.instances.push_back(inst);
        };
        // Cutoff = 15500 (fade band [12400, 15500]):
        //   Left trees at dist <= 12238 (100% full sway, SW-rasterized), right trees at dist >= 16125 (0% static, SW-rasterized).
        addSwTree(0u, -2400.f, 12000.f);
        addSwTree(0u, +2000.f, 16000.f);
        addSwTree(1u, -1200.f, 12000.f);
        addSwTree(1u, +4000.f, 16000.f);

        REQUIRE(UploadScene(*r, swSc, &err));
        auto renderSw = [&](XMFLOAT4 wind, float disableDist, bool masked) {
            RenderSettings s;
            s.enableHiZ = false;
            s.enableBackfaceCone = false;
            s.softwareRaster = true;
            s.softwareRasterMasked = masked;
            s.forceSm5Raster = true;
            s.unifiedVisBuffer = false;
            s.treeWind = wind;
            s.treeSwayDisableDistance = disableDist;
            const auto st = RenderAndRead(*r, cam, s, 1);
            REQUIRE(st.valid);
            REQUIRE(st.OverflowFlags() == 0u);
            CHECK(st.raw[kStatSoftwareClusters] >= (masked ? 4u : 2u));
            std::vector<std::uint32_t> rgba;
            REQUIRE(r->ReadbackColorRgba8(rgba));
            return rgba;
        };
        const XMFLOAT4 swGust{ 1.f, 0.f, 180.f, 1.2f };
        for (bool masked : { false, true }) {
            const auto swStill = renderSw(stillWind, 0.f, masked);
            const auto swCut = renderSw(swGust, 15500.f, masked);
            CHECK(diffCols(swStill, swCut, 0, 128) > 2u);   // Near SW trees swayed
            CHECK(diffCols(swStill, swCut, 128, 256) == 0u); // Far SW trees 100% static
        }
    }
}

// Upscalers leave the game's targets at display size and draw the scene into their top-left corner. Whatever that
// view draws must be what targets of its own size would get, texel for texel, with nothing outside it.
TEST_CASE("A render-scale view inside display-size targets matches targets of its own size exactly", "[stage1][gpu][external][upscaling]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    auto* dev = device.Get();
    auto* ctx = context.Get();
    constexpr UINT w = 1280, h = 720;
    TempDir host("snan_upscaling");
    WriteTestHostShaders(host.path / "Common");
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC desc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA data{shared, 0, 0};
    ComPtr<ID3D11Buffer> sharedData;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&desc, &data, &sharedData)));

    constexpr float marker[]{.375f, .625f, .125f, .25f};
    struct Side {
        UINT w, h;
        D3D11NaniteRenderer r;
        SimTarget color, normal, motion, copy, hostDepth, sunMask, surface[7]; // and what else a G-buffer has
        SimTarget depth[2], copyDepth[2], postDepth[2]; // D24, then the D32 of a renderer with reversed depth
        ComPtr<ID3D11UnorderedAccessView> hostDepthUav;
        NativeLightingInputs native;
    };
    auto prepare = [&](Side& s) {
        RendererConfig cfg;
        cfg.width = s.w;
        cfg.height = s.h;
        cfg.reuseGrass = true;
        cfg.enableTimestamps = false; // reused grass splits its work by GPU time, which two renderers never share
        std::string error;
        REQUIRE(s.r.InitializeExternal(dev, ctx, cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
        AddGrassAndRocks(s.r);
        s.color = MakeColorTarget(dev, s.w, s.h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        s.copy = MakeColorTarget(dev, s.w, s.h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        s.normal = MakeColorTarget(dev, s.w, s.h, DXGI_FORMAT_R8G8B8A8_UNORM);
        s.sunMask = MakeColorTarget(dev, s.w, s.h, DXGI_FORMAT_R8G8B8A8_UNORM);
        s.motion = MakeColorTarget(dev, s.w, s.h, DXGI_FORMAT_R16G16_FLOAT);
        for (int i = 0; i < 2; ++i)
            for (auto* t : {&s.depth[i], &s.copyDepth[i], &s.postDepth[i]}) *t = MakeDepthTarget(dev, s.w, s.h, i != 0);
        const CD3D11_TEXTURE2D_DESC d(DXGI_FORMAT_R32_FLOAT, s.w, s.h, 1, 1, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &s.hostDepth.tex)));
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(s.hostDepth.tex.Get(), nullptr, &s.hostDepth.srv)));
        REQUIRE(SUCCEEDED(dev->CreateUnorderedAccessView(s.hostDepth.tex.Get(), nullptr, &s.hostDepthUav)));
        s.native.targets[0] = s.color.rtv.Get();
        for (int i = 0; i < 7; ++i) {
            s.surface[i] = MakeColorTarget(dev, s.w, s.h, DXGI_FORMAT_R16G16B16A16_FLOAT);
            s.native.targets[i + 1] = s.surface[i].rtv.Get();
        }
        s.native.constants[5] = sharedData;
        s.native.textures[17] = s.hostDepth.srv;
    };
    Side own{w, h}, display{1920, 1080};
    prepare(own);
    prepare(display);

    using Texels = std::vector<std::uint32_t>;
    struct Picture { std::vector<Texels> targets; GpuFrameStats clusters; std::pair<std::uint64_t, std::uint64_t> reused; };
    // Three frames of a turning, moving view, so occlusion and grass come from older frames.
    std::uint64_t frames = 0;
    auto draw = [&](Side& s, ExternalRenderParams p, float viewW, float viewH, bool reversed, float turn = 0) {
        p.mainFrameNumber = frames += 100; // reused grass starts over
        p.rtWidth = s.w;
        p.rtHeight = s.h;
        p.viewport = {0, 0, viewW, viewH, 0, 1};
        p.mainRTV = s.color.rtv.Get();
        p.mainCopyRTV = s.copy.rtv.Get();
        p.normalRTV = s.normal.rtv.Get();
        p.motionRTV = s.motion.rtv.Get();
        p.skyrimDSV = s.depth[reversed].dsv.Get();
        p.skyrimDepthSRV = s.depth[reversed].srv.Get();
        p.mainCopyDSV = s.copyDepth[reversed].dsv.Get();
        p.postZCopyDSV = s.postDepth[reversed].dsv.Get();
        if (p.nativeLighting) p.nativeLighting = &s.native;
        s.r.InvalidateExternalHistory();
        const auto before = s.r.ReuseCounts();
        const float farDepth = reversed ? 0.f : 1.f;
        for (int frame = 0; frame < 3; ++frame) {
            const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(turn + .01f * frame, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
            const auto proj = XMMatrixPerspectiveFovRH(.5f, float(w) / h, reversed ? 353840.f : 15.f, reversed ? 15.f : 353840.f);
            p.prevViewProj = p.prevViewProjUnjittered = frame ? p.viewProj : Store(view * proj);
            p.prevPosAdjust = p.posAdjust;
            p.cameraWorldPos = p.posAdjust = {12.f * frame, 20.f * frame, 0.f};
            if (!frame) p.prevPosAdjust = p.posAdjust;
            p.view = Store(view);
            p.viewProj = p.viewProjUnjittered = Store(view * proj);
            p.projY = XMVectorGetY(proj.r[1]);
            ++p.mainFrameNumber;
            for (auto* t : {&s.color, &s.copy, &s.normal, &s.motion}) ctx->ClearRenderTargetView(t->rtv.Get(), marker);
            for (auto& t : s.surface) ctx->ClearRenderTargetView(t.rtv.Get(), marker);
            for (auto* t : {&s.depth[reversed], &s.copyDepth[reversed], &s.postDepth[reversed]})
                ctx->ClearDepthStencilView(t->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, farDepth, 7);
            const float farHost[4]{farDepth, farDepth, farDepth, farDepth};
            ctx->ClearUnorderedAccessViewFloat(s.hostDepthUav.Get(), farHost);
            REQUIRE(s.r.RenderIntoExternalTargets(p));
            REQUIRE(s.r.NativeLightingResolved() == bool(p.nativeLighting));
        }
        Picture out;
        const float white[]{1, 1, 1, 1};
        ctx->ClearRenderTargetView(s.sunMask.rtv.Get(), white);
        if (p.groundShadows) {
            NativeSunView sun;
            sun.target = s.sunMask.rtv.Get();
            sun.depth = p.skyrimDepthSRV;
            sun.viewport = p.viewport;
            sun.viewProj = p.viewProj;
            sun.eye = p.cameraWorldPos;
            sun.nativeRange = 8000.f;
            REQUIRE(s.r.ShadeNativeSun(sun));
        }
        for (auto* t : {&s.color, &s.copy, &s.normal, &s.motion, &s.hostDepth, &s.sunMask, &s.depth[reversed],
                        &s.copyDepth[reversed], &s.postDepth[reversed]})
            out.targets.push_back(ReadTexels32(dev, ctx, t->tex.Get()));
        if (p.nativeLighting) for (auto& t : s.surface) out.targets.push_back(ReadTexels32(dev, ctx, t.tex.Get()));
        out.clusters = s.r.ReadbackLastFrameStats();
        const auto after = s.r.ReuseCounts();
        out.reused = {after.first - before.first, after.second - before.second};
        return out;
    };
    // Inside: the same texels. Outside: still what the last texel of the target held before.
    auto compare = [&](const Picture& a, const Picture& b) {
        REQUIRE(a.targets.size() == b.targets.size());
        for (std::size_t t = 0; t < a.targets.size(); ++t) {
            CAPTURE(t);
            const auto& x = a.targets[t];
            const auto& y = b.targets[t];
            const std::size_t words = x.size() / (std::size_t(own.w) * own.h);
            std::size_t wrong{}, spilled{};
            for (UINT row = 0; row < display.h; ++row)
                for (UINT col = 0; col < display.w; ++col) {
                    const auto* value = y.data() + (std::size_t(row) * display.w + col) * words;
                    if (row < h && col < w)
                        wrong += !std::equal(value, value + words, x.data() + (std::size_t(row) * w + col) * words);
                    else
                        spilled += !std::equal(value, value + words, y.data() + y.size() - words);
                }
            CHECK(wrong == 0);
            CHECK(spilled == 0);
        }
        CHECK(std::ranges::equal(a.clusters.raw, b.clusters.raw));
        CHECK((a.reused == b.reused));
    };
    // What a size stored as a ratio of the display and multiplied back can come to.
    const float over = std::nextafter(float(w), 2000.f), under = std::nextafter(float(h), 0.f);

    ExternalRenderParams base;
    base.sunDir = {.5f, -.6f, .62f};
    base.skyAmbient = base.groundAmbient = {.3f, .35f, .4f};
    base.repairWaterHorizon = true;
    base.sceneDepthHiZ = true;
    for (const std::string_view mode : {"forward", "reversed", "software", "scaled", "native"}) {
        CAPTURE(mode);
        auto p = base;
        const bool reversed = mode != "forward";
        p.reuseGrass = mode == "forward"; // later modes must not depend on how this one went
        p.softwareRaster = mode == "software";
        if (mode == "scaled") p.distantRenderScale = .67f;
        if (mode == "reversed") {
            p.distantSunShadows = p.groundShadows = true;
            p.screenShadow = p.screenOcclusion = .8f;
            p.skyCover = .5f;
        }
        if (mode == "native") {
            for (auto* s : {&own, &display}) {
                std::string error;
                const bool loaded = s->r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
                INFO(error);
                REQUIRE(loaded);
            }
            p.nativeLighting = &own.native;
        }
        const auto expected = draw(own, p, float(w), float(h), reversed);
        REQUIRE(expected.clusters.valid);
        REQUIRE(expected.clusters.VisibleTriangles() > 0);
        REQUIRE(expected.reused.first == (p.reuseGrass ? 3u : 0u));
        const auto changed = [&](const Texels& t) { return std::ranges::count_if(t, [&](auto v) { return v != t[0]; }); };
        REQUIRE(changed(expected.targets[0]) > 100000);
        if (mode == "native") REQUIRE(changed(expected.targets[4]) > 100000);
        if (p.groundShadows) REQUIRE(changed(expected.targets[5]) > 1000);
        {
            INFO("whole pixels");
            compare(expected, draw(display, p, float(w), float(h), reversed));
        }
        INFO("one float step off");
        compare(draw(own, p, float(w), float(h), reversed), draw(display, p, over, under, reversed));
    }

    // Really fractional. The rasterizer leaves out the part of a pixel at the end, and so must everything else. The
    // host's copy of the depth follows every surface drawn, up to the last column. Turned until a rock stands there.
    auto p = base;
    p.nativeLighting = &own.native;
    const auto partial = draw(display, p, 1272.6f, 712.6f, true, -.47f);
    std::size_t surfaces{}, edge{}, beyond{}, stale{};
    for (UINT row = 0; row < display.h; ++row)
        for (UINT col = 0; col < display.w; ++col) {
            const auto i = std::size_t(row) * display.w + col;
            const auto z = partial.targets[6][i * 2]; // depth, then stencil
            if (z == 0) continue;
            ++surfaces;
            edge += col == 1271;
            beyond += col >= 1272 || row >= 712;
            stale += partial.targets[4][i] != z;
        }
    CHECK(surfaces > 100000);
    CHECK(edge > 50);
    CHECK(beyond == 0);
    CHECK(stale == 0);
    for (auto* s : {&own, &display})
        for (const auto& message : s->r.DrainDebugMessages()) FAIL_CHECK(message);
}

// Skyrim VR draws one call per eye into a side-by-side target. Each half must match a target for that eye alone.
TEST_CASE("Each eye of a side-by-side target matches a target of its own", "[stage1][gpu][external][stereo]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    auto* dev = device.Get();
    auto* ctx = context.Get();
    constexpr UINT w = 610, h = 640; // an eye of 610 pixels ends inside a thread group
    TempDir host("snan_stereo");
    WriteTestHostShaders(host.path / "Common");
    WriteStereoHost(host.path / "Common");
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC desc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA data{shared, 0, 0};
    ComPtr<ID3D11Buffer> sharedData;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&desc, &data, &sharedData)));

    struct Side {
        UINT w;
        D3D11NaniteRenderer r;
        SimTarget color, hostDepth, surface[7], depth;
        ComPtr<ID3D11UnorderedAccessView> hostDepthUav;
        NativeLightingInputs native;
        ExternalRenderParams last[2];
    };
    Side own{w}, both{2 * w};
    for (auto* s : {&own, &both}) {
        RendererConfig cfg;
        cfg.width = s->w;
        cfg.height = h;
        cfg.enableTimestamps = false;
        std::string error;
        REQUIRE(s->r.InitializeExternal(dev, ctx, cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
        AddGrassAndRocks(s->r);
        const bool loaded = s->r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error, false, true);
        INFO(error);
        REQUIRE(loaded);
        s->color = MakeColorTarget(dev, s->w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        s->depth = MakeDepthTarget(dev, s->w, h, true);
        const CD3D11_TEXTURE2D_DESC d(DXGI_FORMAT_R32_FLOAT, s->w, h, 1, 1, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &s->hostDepth.tex)));
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(s->hostDepth.tex.Get(), nullptr, &s->hostDepth.srv)));
        REQUIRE(SUCCEEDED(dev->CreateUnorderedAccessView(s->hostDepth.tex.Get(), nullptr, &s->hostDepthUav)));
        s->native.targets[0] = s->color.rtv.Get();
        for (int i = 0; i < 7; ++i) {
            s->surface[i] = MakeColorTarget(dev, s->w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
            s->native.targets[i + 1] = s->surface[i].rtv.Get();
        }
        s->native.constants[5] = sharedData;
        s->native.textures[17] = s->hostDepth.srv;
    }
    const auto clear = [&](Side& s) {
        constexpr float marker[]{.375f, .625f, .125f, .25f};
        ctx->ClearRenderTargetView(s.color.rtv.Get(), marker);
        for (auto& t : s.surface) ctx->ClearRenderTargetView(t.rtv.Get(), marker);
        ctx->ClearDepthStencilView(s.depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 0.f, 7);
        ctx->ClearUnorderedAccessViewFloat(s.hostDepthUav.Get(), marker);
    };
    enum class Mode { Rocks, Software, Grass };
    float spread = .1f;
    const auto draw = [&](Side& s, unsigned eye, Mode mode) {
        ExternalRenderParams p;
        p.sunDir = {.5f, -.6f, .62f};
        p.skyAmbient = p.groundAmbient = {.3f, .35f, .4f};
        p.enableHiZ = p.enableGrass = mode == Mode::Grass;
        p.softwareRaster = mode == Mode::Software;
        p.eyeIndex = eye;
        p.rtWidth = s.w;
        p.rtHeight = h;
        p.viewport = {s.w > w ? float(eye * w) : 0.f, 0, float(w), float(h), 0, 1};
        p.mainRTV = s.color.rtv.Get();
        p.skyrimDSV = s.depth.dsv.Get();
        p.skyrimDepthSRV = s.depth.srv.Get();
        p.nativeLighting = &s.native;
        const float lean = eye ? spread : -spread;
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
        const auto proj = XMMatrixPerspectiveOffCenterRH((-.25f + lean) * 353840.f, (.25f + lean) * 353840.f, -.26f * 353840.f,
                                                         .26f * 353840.f, 353840.f, 15.f);
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {eye ? 60.f : -60.f, 0.f, 0.f};
        p.view = Store(view);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.projY = XMVectorGetY(proj.r[1]);
        REQUIRE(s.r.RenderIntoExternalTargets(p));
        REQUIRE(s.r.NativeLightingResolved());
        s.last[eye] = p;
    };
    using Texels = std::vector<std::uint32_t>;
    const auto read = [&](Side& s) {
        std::vector<Texels> out;
        for (auto* t : {&s.color, &s.depth, &s.hostDepth}) out.push_back(ReadTexels32(dev, ctx, t->tex.Get()));
        for (auto& t : s.surface) out.push_back(ReadTexels32(dev, ctx, t.tex.Get()));
        return out;
    };
    const auto half = [&](const Texels& image, unsigned eye) {
        const std::size_t row = image.size() / (2 * h);
        Texels out;
        for (UINT y = 0; y < h; ++y) out.append_range(std::span(image).subspan((2 * y + eye) * row, row));
        return out;
    };
    // Interpolation at a larger x rounds differently. Anything beyond that is another surface.
    const auto differs = [&](const Texels& a, const Texels& b, bool depth) {
        const std::size_t words = a.size() / (std::size_t(w) * h);
        std::size_t count{};
        for (std::size_t i = 0; i < std::size_t(w) * h; ++i) {
            float error{};
            if (depth) {
                const float x = std::bit_cast<float>(a[i * words]), y = std::bit_cast<float>(b[i * words]);
                if (x != y) error = std::abs(x - y) / std::max(std::abs(x), std::abs(y)) * 20.f;
            } else {
                for (int channel = 0; channel < 4; ++channel) error = std::max(error, std::abs(HalfAt(a, i, channel) - HalfAt(b, i, channel)));
            }
            count += !(error < .002f);
        }
        return count;
    };
    for (const auto mode : {Mode::Rocks, Mode::Software, Mode::Grass}) {
        CAPTURE(int(mode));
        const int frames = mode == Mode::Grass ? 2 : 1; // the second one culls with the depth of the first
        std::vector<Texels> alone[2];
        for (unsigned eye = 0; eye < 2; ++eye) {
            for (int i = 0; i < frames; ++i) {
                clear(own);
                draw(own, eye, mode);
            }
            alone[eye] = read(own);
        }
        std::vector<Texels> cleared, first;
        for (int i = 0; i < frames; ++i) {
            clear(both);
            cleared = read(both);
            draw(both, 0, mode);
            first = read(both);
            draw(both, 1, mode);
        }
        const auto image = read(both);
        for (std::size_t t = 0; t < image.size(); ++t) {
            CAPTURE(t);
            CHECK(half(first[t], 1) == half(cleared[t], 1));
            CHECK(half(image[t], 0) == half(first[t], 0));
            for (unsigned eye = 0; eye < 2; ++eye) CHECK(differs(half(image[t], eye), alone[eye][t], t == 1 || t == 2) < 200);
        }
        for (unsigned eye = 0; eye < 2; ++eye) {
            CAPTURE(eye);
            const auto depth = half(image[1], eye), motion = half(image[3], eye);
            std::size_t drawn{}, wrong{};
            for (std::size_t i = 0; i < std::size_t(w) * h; ++i) {
                if (!depth[i * 2]) continue;
                ++drawn;
                wrong += HalfAt(motion, i, 0) != 1.f + eye || HalfAt(motion, i, 1) != 20.f * (1 + eye);
            }
            CHECK(drawn > 20000);
            CHECK(wrong == 0);
        }
        // The eyes look from two cells and share one grass window.
        if (mode == Mode::Grass) CHECK(both.r.GrassInfo().windowUpdates == 1);
    }

    // Small cards along the outline of the rocks, half of them behind. Depth from the wrong half hides the wrong cards.
    spread = .05f;
    snan::world::FxCatalog fx;
    fx.worldspaceFormId = 0x3Cu;
    fx.textureSize = 4u;
    fx.textures.emplace_back().rgba.assign(4u * 4u * 4u, 255u);
    fx.materials.emplace_back().flags = snan::world::kFxFlagDoubleSided;
    fx.materials.back().sourceSlice = 1u;
    constexpr float size = 60.f;
    for (const auto [x, z] : {std::pair{-size, -size}, {size, -size}, {size, size}, {-size, size}})
        fx.vertices.push_back({{x, 0.f, z}, {0.f, -1.f, 0.f}, {.5f, .5f}, 0xFFFFFFFFu});
    fx.indices = {0u, 1u, 2u, 0u, 2u, 3u};
    fx.indices.resize(3u * 512u, 0u); // only heavy meshes are tested against the depth
    fx.submeshes.push_back({0u, 0u, 4u, 0u, std::uint32_t(fx.indices.size()), {}, {-size, -1.f, -size}, {size, 1.f, size}});
    fx.assets.push_back({0u, std::uint32_t(snan::world::DistantFxKind::Waterfall), 0u, 1u, {}, size * 1.5f});
    for (int i = 0; i < 120; ++i)
        fx.instances.push_back({0x100u + i, 0u, {-9000.f + 1200.f * (i % 15) + 80.f * (i / 15), i & 1 ? 26000.f : 15000.f, i < 60 ? -3400.f + 500.f * (i / 15) : -100.f + 500.f * (i / 15)},
                                {}, 1.f, 2, 3, 0u, 0u});
    std::string error;
    for (auto* s : {&own, &both}) REQUIRE(s->r.UploadFxCatalog(&fx, nullptr, &error));
    const auto overlays = [&](Side& s, unsigned eye, bool cull) {
        auto later = s.last[eye];
        if (!cull) later.skyrimDepthSRV = nullptr;
        later.viewport.Height -= 1.f; // the viewport of the surfaces counts
        REQUIRE(s.r.RenderOverlays(later));
        CHECK(s.r.FxDrawnInstancesLastFrame() > 60);
        CHECK_FALSE(s.r.RenderOverlays(later));
    };
    Texels expected[2];
    for (unsigned eye = 0; eye < 2; ++eye) {
        clear(own);
        draw(own, eye, Mode::Rocks);
        const auto bare = ReadTexels32(dev, ctx, own.color.tex.Get());
        overlays(own, eye, false);
        expected[eye] = ReadTexels32(dev, ctx, own.color.tex.Get());
        CHECK(differs(expected[eye], bare, false) > 2000);
    }
    for (const bool cull : {false, true}) {
        CAPTURE(cull);
        clear(both);
        for (unsigned eye = 0; eye < 2; ++eye) draw(both, eye, Mode::Rocks);
        for (unsigned eye = 0; eye < 2; ++eye) overlays(both, eye, cull);
        const auto after = ReadTexels32(dev, ctx, both.color.tex.Get());
        for (unsigned eye = 0; eye < 2; ++eye) CHECK(differs(half(after, eye), expected[eye], false) <= 40);
    }
    for (auto* s : {&own, &both})
        for (const auto& message : s->r.DrainDebugMessages()) FAIL_CHECK(message);
}

// Culling may never change a pixel, and each eye must do exactly the work it would do as the only camera.
TEST_CASE("Each eye remembers what it saw while the head moves", "[stage1][gpu][external][stereo][hiz]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    auto* dev = device.Get();
    auto* ctx = context.Get();
    constexpr UINT w = 305, h = 240; // odd, so the last column of each eye folds into the texel before it
    const auto scene = BuildOcclusionWallScene();
    struct Side {
        D3D11NaniteRenderer r;
        SimTarget color, normal, motion, depth;
    };
    // The wall stands in the renderer's own scene, or only in the depth that the game drew before.
    const bool gameWall = GENERATE(false, true);
    CAPTURE(gameWall);
    Side culled, full, alone[2];
    D3D11NaniteRenderer game;
    const auto start = [&](D3D11NaniteRenderer& r) {
        RendererConfig cfg;
        cfg.width = 2 * w;
        cfg.height = h;
        cfg.enableTimestamps = false;
        std::string error;
        REQUIRE(r.InitializeExternal(dev, ctx, cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
        REQUIRE(UploadScene(r, scene, &error));
    };
    for (auto* s : {&culled, &full, &alone[0], &alone[1]}) {
        start(s->r);
        s->color = MakeColorTarget(dev, 2 * w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        s->normal = MakeColorTarget(dev, 2 * w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        s->motion = MakeColorTarget(dev, 2 * w, h, DXGI_FORMAT_R16G16_FLOAT);
        s->depth = MakeDepthTarget(dev, 2 * w, h, true);
        if (gameWall) s->r.SetCellVisible(scene.occluderCell, false);
    }
    if (gameWall) {
        start(game);
        game.SetCellVisible(scene.occludedFieldCell, false);
        game.SetCellVisible(scene.rearFieldCell, false);
    }

    struct Head { float x, y, z, yaw; }; // degrees, clockwise from +Y
    const auto params = [&](Side& s, const Head& head, unsigned eye, bool hiz) {
        ExternalRenderParams p;
        p.sunDir = {.5f, -.6f, .62f};
        p.skyAmbient = p.groundAmbient = {.3f, .35f, .4f};
        p.enableHiZ = hiz;
        p.sceneDepthHiZ = hiz && gameWall;
        p.enableGrass = false;
        p.eyeIndex = eye;
        p.rtWidth = 2 * w;
        p.rtHeight = h;
        p.viewport = {float(eye * w), 0, float(w), float(h), 0, 1};
        p.mainRTV = s.color.rtv.Get();
        p.normalRTV = s.normal.rtv.Get();
        p.motionRTV = s.motion.rtv.Get();
        p.skyrimDSV = s.depth.dsv.Get();
        p.skyrimDepthSRV = s.depth.srv.Get();
        const float yaw = XMConvertToRadians(head.yaw), side = eye ? 30.f : -30.f, lean = eye ? .25f : -.25f;
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(std::sin(yaw), std::cos(yaw), 0, 0), XMVectorSet(0, 0, 1, 0));
        const auto proj = XMMatrixPerspectiveOffCenterRH((-1.f + lean) * 353840.f, (1.f + lean) * 353840.f, -.8f * 353840.f,
                                                         .8f * 353840.f, 353840.f, 15.f);
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {head.x + side * std::cos(yaw), head.y - side * std::sin(yaw), head.z};
        p.view = Store(view);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.projY = XMVectorGetY(proj.r[1]);
        return p;
    };
    // Draws the given eyes as calls for one camera at the corner if they are alone.
    const auto draw = [&](Side& s, const Head& head, bool hiz, std::initializer_list<unsigned> eyes) {
        constexpr float marker[]{.375f, .625f, .125f, .25f};
        for (auto* t : {&s.color, &s.normal, &s.motion}) ctx->ClearRenderTargetView(t->rtv.Get(), marker);
        ctx->ClearDepthStencilView(s.depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 0.f, 7);
        std::array<GpuFrameStats, 2> stats{};
        for (auto* r : {&game, &s.r}) {
            if (r == &game && !gameWall) continue;
            for (const auto eye : eyes) {
                auto p = params(s, head, eye, hiz && r != &game);
                if (eyes.size() == 1) p.viewport.TopLeftX = 0, p.eyeIndex = 0;
                REQUIRE(r->RenderIntoExternalTargets(p));
                if (r == &game) continue;
                stats[eye] = r->ReadbackLastFrameStats();
                REQUIRE((stats[eye].valid && !stats[eye].OverflowFlags()));
            }
        }
        return stats;
    };
    std::uint32_t rescued{};
    const auto step = [&](const Head& head) {
        CAPTURE(head.x, head.y, head.z, head.yaw);
        const auto a = draw(culled, head, true, {0, 1}), b = draw(full, head, false, {0, 1});
        for (unsigned eye = 0; eye < 2; ++eye) {
            CAPTURE(eye);
            const auto single = draw(alone[eye], head, true, {eye})[eye];
            CHECK(a[eye].DrawnClusters() == single.DrawnClusters());
            CHECK(a[eye].HiZCulledInstances() == single.HiZCulledInstances());
            CHECK(a[eye].Phase2RescuedClusters() == single.Phase2RescuedClusters());
            rescued += a[eye].Phase2RescuedClusters();
        }
        for (const auto target : {&Side::color, &Side::depth}) {
            const auto x = ReadTexels32(dev, ctx, (culled.*target).tex.Get()), y = ReadTexels32(dev, ctx, (full.*target).tex.Get());
            const std::size_t words = x.size() / (std::size_t(2 * w) * h);
            std::size_t wrong{};
            for (std::size_t i = 0; i < x.size(); i += words) wrong += !std::equal(&x[i], &x[i] + words, &y[i]);
            // Triangles at the same depth may resolve in another order.
            CHECK(wrong <= std::size_t(w) * h / 2000);
        }
        return std::pair{a, b};
    };
    const Head front{0, 0, 200, 0};
    for (int i = 0; i < 2; ++i) step(front);
    const auto [a, b] = step(front);
    for (unsigned eye = 0; eye < 2; ++eye) {
        CAPTURE(eye);
        CHECK(a[eye].HiZCulledInstances() > 300u);
        CHECK(a[eye].DrawnClusters() * 2u < b[eye].DrawnClusters());
    }
    for (int i = 1; i <= 6; ++i) step({60.f * i, 25.f * i, 200, 0});
    for (int i = 1; i <= 8; ++i) step({360, 150, 200, 4.f * i});
    for (int i = 1; i <= 6; ++i) step({360, 150, 200, i % 2 ? 5.f : 32.f});
    for (const Head& head : {Head{360, 150, 200, 212}, {9000, 30000, 200, 200}, {0, 1500, 9000, 10}, front}) step(head);
    CHECK(rescued > 0u);
    for (auto* r : {&culled.r, &full.r}) for (const auto& message : r->DrainDebugMessages()) FAIL_CHECK(message);
}

TEST_CASE("Grass drawn after the native pass keeps the view that pass was drawn with", "[stage1][gpu][external][upscaling]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    constexpr UINT w = 1280, h = 626, displayW = 1920, displayH = 1080; // 626 rows: DLSS Balanced
    RendererConfig cfg;
    cfg.width = displayW;
    cfg.height = displayH;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
    AddGrassAndRocks(r);
    // A prebuilt resolve without its grass half leaves the grass for the later stage. It draws nothing itself.
    TempDir dir("snan_overlay");
    const auto host = dir.path / "host";
    std::filesystem::create_directory(host);
    std::ofstream(host / "Any.hlsl", std::ios::binary) << "x";
    const char* source = "float4 main() : SV_Target { discard; return 0; }";
    ComPtr<ID3DBlob> code;
    REQUIRE(SUCCEEDED(D3DCompile(source, std::strlen(source), nullptr, nullptr, nullptr, "main", "ps_5_0", 0, 0, &code, nullptr)));
    std::ofstream(dir.path / "NativeLighting.cso", std::ios::binary)
        .write(static_cast<const char*>(code->GetBufferPointer()), std::streamsize(code->GetBufferSize()));
    std::ofstream(dir.path / "NativeLighting.txt") << std::format("{:016x} Any.hlsl\n", (14695981039346656037ull ^ 'x') * 1099511628211ull);
    const bool loaded = r.LoadNativeLighting(dir.path, host, &error);
    INFO(error);
    REQUIRE(loaded);

    const auto color = MakeColorTarget(device.Get(), displayW, displayH, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto depth = MakeDepthTarget(device.Get(), displayW, displayH);
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    ExternalRenderParams p;
    p.rtWidth = displayW;
    p.rtHeight = displayH;
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0,1,0,0), XMVectorSet(0,0,1,0));
    const auto proj = XMMatrixPerspectiveFovRH(.5f, float(w) / h, 15.f, 353840.f);
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.nativeLighting = &native;
    auto draw = [&](float laterHeight) {
        const float clear[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), clear);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        p.viewport = {0, 0, float(w), float(h), 0, 1};
        REQUIRE(r.RenderIntoExternalTargets(p));
        auto later = p;
        later.viewport.Height = laterHeight;
        REQUIRE(r.RenderOverlays(later));
        return std::pair{ReadTexels32(device.Get(), context.Get(), color.tex.Get()), ReadTexels32(device.Get(), context.Get(), depth.tex.Get())};
    };
    const auto expected = draw(float(h));
    REQUIRE(std::ranges::count_if(expected.first, [](auto v) { return v != 0; }) > 1000);
    // 1080 * float(626.0 / 1080) is 625.99994, so its floor is a row short.
    CHECK(draw(float(h - 1)) == expected);
    for (const auto& message : r.DrainDebugMessages()) FAIL_CHECK(message);
}

namespace
{
    // Exercise the same shader and buffer setup as the plugin. InitializeExternal
    // borrows this WARP device and cannot select a hardware adapter.
    std::unique_ptr<D3D11NaniteRenderer> MakeSoftwareRenderer()
    {
        Microsoft::WRL::ComPtr<ID3D11Device> device;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
        REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                            D3D11_SDK_VERSION, &device, nullptr, &context)));
        auto renderer = std::make_unique<D3D11NaniteRenderer>();
        RendererConfig config;
        config.width = config.height = 64;
        std::string error;
        const auto shaders = std::filesystem::path(PROJECT_ROOT) / "src/viewer/Shaders";
        const bool initialized = renderer->InitializeExternal(device.Get(), context.Get(), config, shaders, &error);
        INFO(error);
        REQUIRE(initialized);
        return renderer;
    }
}

TEST_CASE("Draw and resolve shaders initialize on a software device", "[stage1][warp][shaders]")
{
    auto renderer = MakeSoftwareRenderer();
    CHECK(renderer->Device() != nullptr);
    CHECK_FALSE(renderer->NativeLightingLoaded());
}

TEST_CASE("Compile the installed Community Shaders resolve for both eyes", "[.][community-lighting][stereo]")
{
    wchar_t host[32768]{};
    const auto n = GetEnvironmentVariableW(L"SNAN_TEST_HOST_SHADERS", host, 32768);
    REQUIRE((n > 0 && n < 32768));
    namespace fs = std::filesystem;
    std::ifstream frameFile(fs::path(host) / "Common/FrameBuffer.hlsli");
    if (!std::string{std::istreambuf_iterator<char>(frameFile), {}}.contains("CameraView[2]")) SKIP("This host has no Skyrim VR layout");
    const auto shaders = fs::path(PROJECT_ROOT) / "src/viewer/Shaders";
    TempDir dir("snan_community_vr");
    const auto plugin = dir.path / "SkyrimNanite";
    fs::create_directories(plugin / "Shaders");
    fs::copy_file(shaders / "NativeSurface.hlsli", plugin / "Shaders/NativeSurface.hlsli");
    std::ofstream(plugin / "Shaders/CommunityLighting.hlsl") << "#if !defined(VR) || !defined(SNAN_EYE_ARRAY)\n#error Expected two eyes\n#endif\n"
        << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
    auto renderer = MakeRenderer(64, 64);
    std::string error;
    const bool loaded = renderer->LoadNativeLighting(plugin, host, &error, false, true);
    INFO(error);
    CHECK(loaded);
}

TEST_CASE("Compile the installed Community Shaders resolve", "[.][community-lighting]")
{
    // Optional integration check. Point at a read-only installed Shaders directory.
    wchar_t host[32768]{};
    const auto n = GetEnvironmentVariableW(L"SNAN_TEST_HOST_SHADERS", host, 32768);
    REQUIRE((n > 0 && n < 32768));
    namespace fs = std::filesystem;
    const auto shaders = fs::path(PROJECT_ROOT) / "src/viewer/Shaders";
    struct Workspace
    {
        fs::path path = fs::temp_directory_path() / ("snan_community_" + std::to_string(GetCurrentProcessId()));
        Workspace()
        {
            if (!fs::create_directory(path)) throw std::runtime_error("Shader test workspace already exists");
        }
        ~Workspace()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } dir;
    const auto plugin = dir.path / "SkyrimNanite";
    const auto settings = dir.path / "CommunityShaders/SettingsUser.json";
    fs::create_directories(settings.parent_path());
    fs::create_directories(plugin / "Shaders");
    fs::copy_file(shaders / "NativeSurface.hlsli", plugin / "Shaders/NativeSurface.hlsli");

    auto renderer = MakeSoftwareRenderer();
    std::string error;
    std::ifstream shared(fs::path(host) / "Common/SharedData.hlsli");
    const std::string layout{std::istreambuf_iterator<char>(shared), {}};
    const bool lodSliders = layout.contains("float LODObjectBrightness;") && layout.contains("float LODObjectGamma;") &&
                            fs::exists(fs::path(host) / "Features/LODBlending.ini");
    std::ifstream snowFile(fs::path(host) / "SnowCover/SnowCover.hlsli");
    const std::string snowApi = snowFile ? std::string{std::istreambuf_iterator<char>(snowFile), {}} : std::string{};
    const bool hasSnowCover = layout.contains("SnowCoverSettings snowCoverSettings") &&
                              snowApi.contains("ApplySnowBase(") && snowApi.contains("ApplySnowFoliage(");
    CAPTURE(lodSliders, hasSnowCover);
    // Open Shaders decides on linear lighting in its own Color.hlsli. No Community or Bottled Shaders may look like it.
    std::ifstream colorFile(fs::path(host) / "Common/Color.hlsli");
    const bool dynamicLinear = std::string{std::istreambuf_iterator<char>(colorFile), {}}.contains("float3 DiffuseToWorking(");
    WARN((dynamicLinear ? "Runtime linear lighting (Open Shaders): " : "Community Shaders color API: ") << fs::path(host).string());
    auto check = [&](const char* config, std::string contract) {
        INFO(config);
        contract += std::format("\n#if {}defined(SNAN_DYNAMIC_LL)\n#error Wrong kind of linear lighting\n#endif", dynamicLinear ? "!" : "");
        contract += std::format("\n#if {}defined(SNAN_LOD_OBJECT)\n#error Expected the host's LOD brightness only where it is active\n#endif",
                                lodSliders && !std::string_view(config).contains("\"LODBlending\":true") ? "!" : "");
        const bool expectSnow = hasSnowCover && !std::string_view(config).contains("\"SnowCover\":true");
        contract += std::format("\n#if {}defined(SNAN_SNOW_COVER)\n#error Expected SnowCover only where installed and enabled\n#endif",
                                expectSnow ? "!" : "");
        std::ofstream(settings) << config;
        // Assert the permutation too. An ignored user setting could otherwise
        // compile the exact same shader twice and still pass both checks.
        std::ofstream(plugin / "Shaders/CommunityLighting.hlsl") << contract << '\n'
            << std::ifstream(shaders / "CommunityLighting.hlsl").rdbuf();
        std::string warnings;
        UINT mipBiasIndex = 36 * 4 + 3;
        bool snowCompiled = false;
        const auto compiled = CompileCommunityLighting(plugin, host, mipBiasIndex, &error, &warnings, &snowCompiled);
        INFO(error);
        INFO(warnings);
        REQUIRE(compiled.has_value());
        CHECK(snowCompiled == expectSnow);
        CHECK(warnings.empty());
        const bool loaded = renderer->LoadNativeLighting(plugin, host, &error);
        INFO(error);
        REQUIRE(loaded);
        CHECK(renderer->NativeLightingLoaded());
        CHECK(renderer->NativeSnowCoverCompiled() == expectSnow);
    };
    // 1.x reads its LL switch at runtime. 2.x also has compile-time permutations.
    if (dynamicLinear) {
        for (const auto* config : {R"({"General":{"Post Processing Mode":"PostProcessing"}})", R"({"Linear Lighting":{"enableACEScg":1}})",
                                   R"({"Disable at Boot":{"LinearLighting":true}})",
                                   R"({"Disable at Boot":{"PostProcessing":true,"PhysicalSky":true,"ExponentialHeightFog":true,"GrassLighting":true,"Effects11":true}})"})
            check(config, R"(
#if defined(ENABLE_LL) || defined(ENABLE_ACESCG)
#error The host defines these itself
#endif)");
    } else if (fs::exists(fs::path(host) / "Common/ColorManagement.hlsli")) {
        check(R"({"General":{"Post Processing Mode":"PostProcessing"}})", R"(
#if !defined(ENABLE_LL) || defined(ENABLE_ACESCG)
#error Expected linear sRGB
#endif)");
        check(R"({"Disable at Boot":{"LinearLighting":true}})", R"(
#if defined(ENABLE_LL) || defined(ENABLE_ACESCG)
#error Expected gamma lighting
#endif)");
        // Early Bottled 2.0.1 also ships Effects11.ini, but lacks the fallback
        // tonemap owner needed by the runtime-selectable pipeline.
        if (fs::exists(fs::path(host) / "Features/Effects11.ini") && layout.contains("TonemapOwnerPostProcessingFallback")) {
            check(R"({"Linear Lighting":{"enableACEScg":1}})", R"(
#if !defined(SNAN_TONEMAP_OWNER) || !defined(ENABLE_ACESCG) || !defined(EFFECTS11) || !defined(GRASS_LIGHTING)
#error Expected selectable pipeline with wide gamut
#endif)");
            check(R"({"Disable at Boot":{"PostProcessing":true,"PhysicalSky":true,"ExponentialHeightFog":true,
                                         "GrassLighting":true,"Effects11":true}})", R"(
#if defined(ENABLE_LL) || defined(PHYSICAL_SKY) || defined(EXP_HEIGHT_FOG) || defined(GRASS_LIGHTING) || defined(EFFECTS11)
#error Disabled host features must not be compiled
#endif)");
        } else if (!layout.contains("TonemapOwnerPostProcessingFallback")) {
            check(R"({"Disable at Boot":{"LinearLighting":true,"PhysicalSky":true,"ExponentialHeightFog":true}})", R"(
#if !defined(SNAN_COLOR_MANAGEMENT) || defined(SNAN_TONEMAP_OWNER) || defined(ENABLE_LL) || defined(PHYSICAL_SKY) || defined(EXP_HEIGHT_FOG)
#error Expected early 2.x color management without runtime tonemap selection or disabled features
#endif)");
        }
    } else {
        check("{}", R"(
#if !defined(SNAN_LEGACY_GRASS_TINT) || defined(GRASS_LIGHTING) || defined(ENABLE_LL)
#error Expected 1.x grass tint with runtime linear lighting and no 2.x clump helpers
#endif)");
    }
    check(R"({"Disable at Boot":{"LODBlending":true}})", "");
    check(R"({"Disable at Boot":{"SnowCover":true}})", "");
    CHECK_FALSE(renderer->LoadNativeLighting(plugin, plugin / "missing", &error));
    CHECK_FALSE(renderer->NativeLightingLoaded());
}

TEST_CASE("Vanilla R11G11B10_FLOAT main target supports CaptureBeforeFog and RepairWaterHorizon without double fog",
          "[stage1][gpu][fog][r11g11b10]")
{
    auto host = MakeRenderer(128, 128);
    ID3D11Device* dev = host->Device();
    ID3D11DeviceContext* ctx = host->Context();
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = 256;
    cfg.height = 144;
    std::string error;
    REQUIRE(renderer.InitializeExternal(dev, ctx, cfg, std::filesystem::path(PROJECT_ROOT) / "src/viewer/Shaders", &error));

    Scene scene = BuildSingleHeroFlyInScene();
    const auto& s = scene.assets.at(0).boundingSphere;
    scene.instances.at(0) = PlaceInstance(0, -s[0], 900.f - s[1], -s[2], 0.f, 1.f);
    REQUIRE(UploadScene(renderer, scene, &error));

    constexpr UINT w = 256, h = 144;
    auto color = MakeColorTarget(dev, w, h, DXGI_FORMAT_R11G11B10_FLOAT);
    auto depth = MakeDepthTarget(dev, w, h);
    auto post = MakeDepthTarget(dev, w, h);

    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0.f, 1.f, 0.f, 0.f), XMVectorSet(0.f, 0.f, 1.f, 0.f));
    const auto proj = XMMatrixPerspectiveFovRH(XM_PIDIV4, float(w) / float(h), 15.f, 353840.f);
    ExternalRenderParams p{};
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.postZCopyDSV = post.dsv.Get();
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0.f, 0.f, float(w), float(h), 0.f, 1.f};
    p.zNear = 15.f;
    p.projY = 1.f / std::tan(XM_PIDIV4 * 0.5f);
    p.enableHiZ = false;
    p.sceneDepthHiZ = false;
    p.repairWaterHorizon = true;
    p.fogNear = 0.f;
    p.fogFar = 0.f;
    XMStoreFloat4x4(&p.view, view);
    XMStoreFloat4x4(&p.viewProj, view * proj);
    p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = p.viewProj;

    SimImagePass image(dev, w, h);
    constexpr float fogTint[4]{0.72f, 0.80f, 0.94f, 1.0f};
    constexpr float bgTint[4]{0.05f, 0.05f, 0.05f, 1.0f};

    std::vector<std::uint32_t> packedOut, copyOut;
    for (const bool packed : {false, true}) {
        CAPTURE(packed);
        ctx->ClearState();
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->ClearDepthStencilView(post.dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->ClearRenderTargetView(color.rtv.Get(), bgTint);
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        ctx->ClearState();
        ctx->CopyResource(post.tex.Get(), depth.tex.Get());
        const auto rawDepth = ReadTexels32(dev, ctx, depth.tex.Get());
        const auto beforeFog = ReadTexels32(dev, ctx, color.tex.Get());

        // Populate kSNOW_SWAP (t0) directly from the R11G11B10_FLOAT kMAIN target, matching vanilla Skyrim SE.
        ctx->CopyResource(image.inputs[0].tex.Get(), color.tex.Get());
        const float zero[4]{};
        for (int j = 1; j < 4; ++j)
            ctx->ClearRenderTargetView(image.inputs[j].rtv.Get(), zero);

        REQUIRE(renderer.CaptureBeforeFog(color.rtv.Get(), packed ? color.srv.Get() : nullptr));
        CHECK(renderer.HasFogMask() == packed);

        // Simulate vanilla ISSAOCompositeFog overwriting kMAIN with bright blue-white fog.
        ctx->ClearRenderTargetView(color.rtv.Get(), fogTint);
        const auto fogged = ReadTexels32(dev, ctx, color.tex.Get());
        REQUIRE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &image.fog));
        CHECK_FALSE(renderer.RepairWaterHorizon(color.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get(), &image.fog));
        const auto repaired = ReadTexels32(dev, ctx, color.tex.Get());

        std::size_t nanitePixels = 0, repairedPixels = 0, skyUntouched = 0;
        for (std::size_t i = 0; i < std::size_t(w) * h; ++i) {
            if ((rawDepth[i] & 0xffffffu) < 0xffffffu) {
                ++nanitePixels;
                if (repaired[i] != fogged[i]) ++repairedPixels;
            } else if (repaired[i] == fogged[i]) {
                ++skyUntouched;
            }
        }
        CHECK(nanitePixels > 500u);
        CHECK(repairedPixels == nanitePixels);
        CHECK(skyUntouched > 500u);
        (packed ? packedOut : copyOut) = repaired;
    }
    // Packed CSCompareRGB mask and classic R11G11B10_FLOAT m_beforeFog copy must agree identically.
    CHECK(packedOut == copyOut);
    CHECK(renderer.DrainDebugMessages().empty());
}

TEST_CASE("Uncropped complex grass halves V and CS complex+sphere grass avoids BasicGrassBrightness; foliage color sliders work live",
          "[stage1][gpu][external][grass][foliage]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    constexpr UINT w = 192, h = 128;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    // Build a 2-slice diffuse atlas: slice 0 = white fallback, slice 1 = uncropped stacked complex grass
    // (top half v in [0, 0.5): bright green (0, 220, 0, 255); bottom half v in [0.5, 1.0]: bright normal blue (128, 128, 255, 255)).
    constexpr UINT s = 32;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = td.Height = s;
    td.MipLevels = 1;
    td.ArraySize = 2;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<std::uint32_t> white(s * s, 0xffffffffu);
    std::vector<std::uint32_t> stacked(s * s, 0u);
    for (UINT y = 0; y < s; ++y)
        for (UINT x = 0; x < s; ++x)
            stacked[y * s + x] = (y < s / 2) ? 0xff00dc00u : 0xffff8080u; // ABGR: green top, blue-normal bottom
    const D3D11_SUBRESOURCE_DATA init[2]{{white.data(), s * 4, 0}, {stacked.data(), s * 4, 0}};
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, init, &atlasTex)));
    REQUIRE(SUCCEEDED(device->CreateShaderResourceView(atlasTex.Get(), nullptr, &atlasSrv)));
    r.SetDiffuseAtlas(atlasSrv.Get());

    // Add one TREE foliage card on the right half (x = +90, y = 420)
    // to verify treeBrightness / treeSaturation affect ONLY isTreeLeaf.
    Scene sc;
    {
        SnanAsset leaf{};
        auto& mat = leaf.materials.emplace_back();
        mat.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        mat.alphaThreshold = 0.5f;
        mat.baseColor[0] = 0.25f; mat.baseColor[1] = 0.80f; mat.baseColor[2] = 0.20f; mat.baseColor[3] = 1.0f;
        const auto addV = [&](float x, float z) {
            SnanGpuVertex v{};
            v.pos[0] = x; v.pos[1] = 0.f; v.pos[2] = z;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(0.5f, 0.25f);
            v.colorRgba8 = 0xffffffffu;
            leaf.vertices.push_back(v);
        };
        addV(-55.f, -55.f); addV(55.f, -55.f); addV(55.f, 55.f); addV(-55.f, 55.f);
        leaf.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };

        SnanGpuGroup g{};
        g.radius = 80.f;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        leaf.groups.push_back(g);

        SnanGpuCluster c{};
        c.radius = 80.f;
        c.aabbMin[0] = -55.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -55.f;
        c.aabbMax[0] =  55.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  55.f;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided | kClusterFlagAlphaTest | kClusterFlagFoliage);
        c.packedCone = 0x7F000000u;
        leaf.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        leaf.submeshes.push_back(sub);
        std::memcpy(leaf.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(leaf.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        leaf.boundingSphere[3] = 80.f;
        sc.assets.push_back(std::move(leaf));

        SceneInstance ti{};
        ti.assetIndex = 0;
        XMStoreFloat4x4(&ti.world, XMMatrixTranslation(90.f, 420.f, 0.f));
        ti.treePlacement = true;
        sc.instances.push_back(ti);
    }
    REQUIRE(UploadScene(r, sc, &error));

    // Upload one uncropped complex + sphere-normal grass quad on the left half (x = -90, y = 420) with full V in [0, 1].
    SgrsGrassCache grass;
    SgrsMeshRecord gm{};
    gm.nifPath = "grass_test.nif";
    gm.diffusePath = "stacked.dds";
    gm.alphaThreshold = 0.5f;
    gm.boundingRadius = 80.f;
    gm.vertexOffset = 0; gm.vertexCount = 4;
    gm.indexOffset = 0; gm.indexCount = 6;
    gm.flags = kSgrsMeshComplex | kSgrsMeshSphereNormals | kSgrsMeshUncroppedComplex;
    grass.meshes.push_back(gm);
    const auto addGV = [&](float x, float z, float u, float v) {
        SgrsGrassVertex gv{};
        gv.pos[0] = x; gv.pos[1] = 0.f; gv.pos[2] = z;
        gv.uvHalf = PackHalf2(u, v);
        gv.color = 0xffffffffu;
        gv.normal = EncodeOctahedralSnorm16(0.f, 0.f, 1.f);
        gv.clump = EncodeOctahedralSnorm16(0.f, 0.f, 1.f);
        grass.vertices.push_back(gv);
    };
    // Deliberately map v across [0.55, 1.0] (bottom half if not halved!) -> with kSgrsMeshUncroppedComplex,
    // v*0.5 lands strictly in [0.275, 0.496] (green diffuse top half, zero normal blue!).
    addGV(-55.f, -55.f, 0.f, 0.55f); addGV(55.f, -55.f, 1.f, 0.55f);
    addGV(55.f, 55.f, 1.f, 1.0f);    addGV(-55.f, 55.f, 0.f, 1.0f);
    grass.indices = {0, 1, 2, 0, 2, 3};
    SgrsCellRecord cell{};
    cell.cellX = 0; cell.cellY = 0; cell.instanceOffset = 0; cell.instanceCount = 1;
    cell.aabbMin[0] = -200.f; cell.aabbMin[1] = 300.f; cell.aabbMin[2] = -100.f;
    cell.aabbMax[0] = 0.f;    cell.aabbMax[1] = 500.f; cell.aabbMax[2] = 100.f;
    grass.cells.push_back(cell);
    SgrsGrassInstance gi{};
    gi.pos[0] = -90.f; gi.pos[1] = 420.f; gi.pos[2] = 0.f;
    gi.packed = PackGrassInstanceMeta(0, 0.f, 1.f, 1.f);
    grass.instances.push_back(gi);
    const std::uint32_t slices[1]{1u};
    REQUIRE(r.UploadGrassCache(std::move(grass), slices, &error));
    r.SetDistantGrass(true, 10000.f);

    const auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto depth = MakeDepthTarget(device.Get(), w, h);
    TempDir host("snan_foliage_cs");
    WriteTestHostShaders(host.path / "Common");
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC cbd{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA initCb{shared, 0, 0};
    REQUIRE(SUCCEEDED(device->CreateBuffer(&cbd, &initCb, &native.constants[5])));

    ExternalRenderParams p{};
    p.rtWidth = w; p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(.7f, float(w) / h, 15.f, 20000.f);
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.sunColor = {};
    p.skyAmbient = p.groundAmbient = {.6f, .6f, .6f};
    p.enableHiZ = false;
    p.enableGrass = true;

    const auto drawSample = [&](UINT x0, UINT x1) {
        const float clear[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), clear);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        ++p.mainFrameNumber;
        REQUIRE(r.RenderIntoExternalTargets(p));
        const auto c = ReadTexels32(device.Get(), context.Get(), color.tex.Get());
        const auto d = ReadTexels32(device.Get(), context.Get(), depth.tex.Get());
        double sr = 0, sg = 0, sb = 0;
        std::size_t n = 0;
        for (UINT y = 0; y < h; ++y)
            for (UINT x = x0; x < x1; ++x) {
                const std::size_t i = std::size_t(y) * w + x;
                if ((d[i] & 0xffffffu) < 0xffffffu) {
                    sr += HalfAt(c, i, 0); sg += HalfAt(c, i, 1); sb += HalfAt(c, i, 2);
                    ++n;
                }
            }
        REQUIRE(n > 50u);
        return std::array<float, 3>{float(sr / n), float(sg / n), float(sb / n)};
    };

    for (const bool csMode : {false, true}) {
        CAPTURE(csMode);
        if (csMode) {
            REQUIRE(r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error));
            p.nativeLighting = &native;
        } else {
            p.nativeLighting = nullptr;
        }
        r.SetFoliageColorAdjust(1.f, 1.f, 1.f, 1.f);
        const auto grassBase = drawSample(0, w / 2);
        const auto treeBase = drawSample(w / 2, w);

        // Uncropped complex grass MUST sample green top half (G >> B and R ~ 0, zero blue normal bleed!).
        CHECK(grassBase[1] > 0.5f);
        CHECK(grassBase[2] < 0.02f);
        CHECK(grassBase[0] < 0.02f);
        // In CS mode, complex + sphere grass must NOT be scaled by BasicGrassBrightness (0.8),
        // so green channel is ~220/255 = 0.863 instead of 0.8 * 0.863 = 0.690.
        if (csMode) CHECK(grassBase[1] > 0.82f);

        // Grass saturation 0.0 -> grayscale (R == G == B) without changing tree leaf.
        r.SetFoliageColorAdjust(1.f, 0.f, 1.f, 1.f);
        const auto grassGray = drawSample(0, w / 2);
        const auto treeAfterGrassSat = drawSample(w / 2, w);
        CHECK(std::abs(grassGray[0] - grassGray[1]) < 0.01f);
        CHECK(std::abs(grassGray[1] - grassGray[2]) < 0.01f);
        CHECK(std::abs(treeAfterGrassSat[1] - treeBase[1]) < 0.005f);

        // Tree brightness 1.5 + saturation 0.0 -> brighter grayscale tree without changing grass.
        r.SetFoliageColorAdjust(1.f, 1.f, 1.5f, 0.f);
        const auto grassAfterTree = drawSample(0, w / 2);
        const auto treeAdj = drawSample(w / 2, w);
        CHECK(std::abs(grassAfterTree[1] - grassBase[1]) < 0.005f);
        CHECK(std::abs(treeAdj[0] - treeAdj[1]) < 0.01f);
        CHECK(std::abs(treeAdj[1] - treeAdj[2]) < 0.01f);
        const float baseLuma = 0.2126f * treeBase[0] + 0.7152f * treeBase[1] + 0.0722f * treeBase[2];
        CHECK(std::abs(treeAdj[1] - 1.5f * baseLuma) < 0.02f);
    }
    r.SetFoliageColorAdjust(1.f, 1.f, 1.f, 1.f);
    CHECK(r.DrainDebugMessages().empty());
}

TEST_CASE("ObjectBrightness and ObjectSaturation affect only distant non-foliage objects across forward and CS paths",
          "[stage1][gpu][external][object-color]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    constexpr UINT kStrips = 7;
    constexpr UINT kStripW = 48;
    constexpr UINT w = kStrips * kStripW;
    constexpr UINT h = 96;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    // White 1-slice diffuse atlas so material.baseColor controls exact RGB cleanly.
    constexpr UINT s = 16;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = td.Height = s;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<std::uint32_t> white(s * s, 0xffffffffu);
    const D3D11_SUBRESOURCE_DATA init{white.data(), s * 4, 0};
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, &init, &atlasTex)));
    REQUIRE(SUCCEEDED(device->CreateShaderResourceView(atlasTex.Get(), nullptr, &atlasSrv)));
    r.SetDiffuseAtlas(atlasSrv.Get());

    // Build 7 distinct assets placed side-by-side in X across the viewport (camera at origin looking +Y, y = 700):
    // 0: Distant opaque non-foliage object (ADJUSTED)
    // 1: Distant alpha-tested non-foliage object (ADJUSTED)
    // 2: Distant tree bark/trunk (treePlacement=true, opaque) (PRESERVED)
    // 3: Distant tree leaf (treePlacement=true, foliage) (PRESERVED)
    // 4: Distant non-tree foliage (treePlacement=false, MATERIAL_FLAG_FOLIAGE) (PRESERVED)
    // 5: Loaded active-cell object (CellMask bit=0, drawn via activeCellWhitelistForms) (PRESERVED)
    // 6: Distant pure emissive object (MATERIAL_FLAG_OWN_EMIT, black diffuse vertex tint) (PRESERVED)
    Scene sc;
    const auto addQuadAsset = [&](std::uint32_t matFlags, std::uint32_t clusterFlags,
                                  std::array<float, 3> rgb, std::uint32_t vertRgba = 0xffffffffu,
                                  float emissiveMult = 0.0f) -> std::uint32_t {
        SnanAsset asset{};
        auto& mat = asset.materials.emplace_back();
        mat.flags = matFlags;
        mat.alphaThreshold = (matFlags & kMaterialFlagAlphaTest) ? 0.5f : 0.0f;
        mat.baseColor[0] = rgb[0]; mat.baseColor[1] = rgb[1]; mat.baseColor[2] = rgb[2]; mat.baseColor[3] = 1.0f;
        mat.emissiveMultiple = emissiveMult;
        const auto addV = [&](float x, float z) {
            SnanGpuVertex v{};
            v.pos[0] = x; v.pos[1] = 0.f; v.pos[2] = z;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(0.5f, 0.5f);
            v.colorRgba8 = vertRgba;
            asset.vertices.push_back(v);
        };
        addV(-50.f, -60.f); addV(50.f, -60.f); addV(50.f, 60.f); addV(-50.f, 60.f);
        asset.packedTriangles = { 0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16) };

        SnanGpuGroup g{};
        g.radius = 80.f;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        asset.groups.push_back(g);

        SnanGpuCluster c{};
        c.radius = 80.f;
        c.aabbMin[0] = -50.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -60.f;
        c.aabbMax[0] =  50.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  60.f;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, static_cast<std::uint8_t>(clusterFlags));
        c.packedCone = 0x7F000000u;
        asset.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        asset.submeshes.push_back(sub);
        std::memcpy(asset.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(asset.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        asset.boundingSphere[3] = 80.f;
        const auto idx = static_cast<std::uint32_t>(sc.assets.size());
        sc.assets.push_back(std::move(asset));
        return idx;
    };

    const std::uint32_t aDistOpaque  = addQuadAsset(0u, 0u, {0.72f, 0.34f, 0.18f});
    const std::uint32_t aDistAlpha   = addQuadAsset(kMaterialFlagAlphaTest | kMaterialFlagDoubleSided,
                                                    kClusterFlagAlphaTest | kClusterFlagDoubleSided, {0.20f, 0.42f, 0.78f});
    const std::uint32_t aTreeTrunk   = addQuadAsset(0u, 0u, {0.64f, 0.36f, 0.16f});
    const std::uint32_t aTreeLeaf    = addQuadAsset(kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage,
                                                    kClusterFlagAlphaTest | kClusterFlagDoubleSided | kClusterFlagFoliage,
                                                    {0.20f, 0.72f, 0.22f});
    const std::uint32_t aNonTreeFol  = addQuadAsset(kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage,
                                                    kClusterFlagAlphaTest | kClusterFlagDoubleSided | kClusterFlagFoliage,
                                                    {0.24f, 0.68f, 0.26f});
    const std::uint32_t aLoadedObj   = addQuadAsset(0u, 0u, {0.72f, 0.34f, 0.18f});
    // kMaterialFlagOwnEmit: black vertex tint (0xFF000000) gives zero diffuse and 100% emissive radiance.
    const std::uint32_t aEmissive    = addQuadAsset(kMaterialFlagOwnEmit, 0u, {0.80f, 0.40f, 0.10f}, 0xff000000u, 1.0f);

    const std::array<float, kStrips> xs{-382.1f, -254.8f, -127.4f, 0.f, 127.4f, 254.8f, 382.1f};
    const auto addInst = [&](std::uint32_t assetIdx, float x, std::uint32_t cellIdx, bool tree, std::uint32_t formId) {
        SceneInstance inst{};
        inst.assetIndex = assetIdx;
        XMStoreFloat4x4(&inst.world, XMMatrixTranslation(x, 700.f, 0.f));
        inst.cellIndex = cellIdx;
        inst.treePlacement = tree;
        inst.formId = formId;
        sc.instances.push_back(inst);
    };
    const std::uint32_t distantCell = CellGridIndex(10, 10);
    const std::uint32_t loadedCell = CellGridIndex(0, 0);
    constexpr std::uint32_t kLoadedFormId = 0x12345u;
    addInst(aDistOpaque, xs[0], distantCell, false, 0x1001u);
    addInst(aDistAlpha,  xs[1], distantCell, false, 0x1002u);
    addInst(aTreeTrunk,  xs[2], distantCell, true,  0x1003u);
    addInst(aTreeLeaf,   xs[3], distantCell, true,  0x1004u);
    addInst(aNonTreeFol, xs[4], distantCell, false, 0x1005u);
    addInst(aLoadedObj,  xs[5], loadedCell,  false, kLoadedFormId);
    addInst(aEmissive,   xs[6], distantCell, false, 0x1007u);
    REQUIRE(UploadScene(r, sc, &error));

    std::vector<std::uint32_t> cellMask(kCellMaskWords, 0xffffffffu);
    cellMask[loadedCell >> 5u] &= ~(1u << (loadedCell & 31u));
    const std::array<std::uint32_t, 1> whitelist{kLoadedFormId};

    const auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto depth = MakeDepthTarget(device.Get(), w, h);
    TempDir host("snan_object_color_cs");
    WriteTestHostShaders(host.path / "Common");
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC cbd{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA initCb{shared, 0, 0};
    REQUIRE(SUCCEEDED(device->CreateBuffer(&cbd, &initCb, &native.constants[5])));

    ExternalRenderParams p{};
    p.rtWidth = w; p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(.36f, float(w) / h, 15.f, 20000.f);
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.sunColor = {};
    p.skyAmbient = p.groundAmbient = {.6f, .6f, .6f};
    p.fogNear = 50000.f; p.fogFar = 100000.f; p.fogClamp = 0.f;
    p.enableHiZ = false;
    p.enableGrass = false;
    p.cellVisibleBitmask = cellMask;
    p.activeCellWhitelistForms = whitelist;

    const auto renderRaw = [&]() {
        const float clear[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), clear);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        ++p.mainFrameNumber;
        REQUIRE(r.RenderIntoExternalTargets(p));
        return std::pair{ReadTexels32(device.Get(), context.Get(), color.tex.Get()),
                         ReadTexels32(device.Get(), context.Get(), depth.tex.Get())};
    };
    const auto sampleStrips = [&](const std::vector<std::uint32_t>& c, const std::vector<std::uint32_t>& d) {
        std::array<std::array<float, 3>, kStrips> out{};
        for (UINT sIdx = 0; sIdx < kStrips; ++sIdx) {
            const UINT x0 = sIdx * kStripW + 8u;
            const UINT x1 = (sIdx + 1u) * kStripW - 8u;
            double sr = 0, sg = 0, sb = 0;
            std::size_t n = 0;
            for (UINT y = 16; y < h - 16; ++y) {
                for (UINT x = x0; x < x1; ++x) {
                    const std::size_t i = std::size_t(y) * w + x;
                    if ((d[i] & 0xffffffu) < 0xffffffu) {
                        sr += HalfAt(c, i, 0); sg += HalfAt(c, i, 1); sb += HalfAt(c, i, 2);
                        ++n;
                    }
                }
            }
            CAPTURE(sIdx, n);
            REQUIRE(n > 40u);
            out[sIdx] = {float(sr / n), float(sg / n), float(sb / n)};
        }
        return out;
    };
    const auto maxDiff = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return std::max({std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2])});
    };

    for (const bool csMode : {false, true}) {
        CAPTURE(csMode);
        if (csMode) {
            REQUIRE(r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error));
            p.nativeLighting = &native;
        } else {
            p.nativeLighting = nullptr;
        }

        // Neutral default (1.0, 1.0) vs out-of-range/NaN fallback must be bit-exact identical.
        r.SetFoliageColorAdjust(1.f, 1.f, 1.f, 1.f);
        r.SetObjectColorAdjust(1.f, 1.f);
        const auto [baseColor, baseDepth] = renderRaw();
        const auto base = sampleStrips(baseColor, baseDepth);

        r.SetObjectColorAdjust(99.f, -2.f);
        const auto [clampedColor, clampedDepth] = renderRaw();
        CHECK(clampedColor == baseColor);
        r.SetObjectColorAdjust(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity());
        const auto [nanColor, nanDepth] = renderRaw();
        CHECK(nanColor == baseColor);

        // Apply non-neutral ObjectBrightness=1.45, ObjectSaturation=0.0 (grayscale + brighter).
        r.SetObjectColorAdjust(1.45f, 0.f);
        const auto [adjColor, adjDepth] = renderRaw();
        const auto adj = sampleStrips(adjColor, adjDepth);

        // Strips 0 (distant opaque) and 1 (distant alpha-tested non-foliage) MUST desaturate and scale 1.45x once.
        for (const UINT sIdx : {0u, 1u}) {
            CAPTURE(sIdx);
            const float luma = 0.2126f * base[sIdx][0] + 0.7152f * base[sIdx][1] + 0.0722f * base[sIdx][2];
            CHECK(std::abs(adj[sIdx][0] - adj[sIdx][1]) < 0.01f);
            CHECK(std::abs(adj[sIdx][1] - adj[sIdx][2]) < 0.01f);
            CHECK(std::abs(adj[sIdx][1] - 1.45f * luma) < 0.025f);
        }

        // Strips 2 (tree trunk), 3 (tree leaf), 4 (non-tree foliage), 5 (active loaded-cell object),
        // and 6 (emissive object) MUST remain unchanged!
        for (const UINT sIdx : {2u, 3u, 4u, 5u, 6u}) {
            CAPTURE(sIdx);
            CHECK(maxDiff(adj[sIdx], base[sIdx]) < 0.003f);
        }
        // Emissive strip must actually be bright and non-zero.
        CHECK(base[6][0] > 0.5f);
        CHECK(base[6][0] > base[6][2] * 3.f);

        // Reset back to neutral (1.0, 1.0) must restore exact bit-identical output.
        r.SetObjectColorAdjust(1.f, 1.f);
        const auto [resetColor, resetDepth] = renderRaw();
        CHECK(resetColor == baseColor);
    }

    CHECK(r.DrainDebugMessages().empty());
}

TEST_CASE("Distant tree lighting avoids dark conical treetops, preserves bark and fog parity, and keeps CS SSGI crown shading",
          "[stage1][gpu][external][foliage][tree-lighting]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    constexpr UINT w = 256, h = 192;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(device.Get(), context.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    constexpr UINT s = 16;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = td.Height = s;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<std::uint32_t> white(s * s, 0xffffffffu);
    const D3D11_SUBRESOURCE_DATA init{white.data(), s * 4, 0};
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, &init, &atlasTex)));
    REQUIRE(SUCCEEDED(device->CreateShaderResourceView(atlasTex.Get(), nullptr, &atlasSrv)));
    r.SetDiffuseAtlas(atlasSrv.Get());

    // Synthetic conical pine crown spanning X in [-200, 200], Z in [-256, 256] (full density >=2048 tris):
    //  - Apex spire:     x = 0,    z = +236 (q = (0, 0, +0.92))
    //  - Upper sun:      x = +30,  z = +180 (q = (+0.15, 0, +0.70))
    //  - Mid core:       x = 0,    z = 0    (q = (0, 0, 0))
    //  - Low sun rim:    x = +170, z = -180 (q = (+0.85, 0, -0.70))
    //  - Back spire card: x = -110, z = +180 with authored normal (0, +1, 0) away from camera
    //  - Opaque bark:    x = -110, z = 0
    // Plus a non-tree static reference on the right (x = +260) with identical albedo.
    Scene sc;
    {
        SnanAsset pine{};
        auto& leafMat = pine.materials.emplace_back();
        leafMat.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        leafMat.alphaThreshold = 0.5f;
        leafMat.baseColor[0] = 0.45f; leafMat.baseColor[1] = 0.55f; leafMat.baseColor[2] = 0.40f; leafMat.baseColor[3] = 1.0f;
        auto& barkMat = pine.materials.emplace_back();
        barkMat.flags = 0u;
        barkMat.baseColor[0] = 0.45f; barkMat.baseColor[1] = 0.35f; barkMat.baseColor[2] = 0.25f; barkMat.baseColor[3] = 1.0f;

        const auto addQuad = [&](float cx, float cz, float hw, float hh, float ny, bool isBark, std::uint32_t repeats,
                                 float nx = 0.f) {
            const auto baseV = static_cast<std::uint32_t>(pine.vertices.size());
            const auto addV = [&](float x, float z) {
                SnanGpuVertex v{};
                v.pos[0] = x; v.pos[1] = 0.f; v.pos[2] = z;
                v.octNormal = EncodeOctahedralSnorm16(nx, ny, 0.f);
                v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
                v.uvHalf = PackHalf2(0.5f, 0.5f);
                v.colorRgba8 = 0xffffffffu;
                pine.vertices.push_back(v);
            };
            addV(cx - hw, cz - hh); addV(cx + hw, cz - hh); addV(cx + hw, cz + hh); addV(cx - hw, cz + hh);
            const auto triOff = static_cast<std::uint32_t>(pine.packedTriangles.size());
            for (std::uint32_t rep = 0; rep < repeats; ++rep) {
                pine.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
                pine.packedTriangles.push_back(0u | (2u << 8) | (3u << 16));
            }
            SnanGpuCluster c{};
            c.vertexOffset = baseV;
            c.triangleOffset = triOff;
            c.aabbMin[0] = cx - hw; c.aabbMin[1] = -1.f; c.aabbMin[2] = cz - hh;
            c.aabbMax[0] = cx + hw; c.aabbMax[1] =  1.f; c.aabbMax[2] = cz + hh;
            c.center[0] = cx; c.center[2] = cz;
            c.radius = std::hypot(hw, hh);
            c.refinedGroup = -1;
            c.packedCounts = PackClusterCounts(4u, static_cast<std::uint8_t>(repeats * 2u));
            c.packedMeta = PackClusterMeta(isBark ? 1u : 0u, 0u,
                                           isBark ? 0u : static_cast<std::uint8_t>(kClusterFlagAlphaTest | kClusterFlagDoubleSided | kClusterFlagFoliage));
            c.packedCone = 0x7F000000u;
            pine.clusters.push_back(c);
        };

        addQuad(0.f,    236.f, 20.f, 20.f, -1.f, false, 60u); // Apex spire
        addQuad(30.f,   180.f, 20.f, 20.f, -1.f, false, 60u); // Upper sun spire
        addQuad(0.f,      0.f, 28.f, 28.f, -1.f, false, 60u); // Mid core
        addQuad(170.f, -180.f, 30.f, 30.f, -1.f, false, 60u); // Low sun rim (+X edge -> +200)
        addQuad(-170.f,-180.f, 30.f, 30.f, -1.f, false, 60u); // Low back rim (-X edge -> -200)
        // Reach full real-pine canopy density (>= 2048 leaf tris) at the bottom crown anchor (Z -> -256).
        for (int rep = 0; rep < 12; ++rep)
            addQuad(0.f, -246.f, 10.f, 10.f, -1.f, false, 60u);
        addQuad(-110.f, 180.f, 24.f, 24.f, +1.f, false, 60u); // Back-facing vertical spire card (normal +Y away from cam)
        addQuad( 120.f, 180.f, 24.f, 24.f,  0.f, false,  1u, 1.f); // Grazing +X card to the right of the eye
        addQuad(-110.f,   0.f, 24.f, 24.f, -1.f, true,  1u);  // Opaque tree bark trunk

        SnanGpuGroup g{};
        g.radius = 340.f;
        g.error = FLT_MAX;
        g.clusterCount = static_cast<std::uint32_t>(pine.clusters.size());
        pine.groups.push_back(g);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = g.clusterCount;
        sub.levelCount = 1u;
        sub.aabbMin[0] = -200.f; sub.aabbMin[1] = -1.f; sub.aabbMin[2] = -256.f;
        sub.aabbMax[0] =  200.f; sub.aabbMax[1] =  1.f; sub.aabbMax[2] =  256.f;
        pine.submeshes.push_back(sub);
        std::memcpy(pine.aabbMin, sub.aabbMin, sizeof(sub.aabbMin));
        std::memcpy(pine.aabbMax, sub.aabbMax, sizeof(sub.aabbMax));
        pine.boundingSphere[3] = 340.f;
        sc.assets.push_back(std::move(pine));

        SnanAsset ref{};
        auto& rm = ref.materials.emplace_back();
        rm.baseColor[0] = 0.45f; rm.baseColor[1] = 0.55f; rm.baseColor[2] = 0.40f; rm.baseColor[3] = 1.0f;
        for (auto [x, z] : std::array<std::pair<float, float>, 4>{{{-30.f,-30.f},{30.f,-30.f},{30.f,30.f},{-30.f,30.f}}}) {
            SnanGpuVertex v{};
            v.pos[0] = x; v.pos[1] = 0.f; v.pos[2] = z;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(0.5f, 0.5f);
            v.colorRgba8 = 0xffffffffu;
            ref.vertices.push_back(v);
        }
        ref.packedTriangles = {0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16)};
        SnanGpuGroup rg{}; rg.radius = 50.f; rg.error = FLT_MAX; rg.clusterCount = 1u; ref.groups.push_back(rg);
        SnanGpuCluster rc{};
        rc.radius = 50.f; rc.refinedGroup = -1; rc.packedCounts = PackClusterCounts(4u, 2u); rc.packedCone = 0x7F000000u;
        rc.aabbMin[0] = -30.f; rc.aabbMin[1] = -1.f; rc.aabbMin[2] = -30.f;
        rc.aabbMax[0] =  30.f; rc.aabbMax[1] =  1.f; rc.aabbMax[2] =  30.f;
        ref.clusters.push_back(rc);
        SnanSubmeshRecord rs{}; rs.groupCount = 1u; rs.clusterCount = 1u; rs.levelCount = 1u;
        std::memcpy(rs.aabbMin, rc.aabbMin, sizeof(rc.aabbMin));
        std::memcpy(rs.aabbMax, rc.aabbMax, sizeof(rc.aabbMax));
        ref.submeshes.push_back(rs);
        std::memcpy(ref.aabbMin, rc.aabbMin, sizeof(rc.aabbMin));
        std::memcpy(ref.aabbMax, rc.aabbMax, sizeof(rc.aabbMax));
        ref.boundingSphere[3] = 50.f;
        sc.assets.push_back(std::move(ref));

        SceneInstance ti{};
        ti.assetIndex = 0;
        XMStoreFloat4x4(&ti.world, XMMatrixTranslation(-40.f, 1200.f, 0.f));
        ti.treePlacement = true;
        sc.instances.push_back(ti);

        SceneInstance si{};
        si.assetIndex = 1;
        XMStoreFloat4x4(&si.world, XMMatrixTranslation(260.f, 1200.f, 0.f));
        si.treePlacement = false;
        sc.instances.push_back(si);
    }
    REQUIRE(UploadScene(r, sc, &error));

    const auto color = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    const auto motionTarget = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16_FLOAT);
    const auto normalTarget = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R16G16B16A16_UNORM);
    const auto albedoTarget = MakeColorTarget(device.Get(), w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
    const auto depth = MakeDepthTarget(device.Get(), w, h);

    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(.56f, float(w) / h, 15.f, 40000.f);
    const auto vp = view * proj;

    const auto projectPixel = [&](float wx, float wy, float wz) -> std::pair<UINT, UINT> {
        const auto clip = XMVector4Transform(XMVectorSet(wx, wy, wz, 1.f), vp);
        const float invW = 1.f / XMVectorGetW(clip);
        const float ndcX = XMVectorGetX(clip) * invW;
        const float ndcY = XMVectorGetY(clip) * invW;
        return {static_cast<UINT>((ndcX * 0.5f + 0.5f) * w), static_cast<UINT>((0.5f - ndcY * 0.5f) * h)};
    };
    const auto pxApex     = projectPixel(-40.f +   0.f, 1200.f,  236.f);
    const auto pxUpperSun = projectPixel(-40.f +  30.f, 1200.f,  180.f);
    const auto pxCore     = projectPixel(-40.f +   0.f, 1200.f,    0.f);
    const auto pxLowSun   = projectPixel(-40.f + 170.f, 1200.f, -180.f);
    const auto pxBackCard = projectPixel(-40.f - 110.f, 1200.f,  180.f);
    const auto pxGrazing  = projectPixel(-40.f + 120.f, 1200.f,  180.f);
    const auto pxBark     = projectPixel(-40.f - 110.f, 1200.f,    0.f);
    const auto pxStatic   = projectPixel(260.f,         1200.f,    0.f);

    ExternalRenderParams p{};
    p.rtWidth = w; p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(vp);
    p.projY = XMVectorGetY(proj.r[1]);
    p.mainRTV = color.rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.enableHiZ = false;
    p.enableGrass = false;

    const auto renderForward = [&]() {
        const float clear[4]{};
        context->ClearRenderTargetView(color.rtv.Get(), clear);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        ++p.mainFrameNumber;
        REQUIRE(r.RenderIntoExternalTargets(p));
        return std::pair{ReadTexels32(device.Get(), context.Get(), color.tex.Get()),
                         ReadTexels32(device.Get(), context.Get(), depth.tex.Get())};
    };
    const auto sampleRgb = [&](const std::vector<std::uint32_t>& buf, const std::vector<std::uint32_t>& d,
                               std::pair<UINT, UINT> pt) {
        const std::size_t idx = std::size_t(pt.second) * w + pt.first;
        REQUIRE((d[idx] & 0xffffffu) < 0xffffffu);
        return std::array<float, 3>{HalfAt(buf, idx, 0), HalfAt(buf, idx, 1), HalfAt(buf, idx, 2)};
    };

    // 1. Daylight conical pine test (Midday 35 deg + Golden hour 18 deg):
    //    Exposed apex & upper sun-facing spire must NOT darken below the lower sun rim,
    //    while mid-core self-shadowing contrast (core < apex, core < lowSun) remains strong.
    p.fogNear = 50000.f; p.fogFar = 100000.f; p.fogClamp = 0.f;
    p.sunColor = {1.0f, 0.95f, 0.85f};
    p.skyAmbient = p.groundAmbient = {0.22f, 0.24f, 0.28f};
    for (const XMFLOAT3 sun : {XMFLOAT3{0.72f, -0.40f, 0.57f}, XMFLOAT3{0.84f, -0.45f, 0.31f}}) {
        p.sunDir = sun;
        const auto [c, d] = renderForward();
        const auto apex = sampleRgb(c, d, pxApex);
        const auto upper = sampleRgb(c, d, pxUpperSun);
        const auto core = sampleRgb(c, d, pxCore);
        const auto lowSun = sampleRgb(c, d, pxLowSun);
        const auto bark = sampleRgb(c, d, pxBark);
        CHECK(apex[1] >= lowSun[1] - 0.015f);
        CHECK(upper[1] >= lowSun[1] - 0.03f);
        // Inner core retains clear canopy self-shadowing contrast (>18% darker than exposed apex/rim).
        CHECK(core[1] < apex[1] - 0.05f);
        CHECK(core[1] < lowSun[1] - 0.04f);
        CHECK(bark[0] > bark[2]);
    }

    // 2. Heavy fog / overcast weather test: distant trees must converge cleanly to fog color
    //    and never stick out brighter than an equal-albedo static surface in heavy fog.
    p.sunColor = {0.05f, 0.05f, 0.05f};
    p.skyAmbient = p.groundAmbient = {0.35f, 0.36f, 0.38f};
    p.fogNear = 200.f; p.fogFar = 1600.f; p.fogPower = 1.0f; p.fogClamp = 0.90f;
    p.fogNearColor = p.fogFarColor = {0.55f, 0.58f, 0.62f};
    {
        const auto [c, d] = renderForward();
        const auto apexFog = sampleRgb(c, d, pxApex);
        const auto coreFog = sampleRgb(c, d, pxCore);
        const auto statFog = sampleRgb(c, d, pxStatic);
        CHECK(apexFog[1] <= statFog[1] + 0.03f);
        CHECK(coreFog[1] < apexFog[1]);
        CHECK(std::abs(apexFog[1] - p.fogNearColor.y) < 0.25f);
    }

    // 3. Community Shaders Deferred + SSGI (ReplaceAmbient=1 vs ReplaceAmbient=0) + back-facing TREE_ANIM normal test:
    TempDir host("snan_tree_cs_ssgi");
    WriteTestHostShaders(host.path / "Common");
    {
        const auto sdPath = host.path / "Common/SharedData.hlsli";
        std::ifstream in(sdPath);
        std::string txt{std::istreambuf_iterator<char>(in), {}};
        in.close();
        const std::string oldCb = "cbuffer Shared : register(b5) { float3 DirLightDirection; float MipBias; LODBlendingSettings lodBlendingSettings; };";
        REQUIRE(txt.contains(oldCb));
        txt.replace(txt.find(oldCb), oldCb.size(),
                    "struct SSGISettings { uint ReplaceAmbient; uint3 padSsgi; };\n"
                    "    cbuffer Shared : register(b5) { float3 DirLightDirection; float MipBias; LODBlendingSettings lodBlendingSettings; SSGISettings ssgiSettings; };");
        const std::string oldCam = "static const float3x3 CameraView = float3x3(1,0,0, 0,1,0, 0,0,1);";
        REQUIRE(txt.contains(oldCam));
        txt.replace(txt.find(oldCam), oldCam.size(),
                    "static const float3x3 CameraView = float3x3(1,0,0, 0,0,1, 0,1,0);");
        const std::string oldEnc = "namespace GBuffer { float2 EncodeNormal(float3 n) { return n.xy; } }";
        REQUIRE(txt.contains(oldEnc));
        txt.replace(txt.find(oldEnc), oldEnc.size(),
                    "namespace GBuffer { float2 EncodeNormal(float3 n) { return float2(n.x * 0.5 + 0.5, n.z * 0.5 + 0.5); } }");
        std::ofstream(sdPath, std::ios::trunc) << txt;
    }
    const bool loadedSsgi = r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
    INFO(error);
    REQUIRE(loadedSsgi);

    for (const bool replaceAmbient : {true, false}) {
        CAPTURE(replaceAmbient);
        NativeLightingInputs native;
        native.targets[0] = color.rtv.Get();
        native.targets[1] = motionTarget.rtv.Get();
        native.targets[2] = normalTarget.rtv.Get();
        native.targets[3] = albedoTarget.rtv.Get();
        // Layout of b5: float3 DirLightDirection (0..2), float MipBias (3),
        // LODBlendingSettings (4..11 = 8 floats), SSGISettings.ReplaceAmbient (12 as uint32).
        std::array<std::uint32_t, 37 * 4> sharedBits{};
        auto putFloat = [&](std::size_t idx, float v) { std::memcpy(&sharedBits[idx], &v, sizeof(v)); };
        putFloat(0, 0.72f); putFloat(1, -0.40f); putFloat(2, 0.57f);
        sharedBits[12] = replaceAmbient ? 1u : 0u;
        const D3D11_BUFFER_DESC cbd{sizeof(sharedBits), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        const D3D11_SUBRESOURCE_DATA initCb{sharedBits.data(), 0, 0};
        REQUIRE(SUCCEEDED(device->CreateBuffer(&cbd, &initCb, &native.constants[5])));
        p.nativeLighting = &native;
        p.sunDir = {0.72f, -0.40f, 0.57f};
        p.sunColor = {1.0f, 0.95f, 0.85f};
        p.fogNear = 50000.f; p.fogFar = 100000.f; p.fogClamp = 0.f;

        const float clear[4]{};
        // Non-passing normal sentinel: encX = 0 (-1), encY = 1 (+1), alpha = 0.
        // Cleared sky pixels decode to viewZ = +1.0f, so unrendered or mis-indexed texels
        // can never falsely satisfy viewZ < -0.95f.
        const float clearNormalSentinel[4]{0.f, 1.f, 0.f, 0.f};
        context->ClearRenderTargetView(color.rtv.Get(), clear);
        context->ClearRenderTargetView(motionTarget.rtv.Get(), clear);
        context->ClearRenderTargetView(normalTarget.rtv.Get(), clearNormalSentinel);
        context->ClearRenderTargetView(albedoTarget.rtv.Get(), clear);
        context->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        ++p.mainFrameNumber;
        REQUIRE(r.RenderIntoExternalTargets(p));
        REQUIRE(r.NativeLightingResolved());

        const auto alb = ReadTexels32(device.Get(), context.Get(), albedoTarget.tex.Get());
        const auto rawNrm = ReadTexels32(device.Get(), context.Get(), normalTarget.tex.Get());
        const auto d = ReadTexels32(device.Get(), context.Get(), depth.tex.Get());
        const std::size_t expectedNrmWords = static_cast<std::size_t>(w) * h * 2u;
        CAPTURE(rawNrm.size(), expectedNrmWords,
                pxBackCard.first, pxBackCard.second,
                pxUpperSun.first, pxUpperSun.second,
                pxStatic.first, pxStatic.second);
        REQUIRE(rawNrm.size() == expectedNrmWords);
        const auto albGreen = [&](std::pair<UINT, UINT> pt) {
            const std::size_t i = std::size_t(pt.second) * w + pt.first;
            REQUIRE((d[i] & 0xffffffu) < 0xffffffu);
            return float((alb[i] >> 8) & 255u) / 255.f;
        };
        const float apexAlb = albGreen(pxApex);
        const float coreAlb = albGreen(pxCore);
        const float statAlb = albGreen(pxStatic);
        CAPTURE(apexAlb, coreAlb, statAlb);
        if (replaceAmbient) {
            // Under SSGI ReplaceAmbient=1, o.albedo carries p.crown.y sky occlusion once on tree leaves
            // while leaving non-tree static albedo untouched.
            CHECK(coreAlb < apexAlb - 0.10f);
            CHECK(std::abs(apexAlb - statAlb) < 0.03f);
        } else {
            // When ambient is already shaded into o.diffuse, o.albedo must stay unoccluded (no double-apply).
            CHECK(std::abs(coreAlb - apexAlb) < 0.02f);
            CHECK(std::abs(apexAlb - statAlb) < 0.03f);
        }

        // Back-facing vertical spire card (authored normal +Y -> viewNormal.z == +1 before flip)
        // MUST encode gbufViewNormal == (0, 0, -1) (encX ~ 0.5, encY ~ 0.0, alpha ~ 1.0),
        // matching the front-facing card and static reference in both modes!
        struct DecodedNormalSample { float viewX; float viewZ; float alpha; };
        const auto encodedViewNormal = [&](std::pair<UINT, UINT> pt) -> DecodedNormalSample {
            const std::size_t i = std::size_t(pt.second) * w + pt.first;
            REQUIRE((d[i] & 0xffffffu) < 0xffffffu);
            const std::size_t wordIdx = i * 2u;
            CAPTURE(pt.first, pt.second, i, wordIdx, rawNrm.size());
            REQUIRE(wordIdx + 1u < rawNrm.size());
            const std::uint32_t rg = rawNrm.at(wordIdx);
            const std::uint32_t ba = rawNrm.at(wordIdx + 1u);
            const float encX = float(rg & 0xffffu) / 65535.f;
            const float encY = float((rg >> 16) & 0xffffu) / 65535.f;
            const float alpha = float((ba >> 16) & 0xffffu) / 65535.f;
            return {encX * 2.f - 1.f, encY * 2.f - 1.f, alpha};
        };
        const auto backCard = encodedViewNormal(pxBackCard);
        const auto frontCard = encodedViewNormal(pxUpperSun);
        const auto staticRef = encodedViewNormal(pxStatic);
        const float backCardViewZ = backCard.viewZ;
        const float frontCardViewZ = frontCard.viewZ;
        const float staticViewZ = staticRef.viewZ;
        CAPTURE(backCard.viewX, backCardViewZ, backCard.alpha,
                frontCard.viewX, frontCardViewZ, frontCard.alpha,
                staticRef.viewX, staticViewZ, staticRef.alpha);
        CHECK(std::abs(backCard.viewX) < 0.05f);
        CHECK(backCardViewZ < -0.95f);
        CHECK(backCard.alpha > 0.99f);
        CHECK(std::abs(frontCard.viewX) < 0.05f);
        CHECK(frontCardViewZ < -0.95f);
        CHECK(frontCard.alpha > 0.99f);
        CHECK(std::abs(staticRef.viewX) < 0.05f);
        CHECK(staticViewZ < -0.95f);
        CHECK(staticRef.alpha > 0.99f);
    }

    // Open Shaders TREE_ANIM. Separate red sun from green (-Y) and blue (-X)
    // directional ambient. The back card used to sample zero green in shadow
    // even though its encoded normal agreed with the front card above.
    TempDir open("snan_tree_open");
    WriteOpenShadersHost(open.path);
    REQUIRE(r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", open.path, &error));
    NativeLightingInputs os;
    os.targets[0] = color.rtv.Get();
    p.nativeLighting = &os;
    p.sunDir = {.8f, -.6f, 0};
    const auto bind = [&](UINT slot, const auto& values) {
        const D3D11_BUFFER_DESC bd{sizeof(values), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        const D3D11_SUBRESOURCE_DATA data{&values, 0, 0};
        REQUIRE(SUCCEEDED(device->CreateBuffer(&bd, &data, os.constants[slot].ReleaseAndGetAddressOf())));
    };
    for (const bool linear : {false, true}) {
        CAPTURE(linear);
        std::array<float, 37 * 4> shared{p.sunDir.x, p.sunDir.y, p.sunDir.z};
        shared[12] = linear ? 1.f : 0.f; // linearLightingSettings.enableLinearLighting
        bind(5, shared);
        const auto picture = [&](UINT flip, float visibility) {
            struct Features { UINT flip, pad[3]; float visibility, slope, tail[2]; };
            bind(6, Features{flip, {}, visibility, 1.f, {}});
            auto result = renderForward();
            REQUIRE(r.NativeLightingResolved());
            return result;
        };
        const auto [shade, depthShade] = picture(0, 0.f);
        const auto [sun, depthSun] = picture(0, 1.f);
        const auto [flip, depthFlip] = picture(1, 1.f);
        const auto back = sampleRgb(shade, depthShade, pxBackCard);
        const auto front = sampleRgb(shade, depthShade, pxUpperSun);
        CHECK(back[1] > .25f);
        CHECK(std::abs(back[1] - front[1]) < .03f);
        CHECK(sampleRgb(shade, depthShade, pxCore)[1] < front[1] - .04f);
        for (auto pt : {pxUpperSun, pxBackCard, pxGrazing, pxBark, pxStatic}) {
            CAPTURE(pt.first, pt.second);
            const auto dark = sampleRgb(shade, depthShade, pt);
            const auto lit = sampleRgb(sun, depthSun, pt);
            const auto flipped = sampleRgb(flip, depthFlip, pt);
            CHECK(dark[0] == 0.f);
            CHECK(lit[0] > 0.f);
            CHECK(lit[0] == flipped[0]);
            CHECK(dark[1] == lit[1]);
            CHECK(dark[2] == lit[2]);
            if (pt == pxGrazing) {
                CHECK(lit[2] < .01f);
                CHECK(flipped[2] > .15f);
            } else {
                CHECK(lit == flipped);
            }
        }
    }

    CHECK(r.DrainDebugMessages().empty());
}

TEST_CASE("ReadTexels32 preserves full width, stride, and staging row pitch for 32/64/128-bit formats",
          "[stage1][gpu][readback][tree-lighting]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);

    // Odd non-power-of-two dimensions exercise staging RowPitch > Width * bpp padding
    // and ensure right-half (x >= w/2) and bottom-half (y >= h/2) texels never truncate or alias.
    constexpr UINT w = 65u, h = 37u;
    struct FormatCase {
        DXGI_FORMAT format;
        UINT wordsPerPixel;
    };
    constexpr std::array<FormatCase, 7> cases{{
        {DXGI_FORMAT_R8G8B8A8_UNORM, 1u},
        {DXGI_FORMAT_R16G16B16A16_UNORM, 2u},
        {DXGI_FORMAT_R16G16B16A16_FLOAT, 2u},
        {DXGI_FORMAT_R16G16B16A16_SNORM, 2u},
        {DXGI_FORMAT_R16G16B16A16_UINT, 2u},
        {DXGI_FORMAT_R32G32_FLOAT, 2u},
        {DXGI_FORMAT_R32G32B32A32_FLOAT, 4u},
    }};

    for (const auto& fc : cases) {
        CAPTURE(static_cast<UINT>(fc.format), fc.wordsPerPixel);
        const std::size_t totalWords = static_cast<std::size_t>(w) * h * fc.wordsPerPixel;
        std::vector<std::uint32_t> expected(totalWords);
        for (UINT y = 0; y < h; ++y) {
            for (UINT x = 0; x < w; ++x) {
                const std::size_t base = (static_cast<std::size_t>(y) * w + x) * fc.wordsPerPixel;
                for (UINT k = 0; k < fc.wordsPerPixel; ++k) {
                    // Normal finite FP16/FP32 bit patterns so float formats preserve exact bits through staging copy.
                    const std::uint32_t hi = (((x * 3u + y * 11u + k * 5u + 1u) & 0x03FFu) | 0x3C00u) << 16;
                    const std::uint32_t lo = ((x * 13u + y * 5u + k * 7u + 1u) & 0x03FFu) | 0x3C00u;
                    expected[base + k] = hi | lo;
                }
            }
        }

        D3D11_TEXTURE2D_DESC td{};
        td.Width = w;
        td.Height = h;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = fc.format;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        const D3D11_SUBRESOURCE_DATA init{expected.data(), w * fc.wordsPerPixel * 4u, 0};
        ComPtr<ID3D11Texture2D> tex;
        REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, &init, &tex)));

        const auto actual = ReadTexels32(device.Get(), context.Get(), tex.Get());
        REQUIRE(actual.size() == expected.size());
        CHECK(actual == expected);
    }
}

// Community Shaders' TerrainBlending pushes active-cell terrain vertices back in SceneDepth while
// keeping un-offset closer terrain depth in BlendedDepthTexture (t17). NativeDepthCS must preserve
// closer foreground depth already in HostCopy while still merging distant Nanite surfaces over sky.
TEST_CASE("NativeDepthCS preserves closer host depth while merging distant Nanite surfaces", "[stage1][gpu][external]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    auto* dev = device.Get();
    auto* ctx = context.Get();
    constexpr UINT w = 128, h = 128;

    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.enableTimestamps = false;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(dev, ctx, cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    // One large opaque quad spanning both halves of the viewport at y = 600.
    Scene sc;
    {
        SnanAsset wall{};
        auto& mat = wall.materials.emplace_back();
        mat.flags = kMaterialFlagDoubleSided;
        mat.baseColor[0] = 0.6f; mat.baseColor[1] = 0.6f; mat.baseColor[2] = 0.6f; mat.baseColor[3] = 1.f;
        const auto addV = [&](float x, float z) {
            SnanGpuVertex v{};
            v.pos[0] = x; v.pos[1] = 0.f; v.pos[2] = z;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(0.5f, 0.5f);
            v.colorRgba8 = 0xffffffffu;
            wall.vertices.push_back(v);
        };
        addV(-400.f, -400.f); addV(400.f, -400.f); addV(400.f, 400.f); addV(-400.f, 400.f);
        wall.packedTriangles = {0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16)};

        SnanGpuGroup g{};
        g.radius = 600.f;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        wall.groups.push_back(g);

        SnanGpuCluster c{};
        c.radius = 600.f;
        c.aabbMin[0] = -400.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -400.f;
        c.aabbMax[0] =  400.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  400.f;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        wall.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        wall.submeshes.push_back(sub);
        std::memcpy(wall.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(wall.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        wall.boundingSphere[3] = 600.f;
        sc.assets.push_back(std::move(wall));

        SceneInstance inst{};
        inst.assetIndex = 0;
        XMStoreFloat4x4(&inst.world, XMMatrixTranslation(0.f, 600.f, 0.f));
        sc.instances.push_back(inst);
    }
    REQUIRE(UploadScene(r, sc, &error));

    TempDir host("snan_native_depth_merge");
    WriteTestHostShaders(host.path / "Common");
    REQUIRE(r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error));

    const auto color = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    SimTarget surface[7];
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    for (int i = 0; i < 7; ++i) {
        surface[i] = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        native.targets[i + 1] = surface[i].rtv.Get();
    }
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC cbd{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA initCb{shared, 0, 0};
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&cbd, &initCb, &native.constants[5])));

    const CD3D11_TEXTURE2D_DESC hd(DXGI_FORMAT_R32_FLOAT, w, h, 1, 1, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
    SimTarget hostDepth;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&hd, nullptr, &hostDepth.tex)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(hostDepth.tex.Get(), nullptr, &hostDepth.srv)));
    native.textures[17] = hostDepth.srv;

    // Tiny helper VS that stamps a constant depth across the left half of a DSV using viewport MinDepth == MaxDepth.
    const char* vsSrc =
        "float4 main(uint id : SV_VertexID) : SV_Position {"
        " return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0.0, 1.0); }";
    ComPtr<ID3DBlob> vsBlob;
    REQUIRE(SUCCEEDED(D3DCompile(vsSrc, std::strlen(vsSrc), nullptr, nullptr, nullptr, "main", "vs_5_0", 0, 0, &vsBlob, nullptr)));
    ComPtr<ID3D11VertexShader> stampVs;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &stampVs)));
    D3D11_DEPTH_STENCIL_DESC alwaysDesc{};
    alwaysDesc.DepthEnable = TRUE;
    alwaysDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    alwaysDesc.DepthFunc = D3D11_COMPARISON_ALWAYS;
    ComPtr<ID3D11DepthStencilState> dsAlways;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&alwaysDesc, &dsAlways)));

    std::uint64_t frame = 0;
    for (const bool reversed : {true, false}) {
        CAPTURE(reversed);
        const auto depth = MakeDepthTarget(dev, w, h, reversed);
        const float farDepth = reversed ? 0.f : 1.f;
        // Left half simulates TerrainBlending: SceneDepth is pushed back (zOffset) while HostCopy holds true closer
        // foreground terrain (zTrue). Right half is open sky (farDepth) so distant Nanite at y = 600 wins.
        const float zOffset = reversed ? 0.25f : 0.75f;
        const float zTrue   = reversed ? 0.35f : 0.65f;

        const float clear[4]{};
        ctx->ClearRenderTargetView(color.rtv.Get(), clear);
        for (auto& s : surface) ctx->ClearRenderTargetView(s.rtv.Get(), clear);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, farDepth, 0);

        const D3D11_VIEWPORT leftVp{0.f, 0.f, float(w / 2), float(h), zOffset, zOffset};
        ctx->OMSetRenderTargets(0, nullptr, depth.dsv.Get());
        ctx->OMSetDepthStencilState(dsAlways.Get(), 0);
        ctx->RSSetViewports(1, &leftVp);
        ctx->RSSetState(nullptr);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(stampVs.Get(), nullptr, 0);
        ctx->PSSetShader(nullptr, nullptr, 0);
        ctx->Draw(3, 0);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        ctx->OMSetDepthStencilState(nullptr, 0);
        ctx->VSSetShader(nullptr, nullptr, 0);

        std::vector<float> initialHost(std::size_t(w) * h, farDepth);
        for (UINT y = 0; y < h; ++y)
            for (UINT x = 0; x < w / 2; ++x)
                initialHost[std::size_t(y) * w + x] = zTrue;
        ctx->UpdateSubresource(hostDepth.tex.Get(), 0, nullptr, initialHost.data(), w * static_cast<UINT>(sizeof(float)), 0);

        ExternalRenderParams p{};
        p.mainFrameNumber = ++frame;
        p.rtWidth = w;
        p.rtHeight = h;
        p.viewport = {0.f, 0.f, float(w), float(h), 0.f, 1.f};
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
        const auto proj = XMMatrixPerspectiveFovRH(.7f, 1.f, reversed ? 20000.f : 15.f, reversed ? 15.f : 20000.f);
        p.view = Store(view);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.projY = XMVectorGetY(proj.r[1]);
        p.mainRTV = color.rtv.Get();
        p.skyrimDSV = depth.dsv.Get();
        p.skyrimDepthSRV = depth.srv.Get();
        p.nativeLighting = &native;
        p.enableHiZ = false;
        r.InvalidateExternalHistory();
        REQUIRE(r.RenderIntoExternalTargets(p));
        REQUIRE(r.NativeLightingResolved());

        const auto hostWords = ReadTexels32(dev, ctx, hostDepth.tex.Get());
        const auto sceneWords = ReadTexels32(dev, ctx, depth.tex.Get());
        const auto readFloat = [](std::uint32_t bits) {
            float f{};
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        };
        const auto sceneDepthAt = [&](std::size_t px) {
            return reversed ? readFloat(sceneWords[px * 2u]) : float(sceneWords[px] & 0xFFFFFFu) / float(0xFFFFFFu);
        };

        std::size_t leftChecked{}, rightChecked{};
        for (UINT y = 4; y < h - 4; ++y) {
            for (UINT x = 4; x < w / 2 - 4; ++x) {
                const std::size_t px = std::size_t(y) * w + x;
                const float hz = readFloat(hostWords[px]);
                const float sz = sceneDepthAt(px);
                // Foreground terrain occluded Nanite in SceneDepth, and HostCopy kept zTrue without downgrading to zOffset.
                REQUIRE(std::fabs(sz - zOffset) < 1e-4f);
                REQUIRE(std::fabs(hz - zTrue) < 1e-6f);
                ++leftChecked;
            }
            for (UINT x = w / 2 + 4; x < w - 4; ++x) {
                const std::size_t px = std::size_t(y) * w + x;
                const float hz = readFloat(hostWords[px]);
                const float sz = sceneDepthAt(px);
                // Open-sky half merged distant Nanite depth into both SceneDepth and HostCopy.
                REQUIRE((reversed ? (sz > 0.01f && sz < 0.10f) : (sz < 0.99f && sz > 0.90f)));
                REQUIRE(std::fabs(hz - sz) < 1e-4f);
                ++rightChecked;
            }
        }
        CHECK(leftChecked > 5000u);
        CHECK(rightChecked > 5000u);
    }
    CHECK(r.DrainDebugMessages().empty());
}

// Upstream Standard-Z Community Shaders with Terrain Blending binds its R16_UNORM blendedDepthTexture16 to PS t17
// while installing its R32_FLOAT blendedDepthTexture on kPOST_ZPREPASS_COPY/kMAIN (read by ISSAOCompositeFog and
// deferred passes). Verify UpdateHostDepthCopy merges distant Nanite depth into BOTH textures while preserving
// closer foreground terrain depth, and keeps far-horizon peaks below 1.0 (65535) sky in the 16-bit copy.
TEST_CASE("NativeDepthCS updates both R32 and R16 CS TerrainBlending depth copies on standard-Z",
          "[stage1][gpu][native-lighting][terrain-blending]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    auto* dev = device.Get();
    auto* ctx = context.Get();
    constexpr UINT w = 128, h = 128;

    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.enableTimestamps = false;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(dev, ctx, cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    const auto makeWallScene = [](float dist, float halfSize) {
        Scene sc;
        SnanAsset wall{};
        auto& mat = wall.materials.emplace_back();
        mat.flags = kMaterialFlagDoubleSided;
        mat.baseColor[0] = 0.6f; mat.baseColor[1] = 0.6f; mat.baseColor[2] = 0.6f; mat.baseColor[3] = 1.f;
        const auto addV = [&](float x, float z) {
            SnanGpuVertex v{};
            v.pos[0] = x; v.pos[1] = 0.f; v.pos[2] = z;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(0.5f, 0.5f);
            v.colorRgba8 = 0xffffffffu;
            wall.vertices.push_back(v);
        };
        addV(-halfSize, -halfSize); addV(halfSize, -halfSize); addV(halfSize, halfSize); addV(-halfSize, halfSize);
        wall.packedTriangles = {0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16)};

        const float radius = halfSize * 1.5f;
        SnanGpuGroup g{};
        g.radius = radius;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        wall.groups.push_back(g);

        SnanGpuCluster c{};
        c.radius = radius;
        c.aabbMin[0] = -halfSize; c.aabbMin[1] = -1.f; c.aabbMin[2] = -halfSize;
        c.aabbMax[0] =  halfSize; c.aabbMax[1] =  1.f; c.aabbMax[2] =  halfSize;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        wall.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        wall.submeshes.push_back(sub);
        std::memcpy(wall.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(wall.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        wall.boundingSphere[3] = radius;
        sc.assets.push_back(std::move(wall));

        SceneInstance inst{};
        inst.assetIndex = 0;
        XMStoreFloat4x4(&inst.world, XMMatrixTranslation(0.f, dist, 0.f));
        sc.instances.push_back(inst);
        return sc;
    };

    TempDir host("snan_cs_terrain_blending_r16_r32");
    WriteTestHostShaders(host.path / "Common");
    REQUIRE(r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error));

    const auto color = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    SimTarget surface[7];
    NativeLightingInputs native;
    native.targets[0] = color.rtv.Get();
    for (int i = 0; i < 7; ++i) {
        surface[i] = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        native.targets[i + 1] = surface[i].rtv.Get();
    }
    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC cbd{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA initCb{shared, 0, 0};
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&cbd, &initCb, &native.constants[5])));

    // Upstream Standard-Z CS layout: t17 is R16_UNORM (blendedDepthTexture16), while
    // kPOST_ZPREPASS_COPY/kMAIN depthSRVs point to R32_FLOAT (blendedDepthTexture).
    const CD3D11_TEXTURE2D_DESC hd32(DXGI_FORMAT_R32_FLOAT, w, h, 1, 1, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
    const CD3D11_TEXTURE2D_DESC hd16(DXGI_FORMAT_R16_UNORM, w, h, 1, 1, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
    SimTarget hostDepth32, hostDepth16;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&hd32, nullptr, &hostDepth32.tex)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(hostDepth32.tex.Get(), nullptr, &hostDepth32.srv)));
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&hd16, nullptr, &hostDepth16.tex)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(hostDepth16.tex.Get(), nullptr, &hostDepth16.srv)));
    native.textures[17] = hostDepth16.srv;
    native.hostDepthPostZ = hostDepth32.srv;
    native.hostDepthMain = hostDepth32.srv;

    const auto readTexels16 = [&](ID3D11Texture2D* tex) {
        D3D11_TEXTURE2D_DESC d{};
        tex->GetDesc(&d);
        d.BindFlags = 0;
        d.Usage = D3D11_USAGE_STAGING;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> staging;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &staging)));
        ctx->CopyResource(staging.Get(), tex);
        D3D11_MAPPED_SUBRESOURCE m{};
        REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m)));
        std::vector<std::uint16_t> out(std::size_t(d.Width) * d.Height);
        for (UINT y = 0; y < d.Height; ++y) {
            std::memcpy(out.data() + std::size_t(y) * d.Width,
                        static_cast<const std::uint8_t*>(m.pData) + y * m.RowPitch,
                        std::size_t(d.Width) * sizeof(std::uint16_t));
        }
        ctx->Unmap(staging.Get(), 0);
        return out;
    };

    const char* vsSrc =
        "float4 main(uint id : SV_VertexID) : SV_Position {"
        " return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0.0, 1.0); }";
    ComPtr<ID3DBlob> vsBlob;
    REQUIRE(SUCCEEDED(D3DCompile(vsSrc, std::strlen(vsSrc), nullptr, nullptr, nullptr, "main", "vs_5_0", 0, 0, &vsBlob, nullptr)));
    ComPtr<ID3D11VertexShader> stampVs;
    REQUIRE(SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &stampVs)));
    D3D11_DEPTH_STENCIL_DESC alwaysDesc{};
    alwaysDesc.DepthEnable = TRUE;
    alwaysDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    alwaysDesc.DepthFunc = D3D11_COMPARISON_ALWAYS;
    ComPtr<ID3D11DepthStencilState> dsAlways;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&alwaysDesc, &dsAlways)));

    const auto depth = MakeDepthTarget(dev, w, h, false);
    const auto readFloat = [](std::uint32_t bits) {
        float f{};
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };

    // Case 1: Mid-distance mountain peak (y = 600) with TerrainBlending active on the left half and open sky on the right.
    {
        REQUIRE(UploadScene(r, makeWallScene(600.f, 400.f), &error));
        constexpr float zOffset = 0.75f;
        constexpr float zTrue = 0.65f;
        constexpr std::uint16_t zTrue16 = static_cast<std::uint16_t>(zTrue * 65535.0f + 0.5f);

        const float clear[4]{};
        ctx->ClearRenderTargetView(color.rtv.Get(), clear);
        for (auto& s : surface) ctx->ClearRenderTargetView(s.rtv.Get(), clear);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);

        const D3D11_VIEWPORT leftVp{0.f, 0.f, float(w / 2), float(h), zOffset, zOffset};
        ctx->OMSetRenderTargets(0, nullptr, depth.dsv.Get());
        ctx->OMSetDepthStencilState(dsAlways.Get(), 0);
        ctx->RSSetViewports(1, &leftVp);
        ctx->RSSetState(nullptr);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(stampVs.Get(), nullptr, 0);
        ctx->PSSetShader(nullptr, nullptr, 0);
        ctx->Draw(3, 0);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        ctx->OMSetDepthStencilState(nullptr, 0);
        ctx->VSSetShader(nullptr, nullptr, 0);

        std::vector<float> init32(std::size_t(w) * h, 1.f);
        std::vector<std::uint16_t> init16(std::size_t(w) * h, 65535u);
        for (UINT y = 0; y < h; ++y) {
            for (UINT x = 0; x < w / 2; ++x) {
                init32[std::size_t(y) * w + x] = zTrue;
                init16[std::size_t(y) * w + x] = zTrue16;
            }
        }
        ctx->UpdateSubresource(hostDepth32.tex.Get(), 0, nullptr, init32.data(), w * static_cast<UINT>(sizeof(float)), 0);
        ctx->UpdateSubresource(hostDepth16.tex.Get(), 0, nullptr, init16.data(), w * static_cast<UINT>(sizeof(std::uint16_t)), 0);

        ExternalRenderParams p{};
        p.mainFrameNumber = 1;
        p.rtWidth = w;
        p.rtHeight = h;
        p.viewport = {0.f, 0.f, float(w), float(h), 0.f, 1.f};
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
        const auto proj = XMMatrixPerspectiveFovRH(.7f, 1.f, 15.f, 20000.f);
        p.view = Store(view);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.projY = XMVectorGetY(proj.r[1]);
        p.mainRTV = color.rtv.Get();
        p.skyrimDSV = depth.dsv.Get();
        p.skyrimDepthSRV = depth.srv.Get();
        p.nativeLighting = &native;
        p.enableHiZ = false;
        ID3D11ShaderResourceView* boundT17 = hostDepth16.srv.Get();
        ctx->PSSetShaderResources(17, 1, &boundT17);
        r.InvalidateExternalHistory();
        REQUIRE(r.RenderIntoExternalTargets(p));
        REQUIRE(r.NativeLightingResolved());
        ComPtr<ID3D11ShaderResourceView> afterT17;
        ctx->PSGetShaderResources(17, 1, &afterT17);
        CHECK(afterT17 == nullptr); // cleared before UpdateHostDepthCopy so pre-bound t17 cannot hazard u1

        const auto words32 = ReadTexels32(dev, ctx, hostDepth32.tex.Get());
        const auto words16 = readTexels16(hostDepth16.tex.Get());
        const auto sceneWords = ReadTexels32(dev, ctx, depth.tex.Get());

        std::size_t leftChecked{}, rightChecked{};
        for (UINT y = 4; y < h - 4; ++y) {
            for (UINT x = 4; x < w / 2 - 4; ++x) {
                const std::size_t px = std::size_t(y) * w + x;
                const float hz32 = readFloat(words32[px]);
                const float hz16 = float(words16[px]) / 65535.f;
                const float sz = float(sceneWords[px] & 0xFFFFFFu) / float(0xFFFFFFu);
                REQUIRE(std::fabs(sz - zOffset) < 1e-4f);
                REQUIRE(std::fabs(hz32 - zTrue) < 1e-6f);
                REQUIRE(std::fabs(hz16 - zTrue) < 1e-4f);
                ++leftChecked;
            }
            for (UINT x = w / 2 + 4; x < w - 4; ++x) {
                const std::size_t px = std::size_t(y) * w + x;
                const float hz32 = readFloat(words32[px]);
                const float hz16 = float(words16[px]) / 65535.f;
                const float sz = float(sceneWords[px] & 0xFFFFFFu) / float(0xFFFFFFu);
                REQUIRE(sz > 0.90f);
                REQUIRE(sz < 0.99f);
                REQUIRE(std::fabs(hz32 - sz) < 1e-4f);
                REQUIRE(std::fabs(hz16 - sz) < 2e-4f);
                ++rightChecked;
            }
        }
        CHECK(leftChecked > 5000u);
        CHECK(rightChecked > 5000u);
    }

    // Case 2: Far-horizon mountain peak beyond native projFar (y = 200000 vs projFar = 100000) stays strictly
    // inside non-sky depth in BOTH R32_FLOAT (<= 1 - kSkyDepthMargin) and R16_UNORM (<= 65534 / 65535),
    // including the CS 1.0/1.1 layout where kMAIN is already restored to raw scene depth while kPOST holds R32.
    {
        REQUIRE(UploadScene(r, makeWallScene(200000.f, 150000.f), &error));
        const float clear[4]{};
        ctx->ClearRenderTargetView(color.rtv.Get(), clear);
        for (auto& s : surface) ctx->ClearRenderTargetView(s.rtv.Get(), clear);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0);

        std::vector<float> init32(std::size_t(w) * h, 1.f);
        std::vector<std::uint16_t> init16(std::size_t(w) * h, 65535u);
        ctx->UpdateSubresource(hostDepth32.tex.Get(), 0, nullptr, init32.data(), w * static_cast<UINT>(sizeof(float)), 0);
        ctx->UpdateSubresource(hostDepth16.tex.Get(), 0, nullptr, init16.data(), w * static_cast<UINT>(sizeof(std::uint16_t)), 0);

        auto nativeV10 = native;
        nativeV10.hostDepthMain = depth.srv;

        ExternalRenderParams p{};
        p.mainFrameNumber = 2;
        p.rtWidth = w;
        p.rtHeight = h;
        p.viewport = {0.f, 0.f, float(w), float(h), 0.f, 1.f};
        p.zNear = 15.f;
        p.zFar = 1000000.f;
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
        const auto proj = XMMatrixPerspectiveFovRH(1.0f, 1.f, 15.f, 100000.f);
        p.view = Store(view);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.projY = XMVectorGetY(proj.r[1]);
        p.mainRTV = color.rtv.Get();
        p.skyrimDSV = depth.dsv.Get();
        p.skyrimDepthSRV = depth.srv.Get();
        p.nativeLighting = &nativeV10;
        p.enableHiZ = false;
        ID3D11ShaderResourceView* boundT17 = hostDepth16.srv.Get();
        ctx->PSSetShaderResources(17, 1, &boundT17);
        r.InvalidateExternalHistory();
        REQUIRE(r.RenderIntoExternalTargets(p));
        REQUIRE(r.NativeLightingResolved());
        ID3D11ShaderResourceView* nullSrv{};
        ctx->PSSetShaderResources(17, 1, &nullSrv);

        const auto words32 = ReadTexels32(dev, ctx, hostDepth32.tex.Get());
        const auto words16 = readTexels16(hostDepth16.tex.Get());
        std::size_t covered{};
        for (UINT y = 8; y < h - 8; ++y) {
            for (UINT x = 8; x < w - 8; ++x) {
                const std::size_t px = std::size_t(y) * w + x;
                const float hz32 = readFloat(words32[px]);
                REQUIRE(hz32 > 0.99f);
                REQUIRE(hz32 <= 1.f - kSkyDepthMargin + 1e-6f);
                REQUIRE(words16[px] >= 65533u);
                REQUIRE(words16[px] <= 65534u);
                ++covered;
            }
        }
        CHECK(covered > 10000u);
    }
    CHECK(r.DrainDebugMessages().empty());
}

TEST_CASE("Distant horizon beyond zFar clamps inside CS sky-depth margin in both standard and reverse depth",
          "[stage1][gpu][native-lighting][sky-margin]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    auto* dev = device.Get();
    auto* ctx = context.Get();
    constexpr UINT w = 64, h = 64;

    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.enableTimestamps = false;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(dev, ctx, cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    // Place a huge opaque mountain wall at y = 200,000 (2x beyond Skyrim's p.zFar = 100,000).
    Scene sc;
    {
        SnanAsset wall{};
        auto& mat = wall.materials.emplace_back();
        mat.flags = kMaterialFlagDoubleSided;
        mat.baseColor[0] = 0.6f; mat.baseColor[1] = 0.65f; mat.baseColor[2] = 0.7f; mat.baseColor[3] = 1.f;
        const auto addV = [&](float x, float z) {
            SnanGpuVertex v{};
            v.pos[0] = x; v.pos[1] = 0.f; v.pos[2] = z;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(0.5f, 0.5f);
            v.colorRgba8 = 0xffffffffu;
            wall.vertices.push_back(v);
        };
        addV(-180000.f, -180000.f); addV(180000.f, -180000.f); addV(180000.f, 180000.f); addV(-180000.f, 180000.f);
        wall.packedTriangles = {0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16)};

        SnanGpuGroup g{};
        g.radius = 260000.f;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        wall.groups.push_back(g);

        SnanGpuCluster c{};
        c.radius = 260000.f;
        c.aabbMin[0] = -180000.f; c.aabbMin[1] = -1.f; c.aabbMin[2] = -180000.f;
        c.aabbMax[0] =  180000.f; c.aabbMax[1] =  1.f; c.aabbMax[2] =  180000.f;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        wall.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        wall.submeshes.push_back(sub);
        std::memcpy(wall.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(wall.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        wall.boundingSphere[3] = 260000.f;
        sc.assets.push_back(std::move(wall));

        SceneInstance inst{};
        inst.assetIndex = 0;
        XMStoreFloat4x4(&inst.world, XMMatrixTranslation(0.f, 200000.f, 0.f));
        sc.instances.push_back(inst);
    }
    REQUIRE(UploadScene(r, sc, &error));

    TempDir host("snan_sky_margin");
    WriteTestHostShaders(host.path / "Common");
    REQUIRE(r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error));

    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC sharedDesc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA sharedInit{shared, 0, 0};
    NativeLightingInputs native;
    std::array<SimTarget, 8> gbuf;
    for (std::size_t i = 0; i < gbuf.size(); ++i) {
        gbuf[i] = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        native.targets[i] = gbuf[i].rtv.Get();
    }
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&sharedDesc, &sharedInit, &native.constants[5])));

    const auto color = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    constexpr float kCsSkyThreshold = 64.f / 16777216.f; // ExtendedHorizon::EmptyDepthThreshold (> 3e-6 SunRaysPS > 1e-6 CS fog)
    std::uint64_t frame = 1;
    for (bool reversed : {false, true}) {
        for (bool useNative : {false, true}) {
            CAPTURE(reversed, useNative);
            const auto depth = MakeDepthTarget(dev, w, h, reversed);
            const float clear[4]{};
            ctx->ClearRenderTargetView(color.rtv.Get(), clear);
            for (const auto& t : gbuf) ctx->ClearRenderTargetView(t.rtv.Get(), clear);
            ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, reversed ? 0.f : 1.f, 0);

            ExternalRenderParams p{};
            p.mainFrameNumber = ++frame;
            p.rtWidth = w;
            p.rtHeight = h;
            p.viewport = {0.f, 0.f, float(w), float(h), 0.f, 1.f};
            constexpr float projFar = 100000.f;
            p.zNear = 15.f;
            p.zFar = 1000000.f; // Private Nanite far plane extends past Skyrim's projFar (100k vs 200k wall).
            const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
            const auto proj = XMMatrixPerspectiveFovRH(1.0f, 1.f, reversed ? projFar : p.zNear, reversed ? p.zNear : projFar);
            p.view = Store(view);
            p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
            p.projY = XMVectorGetY(proj.r[1]);
            p.mainRTV = useNative ? gbuf[0].rtv.Get() : color.rtv.Get();
            p.skyrimDSV = depth.dsv.Get();
            p.skyrimDepthSRV = depth.srv.Get();
            p.nativeLighting = useNative ? &native : nullptr;
            p.enableHiZ = false;
            p.enableGrass = false;
            REQUIRE(p.ReversedSceneDepth() == reversed);
            r.InvalidateExternalHistory();
            REQUIRE(r.RenderIntoExternalTargets(p));
            REQUIRE(r.NativeLightingResolved() == useNative);

            const auto words = ReadTexels32(dev, ctx, depth.tex.Get());
            const auto readFloat = [](std::uint32_t bits) {
                float f{};
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            };
            std::size_t covered = 0;
            for (UINT y = 8; y < h - 8; ++y) {
                for (UINT x = 8; x < w - 8; ++x) {
                    const std::size_t px = std::size_t(y) * w + x;
                    const float sz = reversed ? readFloat(words[px * 2u])
                                              : float(words[px] & 0xFFFFFFu) / float(0xFFFFFFu);
                    if (reversed) {
                        REQUIRE(sz > kCsSkyThreshold);
                        REQUIRE(sz < 1e-4f);
                    } else {
                        REQUIRE(sz < 1.0f - kCsSkyThreshold);
                        REQUIRE(sz > 0.9999f);
                    }
                    ++covered;
                }
            }
            CHECK(covered > 2000u);
        }
    }
    CHECK(r.DrainDebugMessages().empty());
}

TEST_CASE("WorldMap high-altitude camera renders full world in Std-Z and CS Rev-Z and transitions cleanly",
          "[gpu][external][world-map]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context);
    auto* dev = device.Get();
    auto* ctx = context.Get();
    constexpr UINT w = 96, h = 96;

    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.enableTimestamps = false;
    D3D11NaniteRenderer r;
    std::string error;
    REQUIRE(r.InitializeExternal(dev, ctx, cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    // Horizontal roof/landmark slab sitting at world (0, 0, 5000) in cell (0,0), viewed from Z = 120000.
    Scene sc;
    {
        SnanAsset slab{};
        auto& mat = slab.materials.emplace_back();
        mat.flags = kMaterialFlagDoubleSided;
        mat.baseColor[0] = 0.72f;
        mat.baseColor[1] = 0.64f;
        mat.baseColor[2] = 0.52f;
        mat.baseColor[3] = 1.0f;

        const auto addV = [&](float x, float y) {
            SnanGpuVertex v{};
            v.pos[0] = x; v.pos[1] = y; v.pos[2] = 0.f;
            v.octNormal = EncodeOctahedralSnorm16(0.f, 0.f, 1.f);
            v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            v.uvHalf = PackHalf2(0.5f, 0.5f);
            v.colorRgba8 = 0xffffffffu;
            slab.vertices.push_back(v);
        };
        addV(-60000.f, -60000.f); addV(60000.f, -60000.f); addV(60000.f, 60000.f); addV(-60000.f, 60000.f);
        slab.packedTriangles = {0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16)};

        SnanGpuGroup g{};
        g.radius = 90000.f;
        g.error = FLT_MAX;
        g.clusterCount = 1u;
        slab.groups.push_back(g);

        SnanGpuCluster c{};
        c.radius = 90000.f;
        c.aabbMin[0] = -60000.f; c.aabbMin[1] = -60000.f; c.aabbMin[2] = -1.f;
        c.aabbMax[0] =  60000.f; c.aabbMax[1] =  60000.f; c.aabbMax[2] =  1.f;
        c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(4u, 2u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        slab.clusters.push_back(c);

        SnanSubmeshRecord sub{};
        sub.groupCount = 1u;
        sub.clusterCount = 1u;
        sub.levelCount = 1u;
        std::memcpy(sub.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(sub.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        slab.submeshes.push_back(sub);
        std::memcpy(slab.aabbMin, c.aabbMin, sizeof(c.aabbMin));
        std::memcpy(slab.aabbMax, c.aabbMax, sizeof(c.aabbMax));
        slab.boundingSphere[3] = 90000.f;
        sc.assets.push_back(std::move(slab));

        SceneInstance inst{};
        inst.assetIndex = 0;
        inst.cellIndex = CellGridIndex(0, 0);
        XMStoreFloat4x4(&inst.world, XMMatrixTranslation(0.f, 0.f, 5000.f));
        sc.instances.push_back(inst);
    }
    REQUIRE(UploadScene(r, sc, &error));

    TempDir host("snan_worldmap_gpu");
    WriteTestHostShaders(host.path / "Common");
    REQUIRE(r.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error));

    const float shared[37 * 4]{};
    const D3D11_BUFFER_DESC sharedDesc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA sharedInit{shared, 0, 0};
    NativeLightingInputs native;
    std::array<SimTarget, 8> gbuf;
    for (std::size_t i = 0; i < gbuf.size(); ++i) {
        gbuf[i] = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        native.targets[i] = gbuf[i].rtv.Get();
    }
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&sharedDesc, &sharedInit, &native.constants[5])));

    const auto color = MakeColorTarget(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    std::array<std::uint32_t, kCellMaskWords> allVisible{};
    allVisible.fill(0xFFFFFFFFu);

    std::uint64_t frame = 1;
    for (bool reversed : {false, true}) {
        for (bool useNative : {false, true}) {
            CAPTURE(reversed, useNative);
            const auto depth = MakeDepthTarget(dev, w, h, reversed);
            const float clear[4]{};
            ctx->ClearRenderTargetView(color.rtv.Get(), clear);
            for (const auto& t : gbuf) ctx->ClearRenderTargetView(t.rtv.Get(), clear);
            ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, reversed ? 0.f : 1.f, 0);

            // High-altitude top-down MapCamera at (0, 0, 120000) looking straight down at Z=5000 (dist=115000).
            constexpr float zNear = 2000.f;
            constexpr float projFar = 500000.f;
            const XMFLOAT3 camPos{0.f, 0.f, 120000.f};
            const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0.f, 0.f, -1.f, 0.f), XMVectorSet(0.f, 1.f, 0.f, 0.f));
            const auto proj = XMMatrixPerspectiveFovRH(0.9f, 1.f, reversed ? projFar : zNear, reversed ? zNear : projFar);
            const auto vp = view * proj;

            ExternalRenderParams p{};
            p.isWorldMap = true;
            p.mainFrameNumber = ++frame;
            p.rtWidth = w;
            p.rtHeight = h;
            p.viewport = {0.f, 0.f, float(w), float(h), 0.f, 1.f};
            p.zNear = zNear;
            p.zFar = 1500000.f;
            p.posAdjust = p.prevPosAdjust = camPos;
            p.cameraWorldPos = camPos;
            p.view = Store(view);
            p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(vp);
            p.projY = XMVectorGetY(proj.r[1]);
            p.sunDir = {0.2f, 0.3f, 0.93f};
            p.sunColor = {1.f, 1.f, 1.f};
            p.skyAmbient = {0.35f, 0.38f, 0.45f};
            p.groundAmbient = {0.20f, 0.22f, 0.25f};
            p.mainRTV = useNative ? gbuf[0].rtv.Get() : color.rtv.Get();
            p.skyrimDSV = depth.dsv.Get();
            p.skyrimDepthSRV = depth.srv.Get();
            // Exercise unbound motion slot (targets[1] == nullptr), matching Skyrim's real World Map G-buffer bindings.
            auto mapNative = native;
            mapNative.targets[1] = nullptr;
            p.nativeLighting = useNative ? &mapNative : nullptr;
            p.cellVisibleBitmask = allVisible;
            p.enableHiZ = true;
            p.enableGrass = false;
            p.errorThresholdPx = 3.0f;
            REQUIRE(p.ReversedSceneDepth() == reversed);
            REQUIRE(r.RenderIntoExternalTargets(p));
            REQUIRE(r.NativeLightingResolved() == useNative);

            const auto words = ReadTexels32(dev, ctx, depth.tex.Get());
            const auto readFloat = [](std::uint32_t bits) {
                float f{};
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            };
            // Expected projected NDC depth at view distance d = 115000.
            const XMVECTOR clip = XMVector4Transform(XMVectorSet(0.f, 0.f, -115000.f, 1.f), vp);
            const float expectedZ = XMVectorGetZ(clip) / XMVectorGetW(clip);
            std::size_t hits = 0;
            for (UINT y = 24; y < h - 24; ++y) {
                for (UINT x = 24; x < w - 24; ++x) {
                    const std::size_t px = std::size_t(y) * w + x;
                    const float sz = reversed ? readFloat(words[px * 2u])
                                              : float(words[px] & 0xFFFFFFu) / float(0xFFFFFFu);
                    if (std::abs(sz - expectedZ) < 0.002f) ++hits;
                }
            }
            CHECK(hits > 1800u);

            // Transition back to exterior (isWorldMap = false) must also render valid pixels cleanly.
            ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, reversed ? 0.f : 1.f, 0);
            p.isWorldMap = false;
            p.mainFrameNumber = ++frame;
            REQUIRE(r.RenderIntoExternalTargets(p));
            CHECK_FALSE(r.RejectedMainFrame().has_value());
            CHECK_FALSE(r.RejectedWorldMapFrame().has_value());

            const auto extWords = ReadTexels32(dev, ctx, depth.tex.Get());
            std::size_t extHits = 0;
            for (UINT y = 24; y < h - 24; ++y) {
                for (UINT x = 24; x < w - 24; ++x) {
                    const std::size_t px = std::size_t(y) * w + x;
                    const float sz = reversed ? readFloat(extWords[px * 2u])
                                              : float(extWords[px] & 0xFFFFFFu) / float(0xFFFFFFu);
                    if (std::abs(sz - expectedZ) < 0.002f) ++extHits;
                }
            }
            CHECK(extHits > 1800u);
        }
    }
    CHECK(r.DrainDebugMessages().empty());
}

namespace
{
    std::uint32_t FloatOrderedUInt(float v) noexcept
    {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }

    std::uint32_t MaxDepthUlp(const std::vector<float>& a, const std::vector<float>& b, std::size_t* outIdx = nullptr)
    {
        REQUIRE(a.size() == b.size());
        std::uint32_t worst = 0u;
        std::size_t worstIdx = 0u;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                if (outIdx) *outIdx = i;
                return UINT32_MAX;
            }
            const std::uint32_t ua = FloatOrderedUInt(a[i]);
            const std::uint32_t ub = FloatOrderedUInt(b[i]);
            const std::uint32_t d = ua >= ub ? (ua - ub) : (ub - ua);
            if (d > worst) {
                worst = d;
                worstIdx = i;
            }
        }
        if (outIdx) *outIdx = worstIdx;
        return worst;
    }

    std::string DescribePixelMismatches(UINT w, const std::vector<std::uint32_t>& hw, const std::vector<std::uint32_t>& sw,
                                        const std::vector<float>& hwZ, const std::vector<float>& swZ, int tol = 2)
    {
        std::string out;
        std::size_t shown = 0u;
        std::size_t total = 0u;
        auto diff = [&](std::uint32_t p, std::uint32_t q) {
            for (int c = 0; c < 4; ++c) {
                const int a = int((p >> (c * 8)) & 0xFFu);
                const int b = int((q >> (c * 8)) & 0xFFu);
                if (std::abs(a - b) > tol) return true;
            }
            return false;
        };
        for (std::size_t i = 0; i < hw.size(); ++i) {
            if (!diff(hw[i], sw[i])) continue;
            ++total;
            if (shown < 16u) {
                char line[160];
                std::snprintf(line, sizeof(line), " (%zu,%zu) hw=%08X sw=%08X hwZ=%.8f swZ=%.8f",
                              i % w, i / w, hw[i], sw[i], hwZ[i], swZ[i]);
                out += line;
                ++shown;
            }
        }
        if (total == 0u) return "none";
        return std::to_string(total) + " mismatches:" + out;
    }
}

TEST_CASE("Masked SW raster matches HW cutout parity, coplanar depth bias, and rejects broken controls", "[stage1][gpu][sw-raster][sw-masked]")
{
    constexpr UINT w = 481, h = 271;
    const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
    auto renderer = MakeRasterRenderer(w, h);

    // 3-slice 64x64 RGBA8 atlas: slice 0 = white fallback, slice 1 = cutout card with crisp holes + gradient ring,
    // slice 2 = uniform alpha 128/255 for exact-threshold H1 regression.
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = desc.Height = 64;
    desc.MipLevels = 1;
    desc.ArraySize = 3;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<std::uint32_t> white(64 * 64, 0xFFFFFFFFu);
    std::vector<std::uint32_t> card(64 * 64, 0u);
    std::vector<std::uint32_t> exactHalf(64 * 64, 40u | (220u << 8) | (80u << 16) | (128u << 24));
    for (UINT y = 0; y < 64; ++y) {
        for (UINT x = 0; x < 64; ++x) {
            const float fx = (float(x) + 0.5f) / 64.f - 0.5f;
            const float fy = (float(y) + 0.5f) / 64.f - 0.5f;
            const float dist = std::sqrt(fx * fx + fy * fy);
            const bool checkerHole = ((x / 8u) + (y / 8u)) % 3u == 0u;
            std::uint32_t a = 0u;
            if (dist < 0.24f) a = 255u;
            else if (dist < 0.42f) a = static_cast<std::uint32_t>(std::clamp(255.f * (1.f - (dist - 0.24f) / 0.18f), 0.f, 255.f));
            if (checkerHole && dist > 0.14f) a = 0u;
            const std::uint32_t r = 40u + (x * 160u) / 64u;
            const std::uint32_t g = 210u;
            const std::uint32_t b = 55u + (y * 120u) / 64u;
            card[y * 64 + x] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
    D3D11_SUBRESOURCE_DATA initial[3] = {
        {white.data(), 64 * 4, 0},
        {card.data(), 64 * 4, 0},
        {exactHalf.data(), 64 * 4, 0}
    };
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(renderer->Device()->CreateTexture2D(&desc, initial, &tex)));
    REQUIRE(SUCCEEDED(renderer->Device()->CreateShaderResourceView(tex.Get(), nullptr, &srv)));
    renderer->SetDiffuseAtlas(srv.Get());

    auto makeScene = [](float threshold, unsigned maskedFlags) {
        Scene scene;
        // Asset 0: large opaque blue background quad (always HW).
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = kMaterialFlagDoubleSided;
            m.baseColor[0] = 0.08f; m.baseColor[1] = 0.14f; m.baseColor[2] = 0.85f; m.baseColor[3] = 1.f;
            AddRefinementQuad(asset, 0, 0, 200.f, 280.f, -1, FLT_MAX);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        // Asset 1: opaque red micro-grid (SW even with softwareRasterMasked=false).
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = 0u;
            m.baseColor[0] = 0.90f; m.baseColor[1] = 0.12f; m.baseColor[2] = 0.10f; m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 20.f);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        // Asset 2: masked double-sided micro-grid (coplanar with Asset 1 + isolated copy over Asset 0).
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = maskedFlags;
            m.alphaThreshold = threshold;
            m.baseColor[0] = 1.f; m.baseColor[1] = 1.f; m.baseColor[2] = 1.f; m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 18.f);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        scene.assetDiffuseSlices = {{0}, {0}, {1}};
        scene.instances.push_back(PlaceInstance(0, 0.f, 300.f, 0.f, 0.f, 1.f));
        scene.instances.push_back(PlaceInstance(1, -24.f, 0.f, 0.f, 0.f, 1.f));
        scene.instances.push_back(PlaceInstance(2, -24.f, 0.f, 0.f, 0.f, 1.f));   // coplanar decal (DepthBias = 8)
        scene.instances.push_back(PlaceInstance(2, 28.f, -20.f, 0.f, 0.f, 1.f));  // cutout over blue background
        return scene;
    };

    std::string error;
    const unsigned cutoutFlags = kMaterialFlagDoubleSided | kMaterialFlagAlphaTest;
    REQUIRE(UploadScene(*renderer, makeScene(0.5f, cutoutFlags), &error));

    RenderSettings hwSettings;
    hwSettings.enableHiZ = false;
    std::vector<std::uint32_t> hwRgb, swRgb, badThrRgb, opaqueBadRgb;
    std::vector<float> hwZ, swZ, badThrZ;
    const auto hwStats = RenderAndRead(*renderer, camera, hwSettings);
    REQUIRE(hwStats.DrawnClusters() == 4u);
    REQUIRE(hwStats.raw[kStatSoftwareClusters] == 0u);
    REQUIRE(renderer->ReadbackColorRgba8(hwRgb));
    REQUIRE(renderer->ReadbackDepth(hwZ));

    // Default-OFF control: softwareRaster=true with softwareRasterMasked=false leaves masked clusters on HW.
    RenderSettings offSettings = hwSettings;
    offSettings.softwareRaster = true;
    offSettings.softwareRasterMasked = false;
    offSettings.forceSm5Raster = true;
    const auto offStats = RenderAndRead(*renderer, camera, offSettings);
    CHECK_FALSE(renderer->UsingMaskedSoftwareRaster());
    CHECK(offStats.raw[kStatSoftwareClusters] == 1u);

    // Opt-in masked SW raster (SM5 2-pass on WARP).
    RenderSettings swSettings = offSettings;
    swSettings.softwareRasterMasked = true;
    const auto swStats = RenderAndRead(*renderer, camera, swSettings);
    REQUIRE(renderer->UsingMaskedSoftwareRaster());
    REQUIRE(swStats.raw[kStatSoftwareClusters] == 3u);
    REQUIRE(swStats.OverflowFlags() == 0u);
    REQUIRE(renderer->ReadbackColorRgba8(swRgb));
    REQUIRE(renderer->ReadbackDepth(swZ));
    CHECK(ImageMismatch(hwRgb, swRgb, 1) == 0.0);
    CheckRasterDepth(hwZ, swZ);
    std::size_t maskedHitCount = 0;
    for (std::size_t i = 0; i < swZ.size(); ++i) {
        if (swZ[i] > 0.0f && ((swRgb[i] >> 8) & 0xFFu) > (swRgb[i] & 0xFFu) &&
            ((swRgb[i] >> 8) & 0xFFu) > ((swRgb[i] >> 16) & 0xFFu))
            ++maskedHitCount;
    }
    CHECK(maskedHitCount > 20u);

    // Negative control A: perturbing alphaThreshold by +0.30 must break parity decisively.
    REQUIRE(UploadScene(*renderer, makeScene(0.8f, cutoutFlags), &error));
    REQUIRE(RenderAndRead(*renderer, camera, swSettings).raw[kStatSoftwareClusters] == 3u);
    REQUIRE(renderer->ReadbackColorRgba8(badThrRgb));
    REQUIRE(renderer->ReadbackDepth(badThrZ));
    std::size_t badDepthDiffs = 0;
    for (std::size_t i = 0; i < badThrZ.size(); ++i)
        if (std::abs(double(badThrZ[i]) - hwZ[i]) > 1e-6) ++badDepthDiffs;
    CHECK(ImageMismatch(hwRgb, badThrRgb, 1) > 0.0);
    CHECK(badDepthDiffs > 0u);

    // Negative control B: disabling kMaterialFlagAlphaTest must break parity on transparent cutout pixels.
    REQUIRE(UploadScene(*renderer, makeScene(0.5f, kMaterialFlagDoubleSided), &error));
    REQUIRE(RenderAndRead(*renderer, camera, swSettings).raw[kStatSoftwareClusters] == 3u);
    REQUIRE(renderer->ReadbackColorRgba8(opaqueBadRgb));
    CHECK(ImageMismatch(hwRgb, opaqueBadRgb, 1) > 0.0);

    // H1 exact-threshold regression: uniform texel alpha = 128/255 with alphaThreshold = 128/255
    // and constant vertex alpha = 1.0 must keep every pixel identically (no 0.99999994 speckled holes).
    {
        Scene exactScene;
        auto& asset = exactScene.assets.emplace_back();
        auto& m = asset.materials.emplace_back();
        m.flags = cutoutFlags;
        m.alphaThreshold = 128.0f / 255.0f;
        m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
        MakeRasterGrid(asset, 20.f);
        for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        exactScene.assetDiffuseSlices = {{2}};
        exactScene.instances.push_back(PlaceInstance(0, 0.f, 0.f, 0.f, 0.f, 1.f));
        REQUIRE(UploadScene(*renderer, exactScene, &error));
        std::vector<std::uint32_t> exactHw, exactSw;
        std::vector<float> exactHwZ, exactSwZ;
        REQUIRE(RenderAndRead(*renderer, camera, hwSettings).DrawnClusters() == 1u);
        REQUIRE(renderer->ReadbackColorRgba8(exactHw));
        REQUIRE(renderer->ReadbackDepth(exactHwZ));
        REQUIRE(RenderAndRead(*renderer, camera, swSettings).raw[kStatSoftwareClusters] == 1u);
        REQUIRE(renderer->ReadbackColorRgba8(exactSw));
        REQUIRE(renderer->ReadbackDepth(exactSwZ));
        std::size_t exactHits = 0u;
        for (float z : exactHwZ) exactHits += z > 0.f;
        REQUIRE(exactHits > 50u);
        CHECK(ImageMismatch(exactHw, exactSw, 1) == 0.0);
        CheckRasterDepth(exactHwZ, exactSwZ);
    }
}

TEST_CASE("Masked SW raster preserves tree sway, double-sided leaf normals, and native leaf tag", "[stage1][gpu][sw-raster][sw-masked][external]")
{
    ComPtr<ID3D11Device> dev = RasterTestDevice();
    ComPtr<ID3D11DeviceContext> ctx;
    dev->GetImmediateContext(&ctx);
    ctx->ClearState();
    constexpr UINT w = 640, h = 360;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    D3D11NaniteRenderer renderer;
    std::string error;
    REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = desc.Height = 64;
    desc.MipLevels = 1;
    desc.ArraySize = 2;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<std::uint32_t> white(64 * 64, 0xFFFFFFFFu);
    std::vector<std::uint32_t> leaf(64 * 64, 0u);
    for (UINT y = 0; y < 64; ++y) {
        for (UINT x = 0; x < 64; ++x) {
            const float dx = std::abs((float(x) + 0.5f) / 64.f - 0.5f);
            const float dy = std::abs((float(y) + 0.5f) / 64.f - 0.5f);
            const std::uint32_t a = (dx + dy < 0.42f) ? 255u : 0u;
            leaf[y * 64 + x] = 60u | (180u << 8) | (55u << 16) | (a << 24);
        }
    }
    D3D11_SUBRESOURCE_DATA initial[2] = {
        {white.data(), 64 * 4, 0},
        {leaf.data(), 64 * 4, 0}
    };
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, initial, &tex)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv)));
    renderer.SetDiffuseAtlas(srv.Get());

    auto makeTreeAsset = [](bool backFacing) {
        SnanAsset asset;
        auto& m = asset.materials.emplace_back();
        m.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        m.alphaThreshold = 0.5f;
        m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
        constexpr float half = 450.f;
        MakeRasterGrid(asset, half, backFacing, 0.f, half);
        auto& c = asset.clusters.back();
        auto& g = asset.groups.back();
        c.aabbMin[1] = -10.f; c.aabbMax[1] = 10.f;
        c.aabbMin[2] = 0.f; c.aabbMax[2] = 2.f * half;
        c.center[2] = c.coneApex[2] = g.center[2] = half;
        asset.aabbMin[1] = -10.f; asset.aabbMax[1] = 10.f;
        asset.aabbMin[2] = 0.f; asset.aabbMax[2] = 2.f * half;
        asset.boundingSphere[2] = half;
        const auto canopy = TreeCanopy::Measure(asset);
        REQUIRE(canopy.density > 0.f);
        for (auto& v : asset.vertices) {
            v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.3f);
            v.aux = canopy.Encode(v.pos[0], v.pos[1], v.pos[2], v.aux);
        }
        return asset;
    };

    Scene scene;
    scene.assets.push_back(makeTreeAsset(false));
    scene.assets.push_back(makeTreeAsset(true));
    scene.assetDiffuseSlices = {{1}, {1}};
    auto placeTree = [&](unsigned assetIdx, float x, bool isTree) {
        auto inst = PlaceInstance(assetIdx, x, 0.f, 0.f, 0.f, 1.f);
        inst.treePlacement = isTree;
        return inst;
    };
    scene.instances.push_back(placeTree(0, -600.f, true));
    scene.instances.push_back(placeTree(1, 600.f, true));
    REQUIRE(UploadScene(renderer, scene, &error));

    TempDir host("snan_sw_masked_tree");
    WriteTestHostShaders(host.path / "Common");
    // Enable non-zero directional sunlight in the private test host so Control D isolates
    // the 248/255 treeLeaf backlit wrap branch (0.22 * back > 0 vs solid = 0) at zero sway.
    // WriteTestHostShaders places namespace ShadowSampling inside Common/SharedData.hlsli.
    {
        const auto sharedPath = host.path / "Common/SharedData.hlsli";
        std::string sharedHlsl;
        {
            std::ifstream in(sharedPath);
            REQUIRE(in.good());
            sharedHlsl.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        const std::string oldDir = "float3 GetDirectionalLighting() { return 0; }";
        const auto pos = sharedHlsl.find(oldDir);
        REQUIRE(pos != std::string::npos);
        sharedHlsl.replace(pos, oldDir.size(), "float3 GetDirectionalLighting() { return float3(1, 1, 1); }");
        std::ofstream out(sharedPath, std::ios::trunc);
        out << sharedHlsl;
        REQUIRE(out.good());
    }
    const bool nativeLoaded = renderer.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
    INFO(error);
    REQUIRE(nativeLoaded);
    NativeLightingInputs native;
    std::array<SimTarget, 8> surfaces;
    for (std::size_t i = 0; i < surfaces.size(); ++i) {
        surfaces[i] = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        native.targets[i] = surfaces[i].rtv.Get();
    }
    float shared[37 * 4]{};
    shared[0] = 0.f; shared[1] = 0.8f; shared[2] = 0.6f; // DirLightDirection (backlit vs n=(0,-1,0.3))
    const D3D11_BUFFER_DESC cbDesc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    const D3D11_SUBRESOURCE_DATA cbData{shared, 0, 0};
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&cbDesc, &cbData, &native.constants[5])));
    const auto depth = MakeDepthTarget(dev.Get(), w, h);

    ExternalRenderParams p;
    p.rtWidth = w;
    p.rtHeight = h;
    p.viewport = {0, 0, float(w), float(h), 0, 1};
    const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(XM_PI / 3.f, float(w) / h, 10.f, 200000.f);
    p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {0.f, -40000.f, 450.f};
    p.view = Store(view);
    p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
    p.projY = XMVectorGetY(proj.r[1]);
    p.zNear = 10.f;
    p.zFar = 200000.f;
    p.sunDir = {0.f, 0.8f, 0.6f}; // backlit relative to camera looking +Y
    p.sunColor = {1.f, 0.95f, 0.85f};
    p.mainRTV = surfaces[0].rtv.Get();
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.nativeLighting = &native;
    p.enableGrass = false;
    p.enableHiZ = false;
    p.treeWind = {1.f, 0.f, 200.f, 1.8f};

    auto renderMode = [&](bool sw, bool swMasked, XMFLOAT4 wind, std::vector<float>& outZ,
                          std::array<std::vector<std::uint32_t>, 8>& outMrt) {
        const float clear[]{.125f, .25f, .5f, .5f};
        for (const auto& t : surfaces) ctx->ClearRenderTargetView(t.rtv.Get(), clear);
        ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        p.softwareRaster = sw;
        p.softwareRasterMasked = swMasked;
        p.forceSm5Raster = true;
        p.treeWind = wind;
        ++p.mainFrameNumber;
        renderer.InvalidateHiZHistory();
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        REQUIRE(renderer.NativeLightingResolved());
        const auto stats = renderer.ReadbackLastFrameStats();
        REQUIRE(stats.valid);
        REQUIRE(stats.OverflowFlags() == 0u);
        REQUIRE(renderer.ReadbackDepth(outZ));
        for (std::size_t i = 0; i < surfaces.size(); ++i)
            outMrt[i] = ReadTexels32(dev.Get(), ctx.Get(), surfaces[i].tex.Get());
        return stats;
    };

    std::vector<float> hwZ, swZ, stillZ;
    std::array<std::vector<std::uint32_t>, 8> hwMrt, swMrt, stillMrt, statMrt;

    // HW masked reference with wind sway.
    const auto hwStats = renderMode(false, false, {1.f, 0.f, 200.f, 1.8f}, hwZ, hwMrt);
    REQUIRE(hwStats.raw[kStatSoftwareClusters] == 0u);

    // Default-OFF control: masked clusters stay on HW.
    const auto offStats = renderMode(true, false, {1.f, 0.f, 200.f, 1.8f}, stillZ, stillMrt);
    CHECK(offStats.raw[kStatSoftwareClusters] == 0u);

    // Opt-in masked SW raster with matching wind sway.
    const auto swStats = renderMode(true, true, {1.f, 0.f, 200.f, 1.8f}, swZ, swMrt);
    REQUIRE(swStats.raw[kStatSoftwareClusters] == 2u);
    std::size_t hitPixels = 0;
    for (float z : hwZ) hitPixels += z > 0.f;
    REQUIRE(hitPixels > 10u);
    std::size_t worstIdx = 0u;
    const std::uint32_t maxUlp = MaxDepthUlp(hwZ, swZ, &worstIdx);
    CAPTURE(worstIdx % w, worstIdx / w, hwZ[worstIdx], swZ[worstIdx], maxUlp);
    CHECK(maxUlp <= 2u);
    for (std::size_t i = 0; i < surfaces.size(); ++i) {
        std::size_t diffCount = 0u;
        std::size_t firstDiff = 0u;
        for (std::size_t j = 0; j < hwMrt[i].size(); ++j) {
            if (swMrt[i][j] != hwMrt[i][j]) {
                if (diffCount == 0u) firstDiff = j;
                ++diffCount;
            }
        }
        CAPTURE(i, diffCount, firstDiff, hwMrt[i][firstDiff], swMrt[i][firstDiff]);
        CHECK(diffCount == 0u);
    }

    // Negative control C: zeroing TreeWind.z diverges sharply from swayed HW reference.
    renderMode(true, true, {1.f, 0.f, 0.f, 1.8f}, stillZ, stillMrt);
    std::size_t swayDiff = 0;
    for (std::size_t i = 0; i < hwZ.size(); ++i)
        swayDiff += (hwZ[i] > 0.f) != (stillZ[i] > 0.f) || std::abs(hwZ[i] - stillZ[i]) > 1e-6f;
    CHECK(swayDiff > 0u);

    // Negative control D: isolate the 248/255 leaf tag & canopy shading at zero sway (no sway confounding).
    std::vector<float> treeStillZ, statStillZ;
    std::array<std::vector<std::uint32_t>, 8> treeStillMrt;
    renderMode(true, true, {0.f, 0.f, 0.f, 0.f}, treeStillZ, treeStillMrt);
    scene.instances[0].treePlacement = false;
    scene.instances[1].treePlacement = false;
    REQUIRE(UploadScene(renderer, scene, &error));
    renderMode(true, true, {0.f, 0.f, 0.f, 0.f}, statStillZ, statMrt);
    CHECK(MaxDepthUlp(statStillZ, treeStillZ) == 0u);
    std::size_t frontLeafTagPixels = 0u, backLeafTagPixels = 0u;
    for (UINT y = 0; y < h; ++y) {
        for (UINT x = 0; x < w; ++x) {
            const std::size_t px = std::size_t(y) * w + x;
            const bool diff = statMrt[0][px * 2u] != treeStillMrt[0][px * 2u] ||
                              statMrt[0][px * 2u + 1u] != treeStillMrt[0][px * 2u + 1u];
            if (!diff) continue;
            if (x < w / 2u) ++frontLeafTagPixels;
            else ++backLeafTagPixels;
        }
    }
    CHECK(frontLeafTagPixels > 10u);
    CHECK(backLeafTagPixels > 10u);
    ctx->ClearState();
}

TEST_CASE("Masked SW raster selects matching tilted mips under OpaqueDetail=2 and survives Hi-Z toggles", "[stage1][gpu][sw-raster][sw-masked]")
{
    auto r = MakeRasterRenderer(321, 189);
    r->SetMaterialDetail(true, false, 2u);
    Scene scene;
    auto& asset = scene.assets.emplace_back();
    auto& m = asset.materials.emplace_back();
    m.flags = kMaterialFlagDoubleSided | kMaterialFlagAlphaTest;
    m.alphaThreshold = 0.5f;
    m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
    for (float z : {-35.f, 35.f})
        for (float x : {-35.f, 35.f})
            MakeRasterGrid(asset, 35.f, false, x, z);
    for (auto& v : asset.vertices)
        v.uvHalf = PackHalf2((v.pos[0] + 70.f) / 140.f, (v.pos[2] + 70.f) / 140.f);
    scene.instances.push_back(PlaceInstance(0, 0, 0, 0, 0.62f, 1.f));
    scene.assetDiffuseSlices = {{1}};
    std::string error;
    REQUIRE(UploadScene(*r, scene, &error));

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = desc.Height = 64;
    desc.MipLevels = 7;
    desc.ArraySize = 2;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<std::uint32_t> data[7];
    D3D11_SUBRESOURCE_DATA initial[14]{};
    for (unsigned mip = 0; mip < 7; ++mip) {
        const auto size = 64u >> mip;
        data[mip].resize(size * size);
        for (unsigned y = 0; y < size; ++y) {
            for (unsigned x = 0; x < size; ++x) {
                // Restore the exact 1x1 checkerboard across mips so H1 (constant-preserving
                // vertex alpha interpolation at threshold 0.5) and raster UV gradients are strictly tested.
                const bool keep = ((x ^ y) & 1u) != 0u || size <= 2u;
                const std::uint32_t a = keep ? 255u : 0u;
                data[mip][y * size + x] = (a << 24) | (mip * 40u) | ((6u - mip) * 40u << 8);
            }
        }
        initial[mip] = initial[7 + mip] = {data[mip].data(), size * 4, 0};
    }
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&desc, initial, &tex)));
    REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(tex.Get(), nullptr, &srv)));
    r->SetDiffuseAtlas(srv.Get());

    // Dual+ raster-gradient proof:
    // Part A: stepped-mip uniform alpha (mips 1..2 solid, mips 0 and 3..6 transparent) proves
    // 0-mismatch mip-band parity + mip-0 negative control, while Parts B & C prove sub-mip
    // horizontal and vertical UV gradient accuracy.
    std::vector<std::uint32_t> stepData[7];
    D3D11_SUBRESOURCE_DATA stepInit[14]{};
    for (unsigned mip = 0; mip < 7; ++mip) {
        const auto size = 64u >> mip;
        stepData[mip].resize(size * size);
        const std::uint32_t a = (mip == 1u || mip == 2u) ? 255u : 0u;
        const std::uint32_t px = (a << 24) | (mip * 40u) | ((6u - mip) * 40u << 8);
        std::fill(stepData[mip].begin(), stepData[mip].end(), px);
        stepInit[mip] = stepInit[7 + mip] = {stepData[mip].data(), size * 4, 0};
    }
    ComPtr<ID3D11Texture2D> stepTex;
    ComPtr<ID3D11ShaderResourceView> stepSrv;
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&desc, stepInit, &stepTex)));
    REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(stepTex.Get(), nullptr, &stepSrv)));
    r->SetDiffuseAtlas(stepSrv.Get());

    // Shift camera slightly off the z = 0 cluster-seam symmetry axis so row y = 94 doesn't land
    // squarely on exact v = 0.5000000 checkerboard bilinear ties while keeping full mip/gradient sensitivity.
    const auto camera = MakeCamera({0, -1000, 1.37f}, {0, 1, 0});
    RenderSettings settings;
    settings.enableHiZ = false;
    std::vector<float> hwStepZ, swStepZ;
    std::vector<std::uint32_t> hwStep, swStep;
    REQUIRE(RenderAndRead(*r, camera, settings).VisibleTriangles() == 392u);
    REQUIRE(r->ReadbackColorRgba8(hwStep));
    REQUIRE(r->ReadbackDepth(hwStepZ));

    settings.softwareRaster = true;
    settings.softwareRasterMasked = true;
    settings.forceSm5Raster = true;
    REQUIRE(RenderAndRead(*r, camera, settings).raw[kStatSoftwareTriangles] == 392u);
    REQUIRE(r->ReadbackColorRgba8(swStep));
    REQUIRE(r->ReadbackDepth(swStepZ));
    {
        const std::string stepMismatch = DescribePixelMismatches(321u, hwStep, swStep, hwStepZ, swStepZ, 2);
        INFO(stepMismatch);
        CHECK(ImageMismatch(hwStep, swStep, 2) == 0.0);
        CHECK(MaxDepthUlp(hwStepZ, swStepZ) <= 2u);
        std::size_t coveredPixels = 0u;
        for (float z : hwStepZ) if (z > 0.f) ++coveredPixels;
        CHECK(coveredPixels > 300u);
    }

    // Part A wrong-LOD negative control: force mip-0-only (alpha=0) and verify 0 surviving pixels.
    D3D11_TEXTURE2D_DESC badStepDesc = desc;
    badStepDesc.MipLevels = 1;
    D3D11_SUBRESOURCE_DATA badStepInit[2] = { stepInit[0], stepInit[7] };
    ComPtr<ID3D11Texture2D> badStepTex;
    ComPtr<ID3D11ShaderResourceView> badStepSrv;
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&badStepDesc, badStepInit, &badStepTex)));
    REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(badStepTex.Get(), nullptr, &badStepSrv)));
    r->SetDiffuseAtlas(badStepSrv.Get());
    std::vector<float> badStepZ;
    REQUIRE(RenderAndRead(*r, camera, settings).raw[kStatSoftwareTriangles] == 392u);
    REQUIRE(r->ReadbackDepth(badStepZ));
    {
        std::size_t badStepSurviving = 0u, badStepDepthDiffs = 0u;
        for (std::size_t i = 0; i < hwStepZ.size(); ++i) {
            if (badStepZ[i] > 0.f) ++badStepSurviving;
            if ((hwStepZ[i] > 0.f) != (badStepZ[i] > 0.f)) ++badStepDepthDiffs;
        }
        CHECK(badStepSurviving == 0u);
        CHECK(badStepDepthDiffs > 300u);
    }

    // Part B: adversarial 1x1 {0, 255} checkerboard across mips 0..6 at alphaThreshold = 0.5f.
    // All mutually-hit pixels must agree tightly in RGB and depth; at most a handful of exact
    // 0.500000 bilinear contour ties may flip hit/miss between WARP HW and SW interpolation.
    r->SetDiffuseAtlas(srv.Get());
    auto checkChecker = [&](const std::vector<std::uint32_t>& refRgb, const std::vector<float>& refZ,
                            const std::vector<std::uint32_t>& gotRgb, const std::vector<float>& gotZ,
                            std::size_t& mutualRgbDiff, std::size_t& mutualZDiff, std::size_t& boundaryFlips) {
        mutualRgbDiff = mutualZDiff = boundaryFlips = 0u;
        for (std::size_t i = 0; i < refZ.size(); ++i) {
            const bool aHit = refZ[i] > 0.f;
            const bool bHit = gotZ[i] > 0.f;
            if (aHit != bHit) {
                ++boundaryFlips;
                continue;
            }
            if (!aHit) continue;
            for (int ch = 0; ch < 4; ++ch) {
                const int ca = int((refRgb[i] >> (ch * 8)) & 0xFFu);
                const int cb = int((gotRgb[i] >> (ch * 8)) & 0xFFu);
                if (std::abs(ca - cb) > 2) { ++mutualRgbDiff; break; }
            }
            const std::uint32_t ua = FloatOrderedUInt(refZ[i]);
            const std::uint32_t ub = FloatOrderedUInt(gotZ[i]);
            if ((ua > ub ? ua - ub : ub - ua) > 2u) ++mutualZDiff;
        }
    };

    settings.softwareRaster = false;
    settings.softwareRasterMasked = false;
    std::vector<float> hwZ, swZ;
    std::vector<std::uint32_t> hw, sw;
    REQUIRE(RenderAndRead(*r, camera, settings).VisibleTriangles() == 392u);
    REQUIRE(r->ReadbackColorRgba8(hw));
    REQUIRE(r->ReadbackDepth(hwZ));

    settings.softwareRaster = true;
    settings.softwareRasterMasked = true;
    settings.forceSm5Raster = true;
    REQUIRE(RenderAndRead(*r, camera, settings).raw[kStatSoftwareTriangles] == 392u);
    REQUIRE(r->ReadbackColorRgba8(sw));
    REQUIRE(r->ReadbackDepth(swZ));
    {
        const std::string mismatches = DescribePixelMismatches(321u, hw, sw, hwZ, swZ, 2);
        std::size_t mutualRgbDiff = 0u, mutualZDiff = 0u, boundaryFlips = 0u;
        checkChecker(hw, hwZ, sw, swZ, mutualRgbDiff, mutualZDiff, boundaryFlips);
        INFO(mismatches);
        CAPTURE(mutualRgbDiff, mutualZDiff, boundaryFlips);
        CHECK(mutualRgbDiff == 0u);
        CHECK(mutualZDiff == 0u);
        CHECK(boundaryFlips <= 4u);
    }

    // Wrong-LOD negative control: force mip-0-only checkerboard (no mip chain) and verify
    // Test 3 decisively catches raster mip/gradient errors.
    D3D11_TEXTURE2D_DESC badDesc = desc;
    badDesc.MipLevels = 1;
    D3D11_SUBRESOURCE_DATA badInit[2] = { initial[0], initial[7] };
    ComPtr<ID3D11Texture2D> badTex;
    ComPtr<ID3D11ShaderResourceView> badSrv;
    REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&badDesc, badInit, &badTex)));
    REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(badTex.Get(), nullptr, &badSrv)));
    r->SetDiffuseAtlas(badSrv.Get());
    std::vector<std::uint32_t> badRgb;
    std::vector<float> badZ;
    REQUIRE(RenderAndRead(*r, camera, settings).raw[kStatSoftwareTriangles] == 392u);
    REQUIRE(r->ReadbackColorRgba8(badRgb));
    REQUIRE(r->ReadbackDepth(badZ));
    std::size_t badDepthDiffs = 0u;
    for (std::size_t i = 0; i < hwZ.size(); ++i)
        if ((hwZ[i] > 0.f) != (badZ[i] > 0.f)) ++badDepthDiffs;
    CHECK(ImageMismatch(hw, badRgb, 2) > 0.001);
    CHECK(badDepthDiffs > 50u);
    r->SetDiffuseAtlas(srv.Get());

    settings.enableHiZ = true;
    for (bool masked : {false, true, false, true}) {
        settings.softwareRaster = masked;
        settings.softwareRasterMasked = masked;
        const auto st = RenderAndRead(*r, camera, settings, 2);
        CHECK(st.OverflowFlags() == 0u);
        CHECK(st.raw[kStatSoftwareTriangles] == (masked ? 392u : 0u));
        REQUIRE(r->ReadbackColorRgba8(sw));
        REQUIRE(r->ReadbackDepth(swZ));
        std::size_t mutualRgbDiff = 0u, mutualZDiff = 0u, boundaryFlips = 0u;
        checkChecker(hw, hwZ, sw, swZ, mutualRgbDiff, mutualZDiff, boundaryFlips);
        CAPTURE(masked, mutualRgbDiff, mutualZDiff, boundaryFlips);
        CHECK(mutualRgbDiff == 0u);
        CHECK(mutualZDiff == 0u);
        CHECK(boundaryFlips <= 4u);
    }

    // Part C: vertical-gradient-dominant pitched quad (|dy| ~ 2.46 * |dx|, LOD ~ 1.78)
    // so breaking dU_dy fails decisively even when horizontal gradients are exact.
    {
        Scene pitchScene;
        auto& pAsset = pitchScene.assets.emplace_back();
        auto& pm = pAsset.materials.emplace_back();
        pm.flags = kMaterialFlagDoubleSided | kMaterialFlagAlphaTest;
        pm.alphaThreshold = 0.5f;
        pm.baseColor[0] = pm.baseColor[1] = pm.baseColor[2] = pm.baseColor[3] = 1.f;
        for (float z : {-35.f, 35.f})
            for (float x : {-35.f, 35.f})
                MakeRasterGrid(pAsset, 35.f, false, x, z);
        constexpr float pitch = 0.62f;
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        for (auto& v : pAsset.vertices) {
            const float oldZ = v.pos[2];
            v.uvHalf = PackHalf2((v.pos[0] + 70.f) / 280.f, (oldZ + 70.f) / 140.f);
            v.pos[1] = -oldZ * sp;
            v.pos[2] = oldZ * cp;
            v.octNormal = EncodeOctahedralSnorm16(0.f, -cp, -sp);
        }
        for (int a = 0; a < 3; ++a) {
            pAsset.aabbMin[a] = FLT_MAX;
            pAsset.aabbMax[a] = -FLT_MAX;
        }
        for (std::size_t ci = 0; ci < pAsset.clusters.size(); ++ci) {
            auto& c = pAsset.clusters[ci];
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (std::uint32_t k = 0; k < vc; ++k) {
                const auto& v = pAsset.vertices[c.vertexOffset + k];
                for (int a = 0; a < 3; ++a) {
                    mn[a] = std::min(mn[a], v.pos[a]);
                    mx[a] = std::max(mx[a], v.pos[a]);
                }
            }
            float cx[3]{}, r2 = 0.f;
            for (int a = 0; a < 3; ++a) {
                c.aabbMin[a] = mn[a];
                c.aabbMax[a] = mx[a];
                cx[a] = 0.5f * (mn[a] + mx[a]);
                c.center[a] = c.coneApex[a] = cx[a];
                pAsset.aabbMin[a] = std::min(pAsset.aabbMin[a], mn[a]);
                pAsset.aabbMax[a] = std::max(pAsset.aabbMax[a], mx[a]);
            }
            for (std::uint32_t k = 0; k < vc; ++k) {
                const auto& v = pAsset.vertices[c.vertexOffset + k];
                const float dx = v.pos[0] - cx[0], dy = v.pos[1] - cx[1], dz = v.pos[2] - cx[2];
                r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
            }
            c.radius = std::sqrt(r2);
            if (ci < pAsset.groups.size()) {
                for (int a = 0; a < 3; ++a) pAsset.groups[ci].center[a] = cx[a];
                pAsset.groups[ci].radius = c.radius;
            }
        }
        float sr2 = 0.f;
        for (int a = 0; a < 3; ++a)
            pAsset.boundingSphere[a] = 0.5f * (pAsset.aabbMin[a] + pAsset.aabbMax[a]);
        for (const auto& v : pAsset.vertices) {
            const float dx = v.pos[0] - pAsset.boundingSphere[0];
            const float dy = v.pos[1] - pAsset.boundingSphere[1];
            const float dz = v.pos[2] - pAsset.boundingSphere[2];
            sr2 = std::max(sr2, dx * dx + dy * dy + dz * dz);
        }
        pAsset.boundingSphere[3] = std::sqrt(sr2);
        pitchScene.instances.push_back(PlaceInstance(0, 0.f, 0.f, 0.f, 0.f, 1.f));
        pitchScene.assetDiffuseSlices = {{1}};
        REQUIRE(UploadScene(*r, pitchScene, &error));
        r->SetDiffuseAtlas(srv.Get());

        const auto pitchCam = MakeCamera({1.37f, -1000.f, 0.f}, {0, 1, 0});
        RenderSettings ps;
        ps.enableHiZ = false;
        std::vector<std::uint32_t> hwPitch, swPitch, badPitchRgb;
        std::vector<float> hwPitchZ, swPitchZ, badPitchZ;
        REQUIRE(RenderAndRead(*r, pitchCam, ps).VisibleTriangles() == 392u);
        REQUIRE(r->ReadbackColorRgba8(hwPitch));
        REQUIRE(r->ReadbackDepth(hwPitchZ));
        std::size_t coveredPitch = 0u;
        for (float z : hwPitchZ) if (z > 0.f) ++coveredPitch;
        CHECK(coveredPitch > 150u);

        ps.softwareRaster = true;
        ps.softwareRasterMasked = true;
        ps.forceSm5Raster = true;
        REQUIRE(RenderAndRead(*r, pitchCam, ps).raw[kStatSoftwareTriangles] == 392u);
        REQUIRE(r->ReadbackColorRgba8(swPitch));
        REQUIRE(r->ReadbackDepth(swPitchZ));
        {
            const std::string mismatches = DescribePixelMismatches(321u, hwPitch, swPitch, hwPitchZ, swPitchZ, 2);
            std::size_t mutualRgbDiff = 0u, mutualZDiff = 0u, boundaryFlips = 0u;
            checkChecker(hwPitch, hwPitchZ, swPitch, swPitchZ, mutualRgbDiff, mutualZDiff, boundaryFlips);
            INFO(mismatches);
            CAPTURE(mutualRgbDiff, mutualZDiff, boundaryFlips);
            CHECK(mutualRgbDiff == 0u);
            CHECK(mutualZDiff == 0u);
            CHECK(boundaryFlips <= 4u);
        }

        r->SetDiffuseAtlas(badSrv.Get());
        REQUIRE(RenderAndRead(*r, pitchCam, ps).raw[kStatSoftwareTriangles] == 392u);
        REQUIRE(r->ReadbackColorRgba8(badPitchRgb));
        REQUIRE(r->ReadbackDepth(badPitchZ));
        std::size_t badPitchDepthDiffs = 0u;
        for (std::size_t i = 0; i < hwPitchZ.size(); ++i)
            if ((hwPitchZ[i] > 0.f) != (badPitchZ[i] > 0.f)) ++badPitchDepthDiffs;
        CHECK(ImageMismatch(hwPitch, badPitchRgb, 2) > 0.001);
        CHECK(badPitchDepthDiffs > 50u);
        r->SetDiffuseAtlas(srv.Get());
    }
}

TEST_CASE("Masked SW raster covers single-sided, overflow slice, varying alpha, near leaf detail, ties, and mode switches", "[stage1][gpu][sw-raster][sw-masked]")
{
    auto makeCutoutTex = [](ID3D11Device* dev, UINT rVal, UINT gVal, UINT bVal, bool transparentSlice0) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = desc.Height = 64;
        desc.MipLevels = 1;
        desc.ArraySize = 2;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        std::vector<std::uint32_t> s0(64 * 64, transparentSlice0 ? 0x000000FFu : 0xFFFFFFFFu);
        std::vector<std::uint32_t> s1(64 * 64, 0u);
        for (UINT y = 0; y < 64; ++y) {
            for (UINT x = 0; x < 64; ++x) {
                const bool solid = (x >= 12u && x < 52u && y >= 12u && y < 52u) && !((x >= 28u && x < 36u && y >= 28u && y < 36u));
                const std::uint32_t a = solid ? 255u : 0u;
                s1[y * 64 + x] = rVal | (gVal << 8) | (bVal << 16) | (a << 24);
            }
        }
        D3D11_SUBRESOURCE_DATA init[2] = { {s0.data(), 64 * 4, 0}, {s1.data(), 64 * 4, 0} };
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, init, &tex)));
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv)));
        return srv;
    };

    // Sub-checks A, B, D: single-sided s1/s3, overflow slice 2048, varying vertex alpha,
    // coplanar masked-on-masked determinism, and {HW, SW-unmasked, SW-masked} buffer lifecycle.
    {
        constexpr UINT w = 481, h = 271;
        auto r = MakeRasterRenderer(w, h);
        r->SetMaterialDetail(true, false, 2u);
        auto baseSrv = makeCutoutTex(r->Device(), 40u, 220u, 60u, false);
        auto overflowSrv = makeCutoutTex(r->Device(), 220u, 110u, 30u, false);
        // Put the crisp green cutout pattern in overflow slot 0 (logical slice 2048) too so
        // accidentally reading DiffuseAtlas slice 0 (opaque white) immediately fails parity.
        {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = desc.Height = 64;
            desc.MipLevels = 1;
            desc.ArraySize = 1;
            desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.SampleDesc.Count = 1;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            std::vector<std::uint32_t> s0(64 * 64, 0u);
            for (UINT y = 0; y < 64; ++y)
                for (UINT x = 0; x < 64; ++x)
                    if (x >= 10u && x < 54u && y >= 10u && y < 54u && ((x / 8u) + (y / 8u)) % 2u == 0u)
                        s0[y * 64 + x] = 240u | (180u << 8) | (30u << 16) | (255u << 24);
            D3D11_SUBRESOURCE_DATA init{ s0.data(), 64 * 4, 0 };
            ComPtr<ID3D11Texture2D> ovTex;
            REQUIRE(SUCCEEDED(r->Device()->CreateTexture2D(&desc, &init, &ovTex)));
            REQUIRE(SUCCEEDED(r->Device()->CreateShaderResourceView(ovTex.Get(), nullptr, overflowSrv.ReleaseAndGetAddressOf())));
        }
        r->SetDiffuseAtlas(baseSrv.Get(), overflowSrv.Get());

        Scene scene;
        // Asset 0: opaque red micro-grid (routes to SW in both unmasked and masked modes).
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = 0u;
            m.baseColor[0] = 0.90f; m.baseColor[1] = 0.12f; m.baseColor[2] = 0.10f; m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 14.f);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        // Asset 1: single-sided alpha-test (front-facing, uses s1/s3).
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = kMaterialFlagAlphaTest;
            m.alphaThreshold = 0.5f;
            m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 14.f, false);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        // Asset 2: single-sided alpha-test (back-facing, must be culled).
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = kMaterialFlagAlphaTest;
            m.alphaThreshold = 0.5f;
            m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 14.f, true);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        // Asset 3: double-sided alpha-test using OverflowAtlas slice 2048.
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided;
            m.alphaThreshold = 0.5f;
            m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 14.f, false);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        // Asset 4: non-tree cutout with varying vertex alpha 0.1..1.0 across X.
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
            m.alphaThreshold = 0.5f;
            m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 14.f, false);
            for (auto& v : asset.vertices) {
                const float t = std::clamp((v.pos[0] + 14.f) / 28.f, 0.f, 1.f);
                const std::uint32_t a = static_cast<std::uint32_t>(std::round((0.1f + 0.9f * t) * 255.f));
                v.colorRgba8 = 0x00FFFFFFu | (a << 24);
                v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
            }
        }
        // Asset 5: second coplanar masked cluster (distinct magenta color) for masked-on-masked Precedes() winner check.
        {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided;
            m.alphaThreshold = 0.5f;
            m.baseColor[0] = 1.0f; m.baseColor[1] = 0.05f; m.baseColor[2] = 1.0f; m.baseColor[3] = 1.f;
            MakeRasterGrid(asset, 14.f, false);
            for (auto& v : asset.vertices) v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
        }
        scene.assetDiffuseSlices = { {0}, {1}, {1}, {2048}, {1}, {1} };
        scene.instances.push_back(PlaceInstance(0, -64.f, 0.f, 0.f, 0.f, 1.f));
        scene.instances.push_back(PlaceInstance(1, -28.f, 0.f, 0.f, 0.f, 1.f));
        scene.instances.push_back(PlaceInstance(2, -28.f, -15.f, 0.f, 0.f, 1.f)); // back-facing, must cull in SW raster
        scene.instances.push_back(PlaceInstance(3, 8.f, 0.f, 0.f, 0.f, 1.f));     // overflow slice 2048
        scene.instances.push_back(PlaceInstance(4, 44.f, 0.f, 0.f, 0.f, 1.f));    // varying vertex alpha
        // Two coplanar masked clusters stacked at x=80 (verify lower instance [green] wins deterministically).
        scene.instances.push_back(PlaceInstance(1, 80.f, 0.f, 0.f, 0.f, 1.f));
        scene.instances.push_back(PlaceInstance(5, 80.f, 0.f, 0.f, 0.f, 1.f));
        std::string error;
        REQUIRE(UploadScene(*r, scene, &error));

        const auto camera = MakeCamera({0, -1000, 0}, {0, 1, 0});
        RenderSettings s;
        s.enableHiZ = false;
        s.enableBackfaceCone = false; // ensure back-facing Asset 2 enters SwRasterCS's own backface check
        std::vector<std::uint32_t> hwRgb, swRgb, swTieA, swTieB;
        std::vector<float> hwZ, swZ, swTieZA, swTieZB;
        REQUIRE(RenderAndRead(*r, camera, s).DrawnClusters() >= 7u);
        REQUIRE(r->ReadbackColorRgba8(hwRgb));
        REQUIRE(r->ReadbackDepth(hwZ));

        s.softwareRaster = true;
        s.softwareRasterMasked = true;
        s.forceSm5Raster = true;
        const auto stA = RenderAndRead(*r, camera, s);
        REQUIRE(r->UsingMaskedSoftwareRaster());
        REQUIRE(stA.raw[kStatSoftwareClusters] == 7u);
        REQUIRE(r->ReadbackColorRgba8(swTieA));
        REQUIRE(r->ReadbackDepth(swTieZA));
        const auto stB = RenderAndRead(*r, camera, s);
        REQUIRE(r->ReadbackColorRgba8(swTieB));
        REQUIRE(r->ReadbackDepth(swTieZB));
        // Deterministic masked-on-masked tie order across repeated SW masked frames.
        CHECK(swTieA == swTieB);
        CHECK(swTieZA == swTieZB);

        // Verify lower instance (green Asset 1) beats higher instance (magenta Asset 5) on Precedes() ties.
        std::size_t tieGreenHits = 0u, tieOtherHits = 0u;
        for (UINT y = 0; y < h; ++y) {
            for (UINT x = 254u; x < w; ++x) {
                const std::size_t idx = std::size_t(y) * w + x;
                if (swTieZA[idx] <= 0.f) continue;
                const int g = int((swTieA[idx] >> 8) & 0xFFu);
                const int b = int((swTieA[idx] >> 16) & 0xFFu);
                if (g > b + 20) ++tieGreenHits;
                else ++tieOtherHits;
            }
        }
        CHECK(tieGreenHits > 10u);
        CHECK(tieOtherHits == 0u);

        // Compare non-tie regions (x < 64 in image? check exact pixel coords where x=80 projects past center).
        // Image center x=240; at d=1000, x=+64 projects to ~(240 + 64 * 0.234) = 255. Compare full image
        // excluding the stacked coplanar tie box [x>=254] to verify exact 0-ULP parity on A & B.
        std::size_t nonTieRgbGt1 = 0u, nonTieZDiff = 0u, overflowHits = 0u;
        std::string nonTieInfo;
        for (UINT y = 0; y < h; ++y) {
            for (UINT x = 0; x < 254u; ++x) {
                const std::size_t idx = std::size_t(y) * w + x;
                if (hwZ[idx] != swTieZA[idx]) ++nonTieZDiff;
                bool gt1 = false;
                for (int ch = 0; ch < 4; ++ch) {
                    const int da = int((hwRgb[idx] >> (ch * 8)) & 0xFFu);
                    const int db = int((swTieA[idx] >> (ch * 8)) & 0xFFu);
                    if (std::abs(da - db) > 1) gt1 = true;
                }
                if (gt1) {
                    if (nonTieRgbGt1 < 8u) {
                        char buf[96];
                        std::snprintf(buf, sizeof(buf), " (%u,%u) hw=%08X sw=%08X", x, y, hwRgb[idx], swTieA[idx]);
                        nonTieInfo += buf;
                    }
                    ++nonTieRgbGt1;
                }
                if (swTieZA[idx] > 0.f && x >= 238u && x < 248u) ++overflowHits;
            }
        }
        INFO(nonTieInfo);
        CHECK(nonTieZDiff == 0u);
        CHECK(nonTieRgbGt1 == 0u);
        CHECK(overflowHits > 10u);

        // Buffer lifecycle switches on one renderer with Hi-Z enabled: {HW, SW-unmasked, SW-masked, SW-unmasked, SW-masked, HW}.
        s.enableHiZ = true;
        struct ModeStep { bool sw; bool masked; };
        for (ModeStep step : { ModeStep{false, false}, ModeStep{true, false}, ModeStep{true, true},
                               ModeStep{true, false}, ModeStep{true, true}, ModeStep{false, false} }) {
            s.softwareRaster = step.sw;
            s.softwareRasterMasked = step.masked;
            const auto st = RenderAndRead(*r, camera, s, 2);
            CHECK(st.OverflowFlags() == 0u);
            CHECK(r->UsingMaskedSoftwareRaster() == (step.sw && step.masked));
            if (step.sw && !step.masked) CHECK(st.raw[kStatSoftwareClusters] == 1u);
            if (step.sw && step.masked) CHECK(st.raw[kStatSoftwareClusters] == 7u);
            if (!step.sw) CHECK(st.raw[kStatSoftwareClusters] == 0u);
            REQUIRE(r->ReadbackColorRgba8(swRgb));
            REQUIRE(r->ReadbackDepth(swZ));
            if (step.sw && step.masked) {
                CHECK(swRgb == swTieA);
                CHECK(swZ == swTieZA);
            } else {
                CHECK(ImageMismatch(hwRgb, swRgb, 1) == 0.0);
                CheckRasterDepth(hwZ, swZ);
            }
        }
    }

    // Sub-check C: mipped normal atlas sampler parity (H-A), near LeafAnisotropic + finerNeedles (H-B),
    // forward NANITE_GBUFFER [1] (M-C), native NANITE_MATERIAL [2], and tilted single-sided s3 vs s1.
    {
        ComPtr<ID3D11Device> dev = RasterTestDevice();
        ComPtr<ID3D11DeviceContext> ctx;
        dev->GetImmediateContext(&ctx);
        ctx->ClearState();
        constexpr UINT w = 480, h = 270;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        D3D11NaniteRenderer renderer;
        std::string error;
        REQUIRE(renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &error));
        renderer.SetMaterialDetail(true, false, 2u);

        // 7-mip diffuse atlas (slice 0: white, slice 1: mips 0..1 solid, slice 2: mips 0..2 solid).
        D3D11_TEXTURE2D_DESC diffDesc{};
        diffDesc.Width = diffDesc.Height = 64;
        diffDesc.MipLevels = 7;
        diffDesc.ArraySize = 3;
        diffDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        diffDesc.SampleDesc.Count = 1;
        diffDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        std::vector<std::uint32_t> diffData[3][7];
        D3D11_SUBRESOURCE_DATA diffInit[21]{};
        for (unsigned mip = 0; mip < 7; ++mip) {
            const auto size = 64u >> mip;
            const std::uint32_t rgb = (mip * 40u) | ((6u - mip) * 40u << 8) | (90u << 16);
            diffData[0][mip].assign(size * size, 0xFFFFFFFFu);
            diffData[1][mip].assign(size * size, rgb | ((mip <= 1u ? 255u : 0u) << 24));
            diffData[2][mip].assign(size * size, rgb | ((mip <= 2u ? 255u : 0u) << 24));
            for (unsigned sl = 0; sl < 3; ++sl)
                diffInit[sl * 7 + mip] = {diffData[sl][mip].data(), size * 4, 0};
        }
        ComPtr<ID3D11Texture2D> diffTex;
        ComPtr<ID3D11ShaderResourceView> diffSrv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&diffDesc, diffInit, &diffTex)));
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(diffTex.Get(), nullptr, &diffSrv)));

        // 7-mip normal atlas (slice 0: neutral, slice 1: distinct tangent-space XY per mip).
        D3D11_TEXTURE2D_DESC normDesc = diffDesc;
        normDesc.ArraySize = 2;
        std::vector<std::uint32_t> normData[2][7];
        D3D11_SUBRESOURCE_DATA normInit[14]{};
        constexpr std::uint32_t normXY[7][2] = {
            {220u, 128u}, {128u, 220u}, {36u, 128u}, {128u, 36u}, {210u, 210u}, {46u, 210u}, {210u, 46u}
        };
        for (unsigned mip = 0; mip < 7; ++mip) {
            const auto size = 64u >> mip;
            normData[0][mip].assign(size * size, 128u | (128u << 8) | (255u << 16) | (255u << 24));
            normData[1][mip].assign(size * size, normXY[mip][0] | (normXY[mip][1] << 8) | (255u << 16) | (255u << 24));
            for (unsigned sl = 0; sl < 2; ++sl)
                normInit[sl * 7 + mip] = {normData[sl][mip].data(), size * 4, 0};
        }
        ComPtr<ID3D11Texture2D> normTex;
        ComPtr<ID3D11ShaderResourceView> normSrv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&normDesc, normInit, &normTex)));
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(normTex.Get(), nullptr, &normSrv)));

        renderer.SetDiffuseAtlas(diffSrv.Get());
        renderer.SetNormalAtlas(normSrv.Get());

        Scene scene;
        auto makeTiledAsset = [&](std::uint32_t flags, bool checkCanopy) {
            auto& asset = scene.assets.emplace_back();
            auto& m = asset.materials.emplace_back();
            m.flags = flags;
            m.alphaThreshold = 0.5f;
            m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = m.baseColor[3] = 1.f;
            for (float z : {-240.f, 240.f})
                for (float x : {-240.f, 240.f})
                    MakeRasterGrid(asset, 240.f, false, x, z);
            for (auto& c : asset.clusters) {
                c.aabbMin[1] = -10.f;
                c.aabbMax[1] = 10.f;
            }
            asset.aabbMin[0] = -480.f; asset.aabbMin[1] = -10.f; asset.aabbMin[2] = -480.f;
            asset.aabbMax[0] =  480.f; asset.aabbMax[1] =  10.f; asset.aabbMax[2] =  480.f;
            asset.boundingSphere[0] = asset.boundingSphere[1] = asset.boundingSphere[2] = 0.f;
            asset.boundingSphere[3] = 700.f;
            for (auto& v : asset.vertices) {
                v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.25f);
                v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
            }
            if (checkCanopy) {
                const auto canopy = TreeCanopy::Measure(asset);
                REQUIRE(canopy.density > 0.f);
                for (auto& v : asset.vertices)
                    v.aux = canopy.Encode(v.pos[0], v.pos[1], v.pos[2], v.aux);
            }
        };
        constexpr auto kLeafFlags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        makeTiledAsset(kLeafFlags, true);             // Asset 0: grazing near tree leaf (slice 1)
        makeTiledAsset(kMaterialFlagAlphaTest, false); // Asset 1: grazing single-sided cutout (slice 2, s3)
        makeTiledAsset(kLeafFlags, true);             // Asset 2: face-on near tree leaf (slice 2)
        scene.assetDiffuseSlices = { {1}, {2}, {2} };
        scene.assetNormalSlices = { {1}, {1}, {1} };

        auto inst0 = PlaceInstance(0, -3200.f, 0.f, 0.f, -0.70f, 1.f);
        inst0.treePlacement = true;
        auto inst1 = PlaceInstance(1, 3200.f, 0.f, 0.f, 0.70f, 1.f);
        auto inst2 = PlaceInstance(2, 0.f, 0.f, 0.f, 0.f, 1.f);
        inst2.treePlacement = true;
        scene.instances.push_back(inst0);
        scene.instances.push_back(inst1);
        scene.instances.push_back(inst2);
        REQUIRE(UploadScene(renderer, scene, &error));

        std::array<SimTarget, 8> surfaces;
        for (std::size_t i = 0; i < surfaces.size(); ++i)
            surfaces[i] = MakeColorTarget(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
        const auto depth = MakeDepthTarget(dev.Get(), w, h);

        ExternalRenderParams p;
        p.rtWidth = w;
        p.rtHeight = h;
        p.viewport = {0, 0, float(w), float(h), 0, 1};
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
        const auto proj = XMMatrixPerspectiveFovRH(XM_PI / 3.f, float(w) / h, 10.f, 50000.f);
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {0.f, -6600.f, 0.f};
        p.view = Store(view);
        p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = Store(view * proj);
        p.projY = XMVectorGetY(proj.r[1]);
        p.zNear = 10.f;
        p.zFar = 50000.f;
        p.sunDir = {0.f, 0.8f, 0.6f};
        p.sunColor = {1.f, 0.95f, 0.85f};
        p.skyAmbient = {0.3f, 0.35f, 0.45f};
        p.groundAmbient = {0.15f, 0.12f, 0.10f};
        p.mainRTV = surfaces[0].rtv.Get();
        p.normalRTV = surfaces[1].rtv.Get();
        p.skyrimDSV = depth.dsv.Get();
        p.skyrimDepthSRV = depth.srv.Get();
        p.nativeLighting = nullptr;
        p.nativeDetail = true;
        p.finerNeedles = true;
        p.smoothCellHandoff = true;
        p.enableGrass = false;
        p.enableHiZ = false;

        auto renderPass = [&](bool sw, std::size_t mrtCount, std::vector<float>& outZ,
                              std::array<std::vector<std::uint32_t>, 8>& outMrt) {
            const float clear[]{.125f, .25f, .5f, .5f};
            for (std::size_t i = 0; i < mrtCount; ++i) ctx->ClearRenderTargetView(surfaces[i].rtv.Get(), clear);
            ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
            p.softwareRaster = sw;
            p.softwareRasterMasked = sw;
            p.forceSm5Raster = true;
            ++p.mainFrameNumber;
            renderer.InvalidateHiZHistory();
            REQUIRE(renderer.RenderIntoExternalTargets(p));
            const auto st = renderer.ReadbackLastFrameStats();
            REQUIRE(st.valid);
            REQUIRE(st.OverflowFlags() == 0u);
            REQUIRE(renderer.ReadbackDepth(outZ));
            for (std::size_t i = 0; i < mrtCount; ++i)
                outMrt[i] = ReadTexels32(dev.Get(), ctx.Get(), surfaces[i].tex.Get());
            return st;
        };

        auto measureFp16 = [&](const std::vector<float>& refZ, const std::vector<std::uint32_t>& refTex,
                               const std::vector<std::uint32_t>& gotTex) {
            float maxDiff = 0.f;
            double sumDiff = 0.0;
            std::size_t count = 0u;
            for (std::size_t px = 0; px < refZ.size(); ++px) {
                if (refZ[px] <= 0.f) continue;
                for (int ch = 0; ch < 4; ++ch) {
                    const float d = std::abs(HalfAt(refTex, px, ch) - HalfAt(gotTex, px, ch));
                    maxDiff = std::max(maxDiff, d);
                    sumDiff += d;
                    ++count;
                }
            }
            return std::pair{maxDiff, count ? static_cast<float>(sumDiff / count) : 0.f};
        };

        // Pass 1: Forward NANITE_GBUFFER (m_psVisResolveMasked[1], covers M-C + H-A + H-B + s3).
        std::vector<float> hwZ, swZ, fnOffZ, detOffZ;
        std::array<std::vector<std::uint32_t>, 8> hwMrt, swMrt, fnOffMrt, detOffMrt;
        REQUIRE(renderPass(false, 2u, hwZ, hwMrt).raw[kStatSoftwareClusters] == 0u);
        REQUIRE(renderPass(true, 2u, swZ, swMrt).raw[kStatSoftwareClusters] == 12u);
        std::size_t leftHits = 0u, centerHits = 0u, rightHits = 0u, hitMissDiffs = 0u;
        for (UINT y = 0; y < h; ++y) {
            for (UINT x = 0; x < w; ++x) {
                const std::size_t px = std::size_t(y) * w + x;
                if ((hwZ[px] > 0.f) != (swZ[px] > 0.f)) ++hitMissDiffs;
                if (hwZ[px] <= 0.f) continue;
                if (x < w / 3u) ++leftHits;
                else if (x < 2u * w / 3u) ++centerHits;
                else ++rightHits;
            }
        }
        CAPTURE(leftHits, centerHits, rightHits, hitMissDiffs);
        CHECK(leftHits > 50u);
        CHECK(centerHits > 50u);
        CHECK(rightHits > 50u);
        CHECK(hitMissDiffs == 0u);
        {
            std::size_t worstIdx = 0u;
            std::uint32_t centerMaxUlp = 0u, tiltedMaxUlp = 0u;
            for (UINT y = 0; y < h; ++y) {
                for (UINT x = 0; x < w; ++x) {
                    const std::size_t px = std::size_t(y) * w + x;
                    if (hwZ[px] <= 0.f && swZ[px] <= 0.f) continue;
                    const std::uint32_t ua = FloatOrderedUInt(hwZ[px]);
                    const std::uint32_t ub = FloatOrderedUInt(swZ[px]);
                    const std::uint32_t ulp = ua > ub ? ua - ub : ub - ua;
                    if (x >= w / 3u && x < 2u * w / 3u) {
                        centerMaxUlp = std::max(centerMaxUlp, ulp);
                    } else if (ulp > tiltedMaxUlp) {
                        tiltedMaxUlp = ulp;
                        worstIdx = px;
                    }
                }
            }
            CAPTURE(centerMaxUlp, tiltedMaxUlp, worstIdx % w, worstIdx / w, hwZ[worstIdx], swZ[worstIdx]);
            CHECK(centerMaxUlp <= 1u);
            CHECK(tiltedMaxUlp <= 4u);
        }
        for (std::size_t i = 0; i < 2u; ++i) {
            const auto [maxDiff, meanDiff] = measureFp16(hwZ, hwMrt[i], swMrt[i]);
            CAPTURE(i, maxDiff, meanDiff);
            CHECK(maxDiff < 0.025f);
            CHECK(meanDiff < 0.003f);
        }

        // Negative control 1: finerNeedles = false drops Asset 0 (left) to 0 hits and shifts Asset 2 (center) color.
        p.finerNeedles = false;
        p.nativeDetail = true;
        REQUIRE(renderPass(true, 2u, fnOffZ, fnOffMrt).raw[kStatSoftwareClusters] == 12u);
        {
            std::size_t fnLeftHits = 0u;
            float centerColorDiff = 0.f;
            for (UINT y = 0; y < h; ++y) {
                for (UINT x = 0; x < w; ++x) {
                    const std::size_t px = std::size_t(y) * w + x;
                    if (x < w / 3u && fnOffZ[px] > 0.f) ++fnLeftHits;
                    if (x >= w / 3u && x < 2u * w / 3u && hwZ[px] > 0.f) {
                        for (int ch = 0; ch < 3; ++ch)
                            centerColorDiff = std::max(centerColorDiff, std::abs(HalfAt(swMrt[0], px, ch) - HalfAt(fnOffMrt[0], px, ch)));
                    }
                }
            }
            CAPTURE(fnLeftHits, centerColorDiff);
            CHECK(fnLeftHits == 0u);
            CHECK(centerColorDiff > 0.015f);
        }

        // The full-mip bias keeps the left cutout even without anisotropy.
        // Disabling native detail still removes the center normal map.
        p.nativeDetail = false;
        p.finerNeedles = true;
        REQUIRE(renderPass(true, 2u, detOffZ, detOffMrt).raw[kStatSoftwareClusters] == 12u);
        {
            std::size_t detLeftHits = 0u;
            float centerNormDiff = 0.f;
            for (UINT y = 0; y < h; ++y) {
                for (UINT x = 0; x < w; ++x) {
                    const std::size_t px = std::size_t(y) * w + x;
                    if (x < w / 3u && detOffZ[px] > 0.f) ++detLeftHits;
                    if (x >= w / 3u && x < 2u * w / 3u && hwZ[px] > 0.f) {
                        for (int ch = 0; ch < 3; ++ch)
                            centerNormDiff = std::max(centerNormDiff, std::abs(HalfAt(swMrt[1], px, ch) - HalfAt(detOffMrt[1], px, ch)));
                    }
                }
            }
            CAPTURE(detLeftHits, centerNormDiff);
            CHECK(detLeftHits == leftHits);
            CHECK(centerNormDiff > 0.05f);
        }
        p.nativeDetail = true;
        p.finerNeedles = true;

        // Pass 2: Native lighting NANITE_MATERIAL (m_psVisResolveMasked[2], covers H-A + H-B).
        TempDir host("snan_sw_masked_leaf_detail");
        WriteTestHostShaders(host.path / "Common");
        {
            const auto sharedPath = host.path / "Common/SharedData.hlsli";
            std::string sharedHlsl;
            {
                std::ifstream in(sharedPath);
                REQUIRE(in.good());
                sharedHlsl.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            }
            const std::string oldDir = "float3 GetDirectionalLighting() { return 0; }";
            const auto pos = sharedHlsl.find(oldDir);
            REQUIRE(pos != std::string::npos);
            sharedHlsl.replace(pos, oldDir.size(), "float3 GetDirectionalLighting() { return float3(1, 1, 1); }");
            std::ofstream out(sharedPath, std::ios::trunc);
            out << sharedHlsl;
            REQUIRE(out.good());
        }
        const bool nativeLoaded = renderer.LoadNativeLighting(std::filesystem::path(PROJECT_ROOT) / "src/viewer", host.path, &error);
        INFO(error);
        REQUIRE(nativeLoaded);
        NativeLightingInputs native;
        for (std::size_t i = 0; i < surfaces.size(); ++i)
            native.targets[i] = surfaces[i].rtv.Get();
        float shared[37 * 4]{};
        shared[0] = 0.f; shared[1] = 0.8f; shared[2] = 0.6f;
        const D3D11_BUFFER_DESC cbDesc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        const D3D11_SUBRESOURCE_DATA cbData{shared, 0, 0};
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&cbDesc, &cbData, &native.constants[5])));
        p.nativeLighting = &native;
        p.normalRTV = nullptr;

        REQUIRE(renderPass(false, 8u, hwZ, hwMrt).raw[kStatSoftwareClusters] == 0u);
        REQUIRE(renderPass(true, 8u, swZ, swMrt).raw[kStatSoftwareClusters] == 12u);
        std::size_t matHitMissDiffs = 0u;
        for (std::size_t px = 0; px < hwZ.size(); ++px)
            if ((hwZ[px] > 0.f) != (swZ[px] > 0.f)) ++matHitMissDiffs;
        CHECK(matHitMissDiffs == 0u);
        {
            std::size_t worstIdx = 0u;
            std::uint32_t centerMaxUlp = 0u, tiltedMaxUlp = 0u;
            for (UINT y = 0; y < h; ++y) {
                for (UINT x = 0; x < w; ++x) {
                    const std::size_t px = std::size_t(y) * w + x;
                    if (hwZ[px] <= 0.f && swZ[px] <= 0.f) continue;
                    const std::uint32_t ua = FloatOrderedUInt(hwZ[px]);
                    const std::uint32_t ub = FloatOrderedUInt(swZ[px]);
                    const std::uint32_t ulp = ua > ub ? ua - ub : ub - ua;
                    if (x >= w / 3u && x < 2u * w / 3u) {
                        centerMaxUlp = std::max(centerMaxUlp, ulp);
                    } else if (ulp > tiltedMaxUlp) {
                        tiltedMaxUlp = ulp;
                        worstIdx = px;
                    }
                }
            }
            CAPTURE(centerMaxUlp, tiltedMaxUlp, worstIdx % w, worstIdx / w, hwZ[worstIdx], swZ[worstIdx]);
            CHECK(centerMaxUlp <= 1u);
            CHECK(tiltedMaxUlp <= 4u);
        }
        for (std::size_t i = 0; i < surfaces.size(); ++i) {
            const auto [maxDiff, meanDiff] = measureFp16(hwZ, hwMrt[i], swMrt[i]);
            CAPTURE(i, maxDiff, meanDiff);
            CHECK(maxDiff < 0.025f);
            CHECK(meanDiff < 0.003f);
        }
        ctx->ClearState();
    }
}

TEST_CASE("Track 8 M1: SW_MASKED dual-queue parity, overflow safety, off-thread shader prep, and hybrid BVH with D3D11 Debug Layer",
          "[stage1][gpu][sw-masked][gpu-bvh][debug-layer][track8-m1]")
{
    constexpr UINT w = 128, h = 128;

    // Build a mixed scene with BOTH small opaque micro-clusters (lower half of SwSurvivors) AND
    // small alpha-tested masked foliage micro-clusters (upper half of SwSurvivors) + a checkerboard diffuse atlas.
    auto makeMicroGrid = [&](std::uint32_t matFlags, float r, float g, float b, float xOff, float yDist, float zOff) {
        SnanAsset a;
        a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
        SnanMaterialRecord m;
        m.flags = matFlags | kMaterialFlagVertexColor;
        m.baseColor[0] = r; m.baseColor[1] = g; m.baseColor[2] = b; m.baseColor[3] = 1.0f;
        m.alphaThreshold = (matFlags & kMaterialFlagAlphaTest) ? 0.5f : 0.0f;
        a.materials.push_back(m);

        constexpr int cells = 4; // 25 verts, 32 tris (fits <= 64 verts, <= 128 tris -> SW raster eligible)
        const float halfW = 3.2f;
        for (int j = 0; j <= cells; ++j) {
            for (int i = 0; i <= cells; ++i) {
                const float u = float(i) / float(cells);
                const float v = float(j) / float(cells);
                SnanGpuVertex vert{};
                vert.pos[0] = (u - 0.5f) * 2.0f * halfW;
                vert.pos[1] = 0.0f;
                vert.pos[2] = (v - 0.5f) * 2.0f * halfW;
                vert.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
                vert.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
                vert.uvHalf = PackHalf2(u, v);
                vert.colorRgba8 = 0xFFFFFFFFu;
                a.vertices.push_back(vert);
            }
        }
        for (int j = 0; j < cells; ++j) {
            for (int i = 0; i < cells; ++i) {
                const std::uint32_t v0 = static_cast<std::uint32_t>(j * (cells + 1) + i);
                const std::uint32_t v1 = v0 + 1u;
                const std::uint32_t v2 = v0 + static_cast<std::uint32_t>(cells + 1);
                const std::uint32_t v3 = v2 + 1u;
                a.packedTriangles.push_back(v0 | (v1 << 8) | (v2 << 16));
                a.packedTriangles.push_back(v1 | (v3 << 8) | (v2 << 16));
            }
        }
        SnanGpuCluster c{};
        c.radius = halfW * 1.5f;
        c.aabbMin[0] = -halfW; c.aabbMin[1] = -0.5f; c.aabbMin[2] = -halfW;
        c.aabbMax[0] = halfW; c.aabbMax[1] = 0.5f; c.aabbMax[2] = halfW;
        c.refinedGroup = -1; c.parentGroup = 0;
        c.packedCounts = PackClusterCounts(static_cast<std::uint16_t>(a.vertices.size()),
                                           static_cast<std::uint16_t>(a.packedTriangles.size()));
        c.packedMeta = PackClusterMeta(0u, 0u, (matFlags & kMaterialFlagDoubleSided) ? kClusterFlagDoubleSided : 0u);
        c.packedCone = 0x7F000000u;
        a.clusters.push_back(c);
        SnanGpuGroup grp{};
        grp.radius = c.radius; grp.error = 1.0e20f; grp.clusterCount = 1u;
        a.groups.push_back(grp);
        SnanSubmeshRecord sm{};
        sm.groupCount = 1u; sm.clusterCount = 1u; sm.levelCount = 1u;
        std::copy_n(c.aabbMin, 3, sm.aabbMin);
        std::copy_n(c.aabbMax, 3, sm.aabbMax);
        a.submeshes.push_back(sm);
        std::copy_n(c.aabbMin, 3, a.aabbMin);
        std::copy_n(c.aabbMax, 3, a.aabbMax);
        a.boundingSphere[3] = c.radius;
        (void)xOff; (void)yDist; (void)zOff;
        return a;
    };

    const auto opaqueMicro = makeMicroGrid(kMaterialFlagDoubleSided, 0.85f, 0.25f, 0.20f, 0.f, 0.f, 0.f);
    const auto maskedMicro = makeMicroGrid(kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage,
                                           0.20f, 0.85f, 0.30f, 0.f, 0.f, 0.f);

    // 1. D3D11 Debug Layer check on dual-queue SW_MASKED (opaque + masked) AND off-thread shader prep + stale gen rejection.
    {
        ComPtr<ID3D11Device> dev;
        ComPtr<ID3D11DeviceContext> ctx;
        test::MakeDevice(dev, ctx, D3D11_CREATE_DEVICE_DEBUG);

        // 2-slice RGBA8 diffuse atlas: slice 0 white, slice 1 crisp 2x2 alpha cutout checkerboard.
        constexpr UINT texSide = 16u;
        std::vector<std::uint32_t> slice0(texSide * texSide, 0xFFFFFFFFu);
        std::vector<std::uint32_t> slice1(texSide * texSide, 0x00000000u);
        for (UINT y = 0; y < texSide; ++y) {
            for (UINT x = 0; x < texSide; ++x) {
                const bool keep = ((x / 8u) + (y / 8u)) % 2u == 0u;
                slice1[y * texSide + x] = keep ? 0xFFFFFFFFu : 0x00FFFFFFu;
            }
        }
        D3D11_TEXTURE2D_DESC td{};
        td.Width = td.Height = texSide;
        td.MipLevels = 1u; td.ArraySize = 2u; td.SampleDesc.Count = 1u;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA initData[2]{
            { slice0.data(), texSide * 4u, 0u },
            { slice1.data(), texSide * 4u, 0u }
        };
        ComPtr<ID3D11Texture2D> atlasTex;
        ComPtr<ID3D11ShaderResourceView> atlasSrv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, initData, &atlasTex)));
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(atlasTex.Get(), nullptr, &atlasSrv)));

        D3D11_TEXTURE2D_DESC rtDesc{};
        rtDesc.Width = w; rtDesc.Height = h; rtDesc.MipLevels = 1u; rtDesc.ArraySize = 1u; rtDesc.SampleDesc.Count = 1u;
        rtDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        rtDesc.BindFlags = D3D11_BIND_RENDER_TARGET;
        ComPtr<ID3D11Texture2D> colorTex, stagingTex, depthTex;
        ComPtr<ID3D11RenderTargetView> rtv;
        ComPtr<ID3D11DepthStencilView> dsv;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&rtDesc, nullptr, &colorTex)));
        REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(colorTex.Get(), nullptr, &rtv)));
        rtDesc.BindFlags = 0u; rtDesc.Usage = D3D11_USAGE_STAGING; rtDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&rtDesc, nullptr, &stagingTex)));
        D3D11_TEXTURE2D_DESC dsDesc{};
        dsDesc.Width = w; dsDesc.Height = h; dsDesc.MipLevels = 1u; dsDesc.ArraySize = 1u; dsDesc.SampleDesc.Count = 1u;
        dsDesc.Format = DXGI_FORMAT_D32_FLOAT;
        dsDesc.BindFlags = D3D11_BIND_DEPTH_STENCIL;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&dsDesc, nullptr, &depthTex)));
        REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(depthTex.Get(), nullptr, &dsv)));

        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w; cfg.height = h;
        cfg.visibilityOnly = true;
        cfg.gpuBvhCull = true;
        cfg.gpuBvhMinClusters = 64u;
        std::string err;
        REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
        r.SetAllowSyncSwRasterCompile(false);
        r.SetDiffuseAtlas(atlasSrv.Get(), nullptr);

        const std::array<std::uint32_t, 1> sliceOne{ 1u };
        const auto aOp = r.AddAsset(opaqueMicro);
        const auto aMk = r.AddAsset(maskedMicro, sliceOne);
        for (int i = 0; i < 4; ++i) {
            XMFLOAT4X4 mOp{}, mMk{};
            XMStoreFloat4x4(&mOp, XMMatrixTranslation(-10.0f + float(i) * 4.0f, 180.0f, 5.0f));
            XMStoreFloat4x4(&mMk, XMMatrixTranslation(-10.0f + float(i) * 4.0f, 180.0f, -5.0f));
            r.AddInstance(aOp, mOp);
            r.AddInstance(aMk, mMk);
        }
        REQUIRE(r.CommitScene(&err));

        ExternalRenderParams ep{};
        ep.viewport = { 0.f, 0.f, float(w), float(h), 0.f, 1.f };
        ep.rtWidth = w; ep.rtHeight = h;
        ep.mainRTV = rtv.Get(); ep.skyrimDSV = dsv.Get();
        ep.zNear = 10.f; ep.zFar = 2000.f; ep.projY = 1.73205f;
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
        XMStoreFloat4x4(&ep.viewProj, view * XMMatrixPerspectiveFovRH(XM_PI / 3.0f, 1.0f, ep.zNear, ep.zFar));
        ep.viewProjUnjittered = ep.prevViewProj = ep.prevViewProjUnjittered = ep.viewProj;
        ep.enableHiZ = false; ep.enableBackfaceCone = false;
        ep.gpuBvhCull = true; ep.gpuBvhMinClusters = 64u;
        ep.sunDir = { 0.f, -0.7f, 0.7f }; ep.sunColor = { 1.f, 1.f, 1.f };
        ep.skyAmbient = ep.groundAmbient = { 0.35f, 0.35f, 0.35f };

        auto drawRead = [&](bool sw, bool masked, std::vector<std::uint32_t>& outPx) {
            const float bg[4] = { 0.f, 0.f, 0.f, 1.f };
            ctx->ClearRenderTargetView(rtv.Get(), bg);
            ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0u);
            ep.softwareRaster = sw;
            ep.softwareRasterMasked = masked;
            ep.forceSm5Raster = true;
            ++ep.mainFrameNumber;
            REQUIRE(r.RenderIntoExternalTargets(ep));
            ctx->CopyResource(stagingTex.Get(), colorTex.Get());
            D3D11_MAPPED_SUBRESOURCE map{};
            REQUIRE(SUCCEEDED(ctx->Map(stagingTex.Get(), 0, D3D11_MAP_READ, 0, &map)));
            outPx.resize(std::size_t(w) * h);
            for (UINT y = 0; y < h; ++y) {
                std::memcpy(&outPx[std::size_t(y) * w], static_cast<const char*>(map.pData) + y * map.RowPitch, w * 4u);
            }
            ctx->Unmap(stagingTex.Get(), 0);
            return r.ReadbackLastFrameStats();
        };

        // While sync compile is disabled and off-thread shaders aren't installed yet, SW_MASKED stays cleanly inactive.
        std::vector<std::uint32_t> hwPx, pendingPx, swMaskedPx;
        const auto hwSt = drawRead(false, false, hwPx);
        CHECK(hwSt.DrawnClusters() == 8u);
        const auto pendSt = drawRead(true, true, pendingPx);
        CHECK_FALSE(r.UsingMaskedSoftwareRaster());
        CHECK(pendSt.raw[kStatSoftwareClusters] == 4u); // only 4 opaque micro-clusters ran SW

        // Off-thread preparation + stale generation rejection + real install.
        auto stalePrep = D3D11NaniteRenderer::PrepareSwRasterShadersOffThread(
            dev.Get(), r.ShaderDir(), r.ActiveConfig(), true, true, r.ShaderReloadGeneration() + 99u, &err);
        REQUIRE(stalePrep != nullptr);
        CHECK_FALSE(r.InstallPreparedSwRasterShaders(*stalePrep, &err));
        CHECK_FALSE(r.HasSoftwareMaskedShaders());

        auto goodPrep = D3D11NaniteRenderer::PrepareSwRasterShadersOffThread(
            dev.Get(), r.ShaderDir(), r.ActiveConfig(), true, true, r.ShaderReloadGeneration(), &err);
        REQUIRE(goodPrep != nullptr);
        REQUIRE(r.InstallPreparedSwRasterShaders(*goodPrep, &err));
        CHECK(r.HasSoftwareMaskedShaders());
        CHECK(r.HasNvapiProbeComplete());

        // Now BOTH 4 opaque (lower half) AND 4 masked (upper half) micro-clusters run SW with 0 debug messages!
        const auto swSt = drawRead(true, true, swMaskedPx);
        CHECK(r.UsingMaskedSoftwareRaster());
        CHECK(swSt.OverflowFlags() == 0u);
        CHECK(swSt.raw[kStatSoftwareClusters] == 8u);
        std::size_t diffPx = 0u;
        for (std::size_t i = 0; i < hwPx.size(); ++i) {
            int maxC = 0;
            for (int c = 0; c < 3; ++c) {
                maxC = std::max(maxC, std::abs(int((hwPx[i] >> (c * 8)) & 0xFFu) - int((swMaskedPx[i] >> (c * 8)) & 0xFFu)));
            }
            if (maxC > 2) ++diffPx;
        }
        CHECK(diffPx == 0u);
        for (const auto& message : r.DrainDebugMessages()) FAIL_CHECK(message);

        // Single-threaded D3D11 device bytecode fallback check for PrepareSwRasterShadersOffThread.
        {
            ComPtr<ID3D11Device> stDev;
            ComPtr<ID3D11DeviceContext> stCtx;
            REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr,
                                                D3D11_CREATE_DEVICE_SINGLETHREADED, nullptr, 0,
                                                D3D11_SDK_VERSION, &stDev, nullptr, &stCtx)));
            D3D11NaniteRenderer stR;
            REQUIRE(stR.InitializeExternal(stDev.Get(), stCtx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
            stR.SetAllowSyncSwRasterCompile(false);
            auto stPrep = D3D11NaniteRenderer::PrepareSwRasterShadersOffThread(
                stDev.Get(), stR.ShaderDir(), stR.ActiveConfig(), true, true, stR.ShaderReloadGeneration(), &err);
            REQUIRE(stPrep != nullptr);
            REQUIRE(stR.InstallPreparedSwRasterShaders(*stPrep, &err));
            CHECK(stR.HasSoftwareMaskedShaders());
        }

        // Per-queue SW_MASKED survivor overflow guard (Opus M5): survivorCapacity=2 with 4 opaque + 4 masked clusters
        // must set OVERFLOW_SURVIVORS cleanly with zero cross-half corruption and zero D3D11 Debug Layer messages.
        {
            D3D11NaniteRenderer ovR;
            RendererConfig ovCfg = cfg;
            ovCfg.survivorCapacity = 2u;
            REQUIRE(ovR.InitializeExternal(dev.Get(), ctx.Get(), ovCfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
            ovR.SetDiffuseAtlas(atlasSrv.Get(), nullptr);
            const auto oOp = ovR.AddAsset(opaqueMicro);
            const auto oMk = ovR.AddAsset(maskedMicro, sliceOne);
            for (int i = 0; i < 4; ++i) {
                XMFLOAT4X4 mOp{}, mMk{};
                XMStoreFloat4x4(&mOp, XMMatrixTranslation(-10.0f + float(i) * 4.0f, 180.0f, 5.0f));
                XMStoreFloat4x4(&mMk, XMMatrixTranslation(-10.0f + float(i) * 4.0f, 180.0f, -5.0f));
                ovR.AddInstance(oOp, mOp);
                ovR.AddInstance(oMk, mMk);
            }
            REQUIRE(ovR.CommitScene(&err));
            ep.softwareRaster = true;
            ep.softwareRasterMasked = true;
            ep.forceSm5Raster = true;
            ++ep.mainFrameNumber;
            REQUIRE(ovR.RenderIntoExternalTargets(ep));
            const auto ovSt = ovR.ReadbackLastFrameStats();
            REQUIRE(ovSt.valid);
            CHECK((ovSt.OverflowFlags() & 4u) != 0u); // OVERFLOW_SURVIVORS set fail-closed!
            for (const auto& message : ovR.DrainDebugMessages()) FAIL_CHECK(message);
        }

        ctx->ClearState();
    }
}
