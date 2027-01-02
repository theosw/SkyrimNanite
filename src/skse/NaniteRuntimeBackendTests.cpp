#include "NaniteRuntimeBackend.h"
#include "CellWaterHeight.h"
#include "PhotoControls.h"
#include "SeasonTracker.h"
#include "ParentUpdates.h"
#include "viewer/ReplayFrame.h"
#include "viewer/NativeNearShadows.h"
#include "viewer/StandaloneD3D11.h"
#include "world/ParentTestCases.h"
#include "../../tests/TestHostShaders.inl"
#include <limits>
#include "pipeline/WorldCooker.h"
#include "pipeline/ProfileSources.h"
#include "world/Mo2Profile.h"
#include "pipeline/LandscapeMaterials.h"
#include "pipeline/BinaryFile.h"
#include "world/AnimationCatalog.h"
#include <format>
#include <DirectXPackedVector.h>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <random>
#include <spdlog/sinks/ringbuffer_sink.h>
#include <spdlog/spdlog.h>
#include <thread>

using namespace snan::skse;
using namespace DirectX;
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

namespace {
void CheckBackendDebugMessages(ID3D11Device* device) {
    ComPtr<ID3D11InfoQueue> queue;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&queue)))) return;
    D3D11_MESSAGE_SEVERITY levels[]{D3D11_MESSAGE_SEVERITY_CORRUPTION, D3D11_MESSAGE_SEVERITY_ERROR,
                                    D3D11_MESSAGE_SEVERITY_WARNING};
    D3D11_INFO_QUEUE_FILTER filter{};
    filter.AllowList.NumSeverities = ARRAYSIZE(levels);
    filter.AllowList.pSeverityList = levels;
    REQUIRE(SUCCEEDED(queue->PushRetrievalFilter(&filter)));
    CHECK(queue->GetNumStoredMessagesAllowedByRetrievalFilter() == 0);
    queue->PopRetrievalFilter();
}

XMFLOAT4X4 Store(FXMMATRIX m) {
    XMFLOAT4X4 f;
    XMStoreFloat4x4(&f, m);
    return f;
}

// Skyrim-style camera: camera-relative row-vector matrices, standard Z, posAdjust = eye.
void FillCamera(SkyrimFrameSnapshot& f, XMFLOAT3 eye, XMFLOAT3 target, float aspect) {
    const XMVECTOR forward = XMVector3Normalize(XMVectorSubtract(XMLoadFloat3(&target), XMLoadFloat3(&eye)));
    const XMMATRIX view = XMMatrixLookToRH(XMVectorZero(), forward, XMVectorSet(0, 0, 1, 0));
    const XMMATRIX proj = XMMatrixPerspectiveFovRH(1.2f, aspect, 15.0f, 353840.0f);
    f.viewMat = Store(view);
    f.projMat = Store(proj);
    f.viewProjMat = f.viewProjUnjittered = f.prevViewProjUnjittered = Store(view * proj);
    f.posAdjust = f.prevPosAdjust = eye;
    f.viewNear = 15.0f;
    f.viewFar = 353840.0f;
}
} // namespace

TEST_CASE("Live quest visibility fails closed and expires independently of ordinary parent fallback", "[parents][quest-tree]") {
    using namespace snan::viewer;
    using namespace std::chrono_literals;
    snan::world::ParentCatalog c;
    c.owners = {{0, "skyrim.esm"}, {0xfe124000, "the gildergreen grows.esp"}, {0xfe777000, "model.esp"}};
    const std::array<std::uint32_t, 6> markers{0x81u, 0x83u, 0x82u, 0xfe124003u, 0xfe124005u, 0xfe124004u};
    for (std::uint32_t i = 0; i < markers.size(); ++i) {
        const auto marker = markers[i];
        c.parents.push_back({marker, 0x3bu, std::uint32_t(i != 0)});
        c.questTrees.push_back({i, marker + 10, 0xfe777111u, marker, 0, 0x1a26fu, 0, 0xfe777000u});
    }
    for (std::uint32_t i = 0; i < 11; ++i) c.parents.push_back({0x200u + i, 0x3bu, 0});
    std::ranges::sort(c.parents, {}, &snan::world::EnableParent::formId);
    CHECK(RegularParentWords(c) == 2);
    CHECK(QuestCondition(c, 0) == 65);
    CHECK(QuestCondition(c, 5) == 70);
    CHECK_THROWS(QuestCondition(c, 6));
    auto words = InitialParentMask(c);
    REQUIRE(words.size() == 3);
    CHECK(words.back() == 0);
    const auto off = InitialParentMask(c, false);
    CHECK((off == std::vector<std::uint32_t>{~0u, ~0u, 0u}));
    auto lookup = [](std::string_view file, bool light) -> std::optional<std::uint32_t> {
        if (!light && file == "skyrim.esm") return 0u;
        if (light && file == "the gildergreen grows.esp") return 0xfe321000u;
        if (light && file == "model.esp") return 0xfe111000u;
        return {};
    };
    const auto bindings = BindQuestTrees(c, lookup);
    REQUIRE(bindings.size() == markers.size());
    CHECK(bindings[4].marker.reference == 0xfe321005u);
    CHECK(bindings[5].marker.reference == 0xfe321004u);
    CHECK(bindings[0].model == 0xfe111111u);
    CHECK(bindings[0].modelWinner == 0xfe111000u);
    CHECK(bindings[4].reference == 0xfe32100fu);
    CHECK(bindings[4].referenceWinner == 0u);
    CHECK(bindings[4].world == 0x1a26fu);
    for (std::string_view generated : {"dyndolod.esm", "dyndolod.esp"})
        for (bool isLight : {false, true}) {
            CHECK(BindQuestTrees(c, [&](auto name, bool light) {
                if (name == generated && light == isLight)
                    return std::optional<std::uint32_t>{isLight ? 0xfe555000u : 0x11000000u};
                return lookup(name, light);
            }).empty());
        }
    {
        auto override = c;
        override.questTrees[4].referenceWinner = 0xfe777000u;
        auto remapped = BindQuestTrees(override, lookup);
        REQUIRE(remapped.size() == markers.size());
        CHECK(remapped[4].referenceWinner == 0xfe111000u);
        const auto& b = remapped[4];
        const auto& t = override.questTrees[4];
        QuestChild child{b.reference, b.model, b.world, b.referenceWinner,
                         t.pos, {0.f, 0.f, 6.28318530718f}, t.scale, false};
        CHECK(MatchesQuestChild(b, t, child, false));
        CHECK_FALSE(MatchesQuestChild(b, t, child, true));
        auto reject = [&](auto mutate) {
            auto changed = child;
            mutate(changed);
            CHECK_FALSE(MatchesQuestChild(b, t, changed, false));
        };
        reject([](auto& v) { ++v.id; });
        reject([](auto& v) { ++v.model; });
        reject([](auto& v) { v.world = 0x3cu; });
        reject([](auto& v) { v.winner.reset(); });
        reject([](auto& v) { v.winner = 0u; });
        reject([](auto& v) { v.position[0] += 3.f; });
        reject([](auto& v) { v.position[2] = std::numeric_limits<float>::quiet_NaN(); });
        reject([](auto& v) { v.angles[1] = 1.f; });
        reject([](auto& v) { v.angles[2] += 0.5f; });
        reject([](auto& v) { v.scale *= 0.5f; });
    }
    for (auto wrong : {0u, 0x04000000u, 0xfe321000u, 0xfe111001u})
        CHECK(BindQuestTrees(c, [&](auto name, bool light) {
            return name == "model.esp" ? std::optional{wrong} : lookup(name, light);
        }).empty());
    auto absent = c;
    absent.owners.erase(0xfe777000u);
    CHECK(BindQuestTrees(absent, lookup).empty());
    auto live = [&](std::uint32_t enabled, std::uint32_t failure = 0) {
        return SampleQuestTrees(bindings, [&](std::uint32_t id) {
            for (std::size_t i = 0; i < markers.size(); ++i) {
                if (bindings[i].marker.reference != id) continue;
                if (i == 3 && failure == 1) return ParentReading{};
                if (i == 3 && failure == 2) return ParentReading{0x3b, true, true, true};
                if (i == 3 && failure == 3) return ParentReading{0x4b, true, false, true};
                if (i == 3 && failure == 4) return ParentReading{0x3b, false, false, true};
                return ParentReading{0x3b, true, false, (enabled & (1u << i)) == 0};
            }
            return ParentReading{};
        }, [&](std::size_t i, const auto&, bool disabled) {
            return disabled == ((enabled & (1u << i)) == 0) && (i != 3 || failure != 5);
        });
    };
    for (std::uint32_t bits = 0; bits < 64; ++bits) {
        CHECK(live(bits).Unique() == (std::has_single_bit(bits) ? bits : 0));
        for (std::uint32_t n = 1; n <= 5; ++n) CHECK(live(bits, n).Unique() == 0);
    }
    CHECK(live(1, 5).badModel == 8u);
    CHECK(live(1, 4).badModel == 0u);
    QuestGate gate;
    auto now = QuestGate::Time{} + 1s;
    auto step = [&](QuestReading state) {
        now += 100ms;
        gate.Observe(state, now, now + 8ms);
        return gate.visible;
    };
    CHECK(step(live(1)) == 0u);
    CHECK(step(live(1)) == 1u);
    CHECK(step(live(8)) == 0u);
    CHECK(step(live(1)) == 0u);
    CHECK(step(live(1)) == 1u);
    CHECK(step(live(1, 1)) == 0u);
    CHECK(step(live(1)) == 0u);
    CHECK(step(live(3)) == 0u);
    CHECK(step(live(0)) == 0u);
    CHECK(step(live(32)) == 0u);
    CHECK(step(live(32)) == 32u);
    now += 251ms;
    gate.Expire(now);
    CHECK(gate.visible == 0u);
    CHECK(step(live(32)) == 0u);
    CHECK(step(live(32)) == 32u);
    gate.Observe(live(32), now, now + 5ms); // duplicate publication
    CHECK(gate.visible == 0u);
    CHECK(step(live(2)) == 0u);
    CHECK(step(live(2)) == 2u);
    gate = {}; // new save, new world, or back from an interior
    CHECK(step(live(2)) == 0u);
    CHECK(step(live(2)) == 2u);
    gate.Observe(live(2), now + 1ms, now + 252ms);
    CHECK(gate.visible == 0u);
}

TEST_CASE("Enable parents use owner slots, opposite states and fresh per-load copies", "[parents]") {
    snan::world::ParentCatalog catalog;
    catalog.owners = {{0u, "skyrim.esm"}, {0x04000000u, "b.esp"}, {0xfe82a000u, "light.esp"}};
    catalog.parents = {{0x000fc90bu, 0x3bu, 1}, {0x000fc90cu, 0x3bu, 0},
                       {0x04000999u, 0x3bu, 0}, {0xfe82a006u, 0x04000042u, 1}};
    auto lookup = [](std::string_view name, bool light) -> std::optional<std::uint32_t> {
        if (name == "skyrim.esm" && !light) return 0u;
        if (name == "b.esp" && !light) return 0x07000000u;
        if (name == "light.esp" && light) return 0xfe005000u;
        return {};
    };
    const auto bound = BindParents(catalog, lookup);
    REQUIRE(bound.size() == 4u);
    CHECK(bound[0].reference == 0x000fc90bu);
    CHECK(bound[2].reference == 0x07000999u);
    CHECK(bound[3].reference == 0xfe005006u);
    CHECK(bound[3].base == 0x07000042u);
    using namespace snan::viewer;
    CHECK(ParentCondition(catalog, 0xfc90bu, 0) == 1u);
    CHECK(ParentCondition(catalog, 0xfc90bu, 1) == 2u);
    CHECK(ParentCondition(catalog, 0xfe82a006u, 1) == 8u);
    CHECK(ParentCondition(catalog, 0xfc90bu, 2) == 1u);
    CHECK(ParentCondition(catalog, 0xfc90bu, 3) == 2u);
    CHECK(ParentCondition(catalog, 0, 0) == 0u);
    CHECK_FALSE(ParentCondition(catalog, 0xfc90bu, 4).has_value());
    CHECK_FALSE(ParentCondition(catalog, 0x40u, 0).has_value());
    CHECK_FALSE(ParentCondition(catalog, 0, 1).has_value());
    auto mask = InitialParentMask(catalog);
    REQUIRE(mask.size() == 1u);
    CHECK(mask[0] == 0x96u);
    auto read = [](std::uint32_t id) -> ParentReading {
        if (id == 0x000fc90bu) return {0x3b, true, false, false};
        if (id == 0x000fc90cu) return {0x3b, true, false, true};
        if (id == 0x07000999u) return {0x3b, true, true, true}; // deleted
        return {0x04000042u, true, false, false}; // wrong base
    };
    const auto first = SampleParents(bound, mask, read);
    CHECK(first.resolved == 2);
    REQUIRE(first.failed == 2);
    CHECK(first.examples[0].index == 2);
    CHECK(first.examples[0].reading.deleted);
    CHECK(first.examples[1].index == 3);
    CHECK(first.examples[1].reading.base == 0x04000042u);
    CHECK(first.disabled == 1);
    CHECK(first.changes == 2);
    CHECK(mask[0] == 0x99u);
    CHECK(SampleParents(bound, mask, read).changes == 0);
    CHECK(SampleParents(bound, mask, [](auto) { return ParentReading{0x3b, false, false, true}; }).resolved == 0);
    CHECK(mask[0] == 0x99u);
    CHECK(InitialParentMask(catalog)[0] == 0x96u);
    const auto missing = BindParents(catalog, [](auto, auto) { return std::optional{0xfe001000u}; });
    REQUIRE(missing.size() == 4u);
    CHECK(missing[0].reference == 0);
    CHECK(missing[3].base == 0);
    std::vector<LiveParent> absent(19);
    std::uint32_t unchanged[]{0x55555555u, 0x15u};
    const auto unresolved = SampleParents(absent, unchanged, [](auto) {
        FAIL("A missing owner must not trigger a form lookup");
        return ParentReading{};
    });
    REQUIRE(unresolved.failed == 19);
    CHECK(unresolved.examples.back().index == 7);
    CHECK(unresolved.resolved == 0);
    CHECK(unchanged[0] == 0x55555555u);
    CHECK(unchanged[1] == 0x15u);
    CHECK(BindParents(catalog, [](auto, auto) { return std::optional{0u}; }).empty());
    std::uint32_t edge[2]{};
    SetParentDisabled(edge, 15, true);
    SetParentDisabled(edge, 16, false);
    CHECK(edge[0] == 0x80000000u);
    CHECK(edge[1] == 1u);
}

TEST_CASE("Both polarities use the immediate live control and reset to the inherited fallback", "[parents]") {
    using namespace snan;
    using namespace snan::viewer;
    world::ParentCatalog catalog;
    catalog.owners = {{0, "skyrim.esm"}};
    catalog.parents = {{0x14, 0x7, 0}, {0x32d9f, 0x32d9b, 1}}; // PlayerRef, persistent ACHR
    for (const auto& c : world::test::opposingParents)
        catalog.parents.push_back({c.control, 0x3b, 1u ^ c.inverse});
    const auto bound = BindParents(catalog, [](auto, auto) { return std::optional{0u}; });
    REQUIRE(bound.size() == catalog.parents.size());
    const auto fallback = InitialParentMask(catalog);
    auto mask = fallback;
    auto visible = [&](std::uint32_t id, unsigned flags) {
        const auto bit = ParentCondition(catalog, id, flags);
        REQUIRE(bit.has_value());
        REQUIRE(*bit != 0);
        return ((mask.at((*bit - 1) / 32) >> ((*bit - 1) % 32)) & 1u) != 0;
    };
    auto check = [&](bool changed) {
        CHECK(visible(0x14, 1) == changed);
        CHECK(visible(0x32d9f, 0) == changed);
        for (const auto& c : world::test::opposingParents) {
            const bool normal = bool(c.inverse) != changed;
            CHECK(visible(c.control, 0) == normal);
            CHECK(visible(c.control, 1) == !normal);
        }
    };
    check(false);
    const auto first = SampleParents(bound, mask, [&](auto id) {
        auto it = std::ranges::find(catalog.parents, id, &world::EnableParent::formId);
        REQUIRE(it != catalog.parents.end());
        return ParentReading{it->baseFormId, true, false, !it->initiallyDisabled};
    });
    CHECK(first.changes == bound.size());
    check(true);
    CHECK(SampleParents(bound, mask, [](auto) { return ParentReading{}; }).failed == bound.size());
    check(true); // last verified state only for the same save
    mask = InitialParentMask(catalog);
    check(false);
}

TEST_CASE("Live replacement omits only unresolved placements after path and mesh filtering", "[synthetic][parents]") {
    using namespace snan;
    const auto root = fs::temp_directory_path() / ("snan-parents-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.loadOrderHash = 123;
    scan.meshes = {{"meshes\\building.nif"}, {"meshes\\marker.nif"}};
    scan.instances = {{0x900, 0x820, 0, 60}, {0x901, 0x820, 0, 60}, {0x902, 0x820, 0, 60},
                      {0x903, 0x820, 0, 60}, {0x904, 0x820, 0, 60}, {0x905, 0x821, 1, 60}};
    for (unsigned i = 1; i <= 4; ++i) {
        scan.instances[i].enableParentFormId = 0x110;
        scan.instances[i].enableParentFlags = i - 1;
    }
    scan.instances.back().enableParentFormId = 0x777; // filtered marker
    const auto path = root / "data" / scan.meshes.front().path;
    fs::create_directories(path.parent_path());
    fs::copy_file(fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif", path);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(root / "data");
    pipeline::WorldCookManifest manifest;
    REQUIRE(pipeline::CookWorld(scan, vfs, root, {}, manifest).cooked == 1);
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {""};
    atlas.paths.append_range(manifest.diffusePaths);
    atlas.pixels.resize(4 * atlas.paths.size(), 255u);
    atlas.Save(root / "diffuse.satl");
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    options.requireParentCoverage = true;
    viewer::Scene scene;
    std::string error;
    auto load = [&] {
        world::SaveSwldFile(root / "world.swld", scan);
        return viewer::BuildRealTamrielScene(root / "world.swld", root / "tamriel.sman", root / "diffuse.satl",
                                             scene, nullptr, &error, options);
    };
    REQUIRE(load()); // explicit legacy behavior with no SPAR
    CHECK(scene.conditionalInstances == 4);
    CHECK_FALSE(scene.parents);
    std::ofstream(root / "world.spar", std::ios::binary) << "invalid";
    REQUIRE_FALSE(load());
    CHECK(error.contains("Invalid enable parent data"));
    world::SaveParentCatalog(root / "world.spar", {123, 60, {{0, "skyrim.esm"}}, {{0x110, 0x3b, 0}}});
    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        REQUIRE(scene.instances.size() == 5);
        CHECK(scene.conditionalInstances == 4);
        CHECK(scene.unresolvedParents == 0);
        CHECK(scene.unresolvedParentDetails.empty());
        CHECK(scene.instances.front().condition == 0);
        for (unsigned i = 1; i <= 4; ++i)
            CHECK(scene.instances[i].condition == 1u + ((i - 1) & 1u));
    }
    scan.instances[1].enableParentFormId = 0x222;
    scan.instances[3].enableParentFlags = 4;
    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        CHECK(scene.conditionalInstances == 4);
        CHECK(scene.unresolvedParents == 2);
        REQUIRE(scene.instances.size() == 3);
        CHECK(scene.instances[0].formId == 0x900);
        CHECK(scene.instances[0].condition == 0);
        CHECK(scene.instances[1].formId == 0x902);
        CHECK(scene.instances[1].condition == 2);
        CHECK(scene.instances[2].formId == 0x904);
        CHECK(scene.instances[2].condition == 2);
        REQUIRE(scene.unresolvedParentDetails.size() == 2);
        const auto& unsupported = scene.unresolvedParentDetails[0];
        CHECK(unsupported.parentFormId == 0x110);
        CHECK(unsupported.firstChildFormId == 0x903);
        CHECK(unsupported.count == 1);
        CHECK(unsupported.flags == 4);
        const auto& missing = scene.unresolvedParentDetails[1];
        CHECK(missing.parentFormId == 0x222);
        CHECK(missing.firstChildFormId == 0x901);
        CHECK(missing.count == 1);
        CHECK(missing.flags == 0);
    }
    scan.instances[2].enableParentFormId = 0x222; // Same parent, opposite polarity.
    REQUIRE(load());
    CHECK(scene.unresolvedParents == 3);
    REQUIRE(scene.instances.size() == 2);
    REQUIRE(scene.unresolvedParentDetails.size() == 2);
    CHECK(scene.unresolvedParentDetails[1].count == 2);
    CHECK(scene.unresolvedParentDetails[1].firstChildFormId == 0x901);
    CHECK(scene.unresolvedParentDetails[1].flags == 0);
    scan.instances[2].enableParentFormId = 0x110;
    options.requireParentCoverage = false; // replay an archived incomplete catalog with the world guard still active
    REQUIRE(load());
    CHECK(scene.conditionalInstances == 4);
    CHECK(scene.unresolvedParents == 2);
    REQUIRE(scene.instances.size() == 5);
    CHECK(scene.instances[1].condition == 0);
    CHECK(scene.instances[2].condition == 2);
    CHECK(scene.instances[3].condition == 0);
    CHECK(scene.instances[4].condition == 2);
    options.replayLegacyParentFlags = true;
    REQUIRE(load());
    CHECK(scene.unresolvedParents == 3);
    CHECK(scene.instances[4].condition == 0);

    // Optional world.semi sidecar maps placement FormIDs to 1-based emittance palette indices.
    CHECK_FALSE(scene.emittance);
    for (const auto& inst : scene.instances)
        CHECK(inst.emittanceIndex == 0u);

    world::EmittanceCatalog semi;
    semi.loadOrderHash = 123;
    semi.worldspaceFormId = 60;
    world::EmittanceSource src{};
    src.sourceFormId = 0x820u;
    src.kind = static_cast<std::uint32_t>(world::EmittanceKind::Region);
    src.colors[3] = {242, 176, 55, 255};
    semi.sources.push_back(src);
    semi.assignments.push_back({0x900u, 1u});
    semi.assignments.push_back({0x903u, 1u});
    world::SaveEmittanceCatalog(root / "world.semi", semi);

    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        REQUIRE(scene.emittance);
        REQUIRE(scene.emittance->sources.size() == 1u);
        REQUIRE(scene.instances.size() == 5u);
        CHECK(scene.instances[0].emittanceIndex == 1u);
        CHECK(scene.instances[1].emittanceIndex == 0u);
        CHECK(scene.instances[2].emittanceIndex == 0u);
        CHECK(scene.instances[3].emittanceIndex == 1u);
        CHECK(scene.instances[4].emittanceIndex == 0u);
    }

    // Optional world.sani sidecar attaches whole-mesh spins (and splits mixed meshes cleanly).
    CHECK_FALSE(scene.animations);
    CHECK(scene.animatedInstances == 0u);
    world::AnimationCatalog sani;
    sani.loadOrderHash = 123;
    sani.worldspaceFormId = 60;
    const snan::RigidSpin wholeSpin{{0.f, 0.f, 10.f}, {0.f, 1.f, 0.f}, 1.5f, 0.0f};
    const auto subCount = scene.assets[0].submeshes.size();
    REQUIRE(subCount > 0u);
    const std::uint64_t fullMask = subCount == 64 ? ~0ull : ((1ull << subCount) - 1ull);
    sani.parts.push_back({0u, world::kAnimPartWholeMesh, fullMask, wholeSpin});
    world::SaveAnimationCatalog(root / "world.sani", sani);
    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        REQUIRE(scene.animations);
        CHECK(scene.animatedInstances == 5u);
        for (const auto& inst : scene.instances) {
            CHECK(inst.spin.Active());
            CHECK(inst.spin.omega == 1.5f);
        }
    }
    // If asset has >=2 submeshes, also verify mixed static+spinning split preserves both parts.
    if (subCount >= 2u) {
        sani.parts[0].flags = 0u;
        sani.parts[0].submeshMask = 1ull; // submesh 0 spins, remaining submeshes stay static
        world::SaveAnimationCatalog(root / "world.sani", sani);
        for (bool streaming : {false, true}) {
            options.diskBackedGeometry = streaming;
            REQUIRE(load());
            REQUIRE(scene.assets.size() == 2u);
            REQUIRE(scene.instances.size() == 10u);
            CHECK(scene.animatedInstances == 5u);
            std::size_t staticInst = 0, spinInst = 0;
            for (const auto& inst : scene.instances) {
                if (inst.spin.Active()) ++spinInst;
                else ++staticInst;
            }
            CHECK(staticInst == 5u);
            CHECK(spinInst == 5u);
        }
    }
}

TEST_CASE("Wide detail and predictive streaming are independent main-view options", "[wide-detail]") {
    SkyrimFrameSnapshot f;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.0f / 9.0f);
    for (bool wide : {false, true}) {
        for (bool predict : {false, true}) {
            f.settings.wideDetail = wide;
            f.settings.predictiveStreaming = predict;
            const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
            CHECK(p.wideDetail == wide);
            CHECK(p.predictiveStreaming == predict);
            CHECK_FALSE(p.nativeDetail);
            CHECK(p.errorThresholdPx == f.settings.errorThresholdPx);
        }
    }
    const auto checkOff = [&](bool reflection) {
        const auto p = NaniteRuntimeBackend::MakeRenderParams(f, reflection);
        CHECK_FALSE(p.wideDetail);
        CHECK_FALSE(p.predictiveStreaming);
    };
    checkOff(true);
    f.isWaterReflectionPass = true;
    checkOff(false);
    f.isWaterReflectionPass = false;
    f.settings.debugMode = 2;
    checkOff(false);
}

TEST_CASE("Virtual terrain requires a matching full resolution exterior handoff", "[virtual-terrain]") {
    SkyrimFrameSnapshot f;
    f.worldspaceFormId = 60;
    f.settings.landSurface = true;
    const auto hasTerrain = [&] { return NaniteRuntimeBackend::MakeRenderParams(f, false).virtualTerrainGrid.has_value(); };
    CHECK_FALSE(hasTerrain());
    f.settings.virtualTerrain = true;
    CHECK_FALSE(hasTerrain());
    f.virtualTerrainGrid = std::pair{-2, 3};
    const auto main = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(main.virtualTerrainGrid == f.virtualTerrainGrid);
    CHECK_FALSE(main.landSurface);
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, true).virtualTerrainGrid);
    f.isWaterReflectionPass = true;
    CHECK_FALSE(hasTerrain());
    f.isWaterReflectionPass = false;
    f.parentLod = true;
    CHECK_FALSE(hasTerrain());
    f.parentLod = false;
    f.fullGeometry = true;
    CHECK_FALSE(hasTerrain());
    f.fullGeometry = false;
    f.settings.distantRenderScale = .7f;
    CHECK_FALSE(hasTerrain());
    f.settings.distantRenderScale = 1.f;
    f.settings.debugMode = 2;
    CHECK_FALSE(hasTerrain());
    f.settings.debugMode = 0;
    f.worldspaceFormId = 61;
    CHECK_FALSE(hasTerrain());
    f.worldspaceFormId = 60;
    f.settings.virtualTerrain = false;
    CHECK_FALSE(hasTerrain());
    CHECK(NaniteRuntimeBackend::MakeRenderParams(f, false).landSurface);
}

TEST_CASE("Dry terrain adjustment requires applied ENB exterior lighting on the active terrain pass",
          "[virtual-terrain]") {
    SkyrimFrameSnapshot f;
    f.settings.virtualTerrain = f.settings.enbLighting = true;
    f.worldspaceFormId = 60;
    f.virtualTerrainGrid = std::pair{4, -4};
    const auto enabled = [&] { return NaniteRuntimeBackend::MakeRenderParams(f, false).virtualTerrainEnb; };
    CHECK_FALSE(enabled()); // No exterior sample for this frame.
    f.virtualTerrainEnb = true;
    CHECK(enabled());
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, true).virtualTerrainEnb);
    f.communityShaders = true;
    CHECK_FALSE(enabled());
    f.communityShaders = false;
    snan::viewer::NativeLightingInputs inputs{};
    f.nativeLighting = &inputs;
    CHECK_FALSE(enabled());
    f.nativeLighting = nullptr;
    f.settings.enbLighting = false;
    CHECK_FALSE(enabled());
    f.settings.enbLighting = true;
    f.settings.virtualTerrain = false;
    CHECK_FALSE(enabled());
    f.settings.virtualTerrain = true;
    f.virtualTerrainGrid.reset();
    CHECK_FALSE(enabled());
}

TEST_CASE("Depth ties require coherent native exterior inputs", "[depth][native-ties]") {
    SkyrimFrameSnapshot f;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.0f / 9.0f);
    int dummy[7]{};
    f.mainRTV = reinterpret_cast<ID3D11RenderTargetView*>(&dummy[0]);
    f.mainDSV = reinterpret_cast<ID3D11DepthStencilView*>(&dummy[1]);
    f.depthSRV = reinterpret_cast<ID3D11ShaderResourceView*>(&dummy[2]);
    f.mainColorSRV = reinterpret_cast<ID3D11ShaderResourceView*>(&dummy[3]);
    f.mainCopyRTV = reinterpret_cast<ID3D11RenderTargetView*>(&dummy[4]);
    f.mainCopyDSV = reinterpret_cast<ID3D11DepthStencilView*>(&dummy[5]);
    f.postZCopyDSV = reinterpret_cast<ID3D11DepthStencilView*>(&dummy[6]);
    f.settings.syncMainCopies = true;
    f.settings.sceneDepthHiZ = f.settings.repairWaterHorizon = false;
    CHECK(NaniteRuntimeBackend::MakeRenderParams(f, false).enableDistantFx);
    f.settings.enableDistantFx = false;
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, false).enableDistantFx);
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, true).enableDistantFx);
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, false).preserveNativeDepthTies);
    f.settings.preserveNativeDepthTies = true;
    auto main = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(main.preserveNativeDepthTies);
    CHECK(main.mainColorSRV == f.mainColorSRV);
    CHECK(main.skyrimDepthSRV == f.depthSRV);
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, true).preserveNativeDepthTies);
    const auto reject = [&](auto edit) {
        auto copy = f;
        edit(copy);
        auto p = NaniteRuntimeBackend::MakeRenderParams(copy, false);
        CHECK_FALSE(p.preserveNativeDepthTies);
        CHECK_FALSE(p.mainColorSRV);
    };
    reject([](auto& q) { q.mainColorSRV = nullptr; });
    reject([](auto& q) { q.depthSRV = nullptr; });
    reject([](auto& q) { q.postZCopyDSV = nullptr; });
    reject([](auto& q) { q.mainCopyDSV = nullptr; });
    reject([](auto& q) { q.mainCopyRTV = nullptr; });
    reject([](auto& q) { q.settings.syncMainCopies = false; });
    reject([](auto& q) { q.settings.distantRenderScale = .75f; });
    reject([](auto& q) { q.settings.debugMode = 2; });
    reject([](auto& q) { q.isWaterReflectionPass = true; });
}

TEST_CASE("Temporary object ownership is limited to the active adaptive view", "[object-handoff]") {
    SkyrimFrameSnapshot f;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.0f / 9.0f);
    const std::array objects{snan::viewer::ObjectPlacement{12, 44, 7}};
    const std::array wlForms{0x12345u, 0x6789Au};
    f.objectHandoff = objects;
    f.activeCellWhitelistForms = wlForms;
    auto count = [&](bool reflection = false) {
        return NaniteRuntimeBackend::MakeRenderParams(f, reflection).objectHandoff.size();
    };
    auto wlCount = [&](bool reflection = false) {
        return NaniteRuntimeBackend::MakeRenderParams(f, reflection).activeCellWhitelistForms.size();
    };
    f.settings.objectHandoff = false;
    CHECK(count() == 0);
    CHECK(wlCount() == 2);
    f.settings.objectHandoff = true;
    CHECK(count() == 1);
    CHECK(wlCount() == 2);
    CHECK(count(true) == 0);
    CHECK(wlCount(true) == 0);
    f.isWaterReflectionPass = true;
    CHECK(count() == 0);
    CHECK(wlCount() == 0);
    f.isWaterReflectionPass = false;
    f.fullGeometry = true;
    CHECK(count() == 0);
    CHECK(wlCount() == 0);
    f.fullGeometry = false;
    f.settings.debugMode = 1;
    CHECK(count() == 0);
    CHECK(wlCount() == 0);
    f.settings.debugMode = 0;
    f.isWorldMap = true;
    CHECK(wlCount() == 0);
}

TEST_CASE("Both eyes ignore even a stale desktop whitelist and borrowed shadow cascades", "[vr][object-handoff]") {
    SkyrimFrameSnapshot f;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.0f / 9.0f);
    const std::array forms{0x12345u};
    const std::array pieces{snan::viewer::ObjectPlacement{12, 44, 7}, snan::viewer::ObjectPlacement{12, 44, 8}};
    f.objectHandoff = pieces;
    snan::viewer::NativeNearShadows nearShadows{};
    nearShadows.active = true;
    f.nativeNearShadows = &nearShadows;
    f.settings.activeCellWhitelist = f.settings.activeCellNearShadows = true;
    f.activeCellWhitelistForms = forms;
    const auto desktop = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(std::ranges::equal(desktop.objectHandoff, pieces));
    REQUIRE(desktop.activeCellWhitelistForms.size() == 1);
    REQUIRE(desktop.nativeNearShadows == &nearShadows);
    f.settings.stereo = true; // Simulate stale desktop settings as well as the borrowed spans.
    for (unsigned eye : {0u, 1u}) {
        f.eyeIndex = eye;
        const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
        CHECK(p.eyeIndex == eye);
        CHECK(std::ranges::equal(p.objectHandoff, pieces));
        CHECK(p.activeCellWhitelistForms.empty());
        CHECK_FALSE(p.nativeNearShadows);
    }
}

TEST_CASE("Shipped ENB ground shadows advance the distant sun fade on the main frame clock", "[gpu][distant-sun]") {
    using namespace snan::viewer;
    using namespace std::chrono_literals;
    const auto settings = Config::Load(fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini", {}, {.enb = true});
    REQUIRE(settings);
    REQUIRE(settings->groundShadows);
    REQUIRE_FALSE(settings->distantSunShadows);
    REQUIRE_FALSE(settings->smoothCellHandoff);
    REQUIRE_FALSE(settings->debugSplitSweep);
    SkyrimFrameSnapshot f;
    f.settings = *settings;
    FillCamera(f, {0, -1000, 100}, {}, 1.f);
    f.sunColor = {1, 1, 1};
    f.sunDir = {0, 0, -1};

    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    UINT flags = D3D11_CREATE_DEVICE_DEBUG;
    if (FAILED(CreateStandaloneDevice(flags, &device, &context))) SKIP("No D3D11 adapter");
    D3D11_TEXTURE2D_DESC td{};
    td.Width = td.Height = f.rtWidth = f.rtHeight = 64;
    td.ArraySize = td.MipLevels = td.SampleDesc.Count = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> color, depth;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &color)));
    REQUIRE(SUCCEEDED(device->CreateRenderTargetView(color.Get(), nullptr, &rtv)));
    td.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &depth)));
    REQUIRE(SUCCEEDED(device->CreateDepthStencilView(depth.Get(), nullptr, &dsv)));
    f.mainRTV = rtv.Get();
    f.mainDSV = dsv.Get();
    f.viewport = {0, 0, 64, 64, 0, 1};
    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = cfg.height = 64;
    cfg.chunkCapacity = cfg.survivorCapacity = cfg.visibleTriangleCapacity = 4096;
    cfg.candidateCapacity = 256;
    cfg.geometryPoolMB = 1;
    const auto shaders = StandaloneShaders(fs::path(PROJECT_ROOT) / "src/viewer/Shaders");
    std::string error;
    REQUIRE(renderer.InitializeExternal(device.Get(), context.Get(), cfg, shaders, &error));
    renderer.AddInstance(renderer.AddAsset(GenerateProceduralAsset(ProceduralShape::Tower, 2u, 12u)), Store(XMMatrixIdentity()));
    REQUIRE(renderer.CommitScene(&error));

    double last = 0;
    auto draw = [&] {
        ++f.frameNumber;
        const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
        REQUIRE(p.distantSunShadows);
        REQUIRE(p.mainFrameSeconds > last);
        last = p.mainFrameSeconds;
        context->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        REQUIRE(renderer.DistantSunReady());
        return renderer.SunMap().blend;
    };
    REQUIRE(draw() == 1.f);
    f.sunDir.x = -0.005f; // Enough to redraw, small enough to blend.
    REQUIRE(draw() == 0.f);
    const double start = last;
    CHECK(renderer.SunMap().turned == start);
    // Sample the actual elapsed time so scheduler jitter does not set the expected blend.
    std::this_thread::sleep_for(100ms);
    const float during = draw();
    REQUIRE(during > 0.f);
    REQUIRE(during < 1.f);
    CHECK(std::abs(during - (last - start) / 1.25) < 1e-6);
    std::this_thread::sleep_for(std::chrono::duration<double>(1.25 - (last - start)));
    CHECK(draw() == 1.f);
    CHECK(renderer.DistantSunRefreshes() == 2);
}

TEST_CASE("Native sun shadow mask preserves newly-loaded-cell and low-object distant shadows while leaving close native cascades clean", "[gpu][distant-sun]") {
    using namespace snan::viewer;
    const auto settings = Config::Load(fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini", {}, {.enb = true});
    REQUIRE(settings);

    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    UINT flags = 0;
    if (FAILED(CreateStandaloneDevice(flags, &device, &context))) SKIP("No D3D11 adapter");

    D3D11_TEXTURE2D_DESC td{};
    td.Width = td.Height = 64;
    td.ArraySize = td.MipLevels = td.SampleDesc.Count = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> color, depth;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &color)));
    REQUIRE(SUCCEEDED(device->CreateRenderTargetView(color.Get(), nullptr, &rtv)));
    td.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &depth)));
    REQUIRE(SUCCEEDED(device->CreateDepthStencilView(depth.Get(), nullptr, &dsv)));

    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = cfg.height = 64;
    cfg.chunkCapacity = cfg.survivorCapacity = cfg.visibleTriangleCapacity = 4096;
    cfg.candidateCapacity = 256;
    cfg.geometryPoolMB = 1;
    const auto shaders = StandaloneShaders(fs::path(PROJECT_ROOT) / "src/viewer/Shaders");
    std::string error;
    REQUIRE(renderer.InitializeExternal(device.Get(), context.Get(), cfg, shaders, &error));

    // Horizontal 600x600 slab at local z = 0 (radius ~424 > 48-unit two-texel caster threshold).
    snan::SnanAsset slab;
    slab.aabbMin[0] = -300.f; slab.aabbMin[1] = -300.f; slab.aabbMin[2] = -1.f;
    slab.aabbMax[0] = 300.f;  slab.aabbMax[1] = 300.f;  slab.aabbMax[2] = 1.f;
    slab.boundingSphere[3] = 425.f;
    slab.vertices.resize(4);
    const XMFLOAT3 corners[4] = {{-300.f, -300.f, 0.f}, {300.f, -300.f, 0.f}, {300.f, 300.f, 0.f}, {-300.f, 300.f, 0.f}};
    for (int i = 0; i < 4; ++i) {
        slab.vertices[i].pos[0] = corners[i].x;
        slab.vertices[i].pos[1] = corners[i].y;
        slab.vertices[i].pos[2] = corners[i].z;
        slab.vertices[i].colorRgba8 = 0xFFFFFFFFu;
    }
    slab.packedTriangles = {0u | (1u << 8) | (2u << 16), 0u | (2u << 8) | (3u << 16)};
    snan::SnanGpuCluster cl{};
    cl.vertexOffset = 0;
    cl.triangleOffset = 0;
    cl.packedCounts = snan::PackClusterCounts(4u, 2u);
    cl.packedMeta = snan::PackClusterMeta(0u, 0u, 0u);
    cl.aabbMin[0] = -300.f; cl.aabbMin[1] = -300.f; cl.aabbMin[2] = -1.f;
    cl.aabbMax[0] = 300.f;  cl.aabbMax[1] = 300.f;  cl.aabbMax[2] = 1.f;
    cl.radius = 425.f;
    cl.refinedGroup = -1;
    cl.parentGroup = 0;
    cl.packedCone = 0x7F000000u;
    slab.clusters.push_back(cl);
    snan::SnanGpuGroup grp{};
    grp.clusterOffset = 0;
    grp.clusterCount = 1;
    grp.radius = 425.f;
    grp.error = 1e30f;
    slab.groups.push_back(grp);
    snan::SnanMaterialRecord mat{};
    slab.materials.push_back(mat);
    snan::SnanSubmeshRecord sub{};
    sub.groupCount = 1;
    sub.clusterCount = 1;
    sub.levelCount = 1;
    for (int i = 0; i < 3; ++i) { sub.aabbMin[i] = slab.aabbMin[i]; sub.aabbMax[i] = slab.aabbMax[i]; }
    slab.submeshes.push_back(sub);

    const auto assetId = renderer.AddAsset(slab);
    renderer.AddInstance(assetId, Store(XMMatrixTranslation(0.f, 0.f, 0.f)));
    REQUIRE(renderer.CommitScene(&error));

    SkyrimFrameSnapshot f;
    f.settings = *settings;
    f.rtWidth = f.rtHeight = 64;
    f.mainRTV = rtv.Get();
    f.mainDSV = dsv.Get();
    f.viewport = {0, 0, 64, 64, 0, 1};
    FillCamera(f, {0.f, 0.f, 9000.f}, {0.f, 0.f, 0.f}, 1.f);
    f.sunColor = {1.f, 1.f, 1.f};
    f.sunDir = {0.f, 0.f, -1.f}; // straight overhead
    f.frameNumber = 1;
    const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
    context->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
    REQUIRE(renderer.RenderIntoExternalTargets(p));
    REQUIRE(renderer.DistantSunReady());
    REQUIRE(renderer.ReadbackDistantSunChunks() == 1);

    // Build reusable R8 shadow mask + R32F native depth + staging readback.
    D3D11_TEXTURE2D_DESC md{};
    md.Width = md.Height = 64;
    md.ArraySize = md.MipLevels = md.SampleDesc.Count = 1;
    md.Format = DXGI_FORMAT_R8_UNORM;
    md.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> maskTex, maskRead, depthTex;
    ComPtr<ID3D11RenderTargetView> maskRtv;
    ComPtr<ID3D11ShaderResourceView> depthSrv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&md, nullptr, &maskTex)));
    REQUIRE(SUCCEEDED(device->CreateRenderTargetView(maskTex.Get(), nullptr, &maskRtv)));
    md.BindFlags = 0;
    md.Usage = D3D11_USAGE_STAGING;
    md.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&md, nullptr, &maskRead)));

    D3D11_TEXTURE2D_DESC dd{};
    dd.Width = dd.Height = 64;
    dd.ArraySize = dd.MipLevels = dd.SampleDesc.Count = 1;
    dd.Format = DXGI_FORMAT_R32_FLOAT;
    dd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&dd, nullptr, &depthTex)));
    REQUIRE(SUCCEEDED(device->CreateShaderResourceView(depthTex.Get(), nullptr, &depthSrv)));

    auto sampleMask = [&](float eyeZ, float planeZ, float nativeRange) -> float {
        constexpr float zFar = 20000.f;
        const float depthVal = (eyeZ - planeZ) / zFar;
        const std::vector<float> zbuf(64 * 64, depthVal);
        context->UpdateSubresource(depthTex.Get(), 0, nullptr, zbuf.data(), 64 * sizeof(float), 0);
        const float ones[4]{1.f, 1.f, 1.f, 1.f};
        context->ClearRenderTargetView(maskRtv.Get(), ones);
        NativeSunView nv;
        nv.target = maskRtv.Get();
        nv.depth = depthSrv.Get();
        nv.viewport = {0, 0, 64, 64, 0, 1};
        XMStoreFloat4x4(&nv.viewProj, XMMatrixOrthographicRH(512.f, 512.f, 0.f, zFar));
        nv.eye = {0.f, 0.f, eyeZ};
        nv.nativeRange = nativeRange;
        REQUIRE(renderer.ShadeNativeSun(nv));
        context->CopyResource(maskRead.Get(), maskTex.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        REQUIRE(SUCCEEDED(context->Map(maskRead.Get(), 0, D3D11_MAP_READ, 0, &mapped)));
        const auto* bytes = static_cast<const std::uint8_t*>(mapped.pData);
        const float val = bytes[32 * mapped.RowPitch + 32] / 255.f;
        context->Unmap(maskRead.Get(), 0);
        return val;
    };

    // 1. Sunlit top face above the caster (5 units above slab at 9000 u): stays lit.
    CHECK(sampleMask(9000.f, 5.f, 8192.f) >= 0.95f);
    // 2. Low-object distant contact shadow (45 units below slab at 9000 u): preserved.
    CHECK(sampleMask(9000.f, -45.f, 8192.f) <= 0.10f);
    // 3. Tall caster shadow (200 units below slab at 9000 u): full crisp distant shadow preserved.
    CHECK(sampleMask(9000.f, -200.f, 8192.f) <= 0.10f);
    // 4. Newly loaded cell boundary (5500 u > 0.65 * 8192): distant shadow covers before native cascade arrives.
    CHECK(sampleMask(5500.f, -200.f, 8192.f) <= 0.10f);
    // 5. Close native shadow cascade range (3500 u < 0.50 * 8192): native cascades stay untouched.
    CHECK(sampleMask(3500.f, -200.f, 8192.f) >= 0.99f);
}

TEST_CASE("Split views preserve the host lighting path and render lit reflections", "[inspection]") {
    SkyrimFrameSnapshot f;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.0f / 9.0f);
    f.settings.nativeDetail = f.settings.groundShadows = f.settings.staticLights = true;
    f.settings.softwareRaster = true;
    f.settings.debugSplitSweep = true;
    f.settings.debugSplitFeatherPx = 180.f;
    f.screenShadow = .4f;
    f.screenOcclusion = .6f;
    f.gameHour = 1.f;
    const auto lit = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK_FALSE(lit.inspectAtPresent);
    CHECK(lit.debugSplit == 0.f);
    REQUIRE(lit.windowGlowColor.x > 0.f);
    for (unsigned mode = 1; mode < Config::debugModeCount; ++mode) {
        f.settings.debugMode = mode;
        const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
        CHECK(p.inspectAtPresent);
        CHECK(p.debugMode == snan::viewer::DebugMode(mode));
        CHECK(p.debugSplit >= .08f);
        CHECK(p.debugSplit <= .92f);
        CHECK(p.debugSplitFeatherPx == 180.f);
        CHECK(p.softwareRaster);
        CHECK(p.nativeDetail);
        CHECK(p.groundShadows);
        CHECK(p.staticLights);
        CHECK(p.screenShadow == lit.screenShadow);
        CHECK(p.screenOcclusion == lit.screenOcclusion);
        CHECK(p.windowGlowColor.x == lit.windowGlowColor.x);
        const auto reflection = NaniteRuntimeBackend::MakeRenderParams(f, true);
        CHECK_FALSE(reflection.inspectAtPresent);
        CHECK(reflection.debugMode == snan::viewer::DebugMode::Lit);
        CHECK(reflection.windowGlowColor.x == lit.windowGlowColor.x);
    }
    f.settings.debugSplitSweep = false;
    f.settings.debugSplit = .5f;
    const auto split = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(split.inspectAtPresent);
    CHECK(split.debugSplit == .5f);
    CHECK(split.windowGlowColor.x == lit.windowGlowColor.x);
    f.settings.debugSplit = 1.f;
    const auto fullLit = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK_FALSE(fullLit.inspectAtPresent);
    CHECK(fullLit.debugMode == snan::viewer::DebugMode::Lit);
}

TEST_CASE("A cached exterior leaves room for the interior and is not dropped on the way out", "[exterior-cache][vram]") {
    constexpr std::uint64_t mib = 1ull << 20, gib = 1ull << 30;
    static_assert(kExteriorCachePercent >= 85 && kExteriorCachePercent <= 88);
    // Budgets of 8, 12 and 16 GiB cards while a game runs.
    for (const std::uint64_t budget : {6858 * mib, 7291 * mib, 11 * gib, 15 * gib}) {
        CAPTURE(budget);
        CHECK(KeepCachedExterior(budget / 100 * 84, budget));
        CHECK(KeepCachedExterior(budget / 100 * kExteriorCachePercent - 1, budget));
        CHECK_FALSE(KeepCachedExterior(budget / 100 * kExteriorCachePercent, budget));
        CHECK_FALSE(KeepCachedExterior(budget / 100 * 88, budget));
        CHECK_FALSE(KeepCachedExterior(budget, budget));
        CHECK_FALSE(KeepCachedExterior(2 * budget, budget));
        // At least the 750 MiB that the second half of a big interior can still ask for.
        CHECK(budget - budget / 100 * kExteriorCachePercent > 750 * mib);
        // The exterior would be loaded into the same memory again.
        CHECK(KeepCachedExterior(budget / 100 * 95, budget, true));
        CHECK(KeepCachedExterior(budget - 1, budget, true));
        CHECK_FALSE(KeepCachedExterior(budget, budget, true));
    }
    // Without a budget nothing says that there is room.
    CHECK_FALSE(KeepCachedExterior(0, 0));
    CHECK_FALSE(KeepCachedExterior(0, 0, true));
    CHECK(KeepCachedExterior(0, 8 * gib));
}

TEST_CASE("The video memory line names every part, their sum and the share of the budget", "[vram]") {
    constexpr std::uint64_t mib = 1ull << 20;
    snan::viewer::VideoMemoryUse use;
    use.geometry = 392 * mib;
    use.scene = 90 * mib;
    use.diffuse = 465 * mib;
    use.normals = 295 * mib;
    use.glow = 42 * mib + mib / 2;
    use.grass = 20 * mib;
    use.work = 288 * mib;
    use.targets = 120 * mib;
    use.other = 16 * mib;
    CHECK(use.Total() == 1728 * mib + mib / 2);
    CHECK(NaniteRuntimeBackend::DescribeVideoMemory(use, {5000 * mib, 8000 * mib}) ==
          "[VRAM] MiB geometry=392.0 scene=90.0 diffuse=465.0 normals=295.0 glow=42.5 grass=20.0 work=288.0 targets=120.0 "
          "other=16.0 pluginTotal=1728.5 processUsage=5000.0 budget=8000.0 (62%)");
    CHECK(NaniteRuntimeBackend::DescribeVideoMemory({}, {}).ends_with("pluginTotal=0.0 processUsage=unavailable"));
}

TEST_CASE("The work buffer line reports the windows that are really used", "[gpu][vram]") {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    UINT flags = 0;
    REQUIRE(SUCCEEDED(snan::viewer::CreateStandaloneDevice(flags, &device, &context)));
    for (const std::uint32_t windows : {1u, 4u, 8u}) {
        CAPTURE(windows);
        snan::viewer::RendererConfig cfg;
        cfg.width = cfg.height = 64;
        cfg.visibleTriangleCapacity = 8u << 20;
        cfg.compactWorkBuffers = windows > 1;
        if (windows > 1) cfg.compactIndexWindows = windows;
        snan::viewer::D3D11NaniteRenderer renderer;
        std::string error;
        REQUIRE(renderer.InitializeExternal(device.Get(), context.Get(), cfg, fs::path(PROJECT_ROOT) / "src/viewer/Shaders", &error));
        const auto line = NaniteRuntimeBackend::DescribeWorkBuffers(renderer);
        CHECK(line.starts_with("[WorkBuffers] MiB visibleTriangles="));
        CHECK(line.ends_with(std::format("indexed=true windows={} capacity=8388608", windows)));
    }
}

TEST_CASE("Backend cache layout and snapshot conversion") {
    CHECK(NaniteRuntimeBackend::CacheDirectory("Data/SKSE/Plugins/SkyrimNanite", 0x3C) ==
          fs::path("Data/SKSE/Plugins/SkyrimNanite") / "Cache" / "0000003C");

    ActiveCellMask cells;
    cells.Reset(0x3C);
    cells.Exclude(5, -2);
    SkyrimFrameSnapshot f;
    f.activeCells = &cells;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.0f / 9.0f);
    f.sunDir = {0, 0.6f, -0.8f}; // light travels downwards
    f.directionalAmbient[2][0] = {0.5f, 0.6f, 0.7f};
    f.directionalAmbient[2][1] = {0.2f, 0.2f, 0.1f};
    f.settings.debugMode = 99;
    f.settings.errorThresholdPx = 2.5f;
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, false).terrainShadows);
    f.settings.terrainShadows = true;
    f.rtWidth = 2560;
    f.rtHeight = 1440;
    f.waterReflectPlane = {0, 0, 1, -100};
    f.hasWaterReflectPlane = true;
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, false).lodWaterHeight.has_value());
    f.lodWaterHeight = -14000.f;

    const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(p.lodWaterHeight == -14000.f);
    CHECK(p.sunDir.z == 0.8f);
    CHECK(p.sunDir.y == -0.6f);
    CHECK(std::abs(p.cameraWorldPos.x - 20000) < 0.5f);
    CHECK(std::abs(p.cameraWorldPos.y + 14000) < 0.5f);
    CHECK(std::abs(p.cameraWorldPos.z - 3500) < 0.5f);
    CHECK(p.skyAmbient.z == 0.7f);
    CHECK(p.groundAmbient.z == 0.1f);
    CHECK(p.zFar >= 1000000.0f);
    CHECK(p.zNear == 15.0f);
    CHECK(p.debugMode == snan::viewer::DebugMode::Wireframe);
    for (auto mode : {snan::viewer::DebugMode::Raster, snan::viewer::DebugMode::Triangles}) {
        auto debug = f;
        debug.settings.debugMode = unsigned(mode);
        CHECK(NaniteRuntimeBackend::MakeRenderParams(debug, false).debugMode == mode);
    }
    CHECK(p.errorThresholdPx == 2.5f);
    CHECK(p.terrainShadows);
    CHECK_FALSE(p.isWaterReflection);
    CHECK_FALSE(p.hasClipPlane);
    REQUIRE(p.cellVisibleBitmask.size() == snan::viewer::kCellMaskWords);
    const auto bit = snan::viewer::CellGridIndex(5, -2);
    CHECK(((p.cellVisibleBitmask[bit / 32] >> (bit % 32)) & 1u) == 0u);
    CHECK(p.rtWidth == 2560);

    const auto r = NaniteRuntimeBackend::MakeRenderParams(f, true);
    CHECK_FALSE(r.lodWaterHeight.has_value());
    CHECK(r.terrainShadows);
    CHECK(r.isWaterReflection);
    CHECK(r.hasClipPlane);
    CHECK(r.clipPlane.w == -100.0f);

    // Live LoreRim AE reports RendererShadowState::viewNear = 0: the near plane comes from the projection itself,
    // for both the right-handed test camera and Skyrim's left-handed projection (as logged in game).
    f.viewNear = f.viewFar = 0;
    CHECK(std::abs(NaniteRuntimeBackend::MakeRenderParams(f, false).zNear - 15.0f) < 0.01f);
    f.projMat = Store(XMMatrixPerspectiveFovLH(1.2f, 16.0f / 9.0f, 15.0f, 20563.0f));
    CHECK(std::abs(NaniteRuntimeBackend::MakeRenderParams(f, false).zNear - 15.0f) < 0.01f);

    // When the engine's DirectionalAmbient matrix is present it decides sky vs ground: colour = scale*row.z*n.z + w.
    // Live LoreRim: the cool sky colour sits in the DALC "Z-" slot, so slot naming alone must not decide.
    f.directionalAmbientScale = 1.0f;
    f.directionalAmbientTransform[0] = {0, 0, -0.1f, 0.5f};
    f.directionalAmbientTransform[1] = {0, 0, -0.15f, 0.5f};
    f.directionalAmbientTransform[2] = {0, 0, -0.2f, 0.5f};
    const auto m = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(std::abs(m.skyAmbient.x - 0.4f) < 1e-5f);
    CHECK(std::abs(m.skyAmbient.z - 0.3f) < 1e-5f);
    CHECK(std::abs(m.groundAmbient.x - 0.6f) < 1e-5f);
    CHECK(std::abs(m.groundAmbient.z - 0.7f) < 1e-5f);
}

TEST_CASE("Reverse-Z uses the mirrored world viewport and the actual near plane", "[depth][reverse-scene]") {
    SkyrimFrameSnapshot f;
    f.viewport = {0, 0, 3413, 960, 0, 1};
    f.worldMaxDepth = .9999979734f;
    f.projMat = Store(XMMatrixPerspectiveFovLH(1.2f, 3413.f / 960, 353840.f, 5.f));
    auto view = XMMatrixLookToLH(XMVectorSet(1, 2, 3, 1), XMVectorSet(-.5f, .8f, -.2f, 0),
                                 XMVectorSet(0, 0, 1, 0));
    f.viewProjMat = f.viewProjUnjittered = f.prevViewProjUnjittered =
        Store(view * XMLoadFloat4x4(&f.projMat));
    const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(std::abs(p.zNear - 5.f) < .00001f);
    CHECK_FALSE(p.hostRemapsDepthTest);
    f.communityShaders = true;
    CHECK(NaniteRuntimeBackend::MakeRenderParams(f, false).hostRemapsDepthTest);
    auto conventional = f;
    conventional.projMat = Store(XMMatrixPerspectiveFovLH(1.2f, 3413.f / 960, 5.f, 353840.f));
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(conventional, false).hostRemapsDepthTest);
    const auto reflection = NaniteRuntimeBackend::MakeRenderParams(f, true);
    for (int i = 0; i < 4; ++i) {
        const auto& row = f.viewProjMat.m[i];
        const double expected = double(row[2]) * f.worldMaxDepth + double(row[3]) * (1. - f.worldMaxDepth);
        CHECK(std::abs(expected - p.viewProj.m[i][2]) < (i == 3 ? 6.e-7 : 1.e-10));
        CHECK(p.viewProj.m[i][3] == row[3]);
        CHECK(p.viewProjUnjittered.m[i][2] == row[2]);
        CHECK(p.prevViewProjUnjittered.m[i][2] == row[2]);
        CHECK(reflection.viewProj.m[i][2] == row[2]);
    }
}

TEST_CASE("CS deferred lighting follows the current forward normal without overwriting history", "[depth][reverse-scene]") {
    int ids[5]{};
    auto* regular = reinterpret_cast<ID3D11RenderTargetView*>(&ids[1]);
    auto* swap = reinterpret_cast<ID3D11RenderTargetView*>(&ids[2]);
    auto* other = reinterpret_cast<ID3D11RenderTargetView*>(&ids[3]);
    SkyrimFrameSnapshot f;
    f.communityShaders = true;
    f.mainRTV = reinterpret_cast<ID3D11RenderTargetView*>(&ids[0]);
    f.mainDSV = reinterpret_cast<ID3D11DepthStencilView*>(&ids[4]);
    f.viewport = {0, 0, 3413, 960, 0, 1};
    f.projMat = f.viewProjMat = Store(XMMatrixPerspectiveFovLH(1.2f, 3413.f / 960, 353840.f, 15.f));
    for (auto* current : {regular, swap, regular, swap}) {
        f.normalRTV = regular;
        ++f.frameNumber;
        WorldDrawTargets world{f.mainRTV, nullptr, f.mainDSV, f.viewport, f.viewProjMat, f.frameNumber, current};
        REQUIRE(world.Apply(f, swap));
        CHECK(f.normalRTV == current);
        auto frame = f;
        frame.normalRTV = regular;
        world.forwardNormal = other;
        REQUIRE(world.Apply(frame, swap));
        CHECK_FALSE(frame.normalRTV);
        frame.normalRTV = regular;
        world.forwardNormal = nullptr;
        REQUIRE(world.Apply(frame, swap));
        CHECK_FALSE(frame.normalRTV);
        world.normal = current;
        world.forwardNormal = current == regular ? swap : regular;
        frame.normalRTV = regular;
        REQUIRE(world.Apply(frame, swap));
        CHECK(frame.normalRTV == current);
        ++frame.frameNumber;
        CHECK_FALSE(world.Apply(frame, swap));
    }
}

TEST_CASE("Only this camera's world outputs supply the sky partition and active normal target", "[depth]") {
    SkyrimFrameSnapshot f;
    // Borrowed identities only. No graphics resource is accessed in this test.
    int ids[4]{};
    f.mainRTV = reinterpret_cast<ID3D11RenderTargetView*>(&ids[0]);
    f.normalRTV = reinterpret_cast<ID3D11RenderTargetView*>(&ids[1]);
    auto* swap = reinterpret_cast<ID3D11RenderTargetView*>(&ids[2]);
    f.mainDSV = reinterpret_cast<ID3D11DepthStencilView*>(&ids[3]);
    f.frameNumber = 42;
    f.viewport = {0, 0, 3413, 960, 0, 1};
    f.projMat = f.viewProjMat = f.viewProjUnjittered = f.prevViewProjUnjittered =
        Store(XMMatrixPerspectiveFovLH(1.2f, 3413.f / 960, 15.f, 353840.f));
    WorldDrawTargets world{f.mainRTV, swap, f.mainDSV, f.viewport, f.viewProjMat, f.frameNumber};
    world.viewport.MaxDepth = .9999979734f;
    world.viewProj._31 += .0002f; // different TAA jitter
    const auto original = f;
    REQUIRE(world.Apply(f, swap));
    CHECK(f.normalRTV == swap);
    CHECK(f.viewport.MaxDepth == 1.f);
    const auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK(p.normalRTV == swap);
    CHECK(p.viewport.MaxDepth == 1.f);
    CHECK(p.viewProjUnjittered._33 == f.viewProjUnjittered._33);
    CHECK(p.prevViewProjUnjittered._43 == f.prevViewProjUnjittered._43);
    CHECK(NaniteRuntimeBackend::MakeRenderParams(f, true).viewProj._33 == f.viewProjMat._33);
    for (float z : {15.f, 18.f, 25000.f, 280000.f}) {
        const double expected = (f.viewProjMat._33 + double(f.viewProjMat._43) / z) * world.viewport.MaxDepth;
        const double actual = p.viewProj._33 + double(p.viewProj._43) / z;
        CHECK(std::abs(expected - actual) < 2. / 16777215.);
    }
    f.projMat._34 = -1.f;
    CHECK(NaniteRuntimeBackend::MakeRenderParams(f, false).viewProj._33 == f.viewProjMat._33);
    auto reject = [&](auto setup) {
        auto frame = original;
        auto observed = world;
        setup(frame, observed);
        CHECK_FALSE(observed.Apply(frame, swap));
        CHECK(frame.normalRTV == original.normalRTV);
        CHECK(frame.worldMaxDepth == 1.f);
    };
    reject([](auto& frame, auto&) { frame.frameNumber++; });
    reject([](auto& frame, auto&) { frame.isWaterReflectionPass = true; });
    reject([](auto& frame, auto&) { frame.viewport.Width -= 1; });
    reject([](auto&, auto& q) { q.main = q.normal; });
    reject([](auto&, auto& q) { q.depth = nullptr; });
    reject([](auto&, auto& q) { q.viewport.TopLeftX = 32; });
    reject([](auto&, auto& q) { q.viewport.MinDepth = .2f; });
    reject([](auto&, auto& q) { q.viewport.MaxDepth = .999968f; });
    reject([](auto&, auto& q) { q.viewport.MaxDepth = std::numeric_limits<float>::quiet_NaN(); });
    reject([](auto&, auto& q) { q.viewProj._34 = .99f; });

    // A second accumulator in the same frame must not draw the world again.
    WorldPassGate gate;
    CHECK_FALSE(gate.Rejects({}, original, swap)); // never lose the only pass
    gate.Confirm(original.frameNumber);
    CHECK(gate.Rejects({}, original, swap));
    CHECK_FALSE(gate.Rejects(world, original, swap));
    auto other = original;
    other.isWaterReflectionPass = true;
    CHECK_FALSE(gate.Rejects({}, other, swap));
    other = original;
    other.frameNumber++;
    CHECK_FALSE(gate.Rejects({}, other, swap));
}

TEST_CASE("World-space ambient preserves independent RGB rows and unclipped coefficients", "[ambient]") {
    SkyrimFrameSnapshot f;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.f / 9.f);
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, false).ambientMatrix);
    f.directionalAmbientScale = 2.f;
    f.directionalAmbientTransform[0] = {-.01f, .02f, .18f, .24f};
    f.directionalAmbientTransform[1] = {.03f, .04f, .1f, .4f};
    f.directionalAmbientTransform[2] = {.05f, -.06f, .01f, .5f};
    auto p = NaniteRuntimeBackend::MakeRenderParams(f, false);
    REQUIRE(p.ambientMatrix);
    const auto& t = *p.ambientMatrix;
    CHECK(t[0].x == -.02f);
    CHECK(t[0].y == .04f);
    CHECK(t[0].z == .36f);
    CHECK(t[0].w == .24f);
    CHECK(t[1].x == .06f);
    CHECK(t[2].y == -.12f);
    CHECK(p.groundAmbient.x == 0.f);
    CHECK(t[0].w < (p.skyAmbient.x + p.groundAmbient.x) * .5f);
    FillCamera(f, {0, 0, 200}, {100, 50, 0}, 1.f);
    auto reflected = NaniteRuntimeBackend::MakeRenderParams(f, true);
    REQUIRE(reflected.ambientMatrix);
    CHECK((*reflected.ambientMatrix)[2].y == t[2].y);
    f.directionalAmbientTransform[1].x = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, false).ambientMatrix);
}

TEST_CASE("SNV1 preserves legacy shading and SNV2 carries the ambient matrix", "[ambient]") {
    using namespace snan::viewer;
    ReplayFrame f{};
    f.world = 60;
    f.grassDistance = 30000;
    f.depthFormat = DXGI_FORMAT_D32_FLOAT;
    f.params.rtWidth = 2;
    f.params.rtHeight = 1;
    f.params.viewport = {0, 0, 2, 1, 0, 1};
    f.depth = {1, 2};
    f.cellMask = {3, 4};
    const auto dir = fs::temp_directory_path() / ("snan_ambient_" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(dir));
    struct Cleanup { fs::path dir; ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); } } cleanup{dir};
    SaveReplay(dir / "old", f);
    const auto old = ReadReplay(dir / "old");
    CHECK_FALSE(old.params.ambientMatrix);
    CHECK(old.params.skyAmbient.z == f.params.skyAmbient.z);
    f.params.ambientMatrix = AmbientRows{{{.1f,.2f,.3f,.4f}, {0,0,.5f,.6f}, {0,0,.7f,.8f}}};
    SaveReplay(dir / "new", f);
    const auto current = ReadReplay(dir / "new");
    REQUIRE(current.params.ambientMatrix);
    CHECK((*current.params.ambientMatrix)[0].y == .2f);
    CHECK((*current.params.ambientMatrix)[2].w == .8f);
    CHECK(current.depth == old.depth);
    CHECK(current.cellMask == old.cellMask);
    CHECK(fs::file_size(dir / "new") == fs::file_size(dir / "old") + 48);
    fs::resize_file(dir / "new", fs::file_size(dir / "new") - 1);
    CHECK_THROWS(ReadReplay(dir / "new"));
    (*f.params.ambientMatrix)[1].w = std::numeric_limits<float>::infinity();
    CHECK_THROWS(SaveReplay(dir / "invalid", f));
}

TEST_CASE("Winning landscape bases share one geometry asset in both streaming modes", "[synthetic][landscape]") {
    using namespace snan;
    const auto root = fs::temp_directory_path() / ("snan-landscape-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};
    REQUIRE(fs::create_directory(root / "meshes"));
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.loadOrderHash = 123;
    scan.meshes = {{"meshes\\landscape\\fixture.nif"}};
    scan.instances = {{0x901, 0x821, 0, 60}, {0x902, 0x822, 0, 60},
                      {0x903, 0x823, 0, 60}, {0x904, 0x822, 0, 60}};
    world::SaveSwldFile(root / "world.swld", scan);
    auto asset = viewer::GenerateProceduralAsset(viewer::ProceduralShape::Tower, 2u, 12u);
    REQUIRE(asset.materials.size() == 2);
    REQUIRE(asset.submeshes.size() == 2);
    for (auto& m : asset.materials) {
        m.diffusePath = "textures\\original.dds";
        m.normalPath = "textures\\original_n.dds";
    }
    asset.sourceHash = 101;
    const std::string name = "meshes/0000000000000065.snan";
    REQUIRE(SaveSnanFile(root / name, asset));
    pipeline::io::Writer w(root / "world.sman");
    w.number(0x4e414d53u);
    w.number(1u);
    w.number(1u);
    w.number(0u);
    w.number(asset.sourceHash);
    w.number(7ull);
    w.number(std::uint64_t(asset.packedTriangles.size()));
    w.number(std::uint64_t(fs::file_size(root / name)));
    w.number(2u);
    w.number(std::uint32_t(asset.clusters.size()));
    w.string(name);
    w.string("");
    w.number(1u);
    w.string(asset.materials.front().diffusePath);
    w.number(1u);
    w.string(asset.materials.front().normalPath);
    w.finish();
    const auto manifest = pipeline::LoadWorldCookManifest(root / "world.sman");
    pipeline::SnanTextureAtlas diffuse, normals;
    diffuse.sliceSize = 1;
    diffuse.paths = {"", "textures\\original.dds", "textures\\a.dds", "textures\\b.dds"};
    diffuse.pixels.resize(diffuse.paths.size() * 4, 255);
    diffuse.Save(root / "diffuse.satl");
    normals.kind = pipeline::AtlasKind::Normal;
    normals.paths = {"", "textures\\b_n.dds", "textures\\original_n.dds", "textures\\a_n.dds"};
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    viewer::Scene scene;
    std::string error;
    auto load = [&] {
        return viewer::BuildRealTamrielScene(root / "world.swld", root / "world.sman", root / "diffuse.satl",
                                             scene, nullptr, &error, options);
    };
    REQUIRE(load());
    CHECK(scene.totalMaterials == 2);
    const pipeline::LandscapeBindings swaps{
        {0x822, 0, 101, 1, 2, "textures\\a.dds", "textures\\a_n.dds"},
        {0x823, 0, 101, 0, 2, "textures\\b.dds", "textures\\b_n.dds"}};
    pipeline::SaveLandscapeTextures(root / "world.smtl", swaps, scan, manifest);
    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        const bool ok = load();
        INFO(error);
        REQUIRE(ok);
        REQUIRE(scene.instances.size() == 4);
        REQUIRE(scene.assets.size() == 1);
        CHECK(scene.texturedMaterials == 6);
        CHECK(scene.totalMaterials == 6);
        CHECK(scene.assets.front().clusters.size() == asset.clusters.size());
        const std::array<unsigned, 4> offsets{0, 2, 4, 2};
        for (size_t i = 0; i < offsets.size(); ++i) {
            const auto& inst = scene.instances[i];
            CHECK(inst.assetIndex == 0);
            CHECK(inst.materials.offset == offsets[i]);
            CHECK(inst.materials.count == 2);
        }
        CHECK_FALSE(viewer::HasCompleteLandscapeNormals(scene, {}));
        CHECK(viewer::HasCompleteLandscapeNormals(scene, normals));
        viewer::ResolveNormalAtlas(scene, normals);
        CHECK(scene.assetDiffuseSlices.front() == std::vector<unsigned>{1, 1, 1, 2, 3, 1});
        CHECK(scene.assetNormalSlices.front() == std::vector<unsigned>{2, 2, 2, 3, 1, 2});
    }
    CHECK(scene.snowColor == 0);
    scan.plainSnowProjector = true;
    scan.snow = {{0x821, 60.f, .85f}};
    world::SaveSwldFile(root / "world.swld", scan);
    pipeline::SaveLandscapeTextures(root / "world.smtl", swaps, scan, manifest, 0xffa48d79u);
    CHECK_FALSE(load()); // Missing projected noise.
    diffuse.paths.emplace_back(world::projectedNoisePath);
    diffuse.pixels.resize(diffuse.paths.size() * 4, 255);
    diffuse.Save(root / "diffuse.satl");
    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        CHECK(scene.snowColor == 0xffa48d79u);
        CHECK(scene.snowInstances == 1);
        CHECK(scene.instances[0].snow.y > 0);
        CHECK(scene.instances[1].snow.y == 0);
    }
    {
        // Constants read back from the game's own snow passes: threshold, noise strength and tiling.
        struct Seen { world::SnowLayerMaterial material; float angle, threshold, scale; };
        for (const auto& s : {Seen{{{.35f, .4f, 48.f}, .4f}, 90.f, .4f, .35f}, Seen{{{.35f, .4f, 48.f}, .4f}, 120.f, .1f, .525f},
                              Seen{{{.35f, .4f, 48.f}, .5f}, 45.f, .8243f, .1025f}, Seen{{{.225f, .82f, 1400.f}, .2f}, 50.f, .9357f, .0804f},
                              Seen{{{.35f, .2f, 50.f}, 1.5f}, 120.f, -.2f, .525f}, Seen{{{.5f, .5f, 50.f}, 9.f}, 110.f, .329f, .671f}}) {
            const auto packed = viewer::EncodeSnowMaterial(s.material, 7, s.angle);
            REQUIRE(packed.x < 0);
            const auto x = static_cast<unsigned>(-packed.x), y = static_cast<unsigned>(packed.y);
            CHECK(x >> 12 == 7);
            CHECK(std::abs((x >> 2 & 1023) / 256.f - 1.f - s.threshold) < .0021f);
            CHECK(std::abs((y >> 2 & 1023) / 256.f - s.scale) < .0021f);
            CHECK(y >> 12 == static_cast<unsigned>(s.material.falloff.noiseUvScale));
            CHECK(((x & 3) * 4 + (y & 3)) / 10.f == std::min(s.material.bumpScale, 1.5f));
        }
        CHECK(viewer::EncodeSnowMaterial({}, 7, 0.f).y == 0.f);
    }
    pipeline::SaveLandscapeTextures(root / "world.smtl", swaps, scan, manifest);
    REQUIRE(load());
    CHECK(scene.snowColor == 0);
    diffuse.paths[3] = "textures\\wrong.dds";
    diffuse.Save(root / "diffuse.satl");
    CHECK_FALSE(load());
    fs::resize_file(root / "world.smtl", 32);
    CHECK_FALSE(load());
}

TEST_CASE("Only verified quest slots survive both CPU asset loading modes", "[synthetic][quest-tree]") {
    using namespace snan;
    const auto root = fs::temp_directory_path() / ("snan-quest-test-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    } cleanup{root};
    REQUIRE(fs::create_directory(root / "meshes"));
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.loadOrderHash = 123;
    scan.meshes = {{"meshes\\winter.nif", world::FormType::Tree}, {"meshes\\summer.nif", world::FormType::Tree},
                   {"meshes\\little.nif", world::FormType::Tree}};
    scan.instances = {{0x901, 0x822, 2, 60}};
    scan.instances.front().type = world::FormType::Tree;
    world::SaveSwldFile(root / "world.swld", scan);
    auto asset = viewer::GenerateProceduralAsset(viewer::ProceduralShape::PineTree, 2u, 12u);
    REQUIRE(asset.materials.size() == 2u);
    asset.flags |= kAssetFlagFoliage;
    asset.materials[1].flags |= kMaterialFlagAlphaTest;
    const std::string color = "textures\\leaves.dds", normal = "textures\\leaves_n.dds";
    for (auto& m : asset.materials) {
        m.diffusePath = color;
        m.normalPath = normal;
    }
    pipeline::io::Writer manifest(root / "world.sman");
    manifest.number(0x4e414d53u);
    manifest.number(1u);
    manifest.number(3u);
    for (std::uint32_t i = 0; i < 3; ++i) {
        asset.sourceHash = 100u + i;
        const auto name = std::format("meshes/{:016x}-rest.snan", asset.sourceHash);
        REQUIRE(SaveSnanFile(root / name, asset));
        manifest.number(0u);
        manifest.number(asset.sourceHash);
        manifest.number(7ull);
        manifest.number(std::uint64_t(asset.packedTriangles.size()));
        manifest.number(std::uint64_t(fs::file_size(root / name)));
        manifest.number(std::uint32_t(asset.submeshes.size()));
        manifest.number(std::uint32_t(asset.clusters.size()));
        manifest.string(name);
        manifest.string("");
        manifest.number(1u);
        manifest.string(color);
        manifest.number(1u);
        manifest.string(normal);
    }
    manifest.finish();
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {"", color};
    atlas.pixels.resize(8, 255);
    atlas.Save(root / "diffuse.satl");
    atlas.kind = pipeline::AtlasKind::Normal;
    atlas.paths.back() = normal;
    world::ParentCatalog c;
    c.loadOrderHash = scan.loadOrderHash;
    c.worldspaceFormId = scan.worldspaceFormId;
    c.questMeshCount = 3;
    c.owners = {{0, "skyrim.esm"}, {0xfe004000u, "the gildergreen grows.esp"}};
    constexpr std::array<unsigned, 6> slots{0, 1, 2, 2, 1, 1};
    constexpr std::array<float, 6> sizes{1, 1, 1, 1.3f, .62f, .82f};
    for (std::uint32_t i = 0; i < 6; ++i) {
        const auto owner = i < 3 ? 0u : 0xfe004000u;
        const auto parent = owner + 0x830 + i;
        const auto slot = slots[i];
        const auto hash = 100ull + slot;
        c.parents.push_back({parent, 0x3bu, std::uint32_t(i != 0)});
        c.questTrees.push_back({i, owner + 0x840 + i, 0x820u + slot, parent, slot, 0x1a26fu,
                                owner, 0u, 0, 0, {500.f, 120.f, -3.f}, .5f, sizes[i], 0, hash,
                                world::QuestPathHash(scan.meshes[slot].path, hash)});
    }
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    viewer::Scene scene;
    std::string error;
    auto load = [&] {
        return viewer::BuildRealTamrielScene(root / "world.swld", root / "world.sman", root / "diffuse.satl",
                                             scene, nullptr, &error, options);
    };
    REQUIRE(load()); // no sidecar, no unconditional trees
    CHECK(scene.instances.size() == 1);
    CHECK(scene.assets.size() == 1);
    world::SaveParentCatalog(root / "world.spar", c);
    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        REQUIRE(scene.instances.size() == 7);
        REQUIRE(scene.assets.size() == 3);
        CHECK(viewer::HasCompleteQuestNormals(scene, atlas));
        pipeline::SnanTextureAtlas stale;
        stale.kind = pipeline::AtlasKind::Normal;
        stale.paths = {"", "textures\\other_n.dds"};
        CHECK_FALSE(viewer::HasCompleteQuestNormals(scene, stale));
        CHECK(scene.instances[0].cellIndex == viewer::CellGridIndex(0, 0));
        CHECK_FALSE(scene.instances[0].questTree);
        for (std::uint32_t i = 0; i < 6; ++i) {
            const auto& r = scene.instances[i + 1];
            CHECK(r.cellIndex == viewer::kInvalidCell);
            CHECK(r.treePlacement);
            CHECK(r.questTree);
            CHECK(r.condition == 33u + i);
            CHECK(scene.assets[r.assetIndex].sourceHash == c.questTrees[i].sourceHash);
            CHECK(r.world._41 == 500.f);
            CHECK(r.world._33 == sizes[i]);
        }
    }
    auto changed = c;
    // Distinct models cannot claim the same geometry, even with a valid path hash.
    changed.questTrees[0].sourceHash = c.questTrees[1].sourceHash;
    changed.questTrees[0].pathHash = world::QuestPathHash(scan.meshes[0].path, changed.questTrees[0].sourceHash);
    CHECK_THROWS(world::SaveParentCatalog(root / "bad.spar", changed));
    // A self-consistent but stale source must be rejected during asset loading.
    changed.questTrees[0].sourceHash = 200u;
    changed.questTrees[0].pathHash = world::QuestPathHash(scan.meshes[0].path, changed.questTrees[0].sourceHash);
    world::SaveParentCatalog(root / "world.spar", changed);
    CHECK_FALSE(load());
    ++c.questMeshCount;
    world::SaveParentCatalog(root / "world.spar", c);
    CHECK_FALSE(load());
    --c.questMeshCount;
    world::SaveParentCatalog(root / "world.spar", c);
    scan.instances.front().enableParentFormId = c.questTrees[0].marker;
    world::SaveSwldFile(root / "world.swld", scan);
    CHECK_FALSE(load());
    scan.instances.front().enableParentFormId = 0;
    scan.meshes[0].path = "meshes\\other.nif";
    world::SaveSwldFile(root / "world.swld", scan);
    CHECK_FALSE(load());
    scan.meshes[0].path = "meshes\\winter.nif";
    world::SaveSwldFile(root / "world.swld", scan);
    scene = {};
    REQUIRE(fs::remove(root / "meshes/0000000000000064-rest.snan"));
    CHECK_FALSE(load());
    options.runtimeWorldspace = 0;
    CHECK_FALSE(load());
}

TEST_CASE("Only the verified standalone child owns its site inside an active Tamriel cell",
          "[synthetic][city-house]") {
    using namespace snan;
    const auto root = fs::temp_directory_path() / ("snan-house-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    } cleanup{root};
    const auto fixture = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.meshes = {{"meshes\\architecture\\whiterun\\wrbuildings\\wrhouseexample01.nif"}};
    scan.instances = {{0x901, 0x820, 0, 60}};
    const auto path = root / "data" / scan.meshes.front().path;
    fs::create_directories(path.parent_path());
    fs::copy_file(fixture, path);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(root / "data");
    pipeline::WorldCookManifest manifest;
    REQUIRE(pipeline::CookWorld(scan, vfs, root, {}, manifest).cooked == 1);
    REQUIRE(manifest.meshes.front().extents.has_value());
    REQUIRE(pipeline::CookWorld(scan, vfs, root, {}, manifest).cacheHits == 1);
    REQUIRE(manifest.meshes.front().extents.has_value());
    REQUIRE_FALSE(manifest.diffusePaths.empty());
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {""};
    atlas.paths.append_range(manifest.diffusePaths);
    atlas.pixels.resize(4 * atlas.paths.size(), 255u);
    atlas.Save(root / "diffuse.satl");
    world::WorldInstance r{0x910, 0x820, 0, 0x1a26f};
    r.pos = {1800.f, 1400.f, -12.f};
    r.rot[2] = .68f;
    scan.cityHouses = {{r, 0x901, manifest.meshes.front().sourceHash}};
    world::SaveSwldFile(root / "world.swld", scan);
    viewer::RealTamrielLoadOptions options;
    options.runtimeWorldspace = 60;
    viewer::Scene scene;
    std::string error;
    auto load = [&] {
        return viewer::BuildRealTamrielScene(root / "world.swld", root / "tamriel.sman", root / "diffuse.satl",
                                             scene, nullptr, &error, options);
    };
    for (bool streaming : {false, true}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        REQUIRE(scene.instances.size() == 2);
        CHECK(scene.instances.front().cellIndex == viewer::CellGridIndex(0, 0));
        const auto& added = scene.instances.back();
        CHECK(added.cellIndex == viewer::kInvalidCell);
        CHECK(added.assetIndex == scene.instances.front().assetIndex);
        CHECK(added.world._41 == r.pos[0]);
        CHECK(added.world._42 == r.pos[1]);
        CHECK(added.world._43 == r.pos[2]);
        CHECK(added.condition == 0);
        CHECK_FALSE(added.treePlacement);
    }
    scan.cityHouses.front().sourceHash ^= 1;
    world::SaveSwldFile(root / "world.swld", scan);
    REQUIRE_FALSE(load());
    CHECK(error.contains("Standalone house"));
    scan.cityHouses.clear();
    world::SaveSwldFile(root / "world.swld", scan);
    REQUIRE(load());
    REQUIRE(scene.instances.size() == 1);
    CHECK(scene.instances.front().cellIndex == viewer::CellGridIndex(0, 0));
}

TEST_CASE("Packaged cache load checks the virtual Data root before opening geometry", "[synthetic][profile-sources]") {
    using namespace snan;
    const auto root = fs::temp_directory_path() / ("snan-profile-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    const auto data = root / "Data";
    const auto plugin = data / "SKSE/Plugins/SkyrimNanite";
    const auto cache = NaniteRuntimeBackend::CacheDirectory(plugin, 60);
    fs::create_directories(cache);
    fs::create_directories(data / "meshes");
    std::ofstream(cache / "world.swld") << "placements";
    std::ofstream(cache / "world.sman") << "geometry";
    std::ofstream(data / "meshes/rock.nif") << "rock";
    const std::array<uint32_t, 3> header{0x34534554u, 0u, 0u};
    std::ofstream(data / "Primary.esm", std::ios::binary).write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    world::Mo2Profile profile;
    profile.plugins.push_back(data / "Primary.esm");
    auto s = pipeline::BeginProfileSources(profile);
    s.world = 60;
    s.loadOrderHash = 987;
    world::VirtualFileSystem vfs;
    const std::array roots{data};
    const std::array<std::string_view, 1> dirs{"meshes"};
    vfs.MountIndexedLooseRoots(roots, dirs);
    const std::array assets{std::string("meshes/rock.nif")};
    pipeline::CaptureProfileAssets(s, vfs, assets);
    NaniteRuntimeBackend backend(plugin);
    CHECK_FALSE(backend.VerifyCacheSources(60).has_value());
    std::ofstream(cache / "build.json") << "{}";
    CHECK_THROWS(backend.VerifyCacheSources(60));
    pipeline::SaveProfileSources(cache / "world.ssrc", s);
    CHECK_THROWS(backend.VerifyCacheSources(60));
    backend.SetLoadedPlugins(s.full, s.light);
    CHECK(backend.VerifyCacheSources(60) == 987);
    s.world = 1;
    pipeline::SaveProfileSources(cache / "world.ssrc", s);
    CHECK_THROWS(backend.VerifyCacheSources(60));
    s.world = 60;
    pipeline::SaveProfileSources(cache / "world.ssrc", s);
    std::ofstream(data / "meshes/rock.nif") << "a different winner";
    CHECK_THROWS(backend.VerifyCacheSources(60));
    CHECK_FALSE(backend.IsDatasetReady());

    // A build outside Data. Size and time are enough, a real change is reported once per check.
    const auto own = root / "Cache/build-1";
    fs::create_directories(own);
    fs::rename(cache, own / "0000003C");
    std::vector<std::string> reports;
    NaniteRuntimeBackend automatic(plugin);
    automatic.UseCache(own, [&](const std::string& reason) { reports.push_back(reason); });
    CHECK(automatic.SeasonDirectory(60) == own / "0000003C");
    automatic.SetLoadedPlugins(s.full, s.light);
    std::ofstream(data / "meshes/rock.nif") << "rock";
    CHECK_THROWS(automatic.VerifyCacheSources(60)); // Same size, newer time
    REQUIRE(reports.size() == 1);
    CHECK(reports[0].contains("rock.nif"));
    fs::last_write_time(data / "meshes/rock.nif", fs::file_time_type(fs::file_time_type::duration(
        std::int64_t(std::ranges::find(s.assets, "meshes\\rock.nif", &pipeline::ProfileSources::Entry::path)->written))));
    CHECK(automatic.VerifyCacheSources(60) == 987);
    CHECK(reports.size() == 1);
}

TEST_CASE("Backend distinguishes intentional partial cooks from damaged runtime caches") {
    using namespace snan;
    const auto root = fs::temp_directory_path() / ("snan-runtime-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    } cleanup{root};

    // The static and tree variants produce distinct cooked assets. One missing source is intentional.
    const auto fixture = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    fs::create_directories(root / "data/meshes");
    fs::copy_file(fixture, root / "data/meshes/rock.nif");
    fs::copy_file(fixture, root / "data/meshes/tree.nif");
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(root / "data");
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 0x3C;
    scan.meshes = {{"meshes\\rock.nif"}, {"meshes\\tree.nif", world::FormType::Tree}, {"meshes\\missing.nif"}};
    for (std::uint32_t i = 0; i < scan.meshes.size(); ++i)
        scan.instances.push_back({i + 1, i + 101, i, scan.worldspaceFormId});
    world::SaveSwldFile(root / "world.swld", scan);
    pipeline::WorldCookManifest manifest;
    const auto stats = pipeline::CookWorld(scan, vfs, root, {}, manifest);
    REQUIRE(stats.cooked == 2);
    REQUIRE(stats.failed == 1);
    REQUIRE_FALSE(manifest.diffusePaths.empty());

    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {"", manifest.diffusePaths.front()};
    atlas.pixels.resize(8, 255u);
    atlas.Save(root / "diffuse.satl");
    viewer::RealTamrielLoadOptions options;
    viewer::Scene scene;
    std::string error;
    auto load = [&] {
        return viewer::BuildRealTamrielScene(root / "world.swld", root / "tamriel.sman", root / "diffuse.satl",
                                             scene, nullptr, &error, options);
    };
    options.runtimeWorldspace = 0x1234;
    REQUIRE_FALSE(load());
    CHECK(error.contains("worldspace"));
    options.runtimeWorldspace = scan.worldspaceFormId;
    for (bool streaming : {true, false}) {
        options.diskBackedGeometry = streaming;
        REQUIRE(load());
        CHECK(scene.instances.size() == 2);
        CHECK(scene.skippedInstances == 1);
    }
    atlas.kind = pipeline::AtlasKind::Normal;
    atlas.Save(root / "diffuse.satl");
    REQUIRE_FALSE(load());
    CHECK(error.contains("diffuse atlas"));
    atlas.kind = pipeline::AtlasKind::Diffuse;
    atlas.Save(root / "diffuse.satl");

    const auto mesh = root / manifest.meshes[1].snanRelPath;
    SnanAsset wrongSource;
    REQUIRE(LoadSnanFile(mesh, wrongSource));
    wrongSource.sourceHash ^= 1;
    REQUIRE(SaveSnanFile(mesh, wrongSource));
    for (bool streaming : {true, false}) {
        options.diskBackedGeometry = streaming;
        REQUIRE_FALSE(load());
        CHECK(error.contains(manifest.meshes[1].snanRelPath));
    }
    fs::resize_file(mesh, 4);
    REQUIRE_FALSE(load());
    REQUIRE(fs::remove(mesh));
    options.diskBackedGeometry = true;
    REQUIRE_FALSE(load());
    options.runtimeWorldspace = 0; // the standalone diagnostic viewer may still show surviving assets
    REQUIRE(load());
    CHECK(scene.instances.size() == 1);
}

namespace {
// Just enough of the plugin format for the water heights.
using Blob = std::vector<std::uint8_t>;
template <class T> Blob Pod(T value) {
    Blob bytes(sizeof(value));
    std::memcpy(bytes.data(), &value, bytes.size());
    return bytes;
}
Blob Text(std::string_view s) { return {s.begin(), s.end()}; }
Blob Join(std::initializer_list<Blob> parts) {
    Blob bytes;
    for (const auto& part : parts) bytes.append_range(part);
    return bytes;
}
Blob Sub(std::string_view type, const Blob& body) { return Join({Text(type), Pod(std::uint16_t(body.size())), body}); }
// One stored block is a valid zlib stream.
Blob Deflate(const Blob& raw) {
    std::uint32_t a = 1, b = 0;
    for (const auto v : raw) b = (b + (a = (a + v) % 65521)) % 65521;
    Blob sum = Pod(b << 16 | a);
    std::ranges::reverse(sum);
    const auto n = std::uint16_t(raw.size());
    return Join({{0x78, 0x01, 0x01}, Pod(n), Pod(std::uint16_t(~n)), raw, sum});
}
Blob Record(std::string_view type, std::uint32_t id, std::uint32_t flags, Blob data) {
    if (flags & 0x40000u) data = Join({Pod(std::uint32_t(data.size())), Deflate(data)});
    return Join({Text(type), Pod(std::uint32_t(data.size())), Pod(flags), Pod(id), Blob(8), data});
}
Blob Group(const Blob& label, std::uint32_t kind, const Blob& members) {
    return Join({Text("GRUP"), Pod(std::uint32_t(24 + members.size())), label, Pod(kind), Blob(8), members});
}
Blob Header(const std::vector<std::string>& masters, std::uint32_t flags = 0) {
    Blob body = Sub("HEDR", Blob(12));
    for (const auto& m : masters) body = Join({body, Sub("MAST", Join({Text(m), {0}})), Sub("DATA", Blob(8))});
    return Record("TES4", 0, flags, body);
}
Blob Cell(std::uint32_t id, int x, int y, std::optional<float> water = {}, std::uint32_t flags = 0) {
    return Record("CELL", id, flags, Join({Sub("DATA", Blob(2)), Sub("XCLC", Join({Pod(x), Pod(y), Blob(4)})),
                                         water ? Sub("XCLW", Pod(*water)) : Blob{}}));
}
// `loose` stands where the game keeps the persistent cell, before the blocks.
Blob World(std::uint32_t id, const Blob& fields, const Blob& cells, const Blob& loose = {}, std::uint32_t flags = 0) {
    return Group(Text("WRLD"), 0, Join({Record("WRLD", id, flags, fields),
        Group(Pod(id), 1, Join({loose, Group(Pod(0u), 4, Group(Pod(0u), 5, cells))}))}));
}
Blob Heights(float land, float water) { return Sub("DNAM", Join({Pod(land), Pod(water)})); }
void Save(const fs::path& path, const Blob& bytes) {
    std::ofstream out(path, std::ios::binary);
    REQUIRE(out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size())).good());
}
} // namespace

TEST_CASE("Cell water heights follow the load order and the worldspace defaults", "[water]") {
    const auto root = fs::temp_directory_path() / ("snan-water-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    const auto at = [](const CellWaterHeights& w, int x, int y) { return w.heights.at(snan::viewer::CellGridIndex(x, y)); };
    constexpr float kSea = -14000.f, kNone = CellWaterHeights::kNone;

    // Skyrim.esm writes "the default" as FLT_MAX and as 4294953216.
    const auto references = Group(Pod(0x106u), 6, Blob(10, 0xff)); // never opened
    Save(root / "Skyrim.esm", Join({Header({}, 1),
        Group(Text("CELL"), 0, Group(Pod(0u), 2, Group(Pod(0u), 3, Cell(0x200, 6, -4, 55.f)))), // interiors
        World(0x3c, Heights(-27000.f, kSea),
              Join({Cell(0x106, 6, -4, -4700.f), references, Cell(0x107, 7, -4, FLT_MAX), Cell(0x108, 8, -4, 4294953216.f),
                    Cell(0x109, 9, -4), Cell(0x10a, 10, -4, -2147483648.f), Cell(0x10b, 11, -4, -4500.f),
                    Cell(0x10c, 12, -4, 77.f, 0x20), Cell(0x10d, 500, -4, 77.f)}),
              Cell(0x100, 0, 0, 99.f, 0x400)),
        World(0x99, {}, Cell(0x300, 6, -4, 123.f))}));
    // An override without heights keeps the worldspace's own, but a cell is replaced as a whole.
    Save(root / "Patch.esp", Join({Header({"Skyrim.esm"}), World(0x3c, Sub("EDID", {0}),
        Join({Cell(0x106, 6, -4, -4650.f, 0x40000), Cell(0x10b, 11, -4), Cell(0x01000800, 13, -4, -4600.f)}))}));
    // A small world on a light plugin whose land and water come from Tamriel, and one that keeps its own.
    const auto parent = [](unsigned flags) { return Join({Sub("WNAM", Pod(0x3cu)), Sub("PNAM", Pod(std::uint16_t(flags)))}); };
    Save(root / "Island.esl", Join({Header({"Skyrim.esm"}, 0x200), World(0x01000801, parent(1), Join({Cell(0x01000802, -1, 2), Cell(0x01000803, 0, 2, 40.f)})),
                                    World(0x01000804, Join({parent(4), Heights(0.f, 12.f)}), Cell(0x01000805, 3, 3))}));
    // Neither may change anything: the game does not load a plugin without its master.
    Save(root / "Orphan.esp", Join({Header({"Gone.esm"}), World(0x3c, Heights(0.f, 1.f), Cell(0x106, 6, -4, 1.f))}));
    auto broken = Join({Header({"Skyrim.esm"}), World(0x3c, {}, Cell(0x106, 6, -4, 2.f))});
    broken.resize(broken.size() - 5);
    Save(root / "Broken.esp", broken);
    // A compressed record whose stream is damaged. xEdit and the game may still open the rest of the file.
    auto damaged = Record("CELL", 0x01000123, 0x40000u, Join({Sub("XCLC", Join({Pod(6), Pod(-4), Blob(4)})), Sub("XCLW", Pod(3.f))}));
    damaged[damaged.size() - 2] ^= 0xffu; // in the Adler-32 checksum
    Save(root / "Damaged.esp", Join({Header({"Skyrim.esm"}), World(0x3c, {}, damaged)}));

    const std::vector<std::string> full{"skyrim.esm", "patch.esp", "orphan.esp", "broken.esp", "absent.esp"}, light{"island.esl"};
    const std::vector<fs::path> files{root / "Skyrim.esm", root / "Patch.esp", root / "Island.esl",
                                      root / "Orphan.esp", root / "Broken.esp", root / "absent.esp"};
    const auto read = [&](std::uint32_t world, std::size_t count = 6) {
        return ReadCellWaterHeights(std::span(files).first(count), full, light, world);
    };
    const auto vanilla = read(0x3c, 1);
    REQUIRE(vanilla.heights.size() == 256u * 256u);
    CHECK(vanilla.standard == kSea);
    CHECK(vanilla.cells == 6);
    CHECK(vanilla.own == 3);
    CHECK(vanilla.skipped == 0);
    CHECK(at(vanilla, 6, -4) == -4700.f);
    CHECK(at(vanilla, 7, -4) == kSea);
    CHECK(at(vanilla, 8, -4) == kSea);
    CHECK(at(vanilla, 9, -4) == kSea);
    CHECK(at(vanilla, 10, -4) == -2147483648.f);
    CHECK(at(vanilla, 11, -4) == -4500.f);
    for (const int x : {0, 12, 13}) CHECK(at(vanilla, x, x ? -4 : 0) == kNone); // persistent, deleted, not made yet

    const auto patched = read(0x3c);
    CHECK(patched.standard == kSea);
    CHECK(patched.cells == 7);
    CHECK(patched.skipped == 2);
    CHECK(at(patched, 6, -4) == -4650.f);
    CHECK(at(patched, 7, -4) == kSea);
    CHECK(at(patched, 11, -4) == kSea);
    CHECK(at(patched, 13, -4) == -4600.f);

    const auto island = read(0xfe000801);
    CHECK(island.cells == 2);
    CHECK(at(island, -1, 2) == kSea);
    CHECK(at(island, 0, 2) == 40.f);
    CHECK(at(read(0xfe000804), 3, 3) == 12.f);
    const auto noDefault = read(0x99);
    CHECK(noDefault.standard == kNone);
    CHECK(at(noDefault, 6, -4) == 123.f);
    CHECK(read(0x1234).heights.empty());
    std::stop_source stop;
    stop.request_stop();
    CHECK(ReadCellWaterHeights(files, full, light, 0x3c, stop.get_token()).heights.empty());

    // A damaged plugin is named with the record, and leaves the heights of the plugins before it.
    std::vector<std::string> withDamaged = full;
    withDamaged.push_back("damaged.esp");
    std::vector<fs::path> damagedFiles = files;
    damagedFiles.push_back(root / "Damaged.esp");
    const auto named = ReadCellWaterHeights(damagedFiles, withDamaged, light, 0x3c);
    CHECK(named.skipped == 3);
    CHECK(at(named, 6, -4) == -4650.f);
    REQUIRE(named.problems.size() == 3);
    CHECK(named.problems[0].starts_with("Broken.esp: "));
    CHECK(named.problems[1] == "absent.esp: Missing file");
    CHECK(named.problems[2] == "Damaged.esp: CELL 01000123: Damaged compressed record");
}

TEST_CASE("Whiterun's creek is far above Tamriel's sea in Skyrim.esm", "[water][corpus]") {
    const fs::path file = L"D:/Lorerim/Stock Game/Data/Skyrim.esm";
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) SKIP("No Skyrim.esm");
    const std::array files{file};
    const std::array<std::string, 1> full{"skyrim.esm"};
    const auto water = ReadCellWaterHeights(files, full, {}, 0x3c);
    CHECK(water.skipped == 0);
    CHECK(water.standard == -14000.f);
    CHECK(water.cells == 11186);
    CHECK(water.own == 519);
    for (const auto& [x, y, z] : {std::tuple{5, -4, -4700.f}, {6, -4, -4700.f}, {7, -4, -4700.f}, {8, -5, -4500.f}, {8, -6, -3750.f}})
        CHECK(water.heights.at(snan::viewer::CellGridIndex(x, y)) == z);
}

TEST_CASE("Only a verified interior round trip can reactivate the same exterior upload",
          "[synthetic][exterior-cache][profile-sources]") {
    using namespace snan;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
#ifdef SNAN_HARDWARE_TESTS
    UINT flags = D3D11_CREATE_DEVICE_DEBUG;
    if (FAILED(viewer::CreateStandaloneDevice(flags, &device, &context)))
        SKIP("No hardware D3D11 adapter");
#else
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                        D3D11_SDK_VERSION, &device, nullptr, &context)));
#endif
    const auto root = fs::temp_directory_path() / ("snan-return-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    const auto data = root / "Data";
    const auto plugin = data / "SKSE/Plugins/SkyrimNanite";
    const auto cache = NaniteRuntimeBackend::CacheDirectory(plugin, 60);
    fs::create_directories(cache);
    fs::create_directories(data / "meshes");
    const auto shaders = viewer::StandaloneShaders(fs::path(PROJECT_ROOT) / "src/viewer/Shaders");
    fs::copy(shaders, plugin / "Shaders", fs::copy_options::recursive);
    // Inject a one-frame triangle overflow into this fixture's private shader
    // copy. Exercising asynchronous GPU readback must not require 33M triangles.
    {
        const auto path = plugin / "Shaders/NaniteCullCS.hlsl";
        std::ifstream input(path);
        std::string text{std::istreambuf_iterator<char>{input}, {}};
        input.close();
        constexpr std::string_view marker = "if (drawCount < count)";
        const auto pos = text.find(marker);
        REQUIRE(pos != std::string::npos);
        text.replace(pos, marker.size(), "if (drawCount < count || ErrorThresholdPx < 0.2f || ErrorThresholdPx > 11.5f)");
        std::ofstream output(path);
        REQUIRE((output << text).good());
    }
    const auto source = data / "meshes/rock.nif";
    const auto fixture = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    const auto portable = shaders.parent_path() / fixture.filename();
    fs::copy_file(fs::is_regular_file(portable) ? portable : fixture, source);
    Save(data / "Primary.esm", Join({Header({}), World(60, Heights(0.f, -14000.f), Cell(0x820, 0, 0, -4700.f))}));
    world::Mo2Profile profile;
    profile.plugins.push_back(data / "Primary.esm");
    world::VirtualFileSystem vfs;
    const std::array roots{data};
    const std::array<std::string_view, 1> dirs{"meshes"};
    vfs.MountIndexedLooseRoots(roots, dirs);
    world::ScannedWorldspace scan;
    scan.worldspaceFormId = 60;
    scan.loadOrderHash = 987;
    scan.meshes = {{"meshes\\rock.nif"}};
    scan.instances = {{0x900, 0x820, 0, 60}};
    scan.instances.front().enableParentFormId = 0x110;
    world::SaveSwldFile(cache / "world.swld", scan);
    world::SaveParentCatalog(cache / "world.spar", {987, 60, {{0, "primary.esm"}}, {{0x110, 0x3b, 0}}});
    pipeline::WorldCookManifest manifest;
    REQUIRE(pipeline::CookWorld(scan, vfs, cache, {}, manifest).cooked == 1);
    fs::copy_file(cache / "tamriel.sman", cache / "world.sman");
    REQUIRE_FALSE(manifest.diffusePaths.empty());
    pipeline::SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {""};
    atlas.paths.append_range(manifest.diffusePaths);
    atlas.pixels.resize(4 * atlas.paths.size(), 255u);
    atlas.Save(cache / "diffuse.satl");
    // A red BC1 source and white SATL let the recorded colors prove which
    // shader actually ran. Resolve these through the same virtual Data root.
    for (const auto& name : manifest.diffusePaths) {
        const auto path = world::NormalizeVirtualPath(name);
        REQUIRE(path.starts_with("textures\\"));
        fs::create_directories((data / path).parent_path());
        std::array<UINT, 34> dds{};
        dds[0] = 0x20534444; dds[1] = 124; dds[2] = 0x81007;
        dds[3] = dds[4] = 4;
        dds[5] = 8; dds[19] = 32; dds[20] = 4; dds[21] = 0x31545844;
        dds[27] = 0x1000; dds[32] = 0xf800;
        std::ofstream out(data / path, std::ios::binary);
        REQUIRE(out.write(reinterpret_cast<const char*>(dds.data()), sizeof(dds)).good());
    }
    const std::array<std::string_view, 2> allDirs{"meshes", "textures"};
    world::VirtualFileSystem resolved;
    resolved.MountIndexedLooseRoots(roots, allDirs);
    auto sources = pipeline::BeginProfileSources(profile);
    sources.world = scan.worldspaceFormId;
    sources.loadOrderHash = scan.loadOrderHash;
    auto assets = manifest.diffusePaths;
    assets.push_back("meshes/rock.nif");
    pipeline::CaptureProfileAssets(sources, resolved, assets);
    pipeline::SaveProfileSources(cache / "world.ssrc", sources);

    D3D11_TEXTURE2D_DESC td{};
    td.Width = td.Height = 96;
    td.MipLevels = td.ArraySize = td.SampleDesc.Count = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> color, depth;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &color)));
    REQUIRE(SUCCEEDED(device->CreateRenderTargetView(color.Get(), nullptr, &rtv)));
    td.Format = DXGI_FORMAT_R24G8_TYPELESS;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &depth)));
    D3D11_DEPTH_STENCIL_VIEW_DESC dsvDesc{};
    dsvDesc.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    dsvDesc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    REQUIRE(SUCCEEDED(device->CreateDepthStencilView(depth.Get(), &dsvDesc, &dsv)));
    ComPtr<ID3D11ShaderResourceView> sceneDepth;
    D3D11_SHADER_RESOURCE_VIEW_DESC sceneDesc{};
    sceneDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sceneDesc.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    sceneDesc.Texture2D.MipLevels = 1;
    REQUIRE(SUCCEEDED(device->CreateShaderResourceView(depth.Get(), &sceneDesc, &sceneDepth)));
    NaniteRuntimeBackend backend(plugin, root);
    backend.SetLoadedPlugins(sources.full, sources.light);
    backend.OnDeviceReady(device.Get(), context.Get());
    REQUIRE(backend.IsRendererReady());
    SkyrimFrameSnapshot frame;
    frame.settings.geometryPoolMB = 8;
    frame.device = device.Get();
    frame.context = context.Get();
    frame.mainRTV = rtv.Get();
    frame.mainDSV = dsv.Get();
    frame.viewport = {0, 0, 96, 96, 0, 1};
    frame.rtWidth = frame.rtHeight = 96;
    frame.worldspaceFormId = 60;
    FillCamera(frame, {0, -1000, 100}, {}, 1.f);
    auto change = [&](std::uint32_t id, WorldChange kind) {
        backend.OnWorldspaceChanged(id, "", frame.settings, kind);
        CHECK_FALSE(backend.IsDatasetReady());
        CHECK_FALSE(backend.GetParentCatalog());
        CHECK(backend.ResolveShadowDiffuseAtlasSlice(atlas.paths[1]) == 0);
    };
    float clearDepth = 1.f;
    auto draw = [&] {
        ++frame.frameNumber;
        context->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, clearDepth, 0);
        backend.OnRenderDistantWorld(frame);
        context->Flush();
    };
    auto waitFor = [&](auto done) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!done() && std::chrono::steady_clock::now() < until) {
            draw();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        REQUIRE(done());
    };
    auto active = [&](std::uint64_t uploads) {
        waitFor([&] { return backend.IsDatasetReady(); });
        REQUIRE(backend.GetParentCatalog());
        CHECK(backend.CompletedUploads() == uploads);
        CHECK(backend.ResolveShadowDiffuseAtlasSlice(atlas.paths[1]) == 1);
        CHECK(backend.Renderer().CellWaterReady()); // also after a return without an upload
    };
    auto inside = [&] {
        const auto index = backend.Renderer().NextFrameIndex();
        change(0, WorldChange::EnterInterior);
        draw(); // an old exterior callback must not submit anything
        CHECK(backend.Renderer().NextFrameIndex() == index);
        REQUIRE(backend.Renderer().Summary().instanceCount == 1);
    };
    bool photoRun = false, sourceRun = false, rasterRun = false;
    unsigned overflowPass = 0;
    SECTION("Record both static cuts and leave the reflection and regular pass alone") { photoRun = true; }
    SECTION("The source worker serves the held view and releases it on camera change") { sourceRun = true; }
    SECTION("Disk streaming and retained upload") {}
    SECTION("A packaged world needs a valid catalog but tolerates missing individual controls") {
        const auto logs = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(128);
        spdlog::default_logger()->sinks().push_back(logs);
        struct CleanupLogs {
            NaniteRuntimeBackend& backend;
            ~CleanupLogs() {
                backend.OnShutdown();
                spdlog::default_logger()->sinks().pop_back();
            }
        } cleanupLogs{backend};
        const auto logged = [&](std::string_view text) {
            return std::ranges::any_of(logs->last_formatted(), [&](const auto& line) { return line.contains(text); });
        };
        const auto catalog = cache / "world.spar";
        REQUIRE(fs::remove(catalog));
        for (const bool corrupt : {false, true}) {
            if (corrupt) std::ofstream(catalog, std::ios::binary) << "invalid";
            // Bind the new files so this exercises the loader itself after source validation.
            pipeline::SaveProfileSources(cache / "world.ssrc", sources);
            change(60, WorldChange::Replace);
            waitFor([&] { return logged(corrupt ? "Invalid enable parent data" : "missing world.spar"); });
            CHECK_FALSE(backend.IsDatasetReady());
            CHECK_FALSE(backend.GetParentCatalog());
            CHECK(backend.CompletedUploads() == 0);
        }
        world::SaveParentCatalog(catalog, {987, 60, {{0, "primary.esm"}}, {{0x110, 0x3b, 0}}});
        scan.instances.push_back({0x16ece, 0x820, 0, 60});
        scan.instances.back().enableParentFormId = 0x16ecf;
        world::SaveSwldFile(cache / "world.swld", scan);
        pipeline::SaveProfileSources(cache / "world.ssrc", sources);
        change(60, WorldChange::Replace);
        active(1);
        CHECK(backend.Renderer().Summary().instanceCount == 1);
        CHECK(logged("1 of 2 conditional links unresolved"));
        CHECK(logged("parent=00016ECF refs=1 first REFR=00016ECE flags=00"));
        return;
    }
    SECTION("Video memory is reported with the first draw and freed under pressure indoors") {
        const auto logs = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(256);
        spdlog::default_logger()->sinks().push_back(logs);
        struct CleanupLogs {
            NaniteRuntimeBackend& backend;
            ~CleanupLogs() {
                backend.OnShutdown();
                spdlog::default_logger()->sinks().pop_back();
            }
        } cleanupLogs{backend};
        const auto lines = [&](std::string_view tag) {
            std::vector<std::string> found;
            for (const auto& line : logs->last_formatted())
                if (line.contains(tag)) found.push_back(line);
            return found;
        };
        change(60, WorldChange::Replace);
        CHECK(lines("[VRAM]").empty());
        active(1);
        draw();
        draw();
        const auto reports = lines("[VRAM]");
        REQUIRE(reports.size() == 1);
        const auto value = [&](std::string_view name) {
            const auto at = reports[0].find(std::format(" {}=", name));
            REQUIRE(at != std::string::npos);
            return std::stod(reports[0].substr(at + name.size() + 2));
        };
        const auto use = backend.MeasureVideoMemory();
        const auto& scene = backend.Renderer().Summary();
        CHECK(use.geometry == scene.geometryBytes);
        CHECK(std::abs(value("geometry") - scene.geometryBytes / 1048576.0) < 0.1);
        CHECK(use.diffuse == 4 * atlas.paths.size()); // one texel per slice
        CHECK(use.work > scene.visibleTriangleBytes + scene.candidateBytes + scene.clusterScratchBytes);
        double sum = 0;
        for (const auto* name : {"geometry", "scene", "diffuse", "normals", "glow", "grass", "work", "targets", "other"})
            sum += value(name);
        CHECK(std::abs(sum - value("pluginTotal")) < 0.51); // nine rounded parts
        CHECK(std::abs(use.Total() / 1048576.0 - value("pluginTotal")) < 0.1);
        REQUIRE(lines("[WorkBuffers]").size() == 1);
        CHECK(lines("[WorkBuffers]")[0].contains("windows=1 "));

        inside();
        CHECK(backend.MeasureVideoMemory().geometry == use.geometry); // kept for the way back
        CHECK(backend.MeasureVideoMemory().diffuse == use.diffuse);
        // The game thread asks this every 120 frames indoors.
        constexpr std::uint64_t budget = 7291ull << 20;
        REQUIRE_FALSE(KeepCachedExterior(budget / 10 * 9, budget));
        change(0, WorldChange::Replace);
        const auto freed = backend.MeasureVideoMemory();
        CHECK(freed.geometry + freed.scene + freed.diffuse + freed.normals + freed.glow + freed.grass == 0);
        CHECK(freed.targets == use.targets);
        CHECK(backend.Renderer().Summary().instanceCount == 0);
        change(60, WorldChange::Replace);
        active(2);
        draw();
        CHECK(lines("[VRAM]").size() == 2);
        return;
    }
    SECTION("A fifth submission cannot displace main raster metadata in a saturated ring") { rasterRun = true; }
    SECTION("The fifth main pass overflows a saturated ring") { overflowPass = 5; }
    SECTION("The sixth main pass overflows before a clean seventh pass") { overflowPass = 6; }
    if (rasterRun) {
        change(60, WorldChange::Replace);
        active(1);
        const auto& renderer = backend.Renderer();
        backend.DeferReadbacksForTests(true);
        backend.OnGridWorldChanged();
        const auto start = renderer.NextFrameIndex();
        draw();
        auto reflection = frame;
        reflection.isWaterReflectionPass = true;
        reflection.passRTV = rtv.Get();
        reflection.passDSV = dsv.Get();
        reflection.settings.errorThresholdPx = 4.f; // reflection-only overflow
        for (unsigned i = 0; i < viewer::kQueryRingSize; ++i) {
            reflection.frameNumber = ++frame.frameNumber;
            backend.OnRenderWaterReflection(reflection);
        }
        REQUIRE(renderer.NextFrameIndex() == start + 5);
        CHECK(backend.MainRasterStatus().mode == RasterStatus::Mode::Waiting);
        context->Flush();
        backend.DeferReadbacksForTests(false);
        CHECK(renderer.LatestStats().frameIndex == start + 3);
        CHECK(renderer.LatestMainStats().frameIndex == start);
        CHECK_FALSE(renderer.RejectedMainFrame());
        const auto raster = backend.MainRasterStatus();
        CHECK(raster.mode == RasterStatus::Mode::Hardware);
        CHECK(raster.software == 0);
        CHECK(raster.hardware > 0);
        CHECK(raster.hardware == renderer.LatestMainStats().VisibleTriangles());
        backend.OnShutdown();
        CheckBackendDebugMessages(device.Get());
        return;
    }
    if (overflowPass) {
        change(60, WorldChange::Replace);
        active(1);
        const auto& renderer = backend.Renderer();
        backend.DeferReadbacksForTests(true);
        const auto start = renderer.NextFrameIndex();
        for (unsigned i = 1; i < overflowPass; ++i) draw();
        frame.settings.errorThresholdPx = 0.1f;
        draw();
        frame.settings.errorThresholdPx = 2.f;
        draw(); // clear the stats UAV before any CPU readback
        REQUIRE(backend.IsDatasetReady());
        backend.DeferReadbacksForTests(false);
        CHECK(renderer.LatestStats().frameIndex == start + 3);
        CHECK(renderer.LatestStats().OverflowFlags() == 0);
        REQUIRE(renderer.RejectedMainFrame());
        CHECK(renderer.RejectedMainFrame()->OverflowFlags() == 0x10u);
        draw();
        CHECK_FALSE(backend.IsDatasetReady());
        CHECK_FALSE(backend.GetParentCatalog());
        CHECK(renderer.Summary().instanceCount == 0);
        CHECK_FALSE(renderer.CellWaterReady());
        backend.OnShutdown();
        CheckBackendDebugMessages(device.Get());
        return;
    }
    if (sourceRun) {
        using photo::TextureState;
        // A request is Loading from its first frame, but its own load only begins once the last loader thread has
        // exited. Until then a changed view has nothing to cancel. The log tells when a load has begun.
        const auto logs = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(256);
        spdlog::default_logger()->sinks().push_back(logs);
        struct CleanupLogs {
            NaniteRuntimeBackend& backend;
            ~CleanupLogs() {
                backend.OnShutdown();
                spdlog::default_logger()->sinks().pop_back();
            }
        } cleanupLogs{backend};
        const auto begun = [&] {
            return std::ranges::count_if(logs->last_formatted(),
                                         [](const auto& line) { return line.contains("[PhotoDDS] requesting"); });
        };
        const auto load = [&] {
            const auto before = begun();
            frame.sourceTextures = true;
            waitFor([&] { return begun() > before; });
            REQUIRE(backend.PhotoTextureStatus().state == TextureState::Loading);
        };
        frame.settings.geometryPoolMB = 0;
        frame.settings.sceneDepthHiZ = true;
        frame.depthSRV = sceneDepth.Get();
        frame.sunAmbient = {1, 1, 1};
        REQUIRE(manifest.meshes[0].extents);
        const auto& bounds = *manifest.meshes[0].extents;
        const auto& a = bounds.lo;
        const auto& b = bounds.hi;
        XMFLOAT3 target{(a[0]+b[0])*.5f, (a[1]+b[1])*.5f, (a[2]+b[2])*.5f};
        const float distance = std::max({b[0]-a[0], b[1]-a[1], b[2]-a[2], 30.f})*1.6f;
        FillCamera(frame, {target.x, target.y-distance, target.z+distance*.3f}, target, 1.f);
        change(60, WorldChange::Replace);
        active(1);
        REQUIRE(backend.SetParentMask(*backend.GetParentCatalog(), std::array{1u}));
        frame.fullGeometry = frame.sourceTextures = true;
        // A fully occluding native surface should leave no survey requests.
        clearDepth = 0.f;
        draw();
        CHECK(backend.PhotoTextureStatus().state == TextureState::Failed);
        CHECK(std::string_view(backend.PhotoTextureStatus().error).contains("No visible"));
        CHECK(backend.IsDatasetReady());
        clearDepth = 1.f;
        frame.sourceTextures = false;
        draw();
        load();
        waitFor([&] {return backend.PhotoTextureStatus().state != TextureState::Loading;});
        const auto ready = backend.PhotoTextureStatus();
        INFO(ready.error);
        REQUIRE(ready.state == TextureState::Ready);
        CHECK(ready.loaded > 0);
        CHECK(ready.loaded == ready.requested);
        auto record = [&](bool use) {
            frame.sourceTextures = use;
            photo::CaptureResult result;
            frame.recordSpot = &result;
            const float black[4]{};
            context->ClearRenderTargetView(rtv.Get(), black);
            draw();
            frame.recordSpot = nullptr;
            INFO(result.message);
            REQUIRE(result.saved);
            const auto name = std::string_view(result.message).substr(std::string_view("Spot saved  ").size());
            const auto dir = root / "SkyrimNanite-Spots" / name;
            std::ifstream metadata(dir / "spot.json");
            const std::string text{std::istreambuf_iterator<char>{metadata}, {}};
            CHECK(text.contains(use ? R"("sourceDDS": true)" : R"("sourceDDS": false)"));
            CHECK(text.contains(std::format(R"("sourceMaps": {{"loaded": {}, "requested": {}}})",
                                            use ? ready.loaded : 0, use ? ready.requested : 0)));
            std::ifstream pixels(dir / "live.rgba16f", std::ios::binary);
            std::array<unsigned short, 4> pixel{};
            unsigned colored = 0;
            while (pixels.read(reinterpret_cast<char*>(pixel.data()), sizeof(pixel)))
                if (pixel[0] && !pixel[1] && !pixel[2]) ++colored;
            return colored;
        };
        const auto red = record(true);
        CHECK(red > 0);
        CHECK(record(false) == 0);
        CHECK(record(true) == red);
        frame.posAdjust.x += 1000;
        draw();
        CHECK(backend.PhotoTextureStatus().state == TextureState::Failed);
        CHECK(backend.IsDatasetReady());
        frame.posAdjust.x -= 1000;
        frame.sourceTextures = false;
        draw();
        CHECK(backend.PhotoTextureStatus().state == TextureState::Off);
        load();
        REQUIRE(backend.SetParentMask(*backend.GetParentCatalog(), std::array{0u}));
        draw();
        CHECK(backend.PhotoTextureStatus().state == TextureState::Failed);
        CHECK(backend.IsDatasetReady());
        frame.sourceTextures = false;
        draw();
        REQUIRE(backend.SetParentMask(*backend.GetParentCatalog(), std::array{1u}));
        load();
        change(0, WorldChange::EnterInterior);
        CHECK(backend.PhotoTextureStatus().state == TextureState::Off);
        backend.OnShutdown();
        CheckBackendDebugMessages(device.Get());
        return;
    }
    if (photoRun) {
        frame.settings.geometryPoolMB = 0;
        change(60, WorldChange::Replace);
        active(1);
        REQUIRE(backend.FullGeometryBatches() == 1);
        const std::array hiddenMask{2u};
        REQUIRE(backend.SetParentMask(*backend.GetParentCatalog(), hiddenMask));
        for (bool full : {false, true, false}) {
            photo::CaptureResult result;
            frame.fullGeometry = full;
            frame.finerNeedles = full;
            frame.recordSpot = &result;
            const auto reflection = NaniteRuntimeBackend::MakeRenderParams(frame, true);
            CHECK_FALSE(reflection.fullGeometry);
            CHECK_FALSE(reflection.finerNeedles);
            draw();
            INFO(result.message);
            CHECK(backend.IsDatasetReady());
            REQUIRE(result.saved);
            frame.recordSpot = nullptr;
        }
        CHECK(std::distance(fs::directory_iterator(root / "SkyrimNanite-Spots"), fs::directory_iterator{}) == 3);
        for (const auto& spot : fs::directory_iterator(root / "SkyrimNanite-Spots"))
            CHECK(world::LoadParentVisibility(spot.path() / "view.parents", *backend.GetParentCatalog()) ==
                  std::vector<unsigned>{2u});
        // Static uploads do not have a disk-backed revalidation snapshot.
        // They must be released, even if the caller asks to retain them.
        change(0, WorldChange::EnterInterior);
        draw();
        CHECK(backend.Renderer().Summary().instanceCount == 0);
        CHECK(backend.FullGeometryBatches() == 0);
        change(60, WorldChange::ReturnFromInterior);
        active(2);
        CHECK(backend.FullGeometryBatches() == 1);
        backend.OnShutdown();
        CheckBackendDebugMessages(device.Get());
        return;
    }
    change(60, WorldChange::Replace);
    active(1);
    CHECK(backend.FullGeometryBatches() == 0);
    const auto old = backend.GetParentCatalog();
    REQUIRE(backend.HasWorld(60));
    CHECK_FALSE(backend.HasWorld(0x1a26f));
    // Entry and exit change native ownership immediately, even in the same
    // frame. Neither one should enqueue work or replace the parent catalogue.
    for (bool child : {true, false}) {
        backend.OnGridWorldChanged();
        REQUIRE(backend.IsDatasetReady());
        CHECK(backend.IsResumedReady());
        CHECK_FALSE(backend.HasPendingDataset());
        ActiveCellMask grid;
        grid.Reset(60);
        if (child) grid.ExcludeGrid(0, 0, 5);
        frame.activeCells = &grid;
        frame.parentLod = child;
        draw();
        CHECK(backend.Renderer().IsCellVisible(128u * 256u + 128u) == !child);
        CHECK(backend.GetParentCatalog() == old);
        CHECK(backend.CompletedUploads() == 1);
        CHECK_FALSE(backend.IsResumedReady());
        frame.activeCells = nullptr;
    }
    const std::array hidden{0u};
    CHECK(backend.SetParentMask(*old, hidden));
    ActiveCellMask mask;
    mask.Reset(60);
    mask.Exclude(0, 0);
    frame.activeCells = &mask;
    draw();
    constexpr auto origin = 128u * 256u + 128u;
    CHECK_FALSE(backend.Renderer().IsCellVisible(origin));
    frame.activeCells = nullptr;
    inside();
    CHECK_FALSE(backend.SetParentMask(*old, hidden));
    change(60, WorldChange::ReturnFromInterior);
    // PollPendingDataset activates a verified exterior resume before the first exterior draw
    // and arms a one-shot frame-1 suppression authorization so interior returns have zero fallback frames.
    const auto resumeLimit = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!backend.IsDatasetReady() && std::chrono::steady_clock::now() < resumeLimit) {
        // The game only polls when this says so.
        if (backend.HasPendingDataset())
            backend.PollPendingDataset(frame.settings);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(backend.IsDatasetReady());
    CHECK_FALSE(backend.HasPendingDataset());
    CHECK(backend.IsResumedReady());
    CHECK(backend.IsResumedReady()); // Stays armed across post-LoadingMenu fade frames until first main draw.
    CHECK(backend.CompletedUploads() == 1);
    CHECK(backend.Renderer().IsCellVisible(origin));
    CHECK(backend.GetParentCatalog() != old);
    CHECK_FALSE(backend.SetParentMask(*old, hidden));
    draw();
    CHECK(backend.IsDatasetReady());
    CHECK_FALSE(backend.IsResumedReady());
    CHECK(backend.ResolveShadowDiffuseAtlasSlice(atlas.paths[1]) == 1);

    // A previously valid SSRC alone cannot authorize different payloads.
    inside();
    const auto mesh = cache / manifest.meshes.front().snanRelPath;
    fs::last_write_time(mesh, fs::last_write_time(mesh) - std::chrono::seconds(5));
    change(60, WorldChange::ReturnFromInterior);
    active(2);
    inside();
    atlas.pixels.back() = 200;
    atlas.Save(cache / "diffuse.satl");
    frame.settings.backgroundUpload = false; // force compatibility upload after output invalidation
    change(60, WorldChange::ReturnFromInterior);
    active(3);
    inside();
    frame.settings.backgroundUpload = true;
    change(60, WorldChange::ReturnFromInterior);
    frame.settings.geometryPoolMB = 16; // changed after requesting validation
    active(4);
    inside();
    change(60, WorldChange::ReturnFromInterior);
    change(0, WorldChange::Replace); // verification cancelled by save reset
    CHECK(backend.Renderer().Summary().instanceCount == 0);
    draw();
    CHECK_FALSE(backend.IsDatasetReady());
    change(60, WorldChange::Replace);
    active(5);
    inside();
    change(0, WorldChange::Replace); // menu or a lost DXGI budget while indoors
    CHECK(backend.Renderer().Summary().instanceCount == 0);
    // Superseded cold loads must never publish resources, including a shadow atlas.
    for (int i = 0; i < 3; ++i) {
        change(60, WorldChange::Replace);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        change(0, WorldChange::Replace);
        draw();
        CHECK(backend.Renderer().Summary().instanceCount == 0);
        CHECK(backend.CompletedUploads() == 5);
    }
    change(60, WorldChange::ReturnFromInterior);
    frame.settings.geometryPoolMB = 4; // invalidate an in-flight cold upload before its first frame
    active(6);
    CHECK(backend.Renderer().StreamingStats().poolBudgetMB <= 4.0);

    // Reflection stats share the readback ring, but do not describe the main
    // view. A failed reflection alone cannot evict a working exterior.
    auto reflection = frame;
    reflection.isWaterReflectionPass = true;
    reflection.passRTV = rtv.Get();
    reflection.passDSV = dsv.Get();
    reflection.settings.errorThresholdPx = 4.f; // multiplied by three for water
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!backend.Renderer().LatestStats().OverflowFlags() && std::chrono::steady_clock::now() < limit) {
        reflection.frameNumber = ++frame.frameNumber;
        backend.OnRenderWaterReflection(reflection);
        context->Flush();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(backend.Renderer().LatestStats().OverflowFlags() == 0x10u);
    REQUIRE(backend.IsDatasetReady());
    CHECK_FALSE(backend.Renderer().RejectedMainFrame());

    frame.settings.errorThresholdPx = 0.1f;
    draw(); // only this main view will report an overflow
    frame.settings.errorThresholdPx = 2.f;
    waitFor([&] { return !backend.IsDatasetReady(); });
    CHECK_FALSE(backend.GetParentCatalog());
    CHECK(backend.Renderer().Summary().instanceCount == 0);
    const auto stopped = backend.Renderer().NextFrameIndex();
    draw();
    CHECK_FALSE(backend.IsDatasetReady());
    CHECK(backend.Renderer().NextFrameIndex() == stopped);
    change(60, WorldChange::Replace);
    active(7);
    for (unsigned i = 0; i < 8; ++i) draw();
    REQUIRE(backend.IsDatasetReady());

    // A private view must never transfer after the same failure.
    frame.settings.prewarmBeforeSuppression = true;
    frame.settings.errorThresholdPx = 0.1f;
    const BenchmarkPose pose{{0, -1000, 100, 0, 1, 0, 0, 0, 1}, 60.f};
    waitFor([&] {
        if (!backend.Renderer().Summary().instanceCount) return true;
        REQUIRE_FALSE(backend.BeginDistantFrame(frame.frameNumber + 1, 60, frame.settings, pose, false));
        return false;
    });
    CHECK_FALSE(backend.IsDatasetReady());
    frame.settings.prewarmBeforeSuppression = false;
    frame.settings.errorThresholdPx = 2.f;
    change(60, WorldChange::Replace);
    active(8);
    // A new FX catalog invalidates the retained upload. A corrupt one must
    // fall back just like a cold load, even if all .snan files still match.
    inside();
    std::ofstream(cache / "world.sfx", std::ios::binary) << "invalid";
    change(60, WorldChange::ReturnFromInterior);
    waitFor([&] { return backend.Renderer().Summary().instanceCount == 0; });
    CHECK_FALSE(backend.IsDatasetReady());
    CHECK(backend.CompletedUploads() == 8);
    REQUIRE(fs::remove(cache / "world.sfx"));
    change(60, WorldChange::Replace);
    active(9);

    // A season is a folder with its own manifests. Meshes and unchanged textures stay with the world.
    CHECK_FALSE(backend.SetSeason(60, "win")); // Not baked yet, so it uses the usual world.
    CHECK(backend.SeasonFolder().empty());
    CHECK(backend.CachedSeasons(60).empty());
    CHECK(backend.SeasonNotice().contains("unseasoned Tamriel"));
    fs::create_directory(cache / "win");
    std::ofstream(cache / "win/season.txt") << "Missing MainFormSwap_WIN.ini. Non-winter .cgid files.";
    CHECK(backend.CachedSeasons(60).empty()); // A folder alone is not a cache.
    for (const auto& e : fs::directory_iterator(cache))
        if (e.is_regular_file() && e.path().extension() != ".satl") fs::copy_file(e.path(), cache / "win" / e.path().filename());
    for (const auto* name : {"diffuse.satl", "normal.satl"})
        if (fs::exists(cache / name))
            CHECK(pipeline::SnanTextureAtlas::Load(cache / name).SaveShared(cache / "win" / name) == 0);
    inside();
    CHECK(backend.SetSeason(60, "win"));
    CHECK(backend.SeasonFolder() == "win");
    CHECK(backend.CachedSeasons(60) == "win");
    CHECK(backend.CachedSeasons(42).empty());
    CHECK(backend.SeasonNotice().contains("MainFormSwap_WIN.ini"));
    CHECK(backend.SeasonNotice().contains(".cgid"));
    CHECK(backend.SeasonNotice().contains("xLODGen"));
    fs::create_directories(data / "Textures/Terrain/Tamriel");
    std::ofstream(data / "Textures/Terrain/Tamriel/Tamriel.4.0.0.WIN.dds") << "tile";
    change(60, WorldChange::ReturnFromInterior); // The season changed indoors, so nothing is kept.
    active(10);
    inside();
    CHECK_FALSE(backend.SetSeason(60, "win"));
    CHECK_FALSE(backend.SeasonNotice().contains("xLODGen"));
    change(60, WorldChange::ReturnFromInterior);
    active(10); // Same season: kept.
    CHECK(backend.SetSeason(60, "sum")); // No data for summer: back to the usual world.
    CHECK(backend.SeasonFolder().empty());
    CHECK(backend.CachedSeasons(60) == "win");
    CHECK(backend.SeasonNotice().empty()); // No summer or spring swaps were planned.
    CHECK_FALSE(backend.SetSeason(60, "spr"));
    CHECK(backend.SeasonNotice().empty());
    CHECK_FALSE(backend.SetSeason(60, ""));
    CHECK(backend.SeasonNotice().empty());
    change(60, WorldChange::Replace);
    active(11);
    // Exercise the panel's same-exterior path. No intervening interior or save load.
    SeasonSession seasons;
    seasons.Follow(SeasonTracker::Summer);
    const auto selectSeason = [&](unsigned action, unsigned uploads) {
        seasons.pending = action;
        REQUIRE(seasons.Consume(SeasonTracker::Winter, true));
        if (backend.SetSeason(60, SeasonTracker::Folder(seasons.Target(true))))
            change(60, WorldChange::Replace);
        active(uploads);
    };
    selectSeason(SeasonSession::Apply, 12);
    CHECK(backend.SeasonFolder() == "win");
    selectSeason(SeasonSession::Base, 13);
    CHECK(backend.SeasonFolder().empty());
    selectSeason(SeasonTracker::Winter, 14);
    CHECK(backend.SeasonFolder() == "win");
    selectSeason(SeasonTracker::Winter, 14); // Re-selecting the active folder keeps the upload.
    selectSeason(SeasonSession::Auto, 15);
    CHECK(backend.SeasonFolder().empty());
    selectSeason(SeasonSession::Base, 15);
    selectSeason(SeasonSession::Auto, 15); // Uncached summer also uses the base dataset.

    // <=8 GB live ActiveCellWhitelist atlas reload gate (mirrors SkyrimHookLayer::PrepareFrame exact gate).
    {
        auto pollGameGate = [&](std::uint64_t expectedUploads) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            bool polledReload = false;
            while (std::chrono::steady_clock::now() < deadline) {
                if (backend.HasPendingDataset() || backend.NeedsAtlasReload(frame.settings)) {
                    polledReload = true;
                    backend.PollPendingDataset(frame.settings);
                }
                draw();
                if (backend.IsDatasetReady() && backend.CompletedUploads() >= expectedUploads &&
                    !backend.HasPendingDataset() && !backend.NeedsAtlasReload(frame.settings))
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            CHECK(polledReload);
            REQUIRE(backend.IsDatasetReady());
            CHECK(backend.CompletedUploads() == expectedUploads);
            CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));
        };

        // >8 GB card: live ActiveCellWhitelist toggle must NEVER trigger an atlas reload.
        backend.ForceSmallCardForTests(false);
        frame.settings.halfTextures = Config::HalfTextures::SmallCards;
        frame.settings.activeCellWhitelist = true;
        CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));
        frame.settings.activeCellWhitelist = false;
        CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));
        CHECK(backend.CompletedUploads() == 15);

        // <=8 GB card: live toggle OFF -> ON triggers exactly one atlas reload through the production gate.
        backend.ForceSmallCardForTests(true);
        CHECK_FALSE(backend.HasPendingDataset());
        CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));
        frame.settings.activeCellWhitelist = true;
        CHECK_FALSE(backend.HasPendingDataset());
        CHECK(backend.NeedsAtlasReload(frame.settings));
        pollGameGate(16);

        // Interior round-trip preserves the promoted <=8 GB upload with zero re-upload.
        inside();
        change(60, WorldChange::ReturnFromInterior);
        active(16);
        CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));

        // Live toggle ON -> OFF reloads back to baseline half-size and settles cleanly.
        frame.settings.activeCellWhitelist = false;
        CHECK(backend.NeedsAtlasReload(frame.settings));
        pollGameGate(17);

        // StreamedMaterials active suppresses promotion; VFS mount failure triggers exactly one reload
        // and survives interior suspend/resume without double reload.
        backend.ForceStreamedMaterialsAtStartForTests(true);
        frame.settings.streamedMaterials = true;
        frame.settings.activeCellWhitelist = true;
        CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));
        backend.ForceStreamedMaterialsMountFailedForTests(true);
        CHECK(backend.NeedsAtlasReload(frame.settings));
        pollGameGate(18);
        inside();
        change(60, WorldChange::ReturnFromInterior);
        active(18);
        CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));

        // Missing cache world never enters a reload loop.
        change(0x0000DEADu, WorldChange::Replace);
        waitFor([&] { return !backend.HasPendingDataset() && backend.Renderer().Summary().instanceCount == 0; });
        CHECK_FALSE(backend.NeedsAtlasReload(frame.settings));
        CHECK(backend.CompletedUploads() == 18);

        // Restore world 60 for the final stale-source test below.
        backend.ForceSmallCardForTests(false);
        backend.ForceStreamedMaterialsAtStartForTests(false);
        backend.ForceStreamedMaterialsMountFailedForTests(false);
        frame.settings.streamedMaterials = false;
        frame.settings.activeCellWhitelist = false;
        change(60, WorldChange::Replace);
        active(19);
    }

    inside();
    std::ofstream(source, std::ios::binary | std::ios::app) << "stale";
    change(60, WorldChange::ReturnFromInterior);
    waitFor([&] { return backend.Renderer().Summary().instanceCount == 0; });
    CHECK_FALSE(backend.IsDatasetReady());
    CHECK_FALSE(backend.GetParentCatalog());
    CHECK(backend.CompletedUploads() == 19);
    backend.OnShutdown();
    CheckBackendDebugMessages(device.Get());
}

// The full retail upload has coincided with system resets on a hardware
// debug device. Keep it out of ordinary runs even on hardware test builds.
#ifdef SNAN_HARDWARE_TESTS
TEST_CASE("Backend streams the real cooked Tamriel cache and renders into Skyrim targets", "[.][tamriel-hardware]") {
    const fs::path root = PROJECT_ROOT;
    const fs::path cache = root / "out/build/stage2_pipeline/tamriel_cache";
    const fs::path swld = root / "out/build/stage2_world/tamriel.swld";
    if (!fs::exists(cache / "tamriel.sman") || !fs::exists(swld))
        SKIP("Real cooked Tamriel cache not present");

    // <data>/Cache/0000003C/{world.swld, world.sman, diffuse.satl, meshes/*.snan} via hard links (same volume).
    const fs::path data = root / "out/build/skse_backend_test";
    const fs::path world = NaniteRuntimeBackend::CacheDirectory(data, 0x3C);
    std::error_code ec;
    fs::remove_all(data, ec);
    fs::create_directories(world / "meshes");
    fs::create_hard_link(swld, world / "world.swld", ec);
    if (ec)
        SKIP("Cannot hard-link the cooked cache: " << ec.message());
    fs::create_hard_link(cache / "tamriel.sman", world / "world.sman");
    fs::create_hard_link(cache / "tamriel_diffuse.satl", world / "diffuse.satl");
    for (const auto& e : fs::directory_iterator(cache / "meshes"))
        if (e.is_regular_file())
            fs::create_hard_link(e.path(), world / "meshes" / e.path().filename());
    fs::copy(root / "src/viewer/Shaders", data / "Shaders", fs::copy_options::recursive);

    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    UINT flags = 0;
    if (FAILED(snan::viewer::CreateStandaloneDevice(flags, &device, &context)))
        SKIP("No D3D11 WARP adapter");
    std::printf("[backend] debug layer %s\n", flags ? "ON" : "unavailable");

    constexpr UINT W = 960, H = 540;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = td.ArraySize = td.SampleDesc.Count = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> mainTex, depthTex;
    ComPtr<ID3D11RenderTargetView> mainRtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &mainTex)));
    REQUIRE(SUCCEEDED(device->CreateRenderTargetView(mainTex.Get(), nullptr, &mainRtv)));
    td.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &depthTex)));
    REQUIRE(SUCCEEDED(device->CreateDepthStencilView(depthTex.Get(), nullptr, &dsv)));

    ActiveCellMask cells;
    cells.Reset(0x3C);
    SkyrimFrameSnapshot f;
    f.device = device.Get();
    f.context = context.Get();
    f.mainRTV = mainRtv.Get();
    f.mainDSV = dsv.Get();
    f.viewport = {0, 0, float(W), float(H), 0, 1};
    f.rtWidth = W;
    f.rtHeight = H;
    f.worldspaceFormId = 0x3C;
    f.activeCells = &cells;
    f.sunDir = {-0.4f, 0.3f, -0.85f};
    f.sunColor = {1, 0.95f, 0.9f};
    f.directionalAmbient[2][0] = {0.4f, 0.45f, 0.5f};
    f.directionalAmbient[2][1] = {0.2f, 0.2f, 0.2f};
    FillCamera(f, {17961, -20248, -1226}, {20961, -7248, -4226}, float(W) / H); // Whiterun vista
    // Run the same retail fixture separately on constrained adapters. Do not
    // require simultaneous allocations for a reference and a reduced pool.
    if (GetEnvironmentVariableW(L"SNAN_TEST_POOL_64", nullptr, 0))
        f.settings.geometryPoolMB = 64;

    const auto captures = data / "captures";
    fs::create_directories(captures);
    NaniteRuntimeBackend backend(data, captures);
    backend.OnDeviceReady(device.Get(), context.Get());
    REQUIRE(backend.IsRendererReady());
    backend.OnWorldspaceChanged(0x12345678, "NoCacheWorld");
    CHECK_FALSE(backend.IsDatasetReady());
    backend.OnWorldspaceChanged(0x3C, "Tamriel", f.settings);
    CHECK_FALSE(backend.IsDatasetReady()); // vanilla LOD must stay while the cache streams in

    const float clear[4] = {0, 0, 0, 0};
    const auto start = std::chrono::steady_clock::now();
    BenchmarkPose pose{{17961, -20248, -1226, 0, 1, 0, 0, 0, 1}, 65.f};
    auto warm = f;
    warm.settings.prewarmBeforeSuppression = true;
    warm.frameNumber = 1;
    REQUIRE_FALSE(backend.BeginDistantFrame(warm.frameNumber, 0x3c, warm.settings, pose, false));
    auto reflection = warm;
    reflection.isWaterReflectionPass = true;
    reflection.passRTV = f.mainRTV;
    reflection.passDSV = f.mainDSV;
    while (!backend.Renderer().Summary().instanceCount && std::chrono::steady_clock::now() - start < std::chrono::seconds(180)) {
        backend.OnRenderWaterReflection(reflection); // the water pass may upload before the main pass
        if (!backend.Renderer().Summary().instanceCount)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    REQUIRE(backend.Renderer().Summary().instanceCount > 0u);
    CHECK_FALSE(backend.IsDatasetReady());
    CHECK(backend.Renderer().NextFrameIndex() == 0); // reflection uploaded without drawing
    // Reference observation works even if there has been no successful
    // replacement frame since loading. It cannot authorize suppression.
    auto observe = warm;
    observe.settings.captureImageStages = ImageTraceMode::Reference;
    observe.settings.suppressVanillaObjectLOD = observe.settings.suppressVanillaTreeLOD = false;
    observe.settings.matchImageFog = observe.settings.captureSceneColor = true;
    observe.settings.captureFrame = 1;
    context->ClearRenderTargetView(mainRtv.Get(), clear);
    context->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
    backend.OnRenderDistantWorld(observe);
    CHECK_FALSE(backend.IsDatasetReady());
    CHECK(backend.ImageTraceId() == 1);
    CHECK(std::distance(fs::directory_iterator(captures), fs::directory_iterator{}) == 2);
    backend.OnRenderDistantWorld(observe);
    CHECK(backend.ImageTraceId() == 0); // no repeat
    observe.settings.captureFrame = 2;
    observe.mainRTV = nullptr;
    backend.OnRenderDistantWorld(observe);
    CHECK(backend.ImageTraceId() == 0); // no late sidecar for an incomplete pair
    CHECK_FALSE(backend.IsDatasetReady());
    const auto beforeWarm = std::distance(fs::directory_iterator(captures), fs::directory_iterator{});

    // Use the same borrowed color and depth for reflections, so even one
    // accidental direct draw leaves evidence on the native main targets.
    context->ClearRenderTargetView(mainRtv.Get(), clear);
    context->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.f, 0xa5);
    warm.settings.captureFrame = 3;
    warm.settings.captureSceneColor = warm.settings.matchImageFog = true;
    warm.settings.captureImageStages = ImageTraceMode::Replacement;
    REQUIRE(warm.settings.ImageTrace() == ImageTraceMode::Replacement);
    auto begin = [&](bool drewMain) {
        reflection.frameNumber = ++warm.frameNumber;
        reflection.settings = warm.settings;
        return backend.BeginDistantFrame(warm.frameNumber, 0x3c, warm.settings, pose, drewMain);
    };
    REQUIRE_FALSE(begin(false));
    auto unusable = warm;
    unusable.mainDSV = nullptr;
    backend.OnRenderDistantWorld(unusable);
    CHECK_FALSE(backend.Renderer().PrewarmReady());
    CHECK_FALSE(backend.IsDatasetReady());
    // No Present paces this fixture. Wait for each frame, or a software device falls further and further behind.
    ComPtr<ID3D11Query> finished;
    const D3D11_QUERY_DESC event{D3D11_QUERY_EVENT, 0};
    REQUIRE(SUCCEEDED(device->CreateQuery(&event, &finished)));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    do {
        REQUIRE_FALSE(begin(false));
        const auto before = backend.Renderer().NextFrameIndex();
        backend.OnRenderWaterReflection(reflection);
        REQUIRE(backend.Renderer().NextFrameIndex() == before);
        backend.OnRenderDistantWorld(warm);
        const auto after = backend.Renderer().NextFrameIndex();
        backend.OnRenderDistantWorld(warm); // a second accumulator cannot advance the ring
        backend.OnRenderWaterReflection(reflection);
        REQUIRE(backend.Renderer().NextFrameIndex() == after);
        REQUIRE_FALSE(backend.IsDatasetReady());
        REQUIRE(backend.ImageTraceId() == 0);
        context->End(finished.Get());
        while (context->GetData(finished.Get(), nullptr, 0, 0) == S_FALSE)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (!backend.Renderer().PrewarmReady() && std::chrono::steady_clock::now() < deadline);
    const auto& streaming = backend.Renderer().StreamingStats();
    CAPTURE(streaming.pendingRequests, streaming.diskReadErrors, streaming.feedbackDropped, streaming.poolBlockedThisFrame);
    REQUIRE(backend.Renderer().PrewarmReady());
    std::printf("[backend] settled pool %.2f/%.2f MiB, pinned %.2f MiB, pending %u, disk in flight %u, evicted %llu\n",
                streaming.poolUsedMB, streaming.poolBudgetMB, streaming.pinnedMB, streaming.pendingRequests,
                streaming.diskReadsInFlight, static_cast<unsigned long long>(streaming.totalEvicted));
    CHECK(streaming.poolBudgetMB <= f.settings.geometryPoolMB);
    CHECK(streaming.diskReadErrors == 0u);
    REQUIRE(backend.Renderer().NextFrameIndex() >= 4);
    CHECK(std::distance(fs::directory_iterator(captures), fs::directory_iterator{}) == beforeWarm);
    CHECK_FALSE(backend.OnCaptureBeforeFog(mainRtv.Get(), nullptr));
    // Test-only staging. Poll without making the runtime wait for readback.
    auto changed = [&](ID3D11Texture2D* source, auto sentinel, std::uint64_t* hash = nullptr) {
        using Pixel = decltype(sentinel);
        D3D11_TEXTURE2D_DESC desc{};
        source->GetDesc(&desc);
        if (desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT) desc.Format = DXGI_FORMAT_R24G8_TYPELESS;
        desc.BindFlags = 0;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> copy;
        REQUIRE(SUCCEEDED(device->CreateTexture2D(&desc, nullptr, &copy)));
        context->CopyResource(copy.Get(), source);
        context->Flush();
        D3D11_MAPPED_SUBRESOURCE mapped{};
        // Only catches a hang. A software device can take many seconds for one full frame.
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        HRESULT result;
        while ((result = context->Map(copy.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped)) ==
                   DXGI_ERROR_WAS_STILL_DRAWING && std::chrono::steady_clock::now() < limit)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        REQUIRE(SUCCEEDED(result));
        std::size_t count = 0;
        for (UINT y = 0; y < H; ++y) {
            const auto* row = reinterpret_cast<const Pixel*>(static_cast<const std::uint8_t*>(mapped.pData) + y * mapped.RowPitch);
            for (UINT x = 0; x < W; ++x) count += row[x] != sentinel;
            if (hash)
                for (UINT x = 0; x < W; ++x) *hash = (*hash ^ row[x]) * 1099511628211ull;
        }
        context->Unmap(copy.Get(), 0);
        return count;
    };
    CHECK(changed(mainTex.Get(), std::uint64_t{}) == 0);
    CHECK(changed(depthTex.Get(), 0xa5ffffffu) == 0);
    REQUIRE(begin(false)); // first permitted traversal
    CHECK_FALSE(backend.Renderer().PrewarmReady()); // consumed once
    CHECK_FALSE(backend.IsDatasetReady());
    backend.OnRenderDistantWorld(warm);
    REQUIRE(backend.IsDatasetReady());
    CHECK(changed(mainTex.Get(), std::uint64_t{}) > W * H / 10);
    CHECK(changed(depthTex.Get(), 0xa5ffffffu) > W * H / 10);
    REQUIRE(begin(true));
    backend.OnRenderDistantWorld(warm);
    CHECK(backend.ImageTraceId() == 3); // never consumed by a private pass
    // Change only the traversal pose to exercise the pre-draw decision.
    // The renderer still receives the fixed fixture projection.
    pose.values[4] = -1;
    REQUIRE(begin(true));
    CHECK(backend.IsDatasetReady());
    backend.OnRenderDistantWorld(warm);
    pose.fov += 20;
    REQUIRE(begin(true));
    CHECK(backend.IsDatasetReady());
    backend.OnRenderWaterReflection(reflection);
    REQUIRE_FALSE(begin(false)); // no main, despite a visible reflection
    CHECK_FALSE(backend.IsDatasetReady());
    // A disabled experiment retains immediate recovery on the legacy path.
    reflection.settings = f.settings;
    backend.OnRenderDistantWorld(f);
    REQUIRE(backend.IsDatasetReady());
    for (int i = 0; i < 3; ++i) {
        context->ClearRenderTargetView(mainRtv.Get(), clear);
        context->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        backend.OnRenderDistantWorld(f);
    }
    const auto& summary = backend.Renderer().Summary();
    CHECK(summary.instanceCount > 100000u);

    std::uint64_t colorHash = 14695981039346656037ull, depthHash = colorHash;
    const auto covered = changed(mainTex.Get(), std::uint64_t{}, &colorHash);
    CHECK(changed(depthTex.Get(), 0xa5ffffffu, &depthHash) > W * H / 10);
    std::printf("[backend] final HDR=%016llx D24S8=%016llx\n",
                static_cast<unsigned long long>(colorHash), static_cast<unsigned long long>(depthHash));
    std::printf("[backend] Tamriel %u instances streamed; %zu / %u pixels composited into kMAIN\n", summary.instanceCount,
                covered, W * H);
    CHECK(covered > W * H / 10);

    // A dataset that is on the GPU but cannot be drawn (no usable viewport) must hand the horizon back to vanilla
    // LOD instead of leaving it empty, and take it again once passes succeed.
    auto broken = f;
    broken.viewport = {};
    backend.OnRenderDistantWorld(broken);
    CHECK_FALSE(backend.IsDatasetReady());
    backend.OnRenderWaterReflection(reflection);
    CHECK_FALSE(backend.IsDatasetReady());
    backend.OnRenderDistantWorld(f);
    REQUIRE(backend.IsDatasetReady());
    broken = f;
    broken.mainDSV = nullptr;
    backend.OnRenderDistantWorld(broken);
    CHECK_FALSE(backend.IsDatasetReady());
    backend.OnRenderDistantWorld(f);
    REQUIRE(backend.IsDatasetReady());
    broken = f;
    broken.viewProjMat = {};
    backend.OnRenderDistantWorld(broken);
    CHECK_FALSE(backend.IsDatasetReady());
    backend.OnRenderDistantWorld(f);
    CHECK(backend.IsDatasetReady());

    // Same-world reloads cannot reuse a stale upload if the cache is now incomplete.
    REQUIRE(fs::remove(world / "diffuse.satl")); // remove only the test hard link
    backend.OnWorldspaceChanged(0x3C, "Tamriel");
    backend.OnRenderDistantWorld(f);
    CHECK_FALSE(backend.IsDatasetReady());

    // A world without a cache drops readiness immediately (vanilla LOD comes back).
    backend.OnWorldspaceChanged(0x12345678, "NoCacheWorld");
    CHECK_FALSE(backend.IsDatasetReady());
    backend.OnShutdown();
    CHECK_FALSE(backend.IsRendererReady());
    CheckBackendDebugMessages(device.Get());
    fs::remove_all(data, ec);
}
#endif

TEST_CASE("ExtractCascadeWorldPlanes derives exact world frustum from ortho ViewProjRel + posAdjust", "[shadow]") {
    using namespace DirectX;
    // Ortho box around posAdjust = (20000, -15000, 1000): x in [-500, 500], y in [-500, 500], z in [0, 4000].
    const XMFLOAT3 posAdjust{20000.f, -15000.f, 1000.f};
    const XMMATRIX vp = XMMatrixOrthographicOffCenterLH(-500.f, 500.f, -500.f, 500.f, 0.f, 4000.f);
    XMFLOAT4X4 vpMat{};
    XMStoreFloat4x4(&vpMat, vp);

    auto insideAll = [](const XMFLOAT4 (&planes)[6], XMFLOAT3 pt, float radius) {
        for (int i = 0; i < 6; ++i) {
            const float d = planes[i].x * pt.x + planes[i].y * pt.y + planes[i].z * pt.z + planes[i].w;
            if (d < -radius)
                return false;
        }
        return true;
    };

    XMFLOAT4 clamped[6]{};
    REQUIRE(snan::skse::NaniteRuntimeBackend::ExtractCascadeWorldPlanes(vpMat, posAdjust, true, clamped));
    // Center inside box -> inside.
    CHECK(insideAll(clamped, {20000.f, -15000.f, 3000.f}, 50.f));
    // Behind near plane (z = -500 relative -> 500 world) -> STILL inside when clampedPancake = true!
    CHECK(insideAll(clamped, {20000.f, -15000.f, 500.f}, 10.f));
    // Past far plane (z = 4500 relative -> 5500 world) -> culled.
    CHECK_FALSE(insideAll(clamped, {20000.f, -15000.f, 5500.f}, 10.f));
    // Outside right X (x = 700 relative -> 20700 world) -> culled.
    CHECK_FALSE(insideAll(clamped, {20700.f, -15000.f, 2000.f}, 50.f));
    // Straddling right X boundary with radius 250 -> kept conservatively.
    CHECK(insideAll(clamped, {20700.f, -15000.f, 2000.f}, 250.f));

    XMFLOAT4 unclamped[6]{};
    REQUIRE(snan::skse::NaniteRuntimeBackend::ExtractCascadeWorldPlanes(vpMat, posAdjust, false, unclamped));
    // Behind near plane IS culled when clampedPancake = false.
    CHECK_FALSE(insideAll(unclamped, {20000.f, -15000.f, 500.f}, 10.f));
}

TEST_CASE("Runtime backend switches between multiple cached worldspaces, suspends in interiors, and falls back on uncached worlds", "[synthetic][multiworld]") {
    using namespace snan;
    const auto root = fs::temp_directory_path() / ("snan-multiworld-" + std::to_string(std::random_device{}()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};

    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
#ifdef SNAN_HARDWARE_TESTS
    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    if (FAILED(viewer::CreateStandaloneDevice(flags, &device, &context)) || !device || !context)
        SKIP("No D3D11 hardware device");
#else
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                                        nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, &context)));
#endif

    const auto pluginRoot = root / "SKSE/Plugins/SkyrimNanite";
    const auto shaderDir = pluginRoot / "Shaders";
    fs::create_directories(shaderDir);
    for (const auto& entry : fs::directory_iterator(fs::path(PROJECT_ROOT) / "src/viewer/Shaders")) {
        if (entry.is_regular_file())
            fs::copy_file(entry.path(), shaderDir / entry.path().filename());
    }
    const auto meshData = root / "data";
    const auto meshPath = meshData / "meshes/test_prop.nif";
    fs::create_directories(meshPath.parent_path());
    fs::copy_file(fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif", meshPath);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(meshData);

    auto buildWorldCache = [&](uint32_t worldId, uint32_t instanceCount) {
        const auto cacheDir = NaniteRuntimeBackend::CacheDirectory(pluginRoot, worldId);
        fs::create_directories(cacheDir);
        world::ScannedWorldspace scan;
        scan.worldspaceFormId = worldId;
        scan.loadOrderHash = 0x55550000ull + worldId;
        scan.meshes = {{"meshes\\test_prop.nif"}};
        for (uint32_t i = 0; i < instanceCount; ++i) {
            world::WorldInstance rec{};
            rec.formId = (worldId & 0xff000000u) | (0x900u + i);
            rec.baseFormId = 0x820u;
            rec.meshIndex = 0u;
            rec.worldspaceFormId = worldId;
            rec.pos[0] = 20000.f + float(i) * 400.f;
            rec.pos[1] = 20000.f;
            rec.pos[2] = 0.f;
            rec.scale = 50.f;
            rec.cellX = 4;
            rec.cellY = 4;
            scan.instances.push_back(rec);
        }
        pipeline::WorldCookManifest manifest;
        REQUIRE(pipeline::CookWorld(scan, vfs, cacheDir, {}, manifest).cooked == 1);
        fs::copy_file(cacheDir / "tamriel.sman", cacheDir / "world.sman");
        world::SaveSwldFile(cacheDir / "world.swld", scan);
        pipeline::SnanTextureAtlas atlas;
        atlas.sliceSize = 1;
        atlas.paths = {""};
        atlas.paths.append_range(manifest.diffusePaths);
        atlas.pixels.resize(4 * atlas.paths.size(), 200u);
        atlas.Save(cacheDir / "diffuse.satl");
    };

    constexpr uint32_t kTamriel = 0x0000003Cu;
    constexpr uint32_t kSolstheim = 0x04000800u;
    constexpr uint32_t kUncached = 0x09000800u;
    buildWorldCache(kTamriel, 3u);
    buildWorldCache(kSolstheim, 7u);

    constexpr UINT W = 128, H = 128;
    D3D11_TEXTURE2D_DESC cdesc{};
    cdesc.Width = W;
    cdesc.Height = H;
    cdesc.MipLevels = 1;
    cdesc.ArraySize = 1;
    cdesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    cdesc.SampleDesc.Count = 1;
    cdesc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    ComPtr<ID3D11Texture2D> mainTex;
    ComPtr<ID3D11RenderTargetView> mainRtv;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&cdesc, nullptr, &mainTex)));
    REQUIRE(SUCCEEDED(device->CreateRenderTargetView(mainTex.Get(), nullptr, &mainRtv)));

    D3D11_TEXTURE2D_DESC ddesc = cdesc;
    ddesc.Format = DXGI_FORMAT_R24G8_TYPELESS;
    ddesc.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    ComPtr<ID3D11Texture2D> depthTex;
    ComPtr<ID3D11DepthStencilView> dsv;
    D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{};
    dsvd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&ddesc, nullptr, &depthTex)));
    REQUIRE(SUCCEEDED(device->CreateDepthStencilView(depthTex.Get(), &dsvd, &dsv)));

    NaniteRuntimeBackend backend(pluginRoot);
    backend.OnDeviceReady(device.Get(), context.Get());
    REQUIRE(backend.IsRendererReady());

    auto makeFrame = [&](uint32_t worldId, ActiveCellMask& cells) {
        cells.Reset(worldId);
        SkyrimFrameSnapshot f;
        f.worldspaceFormId = worldId;
        f.activeCells = &cells;
        f.mainRTV = mainRtv.Get();
        f.mainDSV = dsv.Get();
        f.rtWidth = W;
        f.rtHeight = H;
        f.viewport = {0.f, 0.f, float(W), float(H), 0.f, 1.f};
        f.settings.sceneDepthHiZ = false;
        f.settings.repairWaterHorizon = false;
        f.settings.syncMainCopies = false;
        FillCamera(f, {20000.f, 10000.f, 1500.f}, {20400.f, 20000.f, 0.f}, 1.f);
        return f;
    };

    auto pumpUntilReady = [&](uint32_t worldId) {
        ActiveCellMask cells;
        auto f = makeFrame(worldId, cells);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!backend.IsDatasetReady() && std::chrono::steady_clock::now() < deadline) {
            backend.OnRenderDistantWorld(f);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return backend.IsDatasetReady();
    };

    // 1. Load Tamriel (3 instances).
    backend.OnWorldspaceChanged(kTamriel, "Tamriel");
    REQUIRE(pumpUntilReady(kTamriel));
    CHECK(backend.Renderer().Summary().instanceCount == 3u);

    // 2. Travel to Solstheim (7 instances).
    backend.OnWorldspaceChanged(kSolstheim, "DLC2SolstheimWorld");
    CHECK_FALSE(backend.IsDatasetReady());
    REQUIRE(pumpUntilReady(kSolstheim));
    CHECK(backend.Renderer().Summary().instanceCount == 7u);

    // 3. Enter interior (world 0, EnterInterior) -> pauses without evicting Solstheim.
    backend.OnWorldspaceChanged(0u, "Interior", {}, WorldChange::EnterInterior);
    CHECK_FALSE(backend.IsDatasetReady());

    // 4. Exit back to Solstheim -> becomes ready again with Solstheim intact.
    backend.OnWorldspaceChanged(kSolstheim, "DLC2SolstheimWorld", {}, WorldChange::ReturnFromInterior);
    REQUIRE(pumpUntilReady(kSolstheim));
    CHECK(backend.Renderer().Summary().instanceCount == 7u);

    // 5. Travel to uncached worldspace -> gracefully falls back to vanilla LOD.
    backend.OnWorldspaceChanged(kUncached, "UncachedWorld");
    CHECK_FALSE(backend.IsDatasetReady());
    {
        ActiveCellMask cells;
        auto f = makeFrame(kUncached, cells);
        backend.OnRenderDistantWorld(f);
    }
    CHECK_FALSE(backend.IsDatasetReady());

    // 6. Travel back to Tamriel -> reloads cleanly.
    backend.OnWorldspaceChanged(kTamriel, "Tamriel");
    REQUIRE(pumpUntilReady(kTamriel));
    CHECK(backend.Renderer().Summary().instanceCount == 3u);

    backend.OnShutdown();

    // 7. Under Community Shaders the installed lighting draws the very first frame. If it had to wait for a
    // finished one, nothing would ever be drawn, because the built-in lighting may not draw it either.
    using Reason = LightingFallback::Reason;
    Config lit;
    lit.nativeLighting = true;
    LightingFallback lighting;
    lighting.SetHost({.loaded = true, .ownsPass = true, .hooked = true});
    fs::create_directory(root / "Shaders");
    WriteTestHostShaders(root / "Shaders/Common");
    {
        NaniteRuntimeBackend hosted(pluginRoot);
        hosted.OnDeviceReady(device.Get(), context.Get(), lit);
        INFO(hosted.NativeLightingError());
        REQUIRE(hosted.NativeLightingLoaded());
        CHECK(hosted.NativeLightingError().empty());
        lighting.Update(lit, hosted.NativeLightingLoaded());
        CHECK(lighting.UsesHost());
        hosted.OnWorldspaceChanged(kTamriel, "Tamriel", lit);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!hosted.HasPendingDataset() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        hosted.PollPendingDataset(lit);
        CHECK(hosted.CompletedUploads() == 1);
        CHECK_FALSE(hosted.IsDatasetReady());

        snan::viewer::NativeLightingInputs inputs;
        inputs.targets[0] = mainRtv.Get();
        const float shared[37 * 4]{};
        const D3D11_BUFFER_DESC desc{sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        const D3D11_SUBRESOURCE_DATA data{shared, 0, 0};
        REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, &data, &inputs.constants[5])));
        ActiveCellMask cells;
        auto f = makeFrame(kTamriel, cells);
        f.settings.nativeLighting = true;
        f.communityShaders = true;
        f.nativeLighting = &inputs;
        hosted.OnRenderDistantWorld(f);
        CHECK(hosted.IsDatasetReady());
        CHECK(hosted.NativeLightingResolved());
        hosted.OnShutdown();
    }

    // 8. An update of Community Shaders that no longer compiles keeps the game's own distance and says why.
    std::ofstream(root / "Shaders/Common/SharedData.hlsli") << "#error unknown version\n";
    NaniteRuntimeBackend broken(pluginRoot);
    broken.OnDeviceReady(device.Get(), context.Get(), lit);
    REQUIRE(broken.IsRendererReady());
    CHECK_FALSE(broken.NativeLightingLoaded());
    lighting.Update(lit, broken.NativeLightingLoaded());
    CHECK(lighting.Current() == Reason::Unavailable);
    CHECK_FALSE(lighting.AllowsBuiltIn(false));
    CHECK(LightingFallback::Describe(lighting.Current(), broken.NativeLightingError()).contains("unknown version"));
    broken.OnShutdown();
}

TEST_CASE("MakeRenderParams normalizes valid reflection clip planes and rejects degenerate or non-finite planes",
          "[water-reflection]") {
    SkyrimFrameSnapshot f;
    FillCamera(f, {20000, -14000, 3500}, {20000, 0, 0}, 16.0f / 9.0f);
    f.hasWaterReflectPlane = true;
    f.waterReflectPlane = {0.f, 0.f, 4.f, -400.f};

    const auto normalized = NaniteRuntimeBackend::MakeRenderParams(f, true);
    CHECK(normalized.isWaterReflection);
    CHECK(normalized.hasClipPlane);
    CHECK(std::abs(normalized.clipPlane.z - 1.f) < 1e-6f);
    CHECK(std::abs(normalized.clipPlane.w + 100.f) < 1e-5f);

    // Main passes never receive a reflection clip plane.
    const auto mainPass = NaniteRuntimeBackend::MakeRenderParams(f, false);
    CHECK_FALSE(mainPass.hasClipPlane);

    // Degenerate zero normal must disable clip plane rather than clipping every vertex.
    f.waterReflectPlane = {0.f, 0.f, 0.f, -100.f};
    const auto zeroNorm = NaniteRuntimeBackend::MakeRenderParams(f, true);
    CHECK_FALSE(zeroNorm.hasClipPlane);
    CHECK(zeroNorm.clipPlane.w == 0.f);

    // NaN / Inf plane components must disable clip plane cleanly.
    f.waterReflectPlane = {0.f, 0.f, 1.f, std::numeric_limits<float>::quiet_NaN()};
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, true).hasClipPlane);
    f.waterReflectPlane = {std::numeric_limits<float>::infinity(), 0.f, 0.f, 0.f};
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(f, true).hasClipPlane);
}

TEST_CASE("NaniteRuntimeBackend tracks reflection pass failure state for suppression gating", "[water-reflection]") {
    NaniteRuntimeBackend backend(fs::temp_directory_path());
    CHECK(backend.LastReflectionSucceeded());
    SkyrimFrameSnapshot f;
    f.worldspaceFormId = 0x3Cu;
    backend.OnRenderWaterReflection(f);
    CHECK_FALSE(backend.LastReflectionSucceeded());
    backend.OnShutdown();
    CHECK(backend.LastReflectionSucceeded());
}

namespace {
// One world draw as the hooks run it: the installed lighting first, and the built-in one only if it may.
enum class Picture { Vanilla, BuiltIn, Installed };
struct LightingFrames {
    using Reason = LightingFallback::Reason;
    LightingFallback lighting;
    Config settings;
    bool lightingLoaded{}, hidden{}, drew{};
    std::uint64_t frame{};

    Picture Step(Reason missed = Reason::None, bool ownPicture = false) {
        ++frame;
        lighting.Update(settings, lightingLoaded);
        hidden = lighting.HidesVanilla(true, drew, false, true, false);
        auto shown = Picture::Vanilla;
        if (lighting.UsesHost() && !ownPicture && missed == Reason::None) {
            lighting.Drawn(frame);
            shown = Picture::Installed;
        } else if (lighting.AllowsBuiltIn(ownPicture)) {
            shown = Picture::BuiltIn;
        } else {
            lighting.Missed(frame, missed);
        }
        drew = shown != Picture::Vanilla;
        return shown;
    }
};
} // namespace

TEST_CASE("Community Shaders without its lighting leaves the distance to the game", "[lighting][fallback]") {
    using Reason = LightingFallback::Reason;
    LightingFrames f;
    f.settings.nativeLighting = true;
    f.lightingLoaded = true;
    LightingFallback::Host host{.loaded = true, .ownsPass = true, .hooked = true};
    auto expected = Reason::None;
    bool restart = true;
    SECTION("shaders do not compile") {
        f.lightingLoaded = false;
        expected = Reason::Unavailable;
    }
    SECTION("another mod owns the pass") {
        host.ownsPass = host.hooked = false;
        expected = Reason::NoHook;
    }
    SECTION("switched off in the settings") {
        f.settings.nativeLighting = f.lightingLoaded = false;
        host.hooked = false;
        expected = Reason::Setting;
    }
    SECTION("ENB next to a running Community Shaders") {
        f.settings.nativeLighting = f.lightingLoaded = false;
        host.enb = true;
        host.hooked = false;
        expected = Reason::WithEnb;
    }
    SECTION("lower render scale") {
        f.settings.distantRenderScale = .5f;
        expected = Reason::RenderScale;
        restart = false;
    }
    f.lighting.SetHost(host);
    f.drew = true; // Even right after a frame that did draw.
    for (int i = 0; i < 5; ++i) {
        CHECK(f.Step(Reason::Pass) == Picture::Vanilla);
        CHECK_FALSE(f.hidden);
    }
    CHECK(f.lighting.Fixed() == expected);
    CHECK(f.lighting.Current() == expected);
    CHECK(f.lighting.UntilRestart() == restart);
    CHECK_FALSE(f.lighting.AllowsReflection());
    // Neither a debug view nor the forced suppression may bring the white objects or an empty distance back.
    CHECK(f.Step(Reason::None, true) == Picture::Vanilla);
    CHECK_FALSE(f.lighting.HidesVanilla(true, true, true, true, true));
    CHECK(f.lighting.TakeReport() == expected);
    CHECK(f.lighting.TakeReport() == Reason::None);
    CHECK(LightingFallback::Describe(expected).size() > 20);
}

TEST_CASE("Working lighting, ENB and the plain game never fall back", "[lighting][fallback]") {
    using Reason = LightingFallback::Reason;
    LightingFrames f;
    auto expected = Picture::BuiltIn;
    SECTION("Community Shaders draws every frame, the first one included") {
        f.lighting.SetHost({.loaded = true, .ownsPass = true, .hooked = true});
        f.settings.nativeLighting = f.lightingLoaded = true;
        expected = Picture::Installed;
    }
    SECTION("ENB only") { f.lighting.SetHost({.enb = true, .hooked = true}); }
    SECTION("ENB, and a Community Shaders that switched itself off") { f.lighting.SetHost({.loaded = true, .enb = true}); }
    SECTION("neither") {}
    for (int i = 0; i < 300; ++i) {
        REQUIRE(f.Step() == expected);
        REQUIRE(f.hidden == (i > 0));
    }
    CHECK(f.Step(Reason::None, true) == Picture::BuiltIn); // A debug view keeps its own picture.
    CHECK(f.lighting.Current() == Reason::None);
    CHECK_FALSE(f.lighting.UntilRestart());
    CHECK(f.lighting.AllowsReflection());
    CHECK(f.lighting.TakeReport() == Reason::None);
    CHECK(f.lighting.HidesVanilla(true, false, false, false, true));
    CHECK(f.lighting.HidesVanilla(true, false, true, true, false));
    CHECK_FALSE(f.lighting.HidesVanilla(true, true, false, false, false));
    CHECK_FALSE(f.lighting.HidesVanilla(false, true, true, true, true));
}

TEST_CASE("An unknown lighting pass shows the game's own distance until it is recognised", "[lighting][fallback]") {
    using Reason = LightingFallback::Reason;
    LightingFrames f;
    f.lighting.SetHost({.loaded = true, .ownsPass = true, .hooked = true});
    f.settings.nativeLighting = f.lightingLoaded = true;
    REQUIRE(f.Step() == Picture::Installed);
    REQUIRE(f.Step() == Picture::Installed);

    SECTION("a short gap is not reported") {
        for (unsigned i = 1; i < LightingFallback::maxMissed; ++i) {
            CHECK(f.Step(Reason::Pass) == Picture::Vanilla);
            CHECK(f.hidden == (i == 1)); // Hidden for the frame that failed, visible from the next one.
        }
        CHECK(f.lighting.Current() == Reason::None);
        CHECK(f.Step() == Picture::Installed);
        CHECK(f.Step(Reason::Pass) == Picture::Vanilla);
        CHECK(f.lighting.TakeReport() == Reason::None);
    }
    SECTION("a lasting one is, and ends by itself") {
        for (unsigned i = 0; i < LightingFallback::maxMissed; ++i) f.Step(Reason::DepthRange);
        CHECK(f.lighting.Current() == Reason::DepthRange);
        CHECK(f.lighting.TakeReport() == Reason::DepthRange);
        CHECK_FALSE(f.lighting.UntilRestart());
        CHECK_FALSE(f.lighting.AllowsReflection());
        CHECK(f.Step() == Picture::Installed);
        CHECK(f.lighting.Current() == Reason::None);
        CHECK(f.Step() == Picture::Installed);
        CHECK(f.hidden);
    }
    SECTION("other passes of a good frame do not count") {
        for (int i = 0; i < 300; ++i) {
            f.Step();
            f.lighting.Missed(f.frame, Reason::Pass);
        }
        CHECK(f.lighting.Current() == Reason::None);
    }
    SECTION("one frame counts once, with its first reason") {
        for (unsigned i = 0; i < LightingFallback::maxMissed; ++i) {
            CHECK(f.lighting.Current() == Reason::None);
            f.Step(Reason::DepthRange);
            f.lighting.Missed(f.frame, Reason::Pass);
        }
        CHECK(f.lighting.Current() == Reason::DepthRange);
    }
    SECTION("surfaces that come out with the built-in lighting stop at once") {
        for (unsigned i = 0; i < LightingFallback::maxUnresolved; ++i) {
            f.lighting.Update(f.settings, true);
            CHECK(f.lighting.UsesHost());
            f.lighting.NotResolved();
        }
        CHECK(f.Step() == Picture::Vanilla);
        CHECK(f.lighting.Current() == Reason::Unresolved);
        f.lighting.Retry();
        CHECK(f.Step() == Picture::Installed);
    }
}

TEST_CASE("The fallback names its cause in one line", "[lighting][fallback]") {
    using Reason = LightingFallback::Reason;
    CHECK(LightingFallback::Describe(Reason::None).empty());
    const auto text = LightingFallback::Describe(Reason::Unavailable, "a.hlsl(3): error X3000\nb.hlsl(4): error X3001");
    CHECK(text.ends_with("a.hlsl(3): error X3000"));
    CHECK(LightingFallback::Describe(Reason::Unavailable, std::string(5000, 'x')).size() < 400);
    CHECK(LightingFallback::Describe(Reason::Unavailable).starts_with("Restart"));
}

TEST_CASE("The lowest DLSS setting is a world view and cubemap faces are not", "[viewport]") {
    const auto isSmall = [](GameSurface s, float w, float h, float x, float y) {
        return s.IsSmallView({0, 0, w, h, 0, 1}, x, y);
    };
    constexpr float third = 1.f / 3.f;
    for (const GameSurface s : {GameSurface{3840, 2160}, GameSurface{2560, 1440}, GameSurface{3413, 960}, GameSurface{1920, 1080}}) {
        CAPTURE(s.width, s.height);
        const auto view = s.Scaled(third, third);
        CHECK_FALSE(isSmall(s, view.Width, view.Height, third, third)); // Ultra Performance
        CHECK_FALSE(isSmall(s, float(s.width), float(s.height), 1, 1));
        CHECK_FALSE(isSmall(s, s.width * .5f, s.height * .5f, .5f, .5f));
        CHECK(isSmall(s, view.Width, view.Height, 1, 1)); // Not a scaled world, just a part of the target.
        CHECK(isSmall(s, 128, 128, third, third));
        CHECK_FALSE(isSmall(s, 0, 0, 1, 1)); // Nothing bound is another case.
    }
    // A scale that says nothing counts as full size, as before.
    const GameSurface s{2560, 1440};
    for (const float bad : {0.f, -1.f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
        CAPTURE(bad);
        CHECK(isSmall(s, 853, 480, bad, bad));
        CHECK_FALSE(isSmall(s, 2560, 1440, bad, bad));
        CHECK(s.Scaled(bad, bad).Width == 2560.f);
        CHECK(s.Scaled(bad, bad).Height == 1440.f);
    }
}

TEST_CASE("A viewport from the render scale keeps every row and column", "[viewport]") {
    // float(626.0 / 1080) * 1080 is 625.99994, a row short without the tolerance.
    CHECK(std::floor(1080 * (626.f / 1080.f)) == 625.f);
    CHECK(GameSurface{1920, 1080}.Scaled(1, 626.f / 1080.f).Height == 626.f);
    CHECK(GameSurface{2560, 1440}.Scaled(1, 835.2f / 1440.f).Height == 835.f); // A real fraction still rounds down.
    std::size_t wrong{};
    for (const UINT size : {720u, 960u, 1080u, 1440u, 1600u, 2160u, 3413u, 3840u, 7680u})
        for (UINT n = 1; n <= size; ++n) {
            const auto v = GameSurface{size, size}.Scaled(float(n) / size, float(double(n) / size));
            wrong += v.Width != float(n) || v.Height != float(n) || !GameSurface{size, size}.Contains(v);
        }
    CHECK(wrong == 0);
}

TEST_CASE("Loaded plugins match the cache whatever encoding the game keeps", "[plugins]") {
    CHECK(PluginName("Skyrim.ESM") == "skyrim.esm");
    CHECK(PluginName("").empty());
    const std::string utf8 = "\xC3\x89p\xC3\xA9" "e \xE5\x89\x91.ESP"; // Also outside every Western code page
    CHECK(PluginName(utf8) == "\xC3\x89p\xC3\xA9" "e \xE5\x89\x91.esp");
    CHECK(PluginName(PluginName(utf8)) == PluginName(utf8));

    const std::wstring wide = L"\u00C9p\u00E9e.ESP";
    char ansi[32]{};
    BOOL lossy{};
    const auto n = ::WideCharToMultiByte(CP_ACP, 0, wide.data(), int(wide.size()), ansi, sizeof(ansi), nullptr,
                                         ::GetACP() == CP_UTF8 ? nullptr : &lossy);
    REQUIRE(n > 0);
    if (!lossy) CHECK(PluginName({ansi, std::size_t(n)}) == "\xC3\x89p\xC3\xA9" "e.esp");
}

TEST_CASE("Community Shaders resolves at native scale in either depth convention", "[depth][lighting]") {
    SkyrimFrameSnapshot frame;
    snan::viewer::NativeLightingInputs inputs;
    frame.nativeLighting = &inputs;
    frame.communityShaders = true;
    frame.settings.distantRenderScale = 1.f;
    for (bool reverse : {false, true}) {
        frame.projMat = Store(XMMatrixPerspectiveFovLH(1.2f, 1.6f, reverse ? 350000.f : 15.f,
                                                      reverse ? 15.f : 350000.f));
        frame.viewProjMat = frame.projMat;
        const auto p = NaniteRuntimeBackend::MakeRenderParams(frame, false);
        CHECK(p.nativeLighting == &inputs);
        CHECK(p.hostRemapsDepthTest == reverse);
        CHECK_FALSE((p.preserveNativeDepthTies || p.landSurface || p.smoothCellHandoff));
        CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(frame, true).nativeLighting);
    }
    frame.communityShaders = false;
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(frame, false).nativeLighting);
    frame.communityShaders = true;
    frame.settings.distantRenderScale = .5f;
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(frame, false).nativeLighting);
    frame.settings.distantRenderScale = 1.f;
    frame.settings.debugMode = 1;
    CHECK_FALSE(NaniteRuntimeBackend::MakeRenderParams(frame, false).nativeLighting);
    frame.settings.debugSplit = .5f;
    CHECK(NaniteRuntimeBackend::MakeRenderParams(frame, false).nativeLighting == &inputs);
}
