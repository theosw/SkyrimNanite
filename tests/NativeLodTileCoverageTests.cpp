#include "NativeLodTileCoverage.h"
#include "NativeLodBorder.h"
#include "TestDevice.h"
#include "PhotoControls.h"
#include "WorldMapPolicy.h"
#include "viewer/SceneBuilder.h"
#include "world/FxCatalog.h"
#include <catch2/catch_test_macros.hpp>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

using namespace snan::skse;

namespace {

constexpr std::uint32_t kBrumaWorldId = 0x060A764Bu;
constexpr std::uint32_t kTamrielWorldId = 0x0000003Cu;

DirectX::XMFLOAT4X4 MakeTranslation(float x, float y, float z = 0.0f) {
    const float pos[3]{x, y, z};
    const float rot[3]{0.0f, 0.0f, 0.0f};
    return snan::viewer::MakeSkyrimRefTransform(pos, rot, 1.0f);
}

} // namespace

TEST_CASE("ParseNativeLodTileName parses real Skyrim .bto and BGSTerrainNode tile names strictly",
          "[native-lod-coverage][parser]") {
    SECTION("Exact Bruma 2.0.1 Imperial City tower tiles across levels 4, 8, and 16") {
        const auto t4 = ParseNativeLodTileName("bsheartland.4.24.28.bto");
        REQUIRE(t4.has_value());
        CHECK(t4->worldName == "bsheartland");
        CHECK(t4->footprint == NativeLodTileFootprint{4u, 24, 28});
        CHECK(t4->footprint.ContainsCell(24, 28));
        CHECK(t4->footprint.ContainsCell(27, 31));
        CHECK_FALSE(t4->footprint.ContainsCell(28, 28));
        CHECK_FALSE(t4->footprint.ContainsCell(24, 32));
        CHECK_FALSE(t4->footprint.ContainsCell(24, 34));

        const auto t8 = ParseNativeLodTileName("bsheartland.8.24.24.bto");
        REQUIRE(t8.has_value());
        CHECK(t8->worldName == "bsheartland");
        CHECK(t8->footprint == NativeLodTileFootprint{8u, 24, 24});
        CHECK(t8->footprint.ContainsCell(24, 28));
        CHECK(t8->footprint.ContainsCell(31, 31));
        CHECK_FALSE(t8->footprint.ContainsCell(24, 32));
        CHECK_FALSE(t8->footprint.ContainsCell(24, 34));

        const auto t16 = ParseNativeLodTileName("bsheartland.16.16.16.bto");
        REQUIRE(t16.has_value());
        CHECK(t16->worldName == "bsheartland");
        CHECK(t16->footprint == NativeLodTileFootprint{16u, 16, 16});
        CHECK(t16->footprint.ContainsCell(24, 28));
        CHECK(t16->footprint.ContainsCell(31, 31));
        CHECK_FALSE(t16->footprint.ContainsCell(15, 16));
        CHECK_FALSE(t16->footprint.ContainsCell(24, 32));
        CHECK_FALSE(t16->footprint.ContainsCell(24, 34));
    }

    SECTION("Full archive paths, uppercase extensions, bare node names, level 32, and negative coordinates") {
        const auto p1 = ParseNativeLodTileName(R"(meshes\terrain\bsheartland\objects\bsheartland.4.24.28.bto)");
        REQUIRE(p1.has_value());
        CHECK(p1->worldName == "bsheartland");
        CHECK(p1->footprint == NativeLodTileFootprint{4u, 24, 28});

        const auto p2 = ParseNativeLodTileName("meshes/terrain/tamriel/objects/Tamriel.16.-16.0.BTO");
        REQUIRE(p2.has_value());
        CHECK(p2->worldName == "Tamriel");
        CHECK(p2->footprint == NativeLodTileFootprint{16u, -16, 0});
        CHECK(p2->footprint.ContainsCell(-16, 0));
        CHECK(p2->footprint.ContainsCell(-1, 15));
        CHECK_FALSE(p2->footprint.ContainsCell(0, 0));
        CHECK_FALSE(p2->footprint.ContainsCell(-17, 0));

        const auto p3 = ParseNativeLodTileName("tamriel.4.-8.-12");
        REQUIRE(p3.has_value());
        CHECK(p3->worldName == "tamriel");
        CHECK(p3->footprint == NativeLodTileFootprint{4u, -8, -12});
        CHECK(p3->footprint.ContainsCell(-8, -12));
        CHECK(p3->footprint.ContainsCell(-5, -9));
        CHECK_FALSE(p3->footprint.ContainsCell(-4, -12));
        CHECK_FALSE(p3->footprint.ContainsCell(-8, -8));

        const auto p4 = ParseNativeLodTileName("Tamriel.32.-32.-64.bto");
        REQUIRE(p4.has_value());
        CHECK(p4->footprint == NativeLodTileFootprint{32u, -32, -64});
    }

    SECTION("Rejects non-.bto files, generic NIF node names, misaligned coords, and malformed tokens") {
        constexpr std::array<std::string_view, 22> kInvalid{
            "",
            "obj",
            "objSnow",
            "objSnowHD",
            "obj-LargeRef",
            "Scene Root",
            "chunk",
            "LODGenPassThru",
            "tamriel.4.0.0.btr",
            "tamriel.4.0.0.btt",
            "tamriel.4.0.0.nif",
            "tamriel.8.4.0.bto",
            "tamriel.8.-4.0.bto",
            "bsheartland.8.24.28.bto",
            "tamriel.16.-0.0.bto",
            "tamriel.4.04.0.bto",
            "tamriel.4.+4.0.bto",
            "tamriel.2.0.0.bto",
            "tamriel.64.0.0.bto",
            "tamriel.4.0.0.4.bto",
            R"(..\tamriel.4.0.0.bto)",
            "tamriel.4.0.0junk.bto",
        };
        for (const auto name : kInvalid) {
            CAPTURE(name);
            CHECK_FALSE(ParseNativeLodTileName(name).has_value());
        }
    }

    SECTION("BGSTerrainNode footprint validator enforces valid levels, alignment, and range") {
        CHECK(NativeLodTileFootprint::FromTerrainNode(4u, 24, 28).has_value());
        CHECK(NativeLodTileFootprint::FromTerrainNode(8u, -16, -24).has_value());
        CHECK(NativeLodTileFootprint::FromTerrainNode(16u, 16, 16).has_value());
        CHECK(NativeLodTileFootprint::FromTerrainNode(32u, -32, 0).has_value());

        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(0u, 0, 0).has_value());
        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(2u, 0, 0).has_value());
        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(6u, 0, 0).has_value());
        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(64u, 0, 0).has_value());
        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(8u, 24, 28).has_value());
        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(16u, -8, 0).has_value());
        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(4u, -32772, 0).has_value());
        CHECK_FALSE(NativeLodTileFootprint::FromTerrainNode(4u, 32768, 0).has_value());
    }
}

TEST_CASE("Bruma GH #11: preserves empty Imperial City tower tiles and suppresses mixed tiles",
          "[native-lod-coverage][bruma]") {
    // Reproduces pondturtle's coverage.cpp findings for BSHeartland: all placements stop at row 34.
    NativeLodTileCoverage cov(kBrumaWorldId, "BSHeartland");
    for (int cy = 34; cy <= 56; ++cy) {
        for (int cx = -16; cx <= 40; cx += 2) {
            cov.MarkCell(cx, cy);
            cov.IncrementInstanceCount();
        }
    }
    cov.Finalize();

    REQUIRE(cov.IsValid());

    // All three Imperial City tower tiles from tiles.csv have zero overlap -> preserve!
    CHECK(cov.ShouldPreserveTileName("bsheartland.4.24.28.bto"));
    CHECK(cov.ShouldPreserveTileName("bsheartland.8.24.24.bto"));
    CHECK(cov.ShouldPreserveTileName("bsheartland.16.16.16.bto"));
    CHECK(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));
    CHECK(cov.ShouldPreserveTile(NativeLodTileFootprint{8u, 24, 24}, kBrumaWorldId));
    CHECK(cov.ShouldPreserveTile(NativeLodTileFootprint{16u, 16, 16}, kBrumaWorldId));

    // Adjacent northern tiles overlap row 34 -> mixed tiles MUST be suppressed!
    CHECK_FALSE(cov.ShouldPreserveTileName("bsheartland.4.24.32.bto"));
    CHECK_FALSE(cov.ShouldPreserveTileName("bsheartland.8.24.32.bto"));
    CHECK_FALSE(cov.ShouldPreserveTileName("bsheartland.16.16.32.bto"));

    SECTION("A single overlapping placement inside the tower footprint suppresses all overlapping levels") {
        auto mixed = cov;
        mixed.MarkCell(27, 31); // NE corner cell of bsheartland.4.24.28.bto
        mixed.Finalize();

        CHECK_FALSE(mixed.ShouldPreserveTileName("bsheartland.4.24.28.bto"));
        CHECK_FALSE(mixed.ShouldPreserveTileName("bsheartland.8.24.24.bto"));
        CHECK_FALSE(mixed.ShouldPreserveTileName("bsheartland.16.16.16.bto"));
    }

    SECTION("Mixed level-16 parent is suppressed while its empty level-8 and level-4 children preserve cleanly") {
        auto partial = cov;
        partial.MarkCell(18, 31); // inside [16,32)x[16,32) and [16,24)x[24,32), outside [24,32)x[24,32)
        partial.Finalize();

        CHECK_FALSE(partial.ShouldPreserveTileName("bsheartland.16.16.16.bto"));
        CHECK_FALSE(partial.ShouldPreserveTileName("bsheartland.8.16.24.bto"));
        CHECK(partial.ShouldPreserveTileName("bsheartland.8.24.24.bto"));
        CHECK(partial.ShouldPreserveTileName("bsheartland.4.24.28.bto"));
    }
}

TEST_CASE("Cross-boundary large AABBs, rotations, spinning meshes, and overflow cells suppress every touched tile",
          "[native-lod-coverage][aabb]") {
    SECTION("Large structure in cell (24,32) overhanging south into cell (24,31) suppresses both tiles") {
        NativeLodTileCoverage cov(kBrumaWorldId, "BSHeartland");
        // Centered at y = 32*4096 + 500 with half-extent 1200 -> spans [32*4096 - 700, 32*4096 + 1700].
        const float localMin[3]{-500.0f, -1200.0f, 0.0f};
        const float localMax[3]{500.0f, 1200.0f, 800.0f};
        const auto m = MakeTranslation(24.5f * 4096.0f, 32.0f * 4096.0f + 500.0f);
        cov.MarkTransformedAabb(localMin, localMax, &m.m[0][0]);
        cov.Finalize();

        CHECK(cov.IsCellOccupied(24, 32));
        CHECK(cov.IsCellOccupied(24, 31));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 32}, kBrumaWorldId));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{8u, 24, 24}, kBrumaWorldId));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{16u, 16, 16}, kBrumaWorldId));
        // Unrelated empty tile further west stays preserved.
        CHECK(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 16, 28}, kBrumaWorldId));
    }

    SECTION("90-degree Z rotation swings elongated local Y extent across an X tile boundary") {
        NativeLodTileCoverage cov(kBrumaWorldId, "BSHeartland");
        const float localMin[3]{-100.0f, -3000.0f, 0.0f};
        const float localMax[3]{100.0f, 3000.0f, 200.0f};
        const float pos[3]{28.0f * 4096.0f + 1000.0f, 29.5f * 4096.0f, 0.0f};
        const float rot[3]{0.0f, 0.0f, static_cast<float>(std::numbers::pi * 0.5)};
        const auto m = snan::viewer::MakeSkyrimRefTransform(pos, rot, 1.0f);
        cov.MarkTransformedAabb(localMin, localMax, &m.m[0][0]);
        cov.Finalize();

        // Extends from 28*4096 - 2000 (cell 27) to 28*4096 + 4000 (cell 28).
        CHECK(cov.IsCellOccupied(27, 29));
        CHECK(cov.IsCellOccupied(28, 29));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 28, 28}, kBrumaWorldId));
    }

    SECTION("Exact half-open cell boundaries do not spill spuriously into adjacent empty tiles") {
        NativeLodTileCoverage cov(kBrumaWorldId, "BSHeartland");
        cov.MarkWorldBoundsXY(24.0f * 4096.0f, 32.0f * 4096.0f, 25.0f * 4096.0f, 33.0f * 4096.0f);
        cov.Finalize();

        CHECK(cov.IsCellOccupied(24, 32));
        CHECK_FALSE(cov.IsCellOccupied(25, 32));
        CHECK_FALSE(cov.IsCellOccupied(24, 33));
        CHECK_FALSE(cov.IsCellOccupied(24, 31));
        CHECK(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));

        // Crossing south by 0.25 units must mark (24, 31) and suppress (4, 24, 28).
        cov.MarkWorldBoundsXY(24.0f * 4096.0f, 32.0f * 4096.0f - 0.25f, 25.0f * 4096.0f, 33.0f * 4096.0f);
        cov.Finalize();
        CHECK(cov.IsCellOccupied(24, 31));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));
    }

    SECTION("BuildNativeLodTileCoverageFromScene handles static, spinning, kInvalidCell, and FX instances") {
        snan::viewer::Scene scene;

        snan::SnanAsset blade;
        blade.aabbMin[0] = -100.0f; blade.aabbMin[1] = -100.0f; blade.aabbMin[2] = 0.0f;
        blade.aabbMax[0] = 100.0f;  blade.aabbMax[1] = 100.0f;  blade.aabbMax[2] = 2500.0f;
        blade.boundingSphere[0] = 0.0f; blade.boundingSphere[1] = 0.0f; blade.boundingSphere[2] = 1250.0f;
        blade.boundingSphere[3] = 1300.0f;
        scene.assets.push_back(blade);

        // Spinning blade at y = 32*4096 + 500: static XY box stays in cell 32, but spinning sweeps 2500 units -> enters cell 31!
        snan::viewer::SceneInstance spinInst;
        spinInst.assetIndex = 0u;
        spinInst.world = MakeTranslation(24.5f * 4096.0f, 32.0f * 4096.0f + 500.0f);
        spinInst.cellIndex = 123u;
        spinInst.cellX = 24;
        spinInst.cellY = 32;
        spinInst.spin.pivot[0] = 0.0f;
        spinInst.spin.pivot[1] = 0.0f;
        spinInst.spin.pivot[2] = 0.0f;
        spinInst.spin.axis[0] = 1.0f;
        spinInst.spin.omega = 1.0f;
        scene.instances.push_back(spinInst);

        // Standalone house with kInvalidCell (cellX/cellY left 0,0) positioned at (-10.5, -10.5) must mark (-11,-11), NOT (0,0).
        snan::SnanAsset house;
        house.aabbMin[0] = -400.0f; house.aabbMin[1] = -400.0f; house.aabbMin[2] = 0.0f;
        house.aabbMax[0] = 400.0f;  house.aabbMax[1] = 400.0f;  house.aabbMax[2] = 400.0f;
        scene.assets.push_back(house);
        snan::viewer::SceneInstance houseInst;
        houseInst.assetIndex = 1u;
        houseInst.world = MakeTranslation(-10.5f * 4096.0f, -10.5f * 4096.0f);
        houseInst.cellIndex = snan::viewer::kInvalidCell;
        houseInst.cellX = 0;
        houseInst.cellY = 0;
        scene.instances.push_back(houseInst);

        // Distant FX instance in cell (8, 8).
        auto fx = std::make_shared<snan::world::FxCatalog>();
        snan::world::FxInstance fi{};
        fi.cellX = 8;
        fi.cellY = 8;
        fi.pos[0] = 8.5f * 4096.0f;
        fi.pos[1] = 8.5f * 4096.0f;
        fi.pos[2] = 0.0f;
        fx->instances.push_back(fi);
        scene.fx = fx;

        const auto cov = BuildNativeLodTileCoverageFromScene(kBrumaWorldId, "BSHeartland", scene);
        REQUIRE(cov != nullptr);
        CHECK(cov->InstanceCount() == 2u);
        CHECK(cov->IsCellOccupied(24, 32));
        CHECK(cov->IsCellOccupied(24, 31)); // swept by spin!
        CHECK(cov->IsCellOccupied(-11, -11));
        CHECK_FALSE(cov->IsCellOccupied(0, 0)); // kInvalidCell did not spuriously mark (0,0)!
        CHECK(cov->IsCellOccupied(8, 8));
        CHECK_FALSE(cov->ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));
        CHECK_FALSE(cov->ShouldPreserveTile(NativeLodTileFootprint{4u, -12, -12}, kBrumaWorldId));
        CHECK_FALSE(cov->ShouldPreserveTile(NativeLodTileFootprint{4u, 8, 8}, kBrumaWorldId));
        CHECK(cov->ShouldPreserveTile(NativeLodTileFootprint{4u, 0, 0}, kBrumaWorldId));
    }

    SECTION("Overflow cells outside [-128, 127] and corrupt NaN/huge bounds behave safely") {
        NativeLodTileCoverage cov(kBrumaWorldId, "BSHeartland");
        cov.MarkCell(161, -139);
        cov.MarkCell(161, -139); // duplicate must deduplicate on Finalize
        const float nan = std::numeric_limits<float>::quiet_NaN();
        cov.MarkWorldBoundsXY(nan, 0.0f, 100.0f, 100.0f);
        // Corrupt giant box (> kMaxInstanceSpanCells) degrades safely to midpoint only.
        cov.MarkWorldBoundsXY(-500.0f * 4096.0f, -500.0f * 4096.0f, 500.0f * 4096.0f, 500.0f * 4096.0f);
        cov.Finalize();

        CHECK(cov.OccupiedCellCount() == 2u); // (161, -139) + midpoint (0, 0)
        CHECK(cov.IsCellOccupied(161, -139));
        CHECK_FALSE(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 160, -140}, kBrumaWorldId));
        CHECK(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 164, -140}, kBrumaWorldId));
        CHECK(cov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));
    }
}

TEST_CASE("Fail-closed guarantees and zero false preservations on a densely populated Tamriel grid",
          "[native-lod-coverage][tamriel]") {
    SECTION("Empty coverage, null coverage, mismatched worldspace, unknown tiles, and forced suppression never preserve") {
        NativeLodTileCoverage emptyCov(kBrumaWorldId, "BSHeartland");
        emptyCov.Finalize();
        CHECK_FALSE(emptyCov.IsValid());
        CHECK_FALSE(emptyCov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kBrumaWorldId));
        CHECK_FALSE(emptyCov.ShouldPreserveTileName("bsheartland.4.24.28.bto"));

        NativeLodTileCoverage zeroWorldCov(0u, "BSHeartland");
        zeroWorldCov.MarkCell(0, 0);
        zeroWorldCov.Finalize();
        CHECK_FALSE(zeroWorldCov.IsValid());
        CHECK_FALSE(zeroWorldCov.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, 0u));

        NativeLodTileCoverage bruma(kBrumaWorldId, "BSHeartland");
        bruma.MarkCell(24, 34);
        bruma.Finalize();

        // Unknown / unparseable tile -> suppress.
        CHECK_FALSE(bruma.ShouldPreserveTile(std::nullopt, kBrumaWorldId));
        CHECK_FALSE(bruma.ShouldPreserveTileName("obj"));
        CHECK_FALSE(bruma.ShouldPreserveTileName("objSnowHD"));
        CHECK_FALSE(bruma.ShouldPreserveTileName("bsheartland.8.24.28.bto"));

        // Worldspace mismatch -> suppress.
        CHECK_FALSE(bruma.ShouldPreserveTile(NativeLodTileFootprint{4u, 24, 28}, kTamrielWorldId));
        CHECK_FALSE(bruma.ShouldPreserveTileName("Tamriel.4.24.28.bto"));

        // Null coverage or forceVanillaSuppression -> suppress.
        const NativeObjectLodDrawQuery q{
            .passWouldSuppress = true,
            .forceVanillaSuppression = false,
            .tileWorldspaceFormId = kBrumaWorldId,
            .tile = NativeLodTileFootprint{4u, 24, 28},
        };
        CHECK(DecideNativeObjectLodDraw(nullptr, q) == NativeObjectLodDecision::Suppress);
        auto forced = q;
        forced.forceVanillaSuppression = true;
        CHECK(DecideNativeObjectLodDraw(&bruma, forced) == NativeObjectLodDecision::Suppress);
    }

    SECTION("Tamriel-style populated grid produces zero false preservations across levels 4, 8, and 16") {
        // Populate at least one cooked placement per 4x4 cell block across Tamriel's [-64, 64) x [-48, 48) grid.
        NativeLodTileCoverage tamriel(kTamrielWorldId, "Tamriel");
        for (int cy = -48; cy < 48; cy += 4) {
            for (int cx = -64; cx < 64; cx += 4) {
                tamriel.MarkCell(cx + 1, cy + 2);
                tamriel.IncrementInstanceCount();
            }
        }
        tamriel.Finalize();

        // Even scattered placements inside the cooked extent grant no
        // exception for geometry in the intervening empty cells.
        CHECK_FALSE(tamriel.BorderExtent({4, 0, 0}));
        CHECK_FALSE(tamriel.BorderExtent({16, -16, -16}));
        CHECK_FALSE(tamriel.BorderExtent({32, 0, 0}));
        std::uint32_t falsePreservations = 0u;
        for (std::uint32_t level : {4u, 8u, 16u}) {
            const auto step = static_cast<int>(level);
            for (int y = -48; y < 48; y += step) {
                for (int x = -64; x < 64; x += step) {
                    if (tamriel.ShouldPreserveTile(NativeLodTileFootprint{level, x, y}, kTamrielWorldId))
                        ++falsePreservations;
                }
            }
        }
        CHECK(falsePreservations == 0u);
    }
}

TEST_CASE("Depth prepass (0x0C), kNormal (0x00), reflection, world map, and registry make consistent decisions",
          "[native-lod-coverage][passes]") {
    auto bruma = std::make_shared<NativeLodTileCoverage>(kBrumaWorldId, "BSHeartland");
    for (int cy = 34; cy <= 44; ++cy) {
        for (int cx = 16; cx <= 32; ++cx) {
            bruma->MarkCell(cx, cy);
            bruma->IncrementInstanceCount();
        }
    }
    bruma->Finalize();

    SECTION("Exact same preserve/suppress decision across depth prepass 0x0C, kNormal 0x00, reflection, and map") {
        constexpr std::uint32_t kNormal = 0x00u;
        constexpr std::uint32_t kDepthPrepass = 0x0Cu;
        constexpr std::uint32_t kShadowMap = 0x0Du;

        const NativeLodTileFootprint emptyTile{4u, 24, 28};
        const NativeLodTileFootprint mixedTile{4u, 24, 32};

        auto evalExterior = [&](std::uint32_t mode, bool firstPerson, std::optional<NativeLodTileFootprint> tile) {
            const bool suppressMode = !firstPerson && photo::ShouldSuppressHandoffRenderMode(mode);
            return DecideNativeObjectLodDraw(bruma.get(), {suppressMode, false, kBrumaWorldId, tile});
        };

        // Empty tile: depth prepass 0x0C and main color kNormal 0x00 MUST agree (both PreserveEmptyTile).
        CHECK(evalExterior(kDepthPrepass, false, emptyTile) == NativeObjectLodDecision::PreserveEmptyTile);
        CHECK(evalExterior(kNormal, false, emptyTile) == NativeObjectLodDecision::PreserveEmptyTile);
        for (std::uint32_t mode = 0x00u; mode <= 0x0Cu; ++mode) {
            CAPTURE(mode);
            CHECK(evalExterior(mode, false, emptyTile) == NativeObjectLodDecision::PreserveEmptyTile);
            CHECK(evalExterior(mode, false, mixedTile) == NativeObjectLodDecision::Suppress);
            CHECK(evalExterior(mode, false, std::nullopt) == NativeObjectLodDecision::Suppress);
        }

        // First-person and shadow-map passes (0x0D+) are never suppressed.
        CHECK(evalExterior(kNormal, true, mixedTile) == NativeObjectLodDecision::Passthrough);
        CHECK(evalExterior(kShadowMap, false, mixedTile) == NativeObjectLodDecision::Passthrough);

        // 3D World Map passes (0x00 and 0x0C) also agree cleanly.
        constexpr std::uint32_t kObjects = 1u, kMapAllow = 4u;
        for (std::uint32_t mode : {kNormal, kDepthPrepass}) {
            const bool mapSuppress = ShouldSuppressWorldMapDraw(kObjects | kMapAllow, kObjects, kMapAllow, true, false, mode);
            REQUIRE(mapSuppress);
            CHECK(DecideNativeObjectLodDraw(bruma.get(), {mapSuppress, false, kBrumaWorldId, emptyTile}) ==
                  NativeObjectLodDecision::PreserveEmptyTile);
            CHECK(DecideNativeObjectLodDraw(bruma.get(), {mapSuppress, false, kBrumaWorldId, mixedTile}) ==
                  NativeObjectLodDecision::Suppress);
        }
    }

    SECTION("NativeLodTileRegistry tracks attach-before-dataset, ancestor priority, warm resume, and world switch") {
        NativeLodTileRegistry registry;

        constexpr std::uintptr_t kEmpty4Root = 0x10000u;
        constexpr std::uintptr_t kEmpty8Root = 0x20000u;
        constexpr std::uintptr_t kEmpty16Root = 0x30000u;
        constexpr std::uintptr_t kMixed4Root = 0x40000u;
        constexpr std::uintptr_t kUnknownRoot = 0x50000u;
        constexpr std::uintptr_t kMultiBound = 0x60000u;
        constexpr std::uintptr_t kGeometry = 0x70000u;

        // Skyrim attaches .bto tiles before the async Nanite dataset finishes loading.
        CHECK_FALSE(registry.OnBlockAttached(kEmpty4Root, kBrumaWorldId, NativeLodTileFootprint{4u, 24, 28}).has_value());
        CHECK_FALSE(registry.OnBlockAttached(kEmpty8Root, kBrumaWorldId, NativeLodTileFootprint{8u, 24, 24}).has_value());
        CHECK_FALSE(registry.OnBlockAttached(kEmpty16Root, kBrumaWorldId, NativeLodTileFootprint{16u, 16, 16}).has_value());
        CHECK_FALSE(registry.OnBlockAttached(kMixed4Root, kBrumaWorldId, NativeLodTileFootprint{4u, 24, 32}).has_value());
        CHECK_FALSE(registry.HasPreservedTiles());

        // Dataset activates -> all 3 empty tiles preserved, mixed tile suppressed, reported once.
        const auto sync1 = registry.SetCoverage(bruma, false);
        CHECK(sync1.changed);
        CHECK(sync1.worldspaceFormId == kBrumaWorldId);
        CHECK(sync1.attachedForWorld == 4u);
        CHECK(sync1.preservedForWorld == 3u);
        CHECK(sync1.newlyPreservedTiles.size() == 3u);
        CHECK(registry.HasPreservedTiles());

        // Steady-state frame call is a no-op.
        const auto steady = registry.SetCoverage(bruma, false);
        CHECK_FALSE(steady.changed);

        // Ancestor chains: geometry -> multiBound -> blockRoot (lowest to highest).
        const std::array<std::uintptr_t, 3> emptyChain4{kGeometry, kMultiBound, kEmpty4Root};
        const std::array<std::uintptr_t, 3> emptyChain8{kGeometry, kMultiBound, kEmpty8Root};
        const std::array<std::uintptr_t, 3> emptyChain16{kGeometry, kMultiBound, kEmpty16Root};
        const std::array<std::uintptr_t, 3> mixedChain{kGeometry, kMultiBound, kMixed4Root};
        const std::array<std::uintptr_t, 3> unknownChain{kGeometry, kMultiBound, kUnknownRoot};

        CHECK(registry.ShouldPreserveAncestors(emptyChain4));
        CHECK(registry.ShouldPreserveAncestors(emptyChain8));
        CHECK(registry.ShouldPreserveAncestors(emptyChain16));
        CHECK_FALSE(registry.ShouldPreserveAncestors(mixedChain));
        CHECK_FALSE(registry.ShouldPreserveAncestors(unknownChain));

        // Highest-to-lowest check: even if a child pointer somehow collided with an old preserved address,
        // a known suppressed block root above it MUST still suppress the draw!
        const std::array<std::uintptr_t, 3> collisionChain{kGeometry, kEmpty4Root, kMixed4Root};
        CHECK_FALSE(registry.ShouldPreserveAncestors(collisionChain));

        // Re-attaching an already-logged empty tile after detach preserves it without duplicate log spam.
        registry.OnBlockDetached(kEmpty4Root);
        CHECK_FALSE(registry.ShouldPreserveAncestors(emptyChain4));
        CHECK_FALSE(registry.OnBlockAttached(kEmpty4Root, kBrumaWorldId, NativeLodTileFootprint{4u, 24, 28}).has_value());
        CHECK(registry.ShouldPreserveAncestors(emptyChain4));

        // Newly streamed empty tile logs once.
        constexpr std::uintptr_t kEmpty4WestRoot = 0x80000u;
        const auto newly = registry.OnBlockAttached(kEmpty4WestRoot, kBrumaWorldId, NativeLodTileFootprint{4u, 20, 28});
        REQUIRE(newly.has_value());
        CHECK(*newly == NativeLodTileFootprint{4u, 20, 28});

        // Interior suspend -> null coverage clears preserved state; warm return restores it.
        const auto suspendSync = registry.SetCoverage(nullptr, false);
        CHECK(suspendSync.changed);
        CHECK_FALSE(registry.HasPreservedTiles());
        CHECK_FALSE(registry.ShouldPreserveAncestors(emptyChain4));

        const auto resumeSync = registry.SetCoverage(bruma, false);
        CHECK(resumeSync.changed);
        CHECK(resumeSync.preservedForWorld == 4u);
        CHECK(registry.HasPreservedTiles());
        CHECK(registry.ShouldPreserveAncestors(emptyChain4));

        // Forced vanilla suppression overrides empty-tile preservation.
        const auto forceSync = registry.SetCoverage(bruma, true);
        CHECK(forceSync.changed);
        CHECK_FALSE(registry.HasPreservedTiles());
        CHECK_FALSE(registry.ShouldPreserveAncestors(emptyChain4));
        registry.SetCoverage(bruma, false);
        CHECK(registry.ShouldPreserveAncestors(emptyChain4));

        // Name-fallback path (used only when Attach hook is unavailable).
        const std::array<std::string_view, 2> emptyNames{"obj", "bsheartland.4.24.28.bto"};
        const std::array<std::string_view, 2> mixedNames{"obj", "bsheartland.4.24.32.bto"};
        const std::array<std::string_view, 2> wrongWorldNames{"obj", "Tamriel.4.24.28.bto"};
        const std::array<std::string_view, 2> genericNames{"objSnowHD", "obj"};
        CHECK(registry.ShouldPreserveAncestors(unknownChain, emptyNames, true));
        CHECK_FALSE(registry.ShouldPreserveAncestors(unknownChain, mixedNames, true));
        CHECK_FALSE(registry.ShouldPreserveAncestors(unknownChain, wrongWorldNames, true));
        CHECK_FALSE(registry.ShouldPreserveAncestors(unknownChain, genericNames, true));

        // Fast-travel to densely populated Tamriel: prunes Bruma blocks -> HasPreservedTiles() == false!
        auto tamriel = std::make_shared<NativeLodTileCoverage>(kTamrielWorldId, "Tamriel");
        tamriel->MarkCell(0, 0);
        tamriel->Finalize();
        constexpr std::uintptr_t kTamrielRoot = 0x90000u;
        registry.OnBlockAttached(kTamrielRoot, kTamrielWorldId, NativeLodTileFootprint{4u, 0, 0});
        const auto tamSync = registry.SetCoverage(tamriel, false);
        CHECK(tamSync.changed);
        CHECK(tamSync.attachedForWorld == 1u);
        CHECK(tamSync.preservedForWorld == 0u);
        CHECK_FALSE(registry.HasPreservedTiles());
    }
}

TEST_CASE("BSHeartland mixed border draws retain the island without drawing the northern replacements",
          "[native-lod-coverage][bruma][border]") {
    // The first placement row is 34. A cliff from that row reaches into 33.
    // The island at 32 and the northern objects share a BTO and a single draw,
    // even on the larger, single-segment parent shapes.
    auto coverage = std::make_shared<NativeLodTileCoverage>(0x220A764Bu, "BSHeartland");
    constexpr float cell = 4096.f;
    coverage->MarkWorldBoundsXY(16 * cell, 33.5091f * cell, 48 * cell, 64 * cell);
    coverage->Finalize();
    REQUIRE(coverage->IsCellOccupied(26, 33));
    REQUIRE_FALSE(coverage->IsCellOccupied(26, 32));

    NativeLodTileRegistry registry;
    registry.SetCoverage(coverage, false);
    const std::array<std::uintptr_t, 2> chain{123, 456};
    for (const auto tile : {NativeLodTileFootprint{4, 24, 32}, {8, 24, 32}, {16, 16, 32}}) {
        CAPTURE(tile.level);
        registry.OnBlockAttached(chain.back(), coverage->WorldspaceFormId(), tile);
        std::shared_ptr<NativeLodBorder> border;
        REQUIRE(registry.HasDrawCandidates());
        CHECK_FALSE(registry.ShouldPreserveAncestors(chain, {}, false, &border));
        REQUIRE(border);
        CHECK(border->tile == tile);
        const auto point = [&](float x, float y) {
            return std::array<float, 3>{(x - tile.cellX) * cell / tile.level, (y - tile.cellY) * cell / tile.level, 0};
        };
        // The fort extends across cell 32 into 33. The cliff shares no indices
        // with it and is covered. A tree card is wholly beyond the cliff.
        const std::array vertices{
            point(26, 31.83f), point(26, 33.3f), point(27, 32), point(27, 33.3f),
            point(26, 34), point(27, 34.8f), point(26, 34.7f),
            point(27, 33.2f), point(27, 33.3f), point(27.1f, 33.3f)};
        std::array<std::uint16_t, 12> indices{0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        CHECK(FilterNativeLodBorder(*border, std::as_bytes(std::span(vertices)), sizeof(vertices[0]), indices) == 3);
        CHECK(indices == std::array<std::uint16_t, 12>{0, 1, 2, 1, 2, 3, 0, 0, 0, 7, 8, 9});

        // A bridge connecting two otherwise separate components must suppress
        // the entire connected surface, including triangles fully on one side.
        std::array<std::uint16_t, 9> bridge{0, 1, 2, 4, 5, 6, 1, 2, 4};
        CHECK(FilterNativeLodBorder(*border, std::as_bytes(std::span(vertices)), sizeof(vertices[0]), bridge) == 0);
        registry.OnBlockDetached(chain.back());
        CHECK_FALSE(registry.ShouldPreserveAncestors(chain, {}, false, &border));
        CHECK_FALSE(border);
        CHECK_FALSE(registry.HasDrawCandidates());
    }
}

TEST_CASE("Mixed border ownership needs a matching attached root and never opens interior holes",
          "[native-lod-coverage][border]") {
    NativeLodTileRegistry registry;
    auto cov = std::make_shared<NativeLodTileCoverage>(kBrumaWorldId, "BSHeartland");
    cov->MarkCell(-8, -7);
    cov->MarkCell(0, 0);
    cov->MarkCell(10, 10);
    cov->Finalize();
    const std::array<std::uintptr_t, 2> chain{1, 2};
    std::shared_ptr<NativeLodBorder> border;
    registry.OnBlockAttached(1, kBrumaWorldId, NativeLodTileFootprint{4, -8, -8});
    registry.OnBlockAttached(2, kBrumaWorldId, NativeLodTileFootprint{4, 0, 0});
    CHECK(registry.SetCoverage(cov, false).bordersForWorld == 1);
    CHECK_FALSE(registry.ShouldPreserveAncestors(chain, {}, false, &border));
    CHECK_FALSE(border); // Higher, interior root takes precedence.
    registry.OnBlockDetached(2);
    CHECK_FALSE(registry.ShouldPreserveAncestors(chain, {}, false, &border));
    REQUIRE(border);
    const auto first = border;
    CHECK_FALSE(registry.SetCoverage(cov, false).changed);
    CHECK_FALSE(registry.ShouldPreserveAncestors(chain, {}, false, &border));
    CHECK(border == first);
    registry.SetCoverage(cov, true);
    CHECK_FALSE(registry.ShouldPreserveAncestors(chain, {}, false, &border));
    CHECK_FALSE(border);
    registry.SetCoverage(cov, false);
    registry.OnBlockAttached(1, kTamrielWorldId, NativeLodTileFootprint{4, -8, -8});
    CHECK_FALSE(registry.ShouldPreserveAncestors(chain, {}, false, &border));
    CHECK_FALSE(border);
    registry.OnBlockDetached(1);
    const std::array<std::string_view, 1> name{"BSHeartland.4.-8.-8.bto"};
    CHECK_FALSE(registry.ShouldPreserveAncestors(chain, name, true, &border));
    CHECK_FALSE(border);
}

TEST_CASE("Border culling rejects corrupt geometry and components straddling different sides",
          "[native-lod-coverage][border]") {
    const NativeLodBorder border{{4, -4, -4}, {-8192, -8192, 4096, 4096}, {}};
    // Both points west of the edge and points south of it. A single triangle
    // spans the corner, with no vertex inside the cooked rectangle.
    float vertices[][3]{{0, 4096, 0}, {4096, 0, 0}, {4096, 2047, 0}};
    auto retained = [&](std::array<std::uint16_t, 3> indices) {
        return FilterNativeLodBorder(border, std::as_bytes(std::span(vertices)), sizeof(vertices[0]), indices);
    };
    CHECK(retained({0, 1, 2}) == 0);
    vertices[0][1] = 10;
    CHECK(retained({0, 1, 2}) == 1);
    CHECK(retained({0, 1, 3}) == 0);
    vertices[0][1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(retained({0, 1, 2}) == 0);
}

TEST_CASE("Native border index buffer preserves segment offsets and the original WARP geometry",
          "[native-lod-coverage][border][warp]") {
    using Microsoft::WRL::ComPtr;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    snan::test::MakeDevice(device, ctx, 0);
    const NativeLodBorder border{{4, 24, 32}, {16 * 4096., 33.5091 * 4096., 48 * 4096., 64 * 4096.}, {}};
    const float vertices[][3]{{1, 2000, 0}, {2, 2000, 0}, {3, 2100, 0},
                               {1, 10, 0}, {2, 10, 0}, {3, 100, 0}};
    const std::array<std::uint16_t, 6> indices{0, 1, 2, 3, 4, 5};
    auto makeBuffer = [&](UINT bind, UINT bytes, const void* data) {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = bytes;
        desc.BindFlags = bind;
        desc.Usage = D3D11_USAGE_IMMUTABLE;
        D3D11_SUBRESOURCE_DATA init{data, 0, 0};
        ComPtr<ID3D11Buffer> result;
        REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, &init, &result)));
        return result;
    };
    const auto vb = makeBuffer(D3D11_BIND_VERTEX_BUFFER, sizeof(vertices), vertices);
    const auto ib = makeBuffer(D3D11_BIND_INDEX_BUFFER, sizeof(indices), indices.data());
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(indices);
    desc.Usage = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Buffer> staging;
    REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, nullptr, &staging)));
    auto read = [&](ID3D11Buffer* src) {
        ctx->CopyResource(staging.Get(), src);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)));
        std::array<std::uint16_t, 6> result;
        std::memcpy(result.data(), mapped.pData, sizeof(result));
        ctx->Unmap(staging.Get(), 0);
        return result;
    };
    NativeLodBorderCache cache;
    auto resolve = [&](unsigned frame) {
        return cache.Resolve(border, device.Get(), ctx.Get(), frame, vb.Get(), ib.Get(), 12, 6, 2);
    };
    CHECK_FALSE(resolve(1));
    CHECK(read(ib.Get()) == indices); // Also completes the pending staging copy.
    CHECK_FALSE(resolve(1)); // Don't change between passes in a frame.
    auto* filtered = resolve(2);
    REQUIRE(filtered);
    CHECK(read(filtered) == std::array<std::uint16_t, 6>{0, 0, 0, 3, 4, 5});
    CHECK(resolve(2) == filtered);
    CHECK(resolve(3) == filtered);
    CHECK(read(ib.Get()) == indices);
    CHECK_FALSE(cache.Resolve(border, device.Get(), ctx.Get(), 4, vb.Get(), ib.Get(), 16, 6, 2));
}
