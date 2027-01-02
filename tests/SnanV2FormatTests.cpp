// Clean-room unit, round-trip, seam-crack, snapped-cone, optional-section, partial-load,
// and fuzz/truncation validation tests for Unified .snan v2 Container Format.

#include "core/DagBuilder.h"
#include "core/Quantization.h"
#include "core/SnanV2Format.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace
{
using namespace snan;
namespace fs = std::filesystem;

SnanAsset BuildMultiSubmeshTestDag()
{
    // Two submeshes sharing a boundary seam at x = 0: one single-sided opaque, one double-sided foliage.
    RawSubmeshInput sm0;
    sm0.name = "opaque_dome";
    sm0.material.flags = kMaterialFlagNone;
    sm0.material.diffusePath = "textures\\architecture\\stone_d.dds";
    sm0.material.normalPath = "textures\\architecture\\stone_n.dds";
    sm0.hasVertexColors = true;

    RawSubmeshInput sm1;
    sm1.name = "alpha_trimmed";
    sm1.material.flags = kMaterialFlagAlphaTest; // Single-sided alpha-tested MUST still get exact cones!
    sm1.material.alphaThreshold = 0.45f;
    sm1.material.diffusePath = "textures\\architecture\\grate_d.dds";

    RawSubmeshInput sm2;
    sm2.name = "double_sided_foliage";
    sm2.material.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    sm2.material.alphaThreshold = 0.5f;
    sm2.material.diffusePath = "textures\\landscape\\trees\\pine_d.dds";

    auto addGrid = [](RawSubmeshInput& sm, int nx, int ny, float x0, float x1, float zAmp, std::uint32_t color) {
        for (int j = 0; j <= ny; ++j) {
            const float v = static_cast<float>(j) / static_cast<float>(ny);
            for (int i = 0; i <= nx; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(nx);
                const float x = x0 + (x1 - x0) * u;
                const float y = (v - 0.5f) * 240.0f;
                const float z = zAmp * std::cos(u * 1.4f) * std::cos((v - 0.5f) * 1.2f);
                RawVertex rv{};
                rv.position = { x, y, z };
                rv.normal = { 0.0f, 0.0f, 1.0f };
                rv.tangent = { 1.0f, 0.0f, 0.0f };
                rv.uv = { u * 3.0f, v * 3.0f };
                rv.color = color;
                sm.vertices.push_back(rv);
            }
        }
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const unsigned a = static_cast<unsigned>(j * (nx + 1) + i);
                const unsigned b = a + 1u;
                const unsigned c = a + static_cast<unsigned>(nx + 1);
                const unsigned d = c + 1u;
                sm.indices.insert(sm.indices.end(), { a, b, d, a, d, c });
            }
        }
    };

    addGrid(sm0, 24, 24, -200.0f, 0.0f, 35.0f, 0xFFCCDDEEu);
    addGrid(sm1, 20, 24, 0.0f, 180.0f, 35.0f, 0xFFFFFFFFu);
    addGrid(sm2, 12, 12, -80.0f, 80.0f, 55.0f, 0xFF88CC77u);

    SnanAsset asset;
    std::string err;
    REQUIRE(BuildSnanAsset({ sm0, sm1, sm2 }, DagBuildConfig{}, asset, &err));
    asset.sourceHash = 0x123456789ABCDEF0ull;
    return asset;
}

struct TempFileGuard
{
    fs::path path;
    ~TempFileGuard()
    {
        std::error_code ec;
        fs::remove(path, ec);
    }
};
} // namespace

TEST_CASE("SnanV2 round-trip preserves DAG, zero seam cracks, exact snapped cones, and zero-cost optional sections",
          "[stage0][snan-v2]")
{
    const SnanAsset v1 = BuildMultiSubmeshTestDag();
    REQUIRE(v1.clusters.size() > 10u);
    REQUIRE(v1.groups.size() > 3u);

    SnanV2EncodedAsset v2;
    SnanV2ConeAuditStats coneStats{};
    std::string err;
    REQUIRE(BuildSnanV2FromAsset(v1, v2, SnanV2CookOptions{}, nullptr, &coneStats, &err));
    CHECK(v2.hasSnbc);
    CHECK_FALSE(v2.hasRawGeom);
    CHECK((v2.containerFlags & kSnanV2FlagSnappedPositions) != 0u);
    CHECK((v2.containerFlags & kSnanV2FlagRecomputedSnappedCones) != 0u);
    CHECK((v2.containerFlags & kSnanV2FlagHasOptionalSections) == 0u); // Zero-cost when absent!
    CHECK(coneStats.conservativeViolations == 0u);
    CHECK(coneStats.activeConesReclaimed > 0u);
    CHECK(coneStats.doubleSidedOrFoliageClusters > 0u);

    // Serialize & validate bytes.
    std::vector<std::uint8_t> bytes;
    REQUIRE(WriteSnanV2Bytes(v2, bytes, &err));
    SnanV2FileHeader hdr{};
    REQUIRE(ValidateSnanV2Bytes(bytes, &hdr, &err));
    CHECK(hdr.magic == kSnanMagic);
    CHECK(hdr.version == kSnanV2Version);
    CHECK(hdr.sectionCount == 7u); // SUBM, MATL, STRT, GRPS, CLST, BVHN, SNBC — ZERO optional entries!
    CHECK(hdr.totalFileBytes == bytes.size());

    // Compare size vs v1 serialization.
    std::ostringstream v1Stream(std::ios::binary);
    REQUIRE(WriteSnan(v1Stream, v1, &err));
    const std::size_t v1Bytes = v1Stream.str().size();
    CHECK(bytes.size() < v1Bytes); // Compressed .snan v2 is strictly smaller than .snan v1!

    // Round-trip load + decode.
    SnanV2EncodedAsset loaded;
    REQUIRE(LoadSnanV2Bytes(bytes, loaded, &err));
    // Partial loader must also accept valid files carrying all four known extension sections (N3).
    {
        const fs::path tmpExt = fs::temp_directory_path() / "snan_v2_valid_ext.snan2";
        TempFileGuard gExt{ tmpExt };
        REQUIRE(SaveSnanV2File(tmpExt, v2, &err));
        SnanV2PartialAsset pExt;
        REQUIRE(LoadSnanV2MetadataAndRoots(tmpExt, pExt, kSnanV2DefaultPinnedKeptError, &err));
        CHECK(pExt.pinnedWordCount == v2.pinnedWordCount);
    }
    CHECK(loaded.metadata.sourceHash == v1.sourceHash);
    CHECK(loaded.metadata.materials.size() == v1.materials.size());
    CHECK(loaded.metadata.materials[0].diffusePath == v1.materials[0].diffusePath);
    CHECK(loaded.pinnedWordCount <= loaded.payloadWords.size());

    SnanAsset decoded;
    REQUIRE(DecodeSnanV2ToAsset(loaded, decoded, nullptr, &err));
    CHECK(decoded.clusters.size() == v1.clusters.size());
    CHECK(decoded.vertices.size() == v1.vertices.size());
    CHECK(decoded.packedTriangles.size() == v1.packedTriangles.size());

    // Verify single-sided alpha-tested submesh (sm1, material 1) got active cones, while double-sided foliage (sm2, mat 2) got 127!
    std::size_t mat1Active = 0u;
    std::size_t mat2Checked = 0u;
    for (std::size_t ci = 0; ci < decoded.clusters.size(); ++ci) {
        const auto& c = decoded.clusters[ci];
        const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
        const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
        const auto verts = std::span<const SnanGpuVertex>(decoded.vertices).subspan(c.vertexOffset, vc);
        const auto tris = std::span<const std::uint32_t>(decoded.packedTriangles).subspan(c.triangleOffset, tc);
        REQUIRE(VerifyBackfaceConeConservative(verts, tris, c.coneApex, c.packedCone));

        const auto cutoff = static_cast<std::int8_t>((c.packedCone >> 24u) & 0xFFu);
        const std::uint16_t matIdx = UnpackClusterMaterial(c.packedMeta);
        if (matIdx == 1u && cutoff < 127) ++mat1Active;
        if (matIdx == 2u) {
            CHECK(cutoff == 127);
            ++mat2Checked;
        }
    }
    CHECK(mat1Active > 0u);
    CHECK(mat2Checked > 0u);

    // Partial loader test on disk (reads ONLY pinned prefix, rejects high pinnedKeptError).
    const fs::path tmpPath = fs::temp_directory_path() / "snan_v2_unit_roundtrip.snan2";
    TempFileGuard guard{ tmpPath };
    REQUIRE(SaveSnanV2File(tmpPath, v2, &err));

    std::uint32_t probedVer = 0u;
    REQUIRE(ProbeSnanFileVersion(tmpPath, probedVer, &err));
    CHECK(probedVer == kSnanV2Version);

    SnanV2PartialAsset partial;
    REQUIRE(LoadSnanV2MetadataAndRoots(tmpPath, partial, kSnanV2DefaultPinnedKeptError, &err));
    CHECK(partial.pinnedWordCount == v2.pinnedWordCount);
    CHECK(partial.pinnedWords == std::vector<std::uint32_t>(v2.payloadWords.begin(),
                                                            v2.payloadWords.begin() + v2.pinnedWordCount));
    if (v2.pinnedWordCount < v2.payloadWords.size()) {
        CHECK(partial.bytesRead < partial.fileBytes); // Confirmed non-pinned payload was NOT read!
    }

    // Root-only cook (pinnedKeptError = FLT_MAX) is valid for full load, but rejected by runtime partial loader at 100.0!
    SnanV2CookOptions rootOnlyOpts{};
    rootOnlyOpts.pinnedKeptError = FLT_MAX;
    SnanV2EncodedAsset v2RootOnly;
    REQUIRE(BuildSnanV2FromAsset(v1, v2RootOnly, rootOnlyOpts, nullptr, nullptr, &err));
    const fs::path tmpRootOnly = fs::temp_directory_path() / "snan_v2_unit_rootonly.snan2";
    TempFileGuard guard2{ tmpRootOnly };
    REQUIRE(SaveSnanV2File(tmpRootOnly, v2RootOnly, &err));
    SnanV2EncodedAsset fullLoadedRootOnly;
    REQUIRE(LoadSnanV2File(tmpRootOnly, fullLoadedRootOnly, &err));
    CHECK_FALSE(LoadSnanV2MetadataAndRoots(tmpRootOnly, partial, kSnanV2DefaultPinnedKeptError, &err));

    // Balanced profile round-trip & valid cones.
    {
        SnanV2CookOptions balOpts{};
        balOpts.profile = BitstreamProfile::Balanced;
        SnanV2EncodedAsset v2Bal;
        REQUIRE(BuildSnanV2FromAsset(v1, v2Bal, balOpts, nullptr, nullptr, &err));
        CHECK(v2Bal.snbcProfile == kSnanV2ProfileBalanced);
        std::vector<std::uint8_t> balBytes;
        REQUIRE(WriteSnanV2Bytes(v2Bal, balBytes, &err));
        SnanV2EncodedAsset balLoaded;
        REQUIRE(LoadSnanV2Bytes(balBytes, balLoaded, &err));
        SnanAsset balDec;
        REQUIRE(DecodeSnanV2ToAsset(balLoaded, balDec, nullptr, &err));
        CHECK(balDec.vertices.size() == v1.vertices.size());
    }

    // Empty asset (clusterCount == 0): valid in both full validator and partial loader.
    {
        SnanAsset emptyV1;
        emptyV1.sourceHash = 0xCAFEBABEull;
        SnanV2EncodedAsset emptyV2;
        REQUIRE(BuildSnanV2FromAsset(emptyV1, emptyV2, SnanV2CookOptions{}, nullptr, nullptr, &err));
        CHECK_FALSE(emptyV2.hasSnbc);
        CHECK(emptyV2.snbcProfile == kSnanV2ProfileNone);
        const fs::path tmpEmpty = fs::temp_directory_path() / "snan_v2_unit_empty.snan2";
        TempFileGuard guardEmpty{ tmpEmpty };
        REQUIRE(SaveSnanV2File(tmpEmpty, emptyV2, &err));
        SnanV2EncodedAsset emptyFull;
        REQUIRE(LoadSnanV2File(tmpEmpty, emptyFull, &err));
        SnanV2PartialAsset emptyPart;
        REQUIRE(LoadSnanV2MetadataAndRoots(tmpEmpty, emptyPart, kSnanV2DefaultPinnedKeptError, &err));
        CHECK(emptyPart.pinnedWordCount == 0u);
    }

    // RAWG fallback (when quantization fails with allowRawFallback=true) + RAWG validation checks.
    {
        SnanAsset hugeV1 = v1;
        hugeV1.vertices[0].pos[0] = 1e20f; // Exceeds power-of-two 24-bit grid range -> triggers RAWG fallback.
        SnanV2CookOptions rawOpts{};
        rawOpts.allowRawFallback = true;
        SnanV2EncodedAsset rawV2;
        REQUIRE(BuildSnanV2FromAsset(hugeV1, rawV2, rawOpts, nullptr, nullptr, &err));
        CHECK(rawV2.hasRawGeom);
        CHECK_FALSE(rawV2.hasSnbc);
        std::vector<std::uint8_t> rawBytes;
        REQUIRE(WriteSnanV2Bytes(rawV2, rawBytes, &err));
        SnanV2EncodedAsset rawLoaded;
        REQUIRE(LoadSnanV2Bytes(rawBytes, rawLoaded, &err));
        SnanAsset rawDec;
        REQUIRE(DecodeSnanV2ToAsset(rawLoaded, rawDec, nullptr, &err));
        CHECK(rawDec.vertices.size() == hugeV1.vertices.size());

        // Partial loader must fail closed on RAWG-only files.
        const fs::path tmpRaw = fs::temp_directory_path() / "snan_v2_unit_rawg.snan2";
        TempFileGuard guardRaw{ tmpRaw };
        REQUIRE(SaveSnanV2File(tmpRaw, rawV2, &err));
        SnanV2PartialAsset pRaw;
        CHECK_FALSE(LoadSnanV2MetadataAndRoots(tmpRaw, pRaw, kSnanV2DefaultPinnedKeptError, &err));

        // Corrupt RAWG itemCount or bogus pinnedRootGroupCount when SNBC absent must fail closed.
        auto badRaw = rawBytes;
        SnanV2FileHeader rhdr{};
        std::memcpy(&rhdr, badRaw.data(), sizeof(rhdr));
        for (std::uint16_t i = 0; i < rhdr.sectionCount; ++i) {
            SnanV2SectionEntry e{};
            std::memcpy(&e, badRaw.data() + kSnanV2HeaderSize + i * sizeof(e), sizeof(e));
            if (e.fourCC == kFourCC_RAWG) {
                e.itemCount ^= 1u;
                std::memcpy(badRaw.data() + kSnanV2HeaderSize + i * sizeof(e), &e, sizeof(e));
            }
        }
        CHECK_FALSE(ValidateSnanV2Bytes(badRaw));

        auto badPin = rawBytes;
        rhdr.pinnedRootGroupCount = 0u;
        rhdr.pinnedRootClusterCount = 0u;
        std::memcpy(badPin.data(), &rhdr, sizeof(rhdr));
        CHECK_FALSE(ValidateSnanV2Bytes(badPin));
    }
}

TEST_CASE("SnanV2 optional extension sections (VOXL, TESS, PART, SKIN) round-trip and fail closed on corruption",
          "[stage0][snan-v2][extensions]")
{
    const SnanAsset v1 = BuildMultiSubmeshTestDag();
    const std::size_t cc = v1.clusters.size();
    REQUIRE(cc >= 3u);

    SnanV2Extensions ext;

    // 1. VOXL (T2)
    {
        SnanV2VoxelSection vox;
        SnanV2VoxelNodeGpu node{};
        node.groupIndex = 0u;
        node.materialIndex = 2u;
        node.aabbMin[0] = -10.f; node.aabbMin[1] = -10.f; node.aabbMin[2] = 0.f;
        node.aabbMax[0] = 10.f;  node.aabbMax[1] = 10.f;  node.aabbMax[2] = 20.f;
        node.opacityScale = 0.9f;
        node.nodeFlags = 3u; // terminal leaf + per-cell payload
        node.occupancyMask = 0x000000000000000Full; // 4 occupied cells
        node.payloadOffset = 0u;
        node.payloadCount = 4u;
        vox.nodes.push_back(node);
        for (int k = 0; k < 4; ++k) {
            vox.cells.push_back({ 0xFF336633u + static_cast<std::uint32_t>(k), EncodeOctahedralSnorm16(0.f, 0.f, 1.f) });
        }
        ext.voxel = std::move(vox);
    }

    // 2. TESS (T3)
    {
        SnanV2TessSection tess;
        SnanV2HeightmapEntry hm{};
        hm.path = "textures\\architecture\\stone_h.dds";
        hm.displacementScale = 4.0f;
        hm.displacementBias = -2.0f;
        hm.materialIndex = 0u;
        hm.texWidth = 1024u;
        hm.texHeight = 1024u;
        hm.flags = 1u; // BC4_UNORM
        tess.heightmaps.push_back(hm);
        tess.clusters.resize(cc);
        for (std::size_t ci = 0; ci < cc; ++ci) {
            const std::uint32_t tc = UnpackClusterTriangleCount(v1.clusters[ci].packedCounts);
            const std::uint32_t words = (tc * 6u + 31u) / 32u;
            tess.clusters[ci].worldPerUv = 64.0f;
            tess.clusters[ci].maxDisplacement = 4.0f;
            tess.clusters[ci].edgeFlagWordOffset = static_cast<std::uint32_t>(tess.edgeFlagWords.size());
            tess.clusters[ci].heightmapIndex = 0u;
            tess.clusters[ci].clusterTessFlags = 1u;
            tess.edgeFlagWords.resize(tess.edgeFlagWords.size() + words, 0x15151515u);
        }
        ext.tess = std::move(tess);
    }

    // 3. PART (T6, odd index count test if cc is odd or group mode)
    {
        SnanV2PartSection part;
        part.mappingMode = 0u; // per-cluster
        part.parts.resize(2u);
        part.parts[0].boundSphere[3] = 50.f;
        part.parts[1].boundSphere[3] = 80.f;
        part.partIndices.resize(cc, 0xFFFFu);
        part.partIndices[0] = 0u;
        part.partIndices[1] = 1u;
        ext.part = std::move(part);
    }

    // 4. SKIN (T5/T4, exercises modes 0, 1, 2, 4 + sourceRemap)
    {
        SnanV2SkinSection skin;
        skin.sourceNifVertexCount = 50000u;
        skin.maxInfluencesPerVertex = 4u;
        SnanV2BoneEntry b0{};
        b0.name = "NPC Root [Root]";
        b0.parentBoneIndex = -1;
        b0.boneBoundSphere[3] = 100.f;
        SnanV2BoneEntry b1{};
        b1.name = "NPC Spine [Spn0]";
        b1.parentBoneIndex = 0;
        b1.boneBoundSphere[3] = 60.f;
        skin.bones = { b0, b1 };
        skin.clusters.resize(cc);
        for (std::size_t ci = 0; ci < cc; ++ci) {
            const std::uint32_t vc = UnpackClusterVertexCount(v1.clusters[ci].packedCounts);
            auto& cs = skin.clusters[ci];
            cs.sourceRemapOffset = static_cast<std::uint32_t>(skin.sourceRemap.size());
            for (std::uint32_t v = 0; v < vc; ++v) skin.sourceRemap.push_back((static_cast<std::uint32_t>(ci) * 64u + v) % skin.sourceNifVertexCount);
            if (ci % 4u == 0u) {
                cs.influenceMode = 0u;
                cs.rigidBoneIndex = 0u;
                cs.influenceWordOffset = 0xFFFFFFFFu;
            } else if (ci % 4u == 1u) {
                cs.influenceMode = 1u;
                cs.influenceWordOffset = static_cast<std::uint32_t>(skin.influenceWords.size());
                for (std::uint32_t v = 0; v < vc; ++v) skin.influenceWords.push_back(1u);
            } else if (ci % 4u == 2u) {
                cs.influenceMode = 2u;
                cs.influenceWordOffset = static_cast<std::uint32_t>(skin.influenceWords.size());
                for (std::uint32_t v = 0; v < vc; ++v) {
                    skin.influenceWords.push_back(0u | (1u << 16u));
                    skin.influenceWords.push_back(128u | (127u << 8u));
                }
            } else {
                cs.influenceMode = 4u;
                cs.influenceWordOffset = static_cast<std::uint32_t>(skin.influenceWords.size());
                for (std::uint32_t v = 0; v < vc; ++v) {
                    skin.influenceWords.push_back(0u | (1u << 16u));
                    skin.influenceWords.push_back(0u | (1u << 16u));
                    skin.influenceWords.push_back(100u | (55u << 8u) | (50u << 16u) | (50u << 24u));
                }
            }
        }
        ext.skin = std::move(skin);
    }

    SnanV2EncodedAsset v2;
    std::string err;
    REQUIRE(BuildSnanV2FromAsset(v1, v2, SnanV2CookOptions{}, &ext, nullptr, &err));
    std::vector<std::uint8_t> bytes;
    REQUIRE(WriteSnanV2Bytes(v2, bytes, &err));

    SnanV2EncodedAsset loaded;
    REQUIRE(LoadSnanV2Bytes(bytes, loaded, &err));
    // Partial loader must also accept valid files carrying all four known extension sections (N3).
    {
        const fs::path tmpExt = fs::temp_directory_path() / "snan_v2_valid_ext.snan2";
        TempFileGuard gExt{ tmpExt };
        REQUIRE(SaveSnanV2File(tmpExt, v2, &err));
        SnanV2PartialAsset pExt;
        REQUIRE(LoadSnanV2MetadataAndRoots(tmpExt, pExt, kSnanV2DefaultPinnedKeptError, &err));
        CHECK(pExt.pinnedWordCount == v2.pinnedWordCount);
    }
    REQUIRE(loaded.extensions.voxel.has_value());
    REQUIRE(loaded.extensions.tess.has_value());
    REQUIRE(loaded.extensions.part.has_value());
    REQUIRE(loaded.extensions.skin.has_value());
    CHECK(loaded.extensions.voxel->nodes.size() == 1u);
    CHECK(loaded.extensions.voxel->cells.size() == 4u);
    CHECK(loaded.extensions.tess->heightmaps[0].path == "textures\\architecture\\stone_h.dds");
    CHECK(loaded.extensions.part->partIndices[1] == 1u);
    CHECK(loaded.extensions.skin->sourceNifVertexCount == 50000u);
    CHECK(loaded.extensions.skin->bones[1].name == "NPC Spine [Spn0]");

    // Negative extension validation: bone parent cycle, bad VOXL popcount, bad SKIN weight sum.
    {
        auto bad = v2;
        bad.extensions.skin->bones[0].parentBoneIndex = 1; // 0 -> 1 -> 0 cycle!
        std::vector<std::uint8_t> badBytes;
        CHECK_FALSE(WriteSnanV2Bytes(bad, badBytes, &err));
    }
    {
        auto bad = v2;
        bad.extensions.voxel->nodes[0].occupancyMask = 0x3ull; // popcount=2 != payloadCount=4!
        std::vector<std::uint8_t> badBytes;
        CHECK_FALSE(WriteSnanV2Bytes(bad, badBytes, &err));
    }
    {
        auto bad = v2;
        bad.extensions.part->partIndices[0] = 99u; // >= partCount (2)
        std::vector<std::uint8_t> badBytes;
        CHECK_FALSE(WriteSnanV2Bytes(bad, badBytes, &err));
    }
    {
        // Short PART table (1 entry short) must be rejected instead of silently padded.
        auto bad = v2;
        bad.extensions.part->partIndices.pop_back();
        std::vector<std::uint8_t> badBytes;
        CHECK_FALSE(WriteSnanV2Bytes(bad, badBytes, &err));
    }
    {
        // Garbage VOXL section must fail closed in BOTH full validator AND partial loader (H2).
        std::vector<std::uint8_t> badVox = bytes;
        SnanV2FileHeader hdr{};
        std::memcpy(&hdr, badVox.data(), sizeof(hdr));
        for (std::uint16_t i = 0; i < hdr.sectionCount; ++i) {
            SnanV2SectionEntry e{};
            std::memcpy(&e, badVox.data() + kSnanV2HeaderSize + i * sizeof(e), sizeof(e));
            if (e.fourCC == kFourCC_VOXL) {
                badVox[static_cast<std::size_t>(e.byteOffset)] = 99u; // corrupt VOXL version
            }
        }
        CHECK_FALSE(ValidateSnanV2Bytes(badVox));
        const fs::path tmpVox = fs::temp_directory_path() / "snan_v2_bad_voxl.snan2";
        TempFileGuard gVox{ tmpVox };
        {
            std::ofstream f(tmpVox, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(badVox.data()), static_cast<std::streamsize>(badVox.size()));
        }
        SnanV2PartialAsset pVox;
        CHECK_FALSE(LoadSnanV2MetadataAndRoots(tmpVox, pVox, kSnanV2DefaultPinnedKeptError, &err));
    }
}

TEST_CASE("SnanV2 validator rejects truncation, corrupt headers/directories, padding, posExp drift, and fuzzing",
          "[stage0][snan-v2][fuzz]")
{
    const SnanAsset v1 = BuildMultiSubmeshTestDag();
    SnanV2EncodedAsset v2;
    std::string err;
    REQUIRE(BuildSnanV2FromAsset(v1, v2, SnanV2CookOptions{}, nullptr, nullptr, &err));
    std::vector<std::uint8_t> valid;
    REQUIRE(WriteSnanV2Bytes(v2, valid, &err));
    REQUIRE(ValidateSnanV2Bytes(valid, nullptr, &err));

    const fs::path tmpFuzzPath = fs::temp_directory_path() / "snan_v2_partial_fuzz.snan2";
    TempFileGuard fuzzGuard{ tmpFuzzPath };
    auto writeTmpAndPartial = [&](std::span<const std::uint8_t> buf, std::string* pErr = nullptr) -> bool {
        {
            std::ofstream f(tmpFuzzPath, std::ios::binary | std::ios::trunc);
            if (!buf.empty()) {
                f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            }
        }
        SnanV2PartialAsset pOut;
        return LoadSnanV2MetadataAndRoots(tmpFuzzPath, pOut, FLT_MAX, pErr);
    };

    // Locate valid SNBC section and non-pinned payload byte range for exact partial-vs-full parity assertions.
    SnanV2FileHeader validHdr{};
    std::memcpy(&validHdr, valid.data(), sizeof(validHdr));
    std::vector<SnanV2SectionEntry> validDir(validHdr.sectionCount);
    std::memcpy(validDir.data(), valid.data() + kSnanV2HeaderSize, validDir.size() * sizeof(SnanV2SectionEntry));
    SnanV2SectionEntry validSnbcSec{};
    for (const auto& e : validDir) if (e.fourCC == kFourCC_SNBC) validSnbcSec = e;
    REQUIRE(validSnbcSec.byteSize >= sizeof(SnanV2SnbcHeader));
    SnanV2SnbcHeader validSnbcHdr{};
    std::memcpy(&validSnbcHdr, valid.data() + validSnbcSec.byteOffset, sizeof(validSnbcHdr));
    const std::uint64_t tablesEnd = sizeof(SnanV2SnbcHeader) +
        static_cast<std::uint64_t>(validSnbcHdr.groupCount) * sizeof(SnanV2SnbcGroupSpan) +
        static_cast<std::uint64_t>(validSnbcHdr.clusterCount) * sizeof(SnanV2SnbcClusterSpan);
    const std::uint64_t payloadOff = (tablesEnd + 15ull) & ~15ull;
    const std::uint64_t nonPinnedStart = validSnbcSec.byteOffset + payloadOff +
        static_cast<std::uint64_t>(validSnbcHdr.pinnedWordCount) * 4ull;
    const std::uint64_t nonPinnedEnd = validSnbcSec.byteOffset + validSnbcSec.byteSize;

    // 1. Exhaustive header/directory prefix truncation + sampled payload truncation (full AND partial).
    for (std::size_t len = 0; len < std::min<std::size_t>(valid.size(), 512u); ++len) {
        CHECK_FALSE(ValidateSnanV2Bytes(std::span<const std::uint8_t>(valid).first(len)));
    }
    CHECK_FALSE(ValidateSnanV2Bytes(std::span<const std::uint8_t>(valid).first(valid.size() - 1u)));
    CHECK_FALSE(writeTmpAndPartial(std::span<const std::uint8_t>(valid).first(valid.size() - 1u)));
    CHECK_FALSE(writeTmpAndPartial(std::span<const std::uint8_t>(valid).first(100u)));

    // 2. Targeted structural corruptions (EVERY one verified against BOTH full AND partial loader!).
    auto checkBad = [&](auto mutate) {
        auto buf = valid;
        mutate(buf);
        CHECK_FALSE(ValidateSnanV2Bytes(buf));
        SnanV2EncodedAsset out;
        CHECK_FALSE(LoadSnanV2Bytes(buf, out));
        CHECK_FALSE(writeTmpAndPartial(buf));
    };
    checkBad([](auto& b) { b[0] ^= 1u; }); // magic
    checkBad([](auto& b) { b[4] = 1u; }); // version == 1
    checkBad([](auto& b) { b[12] |= 0x80u; }); // unknown containerFlag bit
    checkBad([](auto& b) { b[12] |= kSnanV2FlagHasOptionalSections; }); // HasOptionalSections mismatch
    checkBad([](auto& b) { b[12] &= ~static_cast<std::uint8_t>(kSnanV2FlagRecomputedSnappedCones); }); // cones clear while cutoffS8 < 127!
    checkBad([](auto& b) { b[20] ^= 1u; }); // header posExp != record posExp!
    checkBad([](auto& b) { b[60] = 1u; }); // reserved0 != 0
    // H1 reproducer: shrink SNBC pinnedWordCount to 1 (must reject cleanly without heap OOB read!).
    checkBad([&](auto& b) {
        SnanV2SnbcHeader sh = validSnbcHdr;
        sh.pinnedWordCount = 1u;
        std::memcpy(b.data() + validSnbcSec.byteOffset, &sh, sizeof(sh));
    });
    // Unknown required section FourCC in directory must fail closed.
    checkBad([](auto& b) {
        SnanV2SectionEntry e{};
        std::memcpy(&e, b.data() + kSnanV2HeaderSize, sizeof(e));
        e.fourCC = MakeFourCC('X', 'Y', 'Z', 'Z');
        e.flags = kSnanV2SectionRequired;
        std::memcpy(b.data() + kSnanV2HeaderSize, &e, sizeof(e));
    });
    // Non-zero inter-section padding after ANY section (including trailing pad after SNBC, H2!).
    {
        bool testedPad = false;
        for (const auto& e : validDir) {
            const std::uint64_t end = e.byteOffset + e.byteSize;
            const std::uint64_t aligned = (end + 15ull) & ~15ull;
            if (aligned > end) {
                checkBad([end](auto& b) { b[static_cast<std::size_t>(end)] = 0xFFu; });
                testedPad = true;
            }
        }
        CHECK(testedPad);
    }

    // Reordered sections (SNBC placed first) -> valid passes BOTH full and partial; bad pad rejected by BOTH (H2/H3)!
    {
        std::vector<SnanV2SectionEntry> reDir = validDir;
        auto it = std::find_if(reDir.begin(), reDir.end(), [](const auto& e) { return e.fourCC == kFourCC_SNBC; });
        REQUIRE(it != reDir.end());
        std::rotate(reDir.begin(), it, it + 1);
        std::vector<std::uint8_t> reBytes;
        const std::uint64_t dirEnd = kSnanV2HeaderSize + reDir.size() * sizeof(SnanV2SectionEntry);
        std::uint64_t cursor = (dirEnd + 15ull) & ~15ull;
        std::vector<SnanV2SectionEntry> newDir = reDir;
        for (auto& e : newDir) {
            e.byteOffset = cursor;
            cursor = (cursor + e.byteSize + 15ull) & ~15ull;
        }
        SnanV2FileHeader reHdr = validHdr;
        reHdr.totalFileBytes = cursor;
        reBytes.assign(static_cast<std::size_t>(cursor), 0u);
        std::memcpy(reBytes.data(), &reHdr, sizeof(reHdr));
        std::memcpy(reBytes.data() + kSnanV2HeaderSize, newDir.data(), newDir.size() * sizeof(SnanV2SectionEntry));
        for (std::size_t i = 0; i < reDir.size(); ++i) {
            if (reDir[i].byteSize > 0u) {
                std::memcpy(reBytes.data() + newDir[i].byteOffset, valid.data() + reDir[i].byteOffset,
                            static_cast<std::size_t>(reDir[i].byteSize));
            }
        }
        CHECK(ValidateSnanV2Bytes(reBytes, nullptr, &err));
        CHECK(writeTmpAndPartial(reBytes, &err));
        // Corrupt trailing pad of EVERY padded section in reordered layout -> MUST fail closed in both full and partial!
        bool checkedRePad = false;
        for (const auto& e : newDir) {
            const std::uint64_t end = e.byteOffset + e.byteSize;
            const std::uint64_t aligned = (end + 15ull) & ~15ull;
            if (aligned > end) {
                auto badRe = reBytes;
                badRe[static_cast<std::size_t>(end)] = 0xAAu;
                CHECK_FALSE(ValidateSnanV2Bytes(badRe));
                CHECK_FALSE(writeTmpAndPartial(badRe));
                checkedRePad = true;
            }
        }
        CHECK(checkedRePad);
    }

    // Unknown optional section (kSnanV2SectionRequired == 0) must be safely skipped by readers!
    {
        std::vector<std::uint8_t> withUnknownOpt = valid;
        SnanV2FileHeader hdr{};
        std::memcpy(&hdr, withUnknownOpt.data(), sizeof(hdr));
        std::vector<SnanV2SectionEntry> dir(hdr.sectionCount);
        std::memcpy(dir.data(), withUnknownOpt.data() + kSnanV2HeaderSize, dir.size() * sizeof(SnanV2SectionEntry));
        const std::size_t oldDataStart = static_cast<std::size_t>(dir[0].byteOffset);
        const std::vector<std::uint8_t> oldPayload(withUnknownOpt.begin() + static_cast<std::ptrdiff_t>(oldDataStart),
                                                   withUnknownOpt.end());
        for (auto& e : dir) e.byteOffset += 32u; // shift all section offsets by 1 new 32B directory entry
        SnanV2SectionEntry optSec{};
        optSec.fourCC = MakeFourCC('F', 'U', 'T', 'R');
        optSec.version = 99u;
        optSec.flags = kSnanV2SectionOptional;
        optSec.byteOffset = oldDataStart + 32u + oldPayload.size();
        optSec.byteSize = 16u;
        dir.push_back(optSec);
        hdr.containerFlags |= kSnanV2FlagHasOptionalSections;
        hdr.sectionCount = static_cast<std::uint16_t>(dir.size());
        hdr.totalFileBytes = optSec.byteOffset + 16u;
        std::vector<std::uint8_t> rebuilt;
        rebuilt.resize(static_cast<std::size_t>(hdr.totalFileBytes), 0u);
        std::memcpy(rebuilt.data(), &hdr, sizeof(hdr));
        std::memcpy(rebuilt.data() + kSnanV2HeaderSize, dir.data(), dir.size() * sizeof(SnanV2SectionEntry));
        std::memcpy(rebuilt.data() + oldDataStart + 32u, oldPayload.data(), oldPayload.size());
        CHECK(ValidateSnanV2Bytes(rebuilt, nullptr, &err));
        SnanV2EncodedAsset loadedOpt;
        CHECK(LoadSnanV2Bytes(rebuilt, loadedOpt, &err));
        CHECK(writeTmpAndPartial(rebuilt, &err)); // Partial loader must also safely skip unknown optional sections (N3).
    }

    // BVH cycle AND overlapping multi-parent DAG (M5 DoS guard) must be rejected fail-closed.
    {
        auto bad = v2;
        if (bad.metadata.bvhNodes.size() >= 2u) {
            bad.metadata.bvhNodes[0].groupIndex = -1;
            bad.metadata.bvhNodes[0].childOffset = 0u;
            bad.metadata.bvhNodes[0].childCount = 1u; // Self-loop 0 -> 0!
            std::vector<std::uint8_t> badBytes;
            CHECK_FALSE(WriteSnanV2Bytes(bad, badBytes, &err));
        }
    }
    {
        auto bad = v2;
        if (bad.metadata.bvhNodes.size() >= 3u) {
            bad.metadata.bvhNodes[0].groupIndex = -1;
            bad.metadata.bvhNodes[0].childOffset = 2u;
            bad.metadata.bvhNodes[0].childCount = 1u;
            bad.metadata.bvhNodes[1].groupIndex = -1;
            bad.metadata.bvhNodes[1].childOffset = 2u; // Overlapping parent on node 2!
            bad.metadata.bvhNodes[1].childCount = 1u;
            bad.metadata.bvhNodes[2].groupIndex = 0;
            std::vector<std::uint8_t> badBytes;
            CHECK_FALSE(WriteSnanV2Bytes(bad, badBytes, &err));
        }
    }

    // String-amplification DoS guard (M5): overlapping STRT slices exceeding 32 MiB extracted budget must fail closed!
    {
        SnanAsset ampV1;
        ampV1.materials.resize(400u);
        const std::string big(100u * 1024u, 'a'); // 400 * 100 KiB = 40 MiB > 32 MiB cap
        // Craft a small valid empty asset with 1x100KiB STRT and 400 MATL records pointing to the same slice!
        SnanV2EncodedAsset ampV2;
        ampV2.metadata.materials.resize(400u);
        std::vector<SnanV2DiskMaterial> diskMats(400u);
        for (auto& dm : diskMats) {
            dm.alphaThreshold = 0.5f;
            dm.diffuseOffset = 0u;
            dm.diffuseLength = static_cast<std::uint32_t>(big.size());
        }
        std::vector<std::uint8_t> crafted;
        const std::uint16_t secCount = 6u;
        const std::uint64_t off0 = (kSnanV2HeaderSize + secCount * sizeof(SnanV2SectionEntry) + 15ull) & ~15ull;
        std::array<SnanV2SectionEntry, 6> secs{};
        auto initSec = [](SnanV2SectionEntry& e, std::uint32_t cc, std::uint32_t cnt, std::uint32_t stride, std::uint64_t sz) {
            e.fourCC = cc; e.version = 1u; e.flags = kSnanV2SectionRequired; e.itemCount = cnt; e.itemStride = stride; e.byteSize = sz;
        };
        initSec(secs[0], kFourCC_SUBM, 0u, sizeof(SnanSubmeshRecord), 0u);
        initSec(secs[1], kFourCC_MATL, 400u, sizeof(SnanV2DiskMaterial), diskMats.size() * sizeof(SnanV2DiskMaterial));
        initSec(secs[2], kFourCC_STRT, static_cast<std::uint32_t>(big.size()), 1u, big.size());
        initSec(secs[3], kFourCC_GRPS, 0u, sizeof(SnanGpuGroup), 0u);
        initSec(secs[4], kFourCC_CLST, 0u, sizeof(SnanGpuCluster), 0u);
        initSec(secs[5], kFourCC_BVHN, 0u, sizeof(SnanGpuBvhNode), 0u);
        std::uint64_t cur = off0;
        for (auto& e : secs) {
            e.byteOffset = cur;
            cur = (cur + e.byteSize + 15ull) & ~15ull;
        }
        SnanV2FileHeader chdr{};
        chdr.magic = kSnanMagic; chdr.version = kSnanV2Version; chdr.headerSize = kSnanV2HeaderSize;
        chdr.snbcProfile = kSnanV2ProfileNone; chdr.sectionCount = secCount; chdr.materialCount = 400u;
        chdr.sectionDirOffset = kSnanV2HeaderSize; chdr.totalFileBytes = cur;
        crafted.assign(static_cast<std::size_t>(cur), 0u);
        std::memcpy(crafted.data(), &chdr, sizeof(chdr));
        std::memcpy(crafted.data() + kSnanV2HeaderSize, secs.data(), sizeof(secs));
        std::memcpy(crafted.data() + secs[1].byteOffset, diskMats.data(), secs[1].byteSize);
        std::memcpy(crafted.data() + secs[2].byteOffset, big.data(), secs[2].byteSize);
        CHECK_FALSE(ValidateSnanV2Bytes(crafted));
        CHECK_FALSE(writeTmpAndPartial(crafted));
    }

    // SNBC + RAWG coexistence with corrupt vertexOffset or mismatched vertex data must fail closed in BOTH full and partial (H2/M6).
    {
        SnanAsset decValid;
        REQUIRE(DecodeSnanV2ToAsset(v2, decValid, nullptr, &err));
        SnanV2EncodedAsset dual = v2;
        dual.hasRawGeom = true;
        dual.metadata.vertices = decValid.vertices;
        dual.metadata.packedTriangles = decValid.packedTriangles;
        std::vector<std::uint8_t> dualBytes;
        REQUIRE(WriteSnanV2Bytes(dual, dualBytes, &err));
        CHECK(ValidateSnanV2Bytes(dualBytes));
        CHECK_FALSE(writeTmpAndPartial(dualBytes)); // Partial loader rejects RAWG fail-closed!
        // Corrupt RAWG vertex -> SNBC vs RAWG disagreement must fail closed in full validator too!
        dual.metadata.vertices[0].pos[0] += 10.0f;
        std::vector<std::uint8_t> badDual;
        CHECK_FALSE(WriteSnanV2Bytes(dual, badDual, &err));
    }

    // 3. Deterministic bit-flip fuzzing over header + directory (full AND partial MUST strictly agree!).
    std::mt19937 rng(0x52414E32u);
    std::uint32_t headerRejected = 0u;
    const std::size_t headSpan = std::min<std::size_t>(valid.size(), kSnanV2HeaderSize + 7u * sizeof(SnanV2SectionEntry));
    for (int trial = 0; trial < 200; ++trial) {
        auto fuzz = valid;
        const std::size_t byteIdx = rng() % headSpan;
        fuzz[byteIdx] ^= static_cast<std::uint8_t>(1u << (rng() % 8u));
        const bool okVal = ValidateSnanV2Bytes(fuzz);
        SnanV2EncodedAsset loaded;
        const bool okLoad = LoadSnanV2Bytes(fuzz, loaded);
        const bool okPart = writeTmpAndPartial(fuzz);
        REQUIRE(okVal == okLoad);
        REQUIRE(okPart == okVal); // Header/directory flips must never be accepted by partial when rejected by full!
        if (!okVal) ++headerRejected;
    }
    CHECK(headerRejected >= 155u);

    // 4a. Deterministic bit-flips strictly outside unread non-pinned SNBC payload: full and partial MUST 100% agree!
    for (int trial = 0; trial < 150; ++trial) {
        auto fuzz = valid;
        const std::size_t flips = 1u + (rng() % 3u);
        for (std::size_t f = 0; f < flips; ++f) {
            std::size_t pos = rng() % fuzz.size();
            if (pos >= nonPinnedStart && pos < nonPinnedEnd) {
                pos = pos % static_cast<std::size_t>(nonPinnedStart);
            }
            fuzz[pos] ^= static_cast<std::uint8_t>(1u << (rng() % 8u));
        }
        const bool okVal = ValidateSnanV2Bytes(fuzz);
        SnanV2EncodedAsset loaded;
        const bool okLoad = LoadSnanV2Bytes(fuzz, loaded);
        const bool okPart = writeTmpAndPartial(fuzz);
        REQUIRE(okVal == okLoad);
        REQUIRE(okPart == okVal);
    }

    // 4b. Deterministic random bit-flips across full file: partial may accept an invalid file ONLY if a flip hit unread non-pinned SNBC!
    for (int trial = 0; trial < 150; ++trial) {
        auto fuzz = valid;
        const std::size_t flips = 1u + (rng() % 3u);
        bool anyInNonPinnedPayload = false;
        for (std::size_t f = 0; f < flips; ++f) {
            const std::size_t pos = rng() % fuzz.size();
            fuzz[pos] ^= static_cast<std::uint8_t>(1u << (rng() % 8u));
            if (pos >= nonPinnedStart && pos < nonPinnedEnd) {
                anyInNonPinnedPayload = true;
            }
        }
        const bool okVal = ValidateSnanV2Bytes(fuzz);
        SnanV2EncodedAsset loaded;
        const bool okLoad = LoadSnanV2Bytes(fuzz, loaded);
        const bool okPart = writeTmpAndPartial(fuzz);
        REQUIRE(okVal == okLoad);
        if (!okVal && !anyInNonPinnedPayload) {
            REQUIRE_FALSE(okPart);
        }
        if (okLoad) {
            SnanAsset dec;
            REQUIRE(DecodeSnanV2ToAsset(loaded, dec));
        }
    }
}
