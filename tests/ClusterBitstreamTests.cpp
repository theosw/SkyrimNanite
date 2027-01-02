// Track 7 M1 — Clean-room Stage0 tests for SNBC v1 Variable-Bit-Rate Cluster Bitstream Codec.
// Covers round-trip fidelity, quantization error < 0.5 * parentError, 0 seam cracks across
// multi-cluster / cross-LOD / cross-submesh / pinned-root boundaries, conservative culling bounds,
// determinism, 128-vertex clusters, edge modes, and adversarial fuzz/truncation/corruption rejection.

#include "core/ClusterBitstreamCodec.h"
#include "core/DagBuilder.h"
#include "core/Quantization.h"

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace
{
using namespace snan;

constexpr float kPi = 3.14159265358979323846f;

struct QuantPosKey
{
    std::uint32_t bx, by, bz;
    bool operator==(const QuantPosKey&) const = default;
    auto operator<=>(const QuantPosKey&) const = default;
};

QuantPosKey BitKey(const float p[3]) noexcept
{
    // Treat +0.0f and -0.0f identically as DagBuilder::sharedPositions does.
    auto norm = [](float v) noexcept -> std::uint32_t {
        return v == 0.0f ? 0u : std::bit_cast<std::uint32_t>(v);
    };
    return { norm(p[0]), norm(p[1]), norm(p[2]) };
}

float AngularErrorDeg(std::uint32_t octA, std::uint32_t octB) noexcept
{
    const auto a = DecodeOctahedralSnorm16(octA);
    const auto b = DecodeOctahedralSnorm16(octB);
    const float d = std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0f, 1.0f);
    return std::acos(d) * (180.0f / kPi);
}

// Canonical cyclic rotation of triangle corners (preserves winding orientation).
struct CanonTri
{
    std::array<std::uint32_t, 3> c0, c1, c2; // bit-cast positions of the 3 corners
    auto operator<=>(const CanonTri&) const = default;
};

CanonTri MakeCanonTri(const SnanGpuVertex& v0, const SnanGpuVertex& v1, const SnanGpuVertex& v2) noexcept
{
    auto bits = [](const float p[3]) noexcept -> std::array<std::uint32_t, 3> {
        return {
            p[0] == 0.0f ? 0u : std::bit_cast<std::uint32_t>(p[0]),
            p[1] == 0.0f ? 0u : std::bit_cast<std::uint32_t>(p[1]),
            p[2] == 0.0f ? 0u : std::bit_cast<std::uint32_t>(p[2])
        };
    };
    const auto b0 = bits(v0.pos), b1 = bits(v1.pos), b2 = bits(v2.pos);
    const std::array<CanonTri, 3> rots{{
        { b0, b1, b2 },
        { b1, b2, b0 },
        { b2, b0, b1 }
    }};
    return *std::min_element(rots.begin(), rots.end());
}

// Builds a multi-submesh, multi-LOD spherical/terrain DagBuilder asset with locked material seams.
SnanAsset BuildMultiSubmeshDagAsset()
{
    RawSubmeshInput sm0, sm1;
    sm0.name = "north_hemisphere";
    sm1.name = "south_hemisphere";
    sm0.material.baseColor[0] = 0.8f; sm0.material.baseColor[1] = 0.7f; sm0.material.baseColor[2] = 0.6f;
    sm1.material.baseColor[0] = 0.4f; sm1.material.baseColor[1] = 0.6f; sm1.material.baseColor[2] = 0.8f;
    sm0.hasVertexColors = true;
    sm1.hasVertexColors = true;

    constexpr int kRings = 32;
    constexpr int kSegs = 48;
    constexpr float kRadius = 180.0f;

    auto addHalf = [&](RawSubmeshInput& sm, int ringStart, int ringEnd) {
        const int rows = ringEnd - ringStart;
        for (int y = ringStart; y <= ringEnd; ++y) {
            const float v = float(y) / float(kRings);
            const float phi = v * kPi;
            for (int x = 0; x <= kSegs; ++x) {
                const float u = float(x) / float(kSegs);
                const float theta = u * 2.0f * kPi;
                const float sx = std::sin(phi) * std::cos(theta);
                const float sy = std::sin(phi) * std::sin(theta);
                const float sz = std::cos(phi);
                const float bump = 1.0f + 0.08f * std::sin(theta * 5.0f) * std::sin(phi * 3.0f);
                RawVertex rv{};
                rv.position = { sx * kRadius * bump, sy * kRadius * bump, sz * kRadius * bump };
                rv.normal = { sx, sy, sz };
                rv.uv = { u * 3.0f, v * 2.0f };
                // Vary vertex colors in [200..255] to explicitly exercise H2!
                const std::uint32_t r = 200u + static_cast<std::uint32_t>(std::lround(55.0f * u));
                const std::uint32_t g = 180u + static_cast<std::uint32_t>(std::lround(75.0f * v));
                const std::uint32_t b = 210u + static_cast<std::uint32_t>((x + y) % 46);
                rv.color = r | (g << 8u) | (b << 16u) | (255u << 24u);
                sm.vertices.push_back(rv);
            }
        }
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < kSegs; ++x) {
                const std::uint32_t i0 = static_cast<std::uint32_t>(y * (kSegs + 1) + x);
                const std::uint32_t i1 = i0 + 1u;
                const std::uint32_t i2 = i0 + static_cast<std::uint32_t>(kSegs + 1);
                const std::uint32_t i3 = i2 + 1u;
                if (ringStart + y != 0) {
                    sm.indices.push_back(i0); sm.indices.push_back(i2); sm.indices.push_back(i1);
                }
                if (ringStart + y != kRings - 1) {
                    sm.indices.push_back(i1); sm.indices.push_back(i2); sm.indices.push_back(i3);
                }
            }
        }
    };
    addHalf(sm0, 0, kRings / 2);
    addHalf(sm1, kRings / 2, kRings);

    DagBuildConfig cfg;
    SnanAsset asset;
    std::string err;
    REQUIRE(BuildSnanAsset({ sm0, sm1 }, cfg, asset, &err));
    REQUIRE(asset.clusters.size() > 20u);
    REQUIRE(asset.groups.size() > 4u);
    return asset;
}

} // namespace

TEST_CASE("ClusterBitstreamCodec round-trip fidelity, <0.5*parentError, zero seam cracks, and determinism",
          "[stage0][bitstream]")
{
    const SnanAsset asset = BuildMultiSubmeshDagAsset();

    for (const BitstreamProfile profile : { BitstreamProfile::HighPrecision, BitstreamProfile::Balanced }) {
        CAPTURE(static_cast<int>(profile));
        BitstreamEncodeConfig cfg;
        cfg.profile = profile;

        std::vector<std::uint32_t> pageA, pageB;
        std::int8_t posExpA = 0, posExpB = 0;
        BitstreamClusterStats totals{};
        std::string err;
        REQUIRE(EncodeAssetToBitstreamPage(asset, cfg, pageA, &posExpA, &totals, &err));
        REQUIRE(EncodeAssetToBitstreamPage(asset, cfg, pageB, &posExpB, nullptr, &err));
        // Determinism: identical byte-for-byte output.
        CHECK(posExpA == posExpB);
        REQUIRE(pageA == pageB);

        std::uint32_t pageClusters = 0u;
        REQUIRE(ValidateClusterBitstreamPage(pageA, &pageClusters, &err));
        REQUIRE(pageClusters == asset.clusters.size());

        std::vector<std::vector<SnanGpuVertex>> decVerts;
        std::vector<std::vector<std::uint32_t>> decTris;
        REQUIRE(DecodeClusterBitstreamPage(pageA, decVerts, decTris, nullptr, &err));
        REQUIRE(decVerts.size() == asset.clusters.size());
        REQUIRE(decTris.size() == asset.clusters.size());

        const float step = BitstreamPowerOfTwoFloat(posExpA);
        const float maxAllowedAxisErr = 0.5f * step + 1e-6f;
        const float maxAllowed3dErr = 0.86602545f * step + 1e-6f;
        const float maxTanDeg = (profile == BitstreamProfile::HighPrecision) ? 0.96f : 1.94f;

        // Track shared input float32 positions -> decoded float32 positions across ALL clusters, LODs, and submeshes!
        std::map<QuantPosKey, QuantPosKey> seamMap;
        std::size_t sharedSeamObservations = 0u;
        std::size_t seamCracks = 0u;
        std::size_t parentErrViolations = 0u;

        // Also test pinned-root snapping parity: snapping any original vertex with posExpA must equal decoded pos!
        SnanAsset snappedCopy = asset;
        REQUIRE(SnapVerticesToPositionGrid(snappedCopy.vertices, posExpA, &err));
        ApplySnappedBoundsInflation(snappedCopy, posExpA);

        float maxPosErr3d = 0.0f;
        float maxNormDegLeaf = 0.0f, maxNormDegCoarse = 0.0f;
        float maxTanDegSeen = 0.0f;

        for (std::size_t ci = 0; ci < asset.clusters.size(); ++ci) {
            const SnanGpuCluster& c = asset.clusters[ci];
            const SnanGpuCluster& sc = snappedCopy.clusters[ci];
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
            const std::uint8_t lod = UnpackClusterLodLevel(c.packedMeta);
            REQUIRE(decVerts[ci].size() == vc);
            REQUIRE(decTris[ci].size() == tc);

            // Verify canonicalized triangle multiset matches snapped original triangles (winding preserved!).
            std::vector<CanonTri> origCanon, decCanon;
            origCanon.reserve(tc);
            decCanon.reserve(tc);
            for (std::uint32_t t = 0; t < tc; ++t) {
                const std::uint32_t pt = asset.packedTriangles[c.triangleOffset + t];
                const std::uint32_t i0 = pt & 0xFFu, i1 = (pt >> 8u) & 0xFFu, i2 = (pt >> 16u) & 0xFFu;
                origCanon.push_back(MakeCanonTri(snappedCopy.vertices[c.vertexOffset + i0],
                                                 snappedCopy.vertices[c.vertexOffset + i1],
                                                 snappedCopy.vertices[c.vertexOffset + i2]));
                const std::uint32_t dt = decTris[ci][t];
                const std::uint32_t d0 = dt & 0xFFu, d1 = (dt >> 8u) & 0xFFu, d2 = (dt >> 16u) & 0xFFu;
                REQUIRE(d0 < vc);
                REQUIRE(d1 < vc);
                REQUIRE(d2 < vc);
                decCanon.push_back(MakeCanonTri(decVerts[ci][d0], decVerts[ci][d1], decVerts[ci][d2]));
            }
            std::sort(origCanon.begin(), origCanon.end());
            std::sort(decCanon.begin(), decCanon.end());
            REQUIRE(decCanon == origCanon);

            // Verify strictly conservative culling bounds (0 slack) contain every decoded vertex.
            const auto& sg = snappedCopy.groups[c.parentGroup];
            for (std::uint32_t v = 0; v < vc; ++v) {
                const SnanGpuVertex& dv = decVerts[ci][v];
                for (int k = 0; k < 3; ++k) {
                    CHECK(dv.pos[k] >= sc.aabbMin[k]);
                    CHECK(dv.pos[k] <= sc.aabbMax[k]);
                    CHECK(dv.pos[k] >= snappedCopy.aabbMin[k]);
                    CHECK(dv.pos[k] <= snappedCopy.aabbMax[k]);
                }
                const auto dist3 = [](const float a[3], const float b[3]) {
                    const double dx = double(a[0]) - double(b[0]);
                    const double dy = double(a[1]) - double(b[1]);
                    const double dz = double(a[2]) - double(b[2]);
                    return std::sqrt(dx * dx + dy * dy + dz * dz);
                };
                CHECK(dist3(dv.pos, sc.center) <= double(sc.radius));
                CHECK(dist3(dv.pos, sg.center) <= double(sg.radius));
                CHECK(dist3(dv.pos, snappedCopy.boundingSphere) <= double(snappedCopy.boundingSphere[3]));
            }
            // Cone cutoff disabled (127) on snapped bounds inflation.
            CHECK(static_cast<std::int8_t>(sc.packedCone >> 24u) == 127);

            // Check per-vertex position error, parentError bound, UV error, and ACTUAL decoded-position seam invariance.
            const float parentErr = asset.groups[c.parentGroup].error;
            for (std::uint32_t v = 0; v < vc; ++v) {
                const SnanGpuVertex& ov = asset.vertices[c.vertexOffset + v];
                const SnanGpuVertex& sv = snappedCopy.vertices[c.vertexOffset + v];
                // Match against ACTUAL decoded vertex in decVerts[ci] (not snappedCopy self-comparison).
                int matchedDec = -1;
                float bestNormDeg = 180.0f, bestTanDeg = 180.0f, bestUvErr = 1e9f;
                for (std::uint32_t d = 0; d < vc; ++d) {
                    const SnanGpuVertex& dv = decVerts[ci][d];
                    if (BitKey(dv.pos) == BitKey(sv.pos) && ov.colorRgba8 == dv.colorRgba8 && ov.aux == dv.aux) {
                        const float nd = AngularErrorDeg(ov.octNormal, dv.octNormal);
                        const float td = AngularErrorDeg(ov.octTangent, dv.octTangent);
                        const auto ouv = UnpackHalf2(ov.uvHalf);
                        const auto duv = UnpackHalf2(dv.uvHalf);
                        const float ue = std::max(std::abs(duv[0] - ouv[0]), std::abs(duv[1] - ouv[1]));
                        if (matchedDec < 0 || (nd + td + ue) < (bestNormDeg + bestTanDeg + bestUvErr)) {
                            matchedDec = static_cast<int>(d);
                            bestNormDeg = nd;
                            bestTanDeg = td;
                            bestUvErr = ue;
                        }
                    }
                }
                REQUIRE(matchedDec >= 0);
                const SnanGpuVertex& dv = decVerts[ci][static_cast<std::size_t>(matchedDec)];
                const QuantPosKey inKey = BitKey(ov.pos);
                const QuantPosKey outKey = BitKey(dv.pos);
                const auto [it, inserted] = seamMap.emplace(inKey, outKey);
                if (!inserted) {
                    ++sharedSeamObservations;
                    if (!(it->second == outKey)) {
                        ++seamCracks;
                    }
                }
                const float ex = std::abs(dv.pos[0] - ov.pos[0]);
                const float ey = std::abs(dv.pos[1] - ov.pos[1]);
                const float ez = std::abs(dv.pos[2] - ov.pos[2]);
                CHECK(ex <= maxAllowedAxisErr);
                CHECK(ey <= maxAllowedAxisErr);
                CHECK(ez <= maxAllowedAxisErr);
                const float e3 = std::sqrt(ex * ex + ey * ey + ez * ez);
                maxPosErr3d = std::max(maxPosErr3d, e3);
                CHECK(e3 <= maxAllowed3dErr);
                if (std::isfinite(parentErr) && parentErr > 0.0f && parentErr < 1e15f) {
                    if (e3 >= 0.5f * parentErr) {
                        ++parentErrViolations;
                    }
                }
                if (lod == 0u) maxNormDegLeaf = std::max(maxNormDegLeaf, bestNormDeg);
                else maxNormDegCoarse = std::max(maxNormDegCoarse, bestNormDeg);
                maxTanDegSeen = std::max(maxTanDegSeen, bestTanDeg);
                CHECK(bestUvErr <= (1.0f / 1024.0f) + 1e-6f);
            }
        }

        // Verify submesh AABBs and BVH node spheres were strictly inflated too.
        const float halfStep = 0.5f * step;
        for (std::size_t si = 0; si < asset.submeshes.size(); ++si) {
            for (int k = 0; k < 3; ++k) {
                CHECK(snappedCopy.submeshes[si].aabbMin[k] <= asset.submeshes[si].aabbMin[k] - halfStep);
                CHECK(snappedCopy.submeshes[si].aabbMax[k] >= asset.submeshes[si].aabbMax[k] + halfStep);
            }
        }
        const double minRDelta = 0.8660254037844387 * double(step);
        for (std::size_t bi = 0; bi < asset.bvhNodes.size(); ++bi) {
            CHECK(double(snappedCopy.bvhNodes[bi].radius) >= double(asset.bvhNodes[bi].radius) + minRDelta);
        }

        CHECK(sharedSeamObservations > 200u);
        CHECK(seamCracks == 0u);
        CHECK(parentErrViolations == 0u);
        CHECK(maxNormDegLeaf <= 0.25f);
        CHECK(maxNormDegCoarse <= 0.49f);
        CHECK(maxTanDegSeen <= maxTanDeg);

        // Verify strong compression on real DagBuilder multi-LOD mesh.
        const double rawBytes = static_cast<double>(asset.vertices.size()) * sizeof(SnanGpuVertex) +
                                static_cast<double>(asset.packedTriangles.size()) * 4.0;
        const double compBytes = static_cast<double>(pageA.size()) * 4.0;
        CHECK(compBytes < rawBytes * 0.55);
        CHECK(totals.clusterCount == asset.clusters.size());
    }

    // Regression: fixedPosExp prevents grid drift across a power-of-two extent boundary after ApplySnappedBoundsInflation,
    // and ApplySnappedBoundsInflation rounds sphere radii strictly UP even at large float32 radii (e.g. 200000 at E=0).
    {
        SnanAsset edgeAsset;
        edgeAsset.aabbMin[0] = 0.0f; edgeAsset.aabbMax[0] = 4095.9f;
        edgeAsset.aabbMin[1] = 0.0f; edgeAsset.aabbMax[1] = 10.0f;
        edgeAsset.aabbMin[2] = 0.0f; edgeAsset.aabbMax[2] = 10.0f;
        edgeAsset.boundingSphere[3] = 200000.0f;
        SnanGpuGroup g{};
        g.radius = 200000.0f; g.error = FLT_MAX; g.clusterCount = 1u;
        edgeAsset.groups.push_back(g);
        SnanGpuBvhNode bn{};
        bn.radius = 200000.0f; bn.groupIndex = 0;
        edgeAsset.bvhNodes.push_back(bn);
        SnanSubmeshRecord sm{};
        sm.aabbMax[0] = 4095.9f; sm.aabbMax[1] = 10.0f; sm.aabbMax[2] = 10.0f;
        sm.groupCount = 1u; sm.clusterCount = 1u;
        edgeAsset.submeshes.push_back(sm);
        SnanGpuCluster cl{};
        cl.aabbMax[0] = 4095.9f; cl.aabbMax[1] = 10.0f; cl.aabbMax[2] = 10.0f;
        cl.radius = 200000.0f; cl.refinedGroup = -1; cl.parentGroup = 0u;
        cl.packedCounts = PackClusterCounts(3u, 1u);
        edgeAsset.clusters.push_back(cl);
        edgeAsset.vertices.resize(3u);
        edgeAsset.vertices[0].pos[0] = 0.2f;     edgeAsset.vertices[0].pos[1] = 0.0f; edgeAsset.vertices[0].pos[2] = 0.0f;
        edgeAsset.vertices[1].pos[0] = 4095.9f;  edgeAsset.vertices[1].pos[1] = 0.0f; edgeAsset.vertices[1].pos[2] = 0.0f;
        edgeAsset.vertices[2].pos[0] = 100.25f;  edgeAsset.vertices[2].pos[1] = 10.0f; edgeAsset.vertices[2].pos[2] = 0.0f;
        for (auto& v : edgeAsset.vertices) {
            v.octNormal = EncodeOctahedralSnorm16(0.0f, 0.0f, 1.0f);
            v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
            v.uvHalf = PackHalf2(0.5f, 0.5f);
            v.colorRgba8 = 0xFFFFFFFFu;
            v.aux = kBitstreamDefaultAuxBase;
        }
        edgeAsset.packedTriangles.push_back(PackTriangle(0u, 1u, 2u));

        std::int8_t origExp = 0;
        std::string err;
        REQUIRE(ComputeAssetPositionExponent(edgeAsset, origExp, &err));
        REQUIRE(origExp == -1); // 4095.9 / 4096 < 1.0 -> E = -1 (step 0.5)

        SnanAsset inflated = edgeAsset;
        REQUIRE(SnapVerticesToPositionGrid(inflated.vertices, origExp, &err));
        ApplySnappedBoundsInflation(inflated, origExp);
        // Without fixedPosExp, recomputing on inflated bounds crosses 4096 and jumps to E = 0!
        std::int8_t driftedExp = 0;
        REQUIRE(ComputeAssetPositionExponent(inflated, driftedExp, &err));
        CHECK(driftedExp == 0);

        // Passing &origExp locks encoding to the exact same grid (-1) as the snapped roots -> 0 cracks!
        std::vector<std::uint32_t> fixedPage;
        std::int8_t usedExp = 127;
        REQUIRE(EncodeAssetToBitstreamPage(inflated, BitstreamEncodeConfig{}, fixedPage, &usedExp, nullptr, &err, &origExp));
        CHECK(usedExp == origExp);
        std::vector<std::vector<SnanGpuVertex>> dv;
        std::vector<std::vector<std::uint32_t>> dt;
        REQUIRE(DecodeClusterBitstreamPage(fixedPage, dv, dt, nullptr, &err));
        for (const auto& sv : inflated.vertices) {
            bool foundExact = false;
            for (const auto& d : dv[0]) {
                if (BitKey(d.pos) == BitKey(sv.pos)) foundExact = true;
            }
            CHECK(foundExact);
        }

        // Strict upward rounding check at r = 200000.0f, E = 0 (where float32 round-to-nearest falls short!).
        SnanAsset bigSphere = edgeAsset;
        ApplySnappedBoundsInflation(bigSphere, 0);
        const double exactMin = 200000.0 + 0.8660254037844387;
        CHECK(double(bigSphere.boundingSphere[3]) >= exactMin);
        CHECK(double(bigSphere.groups[0].radius) >= exactMin);
        CHECK(double(bigSphere.bvhNodes[0].radius) >= exactMin);
        CHECK(double(bigSphere.clusters[0].radius) >= exactMin);
    }
}

TEST_CASE("ClusterBitstreamCodec handles 128-vertex clusters, edge attribute modes, unreferenced verts, and TreeCanopy",
          "[stage0][bitstream][edges]")
{
    // 1. Max-capacity 128-vertex, 128-triangle cluster + unreferenced vertex + varying color [200..255] + raw auxMode=3.
    std::vector<SnanGpuVertex> verts(128u);
    std::vector<std::uint32_t> tris(128u);
    for (std::uint32_t i = 0; i < 128u; ++i) {
        const float a = float(i) * (2.0f * kPi / 128.0f);
        verts[i].pos[0] = std::cos(a) * 50.0f;
        verts[i].pos[1] = std::sin(a) * 50.0f;
        verts[i].pos[2] = float(i) * 0.25f;
        verts[i].octNormal = EncodeOctahedralSnorm16(std::cos(a), std::sin(a), 0.1f);
        verts[i].octTangent = EncodeOctahedralSnorm16(-std::sin(a), std::cos(a), 0.0f);
        verts[i].uvHalf = PackHalf2(float(i) / 128.0f, float(i % 17u) / 16.0f);
        const std::uint32_t ch = 200u + (i % 56u);
        verts[i].colorRgba8 = ch | ((255u - (i % 55u)) << 8u) | (200u << 16u) | (255u << 24u);
        verts[i].aux = (i << 16u) | (250u << 8u) | (i & 1u); // varying high-16 forces auxMode=3!
    }
    // Leave vertex 127 unreferenced!
    for (std::uint32_t t = 0; t < 128u; ++t) {
        const std::uint8_t i0 = 0u;
        const std::uint8_t i1 = static_cast<std::uint8_t>(1u + (t % 125u));
        const std::uint8_t i2 = static_cast<std::uint8_t>(1u + ((t + 1u) % 125u));
        tris[t] = PackTriangle(i0, i1, i2);
    }

    std::vector<std::uint32_t> rec;
    std::string err;
    REQUIRE(EncodeClusterBitstream(verts, tris, -6, 0u, BitstreamEncodeConfig{}, rec, nullptr, &err));
    REQUIRE(ValidateClusterBitstream(rec, nullptr, nullptr, nullptr, &err));
    std::vector<SnanGpuVertex> decV;
    std::vector<std::uint32_t> decT;
    REQUIRE(DecodeClusterBitstream(rec, decV, decT, nullptr, &err));
    REQUIRE(decV.size() == 128u);
    REQUIRE(decT.size() == 128u);
    // Vertex 127 (unreferenced) must be preserved at index 127 with exact aux and color.
    CHECK(decV[127].aux == verts[127].aux);
    CHECK(decV[127].colorRgba8 == verts[127].colorRgba8);

    // 2. Non-finite UV fallback (uvMode == 1) + constant non-white color (colorMode == 1) + constant aux (auxMode == 2).
    std::vector<SnanGpuVertex> uvEdge(4u);
    for (std::uint32_t i = 0; i < 4u; ++i) {
        uvEdge[i].pos[0] = float(i);
        uvEdge[i].pos[1] = float(i & 1u);
        uvEdge[i].pos[2] = 0.0f;
        uvEdge[i].octNormal = EncodeOctahedralSnorm16(0.0f, 0.0f, 1.0f);
        uvEdge[i].octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
        uvEdge[i].uvHalf = (i == 2u) ? 0x7E007C00u : PackHalf2(0.25f * float(i), 0.5f); // Inf + NaN f16!
        uvEdge[i].colorRgba8 = 0xAABBCCDDu;
        uvEdge[i].aux = 0x00008001u; // non-default constant aux -> auxMode == 2, hasAuxBaseWord == 1
    }
    const std::vector<std::uint32_t> quadTris{ PackTriangle(0, 1, 2), PackTriangle(0, 2, 3) };
    REQUIRE(EncodeClusterBitstream(uvEdge, quadTris, -4, 0u, BitstreamEncodeConfig{}, rec, nullptr, &err));
    CHECK(((rec[0] >> 28u) & 1u) == 1u); // uvMode == 1
    CHECK(((rec[0] >> 24u) & 3u) == 1u); // colorMode == 1
    CHECK(((rec[0] >> 26u) & 3u) == 2u); // auxMode == 2
    CHECK(((rec[0] >> 29u) & 1u) == 1u); // hasAuxBaseWord == 1
    REQUIRE(DecodeClusterBitstream(rec, decV, decT, nullptr, &err));
    REQUIRE(decV.size() == 4u);
    bool foundNanUv = false;
    for (const auto& dv : decV) {
        CHECK(dv.colorRgba8 == 0xAABBCCDDu);
        CHECK(dv.aux == 0x00008001u);
        if (dv.uvHalf == 0x7E007C00u) foundNanUv = true;
    }
    CHECK(foundNanUv);

    // 3. stripAuxCanopyBits + runtime TreeCanopy rewrite on decode.
    BitstreamEncodeConfig stripCfg;
    stripCfg.stripAuxCanopyBits = true;
    REQUIRE(EncodeClusterBitstream(verts, tris, -6, 0u, stripCfg, rec, nullptr, &err));
    CHECK(((rec[0] >> 26u) & 3u) == 1u); // stripped high-16 -> compact auxMode == 1 (1 bit/vert)!
    BitstreamCanopyParams canopy{ { 0.0f, 0.0f, 16.0f }, { 0.02f, 0.02f, 0.05f }, 0.75f };
    REQUIRE(DecodeClusterBitstream(rec, decV, decT, &canopy, &err));
    for (const auto& dv : decV) {
        CHECK(((dv.aux >> 28u) & 15u) == 11u); // floor(0.75 * 15 + 0.5) = 11
    }

    // 4. Degenerate 1-vertex, 1-triangle cluster.
    std::vector<SnanGpuVertex> oneV(1u);
    oneV[0].octNormal = EncodeOctahedralSnorm16(0.0f, 0.0f, 1.0f);
    oneV[0].octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
    oneV[0].colorRgba8 = 0xFFFFFFFFu;
    oneV[0].aux = kBitstreamDefaultAuxBase;
    const std::vector<std::uint32_t> oneT{ PackTriangle(0, 0, 0) };
    REQUIRE(EncodeClusterBitstream(oneV, oneT, 0, 0u, BitstreamEncodeConfig{}, rec, nullptr, &err));
    REQUIRE(DecodeClusterBitstream(rec, decV, decT, nullptr, &err));
    REQUIRE(decV.size() == 1u);
    REQUIRE(decT.size() == 1u);
    CHECK(decT[0] == 0u);
}

TEST_CASE("ClusterBitstreamCodec validator rejects truncation, corrupt headers, overflows, non-finite inputs, and bit-flip fuzz",
          "[stage0][bitstream][fuzz]")
{
    // Build a valid reference cluster + page first.
    std::vector<SnanGpuVertex> verts(12u);
    for (std::uint32_t i = 0; i < 12u; ++i) {
        verts[i].pos[0] = float(i) * 2.0f - 10.0f;
        verts[i].pos[1] = float(i % 4u) * 3.0f;
        verts[i].pos[2] = float(i / 4u) * 4.0f;
        verts[i].octNormal = EncodeOctahedralSnorm16(0.1f * float(i), 0.2f, 1.0f);
        verts[i].octTangent = EncodeOctahedralSnorm16(1.0f, -0.1f * float(i), 0.0f);
        verts[i].uvHalf = PackHalf2(0.1f * float(i), 0.2f * float(i % 3u));
        verts[i].colorRgba8 = (200u + i * 4u) | (150u << 8u) | (100u << 16u) | (255u << 24u);
        verts[i].aux = kBitstreamDefaultAuxBase | (i & 1u);
    }
    std::vector<std::uint32_t> tris;
    for (std::uint32_t t = 0; t + 2u < 12u; ++t) {
        tris.push_back(PackTriangle(static_cast<std::uint8_t>(t), static_cast<std::uint8_t>(t + 1u),
                                    static_cast<std::uint8_t>(t + 2u)));
    }
    std::vector<std::uint32_t> validRec;
    std::string err;
    REQUIRE(EncodeClusterBitstream(verts, tris, -4, 0u, BitstreamEncodeConfig{}, validRec, nullptr, &err));
    REQUIRE(ValidateClusterBitstream(validRec, nullptr, nullptr, nullptr, &err));

    std::vector<std::uint32_t> validPage;
    REQUIRE(BuildClusterBitstreamPage(std::array<std::vector<std::uint32_t>, 1>{ validRec }, validPage, &err));
    REQUIRE(ValidateClusterBitstreamPage(validPage, nullptr, &err));

    // Non-finite and out-of-range encoder rejections.
    {
        auto badV = verts;
        badV[3].pos[1] = std::numeric_limits<float>::quiet_NaN();
        std::vector<std::uint32_t> out;
        CHECK_FALSE(EncodeClusterBitstream(badV, tris, -4, 0u, BitstreamEncodeConfig{}, out, nullptr, &err));
        badV[3].pos[1] = std::numeric_limits<float>::infinity();
        CHECK_FALSE(EncodeClusterBitstream(badV, tris, -4, 0u, BitstreamEncodeConfig{}, out, nullptr, &err));
        badV[3].pos[1] = 1.0e30f; // Would overflow llround if unguarded!
        CHECK_FALSE(EncodeClusterBitstream(badV, tris, -4, 0u, BitstreamEncodeConfig{}, out, nullptr, &err));

        SnanAsset badAsset;
        badAsset.vertices = badV;
        std::int8_t posExp = 0;
        CHECK_FALSE(ComputeAssetPositionExponent(badAsset, posExp, &err));
        CHECK_FALSE(SnapVerticesToPositionGrid(badV, -4, &err));
    }

    // Truncated cluster & page rejections.
    for (std::size_t len = 0; len < validRec.size(); ++len) {
        CHECK_FALSE(ValidateClusterBitstream(std::span<const std::uint32_t>(validRec).first(len)));
    }
    for (std::size_t len = 0; len < validPage.size(); ++len) {
        CHECK_FALSE(ValidateClusterBitstreamPage(std::span<const std::uint32_t>(validPage).first(len)));
    }

    // Targeted header corruption tests.
    auto checkBadCluster = [&](auto mutate) {
        auto bad = validRec;
        mutate(bad);
        CHECK_FALSE(ValidateClusterBitstream(bad));
        std::vector<SnanGpuVertex> dv;
        std::vector<std::uint32_t> dt;
        CHECK_FALSE(DecodeClusterBitstream(bad, dv, dt));
    };
    checkBadCluster([](auto& b) { b[0] |= (1u << 30u); }); // reserved bit in w0
    checkBadCluster([](auto& b) { b[4] |= (1u << 31u); }); // reserved bit in w4
    checkBadCluster([](auto& b) { b[7] |= (1u << 28u); }); // reserved bit in w7
    checkBadCluster([](auto& b) { b[0] = (b[0] & ~0xFFu) | 0u; }); // vc == 0
    checkBadCluster([](auto& b) { b[0] = (b[0] & ~0xFFu) | 129u; }); // vc == 129
    checkBadCluster([](auto& b) { b[0] = (b[0] & ~(0xFFu << 8u)) | (129u << 8u); }); // tc == 129
    checkBadCluster([](auto& b) { b[0] = (b[0] & ~(0xFFu << 16u)) | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(-25)) << 16u); }); // posExp == -25
    checkBadCluster([](auto& b) { b[0] |= (3u << 24u); }); // colorMode == 3
    checkBadCluster([](auto& b) { b[1] = static_cast<std::uint32_t>(kBitstreamMaxQuantCoord + 1); }); // posMinQx > 2^23
    checkBadCluster([](auto& b) { b[1] = static_cast<std::uint32_t>(kBitstreamMaxQuantCoord); }); // posMinQx + dq > 2^23
    checkBadCluster([](auto& b) { b[5] = 1023u; }); // normMinX > maxQ (1022 for 10b)
    checkBadCluster([](auto& b) { b[9] += 1u; }); // indexBitCount mismatch -> exact bit consumption / clusterWords fails
    checkBadCluster([](auto& b) { b.back() |= 0x80000000u; }); // non-zero trailing pad bit (when tailBits != 0) or corrupt index!
    checkBadCluster([](auto& b) { b[10] = 0xFFFFFFFFu; }); // colorMin=255 + dq > 255!
    checkBadCluster([](auto& b) { b[11] |= (1u << 16u); }); // reserved bits in colorBitsPacked

    // Page-level corruption tests.
    auto checkBadPage = [&](auto mutate) {
        auto bad = validPage;
        mutate(bad);
        CHECK_FALSE(ValidateClusterBitstreamPage(bad));
    };
    checkBadPage([](auto& p) { p[0] ^= 1u; }); // bad magic
    checkBadPage([](auto& p) { p[1] = 2u; }); // bad version
    checkBadPage([](auto& p) { p[1] |= (1u << 16u); }); // non-zero page flags
    checkBadPage([](auto& p) { p[2] = 0u; }); // 0 clusters
    checkBadPage([](auto& p) { p[3] += 1u; }); // totalWords mismatch
    checkBadPage([](auto& p) { p.push_back(0u); p[3] = static_cast<std::uint32_t>(p.size()); }); // gap word at end!

    // Deterministic randomized bit-flip fuzzing: must NEVER crash, and decoder must agree with validator!
    // Uniform bit flips across the full page hit vertex delta payload bits ~45% of the time (which remain
    // structurally valid within their field bit widths); verify every surviving decode is finite & in-bounds.
    std::mt19937 rng(0x5B1757E0u);
    std::uint32_t rejected = 0u;
    for (int trial = 0; trial < 500; ++trial) {
        auto fuzz = validPage;
        const std::size_t flips = 1u + (rng() % 4u);
        for (std::size_t f = 0; f < flips; ++f) {
            const std::size_t w = rng() % fuzz.size();
            const std::uint32_t bit = rng() % 32u;
            fuzz[w] ^= (1u << bit);
        }
        const bool okVal = ValidateClusterBitstreamPage(fuzz);
        std::vector<std::vector<SnanGpuVertex>> dv;
        std::vector<std::vector<std::uint32_t>> dt;
        const bool okDec = DecodeClusterBitstreamPage(fuzz, dv, dt);
        REQUIRE(okVal == okDec);
        if (!okVal) {
            ++rejected;
        } else {
            for (std::size_t ci = 0; ci < dv.size(); ++ci) {
                for (const auto& v : dv[ci]) {
                    REQUIRE(std::isfinite(v.pos[0]));
                    REQUIRE(std::isfinite(v.pos[1]));
                    REQUIRE(std::isfinite(v.pos[2]));
                }
                for (const auto t : dt[ci]) {
                    REQUIRE((t & 0xFFu) < dv[ci].size());
                    REQUIRE(((t >> 8u) & 0xFFu) < dv[ci].size());
                    REQUIRE(((t >> 16u) & 0xFFu) < dv[ci].size());
                }
            }
        }
    }
    CHECK(rejected > 150u);

    // Targeted header & offset-table bit-flip fuzzing must reject almost all mutations.
    std::uint32_t headerRejected = 0u;
    const std::size_t headerSpan = std::min<std::size_t>(validPage.size(), 4u + 1u + kBitstreamFixedClusterHeaderWords);
    for (int trial = 0; trial < 100; ++trial) {
        auto fuzz = validPage;
        const std::size_t w = rng() % headerSpan;
        const std::uint32_t bit = rng() % 32u;
        fuzz[w] ^= (1u << bit);
        const bool okVal = ValidateClusterBitstreamPage(fuzz);
        std::vector<std::vector<SnanGpuVertex>> dv;
        std::vector<std::vector<std::uint32_t>> dt;
        REQUIRE(okVal == DecodeClusterBitstreamPage(fuzz, dv, dt));
        if (!okVal) ++headerRejected;
    }
    CHECK(headerRejected >= 75u);
}
