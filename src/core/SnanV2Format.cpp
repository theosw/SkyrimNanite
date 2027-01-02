#include "core/SnanV2Format.h"
#include "core/RestPoseRecipe.h"
#include "core/Quantization.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <unordered_set>

namespace snan
{
std::filesystem::path SnanV2Sibling(std::filesystem::path v1)
{
    if (v1.stem().wstring().ends_with(L"-rest"))
        v1.replace_extension("r" + std::to_string(kRestPoseRecipe) + ".snan2");
    else
        v1.replace_extension(".snan2");
    return v1;
}

namespace
{
    void SetError(std::string* outError, const std::string& msg)
    {
        if (outError) {
            *outError = msg;
        }
    }

    constexpr std::uint64_t AlignUp16(std::uint64_t v) noexcept
    {
        return (v + 15ull) & ~15ull;
    }

    constexpr bool CheckedAdd(std::uint64_t a, std::uint64_t b, std::uint64_t limit, std::uint64_t& out) noexcept
    {
        if (a > limit || b > limit - a) return false;
        out = a + b;
        return true;
    }

    constexpr bool CheckedMul(std::uint64_t a, std::uint64_t b, std::uint64_t limit, std::uint64_t& out) noexcept
    {
        if (a == 0ull || b == 0ull) {
            out = 0ull;
            return true;
        }
        if (a > limit / b) return false;
        out = a * b;
        return true;
    }

    bool IsZeroSlice(std::span<const std::uint8_t> bytes, std::uint64_t offset, std::uint64_t count) noexcept
    {
        if (offset > bytes.size() || count > bytes.size() - offset) return false;
        for (std::uint64_t i = 0; i < count; ++i) {
            if (bytes[static_cast<std::size_t>(offset + i)] != 0u) return false;
        }
        return true;
    }

    bool FiniteFloat3(const float p[3]) noexcept
    {
        return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
    }

    bool FiniteAabb(const float lo[3], const float hi[3]) noexcept
    {
        return FiniteFloat3(lo) && FiniteFloat3(hi) &&
               lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2];
    }

    bool FiniteSphere(const float center[3], float radius) noexcept
    {
        return FiniteFloat3(center) && std::isfinite(radius) && radius >= 0.0f;
    }

    float InflateSnappedRadiusUp(float r, std::int8_t posExp) noexcept
    {
        if (!std::isfinite(r)) return r;
        const float step = BitstreamPowerOfTwoFloat(static_cast<std::int32_t>(posExp));
        const double rDeltaD = 0.8660254037844387 * static_cast<double>(step);
        const double exact = static_cast<double>(r) + rDeltaD;
        float f = static_cast<float>(exact);
        if (static_cast<double>(f) < exact) {
            f = std::nextafter(f, std::numeric_limits<float>::infinity());
        }
        return f;
    }

    // Clean-room Ritter bounding sphere over 3D points, guaranteed strictly conservative in float32.
    void ComputeConservativeSphere(std::span<const SnanGpuVertex> verts, float outCenter[3], float& outRadius) noexcept
    {
        outCenter[0] = outCenter[1] = outCenter[2] = 0.0f;
        outRadius = 0.0f;
        if (verts.empty()) return;

        // Start with AABB midpoint (stable for small clusters) vs extreme-axis pair (Ritter).
        double lo[3] = { verts[0].pos[0], verts[0].pos[1], verts[0].pos[2] };
        double hi[3] = { lo[0], lo[1], lo[2] };
        std::array<std::size_t, 3> minIdx{ 0u, 0u, 0u };
        std::array<std::size_t, 3> maxIdx{ 0u, 0u, 0u };
        for (std::size_t i = 1; i < verts.size(); ++i) {
            for (int k = 0; k < 3; ++k) {
                const double v = static_cast<double>(verts[i].pos[k]);
                if (v < lo[k]) { lo[k] = v; minIdx[k] = i; }
                if (v > hi[k]) { hi[k] = v; maxIdx[k] = i; }
            }
        }
        auto dist2 = [&](const double a[3], const float b[3]) noexcept {
            const double dx = a[0] - b[0];
            const double dy = a[1] - b[1];
            const double dz = a[2] - b[2];
            return dx * dx + dy * dy + dz * dz;
        };

        // Candidate 1: AABB center.
        double cBox[3] = { 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]) };
        double rBox2 = 0.0;
        for (const auto& v : verts) rBox2 = std::max(rBox2, dist2(cBox, v.pos));

        // Candidate 2: Ritter sphere from widest axial span.
        int bestAxis = 0;
        double bestSpan2 = -1.0;
        for (int k = 0; k < 3; ++k) {
            const double pMin[3] = { verts[minIdx[k]].pos[0], verts[minIdx[k]].pos[1], verts[minIdx[k]].pos[2] };
            const double s2 = dist2(pMin, verts[maxIdx[k]].pos);
            if (s2 > bestSpan2) { bestSpan2 = s2; bestAxis = k; }
        }
        double cRit[3];
        for (int k = 0; k < 3; ++k) {
            cRit[k] = 0.5 * (static_cast<double>(verts[minIdx[bestAxis]].pos[k]) +
                             static_cast<double>(verts[maxIdx[bestAxis]].pos[k]));
        }
        double rRit = 0.5 * std::sqrt(std::max(0.0, bestSpan2));
        for (const auto& v : verts) {
            const double d2 = dist2(cRit, v.pos);
            if (d2 > rRit * rRit) {
                const double d = std::sqrt(d2);
                const double newR = 0.5 * (rRit + d);
                const double shift = (d - rRit) / (2.0 * d);
                for (int k = 0; k < 3; ++k) cRit[k] += (static_cast<double>(v.pos[k]) - cRit[k]) * shift;
                rRit = newR;
            }
        }
        double rRit2 = 0.0;
        for (const auto& v : verts) rRit2 = std::max(rRit2, dist2(cRit, v.pos));

        const double* chosenC = (rRit2 < rBox2) ? cRit : cBox;
        for (int k = 0; k < 3; ++k) outCenter[k] = static_cast<float>(chosenC[k]);
        // Recompute radius strictly around the rounded float32 center and round UP.
        const double cf[3] = { outCenter[0], outCenter[1], outCenter[2] };
        double maxR2 = 0.0;
        for (const auto& v : verts) maxR2 = std::max(maxR2, dist2(cf, v.pos));
        const double exactR = std::sqrt(maxR2);
        float rf = static_cast<float>(exactR);
        if (static_cast<double>(rf) < exactR) {
            rf = std::nextafter(rf, std::numeric_limits<float>::infinity());
        }
        outRadius = rf;
    }

    struct Vec3d
    {
        double x = 0.0, y = 0.0, z = 0.0;
    };
    inline Vec3d operator+(Vec3d a, Vec3d b) noexcept { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
    inline Vec3d operator-(Vec3d a, Vec3d b) noexcept { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
    inline Vec3d operator*(Vec3d a, double s) noexcept { return { a.x * s, a.y * s, a.z * s }; }
    inline double Dot(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline Vec3d Cross(Vec3d a, Vec3d b) noexcept
    {
        return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
    }
    inline double Length(Vec3d a) noexcept { return std::sqrt(Dot(a, a)); }

    bool ValidateBvhAcyclic(const std::vector<SnanGpuBvhNode>& nodes, std::size_t groupCount, std::string* outError)
    {
        const std::size_t n = nodes.size();
        for (std::size_t i = 0; i < n; ++i) {
            const auto& node = nodes[i];
            if (!FiniteSphere(node.center, node.radius)) {
                SetError(outError, "BVH node has non-finite bounding sphere or negative radius.");
                return false;
            }
            if (std::isnan(node.error) || node.error < 0.0f) {
                SetError(outError, "BVH node has NaN or negative error.");
                return false;
            }
            if (node.groupIndex >= 0) {
                if (static_cast<std::size_t>(node.groupIndex) >= groupCount) {
                    SetError(outError, "BVH leaf groupIndex out of range.");
                    return false;
                }
            } else {
                if (static_cast<std::uint64_t>(node.childOffset) + node.childCount > n) {
                    SetError(outError, "BVH internal node child range out of bounds.");
                    return false;
                }
            }
        }
        // Enforce tree/forest invariant (at most one parent per node) so cycle/DAG validation is strictly O(N)
        // and immune to quadratic blowup from overlapping child ranges.
        std::vector<std::uint8_t> hasParent(n, 0u);
        for (std::size_t i = 0; i < n; ++i) {
            const auto& node = nodes[i];
            if (node.groupIndex >= 0) continue;
            for (std::uint32_t k = 0; k < node.childCount; ++k) {
                const std::size_t v = static_cast<std::size_t>(node.childOffset) + k;
                if (v == i) {
                    SetError(outError, "BVH node graph contains a self-loop.");
                    return false;
                }
                if (hasParent[v] != 0u) {
                    SetError(outError, "BVH node has multiple parents (overlapping child ranges).");
                    return false;
                }
                hasParent[v] = 1u;
            }
        }
        // Iterative 3-color DFS cycle check (0=unvisited, 1=visiting, 2=done).
        std::vector<std::uint8_t> color(n, 0u);
        std::vector<std::pair<std::size_t, std::uint32_t>> stack;
        for (std::size_t root = 0; root < n; ++root) {
            if (color[root] != 0u || nodes[root].groupIndex >= 0) continue;
            color[root] = 1u;
            stack.emplace_back(root, 0u);
            while (!stack.empty()) {
                auto& [u, childIdx] = stack.back();
                const auto& nu = nodes[u];
                if (childIdx >= nu.childCount) {
                    color[u] = 2u;
                    stack.pop_back();
                    continue;
                }
                const std::size_t v = static_cast<std::size_t>(nu.childOffset) + childIdx;
                ++childIdx;
                if (color[v] == 1u) {
                    SetError(outError, "BVH node graph contains a cycle.");
                    return false;
                }
                if (color[v] == 0u) {
                    if (nodes[v].groupIndex >= 0) {
                        color[v] = 2u;
                    } else {
                        color[v] = 1u;
                        stack.emplace_back(v, 0u);
                    }
                }
            }
        }
        return true;
    }

    bool ValidateCoreMetadata(const SnanV2FileHeader& hdr,
                              const SnanAsset& meta,
                              bool snbcOnlyCanonicalOffsets,
                              bool snbcWithoutRecomputedCones,
                              std::string* outError)
    {
        if (meta.submeshes.size() != hdr.submeshCount ||
            meta.materials.size() != hdr.materialCount ||
            meta.groups.size() != hdr.groupCount ||
            meta.clusters.size() != hdr.clusterCount ||
            meta.bvhNodes.size() != hdr.bvhNodeCount) {
            SetError(outError, "Core metadata section counts disagree with SnanV2FileHeader.");
            return false;
        }
        if (meta.submeshes.empty() && !meta.clusters.empty()) {
            SetError(outError, "Asset has clusters but zero submeshes.");
            return false;
        }
        for (const auto& s : meta.submeshes) {
            if (s.materialIndex >= meta.materials.size() && !meta.materials.empty()) {
                SetError(outError, "Submesh materialIndex out of range.");
                return false;
            }
            if (!FiniteAabb(s.aabbMin, s.aabbMax)) {
                SetError(outError, "Submesh has invalid AABB.");
                return false;
            }
            if (static_cast<std::uint64_t>(s.groupOffset) + s.groupCount > meta.groups.size() ||
                static_cast<std::uint64_t>(s.clusterOffset) + s.clusterCount > meta.clusters.size() ||
                static_cast<std::uint64_t>(s.bvhNodeOffset) + s.bvhNodeCount > meta.bvhNodes.size()) {
                SetError(outError, "Submesh ranges exceed asset arrays.");
                return false;
            }
        }
        for (const auto& m : meta.materials) {
            if (!std::isfinite(m.alphaThreshold) || m.alphaThreshold < 0.0f || m.alphaThreshold > 1.0f ||
                !std::isfinite(m.baseColor[0]) || !std::isfinite(m.baseColor[1]) ||
                !std::isfinite(m.baseColor[2]) || !std::isfinite(m.baseColor[3]) ||
                !std::isfinite(m.specularStrength) || !std::isfinite(m.glossiness) ||
                !std::isfinite(m.emissiveMultiple)) {
                SetError(outError, "Material has invalid or non-finite parameters.");
                return false;
            }
        }

        // Strict bijective group-cluster partition check (zero orphan or double-owned clusters).
        std::vector<std::uint8_t> clusterOwned(meta.clusters.size(), 0u);
        std::uint64_t sumGroupClusters = 0ull;
        for (std::size_t gi = 0; gi < meta.groups.size(); ++gi) {
            const auto& g = meta.groups[gi];
            if (!FiniteSphere(g.center, g.radius)) {
                SetError(outError, "Group has invalid bounding sphere.");
                return false;
            }
            if (std::isnan(g.error) || g.error < 0.0f) {
                SetError(outError, "Group has NaN or negative error.");
                return false;
            }
            if (static_cast<std::uint64_t>(g.clusterOffset) + g.clusterCount > meta.clusters.size()) {
                SetError(outError, "Group cluster range out of bounds.");
                return false;
            }
            sumGroupClusters += g.clusterCount;
            for (std::uint32_t k = 0; k < g.clusterCount; ++k) {
                const std::size_t ci = static_cast<std::size_t>(g.clusterOffset) + k;
                if (clusterOwned[ci] != 0u || meta.clusters[ci].parentGroup != gi) {
                    SetError(outError, "Group/cluster ownership partition mismatch or duplicate ownership.");
                    return false;
                }
                clusterOwned[ci] = 1u;
            }
        }
        if (sumGroupClusters != meta.clusters.size()) {
            SetError(outError, "Orphan clusters detected: sum of group clusterCounts != clusterCount.");
            return false;
        }
        for (std::uint8_t owned : clusterOwned) {
            if (owned == 0u) {
                SetError(outError, "Orphan cluster not covered by its parentGroup.");
                return false;
            }
        }

        std::uint64_t sumVerts = 0ull;
        std::uint64_t sumTris = 0ull;
        for (std::size_t ci = 0; ci < meta.clusters.size(); ++ci) {
            const auto& c = meta.clusters[ci];
            const std::uint16_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint16_t tc = UnpackClusterTriangleCount(c.packedCounts);
            if (vc == 0u || vc > kMaxClusterVertices || tc == 0u || tc > kMaxClusterTriangles) {
                SetError(outError, "Cluster vertexCount or triangleCount out of valid bounds.");
                return false;
            }
            if (!FiniteSphere(c.center, c.radius) || !FiniteAabb(c.aabbMin, c.aabbMax) || !FiniteFloat3(c.coneApex)) {
                SetError(outError, "Cluster has invalid sphere, AABB, or coneApex.");
                return false;
            }
            const std::uint16_t matIdx = UnpackClusterMaterial(c.packedMeta);
            if (!meta.materials.empty() && matIdx >= meta.materials.size()) {
                SetError(outError, "Cluster materialIndex out of range.");
                return false;
            }
            if (c.parentGroup >= meta.groups.size()) {
                SetError(outError, "Cluster parentGroup out of bounds.");
                return false;
            }
            if (c.refinedGroup >= 0) {
                if (static_cast<std::size_t>(c.refinedGroup) >= meta.groups.size()) {
                    SetError(outError, "Cluster refinedGroup out of bounds.");
                    return false;
                }
                if (meta.groups[c.parentGroup].error < meta.groups[static_cast<std::size_t>(c.refinedGroup)].error) {
                    SetError(outError, "Non-monotonic DAG error in .snan v2 cluster.");
                    return false;
                }
            }
            if (snbcWithoutRecomputedCones) {
                const auto cutoffS8 = static_cast<std::int8_t>((c.packedCone >> 24u) & 0xFFu);
                if (cutoffS8 != 127) {
                    SetError(outError, "SNBC asset without RecomputedSnappedCones flag must set cutoffS8 == 127.");
                    return false;
                }
            }
            if (snbcOnlyCanonicalOffsets) {
                if (c.vertexOffset != sumVerts || c.triangleOffset != sumTris) {
                    SetError(outError, "SNBC-only cluster vertexOffset/triangleOffset violates canonical prefix sum.");
                    return false;
                }
            }
            sumVerts += vc;
            sumTris += tc;
        }
        if (sumVerts != hdr.decodedVertexCount || sumTris != hdr.decodedTriangleCount) {
            SetError(outError, "Header decodedVertexCount/decodedTriangleCount mismatches cluster totals.");
            return false;
        }
        return ValidateBvhAcyclic(meta.bvhNodes, meta.groups.size(), outError);
    }

    template <typename T>
    void AppendBytes(std::vector<std::uint8_t>& dst, const T& obj)
    {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&obj);
        dst.insert(dst.end(), p, p + sizeof(T));
    }

    template <typename T>
    void AppendVecBytes(std::vector<std::uint8_t>& dst, const std::vector<T>& v)
    {
        if (v.empty()) return;
        const auto* p = reinterpret_cast<const std::uint8_t*>(v.data());
        dst.insert(dst.end(), p, p + v.size() * sizeof(T));
    }

    void AppendZeroPad16(std::vector<std::uint8_t>& dst)
    {
        const std::size_t rem = dst.size() & 15u;
        if (rem != 0u) {
            dst.insert(dst.end(), 16u - rem, 0u);
        }
    }

    bool ExtractString(std::string_view strTable, std::uint32_t off, std::uint32_t len,
                       std::uint64_t& totalExtractedBytes, std::string& out)
    {
        if (static_cast<std::uint64_t>(off) > strTable.size() ||
            static_cast<std::uint64_t>(len) > strTable.size() - off ||
            static_cast<std::uint64_t>(len) > kSnanV2MaxTotalExtractedStringBytes - totalExtractedBytes) {
            return false;
        }
        totalExtractedBytes += len;
        out.assign(strTable.data() + off, len);
        return true;
    }

    // Verifies that (pinnedGroups, pinnedClusters) is realizable by ComputeSnanV2PinnedGroups for some threshold T >= 0
    // when SNBC (which stores pinnedKeptError explicitly) is absent.
    bool ValidateRealizablePinnedCounts(const SnanAsset& meta,
                                        std::uint32_t pinnedGroups,
                                        std::uint32_t pinnedClusters)
    {
        if (meta.groups.empty()) {
            return pinnedGroups == 0u && pinnedClusters == 0u;
        }
        std::vector<std::uint8_t> hasParent(meta.groups.size(), 0u);
        for (const auto& c : meta.clusters) {
            if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < hasParent.size()) {
                hasParent[static_cast<std::size_t>(c.refinedGroup)] = 1u;
            }
        }
        std::uint32_t gCount = 0u;
        std::uint32_t cCount = 0u;
        std::vector<std::size_t> nonRoot;
        nonRoot.reserve(meta.groups.size());
        for (std::size_t gi = 0; gi < meta.groups.size(); ++gi) {
            if (!hasParent[gi]) {
                ++gCount;
                cCount += meta.groups[gi].clusterCount;
            } else {
                nonRoot.push_back(gi);
            }
        }
        if (pinnedGroups == gCount && pinnedClusters == cCount) {
            return true; // Root-only (e.g. T = FLT_MAX or >= max non-root error)
        }
        std::sort(nonRoot.begin(), nonRoot.end(), [&](std::size_t a, std::size_t b) {
            return meta.groups[a].error > meta.groups[b].error;
        });
        std::size_t idx = 0;
        while (idx < nonRoot.size()) {
            const float errVal = meta.groups[nonRoot[idx]].error;
            if (errVal <= 0.0f) {
                break; // Since T >= 0, strict error > T can never pin error == 0.
            }
            while (idx < nonRoot.size() && meta.groups[nonRoot[idx]].error == errVal) {
                ++gCount;
                cCount += meta.groups[nonRoot[idx]].clusterCount;
                ++idx;
            }
            if (pinnedGroups == gCount && pinnedClusters == cCount) {
                return true;
            }
        }
        return false;
    }

    bool ValidateBoneParentAcyclic(const std::vector<SnanV2BoneRecord>& bones, std::string* outError)
    {
        const std::size_t n = bones.size();
        std::vector<std::uint8_t> state(n, 0u); // 0=unvisited, 1=visiting, 2=done
        for (std::size_t i = 0; i < n; ++i) {
            if (state[i] == 2u) continue;
            std::size_t cur = i;
            std::vector<std::size_t> chain;
            while (true) {
                if (state[cur] == 1u) {
                    SetError(outError, "SKIN section bone parent hierarchy contains a cycle.");
                    return false;
                }
                if (state[cur] == 2u) break;
                state[cur] = 1u;
                chain.push_back(cur);
                const std::int32_t parent = bones[cur].parentBoneIndex;
                if (parent == -1) break;
                if (parent < -1 || static_cast<std::size_t>(parent) >= n) {
                    SetError(outError, "SKIN section bone parentBoneIndex out of range.");
                    return false;
                }
                cur = static_cast<std::size_t>(parent);
            }
            for (std::size_t b : chain) state[b] = 2u;
        }
        return true;
    }

    bool ParseAndValidateHeaderAndDir(std::span<const std::uint8_t> bytes,
                                      SnanV2FileHeader& hdr,
                                      std::vector<SnanV2SectionEntry>& dir,
                                      std::string* outError)
    {
        if (bytes.size() < kSnanV2HeaderSize) {
            SetError(outError, "Truncated .snan v2 header.");
            return false;
        }
        std::memcpy(&hdr, bytes.data(), sizeof(hdr));
        if (hdr.magic != kSnanMagic) {
            SetError(outError, "Invalid .snan v2 magic.");
            return false;
        }
        if (hdr.version != kSnanV2Version) {
            SetError(outError, "Unsupported .snan version (expected 2).");
            return false;
        }
        if (hdr.headerSize != kSnanV2HeaderSize || hdr.sectionDirOffset != kSnanV2HeaderSize) {
            SetError(outError, "Invalid .snan v2 headerSize or sectionDirOffset.");
            return false;
        }
        if (hdr.reserved0 != 0u || (hdr.containerFlags & ~kSnanV2FlagKnownMask) != 0u) {
            SetError(outError, "Non-zero reserved bits in .snan v2 header.");
            return false;
        }
        if (hdr.totalFileBytes != bytes.size()) {
            SetError(outError, "Header totalFileBytes disagrees with actual buffer size.");
            return false;
        }
        if (hdr.sectionCount == 0u || hdr.sectionCount > kSnanV2MaxSections) {
            SetError(outError, "Invalid .snan v2 sectionCount.");
            return false;
        }
        if (hdr.submeshCount > kSnanV2MaxSubmeshes ||
            hdr.materialCount > kSnanV2MaxMaterials ||
            hdr.groupCount > kSnanV2MaxGroups ||
            hdr.clusterCount > kSnanV2MaxClusters ||
            hdr.bvhNodeCount > kSnanV2MaxBvhNodes ||
            hdr.pinnedRootGroupCount > hdr.groupCount ||
            hdr.pinnedRootClusterCount > hdr.clusterCount) {
            SetError(outError, "Header counts exceed .snan v2 safety limits.");
            return false;
        }
        if (!FiniteAabb(hdr.aabbMin, hdr.aabbMax) || !FiniteSphere(hdr.boundingSphere, hdr.boundingSphere[3])) {
            SetError(outError, "Header bounds are non-finite or inverted.");
            return false;
        }
        const bool snappedFlag = (hdr.containerFlags & kSnanV2FlagSnappedPositions) != 0u;
        const bool conesFlag = (hdr.containerFlags & kSnanV2FlagRecomputedSnappedCones) != 0u;
        if (conesFlag && !snappedFlag) {
            SetError(outError, "RecomputedSnappedCones flag requires SnappedPositions flag.");
            return false;
        }
        if (snappedFlag) {
            if (hdr.posExp < kBitstreamMinPosExp || hdr.posExp > kBitstreamMaxPosExp) {
                SetError(outError, "Header posExp out of [-24, +24].");
                return false;
            }
        } else if (hdr.posExp != 0) {
            SetError(outError, "Header posExp must be 0 when SnappedPositions flag is clear.");
            return false;
        }
        if (hdr.snbcProfile != kSnanV2ProfileHighPrecision &&
            hdr.snbcProfile != kSnanV2ProfileBalanced &&
            hdr.snbcProfile != kSnanV2ProfileNone) {
            SetError(outError, "Invalid snbcProfile in .snan v2 header.");
            return false;
        }

        const std::uint64_t dirBytes = static_cast<std::uint64_t>(hdr.sectionCount) * sizeof(SnanV2SectionEntry);
        std::uint64_t dirEnd = 0ull;
        if (!CheckedAdd(hdr.sectionDirOffset, dirBytes, bytes.size(), dirEnd)) {
            SetError(outError, "Truncated .snan v2 section directory.");
            return false;
        }
        dir.resize(hdr.sectionCount);
        std::memcpy(dir.data(), bytes.data() + hdr.sectionDirOffset, static_cast<std::size_t>(dirBytes));

        std::unordered_set<std::uint32_t> seenFourCC;
        std::uint64_t expectedOffset = AlignUp16(dirEnd);
        if (!IsZeroSlice(bytes, dirEnd, expectedOffset - dirEnd)) {
            SetError(outError, "Non-zero padding after section directory.");
            return false;
        }

        for (std::size_t i = 0; i < dir.size(); ++i) {
            const auto& e = dir[i];
            if (!seenFourCC.insert(e.fourCC).second) {
                SetError(outError, "Duplicate section FourCC in .snan v2 directory.");
                return false;
            }
            if ((e.flags & ~static_cast<std::uint16_t>(kSnanV2SectionRequired)) != 0u) {
                SetError(outError, "Unknown reserved flag bits in .snan v2 section directory entry.");
                return false;
            }
            if ((e.byteOffset & 15ull) != 0ull || e.byteOffset != expectedOffset) {
                SetError(outError, "Section byteOffset violates strict 16-byte contiguous layout.");
                return false;
            }
            std::uint64_t secEnd = 0ull;
            if (!CheckedAdd(e.byteOffset, e.byteSize, bytes.size(), secEnd)) {
                SetError(outError, "Section byte range exceeds file size.");
                return false;
            }
            const std::uint64_t nextAligned = AlignUp16(secEnd);
            if (nextAligned > bytes.size() || !IsZeroSlice(bytes, secEnd, nextAligned - secEnd)) {
                SetError(outError, "Non-zero or out-of-bounds alignment padding after .snan v2 section.");
                return false;
            }
            expectedOffset = nextAligned;

            const bool recognized =
                e.fourCC == kFourCC_SUBM || e.fourCC == kFourCC_MATL || e.fourCC == kFourCC_STRT ||
                e.fourCC == kFourCC_GRPS || e.fourCC == kFourCC_CLST || e.fourCC == kFourCC_BVHN ||
                e.fourCC == kFourCC_SNBC || e.fourCC == kFourCC_RAWG || e.fourCC == kFourCC_VOXL ||
                e.fourCC == kFourCC_TESS || e.fourCC == kFourCC_PART || e.fourCC == kFourCC_SKIN;
            if (!recognized) {
                if ((e.flags & kSnanV2SectionRequired) != 0u) {
                    SetError(outError, "Unrecognized required section FourCC in .snan v2 file.");
                    return false;
                }
            } else if (e.version != 1u) {
                SetError(outError, "Unsupported section schema version in .snan v2 file.");
                return false;
            }
        }
        if (expectedOffset != bytes.size()) {
            SetError(outError, "Trailing bytes past final aligned .snan v2 section.");
            return false;
        }
        return true;
    }

    bool ValidateOptionalSectionPayload(std::uint32_t fourCC,
                                        const SnanV2SectionEntry& sec,
                                        std::span<const std::uint8_t> secBytes,
                                        const SnanV2FileHeader& hdr,
                                        const SnanAsset& meta,
                                        std::string_view strTable,
                                        std::uint64_t& totalExtractedStrings,
                                        SnanV2Extensions* outExt,
                                        std::string* outError)
    {
        if (secBytes.size() != sec.byteSize) {
            SetError(outError, "Optional section buffer size mismatch.");
            return false;
        }
        const auto* p = secBytes.data();

        // VOXL
        if (fourCC == kFourCC_VOXL) {
            if (sec.itemStride != 0u || sec.byteSize < sizeof(SnanV2VoxelHeader)) {
                SetError(outError, "Invalid VOXL section header size/stride.");
                return false;
            }
            SnanV2VoxelHeader vh{};
            std::memcpy(&vh, p, sizeof(vh));
            if (vh.version != 1u || vh.flags != 0u || sec.itemCount != vh.nodeCount) {
                SetError(outError, "Invalid VOXL header fields.");
                return false;
            }
            std::uint64_t nodeBytes = 0, cellBytes = 0, total = 0;
            if (!CheckedMul(vh.nodeCount, sizeof(SnanV2VoxelNodeGpu), sec.byteSize, nodeBytes) ||
                !CheckedMul(vh.cellPayloadCount, sizeof(SnanV2VoxelCellGpu), sec.byteSize, cellBytes) ||
                !CheckedAdd(sizeof(SnanV2VoxelHeader), nodeBytes, sec.byteSize, total) ||
                !CheckedAdd(total, cellBytes, sec.byteSize, total) ||
                total != sec.byteSize) {
                SetError(outError, "VOXL section byteSize mismatch.");
                return false;
            }
            SnanV2VoxelSection vox;
            vox.nodes.resize(vh.nodeCount);
            vox.cells.resize(vh.cellPayloadCount);
            if (nodeBytes) std::memcpy(vox.nodes.data(), p + sizeof(vh), static_cast<std::size_t>(nodeBytes));
            if (cellBytes) std::memcpy(vox.cells.data(), p + sizeof(vh) + nodeBytes, static_cast<std::size_t>(cellBytes));
            for (const auto& n : vox.nodes) {
                if ((n.nodeFlags & ~3u) != 0u || n.groupIndex >= meta.groups.size() ||
                    (!meta.materials.empty() && n.materialIndex >= meta.materials.size()) ||
                    !FiniteAabb(n.aabbMin, n.aabbMax) || !std::isfinite(n.opacityScale) || n.opacityScale < 0.0f) {
                    SetError(outError, "VOXL node has invalid fields.");
                    return false;
                }
                const bool hasPayloadFlag = (n.nodeFlags & 2u) != 0u;
                if (hasPayloadFlag != (n.payloadCount != 0u)) {
                    SetError(outError, "VOXL node payload flag disagrees with payloadCount.");
                    return false;
                }
                if (n.payloadCount != 0u && n.payloadCount != static_cast<std::uint32_t>(std::popcount(n.occupancyMask))) {
                    SetError(outError, "VOXL node payloadCount != popcount(occupancyMask).");
                    return false;
                }
                if (n.payloadOffset > vh.cellPayloadCount || n.payloadCount > vh.cellPayloadCount - n.payloadOffset) {
                    SetError(outError, "VOXL node cell payload span out of bounds.");
                    return false;
                }
            }
            if (outExt) outExt->voxel = std::move(vox);
            return true;
        }

        // TESS
        if (fourCC == kFourCC_TESS) {
            if (sec.itemStride != 0u || sec.byteSize < sizeof(SnanV2TessHeader)) {
                SetError(outError, "Invalid TESS section header size/stride.");
                return false;
            }
            SnanV2TessHeader th{};
            std::memcpy(&th, p, sizeof(th));
            if (th.version != 1u || th.flags != 0u || th.reserved[0] != 0u || th.reserved[1] != 0u || th.reserved[2] != 0u ||
                th.clusterCount != hdr.clusterCount || sec.itemCount != th.clusterCount) {
                SetError(outError, "Invalid TESS header fields.");
                return false;
            }
            std::uint64_t hmBytes = 0, clBytes = 0, ewBytes = 0, off1 = 0, off2 = 0, total = 0;
            if (!CheckedMul(th.heightmapCount, sizeof(SnanV2HeightmapRef), sec.byteSize, hmBytes) ||
                !CheckedMul(th.clusterCount, sizeof(SnanV2ClusterTessGpu), sec.byteSize, clBytes) ||
                !CheckedMul(th.edgeFlagWordCount, sizeof(std::uint32_t), sec.byteSize, ewBytes) ||
                !CheckedAdd(sizeof(SnanV2TessHeader), hmBytes, sec.byteSize, off1) ||
                !CheckedAdd(off1, clBytes, sec.byteSize, off2) ||
                !CheckedAdd(off2, ewBytes, sec.byteSize, total) ||
                total != sec.byteSize) {
                SetError(outError, "TESS section byteSize mismatch.");
                return false;
            }
            std::vector<SnanV2HeightmapRef> refs(th.heightmapCount);
            if (hmBytes) std::memcpy(refs.data(), p + sizeof(th), static_cast<std::size_t>(hmBytes));
            SnanV2TessSection tess;
            tess.heightmaps.reserve(th.heightmapCount);
            for (const auto& r : refs) {
                if ((r.flags & ~1u) != 0u || !std::isfinite(r.displacementScale) || !std::isfinite(r.displacementBias) ||
                    (!meta.materials.empty() && r.materialIndex >= meta.materials.size())) {
                    SetError(outError, "TESS heightmap ref has invalid fields.");
                    return false;
                }
                SnanV2HeightmapEntry he{};
                if (!ExtractString(strTable, r.pathStringOffset, r.pathStringLength, totalExtractedStrings, he.path)) {
                    SetError(outError, "TESS heightmap path slice outside STRT or string budget exceeded.");
                    return false;
                }
                he.displacementScale = r.displacementScale;
                he.displacementBias = r.displacementBias;
                he.materialIndex = r.materialIndex;
                he.texWidth = r.texWidth;
                he.texHeight = r.texHeight;
                he.flags = r.flags;
                tess.heightmaps.push_back(std::move(he));
            }
            tess.clusters.resize(th.clusterCount);
            if (clBytes) std::memcpy(tess.clusters.data(), p + off1, static_cast<std::size_t>(clBytes));
            tess.edgeFlagWords.resize(th.edgeFlagWordCount);
            if (ewBytes) std::memcpy(tess.edgeFlagWords.data(), p + off2, static_cast<std::size_t>(ewBytes));
            for (std::size_t ci = 0; ci < tess.clusters.size(); ++ci) {
                const auto& ct = tess.clusters[ci];
                if (!std::isfinite(ct.worldPerUv) || ct.worldPerUv < 0.0f ||
                    !std::isfinite(ct.maxDisplacement) || ct.maxDisplacement < 0.0f ||
                    (ct.clusterTessFlags & ~3u) != 0u ||
                    (ct.heightmapIndex != 0xFFFFu && ct.heightmapIndex >= th.heightmapCount)) {
                    SetError(outError, "TESS cluster entry has invalid fields.");
                    return false;
                }
                const std::uint32_t tc = UnpackClusterTriangleCount(meta.clusters[ci].packedCounts);
                const std::uint32_t reqWords = (tc * 6u + 31u) / 32u;
                if (ct.edgeFlagWordOffset > th.edgeFlagWordCount || reqWords > th.edgeFlagWordCount - ct.edgeFlagWordOffset) {
                    SetError(outError, "TESS cluster edgeFlagWordOffset out of bounds.");
                    return false;
                }
            }
            if (outExt) outExt->tess = std::move(tess);
            return true;
        }

        // PART
        if (fourCC == kFourCC_PART) {
            if (sec.itemStride != 0u || sec.byteSize < sizeof(SnanV2PartHeader)) {
                SetError(outError, "Invalid PART section header size/stride.");
                return false;
            }
            SnanV2PartHeader ph{};
            std::memcpy(&ph, p, sizeof(ph));
            if (ph.version != 1u || ph.flags != 0u || ph.partCount > 65534u || ph.mappingMode > 1u ||
                sec.itemCount != ph.partCount) {
                SetError(outError, "Invalid PART header fields.");
                return false;
            }
            const std::uint64_t mapCount = ph.mappingMode == 0u ? hdr.clusterCount : hdr.groupCount;
            const std::uint64_t pairWords = (mapCount + 1ull) / 2ull;
            std::uint64_t partBytes = 0, idxBytes = 0, off1 = 0, total = 0;
            if (!CheckedMul(ph.partCount, sizeof(SnanV2PartRecordGpu), sec.byteSize, partBytes) ||
                !CheckedMul(pairWords, sizeof(std::uint32_t), sec.byteSize, idxBytes) ||
                !CheckedAdd(sizeof(SnanV2PartHeader), partBytes, sec.byteSize, off1) ||
                !CheckedAdd(off1, idxBytes, sec.byteSize, total) ||
                total != sec.byteSize) {
                SetError(outError, "PART section byteSize mismatch.");
                return false;
            }
            SnanV2PartSection part;
            part.mappingMode = ph.mappingMode;
            part.parts.resize(ph.partCount);
            if (partBytes) std::memcpy(part.parts.data(), p + sizeof(ph), static_cast<std::size_t>(partBytes));
            for (const auto& pr : part.parts) {
                for (float v : pr.restTransform3x4) {
                    if (!std::isfinite(v)) {
                        SetError(outError, "PART restTransform3x4 has non-finite entry.");
                        return false;
                    }
                }
                if (!FiniteSphere(pr.boundSphere, pr.boundSphere[3])) {
                    SetError(outError, "PART boundSphere is invalid.");
                    return false;
                }
            }
            std::vector<std::uint32_t> pairs(static_cast<std::size_t>(pairWords));
            if (idxBytes) std::memcpy(pairs.data(), p + off1, static_cast<std::size_t>(idxBytes));
            part.partIndices.resize(static_cast<std::size_t>(mapCount));
            for (std::uint64_t i = 0; i < mapCount; ++i) {
                const std::uint32_t w = pairs[static_cast<std::size_t>(i >> 1u)];
                const auto idx = static_cast<std::uint16_t>((i & 1u) == 0u ? (w & 0xFFFFu) : (w >> 16u));
                if (idx != 0xFFFFu && idx >= ph.partCount) {
                    SetError(outError, "PART index exceeds partCount.");
                    return false;
                }
                part.partIndices[static_cast<std::size_t>(i)] = idx;
            }
            if ((mapCount & 1u) != 0u && !pairs.empty() && (pairs.back() >> 16u) != 0xFFFFu) {
                SetError(outError, "PART trailing high-16 pad must be 0xFFFF.");
                return false;
            }
            if (outExt) outExt->part = std::move(part);
            return true;
        }

        // SKIN
        if (fourCC == kFourCC_SKIN) {
            if (sec.itemStride != 0u || sec.byteSize < sizeof(SnanV2SkinHeader)) {
                SetError(outError, "Invalid SKIN section header size/stride.");
                return false;
            }
            SnanV2SkinHeader sh{};
            std::memcpy(&sh, p, sizeof(sh));
            if (sh.version != 1u || (sh.flags & ~1u) != 0u || sh.boneCount > 65534u ||
                (sh.maxInfluencesPerVertex != 1u && sh.maxInfluencesPerVertex != 2u && sh.maxInfluencesPerVertex != 4u) ||
                sh.clusterCount != hdr.clusterCount || sec.itemCount != sh.clusterCount) {
                SetError(outError, "Invalid SKIN header fields.");
                return false;
            }
            const bool hasRemap = (sh.flags & 1u) != 0u;
            if (hasRemap != (sh.sourceRemapCount != 0u)) {
                SetError(outError, "SKIN hasSourceVertexRemap flag disagrees with sourceRemapCount.");
                return false;
            }
            if (sh.sourceRemapCount != 0u && sh.sourceRemapCount != hdr.decodedVertexCount) {
                SetError(outError, "SKIN sourceRemapCount must equal 0 or decodedVertexCount.");
                return false;
            }
            std::uint64_t boneBytes = 0, clBytes = 0, infBytes = 0, rmBytes = 0, off1 = 0, off2 = 0, off3 = 0, total = 0;
            if (!CheckedMul(sh.boneCount, sizeof(SnanV2BoneRecord), sec.byteSize, boneBytes) ||
                !CheckedMul(sh.clusterCount, sizeof(SnanV2ClusterSkinGpu), sec.byteSize, clBytes) ||
                !CheckedMul(sh.influenceWordCount, sizeof(std::uint32_t), sec.byteSize, infBytes) ||
                !CheckedMul(sh.sourceRemapCount, sizeof(std::uint32_t), sec.byteSize, rmBytes) ||
                !CheckedAdd(sizeof(SnanV2SkinHeader), boneBytes, sec.byteSize, off1) ||
                !CheckedAdd(off1, clBytes, sec.byteSize, off2) ||
                !CheckedAdd(off2, infBytes, sec.byteSize, off3) ||
                !CheckedAdd(off3, rmBytes, sec.byteSize, total) ||
                total != sec.byteSize) {
                SetError(outError, "SKIN section byteSize mismatch.");
                return false;
            }
            std::vector<SnanV2BoneRecord> diskBones(sh.boneCount);
            if (boneBytes) std::memcpy(diskBones.data(), p + sizeof(sh), static_cast<std::size_t>(boneBytes));
            if (!ValidateBoneParentAcyclic(diskBones, outError)) return false;

            SnanV2SkinSection skin;
            skin.sourceNifVertexCount = sh.sourceNifVertexCount;
            skin.maxInfluencesPerVertex = sh.maxInfluencesPerVertex;
            skin.bones.reserve(sh.boneCount);
            for (const auto& db : diskBones) {
                if (db.reserved != 0u || !FiniteSphere(db.boneBoundSphere, db.boneBoundSphere[3])) {
                    SetError(outError, "SKIN bone record has invalid reserved field or sphere.");
                    return false;
                }
                for (float v : db.invBindMatrix3x4) {
                    if (!std::isfinite(v)) {
                        SetError(outError, "SKIN bone invBindMatrix3x4 has non-finite entry.");
                        return false;
                    }
                }
                SnanV2BoneEntry be{};
                if (!ExtractString(strTable, db.nameStringOffset, db.nameStringLength, totalExtractedStrings, be.name)) {
                    SetError(outError, "SKIN bone name slice outside STRT or string budget exceeded.");
                    return false;
                }
                be.parentBoneIndex = db.parentBoneIndex;
                std::memcpy(be.invBindMatrix3x4, db.invBindMatrix3x4, sizeof(be.invBindMatrix3x4));
                std::memcpy(be.boneBoundSphere, db.boneBoundSphere, sizeof(be.boneBoundSphere));
                skin.bones.push_back(std::move(be));
            }
            skin.clusters.resize(sh.clusterCount);
            if (clBytes) std::memcpy(skin.clusters.data(), p + off1, static_cast<std::size_t>(clBytes));
            skin.influenceWords.resize(sh.influenceWordCount);
            if (infBytes) std::memcpy(skin.influenceWords.data(), p + off2, static_cast<std::size_t>(infBytes));
            skin.sourceRemap.resize(sh.sourceRemapCount);
            if (rmBytes) std::memcpy(skin.sourceRemap.data(), p + off3, static_cast<std::size_t>(rmBytes));

            for (std::uint32_t rv : skin.sourceRemap) {
                if (rv >= sh.sourceNifVertexCount) {
                    SetError(outError, "SKIN sourceRemap index exceeds sourceNifVertexCount.");
                    return false;
                }
            }
            for (std::size_t ci = 0; ci < skin.clusters.size(); ++ci) {
                const auto& cs = skin.clusters[ci];
                const std::uint32_t vc = UnpackClusterVertexCount(meta.clusters[ci].packedCounts);
                if (cs.flags != 0u) {
                    SetError(outError, "SKIN cluster entry has non-zero reserved flags.");
                    return false;
                }
                if (cs.influenceMode != 0u && cs.influenceMode != 1u && cs.influenceMode != 2u && cs.influenceMode != 4u) {
                    SetError(outError, "SKIN cluster influenceMode invalid.");
                    return false;
                }
                if (cs.influenceMode > sh.maxInfluencesPerVertex) {
                    SetError(outError, "SKIN cluster influenceMode exceeds maxInfluencesPerVertex.");
                    return false;
                }
                if (cs.influenceMode == 0u) {
                    if (cs.influenceWordOffset != 0xFFFFFFFFu ||
                        (cs.rigidBoneIndex != 0xFFFFu && cs.rigidBoneIndex >= sh.boneCount)) {
                        SetError(outError, "SKIN rigid cluster has invalid offset or rigidBoneIndex.");
                        return false;
                    }
                } else {
                    const std::uint32_t wordsPerVert = cs.influenceMode == 1u ? 1u : (cs.influenceMode == 2u ? 2u : 3u);
                    const std::uint64_t needWords = static_cast<std::uint64_t>(vc) * wordsPerVert;
                    if (cs.influenceWordOffset > sh.influenceWordCount || needWords > sh.influenceWordCount - cs.influenceWordOffset) {
                        SetError(outError, "SKIN cluster influence word range out of bounds.");
                        return false;
                    }
                    for (std::uint32_t v = 0; v < vc; ++v) {
                        const std::size_t base = static_cast<std::size_t>(cs.influenceWordOffset) + static_cast<std::size_t>(v) * wordsPerVert;
                        if (cs.influenceMode == 1u) {
                            const std::uint32_t w0 = skin.influenceWords[base];
                            if ((w0 >> 16u) != 0u || (w0 & 0xFFFFu) >= sh.boneCount) {
                                SetError(outError, "SKIN 1-bone influence entry invalid.");
                                return false;
                            }
                        } else if (cs.influenceMode == 2u) {
                            const std::uint32_t w0 = skin.influenceWords[base];
                            const std::uint32_t w1 = skin.influenceWords[base + 1u];
                            const std::uint32_t b0 = w0 & 0xFFFFu, b1 = w0 >> 16u;
                            const std::uint32_t wt0 = w1 & 0xFFu, wt1 = (w1 >> 8u) & 0xFFu;
                            if (b0 >= sh.boneCount || b1 >= sh.boneCount || (w1 >> 16u) != 0u || wt0 + wt1 != 255u) {
                                SetError(outError, "SKIN 2-bone influence entry invalid.");
                                return false;
                            }
                        } else {
                            const std::uint32_t w0 = skin.influenceWords[base];
                            const std::uint32_t w1 = skin.influenceWords[base + 1u];
                            const std::uint32_t w2 = skin.influenceWords[base + 2u];
                            const std::uint32_t b0 = w0 & 0xFFFFu, b1 = w0 >> 16u;
                            const std::uint32_t b2 = w1 & 0xFFFFu, b3 = w1 >> 16u;
                            const std::uint32_t sum = (w2 & 0xFFu) + ((w2 >> 8u) & 0xFFu) + ((w2 >> 16u) & 0xFFu) + (w2 >> 24u);
                            if (b0 >= sh.boneCount || b1 >= sh.boneCount || b2 >= sh.boneCount || b3 >= sh.boneCount || sum != 255u) {
                                SetError(outError, "SKIN 4-bone influence entry invalid.");
                                return false;
                            }
                        }
                    }
                }
                if (hasRemap) {
                    if (cs.sourceRemapOffset > sh.sourceRemapCount || vc > sh.sourceRemapCount - cs.sourceRemapOffset) {
                        SetError(outError, "SKIN cluster sourceRemapOffset out of bounds.");
                        return false;
                    }
                } else if (cs.sourceRemapOffset != 0xFFFFFFFFu) {
                    SetError(outError, "SKIN cluster sourceRemapOffset must be 0xFFFFFFFF when remap absent.");
                    return false;
                }
            }
            if (outExt) outExt->skin = std::move(skin);
            return true;
        }
        return true;
    }

    bool ParseOptionalSections(const SnanV2FileHeader& hdr,
                               const SnanAsset& meta,
                               std::string_view strTable,
                               std::span<const std::uint8_t> bytes,
                               const std::vector<SnanV2SectionEntry>& dir,
                               std::uint64_t& totalExtractedStrings,
                               SnanV2Extensions* outExt,
                               std::string* outError)
    {
        for (const auto& e : dir) {
            if (e.fourCC == kFourCC_VOXL || e.fourCC == kFourCC_TESS ||
                e.fourCC == kFourCC_PART || e.fourCC == kFourCC_SKIN) {
                const auto secBytes = bytes.subspan(static_cast<std::size_t>(e.byteOffset),
                                                    static_cast<std::size_t>(e.byteSize));
                if (!ValidateOptionalSectionPayload(e.fourCC, e, secBytes, hdr, meta, strTable,
                                                    totalExtractedStrings, outExt, outError)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool ParseCoreAndValidate(std::span<const std::uint8_t> bytes,
                              SnanV2EncodedAsset* outV2,
                              SnanV2FileHeader* outHeader,
                              std::string* outError)
    {
        SnanV2FileHeader hdr{};
        std::vector<SnanV2SectionEntry> dir;
        if (!ParseAndValidateHeaderAndDir(bytes, hdr, dir, outError)) {
            return false;
        }
        auto findSec = [&](std::uint32_t cc) -> const SnanV2SectionEntry* {
            for (const auto& e : dir) if (e.fourCC == cc) return &e;
            return nullptr;
        };

        const auto* submSec = findSec(kFourCC_SUBM);
        const auto* matlSec = findSec(kFourCC_MATL);
        const auto* strtSec = findSec(kFourCC_STRT);
        const auto* grpsSec = findSec(kFourCC_GRPS);
        const auto* clstSec = findSec(kFourCC_CLST);
        const auto* bvhnSec = findSec(kFourCC_BVHN);
        const auto* snbcSec = findSec(kFourCC_SNBC);
        const auto* rawgSec = findSec(kFourCC_RAWG);

        if (!submSec || !matlSec || !strtSec || !grpsSec || !clstSec || !bvhnSec) {
            SetError(outError, "Missing one or more required core .snan v2 sections.");
            return false;
        }
        if (hdr.clusterCount > 0u && !snbcSec && !rawgSec) {
            SetError(outError, "Non-empty .snan v2 asset has neither SNBC nor RAWG geometry section.");
            return false;
        }

        bool hasOptional = false;
        for (const auto& e : dir) {
            if (e.fourCC != kFourCC_SUBM && e.fourCC != kFourCC_MATL && e.fourCC != kFourCC_STRT &&
                e.fourCC != kFourCC_GRPS && e.fourCC != kFourCC_CLST && e.fourCC != kFourCC_BVHN &&
                e.fourCC != kFourCC_SNBC) {
                hasOptional = true;
                break;
            }
        }
        const bool optFlag = (hdr.containerFlags & kSnanV2FlagHasOptionalSections) != 0u;
        if (optFlag != hasOptional) {
            SetError(outError, "Header HasOptionalSections flag disagrees with directory contents.");
            return false;
        }
        if (snbcSec) {
            if ((hdr.containerFlags & kSnanV2FlagSnappedPositions) == 0u || hdr.snbcProfile == kSnanV2ProfileNone) {
                SetError(outError, "SNBC section requires SnappedPositions flag and valid snbcProfile.");
                return false;
            }
        } else if (hdr.snbcProfile != kSnanV2ProfileNone) {
            SetError(outError, "snbcProfile must be 0xFF when SNBC section is absent.");
            return false;
        }

        auto checkFixed = [&](const SnanV2SectionEntry* sec, std::uint32_t expectedCount, std::uint32_t stride, const char* name) -> bool {
            std::uint64_t expectedBytes = 0ull;
            if (sec->itemCount != expectedCount || sec->itemStride != stride ||
                !CheckedMul(expectedCount, stride, bytes.size(), expectedBytes) ||
                sec->byteSize != expectedBytes) {
                SetError(outError, std::string("Core section ") + name + " count/stride/byteSize mismatch.");
                return false;
            }
            return true;
        };
        if (!checkFixed(submSec, hdr.submeshCount, sizeof(SnanSubmeshRecord), "SUBM") ||
            !checkFixed(matlSec, hdr.materialCount, sizeof(SnanV2DiskMaterial), "MATL") ||
            !checkFixed(grpsSec, hdr.groupCount, sizeof(SnanGpuGroup), "GRPS") ||
            !checkFixed(clstSec, hdr.clusterCount, sizeof(SnanGpuCluster), "CLST") ||
            !checkFixed(bvhnSec, hdr.bvhNodeCount, sizeof(SnanGpuBvhNode), "BVHN")) {
            return false;
        }
        if (strtSec->itemStride != 1u || strtSec->byteSize != strtSec->itemCount ||
            strtSec->byteSize > kSnanV2MaxStringTableBytes) {
            SetError(outError, "STRT section size/stride invalid.");
            return false;
        }

        SnanV2EncodedAsset parsed;
        parsed.containerFlags = hdr.containerFlags;
        parsed.posExp = hdr.posExp;
        parsed.snbcProfile = hdr.snbcProfile;
        parsed.decodedVertexCount = hdr.decodedVertexCount;
        parsed.decodedTriangleCount = hdr.decodedTriangleCount;
        parsed.pinnedRootGroupCount = hdr.pinnedRootGroupCount;
        parsed.pinnedRootClusterCount = hdr.pinnedRootClusterCount;

        SnanAsset& meta = parsed.metadata;
        meta.flags = hdr.assetFlags;
        meta.sourceHash = hdr.sourceHash;
        std::memcpy(meta.aabbMin, hdr.aabbMin, sizeof(meta.aabbMin));
        std::memcpy(meta.aabbMax, hdr.aabbMax, sizeof(meta.aabbMax));
        std::memcpy(meta.boundingSphere, hdr.boundingSphere, sizeof(meta.boundingSphere));

        auto readArray = [&]<typename T>(const SnanV2SectionEntry* sec, std::vector<T>& dst) {
            dst.resize(sec->itemCount);
            if (!dst.empty()) {
                std::memcpy(dst.data(), bytes.data() + sec->byteOffset, static_cast<std::size_t>(sec->byteSize));
            }
        };
        readArray(submSec, meta.submeshes);
        readArray(grpsSec, meta.groups);
        readArray(clstSec, meta.clusters);
        readArray(bvhnSec, meta.bvhNodes);

        std::vector<SnanV2DiskMaterial> diskMats;
        readArray(matlSec, diskMats);
        const std::string_view strTable(reinterpret_cast<const char*>(bytes.data() + strtSec->byteOffset),
                                        static_cast<std::size_t>(strtSec->byteSize));
        std::uint64_t totalExtractedStrings = 0ull;
        meta.materials.reserve(diskMats.size());
        for (const auto& dm : diskMats) {
            SnanMaterialRecord m{};
            m.flags = dm.flags;
            m.alphaThreshold = dm.alphaThreshold;
            std::memcpy(m.baseColor, dm.baseColor, sizeof(m.baseColor));
            m.specularStrength = dm.specularStrength;
            m.glossiness = dm.glossiness;
            m.emissiveMultiple = dm.emissiveMultiple;
            if (!ExtractString(strTable, dm.diffuseOffset, dm.diffuseLength, totalExtractedStrings, m.diffusePath) ||
                !ExtractString(strTable, dm.normalOffset, dm.normalLength, totalExtractedStrings, m.normalPath) ||
                !ExtractString(strTable, dm.maskOffset, dm.maskLength, totalExtractedStrings, m.maskOrGlowPath) ||
                !ExtractString(strTable, dm.envOffset, dm.envLength, totalExtractedStrings, m.envMapPath)) {
                SetError(outError, "Material string slice outside STRT or extracted string budget exceeded.");
                return false;
            }
            meta.materials.push_back(std::move(m));
        }

        const bool snbcOnly = (snbcSec != nullptr && rawgSec == nullptr);
        const bool snbcWithoutCones = (snbcSec != nullptr && (hdr.containerFlags & kSnanV2FlagRecomputedSnappedCones) == 0u);
        if (!ValidateCoreMetadata(hdr, meta, snbcOnly, snbcWithoutCones, outError)) {
            return false;
        }
        if (!snbcSec && !ValidateRealizablePinnedCounts(meta, hdr.pinnedRootGroupCount, hdr.pinnedRootClusterCount)) {
            SetError(outError, "Header pinned group/cluster counts are not realizable for this DAG.");
            return false;
        }

        // Validate SNBC section.
        if (snbcSec) {
            if (snbcSec->itemStride != 0u || snbcSec->itemCount != hdr.clusterCount ||
                snbcSec->byteSize < sizeof(SnanV2SnbcHeader)) {
                SetError(outError, "Invalid SNBC section header size/stride/itemCount.");
                return false;
            }
            const auto* p = bytes.data() + snbcSec->byteOffset;
            SnanV2SnbcHeader sh{};
            std::memcpy(&sh, p, sizeof(sh));
            if (sh.magic != kBitstreamMagic || sh.version != 1u ||
                sh.groupCount != hdr.groupCount || sh.clusterCount != hdr.clusterCount ||
                sh.pinnedGroupCount != hdr.pinnedRootGroupCount ||
                sh.pinnedWordCount > sh.totalPayloadWords ||
                sh.flags != kSnanV2SnbcFlagPinnedPrefix ||
                !std::isfinite(sh.pinnedKeptError) || sh.pinnedKeptError < 0.0f ||
                sh.reserved[0] != 0u || sh.reserved[1] != 0u || sh.reserved[2] != 0u) {
                SetError(outError, "Invalid SnanV2SnbcHeader fields.");
                return false;
            }
            std::uint64_t gBytes = 0, cBytes = 0, off1 = 0, tablesEnd = 0, payloadOff = 0, payloadBytes = 0, total = 0;
            if (!CheckedMul(sh.groupCount, sizeof(SnanV2SnbcGroupSpan), snbcSec->byteSize, gBytes) ||
                !CheckedMul(sh.clusterCount, sizeof(SnanV2SnbcClusterSpan), snbcSec->byteSize, cBytes) ||
                !CheckedAdd(sizeof(SnanV2SnbcHeader), gBytes, snbcSec->byteSize, off1) ||
                !CheckedAdd(off1, cBytes, snbcSec->byteSize, tablesEnd)) {
                SetError(outError, "SNBC table sizes overflow section byteSize.");
                return false;
            }
            payloadOff = AlignUp16(tablesEnd);
            if (payloadOff > snbcSec->byteSize || !IsZeroSlice(bytes, snbcSec->byteOffset + tablesEnd, payloadOff - tablesEnd) ||
                !CheckedMul(sh.totalPayloadWords, sizeof(std::uint32_t), snbcSec->byteSize, payloadBytes) ||
                !CheckedAdd(payloadOff, payloadBytes, snbcSec->byteSize, total) ||
                total != snbcSec->byteSize) {
                SetError(outError, "SNBC section byteSize or internal padding mismatch.");
                return false;
            }

            parsed.hasSnbc = true;
            parsed.pinnedKeptError = sh.pinnedKeptError;
            parsed.pinnedWordCount = sh.pinnedWordCount;
            parsed.groupSpans.resize(sh.groupCount);
            parsed.clusterSpans.resize(sh.clusterCount);
            parsed.payloadWords.resize(sh.totalPayloadWords);
            if (gBytes) std::memcpy(parsed.groupSpans.data(), p + sizeof(sh), static_cast<std::size_t>(gBytes));
            if (cBytes) std::memcpy(parsed.clusterSpans.data(), p + off1, static_cast<std::size_t>(cBytes));
            if (payloadBytes) std::memcpy(parsed.payloadWords.data(), p + payloadOff, static_cast<std::size_t>(payloadBytes));

            // Recompute exact pinned set and verify strict payload ordering: pinned groups ascending, then non-pinned ascending.
            const auto pinned = ComputeSnanV2PinnedGroups(meta.groups, meta.clusters, sh.pinnedKeptError);
            std::uint32_t calcPinnedGroups = 0u;
            std::uint32_t calcPinnedClusters = 0u;
            for (std::size_t gi = 0; gi < meta.groups.size(); ++gi) {
                if (pinned[gi]) {
                    ++calcPinnedGroups;
                    calcPinnedClusters += meta.groups[gi].clusterCount;
                }
            }
            if (calcPinnedGroups != hdr.pinnedRootGroupCount || calcPinnedClusters != hdr.pinnedRootClusterCount) {
                SetError(outError, "SNBC pinned group/cluster count disagrees with recomputed pinned set.");
                return false;
            }

            std::uint32_t cursor = 0u;
            auto verifyPhase = [&](bool wantPinned, std::uint32_t expectedEnd) -> bool {
                for (std::size_t gi = 0; gi < meta.groups.size(); ++gi) {
                    if ((pinned[gi] != 0u) != wantPinned) continue;
                    const auto& grp = meta.groups[gi];
                    const auto& gs = parsed.groupSpans[gi];
                    if (gs.clusterOffset != grp.clusterOffset || gs.clusterCount != grp.clusterCount ||
                        gs.wordOffset != cursor) {
                        SetError(outError, "SNBC groupSpan ordering or cluster range mismatch.");
                        return false;
                    }
                    std::uint32_t grpCursor = cursor;
                    for (std::uint32_t k = 0; k < grp.clusterCount; ++k) {
                        const std::uint32_t ci = grp.clusterOffset + k;
                        const auto& cs = parsed.clusterSpans[ci];
                        if (cs.wordOffset != grpCursor || cs.wordCount < kBitstreamFixedClusterHeaderWords ||
                            cs.wordCount > sh.totalPayloadWords - grpCursor) {
                            SetError(outError, "SNBC clusterSpan not strictly contiguous or out of bounds.");
                            return false;
                        }
                        const auto rec = std::span<const std::uint32_t>(parsed.payloadWords).subspan(cs.wordOffset, cs.wordCount);
                        std::uint32_t vc = 0u, tc = 0u, cw = 0u;
                        if (!ValidateClusterBitstream(rec, &vc, &tc, &cw, outError)) {
                            return false;
                        }
                        if (cw != cs.wordCount ||
                            vc != UnpackClusterVertexCount(meta.clusters[ci].packedCounts) ||
                            tc != UnpackClusterTriangleCount(meta.clusters[ci].packedCounts)) {
                            SetError(outError, "SNBC cluster record counts disagree with CLST/clusterSpan.");
                            return false;
                        }
                        const auto recPosExp = static_cast<std::int8_t>((rec[0] >> 16u) & 0xFFu);
                        if (recPosExp != hdr.posExp) {
                            SetError(outError, "SNBC cluster record posExp disagrees with header posExp.");
                            return false;
                        }
                        grpCursor += cs.wordCount;
                    }
                    if (grpCursor - cursor != gs.wordCount) {
                        SetError(outError, "SNBC groupSpan wordCount does not equal sum of its clusters.");
                        return false;
                    }
                    cursor = grpCursor;
                }
                if (cursor != expectedEnd) {
                    SetError(outError, "SNBC phase word cursor disagrees with pinnedWordCount/totalPayloadWords.");
                    return false;
                }
                return true;
            };
            if (!verifyPhase(true, sh.pinnedWordCount) || !verifyPhase(false, sh.totalPayloadWords)) {
                return false;
            }
        }

        // Validate RAWG section if present.
        if (rawgSec) {
            if (rawgSec->itemStride != 0u || rawgSec->byteSize < sizeof(SnanV2RawGeomHeader)) {
                SetError(outError, "Invalid RAWG section header size/stride.");
                return false;
            }
            const auto* p = bytes.data() + rawgSec->byteOffset;
            SnanV2RawGeomHeader rh{};
            std::memcpy(&rh, p, sizeof(rh));
            if (rh.version != 1u || rh.reserved != 0u || rawgSec->itemCount != rh.vertexCount) {
                SetError(outError, "Invalid RAWG header fields or itemCount mismatch.");
                return false;
            }
            std::uint64_t vBytes = 0, tBytes = 0, off1 = 0, total = 0;
            if (!CheckedMul(rh.vertexCount, sizeof(SnanGpuVertex), rawgSec->byteSize, vBytes) ||
                !CheckedMul(rh.triangleCount, sizeof(std::uint32_t), rawgSec->byteSize, tBytes) ||
                !CheckedAdd(sizeof(SnanV2RawGeomHeader), vBytes, rawgSec->byteSize, off1) ||
                !CheckedAdd(off1, tBytes, rawgSec->byteSize, total) ||
                total != rawgSec->byteSize) {
                SetError(outError, "RAWG section byteSize mismatch.");
                return false;
            }
            parsed.hasRawGeom = true;
            meta.vertices.resize(rh.vertexCount);
            meta.packedTriangles.resize(rh.triangleCount);
            if (vBytes) std::memcpy(meta.vertices.data(), p + sizeof(rh), static_cast<std::size_t>(vBytes));
            if (tBytes) std::memcpy(meta.packedTriangles.data(), p + off1, static_cast<std::size_t>(tBytes));
            for (const auto& v : meta.vertices) {
                if (!FiniteFloat3(v.pos)) {
                    SetError(outError, "RAWG vertex has non-finite position.");
                    return false;
                }
            }
            const auto v1Val = ValidateSnanAsset(meta);
            if (!v1Val.ok) {
                SetError(outError, "RAWG failed SnanAsset validation: " + v1Val.error);
                return false;
            }
            // If both SNBC and RAWG coexist, verify every cluster's SNBC-decoded geometry matches RAWG bit-for-bit.
            if (snbcSec) {
                std::vector<SnanGpuVertex> decV;
                std::vector<std::uint32_t> decT;
                for (std::size_t ci = 0; ci < meta.clusters.size(); ++ci) {
                    const auto& c = meta.clusters[ci];
                    const auto& cs = parsed.clusterSpans[ci];
                    const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
                    const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
                    const auto rec = std::span<const std::uint32_t>(parsed.payloadWords).subspan(cs.wordOffset, cs.wordCount);
                    if (!DecodeClusterBitstream(rec, decV, decT, nullptr, outError) ||
                        decV.size() != vc || decT.size() != tc ||
                        std::memcmp(decV.data(), meta.vertices.data() + c.vertexOffset, vc * sizeof(SnanGpuVertex)) != 0 ||
                        std::memcmp(decT.data(), meta.packedTriangles.data() + c.triangleOffset, tc * sizeof(std::uint32_t)) != 0) {
                        SetError(outError, "SNBC and RAWG geometry payloads disagree.");
                        return false;
                    }
                }
            }
        }

        if (!ParseOptionalSections(hdr, meta, strTable, bytes, dir, totalExtractedStrings,
                                   outV2 ? &parsed.extensions : nullptr, outError)) {
            return false;
        }

        if (outHeader) *outHeader = hdr;
        if (outV2) *outV2 = std::move(parsed);
        return true;
    }
} // namespace

    std::vector<std::uint8_t> ComputeSnanV2PinnedGroups(
        const std::vector<SnanGpuGroup>& groups,
        const std::vector<SnanGpuCluster>& clusters,
        float keptError)
    {
        std::vector<std::uint8_t> pinned(groups.size(), 1u);
        for (const auto& c : clusters) {
            if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < pinned.size()) {
                pinned[static_cast<std::size_t>(c.refinedGroup)] =
                    (groups[static_cast<std::size_t>(c.refinedGroup)].error > keptError) ? 1u : 0u;
            }
        }
        return pinned;
    }

    void ComputeSnappedBackfaceCone(std::span<const SnanGpuVertex> snappedVerts,
                                    std::span<const std::uint32_t> packedTris,
                                    const float sphereCenter[3],
                                    float sphereRadius,
                                    bool disableCone,
                                    float outApex[3],
                                    std::uint32_t& outPackedCone,
                                    bool* outApexPushed,
                                    bool* outCutoffBumped)
    {
        outApex[0] = outApex[1] = outApex[2] = 0.0f;
        outPackedCone = PackConeSnorm8(0, 0, 0, 127);
        if (outApexPushed) *outApexPushed = false;
        if (outCutoffBumped) *outCutoffBumped = false;
        if (disableCone || snappedVerts.empty() || packedTris.empty()) {
            return;
        }

        struct TriNorm
        {
            Vec3d n;
            std::uint32_t i0, i1, i2;
        };
        std::vector<TriNorm> norms;
        norms.reserve(packedTris.size());

        Vec3d nLo{ 1e30, 1e30, 1e30 };
        Vec3d nHi{ -1e30, -1e30, -1e30 };
        Vec3d nSum{ 0.0, 0.0, 0.0 };

        for (const std::uint32_t tri : packedTris) {
            const std::uint32_t i0 = tri & 0xFFu;
            const std::uint32_t i1 = (tri >> 8u) & 0xFFu;
            const std::uint32_t i2 = (tri >> 16u) & 0xFFu;
            if (i0 >= snappedVerts.size() || i1 >= snappedVerts.size() || i2 >= snappedVerts.size()) {
                return;
            }
            const Vec3d p0{ snappedVerts[i0].pos[0], snappedVerts[i0].pos[1], snappedVerts[i0].pos[2] };
            const Vec3d p1{ snappedVerts[i1].pos[0], snappedVerts[i1].pos[1], snappedVerts[i1].pos[2] };
            const Vec3d p2{ snappedVerts[i2].pos[0], snappedVerts[i2].pos[1], snappedVerts[i2].pos[2] };
            const Vec3d cr = Cross(p1 - p0, p2 - p0);
            const double len = Length(cr);
            if (!(len > 0.0) || !std::isfinite(len)) {
                continue; // Degenerate zero-area triangle cannot be front-facing.
            }
            const Vec3d n = cr * (1.0 / len);
            norms.push_back({ n, i0, i1, i2 });
            nLo.x = std::min(nLo.x, n.x); nLo.y = std::min(nLo.y, n.y); nLo.z = std::min(nLo.z, n.z);
            nHi.x = std::max(nHi.x, n.x); nHi.y = std::max(nHi.y, n.y); nHi.z = std::max(nHi.z, n.z);
            nSum = nSum + n;
        }
        if (norms.empty()) {
            return;
        }

        // Compare AABB-midpoint, mean normal, and Ritter spherical-cap center; pick tightest half-angle (largest minCos).
        auto tryAxis = [&](Vec3d cand) noexcept -> std::pair<Vec3d, double> {
            const double len = Length(cand);
            if (!(len > 1e-12) || !std::isfinite(len)) return { { 0.0, 0.0, 0.0 }, -1.0 };
            const Vec3d hat = cand * (1.0 / len);
            double minC = 1.0;
            for (const auto& tn : norms) minC = std::min(minC, Dot(tn.n, hat));
            return { hat, minC };
        };
        // Ritter bounding sphere on the unit normal points gives a near-optimal minimum enclosing spherical cap.
        Vec3d cRit = norms[0].n;
        double rRit = 0.0;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& tn : norms) {
                const Vec3d d = tn.n - cRit;
                const double dist2 = Dot(d, d);
                if (dist2 > rRit * rRit) {
                    const double dist = std::sqrt(dist2);
                    const double newR = 0.5 * (rRit + dist);
                    cRit = cRit + d * ((dist - rRit) / (2.0 * dist));
                    rRit = newR;
                }
            }
        }
        const auto [hatBox, cosBox] = tryAxis((nLo + nHi) * 0.5);
        const auto [hatMean, cosMean] = tryAxis(nSum);
        const auto [hatRit, cosRit] = tryAxis(cRit);
        Vec3d bestHat = hatBox;
        double bestCos = cosBox;
        if (cosMean > bestCos) { bestHat = hatMean; bestCos = cosMean; }
        if (cosRit > bestCos) { bestHat = hatRit; bestCos = cosRit; }
        if (!(bestCos > 1e-7)) {
            return;
        }

        // Quantize to int8x3 (matching meshopt / NaniteCullCS.hlsl UnpackCone).
        auto toS8 = [](double v) noexcept -> std::int8_t {
            return static_cast<std::int8_t>(std::clamp<long long>(std::llround(v * 127.0), -127, 127));
        };
        const std::int8_t ax = toS8(bestHat.x);
        const std::int8_t ay = toS8(bestHat.y);
        const std::int8_t az = toS8(bestHat.z);
        const Vec3d axisQ{ static_cast<double>(ax) / 127.0, static_cast<double>(ay) / 127.0, static_cast<double>(az) / 127.0 };
        const double axisLen = Length(axisQ);
        if (!(axisLen > 1e-7)) {
            return;
        }
        const Vec3d axisHat = axisQ * (1.0 / axisLen);

        // Exact conservative minCos against the actual quantized shader axis.
        double minCosQ = 1.0;
        for (const auto& tn : norms) {
            minCosQ = std::min(minCosQ, Dot(tn.n, axisHat));
        }
        if (!(minCosQ > 1e-7)) {
            return;
        }
        const double maxSin = std::sqrt(std::max(0.0, 1.0 - minCosQ * minCosQ));
        // Raw meshopt-style cutoff (before axis-length + float32 margin check) for telemetry.
        const int rawCutoff = static_cast<int>(std::ceil(maxSin * 127.0));
        // Conservative cutoff accounting for |axis_q| up to ~1.0066 and >= 7.8e-7 float32 dot/cutoff margin.
        const int reqCutoff = static_cast<int>(std::ceil(axisLen * maxSin * 127.0 + 1e-4));
        if (reqCutoff >= 127) {
            return;
        }
        const int finalCutoff = std::clamp(reqCutoff, -127, 126);
        if (outCutoffBumped && finalCutoff > rawCutoff) {
            *outCutoffBumped = true;
        }

        // Exact unconditional apex push-back: dot(double3(float3(A)) - p_v, n_i) <= 0 for every tri vertex.
        const Vec3d center{ sphereCenter[0], sphereCenter[1], sphereCenter[2] };
        double tExact = -std::numeric_limits<double>::infinity();
        for (const auto& tn : norms) {
            const double ci = Dot(tn.n, axisHat);
            const std::uint32_t idx[3] = { tn.i0, tn.i1, tn.i2 };
            for (std::uint32_t vi : idx) {
                const Vec3d pv{ snappedVerts[vi].pos[0], snappedVerts[vi].pos[1], snappedVerts[vi].pos[2] };
                const double t = Dot(center - pv, tn.n) / ci;
                if (t > tExact) tExact = t;
            }
        }
        if (!std::isfinite(tExact)) {
            return;
        }

        auto apexOk = [&](const float candF[3]) noexcept -> bool {
            if (!FiniteFloat3(candF)) return false;
            const Vec3d af{ candF[0], candF[1], candF[2] };
            for (const auto& tn : norms) {
                const std::uint32_t idx[3] = { tn.i0, tn.i1, tn.i2 };
                for (std::uint32_t vi : idx) {
                    const Vec3d pv{ snappedVerts[vi].pos[0], snappedVerts[vi].pos[1], snappedVerts[vi].pos[2] };
                    if (Dot(af - pv, tn.n) > 0.0) return false;
                }
            }
            return true;
        };

        // First try tight apex at tExact; if float32 rounding violates any plane, push back along -axisHat.
        const Vec3d tightA = center - axisHat * tExact;
        float candApex[3] = { static_cast<float>(tightA.x), static_cast<float>(tightA.y), static_cast<float>(tightA.z) };
        bool pushed = false;
        if (!apexOk(candApex)) {
            pushed = true;
            double eps = 1e-4 * std::max<double>(1.0, static_cast<double>(sphereRadius));
            bool found = false;
            for (int iter = 0; iter < 32; ++iter) {
                const Vec3d pushedA = center - axisHat * (tExact + eps);
                candApex[0] = static_cast<float>(pushedA.x);
                candApex[1] = static_cast<float>(pushedA.y);
                candApex[2] = static_cast<float>(pushedA.z);
                if (apexOk(candApex)) {
                    found = true;
                    break;
                }
                eps *= 2.0;
            }
            if (!found) {
                return; // Fail closed: leave disabled (cutoffS8 = 127).
            }
        }

        std::memcpy(outApex, candApex, sizeof(candApex));
        outPackedCone = PackConeSnorm8(ax, ay, az, static_cast<std::int8_t>(finalCutoff));
        if (outApexPushed) *outApexPushed = pushed;
    }

    bool VerifyBackfaceConeConservative(std::span<const SnanGpuVertex> verts,
                                        std::span<const std::uint32_t> packedTris,
                                        const float apex[3],
                                        std::uint32_t packedCone) noexcept
    {
        const auto cutoffS8 = static_cast<std::int8_t>((packedCone >> 24u) & 0xFFu);
        if (cutoffS8 >= 127) {
            return true; // Cone culling disabled -> trivially conservative.
        }
        if (!FiniteFloat3(apex)) {
            return false;
        }
        const auto ax = static_cast<std::int8_t>(packedCone & 0xFFu);
        const auto ay = static_cast<std::int8_t>((packedCone >> 8u) & 0xFFu);
        const auto az = static_cast<std::int8_t>((packedCone >> 16u) & 0xFFu);
        const Vec3d axisQ{ static_cast<double>(ax) / 127.0, static_cast<double>(ay) / 127.0, static_cast<double>(az) / 127.0 };
        const double axisLen = Length(axisQ);
        if (!(axisLen > 1e-7)) {
            return false;
        }
        const Vec3d axisHat = axisQ * (1.0 / axisLen);
        const Vec3d apexD{ apex[0], apex[1], apex[2] };

        double minCos = 1.0;
        bool anyValidTri = false;
        for (const std::uint32_t tri : packedTris) {
            const std::uint32_t i0 = tri & 0xFFu;
            const std::uint32_t i1 = (tri >> 8u) & 0xFFu;
            const std::uint32_t i2 = (tri >> 16u) & 0xFFu;
            if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) return false;
            const Vec3d p0{ verts[i0].pos[0], verts[i0].pos[1], verts[i0].pos[2] };
            const Vec3d p1{ verts[i1].pos[0], verts[i1].pos[1], verts[i1].pos[2] };
            const Vec3d p2{ verts[i2].pos[0], verts[i2].pos[1], verts[i2].pos[2] };
            const Vec3d cr = Cross(p1 - p0, p2 - p0);
            const double len = Length(cr);
            if (!(len > 0.0) || !std::isfinite(len)) continue;
            anyValidTri = true;
            const Vec3d n = cr * (1.0 / len);
            const double c = Dot(n, axisHat);
            if (!(c > 0.0)) return false;
            minCos = std::min(minCos, c);
            if (Dot(apexD - p0, n) > 0.0 || Dot(apexD - p1, n) > 0.0 || Dot(apexD - p2, n) > 0.0) {
                return false;
            }
        }
        if (!anyValidTri) return true;
        const double maxSin = std::sqrt(std::max(0.0, 1.0 - minCos * minCos));
        const double cutoffF = static_cast<double>(cutoffS8) / 127.0;
        return cutoffF >= axisLen * maxSin;
    }

    bool BuildSnanV2FromAsset(const SnanAsset& srcV1,
                              SnanV2EncodedAsset& outV2,
                              const SnanV2CookOptions& options,
                              const SnanV2Extensions* extensions,
                              SnanV2ConeAuditStats* outConeStats,
                              std::string* outError)
    {
        outV2 = SnanV2EncodedAsset{};
        if (outConeStats) *outConeStats = SnanV2ConeAuditStats{};

        const auto v1Val = ValidateSnanAsset(srcV1);
        if (!v1Val.ok) {
            SetError(outError, "Source asset failed ValidateSnanAsset: " + v1Val.error);
            return false;
        }
        if (!std::isfinite(options.pinnedKeptError) || options.pinnedKeptError < 0.0f) {
            SetError(outError, "Invalid pinnedKeptError option.");
            return false;
        }

        // Verify bijective group-cluster partition on source before cooking.
        {
            std::vector<std::uint8_t> owned(srcV1.clusters.size(), 0u);
            std::uint64_t sumC = 0ull;
            for (std::size_t gi = 0; gi < srcV1.groups.size(); ++gi) {
                const auto& g = srcV1.groups[gi];
                sumC += g.clusterCount;
                for (std::uint32_t k = 0; k < g.clusterCount; ++k) {
                    const std::size_t ci = static_cast<std::size_t>(g.clusterOffset) + k;
                    if (ci >= owned.size() || owned[ci] || srcV1.clusters[ci].parentGroup != gi) {
                        SetError(outError, "Source asset has non-bijective group/cluster ownership.");
                        return false;
                    }
                    owned[ci] = 1u;
                }
            }
            if (sumC != srcV1.clusters.size()) {
                SetError(outError, "Source asset has orphan clusters.");
                return false;
            }
        }

        SnanV2EncodedAsset dst;
        dst.metadata.flags = srcV1.flags;
        dst.metadata.sourceHash = srcV1.sourceHash;
        dst.metadata.submeshes = srcV1.submeshes;
        dst.metadata.materials = srcV1.materials;
        dst.metadata.groups = srcV1.groups;
        dst.metadata.clusters = srcV1.clusters;
        dst.metadata.bvhNodes = srcV1.bvhNodes;
        std::memcpy(dst.metadata.aabbMin, srcV1.aabbMin, sizeof(dst.metadata.aabbMin));
        std::memcpy(dst.metadata.aabbMax, srcV1.aabbMax, sizeof(dst.metadata.aabbMax));
        std::memcpy(dst.metadata.boundingSphere, srcV1.boundingSphere, sizeof(dst.metadata.boundingSphere));
        if (extensions) {
            dst.extensions = *extensions;
        }

        const auto pinned = ComputeSnanV2PinnedGroups(dst.metadata.groups, dst.metadata.clusters, options.pinnedKeptError);
        std::uint32_t pinnedGroupCount = 0u;
        std::uint32_t pinnedClusterCount = 0u;
        for (std::size_t gi = 0; gi < dst.metadata.groups.size(); ++gi) {
            if (pinned[gi]) {
                ++pinnedGroupCount;
                pinnedClusterCount += dst.metadata.groups[gi].clusterCount;
            }
        }
        dst.pinnedRootGroupCount = pinnedGroupCount;
        dst.pinnedRootClusterCount = pinnedClusterCount;
        dst.pinnedKeptError = options.pinnedKeptError;

        if (srcV1.clusters.empty()) {
            dst.containerFlags = dst.extensions.AnyPresent() ? kSnanV2FlagHasOptionalSections : kSnanV2FlagNone;
            dst.snbcProfile = kSnanV2ProfileNone;
            outV2 = std::move(dst);
            return true;
        }

        std::int8_t posExp = 0;
        const bool canQuantize = ComputeAssetPositionExponent(srcV1, posExp, outError);
        if (!canQuantize) {
            if (!options.allowRawFallback) {
                return false;
            }
            dst.hasRawGeom = true;
            dst.metadata.vertices = srcV1.vertices;
            dst.metadata.packedTriangles = srcV1.packedTriangles;
            std::uint32_t sumV = 0u, sumT = 0u;
            for (const auto& c : dst.metadata.clusters) {
                sumV += UnpackClusterVertexCount(c.packedCounts);
                sumT += UnpackClusterTriangleCount(c.packedCounts);
            }
            dst.decodedVertexCount = sumV;
            dst.decodedTriangleCount = sumT;
            dst.containerFlags = kSnanV2FlagHasOptionalSections; // RAWG is an optional section
            dst.snbcProfile = kSnanV2ProfileNone;
            outV2 = std::move(dst);
            return true;
        }

        dst.hasSnbc = true;
        dst.posExp = posExp;
        dst.snbcProfile = options.profile == BitstreamProfile::Balanced ? kSnanV2ProfileBalanced : kSnanV2ProfileHighPrecision;
        dst.containerFlags = kSnanV2FlagSnappedPositions |
                             (options.recomputeSnappedCones ? kSnanV2FlagRecomputedSnappedCones : 0u) |
                             (dst.extensions.AnyPresent() ? kSnanV2FlagHasOptionalSections : 0u);

        BitstreamEncodeConfig encCfg{};
        encCfg.profile = options.profile;
        encCfg.stripAuxCanopyBits = options.stripAuxCanopyBits;

        // 1. Encode every cluster to SNBC v1, snap its vertices, recompute tight snapped AABB/sphere + exact backface cone.
        const std::size_t clusterCount = dst.metadata.clusters.size();
        std::vector<std::vector<std::uint32_t>> encodedClusters(clusterCount);
        std::vector<SnanGpuVertex> snappedClusterVerts;
        SnanV2ConeAuditStats coneStats{};
        std::uint32_t runningV = 0u;
        std::uint32_t runningT = 0u;

        for (std::size_t ci = 0; ci < clusterCount; ++ci) {
            auto& c = dst.metadata.clusters[ci];
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
            const auto srcVerts = std::span<const SnanGpuVertex>(srcV1.vertices).subspan(c.vertexOffset, vc);
            const auto srcTris = std::span<const std::uint32_t>(srcV1.packedTriangles).subspan(c.triangleOffset, tc);

            // Encode using source vertices (encoder snaps positions identically to SnapVerticesToPositionGrid).
            const std::uint8_t lod = UnpackClusterLodLevel(c.packedMeta);
            std::uint32_t vCheck = 0u, tCheck = 0u, wCheck = 0u;
            if (!EncodeClusterBitstream(srcVerts, srcTris, posExp, lod, encCfg, encodedClusters[ci], nullptr, outError) ||
                !ValidateClusterBitstream(encodedClusters[ci], &vCheck, &tCheck, &wCheck, outError) ||
                vCheck != vc || tCheck != tc || wCheck != encodedClusters[ci].size()) {
                return false;
            }

            // Canonical prefix-sum decoded offsets.
            c.vertexOffset = runningV;
            c.triangleOffset = runningT;
            runningV += vc;
            runningT += tc;

            // Snap cluster vertices identically for tight AABB, sphere, and exact backface normal cone.
            snappedClusterVerts.assign(srcVerts.begin(), srcVerts.end());
            if (!SnapVerticesToPositionGrid(snappedClusterVerts, posExp, outError)) {
                return false;
            }
            for (int k = 0; k < 3; ++k) {
                c.aabbMin[k] = snappedClusterVerts[0].pos[k];
                c.aabbMax[k] = snappedClusterVerts[0].pos[k];
            }
            for (std::size_t vi = 1; vi < snappedClusterVerts.size(); ++vi) {
                for (int k = 0; k < 3; ++k) {
                    c.aabbMin[k] = std::min(c.aabbMin[k], snappedClusterVerts[vi].pos[k]);
                    c.aabbMax[k] = std::max(c.aabbMax[k], snappedClusterVerts[vi].pos[k]);
                }
            }
            ComputeConservativeSphere(snappedClusterVerts, c.center, c.radius);

            ++coneStats.totalClusters;
            const std::uint8_t cFlags = UnpackClusterFlags(c.packedMeta);
            const std::uint16_t matIdx = UnpackClusterMaterial(c.packedMeta);
            const std::uint32_t mFlags = matIdx < dst.metadata.materials.size() ? dst.metadata.materials[matIdx].flags : 0u;
            const bool isDoubleOrFoliage = ((cFlags & (kClusterFlagDoubleSided | kClusterFlagFoliage)) != 0u) ||
                                           ((mFlags & (kMaterialFlagDoubleSided | kMaterialFlagFoliage)) != 0u);
            if (isDoubleOrFoliage) {
                ++coneStats.doubleSidedOrFoliageClusters;
            } else {
                ++coneStats.singleSidedClusters;
            }

            if (options.recomputeSnappedCones) {
                bool pushed = false, bumped = false;
                ComputeSnappedBackfaceCone(snappedClusterVerts, srcTris, c.center, c.radius,
                                           isDoubleOrFoliage, c.coneApex, c.packedCone, &pushed, &bumped);
                if (!isDoubleOrFoliage) {
                    const auto cutoff = static_cast<std::int8_t>((c.packedCone >> 24u) & 0xFFu);
                    if (cutoff < 127) ++coneStats.activeConesReclaimed;
                    else ++coneStats.disabledCones;
                    if (pushed) ++coneStats.apexPushedCount;
                    if (bumped) ++coneStats.cutoffBumpedCount;
                }
                if (!VerifyBackfaceConeConservative(snappedClusterVerts, srcTris, c.coneApex, c.packedCone)) {
                    ++coneStats.conservativeViolations;
                    c.coneApex[0] = c.coneApex[1] = c.coneApex[2] = 0.0f;
                    c.packedCone = PackConeSnorm8(0, 0, 0, 127);
                }
            } else {
                c.coneApex[0] = c.coneApex[1] = c.coneApex[2] = 0.0f;
                c.packedCone = PackConeSnorm8(0, 0, 0, 127);
                if (!isDoubleOrFoliage) ++coneStats.disabledCones;
            }
        }

        dst.decodedVertexCount = runningV;
        dst.decodedTriangleCount = runningT;

        // 2. Recompute tight snapped submesh & asset AABBs, and conservatively inflate group/BVH/asset spheres.
        for (auto& sm : dst.metadata.submeshes) {
            bool smInit = false;
            for (std::uint32_t k = 0; k < sm.clusterCount; ++k) {
                const auto& c = dst.metadata.clusters[static_cast<std::size_t>(sm.clusterOffset) + k];
                if (!smInit) {
                    std::memcpy(sm.aabbMin, c.aabbMin, sizeof(sm.aabbMin));
                    std::memcpy(sm.aabbMax, c.aabbMax, sizeof(sm.aabbMax));
                    smInit = true;
                } else {
                    for (int ax = 0; ax < 3; ++ax) {
                        sm.aabbMin[ax] = std::min(sm.aabbMin[ax], c.aabbMin[ax]);
                        sm.aabbMax[ax] = std::max(sm.aabbMax[ax], c.aabbMax[ax]);
                    }
                }
            }
        }
        if (!dst.metadata.clusters.empty()) {
            std::memcpy(dst.metadata.aabbMin, dst.metadata.clusters[0].aabbMin, sizeof(dst.metadata.aabbMin));
            std::memcpy(dst.metadata.aabbMax, dst.metadata.clusters[0].aabbMax, sizeof(dst.metadata.aabbMax));
            for (std::size_t ci = 1; ci < dst.metadata.clusters.size(); ++ci) {
                for (int ax = 0; ax < 3; ++ax) {
                    dst.metadata.aabbMin[ax] = std::min(dst.metadata.aabbMin[ax], dst.metadata.clusters[ci].aabbMin[ax]);
                    dst.metadata.aabbMax[ax] = std::max(dst.metadata.aabbMax[ax], dst.metadata.clusters[ci].aabbMax[ax]);
                }
            }
        }
        dst.metadata.boundingSphere[3] = InflateSnappedRadiusUp(dst.metadata.boundingSphere[3], posExp);
        for (auto& g : dst.metadata.groups) {
            g.radius = InflateSnappedRadiusUp(g.radius, posExp);
        }
        for (auto& n : dst.metadata.bvhNodes) {
            n.radius = InflateSnappedRadiusUp(n.radius, posExp);
        }

        // 3. Pack SNBC payload in strict order: pinned groups ascending, then non-pinned groups ascending.
        dst.groupSpans.assign(dst.metadata.groups.size(), SnanV2SnbcGroupSpan{});
        dst.clusterSpans.assign(clusterCount, SnanV2SnbcClusterSpan{});
        std::size_t totalWordsEstimate = 0u;
        for (const auto& rec : encodedClusters) totalWordsEstimate += rec.size();
        dst.payloadWords.reserve(totalWordsEstimate);

        auto packPhase = [&](bool wantPinned) {
            for (std::size_t gi = 0; gi < dst.metadata.groups.size(); ++gi) {
                if ((pinned[gi] != 0u) != wantPinned) continue;
                const auto& g = dst.metadata.groups[gi];
                auto& gs = dst.groupSpans[gi];
                gs.wordOffset = static_cast<std::uint32_t>(dst.payloadWords.size());
                gs.clusterOffset = g.clusterOffset;
                gs.clusterCount = g.clusterCount;
                for (std::uint32_t k = 0; k < g.clusterCount; ++k) {
                    const std::uint32_t ci = g.clusterOffset + k;
                    const auto& rec = encodedClusters[ci];
                    auto& cs = dst.clusterSpans[ci];
                    cs.wordOffset = static_cast<std::uint32_t>(dst.payloadWords.size());
                    cs.wordCount = static_cast<std::uint32_t>(rec.size());
                    dst.payloadWords.insert(dst.payloadWords.end(), rec.begin(), rec.end());
                }
                gs.wordCount = static_cast<std::uint32_t>(dst.payloadWords.size()) - gs.wordOffset;
            }
        };
        packPhase(true);
        dst.pinnedWordCount = static_cast<std::uint32_t>(dst.payloadWords.size());
        packPhase(false);

        if (outConeStats) *outConeStats = coneStats;
        outV2 = std::move(dst);
        return true;
    }

    bool WriteSnanV2Bytes(const SnanV2EncodedAsset& asset,
                          std::vector<std::uint8_t>& outBytes,
                          std::string* outError)
    {
        outBytes.clear();

        // Build unified string table (MATL + optional TESS heightmap paths + optional SKIN bone names).
        std::string strTable;
        auto appendStr = [&](const std::string& s, std::uint32_t& off, std::uint32_t& len) {
            off = static_cast<std::uint32_t>(strTable.size());
            len = static_cast<std::uint32_t>(s.size());
            strTable.append(s);
        };

        std::vector<SnanV2DiskMaterial> diskMats;
        diskMats.reserve(asset.metadata.materials.size());
        for (const auto& m : asset.metadata.materials) {
            SnanV2DiskMaterial dm{};
            dm.flags = m.flags;
            dm.alphaThreshold = m.alphaThreshold;
            std::memcpy(dm.baseColor, m.baseColor, sizeof(dm.baseColor));
            dm.specularStrength = m.specularStrength;
            dm.glossiness = m.glossiness;
            dm.emissiveMultiple = m.emissiveMultiple;
            appendStr(m.diffusePath, dm.diffuseOffset, dm.diffuseLength);
            appendStr(m.normalPath, dm.normalOffset, dm.normalLength);
            appendStr(m.maskOrGlowPath, dm.maskOffset, dm.maskLength);
            appendStr(m.envMapPath, dm.envOffset, dm.envLength);
            diskMats.push_back(dm);
        }

        // Pre-serialize optional extension payloads so string table is finalized before STRT is written.
        std::vector<std::uint8_t> voxlPayload, tessPayload, partPayload, skinPayload, snbcPayload, rawgPayload;

        if (asset.hasSnbc) {
            SnanV2SnbcHeader sh{};
            sh.magic = kBitstreamMagic;
            sh.version = 1u;
            sh.groupCount = static_cast<std::uint32_t>(asset.metadata.groups.size());
            sh.clusterCount = static_cast<std::uint32_t>(asset.metadata.clusters.size());
            sh.pinnedGroupCount = asset.pinnedRootGroupCount;
            sh.pinnedWordCount = asset.pinnedWordCount;
            sh.totalPayloadWords = static_cast<std::uint32_t>(asset.payloadWords.size());
            sh.flags = kSnanV2SnbcFlagPinnedPrefix;
            sh.pinnedKeptError = asset.pinnedKeptError;
            AppendBytes(snbcPayload, sh);
            AppendVecBytes(snbcPayload, asset.groupSpans);
            AppendVecBytes(snbcPayload, asset.clusterSpans);
            AppendZeroPad16(snbcPayload);
            AppendVecBytes(snbcPayload, asset.payloadWords);
        }

        if (asset.hasRawGeom) {
            SnanV2RawGeomHeader rh{};
            rh.version = 1u;
            rh.vertexCount = static_cast<std::uint32_t>(asset.metadata.vertices.size());
            rh.triangleCount = static_cast<std::uint32_t>(asset.metadata.packedTriangles.size());
            AppendBytes(rawgPayload, rh);
            AppendVecBytes(rawgPayload, asset.metadata.vertices);
            AppendVecBytes(rawgPayload, asset.metadata.packedTriangles);
        }

        if (asset.extensions.voxel.has_value()) {
            const auto& v = *asset.extensions.voxel;
            SnanV2VoxelHeader vh{};
            vh.version = 1u;
            vh.nodeCount = static_cast<std::uint32_t>(v.nodes.size());
            vh.cellPayloadCount = static_cast<std::uint32_t>(v.cells.size());
            AppendBytes(voxlPayload, vh);
            AppendVecBytes(voxlPayload, v.nodes);
            AppendVecBytes(voxlPayload, v.cells);
        }

        if (asset.extensions.tess.has_value()) {
            const auto& t = *asset.extensions.tess;
            SnanV2TessHeader th{};
            th.version = 1u;
            th.clusterCount = static_cast<std::uint32_t>(t.clusters.size());
            th.heightmapCount = static_cast<std::uint32_t>(t.heightmaps.size());
            th.edgeFlagWordCount = static_cast<std::uint32_t>(t.edgeFlagWords.size());
            std::vector<SnanV2HeightmapRef> refs;
            refs.reserve(t.heightmaps.size());
            for (const auto& h : t.heightmaps) {
                SnanV2HeightmapRef r{};
                appendStr(h.path, r.pathStringOffset, r.pathStringLength);
                r.displacementScale = h.displacementScale;
                r.displacementBias = h.displacementBias;
                r.materialIndex = h.materialIndex;
                r.texWidth = h.texWidth;
                r.texHeight = h.texHeight;
                r.flags = h.flags;
                refs.push_back(r);
            }
            AppendBytes(tessPayload, th);
            AppendVecBytes(tessPayload, refs);
            AppendVecBytes(tessPayload, t.clusters);
            AppendVecBytes(tessPayload, t.edgeFlagWords);
        }

        if (asset.extensions.part.has_value()) {
            const auto& p = *asset.extensions.part;
            const std::size_t expectedMapCount = p.mappingMode == 0u ? asset.metadata.clusters.size()
                                                                     : asset.metadata.groups.size();
            if (p.mappingMode > 1u || p.partIndices.size() != expectedMapCount) {
                SetError(outError, "PART partIndices size does not match mappingMode target count.");
                return false;
            }
            SnanV2PartHeader ph{};
            ph.version = 1u;
            ph.partCount = static_cast<std::uint32_t>(p.parts.size());
            ph.mappingMode = p.mappingMode;
            const std::size_t pairCount = (p.partIndices.size() + 1u) / 2u;
            std::vector<std::uint32_t> pairs(pairCount, 0xFFFFFFFFu);
            for (std::size_t i = 0; i < p.partIndices.size(); ++i) {
                if ((i & 1u) == 0u) {
                    pairs[i >> 1u] = (pairs[i >> 1u] & 0xFFFF0000u) | static_cast<std::uint32_t>(p.partIndices[i]);
                } else {
                    pairs[i >> 1u] = (pairs[i >> 1u] & 0x0000FFFFu) | (static_cast<std::uint32_t>(p.partIndices[i]) << 16u);
                }
            }
            AppendBytes(partPayload, ph);
            AppendVecBytes(partPayload, p.parts);
            AppendVecBytes(partPayload, pairs);
        }

        if (asset.extensions.skin.has_value()) {
            const auto& s = *asset.extensions.skin;
            SnanV2SkinHeader sh{};
            sh.version = 1u;
            sh.sourceNifVertexCount = s.sourceNifVertexCount;
            sh.boneCount = static_cast<std::uint32_t>(s.bones.size());
            sh.maxInfluencesPerVertex = s.maxInfluencesPerVertex;
            sh.clusterCount = static_cast<std::uint32_t>(s.clusters.size());
            sh.influenceWordCount = static_cast<std::uint32_t>(s.influenceWords.size());
            sh.sourceRemapCount = static_cast<std::uint32_t>(s.sourceRemap.size());
            sh.flags = s.sourceRemap.empty() ? 0u : 1u;
            std::vector<SnanV2BoneRecord> diskBones;
            diskBones.reserve(s.bones.size());
            for (const auto& b : s.bones) {
                SnanV2BoneRecord db{};
                appendStr(b.name, db.nameStringOffset, db.nameStringLength);
                db.parentBoneIndex = b.parentBoneIndex;
                std::memcpy(db.invBindMatrix3x4, b.invBindMatrix3x4, sizeof(db.invBindMatrix3x4));
                std::memcpy(db.boneBoundSphere, b.boneBoundSphere, sizeof(db.boneBoundSphere));
                diskBones.push_back(db);
            }
            AppendBytes(skinPayload, sh);
            AppendVecBytes(skinPayload, diskBones);
            AppendVecBytes(skinPayload, s.clusters);
            AppendVecBytes(skinPayload, s.influenceWords);
            AppendVecBytes(skinPayload, s.sourceRemap);
        }

        if (strTable.size() > kSnanV2MaxStringTableBytes) {
            SetError(outError, "STRT exceeds 16 MiB limit.");
            return false;
        }

        struct PendingSec
        {
            SnanV2SectionEntry entry{};
            const void* data = nullptr;
        };
        std::vector<PendingSec> sections;
        auto pushSec = [&](std::uint32_t cc, std::uint16_t flags, std::uint32_t count, std::uint32_t stride,
                           const void* data, std::uint64_t byteSize) {
            PendingSec ps{};
            ps.entry.fourCC = cc;
            ps.entry.version = 1u;
            ps.entry.flags = flags;
            ps.entry.byteSize = byteSize;
            ps.entry.itemCount = count;
            ps.entry.itemStride = stride;
            ps.data = data;
            sections.push_back(ps);
        };

        pushSec(kFourCC_SUBM, kSnanV2SectionRequired, static_cast<std::uint32_t>(asset.metadata.submeshes.size()),
                sizeof(SnanSubmeshRecord), asset.metadata.submeshes.data(),
                static_cast<std::uint64_t>(asset.metadata.submeshes.size()) * sizeof(SnanSubmeshRecord));
        pushSec(kFourCC_MATL, kSnanV2SectionRequired, static_cast<std::uint32_t>(diskMats.size()),
                sizeof(SnanV2DiskMaterial), diskMats.data(),
                static_cast<std::uint64_t>(diskMats.size()) * sizeof(SnanV2DiskMaterial));
        pushSec(kFourCC_STRT, kSnanV2SectionRequired, static_cast<std::uint32_t>(strTable.size()),
                1u, strTable.data(), strTable.size());
        pushSec(kFourCC_GRPS, kSnanV2SectionRequired, static_cast<std::uint32_t>(asset.metadata.groups.size()),
                sizeof(SnanGpuGroup), asset.metadata.groups.data(),
                static_cast<std::uint64_t>(asset.metadata.groups.size()) * sizeof(SnanGpuGroup));
        pushSec(kFourCC_CLST, kSnanV2SectionRequired, static_cast<std::uint32_t>(asset.metadata.clusters.size()),
                sizeof(SnanGpuCluster), asset.metadata.clusters.data(),
                static_cast<std::uint64_t>(asset.metadata.clusters.size()) * sizeof(SnanGpuCluster));
        pushSec(kFourCC_BVHN, kSnanV2SectionRequired, static_cast<std::uint32_t>(asset.metadata.bvhNodes.size()),
                sizeof(SnanGpuBvhNode), asset.metadata.bvhNodes.data(),
                static_cast<std::uint64_t>(asset.metadata.bvhNodes.size()) * sizeof(SnanGpuBvhNode));
        if (asset.hasSnbc) {
            pushSec(kFourCC_SNBC, kSnanV2SectionRequired, static_cast<std::uint32_t>(asset.metadata.clusters.size()),
                    0u, snbcPayload.data(), snbcPayload.size());
        }
        if (asset.hasRawGeom) {
            pushSec(kFourCC_RAWG, kSnanV2SectionOptional, static_cast<std::uint32_t>(asset.metadata.vertices.size()),
                    0u, rawgPayload.data(), rawgPayload.size());
        }
        if (asset.extensions.voxel.has_value()) {
            pushSec(kFourCC_VOXL, kSnanV2SectionOptional, static_cast<std::uint32_t>(asset.extensions.voxel->nodes.size()),
                    0u, voxlPayload.data(), voxlPayload.size());
        }
        if (asset.extensions.tess.has_value()) {
            pushSec(kFourCC_TESS, kSnanV2SectionOptional, static_cast<std::uint32_t>(asset.extensions.tess->clusters.size()),
                    0u, tessPayload.data(), tessPayload.size());
        }
        if (asset.extensions.part.has_value()) {
            pushSec(kFourCC_PART, kSnanV2SectionOptional, static_cast<std::uint32_t>(asset.extensions.part->parts.size()),
                    0u, partPayload.data(), partPayload.size());
        }
        if (asset.extensions.skin.has_value()) {
            pushSec(kFourCC_SKIN, kSnanV2SectionOptional, static_cast<std::uint32_t>(asset.extensions.skin->clusters.size()),
                    0u, skinPayload.data(), skinPayload.size());
        }

        const bool anyOpt = asset.hasRawGeom || asset.extensions.AnyPresent();
        std::uint32_t flags = asset.containerFlags & ~kSnanV2FlagHasOptionalSections;
        if (anyOpt) flags |= kSnanV2FlagHasOptionalSections;

        std::uint64_t offset = AlignUp16(kSnanV2HeaderSize + static_cast<std::uint64_t>(sections.size()) * sizeof(SnanV2SectionEntry));
        for (auto& s : sections) {
            s.entry.byteOffset = offset;
            offset = AlignUp16(offset + s.entry.byteSize);
        }

        SnanV2FileHeader hdr{};
        hdr.magic = kSnanMagic;
        hdr.version = kSnanV2Version;
        hdr.headerSize = kSnanV2HeaderSize;
        hdr.containerFlags = flags;
        hdr.assetFlags = asset.metadata.flags;
        hdr.posExp = asset.posExp;
        hdr.snbcProfile = asset.hasSnbc ? asset.snbcProfile : kSnanV2ProfileNone;
        hdr.sectionCount = static_cast<std::uint16_t>(sections.size());
        hdr.submeshCount = static_cast<std::uint32_t>(asset.metadata.submeshes.size());
        hdr.materialCount = static_cast<std::uint32_t>(diskMats.size());
        hdr.groupCount = static_cast<std::uint32_t>(asset.metadata.groups.size());
        hdr.clusterCount = static_cast<std::uint32_t>(asset.metadata.clusters.size());
        hdr.bvhNodeCount = static_cast<std::uint32_t>(asset.metadata.bvhNodes.size());
        hdr.decodedVertexCount = asset.decodedVertexCount;
        hdr.decodedTriangleCount = asset.decodedTriangleCount;
        hdr.pinnedRootGroupCount = asset.pinnedRootGroupCount;
        hdr.pinnedRootClusterCount = asset.pinnedRootClusterCount;
        hdr.reserved0 = 0u;
        hdr.sectionDirOffset = kSnanV2HeaderSize;
        hdr.totalFileBytes = offset;
        hdr.sourceHash = asset.metadata.sourceHash;
        std::memcpy(hdr.aabbMin, asset.metadata.aabbMin, sizeof(hdr.aabbMin));
        std::memcpy(hdr.aabbMax, asset.metadata.aabbMax, sizeof(hdr.aabbMax));
        std::memcpy(hdr.boundingSphere, asset.metadata.boundingSphere, sizeof(hdr.boundingSphere));

        outBytes.reserve(static_cast<std::size_t>(offset));
        AppendBytes(outBytes, hdr);
        for (const auto& s : sections) {
            AppendBytes(outBytes, s.entry);
        }
        AppendZeroPad16(outBytes);
        for (const auto& s : sections) {
            if (s.entry.byteSize > 0u) {
                const auto* p = static_cast<const std::uint8_t*>(s.data);
                outBytes.insert(outBytes.end(), p, p + static_cast<std::size_t>(s.entry.byteSize));
            }
            AppendZeroPad16(outBytes);
        }

        // Strict fail-closed self-validation before returning serialized bytes.
        if (!ValidateSnanV2Bytes(outBytes, nullptr, outError)) {
            outBytes.clear();
            return false;
        }
        return true;
    }

    bool SaveSnanV2File(const std::filesystem::path& path,
                        const SnanV2EncodedAsset& asset,
                        std::string* outError)
    {
        std::vector<std::uint8_t> bytes;
        if (!WriteSnanV2Bytes(asset, bytes, outError)) {
            return false;
        }
        std::error_code ec;
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path(), ec);
        }
        auto tmp = path;
        tmp += L"." + std::to_wstring(std::random_device{}()) + L".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) {
                SetError(outError, "Failed to open temporary .snan v2 file: " + tmp.string());
                return false;
            }
            if (!bytes.empty()) {
                out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            }
            out.flush();
            out.close();
            if (!out) {
                std::filesystem::remove(tmp, ec);
                SetError(outError, "Failed flushing/closing temporary .snan v2 file: " + tmp.string());
                return false;
            }
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            SetError(outError, "Failed atomically renaming temporary .snan v2 file to: " + path.string());
            return false;
        }
        return true;
    }

    bool ValidateSnanV2Bytes(std::span<const std::uint8_t> bytes,
                             SnanV2FileHeader* outHeader,
                             std::string* outError)
    {
        return ParseCoreAndValidate(bytes, nullptr, outHeader, outError);
    }

    bool LoadSnanV2Bytes(std::span<const std::uint8_t> bytes,
                         SnanV2EncodedAsset& outV2,
                         std::string* outError)
    {
        outV2 = SnanV2EncodedAsset{};
        return ParseCoreAndValidate(bytes, &outV2, nullptr, outError);
    }

    bool LoadSnanV2File(const std::filesystem::path& path,
                        SnanV2EncodedAsset& outV2,
                        std::string* outError)
    {
        outV2 = SnanV2EncodedAsset{};
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) {
            SetError(outError, "Failed to open .snan v2 file: " + path.string());
            return false;
        }
        const auto pos = in.tellg();
        if (pos < 0 || static_cast<std::uint64_t>(pos) > (512ull << 20u)) {
            SetError(outError, "Invalid or oversized .snan v2 file: " + path.string());
            return false;
        }
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(pos));
        in.seekg(0, std::ios::beg);
        if (!bytes.empty() && !in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
            SetError(outError, "Failed reading .snan v2 file: " + path.string());
            return false;
        }
        return LoadSnanV2Bytes(bytes, outV2, outError);
    }

    bool DecodeSnanV2ToAsset(const SnanV2EncodedAsset& v2,
                             SnanAsset& outAsset,
                             const BitstreamCanopyParams* canopy,
                             std::string* outError)
    {
        outAsset = SnanAsset{};
        outAsset.flags = v2.metadata.flags;
        outAsset.sourceHash = v2.metadata.sourceHash;
        std::memcpy(outAsset.aabbMin, v2.metadata.aabbMin, sizeof(outAsset.aabbMin));
        std::memcpy(outAsset.aabbMax, v2.metadata.aabbMax, sizeof(outAsset.aabbMax));
        std::memcpy(outAsset.boundingSphere, v2.metadata.boundingSphere, sizeof(outAsset.boundingSphere));
        outAsset.submeshes = v2.metadata.submeshes;
        outAsset.materials = v2.metadata.materials;
        outAsset.groups = v2.metadata.groups;
        outAsset.clusters = v2.metadata.clusters;
        outAsset.bvhNodes = v2.metadata.bvhNodes;

        if (v2.hasRawGeom && !v2.hasSnbc) {
            outAsset.vertices = v2.metadata.vertices;
            outAsset.packedTriangles = v2.metadata.packedTriangles;
            const auto val = ValidateSnanAsset(outAsset);
            if (!val.ok) {
                SetError(outError, val.error);
                return false;
            }
            return true;
        }
        if (!v2.hasSnbc) {
            return v2.metadata.clusters.empty();
        }
        if (v2.clusterSpans.size() != outAsset.clusters.size()) {
            SetError(outError, "SNBC clusterSpans count mismatch.");
            return false;
        }

        outAsset.vertices.reserve(v2.decodedVertexCount);
        outAsset.packedTriangles.reserve(v2.decodedTriangleCount);
        std::vector<SnanGpuVertex> decV;
        std::vector<std::uint32_t> decT;
        for (std::size_t ci = 0; ci < outAsset.clusters.size(); ++ci) {
            auto& c = outAsset.clusters[ci];
            const auto& cs = v2.clusterSpans[ci];
            if (static_cast<std::uint64_t>(cs.wordOffset) + cs.wordCount > v2.payloadWords.size()) {
                SetError(outError, "SNBC clusterSpan out of payloadWords bounds.");
                return false;
            }
            const auto rec = std::span<const std::uint32_t>(v2.payloadWords).subspan(cs.wordOffset, cs.wordCount);
            if (!DecodeClusterBitstream(rec, decV, decT, canopy, outError)) {
                return false;
            }
            if (decV.size() != UnpackClusterVertexCount(c.packedCounts) ||
                decT.size() != UnpackClusterTriangleCount(c.packedCounts)) {
                SetError(outError, "Decoded cluster counts mismatch CLST packedCounts.");
                return false;
            }
            c.vertexOffset = static_cast<std::uint32_t>(outAsset.vertices.size());
            c.triangleOffset = static_cast<std::uint32_t>(outAsset.packedTriangles.size());
            outAsset.vertices.insert(outAsset.vertices.end(), decV.begin(), decV.end());
            outAsset.packedTriangles.insert(outAsset.packedTriangles.end(), decT.begin(), decT.end());
        }
        const auto val = ValidateSnanAsset(outAsset);
        if (!val.ok) {
            SetError(outError, "Decoded .snan v2 failed ValidateSnanAsset: " + val.error);
            return false;
        }
        return true;
    }

    bool LoadSnanV2AsAsset(const std::filesystem::path& path,
                           SnanAsset& outAsset,
                           std::string* outError)
    {
        SnanV2EncodedAsset v2;
        if (!LoadSnanV2File(path, v2, outError)) {
            return false;
        }
        return DecodeSnanV2ToAsset(v2, outAsset, nullptr, outError);
    }

    bool LoadSnanV2MetadataAndRoots(const std::filesystem::path& path,
                                    SnanV2PartialAsset& outPartial,
                                    float maxAcceptedKeptError,
                                    std::string* outError)
    {
        outPartial = SnanV2PartialAsset{};
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) {
            SetError(outError, "Failed to open .snan v2 file: " + path.string());
            return false;
        }
        const auto pos = in.tellg();
        if (pos < static_cast<std::streamoff>(kSnanV2HeaderSize)) {
            SetError(outError, "Truncated .snan v2 file.");
            return false;
        }
        const auto fileBytes = static_cast<std::uint64_t>(pos);
        if (fileBytes > (512ull << 20u)) {
            SetError(outError, "Oversized .snan v2 file.");
            return false;
        }

        std::uint64_t bytesRead = 0ull;
        auto readAt = [&](std::uint64_t off, void* dst, std::uint64_t len) -> bool {
            if (len == 0ull) return true;
            if (off > fileBytes || len > fileBytes - off) return false;
            in.seekg(static_cast<std::streamoff>(off), std::ios::beg);
            if (!in.read(static_cast<char*>(dst), static_cast<std::streamsize>(len))) return false;
            bytesRead += len;
            return true;
        };

        SnanV2FileHeader hdr{};
        if (!readAt(0u, &hdr, sizeof(hdr))) {
            SetError(outError, "Failed reading .snan v2 header.");
            return false;
        }
        if (hdr.magic != kSnanMagic || hdr.version != kSnanV2Version ||
            hdr.headerSize != kSnanV2HeaderSize || hdr.sectionDirOffset != kSnanV2HeaderSize ||
            hdr.reserved0 != 0u || (hdr.containerFlags & ~kSnanV2FlagKnownMask) != 0u ||
            hdr.totalFileBytes != fileBytes ||
            hdr.sectionCount == 0u || hdr.sectionCount > kSnanV2MaxSections ||
            hdr.submeshCount > kSnanV2MaxSubmeshes || hdr.materialCount > kSnanV2MaxMaterials ||
            hdr.groupCount > kSnanV2MaxGroups || hdr.clusterCount > kSnanV2MaxClusters ||
            hdr.bvhNodeCount > kSnanV2MaxBvhNodes ||
            hdr.pinnedRootGroupCount > hdr.groupCount || hdr.pinnedRootClusterCount > hdr.clusterCount ||
            !FiniteAabb(hdr.aabbMin, hdr.aabbMax) || !FiniteSphere(hdr.boundingSphere, hdr.boundingSphere[3])) {
            SetError(outError, "Invalid .snan v2 header.");
            return false;
        }
        const bool snappedFlag = (hdr.containerFlags & kSnanV2FlagSnappedPositions) != 0u;
        const bool conesFlag = (hdr.containerFlags & kSnanV2FlagRecomputedSnappedCones) != 0u;
        if (conesFlag && !snappedFlag) {
            SetError(outError, "RecomputedSnappedCones flag requires SnappedPositions flag.");
            return false;
        }
        if (snappedFlag) {
            if (hdr.posExp < kBitstreamMinPosExp || hdr.posExp > kBitstreamMaxPosExp) {
                SetError(outError, "Header posExp out of [-24, +24].");
                return false;
            }
        } else if (hdr.posExp != 0) {
            SetError(outError, "Header posExp must be 0 when SnappedPositions flag is clear.");
            return false;
        }
        if (hdr.snbcProfile != kSnanV2ProfileHighPrecision &&
            hdr.snbcProfile != kSnanV2ProfileBalanced &&
            hdr.snbcProfile != kSnanV2ProfileNone) {
            SetError(outError, "Invalid snbcProfile in .snan v2 header.");
            return false;
        }

        const std::uint64_t dirBytes = static_cast<std::uint64_t>(hdr.sectionCount) * sizeof(SnanV2SectionEntry);
        std::vector<SnanV2SectionEntry> dir(hdr.sectionCount);
        if (!readAt(hdr.sectionDirOffset, dir.data(), dirBytes)) {
            SetError(outError, "Failed reading .snan v2 section directory.");
            return false;
        }

        std::unordered_set<std::uint32_t> seenFourCC;
        const std::uint64_t dirEnd = hdr.sectionDirOffset + dirBytes;
        std::uint64_t expectedOffset = AlignUp16(dirEnd);
        for (const auto& e : dir) {
            if (!seenFourCC.insert(e.fourCC).second ||
                (e.flags & ~static_cast<std::uint16_t>(kSnanV2SectionRequired)) != 0u ||
                (e.byteOffset & 15ull) != 0ull || e.byteOffset != expectedOffset) {
                SetError(outError, "Invalid .snan v2 section directory.");
                return false;
            }
            std::uint64_t secEnd = 0ull;
            if (!CheckedAdd(e.byteOffset, e.byteSize, fileBytes, secEnd)) {
                SetError(outError, "Section range exceeds file size.");
                return false;
            }
            expectedOffset = AlignUp16(secEnd);
            if (expectedOffset > fileBytes) {
                SetError(outError, "Aligned section end exceeds file size.");
                return false;
            }
            const bool recognized =
                e.fourCC == kFourCC_SUBM || e.fourCC == kFourCC_MATL || e.fourCC == kFourCC_STRT ||
                e.fourCC == kFourCC_GRPS || e.fourCC == kFourCC_CLST || e.fourCC == kFourCC_BVHN ||
                e.fourCC == kFourCC_SNBC || e.fourCC == kFourCC_RAWG || e.fourCC == kFourCC_VOXL ||
                e.fourCC == kFourCC_TESS || e.fourCC == kFourCC_PART || e.fourCC == kFourCC_SKIN;
            if (!recognized && (e.flags & kSnanV2SectionRequired) != 0u) {
                SetError(outError, "Unrecognized required section in .snan v2.");
                return false;
            }
            if (recognized && e.version != 1u) {
                SetError(outError, "Unsupported section version in .snan v2.");
                return false;
            }
        }
        if (expectedOffset != fileBytes) {
            SetError(outError, "Trailing bytes in .snan v2 file.");
            return false;
        }

        auto findSec = [&](std::uint32_t cc) -> const SnanV2SectionEntry* {
            for (const auto& e : dir) if (e.fourCC == cc) return &e;
            return nullptr;
        };
        const auto* submSec = findSec(kFourCC_SUBM);
        const auto* matlSec = findSec(kFourCC_MATL);
        const auto* strtSec = findSec(kFourCC_STRT);
        const auto* grpsSec = findSec(kFourCC_GRPS);
        const auto* clstSec = findSec(kFourCC_CLST);
        const auto* bvhnSec = findSec(kFourCC_BVHN);
        const auto* snbcSec = findSec(kFourCC_SNBC);
        const auto* rawgSec = findSec(kFourCC_RAWG);
        if (!submSec || !matlSec || !strtSec || !grpsSec || !clstSec || !bvhnSec) {
            SetError(outError, "Missing required core section in .snan v2 file.");
            return false;
        }
        if (rawgSec) {
            SetError(outError, "Partial .snan v2 loader does not support RAWG sections.");
            return false;
        }
        if (hdr.clusterCount > 0u && !snbcSec) {
            SetError(outError, "Non-empty partial .snan v2 file requires SNBC section.");
            return false;
        }
        if (snbcSec) {
            if (!snappedFlag || hdr.snbcProfile == kSnanV2ProfileNone) {
                SetError(outError, "SNBC section requires SnappedPositions flag and valid snbcProfile.");
                return false;
            }
        } else if (hdr.snbcProfile != kSnanV2ProfileNone) {
            SetError(outError, "snbcProfile must be 0xFF when SNBC section is absent.");
            return false;
        }
        bool hasOptional = false;
        for (const auto& e : dir) {
            if (e.fourCC != kFourCC_SUBM && e.fourCC != kFourCC_MATL && e.fourCC != kFourCC_STRT &&
                e.fourCC != kFourCC_GRPS && e.fourCC != kFourCC_CLST && e.fourCC != kFourCC_BVHN &&
                e.fourCC != kFourCC_SNBC) {
                hasOptional = true;
                break;
            }
        }
        if (((hdr.containerFlags & kSnanV2FlagHasOptionalSections) != 0u) != hasOptional) {
            SetError(outError, "Header HasOptionalSections flag disagrees with directory contents.");
            return false;
        }
        if (strtSec->itemStride != 1u || strtSec->byteSize != strtSec->itemCount ||
            strtSec->byteSize > kSnanV2MaxStringTableBytes) {
            SetError(outError, "Invalid STRT section.");
            return false;
        }

        SnanV2SnbcHeader sh{};
        std::uint64_t gBytes = 0, cBytes = 0, off1 = 0, tablesEnd = 0, payloadOff = 0, payloadBytes = 0, total = 0;
        std::uint64_t snbcPayloadFileOffset = 0ull;
        std::uint64_t pinnedBytes = 0ull;
        std::uint64_t pinnedEndOffset = dirEnd;
        if (snbcSec) {
            if (snbcSec->itemStride != 0u || snbcSec->itemCount != hdr.clusterCount ||
                snbcSec->byteSize < sizeof(SnanV2SnbcHeader)) {
                SetError(outError, "Invalid SNBC section header.");
                return false;
            }
            if (!readAt(snbcSec->byteOffset, &sh, sizeof(sh))) {
                SetError(outError, "Failed reading SNBC header.");
                return false;
            }
            if (sh.magic != kBitstreamMagic || sh.version != 1u ||
                sh.groupCount != hdr.groupCount || sh.clusterCount != hdr.clusterCount ||
                sh.pinnedGroupCount != hdr.pinnedRootGroupCount ||
                sh.pinnedWordCount > sh.totalPayloadWords ||
                sh.flags != kSnanV2SnbcFlagPinnedPrefix ||
                !std::isfinite(sh.pinnedKeptError) || sh.pinnedKeptError < 0.0f ||
                sh.reserved[0] != 0u || sh.reserved[1] != 0u || sh.reserved[2] != 0u) {
                SetError(outError, "Invalid SnanV2SnbcHeader.");
                return false;
            }
            if (sh.pinnedKeptError > maxAcceptedKeptError) {
                SetError(outError, "SNBC pinnedKeptError exceeds runtime maxAcceptedKeptError (missing kept groups).");
                return false;
            }
            if (!CheckedMul(sh.groupCount, sizeof(SnanV2SnbcGroupSpan), snbcSec->byteSize, gBytes) ||
                !CheckedMul(sh.clusterCount, sizeof(SnanV2SnbcClusterSpan), snbcSec->byteSize, cBytes) ||
                !CheckedAdd(sizeof(SnanV2SnbcHeader), gBytes, snbcSec->byteSize, off1) ||
                !CheckedAdd(off1, cBytes, snbcSec->byteSize, tablesEnd)) {
                SetError(outError, "SNBC table sizes overflow.");
                return false;
            }
            payloadOff = AlignUp16(tablesEnd);
            if (payloadOff > snbcSec->byteSize ||
                !CheckedMul(sh.totalPayloadWords, sizeof(std::uint32_t), snbcSec->byteSize, payloadBytes) ||
                !CheckedAdd(payloadOff, payloadBytes, snbcSec->byteSize, total) ||
                total != snbcSec->byteSize) {
                SetError(outError, "SNBC byteSize mismatch.");
                return false;
            }
            snbcPayloadFileOffset = snbcSec->byteOffset + payloadOff;
            pinnedBytes = static_cast<std::uint64_t>(sh.pinnedWordCount) * sizeof(std::uint32_t);
            pinnedEndOffset = snbcPayloadFileOffset + pinnedBytes;
        }

        // Fast contiguous-read path when all 6 core sections precede SNBC (or no SNBC on empty asset).
        const bool canonicalCorePrefix =
            snbcSec != nullptr &&
            submSec->byteOffset + submSec->byteSize <= snbcSec->byteOffset &&
            matlSec->byteOffset + matlSec->byteSize <= snbcSec->byteOffset &&
            strtSec->byteOffset + strtSec->byteSize <= snbcSec->byteOffset &&
            grpsSec->byteOffset + grpsSec->byteSize <= snbcSec->byteOffset &&
            clstSec->byteOffset + clstSec->byteSize <= snbcSec->byteOffset &&
            bvhnSec->byteOffset + bvhnSec->byteSize <= snbcSec->byteOffset &&
            snbcSec->byteOffset >= dirEnd &&
            pinnedEndOffset >= snbcSec->byteOffset + sizeof(sh);

        std::vector<std::uint8_t> corePrefixBuf;
        std::vector<std::uint8_t> snbcPinnedBuf;
        const std::uint64_t snbcBodyStart = snbcSec ? (snbcSec->byteOffset + sizeof(sh)) : 0ull;
        if (canonicalCorePrefix) {
            corePrefixBuf.resize(static_cast<std::size_t>(snbcSec->byteOffset - dirEnd));
            snbcPinnedBuf.resize(static_cast<std::size_t>(pinnedEndOffset - snbcBodyStart));
            if (!readAt(dirEnd, corePrefixBuf.data(), corePrefixBuf.size()) ||
                !readAt(snbcBodyStart, snbcPinnedBuf.data(), snbcPinnedBuf.size())) {
                SetError(outError, "Failed reading contiguous .snan v2 metadata and pinned SNBC prefix.");
                return false;
            }
        }

        auto readSlice = [&](std::uint64_t off, void* dst, std::uint64_t len) -> bool {
            if (len == 0ull) return true;
            if (canonicalCorePrefix) {
                if (off >= dirEnd && off <= snbcSec->byteOffset && len <= snbcSec->byteOffset - off) {
                    std::memcpy(dst, corePrefixBuf.data() + static_cast<std::size_t>(off - dirEnd), static_cast<std::size_t>(len));
                    return true;
                }
                if (off >= snbcBodyStart && off <= pinnedEndOffset && len <= pinnedEndOffset - off) {
                    std::memcpy(dst, snbcPinnedBuf.data() + static_cast<std::size_t>(off - snbcBodyStart), static_cast<std::size_t>(len));
                    return true;
                }
            }
            return readAt(off, dst, len);
        };

        // Strictly verify EVERY inter-section alignment pad (0..15 B each) on BOTH canonical and reordered paths!
        auto verifyZeroPad = [&](std::uint64_t padStart, std::uint64_t padEnd, const char* errMsg) -> bool {
            if (padEnd <= padStart) return true;
            const std::uint64_t len = padEnd - padStart;
            if (len > 15ull) return false;
            std::uint8_t buf[16]{};
            if (!readSlice(padStart, buf, len)) {
                SetError(outError, errMsg);
                return false;
            }
            for (std::uint64_t i = 0; i < len; ++i) {
                if (buf[i] != 0u) {
                    SetError(outError, errMsg);
                    return false;
                }
            }
            return true;
        };
        if (!verifyZeroPad(dirEnd, AlignUp16(dirEnd), "Non-zero padding after section directory in partial load.")) {
            return false;
        }
        for (const auto& e : dir) {
            const std::uint64_t secEnd = e.byteOffset + e.byteSize;
            if (!verifyZeroPad(secEnd, AlignUp16(secEnd), "Non-zero inter-section padding in partial load.")) {
                return false;
            }
        }

        auto readFixed = [&]<typename T>(const SnanV2SectionEntry* sec, std::uint32_t expectedCount, std::vector<T>& dst) -> bool {
            std::uint64_t needBytes = 0ull;
            if (sec->itemCount != expectedCount || sec->itemStride != sizeof(T) ||
                !CheckedMul(expectedCount, sizeof(T), fileBytes, needBytes) || sec->byteSize != needBytes) {
                return false;
            }
            dst.resize(expectedCount);
            return readSlice(sec->byteOffset, dst.data(), needBytes);
        };

        SnanV2PartialAsset out;
        out.containerFlags = hdr.containerFlags;
        out.posExp = hdr.posExp;
        out.snbcProfile = hdr.snbcProfile;
        out.decodedVertexCount = hdr.decodedVertexCount;
        out.decodedTriangleCount = hdr.decodedTriangleCount;
        out.pinnedRootGroupCount = hdr.pinnedRootGroupCount;
        out.pinnedRootClusterCount = hdr.pinnedRootClusterCount;
        out.fileBytes = fileBytes;

        SnanAsset& meta = out.metadata;
        meta.flags = hdr.assetFlags;
        meta.sourceHash = hdr.sourceHash;
        std::memcpy(meta.aabbMin, hdr.aabbMin, sizeof(meta.aabbMin));
        std::memcpy(meta.aabbMax, hdr.aabbMax, sizeof(meta.aabbMax));
        std::memcpy(meta.boundingSphere, hdr.boundingSphere, sizeof(meta.boundingSphere));

        std::vector<SnanV2DiskMaterial> diskMats;
        std::string strTable(static_cast<std::size_t>(strtSec->byteSize), '\0');
        if (!readFixed(submSec, hdr.submeshCount, meta.submeshes) ||
            !readFixed(matlSec, hdr.materialCount, diskMats) ||
            !readSlice(strtSec->byteOffset, strTable.data(), strtSec->byteSize) ||
            !readFixed(grpsSec, hdr.groupCount, meta.groups) ||
            !readFixed(clstSec, hdr.clusterCount, meta.clusters) ||
            !readFixed(bvhnSec, hdr.bvhNodeCount, meta.bvhNodes)) {
            SetError(outError, "Failed reading core .snan v2 sections.");
            return false;
        }
        std::uint64_t totalExtractedStrings = 0ull;
        meta.materials.reserve(diskMats.size());
        for (const auto& dm : diskMats) {
            SnanMaterialRecord m{};
            m.flags = dm.flags;
            m.alphaThreshold = dm.alphaThreshold;
            std::memcpy(m.baseColor, dm.baseColor, sizeof(m.baseColor));
            m.specularStrength = dm.specularStrength;
            m.glossiness = dm.glossiness;
            m.emissiveMultiple = dm.emissiveMultiple;
            if (!ExtractString(strTable, dm.diffuseOffset, dm.diffuseLength, totalExtractedStrings, m.diffusePath) ||
                !ExtractString(strTable, dm.normalOffset, dm.normalLength, totalExtractedStrings, m.normalPath) ||
                !ExtractString(strTable, dm.maskOffset, dm.maskLength, totalExtractedStrings, m.maskOrGlowPath) ||
                !ExtractString(strTable, dm.envOffset, dm.envLength, totalExtractedStrings, m.envMapPath)) {
                SetError(outError, "Material string slice outside STRT or extracted string budget exceeded.");
                return false;
            }
            meta.materials.push_back(std::move(m));
        }

        const bool snbcOnly = (snbcSec != nullptr);
        const bool snbcWithoutCones = (snbcSec != nullptr && (hdr.containerFlags & kSnanV2FlagRecomputedSnappedCones) == 0u);
        if (!ValidateCoreMetadata(hdr, meta, snbcOnly, snbcWithoutCones, outError)) {
            return false;
        }

        // Validate every known optional extension section present (zero cost when absent -> 100% parity with full validator).
        for (const auto& e : dir) {
            if (e.fourCC == kFourCC_VOXL || e.fourCC == kFourCC_TESS ||
                e.fourCC == kFourCC_PART || e.fourCC == kFourCC_SKIN) {
                std::vector<std::uint8_t> optBuf(static_cast<std::size_t>(e.byteSize));
                if (!readSlice(e.byteOffset, optBuf.data(), e.byteSize)) {
                    SetError(outError, "Failed reading optional section in partial load.");
                    return false;
                }
                if (!ValidateOptionalSectionPayload(e.fourCC, e, optBuf, hdr, meta, strTable,
                                                    totalExtractedStrings, nullptr, outError)) {
                    return false;
                }
            }
        }

        if (!snbcSec) {
            // Valid empty asset (clusterCount == 0).
            if (!ValidateRealizablePinnedCounts(meta, hdr.pinnedRootGroupCount, hdr.pinnedRootClusterCount)) {
                SetError(outError, "Header pinned counts invalid on empty asset.");
                return false;
            }
            out.bytesRead = bytesRead;
            outPartial = std::move(out);
            return true;
        }

        out.pinnedKeptError = sh.pinnedKeptError;
        out.pinnedWordCount = sh.pinnedWordCount;
        out.totalPayloadWords = sh.totalPayloadWords;
        out.snbcPayloadFileOffset = snbcPayloadFileOffset;
        out.groupSpans.resize(sh.groupCount);
        out.clusterSpans.resize(sh.clusterCount);
        out.pinnedWords.resize(sh.pinnedWordCount);

        const std::uint64_t padLen = payloadOff - tablesEnd;
        std::uint8_t padBuf[16]{};
        if (!readSlice(snbcSec->byteOffset + sizeof(sh), out.groupSpans.data(), gBytes) ||
            !readSlice(snbcSec->byteOffset + off1, out.clusterSpans.data(), cBytes) ||
            (padLen > 0u && !readSlice(snbcSec->byteOffset + tablesEnd, padBuf, padLen)) ||
            !readSlice(out.snbcPayloadFileOffset, out.pinnedWords.data(), pinnedBytes)) {
            SetError(outError, "Failed reading SNBC tables or pinned prefix.");
            return false;
        }
        for (std::uint64_t i = 0; i < padLen; ++i) {
            if (padBuf[i] != 0u) {
                SetError(outError, "Non-zero internal SNBC table alignment padding.");
                return false;
            }
        }

        // Verify pinned set, span structure across all groups, and full Layer-1 bitstream validation on all pinned records.
        const auto pinned = ComputeSnanV2PinnedGroups(meta.groups, meta.clusters, sh.pinnedKeptError);
        std::uint32_t calcPinnedGroups = 0u, calcPinnedClusters = 0u;
        for (std::size_t gi = 0; gi < meta.groups.size(); ++gi) {
            if (pinned[gi]) {
                ++calcPinnedGroups;
                calcPinnedClusters += meta.groups[gi].clusterCount;
            }
        }
        if (calcPinnedGroups != hdr.pinnedRootGroupCount || calcPinnedClusters != hdr.pinnedRootClusterCount) {
            SetError(outError, "Pinned set count mismatch in partial load.");
            return false;
        }
        std::uint32_t cursor = 0u;
        auto checkSpans = [&](bool wantPinned, std::uint32_t expectedEnd) -> bool {
            for (std::size_t gi = 0; gi < meta.groups.size(); ++gi) {
                if ((pinned[gi] != 0u) != wantPinned) continue;
                const auto& grp = meta.groups[gi];
                const auto& gs = out.groupSpans[gi];
                if (gs.clusterOffset != grp.clusterOffset || gs.clusterCount != grp.clusterCount ||
                    gs.wordOffset != cursor) {
                    SetError(outError, "SNBC groupSpan mismatch in partial load.");
                    return false;
                }
                std::uint32_t grpCursor = cursor;
                for (std::uint32_t k = 0; k < grp.clusterCount; ++k) {
                    const std::uint32_t ci = grp.clusterOffset + k;
                    const auto& cs = out.clusterSpans[ci];
                    if (cs.wordOffset != grpCursor || cs.wordCount < kBitstreamFixedClusterHeaderWords ||
                        grpCursor > expectedEnd || cs.wordCount > expectedEnd - grpCursor) {
                        SetError(outError, "SNBC clusterSpan mismatch or out of phase bounds in partial load.");
                        return false;
                    }
                    if (wantPinned) {
                        const auto rec = std::span<const std::uint32_t>(out.pinnedWords).subspan(cs.wordOffset, cs.wordCount);
                        std::uint32_t vc = 0u, tc = 0u, cw = 0u;
                        if (!ValidateClusterBitstream(rec, &vc, &tc, &cw, outError) ||
                            cw != cs.wordCount ||
                            vc != UnpackClusterVertexCount(meta.clusters[ci].packedCounts) ||
                            tc != UnpackClusterTriangleCount(meta.clusters[ci].packedCounts) ||
                            static_cast<std::int8_t>((rec[0] >> 16u) & 0xFFu) != hdr.posExp) {
                            SetError(outError, "Pinned SNBC cluster failed validation in partial load.");
                            return false;
                        }
                    }
                    grpCursor += cs.wordCount;
                }
                if (grpCursor - cursor != gs.wordCount) {
                    SetError(outError, "SNBC groupSpan wordCount mismatch in partial load.");
                    return false;
                }
                cursor = grpCursor;
            }
            if (cursor != expectedEnd) {
                SetError(outError, "SNBC phase word cursor disagrees with pinnedWordCount/totalPayloadWords.");
                return false;
            }
            return true;
        };
        if (!checkSpans(true, sh.pinnedWordCount) || !checkSpans(false, sh.totalPayloadWords)) {
            return false;
        }

        out.bytesRead = bytesRead;
        outPartial = std::move(out);
        return true;
    }

    bool ProbeSnanFileVersion(const std::filesystem::path& path,
                              std::uint32_t& outVersion,
                              std::string* outError)
    {
        outVersion = 0u;
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            SetError(outError, "Failed to open file: " + path.string());
            return false;
        }
        std::uint32_t words[2]{};
        if (!in.read(reinterpret_cast<char*>(words), sizeof(words))) {
            SetError(outError, "Truncated .snan header: " + path.string());
            return false;
        }
        if (words[0] != kSnanMagic) {
            SetError(outError, "Invalid SNAN magic: " + path.string());
            return false;
        }
        if (words[1] != kSnanVersion && words[1] != kSnanV2Version) {
            SetError(outError, "Unsupported SNAN version: " + std::to_string(words[1]));
            return false;
        }
        outVersion = words[1];
        return true;
    }
} // namespace snan
