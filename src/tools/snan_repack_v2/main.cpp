#include "core/ClusterBitstreamCodec.h"
#include "core/Quantization.h"
#include "core/SnanFormat.h"
#include "core/SnanV2Format.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace snan;

namespace
{
struct PosKey
{
    std::uint32_t x, y, z;
    bool operator==(const PosKey&) const noexcept = default;
    auto operator<=>(const PosKey&) const noexcept = default;
};

struct PosKeyHash
{
    std::size_t operator()(const PosKey& k) const noexcept
    {
        std::uint64_t h = 14695981039346656037ull;
        auto mix = [&](std::uint32_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(k.x);
        mix(k.y);
        mix(k.z);
        return static_cast<std::size_t>(h);
    }
};

PosKey CanonicalFloat3Key(const float p[3]) noexcept
{
    auto norm = [](float f) noexcept -> std::uint32_t {
        if (f == 0.0f) return 0u; // unify -0.0f and +0.0f
        return std::bit_cast<std::uint32_t>(f);
    };
    return { norm(p[0]), norm(p[1]), norm(p[2]) };
}

// Winding-preserving canonical triangle key (cyclically rotates vertices so minimum PosKey comes first).
struct TriPosKey
{
    PosKey a, b, c;
    bool operator==(const TriPosKey&) const noexcept = default;
    auto operator<=>(const TriPosKey&) const noexcept = default;
};

TriPosKey CanonicalWindingTri(PosKey p0, PosKey p1, PosKey p2) noexcept
{
    TriPosKey r0{ p0, p1, p2 };
    TriPosKey r1{ p1, p2, p0 };
    TriPosKey r2{ p2, p0, p1 };
    TriPosKey best = r0;
    if (r1 < best) best = r1;
    if (r2 < best) best = r2;
    return best;
}

// Independent cone verifier with configurable apex tolerance (0.0 = strict, >0 = float-epsilon diagnostic).
bool VerifyConeWithTolerance(std::span<const SnanGpuVertex> verts,
                             std::span<const std::uint32_t> packedTris,
                             const float apex[3],
                             std::uint32_t packedCone,
                             double apexTol) noexcept
{
    const auto cutoffS8 = static_cast<std::int8_t>((packedCone >> 24u) & 0xFFu);
    if (cutoffS8 >= 127) return true;
    if (!std::isfinite(apex[0]) || !std::isfinite(apex[1]) || !std::isfinite(apex[2])) return false;
    const auto ax = static_cast<std::int8_t>(packedCone & 0xFFu);
    const auto ay = static_cast<std::int8_t>((packedCone >> 8u) & 0xFFu);
    const auto az = static_cast<std::int8_t>((packedCone >> 16u) & 0xFFu);
    const double qx = static_cast<double>(ax) / 127.0;
    const double qy = static_cast<double>(ay) / 127.0;
    const double qz = static_cast<double>(az) / 127.0;
    const double axisLen = std::sqrt(qx * qx + qy * qy + qz * qz);
    if (!(axisLen > 1e-7)) return false;
    const double hx = qx / axisLen, hy = qy / axisLen, hz = qz / axisLen;

    double minCos = 1.0;
    bool anyValid = false;
    for (const std::uint32_t tri : packedTris) {
        const std::uint32_t i0 = tri & 0xFFu;
        const std::uint32_t i1 = (tri >> 8u) & 0xFFu;
        const std::uint32_t i2 = (tri >> 16u) & 0xFFu;
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) return false;
        const double p0x = verts[i0].pos[0], p0y = verts[i0].pos[1], p0z = verts[i0].pos[2];
        const double p1x = verts[i1].pos[0], p1y = verts[i1].pos[1], p1z = verts[i1].pos[2];
        const double p2x = verts[i2].pos[0], p2y = verts[i2].pos[1], p2z = verts[i2].pos[2];
        const double e1x = p1x - p0x, e1y = p1y - p0y, e1z = p1z - p0z;
        const double e2x = p2x - p0x, e2y = p2y - p0y, e2z = p2z - p0z;
        const double cx = e1y * e2z - e1z * e2y;
        const double cy = e1z * e2x - e1x * e2z;
        const double cz = e1x * e2y - e1y * e2x;
        const double len = std::sqrt(cx * cx + cy * cy + cz * cz);
        if (!(len > 0.0) || !std::isfinite(len)) continue;
        anyValid = true;
        const double nx = cx / len, ny = cy / len, nz = cz / len;
        const double c = nx * hx + ny * hy + nz * hz;
        if (!(c > 0.0)) return false;
        minCos = std::min(minCos, c);
        auto dotApex = [&](double px, double py, double pz) {
            return (static_cast<double>(apex[0]) - px) * nx +
                   (static_cast<double>(apex[1]) - py) * ny +
                   (static_cast<double>(apex[2]) - pz) * nz;
        };
        if (dotApex(p0x, p0y, p0z) > apexTol ||
            dotApex(p1x, p1y, p1z) > apexTol ||
            dotApex(p2x, p2y, p2z) > apexTol) {
            return false;
        }
    }
    if (!anyValid) return true;
    const double maxSin = std::sqrt(std::max(0.0, 1.0 - minCos * minCos));
    return (static_cast<double>(cutoffS8) / 127.0) >= axisLen * maxSin;
}

std::wstring LowerExt(const fs::path& p)
{
    auto e = p.extension().wstring();
    for (auto& c : e) c = static_cast<wchar_t>(std::towlower(c));
    return e;
}

std::size_t ParsePositive(const fs::path& arg)
{
    const auto s = arg.string();
    std::size_t val = 0;
    auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (err != std::errc{} || end != s.data() + s.size() || val == 0) {
        throw std::invalid_argument("Expected positive integer, got: " + s);
    }
    return val;
}

bool PathsResolveSame(const fs::path& a, const fs::path& b)
{
    std::error_code ec1, ec2;
    const fs::path ca = fs::weakly_canonical(a, ec1);
    const fs::path cb = fs::weakly_canonical(b, ec2);
    if (!ec1 && !ec2) {
        std::wstring sa = ca.wstring();
        std::wstring sb = cb.wstring();
        for (auto& c : sa) c = static_cast<wchar_t>(std::towlower(c));
        for (auto& c : sb) c = static_cast<wchar_t>(std::towlower(c));
        return sa == sb;
    }
    return a == b;
}

struct FileResult
{
    bool ok = false;
    std::uint64_t v1DiskBytes = 0;
    std::uint64_t v2DiskBytes = 0;
    std::uint64_t v1RawGeomBytes = 0;
    std::uint64_t v1RootOnlyRawBytes = 0;
    std::uint64_t v1KeptExtraRawBytes = 0;
    std::uint64_t v1PinnedRawBytes = 0;
    std::uint64_t v1NonPinnedRawBytes = 0;
    std::uint64_t v2RootOnlySnbcBytes = 0;
    std::uint64_t v2KeptExtraSnbcBytes = 0;
    std::uint64_t v2PinnedSnbcBytes = 0;
    std::uint64_t v2NonPinnedSnbcBytes = 0;
    std::uint64_t groups = 0;
    std::uint64_t rootOnlyGroups = 0;
    std::uint64_t keptExtraGroups = 0;
    std::uint64_t pinnedGroups = 0;
    std::uint64_t clusters = 0;
    std::uint64_t rootOnlyClusters = 0;
    std::uint64_t keptExtraClusters = 0;
    std::uint64_t pinnedClusters = 0;
    std::uint64_t vertices = 0;
    std::uint64_t triangles = 0;
    std::uint64_t pinnedTriangles = 0;
    std::uint64_t nonPinnedTriangles = 0;
    // Genuine multiset seam & triangle integrity audit
    std::uint64_t totalSharedVertOccurrences = 0;
    std::uint64_t crossClusterSharedOccurrences = 0;
    std::uint64_t seamCracks = 0;
    std::uint64_t vertexMultisetMismatches = 0;
    std::uint64_t triangleMultisetMismatches = 0;
    // Honest cone comparison (v1 unsnapped vs v1 snapped, strict & 1e-3 tol, vs v2 strict)
    std::uint64_t v1ActiveCones = 0;
    std::uint64_t v1StrictViolUnsnapped = 0;
    std::uint64_t v1TolViolUnsnapped = 0;
    std::uint64_t v1StrictViolSnapped = 0;
    std::uint64_t v1TolViolSnapped = 0;
    SnanV2ConeAuditStats v2Cones{};
    // Timings (CPU worker ms)
    double loadV1Ms = 0.0;
    double repackMs = 0.0;
    double validateV2Ms = 0.0;
    double decodeV2Ms = 0.0;
    double partialLoadV2Ms = 0.0;
    std::uint64_t partialBytesRead = 0;
    std::string error;
};

FileResult ProcessOne(const fs::path& inPath, const fs::path& outPath,
                      const SnanV2CookOptions& cookOpts, bool writeOut,
                      bool verifyRoundTrip, bool auditSeamsAndCones)
{
    FileResult r{};
    std::string err;

    const auto t0 = std::chrono::steady_clock::now();
    SnanAsset v1;
    if (!LoadSnanFile(inPath, v1, &err)) {
        r.error = "LoadSnanFile: " + err;
        return r;
    }
    const auto t1 = std::chrono::steady_clock::now();
    r.loadV1Ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.v1DiskBytes = fs::file_size(inPath);

    SnanV2EncodedAsset v2;
    SnanV2ConeAuditStats coneStats{};
    const auto t2 = std::chrono::steady_clock::now();
    if (!BuildSnanV2FromAsset(v1, v2, cookOpts, nullptr, &coneStats, &err)) {
        r.error = "BuildSnanV2FromAsset: " + err;
        return r;
    }
    std::vector<std::uint8_t> v2Bytes;
    if (!WriteSnanV2Bytes(v2, v2Bytes, &err)) {
        r.error = "WriteSnanV2Bytes: " + err;
        return r;
    }
    const auto t3 = std::chrono::steady_clock::now();
    r.repackMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
    r.v2DiskBytes = v2Bytes.size();
    r.v2Cones = coneStats;

    // Separate root-only (parentCount == 0) vs kept-extra (parentCount > 0 && error > pinnedKeptError) vs non-pinned.
    std::vector<std::uint8_t> hasParent(v1.groups.size(), 0u);
    for (const auto& c : v1.clusters) {
        if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < hasParent.size()) {
            hasParent[static_cast<std::size_t>(c.refinedGroup)] = 1u;
        }
    }
    const auto pinned = ComputeSnanV2PinnedGroups(v1.groups, v1.clusters, cookOpts.pinnedKeptError);
    r.groups = v1.groups.size();
    r.pinnedGroups = v2.pinnedRootGroupCount;
    r.clusters = v1.clusters.size();
    r.pinnedClusters = v2.pinnedRootClusterCount;
    r.vertices = v2.decodedVertexCount;
    r.triangles = v2.decodedTriangleCount;
    r.v1RawGeomBytes = static_cast<std::uint64_t>(v1.vertices.size()) * sizeof(SnanGpuVertex) +
                       static_cast<std::uint64_t>(v1.packedTriangles.size()) * 4ull;

    for (std::size_t gi = 0; gi < v1.groups.size(); ++gi) {
        const auto& g = v1.groups[gi];
        const std::uint64_t snbcBytes = (v2.hasSnbc && gi < v2.groupSpans.size())
            ? static_cast<std::uint64_t>(v2.groupSpans[gi].wordCount) * 4ull : 0ull;
        if (pinned[gi]) {
            if (!hasParent[gi]) {
                ++r.rootOnlyGroups;
                r.rootOnlyClusters += g.clusterCount;
                r.v2RootOnlySnbcBytes += snbcBytes;
            } else {
                ++r.keptExtraGroups;
                r.keptExtraClusters += g.clusterCount;
                r.v2KeptExtraSnbcBytes += snbcBytes;
            }
        }
    }
    for (std::size_t ci = 0; ci < v1.clusters.size(); ++ci) {
        const auto& c = v1.clusters[ci];
        const std::uint64_t vc = UnpackClusterVertexCount(c.packedCounts);
        const std::uint64_t tc = UnpackClusterTriangleCount(c.packedCounts);
        const std::uint64_t bytes = vc * sizeof(SnanGpuVertex) + tc * 4ull;
        if (pinned[c.parentGroup]) {
            r.v1PinnedRawBytes += bytes;
            r.pinnedTriangles += tc;
            if (!hasParent[c.parentGroup]) r.v1RootOnlyRawBytes += bytes;
            else r.v1KeptExtraRawBytes += bytes;
        } else {
            r.v1NonPinnedRawBytes += bytes;
            r.nonPinnedTriangles += tc;
        }
    }
    r.v2PinnedSnbcBytes = static_cast<std::uint64_t>(v2.pinnedWordCount) * 4ull;
    r.v2NonPinnedSnbcBytes = static_cast<std::uint64_t>(v2.payloadWords.size() - v2.pinnedWordCount) * 4ull;

    if (verifyRoundTrip || auditSeamsAndCones) {
        const auto tv0 = std::chrono::steady_clock::now();
        SnanV2EncodedAsset loadedV2;
        if (!LoadSnanV2Bytes(v2Bytes, loadedV2, &err)) {
            r.error = "LoadSnanV2Bytes round-trip failed: " + err;
            return r;
        }
        const auto tv1 = std::chrono::steady_clock::now();
        r.validateV2Ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        const auto td0 = std::chrono::steady_clock::now();
        SnanAsset decoded;
        if (!DecodeSnanV2ToAsset(loadedV2, decoded, nullptr, &err)) {
            r.error = "DecodeSnanV2ToAsset round-trip failed: " + err;
            return r;
        }
        const auto td1 = std::chrono::steady_clock::now();
        r.decodeV2Ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

        if (auditSeamsAndCones) {
            // 1. Track every shared original v1 position across clusters (both total and strictly cross-cluster).
            struct ShareRec
            {
                std::uint32_t totalCount = 0u;
                std::uint32_t firstCluster = 0xFFFFFFFFu;
                bool crossCluster = false;
            };
            std::unordered_map<PosKey, ShareRec, PosKeyHash> v1Shares;
            v1Shares.reserve(v1.vertices.size());
            for (std::size_t ci = 0; ci < v1.clusters.size(); ++ci) {
                const auto& cV1 = v1.clusters[ci];
                const std::uint32_t vc = UnpackClusterVertexCount(cV1.packedCounts);
                for (std::uint32_t k = 0; k < vc; ++k) {
                    const PosKey orig = CanonicalFloat3Key(v1.vertices[cV1.vertexOffset + k].pos);
                    auto& sr = v1Shares[orig];
                    ++sr.totalCount;
                    if (sr.firstCluster == 0xFFFFFFFFu) sr.firstCluster = static_cast<std::uint32_t>(ci);
                    else if (sr.firstCluster != ci) sr.crossCluster = true;
                }
            }
            for (const auto& [k, sr] : v1Shares) {
                if (sr.totalCount > 1u) {
                    r.totalSharedVertOccurrences += sr.totalCount;
                    if (sr.crossCluster) r.crossClusterSharedOccurrences += sr.totalCount;
                }
            }

            // Snap reference v1 vertices on asset posExp; verify decoded v2 matches snapped v1 per-cluster by:
            //   (a) exact sorted vertex position multiset, AND
            //   (b) exact sorted winding-preserving triangle position multiset!
            std::vector<SnanGpuVertex> snappedV1 = v1.vertices;
            if (!SnapVerticesToPositionGrid(snappedV1, v2.posExp, &err)) {
                r.error = "Seam audit snap failed: " + err;
                return r;
            }
            std::vector<PosKey> expPos, decPos;
            std::vector<TriPosKey> expTris, decTris;
            for (std::size_t ci = 0; ci < decoded.clusters.size(); ++ci) {
                const auto& cDec = decoded.clusters[ci];
                const auto& cV1 = v1.clusters[ci];
                const std::uint32_t vc = UnpackClusterVertexCount(cDec.packedCounts);
                const std::uint32_t tc = UnpackClusterTriangleCount(cDec.packedCounts);

                expPos.resize(vc);
                decPos.resize(vc);
                for (std::uint32_t k = 0; k < vc; ++k) {
                    expPos[k] = CanonicalFloat3Key(snappedV1[cV1.vertexOffset + k].pos);
                    decPos[k] = CanonicalFloat3Key(decoded.vertices[cDec.vertexOffset + k].pos);
                }
                std::sort(expPos.begin(), expPos.end());
                std::sort(decPos.begin(), decPos.end());
                if (expPos != decPos) {
                    ++r.vertexMultisetMismatches;
                    ++r.seamCracks;
                }

                expTris.resize(tc);
                decTris.resize(tc);
                for (std::uint32_t t = 0; t < tc; ++t) {
                    const std::uint32_t triV1 = v1.packedTriangles[cV1.triangleOffset + t];
                    const std::uint32_t triV2 = decoded.packedTriangles[cDec.triangleOffset + t];
                    expTris[t] = CanonicalWindingTri(
                        CanonicalFloat3Key(snappedV1[cV1.vertexOffset + (triV1 & 0xFFu)].pos),
                        CanonicalFloat3Key(snappedV1[cV1.vertexOffset + ((triV1 >> 8u) & 0xFFu)].pos),
                        CanonicalFloat3Key(snappedV1[cV1.vertexOffset + ((triV1 >> 16u) & 0xFFu)].pos));
                    decTris[t] = CanonicalWindingTri(
                        CanonicalFloat3Key(decoded.vertices[cDec.vertexOffset + (triV2 & 0xFFu)].pos),
                        CanonicalFloat3Key(decoded.vertices[cDec.vertexOffset + ((triV2 >> 8u) & 0xFFu)].pos),
                        CanonicalFloat3Key(decoded.vertices[cDec.vertexOffset + ((triV2 >> 16u) & 0xFFu)].pos));
                }
                std::sort(expTris.begin(), expTris.end());
                std::sort(decTris.begin(), decTris.end());
                if (expTris != decTris) {
                    ++r.triangleMultisetMismatches;
                    ++r.seamCracks;
                }

                // 2. Honest backface cone comparison: v1 unsnapped baseline vs v1 on snapped verts vs v2 cook-time cones.
                const auto v1Verts = std::span<const SnanGpuVertex>(v1.vertices).subspan(cV1.vertexOffset, vc);
                const auto v1Tris = std::span<const std::uint32_t>(v1.packedTriangles).subspan(cV1.triangleOffset, tc);
                const auto decVerts = std::span<const SnanGpuVertex>(decoded.vertices).subspan(cDec.vertexOffset, vc);
                const auto decTriSpan = std::span<const std::uint32_t>(decoded.packedTriangles).subspan(cDec.triangleOffset, tc);
                const auto v1Cutoff = static_cast<std::int8_t>((cV1.packedCone >> 24u) & 0xFFu);
                if (v1Cutoff < 127) {
                    ++r.v1ActiveCones;
                    const double tol = 1e-3 * std::max<double>(1.0, static_cast<double>(cV1.radius));
                    if (!VerifyConeWithTolerance(v1Verts, v1Tris, cV1.coneApex, cV1.packedCone, 0.0)) {
                        ++r.v1StrictViolUnsnapped;
                    }
                    if (!VerifyConeWithTolerance(v1Verts, v1Tris, cV1.coneApex, cV1.packedCone, tol)) {
                        ++r.v1TolViolUnsnapped;
                    }
                    if (!VerifyConeWithTolerance(decVerts, decTriSpan, cV1.coneApex, cV1.packedCone, 0.0)) {
                        ++r.v1StrictViolSnapped;
                    }
                    if (!VerifyConeWithTolerance(decVerts, decTriSpan, cV1.coneApex, cV1.packedCone, tol)) {
                        ++r.v1TolViolSnapped;
                    }
                }
                if (!VerifyBackfaceConeConservative(decVerts, decTriSpan, cDec.coneApex, cDec.packedCone)) {
                    ++r.v2Cones.conservativeViolations;
                }
            }
        }
    }

    if (writeOut) {
        std::error_code ec;
        if (outPath.has_parent_path()) fs::create_directories(outPath.parent_path(), ec);
        auto tmp = outPath;
        tmp += L"." + std::to_wstring(std::random_device{}()) + L".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) {
                r.error = "Failed opening temp output: " + tmp.string();
                return r;
            }
            if (!v2Bytes.empty()) {
                f.write(reinterpret_cast<const char*>(v2Bytes.data()),
                        static_cast<std::streamsize>(v2Bytes.size()));
            }
            f.flush();
            f.close();
            if (!f) {
                fs::remove(tmp, ec);
                r.error = "Failed flushing/closing output: " + outPath.string();
                return r;
            }
        }
        if (verifyRoundTrip) {
            const auto tp0 = std::chrono::steady_clock::now();
            SnanV2PartialAsset partial;
            if (!LoadSnanV2MetadataAndRoots(tmp, partial, cookOpts.pinnedKeptError, &err)) {
                fs::remove(tmp, ec);
                r.error = "LoadSnanV2MetadataAndRoots failed: " + err;
                return r;
            }
            const auto tp1 = std::chrono::steady_clock::now();
            r.partialLoadV2Ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            r.partialBytesRead = partial.bytesRead;
        }
        fs::rename(tmp, outPath, ec);
        if (ec) {
            fs::remove(tmp, ec);
            r.error = "Failed renaming output: " + outPath.string();
            return r;
        }
    }

    r.ok = true;
    return r;
}

int Run(const std::vector<fs::path>& args)
{
    SnanV2CookOptions opts{};
    bool verify = false;
    bool audit = false;
    bool benchmark = false;
    std::size_t threads = std::max<std::size_t>(1u, std::min<std::size_t>(8u, std::thread::hardware_concurrency()));
    std::size_t limit = SIZE_MAX;
    fs::path inSingle, outSingle, inDir, outDir, ledgerPath;

    auto usage = []() {
        std::cerr
            << "Usage:\n"
            << "  snan_repack_v2 <in.snan> <out.snan2> [--balanced] [--root-only] [--verify]\n"
            << "  snan_repack_v2 --dir <in_dir> [--out <out_dir>] [--threads T] [--limit N]\n"
            << "                 [--balanced] [--root-only] [--verify] [--benchmark] [--ledger <file.md>]\n";
    };

    if (args.empty()) {
        usage();
        return 2;
    }

    std::vector<fs::path> posArgs;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        auto needVal = [&]() -> const fs::path& {
            if (i + 1 >= args.size()) throw std::invalid_argument("Missing value for " + a.string());
            return args[++i];
        };
        if (a == L"--dir") inDir = needVal();
        else if (a == L"--out") outDir = needVal();
        else if (a == L"--threads") threads = ParsePositive(needVal());
        else if (a == L"--limit") limit = ParsePositive(needVal());
        else if (a == L"--ledger") {
            ledgerPath = needVal();
            if (LowerExt(ledgerPath) != L".md") {
                throw std::invalid_argument("--ledger output path must have .md extension: " + ledgerPath.string());
            }
        }
        else if (a == L"--balanced") opts.profile = BitstreamProfile::Balanced;
        else if (a == L"--root-only") opts.pinnedKeptError = FLT_MAX;
        else if (a == L"--no-cones") opts.recomputeSnappedCones = false;
        else if (a == L"--verify") verify = true;
        else if (a == L"--benchmark") { benchmark = true; verify = true; audit = true; }
        else if (a.wstring().starts_with(L"--")) throw std::invalid_argument("Unknown option: " + a.string());
        else posArgs.push_back(a);
    }

    struct Job { fs::path in, out; };
    std::vector<Job> jobs;
    const bool writeOut = !outDir.empty() || !posArgs.empty();

    if (!inDir.empty()) {
        if (!posArgs.empty()) throw std::invalid_argument("Cannot combine --dir with positional args.");
        if (!outDir.empty() && PathsResolveSame(inDir, outDir)) {
            throw std::invalid_argument("--out directory must be distinct from read-only --dir v1 source directory.");
        }
        for (const auto& entry : fs::recursive_directory_iterator(inDir, fs::directory_options::skip_permission_denied)) {
            if (!entry.is_regular_file() || LowerExt(entry.path()) != L".snan") continue;
            fs::path outP;
            if (!outDir.empty()) {
                outP = outDir / SnanV2Sibling(entry.path().lexically_relative(inDir));
            }
            jobs.push_back({ entry.path(), outP });
            if (jobs.size() >= limit) break;
        }
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.in < b.in; });
    } else if (posArgs.size() == 2u) {
        inSingle = posArgs[0];
        outSingle = posArgs[1];
        if (LowerExt(outSingle) != L".snan2") {
            throw std::invalid_argument("Output file must have .snan2 extension (separate from .snan v1): " + outSingle.string());
        }
        if (PathsResolveSame(inSingle, outSingle)) {
            throw std::invalid_argument("Output path must not equal input .snan v1 path.");
        }
        jobs.push_back({ inSingle, outSingle });
    } else {
        usage();
        return 2;
    }

    if (jobs.empty()) {
        throw std::runtime_error("No .snan input files found.");
    }

    std::atomic<std::size_t> next{ 0 };
    std::mutex mtx;
    std::size_t succeeded = 0, failed = 0;
    FileResult tot{};

    const auto wallStart = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> pool;
        const std::size_t workerCount = std::min(threads, jobs.size());
        for (std::size_t w = 0; w < workerCount; ++w) {
            pool.emplace_back([&] {
                for (;;) {
                    const std::size_t idx = next.fetch_add(1);
                    if (idx >= jobs.size()) break;
                    FileResult r = ProcessOne(jobs[idx].in, jobs[idx].out, opts, writeOut, verify, audit);
                    std::scoped_lock lock(mtx);
                    if (!r.ok) {
                        ++failed;
                        std::cerr << "[FAIL] " << jobs[idx].in.string() << ": " << r.error << "\n";
                        continue;
                    }
                    ++succeeded;
                    tot.v1DiskBytes += r.v1DiskBytes;
                    tot.v2DiskBytes += r.v2DiskBytes;
                    tot.v1RawGeomBytes += r.v1RawGeomBytes;
                    tot.v1RootOnlyRawBytes += r.v1RootOnlyRawBytes;
                    tot.v1KeptExtraRawBytes += r.v1KeptExtraRawBytes;
                    tot.v1PinnedRawBytes += r.v1PinnedRawBytes;
                    tot.v1NonPinnedRawBytes += r.v1NonPinnedRawBytes;
                    tot.v2RootOnlySnbcBytes += r.v2RootOnlySnbcBytes;
                    tot.v2KeptExtraSnbcBytes += r.v2KeptExtraSnbcBytes;
                    tot.v2PinnedSnbcBytes += r.v2PinnedSnbcBytes;
                    tot.v2NonPinnedSnbcBytes += r.v2NonPinnedSnbcBytes;
                    tot.groups += r.groups;
                    tot.rootOnlyGroups += r.rootOnlyGroups;
                    tot.keptExtraGroups += r.keptExtraGroups;
                    tot.pinnedGroups += r.pinnedGroups;
                    tot.clusters += r.clusters;
                    tot.rootOnlyClusters += r.rootOnlyClusters;
                    tot.keptExtraClusters += r.keptExtraClusters;
                    tot.pinnedClusters += r.pinnedClusters;
                    tot.vertices += r.vertices;
                    tot.triangles += r.triangles;
                    tot.pinnedTriangles += r.pinnedTriangles;
                    tot.nonPinnedTriangles += r.nonPinnedTriangles;
                    tot.totalSharedVertOccurrences += r.totalSharedVertOccurrences;
                    tot.crossClusterSharedOccurrences += r.crossClusterSharedOccurrences;
                    tot.seamCracks += r.seamCracks;
                    tot.vertexMultisetMismatches += r.vertexMultisetMismatches;
                    tot.triangleMultisetMismatches += r.triangleMultisetMismatches;
                    tot.v1ActiveCones += r.v1ActiveCones;
                    tot.v1StrictViolUnsnapped += r.v1StrictViolUnsnapped;
                    tot.v1TolViolUnsnapped += r.v1TolViolUnsnapped;
                    tot.v1StrictViolSnapped += r.v1StrictViolSnapped;
                    tot.v1TolViolSnapped += r.v1TolViolSnapped;
                    tot.v2Cones.Accumulate(r.v2Cones);
                    tot.loadV1Ms += r.loadV1Ms;
                    tot.repackMs += r.repackMs;
                    tot.validateV2Ms += r.validateV2Ms;
                    tot.decodeV2Ms += r.decodeV2Ms;
                    tot.partialLoadV2Ms += r.partialLoadV2Ms;
                    tot.partialBytesRead += r.partialBytesRead;
                }
            });
        }
    }
    const double wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wallStart).count();

    // Warm page-cache partial-load pass (separates true LoadSnanV2MetadataAndRoots speed from cold post-write AV/FS flush).
    double warmPartialWallMs = 0.0;
    double warmPartialCpuSumMs = 0.0;
    if (writeOut && benchmark && failed == 0 && !jobs.empty()) {
        std::atomic<std::size_t> nextW{ 0 };
        std::mutex wm;
        const auto ws0 = std::chrono::steady_clock::now();
        std::vector<std::jthread> pool;
        const std::size_t workerCount = std::min(threads, jobs.size());
        for (std::size_t w = 0; w < workerCount; ++w) {
            pool.emplace_back([&] {
                double localMs = 0.0;
                for (;;) {
                    const std::size_t idx = nextW.fetch_add(1);
                    if (idx >= jobs.size()) break;
                    const auto p0 = std::chrono::steady_clock::now();
                    SnanV2PartialAsset partial;
                    std::string err;
                    if (!LoadSnanV2MetadataAndRoots(jobs[idx].out, partial, opts.pinnedKeptError, &err)) {
                        std::scoped_lock lk(wm);
                        ++failed;
                        std::cerr << "[FAIL warm partial] " << jobs[idx].out.string() << ": " << err << "\n";
                    }
                    localMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
                }
                std::scoped_lock lk(wm);
                warmPartialCpuSumMs += localMs;
            });
        }
        pool.clear();
        warmPartialWallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ws0).count();
    }

    auto toMiB = [](std::uint64_t b) { return static_cast<double>(b) / 1048576.0; };
    const double diskRatio = tot.v2DiskBytes ? static_cast<double>(tot.v1DiskBytes) / static_cast<double>(tot.v2DiskBytes) : 0.0;
    const double rootRatio = tot.v2RootOnlySnbcBytes ? static_cast<double>(tot.v1RootOnlyRawBytes) / static_cast<double>(tot.v2RootOnlySnbcBytes) : 0.0;
    const double keptRatio = tot.v2KeptExtraSnbcBytes ? static_cast<double>(tot.v1KeptExtraRawBytes) / static_cast<double>(tot.v2KeptExtraSnbcBytes) : 0.0;
    const double pinnedRatio = tot.v2PinnedSnbcBytes ? static_cast<double>(tot.v1PinnedRawBytes) / static_cast<double>(tot.v2PinnedSnbcBytes) : 0.0;
    const double nonPinRatio = tot.v2NonPinnedSnbcBytes ? static_cast<double>(tot.v1NonPinnedRawBytes) / static_cast<double>(tot.v2NonPinnedSnbcBytes) : 0.0;
    const double allBpt = tot.triangles ? static_cast<double>(tot.v2DiskBytes) / static_cast<double>(tot.triangles) : 0.0;
    const double nonPinSnbcBpt = tot.nonPinnedTriangles ? static_cast<double>(tot.v2NonPinnedSnbcBytes) / static_cast<double>(tot.nonPinnedTriangles) : 0.0;
    const double pinSnbcBpt = tot.pinnedTriangles ? static_cast<double>(tot.v2PinnedSnbcBytes) / static_cast<double>(tot.pinnedTriangles) : 0.0;
    const double repackMiBps = tot.repackMs > 0.0 ? toMiB(tot.v1RawGeomBytes) / (tot.repackMs / 1000.0) : 0.0;
    const double valV2MiBps = tot.validateV2Ms > 0.0 ? toMiB(tot.v2DiskBytes) / (tot.validateV2Ms / 1000.0) : 0.0;
    const double valRawEqMiBps = tot.validateV2Ms > 0.0 ? toMiB(tot.v1RawGeomBytes) / (tot.validateV2Ms / 1000.0) : 0.0;
    const double decRawMiBps = tot.decodeV2Ms > 0.0 ? toMiB(tot.v1RawGeomBytes) / (tot.decodeV2Ms / 1000.0) : 0.0;

    std::cout << std::fixed << std::setprecision(2)
              << "SNAN v2 Repack Summary: succeeded=" << succeeded << " failed=" << failed
              << " wallMs=" << wallMs << " threads=" << std::min(threads, jobs.size()) << "\n"
              << "  Disk Total    : v1=" << toMiB(tot.v1DiskBytes) << " MiB -> v2=" << toMiB(tot.v2DiskBytes)
              << " MiB (" << diskRatio << "x, " << allBpt << " B/tri full file)\n"
              << "  Root-Only     : raw=" << toMiB(tot.v1RootOnlyRawBytes) << " MiB -> SNBC=" << toMiB(tot.v2RootOnlySnbcBytes)
              << " MiB (" << rootRatio << "x, " << tot.rootOnlyClusters << " clusters)\n"
              << "  Kept Extra    : raw=" << toMiB(tot.v1KeptExtraRawBytes) << " MiB -> SNBC=" << toMiB(tot.v2KeptExtraSnbcBytes)
              << " MiB (" << keptRatio << "x, " << tot.keptExtraClusters << " clusters)\n"
              << "  Pinned (<=100): raw=" << toMiB(tot.v1PinnedRawBytes) << " MiB -> SNBC=" << toMiB(tot.v2PinnedSnbcBytes)
              << " MiB (" << pinnedRatio << "x, " << pinSnbcBpt << " B/tri, " << tot.pinnedClusters << " clusters)\n"
              << "  Non-Pinned    : raw=" << toMiB(tot.v1NonPinnedRawBytes) << " MiB -> SNBC=" << toMiB(tot.v2NonPinnedSnbcBytes)
              << " MiB (" << nonPinRatio << "x, " << nonPinSnbcBpt << " B/tri, " << (tot.clusters - tot.pinnedClusters) << " clusters)\n";
    if (writeOut && tot.partialBytesRead > 0) {
        std::cout << "  Partial Load  : read=" << toMiB(tot.partialBytesRead) << " MiB ("
                  << (100.0 * static_cast<double>(tot.partialBytesRead) / std::max<double>(1.0, static_cast<double>(tot.v2DiskBytes)))
                  << "% of v2 disk), postWriteCpuSumMs=" << tot.partialLoadV2Ms;
        if (warmPartialWallMs > 0.0) {
            std::cout << ", warmWallMs=" << warmPartialWallMs
                      << " (" << (toMiB(tot.partialBytesRead) / (warmPartialWallMs / 1000.0)) << " MiB/s wall, "
                      << (toMiB(tot.partialBytesRead) / (warmPartialCpuSumMs / 1000.0)) << " MiB/s/core)";
        }
        std::cout << "\n";
    }
    if (audit) {
        auto pct = [&](std::uint64_t num, std::uint64_t den) {
            return den ? (100.0 * static_cast<double>(num) / static_cast<double>(den)) : 0.0;
        };
        std::cout << "  Seam Audit    : totalShared=" << tot.totalSharedVertOccurrences
                  << " crossClusterShared=" << tot.crossClusterSharedOccurrences
                  << " vertMultisetMismatches=" << tot.vertexMultisetMismatches
                  << " triMultisetMismatches=" << tot.triangleMultisetMismatches
                  << " seamCracks=" << tot.seamCracks << "\n"
                  << "  Cone Audit    : v1Active=" << tot.v1ActiveCones
                  << " v1Unsnapped(strict=" << tot.v1StrictViolUnsnapped << "/" << pct(tot.v1StrictViolUnsnapped, tot.v1ActiveCones)
                  << "%, tol1e-3=" << tot.v1TolViolUnsnapped << "/" << pct(tot.v1TolViolUnsnapped, tot.v1ActiveCones) << "%)"
                  << " v1Snapped(strict=" << tot.v1StrictViolSnapped << "/" << pct(tot.v1StrictViolSnapped, tot.v1ActiveCones)
                  << "%, tol1e-3=" << tot.v1TolViolSnapped << "/" << pct(tot.v1TolViolSnapped, tot.v1ActiveCones) << "%)\n"
                  << "                  v2SingleSided=" << tot.v2Cones.singleSidedClusters
                  << " v2ReclaimedActive=" << tot.v2Cones.activeConesReclaimed << " (" << pct(tot.v2Cones.activeConesReclaimed, tot.v2Cones.singleSidedClusters) << "%)"
                  << " apexPushed=" << tot.v2Cones.apexPushedCount
                  << " cutoffBumped=" << tot.v2Cones.cutoffBumpedCount
                  << " v2StrictViolations=" << tot.v2Cones.conservativeViolations << "\n"
                  << "  Throughput    : repack=" << repackMiBps << " rawMiB/s/core"
                  << " validateV2=" << valV2MiBps << " v2MiB/s/core (" << valRawEqMiBps << " rawEqMiB/s/core)"
                  << " decodeV2=" << decRawMiBps << " rawMiB/s/core\n";
    }

    if (!ledgerPath.empty() && benchmark) {
        std::error_code ec;
        if (ledgerPath.has_parent_path()) fs::create_directories(ledgerPath.parent_path(), ec);
        std::ofstream lf(ledgerPath, std::ios::trunc);
        if (!lf) {
            throw std::runtime_error("Failed opening ledger path: " + ledgerPath.string());
        }
        auto pct = [&](std::uint64_t num, std::uint64_t den) {
            return den ? (100.0 * static_cast<double>(num) / static_cast<double>(den)) : 0.0;
        };
        lf << std::fixed << std::setprecision(3);
        lf << "# Unified `.snan v2` Corpus Benchmark & M1/M2 Hillclimb Ledger\n\n";
        lf << "## M1 — Real " << succeeded << "-Asset LoreRim Tamriel Repack Benchmark\n\n";
        lf << "- **Source Corpus (read-only):** `" << inDir.string() << "` (`" << succeeded << "` `.snan v1` assets, `" << failed << "` failed)\n";
        lf << "- **Profile:** `" << (opts.profile == BitstreamProfile::Balanced ? "Balanced" : "HighPrecision")
           << "`, `pinnedKeptError=" << opts.pinnedKeptError << "`, `recomputeSnappedCones=" << (opts.recomputeSnappedCones ? "true" : "false") << "`\n";
        lf << "- **Wall Time (`" << std::min(threads, jobs.size()) << "` threads, incl. full round-trip validate + decode + vertex/triangle multiset seam audit + cone audit):** `" << wallMs << " ms`\n\n";
        lf << "### 1. Disk & Geometry Compression (`v1` vs `v2`)\n\n";
        lf << "| Scope | Count | `.snan v1` (MiB) | `.snan v2` (MiB) | Reduction | `.snan v2` B/tri |\n";
        lf << "|---|---:|---:|---:|---:|---:|\n";
        lf << "| **Full Files on Disk (incl. all metadata + tables)** | " << succeeded << " files / " << tot.clusters << " clusters | "
           << toMiB(tot.v1DiskBytes) << " | **" << toMiB(tot.v2DiskBytes) << "** | **" << diskRatio << "x** | **" << allBpt << "** |\n";
        lf << "| Root-Only (`parentCount == 0`) Geometry | " << tot.rootOnlyGroups << " groups / " << tot.rootOnlyClusters << " clusters | "
           << toMiB(tot.v1RootOnlyRawBytes) << " | **" << toMiB(tot.v2RootOnlySnbcBytes) << "** | **" << rootRatio << "x** | — |\n";
        lf << "| `DistantSun::KeptGroups` Extra (`error > 100.0`, non-root) | " << tot.keptExtraGroups << " groups / " << tot.keptExtraClusters << " clusters | "
           << toMiB(tot.v1KeptExtraRawBytes) << " | **" << toMiB(tot.v2KeptExtraSnbcBytes) << "** | **" << keptRatio << "x** | — |\n";
        lf << "| **Total Pinned (`root || error > 100.0`) Geometry** | " << tot.pinnedGroups << " groups / " << tot.pinnedClusters << " clusters / " << tot.pinnedTriangles << " tris | "
           << toMiB(tot.v1PinnedRawBytes) << " | **" << toMiB(tot.v2PinnedSnbcBytes) << "** | **" << pinnedRatio << "x** | **" << pinSnbcBpt << "** |\n";
        lf << "| Streamable Non-Pinned Geometry | " << (tot.groups - tot.pinnedGroups) << " groups / " << (tot.clusters - tot.pinnedClusters) << " clusters / " << tot.nonPinnedTriangles << " tris | "
           << toMiB(tot.v1NonPinnedRawBytes) << " | **" << toMiB(tot.v2NonPinnedSnbcBytes) << "** | **" << nonPinRatio << "x** | **" << nonPinSnbcBpt << "** |\n";
        if (tot.partialBytesRead > 0) {
            lf << "| Partial Load (`LoadSnanV2MetadataAndRoots`, pinned only) | " << tot.pinnedGroups << " / " << tot.groups << " groups | "
               << toMiB(tot.v1PinnedRawBytes) << " (raw roots) | **" << toMiB(tot.partialBytesRead) << "** (meta + tables + pinned SNBC) | — | — |\n";
        }
        lf << "\n### 2. Crack-Free Seam & Cook-Time Backface Normal Cone Verification\n\n";
        lf << "| Metric | Measured Result |\n";
        lf << "|---|---:|\n";
        lf << "| Total shared vertex occurrences across all assets | **" << tot.totalSharedVertOccurrences << "** |\n";
        lf << "| Strictly cross-cluster shared vertex occurrences | **" << tot.crossClusterSharedOccurrences << "** |\n";
        lf << "| Per-cluster decoded vertex position multiset mismatches (vs exact snapped v1) | **" << tot.vertexMultisetMismatches << "** |\n";
        lf << "| Per-cluster decoded winding-preserving triangle multiset mismatches (vs exact snapped v1) | **" << tot.triangleMultisetMismatches << "** |\n";
        lf << "| Total seam cracks | **" << tot.seamCracks << "** |\n";
        lf << "| `.snan v1` original active cones (`cutoffS8 < 127`) | " << tot.v1ActiveCones << " |\n";
        lf << "| `.snan v1` original cones failing on **unsnapped** v1 verts (strict `<= 0` / `1e-3 * max(1,r)` tol) | "
           << tot.v1StrictViolUnsnapped << " (" << pct(tot.v1StrictViolUnsnapped, tot.v1ActiveCones) << "%) / "
           << tot.v1TolViolUnsnapped << " (" << pct(tot.v1TolViolUnsnapped, tot.v1ActiveCones) << "%) |\n";
        lf << "| `.snan v1` original cones failing on **snapped** v2 verts (strict `<= 0` / `1e-3 * max(1,r)` tol) | **"
           << tot.v1StrictViolSnapped << " (" << pct(tot.v1StrictViolSnapped, tot.v1ActiveCones) << "%) / "
           << tot.v1TolViolSnapped << " (" << pct(tot.v1TolViolSnapped, tot.v1ActiveCones) << "%)** |\n";
        lf << "| `.snan v2` single-sided clusters | " << tot.v2Cones.singleSidedClusters << " |\n";
        lf << "| `.snan v2` double-sided / foliage clusters (`cutoffS8=127`) | " << tot.v2Cones.doubleSidedOrFoliageClusters << " |\n";
        lf << "| `.snan v2` cook-time reclaimed active cones (`cutoffS8 < 127`) | **"
           << tot.v2Cones.activeConesReclaimed << " (" << pct(tot.v2Cones.activeConesReclaimed, tot.v2Cones.singleSidedClusters)
           << "% of single-sided, " << pct(tot.v2Cones.activeConesReclaimed, tot.v1ActiveCones) << "% vs v1 active)** |\n";
        lf << "| `.snan v2` apex-pushed / cutoff-bumped for strict float32 conservativeness | "
           << tot.v2Cones.apexPushedCount << " / " << tot.v2Cones.cutoffBumpedCount << " |\n";
        lf << "| `.snan v2` strict (`<= 0`) conservative cone violations across all " << tot.clusters << " clusters | **" << tot.v2Cones.conservativeViolations << "** |\n";
        lf << "\n### 3. Throughput & Elimination of Worker-Thread Re-Encode Tax\n\n";
        lf << "| Stage | Measured Throughput | Notes |\n";
        lf << "|---|---:|---|\n";
        lf << "| Cook-time repack (`v1 -> v2` encode + cones + serialize) | " << repackMiBps << " raw MiB/s/core | Paid once offline at cook time (0 runtime cost) |\n";
        lf << "| Runtime `.snan v2` `LoadSnanV2Bytes` + Layer-1 `ValidateClusterBitstream` | **" << valRawEqMiBps << " raw-eq MiB/s/core** (" << valV2MiBps << " v2 MiB/s/core) | **0% worker re-encode** (vs Track 7 ~62 MiB/s worker re-encode tax!) |\n";
        lf << "| CPU fallback `DecodeSnanV2ToAsset` | " << decRawMiBps << " raw MiB/s/core | Fallback / default-OFF decode speed |\n";
        if (tot.partialLoadV2Ms > 0.0) {
            lf << "| Partial load `LoadSnanV2MetadataAndRoots` (immediately post-write, incl. FS/AV scan on " << succeeded << " new files) | "
               << (toMiB(tot.partialBytesRead) / (tot.partialLoadV2Ms / 1000.0)) << " MiB/s/core | Disk I/O immediately after creating " << succeeded << " new files |\n";
        }
        if (warmPartialWallMs > 0.0 && warmPartialCpuSumMs > 0.0) {
            lf << "| Partial load `LoadSnanV2MetadataAndRoots` (warm page cache, " << succeeded << " files) | **"
               << (toMiB(tot.partialBytesRead) / (warmPartialWallMs / 1000.0)) << " MiB/s wall** ("
               << (toMiB(tot.partialBytesRead) / (warmPartialCpuSumMs / 1000.0)) << " MiB/s/core, "
               << warmPartialWallMs << " ms total) | Reads only metadata + tables + pinned SNBC prefix ("
               << toMiB(tot.partialBytesRead) << " MiB = "
               << (100.0 * static_cast<double>(tot.partialBytesRead) / std::max<double>(1.0, static_cast<double>(tot.v2DiskBytes)))
               << "% of v2 disk) |\n";
        }
    }

    return (failed == 0 && tot.seamCracks == 0 && tot.v2Cones.conservativeViolations == 0) ? 0 : 1;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
{
    try {
        return Run({ argv + 1, argv + argc });
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
