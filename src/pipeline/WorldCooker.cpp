#include "pipeline/WorldCooker.h"
#include "pipeline/ModelGeometryCache.h"
#include "pipeline/CityHouse.h"
#include "pipeline/DistantTextureAtlas.h"
#include "core/NifLoader.h"
#include "core/RestPoseRecipe.h"
#include "pipeline/BinaryFile.h"
#include "core/Parallel.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <mutex>
#include <map>
#include <optional>
#include <semaphore>
#include <fstream>
#include <spanstream>
#include <sstream>
#include <unordered_set>
#include <xxhash.h>

namespace snan::pipeline
{
namespace fs = std::filesystem;

uint64_t ModelGeometryCache::Key(std::span<const RawSubmeshInput> shapes)
{
    uint64_t key = shapes.size();
    for (const auto &shape : shapes)
    {
        const uint32_t flags[]{shape.material.flags, shape.hasVertexColors};
        key = XXH64(flags, sizeof(flags), key);
        key = XXH64(shape.vertices.data(), shape.vertices.size() * sizeof(RawVertex), key);
        key = XXH64(shape.indices.data(), shape.indices.size() * sizeof(uint32_t), key);
    }
    return key;
}

namespace
{
constexpr uint32_t magic = 0x4e414d53; // SMAN
bool ready(CookStatus status)
{
    return status == CookStatus::Cooked || status == CookStatus::CacheHit;
}
void unique(std::vector<std::string> &paths)
{
    std::ranges::sort(paths);
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
}
void collectPaths(WorldCookManifest &manifest)
{
    for (const auto &m : manifest.meshes)
    {
        if (!ready(m.status))
            continue;
        manifest.diffusePaths.append_range(m.diffusePaths);
        manifest.normalPaths.append_range(m.normalPaths);
    }
    unique(manifest.diffusePaths);
    unique(manifest.normalPaths);
}
void writePaths(io::Writer &w, const std::vector<std::string> &paths)
{
    w.number(uint32_t(paths.size()));
    for (auto &p : paths)
        w.string(p);
}
std::vector<std::string> readPaths(io::Reader &r)
{
    std::vector<std::string> paths;
    for (uint32_t n = r.count(65536); n; --n)
        paths.push_back(r.string());
    return paths;
}
void save(const fs::path &path, const WorldCookManifest &manifest)
{
    io::Writer w(path);
    w.number(magic);
    w.number(1u);
    w.number(uint32_t(manifest.meshes.size()));
    for (auto &m : manifest.meshes)
    {
        w.number(uint32_t(m.status));
        w.number(m.sourceHash);
        w.number(m.recipe);
        w.number(m.totalTris);
        w.number(m.diskBytes);
        w.number(m.submeshCount);
        w.number(m.clusterCount);
        w.string(m.snanRelPath);
        w.string(m.error);
        writePaths(w, m.diffusePaths);
        writePaths(w, m.normalPaths);
    }
    w.finish();
}
bool allowsSkinned(const world::WorldMesh &mesh)
{
    const auto path = "\\" + world::NormalizeVirtualPath(mesh.path);
    for (auto component : {"\\actors\\", "\\actor\\", "\\creatures\\", "\\creature\\", "\\armor\\", "\\armors\\"})
        if (path.contains(component))
            return false;
    return mesh.type == world::FormType::Tree || path.contains("\\trees\\") ||
           path.contains("\\flora\\") || path.contains("\\plants\\");
}
uint64_t recipeHash(const DagBuildConfig &cfg, bool allowSkinned)
{
    // v9 distinguishes projected vertex masks from ordinary color and tree wind.
    // v10 recovers partition-only faces. Retry cached skips and partial rest poses.
    std::array<uint32_t, 9> fields{allowSkinned ? kRestPoseRecipe : 9u, allowSkinned,
                                   cfg.maxVertices,
                                   cfg.maxTriangles,
                                   cfg.partitionSize,
                                   std::bit_cast<uint32_t>(cfg.simplifyRatio),
                                   std::bit_cast<uint32_t>(cfg.normalWeight),
                                   std::bit_cast<uint32_t>(cfg.uvWeight),
                                   cfg.foliageBorderDilation};
    const uint64_t base = ComputeFnv1a64(fields.data(), sizeof(fields));
    if (cfg.foliageLodMode == FoliageLodMode::None && !cfg.foliageTrimEmptyCards)
        return base;
    std::array<uint64_t, 4> extra{
        base,
        (uint64_t(uint32_t(cfg.foliageLodMode)) << 32) | uint64_t(cfg.foliageTrimEmptyCards ? 1u : 0u),
        (uint64_t(std::bit_cast<uint32_t>(cfg.foliageDilationMaxRatio)) << 32) |
            uint64_t(std::bit_cast<uint32_t>(cfg.foliageCardScaleMax)),
        uint64_t(cfg.foliageRootTriTarget)};
    return ComputeFnv1a64(extra.data(), sizeof(extra));
}
void texture(std::vector<std::string> &list, const std::string &path)
{
    auto p = world::NormalizeVirtualPath(path);
    if (!p.empty())
        list.push_back(p.starts_with("textures\\") ? p : "textures\\" + p);
}
std::string relativePath(uint64_t hash, bool restPose = false)
{
    return std::format("meshes/{:016x}{}.snan", hash, restPose ? "-rest" : "");
}

struct Input
{
    uint64_t hash{};
    std::span<const AlternateTexture> alternates{};
    // Called only when the geometry has to be built, unless the hash needed it before.
    std::function<const std::vector<uint8_t> &()> bytes;
};

constexpr std::string_view alternatePrefix = "meshes\\__snan_txst\\";
std::string alternatePath(uint64_t key)
{
    return std::format("{}{:016x}.nif", alternatePrefix, key);
}
uint64_t alternateHash(uint64_t raw, std::span<const AlternateTexture> swaps)
{
    // Versioned, ordered and length delimited. Hash resolved values, never load-order slots.
    uint64_t key = XXH64("TES5-MODS-v1", 12, raw);
    auto number = [&](uint32_t n) { key = XXH64(&n, sizeof(n), key); };
    number(uint32_t(swaps.size()));
    for (const auto &s : swaps)
    {
        number(s.index);
        for (const auto *field : {&s.shape, &s.diffuse, &s.normal, &s.mask, &s.environment})
        {
            number(uint32_t(field->size()));
            key = XXH64(field->data(), field->size(), key);
        }
    }
    return key;
}

// The MO2 package has no loose .recipe tags. Bind the complete SMAN and each
// cooked file to a sidecar so a damaged or stale package is only a cache miss.
constexpr uint32_t geometryIndexMagic = 0x58494753; // SGIX
uint64_t fingerprint(const fs::path &file, uint64_t expectedSize, std::vector<uint8_t> &bytes)
{
    // Use one handle for the length check and the read. On a rebuild this
    // runs once for each of several thousand hard-linked model files.
    const auto handle = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw std::system_error(int(GetLastError()), std::system_category(), "Opening geometry");
    const std::unique_ptr<void, decltype(&CloseHandle)> close(handle, CloseHandle);
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle, &size) || size.QuadPart <= 0 || uint64_t(size.QuadPart) != expectedSize)
        throw std::runtime_error("Geometry file length mismatch");
    bytes.resize(size_t(expectedSize));
    size_t offset = 0;
    while (offset < bytes.size())
    {
        DWORD got{};
        const auto count = DWORD(std::min<size_t>(bytes.size() - offset, 64u << 20));
        if (!ReadFile(handle, bytes.data() + offset, count, &got, nullptr) || got != count)
            throw std::runtime_error("Geometry file read failed");
        offset += got;
    }
    return XXH64(bytes.data(), bytes.size(), 0);
}
uint64_t manifestFingerprint(const fs::path &file)
{
    std::vector<uint8_t> bytes;
    return fingerprint(file, fs::file_size(file), bytes);
}
void saveReuseIndex(const fs::path &root, const fs::path &manifestPath, const WorldCookManifest &manifest,
                    const std::vector<size_t> &owner, unsigned threads, std::vector<uint64_t> &digests)
{
    // A season knows the digests of its own files, and the others are not here.
    ParallelFor(manifest.sharedRoot.empty() ? manifest.meshes.size() : 0, threads, [&](size_t i) {
        const auto &mesh = manifest.meshes[i];
        if (owner[i] == i && ready(mesh.status) && !digests[i])
        {
            try
            {
                std::vector<uint8_t> bytes;
                digests[i] = fingerprint(root / mesh.snanRelPath, mesh.diskBytes, bytes);
            }
            catch (const std::exception &)
            {
                // A zero digest disables reuse. Normal publication checks still run.
            }
        }
    });
    io::Writer writer(root / "geometry.sidx");
    writer.number(geometryIndexMagic);
    writer.number(1u);
    writer.number(manifestFingerprint(manifestPath));
    for (auto index : owner)
        writer.number(digests[index]);
    writer.finish();
}
// Which file each source was, the hash of its bytes, and what later steps would read it for.
struct Source
{
    world::SourceIdentity identity{};
    uint64_t hash{}, animated{}; // 1 without animation data, 2 with
};
constexpr uint32_t sourceIndexMagic = 0x5849534d; // MSIX
void saveSources(const fs::path &root, const std::map<std::string, Source> &sources)
{
    std::vector<Source> values;
    uint64_t digest = 0;
    io::Writer w(root / "sources.sidx");
    w.number(sourceIndexMagic);
    w.number(1u);
    w.number(uint32_t(sources.size()));
    for (const auto &[path, source] : sources)
    {
        w.string(path);
        digest = XXH64(path.data(), path.size(), digest);
        values.push_back(source);
    }
    w.bytes(values.data(), values.size() * sizeof(Source));
    w.number(uint64_t(XXH64(values.data(), values.size() * sizeof(Source), digest)));
    w.finish();
}
std::unordered_map<std::string, Source> loadSources(const fs::path &root)
{
    std::unordered_map<std::string, Source> result;
    const auto file = root / "sources.sidx";
    if (!fs::exists(file)) return result;
    try
    {
        io::Reader r(file);
        r.header(sourceIndexMagic);
        std::vector<std::string> paths(r.count(1u << 20));
        uint64_t digest = 0;
        for (auto &path : paths)
        {
            path = r.string();
            digest = XXH64(path.data(), path.size(), digest);
        }
        std::vector<Source> values(paths.size());
        r.bytes(values.data(), values.size() * sizeof(Source));
        if (r.number<uint64_t>() != XXH64(values.data(), values.size() * sizeof(Source), digest))
            throw std::runtime_error("checksum mismatch");
        r.finish();
        for (size_t i = 0; i < paths.size(); ++i) result.emplace(std::move(paths[i]), values[i]);
    }
    catch (const std::exception &e)
    {
        std::clog << std::format("Reading all models: {}\n", e.what());
        result.clear();
    }
    return result;
}
void diffuseUses(CookedMesh &mesh, const std::vector<SnanMaterialRecord> &materials)
{
    for (const auto &m : materials)
    {
        const auto count = mesh.diffusePaths.size();
        texture(mesh.diffusePaths, m.diffusePath);
        if (mesh.diffusePaths.size() != count)
        {
            const auto mode = m.flags & (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend);
            // PSMain compares texture.a * baseColor.a * interpolated vertex alpha.
            // Fold in the constant factor. A variable vertex channel has no single
            // texture-space equivalent. A blocked use forces legacy fitting.
            const float opacity = m.baseColor[3];
            const bool valid = mode == kMaterialFlagAlphaTest && opacity > 0 && opacity <= 1 &&
                               m.alphaThreshold > 0 && m.alphaThreshold <= opacity;
            mesh.diffuseTests.emplace_back(mesh.diffusePaths.back(), valid ? m.alphaThreshold / opacity : 0.f);
            constexpr uint32_t opaqueFlags = kMaterialFlagDoubleSided | kMaterialFlagEmissive |
                kMaterialFlagSnow | kMaterialFlagVertexColor | kMaterialFlagExternalGlow | kMaterialFlagProjectionAlpha;
            if (opacity == 1.f && !(m.flags & ~opaqueFlags))
                mesh.opaqueUses.push_back(mesh.diffusePaths.back());
            constexpr auto leaf = kMaterialFlagFoliage | kMaterialFlagDoubleSided;
            if (valid && opacity == 1.f && (m.flags & leaf) == leaf)
                mesh.foliageUses.push_back(mesh.diffusePaths.back());
        }
    }
    unique(mesh.diffusePaths);
}

template <class Asset> MeshExtents extentsOf(const Asset &asset)
{
    return {{asset.aabbMin[0], asset.aabbMin[1], asset.aabbMin[2]},
            {asset.aabbMax[0], asset.aabbMax[1], asset.aabbMax[2]}};
}

bool reuseMaterials(std::istream &in, const CookedMesh &previous, CookedMesh &result)
{
    std::vector<SnanMaterialRecord> materials;
    SnanFileHeader header;
    if (!ReadSnanDiffuseMaterials(in, previous.diskBytes, previous.sourceHash, materials, &header)) return false;
    CookedMesh candidate = previous;
    candidate.extents = extentsOf(header);
    candidate.diffusePaths.clear();
    candidate.diffuseTests.clear();
    candidate.foliageUses.clear();
    candidate.opaqueUses.clear();
    diffuseUses(candidate, materials);
    if (candidate.diffusePaths != previous.diffusePaths) return false;
    candidate.status = CookStatus::CacheHit;
    result = std::move(candidate);
    return true;
}

// Parses the verified buffer in place. No extra opens or source reads on MO2 hits.
bool verify(const fs::path &file, const CookedMesh &old, uint64_t digest, std::vector<uint8_t> &bytes, CookedMesh &result)
try
{
    if (!digest || fingerprint(file, old.diskBytes, bytes) != digest) return false;
    std::ispanstream input(std::span<char>(reinterpret_cast<char *>(bytes.data()), bytes.size()));
    return reuseMaterials(input, old, result);
}
catch (const std::exception &)
{
    return false;
}

bool copyVerified(const fs::path &previous, const fs::path &target, const CookedMesh &old,
                  uint64_t digest, CookedMesh &result)
{
    std::vector<uint8_t> bytes;
    if (!verify(previous, old, digest, bytes, result)) return false;
    io::Writer writer(target);
    writer.bytes(bytes.data(), bytes.size());
    writer.finish();
    return true;
}

class CookLock
{
    HANDLE handle_;

  public:
    explicit CookLock(const fs::path &root)
    {
        handle_ = CreateFileW((root / L".cook.lock").c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                              FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE)
            throw std::system_error(GetLastError(), std::system_category(), "Opening cooker lock");
    }
    ~CookLock()
    {
        CloseHandle(handle_);
    }
};
CookedMesh cook(const world::WorldMesh &mesh, const Input &input, const fs::path &root, DagBuildConfig config,
                const CookWorldOptions &opts, const CookedMesh *previous, const PreviousGeometry *geometry,
                uint64_t &digest, uint32_t &stripped, ModelGeometryCache *models)
{
    const bool force = opts.forceRebuild;
    CookedMesh result;
    result.sourceHash = input.hash;
    if (config.foliageLodMode != FoliageLodMode::None || config.foliageTrimEmptyCards)
    {
        result.error =
            "WorldCooker does not yet wire alpha-mask providers or diffuse-keyed caching for non-default FoliageLodMode";
        return result;
    }
    const bool allowSkinned = allowsSkinned(mesh);
    result.recipe = recipeHash(config, allowSkinned);
    const auto relative = relativePath(input.hash, allowSkinned);
    const auto path = root / relative;
    if (!force && previous && previous->recipe == result.recipe && previous->status == CookStatus::SkippedNonRenderable)
        return *previous;
    if (!force && previous && geometry && ready(previous->status) &&
        previous->recipe == result.recipe && previous->snanRelPath == relative)
    {
        const auto index = size_t(previous - geometry->Meshes().data());
        bool linked = false;
        if (const auto *found = geometry->Target() == root ? geometry->Take(index, &linked) : nullptr; found && linked)
        {
            digest = geometry->Digest(index);
            return *found;
        }
        if (copyVerified(opts.reuseDirectory / relative, path, *previous, geometry->Digest(index), result))
        {
            digest = geometry->Digest(index); // Of the exact bytes in the new package.
            return result;
        }
    }
    if (geometry) geometry->Leave(relative);
    // Untagged objects predate recipe 3 and must be rebuilt.
    const auto tag = fs::path(path).replace_extension(".recipe");
    std::optional<uint64_t> storedRecipe;
    if (!opts.package && fs::exists(tag))
    {
        io::Reader r(tag);
        if (r.remaining == sizeof(uint64_t))
            storedRecipe = r.number<uint64_t>();
        else
            storedRecipe.reset();
    }
    std::error_code ec;
    const auto existingBytes = storedRecipe ? fs::file_size(path, ec) : 0;
    bool reusable = !force && storedRecipe == result.recipe && !ec;
    if (reusable && previous && previous->recipe == result.recipe && ready(previous->status) &&
        existingBytes == previous->diskBytes)
    {
        std::ifstream inputFile(path, std::ios::binary);
        if (reuseMaterials(inputFile, *previous, result)) return result;
        // Broken metadata cannot silently select a different atlas fitting policy.
        reusable = false;
    }
    SnanAsset asset;
    std::vector<RawSubmeshInput> subs;
    std::optional<uint64_t> remember;
    if (reusable && LoadSnanFile(path, asset) && asset.sourceHash == input.hash)
    {
        result.status = CookStatus::CacheHit;
        for (auto &c : asset.clusters)
            if (c.refinedGroup < 0)
                result.totalTris += UnpackClusterTriangleCount(c.packedCounts);
    }
    else
    {
        if (!LoadNifFromMemory(input.bytes(), mesh.path, {.skipSkinned = !allowSkinned, .strippedAlphaBlended = &stripped,
                                                       .alternateTextures = input.alternates}, subs, &result.error))
        {
            if (result.error.ends_with(": No visible supported triangles"))
                result.status = CookStatus::SkippedNonRenderable;
            return result;
        }
        // A few stock rubble and architecture meshes contain NaN half-UVs.
        // Use the loader's missing-UV default for only the affected components.
        for (auto &sub : subs)
            for (auto &vertex : sub.vertices)
                for (float &uv : vertex.uv)
                    if (!std::isfinite(uv))
                        uv = 0;
        const auto key = models ? ModelGeometryCache::Key(subs) : 0;
        if (!models || !models->Get(key, subs, asset))
        {
            if (!BuildSnanAsset(subs, config, asset, &result.error))
                return result;
            if (models) remember = key;
        }
        // The original read computed the source hash. A deferred read
        // in Input::bytes also checks it before returning the bytes.
        asset.sourceHash = input.hash;
        std::ostringstream stream(std::ios::binary);
        if (!WriteSnan(stream, asset, &result.error))
            return result;
        const auto written = stream.view();
        digest = XXH64(written.data(), written.size(), 0);
        std::optional<io::PendingFile> pending;
        std::ofstream out;
        // Nobody uses a package before it is complete. Renaming each file would take as long as writing it.
        if (opts.package) out.open(path, std::ios::binary | std::ios::out | std::ios::noreplace);
        if (!out.is_open())
        {
            pending.emplace(path);
            out.clear();
            out.open(pending->temporary, std::ios::binary | std::ios::trunc);
        }
        out.write(written.data(), std::streamsize(written.size()));
        out.close();
        if (!out)
        {
            if (!pending) fs::remove(path, ec);
            result.error = "Failed writing " + path.string();
            return result;
        }
        if (!opts.package && storedRecipe != result.recipe)
        {
            // If interrupted between these writes, a missing object forces the next build.
            fs::remove(path);
            io::Writer w(tag);
            w.number(result.recipe);
            w.finish();
        }
        if (pending) pending->publish();
        result.status = CookStatus::Cooked;
        for (auto &sub : subs)
            result.totalTris += sub.indices.size() / 3;
    }
    result.snanRelPath = relative;
    result.extents = extentsOf(asset);
    result.diskBytes = fs::file_size(path);
    result.submeshCount = uint32_t(asset.submeshes.size());
    result.clusterCount = uint32_t(asset.clusters.size());
    diffuseUses(result, asset.materials);
    for (const auto &material : asset.materials)
        texture(result.normalPaths, material.normalPath);
    unique(result.normalPaths);
    if (remember) models->Store(*remember, std::move(subs), std::move(asset));
    return result;
}
} // namespace
struct PreviousGeometry::Impl
{
    struct Slot
    {
        std::once_flag once;
        std::optional<CookedMesh> mesh;
        bool linked{};
        std::atomic_bool taken{};
    };
    fs::path root, target;
    std::vector<CookedMesh> meshes;
    std::vector<uint64_t> digests;
    std::unordered_map<std::string_view, size_t> files; // To the first mesh with that file, which has the slot.
    std::unique_ptr<Slot[]> slots;
    std::vector<fs::path> more;
    std::atomic_size_t next{};
    // The read-ahead workers and the cook can reach the same directory
    // together. Limit concurrent directory updates, leaving the reads and
    // digest checks free to run at full concurrency.
    std::counting_semaphore<3> links{3};
    std::vector<std::jthread> pool; // Last, so that its threads end first.

    Slot *check(size_t mesh, std::vector<uint8_t> &bytes)
    {
        const auto file = files.find(meshes[mesh].snanRelPath);
        if (file == files.end()) return nullptr;
        const auto i = file->second;
        auto &slot = slots[i];
        std::call_once(slot.once, [&] {
            const auto &old = meshes[i];
            const auto from = root / old.snanRelPath, to = target / old.snanRelPath;
            bool link = false;
            if (!target.empty() && digests[i])
            {
                links.acquire();
                link = CreateHardLinkW(to.c_str(), from.c_str(), nullptr) != FALSE;
                links.release();
            }
            CookedMesh found;
            if (verify(link ? to : from, old, digests[i], bytes, found))
            {
                slot.mesh = std::move(found);
                slot.linked = link;
            }
            else if (link) remove(i);
        });
        return &slot;
    }
    void remove(size_t i)
    {
        std::error_code ec;
        fs::remove(target / meshes[i].snanRelPath, ec);
    }
    // Afterwards there is no link, and none will be made.
    void leave(size_t i)
    {
        auto &slot = slots[i];
        std::call_once(slot.once, [] {});
        if (slot.linked) remove(i);
        slot.linked = false;
    }
    void run(std::stop_token stop)
    try
    {
        std::vector<uint8_t> bytes;
        for (size_t i; !stop.stop_requested() && (i = next++) < meshes.size() + more.size();)
        {
            if (i < meshes.size())
            {
                // A shared season entry has no local file to verify.
                if (digests[i]) check(i, bytes);
                continue;
            }
            // Whoever needs this file checks it. It only has to be in memory by then.
            std::ifstream in(more[i - meshes.size()], std::ios::binary);
            bytes.resize(4u << 20);
            while (!stop.stop_requested() && in.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(bytes.size()))) {}
        }
    }
    catch (const std::exception &) {} // The cook checks what is left.
};
PreviousGeometry::PreviousGeometry(const fs::path &root, unsigned threads, std::vector<fs::path> more, fs::path target)
    : impl_(std::make_unique<Impl>())
{
    auto &m = *impl_;
    m.root = root;
    m.target = std::move(target);
    if (!m.target.empty()) fs::create_directories(m.target / "meshes");
    try
    {
        const auto manifest = root / "world.sman";
        io::Reader reader(root / "geometry.sidx");
        reader.header(geometryIndexMagic);
        if (reader.number<uint64_t>() != manifestFingerprint(manifest))
            throw std::runtime_error("SMAN checksum mismatch");
        auto meshes = LoadWorldCookManifest(manifest).meshes;
        std::vector<uint64_t> digests(meshes.size());
        reader.bytes(digests.data(), digests.size() * sizeof(uint64_t));
        reader.finish();
        m.slots = std::make_unique<Impl::Slot[]>(meshes.size());
        m.meshes = std::move(meshes);
        m.digests = std::move(digests);
        for (size_t i = 0; i < m.meshes.size(); ++i)
            if (ready(m.meshes[i].status)) m.files.emplace(m.meshes[i].snanRelPath, i);
    }
    catch (const std::exception &e)
    {
        std::clog << std::format("Rebuilding geometry: {}\n", e.what());
    }
    m.more = std::move(more);
    for (unsigned t = 0; t < threads; ++t) m.pool.emplace_back([&m](std::stop_token stop) { m.run(stop); });
}
PreviousGeometry::~PreviousGeometry() = default;
const std::vector<CookedMesh> &PreviousGeometry::Meshes() const { return impl_->meshes; }
uint64_t PreviousGeometry::Digest(size_t mesh) const { return impl_->digests[mesh]; }
const fs::path &PreviousGeometry::Target() const { return impl_->target; }
const CookedMesh *PreviousGeometry::Take(size_t mesh, bool *linked) const
{
    std::vector<uint8_t> bytes;
    auto *slot = impl_->check(mesh, bytes);
    if (!slot || !slot->mesh) return nullptr;
    slot->taken = true;
    if (linked) *linked = slot->linked;
    return &*slot->mesh;
}
void PreviousGeometry::Leave(const std::string &file) const
{
    if (const auto it = impl_->files.find(file); it != impl_->files.end()) impl_->leave(it->second);
}
void PreviousGeometry::RemoveUnused() const
{
    if (impl_->target.empty()) return;
    for (const auto &[file, i] : impl_->files)
        if (!impl_->slots[i].taken) impl_->leave(i);
}
fs::path WorldCookManifest::MeshFile(const CookedMesh &mesh) const
{
    auto file = geometryRoot / mesh.snanRelPath;
    if (!sharedRoot.empty() && !fs::exists(file)) file = sharedRoot / mesh.snanRelPath;
    return file;
}
WorldCookManifest LoadWorldCookManifest(const fs::path &path)
{
    io::Reader r(path);
    r.header(magic);
    WorldCookManifest manifest;
    for (uint32_t n = r.count(UINT32_MAX); n; --n)
    {
        auto &m = manifest.meshes.emplace_back();
        m.status = CookStatus(r.number<uint32_t>());
        if (m.status > CookStatus::Failed)
            throw std::runtime_error("Invalid SMAN status");
        m.sourceHash = r.number<uint64_t>();
        m.recipe = r.number<uint64_t>();
        m.totalTris = r.number<uint64_t>();
        m.diskBytes = r.number<uint64_t>();
        m.submeshCount = r.number<uint32_t>();
        m.clusterCount = r.number<uint32_t>();
        m.snanRelPath = r.string();
        m.error = r.string();
        m.diffusePaths = readPaths(r);
        m.normalPaths = readPaths(r);
        if (ready(m.status) && m.snanRelPath != relativePath(m.sourceHash) &&
            m.snanRelPath != relativePath(m.sourceHash, true))
            throw std::runtime_error("Invalid SMAN asset path");
    }
    r.finish();
    collectPaths(manifest);
    return manifest;
}
namespace
{
struct BuildingBounds
{
    std::array<float, 3> lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    size_t triangles{};

    static std::array<float, 3> rotateForward(const std::array<float, 3> &v, const std::array<float, 3> &rot)
    {
        const float cz = std::cos(rot[2]), sz = std::sin(rot[2]);
        const float cy = std::cos(rot[1]), sy = std::sin(rot[1]);
        const float cx = std::cos(rot[0]), sx = std::sin(rot[0]);
        // Row-vector v * Rz(-rz) * Ry(-ry) * Rx(-rx), matching SceneBuilder::MakeSkyrimRefTransform.
        const float x1 = v[0] * cz + v[1] * sz;
        const float y1 = -v[0] * sz + v[1] * cz;
        const float z1 = v[2];
        const float x2 = x1 * cy - z1 * sy;
        const float y2 = y1;
        const float z2 = x1 * sy + z1 * cy;
        return {x2, y2 * cx + z2 * sx, -y2 * sx + z2 * cx};
    }

    static std::array<float, 3> rotateInverse(const std::array<float, 3> &v, const std::array<float, 3> &rot)
    {
        const float cz = std::cos(rot[2]), sz = std::sin(rot[2]);
        const float cy = std::cos(rot[1]), sy = std::sin(rot[1]);
        const float cx = std::cos(rot[0]), sx = std::sin(rot[0]);
        // Row-vector v * Rx(+rx) * Ry(+ry) * Rz(+rz).
        const float x1 = v[0];
        const float y1 = v[1] * cx - v[2] * sx;
        const float z1 = v[1] * sx + v[2] * cx;
        const float x2 = x1 * cy + z1 * sy;
        const float y2 = y1;
        const float z2 = -x1 * sy + z1 * cy;
        return {x2 * cz - y2 * sz, x2 * sz + y2 * cz, z2};
    }

    bool add(const world::VirtualFileSystem &vfs, world::CityPart &part, const world::WorldInstance &proxy,
             bool requireOpaque)
    {
        std::vector<uint8_t> bytes;
        std::vector<RawSubmeshInput> shapes;
        // Default load omits both skinned and pure blended shapes.
        for (const auto &swap : part.alternateTextures)
            if (!vfs.Exists(swap.diffuse) || !vfs.Exists(swap.normal) ||
                (!swap.mask.empty() && (!vfs.Exists(swap.mask) || !vfs.Exists(swap.environment))))
                return false;
        if (!vfs.ReadFile(part.path, bytes) || !LoadNifFromMemory(bytes, part.path,
            {.alternateTextures = part.alternateTextures}, shapes, part.sourceHash))
            return false;
        const auto &r = part.instance;
        const float invProxyScale = 1.f / (proxy.scale > 0.f ? proxy.scale : 1.f);
        const float partScale = r.scale > 0.f ? r.scale : 1.f;
        bool opaque = false;
        for (const auto &shape : shapes)
        {
            if (shape.material.diffusePath.empty()) return false;
            opaque |= !(shape.material.flags & (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend));
            triangles += shape.indices.size() / 3;
            for (auto index : shape.indices)
            {
                const auto &vp = shape.vertices[index].position;
                const auto wr = rotateForward({vp[0] * partScale, vp[1] * partScale, vp[2] * partScale}, r.rot);
                const auto rel = rotateInverse({(wr[0] + r.pos[0] - proxy.pos[0]) * invProxyScale,
                                                (wr[1] + r.pos[1] - proxy.pos[1]) * invProxyScale,
                                                (wr[2] + r.pos[2] - proxy.pos[2]) * invProxyScale}, proxy.rot);
                for (unsigned j = 0; j != 3; ++j)
                {
                    if (!std::isfinite(rel[j])) return false;
                    lo[j] = std::min(lo[j], rel[j]);
                    hi[j] = std::max(hi[j], rel[j]);
                }
            }
        }
        return opaque || !requireOpaque;
    }

    bool matches(const BuildingBounds &proxy, bool exactStem = false) const
    {
        if (triangles <= proxy.triangles) return false;
        for (unsigned j = 0; j != 3; ++j)
        {
            const float size = proxy.hi[j] - proxy.lo[j];
            const float detailSize = hi[j] - lo[j];
            if (!(size > 0.f) || !(detailSize > 0.f)) return false;
            const float overlap = std::min(hi[j], proxy.hi[j]) - std::max(lo[j], proxy.lo[j]);
            const float minOverlap = exactStem ? (j == 2u ? 0.25f : 0.45f) : 0.60f;
            if (overlap < minOverlap * size) return false;
            const float margin = exactStem
                ? std::max(0.85f * size, 768.f)
                : ((j == 2u) ? std::max(0.45f * size, 384.f) : std::max(0.35f * size, 256.f));
            if (std::abs(lo[j] - proxy.lo[j]) > margin || std::abs(hi[j] - proxy.hi[j]) > margin)
                return false;
            const float maxScale = exactStem ? std::max(2.6f * size, size + 1024.f) : std::max(1.85f * size, size + 512.f);
            if (detailSize < (exactStem ? 0.65f : 0.70f) * size || detailSize > maxScale)
                return false;
        }
        return true;
    }
};
}

bool RegisterAlternateMesh(SwldWorldData &world, world::CityPart &part)
{
    if (part.alternateTextures.empty() || part.alternateTextures.size() > 64 || !part.sourceHash ||
        part.path.starts_with(alternatePrefix) || part.instance.type != world::FormType::Static) return false;
    const auto key = alternateHash(part.sourceHash, part.alternateTextures);
    if (!key || key == part.sourceHash) return false;
    const auto path = alternatePath(key);
    auto it = std::ranges::find(world.meshes, path, &world::WorldMesh::path);
    const auto index = uint32_t(it - world.meshes.begin());
    if (it == world.meshes.end())
    {
        world.meshes.push_back({path, world::FormType::Static});
        world.alternateMeshes.emplace(index, world::AlternateMesh{part.path, part.sourceHash, key, part.alternateTextures});
    }
    else
    {
        auto found = world.alternateMeshes.find(index);
        if (found == world.alternateMeshes.end() || found->second.path != part.path ||
            found->second.sourceHash != part.sourceHash || found->second.textures != part.alternateTextures)
            return false;
    }
    part.instance.meshIndex = index;
    return true;
}

void PrepareCityBuildings(SwldWorldData &world, std::span<world::CityBuilding> plans,
                          const world::VirtualFileSystem &vfs)
{
    const auto threads = std::thread::hardware_concurrency();
    if (world.houseCandidates.size() <= world::maxCityHouses)
    {
        ParallelFor(world.houseCandidates.size(), threads, [&](size_t i) {
            auto &h = world.houseCandidates[i];
            h.sourceHash = 0;
            if (h.child.meshIndex >= world.meshes.size()) return;
            const auto &path = world.meshes[h.child.meshIndex].path;
            std::vector<uint8_t> bytes;
            std::vector<RawSubmeshInput> shapes;
            if (!world::IsCityHousePath(path) || !vfs.ReadFile(path, bytes) || bytes.size() > (64ull << 20) ||
                !LoadNifFromMemory(bytes, path, {.requireRigidShell = true}, shapes, h.sourceHash))
                h.sourceHash = 0;
        });
    }
    const auto preflight = [&](world::CityBuilding &plan) {
        if (!plan.rejection.empty()) return;
        world::CityPart original{plan.proxy, world.meshes.at(plan.proxy.meshIndex).path};
        BuildingBounds proxy, detail;
        if (!proxy.add(vfs, original, plan.proxy, false))
        {
            plan.rejection = "unreadable proxy mesh";
            return;
        }
        plan.proxySourceHash = original.sourceHash;
        for (auto &dep : plan.dependencies)
        {
            // The inn's stock LOD proxy is entirely alpha-tested. It supplies
            // a pose and a source hash. The full building that replaces it
            // must pass the opaque geometry test and commit before its porch.
            if (plan.keepAnchor && plan.requiredDetail && dep.instance == original.instance &&
                dep.path == original.path && dep.alternateTextures.empty())
                dep.sourceHash = original.sourceHash;
            else if (!BuildingBounds{}.add(vfs, dep, plan.proxy, true))
                plan.rejection = "missing or non-renderable dependency " + dep.path;
        }
        for (auto &part : plan.parts)
            if (!detail.add(vfs, part, plan.proxy, true))
                plan.rejection = "missing or non-renderable building " + part.path;
        if (!plan.rejection.empty()) return;
        if (plan.keepAnchor)
        {
            // Additive proposals cannot use the replacement bounds test. Only
            // accept exact geometry from each verified anchor and its parts.
            const bool barracks = plan.parts.size() == 1 && plan.proxySourceHash == 0xf0a9d6efcad6d709ull &&
                                  plan.parts[0].sourceHash == 0x103779e49fa76829ull;
            const bool house = plan.parts.size() == 2 && plan.proxySourceHash == 0xb70650b1595f4fc9ull &&
                               plan.parts[0].sourceHash == 0x5f5b1333457d1ac2ull &&
                               plan.parts[1].sourceHash == 0x0109fd3a1c4d3edbull;
            const bool porch = plan.requiredDetail && plan.parts.size() == 3 &&
                               plan.proxySourceHash == 0xa4923e237e7a43e5ull &&
                               plan.parts[0].sourceHash == 0xa92b2792e1dee00eull &&
                               plan.parts[1].sourceHash == 0xf64e5b3c8eb31830ull &&
                               plan.parts[2].sourceHash == 0xf64e5b3c8eb31830ull &&
                               std::ranges::all_of(plan.parts, [](const auto &p) { return p.alternateTextures.size() == 3; });
            if (!barracks && !house && !porch)
            {
                plan.rejection = "unverified anchor or attachment NIF";
                return;
            }
        }
        else
        {
            auto fileStemOf = [](std::string_view p) {
                const size_t s = p.find_last_of('\\');
                std::string_view f = s == std::string_view::npos ? p : p.substr(s + 1);
                if (f.ends_with(".nif")) f.remove_suffix(4);
                return f;
            };
            std::string_view pStem = fileStemOf(original.path);
            for (std::string_view suf : {"_lod02", "lod02", "_lod01", "lod01", "_lod", "lod"}) {
                if (pStem.size() > suf.size() && pStem.ends_with(suf)) {
                    pStem.remove_suffix(suf.size());
                    break;
                }
            }
            const bool exactStem = plan.parts.size() == 1 && fileStemOf(plan.parts[0].path) == pStem;
            if (!detail.matches(proxy, exactStem))
            {
                plan.rejection = "detail does not improve geometry or falls outside proxy footprint";
                return;
            }
        }
    };
    ParallelFor(plans.size(), threads, [&](size_t i) { preflight(plans[i]); });
    // New meshes get their numbers in the order of the plans.
    for (auto &plan : plans)
    {
        if (!plan.rejection.empty()) continue;
        for (auto &part : plan.parts)
        {
            if (!part.alternateTextures.empty())
            {
                if (!RegisterAlternateMesh(world, part)) plan.rejection = "conflicting texture variant alias";
                continue;
            }
            auto it = std::ranges::find(world.meshes, part.path, &world::WorldMesh::path);
            part.instance.meshIndex = uint32_t(it - world.meshes.begin());
            if (it == world.meshes.end()) world.meshes.push_back({part.path, world::FormType::Static});
        }
    }
}

std::string ApplyCityBuildings(SwldWorldData &world, std::span<world::CityBuilding> plans,
                               const WorldCookManifest &manifest, const SnanTextureAtlas &diffuse,
                               const SnanTextureAtlas *normal)
{
    std::string report;
    std::unordered_set<uint32_t> replaced;
    size_t anchors = 0, supplemented = 0, attachments = 0;
    std::vector<world::WorldInstance> additions;
    for (auto &plan : plans)
    {
        auto &p = plan.proxy;
        anchors += plan.keepAnchor;
        if (plan.keepAnchor && plan.rejection.empty())
        {
            if (plan.parts.empty() || plan.dependencies.size() != 1 || plan.dependencies.front().instance != p ||
                std::ranges::any_of(plan.parts, [&](const auto &part) {
                    return std::ranges::binary_search(world.instances, part.instance.formId, {},
                                                      &world::WorldInstance::formId);
                }))
                plan.rejection = "missing anchor or duplicate attachment";
        }
        if (plan.requiredDetail && plan.rejection.empty())
        {
            const auto match = std::ranges::find(additions, plan.requiredDetail, &world::WorldInstance::formId);
            if (!replaced.contains(p.formId) || match == additions.end() ||
                match->meshIndex >= manifest.meshes.size() ||
                manifest.meshes[match->meshIndex].sourceHash != 0x796319c5f740b74aull)
                plan.rejection = "required detailed inn unavailable or changed";
        }
        auto checkPart = [&](const world::CityPart &part) {
            const auto index = part.instance.meshIndex;
            if (index >= manifest.meshes.size() || index >= world.meshes.size())
                return "unavailable model " + part.path;
            const auto &mesh = manifest.meshes[index];
            auto expected = part.sourceHash;
            if (!part.alternateTextures.empty())
            {
                expected = alternateHash(part.sourceHash, part.alternateTextures);
                const auto it = world.alternateMeshes.find(index);
                if (world.meshes[index].path != alternatePath(expected) || it == world.alternateMeshes.end() ||
                    it->second.path != part.path || it->second.textures != part.alternateTextures)
                    return "unavailable alternate model " + part.path;
                for (const auto &swap : part.alternateTextures)
                    if (!std::ranges::binary_search(mesh.diffusePaths, swap.diffuse) ||
                        !std::ranges::binary_search(mesh.normalPaths, swap.normal) ||
                        !normal || normal->kind != AtlasKind::Normal || !normal->FindSlice(swap.normal))
                        return "missing swapped material " + swap.diffuse;
            }
            else if (world.meshes[index].path != part.path)
                return "unavailable model " + part.path;
            if (!ready(mesh.status) || !mesh.clusterCount || !mesh.diskBytes || mesh.snanRelPath.empty() ||
                mesh.sourceHash != expected || mesh.diffusePaths.empty())
                return "failed, changed or empty geometry " + part.path;
            for (const auto &path : mesh.diffusePaths)
                if (!diffuse.FindSlice(path)) return "missing diffuse slice " + path;
            return std::string{};
        };
        if (plan.rejection.empty())
        {
            if (p.meshIndex >= manifest.meshes.size() || manifest.meshes[p.meshIndex].sourceHash != plan.proxySourceHash)
                plan.rejection = "proxy changed during cook";
            for (const auto &part : plan.parts)
                if (auto error = checkPart(part); !error.empty()) plan.rejection = std::move(error);
            for (const auto &dep : plan.dependencies)
            {
                const auto it = std::ranges::lower_bound(world.instances, dep.instance.formId, {}, &world::WorldInstance::formId);
                if (it == world.instances.end() || *it != dep.instance) plan.rejection = "changed dependency " + dep.path;
                else if (auto error = checkPart(dep); !error.empty()) plan.rejection = std::move(error);
            }
        }
        report += std::format("{:08X} {} ", p.formId, world.meshes.at(p.meshIndex).path);
        if (!plan.rejection.empty())
        {
            report += "retained (" + plan.rejection + ")\n";
            continue;
        }
        // Keep the original near-cell exclusion for the entire compound. Child
        // form IDs are distinct, and records are sorted again after all swaps.
        auto it = std::ranges::lower_bound(world.instances, p.formId, {}, &world::WorldInstance::formId);
        if (it == world.instances.end() || *it != p || plan.parts.empty())
            throw std::runtime_error("World changed during city detail cook");
        report += plan.keepAnchor ? "supplemented" : "replaced";
        for (const auto &part : plan.parts)
        {
            auto r = part.instance;
            r.worldspaceFormId = p.worldspaceFormId;
            r.cellX = p.cellX;
            r.cellY = p.cellY;
            additions.push_back(r);
            report += std::format(" {:08X} {}", r.formId, part.path);
        }
        report += "\n";
        if (plan.keepAnchor)
        {
            ++supplemented;
            attachments += plan.parts.size();
        }
        else replaced.insert(p.formId);
    }
    std::erase_if(world.instances, [&](const auto &r) { return replaced.contains(r.formId); });
    world.instances.append_range(additions);
    std::ranges::sort(world.instances, {}, &world::WorldInstance::formId);
    world.stats.active = world.instances.size();
    world.stats.statics += additions.size() - replaced.size();
    world.stats.uniqueNifs = world.meshes.size();
    report += ApplyStandaloneHouses(world, manifest, diffuse, normal);
    return std::format("City buildings: {} of {} proxies replaced with {} detailed placements; "
                       "{} of {} anchors supplemented; {} total placements added\n",
                       replaced.size(), plans.size() - anchors, additions.size() - attachments,
                       supplemented, anchors, additions.size()) + report;
}

WorldCookStats CookWorld(const SwldWorldData &world, const world::VirtualFileSystem &vfs, const fs::path &root,
                         const CookWorldOptions &opts, WorldCookManifest &manifest)
{
    const auto start = std::chrono::steady_clock::now();
    fs::create_directories(root);
    CookLock lock(root);
    const auto manifestPath = root / "tamriel.sman";
    const bool shared = opts.memo && !opts.memo->root.empty();
    const bool begun = opts.previous && opts.previous->Target() == root;
    if (opts.package && ((!opts.writeReuseIndex && !shared) || fs::exists(manifestPath) || (!begun && fs::exists(root / "meshes"))))
        throw std::invalid_argument("Package builds require a new mesh directory and a reuse index");
    fs::create_directories(root / "meshes");
    WorldCookManifest prior, next;
    std::optional<PreviousGeometry> opened;
    const PreviousGeometry *geometry{};
    if (!opts.forceRebuild && !opts.reuseDirectory.empty())
    {
        if (fs::exists(manifestPath))
            throw std::invalid_argument("Use an empty cooker output folder with --reuse-cache");
        geometry = opts.previous ? opts.previous
            : &opened.emplace(opts.reuseDirectory, 0u, std::vector<fs::path>{}, opts.linkReuse ? root : fs::path{});
    }
    else if (!shared && !opts.forceRebuild && fs::exists(manifestPath))
    {
        // Metadata is recoverable from the independently published SNAN objects.
        try
        {
            prior = LoadWorldCookManifest(manifestPath);
        }
        catch (const std::runtime_error &)
        {
            prior = {};
        }
    }
    std::map<std::pair<uint64_t, uint64_t>, const CookedMesh *> records;
    const auto &known = geometry ? geometry->Meshes() : prior.meshes;
    for (auto &m : known)
        records[{m.sourceHash, m.recipe}] = &m;
    size_t count = world.meshes.size();
    if (opts.maxMeshes)
        count = std::min(count, opts.maxMeshes);
    next.meshes.resize(count);
    std::array<std::unordered_map<uint64_t, size_t>, 2> byHash;
    std::mutex hashMutex;
    std::vector<size_t> owner(count);
    std::vector<uint64_t> verified(count);
    std::vector<uint32_t> stripped(count);
    std::vector<Source> sources(count);
    const auto oldSources = !known.empty() && opts.fastSources && !opts.reuseDirectory.empty()
        ? loadSources(opts.reuseDirectory) : std::unordered_map<std::string, Source>{};
    std::atomic_size_t finished{};
    // Process tree paths first so aliases with identical bytes share their
    // dilated DAG. Each worker only holds the source bytes for its current job.
    for (bool tree : {true, false})
    {
        std::vector<size_t> indices;
        for (size_t i = 0; i < count; ++i)
            if ((world.meshes[i].type == world::FormType::Tree) == tree)
                indices.push_back(i);
        auto cfg = opts.dagConfig;
        cfg.foliageBorderDilation |= tree;
        std::optional<ModelGeometryCache> models;
        if (!shared && opts.geometryCacheBytes && !indices.empty())
        {
            models.emplace(opts.geometryCacheBytes);
            // Size is only a scheduling hint. Texture variants are often the
            // same size to within a few KiB. Handle nearby sizes together so
            // a small cache can find them. Read and verify each source as usual.
            std::vector<uint64_t> bucket(count);
            const auto &loose = vfs.IndexedLoose();
            ParallelFor(indices.size(), opts.threads, [&](size_t j) {
                const size_t i = indices[j];
                const auto alt = world.alternateMeshes.find(uint32_t(i));
                const auto &path = alt == world.alternateMeshes.end() ? world.meshes[i].path : alt->second.path;
                if (const auto it = loose.find(path); it != loose.end())
                {
                    std::error_code ec;
                    const auto bytes = fs::file_size(it->second, ec);
                    if (!ec) bucket[i] = bytes / (32u << 10);
                }
            });
            std::stable_sort(indices.begin(), indices.end(), [&](size_t a, size_t b) { return bucket[a] > bucket[b]; });
        }
        ParallelFor(indices.size(), opts.threads, [&](size_t j) {
            const size_t i = indices[j];
            struct Step
            {
                const CookWorldOptions &opts;
                std::atomic_size_t &finished;
                size_t total;
                ~Step()
                {
                    if (const auto n = ++finished; opts.progress) opts.progress(n, total);
                }
            } step{opts, finished, count};
            owner[i] = i;
            try
            {
                Input input;
                std::vector<uint8_t> bytes;
                const auto alias = world.alternateMeshes.find(uint32_t(i));
                const bool variant = alias != world.alternateMeshes.end();
                if (variant != world.meshes[i].path.starts_with(alternatePrefix))
                    throw std::runtime_error("Missing MODS recipe (requires integrated scan)");
                const auto &source = variant ? alias->second.path : world.meshes[i].path;
                const auto read = [&](world::SourceIdentity *identity = nullptr) {
                    const bool ok = identity
                        ? vfs.ReadOrMatch(source, bytes, *identity, nullptr) == world::SourceRead::Read
                        : vfs.ReadFile(source, bytes);
                    if (!ok)
                        throw std::runtime_error(vfs.Exists(source) ? "Mesh present in VFS but unreadable"
                                                                   : "Mesh absent from VFS");
                    return ComputeFnv1a64(bytes.data(), bytes.size());
                };
                std::optional<uint64_t> seenHash;
                std::optional<bool> animated;
                if (shared)
                {
                    if (const auto it = opts.memo->sources.find(source); it != opts.memo->sources.end()) seenHash = it->second;
                }
                // The memo covers the current base. Only paths absent from it
                // need their own identities in a season's source index.
                if (!seenHash && opts.writeReuseIndex)
                {
                    auto &seen = sources[i];
                    if (const auto it = oldSources.find(source); it != oldSources.end() &&
                        vfs.Identify(source, seen.identity) && it->second.identity == seen.identity)
                    {
                        seenHash = it->second.hash;
                        if (it->second.animated) animated = it->second.animated == 2;
                    }
                    // For a new model take the identity and bytes from the same handle.
                    // A concurrent writer forces a content read without a reusable stamp.
                    else seenHash = read(&seen.identity);
                }
                input.hash = seenHash ? *seenHash : read();
                const auto raw = input.hash;
                input.bytes = [&, raw]() -> const std::vector<uint8_t> & {
                    if (bytes.empty() && read() != raw) throw std::runtime_error("Mesh changed during the build");
                    return bytes;
                };
                sources[i].hash = raw;
                if (variant)
                {
                    const auto &a = alias->second;
                    if (input.hash != a.sourceHash || a.textures.empty() ||
                        alternateHash(input.hash, a.textures) != a.cookedHash ||
                        world.meshes[i].path != alternatePath(a.cookedHash))
                        throw std::runtime_error("MODS source changed after validation");
                    input.alternates = a.textures;
                    input.hash = a.cookedHash;
                }
                const bool restPose = allowsSkinned(world.meshes[i]);
                {
                    std::lock_guard guard(hashMutex);
                    auto [it, inserted] = byHash[restPose].emplace(input.hash, i);
                    if (!inserted)
                    {
                        owner[i] = it->second;
                        return;
                    }
                }
                if (shared)
                {
                    const auto found = std::as_const(opts.memo->meshes).find({input.hash, recipeHash(cfg, restPose)});
                    if (found != opts.memo->meshes.end())
                    {
                        next.meshes[i] = found->second;
                        if (ready(next.meshes[i].status)) next.meshes[i].status = CookStatus::CacheHit;
                        return;
                    }
                }
                const auto it = std::as_const(records).find({input.hash, recipeHash(cfg, restPose)});
                const auto *previous = it == records.end() ? nullptr : it->second;
                next.meshes[i] = cook(world.meshes[i], input, root, cfg, opts, previous, geometry,
                                      verified[i], stripped[i], models ? &*models : nullptr);
                if (!bytes.empty()) animated = NifHasTransformAnimationData(bytes);
                next.meshes[i].animated = animated;
                if (opts.cooked && ready(next.meshes[i].status)) opts.cooked(next.meshes[i]);
            }
            catch (const std::exception &e)
            {
                next.meshes[i].error = e.what();
            }
        });
    }
    if (geometry) geometry->RemoveUnused();
    // Which of several equal sources did the work is a matter of timing. The records always name the first.
    std::vector<size_t> named(count);
    for (size_t i = 0; i < count; ++i) named[i] = i;
    const auto turn = [&](size_t i) { return std::pair(world.meshes[i].type != world::FormType::Tree, i); };
    for (size_t i = 0; i < count; ++i)
    {
        auto &name = named[owner[i]];
        if (turn(i) < turn(name)) name = i;
        if (owner[i] != i) next.meshes[i] = next.meshes[owner[i]];
    }
    WorldCookStats stats;
    for (size_t i = 0; i < count; ++i)
    {
        auto &m = next.meshes[i];
        const auto &name = world.meshes[named[owner[i]]].path, &used = world.meshes[owner[i]].path;
        if (m.error.starts_with(used)) m.error.replace(0, used.size(), name);
        if (named[owner[i]] != i && ready(m.status)) m.status = CookStatus::CacheHit;
        if (owner[i] == i) stats.totalDiskBytes += m.diskBytes;
        switch (m.status)
        {
        case CookStatus::Cooked:
            ++stats.cooked;
            break;
        case CookStatus::CacheHit:
            ++stats.cacheHits;
            break;
        case CookStatus::SkippedNonRenderable:
            ++stats.skippedNonRenderable;
            break;
        case CookStatus::Failed:
            ++stats.failed;
            break;
        }
        stats.strippedAlphaBlended += stripped[i];
        stats.totalInputTris += m.totalTris;
        stats.totalClusters += m.clusterCount;
    }
    stats.totalMeshes = count;
    next.geometryRoot = root;
    if (shared) next.sharedRoot = opts.memo->root;
    collectPaths(next);
    save(manifestPath, next);
    const auto sourceOf = [&](size_t i) -> const std::string & {
        const auto alias = world.alternateMeshes.find(uint32_t(i));
        return alias == world.alternateMeshes.end() ? world.meshes[i].path : alias->second.path;
    };
    if (opts.writeReuseIndex) saveReuseIndex(root, manifestPath, next, owner, opts.threads, verified);
    if (opts.writeReuseIndex)
    {
        std::map<std::string, Source> stable;
        for (size_t i = 0; i < count && opts.started; ++i)
        {
            // Files written in the same clock tick can share a change time.
            auto &s = sources[i];
            if (const auto animated = next.meshes[i].animated) s.animated = *animated ? 2 : 1;
            if (s.hash && s.identity.volume && s.identity.changed + 2'500'000 < opts.started) stable.emplace(sourceOf(i), s);
        }
        saveSources(root, stable);
    }
    if (opts.memo && !shared)
    {
        opts.memo->root = root;
        for (size_t i = 0; i < count; ++i)
        {
            const auto &m = next.meshes[i];
            if (m.status == CookStatus::Failed) continue;
            opts.memo->sources.emplace(sourceOf(i), sources[i].hash);
            opts.memo->meshes.try_emplace({m.sourceHash, m.recipe}, m);
        }
    }
    manifest = std::move(next);
    stats.wallTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return stats;
}
world::AnimationCatalog ExtractWorldAnimations(const SwldWorldData &world, const world::VirtualFileSystem &vfs,
                                               const WorldCookManifest &manifest, unsigned threads,
                                               const fs::path &previous, const fs::path &output)
{
    world::AnimationCatalog out;
    out.loadOrderHash = world.loadOrderHash;
    out.worldspaceFormId = world.worldspaceFormId;
    const size_t count = std::min(world.meshes.size(), manifest.meshes.size());
    std::vector<size_t> candidates;
    uint64_t key = 1; // Increase when the rigid spin extraction changes.
    for (size_t i = 0; i < count; ++i)
    {
        const auto &mesh = manifest.meshes[i];
        if (!ready(mesh.status) || mesh.submeshCount == 0 || mesh.submeshCount > 64 ||
            world.alternateMeshes.contains(uint32_t(i)) || !mesh.animated.value_or(true))
            continue;
        candidates.push_back(i);
        const std::array<uint64_t, 4> fields{i, mesh.sourceHash, mesh.recipe, mesh.submeshCount};
        key = XXH64(fields.data(), sizeof(fields), key);
    }
    if (candidates.empty()) return out;
    // The SANI reader checks world and load order. Bind the decoded parts to the
    // complete ordered set of eligible NIFs, including those that yielded no spins.
    const auto digest = [&](const world::AnimationCatalog &catalog) {
        static_assert(sizeof(world::AnimatedMeshPart) == 48);
        return uint64_t(XXH64(catalog.parts.data(), catalog.parts.size() * sizeof(world::AnimatedMeshPart), key));
    };
    constexpr uint32_t indexMagic = 0x58494153; // SAIX
    const auto save = [&](const world::AnimationCatalog &catalog) {
        if (output.empty() || catalog.parts.empty()) return;
        io::Writer index(output / "animation.sidx");
        index.number(indexMagic);
        index.number(1u);
        index.number(digest(catalog));
        index.finish();
    };
    if (!previous.empty())
    {
        std::optional<world::AnimationCatalog> prior;
        try
        {
            io::Reader index(previous / "animation.sidx");
            index.header(indexMagic);
            const auto expected = index.number<uint64_t>();
            index.finish();
            auto read = world::LoadAnimationCatalog(previous / "world.sani", world.loadOrderHash, world.worldspaceFormId);
            if (expected == digest(read)) prior = std::move(read);
        }
        catch (const std::runtime_error &) {} // An older or damaged cache is a miss.
        if (prior)
        {
            save(*prior);
            return std::move(*prior);
        }
    }
    std::atomic_bool complete{true};
    std::vector<std::vector<world::AnimatedMeshPart>> perMesh(count);
    ParallelFor(candidates.size(), threads, [&](size_t n) {
        const auto i = candidates[n];
        const auto &cooked = manifest.meshes[i];
        std::vector<uint8_t> bytes;
        if (!vfs.ReadFile(world.meshes[i].path, bytes))
        {
            complete = false;
            return;
        }
        if (!NifHasTransformAnimationData(bytes))
        {
            // A marker can disappear if a file changes between cooking and
            // extraction. Do not index an omission against the old revision.
            if (cooked.animated.value_or(false) ||
                ComputeFnv1a64(bytes.data(), bytes.size()) != cooked.sourceHash)
                complete = false;
            return;
        }
        std::vector<RawSubmeshInput> subs;
        std::vector<RigidSpin> spins;
        uint64_t hash{};
        NifLoadOptions loadOpts;
        loadOpts.skipSkinned = !allowsSkinned(world.meshes[i]);
        loadOpts.outSubmeshSpins = &spins;
        if (!LoadNifFromMemory(bytes, world.meshes[i].path, loadOpts, subs, hash) ||
            spins.size() != cooked.submeshCount)
        {
            complete = false;
            return;
        }
        // Never persist a partial scan or a result from a different revision of a NIF.
        if (hash != cooked.sourceHash) complete = false;
        std::vector<world::AnimatedMeshPart> groups;
        for (size_t si = 0; si < spins.size(); ++si)
        {
            const auto &sp = spins[si];
            if (!sp.Active())
                continue;
            const uint64_t bit = 1ull << si;
            bool merged = false;
            for (auto &g : groups)
            {
                if (g.spin == sp)
                {
                    g.submeshMask |= bit;
                    merged = true;
                    break;
                }
            }
            if (!merged)
                groups.push_back({static_cast<uint32_t>(i), 0u, bit, sp});
        }
        const uint64_t fullMask = cooked.submeshCount == 64 ? ~0ull : ((1ull << cooked.submeshCount) - 1ull);
        for (auto &g : groups)
        {
            if (g.submeshMask == fullMask)
                g.flags |= world::kAnimPartWholeMesh;
        }
        perMesh[i] = std::move(groups);
    });
    for (auto &list : perMesh)
        out.parts.append_range(list);
    std::ranges::sort(out.parts, [](const world::AnimatedMeshPart &a, const world::AnimatedMeshPart &b) {
        return a.meshIndex != b.meshIndex ? a.meshIndex < b.meshIndex : a.submeshMask < b.submeshMask;
    });
    if (complete) save(out);
    return out;
}
void MountStockData(world::VirtualFileSystem &vfs, const fs::path &dir, bool textures)
{
    vfs.MountLooseRoot(dir);
    for (int i = 0; i < (textures ? 9 : 2); ++i)
    {
        auto p = dir / std::format("Skyrim - {}{}.bsa", textures ? "Textures" : "Meshes", i);
        if (fs::exists(p))
            vfs.MountArchive(p);
    }
}
} // namespace snan::pipeline
