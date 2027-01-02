#include "pipeline/GrassLod.h"
#include "pipeline/BinaryFile.h"
#include "pipeline/DistantTextureAtlas.h"
#include <array>
#include <bit>
#include <xxhash.h>

namespace snan::pipeline
{
namespace
{
constexpr uint32_t magic = 0x444f4c53; // SLOD
constexpr uint32_t fourLayerRecipe = 1, twoLayerRecipe = 2;
static_assert(sizeof(GrassLod::Entry) == 20);
static_assert(sizeof(SgrsCellRecord) == 40);

// Fingerprint decoded fields and payloads, never std::string or vector object representations.
// These are cache identities, not authentication of untrusted content.
struct Digest
{
    uint64_t value = 0;
    template <class T> void number(T x) { value = XXH64(&x, sizeof(x), value); }
    template <class T> void data(const T &v)
    {
        number(uint64_t(v.size()));
        if (!v.empty())
            value = XXH64(v.data(), v.size() * sizeof(v[0]), value);
    }
};

uint64_t grassId(const SgrsGrassCache &g)
{
    Digest d;
    // Cards only depend on the version 1 fields. Keep their identity, so cards
    // baked before version 2 stay valid for the same grass.
    d.number(1u);
    d.number(uint64_t(g.meshes.size()));
    for (const auto &m : g.meshes)
    {
        d.data(m.nifPath);
        d.data(m.diffusePath);
        d.number(m.alphaThreshold);
        d.number(m.boundingRadius);
        d.number(m.vertexOffset);
        d.number(m.vertexCount);
        d.number(m.indexOffset);
        d.number(m.indexCount);
    }
    std::vector<std::array<uint32_t, 4>> shape;
    for (const auto &v : g.vertices)
        shape.push_back({std::bit_cast<uint32_t>(v.pos[0]), std::bit_cast<uint32_t>(v.pos[1]),
                         std::bit_cast<uint32_t>(v.pos[2]), v.uvHalf});
    d.data(shape);
    d.data(g.indices);
    d.data(g.cells);
    d.data(g.instances);
    bool anyUncropped = false;
    for (const auto &m : g.meshes)
        if ((m.flags & kSgrsMeshUncroppedComplex) != 0u) { anyUncropped = true; break; }
    if (anyUncropped)
    {
        d.number(0x554E4352u); // "UNCR"
        d.number(2u); // Per-mip diffuse bounds on shared complex sheets.
        for (uint32_t i = 0; i < g.meshes.size(); ++i)
            if ((g.meshes[i].flags & kSgrsMeshUncroppedComplex) != 0u) d.number(i);
    }
    return d.value;
}

uint64_t atlasId(const SnanTextureAtlas &a)
{
    Digest d;
    d.number(a.sliceSize);
    d.number(a.kind);
    d.number(a.format);
    d.number(uint64_t(a.paths.size()));
    for (const auto &p : a.paths)
        d.data(p);
    d.data(a.pixels);
    return d.value;
}

uint64_t payloadId(const GrassLod &lod)
{
    Digest d;
    // Keep old files byte-compatible while binding the new layout to its draw count.
    if (lod.layerCount == 2)
        d.number(twoLayerRecipe);
    d.data(lod.entries);
    d.data(lod.rgba);
    return d.value;
}
} // namespace

uint32_t GrassLod::DiffuseSlice(const SnanTextureAtlas &atlas, const SgrsMeshRecord &mesh)
{
    // Match ResolveGrassDiffuseSlices, including SGRS paths relative to textures.
    auto path = world::NormalizeVirtualPath(mesh.diffusePath);
    if (path.empty())
        return 0;
    if (!path.starts_with("textures\\"))
        path = "textures\\" + path;
    return atlas.FindSlice(path);
}

bool GrassLod::valid(std::span<const uint32_t> slices) const noexcept
{
    std::array<bool, kMaxSgrsMeshes> used{};
    if ((layerCount != 2 && layerCount != 4) || entries.size() > maxSlices || rgba.size() != entries.size() * sliceBytes)
        return false;
    for (const auto &e : entries)
    {
        if (e.mesh >= used.size() || e.mesh >= slices.size() || used[e.mesh] || !e.diffuse || e.diffuse != slices[e.mesh] ||
            e.diffuse >= kMaxAtlasSlices || !(e.radius >= 1.f && e.radius <= 4096.f) || !(std::abs(e.zCenter) <= 4096.f) ||
            !(e.halfHeight > 0.f && e.halfHeight <= e.radius))
            return false;
        used[e.mesh] = true;
    }
    return true;
}

GrassLod LoadGrassLod(const std::filesystem::path &path, const SgrsGrassCache &grass, const SnanTextureAtlas &atlas,
                      std::span<const uint32_t> slices)
{
    io::Reader in(path);
    in.header(magic);
    const auto recipe = in.number<uint32_t>();
    if (recipe != fourLayerRecipe && recipe != twoLayerRecipe)
        throw std::runtime_error("Unknown grass LOD recipe");
    const auto n = in.count(GrassLod::maxSlices);
    const auto gid = in.number<uint64_t>(), aid = in.number<uint64_t>(), digest = in.number<uint64_t>();
    if (in.remaining != n * (sizeof(GrassLod::Entry) + GrassLod::sliceBytes) || slices.size() != grass.meshes.size())
        throw std::runtime_error("Invalid grass LOD size");
    if (gid != grassId(grass) || aid != atlasId(atlas))
        throw std::runtime_error("Grass LOD does not match grass.sgrs and diffuse.satl");
    GrassLod result;
    result.layerCount = recipe == twoLayerRecipe ? 2u : 4u;
    result.entries.resize(n);
    result.rgba.resize(n * GrassLod::sliceBytes);
    if (n)
    {
        in.bytes(result.entries.data(), n * sizeof(GrassLod::Entry));
        in.bytes(result.rgba.data(), result.rgba.size());
    }
    in.finish();
    if (!result.valid(slices) || payloadId(result) != digest)
        throw std::runtime_error("Invalid grass LOD payload");
    return result;
}

static std::vector<uint32_t> diffuseSlices(const SgrsGrassCache &grass, const SnanTextureAtlas &atlas)
{
    std::vector<uint32_t> slices;
    for (const auto &m : grass.meshes)
        slices.push_back(GrassLod::DiffuseSlice(atlas, m));
    return slices;
}

bool ReuseGrassLod(const std::filesystem::path &previous, const std::filesystem::path &path,
                   const SgrsGrassCache &grass, const SnanTextureAtlas &atlas, bool link, uint32_t layerCount)
try
{
    // Stage before checking, so the file we publish is the one we validated.
    constexpr auto limit = 40 + GrassLod::maxSlices * (sizeof(GrassLod::Entry) + GrassLod::sliceBytes);
    std::error_code ec;
    if (std::filesystem::file_size(previous, ec) > limit || ec) return false;
    io::PendingFile file(path);
    if (link) std::filesystem::create_hard_link(previous, file.temporary, ec);
    if (!link || ec) std::filesystem::copy_file(previous, file.temporary);
    if (LoadGrassLod(file.temporary, grass, atlas, diffuseSlices(grass, atlas)).layerCount != layerCount) return false;
    file.publish();
    return true;
}
catch (const std::runtime_error &)
{
    return false; // Missing, stale or damaged cards can always be baked again.
}

void SaveGrassLod(const std::filesystem::path &path, const SgrsGrassCache &grass, const SnanTextureAtlas &atlas,
                  const GrassLod &lod)
{
    if (!lod.valid(diffuseSlices(grass, atlas)))
        throw std::runtime_error("Invalid grass LOD output");
    io::Writer out(path);
    out.number(magic);
    out.number(uint32_t(1));
    out.number(lod.layerCount == 2 ? twoLayerRecipe : fourLayerRecipe);
    out.number(uint32_t(lod.entries.size()));
    out.number(grassId(grass));
    out.number(atlasId(atlas));
    out.number(payloadId(lod));
    if (!lod.entries.empty())
    {
        out.bytes(lod.entries.data(), lod.entries.size() * sizeof(GrassLod::Entry));
        out.bytes(lod.rgba.data(), lod.rgba.size());
    }
    out.finish();
}
} // namespace snan::pipeline
