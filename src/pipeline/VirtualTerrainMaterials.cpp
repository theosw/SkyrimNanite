#include "pipeline/VirtualTerrainMaterials.h"
#include "pipeline/BinaryFile.h"
#include "core/Parallel.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <lz4.h>
#include <lz4hc.h>
#include <xxhash.h>

namespace snan::pipeline {
namespace {
using U = uint32_t;
using Color = std::array<float, 4>;
constexpr U Magic = 0x314d5653; // SVM1
constexpr U Snow = 1u << 24;
constexpr U MaxPaint = LZ4_COMPRESSBOUND(sizeof(TerrainPaint));
constexpr auto Noise = "textures\\terrain\\noise.dds";
constexpr auto Default = "textures\\landscape\\dirt02.dds";
constexpr auto ColorFile = "terrain-diffuse.satl";
constexpr auto NormalFile = "terrain-normal.satl";
constexpr auto IndexFile = "world.svm";

[[noreturn]] void invalid() { throw std::runtime_error("Invalid or stale virtual terrain materials"); }

void checkNativeEdges(const world::VirtualTerrain& terrain, std::span<const world::NativeTerrainHeight> edges) {
    if (edges.size() > terrain.pages.size() * 128) invalid();
    uint64_t previous = 0;
    for (const auto& edge : edges) {
        const U k = edge.sample;
        const uint64_t key = (uint64_t(edge.page) << 16) + k + 1;
        if (key <= previous || edge.page >= terrain.pages.size() || k >= 33 * 33 ||
            (k / 33 != 0 && k / 33 != 32 && k % 33 != 0 && k % 33 != 32) ||
            !edge.height || edge.height == terrain.pages[edge.page].samples[k].height) invalid();
        previous = key;
    }
}

void checkAtlas(const SnanTextureAtlas& a, AtlasKind expected) {
    if (a.kind != expected || a.paths.empty() || a.paths.size() > kAtlasBankSize || a.sliceSize < 8 ||
        a.sliceSize > 256 || !std::has_single_bit(a.sliceSize) ||
        (a.format != AtlasFormat::BC3 && a.format != AtlasFormat::RGBA8) || a.pixels.size() != a.TexelBytes()) invalid();
}

// Average the opaque RGB of the 8x8 mip. This avoids a white/transparent
// 1x1 tail in some landscape sets. BC3 always uses the four-color mode.
Color average(const SnanTextureAtlas& a, U slice) {
    if (!slice) return {84, 76, 66, 0};
    const auto* end = a.pixels.data() + (slice + 1) * (a.pixels.size() / a.paths.size());
    Color sum{};
    if (a.format == AtlasFormat::RGBA8) {
        const auto* p = end - (64 + 16 + 4 + 1) * 4;
        for (int i = 0; i < 64; ++i) for (int c = 0; c < 3; ++c) sum[c] += float(p[4 * i + c]);
    } else {
        const auto rgb = [](const uint8_t* p) -> Color {
            const U w = p[0] | (U(p[1]) << 8);
            return {float(w >> 11) * (255.f / 31), float((w >> 5) & 63) * (255.f / 63),
                    float(w & 31) * (255.f / 31), 0};
        };
        for (int b = 0; b < 4; ++b) {
            const auto* p = end - (4 + 3 - b) * 16 + 8;
            const auto a0 = rgb(p), a1 = rgb(p + 2);
            for (int i = 0; i < 16; ++i) {
                constexpr float t[]{0, 1, 1.f/3, 2.f/3};
                const float f = t[(p[4 + i / 4] >> (2 * (i % 4))) & 3];
                for (int c = 0; c < 3; ++c) sum[c] += a0[c] + (a1[c] - a0[c]) * f;
            }
        }
    }
    for (float& x : sum) x /= 64;
    return sum;
}

U pack(const Color& color, float scale) {
    U result = 0;
    for (U c = 0; c < 4; ++c)
        result |= U(std::clamp(color[c] * scale + .5f, 0.f, 255.f)) << (8 * c);
    return result;
}

void bakePage(const world::LandTile& src, const world::TerrainPage& geom, const std::map<U,U>& bindings,
              U fallback, const std::vector<Color>& colors, TerrainMaterialPage& page, TerrainMaterialStats& stats) {
    TerrainPaint detail{};
    std::array<Color, 289> coarse{};
    std::array<float, 289> weight{};
    for (int quadrant = 0; quadrant < 4; ++quadrant) {
        const auto& q = src.quads[quadrant];
        auto& dst = detail.quads[quadrant];
        std::array<Color, 8> rgb{};
        for (int k = 0; k < 8; ++k) {
            const auto it = bindings.find(q.layers[k]);
            if (it != bindings.end()) dst.palette[k] = it->second;
            if (k == 0) {
                if (dst.palette[0]) ++stats.bases;
                else { ++stats.missing; dst.palette[0] = fallback; }
            }
            rgb[k] = colors[dst.palette[k] & 4095];
            if (dst.palette[k] & Snow) rgb[k][3] = 255.f;
        }
        bool painted = false, normal = false, snow = false;
        const int ox = (quadrant & 1) * 16, oy = (quadrant >> 1) * 16;
        for (int v = 0; v <= 16; ++v) for (int u = 0; u <= 16; ++u) {
            const int at = v * 17 + u;
            auto& w = dst.weights[at];
            U total = 0;
            for (int k = 1; k < 8; ++k) {
                if (dst.palette[k]) w[k] = q.weights[at][k];
                total += w[k];
            }
            painted |= total != 0;
            w[0] = uint8_t(255 - std::min(total, 255u));
            total += w[0];
            Color sample{};
            for (int k = 0; k < 8; ++k) if (w[k]) {
                normal |= (dst.palette[k] & 0xfff000u) != 0;
                snow |= (dst.palette[k] & Snow) != 0;
                for (int c = 0; c < 4; ++c) sample[c] += rgb[k][c] * float(w[k]);
            }
            const int x = ox + u, y = oy + v;
            const auto& tint = geom.samples[y * 33 + x].color;
            for (int c = 0; c < 3; ++c) sample[c] *= float(tint[c]) / 255.f;
            // Separable 1:2:1 low-pass onto the resident 17x17 lattice.
            // An interior quadrant edge appears twice. Give it half weight.
            const float kernel = float((!(x % 2) && x != 16 ? 2 : 1) * (!(y % 2) && y != 16 ? 2 : 1));
            const float factor = kernel / float(total);
            for (int j = y / 2; j <= (y + 1) / 2; ++j) for (int i = x / 2; i <= (x + 1) / 2; ++i) {
                const int dstIndex = j * 17 + i;
                weight[dstIndex] += kernel;
                for (int c = 0; c < 4; ++c) coarse[dstIndex][c] += sample[c] * factor;
            }
        }
        stats.painted += painted;
        stats.normals += normal;
        stats.snow += snow;
    }
    for (int i = 0; i < 289; ++i) page.color[i] = pack(coarse[i], 1.f / weight[i]);
    std::array<char, MaxPaint> temp{};
    const auto n = LZ4_compress_HC(reinterpret_cast<const char*>(&detail), temp.data(), sizeof(detail), MaxPaint, 5);
    if (n <= 0) invalid();
    page.detail.assign(temp.begin(), temp.begin() + n);
}

// Average all owners together once, including diagonal-only corners.
// Sampling either side of a cell boundary now yields the exact same color.
enum class Edges { Reconcile, Verify };
void checkEdges(const world::VirtualTerrain& terrain, std::vector<TerrainMaterialPage>& pages, Edges mode) {
    std::vector<int> lookup(256 * 256, -1);
    for (size_t i = 0; i < pages.size(); ++i) {
        const auto& p = terrain.pages[i];
        if (p.x < -128 || p.x >= 128 || p.y < -128 || p.y >= 128) invalid();
        auto& cell = lookup[(p.y + 128) * 256 + p.x + 128];
        if (cell != -1) invalid();
        cell = int(i);
    }
    for (size_t i = 0; i < pages.size(); ++i) {
        const auto& p = terrain.pages[i];
        const auto edge = [&](int x, int y) {
            std::array<U*, 4> owners{};
            int count = 0;
            for (int dy = y == 0 ? -1 : 0; dy <= (y == 16 ? 1 : 0); ++dy)
                for (int dx = x == 0 ? -1 : 0; dx <= (x == 16 ? 1 : 0); ++dx) {
                    const int u = p.x + 128 + dx, v = p.y + 128 + dy;
                    if (u < 0 || v < 0 || u >= 256 || v >= 256) continue;
                    const int index = lookup[v * 256 + u];
                    if (index < 0) continue;
                    if (size_t(index) < i) return;
                    owners[count++] = &pages[index].color[(y - dy * 16) * 17 + x - dx * 16];
                }
            if (count < 2) return;
            if (mode == Edges::Verify) {
                for (int k = 1; k < count; ++k) if (*owners[k] != *owners[0]) invalid();
                return;
            }
            Color sum{};
            for (int k = 0; k < count; ++k)
                for (U c = 0; c < 4; ++c) sum[c] += float((*owners[k] >> (8 * c)) & 255);
            const auto color = pack(sum, 1.f / float(count));
            for (int k = 0; k < count; ++k) *owners[k] = color;
        };
        for (int v = 0; v <= 16; ++v) {
            edge(0, v);
            edge(16, v);
            if (v && v < 16) { edge(v, 0); edge(v, 16); }
        }
    }
}

uint64_t atlasHash(const SnanTextureAtlas& atlas) {
    uint64_t hash = XXH64(atlas.pixels.data(), atlas.pixels.size(), uint64_t(atlas.format) << 32 | atlas.sliceSize);
    for (const auto& path : atlas.paths) hash = XXH64(path.data(), path.size(), hash);
    return hash;
}
uint64_t geometryHash(const world::VirtualTerrain& terrain) {
    return XXH64(terrain.pages.data(), terrain.pages.size() * sizeof(world::TerrainPage), terrain.order);
}
struct Header {
    U magic, version, world, cells;
    uint64_t order, geometry, diffuse, normal;
    U noise;
    float mean;
};
static_assert(sizeof(Header) == 56);
void validate(const TerrainMaterialPage& p, const TerrainMaterials& data, TerrainPaintUsage& usage) {
    if (p.water != NoTerrainWater && !(p.water > -65536.f && p.water < 65536.f)) invalid();
    TerrainPaint paint;
    if (!p.Decode(paint)) invalid();
    for (const auto& q : paint.quads) {
        for (U i = 0; i < q.palette.size(); ++i) {
            const U entry = q.palette[i];
            if ((entry & 4095u) >= data.diffuse.paths.size() ||
                ((entry >> 12) & 4095u) >= data.normal.paths.size() || (entry >> 25) ||
                (!(entry & 4095u) && entry)) invalid();
            // Unbound overlays have zero weight at every vertex (checked
            // below). The base can carry weight even with a missing map.
            if (i == 0 || entry) {
                usage.layers = std::max(usage.layers, i + 1);
                if (!(entry & 0xfff000u)) usage.pairedMaps = false;
            }
        }
        for (const auto& v : q.weights) {
            U sum = 0;
            for (size_t j = 1; j < v.size(); ++j) {
                if (!q.palette[j] && v[j]) invalid();
                sum += v[j];
            }
            if (v[0] != 255 - std::min(255u, sum)) invalid();
        }
    }
}
} // namespace

bool TerrainPaint::Decode(std::span<const char> detail) noexcept {
    return !detail.empty() && detail.size() <= MaxPaint &&
        LZ4_decompress_safe(detail.data(), reinterpret_cast<char*>(this), int(detail.size()), sizeof(*this)) == sizeof(*this);
}

TerrainMaterials BuildTerrainMaterials(const world::LandSurface& land, const world::VirtualTerrain& terrain,
    SnanTextureAtlas diffuse, SnanTextureAtlas normal, TerrainMaterialStats& stats, unsigned threads) {
    checkAtlas(diffuse, AtlasKind::Diffuse);
    checkAtlas(normal, AtlasKind::Normal);
    const auto domain = world::TerrainDefaults(land);
    if (!land.materials || terrain.pages.empty() || terrain.pages.size() != (domain ? domain->Size() : land.tiles.size()))
        invalid();
    TerrainMaterials result;
    std::vector<Color> colors;
    for (U i = 0; i < diffuse.paths.size(); ++i) colors.push_back(average(diffuse, i));
    std::map<U,U> bindings;
    U fallback = diffuse.FindSlice(Default);
    for (const auto& [form, path] : land.diffuse) {
        const U d = diffuse.FindSlice(path);
        if (!d) continue;
        const auto n = land.materials->normal.find(form);
        const U normalSlice = n == land.materials->normal.end() ? 0 : normal.FindSlice(n->second);
        // Unpainted quadrants use the default dirt diffuse. Reuse its
        // winning LTEX's TX01 when available, including custom map names.
        if (d == fallback && normalSlice) fallback |= normalSlice << 12;
        const bool snow = path.contains("snow") || path.contains("glacier");
        bindings.emplace(form, d | (normalSlice << 12) | (snow ? Snow : 0u));
    }
    result.noise = diffuse.FindSlice(Noise);
    result.noiseMean = result.noise ? colors[result.noise][0] / 255.f : 0.f;
    result.pages.reserve(terrain.pages.size());
    stats = {};
    for (const auto& p : terrain.pages) {
        const world::LandCoord coord{p.x, p.y};
        if (p.x < -128 || p.x >= 128 || p.y < -128 || p.y >= 128) invalid();
        // Count + containment + the unique coordinates checked by
        // checkEdges below require every page in the declared domain.
        if (domain && !domain->Contains(coord)) invalid();
        const auto edge = land.materials->nativeEdges.find(coord);
        if (edge != land.materials->nativeEdges.end()) {
            for (const auto& [k, height] : edge->second) {
                if (k >= p.samples.size()) invalid();
                if (height != p.samples[k].height)
                    result.nativeEdges.push_back({U(result.pages.size()), k, height});
            }
        }
        auto& page = result.pages.emplace_back();
        if (const auto it = land.materials->water.find(coord); it != land.materials->water.end()) {
            page.water = it->second;
            ++stats.water;
        }
    }
    const auto source = [&](world::LandCoord coord) -> const world::LandTile& {
        if (!domain) return land.tiles.at(coord);
        // Empty quadrants use the same fallback as unpainted LAND.
        static constexpr world::LandTile blank{};
        const auto tile = land.tiles.find(coord);
        return tile == land.tiles.end() ? blank : tile->second;
    };
    // Each worker owns complete pages. Only the serial pass above appends
    // edge exceptions, which must stay sorted by page and sample.
    constexpr size_t group = 16;
    std::vector<TerrainMaterialStats> counts((terrain.pages.size() + group - 1) / group);
    ParallelFor(counts.size(), std::min(16u, threads), [&](size_t index) {
        const size_t end = std::min(terrain.pages.size(), (index + 1) * group);
        for (size_t i = index * group; i < end; ++i) {
            const auto& p = terrain.pages[i];
            bakePage(source({p.x, p.y}), p, bindings, fallback, colors, result.pages[i], counts[index]);
        }
    });
    for (const auto& count : counts) {
        stats.bases += count.bases;
        stats.painted += count.painted;
        stats.normals += count.normals;
        stats.snow += count.snow;
        stats.missing += count.missing;
    }
    checkNativeEdges(terrain, result.nativeEdges);
    checkEdges(terrain, result.pages, Edges::Reconcile);
    result.diffuse = std::move(diffuse);
    result.normal = std::move(normal);
    return result;
}

TerrainMaterials BakeTerrainMaterials(const world::VirtualFileSystem& vfs, const world::VirtualFileSystem* fallback,
    const world::LandSurface& land, const world::VirtualTerrain& terrain, unsigned side, unsigned threads,
    std::vector<std::string>& sources, TerrainMaterialStats& stats) {
    if (!land.materials) invalid();
    std::vector<std::string> colors{Default, Noise}, normals;
    for (const auto& [form, path] : land.diffuse) colors.push_back(path);
    for (const auto& [form, path] : land.materials->normal) normals.push_back(path);
    sources.append_range(colors);
    sources.append_range(normals);
    AtlasOptions options;
    options.sliceSize = std::clamp(std::bit_floor(side), 8u, 256u);
    options.threads = threads;
    options.format = AtlasFormat::BC3;
    AtlasDependencies dependencies;
    options.terrainRGB = true;
    auto color = BakeDistantTextureAtlas(vfs, colors, options, fallback, nullptr, &dependencies);
    options.terrainRGB = false;
    options.kind = AtlasKind::Normal;
    auto normal = BakeDistantTextureAtlas(vfs, normals, options, fallback, nullptr, &dependencies);
    dependencies.UpdateProfilePaths(sources);
    return BuildTerrainMaterials(land, terrain, std::move(color), std::move(normal), stats, threads);
}

void SaveTerrainMaterials(const std::filesystem::path& folder, const world::VirtualTerrain& terrain,
                          const TerrainMaterials& data) {
    checkAtlas(data.diffuse, AtlasKind::Diffuse);
    checkAtlas(data.normal, AtlasKind::Normal);
    if (data.pages.empty() || data.pages.size() != terrain.pages.size()) invalid();
    checkNativeEdges(terrain, data.nativeEdges);
    const Header head{Magic, 2, terrain.world, U(terrain.pages.size()), terrain.order, geometryHash(terrain),
                      atlasHash(data.diffuse), atlasHash(data.normal), data.noise, data.noiseMean};
    io::Writer file(folder / IndexFile);
    uint64_t hash = 0;
    const auto write = [&](const void* ptr, size_t bytes) {
        file.bytes(ptr, bytes);
        hash = XXH64(ptr, bytes, hash);
    };
    write(&head, sizeof(head));
    for (const auto& page : data.pages) {
        const auto size = U(page.detail.size());
        if (!size || size > MaxPaint) invalid();
        write(&page.water, sizeof(page.water));
        write(page.color.data(), sizeof(page.color));
        write(&size, sizeof(size));
        write(page.detail.data(), size);
    }
    const auto count = U(data.nativeEdges.size());
    write(&count, sizeof(count));
    if (count) write(data.nativeEdges.data(), sizeof(world::NativeTerrainHeight) * count);
    file.number(hash);
    data.diffuse.Save(folder / ColorFile);
    data.normal.Save(folder / NormalFile);
    file.finish();
}

TerrainMaterials LoadTerrainMaterials(const std::filesystem::path& folder, const world::VirtualTerrain& terrain,
                                      TerrainPaintUsage* usage) {
    TerrainPaintUsage used;
    io::Reader file(folder / IndexFile);
    uint64_t hash = 0;
    const auto read = [&](void* ptr, size_t bytes) {
        file.bytes(ptr, bytes);
        hash = XXH64(ptr, bytes, hash);
    };
    Header head{};
    read(&head, sizeof(head));
    if (head.magic != Magic || (head.version != 1 && head.version != 2) || head.world != terrain.world || head.order != terrain.order ||
        !head.cells || head.cells != terrain.pages.size() || head.geometry != geometryHash(terrain) ||
        !(head.mean >= 0 && head.mean <= 1)) invalid();
    TerrainMaterials data;
    data.diffuse = SnanTextureAtlas::Load(folder / ColorFile);
    data.normal = SnanTextureAtlas::Load(folder / NormalFile);
    checkAtlas(data.diffuse, AtlasKind::Diffuse);
    checkAtlas(data.normal, AtlasKind::Normal);
    if (head.diffuse != atlasHash(data.diffuse) || head.normal != atlasHash(data.normal) ||
        head.noise != data.diffuse.FindSlice(Noise)) invalid();
    data.noise = head.noise;
    data.noiseMean = head.mean;
    data.pages.reserve(head.cells);
    for (U i = 0; i < head.cells; ++i) {
        auto& page = data.pages.emplace_back();
        read(&page.water, sizeof(page.water));
        read(page.color.data(), sizeof(page.color));
        U size{};
        read(&size, sizeof(size));
        if (!size || size > MaxPaint) invalid();
        page.detail.resize(size);
        read(page.detail.data(), size);
        validate(page, data, used);
    }
    // Version 1 remains usable on grids with exactly matching edges.
    if (head.version >= 2) {
        U count{};
        read(&count, sizeof(count));
        if (count > terrain.pages.size() * 128) invalid();
        data.nativeEdges.resize(count);
        if (count) read(data.nativeEdges.data(), sizeof(world::NativeTerrainHeight) * count);
        checkNativeEdges(terrain, data.nativeEdges);
    }
    if (file.number<uint64_t>() != hash) invalid();
    file.finish();
    checkEdges(terrain, data.pages, Edges::Verify);
    if (usage) *usage = used;
    return data;
}
} // namespace snan::pipeline
