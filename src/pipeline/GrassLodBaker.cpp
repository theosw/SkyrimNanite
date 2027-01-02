#include "core/Parallel.h"
#include "core/Quantization.h"
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/GrassLod.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace snan::pipeline
{
namespace
{
constexpr int raster = 128, sectors = 16, layers = 4;
constexpr int tile = GrassLod::size / 8;
struct Color
{
    float r{}, g{}, b{}, a{};
    Color operator+(Color y) const { return {r + y.r, g + y.g, b + y.b, a + y.a}; }
    Color operator*(float x) const { return {r * x, g * x, b * x, a * x}; }
};
Color mix(Color a, Color b, float f)
{
    return a * (1.f - f) + b * f;
}

// Read the actual cooked mip chain, including alpha coverage corrections. Reading the
// original DDS here would miss atlas resizing, material overrides and cropped grass.
struct Mip
{
    int size;
    std::vector<Color> values;
    bool stacked{};
    Color sample(float u, float v) const
    {
        float x = u * size - .5f, y = v * size - .5f;
        // Guard each bilinear footprint separately. U still wraps within the sheet.
        if (stacked) y = std::clamp(y, 0.f, float(size / 2 - 1));
        int a = int(std::floor(x)), b = int(std::floor(y));
        auto get = [&](int i, int j) { return values[(j & (size - 1)) * size + (i & (size - 1))]; };
        return mix(mix(get(a, b), get(a + 1, b), x - a), mix(get(a, b + 1), get(a + 1, b + 1), x - a), y - b);
    }
};

Color rgb565(uint32_t v)
{
    return {float((v >> 11) & 31) * (255.f / 31), float((v >> 5) & 63) * (255.f / 63), float(v & 31) * (255.f / 31), 0.f};
}

void decodeBlock(Mip &mip, int x, int y, const uint8_t *block)
{
    uint64_t a{}, c{};
    std::memcpy(&a, block, 8);
    std::memcpy(&c, block + 8, 8);
    float lo = float(a & 255), hi = float((a >> 8) & 255);
    const Color p = rgb565(uint32_t(c)), q = rgb565(uint32_t(c >> 16));
    const Color rgb[]{p, q, mix(p, q, 1.f / 3), mix(p, q, 2.f / 3)};
    for (int j = 0; j < 4 && y + j < mip.size; ++j)
        for (int i = 0; i < 4 && x + i < mip.size; ++i)
        {
            const unsigned k = j * 4 + i;
            Color texel = rgb[(c >> (32 + k * 2)) & 3];
            const auto index = (a >> (16 + k * 3)) & 7;
            if (index < 2)
                texel.a = index ? hi : lo;
            else if (lo <= hi && index >= 6)
                texel.a = index == 7 ? 255.f : 0.f;
            else
                texel.a = std::lerp(lo, hi, float(index - 1) / (lo > hi ? 7.f : 5.f));
            mip.values[(y + j) * mip.size + x + i] = texel;
        }
}

std::vector<Mip> decode(const SnanTextureAtlas &atlas, uint32_t slice, bool stacked)
{
    const bool bc = atlas.format == AtlasFormat::BC3;
    size_t stride = 0;
    for (auto w = atlas.sliceSize; w; w >>= 1)
        stride += bc ? ((w + 3) / 4) * ((w + 3) / 4) * 16 : w * w * 4;
    if (slice >= atlas.paths.size() || atlas.pixels.size() != stride * atlas.paths.size())
        throw std::runtime_error("Invalid diffuse atlas payload");
    const uint8_t *src = atlas.pixels.data() + slice * stride;
    std::vector<Mip> result;
    // A 1x1 mip has already averaged the two halves of a shared sheet.
    for (int w = int(atlas.sliceSize); w >= (stacked ? 2 : 1); w >>= 1)
    {
        Mip mip{w, std::vector<Color>(size_t(w) * w), stacked};
        if (bc)
        {
            for (int y = 0; y < w; y += 4)
                for (int x = 0; x < w; x += 4, src += 16)
                    decodeBlock(mip, x, y, src);
        }
        else
            for (auto &c : mip.values)
            {
                c = {float(src[0]), float(src[1]), float(src[2]), float(src[3])};
                src += 4;
            }
        result.push_back(std::move(mip));
    }
    return result;
}

struct Projected
{
    float x, y, depth, u, v;
};
struct Hit
{
    Color c{};
    float z = -FLT_MAX;
};

// Each output mip uses the source texture gradient of a pixel of that size.
// Downsampling the finest binary cutout would lose most of the thinnest blades.
void project(const Projected &p, const Projected &q, const Projected &r, float threshold, const std::vector<Mip> &maps,
             std::span<Hit> hits)
{
    const float x1 = q.x - p.x, x2 = r.x - p.x, y1 = q.y - p.y, y2 = r.y - p.y;
    const float det = x1 * y2 - x2 * y1;
    if (std::abs(det) < 1e-6f)
        return;
    const float bx = y2 / det, by = -x2 / det, cx = -y1 / det, cy = x1 / det;
    auto rate = [&](float a, float b) {
        return std::hypot(a * (q.u - p.u) + b * (r.u - p.u), a * (q.v - p.v) + b * (r.v - p.v));
    };
    const float lod = std::log2(std::max(1e-8f, std::max(rate(bx, cx), rate(by, cy)) * maps.front().size * (raster / tile)));
    const int left = std::max(0, int(std::floor(std::min({p.x, q.x, r.x}))));
    const int top = std::max(0, int(std::floor(std::min({p.y, q.y, r.y}))));
    const int right = std::min(raster, int(std::ceil(std::max({p.x, q.x, r.x}))));
    const int bottom = std::min(raster, int(std::ceil(std::max({p.y, q.y, r.y}))));
    for (int y = top; y < bottom; ++y)
        for (int x = left; x < right; ++x)
        {
            const float dx = x + .5f - p.x, dy = y + .5f - p.y;
            const float b = bx * dx + by * dy, c = cx * dx + cy * dy, a = 1 - b - c;
            if (a < 0 || b < 0 || c < 0)
                continue;
            const float z = a * p.depth + b * q.depth + c * r.depth;
            const int layer = std::clamp(int(std::floor(z * 2.25f + 2.f)), 0, layers - 1);
            const float u = a * p.u + b * q.u + c * r.u, v = a * p.v + b * q.v + c * r.v;
            for (uint32_t level = 0; level < GrassLod::mipCount; ++level)
            {
                auto &hit = hits[((level * layers + layer) * raster + y) * raster + x];
                if (hit.z >= z)
                    continue;
                const float mip = std::clamp(lod + level, 0.f, float(maps.size() - 1));
                const auto i = size_t(mip), j = std::min(i + 1, maps.size() - 1);
                const auto color = mix(maps[i].sample(u, v), maps[j].sample(u, v), mip - float(i));
                if (color.a < threshold)
                    continue;
                hit = {color, z};
            }
        }
}

uint8_t byte(float x)
{
    return uint8_t(std::clamp(std::lround(x), 0l, 255l));
}

void store(std::span<uint8_t> data, std::span<const Hit> hits, unsigned sector)
{
    size_t offset = 0;
    for (uint32_t level = 0; level < GrassLod::mipCount; ++level)
    {
        const int w = tile >> level, step = raster / w;
        for (int layer = 0; layer < layers; ++layer)
        {
            // Fractional alpha is a measured pixel occupancy, including fully transparent space.
            std::array<Color, tile * tile> samples{};
            for (int y = 0; y < raster; ++y)
                for (int x = 0; x < raster; ++x)
                {
                    const auto &h = hits[((level * layers + layer) * raster + y) * raster + x];
                    if (h.z == -FLT_MAX)
                        continue;
                    auto &s = samples[(y / step) * w + x / step];
                    s.r += h.c.r;
                    s.g += h.c.g;
                    s.b += h.c.b;
                    s.a += 1;
                }
            for (int y = 0; y < w; ++y)
                for (int x = 0; x < w; ++x)
                {
                    const int t = sector * layers + layer;
                    const size_t index = offset + 4 * ((y + (t / 8) * w) * (8 * w) + x + (t % 8) * w);
                    auto s = samples[y * w + x];
                    data[index + 3] = byte(255.f * s.a / (step * step));
                    // Fill transparent texels from the same tile before bilinear filtering.
                    if (!s.a)
                        for (int j = std::max(0, y - 1); j <= std::min(w - 1, y + 1); ++j)
                            for (int i = std::max(0, x - 1); i <= std::min(w - 1, x + 1); ++i)
                                s = s + samples[j * w + i];
                    if (s.a > 0)
                    {
                        data[index] = byte(s.r / s.a);
                        data[index + 1] = byte(s.g / s.a);
                        data[index + 2] = byte(s.b / s.a);
                    }
                }
        }
        offset += 4 * (8 * w) * (8 * w);
    }
}

// Pair adjacent depth layers within one azimuth. Keep the two central tile
// slots so the shader can reuse the original layout and placement random seeds.
void mergeDepthLayers(std::span<uint8_t> data)
{
    size_t start = 0;
    for (unsigned level = 0; level < GrassLod::mipCount; ++level)
    {
        const unsigned width = GrassLod::size >> level;
        const unsigned w = width / 8;
        const float coarse = std::clamp((float(level) - .6f) / 1.4f, 0.f, 1.f);
        for (unsigned y = 0; y < width; ++y)
            for (unsigned x = 0; x < width; ++x)
            {
                const unsigned slot = (x / w) % 4;
                if (slot != 1 && slot != 2)
                    continue;
                auto *a = data.data() + start + 4 * (width * y + x);
                const auto *b = slot == 1 ? a - 4 * w : a + 4 * w;
                if (!b[3])
                {
                    if (!a[3] && !(a[0] | a[1] | a[2]))
                        std::copy_n(b, 3, a); // retain edge-color padding for bilinear samples
                    continue;
                }
                const float u = a[3] / 255.f, v = b[3] / 255.f;
                const float area = u + v - u * v;
                // Recipe 2 uses a reference cutoff of .20 * rank^2 to combine
                // the two layers' union probabilities at coarse mips. The
                // renderer applies its own distance-dependent cutoff.
                const float p = std::sqrt(std::min(1.f, 5.f * u));
                const float q = std::sqrt(std::min(1.f, 5.f * v));
                const float either = p + q - p * q;
                const float extra = std::max(0.f, .20f * either * either - area);
                a[3] = byte(255.f * (area + .6f * coarse * extra));
                const float wa = u + (p - u) * coarse, wb = v + (q - v) * coarse;
                for (unsigned ch = 0; ch < 3; ++ch)
                    a[ch] = byte((wa * a[ch] + wb * b[ch]) / (wa + wb));
            }
        start += 4 * width * width;
    }
}

bool candidate(GrassLod::Entry &entry, const SnanTextureAtlas &atlas, const SgrsGrassCache &grass, uint32_t id)
{
    const auto &m = grass.meshes[id];
    const uint32_t slice = GrassLod::DiffuseSlice(atlas, m);
    if (!slice || !(m.alphaThreshold >= .1f && m.alphaThreshold <= .95f) || m.vertexCount > 4096 || m.indexCount % 3 ||
        m.indexCount < 96 * 3 || m.indexCount > 1024 * 3 ||
        uint64_t(m.vertexOffset) + m.vertexCount > grass.vertices.size() ||
        uint64_t(m.indexOffset) + m.indexCount > grass.indices.size())
        return false;
    const auto vertices = std::span(grass.vertices).subspan(m.vertexOffset, m.vertexCount);
    const auto indices = std::span(grass.indices).subspan(m.indexOffset, m.indexCount);
    for (auto i : indices)
        if (i >= vertices.size())
            return false;
    float radius = 0, lo = FLT_MAX, hi = -FLT_MAX;
    for (const auto &v : vertices)
    {
        const auto uv = UnpackHalf2(v.uvHalf);
        for (float x : v.pos)
            if (!(std::abs(x) < 2048.f))
                return false;
        for (float x : uv)
            if (!(x >= 0 && x <= 1))
                return false;
        radius = std::max(radius, std::hypot(v.pos[0], v.pos[1]));
        lo = std::min(lo, v.pos[2]);
        hi = std::max(hi, v.pos[2]);
    }
    // Avoid nearly horizontal ground cover, tall shrubs and meshes with a distant pivot.
    if (radius < 8 || hi - lo < .5f * radius || hi - lo > 1.5f * radius || lo < -.4f * radius || lo > .2f * radius)
        return false;
    radius = std::ceil(radius * 1.03f);
    entry = {id, slice, radius, (hi + lo) * .5f, (hi - lo) * .5f + 1.f};
    return true;
}

std::vector<uint8_t> bake(const GrassLod::Entry &entry, const SnanTextureAtlas &atlas, const SgrsGrassCache &grass,
                          uint32_t layerCount)
{
    const auto &m = grass.meshes[entry.mesh];
    const auto vertices = std::span(grass.vertices).subspan(m.vertexOffset, m.vertexCount);
    const auto indices = std::span(grass.indices).subspan(m.indexOffset, m.indexCount);
    const auto radius = entry.radius;
    const auto maps = decode(atlas, entry.diffuse, (m.flags & kSgrsMeshUncroppedComplex) != 0u);
    if (maps.empty()) return {};
    std::vector<Hit> hits(raster * raster * layers * GrassLod::mipCount);
    std::vector<Projected> pts(vertices.size());
    std::vector<uint8_t> data(GrassLod::sliceBytes);
    for (int az = 0; az < sectors; ++az)
    {
        const float angle = az * (2.f * std::numbers::pi_v<float> / sectors);
        const float c = std::cos(angle), s = std::sin(angle);
        for (size_t i = 0; i < pts.size(); ++i)
        {
            const auto &v = vertices[i];
            const auto uv = UnpackHalf2(v.uvHalf);
            const float vCoord = (m.flags & kSgrsMeshUncroppedComplex)
                ? std::clamp(uv[1] * 0.5f, 0.004f, 0.496f)
                : uv[1];
            pts[i] = {raster * .5f * (1 + (c * v.pos[1] - s * v.pos[0]) / radius),
                      raster * .5f * (1 + (entry.zCenter - v.pos[2]) / radius), (c * v.pos[0] + s * v.pos[1]) / radius,
                      uv[0], vCoord};
        }
        std::fill(hits.begin(), hits.end(), Hit{});
        for (size_t i = 0; i < indices.size(); i += 3)
            project(pts[indices[i]], pts[indices[i + 1]], pts[indices[i + 2]], m.alphaThreshold * 255.f, maps, hits);
        // Reject empty views. They cannot support interpolation between sectors.
        if (std::none_of(hits.begin(), hits.begin() + layers * raster * raster,
                         [](const Hit &h) { return h.z != -FLT_MAX; }))
            return {};
        store(data, hits, az);
    }
    if (layerCount == 2)
        mergeDepthLayers(data);
    return data;
}
} // namespace

GrassLod BakeGrassLod(const SgrsGrassCache &grass, const SnanTextureAtlas &atlas, uint32_t layerCount)
{
    if (layerCount != 2 && layerCount != 4)
        throw std::invalid_argument("Grass LOD layer count must be 2 or 4");
    if ((atlas.format != AtlasFormat::RGBA8 && atlas.format != AtlasFormat::BC3) || atlas.paths.size() > kMaxAtlasSlices ||
        atlas.kind != AtlasKind::Diffuse || atlas.sliceSize < 32 || atlas.sliceSize > 2048 ||
        !std::has_single_bit(atlas.sliceSize) || grass.meshes.size() > kMaxSgrsMeshes)
        throw std::runtime_error("Unsupported grass LOD input");
    std::vector<uint64_t> work(grass.meshes.size());
    for (const auto &inst : grass.instances)
    {
        const auto id = inst.packed & 255u;
        if (id < work.size())
            work[id] += grass.meshes[id].indexCount;
    }
    std::vector<uint32_t> ids(work.size());
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](auto i, auto j) { return work[i] > work[j]; });
    GrassLod result;
    result.layerCount = layerCount;
    // Resolve slices on this thread (FindSlice fills a lookup table on first use).
    // Keep the original priority even if a faster mesh finishes first. An empty
    // view rejects the whole mesh, so fill any holes from the next candidates.
    const size_t scratch = sizeof(Hit) * raster * raster * layers * GrassLod::mipCount +
                           sizeof(Color) * atlas.sliceSize * atlas.sliceSize * 4 / 3 + GrassLod::sliceBytes;
    const auto threads = std::min(std::thread::hardware_concurrency(), unsigned((128u << 20) / scratch));
    size_t next = 0;
    while (next < ids.size() && work[ids[next]] && result.entries.size() < GrassLod::maxSlices)
    {
        std::vector<GrassLod::Entry> batch;
        while (next < ids.size() && work[ids[next]] && result.entries.size() + batch.size() < GrassLod::maxSlices)
        {
            GrassLod::Entry entry;
            if (candidate(entry, atlas, grass, ids[next++])) batch.push_back(entry);
        }
        std::vector<std::vector<uint8_t>> pixels(batch.size());
        ParallelFor(batch.size(), threads, [&](size_t i) { pixels[i] = bake(batch[i], atlas, grass, layerCount); });
        for (size_t i = 0; i < batch.size(); ++i)
            if (!pixels[i].empty())
            {
                result.entries.push_back(batch[i]);
                result.rgba.append_range(pixels[i]);
            }
    }
    return result;
}
} // namespace snan::pipeline
