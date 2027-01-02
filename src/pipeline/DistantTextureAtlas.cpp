#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/BinaryFile.h"
#include "pipeline/CutoutCoverage.h"
#include "pipeline/CityDiffuse.h"
#include "core/Parallel.h"
#include "tools/StandaloneAdapter.h"
#include <DDSTextureLoader.h>
#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <cstring>
#include <cmath>
#include <condition_variable>
#include <iostream>
#include <map>
#include <mutex>
#include <d3dcompiler.h>
#include <format>
#include <optional>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <xxhash.h>

namespace snan::pipeline
{
namespace
{
constexpr uint32_t magic = 0x4c544153; // SATL
constexpr uint32_t kVersionRgba8 = 1u;
constexpr uint32_t kVersionFormatted = 2u;
// Same slice-major payload, larger logical index range. Older loaders reject it before upload.
constexpr uint32_t kVersionBanked = 3u;
constexpr uint32_t kVersionShared = 4u; // Takes most slices from the same file one folder up.
constexpr uint32_t kOwnSlice = 0x80000000u;
constexpr uint32_t textureIndexMagic = 0x58495453; // STIX
struct TextureRecord
{
    uint64_t digest{}, source{};
    world::SourceIdentity identity{};
};
static_assert(sizeof(TextureRecord) == 11 * sizeof(uint64_t));
// Bump when baking changes (shaders, sampling, alpha coverage or mip generation).
constexpr uint32_t textureRecipe = 7;
// Highest source mip dimension read to measure ground-truth cutout alpha coverage and downsample cleanly.
// Reads exact mip 0 for <= 2K sheets while bounding RAM/IO on 4K/8K leaf sheets.
constexpr uint32_t kCutoutReferenceMaxSize = 2048u;

void check(HRESULT hr, const char *operation)
{
    if (FAILED(hr))
        throw std::runtime_error(std::format("{} failed (HRESULT 0x{:08x})", operation, uint32_t(hr)));
}

void dimensions(uint32_t size, size_t slices, AtlasKind kind, AtlasFormat format)
{
    if (size == 0 || size > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION || !slices ||
        slices > kMaxAtlasSlices || kind > AtlasKind::Normal ||
        format > AtlasFormat::BC3)
        throw std::invalid_argument("Invalid SATL dimensions, kind, or format");
    if (format == AtlasFormat::BC3 && (size < 4 || (size & (size - 1)) != 0))
        throw std::invalid_argument("BC3 atlas requires power-of-two sliceSize >= 4");
}

size_t mipRowPitch(uint32_t mipSize, AtlasFormat format)
{
    if (format == AtlasFormat::BC3)
    {
        const size_t blocksX = std::max<size_t>(1, (mipSize + 3u) / 4u);
        return blocksX * 16u;
    }
    return size_t(mipSize) * 4u;
}

size_t mipBytes(uint32_t mipSize, AtlasFormat format)
{
    if (format == AtlasFormat::BC3)
    {
        const size_t blocks = std::max<size_t>(1, (mipSize + 3u) / 4u);
        return blocks * blocks * 16u;
    }
    return size_t(mipSize) * mipSize * 4u;
}

size_t sliceBytes(uint32_t size, AtlasFormat format)
{
    size_t n = 0;
    for (; size; size /= 2)
        n += mipBytes(size, format);
    return n;
}

void validate(const SnanTextureAtlas &atlas)
{
    dimensions(atlas.sliceSize, atlas.paths.size(), atlas.kind, atlas.format);
    if (!atlas.paths[0].empty() || atlas.pixels.size() != sliceBytes(atlas.sliceSize, atlas.format) * atlas.paths.size())
        throw std::runtime_error("Invalid SATL payload");
}

void fillFallbackSlice(std::vector<uint8_t> &pixels, uint32_t sliceSize, AtlasKind kind, AtlasFormat format)
{
    const size_t total = sliceBytes(sliceSize, format);
    if (format == AtlasFormat::RGBA8)
    {
        pixels.resize(total, 255);
        if (kind == AtlasKind::Normal)
            for (size_t i = 0; i < pixels.size(); i += 4)
                pixels[i] = pixels[i + 1] = 128;
        return;
    }
    // BC3 16-byte constant block: alpha0=255, alpha1=255, color0=color1=(white or flat normal).
    const uint32_t c565 = (kind == AtlasKind::Normal) ? 0x841Fu : 0xFFFFu;
    const std::array<uint32_t, 4> block{
        0x0000FFFFu,
        0u,
        c565 | (c565 << 16u),
        0u
    };
    pixels.resize(total);
    for (size_t off = 0; off < total; off += 16u)
        std::memcpy(pixels.data() + off, block.data(), 16u);
}

constexpr char shader[] = R"(
struct Vertex { float4 pos:SV_Position; float2 uv:TEXCOORD; };
Vertex vs(uint id:SV_VertexID) {
    Vertex v; v.uv=float2((id<<1)&2,id&2); v.pos=float4(v.uv*float2(2,-2)+float2(-1,1),0,1); return v;
}
Texture2D<float4> src:register(t0);
SamplerState samp:register(s0);
float4 ps(Vertex v):SV_Target { return src.Sample(samp,v.uv); }
cbuffer CityPanel : register(b1)
{
    float4 repeatOffset;
    float gain;
};
float4 panelDiffuse(Vertex v):SV_Target {
    return float4(src.Sample(samp, v.uv * repeatOffset.xy + repeatOffset.zw).rgb * gain, 1);
}
float4 grassDiffuse(Vertex v):SV_Target {
    uint w, h, levels;
    src.GetDimensions(0, w, h, levels);
    float2 uv = v.uv * float2(1, 0.5);
    // A square stack stretches n/2 diffuse rows over n output rows. The last
    // pixel otherwise gets 25% normal/specular, even with a clamp sampler.
    // Use the coarser trilinear level's last diffuse center, never a 1-row mip.
    float lod = clamp(src.CalculateLevelOfDetail(samp, uv), 0.0, min(levels - 1u, firstbithigh(h) - 1u));
    uint rows = max(h >> (uint)ceil(lod), 2u);
    uv.y = min(uv.y, (float(rows / 2u) - 0.5) / float(rows));
    return src.SampleLevel(samp, uv, lod);
}
float4 grassCorner(Vertex v):SV_Target {
    uint w, h;
    src.GetDimensions(w, h);
    return src.Load(int3(0, int(h) - 1, 0));
}
float4 normalBC5(Vertex v):SV_Target {
    float2 xy=src.Sample(samp,v.uv).rg*2-1;
    return float4(xy*0.5+0.5,sqrt(saturate(1-dot(xy,xy)))*0.5+0.5,1);
}
float4 signedNormalBC5(Vertex v):SV_Target {
    float2 xy=src.Sample(samp,v.uv).rg;
    return float4(xy*0.5+0.5,sqrt(saturate(1-dot(xy,xy)))*0.5+0.5,1);
}

cbuffer CutoutParams : register(b2)
{
    float4 cutoutThresholds;
    uint4 cutoutInfo; // x = cutoffCount, y = sliceSize, z = 0, w = 0
};
RWBuffer<uint> OutCutoutCov : register(u1);

float4 cutoutDownsample(Vertex v) : SV_Target
{
    uint sw, sh;
    src.GetDimensions(sw, sh);
    const uint dstSize = cutoutInfo.y;
    const uint ox = min((uint)v.pos.x, dstSize - 1u);
    const uint oy = min((uint)v.pos.y, dstSize - 1u);
    const bool downX = sw >= dstSize;
    const bool downY = sh >= dstSize;
    const uint x0 = downX ? (ox * sw) / dstSize : 0u;
    const uint x1 = downX ? max(x0 + 1u, ((ox + 1u) * sw) / dstSize) : 1u;
    const uint y0 = downY ? (oy * sh) / dstSize : 0u;
    const uint y1 = downY ? max(y0 + 1u, ((oy + 1u) * sh) / dstSize) : 1u;
    const float u = (ox + 0.5f) / (float)dstSize;
    const float vv = (oy + 0.5f) / (float)dstSize;
    float3 rgb = float3(0.0f, 0.0f, 0.0f);
    float weight = 0.0f;
    float sumA = 0.0f;
    uint count = 0u;
    [loop]
    for (uint y = y0; y < y1; ++y)
    {
        const float sv = downY ? ((y + 0.5f) / (float)sh) : vv;
        [loop]
        for (uint x = x0; x < x1; ++x)
        {
            float4 t = (downX && downY)
                ? src.Load(int3(x, y, 0))
                : src.SampleLevel(samp, float2(downX ? ((x + 0.5f) / (float)sw) : u, sv), 0.0f);
            float w = max(t.a, 1e-4f);
            rgb += t.rgb * w;
            weight += w;
            sumA += t.a;
            ++count;
        }
    }
    return float4(rgb / weight, sumA / (float)count);
}

groupshared float gsCutoutAlpha[9][9];
groupshared float gsCutoutArea[4][64];

[numthreads(8, 8, 1)]
void csCutoutCoverage(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    uint sw, sh;
    src.GetDimensions(sw, sh);
    const uint count = cutoutInfo.x;
    const uint lx = gtid.x;
    const uint ly = gtid.y;
    const bool valid = (tid.x < sw) && (tid.y < sh);
    if (valid)
    {
        gsCutoutAlpha[ly][lx] = round(saturate(src.Load(int3(tid.x, tid.y, 0)).a) * 255.0f);
        const bool edgeX = (lx == 7u) || (tid.x + 1u == sw);
        const bool edgeY = (ly == 7u) || (tid.y + 1u == sh);
        const uint nx = (tid.x + 1u < sw) ? (tid.x + 1u) : 0u;
        const uint ny = (tid.y + 1u < sh) ? (tid.y + 1u) : 0u;
        if (edgeX)
            gsCutoutAlpha[ly][lx + 1u] = round(saturate(src.Load(int3(nx, tid.y, 0)).a) * 255.0f);
        if (edgeY)
            gsCutoutAlpha[ly + 1u][lx] = round(saturate(src.Load(int3(tid.x, ny, 0)).a) * 255.0f);
        if (edgeX && edgeY)
            gsCutoutAlpha[ly + 1u][lx + 1u] = round(saturate(src.Load(int3(nx, ny, 0)).a) * 255.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    float localArea[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (valid)
    {
        const float a = gsCutoutAlpha[ly][lx];
        const float b = gsCutoutAlpha[ly][lx + 1u];
        const float c = gsCutoutAlpha[ly + 1u][lx];
        const float d = gsCutoutAlpha[ly + 1u][lx + 1u];
        const float mn = min(min(a, b), min(c, d));
        const float mx = max(max(a, b), max(c, d));
        [unroll]
        for (uint k = 0; k < 4; ++k)
        {
            if (k < count)
            {
                const float thr = cutoutThresholds[k];
                const float test = ceil(thr);
                if (mx >= test)
                {
                    if (mn >= test)
                    {
                        localArea[k] = 1.0f;
                    }
                    else
                    {
                        float sum = 0.0f;
                        [unroll]
                        for (uint row = 0; row < 8; ++row)
                        {
                            const float t = (row + 0.5f) * 0.125f;
                            const float l = a + t * (c - a);
                            const float r = b + t * (d - b);
                            const float lo = min(l, r);
                            const float hi = max(l, r);
                            if (lo >= thr) sum += 1.0f;
                            else if (hi > thr) sum += (hi - thr) / max(hi - lo, 0.0625f);
                        }
                        localArea[k] = sum * 0.125f;
                    }
                }
            }
        }
    }
    [unroll]
    for (uint k = 0; k < 4; ++k)
        gsCutoutArea[k][gi] = localArea[k];
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        if (gi < stride)
        {
            [unroll]
            for (uint k = 0; k < 4; ++k)
                gsCutoutArea[k][gi] += gsCutoutArea[k][gi + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0)
    {
        [unroll]
        for (uint k = 0; k < 4; ++k)
        {
            if (k < count)
            {
                // Fixed-point 1/32 texel units (max 2048/group): never overflows uint32 up to 8192x8192.
                const uint fixedVal = (uint)round(gsCutoutArea[k][0] * 32.0f);
                if (fixedVal != 0u) InterlockedAdd(OutCutoutCov[k], fixedVal);
            }
        }
    }
}

RWStructuredBuffer<uint4> OutBlocks : register(u0);

uint Pack565(float3 c)
{
    uint r = (uint)round(saturate(c.r) * 31.0f);
    uint g = (uint)round(saturate(c.g) * 63.0f);
    uint b = (uint)round(saturate(c.b) * 31.0f);
    return (r << 11) | (g << 5) | b;
}

float3 Unpack565(uint c)
{
    return float3(
        ((c >> 11) & 31u) / 31.0f,
        ((c >> 5) & 63u) / 63.0f,
        (c & 31u) / 31.0f);
}

[numthreads(8, 8, 1)]
void csBC3(uint3 slot : SV_DispatchThreadID)
{
    // One thread per output block. Flatten the chain in file order,
    // wrapping at mip zero's row width to bound both dispatch dimensions.
    uint MipSize, height;
    src.GetDimensions(MipSize, height);
    uint width = MipSize / 4;
    if (slot.x >= width) return;
    uint index = slot.y * width + slot.x;
    uint local = index;
    uint MipLevel = 0;
    [loop]
    while (local >= width * width)
    {
        local -= width * width;
        MipSize >>= 1;
        if (!MipSize) return;
        // The 4x4, 2x2 and 1x1 levels each occupy a separate block.
        width = max(1u, MipSize / 4);
        ++MipLevel;
    }
    uint2 tid = uint2(local & (width - 1), local >> firstbithigh(width));

    float4 texels[16];
    float3 minC = float3(1.0f, 1.0f, 1.0f);
    float3 maxC = float3(0.0f, 0.0f, 0.0f);
    float minA = 1.0f;
    float maxA = 0.0f;

    [unroll]
    for (uint py = 0; py < 4; ++py)
    {
        [unroll]
        for (uint px = 0; px < 4; ++px)
        {
            uint sx = min(tid.x * 4 + px, MipSize - 1);
            uint sy = min(tid.y * 4 + py, MipSize - 1);
            float4 t = src.Load(int3(sx, sy, (int)MipLevel));
            uint idx = py * 4 + px;
            texels[idx] = t;
            minC = min(minC, t.rgb);
            maxC = max(maxC, t.rgb);
            minA = min(minA, t.a);
            maxA = max(maxA, t.a);
        }
    }

    // --- BC3 Alpha Block (8-value interpolated ramp, exact DXT5 layout) ---
    uint a0 = (uint)round(saturate(maxA) * 255.0f);
    uint a1 = (uint)round(saturate(minA) * 255.0f);
    uint w0 = a0 | (a1 << 8);
    uint w1 = 0;

    if (a0 > a1)
    {
        float ap[8];
        ap[0] = (float)a0;
        ap[1] = (float)a1;
        ap[2] = (6.0f * ap[0] + 1.0f * ap[1]) / 7.0f;
        ap[3] = (5.0f * ap[0] + 2.0f * ap[1]) / 7.0f;
        ap[4] = (4.0f * ap[0] + 3.0f * ap[1]) / 7.0f;
        ap[5] = (3.0f * ap[0] + 4.0f * ap[1]) / 7.0f;
        ap[6] = (2.0f * ap[0] + 5.0f * ap[1]) / 7.0f;
        ap[7] = (1.0f * ap[0] + 6.0f * ap[1]) / 7.0f;

        [unroll]
        for (uint i = 0; i < 16; ++i)
        {
            float a = saturate(texels[i].a) * 255.0f;
            uint bestIdx = 0;
            float bestErr = abs(a - ap[0]);
            [unroll]
            for (uint k = 1; k < 8; ++k)
            {
                float err = abs(a - ap[k]);
                if (err < bestErr)
                {
                    bestErr = err;
                    bestIdx = k;
                }
            }
            uint bitPos = i * 3;
            if (bitPos < 16)
            {
                w0 |= (bestIdx << (16 + bitPos));
                if (bitPos + 3 > 16)
                    w1 |= (bestIdx >> (16 - bitPos));
            }
            else
            {
                w1 |= (bestIdx << (bitPos - 16));
            }
        }
    }

    // --- BC1 RGB Block (bounding box + 1/16 inset) ---
    float3 inset = (maxC - minC) * (1.0f / 16.0f);
    float3 hiC = saturate(maxC - inset);
    float3 loC = saturate(minC + inset);

    uint c0 = Pack565(hiC);
    uint c1 = Pack565(loC);
    if (c0 < c1)
    {
        uint tmp = c0;
        c0 = c1;
        c1 = tmp;
    }

    uint w2 = c0 | (c1 << 16);
    uint w3 = 0;
    if (c0 != c1)
    {
        float3 cp[4];
        cp[0] = Unpack565(c0);
        cp[1] = Unpack565(c1);
        cp[2] = (2.0f * cp[0] + cp[1]) / 3.0f;
        cp[3] = (cp[0] + 2.0f * cp[1]) / 3.0f;

        [unroll]
        for (uint i = 0; i < 16; ++i)
        {
            float3 rgb = texels[i].rgb;
            uint bestIdx = 0;
            float3 d0 = rgb - cp[0];
            float bestErr = dot(d0, d0);
            [unroll]
            for (uint k = 1; k < 4; ++k)
            {
                float3 dk = rgb - cp[k];
                float err = dot(dk, dk);
                if (err < bestErr)
                {
                    bestErr = err;
                    bestIdx = k;
                }
            }
            w3 |= (bestIdx << (i * 2));
        }
    }

    OutBlocks[index] = uint4(w0, w1, w2, w3);
}
)";

// Every worker has a device of its own. They share the bytecode, which stays for good. A plain pointer,
// because the compiler's blobs do not count their references in a thread-safe way.
ID3DBlob *compile(const char *entry, const char *profile)
{
    struct Shared
    {
        std::once_flag once;
        ComPtr<ID3DBlob> code;
    };
    static std::mutex lock;
    static std::map<std::string, Shared> known;
    auto &shared = [&]() -> Shared & {
        const std::lock_guard guard(lock);
        return known[entry];
    }();
    std::call_once(shared.once, [&] {
    ComPtr<ID3DBlob> code, log;
    HRESULT hr = D3DCompile(shader, sizeof(shader) - 1, nullptr, nullptr, nullptr, entry, profile, 0, 0, &code, &log);
    if (FAILED(hr))
    {
        std::string msg = "Compile atlas shader ";
        msg += entry;
        if (log && log->GetBufferPointer())
        {
            msg += ": ";
            msg.append(static_cast<const char *>(log->GetBufferPointer()), log->GetBufferSize());
        }
        throw std::runtime_error(msg);
    }
    shared.code = std::move(code);
    });
    return shared.code.Get();
}

using DdsHead = std::array<uint32_t, 37>; // Magic, DDS_HEADER and DDS_HEADER_DXT10
struct DdsLayout
{
    uint64_t data = 128; // Offset of the largest level
    uint64_t block = 0;  // Bytes per 4x4 block, or 0 for four bytes per texel
};
// Plain two-dimensional textures in the common formats only.
std::optional<DdsLayout> ddsLayout(const DdsHead &h)
{
    // The loader looks at the uncompressed flags before a FOURCC, so a file with both stays whole.
    constexpr uint32_t uncompressed = 0x40u | 0x20000u | 0x2u | 0x80000u, depth = 0x800000u;
    if (h[0] != 0x20534444u || h[1] != 124u || h[19] != 32u || (h[28] & 0x200200u) || (h[2] & depth) ||
        ((h[20] & 4u) && (h[20] & uncompressed))) return {};
    DdsLayout layout;
    auto &[keep, block] = layout;
    if (h[20] & 4u)
    {
        const auto code = [](const char (&s)[5]) {
            return uint32_t(s[0]) | uint32_t(s[1]) << 8 | uint32_t(s[2]) << 16 | uint32_t(s[3]) << 24;
        };
        const auto four = h[21];
        if (four == code("DXT1") || four == code("ATI1") || four == code("BC4U")) block = 8;
        else if (four == code("DXT3") || four == code("DXT5") || four == code("ATI2") || four == code("BC5U") ||
                 four == code("BC5S")) block = 16;
        else if (four == code("DX10"))
        {
            if (h[33] != D3D11_RESOURCE_DIMENSION_TEXTURE2D || (h[34] & D3D11_RESOURCE_MISC_TEXTURECUBE) || h[35] != 1u)
                return {};
            keep = 148;
            const auto format = h[32];
            if ((format >= DXGI_FORMAT_BC1_TYPELESS && format <= DXGI_FORMAT_BC1_UNORM_SRGB) ||
                (format >= DXGI_FORMAT_BC4_TYPELESS && format <= DXGI_FORMAT_BC4_SNORM)) block = 8;
            else if ((format >= DXGI_FORMAT_BC2_TYPELESS && format <= DXGI_FORMAT_BC3_UNORM_SRGB) ||
                     (format >= DXGI_FORMAT_BC5_TYPELESS && format <= DXGI_FORMAT_BC5_SNORM) ||
                     (format >= DXGI_FORMAT_BC6H_TYPELESS && format <= DXGI_FORMAT_BC7_UNORM_SRGB)) block = 16;
            else if ((format < DXGI_FORMAT_R8G8B8A8_TYPELESS || format > DXGI_FORMAT_R8G8B8A8_SINT) &&
                     (format < DXGI_FORMAT_B8G8R8A8_UNORM || format > DXGI_FORMAT_B8G8R8X8_UNORM)) return {};
        }
        else return {};
    }
    else if (!(h[20] & 0x40u) || h[22] != 32u) return {};
    return layout;
}

uint64_t levelBytes(uint64_t width, uint64_t height, unsigned count, uint64_t block)
{
    uint64_t total = 0;
    for (unsigned level = 0; level < count; ++level)
    {
        const uint64_t w = std::max<uint64_t>(1, width >> level), h = std::max<uint64_t>(1, height >> level);
        total += block ? (w + 3) / 4 * ((h + 3) / 4) * block : w * h * 4;
    }
    return total;
}

// The blit samples exactly one level of a power-of-two texture: the one whose longer side is the slice.
// The larger levels hold nearly all of a file's bytes. This takes them out and patches the header into
// that of the smaller texture. Files without that level and unusual ones stay whole.
world::VirtualFileSystem::Omit smallerChain(std::span<uint8_t> head, uint64_t size, uint32_t slice)
{
    DdsHead h{};
    if (head.size() < sizeof(h) || slice < 4 || !std::has_single_bit(slice)) return {};
    std::memcpy(h.data(), head.data(), sizeof(h));
    const auto height = h[3], width = h[4], mips = h[7];
    const auto layout = ddsLayout(h);
    const auto longer = std::max(width, height);
    if (!layout || !std::has_single_bit(width) || !std::has_single_bit(height) ||
        longer > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION || longer <= slice || mips > unsigned(std::bit_width(longer)))
        return {};
    const auto [keep, block] = *layout;
    const auto levels = [&](unsigned count) { return levelBytes(width, height, count, block); };
    const unsigned removed = std::bit_width(longer) - std::bit_width(slice);
    // Block-compressed textures cannot start with a level of less than a block.
    if (mips <= removed || std::min(width, height) >> removed < (block ? 4u : 1u)) return {};
    if (size < keep + levels(mips) || size > UINT32_MAX) return {};
    h[4] = width >> removed;
    h[3] = height >> removed;
    h[5] = uint32_t(block ? uint64_t(h[4] / 4) * (h[3] / 4) * block : uint64_t(h[4]) * 4);
    h[7] = mips - removed;
    std::memcpy(head.data(), h.data(), sizeof(h));
    return {keep, levels(removed)};
}

using cutout::Texel;
using cutout::filteredCoverage;
using cutout::quantizeAlphaForMeasurement;
constexpr uint8_t transparentAlpha = 38, opaqueAlpha = 217;

// Recipes 2 and 3 change only diffuse cutouts. On an upgrade from before 3, reject
// old slices whose base mip could have passed preserveCutout(). Recipe 4 keys the
// new fits by the actual cutoffs separately. Our BC3 writer stores
// exact max/min alpha endpoints per block. Looking at both is conservative and avoids
// re-reading source files for ordinary opaque diffuse slices.
bool mayBeCutout(const uint8_t *pixels, unsigned size, AtlasFormat format)
{
    const bool bc3 = format == AtlasFormat::BC3;
    const size_t stride = bc3 ? 16 : 4;
    uint8_t lo = 255, hi = 0;
    const auto bytes = mipBytes(size, format);
    for (size_t i = 0; i < bytes; i += stride)
    {
        lo = std::min(lo, pixels[i + (bc3 ? 1 : 3)]);
        hi = std::max(hi, pixels[i + (bc3 ? 0 : 3)]);
        if (lo <= transparentAlpha && hi >= opaqueAlpha) return true;
    }
    return false;
}

// Give zero-alpha texels touching the silhouette the unassociated RGB of their
// neighbours. Read only original, nonzero-alpha samples so scan order is immaterial.
void bleedEdges(std::vector<Texel> &mip, unsigned size)
{
    std::vector<uint8_t> filled(mip.size());
    std::vector<unsigned> frontier;
    frontier.reserve(std::min<size_t>(mip.size(), 512 * 512));
    for (unsigned y = 0; y < size; ++y)
        for (unsigned x = 0; x < size; ++x)
        {
            auto &pixel = mip[y * size + x];
            if (pixel[3])
            {
                filled[y * size + x] = 1;
                continue;
            }
            if (x && x + 1 < size && y && y + 1 < size)
            {
                const auto *p = &pixel;
                const auto *up = p - size, *down = p + size;
                if (!(up[-1][3] | up[0][3] | up[1][3] | p[-1][3] | p[1][3] |
                      down[-1][3] | down[0][3] | down[1][3]))
                    continue;
            }
            unsigned rgb[3]{}, weight = 0;
            for (unsigned j = y - (y > 0); j <= std::min(y + 1, size - 1); ++j)
                for (unsigned i = x - (x > 0); i <= std::min(x + 1, size - 1); ++i)
                {
                    const auto &src = mip[j * size + i];
                    weight += src[3];
                    for (unsigned c = 0; c < 3; ++c) rgb[c] += src[c] * src[3];
                }
            if (weight)
            {
                filled[y * size + x] = 1;
                frontier.push_back(y * size + x);
                for (unsigned c = 0; c < 3; ++c) pixel[c] = uint8_t((rgb[c] + weight / 2) / weight);
            }
        }
    // Extend the weighted edge colours through transparent BC3 block padding.
    for (size_t head = 0; head < frontier.size(); ++head)
    {
        unsigned i = frontier[head];
        auto fill = [&](unsigned j) {
            if (filled[j]) return;
            std::copy_n(mip[i].begin(), 3, mip[j].begin());
            filled[j] = 1;
            frontier.push_back(j);
        };
        if (i % size) fill(i - 1);
        if (i % size + 1 < size) fill(i + 1);
        if (i >= size) fill(i - size);
        if (i + size < mip.size()) fill(i + size);
    }
}

// One texture slice can serve several cutouts. Use a sorted set, never the first
// consumer encountered. Unknown, mixed alpha uses and unusually complex sets
// retain the pre-existing recipe, with no duplicate slices or new runtime keys.
struct CutoutFit
{
    std::array<float, 4> cutoffs{}; // UNORM byte space
    std::array<double, 4> targets{};
    unsigned count{};
    bool mixed{};
    size_t consumers{}, foliage{}, opaqueLandscapeUses{};
    bool anyTest{};
    bool opaqueLandscape(bool grassCandidate) const
    {
        // A zero cutoff can also mean an unsupported opacity function. Count
        // independently proven opaque uses, including repeats within one NIF.
        return !grassCandidate && !foliage && !anyTest && consumers && consumers == opaqueLandscapeUses;
    }
    bool sourceEligible() const
    {
        return count && consumers == foliage && cutoffs[count - 1] < 127.5f;
    }
    bool singleFoliageTest() const
    {
        return count == 1 && consumers == foliage;
    }

    void add(float threshold)
    {
        ++consumers;
        anyTest |= threshold != 0.f;
        if (mixed) return;
        const float cutoff = threshold * 255.f;
        for (unsigned i = 0; i < count; ++i)
            if (cutoffs[i] == cutoff) return;
        if (!(threshold > 0 && threshold <= 1) || count == cutoffs.size())
        {
            mixed = true;
            count = 0;
            return;
        }
        cutoffs[count++] = cutoff;
        std::sort(cutoffs.begin(), cutoffs.begin() + count);
    }

    uint64_t salt() const
    {
        // A zero salt preserves old checksums only for the unchanged legacy path.
        return count ? (XXH64(cutoffs.data(), count * sizeof(float), 0x4649540000000006ull) | 1ull) : 0;
    }
};

// The 1x1 alpha has only two coverage outcomes for each test. Among endpoints
// with minimum worst-case binary error, minimize the worst integrated error
// over the final trilinear interval. An arbitrary mean can erase thin foliage
// a full half mip early. A value exactly on an opaque threshold can instead
// hold the silhouette unchanged until it snaps to 100% at the final LOD.
uint8_t terminalAlpha(const std::vector<Texel> &src, unsigned size, AtlasFormat format,
                      const CutoutFit &fit, float mean)
{
    auto decoded = src; // 2x2, or 3x3 for an odd RGBA8 chain.
    if (format == AtlasFormat::BC3) quantizeAlphaForMeasurement(decoded, size);
    auto best = std::tuple{2., true, 2., 256.f};
    uint8_t result{};
    for (unsigned a = 0; a <= 255; ++a)
    {
        double endpoint = 0;
        bool snap = false;
        for (unsigned i = 0; i < fit.count; ++i)
        {
            const bool on = float(a) >= fit.cutoffs[i];
            endpoint = std::max(endpoint, std::abs(double(on) - fit.targets[i]));
            snap |= float(a) == fit.cutoffs[i] && fit.targets[i] < 1;
        }
        if (endpoint > std::get<0>(best)) continue;
        double worst = 0;
        for (unsigned i = 0; i < fit.count; ++i)
        {
            double error = 0;
            constexpr unsigned steps = 8;
            for (unsigned j = 0; j < steps; ++j)
            {
                // (1-t)*previous(u,v) + t*endpoint >= cutoff
                const float t = (j + .5f) / steps;
                const float cutoff = fit.cutoffs[i] + (fit.cutoffs[i] - float(a)) * t / (1.f - t);
                error += std::abs(filteredCoverage(decoded, size, cutoff) - fit.targets[i]);
            }
            worst = std::max(worst, error / steps);
        }
        const auto score = std::tuple{endpoint, snap, worst, std::abs(float(a) - mean)};
        if (score < best)
        {
            best = score;
            result = uint8_t(a);
        }
    }
    return result;
}

// Solve the uniform alpha multiplier minimizing worst-case filtered coverage error
// across all authored cutoffs in `fit` after UNORM/BC3 quantization.
float fitCutoutAlpha(std::vector<Texel> &dst, std::span<const float> alpha, unsigned n,
                     AtlasFormat format, const CutoutFit &fit, bool sourceFoliage = false)
{
    auto apply = [&](float scale) {
        for (size_t i = 0; i < alpha.size(); ++i)
            dst[i][3] = cutout::toByte(std::min(255.f, scale * alpha[i]));
    };
    float best = 1.f;
    double bestError = 2.;
    auto measure = [&](float scale) {
        apply(scale);
        if (format == AtlasFormat::BC3) quantizeAlphaForMeasurement(dst, n);
        // Minimize the largest absolute area error. Increasing the scale
        // reduces undercoverage and increases overcoverage at every cutoff.
        // Quantization can perturb monotonicity, so retain the best probe.
        double over = 0, under = 0;
        for (unsigned i = 0; i < fit.count; ++i)
        {
            const double e = filteredCoverage(dst, n, fit.cutoffs[i]) - fit.targets[i];
            over = std::max(over, e);
            under = std::max(under, -e);
        }
        const double err = std::max(over, under);
        // A quantized plateau can jump from missing needles to a solid patch.
        // Never accept that trade in the extended search.
        if (scale > 4.f && over > .10 * fit.targets[0]) return over - under;
        if (err < bestError || (err == bestError && std::abs(scale - 1.f) < std::abs(best - 1.f)))
        {
            best = scale;
            bestError = err;
        }
        return over - under;
    };
    float low = 0.f, high = 4.f;
    measure(1.f);
    if (bestError == 0.)
    {
        apply(1.f); // Discard the temporary BC3 estimate.
        return 1.f;
    }
    measure(low);
    const double atLimit = measure(high);
    auto search = [&](float lo, float hi) {
        for (unsigned step = 0; step < 10; ++step)
        {
            const float mid = (lo + hi) * 0.5f;
            if (measure(mid) < 0) lo = mid;
            else hi = mid;
        }
    };
    search(low, high);
    // A one-pixel needle in an 8x8 source footprint averages at most 32.
    // At 4x even a cutoff of 128 can lose the entire sheet. Only extend
    // mip zero, with an independently measured source target. Keep the
    // original candidates in case the BC3 search is non-monotone.
    if (sourceFoliage && atLimit < 0 && bestError > .05 * fit.targets[0])
    {
        measure(8.f);
        search(high, 8.f);
    }
    apply(best);
    return best;
}

std::vector<Texel> downsampleCutout(const std::vector<Texel> &src, unsigned size,
                                    double pointReference, double filteredReference, AtlasFormat format,
                                    const CutoutFit &fit, std::vector<float> &colorWeights)
{
    const unsigned n = size / 2;
    std::vector<Texel> dst(n * n);
    std::vector<float> alpha(dst.size());
    // A fitted alpha can saturate during rescaling. It still drives the next
    // coverage solve, but cannot serve as the original mass of each color.
    // Allocate just the first child level. In row-major order every output
    // index precedes the next unread source, even on the odd-size RGBA path.
    const bool useWeights = !colorWeights.empty();
    if (fit.count && !useWeights) colorWeights.resize(dst.size());
    for (unsigned y = 0; y < n; ++y)
        for (unsigned x = 0; x < n; ++x)
        {
            float rgb[3]{}, weight = 0, sumA = 0, mass = 0;
            // Exactly 2x2 for even levels. Include the last row/column of odd RGBA8 levels.
            unsigned x0 = x * size / n, x1 = (x + 1) * size / n;
            unsigned y0 = y * size / n, y1 = (y + 1) * size / n;
            for (unsigned j = y0; j < y1; ++j)
                for (unsigned i = x0; i < x1; ++i)
                {
                    const auto &t = src[j * size + i];
                    const float original = useWeights ? colorWeights[j * size + i] : float(t[3]);
                    mass += original;
                    const float w = std::max(original, 255.f * 1e-4f);
                    sumA += t[3];
                    weight += w;
                    for (unsigned c = 0; c < 3; ++c) rgb[c] += t[c] * w;
                }
            auto index = y * n + x;
            for (unsigned c = 0; c < 3; ++c) dst[index][c] = cutout::toByte(rgb[c] / weight);
            if (fit.count) colorWeights[index] = mass;
            alpha[index] = sumA / ((x1 - x0) * (y1 - y0));
        }

    if (fit.count && n == 1)
    {
        dst[0][3] = terminalAlpha(src, size, format, fit, alpha[0]);
        return dst;
    }

    if (fit.count)
    {
        (void)fitCutoutAlpha(dst, alpha, n, format, fit);
        return dst;
    }

    // Thin edges already lose area at the 128, 64 and 32 texel levels. Fitting
    // only the 16x16 level and below makes a crown thin out and then fill back
    // in as it recedes. Measure bilinear coverage after UNORM/BC3 quantization
    // throughout this range. A single texel only has two possible outcomes.
    const bool filtered = n <= 128 && n > 1;
    const double reference = filtered ? filteredReference : pointReference;
    auto apply = [&](float scale) {
        for (size_t i = 0; i < alpha.size(); ++i)
            dst[i][3] = cutout::toByte(std::min(255.f, scale * alpha[i]));
    };
    float best = 1;
    double bestError = 2;
    auto measure = [&](float scale) {
        double coverage;
        if (filtered)
        {
            apply(scale);
            if (format == AtlasFormat::BC3) quantizeAlphaForMeasurement(dst, n);
            coverage = filteredCoverage(dst, n);
        }
        else
        {
            auto kept = std::ranges::count_if(alpha, [=](float a) { return a * scale >= 127.5f; });
            coverage = double(kept) / alpha.size();
        }
        double error = std::abs(coverage - reference);
        if (error < bestError || (error == bestError && std::abs(scale - 1) < std::abs(best - 1)))
        {
            best = scale;
            bestError = error;
        }
        return coverage - reference;
    };
    float low = 0.5f, high = 4.f;
    measure(1);
    measure(low);
    measure(high);
    for (unsigned step = 0; step < 10; ++step)
    {
        float mid = (low + high) * 0.5f;
        if (measure(mid) < 0) low = mid;
        else high = mid;
    }
    apply(best);
    return dst;
}

// Community Shaders identifies complex grass by a unit normal at mip-0 texel (0, height - 1).
bool isComplexCorner(const Texel &t)
{
    const float x = t[0] / 127.5f - 1.f, y = t[1] / 127.5f - 1.f, z = t[2] / 127.5f - 1.f;
    return z > 0.f && std::abs(std::sqrt(x * x + y * y + z * z) - 1.f) < .03f;
}

// Narrow blades can disappear below the opaque cutoff when the uncropped DDS is
// minified to a small slice. Inspect such stacks at the 512 preset's resolution.
constexpr unsigned grassProbeSize = 512;
// Complex grass stores the diffuse on top of a normal/specular image. Test the full
// uncropped blit before alpha-coverage processing can bleed RGB across the midpoint.
bool stackedGrass(std::span<const Texel> pixels, bool fullHeight)
{
    const auto half = pixels.size() / 2;
    size_t cutout = 0, opaque = 0, lowAlpha = 0, normals = 0;
    for (size_t i = 0; i < half; ++i)
    {
        cutout += pixels[i][3] <= transparentAlpha;
        opaque += pixels[i][3] >= opaqueAlpha;
        const auto &t = pixels[i + half];
        lowAlpha += t[3] <= 64;
        const float x = t[0] / 127.5f - 1, y = t[1] / 127.5f - 1, z = t[2] / 127.5f - 1;
        const float len2 = x*x + y*y + z*z;
        normals += z > .5f && len2 >= .64f && len2 <= 1.44f;
    }
    // Community Shaders halves V when the bottom-left texel is a unit normal. It
    // ignores alpha, coverage and UV range, so faint blades and bright masks count.
    // Its default tolerance is 0.03. Allow a little more for BC blocks and the blit.
    const auto &corner = pixels[pixels.size() - size_t(std::sqrt(double(pixels.size())) + .5)];
    const float x = corner[0] / 127.5f - 1, y = corner[1] / 127.5f - 1, z = corner[2] / 127.5f - 1;
    // Grass optimizers pack several clumps in a square and clear unused tiles.
    // The normal marker is still valid when most of that half is padding.
    const float error = std::abs(std::sqrt(x*x + y*y + z*z) - 1);
    if (z > 0 && error < .03f) return true;
    if (normals * 100 < half * 80) return false;
    if (z > 0 && error < .05f) return true;
    return fullHeight && std::min(cutout, opaque) * 100 >= half && lowAlpha * 100 >= half * 95;
}

struct CityInputs
{
    struct Input
    {
        std::span<const city::Panel> panels;
        std::vector<uint8_t> bytes;
    };
    std::vector<Input> changes;
    size_t panelCount{};
    uint64_t salt{};
};

// The source index still records the original sheet. Bind the mip digest
// separately to every contributing material and the registration revision.
CityInputs prepareCity(const city::Sheet &sheet, uint64_t source, const world::VirtualFileSystem &vfs,
                       const world::VirtualFileSystem *fallback, AtlasDependencies *dependencies)
{
    if (source != sheet.retail && source != sheet.cleaned) return {};
    std::vector<uint8_t> bytes;
    auto read = [&](std::string_view path) {
        // Missing inputs matter too. A new loose detail map can change
        // whether a panel qualifies, even if no mesh names it directly.
        if (dependencies) dependencies->inputs.emplace_back(path);
        return vfs.ReadFile(path, bytes) || (fallback && !vfs.Exists(path) && fallback->ReadFile(path, bytes));
    };
    if (!read(sheet.normal)) return {};
    const auto normal = XXH64(bytes.data(), bytes.size(), 0);
    if (!sheet.matches(source, normal)) return {};
    CityInputs result;
    uint64_t salt = normal ^ 0x4349545900000002ull;
    auto remaining = sheet.panels;
    while (!remaining.empty())
    {
        // Neighboring strips of a beam have independent UVs but share one
        // DDS read, digest, validation and GPU upload.
        const auto &panel = remaining.front();
        size_t count = 1;
        while (count < remaining.size() && panel.sameMaterial(remaining[count])) ++count;
        if (!read(panel.detail)) return {};
        const auto hash = XXH64(bytes.data(), bytes.size(), 0);
        salt = XXH64(&hash, sizeof(hash), salt);
        if (hash != panel.retail && hash != panel.cleaned)
        {
            result.changes.push_back({remaining.first(count), std::move(bytes)});
            result.panelCount += count;
        }
        remaining = remaining.subspan(count);
    }
    if (!result.changes.empty()) result.salt = salt | 1ull;
    return result;
}

// Skyrim's city proxies can be active while the surrounding world is distant.
// Only stage known pairs that actually won from archives. A loose override of
// either half, an unknown pairing or an unverifiable origin vetoes the pair.
// The packager checks both originals before wrapping a registered SATL slice.
bool stageNativeCity(const std::filesystem::path &stage, const city::Sheet &sheet,
                     std::span<const uint8_t> bakedFrom, bool registered, const world::VirtualFileSystem &vfs)
{
    std::vector<uint8_t> diffuse, normal;
    const auto archived = [&](std::string_view path, std::vector<uint8_t> &data) {
        world::SourceIdentity identity{};
        return vfs.ReadOrMatch(path, data, identity, nullptr) == world::SourceRead::Read && identity.archiveRange;
    };
    if (!archived(sheet.diffuse, diffuse) || !archived(sheet.normal, normal) ||
        !sheet.matches(XXH64(diffuse.data(), diffuse.size(), 0), XXH64(normal.data(), normal.size(), 0)))
        return false;
    if (!std::ranges::equal(diffuse, bakedFrom))
        throw std::runtime_error("City sheet changed during the bake");
    const auto save = [&](std::filesystem::path name, const std::vector<uint8_t> &data) {
        io::Writer file(stage / name.filename());
        file.bytes(data.data(), data.size());
        file.finish();
    };
    // Both files are unmodified DDS inputs. The suffix requests the matching
    // BC3 payload only if the baker successfully registered detail materials.
    std::filesystem::path rgb(sheet.diffuse);
    if (registered) rgb.replace_extension(".registered");
    save(rgb, diffuse);
    save(std::filesystem::path(sheet.normal), normal);
    return true;
}

struct AtlasAdapter
{
    ComPtr<IDXGIAdapter1> selected;
    bool software{};
    uint64_t salt{};

    AtlasAdapter()
    {
        // CPU-only cooker and pipeline tests. Never fall back to hardware or
        // reuse filtered slices across the software/hardware boundary.
        wchar_t mode[2]{};
        if (const DWORD length = GetEnvironmentVariableW(L"SNAN_ATLAS_WARP", mode, ARRAYSIZE(mode)))
        {
            if (length != 1 || mode[0] != L'1' || GetEnvironmentVariableW(L"SNAN_ADAPTER", nullptr, 0))
                throw std::runtime_error("Set SNAN_ATLAS_WARP=1 and unset SNAN_ADAPTER for CPU baking");
            software = true;
            salt = 0x41544C4157415250ull;
            return;
        }
        check(tools::SelectStandaloneAdapter(selected), "Select hardware atlas device for SNAN_ADAPTER");
        if (selected)
        {
            // GPU filtering and mip generation can produce different BC3 blocks.
            // Never reuse a default-device slice for an explicitly pinned bake.
            DXGI_ADAPTER_DESC1 desc{};
            check(selected->GetDesc1(&desc), "Read selected atlas device");
            const UINT ids[]{desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision};
            salt = XXH64(ids, sizeof(ids), 0x41544C4153475055ull);
        }
    }

    ComPtr<ID3D11Device> create(bool announce = true) const
    {
        ComPtr<ID3D11Device> device;
        const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        const auto driver = software ? D3D_DRIVER_TYPE_WARP :
            selected ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE;
        check(D3D11CreateDevice(selected.Get(), driver, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &device,
                                nullptr, nullptr), software ? "Create CPU WARP atlas device" : "Create hardware D3D11 atlas device");
        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC desc{};
        if (announce && SUCCEEDED(device.As(&dxgi)) && SUCCEEDED(dxgi->GetAdapter(&adapter)) &&
            SUCCEEDED(adapter->GetDesc(&desc)))
            std::cout << std::format("Atlas adapter: vendor={:04X} device={:04X} pinned={}\n",
                                     desc.VendorId, desc.DeviceId, selected.Get() != nullptr);
        return device;
    }
};

// A device with the shaders made for it. Both take the driver a while, so a finished bake leaves its own to the next.
struct BakingDevice
{
    uint64_t adapter{};
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11VertexShader> vertex;
    ComPtr<ID3D11ComputeShader> bc3;
    ComPtr<ID3D11ComputeShader> cutoutCov;
    std::map<std::string, ComPtr<ID3D11PixelShader>> pixel;
};
class DeviceLease
{
  public:
    struct Idle
    {
        std::mutex mutex;
        std::vector<std::unique_ptr<BakingDevice>> devices;
    };
    // Never destroyed. At exit the driver may already be gone.
    static Idle &idle()
    {
        static auto *all = new Idle;
        return *all;
    }

  private:
    std::unique_ptr<BakingDevice> own_;

  public:
    DeviceLease(const AtlasAdapter &adapter, bool announce)
    {
        {
            auto &all = idle();
            const std::lock_guard guard(all.mutex);
            for (auto it = all.devices.begin(); it != all.devices.end();)
            {
                if ((*it)->adapter != adapter.salt)
                {
                    ++it;
                    continue;
                }
                own_ = std::move(*it);
                it = all.devices.erase(it);
                if (SUCCEEDED(own_->device->GetDeviceRemovedReason())) return;
            }
        }
        own_ = std::make_unique<BakingDevice>();
        own_->adapter = adapter.salt;
        own_->device = adapter.create(announce);
    }
    DeviceLease(const DeviceLease &) = delete;
    DeviceLease &operator=(const DeviceLease &) = delete;
    ~DeviceLease()
    {
        if (FAILED(own_->device->GetDeviceRemovedReason())) return;
        ComPtr<ID3D11DeviceContext> context;
        own_->device->GetImmediateContext(&context);
        context->ClearState();
        context->Flush();
        try
        {
            auto &all = idle();
            const std::lock_guard guard(all.mutex);
            all.devices.push_back(std::move(own_));
        }
        catch (const std::exception &) {} // Then the next bake makes its own.
    }
    BakingDevice *operator->() const { return own_.get(); }
};

// Points into one job's final storage. Jobs live until all bakers
// have finished and are never moved while workers are active.
struct Bc3Transfer
{
    std::span<uint8_t> pixels;
    uint64_t digest{}; // Seed on submission, final slice digest after readback.
    std::exception_ptr error;
};

class Baker
{
    DeviceLease lease_; // First, so that it goes back after everything made with it is gone.
    Bc3Transfer *pending_{};
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_, grassDiffuse_, grassCorner_, cutoutDownsample_, bc5_, signedBc5_;
    ComPtr<ID3D11ComputeShader> csBc3_, csCutoutCov_;
    ComPtr<ID3D11SamplerState> sampler_;
    ComPtr<ID3D11Texture2D> target_, staging_;
    ComPtr<ID3D11RenderTargetView> rtv_;
    ComPtr<ID3D11Texture2D> grassProbe_, grassReadback_;
    ComPtr<ID3D11RenderTargetView> grassRtv_;
    ComPtr<ID3D11Texture2D> grassCornerTex_, grassCornerReadback_;
    ComPtr<ID3D11RenderTargetView> grassCornerRtv_;
    ComPtr<ID3D11ShaderResourceView> targetSrv_;
    ComPtr<ID3D11Buffer> bc3OutBuf_, bc3StagingBuf_;
    ComPtr<ID3D11UnorderedAccessView> bc3OutUav_;
    ComPtr<ID3D11Buffer> cutoutCb_, cutoutCovBuf_, cutoutCovStaging_;
    ComPtr<ID3D11UnorderedAccessView> cutoutCovUav_;
    AtlasOptions options_;

    ComPtr<ID3D11PixelShader> pixelShader(const char *entry)
    {
        auto &known = lease_->pixel[entry];
        if (!known)
        {
            auto *code = compile(entry, "ps_5_0");
            check(device_->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &known),
                  "Create pixel shader");
        }
        return known;
    }

    bool drawCity(const CityInputs &inputs)
    {
        // Validate every replacement before touching a single pixel. Only the
        // tail starting at 256 is needed for these repeated, distant panels.
        std::vector<ComPtr<ID3D11ShaderResourceView>> views(inputs.changes.size());
        for (size_t i = 0; i < inputs.changes.size(); ++i)
        {
            const auto &[panels, bytes] = inputs.changes[i];
            ComPtr<ID3D11Resource> resource;
            const auto hr = DirectX::CreateDDSTextureFromMemoryEx(device_.Get(), bytes.data(), bytes.size(), 256,
                D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, 0, DirectX::DDS_LOADER_IGNORE_SRGB,
                &resource, &views[i]);
            if (FAILED(hr))
            {
                check(device_->GetDeviceRemovedReason(), "City texture device");
                if (hr == E_OUTOFMEMORY) check(hr, "City texture upload");
                return false;
            }
            D3D11_SHADER_RESOURCE_VIEW_DESC view{};
            views[i]->GetDesc(&view);
            if (view.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D ||
                (view.Format != DXGI_FORMAT_BC1_UNORM && view.Format != DXGI_FORMAT_BC3_UNORM &&
                 view.Format != DXGI_FORMAT_BC7_UNORM && view.Format != DXGI_FORMAT_R8G8B8A8_UNORM))
                return false;
            ComPtr<ID3D11Texture2D> tex;
            check(resource.As(&tex), "Read city DDS dimensions");
            D3D11_TEXTURE2D_DESC desc{};
            tex->GetDesc(&desc);
            const auto &panel = panels.front();
            if (desc.Width != panel.detailWidth || desc.Height != panel.detailHeight || desc.MipLevels != 9)
                return false;
        }
        const auto ps = pixelShader("panelDiffuse");
        D3D11_SAMPLER_DESC sd{};
        sampler_->GetDesc(&sd);
        sd.AddressU = sd.AddressV = D3D11_TEXTURE_ADDRESS_WRAP;
        ComPtr<ID3D11SamplerState> wrap;
        check(device_->CreateSamplerState(&sd, &wrap), "Create city wrap sampler");
        D3D11_BLEND_DESC blend{};
        blend.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED |
            D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
        ComPtr<ID3D11BlendState> rgb;
        check(device_->CreateBlendState(&blend, &rgb), "Create city RGB write mask");
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = 32;
        desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        ComPtr<ID3D11Buffer> params;
        check(device_->CreateBuffer(&desc, nullptr, &params), "Create city panel constants");
        context_->OMSetBlendState(rgb.Get(), nullptr, ~0u);
        context_->OMSetRenderTargets(1, rtv_.GetAddressOf(), nullptr);
        context_->PSSetShader(ps.Get(), nullptr, 0);
        context_->PSSetSamplers(0, 1, wrap.GetAddressOf());
        context_->PSSetConstantBuffers(1, 1, params.GetAddressOf());
        const float scale = float(options_.sliceSize / 256);
        for (size_t i = 0; i < inputs.changes.size(); ++i)
        {
            context_->PSSetShaderResources(0, 1, views[i].GetAddressOf());
            for (const auto &p : inputs.changes[i].panels)
            {
                const float values[8]{p.repeatX, p.repeatY, p.offsetX, p.offsetY, p.gain};
                context_->UpdateSubresource(params.Get(), 0, nullptr, values, 0, 0);
                const D3D11_VIEWPORT vp{scale * p.x, scale * p.y, scale * p.width, scale * p.height, 0, 1};
                context_->RSSetViewports(1, &vp);
                context_->Draw(3, 0);
            }
        }
        ID3D11Buffer *noneCb{};
        ID3D11ShaderResourceView *noneSrv{};
        context_->PSSetShaderResources(0, 1, &noneSrv);
        context_->PSSetConstantBuffers(1, 1, &noneCb);
        context_->PSSetSamplers(0, 1, sampler_.GetAddressOf());
        context_->OMSetRenderTargets(0, nullptr, nullptr);
        context_->OMSetBlendState(nullptr, nullptr, ~0u);
        return true;
    }

    void readBlocks(std::span<uint8_t> out)
    {
        D3D11_MAPPED_SUBRESOURCE map{};
        check(context_->Map(bc3StagingBuf_.Get(), 0, D3D11_MAP_READ, 0, &map), "Read back BC3 slice");
        std::memcpy(out.data(), map.pData, out.size());
        context_->Unmap(bc3StagingBuf_.Get(), 0);
    }

    void createGrassProbe()
    {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = desc.Height = grassProbeSize;
        desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET;
        check(device_->CreateTexture2D(&desc, nullptr, &grassProbe_), "Create grass probe");
        check(device_->CreateRenderTargetView(grassProbe_.Get(), nullptr, &grassRtv_), "Create grass probe RTV");
        desc.BindFlags = 0;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        check(device_->CreateTexture2D(&desc, nullptr, &grassReadback_), "Create grass probe readback");
    }

    void createGrassCorner()
    {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = desc.Height = 1;
        desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET;
        check(device_->CreateTexture2D(&desc, nullptr, &grassCornerTex_), "Create grass corner target");
        check(device_->CreateRenderTargetView(grassCornerTex_.Get(), nullptr, &grassCornerRtv_), "Create grass corner RTV");
        desc.BindFlags = 0;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        check(device_->CreateTexture2D(&desc, nullptr, &grassCornerReadback_), "Create grass corner readback");
    }

    Texel readCorner(ID3D11ShaderResourceView *source)
    {
        if (!grassCorner_) grassCorner_ = pixelShader("grassCorner");
        if (!grassCornerTex_) createGrassCorner();
        const D3D11_VIEWPORT vp{0, 0, 1, 1, 0, 1};
        context_->RSSetViewports(1, &vp);
        context_->PSSetShader(grassCorner_.Get(), nullptr, 0);
        context_->OMSetRenderTargets(1, grassCornerRtv_.GetAddressOf(), nullptr);
        context_->PSSetShaderResources(0, 1, &source);
        context_->Draw(3, 0);
        ID3D11ShaderResourceView *none{};
        context_->PSSetShaderResources(0, 1, &none);
        context_->OMSetRenderTargets(0, nullptr, nullptr);
        context_->CopySubresourceRegion(grassCornerReadback_.Get(), 0, 0, 0, 0, grassCornerTex_.Get(), 0, nullptr);
        D3D11_MAPPED_SUBRESOURCE map{};
        check(context_->Map(grassCornerReadback_.Get(), 0, D3D11_MAP_READ, 0, &map), "Read grass corner");
        Texel out{};
        std::memcpy(out.data(), map.pData, sizeof(Texel));
        context_->Unmap(grassCornerReadback_.Get(), 0);
        return out;
    }

    std::vector<Texel> readBaseMip(bool probe = false)
    {
        const unsigned size = probe ? grassProbeSize : options_.sliceSize;
        auto *staging = probe ? grassReadback_.Get() : staging_.Get();
        auto *target = probe ? grassProbe_.Get() : target_.Get();
        std::vector<Texel> mip(size_t(size) * size);
        context_->CopySubresourceRegion(staging, 0, 0, 0, 0, target, 0, nullptr);
        D3D11_MAPPED_SUBRESOURCE map{};
        check(context_->Map(staging, 0, D3D11_MAP_READ, 0, &map), "Read diffuse alpha");
        for (unsigned y = 0; y < size; ++y)
            std::memcpy(mip.data() + y * size, static_cast<const uint8_t *>(map.pData) + size_t(y) * map.RowPitch,
                        size * sizeof(Texel));
        context_->Unmap(staging, 0);
        return mip;
    }


    void ensureCutoutResources()
    {
        if (!cutoutDownsample_) cutoutDownsample_ = pixelShader("cutoutDownsample");
        if (!lease_->cutoutCov)
        {
            auto *code = compile("csCutoutCoverage", "cs_5_0");
            check(device_->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &lease_->cutoutCov),
                  "Create cutout coverage compute shader");
        }
        csCutoutCov_ = lease_->cutoutCov;
        if (!cutoutCb_)
        {
            D3D11_BUFFER_DESC cbDesc{};
            cbDesc.ByteWidth = 32u;
            cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            check(device_->CreateBuffer(&cbDesc, nullptr, &cutoutCb_), "Create cutout params CB");

            D3D11_BUFFER_DESC covDesc{};
            covDesc.ByteWidth = 16u;
            covDesc.Usage = D3D11_USAGE_DEFAULT;
            covDesc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            check(device_->CreateBuffer(&covDesc, nullptr, &cutoutCovBuf_), "Create cutout coverage UAV buffer");

            D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
            uavDesc.Format = DXGI_FORMAT_R32_UINT;
            uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            uavDesc.Buffer.FirstElement = 0;
            uavDesc.Buffer.NumElements = 4u;
            check(device_->CreateUnorderedAccessView(cutoutCovBuf_.Get(), &uavDesc, &cutoutCovUav_),
                  "Create cutout coverage UAV");

            D3D11_BUFFER_DESC stDesc{};
            stDesc.ByteWidth = 16u;
            stDesc.Usage = D3D11_USAGE_STAGING;
            stDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            check(device_->CreateBuffer(&stDesc, nullptr, &cutoutCovStaging_), "Create cutout coverage staging buffer");
        }
    }

    // Measure ground-truth bilinear alpha-test coverage on source mip 0 directly on GPU.
    // Returns true if any authored cutoff crosses between 0% and 100% coverage.
    bool measureSourceCutout(ID3D11ShaderResourceView *source, unsigned sw, unsigned sh,
                             const CutoutFit &fit, std::array<double, 4> &outTargets)
    {
        // Guard the 1/32-texel uint32 atomic accumulator against overflow above 8192x8192 (2^26 texels).
        if (sw == 0 || sh == 0 || uint64_t(sw) * uint64_t(sh) > (1ull << 26))
            return false;
        ensureCutoutResources();
        struct CutoutParamsData
        {
            float thresholds[4];
            uint32_t info[4];
        };
        CutoutParamsData cb{};
        for (unsigned k = 0; k < fit.count; ++k) cb.thresholds[k] = fit.cutoffs[k];
        cb.info[0] = fit.count;
        cb.info[1] = options_.sliceSize;
        context_->UpdateSubresource(cutoutCb_.Get(), 0, nullptr, &cb, 0, 0);

        const UINT zeros[4]{};
        context_->ClearUnorderedAccessViewUint(cutoutCovUav_.Get(), zeros);
        context_->CSSetShader(csCutoutCov_.Get(), nullptr, 0);
        context_->CSSetConstantBuffers(2, 1, cutoutCb_.GetAddressOf());
        context_->CSSetShaderResources(0, 1, &source);
        context_->CSSetUnorderedAccessViews(1, 1, cutoutCovUav_.GetAddressOf(), nullptr);
        context_->Dispatch((sw + 7u) / 8u, (sh + 7u) / 8u, 1u);
        ID3D11UnorderedAccessView *noneUav{};
        ID3D11ShaderResourceView *noneSrv{};
        ID3D11Buffer *noneCb{};
        context_->CSSetUnorderedAccessViews(1, 1, &noneUav, nullptr);
        context_->CSSetShaderResources(0, 1, &noneSrv);
        context_->CSSetConstantBuffers(2, 1, &noneCb);

        context_->CopyResource(cutoutCovStaging_.Get(), cutoutCovBuf_.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        check(context_->Map(cutoutCovStaging_.Get(), 0, D3D11_MAP_READ, 0, &map), "Read source cutout coverage");
        std::array<uint32_t, 4> raw{};
        std::memcpy(raw.data(), map.pData, sizeof(raw));
        context_->Unmap(cutoutCovStaging_.Get(), 0);

        const double denom = 32.0 * double(sw) * double(sh);
        bool crosses = false;
        outTargets.fill(0.0);
        for (unsigned k = 0; k < fit.count; ++k)
        {
            outTargets[k] = std::clamp(double(raw[k]) / denom, 0.0, 1.0);
            crosses |= (outTargets[k] > 0.0 && outTargets[k] < 1.0);
        }
        return crosses;
    }

    void drawCutoutDownsample(ID3D11ShaderResourceView *source)
    {
        const float size = float(options_.sliceSize);
        const D3D11_VIEWPORT vp{0, 0, size, size, 0, 1};
        context_->RSSetViewports(1, &vp);
        context_->PSSetShader(cutoutDownsample_.Get(), nullptr, 0);
        context_->PSSetConstantBuffers(2, 1, cutoutCb_.GetAddressOf());
        context_->OMSetRenderTargets(1, rtv_.GetAddressOf(), nullptr);
        context_->PSSetShaderResources(0, 1, &source);
        context_->Draw(3, 0);
        ID3D11ShaderResourceView *noneSrv{};
        ID3D11Buffer *noneCb{};
        context_->PSSetShaderResources(0, 1, &noneSrv);
        context_->PSSetConstantBuffers(2, 1, &noneCb);
        context_->OMSetRenderTargets(0, nullptr, nullptr);
    }

    // Reuse the DDS levels only if the source already increases alpha mass
    // before 32x32 while keeping filtered coverage tightly bounded against
    // the authored cutoffs (rejecting NVTT 0.5-calibrated chains that bloat
    // low-cutoff foliage sheets by 1.5x-3.1x).
    bool weightedFoliage(const std::vector<Texel> &base, const std::vector<Texel> &packed,
                         const CutoutFit &fit, std::vector<std::vector<Texel>> &chain) const
    {
        const auto mean = [](const std::vector<Texel> &values) {
            double sum = 0;
            for (const auto &t : values) sum += t[3];
            return sum / values.size();
        };
        const unsigned size = options_.sliceSize;
        const double first = mean(base);
        double last = first;
        unsigned left = 0;
        for (unsigned n = size / 2; n >= 8; n /= 2)
        {
            auto &mip = chain.emplace_back(size_t(n) * n);
            for (unsigned y = 0; y < n; ++y)
                std::copy_n(packed.data() + y * size + left, n, mip.data() + y * n);
            left += n;
            const double mass = mean(mip);
            if (mass + 1 < last || mass > 2 * last + 1) return false;
            if (n == 32 && mass < first + std::max(3., first * .10)) return false;
            last = mass;
            auto decoded = mip;
            if (options_.format == AtlasFormat::BC3) quantizeAlphaForMeasurement(decoded, n);
            for (unsigned k = 0; k < fit.count; ++k)
            {
                const double area = filteredCoverage(decoded, n, fit.cutoffs[k]);
                if (area < .75 * fit.targets[k] || area > std::min(.5, fit.targets[k] * 1.18)) return false;
            }
        }
        return !chain.empty();
    }

    // The game tests and shades grass with the DDS levels as they are, and their
    // dark transparent texels do darken distant blades. Keep them untouched.
    // Levels the DDS does not store are plain averages of the last stored one.
    void uploadGrassChain(std::vector<Texel> mip, const std::vector<Texel> &packed, unsigned smallest)
    {
        const unsigned size = options_.sliceSize;
        for (unsigned level = 0, n = size, left = 0;; ++level)
        {
            context_->UpdateSubresource(target_.Get(), level, nullptr, mip.data(), n * sizeof(Texel), 0);
            if (n == 1) break;
            n /= 2;
            std::vector<Texel> next(size_t(n) * n);
            for (unsigned y = 0; y < n; ++y)
                for (unsigned x = 0; x < n; ++x)
                {
                    if (n >= smallest)
                        next[y * n + x] = packed[y * size + left + x];
                    else for (unsigned c = 0; c < 4; ++c)
                        next[y * n + x][c] = uint8_t((mip[4 * y * n + 2 * x][c] + mip[4 * y * n + 2 * x + 1][c] +
                            mip[(4 * y + 2) * n + 2 * x][c] + mip[(4 * y + 2) * n + 2 * x + 1][c] + 2) / 4);
                }
            left += n;
            mip = std::move(next);
        }
        ++counts.grass;
    }

    bool preserveCutout(std::vector<Texel> mip, CutoutFit fit, const std::vector<Texel> &packed,
                        bool calibratedSource = false, const std::array<double, 4> &sourceTargets = {})
    {
        const unsigned size = options_.sliceSize;
        double reference = 0, filteredReference = 0;
        std::vector<float> colorWeights;
        float topScale = 1.f;
        if (fit.count)
        {
            if (calibratedSource)
            {
                // Anchor atlas mip 0 and every lower mip to the higher-resolution source mip 0
                // so low-cutoff sheets (32..80) do not lock in 1.3x-1.7x downsampling bloat.
                fit.targets = sourceTargets;
                colorWeights.resize(mip.size());
                for (size_t i = 0; i < mip.size(); ++i) colorWeights[i] = float(mip[i][3]);
                topScale = fitCutoutAlpha(mip, colorWeights, size, options_.format, fit, fit.singleFoliageTest());
                ++counts.sourceCalibrated;
            }
            else
            {
                // Authored cutouts can have no texels above the old 85% heuristic.
                // Measure the same quantized mip zero and cutoffs that the shader sees.
                const auto [lo, hi] = std::ranges::minmax(mip, {}, [](const Texel &t) { return t[3]; });
                bool crosses = false;
                for (unsigned i = 0; i < fit.count; ++i)
                    crosses |= lo[3] < fit.cutoffs[i] && hi[3] >= fit.cutoffs[i];
                if (!crosses) return false;
                std::vector<Texel> quantized;
                if (options_.format == AtlasFormat::BC3)
                {
                    quantized = mip;
                    quantizeAlphaForMeasurement(quantized, size);
                }
                for (unsigned i = 0; i < fit.count; ++i)
                    fit.targets[i] = filteredCoverage(quantized.empty() ? mip : quantized, size, fit.cutoffs[i]);
            }
        }
        else
        {
            size_t transparent = 0, opaque = 0, covered = 0;
            for (const auto &t : mip)
            {
                transparent += t[3] <= transparentAlpha;
                opaque += t[3] >= opaqueAlpha;
                covered += t[3] >= 128;
            }
            if (std::min(transparent, opaque) * 100 < mip.size()) return false;
            reference = double(covered) / mip.size();
            filteredReference = filteredCoverage(mip, size);
        }
        std::vector<std::vector<Texel>> source;
        if (!packed.empty() && std::abs(topScale - 1.f) <= .05f && !weightedFoliage(mip, packed, fit, source))
            source.clear();
        if (!source.empty())
        {
            // DDS 4x4 and smaller levels can turn most of a leaf card solid.
            // Fit that tail against the last reliable authored level, so the
            // transition to 4x4 does not snap back to mip zero's narrower crown.
            auto decoded = source.back();
            if (options_.format == AtlasFormat::BC3) quantizeAlphaForMeasurement(decoded, 8);
            for (unsigned k = 0; k < fit.count; ++k)
                fit.targets[k] = filteredCoverage(decoded, 8, fit.cutoffs[k]);
            ++counts.foliage;
        }
        bleedEdges(mip, size);
        for (unsigned level = 0, n = size; ; ++level, n /= 2)
        {
            context_->UpdateSubresource(target_.Get(), level, nullptr, mip.data(), n * sizeof(Texel), 0);
            if (n == 1) break;
            if (level < source.size())
            {
                mip = std::move(source[level]);
                colorWeights.clear(); // mip-0 weights do not describe an authored level
                bleedEdges(mip, n / 2);
            }
            else mip = downsampleCutout(mip, n, reference, filteredReference, options_.format, fit, colorWeights);
        }
        ++counts.preserved;
        return true;
    }

  public:
    struct Counts
    {
        unsigned preserved{}, cropped{}, foliage{}, grass{}, sourceCalibrated{};
        Counts operator-(const Counts &o) const
        {
            return {preserved - o.preserved, cropped - o.cropped, foliage - o.foliage,
                    grass - o.grass, sourceCalibrated - o.sourceCalibrated};
        }
    } counts;
    explicit Baker(AtlasOptions options, const AtlasAdapter &adapter = {}, bool announce = true)
        : lease_(adapter, announce), device_(lease_->device), options_(options)
    {
        device_->GetImmediateContext(&context_);
        if (!lease_->vertex)
        {
            auto *code = compile("vs", "vs_5_0");
            check(device_->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &lease_->vertex),
                  "Create vertex shader");
        }
        vs_ = lease_->vertex;
        ps_ = pixelShader("ps");
        if (options.kind == AtlasKind::Diffuse && (!options.grassCandidates.empty() || !options.grassOnly.empty()))
            grassDiffuse_ = pixelShader("grassDiffuse");
        if (options.kind == AtlasKind::Normal)
        {
            bc5_ = pixelShader("normalBC5");
            signedBc5_ = pixelShader("signedNormalBC5");
        }
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        check(device_->CreateSamplerState(&sd, &sampler_), "Create linear sampler");

        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = desc.Height = options.sliceSize;
        desc.MipLevels = std::bit_width(options.sliceSize);
        desc.ArraySize = desc.SampleDesc.Count = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        desc.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
        check(device_->CreateTexture2D(&desc, nullptr, &target_), "Create blit target");
        check(device_->CreateRenderTargetView(target_.Get(), nullptr, &rtv_), "Create target RTV");
        check(device_->CreateShaderResourceView(target_.Get(), nullptr, &targetSrv_), "Create target SRV");

        if (options.format == AtlasFormat::RGBA8 || options.kind == AtlasKind::Diffuse)
        {
            if (options.format == AtlasFormat::BC3) desc.MipLevels = 1;
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = desc.MiscFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            check(device_->CreateTexture2D(&desc, nullptr, &staging_), "Create staging texture");
        }
        if (options.format == AtlasFormat::BC3)
        {
            if (!lease_->bc3)
            {
                auto *code = compile("csBC3", "cs_5_0");
                check(device_->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &lease_->bc3),
                      "Create BC3 compute shader");
            }
            csBc3_ = lease_->bc3;

            const auto bytes = UINT(sliceBytes(options.sliceSize, options.format));
            D3D11_BUFFER_DESC outDesc{};
            outDesc.ByteWidth = bytes;
            outDesc.Usage = D3D11_USAGE_DEFAULT;
            outDesc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            outDesc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            outDesc.StructureByteStride = 16u;
            check(device_->CreateBuffer(&outDesc, nullptr, &bc3OutBuf_), "Create BC3 block UAV buffer");

            D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
            uavDesc.Format = DXGI_FORMAT_UNKNOWN;
            uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            uavDesc.Buffer.FirstElement = 0;
            uavDesc.Buffer.NumElements = bytes / 16;
            check(device_->CreateUnorderedAccessView(bc3OutBuf_.Get(), &uavDesc, &bc3OutUav_), "Create BC3 UAV");

            D3D11_BUFFER_DESC stDesc{};
            stDesc.ByteWidth = bytes;
            stDesc.Usage = D3D11_USAGE_STAGING;
            stDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            check(device_->CreateBuffer(&stDesc, nullptr, &bc3StagingBuf_), "Create BC3 staging buffer");
        }

        context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context_->VSSetShader(vs_.Get(), nullptr, 0);
        context_->PSSetSamplers(0, 1, sampler_.GetAddressOf());
    }

    // Read exact mip-0 texel (0, height - 1) without mip downsampling or filtering.
    std::optional<Texel> cornerTexel(std::span<const uint8_t> bytes)
    {
        ComPtr<ID3D11ShaderResourceView> source;
        ComPtr<ID3D11Resource> resource;
        ComPtr<ID3D11Texture2D> tex;
        if (FAILED(DirectX::CreateDDSTextureFromMemoryEx(device_.Get(), bytes.data(), bytes.size(), 0, D3D11_USAGE_IMMUTABLE,
                D3D11_BIND_SHADER_RESOURCE, 0, 0, DirectX::DDS_LOADER_IGNORE_SRGB, &resource, &source)) ||
            FAILED(resource.As(&tex)))
        {
            check(device_->GetDeviceRemovedReason(), "Grass texture device");
            return {};
        }
        return readCorner(source.Get());
    }

    void FinishReadback() noexcept
    {
        if (auto *slice = std::exchange(pending_, nullptr))
        {
            try
            {
                readBlocks(slice->pixels);
                slice->digest = XXH64(slice->pixels.data(), slice->pixels.size(), slice->digest);
            }
            catch (...) { slice->error = std::current_exception(); }
        }
    }
    // A failed append discards its baker. An earlier successful job
    // may still need this device's staging buffer.
    ~Baker() { FinishReadback(); }

    bool append(std::span<const uint8_t> bytes, std::vector<uint8_t> &pixels, bool grassCandidate, bool fullHeight,
                const CutoutFit &fit, CityInputs &city, bool tail = false, Bc3Transfer *later = nullptr)
    {
        ComPtr<ID3D11ShaderResourceView> source;
        ComPtr<ID3D11Resource> resource;
        // The common formats arrive without these levels already, see smallerChain().
        size_t maxSize = tail ? 4 : 0;
        std::array<uint32_t, 8> header{};
        if (!tail && !grassCandidate && bytes.size() >= sizeof(header) && options_.sliceSize >= 4 &&
            std::has_single_bit(options_.sliceSize))
        {
            std::memcpy(header.data(), bytes.data(), sizeof(header));
            const auto width = header[4];
            const uint32_t limit = (options_.kind == AtlasKind::Diffuse && fit.count > 0)
                ? std::max(kCutoutReferenceMaxSize, options_.sliceSize)
                : 2u * options_.sliceSize;
            if (width == header[3] && std::has_single_bit(width) && width <= D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION &&
                width > limit && header[7] == unsigned(std::bit_width(width)))
                maxSize = limit;
        }
        auto hr = DirectX::CreateDDSTextureFromMemoryEx(device_.Get(), bytes.data(), bytes.size(), maxSize,
                                                        D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, 0,
                                                        DirectX::DDS_LOADER_IGNORE_SRGB, &resource, &source);
        if (FAILED(hr))
        {
            check(device_->GetDeviceRemovedReason(), "DDS upload device");
            if (hr == E_OUTOFMEMORY)
                check(hr, "DDS upload");
            return false;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC view{};
        source->GetDesc(&view);
        if (view.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D)
            return false;
        if (tail)
        {
            // Load at most the final block and sample its 1x1 mip with the same
            // non-sRGB conversion as the world atlas. Never infer a tail by
            // sampling the center of a larger incomplete DDS.
            ComPtr<ID3D11Texture2D> tex;
            check(resource.As(&tex), "Read projected DDS dimensions");
            D3D11_TEXTURE2D_DESC desc{};
            tex->GetDesc(&desc);
            if (desc.Width != desc.Height || !std::has_single_bit(desc.Width) ||
                desc.MipLevels != unsigned(std::bit_width(desc.Width)) || view.Texture2D.MostDetailedMip ||
                (view.Format != DXGI_FORMAT_BC1_UNORM && view.Format != DXGI_FORMAT_BC3_UNORM &&
                 view.Format != DXGI_FORMAT_BC7_UNORM && view.Format != DXGI_FORMAT_R8G8B8A8_UNORM &&
                 view.Format != DXGI_FORMAT_B8G8R8A8_UNORM)) return false;
        }
        auto *ps = ps_.Get();
        if (options_.kind == AtlasKind::Normal)
        {
            if (view.Format == DXGI_FORMAT_BC5_UNORM)
                ps = bc5_.Get();
            if (view.Format == DXGI_FORMAT_BC5_SNORM)
                ps = signedBc5_.Get();
        }
        ID3D11ShaderResourceView *noneSrv{};
        const auto draw = [&](ID3D11PixelShader *pass, bool probe = false, unsigned width = 0, unsigned x = 0) {
            const float size = float(width ? width : (probe ? grassProbeSize : options_.sliceSize));
            const D3D11_VIEWPORT vp{float(x), 0, size, size, 0, 1};
            context_->RSSetViewports(1, &vp);
            context_->PSSetShader(pass, nullptr, 0);
            context_->OMSetRenderTargets(1, probe ? grassRtv_.GetAddressOf() : rtv_.GetAddressOf(), nullptr);
            context_->PSSetShaderResources(0, 1, source.GetAddressOf());
            context_->Draw(3, 0);
            context_->PSSetShaderResources(0, 1, &noneSrv);
            context_->OMSetRenderTargets(0, nullptr, nullptr);
        };
        bool candidate = false, probe = false;
        if (grassCandidate && options_.sliceSize >= 16 && options_.sliceSize % 2 == 0)
        {
            ComPtr<ID3D11Texture2D> tex;
            check(resource.As(&tex), "Read grass DDS dimensions");
            D3D11_TEXTURE2D_DESC desc{};
            tex->GetDesc(&desc);
            candidate = desc.Width >= 16 && desc.Height >= 16 && desc.Height % 2 == 0;
            fullHeight = fullHeight && desc.Height == 2 * desc.Width;
            probe = candidate && options_.sliceSize < grassProbeSize && desc.Height > options_.sliceSize;
            if (probe && !grassProbe_) createGrassProbe();
        }
        bool calibratedSource = false;
        std::array<double, 4> sourceTargets{};
        if (!tail && options_.kind == AtlasKind::Diffuse && !grassCandidate && !city.salt &&
            fit.count > 0 && options_.sliceSize >= 4 && view.Texture2D.MostDetailedMip == 0)
        {
            ComPtr<ID3D11Texture2D> tex;
            check(resource.As(&tex), "Read cutout DDS dimensions");
            D3D11_TEXTURE2D_DESC desc{};
            tex->GetDesc(&desc);
            if (desc.Width > options_.sliceSize || desc.Height > options_.sliceSize)
                calibratedSource = measureSourceCutout(source.Get(), desc.Width, desc.Height, fit, sourceTargets);
        }
        if (calibratedSource)
            drawCutoutDownsample(source.Get());
        else
            draw(ps, probe);
        if (city.salt && !drawCity(city))
            city.salt = 0; // Store the plain sheet under its plain digest.
        bool generated = false;
        // Opaque surfaces ignore alpha. Filtering their RGB by an unrelated
        // fourth channel changes the albedo of the distant mip chain.
        if (!tail && options_.kind == AtlasKind::Diffuse && !fit.opaqueLandscape(grassCandidate))
        {
            auto mip = readBaseMip(probe);
            // Match Community Shaders RunGrass.hlsl by checking exact mip-0 texel (0, h - 1)
            // before mip downsampling can blur or corrupt a 2K/4K sheet's normal marker.
            const bool crop = candidate && (isComplexCorner(readCorner(source.Get())) || stackedGrass(mip, fullHeight));
            if (probe || crop)
            {
                // Re-sample the source, so the crop uses the full output resolution.
                draw(crop ? grassDiffuse_.Get() : ps);
                mip = readBaseMip();
                if (crop) ++counts.cropped;
            }
            std::vector<Texel> packed;
            const unsigned size = options_.sliceSize;
            if (!grassCandidate && fit.sourceEligible() && size >= 64 && size <= 1024 && std::has_single_bit(size))
            {
                ComPtr<ID3D11Texture2D> tex;
                check(resource.As(&tex), "Read foliage DDS dimensions");
                D3D11_TEXTURE2D_DESC desc{};
                tex->GetDesc(&desc);
                if (desc.Width == desc.Height && desc.Width >= size && std::has_single_bit(desc.Width) &&
                    view.Texture2D.MostDetailedMip == 0 && desc.MipLevels >= unsigned(std::bit_width(desc.Width) - 3))
                {
                    // The power-of-two viewports match DDS mip centres. Pack each next
                    // level beside the last for a single extra staging read per slice.
                    unsigned left = 0;
                    for (unsigned n = size / 2; n >= 8; n /= 2)
                    {
                        draw(ps, false, n, left);
                        left += n;
                    }
                    packed = readBaseMip();
                }
            }
            unsigned smallest = 0;
            if (grassCandidate && size >= 64 && std::has_single_bit(size))
            {
                ComPtr<ID3D11Texture2D> tex;
                check(resource.As(&tex), "Read grass DDS mips");
                D3D11_TEXTURE2D_DESC desc{};
                tex->GetDesc(&desc);
                const unsigned extent = std::max(desc.Width, crop ? desc.Height / 2 : desc.Height);
                const unsigned last = std::max(1u, extent >> (desc.MipLevels - 1));
                // BC chains commonly end at 4x4. A shorter chain is not a distance chain.
                if (std::has_single_bit(desc.Width) && std::has_single_bit(desc.Height) &&
                    view.Texture2D.MostDetailedMip == 0 && last <= 8)
                {
                    // The last BC block of a square stack encodes both diffuse and
                    // normals with one RGB palette. Average the previous diffuse
                    // level instead of bringing that blue back into distant mips.
                    smallest = crop && desc.Width == desc.Height ? std::max(8u, last) : last;
                    for (unsigned n = size / 2, left = 0; n >= smallest; left += n, n /= 2)
                        draw(crop ? grassDiffuse_.Get() : ps, false, n, left);
                    packed = readBaseMip();
                }
            }
            if (smallest)
            {
                uploadGrassChain(std::move(mip), packed, smallest);
                generated = true;
            }
            else generated = preserveCutout(std::move(mip), fit, packed, calibratedSource, sourceTargets);
            if (!generated && (!packed.empty() || calibratedSource)) draw(ps); // Restore mip 0 for ordinary GenerateMips.
        }
        if (!generated && options_.sliceSize > 1) context_->GenerateMips(targetSrv_.Get());

        size_t offset = pixels.size();
        pixels.resize(offset + sliceBytes(options_.sliceSize, options_.format));

        if (options_.format == AtlasFormat::RGBA8)
        {
            context_->CopyResource(staging_.Get(), target_.Get());
            for (UINT level = 0, size = options_.sliceSize; size; ++level, size /= 2)
            {
                D3D11_MAPPED_SUBRESOURCE map{};
                check(context_->Map(staging_.Get(), level, D3D11_MAP_READ, 0, &map), "Read back mip");
                for (UINT row = 0; row < size; ++row)
                {
                    std::memcpy(pixels.data() + offset,
                                static_cast<const uint8_t *>(map.pData) + size_t(row) * map.RowPitch, size * 4);
                    offset += size * 4;
                }
                context_->Unmap(staging_.Get(), level);
            }
            return true;
        }

        // GPU BC3 compress every mip level from sliceSize down to 1x1.
        context_->CSSetShader(csBc3_.Get(), nullptr, 0);
        context_->CSSetShaderResources(0, 1, targetSrv_.GetAddressOf());
        context_->CSSetUnorderedAccessViews(0, 1, bc3OutUav_.GetAddressOf(), nullptr);
        const auto staged = UINT(pixels.size() - offset);
        const UINT width = options_.sliceSize / 4;
        const UINT rows = (staged / 16 + width - 1) / width;
        context_->Dispatch((width + 7) / 8, (rows + 7) / 8, 1);
        // Finish the previous slice only when we need its staging buffer
        // again. Upload, draw and dispatch of this one can overlap the copy.
        FinishReadback();
        context_->CopyResource(bc3StagingBuf_.Get(), bc3OutBuf_.Get());
        const auto out = std::span(pixels).subspan(offset);
        if (later)
        {
            later->pixels = out;
            later->digest ^= city.salt;
            pending_ = later;
            context_->Flush(); // Start the copy while the next source is being read.
        }
        else readBlocks(out);

        ID3D11UnorderedAccessView *noneUav{};
        context_->CSSetUnorderedAccessViews(0, 1, &noneUav, nullptr);
        context_->CSSetShaderResources(0, 1, &noneSrv);
        return true;
    }
};
} // namespace

static uint32_t diffuseTail(std::span<const uint8_t> bytes, bool opaque)
{
    if (bytes.empty()) return 0;
    Baker baker({.sliceSize = 1, .maxSlices = 1});
    CityInputs city;
    std::vector<uint8_t> rgba;
    if (!baker.append(bytes, rgba, false, false, {}, city, true) || rgba.size() != 4 || (opaque && rgba[3] != 255))
        return 0;
    return 0xff000000u | uint32_t(rgba[0]) | (uint32_t(rgba[1]) << 8) | (uint32_t(rgba[2]) << 16);
}
uint32_t ReadOpaqueDiffuseTail(std::span<const uint8_t> bytes) { return diffuseTail(bytes, true); }
uint32_t ReadDiffuseTail(std::span<const uint8_t> bytes) { return diffuseTail(bytes, false); }
uint32_t ScaleDiffuseTail(uint32_t color, std::array<float, 3> tint) noexcept
{
    if (!color) return 0;
    const auto scale = [](uint32_t ch, float f) -> uint32_t {
        return static_cast<uint32_t>(std::clamp(std::lround(static_cast<float>(ch) * f), 0l, 255l));
    };
    return 0xff000000u | scale(color & 255u, tint[0]) |
           (scale((color >> 8) & 255u, tint[1]) << 8) |
           (scale((color >> 16) & 255u, tint[2]) << 16);
}

std::vector<bool> FindComplexGrass(const world::VirtualFileSystem &vfs, std::span<const std::string> paths, bool *unread)
{
    std::atomic_bool failed{};
    std::vector<bool> result(paths.size());
    if (paths.empty()) return result;
    // Several models often share a sheet. Of each, only the block with that texel is needed.
    std::map<std::string_view, std::vector<uint8_t>> sheets;
    for (const auto &path : paths) if (!path.empty()) sheets.try_emplace(path);
    std::vector<std::pair<const std::string_view, std::vector<uint8_t>> *> list;
    for (auto &sheet : sheets) list.push_back(&sheet);
    ParallelFor(list.size(), 8, [&](size_t i) {
        DdsHead h{};
        auto &[path, bytes] = *list[i];
        std::vector<uint8_t> block;
        uint64_t read{};
        const auto head = std::as_writable_bytes(std::span(h));
        const auto choose = [&](std::span<const uint8_t> start, uint64_t size) -> world::VirtualFileSystem::FileRange {
            // A compressed archive entry shows its start without filling the prefix.
            if (start.size() < sizeof(h)) return {};
            if (static_cast<const void *>(start.data()) != h.data()) std::memcpy(h.data(), start.data(), sizeof(h));
            const auto layout = ddsLayout(h);
            const uint64_t width = h[4], height = h[3];
            if (!layout || !width || !height || width > 16384 || height > 16384 || (layout->block && height % 4)) return {};
            // The driver takes no file that ends too early, whichever part is missing.
            const auto mips = std::max(1u, h[7]);
            if (mips > unsigned(std::bit_width(std::max(width, height))) ||
                size < layout->data + levelBytes(h[4], h[3], mips, layout->block)) return {};
            const auto row = layout->block ? (width + 3) / 4 * layout->block : width * 4;
            const world::VirtualFileSystem::FileRange r{layout->data + row * ((layout->block ? height / 4 : height) - 1),
                                                       layout->block ? layout->block : 4};
            return r.offset + r.size <= size ? r : world::VirtualFileSystem::FileRange{};
        };
        if (!vfs.ReadSelected(path, {reinterpret_cast<uint8_t *>(head.data()), head.size()}, choose, block, read))
        {
            if (!vfs.ReadFile(path, bytes))
            {
                bytes.clear();
                if (vfs.Exists(path)) failed = true;
            }
            return;
        }
        const auto layout = *ddsLayout(h);
        h[3] = h[4] = layout.block ? 4 : 1;
        h[5] = uint32_t(block.size());
        h[7] = 1;
        bytes.resize(size_t(layout.data) + block.size());
        std::memcpy(bytes.data(), h.data(), size_t(layout.data));
        std::memcpy(bytes.data() + layout.data, block.data(), block.size());
    });
    if (unread) *unread |= failed;
    Baker baker({.sliceSize = 1, .maxSlices = 1});
    for (size_t i = 0; i < paths.size(); ++i)
    {
        const auto found = sheets.find(paths[i]);
        if (found == sheets.end() || found->second.empty()) continue;
        const auto t = baker.cornerTexel(found->second);
        if (!t) continue;
        result[i] = isComplexCorner(*t);
    }
    return result;
}

world::VirtualFileSystem::OmitRange UnusedLevels(uint32_t sliceSize)
{
    return [=](std::span<uint8_t> head, uint64_t size) { return smallerChain(head, size, sliceSize); };
}
ComPtr<ID3D11Device> CreateAtlasDevice()
{
    return AtlasAdapter{}.create();
}

void AtlasDependencies::UpdateProfilePaths(std::vector<std::string> &paths) const
{
    paths.append_range(inputs);
    if (!staged.empty()) {
        // The mod itself supplies these paths. Keep tracking both originals
        // when either member was overridden and staging declined the pair.
        std::erase_if(paths, [&](const std::string &raw) {
            return std::ranges::find(staged, world::NormalizeVirtualPath(raw)) != staged.end();
        });
    }
}

namespace
{
SnanTextureAtlas readHeader(io::Reader &r, uint32_t &version);
void writeHeader(io::Writer &w, const SnanTextureAtlas &atlas, bool shared = false);
template <class Slice>
size_t writeShared(const std::filesystem::path &path, const SnanTextureAtlas &atlas, const SnanTextureAtlas &base,
                   std::span<const uint8_t> basePixels, const Slice &slice);
struct PriorSlice
{
    const uint8_t *pixels{};
    const TextureRecord *record{};
};

// A season reads the current base and may also reuse its own slices from the last
// bake. Never resolve an old reference against a new base, even at the same index.
struct Previous
{
    SnanTextureAtlas header;
    std::span<const uint8_t> pixels;
    std::unique_ptr<io::MappedFile> file;
    std::vector<uint32_t> source;
    std::vector<TextureRecord> records;
    uint32_t recipe{};

    void tryOpen(const std::filesystem::path &path, const std::filesystem::path &index,
                 const SnanTextureAtlas &atlas, bool shared)
    try
    {
        io::Reader reader(index);
        if (reader.number<uint32_t>() != textureIndexMagic)
            throw std::runtime_error("invalid texture index");
        const auto version = reader.number<uint32_t>();
        if (version != 1 && version != 2)
            throw std::runtime_error("unsupported texture index version");
        recipe = reader.number<uint32_t>();
        const bool canUpgrade = recipe >= 1 && recipe <= 6 && textureRecipe == 7;
        if ((!canUpgrade && recipe != textureRecipe) || reader.number<uint32_t>() != atlas.sliceSize ||
            reader.number<uint32_t>() != uint32_t(atlas.kind) || reader.number<uint32_t>() != uint32_t(atlas.format))
            throw std::runtime_error("atlas recipe or dimensions changed");
        records.resize(reader.count(kMaxAtlasSlices));
        if (version == 1)
        {
            // Original indices contain only the digest. Read current source bytes once to upgrade.
            for (auto &record : records)
                record.digest = reader.number<uint64_t>();
        }
        else
        {
            const auto size = records.size() * sizeof(TextureRecord);
            reader.bytes(records.data(), size);
            if (reader.number<uint64_t>() != XXH64(records.data(), size, recipe))
                throw std::runtime_error("texture index checksum mismatch");
        }
        reader.finish();

        io::Reader r(path);
        uint32_t satl{};
        header = readHeader(r, satl);
        if ((satl == kVersionShared) != shared || header.paths.size() != records.size() ||
            !header.paths.front().empty() || header.sliceSize != atlas.sliceSize ||
            header.format != atlas.format || header.kind != atlas.kind)
            throw std::runtime_error("atlas does not match its reuse index");
        auto count = header.paths.size();
        if (shared)
        {
            (void)r.number<uint64_t>(); // Digest of the old base slices, none of which we read.
            source.resize(count);
            r.bytes(source.data(), count * sizeof(uint32_t));
            count = 0;
            for (const auto slot : source)
                if ((slot & kOwnSlice) && slot != (kOwnSlice | count++))
                    throw std::runtime_error("Invalid own slice in the seasonal atlas");
        }
        const auto size = sliceBytes(header.sliceSize, header.format) * count;
        if (r.remaining != size)
            throw std::runtime_error("Invalid SATL payload length");
        file = std::make_unique<io::MappedFile>(path);
        if (file->bytes().size() < size) throw std::runtime_error("Invalid SATL payload length");
        pixels = file->bytes().last(size);
    }
    catch (const std::exception &e)
    {
        std::clog << std::format("Rebaking textures: {}\n", e.what());
        *this = {};
    }

    PriorSlice find(const std::string &path, size_t stride, bool cutout)
    {
        if (header.paths.empty() || (recipe < 6 && cutout)) return {};
        const auto i = header.FindSlice(path);
        if (!i || (!source.empty() && !(source[i] & kOwnSlice))) return {};
        const auto slot = source.empty() ? i : source[i] & ~kOwnSlice;
        const auto *data = pixels.data() + slot * stride;
        if (recipe < 3 && header.kind == AtlasKind::Diffuse && mayBeCutout(data, header.sliceSize, header.format))
            return {};
        return {data, &records[i]};
    }
};
// The bakers of one atlas. The driver makes one device at a time for the whole PC, and several textures are done
// in the time that takes. So a thread uses a baker that is free, and only one of those without starts another.
class Bakers
{
    const AtlasOptions &options_;
    const AtlasAdapter &adapter_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::unique_ptr<Baker>> idle_;
    size_t made_{};
    bool making_{};

    std::unique_ptr<Baker> take()
    {
        std::unique_lock guard(mutex_);
        changed_.wait(guard, [&] { return !idle_.empty() || !making_; });
        if (!idle_.empty())
        {
            auto baker = std::move(idle_.back());
            idle_.pop_back();
            return baker;
        }
        making_ = true;
        const bool first = !made_++;
        guard.unlock();
        std::unique_ptr<Baker> baker;
        std::exception_ptr error;
        try { baker = std::make_unique<Baker>(options_, adapter_, first); }
        catch (...) { error = std::current_exception(); }
        guard.lock();
        making_ = false;
        changed_.notify_all();
        if (error) std::rethrow_exception(error);
        return baker;
    }

  public:
    Bakers(const AtlasOptions &options, const AtlasAdapter &adapter) : options_(options), adapter_(adapter) {}
    // One that failed is not used again.
    template <class F> void Use(F work)
    {
        auto baker = take();
        work(*baker);
        const std::lock_guard guard(mutex_);
        idle_.push_back(std::move(baker));
        changed_.notify_one();
    }
    void FinishReadbacks()
    {
        for (auto &baker : idle_) baker->FinishReadback();
    }
    size_t Made() const { return made_; } // Once all threads are done.
};
} // namespace

void PrepareAtlasDevices(unsigned count)
try
{
    const AtlasAdapter adapter;
    if (adapter.software) count = std::min(count, 1u);
    constexpr std::pair<const char *, const char *> entries[]{
        {"csBC3", "cs_5_0"}, {"csCutoutCoverage", "cs_5_0"}, {"vs", "vs_5_0"}, {"ps", "ps_5_0"},
        {"cutoutDownsample", "ps_5_0"}, {"grassDiffuse", "ps_5_0"},
        {"normalBC5", "ps_5_0"}, {"signedNormalBC5", "ps_5_0"}, {"panelDiffuse", "ps_5_0"}};
    std::jthread shaders([&] {
        ParallelFor(std::size(entries), 3, [&](size_t i) {
            try { compile(entries[i].first, entries[i].second); }
            catch (const std::exception &) {}
        });
    });
    for (unsigned i = 0; i < count; ++i)
    {
        auto made = std::make_unique<BakingDevice>();
        made->adapter = adapter.salt;
        made->device = adapter.create(i == 0);
        auto &all = DeviceLease::idle();
        const std::lock_guard guard(all.mutex);
        all.devices.push_back(std::move(made));
    }
}
catch (const std::exception &) {} // The bake runs into the same and says what it is.

SnanTextureAtlas BakeDistantTextureAtlas(const world::VirtualFileSystem &vfs, std::span<const std::string> paths,
                                         const AtlasOptions &options, const world::VirtualFileSystem *fallback,
                                         AtlasReuse *reuse, AtlasDependencies *dependencies)
{
    dimensions(options.sliceSize, options.maxSlices, options.kind, options.format);
    const AtlasAdapter adapter;
    if (!options.nativeCityStage.empty() &&
        (!options.cityBuildings || options.kind != AtlasKind::Diffuse || options.format != AtlasFormat::BC3 ||
         (options.sliceSize != 256 && options.sliceSize != 512) ||
         !std::filesystem::create_directory(options.nativeCityStage)))
        throw std::invalid_argument("Native city sheets require a new directory and a 256 or 512 BC3 city diffuse atlas");
    SnanTextureAtlas atlas;
    atlas.sliceSize = options.sliceSize;
    atlas.kind = options.kind;
    atlas.format = options.format;
    atlas.paths.emplace_back();
    std::vector<uint8_t> blank;
    fillFallbackSlice(blank, atlas.sliceSize, atlas.kind, atlas.format);
    const size_t stride = blank.size();
    Previous previous, season;
    std::unordered_map<std::string, CutoutFit> fits;
    if (options.kind == AtlasKind::Diffuse)
    {
        for (const auto &[name, threshold] : options.diffuseTests)
            fits[world::NormalizeVirtualPath(name)].add(threshold);
        for (const auto &name : options.foliageUses)
            ++fits[world::NormalizeVirtualPath(name)].foliage;
        for (const auto &name : options.opaqueLandscapeUses)
        {
            const auto path = world::NormalizeVirtualPath(name);
            if (path.starts_with("textures\\landscape\\")) ++fits[path].opaqueLandscapeUses;
        }
    }
    if (reuse)
        reuse->hits = reuse->identityHits = 0;
    if (reuse && !reuse->previousIndex.empty())
    {
        previous.tryOpen(reuse->previousAtlas, reuse->previousIndex, atlas, false);
        if (reuse->season && !reuse->previousSeason.empty())
            season.tryOpen(reuse->previousSeason / reuse->previousAtlas.filename(),
                           reuse->previousSeason / reuse->previousIndex.filename(), atlas, true);
    }
    // Decide everything that depends on the order of the list first. The rest runs side by side.
    struct Job
    {
        std::string path;
        CutoutFit fit;
        uint64_t policy{};
        const city::Sheet *sheet{};
        PriorSlice old;
        bool grassCandidate{}, fullHeight{};
        // Results
        bool done{}, hit{}, identical{};
        TextureRecord record;
        std::vector<uint8_t> pixels; // Empty for a slice of the previous atlas.
        Baker::Counts counts;
        Bc3Transfer transfer;
        size_t panels{};
        AtlasDependencies dependencies;
        std::exception_ptr error;
    };
    FILETIME now{};
    GetSystemTimeAsFileTime(&now);
    const uint64_t stableBefore = ((uint64_t(now.dwHighDateTime) << 32) | now.dwLowDateTime) - 2'500'000; // 250 ms
    std::vector<Job> jobs;
    {
        std::unordered_set<std::string> seen;
        const std::unordered_set<std::string> tall(options.grassCandidates.begin(), options.grassCandidates.end()),
            grass(options.grassOnly.begin(), options.grassOnly.end());
        const bool diffuse = options.kind == AtlasKind::Diffuse;
        jobs.reserve(paths.size());
        for (const auto &name : paths)
        {
            auto path = world::NormalizeVirtualPath(name);
            if (path.empty() || !seen.insert(path).second) continue;
            auto &job = jobs.emplace_back();
            job.fullHeight = diffuse && tall.contains(path);
            job.grassCandidate = job.fullHeight || (diffuse && grass.contains(path));
            // Bind the optional crop policy to the mip chain and source hash. Switching a
            // path between ordinary and grass-only consumers also invalidates fast reuse.
            const uint64_t grassRecipe = options.sliceSize < grassProbeSize ?
                (job.fullHeight ? 0x475241535300000cull : 0x475241535300001cull) :
                (job.fullHeight ? 0x475241535300000bull : 0x475241535300001bull);
            if (const auto found = fits.find(path); found != fits.end()) job.fit = found->second;
            const auto &fit = job.fit;
            // Keep both reuse paths byte-identical for all unaffected slices.
            const auto foliageRecipe = job.grassCandidate ? 0ull :
                fit.singleFoliageTest() ? 0x4c45414600000002ull :
                fit.sourceEligible() ? 0x4c45414600000001ull : 0ull;
            const auto opaqueRecipe = fit.opaqueLandscape(job.grassCandidate) ? 0x4f50415100000001ull : 0ull;
            job.policy = fit.salt() ^ (job.grassCandidate ? grassRecipe : 0ull) ^ foliageRecipe ^ opaqueRecipe ^ adapter.salt;
            job.sheet = options.cityBuildings && diffuse && !job.grassCandidate && !fit.foliage
                ? city::findSheet(path, options.sliceSize) : nullptr;
            job.old = season.find(path, stride, fit.count);
            if (!job.old.pixels) job.old = previous.find(path, stride, fit.count);
            job.path = std::move(path);
        }
    }
    const auto oldPixels = [&](uint32_t slice) { return previous.pixels.data() + slice * stride; };
    Bakers bakers(options, adapter);
    const auto process = [&](Job &job, std::vector<uint8_t> &bytes, world::ArchiveScratch &scratch) {
        CityInputs surfaces;
        const auto &path = job.path;
        const auto digest = [&](const uint8_t *pixels, uint64_t source) {
            return uint64_t(XXH64(pixels, stride, source ^ job.policy ^ surfaces.salt));
        };
        const auto [pixels, old] = job.old;
        // A registered sheet is known by the hash of its whole file, and grass is cropped from the full image.
        // Authored diffuse cutouts keep up to 2K source mip 0 so top-mip alpha calibration measures the true mask.
        const auto smaller = UnusedLevels(options.sliceSize);
        const auto cutoutSmaller = UnusedLevels(std::max(kCutoutReferenceMaxSize, options.sliceSize));
        const bool calibrateCutout = options.kind == AtlasKind::Diffuse && !job.grassCandidate &&
                                     !job.sheet && job.fit.count > 0 && options.sliceSize >= 4 &&
                                     std::has_single_bit(options.sliceSize);
        const auto *omit = job.sheet || job.grassCandidate ? nullptr : (calibrateCutout ? &cutoutSmaller : &smaller);
        auto &record = job.record;
        if (reuse)
        {
            // A fast match must verify the old mip bytes before skipping the source read.
            // A single file identity cannot prove a multi-material panel is current.
            const auto *candidate = old && !job.sheet && reuse->fastSources && old->identity.volume &&
                digest(pixels, old->source) == old->digest
                ? &old->identity : nullptr;
            auto read = vfs.ReadOrMatch(path, bytes, record.identity, candidate, omit, &scratch);
            if (read == world::SourceRead::Failed && fallback && !vfs.Exists(path))
                read = fallback->ReadOrMatch(path, bytes, record.identity, candidate, omit, &scratch);
            if (read == world::SourceRead::Failed)
                return;
            job.identical = read == world::SourceRead::Identical;
            record.source = job.identical ? old->source : XXH64(bytes.data(), bytes.size(), 0);
        }
        else
        {
            if (!(vfs.ReadFile(path, bytes) || (fallback && !vfs.Exists(path) && fallback->ReadFile(path, bytes))))
                return;
            if (omit) world::VirtualFileSystem::ApplyOmit(*omit, bytes);
        }
        if (job.sheet)
        {
            surfaces = prepareCity(*job.sheet, reuse ? record.source : XXH64(bytes.data(), bytes.size(), 0), vfs, fallback,
                                   dependencies ? &job.dependencies : nullptr);
            if (surfaces.salt) record.identity = {};
        }
        job.hit = old && (job.identical || digest(pixels, record.source) == old->digest);
        if (!job.hit)
        {
            std::vector<uint8_t> trimmed;
            if (job.sheet) world::VirtualFileSystem::ApplyOmit(smaller, trimmed = bytes);
            bool made = false;
            bakers.Use([&](Baker &baker) {
                const auto before = baker.counts;
                job.transfer.digest = record.source ^ job.policy;
                made = baker.append(job.sheet ? trimmed : bytes, job.pixels, job.grassCandidate,
                                    job.fullHeight, job.fit, surfaces, false, reuse ? &job.transfer : nullptr);
                job.counts = baker.counts - before;
            });
            if (!made) return;
        }
        job.panels = surfaces.salt ? surfaces.panelCount : 0;
        if (job.sheet && !options.nativeCityStage.empty() &&
            stageNativeCity(options.nativeCityStage, *job.sheet, bytes, surfaces.salt != 0, vfs))
        {
            job.dependencies.staged.emplace_back(job.sheet->diffuse);
            job.dependencies.staged.emplace_back(job.sheet->normal);
        }
        if (reuse)
        {
            // Both fast and content hits have already verified this exact digest.
            if (job.hit) record.digest = old->digest;
            else if (job.transfer.pixels.empty()) record.digest = digest(job.pixels.data(), record.source);
            // Files written in the same clock tick can share an NTFS change time.
            // Only persist identities for sources stable before this build began.
            if (record.identity.changed >= stableBefore)
                record.identity = {};
        }
        job.done = true;
    };
    const auto threads = std::min<size_t>(jobs.size(), !options.nativeCityStage.empty() ? 1u : options.threads ? options.threads : adapter.software ? 2u :
                                          std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    const size_t capacity = options.maxSlices - 1;
    {
        std::atomic_size_t next{}, made{}, visited{};
        std::atomic_bool failed{};
        ParallelFor(threads, unsigned(threads), [&](size_t) {
            std::vector<uint8_t> bytes;
            // Limit retained input and decode storage to 128 MiB each across this atlas.
            world::ArchiveScratch scratch{std::min<size_t>(32u << 20, (128u << 20) / threads)};
            // Slices made so far all stand before the next one, so a full atlas needs no more.
            while (made < capacity && !failed)
            {
                const auto i = next++;
                if (i >= jobs.size()) break;
                try
                {
                    process(jobs[i], bytes, scratch);
                    if (options.progress) options.progress(++visited, jobs.size());
                }
                catch (...)
                {
                    jobs[i].error = std::current_exception();
                    failed = true;
                }
                made += jobs[i].done;
            }
        });
    }
    // All workers have returned their bakers. Drain the last copy per
    // device before consuming pixels and errors in the original order.
    bakers.FinishReadbacks();
    std::vector<TextureRecord> records(1); // Fallback is always generated locally.
    std::vector<Job *> kept;
    for (auto &job : jobs)
    {
        if (kept.size() == capacity) break;
        if (job.error) std::rethrow_exception(job.error);
        if (job.transfer.error) std::rethrow_exception(job.transfer.error);
        if (!job.transfer.pixels.empty()) job.record.digest = job.transfer.digest;
        if (dependencies) dependencies->inputs.append_range(job.dependencies.inputs);
        if (!job.done) continue;
        if (dependencies) dependencies->staged.append_range(job.dependencies.staged);
        if (job.panels) std::clog << std::format("City diffuse: {}, {} registered panels\n", job.path, job.panels);
        if (reuse)
        {
            reuse->hits += job.hit;
            reuse->identityHits += job.identical;
            records.push_back(job.record);
        }
        atlas.paths.push_back(std::move(job.path));
        kept.push_back(&job);
    }
    const auto slice = [&](size_t i) {
        if (!i) return static_cast<const uint8_t *>(blank.data());
        const auto &job = *kept[i - 1];
        return job.hit ? job.old.pixels : static_cast<const uint8_t *>(job.pixels.data());
    };
    if (!reuse || reuse->output.empty())
    {
        atlas.pixels.resize(stride * atlas.paths.size());
        ParallelFor(atlas.paths.size(), 8, [&](size_t i) {
            std::memcpy(atlas.pixels.data() + stride * i, slice(i), stride);
            if (i) std::vector<uint8_t>().swap(kept[i - 1]->pixels);
        });
    }
    else if (reuse->season)
    {
        if (previous.header.paths.empty()) throw std::runtime_error("A season needs the usual world's textures");
        reuse->written = writeShared(reuse->output, atlas, previous.header, previous.pixels, slice);
    }
    else
    {
        bool same = reuse->link && previous.header.paths == atlas.paths && !std::memcmp(oldPixels(0), slice(0), stride);
        for (size_t i = 0; same && i < kept.size(); ++i) same = kept[i]->hit && kept[i]->old.pixels == oldPixels(uint32_t(i + 1));
        io::PendingFile linked(reuse->output);
        if (same && CreateHardLinkW(linked.temporary.c_str(), reuse->previousAtlas.c_str(), nullptr)) linked.publish();
        else
        {
            io::Writer w(reuse->output);
            writeHeader(w, atlas);
            for (size_t i = 0; i < atlas.paths.size(); ++i) w.bytes(slice(i), stride);
            w.finish();
            reuse->written = atlas.paths.size();
        }
    }
    if (reuse && !reuse->outputIndex.empty())
    {
        io::Writer writer(reuse->outputIndex);
        writer.number(textureIndexMagic);
        writer.number(2u);
        writer.number(textureRecipe);
        writer.number(atlas.sliceSize);
        writer.number(uint32_t(atlas.kind));
        writer.number(uint32_t(atlas.format));
        writer.number(uint32_t(records.size()));
        const auto size = records.size() * sizeof(TextureRecord);
        writer.bytes(records.data(), size);
        writer.number(uint64_t(XXH64(records.data(), size, textureRecipe)));
        writer.finish();
    }
    Baker::Counts total;
    for (const auto *job : kept)
    {
        total.preserved += job->counts.preserved;
        total.cropped += job->counts.cropped;
        total.foliage += job->counts.foliage;
        total.grass += job->counts.grass;
        total.sourceCalibrated += job->counts.sourceCalibrated;
    }
    if (total.foliage) std::clog << std::format("New diffuse slices using weighted DDS leaf mips: {}\n", total.foliage);
    if (total.grass) std::clog << std::format("New diffuse slices using the grass DDS mips: {}\n", total.grass);
    if (options.kind == AtlasKind::Diffuse && bakers.Made())
        std::clog << std::format("New diffuse slices with alpha-coverage preservation: {} (source-calibrated: {}), stacked grass crops: {}\n",
                                 total.preserved, total.sourceCalibrated, total.cropped);
    return atlas;
}

uint32_t SnanTextureAtlas::FindSlice(std::string_view path) const
{
    if (lookupBuiltCount_ != paths.size())
    {
        lookup_.clear();
        lookup_.reserve(paths.size());
        for (size_t i = 1; i < paths.size(); ++i)
            lookup_.emplace(paths[i], uint32_t(i));
        lookupBuiltCount_ = paths.size();
    }
    auto norm = world::NormalizeVirtualPath(path);
    auto it = lookup_.find(norm);
    return it == lookup_.end() ? 0u : it->second;
}

size_t SnanTextureAtlas::TexelBytes() const { return sliceBytes(sliceSize, format) * paths.size(); }

void SnanTextureAtlas::Save(const std::filesystem::path &path) const
{
    validate(*this);
    io::Writer w(path);
    writeHeader(w, *this);
    w.bytes(pixels.data(), pixels.size());
    w.finish();
}

namespace
{
void writeHeader(io::Writer &w, const SnanTextureAtlas &atlas, bool shared)
{
    const auto count = atlas.paths.size();
    const auto version = shared ? kVersionShared : count > kAtlasBankSize ? kVersionBanked :
                         atlas.format == AtlasFormat::RGBA8 ? kVersionRgba8 : kVersionFormatted;
    w.number(magic);
    w.number(version);
    w.number(atlas.sliceSize);
    w.number(uint32_t(atlas.kind));
    if (version >= kVersionFormatted) w.number(uint32_t(atlas.format));
    w.number(uint32_t(count));
    for (const auto &p : atlas.paths) w.string(p);
}

// Everything before the texels. The reader is left at the first byte after the paths.
SnanTextureAtlas readHeader(io::Reader &r, uint32_t &version)
{
    if (r.number<uint32_t>() != magic)
        throw std::runtime_error("Unsupported cache format");
    version = r.number<uint32_t>();
    if (version < kVersionRgba8 || version > kVersionShared)
        throw std::runtime_error("Unsupported SATL version");
    SnanTextureAtlas atlas;
    atlas.sliceSize = r.number<uint32_t>();
    atlas.kind = AtlasKind(r.number<uint32_t>());
    atlas.format = (version >= kVersionFormatted) ? AtlasFormat(r.number<uint32_t>()) : AtlasFormat::RGBA8;
    auto count = r.count(version >= kVersionBanked ? kMaxAtlasSlices : kAtlasBankSize);
    dimensions(atlas.sliceSize, count, atlas.kind, atlas.format);
    for (uint32_t i = 0; i < count; ++i)
        atlas.paths.push_back(r.string());
    return atlas;
}

std::filesystem::path sharedBase(const std::filesystem::path &path)
{
    return path.parent_path().parent_path() / path.filename();
}

// Fills the slices taken from the base file and returns the digest of those texels.
uint64_t readShared(const std::filesystem::path &file, SnanTextureAtlas &atlas, std::span<const uint32_t> source)
{
    io::Reader r(file);
    uint32_t version{};
    const auto base = readHeader(r, version);
    const auto stride = sliceBytes(atlas.sliceSize, atlas.format);
    if (version == kVersionShared || base.sliceSize != atlas.sliceSize || base.kind != atlas.kind ||
        base.format != atlas.format || r.remaining != stride * base.paths.size())
        throw std::runtime_error("Seasonal atlas does not fit " + file.string());
    std::vector<uint32_t> target(base.paths.size(), kOwnSlice);
    for (uint32_t i = 0; i < source.size(); ++i)
    {
        if (source[i] & kOwnSlice) continue;
        if (source[i] >= target.size() || target[source[i]] != kOwnSlice || base.paths[source[i]] != atlas.paths[i])
            throw std::runtime_error("Invalid shared slice in the seasonal atlas");
        target[source[i]] = i;
    }
    uint64_t digest = 0;
    std::vector<uint8_t> skipped(stride);
    for (const auto to : target)
    {
        auto *out = to == kOwnSlice ? skipped.data() : atlas.pixels.data() + stride * to;
        r.bytes(out, stride);
        if (to != kOwnSlice) digest = XXH64(out, stride, digest);
    }
    return digest;
}

// Writes `atlas` as the slices of `base` it can use plus its own. Returns the number of its own.
template <class Slice>
size_t writeShared(const std::filesystem::path &path, const SnanTextureAtlas &atlas, const SnanTextureAtlas &base,
                   std::span<const uint8_t> basePixels, const Slice &slice)
{
    const auto stride = sliceBytes(atlas.sliceSize, atlas.format);
    std::unordered_map<std::string_view, uint32_t> known;
    for (uint32_t i = 0; i < base.paths.size(); ++i) known.emplace(base.paths[i], i);
    std::vector<uint32_t> source(atlas.paths.size(), kOwnSlice), own;
    ParallelFor(source.size(), 8, [&](size_t i) {
        const auto found = known.find(atlas.paths[i]);
        if (found == known.end()) return;
        const auto *there = basePixels.data() + stride * found->second;
        if (slice(i) == there || !std::memcmp(slice(i), there, stride)) source[i] = found->second;
    });
    std::vector<uint8_t> taken(base.paths.size());
    for (uint32_t i = 0; i < source.size(); ++i)
    {
        if (source[i] & kOwnSlice)
        {
            source[i] = kOwnSlice | uint32_t(own.size());
            own.push_back(i);
        }
        else taken[source[i]] = 1;
    }
    uint64_t digest = 0;
    for (size_t i = 0; i < taken.size(); ++i)
        if (taken[i]) digest = XXH64(basePixels.data() + stride * i, stride, digest);
    io::Writer w(path);
    writeHeader(w, atlas, true);
    w.number(digest);
    for (const auto s : source) w.number(s);
    for (const auto i : own) w.bytes(slice(i), stride);
    w.finish();
    io::Reader r(path);
    uint32_t version{};
    const auto saved = readHeader(r, version);
    const auto savedDigest = r.number<uint64_t>();
    std::vector<uint32_t> savedSource(source.size());
    r.bytes(savedSource.data(), savedSource.size() * sizeof(uint32_t));
    bool good = version == kVersionShared && saved.paths == atlas.paths && savedDigest == digest && savedSource == source &&
                r.remaining == own.size() * stride;
    std::vector<uint8_t> texels(stride);
    for (size_t i = 0; good && i < own.size(); ++i)
    {
        r.bytes(texels.data(), stride);
        good = !std::memcmp(texels.data(), slice(own[i]), stride);
    }
    if (!good) throw std::runtime_error("Seasonal atlas verification failed: " + path.string());
    return own.size();
}
} // namespace

size_t SnanTextureAtlas::SaveShared(const std::filesystem::path &path) const
{
    validate(*this);
    const auto file = sharedBase(path);
    const auto base = Load(file);
    const auto stride = sliceBytes(sliceSize, format);
    if (base.sliceSize != sliceSize || base.kind != kind || base.format != format)
        throw std::runtime_error("Seasonal atlas does not fit " + file.string());
    const auto own = writeShared(path, *this, base, base.pixels, [&](size_t i) { return pixels.data() + stride * i; });
    const auto saved = Load(path);
    if (saved.paths != paths || saved.pixels != pixels)
        throw std::runtime_error("Seasonal atlas verification failed: " + path.string());
    return own;
}

SnanTextureAtlas SnanTextureAtlas::Load(const std::filesystem::path &path)
{
    io::Reader r(path);
    uint32_t version{};
    auto atlas = readHeader(r, version);
    const auto count = uint32_t(atlas.paths.size());
    if (version == kVersionShared)
    {
        const auto stride = sliceBytes(atlas.sliceSize, atlas.format);
        const auto digest = r.number<uint64_t>();
        std::vector<uint32_t> source(count);
        r.bytes(source.data(), source.size() * sizeof(uint32_t));
        const auto own = uint32_t(std::ranges::count_if(source, [](uint32_t s) { return s & kOwnSlice; }));
        if (r.remaining != stride * own)
            throw std::runtime_error("Invalid SATL payload length");
        atlas.pixels.resize(stride * count);
        uint32_t next = 0;
        for (uint32_t i = 0; i < count; ++i)
        {
            if (!(source[i] & kOwnSlice)) continue;
            if (source[i] != (kOwnSlice | next++))
                throw std::runtime_error("Invalid own slice in the seasonal atlas");
            r.bytes(atlas.pixels.data() + stride * i, stride);
        }
        if (readShared(sharedBase(path), atlas, source) != digest)
            throw std::runtime_error("The base textures changed after this season was added: " + path.string());
        validate(atlas);
        return atlas;
    }
    if (r.remaining != sliceBytes(atlas.sliceSize, atlas.format) * count)
        throw std::runtime_error("Invalid SATL payload length");
    atlas.pixels.resize(size_t(r.remaining));
    r.bytes(atlas.pixels.data(), atlas.pixels.size());
    validate(atlas);
    return atlas;
}

namespace
{
void uploadBank(ID3D11Device *device, const SnanTextureAtlas &atlas, uint32_t first,
                ComPtr<ID3D11Texture2D> &outTex, ComPtr<ID3D11ShaderResourceView> &outSrv,
                std::span<const uint32_t> order = {}, bool bc1 = false, bool half = false)
{
    const auto sliceSize = atlas.sliceSize;
    const auto format = atlas.format;
    D3D11_TEXTURE2D_DESC d{};
    half = half && sliceSize >= 8; // blocks need a whole 4x4 top level
    d.Width = d.Height = half ? sliceSize / 2 : sliceSize;
    d.MipLevels = std::bit_width(d.Width);
    d.ArraySize = order.empty() ? std::min(kAtlasBankSize, uint32_t(atlas.paths.size()) - first) : uint32_t(order.size());
    d.Format = bc1 ? DXGI_FORMAT_BC1_UNORM :
               format == AtlasFormat::BC3 ? DXGI_FORMAT_BC3_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_IMMUTABLE;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<D3D11_SUBRESOURCE_DATA> init;
    init.reserve(size_t(d.ArraySize) * d.MipLevels);
    const auto stride = sliceBytes(sliceSize, format);
    const size_t divisor = bc1 ? 2u : 1u;
    for (UINT slice = 0; slice < d.ArraySize; ++slice)
    {
        size_t offset = (order.empty() ? first + slice : order[slice]) * stride;
        for (UINT size = sliceSize; size; size /= 2)
        {
            const UINT pitch = UINT(mipRowPitch(size, format) / divisor);
            if (size <= d.Width) init.push_back({atlas.pixels.data() + offset, pitch, 0});
            offset += mipBytes(size, format) / divisor;
        }
    }
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    check(device->CreateTexture2D(&d, init.data(), &tex), "Upload texture array");
    D3D11_SHADER_RESOURCE_VIEW_DESC view{};
    view.Format = d.Format;
    view.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    view.Texture2DArray.ArraySize = d.ArraySize;
    view.Texture2DArray.MipLevels = d.MipLevels;
    check(device->CreateShaderResourceView(tex.Get(), &view, &srv), "Create array SRV");
    outTex = std::move(tex);
    outSrv = std::move(srv);
}

// The SATL encoder writes descending RGB565 endpoints and uses selector 0
// for flat blocks. In that subset the BC3 color half is already a BC1 block.
// Other BC3 blocks may select BC1's three-color/transparent mode.
// When that could change a sample, keep BC3 for the whole slice.
bool canDropAlpha(std::span<const uint8_t> bytes, bool rgbOnly, bool &nonOpaque)
{
    for (size_t i = 0; i < bytes.size(); i += 16)
    {
        // If any draw may read alpha, require exact opaque blocks in every mip.
        uint64_t alpha;
        uint32_t colors, selectors;
        std::memcpy(&alpha, bytes.data() + i, 8);
        std::memcpy(&colors, bytes.data() + i + 8, 4);
        std::memcpy(&selectors, bytes.data() + i + 12, 4);
        const uint32_t hi = colors & 0xffffu, lo = colors >> 16;
        nonOpaque |= alpha != 0xffffu;
        if ((!rgbOnly && nonOpaque) || hi < lo || (hi == lo && selectors != 0))
            return false;
    }
    return true;
}
} // namespace

AtlasUpload::AtlasUpload(SnanTextureAtlas &&source, std::span<const uint8_t> rgbOnly,
                         std::span<const uint8_t> keepFull) : source_(std::move(source))
{
    if (!keepFull.empty() && keepFull.size() != source_.paths.size())
        throw std::invalid_argument("Invalid atlas resolution mask");
    if (!rgbOnly.empty() && (source_.kind != AtlasKind::Diffuse || rgbOnly.size() != source_.paths.size()))
        throw std::invalid_argument("Invalid diffuse atlas usage mask");
    if (source_.paths.empty() && source_.pixels.empty()) return;
    validate(source_);
    const bool compressed = source_.format == AtlasFormat::BC3;
    if (!compressed && keepFull.empty()) return;

    const auto count = uint32_t(source_.paths.size());
    const auto stride = sliceBytes(source_.sliceSize, source_.format);
    const bool normals = source_.kind == AtlasKind::Normal;
    const bool selective = !keepFull.empty();
    uint32_t primaryCount = 1; // Fallback slice 0 always stays in bank 0.
    std::vector<uint8_t> eligible(count);
    if (!rgbOnly.empty()) dropped_.resize(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        bool nonOpaque = false;
        const bool colorOnly = normals || (!rgbOnly.empty() && i && rgbOnly[i]);
        eligible[i] = compressed && canDropAlpha(std::span(source_.pixels).subspan(i * stride, stride), colorOnly, nonOpaque);
        if (selective && i && (keepFull[i] || !eligible[i])) ++primaryCount;
        if (!dropped_.empty()) dropped_[i] = eligible[i] && nonOpaque;
    }

    // D3D11 requires one size per array. Auto groups by material usage, even
    // when a leaf texture happens to be opaque. Otherwise optimize for BC1.
    // Keep fallback 0 in bank 0. Any bank with overflow cutouts stays full.
    // Unreferenced diffuse slices can still carry alpha. Keep them out of
    // the BC1 bank when possible, prioritizing full-size cutouts if bank 0 fills.
    const bool requireBC1 = compressed && !normals && primaryCount <= kAtlasBankSize;
    const auto second = [&](uint32_t i) {
        if (!i) return false;
        if (!selective) return eligible[i] != 0;
        return !keepFull[i] && (!requireBC1 || eligible[i]);
    };
    uint32_t candidates = 0;
    for (uint32_t i = 1; i < count; ++i) candidates += second(i);
    const bool split = candidates && count - candidates <= kAtlasBankSize &&
                       (selective ? candidates < count - 1 : !normals && !std::ranges::all_of(eligible, [](auto v) { return v != 0; }));
    if (split) remap_.resize(count);
    bc1_.fill(true);
    for (uint32_t i = 0; i < count; ++i)
    {
        const uint32_t bank = split ? uint32_t(second(i) && order_[1].size() < kAtlasBankSize) : i / kAtlasBankSize;
        if (selective && keepFull[i]) fullSize_[bank] = true;
        auto &order = order_[bank];
        if (split) remap_[i] = bank * kAtlasBankSize + uint32_t(order.size());
        order.push_back(i);
        if (!eligible[i]) bc1_[bank] = false;
    }
    // Pack forward within each source slice. The next source block is always
    // ahead of the destination, so no second world-sized allocation is needed.
    for (size_t bank = 0; bank < order_.size(); ++bank)
    {
        if (!bc1_[bank])
        {
            // The bank limit can keep even eligible slices in BC3.
            if (!dropped_.empty())
                for (auto i : order_[bank]) dropped_[i] = 0;
            continue;
        }
        for (auto i : order_[bank])
        {
            auto *data = source_.pixels.data() + i * stride;
            for (size_t offset = 0; offset < stride; offset += 16)
                std::memcpy(data + offset / 2, data + offset + 8, 8);
            saved_ += stride / 2;
        }
    }
}

AtlasViews AtlasUpload::Upload(ID3D11Device *device, bool half) const
{
    if (order_[0].empty()) return source_.UploadToD3D11TextureArrays(device, half);
    if (!device) throw std::invalid_argument("Null atlas device");
    AtlasViews views{};
    for (size_t bank = 0; bank < order_.size(); ++bank)
    {
        if (order_[bank].empty()) continue;
        ComPtr<ID3D11Texture2D> texture;
        uploadBank(device, source_, 0, texture, views[bank], order_[bank], bc1_[bank], half && !fullSize_[bank]);
    }
    return views;
}

AtlasViews SnanTextureAtlas::UploadToD3D11TextureArrays(ID3D11Device *device, bool half) const
{
    if (!device)
        throw std::invalid_argument("Null atlas device");
    validate(*this);
    AtlasViews views{};
    for (uint32_t first = 0; first < paths.size(); first += kAtlasBankSize)
    {
        ComPtr<ID3D11Texture2D> tex;
        uploadBank(device, *this, first, tex, views[first / kAtlasBankSize], {}, false, half);
    }
    return views;
}

void SnanTextureAtlas::UploadToD3D11TextureArray(ID3D11Device *device, ComPtr<ID3D11Texture2D> &outTex,
                                                 ComPtr<ID3D11ShaderResourceView> &outSrv) const
{
    if (!device || paths.size() > kAtlasBankSize)
        throw std::invalid_argument("Single-array upload requires a device and at most 2048 slices");
    validate(*this);
    uploadBank(device, *this, 0, outTex, outSrv);
}
} // namespace snan::pipeline
