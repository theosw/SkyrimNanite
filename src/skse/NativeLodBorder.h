#pragma once

#include "NativeLodTileCoverage.h"
#include <cstring>
#include <d3d11.h>
#include <numeric>
#include <wrl/client.h>

namespace snan::skse {

// Native BTOs merge unrelated objects into the same draw. Level 4 may have
// cell segments, but coarser parents often contain just one segment. Select
// whole index-connected pieces in either case. Every vertex must be outside
// the SAME side of the cooked extent, so a crossing wall is never sliced.
// Keep the original offsets for Skyrim's own segment and large-ref culling.
inline std::size_t FilterNativeLodBorder(const NativeLodBorder& border, std::span<const std::byte> vertices,
                                         unsigned stride, std::span<std::uint16_t> indices) {
    const auto& e = border.extent;
    const auto& tile = border.tile;
    if (stride < 12 || vertices.empty() || vertices.size() % stride || indices.size() % 3 ||
        !tile.Valid() || !(e.left <= e.right && e.bottom <= e.top))
        return 0;
    const auto count = vertices.size() / stride;
    if (count > UINT16_MAX)
        return 0;
    std::vector<std::uint16_t> parent(count);
    std::iota(parent.begin(), parent.end(), std::uint16_t{0});
    auto root = [&](std::uint16_t i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        const auto a = indices[i], b = indices[i + 1], c = indices[i + 2];
        if (a >= count || b >= count || c >= count)
            return 0;
        const auto first = root(a);
        parent[root(b)] = first;
        parent[root(c)] = first;
    }
    std::vector<std::uint8_t> outside(count, 0xF);
    for (std::size_t i = 0; i < count; ++i) {
        float xy[2];
        std::memcpy(xy, vertices.data() + stride * i, sizeof(xy));
        const double x = tile.cellX * NativeLodTileCoverage::kCellSize + double(xy[0]) * tile.level;
        const double y = tile.cellY * NativeLodTileCoverage::kCellSize + double(xy[1]) * tile.level;
        constexpr double maxWorld = 32768. * NativeLodTileCoverage::kCellSize;
        if (!(std::abs(x) <= maxWorld && std::abs(y) <= maxWorld))
            return 0;
        outside[root(static_cast<std::uint16_t>(i))] &= static_cast<std::uint8_t>(
            (x < e.left) | ((x > e.right) << 1) | ((y < e.bottom) << 2) | ((y > e.top) << 3));
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        if (outside[root(indices[i])])
            ++kept;
        else
            indices[i] = indices[i + 1] = indices[i + 2] = 0;
    }
    return kept;
}

// Render-thread only, owned by the attached block. Read the actual winning
// buffers once, including loose overrides and archives. Never wait for the GPU
// or change the decision between depth and colour in the same frame.
class NativeLodBorderCache {
    using Buffer = Microsoft::WRL::ComPtr<ID3D11Buffer>;
    struct Entry {
        Buffer vb, ib, staging, filtered;
        UINT stride{}, vertexBytes{}, indexBytes{};
        std::uint64_t lastAttempt{};
    };
    std::unordered_map<ID3D11Buffer*, Entry> entries_;

    static bool ValidBuffer(ID3D11Buffer* buffer, ID3D11Device* device, UINT bind, UINT bytes) {
        D3D11_BUFFER_DESC desc{};
        buffer->GetDesc(&desc);
        Microsoft::WRL::ComPtr<ID3D11Device> owner;
        buffer->GetDevice(&owner);
        return owner.Get() == device && (desc.BindFlags & bind) && desc.ByteWidth >= bytes &&
               !(desc.BindFlags & (D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_STREAM_OUTPUT)) &&
               (desc.Usage == D3D11_USAGE_DEFAULT || desc.Usage == D3D11_USAGE_IMMUTABLE);
    }

  public:
    ID3D11Buffer* Resolve(const NativeLodBorder& border, ID3D11Device* device, ID3D11DeviceContext* context,
                         std::uint64_t frame, ID3D11Buffer* vb, ID3D11Buffer* ib,
                         UINT stride, std::uint16_t vertices, std::uint16_t triangles,
                         std::size_t* newlyKept = nullptr) {
        if (!device || !context || !vb || !ib || stride < 12 || stride > 60 || !vertices || !triangles)
            return nullptr;
        const UINT vbBytes = vertices * stride;
        const UINT ibBytes = triangles * 6u;
        auto [it, inserted] = entries_.try_emplace(ib);
        auto& entry = it->second;
        if (inserted) {
            entry.vb = vb;
            entry.ib = ib;
            entry.stride = stride;
            entry.vertexBytes = vbBytes;
            entry.indexBytes = ibBytes;
            entry.lastAttempt = frame;
            if (!ValidBuffer(vb, device, D3D11_BIND_VERTEX_BUFFER, vbBytes) ||
                !ValidBuffer(ib, device, D3D11_BIND_INDEX_BUFFER, ibBytes))
                return nullptr;
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = vbBytes + ibBytes;
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (SUCCEEDED(device->CreateBuffer(&desc, nullptr, &entry.staging))) {
                const D3D11_BOX vbRange{0, 0, 0, vbBytes, 1, 1}, ibRange{0, 0, 0, ibBytes, 1, 1};
                context->CopySubresourceRegion(entry.staging.Get(), 0, 0, 0, 0, vb, 0, &vbRange);
                context->CopySubresourceRegion(entry.staging.Get(), 0, vbBytes, 0, 0, ib, 0, &ibRange);
            }
            return nullptr;
        }
        if (entry.vb.Get() != vb || entry.stride != stride || entry.vertexBytes != vbBytes ||
            entry.indexBytes != ibBytes)
            return nullptr;
        if (!entry.staging || entry.lastAttempt == frame)
            return entry.filtered.Get();
        entry.lastAttempt = frame;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const auto hr = context->Map(entry.staging.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
        if (hr == DXGI_ERROR_WAS_STILL_DRAWING)
            return nullptr;
        auto staging = std::move(entry.staging);
        if (FAILED(hr))
            return nullptr;
        struct Unmap {
            ID3D11DeviceContext* context;
            ID3D11Buffer* buffer;
            ~Unmap() { context->Unmap(buffer, 0); }
        } unmap{context, staging.Get()};
        const auto* bytes = static_cast<const std::byte*>(mapped.pData);
        std::vector<std::uint16_t> indices(triangles * 3u);
        std::memcpy(indices.data(), bytes + vbBytes, ibBytes);
        const auto kept = FilterNativeLodBorder(border, {bytes, vbBytes}, stride, indices);
        if (kept == triangles) {
            entry.filtered = ib;
        } else if (kept) {
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = ibBytes;
            desc.BindFlags = D3D11_BIND_INDEX_BUFFER;
            desc.Usage = D3D11_USAGE_IMMUTABLE;
            const D3D11_SUBRESOURCE_DATA init{indices.data(), 0, 0};
            if (FAILED(device->CreateBuffer(&desc, &init, &entry.filtered)))
                return nullptr;
        }
        if (newlyKept) *newlyKept = kept;
        return entry.filtered.Get();
    }
};

} // namespace snan::skse
