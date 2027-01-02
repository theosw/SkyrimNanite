#include "viewer/D3D11NaniteRenderer.h"
#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace snan::viewer
{
    using namespace DirectX;

    // Grow the distant side by one cell for the sun only, including diagonal
    // neighbours. Read only the original grid so one update cannot flood-fill
    // the interior. Never pull in bits across a row or from enable conditions.
    static void ExpandSunCells(std::array<std::uint32_t, kCellMaskWords>& dst,
                               const std::uint32_t* cells) noexcept
    {
        constexpr unsigned stride = kCellGridSide / 32u;
        static_assert(kCellGridSide % 32u == 0);
        auto vertical = [&](unsigned w) {
            auto bits = cells[w];
            if (w >= stride) bits |= cells[w - stride];
            if (w + stride < kCellMaskWords) bits |= cells[w + stride];
            return bits;
        };
        for (unsigned w = 0; w < kCellMaskWords; ++w) {
            if (cells[w] == UINT32_MAX) {
                dst[w] = UINT32_MAX;
                continue;
            }
            const auto bits = vertical(w);
            dst[w] = bits | (bits << 1u) | (bits >> 1u);
            if (w % stride) dst[w] |= vertical(w - 1) >> 31u;
            if (w % stride + 1u < stride) dst[w] |= vertical(w + 1) << 31u;
        }
    }

    bool DistantSun::Project(Projection& out, const XMFLOAT3& camera, const XMFLOAT3& sun,
                             const Projection* cached) noexcept
    {
        if (!std::isfinite(camera.x) || !std::isfinite(camera.y) || !std::isfinite(camera.z)) return false;
        const float n = std::sqrt(sun.x * sun.x + sun.y * sun.y + sun.z * sun.z);
        if (!std::isfinite(n) || n < 1e-6f || sun.z <= 0.04f * n) return false;
        const XMFLOAT3 s{sun.x / n, sun.y / n, sun.z / n};
        const auto dot = [](XMFLOAT4 a, XMFLOAT3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
        // Measure drift against the last rendered basis, including across
        // caster changes and camera snaps. Only a sun turn rotates the grid.
        const float turn = cached ? -dot(cached->z, s) * (halfDepth * 2.0f) : -1.0f;
        const bool hold = turn > 0.9999985f;
        if (hold) {
            out = *cached;
        } else {
            out.scale = {1.0f / halfWidth, cached ? 1.0f - cached->scale.y : 0.0f, 0.5f / halfDepth, float(resolution)};
            XMFLOAT3 x;
            if (turn > fadeTurn) {
                // Tilt the last grid, without spinning it about the light.
                const auto& c = cached->x;
                const float along = dot(c, s);
                x = {c.x - s.x * along, c.y - s.y * along, c.z - s.z * along};
                const float inverse = 1.0f / std::sqrt(x.x * x.x + x.y * x.y + x.z * x.z);
                x = {x.x * inverse, x.y * inverse, x.z * inverse};
            } else {
                // Rotate +Z to the sun without a singular up vector at midday.
                const float k = 1.0f / (1.0f + s.z);
                x = {1.0f - s.x * s.x * k, -s.x * s.y * k, -s.x};
            }
            out.x = {x.x * out.scale.x, x.y * out.scale.x, x.z * out.scale.x, 0};
            out.y = {(s.y * x.z - s.z * x.y) * out.scale.x, (s.z * x.x - s.x * x.z) * out.scale.x,
                     (s.x * x.y - s.y * x.x) * out.scale.x, 0};
            out.z = {-s.x * out.scale.z, -s.y * out.scale.z, -s.z * out.scale.z, 0};
        }
        // Snap each axis independently in clip space. A walk along one axis
        // leaves the other offsets alone while they remain inside the guard.
        const auto snap = [&](XMFLOAT4& plane, const XMFLOAT4* old, float offset, float step, float guard) {
            const float center = dot(plane, camera);
            if (!old) {
                plane.w = offset - std::round(center / step) * step;
                return;
            }
            // Turn about the camera. About the world's origin, a hundred thousand units off, the texels
            // would land somewhere else after every turn and each shadow edge would be rounded anew.
            if (!hold) plane.w = dot(*old, camera) + old->w - center;
            const float away = center + plane.w - offset;
            if (std::abs(away) > guard) plane.w -= std::round(away / step) * step;
        };
        constexpr float stride = 64.0f * texel / halfWidth;
        constexpr float depthStride = 4096.0f / (2.0f * halfDepth);
        snap(out.x, cached ? &cached->x : nullptr, 0, stride, stride);
        snap(out.y, cached ? &cached->y : nullptr, 0, stride, stride);
        snap(out.z, cached ? &cached->z : nullptr, 0.5f, depthStride, 2.0f * depthStride);
        return std::isfinite(out.x.w) && std::isfinite(out.y.w) && std::isfinite(out.z.w);
    }

    bool DistantSun::Allocate(ID3D11Device* device) noexcept
    {
        if (failed) return false;
        if (srv) return true;
        // D16 in this range has a world depth step of 2 units, significantly
        // below the 24-unit texel. Two maps of 10 MiB when enabled, with a second mip for PSSunRange.
        D3D11_TEXTURE2D_DESC t{};
        t.Width = t.Height = resolution;
        t.SampleDesc.Count = 1;
        t.ArraySize = t.MipLevels = 2;
        t.Format = DXGI_FORMAT_R16_TYPELESS;
        t.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        D3D11_DEPTH_STENCIL_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_D16_UNORM;
        d.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY;
        d.Texture2DArray.ArraySize = 1;
        D3D11_SHADER_RESOURCE_VIEW_DESC s{};
        s.Format = DXGI_FORMAT_R16_UNORM;
        s.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        s.Texture2DArray.MipLevels = s.Texture2DArray.ArraySize = 2;
        D3D11_BUFFER_DESC b{};
        b.ByteWidth = sizeof(Constants);
        b.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        D3D11_BUFFER_DESC readback{};
        readback.ByteWidth = 8;
        readback.Usage = D3D11_USAGE_STAGING;
        readback.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        D3D11_RASTERIZER_DESC r{};
        r.FillMode = D3D11_FILL_SOLID;
        r.CullMode = D3D11_CULL_NONE;
        r.DepthClipEnable = true;
        r.SlopeScaledDepthBias = 1.5f;
        r.DepthBiasClamp = 4 * texel / (halfDepth * 2.0f);
        ComPtr<ID3D11Texture2D> depth;
        HRESULT hr = S_OK;
        auto failAt = [&](const char* where, HRESULT code) noexcept {
            *this = {};
            failed = true;
            failStage = where;
            failHr = code;
            if (code == DXGI_ERROR_DEVICE_REMOVED && device) {
                const HRESULT reason = device->GetDeviceRemovedReason();
                if (FAILED(reason)) failHr = reason;
            }
            return false;
        };
        if (FAILED(hr = device->CreateTexture2D(&t, nullptr, &depth)))
            return failAt("CreateTexture2D", hr);
        for (UINT i = 0; i < 2; ++i) {
            const CD3D11_DEPTH_STENCIL_VIEW_DESC map(d.ViewDimension, d.Format, 0, i, 1), range(d.ViewDimension, d.Format, 1, i, 1);
            const CD3D11_SHADER_RESOURCE_VIEW_DESC source(s.ViewDimension, s.Format, 0, 1, i, 1);
            if (FAILED(hr = device->CreateDepthStencilView(depth.Get(), &map, &dsv[i])))
                return failAt("CreateDepthStencilView(map)", hr);
            if (FAILED(hr = device->CreateDepthStencilView(depth.Get(), &range, &rangeDsv[i])))
                return failAt("CreateDepthStencilView(range)", hr);
            if (FAILED(hr = device->CreateShaderResourceView(depth.Get(), &source, &mapSrv[i])))
                return failAt("CreateShaderResourceView(map)", hr);
        }
        if (FAILED(hr = device->CreateShaderResourceView(depth.Get(), &s, &srv)))
            return failAt("CreateShaderResourceView(array)", hr);
        if (FAILED(hr = device->CreateBuffer(&b, nullptr, &cb)))
            return failAt("CreateBuffer(cb)", hr);
        if (FAILED(hr = device->CreateBuffer(&readback, nullptr, &counters)))
            return failAt("CreateBuffer(readback)", hr);
        if (FAILED(hr = device->CreateRasterizerState(&r, &raster)))
            return failAt("CreateRasterizerState", hr);
        // Optional GPU timestamp query ring: never fail DistantSun allocation if queries are unsupported.
        bool timingOk = true;
        for (auto& slot : timingRing) {
            D3D11_QUERY_DESC qd{};
            qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
            if (FAILED(device->CreateQuery(&qd, &slot.disjoint))) {
                timingOk = false;
                break;
            }
            qd.Query = D3D11_QUERY_TIMESTAMP;
            if (FAILED(device->CreateQuery(&qd, &slot.t0)) ||
                FAILED(device->CreateQuery(&qd, &slot.t1)) ||
                FAILED(device->CreateQuery(&qd, &slot.t2)) ||
                FAILED(device->CreateQuery(&qd, &slot.t3)) ||
                FAILED(device->CreateBuffer(&readback, nullptr, &slot.counters))) {
                timingOk = false;
                break;
            }
        }
        if (!timingOk) {
            timingRing = {};
        }
        return true;
    }

    bool D3D11NaniteRenderer::PrepareDistantSun(const ExternalRenderParams* view)
    {
        auto& map = m_distantSun;
        m_frame.hasDistantSun = 0;
        if (!view) return false; // no external main pass (prewarm, viewer or reflection)
        if (!view->distantSunShadows) {
            if (map.srv || map.failed) map = {};
            m_sunCasterCells = {};
            return false;
        }
        if (!m_sceneCommitted || !m_instanceCount || view->debugMode != DebugMode::Lit ||
            !(view->sunColor.x > 0 || view->sunColor.y > 0 || view->sunColor.z > 0))
            return false;
        const bool wholeMask = m_cellWords == kCellMaskWords;
        const auto casters = view->parentLod ? DistantSun::Casters::Parent
                           : view->groundShadows && wholeMask ? DistantSun::Casters::All
                           : view->shadowOverlap && wholeMask ? DistantSun::Casters::Overlap
                                                              : DistantSun::Casters::Distant;
        const bool wantDagLod = view->naniteShadowLod;
        const float wantErrorTexels = std::isfinite(view->naniteShadowErrorTexels)
            ? std::clamp(view->naniteShadowErrorTexels, 0.25f, 8.0f) : 1.0f;
        // The map before the last turn shows the casters of that time. Once those change, only the new one counts.
        const bool same = map.valid && map.casters == casters && map.dagLod == wantDagLod &&
                          (!wantDagLod || map.errorTexels == wantErrorTexels);
        const double now = view->mainFrameSeconds; // zero from a caller without a clock, then nothing fades
        if (!same || now < map.turned) map.turned = DistantSun::never;
        map.blend = float(std::min((now - map.turned) / DistantSun::fadeSeconds, 1.0));
        // Let one turn finish before the next, or the edges would jump from halfway between two maps.
        auto sun = view->sunDir;
        const auto& z = map.projection.z;
        const float length = std::sqrt(sun.x * sun.x + sun.y * sun.y + sun.z * sun.z);
        const float cosine = -(z.x * sun.x + z.y * sun.y + z.z * sun.z) * (DistantSun::halfDepth * 2.0f) / length;
        const bool gradual = same && now > 0.0 && cosine > DistantSun::fadeTurn;
        if (gradual && map.blend < 1.0f) sun = {-z.x, -z.y, -z.z};
        DistantSun::Projection next{};
        if (!DistantSun::Project(next, view->cameraWorldPos, sun, map.hasProjection ? &map.projection : nullptr) ||
            !map.Allocate(m_device.Get())) return false;
        const bool redraw = !same || std::memcmp(&map.projection, &next, sizeof(next)) != 0;
        if (map.hasProjection && next.scale.y != map.projection.scale.y) { // turned
            map.previous = map.projection;
            map.turned = gradual ? now : DistantSun::never;
            map.blend = gradual ? 0.0f : 1.0f;
        }
        map.casters = casters;
        map.dagLod = wantDagLod;
        map.errorTexels = wantErrorTexels;
        map.projection = next;
        map.hasProjection = true;
        m_frame.hasDistantSun = 1;
        m_frame.distantSun = map.projection;
        m_frame.distantSunPrevious = map.previous;
        m_frame.distantSunBlend = map.blend;
        return redraw;
    }

    static bool ResolveSunTimingSlot(ID3D11DeviceContext* ctx, DistantSun::TimingSlot& slot,
                                     DistantSun::Timings& latest, bool blocking) noexcept
    {
        if (!slot.pending) return true;
        const UINT flags = blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH;
        auto wait = [&](ID3D11Query* q, void* dst, UINT sz) {
            HRESULT hr;
            while ((hr = ctx->GetData(q, dst, sz, flags)) == S_FALSE) {
                if (!blocking) return false;
                std::this_thread::yield();
            }
            return SUCCEEDED(hr);
        };
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        UINT64 q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (!wait(slot.disjoint.Get(), &dj, sizeof(dj))) return false;
        if (!wait(slot.t0.Get(), &q0, sizeof(q0)) || !wait(slot.t1.Get(), &q1, sizeof(q1)) ||
            !wait(slot.t2.Get(), &q2, sizeof(q2)) || !wait(slot.t3.Get(), &q3, sizeof(q3)))
            return false;
        D3D11_MAPPED_SUBRESOURCE rd{};
        HRESULT hr;
        while ((hr = ctx->Map(slot.counters.Get(), 0, D3D11_MAP_READ, blocking ? 0u : D3D11_MAP_FLAG_DO_NOT_WAIT, &rd)) ==
               DXGI_ERROR_WAS_STILL_DRAWING) {
            if (!blocking) return false;
            std::this_thread::yield();
        }
        std::uint32_t chunks = 0u;
        if (SUCCEEDED(hr)) {
            const auto* v = static_cast<const std::uint32_t*>(rd.pData);
            chunks = v[1] ? UINT32_MAX : v[0];
            ctx->Unmap(slot.counters.Get(), 0);
        }
        slot.pending = false;
        if (!dj.Disjoint && dj.Frequency > 0 && q3 >= q0 && slot.refreshIndex >= latest.refreshIndex) {
            const double scale = 1000.0 / static_cast<double>(dj.Frequency);
            latest.cullMs = q1 >= q0 ? static_cast<double>(q1 - q0) * scale : 0.0;
            latest.drawMs = q2 >= q1 ? static_cast<double>(q2 - q1) * scale : 0.0;
            latest.rangeMs = q3 >= q2 ? static_cast<double>(q3 - q2) * scale : 0.0;
            latest.totalMs = static_cast<double>(q3 - q0) * scale;
            latest.chunks = chunks;
            latest.draws = slot.draws;
            latest.refreshIndex = slot.refreshIndex;
            latest.valid = true;
        }
        return true;
    }

    struct PreparedSunDagShaders
    {
        template <class T>
        using ComPtr = Microsoft::WRL::ComPtr<T>;

        ComPtr<ID3D11ComputeShader> csInstCull, csBuildArgs, csGroupCull, csPrefixArgs;
        ComPtr<ID3D11ComputeShader> csCoarseFallback, csFinalizeRetry, csEmitIndices;
        ComPtr<ID3D11VertexShader> vsDepth, vsAlpha;
        ComPtr<ID3D11PixelShader> psAlpha;
        std::array<std::vector<std::uint8_t>, 10> dxbc;
    };

    void PreparedSunDagShadersDeleter::operator()(PreparedSunDagShaders* p) const noexcept
    {
        delete p;
    }

    PreparedSunDagShadersPtr D3D11NaniteRenderer::PrepareSunDagShadersOffThread(
        ID3D11Device* device, const std::filesystem::path& shaderDir, std::string* outError)
    {
        if (shaderDir.empty()) {
            if (outError) *outError = "PrepareSunDagShadersOffThread: empty shaderDir.";
            return nullptr;
        }
        PreparedSunDagShadersPtr out(new PreparedSunDagShaders());
        const bool mtDevice = device && ((device->GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED) == 0u);
        const D3D_SHADER_MACRO csDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO vsOpaqueDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "1" }, { "SUN_DAG_ALPHA_TEST", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO vsAlphaDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "1" }, { "SUN_DAG_ALPHA_TEST", "1" }, { nullptr, nullptr } };

        auto compileCs = [&](const char* entry, const D3D_SHADER_MACRO* macros,
                             Microsoft::WRL::ComPtr<ID3D11ComputeShader>& dst, std::vector<std::uint8_t>& blob) -> bool {
            std::vector<std::uint8_t> bc;
            if (!CompileCachedShaderFile(shaderDir, L"NaniteSunShadowDag.hlsl", entry, "cs_5_0", macros, bc, outError)) {
                return false;
            }
            if (mtDevice) {
                if (FAILED(device->CreateComputeShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()))) {
                    if (outError) *outError = std::string("CreateComputeShader failed for ") + entry;
                    return false;
                }
            } else {
                blob = std::move(bc);
            }
            return true;
        };
        auto compileVs = [&](const char* entry, const D3D_SHADER_MACRO* macros,
                             Microsoft::WRL::ComPtr<ID3D11VertexShader>& dst, std::vector<std::uint8_t>& blob) -> bool {
            std::vector<std::uint8_t> bc;
            if (!CompileCachedShaderFile(shaderDir, L"NaniteSunShadowDag.hlsl", entry, "vs_5_0", macros, bc, outError)) {
                return false;
            }
            if (mtDevice) {
                if (FAILED(device->CreateVertexShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()))) {
                    if (outError) *outError = std::string("CreateVertexShader failed for ") + entry;
                    return false;
                }
            } else {
                blob = std::move(bc);
            }
            return true;
        };
        auto compilePs = [&](const char* entry, const D3D_SHADER_MACRO* macros,
                             Microsoft::WRL::ComPtr<ID3D11PixelShader>& dst, std::vector<std::uint8_t>& blob) -> bool {
            std::vector<std::uint8_t> bc;
            if (!CompileCachedShaderFile(shaderDir, L"NaniteSunShadowDag.hlsl", entry, "ps_5_0", macros, bc, outError)) {
                return false;
            }
            if (mtDevice) {
                if (FAILED(device->CreatePixelShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()))) {
                    if (outError) *outError = std::string("CreatePixelShader failed for ") + entry;
                    return false;
                }
            } else {
                blob = std::move(bc);
            }
            return true;
        };

        if (!compileCs("CSSunDagInstanceCull", csDefs, out->csInstCull, out->dxbc[0]) ||
            !compileCs("CSSunDagBuildGroupArgs", csDefs, out->csBuildArgs, out->dxbc[1]) ||
            !compileCs("CSSunDagGroupClusterCull", csDefs, out->csGroupCull, out->dxbc[2]) ||
            !compileCs("CSSunDagPrefixAndArgs", csDefs, out->csPrefixArgs, out->dxbc[3]) ||
            !compileCs("CSSunDagCoarseFallback", csDefs, out->csCoarseFallback, out->dxbc[4]) ||
            !compileCs("CSSunDagFinalizeRetry", csDefs, out->csFinalizeRetry, out->dxbc[5]) ||
            !compileCs("CSSunDagEmitIndices", csDefs, out->csEmitIndices, out->dxbc[6]) ||
            !compileVs("VSSunDag", vsOpaqueDefs, out->vsDepth, out->dxbc[7]) ||
            !compileVs("VSSunDag", vsAlphaDefs, out->vsAlpha, out->dxbc[8]) ||
            !compilePs("PSSunDagAlpha", vsAlphaDefs, out->psAlpha, out->dxbc[9])) {
            return nullptr;
        }
        return out;
    }

    bool D3D11NaniteRenderer::InstallPreparedSunDagShaders(PreparedSunDagShaders& prepared, std::string* outError)
    {
        if (m_sunDagShadersCompiled) return true;
        if (!m_device) {
            if (outError) *outError = "InstallPreparedSunDagShaders called before device init.";
            return false;
        }
        ID3D11Device* dev = m_device.Get();
        auto takeCs = [&](Microsoft::WRL::ComPtr<ID3D11ComputeShader>& src, const std::vector<std::uint8_t>& bc,
                          Microsoft::WRL::ComPtr<ID3D11ComputeShader>& dst) -> bool {
            if (src) { dst = std::move(src); return true; }
            return !bc.empty() && SUCCEEDED(dev->CreateComputeShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };
        auto takeVs = [&](Microsoft::WRL::ComPtr<ID3D11VertexShader>& src, const std::vector<std::uint8_t>& bc,
                          Microsoft::WRL::ComPtr<ID3D11VertexShader>& dst) -> bool {
            if (src) { dst = std::move(src); return true; }
            return !bc.empty() && SUCCEEDED(dev->CreateVertexShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };
        auto takePs = [&](Microsoft::WRL::ComPtr<ID3D11PixelShader>& src, const std::vector<std::uint8_t>& bc,
                          Microsoft::WRL::ComPtr<ID3D11PixelShader>& dst) -> bool {
            if (src) { dst = std::move(src); return true; }
            return !bc.empty() && SUCCEEDED(dev->CreatePixelShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };

        Microsoft::WRL::ComPtr<ID3D11ComputeShader> c0, c1, c2, c3, c4, c5, c6;
        Microsoft::WRL::ComPtr<ID3D11VertexShader> v0, v1;
        Microsoft::WRL::ComPtr<ID3D11PixelShader> p0;
        if (!takeCs(prepared.csInstCull, prepared.dxbc[0], c0) ||
            !takeCs(prepared.csBuildArgs, prepared.dxbc[1], c1) ||
            !takeCs(prepared.csGroupCull, prepared.dxbc[2], c2) ||
            !takeCs(prepared.csPrefixArgs, prepared.dxbc[3], c3) ||
            !takeCs(prepared.csCoarseFallback, prepared.dxbc[4], c4) ||
            !takeCs(prepared.csFinalizeRetry, prepared.dxbc[5], c5) ||
            !takeCs(prepared.csEmitIndices, prepared.dxbc[6], c6) ||
            !takeVs(prepared.vsDepth, prepared.dxbc[7], v0) ||
            !takeVs(prepared.vsAlpha, prepared.dxbc[8], v1) ||
            !takePs(prepared.psAlpha, prepared.dxbc[9], p0)) {
            m_sunDagLastError = "InstallPreparedSunDagShaders: CreateShader failed.";
            if (outError) *outError = m_sunDagLastError;
            m_sunDagShadersFailed = true;
            return false;
        }
        m_csSunDagInstCull = std::move(c0);
        m_csSunDagBuildArgs = std::move(c1);
        m_csSunDagGroupCull = std::move(c2);
        m_csSunDagPrefixArgs = std::move(c3);
        m_csSunDagCoarseFallback = std::move(c4);
        m_csSunDagFinalizeRetry = std::move(c5);
        m_csSunDagEmitIndices = std::move(c6);
        m_vsSunDagDepth = std::move(v0);
        m_vsSunDagAlpha = std::move(v1);
        m_psSunDagAlpha = std::move(p0);
        m_sunDagLastError.clear();
        m_sunDagShadersFailed = false;
        m_sunDagShadersCompiled = true;
        return true;
    }

    bool D3D11NaniteRenderer::PrecompileSunDagBlobs(const std::filesystem::path& shaderDir, std::string* outError)
    {
        if (shaderDir.empty()) return false;
        const D3D_SHADER_MACRO csDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO vsOpaqueDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "1" }, { "SUN_DAG_ALPHA_TEST", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO vsAlphaDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "1" }, { "SUN_DAG_ALPHA_TEST", "1" }, { nullptr, nullptr } };
        std::vector<std::uint8_t> dxbc;
        auto pre = [&](const char* entry, const char* target, const D3D_SHADER_MACRO* macros) {
            return CompileCachedShaderFile(shaderDir, L"NaniteSunShadowDag.hlsl", entry, target, macros, dxbc, outError);
        };
        return pre("CSSunDagInstanceCull", "cs_5_0", csDefs) &&
               pre("CSSunDagBuildGroupArgs", "cs_5_0", csDefs) &&
               pre("CSSunDagGroupClusterCull", "cs_5_0", csDefs) &&
               pre("CSSunDagPrefixAndArgs", "cs_5_0", csDefs) &&
               pre("CSSunDagCoarseFallback", "cs_5_0", csDefs) &&
               pre("CSSunDagFinalizeRetry", "cs_5_0", csDefs) &&
               pre("CSSunDagEmitIndices", "cs_5_0", csDefs) &&
               pre("VSSunDag", "vs_5_0", vsOpaqueDefs) &&
               pre("VSSunDag", "vs_5_0", vsAlphaDefs) &&
               pre("PSSunDagAlpha", "ps_5_0", vsAlphaDefs);
    }

    bool D3D11NaniteRenderer::PrewarmSunDagShaders(std::string* outError)
    {
        return EnsureSunDagShaders(outError);
    }

    bool D3D11NaniteRenderer::EnsureSunDagShaders(std::string* outError)
    {
        if (m_sunDagShadersCompiled) return true;
        if (m_sunDagShadersFailed || !m_device || m_shaderDir.empty()) {
            if (outError && !m_sunDagLastError.empty()) *outError = m_sunDagLastError;
            return false;
        }
        std::string err;
        std::vector<std::uint8_t> dxbc;
        auto compile = [&](const char* entry, const char* target, const D3D_SHADER_MACRO* macros) {
            if (!CompileCachedShaderFile(m_shaderDir, L"NaniteSunShadowDag.hlsl", entry, target, macros, dxbc, &err)) {
                m_sunDagLastError = err;
                std::fprintf(stderr, "[SkyrimNanite] %s\n", err.c_str());
                OutputDebugStringA(err.c_str());
                return false;
            }
            return true;
        };
        const D3D_SHADER_MACRO csDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO vsOpaqueDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "1" }, { "SUN_DAG_ALPHA_TEST", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO vsAlphaDefs[] = { { "NANITE_INDEXED", "1" }, { "SUN_DAG_DRAW", "1" }, { "SUN_DAG_ALPHA_TEST", "1" }, { nullptr, nullptr } };
        const bool ok =
            compile("CSSunDagInstanceCull", "cs_5_0", csDefs) &&
            SUCCEEDED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSunDagInstCull.ReleaseAndGetAddressOf())) &&
            compile("CSSunDagBuildGroupArgs", "cs_5_0", csDefs) &&
            SUCCEEDED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSunDagBuildArgs.ReleaseAndGetAddressOf())) &&
            compile("CSSunDagGroupClusterCull", "cs_5_0", csDefs) &&
            SUCCEEDED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSunDagGroupCull.ReleaseAndGetAddressOf())) &&
            compile("CSSunDagPrefixAndArgs", "cs_5_0", csDefs) &&
            SUCCEEDED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSunDagPrefixArgs.ReleaseAndGetAddressOf())) &&
            compile("CSSunDagCoarseFallback", "cs_5_0", csDefs) &&
            SUCCEEDED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSunDagCoarseFallback.ReleaseAndGetAddressOf())) &&
            compile("CSSunDagFinalizeRetry", "cs_5_0", csDefs) &&
            SUCCEEDED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSunDagFinalizeRetry.ReleaseAndGetAddressOf())) &&
            compile("CSSunDagEmitIndices", "cs_5_0", csDefs) &&
            SUCCEEDED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSunDagEmitIndices.ReleaseAndGetAddressOf())) &&
            compile("VSSunDag", "vs_5_0", vsOpaqueDefs) &&
            SUCCEEDED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsSunDagDepth.ReleaseAndGetAddressOf())) &&
            compile("VSSunDag", "vs_5_0", vsAlphaDefs) &&
            SUCCEEDED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsSunDagAlpha.ReleaseAndGetAddressOf())) &&
            compile("PSSunDagAlpha", "ps_5_0", vsAlphaDefs) &&
            SUCCEEDED(m_device->CreatePixelShader(dxbc.data(), dxbc.size(), nullptr, m_psSunDagAlpha.ReleaseAndGetAddressOf()));
        if (!ok) {
            if (m_sunDagLastError.empty()) {
                m_sunDagLastError = "CreateShader failed for NaniteSunShadowDag shaders.";
            }
            if (outError) *outError = m_sunDagLastError;
            m_sunDagShadersFailed = true;
            return false;
        }
        m_sunDagLastError.clear();
        m_sunDagShadersCompiled = true;
        return true;
    }

    void D3D11NaniteRenderer::DrawDistantSunDag()
    {
        auto* ctx = m_context.Get();
        auto& map = m_distantSun;
        DistantSun::TimingSlot* tslot = nullptr;
        if (m_config.enableTimestamps && map.timingRing[0].disjoint) {
            for (auto& s : map.timingRing)
                ResolveSunTimingSlot(ctx, s, map.latestTimings, false);
            auto& cand = map.timingRing[map.nextTimingSlot];
            if (!cand.pending || ResolveSunTimingSlot(ctx, cand, map.latestTimings, false)) {
                tslot = &cand;
                ctx->Begin(tslot->disjoint.Get());
                ctx->End(tslot->t0.Get());
            }
        }
        // Kept-group floor = DistantSun::keptError (100u); hard upper cap well below 1000u so cliffs never self-blacken.
        const float solidErr = std::clamp(DistantSun::solidError * map.errorTexels, DistantSun::keptError, 600.0f);
        const float leafErr = std::clamp(DistantSun::leafError * map.errorTexels, DistantSun::keptError, 400.0f);
        const DistantSun::Constants constants{
            map.projection, map.casters == DistantSun::Casters::All ? 1u : 0u,
            solidErr, leafErr, m_config.PhysicalTriangleCapacity()
        };
        ctx->UpdateSubresource(map.cb.Get(), 0, nullptr, &constants, 0, 0);

        const UINT zero[4]{};
        ctx->ClearUnorderedAccessViewUint(m_workState.uav.Get(), zero);
        ctx->ClearUnorderedAccessViewUint(m_indirectArgs.uav.Get(), zero);

        auto* casterCells = m_cellMask.srv.Get();
        if (map.casters == DistantSun::Casters::All || map.casters == DistantSun::Casters::Overlap) {
            std::array<std::uint32_t, kCellMaskWords> cells;
            if (map.casters == DistantSun::Casters::All) cells.fill(UINT32_MAX);
            else ExpandSunCells(cells, m_cellBits.data());
            if (m_sunCasterCells.srv) {
                ctx->UpdateSubresource(m_sunCasterCells.buffer.Get(), 0, nullptr, cells.data(), 0, 0);
                casterCells = m_sunCasterCells.srv.Get();
            } else if (CreateStructuredBuffer(m_sunCasterCells, 4u, kCellMaskWords, cells.data(), false, nullptr)) {
                casterCells = m_sunCasterCells.srv.Get();
            }
        }

        // Bind static CS SRVs t0..t11; t12 (GroupChunks) and t13 (Survivors) bind strictly after their UAV pass ends.
        ID3D11ShaderResourceView* srvs[12] = {
            m_instances.srv.Get(), m_assets.srv.Get(), m_levels.srv.Get(), m_sortedGroups.srv.Get(),
            m_groups.srv.Get(), m_clusters.srv.Get(), m_materials.srv.Get(), m_cellMask.srv.Get(),
            casterCells, m_residency.srv.Get(), m_triangles.srv.Get(), m_instanceBounds.srv.Get()
        };
        ctx->CSSetShaderResources(0, 12, srvs);
        ctx->CSSetConstantBuffers(0, 1, m_frameCb.GetAddressOf());
        ctx->CSSetConstantBuffers(4, 1, map.cb.GetAddressOf());

        // Pass 1: CSSunDagInstanceCull -> GroupChunks (u2 = m_clusterScratch)
        ID3D11UnorderedAccessView* uavsP1[5] = {
            m_workState.uav.Get(), m_indirectArgs.uav.Get(), m_clusterScratch.uav.Get(), nullptr, nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP1, nullptr);
        ctx->CSSetShader(m_csSunDagInstCull.Get(), nullptr, 0);
        Dispatch2D((m_instanceCount + 63u) / 64u);

        // Pass 2: CSSunDagBuildGroupArgs -> IndirectArgs[48]
        ctx->CSSetShader(m_csSunDagBuildArgs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);

        // Pass 3: CSSunDagGroupClusterCull: GroupChunks (t12) -> Survivors (u3 = m_candidates).
        // Unbind m_indirectArgs.uav (u1) before DispatchIndirect to avoid D3D11 UAV/indirect-arg hazards.
        ID3D11UnorderedAccessView* uavsP3[5] = {
            m_workState.uav.Get(), nullptr, nullptr, m_candidates.uav.Get(), nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP3, nullptr);
        ID3D11ShaderResourceView* chunksSrv = m_clusterScratch.srv.Get();
        ctx->CSSetShaderResources(12, 1, &chunksSrv);
        ctx->CSSetShader(m_csSunDagGroupCull.Get(), nullptr, 0);
        ctx->DispatchIndirect(m_indirectArgs.buffer.Get(), 48u);

        // Pass 4: CSSunDagPrefixAndArgs -> DrawIndexedInstancedIndirect[0, 20] + Emit[48] + Retry[72] + Counters[64]
        ID3D11ShaderResourceView* nullSrv1 = nullptr;
        ctx->CSSetShaderResources(12, 1, &nullSrv1);
        ID3D11UnorderedAccessView* uavsP4[5] = {
            m_workState.uav.Get(), m_indirectArgs.uav.Get(), nullptr, nullptr, nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP4, nullptr);
        ctx->CSSetShader(m_csSunDagPrefixArgs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);

        // Pass 5: CSSunDagCoarseFallback (0 groups dispatched on normal frames; root-only cut on overflow).
        // Unbind m_indirectArgs.uav (u1) before DispatchIndirect.
        ID3D11UnorderedAccessView* uavsP5[5] = {
            m_workState.uav.Get(), nullptr, nullptr, m_candidates.uav.Get(), nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP5, nullptr);
        ctx->CSSetShader(m_csSunDagCoarseFallback.Get(), nullptr, 0);
        ctx->DispatchIndirect(m_indirectArgs.buffer.Get(), 72u);

        // Pass 6: CSSunDagFinalizeRetry (immediate 1-thread no-op when normal pass succeeded).
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP4, nullptr);
        ctx->CSSetShader(m_csSunDagFinalizeRetry.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);

        if (m_stream.compressedVramPool) {
            ID3D11UnorderedAccessView* clrUavs[8] = {};
            ID3D11ShaderResourceView* clrSrvs[14] = {};
            ctx->CSSetUnorderedAccessViews(0, 8, clrUavs, nullptr);
            ctx->CSSetShaderResources(0, 14, clrSrvs);
            ctx->CSSetShader(nullptr, nullptr, 0);
            m_decodedCache.activePassEpoch = AllocateDecodedCacheEpoch();
            EnsureActiveClustersDecoded(true, true, 0u, false);
            // Restore Pass 7 SRVs and constant buffers.
            ctx->CSSetShaderResources(0, 12, srvs);
            ctx->CSSetConstantBuffers(0, 1, m_frameCb.GetAddressOf());
            ctx->CSSetConstantBuffers(4, 1, map.cb.GetAddressOf());
        }

        // Pass 7: CSSunDagEmitIndices: Survivors (t13) -> VisibleIndices (u4 = m_visibleTris).
        // Unbind m_indirectArgs.uav (u1) before DispatchIndirect.
        ID3D11UnorderedAccessView* uavsP7[5] = {
            m_workState.uav.Get(), nullptr, nullptr, nullptr, m_visibleTris.uav.Get()
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP7, nullptr);
        ID3D11ShaderResourceView* survSrv = m_candidates.srv.Get();
        ctx->CSSetShaderResources(13, 1, &survSrv);
        ctx->CSSetShader(m_csSunDagEmitIndices.Get(), nullptr, 0);
        ctx->DispatchIndirect(m_indirectArgs.buffer.Get(), 48u);

        // Full CS unbind including t12..t13 so zero SRV/UAV hazards occur on IA/VS bind.
        ID3D11UnorderedAccessView* nullUavs[8] = {};
        ID3D11ShaderResourceView* nullSrvs[14] = {};
        ctx->CSSetUnorderedAccessViews(0, 8, nullUavs, nullptr);
        ctx->CSSetShaderResources(0, 14, nullSrvs);
        ctx->CSSetShader(nullptr, nullptr, 0);
        ++m_dispatchesLastFrame;

        const D3D11_BOX box{64, 0, 0, 72, 1, 1};
        ctx->CopySubresourceRegion(map.counters.Get(), 0, 0, 0, 0, m_indirectArgs.buffer.Get(), 0, &box);
        if (tslot) {
            ctx->CopySubresourceRegion(tslot->counters.Get(), 0, 0, 0, 0, m_indirectArgs.buffer.Get(), 0, &box);
            ctx->End(tslot->t1.Get());
        }

        const std::size_t slice = map.projection.scale.y != 0.0f;
        ctx->ClearDepthStencilView(map.dsv[slice].Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->OMSetRenderTargets(0, nullptr, map.dsv[slice].Get());
        ctx->OMSetDepthStencilState(m_dsStandardLessEqual.Get(), 0);
        ctx->OMSetBlendState(m_bsOpaque.Get(), nullptr, 0xffffffffu);
        const D3D11_VIEWPORT vp{0, 0, float(DistantSun::resolution), float(DistantSun::resolution), 0, 1};
        ctx->RSSetViewports(1, &vp);
        ctx->RSSetState(map.raster.Get());
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->IASetIndexBuffer(m_visibleTris.buffer.Get(), DXGI_FORMAT_R32_UINT, 0);
        ctx->VSSetConstantBuffers(4, 1, map.cb.GetAddressOf());
        ID3D11ShaderResourceView* vsSrvs[14]{};
        vsSrvs[0] = m_instances.srv.Get();
        vsSrvs[2] = m_vertices.srv.Get();
        vsSrvs[5] = m_clusters.srv.Get();
        vsSrvs[6] = m_materials.srv.Get();
        vsSrvs[13] = m_candidates.srv.Get();
        ctx->VSSetShaderResources(0, 14, vsSrvs);

        // Bucket 0: Opaque (PS = nullptr -> 2x HW Z-only rasterization, CULL_NONE preserves single-sided cliffs).
        ctx->VSSetShader(m_vsSunDagDepth.Get(), nullptr, 0);
        ctx->PSSetShader(nullptr, nullptr, 0);
        ctx->DrawIndexedInstancedIndirect(m_indirectArgs.buffer.Get(), 0u);
        ++m_drawCallsLastFrame;

        // Bucket 1: Alpha-tested cutouts (foliage/fences only).
        ID3D11ShaderResourceView* atlas[] = {
            m_diffuseAtlasSrv ? m_diffuseAtlasSrv.Get() : m_fallbackAtlasSrv.Get(),
            m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_fallbackAtlasSrv.Get()
        };
        ctx->VSSetShader(m_vsSunDagAlpha.Get(), nullptr, 0);
        ctx->PSSetShader(m_psSunDagAlpha.Get(), nullptr, 0);
        ctx->PSSetSamplers(0, 1, m_samplerLinearWrap.GetAddressOf());
        ctx->PSSetShaderResources(10, 2, atlas);
        ctx->DrawIndexedInstancedIndirect(m_indirectArgs.buffer.Get(), 20u);
        ++m_drawCallsLastFrame;

        ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
        ctx->VSSetShaderResources(0, 14, nullSrvs);
        ctx->PSSetShaderResources(10, 2, nullSrvs);
        if (tslot) ctx->End(tslot->t2.Get());

        // Mip-1 min/max depth range blocks (identical to default-OFF DistantSun).
        constexpr float side = DistantSun::resolution / 4.0f;
        const D3D11_VIEWPORT blocks{0, 0, 2 * side, side, 0, 1};
        ctx->ClearDepthStencilView(map.rangeDsv[slice].Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->OMSetRenderTargets(0, nullptr, map.rangeDsv[slice].Get());
        ctx->RSSetViewports(1, &blocks);
        ctx->RSSetState(m_rsCullNone.Get());
        ctx->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        ctx->PSSetShader(m_psSunRange.Get(), nullptr, 0);
        ctx->PSSetShaderResources(0, 1, map.mapSrv[slice].GetAddressOf());
        ctx->Draw(3, 0);
        ++m_drawCallsLastFrame;
        ctx->PSSetShaderResources(0, 1, nullSrvs);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        map.drawnWithDag = true;
        map.valid = true;
        ++map.refreshes;
        if (tslot) {
            ctx->End(tslot->t3.Get());
            ctx->End(tslot->disjoint.Get());
            tslot->refreshIndex = map.refreshes;
            tslot->draws = 3u;
            tslot->pending = true;
            map.nextTimingSlot = (map.nextTimingSlot + 1u) % DistantSun::timingRingSize;
        }
    }

    void D3D11NaniteRenderer::DrawDistantSun()
    {
        if (m_distantSun.dagLod && m_config.indexedObjects && EnsureSunDagShaders()) {
            DrawDistantSunDag();
            return;
        }
        // Keep m_distantSun.dagLod intact as the requested cache key so legacy fallback stays cached
        // across stationary frames; track actual execution separately in drawnWithDag.
        m_distantSun.drawnWithDag = false;
        auto* ctx = m_context.Get();
        auto& map = m_distantSun;
        DistantSun::TimingSlot* tslot = nullptr;
        if (m_config.enableTimestamps && map.timingRing[0].disjoint) {
            for (auto& s : map.timingRing)
                ResolveSunTimingSlot(ctx, s, map.latestTimings, false);
            auto& cand = map.timingRing[map.nextTimingSlot];
            if (!cand.pending || ResolveSunTimingSlot(ctx, cand, map.latestTimings, false)) {
                tslot = &cand;
                ctx->Begin(tslot->disjoint.Get());
                ctx->End(tslot->t0.Get());
            }
        }
        const DistantSun::Constants constants{map.projection, map.casters == DistantSun::Casters::All ? 1u : 0u,
                                              DistantSun::solidError, DistantSun::leafError};
        ctx->UpdateSubresource(map.cb.Get(), 0, nullptr, &constants, 0, 0);
        const UINT zero[4]{};
        // Both buffers are scratch until RunCullPhase. The main draw rebuilds
        // its own queues and indirect arguments after the light pass.
        ctx->ClearUnorderedAccessViewUint(m_indirectArgs.uav.Get(), zero);
        ID3D11UnorderedAccessView* writes[] = {m_candidates.uav.Get(), m_indirectArgs.uav.Get()};
        // Keep the normal mask bound for all other exclusions. If the small
        // extra allocation fails, use the original caster set for this map.
        auto* casterCells = m_cellMask.srv.Get();
        if (map.casters == DistantSun::Casters::All || map.casters == DistantSun::Casters::Overlap) {
            std::array<std::uint32_t, kCellMaskWords> cells;
            if (map.casters == DistantSun::Casters::All) cells.fill(UINT32_MAX);
            else ExpandSunCells(cells, m_cellBits.data());
            if (m_sunCasterCells.srv) {
                ctx->UpdateSubresource(m_sunCasterCells.buffer.Get(), 0, nullptr, cells.data(), 0, 0);
                casterCells = m_sunCasterCells.srv.Get();
            } else if (CreateStructuredBuffer(m_sunCasterCells, 4u, kCellMaskWords, cells.data(), false, nullptr)) {
                casterCells = m_sunCasterCells.srv.Get();
            }
        }
        ID3D11ShaderResourceView* cull[] = {
            m_instances.srv.Get(), m_assets.srv.Get(), m_groups.srv.Get(), m_clusters.srv.Get(),
            m_instanceBounds.srv.Get(), m_cellMask.srv.Get(), casterCells
        };
        ctx->CSSetShaderResources(0, 7, cull);
        ctx->CSSetUnorderedAccessViews(0, 2, writes, nullptr);
        ctx->CSSetConstantBuffers(0, 1, m_frameCb.GetAddressOf());
        ctx->CSSetConstantBuffers(4, 1, map.cb.GetAddressOf());
        for (auto* pass : {m_csSunCount.Get(), m_csSunCull.Get()}) { // how much each detail takes, then the finest that fits
            ctx->CSSetShader(pass, nullptr, 0);
            Dispatch2D((m_instanceCount + 63u) / 64u);
        }
        ctx->CSSetShader(m_csSunArgs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);
        ++m_dispatchesLastFrame;
        UnbindCompute();
        if (m_stream.compressedVramPool) {
            m_decodedCache.activePassEpoch = AllocateDecodedCacheEpoch();
            EnsureActiveClustersDecoded(true, false, 0u, false);
        }
        const D3D11_BOX box{16, 0, 0, 24, 1, 1};
        ctx->CopySubresourceRegion(map.counters.Get(), 0, 0, 0, 0, m_indirectArgs.buffer.Get(), 0, &box);
        if (tslot) {
            ctx->CopySubresourceRegion(tslot->counters.Get(), 0, 0, 0, 0, m_indirectArgs.buffer.Get(), 0, &box);
            ctx->End(tslot->t1.Get());
        }

        const std::size_t slice = map.projection.scale.y != 0.0f;
        ctx->ClearDepthStencilView(map.dsv[slice].Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->OMSetRenderTargets(0, nullptr, map.dsv[slice].Get());
        ctx->OMSetDepthStencilState(m_dsStandardLessEqual.Get(), 0);
        ctx->OMSetBlendState(m_bsOpaque.Get(), nullptr, 0xffffffffu);
        const D3D11_VIEWPORT vp{0, 0, float(DistantSun::resolution), float(DistantSun::resolution), 0, 1};
        ctx->RSSetViewports(1, &vp);
        ctx->RSSetState(map.raster.Get());
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(m_vsSun.Get(), nullptr, 0);
        ctx->VSSetConstantBuffers(4, 1, map.cb.GetAddressOf());
        ID3D11ShaderResourceView* draw[] = {
            m_instances.srv.Get(), m_candidates.srv.Get(), m_vertices.srv.Get(), m_clusters.srv.Get(),
            m_triangles.srv.Get(), m_materials.srv.Get()
        };
        ctx->VSSetShaderResources(0, 6, draw);
        ID3D11ShaderResourceView* atlas[] = {
            m_diffuseAtlasSrv ? m_diffuseAtlasSrv.Get() : m_fallbackAtlasSrv.Get(),
            m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_fallbackAtlasSrv.Get()
        };
        ctx->PSSetShader(m_psSun.Get(), nullptr, 0);
        ctx->PSSetSamplers(0, 1, m_samplerLinearWrap.GetAddressOf());
        ctx->PSSetShaderResources(10, 2, atlas);
        ctx->DrawInstancedIndirect(m_indirectArgs.buffer.Get(), 0);
        ++m_drawCallsLastFrame;
        ID3D11ShaderResourceView* clear[6]{};
        ctx->VSSetShaderResources(0, 6, clear);
        ctx->PSSetShaderResources(10, 2, clear);
        if (tslot) ctx->End(tslot->t2.Get());

        // Two squares side by side in the second mip, a quarter of the map across each. Depth 1 passes everything.
        constexpr float side = DistantSun::resolution / 4.0f;
        const D3D11_VIEWPORT blocks{0, 0, 2 * side, side, 0, 1};
        ctx->ClearDepthStencilView(map.rangeDsv[slice].Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->OMSetRenderTargets(0, nullptr, map.rangeDsv[slice].Get());
        ctx->RSSetViewports(1, &blocks);
        ctx->RSSetState(m_rsCullNone.Get());
        ctx->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        ctx->PSSetShader(m_psSunRange.Get(), nullptr, 0);
        ctx->PSSetShaderResources(0, 1, map.mapSrv[slice].GetAddressOf());
        ctx->Draw(3, 0);
        ++m_drawCallsLastFrame;
        ctx->PSSetShaderResources(0, 1, clear);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        map.drawnWithDag = false;
        map.valid = true;
        ++map.refreshes;
        if (tslot) {
            ctx->End(tslot->t3.Get());
            ctx->End(tslot->disjoint.Get());
            tslot->refreshIndex = map.refreshes;
            tslot->draws = 2u;
            tslot->pending = true;
            map.nextTimingSlot = (map.nextTimingSlot + 1u) % DistantSun::timingRingSize;
        }
    }

    bool D3D11NaniteRenderer::ShadeNativeSun(const NativeSunView& view)
    {
        auto& map = m_distantSun;
        if (!map.valid || (map.casters != DistantSun::Casters::All && map.casters != DistantSun::Casters::Parent) ||
            !m_frame.hasDistantSun || !view.target || !view.depth ||
            !m_vsFullscreen || !(view.nativeRange > 0.0f) ||
            (view.ground ? !m_psCoarseGround || !m_bsMultiply : !m_psNativeSun || !m_bsMinRed))
            return false;
        auto* heights = view.ground && m_terrain && m_frame.useAmbientMatrix && m_frame.terrainScaleBias.x > 0.0f
                      ? m_terrain->GrassHeights(m_device.Get()) : nullptr;
        if (view.ground && !heights) return false;
        struct Constants
        {
            XMFLOAT4X4 invViewProj;
            XMFLOAT4 viewport; // origin, inverse size
            XMFLOAT4 eye;      // w = the game's shadow range
            XMFLOAT4 fade;     // strength near the horizon, blend from the previous sun map
            DistantSun::Projection sun;
            XMFLOAT4 landScaleBias, landSun, landSunColor;
            AmbientRows landAmbient;
            std::int32_t loadedOrigin[2];
            std::uint32_t loadedCells[2];
            DistantSun::Projection previous;
        } c{};
        static_assert(sizeof(Constants) == 352);
        XMVECTOR det;
        const auto inverse = XMMatrixInverse(&det, XMLoadFloat4x4(&view.viewProj));
        const float d = XMVectorGetX(det);
        const auto viewport = WholePixelViewport(view.viewport);
        if (!std::isfinite(d) || d == 0.0f || viewport.Width < 1.0f || viewport.Height < 1.0f) return false;
        XMStoreFloat4x4(&c.invViewProj, inverse);
        c.viewport = {viewport.TopLeftX, viewport.TopLeftY, 1.0f / viewport.Width, 1.0f / viewport.Height};
        c.eye = {view.eye.x, view.eye.y, view.eye.z, view.nativeRange};
        // The map's depth axis is the unit sun direction, scaled. Same fade as DistantSunLight.
        const float height = -map.projection.z.z / map.projection.scale.z;
        const float t = std::clamp((height - 0.04f) / 0.06f, 0.0f, 1.0f);
        c.fade = {t * t * (3.0f - 2.0f * t), map.blend, 0.0f, 0.0f};
        if (c.fade.x <= 0.0f) return false;
        c.sun = map.projection;
        c.previous = map.previous;
        if (view.ground) {
            const auto& f = m_frame;
            c.landScaleBias = f.terrainScaleBias;
            c.landSun = {f.sunDir.x, f.sunDir.y, f.sunDir.z, 0.0f};
            c.landSunColor = {f.sunColor.x, f.sunColor.y, f.sunColor.z, 0.0f};
            c.landAmbient = f.ambientMatrix;
            std::memcpy(c.loadedOrigin, view.loadedOrigin, sizeof(c.loadedOrigin));
            std::memcpy(c.loadedCells, view.loadedCells, sizeof(c.loadedCells));
        }
        if (!m_nativeSunCb) {
            const CD3D11_BUFFER_DESC desc(sizeof(c), D3D11_BIND_CONSTANT_BUFFER);
            if (FAILED(m_device->CreateBuffer(&desc, nullptr, &m_nativeSunCb))) return false;
        }
        auto* ctx = m_context.Get();
        ctx->UpdateSubresource(m_nativeSunCb.Get(), 0, nullptr, &c, 0, 0);
        ctx->OMSetRenderTargets(1, &view.target, nullptr);
        ctx->OMSetDepthStencilState(m_dsDisabled.Get(), 0);
        ctx->OMSetBlendState(view.ground ? m_bsMultiply.Get() : m_bsMinRed.Get(), nullptr, 0xFFFFFFFFu);
        ctx->RSSetViewports(1, &viewport);
        ctx->RSSetState(m_rsCullNone.Get());
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        ctx->PSSetShader(view.ground ? m_psCoarseGround.Get() : m_psNativeSun.Get(), nullptr, 0);
        ctx->PSSetConstantBuffers(0, 1, m_nativeSunCb.GetAddressOf());
        ID3D11ShaderResourceView* inputs[] = {map.srv.Get(), view.depth, heights};
        ctx->PSSetShaderResources(7, 3, inputs);
        // The caller's guard leaves samplers alone, and the game does not bind one again that it believes is there.
        ComPtr<ID3D11SamplerState> sampler;
        ctx->PSGetSamplers(0, 1, &sampler);
        ctx->PSSetSamplers(0, 1, m_samplerLinearWrap.GetAddressOf());
        ctx->Draw(3, 0);
        ctx->PSSetSamplers(0, 1, sampler.GetAddressOf());
        ID3D11ShaderResourceView* empty[3]{};
        ctx->PSSetShaderResources(7, 3, empty);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
        return true;
    }

    std::uint32_t D3D11NaniteRenderer::ReadbackDistantSunChunks() const
    {
        if (!DistantSunReady() || !m_distantSun.valid) return 0;
        auto* counters = m_distantSun.counters.Get();
        D3D11_MAPPED_SUBRESOURCE read{};
        if (FAILED(m_context->Map(counters, 0, D3D11_MAP_READ, 0, &read))) return UINT32_MAX;
        const auto* values = static_cast<const std::uint32_t*>(read.pData);
        const auto result = values[1] ? UINT32_MAX : values[0];
        m_context->Unmap(counters, 0);
        return result;
    }

    DistantSun::Timings D3D11NaniteRenderer::ReadbackDistantSunTimings(bool blocking)
    {
        if (!DistantSunReady() || !m_distantSun.valid) return {};
        for (auto& slot : m_distantSun.timingRing) {
            ResolveSunTimingSlot(m_context.Get(), slot, m_distantSun.latestTimings, blocking);
        }
        return m_distantSun.latestTimings;
    }
}
