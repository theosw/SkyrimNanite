// SkyrimNanite Stage 3a-A - headless D3D11 GPU tests for the static shadow cascade batcher.
//
// They run on the software device unless TestDevice.h is told otherwise. Correctness tests check the messages of the
// debug layer when SNAN_TEST_D3D11_DEBUG=1 turns it on. The opt-in CPU submission benchmark never uses that layer.

#include "viewer/ShadowCascadeBatcher.h"
#include "TestDevice.h"

#include <catch2/catch_test_macros.hpp>

#include <d3dcompiler.h>
#include <dxgi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef SNAN_SHADOW_SHADER_DIR
#error "SNAN_SHADOW_SHADER_DIR must point at src/viewer/Shaders"
#endif

using Microsoft::WRL::ComPtr;
using namespace DirectX;
using namespace snan;
using namespace snan::viewer;

namespace
{
    constexpr UINT kAtlasSize = 2048;
    constexpr UINT kQuadSize = 1024;

    // -----------------------------------------------------------------------------------------------
    // Device + debug layer
    // -----------------------------------------------------------------------------------------------
    struct Gpu
    {
        ComPtr<ID3D11Device> device;
        ComPtr<ID3D11DeviceContext> ctx;
        ComPtr<ID3D11InfoQueue> infoQueue;
        bool debugLayer = false;
        std::string adapter;
    };

    struct DebugCounts
    {
        std::uint64_t corruption = 0;
        std::uint64_t errors = 0;
        std::uint64_t warnings = 0;
        std::uint64_t info = 0;
        std::vector<std::string> text;
        std::uint64_t Bad() const { return corruption + errors + warnings; }
    };

    std::uint64_t g_totalDebugBad = 0;
    std::uint64_t g_totalDebugInfo = 0;

    Gpu MakeGpu(bool requestDebug = true)
    {
        Gpu g;
        const UINT flags = test::MakeDevice(g.device, g.ctx, requestDebug ? D3D11_CREATE_DEVICE_DEBUG : 0u);
        g.debugLayer = (flags & D3D11_CREATE_DEVICE_DEBUG) != 0;
        if (g.debugLayer && SUCCEEDED(g.device.As(&g.infoQueue))) {
            g.infoQueue->SetMessageCountLimit(4096);
            g.infoQueue->ClearStoredMessages();
        }
        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        if (SUCCEEDED(g.device.As(&dxgi)) && SUCCEEDED(dxgi->GetAdapter(&adapter))) {
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(adapter->GetDesc(&desc))) {
                char name[128]{};
                std::snprintf(name, sizeof(name), "%ls", desc.Description);
                g.adapter = name;
            }
        }
        std::printf("[gpu] adapter: %s, debug layer: %s\n", g.adapter.c_str(), g.debugLayer ? "ON" : "OFF");
        return g;
    }

    DebugCounts DrainDebug(Gpu& g)
    {
        DebugCounts c;
        if (!g.infoQueue) {
            return c;
        }
        const UINT64 n = g.infoQueue->GetNumStoredMessages();
        for (UINT64 i = 0; i < n; ++i) {
            SIZE_T len = 0;
            if (FAILED(g.infoQueue->GetMessage(i, nullptr, &len)) || len == 0) {
                continue;
            }
            std::vector<std::uint8_t> storage(len);
            auto* msg = reinterpret_cast<D3D11_MESSAGE*>(storage.data());
            if (FAILED(g.infoQueue->GetMessage(i, msg, &len))) {
                continue;
            }
            switch (msg->Severity) {
            case D3D11_MESSAGE_SEVERITY_CORRUPTION: ++c.corruption; break;
            case D3D11_MESSAGE_SEVERITY_ERROR: ++c.errors; break;
            case D3D11_MESSAGE_SEVERITY_WARNING: ++c.warnings; break;
            default: ++c.info; break;
            }
            if (msg->Severity <= D3D11_MESSAGE_SEVERITY_WARNING) {
                c.text.emplace_back(msg->pDescription, msg->DescriptionByteLength > 0 ? msg->DescriptionByteLength - 1 : 0);
            }
        }
        g.infoQueue->ClearStoredMessages();
        g_totalDebugBad += c.Bad();
        g_totalDebugInfo += c.info;
        return c;
    }

    void RequireCleanDebugLayer(Gpu& g, const char* label)
    {
        if (!g.infoQueue) return;
        const DebugCounts c = DrainDebug(g);
        for (const std::string& t : c.text) {
            std::printf("[debug-layer] %s\n", t.c_str());
        }
        std::printf("[%s] debug layer: corruption=%llu errors=%llu warnings=%llu info=%llu (running total bad=%llu)\n", label,
            static_cast<unsigned long long>(c.corruption), static_cast<unsigned long long>(c.errors),
            static_cast<unsigned long long>(c.warnings), static_cast<unsigned long long>(c.info),
            static_cast<unsigned long long>(g_totalDebugBad));
        CHECK(c.Bad() == 0u);
    }

    void InitBatcherOrFail(Gpu& g, ShadowCascadeBatcher& b)
    {
        std::string err;
        const bool ok = b.Initialize(g.device.Get(), g.ctx.Get(), StandaloneShaders(SNAN_SHADOW_SHADER_DIR), &err);
        INFO(err);
        REQUIRE(ok);
        REQUIRE(b.IsInitialized());
    }

    // -----------------------------------------------------------------------------------------------
    // 2048x2048 R32_TYPELESS / D32_FLOAT shadow atlas
    // -----------------------------------------------------------------------------------------------
    struct Atlas
    {
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11Texture2D> staging;
        ComPtr<ID3D11DepthStencilView> dsv;

        void Create(ID3D11Device* dev)
        {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = kAtlasSize;
            td.Height = kAtlasSize;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_R32_TYPELESS;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf())));
            D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
            dd.Format = DXGI_FORMAT_D32_FLOAT;
            dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
            REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(tex.Get(), &dd, dsv.ReleaseAndGetAddressOf())));
            td.Usage = D3D11_USAGE_STAGING;
            td.BindFlags = 0;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, staging.ReleaseAndGetAddressOf())));
        }

        void Clear(ID3D11DeviceContext* ctx) const { ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0); }

        std::vector<float> Read(ID3D11DeviceContext* ctx) const
        {
            ctx->CopyResource(staging.Get(), tex.Get());
            D3D11_MAPPED_SUBRESOURCE m{};
            REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m)));
            std::vector<float> out(static_cast<std::size_t>(kAtlasSize) * kAtlasSize);
            for (UINT y = 0; y < kAtlasSize; ++y) {
                std::memcpy(&out[static_cast<std::size_t>(y) * kAtlasSize], static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch,
                    kAtlasSize * sizeof(float));
            }
            ctx->Unmap(staging.Get(), 0);
            return out;
        }
    };

    float At(const std::vector<float>& d, UINT x, UINT y) { return d[static_cast<std::size_t>(y) * kAtlasSize + x]; }

    D3D11_VIEWPORT QuadrantViewport(std::uint32_t q)
    {
        D3D11_VIEWPORT vp{};
        vp.TopLeftX = static_cast<float>((q & 1u) * kQuadSize);
        vp.TopLeftY = static_cast<float>((q >> 1u) * kQuadSize);
        vp.Width = static_cast<float>(kQuadSize);
        vp.Height = static_cast<float>(kQuadSize);
        vp.MinDepth = 0.0f;
        vp.MaxDepth = 1.0f;
        return vp;
    }

    D3D11_RECT QuadrantRect(std::uint32_t q)
    {
        const LONG x = static_cast<LONG>((q & 1u) * kQuadSize);
        const LONG y = static_cast<LONG>((q >> 1u) * kQuadSize);
        return D3D11_RECT{ x, y, x + static_cast<LONG>(kQuadSize), y + static_cast<LONG>(kQuadSize) };
    }

    std::uint32_t QuadrantOf(UINT x, UINT y) { return (x >= kQuadSize ? 1u : 0u) + (y >= kQuadSize ? 2u : 0u); }

    // -----------------------------------------------------------------------------------------------
    // Geometry
    // -----------------------------------------------------------------------------------------------
    // Tessellated box (-0.5,-0.5,0)..(0.5,0.5,1), n x n quads per face, outward-facing clockwise (LH, D3D default) winding.
    ShadowMeshData MakeBoxMesh(int n, bool doubleSided)
    {
        ShadowMeshData m;
        const XMFLOAT3 center{ 0.0f, 0.0f, 0.5f };
        struct Face
        {
            XMFLOAT3 origin, du, dv;
        };
        const Face faces[6] = {
            { { -0.5f, -0.5f, 1.0f }, { 1, 0, 0 }, { 0, 1, 0 } },   // top
            { { -0.5f, -0.5f, 0.0f }, { 1, 0, 0 }, { 0, 1, 0 } },   // bottom
            { { -0.5f, -0.5f, 0.0f }, { 1, 0, 0 }, { 0, 0, 1 } },   // -y
            { { -0.5f, 0.5f, 0.0f }, { 1, 0, 0 }, { 0, 0, 1 } },    // +y
            { { -0.5f, -0.5f, 0.0f }, { 0, 1, 0 }, { 0, 0, 1 } },   // -x
            { { 0.5f, -0.5f, 0.0f }, { 0, 1, 0 }, { 0, 0, 1 } },    // +x
        };
        for (const Face& f : faces) {
            const auto base = static_cast<std::uint32_t>(m.vertices.size());
            for (int j = 0; j <= n; ++j) {
                for (int i = 0; i <= n; ++i) {
                    const float u = static_cast<float>(i) / static_cast<float>(n);
                    const float v = static_cast<float>(j) / static_cast<float>(n);
                    ShadowVertex vert{};
                    vert.x = f.origin.x + f.du.x * u + f.dv.x * v;
                    vert.y = f.origin.y + f.du.y * u + f.dv.y * v;
                    vert.z = f.origin.z + f.du.z * u + f.dv.z * v;
                    vert.u = u;
                    vert.v = v;
                    m.vertices.push_back(vert);
                }
            }
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const std::uint32_t a = base + static_cast<std::uint32_t>(j * (n + 1) + i);
                    const std::uint32_t b = a + 1u;
                    const std::uint32_t c = a + static_cast<std::uint32_t>(n + 1);
                    const std::uint32_t d = c + 1u;
                    for (std::array<std::uint32_t, 3> t : { std::array<std::uint32_t, 3>{ a, b, d }, std::array<std::uint32_t, 3>{ a, d, c } }) {
                        const XMVECTOR p0 = XMVectorSet(m.vertices[t[0]].x, m.vertices[t[0]].y, m.vertices[t[0]].z, 0.0f);
                        const XMVECTOR p1 = XMVectorSet(m.vertices[t[1]].x, m.vertices[t[1]].y, m.vertices[t[1]].z, 0.0f);
                        const XMVECTOR p2 = XMVectorSet(m.vertices[t[2]].x, m.vertices[t[2]].y, m.vertices[t[2]].z, 0.0f);
                        const XMVECTOR nrm = XMVector3Cross(XMVectorSubtract(p1, p0), XMVectorSubtract(p2, p0));
                        const XMVECTOR out = XMVectorSubtract(XMVectorScale(XMVectorAdd(XMVectorAdd(p0, p1), p2), 1.0f / 3.0f), XMLoadFloat3(&center));
                        if (XMVectorGetX(XMVector3Dot(nrm, out)) < 0.0f) {
                            std::swap(t[1], t[2]);   // LH + clockwise-front: cross(b-a, c-a) must point outward
                        }
                        m.indices.insert(m.indices.end(), t.begin(), t.end());
                    }
                }
            }
        }
        m.localSphere = { 0.0f, 0.0f, 0.5f, std::sqrt(0.75f) };
        m.isDoubleSided = doubleSided;
        return m;
    }

    // Unit quad (0,0,0)..(1,1,0), uv = xy.
    ShadowMeshData MakeQuadMesh()
    {
        ShadowMeshData m;
        m.vertices = { { 0, 0, 0, 0, 0 }, { 1, 0, 0, 1, 0 }, { 0, 1, 0, 0, 1 }, { 1, 1, 0, 1, 1 } };
        m.indices = { 0, 1, 3, 0, 3, 2 };
        m.localSphere = { 0.5f, 0.5f, 0.0f, std::sqrt(0.5f) };
        return m;
    }

    struct Xform
    {
        double tx = 0, ty = 0, tz = 0;
        float yaw = 0;
        float sx = 1, sy = 1, sz = 1;
    };

    ShadowInstanceData MakeInstance(std::uint32_t meshIndex, const ShadowMeshData& mesh, const Xform& x, std::uint32_t flags = kShadowFlagNone)
    {
        ShadowInstanceData inst;
        inst.meshIndex = meshIndex;
        const float c = std::cos(x.yaw);
        const float s = std::sin(x.yaw);
        inst.worldRow0 = { c * x.sx, -s * x.sy, 0.0f, static_cast<float>(x.tx) };
        inst.worldRow1 = { s * x.sx, c * x.sy, 0.0f, static_cast<float>(x.ty) };
        inst.worldRow2 = { 0.0f, 0.0f, x.sz, static_cast<float>(x.tz) };
        const auto& ls = mesh.localSphere;
        inst.worldSphere = { inst.worldRow0[0] * ls[0] + inst.worldRow0[1] * ls[1] + inst.worldRow0[2] * ls[2] + inst.worldRow0[3],
            inst.worldRow1[0] * ls[0] + inst.worldRow1[1] * ls[1] + inst.worldRow1[2] * ls[2] + inst.worldRow1[3],
            inst.worldRow2[0] * ls[0] + inst.worldRow2[1] * ls[1] + inst.worldRow2[2] * ls[2] + inst.worldRow2[3],
            ls[3] * std::max({ x.sx, x.sy, x.sz }) };
        inst.flags = flags;
        return inst;
    }

    // -----------------------------------------------------------------------------------------------
    // Directional cascade setup (orthographic, camera-relative)
    // -----------------------------------------------------------------------------------------------
    struct CascadeSetup
    {
        XMFLOAT4X4 viewProjRel{};
        XMFLOAT3 posAdjust{};
        XMFLOAT4 planes[6]{};   // left, right, bottom, top, near, far
    };

    CascadeSetup MakeCascade(const std::array<double, 3>& center, XMFLOAT3 lightDir, float width, float eyeDistance, float zNear, float zFar,
        const std::array<double, 3>& posAdjust, XMFLOAT3 up = { 0.0f, 1.0f, 0.0f })
    {
        CascadeSetup cs;
        cs.posAdjust = { static_cast<float>(posAdjust[0]), static_cast<float>(posAdjust[1]), static_cast<float>(posAdjust[2]) };
        const XMVECTOR dir = XMVector3Normalize(XMLoadFloat3(&lightDir));
        const XMFLOAT3 centerRel{ static_cast<float>(center[0] - posAdjust[0]), static_cast<float>(center[1] - posAdjust[1]),
            static_cast<float>(center[2] - posAdjust[2]) };
        const XMVECTOR target = XMLoadFloat3(&centerRel);
        const XMVECTOR eye = XMVectorSubtract(target, XMVectorScale(dir, eyeDistance));
        const XMMATRIX view = XMMatrixLookAtLH(eye, target, XMLoadFloat3(&up));
        const XMMATRIX proj = XMMatrixOrthographicLH(width, width, zNear, zFar);
        XMStoreFloat4x4(&cs.viewProjRel, XMMatrixMultiply(view, proj));

        // World-space planes (double precision): clip_j = sum_i (p_i - P_i) * M[i][j] + M[3][j].
        const XMFLOAT4X4& M = cs.viewProjRel;
        auto col = [&](int j, double out[4]) {
            for (int i = 0; i < 3; ++i) {
                out[i] = M.m[i][j];
            }
            out[3] = static_cast<double>(M.m[3][j]) - (posAdjust[0] * M.m[0][j] + posAdjust[1] * M.m[1][j] + posAdjust[2] * M.m[2][j]);
        };
        double c0[4], c1[4], c2[4], c3[4];
        col(0, c0);
        col(1, c1);
        col(2, c2);
        col(3, c3);
        double p[6][4];
        for (int k = 0; k < 4; ++k) {
            p[0][k] = c3[k] + c0[k];
            p[1][k] = c3[k] - c0[k];
            p[2][k] = c3[k] + c1[k];
            p[3][k] = c3[k] - c1[k];
            p[4][k] = c2[k];
            p[5][k] = c3[k] - c2[k];
        }
        for (int i = 0; i < 6; ++i) {
            const double len = std::sqrt(p[i][0] * p[i][0] + p[i][1] * p[i][1] + p[i][2] * p[i][2]);
            cs.planes[i] = { static_cast<float>(p[i][0] / len), static_cast<float>(p[i][1] / len), static_cast<float>(p[i][2] / len),
                static_cast<float>(p[i][3] / len) };
        }
        return cs;
    }

    ShadowCascadeDesc MakeDesc(const CascadeSetup& cs, std::uint32_t cascadeIndex, std::uint32_t quadrant, ID3D11DepthStencilView* dsv,
        ID3D11RasterizerState* liveRS = nullptr, bool clamped = true)
    {
        ShadowCascadeDesc d;
        d.cascadeIndex = cascadeIndex;
        d.viewProjRel = cs.viewProjRel;
        d.posAdjust = cs.posAdjust;
        for (int i = 0; i < 6; ++i) {
            d.clipPlanes[i] = cs.planes[i];
        }
        d.hasClipPlanes = true;
        d.viewport = QuadrantViewport(quadrant);
        d.scissorRect = QuadrantRect(quadrant);
        d.shadowDSV = dsv;
        d.liveCascadeRS = liveRS;
        d.clampedPancake = clamped;
        return d;
    }

    // -----------------------------------------------------------------------------------------------
    // Reference renderer: one DrawIndexed per instance, identical transform math.
    // -----------------------------------------------------------------------------------------------
    const char* kReferenceHlsl = R"(
cbuffer RefCascade : register(b0)
{
    row_major float4x4 VP;
    float3 PosAdjust;
    uint   Clamped;
};
cbuffer RefInstance : register(b1)
{
    float4 Row0;
    float4 Row1;
    float4 Row2;
};
float4 VSRef(float3 pos : POSITION) : SV_Position
{
    const float3 rel = float3(dot(pos, Row0.xyz) + (Row0.w - PosAdjust.x),
                              dot(pos, Row1.xyz) + (Row1.w - PosAdjust.y),
                              dot(pos, Row2.xyz) + (Row2.w - PosAdjust.z));
    float4 clip = mul(float4(rel, 1.0f), VP);
    if (Clamped != 0)
    {
        clip.z = max(clip.z, 0.0f);
    }
    return clip;
}
)";

    struct ReferenceRenderer
    {
        ComPtr<ID3D11VertexShader> vs;
        ComPtr<ID3D11InputLayout> layout;
        ComPtr<ID3D11Buffer> cascadeCB;
        ComPtr<ID3D11Buffer> instanceCB;
        ComPtr<ID3D11DepthStencilState> dss;
        std::vector<ComPtr<ID3D11Buffer>> vbs;
        std::vector<ComPtr<ID3D11Buffer>> ibs;
        std::vector<UINT> indexCounts;
        std::uint64_t drawCalls = 0;

        void Init(ID3D11Device* dev, const std::vector<ShadowMeshData>& meshes)
        {
            ComPtr<ID3DBlob> blob;
            ComPtr<ID3DBlob> errors;
            const HRESULT hr = D3DCompile(kReferenceHlsl, std::strlen(kReferenceHlsl), "RefShadow", nullptr, nullptr, "VSRef", "vs_5_0",
                D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, blob.GetAddressOf(), errors.GetAddressOf());
            INFO((errors ? std::string(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize()) : std::string()));
            REQUIRE(SUCCEEDED(hr));
            REQUIRE(SUCCEEDED(dev->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, vs.GetAddressOf())));
            const D3D11_INPUT_ELEMENT_DESC ie{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 };
            REQUIRE(SUCCEEDED(dev->CreateInputLayout(&ie, 1, blob->GetBufferPointer(), blob->GetBufferSize(), layout.GetAddressOf())));
            D3D11_BUFFER_DESC bd{};
            bd.Usage = D3D11_USAGE_DYNAMIC;
            bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            bd.ByteWidth = 96;
            REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, nullptr, cascadeCB.GetAddressOf())));
            bd.ByteWidth = 48;
            REQUIRE(SUCCEEDED(dev->CreateBuffer(&bd, nullptr, instanceCB.GetAddressOf())));
            D3D11_DEPTH_STENCIL_DESC dd{};
            dd.DepthEnable = TRUE;
            dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
            dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
            REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&dd, dss.GetAddressOf())));
            for (const ShadowMeshData& m : meshes) {
                D3D11_BUFFER_DESC vb{};
                vb.Usage = D3D11_USAGE_IMMUTABLE;
                vb.BindFlags = D3D11_BIND_VERTEX_BUFFER;
                vb.ByteWidth = static_cast<UINT>(m.vertices.size() * sizeof(ShadowVertex));
                D3D11_SUBRESOURCE_DATA init{ m.vertices.data(), 0, 0 };
                ComPtr<ID3D11Buffer> v;
                REQUIRE(SUCCEEDED(dev->CreateBuffer(&vb, &init, v.GetAddressOf())));
                vb.BindFlags = D3D11_BIND_INDEX_BUFFER;
                vb.ByteWidth = static_cast<UINT>(m.indices.size() * sizeof(std::uint32_t));
                init.pSysMem = m.indices.data();
                ComPtr<ID3D11Buffer> i;
                REQUIRE(SUCCEEDED(dev->CreateBuffer(&vb, &init, i.GetAddressOf())));
                vbs.push_back(v);
                ibs.push_back(i);
                indexCounts.push_back(static_cast<UINT>(m.indices.size()));
            }
        }

        // rsBack / rsNone must replicate the batcher's cloned states (ScissorEnable = TRUE).
        // Keep Catch2 reporting outside the measured per-draw loop.
        [[nodiscard]] bool RenderCascade(ID3D11DeviceContext* ctx, const ShadowCascadeDesc& d, const std::vector<ShadowMeshData>& meshes,
            const std::vector<ShadowInstanceData>& instances, ID3D11RasterizerState* rsBack, ID3D11RasterizerState* rsNone)
        {
            D3D11_MAPPED_SUBRESOURCE m{};
            if (FAILED(ctx->Map(cascadeCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
                return false;
            }
            std::uint8_t cb[96]{};
            std::memcpy(cb, &d.viewProjRel, 64);
            std::memcpy(cb + 64, &d.posAdjust, 12);
            const std::uint32_t clamped = d.clampedPancake ? 1u : 0u;
            std::memcpy(cb + 76, &clamped, 4);
            std::memcpy(m.pData, cb, sizeof(cb));
            ctx->Unmap(cascadeCB.Get(), 0);

            ctx->IASetInputLayout(layout.Get());
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx->VSSetShader(vs.Get(), nullptr, 0);
            ID3D11Buffer* cbs[2] = { cascadeCB.Get(), instanceCB.Get() };
            ctx->VSSetConstantBuffers(0, 2, cbs);
            ctx->PSSetShader(nullptr, nullptr, 0);
            ctx->RSSetViewports(1, &d.viewport);
            ctx->RSSetScissorRects(1, &d.scissorRect);
            ctx->OMSetDepthStencilState(dss.Get(), 0);
            ctx->OMSetRenderTargets(0, nullptr, d.shadowDSV);
            for (const ShadowInstanceData& inst : instances) {
                if (inst.flags & kShadowFlagHidden) {
                    continue;
                }
                const ShadowMeshData& mesh = meshes[inst.meshIndex];
                const bool doubleSided = mesh.isDoubleSided || (inst.flags & kShadowFlagDoubleSided);
                ctx->RSSetState(doubleSided ? rsNone : rsBack);
                if (FAILED(ctx->Map(instanceCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
                    ctx->OMSetRenderTargets(0, nullptr, nullptr);
                    return false;
                }
                float rows[12];
                std::memcpy(rows, inst.worldRow0.data(), 16);
                std::memcpy(rows + 4, inst.worldRow1.data(), 16);
                std::memcpy(rows + 8, inst.worldRow2.data(), 16);
                std::memcpy(m.pData, rows, sizeof(rows));
                ctx->Unmap(instanceCB.Get(), 0);
                const UINT stride = sizeof(ShadowVertex);
                const UINT offset = 0;
                ctx->IASetVertexBuffers(0, 1, vbs[inst.meshIndex].GetAddressOf(), &stride, &offset);
                ctx->IASetIndexBuffer(ibs[inst.meshIndex].Get(), DXGI_FORMAT_R32_UINT, 0);
                ctx->DrawIndexed(indexCounts[inst.meshIndex], 0, 0);
                ++drawCalls;
            }
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            return true;
        }
    };

    struct GpuTimer
    {
        ComPtr<ID3D11Query> disjoint, begin, end;
        void Init(ID3D11Device* dev)
        {
            D3D11_QUERY_DESC qd{ D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
            REQUIRE(SUCCEEDED(dev->CreateQuery(&qd, disjoint.GetAddressOf())));
            qd.Query = D3D11_QUERY_TIMESTAMP;
            REQUIRE(SUCCEEDED(dev->CreateQuery(&qd, begin.GetAddressOf())));
            REQUIRE(SUCCEEDED(dev->CreateQuery(&qd, end.GetAddressOf())));
        }
        void Begin(ID3D11DeviceContext* ctx)
        {
            ctx->Begin(disjoint.Get());
            ctx->End(begin.Get());
        }
        double EndMs(ID3D11DeviceContext* ctx)
        {
            ctx->End(end.Get());
            ctx->End(disjoint.Get());
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            UINT64 t0 = 0, t1 = 0;
            while (ctx->GetData(disjoint.Get(), &dj, sizeof(dj), 0) == S_FALSE) {
                std::this_thread::yield();
            }
            while (ctx->GetData(begin.Get(), &t0, sizeof(t0), 0) == S_FALSE) {
                std::this_thread::yield();
            }
            while (ctx->GetData(end.Get(), &t1, sizeof(t1), 0) == S_FALSE) {
                std::this_thread::yield();
            }
            return dj.Disjoint || dj.Frequency == 0 ? 0.0 : static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(dj.Frequency);
        }
    };

    D3D11_RASTERIZER_DESC ClonedRasterizerDesc(const D3D11_RASTERIZER_DESC& live, D3D11_CULL_MODE cull)
    {
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = cull;
        rd.FrontCounterClockwise = live.FrontCounterClockwise;
        rd.DepthBias = live.DepthBias;
        rd.DepthBiasClamp = live.DepthBiasClamp;
        rd.SlopeScaledDepthBias = live.SlopeScaledDepthBias;
        rd.DepthClipEnable = live.DepthClipEnable;
        rd.ScissorEnable = TRUE;
        return rd;
    }

    ComPtr<ID3D11RasterizerState> MakeLiveRS(ID3D11Device* dev, INT depthBias, float slope, float clampValue, BOOL depthClip, BOOL scissor)
    {
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_FRONT;   // deliberately "wrong": the batcher must only clone bias / clip / winding
        rd.DepthBias = depthBias;
        rd.SlopeScaledDepthBias = slope;
        rd.DepthBiasClamp = clampValue;
        rd.DepthClipEnable = depthClip;
        rd.ScissorEnable = scissor;
        ComPtr<ID3D11RasterizerState> rs;
        REQUIRE(SUCCEEDED(dev->CreateRasterizerState(&rd, rs.GetAddressOf())));
        return rs;
    }

    // Pixel center of a world point projected through a cascade into its quadrant.
    bool ProjectToPixel(const CascadeSetup& cs, std::uint32_t quadrant, const std::array<double, 3>& world, int& px, int& py, float& depth)
    {
        const XMFLOAT3 rel{ static_cast<float>(world[0] - cs.posAdjust.x), static_cast<float>(world[1] - cs.posAdjust.y),
            static_cast<float>(world[2] - cs.posAdjust.z) };
        const XMVECTOR clip = XMVector4Transform(XMVectorSet(rel.x, rel.y, rel.z, 1.0f), XMLoadFloat4x4(&cs.viewProjRel));
        const float w = XMVectorGetW(clip);
        const float nx = XMVectorGetX(clip) / w;
        const float ny = XMVectorGetY(clip) / w;
        depth = XMVectorGetZ(clip) / w;
        const D3D11_VIEWPORT vp = QuadrantViewport(quadrant);
        px = static_cast<int>(std::floor(vp.TopLeftX + (nx * 0.5f + 0.5f) * vp.Width));
        py = static_cast<int>(std::floor(vp.TopLeftY + (0.5f - ny * 0.5f) * vp.Height));
        return px >= static_cast<int>(vp.TopLeftX) && px < static_cast<int>(vp.TopLeftX + vp.Width) && py >= static_cast<int>(vp.TopLeftY) &&
            py < static_cast<int>(vp.TopLeftY + vp.Height);
    }
}

// =================================================================================================
// 0. Debug-layer canary: proves the info queue really captures hazards, so "0 messages" below is meaningful
// =================================================================================================
TEST_CASE("Stage3a: debug layer canary captures a deliberate SRV/UAV hazard", "[stage3a][gpu][shadow][canary]")
{
    Gpu g = MakeGpu();
    if (!g.infoQueue) SKIP("The debug layer is off, so this suite checks no D3D11 messages. Set SNAN_TEST_D3D11_DEBUG=1.");
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = 64;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 4;
    ComPtr<ID3D11Buffer> buf;
    REQUIRE(SUCCEEDED(g.device->CreateBuffer(&bd, nullptr, buf.GetAddressOf())));
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    REQUIRE(SUCCEEDED(g.device->CreateShaderResourceView(buf.Get(), nullptr, srv.GetAddressOf())));
    REQUIRE(SUCCEEDED(g.device->CreateUnorderedAccessView(buf.Get(), nullptr, uav.GetAddressOf())));
    g.ctx->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
    g.ctx->CSSetShaderResources(0, 1, srv.GetAddressOf());   // hazard: still bound as a CS UAV
    ID3D11UnorderedAccessView* nullUav = nullptr;
    g.ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
    const UINT64 stored = g.infoQueue->GetNumStoredMessages();
    std::printf("[canary] deliberate hazard produced %llu stored debug-layer message(s)\n", static_cast<unsigned long long>(stored));
    CHECK(stored >= 1u);
    g.infoQueue->ClearStoredMessages();   // not counted in the suite totals
}

// =================================================================================================
// 1. 3-cascade 2x2 atlas parity: 2,048 instances, reference DrawIndexed vs <= 6 indirect draws
// =================================================================================================
TEST_CASE("Stage3a: 3-cascade 2x2 atlas depth parity, 2048 instances -> <= 6 indirect draws", "[stage3a][gpu][shadow]")
{
    Gpu g = MakeGpu();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);

    std::vector<ShadowMeshData> meshes;
    meshes.push_back(MakeBoxMesh(1, false));   // 12 tris, 1 chunk
    meshes.push_back(MakeBoxMesh(5, false));   // 300 tris, 5 chunks (last chunk 44 tris: degenerate tail)
    meshes.push_back(MakeBoxMesh(2, true));    // 48 tris, double-sided mesh flag

    const std::array<double, 3> origin{ 120000.0, -80000.0, 2000.0 };   // large Skyrim-like world coordinates
    std::vector<ShadowInstanceData> instances;
    std::mt19937 rng(1234u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int j = 0; j < 32; ++j) {
        for (int i = 0; i < 64; ++i) {
            const int k = j * 64 + i;
            Xform x;
            x.tx = origin[0] + i * 90.0 + u01(rng) * 20.0;
            x.ty = origin[1] + j * 90.0 + u01(rng) * 20.0;
            x.tz = origin[2] + u01(rng) * 40.0;
            x.yaw = u01(rng) * 6.2831853f;
            x.sx = 20.0f + 40.0f * u01(rng);
            x.sy = 20.0f + 40.0f * u01(rng);
            x.sz = 30.0f + 370.0f * u01(rng);
            std::uint32_t mesh = (k % 3 == 0) ? 1u : 0u;
            std::uint32_t flags = kShadowFlagNone;
            if (k % 16 == 5) {
                mesh = 2u;                       // double-sided via mesh flag
            } else if (k % 16 == 11) {
                flags = kShadowFlagDoubleSided;  // double-sided via instance flag
            }
            instances.push_back(MakeInstance(mesh, meshes[mesh], x, flags));
        }
    }
    REQUIRE(instances.size() == 2048u);

    std::string err;
    REQUIRE(batcher.UploadScene(meshes, instances, &err));
    REQUIRE(batcher.HasScene());
    CHECK(batcher.InstanceCount() == 2048u);
    CHECK(batcher.MeshCount() == 3u);
    CHECK(batcher.BucketInstanceCount(2) == 0u);
    CHECK(batcher.BucketInstanceCount(1) == 256u);
    std::printf("[parity] buckets: opaque=%u (%u chunks) doubleSided=%u (%u chunks) alpha=%u, GPU bytes=%llu\n", batcher.BucketInstanceCount(0),
        batcher.BucketChunkCapacity(0), batcher.BucketInstanceCount(1), batcher.BucketChunkCapacity(1), batcher.BucketInstanceCount(2),
        static_cast<unsigned long long>(batcher.GpuBytes()));

    const std::array<double, 3> sceneCenter{ origin[0] + 2880.0, origin[1] + 1440.0, origin[2] };
    const std::array<double, 3> posAdjust{ origin[0] + 2100.0, origin[1] + 1300.0, origin[2] + 150.0 };   // "camera"
    const XMFLOAT3 lightDir{ 0.35f, 0.2f, -1.0f };
    const std::array<CascadeSetup, 3> cascades = {
        MakeCascade({ posAdjust[0], posAdjust[1], origin[2] }, lightDir, 1400.0f, 4000.0f, 1.0f, 8000.0f, posAdjust),
        MakeCascade({ posAdjust[0] + 300.0, posAdjust[1], origin[2] }, lightDir, 3600.0f, 4000.0f, 1.0f, 8000.0f, posAdjust),
        MakeCascade(sceneCenter, lightDir, 7200.0f, 4000.0f, 1.0f, 8000.0f, posAdjust),
    };

    ComPtr<ID3D11RasterizerState> liveRS = MakeLiveRS(g.device.Get(), 40, 1.5f, 0.01f, TRUE, FALSE);
    D3D11_RASTERIZER_DESC liveDesc{};
    liveRS->GetDesc(&liveDesc);
    ComPtr<ID3D11RasterizerState> refBack, refNone;
    D3D11_RASTERIZER_DESC rd = ClonedRasterizerDesc(liveDesc, D3D11_CULL_BACK);
    REQUIRE(SUCCEEDED(g.device->CreateRasterizerState(&rd, refBack.GetAddressOf())));
    rd = ClonedRasterizerDesc(liveDesc, D3D11_CULL_NONE);
    REQUIRE(SUCCEEDED(g.device->CreateRasterizerState(&rd, refNone.GetAddressOf())));

    Atlas refAtlas, batchAtlas;
    refAtlas.Create(g.device.Get());
    batchAtlas.Create(g.device.Get());

    // ---- reference: one DrawIndexed per instance per cascade ----
    ReferenceRenderer ref;
    ref.Init(g.device.Get(), meshes);
    GpuTimer timer;
    timer.Init(g.device.Get());
    refAtlas.Clear(g.ctx.Get());
    std::array<double, 3> refMs{};
    for (std::uint32_t c = 0; c < 3; ++c) {
        const ShadowCascadeDesc d = MakeDesc(cascades[c], c, c, refAtlas.dsv.Get(), liveRS.Get());
        timer.Begin(g.ctx.Get());
        REQUIRE(ref.RenderCascade(g.ctx.Get(), d, meshes, instances, refBack.Get(), refNone.Get()));
        refMs[c] = timer.EndMs(g.ctx.Get());
    }

    // ---- batcher: warm up, then measure ----
    std::array<ShadowCascadeStats, 3> stats{};
    std::array<double, 3> batchMsSum{};
    constexpr int kIterations = 32;
    for (int it = 0; it < kIterations + 4; ++it) {
        batchAtlas.Clear(g.ctx.Get());
        for (std::uint32_t c = 0; c < 3; ++c) {
            const ShadowCascadeDesc d = MakeDesc(cascades[c], c, c, batchAtlas.dsv.Get(), liveRS.Get());
            REQUIRE(batcher.RenderCascade(d, &stats[c]));
            REQUIRE(stats[c].valid);
            if (it >= 4) {
                batchMsSum[c] += stats[c].gpuMs;
            }
        }
    }

    std::uint32_t totalIndirectDraws = 0;
    for (std::uint32_t c = 0; c < 3; ++c) {
        const ShadowCascadeStats& s = stats[c];
        totalIndirectDraws += s.indirectDraws;
        std::printf("[parity] cascade %u: visible opaque=%u ds=%u alpha=%u | chunks opaque=%u ds=%u alpha=%u | draws=%u overflow=%u | "
                    "batched GPU %.4f ms (avg of %d) vs reference %llu-DrawIndexed GPU %.4f ms\n",
            c, s.visibleOpaqueInstances, s.visibleDoubleSidedInstances, s.visibleAlphaTestInstances, s.opaqueChunks, s.doubleSidedChunks,
            s.alphaTestChunks, s.indirectDraws, s.overflowFlags, batchMsSum[c] / kIterations, kIterations,
            static_cast<unsigned long long>(instances.size()), refMs[c]);
        CHECK(s.totalInstances == 2048u);
        CHECK(s.overflowFlags == 0u);
        CHECK(s.indirectDraws <= 2u);
        CHECK(s.visibleOpaqueInstances + s.visibleDoubleSidedInstances > 0u);
        CHECK(batcher.LatestCascadeGpuMs(c) > 0.0);
    }
    // Culling must actually reject instances in the narrow cascades.
    CHECK(stats[0].visibleOpaqueInstances + stats[0].visibleDoubleSidedInstances < 2048u);
    CHECK(stats[2].visibleOpaqueInstances + stats[2].visibleDoubleSidedInstances == 2048u);
    std::printf("[parity] draw-call collapse: %llu reference DrawIndexed -> %u DrawInstancedIndirect (3 cascades)\n",
        static_cast<unsigned long long>(ref.drawCalls), totalIndirectDraws);
    CHECK(ref.drawCalls == 3u * 2048u);
    CHECK(totalIndirectDraws <= 6u);

    // ---- depth parity ----
    const std::vector<float> a = refAtlas.Read(g.ctx.Get());
    const std::vector<float> b = batchAtlas.Read(g.ctx.Get());
    std::array<double, 4> maxDiff{};
    std::array<std::uint64_t, 4> coverageMismatch{};
    std::array<std::uint64_t, 4> covered{};
    for (UINT y = 0; y < kAtlasSize; ++y) {
        for (UINT x = 0; x < kAtlasSize; ++x) {
            const std::uint32_t q = QuadrantOf(x, y);
            const float ra = At(a, x, y);
            const float rb = At(b, x, y);
            maxDiff[q] = std::max(maxDiff[q], static_cast<double>(std::fabs(ra - rb)));
            if ((ra < 1.0f) != (rb < 1.0f)) {
                ++coverageMismatch[q];
            }
            if (rb < 1.0f) {
                ++covered[q];
            }
        }
    }
    for (std::uint32_t q = 0; q < 4; ++q) {
        std::printf("[parity] quadrant %u: covered=%llu px, max |ref - batched| = %.3g, coverage mismatches = %llu\n", q,
            static_cast<unsigned long long>(covered[q]), maxDiff[q], static_cast<unsigned long long>(coverageMismatch[q]));
        CHECK(maxDiff[q] < 1e-5);
        CHECK(coverageMismatch[q] == 0u);
    }
    for (std::uint32_t q = 0; q < 3; ++q) {
        CHECK(covered[q] > 50000u);
    }
    CHECK(covered[3] == 0u);

    batcher.Shutdown();
    RequireCleanDebugLayer(g, "parity");
}

// =================================================================================================
// 2. Zero quadrant bleed (ScissorEnable forced + scissor rect)
// =================================================================================================
TEST_CASE("Stage3a: huge casters never bleed outside their atlas quadrant", "[stage3a][gpu][shadow]")
{
    Gpu g = MakeGpu();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);

    std::vector<ShadowMeshData> meshes{ MakeBoxMesh(3, false) };
    const std::array<double, 3> c{ 50000.0, 50000.0, 0.0 };
    Xform x;
    x.tx = c[0];
    x.ty = c[1];
    x.tz = c[2];
    x.sx = 200000.0f;   // far larger than any cascade footprint, crossing every quadrant edge
    x.sy = 200000.0f;
    x.sz = 100.0f;
    std::vector<ShadowInstanceData> instances{ MakeInstance(0, meshes[0], x) };
    std::string err;
    REQUIRE(batcher.UploadScene(meshes, instances, &err));

    // Live Skyrim-like state: depth clip OFF (pancaking) and the game's own ScissorEnable = FALSE -> must be forced on.
    ComPtr<ID3D11RasterizerState> liveRS = MakeLiveRS(g.device.Get(), 0, 0.0f, 0.0f, FALSE, FALSE);
    Atlas atlas;
    atlas.Create(g.device.Get());

    struct Variant
    {
        const char* name;
        bool oversizedViewport;
        bool emptyScissor;
    };
    const Variant variants[] = {
        { "exact viewport + explicit scissor", false, false },
        { "exact viewport + derived scissor", false, true },
        { "oversized viewport + quadrant scissor", true, false },
    };
    std::uint64_t totalLeaks = 0;
    for (const Variant& v : variants) {
        for (std::uint32_t q = 0; q < 3; ++q) {
            const CascadeSetup cs = MakeCascade(c, { 0.2f, -0.1f, -1.0f }, 3000.0f + 1000.0f * static_cast<float>(q), 5000.0f, 1.0f, 10000.0f,
                { c[0] + 10.0, c[1] - 20.0, c[2] + 5.0 });
            ShadowCascadeDesc d = MakeDesc(cs, q, q, atlas.dsv.Get(), liveRS.Get());
            if (v.oversizedViewport) {
                d.viewport.TopLeftX -= 256.0f;
                d.viewport.TopLeftY -= 256.0f;
                d.viewport.Width += 512.0f;
                d.viewport.Height += 512.0f;
            }
            if (v.emptyScissor) {
                d.scissorRect = {};
            }
            atlas.Clear(g.ctx.Get());
            ShadowCascadeStats st{};
            REQUIRE(batcher.RenderCascade(d, &st));
            REQUIRE(st.indirectDraws == 1u);
            const std::vector<float> depth = atlas.Read(g.ctx.Get());
            std::uint64_t leaks = 0;
            std::uint64_t inside = 0;
            for (UINT y = 0; y < kAtlasSize; ++y) {
                for (UINT xx = 0; xx < kAtlasSize; ++xx) {
                    const bool written = At(depth, xx, y) != 1.0f;
                    if (QuadrantOf(xx, y) == q) {
                        inside += written ? 1u : 0u;
                    } else if (written) {
                        ++leaks;
                    }
                }
            }
            std::printf("[bleed] %-38s quadrant %u: written inside=%llu / %u, leaked outside=%llu\n", v.name, q,
                static_cast<unsigned long long>(inside), kQuadSize * kQuadSize, static_cast<unsigned long long>(leaks));
            CHECK(inside == static_cast<std::uint64_t>(kQuadSize) * kQuadSize);   // caster fills its whole quadrant
            CHECK(leaks == 0u);
            totalLeaks += leaks;
        }
    }
    std::printf("[bleed] total leaked pixels: %llu\n", static_cast<unsigned long long>(totalLeaks));

    batcher.Shutdown();
    RequireCleanDebugLayer(g, "bleed");
}

// =================================================================================================
// 3. Pancake clamp (kShadowMapClamped)
// =================================================================================================
TEST_CASE("Stage3a: pancake clamp flattens casters behind the shadow near plane onto depth 0", "[stage3a][gpu][shadow]")
{
    Gpu g = MakeGpu();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);

    // Light straight down. Eye at z = 1000 (eyeDistance 1000 above ground z = 0), near = 100 -> view z < 100 is
    // "behind" the near plane. Caster A floats between the eye and the light (view z in [-300, -100] < 0).
    // Caster B is a normal caster (view z ~ 900) used as a sanity control.
    std::vector<ShadowMeshData> meshes{ MakeBoxMesh(1, false) };
    const std::array<double, 3> ground{ 0.0, 0.0, 0.0 };
    Xform a;
    a.tx = -200.0;
    a.ty = 0.0;
    a.tz = 1100.0;
    a.sx = a.sy = 150.0f;
    a.sz = 200.0f;
    Xform b;
    b.tx = 250.0;
    b.ty = 0.0;
    b.tz = 0.0;
    b.sx = b.sy = 150.0f;
    b.sz = 100.0f;
    std::vector<ShadowInstanceData> instances{ MakeInstance(0, meshes[0], a), MakeInstance(0, meshes[0], b) };
    std::string err;
    REQUIRE(batcher.UploadScene(meshes, instances, &err));

    const CascadeSetup cs = MakeCascade(ground, { 0.0f, 0.0f, -1.0f }, 1024.0f, 1000.0f, 100.0f, 2100.0f, { 30.0, -40.0, 10.0 });
    Atlas atlas;
    atlas.Create(g.device.Get());

    auto renderAndSample = [&](bool clamped, float& depthA, float& depthB) {
        ShadowCascadeDesc d = MakeDesc(cs, 0, 0, atlas.dsv.Get(), nullptr, clamped);
        if (clamped) {
            d.clipPlanes[4] = { 0.0f, 0.0f, 0.0f, 1.0f };   // pancake: no near-plane culling
        } else {
            d.hasClipPlanes = false;                         // prove the HARDWARE depth clip removes it, not the CS
        }
        atlas.Clear(g.ctx.Get());
        ShadowCascadeStats st{};
        REQUIRE(batcher.RenderCascade(d, &st));
        CHECK(st.visibleOpaqueInstances == 2u);
        const std::vector<float> depth = atlas.Read(g.ctx.Get());
        int px, py;
        float ndcDepth;
        REQUIRE(ProjectToPixel(cs, 0, { a.tx, a.ty, a.tz + a.sz }, px, py, ndcDepth));
        CHECK(ndcDepth < 0.0f);
        depthA = At(depth, static_cast<UINT>(px), static_cast<UINT>(py));
        REQUIRE(ProjectToPixel(cs, 0, { b.tx, b.ty, b.tz + b.sz }, px, py, ndcDepth));
        depthB = At(depth, static_cast<UINT>(px), static_cast<UINT>(py));
        const float expectedB = ndcDepth;   // top face of the control caster
        CHECK(std::fabs(depthB - expectedB) < 1e-4f);
    };

    float clampedA = -1.0f, clampedB = -1.0f, unclampedA = -1.0f, unclampedB = -1.0f;
    renderAndSample(true, clampedA, clampedB);
    renderAndSample(false, unclampedA, unclampedB);
    std::printf("[pancake] caster behind near plane: clamped depth=%.6f, unclamped depth=%.6f | control caster: %.6f / %.6f\n", clampedA,
        unclampedA, clampedB, unclampedB);
    CHECK(clampedA == 0.0f);
    CHECK(unclampedA == 1.0f);
    CHECK(clampedB == unclampedB);

    batcher.Shutdown();
    RequireCleanDebugLayer(g, "pancake");
}

// =================================================================================================
// 4. Dynamic eviction via SetInstanceHidden (no scene re-upload)
// =================================================================================================
TEST_CASE("Stage3a: SetInstanceHidden evicts a caster on the very next RenderCascade without re-upload", "[stage3a][gpu][shadow]")
{
    Gpu g = MakeGpu();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);

    std::vector<ShadowMeshData> meshes{ MakeBoxMesh(1, false) };
    std::vector<ShadowInstanceData> instances;
    const std::array<double, 2> xy[3] = { { -250.0, 0.0 }, { 250.0, 0.0 }, { 0.0, 300.0 } };
    for (int i = 0; i < 3; ++i) {
        Xform x;
        x.tx = 8000.0 + xy[i][0];
        x.ty = -6000.0 + xy[i][1];
        x.tz = 0.0;
        x.sx = x.sy = 120.0f;
        x.sz = 100.0f + 100.0f * static_cast<float>(i);
        instances.push_back(MakeInstance(0, meshes[0], x, i == 2 ? kShadowFlagHidden : kShadowFlagNone));   // #2 uploaded hidden
    }
    std::string err;
    REQUIRE(batcher.UploadScene(meshes, instances, &err));
    CHECK(batcher.IsInstanceHidden(2));
    CHECK_FALSE(batcher.SetInstanceHidden(3, true));
    const std::uint64_t bytesAfterUpload = batcher.GpuBytes();

    const CascadeSetup cs = MakeCascade({ 8000.0, -6000.0, 0.0 }, { 0.0f, 0.0f, -1.0f }, 1024.0f, 1000.0f, 10.0f, 2000.0f, { 8100.0, -5900.0, 50.0 });
    Atlas atlas;
    atlas.Create(g.device.Get());

    auto topDepth = [&](const std::vector<float>& depth, int i, float& expected) {
        int px, py;
        REQUIRE(ProjectToPixel(cs, 1, { instances[static_cast<std::size_t>(i)].worldRow0[3], instances[static_cast<std::size_t>(i)].worldRow1[3],
                                          instances[static_cast<std::size_t>(i)].worldRow2[2] + instances[static_cast<std::size_t>(i)].worldRow2[3] }, px, py, expected));
        return At(depth, static_cast<UINT>(px), static_cast<UINT>(py));
    };
    auto render = [&](ShadowCascadeStats& st) {
        atlas.Clear(g.ctx.Get());
        REQUIRE(batcher.RenderCascade(MakeDesc(cs, 1, 1, atlas.dsv.Get()), &st));
        return atlas.Read(g.ctx.Get());
    };

    ShadowCascadeStats st{};
    std::vector<float> d0 = render(st);
    float e0, e1, e2;
    const float before0 = topDepth(d0, 0, e0);
    const float before1 = topDepth(d0, 1, e1);
    const float before2 = topDepth(d0, 2, e2);
    CHECK(st.visibleOpaqueInstances == 2u);
    CHECK(std::fabs(before0 - e0) < 1e-4f);   // top face (outward winding + CULL_BACK keeps the near face)
    CHECK(std::fabs(before1 - e1) < 1e-4f);
    CHECK(before2 == 1.0f);                    // uploaded with kShadowFlagHidden

    REQUIRE(batcher.SetInstanceHidden(0, true));
    std::vector<float> d1 = render(st);
    const float after0 = topDepth(d1, 0, e0);
    const float after1 = topDepth(d1, 1, e1);
    CHECK(st.visibleOpaqueInstances == 1u);
    CHECK(after0 == 1.0f);
    CHECK(after1 == before1);

    REQUIRE(batcher.SetInstanceHidden(0, false));
    REQUIRE(batcher.SetInstanceHidden(2, false));
    std::vector<float> d2 = render(st);
    CHECK(st.visibleOpaqueInstances == 3u);
    CHECK(topDepth(d2, 0, e0) == before0);
    CHECK(std::fabs(topDepth(d2, 2, e2) - e2) < 1e-4f);
    CHECK(batcher.GpuBytes() == bytesAfterUpload);
    CHECK(batcher.InstanceCount() == 3u);
    std::printf("[evict] depth before=%.6f, hidden=%.6f, restored=%.6f (no re-upload, GPU bytes %llu unchanged)\n", before0, after0,
        topDepth(d2, 0, e0), static_cast<unsigned long long>(batcher.GpuBytes()));

    batcher.Shutdown();
    RequireCleanDebugLayer(g, "evict");
}

// =================================================================================================
// 5. Alpha-tested checkerboard shadow
// =================================================================================================
TEST_CASE("Stage3a: alpha-tested quad casts a checkerboard shadow", "[stage3a][gpu][shadow]")
{
    Gpu g = MakeGpu();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);

    // 2-slice 8x8 Texture2DArray: slice 0 opaque white, slice 1 alpha checkerboard.
    constexpr UINT kTex = 8;
    std::vector<std::uint32_t> texels(kTex * kTex * 2u, 0xFFFFFFFFu);
    for (UINT y = 0; y < kTex; ++y) {
        for (UINT x = 0; x < kTex; ++x) {
            texels[kTex * kTex + y * kTex + x] = ((x + y) & 1u) ? 0x00FFFFFFu : 0xFFFFFFFFu;
        }
    }
    D3D11_TEXTURE2D_DESC td{};
    td.Width = kTex;
    td.Height = kTex;
    td.MipLevels = 1;
    td.ArraySize = 2;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const D3D11_SUBRESOURCE_DATA init[2] = { { texels.data(), kTex * 4u, kTex * kTex * 4u }, { texels.data() + kTex * kTex, kTex * 4u, kTex * kTex * 4u } };
    ComPtr<ID3D11Texture2D> tex;
    REQUIRE(SUCCEEDED(g.device->CreateTexture2D(&td, init, tex.GetAddressOf())));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray.MipLevels = 1;
    sd.Texture2DArray.ArraySize = 2;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(g.device->CreateShaderResourceView(tex.Get(), &sd, srv.GetAddressOf())));
    bool overflow = false;
    SECTION("Primary checkerboard") {}
    SECTION("Overflow checkerboard") { overflow = true; }
    batcher.SetDiffuseAtlas(overflow ? nullptr : srv.Get(), overflow ? srv.Get() : nullptr);

    ShadowMeshData quad = MakeQuadMesh();
    quad.isAlphaTest = true;
    quad.isDoubleSided = true;
    quad.diffuseAtlasSlice = overflow ? D3D11_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION + 1u : 1u;
    quad.alphaThreshold = 0.5f;
    std::vector<ShadowMeshData> meshes{ quad, MakeBoxMesh(1, false) };
    const double S = 1000.0;
    const std::array<double, 3> q0{ -30000.0, 42000.0, 500.0 };
    Xform xq;
    xq.tx = q0[0];
    xq.ty = q0[1];
    xq.tz = q0[2];
    xq.sx = xq.sy = static_cast<float>(S);
    Xform xb;   // opaque box far outside the quad's footprint -> second bucket draw
    xb.tx = q0[0] + 1100.0;
    xb.ty = q0[1] + 1100.0;
    xb.sx = xb.sy = xb.sz = 40.0f;
    std::vector<ShadowInstanceData> instances{ MakeInstance(0, meshes[0], xq), MakeInstance(1, meshes[1], xb) };
    std::string err;
    REQUIRE(batcher.UploadScene(meshes, instances, &err));
    CHECK(batcher.BucketInstanceCount(2) == 1u);
    CHECK(batcher.BucketInstanceCount(0) == 1u);

    const CascadeSetup cs = MakeCascade({ q0[0] + S * 0.5, q0[1] + S * 0.5, 0.0 }, { 0.0f, 0.0f, -1.0f }, 1024.0f, 2000.0f, 10.0f, 4000.0f,
        { q0[0], q0[1], 0.0 });
    Atlas atlas;
    atlas.Create(g.device.Get());
    atlas.Clear(g.ctx.Get());
    ShadowCascadeStats st{};
    REQUIRE(batcher.RenderCascade(MakeDesc(cs, 2, 2, atlas.dsv.Get()), &st));
    CHECK(st.indirectDraws == 2u);
    CHECK(st.visibleAlphaTestInstances == 1u);
    CHECK(st.alphaTestChunks == 1u);
    const std::vector<float> depth = atlas.Read(g.ctx.Get());

    // Every checker cell: sample an 21x21 pixel block around its centre (cells are ~125 px wide).
    std::uint64_t mismatches = 0;
    std::uint64_t opaqueCells = 0;
    for (UINT cy = 0; cy < kTex; ++cy) {
        for (UINT cx = 0; cx < kTex; ++cx) {
            const bool opaque = ((cx + cy) & 1u) == 0u;
            opaqueCells += opaque ? 1u : 0u;
            int px, py;
            float expectedDepth;
            REQUIRE(ProjectToPixel(cs, 2, { q0[0] + (cx + 0.5) / kTex * S, q0[1] + (cy + 0.5) / kTex * S, q0[2] }, px, py, expectedDepth));
            for (int dy = -10; dy <= 10; ++dy) {
                for (int dx = -10; dx <= 10; ++dx) {
                    const float dval = At(depth, static_cast<UINT>(px + dx), static_cast<UINT>(py + dy));
                    const bool ok = opaque ? std::fabs(dval - expectedDepth) < 1e-4f : dval == 1.0f;
                    mismatches += ok ? 0u : 1u;
                }
            }
        }
    }
    // Whole-quadrant coverage should be ~half of the quad's 1000x1000 px footprint.
    std::uint64_t covered = 0;
    for (UINT y = kQuadSize; y < kAtlasSize; ++y) {
        for (UINT x = 0; x < kQuadSize; ++x) {
            covered += At(depth, x, y) < 1.0f ? 1u : 0u;
        }
    }
    const double quadPx = (S / 1024.0 * kQuadSize) * (S / 1024.0 * kQuadSize);
    std::printf("[alpha] checker cells: %llu opaque / 64, sampled-pixel mismatches = %llu, coverage = %.1f%% of quad footprint\n",
        static_cast<unsigned long long>(opaqueCells), static_cast<unsigned long long>(mismatches), 100.0 * static_cast<double>(covered) / quadPx);
    CHECK(mismatches == 0u);
    CHECK(std::fabs(static_cast<double>(covered) / quadPx - 0.5) < 0.02);

    // Without an atlas the internal 1x1 white fallback is opaque everywhere -> the full quad casts.
    batcher.SetDiffuseAtlas(nullptr);
    atlas.Clear(g.ctx.Get());
    REQUIRE(batcher.RenderCascade(MakeDesc(cs, 2, 2, atlas.dsv.Get()), &st));
    const std::vector<float> full = atlas.Read(g.ctx.Get());
    std::uint64_t fullCovered = 0;
    for (UINT y = kQuadSize; y < kAtlasSize; ++y) {
        for (UINT x = 0; x < kQuadSize; ++x) {
            fullCovered += At(full, x, y) < 1.0f ? 1u : 0u;
        }
    }
    std::printf("[alpha] fallback white atlas coverage = %.1f%% of quad footprint\n", 100.0 * static_cast<double>(fullCovered) / quadPx);
    CHECK(std::fabs(static_cast<double>(fullCovered) / quadPx - 1.0) < 0.01);

    batcher.Shutdown();
    RequireCleanDebugLayer(g, "alpha");
}

// =================================================================================================
// 7. Exact suppressed-instance list: renders ONLY the explicitly supplied subset, bit-exact
// =================================================================================================
TEST_CASE("Stage3a: activeInstanceIndices renders only the suppressed subset bit-exact", "[stage3a][gpu][shadow][subset]")
{
    Gpu g = MakeGpu();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);

    std::vector<ShadowMeshData> meshes{ MakeBoxMesh(1, false) };
    std::vector<ShadowInstanceData> instances;
    const std::array<double, 3> origin{ 10000.0, -5000.0, 200.0 };
    for (int i = 0; i < 16; ++i) {
        Xform xf;
        xf.tx = origin[0] + static_cast<double>((i % 4) * 180 - 270);
        xf.ty = origin[1] + static_cast<double>((i / 4) * 180 - 270);
        xf.tz = origin[2] + static_cast<double>(i * 8);
        xf.sx = xf.sy = xf.sz = 45.0f;
        instances.push_back(MakeInstance(0, meshes[0], xf));
    }
    std::string err;
    REQUIRE(batcher.UploadScene(meshes, instances, &err));

    const CascadeSetup cs = MakeCascade(origin, { 0.2f, -0.3f, -1.0f }, 600.0f, 1500.0f, 10.0f, 3000.0f, origin);
    const std::vector<std::uint32_t> subset{ 1u, 4u, 7u, 11u, 14u };

    Atlas batchedAtlas, refAtlas;
    batchedAtlas.Create(g.device.Get());
    refAtlas.Create(g.device.Get());
    batchedAtlas.Clear(g.ctx.Get());
    refAtlas.Clear(g.ctx.Get());

    // Batched path using explicit activeInstanceIndices.
    ShadowCascadeDesc desc = MakeDesc(cs, 0, 0, batchedAtlas.dsv.Get());
    desc.activeInstanceIndices = subset;
    desc.sourceFrame = 1234;
    desc.sourcePass = 17;
    ShadowCascadeStats st{};
    REQUIRE(batcher.RenderCascade(desc, &st));
    REQUIRE(st.valid);
    CHECK(st.sourceFrame == desc.sourceFrame);
    CHECK(st.sourcePass == 17);
    CHECK(st.activeCount == subset.size());
    CHECK(st.visibleOpaqueInstances == static_cast<std::uint32_t>(subset.size()));
    CHECK(st.overflowFlags == 0u);

    // Reference path: hide every instance NOT in subset and render via full scene path.
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(instances.size()); ++i) {
        const bool inSubset = std::find(subset.begin(), subset.end(), i) != subset.end();
        REQUIRE(batcher.SetInstanceHidden(i, !inSubset));
    }
    ShadowCascadeDesc refDesc = MakeDesc(cs, 0, 0, refAtlas.dsv.Get());
    refDesc.sourceFrame = desc.sourceFrame;
    refDesc.sourcePass = 18;
    ShadowCascadeStats refSt{};
    REQUIRE(batcher.RenderCascade(refDesc, &refSt));
    CHECK(refSt.activeCount == 0);
    CHECK(batcher.ReadbackLatestStats(0).sourcePass == 18);
    CHECK(refSt.visibleOpaqueInstances == static_cast<std::uint32_t>(subset.size()));

    const std::vector<float> a = batchedAtlas.Read(g.ctx.Get());
    const std::vector<float> b = refAtlas.Read(g.ctx.Get());
    REQUIRE(a.size() == b.size());
    std::uint64_t diffs = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diffs += (a[i] != b[i]) ? 1u : 0u;
    }
    CHECK(diffs == 0u);

    REQUIRE(batcher.RenderCascade(desc));
    batcher.ClearScene();
    CHECK_FALSE(batcher.ReadbackLatestStats(0).valid);
    batcher.Shutdown();
    RequireCleanDebugLayer(g, "subset");
}

// =================================================================================================
// 8. Stage 3b: Perspective frustum spotlight (slot 4) + dual-paraboloid omni hemispheres (slots 8/9)
// =================================================================================================
TEST_CASE("Stage3b: frustum spotlight and dual-paraboloid omni shadows match reference", "[stage3b][gpu][shadow][local]")
{
    Gpu g = MakeGpu();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);

    std::vector<ShadowMeshData> meshes{ MakeBoxMesh(2, false) };
    std::vector<ShadowInstanceData> instances;
    const std::array<double, 3> lightPos{ 4000.0, -2500.0, 300.0 };
    // Place boxes in BOTH front (+Z) and back (-Z) hemispheres around the point light.
    const std::array<std::array<double, 3>, 8> offsets{{
        { -140.0,  -90.0,  220.0 },
        {  130.0,   80.0,  260.0 },
        {    0.0, -160.0,  190.0 },
        {  180.0, -120.0,  310.0 },
        { -150.0,  110.0, -230.0 },
        {  120.0,  -80.0, -250.0 },
        {   40.0,  150.0, -190.0 },
        { -170.0, -130.0, -280.0 },
    }};
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        Xform xf;
        xf.tx = lightPos[0] + offsets[i][0];
        xf.ty = lightPos[1] + offsets[i][1];
        xf.tz = lightPos[2] + offsets[i][2];
        xf.yaw = static_cast<float>(i) * 0.45f;
        xf.sx = xf.sy = xf.sz = 48.0f;
        instances.push_back(MakeInstance(0, meshes[0], xf));
    }
    std::string err;
    REQUIRE(batcher.UploadScene(meshes, instances, &err));

    // ---- Part A: Perspective frustum spotlight (slot 4, clampedPancake=false) ----
    const XMMATRIX spotView = XMMatrixLookAtLH(XMVectorSet(0.f, 0.f, 0.f, 1.f), XMVectorSet(0.f, 0.f, 1.f, 1.f),
        XMVectorSet(0.f, 1.f, 0.f, 0.f));
    const XMMATRIX spotProj = XMMatrixPerspectiveFovLH(XMConvertToRadians(95.0f), 1.0f, 15.0f, 900.0f);
    XMFLOAT4X4 spotVP{};
    XMStoreFloat4x4(&spotVP, XMMatrixMultiply(spotView, spotProj));

    Atlas batchAtlas, refAtlas;
    batchAtlas.Create(g.device.Get());
    refAtlas.Create(g.device.Get());
    batchAtlas.Clear(g.ctx.Get());
    refAtlas.Clear(g.ctx.Get());

    ShadowCascadeDesc spotDesc{};
    spotDesc.cascadeIndex = 4u;
    spotDesc.viewProjRel = spotVP;
    spotDesc.posAdjust = { static_cast<float>(lightPos[0]), static_cast<float>(lightPos[1]), static_cast<float>(lightPos[2]) };
    spotDesc.hasClipPlanes = false;
    spotDesc.clampedPancake = false;
    spotDesc.isParabolic = false;
    spotDesc.viewport = QuadrantViewport(0);
    spotDesc.scissorRect = QuadrantRect(0);
    spotDesc.shadowDSV = batchAtlas.dsv.Get();
    const std::vector<std::uint32_t> frontSubset{ 0u, 1u, 2u, 3u };
    spotDesc.activeInstanceIndices = frontSubset;

    ShadowCascadeStats spotStats{};
    REQUIRE(batcher.RenderCascade(spotDesc, &spotStats));
    CHECK(spotStats.valid);
    CHECK(spotStats.visibleOpaqueInstances == 4u);
    CHECK(spotStats.overflowFlags == 0u);

    ReferenceRenderer ref;
    ref.Init(g.device.Get(), meshes);
    ComPtr<ID3D11RasterizerState> refBack, refNone;
    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_BACK;
    rd.DepthClipEnable = TRUE;
    rd.ScissorEnable = TRUE;
    REQUIRE(SUCCEEDED(g.device->CreateRasterizerState(&rd, refBack.GetAddressOf())));
    rd.CullMode = D3D11_CULL_NONE;
    REQUIRE(SUCCEEDED(g.device->CreateRasterizerState(&rd, refNone.GetAddressOf())));
    ShadowCascadeDesc refSpot = spotDesc;
    refSpot.shadowDSV = refAtlas.dsv.Get();
    std::vector<ShadowInstanceData> frontOnly(instances.begin(), instances.begin() + 4);
    REQUIRE(ref.RenderCascade(g.ctx.Get(), refSpot, meshes, frontOnly, refBack.Get(), refNone.Get()));

    {
        const auto a = batchAtlas.Read(g.ctx.Get());
        const auto b = refAtlas.Read(g.ctx.Get());
        std::uint64_t spotDiffs = 0, spotCovered = 0;
        for (UINT y = 0; y < kQuadSize; ++y) {
            for (UINT x = 0; x < kQuadSize; ++x) {
                const float va = At(a, x, y), vb = At(b, x, y);
                if (va < 1.0f)
                    ++spotCovered;
                if (std::fabs(va - vb) > 1e-5f)
                    ++spotDiffs;
            }
        }
        CHECK(spotCovered > 10000u);
        CHECK(spotDiffs == 0u);
    }

    // ---- Part B: Dual-paraboloid omni point light (front slot 8 + back slot 9) vs Skyrim Utility.hlsl PS-discard reference ----
    static constexpr const char* kRefParabolicHlsl = R"(
cbuffer RefPbCB : register(b0)
{
    row_major float4x4 VP;
    float3 PosAdjust;
    float  InvRadius;
    float  HemiSign;
    float3 Pad;
};
cbuffer RefInst : register(b1)
{
    float4 Row0;
    float4 Row1;
    float4 Row2;
};
struct VSOut
{
    float4 pos : SV_Position;
    float  hemi : TEXCOORD0;
};
VSOut VSPb(float3 p : POSITION)
{
    VSOut o;
    const float3 rel = float3(dot(p, Row0.xyz) + (Row0.w - PosAdjust.x),
                              dot(p, Row1.xyz) + (Row1.w - PosAdjust.y),
                              dot(p, Row2.xyz) + (Row2.w - PosAdjust.z));
    float4 positionCS = mul(float4(rel, 1.0f), VP);
    float3 positionCSPerspective = positionCS.xyz / positionCS.w;
    float3 shadowDirection = normalize(normalize(positionCSPerspective) + float3(0, 0, HemiSign));
    o.pos.xy = shadowDirection.xy / shadowDirection.z;
    o.pos.z = InvRadius * length(positionCSPerspective);
    o.pos.w = positionCS.w;
    o.hemi = (HemiSign * positionCS.z) * 0.5f + 0.5f;
    return o;
}
void PSPb(VSOut i)
{
    if (i.hemi < 0.0f)
        discard;
}
)";
    ComPtr<ID3DBlob> vsBlob, psBlob, errBlob;
    REQUIRE(SUCCEEDED(D3DCompile(kRefParabolicHlsl, std::strlen(kRefParabolicHlsl), "RefPb", nullptr, nullptr, "VSPb",
        "vs_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &vsBlob, &errBlob)));
    REQUIRE(SUCCEEDED(D3DCompile(kRefParabolicHlsl, std::strlen(kRefParabolicHlsl), "RefPb", nullptr, nullptr, "PSPb",
        "ps_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &psBlob, &errBlob)));
    ComPtr<ID3D11VertexShader> refPbVs;
    ComPtr<ID3D11PixelShader> refPbPs;
    REQUIRE(SUCCEEDED(g.device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &refPbVs)));
    REQUIRE(SUCCEEDED(g.device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &refPbPs)));

    XMFLOAT4X4 lightView{};
    XMStoreFloat4x4(&lightView, XMMatrixIdentity()); // camera-relative == light-relative when posAdjust == lightPos
    const float invRadius = 1.0f / 800.0f;

    batchAtlas.Clear(g.ctx.Get());
    refAtlas.Clear(g.ctx.Get());

    const std::vector<std::uint32_t> allIndices{ 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    for (std::uint32_t h = 0; h < 2; ++h) {
        const float hemiSign = h == 0 ? 1.0f : -1.0f;
        const std::uint32_t quad = h + 1u;
        ShadowCascadeDesc pbDesc{};
        pbDesc.cascadeIndex = 8u + h;
        pbDesc.viewProjRel = lightView;
        pbDesc.posAdjust = spotDesc.posAdjust;
        pbDesc.hasClipPlanes = false;
        pbDesc.clampedPancake = false;
        pbDesc.isParabolic = true;
        pbDesc.parabolaParam = { invRadius, hemiSign };
        pbDesc.viewport = QuadrantViewport(quad);
        pbDesc.scissorRect = QuadrantRect(quad);
        pbDesc.shadowDSV = batchAtlas.dsv.Get();
        pbDesc.activeInstanceIndices = allIndices;
        ShadowCascadeStats pbStats{};
        REQUIRE(batcher.RenderCascade(pbDesc, &pbStats));
        CHECK(pbStats.valid);
        CHECK(pbStats.visibleOpaqueInstances == 8u);
        CHECK(pbStats.overflowFlags == 0u);

        // Render reference Utility.hlsl paraboloid pass.
        D3D11_MAPPED_SUBRESOURCE m{};
        REQUIRE(SUCCEEDED(g.ctx->Map(ref.cascadeCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)));
        std::uint8_t cb[96]{};
        std::memcpy(cb, &lightView, 64);
        std::memcpy(cb + 64, &pbDesc.posAdjust, 12);
        std::memcpy(cb + 76, &invRadius, 4);
        std::memcpy(cb + 80, &hemiSign, 4);
        std::memcpy(m.pData, cb, sizeof(cb));
        g.ctx->Unmap(ref.cascadeCB.Get(), 0);

        g.ctx->IASetInputLayout(ref.layout.Get());
        g.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        g.ctx->VSSetShader(refPbVs.Get(), nullptr, 0);
        ID3D11Buffer* cbs[2] = { ref.cascadeCB.Get(), ref.instanceCB.Get() };
        g.ctx->VSSetConstantBuffers(0, 2, cbs);
        g.ctx->PSSetShader(refPbPs.Get(), nullptr, 0);
        g.ctx->RSSetViewports(1, &pbDesc.viewport);
        g.ctx->RSSetScissorRects(1, &pbDesc.scissorRect);
        g.ctx->RSSetState(refBack.Get());
        g.ctx->OMSetDepthStencilState(ref.dss.Get(), 0);
        g.ctx->OMSetRenderTargets(0, nullptr, refAtlas.dsv.Get());
        for (const ShadowInstanceData& inst : instances) {
            REQUIRE(SUCCEEDED(g.ctx->Map(ref.instanceCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)));
            float rows[12];
            std::memcpy(rows, inst.worldRow0.data(), 16);
            std::memcpy(rows + 4, inst.worldRow1.data(), 16);
            std::memcpy(rows + 8, inst.worldRow2.data(), 16);
            std::memcpy(m.pData, rows, sizeof(rows));
            g.ctx->Unmap(ref.instanceCB.Get(), 0);
            const UINT stride = sizeof(ShadowVertex), offset = 0;
            g.ctx->IASetVertexBuffers(0, 1, ref.vbs[0].GetAddressOf(), &stride, &offset);
            g.ctx->IASetIndexBuffer(ref.ibs[0].Get(), DXGI_FORMAT_R32_UINT, 0);
            g.ctx->DrawIndexed(ref.indexCounts[0], 0, 0);
        }
        g.ctx->OMSetRenderTargets(0, nullptr, nullptr);
    }

    const auto pbBatch = batchAtlas.Read(g.ctx.Get());
    const auto pbRef = refAtlas.Read(g.ctx.Get());
    for (std::uint32_t h = 0; h < 2; ++h) {
        const D3D11_RECT q = QuadrantRect(h + 1u);
        std::uint64_t covered = 0, diffs = 0;
        for (LONG y = q.top; y < q.bottom; ++y) {
            for (LONG x = q.left; x < q.right; ++x) {
                const float va = At(pbBatch, static_cast<UINT>(x), static_cast<UINT>(y));
                const float vb = At(pbRef, static_cast<UINT>(x), static_cast<UINT>(y));
                if (va < 1.0f)
                    ++covered;
                if (std::fabs(va - vb) > 1e-4f)
                    ++diffs;
            }
        }
        CHECK(covered > 10000u);
        CHECK(diffs == 0u);
    }

    batcher.Shutdown();
    RequireCleanDebugLayer(g, "stage3b-local");
}

// Opt-in because timing on a debug device, or while running the normal test suite, is misleading.
TEST_CASE("CPU submit time for a fixed caster subset, indexed vs indirect", "[.][cpu-submit]")
{
    using Clock = std::chrono::steady_clock;
    constexpr unsigned warmup = 8, samples = 64;
    Gpu g = MakeGpu(false);
    auto* ctx = g.ctx.Get();
    auto* dev = g.device.Get();
    ShadowCascadeBatcher batcher;
    InitBatcherOrFail(g, batcher);
    const std::vector<ShadowMeshData> meshes{ MakeBoxMesh(1, false), MakeBoxMesh(2, true) };
    ReferenceRenderer ref;
    ref.Init(dev, meshes);

    // A fixed registry with a varying active subset, in one 1024x1024 cascade. All boxes are in view
    // and non-overlapping so extra or missing casters cannot hide behind another object's shadow.
    constexpr std::uint32_t side = 48, registered = side * side;
    std::vector<ShadowInstanceData> registry;
    for (std::uint32_t i = 0; i < registered; ++i) {
        Xform x;
        x.tx = (i % side) * 20.0 - 470.0;
        x.ty = (i / side) * 20.0 - 470.0;
        x.tz = i % 23u;
        x.sx = x.sy = x.sz = 12.0f;
        const auto mesh = i % 8u == 0 ? 1u : 0u;
        registry.push_back(MakeInstance(mesh, meshes[mesh], x));
    }
    std::string err;
    REQUIRE(batcher.UploadScene(meshes, registry, &err));
    Atlas atlas;
    atlas.Create(dev);
    const auto cs = MakeCascade({}, { 0.0f, 0.0f, -1.0f }, 1024.0f, 1024.0f, 1.0f, 2048.0f, {});
    const auto live = MakeLiveRS(dev, 0, 0.0f, 0.0f, TRUE, FALSE);
    D3D11_RASTERIZER_DESC rd{};
    live->GetDesc(&rd);
    const auto back = ClonedRasterizerDesc(rd, D3D11_CULL_BACK);
    const auto none = ClonedRasterizerDesc(rd, D3D11_CULL_NONE);
    ComPtr<ID3D11RasterizerState> refBack, refNone;
    REQUIRE(SUCCEEDED(dev->CreateRasterizerState(&back, refBack.GetAddressOf())));
    REQUIRE(SUCCEEDED(dev->CreateRasterizerState(&none, refNone.GetAddressOf())));
    const auto desc = MakeDesc(cs, 0, 0, atlas.dsv.Get(), live.Get());

    // Drain the previous sample and this clear before starting the CPU clock. A timeout or device
    // failure invalidates the run. Neither the drain nor depth readback contributes to submit_us.
    D3D11_QUERY_DESC eventDesc{ D3D11_QUERY_EVENT, 0 };
    ComPtr<ID3D11Query> done;
    REQUIRE(SUCCEEDED(dev->CreateQuery(&eventDesc, done.GetAddressOf())));
    auto prepare = [&] {
        ctx->ClearState();
        atlas.Clear(ctx);
        ctx->End(done.Get());
        ctx->Flush();
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        HRESULT hr;
        while ((hr = ctx->GetData(done.Get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH)) == S_FALSE && Clock::now() < deadline) {
            std::this_thread::yield();
        }
        REQUIRE(hr == S_OK);
    };

    for (const auto count : { 16u, 128u, 512u, 1024u, 2048u }) {
        CAPTURE(count);
        std::vector<ShadowInstanceData> direct;
        std::vector<std::uint32_t> raw;
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto index = (i * 137u) % registered; // coprime stride for repeatable, non-sorted submission
            raw.push_back(index);
            direct.push_back(registry[index]);
        }
        auto active = raw;
        auto batchDesc = desc;
        auto indexed = [&] { return ref.RenderCascade(ctx, desc, meshes, direct, refBack.Get(), refNone.Get()); };
        auto indirect = [&](ShadowCascadeStats* stats) {
            // Include the exact-list sort and deduplication performed by the live Finish hook.
            std::sort(active.begin(), active.end());
            active.erase(std::unique(active.begin(), active.end()), active.end());
            batchDesc.activeInstanceIndices = active;
            return batcher.RenderCascade(batchDesc, stats);
        };

        // Blocking counters and full depth readbacks are confined to the untimed correctness check.
        prepare();
        ref.drawCalls = 0;
        REQUIRE(indexed());
        REQUIRE(ref.drawCalls == count);
        const auto a = atlas.Read(ctx);
        prepare();
        ShadowCascadeStats stats;
        REQUIRE(indirect(&stats));
        REQUIRE(stats.valid);
        REQUIRE(stats.overflowFlags == 0u);
        REQUIRE(stats.indirectDraws == 2u);
        REQUIRE(stats.visibleOpaqueInstances + stats.visibleDoubleSidedInstances == count);
        const auto b = atlas.Read(ctx);
        REQUIRE(std::count_if(a.begin(), a.end(), [](float z) { return z < 1.0f; }) == 144u * count);
        REQUIRE(std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) {
            return (x < 1.0f) == (y < 1.0f) && std::fabs(x - y) < 1e-5f;
        }));

        auto measure = [&](bool batch) {
            prepare();
            active = raw;
            const auto start = Clock::now();
            const bool ok = batch ? indirect(nullptr) : indexed();
            const auto end = Clock::now();
            REQUIRE(ok);
            return std::chrono::duration<double, std::micro>(end - start).count();
        };
        std::array<double, samples> refUs{}, batchUs{}, savedUs{};
        for (unsigned i = 0; i < warmup + samples; ++i) {
            const bool batchFirst = (i & 1u) != 0;
            const auto first = measure(batchFirst);
            const auto second = measure(!batchFirst);
            if (i >= warmup) {
                const auto j = i - warmup;
                refUs[j] = batchFirst ? second : first;
                batchUs[j] = batchFirst ? first : second;
                savedUs[j] = refUs[j] - batchUs[j];
            }
        }
        std::sort(refUs.begin(), refUs.end());
        std::sort(batchUs.begin(), batchUs.end());
        std::sort(savedUs.begin(), savedUs.end());
        constexpr auto p95 = (samples * 95 + 99) / 100 - 1;
        auto median = [](const auto& v) { return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]); };
        std::printf("[cpu-submit] registered=%u active=%u pairs=%u indexed_draws=%u indirect_draws=%u "
                    "indexed_p50_us=%.3f indexed_p95_us=%.3f indirect_p50_us=%.3f indirect_p95_us=%.3f paired_saved_p50_us=%.3f\n",
            registered, count, samples, count, stats.indirectDraws, median(refUs), refUs[p95], median(batchUs), batchUs[p95], median(savedUs));
    }
    prepare(); // complete the final sample before releasing the device
}

// =================================================================================================
// Track A M1: Cluster-DAG Shadow LOD Cut WARP parity & triangle reduction tests
// =================================================================================================
namespace
{
    // Outward-facing clockwise (LH D3D default) tessellated UV sphere centered at (0,0,0) with radius 1.
    ShadowMeshData MakeSphereShadowMesh(int segsU, int segsV)
    {
        ShadowMeshData m;
        constexpr float kPi = 3.14159265358979323846f;
        for (int v = 0; v <= segsV; ++v) {
            const float phi = kPi * static_cast<float>(v) / static_cast<float>(segsV);
            const float sp = std::sin(phi), cp = std::cos(phi);
            for (int u = 0; u <= segsU; ++u) {
                const float theta = 2.0f * kPi * static_cast<float>(u) / static_cast<float>(segsU);
                ShadowVertex sv{};
                sv.x = sp * std::cos(theta);
                sv.y = sp * std::sin(theta);
                sv.z = cp;
                sv.u = static_cast<float>(u) / static_cast<float>(segsU);
                sv.v = static_cast<float>(v) / static_cast<float>(segsV);
                m.vertices.push_back(sv);
            }
        }
        const int stride = segsU + 1;
        for (int v = 0; v < segsV; ++v) {
            for (int u = 0; u < segsU; ++u) {
                const std::uint32_t a = static_cast<std::uint32_t>(v * stride + u);
                const std::uint32_t b = a + 1u;
                const std::uint32_t c = a + static_cast<std::uint32_t>(stride);
                const std::uint32_t d = c + 1u;
                auto addTri = [&](std::uint32_t i0, std::uint32_t i1, std::uint32_t i2) {
                    const auto& p0 = m.vertices[i0];
                    const auto& p1 = m.vertices[i1];
                    const auto& p2 = m.vertices[i2];
                    const XMVECTOR v0 = XMVectorSet(p0.x, p0.y, p0.z, 0.0f);
                    const XMVECTOR v1 = XMVectorSet(p1.x, p1.y, p1.z, 0.0f);
                    const XMVECTOR v2 = XMVectorSet(p2.x, p2.y, p2.z, 0.0f);
                    const XMVECTOR nrm = XMVector3Cross(XMVectorSubtract(v1, v0), XMVectorSubtract(v2, v0));
                    if (XMVectorGetX(XMVector3LengthSq(nrm)) < 1e-12f) return;
                    const XMVECTOR out = XMVectorAdd(XMVectorAdd(v0, v1), v2);
                    if (XMVectorGetX(XMVector3Dot(nrm, out)) < 0.0f) std::swap(i1, i2);
                    m.indices.push_back(i0);
                    m.indices.push_back(i1);
                    m.indices.push_back(i2);
                };
                if (v > 0) addTri(a, b, d);
                if (v + 1 < segsV) addTri(a, d, c);
            }
        }
        m.localSphere = { 0.0f, 0.0f, 0.0f, 1.0f };
        return m;
    }
}

TEST_CASE("ShadowCascadeBatcher M1 Cluster-DAG LOD cut parity, triangle reduction, cutout, pancake, and eviction",
    "[stage3a][gpu][shadow-dag]")
{
    Gpu g = MakeGpu();
    ID3D11Device* dev = g.device.Get();
    ID3D11DeviceContext* ctx = g.ctx.Get();

    // 2-slice 64x64 diffuse atlas: slice 0 opaque white, slice 1 crisp 2x2 checkerboard alpha cutout.
    std::vector<std::uint32_t> slice0(64u * 64u, 0xFFFFFFFFu);
    std::vector<std::uint32_t> slice1(64u * 64u, 0x00FFFFFFu);
    for (UINT y = 0; y < 64u; ++y) {
        for (UINT x = 0; x < 64u; ++x) {
            const bool solid = ((x < 32u) == (y < 32u));
            slice1[y * 64u + x] = solid ? 0xFFFFFFFFu : 0x00FFFFFFu;
        }
    }
    D3D11_TEXTURE2D_DESC atd{};
    atd.Width = atd.Height = 64u;
    atd.MipLevels = 1u;
    atd.ArraySize = 2u;
    atd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    atd.SampleDesc.Count = 1u;
    atd.Usage = D3D11_USAGE_IMMUTABLE;
    atd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init[2] = { { slice0.data(), 64u * 4u, 0u }, { slice1.data(), 64u * 4u, 0u } };
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&atd, init, atlasTex.GetAddressOf())));
    D3D11_SHADER_RESOURCE_VIEW_DESC asd{};
    asd.Format = atd.Format;
    asd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    asd.Texture2DArray.MipLevels = 1u;
    asd.Texture2DArray.ArraySize = 2u;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(atlasTex.Get(), &asd, atlasSrv.GetAddressOf())));

    // Mesh 0: high-poly UV sphere (~1860 tris -> multi-level DAG).
    // Mesh 1: double-sided tessellated box.
    // Mesh 2: alpha-tested cutout quad on atlas slice 1.
    std::vector<ShadowMeshData> meshes;
    meshes.push_back(MakeSphereShadowMesh(32, 24));
    meshes.push_back(MakeBoxMesh(4, true));
    ShadowMeshData cutout = MakeQuadMesh();
    cutout.isAlphaTest = true;
    cutout.diffuseAtlasSlice = 1u;
    cutout.alphaThreshold = 0.5f;
    meshes.push_back(cutout);

    std::vector<ShadowInstanceData> instances;
    // 6 spheres distributed inside the C0..C3 footprint
    for (int i = 0; i < 6; ++i) {
        Xform x;
        x.tx = -300.0 + i * 120.0;
        x.ty = (i % 2 == 0) ? -120.0 : 120.0;
        x.tz = 200.0 + i * 25.0;
        x.sx = x.sy = x.sz = 45.0f;
        instances.push_back(MakeInstance(0u, meshes[0], x));
    }
    // Mirrored (negative X scale) sphere to verify cone cull never drops mirrored instances
    {
        Xform xm;
        xm.tx = -220.0; xm.ty = 260.0; xm.tz = 240.0;
        xm.sx = -45.0f; xm.sy = 45.0f; xm.sz = 45.0f;
        instances.push_back(MakeInstance(0u, meshes[0], xm));
    }
    // Double-sided box
    {
        Xform xb;
        xb.tx = 220.0; xb.ty = 240.0; xb.tz = 180.0;
        xb.sx = xb.sy = xb.sz = 80.0f;
        instances.push_back(MakeInstance(1u, meshes[1], xb));
    }
    // Alpha-tested cutout quad
    {
        Xform xq;
        xq.tx = -80.0; xq.ty = -300.0; xq.tz = 220.0;
        xq.sx = xq.sy = 160.0f; xq.sz = 1.0f;
        instances.push_back(MakeInstance(2u, meshes[2], xq));
    }
    // Pancake caster strictly behind shadow near plane (z_clip < 0 -> clamped to 0.0)
    {
        Xform xp;
        xp.tx = 260.0; xp.ty = -260.0; xp.tz = 2500.0;
        xp.sx = xp.sy = xp.sz = 60.0f;
        instances.push_back(MakeInstance(1u, meshes[1], xp));
    }

    ShadowCascadeBatcher flatBatcher, dagBatcher;
    InitBatcherOrFail(g, flatBatcher);
    InitBatcherOrFail(g, dagBatcher);
    flatBatcher.SetDiffuseAtlas(atlasSrv.Get());
    dagBatcher.SetDiffuseAtlas(atlasSrv.Get());

    std::string err;
    REQUIRE(flatBatcher.UploadScene(meshes, instances, &err));
    REQUIRE(dagBatcher.UploadSceneWithDag(meshes, instances, &err));
    REQUIRE(dagBatcher.IsDagMode());
    REQUIRE_FALSE(flatBatcher.IsDagMode());

    Atlas flatAtlas, dagAtlas;
    flatAtlas.Create(dev);
    dagAtlas.Create(dev);
    flatAtlas.Clear(ctx);
    dagAtlas.Clear(ctx);

    const std::array<float, 4> widths{ 1024.0f, 3072.0f, 8192.0f, 20480.0f };
    std::array<ShadowCascadeStats, 4> dagStats{};
    for (std::uint32_t ci = 0; ci < 4u; ++ci) {
        const auto cs = MakeCascade({ 0.0, 0.0, 200.0 }, { 0.0f, 0.0f, -1.0f }, widths[ci], 1024.0f, 1.0f, 2048.0f, { 0.0, 0.0, 0.0 });
        auto df = MakeDesc(cs, ci, ci, flatAtlas.dsv.Get(), nullptr);
        auto dd = MakeDesc(cs, ci, ci, dagAtlas.dsv.Get(), nullptr);
        df.clipPlanes[4] = { 0.0f, 0.0f, 0.0f, 1.0f }; // exempt near plane so pancake caster reaches VS clamp
        dd.clipPlanes[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        dd.errorTexels = 1.0f;
        ShadowCascadeStats sf{};
        REQUIRE(flatBatcher.RenderCascade(df, &sf));
        REQUIRE(dagBatcher.RenderCascade(dd, &dagStats[ci]));
        REQUIRE(sf.valid);
        REQUIRE(dagStats[ci].valid);
        REQUIRE(dagStats[ci].dagMode);
        REQUIRE(dagStats[ci].overflowFlags == 0u);
        REQUIRE(dagStats[ci].indirectDraws == 3u);
    }

    const auto flatDepth = flatAtlas.Read(ctx);
    const auto dagDepth = dagAtlas.Read(ctx);

    // 1. Parity check across all 4 quadrants: zero interior holes, zero exterior phantom pixels, tight depth tolerance.
    std::uint32_t interiorChecked = 0u, interiorHoles = 0u, depthOutliers = 0u, exteriorPhantoms = 0u;
    std::uint32_t pancakeFlat = 0u, pancakeDag = 0u;
    for (std::uint32_t q = 0; q < 4u; ++q) {
        const UINT ox = (q & 1u) * kQuadSize;
        const UINT oy = (q >> 1u) * kQuadSize;
        for (UINT y = 2u; y + 2u < kQuadSize; ++y) {
            for (UINT x = 2u; x + 2u < kQuadSize; ++x) {
                const float fz = At(flatDepth, ox + x, oy + y);
                const float dz = At(dagDepth, ox + x, oy + y);
                if (q == 0u) {
                    if (fz == 0.0f) ++pancakeFlat;
                    if (dz == 0.0f) ++pancakeDag;
                }
                bool allShadowed = true, allClear = true;
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        const float nz = At(flatDepth, static_cast<UINT>(int(ox + x) + dx), static_cast<UINT>(int(oy + y) + dy));
                        if (nz >= 1.0f) allShadowed = false;
                        if (nz < 1.0f) allClear = false;
                    }
                }
                if (allShadowed) {
                    ++interiorChecked;
                    if (dz >= 1.0f) ++interiorHoles;
                    else if (std::fabs(dz - fz) > 0.02f) ++depthOutliers;
                } else if (allClear) {
                    if (dz < 1.0f) ++exteriorPhantoms;
                }
            }
        }
    }
    CHECK(interiorChecked > 40000u);
    CHECK(interiorHoles == 0u);
    CHECK(depthOutliers == 0u);
    CHECK(exteriorPhantoms == 0u);
    CHECK(pancakeFlat > 1000u);
    CHECK(pancakeDag == pancakeFlat);

    // 2. Monotonic Cluster-DAG triangle reduction across cascade widths (C3 coarser than C0).
    const std::uint32_t c0Tris = dagStats[0].opaqueTris + dagStats[0].doubleSidedTris + dagStats[0].alphaTestTris;
    const std::uint32_t c1Tris = dagStats[1].opaqueTris + dagStats[1].doubleSidedTris + dagStats[1].alphaTestTris;
    const std::uint32_t c2Tris = dagStats[2].opaqueTris + dagStats[2].doubleSidedTris + dagStats[2].alphaTestTris;
    const std::uint32_t c3Tris = dagStats[3].opaqueTris + dagStats[3].doubleSidedTris + dagStats[3].alphaTestTris;
    CHECK(c0Tris > c3Tris);
    CHECK(c1Tris >= c3Tris);
    CHECK(c2Tris >= c3Tris);
    CHECK(c3Tris > 0u);

    // 3. Dynamic eviction hides an instance in DAG mode with zero re-upload.
    REQUIRE(dagBatcher.SetInstanceHidden(0u, true));
    REQUIRE(dagBatcher.IsInstanceHidden(0u));
    dagAtlas.Clear(ctx);
    const auto cs0 = MakeCascade({ 0.0, 0.0, 200.0 }, { 0.0f, 0.0f, -1.0f }, 1024.0f, 1024.0f, 1.0f, 2048.0f, { 0.0, 0.0, 0.0 });
    auto dEvict = MakeDesc(cs0, 0u, 0u, dagAtlas.dsv.Get(), nullptr);
    dEvict.clipPlanes[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    ShadowCascadeStats sEvict{};
    REQUIRE(dagBatcher.RenderCascade(dEvict, &sEvict));
    CHECK(sEvict.valid);
    CHECK(sEvict.visibleOpaqueInstances == instances.size() - 1u);

    // 4. Inverted-winding safety: FrontCounterClockwise=TRUE on a CW LH projection disables cone cull cleanly.
    const auto invRs = MakeLiveRS(dev, 0, 0.0f, 0.0f, TRUE, TRUE);
    flatAtlas.Clear(ctx);
    dagAtlas.Clear(ctx);
    REQUIRE(flatBatcher.SetInstanceHidden(0u, true));
    auto dfInv = MakeDesc(cs0, 0u, 0u, flatAtlas.dsv.Get(), invRs.Get());
    auto ddInv = MakeDesc(cs0, 0u, 0u, dagAtlas.dsv.Get(), invRs.Get());
    ddInv.errorTexels = 0.25f;
    ShadowCascadeStats sfInv{}, sdInv{};
    REQUIRE(flatBatcher.RenderCascade(dfInv, &sfInv));
    REQUIRE(dagBatcher.RenderCascade(ddInv, &sdInv));
    const auto fInv = flatAtlas.Read(ctx);
    const auto dInv = dagAtlas.Read(ctx);
    std::uint32_t fCov = 0u, dCov = 0u;
    for (UINT y = 0; y < kQuadSize; ++y) {
        for (UINT x = 0; x < kQuadSize; ++x) {
            if (At(fInv, x, y) < 1.0f) ++fCov;
            if (At(dInv, x, y) < 1.0f) ++dCov;
        }
    }
    CHECK(fCov > 10000u);
    CHECK(std::abs(static_cast<int>(fCov) - static_cast<int>(dCov)) < static_cast<int>(fCov / 20u));
    RequireCleanDebugLayer(g, "m1-shadow-dag");
}

TEST_CASE("ShadowCascadeBatcher M1 regressions: instance flags (C1), spot/paraboloid lodSphere (C2), active-list cluster cull (M4), overflow zeroing (M2), failure safety (L3)",
    "[stage3a][gpu][shadow-dag]")
{
    Gpu g = MakeGpu();
    ID3D11Device* dev = g.device.Get();
    ID3D11DeviceContext* ctx = g.ctx.Get();

    // 2-slice 64x64 diffuse atlas: slice 0 opaque white, slice 1 crisp 2x2 checkerboard alpha cutout.
    std::vector<std::uint32_t> slice0(64u * 64u, 0xFFFFFFFFu);
    std::vector<std::uint32_t> slice1(64u * 64u, 0x00FFFFFFu);
    for (UINT y = 0; y < 64u; ++y) {
        for (UINT x = 0; x < 64u; ++x) {
            slice1[y * 64u + x] = ((x < 32u) == (y < 32u)) ? 0xFFFFFFFFu : 0x00FFFFFFu;
        }
    }
    D3D11_TEXTURE2D_DESC atd{};
    atd.Width = atd.Height = 64u;
    atd.MipLevels = 1u;
    atd.ArraySize = 2u;
    atd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    atd.SampleDesc.Count = 1u;
    atd.Usage = D3D11_USAGE_IMMUTABLE;
    atd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init[2] = { { slice0.data(), 64u * 4u, 0u }, { slice1.data(), 64u * 4u, 0u } };
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&atd, init, atlasTex.GetAddressOf())));
    D3D11_SHADER_RESOURCE_VIEW_DESC asd{};
    asd.Format = atd.Format;
    asd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    asd.Texture2DArray.MipLevels = 1u;
    asd.Texture2DArray.ArraySize = 2u;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(atlasTex.Get(), &asd, atlasSrv.GetAddressOf())));

    Atlas flatAtlas, dagAtlas;
    flatAtlas.Create(dev);
    dagAtlas.Create(dev);

    // ---- C1: Per-instance DoubleSided & AlphaTest flags when mesh flags are FALSE (live registry pattern) ----
    {
        ShadowMeshData backFacingQuad = MakeQuadMesh();
        // Flip winding so single-sided CULL_BACK rejects it when viewed from +Z looking down -Z.
        std::swap(backFacingQuad.indices[1], backFacingQuad.indices[2]);
        std::swap(backFacingQuad.indices[4], backFacingQuad.indices[5]);
        backFacingQuad.isDoubleSided = false;
        backFacingQuad.isAlphaTest = false;
        backFacingQuad.diffuseAtlasSlice = 1u;
        backFacingQuad.alphaThreshold = 0.5f;

        std::vector<ShadowMeshData> meshes{ backFacingQuad };
        Xform xDs{};
        xDs.tx = -300.0; xDs.ty = -100.0; xDs.tz = 200.0;
        xDs.sx = xDs.sy = 240.0f; xDs.sz = 1.0f;
        Xform xAt{};
        xAt.tx = 80.0; xAt.ty = -100.0; xAt.tz = 200.0;
        xAt.sx = xAt.sy = 240.0f; xAt.sz = 1.0f;
        std::vector<ShadowInstanceData> instances{
            MakeInstance(0u, meshes[0], xDs, kShadowFlagDoubleSided),
            MakeInstance(0u, meshes[0], xAt, kShadowFlagAlphaTest)
        };

        ShadowCascadeBatcher flatB, dagB;
        InitBatcherOrFail(g, flatB);
        InitBatcherOrFail(g, dagB);
        flatB.SetDiffuseAtlas(atlasSrv.Get());
        dagB.SetDiffuseAtlas(atlasSrv.Get());
        std::string err;
        REQUIRE(flatB.UploadScene(meshes, instances, &err));
        REQUIRE(dagB.UploadSceneWithDag(meshes, instances, &err));
        CHECK(dagB.BucketInstanceCount(0u) == 0u);
        CHECK(dagB.BucketInstanceCount(1u) == 1u);
        CHECK(dagB.BucketInstanceCount(2u) == 1u);

        const auto cs = MakeCascade({ 0.0, 0.0, 200.0 }, { 0.0f, 0.0f, -1.0f }, 1024.0f, 1024.0f, 1.0f, 2048.0f, { 0.0, 0.0, 0.0 });
        flatAtlas.Clear(ctx);
        dagAtlas.Clear(ctx);
        ShadowCascadeStats sf{}, sd{};
        REQUIRE(flatB.RenderCascade(MakeDesc(cs, 0u, 0u, flatAtlas.dsv.Get(), nullptr), &sf));
        REQUIRE(dagB.RenderCascade(MakeDesc(cs, 0u, 0u, dagAtlas.dsv.Get(), nullptr), &sd));
        CHECK(sd.valid);
        CHECK(sd.doubleSidedChunks == 1u);
        CHECK(sd.alphaTestChunks == 1u);
        const auto fd = flatAtlas.Read(ctx);
        const auto dd = dagAtlas.Read(ctx);
        std::uint64_t flatCov = 0u, dagCov = 0u, diffs = 0u;
        for (UINT y = 0; y < kQuadSize; ++y) {
            for (UINT x = 0; x < kQuadSize; ++x) {
                const float fv = At(fd, x, y), dv = At(dd, x, y);
                if (fv < 1.0f) ++flatCov;
                if (dv < 1.0f) ++dagCov;
                if (std::fabs(fv - dv) > 1e-5f) ++diffs;
            }
        }
        CHECK(flatCov > 80000u);
        CHECK(dagCov == flatCov);
        CHECK(diffs == 0u);
    }

    // ---- C2: Perspective spotlight & dual-paraboloid omni lights never drop casters whose group spheres exceed tight worldSphere ----
    {
        // High-poly multi-level sphere (~6k tris) so BuildSnanAsset produces multi-level DAG groups whose
        // spheres extend beyond the tight vertex sphere; supply an even tighter caller worldSphere.
        std::vector<ShadowMeshData> meshes{ MakeSphereShadowMesh(64, 48) };
        Xform xs{};
        xs.tx = 0.0; xs.ty = 0.0; xs.tz = 260.0;
        xs.sx = xs.sy = xs.sz = 80.0f;
        ShadowInstanceData inst = MakeInstance(0u, meshes[0], xs);
        // Deliberately tighten caller worldSphere to radius 80.0 (live registry style) while DAG groups exceed it.
        inst.worldSphere = { 0.0f, 0.0f, 260.0f, 80.0f };
        std::vector<ShadowInstanceData> instances{ inst };

        ShadowCascadeBatcher flatB, dagB;
        InitBatcherOrFail(g, flatB);
        InitBatcherOrFail(g, dagB);
        std::string err;
        REQUIRE(flatB.UploadScene(meshes, instances, &err));
        REQUIRE(dagB.UploadSceneWithDag(meshes, instances, &err));

        // Perspective spotlight across multiple distances & errorTexels (1, 2, 4).
        for (float camZ : { -200.0f, -60.0f, 50.0f, 110.0f }) {
            const XMMATRIX view = XMMatrixLookAtLH(XMVectorSet(0.f, 0.f, 0.f, 1.f),
                XMVectorSet(0.f, 0.f, 1.f, 1.f), XMVectorSet(0.f, 1.f, 0.f, 0.f));
            const XMMATRIX proj = XMMatrixPerspectiveFovLH(XMConvertToRadians(90.0f), 1.0f, 10.0f, 1500.0f);
            XMFLOAT4X4 vp{};
            XMStoreFloat4x4(&vp, XMMatrixMultiply(view, proj));
            for (float errTex : { 1.0f, 2.0f, 4.0f }) {
                CAPTURE(camZ, errTex);
                flatAtlas.Clear(ctx);
                dagAtlas.Clear(ctx);
                ShadowCascadeDesc desc{};
                desc.cascadeIndex = 4u;
                desc.viewProjRel = vp;
                desc.posAdjust = { 0.0f, 0.0f, camZ };
                desc.hasClipPlanes = false;
                desc.clampedPancake = false;
                desc.isParabolic = false;
                desc.viewport = QuadrantViewport(0u);
                desc.scissorRect = QuadrantRect(0u);
                desc.errorTexels = errTex;

                desc.shadowDSV = flatAtlas.dsv.Get();
                ShadowCascadeStats sf{}, sd{};
                REQUIRE(flatB.RenderCascade(desc, &sf));
                desc.shadowDSV = dagAtlas.dsv.Get();
                REQUIRE(dagB.RenderCascade(desc, &sd));
                CHECK(sd.overflowFlags == 0u);
                const auto fd = flatAtlas.Read(ctx);
                const auto dd = dagAtlas.Read(ctx);
                std::uint64_t fCov = 0u, dCov = 0u;
                for (UINT y = 0; y < kQuadSize; ++y) {
                    for (UINT x = 0; x < kQuadSize; ++x) {
                        if (At(fd, x, y) < 1.0f) ++fCov;
                        if (At(dd, x, y) < 1.0f) ++dCov;
                    }
                }
                REQUIRE(fCov > 5000u);
                CHECK(dCov * 100u >= fCov * 90u);
            }
        }

        // Dual-paraboloid omni light across multiple distances & errorTexels (1, 2, 4).
        XMFLOAT4X4 ident{};
        XMStoreFloat4x4(&ident, XMMatrixIdentity());
        for (float lightZ : { -180.0f, -40.0f, 60.0f, 120.0f }) {
            for (float errTex : { 1.0f, 2.0f, 4.0f }) {
                CAPTURE(lightZ, errTex);
                flatAtlas.Clear(ctx);
                dagAtlas.Clear(ctx);
                ShadowCascadeDesc desc{};
                desc.cascadeIndex = 8u;
                desc.viewProjRel = ident;
                desc.posAdjust = { 0.0f, 0.0f, lightZ };
                desc.hasClipPlanes = false;
                desc.clampedPancake = false;
                desc.isParabolic = true;
                desc.parabolaParam = { 1.0f / 1200.0f, 1.0f };
                desc.viewport = QuadrantViewport(0u);
                desc.scissorRect = QuadrantRect(0u);
                desc.errorTexels = errTex;

                desc.shadowDSV = flatAtlas.dsv.Get();
                ShadowCascadeStats sf{}, sd{};
                REQUIRE(flatB.RenderCascade(desc, &sf));
                desc.shadowDSV = dagAtlas.dsv.Get();
                REQUIRE(dagB.RenderCascade(desc, &sd));
                CHECK(sd.overflowFlags == 0u);
                const auto fd = flatAtlas.Read(ctx);
                const auto dd = dagAtlas.Read(ctx);
                std::uint64_t fCov = 0u, dCov = 0u;
                for (UINT y = 0; y < kQuadSize; ++y) {
                    for (UINT x = 0; x < kQuadSize; ++x) {
                        if (At(fd, x, y) < 1.0f) ++fCov;
                        if (At(dd, x, y) < 1.0f) ++dCov;
                    }
                }
                REQUIRE(fCov > 2000u);
                CHECK(dCov * 100u >= fCov * 90u);
            }
        }
    }

    // ---- M4: activeInstanceIndices keeps group/cluster frustum culling active while matching depth bit-exact ----
    {
        // Combine 4 curved spheres into ONE single mesh spanning X=[-750, +750] so the DAG cannot collapse
        // coplanar faces into 1 cluster: half the clusters lie inside the cascade centered at X=-500, half outside.
        ShadowMeshData multiHill{};
        const ShadowMeshData unitSphere = MakeSphereShadowMesh(20, 14);
        for (int k = 0; k < 4; ++k) {
            const float ox = -600.0f + static_cast<float>(k) * 400.0f;
            const auto vBase = static_cast<std::uint32_t>(multiHill.vertices.size());
            for (ShadowVertex sv : unitSphere.vertices) {
                sv.x = sv.x * 120.0f + ox;
                sv.y = sv.y * 120.0f;
                sv.z = sv.z * 120.0f;
                multiHill.vertices.push_back(sv);
            }
            for (std::uint32_t idx : unitSphere.indices) {
                multiHill.indices.push_back(vBase + idx);
            }
        }
        multiHill.localSphere = { 0.0f, 0.0f, 0.0f, 750.0f };
        std::vector<ShadowMeshData> meshes{ multiHill };
        Xform xw{};
        xw.tx = 0.0; xw.ty = 0.0; xw.tz = 200.0;
        xw.sx = xw.sy = xw.sz = 1.0f;
        std::vector<ShadowInstanceData> instances{ MakeInstance(0u, meshes[0], xw) };
        const std::vector<std::uint32_t> active{ 0u };

        ShadowCascadeBatcher dagB;
        InitBatcherOrFail(g, dagB);
        std::string err;
        REQUIRE(dagB.UploadSceneWithDag(meshes, instances, &err));

        const auto cs = MakeCascade({ -500.0, 0.0, 200.0 }, { 0.0f, 0.0f, -1.0f }, 512.0f, 1024.0f, 1.0f, 2048.0f, { 0.0, 0.0, 0.0 });
        auto dClip = MakeDesc(cs, 0u, 0u, flatAtlas.dsv.Get(), nullptr);
        dClip.activeInstanceIndices = active;
        dClip.hasClipPlanes = true;
        dClip.errorTexels = 0.25f;
        auto dNoClip = MakeDesc(cs, 0u, 0u, dagAtlas.dsv.Get(), nullptr);
        dNoClip.activeInstanceIndices = active;
        dNoClip.hasClipPlanes = false;
        dNoClip.errorTexels = 0.25f;

        flatAtlas.Clear(ctx);
        dagAtlas.Clear(ctx);
        ShadowCascadeStats sClip{}, sNoClip{};
        REQUIRE(dagB.RenderCascade(dClip, &sClip));
        REQUIRE(dagB.RenderCascade(dNoClip, &sNoClip));
        CHECK(sClip.valid);
        CHECK(sNoClip.valid);
        CHECK(sClip.opaqueChunks > 0u);
        CHECK(sClip.opaqueChunks < sNoClip.opaqueChunks); // out-of-cascade clusters were culled!

        const auto d1 = flatAtlas.Read(ctx);
        const auto d2 = dagAtlas.Read(ctx);
        std::uint64_t cov = 0u, diffs = 0u;
        for (UINT y = 0; y < kQuadSize; ++y) {
            for (UINT x = 0; x < kQuadSize; ++x) {
                if (At(d1, x, y) < 1.0f) ++cov;
                if (At(d1, x, y) != At(d2, x, y)) ++diffs;
            }
        }
        CHECK(cov > 10000u);
        CHECK(diffs == 0u);
    }

    // ---- M2 + L3: Failed UploadDagScene preserves previous flat scene; GPU overflow zeros all draws ----
    {
        std::vector<ShadowMeshData> meshes{ MakeSphereShadowMesh(24, 16) };
        Xform xf{};
        xf.tx = 0.0; xf.ty = 0.0; xf.tz = 200.0;
        xf.sx = xf.sy = xf.sz = 80.0f;
        std::vector<ShadowInstanceData> instances{ MakeInstance(0u, meshes[0], xf) };

        ShadowCascadeBatcher batcher;
        InitBatcherOrFail(g, batcher);
        std::string err;
        REQUIRE(batcher.UploadScene(meshes, instances, &err));
        REQUIRE(batcher.HasScene());
        REQUIRE_FALSE(batcher.IsDagMode());

        // Invalid UploadDagScene must fail WITHOUT clearing the previously uploaded flat scene (L3).
        ShadowDagInstanceData badInst{};
        badInst.assetIndex = 999u;
        SnanAsset dummyAsset;
        REQUIRE(ShadowCascadeBatcher::BuildShadowDagFromMesh(meshes[0], dummyAsset, &err));
        const std::vector<SnanAsset> oneAsset{ dummyAsset };
        const std::vector<std::vector<std::uint32_t>> oneSlice{ { 0u } };
        const std::vector<ShadowDagInstanceData> badInsts{ badInst };
        CHECK_FALSE(batcher.UploadDagScene(oneAsset, oneSlice, badInsts, &err));
        CHECK(batcher.HasScene());
        CHECK_FALSE(batcher.IsDagMode());

        // Forced GPU fine-cut triangle overflow must trigger on-GPU coarse root fallback (bit 3 = 8u) and keep shadows!
        {
            std::vector<ShadowMeshData> hiMeshes{ MakeSphereShadowMesh(48, 32) }; // ~3,000 LOD0 tris -> multi-level DAG with small root
            std::vector<ShadowInstanceData> manyInsts;
            for (int k = 0; k < 12; ++k) {
                Xform xm{};
                xm.tx = -300.0 + (k % 4) * 200.0;
                xm.ty = -200.0 + (k / 4) * 200.0;
                xm.tz = 200.0;
                xm.sx = xm.sy = xm.sz = 70.0f;
                manyInsts.push_back(MakeInstance(0u, hiMeshes[0], xm));
            }
            const auto cs = MakeCascade({ 0.0, 0.0, 200.0 }, { 0.0f, 0.0f, -1.0f }, 1024.0f, 1024.0f, 1.0f, 2048.0f, { 0.0, 0.0, 0.0 });
            // First measure normal fine-cut tris so we pick an exact tight cap between root tris and fine tris.
            batcher.SetDagCapacityOverrideForTests(0u, 0u, 0u);
            REQUIRE(batcher.UploadSceneWithDag(hiMeshes, manyInsts, &err));
            auto dFine = MakeDesc(cs, 0u, 0u, flatAtlas.dsv.Get(), nullptr);
            dFine.errorTexels = 0.25f;
            flatAtlas.Clear(ctx);
            ShadowCascadeStats sFine{};
            REQUIRE(batcher.RenderCascade(dFine, &sFine));
            REQUIRE(sFine.valid);
            REQUIRE(sFine.overflowFlags == 0u);
            REQUIRE(sFine.opaqueTris > 8000u);

            // Set cap to 6000 tris: fine cut (>8000 tris) overflows, coarse root cut (~12 * ~200 = ~2400 tris) fits!
            batcher.SetDagCapacityOverrideForTests(0u, 0u, 6000u);
            REQUIRE(batcher.UploadSceneWithDag(hiMeshes, manyInsts, &err));
            auto dFb = MakeDesc(cs, 0u, 0u, dagAtlas.dsv.Get(), nullptr);
            dFb.errorTexels = 0.25f;
            dagAtlas.Clear(ctx);
            ShadowCascadeStats sFb{};
            REQUIRE(batcher.RenderCascade(dFb, &sFb));
            CHECK(sFb.valid);
            CHECK(sFb.overflowFlags == 8u); // bit 3 = coarse root-only fallback succeeded!
            CHECK(sFb.opaqueTris > 0u);
            CHECK(sFb.opaqueTris < sFine.opaqueTris);
            const auto fbDepth = dagAtlas.Read(ctx);
            std::uint64_t fbCov = 0u;
            for (UINT y = 0; y < kQuadSize; ++y)
                for (UINT x = 0; x < kQuadSize; ++x)
                    if (At(fbDepth, x, y) < 1.0f) ++fbCov;
            CHECK(fbCov > 50000u);
        }

        // Forced GPU overflow where even root-only cannot fit (survivorCap=1 for 12 instances) must zero all draws (M2).
        {
            std::vector<ShadowInstanceData> manyInsts;
            for (int k = 0; k < 12; ++k) {
                Xform xm{};
                xm.tx = -300.0 + (k % 4) * 200.0;
                xm.ty = -200.0 + (k / 4) * 200.0;
                xm.tz = 200.0;
                xm.sx = xm.sy = xm.sz = 70.0f;
                manyInsts.push_back(MakeInstance(0u, meshes[0], xm));
            }
            batcher.SetDagCapacityOverrideForTests(0u, 1u, 0u);
            REQUIRE(batcher.UploadSceneWithDag(meshes, manyInsts, &err));
            const auto cs = MakeCascade({ 0.0, 0.0, 200.0 }, { 0.0f, 0.0f, -1.0f }, 1024.0f, 1024.0f, 1.0f, 2048.0f, { 0.0, 0.0, 0.0 });
            auto dOvf = MakeDesc(cs, 0u, 0u, dagAtlas.dsv.Get(), nullptr);
            dOvf.errorTexels = 0.25f;
            dagAtlas.Clear(ctx);
            ShadowCascadeStats sOvf{};
            REQUIRE(batcher.RenderCascade(dOvf, &sOvf));
            CHECK(sOvf.valid);
            CHECK((sOvf.overflowFlags & 7u) != 0u);
            const auto ovfDepth = dagAtlas.Read(ctx);
            std::uint64_t written = 0u;
            for (UINT y = 0; y < kQuadSize; ++y) {
                for (UINT x = 0; x < kQuadSize; ++x) {
                    if (At(ovfDepth, x, y) < 1.0f) ++written;
                }
            }
            CHECK(written == 0u);
            batcher.SetDagCapacityOverrideForTests(0u, 0u, 0u);
        }
    }

    // ---- HIGH-1 & HIGH-2: Solitude-scale upload (~1,777 assets, 3,600 instances, >14M LOD0 tris) is O(N) fast and never rejected ----
    {
        ShadowMeshData sphereMesh = MakeSphereShadowMesh(48, 42); // ~4,000 LOD0 tris
        SnanAsset protoAsset;
        std::string err;
        REQUIRE(ShadowCascadeBatcher::BuildShadowDagFromMesh(sphereMesh, protoAsset, &err));
        auto sharedProto = std::make_shared<const SnanAsset>(std::move(protoAsset));

        constexpr std::size_t kAssetCount = 1777u;
        constexpr std::size_t kInstCount = 3600u; // 3,600 * ~3,936 = ~14.17M LOD0 instanced tris (Solitude 1204 scale!)
        std::vector<std::shared_ptr<const SnanAsset>> assetPtrs(kAssetCount, sharedProto);
        std::vector<std::vector<std::uint32_t>> slices(kAssetCount, std::vector<std::uint32_t>{ 0u });
        std::vector<ShadowDagInstanceData> bigInsts(kInstCount);
        for (std::size_t i = 0; i < kInstCount; ++i) {
            auto& di = bigInsts[i];
            di.assetIndex = static_cast<std::uint32_t>(i % kAssetCount);
            di.worldRow0 = { 40.f, 0.f, 0.f, static_cast<float>((i % 60) * 150) - 4500.f };
            di.worldRow1 = { 0.f, 40.f, 0.f, static_cast<float>((i / 60) * 150) - 4500.f };
            di.worldRow2 = { 0.f, 0.f, 40.f, 200.f };
            di.maxScale = 40.f;
        }

        ShadowCascadeBatcher bigBatcher;
        InitBatcherOrFail(g, bigBatcher);
        REQUIRE(bigBatcher.PrewarmDagShaders(&err));

        const auto t0 = std::chrono::steady_clock::now();
        auto prepared = ShadowCascadeBatcher::PrepareDagSceneCpu(assetPtrs, slices, bigInsts, &err);
        const auto t1 = std::chrono::steady_clock::now();
        REQUIRE(prepared != nullptr);
        REQUIRE(bigBatcher.UploadPreparedDagScene(*prepared, &err));
        const auto t2 = std::chrono::steady_clock::now();

        const double prepMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double uploadMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::printf("[m1-scale] %zu assets / %zu instances (~14.2M LOD0 tris): cpu_prepare=%.1f ms, gpu_upload=%.1f ms\n",
            kAssetCount, kInstCount, prepMs, uploadMs);
        CHECK(bigBatcher.IsDagMode());
        CHECK(bigBatcher.MeshCount() == kAssetCount);
        CHECK(bigBatcher.InstanceCount() == kInstCount);
        CHECK(prepMs < 1500.0);
        CHECK(uploadMs < 500.0);
        bigBatcher.Shutdown();
    }

    RequireCleanDebugLayer(g, "m1-shadow-dag-regressions");
}

// =================================================================================================
// Track A M2: SW Micro-Tri Shadow Depth Rasterizer + VSM-Lite Dirty-Page Static Shadow Page Cache
// =================================================================================================
TEST_CASE("ShadowCascadeBatcher M2 SW micro-tri shadow raster & VSM-Lite dirty-page cache parity",
    "[stage3a][gpu][shadow-m2]")
{
    Gpu g = MakeGpu();
    ID3D11Device* dev = g.device.Get();
    ID3D11DeviceContext* ctx = g.ctx.Get();

    // 2-slice 64x64 diffuse atlas: slice 0 opaque white, slice 1 crisp checkerboard alpha cutout.
    std::vector<std::uint32_t> slice0(64u * 64u, 0xFFFFFFFFu);
    std::vector<std::uint32_t> slice1(64u * 64u, 0x00FFFFFFu);
    for (UINT y = 0; y < 64u; ++y)
        for (UINT x = 0; x < 64u; ++x)
            slice1[y * 64u + x] = ((x < 32u) == (y < 32u)) ? 0xFFFFFFFFu : 0x00FFFFFFu;
    D3D11_TEXTURE2D_DESC atd{};
    atd.Width = atd.Height = 64u;
    atd.MipLevels = 1u;
    atd.ArraySize = 2u;
    atd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    atd.SampleDesc.Count = 1u;
    atd.Usage = D3D11_USAGE_IMMUTABLE;
    atd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const D3D11_SUBRESOURCE_DATA init[2] = { { slice0.data(), 64u * 4u, 0u }, { slice1.data(), 64u * 4u, 0u } };
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&atd, init, atlasTex.GetAddressOf())));
    D3D11_SHADER_RESOURCE_VIEW_DESC asd{};
    asd.Format = atd.Format;
    asd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    asd.Texture2DArray.MipLevels = 1u;
    asd.Texture2DArray.ArraySize = 2u;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(atlasTex.Get(), &asd, atlasSrv.GetAddressOf())));

    // Build a varied scene with small far-cascade clusters (routed to SW), large clusters, double-sided, and cutout.
    std::vector<ShadowMeshData> meshes;
    meshes.push_back(MakeSphereShadowMesh(32, 24)); // opaque sphere
    meshes.push_back(MakeBoxMesh(4, true));          // double-sided box
    ShadowMeshData cutout = MakeQuadMesh();
    cutout.isAlphaTest = true;
    cutout.diffuseAtlasSlice = 1u;
    cutout.alphaThreshold = 0.5f;
    meshes.push_back(cutout);

    std::vector<ShadowInstanceData> instances;
    // Grid of opaque & double-sided casters spanning C0..C3 so C1/C2/C3 have dense small clusters for SW routing.
    for (int gy = -2; gy <= 2; ++gy) {
        for (int gx = -2; gx <= 2; ++gx) {
            Xform x{};
            x.tx = gx * 420.0;
            x.ty = gy * 420.0;
            x.tz = 200.0 + ((gx + gy) & 1) * 60.0;
            x.sx = x.sy = x.sz = ((gx + gy) % 3 == 0) ? 35.0f : 65.0f;
            const std::uint32_t mIdx = ((gx == 1 && gy == 1) || (gx == -1 && gy == 0)) ? 1u : 0u;
            instances.push_back(MakeInstance(mIdx, meshes[mIdx], x));
        }
    }
    // Alpha-tested cutout quad
    {
        Xform xq{};
        xq.tx = -160.0; xq.ty = 260.0; xq.tz = 220.0;
        xq.sx = xq.sy = 180.0f; xq.sz = 1.0f;
        instances.push_back(MakeInstance(2u, meshes[2], xq));
    }

    ShadowCascadeBatcher refBatcher, testBatcher;
    InitBatcherOrFail(g, refBatcher);
    InitBatcherOrFail(g, testBatcher);
    refBatcher.SetDiffuseAtlas(atlasSrv.Get());
    testBatcher.SetDiffuseAtlas(atlasSrv.Get());

    std::string err;
    REQUIRE(refBatcher.UploadSceneWithDag(meshes, instances, &err));
    REQUIRE(testBatcher.UploadSceneWithDag(meshes, instances, &err));

    Atlas refAtlas, testAtlas;
    refAtlas.Create(dev);
    testAtlas.Create(dev);

    // Helper: texel-snapped directional cascade matching Skyrim / snan_replay CSM texel stabilization.
    auto makeSnappedDesc = [&](std::uint32_t ci, float width, XMFLOAT3 cam, XMFLOAT3 lightDirIn,
                               ID3D11DepthStencilView* dsv, ID3D11RasterizerState* rs, ID3D11DepthStencilState* dss,
                               bool reverseZ = false, bool stabilizeZ = true, bool snapXY = true) {
        const XMVECTOR lightDir = XMVector3Normalize(XMLoadFloat3(&lightDirIn));
        const XMVECTOR up = std::abs(lightDirIn.z) > 0.98f ? XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f)
                                                           : XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
        const float texel = width / static_cast<float>(kQuadSize);
        const XMMATRIX lightBasis = XMMatrixLookAtLH(XMVectorScale(lightDir, -2048.0f), XMVectorZero(), up);
        const XMVECTOR camLS = XMVector3TransformCoord(XMLoadFloat3(&cam), lightBasis);
        const float snapX = snapXY ? (XMVectorGetX(camLS) - std::floor(XMVectorGetX(camLS) / texel) * texel) : 0.0f;
        const float snapY = snapXY ? (XMVectorGetY(camLS) - std::floor(XMVectorGetY(camLS) / texel) * texel) : 0.0f;
        const float snapZ = stabilizeZ ? XMVectorGetZ(XMVector3TransformNormal(XMLoadFloat3(&cam), lightBasis)) : 0.0f;
        const XMMATRIX viewRel = XMMatrixMultiply(lightBasis, XMMatrixTranslation(snapX, snapY, snapZ));
        const XMMATRIX proj = reverseZ ? XMMatrixOrthographicLH(width, width, 4096.0f, 1.0f)
                                       : XMMatrixOrthographicLH(width, width, 1.0f, 4096.0f);
        XMFLOAT4X4 vpRel{};
        XMStoreFloat4x4(&vpRel, XMMatrixMultiply(viewRel, proj));

        ShadowCascadeDesc d{};
        d.cascadeIndex = ci;
        d.viewProjRel = vpRel;
        d.posAdjust = cam;
        d.clampedPancake = !reverseZ;
        d.hasClipPlanes = true;
        auto makePlane = [&](float nx, float ny, float nz, float dRel) {
            const float len = std::hypot(nx, ny, nz);
            const float dWorld = dRel - (nx * cam.x + ny * cam.y + nz * cam.z);
            return XMFLOAT4{ nx / len, ny / len, nz / len, dWorld / len };
        };
        d.clipPlanes[0] = { 0.0f, 0.0f, 0.0f, 1.0f };
        d.clipPlanes[1] = makePlane(vpRel._14 - vpRel._13, vpRel._24 - vpRel._23, vpRel._34 - vpRel._33, vpRel._44 - vpRel._43);
        d.clipPlanes[2] = makePlane(vpRel._14 + vpRel._11, vpRel._24 + vpRel._21, vpRel._34 + vpRel._31, vpRel._44 + vpRel._41);
        d.clipPlanes[3] = makePlane(vpRel._14 - vpRel._11, vpRel._24 - vpRel._21, vpRel._34 - vpRel._31, vpRel._44 - vpRel._41);
        d.clipPlanes[4] = makePlane(vpRel._14 - vpRel._12, vpRel._24 - vpRel._22, vpRel._34 - vpRel._32, vpRel._44 - vpRel._42);
        d.clipPlanes[5] = makePlane(vpRel._14 + vpRel._12, vpRel._24 + vpRel._22, vpRel._34 + vpRel._32, vpRel._44 + vpRel._42);
        d.viewport = QuadrantViewport(ci);
        d.scissorRect = QuadrantRect(ci);
        d.shadowDSV = dsv;
        d.liveCascadeRS = rs;
        d.liveCascadeDSS = dss;
        d.errorTexels = 1.0f;
        return d;
    };

    // ---- 1. M2A: SW Micro-Tri Shadow Raster parity vs HW-only DAG (with realistic DepthBias + SlopeScaledDepthBias) ----
    {
        const auto biasRs = MakeLiveRS(dev, 16, 0.01f, 2.0f, FALSE, TRUE);
        refAtlas.Clear(ctx);
        testAtlas.Clear(ctx);
        const std::array<float, 4> widths{ 1024.0f, 3072.0f, 8192.0f, 20480.0f };
        const XMFLOAT3 sunDir{ -0.25f, 0.15f, -0.95f };
        std::uint32_t totalSwChunks = 0u, totalSwTris = 0u;
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            auto dRef = makeSnappedDesc(ci, widths[ci], { 0.0f, 0.0f, 200.0f }, sunDir, refAtlas.dsv.Get(), biasRs.Get(), nullptr);
            auto dSw = makeSnappedDesc(ci, widths[ci], { 0.0f, 0.0f, 200.0f }, sunDir, testAtlas.dsv.Get(), biasRs.Get(), nullptr);
            dSw.enableSwRaster = true;
            dSw.swMaxClusterExtentPx = 32.0f;
            ShadowCascadeStats sRef{}, sSw{};
            REQUIRE(refBatcher.RenderCascade(dRef, &sRef));
            REQUIRE(testBatcher.RenderCascade(dSw, &sSw));
            REQUIRE(sRef.valid);
            REQUIRE(sSw.valid);
            REQUIRE(sSw.overflowFlags == 0u);
            totalSwChunks += sSw.swChunks;
            totalSwTris += sSw.swTris;
        }
        CHECK(totalSwChunks > 20u);
        CHECK(totalSwTris > 1000u);

        const auto refD = refAtlas.Read(ctx);
        const auto swD = testAtlas.Read(ctx);
        std::uint32_t interiorChecked = 0u, interiorHoles = 0u, depthOutliers = 0u, exteriorPhantoms = 0u;
        for (std::uint32_t q = 0; q < 4u; ++q) {
            const UINT ox = (q & 1u) * kQuadSize;
            const UINT oy = (q >> 1u) * kQuadSize;
            for (UINT y = 2u; y + 2u < kQuadSize; ++y) {
                for (UINT x = 2u; x + 2u < kQuadSize; ++x) {
                    const float rz = At(refD, ox + x, oy + y);
                    const float sz = At(swD, ox + x, oy + y);
                    bool allShadowed = true, allClear = true;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const float nz = At(refD, static_cast<UINT>(int(ox + x) + dx), static_cast<UINT>(int(oy + y) + dy));
                            if (nz >= 1.0f) allShadowed = false;
                            if (nz < 1.0f) allClear = false;
                        }
                    }
                    if (allShadowed) {
                        ++interiorChecked;
                        if (sz >= 1.0f) ++interiorHoles;
                        else if (std::fabs(sz - rz) > 0.005f) ++depthOutliers;
                    } else if (allClear) {
                        if (sz < 1.0f) ++exteriorPhantoms;
                    }
                }
            }
        }
        CHECK(interiorChecked > 50000u);
        CHECK(interiorHoles == 0u);
        CHECK(depthOutliers == 0u);
        CHECK(exteriorPhantoms == 0u);
    }

    // ---- 2. M2A Reverse-Z SW parity ----
    {
        D3D11_DEPTH_STENCIL_DESC revDesc{};
        revDesc.DepthEnable = TRUE;
        revDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        revDesc.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
        ComPtr<ID3D11DepthStencilState> revDss;
        REQUIRE(SUCCEEDED(dev->CreateDepthStencilState(&revDesc, revDss.GetAddressOf())));
        ctx->ClearDepthStencilView(refAtlas.dsv.Get(), D3D11_CLEAR_DEPTH, 0.0f, 0);
        ctx->ClearDepthStencilView(testAtlas.dsv.Get(), D3D11_CLEAR_DEPTH, 0.0f, 0);
        auto dRef = makeSnappedDesc(2u, 8192.0f, { 0.0f, 0.0f, 200.0f }, { -0.25f, 0.15f, -0.95f }, refAtlas.dsv.Get(), nullptr, revDss.Get(), true);
        auto dSw = makeSnappedDesc(2u, 8192.0f, { 0.0f, 0.0f, 200.0f }, { -0.25f, 0.15f, -0.95f }, testAtlas.dsv.Get(), nullptr, revDss.Get(), true);
        dSw.enableSwRaster = true;
        dSw.swMaxClusterExtentPx = 32.0f;
        ShadowCascadeStats sRef{}, sSw{};
        REQUIRE(refBatcher.RenderCascade(dRef, &sRef));
        REQUIRE(testBatcher.RenderCascade(dSw, &sSw));
        CHECK(sSw.swChunks > 0u);
        const auto refD = refAtlas.Read(ctx);
        const auto swD = testAtlas.Read(ctx);
        std::uint32_t revChecked = 0u, revHoles = 0u, revOutliers = 0u;
        const UINT ox = 0u, oy = kQuadSize;
        for (UINT y = 2u; y + 2u < kQuadSize; ++y) {
            for (UINT x = 2u; x + 2u < kQuadSize; ++x) {
                bool allShadowed = true;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        if (At(refD, static_cast<UINT>(int(ox + x) + dx), static_cast<UINT>(int(oy + y) + dy)) <= 0.0f)
                            allShadowed = false;
                if (allShadowed) {
                    ++revChecked;
                    const float rz = At(refD, ox + x, oy + y);
                    const float sz = At(swD, ox + x, oy + y);
                    if (sz <= 0.0f) ++revHoles;
                    else if (std::fabs(sz - rz) > 0.005f) ++revOutliers;
                }
            }
        }
        CHECK(revChecked > 2000u);
        CHECK(revHoles == 0u);
        CHECK(revOutliers == 0u);
    }

    // ---- 3. M2B: VSM-Lite Dirty-Page Cache (cold -> stationary hit -> diagonal pan -> eviction -> sun turn -> SW+VSM) ----
    {
        testBatcher.InvalidateVsmCache();
        const std::array<float, 4> widths{ 1024.0f, 3072.0f, 8192.0f, 20480.0f };
        const XMFLOAT3 sunDir{ -0.25f, 0.15f, -0.95f };
        const XMFLOAT3 cam0{ 0.0f, 0.0f, 200.0f };

        auto checkExactAtlasParity = [&](const std::vector<float>& refD, const std::vector<float>& vsmD, float tol) {
            std::uint32_t shadowed = 0u, interiorHoles = 0u, exteriorPhantoms = 0u, outliers = 0u, edgeTies = 0u;
            for (std::uint32_t q = 0; q < 4u; ++q) {
                const UINT ox = (q & 1u) * kQuadSize;
                const UINT oy = (q >> 1u) * kQuadSize;
                for (UINT y = 1u; y + 1u < kQuadSize; ++y) {
                    for (UINT x = 1u; x + 1u < kQuadSize; ++x) {
                        const float rz = At(refD, ox + x, oy + y);
                        const float vz = At(vsmD, ox + x, oy + y);
                        const bool refHit = (rz < 1.0f);
                        const bool vsmHit = (vz < 1.0f);
                        if (refHit) {
                            ++shadowed;
                        }
                        if (refHit && vsmHit) {
                            if (std::fabs(vz - rz) > tol) ++outliers;
                        } else if (refHit != vsmHit) {
                            // Distinguish true interior hole / exterior phantom from 1-ULP posAdjust silhouette ties.
                            bool allSame = true;
                            for (int dy = -1; dy <= 1 && allSame; ++dy) {
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const bool nHit = At(refD, static_cast<UINT>(int(ox + x) + dx),
                                                         static_cast<UINT>(int(oy + y) + dy)) < 1.0f;
                                    if (nHit != refHit) { allSame = false; break; }
                                }
                            }
                            if (allSame) {
                                if (refHit) ++interiorHoles;
                                else ++exteriorPhantoms;
                            } else {
                                ++edgeTies;
                            }
                        }
                    }
                }
            }
            CHECK(shadowed > 50000u);
            CHECK(interiorHoles == 0u);
            CHECK(exteriorPhantoms == 0u);
            CHECK(outliers == 0u);
            CHECK(edgeTies <= 8u);
        };

        // 3a. Cold frame (all 256 pages dirty per cascade) -> exact bit-for-bit parity vs non-VSM.
        refAtlas.Clear(ctx);
        testAtlas.Clear(ctx);
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            auto dRef = makeSnappedDesc(ci, widths[ci], cam0, sunDir, refAtlas.dsv.Get(), nullptr, nullptr);
            auto dVsm = makeSnappedDesc(ci, widths[ci], cam0, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsm.enableVsmPageCache = true;
            ShadowCascadeStats sVsm{};
            REQUIRE(refBatcher.RenderCascade(dRef, nullptr));
            REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
            CHECK(sVsm.valid);
            CHECK(sVsm.vsmDirtyPages == 256u);
            CHECK(sVsm.vsmCachedPages == 0u);
            CHECK_FALSE(sVsm.vsmCacheHit);
        }
        checkExactAtlasParity(refAtlas.Read(ctx), testAtlas.Read(ctx), 1e-4f);

        // 3b. Stationary frame -> 0 dirty pages, 256 cached, vsmCacheHit=true, 1 draw, exact 0 diff!
        testAtlas.Clear(ctx);
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            auto dVsm = makeSnappedDesc(ci, widths[ci], cam0, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsm.enableVsmPageCache = true;
            ShadowCascadeStats sVsm{};
            REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
            CHECK(sVsm.valid);
            CHECK(sVsm.vsmDirtyPages == 0u);
            CHECK(sVsm.vsmCachedPages == 256u);
            CHECK(sVsm.vsmCacheHit);
            CHECK(sVsm.indirectDraws == 1u);
        }
        checkExactAtlasParity(refAtlas.Read(ctx), testAtlas.Read(ctx), 1e-4f);

        // 3c. Diagonal pan under slanted sun across 6 frames: partial dirty pages (L-strip), 0 seams, 0 flicker!
        for (int step = 1; step <= 6; ++step) {
            const XMFLOAT3 camP{ cam0.x + step * 40.0f, cam0.y + step * 24.0f, cam0.z };
            refAtlas.Clear(ctx);
            testAtlas.Clear(ctx);
            std::uint32_t sumDirty = 0u, sumCached = 0u;
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                auto dRef = makeSnappedDesc(ci, widths[ci], camP, sunDir, refAtlas.dsv.Get(), nullptr, nullptr);
                auto dVsm = makeSnappedDesc(ci, widths[ci], camP, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
                dVsm.enableVsmPageCache = true;
                ShadowCascadeStats sVsm{};
                REQUIRE(refBatcher.RenderCascade(dRef, nullptr));
                REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
                CHECK(sVsm.valid);
                CHECK(sVsm.vsmDirtyPages < 256u);
                CHECK(sVsm.vsmCachedPages > 0u);
                sumDirty += sVsm.vsmDirtyPages;
                sumCached += sVsm.vsmCachedPages;
            }
            CHECK(sumDirty > 0u);
            CHECK(sumCached > 700u);
            // Allow 1e-4f depth delta for shiftZ float accumulation over 6 consecutive pans; 0 coverage seams!
            checkExactAtlasParity(refAtlas.Read(ctx), testAtlas.Read(ctx), 1e-4f);
        }

        // 3d. Localized caster eviction -> dirties only pages overlapping the evicted caster, zero stale shadow!
        const XMFLOAT3 camStay{ cam0.x + 240.0f, cam0.y + 144.0f, cam0.z };
        REQUIRE(refBatcher.SetInstanceHidden(12u, true));  // center sphere at (0, 0, 200)
        REQUIRE(testBatcher.SetInstanceHidden(12u, true));
        refAtlas.Clear(ctx);
        testAtlas.Clear(ctx);
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            auto dRef = makeSnappedDesc(ci, widths[ci], camStay, sunDir, refAtlas.dsv.Get(), nullptr, nullptr);
            auto dVsm = makeSnappedDesc(ci, widths[ci], camStay, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsm.enableVsmPageCache = true;
            ShadowCascadeStats sVsm{};
            REQUIRE(refBatcher.RenderCascade(dRef, nullptr));
            REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
            CHECK(sVsm.valid);
            CHECK(sVsm.vsmDirtyPages > 0u);
            CHECK(sVsm.vsmDirtyPages < 64u); // strictly localized dirty pages!
            CHECK(sVsm.vsmCachedPages > 192u);
        }
        checkExactAtlasParity(refAtlas.Read(ctx), testAtlas.Read(ctx), 1e-4f);

        // 3e. Sun rotation -> direct-to-atlas bypass (0 VSM composite overhead while moving), zero stale shadows!
        const XMFLOAT3 rotatedSun{ -0.45f, 0.35f, -0.82f };
        refAtlas.Clear(ctx);
        testAtlas.Clear(ctx);
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            auto dRef = makeSnappedDesc(ci, widths[ci], camStay, rotatedSun, refAtlas.dsv.Get(), nullptr, nullptr);
            auto dVsm = makeSnappedDesc(ci, widths[ci], camStay, rotatedSun, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsm.enableVsmPageCache = true;
            ShadowCascadeStats sVsm{};
            REQUIRE(refBatcher.RenderCascade(dRef, nullptr));
            REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
            CHECK(sVsm.vsmDirtyPages == 256u);
            CHECK(sVsm.vsmCachedPages == 0u);
            CHECK(sVsm.indirectDraws == 3u); // direct-to-atlas bypass: no VSM composite pass while sun rotates!
        }
        checkExactAtlasParity(refAtlas.Read(ctx), testAtlas.Read(ctx), 1e-4f);

        // Once the sun settles at rotatedSun, next frame repopulates cache and the following frame is a 100% hit!
        testAtlas.Clear(ctx);
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            auto dVsm = makeSnappedDesc(ci, widths[ci], camStay, rotatedSun, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsm.enableVsmPageCache = true;
            ShadowCascadeStats sVsm{};
            REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
            CHECK(sVsm.vsmDirtyPages == 256u);
            CHECK_FALSE(sVsm.vsmCacheHit);
        }
        testAtlas.Clear(ctx);
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            auto dVsm = makeSnappedDesc(ci, widths[ci], camStay, rotatedSun, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsm.enableVsmPageCache = true;
            ShadowCascadeStats sVsm{};
            REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
            CHECK(sVsm.vsmDirtyPages == 0u);
            CHECK(sVsm.vsmCachedPages == 256u);
            CHECK(sVsm.vsmCacheHit);
            CHECK(sVsm.indirectDraws == 1u);
        }
        checkExactAtlasParity(refAtlas.Read(ctx), testAtlas.Read(ctx), 1e-4f);

        // 3f. Combined SW + VSM + Dynamic Caster Preservation (pre-existing closer depth in shadowDSV stays untouched!)
        // Pre-fill shadowDSV quadrant 0 with a close dynamic caster depth (0.05f), verify VSM composite keeps it!
        testBatcher.InvalidateVsmCache();
        for (int frame = 0; frame < 2; ++frame) {
            const XMFLOAT3 camC = frame == 0 ? camStay : XMFLOAT3{ camStay.x + 32.0f, camStay.y, camStay.z };
            // Clear whole atlas to 1.0, then stamp a close dynamic depth (0.05) on quadrant 0 by drawing a tiny rect
            // via ClearDepthStencilView (we clear quadrant 0 to 0.05 on a second DSV? Even simpler: clear atlas to 0.05
            // and check no static caster at z~0.5 overwrites 0.05!).
            ctx->ClearDepthStencilView(testAtlas.dsv.Get(), D3D11_CLEAR_DEPTH, 0.05f, 0);
            auto dComb = makeSnappedDesc(0u, widths[0], camC, rotatedSun, testAtlas.dsv.Get(), nullptr, nullptr);
            dComb.enableSwRaster = true;
            dComb.swMaxClusterExtentPx = 32.0f;
            dComb.enableVsmPageCache = true;
            ShadowCascadeStats sComb{};
            REQUIRE(testBatcher.RenderCascade(dComb, &sComb));
            CHECK(sComb.valid);
            CHECK(sComb.overflowFlags == 0u);
            if (frame == 1) {
                CHECK(sComb.vsmDirtyPages > 0u);
                CHECK(sComb.vsmDirtyPages < 256u);
            }
            const auto dsvAfter = testAtlas.Read(ctx);
            std::uint32_t clobbered = 0u;
            for (UINT y = 0; y < kQuadSize; ++y)
                for (UINT x = 0; x < kQuadSize; ++x)
                    if (At(dsvAfter, x, y) > 0.05001f) ++clobbered;
            CHECK(clobbered == 0u); // closer dynamic caster depth was NEVER clobbered!
        }

        // ---- 3g. Opus H1 regression: slow timescale-20 sun rotation over 200 frames on ALL 4 cascades ----
        // Per-frame azimuth step = 0.00003 rad (~0.0017 deg/frame, realistic timescale 20 @ 60 FPS).
        // Immutable anchor bounds total accumulated error strictly < 0.05 px across all cascade widths (1024..20480)!
        testBatcher.InvalidateVsmCache();
        {
            const XMFLOAT3 sunBase{ -0.25f, 0.15f, -0.95f };
            std::array<std::uint32_t, 4> redraws{};
            for (int f = 0; f < 200; ++f) {
                const float ang = static_cast<float>(f) * 0.00003f;
                const float ca = std::cos(ang), sa = std::sin(ang);
                const XMFLOAT3 sunF{ sunBase.x * ca - sunBase.y * sa, sunBase.x * sa + sunBase.y * ca, sunBase.z };
                for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                    auto dVsm = makeSnappedDesc(ci, widths[ci], cam0, sunF, testAtlas.dsv.Get(), nullptr, nullptr, false, true, false);
                    dVsm.enableVsmPageCache = true;
                    ShadowCascadeStats sVsm{};
                    REQUIRE(testBatcher.RenderCascade(dVsm, &sVsm));
                    if (sVsm.vsmDirtyPages == 256u) {
                        ++redraws[ci];
                    }
                }
            }
            // Every cascade (including C3 at 20480u!) MUST detect accumulated slow sun rotation many times over 200 frames.
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                CHECK(redraws[ci] >= 20u);
            }
            // Final frame at f=199 must match fresh render with 0 holes, 0 phantoms, 0 depth outliers!
            const float angLast = 199.0f * 0.00003f;
            const XMFLOAT3 sunLast{ sunBase.x * std::cos(angLast) - sunBase.y * std::sin(angLast),
                                    sunBase.x * std::sin(angLast) + sunBase.y * std::cos(angLast), sunBase.z };
            refAtlas.Clear(ctx);
            testAtlas.Clear(ctx);
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                auto dRef = makeSnappedDesc(ci, widths[ci], cam0, sunLast, refAtlas.dsv.Get(), nullptr, nullptr, false, true, false);
                auto dVsm = makeSnappedDesc(ci, widths[ci], cam0, sunLast, testAtlas.dsv.Get(), nullptr, nullptr, false, true, false);
                dVsm.enableVsmPageCache = true;
                REQUIRE(refBatcher.RenderCascade(dRef, nullptr));
                REQUIRE(testBatcher.RenderCascade(dVsm, nullptr));
            }
            checkExactAtlasParity(refAtlas.Read(ctx), testAtlas.Read(ctx), 1e-3f);
        }

        // ---- 3h. Opus H1 regression: C3 cascade width change (20480 -> 22000) MUST invalidate immediately ----
        testBatcher.InvalidateVsmCache();
        {
            testAtlas.Clear(ctx);
            auto d20 = makeSnappedDesc(3u, 20480.0f, cam0, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            d20.enableVsmPageCache = true;
            ShadowCascadeStats s0{}, s1{};
            REQUIRE(testBatcher.RenderCascade(d20, &s0));
            CHECK(s0.vsmDirtyPages == 256u);

            refAtlas.Clear(ctx);
            testAtlas.Clear(ctx);
            auto dRef22 = makeSnappedDesc(3u, 22000.0f, cam0, sunDir, refAtlas.dsv.Get(), nullptr, nullptr);
            auto dVsm22 = makeSnappedDesc(3u, 22000.0f, cam0, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsm22.enableVsmPageCache = true;
            REQUIRE(refBatcher.RenderCascade(dRef22, nullptr));
            REQUIRE(testBatcher.RenderCascade(dVsm22, &s1));
            CHECK(s1.vsmDirtyPages == 256u);
            CHECK_FALSE(s1.vsmCacheHit);
            // Direct-to-atlas bypass fires on scale change too (3 draws instead of 4)!
            CHECK(s1.indirectDraws == 3u);
            const auto rD = refAtlas.Read(ctx);
            const auto vD = testAtlas.Read(ctx);
            std::uint32_t mismatches = 0u;
            for (UINT y = 0; y < kQuadSize; ++y)
                for (UINT x = 0; x < kQuadSize; ++x)
                    if (std::fabs(At(rD, kQuadSize + x, kQuadSize + y) - At(vD, kQuadSize + x, kQuadSize + y)) > 1e-4f)
                        ++mismatches;
            CHECK(mismatches == 0u);
        }

        // ---- 3i. Opus H1 regression: slow unsnapped sub-texel pan (0.03 u/frame on C3 over 200 frames) ----
        // Per-frame shift is 0.0015 px (< 2e-3 px tolerance); immutable anchor catches drift on frame 2+!
        testBatcher.InvalidateVsmCache();
        {
            std::uint32_t c3Redraws = 0u;
            for (int f = 0; f < 200; ++f) {
                const XMFLOAT3 camSub{ cam0.x + static_cast<float>(f) * 0.03f, cam0.y, cam0.z };
                auto dSub = makeSnappedDesc(3u, 20480.0f, camSub, sunDir, testAtlas.dsv.Get(), nullptr, nullptr, false, true, false);
                dSub.enableVsmPageCache = true;
                ShadowCascadeStats sSub{};
                REQUIRE(testBatcher.RenderCascade(dSub, &sSub));
                if (sSub.vsmDirtyPages == 256u) {
                    ++c3Redraws;
                }
            }
            CHECK(c3Redraws >= 90u);
        }

        // ---- 3j. Opus H2 regression: near-pancaked (z==0) & far-plane (z~1) casters under repeated Z shifts ----
        {
            // Build a dedicated scene with one near-pancaked caster behind the shadow near plane (z_world = +3200
            // under overhead sun -> z_ndc < 0 -> clamped to 0.0!) and one far-plane caster near z_world = -1800
            // (z_ndc ~ 0.995 -> near far plane!).
            std::vector<ShadowInstanceData> zInsts;
            {
                Xform nearBox{};
                nearBox.tx = -120.0; nearBox.ty = 0.0; nearBox.tz = 3200.0; // behind shadow near plane -> pancaked z=0
                nearBox.sx = nearBox.sy = nearBox.sz = 80.0f;
                zInsts.push_back(MakeInstance(1u, meshes[1], nearBox));

                Xform midBox{};
                midBox.tx = 0.0; midBox.ty = 0.0; midBox.tz = 200.0;
                midBox.sx = midBox.sy = midBox.sz = 60.0f;
                zInsts.push_back(MakeInstance(0u, meshes[0], midBox));

                Xform farBox{};
                farBox.tx = 160.0; farBox.ty = 0.0; farBox.tz = -1820.0; // right near far plane (z_ndc ~ 0.99)
                farBox.sx = farBox.sy = farBox.sz = 80.0f;
                zInsts.push_back(MakeInstance(1u, meshes[1], farBox));
            }
            ShadowCascadeBatcher zRefBatcher, zVsmBatcher;
            InitBatcherOrFail(g, zRefBatcher);
            InitBatcherOrFail(g, zVsmBatcher);
            REQUIRE(zRefBatcher.UploadSceneWithDag(meshes, zInsts, &err));
            REQUIRE(zVsmBatcher.UploadSceneWithDag(meshes, zInsts, &err));

            const XMFLOAT3 overheadSun{ 0.0f, 0.0f, -1.0f };
            // Repeated Z-shifting steps (stabilizeZ=false -> cam.z moves by +120u per step = dNdcZ ~ +0.029/step!).
            for (int step = 0; step < 6; ++step) {
                const XMFLOAT3 camZ{ 0.0f, 0.0f, 200.0f + static_cast<float>(step) * 120.0f };
                refAtlas.Clear(ctx);
                testAtlas.Clear(ctx);
                auto dRefZ = makeSnappedDesc(0u, 1024.0f, camZ, overheadSun, refAtlas.dsv.Get(), nullptr, nullptr, false, false, true);
                auto dVsmZ = makeSnappedDesc(0u, 1024.0f, camZ, overheadSun, testAtlas.dsv.Get(), nullptr, nullptr, false, false, true);
                dVsmZ.enableVsmPageCache = true;
                ShadowCascadeStats sZ{};
                REQUIRE(zRefBatcher.RenderCascade(dRefZ, nullptr));
                REQUIRE(zVsmBatcher.RenderCascade(dVsmZ, &sZ));
                CHECK(sZ.vsmDirtyPages == 256u); // H2 guard: non-zero Z shift forces full redraw!
                const auto rD = refAtlas.Read(ctx);
                const auto vD = testAtlas.Read(ctx);
                std::uint32_t nearPancakePx = 0u, mismatches = 0u;
                for (UINT y = 0; y < kQuadSize; ++y) {
                    for (UINT x = 0; x < kQuadSize; ++x) {
                        const float rz = At(rD, x, y);
                        const float vz = At(vD, x, y);
                        if (rz == 0.0f) ++nearPancakePx;
                        if (std::fabs(rz - vz) > 1e-5f) ++mismatches;
                    }
                }
                CHECK(nearPancakePx > 1000u); // pancaked caster truly stayed at exact z == 0.0f!
                CHECK(mismatches == 0u);      // zero near-plane shadow loss and zero far-plane lost casters!
            }
        }

        // ---- 3k. Opus regression: changing activeInstanceIndices list MUST invalidate VSM cache ----
        testBatcher.InvalidateVsmCache();
        {
            std::vector<std::uint32_t> activeFull;
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(instances.size()); ++i) {
                activeFull.push_back(i);
            }
            std::vector<std::uint32_t> activeDropped = activeFull;
            activeDropped.erase(activeDropped.begin() + 6); // drop one visible caster from active list

            testAtlas.Clear(ctx);
            auto d0 = makeSnappedDesc(2u, widths[2], cam0, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            d0.activeInstanceIndices = activeFull;
            d0.enableVsmPageCache = true;
            ShadowCascadeStats s0{}, s1{}, s2{};
            REQUIRE(testBatcher.RenderCascade(d0, &s0));
            CHECK(s0.vsmDirtyPages == 256u);

            // Identical active list -> stationary hit!
            testAtlas.Clear(ctx);
            REQUIRE(testBatcher.RenderCascade(d0, &s1));
            CHECK(s1.vsmCacheHit);
            CHECK(s1.vsmDirtyPages == 0u);

            // Changed active list -> full invalidation and exact parity vs fresh render!
            refAtlas.Clear(ctx);
            testAtlas.Clear(ctx);
            auto dRefDrop = makeSnappedDesc(2u, widths[2], cam0, sunDir, refAtlas.dsv.Get(), nullptr, nullptr);
            dRefDrop.activeInstanceIndices = activeDropped;
            auto dVsmDrop = makeSnappedDesc(2u, widths[2], cam0, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            dVsmDrop.activeInstanceIndices = activeDropped;
            dVsmDrop.enableVsmPageCache = true;
            REQUIRE(refBatcher.RenderCascade(dRefDrop, nullptr));
            REQUIRE(testBatcher.RenderCascade(dVsmDrop, &s2));
            CHECK_FALSE(s2.vsmCacheHit);
            CHECK(s2.vsmDirtyPages == 256u);
            const auto rD = refAtlas.Read(ctx);
            const auto vD = testAtlas.Read(ctx);
            std::uint32_t mismatches = 0u;
            for (UINT y = 0; y < kQuadSize; ++y)
                for (UINT x = 0; x < kQuadSize; ++x)
                    if (std::fabs(At(rD, x, kQuadSize + y) - At(vD, x, kQuadSize + y)) > 1e-4f)
                        ++mismatches;
            CHECK(mismatches == 0u);
        }

        // Verify SetDiffuseAtlas invalidates VSM cache cleanly (M3 regression — non-vacuous: prime & verify hit first!).
        {
            testBatcher.InvalidateVsmCache();
            auto dPostAtlas = makeSnappedDesc(2u, widths[2], cam0, sunDir, testAtlas.dsv.Get(), nullptr, nullptr);
            dPostAtlas.enableVsmPageCache = true;
            ShadowCascadeStats sPrime{}, sHit{}, sAtlas{};
            testAtlas.Clear(ctx);
            REQUIRE(testBatcher.RenderCascade(dPostAtlas, &sPrime));
            CHECK(sPrime.vsmDirtyPages == 256u);
            testAtlas.Clear(ctx);
            REQUIRE(testBatcher.RenderCascade(dPostAtlas, &sHit));
            CHECK(sHit.vsmCacheHit);
            CHECK(sHit.vsmDirtyPages == 0u);

            testBatcher.SetDiffuseAtlas(nullptr);
            testBatcher.SetDiffuseAtlas(atlasSrv.Get());
            testAtlas.Clear(ctx);
            REQUIRE(testBatcher.RenderCascade(dPostAtlas, &sAtlas));
            CHECK_FALSE(sAtlas.vsmCacheHit);
            CHECK(sAtlas.vsmDirtyPages == 256u);
        }
    }

    RequireCleanDebugLayer(g, "m2-sw-vsm");
}

TEST_CASE("ShadowCascadeBatcher M3 Multi-View Single-Pass Culling matches sequential DAG with 0 diff (4 ortho cascades, VSM, VR stereo eyes, active-lists, overflow)",
          "[stage3a][gpu][shadow-m3]")
{
    Gpu g = MakeGpu();
    ID3D11Device* dev = g.device.Get();
    ID3D11DeviceContext* ctx = g.ctx.Get();

    // 2-slice 64x64 RGBA8 diffuse atlas: slice 0 opaque white, slice 1 circular alpha-test cutout.
    std::vector<std::uint32_t> slice0(64u * 64u, 0xFFFFFFFFu);
    std::vector<std::uint32_t> slice1(64u * 64u, 0x00FFFFFFu);
    for (UINT y = 0; y < 64u; ++y) {
        for (UINT x = 0; x < 64u; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) - 32.0f;
            const float dy = (static_cast<float>(y) + 0.5f) - 32.0f;
            if (dx * dx + dy * dy <= 24.0f * 24.0f) {
                slice1[y * 64u + x] = 0xFFFFFFFFu;
            }
        }
    }
    D3D11_TEXTURE2D_DESC atd{};
    atd.Width = 64u;
    atd.Height = 64u;
    atd.MipLevels = 1u;
    atd.ArraySize = 2u;
    atd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    atd.SampleDesc.Count = 1u;
    atd.Usage = D3D11_USAGE_IMMUTABLE;
    atd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const D3D11_SUBRESOURCE_DATA init[2] = { { slice0.data(), 64u * 4u, 0u }, { slice1.data(), 64u * 4u, 0u } };
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&atd, init, atlasTex.GetAddressOf())));
    D3D11_SHADER_RESOURCE_VIEW_DESC asd{};
    asd.Format = atd.Format;
    asd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    asd.Texture2DArray.MipLevels = 1u;
    asd.Texture2DArray.ArraySize = 2u;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(atlasTex.Get(), &asd, atlasSrv.GetAddressOf())));

    // Scene exercising all 3 buckets (opaque single-sided, mesh & instance double-sided, alpha-test cutout).
    std::vector<ShadowMeshData> meshes;
    meshes.push_back(MakeSphereShadowMesh(32, 24)); // 0: opaque sphere
    meshes.push_back(MakeBoxMesh(4, true));          // 1: mesh-level double-sided box
    ShadowMeshData cutout = MakeQuadMesh();
    cutout.isAlphaTest = true;
    cutout.diffuseAtlasSlice = 1u;
    cutout.alphaThreshold = 0.5f;
    meshes.push_back(cutout);                        // 2: alpha-tested cutout quad
    meshes.push_back(MakeQuadMesh());                // 3: single-sided quad (given instance-level double-sided flag)

    std::vector<ShadowInstanceData> instances;
    for (int gy = -2; gy <= 2; ++gy) {
        for (int gx = -2; gx <= 2; ++gx) {
            Xform x{};
            x.tx = gx * 420.0;
            x.ty = gy * 420.0;
            x.tz = 200.0 + ((gx + gy) & 1) * 60.0;
            x.sx = x.sy = x.sz = ((gx + gy) % 3 == 0) ? 35.0f : 65.0f;
            const std::uint32_t mIdx = ((gx == 1 && gy == 1) || (gx == -1 && gy == 0)) ? 1u : 0u;
            instances.push_back(MakeInstance(mIdx, meshes[mIdx], x));
        }
    }
    // Alpha-tested cutout quad
    {
        Xform xq{};
        xq.tx = -160.0; xq.ty = 260.0; xq.tz = 220.0;
        xq.sx = xq.sy = 180.0f; xq.sz = 1.0f;
        instances.push_back(MakeInstance(2u, meshes[2], xq));
    }
    // Live-registry per-instance double-sided quad (flipped winding)
    {
        Xform xds{};
        xds.tx = 180.0; xds.ty = -210.0; xds.tz = 230.0;
        xds.sx = 160.0f; xds.sy = -160.0f; xds.sz = 1.0f;
        auto inst = MakeInstance(3u, meshes[3], xds);
        inst.flags |= kShadowFlagDoubleSided;
        instances.push_back(inst);
    }

    ShadowCascadeBatcher refBatcher, mvBatcher;
    InitBatcherOrFail(g, refBatcher);
    InitBatcherOrFail(g, mvBatcher);
    refBatcher.SetDiffuseAtlas(atlasSrv.Get());
    mvBatcher.SetDiffuseAtlas(atlasSrv.Get());

    std::string err;
    REQUIRE(refBatcher.UploadSceneWithDag(meshes, instances, &err));
    REQUIRE(mvBatcher.UploadSceneWithDag(meshes, instances, &err));
    // Verify default-OFF zero M3 VRAM before RenderCascadesMultiView is ever invoked!
    CHECK_FALSE(mvBatcher.HasMultiViewShaders());

    Atlas refAtlas, mvAtlas;
    refAtlas.Create(dev);
    mvAtlas.Create(dev);

    auto makeSnappedDesc = [&](std::uint32_t ci, float width, XMFLOAT3 cam, XMFLOAT3 lightDirIn,
                               ID3D11DepthStencilView* dsv, ID3D11RasterizerState* rs = nullptr,
                               ID3D11DepthStencilState* dss = nullptr) {
        const XMVECTOR lightDir = XMVector3Normalize(XMLoadFloat3(&lightDirIn));
        const XMVECTOR up = std::abs(lightDirIn.z) > 0.98f ? XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f)
                                                           : XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
        const float texel = width / static_cast<float>(kQuadSize);
        const XMMATRIX lightBasis = XMMatrixLookAtLH(XMVectorScale(lightDir, -2048.0f), XMVectorZero(), up);
        const XMVECTOR camLS = XMVector3TransformCoord(XMLoadFloat3(&cam), lightBasis);
        const float snapX = XMVectorGetX(camLS) - std::floor(XMVectorGetX(camLS) / texel) * texel;
        const float snapY = XMVectorGetY(camLS) - std::floor(XMVectorGetY(camLS) / texel) * texel;
        const float snapZ = XMVectorGetZ(XMVector3TransformNormal(XMLoadFloat3(&cam), lightBasis));
        const XMMATRIX viewRel = XMMatrixMultiply(lightBasis, XMMatrixTranslation(snapX, snapY, snapZ));
        const XMMATRIX proj = XMMatrixOrthographicLH(width, width, 1.0f, 4096.0f);
        XMFLOAT4X4 vpRel{};
        XMStoreFloat4x4(&vpRel, XMMatrixMultiply(viewRel, proj));

        ShadowCascadeDesc d{};
        d.cascadeIndex = ci;
        d.viewProjRel = vpRel;
        d.posAdjust = cam;
        d.clampedPancake = true;
        d.hasClipPlanes = true;
        auto makePlane = [&](float nx, float ny, float nz, float dRel) {
            const float len = std::hypot(nx, ny, nz);
            const float dWorld = dRel - (nx * cam.x + ny * cam.y + nz * cam.z);
            return XMFLOAT4{ nx / len, ny / len, nz / len, dWorld / len };
        };
        d.clipPlanes[0] = { 0.0f, 0.0f, 0.0f, 1.0f };
        d.clipPlanes[1] = makePlane(vpRel._14 - vpRel._13, vpRel._24 - vpRel._23, vpRel._34 - vpRel._33, vpRel._44 - vpRel._43);
        d.clipPlanes[2] = makePlane(vpRel._14 + vpRel._11, vpRel._24 + vpRel._21, vpRel._34 + vpRel._31, vpRel._44 + vpRel._41);
        d.clipPlanes[3] = makePlane(vpRel._14 - vpRel._11, vpRel._24 - vpRel._21, vpRel._34 - vpRel._31, vpRel._44 - vpRel._41);
        d.clipPlanes[4] = makePlane(vpRel._14 - vpRel._12, vpRel._24 - vpRel._22, vpRel._34 - vpRel._32, vpRel._44 - vpRel._42);
        d.clipPlanes[5] = makePlane(vpRel._14 + vpRel._12, vpRel._24 + vpRel._22, vpRel._34 + vpRel._32, vpRel._44 + vpRel._42);
        d.viewport = QuadrantViewport(ci);
        d.scissorRect = QuadrantRect(ci);
        d.shadowDSV = dsv;
        d.liveCascadeRS = rs;
        d.liveCascadeDSS = dss;
        d.errorTexels = 1.0f;
        return d;
    };

    auto checkAtlasBitExact = [&](const std::vector<float>& refD, const std::vector<float>& candD, float eps = 1e-5f) {
        std::uint32_t mismatches = 0u, covered = 0u;
        for (std::size_t i = 0; i < refD.size(); ++i) {
            if (refD[i] < 1.0f) ++covered;
            if (std::fabs(refD[i] - candD[i]) > eps) ++mismatches;
        }
        CHECK(covered > 10000u);
        CHECK(mismatches == 0u);
    };

    const std::array<float, 4> widths{ 1024.0f, 3072.0f, 8192.0f, 20480.0f };
    const XMFLOAT3 cam0{ 0.0f, 0.0f, 200.0f };
    const XMFLOAT3 sunDir{ -0.25f, 0.15f, -0.95f };

    // ---- 1. 4 Directional Ortho Cascades: 0 pixel diff & identical triangle counts vs sequential ----
    {
        REQUIRE(refBatcher.SetInstanceHidden(3u, true));
        REQUIRE(mvBatcher.SetInstanceHidden(3u, true));
        refAtlas.Clear(ctx);
        mvAtlas.Clear(ctx);
        std::array<ShadowCascadeDesc, 4> refDescs{}, mvDescs{};
        std::array<ShadowCascadeStats, 4> refSt{}, mvSt{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            refDescs[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, refAtlas.dsv.Get());
            mvDescs[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, mvAtlas.dsv.Get());
            REQUIRE(refBatcher.RenderCascade(refDescs[ci], &refSt[ci]));
        }
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvDescs, mvSt));
        CHECK(mvBatcher.HasMultiViewShaders());
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CAPTURE(ci);
            CHECK(mvSt[ci].valid);
            CHECK(mvSt[ci].dagMode);
            CHECK(mvSt[ci].overflowFlags == 0u);
            CHECK(mvSt[ci].opaqueTris == refSt[ci].opaqueTris);
            CHECK(mvSt[ci].doubleSidedTris == refSt[ci].doubleSidedTris);
            CHECK(mvSt[ci].alphaTestTris == refSt[ci].alphaTestTris);
        }
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx));
        REQUIRE(refBatcher.SetInstanceHidden(3u, false));
        REQUIRE(mvBatcher.SetInstanceHidden(3u, false));
    }

    // ---- 2. Multi-View + VSM-Lite: cold, 100% stationary hit (0 dispatches), pan, and partial eviction ----
    {
        mvBatcher.InvalidateVsmCache();
        auto buildMvVsm = [&](XMFLOAT3 cam, ID3D11DepthStencilView* dsv, bool vsm) {
            std::array<ShadowCascadeDesc, 4> d{};
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                d[ci] = makeSnappedDesc(ci, widths[ci], cam, sunDir, dsv);
                d[ci].enableVsmPageCache = vsm;
            }
            return d;
        };

        // 2a. Cold frame
        refAtlas.Clear(ctx);
        mvAtlas.Clear(ctx);
        auto refD0 = buildMvVsm(cam0, refAtlas.dsv.Get(), false);
        auto mvD0 = buildMvVsm(cam0, mvAtlas.dsv.Get(), true);
        std::array<ShadowCascadeStats, 4> mvSt0{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) REQUIRE(refBatcher.RenderCascade(refD0[ci], nullptr));
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvD0, mvSt0));
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(mvSt0[ci].vsmDirtyPages == 256u);
            CHECK_FALSE(mvSt0[ci].vsmCacheHit);
        }
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx), 1e-4f);

        // 2b. Stationary frame -> ALL 4 views hit cache (activeViewsMask == 0, 0 compute dispatches!)
        mvAtlas.Clear(ctx);
        std::array<ShadowCascadeStats, 4> mvSt1{};
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvD0, mvSt1));
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(mvSt1[ci].valid);
            CHECK(mvSt1[ci].vsmCacheHit);
            CHECK(mvSt1[ci].vsmDirtyPages == 0u);
            CHECK(mvSt1[ci].vsmCachedPages == 256u);
            CHECK(mvSt1[ci].indirectDraws == 1u);
        }
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx), 1e-4f);

        // 2c. Pan frame (40, 24, 0) -> partial dirty strips only, 0 diff vs sequential ref!
        const XMFLOAT3 camPan{ cam0.x + 40.0f, cam0.y + 24.0f, cam0.z };
        refAtlas.Clear(ctx);
        mvAtlas.Clear(ctx);
        auto refDP = buildMvVsm(camPan, refAtlas.dsv.Get(), false);
        auto mvDP = buildMvVsm(camPan, mvAtlas.dsv.Get(), true);
        std::array<ShadowCascadeStats, 4> mvStP{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) REQUIRE(refBatcher.RenderCascade(refDP[ci], nullptr));
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvDP, mvStP));
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(mvStP[ci].vsmDirtyPages > 0u);
            CHECK(mvStP[ci].vsmDirtyPages < 128u);
        }
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx), 1e-4f);

        // 2d. Localized eviction affecting outer caster (instance 0 at (-840, -840, 200)) -> C0 stays stationary hit
        // while C1..C3 re-cull dirty pages in the same single-pass MV call!
        REQUIRE(refBatcher.SetInstanceHidden(0u, true));
        REQUIRE(mvBatcher.SetInstanceHidden(0u, true));
        refAtlas.Clear(ctx);
        mvAtlas.Clear(ctx);
        std::array<ShadowCascadeStats, 4> mvStE{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) REQUIRE(refBatcher.RenderCascade(refDP[ci], nullptr));
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvDP, mvStE));
        CHECK(mvStE[0].vsmCacheHit);       // C0 untouched -> 100% cache hit!
        CHECK_FALSE(mvStE[2].vsmCacheHit); // C2 touched -> dirty-page re-cull!
        CHECK(mvStE[2].vsmDirtyPages > 0u);
        CHECK(mvStE[2].vsmDirtyPages < 64u);
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx), 1e-4f);
        REQUIRE(refBatcher.SetInstanceHidden(0u, false));
        REQUIRE(mvBatcher.SetInstanceHidden(0u, false));
    }

    // ---- 3. 2 Perspective VR Stereo Left/Right Eye Views (viewCount = 2): 0 pixel diff vs sequential ----
    {
        auto makePerspEyeDesc = [&](std::uint32_t eyeIdx, XMFLOAT3 eyePos, ID3D11DepthStencilView* dsv) {
            const XMVECTOR eyeRel = XMVectorZero();
            const XMVECTOR lookAt = XMVectorSet(0.0f - eyePos.x, 400.0f - eyePos.y, 200.0f - eyePos.z, 0.0f);
            const XMVECTOR up = XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
            const XMMATRIX view = XMMatrixLookAtLH(eyeRel, lookAt, up);
            const XMMATRIX proj = XMMatrixPerspectiveFovLH(XM_PIDIV2, 1.0f, 10.0f, 4000.0f);
            XMFLOAT4X4 vpRel{};
            XMStoreFloat4x4(&vpRel, XMMatrixMultiply(view, proj));
            ShadowCascadeDesc d{};
            d.cascadeIndex = eyeIdx;
            d.viewProjRel = vpRel;
            d.posAdjust = eyePos;
            d.clampedPancake = false;
            d.hasClipPlanes = true;
            auto makePlane = [&](float nx, float ny, float nz, float dRel) {
                const float len = std::hypot(nx, ny, nz);
                const float dWorld = dRel - (nx * eyePos.x + ny * eyePos.y + nz * eyePos.z);
                return XMFLOAT4{ nx / len, ny / len, nz / len, dWorld / len };
            };
            d.clipPlanes[0] = makePlane(vpRel._13, vpRel._23, vpRel._33, vpRel._43);
            d.clipPlanes[1] = makePlane(vpRel._14 - vpRel._13, vpRel._24 - vpRel._23, vpRel._34 - vpRel._33, vpRel._44 - vpRel._43);
            d.clipPlanes[2] = makePlane(vpRel._14 + vpRel._11, vpRel._24 + vpRel._21, vpRel._34 + vpRel._31, vpRel._44 + vpRel._41);
            d.clipPlanes[3] = makePlane(vpRel._14 - vpRel._11, vpRel._24 - vpRel._21, vpRel._34 - vpRel._31, vpRel._44 - vpRel._41);
            d.clipPlanes[4] = makePlane(vpRel._14 - vpRel._12, vpRel._24 - vpRel._22, vpRel._34 - vpRel._32, vpRel._44 - vpRel._42);
            d.clipPlanes[5] = makePlane(vpRel._14 + vpRel._12, vpRel._24 + vpRel._22, vpRel._34 + vpRel._32, vpRel._44 + vpRel._42);
            d.viewport = QuadrantViewport(eyeIdx);
            d.scissorRect = QuadrantRect(eyeIdx);
            d.shadowDSV = dsv;
            d.errorTexels = 1.5f;
            return d;
        };

        refAtlas.Clear(ctx);
        mvAtlas.Clear(ctx);
        // Stereo pair separated by 40 units along X looking into the caster grid.
        const XMFLOAT3 leftEye{ -20.0f, -650.0f, 240.0f };
        const XMFLOAT3 rightEye{ 20.0f, -650.0f, 240.0f };
        std::array<ShadowCascadeDesc, 2> refEyes{
            makePerspEyeDesc(0u, leftEye, refAtlas.dsv.Get()),
            makePerspEyeDesc(1u, rightEye, refAtlas.dsv.Get())
        };
        std::array<ShadowCascadeDesc, 2> mvEyes{
            makePerspEyeDesc(0u, leftEye, mvAtlas.dsv.Get()),
            makePerspEyeDesc(1u, rightEye, mvAtlas.dsv.Get())
        };
        std::array<ShadowCascadeStats, 2> refEyeSt{}, mvEyeSt{};
        REQUIRE(refBatcher.RenderCascade(refEyes[0], &refEyeSt[0]));
        REQUIRE(refBatcher.RenderCascade(refEyes[1], &refEyeSt[1]));
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvEyes, mvEyeSt));
        for (std::uint32_t e = 0; e < 2u; ++e) {
            CAPTURE(e);
            CHECK(mvEyeSt[e].valid);
            CHECK(mvEyeSt[e].overflowFlags == 0u);
            CHECK(mvEyeSt[e].opaqueTris > 0u);
            CHECK(mvEyeSt[e].opaqueTris == refEyeSt[e].opaqueTris);
            CHECK(mvEyeSt[e].doubleSidedTris == refEyeSt[e].doubleSidedTris);
            CHECK(mvEyeSt[e].alphaTestTris == refEyeSt[e].alphaTestTris);
        }
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx));
    }

    // ---- 4. Distinct per-view activeInstanceIndices packed-union path (incl. mixed & out-of-range safety) ----
    {
        const std::vector<std::uint32_t> list0{ 6u, 12u, 18u, 25u, 9999u }; // includes out-of-range sentinel
        const std::vector<std::uint32_t> list1{ 1u, 12u, 13u, 26u };
        const std::vector<std::uint32_t> list2{ 0u, 5u, 10u, 15u, 20u, 25u, 26u };
        const std::vector<std::uint32_t> list3{ 12u, 14u, 24u };

        refAtlas.Clear(ctx);
        mvAtlas.Clear(ctx);
        std::array<ShadowCascadeDesc, 4> refDescs{}, mvDescs{};
        const std::array<std::span<const std::uint32_t>, 4> lists{ list0, list1, list2, list3 };
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            refDescs[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, refAtlas.dsv.Get());
            refDescs[ci].activeInstanceIndices = lists[ci];
            mvDescs[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, mvAtlas.dsv.Get());
            mvDescs[ci].activeInstanceIndices = lists[ci];
            REQUIRE(refBatcher.RenderCascade(refDescs[ci], nullptr));
        }
        std::array<ShadowCascadeStats, 4> mvSt{};
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvDescs, mvSt));
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(mvSt[ci].valid);
            CHECK(mvSt[ci].overflowFlags == 0u);
        }
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx));

        // Mixed case: views 0..1 have explicit active lists, views 2..3 have empty active lists (cull whole scene).
        refAtlas.Clear(ctx);
        mvAtlas.Clear(ctx);
        refDescs[2].activeInstanceIndices = {};
        refDescs[3].activeInstanceIndices = {};
        mvDescs[2].activeInstanceIndices = {};
        mvDescs[3].activeInstanceIndices = {};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            REQUIRE(refBatcher.RenderCascade(refDescs[ci], nullptr));
        }
        REQUIRE(mvBatcher.RenderCascadesMultiView(mvDescs, mvSt));
        checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx));
    }

    // ---- 5. Multi-view overflow -> on-GPU crack-free coarse root fallback ----
    {
        ShadowCascadeBatcher ovfBatcher;
        InitBatcherOrFail(g, ovfBatcher);
        ovfBatcher.SetDiffuseAtlas(atlasSrv.Get());
        // Force index-triangle overflow on the fine 4-view cut while leaving plenty of room for root clusters!
        ovfBatcher.SetDagCapacityOverrideForTests(16384u, 4096u, 8000u);
        REQUIRE(ovfBatcher.UploadSceneWithDag(meshes, instances, &err));

        mvAtlas.Clear(ctx);
        std::array<ShadowCascadeDesc, 4> ovfDescs{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            ovfDescs[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, mvAtlas.dsv.Get());
            ovfDescs[ci].errorTexels = 0.25f; // drive fine cut above 8000 tris across 4 cascades
        }
        std::array<ShadowCascadeStats, 4> ovfSt{};
        REQUIRE(ovfBatcher.RenderCascadesMultiView(ovfDescs, ovfSt));
        bool sawFallback = false;
        std::uint32_t totalRootTris = 0u;
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(ovfSt[ci].valid);
            if ((ovfSt[ci].overflowFlags & 0x8u) != 0u) {
                sawFallback = true;
            }
            totalRootTris += ovfSt[ci].opaqueTris + ovfSt[ci].doubleSidedTris + ovfSt[ci].alphaTestTris;
        }
        CHECK(sawFallback);
        CHECK(totalRootTris > 0u);
        CHECK(totalRootTris <= 8000u);
        const auto ovfD = mvAtlas.Read(ctx);
        std::uint32_t ovfCovered = 0u;
        for (float z : ovfD) {
            if (z < 1.0f) ++ovfCovered;
        }
        CHECK(ovfCovered > 5000u);

        // ---- 6. Opus M2 regression: MV-only overflow auto-switches to sequential on the next frame ----
        // Measure single-view max vs 4-view sum first, then set index cap strictly between them so sequential
        // fits cleanly (ovf=0x0) while 4-view MV overflows on frame 0 to crack-free roots, and frame 1
        // automatically falls back to sequential with ovf=0x0 and exact 0 pixel diff!
        {
            std::array<ShadowCascadeDesc, 4> probeD{};
            std::array<ShadowCascadeStats, 4> probeSt{};
            refAtlas.Clear(ctx);
            std::uint32_t maxSingleTris = 0u, sumAllTris = 0u;
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                probeD[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, refAtlas.dsv.Get());
                probeD[ci].errorTexels = 0.25f;
                REQUIRE(refBatcher.RenderCascade(probeD[ci], &probeSt[ci]));
                const std::uint32_t t = probeSt[ci].opaqueTris + probeSt[ci].doubleSidedTris + probeSt[ci].alphaTestTris;
                maxSingleTris = std::max(maxSingleTris, t);
                sumAllTris += t;
            }
            REQUIRE(sumAllTris > maxSingleTris + 500u);
            const std::uint32_t midCap = maxSingleTris + (sumAllTris - maxSingleTris) / 2u;

            ShadowCascadeBatcher m2Ref, m2Mv;
            InitBatcherOrFail(g, m2Ref);
            InitBatcherOrFail(g, m2Mv);
            m2Ref.SetDiffuseAtlas(atlasSrv.Get());
            m2Mv.SetDiffuseAtlas(atlasSrv.Get());
            m2Ref.SetDagCapacityOverrideForTests(16384u, 4096u, midCap);
            m2Mv.SetDagCapacityOverrideForTests(16384u, 4096u, midCap);
            REQUIRE(m2Ref.UploadSceneWithDag(meshes, instances, &err));
            REQUIRE(m2Mv.UploadSceneWithDag(meshes, instances, &err));

            refAtlas.Clear(ctx);
            mvAtlas.Clear(ctx);
            std::array<ShadowCascadeDesc, 4> refD{}, mvD{};
            std::array<ShadowCascadeStats, 4> rSt{}, mSt0{}, mSt1{};
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                refD[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, refAtlas.dsv.Get());
                refD[ci].errorTexels = 0.25f;
                mvD[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, mvAtlas.dsv.Get());
                mvD[ci].errorTexels = 0.25f;
                REQUIRE(m2Ref.RenderCascade(refD[ci], &rSt[ci]));
                CHECK(rSt[ci].overflowFlags == 0u);
            }
            // Frame 0: 4-view MV exceeds shared midCap -> coarse fallback + trips sequential fallback flag.
            REQUIRE(m2Mv.RenderCascadesMultiView(mvD, mSt0));
            CHECK((mSt0[0].overflowFlags & 0x8u) != 0u);

            // Frame 1: auto-falls back to sequential per-cascade -> 0 overflow and exact 0 pixel diff vs ref!
            mvAtlas.Clear(ctx);
            REQUIRE(m2Mv.RenderCascadesMultiView(mvD, mSt1));
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                CHECK(mSt1[ci].valid);
                CHECK(mSt1[ci].overflowFlags == 0u);
            }
            checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx), 0.0f);
        }

        // ---- 7. Opus M3 regression: VSM never caches an overflowed/empty render (single-view AND multi-view) ----
        {
            ShadowCascadeBatcher vsmOvf;
            InitBatcherOrFail(g, vsmOvf);
            vsmOvf.SetDiffuseAtlas(atlasSrv.Get());
            // Tiny survivor cap forces hard overflow (even root fallback overflows -> empty depth).
            vsmOvf.SetDagCapacityOverrideForTests(16u, 4u, 64u);
            REQUIRE(vsmOvf.UploadSceneWithDag(meshes, instances, &err));

            auto dSingle = makeSnappedDesc(0u, widths[0], cam0, sunDir, mvAtlas.dsv.Get());
            dSingle.enableVsmPageCache = true;
            ShadowCascadeStats s0{}, s1{};
            mvAtlas.Clear(ctx);
            REQUIRE(vsmOvf.RenderCascade(dSingle, &s0));
            CHECK(s0.overflowFlags != 0u);
            mvAtlas.Clear(ctx);
            REQUIRE(vsmOvf.RenderCascade(dSingle, &s1));
            CHECK_FALSE(s1.vsmCacheHit);
            CHECK(s1.vsmDirtyPages == 256u);
            CHECK(s1.overflowFlags != 0u);

            // Same check through RenderCascadesMultiView (fresh scene upload resets MV fallback flag).
            REQUIRE(vsmOvf.UploadSceneWithDag(meshes, instances, &err));
            std::array<ShadowCascadeDesc, 2> dMv{
                makeSnappedDesc(0u, widths[0], cam0, sunDir, mvAtlas.dsv.Get()),
                makeSnappedDesc(1u, widths[1], cam0, sunDir, mvAtlas.dsv.Get())
            };
            dMv[0].enableVsmPageCache = dMv[1].enableVsmPageCache = true;
            std::array<ShadowCascadeStats, 2> mv0{}, mv1{};
            mvAtlas.Clear(ctx);
            REQUIRE(vsmOvf.RenderCascadesMultiView(dMv, mv0));
            CHECK(mv0[0].overflowFlags != 0u);
            mvAtlas.Clear(ctx);
            REQUIRE(vsmOvf.RenderCascadesMultiView(dMv, mv1));
            CHECK_FALSE(mv1[0].vsmCacheHit);
            CHECK(mv1[0].vsmDirtyPages == 256u);

            // Non-blocking (live-hook style nullptr outStats) over 12 frames: deferred overflow readback must
            // STILL invalidate m_vsmStates before VSM cache-hit evaluation on subsequent frames (never stick!).
            ShadowCascadeBatcher vsmAsync;
            InitBatcherOrFail(g, vsmAsync);
            vsmAsync.SetDiffuseAtlas(atlasSrv.Get());
            vsmAsync.SetDagCapacityOverrideForTests(16u, 4u, 64u);
            REQUIRE(vsmAsync.UploadSceneWithDag(meshes, instances, &err));
            auto dAsync = makeSnappedDesc(0u, widths[0], cam0, sunDir, mvAtlas.dsv.Get());
            dAsync.enableVsmPageCache = true;
            for (int f = 0; f < 12; ++f) {
                mvAtlas.Clear(ctx);
                REQUIRE(vsmAsync.RenderCascade(dAsync, nullptr));
                ctx->Flush();
            }
            // Inspect the next blocking frame under the same overflow cap: deferred readback must have invalidated
            // VSM before cache-hit evaluation (never a stale hit!).
            ShadowCascadeStats sAfterAsync{};
            mvAtlas.Clear(ctx);
            REQUIRE(vsmAsync.RenderCascade(dAsync, &sAfterAsync));
            CHECK_FALSE(sAfterAsync.vsmCacheHit);
            CHECK(sAfterAsync.vsmDirtyPages == 256u);
            CHECK(sAfterAsync.overflowFlags != 0u);

            // Opus Round 3 Low #1 regression: MV coarse-root overflow (non-blocking) followed ONLY by single-view
            // RenderCascade calls must drain m_mvSlots and invalidate m_vsmStates so single-view renders the full
            // fine-LOD shadow rather than sticking on the coarse MV root cache hit!
            {
                ShadowCascadeBatcher vsmCross;
                InitBatcherOrFail(g, vsmCross);
                vsmCross.SetDiffuseAtlas(atlasSrv.Get());
                // 4-view fine cut at err=0.25 overflows 8000 tris -> MV falls back to coarse roots; single view 0 fits!
                vsmCross.SetDagCapacityOverrideForTests(16384u, 4096u, 8000u);
                REQUIRE(vsmCross.UploadSceneWithDag(meshes, instances, &err));

                std::array<ShadowCascadeDesc, 4> dCross{};
                for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                    dCross[ci] = makeSnappedDesc(ci, widths[ci], cam0, sunDir, mvAtlas.dsv.Get());
                    dCross[ci].errorTexels = 0.25f;
                    dCross[ci].enableVsmPageCache = true;
                }
                // Frame 0: non-blocking MV overflows to coarse roots.
                mvAtlas.Clear(ctx);
                REQUIRE(vsmCross.RenderCascadesMultiView(dCross, {}));
                ctx->Flush();

                // Frame 1+: ONLY single-view RenderCascade on cascade 0! Must drain m_mvSlots, invalidate VSM,
                // and produce exact fine-LOD depth matching a fresh uncached single-view reference.
                refAtlas.Clear(ctx);
                auto dRef0 = makeSnappedDesc(0u, widths[0], cam0, sunDir, refAtlas.dsv.Get());
                dRef0.errorTexels = 0.25f;
                ShadowCascadeStats refCrossSt{};
                REQUIRE(refBatcher.RenderCascade(dRef0, &refCrossSt));

                ShadowCascadeStats singleAfterMv{};
                mvAtlas.Clear(ctx);
                REQUIRE(vsmCross.RenderCascade(dCross[0], &singleAfterMv));
                CHECK_FALSE(singleAfterMv.vsmCacheHit);
                CHECK(singleAfterMv.vsmDirtyPages == 256u);
                CHECK(singleAfterMv.overflowFlags == 0u);
                CHECK(singleAfterMv.opaqueTris == refCrossSt.opaqueTris);
                checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx), 0.0f);
            }

            // Also verify ClearScene() prevents stale overflow from an earlier scene forcing sequential on a new scene.
            vsmAsync.SetDagCapacityOverrideForTests(0u, 0u, 0u);
            REQUIRE(vsmAsync.UploadSceneWithDag(meshes, instances, &err));
            std::array<ShadowCascadeDesc, 2> dClean{
                makeSnappedDesc(0u, widths[0], cam0, sunDir, mvAtlas.dsv.Get()),
                makeSnappedDesc(1u, widths[1], cam0, sunDir, mvAtlas.dsv.Get())
            };
            std::array<ShadowCascadeStats, 2> cleanSt{};
            mvAtlas.Clear(ctx);
            REQUIRE(vsmAsync.RenderCascadesMultiView(dClean, cleanSt));
            CHECK(cleanSt[0].valid);
            CHECK(cleanSt[0].overflowFlags == 0u);
        }

        // ---- 8. Paraboloid + Ortho mixed Multi-View parity (exact 0 pixel diff) ----
        {
            const XMFLOAT3 lightPos{ 0.0f, 0.0f, 500.0f };
            const XMMATRIX pbView = XMMatrixLookAtLH(
                XMVectorZero(), XMVectorSet(0.0f, 0.0f, -1.0f, 0.0f), XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f));
            XMFLOAT4X4 pbViewF{};
            XMStoreFloat4x4(&pbViewF, pbView);
            auto makePb = [&](std::uint32_t ci, ID3D11DepthStencilView* dsv) {
                ShadowCascadeDesc d{};
                d.cascadeIndex = ci;
                d.viewProjRel = pbViewF;
                d.posAdjust = lightPos;
                d.hasClipPlanes = false;
                d.clampedPancake = false;
                d.isParabolic = true;
                d.parabolaParam = { 1.0f / 1800.0f, 1.0f };
                d.viewport = QuadrantViewport(ci);
                d.scissorRect = QuadrantRect(ci);
                d.shadowDSV = dsv;
                d.errorTexels = 1.0f;
                return d;
            };
            refAtlas.Clear(ctx);
            mvAtlas.Clear(ctx);
            std::array<ShadowCascadeDesc, 2> rPair{
                makeSnappedDesc(0u, widths[0], cam0, sunDir, refAtlas.dsv.Get()),
                makePb(1u, refAtlas.dsv.Get())
            };
            std::array<ShadowCascadeDesc, 2> mPair{
                makeSnappedDesc(0u, widths[0], cam0, sunDir, mvAtlas.dsv.Get()),
                makePb(1u, mvAtlas.dsv.Get())
            };
            REQUIRE(refBatcher.RenderCascade(rPair[0], nullptr));
            REQUIRE(refBatcher.RenderCascade(rPair[1], nullptr));
            std::array<ShadowCascadeStats, 2> pSt{};
            REQUIRE(mvBatcher.RenderCascadesMultiView(mPair, pSt));
            CHECK(pSt[0].valid);
            CHECK(pSt[1].valid);
            CHECK(pSt[1].opaqueTris > 0u);
            checkAtlasBitExact(refAtlas.Read(ctx), mvAtlas.Read(ctx), 0.0f);
        }

        // ---- 9. Single-threaded D3D11 device fallback for off-thread shader preparation ----
        {
            ComPtr<ID3D11Device> stDev;
            ComPtr<ID3D11DeviceContext> stCtx;
            REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr,
                                                D3D11_CREATE_DEVICE_SINGLETHREADED, nullptr, 0,
                                                D3D11_SDK_VERSION, &stDev, nullptr, &stCtx)));
            const auto shaderDir = std::filesystem::path(SNAN_SHADER_DIR);
            std::string prepErr;
            auto prep = ShadowCascadeBatcher::PrepareShadowShadersOffThread(
                stDev.Get(), shaderDir, true, true, true, true, &prepErr);
            REQUIRE(prep != nullptr);
            ShadowCascadeBatcher stBatcher;
            REQUIRE(stBatcher.Initialize(stDev.Get(), stCtx.Get(), shaderDir, &prepErr));
            stBatcher.SetAllowSyncM2M3Compile(false);
            REQUIRE(stBatcher.InstallPreparedShadowShaders(*prep, &prepErr));
            CHECK(stBatcher.HasDagShaders());
            CHECK(stBatcher.HasSwShaders());
            CHECK(stBatcher.HasVsmShaders());
            CHECK(stBatcher.HasMultiViewShaders());
            stBatcher.Shutdown();
        }

        // ---- 10. Track 8 M0 (N2): per-frame OR-accumulated shadow activity & freshness ----
        {
            const XMFLOAT3 lightPos{ 0.0f, 0.0f, 500.0f };
            const XMMATRIX pbView = XMMatrixLookAtLH(
                XMVectorZero(), XMVectorSet(0.0f, 0.0f, -1.0f, 0.0f), XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f));
            XMFLOAT4X4 pbViewF{};
            XMStoreFloat4x4(&pbViewF, pbView);
            ShadowCascadeDesc pb{};
            pb.cascadeIndex = 4u;
            pb.viewProjRel = pbViewF;
            pb.posAdjust = lightPos;
            pb.hasClipPlanes = false;
            pb.clampedPancake = false;
            pb.isParabolic = true;
            pb.parabolaParam = { 1.0f / 1800.0f, 1.0f };
            pb.viewport = QuadrantViewport(1u);
            pb.scissorRect = QuadrantRect(1u);
            pb.shadowDSV = mvAtlas.dsv.Get();
            pb.errorTexels = 1.0f;
            pb.sourceFrame = 100u;

            mvAtlas.Clear(ctx);
            std::array<ShadowCascadeDesc, 2> mvFrame100{
                makeSnappedDesc(0u, widths[0], cam0, sunDir, mvAtlas.dsv.Get()),
                makeSnappedDesc(1u, widths[1], cam0, sunDir, mvAtlas.dsv.Get())
            };
            mvFrame100[0].enableVsmPageCache = true;
            mvFrame100[1].enableVsmPageCache = true;
            mvFrame100[0].sourceFrame = 100u;
            mvFrame100[1].sourceFrame = 100u;
            REQUIRE(mvBatcher.RenderCascadesMultiView(mvFrame100));
            CHECK(mvBatcher.RanMultiViewLastFrame());
            CHECK(mvBatcher.RanVsmPageCacheLastFrame());
            CHECK_FALSE(mvBatcher.RanSwRasterLastFrame());
            // A subsequent single-view parabolic light in the SAME frame must NOT wipe MV/VSM flags!
            REQUIRE(mvBatcher.RenderCascade(pb));
            CHECK(mvBatcher.RanMultiViewLastFrame());
            CHECK(mvBatcher.RanVsmPageCacheLastFrame());
            CHECK_FALSE(mvBatcher.RanSwRasterLastFrame());
            CHECK(mvBatcher.ActivityIsFresh(100u));
            CHECK(mvBatcher.ActivityIsFresh(101u));
            CHECK_FALSE(mvBatcher.ActivityIsFresh(102u)); // stale once idle > 1 frame

            // Frame 101 runs SW micro-tri raster only: resets frame-100 MV/VSM and reports SW=true.
            auto swFrame101 = makeSnappedDesc(0u, widths[0], cam0, sunDir, mvAtlas.dsv.Get());
            swFrame101.enableVsmPageCache = false;
            swFrame101.enableSwRaster = true;
            swFrame101.sourceFrame = 101u;
            REQUIRE(mvBatcher.RenderCascade(swFrame101));
            CHECK(mvBatcher.RanSwRasterLastFrame());
            CHECK_FALSE(mvBatcher.RanVsmPageCacheLastFrame());
            CHECK_FALSE(mvBatcher.RanMultiViewLastFrame());
            CHECK(mvBatcher.ActivityIsFresh(101u));
            CHECK_FALSE(mvBatcher.ActivityIsFresh(103u));
        }
    }

    RequireCleanDebugLayer(g, "m3-multiview");
}

TEST_CASE("ShadowCascadeBatcher 2048x2048 VSM-Lite single-view & 4-cascade multi-view parity, dynamic invalidation, SW honesty, and 4096 fallback",
          "[stage3a][gpu][shadow-vsm-2048]")
{
    Gpu g = MakeGpu();
    ID3D11Device* dev = g.device.Get();
    ID3D11DeviceContext* ctx = g.ctx.Get();

    // 2-slice 64x64 diffuse atlas: slice 0 opaque white, slice 1 crisp checkerboard cutout.
    std::vector<std::uint32_t> slice0(64u * 64u, 0xFFFFFFFFu);
    std::vector<std::uint32_t> slice1(64u * 64u, 0x00FFFFFFu);
    for (UINT y = 0; y < 64u; ++y)
        for (UINT x = 0; x < 64u; ++x)
            slice1[y * 64u + x] = ((x < 32u) == (y < 32u)) ? 0xFFFFFFFFu : 0x00FFFFFFu;
    D3D11_TEXTURE2D_DESC atd{};
    atd.Width = atd.Height = 64u;
    atd.MipLevels = 1u;
    atd.ArraySize = 2u;
    atd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    atd.SampleDesc.Count = 1u;
    atd.Usage = D3D11_USAGE_IMMUTABLE;
    atd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const D3D11_SUBRESOURCE_DATA init[2] = { { slice0.data(), 64u * 4u, 0u }, { slice1.data(), 64u * 4u, 0u } };
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11ShaderResourceView> atlasSrv;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&atd, init, atlasTex.GetAddressOf())));
    D3D11_SHADER_RESOURCE_VIEW_DESC asd{};
    asd.Format = atd.Format;
    asd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    asd.Texture2DArray.MipLevels = 1u;
    asd.Texture2DArray.ArraySize = 2u;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(atlasTex.Get(), &asd, atlasSrv.GetAddressOf())));

    // Helper: arbitrary W x H x ArraySize D32_FLOAT target with per-slice DSVs and staging readback.
    struct DepthArrayTarget
    {
        UINT width = 0;
        UINT height = 0;
        UINT slices = 0;
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11Texture2D> staging;
        std::vector<ComPtr<ID3D11DepthStencilView>> dsvs;

        void Create(ID3D11Device* d, UINT w, UINT h, UINT arrSize)
        {
            width = w;
            height = h;
            slices = arrSize;
            D3D11_TEXTURE2D_DESC td{};
            td.Width = w;
            td.Height = h;
            td.MipLevels = 1u;
            td.ArraySize = arrSize;
            td.Format = DXGI_FORMAT_R32_TYPELESS;
            td.SampleDesc.Count = 1u;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
            REQUIRE(SUCCEEDED(d->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf())));
            dsvs.resize(arrSize);
            for (UINT s = 0; s < arrSize; ++s) {
                D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
                dd.Format = DXGI_FORMAT_D32_FLOAT;
                if (arrSize > 1u) {
                    dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY;
                    dd.Texture2DArray.FirstArraySlice = s;
                    dd.Texture2DArray.ArraySize = 1u;
                } else {
                    dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
                }
                REQUIRE(SUCCEEDED(d->CreateDepthStencilView(tex.Get(), &dd, dsvs[s].ReleaseAndGetAddressOf())));
            }
            td.Usage = D3D11_USAGE_STAGING;
            td.BindFlags = 0u;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            REQUIRE(SUCCEEDED(d->CreateTexture2D(&td, nullptr, staging.ReleaseAndGetAddressOf())));
        }

        void ClearSlice(ID3D11DeviceContext* c, UINT s, float depth = 1.0f) const
        {
            c->ClearDepthStencilView(dsvs[s].Get(), D3D11_CLEAR_DEPTH, depth, 0u);
        }

        void ClearAll(ID3D11DeviceContext* c, float depth = 1.0f) const
        {
            for (UINT s = 0; s < slices; ++s) {
                ClearSlice(c, s, depth);
            }
        }

        std::vector<float> ReadSlice(ID3D11DeviceContext* c, UINT s) const
        {
            c->CopySubresourceRegion(staging.Get(), s, 0u, 0u, 0u, tex.Get(), s, nullptr);
            D3D11_MAPPED_SUBRESOURCE m{};
            REQUIRE(SUCCEEDED(c->Map(staging.Get(), s, D3D11_MAP_READ, 0u, &m)));
            std::vector<float> out(static_cast<std::size_t>(width) * height);
            for (UINT y = 0; y < height; ++y) {
                std::memcpy(&out[static_cast<std::size_t>(y) * width],
                    static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch,
                    width * sizeof(float));
            }
            c->Unmap(staging.Get(), s);
            return out;
        }
    };

    // Scene exercising all 3 buckets (opaque spheres, double-sided boxes, alpha-tested cutout quad).
    std::vector<ShadowMeshData> meshes;
    meshes.push_back(MakeSphereShadowMesh(24, 16));
    meshes.push_back(MakeBoxMesh(4, true));
    ShadowMeshData cutout = MakeQuadMesh();
    cutout.isAlphaTest = true;
    cutout.diffuseAtlasSlice = 1u;
    cutout.alphaThreshold = 0.5f;
    meshes.push_back(cutout);

    std::vector<ShadowInstanceData> instances;
    for (int gy = -2; gy <= 2; ++gy) {
        for (int gx = -2; gx <= 2; ++gx) {
            Xform x{};
            x.tx = gx * 420.0;
            x.ty = gy * 420.0;
            x.tz = 200.0 + ((gx + gy) & 1) * 60.0;
            x.sx = x.sy = x.sz = ((gx + gy) % 3 == 0) ? 40.0f : 65.0f;
            const std::uint32_t mIdx = ((gx == 1 && gy == 1) || (gx == -1 && gy == 0)) ? 1u : 0u;
            instances.push_back(MakeInstance(mIdx, meshes[mIdx], x));
        }
    }
    {
        Xform xq{};
        xq.tx = -160.0; xq.ty = 260.0; xq.tz = 220.0;
        xq.sx = xq.sy = 180.0f; xq.sz = 1.0f;
        instances.push_back(MakeInstance(2u, meshes[2], xq));
    }

    ShadowCascadeBatcher refBatcher, vsmBatcher;
    InitBatcherOrFail(g, refBatcher);
    InitBatcherOrFail(g, vsmBatcher);
    refBatcher.SetDiffuseAtlas(atlasSrv.Get());
    vsmBatcher.SetDiffuseAtlas(atlasSrv.Get());

    std::string err;
    REQUIRE(refBatcher.UploadSceneWithDag(meshes, instances, &err));
    REQUIRE(vsmBatcher.UploadSceneWithDag(meshes, instances, &err));

    auto makeDescWH = [&](std::uint32_t ci, UINT w, UINT h, float worldW, XMFLOAT3 cam, XMFLOAT3 lightDirIn,
                          ID3D11DepthStencilView* dsv, bool vsm, bool sw = false) {
        const XMVECTOR lightDir = XMVector3Normalize(XMLoadFloat3(&lightDirIn));
        const XMVECTOR up = std::abs(lightDirIn.z) > 0.98f ? XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f)
                                                           : XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
        const float worldH = worldW * (static_cast<float>(h) / static_cast<float>(w));
        const float texelX = worldW / static_cast<float>(w);
        const float texelY = worldH / static_cast<float>(h);
        const XMMATRIX lightBasis = XMMatrixLookAtLH(XMVectorScale(lightDir, -2048.0f), XMVectorZero(), up);
        const XMVECTOR camLS = XMVector3TransformCoord(XMLoadFloat3(&cam), lightBasis);
        const float snapX = XMVectorGetX(camLS) - std::floor(XMVectorGetX(camLS) / texelX) * texelX;
        const float snapY = XMVectorGetY(camLS) - std::floor(XMVectorGetY(camLS) / texelY) * texelY;
        const float snapZ = XMVectorGetZ(XMVector3TransformNormal(XMLoadFloat3(&cam), lightBasis));
        const XMMATRIX viewRel = XMMatrixMultiply(lightBasis, XMMatrixTranslation(snapX, snapY, snapZ));
        const XMMATRIX proj = XMMatrixOrthographicLH(worldW, worldH, 1.0f, 4096.0f);
        XMFLOAT4X4 vpRel{};
        XMStoreFloat4x4(&vpRel, XMMatrixMultiply(viewRel, proj));

        ShadowCascadeDesc d{};
        d.cascadeIndex = ci;
        d.viewProjRel = vpRel;
        d.posAdjust = cam;
        d.clampedPancake = true;
        d.hasClipPlanes = true;
        auto makePlane = [&](float nx, float ny, float nz, float dRel) {
            const float len = std::hypot(nx, ny, nz);
            const float dWorld = dRel - (nx * cam.x + ny * cam.y + nz * cam.z);
            return XMFLOAT4{ nx / len, ny / len, nz / len, dWorld / len };
        };
        d.clipPlanes[0] = { 0.0f, 0.0f, 0.0f, 1.0f };
        d.clipPlanes[1] = makePlane(vpRel._14 - vpRel._13, vpRel._24 - vpRel._23, vpRel._34 - vpRel._33, vpRel._44 - vpRel._43);
        d.clipPlanes[2] = makePlane(vpRel._14 + vpRel._11, vpRel._24 + vpRel._21, vpRel._34 + vpRel._31, vpRel._44 + vpRel._41);
        d.clipPlanes[3] = makePlane(vpRel._14 - vpRel._11, vpRel._24 - vpRel._21, vpRel._34 - vpRel._31, vpRel._44 - vpRel._41);
        d.clipPlanes[4] = makePlane(vpRel._14 - vpRel._12, vpRel._24 - vpRel._22, vpRel._34 - vpRel._32, vpRel._44 - vpRel._42);
        d.clipPlanes[5] = makePlane(vpRel._14 + vpRel._12, vpRel._24 + vpRel._22, vpRel._34 + vpRel._32, vpRel._44 + vpRel._42);
        d.viewport = { 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f };
        d.scissorRect = { 0L, 0L, static_cast<LONG>(w), static_cast<LONG>(h) };
        d.shadowDSV = dsv;
        d.errorTexels = 1.0f;
        d.enableVsmPageCache = vsm;
        d.enableSwRaster = sw;
        d.swMaxClusterExtentPx = 32.0f;
        return d;
    };

    auto checkSliceParity = [&](const std::vector<float>& refD, const std::vector<float>& vsmD,
                                UINT w, UINT h, float tol = 1e-4f) {
        auto at = [&](const std::vector<float>& buf, UINT x, UINT y) {
            return buf[static_cast<std::size_t>(y) * w + x];
        };
        std::uint32_t shadowed = 0u, interiorHoles = 0u, exteriorPhantoms = 0u, outliers = 0u, edgeTies = 0u;
        for (UINT y = 1u; y + 1u < h; ++y) {
            for (UINT x = 1u; x + 1u < w; ++x) {
                const float rz = at(refD, x, y);
                const float vz = at(vsmD, x, y);
                const bool refHit = (rz < 1.0f);
                const bool vsmHit = (vz < 1.0f);
                if (refHit) ++shadowed;
                if (refHit && vsmHit) {
                    if (std::fabs(vz - rz) > tol) ++outliers;
                } else if (refHit != vsmHit) {
                    bool allSame = true;
                    for (int dy = -1; dy <= 1 && allSame; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const bool nHit = at(refD, static_cast<UINT>(int(x) + dx),
                                                 static_cast<UINT>(int(y) + dy)) < 1.0f;
                            if (nHit != refHit) { allSame = false; break; }
                        }
                    }
                    if (allSame) {
                        if (refHit) ++interiorHoles;
                        else ++exteriorPhantoms;
                    } else {
                        ++edgeTies;
                    }
                }
            }
        }
        CHECK(shadowed > 1500u);
        CHECK(interiorHoles == 0u);
        CHECK(exteriorPhantoms == 0u);
        CHECK(outliers == 0u);
        CHECK(edgeTies <= 16u);
    };

    const XMFLOAT3 sunDir{ -0.25f, 0.15f, -0.95f };
    const XMFLOAT3 cam0{ 0.0f, 0.0f, 200.0f };
    const std::array<float, 4> widths{ 1024.0f, 3072.0f, 8192.0f, 20480.0f };

    DepthArrayTarget refArr, vsmArr;
    refArr.Create(dev, 2048u, 2048u, 4u);
    vsmArr.Create(dev, 2048u, 2048u, 4u);

    // ---- 1. Single-view 2048x2048 VSM-Lite lifecycle (cold -> stationary -> diagonal pan -> eviction -> combined -> sun turn -> SW honesty) ----
    {
        vsmBatcher.InvalidateVsmCache();

        // 1a. Cold populate (2048x2048, 16x16 grid of 128x128 pages) + SW raster honesty (stays off at 2048!)
        refArr.ClearSlice(ctx, 0u);
        vsmArr.ClearSlice(ctx, 0u);
        auto dRef0 = makeDescWH(0u, 2048u, 2048u, widths[1], cam0, sunDir, refArr.dsvs[0].Get(), false);
        auto dVsm0 = makeDescWH(0u, 2048u, 2048u, widths[1], cam0, sunDir, vsmArr.dsvs[0].Get(), true, /*sw=*/true);
        ShadowCascadeStats sCold{};
        REQUIRE(refBatcher.RenderCascade(dRef0, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dVsm0, &sCold));
        CHECK(sCold.valid);
        CHECK(sCold.overflowFlags == 0u);
        CHECK(sCold.vsmDirtyPages == 256u);
        CHECK(sCold.vsmCachedPages == 0u);
        CHECK_FALSE(sCold.vsmCacheHit);
        CHECK(sCold.swChunks == 0u);
        CHECK(sCold.swTris == 0u);
        checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);

        // 1b. Stationary 0-dirty-page skip (1 composite draw, 0 compute dispatches, exact parity!)
        vsmArr.ClearSlice(ctx, 0u);
        ShadowCascadeStats sHit{};
        REQUIRE(vsmBatcher.RenderCascade(dVsm0, &sHit));
        CHECK(sHit.valid);
        CHECK(sHit.vsmCacheHit);
        CHECK(sHit.vsmDirtyPages == 0u);
        CHECK(sHit.vsmCachedPages == 256u);
        CHECK(sHit.indirectDraws == 1u);
        checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);

        // 1c. Dynamic actor depth preservation on 2048x2048 (close depth 0.05f stays untouched!)
        vsmArr.ClearSlice(ctx, 0u, 0.05f);
        REQUIRE(vsmBatcher.RenderCascade(dVsm0, nullptr));
        const auto dynD = vsmArr.ReadSlice(ctx, 0u);
        std::uint32_t clobbered = 0u;
        for (float z : dynD) {
            if (z > 0.05001f) ++clobbered;
        }
        CHECK(clobbered == 0u);

        // 1d. Diagonal pan across 3 frames on 2048x2048 (exact border strip invalidation + 128x128 page math)
        XMFLOAT3 camCur = cam0;
        for (int step = 1; step <= 3; ++step) {
            camCur = { cam0.x + step * 48.0f, cam0.y + step * 30.0f, cam0.z };
            refArr.ClearSlice(ctx, 0u);
            vsmArr.ClearSlice(ctx, 0u);
            auto dRefP = makeDescWH(0u, 2048u, 2048u, widths[1], camCur, sunDir, refArr.dsvs[0].Get(), false);
            auto dVsmP = makeDescWH(0u, 2048u, 2048u, widths[1], camCur, sunDir, vsmArr.dsvs[0].Get(), true);
            ShadowCascadeStats sPan{};
            REQUIRE(refBatcher.RenderCascade(dRefP, nullptr));
            REQUIRE(vsmBatcher.RenderCascade(dVsmP, &sPan));
            CHECK(sPan.valid);
            CHECK(sPan.overflowFlags == 0u);
            CHECK_FALSE(sPan.vsmCacheHit);
            CHECK(sPan.vsmDirtyPages > 0u);
            CHECK(sPan.vsmDirtyPages < 64u); // small pan exposes only a narrow L-strip of 128x128-equivalent pages!
            CHECK(sPan.vsmCachedPages > 192u);
            checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);
        }

        // 1e. Dynamic sphere dirty page invalidation on 2048x2048 (evict center sphere -> localized 128x128 pages!)
        REQUIRE(refBatcher.SetInstanceHidden(12u, true));
        REQUIRE(vsmBatcher.SetInstanceHidden(12u, true));
        refArr.ClearSlice(ctx, 0u);
        vsmArr.ClearSlice(ctx, 0u);
        auto dRefE = makeDescWH(0u, 2048u, 2048u, widths[1], camCur, sunDir, refArr.dsvs[0].Get(), false);
        auto dVsmE = makeDescWH(0u, 2048u, 2048u, widths[1], camCur, sunDir, vsmArr.dsvs[0].Get(), true);
        ShadowCascadeStats sEvict{};
        REQUIRE(refBatcher.RenderCascade(dRefE, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dVsmE, &sEvict));
        CHECK(sEvict.valid);
        CHECK_FALSE(sEvict.vsmCacheHit);
        CHECK(sEvict.vsmDirtyPages > 0u);
        CHECK(sEvict.vsmDirtyPages < 32u); // strictly localized 128x128 pages!
        CHECK(sEvict.vsmCachedPages > 224u);
        checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);

        // 1f. Combined pan + un-hide eviction on the same 2048x2048 frame (exercises shift-carry + PSShadowVsmShift >> 7!)
        REQUIRE(refBatcher.SetInstanceHidden(12u, false));
        REQUIRE(vsmBatcher.SetInstanceHidden(12u, false));
        const XMFLOAT3 camComb{ camCur.x + 60.0f, camCur.y - 36.0f, camCur.z };
        refArr.ClearSlice(ctx, 0u);
        vsmArr.ClearSlice(ctx, 0u);
        auto dRefC = makeDescWH(0u, 2048u, 2048u, widths[1], camComb, sunDir, refArr.dsvs[0].Get(), false);
        auto dVsmC = makeDescWH(0u, 2048u, 2048u, widths[1], camComb, sunDir, vsmArr.dsvs[0].Get(), true);
        ShadowCascadeStats sComb{};
        REQUIRE(refBatcher.RenderCascade(dRefC, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dVsmC, &sComb));
        CHECK(sComb.valid);
        CHECK(sComb.vsmDirtyPages > 0u);
        CHECK(sComb.vsmDirtyPages < 96u);
        checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);

        // 1g. Sun rotation -> direct-to-atlas bypass (3 draws, no composite), then settled repopulate -> hit!
        const XMFLOAT3 sunRot{ -0.45f, 0.35f, -0.82f };
        refArr.ClearSlice(ctx, 0u);
        vsmArr.ClearSlice(ctx, 0u);
        auto dRefR = makeDescWH(0u, 2048u, 2048u, widths[1], camComb, sunRot, refArr.dsvs[0].Get(), false);
        auto dVsmR = makeDescWH(0u, 2048u, 2048u, widths[1], camComb, sunRot, vsmArr.dsvs[0].Get(), true);
        ShadowCascadeStats sRot{}, sRepop{}, sRotHit{};
        REQUIRE(refBatcher.RenderCascade(dRefR, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dVsmR, &sRot));
        CHECK(sRot.vsmDirtyPages == 256u);
        CHECK_FALSE(sRot.vsmCacheHit);
        CHECK(sRot.indirectDraws == 3u); // bypassed VSM composite while sun rotated
        checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);
        vsmArr.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(dVsmR, &sRepop));
        CHECK(sRepop.vsmDirtyPages == 256u);
        vsmArr.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(dVsmR, &sRotHit));
        CHECK(sRotHit.vsmCacheHit);
        CHECK(sRotHit.vsmDirtyPages == 0u);
        CHECK(sRotHit.indirectDraws == 1u);
        checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);
    }

    // ---- 2. Multi-View 4-Cascade 2048x2048 VSM-Lite (cold -> 0-dispatch stationary -> diagonal pan -> partial eviction) ----
    {
        vsmBatcher.InvalidateVsmCache();
        auto build4 = [&](XMFLOAT3 cam, const DepthArrayTarget& tgt, bool vsm) {
            std::array<ShadowCascadeDesc, 4> d{};
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                d[ci] = makeDescWH(ci, 2048u, 2048u, widths[ci], cam, sunDir, tgt.dsvs[ci].Get(), vsm);
            }
            return d;
        };

        // 2a. Cold 4-cascade 2048x2048 MV VSM
        refArr.ClearAll(ctx);
        vsmArr.ClearAll(ctx);
        auto refD0 = build4(cam0, refArr, false);
        auto mvD0 = build4(cam0, vsmArr, true);
        std::array<ShadowCascadeStats, 4> mvSt0{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) REQUIRE(refBatcher.RenderCascade(refD0[ci], nullptr));
        REQUIRE(vsmBatcher.RenderCascadesMultiView(mvD0, mvSt0));
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(mvSt0[ci].valid);
            CHECK(mvSt0[ci].overflowFlags == 0u);
            CHECK(mvSt0[ci].vsmDirtyPages == 256u);
            CHECK_FALSE(mvSt0[ci].vsmCacheHit);
            checkSliceParity(refArr.ReadSlice(ctx, ci), vsmArr.ReadSlice(ctx, ci), 2048u, 2048u);
        }

        // 2b. Stationary 4-cascade 2048x2048 MV VSM -> ALL 4 cache hits (0 compute dispatches!)
        vsmArr.ClearAll(ctx);
        std::array<ShadowCascadeStats, 4> mvSt1{};
        REQUIRE(vsmBatcher.RenderCascadesMultiView(mvD0, mvSt1));
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(mvSt1[ci].valid);
            CHECK(mvSt1[ci].vsmCacheHit);
            CHECK(mvSt1[ci].vsmDirtyPages == 0u);
            CHECK(mvSt1[ci].vsmCachedPages == 256u);
            CHECK(mvSt1[ci].indirectDraws == 1u);
            checkSliceParity(refArr.ReadSlice(ctx, ci), vsmArr.ReadSlice(ctx, ci), 2048u, 2048u);
        }

        // 2c. Diagonal pan across all 4 2048x2048 cascades
        const XMFLOAT3 camPan{ cam0.x + 48.0f, cam0.y + 30.0f, cam0.z };
        refArr.ClearAll(ctx);
        vsmArr.ClearAll(ctx);
        auto refDP = build4(camPan, refArr, false);
        auto mvDP = build4(camPan, vsmArr, true);
        std::array<ShadowCascadeStats, 4> mvStP{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) REQUIRE(refBatcher.RenderCascade(refDP[ci], nullptr));
        REQUIRE(vsmBatcher.RenderCascadesMultiView(mvDP, mvStP));
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            CHECK(mvStP[ci].valid);
            CHECK(mvStP[ci].overflowFlags == 0u);
            CHECK(mvStP[ci].vsmDirtyPages > 0u);
            CHECK(mvStP[ci].vsmDirtyPages < 128u);
            checkSliceParity(refArr.ReadSlice(ctx, ci), vsmArr.ReadSlice(ctx, ci), 2048u, 2048u);
        }

        // 2d. Localized outer-caster eviction (instance 0 at (-840,-840,200)): C0 stays stationary hit, C2 updates dirty 128x128 pages!
        REQUIRE(refBatcher.SetInstanceHidden(0u, true));
        REQUIRE(vsmBatcher.SetInstanceHidden(0u, true));
        refArr.ClearAll(ctx);
        vsmArr.ClearAll(ctx);
        std::array<ShadowCascadeStats, 4> mvStE{};
        for (std::uint32_t ci = 0; ci < 4u; ++ci) REQUIRE(refBatcher.RenderCascade(refDP[ci], nullptr));
        REQUIRE(vsmBatcher.RenderCascadesMultiView(mvDP, mvStE));
        CHECK(mvStE[0].vsmCacheHit);
        CHECK_FALSE(mvStE[2].vsmCacheHit);
        CHECK(mvStE[2].vsmDirtyPages > 0u);
        CHECK(mvStE[2].vsmDirtyPages < 64u);
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            checkSliceParity(refArr.ReadSlice(ctx, ci), vsmArr.ReadSlice(ctx, ci), 2048u, 2048u);
        }
        REQUIRE(refBatcher.SetInstanceHidden(0u, false));
        REQUIRE(vsmBatcher.SetInstanceHidden(0u, false));
    }

    // ---- 3. Mixed-size Multi-View VSM pan (2048x2048 + 1024x1024 -> EnsureVsmScratch safety) & asymmetric 2048x1024 ----
    {
        vsmBatcher.InvalidateVsmCache();
        DepthArrayTarget ref1024, vsm1024, refRect, vsmRect;
        ref1024.Create(dev, 1024u, 1024u, 1u);
        vsm1024.Create(dev, 1024u, 1024u, 1u);
        refRect.Create(dev, 2048u, 1024u, 1u);
        vsmRect.Create(dev, 2048u, 1024u, 1u);

        // Mixed-size MV: cascade 0 = 2048x2048, cascade 1 = 1024x1024, cold -> pan!
        for (int f = 0; f < 2; ++f) {
            const XMFLOAT3 camF{ cam0.x + f * 48.0f, cam0.y + f * 24.0f, cam0.z };
            refArr.ClearSlice(ctx, 0u);
            vsmArr.ClearSlice(ctx, 0u);
            ref1024.ClearSlice(ctx, 0u);
            vsm1024.ClearSlice(ctx, 0u);
            auto r0 = makeDescWH(0u, 2048u, 2048u, widths[1], camF, sunDir, refArr.dsvs[0].Get(), false);
            auto r1 = makeDescWH(1u, 1024u, 1024u, widths[2], camF, sunDir, ref1024.dsvs[0].Get(), false);
            std::array<ShadowCascadeDesc, 2> mvMixed{
                makeDescWH(0u, 2048u, 2048u, widths[1], camF, sunDir, vsmArr.dsvs[0].Get(), true),
                makeDescWH(1u, 1024u, 1024u, widths[2], camF, sunDir, vsm1024.dsvs[0].Get(), true)
            };
            std::array<ShadowCascadeStats, 2> stMixed{};
            REQUIRE(refBatcher.RenderCascade(r0, nullptr));
            REQUIRE(refBatcher.RenderCascade(r1, nullptr));
            REQUIRE(vsmBatcher.RenderCascadesMultiView(mvMixed, stMixed));
            if (f == 1) {
                CHECK(stMixed[0].vsmDirtyPages > 0u);
                CHECK(stMixed[0].vsmDirtyPages < 128u);
                CHECK(stMixed[1].vsmDirtyPages > 0u);
                CHECK(stMixed[1].vsmDirtyPages < 128u);
            }
            checkSliceParity(refArr.ReadSlice(ctx, 0u), vsmArr.ReadSlice(ctx, 0u), 2048u, 2048u);
            checkSliceParity(ref1024.ReadSlice(ctx, 0u), vsm1024.ReadSlice(ctx, 0u), 1024u, 1024u);
        }

        // Asymmetric 2048x1024 (128x64 pages: shiftX=7, shiftY=6): cold -> stationary hit -> eviction!
        vsmBatcher.InvalidateVsmCache();
        refRect.ClearSlice(ctx, 0u);
        vsmRect.ClearSlice(ctx, 0u);
        auto dRefRect = makeDescWH(0u, 2048u, 1024u, widths[1], cam0, sunDir, refRect.dsvs[0].Get(), false);
        auto dVsmRect = makeDescWH(0u, 2048u, 1024u, widths[1], cam0, sunDir, vsmRect.dsvs[0].Get(), true);
        ShadowCascadeStats sRCold{}, sRHit{}, sREvict{};
        REQUIRE(refBatcher.RenderCascade(dRefRect, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dVsmRect, &sRCold));
        CHECK(sRCold.vsmDirtyPages == 256u);
        checkSliceParity(refRect.ReadSlice(ctx, 0u), vsmRect.ReadSlice(ctx, 0u), 2048u, 1024u);

        vsmRect.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(dVsmRect, &sRHit));
        CHECK(sRHit.vsmCacheHit);
        CHECK(sRHit.vsmDirtyPages == 0u);
        checkSliceParity(refRect.ReadSlice(ctx, 0u), vsmRect.ReadSlice(ctx, 0u), 2048u, 1024u);

        REQUIRE(refBatcher.SetInstanceHidden(12u, true));
        REQUIRE(vsmBatcher.SetInstanceHidden(12u, true));
        refRect.ClearSlice(ctx, 0u);
        vsmRect.ClearSlice(ctx, 0u);
        REQUIRE(refBatcher.RenderCascade(dRefRect, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dVsmRect, &sREvict));
        CHECK_FALSE(sREvict.vsmCacheHit);
        CHECK(sREvict.vsmDirtyPages > 0u);
        CHECK(sREvict.vsmDirtyPages < 64u);
        checkSliceParity(refRect.ReadSlice(ctx, 0u), vsmRect.ReadSlice(ctx, 0u), 2048u, 1024u);
        REQUIRE(refBatcher.SetInstanceHidden(12u, false));
        REQUIRE(vsmBatcher.SetInstanceHidden(12u, false));
    }

    // ---- 4. >2048 (4096x4096) gracefully falls back to Cluster-DAG without enabling VSM cache ----
    {
        vsmBatcher.InvalidateVsmCache();
        DepthArrayTarget tgt4k;
        tgt4k.Create(dev, 4096u, 4096u, 1u);
        auto d4k = makeDescWH(0u, 4096u, 4096u, widths[1], cam0, sunDir, tgt4k.dsvs[0].Get(), true);
        ShadowCascadeStats s4k0{}, s4k1{};
        tgt4k.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(d4k, &s4k0));
        tgt4k.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(d4k, &s4k1));
        CHECK(s4k1.valid);
        CHECK(s4k1.overflowFlags == 0u);
        CHECK_FALSE(s4k1.vsmCacheHit);
        CHECK(s4k1.opaqueTris > 0u);
    }

    // ---- 5. Forced VSM scratch allocation failure during pan: safe fallback & zero stale shadow ----
    {
        // Single-view 2048x2048: populate -> pan with forced scratch failure -> stop camera -> recover.
        vsmBatcher.InvalidateVsmCache();
        DepthArrayTarget refFailTgt, vsmFailTgt;
        refFailTgt.Create(dev, 2048u, 2048u, 1u);
        vsmFailTgt.Create(dev, 2048u, 2048u, 1u);
        const DirectX::XMFLOAT3 camPanFail{ cam0.x + 128.0f, cam0.y + 64.0f, cam0.z };
        auto dFailCold = makeDescWH(0u, 2048u, 2048u, widths[1], cam0, sunDir, vsmFailTgt.dsvs[0].Get(), true);
        auto dFailPanRef = makeDescWH(0u, 2048u, 2048u, widths[1], camPanFail, sunDir, refFailTgt.dsvs[0].Get(), false);
        auto dFailPanVsm = makeDescWH(0u, 2048u, 2048u, widths[1], camPanFail, sunDir, vsmFailTgt.dsvs[0].Get(), true);
        ShadowCascadeStats sCold{}, sFailPan{}, sAfterFail{}, sRecovered{};
        vsmFailTgt.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(dFailCold, &sCold));
        CHECK(sCold.vsmDirtyPages == 256u);

        vsmBatcher.SetForceVsmScratchFailureForTests(true);
        refFailTgt.ClearSlice(ctx, 0u);
        vsmFailTgt.ClearSlice(ctx, 0u);
        REQUIRE(refBatcher.RenderCascade(dFailPanRef, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dFailPanVsm, &sFailPan));
        CHECK_FALSE(sFailPan.vsmCacheHit);
        checkSliceParity(refFailTgt.ReadSlice(ctx, 0u), vsmFailTgt.ReadSlice(ctx, 0u), 2048u, 2048u);

        // Camera stops on the next frame: must NOT composite stale unshifted cache; must cold-redraw!
        vsmBatcher.SetForceVsmScratchFailureForTests(false);
        vsmFailTgt.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(dFailPanVsm, &sAfterFail));
        CHECK_FALSE(sAfterFail.vsmCacheHit);
        CHECK(sAfterFail.vsmDirtyPages == 256u);
        checkSliceParity(refFailTgt.ReadSlice(ctx, 0u), vsmFailTgt.ReadSlice(ctx, 0u), 2048u, 2048u);

        // Subsequent stationary frame cleanly resumes VSM cache hit.
        vsmFailTgt.ClearSlice(ctx, 0u);
        REQUIRE(vsmBatcher.RenderCascade(dFailPanVsm, &sRecovered));
        CHECK(sRecovered.vsmCacheHit);
        CHECK(sRecovered.vsmDirtyPages == 0u);
        checkSliceParity(refFailTgt.ReadSlice(ctx, 0u), vsmFailTgt.ReadSlice(ctx, 0u), 2048u, 2048u);

        // Multi-view 4x 2048x2048: populate -> pan with forced scratch failure -> all 4 cascades still draw!
        vsmBatcher.InvalidateVsmCache();
        DepthArrayTarget refMvFail, vsmMvFail;
        refMvFail.Create(dev, 2048u, 2048u, 4u);
        vsmMvFail.Create(dev, 2048u, 2048u, 4u);
        std::array<ShadowCascadeDesc, 4> mvCold{}, mvPanRef{}, mvPanVsm{};
        for (std::uint32_t c = 0; c < 4u; ++c) {
            mvCold[c] = makeDescWH(c, 2048u, 2048u, widths[c], cam0, sunDir, vsmMvFail.dsvs[c].Get(), true);
            mvPanRef[c] = makeDescWH(c, 2048u, 2048u, widths[c], camPanFail, sunDir, refMvFail.dsvs[c].Get(), false);
            mvPanVsm[c] = makeDescWH(c, 2048u, 2048u, widths[c], camPanFail, sunDir, vsmMvFail.dsvs[c].Get(), true);
        }
        std::array<ShadowCascadeStats, 4> stCold{}, stFail{}, stRecov{};
        vsmMvFail.ClearAll(ctx);
        REQUIRE(vsmBatcher.RenderCascadesMultiView(mvCold, stCold));

        vsmBatcher.SetForceVsmScratchFailureForTests(true);
        refMvFail.ClearAll(ctx);
        vsmMvFail.ClearAll(ctx);
        REQUIRE(refBatcher.RenderCascadesMultiView(mvPanRef));
        REQUIRE(vsmBatcher.RenderCascadesMultiView(mvPanVsm, stFail));
        for (std::uint32_t c = 0; c < 4u; ++c) {
            CHECK_FALSE(stFail[c].vsmCacheHit);
            checkSliceParity(refMvFail.ReadSlice(ctx, c), vsmMvFail.ReadSlice(ctx, c), 2048u, 2048u);
        }
        vsmBatcher.SetForceVsmScratchFailureForTests(false);
        vsmMvFail.ClearAll(ctx);
        REQUIRE(vsmBatcher.RenderCascadesMultiView(mvPanVsm, stRecov));
        for (std::uint32_t c = 0; c < 4u; ++c) {
            CHECK_FALSE(stRecov[c].vsmCacheHit);
            CHECK(stRecov[c].vsmDirtyPages == 256u);
            checkSliceParity(refMvFail.ReadSlice(ctx, c), vsmMvFail.ReadSlice(ctx, c), 2048u, 2048u);
        }
    }

    RequireCleanDebugLayer(g, "vsm-2048");
}

TEST_CASE("Track 2 M0: UE 5.8 WPO Disable Distance keeps VSM-Lite shadow pages 100% clean past cutoff",
          "[stage3a][shadows][vsm][wpo-cutoff]")
{
    Gpu g = MakeGpu(true);
    ID3D11Device* dev = g.device.Get();
    ID3D11DeviceContext* ctx = g.ctx.Get();

    // Tall vertical tree mesh: x/y in [-25, 25], z in [0, 900] (base pinned at z = 0, crown at z = 900).
    ShadowMeshData treeMesh;
    const float w = 25.0f, h = 900.0f;
    treeMesh.vertices = {
        { -w, -w, 0.f, 0.f, 0.f }, {  w, -w, 0.f, 1.f, 0.f }, {  w,  w, 0.f, 1.f, 1.f }, { -w,  w, 0.f, 0.f, 1.f },
        { -w, -w, h,   0.f, 0.f }, {  w, -w, h,   1.f, 0.f }, {  w,  w, h,   1.f, 1.f }, { -w,  w, h,   0.f, 1.f }
    };
    treeMesh.indices = {
        0,1,5, 0,5,4,  1,2,6, 1,6,5,  2,3,7, 2,7,6,  3,0,4, 3,4,7,  4,5,6, 4,6,7,  0,3,2, 0,2,1
    };
    treeMesh.localSphere = { 0.f, 0.f, 450.f, 460.f };
    treeMesh.isDoubleSided = true;

    ShadowMeshData rockMesh = MakeSphereShadowMesh(16, 12);
    std::vector<ShadowMeshData> meshes{ treeMesh, rockMesh };

    // Two swaying trees + one static rock:
    //   Tree 0 at (-1200, 0, 0): near camera (0, 0) -> dist 1200
    //   Tree 1 at (+3200, 0, 0): far from camera (0, 0) -> dist 3200
    //   Static rock at (0, +1600, 120)
    std::vector<ShadowInstanceData> instances;
    auto addTreeInst = [&](float x, float y) {
        Xform xf{};
        xf.tx = x; xf.ty = y; xf.tz = 0.0;
        auto inst = MakeInstance(0u, meshes[0], xf);
        inst.flags |= kShadowFlagDoubleSided | kShadowFlagTreeSway;
        instances.push_back(inst);
    };
    addTreeInst(-1200.f, 0.f);
    addTreeInst(+3200.f, 0.f);
    {
        Xform xr{};
        xr.tx = 0.0; xr.ty = 1600.0; xr.tz = 120.0;
        xr.sx = xr.sy = xr.sz = 120.0f;
        instances.push_back(MakeInstance(1u, meshes[1], xr));
    }

    ShadowCascadeBatcher refBatcher, vsmBatcher, mvBatcher;
    InitBatcherOrFail(g, refBatcher);
    InitBatcherOrFail(g, vsmBatcher);
    InitBatcherOrFail(g, mvBatcher);
    std::string err;
    REQUIRE(refBatcher.UploadSceneWithDag(meshes, instances, &err));
    REQUIRE(vsmBatcher.UploadSceneWithDag(meshes, instances, &err));
    REQUIRE(mvBatcher.UploadSceneWithDag(meshes, instances, &err));

    Atlas refAtlas, vsmAtlas, mvAtlas;
    refAtlas.Create(dev);
    vsmAtlas.Create(dev);
    mvAtlas.Create(dev);

    const XMFLOAT3 sunDir{ -0.25f, 0.15f, -0.95f };
    auto makeCascade = [&](std::uint32_t ci, float width, XMFLOAT3 cam, XMFLOAT3 wpoCam,
                           XMFLOAT4 wind, float disableDist, ID3D11DepthStencilView* dsv, bool vsm) {
        const XMVECTOR lightDir = XMVector3Normalize(XMLoadFloat3(&sunDir));
        const XMVECTOR up = XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
        const float texel = width / static_cast<float>(kQuadSize);
        const XMMATRIX lightBasis = XMMatrixLookAtLH(XMVectorScale(lightDir, -2048.0f), XMVectorZero(), up);
        const XMVECTOR camLS = XMVector3TransformCoord(XMLoadFloat3(&cam), lightBasis);
        const float snapX = XMVectorGetX(camLS) - std::floor(XMVectorGetX(camLS) / texel) * texel;
        const float snapY = XMVectorGetY(camLS) - std::floor(XMVectorGetY(camLS) / texel) * texel;
        const float snapZ = XMVectorGetZ(XMVector3TransformNormal(XMLoadFloat3(&cam), lightBasis));
        const XMMATRIX viewRel = XMMatrixLookAtLH(XMVectorScale(lightDir, -4096.0f), XMVectorZero(), up);
        const XMMATRIX proj = XMMatrixOrthographicOffCenterLH(
            -0.5f * width - snapX, 0.5f * width - snapX,
            -0.5f * width - snapY, 0.5f * width - snapY,
            1.0f - snapZ, 12000.0f - snapZ);
        ShadowCascadeDesc d{};
        d.cascadeIndex = ci;
        XMStoreFloat4x4(&d.viewProjRel, XMMatrixMultiply(viewRel, proj));
        d.posAdjust = cam;
        d.hasClipPlanes = false;
        d.clampedPancake = true;
        d.viewport = QuadrantViewport(ci);
        d.scissorRect = QuadrantRect(ci);
        d.shadowDSV = dsv;
        d.errorTexels = 1.0f;
        d.enableVsmPageCache = vsm;
        d.treeWind = wind;
        d.wpoCameraPos = wpoCam;
        d.hasWpoCameraPos = true;
        d.treeSwayDisableDistance = disableDist;
        return d;
    };

    auto diffQuad = [&](const std::vector<float>& a, const std::vector<float>& b, std::uint32_t q, float tol = 1e-4f) {
        const UINT ox = (q & 1u) * kQuadSize;
        const UINT oy = (q >> 1u) * kQuadSize;
        std::size_t diffs = 0u;
        for (UINT y = 0u; y < kQuadSize; ++y)
            for (UINT x = 0u; x < kQuadSize; ++x)
                if (std::fabs(At(a, ox + x, oy + y) - At(b, ox + x, oy + y)) > tol)
                    ++diffs;
        return diffs;
    };

    const XMFLOAT3 camCenter{ 0.f, 0.f, 200.f };
    const XMFLOAT4 stillWind{ 0.f, 0.f, 0.f, 0.f };
    const XMFLOAT4 windT1{ 1.f, 0.f, 90.f, 1.2f };
    const XMFLOAT4 windT2{ 1.f, 0.f, 90.f, 3.8f };

    // 1. Cutoff = 500 -> BOTH trees (dist 1200 & 3200) are beyond cutoff -> 100% static + 0 dirty VSM pages!
    refAtlas.Clear(ctx);
    vsmAtlas.Clear(ctx);
    REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, stillWind, 0.f, refAtlas.dsv.Get(), false), nullptr));
    const auto stillRef = refAtlas.Read(ctx);

    ShadowCascadeStats stCold{}, stHit1{}, stHit2{};
    REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 500.f, vsmAtlas.dsv.Get(), true), &stCold));
    CHECK(stCold.vsmDirtyPages == 256u);
    CHECK(diffQuad(stillRef, vsmAtlas.Read(ctx), 0u) == 0u); // Matches still reference bit-for-bit!

    vsmAtlas.Clear(ctx);
    REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 500.f, vsmAtlas.dsv.Get(), true), &stHit1));
    CHECK(stHit1.vsmDirtyPages == 0u);
    CHECK(stHit1.vsmCachedPages == 256u);
    CHECK(stHit1.vsmCacheHit);
    CHECK(stHit1.indirectDraws == 1u);
    CHECK(diffQuad(stillRef, vsmAtlas.Read(ctx), 0u) == 0u);

    vsmAtlas.Clear(ctx);
    REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, { 0.f, 1.f, 90.f, 6.4f }, 500.f, vsmAtlas.dsv.Get(), true), &stHit2));
    CHECK(stHit2.vsmDirtyPages == 0u);
    CHECK(stHit2.vsmCacheHit);

    // 2. Cutoff = 2000 -> Tree 0 (dist 1200) actively sways, Tree 1 (dist 3200) stays static!
    //    VSM dirties ONLY localized pages around Tree 0 (< 48 of 256) and matches non-VSM reference bit-for-bit.
    refAtlas.Clear(ctx);
    vsmAtlas.Clear(ctx);
    ShadowCascadeStats stNear1{}, stNear2{};
    REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, refAtlas.dsv.Get(), false), nullptr));
    REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, vsmAtlas.dsv.Get(), true), &stNear1));
    CHECK(stNear1.vsmDirtyPages > 0u);
    CHECK(stNear1.vsmDirtyPages < 48u); // strictly localized to Tree 0!
    CHECK(stNear1.vsmCachedPages > 208u);
    const auto swayedRef1 = refAtlas.Read(ctx);
    CHECK(diffQuad(stillRef, swayedRef1, 0u) > 20u); // Tree 0 shadow genuinely moved!
    CHECK(diffQuad(swayedRef1, vsmAtlas.Read(ctx), 0u) == 0u);

    refAtlas.Clear(ctx);
    vsmAtlas.Clear(ctx);
    REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 2000.f, refAtlas.dsv.Get(), false), nullptr));
    REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 2000.f, vsmAtlas.dsv.Get(), true), &stNear2));
    CHECK(stNear2.vsmDirtyPages > 0u);
    CHECK(stNear2.vsmDirtyPages < 48u);
    CHECK(diffQuad(refAtlas.Read(ctx), vsmAtlas.Read(ctx), 0u) == 0u);

    // 3. Swaying -> static transition (Tree 0 crosses past cutoff=500):
    //    Invalidates ONCE to bake exact static rest pose (0 stale deflected pixels!), then 0 dirty pages next frame!
    vsmAtlas.Clear(ctx);
    ShadowCascadeStats stTrans{}, stPost{};
    REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 500.f, vsmAtlas.dsv.Get(), true), &stTrans));
    CHECK(stTrans.vsmDirtyPages > 0u);
    CHECK(stTrans.vsmDirtyPages < 48u);
    CHECK(diffQuad(stillRef, vsmAtlas.Read(ctx), 0u) == 0u); // Zero stale deflected pixels!

    vsmAtlas.Clear(ctx);
    REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, { 1.f, 0.f, 90.f, 9.1f }, 500.f, vsmAtlas.dsv.Get(), true), &stPost));
    CHECK(stPost.vsmDirtyPages == 0u);
    CHECK(stPost.vsmCachedPages == 256u);
    CHECK(stPost.vsmCacheHit);
    CHECK(diffQuad(stillRef, vsmAtlas.Read(ctx), 0u) == 0u);

    // 4. Multi-View VSM parity: Cascade 0 (near cutoff=2000, Tree 0 sways) + Cascade 1 (far cutoff=500, 0 dirty pages!)
    mvAtlas.Clear(ctx);
    std::array<ShadowCascadeDesc, 2> mvCold{
        makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, mvAtlas.dsv.Get(), true),
        makeCascade(1u, 10000.f, camCenter, camCenter, windT1, 500.f, mvAtlas.dsv.Get(), true)
    };
    std::array<ShadowCascadeStats, 2> mvSt0{}, mvSt1{};
    REQUIRE(mvBatcher.RenderCascadesMultiView(mvCold, mvSt0));
    CHECK(mvSt0[0].vsmDirtyPages == 256u);
    CHECK(mvSt0[1].vsmDirtyPages == 256u);

    refAtlas.Clear(ctx);
    mvAtlas.Clear(ctx);
    REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 2000.f, refAtlas.dsv.Get(), false), nullptr));
    REQUIRE(refBatcher.RenderCascade(makeCascade(1u, 10000.f, camCenter, camCenter, stillWind, 0.f, refAtlas.dsv.Get(), false), nullptr));
    std::array<ShadowCascadeDesc, 2> mvWarm{
        makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 2000.f, mvAtlas.dsv.Get(), true),
        makeCascade(1u, 10000.f, camCenter, camCenter, windT2, 500.f, mvAtlas.dsv.Get(), true)
    };
    REQUIRE(mvBatcher.RenderCascadesMultiView(mvWarm, mvSt1));
    CHECK(mvSt1[0].vsmDirtyPages > 0u);
    CHECK(mvSt1[0].vsmDirtyPages < 48u);
    CHECK(mvSt1[1].vsmDirtyPages == 0u);
    CHECK(mvSt1[1].vsmCachedPages == 256u);
    CHECK(mvSt1[1].vsmCacheHit);
    const auto mvRef = refAtlas.Read(ctx);
    const auto mvRes = mvAtlas.Read(ctx);
    CHECK(diffQuad(mvRef, mvRes, 0u) == 0u);
    CHECK(diffQuad(mvRef, mvRes, 1u) == 0u);

    // 5. Fade band (0.8*D .. D): Tree 0 at dist 1200 with cutoff = 1333.3f sits at 0.9*D (half smoothstep fade).
    //    Verify shadow differs from BOTH stillRef AND full-sway (cutoff = 5000.f) and matches VSM bit-for-bit.
    {
        refAtlas.Clear(ctx);
        REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 5000.f, refAtlas.dsv.Get(), false), nullptr));
        const auto fullSwayRef = refAtlas.Read(ctx);
        refAtlas.Clear(ctx);
        vsmAtlas.Clear(ctx);
        vsmBatcher.InvalidateVsmCache();
        REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 1333.3f, refAtlas.dsv.Get(), false), nullptr));
        const auto midFadeRef = refAtlas.Read(ctx);
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 1333.3f, vsmAtlas.dsv.Get(), true), nullptr));
        CHECK(diffQuad(stillRef, midFadeRef, 0u) > 5u);
        CHECK(diffQuad(fullSwayRef, midFadeRef, 0u) > 5u);
        CHECK(diffQuad(midFadeRef, vsmAtlas.Read(ctx), 0u) == 0u);
    }

    // 6. Combined camera pan + localized tree sway (Tree 0 sways, Tree 1 static beyond cutoff = 2000).
    {
        vsmBatcher.InvalidateVsmCache();
        vsmAtlas.Clear(ctx);
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, vsmAtlas.dsv.Get(), true), nullptr));

        const XMFLOAT3 pannedCam{ 160.f, 0.f, 200.f };
        refAtlas.Clear(ctx);
        vsmAtlas.Clear(ctx);
        ShadowCascadeStats stPan{};
        REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, pannedCam, pannedCam, windT2, 2000.f, refAtlas.dsv.Get(), false), nullptr));
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, pannedCam, pannedCam, windT2, 2000.f, vsmAtlas.dsv.Get(), true), &stPan));
        CHECK(stPan.vsmDirtyPages > 0u);
        CHECK(stPan.vsmDirtyPages < 128u);
        CHECK(diffQuad(refAtlas.Read(ctx), vsmAtlas.Read(ctx), 0u) == 0u);
    }

    // 7. SetInstanceHidden on an actively swaying tree evicts its sway-padded footprint (0 stale deflected pixels).
    {
        vsmBatcher.InvalidateVsmCache();
        vsmAtlas.Clear(ctx);
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, vsmAtlas.dsv.Get(), true), nullptr));

        REQUIRE(refBatcher.SetInstanceHidden(0u, true));
        REQUIRE(vsmBatcher.SetInstanceHidden(0u, true));
        refAtlas.Clear(ctx);
        vsmAtlas.Clear(ctx);
        ShadowCascadeStats stHide{};
        REQUIRE(refBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 2000.f, refAtlas.dsv.Get(), false), nullptr));
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT2, 2000.f, vsmAtlas.dsv.Get(), true), &stHide));
        CHECK(stHide.vsmDirtyPages > 0u);
        CHECK(stHide.vsmDirtyPages < 48u);
        CHECK(diffQuad(refAtlas.Read(ctx), vsmAtlas.Read(ctx), 0u) == 0u);

        // Next frame with hidden swaying tree stays 100% cached (0 dirty pages).
        vsmAtlas.Clear(ctx);
        ShadowCascadeStats stHideHit{};
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, vsmAtlas.dsv.Get(), true), &stHideHit));
        CHECK(stHideHit.vsmDirtyPages == 0u);
        CHECK(stHideHit.vsmCacheHit);

        REQUIRE(refBatcher.SetInstanceHidden(0u, false));
        REQUIRE(vsmBatcher.SetInstanceHidden(0u, false));
    }

    // 8. SW shadow rasterizer coexistence: static small rock routes to SW (swChunks > 0), swaying tree stays on HW,
    //    and combined depth output matches HW-only reference within 1e-3 (<= 4 edge texels).
    {
        auto dHw = makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, refAtlas.dsv.Get(), false);
        auto dSw = makeCascade(0u, 10000.f, camCenter, camCenter, windT1, 2000.f, vsmAtlas.dsv.Get(), false);
        dSw.enableSwRaster = true;
        dSw.swMaxClusterExtentPx = 64.0f;
        refAtlas.Clear(ctx);
        vsmAtlas.Clear(ctx);
        ShadowCascadeStats stSw{};
        REQUIRE(refBatcher.RenderCascade(dHw, nullptr));
        REQUIRE(vsmBatcher.RenderCascade(dSw, &stSw));
        CHECK(stSw.swChunks > 0u);
        CHECK(diffQuad(refAtlas.Read(ctx), vsmAtlas.Read(ctx), 0u, 1e-3f) <= 4u);
    }

    // 9. Trees past the 80,000 u global sway fadeout stay 100% static with 0 dirty pages even when cutoff == 0 (L7).
    {
        const XMFLOAT3 farWpoCam{ 0.f, 95000.f, 200.f }; // > 95,000 u away from trees at y = 0
        vsmBatcher.InvalidateVsmCache();
        vsmAtlas.Clear(ctx);
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, farWpoCam, windT1, 0.f, vsmAtlas.dsv.Get(), true), nullptr));
        vsmAtlas.Clear(ctx);
        ShadowCascadeStats stFarHit{};
        REQUIRE(vsmBatcher.RenderCascade(makeCascade(0u, 10000.f, camCenter, farWpoCam, windT2, 0.f, vsmAtlas.dsv.Get(), true), &stFarHit));
        CHECK(stFarHit.vsmDirtyPages == 0u);
        CHECK(stFarHit.vsmCacheHit);
        CHECK(diffQuad(stillRef, vsmAtlas.Read(ctx), 0u) == 0u);
    }

    // 10. 2048x2048 VSM-Lite (128x128 pages, shift=7) + WPO Disable Distance coexistence:
    //     cutoff past both trees -> 0 dirty pages; cutoff splitting trees -> localized 128x128 page invalidation
    //     matching non-VSM 2048x2048 reference with 0 depth diff; swaying -> static restores exact static pose.
    {
        auto makeTarget2048 = [&](ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11DepthStencilView>& dsv, ComPtr<ID3D11Texture2D>& stage) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = 2048u; td.Height = 2048u; td.MipLevels = 1u; td.ArraySize = 1u;
            td.Format = DXGI_FORMAT_R32_TYPELESS; td.SampleDesc.Count = 1u;
            td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf())));
            D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
            dd.Format = DXGI_FORMAT_D32_FLOAT; dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
            REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(tex.Get(), &dd, dsv.ReleaseAndGetAddressOf())));
            td.Format = DXGI_FORMAT_R32_FLOAT; td.Usage = D3D11_USAGE_STAGING;
            td.BindFlags = 0u; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, nullptr, stage.ReleaseAndGetAddressOf())));
        };
        ComPtr<ID3D11Texture2D> refTex2k, vsmTex2k, refStage2k, vsmStage2k;
        ComPtr<ID3D11DepthStencilView> refDsv2k, vsmDsv2k;
        makeTarget2048(refTex2k, refDsv2k, refStage2k);
        makeTarget2048(vsmTex2k, vsmDsv2k, vsmStage2k);

        auto read2k = [&](ID3D11Texture2D* tex, ID3D11Texture2D* stage) {
            ctx->CopyResource(stage, tex);
            D3D11_MAPPED_SUBRESOURCE m{};
            REQUIRE(SUCCEEDED(ctx->Map(stage, 0u, D3D11_MAP_READ, 0u, &m)));
            std::vector<float> out(2048u * 2048u);
            for (UINT y = 0; y < 2048u; ++y)
                std::memcpy(out.data() + static_cast<std::size_t>(y) * 2048u,
                            static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch,
                            2048u * sizeof(float));
            ctx->Unmap(stage, 0u);
            return out;
        };
        auto diff2k = [](const std::vector<float>& a, const std::vector<float>& b) {
            std::size_t n = 0;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (std::fabs(a[i] - b[i]) > 1e-5f) ++n;
            return n;
        };
        auto makeCascade2k = [&](XMFLOAT4 wind, float disableDist, ID3D11DepthStencilView* dsv, bool vsm) {
            auto d = makeCascade(0u, 10000.f, camCenter, camCenter, wind, disableDist, dsv, vsm);
            d.viewport = { 0.f, 0.f, 2048.f, 2048.f, 0.f, 1.f };
            return d;
        };

        vsmBatcher.InvalidateVsmCache();
        ctx->ClearDepthStencilView(refDsv2k.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->ClearDepthStencilView(vsmDsv2k.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        REQUIRE(refBatcher.RenderCascade(makeCascade2k(windT1, 800.f, refDsv2k.Get(), false), nullptr));
        const auto still2k = read2k(refTex2k.Get(), refStage2k.Get());
        ShadowCascadeStats st2kCold{}, st2kHit{}, st2kSway{}, st2kStatic{}, st2kQuiet{};
        REQUIRE(vsmBatcher.RenderCascade(makeCascade2k(windT1, 800.f, vsmDsv2k.Get(), true), &st2kCold));
        CHECK(st2kCold.vsmDirtyPages == 256u);
        CHECK(diff2k(still2k, read2k(vsmTex2k.Get(), vsmStage2k.Get())) == 0u);

        // Both trees beyond 800 u cutoff: 2048x2048 VSM-Lite stays 100% clean (0 dirty pages).
        ctx->ClearDepthStencilView(vsmDsv2k.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        REQUIRE(vsmBatcher.RenderCascade(makeCascade2k(windT2, 800.f, vsmDsv2k.Get(), true), &st2kHit));
        CHECK(st2kHit.vsmDirtyPages == 0u);
        CHECK(st2kHit.vsmCacheHit);
        CHECK(diff2k(still2k, read2k(vsmTex2k.Get(), vsmStage2k.Get())) == 0u);

        // Raise cutoff to 2000 u: Tree 0 (1200 u) sways and dirties only localized 128x128 pages; exact parity vs ref.
        ctx->ClearDepthStencilView(refDsv2k.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->ClearDepthStencilView(vsmDsv2k.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        REQUIRE(refBatcher.RenderCascade(makeCascade2k(windT2, 2000.f, refDsv2k.Get(), false), nullptr));
        REQUIRE(vsmBatcher.RenderCascade(makeCascade2k(windT2, 2000.f, vsmDsv2k.Get(), true), &st2kSway));
        CHECK(st2kSway.vsmDirtyPages > 0u);
        CHECK(st2kSway.vsmDirtyPages < 32u);
        CHECK(diff2k(read2k(refTex2k.Get(), refStage2k.Get()), read2k(vsmTex2k.Get(), vsmStage2k.Get())) == 0u);

        // Drop cutoff back to 800 u: one-shot swaying -> static restoration, then 0 dirty pages next frame.
        ctx->ClearDepthStencilView(vsmDsv2k.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        REQUIRE(vsmBatcher.RenderCascade(makeCascade2k(windT2, 800.f, vsmDsv2k.Get(), true), &st2kStatic));
        CHECK(st2kStatic.vsmDirtyPages > 0u);
        CHECK(st2kStatic.vsmDirtyPages < 32u);
        CHECK(diff2k(still2k, read2k(vsmTex2k.Get(), vsmStage2k.Get())) == 0u);

        ctx->ClearDepthStencilView(vsmDsv2k.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        REQUIRE(vsmBatcher.RenderCascade(makeCascade2k(windT1, 800.f, vsmDsv2k.Get(), true), &st2kQuiet));
        CHECK(st2kQuiet.vsmDirtyPages == 0u);
        CHECK(st2kQuiet.vsmCacheHit);
        CHECK(diff2k(still2k, read2k(vsmTex2k.Get(), vsmStage2k.Get())) == 0u);
    }

    RequireCleanDebugLayer(g, "m0-wpo-vsm");
}
