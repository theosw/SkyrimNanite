// Track 7 M1 — Stage1 WARP + D3D11 Debug Layer GPU tests for NaniteBitstreamDecodeCS.hlsl.
// Verifies:
//   1. 100% BIT-EXACT CPU reference decode vs SM5.0 GPU compute decode across HighPrecision,
//      Balanced, 128-vertex clusters, uvMode=1, auxMode=3, and TreeCanopy density > 0.
//   2. GPU defense-in-depth fail-closed zeroing of ALL destination vertices/triangles and safe
//      cluster offset patching on malformed headers, count mismatches, vertex overflow, and
//      mid-stream corrupt index streams.
//   3. Zero D3D11 Debug Layer errors/warnings (when SNAN_TEST_D3D11_DEBUG=1 on WARP).
//   4. Rendered VisBuffer parity (UnifiedVisBuffer=true + default lit) between uncompressed and
//      GPU-transcoded clusters (zero cracks, zero overflow, tight MAE/depth parity).

#include "TestDevice.h"
#include "core/ClusterBitstreamCodec.h"
#include "core/DagBuilder.h"
#include "core/Quantization.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/SceneBuilder.h"
#include "viewer/TreeCanopy.h"

#include <DirectXMath.h>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{
using namespace DirectX;
using namespace snan;
using namespace snan::viewer;
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

constexpr float kPi = 3.14159265358979323846f;

std::vector<std::string> DrainInfoQueue(ID3D11Device* dev)
{
    std::vector<std::string> msgs;
    ComPtr<ID3D11InfoQueue> q;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&q))) || !q) return msgs;
    const UINT64 count = q->GetNumStoredMessagesAllowedByRetrievalFilter();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T len = 0;
        if (FAILED(q->GetMessage(i, nullptr, &len)) || len == 0) continue;
        std::vector<std::uint8_t> buf(len);
        auto* m = reinterpret_cast<D3D11_MESSAGE*>(buf.data());
        if (SUCCEEDED(q->GetMessage(i, m, &len)) &&
            (m->Severity == D3D11_MESSAGE_SEVERITY_CORRUPTION ||
             m->Severity == D3D11_MESSAGE_SEVERITY_ERROR ||
             m->Severity == D3D11_MESSAGE_SEVERITY_WARNING)) {
            msgs.emplace_back(m->pDescription, m->DescriptionByteLength ? m->DescriptionByteLength - 1 : 0);
        }
    }
    q->ClearStoredMessages();
    return msgs;
}

ComPtr<ID3D11ComputeShader> CompileBitstreamDecodeCs(ID3D11Device* dev)
{
    const fs::path shaderPath = fs::path(PROJECT_ROOT) / "src/viewer/Shaders/NaniteBitstreamDecodeCS.hlsl";
    ComPtr<ID3DBlob> blob, errs;
    const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_WARNINGS_ARE_ERRORS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
    const HRESULT hr = D3DCompileFromFile(shaderPath.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                          "BitstreamDecodeCS", "cs_5_0", flags, 0, &blob, &errs);
    if (FAILED(hr)) {
        std::string msg = errs ? std::string(static_cast<const char*>(errs->GetBufferPointer()), errs->GetBufferSize()) : "";
        FAIL("FXC compile failed for NaniteBitstreamDecodeCS.hlsl: " << msg);
    }
    ComPtr<ID3D11ComputeShader> cs;
    REQUIRE(SUCCEEDED(dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs)));
    return cs;
}

template <typename T>
void CreateSrvBuffer(ID3D11Device* dev, const std::vector<T>& data,
                     ComPtr<ID3D11Buffer>& buf, ComPtr<ID3D11ShaderResourceView>& srv)
{
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = static_cast<UINT>(std::max<std::size_t>(1u, data.size()) * sizeof(T));
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    d.StructureByteStride = sizeof(T);
    std::vector<T> dummy(1u);
    D3D11_SUBRESOURCE_DATA init{ data.empty() ? dummy.data() : data.data(), 0u, 0u };
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&d, &init, &buf)));
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_UNKNOWN;
    sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    sv.Buffer.FirstElement = 0u;
    sv.Buffer.NumElements = static_cast<UINT>(std::max<std::size_t>(1u, data.size()));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(buf.Get(), &sv, &srv)));
}

template <typename T>
void CreateUavBuffer(ID3D11Device* dev, const std::vector<T>& initData,
                     ComPtr<ID3D11Buffer>& buf, ComPtr<ID3D11UnorderedAccessView>& uav)
{
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = static_cast<UINT>(std::max<std::size_t>(1u, initData.size()) * sizeof(T));
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    d.StructureByteStride = sizeof(T);
    std::vector<T> dummy(1u);
    D3D11_SUBRESOURCE_DATA init{ initData.empty() ? dummy.data() : initData.data(), 0u, 0u };
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&d, &init, &buf)));
    D3D11_UNORDERED_ACCESS_VIEW_DESC uv{};
    uv.Format = DXGI_FORMAT_UNKNOWN;
    uv.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uv.Buffer.FirstElement = 0u;
    uv.Buffer.NumElements = static_cast<UINT>(std::max<std::size_t>(1u, initData.size()));
    REQUIRE(SUCCEEDED(dev->CreateUnorderedAccessView(buf.Get(), &uv, &uav)));
}

template <typename T>
std::vector<T> ReadbackBuffer(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Buffer* src, std::size_t count)
{
    D3D11_BUFFER_DESC d{};
    src->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0u;
    d.MiscFlags = 0u;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Buffer> stg;
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&d, nullptr, &stg)));
    ctx->CopyResource(stg.Get(), src);
    D3D11_MAPPED_SUBRESOURCE m{};
    REQUIRE(SUCCEEDED(ctx->Map(stg.Get(), 0u, D3D11_MAP_READ, 0u, &m)));
    std::vector<T> out(count);
    std::memcpy(out.data(), m.pData, count * sizeof(T));
    ctx->Unmap(stg.Get(), 0u);
    return out;
}

void RunDecodeDispatch(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs,
                       const std::vector<BitstreamDecodeCmdGpu>& cmds,
                       const std::vector<std::uint32_t>& bitstreamWords,
                       ID3D11UnorderedAccessView* poolVertsUav,
                       ID3D11UnorderedAccessView* poolTrisUav,
                       ID3D11UnorderedAccessView* clustersUav)
{
    ComPtr<ID3D11Buffer> cmdBuf, dataBuf, frameCb, dispatchCb;
    ComPtr<ID3D11ShaderResourceView> cmdSrv, dataSrv;
    CreateSrvBuffer(dev, cmds, cmdBuf, cmdSrv);
    CreateSrvBuffer(dev, bitstreamWords, dataBuf, dataSrv);

    NaniteFrameConstants fc{};
    D3D11_BUFFER_DESC fcd{};
    fcd.ByteWidth = sizeof(fc);
    fcd.Usage = D3D11_USAGE_DEFAULT;
    fcd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA fci{ &fc, 0u, 0u };
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&fcd, &fci, &frameCb)));

    NaniteDispatchConstants dc{};
    dc.params[0] = static_cast<std::uint32_t>(cmds.size());
    D3D11_BUFFER_DESC dcd{};
    dcd.ByteWidth = sizeof(dc);
    dcd.Usage = D3D11_USAGE_DEFAULT;
    dcd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA dci{ &dc, 0u, 0u };
    REQUIRE(SUCCEEDED(dev->CreateBuffer(&dcd, &dci, &dispatchCb)));

    ID3D11Buffer* cbs[2] = { frameCb.Get(), dispatchCb.Get() };
    ID3D11ShaderResourceView* srvs[2] = { cmdSrv.Get(), dataSrv.Get() };
    ID3D11UnorderedAccessView* uavs[3] = { poolVertsUav, poolTrisUav, clustersUav };
    ctx->CSSetConstantBuffers(0u, 2u, cbs);
    ctx->CSSetShaderResources(0u, 2u, srvs);
    ctx->CSSetUnorderedAccessViews(0u, 3u, uavs, nullptr);
    ctx->CSSetShader(cs, nullptr, 0u);
    ctx->Dispatch(static_cast<UINT>(cmds.size()), 1u, 1u);

    ID3D11ShaderResourceView* nullSrvs[2] = {};
    ID3D11UnorderedAccessView* nullUavs[3] = {};
    ctx->CSSetShaderResources(0u, 2u, nullSrvs);
    ctx->CSSetUnorderedAccessViews(0u, 3u, nullUavs, nullptr);
    ctx->CSSetShader(nullptr, nullptr, 0u);
}

SnanAsset MakeGpuTestDagSphere(float radius, int rings, int segs)
{
    RawSubmeshInput sm;
    sm.name = "bitstream_gpu_sphere";
    sm.material.baseColor[0] = 0.78f;
    sm.material.baseColor[1] = 0.64f;
    sm.material.baseColor[2] = 0.52f;
    sm.material.baseColor[3] = 1.0f;
    sm.hasVertexColors = true;
    for (int y = 0; y <= rings; ++y) {
        const float v = float(y) / float(rings);
        const float phi = v * kPi;
        for (int x = 0; x <= segs; ++x) {
            const float u = float(x) / float(segs);
            const float theta = u * 2.0f * kPi;
            const float sx = std::sin(phi) * std::cos(theta);
            const float sy = std::sin(phi) * std::sin(theta);
            const float sz = std::cos(phi);
            RawVertex rv{};
            rv.position = { sx * radius, sy * radius, sz * radius };
            rv.normal = { sx, sy, sz };
            rv.uv = { u * 2.5f, v * 1.5f };
            const std::uint32_t r = 190u + static_cast<std::uint32_t>(std::lround(65.0f * u));
            const std::uint32_t g = 180u + static_cast<std::uint32_t>(std::lround(75.0f * v));
            rv.color = r | (g << 8u) | (220u << 16u) | (255u << 24u);
            sm.vertices.push_back(rv);
        }
    }
    for (int y = 0; y < rings; ++y) {
        for (int x = 0; x < segs; ++x) {
            const std::uint32_t i0 = static_cast<std::uint32_t>(y * (segs + 1) + x);
            const std::uint32_t i1 = i0 + 1u;
            const std::uint32_t i2 = i0 + static_cast<std::uint32_t>(segs + 1);
            const std::uint32_t i3 = i2 + 1u;
            if (y != 0) { sm.indices.push_back(i0); sm.indices.push_back(i2); sm.indices.push_back(i1); }
            if (y != rings - 1) { sm.indices.push_back(i1); sm.indices.push_back(i2); sm.indices.push_back(i3); }
        }
    }
    DagBuildConfig cfg;
    SnanAsset asset;
    std::string err;
    REQUIRE(BuildSnanAsset({ sm }, cfg, asset, &err));
    return asset;
}

double ColorMae(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b)
{
    REQUIRE(a.size() == b.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (int c = 0; c < 4; ++c) {
            sum += std::abs(double((a[i] >> (c * 8)) & 0xFFu) - double((b[i] >> (c * 8)) & 0xFFu)) / 255.0;
        }
    }
    return a.empty() ? 0.0 : sum / static_cast<double>(a.size() * 4u);
}

} // namespace

TEST_CASE("NaniteBitstreamDecodeCS GPU decode is 100% bit-exact vs CPU reference across modes, 128-vert clusters, and TreeCanopy",
          "[stage1][gpu][bitstream]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx, D3D11_CREATE_DEVICE_DEBUG);
    auto cs = CompileBitstreamDecodeCs(dev.Get());

    // 1. Multi-cluster DagBuilder sphere encoded as SNBC v1 page (both HighPrecision & Balanced, with and without TreeCanopy).
    const SnanAsset sphere = MakeGpuTestDagSphere(45.0f, 28, 36);
    for (const BitstreamProfile profile : { BitstreamProfile::HighPrecision, BitstreamProfile::Balanced }) {
        for (const bool useCanopy : { false, true }) {
            CAPTURE(static_cast<int>(profile), useCanopy);
            BitstreamEncodeConfig cfg;
            cfg.profile = profile;
            cfg.stripAuxCanopyBits = useCanopy;

            std::vector<std::uint32_t> page;
            std::int8_t posExp = 0;
            std::string err;
            REQUIRE(EncodeAssetToBitstreamPage(sphere, cfg, page, &posExp, nullptr, &err));
            const std::uint32_t n = page[2];
            REQUIRE(n == sphere.clusters.size());

            BitstreamCanopyParams canopy{ { 2.0f, -3.0f, 1.5f }, { 0.02f, 0.02f, 0.02f }, useCanopy ? 0.8f : 0.0f };
            std::vector<std::vector<SnanGpuVertex>> cpuVerts;
            std::vector<std::vector<std::uint32_t>> cpuTris;
            REQUIRE(DecodeClusterBitstreamPage(page, cpuVerts, cpuTris, useCanopy ? &canopy : nullptr, &err));

            std::uint32_t totalV = 0u, totalT = 0u;
            std::vector<BitstreamDecodeCmdGpu> cmds(n);
            std::vector<SnanGpuCluster> clusters = sphere.clusters;
            for (std::uint32_t i = 0; i < n; ++i) {
                const std::uint32_t vc = UnpackClusterVertexCount(clusters[i].packedCounts);
                const std::uint32_t tc = UnpackClusterTriangleCount(clusters[i].packedCounts);
                clusters[i].vertexOffset = 0xDEAD0000u;
                clusters[i].triangleOffset = 0xBEEF0000u;
                cmds[i].clusterIndex = i;
                cmds[i].dstVertexOffset = totalV;
                cmds[i].dstTriangleOffset = totalT;
                cmds[i].srcWordOffset = page[4u + i];
                cmds[i].srcWordLimit = static_cast<std::uint32_t>(page.size());
                cmds[i].flags = kBitstreamDecodeFlagPatchCluster;
                if (useCanopy) {
                    std::copy_n(canopy.center, 3, cmds[i].canopyCenter);
                    cmds[i].canopyDensity = canopy.density;
                    std::copy_n(canopy.inverse, 3, cmds[i].canopyInverse);
                }
                totalV += vc;
                totalT += tc;
            }
            for (auto& cmd : cmds) {
                cmd.dstVertexCapacity = totalV;
                cmd.dstTriangleCapacity = totalT;
            }

            std::vector<SnanGpuVertex> initV(totalV);
            std::memset(initV.data(), 0xA5, initV.size() * sizeof(SnanGpuVertex));
            std::vector<std::uint32_t> initT(totalT, 0xDEADBEEFu);

            ComPtr<ID3D11Buffer> vBuf, tBuf, cBuf;
            ComPtr<ID3D11UnorderedAccessView> vUav, tUav, cUav;
            CreateUavBuffer(dev.Get(), initV, vBuf, vUav);
            CreateUavBuffer(dev.Get(), initT, tBuf, tUav);
            CreateUavBuffer(dev.Get(), clusters, cBuf, cUav);

            RunDecodeDispatch(dev.Get(), ctx.Get(), cs.Get(), cmds, page, vUav.Get(), tUav.Get(), cUav.Get());

            const auto gpuV = ReadbackBuffer<SnanGpuVertex>(dev.Get(), ctx.Get(), vBuf.Get(), totalV);
            const auto gpuT = ReadbackBuffer<std::uint32_t>(dev.Get(), ctx.Get(), tBuf.Get(), totalT);
            const auto gpuC = ReadbackBuffer<SnanGpuCluster>(dev.Get(), ctx.Get(), cBuf.Get(), n);

            for (std::uint32_t i = 0; i < n; ++i) {
                REQUIRE(gpuC[i].vertexOffset == cmds[i].dstVertexOffset);
                REQUIRE(gpuC[i].triangleOffset == cmds[i].dstTriangleOffset);
                const std::uint32_t vc = static_cast<std::uint32_t>(cpuVerts[i].size());
                const std::uint32_t tc = static_cast<std::uint32_t>(cpuTris[i].size());
                REQUIRE(std::memcmp(&gpuV[cmds[i].dstVertexOffset], cpuVerts[i].data(), vc * sizeof(SnanGpuVertex)) == 0);
                REQUIRE(std::memcmp(&gpuT[cmds[i].dstTriangleOffset], cpuTris[i].data(), tc * sizeof(std::uint32_t)) == 0);
            }
        }
    }

    // 2. 128-vertex + uvMode=1 (raw NaN/Inf f16) + auxMode=3 (raw 32-bit aux) + standalone (!PATCH_CLUSTER) bit-exactness.
    {
        std::vector<SnanGpuVertex> v128(128u);
        std::vector<std::uint32_t> t128(128u);
        for (std::uint32_t i = 0; i < 128u; ++i) {
            v128[i].pos[0] = float(i) * 1.25f - 80.0f;
            v128[i].pos[1] = std::sin(float(i)) * 30.0f;
            v128[i].pos[2] = std::cos(float(i)) * 20.0f;
            v128[i].octNormal = EncodeOctahedralSnorm16(std::sin(float(i)), std::cos(float(i)), 0.3f);
            v128[i].octTangent = EncodeOctahedralSnorm16(0.2f, -std::sin(float(i)), std::cos(float(i)));
            v128[i].uvHalf = (i == 5u) ? 0x7E007C00u : PackHalf2(float(i) * 0.01f, -float(i) * 0.02f);
            v128[i].colorRgba8 = (200u + (i % 56u)) | (180u << 8u) | ((i * 2u) << 16u) | (255u << 24u);
            v128[i].aux = (i << 16u) | (200u << 8u) | (i & 1u);
        }
        for (std::uint32_t t = 0; t < 128u; ++t) {
            t128[t] = PackTriangle(0u, static_cast<std::uint8_t>(1u + (t % 126u)),
                                   static_cast<std::uint8_t>(1u + ((t + 1u) % 126u)));
        }
        std::vector<std::uint32_t> rec;
        std::string err;
        REQUIRE(EncodeClusterBitstream(v128, t128, -5, 0u, BitstreamEncodeConfig{}, rec, nullptr, &err));
        std::vector<SnanGpuVertex> cpuV;
        std::vector<std::uint32_t> cpuT;
        REQUIRE(DecodeClusterBitstream(rec, cpuV, cpuT, nullptr, &err));

        BitstreamDecodeCmdGpu cmd{};
        cmd.srcWordOffset = 0u;
        cmd.srcWordLimit = static_cast<std::uint32_t>(rec.size());
        cmd.dstVertexCapacity = 128u;
        cmd.dstTriangleCapacity = 128u;
        cmd.flags = 0u; // standalone mode: ClustersRW untouched

        std::vector<SnanGpuVertex> initV(128u);
        std::vector<std::uint32_t> initT(128u, 0xCAFEBABEu);
        std::vector<SnanGpuCluster> dummyC(1u);
        dummyC[0].vertexOffset = 0x11223344u;
        dummyC[0].triangleOffset = 0x55667788u;

        ComPtr<ID3D11Buffer> vBuf, tBuf, cBuf;
        ComPtr<ID3D11UnorderedAccessView> vUav, tUav, cUav;
        CreateUavBuffer(dev.Get(), initV, vBuf, vUav);
        CreateUavBuffer(dev.Get(), initT, tBuf, tUav);
        CreateUavBuffer(dev.Get(), dummyC, cBuf, cUav);

        RunDecodeDispatch(dev.Get(), ctx.Get(), cs.Get(), { cmd }, rec, vUav.Get(), tUav.Get(), cUav.Get());

        const auto gpuV = ReadbackBuffer<SnanGpuVertex>(dev.Get(), ctx.Get(), vBuf.Get(), 128u);
        const auto gpuT = ReadbackBuffer<std::uint32_t>(dev.Get(), ctx.Get(), tBuf.Get(), 128u);
        const auto gpuC = ReadbackBuffer<SnanGpuCluster>(dev.Get(), ctx.Get(), cBuf.Get(), 1u);
        REQUIRE(std::memcmp(gpuV.data(), cpuV.data(), 128u * sizeof(SnanGpuVertex)) == 0);
        REQUIRE(std::memcmp(gpuT.data(), cpuT.data(), 128u * sizeof(std::uint32_t)) == 0);
        CHECK(gpuC[0].vertexOffset == 0x11223344u);
        CHECK(gpuC[0].triangleOffset == 0x55667788u);
    }

    // 3. colorMode=0 (0xFFFFFFFF), colorMode=1 (const non-white), auxMode=2 (const non-default aux) bit-exactness.
    for (int variant = 0; variant < 2; ++variant) {
        std::vector<SnanGpuVertex> vm(6u);
        for (std::uint32_t i = 0; i < 6u; ++i) {
            vm[i].pos[0] = float(i) * 0.5f;
            vm[i].pos[1] = float(i & 1u);
            vm[i].pos[2] = float(i >> 1u);
            vm[i].octNormal = EncodeOctahedralSnorm16(0.0f, 0.0f, 1.0f); // const normPreset=0
            vm[i].octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f); // const tanPreset=0
            vm[i].uvHalf = PackHalf2(0.125f * float(i), 0.25f);
            vm[i].colorRgba8 = (variant == 0) ? 0xFFFFFFFFu : 0x80402010u; // Mode 0 vs Mode 1
            vm[i].aux = (variant == 0) ? kBitstreamDefaultAuxBase : 0x0000A501u; // auxMode 0 vs auxMode 2
        }
        std::vector<std::uint32_t> tm = { PackTriangle(0, 1, 2), PackTriangle(2, 1, 3), PackTriangle(2, 3, 4), PackTriangle(4, 3, 5) };
        std::vector<std::uint32_t> rec;
        std::string err;
        REQUIRE(EncodeClusterBitstream(vm, tm, -4, 0u, BitstreamEncodeConfig{}, rec, nullptr, &err));
        CHECK(((rec[0] >> 24u) & 3u) == static_cast<std::uint32_t>(variant));
        CHECK(((rec[0] >> 26u) & 3u) == (variant == 0 ? 0u : 2u));

        std::vector<SnanGpuVertex> cpuV;
        std::vector<std::uint32_t> cpuT;
        REQUIRE(DecodeClusterBitstream(rec, cpuV, cpuT, nullptr, &err));

        BitstreamDecodeCmdGpu cmd{};
        cmd.srcWordLimit = static_cast<std::uint32_t>(rec.size());
        cmd.dstVertexCapacity = 6u;
        cmd.dstTriangleCapacity = 4u;
        std::vector<SnanGpuVertex> initV(6u);
        std::vector<std::uint32_t> initT(4u, 0xCAFEBABEu);
        std::vector<SnanGpuCluster> dummyC(1u);
        ComPtr<ID3D11Buffer> vBuf, tBuf, cBuf;
        ComPtr<ID3D11UnorderedAccessView> vUav, tUav, cUav;
        CreateUavBuffer(dev.Get(), initV, vBuf, vUav);
        CreateUavBuffer(dev.Get(), initT, tBuf, tUav);
        CreateUavBuffer(dev.Get(), dummyC, cBuf, cUav);
        RunDecodeDispatch(dev.Get(), ctx.Get(), cs.Get(), { cmd }, rec, vUav.Get(), tUav.Get(), cUav.Get());
        const auto gpuV = ReadbackBuffer<SnanGpuVertex>(dev.Get(), ctx.Get(), vBuf.Get(), 6u);
        const auto gpuT = ReadbackBuffer<std::uint32_t>(dev.Get(), ctx.Get(), tBuf.Get(), 4u);
        REQUIRE(std::memcmp(gpuV.data(), cpuV.data(), 6u * sizeof(SnanGpuVertex)) == 0);
        REQUIRE(std::memcmp(gpuT.data(), cpuT.data(), 4u * sizeof(std::uint32_t)) == 0);
    }

    const auto dbg = DrainInfoQueue(dev.Get());
    INFO("D3D11 Debug Layer messages: " << (dbg.empty() ? "none" : dbg.front()));
    CHECK(dbg.empty());
}

TEST_CASE("NaniteBitstreamDecodeCS fails closed on corrupt headers, count mismatch, vertex overflow, and mid-stream index corruption",
          "[stage1][gpu][bitstream][fail-closed]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx, D3D11_CREATE_DEVICE_DEBUG);
    auto cs = CompileBitstreamDecodeCs(dev.Get());

    std::vector<SnanGpuVertex> verts(10u);
    for (std::uint32_t i = 0; i < 10u; ++i) {
        verts[i].pos[0] = float(i);
        verts[i].pos[1] = float(i & 1u);
        verts[i].pos[2] = 0.0f;
        verts[i].octNormal = EncodeOctahedralSnorm16(0.0f, 0.0f, 1.0f);
        verts[i].octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
        verts[i].uvHalf = PackHalf2(0.1f * float(i), 0.2f);
        verts[i].colorRgba8 = (200u + i * 4u) | (150u << 8u) | (100u << 16u) | (255u << 24u);
        verts[i].aux = kBitstreamDefaultAuxBase;
    }
    std::vector<std::uint32_t> tris;
    for (std::uint32_t t = 0; t < 8u; ++t) {
        tris.push_back(PackTriangle(static_cast<std::uint8_t>(t), static_cast<std::uint8_t>(t + 1u),
                                    static_cast<std::uint8_t>(t + 2u)));
    }
    std::vector<std::uint32_t> validRec;
    std::string err;
    REQUIRE(EncodeClusterBitstream(verts, tris, -4, 0u, BitstreamEncodeConfig{}, validRec, nullptr, &err));

    auto runCorrupt = [&](std::vector<std::uint32_t> badRec, std::uint32_t srcLimit,
                          std::uint32_t expectedVc, std::uint32_t expectedTc, bool expectVertsZeroed) {
        BitstreamDecodeCmdGpu cmd{};
        cmd.clusterIndex = 0u;
        cmd.dstVertexOffset = 4u;
        cmd.dstTriangleOffset = 4u;
        cmd.srcWordOffset = 0u;
        cmd.srcWordLimit = srcLimit;
        cmd.dstVertexCapacity = 32u;
        cmd.dstTriangleCapacity = 32u;
        cmd.flags = kBitstreamDecodeFlagPatchCluster;

        std::vector<SnanGpuVertex> initV(32u);
        std::memset(initV.data(), 0xCC, initV.size() * sizeof(SnanGpuVertex));
        std::vector<std::uint32_t> initT(32u, 0xDEADBEEFu);
        std::vector<SnanGpuCluster> cls(1u);
        cls[0].packedCounts = PackClusterCounts(static_cast<std::uint16_t>(expectedVc),
                                                static_cast<std::uint16_t>(expectedTc));
        cls[0].vertexOffset = 0x99999999u;
        cls[0].triangleOffset = 0x88888888u;

        ComPtr<ID3D11Buffer> vBuf, tBuf, cBuf;
        ComPtr<ID3D11UnorderedAccessView> vUav, tUav, cUav;
        CreateUavBuffer(dev.Get(), initV, vBuf, vUav);
        CreateUavBuffer(dev.Get(), initT, tBuf, tUav);
        CreateUavBuffer(dev.Get(), cls, cBuf, cUav);

        RunDecodeDispatch(dev.Get(), ctx.Get(), cs.Get(), { cmd }, badRec, vUav.Get(), tUav.Get(), cUav.Get());

        const auto gpuV = ReadbackBuffer<SnanGpuVertex>(dev.Get(), ctx.Get(), vBuf.Get(), 32u);
        const auto gpuT = ReadbackBuffer<std::uint32_t>(dev.Get(), ctx.Get(), tBuf.Get(), 32u);
        const auto gpuC = ReadbackBuffer<SnanGpuCluster>(dev.Get(), ctx.Get(), cBuf.Get(), 1u);

        // Cluster MUST be patched to its own zeroed degenerate slot (never keeping stale 0x99999999).
        CHECK(gpuC[0].vertexOffset == 4u);
        CHECK(gpuC[0].triangleOffset == 4u);

        // ALL expectedTc triangles MUST be zeroed; neighboring slots outside [4, 4+tc) untouched.
        for (std::uint32_t t = 0; t < expectedTc; ++t) {
            CHECK(gpuT[4u + t] == 0u);
        }
        CHECK(gpuT[3u] == 0xDEADBEEFu);
        CHECK(gpuT[4u + expectedTc] == 0xDEADBEEFu);

        if (expectVertsZeroed) {
            const SnanGpuVertex zeroV{};
            for (std::uint32_t v = 0; v < expectedVc; ++v) {
                CHECK(std::memcmp(&gpuV[4u + v], &zeroV, sizeof(SnanGpuVertex)) == 0);
            }
        }
    };

    // Case 1: Truncated header (srcWordLimit < 10).
    runCorrupt(validRec, 4u, 10u, 8u, true);
    // Case 2: Count mismatch vs ClustersRW[0].packedCounts.
    runCorrupt(validRec, static_cast<std::uint32_t>(validRec.size()), 12u, 8u, true);
    // Case 3: Vertex color channel overflow (colorMin = 255 + non-zero delta > 255).
    {
        auto bad = validRec;
        bad[10] = 0xFFFFFFFFu;
        runCorrupt(bad, static_cast<std::uint32_t>(bad.size()), 10u, 8u, true);
    }
    // Case 4a: Corrupted index stream causing final bit-cursor mismatch -> rolls back ALL tc triangles.
    {
        auto bad = validRec;
        const std::uint32_t hdrWords = 12u; // 10 fixed + 2 color ext
        const std::uint32_t idxBits = bad[9] & 0xFFFFu;
        const std::uint32_t totalWords = bad[9] >> 16u;
        const std::uint32_t payloadWords = totalWords - hdrWords;
        if (payloadWords > 0u && idxBits > 0u) {
            bad[totalWords - 1u] = 0u;
            if (payloadWords >= 2u) bad[totalWords - 2u] = 0u;
        }
        runCorrupt(bad, static_cast<std::uint32_t>(bad.size()), 10u, 8u, false);
    }
    // Case 4b: True mid-stream triangle break (valid triangles t=0..6 decode and write before hitting
    // ReadBitsSafe failure on t=7) -> must zero ALL 8 triangles including already-written t=0..6.
    {
        auto bad = validRec;
        // Shrink indexBitCount by 8 bits while keeping clusterWords consistent with the reduced totalBits
        // (and zeroing trailing padding bits) so headerOk passes, triangles 0..1 decode, and mid-stream ReadBitsSafe fails!
        const std::uint32_t origIdxBits = bad[9] & 0xFFFFu;
        const std::uint32_t hdrWords = 12u;
        const std::uint32_t origTotalWords = bad[9] >> 16u;
        // Compute exact vertexTotalBits from header word 4/7/11 for this known 10-vert fixture.
        const std::uint32_t w4 = bad[4], w7 = bad[7], cb = bad[11];
        const std::uint32_t vStride = (w4 & 31u) + ((w4 >> 5u) & 31u) + ((w4 >> 10u) & 31u) +
                                      ((w4 >> 21u) & 31u) + ((w4 >> 26u) & 31u) +
                                      (w7 & 31u) + ((w7 >> 5u) & 31u) + ((w7 >> 10u) & 31u) + ((w7 >> 15u) & 31u) +
                                      (cb & 15u) + ((cb >> 4u) & 15u) + ((cb >> 8u) & 15u) + ((cb >> 12u) & 15u);
        const std::uint32_t newIdxBits = (origIdxBits > 12u) ? (origIdxBits - 12u) : 6u;
        const std::uint32_t newTotalBits = 10u * vStride + newIdxBits;
        const std::uint32_t newTotalWords = hdrWords + ((newTotalBits + 31u) >> 5u);
        REQUIRE(newTotalWords <= origTotalWords);
        bad.resize(newTotalWords);
        bad[9] = (newIdxBits & 0xFFFFu) | ((newTotalWords & 0xFFFFu) << 16u);
        const std::uint32_t tail = newTotalBits & 31u;
        if (tail != 0u) {
            bad.back() &= ((1u << tail) - 1u);
        }
        runCorrupt(bad, static_cast<std::uint32_t>(bad.size()), 10u, 8u, false);
    }
    // Case 5a: Valid clusterIndex=0 with truncated SRV (4 words) and oversized cmd.srcWordLimit=0x7FFFFFFF ->
    // exercises BitstreamData.GetDimensions() clamping, zeroes all expectedVc/expectedTc slots, patches cluster.
    {
        std::vector<std::uint32_t> tinyRec(validRec.begin(), validRec.begin() + 4);
        runCorrupt(tinyRec, 0x7FFFFFFFu, 10u, 8u, true);
    }
    // Case 5b: Out-of-bounds cmd.clusterIndex=999 with a valid bitstream -> exercises ClustersRW.GetDimensions()
    // clamping and leaves ALL three UAV buffers (PoolVertices, PoolTriangles, ClustersRW) completely untouched.
    {
        BitstreamDecodeCmdGpu cmd{};
        cmd.clusterIndex = 999u; // OOB of 1-element ClustersRW
        cmd.dstVertexOffset = 4u;
        cmd.dstTriangleOffset = 4u;
        cmd.srcWordOffset = 0u;
        cmd.srcWordLimit = static_cast<std::uint32_t>(validRec.size());
        cmd.dstVertexCapacity = 32u;
        cmd.dstTriangleCapacity = 32u;
        cmd.flags = kBitstreamDecodeFlagPatchCluster;

        std::vector<SnanGpuVertex> initV(32u);
        std::memset(initV.data(), 0xCC, initV.size() * sizeof(SnanGpuVertex));
        std::vector<std::uint32_t> initT(32u, 0xDEADBEEFu);
        std::vector<SnanGpuCluster> cls(1u);
        cls[0].packedCounts = PackClusterCounts(10u, 8u);
        cls[0].vertexOffset = 0x11111111u;
        cls[0].triangleOffset = 0x22222222u;

        ComPtr<ID3D11Buffer> vBuf, tBuf, cBuf;
        ComPtr<ID3D11UnorderedAccessView> vUav, tUav, cUav;
        CreateUavBuffer(dev.Get(), initV, vBuf, vUav);
        CreateUavBuffer(dev.Get(), initT, tBuf, tUav);
        CreateUavBuffer(dev.Get(), cls, cBuf, cUav);

        RunDecodeDispatch(dev.Get(), ctx.Get(), cs.Get(), { cmd }, validRec, vUav.Get(), tUav.Get(), cUav.Get());

        const auto gpuV = ReadbackBuffer<SnanGpuVertex>(dev.Get(), ctx.Get(), vBuf.Get(), 32u);
        const auto gpuT = ReadbackBuffer<std::uint32_t>(dev.Get(), ctx.Get(), tBuf.Get(), 32u);
        const auto gpuC = ReadbackBuffer<SnanGpuCluster>(dev.Get(), ctx.Get(), cBuf.Get(), 1u);
        CHECK(std::memcmp(gpuV.data(), initV.data(), initV.size() * sizeof(SnanGpuVertex)) == 0);
        CHECK(std::memcmp(gpuT.data(), initT.data(), initT.size() * sizeof(std::uint32_t)) == 0);
        CHECK(gpuC[0].vertexOffset == 0x11111111u);
        CHECK(gpuC[0].triangleOffset == 0x22222222u);
    }

    const auto dbg = DrainInfoQueue(dev.Get());
    INFO("D3D11 Debug Layer messages: " << (dbg.empty() ? "none" : dbg.front()));
    CHECK(dbg.empty());
}

TEST_CASE("Rendered UnifiedVisBuffer parity between uncompressed and GPU-transcoded SNBC v1 clusters",
          "[stage1][gpu][bitstream][vis-parity]")
{
    constexpr UINT w = 256u, h = 256u;
    const SnanAsset orig = MakeGpuTestDagSphere(40.0f, 32, 48);

    // Encode + GPU-decode all clusters of `orig` into a GPU-transcoded SnanAsset.
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx, D3D11_CREATE_DEVICE_DEBUG);
    auto cs = CompileBitstreamDecodeCs(dev.Get());

    std::vector<std::uint32_t> page;
    std::int8_t posExp = 0;
    std::string err;
    REQUIRE(EncodeAssetToBitstreamPage(orig, BitstreamEncodeConfig{}, page, &posExp, nullptr, &err));

    const std::uint32_t n = page[2];
    std::uint32_t totalV = 0u, totalT = 0u;
    std::vector<BitstreamDecodeCmdGpu> cmds(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t vc = UnpackClusterVertexCount(orig.clusters[i].packedCounts);
        const std::uint32_t tc = UnpackClusterTriangleCount(orig.clusters[i].packedCounts);
        cmds[i].clusterIndex = i;
        cmds[i].dstVertexOffset = totalV;
        cmds[i].dstTriangleOffset = totalT;
        cmds[i].srcWordOffset = page[4u + i];
        cmds[i].srcWordLimit = static_cast<std::uint32_t>(page.size());
        cmds[i].flags = kBitstreamDecodeFlagPatchCluster;
        totalV += vc;
        totalT += tc;
    }
    for (auto& cmd : cmds) {
        cmd.dstVertexCapacity = totalV;
        cmd.dstTriangleCapacity = totalT;
    }

    SnanAsset decoded = orig;
    ApplySnappedBoundsInflation(decoded, posExp);

    ComPtr<ID3D11Buffer> vBuf, tBuf, cBuf;
    ComPtr<ID3D11UnorderedAccessView> vUav, tUav, cUav;
    CreateUavBuffer(dev.Get(), std::vector<SnanGpuVertex>(totalV), vBuf, vUav);
    CreateUavBuffer(dev.Get(), std::vector<std::uint32_t>(totalT, 0u), tBuf, tUav);
    CreateUavBuffer(dev.Get(), decoded.clusters, cBuf, cUav);

    RunDecodeDispatch(dev.Get(), ctx.Get(), cs.Get(), cmds, page, vUav.Get(), tUav.Get(), cUav.Get());
    decoded.vertices = ReadbackBuffer<SnanGpuVertex>(dev.Get(), ctx.Get(), vBuf.Get(), totalV);
    decoded.packedTriangles = ReadbackBuffer<std::uint32_t>(dev.Get(), ctx.Get(), tBuf.Get(), totalT);
    decoded.clusters = ReadbackBuffer<SnanGpuCluster>(dev.Get(), ctx.Get(), cBuf.Get(), n);
    CHECK(DrainInfoQueue(dev.Get()).empty());

    auto renderAsset = [&](const SnanAsset& asset, bool unifiedVis) {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.unifiedVisBuffer = unifiedVis;
        std::string rErr;
        test::CheckInitialized(r.Initialize(cfg, &rErr), rErr);
        const auto id = r.AddAsset(asset);
        XMFLOAT4X4 world{};
        XMStoreFloat4x4(&world, XMMatrixTranslation(0.0f, 130.0f, 0.0f));
        r.AddInstance(id, world);
        REQUIRE(r.CommitScene(&rErr));
        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f;
        cam.zFar = 5000.0f;
        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = true;
        rs.unifiedVisBuffer = unifiedVis;
        rs.errorThresholdPx = 1.0f;
        r.RenderFrame(cam, rs);
        const auto stats = r.ReadbackLastFrameStats();
        REQUIRE(stats.valid);
        REQUIRE(stats.OverflowFlags() == 0u);
        REQUIRE(stats.DrawnClusters() > 0u);
        std::vector<std::uint32_t> color;
        std::vector<float> depth;
        REQUIRE(r.ReadbackColorRgba8(color));
        REQUIRE(r.ReadbackDepth(depth));
        return std::tuple{ std::move(color), std::move(depth), stats };
    };

    for (const bool unifiedVis : { false, true }) {
        CAPTURE(unifiedVis);
        auto [cRef, dRef, sRef] = renderAsset(orig, unifiedVis);
        auto [cDec, dDec, sDec] = renderAsset(decoded, unifiedVis);
        const double mae = ColorMae(cRef, cDec);
        std::uint32_t silhouetteHoles = 0u;
        float maxInteriorDepthDiff = 0.0f;
        for (std::size_t i = 0; i < dRef.size(); ++i) {
            const bool hitRef = dRef[i] > 0.0f;
            const bool hitDec = dDec[i] > 0.0f;
            if (hitRef && !hitDec) {
                // Check interior pixel (all 4 neighbors also covered in reference -> would indicate a crack!).
                const UINT x = static_cast<UINT>(i % w);
                const UINT y = static_cast<UINT>(i / w);
                if (x > 0 && x + 1 < w && y > 0 && y + 1 < h &&
                    dRef[i - 1] > 0.0f && dRef[i + 1] > 0.0f && dRef[i - w] > 0.0f && dRef[i + w] > 0.0f) {
                    ++silhouetteHoles;
                }
            }
            if (hitRef && hitDec) {
                maxInteriorDepthDiff = std::max(maxInteriorDepthDiff, std::abs(dRef[i] - dDec[i]));
            }
        }
        CHECK(silhouetteHoles == 0u);
        CHECK(mae < 0.005);
        CHECK(maxInteriorDepthDiff < 1e-3f);
        CHECK(sDec.OverflowFlags() == 0u);
    }
}

TEST_CASE("CompactStreamingPool GPU bitstream transcode streams in-memory and disk-backed scenes with parity, eviction, and graceful fallbacks",
          "[stage1][gpu][bitstream][streaming]")
{
    constexpr UINT w = 256u, h = 256u;
    const SnanAsset sphere = MakeGpuTestDagSphere(40.0f, 36, 54);
    REQUIRE(sphere.groups.size() > 2u);

    // Foliage-flagged sphere so TreeCanopy::Measure actually returns density > 0 (exercises GPU canopy encode path).
    SnanAsset foliageSphere = sphere;
    REQUIRE(!foliageSphere.materials.empty());
    foliageSphere.materials[0].flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    REQUIRE(TreeCanopy::Measure(foliageSphere).density > 0.0f);

    struct StreamRunResult
    {
        std::vector<std::uint32_t> color;
        std::vector<float> depth;
        GeometryStreamingStats stats{};
        bool bsActive = false;
        bool cpActive = false;
        bool bvhRan = false;
        std::array<float, 3> aabbMin{};
        std::array<float, 3> aabbMax{};
        std::array<float, 4> lodSphere{};
    };

    auto runStreaming = [&](const SnanAsset& asset, const SnanDiskSource& diskSrc,
                            std::shared_ptr<const DiskBackingStore> diskStore,
                            bool enableBitstream, bool enableCompact, std::uint32_t poolMB,
                            bool treeCanopy, bool gpuBvh, bool forceCpuFallback = false,
                            bool forceAllocFail = false) -> StreamRunResult {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.geometryPoolMB = poolMB;
        cfg.streamBudgetMBPerFrame = 8u;
        cfg.compactStreamingPool = enableCompact;
        cfg.naniteBitstreamCompression = enableBitstream;
        cfg.gpuBvhCull = gpuBvh;
        cfg.enableDebugLayer = viewer::TestSwitch(L"SNAN_TEST_D3D11_DEBUG");
        std::string rErr;
        test::CheckInitialized(r.Initialize(cfg, &rErr), rErr);
        r.SetForceBitstreamCpuFallbackForTests(forceCpuFallback);
        r.SetForceBitstreamBufferAllocFailForTests(forceAllocFail);
        if (diskStore) {
            r.SetDiskBackingStore(std::move(diskStore));
        }
        const auto id = r.AddAsset(asset, {}, diskSrc);
        XMFLOAT4X4 world{};
        XMStoreFloat4x4(&world, XMMatrixTranslation(0.0f, 115.0f, 0.0f));
        r.AddInstance(id, world, kInvalidCell, { 0.0f, 0.0f }, 0u, treeCanopy);
        REQUIRE(r.CommitScene(&rErr));

        StreamRunResult out{};
        REQUIRE(r.ReadbackAssetGpuBoundsForTests(id, out.aabbMin.data(), out.aabbMax.data(), out.lodSphere.data()));

        // Verify repeated CommitScene on the same m_pendingAssets stays bit-for-bit idempotent (zero double inflation).
        if (enableBitstream && poolMB > 0u && !diskSrc.Valid() && !forceAllocFail) {
            REQUIRE(r.CommitScene(&rErr));
            std::array<float, 3> min2{}, max2{};
            std::array<float, 4> sph2{};
            REQUIRE(r.ReadbackAssetGpuBoundsForTests(id, min2.data(), max2.data(), sph2.data()));
            CHECK(std::memcmp(out.aabbMin.data(), min2.data(), sizeof(min2)) == 0);
            CHECK(std::memcmp(out.aabbMax.data(), max2.data(), sizeof(max2)) == 0);
            CHECK(std::memcmp(out.lodSphere.data(), sph2.data(), sizeof(sph2)) == 0);
        }

        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f;
        cam.zFar = 5000.0f;
        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = true;
        rs.gpuBvhCull = gpuBvh;
        rs.errorThresholdPx = 0.5f;

        // Stream in until steady state.
        for (int f = 0; f < 6; ++f) {
            r.RenderFrame(cam, rs);
            r.FlushStreamingSync();
        }
        // Final steady-state render after all non-root groups are resident.
        r.RenderFrame(cam, rs);
        const auto frameStats = r.ReadbackLastFrameStats();
        const auto timings = r.ReadbackLastFrameTimings();
        (void)timings;
        REQUIRE(frameStats.valid);
        REQUIRE(frameStats.OverflowFlags() == 0u);
        REQUIRE(frameStats.DrawnClusters() > 0u);
        CHECK(r.ValidateStreamingInvariants().empty());

        out.stats = r.StreamingStats();
        out.bsActive = r.UsingBitstreamCompression();
        out.cpActive = r.UsingCompactStreamingPool();
        out.bvhRan = r.RanGpuBvhLastFrame();
        REQUIRE(r.ReadbackColorRgba8(out.color));
        REQUIRE(r.ReadbackDepth(out.depth));
        const auto dbg = DrainInfoQueue(r.Device());
        CHECK(dbg.empty());
        return out;
    };

    auto checkRenderParity = [&](const std::vector<std::uint32_t>& cRef, const std::vector<float>& dRef,
                                 const std::vector<std::uint32_t>& cCand, const std::vector<float>& dCand) {
        const double mae = ColorMae(cRef, cCand);
        std::uint32_t interiorHoles = 0u;
        float maxDepthDiff = 0.0f;
        for (std::size_t i = 0; i < dRef.size(); ++i) {
            const bool hRef = dRef[i] > 0.0f;
            const bool hCand = dCand[i] > 0.0f;
            if (hRef && !hCand) {
                const UINT x = static_cast<UINT>(i % w);
                const UINT y = static_cast<UINT>(i / w);
                if (x > 0 && x + 1 < w && y > 0 && y + 1 < h &&
                    dRef[i - 1] > 0.0f && dRef[i + 1] > 0.0f && dRef[i - w] > 0.0f && dRef[i + w] > 0.0f) {
                    ++interiorHoles;
                }
            }
            if (hRef && hCand) {
                maxDepthDiff = std::max(maxDepthDiff, std::abs(dRef[i] - dCand[i]));
            }
        }
        CHECK(interiorHoles == 0u);
        CHECK(mae < 0.01);
        CHECK(maxDepthDiff < 1e-3f);
    };

    // 1. In-memory streaming with active TreeCanopy (density > 0) + active GPU BVH + repeated CommitScene immutability.
    const StreamRunResult baseRun = runStreaming(foliageSphere, SnanDiskSource{}, nullptr, false, true, 4u, true, true);
    {
        const StreamRunResult bsRun = runStreaming(foliageSphere, SnanDiskSource{}, nullptr, true, false, 4u, true, true);

        CHECK_FALSE(baseRun.bsActive);
        CHECK(baseRun.cpActive);
        CHECK(baseRun.bvhRan); // verify GPU BVH actually ran (not vacuous equality!)
        CHECK(baseRun.stats.bitstreamTranscodedClusters == 0u);
        CHECK(baseRun.stats.bitstreamCompressedUploadBytes == 0u);

        CHECK(bsRun.bsActive);
        CHECK(bsRun.cpActive); // automatically activates CompactStreamingPool (spec §4.3)
        CHECK(bsRun.bvhRan);   // verify GPU BVH actually ran on inflated/snapped BVH nodes
        CHECK(bsRun.stats.bitstreamCompression);
        CHECK(bsRun.stats.bitstreamTranscodedClusters > 0u);
        CHECK(bsRun.stats.bitstreamTranscodedTriangles > 0u);
        CHECK(bsRun.stats.bitstreamFallbackClusters == 0u);
        CHECK(bsRun.stats.bitstreamEncodeErrors == 0u);
        CHECK(bsRun.stats.bitstreamCompressedUploadBytes > 0u);
        CHECK(bsRun.stats.bitstreamCompressedUploadBytes < bsRun.stats.bitstreamUncompressedUploadBytes * 0.65);
        // Raw CPU vertices/triangles were freed when all in-memory assets compressed cleanly.
        CHECK(bsRun.stats.cpuBackingStoreMB < baseRun.stats.cpuBackingStoreMB * 0.65);
        checkRenderParity(baseRun.color, baseRun.depth, bsRun.color, bsRun.depth);
    }

    // 2. Forced CPU reference decode fallback (DecodeClusterBitstream -> StreamScatterCS) stays crack-free & matches parity.
    {
        const StreamRunResult fbRun = runStreaming(foliageSphere, SnanDiskSource{}, nullptr, true, false, 4u, true, false, true, false);
        CHECK(fbRun.bsActive);
        CHECK(fbRun.stats.bitstreamFallbackClusters > 0u);
        CHECK(fbRun.stats.bitstreamTranscodedClusters == 0u);
        checkRenderParity(baseRun.color, baseRun.depth, fbRun.color, fbRun.depth);
    }

    // 3. Disk-backed .snan v1 streaming via DiskPageLoader worker-thread SNBC encoding.
    {
        const auto tmpDir = std::filesystem::temp_directory_path() / "snan_bitstream_m2_disk_test";
        std::filesystem::remove_all(tmpDir);
        std::filesystem::create_directories(tmpDir);
        const auto snanPath = tmpDir / "sphere.snan";
        std::string err;
        REQUIRE(SaveSnanFile(snanPath, sphere, &err));

        SnanAsset partial;
        SnanDiskSource diskSrc;
        SnanPartialLoadStats loadStats;
        REQUIRE(LoadSnanMetadataAndRoots(snanPath, 0u, false, partial, diskSrc, &loadStats, &err));
        REQUIRE(diskSrc.Valid());
        auto store = std::make_shared<DiskBackingStore>();
        store->files.push_back(snanPath);

        const StreamRunResult diskBase = runStreaming(partial, diskSrc, store, false, true, 4u, false, false);
        const StreamRunResult diskBs = runStreaming(partial, diskSrc, store, true, false, 4u, false, false);

        CHECK_FALSE(diskBase.bsActive);
        CHECK(diskBase.stats.diskBacked);
        CHECK(diskBase.stats.diskReadErrors == 0u);

        CHECK(diskBs.bsActive);
        CHECK(diskBs.cpActive);
        CHECK(diskBs.stats.diskBacked);
        CHECK(diskBs.stats.bitstreamCompression);
        CHECK(diskBs.stats.diskReadErrors == 0u);
        CHECK(diskBs.stats.bitstreamEncodeErrors == 0u);
        CHECK(diskBs.stats.bitstreamTranscodedClusters > 0u);
        CHECK(diskBs.stats.bitstreamFallbackClusters == 0u);
        CHECK(diskBs.stats.bitstreamCompressedUploadBytes < diskBs.stats.bitstreamUncompressedUploadBytes * 0.65);
        checkRenderParity(diskBase.color, diskBase.depth, diskBs.color, diskBs.depth);

        std::filesystem::remove_all(tmpDir);
    }

    // 4. Forced eviction + re-streaming cycle under tight CompactStreamingPool budget (asserts totalEvicted > 0).
    {
        const SnanAsset sphereB = MakeGpuTestDagSphere(40.0f, 36, 54);
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.geometryPoolMB = 1u;
        cfg.streamBudgetMBPerFrame = 8u;
        cfg.naniteBitstreamCompression = true;
        cfg.enableDebugLayer = viewer::TestSwitch(L"SNAN_TEST_D3D11_DEBUG");
        std::string rErr;
        test::CheckInitialized(r.Initialize(cfg, &rErr), rErr);

        // Compute non-root geometry size of one sphere and set pool to hold ~1.25x one sphere (fits 1, evicts on 2nd).
        std::uint64_t oneAssetBytes = static_cast<std::uint64_t>(sphere.vertices.size()) * sizeof(SnanGpuVertex) +
                                      static_cast<std::uint64_t>(sphere.packedTriangles.size()) * 4ull;
        const std::uint64_t tightPool = std::max<std::uint64_t>(oneAssetBytes + (oneAssetBytes / 4u), 256ull << 10u);
        r.SetGeometryStreaming(tightPool, 8ull << 20u);

        const auto idA = r.AddAsset(sphere);
        const auto idB = r.AddAsset(sphereB);
        XMFLOAT4X4 wA{}, wB{};
        XMStoreFloat4x4(&wA, XMMatrixTranslation(-250.0f, 115.0f, 0.0f));
        XMStoreFloat4x4(&wB, XMMatrixTranslation(250.0f, 115.0f, 0.0f));
        r.AddInstance(idA, wA);
        r.AddInstance(idB, wB);
        REQUIRE(r.CommitScene(&rErr));
        REQUIRE(r.UsingBitstreamCompression());
        REQUIRE(r.UsingCompactStreamingPool());

        Camera camA;
        camA.position = { -250.0f, 0.0f, 0.0f };
        camA.forward = { 0.0f, 1.0f, 0.0f };
        camA.zNear = 10.0f;
        camA.zFar = 5000.0f;
        Camera camB = camA;
        camB.position = { 250.0f, 0.0f, 0.0f };

        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = true;
        rs.errorThresholdPx = 0.5f;

        // Stream Asset A fully resident.
        for (int f = 0; f < 6; ++f) {
            r.RenderFrame(camA, rs);
            r.FlushStreamingSync();
        }
        const auto afterA = r.StreamingStats();
        CHECK(afterA.bitstreamTranscodedClusters > 0u);
        CHECK(r.ValidateStreamingInvariants().empty());

        // Pan to Asset B: tight pool forces eviction of Asset A's cold non-root groups.
        for (int f = 0; f < 8; ++f) {
            r.RenderFrame(camB, rs);
            r.FlushStreamingSync();
        }
        const auto afterB = r.StreamingStats();
        CHECK(afterB.totalEvicted > 0u);
        CHECK(afterB.bitstreamTranscodedClusters > afterA.bitstreamTranscodedClusters);
        CHECK(r.ValidateStreamingInvariants().empty());

        // Pan back to Asset A: forces eviction of B and re-streaming of A via GPU bitstream transcode.
        for (int f = 0; f < 8; ++f) {
            r.RenderFrame(camA, rs);
            r.FlushStreamingSync();
        }
        const auto afterA2 = r.StreamingStats();
        CHECK(afterA2.totalEvicted > afterB.totalEvicted);
        CHECK(afterA2.bitstreamTranscodedClusters > afterB.bitstreamTranscodedClusters);
        CHECK(afterA2.bitstreamFallbackClusters == 0u);
        CHECK(r.ValidateStreamingInvariants().empty());
        const auto fsEvict = r.ReadbackLastFrameStats();
        REQUIRE(fsEvict.valid);
        CHECK(fsEvict.OverflowFlags() == 0u);
        CHECK(DrainInfoQueue(r.Device()).empty());
    }

    // 5. Static upload (geometryPoolMB = 0) with naniteBitstreamCompression=true falls back gracefully with reason.
    {
        const StreamRunResult statRun = runStreaming(sphere, SnanDiskSource{}, nullptr, true, false, 0u, false, false);
        CHECK_FALSE(statRun.bsActive);
    }

    // 6. Mixed scene: Asset 0 valid sphere (compressed), Asset 1 with NaN in non-root cluster (explicitly uncompressed).
    {
        SnanAsset badAsset = sphere;
        bool poisoned = false;
        for (const auto& c : badAsset.clusters) {
            if (c.parentGroup < badAsset.groups.size() && badAsset.groups[c.parentGroup].error < 1e15f) {
                badAsset.vertices[c.vertexOffset].pos[0] = std::numeric_limits<float>::quiet_NaN();
                poisoned = true;
                break;
            }
        }
        REQUIRE(poisoned);

        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.geometryPoolMB = 4u;
        cfg.naniteBitstreamCompression = true;
        cfg.enableDebugLayer = viewer::TestSwitch(L"SNAN_TEST_D3D11_DEBUG");
        std::string rErr;
        test::CheckInitialized(r.Initialize(cfg, &rErr), rErr);
        const auto id0 = r.AddAsset(sphere);
        const auto id1 = r.AddAsset(badAsset);
        XMFLOAT4X4 w0{}, w1{};
        XMStoreFloat4x4(&w0, XMMatrixTranslation(-55.0f, 160.0f, 0.0f));
        XMStoreFloat4x4(&w1, XMMatrixTranslation(55.0f, 160.0f, 0.0f));
        r.AddInstance(id0, w0);
        r.AddInstance(id1, w1);
        REQUIRE(r.CommitScene(&rErr));
        CHECK(r.UsingBitstreamCompression());
        CHECK(r.UsingCompactStreamingPool());
        CHECK(r.IsAssetBitstreamCompressed(id0));
        CHECK_FALSE(r.IsAssetBitstreamCompressed(id1));

        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f;
        cam.zFar = 5000.0f;
        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = true;
        rs.errorThresholdPx = 0.5f;
        for (int f = 0; f < 5; ++f) {
            r.RenderFrame(cam, rs);
            r.FlushStreamingSync();
        }
        const auto stats = r.ReadbackLastFrameStats();
        REQUIRE(stats.valid);
        CHECK(stats.OverflowFlags() == 0u);
        CHECK(r.ValidateStreamingInvariants().empty());
        CHECK(r.StreamingStats().bitstreamTranscodedClusters > 0u);
        CHECK(DrainInfoQueue(r.Device()).empty());
    }

    // 7. Spec §4.1 fallback: bitstream upload-buffer allocation failure keeps entire scene uncompressed & unsnapped.
    {
        const StreamRunResult allocFb = runStreaming(foliageSphere, SnanDiskSource{}, nullptr, true, true, 4u, true, false, false, true);
        CHECK_FALSE(allocFb.bsActive);
        CHECK(allocFb.cpActive);
        CHECK(allocFb.stats.bitstreamTranscodedClusters == 0u);
        // Bounds must match the unsnapped/uninflated uncompressed baseline bit-for-bit (zero snapped-root drift).
        CHECK(std::memcmp(allocFb.aabbMin.data(), baseRun.aabbMin.data(), sizeof(allocFb.aabbMin)) == 0);
        CHECK(std::memcmp(allocFb.aabbMax.data(), baseRun.aabbMax.data(), sizeof(allocFb.aabbMax)) == 0);
        CHECK(std::memcmp(allocFb.lodSphere.data(), baseRun.lodSphere.data(), sizeof(allocFb.lodSphere)) == 0);
        checkRenderParity(baseRun.color, baseRun.depth, allocFb.color, allocFb.depth);
    }

    // 8. Spec §4.1 fallback: real NaniteBitstreamDecodeCS.hlsl compile failure is non-fatal, logs reason, keeps roots unsnapped.
    {
        const fs::path srcShaderDir = fs::path(PROJECT_ROOT) / "src/viewer/Shaders";
        const fs::path badShaderDir = fs::temp_directory_path() / "snan_bitstream_m2_bad_shader_test";
        std::error_code ec;
        fs::remove_all(badShaderDir, ec);
        fs::create_directories(badShaderDir, ec);
        for (const auto& entry : fs::directory_iterator(srcShaderDir)) {
            if (entry.is_regular_file()) {
                fs::copy_file(entry.path(), badShaderDir / entry.path().filename(),
                              fs::copy_options::overwrite_existing, ec);
            }
        }
        {
            std::ofstream broken(badShaderDir / "NaniteBitstreamDecodeCS.hlsl", std::ios::trunc);
            broken << "#error forced M5 bitstream shader compile failure\n";
        }

        UINT devFlags = 0u;
        if (viewer::TestSwitch(L"SNAN_TEST_D3D11_DEBUG")) devFlags |= D3D11_CREATE_DEVICE_DEBUG;
        ComPtr<ID3D11Device> dev;
        ComPtr<ID3D11DeviceContext> ctx;
        const HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, devFlags,
                                             nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
        REQUIRE(SUCCEEDED(hr));

        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.geometryPoolMB = 4u;
        cfg.compactStreamingPool = true;
        cfg.naniteBitstreamCompression = true;
        cfg.enableDebugLayer = viewer::TestSwitch(L"SNAN_TEST_D3D11_DEBUG");
        std::string rErr;
        REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, badShaderDir, &rErr));
        CHECK_FALSE(r.HasBitstreamDecodeShader());
        CHECK_FALSE(r.BitstreamFallbackReason().empty());

        const auto id = r.AddAsset(foliageSphere);
        XMFLOAT4X4 world{};
        XMStoreFloat4x4(&world, XMMatrixTranslation(0.0f, 115.0f, 0.0f));
        r.AddInstance(id, world, kInvalidCell, { 0.0f, 0.0f }, 0u, true);
        REQUIRE(r.CommitScene(&rErr));
        CHECK_FALSE(r.UsingBitstreamCompression());
        CHECK(r.UsingCompactStreamingPool());
        CHECK_FALSE(r.BitstreamFallbackReason().empty());
        std::array<float, 3> mn{}, mx{};
        std::array<float, 4> sph{};
        REQUIRE(r.ReadbackAssetGpuBoundsForTests(id, mn.data(), mx.data(), sph.data()));
        CHECK(std::memcmp(mn.data(), baseRun.aabbMin.data(), sizeof(mn)) == 0);
        CHECK(std::memcmp(mx.data(), baseRun.aabbMax.data(), sizeof(mx)) == 0);
        CHECK(std::memcmp(sph.data(), baseRun.lodSphere.data(), sizeof(sph)) == 0);
        CHECK(r.ValidateStreamingInvariants().empty());
        CHECK(DrainInfoQueue(dev.Get()).empty());

        r.Shutdown();
        fs::remove_all(badShaderDir, ec);
    }
}
