#include "SettingsPanel.h"
#include "D3D11StateGuard.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <d3dcompiler.h>
#include <imgui.h>
#include <cstring>

namespace {
using namespace snan::skse;
using Microsoft::WRL::ComPtr;

ComPtr<ID3DBlob> Compile(const char* source, const char* profile) {
    ComPtr<ID3DBlob> code, errors;
    const auto hr = D3DCompile(source, std::strlen(source), nullptr, nullptr, nullptr, "main", profile, 0, 0, &code, &errors);
    INFO((errors ? static_cast<const char*>(errors->GetBufferPointer()) : ""));
    REQUIRE(SUCCEEDED(hr));
    return code;
}

// Check every slot, including D3D11.1 constant-buffer ranges. Getters add one
// reference per slot, even for repeated bindings.
template<class T, size_t N>
void CheckViews(const std::array<T*, N>& actual, const std::array<T*, N>& expected) {
    for (auto* view : actual)
        if (view) view->Release();
    CHECK(actual == expected);
}

template<class T>
void CheckShader(ID3D11DeviceContext1* ctx, void (STDMETHODCALLTYPE ID3D11DeviceContext::*get)(
                     T**, ID3D11ClassInstance**, UINT*), T* expected, ID3D11ClassInstance* instance = nullptr) {
    ComPtr<T> shader;
    std::array<ID3D11ClassInstance*, 256> instances{};
    UINT count = static_cast<UINT>(instances.size());
    (ctx->*get)(&shader, instances.data(), &count);
    for (auto* item : instances)
        if (item) item->Release();
    CHECK(shader.Get() == expected);
    CHECK(count == (instance ? 1u : 0u));
    if (instance) CHECK(instances[0] == instance);
}

struct PanelSession {
    ImGuiContext* host = ImGui::CreateContext();
    PanelSession() {
        ImGui::SetCurrentContext(host);
        SettingsPanel::Toggle();
    }
    ~PanelSession() {
        SettingsPanel::Shutdown();
        ImGui::DestroyContext(host);
    }
};

TEST_CASE("Settings panel and toast preserve the host pipeline with the renderer on or off", "[panel-state]") {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> immediate;
    const auto level = GENERATE(D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1);
    CAPTURE(level);
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &level, 1, D3D11_SDK_VERSION,
                                        &device, nullptr, &immediate)));
    ComPtr<ID3D11DeviceContext1> ctx;
    REQUIRE(SUCCEEDED(immediate.As(&ctx)));
    D3D11PassContext pass;
    REQUIRE(SUCCEEDED(pass.Initialize(device.Get(), ctx.Get())));
    const auto texture = [&](UINT flags, DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM, UINT size = 16) {
        const D3D11_TEXTURE2D_DESC desc{size, size, 1, 1, format, {1, 0}, D3D11_USAGE_DEFAULT, flags};
        ComPtr<ID3D11Texture2D> t;
        REQUIRE(SUCCEEDED(device->CreateTexture2D(&desc, nullptr, &t)));
        return t;
    };
    auto frame = texture(D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE, DXGI_FORMAT_R8G8B8A8_UNORM, 640);
    ComPtr<ID3D11RenderTargetView> target;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(device->CreateRenderTargetView(frame.Get(), nullptr, &target)));
    REQUIRE(SUCCEEDED(device->CreateShaderResourceView(frame.Get(), nullptr, &srv)));
    const float black[4]{};
    ctx->ClearRenderTargetView(target.Get(), black);
    ComPtr<ID3D11DepthStencilView> dsv;
    REQUIRE(SUCCEEDED(device->CreateDepthStencilView(texture(D3D11_BIND_DEPTH_STENCIL, DXGI_FORMAT_D32_FLOAT).Get(),
                                                    nullptr, &dsv)));
    std::array<ComPtr<ID3D11RenderTargetView>, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> colors;
    std::array<ID3D11RenderTargetView*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> rtvs{};
    for (UINT i = 0; i < colors.size(); ++i) {
        REQUIRE(SUCCEEDED(device->CreateRenderTargetView(texture(D3D11_BIND_RENDER_TARGET).Get(), nullptr, &colors[i])));
        rtvs[i] = colors[i].Get();
    }
    const UINT slots = device->GetFeatureLevel() >= D3D_FEATURE_LEVEL_11_1 ? D3D11_1_UAV_SLOT_COUNT
                                                                          : D3D11_PS_CS_UAV_REGISTER_COUNT;
    using Uavs = std::array<ID3D11UnorderedAccessView*, D3D11_1_UAV_SLOT_COUNT>;
    std::array<ComPtr<ID3D11UnorderedAccessView>, D3D11_1_UAV_SLOT_COUNT * 2> storage;
    Uavs csUavs{}, omUavs{};
    for (UINT i = 0; i < 2 * slots; ++i) {
        REQUIRE(SUCCEEDED(device->CreateUnorderedAccessView(texture(D3D11_BIND_UNORDERED_ACCESS).Get(), nullptr, &storage[i])));
        (i < slots ? csUavs : omUavs)[i % slots] = storage[i].Get();
    }
    ctx->CSSetUnorderedAccessViews(0, slots, csUavs.data(), nullptr);

    const auto buffer = [&](UINT flags) {
        const D3D11_BUFFER_DESC desc{4096, D3D11_USAGE_DEFAULT, flags};
        ComPtr<ID3D11Buffer> b;
        REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, nullptr, &b)));
        return b;
    };
    auto cb = buffer(D3D11_BIND_CONSTANT_BUFFER);
    auto vb = buffer(D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_INDEX_BUFFER);
    std::array<ID3D11Buffer*, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT> vertices{};
    std::array<UINT, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT> strides{}, offsets{};
    vertices.fill(vb.Get());
    for (UINT i = 0; i < vertices.size(); ++i) {
        strides[i] = 16 + i * 4;
        offsets[i] = 4 + i * 8;
    }
    ctx->IASetVertexBuffers(0, UINT(vertices.size()), vertices.data(), strides.data(), offsets.data());
    ctx->IASetIndexBuffer(vb.Get(), DXGI_FORMAT_R32_UINT, 12);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);
    std::array<ComPtr<ID3D11Buffer>, D3D11_SO_BUFFER_SLOT_COUNT> so;
    std::array<ID3D11Buffer*, D3D11_SO_BUFFER_SLOT_COUNT> streams{};
    for (UINT i = 0; i < so.size(); ++i) {
        so[i] = buffer(D3D11_BIND_STREAM_OUTPUT);
        streams[i] = so[i].Get();
    }
    ctx->SOSetTargets(UINT(streams.size()), streams.data(), offsets.data());
    ComPtr<ID3D11Predicate> predicate;
    const D3D11_QUERY_DESC query{D3D11_QUERY_OCCLUSION_PREDICATE};
    REQUIRE(SUCCEEDED(device->CreatePredicate(&query, &predicate)));
    ctx->Begin(predicate.Get());
    ctx->End(predicate.Get());
    ctx->SetPredication(predicate.Get(), TRUE);

    auto v = Compile("float4 main(float4 p:POSITION):SV_POSITION{return p;}", "vs_5_0");
    // Keep two implementations so the compiler can't devirtualize the call.
    auto p = Compile("interface I {float4 color();};"
                     "class Red : I {float4 tint; float4 color(){return tint;}};"
                     "class Blue : I {float4 color(){return float4(0,0,1,1);}};"
                     "I material; float4 main():SV_TARGET{return material.color();}", "ps_5_0");
    auto g = Compile("struct V {float4 p:SV_POSITION;}; [maxvertexcount(1)] "
                     "void main(point V v[1], inout PointStream<V> s){s.Append(v[0]);}", "gs_5_0");
    auto h = Compile(R"(
        struct F {float e[3]:SV_TessFactor; float i:SV_InsideTessFactor;};
        F factors(){F f = {1,1,1,1}; return f;}
        [domain("tri")][partitioning("integer")][outputtopology("triangle_cw")]
        [outputcontrolpoints(3)][patchconstantfunc("factors")]
        float4 main(uint id:SV_OutputControlPointID):POSITION{return id;})", "hs_5_0");
    auto d = Compile(R"(
        struct F {float e[3]:SV_TessFactor; float i:SV_InsideTessFactor;};
        struct V {float4 p:POSITION;};
        [domain("tri")] float4 main(F f, float3 uv:SV_DomainLocation, const OutputPatch<V,3> patch):SV_POSITION
        {return patch[0].p * uv.x;})", "ds_5_0");
    auto c = Compile("[numthreads(1,1,1)] void main(){}", "cs_5_0");
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    ComPtr<ID3D11GeometryShader> gs;
    ComPtr<ID3D11HullShader> hs;
    ComPtr<ID3D11DomainShader> ds;
    ComPtr<ID3D11ComputeShader> cs;
    ComPtr<ID3D11ClassLinkage> linkage;
    ComPtr<ID3D11ClassInstance> instance;
    REQUIRE(SUCCEEDED(device->CreateClassLinkage(&linkage)));
    REQUIRE(SUCCEEDED(device->CreateVertexShader(v->GetBufferPointer(), v->GetBufferSize(), nullptr, &vs)));
    REQUIRE(SUCCEEDED(device->CreatePixelShader(p->GetBufferPointer(), p->GetBufferSize(), linkage.Get(), &ps)));
    REQUIRE(SUCCEEDED(linkage->CreateClassInstance("Red", 0, 0, 0, 0, &instance)));
    REQUIRE(SUCCEEDED(device->CreateGeometryShader(g->GetBufferPointer(), g->GetBufferSize(), nullptr, &gs)));
    REQUIRE(SUCCEEDED(device->CreateHullShader(h->GetBufferPointer(), h->GetBufferSize(), nullptr, &hs)));
    REQUIRE(SUCCEEDED(device->CreateDomainShader(d->GetBufferPointer(), d->GetBufferSize(), nullptr, &ds)));
    REQUIRE(SUCCEEDED(device->CreateComputeShader(c->GetBufferPointer(), c->GetBufferSize(), nullptr, &cs)));
    ctx->VSSetShader(vs.Get(), nullptr, 0);
    ctx->PSSetShader(ps.Get(), instance.GetAddressOf(), 1);
    CheckShader(ctx.Get(), &ID3D11DeviceContext::PSGetShader, ps.Get(), instance.Get());
    ctx->GSSetShader(gs.Get(), nullptr, 0);
    ctx->HSSetShader(hs.Get(), nullptr, 0);
    ctx->DSSetShader(ds.Get(), nullptr, 0);
    ctx->CSSetShader(cs.Get(), nullptr, 0);
    ComPtr<ID3D11InputLayout> layout;
    const D3D11_INPUT_ELEMENT_DESC element{"POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT};
    REQUIRE(SUCCEEDED(device->CreateInputLayout(&element, 1, v->GetBufferPointer(), v->GetBufferSize(), &layout)));
    ctx->IASetInputLayout(layout.Get());

    std::array<ID3D11Buffer*, D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT> buffers{};
    std::array<UINT, D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT> first{}, sizes{};
    std::array<ID3D11ShaderResourceView*, D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT> resources{};
    std::array<ID3D11SamplerState*, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> samplers{};
    ComPtr<ID3D11SamplerState> sampler;
    const CD3D11_SAMPLER_DESC sampleDesc(D3D11_DEFAULT);
    REQUIRE(SUCCEEDED(device->CreateSamplerState(&sampleDesc, &sampler)));
    buffers.fill(cb.Get());
    sizes.fill(16);
    for (UINT i = 0; i < first.size(); ++i) first[i] = (i + 1) * 16;
    resources.fill(srv.Get()); // Binding the framebuffer as an RTV would evict every one of these.
    samplers.fill(sampler.Get());
    const auto stage = [&](bool bind, auto setCB, auto getCB, auto setSRV, auto getSRV, auto setSampler, auto getSampler) {
        if (bind) {
            (ctx.Get()->*setCB)(0, UINT(buffers.size()), buffers.data(), first.data(), sizes.data());
            (ctx.Get()->*setSRV)(0, UINT(resources.size()), resources.data());
            (ctx.Get()->*setSampler)(0, UINT(samplers.size()), samplers.data());
        } else {
            decltype(buffers) readCB{};
            decltype(first) readFirst{}, readSizes{};
            decltype(resources) readSRV{};
            decltype(samplers) readSampler{};
            (ctx.Get()->*getCB)(0, UINT(buffers.size()), readCB.data(), readFirst.data(), readSizes.data());
            (ctx.Get()->*getSRV)(0, UINT(resources.size()), readSRV.data());
            (ctx.Get()->*getSampler)(0, UINT(samplers.size()), readSampler.data());
            CheckViews(readCB, buffers);
            CHECK(readFirst == first);
            CHECK(readSizes == sizes);
            CheckViews(readSRV, resources);
            CheckViews(readSampler, samplers);
        }
    };
    const auto stages = [&](bool bind) {
#define STAGE(S) stage(bind, &ID3D11DeviceContext1::S##SetConstantBuffers1, &ID3D11DeviceContext1::S##GetConstantBuffers1, \
                       &ID3D11DeviceContext::S##SetShaderResources, &ID3D11DeviceContext::S##GetShaderResources, \
                       &ID3D11DeviceContext::S##SetSamplers, &ID3D11DeviceContext::S##GetSamplers)
        STAGE(VS);
        STAGE(PS);
        STAGE(HS);
        STAGE(DS);
        STAGE(GS);
        STAGE(CS);
#undef STAGE
    };
    stages(true);
    std::array<D3D11_VIEWPORT, D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE> viewports{};
    std::array<D3D11_RECT, D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE> scissors{};
    for (UINT i = 0; i < viewports.size(); ++i) {
        viewports[i] = {float(i), 2, 13, 14, .2f, .8f};
        scissors[i] = {2, 3, 11, 12 + LONG(i)};
    }
    ctx->RSSetViewports(UINT(viewports.size()), viewports.data());
    ctx->RSSetScissorRects(UINT(scissors.size()), scissors.data());
    ComPtr<ID3D11RasterizerState> raster;
    CD3D11_RASTERIZER_DESC rasterDesc(D3D11_DEFAULT);
    rasterDesc.ScissorEnable = TRUE;
    REQUIRE(SUCCEEDED(device->CreateRasterizerState(&rasterDesc, &raster)));
    ctx->RSSetState(raster.Get());
    ComPtr<ID3D11DepthStencilState> depth;
    CD3D11_DEPTH_STENCIL_DESC depthDesc(D3D11_DEFAULT);
    depthDesc.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
    REQUIRE(SUCCEEDED(device->CreateDepthStencilState(&depthDesc, &depth)));
    ctx->OMSetDepthStencilState(depth.Get(), 37);
    ComPtr<ID3D11BlendState> blend;
    CD3D11_BLEND_DESC blendDesc(D3D11_DEFAULT);
    blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED;
    REQUIRE(SUCCEEDED(device->CreateBlendState(&blendDesc, &blend)));
    std::array<float, 4> factors{.1f, .2f, .3f, .4f};
    ctx->OMSetBlendState(blend.Get(), factors.data(), 0x12345678);

    PanelSession session;
    Startup startup;
    Config config;
    for (UINT count : {8u, 3u, 0u}) {
        CAPTURE(count, slots);
        // Full MRT, mixed MRT/UAV, and UAV-only. On FL11.1 the first case has only high UAVs.
        auto expectedColors = rtvs;
        auto expectedUavs = omUavs;
        std::fill(expectedColors.begin() + count, expectedColors.end(), nullptr);
        std::fill_n(expectedUavs.begin(), count, nullptr);
        const auto bindOutputs = [&] {
            if (count == slots)
                ctx->OMSetRenderTargets(count, rtvs.data(), dsv.Get());
            else
                ctx->OMSetRenderTargetsAndUnorderedAccessViews(count, rtvs.data(), dsv.Get(), count, slots - count,
                                                               omUavs.data() + count, nullptr);
        };
        const auto verify = [&] {
            decltype(rtvs) readColors{};
            ComPtr<ID3D11DepthStencilView> readDepth;
            Uavs readOM{}, readCS{};
            ctx->OMGetRenderTargets(UINT(rtvs.size()), readColors.data(), &readDepth);
            ctx->OMGetRenderTargetsAndUnorderedAccessViews(0, nullptr, nullptr, 0, slots, readOM.data());
            ctx->CSGetUnorderedAccessViews(0, slots, readCS.data());
            CheckViews(readColors, expectedColors);
            CHECK(readDepth.Get() == dsv.Get());
            CheckViews(readOM, expectedUavs);
            CheckViews(readCS, csUavs);
            stages(false);
            CheckShader(ctx.Get(), &ID3D11DeviceContext::VSGetShader, vs.Get());
            CheckShader(ctx.Get(), &ID3D11DeviceContext::PSGetShader, ps.Get(), instance.Get());
            CheckShader(ctx.Get(), &ID3D11DeviceContext::HSGetShader, hs.Get());
            CheckShader(ctx.Get(), &ID3D11DeviceContext::DSGetShader, ds.Get());
            CheckShader(ctx.Get(), &ID3D11DeviceContext::GSGetShader, gs.Get());
            CheckShader(ctx.Get(), &ID3D11DeviceContext::CSGetShader, cs.Get());
            decltype(vertices) readVB{};
            decltype(strides) readStrides{}, readOffsets{};
            ctx->IAGetVertexBuffers(0, UINT(vertices.size()), readVB.data(), readStrides.data(), readOffsets.data());
            CheckViews(readVB, vertices);
            CHECK(readStrides == strides);
            CHECK(readOffsets == offsets);
            ComPtr<ID3D11Buffer> index;
            DXGI_FORMAT format{};
            UINT offset{};
            ctx->IAGetIndexBuffer(&index, &format, &offset);
            CHECK(index.Get() == vb.Get());
            CHECK(format == DXGI_FORMAT_R32_UINT);
            CHECK(offset == 12);
            D3D11_PRIMITIVE_TOPOLOGY topology{};
            ctx->IAGetPrimitiveTopology(&topology);
            CHECK(topology == D3D11_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);
            ComPtr<ID3D11InputLayout> readLayout;
            ctx->IAGetInputLayout(&readLayout);
            CHECK(readLayout.Get() == layout.Get());
            decltype(streams) readSO{};
            ctx->SOGetTargets(UINT(streams.size()), readSO.data());
            CheckViews(readSO, streams);
            ComPtr<ID3D11Predicate> readPredicate;
            BOOL value{};
            ctx->GetPredication(&readPredicate, &value);
            CHECK(readPredicate.Get() == predicate.Get());
            CHECK(value == TRUE);
            ComPtr<ID3D11RasterizerState> readRS;
            ctx->RSGetState(&readRS);
            CHECK(readRS.Get() == raster.Get());
            decltype(viewports) readVP{};
            decltype(scissors) readRects{};
            UINT nv = UINT(viewports.size()), nr = UINT(scissors.size());
            ctx->RSGetViewports(&nv, readVP.data());
            ctx->RSGetScissorRects(&nr, readRects.data());
            CHECK(nv == viewports.size());
            CHECK(nr == scissors.size());
            CHECK(std::memcmp(viewports.data(), readVP.data(), sizeof(viewports)) == 0);
            CHECK(std::memcmp(scissors.data(), readRects.data(), sizeof(scissors)) == 0);
            ComPtr<ID3D11DepthStencilState> readDSS;
            ComPtr<ID3D11BlendState> readBlend;
            UINT stencil{}, mask{};
            decltype(factors) readFactors{};
            ctx->OMGetDepthStencilState(&readDSS, &stencil);
            ctx->OMGetBlendState(&readBlend, readFactors.data(), &mask);
            CHECK(readDSS.Get() == depth.Get());
            CHECK(stencil == 37);
            CHECK(readBlend.Get() == blend.Get());
            CHECK(readFactors == factors);
            CHECK(mask == 0x12345678);
        };
        bindOutputs();
        verify();
        for (bool enabled : {false, true}) {
            CAPTURE(enabled);
            config.enabled = enabled;
            bindOutputs();
            ImGui::SetCurrentContext(session.host);
            {
                D3D11StateGuard guard(pass);
                REQUIRE(guard);
                SettingsPanel::Draw(device.Get(), ctx.Get(), target.Get(), {config, startup});
            }
            REQUIRE(SettingsPanel::Open());
            CHECK(ImGui::GetCurrentContext() == session.host);
            verify();
        }
        bindOutputs();
        ImGui::SetCurrentContext(session.host);
        {
            D3D11StateGuard guard(pass);
            REQUIRE(guard);
            SettingsPanel::DrawToast(device.Get(), ctx.Get(), target.Get(), "Cooking");
        }
        CHECK(ImGui::GetCurrentContext() == session.host);
        verify();
    }
    ImGui::SetCurrentContext(session.host);
    SettingsPanel::Shutdown();
    CHECK(ImGui::GetCurrentContext() == session.host);

    // A skipped pass would trivially preserve every binding. Check the panel area,
    // away from both the top-left toast and the software cursor at the center.
    ctx->ClearState();
    D3D11_TEXTURE2D_DESC desc{};
    frame->GetDesc(&desc);
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> readback;
    REQUIRE(SUCCEEDED(device->CreateTexture2D(&desc, nullptr, &readback)));
    ctx->CopyResource(readback.Get(), frame.Get());
    D3D11_MAPPED_SUBRESOURCE map{};
    REQUIRE(SUCCEEDED(ctx->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &map)));
    const auto* row = static_cast<const unsigned char*>(map.pData) + 120 * map.RowPitch;
    const bool drawn = row[4 * 320 + 3] != 0;
    ctx->Unmap(readback.Get(), 0);
    CHECK(drawn);

    // With no GS/HS to force a refusal, even a single high UAV must prevent
    // the lightweight guard from attempting its destructive target replay.
    ctx->OMSetRenderTargetsAndUnorderedAccessViews(0, nullptr, nullptr, slots - 1, 1, &omUavs[slots - 1], nullptr);
    {
        D3D11DrawGuard guard(ctx.Get());
        CHECK_FALSE(static_cast<bool>(guard));
    }
    ComPtr<ID3D11UnorderedAccessView> last;
    ctx->OMGetRenderTargetsAndUnorderedAccessViews(0, nullptr, nullptr, slots - 1, 1, &last);
    CHECK(last.Get() == omUavs[slots - 1]);
}
} // namespace
