#include "viewer/D3D11NaniteRenderer.h"
#include "TestDevice.h"
#include "world/FxCatalog.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_message.hpp>
#include <DirectXPackedVector.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

using namespace snan;
using namespace snan::viewer;
using namespace DirectX;

TEST_CASE("Changing cell owners blends only matching surfaces and preserves depth", "[gpu][cell-transition][object-handoff]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    constexpr UINT size = 64;
    auto surface = [&](DXGI_FORMAT format, UINT bind) {
        D3D11_TEXTURE2D_DESC d{};
        d.Width = d.Height = size;
        d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
        d.Format = format;
        d.BindFlags = bind;
        if (!bind) {
            d.Usage = D3D11_USAGE_STAGING;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        }
        ComPtr<ID3D11Texture2D> t;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &t)));
        return t;
    };
    constexpr auto hdr = DXGI_FORMAT_R16G16B16A16_FLOAT;
    const auto color = surface(hdr, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE);
    const auto copy = surface(hdr, D3D11_BIND_RENDER_TARGET);
    const auto readColor = surface(hdr, 0);
    const auto readDepth = surface(DXGI_FORMAT_R24G8_TYPELESS, 0);
    ComPtr<ID3D11RenderTargetView> main, second;
    ComPtr<ID3D11ShaderResourceView> colorSRV, depthSRV;
    REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(color.Get(), nullptr, &main)));
    REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(copy.Get(), nullptr, &second)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(color.Get(), nullptr, &colorSRV)));
    ComPtr<ID3D11DepthStencilView> depth[3];
    ComPtr<ID3D11Texture2D> depthTextures[3];
    for (UINT i = 0; i < 3; ++i) {
        depthTextures[i] = surface(DXGI_FORMAT_R24G8_TYPELESS, D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE);
        D3D11_DEPTH_STENCIL_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        d.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(depthTextures[i].Get(), &d, &depth[i])));
    }
    D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    srv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srv.Texture2D.MipLevels = 1;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(depthTextures[0].Get(), &srv, &depthSRV)));

    D3D11NaniteRenderer r;
    RendererConfig config;
    config.width = config.height = size;
    config.chunkCapacity = config.candidateCapacity = config.survivorCapacity = config.visibleTriangleCapacity = 4096;
    std::string err;
    const bool ready = r.InitializeExternal(dev.Get(), ctx.Get(), config, StandaloneShaders(SNAN_SHADER_DIR), &err);
    INFO(err);
    REQUIRE(ready);

    SnanAsset plane;
    plane.materials.emplace_back().flags = kMaterialFlagDoubleSided;
    auto& g = plane.groups.emplace_back();
    g.error = std::numeric_limits<float>::max();
    g.clusterCount = 1;
    auto& c = plane.clusters.emplace_back();
    g.radius = c.radius = 2500;
    c.refinedGroup = -1;
    c.packedCone = 0x7f000000u;
    c.packedCounts = PackClusterCounts(4, 2);
    c.packedMeta = PackClusterMeta(0, 0, kMaterialFlagDoubleSided);
    c.aabbMin[0] = c.aabbMin[1] = -1600;
    c.aabbMax[0] = c.aabbMax[1] = 1600;
    for (const auto xy : {XMFLOAT2{-1600,-1600}, XMFLOAT2{1600,-1600}, XMFLOAT2{1600,1600}, XMFLOAT2{-1600,1600}}) {
        auto& v = plane.vertices.emplace_back();
        v.pos[0] = xy.x;
        v.pos[1] = xy.y;
        v.colorRgba8 = 0xffffffffu;
    }
    plane.packedTriangles = {0x020100u, 0x030200u};
    XMFLOAT4X4 world;
    XMStoreFloat4x4(&world, XMMatrixTranslation(-2048, 2048, 0));
    auto cell = CellGridIndex(-1, 0);
    const auto ground = r.AddAsset(plane);
    r.AddInstance(ground, world, cell, {}, 1, false, false, {}, 0, {}, 101);

    // The same cutout as a TREE in cell 0 and a STAT in cell 1. Its
    // right edge projects 0.32 pixels to the right of screen centre.
    plane.materials[0].flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    c.packedMeta = PackClusterMeta(0, 0, kClusterFlagAlphaTest | kClusterFlagDoubleSided | kClusterFlagFoliage);
    c.aabbMax[0] = 20;
    c.aabbMax[2] = 8;
    for (auto& v : plane.vertices) {
        if (v.pos[0] > 0) v.pos[0] = 20;
        else v.pos[2] = 8;
    }
    const auto card = r.AddAsset(std::move(plane));
    for (int x : {0, 1}) {
        XMStoreFloat4x4(&world, XMMatrixTranslation(2048.f + x * 4096.f, 2048, 0));
        r.AddInstance(card, world, CellGridIndex(x, 0), {}, 0, x == 0, false, {}, 0, {}, 102 + x);
    }
    // Cross an instance-word boundary with a second, offscreen piece.
    XMStoreFloat4x4(&world, XMMatrixTranslation(50000, 2048, 0));
    for (int i = 0; i < 30; ++i) r.AddInstance(ground, world, cell);
    r.AddInstance(ground, world, cell, {}, 1, false, false, {}, 0, {}, 101);
    XMStoreFloat4x4(&world, XMMatrixTranslation(2048.f - 3 * 4096.f, 2048, 0));
    r.AddInstance(ground, world, CellGridIndex(-3, 0), {}, 0, false, false, {}, 0, {{}, {0, 0, 1}, 1.f, 0.f});
    constexpr UINT castle = 0x5d2be;
    XMStoreFloat4x4(&world, XMMatrixTranslation(10240, 2048, 0));
    r.AddInstance(ground, world, CellGridIndex(2, 0), {}, 1, false, false, {}, 0, {}, castle);
    // Isolate each placement in the frustum even at 35k so we can count all submitted triangles.
    constexpr UINT landmark = 104, largeRef = 105, oversized = 106;
    XMStoreFloat4x4(&world, XMMatrixTranslation(2048.f + 24 * 4096.f, 2048, 0));
    r.AddInstance(ground, world, CellGridIndex(24, 0), {}, 0, true, false, {}, 0, {}, landmark, 0x10000u, 24, 0);
    XMStoreFloat4x4(&world, XMMatrixTranslation(2048.f + 40 * 4096.f, 2048, 0));
    r.AddInstance(ground, world, CellGridIndex(40, 0), {}, 0, false, false, {}, 0, {}, largeRef);
    XMStoreFloat4x4(&world, XMMatrixScaling(4, 4, 4) * XMMatrixTranslation(2048.f + 56 * 4096.f, 2048, 0));
    r.AddInstance(ground, world, CellGridIndex(56, 0), {}, 0, false, false, {}, 0, {}, oversized);
    REQUIRE(r.CommitScene(&err, std::array{1u}));

    ExternalRenderParams p;
    std::array<UINT, kCellMaskWords> mask;
    p.viewport = {0, 0, float(size), float(size), 0, 1};
    p.rtWidth = p.rtHeight = size;
    p.mainRTV = main.Get();
    p.mainColorSRV = colorSRV.Get();
    p.mainCopyRTV = second.Get();
    p.skyrimDSV = depth[0].Get();
    p.mainCopyDSV = depth[1].Get();
    p.postZCopyDSV = depth[2].Get();
    p.skyrimDepthSRV = depthSRV.Get();
    p.repairWaterHorizon = true;
    p.smoothCellHandoff = true;
    p.cellVisibleBitmask = mask;
    p.cameraWorldPos = p.posAdjust = {-2048, 2048, 12000};
    p.zNear = 15;
    p.zFar = 100000;
    p.projY = 6;
    XMStoreFloat4x4(&p.viewProj, XMMatrixPerspectiveFovRH(2 * std::atan(1.0f / p.projY), 1, p.zNear, p.zFar));
    p.enableHiZ = p.enableBackfaceCone = false;
    p.sunColor = {};
    p.skyAmbient = p.groundAmbient = {1, 0, 0};
    const float blue[] = {0,0,1,0.25f};
    auto sample = [&](ID3D11Texture2D* tex, ID3D11Texture2D* read, auto* value) {
        ctx->CopyResource(read, tex);
        D3D11_MAPPED_SUBRESOURCE data{};
        REQUIRE(SUCCEEDED(ctx->Map(read, 0, D3D11_MAP_READ, 0, &data)));
        std::memcpy(value, static_cast<char*>(data.pData) + (size / 2) * (data.RowPitch + sizeof(*value)), sizeof(*value));
        ctx->Unmap(read, 0);
    };
    auto depthAt = [&](float distance) { return -p.viewProj._33 + p.viewProj._43 / distance; };
    auto draw = [&](double t, bool native, float distance = 12000.f, bool cardEdge = false,
                    bool flipCell = false, bool expectSky = false) {
        mask.fill(~0u);
        if (native != flipCell) mask[cell >> 5] &= ~(1u << (cell & 31));
        ++p.mainFrameNumber;
        p.mainFrameSeconds = t;
        for (auto* target : {main.Get(), second.Get()}) ctx->ClearRenderTargetView(target, blue);
        const float z = native ? depthAt(distance) : 1.f;
        for (auto& d : depth) ctx->ClearDepthStencilView(d.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, z, 31);
        if (cardEdge && native) {
            // Native card on the left half. Its right-hand neighbour
            // can be either far background or occluding foreground.
            std::array<UINT, size * size> codes{};
            for (UINT i = 0; i < codes.size(); ++i) {
                const float value = (i % size < size / 2) ? depthAt(12000.f) : z;
                codes[i] = (31u << 24) | UINT(double(value) * 16777215.0 + .5);
            }
            D3D11_TEXTURE2D_DESC desc{};
            depthTextures[0]->GetDesc(&desc);
            desc.BindFlags = 0;
            D3D11_SUBRESOURCE_DATA initial{codes.data(), size * sizeof(UINT), 0};
            ComPtr<ID3D11Texture2D> src;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&desc, &initial, &src)));
            for (auto& tex : depthTextures) ctx->CopyResource(tex.Get(), src.Get());
        }
        REQUIRE(r.RenderIntoExternalTargets(p));
        std::array<std::uint16_t,4> a{}, b{};
        sample(color.Get(), readColor.Get(), &a);
        sample(copy.Get(), readColor.Get(), &b);
        CHECK(a == b);
        CHECK(PackedVector::XMConvertHalfToFloat(a[3]) == (native || cardEdge || expectSky ? 0.25f : 1.0f));
        UINT dz{};
        sample(depthTextures[0].Get(), readDepth.Get(), &dz);
        CHECK((dz >> 24) == 31);
        if (!native && !cardEdge) CHECK(((dz & 0xffffff) == 0xffffff) == expectSky);
        if (native) CHECK(std::abs(float(dz & 0xffffff) / 16777215.f - z) < 1e-7f);
        return PackedVector::XMConvertHalfToFloat(a[2]);
    };

    REQUIRE(draw(0.0, false) == 0);
    CHECK(draw(0.016, true) < 0.05f);
    CHECK(std::abs(draw(0.16, true) - .5f) < .02f);
    // The staging reads in draw() finish the previous frame before the
    // next call polls the query. Only the first blend in a run is counted.
    const auto arrival = r.CellFadeResult();
    REQUIRE(arrival.has_value());
    CHECK(arrival->frame == 2);
    CHECK(arrival->cells == 1);
    CHECK(arrival->pixels > 0);
    CHECK(arrival->pixels <= size * size);
    CHECK(draw(0.35, true) == 1);
    CHECK_FALSE(r.CellFadeResult().has_value());
    p.posAdjust.x += 16.f;
    p.cameraWorldPos.x += 16.f;
    CHECK(draw(0.37, false) > .95f);
    CHECK(draw(0.70, false) == 0);
    CHECK(draw(0.72, true, 9000) == 1); // disocclusion
    CHECK(draw(0.74, false) == 0);
    const auto occluded = r.CellFadeResult();
    REQUIRE(occluded.has_value());
    CHECK(occluded->pixels == 0);
    ++p.mainFrameNumber; // no interpolation across skipped frames
    CHECK(draw(0.76, true) == 1);
    p.smoothCellHandoff = false;
    CHECK(draw(0.78, false) == 0);

    auto lookAtCard = [&](int x, float move = 0.f) {
        cell = CellGridIndex(x, 0);
        p.cameraWorldPos.x = p.posAdjust.x = 2048.f + x * 4096.f - move;
    };
    p.smoothCellHandoff = true;
    // 25 units = 0.4 pixel here. The old nearest tap fell through a gap,
    // but the left neighbour hit a leaf. Expect 0.4 / 0.6 support, not
    // a full-strength smear or an abrupt jump to native blue.
    lookAtCard(0);
    CHECK(draw(1.0, false, 12000, true) == 1);
    lookAtCard(0, 25);
    CHECK(std::abs(draw(1.016, true) - 1.f / 3.f) < .04f);
    CHECK(draw(1.35, true) == 1);

    // Reverse direction. Accept matching native leaves next to a hole,
    // but do not reach around an occluder after it leaves the screen.
    lookAtCard(0);
    CHECK(draw(1.8, true, 24000, true) == 1);
    lookAtCard(0, 25);
    CHECK(std::abs(draw(1.816, false) - 2.f / 3.f) < .04f);
    lookAtCard(0);
    CHECK(draw(2.2, true, 9000, true) == 1);
    lookAtCard(0, 25);
    CHECK(draw(2.216, false) == 0);

    lookAtCard(0);
    CHECK(draw(2.6, false, 12000, true) == 1);
    lookAtCard(0, 25);
    CHECK(draw(2.616, true, 9000) == 1); // new surface too close
    lookAtCard(1);
    CHECK(draw(3.0, false, 12000, true) == 1);
    lookAtCard(1, 25);
    CHECK(draw(3.016, true) == 1); // same card as STAT
    p.smoothCellHandoff = false;
    lookAtCard(0);
    CHECK(draw(3.4, false, 12000, true) == 1);
    lookAtCard(0, 25);
    CHECK(draw(3.416, true) == 1);

    // Same cell bit throughout the second handover. Only the object's
    // ownership changes. Validate colour history, ordinary Z and both vetoes.
    lookAtCard(-1);
    const auto parts = r.ObjectPlacements(cell);
    REQUIRE(parts.size() == 2);
    CHECK(parts[0].instance == 0);
    CHECK(parts[1].instance == 33);
    p.objectHandoff = parts;
    CHECK(draw(4.0, false, 12000, false, true) == 0); // attached, still no native 3D
    CHECK(draw(4.1, false, 12000, false, false, true) == 1); // early native ownership
    r.SetHiddenFormIds(std::array{101u});
    CHECK(draw(4.2, false, 12000, false, true, true) == 1);
    r.SetHiddenFormIds({});
    REQUIRE(r.SetConditionVisibilityMask(std::array{0u}));
    CHECK(draw(4.3, false, 12000, false, true, true) == 1);
    REQUIRE(r.SetConditionVisibilityMask(std::array{1u}));
    const std::array stale{ObjectPlacement{cell, 999, 0}};
    p.objectHandoff = stale;
    CHECK(draw(4.4, false, 12000, false, true, true) == 1);
    p.smoothCellHandoff = true;
    p.objectHandoff = parts;
    CHECK(draw(4.5, false, 12000, false, true) == 0);
    p.objectHandoff = {};
    CHECK(draw(4.516, true) < 0.05f);
    CHECK(std::abs(draw(4.66, true) - .5f) < .02f);
    CHECK(draw(4.85, true) == 1);
    CHECK(draw(5.25, false) == 0);

    // Verify repeated identical hidden-FormID sets across cell transitions are idempotent
    // (required for NaniteRuntimeBackend's unchanged-span cache in src/skse/).
    p.smoothCellHandoff = false;
    p.objectHandoff = {};
    r.SetHiddenFormIds(std::array{101u});
    const float hiddenFirst = draw(5.40, false, 12000, false, false, true);
    const float hiddenSkipped = draw(5.42, false, 12000, false, false, true);
    r.SetHiddenFormIds(std::array{101u});
    const float hiddenResent = draw(5.44, false, 12000, false, false, true);
    CHECK(hiddenFirst == 1.0f);
    CHECK(hiddenSkipped == hiddenFirst);
    CHECK(hiddenResent == hiddenFirst);
    r.SetHiddenFormIds({});
    CHECK(draw(5.46, false) == 0.0f);

    // Red over the game's finished blue copy at the same place, by weight. Ours is red without any blue.
    auto mix = [&](bool ourCell) {
        mask.fill(~0u);
        if (!ourCell) mask[cell >> 5] &= ~(1u << (cell & 31));
        ++p.mainFrameNumber;
        for (auto* target : {main.Get(), second.Get()}) ctx->ClearRenderTargetView(target, blue);
        for (auto& d : depth) ctx->ClearDepthStencilView(d.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, depthAt(12000.f), 31);
        REQUIRE(r.RenderIntoExternalTargets(p));
        std::array<std::uint16_t,4> a{}, b{};
        sample(color.Get(), readColor.Get(), &a);
        sample(copy.Get(), readColor.Get(), &b);
        CHECK(a == b);
        CHECK(std::abs(1.f - PackedVector::XMConvertHalfToFloat(a[0]) - PackedVector::XMConvertHalfToFloat(a[2])) < .01f);
        return PackedVector::XMConvertHalfToFloat(a[2]);
    };
    p.nativeShadowRange = 40000.f;
    p.objectDissolve = parts;
    p.dissolveWeight = .25f;
    CHECK(std::abs(mix(true) - .75f) < .01f);
    p.objectHandoff = parts; // the cell has joined in the meantime
    CHECK(std::abs(mix(false) - .75f) < .01f);
    p.objectDissolve = {};
    CHECK(mix(false) == 0.f);
    p.objectHandoff = {};
    CHECK(mix(false) == 1.f);
    CHECK(mix(true) == 0.f);
    // Loaded, but the game does not shade it yet. The eye is 12000 away, less half the radius.
    const float reach = 12000.f - .5f * 2500.f;
    p.nativeShadowRange = reach - 50.f;
    CHECK(mix(false) == 0.f);
    p.nativeShadowRange = reach + 300.f;
    CHECK(std::abs(mix(false) - .5f) < .02f);
    p.nativeShadowRange = reach + 650.f;
    CHECK(mix(false) == 1.f);
    // Ours never stays over the game's copy of something that turns: the two show different angles.
    lookAtCard(-3);
    p.nativeShadowRange = reach - 50.f;
    CHECK(mix(true) == 0.f);
    CHECK(mix(false) == 1.f);

    // A live IsFullLOD tree owns its pose at any distance. Ordinary large references still get
    // shadow coverage at 12k, but neither may duplicate native geometry without a depth pull.
    // Leave the cell visible and depth clear so a duplicate cannot hide behind the native surface.
    p.nativeShadowRange = 8000.f;
    auto checkPlacement = [&](int x, UINT form, float distance, bool live, bool drawn) {
        CAPTURE(form, distance, live, drawn);
        lookAtCard(x);
        p.cameraWorldPos.z = p.posAdjust.z = distance;
        if (live) r.SetHiddenFormIds(std::array{form});
        else r.SetHiddenFormIds({});
        CHECK(draw(p.mainFrameSeconds + .016, false, distance, false, false, !drawn) == (drawn ? 0.f : 1.f));
        CHECK(r.ReadbackLastFrameStats().VisibleTriangles() == (drawn ? 2u : 0u));
    };
    for (const float distance : {12000.f, 35000.f}) {
        checkPlacement(24, landmark, distance, true, false);
        checkPlacement(24, landmark, distance, false, true);
        checkPlacement(40, largeRef, distance, true, distance == 12000.f);
        checkPlacement(40, largeRef, distance, false, true);
    }
    // At 23k the centre is still in range, but the 10k radius reaches beyond the 32k cutoff.
    checkPlacement(56, oversized, 23000.f, true, false);
    checkPlacement(56, oversized, 23000.f, false, true);

    // The window lies seven units in front of its backing. At 18k the
    // building moves 36 units forward in Z, enough to bury an unbiased pane.
    lookAtCard(2);
    world::FxCatalog panes;
    panes.worldspaceFormId = 0x3c;
    panes.materials.emplace_back().flags = world::kFxFlagExternalWindow | world::kFxFlagAdditive | world::kFxFlagDoubleSided;
    for (const auto xy : {XMFLOAT2{-256,-256}, XMFLOAT2{256,-256}, XMFLOAT2{256,256}, XMFLOAT2{-256,256}})
        panes.vertices.push_back({{xy.x, xy.y, 7.f}, {0, 0, 1}});
    panes.indices = {0, 1, 2, 0, 2, 3};
    panes.submeshes.push_back({0, 0, 4, 0, 6});
    panes.assets.push_back({0, static_cast<UINT>(world::DistantFxKind::Window), 0, 1, {}, 400.f});
    panes.instances.push_back({castle, 0, {10240, 2048, 0}, {}, 1.f, 2, 0});
    REQUIRE(r.UploadFxCatalog(&panes, nullptr, &err));
    p.nativeShadowRange = 8145.f;
    auto green = [&](float distance, bool night, bool loaded, bool foreground = false) {
        mask.fill(~0u);
        if (loaded) mask[cell >> 5] &= ~(1u << (cell & 31));
        p.cameraWorldPos.z = p.posAdjust.z = distance;
        p.windowGlowColor = {0, night ? 1.f : 0.f, 0};
        ++p.mainFrameNumber;
        for (auto* target : {main.Get(), second.Get()}) ctx->ClearRenderTargetView(target, blue);
        for (auto& d : depth) ctx->ClearDepthStencilView(d.Get(), D3D11_CLEAR_DEPTH, foreground ? depthAt(distance - 200.f) : 1.f, 0);
        REQUIRE(r.RenderIntoExternalTargets(p));
        std::array<std::uint16_t,4> a{}, b{};
        sample(color.Get(), readColor.Get(), &a);
        sample(copy.Get(), readColor.Get(), &b);
        CHECK(a == b);
        return PackedVector::XMConvertHalfToFloat(a[1]);
    };
    for (const float distance : {36000.f, 30500.f, 24000.f, 18000.f}) {
        CAPTURE(distance);
        // Interpolation can round down one half-float step at full intensity.
        CHECK(std::abs(green(distance, true, false) - 1.f) < .001f);
        CHECK(green(distance, false, false) == 0.f);
        CHECK(green(distance, true, false, true) == 0.f);
    }
    r.SetHiddenFormIds(std::array{castle});
    CHECK(green(35000, true, false) == 0.f);
    CHECK(green(24000, true, false) == 0.f);
    CHECK(std::abs(green(23700, true, false) - .5f) < .01f);
    CHECK(std::abs(green(23400, true, false) - 1.f) < .001f);
    CHECK(std::abs(green(18000, true, false) - 1.f) < .001f); // large ref, still covered by the distant mesh
    CHECK(std::abs(green(18000, true, true) - 1.f) < .001f);
    CHECK(std::abs(green(9095, true, true) - .5f) < .01f);
    CHECK(green(8500, true, true) == 0.f);
    CHECK(green(8500, true, false) == 0.f);
    r.SetHiddenFormIds({});
    CHECK(green(8500, true, true) == 0.f);
    CHECK(std::abs(green(8500, true, false) - 1.f) < .001f);
    REQUIRE(r.SetConditionVisibilityMask(std::array{0u}));
    CHECK(green(18000, true, false) == 0.f);
    for (const auto& msg : r.DrainDebugMessages()) FAIL_CHECK(msg);
}

TEST_CASE("Active-cell whitelist QueryCookedPlacement and merged XOR plane invariants", "[gpu][cell-transition][active-cell-whitelist]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    constexpr UINT size = 64;
    auto surface = [&](DXGI_FORMAT format, UINT bind) {
        D3D11_TEXTURE2D_DESC d{};
        d.Width = d.Height = size;
        d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
        d.Format = format;
        d.BindFlags = bind;
        if (!bind) {
            d.Usage = D3D11_USAGE_STAGING;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        }
        ComPtr<ID3D11Texture2D> t;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &t)));
        return t;
    };
    const auto color = surface(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_RENDER_TARGET);
    const auto readColor = surface(DXGI_FORMAT_R16G16B16A16_FLOAT, 0);
    const auto depthTex = surface(DXGI_FORMAT_R24G8_TYPELESS, D3D11_BIND_DEPTH_STENCIL);
    ComPtr<ID3D11RenderTargetView> mainRtv;
    ComPtr<ID3D11DepthStencilView> mainDsv;
    REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(color.Get(), nullptr, &mainRtv)));
    D3D11_DEPTH_STENCIL_VIEW_DESC dsvDesc{};
    dsvDesc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dsvDesc.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(depthTex.Get(), &dsvDesc, &mainDsv)));

    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = cfg.height = size;
    cfg.chunkCapacity = cfg.candidateCapacity = cfg.survivorCapacity = cfg.visibleTriangleCapacity = 4096;
    std::string err;
    REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));

    SnanAsset quad;
    quad.materials.emplace_back().flags = 0u;
    auto& g = quad.groups.emplace_back();
    g.error = std::numeric_limits<float>::max();
    g.clusterCount = 1;
    auto& c = quad.clusters.emplace_back();
    g.radius = c.radius = 2500.f;
    c.refinedGroup = -1;
    c.packedCone = 0x7f000000u;
    c.packedCounts = PackClusterCounts(4, 2);
    c.packedMeta = PackClusterMeta(0, 0, 0u);
    c.aabbMin[0] = c.aabbMin[1] = -1200.f;
    c.aabbMax[0] = c.aabbMax[1] = 1200.f;
    for (const auto xy : {XMFLOAT2{-1200,-1200}, XMFLOAT2{1200,-1200}, XMFLOAT2{1200,1200}, XMFLOAT2{-1200,1200}}) {
        auto& v = quad.vertices.emplace_back();
        v.pos[0] = xy.x;
        v.pos[1] = xy.y;
        v.colorRgba8 = 0xffffffffu;
    }
    quad.packedTriangles = {0x020100u, 0x030200u};
    constexpr std::uint32_t kFormA = 0x1001u, kBaseA = 0x2001u;
    constexpr std::uint32_t kFormCond = 0x1002u, kBaseCond = 0x2002u;
    constexpr std::uint32_t kFormMixed = 0x1003u, kBaseMixed = 0x2003u;
    constexpr std::uint32_t kFormAll2S = 0x1004u, kBaseAll2S = 0x2004u;
    SnanAsset mixedQuad = quad;
    mixedQuad.materials[0].flags = kMaterialFlagDoubleSided;
    mixedQuad.materials.emplace_back().flags = 0u;
    const auto mixedAssetId = r.AddAsset(std::move(mixedQuad));
    SnanAsset all2sQuad = quad;
    all2sQuad.materials[0].flags = kMaterialFlagDoubleSided;
    const auto all2sAssetId = r.AddAsset(std::move(all2sQuad));
    const auto assetId = r.AddAsset(std::move(quad));

    const std::uint32_t cellA = CellGridIndex(0, 0);
    const std::uint32_t cellB = CellGridIndex(1, 0);
    XMFLOAT4X4 worldA;
    XMStoreFloat4x4(&worldA, XMMatrixTranslation(2048.f, 2048.f, 0.f));
    const std::uint32_t instA = r.AddInstance(assetId, worldA, cellA, {}, 0u, false, false, {}, 0u, {}, kFormA,
                                              0u, 0, 0, kBaseA, {0.1f, -0.2f, 1.5f}, 1.25f);
    // Instance with a cooked enable-parent condition (condition index 1) must fail closed even when enabled.
    r.AddInstance(assetId, worldA, cellA, {}, 1u, false, false, {}, 0u, {}, kFormCond,
                  0u, 0, 0, kBaseCond, {0.f, 0.f, 0.f}, 1.0f);
    // Mixed single/double-sided vs uniformly double-sided assets in an offscreen cell for materialFlagsAnd/Or checks.
    XMFLOAT4X4 worldB;
    XMStoreFloat4x4(&worldB, XMMatrixTranslation(6144.f, 2048.f, 0.f));
    r.AddInstance(mixedAssetId, worldB, cellB, {}, 0u, false, false, {}, 0u, {}, kFormMixed,
                  0u, 1, 0, kBaseMixed, {0.f, 0.f, 0.f}, 1.0f);
    r.AddInstance(all2sAssetId, worldB, cellB, {}, 0u, false, false, {}, 0u, {}, kFormAll2S,
                  0u, 1, 0, kBaseAll2S, {0.f, 0.f, 0.f}, 1.0f);
    constexpr std::uint32_t split = 0x1005, movedSplit = 0x1006, mixedSplit = 0x1007;
    for (auto form : {split, movedSplit, mixedSplit}) {
        auto second = worldB;
        if (form == movedSplit) second._41 += 12.f;
        r.AddInstance(assetId, worldB, cellB, {}, 0u, false, false, {}, 0u, {}, form,
                      0u, 1, 0, kBaseA, {}, 1.f);
        r.AddInstance(all2sAssetId, second, cellB, {}, 0u, false, false, {}, 0u, {}, form,
                      0u, 1, 0, form == mixedSplit ? kBaseMixed : kBaseA, {}, 1.f);
    }
    const std::array condWords{0xFFFFFFFFu};
    // A queued instance is not drawable until the upload (including pinned roots) commits.
    REQUIRE(r.QueryCookedPlacement(kFormA, kBaseA, {2048.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 1.25f).status ==
            CookedMatchStatus::Missing);
    REQUIRE(r.CommitScene(&err, condWords));
    REQUIRE(r.SetConditionVisibilityMask(condWords));

    // 1. QueryCookedPlacement: Matched (including 2*pi rotation wraparound), materialFlagsAnd/Or + strict rejections
    const float kTwoPi = 6.28318530717958647692f;
    const auto ok = r.QueryCookedPlacement(kFormA, kBaseA, {2048.f, 2048.f, 0.f}, {0.1f + kTwoPi, -0.2f - kTwoPi, 1.5f}, 1.25f);
    CHECK(ok.status == CookedMatchStatus::Matched);
    CHECK(ok.instanceCount == 1u);
    CHECK(ok.materialFlagsOr == 0u);
    CHECK(ok.materialFlagsAnd == 0u);

    const auto mixedQ = r.QueryCookedPlacement(kFormMixed, kBaseMixed, {6144.f, 2048.f, 0.f}, {0.f, 0.f, 0.f}, 1.0f);
    CHECK(mixedQ.status == CookedMatchStatus::Matched);
    CHECK((mixedQ.materialFlagsOr & kMaterialFlagDoubleSided) != 0u);
    CHECK((mixedQ.materialFlagsAnd & kMaterialFlagDoubleSided) == 0u); // mixed submesh fails per-submesh double-sided check

    const auto all2sQ = r.QueryCookedPlacement(kFormAll2S, kBaseAll2S, {6144.f, 2048.f, 0.f}, {0.f, 0.f, 0.f}, 1.0f);
    CHECK(all2sQ.status == CookedMatchStatus::Matched);
    CHECK((all2sQ.materialFlagsOr & kMaterialFlagDoubleSided) != 0u);
    CHECK((all2sQ.materialFlagsAnd & kMaterialFlagDoubleSided) != 0u);

    const auto swapped = r.QueryCookedPlacement(kFormA, 0x9999u, {2048.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 1.25f);
    CHECK(swapped.status == CookedMatchStatus::BaseMismatch);
    CHECK(swapped.cookedBaseFormId == kBaseA);
    CHECK(swapped.instanceCount == 1u);
    CHECK(swapped.inObjectPlacements);
    const auto moved = r.QueryCookedPlacement(kFormA, 0x9999u, {2060.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 1.25f);
    CHECK(moved.status == CookedMatchStatus::TransformMismatch);
    CHECK_FALSE(moved.inObjectPlacements);
    // A winter live base against an ordinary two-piece cook. Only a
    // consistent base and transform across both pieces can support a wait.
    auto winter = [&](std::uint32_t form) {
        return r.QueryCookedPlacement(form, 0x9999u, {6144.f, 2048.f, 0.f}, {}, 1.f);
    };
    const auto intact = winter(split);
    CHECK(intact.status == CookedMatchStatus::BaseMismatch);
    CHECK(intact.cookedBaseFormId == kBaseA);
    CHECK(intact.instanceCount == 2);
    CHECK(intact.inObjectPlacements);
    const auto displaced = winter(movedSplit);
    CHECK(displaced.status == CookedMatchStatus::TransformMismatch);
    CHECK_FALSE(displaced.inObjectPlacements);
    const auto inconsistent = winter(mixedSplit);
    CHECK(inconsistent.status == CookedMatchStatus::BaseMismatch);
    CHECK_FALSE(inconsistent.inObjectPlacements);
    CHECK(r.QueryCookedPlacement(kFormA, 0u, {2048.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 1.25f).status == CookedMatchStatus::BaseMismatch);
    CHECK(r.QueryCookedPlacement(kFormA, kBaseA, {2060.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 1.25f).status == CookedMatchStatus::TransformMismatch);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    CHECK(r.QueryCookedPlacement(kFormA, kBaseA, {qnan, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 1.25f).status == CookedMatchStatus::TransformMismatch);
    CHECK(r.QueryCookedPlacement(kFormA, kBaseA, {2048.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, qnan).status == CookedMatchStatus::TransformMismatch);
    CHECK(r.QueryCookedPlacement(kFormA, kBaseA, {2048.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 0.0f).status == CookedMatchStatus::TransformMismatch);
    CHECK(r.QueryCookedPlacement(kFormCond, kBaseCond, {2048.f, 2048.f, 0.f}, {0.f, 0.f, 0.f}, 1.0f).status == CookedMatchStatus::DisabledCondition);
    CHECK(r.QueryCookedPlacement(0xDEADBEEFu, kBaseA, {2048.f, 2048.f, 0.f}, {0.f, 0.f, 0.f}, 1.0f).status == CookedMatchStatus::Missing);

    // 2. Merged XOR plane + ObjectHandoff override + dissolve exclusion + reflection skip + clear
    std::array<std::uint32_t, kCellMaskWords> mask{};
    mask.fill(~0u);
    ExternalRenderParams p{};
    p.mainRTV = mainRtv.Get();
    p.skyrimDSV = mainDsv.Get();
    p.rtWidth = p.rtHeight = size;
    p.viewport = {0.f, 0.f, float(size), float(size), 0.f, 1.f};
    p.cameraWorldPos = p.posAdjust = {2048.f, 2048.f, 12000.f};
    p.zNear = 15.f;
    p.zFar = 100000.f;
    p.projY = 6.f;
    XMStoreFloat4x4(&p.viewProj, XMMatrixPerspectiveFovRH(2.f * std::atan(1.0f / p.projY), 1.f, p.zNear, p.zFar));
    p.enableHiZ = false;
    p.enableBackfaceCone = false;
    p.debugMode = DebugMode::Lit;
    p.errorThresholdPx = 1.f;
    p.cellVisibleBitmask = mask;
    p.sunColor = {1.f, 1.f, 1.f};
    p.skyAmbient = p.groundAmbient = {0.5f, 0.5f, 0.5f};

    auto renderOnce = [&]() -> std::uint32_t {
        ++p.mainFrameNumber;
        const float bg[4]{0, 0, 0, 1};
        ctx->ClearRenderTargetView(mainRtv.Get(), bg);
        ctx->ClearDepthStencilView(mainDsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
        REQUIRE(r.RenderIntoExternalTargets(p));
        return r.ReadbackLastFrameStats().VisibleTriangles();
    };

    // Hide cellA and cellB in CellMask -> baseline draws 0 tris
    mask[cellA >> 5u] &= ~(1u << (cellA & 31u));
    mask[cellB >> 5u] &= ~(1u << (cellB & 31u));
    CHECK(renderOnce() == 0u);
    CHECK(r.ActiveXorInstanceCount() == 0u);

    // Enable kFormA in activeCellWhitelistForms -> XOR=1 makes kFormA visible (2 tris) while kFormCond stays hidden
    const std::array wlArr{kFormA};
    p.activeCellWhitelistForms = wlArr;
    CHECK(renderOnce() == 2u);
    CHECK(r.ActiveXorInstanceCount() == 1u);

    // The grid and dataset stay fixed. Each toggle must change the XOR and draw
    // exactly once without relying on a camera cut or cell visibility update.
    for (int cycle = 0; cycle < 2; ++cycle) {
        p.activeCellWhitelistForms = {};
        CHECK(renderOnce() == 0u);
        CHECK(r.ActiveXorInstanceCount() == 0u);
        p.activeCellWhitelistForms = wlArr;
        CHECK(renderOnce() == 2u);
        CHECK(r.ActiveXorInstanceCount() == 1u);
    }

    // Reflection pass must NOT clear or thrash the active XOR plane (L4)
    p.isWaterReflection = true;
    p.passRTV = mainRtv.Get();
    p.passDSV = mainDsv.Get();
    p.activeCellWhitelistForms = {};
    REQUIRE(r.RenderIntoExternalTargets(p));
    CHECK(r.ActiveXorInstanceCount() == 1u);
    p.isWaterReflection = false;
    p.passRTV = nullptr;
    p.passDSV = nullptr;

    // Cell becomes visible in CellMask while ObjectHandoff tries to hide instA + dissolve it:
    // whitelist invariant forces (cellVis ^ xorBit) == 1 (XOR=0) and excludes instA from dissolve.
    // Set nativeShadowRange > camera distance (12,000u) so GeometryOptions & 64 is active and OwnerWeight
    // genuinely evaluates the dissolve plane (bit 128).
    auto readCenterLuma = [&]() -> float {
        ctx->CopyResource(readColor.Get(), color.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        REQUIRE(SUCCEEDED(ctx->Map(readColor.Get(), 0, D3D11_MAP_READ, 0, &mapped)));
        const auto* row = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(mapped.pData) + (size / 2) * mapped.RowPitch);
        const float rC = PackedVector::XMConvertHalfToFloat(row[(size / 2) * 4 + 0]);
        const float gC = PackedVector::XMConvertHalfToFloat(row[(size / 2) * 4 + 1]);
        const float bC = PackedVector::XMConvertHalfToFloat(row[(size / 2) * 4 + 2]);
        ctx->Unmap(readColor.Get(), 0);
        return std::max({rC, gC, bC});
    };

    mask[cellA >> 5u] |= (1u << (cellA & 31u));
    const std::array handoffArr{ObjectPlacement{cellA, kFormA, instA}};
    p.nativeShadowRange = 20000.f;
    p.objectHandoff = handoffArr;
    p.objectDissolve = handoffArr;
    p.dissolveWeight = 0.0f;
    p.activeCellWhitelistForms = wlArr;
    CHECK(renderOnce() == 4u);
    CHECK(r.ActiveXorInstanceCount() == 0u);

    // Disable kFormCond so ONLY kFormA can shade the center pixel:
    // 2a. Control (WITHOUT whitelist, instA in objectDissolve with dissolveWeight=0.0f):
    // NaniteDraw floors dissolved alpha at 1/512 (zero marks grass), so blended luma is ~1.5/512 (~0.00293).
    const std::array condOff{0u};
    REQUIRE(r.SetConditionVisibilityMask(condOff));
    p.objectHandoff = {};
    p.objectDissolve = handoffArr;
    p.activeCellWhitelistForms = {};
    CHECK(renderOnce() == 2u);
    const float dissolvedLuma = readCenterLuma();
    CHECK(dissolvedLuma < 0.01f);

    // 2b. With whitelist: instA is excluded from dissolve AND override keeps it visible -> full un-dissolved luma!
    p.objectHandoff = handoffArr;
    p.objectDissolve = handoffArr;
    p.activeCellWhitelistForms = wlArr;
    CHECK(renderOnce() == 2u);
    CHECK(r.ActiveXorInstanceCount() == 0u);
    const float whitelistedLuma = readCenterLuma();
    CHECK(whitelistedLuma > 0.5f);
    CHECK(whitelistedLuma > 100.0f * dissolvedLuma);

    // Clear whitelist & handoff and hide cellA again -> back to 0 tris, 0 active XOR
    mask[cellA >> 5u] &= ~(1u << (cellA & 31u));
    p.nativeShadowRange = 0.f;
    p.objectHandoff = {};
    p.objectDissolve = {};
    p.activeCellWhitelistForms = {};
    CHECK(renderOnce() == 0u);
    CHECK(r.ActiveXorInstanceCount() == 0u);
    for (const auto& msg : r.DrainDebugMessages()) FAIL_CHECK(msg);

    // 3. AdoptUpload scene swap resets stale XOR state and preserves cooked placement metadata
    auto makeQuad = []() {
        SnanAsset q;
        q.materials.emplace_back().flags = 0u;
        auto& gq = q.groups.emplace_back();
        gq.error = std::numeric_limits<float>::max();
        gq.clusterCount = 1;
        auto& cq = q.clusters.emplace_back();
        gq.radius = cq.radius = 2500.f;
        cq.refinedGroup = -1;
        cq.packedCone = 0x7f000000u;
        cq.packedCounts = PackClusterCounts(4, 2);
        cq.packedMeta = PackClusterMeta(0, 0, 0u);
        cq.aabbMin[0] = cq.aabbMin[1] = -1200.f;
        cq.aabbMax[0] = cq.aabbMax[1] = 1200.f;
        for (const auto xy : {XMFLOAT2{-1200,-1200}, XMFLOAT2{1200,-1200}, XMFLOAT2{1200,1200}, XMFLOAT2{-1200,1200}}) {
            auto& v = q.vertices.emplace_back();
            v.pos[0] = xy.x;
            v.pos[1] = xy.y;
            v.colorRgba8 = 0xffffffffu;
        }
        q.packedTriangles = {0x020100u, 0x030200u};
        return q;
    };
    D3D11NaniteRenderer dst;
    REQUIRE(dst.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
    // Populate and dirty dst with an active XOR whitelist entry before adopting a fresh upload.
    const auto staleAsset = dst.AddAsset(makeQuad());
    dst.AddInstance(staleAsset, worldA, cellA, {}, 0u, false, false, {}, 0u, {}, kFormA,
                    0u, 0, 0, kBaseA, {0.1f, -0.2f, 1.5f}, 1.25f);
    REQUIRE(dst.CommitScene(&err));
    ++p.mainFrameNumber;
    p.activeCellWhitelistForms = wlArr;
    const float bg[4]{0, 0, 0, 1};
    ctx->ClearRenderTargetView(mainRtv.Get(), bg);
    ctx->ClearDepthStencilView(mainDsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
    REQUIRE(dst.RenderIntoExternalTargets(p));
    CHECK(dst.ActiveXorInstanceCount() == 1u);

    dst.ClearScene();
    auto upload = dst.NewUploadTarget();
    REQUIRE(upload != nullptr);
    const auto assetId2 = upload->AddAsset(makeQuad());
    upload->AddInstance(assetId2, worldA, cellA, {}, 0u, false, false, {}, 0u, {}, kFormA,
                        0u, 0, 0, kBaseA, {0.1f, -0.2f, 1.5f}, 1.25f);
    REQUIRE(upload->CommitScene(&err));
    REQUIRE(dst.AdoptUpload(*upload));
    CHECK(dst.ActiveXorInstanceCount() == 0u);
    CHECK(dst.QueryCookedPlacement(kFormA, kBaseA, {2048.f, 2048.f, 0.f}, {0.1f, -0.2f, 1.5f}, 1.25f).status ==
          CookedMatchStatus::Matched);
    ++p.mainFrameNumber;
    p.activeCellWhitelistForms = wlArr;
    ctx->ClearRenderTargetView(mainRtv.Get(), bg);
    ctx->ClearDepthStencilView(mainDsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
    REQUIRE(dst.RenderIntoExternalTargets(p));
    CHECK(dst.ReadbackLastFrameStats().VisibleTriangles() == 2u);
    CHECK(dst.ActiveXorInstanceCount() == 1u);
    for (const auto& msg : dst.DrainDebugMessages()) FAIL_CHECK(msg);
}
