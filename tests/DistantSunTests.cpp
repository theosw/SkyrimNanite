#include "viewer/D3D11NaniteRenderer.h"
#include "core/DagBuilder.h"
#include "TestDevice.h"
#include <DirectXPackedVector.h>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace snan::viewer;
using namespace snan;
using namespace DirectX;

TEST_CASE("The coarse shadow mask releases the incoming row one completed cell at a time", "[cpu][distant-sun]")
{
    NativeSunView view;
    view.loadedOrigin[0] = 0;
    view.loadedOrigin[1] = -7;
    for (int x = 2; x <= 6; ++x) view.MarkAttachedCell(x, -5, false);
    CHECK(view.loadedCells[0] == 0u);
    view.MarkAttachedCell(2, -5, true);
    view.MarkAttachedCell(4, -5, false);
    view.MarkAttachedCell(7, -4, true);
    view.MarkAttachedCell(0, -3, true);
    view.MarkAttachedCell(7, 0, true);
    for (const int x : {-1, 8}) view.MarkAttachedCell(x, -5, true);
    for (const int y : {-8, 1}) view.MarkAttachedCell(2, y, true);
    CHECK(view.loadedCells[0] == ((1u << 18) | (1u << 31)));
    CHECK(view.loadedCells[1] == (1u | (1u << 31)));
}

TEST_CASE("Distant sun holds a stable orthographic light view and rejects invalid lighting", "[stage1][cpu][distant-sun]")
{
    DistantSun::Projection a{}, b{};
    REQUIRE(DistantSun::Project(a, {0, 0, 0}, {0, 0, 1}, nullptr));
    CHECK(a.x.x > 0);
    CHECK(a.y.y > 0);
    CHECK(a.z.z < 0);
    CHECK(a.z.w == 0.5f);
    REQUIRE(DistantSun::Project(b, {11, 22, -3}, {0.0002f, 0, 1}, &a));
    CHECK(std::memcmp(&a, &b, sizeof(a)) == 0);
    REQUIRE(DistantSun::Project(b, {4000, 0, 0}, {0, 0, 1}, &a));
    CHECK(a.x.w != b.x.w);
    const float pixels = (b.x.w - a.x.w) * DistantSun::resolution * 0.5f;
    CHECK(std::abs(pixels - std::round(pixels)) < 0.001f);
    REQUIRE(DistantSun::Project(b, {0, 0, 0}, {-1, 0, 1}, &a));
    CHECK(std::abs(b.x.x - b.x.z) < 1e-9f);
    CHECK(b.z.x > 0);
    CHECK_FALSE(DistantSun::Project(b, {}, {1, 0, 0}, &a));
    CHECK_FALSE(DistantSun::Project(b, {}, {0, 0, -1}, &a));
    CHECK_FALSE(DistantSun::Project(b, {}, {0, 0, std::numeric_limits<float>::quiet_NaN()}, &a));
}

TEST_CASE("Distant sun keeps its texel grid through recentering and small light changes", "[stage1][cpu][distant-sun]")
{
    constexpr float step = 64.0f * DistantSun::texel;
    XMFLOAT3 eye{96 * step, -128 * step, 8192};
    DistantSun::Projection start{}, moved{}, next{};
    REQUIRE(DistantSun::Project(start, eye, {0, 0, 1}, nullptr));
    eye.x += 1.25f * step;
    eye.y -= 0.75f * step; // Outside the nearest snap, still inside the guard.
    eye.z += 12288;
    REQUIRE(DistantSun::Project(moved, eye, {0.0012f, 0, 1}, &start));
    auto expected = start;
    expected.x.w -= step / DistantSun::halfWidth;
    expected.z.w += 12288.0f / (2 * DistantSun::halfDepth);
    CHECK(std::memcmp(&moved, &expected, sizeof(moved)) == 0);
    REQUIRE(DistantSun::Project(next, eye, {0.0012f, 0, 1}, &moved));
    CHECK(std::memcmp(&next, &moved, sizeof(next)) == 0);
    // The two small turns add up against the original light direction.
    REQUIRE(DistantSun::Project(next, eye, {0.0024f, 0, 1}, &moved));
    CHECK(next.z.x != start.z.x);
}

TEST_CASE("Copies far off the original stay loaded for the sun map, and their parents with them", "[stage1][cpu][distant-sun]")
{
    // A chain, finest first: each group was made from the one before it.
    SnanAsset asset;
    for (const float error : {10.0f, 90.0f, 101.0f, 700.0f, std::numeric_limits<float>::max()}) {
        auto& c = asset.clusters.emplace_back();
        c.parentGroup = static_cast<std::uint32_t>(asset.groups.size());
        c.refinedGroup = static_cast<std::int32_t>(asset.groups.size()) - 1;
        auto& g = asset.groups.emplace_back();
        g.error = error;
        g.clusterOffset = c.parentGroup;
        g.clusterCount = 1;
    }
    CHECK(DistantSun::KeptGroups(asset) == std::vector<std::uint8_t>{0, 0, 1, 1, 1});
}

TEST_CASE("Distant sun casts an off-camera cutout, respects ownership and caches its light view", "[stage1][gpu][distant-sun]")
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx);
    constexpr UINT side = 128;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = d.Height = side;
    d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    d.SampleDesc.Count = d.ArraySize = d.MipLevels = 1;
    d.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> color, staging;
    ComPtr<ID3D11RenderTargetView> rtv;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &color)));
    REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(color.Get(), nullptr, &rtv)));
    d.BindFlags = 0;
    d.Usage = D3D11_USAGE_STAGING;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &staging)));
    ComPtr<ID3D11Texture2D> depth;
    ComPtr<ID3D11DepthStencilView> dsv;
    d.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.CPUAccessFlags = 0;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &depth)));
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(depth.Get(), nullptr, &dsv)));

    D3D11NaniteRenderer renderer;
    RendererConfig cfg;
    cfg.width = cfg.height = side;
    cfg.chunkCapacity = cfg.survivorCapacity = cfg.visibleTriangleCapacity = 4096;
    cfg.candidateCapacity = 32;
    cfg.geometryPoolMB = 1;
    std::string err;
    const bool initialized = renderer.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err);
    INFO(err);
    REQUIRE(initialized);
    // A horizontal receiver fills the view. A raised cutout, entirely to the
    // right of the camera frustum, projects onto the receiver along -X/-Z.
    auto board = [&](float h, bool cutout, bool finer = false) {
        SnanAsset asset;
        auto& m = asset.materials.emplace_back();
        m.flags = kMaterialFlagDoubleSided | (cutout ? kMaterialFlagAlphaTest : 0u);
        auto& g = asset.groups.emplace_back();
        g.error = std::numeric_limits<float>::max();
        g.clusterCount = 1;
        auto& c = asset.clusters.emplace_back();
        g.radius = c.radius = h * 1.5f;
        c.refinedGroup = -1;
        c.packedCone = 0x7f000000u;
        c.packedCounts = PackClusterCounts(4, 2);
        c.packedMeta = PackClusterMeta(0, 0, static_cast<std::uint8_t>(m.flags));
        c.aabbMin[0] = c.aabbMin[1] = -h;
        c.aabbMax[0] = c.aabbMax[1] = h;
        for (const auto p : {XMFLOAT2{-h, -h}, XMFLOAT2{h, -h}, XMFLOAT2{h, h}, XMFLOAT2{-h, h}}) {
            auto& v = asset.vertices.emplace_back();
            v.pos[0] = p.x;
            v.pos[1] = p.y;
            v.colorRgba8 = cutout && p.y < 0 ? 0x00ffffffu : 0xffffffffu;
        }
        asset.packedTriangles = {0x020100u, 0x030200u};
        if (finer) { // two pieces this one was made from, too far off to do without them
            auto detail = asset.groups[0];
            detail.error = 300;
            detail.clusterOffset = 1;
            detail.clusterCount = 2;
            asset.groups.push_back(detail);
            asset.clusters.insert(asset.clusters.end(), 2, asset.clusters[0]);
            asset.clusters[0].refinedGroup = 1;
            asset.clusters[1].parentGroup = asset.clusters[2].parentGroup = 1;
        }
        return renderer.AddAsset(std::move(asset));
    };
    XMFLOAT4X4 transform{};
    XMStoreFloat4x4(&transform, XMMatrixIdentity());
    renderer.AddInstance(board(512, false), transform, kInvalidCell);
    XMStoreFloat4x4(&transform, XMMatrixTranslation(800, 0, 800));
    const auto leaves = board(256, true);
    const auto blocker = renderer.AddInstance(leaves, transform, 7, {}, 1);
    for (UINT i = 0; i < 64; ++i)
        renderer.AddInstance(leaves, transform, 8);
    XMStoreFloat4x4(&transform, XMMatrixTranslation(-8000, 0, 0)); // shades nothing in view
    const auto cliff = board(256, false, true);
    for (UINT i = 0; i < 40; ++i)
        renderer.AddInstance(cliff, transform, i < 3 ? 5 : 6);
    const std::array<UINT, 1> enabled{1u}, disabled{0u};
    REQUIRE(renderer.CommitScene(&err, enabled));
    renderer.SetCellVisible(8, false);
    renderer.SetCellVisible(5, false);
    renderer.SetCellVisible(6, false);

    ExternalRenderParams p;
    p.viewport = {0, 0, float(side), float(side), 0, 1};
    p.rtWidth = p.rtHeight = side;
    p.mainRTV = rtv.Get();
    p.skyrimDSV = dsv.Get();
    p.cameraWorldPos = {0, 0, 2048};
    p.zFar = 8192;
    p.projY = 8;
    const auto view = XMMatrixLookToRH(XMLoadFloat3(&p.cameraWorldPos),
                                       XMVectorSet(0, 0, -1, 0), XMVectorSet(0, 1, 0, 0));
    XMStoreFloat4x4(&p.viewProj, view * XMMatrixPerspectiveFovRH(2 * std::atan(1.0f / p.projY), 1, p.zNear, p.zFar));
    p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = p.viewProj;
    p.enableHiZ = false;
    p.enableBackfaceCone = false;
    p.sunDir = {1, 0, 1};
    p.sunColor = {1, 0, 0};
    p.skyAmbient = p.groundAmbient = {0, 0.25f, 0};
    std::array<float, 2> edgeRed{};
    auto draw = [&]() {
        const float black[4]{};
        ctx->ClearRenderTargetView(rtv.Get(), black);
        ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        REQUIRE(renderer.RenderIntoExternalTargets(p));
        ctx->CopyResource(staging.Get(), color.Get());
        D3D11_MAPPED_SUBRESOURCE read{};
        REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &read)));
        auto sample = [&](UINT y) {
            return reinterpret_cast<const XMFLOAT4*>(static_cast<const char*>(read.pData) + y * read.RowPitch)[side/2];
        };
        const std::array result{sample(32), sample(96)};
        const auto* row = reinterpret_cast<const XMFLOAT4*>(static_cast<const char*>(read.pData) + 32 * read.RowPitch);
        edgeRed = {row[6].x, row[14].x};
        ctx->Unmap(staging.Get(), 0);
        CHECK(result[0].y == 0.25f);
        CHECK(result[1].y == 0.25f);
        CHECK(result[1].x > 0.65f);
        return result[0].x;
    };
    const float baseline = draw();
    REQUIRE(baseline > 0.65f);
    CHECK_FALSE(renderer.DistantSunReady());
    CHECK(renderer.ReadbackDistantSunChunks() == 0);
    p.distantSunShadows = true;
    REQUIRE(draw() < 0.02f);
    REQUIRE(renderer.DistantSunReady());
    CHECK(renderer.ReadbackDistantSunChunks() == 2);
    CHECK(renderer.DistantSunRefreshes() == 1);
    CHECK(draw() < 0.02f);
    CHECK(renderer.DistantSunRefreshes() == 1);
    renderer.SetCellVisible(7, false);
    CHECK(draw() == baseline);
    CHECK(renderer.ReadbackDistantSunChunks() == 1);
    CHECK(renderer.DistantSunRefreshes() == 2);
    renderer.SetCellVisible(7, true);
    REQUIRE(renderer.SetConditionVisibilityMask(disabled));
    CHECK(draw() == baseline);
    REQUIRE(renderer.SetConditionVisibilityMask(enabled));
    renderer.SetHiddenInstances(std::array{blocker});
    CHECK(draw() == baseline);
    renderer.SetHiddenInstances({});
    CHECK(draw() < 0.02f);
    // Saturating the caster queue must never shadow a random subset.
    renderer.SetCellVisible(8, true);
    CHECK(draw() == baseline);
    CHECK(renderer.ReadbackDistantSunChunks() == UINT32_MAX);
    renderer.SetCellVisible(8, false);
    CHECK(draw() < 0.02f);
    // Finer copies while there is room for them, the coarsest ones when there is not.
    renderer.SetCellVisible(5, true);
    CHECK(draw() < 0.02f);
    CHECK(renderer.ReadbackDistantSunChunks() == 2 + 3 * 2);
    renderer.SetCellVisible(6, true);
    CHECK(draw() < 0.02f);
    CHECK(renderer.ReadbackDistantSunChunks() == 2 + 40);
    renderer.SetCellVisible(5, false);
    renderer.SetCellVisible(6, false);
    CHECK(draw() < 0.02f);
    // A mask upload must redraw the caster set immediately, without resetting
    // the angular threshold. Each turn alone is below it, both together exceed it.
    const auto before = renderer.DistantSunRefreshes();
    p.sunDir.y = 0.0018f;
    renderer.SetCellVisible(7, false);
    CHECK(draw() > 0.65f);
    CHECK(renderer.ReadbackDistantSunChunks() == 1);
    CHECK(renderer.DistantSunRefreshes() == before + 1);
    renderer.SetCellVisible(7, true);
    CHECK(draw() < 0.02f);
    CHECK(renderer.DistantSunRefreshes() == before + 2);
    p.sunDir.y = 0.0036f;
    CHECK(draw() < 0.02f);
    CHECK(renderer.DistantSunRefreshes() == before + 3);
    CHECK(draw() < 0.02f);
    CHECK(renderer.DistantSunRefreshes() == before + 3);
    p.sunDir.y = 0;
    p.distantSunShadows = false;
    CHECK(draw() == baseline);
    // A horizontal grass patch at z=64 intersects the left shadow boundary.
    // The samples near x=-223 and -192 straddle the snapped shadow edge.
    // Applying the terrain-only 32-unit drop to the mesh shadow would put
    // both inside the shadow. Compare with each pixel's own unlit-map control.
    SgrsGrassCache grass;
    auto& mesh = grass.meshes.emplace_back();
    mesh.vertexCount = 4;
    mesh.indexCount = 6;
    mesh.boundingRadius = 100.f;
    grass.vertices = {{{-64,-64,0},0}, {{64,-64,0},0}, {{64,64,0},0}, {{-64,64,0},0}};
    grass.indices = {0,1,2, 0,2,3};
    grass.cells.push_back({-1,0,0,1});
    grass.instances.push_back({{-192,122,64}, PackGrassInstanceMeta(0, 0.f, 1.f, 1.f)});
    REQUIRE(renderer.UploadGrassCache(std::move(grass), std::array<UINT, 1>{0}, &err));
    renderer.SetDistantGrass(true, 12000.f);
    draw();
    const auto unshadowed = edgeRed;
    REQUIRE(renderer.ReadbackGrassStats().Visible() == 1);
    for (const auto red : unshadowed) {
        REQUIRE(red > 0.1f);
        REQUIRE(red < baseline - 0.05f); // sample really hit grass
    }
    p.distantSunShadows = true;
    draw();
    CHECK(edgeRed[0] > 0.55f * unshadowed[0]);
    CHECK(edgeRed[1] < 0.45f * unshadowed[1]);
    // A standalone house with no grid bit crosses x=0. Its caster and its
    // visible copy must both disappear, including with ground shadows on.
    p.enableGrass = false;
    renderer.SetDistantGrass(false, 12000.f);
    p.parentLod = p.groundShadows = true;
    renderer.SetCellVisible(CellGridIndex(-1, 0), false);
    const float clear[4]{};
    ctx->ClearRenderTargetView(rtv.Get(), clear);
    ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.f, 0);
    REQUIRE(renderer.RenderIntoExternalTargets(p));
    CHECK(renderer.ReadbackDistantSunChunks() == 1); // only the blocker in x=0 remains
    ctx->CopyResource(staging.Get(), color.Get());
    D3D11_MAPPED_SUBRESOURCE read{};
    REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &read)));
    const auto* row = reinterpret_cast<const XMFLOAT4*>(static_cast<const char*>(read.pData) + 32 * read.RowPitch);
    CHECK(row[side / 2].y == 0.f);
    ctx->Unmap(staging.Get(), 0);
    renderer.SetCellVisible(CellGridIndex(-1, 0), true);
    CHECK(draw() < 0.02f);
    CHECK(renderer.ReadbackDistantSunChunks() == 2);

    // Rebuild without the overflow stress instances. The coarse receiver
    // ignores the mask even when the same pixel was covered by PSNativeSun.
    renderer.ClearScene();
    XMStoreFloat4x4(&transform, XMMatrixTranslation(800, 0, 800));
    renderer.AddInstance(board(256, true), transform, CellGridIndex(0, 0));
    REQUIRE(renderer.CommitScene(&err));
    REQUIRE(renderer.SetTerrain({-512, -512, 5, 5, std::vector<std::uint16_t>(25, 32768)}, true));
    p.parentLod = false;
    p.terrainShadows = true;
    p.ambientMatrix = AmbientRows{{{0,0,0,0.25f}, {0,0,0,0.25f}, {0,0,0,0.25f}}};
    REQUIRE(renderer.RenderIntoExternalTargets(p));
    REQUIRE(renderer.ReadbackDistantSunChunks() == 1);
    ComPtr<ID3D11Texture2D> flat;
    ComPtr<ID3D11ShaderResourceView> flatSrv;
    d.Format = DXGI_FORMAT_R32_FLOAT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const std::vector<float> z(side * side, .5f);
    const D3D11_SUBRESOURCE_DATA init{z.data(), side * sizeof(float), 0};
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, &init, &flat)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(flat.Get(), nullptr, &flatSrv)));
    NativeSunView ground;
    ground.target = rtv.Get();
    ground.viewport = p.viewport;
    ground.depth = flatSrv.Get();
    ground.nativeRange = 2000.f;
    ground.eye = p.cameraWorldPos;
    XMStoreFloat4x4(&ground.viewProj, XMMatrixOrthographicRH(512, 512, 0, 4096));
    auto shade = [&](float initial) {
        const float src[]{initial, 1.f, 1.f, 1.f};
        ctx->ClearRenderTargetView(rtv.Get(), src);
        REQUIRE(renderer.ShadeNativeSun(ground));
        ctx->CopyResource(staging.Get(), color.Get());
        REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &read)));
        const auto pixel = reinterpret_cast<const XMFLOAT4*>(static_cast<const char*>(read.pData) + 32 * read.RowPitch)[side/2];
        ctx->Unmap(staging.Get(), 0);
        CHECK(pixel.y == 1.f);
        return pixel.x;
    };
    CHECK(shade(1.f) < .01f);
    ground.ground = true;
    const float coarse = shade(1.f);
    REQUIRE(coarse > .15f);
    REQUIRE(coarse < .35f);
    ground.MarkAttachedCell(0, 0, false);
    ground.MarkAttachedCell(1, 0, true);
    CHECK(shade(1.f) == coarse);
    ground.MarkAttachedCell(0, 0, true);
    CHECK(shade(coarse) == coarse); // the replacement already received the mask
    CHECK(shade(1.f) == 1.f);
    ground.ground = false;
    CHECK(shade(0.f) == 0.f); // MIN never relights native shade
    for (const auto& message : renderer.DrainDebugMessages()) FAIL_CHECK(message);
}

namespace
{
    // A wide floor seen from straight above, and boards at any height and angle over it, a hundred thousand units
    // from the world's origin like most of Skyrim. Gives the share of sunlight left at each pixel.
    struct SunScene
    {
        static constexpr float eyeX = 101234.0f, eyeY = -87654.0f, eyeZ = 9000.0f;
        ComPtr<ID3D11Device> dev;
        ComPtr<ID3D11DeviceContext> ctx;
        ComPtr<ID3D11Texture2D> color, staging, depth;
        ComPtr<ID3D11RenderTargetView> rtv;
        ComPtr<ID3D11DepthStencilView> dsv;
        D3D11NaniteRenderer renderer;
        ExternalRenderParams p;
        UINT width{}, height{};
        std::vector<float> open; // without the map

        static void Create(SunScene& s, UINT w, UINT h, float unitsPerPixel, UINT flags = D3D11_CREATE_DEVICE_DEBUG)
        {
            test::MakeDevice(s.dev, s.ctx, flags);
            s.width = w;
            s.height = h;
            D3D11_TEXTURE2D_DESC d{};
            d.Width = w;
            d.Height = h;
            d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
            d.SampleDesc.Count = d.ArraySize = d.MipLevels = 1;
            d.BindFlags = D3D11_BIND_RENDER_TARGET;
            REQUIRE(SUCCEEDED(s.dev->CreateTexture2D(&d, nullptr, &s.color)));
            REQUIRE(SUCCEEDED(s.dev->CreateRenderTargetView(s.color.Get(), nullptr, &s.rtv)));
            d.BindFlags = 0;
            d.Usage = D3D11_USAGE_STAGING;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            REQUIRE(SUCCEEDED(s.dev->CreateTexture2D(&d, nullptr, &s.staging)));
            d.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
            d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.CPUAccessFlags = 0;
            REQUIRE(SUCCEEDED(s.dev->CreateTexture2D(&d, nullptr, &s.depth)));
            REQUIRE(SUCCEEDED(s.dev->CreateDepthStencilView(s.depth.Get(), nullptr, &s.dsv)));
            RendererConfig cfg;
            cfg.width = w;
            cfg.height = h;
            cfg.chunkCapacity = cfg.survivorCapacity = cfg.visibleTriangleCapacity = 4096;
            cfg.candidateCapacity = 256;
            cfg.geometryPoolMB = 1;
            std::string err;
            const bool ok = s.renderer.InitializeExternal(s.dev.Get(), s.ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err);
            INFO(err);
            REQUIRE(ok);
            auto& p = s.p;
            p.viewport = {0, 0, float(w), float(h), 0, 1};
            p.rtWidth = w;
            p.rtHeight = h;
            p.mainRTV = s.rtv.Get();
            p.skyrimDSV = s.dsv.Get();
            p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {eyeX, eyeY, eyeZ};
            p.zFar = 40000;
            p.projY = 2 * eyeZ / (unitsPerPixel * h);
            const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 0, -1, 0), XMVectorSet(0, 1, 0, 0));
            XMStoreFloat4x4(&p.viewProj, view * XMMatrixPerspectiveFovRH(2 * std::atan(1.0f / p.projY), float(w) / h, p.zNear, p.zFar));
            p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = p.viewProj;
            p.enableHiZ = p.enableBackfaceCone = false;
            p.sunColor = {1, 0, 0};
            p.skyAmbient = p.groundAmbient = {0, 0.25f, 0};
        }

        void Board(float half, XMMATRIX rotation, float x, float y, float z, std::uint32_t cell = kInvalidCell)
        {
            SnanAsset asset;
            auto& m = asset.materials.emplace_back();
            m.flags = kMaterialFlagDoubleSided;
            auto& g = asset.groups.emplace_back();
            g.error = std::numeric_limits<float>::max();
            g.clusterCount = 1;
            auto& c = asset.clusters.emplace_back();
            g.radius = c.radius = half * 1.5f;
            c.refinedGroup = -1;
            c.packedCone = 0x7f000000u;
            c.packedCounts = PackClusterCounts(4, 2);
            c.packedMeta = PackClusterMeta(0, 0, static_cast<std::uint8_t>(m.flags));
            c.aabbMin[0] = c.aabbMin[1] = -half;
            c.aabbMax[0] = c.aabbMax[1] = half;
            for (const auto q : {XMFLOAT2{-half, -half}, XMFLOAT2{half, -half}, XMFLOAT2{half, half}, XMFLOAT2{-half, half}}) {
                auto& v = asset.vertices.emplace_back();
                v.pos[0] = q.x;
                v.pos[1] = q.y;
                v.colorRgba8 = 0xffffffffu;
            }
            asset.packedTriangles = {0x020100u, 0x030200u};
            XMFLOAT4X4 world{};
            XMStoreFloat4x4(&world, rotation * XMMatrixTranslation(eyeX + x, eyeY + y, z));
            renderer.AddInstance(renderer.AddAsset(std::move(asset)), world, cell);
        }

        // Azimuth of the light and its height, in degrees.
        void Sun(double azimuth, double elevation)
        {
            const double a = azimuth * XM_PI / 180, e = elevation * XM_PI / 180;
            p.sunDir = {float(std::cos(a) * std::cos(e)), float(std::sin(a) * std::cos(e)), float(std::sin(e))};
        }

        std::vector<float> Red()
        {
            const float black[4]{};
            ctx->ClearRenderTargetView(rtv.Get(), black);
            ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
            REQUIRE(renderer.RenderIntoExternalTargets(p));
            ctx->CopyResource(staging.Get(), color.Get());
            D3D11_MAPPED_SUBRESOURCE read{};
            REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &read)));
            std::vector<float> out(std::size_t(width) * height);
            for (UINT y = 0; y < height; ++y) {
                const auto* row = reinterpret_cast<const XMFLOAT4*>(static_cast<const char*>(read.pData) + y * read.RowPitch);
                for (UINT x = 0; x < width; ++x) out[std::size_t(y) * width + x] = row[x].x;
            }
            ctx->Unmap(staging.Get(), 0);
            return out;
        }

        std::vector<float> Light()
        {
            p.distantSunShadows = false;
            open = Red();
            p.distantSunShadows = true;
            return Shadowed();
        }
        std::vector<float> Shadowed()
        {
            auto out = Red();
            for (std::size_t i = 0; i < out.size(); ++i) out[i] = open[i] > 0.01f ? out[i] / open[i] : 1.0f;
            return out;
        }
    };

    float LargestStep(const std::vector<float>& a, const std::vector<float>& b)
    {
        float most = 0;
        for (std::size_t i = 0; i < a.size(); ++i) most = std::max(most, std::abs(a[i] - b[i]));
        return most;
    }
}

TEST_CASE("Distant sun texels stay in place around the camera while the light turns", "[stage1][cpu][distant-sun]")
{
    const XMFLOAT3 eye{101234.0f, -87654.0f, 5000.0f};
    const auto sun = [](int step) {
        const float a = 0.3f + step * 0.0021f, e = 0.25f + step * 0.0007f;
        return XMFLOAT3{std::cos(a) * std::cos(e), std::sin(a) * std::cos(e), std::sin(e)};
    };
    const auto dot = [](const XMFLOAT4& a, const XMFLOAT4& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    const auto at = [](const XMFLOAT4& row, const XMFLOAT3& p) { return row.x * p.x + row.y * p.y + row.z * p.z + row.w; };
    DistantSun::Projection map{}, next{};
    REQUIRE(DistantSun::Project(map, eye, sun(0), nullptr));
    for (int i = 1; i < 400; ++i) {
        CAPTURE(i);
        REQUIRE(DistantSun::Project(next, eye, sun(i), &map));
        REQUIRE(next.scale.y == 1.0f - map.scale.y); // each turn draws into the other map
        for (const auto row : {&DistantSun::Projection::x, &DistantSun::Projection::y}) {
            const float texels = (at(next.*row, eye) - at(map.*row, eye)) * DistantSun::resolution * 0.5f;
            REQUIRE(std::abs(texels - std::round(texels)) < 0.02f);
            REQUIRE(std::abs(std::sqrt(dot(next.*row, next.*row)) * DistantSun::halfWidth - 1.0f) < 1e-5f);
            REQUIRE(std::abs(dot(next.*row, next.z)) * DistantSun::halfWidth * DistantSun::halfDepth * 2.0f < 1e-5f);
        }
        REQUIRE(std::abs(dot(next.x, next.y)) * DistantSun::halfWidth * DistantSun::halfWidth < 1e-5f);
        // The camera never leaves the middle of the map.
        REQUIRE(std::max(std::abs(at(next.x, eye)), std::abs(at(next.y, eye))) < 0.063f);
        map = next;
    }
}

TEST_CASE("Distant sun culls the same Y-edge casters on both shadow slices", "[stage1][gpu][distant-sun]")
{
    SunScene s;
    SunScene::Create(s, 64, 64, 8.f);
    s.p.distantSunShadows = true;
    s.p.sunDir = {0, 0, 1};
    DistantSun::Projection map{};
    REQUIRE(DistantSun::Project(map, s.p.cameraWorldPos, s.p.sunDir, nullptr));
    // Locate the snapped +Y edge in Board's camera-relative coordinates.
    const float edge = (1.f - map.y.w) / map.y.y - SunScene::eyeY;
    s.Board(256, XMMatrixIdentity(), 0, edge + 128, 0, 7);
    s.Board(256, XMMatrixIdentity(), 0, edge + 4096, 0, 8);
    std::string err;
    REQUIRE(s.renderer.CommitScene(&err));
    for (unsigned slice : {0u, 1u}) {
        CAPTURE(slice);
        // A turn about Y switches maps without moving the Y edge.
        s.p.sunDir.x = slice ? 0.01f : 0.f;
        for (const bool overlap : {true, false}) {
            CAPTURE(overlap);
            s.renderer.SetCellVisible(7, overlap);
            s.renderer.SetCellVisible(8, !overlap);
            s.Red();
            REQUIRE(s.renderer.DistantSunReady());
            REQUIRE(s.renderer.SunMap().projection.scale.y == float(slice));
            CHECK(s.renderer.ReadbackDistantSunChunks() == (overlap ? 1u : 0u));
        }
    }
}

TEST_CASE("Distant sun goes from one map to the next without a jump", "[stage1][gpu][distant-sun]")
{
    SunScene s;
    SunScene::Create(s, 256, 256, 8.0f);
    std::string err;
    s.Board(12000, XMMatrixIdentity(), 0, 0, 0);
    // High up and far to the side, so a small turn moves its shadow by more than a texel. Only that is in view.
    constexpr float height = 6000.0f, away = height * 1.7320508f;
    s.Board(500, XMMatrixRotationZ(0.21f), away * std::cos(0.35f), away * std::sin(0.35f), height, 7);
    REQUIRE(s.renderer.CommitScene(&err));
    const double azimuth = 0.35 * 180 / XM_PI;
    auto refreshes = [&] { return s.renderer.DistantSunRefreshes(); };
    auto frame = [&](double seconds) {
        s.p.mainFrameSeconds += seconds;
        ++s.p.mainFrameNumber;
        return s.Shadowed();
    };
    s.p.mainFrameSeconds = 5000;
    s.Sun(azimuth, 30);
    const auto before = s.Light();
    REQUIRE(*std::min_element(before.begin(), before.end()) < 0.01f);
    REQUIRE(refreshes() == 1);

    // The first frame of a turn still shows the map before it, then every frame a little of the new one.
    s.Sun(azimuth + 0.15, 30);
    auto last = frame(1.0 / 60);
    CHECK(refreshes() == 2);
    CHECK(LargestStep(before, last) < 0.005f);
    float most = 0;
    for (int i = 0; i < 90; ++i) {
        if (i == 40) s.Sun(azimuth + 0.3, 30); // the next turn waits for this one
        const auto next = frame(1.0 / 60);
        most = std::max(most, LargestStep(last, next));
        last = next;
        if (i == 60) CHECK(refreshes() == 2);
    }
    CHECK(refreshes() == 3);
    CHECK(most < 0.02f);
    last = frame(DistantSun::fadeSeconds);
    CHECK(LargestStep(before, last) > 0.3f); // what a turn showed at once before
    CHECK(frame(1) == last);

    // A jump in time applies at once.
    s.Sun(azimuth + 3, 30);
    last = frame(1.0 / 60);
    CHECK(refreshes() == 4);
    CHECK(LargestStep(before, last) > 0.9f);
    CHECK(frame(0.5) == last);
    CHECK(refreshes() == 4);

    // The map before the turn must not bring back a caster that has left since.
    s.Sun(azimuth + 3.15, 30);
    frame(1.0 / 60);
    frame(0.5);
    CHECK(refreshes() == 5);
    s.renderer.SetCellVisible(7, false);
    for (int i = 0; i < 2; ++i) {
        const auto light = frame(1.0 / 60);
        CHECK(*std::min_element(light.begin(), light.end()) > 0.99f);
    }
    for (const auto& message : s.renderer.DrainDebugMessages()) FAIL_CHECK(message);
}

TEST_CASE("Distant sun softens edges without shading the lit side of a plane", "[stage1][gpu][distant-sun]")
{
    SunScene s;
    SunScene::Create(s, 256, 256, 8.0f);
    std::string err;
    s.Board(12000, XMMatrixIdentity(), 0, 0, 0);
    s.Board(500, XMMatrixRotationZ(0.21f), 5000, 0, 5000, 7);
    REQUIRE(s.renderer.CommitScene(&err));
    s.Sun(0, 45);
    const auto light = s.Light();
    // Crossing an edge takes more than two texels, and never all of it between two neighbours 8 units apart.
    float sharpest = 0;
    std::size_t partial = 0, dark = 0;
    for (UINT y = 0; y + 1 < s.height; ++y)
        for (UINT x = 0; x < s.width; ++x) {
            const std::size_t i = std::size_t(y) * s.width + x;
            sharpest = std::max(sharpest, std::abs(light[i] - light[i + s.width]));
            partial += light[i] > 0.02f && light[i] < 0.98f;
            dark += light[i] <= 0.02f;
        }
    CHECK(sharpest < 0.2f);
    CHECK(partial > 4 * 1000 / 8 * 6); // the outline, at least six pixels wide
    CHECK(dark > 8000);
    s.renderer.SetCellVisible(7, false);
    for (const double elevation : {80.0, 45.0, 25.0, 15.0}) {
        CAPTURE(elevation);
        s.Sun(33, elevation);
        const auto open = s.Light();
        CHECK(*std::min_element(open.begin(), open.end()) > 0.95f);
    }
    for (const auto& message : s.renderer.DrainDebugMessages()) FAIL_CHECK(message);
}

// Prints numbers for a comparison of two builds. Three parts, a few seconds each.
TEST_CASE("Distant sun quality: edges, turns and self-shadowing", "[.][sun-quality]")
{
    SunScene s;
    constexpr UINT side = 512;
    constexpr float unit = 8.0f;
    SunScene::Create(s, side, side, unit, 0);
    std::string err;
    // One board, out of view, with the middle of its shadow at (x, y) for this light.
    auto stage = [&](double azimuth, double elevation, float height, float angle, float x = 0, float y = 0) {
        s.renderer.ClearScene();
        s.Board(12000, XMMatrixIdentity(), 0, 0, 0);
        const double a = azimuth * XM_PI / 180, away = height / std::tan(elevation * XM_PI / 180);
        s.Board(700, XMMatrixRotationZ(angle), x + float(std::cos(a) * away), y + float(std::sin(a) * away), height);
        REQUIRE(s.renderer.CommitScene(&err));
    };

    // Still light. How far the half-lit line strays from the straight edge, and how even the edge is along itself.
    for (const double elevation : {50.0, 30.0, 14.0}) {
        const float height = float(3200 * std::tan(elevation * XM_PI / 180));
        double sum = 0, worst = 0, contrast = 0;
        std::size_t n = 0;
        for (int phase = 0; phase < 8; ++phase) {
            const double azimuth = 8 + phase * 2.7;
            const float angle = 0.12f + 0.09f * phase, x0 = phase * 3.3f, y0 = phase * -5.1f;
            stage(azimuth, elevation, height, angle, x0, y0);
            s.Sun(azimuth, elevation);
            const auto light = s.Light();
            const double c = std::cos(angle), q = std::sin(angle);
            const auto at = [&](double u, double v) { // along and across the board
                const double wx = u * c - v * q + x0, wy = u * q + v * c + y0;
                const double fx = wx / unit + side / 2.0 - 0.5, fy = side / 2.0 - 0.5 - wy / unit;
                const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                const double tx = fx - ix, ty = fy - iy;
                const auto v0 = [&](int px, int py) { return double(light[std::size_t(py) * side + px]); };
                return std::lerp(std::lerp(v0(ix, iy), v0(ix + 1, iy), tx), std::lerp(v0(ix, iy + 1), v0(ix + 1, iy + 1), tx), ty);
            };
            for (const double sign : {1.0, -1.0})
                for (double u = -560; u <= 560; u += 4) {
                    double last = at(u, sign * 500);
                    for (double v = 502; v <= 900; v += 2) {
                        const double l = at(u, sign * v);
                        if (v < 880) contrast = std::max(contrast, std::abs(at(u, sign * (v + unit)) - l));
                        if ((last < 0.5) != (l < 0.5)) {
                            const double off = v - 2 + 2 * (0.5 - last) / (l - last) - 700;
                            sum += off * off;
                            worst = std::max(worst, std::abs(off));
                            ++n;
                            break;
                        }
                        last = l;
                    }
                }
        }
        std::printf("edge elevation=%g rms=%.2f worst=%.2f units, largest change over %g units=%.3f, n=%zu\n", elevation,
                    n ? std::sqrt(sum / double(n)) : -1.0, worst, unit, contrast, n);
    }

    // Moving light at the usual timescale of 20: the sun turns 0.0833 degrees a second. Sixty frames a second.
    for (const double elevation : {45.0, 15.0}) {
        const float height = float(5000 * std::tan(elevation * XM_PI / 180)); // sunlight travels 5000 / cos from it
        stage(20.2, elevation, height, 0.3f);
        s.renderer.InvalidateExternalHistory();
        std::vector<double> steps;
        std::vector<float> last;
        float pixel = 0;
        double total = 0;
        std::uint64_t before = 0;
        constexpr int count = 360;
        for (int frame = 0; frame < count; ++frame) {
            s.p.mainFrameSeconds = 1000 + (elevation > 20 ? 0 : 100) + frame / 60.0;
            ++s.p.mainFrameNumber;
            s.Sun(20 + frame / 60.0 * 0.0833 / std::cos(elevation * XM_PI / 180), elevation);
            auto light = frame ? s.Shadowed() : s.Light();
            if (frame) {
                double sum = 0;
                for (std::size_t i = 0; i < light.size(); ++i) {
                    const float step = std::abs(light[i] - last[i]);
                    if (step < 1e-4f) continue;
                    sum += step;
                    pixel = std::max(pixel, step);
                }
                steps.push_back(sum);
                total += sum;
            } else {
                before = s.renderer.DistantSunRefreshes();
            }
            last = std::move(light);
        }
        const double most = *std::max_element(steps.begin(), steps.end()), mean = total / double(steps.size());
        const auto still = std::count_if(steps.begin(), steps.end(), [&](double v) { return v < mean * 0.05; });
        std::printf("turn elevation=%g redraws=%llu worst_frame=%.1f mean_frame=%.2f ratio=%.1f worst_pixel=%.3f still_frames=%lld/%zu total=%.0f\n",
                    elevation, static_cast<unsigned long long>(s.renderer.DistantSunRefreshes() - before), most, mean, most / mean, pixel,
                    static_cast<long long>(still), steps.size(), total);
    }

    // One plane tilted against the light shades itself only by mistake.
    s.renderer.ClearScene();
    s.Board(3000, XMMatrixIdentity(), 0, 0, 0);
    REQUIRE(s.renderer.CommitScene(&err));
    s.p.mainFrameSeconds = 0;
    for (const double elevation : {75.0, 45.0, 30.0, 20.0, 14.0, 10.0}) {
        s.renderer.InvalidateExternalHistory();
        double sum = 0;
        float least = 1;
        std::size_t n = 0;
        for (int phase = 0; phase < 6; ++phase) {
            s.Sun(phase * 13.0, elevation);
            for (const float v : s.Light()) sum += v, least = std::min(least, v), ++n;
        }
        std::printf("acne incidence=%g mean_light=%.4f least=%.3f\n", 90 - elevation, sum / double(n), least);
    }

    // The gap between the foot of a wall that faces the light and its shadow.
    s.renderer.ClearScene();
    s.Board(12000, XMMatrixIdentity(), 0, 0, 0);
    s.Board(600, XMMatrixRotationY(XM_PIDIV2), 0, 0, 500);
    REQUIRE(s.renderer.CommitScene(&err));
    for (const double elevation : {60.0, 45.0, 20.0}) {
        s.renderer.InvalidateExternalHistory();
        s.Sun(0, elevation);
        const auto light = s.Light();
        float gap = -1;
        for (UINT x = side / 2 - 1; x > 0 && gap < 0; --x)
            if (light[std::size_t(side / 2) * side + x] < 0.5f) gap = (side / 2 - 0.5f - x) * unit;
        std::printf("contact elevation=%g half_shaded_after=%.0f units foot_light=%.2f\n", elevation, gap,
                    light[std::size_t(side / 2) * side + side / 2 - 3]);
    }
}

TEST_CASE("Distant sun cost", "[.][sun-cost]")
{
    SunScene s;
    const UINT w = GENERATE(5120u, 2560u), h = 1440;
    SunScene::Create(s, w, h, 6.0f, 0);
    std::string err;
    s.Board(20000, XMMatrixIdentity(), 0, 0, 0);
    for (int i = 0; i < 40; ++i)
        s.Board(500, XMMatrixRotationZ(i * 0.3f), (i % 10 - 4.5f) * 2600, (i / 10 - 1.5f) * 2000, 900.0f + i * 40);
    REQUIRE(s.renderer.CommitScene(&err));
    const D3D11_QUERY_DESC stampDesc{D3D11_QUERY_TIMESTAMP, 0}, disjointDesc{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
    ComPtr<ID3D11Query> begin, end, disjoint;
    REQUIRE(SUCCEEDED(s.dev->CreateQuery(&stampDesc, &begin)));
    REQUIRE(SUCCEEDED(s.dev->CreateQuery(&stampDesc, &end)));
    REQUIRE(SUCCEEDED(s.dev->CreateQuery(&disjointDesc, &disjoint)));
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w;
    d.Height = h;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = d.ArraySize = d.MipLevels = 1;
    d.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> mask, flat;
    ComPtr<ID3D11RenderTargetView> maskRtv;
    ComPtr<ID3D11ShaderResourceView> flatSrv;
    REQUIRE(SUCCEEDED(s.dev->CreateTexture2D(&d, nullptr, &mask)));
    REQUIRE(SUCCEEDED(s.dev->CreateRenderTargetView(mask.Get(), nullptr, &maskRtv)));
    d.Format = DXGI_FORMAT_R32_FLOAT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const auto& vp = s.p.viewProj;
    const float w0 = SunScene::eyeZ, z0 = (-SunScene::eyeZ * vp._33 + vp._43) / w0; // the floor
    const std::vector<float> z(std::size_t(w) * h, z0);
    const D3D11_SUBRESOURCE_DATA init{z.data(), w * sizeof(float), 0};
    REQUIRE(SUCCEEDED(s.dev->CreateTexture2D(&d, &init, &flat)));
    REQUIRE(SUCCEEDED(s.dev->CreateShaderResourceView(flat.Get(), nullptr, &flatSrv)));
    auto time = [&](auto&& work) {
        std::vector<double> ms;
        for (int i = 0; i < 120; ++i) {
            s.ctx->Begin(disjoint.Get());
            s.ctx->End(begin.Get());
            work(i);
            s.ctx->End(end.Get());
            s.ctx->End(disjoint.Get());
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            UINT64 a{}, b{};
            while (s.ctx->GetData(disjoint.Get(), &dj, sizeof(dj), 0) != S_OK) {}
            while (s.ctx->GetData(begin.Get(), &a, sizeof(a), 0) != S_OK) {}
            while (s.ctx->GetData(end.Get(), &b, sizeof(b), 0) != S_OK) {}
            if (!dj.Disjoint && i > 20) ms.push_back(double(b - a) / double(dj.Frequency) * 1000);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    double clock = 5000;
    auto view = [&](int) {
        const float black[4]{};
        s.ctx->ClearRenderTargetView(s.rtv.Get(), black);
        s.ctx->ClearDepthStencilView(s.dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ++s.p.mainFrameNumber;
        s.p.mainFrameSeconds = clock;
        REQUIRE(s.renderer.RenderIntoExternalTargets(s.p));
    };
    NativeSunView sun;
    sun.target = maskRtv.Get();
    sun.depth = flatSrv.Get();
    sun.viewport = s.p.viewport;
    sun.viewProj = vp;
    sun.eye = s.p.cameraWorldPos;
    sun.nativeRange = 8000.f;
    auto native = [&](int) { REQUIRE(s.renderer.ShadeNativeSun(sun)); };
    // The floor casts into the map like a cliff does. The ground of the game does not, so once more without it.
    for (const bool floor : {true, false}) {
        if (!floor) {
            s.renderer.ClearScene();
            for (int i = 0; i < 40; ++i)
                s.Board(500, XMMatrixRotationZ(i * 0.3f), (i % 10 - 4.5f) * 2600, (i / 10 - 1.5f) * 2000, 900.0f + i * 40);
            REQUIRE(s.renderer.CommitScene(&err));
        }
        for (int repeat = 0; repeat < 2; ++repeat) {
            s.Sun(25 + 0.3 * repeat, 40);
            s.p.distantSunShadows = s.p.groundShadows = false;
            const double off = time(view);
            s.p.distantSunShadows = s.p.groundShadows = true;
            clock += 100;
            const double still = time(view), nativeStill = time(native);
            const auto before = s.renderer.DistantSunRefreshes();
            s.Sun(25.15 + 0.3 * repeat, 40);
            view(0); // a turn. The clock then stands halfway through the fade.
            REQUIRE(s.renderer.DistantSunRefreshes() == before + 1);
            clock += 0.6;
            const double turning = time(view), nativeTurning = time(native);
            std::printf("cost width=%u floor_casts=%d surfaces: off=%.3f still=+%.3f turning=+%.3f ms, native mask: still=%.3f turning=%.3f ms\n",
                        w, floor, off, still - off, turning - off, nativeStill, nativeTurning);
        }
        // Redrawing the map itself.
        s.p.mainFrameSeconds = 0;
        const double still = time(view);
        const double redraw = time([&](int i) { s.Sun(40 + i % 2 * 5, 40); view(i); });
        std::printf("cost width=%u floor_casts=%d redraw of the map with %d casters=+%.3f ms\n", w, floor, floor ? 41 : 40, redraw - still);
    }
}

TEST_CASE("DistantSun M1 Cluster-DAG LOD cut matches default-OFF shadows and respects streaming residency",
    "[stage1][gpu][distant-sun]")
{
    for (const std::uint32_t poolMB : { 0u, 8u }) {
        CAPTURE(poolMB);
        SunScene s;
        SunScene::Create(s, 128, 128, 16.0f);
        s.renderer.SetGeometryStreamingMB(poolMB, 8u);
        std::string err;

        // Ground receiver board
        s.Board(12000.0f, XMMatrixIdentity(), 0.0f, 0.0f, 0.0f);

        // Multi-level Cluster-DAG high-poly opaque sphere caster built via BuildSnanAsset.
        RawSubmeshInput sub;
        sub.name = "sun_dag_sphere";
        constexpr int segU = 32, segV = 20;
        constexpr float kPi = 3.14159265358979323846f;
        for (int v = 0; v <= segV; ++v) {
            const float phi = kPi * static_cast<float>(v) / static_cast<float>(segV);
            for (int u = 0; u <= segU; ++u) {
                const float theta = 2.0f * kPi * static_cast<float>(u) / static_cast<float>(segU);
                RawVertex rv{};
                const float nx = std::sin(phi) * std::cos(theta);
                const float ny = std::sin(phi) * std::sin(theta);
                const float nz = std::cos(phi);
                rv.position = { nx * 420.0f, ny * 420.0f, nz * 420.0f };
                rv.normal = { nx, ny, nz };
                rv.tangent = { -std::sin(theta), std::cos(theta), 0.0f };
                rv.uv = { static_cast<float>(u) / segU, static_cast<float>(v) / segV };
                sub.vertices.push_back(rv);
            }
        }
        const int stride = segU + 1;
        for (int v = 0; v < segV; ++v) {
            for (int u = 0; u < segU; ++u) {
                const std::uint32_t a = static_cast<std::uint32_t>(v * stride + u);
                const std::uint32_t b = a + 1u;
                const std::uint32_t c = a + static_cast<std::uint32_t>(stride);
                const std::uint32_t d = c + 1u;
                if (v > 0) { sub.indices.push_back(a); sub.indices.push_back(b); sub.indices.push_back(d); }
                if (v + 1 < segV) { sub.indices.push_back(a); sub.indices.push_back(d); sub.indices.push_back(c); }
            }
        }
        SnanAsset sphereAsset;
        DagBuildConfig cfg{};
        REQUIRE(BuildSnanAsset({ sub }, cfg, sphereAsset, &err));
        REQUIRE(sphereAsset.groups.size() >= 2u);
        const auto sphereId = s.renderer.AddAsset(sphereAsset);
        XMFLOAT4X4 world{};
        XMStoreFloat4x4(&world, XMMatrixTranslation(SunScene::eyeX + 1200.0f, SunScene::eyeY, 1200.0f));
        s.renderer.AddInstance(sphereId, world, 7u);

        // Additional opaque board caster + distant angle
        s.Board(350.0f, XMMatrixRotationZ(0.3f), -800.0f, 600.0f, 1100.0f, 7u);
        REQUIRE(s.renderer.CommitScene(&err));

        s.Sun(0.0, 45.0);
        if (poolMB > 0u) {
            // Settle main-camera streaming LOD before comparing baseline vs M1 shadow parity.
            s.p.distantSunShadows = false;
            for (int w = 0; w < 4; ++w) {
                (void)s.Red();
                s.renderer.FlushStreamingSync();
            }
        }
        // Baseline default-OFF DistantSun
        s.p.naniteShadowLod = false;
        s.p.naniteShadowErrorTexels = 1.0f;
        const auto baseLight = s.Light();
        const auto baseChunks = s.renderer.ReadbackDistantSunChunks();
        REQUIRE(baseChunks > 0u);
        REQUIRE(baseChunks != UINT32_MAX);
        const float minBase = *std::min_element(baseLight.begin(), baseLight.end());
        REQUIRE(minBase < 0.05f); // shadows actually cast onto ground

        // Candidate M1 Cluster-DAG DistantSun (reuse open from Light() so map isn't destroyed by distantSunShadows=false)
        s.p.naniteShadowLod = true;
        s.p.naniteShadowErrorTexels = 1.0f;
        const auto refBefore = s.renderer.DistantSunRefreshes();
        const auto dagLight = s.Shadowed();
        CHECK(s.renderer.DistantSunRefreshes() == refBefore + 1u);
        const auto dagSurvivors = s.renderer.ReadbackDistantSunChunks();
        CHECK(dagSurvivors > 0u);
        CHECK(dagSurvivors != UINT32_MAX);
        const auto timings = s.renderer.ReadbackDistantSunTimings(true);
        CHECK(timings.valid);
        CHECK(timings.draws == 3u);

        // Tight parity against default-OFF baseline (0 holes, 0 light leaks).
        CHECK(LargestStep(baseLight, dagLight) < 0.02f);
        std::size_t darkBase = 0, darkDag = 0;
        for (float v : baseLight) if (v < 0.5f) ++darkBase;
        for (float v : dagLight) if (v < 0.5f) ++darkDag;
        CHECK(darkBase > 500u);
        CHECK(std::abs(static_cast<int>(darkBase) - static_cast<int>(darkDag)) < static_cast<int>(darkBase / 20u + 16));

        for (const auto& message : s.renderer.DrainDebugMessages()) FAIL_CHECK(message);
    }
}

TEST_CASE("DistantSun M1 regressions: cutout parity, M3 coarse root fallback on overflow, M5 cap & M6 kept-only stability",
    "[stage1][gpu][distant-sun]")
{
    // Helper: multi-level high-poly bumpy sphere large enough that BuildSnanAsset creates genuine kept non-root
    // groups (error > DistantSun::keptError = 100u), so M3 overflow and M5/M6 errorTexels scaling are genuinely tested!
    auto makeLargeBumpySphereAsset = [&](float baseRadius, float bumpAmp, bool alphaTest) {
        RawSubmeshInput sub;
        sub.name = "sun_m1_reg_large_sphere";
        sub.material.flags = alphaTest ? (kMaterialFlagAlphaTest | kMaterialFlagDoubleSided) : 0u;
        sub.material.alphaThreshold = 0.5f;
        constexpr int segU = 40, segV = 28;
        constexpr float kPi = 3.14159265358979323846f;
        for (int v = 0; v <= segV; ++v) {
            const float phi = kPi * static_cast<float>(v) / static_cast<float>(segV);
            for (int u = 0; u <= segU; ++u) {
                const float theta = 2.0f * kPi * static_cast<float>(u) / static_cast<float>(segU);
                RawVertex rv{};
                const float nx = std::sin(phi) * std::cos(theta);
                const float ny = std::sin(phi) * std::sin(theta);
                const float nz = std::cos(phi);
                const float bump = bumpAmp * std::sin(theta * 7.0f) * std::cos(phi * 5.0f);
                const float r = baseRadius + bump;
                rv.position = { nx * r, ny * r, nz * r };
                rv.normal = { nx, ny, nz };
                rv.tangent = { -std::sin(theta), std::cos(theta), 0.0f };
                rv.uv = { static_cast<float>(u) / segU, static_cast<float>(v) / segV };
                sub.vertices.push_back(rv);
            }
        }
        const int stride = segU + 1;
        for (int v = 0; v < segV; ++v) {
            for (int u = 0; u < segU; ++u) {
                const std::uint32_t a = static_cast<std::uint32_t>(v * stride + u);
                const std::uint32_t b = a + 1u;
                const std::uint32_t c = a + static_cast<std::uint32_t>(stride);
                const std::uint32_t d = c + 1u;
                if (v > 0) { sub.indices.push_back(a); sub.indices.push_back(b); sub.indices.push_back(d); }
                if (v + 1 < segV) { sub.indices.push_back(a); sub.indices.push_back(d); sub.indices.push_back(c); }
            }
        }
        SnanAsset asset;
        std::string err;
        DagBuildConfig cfg{};
        REQUIRE(BuildSnanAsset({ sub }, cfg, asset, &err));
        const auto kept = DistantSun::KeptGroups(asset);
        std::vector<std::uint8_t> isRoot(asset.groups.size(), 1u);
        for (const auto& c : asset.clusters)
            if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < isRoot.size())
                isRoot[static_cast<std::size_t>(c.refinedGroup)] = 0u;
        std::size_t keptNonRoot = 0u;
        for (std::size_t gi = 0; gi < asset.groups.size(); ++gi)
            if (kept[gi] && !isRoot[gi]) ++keptNonRoot;
        REQUIRE(keptNonRoot >= 2u);
        return asset;
    };

    const SnanAsset largeKeptAsset = makeLargeBumpySphereAsset(2400.0f, 320.0f, false);

    // ---- 1. Alpha-tested cutout parity & M5/M6 kept-only + errorTexels shift verification ----
    {
        SunScene s;
        SunScene::Create(s, 128, 128, 16.0f);
        s.renderer.SetGeometryStreamingMB(1u, 4u);

        // 2-slice 64x64 diffuse atlas: slice 0 opaque white, slice 1 crisp 2x2 alpha checkerboard.
        std::vector<std::uint32_t> s0(64u * 64u, 0xFFFFFFFFu), s1(64u * 64u, 0x00FFFFFFu);
        for (UINT y = 0; y < 64u; ++y)
            for (UINT x = 0; x < 64u; ++x)
                s1[y * 64u + x] = ((x < 32u) == (y < 32u)) ? 0xFFFFFFFFu : 0x00FFFFFFu;
        D3D11_TEXTURE2D_DESC td{};
        td.Width = td.Height = 64u;
        td.MipLevels = 1u;
        td.ArraySize = 2u;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1u;
        td.Usage = D3D11_USAGE_IMMUTABLE;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        const D3D11_SUBRESOURCE_DATA init[2] = { { s0.data(), 64u * 4u, 0u }, { s1.data(), 64u * 4u, 0u } };
        ComPtr<ID3D11Texture2D> atlasTex;
        ComPtr<ID3D11ShaderResourceView> atlasSrv;
        REQUIRE(SUCCEEDED(s.dev->CreateTexture2D(&td, init, atlasTex.GetAddressOf())));
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = td.Format;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        sd.Texture2DArray.MipLevels = 1u;
        sd.Texture2DArray.ArraySize = 2u;
        REQUIRE(SUCCEEDED(s.dev->CreateShaderResourceView(atlasTex.Get(), &sd, atlasSrv.GetAddressOf())));
        s.renderer.SetDiffuseAtlas(atlasSrv.Get());

        // Receiver ground
        s.Board(12000.0f, XMMatrixIdentity(), 0.0f, 0.0f, 0.0f);

        // Large alpha-tested checkerboard quad caster over the ground
        {
            SnanAsset q;
            auto& m = q.materials.emplace_back();
            m.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided;
            m.alphaThreshold = 0.5f;
            auto& g = q.groups.emplace_back();
            g.error = std::numeric_limits<float>::max();
            g.clusterCount = 1u;
            auto& c = q.clusters.emplace_back();
            g.radius = c.radius = 900.0f;
            c.refinedGroup = -1;
            c.packedCone = 0x7f000000u;
            c.packedCounts = PackClusterCounts(4u, 2u);
            c.packedMeta = PackClusterMeta(0u, 0u, static_cast<std::uint8_t>(m.flags));
            const float half = 600.0f;
            c.aabbMin[0] = c.aabbMin[1] = -half;
            c.aabbMax[0] = c.aabbMax[1] = half;
            const std::array<std::array<float, 4>, 4> verts{{
                {-half, -half, 0.f, 0.f}, {half, -half, 1.f, 0.f},
                {half,  half,  1.f, 1.f}, {-half, half, 0.f, 1.f}
            }};
            for (const auto& vt : verts) {
                auto& v = q.vertices.emplace_back();
                v.pos[0] = vt[0]; v.pos[1] = vt[1]; v.pos[2] = 0.0f;
                const std::uint16_t hu = DirectX::PackedVector::XMConvertFloatToHalf(vt[2]);
                const std::uint16_t hv = DirectX::PackedVector::XMConvertFloatToHalf(vt[3]);
                v.uvHalf = static_cast<std::uint32_t>(hu) | (static_cast<std::uint32_t>(hv) << 16u);
                v.colorRgba8 = 0xffffffffu;
            }
            q.packedTriangles = { 0x020100u, 0x030200u };
            XMFLOAT4X4 world{};
            XMStoreFloat4x4(&world, XMMatrixTranslation(SunScene::eyeX + 600.0f, SunScene::eyeY - 200.0f, 1000.0f));
            const std::array<std::uint32_t, 1> qSlices{ 1u };
            s.renderer.AddInstance(s.renderer.AddAsset(std::move(q), qSlices), world, 7u);
        }

        // Large kept-group caster (scale 0.25 -> ~600u radius, kept non-root errors scaled to ~100..250u ->
        // scale 1.0 gives non-root kept groups well above 100u so errorTexels=0.5 vs 8.0 genuinely shifts the cut!).
        const auto spId = s.renderer.AddAsset(largeKeptAsset);
        XMFLOAT4X4 spWorld{};
        XMStoreFloat4x4(&spWorld, XMMatrixScaling(0.8f, 0.8f, 0.8f) *
            XMMatrixTranslation(SunScene::eyeX + 2200.0f, SunScene::eyeY + 400.0f, 2600.0f));
        s.renderer.AddInstance(spId, spWorld, 7u);

        std::string err;
        REQUIRE(s.renderer.CommitScene(&err));
        s.Sun(0.0, 45.0);
        // Settle main view streaming first so open/base/dag compare on identical receiver geometry.
        s.p.distantSunShadows = false;
        for (int w = 0; w < 4; ++w) {
            (void)s.Red();
            s.renderer.FlushStreamingSync();
        }
        s.p.naniteShadowLod = false;
        const auto baseLight = s.Light();

        s.p.naniteShadowLod = true;
        s.p.naniteShadowErrorTexels = 1.0f;
        const auto dagLight = s.Shadowed();
        const auto survErr1 = s.renderer.ReadbackDistantSunChunks();
        CHECK(LargestStep(baseLight, dagLight) < 0.02f);

        // M5: errorTexels=0.5 selects finer kept groups while 8.0 shifts to coarser kept groups (safely capped <= 600u).
        s.p.naniteShadowErrorTexels = 0.5f;
        (void)s.Shadowed();
        const auto survErrHalf = s.renderer.ReadbackDistantSunChunks();
        s.p.naniteShadowErrorTexels = 8.0f;
        const auto highErrLight = s.Shadowed();
        const auto survErrHigh = s.renderer.ReadbackDistantSunChunks();
        CHECK(survErrHalf >= survErr1);
        CHECK(survErrHigh < survErrHalf); // proves kept-group LOD cut genuinely shifts across errorTexels!
        CHECK(*std::min_element(highErrLight.begin(), highErrLight.end()) < 0.1f);
        CHECK(survErrHigh > 0u);
        CHECK(survErrHigh != UINT32_MAX);

        for (const auto& message : s.renderer.DrainDebugMessages()) FAIL_CHECK(message);
    }

    // ---- 2. M3: Coarse root-only GPU fallback ACTUALLY triggers on overflow and preserves shadows ----
    {
        // Build two identical scenes: bigCap (fits fine kept cut) vs tightCap (fine kept cut overflows 4096 tris,
        // while coarsest root cut fits!). Comparing their survivor counts proves CSSunDagCoarseFallback ran!
        auto populate = [&](SunScene& sc) {
            sc.Board(12000.0f, XMMatrixIdentity(), 0.0f, 0.0f, 0.0f);
            const auto spId = sc.renderer.AddAsset(largeKeptAsset);
            for (int i = 0; i < 14; ++i) {
                XMFLOAT4X4 world{};
                XMStoreFloat4x4(&world, XMMatrixScaling(0.75f, 0.75f, 0.75f) *
                    XMMatrixTranslation(SunScene::eyeX + 1200.0f + static_cast<float>((i % 5) - 2) * 1400.0f,
                                        SunScene::eyeY + static_cast<float>((i / 5) - 1) * 1400.0f, 2400.0f));
                sc.renderer.AddInstance(spId, world, 7u);
            }
            std::string err;
            REQUIRE(sc.renderer.CommitScene(&err));
            sc.Sun(0.0, 45.0);
            sc.p.naniteShadowLod = true;
            sc.p.naniteShadowErrorTexels = 0.5f;
        };

        // Reference with ample triangle capacity (fine kept cut succeeds without overflow).
        SunScene bigCap;
        {
            test::MakeDevice(bigCap.dev, bigCap.ctx, D3D11_CREATE_DEVICE_DEBUG);
            bigCap.width = bigCap.height = 128u;
            D3D11_TEXTURE2D_DESC d{};
            d.Width = d.Height = 128u; d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
            d.SampleDesc.Count = d.ArraySize = d.MipLevels = 1u; d.BindFlags = D3D11_BIND_RENDER_TARGET;
            REQUIRE(SUCCEEDED(bigCap.dev->CreateTexture2D(&d, nullptr, &bigCap.color)));
            REQUIRE(SUCCEEDED(bigCap.dev->CreateRenderTargetView(bigCap.color.Get(), nullptr, &bigCap.rtv)));
            d.BindFlags = 0u; d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            REQUIRE(SUCCEEDED(bigCap.dev->CreateTexture2D(&d, nullptr, &bigCap.staging)));
            d.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
            d.Usage = D3D11_USAGE_DEFAULT; d.CPUAccessFlags = 0u;
            REQUIRE(SUCCEEDED(bigCap.dev->CreateTexture2D(&d, nullptr, &bigCap.depth)));
            REQUIRE(SUCCEEDED(bigCap.dev->CreateDepthStencilView(bigCap.depth.Get(), nullptr, &bigCap.dsv)));
            RendererConfig cfg;
            cfg.width = cfg.height = 128u;
            cfg.chunkCapacity = cfg.survivorCapacity = cfg.visibleTriangleCapacity = 65536u;
            cfg.candidateCapacity = 4096u;
            cfg.geometryPoolMB = 0u;
            std::string err;
            REQUIRE(bigCap.renderer.InitializeExternal(bigCap.dev.Get(), bigCap.ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
            auto& p = bigCap.p;
            p.viewport = {0, 0, 128.f, 128.f, 0, 1}; p.rtWidth = p.rtHeight = 128u;
            p.mainRTV = bigCap.rtv.Get(); p.skyrimDSV = bigCap.dsv.Get();
            p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {SunScene::eyeX, SunScene::eyeY, SunScene::eyeZ};
            p.zFar = 40000.f; p.projY = 2.f * SunScene::eyeZ / (16.f * 128.f);
            const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 0, -1, 0), XMVectorSet(0, 1, 0, 0));
            XMStoreFloat4x4(&p.viewProj, view * XMMatrixPerspectiveFovRH(2.f * std::atan(1.0f / p.projY), 1.f, p.zNear, p.zFar));
            p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = p.viewProj;
            p.enableHiZ = p.enableBackfaceCone = false;
            p.sunColor = {1, 0, 0}; p.skyAmbient = p.groundAmbient = {0, 0.25f, 0};
            populate(bigCap);
        }
        (void)bigCap.Light();
        const auto fineSurv = bigCap.renderer.ReadbackDistantSunChunks();
        REQUIRE(fineSurv > 40u); // 14 instances * multiple fine kept clusters > 4096 tris!

        // Tight triangle cap (4096 tris via SunScene::Create): fine kept cut MUST overflow and trigger CSSunDagCoarseFallback!
        SunScene tightCap;
        SunScene::Create(tightCap, 128, 128, 16.0f);
        populate(tightCap);
        const auto light = tightCap.Light();
        const auto fallbackSurv = tightCap.renderer.ReadbackDistantSunChunks();
        CHECK(fallbackSurv > 0u);
        CHECK(fallbackSurv != UINT32_MAX);
        CHECK(fallbackSurv < fineSurv); // PROVES CSSunDagCoarseFallback ran and switched to coarsest root cut!
        CHECK(*std::min_element(light.begin(), light.end()) < 0.1f); // shadows still cast instead of blanking out!
        for (const auto& message : bigCap.renderer.DrainDebugMessages()) FAIL_CHECK(message);
        for (const auto& message : tightCap.renderer.DrainDebugMessages()) FAIL_CHECK(message);
    }

    // Track 8 M0 (N1): UsingSunDagActive() reflects true DAG execution and legacy fallback preserves sun-map caching.
    {
        SunScene dagScene;
        SunScene::Create(dagScene, 64, 64, 32.0f);
        dagScene.Board(8000.0f, XMMatrixIdentity(), 0.0f, 0.0f, 0.0f);
        dagScene.Board(1200.0f, XMMatrixIdentity(), 0.0f, 0.0f, 2000.0f);
        std::string err;
        REQUIRE(dagScene.renderer.CommitScene(&err));
        dagScene.Sun(0.0, 45.0);

        dagScene.p.naniteShadowLod = true;
        (void)dagScene.Light();
        CHECK(dagScene.renderer.UsingSunDagActive());
        const auto dagRefreshes = dagScene.renderer.DistantSunRefreshes();
        (void)dagScene.Light();
        CHECK(dagScene.renderer.DistantSunRefreshes() == dagRefreshes); // stationary DAG stays cached

        dagScene.p.naniteShadowLod = false;
        (void)dagScene.Light();
        CHECK_FALSE(dagScene.renderer.UsingSunDagActive());
        for (const auto& message : dagScene.renderer.DrainDebugMessages()) FAIL_CHECK(message);

        // Unindexed renderer forces legacy fallback when naniteShadowLod=true: UsingSunDagActive() must be false
        // AND the fallback sun map must stay cached across repeat frames (refreshes stays flat).
        SunScene fallbackScene;
        test::MakeDevice(fallbackScene.dev, fallbackScene.ctx, D3D11_CREATE_DEVICE_DEBUG);
        fallbackScene.width = fallbackScene.height = 64u;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = d.Height = 64u; d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        d.SampleDesc.Count = d.ArraySize = d.MipLevels = 1u; d.BindFlags = D3D11_BIND_RENDER_TARGET;
        REQUIRE(SUCCEEDED(fallbackScene.dev->CreateTexture2D(&d, nullptr, &fallbackScene.color)));
        REQUIRE(SUCCEEDED(fallbackScene.dev->CreateRenderTargetView(fallbackScene.color.Get(), nullptr, &fallbackScene.rtv)));
        d.BindFlags = 0u; d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(fallbackScene.dev->CreateTexture2D(&d, nullptr, &fallbackScene.staging)));
        d.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
        d.Usage = D3D11_USAGE_DEFAULT; d.CPUAccessFlags = 0u;
        REQUIRE(SUCCEEDED(fallbackScene.dev->CreateTexture2D(&d, nullptr, &fallbackScene.depth)));
        REQUIRE(SUCCEEDED(fallbackScene.dev->CreateDepthStencilView(fallbackScene.depth.Get(), nullptr, &fallbackScene.dsv)));
        RendererConfig cfg;
        cfg.width = cfg.height = 64u;
        cfg.indexedObjects = false;
        cfg.chunkCapacity = cfg.survivorCapacity = cfg.visibleTriangleCapacity = 4096u;
        cfg.candidateCapacity = 256u;
        REQUIRE(fallbackScene.renderer.InitializeExternal(fallbackScene.dev.Get(), fallbackScene.ctx.Get(),
            cfg, StandaloneShaders(SNAN_SHADER_DIR), &err));
        auto& p = fallbackScene.p;
        p.viewport = {0, 0, 64.f, 64.f, 0, 1}; p.rtWidth = p.rtHeight = 64u;
        p.mainRTV = fallbackScene.rtv.Get(); p.skyrimDSV = fallbackScene.dsv.Get();
        p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = {SunScene::eyeX, SunScene::eyeY, SunScene::eyeZ};
        p.zFar = 40000.f; p.projY = 2.f * SunScene::eyeZ / (32.f * 64.f);
        const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 0, -1, 0), XMVectorSet(0, 1, 0, 0));
        XMStoreFloat4x4(&p.viewProj, view * XMMatrixPerspectiveFovRH(2.f * std::atan(1.0f / p.projY), 1.f, p.zNear, p.zFar));
        p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = p.viewProj;
        p.enableHiZ = p.enableBackfaceCone = false;
        p.sunColor = {1, 0, 0}; p.skyAmbient = p.groundAmbient = {0, 0.25f, 0};
        fallbackScene.Board(8000.0f, XMMatrixIdentity(), 0.0f, 0.0f, 0.0f);
        fallbackScene.Board(1200.0f, XMMatrixIdentity(), 0.0f, 0.0f, 2000.0f);
        REQUIRE(fallbackScene.renderer.CommitScene(&err));
        fallbackScene.Sun(0.0, 45.0);
        fallbackScene.p.naniteShadowLod = true;
        (void)fallbackScene.Light();
        CHECK_FALSE(fallbackScene.renderer.UsingSunDagActive());
        const auto fallbackRefreshes = fallbackScene.renderer.DistantSunRefreshes();
        REQUIRE(fallbackRefreshes == 1u);
        (void)fallbackScene.Light();
        CHECK_FALSE(fallbackScene.renderer.UsingSunDagActive());
        CHECK(fallbackScene.renderer.DistantSunRefreshes() == fallbackRefreshes); // N1: cached across frames!
        for (const auto& message : fallbackScene.renderer.DrainDebugMessages()) FAIL_CHECK(message);
    }
}
