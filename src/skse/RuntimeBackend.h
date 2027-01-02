#pragma once
#include "ActiveCellMask.h"
#include "Config.h"
#include "PhotoControls.h"
#include "RasterStatus.h"
#include "core/ShadowBatchFormat.h"
#include "viewer/PersistentRefCandidate.h"
#include "viewer/DistantSun.h"
#include "viewer/GrassLeaving.h"
#include "viewer/ObjectPlacement.h"
#include <d3d11.h>
#include <DirectXMath.h>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace snan::viewer { struct NativeFogInput; struct NativeLightingInputs; struct NativeNearShadows; }
namespace snan::world { struct ParentCatalog; class TerrainBoundary; }

namespace snan::skse {
struct BenchmarkPose;
class NativeLodTileCoverage;
// All borrowed pointers are valid only during the synchronous render callback.
// Matrices are row-major. Positions and grid extents are in Skyrim world units.
struct SkyrimFrameSnapshot {
    ID3D11Device* device{};
    ID3D11DeviceContext* context{};
    float screenShadow{}, screenOcclusion{}; // darkening from depth, zero is off
    float skyCover{};                        // sky light lost under full cover, worked out from the sun map
    bool enbShadingActive{};                 // ENB shading owns screenShadow/screenOcclusion this frame (0 at night)
    ID3D11RenderTargetView *mainRTV{}, *normalRTV{}, *motionRTV{};
    ID3D11DepthStencilView* mainDSV{};
    ID3D11RenderTargetView* mainCopyRTV{};
    ID3D11DepthStencilView *mainCopyDSV{}, *postZCopyDSV{};
    ID3D11ShaderResourceView* depthSRV{};
    ID3D11ShaderResourceView* mainColorSRV{};
    // Targets actually bound at the injection point (including water cube faces).
    ID3D11RenderTargetView* passRTV{};
    ID3D11DepthStencilView* passDSV{};
    D3D11_VIEWPORT viewport{};
    // World rasterization can reserve a narrow strip below 1 for the sky.
    // The private Reverse-Z surface and fullscreen composite still use 0..1.
    float worldMaxDepth{1.f};
    // rtWidth/rtHeight describe the allocated kMAIN texture. viewport is pass-local.
    std::uint32_t screenWidth{}, screenHeight{}, rtWidth{}, rtHeight{};
    float drsScaleX{1}, drsScaleY{1};
    DirectX::XMFLOAT4X4 viewMat{}, projMat{}, viewProjMat{}, viewProjUnjittered{}, prevViewProjUnjittered{};
    bool communityShaders{};
    bool virtualTerrainEnb{};  // An exterior ENB sample was applied for this terrain pass.
    bool ReversedSceneDepth() const noexcept {
        return projMat._34 == 1.f && projMat._33 <= 0.f && projMat._33 > -.01f && projMat._43 > 0.f;
    }
    DirectX::XMFLOAT3 posAdjust{}, prevPosAdjust{};
    std::uint32_t eyeIndex{}; // Skyrim VR draws the left eye first, then the right one in the same frame
    float viewNear{}, viewFar{};
    DirectX::XMFLOAT3 sunDir{}, sunColor{}, sunAmbient{}, directionalAmbient[3][2]{};
    DirectX::XMFLOAT4 directionalAmbientTransform[3]{}; // rotation rows with translation in w
    float directionalAmbientScale{1};
    DirectX::XMFLOAT3 fogNearColor{}, fogFarColor{};
    float fogNear{}, fogFar{}, fogPower{}, fogClamp{};
    float gameHour{-1.f};
    float windowGlowScale{1.f};
    DirectX::XMFLOAT2 windDir{0.70710678f, 0.70710678f};
    float windSpeed{0.25f};
    float nativeShadowRange{};  // The game's own sun shadows end here. Zero if unknown.
    bool blendNearFog{};  // Possible deferred ENB match. The image pass checks the actual inputs.
    bool isWaterReflectionPass{}, hasWaterReflectPlane{};
    bool isWorldMap{}; // 3D World Map pass (never Local Map, never Flat/Paper Map).
    DirectX::XMFLOAT4 waterReflectPlane{}; // dot(normal, worldPosition) + w = 0
    std::optional<float> lodWaterHeight; // WRLD NAM4 for the main pass, independent of reflections
    std::uint32_t worldspaceFormId{};
    bool parentLod{}; // worldspaceFormId identifies the dataset, the active grid belongs to a child.
    std::optional<std::pair<std::int32_t, std::int32_t>> virtualTerrainGrid;
    double terrainCheckMs{};  // Benchmark only, before camera traversal and submission.
    const ActiveCellMask* activeCells{};
    const ActiveCellMask* grassActiveCells{}; // Real loaded grid during the photo handoff.
    std::span<const std::uint32_t> hiddenFormIds{}; // Outside-5x5 REFR FormIDs currently rendered natively in 3D.
    std::span<const viewer::ObjectPlacement> objectHandoff{};
    std::span<const std::uint32_t> activeCellWhitelistForms{}; // Scoped active-cell static-opaque whitelist FormIDs.
    std::span<const viewer::ObjectPlacement> objectDissolve{}; // still ours, blended over the game's copy
    float dissolveWeight{1.f};
    std::span<const viewer::GrassLeaving> grassLeaving{}; // cells whose grass thins out over the game's
    Config settings{};
    std::uint64_t frameNumber{}, suppressedObjects{}, suppressedTrees{};
    bool culledObjectLOD{}, culledTreeLOD{};
    bool fullGeometry{}, finerNeedles{}, sourceTextures{};
    const viewer::NativeLightingInputs* nativeLighting{}; // set only inside the renderer's own opaque pass
    const viewer::NativeNearShadows* nativeNearShadows{}; // borrowed directional cascades for active-cell receivers
    photo::CaptureResult* recordSpot{}; // optional, valid only during this main pass
    // Diagnostics only: engine-side camera/player positions (absolute world units), for posAdjust calibration.
    DirectX::XMFLOAT3 engineCameraPos{}, playerPos{};
    bool hasEngineCamera{};
    // Viewports bound at the injection point. When none is bound (LoreRim/ENB/TRP gameplay frames) the main pass
    // viewport is synthesized from kMAIN and DRS.
    std::uint32_t boundViewportCount{};
    bool viewportSynthesized{};

    // Exterior window emission schedule matching Skyrim's nocturnal warm window glow.
    // Strictly zero across midday (07:30..18:00), smooth ramp across dusk and dawn.
    static float ComputeWindowGlowFactor(float hour) noexcept {
        if (!std::isfinite(hour) || hour < 0.f || hour > 24.f)
            return 0.f;
        if (hour >= 7.5f && hour <= 18.0f)
            return 0.f;
        const auto smooth = [](float edge0, float edge1, float x) noexcept {
            const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.f, 1.f);
            return t * t * (3.f - 2.f * t);
        };
        if (hour > 18.0f && hour < 20.0f)
            return smooth(18.0f, 20.0f, hour);
        if (hour > 5.0f && hour < 7.5f)
            return 1.f - smooth(5.0f, 7.5f, hour);
        return 1.f;
    }

    // HDR sunlight scale belongs to the active exterior image space. This
    // factor applies to the directional source only, before any ENB adjustments.
    void ApplyImageSpaceSunlight(float scale) noexcept {
        if (!std::isfinite(scale) || scale < 0.f)
            return;
        const DirectX::XMFLOAT3 result{sunColor.x * scale, sunColor.y * scale, sunColor.z * scale};
        if (std::isfinite(result.x) && std::isfinite(result.y) && std::isfinite(result.z))
            sunColor = result;
    }

    DirectX::XMFLOAT4 WorldToClip(DirectX::XMFLOAT3 world, bool previous = false) const {
        const auto& origin = previous ? prevPosAdjust : posAdjust;
        const auto& matrix = previous ? prevViewProjUnjittered : viewProjUnjittered;
        const auto relative = DirectX::XMVectorSet(world.x - origin.x, world.y - origin.y, world.z - origin.z, 1);
        DirectX::XMFLOAT4 clip;
        DirectX::XMStoreFloat4(&clip, DirectX::XMVector4Transform(relative, DirectX::XMLoadFloat4x4(&matrix)));
        return clip;
    }
};

// Bound outputs of a lighting draw inside this accumulator's Finish. The
// identities are compared while returning from that same call, never retained.
struct WorldDrawTargets {
    ID3D11RenderTargetView *main{}, *normal{};
    ID3D11DepthStencilView* depth{};
    D3D11_VIEWPORT viewport{};
    DirectX::XMFLOAT4X4 viewProj{};
    std::uint64_t frame{};
    ID3D11RenderTargetView* forwardNormal{};

    static bool SupportedDepth(float z) noexcept {
        // Exclude reduced depth slices used by decals, overlays and first person.
        return z >= .999996f && z <= 1.f;
    }

    bool Apply(SkyrimFrameSnapshot& f, ID3D11RenderTargetView* alternate) const noexcept {
        const auto& v = f.viewport;
        if (!main || !depth || main != f.mainRTV || depth != f.mainDSV || frame != f.frameNumber ||
            f.isWaterReflectionPass || viewport.MinDepth != 0 || !SupportedDepth(viewport.MaxDepth) ||
            viewport.TopLeftX != 0 || viewport.TopLeftY != 0 || viewport.Width < 1 || viewport.Height < 1 ||
            v.TopLeftX != 0 || v.TopLeftY != 0 || v.Width != viewport.Width || v.Height != viewport.Height ||
            v.MinDepth != 0 || (v.MaxDepth != 1 && v.MaxDepth != viewport.MaxDepth))
            return false;
        // TAA jitter affects x/y only. Reject other projections and cameras.
        for (int row = 0; row < 4; ++row)
            for (int col = 2; col < 4; ++col)
                if (viewProj.m[row][col] != f.viewProjMat.m[row][col])
                    return false;
        if (f.communityShaders && f.ReversedSceneDepth()) {
            // Deferred lighting can hide the forward MRTs. Only trust the
            // entry target for this validated camera and this pair of views.
            auto* current = normal ? normal : forwardNormal;
            f.normalRTV = (current == f.normalRTV || current == alternate) ? current : nullptr;
        } else if (normal && normal == alternate) {
            f.normalRTV = alternate;
        }
        f.worldMaxDepth = viewport.MaxDepth;
        f.viewport.MaxDepth = 1.f;
        return true;
    }
};

// The game can finish a second normal accumulator in a frame, for example to draw into a texture. Drawing the
// distant world there again doubles its cost, and the wrong depth loses the visibility history of the real pass.
class WorldPassGate {
  public:
    void Confirm(std::uint64_t frame) noexcept { m_frame = frame; }
    bool Rejects(const WorldDrawTargets& targets, SkyrimFrameSnapshot f, ID3D11RenderTargetView* alternate) const noexcept {
        return m_frame == f.frameNumber && !f.isWaterReflectionPass && !targets.Apply(f, alternate);
    }

  private:
    std::uint64_t m_frame{UINT64_MAX};
};

struct ShadowCascadeSnapshot {
    std::uint32_t cascadeIndex{};
    DirectX::XMFLOAT4X4 viewProjRel{};
    DirectX::XMFLOAT3 posAdjust{};
    DirectX::XMFLOAT4 clipPlanes[6]{}; // Inward world planes: dot(n, worldPos) + w >= 0 is inside.
    bool hasClipPlanes{};
    D3D11_VIEWPORT viewport{};
    D3D11_RECT scissorRect{};
    ID3D11DepthStencilView* shadowDSV{};
    ID3D11RasterizerState* liveCascadeRS{};
    ID3D11DepthStencilState* liveCascadeDSS{};
    UINT stencilRef{};
    float shadowBiasScale{}; // Diagnostic. The live RS supplies the actual cascade bias.
    bool clampedPancake{true};
    bool isParabolic{};
    DirectX::XMFLOAT2 parabolaParam{0.0f, 1.0f}; // x = 1/radius, y = +1 (front) or -1 (back)
    std::uint64_t frameNumber{}, suppressedDrawsThisCascade{};
    std::span<const std::uint32_t> suppressedInstanceIndices{};
    Config settings{};
};

// Snapshot of both requested INI settings and actual active runtime state for every opt-in parity / shadow feature.
// Used for deterministic startup, state-change, and F8 reload observability (closing the 0.4.0 review M1 gap).
struct FeatureStateSnapshot {
    bool reqSw{};
    bool reqSwMasked{};
    bool reqForceSm5{};
    bool reqUnifiedVis{};
    bool reqStreamedMat{};
    bool reqGpuBvh{};
    std::uint32_t reqGpuBvhMinClusters{64u};
    bool reqCompactPool{};
    bool reqBitstream{};
    bool reqShadowBatch{};
    bool reqPointSpotShadowBatch{};
    bool reqShadowLod{};
    float reqShadowErrorTexels{1.0f};
    bool reqShadowSw{};
    bool reqShadowVsm{};
    bool reqMultiView{};

    bool activeSw{};
    std::uint8_t activeRasterBackend{}; // 0=HW, 1=NVAPI, 2=SM5, 3=Coverage (mirrors viewer::RasterBackend)
    bool activeSwMasked{};
    bool pendingSwMasked{};
    bool activeNvapi{};
    bool activeUnifiedVis{};
    bool activeStreamedMat{};
    bool readyGpuBvh{};
    bool activeGpuBvh{};
    std::uint32_t activeGpuBvhMinClusters{0u};
    bool activeCompactPool{};
    bool activeBitstream{};
    bool activeShadowBatcher{};
    bool activeShadowDag{};
    bool activeSunDag{};
    bool activeShadowSw{};
    bool activeShadowVsm{};
    bool activeMultiView{};

    bool operator==(const FeatureStateSnapshot&) const noexcept = default;

    [[nodiscard]] const char* ActiveRasterModeName() const noexcept {
        switch (activeRasterBackend) {
        case 1u: return "NVAPI";
        case 2u: return "SM5";
        case 3u: return "Coverage";
        default: return "HW";
        }
    }

    [[nodiscard]] std::string Format() const {
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "req(sw=%d,m=%d,sm5=%d,vis=%d,sm=%d,bvh=%d,bvhMin=%u,cp=%d,bc=%d,shB=%d,shPt=%d,shLod=%d,shErr=%.2f,shSw=%d,shVsm=%d,shMv=%d) "
            "active(sw=%d[%s],m=%d,mPend=%d,nv=%d,vis=%d,sm=%d,bvh=%d(rdy=%d,min=%u),cp=%d,bc=%d,shB=%d,shDag=%d,sunDag=%d,shSw=%d,shVsm=%d,shMv=%d)",
            int(reqSw), int(reqSwMasked), int(reqForceSm5), int(reqUnifiedVis), int(reqStreamedMat),
            int(reqGpuBvh), reqGpuBvhMinClusters, int(reqCompactPool), int(reqBitstream),
            int(reqShadowBatch), int(reqPointSpotShadowBatch), int(reqShadowLod), reqShadowErrorTexels,
            int(reqShadowSw), int(reqShadowVsm), int(reqMultiView),
            int(activeSw), ActiveRasterModeName(), int(activeSwMasked), int(pendingSwMasked),
            int(activeNvapi), int(activeUnifiedVis), int(activeStreamedMat),
            int(activeGpuBvh), int(readyGpuBvh), activeGpuBvhMinClusters, int(activeCompactPool), int(activeBitstream),
            int(activeShadowBatcher), int(activeShadowDag), int(activeSunDag),
            int(activeShadowSw), int(activeShadowVsm), int(activeMultiView));
        return buf;
    }
};

// Pure state-change gate for per-frame [ParityState] logging (avoids hot-path log churn on
// transient VSM clean-hit shadow skips and Coverage<->SM5 sparse-threshold boundary jitter while
// logging all requested changes, activations, and sustained fallbacks immediately).
inline bool ShouldLogParityStateChange(const FeatureStateSnapshot& prev, const FeatureStateSnapshot& cur,
                                       std::uint32_t& shadowSubInactiveStreak,
                                       std::uint32_t& rasterJitterStreak,
                                       std::uint32_t shadowHysteresisFrames = 120u,
                                       std::uint32_t rasterJitterFrames = 30u) noexcept {
    auto prevCore = prev;
    auto curCore = cur;
    prevCore.activeShadowSw = curCore.activeShadowSw = false;
    prevCore.activeShadowVsm = curCore.activeShadowVsm = false;
    prevCore.activeMultiView = curCore.activeMultiView = false;
    const bool onlySm5CoverageFlip = prev.activeSw && cur.activeSw &&
        ((prev.activeRasterBackend == 2u && cur.activeRasterBackend == 3u) ||
         (prev.activeRasterBackend == 3u && cur.activeRasterBackend == 2u));
    if (onlySm5CoverageFlip) {
        prevCore.activeRasterBackend = curCore.activeRasterBackend = 2u;
    }
    const bool coreChanged = (prevCore != curCore);
    const bool subActivated = (!prev.activeShadowSw && cur.activeShadowSw) ||
                              (!prev.activeShadowVsm && cur.activeShadowVsm) ||
                              (!prev.activeMultiView && cur.activeMultiView);
    const bool subDropped = (prev.activeShadowSw && !cur.activeShadowSw) ||
                            (prev.activeShadowVsm && !cur.activeShadowVsm) ||
                            (prev.activeMultiView && !cur.activeMultiView);
    if (coreChanged || subActivated) {
        shadowSubInactiveStreak = 0u;
        rasterJitterStreak = 0u;
        return true;
    }
    if (onlySm5CoverageFlip) {
        if (++rasterJitterStreak >= rasterJitterFrames) {
            rasterJitterStreak = 0u;
            shadowSubInactiveStreak = 0u;
            return true;
        }
    } else {
        rasterJitterStreak = 0u;
    }
    if (subDropped) {
        if (++shadowSubInactiveStreak >= shadowHysteresisFrames) {
            shadowSubInactiveStreak = 0u;
            rasterJitterStreak = 0u;
            return true;
        }
    } else {
        shadowSubInactiveStreak = 0u;
    }
    return false;
}

// Only a confirmed interior transition inside one save may reuse a verified
// exterior. Zero by itself also denotes menus, a load or a missing world.
enum class WorldChange { Replace, EnterInterior, ReturnFromInterior };

class IRuntimeNaniteBackend {
  public:
    virtual ~IRuntimeNaniteBackend() = default;
    // Called once at DataLoaded. Do not access TESDataHandler from a background loader.
    virtual void SetLoadedPlugins(std::vector<std::string>, std::vector<std::string>) {}
    // A changed immediate context starts a new device lifetime after OnShutdown.
    virtual void OnDeviceReady(ID3D11Device* device, ID3D11DeviceContext* context, const Config& settings) = 0;
    // The season for this world's next load: win, spr, sum, aut or empty. A season without data of
    // its own uses the usual world. True if that load would now use other data than before.
    virtual bool SetSeason(std::uint32_t, std::string_view) { return false; }
    virtual std::string_view SeasonFolder() const { return {}; }
    virtual std::string CachedSeasons(std::uint32_t) const { return {}; }
    virtual std::string_view SeasonNotice() const { return {}; }
    virtual bool HasWorld(std::uint32_t) const { return false; }
    virtual bool PrepareTerrainBoundary(const world::TerrainBoundary&, float&) { return false; }
    // Same dataset, different native grid. Keep the upload and any pending load.
    virtual void OnGridWorldChanged() {}
    // Zero denotes no exterior. Reloading a save can reannounce the same world.
    virtual void OnWorldspaceChanged(std::uint32_t worldspaceFormId, const std::string& editorId,
                                     const Config& settings, WorldChange change) = 0;
    // Opt-in only. Before scene traversal, latch the decision for both the
    // main and reflection draws. A zero world revokes permission for this frame.
    virtual bool BeginDistantFrame(std::uint64_t, std::uint32_t, const Config&, const BenchmarkPose&, bool) {
        return false;
    }
    // Both draws enter a clean D3D11 pipeline. Bind the required views and viewport
    // from the snapshot. The hook restores the game's bindings when the callback returns.
    virtual void OnRenderDistantWorld(const SkyrimFrameSnapshot& frame) = 0;
    virtual void OnRenderWaterReflection(const SkyrimFrameSnapshot& frame) = 0;
    // The main view may be drawn early, into the host renderer's G-buffer. It then
    // owes the grass and effects that belong on top of the finished image.
    virtual bool NativeLightingLoaded() const { return false; }
    virtual bool NativeLightingResolved() const { return false; }
    virtual bool NativeSnowCoverCompiled() const { return false; }
    virtual bool WorldMapOverflowed() const { return false; }
    virtual const char* RasterMode() const { return "HW"; }
    virtual void OnRenderOverlays(const SkyrimFrameSnapshot&) {}
    virtual void OnInspect(ID3D11RenderTargetView*, std::uint64_t) {}
    // Render thread only, immediately after OnRenderWaterReflection.
    virtual bool LastReflectionSucceeded() const { return true; }
    virtual RasterStatus MainRasterStatus() const { return {}; }
    // Render thread only, immediately after OnRenderDistantWorld. Nonzero
    // only when both companion captures succeeded in that call.
    virtual std::uint32_t ImageTraceId() const { return 0; }
    // A non-null SRV is only passed inside a state guard for deferred fog.
    // Otherwise the backend must leave pipeline bindings unchanged.
    virtual bool OnCaptureBeforeFog(ID3D11RenderTargetView*, ID3D11ShaderResourceView*) { return false; }
    virtual bool OnRepairWaterHorizon(ID3D11RenderTargetView*, ID3D11DepthStencilView*, const D3D11_VIEWPORT&,
                                      ID3D11ShaderResourceView*, const viewer::NativeFogInput* = nullptr) {
        return false;
    }
    // Inside a state guard, after the game filled its shadow mask and before it lights the world.
    virtual bool OnShadeNativeSun(const viewer::NativeSunView&) { return false; }
    virtual void OnShutdown() = 0;
    // True after a successful visible main composite (or verified exterior resume).
    // Private draws never count here, including the pass that authorizes next-frame suppression.
    virtual bool IsDatasetReady() const {
        return false;
    }
    // Render thread only, before traversal. Activates a ready background load or
    // verified exterior resume so suppression can engage without a fallback frame.
    virtual void PollPendingDataset(const Config&) {}
    // True when the next poll has something to do. Activation draws the window glow atlas,
    // so the caller must keep the game's pipeline state safe around that poll.
    virtual bool HasPendingDataset() const { return false; }
    // True when an active <=8 GB exterior needs an atlas reload after a live setting/fallback change
    // (e.g. toggling ActiveCellWhitelist or StreamedMaterials fallback on SmallCards). Always false on >8 GB GPUs.
    virtual bool NeedsAtlasReload(const Config&) const { return false; }
    // True after resuming a verified exterior dataset until the first exterior
    // main pass runs, authorizing frame-1 suppression across post-load fades.
    virtual bool IsResumedReady() const { return false; }
    virtual unsigned FullGeometryBatches() const { return 0; }
    virtual photo::TextureStatus PhotoTextureStatus() const { return {}; }
    virtual void DiscardPhotoTextures() {}
    virtual void RequestShaderReload() {}
    virtual void OnConfigReloaded(const Config&, std::uint64_t /*currentFrame*/ = 0u) {}
    virtual FeatureStateSnapshot DescribeFeatureState(const Config& settings, std::uint64_t /*currentFrame*/ = 0u) const {
        FeatureStateSnapshot s{};
        s.reqSw = settings.softwareRaster;
        s.reqSwMasked = settings.softwareRasterMasked;
        s.reqForceSm5 = settings.forceSm5Raster;
        s.reqUnifiedVis = settings.unifiedVisBuffer;
        s.reqStreamedMat = settings.streamedMaterials;
        s.reqGpuBvh = settings.gpuBvhCull;
        s.reqGpuBvhMinClusters = settings.gpuBvhMinClusters;
        s.reqCompactPool = settings.compactStreamingPool;
        s.reqBitstream = settings.naniteBitstreamCompression;
        s.reqShadowBatch = settings.enableShadowCascadeBatching;
        s.reqPointSpotShadowBatch = settings.enablePointSpotShadowBatching;
        s.reqShadowLod = settings.naniteShadowLod;
        s.reqShadowErrorTexels = settings.naniteShadowErrorTexels;
        s.reqShadowSw = settings.naniteShadowSwRaster;
        s.reqShadowVsm = settings.naniteVsmPageCache;
        s.reqMultiView = settings.multiViewCull;
        return s;
    }
    // Render thread only. Each activation publishes a fresh, immutable catalog.
    virtual std::shared_ptr<const world::ParentCatalog> GetParentCatalog() const { return {}; }
    // Render thread only. Immutable cooked cell-occupancy index for the uploaded exterior worldspace.
    virtual std::shared_ptr<const NativeLodTileCoverage> GetNativeLodTileCoverage() const { return {}; }
    virtual bool SetParentMask(const world::ParentCatalog&, std::span<const std::uint32_t>) { return false; }
    virtual std::span<const viewer::PersistentRefCandidate> GetPersistentRefCandidates() const { return {}; }
    virtual std::uint64_t SceneGeneration() const { return 0; }
    virtual std::span<const viewer::ObjectPlacement> ObjectPlacements(std::uint32_t) const { return {}; }
    virtual viewer::PlacementCoverage PhotoCoverage(std::uint32_t, std::uint32_t) const {
        return viewer::PlacementCoverage::Missing;
    }
    virtual viewer::CookedPlacementQuery QueryCookedPlacement(
        std::uint32_t, std::uint32_t, const std::array<float, 3>&, const std::array<float, 3>&, float) const noexcept {
        return {};
    }
    virtual std::uint32_t ActiveXorInstanceCount() const noexcept { return 0; }
    virtual std::uint32_t HiddenInstanceCount() const { return 0; }
    // Readiness must describe the entire most recently published scene. Borrowed cascade state
    // is valid until OnRenderShadowCascade returns on the immediate-context thread.
    virtual void OnActiveShadowSceneChanged(std::vector<snan::ShadowMeshData>, std::vector<snan::ShadowInstanceData>,
                                            bool /*useDag*/ = false) {}
    virtual void OnActiveShadowSceneCleared() {}
    virtual void OnShadowInstanceEvicted(std::uint32_t) {}
    virtual void OnShadowModeChanged(bool /*wantDag*/, bool /*wantSw*/, bool /*wantVsm*/, bool /*wantMv*/) {}
    virtual void OnRenderShadowCascade(const ShadowCascadeSnapshot&) {}
    virtual void OnRenderShadowCascadesMultiView(std::span<const ShadowCascadeSnapshot> cascades) {
        for (const auto& c : cascades) {
            OnRenderShadowCascade(c);
        }
    }
    // Return a slice in the currently bound diffuse atlas. Zero keeps that cutout in vanilla.
    virtual std::uint32_t ResolveShadowDiffuseAtlasSlice(std::string_view) const { return 0; }
    virtual bool IsShadowBatcherReady() const { return false; }
};
} // namespace snan::skse
