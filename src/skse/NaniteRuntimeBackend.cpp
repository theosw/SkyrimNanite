#include "NaniteRuntimeBackend.h"
#include "CellWaterHeight.h"
#include "autocook/AutoCook.h"
#include "FrameBenchmark.h"
#include "FrameHitch.h"
#include "PhotoCapture.h"
#include "PhotoControls.h"
#include "SeasonTracker.h"
#include "WaterReflection.h"
#include "WorldMapPolicy.h"
#include "pipeline/ProfileSources.h"
#include "pipeline/StaticLightCache.h"
#include "viewer/ParentVisibility.h"
#include "viewer/ReplayFrame.h"
#include "world/BsaReader.h"
#include "world/EmittanceCatalog.h"
#include "world/FxCatalog.h"
#include "world/EnableParents.h"
#include <spdlog/spdlog.h>
#include <psapi.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <format>
#include <fstream>
#include <ranges>
#include <string>
#include <unordered_set>
#include <utility>

namespace snan::skse {
namespace {
using namespace DirectX;
GameSurface ViewSize(ID3D11View* view, const void* expected) {
    Microsoft::WRL::ComPtr<ID3D11Resource> resource;
    view->GetResource(&resource);
    if (!resource || resource.Get() != expected) return {};
    // All callers checked the view dimension before requesting its resource.
    D3D11_TEXTURE2D_DESC desc{};
    static_cast<ID3D11Texture2D*>(resource.Get())->GetDesc(&desc);
    if (desc.ArraySize != 1 || desc.SampleDesc.Count != 1) return {};
    return {desc.Width, desc.Height};
}

bool IsZero(const XMFLOAT3& v) {
    return v.x == 0 && v.y == 0 && v.z == 0;
}
// Row-vector perspective, _34 = +1 (LH) or -1 (RH). Positive _43 puts
// the near plane at z_ndc = 1, as in the Community Shaders reverse-Z camera.
float ProjectionAtZero(const XMFLOAT4X4& proj) {
    return proj._33 != 0 ? -proj._34 * proj._43 / proj._33 : 0.0f;
}
float ProjectionAtOne(const XMFLOAT4X4& proj) {
    return proj._34 != proj._33 ? proj._43 / (proj._34 - proj._33) : 0.0f;
}
float ProjectionNearPlane(const XMFLOAT4X4& proj) {
    return proj._43 > 0.f ? ProjectionAtOne(proj) : ProjectionAtZero(proj);
}
float ProjectionFarPlane(const XMFLOAT4X4& proj) {
    return proj._43 > 0.f ? ProjectionAtZero(proj) : ProjectionAtOne(proj);
}
// directionalAmbientTransform rows are the R, G, B channels: colour = scale * dot(row.xyz, n) + row.w.
bool EvaluateDirectionalAmbient(const SkyrimFrameSnapshot& f, XMFLOAT3& up, XMFLOAT3& down,
                                viewer::AmbientRows* matrix = nullptr) {
    const float s = f.directionalAmbientScale != 0 ? f.directionalAmbientScale : 1.0f;
    viewer::AmbientRows t{};
    bool any = false;
    for (size_t c = 0; c < t.size(); ++c) {
        const auto& src = f.directionalAmbientTransform[c];
        const auto& row = t[c] = {s * src.x, s * src.y, s * src.z, src.w};
        if (!(std::isfinite(row.x) && std::isfinite(row.y) && std::isfinite(row.z) && std::isfinite(row.w)))
            return false;
        any |= row.x != 0 || row.y != 0 || row.z != 0 || row.w != 0;
    }
    if (!any)
        return false;
    if (matrix) *matrix = t;
    // Endpoints remain available for diagnostics. The shader clamps after evaluating
    // each surface normal, so a negative -Z endpoint does not bias vertical surfaces.
    auto eval = [&](float nz) {
        return XMFLOAT3{std::max(0.0f, t[0].z * nz + t[0].w), std::max(0.0f, t[1].z * nz + t[1].w),
                        std::max(0.0f, t[2].z * nz + t[2].w)};
    };
    up = eval(1.0f);
    down = eval(-1.0f);
    return true;
}
bool SmallCard(ID3D11Device* device) {
    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi;
    Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC desc{};
    return device && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dxgi))) && SUCCEEDED(dxgi->GetAdapter(&adapter)) &&
           SUCCEEDED(adapter->GetDesc(&desc)) && desc.DedicatedVideoMemory && desc.DedicatedVideoMemory <= (8ull << 30);
}

// Process private bytes / working set in MB (SkyrimSE.exe RAM telemetry).
std::pair<double, double> ProcessMemoryMB() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
        return {0.0, 0.0};
    return {static_cast<double>(pmc.PrivateUsage) / 1048576.0, static_cast<double>(pmc.WorkingSetSize) / 1048576.0};
}
std::string V3(const XMFLOAT3& v) {
    char b[96];
    std::snprintf(b, sizeof(b), "(%.3f, %.3f, %.3f)", v.x, v.y, v.z);
    return b;
}
std::string M44(const XMFLOAT4X4& m) {
    std::string s;
    for (int r = 0; r < 4; ++r) {
        char b[128];
        std::snprintf(b, sizeof(b), "%s[%.6g %.6g %.6g %.6g]", r ? " " : "", m.m[r][0], m.m[r][1], m.m[r][2], m.m[r][3]);
        s += b;
    }
    return s;
}
void LogFrameDiagnostic(const SkyrimFrameSnapshot& f, const viewer::ExternalRenderParams& p, bool reflection) {
    const auto eyeRel = viewer::D3D11NaniteRenderer::EyeFromViewProj(f.viewProjMat);
    spdlog::info("==== SkyrimNanite first {} frame diagnostic (frame {}) ====",
                 reflection ? "REFLECTION" : (f.isWorldMap ? "WORLD MAP" : "MAIN exterior"), f.frameNumber);
    spdlog::info("  world={:08X} screen={}x{} rt={}x{} viewport=({}, {}, {}x{}, z {}..{}) drs={}x{}", f.worldspaceFormId,
                 f.screenWidth, f.screenHeight, f.rtWidth, f.rtHeight, f.viewport.TopLeftX, f.viewport.TopLeftY,
                 f.viewport.Width, f.viewport.Height, f.viewport.MinDepth, f.viewport.MaxDepth, f.drsScaleX,
                 f.drsScaleY);
    spdlog::info("  boundViewports={} viewportSynthesized={} worldMaxDepth={:.10g}", f.boundViewportCount,
                 f.viewportSynthesized, f.worldMaxDepth);
    spdlog::info("  viewNear={} viewFar={} projNear={:.4f} projFar={:.1f} (proj _33={:.9f} _43={:.6f}) -> private "
                 "RevZ zNear={} zFar={} projY={}",
                 f.viewNear, f.viewFar, ProjectionNearPlane(f.projMat), ProjectionFarPlane(f.projMat), f.projMat._33,
                 f.projMat._43, p.zNear, p.zFar, p.projY);
    spdlog::info("  posAdjust={} prevPosAdjust={} eyeRelFromViewProj={} cameraWorldPos={}", V3(f.posAdjust),
                 V3(f.prevPosAdjust), V3(eyeRel), V3(p.cameraWorldPos));
    if (!reflection)
        spdlog::info("  LOD water plane available={} height={} repair={}", p.lodWaterHeight.has_value(),
                     p.lodWaterHeight.value_or(0.f), p.repairWaterHorizon);
    spdlog::info("  engineCamera={} (has={}) player={} | cameraWorldPos-engineCamera={}", V3(f.engineCameraPos),
                 f.hasEngineCamera, V3(f.playerPos),
                 V3({p.cameraWorldPos.x - f.engineCameraPos.x, p.cameraWorldPos.y - f.engineCameraPos.y,
                     p.cameraWorldPos.z - f.engineCameraPos.z}));
    spdlog::info("  viewMat     {}", M44(f.viewMat));
    spdlog::info("  projMat     {}", M44(f.projMat));
    spdlog::info("  viewProj    {}", M44(f.viewProjMat));
    spdlog::info("  viewProjUnj {}", M44(f.viewProjUnjittered));
    spdlog::info("  sunDir(engine, light->scene)={} -> shader toward-sun={} sunColor={} sunAmbient={}", V3(f.sunDir),
                 V3(p.sunDir), V3(f.sunColor), V3(f.sunAmbient));
    spdlog::info("  dirAmbient +X={} -X={} +Y={} -Y={} +Z={} -Z={} scale={}", V3(f.directionalAmbient[0][0]),
                 V3(f.directionalAmbient[0][1]), V3(f.directionalAmbient[1][0]), V3(f.directionalAmbient[1][1]),
                 V3(f.directionalAmbient[2][0]), V3(f.directionalAmbient[2][1]), f.directionalAmbientScale);
    {
        XMFLOAT3 up{}, down{};
        const bool engine = EvaluateDirectionalAmbient(f, up, down);
        const auto* t = f.directionalAmbientTransform;
        spdlog::info("  ambientMatrix R=[{:.4f} {:.4f} {:.4f} | {:.4f}] G=[{:.4f} {:.4f} {:.4f} | {:.4f}] B=[{:.4f} "
                     "{:.4f} {:.4f} | {:.4f}] -> engine n=+Z {} n=-Z {} (valid={}) => shader sky={} ground={}",
                     t[0].x, t[0].y, t[0].z, t[0].w, t[1].x, t[1].y, t[1].z, t[1].w, t[2].x, t[2].y, t[2].z, t[2].w,
                     V3(up), V3(down), engine, V3(p.skyAmbient), V3(p.groundAmbient));
    }
    spdlog::info("  fog near={} far={} power={} clamp={} nearColor={} farColor={}", f.fogNear, f.fogFar, f.fogPower,
                 f.fogClamp, V3(f.fogNearColor), V3(f.fogFarColor));
    spdlog::info("  targets main={} normal={} motion={} DSV={} depthSRV={} passRTV={} passDSV={}",
                 static_cast<const void*>(f.mainRTV), static_cast<const void*>(f.normalRTV),
                 static_cast<const void*>(f.motionRTV), static_cast<const void*>(f.mainDSV),
                 static_cast<const void*>(f.depthSRV), static_cast<const void*>(f.passRTV),
                 static_cast<const void*>(f.passDSV));
    spdlog::info("  activeCells excluded={} isWaterReflection={} hasPlane={} plane=({}, {}, {}, {}) debugMode={} "
                 "suppressed obj/tree={}/{} culled obj/tree={}/{} errorPx={} hiZ={}",
                 f.activeCells ? f.activeCells->excludedCount : 0u, reflection, f.hasWaterReflectPlane,
                 f.waterReflectPlane.x, f.waterReflectPlane.y, f.waterReflectPlane.z, f.waterReflectPlane.w,
                 f.settings.debugMode, f.suppressedObjects, f.suppressedTrees, f.culledObjectLOD, f.culledTreeLOD,
                 f.isWorldMap ? ResolveMapErrorThresholdPx(f.settings.errorThresholdPx) : f.settings.errorThresholdPx,
                 f.settings.enableHiZ);
}
} // namespace

GameSurface GameSurface::Inspect(ID3D11RenderTargetView* view, const void* texture) {
    if (!view || !texture) return {};
    D3D11_RENDER_TARGET_VIEW_DESC desc{};
    view->GetDesc(&desc);
    if (desc.ViewDimension != D3D11_RTV_DIMENSION_TEXTURE2D || desc.Texture2D.MipSlice) return {};
    return ViewSize(view, texture);
}

GameSurface GameSurface::Inspect(ID3D11DepthStencilView* view, const void* texture) {
    if (!view || !texture) return {};
    D3D11_DEPTH_STENCIL_VIEW_DESC desc{};
    view->GetDesc(&desc);
    if (desc.ViewDimension != D3D11_DSV_DIMENSION_TEXTURE2D || desc.Texture2D.MipSlice ||
        (desc.Flags & D3D11_DSV_READ_ONLY_DEPTH)) return {};
    return ViewSize(view, texture);
}

GameSurface GameSurface::Inspect(ID3D11ShaderResourceView* view, const void* texture) {
    if (!view || !texture) return {};
    D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
    view->GetDesc(&desc);
    if (desc.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D || desc.Texture2D.MostDetailedMip) return {};
    return ViewSize(view, texture);
}

bool GameSurface::Contains(const D3D11_VIEWPORT& v) const noexcept {
    return v.TopLeftX >= 0 && v.TopLeftY >= 0 && v.Width >= 1 && v.Height >= 1 &&
           v.TopLeftX + v.Width <= width && v.TopLeftY + v.Height <= height &&
           v.MinDepth >= 0 && v.MinDepth < v.MaxDepth && v.MaxDepth <= 1;
}

struct NaniteRuntimeBackend::ExteriorUpload {
    static constexpr std::array kRequiredTopFiles{"world.ssrc", "world.swld", "world.sman", "diffuse.satl"};
    static constexpr std::array kOptionalTopFiles{"build.json", "world.spar", "world.smtl", "normal.satl",
                                                  "grass.sgrs", "grass.slod", "terrain.sthf", "mountains.sthf",
                                                  "world.semi", "world.sani", "world.sfx", "world.land", "land.satl", "world.slit",
                                                  "city-buildings.txt"};
    // A season folder takes most of its texture slices from the world's own files.
    static constexpr std::array kSharedTopFiles{"diffuse.satl", "normal.satl"};
    static constexpr std::array kTerrainFiles{"world.svt", "world.svm", "terrain-diffuse.satl", "terrain-normal.satl"};

    explicit ExteriorUpload(UploadSettings s) : settings(s) {}
    std::uint32_t worldId{};
    std::string season;
    std::filesystem::path dir;
    UploadSettings settings;
    std::uint64_t order{};
    std::shared_ptr<const viewer::DiskBackingStore> disk;
    std::shared_ptr<const world::ParentCatalog> catalog;
    std::shared_ptr<const world::EmittanceCatalog> emittance;
    std::shared_ptr<const NativeLodTileCoverage> tileCoverage;
    std::shared_ptr<const pipeline::ProfileSources> sources;
    std::vector<pipeline::ProfileSources::Entry> files;

    // Per-pass lighting, grass range, visibility and material settings are
    // reapplied independently. These settings affect the upload itself.
    bool Matches(std::uint32_t id, std::string_view wanted, const Config& cfg, bool streamedMaterialsAtStart,
                 bool streamedMaterialsEffective, bool smallCard) const {
        return worldId == id && season == wanted && cfg.diskBackedStreaming &&
               settings == UploadSettings(cfg, streamedMaterialsAtStart, streamedMaterialsEffective, smallCard);
    }

    bool UsesTerrain() const noexcept { return settings.virtualTerrain && worldId == 0x3cu; }
    std::size_t TopFileCount() const noexcept {
        return kRequiredTopFiles.size() + kOptionalTopFiles.size() + kSharedTopFiles.size() +
            (UsesTerrain() ? kTerrainFiles.size() : 0);
    }
    std::vector<pipeline::ProfileSources::Entry> IdentifyTopFiles() const {
        std::vector<pipeline::ProfileSources::Entry> result;
        result.reserve(TopFileCount());
        for (auto name : kRequiredTopFiles)
            result.push_back(pipeline::IdentifyProfileFile(name, dir / name));
        for (auto name : kOptionalTopFiles)
            result.push_back(pipeline::IdentifyProfileFile(name, dir / name, true));
        for (auto name : kSharedTopFiles)
            result.push_back(pipeline::IdentifyProfileFile(std::string("shared-") + name, dir.parent_path() / name, true));
        if (UsesTerrain())
            for (auto name : kTerrainFiles) result.push_back(pipeline::IdentifyProfileFile(name, dir / name, true));
        return result;
    }

    // Run on the loader. world.ssrc binds the input table to
    // SWLD, SMAN, SPAR and SMTL. Also check the actual output files used by
    // this upload, including the deferred geometry that may still be read.
    std::vector<pipeline::ProfileSources::Entry> IdentifyFiles(std::stop_token stop, bool comparing) const {
        auto result = IdentifyTopFiles();
        result.reserve(TopFileCount() + disk->files.size());
        // A rebuilt SMAN can legitimately omit an old file. A missing
        // comparison entry forces a fresh load of the current manifest.
        auto meshes = pipeline::IdentifyCookedMeshes(disk->files, comparing, stop);
        if (stop.stop_requested()) return {};
        result.append_range(std::views::as_rvalue(meshes));
        return result;
    }

    std::vector<pipeline::ProfileSources::Entry> Snapshot(
        std::stop_token stop, std::uint64_t started, bool comparing = false) const {
        std::vector<pipeline::ProfileSources::Entry> result;
        try {
            result = IdentifyFiles(stop, comparing);
        } catch (const std::runtime_error& e) {
            // Identity support is an extra condition for reuse. A virtual
            // filesystem may allow the normal verified load but lack file IDs.
            spdlog::warn("[ExteriorCache] reuse unavailable: {}", e.what());
            return {};
        }
        // A confirmed write during validation is unsafe even for a cold load.
        for (const auto& entry : result)
            if (entry.changed > started)
                throw std::runtime_error("Exterior cache changed during load: " + entry.path);
        return result;
    }
};

struct NaniteRuntimeBackend::ShadowDagJob {
    std::uint64_t generation{};
    std::vector<snan::ShadowMeshData> meshes;
    std::vector<snan::ShadowInstanceData> instances;
};

struct NaniteRuntimeBackend::PendingShadowDag {
    std::uint64_t generation{};
    viewer::PreparedDagScenePtr prepared;
    std::size_t meshCount{};
    std::size_t cacheHits{};
    double buildMs{};
};

NaniteRuntimeBackend::NaniteRuntimeBackend(std::filesystem::path dataDir, std::filesystem::path captureDir)
    : dataDir_(std::move(dataDir)), captureDir_(std::move(captureDir)) {}

NaniteRuntimeBackend::~NaniteRuntimeBackend() {
    photoSources_.Shutdown();
    ShutdownShadowDagWorker();
    StopLoaders();
    shadowBatcher_.Shutdown();
    renderer_.Shutdown();
}

std::filesystem::path NaniteRuntimeBackend::CacheDirectory(const std::filesystem::path& dataDir, std::uint32_t id) {
    char hex[16];
    std::snprintf(hex, sizeof(hex), "%08X", id);
    return dataDir / "Cache" / hex;
}

std::filesystem::path NaniteRuntimeBackend::WorldDirectory(std::uint32_t id) const {
    const auto dir = CacheDirectory(dataDir_, id);
    return cacheRoot_.empty() ? dir : cacheRoot_ / dir.filename();
}

std::filesystem::path NaniteRuntimeBackend::SeasonDirectory(std::uint32_t id) const {
    const auto dir = WorldDirectory(id);
    return season_.empty() ? dir : dir / season_;
}

// Both parent-world discovery and the loader can be the first to notice an
// incomplete package. A world without any cached geometry is normal.
static bool HasWorldFiles(const std::filesystem::path& dir, std::uint32_t id) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dir / "world.swld", ec) ||
        !std::filesystem::is_regular_file(dir / "world.sman", ec)) return false;
    const auto file = dir / "diffuse.satl";
    const bool regular = std::filesystem::is_regular_file(file, ec);
    if (regular && std::filesystem::file_size(file, ec) > 0 && !ec) return true;
    spdlog::error("[Error] {:08X} Cannot use diffuse.satl ({}). Rebuild the cache. Keeping vanilla LOD.",
                  id, ec ? ec.message() : regular ? "empty" : "missing or not a file");
    return false;
}

bool NaniteRuntimeBackend::HasWorld(std::uint32_t id) const {
    return HasWorldFiles(WorldDirectory(id), id);
}

void NaniteRuntimeBackend::OnGridWorldChanged() {
    renderer_.InvalidateExternalHistory();
    handoff_ = {};
    resumedReady_ = IsDatasetReady();
    lastReflectionSucceeded_ = true;
    firstPublicFrame_ = renderer_.NextFrameIndex();
    spdlog::info("[ParentLOD] retained dataset={:08X} uploaded={:08X} ready={} uploads={}",
                 requestedWorld_, uploadedWorld_, resumedReady_, completedUploads_);
}

std::string NaniteRuntimeBackend::CachedSeasons(std::uint32_t id) const {
    const auto dir = WorldDirectory(id);
    std::string result;
    std::error_code ec;
    for (unsigned season = SeasonTracker::Winter; season <= SeasonTracker::Autumn; ++season) {
        const auto folder = SeasonTracker::Folder(season);
        if (!std::filesystem::is_regular_file(dir / folder / "world.swld", ec)) continue;
        if (!result.empty()) result += ", ";
        result += folder;
    }
    return result;
}

bool NaniteRuntimeBackend::SetSeason(std::uint32_t id, std::string_view season) {
    std::error_code ec;
    const auto dir = WorldDirectory(id);
    const bool baked = !season.empty() && std::filesystem::is_regular_file(dir / season / "world.swld", ec);
    seasonNotice_.clear();
    if (!season.empty()) {
        spdlog::info("[Seasons] {:08X} {}: {}", id, season, baked ? "has its own data" : "uses the usual world");
        // AutoCook only makes season folders for Tamriel. Other worlds normally have none.
        if (id == 0x3c && (baked || std::filesystem::is_regular_file(dir / "world.swld", ec))) {
            const auto data = dataDir_.parent_path().parent_path().parent_path();
            seasonNotice_ = autocook::SeasonNotice(data, dir, season, baked);
            if (!seasonNotice_.empty()) spdlog::warn("[Seasons] {}", seasonNotice_);
        }
    }
    const std::string next(baked ? season : std::string_view{});
    return std::exchange(season_, next) != next;
}

viewer::ExternalRenderParams NaniteRuntimeBackend::MakeRenderParams(const SkyrimFrameSnapshot& f, bool reflection) {
    viewer::ExternalRenderParams p;
    const bool worldMap = !reflection && !f.isWaterReflectionPass && f.isWorldMap;
    p.isWorldMap = worldMap;
    p.eyeIndex = f.eyeIndex;
    p.mainRTV = f.mainRTV;
    p.normalRTV = f.normalRTV;
    p.motionRTV = f.motionRTV;
    p.skyrimDSV = f.mainDSV;
    if (!reflection && f.settings.syncMainCopies) {
        p.mainCopyRTV = f.mainCopyRTV;
        p.mainCopyDSV = f.mainCopyDSV;
        p.postZCopyDSV = f.postZCopyDSV;
        if (!worldMap) p.lodWaterHeight = f.lodWaterHeight;
    }
    p.repairWaterHorizon = !worldMap && f.settings.repairWaterHorizon && p.postZCopyDSV && p.skyrimDSV && f.depthSRV &&
                           f.settings.UsesLitView();
    p.sceneDepthHiZ = !worldMap && f.settings.sceneDepthHiZ && !reflection && !f.isWaterReflectionPass && f.depthSRV;
    p.blendNearFog = !worldMap && f.blendNearFog && p.repairWaterHorizon && !reflection;
    p.terrainShadows = !worldMap && f.settings.terrainShadows;
    p.preserveNativeDepthTies = !worldMap && f.settings.preserveNativeDepthTies && !reflection && !f.isWaterReflectionPass &&
                                f.settings.syncMainCopies && f.settings.UsesLitView() && f.settings.distantRenderScale == 1.f &&
                                p.mainRTV && p.skyrimDSV && f.mainColorSRV && f.depthSRV &&
                                p.mainCopyRTV && p.mainCopyDSV && p.postZCopyDSV;
    const bool mainLit = !reflection && !f.isWaterReflectionPass && f.settings.UsesLitView();
    p.nativeDetail = !worldMap && mainLit && f.settings.nativeDetail;
    p.wideDetail = !worldMap && mainLit && f.settings.wideDetail;
    p.predictiveStreaming = !worldMap && mainLit && f.settings.predictiveStreaming;
    p.groundShadows = !worldMap && mainLit && f.settings.groundShadows;
    p.distantSunShadows = !worldMap && (p.groundShadows || (mainLit && f.settings.distantSunShadows));
    p.parentLod = !worldMap && f.parentLod;
    p.shadowOverlap = !worldMap && !f.parentLod && p.distantSunShadows && f.settings.shadowOverlap;
    p.reuseGrass = !worldMap && !f.parentLod && mainLit && f.settings.reuseDistantGrass && !f.settings.benchmarkRun && !f.settings.captureFrame;
    p.staticLights = !worldMap && mainLit && f.settings.staticLights;
    p.surfaceMasks = p.nativeDetail && f.settings.surfaceMasks;
    if (!worldMap && mainLit && f.depthSRV) {
        p.screenShadow = f.screenShadow;
        p.screenOcclusion = f.screenOcclusion;
        p.enbShadingActive = f.enbShadingActive;
    }
    if (p.groundShadows) p.skyCover = f.skyCover;
    p.landSurface = !worldMap && mainLit && f.settings.landSurface;
    if (!worldMap && f.settings.virtualTerrain && mainLit && !f.fullGeometry && !f.parentLod &&
        f.worldspaceFormId == 0x3cu && f.settings.distantRenderScale == 1.f && f.virtualTerrainGrid) {
        p.virtualTerrainGrid = f.virtualTerrainGrid;
        p.virtualTerrainEnb = f.virtualTerrainEnb && f.settings.enbLighting && !f.communityShaders && !f.nativeLighting;
        p.landSurface = false;
    }
    p.smoothCellHandoff = !worldMap && !f.parentLod && mainLit && f.settings.smoothCellHandoff && p.repairWaterHorizon &&
        f.settings.syncMainCopies && f.settings.distantRenderScale == 1.f;
    // The full-screen resolve matches one private pixel to one host pixel.
    if (mainLit && !f.fullGeometry && f.settings.distantRenderScale == 1.f && f.communityShaders)
        p.nativeLighting = f.nativeLighting;
    p.csSnowCover = f.settings.csSnowCover;
    if (p.nativeLighting) p.smoothCellHandoff = p.landSurface = p.preserveNativeDepthTies = false;
    if (!worldMap && !f.parentLod && p.groundShadows && f.settings.objectHandoff && f.settings.shadowRangeHandoff && !p.nativeLighting)
        p.nativeShadowRange = f.nativeShadowRange;
    p.mainFrameNumber = f.frameNumber;
    if (!worldMap && !f.parentLod && mainLit && f.settings.objectHandoff && !f.fullGeometry)
        p.objectHandoff = f.objectHandoff;
    if (!worldMap && !f.parentLod && mainLit && !f.fullGeometry && !f.settings.stereo && !f.activeCellWhitelistForms.empty()) {
        p.activeCellWhitelistForms = f.activeCellWhitelistForms;
        if (f.nativeNearShadows && f.nativeNearShadows->active)
            p.nativeNearShadows = f.nativeNearShadows;
    }
    if (!worldMap && p.nativeShadowRange > 0.f && !f.fullGeometry) p.objectDissolve = f.objectDissolve, p.dissolveWeight = f.dissolveWeight;
    const bool inspect = f.settings.debugMode && !reflection && !f.isWaterReflectionPass;
    if (p.smoothCellHandoff || p.distantSunShadows || (inspect && f.settings.debugSplitSweep))
        p.mainFrameSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    p.mainColorSRV = (p.preserveNativeDepthTies || p.smoothCellHandoff) ? f.mainColorSRV : nullptr;
    p.skyrimDepthSRV = (p.repairWaterHorizon || p.sceneDepthHiZ || p.preserveNativeDepthTies || p.screenShadow > 0.f || p.screenOcclusion > 0.f || p.nativeNearShadows != nullptr) ? f.depthSRV : nullptr;
    p.passRTV = f.passRTV;
    p.passDSV = f.passDSV;
    p.viewport = f.viewport;
    p.rtWidth = f.rtWidth ? f.rtWidth : f.screenWidth;
    p.rtHeight = f.rtHeight ? f.rtHeight : f.screenHeight;

    p.viewProj = f.viewProjMat;
    const bool reverse = f.ReversedSceneDepth();
    const bool standard = f.projMat._33 > 1.f && f.projMat._33 < 1.01f && f.projMat._43 < 0.f;
    // CS remaps the requested LESS_EQUAL state on its reversed scene DSVs.
    // The unhooked viewer and replay path have to bind GREATER_EQUAL directly.
    p.hostRemapsDepthTest = f.communityShaders && reverse;
    // The composite writes SV_Depth explicitly, so the rasterizer won't
    // apply the original viewport's depth transform for us. Fold it into
    // the native projection used for both depth writes and scene Hi-Z.
    // ToReverseZ replaces this column entirely for the private surface.
    if (!reflection && !f.isWaterReflectionPass && f.worldMaxDepth < 1.f &&
        WorldDrawTargets::SupportedDepth(f.worldMaxDepth) && f.projMat._34 == 1.f &&
        (standard || reverse) && f.projMat._44 == 0.f) {
        // RSGetViewports returns the canonical range [0, M]. CS actually
        // rasterizes the reversed camera into [1-M, 1]. The offset multiplies W.
        const float offset = reverse ? 1.f - f.worldMaxDepth : 0.f;
        for (auto& row : p.viewProj.m)
            row[2] = row[2] * f.worldMaxDepth + row[3] * offset;
    }
    p.viewProjUnjittered = f.viewProjUnjittered;
    p.prevViewProj = f.prevViewProjUnjittered;
    p.prevViewProjUnjittered = f.prevViewProjUnjittered;
    p.view = f.viewMat;
    p.posAdjust = f.posAdjust;
    p.prevPosAdjust = f.prevPosAdjust;
    // Skyrim's matrices are camera-relative: recover the (possibly mirrored) eye from the matrix itself so LOD
    // distances and normal-cone culling also use the reflected eye in water reflection passes.
    const auto eye = viewer::D3D11NaniteRenderer::EyeFromViewProj(f.viewProjMat);
    p.cameraWorldPos = {eye.x + f.posAdjust.x, eye.y + f.posAdjust.y, eye.z + f.posAdjust.z};
    p.projY = f.projMat._22 != 0 ? std::abs(f.projMat._22) : 1.0f;
    // RendererShadowState::viewNear reads 0 on LoreRim AE 1.6.1170: fall back to the projection's own near plane.
    const float projNear = ProjectionNearPlane(f.projMat);
    const float projFar = ProjectionFarPlane(f.projMat);
    if (worldMap) {
        const auto planes = ResolveMapDepthPlanes(f.viewNear, f.viewFar, projNear, projFar);
        p.zNear = planes.zNear;
        p.zFar = planes.zFar;
    } else {
        p.zNear = f.viewNear > 0 ? f.viewNear : (projNear > 0.1f && projNear < 1000.0f ? projNear : 15.0f);
        // Private Reverse-Z range: at least Skyrim's far plane, never shorter than 1M units.
        p.zFar = std::max(f.viewFar, 1000000.0f);
    }

    // NiDirectionalLight::GetWorldDirection points from the sun into the scene; the shader wants "towards the sun".
    p.sunDir = {-f.sunDir.x, -f.sunDir.y, -f.sunDir.z};
    if (IsZero(p.sunDir))
        p.sunDir = {0, 0, 1};
    p.sunColor = f.sunColor;
    p.skyAmbient = f.directionalAmbient[2][0];    // DALC "Z+" slot
    p.groundAmbient = f.directionalAmbient[2][1]; // DALC "Z-" slot
    // The engine's own DirectionalAmbient matrix (what BSLightingShader evaluates as M * float4(n, 1)) settles which
    // colour lights up- and down-facing surfaces, independent of how the DALC slots are named.
    XMFLOAT3 up, down;
    viewer::AmbientRows matrix{};
    if (EvaluateDirectionalAmbient(f, up, down, &matrix)) {
        p.ambientMatrix = matrix;
        p.skyAmbient = up;
        p.groundAmbient = down;
    }
    if (!p.ambientMatrix && IsZero(p.skyAmbient) && IsZero(p.groundAmbient))
        p.skyAmbient = p.groundAmbient = f.sunAmbient;
    p.fogNearColor = f.fogNearColor;
    p.fogFarColor = f.fogFarColor;
    p.fogNear = f.fogNear;
    p.fogFar = f.fogFar;
    p.fogPower = f.fogPower > 0 ? f.fogPower : 1.0f;
    p.fogClamp = f.fogClamp > 0 ? f.fogClamp : 1.0f;
    const float glowFactor = f.settings.UsesLitView()
        ? SkyrimFrameSnapshot::ComputeWindowGlowFactor(f.gameHour) : 0.0f;
    const float glowStrength = 1.90f * glowFactor * std::clamp(f.windowGlowScale, 0.0f, 2.0f);
    p.windowGlowColor = { 1.00f * glowStrength, 0.58f * glowStrength, 0.20f * glowStrength };

    p.isWaterReflection = reflection;
    p.hasClipPlane = reflection && f.hasWaterReflectPlane &&
                     water::NormalizeClipPlane(f.waterReflectPlane, p.clipPlane);
    if (!p.hasClipPlane)
        p.clipPlane = {};
    if (worldMap) {
        // The 3D World Map renders the whole worldspace with no active-cell cutout.
        static const ActiveCellMask kAllVisibleCells{};
        p.cellVisibleBitmask = kAllVisibleCells.cellVisibleBitmask;
    } else {
        if (f.activeCells)
            p.cellVisibleBitmask = f.activeCells->cellVisibleBitmask;
        if (f.grassActiveCells)
            p.grassCellVisibleBitmask = f.grassActiveCells->cellVisibleBitmask;
        if (!reflection) p.grassLeaving = f.grassLeaving;
    }

    p.enableHiZ = f.settings.enableHiZ;
    p.softwareRaster = f.settings.softwareRaster;
    p.softwareRasterMasked = f.settings.softwareRasterMasked;
    p.forceSm5Raster = f.settings.forceSm5Raster;
    p.unifiedVisBuffer = f.settings.unifiedVisBuffer && !worldMap;
    p.streamedMaterials = f.settings.streamedMaterials && !worldMap;
    p.gpuBvhCull = f.settings.gpuBvhCull && !worldMap;
    p.gpuBvhMinClusters = f.settings.gpuBvhMinClusters;
    p.naniteShadowLod = f.settings.naniteShadowLod;
    p.naniteShadowErrorTexels = f.settings.naniteShadowErrorTexels;
    p.enableBackfaceCone = true;
    p.errorThresholdPx = worldMap ? ResolveMapErrorThresholdPx(f.settings.errorThresholdPx) : f.settings.errorThresholdPx;
    p.distantRenderScale = f.settings.distantRenderScale;
    static_assert(Config::debugModeCount == unsigned(viewer::DebugMode::Triangles) + 1);
    if (inspect) {
        p.debugSplit = f.settings.DebugPosition(p.mainFrameSeconds);
        if (p.debugSplit < 1.f) {
            p.debugMode = f.settings.debugMode < Config::debugModeCount
                ? static_cast<viewer::DebugMode>(f.settings.debugMode) : viewer::DebugMode::Wireframe;
            p.inspectAtPresent = true;
            p.debugSplitFeatherPx = f.settings.debugSplitFeatherPx;
            p.skyrimDepthSRV = f.depthSRV;
        }
    }
    p.enableGrass = f.settings.enableDistantGrass && !reflection && !worldMap;
    p.enableDistantFx = f.settings.enableDistantFx && !worldMap;
    p.fullGeometry = !reflection && !worldMap && f.fullGeometry;
    p.finerNeedles = !reflection && !worldMap && f.finerNeedles;
    return p;
}

std::string PluginName(std::string_view name) {
    const auto size = static_cast<int>(name.size());
    // Text in a Windows code page is almost never valid UTF-8, plain ASCII always is.
    if (size && !::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name.data(), size, nullptr, 0)) {
        std::wstring wide(static_cast<std::size_t>(::MultiByteToWideChar(CP_ACP, 0, name.data(), size, nullptr, 0)), L'\0');
        ::MultiByteToWideChar(CP_ACP, 0, name.data(), size, wide.data(), static_cast<int>(wide.size()));
        if (!wide.empty()) return world::NormalizeVirtualPath(autocook::Utf8(wide));
    }
    return world::NormalizeVirtualPath(name);
}

void LightingFallback::Update(const Config& settings, bool lightingLoaded) {
    lightingLoaded_ = lightingLoaded;
    fixed_ = !CommunityShaders()                    ? Reason::None
             : !settings.nativeLighting             ? host_.enb ? Reason::WithEnb : Reason::Setting
             : !lightingLoaded                      ? Reason::Unavailable
             : !host_.hooked                        ? Reason::NoHook
             : settings.distantRenderScale != 1.f   ? Reason::RenderScale
             : unresolved_ >= maxUnresolved         ? Reason::Unresolved
                                                    : Reason::None;
}

void LightingFallback::Drawn(std::uint64_t frame) {
    drawnFrame_ = frame;
    missed_ = unresolved_ = 0;
}

void LightingFallback::Missed(std::uint64_t frame, Reason reason) {
    // The game can finish several world passes in a frame. One good one is enough, and the first bad one tells why.
    if (reason == Reason::None || !CommunityShaders() || drawnFrame_ == frame || missedFrame_ == frame) return;
    missedFrame_ = frame;
    missedReason_ = reason;
    if (missed_ < maxMissed) ++missed_;
}

LightingFallback::Reason LightingFallback::TakeReport() {
    const auto reason = Current();
    const auto bit = 1u << static_cast<unsigned>(reason);
    if (reason == Reason::None || (reported_ & bit)) return Reason::None;
    reported_ |= bit;
    return reason;
}

std::string LightingFallback::Describe(Reason reason, std::string_view error) {
    switch (reason) {
    case Reason::None: return {};
    case Reason::WithEnb: return "ENB and Community Shaders are both running. Use only one of them.";
    case Reason::Setting: return "NativeLighting is off, and the built-in lighting is far too bright under Community Shaders.";
    case Reason::Unavailable: {
        // It is loaded once, with the game, and only if the setting was on then.
        if (error.empty()) return "Restart the game to use the lighting of Community Shaders.";
        // A compiler lists every error on its own line.
        error = error.substr(0, std::min<std::size_t>(error.find_first_of("\r\n"), 240));
        return std::format("The lighting of the installed Community Shaders could not be used: {}", error);
    }
    case Reason::NoHook: return "Community Shaders did not start its lighting pass, or another mod replaced it. SkyrimNanite.log has the details.";
    case Reason::RenderScale: return "DistantRenderScale has to be 1 under Community Shaders.";
    case Reason::Unresolved: return "The surfaces for the lighting of Community Shaders could not be drawn.";
    case Reason::Pass: return "Community Shaders is switched off, or its lighting pass has an unknown layout.";
    case Reason::DepthRange: return "The depth range of the game's own picture was not recognised.";
    }
    return {};
}

void NaniteRuntimeBackend::OnDeviceReady(ID3D11Device* device, ID3D11DeviceContext* context, const Config& settings) try {
    viewer::RendererConfig cfg;
    cfg.compactWorkBuffers = settings.compactWorkBuffers || settings.doubleTriangleCapacity;
    cfg.unifiedVisBuffer = settings.unifiedVisBuffer;
    if (settings.doubleTriangleCapacity) cfg.visibleTriangleCapacity *= 2u;
    cfg.streamedMaterials = settings.streamedMaterials;
    cfg.materialStreamPoolMB = settings.materialStreamPoolMB;
    cfg.materialStreamBudgetMBPerFrame = settings.materialStreamBudgetMBPerFrame;
    cfg.gpuBvhCull = settings.gpuBvhCull;
    cfg.gpuBvhMinClusters = settings.gpuBvhMinClusters;
    cfg.compactStreamingPool = !settings.stereo && settings.compactStreamingPool;
    cfg.naniteBitstreamCompression = !settings.stereo && settings.naniteBitstreamCompression;
    cfg.compressedVramPool = !settings.stereo && settings.compressedVramPool;
    cfg.decodedCacheMB = std::clamp(settings.decodedCacheMB, 8u, 256u);
    cfg.stereoFeedback = settings.stereo;
    cfg.reuseGrass = settings.reuseDistantGrass;
    cfg.prewarmWpoCutoff = settings.treeSway && settings.treeSwayDisableDistance > 0.0f;
    cfg.collectGrassStats = false; // the plugin only consumes asynchronous timings and CPU window metadata
    cfg.nonblockingReadback = true;
    cfg.width = 1920; // resized to Skyrim's kMAIN on the first pass
    cfg.height = 1080;
    std::string error;
    const auto shaders = dataDir_ / "Shaders";
    nativeLightingError_.clear();
    streamedMaterialsAtStart_ = settings.streamedMaterials;
    bitstreamCompressionAtStart_ = !settings.stereo && settings.naniteBitstreamCompression;
    compressedVramPoolAtStart_ = !settings.stereo && settings.compressedVramPool;
    smallCard_ = SmallCard(device);
    initialized_ = renderer_.InitializeExternal(device, context, cfg, shaders, &error);
    if (initialized_) {
        spdlog::info("Nanite renderer ready on {} (shaders {}, unifiedVisBuffer={}, streamedMaterials={}, matPoolMB={}, matBudgetMB={}, gpuBvhCull={}, gpuBvhMinClusters={}, compactStreamingPool={}, bitstreamCompressionReq={}, bitstreamShaderReady={}, snanV2FormatReq={}, compressedVramPoolReq={}, decodedCacheMB={})",
                     renderer_.AdapterName(), autocook::Utf8(shaders),
                     cfg.unifiedVisBuffer, cfg.streamedMaterials,
                     cfg.materialStreamPoolMB, cfg.materialStreamBudgetMBPerFrame,
                     cfg.gpuBvhCull, cfg.gpuBvhMinClusters, cfg.compactStreamingPool,
                     cfg.naniteBitstreamCompression, renderer_.HasBitstreamDecodeShader(),
                     !settings.stereo && settings.snanV2Format, cfg.compressedVramPool, cfg.decodedCacheMB);
        if (!settings.stereo && settings.snanV2Format) {
            spdlog::info("[SnanV2Format] SnanV2Format=true active: preferring meshes_v2/*.snan2 when present (fallback to .snan v1).");
        }
    } else
        spdlog::error("Nanite renderer initialization failed: {}", nativeLightingError_ = error.empty() ? "unknown error" : error);
    if (initialized_ && settings.nativeLighting) {
        // <Data>/SKSE/Plugins/SkyrimNanite holds this plugin's files. The renderer keeps its own in <Data>/Shaders.
        error.clear();
        const auto host = dataDir_.parent_path().parent_path().parent_path() / "Shaders";
        if (renderer_.LoadNativeLighting(dataDir_, host, &error, settings.virtualTerrain, settings.stereo)) {
            if (!error.empty())
                spdlog::warn("[NativeLighting] ready (degraded, snowCover={}): {}", renderer_.NativeSnowCoverCompiled(), error);
            else
                spdlog::info("[NativeLighting] ready (snowCover={})", renderer_.NativeSnowCoverCompiled());
        } else {
            spdlog::warn("[NativeLighting] unavailable: {}", nativeLightingError_ = error.empty() ? "unknown error" : error);
        }
    }
    std::string shadowError;
    shadowInitialized_ = shadowBatcher_.Initialize(device, context, shaders, &shadowError);
    sunDagErrLogged_ = false;
    {
        std::scoped_lock lock(shadowDagLock_);
        shadowDevice_ = (initialized_ || shadowInitialized_) ? device : nullptr;
    }
    if (shadowInitialized_) {
        spdlog::info("Stage 3a shadow cascade batcher ready (shaders {})", autocook::Utf8(shaders));
        const bool startupDag = settings.naniteShadowLod || settings.naniteShadowSwRaster ||
                                settings.naniteVsmPageCache || settings.multiViewCull;
        if (startupDag) {
            std::string dagErr;
            if (!shadowBatcher_.PrewarmDagShaders(&dagErr)) {
                spdlog::warn("Stage 3a Cluster-DAG shadow shader prewarm failed: {}", dagErr);
            }
            if ((settings.naniteShadowSwRaster || settings.naniteVsmPageCache) &&
                !shadowBatcher_.PrewarmM2Shaders(settings.naniteShadowSwRaster, settings.naniteVsmPageCache, &dagErr)) {
                spdlog::warn("Stage 3a M2 shadow shader prewarm failed: {}", dagErr);
            }
            if (settings.multiViewCull && !shadowBatcher_.PrewarmMultiViewShaders(&dagErr)) {
                spdlog::warn("Stage 3a M3 multi-view shadow shader prewarm failed: {}", dagErr);
            }
        }
        // Prevent synchronous shader compile / shader-dir disk scans on the render thread during live toggles;
        // OnShadowModeChanged compiles & creates D3D11 shader objects off-thread and PollPendingShadowDag installs them.
        shadowBatcher_.SetAllowSyncM2M3Compile(false);
    } else {
        spdlog::warn("Stage 3a shadow cascade batcher unavailable (vanilla shadows stay active): {}", shadowError);
    }
    if (initialized_ && settings.naniteShadowLod) {
        std::string sunDagErr;
        if (!renderer_.PrewarmSunDagShaders(&sunDagErr)) {
            spdlog::warn("DistantSun Cluster-DAG shader prewarm failed: {}", sunDagErr);
            sunDagErrLogged_ = true;
        }
        shadowDagPrewarmRequested_.store(true, std::memory_order_release);
        shadowDagBlobsPrewarmed_.store(renderer_.HasSunDagShaders(), std::memory_order_release);
    }
    if (initialized_) {
        // Prevent synchronous SW_MASKED and NVAPI 64-bit atomic FXC compilation on the render thread
        // during live toggles and F8 shader reloads; compile off-thread on shadowDagWorker_ instead.
        renderer_.SetAllowSyncSwRasterCompile(false);
        swMaskedAttemptedGen_ = UINT64_MAX;
        swOpaqueNvapiAttemptedGen_ = UINT64_MAX;
        if (settings.softwareRaster && (!settings.forceSm5Raster || settings.softwareRasterMasked)) {
            RequestAsyncSwRasterShaders(!settings.forceSm5Raster, settings.softwareRasterMasked);
        }
    }
    ready_.store(false);
    resumedReady_ = false;
    shadowReady_.store(false);
    requestedWorld_ = uploadedWorld_ = 0;
    requestedEditorId_.clear();
    tileCoverage_.reset();
    upload_.reset();
    parents_.reset();
    handoff_ = {};
    firstPublicFrame_ = 0;
    completedUploads_ = 0;
    lastReflectionSucceeded_ = true;
    hasHiddenFormIds_ = false;
    lastHiddenFormIds_.clear();
    lastParityState_.reset();
    lastTreeWind_ = {0.0f, 0.0f, 0.0f, 0.0f};
    lastCameraWorldPos_ = {0.0f, 0.0f, 0.0f};
    hasLastCameraWorldPos_ = false;
    spdlog::info("[FeatureState] deviceReady init={} {}", initialized_, DescribeFeatureState(settings).Format());
} catch (const std::exception& e) {
    OnShutdown();
    spdlog::error("Renderer setup failed, keeping vanilla LOD: {}", e.what());
}

// ApplyCityBuildings writes "ID path.nif replaced ID path.nif ..." for successful swaps.
// Paths can contain spaces. Ignore retained proxies, supplements and incomplete rows.
static std::vector<SpinReplacement> CityReplacements(std::istream& report) {
    const auto takeModel = [](std::string_view& row) -> std::uint32_t {
        const auto end = row.find(".nif");
        if (end == row.npos || end <= 9 || row[8] != ' ') return 0;
        std::uint32_t id{};
        const auto parsed = std::from_chars(row.data(), row.data() + 8, id, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != row.data() + 8) return 0;
        row.remove_prefix(end + 4);
        return id;
    };
    std::vector<SpinReplacement> pairs;
    for (std::string line; std::getline(report, line);) {
        std::string_view row(line);
        if (row.ends_with('\r')) row.remove_suffix(1);
        const auto proxy = takeModel(row);
        constexpr std::string_view replaced = " replaced";
        if (!proxy || !row.starts_with(replaced)) continue;
        row.remove_prefix(replaced.size());
        const auto start = pairs.size();
        while (!row.empty()) {
            if (row.front() != ' ') break;
            row.remove_prefix(1);
            const auto piece = takeModel(row);
            if (!piece || piece == proxy) {
                pairs.resize(start);
                break;
            }
            pairs.push_back({piece, proxy, true});
        }
        if (!row.empty()) pairs.resize(start);
    }
    return pairs;
}

SpinBindings BindSpins(std::uint32_t world, std::span<const viewer::SceneInstance> placements,
                       std::span<const DynamicLodPlacement> generated, std::istream* cityReport) {
    SpinBindings result;
    // The optional report predates this handoff. Only bind IDs in the active
    // Tamriel scene, and never suppress a child if the proxy itself was kept.
    std::unordered_map<std::uint32_t, bool> present;
    if (world == 0x3c && cityReport) {
        result.replacements = CityReplacements(*cityReport);
        for (const auto& pair : result.replacements) {
            present.emplace(pair.live, false);
            present.emplace(pair.cooked, false);
        }
    }
    // BOS may have selected a different sail mesh. Match the authored REFR
    // transform, before either model starts rotating, never its current phase.
    std::vector<const viewer::SceneInstance*> spins;
    for (const auto& p : placements) {
        if (!present.empty()) {
            if (auto it = present.find(p.formId); it != present.end()) it->second = true;
        }
        if (!p.formId || !p.spin.Active()) continue;
        result.originals.push_back(p.formId);
        if (!generated.empty()) spins.push_back(&p);
    }
    std::erase_if(result.replacements, [&](const auto& pair) {
        return !present.at(pair.cooked) || present.at(pair.live);
    });
    std::ranges::sort(result.originals);
    result.originals.erase(std::unique(result.originals.begin(), result.originals.end()), result.originals.end());
    for (const auto& proxy : generated) {
        if (!proxy.form || proxy.world != world) continue;
        std::uint32_t match{};
        for (const auto* p : spins) {
            const auto& a = p->world;
            const auto& b = proxy.transform;
            if (a._41 != b._41 || a._42 != b._42 || a._43 != b._43) continue;
            // Rotation and scale can round slightly in the game.
            bool aligned = true;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    aligned &= std::abs(a.m[i][j] - b.m[i][j]) <= .001f;
            if (!aligned) continue;
            if (match && match != p->formId) {
                match = 0; // Ambiguous placement. Do not hide either reference.
                break;
            }
            match = p->formId;
        }
        if (match && match != proxy.form) result.replacements.push_back({match, proxy.form});
    }
    std::ranges::sort(result.replacements, {}, &SpinReplacement::cooked);
    return result;
}

void NaniteRuntimeBackend::SetLoadedPlugins(std::vector<std::string> full, std::vector<std::string> light) {
    fullPlugins_ = std::move(full);
    lightPlugins_ = std::move(light);
    spdlog::info("[Sources] Engine slots: {} full, {} light", fullPlugins_.size(), lightPlugins_.size());
}

std::optional<std::uint64_t> NaniteRuntimeBackend::VerifyCacheSources(
    std::uint32_t id, const std::filesystem::path& dir, std::stop_token stop,
    std::shared_ptr<const pipeline::ProfileSources>* outSources) const {
    if (fullPlugins_.empty() && lightPlugins_.empty() && !std::filesystem::exists(dir / "world.ssrc") &&
        !std::filesystem::exists(dir / "build.json"))
        return {};
    const auto start = std::chrono::steady_clock::now();
    auto sources = std::make_shared<pipeline::ProfileSources>(pipeline::LoadProfileSources(dir / "world.ssrc"));
    if (sources->world != id) throw std::runtime_error("world.ssrc targets a different world");
    // Keep the virtual Data path intact for MO2. Resolving it to a physical
    // directory can bypass higher-priority loose files in other enabled mods.
    const auto data = dataDir_.parent_path().parent_path().parent_path();
    try {
        pipeline::CheckLiveSources(*sources, data, fullPlugins_, lightPlugins_, stop, Match());
    } catch (const std::exception& e) {
        if (stale_ && !stop.stop_requested()) stale_(e.what());
        throw;
    }
    if (!stop.stop_requested())
        spdlog::info("[Sources] {:08X} checked {} plugins, {} BSAs, {} virtual assets in {:.1f} ms", id,
                     sources->plugins.size(), sources->archives.size(), sources->assets.size(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    const auto order = sources->loadOrderHash;
    if (outSources) *outSources = std::move(sources);
    return order;
}

std::vector<float> NaniteRuntimeBackend::ReadWaterHeights(std::uint32_t id, const pipeline::ProfileSources& sources,
                                                          std::stop_token stop) const try {
    const auto start = std::chrono::steady_clock::now();
    const auto data = dataDir_.parent_path().parent_path().parent_path();
    std::vector<std::filesystem::path> files;
    files.reserve(sources.plugins.size());
    for (const auto& plugin : sources.plugins)
        files.push_back(data / std::filesystem::path(std::u8string(plugin.path.begin(), plugin.path.end())));
    auto water = ReadCellWaterHeights(files, sources.full, sources.light, id, stop);
    if (stop.stop_requested()) return {};
    spdlog::info("[Water] {:08X} {} cells, {} with their own water height, others {}, {} of {} plugins skipped, {:.1f} ms", id,
                 water.cells, water.own, water.standard, water.skipped, files.size(),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    // The game may load these anyway. Name them, so a player can clean or re-save them in xEdit.
    for (std::size_t i = 0; i < water.problems.size() && i < 8; ++i)
        spdlog::warn("[Water] skipped {}", water.problems[i]);
    return std::move(water.heights);
} catch (const std::exception& e) {
    spdlog::warn("[Water] {:08X} using the sea level only: {}", id, e.what());
    return {};
}

void NaniteRuntimeBackend::ReleaseExterior() {
    resumedReady_ = false;
    uploadedKeepWhitelistFull_ = false;
    lastWasWorldMap_ = false;
    worldMapLogged_ = false;
    worldMapStatsLogged_ = false;
    worldMapFirstGpuFrame_ = 0;
    hasHiddenFormIds_ = false;
    lastHiddenFormIds_.clear();
    lastParityState_.reset();
    lastTreeWind_ = {0.0f, 0.0f, 0.0f, 0.0f};
    lastCameraWorldPos_ = {0.0f, 0.0f, 0.0f};
    hasLastCameraWorldPos_ = false;
    photoSources_.Reset();
    sourceCatalog_.reset();
    spins_ = {};
    upload_.reset();
    tileCoverage_.reset();
    emittance_.reset();
    atlasSlices_.clear();
    if (!initialized_) return;
    renderer_.ClearMaterialStreamCatalog();
    shadowBatcher_.SetDiffuseAtlas(nullptr);
    renderer_.SetDiffuseAtlas(nullptr);
    renderer_.SetNormalAtlas(nullptr);
    renderer_.SetGlowAtlas(nullptr);
    renderer_.ClearFxCatalog();
    renderer_.ClearGrass();
    renderer_.SetLandSurface({});
    renderer_.SetVirtualTerrain({});
    renderer_.SetTerrain({});
    renderer_.SetCellWater({});
    renderer_.ReleaseSceneBuffers();
}

void NaniteRuntimeBackend::OnWorldspaceChanged(std::uint32_t id, const std::string& editorId,
                                               const Config& settings, WorldChange change) {
    spdlog::info("Worldspace {:08X} {}", id, editorId);
    const bool streamedMat = EffectiveStreamedMaterials(settings);
    const bool eligible = initialized_ && settings.enabled && upload_ && !renderer_.StreamingStats().diskReadErrors;
    const bool suspend = change == WorldChange::EnterInterior && !id && eligible && mainPasses_ &&
                         uploadedWorld_ == requestedWorld_ &&
                         upload_->Matches(requestedWorld_, upload_->season, settings, streamedMaterialsAtStart_, streamedMat, smallCard_);
    const bool resume = change == WorldChange::ReturnFromInterior && !requestedWorld_ && id && eligible &&
                        upload_->Matches(id, season_, settings, streamedMaterialsAtStart_, streamedMat, smallCard_);
    if (!resume && !suspend) streamedMaterialsMountFailed_ = false;
    uploadedKeepWhitelistFull_ = false;
    // Invalidate temporal state even when prewarm is disabled. No queued
    // result from the old activation can represent the new camera.
    renderer_.InvalidateExternalHistory();
    handoff_ = {};
    firstPublicFrame_ = renderer_.NextFrameIndex();
    imageTraceId_ = 0;
    ready_.store(false);
    resumedReady_ = false;
    lastReflectionSucceeded_ = true;
    hasHiddenFormIds_ = false;
    lastHiddenFormIds_.clear();
    lastParityState_.reset();
    lastTreeWind_ = {0.0f, 0.0f, 0.0f, 0.0f};
    lastCameraWorldPos_ = {0.0f, 0.0f, 0.0f};
    hasLastCameraWorldPos_ = false;
    uploadedWorld_ = 0;
    parents_.reset();
    tileCoverage_.reset();
    emittance_.reset();
    requestedWorld_ = id;
    requestedEditorId_ = editorId;
    try {
        if (suspend)
            spdlog::info("[ExteriorCache] suspended {:08X} for interior", upload_->worldId);
        else if (!resume)
            ReleaseExterior();
        StartLoad(id, settings, resume ? std::exchange(upload_, {}) : nullptr);
    } catch (const std::exception& e) {
        ReleaseExterior();
        spdlog::error("Cannot start cache load for {:08X}: {}", id, e.what());
    }
}

void NaniteRuntimeBackend::StartLoad(std::uint32_t id, const Config& settings,
                                     std::shared_ptr<const ExteriorUpload> suspended) {
    const auto generation = ++generation_;
    // Cancellation, staged D3D resource release and disk worker teardown must
    // never run under pendingLock_. Only transfer ownership while locked.
    loader_.Cancel();
    std::unique_ptr<Dataset> abandoned;
    {
        std::scoped_lock lock(pendingLock_);
        abandoned = std::move(pending_);
        discardSuspended_ = false;
    }
    abandoned.reset();
    if (!id || !initialized_)
        return;
    const auto dir = SeasonDirectory(id);
    const bool resuming = bool(suspended);
    const bool streamedMaterialsAtStart = streamedMaterialsAtStart_;
    const bool streamedMaterialsEffective = EffectiveStreamedMaterials(settings);
    const bool smallCard = smallCard_;
    const bool halfOpaque = settings.geometryPoolMB && settings.halfTextures == Config::HalfTextures::SmallCards &&
                            smallCard;
    const bool keepWhitelistFull = halfOpaque && settings.activeCellWhitelist && !streamedMaterialsEffective;
    auto load = [this, generation, id, editorId = requestedEditorId_, dir, settings, streamedMaterialsAtStart, streamedMaterialsEffective,
                 smallCard, halfOpaque, keepWhitelistFull,
                 season = season_, suspended = std::move(suspended)](std::stop_token stop)
        -> std::unique_ptr<Dataset> {
        const auto start = std::chrono::steady_clock::now();
        const auto started = pipeline::ProfileTimestamp();
        if (!HasWorldFiles(dir, id)) {
            spdlog::info("No SkyrimNanite cache in {} - vanilla LOD stays active", autocook::Utf8(dir.filename()));
            return {};
        }
        auto dataset = std::make_unique<Dataset>(settings, streamedMaterialsAtStart, streamedMaterialsEffective, smallCard);
        dataset->worldspaceFormId = id;
        dataset->generation = generation;
        std::error_code exists;
        pipeline::SnanTextureAtlas diffuseSource, normalSource;
        std::string error;
        bool ok = false;
        viewer::RealTamrielLoadOptions options;
        options.exclusions = settings.exclusions;
        options.runtimeWorldspace = id;
        options.requireParentCoverage = true; // TrackEnableParents may be hot-reloaded after the scene is uploaded.
        options.diskBackedGeometry = settings.diskBackedStreaming && settings.geometryPoolMB > 0;
        options.preferSnanV2 = !settings.stereo && settings.snanV2Format;
        options.keepSnanV2Compressed = !settings.stereo && compressedVramPoolAtStart_;
        std::shared_ptr<const pipeline::ProfileSources> loadedSources;
        std::optional<std::uint64_t> checkedOrder;
        if (suspended) {
            // Fast path: check the top-level cache files first. If the bound manifests
            // (world.ssrc/swld/sman/spar/smtl) are unchanged, reuse the cached ProfileSources
            // table and verify all live sources + cooked .snan meshes in one parallel pass.
            bool topMatches = false;
            bool boundManifestsMatch = false;
            if (suspended->sources && suspended->files.size() == suspended->TopFileCount() + suspended->disk->files.size()) {
                try {
                    const auto topNow = suspended->IdentifyTopFiles();
                    for (const auto& entry : topNow)
                        if (entry.changed > started)
                            throw std::runtime_error("Exterior cache changed during load: " + entry.path);
                    topMatches = std::equal(topNow.begin(), topNow.end(), suspended->files.begin());
                    // Bound indices in kRequiredTopFiles + kOptionalTopFiles:
                    // 0=world.ssrc, 1=world.swld, 2=world.sman, 5=world.spar, 6=world.smtl.
                    boundManifestsMatch = topNow[0] == suspended->files[0] && topNow[1] == suspended->files[1] &&
                                          topNow[2] == suspended->files[2] && topNow[5] == suspended->files[5] &&
                                          topNow[6] == suspended->files[6];
                } catch (const std::runtime_error& e) {
                    if (std::string_view(e.what()).starts_with("Exterior cache changed during load:"))
                        throw;
                    spdlog::warn("[ExteriorCache] reuse check fallback: {}", e.what());
                }
            }
            if (boundManifestsMatch && topMatches) {
                const auto data = dataDir_.parent_path().parent_path().parent_path();
                const auto expectedMeshes = std::span(suspended->files).subspan(suspended->TopFileCount());
                const bool meshesOk = pipeline::CheckLiveSourcesAndMeshes(
                    *suspended->sources, data, fullPlugins_, lightPlugins_, suspended->disk->files,
                    expectedMeshes, started, stop, Match());
                if (stop.stop_requested()) return {};
                const double verifyMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                spdlog::info("[Sources] {:08X} checked {} plugins, {} BSAs, {} virtual assets + {} meshes in {:.1f} ms",
                             id, suspended->sources->plugins.size(), suspended->sources->archives.size(),
                             suspended->sources->assets.size(), suspended->disk->files.size(), verifyMs);
                if (meshesOk) {
                    dataset->upload = suspended;
                    dataset->reuse = true;
                    if (suspended->catalog)
                        dataset->scene.parents = std::make_shared<const world::ParentCatalog>(*suspended->catalog);
                    if (suspended->emittance)
                        dataset->scene.emittance = suspended->emittance;
                    dataset->tileCoverage = suspended->tileCoverage;
                    dataset->loadMs = verifyMs;
                    return dataset;
                }
                spdlog::info("[ExteriorCache] changed outputs for {:08X}, reloading", id);
                dataset->restart = true;
                return dataset;
            }
            // Fallback when manifests or optional sidecars changed: verify sources strictly,
            // then force a clean cold reload if sources are valid.
            checkedOrder = VerifyCacheSources(id, dir, stop);
            if (stop.stop_requested()) return {};
            if (!checkedOrder) throw std::runtime_error("Missing source table on exterior return");
            if (*checkedOrder == suspended->order &&
                suspended->files == suspended->Snapshot(stop, started, true)) {
                dataset->upload = suspended;
                dataset->reuse = true;
                if (suspended->catalog)
                    dataset->scene.parents = std::make_shared<const world::ParentCatalog>(*suspended->catalog);
                if (suspended->emittance)
                    dataset->scene.emittance = suspended->emittance;
                dataset->tileCoverage = suspended->tileCoverage;
                dataset->loadMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                return dataset;
            }
            if (stop.stop_requested()) return {};
            spdlog::info("[ExteriorCache] changed outputs for {:08X}, reloading", id);
            // Let the context thread release the suspended scene before allocating
            // a replacement. Do not hold two complete exteriors even transiently.
            dataset->restart = true;
            return dataset;
        }
        checkedOrder = VerifyCacheSources(id, dir, stop, &loadedSources);
        if (stop.stop_requested()) return {};
        try {
            ok = viewer::BuildRealTamrielScene(dir / "world.swld", dir / "world.sman", dir / "diffuse.satl",
                                               dataset->scene, &diffuseSource, &error, options);
            if (ok) {
                std::ifstream cityReport(dir / "city-buildings.txt");
                dataset->spins = BindSpins(id, dataset->scene.instances, dynamicLod_, &cityReport);
                dataset->tileCoverage = BuildNativeLodTileCoverageFromScene(id, editorId, dataset->scene);
            }
            if (ok && checkedOrder && *checkedOrder != dataset->scene.loadOrderHash) {
                ok = false;
                error = "world.ssrc and world.swld load order mismatch";
            }
            if (ok && checkedOrder && dataset->scene.conditionalInstances && !dataset->scene.parents) {
                ok = false;
                error = "Incomplete enable-parent coverage in packaged cache, missing world.spar";
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (stop.stop_requested()) return {};
        // Read this small optional sidecar on the loader thread even when the
        // setting is off, so hot reload never has to touch disk during a draw.
        // Optional load failures keep their existing cold fallback, but
        // should get another chance to load after the next interior.
        bool complete = true;
        const auto terrainFile = dir / "terrain.sthf";
        if (ok && std::filesystem::exists(terrainFile, exists)) {
            try {
                dataset->terrain = world::LoadTerrain(terrainFile, id, dataset->scene.loadOrderHash);
                spdlog::info("[Terrain] {:08X} {}x{} samples", id, dataset->terrain.width, dataset->terrain.height);
            } catch (const std::exception& e) {
                complete = false;
                spdlog::warn("Ignoring optional terrain {}: {}", autocook::Utf8(terrainFile.filename()), e.what());
            }
        }
        // From the plugins that were just checked, so an existing cache needs no rebuild for it.
        if (ok && loadedSources) dataset->waterHeights = ReadWaterHeights(id, *loadedSources, stop);
        const auto mountainFile = dir / "mountains.sthf";
        if (ok && !dataset->terrain.samples.empty() && std::filesystem::exists(mountainFile, exists)) {
            try {
                dataset->mountainCasters = world::LoadTerrainCasters(mountainFile, dataset->terrain, id, dataset->scene.loadOrderHash);
                spdlog::info("[Terrain] {:08X} using verified mountain casters", id);
            } catch (const std::exception& e) {
                complete = false;
                spdlog::warn("Ignoring optional mountain casters {}: {}", autocook::Utf8(mountainFile.filename()), e.what());
            }
        }
        const auto normalFile = dir / "normal.satl";
        if (ok && std::filesystem::exists(normalFile, exists)) {
            try {
                auto normals = pipeline::SnanTextureAtlas::Load(normalFile);
                viewer::ResolveNormalAtlas(dataset->scene, normals);
                normalSource = std::move(normals);
            } catch (const std::exception& e) {
                complete = false;
                spdlog::warn("Ignoring optional normal atlas {}: {}", autocook::Utf8(normalFile.filename()), e.what());
            }
        }
        if (ok && !viewer::HasCompleteLandscapeNormals(dataset->scene, normalSource)) {
            error = "Landscape normal materials do not match the cache";
            ok = false;
        }
        if (ok && !viewer::HasCompleteQuestNormals(dataset->scene, normalSource)) {
            error = "Quest tree normal materials do not match the cache";
            ok = false;
        }
        const auto grassFile = dir / "grass.sgrs";
        if (ok && settings.enableDistantGrass && std::filesystem::exists(grassFile, exists)) {
            std::string grassError;
            if (LoadSgrsFile(grassFile, dataset->grass, &grassError)) {
                dataset->grassSlices = viewer::ResolveGrassDiffuseSlices(dataset->grass, diffuseSource);
                dataset->hasGrass = true;
                const auto lodFile = dir / "grass.slod";
                if (std::filesystem::exists(lodFile, exists)) {
                    try {
                        dataset->grassLod = pipeline::LoadGrassLod(lodFile, dataset->grass, diffuseSource, dataset->grassSlices);
                    } catch (const std::exception& e) {
                        complete = false;
                        spdlog::warn("Ignoring optional grass LOD {}: {}", autocook::Utf8(lodFile.filename()), e.what());
                    }
                }
            } else {
                complete = false;
                spdlog::warn("Distant grass {} not loaded: {}", autocook::Utf8(grassFile.filename()), grassError);
            }
        }
        if (stop.stop_requested() || generation != generation_.load())
            return {};
        if (!ok) {
            spdlog::error("[Error] Loading {:08X} failed. Keeping vanilla LOD. {}", id, error);
            return {};
        }
        if (settings.staticLights) {
            try {
                auto lights = pipeline::LoadStaticLights(dir / "world.slit", id, dataset->scene.loadOrderHash);
                dataset->lamps = std::make_unique<viewer::LightGrid>(lights);
                spdlog::info("[Surface] {} lamps, peak {} per bin", lights.size(), dataset->lamps->peak);
            } catch (const std::exception& e) {
                spdlog::warn("[Surface] no lamp lighting: {}", e.what());
            }
        }
        if (settings.surfaceMasks) {
            try {
                dataset->masks = std::make_unique<viewer::SurfaceMasks>(normalSource);
                spdlog::info("[Surface] {} BC4 mask slices, {:.2f} MiB", dataset->masks->slices,
                             dataset->masks->pixels.size() / 1048576.);
            } catch (const std::exception& e) {
                spdlog::warn("[Surface] using mean highlight: {}", e.what());
            }
        }
        viewer::WhitelistAtlasKeepStats normKeep{}, diffKeep{};
        dataset->normals = viewer::PrepareNormalUpload(std::move(normalSource), dataset->scene, halfOpaque,
                                                       keepWhitelistFull, &normKeep);
        if (stop.stop_requested()) return {};
        try {
            dataset->atlas = viewer::PrepareDiffuseUpload(std::move(diffuseSource), dataset->scene,
                                                          dataset->grassSlices, dataset->grassLod, halfOpaque,
                                                          keepWhitelistFull, &diffKeep);
        } catch (const std::exception& e) {
            spdlog::error("[Error] {:08X} cannot prepare diffuse.satl. Keeping vanilla LOD. {}", id, e.what());
            return {};
        }
        if (keepWhitelistFull) {
            const double diffMiB = static_cast<double>(diffKeep.addedBytes) / 1048576.0;
            const double normMiB = static_cast<double>(normKeep.addedBytes) / 1048576.0;
            spdlog::info("[Atlas] <=8 GB ActiveCellWhitelist full-res cliff/rock promotion: "
                         "diffuse(rock/cliff={}, existing={}, +{:.2f} MiB) "
                         "normal(rock/cliff={}, existing={}, +{:.2f} MiB) total=+{:.2f} MiB",
                         diffKeep.rockCliffKept, diffKeep.existingFull, diffMiB,
                         normKeep.rockCliffKept, normKeep.existingFull, normMiB, diffMiB + normMiB);
        }
        if (stop.stop_requested()) return {};
        // Load the small set of unique exterior window glow maps (*_g.dds) from Data/ + BSAs so
        // night emission follows exact author glow masks without requiring a cache re-cook.
        try {
            std::unordered_set<std::string> externalGlowPaths;
            for (const auto& asset : dataset->scene.assets) {
                for (const auto& m : asset.materials) {
                    if ((m.flags & (kMaterialFlagExternalGlow | kMaterialFlagOwnEmit)) != 0u &&
                        (m.flags & (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend)) == 0u &&
                        m.emissiveMultiple > 0.0f && !m.maskOrGlowPath.empty()) {
                        auto norm = world::NormalizeVirtualPath(m.maskOrGlowPath);
                        if (!norm.empty()) externalGlowPaths.insert(std::move(norm));
                    }
                }
            }
            if (!externalGlowPaths.empty()) {
                const auto glowStart = std::chrono::steady_clock::now();
                const auto data = dataDir_.parent_path().parent_path().parent_path();
                world::VirtualFileSystem vfs;
                vfs.MountLooseRoot(data);
                std::vector<std::string> modArchives;
                std::unordered_set<std::string> modArchiveSet;
                std::error_code glowEc;
                if (loadedSources) {
                    for (const auto& a : loadedSources->archives) {
                        std::string lower = a.path;
                        std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        modArchiveSet.insert(std::move(lower));
                        modArchives.push_back(a.path);
                    }
                } else if (std::filesystem::exists(dir / "world.ssrc", glowEc)) {
                    const auto sources = pipeline::LoadProfileSources(dir / "world.ssrc");
                    for (const auto& a : sources.archives) {
                        std::string lower = a.path;
                        std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        modArchiveSet.insert(std::move(lower));
                        modArchives.push_back(a.path);
                    }
                }
                // Preserve the existing order, with mod BSAs winning over base textures.
                std::vector<std::filesystem::path> archives;
                for (int idx = 0; idx <= 8; ++idx) {
                    const auto name = std::format("Skyrim - Textures{}.bsa", idx);
                    std::string lower = name;
                    std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (!modArchiveSet.contains(lower)) archives.push_back(data / name);
                }
                for (const auto& name : modArchives) {
                    const auto u8name = std::u8string(reinterpret_cast<const char8_t*>(name.data()), name.size());
                    archives.push_back(data / std::filesystem::path(u8name));
                }
                // Try aliases in authored order, independently of which provider wins for each.
                auto findGlow = [](const std::string& norm, auto&& visit) {
                    if (visit(norm)) return true;
                    if (!norm.starts_with("textures\\") && visit("textures\\" + norm)) return true;
                    if (norm.ends_with(".dds.dds")) {
                        const auto trimmed = norm.substr(0, norm.size() - 4);
                        if (visit(trimmed)) return true;
                        if (!trimmed.starts_with("textures\\") && visit("textures\\" + trimmed)) return true;
                    }
                    return false;
                };
                std::vector<std::string> requests;
                for (const auto& path : externalGlowPaths)
                    findGlow(path, [&](const auto& key) { requests.push_back(key); return false; });
                vfs.MountOptionalFiles(archives, requests, stop);
                if (stop.stop_requested()) return {};
                std::unordered_map<std::string, std::uint32_t> sliceByPath;
                std::vector<std::string> sortedPaths(externalGlowPaths.begin(), externalGlowPaths.end());
                std::ranges::sort(sortedPaths);
                for (const auto& p : sortedPaths) {
                    if (stop.stop_requested()) return {};
                    if (dataset->glowBlobs.size() >= 255u) break;
                    std::vector<std::uint8_t> bytes;
                    if (findGlow(p, [&](const auto& key) {
                            world::SourceIdentity current;
                            return vfs.ReadOrMatch(key, bytes, current, nullptr) == world::SourceRead::Read && !bytes.empty();
                        })) {
                        dataset->glowBlobs.push_back(std::move(bytes));
                        sliceByPath.emplace(p, static_cast<std::uint32_t>(dataset->glowBlobs.size()));
                    } else {
                        spdlog::warn("[GlowAtlas] missing glow map '{}'", p);
                    }
                }
                spdlog::info("[GlowAtlas] resolved {}/{} maps in {:.1f} ms", dataset->glowBlobs.size(),
                             externalGlowPaths.size(),
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - glowStart).count());
                dataset->scene.assetGlowSlices.resize(dataset->scene.assets.size());
                for (std::size_t ai = 0; ai < dataset->scene.assets.size(); ++ai) {
                    const auto& mats = dataset->scene.assets[ai].materials;
                    auto& dst = dataset->scene.assetGlowSlices[ai];
                    dst.assign(mats.size(), 0u);
                    for (std::size_t mi = 0; mi < mats.size(); ++mi) {
                        const auto& m = mats[mi];
                        if ((m.flags & (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend)) != 0u ||
                            m.emissiveMultiple <= 0.0f || m.maskOrGlowPath.empty())
                            continue;
                        if ((m.flags & (kMaterialFlagExternalGlow | kMaterialFlagOwnEmit | kMaterialFlagEmissive)) == 0u)
                            continue;
                        const auto norm = world::NormalizeVirtualPath(m.maskOrGlowPath);
                        if (const auto it = sliceByPath.find(norm); it != sliceByPath.end()) {
                            dst[mi] = it->second;
                            ++dataset->glowMappedMaterials;
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            dataset->glowBlobs.clear();
            dataset->scene.assetGlowSlices.clear();
            spdlog::warn("[GlowAtlas] unavailable: {}", e.what());
        }
        if (stop.stop_requested()) return {};
        if (streamedMaterialsEffective && (!dataset->atlas.Paths().empty() || !dataset->normals.Paths().empty())) {
            try {
                const auto data = dataDir_.parent_path().parent_path().parent_path();
                auto vfs = std::make_shared<world::VirtualFileSystem>();
                vfs->MountLooseRoot(data);
                std::vector<std::string> modArchives;
                std::unordered_set<std::string> modArchiveSet;
                std::error_code matEc;
                if (loadedSources) {
                    for (const auto& a : loadedSources->archives) {
                        std::string lower = a.path;
                        std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        modArchiveSet.insert(std::move(lower));
                        modArchives.push_back(a.path);
                    }
                } else if (std::filesystem::exists(dir / "world.ssrc", matEc)) {
                    const auto sources = pipeline::LoadProfileSources(dir / "world.ssrc");
                    for (const auto& a : sources.archives) {
                        std::string lower = a.path;
                        std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                        modArchiveSet.insert(std::move(lower));
                        modArchives.push_back(a.path);
                    }
                }
                std::vector<std::filesystem::path> archives;
                for (int idx = 0; idx <= 8; ++idx) {
                    const auto name = std::format("Skyrim - Textures{}.bsa", idx);
                    std::string lower = name;
                    std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (!modArchiveSet.contains(lower)) archives.push_back(data / name);
                }
                for (const auto& name : modArchives) {
                    const auto u8name = std::u8string(reinterpret_cast<const char8_t*>(name.data()), name.size());
                    archives.push_back(data / std::filesystem::path(u8name));
                }
                std::vector<std::string> requests;
                requests.reserve(dataset->atlas.Paths().size() + dataset->normals.Paths().size());
                for (const auto& p : dataset->atlas.Paths()) if (!p.empty()) requests.push_back(p);
                for (const auto& p : dataset->normals.Paths()) if (!p.empty()) requests.push_back(p);
                vfs->MountOptionalFiles(archives, requests, stop);
                if (!stop.stop_requested()) {
                    dataset->materialVfs = std::move(vfs);
                    spdlog::info("[StreamedMaterials] Mounted VFS for {} texture requests", requests.size());
                }
            } catch (const std::exception& e) {
                dataset->materialVfs.reset();
                dataset->materialVfsFailed = true;
                spdlog::warn("[StreamedMaterials] VFS unavailable (using .satl fallback): {}", e.what());
            }
        }
        if (stop.stop_requested()) return {};
        dataset->verifiedTerrain = checkedOrder.has_value() && !dataset->terrain.samples.empty();
        if (complete && checkedOrder && dataset->scene.diskStore) {
            auto upload = std::make_shared<ExteriorUpload>(dataset->settings);
            upload->worldId = id;
            upload->season = season;
            upload->dir = dir;
            upload->order = *checkedOrder;
            upload->disk = dataset->scene.diskStore;
            upload->catalog = dataset->scene.parents;
            upload->emittance = dataset->scene.emittance;
            upload->tileCoverage = dataset->tileCoverage;
            upload->sources = std::move(loadedSources);
            upload->files = upload->Snapshot(stop, started);
            if (stop.stop_requested()) return {};
            if (!upload->files.empty()) dataset->upload = std::move(upload);
        }
        if (const auto count = dataset->scene.conditionalInstances) {
            if (const auto omitted = dataset->scene.unresolvedParents) {
                const auto& details = dataset->scene.unresolvedParentDetails;
                spdlog::warn("[ParentCoverage] world={:08X} {} of {} conditional links unresolved. "
                             "Omitting affected placements from distant LOD and keeping the worldspace active.",
                             id, omitted, count);
                const auto shown = std::min<std::size_t>(details.size(), 64);
                for (std::size_t i = 0; i < shown; ++i) {
                    const auto& p = details[i];
                    spdlog::warn("[ParentCoverage] parent={:08X} refs={} first REFR={:08X} flags={:02X}",
                                 p.parentFormId, p.count, p.firstChildFormId, p.flags);
                }
                if (details.size() > shown)
                    spdlog::warn("[ParentCoverage] +{} more unresolved parents", details.size() - shown);
            }
            if (dataset->scene.parents)
                spdlog::info("[ParentCoverage] world={:08X} ordinaryLinks={} catalog={} tracking={}", id, count,
                             dataset->scene.parents->parents.size(), settings.trackEnableParents);
            else
                spdlog::warn("[ParentCoverage] world={:08X} ordinaryLinks={} no world.spar, legacy untracked visibility",
                             id, count);
        }
        if (dataset->scene.emittance && !dataset->scene.emittance->sources.empty())
            spdlog::info("[Emittance] world={:08X} sources={} placements={}", id,
                         dataset->scene.emittance->sources.size(), dataset->scene.emittance->assignments.size());
        dataset->loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const auto [privateMB, workingSetMB] = ProcessMemoryMB();
        spdlog::info("Loaded {:08X}: {} placements, {} meshes, {} atlas slices, {} grass instances in {:.0f} ms; "
                     "geometry {:.1f} MB in RAM, {:.1f} MB left on disk ({}), alpha-blend FX filter removed {} "
                     "submeshes ({} meshes); process RAM {:.0f} MB private / {:.0f} MB working set",
                     id, dataset->scene.instances.size(), dataset->scene.assets.size(), dataset->atlas.Paths().size(),
                     dataset->grass.instances.size(), dataset->loadMs,
                     static_cast<double>(dataset->scene.residentGeometryBytes) / 1048576.0,
                     static_cast<double>(dataset->scene.onDiskGeometryBytes) / 1048576.0,
                     dataset->scene.diskStore ? "disk-backed streaming" : "in-RAM", dataset->scene.fxFilteredSubmeshes,
                     dataset->scene.fxFilteredMeshes, privateMB, workingSetMB);
        return dataset;
    };
    // Initial data for a device-only streaming upload includes the unused pool tail.
    // Keep very large custom budgets on the partial UpdateSubresource path.
    auto target = !resuming && settings.backgroundUpload && settings.geometryPoolMB <= 512
                      ? renderer_.NewUploadTarget() : nullptr;
    loader_.Submit([this, load = std::move(load), id, generation, resuming, dir,
                            target = std::move(target)](std::stop_token stop) mutable {
        if (stop.stop_requested() || generation != generation_.load()) return;
        std::unique_ptr<Dataset> dataset;
        try {
            dataset = load(stop);
            if (dataset && dataset->settings.virtualTerrain && id == 0x3cu && !dataset->reuse &&
                !dataset->restart && !stop.stop_requested()) {
                try {
                    if (!target || !dataset->verifiedTerrain)
                        throw std::runtime_error("requires a verified profile, terrain horizon and background upload");
                    auto terrain = viewer::VirtualTerrainPass::Load(target->Device(), dataDir_ / "Shaders",
                        dir / "world.svt", id, dataset->scene.loadOrderHash);
                    if (!terrain->HasMaterials()) throw std::runtime_error("missing terrain materials");
                    spdlog::info("[VirtualTerrain] {:08X} cells={} clusters={} order={:016X}",
                                 id, terrain->Data().pages.size(), terrain->Data().clusterCount, terrain->Data().order);
                    dataset->virtualTerrain = std::move(terrain);
                } catch (const std::exception& e) {
                    spdlog::warn("[VirtualTerrain] retaining native distant ground: {}", e.what());
                }
            }
            if (dataset && dataset->settings.land && !dataset->reuse && !dataset->restart && !stop.stop_requested()) {
                // No immediate-context calls here. On a driver without concurrent
                // creates, use the original ground instead of blocking activation.
                if (target) {
                    try {
                        dataset->land = viewer::LandPass::Load(target->Device(), dataDir_ / "Shaders", dir, id,
                                                               dataset->scene.loadOrderHash);
                        spdlog::info("[Land] {:08X} loaded={}", id, bool(dataset->land));
                    } catch (const std::exception& e) {
                        spdlog::warn("[Land] {:08X} retaining native terrain: {}", id, e.what());
                    }
                } else {
                    spdlog::warn("[Land] {:08X} needs background upload, retaining native terrain", id);
                }
            }
            if (target && dataset && !stop.stop_requested()) {
                dataset->staged = std::move(target);
                if (!dataset->Prepare(*dataset->staged, stop)) dataset.reset();
            }
        } catch (const std::exception& e) {
            dataset.reset();
            spdlog::error("Loading {:08X} failed, keeping vanilla LOD: {}", id, e.what());
        }
        std::scoped_lock lock(pendingLock_);
        if (!stop.stop_requested() && generation == generation_.load()) {
            discardSuspended_ = resuming && !dataset;
            pending_ = std::move(dataset);
        }
    });
}

void NaniteRuntimeBackend::StopLoaders() {
    ++generation_;
    loader_.Shutdown();
    // Shutdown has joined the only writer.
    pending_.reset();
    discardSuspended_ = false;
}

bool NaniteRuntimeBackend::Dataset::Prepare(viewer::D3D11NaniteRenderer& target, std::stop_token stop) {
    // Shared by the device-only worker and the render-thread compatibility path.
    // No live renderer, shadow state or borrowed context is touched by the worker.
    const auto start = std::chrono::steady_clock::now();
    if ((!settings.pool || settings.streamedMaterials) && !atlas.Paths().empty()) {
        try {
            sourceCatalog = std::make_shared<viewer::PhotoCatalog>();
            sourceCatalog->Add(atlas, false);
            sourceCatalog->Add(normals, true);
        } catch (const std::exception& e) {
            sourceCatalog.reset();
            spdlog::warn("[PhotoDDS] Catalog unavailable: {}", e.what());
        }
    }
    // Release atlas bytes as each upload completes so they never overlap
    // with the large temporary vectors used to build the geometry pool.
    spdlog::info("Distant materials: {} normal slices, {} mapped materials, {} directional snow placements",
                 normals.Paths().size(), scene.normalMaterials, scene.snowInstances);
    spdlog::info("[Atlas] BC1 savings {:.2f} MiB diffuse, {:.2f} MiB normals. Diffuse remap={}",
                 atlas.BytesSaved() / 1048576.0, normals.BytesSaved() / 1048576.0, atlas.Remapped());
    spdlog::info("[Atlas] texture payload MiB diffuse={:.2f} normals={:.2f}",
                 atlas.TexelBytes() / 1048576.0, normals.TexelBytes() / 1048576.0);
    // The photo mode catalog expects full-size arrays.
    const bool half = settings.pool && (settings.half == Config::HalfTextures::Always ||
        (settings.half == Config::HalfTextures::SmallCards && SmallCard(target.Device())));
    if (half) spdlog::info("[Atlas] half-size upload: {}", settings.half == Config::HalfTextures::Always ? "all banks" : "opaque banks only");
    if (lamps) {
        try { lampView = lamps->Upload(target.Device()); }
        catch (const std::exception& e) { spdlog::warn("[Surface] no lamp lighting: {}", e.what()); }
        lamps.reset();
    }
    if (masks) {
        try { maskViews = masks->Upload(target.Device(), &normals); }
        catch (const std::exception& e) { spdlog::warn("[Surface] using mean highlight: {}", e.what()); }
        masks.reset();
    }
    if (!normals.Paths().empty()) {
        try {
            normalViews = normals.Upload(target.Device(), half);
        } catch (const std::exception& e) {
            if (scene.parents && !scene.parents->questTrees.empty()) {
                spdlog::error("Quest tree normal atlas upload failed, keeping vanilla LOD: {}", e.what());
                return false;
            }
            upload.reset();
            spdlog::warn("Normal atlas upload failed ({}), using geometric normals", e.what());
        }
    }
    normals = {};
    const auto normalsDone = std::chrono::steady_clock::now();
    if (stop.stop_requested()) return false;
    try {
        if (atlas.Paths().size() < 2) throw std::runtime_error("No non-fallback texture");
        diffuseViews = atlas.Upload(target.Device(), half);
        atlasSlices.reserve(atlas.Paths().size());
        for (std::size_t i = 0; i < atlas.Paths().size(); ++i) {
            // BC1 packing can require bank 1 even with fewer than 2048 slices.
            const auto slice = atlas.DeviceSlice(static_cast<std::uint32_t>(i));
            if (!diffuseViews.at(slice / pipeline::kAtlasBankSize))
                throw std::runtime_error("Missing texture array SRV");
            // Shadow registration can encounter an alpha-tested native mesh
            // that shares a diffuse map with an opaque distant mesh.
            if (atlas.DroppedAlpha(static_cast<std::uint32_t>(i))) continue;
            std::string key = atlas.Paths()[i];
            for (char& ch : key) {
                if (ch == '/') ch = '\\';
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            atlasSlices.emplace(std::move(key), slice);
        }
    } catch (const std::exception& e) {
        spdlog::error("[Error] {:08X} diffuse.satl upload failed ({} slices, {:.1f} MiB). Keeping vanilla LOD. {}",
                      worldspaceFormId, atlas.Paths().size(), atlas.TexelBytes() / 1048576.0, e.what());
        return false;
    }
    atlas = {};
    const auto diffuseDone = std::chrono::steady_clock::now();
    if (stop.stop_requested()) return false;
    target.SetGeometryStreamingMB(settings.pool, settings.budget);
    std::string error;
    // The scene helper also uploads FX when it has a context. Reserve the
    // catalog for activation so the synchronous path doesn't upload it twice.
    auto fx = std::move(scene.fx);
    if (!viewer::UploadSceneMove(target, scene, &error)) {
        spdlog::error("GPU upload of {:08X} failed: {}", worldspaceFormId, error);
        return false;
    }
    target.ReleaseSceneSourceData();
    const auto geometryDone = std::chrono::steady_clock::now();
    if (stop.stop_requested()) return false;
    target.ClearGrass();
    if (hasGrass) {
        if (target.UploadGrassCache(std::move(grass), grassSlices, &error, &grassLod)) {
            const auto& gi = target.GrassInfo();
            spdlog::info("Distant grass on GPU: {} meshes ({} with LOD), {} cells, {} instances ({:.1f} MB CPU)",
                         gi.meshCount, gi.lodMeshes, gi.cellCount, gi.instanceCount, gi.cpuMB);
        } else {
            upload.reset();
            spdlog::warn("Distant grass upload failed: {}", error);
        }
    }
    const auto grassDone = std::chrono::steady_clock::now();
    if (stop.stop_requested()) return false;
    // Release large CPU inputs on the same thread that consumed them. Only
    // small control data and the terrain worker inputs are needed for activation.
    auto parents = std::move(scene.parents);
    auto emittance = std::move(scene.emittance);
    scene = {};
    scene.parents = std::move(parents);
    scene.emittance = std::move(emittance);
    scene.fx = std::move(fx);
    grassLod = {};
    const auto ms = [](auto begin, auto end) { return std::chrono::duration<double, std::milli>(end - begin).count(); };
    spdlog::info("[ExteriorUpload] thread={} geometryMs={:.2f} grassMs={:.2f} normalsMs={:.2f} diffuseMs={:.2f} releaseMs={:.2f}",
                 staged ? "loader" : "render", ms(diffuseDone, geometryDone), ms(geometryDone, grassDone),
                 ms(start, normalsDone), ms(normalsDone, diffuseDone), ms(grassDone, std::chrono::steady_clock::now()));
    return !stop.stop_requested();
}

void NaniteRuntimeBackend::UploadPendingDataset(const Config& settings) {
    std::unique_ptr<Dataset> dataset;
    {
        std::unique_lock lock(pendingLock_, std::try_to_lock);
        if (!lock || (!pending_ && !discardSuspended_))
            return;
        discardSuspended_ = false;
        dataset = std::move(pending_);
    }
    if (!dataset) {
        ReleaseExterior();
        return;
    }
    if (dataset->generation != generation_.load() || dataset->worldspaceFormId != requestedWorld_)
        return;
    const auto start = std::chrono::steady_clock::now();
    ready_.store(false);
    // A hot reload or a changed cache can invalidate work while the loader is busy.
    const bool streamedMat = EffectiveStreamedMaterials(settings);
    if (dataset->restart || dataset->settings != UploadSettings(settings, streamedMaterialsAtStart_, streamedMat, smallCard_)) {
        dataset.reset();
        ReleaseExterior();
        StartLoad(requestedWorld_, settings);
        return;
    }
    if (dataset->reuse) {
        // A settings reload can race verification. The upload is still
        // private at this point. Never draw with a differently sized pool.
        if (!dataset->upload->Matches(requestedWorld_, season_, settings, streamedMaterialsAtStart_, streamedMat, smallCard_) ||
            (dataset->scene.parents && !renderer_.SetConditionVisibilityMask(
                viewer::InitialParentMask(*dataset->scene.parents, settings.trackEnableParents)))) {
            ReleaseExterior();
            StartLoad(requestedWorld_, settings);
            return;
        }
        renderer_.SetCellVisibilityMask(ActiveCellMask{}.cellVisibleBitmask);
        renderer_.SetHiddenFormIds({});
        lastHiddenFormIds_.clear();
        hasHiddenFormIds_ = true;
        renderer_.InvalidateHiZHistory();
        mainPasses_ = reflectionPasses_ = 0;
        gpuStatsLogged_ = terrainActive_ = false;
        uploadedWorld_ = dataset->worldspaceFormId;
        uploadedKeepWhitelistFull_ = dataset->upload->settings.keepWhitelistFull;
        parents_ = std::move(dataset->scene.parents);
        emittance_ = std::move(dataset->scene.emittance);
        tileCoverage_ = std::move(dataset->tileCoverage);
        upload_ = std::move(dataset->upload);
        if (!settings.UsesPrewarm()) {
            ready_.store(true);
            resumedReady_ = true;
        }
        spdlog::info("[ExteriorCache] resumed {:08X} checkedFiles={} verificationMs={:.1f} activationMs={:.3f} "
                     "geometryUpload=0", uploadedWorld_, upload_->files.size(), dataset->loadMs,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        return;
    }
    const bool staged = bool(dataset->staged);
    auto checkDeviceLost = [&](const char* stage) -> bool {
        auto* dev = renderer_.Device();
        if (!dev) return false;
        const HRESULT reason = dev->GetDeviceRemovedReason();
        if (SUCCEEDED(reason)) return false;
        spdlog::error("[ExteriorCache] D3D11 device removed during {:08X} activation after stage={} reason=0x{:08X} "
                      "(backgroundUpload={}), aborting activation",
                      dataset->worldspaceFormId, stage, static_cast<std::uint32_t>(reason), staged);
        ReleaseExterior();
        return true;
    };
    if (staged ? !renderer_.AdoptUpload(*dataset->staged) : !dataset->Prepare(renderer_)) {
        spdlog::error("Unable to activate {:08X}, keeping vanilla LOD", requestedWorld_);
        ReleaseExterior();
        return;
    }
    if (checkDeviceLost(staged ? "AdoptUpload" : "Prepare")) return;
    if (bitstreamCompressionAtStart_) {
        if (renderer_.UsingBitstreamCompression()) {
            spdlog::info("[NaniteBitstream] active on {:08X} (compactPool={})",
                         dataset->worldspaceFormId, renderer_.UsingCompactStreamingPool());
        } else {
            spdlog::warn("[NaniteBitstream] requested on {:08X} but inactive (fallback={})",
                         dataset->worldspaceFormId,
                         renderer_.BitstreamFallbackReason().empty() ? "uncompressed" : renderer_.BitstreamFallbackReason());
        }
    }
    if (compressedVramPoolAtStart_) {
        if (renderer_.UsingCompressedVramPool()) {
            const auto& ss = renderer_.StreamingStats();
            spdlog::info("[CompressedVramPool] active on {:08X} (pinnedVram={:.2f} MiB, poolVram={:.2f} MiB, decodedCache={:.2f} MiB, slots={})",
                         dataset->worldspaceFormId, ss.compressedPinnedVramMB, ss.compressedPoolVramMB,
                         ss.decodedCacheVramMB, ss.decodedCacheSlotsTotal);
            const std::uint32_t totalClusters = renderer_.Summary().clusterCount;
            if (ss.decodedCacheSlotsTotal < totalClusters) {
                if (settings.distantSunShadows && ss.decodedCacheSlotsTotal < 19000u) {
                    spdlog::warn("[CompressedVramPool] DecodedCacheMB~={:.0f} ({} slots) with DistantSunShadows enabled may overflow the 12x12-cell sun caster cut (~17K clusters); recommend DecodedCacheMB=48 or higher.",
                                 ss.decodedCacheVramMB, ss.decodedCacheSlotsTotal);
                } else if (ss.decodedCacheSlotsTotal < 16000u) {
                    spdlog::info("[CompressedVramPool] DecodedCacheMB~={:.0f} ({} slots) fits 1080p Tamriel (~10K clusters/frame); for ultrawide/1440p vistas (~14-15K clusters) or fast 120-deg pans, increase DecodedCacheMB to 40-64.",
                                 ss.decodedCacheVramMB, ss.decodedCacheSlotsTotal);
                }
            }
        } else {
            spdlog::warn("[CompressedVramPool] requested on {:08X} but inactive (fallback={})",
                         dataset->worldspaceFormId,
                         renderer_.CompressedVramPoolFallbackReason().empty() ? "uncompressed" : renderer_.CompressedVramPoolFallbackReason());
        }
    }
    renderer_.SetNormalAtlas(dataset->normalViews[0].Get(), dataset->normalViews[1].Get());
    renderer_.SetSurfaceLighting(dataset->lampView.Get(), dataset->maskViews[0].Get(), dataset->maskViews[1].Get());
    renderer_.SetLandSurface(std::move(dataset->land));
    if (!renderer_.SetCellWater(dataset->waterHeights))
        spdlog::warn("[Water] {:08X} using the sea level only: no texture", dataset->worldspaceFormId);
    renderer_.SetVirtualTerrain(std::move(dataset->virtualTerrain));
    renderer_.SetDiffuseAtlas(dataset->diffuseViews[0].Get(), dataset->diffuseViews[1].Get());
    if (!dataset->glowBlobs.empty()) {
        std::string glowErr;
        const auto glowStart = std::chrono::steady_clock::now();
        if (renderer_.UploadGlowAtlas(dataset->glowBlobs, &glowErr)) {
            spdlog::info("[GlowAtlas] uploaded {} window glow maps ({} materials, {:.1f} MiB) in {:.1f} ms",
                         dataset->glowBlobs.size(), dataset->glowMappedMaterials,
                         renderer_.MeasureVideoMemory().glow / 1048576.0,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - glowStart).count());
        } else {
            spdlog::warn("[GlowAtlas] upload failed: {}", glowErr);
            dataset->upload.reset();
        }
    } else {
        renderer_.SetGlowAtlas(nullptr);
    }
    if (checkDeviceLost("UploadGlowAtlas")) return;
    if (dataset->scene.fx && !dataset->scene.fx->instances.empty()) {
        std::string fxErr;
        const auto fxStart = std::chrono::steady_clock::now();
        if (renderer_.UploadFxCatalog(dataset->scene.fx.get(), dataset->scene.parents.get(), &fxErr,
                                      dataset->scene.emittance.get())) {
            spdlog::info("[DistantFX] uploaded {} assets ({} instances, {} textures) in {:.1f} ms",
                         dataset->scene.fx->assets.size(), dataset->scene.fx->instances.size(),
                         dataset->scene.fx->textures.size(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fxStart).count());
        } else {
            spdlog::warn("[DistantFX] upload failed: {}", fxErr);
            dataset->upload.reset();
            renderer_.ClearFxCatalog();
        }
    } else {
        renderer_.ClearFxCatalog();
    }
    if (checkDeviceLost("UploadFxCatalog")) return;
    shadowBatcher_.SetDiffuseAtlas(dataset->diffuseViews[0].Get(), dataset->diffuseViews[1].Get());
    atlasSlices_ = std::move(dataset->atlasSlices);
    photoSources_.Reset();
    sourceCatalog_ = std::move(dataset->sourceCatalog);
    if (dataset->settings.streamedMaterials && sourceCatalog_ && dataset->materialVfs) {
        auto vfs = std::move(dataset->materialVfs);
        renderer_.SetMaterialStreamCatalog(
            sourceCatalog_,
            [vfs = std::move(vfs)](const std::string& path, std::span<std::uint8_t> headBuf,
                                   const std::function<std::pair<std::uint64_t, std::uint64_t>(std::span<const std::uint8_t>, std::uint64_t)>& choose,
                                   std::vector<std::uint8_t>& outBytes, std::uint64_t& outTransferred) -> bool {
                return vfs->ReadSelected(path, headBuf,
                    [&choose](std::span<const std::uint8_t> h, std::uint64_t sz) {
                        const auto [off, len] = choose(h, sz);
                        return world::VirtualFileSystem::FileRange{ off, len };
                    },
                    outBytes, outTransferred);
            });
    } else {
        renderer_.ClearMaterialStreamCatalog();
    }
    spins_ = std::move(dataset->spins);
    if (!spins_.replacements.empty())
        spdlog::info("[LiveRefs] world={:08X} matched {} cooked placements to live proxies",
                     dataset->worldspaceFormId, spins_.replacements.size());
    terrainActive_ = false;
    if (!renderer_.SetTerrain(std::move(dataset->terrain), false, std::move(dataset->mountainCasters))) {
        dataset->upload.reset();
        spdlog::warn("[Terrain] Could not initialize shadow worker for {:08X}", dataset->worldspaceFormId);
    }
    renderer_.InvalidateHiZHistory();
    hasHiddenFormIds_ = false;
    lastHiddenFormIds_.clear();
    lastParityState_.reset();
    lastTreeWind_ = {0.0f, 0.0f, 0.0f, 0.0f};
    lastCameraWorldPos_ = {0.0f, 0.0f, 0.0f};
    hasLastCameraWorldPos_ = false;
    mainPasses_ = reflectionPasses_ = 0;
    gpuStatsLogged_ = grassFallbackLogged_ = false;
    uploadedWorld_ = dataset->worldspaceFormId;
    uploadedKeepWhitelistFull_ = dataset->settings.keepWhitelistFull;
    if (dataset->settings.streamedMaterials && dataset->materialVfsFailed)
        streamedMaterialsMountFailed_ = true;
    parents_ = std::move(dataset->scene.parents);
    emittance_ = std::move(dataset->scene.emittance);
    tileCoverage_ = std::move(dataset->tileCoverage);
    ++completedUploads_;
    if (dataset->upload && dataset->upload->Matches(uploadedWorld_, season_, settings, streamedMaterialsAtStart_,
                                                    EffectiveStreamedMaterials(settings), smallCard_))
        upload_ = std::move(dataset->upload);
    const auto& s = renderer_.Summary();
    spdlog::info(DescribeWorkBuffers(renderer_));
    spdlog::info("Dataset {:08X} on GPU: {} instances, {} clusters, {} buckets, {:.1f} MB",
                 uploadedWorld_, s.instanceCount, s.clusterCount, s.bucketCount,
                 static_cast<double>(s.gpuBytes) / 1048576.0);
    const auto& gs = renderer_.StreamingStats();
    dataset.reset();
    spdlog::info("[ExteriorCache] activated {:08X} backgroundUpload={} activationMs={:.3f}", uploadedWorld_,
                 staged, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    const auto [privateMB, workingSetMB] = ProcessMemoryMB();
    if (gs.enabled) {
        if (gs.compactPool) {
            spdlog::info("Geometry streaming ON ({}, compact slab pool): {:.1f} MB geometry VRAM (static would be {:.1f} MB) = pinned roots {:.1f} "
                         "MB ({}/{} groups) + {:.1f} MB compact pool (V pages {}/{}, T pages {}/{}, {} live clusters), upload budget {} MB/frame, CPU "
                         "backing store {:.1f} MB; process RAM {:.0f} MB private / {:.0f} MB working set",
                         gs.diskBacked ? "disk-backed: non-root groups read from .snan by a background thread" : "in-RAM backing store",
                         static_cast<double>(s.geometryBytes) / 1048576.0, static_cast<double>(s.staticGeometryBytes) / 1048576.0,
                         gs.pinnedMB, gs.pinnedRootGroups, gs.totalGroups, gs.poolBudgetMB,
                         gs.compactVertexPagesUsed, gs.compactVertexPagesTotal,
                         gs.compactTrianglePagesUsed, gs.compactTrianglePagesTotal,
                         gs.poolSlotsUsed, settings.streamBudgetMBPerFrame, gs.cpuBackingStoreMB, privateMB, workingSetMB);
        } else {
            spdlog::info("Geometry streaming ON ({}): {:.1f} MB geometry VRAM (static would be {:.1f} MB) = pinned roots {:.1f} "
                         "MB ({}/{} groups) + {:.1f} MB LRU pool ({} slots of {} verts + {} tris), upload budget {} MB/frame, CPU "
                         "backing store {:.1f} MB; process RAM {:.0f} MB private / {:.0f} MB working set",
                         gs.diskBacked ? "disk-backed: non-root groups read from .snan by a background thread" : "in-RAM backing store",
                         static_cast<double>(s.geometryBytes) / 1048576.0, static_cast<double>(s.staticGeometryBytes) / 1048576.0,
                         gs.pinnedMB, gs.pinnedRootGroups, gs.totalGroups, gs.poolBudgetMB, gs.poolSlotsTotal, gs.slotVertices,
                         gs.slotTriangles, settings.streamBudgetMBPerFrame, gs.cpuBackingStoreMB, privateMB, workingSetMB);
        }
    } else {
        spdlog::info("Geometry streaming OFF (GeometryPoolMB=0): {:.1f} MB static geometry VRAM",
                     static_cast<double>(s.geometryBytes) / 1048576.0);
    }
    if (settings.gpuBvhCull) {
        if (renderer_.UsingGpuBvhCull()) {
            spdlog::info("[GpuBvhCull] active=true activeMinClusters={} reqMinClusters={} eligibleAssets={}/{}",
                         renderer_.GpuBvhMinClusters(), settings.gpuBvhMinClusters,
                         renderer_.GpuBvhEligibleAssetCount(), s.assetCount);
        } else {
            spdlog::warn("[GpuBvhCull] requested=true active=false fallback=flat reason=\"{}\"",
                         renderer_.GpuBvhFallbackReason());
        }
    }
    spdlog::info("[FeatureState] datasetReady {}", DescribeFeatureState(settings).Format());
}

viewer::VideoMemoryUse NaniteRuntimeBackend::MeasureVideoMemory() const {
    auto use = renderer_.MeasureVideoMemory();
    use.other += shadowBatcher_.GpuBytes();
    return use;
}

std::string NaniteRuntimeBackend::DescribeWorkBuffers(const viewer::D3D11NaniteRenderer& renderer) {
    const auto& s = renderer.Summary();
    return std::format("[WorkBuffers] MiB visibleTriangles={:.1f} candidates={:.1f} clusterScratch={:.1f} indexed={} windows={} capacity={}",
                       s.visibleTriangleBytes / 1048576.0, s.candidateBytes / 1048576.0, s.clusterScratchBytes / 1048576.0,
                       renderer.IndexedObjects(), renderer.IndexWindowCount(), renderer.VisibleTriangleCapacity());
}

std::string NaniteRuntimeBackend::DescribeVideoMemory(const viewer::VideoMemoryUse& use,
                                                      const viewer::VideoMemoryBudget& process) {
    const auto mib = [](std::uint64_t bytes) { return bytes / 1048576.0; };
    auto text = std::format("[VRAM] MiB geometry={:.1f} scene={:.1f} diffuse={:.1f} normals={:.1f} glow={:.1f} grass={:.1f} "
                            "work={:.1f} targets={:.1f} other={:.1f} pluginTotal={:.1f}",
                            mib(use.geometry), mib(use.scene), mib(use.diffuse), mib(use.normals), mib(use.glow), mib(use.grass),
                            mib(use.work), mib(use.targets), mib(use.other), mib(use.Total()));
    if (!process.budget) return text + " processUsage=unavailable";
    return text + std::format(" processUsage={:.1f} budget={:.1f} ({:.0f}%)", mib(process.usage), mib(process.budget),
                              100.0 * process.usage / process.budget);
}

bool NaniteRuntimeBackend::BeginDistantFrame(std::uint64_t frame, std::uint32_t world, const Config& settings,
                                             const BenchmarkPose& camera, bool drewMain) {
    if (!initialized_ || world != requestedWorld_) world = 0;
    const bool uploaded = world && uploadedWorld_ == world;
    const auto previous = handoff_.mode;
    const bool reset = handoff_.Begin(frame, world, settings, camera, drewMain && uploaded && IsDatasetReady(),
                                      uploaded && renderer_.PrewarmReady());
    if (reset) renderer_.ResetPrewarm();
    if (!handoff_.Visible()) ready_.store(false);
    const bool warming = handoff_.mode == DistantHandoff::Mode::Warming;
    if (previous != handoff_.mode) {
        if (warming) {
            privateStart_ = frame;
            privatePasses_ = 0;
        }
        spdlog::info("[Prewarm] frame={} world={:08X} state={} privatePasses={}", frame, world,
                     warming ? "private" : handoff_.Visible() ? "visible" : "inactive", privatePasses_);
    } else if (warming && frame > privateStart_ && (frame - privateStart_) % 600 == 0) {
        // A timeout is diagnostic only. Keep native LOD until convergence.
        const auto& s = renderer_.StreamingStats();
        spdlog::warn("[Prewarm] frame={} world={:08X} state=timeout privatePasses={} uploaded={} pending={} "
                     "inFlight={} errors={} dropped={} blocked={}", frame, world, privatePasses_, uploaded,
                     s.pendingRequests, s.diskReadsInFlight, s.diskReadErrors, s.feedbackDropped, s.poolBlockedThisFrame);
    }
    return handoff_.Visible();
}

void NaniteRuntimeBackend::Render(const SkyrimFrameSnapshot& frame, bool reflection) try {
    if (reflection)
        lastReflectionSucceeded_ = false;
    if (!initialized_ || !frame.worldspaceFormId || requestedWorld_ != frame.worldspaceFormId)
        return;
    if (!reflection && frame.isWorldMap && worldMapOverflowed_.load(std::memory_order_relaxed))
        return;
    if (!reflection && shaderReloadPending_.exchange(false, std::memory_order_acq_rel)) {
        std::string err;
        if (renderer_.ReloadShaders(&err)) {
            photoSources_.Reset();
            spdlog::info("[ShaderReload] frame={} Recompiled shaders from disk", frame.frameNumber);
            if (frame.settings.softwareRaster && (!frame.settings.forceSm5Raster || frame.settings.softwareRasterMasked)) {
                RequestAsyncSwRasterShaders(!frame.settings.forceSm5Raster, frame.settings.softwareRasterMasked);
            }
        } else {
            spdlog::warn("[ShaderReload] frame={} Failed (keeping previous shaders): {}", frame.frameNumber, err);
        }
    }
    const bool gated = frame.settings.UsesPrewarm();
    if (gated && !handoff_.Matches(frame.frameNumber, frame.worldspaceFormId))
        return;
    const bool privatePass = gated && !handoff_.Visible();
    UploadPendingDataset(frame.settings);
    renderer_.SetDistantGrass(frame.settings.enableDistantGrass, frame.settings.grassMaxDistance,
                              frame.parentLod ? 0.f : frame.settings.nativeGrassLimit, frame.settings.grassFullDistance);
    renderer_.SetGrassLod(frame.settings.enableGrassLod);
    renderer_.SetFoliageColorAdjust(frame.settings.grassBrightness, frame.settings.grassSaturation,
                                     frame.settings.treeBrightness, frame.settings.treeSaturation);
    renderer_.SetObjectColorAdjust(frame.settings.objectBrightness, frame.settings.objectSaturation);
    renderer_.SetMaterialDetail(frame.settings.enableDistantNormals, frame.settings.enableDirectionalSnow,
                                frame.settings.opaqueDetail, frame.settings.directionalSnowStrength,
                                frame.settings.treeCanopyFadeDistance);
    if (uploadedWorld_ != frame.worldspaceFormId)
        return;
    // A reflection may finish the upload, but it draws directly to a borrowed
    // target. Only one validated main callback may advance private feedback.
    if (privatePass && (reflection || handoff_.warmed))
        return;
    auto params = MakeRenderParams(frame, reflection);
    if (emittance_ && !emittance_->sources.empty() && frame.settings.UsesLitView()) {
        emittancePalette_.fill(DirectX::XMFLOAT4{0.0f, 0.0f, 0.0f, 0.0f});
        // Slot 0 stays black when world.semi is active (retail rule: External_Emittance with no XEMI stays unlit).
        const float scale = 1.90f * std::clamp(frame.windowGlowScale, 0.0f, 2.0f);
        const std::size_t n = std::min<std::size_t>(emittance_->sources.size(), 255u);
        for (std::size_t i = 0; i < n; ++i) {
            const auto rgb = world::EvaluateEmittanceLinearRgb(emittance_->sources[i], frame.gameHour);
            emittancePalette_[i + 1] = {rgb[0] * scale, rgb[1] * scale, rgb[2] * scale, 0.0f};
        }
        params.emittancePalette = &emittancePalette_;
    }
    if (frame.settings.benchmarkRun != 0 || frame.settings.captureFrame != 0) {
        // Freeze rigid cyclic animations at t=0 during fixed benchmark windows and photo captures.
        params.animationTimeSeconds = 0.0f;
        hasAnimClock_ = false;
    } else {
        if (!reflection && !frame.eyeIndex) {
            const auto now = std::chrono::steady_clock::now();
            if (hasAnimClock_) {
                const float dt = std::chrono::duration<float>(now - lastAnimClock_).count();
                animTimeSeconds_ += std::clamp(dt, 0.0f, 0.1f);
            }
            lastAnimClock_ = now;
            hasAnimClock_ = true;
        }
        params.animationTimeSeconds = animTimeSeconds_;
    }
    if (!frame.isWorldMap && frame.settings.treeSway && frame.settings.treeSwayStrength > 0.0f &&
        params.animationTimeSeconds > 0.0f && !frame.fullGeometry) {
        float wx = frame.windDir.x, wy = frame.windDir.y;
        const float lenSq = wx * wx + wy * wy;
        if (std::isfinite(lenSq) && lenSq > 1e-6f) {
            const float inv = 1.0f / std::sqrt(lenSq);
            wx *= inv;
            wy *= inv;
        } else {
            wx = 0.70710678f;
            wy = 0.70710678f;
        }
        const float speed = std::isfinite(frame.windSpeed) ? std::clamp(frame.windSpeed, 0.0f, 2.0f) : 0.25f;
        // Calm breeze ~20 units, stormy weather up to ~44+ units at strength 1.0 (clamped <= 110 units).
        const float amp = std::clamp((12.0f + 32.0f * speed) * frame.settings.treeSwayStrength, 0.0f, 110.0f);
        params.treeWind = { wx, wy, amp, params.animationTimeSeconds };
    } else {
        params.treeWind = { 0.0f, 0.0f, 0.0f, 0.0f };
    }
    params.treeSwayDisableDistance = frame.settings.treeSwayDisableDistance;
    if (!reflection && !frame.isWorldMap) {
        lastTreeWind_ = params.treeWind;
        lastCameraWorldPos_ = params.cameraWorldPos;
        hasLastCameraWorldPos_ = true;
    }
    // The last engine matrix may refer to the loading camera, an interior, or the opposite
    // exterior <-> 3D World Map mode. Zero motion and reset Hi-Z history across those jumps.
    const bool mapTransition = !reflection && (frame.isWorldMap != lastWasWorldMap_);
    if (mapTransition) {
        lastWasWorldMap_ = frame.isWorldMap;
        renderer_.InvalidateHiZHistory();
        if (frame.isWorldMap) {
            worldMapFirstGpuFrame_ = renderer_.NextFrameIndex();
            worldMapStatsLogged_ = false;
        }
    }
    if (!reflection && (mainPasses_ <= frame.eyeIndex || mapTransition)) {
        params.prevViewProj = params.prevViewProjUnjittered = params.viewProjUnjittered;
        params.prevPosAdjust = params.posAdjust;
    }
    if (!reflection && frame.isWorldMap && !worldMapLogged_) {
        worldMapLogged_ = true;
        LogFrameDiagnostic(frame, params, false);
    }
    const auto trace = frame.settings.ImageTrace();
    const bool reference = trace == ImageTraceMode::Reference;
    std::uint64_t terrainCapture{};
    if (!privatePass && !reflection && frame.settings.captureFrame != lastCapture_ && (reference || IsDatasetReady())) {
        lastCapture_ = frame.settings.captureFrame;
        if (lastCapture_ && !captureDir_.empty()) {
            try {
                const auto tick = GetTickCount64();
                const auto file = std::format("SkyrimNanite-View-{}-{}-{}.snview", GetCurrentProcessId(),
                                              tick, lastCapture_);
                viewer::CaptureReplay(captureDir_ / file, *frame.context, params, frame.worldspaceFormId,
                                      frame.settings.grassMaxDistance);
                // With the opt-in dataset resident, also retain the native
                // control's final depth. Objects must contribute to both contours.
                if (!frame.settings.benchmarkRun && !reference && renderer_.HasVirtualTerrain() &&
                    (params.virtualTerrainGrid || !frame.settings.virtualTerrain)) terrainCapture = tick;
                spdlog::info("[Capture] id={} frame={} file={}", lastCapture_, frame.frameNumber, file);
                if (frame.settings.captureSceneColor) {
                    auto color = captureDir_ / file;
                    color.replace_extension(".rgba16f");
                    viewer::CaptureSceneColor(color, *frame.context, params);
                    spdlog::info("[Capture] id={} scene={}", lastCapture_, autocook::Utf8(color.filename()));
                    if (trace != ImageTraceMode::Off)
                        imageTraceId_ = lastCapture_;
                }
                if (!terrainCapture && renderer_.HasVirtualTerrain()) spdlog::default_logger()->flush();
            } catch (const std::exception& e) {
                spdlog::warn("[Capture] id={} failed: {}", lastCapture_, e.what());
            }
        }
    }
    // Leave both the main view and reflections entirely with the game for
    // this explicit observation. The replay captured above is pre-composite.
    if (reference)
        return;
    const bool compare = !reflection && !privatePass && !photo::Locked(frame.settings) && IsDatasetReady();
    params.fullGeometry &= compare && renderer_.FullGeometryBatches() && params.distantRenderScale == 1.f;
    params.finerNeedles &= compare;
    if (!reflection && !privatePass && (params.fullGeometry || photoSources_.Status().state != photo::TextureState::Off)) {
        photoSources_.BeforeDraw(params, frame.context, frame.sourceTextures && compare, dataDir_ / "Shaders",
                                 renderer_.ConditionVisibilityMask());
    }
    // A recording is optional. A full disk or a failed readback must never
    // trip the outer render failure path or disable the distant world.
    std::optional<photo::SpotCapture> spot;
    if (compare && frame.recordSpot && frame.sourceTextures &&
        (!params.photoTextures || !params.photoTextures->lookup)) {
        frame.recordSpot->Set(false, "Source textures not ready. Hold the camera still.");
    } else if (compare && frame.recordSpot) {
        try {
            spot.emplace().Begin(captureDir_, frame, params, params.fullGeometry, params.finerNeedles,
                                 parents_.get(), renderer_.ConditionVisibilityMask());
        } catch (const std::exception& e) {
            spot.reset();
            frame.recordSpot->Set(false, e.what());
            spdlog::warn("[Photo] Input capture failed: {}", e.what());
        }
    }
    if (!hasHiddenFormIds_ || !std::ranges::equal(lastHiddenFormIds_, frame.hiddenFormIds)) {
        renderer_.SetHiddenFormIds(frame.hiddenFormIds);
        lastHiddenFormIds_.assign(frame.hiddenFormIds.begin(), frame.hiddenFormIds.end());
        hasHiddenFormIds_ = true;
    }
    const bool tracing = !reflection && frameHitch.Active();
    if (!reflection && !privatePass) {
        if (auto m = renderer_.MeasureTerrain(frame.settings.benchmarkRun, FrameBenchmark::warmup,
                                               FrameBenchmark::samples, frame.terrainCheckMs)) {
            spdlog::info("[TerrainBench] run={} samples={} drawn={} rejected={} mainCpuMs={:.5f} mainGpuMs={:.5f} "
                         "terrainCpuMs={:.5f} terrainGpuMs={:.5f} terrainBytes={} terrainCheckMs={:.5f}",
                         m->run, m->samples, m->drawn, m->rejected, m->mainCpuMs, m->mainGpuMs, m->terrainCpuMs,
                         m->terrainGpuMs, m->gpuBytes, m->terrainCheckMs);
            spdlog::info("[TerrainTimes] run={} samples={} mainCpuP95Ms={:.5f} mainGpuP95Ms={:.5f} "
                         "threadMedianMs={:.5f} threadP95Ms={:.5f} threadPeakMs={:.5f} "
                         "gpuMedianMs={:.5f} gpuP95Ms={:.5f} gpuPeakMs={:.5f}",
                         m->run, m->samples, m->mainThread.p95, m->mainGpu.p95, m->terrainThread.median,
                         m->terrainThread.p95, m->terrainThread.peak, m->terrainGpu.median, m->terrainGpu.p95,
                         m->terrainGpu.peak);
            spdlog::info("[TerrainWork] run={} drawn={} readbacks={} stagingBytes={} triangles={} peakTriangles={} "
                         "rescued={} stitches={} peakResident={} peakPaint={} uploads={} paintUploads={}",
                         m->run, m->drawn, m->readbacks, m->stagingBytes, m->triangles, m->peakTriangles, m->rescued,
                         m->stitches, m->peakResident, m->peakPaint, m->uploads, m->paintUploads);
            spdlog::default_logger()->flush();
        }
    }
    const auto before = renderer_.NextFrameIndex();
    const auto grassBefore = tracing ? renderer_.GrassInfo().windowUpdates : 0;
    if (!reflection && mainPasses_ == 0 && frame.device) {
        const HRESULT lost = frame.device->GetDeviceRemovedReason();
        if (FAILED(lost))
            throw std::runtime_error(std::format("the graphics device was already lost (0x{:08X}) before Main pass #1",
                                                 static_cast<unsigned>(lost)));
    }
    PollPendingShadowDag();
    if (params.softwareRaster && (!params.forceSm5Raster || params.softwareRasterMasked)) {
        RequestAsyncSwRasterShaders(!params.forceSm5Raster, params.softwareRasterMasked);
    }
    if (params.naniteShadowLod && !renderer_.HasSunDagShaders()) {
        RequestAsyncShadowShaderPrewarm();
        params.naniteShadowLod = false; // Stay on legacy DistantSun until off-thread shaders are installed (0 render-thread disk scans).
    }
    const float det = DirectX::XMVectorGetX(DirectX::XMMatrixDeterminant(DirectX::XMLoadFloat4x4(&frame.viewProjMat)));
    if ((!reflection && !frame.mainDSV) || !std::isfinite(det) || det == 0.0f ||
        !std::isfinite(frame.viewport.Width) || !std::isfinite(frame.viewport.Height) ||
        !(privatePass ? renderer_.PrewarmExternalView(params) : renderer_.RenderIntoExternalTargets(params))) {
        if (!reflection && !frame.isWorldMap) {
            ready_.store(false);
            resumedReady_ = false;
        }
        if (failedPasses_++ % 600 == 0)
            spdlog::warn("{} pass skipped #{}: unusable targets (main={} pass={} rt={}x{} viewport=({}, {}, {}x{}) "
                         "boundViewports={} synthesized={} zNear={})",
                         reflection ? "Reflection" : "Main", failedPasses_, static_cast<const void*>(frame.mainRTV),
                         static_cast<const void*>(frame.passRTV), frame.rtWidth, frame.rtHeight,
                         frame.viewport.TopLeftX, frame.viewport.TopLeftY, frame.viewport.Width,
                         frame.viewport.Height, frame.boundViewportCount, frame.viewportSynthesized, params.zNear);
        return;
    }
    if (!sunDagErrLogged_ && !renderer_.LastSunDagError().empty()) {
        sunDagErrLogged_ = true;
        spdlog::warn("DistantSun Cluster-DAG shader failure (using legacy DistantSun): {}", renderer_.LastSunDagError());
    }
    if (static float bias{}; std::exchange(bias, renderer_.UpscalerMipBias()) != renderer_.UpscalerMipBias())
        spdlog::info("Distant rock and walls use the upscaler's mip bias {}", renderer_.UpscalerMipBias());
    if (reflection)
        lastReflectionSucceeded_ = true;
    // Only use same-pass CPU metadata. Private warmup can return successfully
    // without drawing, in which case the previous pass's numbers are stale.
    if (tracing && renderer_.NextFrameIndex() != before) {
        const auto& gi = renderer_.GrassInfo();
        frameHitch.NoteGrass(grassBefore, gi.windowUpdates, gi.lastWindowUpdateMs);
        const auto& gs = renderer_.StreamingStats();
        if (gs.enabled)
            frameHitch.NoteStreaming(gs.cpuMsThisFrame, gs.cpuWaitMsThisFrame, gs.streamedInThisFrame,
                                     gs.pendingRequests, gs.poolBlockedThisFrame);
    }
    // A World Map overflow disables only 3D World Map for the session; never tear down exterior distance.
    if (const auto& wmRejected = renderer_.RejectedWorldMapFrame()) {
        spdlog::warn("[WorldMap] GPU work-buffer overflow on map frame {} (valid={} overflow=0x{:X} triangles={} "
                     "candidates={}); disabling 3D World Map for this session while keeping exterior distance intact",
                     wmRejected->frameIndex, wmRejected->valid, wmRejected->OverflowFlags(),
                     wmRejected->VisibleTriangles(), wmRejected->raw[viewer::kStatCandidateClusters]);
        worldMapOverflowed_.store(true, std::memory_order_relaxed);
        renderer_.ClearRejectedWorldMapFrame();
    }
    if (!reflection && frame.isWorldMap && !worldMapStatsLogged_) {
        const auto& st = renderer_.LatestMainStats();
        if (st.valid && st.frameIndex >= worldMapFirstGpuFrame_) {
            worldMapStatsLogged_ = true;
            const auto& tm = renderer_.LatestTimings();
            spdlog::info("[WorldMap] GPU stats frame={}: visibleInstances={} dagSelected={} drawnClusters={} "
                         "visibleTris={} candidates={} overflow=0x{:X} totalMs={:.3f}",
                         st.frameIndex, st.VisibleInstances(), st.DagSelectedClusters(), st.DrawnClusters(),
                         st.VisibleTriangles(), st.raw[viewer::kStatCandidateClusters], st.OverflowFlags(),
                         tm.valid ? tm.totalMs : 0.0);
        }
    }
    // Readbacks are asynchronous. A completed main failure can surface in
    // a later main or reflection callback. Revoke suppression for the next
    // traversal and keep native LOD until a new exterior activation.
    if (const auto& rejected = renderer_.RejectedMainFrame()) {
        // A lost device also makes the counters unreadable. Name it, so the
        // log does not read like a bad frame of ours.
        if (const HRESULT lost = frame.device ? frame.device->GetDeviceRemovedReason() : S_OK; FAILED(lost))
            throw std::runtime_error(std::format("the graphics device was lost (0x{:08X}) by main frame {}",
                                                 static_cast<unsigned>(lost), rejected->frameIndex));
        // A safety readback can combine overflow bits from several main
        // views. Only the final view contributes the triangle count.
        throw std::runtime_error(std::format("main readback through frame {} rejected (valid={} overflow=0x{:X} lastRequestedTriangles={})",
                                             rejected->frameIndex, rejected->valid, rejected->OverflowFlags(),
                                             rejected->VisibleTriangles()));
    }
    if (privatePass) {
        handoff_.warmed = true;
        firstPublicFrame_ = renderer_.NextFrameIndex();
        if (firstPublicFrame_ != before) ++privatePasses_;
        gpuStatsLogged_ = false;
        return;
    }
    if (!reflection) {
        ready_.store(true);
        resumedReady_ = false;
        // The normal replay holds the engine depth before composition. Retain the
        // paired result for hole and silhouette checks only on a requested capture.
        if (terrainCapture) {
            try {
                const auto file = std::format("SkyrimNanite-View-{}-{}-{}.terrain", GetCurrentProcessId(),
                                              terrainCapture, lastCapture_);
                viewer::CaptureReplay(captureDir_ / file, *frame.context, params, frame.worldspaceFormId,
                                      frame.settings.grassMaxDistance);
                if (params.virtualTerrainGrid) {
                    const auto stats = renderer_.ReadbackTerrainStats();
                    const auto [x, y] = *params.virtualTerrainGrid;
                    spdlog::info("[TerrainCapture] id={} frame={} grid={},{} triangles={} deferred={} rescued={} "
                                 "resident={} uploaded={} bytes={} stitches={} file={}", lastCapture_, frame.frameNumber, x, y,
                                 stats.triangles(), stats.deferred, stats.rescued, stats.resident, stats.uploaded,
                                 stats.gpuBytes, stats.stitches, file);
                } else {
                    spdlog::info("[TerrainControl] id={} frame={} file={}", lastCapture_, frame.frameNumber, file);
                }
                spdlog::default_logger()->flush();
            } catch (const std::exception& e) {
                spdlog::warn("[TerrainCapture] id={} failed: {}", lastCapture_, e.what());
            }
        }
        if (params.photoTextures && params.photoTextures->survey)
            photoSources_.AfterDraw(params, frame.context, sourceCatalog_, dataDir_,
                                    upload_ ? upload_->dir : WorldDirectory(uploadedWorld_),
                                    uploadedWorld_, fullPlugins_, lightPlugins_);
        if (spot) {
            try {
                spot->Finish(frame, params);
                const auto name = spot->Name();
                frame.recordSpot->Set(true, name.c_str());
                spdlog::info("[Photo] spot={} frame={} full={} finer={} batches={} camera=({:.1f},{:.1f},{:.1f}) sourceDDS={}",
                             name, frame.frameNumber, params.fullGeometry, params.finerNeedles,
                             params.fullGeometry ? renderer_.FullGeometryBatches() : 0,
                             params.cameraWorldPos.x, params.cameraWorldPos.y, params.cameraWorldPos.z,
                             bool(params.photoTextures && params.photoTextures->lookup));
            } catch (const std::exception& e) {
                frame.recordSpot->Set(false, e.what());
                spdlog::warn("[Photo] Output capture failed: {}", e.what());
            }
        }
        const auto& gi = renderer_.GrassInfo();
        if (!grassFallbackLogged_ && gi.cardOrder == viewer::GrassCardOrder::Append) {
            grassFallbackLogged_ = true;
            spdlog::warn("Distant grass: window exceeds ordered card capacity, using append order "
                         "({} cells, {} instances)", gi.windowCells, gi.windowInstances);
        }
    }
    const auto count = reflection ? ++reflectionPasses_ : ++mainPasses_;
    if (count == 1 || count == 600) // pass 600 = settled gameplay frame (pass 1 can be the fade-in)
        LogFrameDiagnostic(frame, params, reflection);
    if (!reflection && !privatePass && !params.isWorldMap) {
        auto snap = DescribeFeatureState(frame.settings, frame.frameNumber);
        snap.reqSw = params.softwareRaster;
        snap.reqSwMasked = params.softwareRasterMasked;
        snap.reqForceSm5 = params.forceSm5Raster;
        snap.reqUnifiedVis = params.unifiedVisBuffer;
        snap.reqStreamedMat = params.streamedMaterials;
        snap.reqGpuBvh = params.gpuBvhCull;
        snap.reqGpuBvhMinClusters = params.gpuBvhMinClusters;
        bool shouldLog = !lastParityState_;
        if (!shouldLog) {
            shouldLog = ShouldLogParityStateChange(*lastParityState_, snap,
                                                   shadowSubInactiveStreak_, rasterJitterStreak_);
        } else {
            shadowSubInactiveStreak_ = 0u;
            rasterJitterStreak_ = 0u;
        }
        if (shouldLog) {
            lastParityState_ = snap;
            spdlog::info("[ParityState] pass={} {}", count, snap.Format());
        }
    }
    if (!reflection && (count == 1 || count == 60 || count == 600)) {
        if (params.unifiedVisBuffer && !privatePass && params.debugMode == viewer::DebugMode::Lit &&
            !params.fullGeometry && !renderer_.UsingUnifiedVisBuffer()) {
            static bool warnedUnifiedFallback = false;
            if (!warnedUnifiedFallback) {
                warnedUnifiedFallback = true;
                spdlog::warn("[UnifiedVisBuffer] Requested in config but inactive (using legacy path); restart or check shader/device init logs.");
            }
        }
        if (params.streamedMaterials && !privatePass && params.debugMode == viewer::DebugMode::Lit &&
            !params.fullGeometry && !renderer_.UsingStreamedMaterials()) {
            static bool warnedStreamFallback = false;
            if (!warnedStreamFallback) {
                warnedStreamFallback = true;
                spdlog::warn("[StreamedMaterials] Requested in config but inactive (using .satl fallback); restart or check VFS/catalog/init logs.");
            }
        }
        spdlog::info("[TreeSway] pass={} enabled={} strength={:.2f} windSpeed={:.2f} dir=({:.2f},{:.2f}) amp={:.1f} t={:.2f}",
                     count, frame.settings.treeSway, frame.settings.treeSwayStrength, frame.windSpeed,
                     params.treeWind.x, params.treeWind.y, params.treeWind.z, params.treeWind.w);
        if (params.nativeLighting)
            spdlog::info("[SnowCover] pass={} enabled={} compiled={} active={} t38={} t44={}",
                         count, frame.settings.csSnowCover, renderer_.NativeSnowCoverCompiled(),
                         renderer_.NativeSnowCoverActive(), params.nativeLighting->textures[38] != nullptr,
                         params.nativeLighting->textures[44] != nullptr);
    }
    if (!reflection && renderer_.UsingStreamedMaterials() &&
        (count == 1 || count == 60 || count == 600 || (count % 3600 == 0))) {
        const auto ms = renderer_.MaterialStreamingStats();
        spdlog::info("[StreamedMaterials] pass={} resident={}(d={},n={}) banks={} bankMB={:.1f}/{:.1f} readMB={:.1f} pending={} errors={} streamed={} demotedMip0={} evicted={} denied={}",
                     count, ms.residentKeys, ms.residentDiffuseKeys, ms.residentNormalKeys, ms.activeBanks,
                     static_cast<double>(ms.bankAllocatedBytes) / 1048576.0,
                     static_cast<double>(ms.poolBudgetBytes) / 1048576.0,
                     static_cast<double>(ms.readBytesTotal) / 1048576.0,
                     ms.pendingReads, ms.readErrorsTotal,
                     ms.streamedInTotal, ms.demotedMip0Total, ms.evictedTotal, ms.deniedKeys);
    }
    // Not at the upload: grass and targets are created by the first draw, and the game's own textures follow later.
    if (!reflection && (count == 1 || count == 600))
        spdlog::info(DescribeVideoMemory(MeasureVideoMemory(), renderer_.QueryVideoMemory()));
    const auto& t = renderer_.LatestTimings();
    const auto& st = renderer_.LatestStats();
    if (!reflection && params.smoothCellHandoff) {
        if (const auto sample = renderer_.CellFadeResult())
            spdlog::info("[CellFade] frame={} changedCells={} firstBlendPixels={}",
                         sample->frame, sample->cells, sample->pixels);
    }
    if (!reflection && (terrainActive_ != renderer_.TerrainShadowReady() || count == 1)) {
        terrainActive_ = renderer_.TerrainShadowReady();
        spdlog::info("[Terrain] requested={} active={} towardSun={} frame={}", params.terrainShadows,
                     terrainActive_, V3(params.sunDir), frame.frameNumber);
    }
    if (!reflection && (count == 1 || count == 600) &&
        (params.staticLights || params.surfaceMasks || params.shadowOverlap)) {
        spdlog::info("[Surface] lampsActive={} masksActive={} overlapRequested={} compactRequested={}",
                     renderer_.StaticLightsActive(), renderer_.SurfaceMasksActive(), params.shadowOverlap,
                     frame.settings.compactWorkBuffers);
    }
    if (!reflection && (count == 1 || count == 600) &&
        (params.nativeDetail || params.wideDetail || params.predictiveStreaming || params.landSurface ||
         params.distantSunShadows || params.smoothCellHandoff)) {
        spdlog::info("[Continuity] detail={} LAND={} sunReady={} sunFailed={} refreshes={} historyReady={} "
                     "wideDetail={} predictiveStreaming={}",
                     params.nativeDetail, params.landSurface && renderer_.LandSurfaceReady(),
                     renderer_.DistantSunReady(), renderer_.DistantSunFailed(), renderer_.DistantSunRefreshes(),
                     renderer_.CellHistoryReady(), params.wideDetail, params.predictiveStreaming);
        if (renderer_.DistantSunFailed())
            spdlog::warn("[DistantSun] Allocate failed at {} (0x{:08X})",
                         renderer_.DistantSunFailStage() ? renderer_.DistantSunFailStage() : "unknown",
                         static_cast<unsigned>(renderer_.DistantSunFailHr()));
    }
    // Stats/timings come from a non-blocking readback ring: they resolve a few frames after the first pass.
    // Both rings can still describe a private submission after transfer.
    if (firstPublicFrame_ && (st.frameIndex < firstPublicFrame_ || t.frameIndex < firstPublicFrame_))
        return;
    const bool firstStats = !reflection && !gpuStatsLogged_ && st.valid;
    if (firstStats || count == 1 || count % 600 == 0) {
        gpuStatsLogged_ |= firstStats;
        spdlog::info("{} pass #{} (frame {}, debugMode {}): stats valid={} frame {}: GPU total {:.3f} ms "
                     "[p1 cull {:.3f} draw {:.3f} hiz {:.3f} | p2 cull {:.3f} draw {:.3f} hiz {:.3f} | composite {:.3f}], {} draws, "
                     "visibleInstances={} cellCulledInstances={} hizCulledInstances={} dagSelected={} drawnClusters={} "
                     "visibleTris={} frustumCulled={} coneCulled={} hizCulled={} phase2Rescued={} avgLod={:.2f} "
                     "overflowFlags=0x{:X} suppressed obj/tree={}/{} excludedCells={}",
                     reflection ? "Reflection" : "Main", count, frame.frameNumber, frame.settings.debugMode, st.valid,
                     st.frameIndex, t.totalMs, t.phase1CullMs, t.phase1DrawMs, t.hizBuild1Ms, t.phase2CullMs,
                     t.phase2DrawMs, t.hizBuild2Ms, t.compositeMs, renderer_.IndirectDrawCallsLastFrame(), st.VisibleInstances(),
                     st.CellCulledInstances(), st.HiZCulledInstances(), st.DagSelectedClusters(), st.DrawnClusters(),
                     st.VisibleTriangles(), st.FrustumCulledClusters(), st.ConeCulledClusters(),
                     st.HiZCulledClusters(), st.Phase2RescuedClusters(), st.AverageLodLevel(), st.OverflowFlags(),
                     frame.suppressedObjects, frame.suppressedTrees,
                     frame.activeCells ? frame.activeCells->excludedCount : 0u);
        if (params.reuseGrass) {
            const auto [views, full] = renderer_.ReuseCounts();
            spdlog::info("[Reuse] {} views, {} drawn in full, last section edges {}", views, full, renderer_.ReuseEdges());
        }
        const auto& gs = renderer_.StreamingStats();
        if (!reflection && gs.enabled)
            spdlog::info("Geometry streaming: pool {:.1f} / {:.1f} MB, resident groups {} / {} (pinned roots {}, {:.1f} MB), "
                         "this frame +{} streamed / -{} evicted ({:.2f} MB, {:.3f} ms CPU), pending {}, totals {} streamed / {} "
                         "evicted, feedback frame {} (dropped {})",
                         gs.poolUsedMB, gs.poolBudgetMB, gs.residentGroups, gs.totalGroups, gs.pinnedRootGroups, gs.pinnedMB,
                         gs.streamedInThisFrame, gs.evictedThisFrame, gs.uploadedMBThisFrame, gs.cpuMsThisFrame,
                         gs.pendingRequests, gs.totalStreamedIn, gs.totalEvicted, gs.feedbackFrame, gs.feedbackDropped);
        if (!reflection && gs.enabled && params.predictiveStreaming)
            spdlog::info("[Prediction] frame={} prefetchRequests={} prefetchedThisFrame={} totalPrefetched={} "
                         "totalPrefetchHits={} prefetchDiscards={}",
                         frame.frameNumber, gs.prefetchRequests, gs.prefetchedThisFrame, gs.totalPrefetched,
                         gs.totalPrefetchHits, gs.prefetchDiscards);
        if (!reflection && gs.diskBacked)
            spdlog::info("Disk streaming: {} reads ({:.1f} MB, {:.0f} ms worker I/O), {} in flight, {} payloads ready "
                         "({:.1f} MB), {} deferred this frame, {} errors, {} open .snan handles",
                         gs.diskReadsTotal, gs.diskReadMBTotal, gs.diskReadMsTotal, gs.diskReadsInFlight,
                         gs.diskPayloadsReady, gs.diskReadyMB, gs.diskDeferredThisFrame, gs.diskReadErrors,
                         gs.openFileHandles);
        if (!reflection && renderer_.HasGrass()) {
            const auto& gi = renderer_.GrassInfo();
            spdlog::info("Distant grass: window {} cells / {} instances ({} rebuilds, last {:.3f} ms), "
                         "GPU {:.3f} ms, cardOrder={}", gi.windowCells, gi.windowInstances, gi.windowUpdates,
                         gi.lastWindowUpdateMs, t.grassMs, gi.CardOrderName());
        }
    }
} catch (const std::exception& e) {
    ready_.store(false);
    resumedReady_ = false;
    lastReflectionSucceeded_ = false;
    uploadedWorld_ = 0;
    parents_.reset();
    ReleaseExterior();
    spdlog::error("Rendering {:08X} failed, keeping vanilla LOD: {}", requestedWorld_, e.what());
}

bool NaniteRuntimeBackend::SetParentMask(const world::ParentCatalog& catalog, std::span<const std::uint32_t> words) {
    return uploadedWorld_ && uploadedWorld_ == requestedWorld_ && parents_.get() == &catalog &&
           renderer_.SetConditionVisibilityMask(words);
}

void NaniteRuntimeBackend::OnRenderDistantWorld(const SkyrimFrameSnapshot& frame) {
    imageTraceId_ = 0;
    Render(frame, false);
}

void NaniteRuntimeBackend::OnRenderOverlays(const SkyrimFrameSnapshot& frame) {
    if (IsDatasetReady()) renderer_.RenderOverlays(MakeRenderParams(frame, false));
}

bool NaniteRuntimeBackend::OnCaptureBeforeFog(ID3D11RenderTargetView* color, ID3D11ShaderResourceView* deferredColor) {
    if (!IsDatasetReady() || !renderer_.CaptureBeforeFog(color, deferredColor))
        return false;
    if (deferredColor && renderer_.HasFogMask()) {
        static bool logged = false;
        if (!logged) {
            spdlog::info("[ImageFog] captured full-resolution RGB mask before native fog");
            logged = true;
        }
    }
    return true;
}

bool NaniteRuntimeBackend::OnRepairWaterHorizon(ID3D11RenderTargetView* color, ID3D11DepthStencilView* depth,
                                                const D3D11_VIEWPORT& viewport, ID3D11ShaderResourceView* postZ,
                                                const viewer::NativeFogInput* fog) {
    return IsDatasetReady() && renderer_.RepairWaterHorizon(color, depth, viewport, postZ, fog);
}

void NaniteRuntimeBackend::OnRenderWaterReflection(const SkyrimFrameSnapshot& frame) {
    Render(frame, true);
}

void NaniteRuntimeBackend::OnShutdown() {
    streamedMaterialsAtStart_ = false;
    streamedMaterialsMountFailed_ = false;
    smallCard_ = false;
    uploadedKeepWhitelistFull_ = false;
    lastParityState_.reset();
    lastTreeWind_ = {0.0f, 0.0f, 0.0f, 0.0f};
    lastCameraWorldPos_ = {0.0f, 0.0f, 0.0f};
    hasLastCameraWorldPos_ = false;
    photoSources_.Shutdown();
    sourceCatalog_.reset();
    ShutdownShadowDagWorker();
    {
        std::scoped_lock lock(shadowDagCacheLock_);
        shadowDagCache_.clear();
        shadowDagCacheLru_.clear();
        shadowDagCacheBytes_ = 0;
    }
    shadowDagBlobsPrewarmed_.store(false, std::memory_order_release);
    shadowDagPrewarmRequested_.store(false, std::memory_order_release);
    sunDagErrLogged_ = false;
    StopLoaders();
    handoff_ = {};
    upload_.reset();
    parents_.reset();
    ready_.store(false);
    resumedReady_ = false;
    shadowReady_.store(false);
    atlasSlices_.clear();
    {
        std::scoped_lock lock(shadowDagLock_);
        pendingShadowShaders_.clear();
        pendingSunDagShaders_.clear();
        pendingSwRasterShaders_.clear();
        shadowShadersReady_.store(false, std::memory_order_release);
        sunDagShadersReady_.store(false, std::memory_order_release);
        swRasterShadersReady_.store(false, std::memory_order_release);
        swMaskedFailedGen_.store(UINT64_MAX, std::memory_order_release);
        shadowDevice_.Reset();
    }
    swMaskedAttemptedGen_ = UINT64_MAX;
    swOpaqueNvapiAttemptedGen_ = UINT64_MAX;
    shadowBatcher_.Shutdown();
    shadowInitialized_ = false;
    renderer_.Shutdown();
    initialized_ = false;
    requestedWorld_ = uploadedWorld_ = 0;
    requestedEditorId_.clear();
    tileCoverage_.reset();
    lastWasWorldMap_ = false;
    worldMapLogged_ = false;
    worldMapStatsLogged_ = false;
    worldMapFirstGpuFrame_ = 0;
    worldMapOverflowed_.store(false, std::memory_order_relaxed);
    lastReflectionSucceeded_ = true;
    hasHiddenFormIds_ = false;
    lastHiddenFormIds_.clear();
    lastParityState_.reset();
    lastTreeWind_ = {0.0f, 0.0f, 0.0f, 0.0f};
    lastCameraWorldPos_ = {0.0f, 0.0f, 0.0f};
    hasLastCameraWorldPos_ = false;
    spdlog::info("Nanite renderer shutdown");
    if (auto logger = spdlog::default_logger())
        logger->flush();
}

RasterStatus NaniteRuntimeBackend::MainRasterStatus() const {
    // A reflection can finish in the same poll. The main query owns both
    // its counters and its raster mode, even if later submissions were skipped.
    const auto& st = renderer_.LatestMainStats();
    if (!IsDatasetReady() || !st.valid || st.frameIndex < firstPublicFrame_) return {};
    const auto sw = st.raw[viewer::kStatSoftwareTriangles];
    using Mode = RasterStatus::Mode;
    using Backend = viewer::RasterBackend;
    Mode mode = Mode::Hardware;
    if (st.rasterBackend == Backend::Coverage) mode = Mode::Coverage;
    else if (st.rasterBackend == Backend::Nvapi || st.nvapi) mode = Mode::Nvapi;
    else if (st.rasterBackend == Backend::Sm5 || sw) mode = Mode::Sm5;
    return {mode, sw, st.VisibleTriangles() - sw};
}

bool NaniteRuntimeBackend::IsDatasetReady() const {
    // A dataset that is on the GPU but cannot be drawn (unusable targets) must never hide vanilla LOD.
    return ready_.load();
}

bool NaniteRuntimeBackend::NeedsAtlasReload(const Config& settings) const {
    if (!initialized_ || !smallCard_ || !settings.enabled || !requestedWorld_ ||
        uploadedWorld_ != requestedWorld_ || !ready_.load())
        return false;
    const UploadSettings wanted(settings, streamedMaterialsAtStart_, EffectiveStreamedMaterials(settings), smallCard_);
    return uploadedKeepWhitelistFull_ != wanted.keepWhitelistFull;
}

void NaniteRuntimeBackend::PollPendingDataset(const Config& settings) {
    if (initialized_ && requestedWorld_) {
        UploadPendingDataset(settings);
        if (NeedsAtlasReload(settings) && !HasPendingDataset()) {
            const UploadSettings wanted(settings, streamedMaterialsAtStart_, EffectiveStreamedMaterials(settings), smallCard_);
            spdlog::info("[Atlas] <=8 GB ActiveCellWhitelist full-res cliff promotion changed ({} -> {}); "
                         "reloading exterior {:08X}",
                         uploadedKeepWhitelistFull_, wanted.keepWhitelistFull, requestedWorld_);
            ready_.store(false);
            resumedReady_ = false;
            uploadedWorld_ = 0;
            parents_.reset();
            emittance_.reset();
            ReleaseExterior();
            StartLoad(requestedWorld_, settings);
        }
    }
    PollPendingShadowDag();
}

bool NaniteRuntimeBackend::HasPendingDataset() const {
    std::unique_lock lock(pendingLock_, std::try_to_lock);
    return lock && (pending_ || discardSuspended_);
}

bool NaniteRuntimeBackend::IsResumedReady() const {
    return resumedReady_;
}

NaniteRuntimeBackend::ShadowDagCacheKey NaniteRuntimeBackend::HashShadowMesh(const snan::ShadowMeshData& m) noexcept {
    auto fnv64 = [](std::uint64_t seed, const void* data, std::size_t bytes) noexcept {
        std::uint64_t h = seed;
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    };
    ShadowDagCacheKey k{};
    k.vertCount = static_cast<std::uint32_t>(m.vertices.size());
    k.idxCount = static_cast<std::uint32_t>(m.indices.size());
    k.flags = (m.isAlphaTest ? 1u : 0u) | (m.isDoubleSided ? 2u : 0u);
    std::memcpy(&k.alphaBits, &m.alphaThreshold, sizeof(k.alphaBits));
    std::uint64_t h1 = 14695981039346656037ull;
    std::uint64_t h2 = 0x9E3779B97F4A7C15ull;
    if (!m.vertices.empty()) {
        h1 = fnv64(h1, m.vertices.data(), m.vertices.size() * sizeof(snan::ShadowVertex));
        h2 = fnv64(h2, m.vertices.data(), m.vertices.size() * sizeof(snan::ShadowVertex));
    }
    if (!m.indices.empty()) {
        h1 = fnv64(h1 ^ 0x517CC1B727220A95ull, m.indices.data(), m.indices.size() * sizeof(std::uint32_t));
        h2 = fnv64(h2 ^ 0xBF58476D1CE4E5B9ull, m.indices.data(), m.indices.size() * sizeof(std::uint32_t));
    }
    k.h1 = h1;
    k.h2 = h2;
    return k;
}

std::size_t NaniteRuntimeBackend::EstimateShadowAssetBytes(const SnanAsset& a) noexcept {
    return sizeof(SnanAsset) +
           a.vertices.size() * sizeof(SnanGpuVertex) +
           a.packedTriangles.size() * sizeof(std::uint32_t) +
           a.clusters.size() * sizeof(SnanGpuCluster) +
           a.groups.size() * sizeof(SnanGpuGroup) +
           a.materials.size() * sizeof(SnanMaterialRecord);
}

void NaniteRuntimeBackend::RequestAsyncShadowShaderPrewarm() {
    if (renderer_.HasSunDagShaders() ||
        shadowDagPrewarmRequested_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    try {
        std::scoped_lock lock(shadowDagLock_);
        if (!shadowDagWorker_.joinable()) {
            shadowDagStopRequested_ = false;
            shadowDagWorker_ = std::thread([this] { RunShadowDagWorker(); });
        }
        shadowWantSunDagShader_ = true;
        shadowDagPrewarmOnly_ = true;
    } catch (const std::exception& e) {
        spdlog::warn("Stage 3a shadow shader prewarm thread start failed ({}); keeping legacy DistantSun", e.what());
        return;
    } catch (...) {
        spdlog::warn("Stage 3a shadow shader prewarm thread start failed; keeping legacy DistantSun");
        return;
    }
    shadowDagCv_.notify_one();
}

void NaniteRuntimeBackend::CancelPendingShadowDag() {
    shadowDagGeneration_.fetch_add(1u, std::memory_order_acq_rel);
    std::scoped_lock lock(shadowDagLock_);
    queuedShadowDagJob_.reset();
    pendingShadowDag_.reset();
    shadowPendingEvictions_.clear();
    shadowDagReady_.store(false, std::memory_order_release);
    shadowDagInFlight_.store(false, std::memory_order_release);
}

void NaniteRuntimeBackend::ShutdownShadowDagWorker() {
    shadowDagGeneration_.fetch_add(1u, std::memory_order_acq_rel);
    {
        std::scoped_lock lock(shadowDagLock_);
        shadowDagStopRequested_ = true;
        shadowDagPrewarmOnly_ = false;
        shadowWantDagShader_ = false;
        shadowWantSwShader_ = false;
        shadowWantVsmShader_ = false;
        shadowWantMvShader_ = false;
        shadowWantSunDagShader_ = false;
        shadowWantSwOpaqueNvapi_ = false;
        shadowWantSwMasked_ = false;
        queuedShadowDagJob_.reset();
        pendingShadowDag_.reset();
        pendingShadowShaders_.clear();
        pendingSunDagShaders_.clear();
        pendingSwRasterShaders_.clear();
        shadowPendingEvictions_.clear();
        shadowDagReady_.store(false, std::memory_order_release);
        shadowShadersReady_.store(false, std::memory_order_release);
        sunDagShadersReady_.store(false, std::memory_order_release);
        swRasterShadersReady_.store(false, std::memory_order_release);
        swMaskedFailedGen_.store(UINT64_MAX, std::memory_order_release);
        shadowDagInFlight_.store(false, std::memory_order_release);
    }
    shadowDagCv_.notify_all();
    if (shadowDagWorker_.joinable()) {
        shadowDagWorker_.join();
    }
    std::scoped_lock lock(shadowDagLock_);
    shadowDagStopRequested_ = false;
    shadowDagWorkerBusy_ = false;
}

void NaniteRuntimeBackend::RunShadowDagWorker() {
    for (;;) {
        std::unique_ptr<ShadowDagJob> job;
        bool prewarmOnly = false;
        bool wantDag = false, wantSw = false, wantVsm = false, wantMv = false, wantSunDag = false;
        bool wantSwOpaqueNvapi = false, wantSwMasked = false;
        viewer::RendererConfig swCfg{};
        std::filesystem::path swDir;
        std::uint64_t swGen = 0u;
        Microsoft::WRL::ComPtr<ID3D11Device> dev;
        {
            std::unique_lock lock(shadowDagLock_);
            shadowDagCv_.wait(lock, [&] {
                return shadowDagStopRequested_ || queuedShadowDagJob_ != nullptr || shadowDagPrewarmOnly_ ||
                       shadowWantDagShader_ || shadowWantSwShader_ || shadowWantVsmShader_ || shadowWantMvShader_ ||
                       shadowWantSunDagShader_ || shadowWantSwOpaqueNvapi_ || shadowWantSwMasked_;
            });
            if (shadowDagStopRequested_) {
                return;
            }
            job = std::move(queuedShadowDagJob_);
            prewarmOnly = shadowDagPrewarmOnly_;
            shadowDagPrewarmOnly_ = false;
            wantDag = std::exchange(shadowWantDagShader_, false);
            wantSw = std::exchange(shadowWantSwShader_, false);
            wantVsm = std::exchange(shadowWantVsmShader_, false);
            wantMv = std::exchange(shadowWantMvShader_, false);
            wantSunDag = std::exchange(shadowWantSunDagShader_, false);
            wantSwOpaqueNvapi = std::exchange(shadowWantSwOpaqueNvapi_, false);
            wantSwMasked = std::exchange(shadowWantSwMasked_, false);
            swCfg = swRasterReqConfig_;
            swDir = swRasterReqShaderDir_;
            swGen = swRasterReqGeneration_;
            dev = shadowDevice_;
            shadowDagWorkerBusy_ = true;
        }

        const auto clearBusy = [&]() {
            std::scoped_lock lock(shadowDagLock_);
            shadowDagWorkerBusy_ = false;
            shadowDagIdleCv_.notify_all();
        };

        try {
            const auto shaderDir = dataDir_ / "Shaders";
            if (wantSwOpaqueNvapi || wantSwMasked) {
                // Isolate SW raster compilation exceptions so shadow shader jobs in the same wake-up still run (L5).
                try {
                    std::string swErr;
                    const auto& useDir = swDir.empty() ? shaderDir : swDir;
                    auto swPrepared = viewer::D3D11NaniteRenderer::PrepareSwRasterShadersOffThread(
                        dev.Get(), useDir, swCfg, wantSwOpaqueNvapi, wantSwMasked, swGen, &swErr);
                    if (swPrepared) {
                        std::scoped_lock lock(shadowDagLock_);
                        if (!shadowDagStopRequested_) {
                            pendingSwRasterShaders_.push_back(std::move(swPrepared));
                            swRasterShadersReady_.store(true, std::memory_order_release);
                        }
                    } else {
                        spdlog::warn("[SwRaster] async precompile failed (opaqueNvapi={}, masked={}): {}",
                                     wantSwOpaqueNvapi, wantSwMasked, swErr);
                        if (wantSwMasked) {
                            swMaskedFailedGen_.store(swGen, std::memory_order_release);
                        }
                    }
                } catch (const std::exception& e) {
                    spdlog::warn("[SwRaster] async precompile exception ({})", e.what());
                    if (wantSwMasked) {
                        swMaskedFailedGen_.store(swGen, std::memory_order_release);
                    }
                } catch (...) {
                    spdlog::warn("[SwRaster] async precompile unknown exception");
                    if (wantSwMasked) {
                        swMaskedFailedGen_.store(swGen, std::memory_order_release);
                    }
                }
            }
            // Prepare D3D11 shadow shader objects off the render thread (0 disk scans / 0 FXC on render thread).
            if (wantDag || wantSw || wantVsm || wantMv) {
                std::string prepErr;
                auto prepared = viewer::ShadowCascadeBatcher::PrepareShadowShadersOffThread(
                    dev.Get(), shaderDir, wantDag, wantSw, wantVsm, wantMv, &prepErr);
                if (!prepErr.empty()) {
                    spdlog::warn("Stage 3a async shadow shader preparation warnings: {}", prepErr);
                }
                if (prepared) {
                    std::scoped_lock lock(shadowDagLock_);
                    if (!shadowDagStopRequested_) {
                        pendingShadowShaders_.push_back(std::move(prepared));
                        shadowShadersReady_.store(true, std::memory_order_release);
                    }
                }
            }
            if ((wantSunDag || prewarmOnly) && !shadowDagBlobsPrewarmed_.load(std::memory_order_acquire)) {
                std::string sunErr;
                auto sunPrepared = viewer::D3D11NaniteRenderer::PrepareSunDagShadersOffThread(
                    dev.Get(), shaderDir, &sunErr);
                if (sunPrepared) {
                    std::scoped_lock lock(shadowDagLock_);
                    if (!shadowDagStopRequested_) {
                        pendingSunDagShaders_.push_back(std::move(sunPrepared));
                        sunDagShadersReady_.store(true, std::memory_order_release);
                    }
                } else {
                    spdlog::warn("DistantSun async DAG shader preparation failed: {}", sunErr);
                }
            }
            if (!job) {
                clearBusy();
                continue;
            }

            const std::uint64_t gen = job->generation;
            const auto t0 = std::chrono::steady_clock::now();

            const std::size_t meshCount = job->meshes.size();
            std::vector<std::shared_ptr<const SnanAsset>> assetPtrs(meshCount);
            std::vector<std::vector<std::uint32_t>> diffuseSlices(meshCount);
            std::size_t cacheHits = 0u;
            bool aborted = false;
            bool failed = false;

            for (std::size_t m = 0; m < meshCount; ++m) {
                if (gen != shadowDagGeneration_.load(std::memory_order_acquire)) {
                    aborted = true;
                    break;
                }
                diffuseSlices[m] = {job->meshes[m].diffuseAtlasSlice};
                const ShadowDagCacheKey key = HashShadowMesh(job->meshes[m]);
                std::shared_ptr<const SnanAsset> cached;
                {
                    std::scoped_lock lock(shadowDagCacheLock_);
                    if (const auto it = shadowDagCache_.find(key); it != shadowDagCache_.end()) {
                        it->second.lastUseGen = gen;
                        shadowDagCacheLru_.splice(shadowDagCacheLru_.begin(), shadowDagCacheLru_, it->second.lruIt);
                        cached = it->second.asset;
                    }
                }
                if (cached) {
                    assetPtrs[m] = std::move(cached);
                    ++cacheHits;
                    continue;
                }
                SnanAsset built;
                std::string meshErr;
                if (!viewer::ShadowCascadeBatcher::BuildShadowDagFromMesh(job->meshes[m], built, &meshErr)) {
                    spdlog::warn("Stage 3a async Cluster-DAG build failed on mesh {} ({}); keeping flat shadow batcher", m, meshErr);
                    failed = true;
                    break;
                }
                if (gen != shadowDagGeneration_.load(std::memory_order_acquire)) {
                    aborted = true;
                    break;
                }
                const std::size_t bytes = EstimateShadowAssetBytes(built);
                auto shared = std::make_shared<const SnanAsset>(std::move(built));
                assetPtrs[m] = shared;
                if (bytes <= kMaxShadowDagCacheBytes) {
                    std::scoped_lock lock(shadowDagCacheLock_);
                    if (shadowDagCache_.find(key) == shadowDagCache_.end()) {
                        // Evict least-recently-used entries from older generations first; never evict
                        // meshes already used in the current rebuild pass so oversized scenes keep hot hits.
                        auto rev = shadowDagCacheLru_.rbegin();
                        while ((shadowDagCache_.size() >= kMaxShadowDagCacheEntries ||
                                shadowDagCacheBytes_ + bytes > kMaxShadowDagCacheBytes) &&
                               rev != shadowDagCacheLru_.rend()) {
                            const auto victim = shadowDagCache_.find(*rev);
                            if (victim == shadowDagCache_.end()) {
                                rev = std::make_reverse_iterator(shadowDagCacheLru_.erase(std::next(rev).base()));
                                continue;
                            }
                            if (victim->second.lastUseGen == gen) {
                                ++rev;
                                continue;
                            }
                            shadowDagCacheBytes_ -= std::min(shadowDagCacheBytes_, victim->second.bytes);
                            const auto fwdIt = std::next(rev).base();
                            rev = std::make_reverse_iterator(shadowDagCacheLru_.erase(fwdIt));
                            shadowDagCache_.erase(victim);
                        }
                        if (shadowDagCache_.size() < kMaxShadowDagCacheEntries &&
                            shadowDagCacheBytes_ + bytes <= kMaxShadowDagCacheBytes) {
                            shadowDagCacheLru_.push_front(key);
                            shadowDagCache_.emplace(key, ShadowDagCacheEntry{std::move(shared), bytes, shadowDagCacheLru_.begin(), gen});
                            shadowDagCacheBytes_ += bytes;
                        }
                    }
                }
            }

            if (!aborted && !failed && gen == shadowDagGeneration_.load(std::memory_order_acquire)) {
                std::vector<ShadowDagInstanceData> dagInstances;
                dagInstances.reserve(job->instances.size());
                for (const auto& inst : job->instances) {
                    if (inst.meshIndex >= meshCount) {
                        failed = true;
                        break;
                    }
                    ShadowDagInstanceData di{};
                    di.assetIndex = inst.meshIndex;
                    di.worldRow0 = inst.worldRow0;
                    di.worldRow1 = inst.worldRow1;
                    di.worldRow2 = inst.worldRow2;
                    di.worldSphere = inst.worldSphere;
                    di.maxScale = 0.0f;
                    di.flags = inst.flags & (kShadowFlagHidden | kShadowFlagNonUniform | kShadowFlagDoubleSided |
                                             kShadowFlagAlphaTest | kShadowFlagTreeSway);
                    dagInstances.push_back(di);
                }

                if (!failed) {
                    std::string prepErr;
                    auto prepared = viewer::ShadowCascadeBatcher::PrepareDagSceneCpu(
                        assetPtrs, diffuseSlices, dagInstances, &prepErr, &shadowDagGeneration_, gen);
                    if (!prepared) {
                        if (gen == shadowDagGeneration_.load(std::memory_order_acquire)) {
                            spdlog::warn("Stage 3a async Cluster-DAG pack failed ({}); keeping flat shadow batcher", prepErr);
                            failed = true;
                        } else {
                            aborted = true;
                        }
                    } else {
                        auto result = std::make_unique<PendingShadowDag>();
                        result->generation = gen;
                        result->prepared = std::move(prepared);
                        result->meshCount = meshCount;
                        result->cacheHits = cacheHits;
                        result->buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                        std::scoped_lock lock(shadowDagLock_);
                        if (!shadowDagStopRequested_ && gen == shadowDagGeneration_.load(std::memory_order_acquire)) {
                            pendingShadowDag_ = std::move(result);
                            shadowDagReady_.store(true, std::memory_order_release);
                        }
                    }
                }
            }

            if (failed) {
                std::scoped_lock lock(shadowDagLock_);
                if (gen == shadowDagGeneration_.load(std::memory_order_acquire)) {
                    shadowDagInFlight_.store(false, std::memory_order_release);
                }
            }
        } catch (const std::exception& e) {
            spdlog::warn("Stage 3a async Cluster-DAG worker exception ({}); keeping flat shadow batcher", e.what());
            std::scoped_lock lock(shadowDagLock_);
            if (job && job->generation == shadowDagGeneration_.load(std::memory_order_acquire)) {
                shadowDagInFlight_.store(false, std::memory_order_release);
            }
        } catch (...) {
            spdlog::warn("Stage 3a async Cluster-DAG worker unknown exception; keeping flat shadow batcher");
            std::scoped_lock lock(shadowDagLock_);
            if (job && job->generation == shadowDagGeneration_.load(std::memory_order_acquire)) {
                shadowDagInFlight_.store(false, std::memory_order_release);
            }
        }
        clearBusy();
    }
}

void NaniteRuntimeBackend::PollPendingShadowDag() {
    if (initialized_) {
        const std::uint64_t curGen = renderer_.ShaderReloadGeneration();
        const std::uint64_t failedGen = swMaskedFailedGen_.exchange(UINT64_MAX, std::memory_order_acq_rel);
        if (failedGen == curGen) {
            bool newerQueued = false;
            {
                std::scoped_lock lock(shadowDagLock_);
                newerQueued = shadowWantSwMasked_;
            }
            if (!newerQueued) {
                renderer_.SetSoftwareMaskedPending(false);
            }
        }
    }
    if (initialized_ && swRasterShadersReady_.load(std::memory_order_acquire)) {
        std::vector<viewer::PreparedSwRasterShadersPtr> swPrepared;
        {
            std::scoped_lock lock(shadowDagLock_);
            swPrepared = std::move(pendingSwRasterShaders_);
            pendingSwRasterShaders_.clear();
            swRasterShadersReady_.store(false, std::memory_order_release);
        }
        for (auto& prepared : swPrepared) {
            if (!prepared)
                continue;
            std::string swErr;
            if (renderer_.InstallPreparedSwRasterShaders(*prepared, &swErr)) {
                spdlog::info("[SwRaster] async shaders installed (opaqueNvapi={}, masked={}, maskedNvapi={}, gen={})",
                             renderer_.HasNvapiPackedShaders(false), renderer_.HasSoftwareMaskedShaders(),
                             renderer_.HasNvapiPackedShaders(true), renderer_.ShaderReloadGeneration());
            } else {
                // Only clear pending if install failed for the current generation (never clear a newer F8 job, L3).
                if (swErr.find("stale shader generation") == std::string::npos) {
                    spdlog::warn("[SwRaster] async shader install failed: {}", swErr);
                    renderer_.SetSoftwareMaskedPending(false);
                }
            }
        }
    }
    if (initialized_ && sunDagShadersReady_.load(std::memory_order_acquire)) {
        std::vector<viewer::PreparedSunDagShadersPtr> sunPrepared;
        {
            std::scoped_lock lock(shadowDagLock_);
            sunPrepared = std::move(pendingSunDagShaders_);
            pendingSunDagShaders_.clear();
            sunDagShadersReady_.store(false, std::memory_order_release);
        }
        for (auto& prepared : sunPrepared) {
            if (!prepared)
                continue;
            std::string sunErr;
            if (renderer_.InstallPreparedSunDagShaders(*prepared, &sunErr)) {
                shadowDagBlobsPrewarmed_.store(true, std::memory_order_release);
            } else {
                spdlog::warn("DistantSun async DAG shader install failed: {}", sunErr);
            }
        }
    }
    if (!shadowInitialized_)
        return;
    if (shadowShadersReady_.load(std::memory_order_acquire)) {
        std::vector<viewer::PreparedShadowShadersPtr> preparedShaders;
        {
            std::scoped_lock lock(shadowDagLock_);
            preparedShaders = std::move(pendingShadowShaders_);
            pendingShadowShaders_.clear();
            shadowShadersReady_.store(false, std::memory_order_release);
        }
        for (auto& prepared : preparedShaders) {
            if (!prepared)
                continue;
            std::string shaderErr;
            if (!shadowBatcher_.InstallPreparedShadowShaders(*prepared, &shaderErr)) {
                spdlog::warn("Stage 3a async shadow shader install failed: {}", shaderErr);
            }
        }
    }
    if (!shadowDagReady_.load(std::memory_order_acquire))
        return;
    std::unique_ptr<PendingShadowDag> pending;
    std::vector<std::uint32_t> evictions;
    {
        std::scoped_lock lock(shadowDagLock_);
        pending = std::move(pendingShadowDag_);
        evictions = std::move(shadowPendingEvictions_);
        shadowDagReady_.store(false, std::memory_order_release);
    }
    if (!pending || !pending->prepared || pending->generation != shadowDagGeneration_.load(std::memory_order_acquire)) {
        shadowDagInFlight_.store(false, std::memory_order_release);
        return;
    }
    const auto tUpload = std::chrono::steady_clock::now();
    std::string error;
    if (!shadowBatcher_.UploadPreparedDagScene(*pending->prepared, &error)) {
        spdlog::warn("Stage 3a Cluster-DAG shadow upload failed ({}); keeping flat shadow batcher", error);
        shadowDagInFlight_.store(false, std::memory_order_release);
        return;
    }
    const double uploadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tUpload).count();
    for (std::uint32_t idx : evictions) {
        shadowBatcher_.SetInstanceHidden(idx, true);
    }
    {
        std::scoped_lock lock(shadowDagLock_);
        for (std::uint32_t idx : shadowPendingEvictions_) {
            shadowBatcher_.SetInstanceHidden(idx, true);
        }
        shadowPendingEvictions_.clear();
        shadowDagInFlight_.store(false, std::memory_order_release);
    }
    shadowReady_.store(shadowBatcher_.HasScene());
    spdlog::info("Stage 3a shadow scene upgraded to Cluster-DAG ({:.1f} ms worker, {:.1f} ms upload, cache hits={}/{}): "
                 "{} meshes, {} instances (opaque={}, doubleSided={}, alphaTest={}), {:.2f} MB VRAM",
                 pending->buildMs, uploadMs, pending->cacheHits, pending->meshCount,
                 shadowBatcher_.MeshCount(), shadowBatcher_.InstanceCount(), shadowBatcher_.BucketInstanceCount(0),
                 shadowBatcher_.BucketInstanceCount(1), shadowBatcher_.BucketInstanceCount(2),
                 static_cast<double>(shadowBatcher_.GpuBytes()) / 1048576.0);
}

bool NaniteRuntimeBackend::WaitForPendingShadowDagForTests() {
    {
        std::unique_lock lock(shadowDagLock_);
        shadowDagIdleCv_.wait(lock, [&] {
            return !shadowDagWorkerBusy_ && queuedShadowDagJob_ == nullptr && !shadowDagPrewarmOnly_ &&
                   !shadowWantDagShader_ && !shadowWantSwShader_ && !shadowWantVsmShader_ && !shadowWantMvShader_ &&
                   !shadowWantSunDagShader_ && !shadowWantSwOpaqueNvapi_ && !shadowWantSwMasked_;
        });
    }
    PollPendingShadowDag();
    return shadowBatcher_.IsDagMode();
}

bool NaniteRuntimeBackend::WaitForPendingSwRasterForTests() {
    {
        std::unique_lock lock(shadowDagLock_);
        shadowDagIdleCv_.wait(lock, [&] {
            return !shadowDagWorkerBusy_ && !shadowWantSwOpaqueNvapi_ && !shadowWantSwMasked_;
        });
    }
    PollPendingShadowDag();
    return renderer_.HasSoftwareMaskedShaders();
}

void NaniteRuntimeBackend::RequestAsyncSwRasterShaders(bool wantOpaqueNvapi, bool wantMasked) {
    if (!initialized_)
        return;
    const std::uint64_t gen = renderer_.ShaderReloadGeneration();
    const bool needOpaque = wantOpaqueNvapi && !renderer_.HasNvapiProbeComplete() && swOpaqueNvapiAttemptedGen_ != gen;
    const bool needMasked = wantMasked && !renderer_.HasSoftwareMaskedShaders() && swMaskedAttemptedGen_ != gen;
    if (!needOpaque && !needMasked)
        return;
    try {
        std::scoped_lock lock(shadowDagLock_);
        if (!shadowDagWorker_.joinable()) {
            shadowDagStopRequested_ = false;
            shadowDagWorker_ = std::thread([this] { RunShadowDagWorker(); });
        }
        swRasterReqConfig_ = renderer_.ActiveConfig();
        swRasterReqShaderDir_ = renderer_.ShaderDir();
        swRasterReqGeneration_ = gen;
        if (needOpaque) {
            shadowWantSwOpaqueNvapi_ = true;
            swOpaqueNvapiAttemptedGen_ = gen;
        }
        if (needMasked) {
            shadowWantSwMasked_ = true;
            swMaskedAttemptedGen_ = gen;
            renderer_.SetSoftwareMaskedPending(true);
        }
    } catch (const std::exception& e) {
        spdlog::warn("[SwRaster] async precompile thread start failed ({})", e.what());
        renderer_.SetSoftwareMaskedPending(false);
        return;
    } catch (...) {
        spdlog::warn("[SwRaster] async precompile thread start failed");
        renderer_.SetSoftwareMaskedPending(false);
        return;
    }
    spdlog::info("[SwRaster] async precompile queued (opaqueNvapi={}, masked={}, gen={})",
                 needOpaque, needMasked, gen);
    shadowDagCv_.notify_one();
}

void NaniteRuntimeBackend::OnShadowModeChanged(bool wantDag, bool wantSw, bool wantVsm, bool wantMv) {
    if (shadowInitialized_)
        shadowBatcher_.InvalidateVsmCache();
    const bool needDag = shadowInitialized_ && (wantDag || wantSw || wantVsm || wantMv) && !shadowBatcher_.HasDagShaders();
    const bool needSw = shadowInitialized_ && wantSw && !shadowBatcher_.HasSwShaders();
    const bool needVsm = shadowInitialized_ && wantVsm && !shadowBatcher_.HasVsmShaders();
    const bool needMv = shadowInitialized_ && wantMv && !shadowBatcher_.HasMultiViewShaders();
    const bool needSunDag = initialized_ && wantDag && !renderer_.HasSunDagShaders();
    if (!needDag && !needSw && !needVsm && !needMv && !needSunDag)
        return;
    try {
        std::scoped_lock lock(shadowDagLock_);
        if (!shadowDagWorker_.joinable()) {
            shadowDagStopRequested_ = false;
            shadowDagWorker_ = std::thread([this] { RunShadowDagWorker(); });
        }
        shadowWantDagShader_ = shadowWantDagShader_ || needDag;
        shadowWantSwShader_ = shadowWantSwShader_ || needSw;
        shadowWantVsmShader_ = shadowWantVsmShader_ || needVsm;
        shadowWantMvShader_ = shadowWantMvShader_ || needMv;
        shadowWantSunDagShader_ = shadowWantSunDagShader_ || needSunDag;
    } catch (const std::exception& e) {
        spdlog::warn("Stage 3a async shadow shader prewarm thread start failed ({})", e.what());
        return;
    } catch (...) {
        spdlog::warn("Stage 3a async shadow shader prewarm thread start failed");
        return;
    }
    shadowDagCv_.notify_one();
}

void NaniteRuntimeBackend::OnActiveShadowSceneChanged(std::vector<snan::ShadowMeshData> meshes,
                                                      std::vector<snan::ShadowInstanceData> instances,
                                                      bool useDag) {
    CancelPendingShadowDag();
    shadowReady_.store(false);
    if (!shadowInitialized_)
        return;
    if (instances.empty() || meshes.empty()) {
        shadowBatcher_.ClearScene();
        return;
    }
    // Publish the flat scene immediately on the render thread so shadows stay live with minimal hitch.
    std::string error;
    if (!shadowBatcher_.UploadScene(meshes, instances, &error)) {
        spdlog::warn("Stage 3a shadow scene upload failed ({}); vanilla shadow draws stay active", error);
        shadowBatcher_.ClearScene();
        return;
    }
    shadowPasses_.fill(0);
    shadowSuppressedTotal_.fill(0);
    shadowEvictionsTotal_ = 0;
    shadowReady_.store(shadowBatcher_.HasScene());
    spdlog::info("Stage 3a shadow scene on GPU (flat{}): {} meshes, {} static instances (opaque={}, doubleSided={}, alphaTest={}), "
                 "{:.2f} MB VRAM",
                 useDag ? ", building Cluster-DAG async" : "",
                 shadowBatcher_.MeshCount(), shadowBatcher_.InstanceCount(), shadowBatcher_.BucketInstanceCount(0),
                 shadowBatcher_.BucketInstanceCount(1), shadowBatcher_.BucketInstanceCount(2),
                 static_cast<double>(shadowBatcher_.GpuBytes()) / 1048576.0);

    if (!useDag || !shadowBatcher_.HasScene())
        return;

    const std::uint64_t gen = shadowDagGeneration_.load(std::memory_order_acquire);
    const bool needDagShaders = !shadowBatcher_.HasDagShaders();
    try {
        std::scoped_lock lock(shadowDagLock_);
        if (!shadowDagWorker_.joinable()) {
            shadowDagStopRequested_ = false;
            shadowDagWorker_ = std::thread([this] { RunShadowDagWorker(); });
        }
        shadowWantDagShader_ = shadowWantDagShader_ || needDagShaders;
        queuedShadowDagJob_ = std::make_unique<ShadowDagJob>(ShadowDagJob{gen, std::move(meshes), std::move(instances)});
        shadowDagInFlight_.store(true, std::memory_order_release);
    } catch (const std::exception& e) {
        spdlog::warn("Stage 3a async Cluster-DAG thread start failed ({}); keeping flat shadow batcher", e.what());
        return;
    } catch (...) {
        spdlog::warn("Stage 3a async Cluster-DAG thread start failed; keeping flat shadow batcher");
        return;
    }
    shadowDagCv_.notify_one();
}

void NaniteRuntimeBackend::OnActiveShadowSceneCleared() {
    CancelPendingShadowDag();
    shadowReady_.store(false);
    if (shadowInitialized_)
        shadowBatcher_.ClearScene();
}

void NaniteRuntimeBackend::OnShadowInstanceEvicted(std::uint32_t instanceIndex) {
    if (!shadowInitialized_ || !shadowReady_.load())
        return;
    if (shadowBatcher_.SetInstanceHidden(instanceIndex, true))
        ++shadowEvictionsTotal_;
    if (shadowDagInFlight_.load(std::memory_order_acquire) || shadowDagReady_.load(std::memory_order_acquire)) {
        std::scoped_lock lock(shadowDagLock_);
        shadowPendingEvictions_.push_back(instanceIndex);
    }
}

bool NaniteRuntimeBackend::ExtractCascadeWorldPlanes(const XMFLOAT4X4& m, const XMFLOAT3& posAdjust,
                                                     bool clampedPancake, XMFLOAT4 (&outPlanes)[6]) {
    // Only extract when w_clip is positive at the shadow origin (orthographic cascades have m._44 == 1).
    if (!(m._44 > 1e-4f) || !std::isfinite(m._44))
        return false;
    auto makePlane = [&](float nx, float ny, float nz, float dRel, XMFLOAT4& dst) -> bool {
        const float len = std::hypot(nx, ny, nz);
        if (!(len > 1e-9f) || !std::isfinite(len) || !std::isfinite(dRel))
            return false;
        const float dWorld = dRel - (nx * posAdjust.x + ny * posAdjust.y + nz * posAdjust.z);
        if (!std::isfinite(dWorld))
            return false;
        dst = {nx / len, ny / len, nz / len, dWorld / len};
        return true;
    };
    // Match NiFrustumPlanes order: 0=Near, 1=Far, 2=Left, 3=Right, 4=Top, 5=Bottom.
    if (clampedPancake) {
        outPlanes[0] = {0.0f, 0.0f, 0.0f, 1.0f};
    } else if (!makePlane(m._13, m._23, m._33, m._43, outPlanes[0])) {
        return false;
    }
    return makePlane(m._14 - m._13, m._24 - m._23, m._34 - m._33, m._44 - m._43, outPlanes[1]) &&
           makePlane(m._14 + m._11, m._24 + m._21, m._34 + m._31, m._44 + m._41, outPlanes[2]) &&
           makePlane(m._14 - m._11, m._24 - m._21, m._34 - m._31, m._44 - m._41, outPlanes[3]) &&
           makePlane(m._14 - m._12, m._24 - m._22, m._34 - m._32, m._44 - m._42, outPlanes[4]) &&
           makePlane(m._14 + m._12, m._24 + m._22, m._34 + m._32, m._44 + m._42, outPlanes[5]);
}

void NaniteRuntimeBackend::OnRenderShadowCascade(const ShadowCascadeSnapshot& cascade) {
    if (!shadowInitialized_ || !shadowReady_.load() || !cascade.shadowDSV)
        return;
    PollPendingShadowDag();
    viewer::ShadowCascadeDesc desc;
    desc.cascadeIndex = std::min(cascade.cascadeIndex, kMaxShadowCascades - 1u);
    desc.viewProjRel = cascade.viewProjRel;
    desc.posAdjust = cascade.posAdjust;
    desc.hasClipPlanes = cascade.hasClipPlanes;
    if (cascade.hasClipPlanes) {
        std::copy_n(cascade.clipPlanes, 6, desc.clipPlanes);
        // NiFrustumPlanes::Planes::kNear is index 0: exempt it on kShadowMapClamped cascades so casters behind
        // the shadow near plane reach the VS pancake clamp (z = max(z, 0.0f)) instead of being frustum-culled.
        if (cascade.clampedPancake)
            desc.clipPlanes[0] = {0.0f, 0.0f, 0.0f, 1.0f};
    } else {
        // When Skyrim/ENB leaves desc.clipPlanes inactive, derive exact world-space frustum planes directly from
        // the live cascade viewProjRel + posAdjust so CSShadowCull only emits casters inside this cascade's box.
        desc.hasClipPlanes = ExtractCascadeWorldPlanes(cascade.viewProjRel, cascade.posAdjust, cascade.clampedPancake,
                                                       desc.clipPlanes);
    }
    desc.viewport = cascade.viewport;
    desc.scissorRect = cascade.scissorRect;
    desc.shadowDSV = cascade.shadowDSV;
    desc.liveCascadeRS = cascade.liveCascadeRS;
    desc.liveCascadeDSS = cascade.liveCascadeDSS;
    desc.stencilRef = cascade.stencilRef;
    desc.clampedPancake = cascade.clampedPancake;
    desc.isParabolic = cascade.isParabolic;
    desc.parabolaParam = cascade.parabolaParam;
    desc.activeInstanceIndices = cascade.suppressedInstanceIndices;
    desc.sourceFrame = cascade.frameNumber;
    desc.sourcePass = shadowPasses_[desc.cascadeIndex] + 1;
    desc.errorTexels = cascade.settings.naniteShadowErrorTexels;
    desc.enableSwRaster = cascade.settings.naniteShadowSwRaster;
    desc.enableVsmPageCache = cascade.settings.naniteVsmPageCache;
    desc.treeSwayDisableDistance = cascade.settings.treeSwayDisableDistance;
    desc.treeWind = (cascade.settings.treeSwayDisableDistance > 0.0f) ? lastTreeWind_ : DirectX::XMFLOAT4{0.0f, 0.0f, 0.0f, 0.0f};
    desc.wpoCameraPos = lastCameraWorldPos_;
    desc.hasWpoCameraPos = hasLastCameraWorldPos_;

    if (!shadowBatcher_.RenderCascade(desc))
        return;
    const auto ci = desc.cascadeIndex;
    const auto passNum = ++shadowPasses_[ci];
    shadowSuppressedTotal_[ci] += cascade.suppressedDrawsThisCascade;
    if (passNum == 1 || passNum % 600 == 0) {
        const auto st = shadowBatcher_.ReadbackLatestStats(ci);
        const char* kind = ci < 4u ? "cascade" : (ci < 8u ? "frustum" : "parabolic");
        spdlog::info("Shadow {} #{} pass #{} (frame {}): suppressed={} (unique={}, avg {:.1f}), indirectDraws={}, "
                     "visible(op/ds/at)={}/{}/{}, chunks={}/{}/{}, gpu={:.3f} ms (valid={}), overflow=0x{:X}, "
                     "evictions={}, viewport=({:.0f},{:.0f} {:.0f}x{:.0f}) scissor=({},{},{},{}) clamped={} pb={} "
                     "sampleFrame={} samplePass={} sampleActive={}",
                     kind, ci, passNum, cascade.frameNumber, cascade.suppressedDrawsThisCascade,
                     cascade.suppressedInstanceIndices.size(),
                     static_cast<double>(shadowSuppressedTotal_[ci]) / static_cast<double>(passNum),
                     st.indirectDraws, st.visibleOpaqueInstances, st.visibleDoubleSidedInstances,
                     st.visibleAlphaTestInstances, st.opaqueChunks, st.doubleSidedChunks, st.alphaTestChunks,
                     st.gpuMs, st.valid, st.overflowFlags, shadowEvictionsTotal_,
                     desc.viewport.TopLeftX, desc.viewport.TopLeftY, desc.viewport.Width, desc.viewport.Height,
                     desc.scissorRect.left, desc.scissorRect.top, desc.scissorRect.right, desc.scissorRect.bottom,
                     desc.clampedPancake, desc.isParabolic, st.sourceFrame, st.sourcePass, st.activeCount);
    }
}

void NaniteRuntimeBackend::OnRenderShadowCascadesMultiView(std::span<const ShadowCascadeSnapshot> cascades) {
    if (cascades.empty() || !shadowInitialized_ || !shadowReady_.load())
        return;
    if (cascades.size() == 1u || cascades.size() > viewer::ShadowCascadeBatcher::kMaxMultiViews) {
        for (const auto& c : cascades)
            OnRenderShadowCascade(c);
        return;
    }
    PollPendingShadowDag();
    std::array<viewer::ShadowCascadeDesc, viewer::ShadowCascadeBatcher::kMaxMultiViews> descs{};
    std::uint32_t count = 0u;
    std::array<std::size_t, viewer::ShadowCascadeBatcher::kMaxMultiViews> srcIdx{};
    for (std::size_t i = 0; i < cascades.size(); ++i) {
        const auto& cascade = cascades[i];
        if (!cascade.shadowDSV)
            continue;
        auto& desc = descs[count];
        desc.cascadeIndex = std::min(cascade.cascadeIndex, kMaxShadowCascades - 1u);
        desc.viewProjRel = cascade.viewProjRel;
        desc.posAdjust = cascade.posAdjust;
        desc.hasClipPlanes = cascade.hasClipPlanes;
        if (cascade.hasClipPlanes) {
            std::copy_n(cascade.clipPlanes, 6, desc.clipPlanes);
            if (cascade.clampedPancake)
                desc.clipPlanes[0] = {0.0f, 0.0f, 0.0f, 1.0f};
        } else {
            desc.hasClipPlanes = ExtractCascadeWorldPlanes(cascade.viewProjRel, cascade.posAdjust,
                                                           cascade.clampedPancake, desc.clipPlanes);
        }
        desc.viewport = cascade.viewport;
        desc.scissorRect = cascade.scissorRect;
        desc.shadowDSV = cascade.shadowDSV;
        desc.liveCascadeRS = cascade.liveCascadeRS;
        desc.liveCascadeDSS = cascade.liveCascadeDSS;
        desc.stencilRef = cascade.stencilRef;
        desc.clampedPancake = cascade.clampedPancake;
        desc.isParabolic = cascade.isParabolic;
        desc.parabolaParam = cascade.parabolaParam;
        desc.activeInstanceIndices = cascade.suppressedInstanceIndices;
        desc.sourceFrame = cascade.frameNumber;
        desc.sourcePass = shadowPasses_[desc.cascadeIndex] + 1;
        desc.errorTexels = cascade.settings.naniteShadowErrorTexels;
        desc.enableSwRaster = cascade.settings.naniteShadowSwRaster;
        desc.enableVsmPageCache = cascade.settings.naniteVsmPageCache;
        desc.treeSwayDisableDistance = cascade.settings.treeSwayDisableDistance;
        desc.treeWind = (cascade.settings.treeSwayDisableDistance > 0.0f) ? lastTreeWind_ : DirectX::XMFLOAT4{0.0f, 0.0f, 0.0f, 0.0f};
        desc.wpoCameraPos = lastCameraWorldPos_;
        desc.hasWpoCameraPos = hasLastCameraWorldPos_;
        srcIdx[count++] = i;
    }
    if (count == 0u)
        return;
    if (!shadowBatcher_.RenderCascadesMultiView({descs.data(), count}))
        return;
    for (std::uint32_t v = 0; v < count; ++v) {
        const auto& cascade = cascades[srcIdx[v]];
        const auto& desc = descs[v];
        const auto ci = desc.cascadeIndex;
        const auto passNum = ++shadowPasses_[ci];
        shadowSuppressedTotal_[ci] += cascade.suppressedDrawsThisCascade;
        if (passNum == 1 || passNum % 600 == 0) {
            const auto st = shadowBatcher_.ReadbackLatestStats(ci);
            spdlog::info("Shadow cascade(MV) #{} pass #{} (frame {}): suppressed={} (unique={}, avg {:.1f}), "
                         "indirectDraws={}, vis={}, chunks={}/{}/{}, gpu={:.3f} ms (cull={:.3f}, draw={:.3f}, valid={}), "
                         "overflow=0x{:X}, evictions={}, viewport=({:.0f},{:.0f} {:.0f}x{:.0f})",
                         ci, passNum, cascade.frameNumber, cascade.suppressedDrawsThisCascade,
                         cascade.suppressedInstanceIndices.size(),
                         static_cast<double>(shadowSuppressedTotal_[ci]) / static_cast<double>(passNum),
                         st.indirectDraws, st.visibleOpaqueInstances, st.opaqueChunks, st.doubleSidedChunks,
                         st.alphaTestChunks, st.gpuMs, st.cullMs, st.drawMs, st.valid, st.overflowFlags,
                         shadowEvictionsTotal_, desc.viewport.TopLeftX, desc.viewport.TopLeftY, desc.viewport.Width,
                         desc.viewport.Height);
        }
    }
}

std::uint32_t NaniteRuntimeBackend::ResolveShadowDiffuseAtlasSlice(std::string_view diffusePath) const {
    if (!uploadedWorld_ || uploadedWorld_ != requestedWorld_ || atlasSlices_.empty() || diffusePath.empty())
        return 0;
    std::string key(diffusePath);
    for (char& ch : key) {
        if (ch == '/')
            ch = '\\';
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (const auto it = atlasSlices_.find(key); it != atlasSlices_.end())
        return it->second;
    if (!key.starts_with("textures\\")) {
        if (const auto it = atlasSlices_.find("textures\\" + key); it != atlasSlices_.end())
            return it->second;
    }
    return 0;
}

void NaniteRuntimeBackend::OnConfigReloaded(const Config& settings, std::uint64_t currentFrame) {
    lastParityState_.reset();
    shadowSubInactiveStreak_ = 0u;
    rasterJitterStreak_ = 0u;
    if (initialized_ && settings.softwareRaster && (!settings.forceSm5Raster || settings.softwareRasterMasked)) {
        RequestAsyncSwRasterShaders(!settings.forceSm5Raster, settings.softwareRasterMasked);
    }
    spdlog::info("[FeatureState] configReload {}", DescribeFeatureState(settings, currentFrame).Format());
    if (auto logger = spdlog::default_logger()) logger->flush();
}

FeatureStateSnapshot NaniteRuntimeBackend::DescribeFeatureState(const Config& settings,
                                                                std::uint64_t currentFrame) const {
    FeatureStateSnapshot s = IRuntimeNaniteBackend::DescribeFeatureState(settings, currentFrame);
    if (initialized_) {
        const auto backend = renderer_.ActiveRasterBackend();
        s.activeSw = backend != viewer::RasterBackend::Hardware;
        s.activeRasterBackend = static_cast<std::uint8_t>(backend);
        s.activeSwMasked = renderer_.UsingMaskedSoftwareRaster();
        s.pendingSwMasked = renderer_.IsSoftwareMaskedPending();
        s.activeNvapi = renderer_.UsingNvapiRaster();
        s.activeUnifiedVis = renderer_.UsingUnifiedVisBuffer();
        s.activeStreamedMat = renderer_.UsingStreamedMaterials();
        s.readyGpuBvh = renderer_.UsingGpuBvhCull();
        s.activeGpuBvh = renderer_.RanGpuBvhLastFrame();
        s.activeGpuBvhMinClusters = renderer_.GpuBvhMinClusters();
        s.activeCompactPool = renderer_.UsingCompactStreamingPool();
        s.activeBitstream = renderer_.UsingBitstreamCompression();
        s.activeSunDag = renderer_.UsingSunDagActive();
    }
    if (shadowInitialized_) {
        s.activeShadowBatcher = IsShadowBatcherReady();
        s.activeShadowDag = s.activeShadowBatcher && shadowBatcher_.IsDagMode();
        const bool fresh = s.activeShadowBatcher && shadowBatcher_.ActivityIsFresh(currentFrame);
        s.activeShadowSw = fresh && shadowBatcher_.RanSwRasterLastFrame();
        s.activeShadowVsm = fresh && shadowBatcher_.RanVsmPageCacheLastFrame();
        s.activeMultiView = fresh && shadowBatcher_.RanMultiViewLastFrame();
    }
    return s;
}

bool NaniteRuntimeBackend::IsShadowBatcherReady() const {
    return shadowInitialized_ && shadowReady_.load() && shadowBatcher_.HasScene();
}
} // namespace snan::skse
