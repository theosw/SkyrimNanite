#pragma once
// Live SkyrimNanite renderer backend: D3D11NaniteRenderer in borrowed-device mode, fed by a per-worldspace
// cooked cache that is loaded on a worker thread and uploaded on the render thread.
//
//   <dataDir>/Shaders/*.hlsl*                               runtime-compiled renderer shaders
//   <dataDir>/Cache/<FormID %08X>/world.swld                Stage 2a placements
//   <dataDir>/Cache/<FormID %08X>/world.sman + meshes/      Stage 2c cooked .snan manifest
//   <dataDir>/Cache/<FormID %08X>/diffuse.satl              Stage 2c GPU diffuse Texture2DArray (required)
//   <dataDir>/Cache/<FormID %08X>/grass.sgrs                Stage 2e NGIO distant grass cache (optional)
// With DiskBackedStreaming (default) only the metadata and root DAG groups of every .snan are loaded; the renderer's
// background DiskPageLoader streams every finer group straight from meshes/*.snan.
#include "RuntimeBackend.h"
#include "WorldLoader.h"
#include "DistantHandoff.h"
#include "NativeLodTileCoverage.h"
#include "ObjectHandoff.h"
#include "PhotoSourceSession.h"
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/ProfileSources.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/SceneBuilder.h"
#include "viewer/SurfaceLighting.h"
#include "viewer/ShadowCascadeBatcher.h"
#include "world/BsaReader.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <wrl/client.h>

namespace snan::pipeline {
struct ProfileSources;
}

namespace snan::skse {
// Main composite and ground-shadow draws borrow the game's current mip-zero
// surfaces. During a renderer transition the texture and view can change apart.
struct GameSurface {
    UINT width{}, height{};
    static GameSurface Inspect(ID3D11RenderTargetView* view, const void* texture);
    static GameSurface Inspect(ID3D11DepthStencilView* view, const void* texture);
    static GameSurface Inspect(ID3D11ShaderResourceView* view, const void* texture);
    bool Matches(GameSurface other) const noexcept {
        return width && height && width == other.width && height == other.height;
    }
    bool Contains(const D3D11_VIEWPORT& viewport) const noexcept;
    // The part that is drawn at this render scale. An upscaler sets the scale to whole pixels divided by the
    // size, and as a float the product can end just below them.
    D3D11_VIEWPORT Scaled(float scaleX, float scaleY) const noexcept {
        return {0.f, 0.f, std::floor(width * RenderScale(scaleX) + 1.f / 512.f),
                std::floor(height * RenderScale(scaleY) + 1.f / 512.f), 0.f, 1.f};
    }
    // Cubemap faces and other small helper views, not a world that is drawn at a low render scale.
    bool IsSmallView(const D3D11_VIEWPORT& v, float scaleX, float scaleY) const noexcept {
        return v.Width >= 1.f && v.Height >= 1.f && width && height &&
               (v.Width < width * RenderScale(scaleX) * .45f || v.Height < height * RenderScale(scaleY) * .45f);
    }

  private:
    static float RenderScale(float scale) noexcept { return scale > 0.f && scale <= 1.f ? scale : 1.f; }
};

// The name of a loaded plugin as the cache stores it. The game keeps the bytes of its load order, which are
// UTF-8 or the system's code page. The cache was built from the UTF-8 names of the files.
std::string PluginName(std::string_view name);

// DynDOLOD can replace a temporary MSTT with an XMarker and move the
// original model to a different, persistent FullLOD REFR. Only plain
// placement data crosses from DataLoaded to the scene loader.
struct DynamicLodPlacement {
    std::uint32_t world{}, form{};
    DirectX::XMFLOAT4X4 transform{};
};
struct SpinBindings {
    std::vector<std::uint32_t> originals;
    std::vector<SpinReplacement> replacements;

    bool Spinning(std::uint32_t form) const { return std::ranges::binary_search(originals, form); }
};
SpinBindings BindSpins(std::uint32_t world, std::span<const viewer::SceneInstance> placements,
                       std::span<const DynamicLodPlacement> generated, std::istream* cityReport = nullptr);

// Whether an exterior stays on the graphics card while the player is indoors. usage and budget are those of the
// whole process. At the full budget Windows already moves textures to system memory, so leave room for what the
// interior still has to load. On the way out the exterior would only be loaded again into the same memory, so then
// it is dropped at the full budget only.
inline constexpr std::uint64_t kExteriorCachePercent = 87;
constexpr bool KeepCachedExterior(std::uint64_t usage, std::uint64_t budget, bool returning = false) noexcept {
    return usage < (returning ? budget : budget / 100 * kExteriorCachePercent);
}

// Community Shaders lights a G-buffer in its own colour space, where the built-in lighting comes out white.
// Without the installed lighting the distance therefore stays with the game. Game thread only.
class LightingFallback {
  public:
    enum class Reason : std::uint8_t { None, WithEnb, Setting, Unavailable, NoHook, RenderScale, Unresolved, Pass, DepthRange };
    struct Host {
        bool loaded{};   // CommunityShaders.dll is in the game
        bool enb{};
        bool ownsPass{}; // and has replaced the end of the opaque pass
        bool hooked{};   // with this plugin in front of it
    };
    static constexpr unsigned maxMissed = 120;   // Menus and loading screens can miss some frames in a row.
    static constexpr unsigned maxUnresolved = 3; // These frames did show the built-in lighting.

    void SetHost(Host host) { host_ = host; }
    // It steps back for ENB by itself. The picture is ENB's then, and the built-in lighting fits it.
    bool CommunityShaders() const { return host_.loaded && (host_.ownsPass || !host_.enb); }
    // Before each frame. Everything that is known without looking at the frame's own passes.
    void Update(const Config& settings, bool lightingLoaded);
    // Shaders were reloaded, so surfaces that failed before may work now.
    void Retry() { unresolved_ = missed_ = 0; }

    // The installed lighting cannot draw at all.
    Reason Fixed() const { return fixed_; }
    // Also covers a pass that stays unknown. Drawing goes on trying and ends that by itself.
    Reason Current() const { return fixed_ != Reason::None ? fixed_ : missed_ >= maxMissed ? missedReason_ : Reason::None; }
    // Shaders and hook are set up once, with the game. No later setting makes up for them.
    bool UntilRestart() const { return fixed_ != Reason::None && !(lightingLoaded_ && host_.hooked); }
    // The installed lighting gets our surfaces.
    bool UsesHost() const { return CommunityShaders() && fixed_ == Reason::None; }
    // ownPicture: a debug view or a comparison that never uses the installed lighting, or an offscreen draw.
    bool AllowsBuiltIn(bool ownPicture) const {
        return !CommunityShaders() || (ownPicture && UsesHost());
    }
    bool AllowsReflection() const { return Current() == Reason::None; }
    // Whether the game's own distant objects and trees stay hidden in the next frame.
    bool HidesVanilla(bool eligible, bool drewMain, bool resumed, bool ready, bool forced) const {
        return eligible && Current() == Reason::None && (((drewMain || resumed) && ready) || forced);
    }

    void Drawn(std::uint64_t frame);
    void Missed(std::uint64_t frame, Reason reason);
    void NotResolved() { ++unresolved_; }
    // Once for each reason.
    Reason TakeReport();
    static std::string Describe(Reason reason, std::string_view error = {});

  private:
    Host host_;
    bool lightingLoaded_{};
    Reason fixed_{}, missedReason_{};
    unsigned missed_{}, unresolved_{};
    std::uint32_t reported_{};
    std::optional<std::uint64_t> drawnFrame_, missedFrame_;
};

class NaniteRuntimeBackend final : public IRuntimeNaniteBackend {
  public:
    explicit NaniteRuntimeBackend(std::filesystem::path dataDir, std::filesystem::path captureDir = {});
    ~NaniteRuntimeBackend() override;
    // A cache that was built at startup, outside Data. It was compared with the installed files before
    // the game loaded, so sizes and times are enough here. stale runs on a loader thread.
    void UseCache(std::filesystem::path root, std::function<void(const std::string&)> stale) {
        cacheRoot_ = std::move(root);
        stale_ = std::move(stale);
    }
    NaniteRuntimeBackend(const NaniteRuntimeBackend&) = delete;
    NaniteRuntimeBackend& operator=(const NaniteRuntimeBackend&) = delete;
    void SetLoadedPlugins(std::vector<std::string> full, std::vector<std::string> light) override;
    void SetDynamicLod(std::vector<DynamicLodPlacement> placements) { dynamicLod_ = std::move(placements); }
    const SpinBindings* Spins(std::uint32_t world) const { return world && uploadedWorld_ == world ? &spins_ : nullptr; }

    void OnDeviceReady(ID3D11Device* device, ID3D11DeviceContext* context, const Config& settings = {}) override;
    bool SetSeason(std::uint32_t worldspaceFormId, std::string_view season) override;
    std::string_view SeasonFolder() const override { return season_; }
    std::string CachedSeasons(std::uint32_t id) const override;
    std::string_view SeasonNotice() const override { return seasonNotice_; }
    bool HasWorld(std::uint32_t id) const override;
    void OnGridWorldChanged() override;
    void OnWorldspaceChanged(std::uint32_t worldspaceFormId, const std::string& editorId,
                             const Config& settings = {}, WorldChange change = WorldChange::Replace) override;
    bool BeginDistantFrame(std::uint64_t frame, std::uint32_t world, const Config& settings,
                           const BenchmarkPose& camera, bool drewMain) override;
    void OnRenderDistantWorld(const SkyrimFrameSnapshot& frame) override;
    bool NativeLightingLoaded() const override { return renderer_.NativeLightingLoaded(); }
    bool NativeLightingResolved() const override { return renderer_.NativeLightingResolved(); }
    bool NativeSnowCoverCompiled() const override { return renderer_.NativeSnowCoverCompiled(); }
    bool WorldMapOverflowed() const override { return worldMapOverflowed_.load(std::memory_order_relaxed); }
    // Why the installed lighting could not be loaded.
    const std::string& NativeLightingError() const { return nativeLightingError_; }
    const char* RasterMode() const override { return renderer_.ActiveRasterMode(); }
    void OnRenderOverlays(const SkyrimFrameSnapshot& frame) override;
    void OnInspect(ID3D11RenderTargetView* target, std::uint64_t frame) override {
        if (IsDatasetReady()) renderer_.DrawInspection(target, frame);
    }
    std::uint32_t ImageTraceId() const override { return imageTraceId_; }
    bool OnCaptureBeforeFog(ID3D11RenderTargetView* color, ID3D11ShaderResourceView* deferredColor) override;
    bool OnRepairWaterHorizon(ID3D11RenderTargetView* color, ID3D11DepthStencilView* depth,
                              const D3D11_VIEWPORT& viewport, ID3D11ShaderResourceView* postZ,
                              const viewer::NativeFogInput* fog = nullptr) override;
    void OnRenderWaterReflection(const SkyrimFrameSnapshot& frame) override;
    bool LastReflectionSucceeded() const override { return lastReflectionSucceeded_; }
    RasterStatus MainRasterStatus() const override;
    void OnShutdown() override;
    bool IsDatasetReady() const override;
    bool PrepareTerrainBoundary(const world::TerrainBoundary& boundary, float& maxError) override {
        return IsDatasetReady() && requestedWorld_ == 0x3cu && renderer_.PrepareTerrainBoundary(boundary, maxError);
    }
    void PollPendingDataset(const Config& settings) override;
    bool HasPendingDataset() const override;
    bool NeedsAtlasReload(const Config& settings) const override;
    bool IsResumedReady() const override;
    void ForceSmallCardForTests(bool smallCard) noexcept { smallCard_ = smallCard; }
    void ForceStreamedMaterialsAtStartForTests(bool enabled) noexcept { streamedMaterialsAtStart_ = enabled; }
    void ForceStreamedMaterialsMountFailedForTests(bool failed) noexcept { streamedMaterialsMountFailed_ = failed; }
    unsigned FullGeometryBatches() const override {
        return IsDatasetReady() ? renderer_.FullGeometryBatches() : 0;
    }
    photo::TextureStatus PhotoTextureStatus() const override { return photoSources_.Status(); }
    void DiscardPhotoTextures() override { photoSources_.Reset(); }
    void RequestShaderReload() override { shaderReloadPending_.store(true, std::memory_order_release); }
    void OnConfigReloaded(const Config& settings, std::uint64_t currentFrame = 0u) override;
    FeatureStateSnapshot DescribeFeatureState(const Config& settings, std::uint64_t currentFrame = 0u) const override;
    bool WaitForPendingSwRasterForTests();
    std::shared_ptr<const world::ParentCatalog> GetParentCatalog() const override { return parents_; }
    std::shared_ptr<const NativeLodTileCoverage> GetNativeLodTileCoverage() const override {
        return uploadedWorld_ && uploadedWorld_ == requestedWorld_ ? tileCoverage_ : nullptr;
    }
    bool SetParentMask(const world::ParentCatalog& catalog, std::span<const std::uint32_t> words) override;
    std::span<const viewer::PersistentRefCandidate> GetPersistentRefCandidates() const override {
        return renderer_.PersistentRefCandidates();
    }
    std::uint64_t SceneGeneration() const override { return renderer_.SceneGeneration(); }
    std::uint32_t HiddenInstanceCount() const override { return renderer_.HiddenInstanceCount(); }
    std::span<const viewer::ObjectPlacement> ObjectPlacements(std::uint32_t cell) const override {
        return renderer_.ObjectPlacements(cell);
    }
    viewer::PlacementCoverage PhotoCoverage(std::uint32_t form, std::uint32_t cell) const override {
        return IsDatasetReady() ? renderer_.PhotoCoverage(form, cell) : viewer::PlacementCoverage::Missing;
    }
    viewer::CookedPlacementQuery QueryCookedPlacement(
        std::uint32_t formId, std::uint32_t baseFormId,
        const std::array<float, 3>& pos, const std::array<float, 3>& rot, float scale) const noexcept override {
        return IsDatasetReady() ? renderer_.QueryCookedPlacement(formId, baseFormId, pos, rot, scale)
                                : viewer::CookedPlacementQuery{};
    }
    std::uint32_t ActiveXorInstanceCount() const noexcept override {
        return IsDatasetReady() ? renderer_.ActiveXorInstanceCount() : 0u;
    }

    // Stage 3a: Active-grid static shadow cascade batching
    void OnActiveShadowSceneChanged(std::vector<snan::ShadowMeshData> meshes,
                                    std::vector<snan::ShadowInstanceData> instances,
                                    bool useDag = false) override;
    void OnActiveShadowSceneCleared() override;
    void OnShadowInstanceEvicted(std::uint32_t instanceIndex) override;
    void OnShadowModeChanged(bool wantDag, bool wantSw, bool wantVsm, bool wantMv) override;
    void OnRenderShadowCascade(const ShadowCascadeSnapshot& cascade) override;
    void OnRenderShadowCascadesMultiView(std::span<const ShadowCascadeSnapshot> cascades) override;
    bool OnShadeNativeSun(const viewer::NativeSunView& view) override {
        return IsDatasetReady() && renderer_.ShadeNativeSun(view);
    }
    std::uint32_t ResolveShadowDiffuseAtlasSlice(std::string_view diffusePath) const override;
    bool IsShadowBatcherReady() const override;
    [[nodiscard]] bool IsShadowDagMode() const noexcept { return shadowBatcher_.IsDagMode(); }
    [[nodiscard]] bool IsShadowInstanceHiddenForTests(std::uint32_t idx) const noexcept { return shadowBatcher_.IsInstanceHidden(idx); }
    [[nodiscard]] bool HasShadowSwShadersForTests() const noexcept { return shadowBatcher_.HasSwShaders(); }
    [[nodiscard]] bool HasShadowVsmShadersForTests() const noexcept { return shadowBatcher_.HasVsmShaders(); }
    [[nodiscard]] bool HasShadowMultiViewShadersForTests() const noexcept { return shadowBatcher_.HasMultiViewShaders(); }
    [[nodiscard]] bool HasSunDagShadersForTests() const noexcept { return renderer_.HasSunDagShaders(); }
    bool WaitForPendingShadowDagForTests();

    [[nodiscard]] bool IsRendererReady() const noexcept {
        return initialized_;
    }
    [[nodiscard]] const viewer::D3D11NaniteRenderer& Renderer() const noexcept {
        return renderer_;
    }
    void DeferReadbacksForTests(bool defer) { renderer_.DeferReadbacksForTests(defer); }
    [[nodiscard]] std::uint64_t CompletedUploads() const noexcept { return completedUploads_; }
    // Everything the plugin has on the graphics card, batched shadows included.
    [[nodiscard]] viewer::VideoMemoryUse MeasureVideoMemory() const;
    // The [WorkBuffers] and [VRAM] log lines.
    [[nodiscard]] static std::string DescribeWorkBuffers(const viewer::D3D11NaniteRenderer& renderer);
    [[nodiscard]] static std::string DescribeVideoMemory(const viewer::VideoMemoryUse& use,
                                                         const viewer::VideoMemoryBudget& process);
    [[nodiscard]] std::optional<std::uint64_t> VerifyCacheSources(std::uint32_t worldspaceFormId) const {
        return VerifyCacheSources(worldspaceFormId, WorldDirectory(worldspaceFormId));
    }
    [[nodiscard]] static std::filesystem::path CacheDirectory(const std::filesystem::path& dataDir,
                                                              std::uint32_t worldspaceFormId);
    [[nodiscard]] std::filesystem::path WorldDirectory(std::uint32_t worldspaceFormId) const;
    // The world's folder, or its folder for the current season.
    [[nodiscard]] std::filesystem::path SeasonDirectory(std::uint32_t worldspaceFormId) const;
    // Loader thread. A missing or stale table on an installed package throws
    // before parsing geometry. Only unpackaged standalone fixtures return nullopt.
    [[nodiscard]] std::optional<std::uint64_t> VerifyCacheSources(
        std::uint32_t worldspaceFormId, const std::filesystem::path& dir, std::stop_token stop = {},
        std::shared_ptr<const pipeline::ProfileSources>* outSources = nullptr) const;
    // Loader thread. Never throws: without the heights only the sea level is known.
    [[nodiscard]] std::vector<float> ReadWaterHeights(std::uint32_t worldspaceFormId, const pipeline::ProfileSources& sources,
                                                      std::stop_token stop = {}) const;
    // Snapshot -> renderer parameters (pure; shared by the main and the water reflection pass).
    [[nodiscard]] static viewer::ExternalRenderParams MakeRenderParams(const SkyrimFrameSnapshot& frame,
                                                                       bool reflection);
    // Extract normalized inward world-space frustum planes directly from a camera-relative row-vector ViewProj +
    // posAdjust (Gribb-Hartmann). Index 0 = Near (replaced with always-inside when clampedPancake is true),
    // 1 = Far, 2 = Left, 3 = Right, 4 = Top, 5 = Bottom.
    [[nodiscard]] static bool ExtractCascadeWorldPlanes(const DirectX::XMFLOAT4X4& viewProjRel,
                                                        const DirectX::XMFLOAT3& posAdjust, bool clampedPancake,
                                                        DirectX::XMFLOAT4 (&outPlanes)[6]);

  private:
    struct ExteriorUpload;
    struct UploadSettings {
        std::uint32_t pool{}, budget{};
        bool disk{}, grass{}, land{}, lights{}, masks{}, virtualTerrain{}, streamedMaterials{};
        bool excludeTrees{}, keepWhitelistFull{};
        std::uint32_t materialStreamPoolMB{}, materialStreamBudgetMBPerFrame{};
        Config::HalfTextures half{};
        explicit UploadSettings(const Config& c, bool streamedMaterialsAtStart,
                                bool streamedMaterialsEffective, bool smallCard)
            : pool(c.geometryPoolMB), budget(c.streamBudgetMBPerFrame),
              disk(c.diskBackedStreaming), grass(c.enableDistantGrass), land(c.landSurface),
              lights(c.staticLights), masks(c.surfaceMasks), virtualTerrain(c.virtualTerrain),
              streamedMaterials(streamedMaterialsAtStart),
              excludeTrees(c.ExcludesTrees()),
              keepWhitelistFull(smallCard && c.geometryPoolMB > 0u &&
                                c.halfTextures == Config::HalfTextures::SmallCards &&
                                c.activeCellWhitelist && !streamedMaterialsEffective),
              materialStreamPoolMB(c.materialStreamPoolMB),
              materialStreamBudgetMBPerFrame(c.materialStreamBudgetMBPerFrame), half(c.halfTextures) {}
        bool operator==(const UploadSettings&) const = default;
    };
    struct Dataset {
        explicit Dataset(const Config& config, bool streamedMaterialsAtStart,
                         bool streamedMaterialsEffective, bool smallCard)
            : settings(config, streamedMaterialsAtStart, streamedMaterialsEffective, smallCard) {}
        UploadSettings settings;
        std::uint32_t worldspaceFormId{};
        std::uint64_t generation{};
        viewer::Scene scene;
        SpinBindings spins;
        world::TerrainHeightfield terrain, mountainCasters;
        std::vector<float> waterHeights; // of the game's own water, by viewer::CellGridIndex
        std::unique_ptr<viewer::LandPass> land;
        std::unique_ptr<viewer::VirtualTerrainPass> virtualTerrain;
        bool verifiedTerrain{};
        pipeline::AtlasUpload atlas, normals;
        std::vector<std::vector<std::uint8_t>> glowBlobs;
        std::size_t glowMappedMaterials{};
        SgrsGrassCache grass;
        pipeline::GrassLod grassLod;
        std::vector<std::uint32_t> grassSlices;
        std::shared_ptr<const ExteriorUpload> upload;
        std::shared_ptr<const NativeLodTileCoverage> tileCoverage;
        std::unique_ptr<viewer::D3D11NaniteRenderer> staged;
        pipeline::AtlasViews diffuseViews, normalViews, maskViews;
        std::unique_ptr<viewer::SurfaceMasks> masks;
        std::unique_ptr<viewer::LightGrid> lamps;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> lampView;
        std::shared_ptr<viewer::PhotoCatalog> sourceCatalog;
        std::shared_ptr<world::VirtualFileSystem> materialVfs;
        std::unordered_map<std::string, std::uint32_t> atlasSlices;
        bool reuse{};
        bool restart{};
        bool hasGrass{};
        bool materialVfsFailed{};
        double loadMs{};
        bool Prepare(viewer::D3D11NaniteRenderer& target, std::stop_token stop = {});
    };
    struct ShadowDagJob;
    struct PendingShadowDag;
    struct ShadowDagCacheKey {
        std::uint64_t h1{}, h2{};
        std::uint32_t vertCount{}, idxCount{}, flags{}, alphaBits{};
        bool operator==(const ShadowDagCacheKey&) const = default;
    };
    struct ShadowDagCacheEntry {
        std::shared_ptr<const SnanAsset> asset;
        std::size_t bytes{};
        std::list<ShadowDagCacheKey>::iterator lruIt;
        std::uint64_t lastUseGen{};
    };
    struct ShadowDagCacheKeyHash {
        std::size_t operator()(const ShadowDagCacheKey& k) const noexcept {
            std::uint64_t x = k.h1 ^ (k.h2 * 0x9E3779B97F4A7C15ull);
            x ^= (static_cast<std::uint64_t>(k.vertCount) << 32u) | k.idxCount;
            x ^= (static_cast<std::uint64_t>(k.flags) << 32u) | k.alphaBits;
            x ^= x >> 33u;
            x *= 0xff51afd7ed558ccdull;
            x ^= x >> 33u;
            return static_cast<std::size_t>(x);
        }
    };
    static constexpr std::size_t kMaxShadowDagCacheEntries = 8192u;
    static constexpr std::size_t kMaxShadowDagCacheBytes = 256ull * 1024ull * 1024ull;
    static ShadowDagCacheKey HashShadowMesh(const snan::ShadowMeshData& m) noexcept;
    static std::size_t EstimateShadowAssetBytes(const SnanAsset& asset) noexcept;
    void RequestAsyncShadowShaderPrewarm();
    void CancelPendingShadowDag();
    void ShutdownShadowDagWorker();
    void RunShadowDagWorker();
    void PollPendingShadowDag();
    void StartLoad(std::uint32_t worldspaceFormId, const Config& settings,
                   std::shared_ptr<const ExteriorUpload> suspended = {});
    void StopLoaders();
    void ReleaseExterior();
    void UploadPendingDataset(const Config& settings); // render thread only
    void Render(const SkyrimFrameSnapshot& frame, bool reflection);

    [[nodiscard]] bool EffectiveStreamedMaterials(const Config& c) const noexcept {
        return streamedMaterialsAtStart_ && c.streamedMaterials && !streamedMaterialsMountFailed_;
    }
    [[nodiscard]] pipeline::SourceMatch Match() const {
        return cacheRoot_.empty() ? pipeline::SourceMatch::Exact : pipeline::SourceMatch::SizeAndTime;
    }
    std::filesystem::path dataDir_;
    std::filesystem::path cacheRoot_; // Empty reads <dataDir>/Cache.
    std::function<void(const std::string&)> stale_;
    std::vector<std::string> fullPlugins_, lightPlugins_;
    std::vector<DynamicLodPlacement> dynamicLod_;
    SpinBindings spins_;
    std::filesystem::path captureDir_;
    std::uint32_t lastCapture_{};
    std::uint32_t imageTraceId_{};
    viewer::D3D11NaniteRenderer renderer_;
    photo::SourceSession photoSources_;
    std::shared_ptr<const viewer::PhotoCatalog> sourceCatalog_;
    viewer::ShadowCascadeBatcher shadowBatcher_;
    std::unordered_map<std::string, std::uint32_t> atlasSlices_;
    std::string nativeLightingError_;
    bool initialized_{};
    bool streamedMaterialsAtStart_{};
    bool bitstreamCompressionAtStart_{};
    bool compressedVramPoolAtStart_{};
    bool streamedMaterialsMountFailed_{};
    bool smallCard_{};
    bool uploadedKeepWhitelistFull_{};
    std::optional<FeatureStateSnapshot> lastParityState_;
    std::uint32_t shadowSubInactiveStreak_{0u};
    std::uint32_t rasterJitterStreak_{0u};
    void RequestAsyncSwRasterShaders(bool wantOpaqueNvapi, bool wantMasked);
    bool shadowInitialized_{};
    bool resumedReady_{};
    std::atomic<bool> ready_{};
    std::atomic<bool> shadowReady_{};
    std::atomic<bool> shaderReloadPending_{};
    std::atomic<std::uint64_t> generation_{};
    std::uint32_t requestedWorld_{};
    std::string requestedEditorId_;
    std::string season_, seasonNotice_;
    std::uint32_t uploadedWorld_{};
    // The renderer has a single scene. This is its verification record,
    // never a second copy of the geometry, grass or atlases.
    std::shared_ptr<const ExteriorUpload> upload_;
    std::shared_ptr<const NativeLodTileCoverage> tileCoverage_;
    std::shared_ptr<const world::ParentCatalog> parents_;
    std::shared_ptr<const world::EmittanceCatalog> emittance_;
    std::array<DirectX::XMFLOAT4, 256> emittancePalette_{};
    float animTimeSeconds_{0.0f};
    std::chrono::steady_clock::time_point lastAnimClock_{};
    bool hasAnimClock_{false};
    DirectX::XMFLOAT4 lastTreeWind_{0.0f, 0.0f, 0.0f, 0.0f};
    DirectX::XMFLOAT3 lastCameraWorldPos_{0.0f, 0.0f, 0.0f};
    bool hasLastCameraWorldPos_{false};
    mutable std::mutex pendingLock_;
    std::unique_ptr<Dataset> pending_;
    bool discardSuspended_{};
    WorldLoader loader_;
    std::uint64_t mainPasses_{}, reflectionPasses_{}, failedPasses_{}, completedUploads_{};
    DistantHandoff handoff_;
    std::uint64_t firstPublicFrame_{}, privateStart_{}, privatePasses_{};
    std::array<std::uint64_t, kMaxShadowCascades> shadowPasses_{};
    std::array<std::uint64_t, kMaxShadowCascades> shadowSuppressedTotal_{};
    std::uint64_t shadowEvictionsTotal_{};
    std::thread shadowDagWorker_;
    std::condition_variable shadowDagCv_;
    std::condition_variable shadowDagIdleCv_;
    bool shadowDagStopRequested_{false};
    bool shadowDagWorkerBusy_{false};
    bool shadowDagPrewarmOnly_{false};
    bool shadowWantDagShader_{false};
    bool shadowWantSwShader_{false};
    bool shadowWantVsmShader_{false};
    bool shadowWantMvShader_{false};
    bool shadowWantSunDagShader_{false};
    bool shadowWantSwOpaqueNvapi_{false};
    bool shadowWantSwMasked_{false};
    viewer::RendererConfig swRasterReqConfig_{};
    std::filesystem::path swRasterReqShaderDir_;
    std::uint64_t swRasterReqGeneration_{0u};
    std::uint64_t swMaskedAttemptedGen_{UINT64_MAX};
    std::uint64_t swOpaqueNvapiAttemptedGen_{UINT64_MAX};
    std::unique_ptr<ShadowDagJob> queuedShadowDagJob_;
    std::atomic<std::uint64_t> shadowDagGeneration_{0};
    std::atomic<bool> shadowDagInFlight_{false};
    std::atomic<bool> shadowDagReady_{false};
    std::atomic<bool> shadowShadersReady_{false};
    std::atomic<bool> sunDagShadersReady_{false};
    std::atomic<bool> swRasterShadersReady_{false};
    std::atomic<std::uint64_t> swMaskedFailedGen_{UINT64_MAX};
    std::atomic<bool> shadowDagBlobsPrewarmed_{false};
    std::atomic<bool> shadowDagPrewarmRequested_{false};
    bool sunDagErrLogged_{false};
    mutable std::mutex shadowDagLock_;
    Microsoft::WRL::ComPtr<ID3D11Device> shadowDevice_;
    std::vector<viewer::PreparedShadowShadersPtr> pendingShadowShaders_;
    std::vector<viewer::PreparedSunDagShadersPtr> pendingSunDagShaders_;
    std::vector<viewer::PreparedSwRasterShadersPtr> pendingSwRasterShaders_;
    std::unique_ptr<PendingShadowDag> pendingShadowDag_;
    std::vector<std::uint32_t> shadowPendingEvictions_;
    mutable std::mutex shadowDagCacheLock_;
    std::unordered_map<ShadowDagCacheKey, ShadowDagCacheEntry, ShadowDagCacheKeyHash> shadowDagCache_;
    std::list<ShadowDagCacheKey> shadowDagCacheLru_;
    std::size_t shadowDagCacheBytes_{0};
    bool gpuStatsLogged_{};
    bool grassFallbackLogged_{};
    bool terrainActive_{};
    bool lastWasWorldMap_{false};
    bool worldMapLogged_{false};
    bool worldMapStatsLogged_{false};
    std::uint64_t worldMapFirstGpuFrame_{0};
    std::atomic<bool> worldMapOverflowed_{false};
    bool lastReflectionSucceeded_{true};
    bool hasHiddenFormIds_{false};
    std::vector<std::uint32_t> lastHiddenFormIds_;
};
} // namespace snan::skse
