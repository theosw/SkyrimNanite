#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace snan::viewer { class ExclusionRules; }

namespace snan::skse {
enum class RibbonProbe : std::uint8_t { Off, Trace, DepthOnly, MainOnly, PostZOnly, HideNamed };
enum class ImageTraceMode : std::uint8_t { Off, Replacement, Reference };

// Written like "Shift+Home" in the INI.
struct Hotkey {
    int key{};
    bool ctrl{}, shift{}, alt{};
    static std::optional<Hotkey> Parse(std::string_view text);
    static constexpr bool Supported(int vk) noexcept {
        return (vk >= 'A' && vk <= 'Z') || (vk >= '0' && vk <= '9') || (vk >= 0x70 && vk <= 0x87) ||
               vk == 0x24 || vk == 0x23 || vk == 0x2D; // Home, End, Insert
    }
    std::string Text() const;
    // Once for each press, with exactly these modifiers. `down` tells whether a virtual key is down, and `held`
    // keeps the state between two calls.
    template <class Down> bool Pressed(const Down& down, bool& held) const {
        const bool now = key && down(key);
        return !std::exchange(held, now) && now && down(0x11) == ctrl && down(0x10) == shift && down(0x12) == alt;
    }
    bool operator==(const Hotkey&) const = default;
};

// Synchronized DirectInput modifier tracker for SettingsPanel::IsOwnKey.
// Clears on focus loss (e.g. Alt-Tab where Alt-up never reaches DirectInput) and bounds any
// stale DirectInput bit to a short window unless GetAsyncKeyState agrees.
struct HotkeyModifierTracker {
    static constexpr std::uint64_t kMaxStaleMs = 350;
    bool lCtrl{}, rCtrl{}, lShift{}, rShift{}, lAlt{}, rAlt{};
    std::uint64_t ctrlSeenMs{}, shiftSeenMs{}, altSeenMs{};

    void Clear() noexcept {
        lCtrl = rCtrl = lShift = rShift = lAlt = rAlt = false;
        ctrlSeenMs = shiftSeenMs = altSeenMs = 0;
    }
    void Observe(std::uint32_t idCode, bool down, std::uint64_t nowMs) noexcept {
        switch (idCode) {
        case 0x1D: if (down && !lCtrl) ctrlSeenMs = nowMs; lCtrl = down; break;
        case 0x9D: if (down && !rCtrl) ctrlSeenMs = nowMs; rCtrl = down; break;
        case 0x2A: if (down && !lShift) shiftSeenMs = nowMs; lShift = down; break;
        case 0x36: if (down && !rShift) shiftSeenMs = nowMs; rShift = down; break;
        case 0x38: if (down && !lAlt) altSeenMs = nowMs; lAlt = down; break;
        case 0xB8: if (down && !rAlt) altSeenMs = nowMs; rAlt = down; break;
        default: break;
        }
    }
    void Sync(bool foreground, bool asyncCtrl, bool asyncShift, bool asyncAlt, std::uint64_t nowMs) noexcept {
        if (!foreground) {
            Clear();
            return;
        }
        if (asyncCtrl) ctrlSeenMs = nowMs;
        if (asyncShift) shiftSeenMs = nowMs;
        if (asyncAlt) altSeenMs = nowMs;
    }
    static bool Active(bool diDown, bool asyncDown, std::uint64_t seenMs, std::uint64_t nowMs) noexcept {
        return asyncDown || (diDown && seenMs != 0 && nowMs >= seenMs && (nowMs - seenMs) <= kMaxStaleMs);
    }
    bool Ctrl(bool asyncDown, std::uint64_t nowMs) const noexcept { return Active(lCtrl || rCtrl, asyncDown, ctrlSeenMs, nowMs); }
    bool Shift(bool asyncDown, std::uint64_t nowMs) const noexcept { return Active(lShift || rShift, asyncDown, shiftSeenMs, nowMs); }
    bool Alt(bool asyncDown, std::uint64_t nowMs) const noexcept { return Active(lAlt || rAlt, asyncDown, altSeenMs, nowMs); }
};
// The user's own file next to the mod's INI, SkyrimNanite_Custom.ini. No release contains it, so updates leave it
// alone. Every reader of the INI has to read it right after the INI.
inline std::filesystem::path CustomIni(const std::filesystem::path& ini) {
    if (ini.empty()) return {};
    auto name = ini.stem();
    name += L"_Custom";
    name += ini.extension();
    return ini.parent_path() / name;
}
// What "auto" stands for in the INI.
struct Environment {
    bool enb{};      // ENBSeries runs the picture
    bool balanced{}; // The distance was built for a card below 10 GB
    bool communityShaders{};
    bool flatWorldMap{}; // Flat/paper world map mod (e.g. FWMF / FlatMapMarkersSSE) detected
};

// Snapshot of the game's live settings. The two fades are independent.
// A missing distance must never turn into permission to draw over native grass.
struct NativeGrassSettings {
    float start{-1.f}, range{-1.f};
    int enableFade{-1}, cellRadius{-1};
    float fadeInTime{};

    float Limit(float maxDistance, unsigned gridLength) const noexcept;
    double FadeInSeconds() const noexcept;
};

// ENB SDK 1.002. The DLL stays loaded when the player turns effects off.
// Sample once on the render thread before any shadow or world pass.
struct EnbFrame {
    struct Parameter {
        std::uint32_t data[4]{}, size{}, type{};
    };
    using GetParameter = bool (*)(const char*, const char*, const char*, Parameter*);
    using GetState = long (*)(long);
    bool active{};
    std::array<float, 6> weights{};
    static EnbFrame Read(GetParameter parameter, GetState time);
};

struct Config {
    bool enabled = true;
    bool stereo = false; // Skyrim VR, not a setting
    bool suppressVanillaObjectLOD = true;
    bool suppressVanillaTreeLOD = true;
    // Guard BGSDistantObjectBlock::{Attach,Prepare,Detach} against null blocks returned by corrupt .bto / BSA cache reads.
    bool guardNullObjectLodBlocks = true;
    // Suppress vanilla object LOD at SetupAndDrawPass instead of BGSTerrainManager::SetCullState(cullObjects=true).
    bool suppressObjectLODViaDrawFilter = false;
    bool preserveTerrainLOD = true;
    bool trackEnableParents = true;
    bool preserveNativeDepthTies = false;
    float errorThresholdPx = 2.0f;
    float distantRenderScale = 1.0f;
    std::uint32_t benchmarkRun = 0;
    std::uint32_t traversalRun = 0;
    bool benchmarkReferenceOnly = false;
    bool activeCellStaticNanite = false; // Startup-only, experimental static draws and reference probes.
    bool activeCellWhitelistCensus = false; // Opt-in read-only active-cell static-opaque opportunity census (zero suppression).
    bool activeCellWhitelist = false; // Opt-in live 0-horizon active-cell static-opaque whitelist replacement (default OFF, hot-toggleable).
    bool activeCellEarlySuppress = false; // Opt-in early pre-batch suppression at BSTriShape::OnVisible when ActiveCellWhitelist=true (default OFF, hot-toggleable).
    bool activeCellNearShadows = false; // Opt-in native directional shadow-cascade reception & near-field composite fast path when ActiveCellWhitelist=true (default OFF, hot-toggleable; designed for MinRing=0).
    std::uint32_t activeCellWhitelistScope = 1; // 1 = primary static-opaque (mountains/rocks/architecture), 2 = all strict exterior statics.
    bool activeCellWhitelistAllowEnvMap = true; // Allow kEnvMap/kProjectedUV when ActiveCellWhitelist=true (still blocks glow/emissive/parallax/PBR).
    bool activeCellWhitelistAllowTwoSided = false; // Opt-in M2: allow opaque rigid kTwoSided mountain/rock/cliff slabs (still blocks foliage/alpha/decal).
    std::uint32_t activeCellWhitelistMinRing = 1; // Minimum active-cell Chebyshev ring (0 = full 0-150m grid, 1 = Ring 1/2 + skyCell [default]).
    std::uint32_t captureFrame = 0;
    bool captureSceneColor = false;
    ImageTraceMode captureImageStages = ImageTraceMode::Off;
    bool enableHiZ = true;
    bool softwareRaster = false;
    bool softwareRasterMasked = false;
    bool forceSm5Raster = false;
    bool unifiedVisBuffer = false;
    bool streamedMaterials = false;
    std::uint32_t materialStreamPoolMB = 256u;
    std::uint32_t materialStreamBudgetMBPerFrame = 4u;
    bool sceneDepthHiZ = false;
    bool repairWaterHorizon = true;
    bool matchImageFog = false;  // Optional native fog response on guarded winners.
    bool enableReverseZ = true;
    bool enableWaterReflections = true;
    bool worldMap = true;
    std::uint32_t debugMode = 0;
    float debugSplit = 0.f;
    float debugSplitFeatherPx = 0.f;
    bool debugSplitSweep = false;
    bool UsesLitView() const noexcept { return !debugMode || debugSplit > 0.f || debugSplitSweep; }
    float DebugPosition(double seconds) const noexcept;
    bool hotkeysRequireCtrlShift = true;
    bool freezeHandoffOnLoad = false; // Opt-in free camera for disposable exterior comparison profiles.
    // Debug: suppress vanilla LOD even while no SkyrimNanite dataset is ready (empty horizon).
    bool forceVanillaLODSuppression = false;
    // Private experiment. Keep native LOD through the initial streaming passes.
    bool prewarmBeforeSuppression = false;
    bool UsesPrewarm() const noexcept {
        // Explicit overlays, native observations and the forced-empty diagnostic
        // never participate in the replacement handoff.
        return prewarmBeforeSuppression && enabled && !benchmarkReferenceOnly && !forceVanillaLODSuppression &&
               (suppressVanillaObjectLOD || suppressVanillaTreeLOD);
    }
    // GPU paged cluster geometry streaming: 0 = upload every vertex/triangle statically; > 0 = fixed VRAM pool (MB)
    // for every non-root DAG group (roots stay pinned). Applied when a worldspace dataset is uploaded.
    std::uint32_t geometryPoolMB = 256;
    std::uint32_t streamBudgetMBPerFrame = 8;
    // Stream non-root DAG groups straight from the cooked .snan files (background reader) instead of keeping every
    // vertex in RAM. Only applies while GeometryPoolMB > 0.
    bool diskBackedStreaming = true;
    // Allow device-only resource creation during the next background cache load.
    bool backgroundUpload = true;
    // Distant grass can also cover the parts of loaded cells beyond the native fade.
    bool enableDistantGrass = true;
    bool enableGrassLod = false;
    bool enbLighting = false;
    bool enbShading = false;
    bool terrainShadows = false;
    bool reuseDistantGrass = false;
    bool nativeDetail = false;
    bool wideDetail = false;
    bool predictiveStreaming = false;
    bool landSurface = false;
    bool virtualTerrain = false;
    bool distantSunShadows = false;
    bool groundShadows = false; // Distant trees and buildings also shade what the game draws.
    void ApplyEnbAvailability(bool active) noexcept {
        if (!active) enbLighting = enbShading = groundShadows = false;
        if (!enbLighting) enbShading = false;
    }
    float groundFadeSeconds = 4.0f; // Fade the game's switch from distant to detailed ground. 0 leaves it alone.
    bool smoothCellHandoff = false;
    bool nativeLighting = false;
    bool walkTrace = false;
    bool objectHandoff = true;
    bool shadowRangeHandoff = false; // Keep drawing distant copies over loaded cells beyond fShadowDistance (off by default to preserve ENB Terrain Blending).
    bool evenGroundNoise = true; // Use noise.dds of the build when distant tiles are darker than near ground under the active noise.
    // Large lists use most F keys, and those mods rarely look at Shift.
    Hotkey menuKey{0x24, false, true, false};   // Shift+Home
    Hotkey compactMenuKey{'N', true, true, false}; // Ctrl+Shift+N, for keyboards without Home
    Hotkey toggleKey{0x78, true, true, false};  // Ctrl+Shift+F9
    // "Shift+Home or Ctrl+Shift+N". Empty if no key opens the settings.
    std::string MenuKeys() const;
    bool seasons = true; // Follow Seasons of Skyrim where the data has the season.
    bool shadowOverlap = false;
    bool staticLights = false;
    bool surfaceMasks = false;
    bool compactWorkBuffers = false;
    bool doubleTriangleCapacity = false;
    bool gpuBvhCull = false;
    std::uint32_t gpuBvhMinClusters = 64u;
    bool compactStreamingPool = false;
    bool naniteBitstreamCompression = false;
    bool snanV2Format = false;
    bool compressedVramPool = false;
    std::uint32_t decodedCacheMB = 32u;
    bool enableDistantNormals = true;
    bool enableDistantFx = true;
    // Settings are copied for every frame. Share the immutable load-time filters.
    std::shared_ptr<const viewer::ExclusionRules> exclusions;
    bool ExcludesTrees() const noexcept;
    std::uint32_t LodFilter(bool active, std::uint32_t objectsBit, std::uint32_t treesBit) const noexcept;
    // True when the active LOD draw filter suppresses every category Nanite is configured to own.
    // ExcludeTrees leaves tree LOD to the game by default. Only the objects bit is required.
    bool DrawFilterReady(std::uint32_t filter, std::uint32_t objectsBit, std::uint32_t treesBit) const noexcept;
    std::uint32_t opaqueDetail = 0;
    enum class HalfTextures : std::uint32_t { SmallCards, Always, Never } halfTextures = HalfTextures::SmallCards;
    bool enableDirectionalSnow = true;
    float directionalSnowStrength = 1.f;
    float treeCanopyFadeDistance = 0.f;
    bool treeSway = true;
    float treeSwayStrength = 1.0f;
    float treeSwayDisableDistance = 0.0f; // 0 = disabled (unchanged); >0 = UE 5.8 WPO disable distance (world units)
    bool csSnowCover = true;
    float grassMaxDistance = 36000.0f;
    float grassBrightness = 1.0f;
    float grassSaturation = 1.0f;
    float treeBrightness = 1.0f;
    float treeSaturation = 1.0f;
    float objectBrightness = 1.0f;
    float objectSaturation = 1.0f;
    bool autoNativeGrassLimit = true;
    float nativeGrassLimit = 0.0f; // Explicit limit or the live upper bound in auto mode. Zero excludes loaded cells.
    float nativeGrassFadeRange = 0.0f; // Only auto mode adjusts the upper bound for each mesh's alpha test.
    void ResolveNativeGrass(const NativeGrassSettings& live, unsigned gridLength) noexcept;
    bool UsesGrassHandoff() const noexcept { return objectHandoff && (autoNativeGrassLimit || nativeGrassLimit == 0.f); }
    float grassFullDistance = 0.0f; // Beyond it, thin gradually to a third. 0 keeps the baked density.
    bool enableShadowCascadeBatching = false;
    bool enablePointSpotShadowBatching = false;
    bool shadowBatchIncludeTrees = true;
    bool shadowBatchIncludeAlphaTest = false;
    // Track A (opt-in default-OFF): Nanite Cluster-DAG shadow LOD, SW micro-tri shadow raster, VSM-lite page cache, Multi-View culling.
    bool naniteShadowLod = false;
    float naniteShadowErrorTexels = 1.0f;
    bool naniteShadowSwRaster = false;
    bool naniteVsmPageCache = false;
    bool multiViewCull = false;
    // Opt-in (default OFF): in walled child cities (excluding Markarth), skip empty runtime placeholder cells
    // in the live 5x5 grid outside the city's authored footprint so close-in modded outskirts stay visible.
    bool tightCityExteriorFootprint = false;
    // Sync Skyrim's kMAIN_COPY / kPOST_ZPREPASS_COPY textures after compositing Nanite into kMAIN / kMAIN_DSV.
    bool syncMainCopies = true;
    // Frozen-camera diagnostics. HideNamed requires an exact, nonempty geometry name.
    RibbonProbe ribbonProbe = RibbonProbe::Off;
    std::string ribbonProbeGeometry;

    // A reference observation must never hide native geometry. Keep this
    // mode active during warmup with CaptureFrame=0, then request one ID.
    ImageTraceMode ImageTrace() const noexcept {
        if (!enabled || !captureSceneColor || benchmarkRun || !syncMainCopies || !matchImageFog ||
            !repairWaterHorizon || debugMode || ribbonProbe != RibbonProbe::Off || forceVanillaLODSuppression ||
            enableShadowCascadeBatching || enablePointSpotShadowBatching)
            return ImageTraceMode::Off;
        if (captureImageStages == ImageTraceMode::Reference && !suppressVanillaObjectLOD && !suppressVanillaTreeLOD)
            return ImageTraceMode::Reference;
        if (captureImageStages == ImageTraceMode::Replacement && suppressVanillaObjectLOD && suppressVanillaTreeLOD)
            return ImageTraceMode::Replacement;
        return ImageTraceMode::Off;
    }

    static constexpr std::uint32_t debugModeCount = 8;
    // Common renderer settings only. The observer role and run IDs are
    // validated separately, so a passive reference can match a candidate.
    std::uint64_t BenchmarkPreset() const noexcept;
    void LockBenchmarkMode(bool passive) {
        benchmarkReferenceOnly = passive;
        if (!passive) return;
        enabled = forceVanillaLODSuppression = enableShadowCascadeBatching = enablePointSpotShadowBatching = false;
        naniteShadowLod = naniteShadowSwRaster = naniteVsmPageCache = multiViewCull = false;
        naniteBitstreamCompression = false;
        snanV2Format = false;
        compressedVramPool = false;
        activeCellWhitelist = false;
        activeCellEarlySuppress = false;
        activeCellNearShadows = false;
        activeCellWhitelistCensus = false;
        captureFrame = 0;
        captureSceneColor = false;
        captureImageStages = ImageTraceMode::Off;
        ribbonProbe = RibbonProbe::Off;
    }
    // Skyrim VR draws each frame for two eyes. Everything here knows only one camera, or belongs to a pass that VR never runs.
    // Because desktop and VR share one INI, enforce all stereo-unsafe defaults, auto resolutions, and overrides here
    // after every Config::Load and hot reload without altering desktop behavior.
    void RestrictToStereoSurfaces() noexcept {
        stereo = true;
        freezeHandoffOnLoad = activeCellWhitelistAllowTwoSided = false;
        softwareRaster = softwareRasterMasked = forceSm5Raster = unifiedVisBuffer = streamedMaterials = false;
        gpuBvhCull = sceneDepthHiZ = debugSplitSweep = false;
        doubleTriangleCapacity = compactWorkBuffers = compactStreamingPool = naniteBitstreamCompression = false;
        snanV2Format = compressedVramPool = false;
        decodedCacheMB = 32u;
        nativeDetail = wideDetail = staticLights = surfaceMasks = false;
        naniteShadowLod = naniteShadowSwRaster = naniteVsmPageCache = multiViewCull = false;
        activeCellWhitelist = activeCellWhitelistCensus = activeCellWhitelistAllowEnvMap = false;
        activeCellEarlySuppress = activeCellNearShadows = false;
        tightCityExteriorFootprint = false;
        treeSwayDisableDistance = 0.f;
        shadowBatchIncludeAlphaTest = terrainShadows = false;
        menuKey = compactMenuKey = {};
        prewarmBeforeSuppression = predictiveStreaming = false;
        distantRenderScale = 1.f;
        repairWaterHorizon = matchImageFog = false;
        preserveNativeDepthTies = false;
        enableWaterReflections = false;
        reuseDistantGrass = false;
        smoothCellHandoff = shadowRangeHandoff = false;
        groundShadows = distantSunShadows = shadowOverlap = landSurface = false;
        enableShadowCascadeBatching = enablePointSpotShadowBatching = false;
        enbLighting = enbShading = false;
        worldMap = false;
        virtualTerrain = activeCellStaticNanite = false;
        debugMode = 0;
        debugSplit = 0.f;
        debugSplitFeatherPx = 0.f;
        captureFrame = 0;
        captureSceneColor = false;
        captureImageStages = ImageTraceMode::Off;
        ribbonProbe = RibbonProbe::Off;
        ribbonProbeGeometry.clear();
    }
    // Later files win: the mod's INI, the user's CustomIni() next to it, and `own` with what the player chose in the game.
    static std::optional<Config> Load(const std::filesystem::path& file, const std::filesystem::path& own = {},
                                      const Environment& environment = {});
    struct Change {
        const char* section;
        const char* key;
        std::string value; // Empty goes back to the INI files.
    };
    // Keeps choices from the settings panel in `own`, and drops all earlier ones first on a reset. Neither INI in the
    // mod folder is written: below Mod Organizer, new files there would end up in Overwrite.
    static bool Save(const std::filesystem::path& own, std::span<const Change> changes, bool reset = false);
};

// Inspects NGIO's GrassControl.ini / GrassControl.config.txt for settings that render native grass
// outside Skyrim's attached 5x5 grid (rings 3-10), which overlaps SkyrimNanite distant grass.
// Returns empty when no overlap is configured.
std::string DetectNgioNgOverlap(std::string_view grassControlIni);
std::string DetectNgioExtendedGrassOverlap(std::string_view grassControlText);
} // namespace snan::skse
