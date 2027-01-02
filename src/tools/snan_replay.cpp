// Deterministic replay of a captured exterior view. No game, swapchain or window.
#include "viewer/ReplayFrame.h"
#include "viewer/ParentVisibility.h"
#include "viewer/PhotoTextures.h"
#include "pipeline/ProfileSources.h"
#include "world/Mo2Profile.h"
#include "viewer/SceneBuilder.h"
#include "viewer/SurfaceLighting.h"
#include "pipeline/StaticLightCache.h"
#include "viewer/StandaloneD3D11.h"
#include "viewer/ShadowCascadeBatcher.h"
#include "pipeline/DistantTextureAtlas.h"
#include "ReferenceGeometry.h"
#include "ActiveCellReplay.h"
#include <DirectXPackedVector.h>
#include <miniz.h>
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {
using namespace snan;
using namespace snan::viewer;
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

constexpr std::array<std::wstring_view, 6> questStages{
    L"dead", L"alive", L"sapling", L"growth2", L"growth3", L"growth4"};
static_assert(questStages.size() == snan::world::questRoles.size());

struct Options {
    enum class Still { Off, Adaptive, Finest } still{};
    fs::path cache, output;
    world::Mo2Options sources;
    UINT sourceMiB{1536};
    bool sourceAllMips{};
    std::vector<fs::path> views;
    std::vector<UINT> hideForms;
    UINT activeForm{};
    UINT frames{90}, warmup{30};
    UINT poolMB{256}, streamMB{8};
    UINT prewarmLimit{};
    bool streamStress{};
    float turnDegrees{};
    UINT turnFrames{};
    bool rebuildHiZ{};
    bool distantFx{true};
    float snowStrength{1.f}, canopyFadeDistance{};
    bool shadowOverlap{}, staticLights{}, surfaceMasks{}, compactWorkBuffers{}, doubleTriangleCapacity{};
    bool softwareRaster{}, forceSm5{}, swMasked{}, gpuBvh{}, compactPool{}, bitstreamCompression{}, snanV2{}, compressedVramPool{}, unifiedVis{}, streamedMaterials{}, dumpPng{};
    UINT gpuBvhMinClusters{64u};
    UINT decodedCacheMB{32};
    bool clearNativeDepth{}, printFrameTimes{};
    bool shadowBench{}, naniteShadowLod{}, naniteShadowSwRaster{}, naniteVsmPageCache{}, multiViewCull{};
    float shadowErrorTexels{1.f}, swShadowMaxPx{12.f};
    float treeWind{0.f};
    float treeSwayDisableDistance{0.f};
    UINT matPoolMB{256}, matBudgetMB{4};
    bool warp{};
    bool terrain{}, nativeDetail{}, wideDetail{}, predictiveStreaming{}, distantSunShadows{}, groundShadows{}, landSurface{};
    bool collectGrassStats{true};
    bool ignoreParents{};
    bool legacyParentFlags{};
    bool preColor{}, preNormal{}, preserveNativeDepthTies{};
    bool probePostZ{};
    std::optional<float> lodWaterHeight;
    bool photo{}, finerNeedles{}, spotParents{};
    UINT questBit{}; // Single synthetic state for offline inspection only.
    float nativeGrassLimit{}, grassFullDistance{}, grassThinPixels{-1};
    float grassBrightness{1.f};
    float errorThresholdPx{2.f};
    float screenShadow{}, screenOcclusion{};
    UINT motionFrames{};
    std::vector<UINT> captureAt;
    bool reuse{};
    bool backfaceCone{true};
    UINT opaqueDetail{};
    bool scene{true}, grass{true}, grassLod{true}, snow{true}, normals{true}, full{}, copies{true}, repair{}, chunkGrass{}, unindexed{};
};

Options Parse(int argc, wchar_t** argv) {
    Options o;
    bool warmupSet{}, framesSet{}, streamLimit{}, matLimitSet{}, decodedCacheSet{};
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        auto value = [&]() {
            if (++i == argc) throw std::runtime_error("Missing option value");
            return std::wstring(argv[i]);
        };
        if (a == L"--cache") o.cache = value();
        else if (a == L"--source-mo2") o.sources.directory = value();
        else if (a == L"--source-profile") o.sources.profile = value();
        else if (a == L"--source-all-mips") o.sourceAllMips = true;
        else if (a == L"--source-mib") {
            const auto arg = value();
            const auto n = std::stoul(arg);
            if (!n || n > 8192 || std::to_wstring(n) != arg) throw std::runtime_error("Source MiB must be 1..8192");
            o.sourceMiB = n;
        }
        else if (a == L"--out") o.output = value();
        else if (a == L"--hide-form" || a == L"--active-cell-static-nanite") {
            const auto id = value();
            if (id.size() != 8 || id.find_first_not_of(L"0123456789abcdefABCDEF") != std::wstring::npos ||
                id == L"00000000")
                throw std::runtime_error("Expected an eight-digit nonzero hexadecimal REFR ID");
            if (a == L"--hide-form") o.hideForms.push_back(std::stoul(id, nullptr, 16));
            else {
                if (o.activeForm) throw std::runtime_error("Select just one active REFR");
                o.activeForm = std::stoul(id, nullptr, 16);
            }
        }
        else if (a == L"--frames") {
            o.frames = std::stoul(value());
            framesSet = true;
        }
        else if (a == L"--still") {
            const auto mode = value();
            if (o.still != Options::Still::Off || (mode != L"adaptive" && mode != L"finest"))
                throw std::runtime_error("Select one --still mode: adaptive or finest");
            o.still = mode == L"finest" ? Options::Still::Finest : Options::Still::Adaptive;
            o.full = true;
        }
        else if (a == L"--warmup") {
            o.warmup = std::stoul(value());
            warmupSet = true;
        }
        else if (a == L"--stream-stress") o.streamStress = true;
        else if (a == L"--turn-degrees") {
            const auto text = value();
            std::size_t end{};
            const float degrees = std::stof(text, &end);
            if (o.turnDegrees || end != text.size() || !(std::abs(degrees) >= 1.f && std::abs(degrees) <= 180.f))
                throw std::runtime_error("--turn-degrees requires one signed angle of 1..180 degrees");
            o.turnDegrees = degrees;
        }
        else if (a == L"--turn-frames") {
            const auto text = value();
            const auto n = std::stoul(text);
            if (o.turnFrames || !n || n > 1200 || text != std::to_wstring(n))
                throw std::runtime_error("--turn-frames requires one count in 1..1200");
            o.turnFrames = n;
        }
        else if (a == L"--prewarm-limit") {
            const auto text = value();
            std::size_t end{};
            const auto limit = std::stoul(text, &end);
            if (o.prewarmLimit || !limit || limit > 1200 || end != text.size() || text != std::to_wstring(limit))
                throw std::runtime_error("--prewarm-limit requires one count in 1..1200");
            o.prewarmLimit = limit;
        }
        else if (a == L"--pool-mb" || a == L"--stream-mb") {
            streamLimit = true;
            const std::wstring text = value();
            std::size_t end{};
            const auto size = std::stoul(text, &end);
            if (!size || end != text.size() || size > (a == L"--pool-mb" ? 16384u : 1024u))
                throw std::runtime_error("Invalid geometry stream limit");
            (a == L"--pool-mb" ? o.poolMB : o.streamMB) = size;
        }
        else if (a == L"--debug") throw std::runtime_error("Standalone D3D11 debug devices are disabled.");
        else if (a == L"--warp") o.warp = true;
        else if (a == L"--no-scene") o.scene = false;
        else if (a == L"--no-grass-lod") o.grassLod = false;
        else if (a == L"--no-grass-stats") o.collectGrassStats = false;
        else if (a == L"--terrain-shadows") o.terrain = true;
        else if (a == L"--native-detail") o.nativeDetail = true;
        else if (a == L"--wide-detail") o.wideDetail = true;
        else if (a == L"--predictive-streaming") o.predictiveStreaming = true;
        else if (a == L"--distant-sun-shadows") o.distantSunShadows = true;
        else if (a == L"--ground-shadows") o.groundShadows = o.distantSunShadows = true;
        else if (a == L"--shadow-overlap") o.shadowOverlap = true;
        else if (a == L"--static-lights") o.staticLights = true;
        else if (a == L"--surface-masks") o.surfaceMasks = true;
        else if (a == L"--compact-work-buffers") o.compactWorkBuffers = true;
        else if (a == L"--double-triangle-capacity") o.doubleTriangleCapacity = o.compactWorkBuffers = true;
        else if (a == L"--software-raster") o.softwareRaster = true;
        else if (a == L"--force-sm5") o.forceSm5 = true;
        else if (a == L"--sw-masked") o.softwareRaster = o.swMasked = true;
        else if (a == L"--gpu-bvh") o.gpuBvh = true;
        else if (a == L"--gpu-bvh-min-clusters") {
            const auto arg = value();
            std::size_t end{};
            const auto n = std::stoul(arg, &end);
            if (n > 4096u || end != arg.size() || std::to_wstring(n) != arg)
                throw std::runtime_error("--gpu-bvh-min-clusters must be in 0..4096");
            o.gpuBvhMinClusters = n;
        }
        else if (a == L"--compact-pool") o.compactPool = true;
        else if (a == L"--bitstream-compression") o.bitstreamCompression = true;
        else if (a == L"--snan-v2") o.snanV2 = true;
        else if (a == L"--compressed-vram-pool") o.compressedVramPool = true;
        else if (a == L"--decoded-cache-mb") {
            decodedCacheSet = true;
            const auto arg = value();
            std::size_t end{};
            const auto n = std::stoul(arg, &end);
            if (n < 8u || n > 256u || end != arg.size() || std::to_wstring(n) != arg)
                throw std::runtime_error("--decoded-cache-mb must be an integer in 8..256");
            o.decodedCacheMB = n;
        }
        else if (a == L"--clear-native-depth") o.clearNativeDepth = true;
        else if (a == L"--print-frame-times") o.printFrameTimes = true;
        else if (a == L"--unified-vis") o.unifiedVis = true;
        else if (a == L"--streamed-materials") o.streamedMaterials = true;
        else if (a == L"--dump-png") o.dumpPng = true;
        else if (a == L"--shadow-bench") o.shadowBench = true;
        else if (a == L"--nanite-shadow-lod") o.naniteShadowLod = true;
        else if (a == L"--nanite-shadow-sw-raster") o.naniteShadowSwRaster = true;
        else if (a == L"--nanite-vsm-page-cache") o.naniteVsmPageCache = true;
        else if (a == L"--multi-view-cull") o.multiViewCull = true;
        else if (a == L"--sw-shadow-max-px") {
            const auto text = value();
            std::size_t n{};
            o.swShadowMaxPx = std::stof(text, &n);
            if (n != text.size() || !std::isfinite(o.swShadowMaxPx) || o.swShadowMaxPx < 4.f || o.swShadowMaxPx > 64.f)
                throw std::runtime_error("--sw-shadow-max-px must be in [4.0, 64.0]");
        }
        else if (a == L"--shadow-error-texels") {
            const auto text = value();
            std::size_t n{};
            o.shadowErrorTexels = std::stof(text, &n);
            if (n != text.size() || !std::isfinite(o.shadowErrorTexels) || o.shadowErrorTexels < 0.25f || o.shadowErrorTexels > 8.f)
                throw std::runtime_error("--shadow-error-texels must be in [0.25, 8.0]");
        }
        else if (a == L"--tree-wind") {
            const auto text = value();
            std::size_t n{};
            o.treeWind = std::stof(text, &n);
            if (n != text.size() || !std::isfinite(o.treeWind) || o.treeWind < 0.f || o.treeWind > 200.f)
                throw std::runtime_error("--tree-wind must be in [0.0, 200.0]");
        }
        else if (a == L"--tree-sway-disable-distance") {
            const auto text = value();
            std::size_t n{};
            o.treeSwayDisableDistance = std::stof(text, &n);
            if (n != text.size() || !std::isfinite(o.treeSwayDisableDistance) || o.treeSwayDisableDistance < 0.f || o.treeSwayDisableDistance > 200000.f)
                throw std::runtime_error("--tree-sway-disable-distance must be in [0.0, 200000.0]");
        }
        else if (a == L"--mat-pool-mb" || a == L"--mat-budget-mb") {
            matLimitSet = true;
            const auto arg = value();
            std::size_t end{};
            const auto n = std::stoul(arg, &end);
            const UINT maxVal = a == L"--mat-pool-mb" ? 8192u : 512u;
            if (!n || n > maxVal || end != arg.size() || std::to_wstring(n) != arg)
                throw std::runtime_error("Invalid material streaming limit");
            (a == L"--mat-pool-mb" ? o.matPoolMB : o.matBudgetMB) = n;
        }
        else if (a == L"--land-surface") o.landSurface = true;
        else if (a == L"--no-grass") o.grass = false;
        else if (a == L"--no-fx") o.distantFx = false;
        else if (a == L"--all-parents") o.ignoreParents = true;
        else if (a == L"--legacy-parent-flags") o.legacyParentFlags = true;
        else if (a == L"--pre-color") o.preColor = true;
        else if (a == L"--pre-normal") o.preNormal = true;
        else if (a == L"--probe-post-z") o.probePostZ = true;
        else if (a == L"--lod-water-height") {
            const auto arg = value();
            std::size_t end{};
            const float z = std::stof(arg, &end);
            if (o.lodWaterHeight || end != arg.size() || !std::isfinite(z))
                throw std::runtime_error("Expected one finite LOD water height");
            o.lodWaterHeight = z;
        }
        else if (a == L"--preserve-native-depth-ties") o.preColor = o.preserveNativeDepthTies = true;
        else if (a == L"--quest-stage") {
            const auto stage = value();
            const auto it = std::ranges::find(questStages, stage);
            if (o.questBit || it == questStages.end())
                throw std::runtime_error("Select one quest stage: dead, alive, sapling, growth2, growth3 or growth4");
            o.questBit = 1u << (it - questStages.begin());
        }
        else if (a == L"--native-grass-limit") {
            const auto text = value();
            std::size_t n{};
            o.nativeGrassLimit = std::stof(text, &n);
            if (n != text.size() || !std::isfinite(o.nativeGrassLimit) ||
                (o.nativeGrassLimit != 0 && !(o.nativeGrassLimit >= 1024 && o.nativeGrassLimit < 200000)))
                throw std::runtime_error("Invalid native grass limit");
        }
        else if (a == L"--grass-full-distance") o.grassFullDistance = std::stof(value());
        else if (a == L"--grass-thin-pixels") o.grassThinPixels = std::stof(value());
        else if (a == L"--reuse") o.reuse = true;
        else if (a == L"--motion-frames") o.motionFrames = std::stoul(value());
        else if (a == L"--capture-at") {
            const auto text = value();
            std::size_t end{};
            const auto at = std::stoul(text, &end);
            if (end != text.size() || at >= 100000 || o.captureAt.size() >= 64 ||
                (!o.captureAt.empty() && at <= o.captureAt.back()))
                throw std::runtime_error("Use up to 64 distinct, ascending frame indices");
            o.captureAt.push_back(at);
        }
        else if (a == L"--screen-shadow" || a == L"--screen-occlusion") {
            const auto text = value();
            std::size_t end{};
            const float v = std::stof(text, &end);
            if (end != text.size() || !std::isfinite(v) || v < 0.f || v > (a == L"--screen-shadow" ? 1.f : 3.f))
                throw std::runtime_error("Invalid screen shading strength");
            (a == L"--screen-shadow" ? o.screenShadow : o.screenOcclusion) = v;
        }
        else if (a == L"--unindexed") o.unindexed = true;
        else if (a == L"--rebuild-hiz") o.rebuildHiZ = true;
        else if (a == L"--chunk-grass") o.chunkGrass = true;
        else if (a == L"--no-snow") o.snow = false;
        else if (a == L"--snow-strength" || a == L"--tree-canopy-fade-distance" || a == L"--grass-brightness") {
            const auto text = value();
            std::size_t n{};
            const float amount = std::stof(text, &n);
            if (n != text.size() || !std::isfinite(amount))
                throw std::runtime_error("Invalid material setting");
            if (a == L"--grass-brightness") {
                if (amount < 0.25f || amount > 2.f) throw std::runtime_error("Grass brightness must be in [0.25,2]");
                o.grassBrightness = amount;
            } else if (a == L"--snow-strength") {
                if (amount < 0.f || amount > 1.f) throw std::runtime_error("Snow strength must be in [0,1]");
                o.snowStrength = amount;
            } else {
                if (amount != 0.f && (amount < 1.f || amount > 200000.f))
                    throw std::runtime_error("Tree canopy fade distance must be zero or in [1,200000]");
                o.canopyFadeDistance = amount;
            }
        }
        else if (a == L"--no-normals") o.normals = false;
        else if (a == L"--opaque-detail") o.opaqueDetail = std::stoul(value());
        else if (a == L"--no-copies") o.copies = false;
        else if (a == L"--static") o.full = true;
        else if (a == L"--photo") o.photo = o.full = true;
        else if (a == L"--finer-needles") o.finerNeedles = true;
        else if (a == L"--no-cone") o.backfaceCone = false;
        else if (a == L"--error-px") {
            const auto text = value();
            std::size_t n{};
            o.errorThresholdPx = std::stof(text, &n);
            if (n != text.size() || !(o.errorThresholdPx >= 0.01f && o.errorThresholdPx <= 32.f))
                throw std::runtime_error("Invalid pixel error threshold");
        }
        else if (a == L"--spot-parents") o.spotParents = true;
        else if (a == L"--repair") o.repair = true;
        else if (a.starts_with(L"-")) throw std::runtime_error("Unknown argument " + fs::path(a).string());
        else o.views.emplace_back(a);
    }
    const bool needSources = o.photo || o.streamedMaterials;
    if ((!o.sources.directory.empty() || !o.sources.profile.empty() || o.sourceMiB != 1536 || o.sourceAllMips) &&
        (o.sources.directory.empty() || o.sources.profile.empty() || !needSources ||
         (o.photo && (o.views.size() != 1 || o.output.empty() ||
                      (fs::exists(o.output) && (!fs::is_directory(o.output) || !fs::is_empty(o.output)))))))
        throw std::runtime_error("Use --source-mo2 DIR --source-profile NAME with --streamed-materials or with --photo (one view and fresh --out)");
    if (o.streamedMaterials && (o.sources.directory.empty() || o.sources.profile.empty()))
        throw std::runtime_error("--streamed-materials requires --source-mo2 DIR --source-profile NAME");
    if (o.streamedMaterials && (o.photo || o.still != Options::Still::Off))
        throw std::runtime_error("--streamed-materials cannot be combined with --photo or --still");
    if (o.forceSm5 && !o.softwareRaster)
        throw std::runtime_error("--force-sm5 requires --software-raster or --sw-masked");
    if (matLimitSet && !o.streamedMaterials)
        throw std::runtime_error("--mat-pool-mb and --mat-budget-mb require --streamed-materials");
    if (decodedCacheSet && !o.compressedVramPool)
        throw std::runtime_error("--decoded-cache-mb requires --compressed-vram-pool");
    if (o.activeForm) {
        if (o.views.size() != 1 || !o.scene || o.motionFrames || o.turnFrames || o.preColor || o.preNormal ||
            o.ignoreParents || o.spotParents || o.legacyParentFlags || o.questBit || !o.hideForms.empty() ||
            o.still != Options::Still::Off || o.landSurface || o.groundShadows || o.staticLights)
            throw std::runtime_error("--active-cell-static-nanite REFR needs one isolated view without overrides");
        o.grass = o.distantFx = false;
    }
    if (o.doubleTriangleCapacity && o.unindexed)
        throw std::runtime_error("--double-triangle-capacity needs indexed objects");
    if (o.photo && o.still != Options::Still::Off)
        throw std::runtime_error("Select the live --photo pass or an offline --still control");
    if (o.spotParents && (o.views.size() != 1 || o.ignoreParents || o.questBit || o.legacyParentFlags))
        throw std::runtime_error("--spot-parents needs one recorded view without visibility overrides");
    if ((o.screenShadow > 0 || o.screenOcclusion > 0) && (o.still != Options::Still::Off || o.photo))
        throw std::runtime_error("Screen shading requires ordinary replay");
    if (o.still != Options::Still::Off) {
        if (o.output.empty() || o.views.size() != 1 || framesSet || warmupSet || o.repair || o.preserveNativeDepthTies ||
            o.ignoreParents || o.legacyParentFlags || o.prewarmLimit || o.streamStress || streamLimit || !o.collectGrassStats ||
            (fs::exists(o.output) && (!fs::is_directory(o.output) || !fs::is_empty(o.output))))
            throw std::runtime_error("--still needs one view and a fresh --out directory. No timing, streaming, "
                                     "legacy visibility or post-processing options are supported.");
        o.frames = 1;
        o.warmup = 0;
        o.copies = false;
    }
    if (o.questBit && o.ignoreParents)
        throw std::runtime_error("--quest-stage conflicts with --all-parents");
    if (o.full && (streamLimit || o.streamStress || o.predictiveStreaming))
        throw std::runtime_error("--static cannot use geometry streaming options");
    if ((o.turnFrames || o.turnDegrees) &&
        (!o.turnFrames || !o.turnDegrees || !o.streamStress || o.views.size() != 1 || o.prewarmLimit))
        throw std::runtime_error("Use --turn-degrees DEG --turn-frames N with one --stream-stress view and no --prewarm-limit");
    if (!o.captureAt.empty() && (!o.motionFrames || o.output.empty() || o.captureAt.back() >= o.frames))
        throw std::runtime_error("--capture-at needs --motion-frames, --out and measured frames");
    if ((o.reuse || o.motionFrames) &&
        (o.still != Options::Still::Off || o.streamStress || o.photo || o.landSurface || o.distantSunShadows ||
         !o.sources.directory.empty() || o.motionFrames > 64 || (o.motionFrames && o.preNormal)))
        throw std::runtime_error("--reuse and --motion-frames work with ordinary replay only");
    if (o.prewarmLimit && !o.streamStress)
        throw std::runtime_error("--prewarm-limit requires --stream-stress");
    if (o.streamStress) {
        if (warmupSet && o.warmup)
            throw std::runtime_error("--stream-stress records every arrival frame and cannot use warmup");
        if (!o.output.empty()) {
            if (fs::exists(o.output) && (!fs::is_directory(o.output) || !fs::is_empty(o.output)))
                throw std::runtime_error("Stress output requires a fresh directory");
            std::vector<std::wstring> stems;
            for (const auto& path : o.views) {
                const auto stem = path.stem().wstring();
                if (std::ranges::any_of(stems, [&](const auto& name) { return _wcsicmp(stem.c_str(), name.c_str()) == 0; }))
                    throw std::runtime_error("Output dumps require unique capture names. Omit --out on repeated routes.");
                stems.push_back(stem);
            }
        }
        o.warmup = 0;
    }
    if (!o.hideForms.empty() && (!o.scene || o.still != Options::Still::Off))
        throw std::runtime_error("--hide-form requires the ordinary scene upload without --still");
    if (o.lodWaterHeight && !o.probePostZ)
        throw std::runtime_error("--lod-water-height requires --probe-post-z (ordinary replays seed PostZ with main depth)");
    if (o.probePostZ && (!o.copies || !o.repair || o.output.empty()))
        throw std::runtime_error("Water diagnostics require --repair, --out and synchronized depth copies");
    if (o.cache.empty() || o.views.empty() || o.frames < 1 || o.frames > 100000 || o.warmup > 10000 || o.opaqueDetail > 2)
        throw std::runtime_error("Usage: snan_replay --cache <world cache> [--frames N] [--warmup N] [--out <dir>] "
                                 "[--no-scene] [--no-fx] [--no-grass] [--no-grass-lod] [--no-grass-stats] [--terrain-shadows] [--native-detail] [--distant-sun-shadows] [--shadow-overlap] [--static-lights] [--surface-masks] [--compact-work-buffers] [--land-surface] [--no-snow] [--no-normals] [--no-copies] "
                                 "[--snow-strength N] [--tree-canopy-fade-distance N] [--tree-wind N] [--tree-sway-disable-distance N] [--screen-shadow N] [--screen-occlusion N] "
                                 "[--reuse] [--motion-frames N [--capture-at I ...]] "
                                 "[--all-parents | --quest-stage dead|alive|sapling|growth2|growth3|growth4] [--legacy-parent-flags] "
                                 "[--wide-detail] [--native-grass-limit N] [--grass-brightness N] [--static | --pool-mb N --stream-mb N --predictive-streaming "
                                 "--stream-stress [--prewarm-limit N | --turn-degrees DEG --turn-frames N]] [--repair] [--chunk-grass] "
                                 "[--pre-color] [--pre-normal] [--preserve-native-depth-ties] [--unindexed] [--rebuild-hiz] "
                                 "[--hide-form XXXXXXXX] [--active-cell-static-nanite XXXXXXXX] [--probe-post-z] [--lod-water-height Z] "
                                 "[--warp] [--double-triangle-capacity] [--opaque-detail 0|1|2] [--error-px N] [--no-cone] [--still adaptive|finest | --photo] "
                                 "[--source-mo2 DIR --source-profile NAME [--source-mib N] [--source-all-mips]] "
                                 "[--software-raster] [--force-sm5] [--sw-masked] [--gpu-bvh [--gpu-bvh-min-clusters N]] [--compact-pool] [--bitstream-compression] [--snan-v2] [--compressed-vram-pool [--decoded-cache-mb N]] [--unified-vis] "
                                 "[--streamed-materials [--mat-pool-mb N] [--mat-budget-mb N]] [--dump-png] "
                                 "[--finer-needles] [--spot-parents] <view.snview> ...");
    return o;
}

void Require(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error.empty() ? "Replay operation failed" : error);
}

// Fixed exposure for both sides. No automatic contrast or temporal history.
// Always keep the linear FP16 output as the measurement source.
void WriteHdrPreview(const fs::path& input, const fs::path& output, UINT width, UINT height,
                     bool createOnly = false) {
    std::array<unsigned char, 65536> lut{};
    for (unsigned i = 0; i < lut.size(); ++i) {
        const float linear = DirectX::PackedVector::XMConvertHalfToFloat(static_cast<std::uint16_t>(i));
        if (!std::isfinite(linear) || linear <= 0) continue;
        const float x = linear / (1.f + linear);
        const float srgb = x <= .0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - .055f;
        lut[i] = static_cast<unsigned char>(std::lround(255.f * srgb));
    }
    Require(fs::file_size(input) == 8ull * width * height, "Invalid HDR size");
    std::ifstream in(input, std::ios::binary);
    std::vector<unsigned char> rgb(std::size_t(width) * height * 3);
    std::vector<std::uint16_t> row(std::size_t(width) * 4);
    for (UINT y = 0; y < height; ++y) {
        Require(bool(in.read(reinterpret_cast<char*>(row.data()), width * 8ull)), "Incomplete still color");
        for (UINT x = 0; x < width; ++x)
            for (UINT ch = 0; ch < 3; ++ch)
                rgb[(std::size_t(y) * width + x) * 3 + ch] = lut[row[4 * x + ch]];
    }
    std::size_t bytes{};
    std::unique_ptr<void, decltype(&mz_free)> png(tdefl_write_image_to_png_file_in_memory_ex(
        rgb.data(), int(width), int(height), 3, &bytes, 4, false), mz_free);
    Require(png && bytes, "Cannot encode still preview");
    std::ofstream out(output, createOnly ? std::ios::binary | std::ios::noreplace : std::ios::binary);
    out.write(static_cast<const char*>(png.get()), static_cast<std::streamsize>(bytes));
    out.close();
    Require(out.good(), "Cannot write still preview");
}

void WriteStillPreview(const fs::path& prefix, UINT width, UINT height) {
    WriteHdrPreview(fs::path(prefix) += ".rgba16f", fs::path(prefix) += ".png", width, height);
}

struct Target {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11ShaderResourceView> srv;

    Target(ID3D11Device* dev, const ReplayFrame& f, DXGI_FORMAT format, bool source = false, bool sampled = false) {
        const bool isDepth = format == f.depthFormat;
        const bool d24 = f.depthFormat == DXGI_FORMAT_D24_UNORM_S8_UINT;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = f.params.rtWidth;
        d.Height = f.params.rtHeight;
        d.ArraySize = d.MipLevels = d.SampleDesc.Count = 1;
        d.Format = isDepth ? (d24 ? DXGI_FORMAT_R24G8_TYPELESS : DXGI_FORMAT_R32_TYPELESS) : format;
        d.BindFlags = isDepth ? D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE : D3D11_BIND_RENDER_TARGET;
        if (sampled) d.BindFlags |= D3D11_BIND_SHADER_RESOURCE;
        const D3D11_SUBRESOURCE_DATA init{f.depth.data(), d.Width * 4u, 0};
        Require(SUCCEEDED(dev->CreateTexture2D(&d, source ? &init : nullptr, &tex)), "Cannot create replay texture");
        if (source) return;
        if (isDepth) {
            D3D11_DEPTH_STENCIL_VIEW_DESC ds{};
            ds.Format = format;
            ds.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
            D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
            sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sv.Texture2D.MipLevels = 1;
            sv.Format = d24 ? DXGI_FORMAT_R24_UNORM_X8_TYPELESS : DXGI_FORMAT_R32_FLOAT;
            Require(SUCCEEDED(dev->CreateDepthStencilView(tex.Get(), &ds, &dsv)) &&
                    SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), &sv, &srv)), "Cannot create replay depth views");
        } else {
            Require(SUCCEEDED(dev->CreateRenderTargetView(tex.Get(), nullptr, &rtv)), "Cannot create replay color view");
            if (sampled)
                Require(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv)), "Cannot create main color SRV");
        }
    }

    ComPtr<ID3D11Texture2D> Stage(ID3D11Device* dev, ID3D11DeviceContext* ctx) const {
        D3D11_TEXTURE2D_DESC d{};
        tex->GetDesc(&d);
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> stage;
        Require(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &stage)), "Staging allocation failed");
        ctx->CopyResource(stage.Get(), tex.Get());
        return stage;
    }

    void Dump(ID3D11Device* dev, ID3D11DeviceContext* ctx, fs::path file, UINT bpp) const {
        const auto stage = Stage(dev, ctx);
        D3D11_TEXTURE2D_DESC d{};
        stage->GetDesc(&d);
        D3D11_MAPPED_SUBRESOURCE m{};
        Require(SUCCEEDED(ctx->Map(stage.Get(), 0, D3D11_MAP_READ, 0, &m)), "Readback failed");
        std::ofstream out(file, std::ios::binary);
        for (UINT y = 0; y < d.Height; ++y)
            out.write(static_cast<char*>(m.pData) + std::size_t(y) * m.RowPitch, d.Width * bpp);
        ctx->Unmap(stage.Get(), 0);
        out.close();
        Require(out.good(), "Writing replay dump failed");
    }
};

// Rotate the camera about the captured eye, keeping the same cell mask, world
// lighting, pitch, projection and jitter. Always transform the original matrices
// so the last frame can use the unmodified capture with no accumulated drift.
void StartTurnFrame(ExternalRenderParams& p, const ExternalRenderParams& capture, float yaw, bool initial = false) {
    using namespace DirectX;
    const auto eye = XMVectorSubtract(XMLoadFloat3(&p.cameraWorldPos), XMLoadFloat3(&p.posAdjust));
    const auto transform = XMMatrixTranslationFromVector(XMVectorNegate(eye)) *
                           XMMatrixRotationZ(-XMConvertToRadians(yaw)) * XMMatrixTranslationFromVector(eye);
    const auto rotate = [&](XMFLOAT4X4& out, const XMFLOAT4X4& base) {
        if (yaw == 0.f) out = base;
        else XMStoreFloat4x4(&out, transform * XMLoadFloat4x4(&base));
    };
    const auto last = p.viewProj, lastStable = p.viewProjUnjittered;
    rotate(p.viewProj, capture.viewProj);
    rotate(p.viewProjUnjittered, capture.viewProjUnjittered);
    rotate(p.view, capture.view);
    p.prevViewProj = initial ? p.viewProj : last;
    p.prevViewProjUnjittered = initial ? p.viewProjUnjittered : lastStable;
    p.prevPosAdjust = p.posAdjust;
}

// Compare *composited* depth on the same native frame. No color-drift proxy,
// no stencil comparison, no added renders or disk flush between observations.
void CompareTurnDepth(ID3D11DeviceContext* ctx, const ReplayFrame& f, ID3D11Texture2D* first, ID3D11Texture2D* last,
                      bool settled) {
    const auto width = f.params.rtWidth;
    const auto mask = f.depthFormat == DXGI_FORMAT_D24_UNORM_S8_UINT ? 0x00ffffffu : 0xffffffffu;
    std::vector<UINT> values(f.depth.size());
    UINT missing{}, extra{}, changed{}, finalCovered{};
    for (auto* tex : {first, last}) {
        D3D11_MAPPED_SUBRESOURCE m{};
        Require(SUCCEEDED(ctx->Map(tex, 0, D3D11_MAP_READ, 0, &m)), "Turn depth readback failed");
        for (UINT y = 0; y < f.params.rtHeight; ++y) {
            const auto* row = reinterpret_cast<const UINT*>(static_cast<const char*>(m.pData) + std::size_t(y) * m.RowPitch);
            for (UINT x = 0; x < width; ++x) {
                const auto idx = y * width + x;
                const auto value = row[x] & mask;
                if (tex == first) values[idx] = value;
                else {
                    const auto original = f.depth[idx] & mask;
                    finalCovered += value != original;
                    missing += values[idx] == original && value != original;
                    extra += values[idx] != original && value == original;
                    changed += values[idx] != value;
                }
            }
        }
        ctx->Unmap(tex, 0);
    }
    std::printf("TURN_DEPTH settled=%d finalCovered=%u firstMissing=%u firstExtra=%u depthChanged=%u\n",
                settled, finalCovered, missing, extra, changed);
}

struct ShadowBenchSceneInfo {
    std::shared_ptr<const DiskBackingStore> diskStore;
    std::vector<SnanDiskSource> assetDiskSources;
    std::vector<std::vector<std::uint32_t>> assetDiffuseSlices;
    std::vector<SceneInstance> instances;
    ComPtr<ID3D11ShaderResourceView> diffuseAtlas[2];
};

UINT LoadCache(D3D11NaniteRenderer& r, const Options& opt, const ReplayFrame& view, PhotoCatalog& catalog,
               ShadowBenchSceneInfo* benchInfo = nullptr) {
    const auto world = view.world;
    RealTamrielLoadOptions load;
    load.runtimeWorldspace = world;
    load.diskBackedGeometry = !opt.full;
    load.requireParentCoverage = opt.photo || opt.spotParents || opt.still != Options::Still::Off;
    load.replayLegacyParentFlags = opt.legacyParentFlags;
    load.preferSnanV2 = opt.snanV2;
    load.keepSnanV2Compressed = opt.compressedVramPool;
    Scene scene;
    pipeline::SnanTextureAtlas atlas;
    std::string err;
    const auto& dir = opt.cache;
    Require(BuildRealTamrielScene(dir / "world.swld", dir / "world.sman", dir / "diffuse.satl", scene, &atlas, &err, load), err);
    if (opt.activeForm) {
        const auto [x, y] = active::LoadedCenter(view.cellMask);
        const auto input = world::LoadSwldFile(dir / "world.swld");
        const auto row = std::ranges::find(input.instances, opt.activeForm, &world::WorldInstance::formId);
        Require(row != input.instances.end() && row->worldspaceFormId == world, "REFR absent from this world");
        std::erase_if(scene.instances, [&](const auto& i) { return i.formId != opt.activeForm; });
        Require(scene.instances.size() == 1, "Expected one complete static placement");
        auto& i = scene.instances.front();
        const auto& asset = scene.assets.at(i.assetIndex);
        const auto& path = input.meshes.at(row->meshIndex).path;
        Require(active::Candidate(*row, path, i, asset, x, y), "Rejected active REFR or material");
        std::printf("ACTIVE isolated=%08X center=%d,%d cell=%d,%d clusters=%zu groups=%zu mesh=%s\n",
                    i.formId, x, y, i.cellX, i.cellY, asset.clusters.size(), asset.groups.size(), path.c_str());
        // Only this instance bypasses cell exclusion. Never unmask a cell shared with other placements.
        i.cellIndex = kInvalidCell;
        scene.fx.reset();
    }
    std::printf("REPLAY order=%016llX streamMiB=%u frames=%u warmup=%u preColor=%d terrain=%d grassLimit=%.1f detail=%u\n",
                scene.loadOrderHash, opt.streamMB, opt.frames, opt.warmup, opt.preColor, opt.terrain, opt.nativeGrassLimit,
                opt.opaqueDetail);
    if (opt.questBit)
        Require(scene.parents && scene.parents->questTrees.size() == questStages.size() && fs::exists(dir / "normal.satl"),
                "--quest-stage requires a verified quest tree cache and normal atlas");
    // Reuse captured conditions only with a verified exact catalog. Trailing
    // words of a legacy camera capture are never interpreted as parent bits.
    std::vector<UINT> liveMask;
    if (opt.spotParents) {
        Require(scene.parents != nullptr, "The recorded spot needs world.spar");
        const auto file = fs::path(opt.views.front()).replace_extension(".parents");
        liveMask = world::LoadParentVisibility(file, *scene.parents);
    }
    if (scene.parents) {
        const auto placed = std::count_if(scene.instances.begin(), scene.instances.end(),
                                          [](const auto& inst) { return inst.condition != 0; });
        std::printf("Conditional placements=%zu tracking=%s\n", std::size_t(placed),
                    opt.spotParents ? "recorded" : opt.ignoreParents ? "disabled" : "authored");
        std::printf("[ParentCoverage] ordinaryLinks=%u untracked=%u flags=%s. Source: %s.\n",
                    scene.conditionalInstances, scene.unresolvedParents,
                    opt.legacyParentFlags ? "legacy" : "current",
                    opt.spotParents ? "verified recorded spot" : "supplied cache, no live save state in capture");
        if (scene.unresolvedParents && load.requireParentCoverage)
            std::printf("[ParentCoverage] Omitted untracked placements from distant LOD.\n");
        else if (scene.unresolvedParents)
            std::printf("[ParentCoverage] Offline fallback treats untracked links as unconditional. "
                        "Use --legacy-parent-flags with old caches to reproduce pre-Pop In handling.\n");
        if (opt.ignoreParents) {
            // No save state was captured. Never force the six mutually exclusive variants on.
            std::erase_if(scene.instances, [](const auto& inst) { return inst.questTree; });
            for (auto& inst : scene.instances) inst.condition = 0;
            scene.parents.reset();
        }
    } else if (scene.conditionalInstances) {
        std::printf("[ParentCoverage] ordinaryLinks=%u no world.spar, legacy untracked visibility. "
                    "No live save state in capture.\n", scene.conditionalInstances);
    }
    std::printf("Near detail=%d distantSun=%d land=%d\n", opt.nativeDetail, opt.distantSunShadows, opt.landSurface);
    if (opt.terrain) {
        auto field = snan::world::LoadTerrain(dir / "terrain.sthf", world, scene.loadOrderHash);
        snan::world::TerrainHeightfield casters;
        if (fs::exists(dir / "mountains.sthf")) {
            casters = snan::world::LoadTerrainCasters(dir / "mountains.sthf", field, world, scene.loadOrderHash);
            std::printf("Terrain: verified mountain casters\n");
        }
        Require(r.SetTerrain(std::move(field), true, std::move(casters)), "Unable to initialize terrain shadows");
    }
    pipeline::AtlasViews masks;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> lamps;
    if (opt.staticLights) {
        const auto lights = pipeline::LoadStaticLights(dir / "world.slit", world, scene.loadOrderHash);
        const LightGrid grid(lights);
        lamps = grid.Upload(r.Device());
        std::printf("Static lights=%zu peak=%u bytes=%zu\n", lights.size(), grid.peak, grid.words.size() * 4);
        Require(bool(lamps), "No eligible lamps for this view");
    }
    if (fs::exists(dir / "normal.satl") || !scene.requiredLandscapeNormals.empty()) {
        auto normals = pipeline::SnanTextureAtlas::Load(dir / "normal.satl");
        Require(HasCompleteLandscapeNormals(scene, normals), "Incomplete landscape normal atlas");
        if (opt.questBit)
            Require(HasCompleteQuestNormals(scene, normals), "Incomplete quest tree normal atlas");
        if (opt.surfaceMasks) {
            Require(opt.nativeDetail, "Surface masks require --native-detail");
            const SurfaceMasks source(normals);
            masks = source.Upload(r.Device());
            std::printf("Surface masks=%u bytes=%zu\n", source.slices, source.pixels.size());
        }
        ResolveNormalAtlas(scene, normals);
        const pipeline::AtlasUpload upload(std::move(normals));
        if (!opt.sources.directory.empty()) catalog.Add(upload, true);
        auto n = upload.Upload(r.Device());
        std::printf("Normal BC1 savings: %.2f MiB\n", upload.BytesSaved() / 1048576.0);
        r.SetNormalAtlas(n[0].Get(), n[1].Get());
    }
    SgrsGrassCache grass;
    std::vector<std::uint32_t> slices;
    pipeline::GrassLod lod;
    const bool useGrass = opt.grass && fs::exists(dir / "grass.sgrs");
    if (useGrass) {
        Require(LoadSgrsFile(dir / "grass.sgrs", grass, &err), err);
        slices = ResolveGrassDiffuseSlices(grass, atlas);
        std::error_code ec;
        if (opt.grassLod && fs::exists(dir / "grass.slod", ec)) {
            try {
                lod = pipeline::LoadGrassLod(dir / "grass.slod", grass, atlas, slices);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Ignoring optional grass LOD: %s\n", e.what());
            }
        }
    }
    {
        const auto upload = PrepareDiffuseUpload(std::move(atlas), scene, slices, lod);
        if (!opt.sources.directory.empty()) catalog.Add(upload, false);
        auto diffuse = upload.Upload(r.Device());
        r.SetDiffuseAtlas(diffuse[0].Get(), diffuse[1].Get());
        if (benchInfo) {
            benchInfo->diffuseAtlas[0] = diffuse[0];
            benchInfo->diffuseAtlas[1] = diffuse[1];
        }
        std::printf("Diffuse BC1 savings: %.2f MiB, remapped=%d\n", upload.BytesSaved() / 1048576.0, upload.Remapped());
    }
    r.SetMaterialDetail(opt.normals, opt.snow, opt.opaqueDetail, opt.snowStrength, opt.canopyFadeDistance);
    UINT batches = 0;
    if (opt.still != Options::Still::Off) {
        auto mask = opt.spotParents ? liveMask : scene.parents ? InitialParentMask(*scene.parents) : std::vector<UINT>{};
        if (opt.questBit) mask.back() = opt.questBit;
        batches = reference::PlanBatches(scene, mask);
        // No changes to the game's upload path. Each bit now gates one
        // bounded set of instances, independent of the original cell mask.
        r.ClearScene();
        r.SetSnowColor(scene.snowColor);
        for (std::size_t i = 0; i < scene.assets.size(); ++i) {
            auto& a = scene.assets[i];
            if (opt.still == Options::Still::Finest) reference::KeepOriginalClusters(a);
            std::span<const UINT> normal;
            if (i < scene.assetNormalSlices.size()) normal = scene.assetNormalSlices[i];
            r.AddAsset(std::move(a), scene.assetDiffuseSlices.at(i), {}, normal);
        }
        for (const auto& inst : scene.instances)
            r.AddInstance(inst.assetIndex, inst.world, inst.cellIndex, inst.snow, inst.condition,
                          inst.treePlacement, inst.questTree, inst.materials);
        Require(r.CommitScene(&err, std::vector<UINT>((batches + 31) / 32)), err);
    } else {
        Require(UploadSceneMove(r, scene, &err), err);
        if (benchInfo) {
            benchInfo->diskStore = scene.diskStore;
            benchInfo->assetDiskSources = scene.assetDiskSources;
            benchInfo->assetDiffuseSlices = scene.assetDiffuseSlices;
            benchInfo->instances = scene.instances;
        }
        if (!opt.hideForms.empty()) {
            // Match the live instance mask. Leave the cache, parents and camera
            // alone so depth differences reveal which placement drew a surface.
            for (const UINT id : opt.hideForms) {
                const auto pieces = std::ranges::count_if(scene.instances, [id](const auto& i) { return i.formId == id; });
                std::printf("HIDE form=%08X pieces=%zu\n", id, static_cast<std::size_t>(pieces));
                Require(pieces > 0, "No uploaded object for --hide-form");
            }
            r.SetHiddenFormIds(opt.hideForms);
            Require(r.HiddenInstanceCount() > 0, "Empty --hide-form mask");
        }
        if (opt.spotParents)
            Require(r.SetConditionVisibilityMask(liveMask), "Cannot restore the recorded visibility mask");
    }
    if (opt.questBit && !batches) {
        auto mask = InitialParentMask(*scene.parents);
        mask.back() = opt.questBit;
        Require(r.SetConditionVisibilityMask(mask), "Cannot select offline quest tree stage");
        std::printf("Synthetic quest tree stage=0x%02X\n", opt.questBit);
    }
    if (opt.surfaceMasks) Require(bool(masks[0]), "Surface masks need a BC3 normal atlas");
    if (opt.shadowOverlap) Require(opt.distantSunShadows, "Shadow overlap needs --distant-sun-shadows");
    r.SetSurfaceLighting(lamps.Get(), masks[0].Get(), masks[1].Get());
    if (opt.landSurface) {
        auto land = LandPass::Load(r.Device(), StandaloneShaders(SNAN_SHADER_DIR), dir, world, scene.loadOrderHash);
        Require(bool(land), "LAND surface not available");
        r.SetLandSurface(std::move(land));
    }
    r.ReleaseSceneSourceData();
    if (useGrass) {
        Require(r.UploadGrassCache(std::move(grass), slices, &err, &lod), err);
        std::printf("Grass LOD: %u meshes\n", r.GrassInfo().lodMeshes);
    }
    std::printf("World=%08X instances=%u clusters=%u grass=%llu\n", world, r.Summary().instanceCount,
                r.Summary().clusterCount, static_cast<unsigned long long>(r.GrassInfo().instanceCount));
    return batches;
}

double Median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return (values[n / 2] + values[(n - 1) / 2]) * .5;
}

void RunShadowBench(D3D11NaniteRenderer& r, ID3D11DeviceContext* ctx, const Options& opt, const fs::path& file,
                    ReplayFrame& f, const ShadowBenchSceneInfo& benchInfo) {
    using namespace DirectX;
    auto* dev = r.Device();
    Target depth(dev, f, f.depthFormat), src(dev, f, f.depthFormat, true),
           main(dev, f, DXGI_FORMAT_R16G16B16A16_FLOAT, false, false),
           normals(dev, f, DXGI_FORMAT_R8G8B8A8_UNORM), motion(dev, f, DXGI_FORMAT_R16G16_FLOAT);

    auto p = f.params;
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.mainRTV = main.rtv.Get();
    p.normalRTV = normals.rtv.Get();
    p.motionRTV = motion.rtv.Get();
    p.sceneDepthHiZ = opt.scene;
    p.cellVisibleBitmask = f.cellMask.size() > kCellMaskWords
        ? std::span<const std::uint32_t>(f.cellMask).first(kCellMaskWords)
        : std::span<const std::uint32_t>(f.cellMask);
    p.enableGrass = false;
    p.enableDistantFx = false;
    p.errorThresholdPx = opt.errorThresholdPx;
    p.enableBackfaceCone = opt.backfaceCone;
    p.distantSunShadows = true;
    p.shadowOverlap = opt.shadowOverlap;
    p.terrainShadows = opt.terrain;
    p.groundShadows = false;
    p.naniteShadowLod = opt.naniteShadowLod;
    p.naniteShadowErrorTexels = opt.shadowErrorTexels;
    p.mainFrameSeconds = 0.0; // disable fade delay so every sun turn refreshes immediately

    // Ensure a sunlit elevation >= 15 deg so shadow benchmarks measure real daytime shadows.
    auto normalizeSun = [](XMFLOAT3 s) {
        const float len = std::sqrt(s.x * s.x + s.y * s.y + s.z * s.z);
        if (!std::isfinite(len) || len < 1e-5f || s.z / len < 0.25f) {
            s = {0.35f, 0.25f, 0.90f};
            const float l2 = std::sqrt(s.x * s.x + s.y * s.y + s.z * s.z);
            return XMFLOAT3{s.x / l2, s.y / l2, s.z / l2};
        }
        return XMFLOAT3{s.x / len, s.y / len, s.z / len};
    };
    const XMFLOAT3 baseSun = normalizeSun(p.sunDir);
    if (!(p.sunColor.x > 0.f || p.sunColor.y > 0.f || p.sunColor.z > 0.f))
        p.sunColor = {1.0f, 0.95f, 0.85f};
    const XMFLOAT3 baseCam = p.cameraWorldPos;
    auto rotateSunAzimuth = [](XMFLOAT3 s, float radians) {
        const float c = std::cos(radians), sn = std::sin(radians);
        return XMFLOAT3{s.x * c - s.y * sn, s.x * sn + s.y * c, s.z};
    };
    auto prepareMain = [&]() {
        ctx->CopyResource(depth.tex.Get(), src.tex.Get());
        constexpr float clear[4]{};
        ctx->ClearRenderTargetView(main.rtv.Get(), clear);
        ctx->ClearRenderTargetView(normals.rtv.Get(), clear);
    };

    const UINT warmup = std::max(opt.warmup, 12u);
    const UINT samples = std::min(std::max(opt.frames, 20u), 120u);

    std::printf("SHADOW_BENCH_BEGIN file=%s mode=%s errTex=%.2f cam=(%.1f,%.1f,%.1f) sun=(%.3f,%.3f,%.3f) warmup=%u frames=%u\n",
                file.filename().string().c_str(), opt.naniteShadowLod ? "dag" : "legacy", opt.shadowErrorTexels,
                baseCam.x, baseCam.y, baseCam.z, baseSun.x, baseSun.y, baseSun.z, warmup, samples);

    // ---- Suite A: DistantSun (full Tamriel Nanite scene) ----
    ComPtr<ID3D11Query> pipeQ;
    const D3D11_QUERY_DESC pipeDesc{D3D11_QUERY_PIPELINE_STATISTICS, 0};
    Require(SUCCEEDED(dev->CreateQuery(&pipeDesc, &pipeQ)), "Cannot create pipeline statistics query");
    auto readPipe = [&]() {
        D3D11_QUERY_DATA_PIPELINE_STATISTICS st{};
        HRESULT hr;
        while ((hr = ctx->GetData(pipeQ.Get(), &st, sizeof(st), 0)) == S_FALSE) std::this_thread::yield();
        Require(SUCCEEDED(hr), "Pipeline statistics unavailable");
        return st;
    };

    auto runDistantSunScenario = [&](const char* name, bool groundAll, bool rotateSun, bool panCam) {
        r.InvalidateExternalHistory();
        r.InvalidateHiZHistory();
        p.groundShadows = groundAll;
        p.sunDir = baseSun;
        p.cameraWorldPos = baseCam;

        for (UINT i = 0; i < warmup; ++i) {
            if (rotateSun) p.sunDir = rotateSunAzimuth(baseSun, float(i) * 0.006f);
            prepareMain();
            Require(r.RenderIntoExternalTargets(p), "DistantSun warmup failed");
            (void)r.ReadbackLastFrameStats();
            if (!opt.full) r.FlushDiskStreamingForTests();
        }
        (void)r.ReadbackDistantSunTimings(true);

        const auto refreshesBefore = r.DistantSunRefreshes();
        std::vector<double> frameTotal, sunTotal, sunCull, sunDraw, sunRange;
        std::uint32_t lastChunks = 0u, lastDraws = 0u;
        for (UINT i = 0; i < samples; ++i) {
            if (rotateSun) p.sunDir = rotateSunAzimuth(baseSun, float(warmup + i) * 0.006f);
            else p.sunDir = baseSun;
            if (panCam) p.cameraWorldPos = {baseCam.x + float(i) * 160.0f, baseCam.y, baseCam.z};
            else p.cameraWorldPos = baseCam;
            const auto prevRef = r.DistantSunRefreshes();
            prepareMain();
            Require(r.RenderIntoExternalTargets(p), "DistantSun bench frame failed");
            const auto tm = r.ReadbackLastFrameTimings();
            if (tm.valid) frameTotal.push_back(tm.totalMs);
            if (r.DistantSunRefreshes() > prevRef) {
                const auto st = r.ReadbackDistantSunTimings(true);
                if (st.valid) {
                    sunTotal.push_back(st.totalMs);
                    sunCull.push_back(st.cullMs);
                    sunDraw.push_back(st.drawMs);
                    sunRange.push_back(st.rangeMs);
                    lastChunks = st.chunks;
                    lastDraws = st.draws;
                }
            }
        }
        const auto refreshes = r.DistantSunRefreshes() - refreshesBefore;
        // Measure exact pipeline delta of one DistantSun refresh (refresh frame minus cached frame).
        std::uint64_t sunPrims = 0, sunVs = 0, sunPs = 0, sunCs = 0;
        if (rotateSun) {
            p.cameraWorldPos = baseCam;
            p.sunDir = rotateSunAzimuth(baseSun, 1.25f);
            prepareMain();
            ctx->Begin(pipeQ.Get());
            Require(r.RenderIntoExternalTargets(p), "DistantSun pipe refresh failed");
            ctx->End(pipeQ.Get());
            const auto withSun = readPipe();
            prepareMain();
            ctx->Begin(pipeQ.Get());
            Require(r.RenderIntoExternalTargets(p), "DistantSun pipe cached failed");
            ctx->End(pipeQ.Get());
            const auto cached = readPipe();
            sunPrims = withSun.IAPrimitives > cached.IAPrimitives ? withSun.IAPrimitives - cached.IAPrimitives : 0;
            sunVs = withSun.VSInvocations > cached.VSInvocations ? withSun.VSInvocations - cached.VSInvocations : 0;
            sunPs = withSun.PSInvocations > cached.PSInvocations ? withSun.PSInvocations - cached.PSInvocations : 0;
            sunCs = withSun.CSInvocations > cached.CSInvocations ? withSun.CSInvocations - cached.CSInvocations : 0;
        }
        const double medSunTotal = sunTotal.empty() ? 0.0 : Median(sunTotal);
        const double medSunCull = sunCull.empty() ? 0.0 : Median(sunCull);
        const double medSunDraw = sunDraw.empty() ? 0.0 : Median(sunDraw);
        const double medSunRange = sunRange.empty() ? 0.0 : Median(sunRange);
        const double medFrame = frameTotal.empty() ? 0.0 : Median(frameTotal);
        const double amortizedSun = samples ? (medSunTotal * double(refreshes) / double(samples)) : 0.0;
        std::printf("SHADOW_BENCH suite=distant_sun case=%s file=%s frames=%u refreshes=%llu "
                    "frameMs=%.4f sunMs=%.4f sunCullMs=%.4f sunDrawMs=%.4f sunRangeMs=%.4f amortizedMs=%.4f "
                    "draws=%u chunks=%u shadowTris=%llu shadowVs=%llu shadowPs=%llu shadowCs=%llu\n",
                    name, file.filename().string().c_str(), samples, static_cast<unsigned long long>(refreshes),
                    medFrame, medSunTotal, medSunCull, medSunDraw, medSunRange, amortizedSun,
                    lastDraws, lastChunks, static_cast<unsigned long long>(sunPrims),
                    static_cast<unsigned long long>(sunVs), static_cast<unsigned long long>(sunPs),
                    static_cast<unsigned long long>(sunCs));
    };

    runDistantSunScenario("ds_stationary", false, false, false);
    runDistantSunScenario("ds_sun_turn", false, true, false);
    runDistantSunScenario("ds_pan_160u", false, false, true);
    runDistantSunScenario("ds_all_sun_turn", true, true, false);

    // ---- Suite B: ShadowCascadeBatcher (4 directional cascades on real Tamriel active-grid LOD0 meshes) ----
    if (!benchInfo.diskStore || benchInfo.instances.empty()) {
        std::printf("SHADOW_BENCH suite=cascades4 status=skipped reason=no_scene_info\n");
        return;
    }

    constexpr float kGridHalfExtent = 12288.0f; // 6x6 cell footprint covering 4 cascades (1024..20480u)
    std::vector<const SceneInstance*> nearby;
    for (const auto& inst : benchInfo.instances) {
        if (inst.spin.Active() || inst.questTree) continue;
        if (std::abs(inst.world._41 - baseCam.x) <= kGridHalfExtent &&
            std::abs(inst.world._42 - baseCam.y) <= kGridHalfExtent) {
            nearby.push_back(&inst);
        }
    }

    ShadowCascadeBatcher batcher;
    std::string scbErr;
    Require(batcher.Initialize(dev, ctx, StandaloneShaders(SNAN_SHADER_DIR), &scbErr), scbErr);
    batcher.SetDiffuseAtlas(benchInfo.diffuseAtlas[0].Get(), benchInfo.diffuseAtlas[1].Get());

    std::uint64_t totalLod0Tris = 0;
    const bool useShadowDag = opt.naniteShadowLod || opt.naniteShadowSwRaster || opt.naniteVsmPageCache || opt.multiViewCull;
    if (useShadowDag) {
        std::unordered_map<std::uint32_t, std::uint32_t> dagAssetRemap;
        std::vector<SnanAsset> dagAssets;
        std::vector<std::vector<std::uint32_t>> dagSlices;
        std::vector<std::uint64_t> dagAssetLeafTris;
        for (const auto* inst : nearby) {
            if (dagAssetRemap.contains(inst->assetIndex)) continue;
            if (inst->assetIndex < benchInfo.assetDiskSources.size() &&
                benchInfo.assetDiskSources[inst->assetIndex].Valid()) {
                const auto fileIdx = benchInfo.assetDiskSources[inst->assetIndex].fileIndex;
                if (fileIdx < benchInfo.diskStore->files.size()) {
                    SnanAsset asset;
                    std::string loadErr;
                    if (LoadSnanFile(benchInfo.diskStore->files[fileIdx], asset, &loadErr)) {
                        bool fullyFiltered = false;
                        (void)FilterAlphaBlendFxSubmeshes(asset, &fullyFiltered);
                        if (!fullyFiltered && !asset.groups.empty() && !asset.clusters.empty()) {
                            std::uint64_t lt = 0;
                            for (const auto& c : asset.clusters)
                                if (c.refinedGroup == -1) lt += UnpackClusterTriangleCount(c.packedCounts);
                            const auto idx = static_cast<std::uint32_t>(dagAssets.size());
                            dagAssetRemap.emplace(inst->assetIndex, idx);
                            dagAssets.push_back(std::move(asset));
                            dagSlices.push_back(inst->assetIndex < benchInfo.assetDiffuseSlices.size()
                                ? benchInfo.assetDiffuseSlices[inst->assetIndex] : std::vector<std::uint32_t>{});
                            dagAssetLeafTris.push_back(lt);
                            continue;
                        }
                    }
                }
            }
            dagAssetRemap.emplace(inst->assetIndex, UINT32_MAX);
        }
        std::vector<ShadowDagInstanceData> dagInstances;
        dagInstances.reserve(nearby.size());
        for (const auto* inst : nearby) {
            const auto it = dagAssetRemap.find(inst->assetIndex);
            if (it == dagAssetRemap.end() || it->second == UINT32_MAX) continue;
            const auto& M = inst->world;
            ShadowDagInstanceData di{};
            di.assetIndex = it->second;
            di.worldRow0 = {M._11, M._21, M._31, M._41};
            di.worldRow1 = {M._12, M._22, M._32, M._42};
            di.worldRow2 = {M._13, M._23, M._33, M._43};
            di.flags = inst->treePlacement ? kShadowFlagTreeSway : 0u;
            di.maxScale = 0.0f; // derived
            dagInstances.push_back(di);
            totalLod0Tris += dagAssetLeafTris[it->second];
        }
        Require(batcher.UploadDagScene(dagAssets, dagSlices, dagInstances, &scbErr), scbErr);
    } else {
        // Load full .snan assets for unique active-grid meshes and extract LOD0 (refinedGroup == -1) sub-buckets.
        struct AssetMeshRange {
            std::uint32_t firstMesh = 0u;
            std::uint32_t count = 0u;
        };
        std::unordered_map<std::uint32_t, AssetMeshRange> assetMap;
        std::vector<ShadowMeshData> shadowMeshes;

        for (const auto* inst : nearby) {
            if (assetMap.contains(inst->assetIndex)) continue;
            AssetMeshRange range{static_cast<std::uint32_t>(shadowMeshes.size()), 0u};
            if (inst->assetIndex < benchInfo.assetDiskSources.size() &&
                benchInfo.assetDiskSources[inst->assetIndex].Valid()) {
                const auto fileIdx = benchInfo.assetDiskSources[inst->assetIndex].fileIndex;
                if (fileIdx < benchInfo.diskStore->files.size()) {
                    SnanAsset asset;
                    std::string loadErr;
                    if (LoadSnanFile(benchInfo.diskStore->files[fileIdx], asset, &loadErr)) {
                        bool fullyFiltered = false;
                        (void)FilterAlphaBlendFxSubmeshes(asset, &fullyFiltered);
                        if (!fullyFiltered) {
                            const auto& slices = inst->assetIndex < benchInfo.assetDiffuseSlices.size()
                                ? benchInfo.assetDiffuseSlices[inst->assetIndex]
                                : std::vector<std::uint32_t>{};
                            // Bucket LOD0 leaf triangles by material index to preserve opaque / doubleSided / alphaTest flags.
                            const std::size_t matCount = std::max<std::size_t>(asset.materials.size(), 1u);
                            std::vector<ShadowMeshData> perMat(matCount);
                            for (std::size_t mi = 0; mi < matCount; ++mi) {
                                const auto flags = mi < asset.materials.size() ? asset.materials[mi].flags : 0u;
                                perMat[mi].isAlphaTest = (flags & kMaterialFlagAlphaTest) != 0u;
                                perMat[mi].isDoubleSided = (flags & kMaterialFlagDoubleSided) != 0u;
                                perMat[mi].diffuseAtlasSlice = mi < slices.size() ? slices[mi] : 0u;
                                perMat[mi].alphaThreshold = mi < asset.materials.size()
                                    ? std::clamp(asset.materials[mi].alphaThreshold, 0.0f, 1.0f) : 0.5f;
                            }
                            for (const auto& c : asset.clusters) {
                                if (c.refinedGroup != -1) continue; // LOD0 leaf geometry only
                                const std::uint32_t mi = std::min<std::uint32_t>(
                                    UnpackClusterMaterial(c.packedMeta), static_cast<std::uint32_t>(matCount - 1u));
                                if (mi < asset.materials.size() && (asset.materials[mi].flags & kMaterialFlagAlphaBlend) != 0u &&
                                    !perMat[mi].isAlphaTest)
                                    continue;
                                auto& dst = perMat[mi];
                                const std::uint32_t vCount = UnpackClusterVertexCount(c.packedCounts);
                                const std::uint32_t tCount = UnpackClusterTriangleCount(c.packedCounts);
                                if (c.vertexOffset + vCount > asset.vertices.size() ||
                                    c.triangleOffset + tCount > asset.packedTriangles.size())
                                    continue;
                                const auto vBase = static_cast<std::uint32_t>(dst.vertices.size());
                                dst.vertices.reserve(dst.vertices.size() + vCount);
                                for (std::uint32_t vi = 0; vi < vCount; ++vi) {
                                    const auto& sv = asset.vertices[c.vertexOffset + vi];
                                    ShadowVertex outV{};
                                    outV.x = sv.pos[0];
                                    outV.y = sv.pos[1];
                                    outV.z = sv.pos[2];
                                    outV.u = DirectX::PackedVector::XMConvertHalfToFloat(static_cast<std::uint16_t>(sv.uvHalf & 0xFFFFu));
                                    outV.v = DirectX::PackedVector::XMConvertHalfToFloat(static_cast<std::uint16_t>(sv.uvHalf >> 16u));
                                    dst.vertices.push_back(outV);
                                }
                                dst.indices.reserve(dst.indices.size() + tCount * 3u);
                                for (std::uint32_t ti = 0; ti < tCount; ++ti) {
                                    const std::uint32_t packed = asset.packedTriangles[c.triangleOffset + ti];
                                    const std::uint32_t i0 = packed & 255u;
                                    const std::uint32_t i1 = (packed >> 8u) & 255u;
                                    const std::uint32_t i2 = (packed >> 16u) & 255u;
                                    if (i0 < vCount && i1 < vCount && i2 < vCount) {
                                        dst.indices.push_back(vBase + i0);
                                        dst.indices.push_back(vBase + i1);
                                        dst.indices.push_back(vBase + i2);
                                    }
                                }
                            }
                            for (auto& m : perMat) {
                                if (m.indices.empty()) continue;
                                float minX = m.vertices[0].x, maxX = minX;
                                float minY = m.vertices[0].y, maxY = minY;
                                float minZ = m.vertices[0].z, maxZ = minZ;
                                for (const auto& v : m.vertices) {
                                    minX = std::min(minX, v.x); maxX = std::max(maxX, v.x);
                                    minY = std::min(minY, v.y); maxY = std::max(maxY, v.y);
                                    minZ = std::min(minZ, v.z); maxZ = std::max(maxZ, v.z);
                                }
                                const float cx = 0.5f * (minX + maxX), cy = 0.5f * (minY + maxY), cz = 0.5f * (minZ + maxZ);
                                float rad = 0.0f;
                                for (const auto& v : m.vertices)
                                    rad = std::max(rad, std::hypot(v.x - cx, v.y - cy, v.z - cz));
                                m.localSphere = {cx, cy, cz, rad};
                                shadowMeshes.push_back(std::move(m));
                                ++range.count;
                            }
                        }
                    }
                }
            }
            assetMap.emplace(inst->assetIndex, range);
        }

        std::vector<ShadowInstanceData> shadowInstances;
        shadowInstances.reserve(nearby.size() * 2u);
        for (const auto* inst : nearby) {
            const auto it = assetMap.find(inst->assetIndex);
            if (it == assetMap.end() || it->second.count == 0u) continue;
            const auto& M = inst->world;
            const float sx = std::hypot(M._11, M._12, M._13);
            const float sy = std::hypot(M._21, M._22, M._23);
            const float sz = std::hypot(M._31, M._32, M._33);
            const float maxScale = std::max({sx, sy, sz});
            for (std::uint32_t k = 0; k < it->second.count; ++k) {
                const std::uint32_t meshIdx = it->second.firstMesh + k;
                const auto& mesh = shadowMeshes[meshIdx];
                ShadowInstanceData si{};
                si.meshIndex = meshIdx;
                si.worldRow0 = {M._11, M._21, M._31, M._41};
                si.worldRow1 = {M._12, M._22, M._32, M._42};
                si.worldRow2 = {M._13, M._23, M._33, M._43};
                const auto& ls = mesh.localSphere;
                si.worldSphere = {
                    si.worldRow0[0] * ls[0] + si.worldRow0[1] * ls[1] + si.worldRow0[2] * ls[2] + si.worldRow0[3],
                    si.worldRow1[0] * ls[0] + si.worldRow1[1] * ls[1] + si.worldRow1[2] * ls[2] + si.worldRow1[3],
                    si.worldRow2[0] * ls[0] + si.worldRow2[1] * ls[1] + si.worldRow2[2] * ls[2] + si.worldRow2[3],
                    ls[3] * maxScale
                };
                si.flags = (mesh.isAlphaTest ? kShadowFlagAlphaTest : 0u) |
                           (mesh.isDoubleSided ? kShadowFlagDoubleSided : 0u);
                shadowInstances.push_back(si);
                totalLod0Tris += mesh.indices.size() / 3u;
            }
        }
        Require(batcher.UploadScene(shadowMeshes, shadowInstances, &scbErr), scbErr);
    }

    std::printf("SHADOW_GRID file=%s mode=%s nearbyRefs=%zu shadowInst=%u meshes=%u lod0InstTris=%llu "
                "buckets(op/ds/at)=%u/%u/%u chunksCap=%u/%u/%u gpuMiB=%.2f\n",
                file.filename().string().c_str(), batcher.IsDagMode() ? "dag" : "legacy",
                nearby.size(), batcher.InstanceCount(), batcher.MeshCount(),
                static_cast<unsigned long long>(totalLod0Tris),
                batcher.BucketInstanceCount(0), batcher.BucketInstanceCount(1), batcher.BucketInstanceCount(2),
                batcher.BucketChunkCapacity(0), batcher.BucketChunkCapacity(1), batcher.BucketChunkCapacity(2),
                static_cast<double>(batcher.GpuBytes()) / 1048576.0);

    // 2048x2048 2x2 shadow atlas (4 x 1024x1024 cascades) matching Skyrim kSHADOWMAPS D32_FLOAT.
    constexpr UINT kAtlasDim = 2048u;
    constexpr UINT kQuadDim = 1024u;
    D3D11_TEXTURE2D_DESC atd{};
    atd.Width = atd.Height = kAtlasDim;
    atd.MipLevels = atd.ArraySize = atd.SampleDesc.Count = 1u;
    atd.Format = DXGI_FORMAT_R32_TYPELESS;
    atd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    ComPtr<ID3D11Texture2D> atlasTex;
    ComPtr<ID3D11DepthStencilView> atlasDsv;
    Require(SUCCEEDED(dev->CreateTexture2D(&atd, nullptr, &atlasTex)), "Cannot create shadow atlas");
    D3D11_DEPTH_STENCIL_VIEW_DESC adsv{};
    adsv.Format = DXGI_FORMAT_D32_FLOAT;
    adsv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    Require(SUCCEEDED(dev->CreateDepthStencilView(atlasTex.Get(), &adsv, &atlasDsv)), "Cannot create shadow atlas DSV");

    constexpr std::array<float, 4> kCascadeWidths{1024.0f, 3072.0f, 8192.0f, 20480.0f};
    auto makeCascadeDesc = [&](std::uint32_t ci, XMFLOAT3 cam, XMFLOAT3 towardSun, float animTime) {
        // Light travels opposite towardSun.
        const XMVECTOR lightDir = XMVector3Normalize(XMVectorSet(-towardSun.x, -towardSun.y, -towardSun.z, 0.0f));
        const XMVECTOR up = std::abs(towardSun.z) > 0.98f ? XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f)
                                                          : XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
        // Build snapped texel-stabilized orthographic view-projection relative to posAdjust = cam.
        const float width = kCascadeWidths[ci];
        const float texel = width / float(kQuadDim);
        const XMMATRIX lightBasis = XMMatrixLookAtLH(XMVectorScale(lightDir, -32768.0f), XMVectorZero(), up);
        const XMVECTOR camLS = XMVector3TransformCoord(XMLoadFloat3(&cam), lightBasis);
        const float snapX = XMVectorGetX(camLS) - std::floor(XMVectorGetX(camLS) / texel) * texel;
        const float snapY = XMVectorGetY(camLS) - std::floor(XMVectorGetY(camLS) / texel) * texel;
        const XMMATRIX viewRel = XMMatrixMultiply(lightBasis, XMMatrixTranslation(snapX, snapY, 0.0f));
        const XMMATRIX proj = XMMatrixOrthographicLH(width, width, 1.0f, 65536.0f);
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
            return XMFLOAT4{nx / len, ny / len, nz / len, dWorld / len};
        };
        d.clipPlanes[0] = {0.0f, 0.0f, 0.0f, 1.0f}; // clamped pancake near exempt
        d.clipPlanes[1] = makePlane(vpRel._14 - vpRel._13, vpRel._24 - vpRel._23, vpRel._34 - vpRel._33, vpRel._44 - vpRel._43);
        d.clipPlanes[2] = makePlane(vpRel._14 + vpRel._11, vpRel._24 + vpRel._21, vpRel._34 + vpRel._31, vpRel._44 + vpRel._41);
        d.clipPlanes[3] = makePlane(vpRel._14 - vpRel._11, vpRel._24 - vpRel._21, vpRel._34 - vpRel._31, vpRel._44 - vpRel._41);
        d.clipPlanes[4] = makePlane(vpRel._14 - vpRel._12, vpRel._24 - vpRel._22, vpRel._34 - vpRel._32, vpRel._44 - vpRel._42);
        d.clipPlanes[5] = makePlane(vpRel._14 + vpRel._12, vpRel._24 + vpRel._22, vpRel._34 + vpRel._32, vpRel._44 + vpRel._42);
        d.viewport = {float((ci & 1u) * kQuadDim), float((ci >> 1u) * kQuadDim), float(kQuadDim), float(kQuadDim), 0.0f, 1.0f};
        d.scissorRect = {LONG((ci & 1u) * kQuadDim), LONG((ci >> 1u) * kQuadDim),
                         LONG(((ci & 1u) + 1u) * kQuadDim), LONG(((ci >> 1u) + 1u) * kQuadDim)};
        d.shadowDSV = atlasDsv.Get();
        d.errorTexels = opt.shadowErrorTexels;
        d.enableSwRaster = opt.naniteShadowSwRaster;
        d.swMaxClusterExtentPx = opt.swShadowMaxPx;
        d.enableVsmPageCache = opt.naniteVsmPageCache;
        d.treeWind = opt.treeWind > 0.0f ? XMFLOAT4{1.0f, 0.0f, opt.treeWind, animTime} : XMFLOAT4{0.0f, 0.0f, 0.0f, 0.0f};
        d.wpoCameraPos = cam;
        d.hasWpoCameraPos = true;
        d.treeSwayDisableDistance = opt.treeSwayDisableDistance;
        return d;
    };

    auto runCascadeScenario = [&](const char* name, bool panCam, bool rotateSun) {
        batcher.InvalidateVsmCache();
        std::array<std::vector<double>, 4> cTotal, cCull, cDraw;
        std::vector<double> sumTotal, sumCull, sumDraw;
        std::array<ShadowCascadeStats, 4> lastSt{};
        for (UINT i = 0; i < warmup + samples; ++i) {
            const XMFLOAT3 cam = panCam ? XMFLOAT3{baseCam.x + float(i) * 32.0f, baseCam.y, baseCam.z} : baseCam;
            const XMFLOAT3 sun = rotateSun ? rotateSunAzimuth(baseSun, float(i) * 0.006f) : baseSun;
            const float animTime = float(i) * (1.0f / 60.0f);
            ctx->ClearDepthStencilView(atlasDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
            std::array<ShadowCascadeStats, 4> mvSt{};
            ShadowCascadeStats st3{};
            if (opt.multiViewCull) {
                std::array<ShadowCascadeDesc, 4> descs{};
                for (std::uint32_t ci = 0; ci < 4u; ++ci)
                    descs[ci] = makeCascadeDesc(ci, cam, sun, animTime);
                Require(batcher.RenderCascadesMultiView(descs, mvSt),
                        "ShadowCascadeBatcher::RenderCascadesMultiView failed");
            } else {
                for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                    const auto desc = makeCascadeDesc(ci, cam, sun, animTime);
                    // Submit cascades 0..3 back-to-back without inter-cascade GPU stalls; sync once on cascade 3.
                    Require(batcher.RenderCascade(desc, ci == 3u ? &st3 : nullptr), "ShadowCascadeBatcher::RenderCascade failed");
                }
            }
            if (i >= warmup) {
                double frameT = 0.0, frameC = 0.0, frameD = 0.0;
                bool allValid = true;
                for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                    const auto st = opt.multiViewCull ? mvSt[ci] : ((ci == 3u) ? st3 : batcher.ReadbackLatestStats(ci));
                    if (!st.valid) { allValid = false; continue; }
                    cTotal[ci].push_back(st.gpuMs);
                    cCull[ci].push_back(st.cullMs);
                    cDraw[ci].push_back(st.drawMs);
                    frameT += st.gpuMs;
                    frameC += st.cullMs;
                    frameD += st.drawMs;
                    lastSt[ci] = st;
                }
                if (allValid) {
                    sumTotal.push_back(frameT);
                    sumCull.push_back(frameC);
                    sumDraw.push_back(frameD);
                }
            }
        }
        // Single-frame pipeline statistics for exact hardware triangle / shader counts across all 4 cascades.
        const UINT pipeStep = warmup + samples;
        const XMFLOAT3 pipeCam = panCam ? XMFLOAT3{baseCam.x + float(pipeStep) * 32.0f, baseCam.y, baseCam.z} : baseCam;
        const XMFLOAT3 pipeSun = rotateSun ? rotateSunAzimuth(baseSun, float(pipeStep) * 0.006f) : baseSun;
        const float pipeTime = float(pipeStep) * (1.0f / 60.0f);
        ctx->ClearDepthStencilView(atlasDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ctx->Begin(pipeQ.Get());
        if (opt.multiViewCull) {
            std::array<ShadowCascadeDesc, 4> descs{};
            for (std::uint32_t ci = 0; ci < 4u; ++ci)
                descs[ci] = makeCascadeDesc(ci, pipeCam, pipeSun, pipeTime);
            Require(batcher.RenderCascadesMultiView(descs), "ShadowCascadeBatcher MV pipe pass failed");
        } else {
            for (std::uint32_t ci = 0; ci < 4u; ++ci) {
                const auto desc = makeCascadeDesc(ci, pipeCam, pipeSun, pipeTime);
                Require(batcher.RenderCascade(desc, nullptr), "ShadowCascadeBatcher pipe pass failed");
            }
        }
        ctx->End(pipeQ.Get());
        const auto pipe = readPipe();

        std::uint32_t totalDraws = 0, totalVis = 0, totalChunks = 0, totalSwChunks = 0, totalSwTris = 0;
        std::uint32_t totalDirtyPages = 0, totalCachedPages = 0;
        for (std::uint32_t ci = 0; ci < 4u; ++ci) {
            const auto& s = lastSt[ci];
            const std::uint32_t vis = s.visibleOpaqueInstances + s.visibleDoubleSidedInstances + s.visibleAlphaTestInstances;
            const std::uint32_t ch = s.opaqueChunks + s.doubleSidedChunks + s.alphaTestChunks;
            totalDraws += s.indirectDraws;
            totalVis += vis;
            totalChunks += ch;
            totalSwChunks += s.swChunks;
            totalSwTris += s.swTris;
            totalDirtyPages += s.vsmDirtyPages;
            totalCachedPages += s.vsmCachedPages;
            std::printf("SHADOW_CASCADE case=%s c=%u width=%.0f totalMs=%.4f cullMs=%.4f drawMs=%.4f "
                        "draws=%u visInst=%u chunks=%u(op=%u,ds=%u,at=%u,sw=%u) tris=%u(op=%u,ds=%u,at=%u,sw=%u) "
                        "vsm(dirty=%u,cached=%u,hit=%u) ovf=0x%X\n",
                        name, ci, kCascadeWidths[ci], Median(cTotal[ci]), Median(cCull[ci]), Median(cDraw[ci]),
                        s.indirectDraws, vis, ch, s.opaqueChunks, s.doubleSidedChunks, s.alphaTestChunks, s.swChunks,
                        s.opaqueTris + s.doubleSidedTris + s.alphaTestTris + s.swTris,
                        s.opaqueTris, s.doubleSidedTris, s.alphaTestTris, s.swTris,
                        s.vsmDirtyPages, s.vsmCachedPages, s.vsmCacheHit ? 1u : 0u, s.overflowFlags);
        }
        std::printf("SHADOW_BENCH suite=cascades4 case=%s file=%s frames=%u "
                    "totalMs=%.4f cullMs=%.4f drawMs=%.4f draws=%u visInst=%u chunks=%u swChunks=%u swTris=%u "
                    "vsmDirty=%u vsmCached=%u shadowTris=%llu shadowVs=%llu shadowPs=%llu shadowCs=%llu\n",
                    name, file.filename().string().c_str(), samples,
                    Median(sumTotal), Median(sumCull), Median(sumDraw),
                    totalDraws, totalVis, totalChunks, totalSwChunks, totalSwTris,
                    totalDirtyPages, totalCachedPages,
                    static_cast<unsigned long long>(pipe.IAPrimitives),
                    static_cast<unsigned long long>(pipe.VSInvocations),
                    static_cast<unsigned long long>(pipe.PSInvocations),
                    static_cast<unsigned long long>(pipe.CSInvocations));
    };

    runCascadeScenario("scb4_stationary", false, false);
    runCascadeScenario("scb4_pan_32u", true, false);
    runCascadeScenario("scb4_sun_turn", false, true);
    batcher.Shutdown();
}

void Run(D3D11NaniteRenderer& r, ID3D11DeviceContext* ctx, const Options& opt, const fs::path& file, ReplayFrame& f,
         UINT batches, const PhotoCatalog& catalog) {
    auto* dev = r.Device();
    Target depth(dev, f, f.depthFormat), src(dev, f, f.depthFormat, true),
           copy(dev, f, f.depthFormat), post(dev, f, f.depthFormat),
           main(dev, f, DXGI_FORMAT_R16G16B16A16_FLOAT, false, opt.preColor), colorCopy(dev, f, DXGI_FORMAT_R16G16B16A16_FLOAT),
           normals(dev, f, DXGI_FORMAT_R8G8B8A8_UNORM), motion(dev, f, DXGI_FORMAT_R16G16_FLOAT),
           sunMask(dev, f, DXGI_FORMAT_R8G8B8A8_UNORM);
    auto p = f.params;
    p.reuseGrass = opt.reuse;
    // A closed loop of new camera rays AND matching native-depth buffers.
    // Lighting and cell ownership deliberately stay fixed in this experiment.
    std::vector<ExternalRenderParams> poses;
    std::vector<Target> sources;
    for (UINT i = 0; i < opt.motionFrames; ++i) {
        auto sub = ReadReplay(file.parent_path() / file.stem() / (std::to_string(i) + ".snview"));
        const auto& s = sub.params;
        Require(sub.world == f.world && sub.depthFormat == f.depthFormat && sub.cellMask == f.cellMask &&
                s.rtWidth == p.rtWidth && s.rtHeight == p.rtHeight && s.viewport.TopLeftX == p.viewport.TopLeftX &&
                s.viewport.TopLeftY == p.viewport.TopLeftY && s.viewport.Width == p.viewport.Width &&
                s.viewport.Height == p.viewport.Height && s.zNear == p.zNear && s.zFar == p.zFar &&
                s.projY == p.projY && s.ReversedSceneDepth() == p.ReversedSceneDepth(), "Motion frame mismatch");
        poses.push_back(s);
        sources.emplace_back(dev, sub, sub.depthFormat, true);
    }
    ID3D11Texture2D* depthSource = src.tex.Get();
    auto advance = [&](UINT i) {
        if (!opt.motionFrames) return;
        const UINT index = i % opt.motionFrames;
        const auto& s = poses[index];
        p.prevViewProj = p.viewProj;
        p.prevViewProjUnjittered = p.viewProjUnjittered;
        p.prevPosAdjust = p.posAdjust;
        p.viewProj = s.viewProj;
        p.viewProjUnjittered = s.viewProjUnjittered;
        p.view = s.view;
        p.cameraWorldPos = s.cameraWorldPos;
        p.posAdjust = s.posAdjust;
        depthSource = sources[index].tex.Get();
    };
    p.skyrimDSV = depth.dsv.Get();
    p.skyrimDepthSRV = depth.srv.Get();
    p.mainRTV = main.rtv.Get();
    ComPtr<ID3D11Texture2D> nativeColor, nativeNormal;
    auto companion = [&](const char* extension, UINT stride, bool requested, const Target& target,
                         ComPtr<ID3D11Texture2D>& texture) {
        const auto source = fs::path(file).replace_extension(extension);
        if (!opt.output.empty()) {
            const auto output = opt.output / source.filename();
            Require(!fs::exists(source) || !fs::exists(output) || !fs::equivalent(source, output),
                    "Replay output would replace a captured input");
        }
        if (!requested) return;
        const auto bytes = std::size_t(p.rtWidth) * p.rtHeight * stride;
        Require(fs::file_size(source) == bytes, "Captured input has the wrong size");
        std::vector<std::uint8_t> pixels(bytes);
        std::ifstream input(source, std::ios::binary);
        Require(bool(input.read(reinterpret_cast<char*>(pixels.data()), pixels.size())), "Cannot read captured input");
        D3D11_TEXTURE2D_DESC desc{};
        target.tex->GetDesc(&desc);
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.Usage = D3D11_USAGE_IMMUTABLE;
        D3D11_SUBRESOURCE_DATA init{pixels.data(), p.rtWidth * stride, 0};
        Require(SUCCEEDED(dev->CreateTexture2D(&desc, &init, &texture)), "Cannot upload captured input");
    };
    companion(".rgba16f", 8, opt.preColor, main, nativeColor);
    companion(".normal", 4, opt.preNormal, normals, nativeNormal);
    if (opt.preColor)
        std::printf("Native color input: %s, preserveNativeDepthTies=%d\n",
                    fs::path(file).replace_extension(".rgba16f").filename().string().c_str(), opt.preserveNativeDepthTies);
    if (opt.preNormal)
        std::printf("Native packed normals: %s\n", fs::path(file).replace_extension(".normal").filename().string().c_str());
    Require(!opt.preserveNativeDepthTies || (opt.copies && f.depthFormat == DXGI_FORMAT_D24_UNORM_S8_UINT),
            "--preserve-native-depth-ties needs a D24 capture and synchronized depth copies");
    p.mainColorSRV = main.srv.Get();
    p.preserveNativeDepthTies = opt.preserveNativeDepthTies;
    // SNV1/2 predate screen shading. Use the strengths from the corresponding live log.
    p.screenShadow = opt.screenShadow;
    p.screenOcclusion = opt.screenOcclusion;
    p.normalRTV = normals.rtv.Get();
    p.motionRTV = motion.rtv.Get();
    p.sceneDepthHiZ = opt.scene;
    Require(!opt.repair || opt.copies, "--repair requires synchronized depth copies");
    p.repairWaterHorizon = opt.repair;
    const bool reverseFloat = f.depthFormat == DXGI_FORMAT_D32_FLOAT && p.ReversedSceneDepth();
    Require(!opt.repair || f.depthFormat == DXGI_FORMAT_D24_UNORM_S8_UINT || reverseFloat,
            "Water diagnostics require D24 or reverse-Z D32");
    Require(!opt.lodWaterHeight || !reverseFloat, "LOD water overlay diagnostics require D24");
    p.lodWaterHeight = opt.lodWaterHeight;
    if (opt.copies) {
        p.mainCopyRTV = colorCopy.rtv.Get();
        p.mainCopyDSV = copy.dsv.Get();
        p.postZCopyDSV = post.dsv.Get();
    }
    // Condition indices depend on the supplied SPAR. Never treat trailing
    // capture data as a mask for that catalog, even if word counts match.
    p.cellVisibleBitmask = f.cellMask;
    if (p.cellVisibleBitmask.size() > kCellMaskWords) {
        std::printf("[ParentCoverage] Ignoring %zu captured words outside the active-cell grid.\n",
                    p.cellVisibleBitmask.size() - kCellMaskWords);
        p.cellVisibleBitmask = p.cellVisibleBitmask.first(kCellMaskWords);
    }
    p.enableGrass = opt.grass;
    // Translucent effects change color without recording a surface normal.
    // Omit them for strict loaded_spots.py passthrough checks.
    p.enableDistantFx = opt.distantFx;
    if (!opt.distantFx) std::printf("Distant FX disabled for surface measurements\n");
    p.fullGeometry = opt.photo;
    p.finerNeedles = opt.finerNeedles;
    p.errorThresholdPx = opt.errorThresholdPx;
    p.enableBackfaceCone = opt.backfaceCone;
    p.softwareRaster = opt.softwareRaster;
    p.forceSm5Raster = opt.forceSm5;
    p.softwareRasterMasked = opt.swMasked;
    p.unifiedVisBuffer = opt.unifiedVis;
    if (opt.treeWind > 0.f) {
        p.treeWind = {1.f, 0.f, opt.treeWind, p.animationTimeSeconds};
    }
    p.treeSwayDisableDistance = opt.treeSwayDisableDistance;
    p.streamedMaterials = opt.streamedMaterials;
    p.gpuBvhCull = opt.gpuBvh;
    p.gpuBvhMinClusters = opt.gpuBvhMinClusters;
    std::printf("GEOMETRY full=%u thresholdPx=%.3f cone=%u\n", opt.photo, p.errorThresholdPx,
                p.enableBackfaceCone && !opt.photo);
    if (opt.photo) {
        Require(r.FullGeometryBatches() > 0, "Static scene cannot safely render all original clusters");
        std::printf("PHOTO main batches=%u finerNeedles=%d\n", r.FullGeometryBatches(), opt.finerNeedles);
    }
    p.nativeDetail = opt.nativeDetail;
    p.wideDetail = opt.wideDetail;
    p.predictiveStreaming = opt.predictiveStreaming;
    std::printf("DETAIL wide=%d predictive=%d\n", p.wideDetail, p.predictiveStreaming);
    p.distantSunShadows = opt.distantSunShadows;
    p.groundShadows = opt.groundShadows;
    p.naniteShadowLod = opt.naniteShadowLod;
    p.naniteShadowErrorTexels = opt.shadowErrorTexels;
    p.shadowOverlap = opt.shadowOverlap;
    p.staticLights = opt.staticLights;
    p.surfaceMasks = opt.surfaceMasks;
    p.landSurface = opt.landSurface;
    p.terrainShadows = opt.terrain;
    const auto previousUpdates = r.GrassInfo().windowUpdates;
    Require(opt.nativeGrassLimit < f.grassDistance, "Native limit must be below the captured grass distance");
    r.SetDistantGrass(opt.grass, f.grassDistance, opt.nativeGrassLimit, opt.grassFullDistance);
    r.SetGrassBrightness(opt.grassBrightness);
    if (opt.grassThinPixels >= 0) r.SetGrassThinning(opt.grassThinPixels);
    r.InvalidateHiZHistory();
    const auto before = r.StreamingStats();
    auto peakLocal = r.QueryProcessVideoMemoryBytes();
    double poolPeak{}, stallPeak{}, uploadPeak{};
    std::uint32_t queuePeak{}, prefetchPeak{}, requestPeak{};
    const auto observe = [&](UINT index) {
        const auto& s = r.StreamingStats();
        poolPeak = std::max(poolPeak, s.poolUsedMB);
        stallPeak = std::max(stallPeak, s.cpuWaitMsThisFrame);
        uploadPeak = std::max(uploadPeak, s.uploadedMBThisFrame);
        queuePeak = std::max(queuePeak, s.pendingRequests);
        prefetchPeak = std::max(prefetchPeak, s.prefetchedThisFrame);
        requestPeak = std::max(requestPeak, s.prefetchRequests);
        if (index % 30 == 0) peakLocal = std::max(peakLocal, r.QueryProcessVideoMemoryBytes());
    };
    auto prepare = [&](bool synthetic = false) {
        synthetic |= opt.activeForm != 0 || opt.clearNativeDepth; // The input depth already contains the native shape.
        // The captured DSV/color only match the recorded rays. In synthetic
        // directions draw the distant scene alone against the host's sky value.
        if (synthetic) {
            const UINT flags = f.depthFormat == DXGI_FORMAT_D24_UNORM_S8_UINT ?
                D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL : D3D11_CLEAR_DEPTH;
            ctx->ClearDepthStencilView(depth.dsv.Get(), flags, p.ReversedSceneDepth() ? 0.f : 1.f, 0);
        } else ctx->CopyResource(depth.tex.Get(), depthSource);
        if (opt.copies) {
            ctx->CopyResource(copy.tex.Get(), synthetic ? depth.tex.Get() : depthSource);
            // SNV2 captures main depth only. Clear the probe to identify
            // possible writes independent of any earlier native occluder.
            if (opt.probePostZ)
                ctx->ClearDepthStencilView(post.dsv.Get(), reverseFloat ? D3D11_CLEAR_DEPTH :
                    D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, reverseFloat ? 0.f : 1.f, 0);
            else
                ctx->CopyResource(post.tex.Get(), synthetic ? depth.tex.Get() : depthSource);
        }
        constexpr float clear[4]{};
        if (nativeColor && !synthetic) {
            ctx->CopyResource(main.tex.Get(), nativeColor.Get());
            if (opt.copies) ctx->CopyResource(colorCopy.tex.Get(), nativeColor.Get());
        } else {
            ctx->ClearRenderTargetView(main.rtv.Get(), clear);
            if (synthetic && opt.copies) ctx->ClearRenderTargetView(colorCopy.rtv.Get(), clear);
        }
        if (nativeNormal && !synthetic)
            ctx->CopyResource(normals.tex.Get(), nativeNormal.Get());
        else
            ctx->ClearRenderTargetView(normals.rtv.Get(), clear);
        // In the game this happens before the world draw, with last frame's sun map.
        if (opt.groundShadows) {
            constexpr float lit[4]{1.f, 0.f, 0.f, 0.f};
            ctx->ClearRenderTargetView(sunMask.rtv.Get(), lit);
            r.ShadeNativeSun({sunMask.rtv.Get(), depth.srv.Get(), p.viewport, p.viewProj, p.posAdjust, 8145.f});
        }
    };
    PhotoSources textures;
    if (opt.photo && !opt.sources.directory.empty()) {
        const auto shaders = StandaloneShaders(SNAN_SHADER_DIR);
        PhotoSurvey survey;
        survey.Prepare(dev, shaders);
        survey.Clear(ctx, p.rtWidth, p.rtHeight);
        prepare();
        p.photoTextures = &survey.draw;
        Require(r.RenderIntoExternalTargets(p), "Source texture survey failed");
        const auto stats = r.ReadbackLastFrameStats();
        Require(stats.valid && !stats.OverflowFlags(), "Invalid source texture survey");
        auto demand = survey.Read(ctx);
        std::printf("SURVEY requested=%zu\n", std::count_if(demand.begin(), demand.end(), [](auto x) { return x != 0; }));
        // Offline control for mip selection. Keep sampling derivatives
        // identical and make every original subresource available.
        if (opt.sourceAllMips)
            for (auto& n : demand) if (n) n = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        world::VirtualFileSystem vfs;
        const auto profile = world::MountMo2Profile(vfs, opt.sources);
        const auto table = pipeline::LoadProfileSources(opt.cache / "world.ssrc");
        Require(table.world == f.world, "Source profile world mismatch");
        pipeline::CheckMountedSources(table, profile, vfs);
        const auto startSources = std::chrono::steady_clock::now();
        textures.Build(dev, shaders, catalog, demand, vfs, std::uint64_t(opt.sourceMiB) << 20);
        std::printf("SOURCE loaded=%u/%u normals=%u fullChains=%u banks=%zu originalMiB=%.2f readMiB=%.2f "
                    "payloadMiB=%.2f buildSec=%.3f\n",
                    textures.loaded, textures.requested, textures.normals, textures.fullChains,
                    textures.draw.banks.size(), textures.originalBytes/1048576., textures.readBytes/1048576.,
                    textures.payloadBytes/1048576.,
                    std::chrono::duration<double>(std::chrono::steady_clock::now()-startSources).count());
        fs::create_directories(opt.output);
        std::ofstream report(opt.output / "source-textures.tsv", std::ios::binary | std::ios::noreplace);
        report.exceptions(std::ios::badbit | std::ios::failbit);
        for (const auto& line : textures.report) report << line << '\n';
        report.close();
        if (opt.sourceAllMips)
            Require(textures.fullChains == textures.requested,
                    "Full source control incomplete. Inspect source-textures.tsv for atlas fallbacks.");
        p.photoTextures = &textures.draw;
    }
    if (batches) {
        // Clear only once. Each submission depth-tests against the native
        // scene and every preceding batch. Never reuse another batch's Hi-Z.
        Require(p.distantRenderScale == 1.f, "Reference still requires a full-size viewport");
        prepare();
        p.enableHiZ = p.sceneDepthHiZ = p.enableBackfaceCone = false;
        std::vector<UINT> bits((batches + 31) / 32);
        std::uint64_t triangles = 0;
        const bool grass = opt.grass && r.HasGrass();
        for (UINT i = 0; i < batches + UINT(grass); ++i) {
            p.enableGrass = i == batches;
            if (!p.enableGrass) bits[i / 32] = 1u << (i % 32);
            Require(r.SetConditionVisibilityMask(bits), "Cannot select still batch");
            if (!p.enableGrass) bits[i / 32] = 0;
            const auto index = r.NextFrameIndex();
            Require(r.RenderIntoExternalTargets(p), "Still submission failed");
            const auto stats = r.ReadbackLastFrameStats();
            Require(stats.valid && stats.frameIndex == index && !stats.OverflowFlags(),
                    "Missing, stale or overflowed still batch. No output written.");
            if (p.enableGrass) {
                const auto s = r.ReadbackGrassStats();
                Require(s.valid && !s.Overflow(), "Missing or overflowed still grass pass");
            }
            triangles += stats.VisibleTriangles();
        }
        Require(!opt.terrain || r.TerrainShadowReady(), "Terrain shadows incomplete");
        Require(r.DrainDebugMessages().empty(), "D3D11 diagnostics during still");
        fs::create_directories(opt.output);
        const auto prefix = opt.output / file.stem();
        main.Dump(dev, ctx, fs::path(prefix) += ".rgba16f", 8);
        normals.Dump(dev, ctx, fs::path(prefix) += ".normal", 4);
        depth.Dump(dev, ctx, fs::path(prefix) += (f.depthFormat == DXGI_FORMAT_D32_FLOAT ? ".d32" : ".d24"), 4);
        WriteStillPreview(prefix, p.rtWidth, p.rtHeight);
        std::printf("STILL mode=%s batches=%u objectTriangles=%llu grassPass=%d overflow=0\n",
                    opt.still == Options::Still::Finest ? "finest" : "adaptive", batches, triangles, grass);
        return;
    }
    for (UINT i = 0; i < opt.warmup; ++i) {
        advance(i);
        if (opt.treeWind > 0.f) p.treeWind.w = p.animationTimeSeconds + float(i) * (1.f / 60.f);
        prepare();
        Require(r.RenderIntoExternalTargets(p), "Warmup render failed");
        observe(i);
        (void)r.ReadbackLastFrameStats();
        if (!opt.full) r.FlushDiskStreamingForTests();
    }
    if (opt.streamedMaterials && !opt.streamStress) {
        r.FlushMaterialStreamingSync(16u);
        for (UINT i = 0; i < 4u; ++i) {
            prepare();
            Require(r.RenderIntoExternalTargets(p), "Material warm settle failed");
            (void)r.ReadbackLastFrameStats();
            r.FlushMaterialStreamingSync(8u);
        }
    }
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    if (opt.prewarmLimit) {
        // Use the same readiness gate as the plugin. The per-frame timing
        // readback paces this offline harness, never forces disk completion.
        r.ResetPrewarm();
        prepare();
        const auto start = Clock::now();
        UINT attempts{}, valid{}, rejected{}, firstTris{}, blocked{}, oversized{};
        double gpuMs{};
        while (!r.PrewarmReady() && attempts < opt.prewarmLimit) {
            const auto index = r.NextFrameIndex();
            Require(r.PrewarmExternalView(p), "Private main pass rejected");
            ++attempts;
            if (index == r.NextFrameIndex())
                continue;
            const auto t = r.ReadbackLastFrameTimings();
            const auto frame = r.ReadbackLastFrameStats();
            Require(frame.valid && frame.frameIndex == index && !frame.OverflowFlags(), "Invalid private frame or overflow");
            if (!valid && !rejected) firstTris = frame.VisibleTriangles();
            if (t.valid) { ++valid; gpuMs += t.totalMs; }
            else ++rejected;
            const auto& s = r.StreamingStats();
            Require(!s.diskReadErrors && s.feedbackDropped == before.feedbackDropped, "Failed prewarm stream");
            blocked += s.poolBlockedThisFrame;
            oversized += s.tooLargeThisFrame != 0;
            observe(attempts - 1);
        }
        const double duration = elapsed(start);
        const auto& s = r.StreamingStats();
        std::printf("PREWARM file=%s ready=%d limit=%u attempts=%u frames=%u valid=%u rejected=%u elapsedMs=%.3f gpuSumMs=%.3f "
                    "firstTris=%u poolBlocked=%u oversized=%u pending=%u inFlight=%u reads=%llu uploaded=%llu evicted=%llu\n",
                    file.filename().string().c_str(), r.PrewarmReady(), opt.prewarmLimit, attempts, valid + rejected, valid,
                    rejected, duration, gpuMs, firstTris, blocked, oversized, s.pendingRequests, s.diskReadsInFlight,
                    s.diskReadsTotal - before.diskReadsTotal, s.totalStreamedIn - before.totalStreamedIn,
                    s.totalEvicted - before.totalEvicted);
        Require(r.PrewarmReady(), "Prewarm limit reached, native LOD retained. No replacement image written.");
        r.ResetPrewarm();
    }
    PrewarmProgress destination;
    ComPtr<ID3D11Texture2D> firstDepth;
    if (opt.turnFrames) {
        // Prime the start pose until the feedback ring itself is quiet, not
        // merely until a frame happens to have an empty CPU request queue.
        // No private prewarm, explicit disk flush, rendered image or timing
        // claim about native Skyrim along these synthetic intermediate rays.
        PrewarmProgress start;
        start.Begin(r.NextFrameIndex());
        p.sceneDepthHiZ = p.preserveNativeDepthTies = p.repairWaterHorizon = false;
        UINT primed{}, steps{}, blocked{}, budget{}, valid{};
        double gpuSum{}, gpuMax{};
        GeometryStreamingStats baseline;
        while (!start.Ready() || steps + 1 < opt.turnFrames) {
            const bool warming = !start.Ready();
            if (warming) Require(++primed <= 600, "Turn start did not settle in 600 frames");
            else ++steps;
            const auto index = r.NextFrameIndex();
            StartTurnFrame(p, f.params, -opt.turnDegrees * (float(opt.turnFrames - steps) / float(opt.turnFrames)),
                           warming && primed == 1);
            prepare(true);
            Require(r.RenderIntoExternalTargets(p), "Turn submission failed");
            const auto frame = r.ReadbackLastFrameStats();
            const auto& s = r.StreamingStats();
            if (!frame.valid || frame.frameIndex != index || frame.OverflowFlags() ||
                !s.diskBacked || s.diskReadErrors || s.feedbackDropped != before.feedbackDropped) {
                std::fprintf(stderr, "TURN_INVALID frame=%llu read=%llu valid=%d warming=%d step=%u "
                             "overflow=0x%x tris=%u disk=%d errors=%llu dropped=%u\n",
                             index, frame.frameIndex, frame.valid, warming, steps, frame.OverflowFlags(),
                             frame.VisibleTriangles(), s.diskBacked, s.diskReadErrors, s.feedbackDropped);
                throw std::runtime_error("Invalid turn frame, overflow or disk feedback failure");
            }
            if (opt.grass && r.HasGrass() && opt.collectGrassStats) {
                const auto g = r.ReadbackGrassStats();
                Require(g.valid && !g.Overflow(), "Invalid grass during turn");
            }
            observe(primed + steps - 1);
            if (warming) {
                start.Observe(index, s, frame);
                if (start.Ready()) baseline = s;
            } else {
                const auto tm = r.ReadbackLastFrameTimings();
                if (tm.valid && tm.frameIndex == index) {
                    ++valid;
                    gpuSum += tm.totalMs;
                    gpuMax = std::max(gpuMax, tm.totalMs);
                }
                blocked += s.poolBlockedThisFrame;
                budget += s.budgetBlockedThisFrame;
            }
        }
        const auto& s = r.StreamingStats();
        std::printf("TURN degrees=%.3f frames=%u primed=%u syntheticSteps=%u valid=%u gpuSumMs=%.4f gpuWorstMs=%.4f "
                    "poolBlocked=%u budgetBlocked=%u startPoolMiB=%.3f endPoolMiB=%.3f streamed=%llu evicted=%llu "
                    "diskMiB=%.3f prefetched=%llu hits=%llu discards=%llu\n",
                    opt.turnDegrees, opt.turnFrames, primed, steps, valid, gpuSum, gpuMax, blocked, budget,
                    baseline.poolUsedMB, s.poolUsedMB, s.totalStreamedIn - baseline.totalStreamedIn,
                    s.totalEvicted - baseline.totalEvicted, s.diskReadMBTotal - baseline.diskReadMBTotal,
                    s.totalPrefetched - baseline.totalPrefetched, s.totalPrefetchHits - baseline.totalPrefetchHits,
                    s.prefetchDiscards - baseline.prefetchDiscards);
        // The last angular step is the first measured arrival. Reject
        // synthetic depth history when switching back to native inputs.
        p.sceneDepthHiZ = opt.scene;
        p.preserveNativeDepthTies = opt.preserveNativeDepthTies;
        p.repairWaterHorizon = opt.repair;
        r.InvalidateHiZHistory();
        destination.Begin(r.NextFrameIndex());
    }
    const auto arrivalBaseline = opt.turnFrames ? r.StreamingStats() : before;
    const auto arrivalStart = Clock::now();
    double firstMs{}, lastBusyMs{};
    std::vector<double> total, cull, draw, hiz, land, grass, submit, composite, geometry;
    UINT firstTriangles{}, minTriangles{}, lastBusy{}, busyFrames{}, pendingFrames{}, inflightPeak{};
    UINT poolBlocked{}, budgetBlocked{}, oversized{};
    double worstStreamCpu{};
    UINT disjointFrames = 0;
    const auto fullBefore = r.ReuseCounts().second;
    for (UINT i = 0; i < opt.frames; ++i) {
        const auto index = r.NextFrameIndex();
        advance(opt.warmup + i);
        if (opt.treeWind > 0.f) p.treeWind.w = p.animationTimeSeconds + float(opt.warmup + i) * (1.f / 60.f);
        if (opt.turnFrames) StartTurnFrame(p, f.params, 0.f);
        prepare();
        const auto now = std::chrono::steady_clock::now();
        Require(r.RenderIntoExternalTargets(p), "Cannot render captured view");
        Require(!opt.preserveNativeDepthTies || r.NativeDepthTiesActive(),
                "Native D24 guard did not run on the measured frame");
        submit.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - now).count());
        const auto tm = r.ReadbackLastFrameTimings();
        Require(!tm.valid || tm.frameIndex == index, "Timing belongs to a different submission");
        observe(i + opt.warmup);
        if (std::binary_search(opt.captureAt.begin(), opt.captureAt.end(), i)) {
            const auto path = opt.output / file.stem();
            fs::create_directories(path);
            const auto prefix = path / std::to_string(i);
            main.Dump(dev, ctx, fs::path(prefix) += ".rgba16f", 8);
            normals.Dump(dev, ctx, fs::path(prefix) += ".normal", 4);
            depth.Dump(dev, ctx, fs::path(prefix) += (f.depthFormat == DXGI_FORMAT_D32_FLOAT ? ".d32" : ".d24"), 4);
        }
        if (opt.streamStress) {
            // Include the arrival frame. Read back the counters even when a GPU
            // timestamp is disjoint. Never call FlushDiskStreamingForTests here.
            const auto frame = r.ReadbackLastFrameStats();
            Require(frame.valid && frame.frameIndex == index && !frame.OverflowFlags(), "Invalid streaming stress frame or overflow");
            const auto& s = r.StreamingStats();
            if (opt.turnFrames) {
                destination.Observe(index, s, frame);
                if (!i && opt.frames > 1) firstDepth = depth.Stage(dev, ctx);
            }
            if (!i) firstTriangles = minTriangles = frame.VisibleTriangles();
            minTriangles = std::min(minTriangles, frame.VisibleTriangles());
            worstStreamCpu = std::max(worstStreamCpu, s.cpuMsThisFrame);
            inflightPeak = std::max(inflightPeak, s.diskReadsInFlight);
            pendingFrames += s.pendingRequests != 0;
            poolBlocked += s.poolBlockedThisFrame;
            budgetBlocked += s.budgetBlockedThisFrame;
            oversized += s.tooLargeThisFrame != 0;
            // Completed read-ahead can sit unused in the CPU cache for 120
            // frames. It does not imply any current demand for those pages.
            if (s.pendingRequests || s.diskReadsInFlight || s.diskReadsThisFrame || s.evictedThisFrame ||
                s.streamedInThisFrame || s.diskDeferredThisFrame || s.tooLargeThisFrame) {
                lastBusy = i + 1;
                lastBusyMs = elapsed(arrivalStart);
                ++busyFrames;
            }
            if (!i) firstMs = elapsed(arrivalStart);
        }
        if (tm.disjoint) ++disjointFrames;
        if (!tm.valid) continue;
        total.push_back(tm.totalMs);
        composite.push_back(tm.compositeMs);
        geometry.push_back(tm.totalMs - tm.compositeMs);
        cull.push_back(tm.phase1CullMs + tm.phase2CullMs);
        draw.push_back(tm.phase1DrawMs + tm.phase2DrawMs);
        hiz.push_back(tm.hizBuild1Ms + tm.hizBuild2Ms);
        land.push_back(tm.landMs);
        grass.push_back(tm.grassMs);
    }
    Require(!total.empty(), "No valid GPU samples");
    if (opt.reuse)
        std::printf("REUSE file=%s measuredFull=%llu edges=%s\n", file.filename().string().c_str(),
                    static_cast<unsigned long long>(r.ReuseCounts().second - fullBefore), r.ReuseEdges().c_str());
    const auto st = r.ReadbackLastFrameStats();
    const auto g = r.HasGrass() ? r.ReadbackGrassStats() : GrassFrameStats{};
    const auto& checked = r.RejectedMainFrame() ? *r.RejectedMainFrame() : st;
    if (!checked.valid || checked.OverflowFlags() || g.Overflow() || r.StreamingStats().diskReadErrors) {
        std::fprintf(stderr, "Rejected frame %llu: valid=%d overflow=0x%X triangles=%u grassOverflow=0x%X readErrors=%llu\n",
                     static_cast<unsigned long long>(checked.frameIndex), checked.valid, checked.OverflowFlags(),
                     checked.VisibleTriangles(), g.Overflow(), static_cast<unsigned long long>(r.StreamingStats().diskReadErrors));
        throw std::runtime_error("Invalid results or overflow");
    }
    std::printf("VIEW file=%s size=%ux%u n=%zu total=%.4f cull=%.4f draw=%.4f hiz=%.4f grass=%.4f cpu=%.4f "
                "tris=%u visible=%u grassSeen=%u grassCulled=%u grassChunks=%u grassActive=%u draws=%u geometry=%.4f composite=%.4f grassStats=%d "
                "gpuRejected=%zu gpuDisjoint=%u\n",
                file.filename().string().c_str(), p.rtWidth, p.rtHeight, total.size(), Median(total), Median(cull),
                Median(draw), Median(hiz), Median(grass), Median(submit), st.VisibleTriangles(), st.VisibleInstances(),
                g.Visible(), g.HiZCulled(), g.Chunks(), g.ActiveCellCulled(), r.IndirectDrawCallsLastFrame(),
                Median(geometry), Median(composite), g.valid, opt.frames - total.size(), disjointFrames);
    const std::vector<double> rawTotal = total;
    std::sort(total.begin(), total.end());
    const auto rank = [&](std::size_t percent) { return total[(percent * total.size() - 1) / 100]; };
    std::printf("TIMINGS file=%s p95=%.4f p99=%.4f max=%.4f under1=%zu screenShadow=%.3f screenOcclusion=%.3f\n",
                file.filename().string().c_str(), rank(95), rank(99), total.back(),
                static_cast<std::size_t>(std::lower_bound(total.begin(), total.end(), 1.) - total.begin()),
                p.screenShadow, p.screenOcclusion);
    if (opt.printFrameTimes) {
        std::printf("FRAME_TIMES file=%s n=%zu samples=", file.filename().string().c_str(), rawTotal.size());
        for (std::size_t fi = 0; fi < rawTotal.size(); ++fi) {
            std::printf("%s%.4f", fi ? "," : "", rawTotal[fi]);
        }
        std::printf("\n");
    }
    if (r.UsingCompressedVramPool()) {
        r.FlushDecodedCacheStatsForTests();
    }
    const auto& stream = r.StreamingStats();
    const auto memUse = r.MeasureVideoMemory();
    const auto vramBudget = r.QueryVideoMemory();
    peakLocal = std::max(peakLocal, r.QueryProcessVideoMemoryBytes());
    std::printf("STREAM file=%s disk=%d poolMiB=%.2f peakPoolMiB=%.3f pinnedMiB=%.3f peakLocalMiB=%.2f "
                "streamed=%llu evicted=%llu pending=%u peakPending=%u reads=%llu readErrors=%llu "
                "dropped=%u maxMapWaitMs=%.4f maxUploadMiB=%.4f overflow=%u\n",
                file.filename().string().c_str(), stream.diskBacked, stream.poolBudgetMB, poolPeak, stream.pinnedMB,
                peakLocal / 1048576., stream.totalStreamedIn - before.totalStreamedIn,
                stream.totalEvicted - before.totalEvicted, stream.pendingRequests, queuePeak,
                stream.diskReadsTotal - before.diskReadsTotal, stream.diskReadErrors,
                stream.feedbackDropped - before.feedbackDropped, stallPeak, uploadPeak, st.OverflowFlags());
    std::printf("VRAM_USE file=%s geomMiB=%.2f sceneMiB=%.2f workMiB=%.2f targetsMiB=%.2f totalMiB=%.2f dxgiUsageMiB=%.2f dxgiBudgetMiB=%.2f\n",
                file.filename().string().c_str(),
                memUse.geometry / 1048576., memUse.scene / 1048576., memUse.work / 1048576.,
                memUse.targets / 1048576., memUse.Total() / 1048576.,
                vramBudget.usage / 1048576., vramBudget.budget / 1048576.);
    std::printf("PARITY file=%s sw=%d swMasked=%d nvapi=%d unified=%d streamMat=%d bvh=%d bvhMin=%u compactPool=%d bitstream=%d compressedVram=%d\n",
                file.filename().string().c_str(), opt.softwareRaster, r.UsingMaskedSoftwareRaster(),
                r.UsingNvapiRaster(), r.UsingUnifiedVisBuffer(), r.UsingStreamedMaterials(),
                r.RanGpuBvhLastFrame(), r.GpuBvhMinClusters(), r.UsingCompactStreamingPool(), r.UsingBitstreamCompression(),
                r.UsingCompressedVramPool());
    if (opt.compressedVramPool && !r.UsingCompressedVramPool()) {
        const std::string& reason = r.CompressedVramPoolFallbackReason();
        std::printf("[CompressedVramPool] requested=1 active=0 fallback=uncompressed (reason=%s)\n",
                    !reason.empty() ? reason.c_str() : "inactive");
    }
    if (stream.compressedVramPool) {
        const std::uint64_t totalLookups = stream.decodedCacheHits + stream.decodedCacheMisses;
        const double hitRate = totalLookups ? (100.0 * double(stream.decodedCacheHits) / double(totalLookups)) : 0.0;
        std::printf("COMPRESSED_VRAM file=%s active=1 pinnedVramMiB=%.3f poolVramMiB=%.3f decodedCacheMiB=%.3f "
                    "slots=%u/%u hits=%llu misses=%llu hitRate=%.2f%% evictions=%llu overflows=%llu "
                    "decodeGpuMsLast=%.4f decodeGpuMsPeak=%.4f dxgiUsageMiB=%.2f measuredGeomMiB=%.2f measuredTotalMiB=%.2f\n",
                    file.filename().string().c_str(),
                    stream.compressedPinnedVramMB, stream.compressedPoolVramMB, stream.decodedCacheVramMB,
                    stream.decodedCacheSlotsUsed, stream.decodedCacheSlotsTotal,
                    static_cast<unsigned long long>(stream.decodedCacheHits),
                    static_cast<unsigned long long>(stream.decodedCacheMisses),
                    hitRate,
                    static_cast<unsigned long long>(stream.decodedCacheEvictions),
                    static_cast<unsigned long long>(stream.decodedCacheOverflows),
                    stream.decodedCacheDecodeGpuMsLastFrame, stream.decodedCacheDecodeGpuMsPeak,
                    vramBudget.usage / 1048576., memUse.geometry / 1048576., memUse.Total() / 1048576.);
    }
    if (opt.bitstreamCompression && !r.UsingBitstreamCompression()) {
        const std::string& reason = r.BitstreamFallbackReason();
        std::printf("[BitstreamCompression] requested=1 active=0 fallback=uncompressed (reason=%s)\n",
                    !reason.empty() ? reason.c_str() : (opt.full ? "static-upload" : "inactive"));
    }
    if (stream.bitstreamCompression) {
        const double pcieRatio = stream.bitstreamCompressedUploadBytes
            ? double(stream.bitstreamUncompressedUploadBytes) / double(stream.bitstreamCompressedUploadBytes) : 0.0;
        const std::uint64_t viewCompBytes = stream.bitstreamCompressedUploadBytes >= before.bitstreamCompressedUploadBytes
            ? (stream.bitstreamCompressedUploadBytes - before.bitstreamCompressedUploadBytes) : 0ull;
        const std::uint64_t viewRawBytes = stream.bitstreamUncompressedUploadBytes >= before.bitstreamUncompressedUploadBytes
            ? (stream.bitstreamUncompressedUploadBytes - before.bitstreamUncompressedUploadBytes) : 0ull;
        const double viewRatio = viewCompBytes ? double(viewRawBytes) / double(viewCompBytes) : 0.0;
        const std::uint64_t viewClusters = stream.bitstreamTranscodedClusters >= before.bitstreamTranscodedClusters
            ? (stream.bitstreamTranscodedClusters - before.bitstreamTranscodedClusters) : 0ull;
        const double viewGpuMs = stream.bitstreamTranscodeGpuMsTotal >= before.bitstreamTranscodeGpuMsTotal
            ? (stream.bitstreamTranscodeGpuMsTotal - before.bitstreamTranscodeGpuMsTotal) : 0.0;
        std::printf("BITSTREAM file=%s active=1 compUploadMiB=%.3f rawUploadMiB=%.3f pcieRatio=%.3f "
                    "clusters=%llu tris=%llu fallback=%llu encodeErrors=%llu transcodeGpuMsTotal=%.4f "
                    "transcodeGpuMsLast=%.4f transcodeGpuMsPeak=%.4f transcodeDropped=%llu "
                    "viewCompMiB=%.3f viewRawMiB=%.3f viewRatio=%.3f viewClusters=%llu viewGpuMs=%.4f\n",
                    file.filename().string().c_str(),
                    stream.bitstreamCompressedUploadBytes / 1048576.,
                    stream.bitstreamUncompressedUploadBytes / 1048576.,
                    pcieRatio,
                    static_cast<unsigned long long>(stream.bitstreamTranscodedClusters),
                    static_cast<unsigned long long>(stream.bitstreamTranscodedTriangles),
                    static_cast<unsigned long long>(stream.bitstreamFallbackClusters),
                    static_cast<unsigned long long>(stream.bitstreamEncodeErrors),
                    stream.bitstreamTranscodeGpuMsTotal,
                    stream.bitstreamTranscodeGpuMsLastFrame,
                    stream.bitstreamTranscodeGpuMsPeak,
                    static_cast<unsigned long long>(stream.bitstreamTranscodeDroppedSamples),
                    viewCompBytes / 1048576.,
                    viewRawBytes / 1048576.,
                    viewRatio,
                    static_cast<unsigned long long>(viewClusters),
                    viewGpuMs);
    }
    if (r.RanGpuBvhLastFrame()) {
        const auto bs = r.ReadbackBvhCullStats();
        std::printf("BVH file=%s roots=%u nodes=%u prunedErr=%u prunedFrust=%u leaves=%u cands=%u\n",
                    file.filename().string().c_str(), bs.rootsEmitted, bs.nodesVisited, bs.nodesPrunedError,
                    bs.nodesPrunedFrustum, bs.leavesVisited, bs.candidatesEmitted);
    }
    if (r.UsingUnifiedVisBuffer()) {
        const auto us = r.ReadbackUnifiedVisStats();
        std::printf("UNIFIED_VIS file=%s tiles=%u/%u bins=[%u,%u,%u,%u] opaquePx=%u swPx=%u hwPx=%u\n",
                    file.filename().string().c_str(), us.nonEmptyTiles, us.totalTiles,
                    us.binTiles[0], us.binTiles[1], us.binTiles[2], us.binTiles[3],
                    us.opaquePixels, us.swPixels, us.hwPixels);
    }
    if (opt.streamedMaterials) {
        const auto ms = r.MaterialStreamingStats();
        std::printf("STREAM_MAT file=%s active=%d resident=%u(d=%u,n=%u) banks=%u bankMiB=%.2f/%.2f readMiB=%.2f "
                    "pending=%u errors=%llu streamed=%llu demoted=%llu evicted=%llu denied=%u\n",
                    file.filename().string().c_str(), r.UsingStreamedMaterials(), ms.residentKeys,
                    ms.residentDiffuseKeys, ms.residentNormalKeys, ms.activeBanks,
                    ms.bankAllocatedBytes / 1048576., ms.poolBudgetBytes / 1048576.,
                    ms.readBytesTotal / 1048576., ms.pendingReads,
                    static_cast<unsigned long long>(ms.readErrorsTotal),
                    static_cast<unsigned long long>(ms.streamedInTotal),
                    static_cast<unsigned long long>(ms.demotedMip0Total),
                    static_cast<unsigned long long>(ms.evictedTotal), ms.deniedKeys);
    }
    if (stream.compactPool) {
        const double ratio = stream.compactExactBytes ? double(stream.compactSlottedBytes) / double(stream.compactExactBytes) : 0.0;
        std::printf("COMPACT_POOL file=%s vPages=%u/%u tPages=%u/%u exactMiB=%.3f slottedMiB=%.3f ratio=%.3f\n",
                    file.filename().string().c_str(), stream.compactVertexPagesUsed, stream.compactVertexPagesTotal,
                    stream.compactTrianglePagesUsed, stream.compactTrianglePagesTotal,
                    stream.compactExactBytes / 1048576., stream.compactSlottedBytes / 1048576., ratio);
    }
    if (opt.predictiveStreaming || opt.turnFrames)
        std::printf("PREFETCH file=%s enabled=%d totalPrefetched=%llu totalPrefetchHits=%llu prefetchDiscards=%llu "
                    "peakPrefetched=%u peakRequests=%u prefetchedThisFrame=%u prefetchRequests=%u\n",
                    file.filename().string().c_str(), opt.predictiveStreaming,
                    stream.totalPrefetched - before.totalPrefetched, stream.totalPrefetchHits - before.totalPrefetchHits,
                    stream.prefetchDiscards - before.prefetchDiscards, prefetchPeak, requestPeak,
                    stream.prefetchedThisFrame, stream.prefetchRequests);
    if (opt.streamStress) {
        Require(stream.diskBacked && stream.feedbackDropped == before.feedbackDropped,
                "Stress replay requires disk-backed pages and no feedback drops");
        auto sorted = total;
        std::ranges::sort(sorted);
        std::printf("ARRIVAL file=%s frames=%u valid=%zu pendingFrames=%u busyFrames=%u quietTail=%u peakInFlight=%u "
                    "endInFlight=%u endReady=%u firstTris=%u minTris=%u lastTris=%u maxStreamCpuMs=%.4f "
                    "gpuP99Ms=%.4f gpuWorstMs=%.4f poolBlocked=%u budgetBlocked=%u oversized=%u "
                    "firstMs=%.3f lastBusyMs=%.3f elapsedMs=%.3f diskMiB=%.3f workerMs=%.3f\n",
                    file.filename().string().c_str(), opt.frames, total.size(), pendingFrames, busyFrames,
                    opt.frames - lastBusy, inflightPeak, stream.diskReadsInFlight, stream.diskPayloadsReady,
                    firstTriangles, minTriangles, st.VisibleTriangles(), worstStreamCpu,
                    sorted[sorted.size() - sorted.size() / 100 - 1], sorted.back(), poolBlocked, budgetBlocked, oversized,
                    firstMs, lastBusyMs, elapsed(arrivalStart), stream.diskReadMBTotal - arrivalBaseline.diskReadMBTotal,
                    stream.diskReadMsTotal - arrivalBaseline.diskReadMsTotal);
        if (firstDepth) {
            const auto lastDepth = depth.Stage(dev, ctx);
            CompareTurnDepth(ctx, f, firstDepth.Get(), lastDepth.Get(), destination.Ready());
        }
    }

    if (opt.grass && r.HasGrass() && r.GrassInfo().windowUpdates != previousUpdates) {
        const auto& info = r.GrassInfo();
        std::printf("WINDOW file=%s updates=%u cells=%u instances=%u capacity=%u uploadMiB=%.5f rebuildMs=%.4f "
                    "boxes=%u descriptorKiB=%.3f cardOrder=%s\n",
                    file.filename().string().c_str(), info.windowUpdates - previousUpdates, info.windowCells,
                    info.windowInstances, info.windowCapacity, info.windowMB, info.lastWindowUpdateMs,
                    info.windowUploadCalls, info.windowDescriptorBytes / 1024.0, info.CardOrderName());
    }
    // The statistics query is intentionally outside the measured samples.
    if (opt.staticLights || opt.surfaceMasks || opt.compactWorkBuffers || opt.shadowOverlap)
        std::printf("SURFACE lamps=%d masks=%d overlapRequested=%d indexMiB=%.2f\n",
                    r.StaticLightsActive(), r.SurfaceMasksActive(), opt.shadowOverlap,
                    r.Summary().visibleTriangleBytes / 1048576.);
    if (opt.distantSunShadows) {
        const UINT chunks = r.ReadbackDistantSunChunks();
        std::printf("Sun ready=%d refreshes=%llu chunks=%u\n", r.DistantSunReady(),
                    static_cast<unsigned long long>(r.DistantSunRefreshes()), chunks);
        Require(!r.DistantSunFailed() && chunks != UINT_MAX, "Distant sun allocation or caster overflow");
    }
    if (opt.landSurface) std::printf("LAND medianMs=%.4f\n", Median(land));
    if (opt.terrain) std::printf("Terrain ready=%d\n", r.TerrainShadowReady());
    // Stress output must be the last measured image, with no additional
    // render that might service deferred requests between stops.
    if (!opt.streamStress && !opt.motionFrames) {
        ComPtr<ID3D11Query> query;
        const D3D11_QUERY_DESC q{D3D11_QUERY_PIPELINE_STATISTICS, 0};
        Require(SUCCEEDED(dev->CreateQuery(&q, &query)), "Cannot create pipeline statistics query");
        prepare();
        ctx->Begin(query.Get());
        Require(r.RenderIntoExternalTargets(p), "Statistics frame failed");
        ctx->End(query.Get());
        Require(!opt.preserveNativeDepthTies || r.NativeDepthTiesActive(),
                "Native D24 guard did not run on the output frame");
        D3D11_QUERY_DATA_PIPELINE_STATISTICS stats{};
        HRESULT hr;
        while ((hr = ctx->GetData(query.Get(), &stats, sizeof(stats), 0)) == S_FALSE) std::this_thread::yield();
        Require(SUCCEEDED(hr), "Pipeline statistics unavailable");
        std::printf("PIPE primitives=%llu vs=%llu ps=%llu cs=%llu\n", stats.IAPrimitives, stats.VSInvocations,
                    stats.PSInvocations, stats.CSInvocations);
    }
    if (!opt.output.empty()) {
        fs::create_directories(opt.output);
        const auto prefix = opt.output / file.stem();
        main.Dump(dev, ctx, fs::path(prefix) += ".rgba16f", 8);
        normals.Dump(dev, ctx, fs::path(prefix) += ".normal", 4);
        if (opt.groundShadows) sunMask.Dump(dev, ctx, fs::path(prefix) += ".sunmask", 4);
        depth.Dump(dev, ctx, fs::path(prefix) += (f.depthFormat == DXGI_FORMAT_D32_FLOAT ? ".d32" : ".d24"), 4);
        if (opt.photo || opt.dumpPng) WriteStillPreview(prefix, p.rtWidth, p.rtHeight);
        if (opt.probePostZ)
            post.Dump(dev, ctx, fs::path(prefix) += (reverseFloat ? ".post.d32" : ".post.d24"), 4);
        // CS uses the synchronized depth directly. The legacy D24 RGB
        // repair does not run after a reverse-Z composite.
        if (opt.repair && !reverseFloat) {
            Require(r.CaptureBeforeFog(main.rtv.Get()), "Pre-fog snapshot failed");
            const float blue[4]{0, 0, 1, 0.5f};
            ctx->ClearRenderTargetView(main.rtv.Get(), blue);
            Require(r.RepairWaterHorizon(main.rtv.Get(), depth.dsv.Get(), p.viewport, post.srv.Get()), "Repair submission failed");
            main.Dump(dev, ctx, fs::path(prefix) += ".repair", 8);
        }
    }
    auto messages = r.DrainDebugMessages();
    for (const auto& msg : messages) std::fprintf(stderr, "%s\n", msg.c_str());
    Require(messages.empty(), "D3D11 debug messages present");
}
} // namespace

int wmain(int argc, wchar_t** argv) try {
    if (argc >= 2 && std::wstring_view(argv[1]) == L"--preview-hdr") {
        Require(argc == 5 && fs::path(argv[4]).extension() == L".png",
                "Usage: --preview-hdr view.snview input.rgba16f new.png");
        const auto view = ReadReplay(argv[2]);
        WriteHdrPreview(argv[3], argv[4], view.params.rtWidth, view.params.rtHeight, true);
        return 0;
    }
    const auto opt = Parse(argc, argv);
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    UINT flags = 0;
    if (opt.warp) {
        Require(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags, nullptr, 0,
                                            D3D11_SDK_VERSION, &dev, nullptr, &ctx)), "Cannot create D3D11 WARP device");
        std::puts("WARP software renderer: timings are not hardware benchmarks.");
    } else {
        Require(SUCCEEDED(CreateStandaloneDevice(flags, &dev, &ctx)), "Cannot create hardware D3D11 device");
    }
    ComPtr<IDXGIDevice> dxgi;
    ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC desc{};
    Require(SUCCEEDED(dev.As(&dxgi)) && SUCCEEDED(dxgi->GetAdapter(&adapter)) && SUCCEEDED(adapter->GetDesc(&desc)),
            "Cannot identify replay adapter");
    std::printf("ADAPTER name=\"%ls\" vendor=%04X device=%04X dedicatedMiB=%.1f feature=%X debug=0 stress=%d\n",
                desc.Description, desc.VendorId, desc.DeviceId, desc.DedicatedVideoMemory / 1048576.,
                dev->GetFeatureLevel(), opt.streamStress);
    D3D11NaniteRenderer r;
    PhotoCatalog catalog;
    ShadowBenchSceneInfo benchInfo;
    UINT world{}, batches{};
    for (const auto& file : opt.views) {
        auto f = ReadReplay(file);
        if (!world) {
            world = f.world;
            RendererConfig cfg;
            cfg.width = f.params.rtWidth;
            cfg.height = f.params.rtHeight;
            cfg.geometryPoolMB = opt.full ? 0u : opt.poolMB;
            cfg.streamBudgetMBPerFrame = opt.streamMB;
            cfg.indexedGrass = !opt.chunkGrass;
            cfg.collectGrassStats = opt.collectGrassStats;
            cfg.compactWorkBuffers = opt.compactWorkBuffers;
            if (opt.doubleTriangleCapacity) cfg.visibleTriangleCapacity *= 2u;
            cfg.indexedObjects = !opt.unindexed;
            cfg.rebuildFinalHiZ = opt.rebuildHiZ;
            cfg.reuseGrass = opt.reuse;
            cfg.gpuBvhCull = opt.gpuBvh;
            cfg.gpuBvhMinClusters = opt.gpuBvhMinClusters;
            cfg.compactStreamingPool = opt.compactPool;
            cfg.naniteBitstreamCompression = opt.bitstreamCompression;
            cfg.compressedVramPool = opt.compressedVramPool;
            cfg.decodedCacheMB = opt.decodedCacheMB;
            cfg.unifiedVisBuffer = opt.unifiedVis;
            cfg.streamedMaterials = opt.streamedMaterials;
            cfg.materialStreamPoolMB = opt.matPoolMB;
            cfg.materialStreamBudgetMBPerFrame = opt.matBudgetMB;
            std::string err;
            Require(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, StandaloneShaders(SNAN_SHADER_DIR), &err), err);
            std::printf("Indexed objects=%s\n", r.IndexedObjects() ? "yes" : "no");
            batches = LoadCache(r, opt, f, catalog, opt.shadowBench ? &benchInfo : nullptr);
            if (opt.streamedMaterials) {
                auto vfs = std::make_shared<world::VirtualFileSystem>();
                (void)world::MountMo2Profile(*vfs, opt.sources);
                auto catalogPtr = std::make_shared<const PhotoCatalog>(catalog);
                r.SetMaterialStreamCatalog(
                    catalogPtr,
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
            }
        }
        Require(f.world == world, "Cannot mix worldspaces");
        if (opt.shadowBench) {
            RunShadowBench(r, ctx.Get(), opt, file, f, benchInfo);
        } else {
            Run(r, ctx.Get(), opt, file, f, batches, catalog);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Replay failed: %s\n", e.what());
    return 1;
}
