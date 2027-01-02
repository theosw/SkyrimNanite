#include "PCH.h"
#include "ActiveCellCensus.h"
#include "ActiveCellExperiment.h"
#include "ActiveCellWhitelist.h"
#include "ActiveCellWhitelistCensus.h"
#include "ActiveStaticShadowRegistry.h"
#include "EarlySuppressTable.h"
#include "OnVisibleHook.h"
#include "viewer/NativeNearShadows.h"
#include <RE/B/BSTriShape.h>
#include <RE/N/NiCullingProcess.h>
#include <RE/B/BSShadowDirectionalLight.h>
#include <RE/B/BSShadowFrustumLight.h>
#include <RE/B/BSShadowParabolicLight.h>
#include <RE/N/NiLight.h>
#include <RE/I/ImageSpaceManager.h>
#include <bit>
#include "SkyrimHookLayer.h"
#include "PhotoControls.h"
#include "PhotoMenu.h"
#include "GroundNoiseSwap.h"
#include "TerrainHandoff.h"
#include "SettingsPanel.h"
#include "FrameBenchmark.h"
#include "FrameHitch.h"
#include "GrassHandoff.h"
#include "NativeLodBorder.h"
#include "ObjectHandoff.h"
#include "SeasonTracker.h"
#include "SessionDiagnostics.h"
#include "ReadbackBudget.h"
#include <RE/B/BSFadeNode.h>
#include <RE/S/SceneGraph.h>
#include "ImageFogHistory.h"
#include "ImageStageTrace.h"
#include "ParentUpdates.h"
#include "ParentLod.h"
#include "world/BsaReader.h"
#include <RE/T/TESObjectTREE.h>
#include "D3D11StateGuard.h"
#include "EnbExterior.h"
#include "NaniteRuntimeBackend.h"
#include <psapi.h>
#include <dxgi1_4.h>
#include <RE/P/PlayerCamera.h>
#include "SafeHook.h"
#include "GroundFade.h"
#include "RuntimeProfiles.h"
#include "TerrainNodeGuards.h"
#include "VrStereo.h"
#include "WaterReflection.h"
#include "WorldMapPolicy.h"
#include <RE/M/MapMenu.h>
#include "viewer/D3D11NaniteRenderer.h"
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <shared_mutex>
#include <span>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <unordered_map>
#include <RE/T/TESWaterReflections.h>
#include <RE/T/TESObjectLoadedEvent.h>
#include <RE/B/BSFogProperty.h>
#include <RE/B/BGSDistantObjectBlock.h>
#include <RE/R/RendererShadowState.h>
#include <RE/S/SendHUDMessage.h>

namespace snan::skse {
namespace {
using Microsoft::WRL::ComPtr;
using diagnostics::Phase;
using diagnostics::Progress;
using diagnostics::LockScope;
using Renderer = RE::BSGraphics::Renderer;
using Accumulator = RE::BSShaderAccumulator;
using Mode = Accumulator::RENDER_MODE;
using Manager = RE::BGSTerrainManager;

// Keep photo::ShouldSuppressHandoffRenderMode in sync with the accumulator's pass boundaries.
static_assert(static_cast<std::uint32_t>(Mode::kNormal) == 0x00u);
static_assert(static_cast<std::uint32_t>(Mode::kShadowMask) == 0x0Cu);
static_assert(static_cast<std::uint32_t>(Mode::kShadowMapPlain) == 0x0Du);
static_assert(static_cast<std::uint16_t>(RE::TESWaterReflections::Flags::kStaticCubemap) == water::kFlagStaticCubemap);
static_assert(static_cast<std::uint16_t>(RE::TESWaterReflections::Flags::kDynamicCubemap) == water::kFlagDynamicCubemap);
static_assert(static_cast<std::uint16_t>(RE::TESWaterReflections::Flags::kInterior) == water::kFlagInterior);
static_assert(static_cast<std::uint16_t>(RE::TESWaterReflections::Flags::kDontUpdate) == water::kFlagDontUpdate);
static_assert(static_cast<std::uint16_t>(RE::TESWaterReflections::Flags::kWorldOrigin) == water::kFlagWorldOrigin);

class NullTelemetryBackend final : public IRuntimeNaniteBackend {
    std::uint64_t mainCalls{}, reflectionCalls{};
    void Record(const SkyrimFrameSnapshot& f, std::uint64_t count) {
        if (count == 1 || count % 600 == 0)
            spdlog::info("Frame {} {} #{} world={:08X} screen={}x{} rt={}x{} DRS={}x{} main={} normal={} motion={} "
                         "DSV={} depthSRV={} passRT={} near={} far={} cells={} cull(obj/tree)={}/{} filtered={}/{}",
                         f.frameNumber, f.isWaterReflectionPass ? "reflection" : "main", count, f.worldspaceFormId,
                         f.screenWidth, f.screenHeight, f.rtWidth, f.rtHeight, f.drsScaleX, f.drsScaleY,
                         fmt::ptr(f.mainRTV), fmt::ptr(f.normalRTV), fmt::ptr(f.motionRTV), fmt::ptr(f.mainDSV),
                         fmt::ptr(f.depthSRV), fmt::ptr(f.passRTV), f.viewNear, f.viewFar, f.activeCells->excludedCount,
                         f.culledObjectLOD, f.culledTreeLOD, f.suppressedObjects, f.suppressedTrees);
    }

  public:
    void OnDeviceReady(ID3D11Device* device, ID3D11DeviceContext* context, const Config&) override {
        spdlog::info("Device ready {} immediate context {}", fmt::ptr(device), fmt::ptr(context));
    }
    void OnWorldspaceChanged(std::uint32_t id, const std::string& editor, const Config&, WorldChange) override {
        mainCalls = reflectionCalls = 0;
        spdlog::info("Worldspace {:08X} {}", id, editor);
    }
    void OnRenderDistantWorld(const SkyrimFrameSnapshot& frame) override {
        Record(frame, ++mainCalls);
    }
    void OnRenderWaterReflection(const SkyrimFrameSnapshot& frame) override {
        Record(frame, ++reflectionCalls);
    }
    void OnShutdown() override {
        spdlog::info("Renderer shutdown");
    }
};

// Pinned CommonLibSSE-NG reads 0x128 even on VR. Upstream CommonLibVR confirms
// firstPerson is at 0x150 on Skyrim VR 1.4.15.
const Accumulator::RUNTIME_FLAGS& Flags(const Accumulator& accumulator) {
    constexpr auto kFlagsOffsetVR = 0x150;
    return REL::RelocateMember<Accumulator::RUNTIME_FLAGS>(&accumulator, 0x128, kFlagsOffsetVR);
}

using BeginFn = void (*)(Renderer*, std::uint32_t);
using EndFn = void (*)(Renderer*, std::uint32_t); // Only VR reads the second argument
using PresentFn = std::uintptr_t (*)(std::uint32_t);
using DrawFn = void (*)(RE::BSRenderPass*, std::uint32_t, bool, std::uint32_t);
using FinishFn = void (*)(Accumulator*, std::uint32_t);
std::atomic<BeginFn> origBegin{};
std::atomic<EndFn> origEnd{};
std::atomic<PresentFn> origPresent{};
std::atomic<DrawFn> origDraw{};
std::atomic<FinishFn> origFinish{};
using ShadowLightFn = void (*)(RE::BSShadowLight*, std::uint32_t&);
std::atomic<ShadowLightFn> origShadowLightRender{};
std::atomic<ShadowLightFn> origFrustumLightRender{};
std::atomic<ShadowLightFn> origParabolicLightRender{};

struct PerfWindow {
    FrameBenchmark benchmark;
    TraversalBenchmark traversal;
    std::chrono::steady_clock::time_point lastTravelFrame{};
    ComPtr<IDXGIAdapter3> memoryAdapter;
    std::uint32_t fullPlugins{}, lightPlugins{}, generatedMask{};
    void SetDevice(ID3D11Device* device) {
        memoryAdapter.Reset();
        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        if (device && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dxgi))) && SUCCEEDED(dxgi->GetAdapter(&adapter)))
            adapter.As(&memoryAdapter);
    }
    std::optional<DXGI_QUERY_VIDEO_MEMORY_INFO> QueryMemory() const {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (memoryAdapter && SUCCEEDED(memoryAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return info;
        return {};
    }
    void MeasureMemory(WindowAudit& audit) const {
        if (const auto info = QueryMemory()) audit.ObserveMemory(info->CurrentUsage, info->Budget);
    }
    bool CanKeepExterior(bool returning) const {
        const auto info = QueryMemory();
        if (info && KeepCachedExterior(info->CurrentUsage, info->Budget, returning)) return true;
        if (info)
            spdlog::info("[ExteriorCache] releasing the exterior: {} of {} MiB video memory in use",
                         info->CurrentUsage >> 20, info->Budget >> 20);
        return false;
    }
    static BenchmarkPose ReadPose() {
        const auto* cam = RE::Main::WorldRootCamera();
        auto* player = RE::PlayerCamera::GetSingleton();
        if (!cam || !player) return {};
        const auto& p = cam->world.translate;
        const auto& m = cam->world.rotate.entry;
        return {{p.x, p.y, p.z, m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]},
                player->GetRuntimeData2().worldFOV};
    }
    static std::string ViewSize() {
        const auto* state = RE::BSGraphics::State::GetSingleton();
        D3D11_TEXTURE2D_DESC rt{};
        if (auto* renderer = Renderer::GetSingleton()) {
            auto* tex = renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kMAIN].texture;
            if (tex) reinterpret_cast<ID3D11Texture2D*>(tex)->GetDesc(&rt);
        }
        return std::format("screen={}x{} rt={}x{}", state ? state->screenWidth : 0, state ? state->screenHeight : 0,
                           rt.Width, rt.Height);
    }
    static std::string FormatPose(const BenchmarkPose& pose) {
        if (!pose.Valid()) return "unavailable";
        const auto& p = pose.values;
        return std::format("{:.2f},{:.2f},{:.2f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f}",
                           p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
    }
    void WindowSummary(const Config& cfg) const {
        const auto& audit = benchmark.audit;
        spdlog::info("[BenchWindow] run={} passive={} generatedMask={} full={} light={} {} "
                     "fov={:.3f} positionSpan={:.6f} axisSpan={:.8f} invalidPose={} resets={} skipped={} "
                     "worstMs={:.4f} peakLocalMiB={:.3f} budgetMiB={:.3f} preset={:016X} changes={}",
                     cfg.benchmarkRun, cfg.benchmarkReferenceOnly, generatedMask, fullPlugins, lightPlugins, ViewSize(),
                     audit.low.fov, audit.Span(0, 3), audit.Span(3, 9), audit.invalidPose, audit.resets,
                     audit.skipped, benchmark.intervals.back(), audit.peakLocal / 1048576., audit.budget / 1048576.,
                     audit.preset, audit.changes);
    }
    void TravelFrame(std::chrono::steady_clock::time_point now, const Config& cfg, std::uint32_t world,
                     bool active, bool interior, bool replacementDrew, bool exteriorRendered) {
        auto& t = traversal;
        const auto pose = active && !interior ? ReadPose() : BenchmarkPose{};
        const auto preset = cfg.BenchmarkPreset();
        if (t.id) {
            t.audit.ObservePreset(preset, cfg.enabled);
            t.Record(std::chrono::duration<double, std::milli>(now - lastTravelFrame).count(), world,
                     active, interior, !cfg.benchmarkReferenceOnly && !replacementDrew, pose,
                     !cfg.benchmarkReferenceOnly && !cfg.enabled, exteriorRendered);
            if (t.intervals.size() % 30 == 0 || cfg.traversalRun != t.id) MeasureMemory(t.audit);
        }
        if (t.id != cfg.traversalRun) {
            const auto view = std::format("enabled={} world={:08X} {} fov={:.3f} camera={} preset={:016X}",
                                          cfg.enabled, world, ViewSize(), pose.fov, FormatPose(pose), preset);
            if (t.id) {
                const auto n = t.intervals.size();
                const double p99 = t.P99();
                spdlog::info("[Traversal] run={} passive={} generatedMask={} n={} totalMs={:.3f} p99Ms={:.3f} "
                             "worstMs={:.3f} over50={} over100={} inactive={} interiors={} transitions={} "
                             "fallback={} distance={:.1f} invalidPose={} overflow={} peakLocalMiB={:.3f} budgetMiB={:.3f} "
                             "disabled={} changes={} {}",
                             t.id, cfg.benchmarkReferenceOnly, generatedMask, n, t.elapsed, p99, t.worst, t.over50,
                             t.over100, t.inactive, t.interiors, t.transitions, t.fallback, t.distance,
                             t.audit.invalidPose, t.overflow, t.audit.peakLocal / 1048576., t.audit.budget / 1048576.,
                             t.disabled, t.audit.changes, view);
                if (cfg.virtualTerrain) spdlog::default_logger()->flush();
            }
            t.Start(cfg.traversalRun, world, pose, active, interior, !cfg.benchmarkReferenceOnly && !cfg.enabled);
            if (t.id) {
                t.audit.ObservePreset(preset, cfg.enabled);
                MeasureMemory(t.audit);
                spdlog::info("[TraversalStart] run={} passive={} generatedMask={} {}",
                             t.id, cfg.benchmarkReferenceOnly, generatedMask, view);
            }
        }
        lastTravelFrame = now;
    }
    static constexpr unsigned kCapacity = 120;
    std::array<double, kCapacity> frameMs{};
    std::array<double, kCapacity> shadowMs{};
    std::array<double, kCapacity> localShadowMs{};
    double localFrameAccumMs{};
    unsigned localCallsAccum{};
    unsigned frameCount{};
    unsigned shadowCount{};
    unsigned localShadowCount{};
    std::uint64_t shadowSuppressedStart{};
    std::uint64_t localSuppressedStart{};
    std::chrono::steady_clock::time_point lastFrame{};
    bool hasLastFrame{};
    void Reset(std::uint64_t suppressedTotal, std::uint64_t localSuppressedTotal) {
        benchmark.Interrupt();
        frameCount = 0;
        shadowCount = 0;
        localShadowCount = 0;
        localFrameAccumMs = 0.0;
        localCallsAccum = 0;
        shadowSuppressedStart = suppressedTotal;
        localSuppressedStart = localSuppressedTotal;
        hasLastFrame = false;
    }
    static double Percentile95(std::array<double, kCapacity> vals, unsigned n) {
        if (!n)
            return 0.0;
        std::sort(vals.begin(), vals.begin() + n);
        const unsigned idx = std::min(n - 1, (n * 95u) / 100u);
        return vals[idx];
    }
    void RecordFrame(std::uint64_t frameNumber, bool activeScene, bool inInterior, bool batch, bool pointSpot, bool trees,
                     bool alpha, std::uint64_t suppressedTotal, std::uint64_t localSuppressedTotal,
                     const Config& cfg, bool drewMain, bool privateMain, unsigned mask, std::uint32_t worldId,
                     bool exteriorRendered) {
        const auto now = std::chrono::steady_clock::now();
        // Traversal measures all wall time, including every native fallback.
        // Fixed views and renderer diagnostics require public samples.
        if (cfg.traversalRun || traversal.id)
            TravelFrame(now, cfg, worldId, activeScene, inInterior, !privateMain && drewMain && mask == 3u,
                        exteriorRendered);
        if (!activeScene || privateMain) {
            if (privateMain) frameCount = shadowCount = localShadowCount = 0;
            if (cfg.benchmarkRun || benchmark.id) benchmark.Record(cfg.benchmarkRun, false, 0.);
            hasLastFrame = false;
            localFrameAccumMs = 0.0;
            localCallsAccum = 0;
            return;
        }
        if (localCallsAccum > 0 && localShadowCount < kCapacity)
            localShadowMs[localShadowCount++] = localFrameAccumMs;
        localFrameAccumMs = 0.0;
        localCallsAccum = 0;
        if (cfg.benchmarkRun || benchmark.id) {
            const bool matching = cfg.enabled ? (drewMain && mask == 3u) : (!drewMain && mask == 0u);
            const bool wasFinished = benchmark.finished && benchmark.id == cfg.benchmarkRun;
            const auto result = benchmark.Record(cfg.benchmarkRun, hasLastFrame && !inInterior && matching,
                std::chrono::duration<double, std::milli>(now - lastFrame).count());
            if (cfg.benchmarkRun && !wasFinished)
                benchmark.audit.ObservePreset(cfg.BenchmarkPreset(), cfg.enabled);
            // Include the starting endpoint of the very first measured interval.
            if (cfg.benchmarkRun && !wasFinished && benchmark.count >= FrameBenchmark::warmup) {
                benchmark.audit.Add(ReadPose());
                if ((benchmark.count - FrameBenchmark::warmup) % 30 == 1 || result)
                    MeasureMemory(benchmark.audit);
            }
            if (result) {
                WindowSummary(cfg);
                // Record the engine's own endpoint in either mode. This
                // catches mismatched frozen views even with our pass off.
                const auto camera = FormatPose(ReadPose());
                spdlog::info("[Benchmark] run={} enabled={} world={:08X} n={} scale={:.3f} errorPx={:.2f} grass={} "
                             "meanMs={:.4f} medianMs={:.4f} p99Ms={:.4f} lowFps={:.3f} fps={:.3f} "
                             "sceneDepthHiZ={} repairWaterHorizon={} shadowBatch={} pointSpot={} "
                             "grassLOD={} opaqueDetail={} enbLighting={} terrainShadows={} matchImageFog={} "
                             "grassDistance={:.1f} normals={} snow={} syncCopies={} enableHiZ={} "
                             "reflections={} parents={} debug={} nativeGrassLimit={:.1f} camera={}",
                             cfg.benchmarkRun, cfg.enabled, worldId, FrameBenchmark::samples, cfg.distantRenderScale,
                             cfg.errorThresholdPx, cfg.enableDistantGrass, result->meanMs, result->medianMs,
                             result->p99Ms, result->lowFps, 1000.0 / result->meanMs,
                             cfg.sceneDepthHiZ, cfg.repairWaterHorizon, batch, pointSpot, cfg.enableGrassLod,
                             cfg.opaqueDetail, cfg.enbLighting, cfg.terrainShadows, cfg.matchImageFog,
                             cfg.grassMaxDistance, cfg.enableDistantNormals, cfg.enableDirectionalSnow,
                             cfg.syncMainCopies, cfg.enableHiZ, cfg.enableWaterReflections, cfg.trackEnableParents,
                             cfg.debugMode, cfg.nativeGrassLimit, camera);
                if (auto logger = spdlog::default_logger()) logger->flush();
            }
        }
        if (hasLastFrame) {
            const double dt = std::chrono::duration<double, std::milli>(now - lastFrame).count();
            if (dt > 0.0 && dt < 500.0) {
                if (frameCount == 0) {
                    shadowSuppressedStart = suppressedTotal;
                    localSuppressedStart = localSuppressedTotal;
                }
                frameMs[frameCount++] = dt;
                if (frameCount == kCapacity) {
                    double fSum = 0.0;
                    for (unsigned i = 0; i < frameCount; ++i)
                        fSum += frameMs[i];
                    const double avgF = fSum / frameCount;
                    const double fps = avgF > 0.0 ? 1000.0 / avgF : 0.0;
                    const double p95F = Percentile95(frameMs, frameCount);
                    double sSum = 0.0;
                    for (unsigned i = 0; i < shadowCount; ++i)
                        sSum += shadowMs[i];
                    const double avgS = shadowCount ? sSum / shadowCount : 0.0;
                    const double p95S = Percentile95(shadowMs, shadowCount);
                    double lSum = 0.0;
                    for (unsigned i = 0; i < localShadowCount; ++i)
                        lSum += localShadowMs[i];
                    const double avgL = localShadowCount ? lSum / localShadowCount : 0.0;
                    const double p95L = Percentile95(localShadowMs, localShadowCount);
                    const double supPerFrame =
                        static_cast<double>(suppressedTotal - shadowSuppressedStart) / frameCount;
                    const double localSupPerFrame =
                        static_cast<double>(localSuppressedTotal - localSuppressedStart) / frameCount;
                    spdlog::info("[Perf] frame {} (interior={} shadowBatch={} pointSpot={} trees={} alpha={}): "
                                 "avgFrame={:.2f} ms ({:.1f} FPS, p95={:.2f} ms), shadowCpu={:.3f} ms (p95={:.3f} ms, "
                                 "n={}), suppressed/frame={:.1f}, localShadowCpu={:.3f} ms (p95={:.3f} ms, n={}), "
                                 "localSuppressed/frame={:.1f}",
                                 frameNumber, inInterior, batch, pointSpot, trees, alpha, avgF, fps, p95F, avgS, p95S,
                                 shadowCount, supPerFrame, avgL, p95L, localShadowCount, localSupPerFrame);
                    frameCount = 0;
                    shadowCount = 0;
                    localShadowCount = 0;
                    shadowSuppressedStart = suppressedTotal;
                    localSuppressedStart = localSuppressedTotal;
                }
            }
        }
        lastFrame = now;
        hasLastFrame = true;
    }
    void RecordShadow(double ms) {
        if (shadowCount < kCapacity && ms >= 0.0 && ms < 500.0)
            shadowMs[shadowCount++] = ms;
    }
    void RecordLocalShadow(double ms) {
        if (ms >= 0.0 && ms < 500.0) {
            localFrameAccumMs += ms;
            ++localCallsAccum;
        }
    }
};

thread_local ImageFogHistory verifiedFog{};
std::uint64_t shadowMaskFrame = UINT64_MAX;

// The saved preset describes the lighting, not whether the effect is still
// enabled. A Shift+F12 or editor toggle does not reload our INI or unload ENB.
struct EnbLighting {
    using Version = long (*)();
    struct ReleaseModule {
        void operator()(HMODULE module) const noexcept { ::FreeLibrary(module); }
    };
    std::unique_ptr<std::remove_pointer_t<HMODULE>, ReleaseModule> owner;
    EnbFrame::GetParameter parameter{};
    EnbFrame::GetState state{};
    EnbFrame frame;
    std::optional<ExteriorPreset> preset;
    bool probed{};
    bool presetLoadAttempted{};
    bool reported{};
    std::uint32_t lastLoggedWeather{};

    void LoadPresetOnDemand() {
        presetLoadAttempted = true;
        if (!owner) return;
        state = reinterpret_cast<EnbFrame::GetState>(::GetProcAddress(owner.get(), "ENBGetState"));
        std::array<wchar_t, 32768> exe{};
        const auto len = ::GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
        if (state && len && len < exe.size())
            preset = ExteriorPreset::Load(std::filesystem::path(exe.data()).parent_path() / L"enbseries.ini");
    }

    void Configure(const Config& config, bool preserveActive = false, bool reloadExternalPresets = true) {
        const bool prevActive = preserveActive && frame.active;
        if (probed && !reloadExternalPresets && owner && parameter) {
            // Avoid re-enumerating modules and re-parsing 100+ ENB weather .ini files on unrelated
            // Shift+Home panel toggles (170-185 ms render-thread stall). Explicit F8 reload passes
            // reloadExternalPresets=true to pick up edited ENB preset files from disk.
            frame = {};
            frame.active = prevActive;
            if (!preserveActive) {
                reported = false;
                lastLoggedWeather = 0;
            }
            if (!config.enbLighting) {
                state = {};
                preset.reset();
                presetLoadAttempted = false;
                reported = false;
                lastLoggedWeather = 0;
                return;
            }
            if (!presetLoadAttempted) {
                LoadPresetOnDemand();
                spdlog::info("[Exterior] Loaded ENB lighting preset on demand. Saved lighting={} weather presets={}",
                             bool(preset), preset ? preset->WeatherPresetCount() : 0);
            }
            return;
        }
        *this = {};
        probed = true;
        frame.active = prevActive;
        // Always probe ENB's UseEffect state when ENB is loaded so deferred fog
        // repair knows whether ENB owns ISSAOCompositeFog, even if ENBLighting is off.
        // ENB can be a renamed proxy. Keep its exports valid across frames
        // and configuration changes without loading a DLL ourselves.
        std::array<HMODULE, 2048> modules{};
        DWORD bytes{};
        if (::K32EnumProcessModules(::GetCurrentProcess(), modules.data(), sizeof(modules), &bytes)) {
            const auto count = std::min(modules.size(), bytes / sizeof(HMODULE));
            for (std::size_t i = 0; i < count; ++i) {
                if (!::GetProcAddress(modules[i], "ENBGetSDKVersion")) continue;
                HMODULE module{};
                if (!::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                                          reinterpret_cast<LPCWSTR>(modules[i]), &module)) continue;
                owner.reset(module);
                const auto version = reinterpret_cast<Version>(::GetProcAddress(module, "ENBGetSDKVersion"));
                const auto sdk = version ? version() : 0;
                if (sdk < 1002 || sdk >= 2000) continue;
                parameter = reinterpret_cast<EnbFrame::GetParameter>(::GetProcAddress(module, "ENBGetParameter"));
                if (!parameter) continue;
                if (config.enbLighting)
                    LoadPresetOnDemand();
                spdlog::info("[Exterior] Found ENB SDK {}. Saved lighting={} weather presets={}", sdk,
                             bool(preset), preset ? preset->WeatherPresetCount() : 0);
                return;
            }
        }
        owner.reset();
        static bool loggedUnavailable{};
        if ((config.enbLighting || config.groundShadows) && !std::exchange(loggedUnavailable, true))
            spdlog::info("[Exterior] ENB effect state unavailable. Using engine lighting.");
    }

    void BeginFrame(bool exterior) {
        const bool previous = frame.active;
        frame = exterior ? EnbFrame::Read(parameter, preset ? state : nullptr) : EnbFrame{};
        if (frame.active != previous) {
            // The next image pass must prove its own targets and fog again.
            verifiedFog = {};
            shadowMaskFrame = UINT64_MAX;
            reported = false;
            if (exterior) spdlog::info("[Exterior] ENB UseEffect={}", frame.active);
        }
    }

    // Strengths fitted at 14:00 under Nolvus' preset: shadows take 55% of the light on faces turned to the sun.
    void Shade(SkyrimFrameSnapshot& f) const {
        if (!preset) return;
        const auto luma = [](float r, float g, float b) { return .2126f * r + .7152f * g + .0722f * b; };
        const float sun = std::max(0.f, luma(f.sunColor.x, f.sunColor.y, f.sunColor.z));
        const auto& a = f.directionalAmbientTransform;
        const float sky = std::max(0.f, luma(a[0].w, a[1].w, a[2].w));
        // The night lighting already matches the finished picture without this, so fade out with
        // the sun. Measured at 14:00 (sun 2.0) and 22:00 (sun 0.19), interpolated between them.
        const float t = std::clamp((sun - .25f) / .75f, 0.f, 1.f), day = t * t * (3.f - 2.f * t);
        const float share = sun > 0.f ? sun / (sun + sky) : 0.f;
        if (preset->shading.shadows) f.screenShadow = std::clamp(.67f * share, 0.f, .6f) * day;
        f.screenOcclusion = 1.5f * preset->shading.occlusion / 1.0625f * day;
        f.skyCover = preset->shading.skyCover * day;
        if (f.frameNumber % 600 == 0)
            spdlog::info("[Exterior] frame {} screen shading shadow={:.3f} occlusion={:.3f} sky cover={:.3f} sun={:.3f} sky={:.3f}", f.frameNumber,
                         f.screenShadow, f.screenOcclusion, f.skyCover, sun, sky);
    }

    std::optional<ExteriorLighting> Adjust(SkyrimFrameSnapshot& f, bool allowLog = true) {
        if (!frame.active || !preset) return {};
        std::uint32_t curWeather = 0, prevWeather = 0;
        float weatherPct = 1.f;
        if (preset->HasWeatherPresets()) {
            if (const auto* sky = RE::Sky::GetSingleton()) {
                const auto* cur = sky->currentWeather ? sky->currentWeather
                                : (sky->overrideWeather ? sky->overrideWeather : sky->defaultWeather);
                if (cur) curWeather = cur->GetFormID();
                if (sky->lastWeather) prevWeather = sky->lastWeather->GetFormID();
                weatherPct = sky->currentWeatherPct;
            }
        }
        auto light = preset->SampleWeather(frame.weights, curWeather, prevWeather, weatherPct);
        if (!light) return {};
        light->Apply(f);
        const bool weatherChanged = preset->HasWeatherPresets() && curWeather != lastLoggedWeather;
        if (allowLog && (!reported || weatherChanged || f.frameNumber % 1200 == 0)) {
            if (preset->HasWeatherPresets()) {
                spdlog::info("[Exterior] frame {} ENB weather=0x{:08X}({}) pct={:.2f} ambient={:.4f} "
                             "direct={:.4f} fogColor={:.4f} fogPower={:.4f} desat={:.4f} directRGB={:.4f},{:.4f},{:.4f} "
                             "sun={:.3f},{:.3f},{:.3f} hour={:.2f} winLight={:.2f} imageFog={}",
                             f.frameNumber, curWeather, preset->MatchesWeather(curWeather) ? "matched" : "global",
                             weatherPct, light->ambient, light->direct, light->fogColor,
                             light->fogPower, light->desaturation, light->directFilter[0], light->directFilter[1],
                             light->directFilter[2], f.sunColor.x, f.sunColor.y, f.sunColor.z, f.gameHour,
                             light->windowLightIntensity, light->HasImageFog());
            } else
                spdlog::info("[Exterior] frame {} ENB ambient={:.4f} direct={:.4f} fogColor={:.4f} "
                             "fogPower={:.4f} desat={:.4f} directRGB={:.4f},{:.4f},{:.4f} sun={:.3f},{:.3f},{:.3f} "
                             "hour={:.2f} winLight={:.2f} imageFog={}",
                             f.frameNumber, light->ambient, light->direct, light->fogColor,
                             light->fogPower, light->desaturation, light->directFilter[0], light->directFilter[1],
                             light->directFilter[2], f.sunColor.x, f.sunColor.y, f.sunColor.z, f.gameHour,
                             light->windowLightIntensity, light->HasImageFog());
            reported = true;
            lastLoggedWeather = curWeather;
        }
        return light;
    }
};

// Only geometry identities are needed for the comparison. Do not use the
// shadow mesh extractor here: it reads back buffers and requires shadow casters.
struct HandoffGeometry {
    std::unordered_set<const RE::BSGeometry*> shapes;
    std::vector<RE::NiPointer<RE::BSGeometry>> pins;
    // Construction-only bookkeeping. Only shapes and pins reach draw workers.
    std::unordered_set<std::uint32_t> replaced;
    std::vector<std::uint32_t> retained;
    unsigned missing{};

    void Walk(RE::NiAVObject& object, bool allowSkinned, unsigned depth = 0) {
        // NifLoader also cooks controlled, non-skinned children such as windmill sails.
        if (depth >= 128 || object.GetAppCulled()) return;
        auto* shape = object.AsTriShape();
        if (!shape) {
            // A switch or LOD can select a different child between handoff rebuilds.
            if (auto* node = object.AsNode())
                for (auto& child : node->GetChildren())
                    if (child) Walk(*child, allowSkinned, depth + 1);
            return;
        }
        using Type = RE::BSGeometry::Type;
        const auto type = shape->GetType().get();
        if (shape->AsDynamicTriShape() ||
            (type != Type::kTriShape && type != Type::kMeshLODTriShape && type != Type::kLODMultiIndexTriShape &&
             type != Type::kMultiIndexTriShape && type != Type::kSubIndexTriShape))
            return;
        auto& data = shape->GetGeometryRuntimeData();
        auto* prop = netimmerse_cast<RE::BSLightingShaderProperty*>(data.shaderProperty.get());
        using Flag = RE::BSShaderProperty::EShaderPropertyFlag;
        if (!prop)
            return;
        // Keep Z-writing native decals (tower moss, scree/gravel overlays) intact during handoff so
        // their native shadows and textures stay untouched. Only suppress non-Z-writing alpha-tested
        // decals (e.g. WRCityWallTopCap01) whose missing Z-prepass depth would otherwise sample stale
        // background shadow masks over Nanite geometry; Nanite draws them with Reverse-Z depth bias.
        const bool isDecal = prop->flags.any(Flag::kDecal, Flag::kDynamicDecal);
        if ((!allowSkinned && (data.skinInstance || prop->flags.any(Flag::kSkinned))) ||
            (isDecal && prop->flags.any(Flag::kZBufferWrite)) ||
            prop->flags.any(Flag::kRefraction, Flag::kTempRefraction, Flag::kRefractionFalloff,
                            Flag::kMultiTextureLandscape, Flag::kLODLandscape, Flag::kLODObjects,
                            Flag::kHDLODObjects) ||
            (prop->material && prop->material->GetType() == RE::BSShaderMaterial::Type::kWater))
            return;
        // Keep alpha-blended meshes native, including alpha-blended decals (even when alpha-testing
        // is also enabled, e.g. feathered scree/road overlays) that Nanite's cutout pass cannot blend.
        if (auto* alpha = data.alphaProperty.get();
            alpha && alpha->GetAlphaBlending() &&
            (!alpha->GetAlphaTesting() || prop->flags.any(Flag::kDecal, Flag::kDynamicDecal)))
            return;
        if (shapes.insert(shape).second) pins.emplace_back(shape);
    }

    void Collect(RE::TESObjectREFR& ref, const IRuntimeNaniteBackend& backend,
                 const ActiveCellMask& real, const ActiveCellMask& overrideMask) {
        using Form = RE::FormType;
        using Extra = RE::ExtraDataType;
        auto* base = ref.GetBaseObject();
        if (!base || !base->Is(Form::Static, Form::StaticCollection, Form::Tree, Form::MovableStatic,
                               Form::Activator, Form::Door, Form::Furniture, Form::Container) ||
            !ref.Is(Form::Reference) || ref.IsActor() || ref.IsDynamicForm() || ref.IsDisabled() ||
            ref.IsDeleted() || ref.IsDestroyed() || ref.IsMarkedForDeletion())
            return;
        const auto id = ref.GetFormID();
        if (!id || replaced.contains(id)) return;
        RE::NiPointer<RE::NiAVObject> root(ref.Get3D());
        if (!root || root->GetAppCulled()) return;
        const auto pos = ref.GetPosition();
        const auto cell = photo::SwitchedCell(pos.x, pos.y, real, overrideMask);
        const auto coverage = backend.PhotoCoverage(id, cell ? viewer::CellGridIndex(cell->first, cell->second)
                                                             : viewer::kInvalidCell);
        if (coverage == viewer::PlacementCoverage::Missing) {
            ++missing;
            return;
        }
        const auto before = shapes.size();
        if (coverage == viewer::PlacementCoverage::Eligible &&
            !ref.extraList.HasType(Extra::kRefrPath) && !ref.extraList.HasType(Extra::kAttachRef))
            Walk(*root, base->Is(Form::Tree));
        if (shapes.size() > before)
            replaced.insert(id);
        else
            retained.push_back(id);
    }
};

// SetupAndDrawPass may run on workers, while Replace() runs exclusively on the
// render thread. Store a sorted flat address array so render-thread Draw()
// lookups run lock-free with O(log N) cache-local search (and a fast pointer
// range reject), while off-thread draw workers take the shared_lock. Old pins
// are released outside the lock on the render thread.
struct HandoffSuppression {
    mutable std::shared_mutex gate;
    std::vector<std::uintptr_t> sortedPtrs;
    std::vector<RE::NiPointer<RE::BSGeometry>> pins;
    std::uintptr_t minPtr{UINTPTR_MAX};
    std::uintptr_t maxPtr{0};
    std::atomic<DWORD> writerThread{};

    bool Contains(const RE::BSGeometry* shape, bool onRenderThread) const noexcept {
        if (!shape) return false;
        const auto addr = reinterpret_cast<std::uintptr_t>(shape);
        auto lookup = [&]() noexcept -> bool {
            if (sortedPtrs.empty() || addr < minPtr || addr > maxPtr) return false;
            return std::binary_search(sortedPtrs.begin(), sortedPtrs.end(), addr);
        };
        if (onRenderThread && writerThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId())
            return lookup();
        const std::shared_lock lock(gate);
        return lookup();
    }
    void Replace(HandoffGeometry next) {
        std::vector<std::uintptr_t> nextPtrs;
        nextPtrs.reserve(next.shapes.size());
        for (const RE::BSGeometry* s : next.shapes)
            if (s) nextPtrs.push_back(reinterpret_cast<std::uintptr_t>(s));
        std::sort(nextPtrs.begin(), nextPtrs.end());
        nextPtrs.erase(std::unique(nextPtrs.begin(), nextPtrs.end()), nextPtrs.end());
        const std::uintptr_t nextMin = nextPtrs.empty() ? UINTPTR_MAX : nextPtrs.front();
        const std::uintptr_t nextMax = nextPtrs.empty() ? 0u : nextPtrs.back();
        const DWORD tid = ::GetCurrentThreadId();
        {
            const LockScope breadcrumb("handoff");
            const std::unique_lock lock(gate);
            writerThread.store(tid, std::memory_order_relaxed);
            sortedPtrs.swap(nextPtrs);
            pins.swap(next.pins);
            minPtr = nextMin;
            maxPtr = nextMax;
        }
    }
};

struct Runtime {
    std::unique_ptr<IRuntimeNaniteBackend> backend;
    Config settings;
    SettingsPanel::Preview preview;
    Config FrameSettings() const {
        auto frame = settings;
        if (SettingsPanel::Open()) {
            if (preview.grassBrightness) frame.grassBrightness = *preview.grassBrightness;
            if (preview.grassSaturation) frame.grassSaturation = *preview.grassSaturation;
            if (preview.treeBrightness) frame.treeBrightness = *preview.treeBrightness;
            if (preview.treeSaturation) frame.treeSaturation = *preview.treeSaturation;
            if (preview.objectBrightness) frame.objectBrightness = *preview.objectBrightness;
            if (preview.objectSaturation) frame.objectSaturation = *preview.objectSaturation;
            if (preview.treeSwayStrength) frame.treeSwayStrength = *preview.treeSwayStrength;
            if (preview.treeSwayDisableDistance) frame.treeSwayDisableDistance = *preview.treeSwayDisableDistance;
            if (preview.debugSplit) frame.debugSplit = *preview.debugSplit;
            if (preview.debugSplitFeatherPx) frame.debugSplitFeatherPx = *preview.debugSplitFeatherPx;
        }
        return frame;
    }
    std::optional<bool> passive;
    bool activeAtStart{};
    EnbLighting enb;
    Startup startup;
    autocook::Candidates visitCandidates;
    std::uint32_t checkedVisit{};
    std::string ngioWarning;
    bool inGameCookEnabled{true};
    LiveWorldCooker liveCook;
    // Runs cache storage scans and explicit stale-build deletions off the render thread,
    // publishing immutable inventory snapshots to DrawPanel without frame stalls.
    class CacheStorageWorker {
      public:
        struct SnapshotData {
            std::shared_ptr<const autocook::CacheInventory> inventory;
            bool busy{};
            bool cleaning{};
            std::string message;
        };
        ~CacheStorageWorker() { Stop(); }
        SnapshotData Snapshot() const {
            std::scoped_lock lock(mu_);
            return {inventory_, scanning_ || refreshPending_ || cleaning_ || pendingClean_.has_value(),
                    cleaning_ || pendingClean_.has_value(), message_};
        }
        bool Cleaning() const {
            std::scoped_lock lock(mu_);
            return cleaning_ || pendingClean_.has_value();
        }
        void ClearMessage() {
            std::scoped_lock lock(mu_);
            message_.clear();
        }
        void SetMessage(std::string msg) {
            std::scoped_lock lock(mu_);
            message_ = std::move(msg);
        }
        void RequestRefresh(std::filesystem::path profile, std::filesystem::path activeCache,
                            std::filesystem::path ini, std::filesystem::path own,
                            std::string profileId, bool liveCookRunning, std::size_t seasonCount) {
            std::scoped_lock lock(mu_);
            if (stop_ || cleaning_ || pendingClean_.has_value()) return;
            EnsureStartedLocked();
            pendingRefresh_ = RefreshJob{std::move(profile), std::move(activeCache), std::move(ini),
                                         std::move(own), std::move(profileId), liveCookRunning, seasonCount};
            refreshPending_ = true;
            cv_.notify_one();
        }
        bool RequestClean(std::filesystem::path profile, std::filesystem::path activeCache,
                          std::filesystem::path ini, std::filesystem::path own,
                          std::string profileId, std::vector<std::string> names,
                          std::uint64_t snapshotToken, bool liveCookRunning, std::size_t seasonCount) {
            std::scoped_lock lock(mu_);
            if (stop_ || cleaning_ || pendingClean_.has_value()) return false;
            EnsureStartedLocked();
            pendingClean_ = CleanJob{std::move(profile), std::move(activeCache), std::move(ini),
                                     std::move(own), std::move(profileId), std::move(names),
                                     snapshotToken, liveCookRunning, seasonCount};
            cleaning_ = true;
            refreshPending_ = false;
            message_.clear();
            cv_.notify_one();
            return true;
        }
        void Stop() {
            std::thread toJoin;
            {
                std::scoped_lock lock(mu_);
                stop_ = true;
                refreshPending_ = false;
                pendingClean_.reset();
                toJoin = std::move(worker_);
            }
            cv_.notify_all();
            if (toJoin.joinable()) toJoin.join();
            std::scoped_lock lock(mu_);
            stop_ = false;
            scanning_ = false;
            cleaning_ = false;
            inventory_.reset();
            message_.clear();
        }

      private:
        struct RefreshJob {
            std::filesystem::path profile, activeCache, ini, own;
            std::string profileId;
            bool liveCookRunning{};
            std::size_t seasonCount{};
        };
        struct CleanJob {
            std::filesystem::path profile, activeCache, ini, own;
            std::string profileId;
            std::vector<std::string> names;
            std::uint64_t snapshotToken{};
            bool liveCookRunning{};
            std::size_t seasonCount{};
        };
        void EnsureStartedLocked() {
            if (!worker_.joinable()) {
                worker_ = std::thread([this] { Run(); });
            }
        }
        void Run() {
            for (;;) {
                std::optional<CleanJob> cleanJob;
                std::optional<RefreshJob> refreshJob;
                {
                    std::unique_lock lock(mu_);
                    cv_.wait(lock, [this] { return stop_ || pendingClean_.has_value() || refreshPending_; });
                    if (stop_) break;
                    if (pendingClean_) {
                        cleanJob = std::move(pendingClean_);
                        pendingClean_.reset();
                        cleaning_ = true;
                        scanning_ = true;
                        refreshPending_ = false;
                    } else if (refreshPending_) {
                        refreshJob = std::move(pendingRefresh_);
                        refreshPending_ = false;
                        scanning_ = true;
                    }
                }
                if (cleanJob) {
                    std::string msg;
                    std::shared_ptr<const autocook::CacheInventory> fresh;
                    try {
                        const auto clean = autocook::CleanStaleCacheBuilds(
                            cleanJob->profile, cleanJob->activeCache, cleanJob->profileId,
                            cleanJob->names, cleanJob->snapshotToken, cleanJob->liveCookRunning);
                        if (clean.ok) {
                            msg = std::format("Removed {} old build{} (up to {} freed).",
                                              clean.removedCount, clean.removedCount == 1 ? "" : "s",
                                              autocook::FormatByteSize(clean.reclaimedBytes));
                            spdlog::info("[Cache] {}", msg);
                        } else {
                            msg = clean.error;
                            spdlog::warn("[Cache] Cleanup refused: {}", clean.error);
                        }
                    } catch (const std::exception& e) {
                        msg = std::format("Cache cleanup error: {}", e.what());
                        spdlog::warn("[Cache] {}", msg);
                    }
                    try {
                        const auto cs = autocook::Settings::Load(cleanJob->ini, cleanJob->own);
                        fresh = std::make_shared<const autocook::CacheInventory>(
                            autocook::InspectCacheStorage(
                                cleanJob->profile, cleanJob->activeCache, cs.detail, cleanJob->profileId,
                                cleanJob->liveCookRunning, cleanJob->seasonCount, cs.virtualTerrain, cs.allWorlds));
                    } catch (const std::exception& e) {
                        spdlog::warn("[Cache] Post-cleanup refresh error: {}", e.what());
                        if (msg.empty())
                            msg = std::format("Could not refresh cache storage: {}", e.what());
                    }
                    std::scoped_lock lock(mu_);
                    if (fresh) inventory_ = std::move(fresh);
                    message_ = std::move(msg);
                    cleaning_ = false;
                    scanning_ = false;
                } else if (refreshJob) {
                    std::shared_ptr<const autocook::CacheInventory> fresh;
                    std::string errMsg;
                    try {
                        const auto cs = autocook::Settings::Load(refreshJob->ini, refreshJob->own);
                        fresh = std::make_shared<const autocook::CacheInventory>(
                            autocook::InspectCacheStorage(
                                refreshJob->profile, refreshJob->activeCache, cs.detail, refreshJob->profileId,
                                refreshJob->liveCookRunning, refreshJob->seasonCount, cs.virtualTerrain, cs.allWorlds));
                    } catch (const std::exception& e) {
                        errMsg = std::format("Could not inspect cache storage: {}", e.what());
                        spdlog::warn("[Cache] {}", errMsg);
                    }
                    std::scoped_lock lock(mu_);
                    if (fresh) inventory_ = std::move(fresh);
                    if (!errMsg.empty()) message_ = std::move(errMsg);
                    scanning_ = false;
                }
            }
        }
        mutable std::mutex mu_;
        std::condition_variable cv_;
        std::thread worker_;
        bool stop_{};
        bool refreshPending_{};
        bool scanning_{};
        bool cleaning_{};
        RefreshJob pendingRefresh_;
        std::optional<CleanJob> pendingClean_;
        std::shared_ptr<const autocook::CacheInventory> inventory_;
        std::string message_;
    };
    CacheStorageWorker cacheWorker;
    GroundNoiseSwap groundNoise;
    std::optional<bool> lastGroundNoiseWanted;
    bool groundShadowsAtStart{}, rebuildAsked{}, inputInstalled{}, presentInstalled{};
    bool panelWasOpen{}, cacheStorageWasOpen{}, liveCookWasRunning{};
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    D3D11PassContext pass;
    std::array<ComPtr<ID3D11ShaderResourceView>, 9> snowCoverSrvs; // t38..t46 captured from CS color-pass draws
    std::uint64_t snowCoverFrame{UINT64_MAX};
    std::uint64_t snowCoverCheckFrame{UINT64_MAX};
    std::uint64_t sawMainColorFrame{UINT64_MAX};
    std::uint32_t snowCoverChecks{};
    std::uint32_t snowCoverDraws{};
    std::uint32_t snowCoverSeenMask{};
    bool snowCoverCaptureLogged{};
    bool snowCoverMissLogged{};
    void ClearSnowCoverSrvs() noexcept {
        for (auto& s : snowCoverSrvs) s.Reset();
        snowCoverFrame = snowCoverCheckFrame = sawMainColorFrame = UINT64_MAX;
        snowCoverChecks = snowCoverDraws = 0;
        snowCoverSeenMask = 0;
        snowCoverCaptureLogged = snowCoverMissLogged = false;
    }
    bool TryCaptureSnowCoverSrvs(bool confirmedColorPass) noexcept {
        if (!context || !settings.csSnowCover || !lighting.CommunityShaders() || snowCoverFrame == frameNumber)
            return snowCoverFrame == frameNumber;
        if (snowCoverCheckFrame != frameNumber) {
            snowCoverCheckFrame = frameNumber;
            snowCoverChecks = 0;
            snowCoverDraws = 0;
            snowCoverSeenMask = 0;
        }
        if (confirmedColorPass) {
            if (snowCoverChecks >= 32)
                return false;
            ++snowCoverChecks;
        } else {
            // During Z-prepass (before Observe confirms kMAIN), only sample
            // sparsely so thousands of depth-only draws never exhaust the budget.
            const std::uint32_t n = ++snowCoverDraws;
            if ((n & 63u) != 1u)
                return false;
        }
        ID3D11ShaderResourceView* srvs[9]{};
        context->PSGetShaderResources(38, 9, srvs);
        std::uint32_t mask = 0;
        for (std::size_t i = 0; i < 9; ++i)
            if (srvs[i]) mask |= (1u << i);
        snowCoverSeenMask |= mask;
        if (srvs[0] && srvs[6]) { // t38 SnowAlbedo && t44 SnowMap
            for (std::size_t i = 0; i < snowCoverSrvs.size(); ++i)
                snowCoverSrvs[i].Attach(srvs[i]);
            snowCoverFrame = frameNumber;
            if (!snowCoverCaptureLogged) {
                snowCoverCaptureLogged = true;
                spdlog::info("[SnowCover] captured CS textures frame={} colorChecks={} draws={} mask=0x{:03X}",
                             frameNumber, snowCoverChecks, snowCoverDraws, mask);
            }
            return true;
        }
        for (auto* srv : srvs)
            if (srv) srv->Release();
        if (confirmedColorPass && snowCoverChecks == 32 && !snowCoverMissLogged) {
            snowCoverMissLogged = true;
            spdlog::info("[SnowCover] color-pass probe saw mask=0x{:03X} after 32 checks (draws={}) on frame {}",
                         snowCoverSeenMask, snowCoverDraws, frameNumber);
        }
        return false;
    }
    ActiveCellMask cells, realCells, grassCells, worldMapAllVisible;
    bool worldMapActive{}, worldMapLastLoggedActive{}, worldMapFirstCameraLogged{}, worldMapFailed{};
    unsigned worldMapRejects{};
    std::uint64_t worldMapLastRejectFrame{};
    std::atomic<std::uint64_t> worldMapLoggedModes{};
    std::string flatWorldMapReason;
    ObjectHandoff objectHandoff;
    SpinHandoff spinHandoff;
    std::vector<std::uint32_t> partialCells;
    GrassHandoff grassHandoff;
    NativeGrassSettings nativeGrass;
    NativeGrassBuffer grassBuffer;
    std::vector<GrassHandoff::Cell> attachedCells;
    unsigned lastEarly{}, lastHeld{};
    ObjectHandoff::MismatchCounts lastBaseMismatch{};
    struct {
        std::uint32_t world{}, filter{};
        bool enabled{};
        int x{}, y{};
        FrameHitch::Time next{};
    } walk;
    std::vector<std::uint32_t> liveNativeFormIds;
    std::vector<std::uint32_t> handoffLiveNativeFormIds;
    std::vector<std::uint32_t> liveAllScratch;
    std::vector<std::uint32_t> liveHandoffScratch;
    std::vector<RE::NiPointer<RE::TESObjectREFR>> livePinnedScratch;
    std::uint32_t liveNativeWorldId{};
    std::optional<std::pair<int, int>> liveNativeCenter;
    std::uint8_t liveNativeHandoffMode{};
    std::uint64_t liveNativeLastFrame{};
    std::size_t liveNativeLastCount{static_cast<std::size_t>(-1)};
    viewer::SamePlace samePlace;
    std::uint64_t samePlaceGeneration{};
    std::uint32_t samePlaceWorld{};
    HandoffSuppression handoffSuppressed;
    std::atomic<bool> handoffSuppressActive{};
    std::atomic<std::uint64_t> handoffLoggedSuppressedModes{}, handoffLoggedPassthroughModes{};
    std::uint8_t handoffBuiltMode{};
    std::uint8_t handoffBuiltGrid{};
    std::optional<std::pair<int, int>> handoffCenter;
    std::uint64_t handoffLastBuildFrame{};
    HandoffSuppression whitelistSuppressed;
    std::atomic<bool> whitelistSuppressActive{};
    // The cached snapshot survives End. Permission to suppress a draw does not.
    std::atomic<bool> whitelistFrameActive{};
    std::vector<std::uint32_t> whitelistFormIds;
    std::vector<std::uint32_t> whitelistLiveNativeFormIds;
    std::uint64_t liveNativeVersion{};
    std::uint64_t whitelistVersion{};
    std::uint64_t whitelistFilteredLiveVer{UINT64_MAX};
    std::uint64_t whitelistFilteredWlVer{UINT64_MAX};
    bool whitelistOverlapsLiveNative{};
    whitelist::Options whitelistBuiltOpts{};
    whitelist::BuildStats whitelistStats{};
    whitelist::IncrementalSession whitelistSession;
    std::uint32_t whitelistWorldId{};
    std::uint64_t whitelistSceneGen{};
    int whitelistLastLargeRefRadius{};
    std::uint64_t whitelistLastSpinHash{};
    std::vector<std::uint32_t> whitelistCachedSpins;
    std::uint32_t whitelistCachedSpinsWorldId{};
    std::uint64_t whitelistCachedSpinsSceneGen{};
    std::size_t whitelistCachedSpinsSrcCount{static_cast<std::size_t>(-1)};
    std::optional<std::pair<int, int>> whitelistCenter;
    std::uint64_t whitelistLastBuildFrame{};
    std::uint64_t whitelistLastEventSyncFrame{};
    std::uint64_t whitelistLastValidityFrame{};
    std::uint64_t whitelistGameplayFrame{};
    std::uint64_t whitelistLastTopoCheckFrame{};
    whitelist::ErrorBackoff whitelistErrorBackoff{};
    bool whitelistBuiltEmpty{};
    std::atomic<std::uint64_t> whitelistSuppressedNormalDraws{};
    std::atomic<std::uint64_t> whitelistSuppressedDepthDraws{};
    std::uint64_t whitelistLogStartFrame{};
    std::uint64_t whitelistLogStartNormal{};
    std::uint64_t whitelistLogStartDepth{};
    std::uint64_t whitelistLogStartEarly{};
    std::uint64_t whitelistLogStartAuxSkips{};
    std::uint32_t whitelistPerfFullBuilds{};
    double whitelistPerfFullMsSum{};
    double whitelistPerfFullMsMax{};
    std::uint32_t whitelistPerfIncBuilds{};
    double whitelistPerfIncMsSum{};
    double whitelistPerfIncMsMax{};
    std::uint32_t whitelistPerfValPasses{};
    double whitelistPerfValMsSum{};
    double whitelistPerfValMsMax{};
    struct RawNearShadowCapture {
        ComPtr<ID3D11ShaderResourceView> primarySrv;
        bool isTextureArray{};
        std::uint32_t width{};
        std::uint32_t height{};
        std::uint32_t arraySize{1u};
        std::uint32_t count{};
        std::uint64_t frame{UINT64_MAX};
        std::array<DirectX::XMFLOAT4X4, viewer::NativeNearShadows::kMaxCascades> lightTransform{};
        std::array<std::array<std::int32_t, 4>, viewer::NativeNearShadows::kMaxCascades> port{};
        std::array<float, viewer::NativeNearShadows::kMaxCascades> startSplit{};
        std::array<float, viewer::NativeNearShadows::kMaxCascades> endSplit{};
        std::array<float, viewer::NativeNearShadows::kMaxCascades> orthoWidth{};
        std::array<std::uint32_t, viewer::NativeNearShadows::kMaxCascades> arraySlice{};
        void Clear() noexcept {
            primarySrv.Reset();
            isTextureArray = false;
            width = height = count = 0u;
            arraySize = 1u;
            frame = UINT64_MAX;
        }
    } rawNearShadows;
    bool nearShadowsLogged{};
    bool nearShadowsRejectLogged{};
    ActiveStaticShadowRegistry shadowRegistry;
    shadow::ShadowRebuildDebounce shadowDebounce{};
    std::uint64_t lastShadowCellSeq{};
    std::uint32_t shadowReadbackRetries{};
    PerfWindow perf;
    bool shadowHooksInstalled{}, frustumHookInstalled{}, parabolicHookInstalled{};
    bool shadowScenePublished{}, exteriorFrame{}, shadowFrame{}, inInterior{}, lastDatasetReady{};
    bool mainPassReady{}, exteriorWorldRendered{}, privateFrame{}, privateMain{}, interiorReturn{};
    WorldPassGate worldPass;
    LightingFallback lighting;
    viewer::DeferredPassOwnership deferredPass;
    bool fallbackNotice{}; // Shown once, outdoors
    double terrainCheckMs{};
    unsigned nullExteriorFrames{}, resumedHoldFrames{};
    std::atomic<std::uint64_t> lodLoggedModes{};
    std::optional<std::uint32_t> worldId; // dataset, including while the native grid is in a child
    bool datasetExcludesTrees{};
    std::uint32_t gridWorldId{};
    struct Child {
        const RE::TESWorldSpace* dataset{};
        ActiveCellMask footprint;
    };
    std::unordered_map<std::uint32_t, Child> children;
    const Child* child{};
    bool firstGridDraw{};
    bool childMaskChanged{};
    std::uint32_t lastChildMaskWorld{};
    std::optional<std::pair<int, int>> lastChildMaskCenter;
    std::uint32_t lastChildMaskGridLen{};
    bool lastChildMaskTight{};
    std::chrono::steady_clock::time_point gridStart{};
    std::uint32_t interiorCellId{};
    unsigned season{};
    SeasonSession seasonSession;
    std::string cachedSeasons;
    unsigned seasonScreen{}; // The last loading screen that ended outdoors.
    std::atomic<const RE::NiNode*> lodObjectRoot{};
    std::atomic<const RE::NiNode*> lodTreeRoot{};
    std::atomic<const RE::NiNode*> lodLandRoot{};
    NativeLodTileRegistry nativeLodTiles;
    unsigned borderShapesLogged{};
    std::atomic<bool> objectBlockAttachHooked{};
    std::atomic<std::uint64_t> preservedObjectLodDraws{};
    std::atomic<std::uint64_t> preservedLodLoggedModes{};
    water::ReflectionSuppressionGate reflectionGate;
    std::atomic<bool> reflectionFilterEnabled{};
    std::atomic<bool> reflectionLoggedNoMatch{};
    std::atomic<bool> reflectionLoggedInvalidPlane{};
    std::atomic<bool> reflectionLoggedBadTargets{};
    std::atomic<bool> reflectionLoggedBadCamera{};
    std::atomic<bool> reflectionLoggedSynthViewport{};
    std::uint64_t deferredFogDropLogs{};
    bool beginInstalled{}, endInstalled{}, haveDevice{}, stopped{};
    bool unifiedVisAtStart{}, streamedMatAtStart{}, gpuBvhAtStart{}, compactPoolAtStart{}, bitstreamCompressionAtStart{};
    std::uint32_t gpuBvhMinClustersAtStart{64u};
    bool snanV2FormatAtStart{}, compressedVramPoolAtStart{};
    std::uint32_t decodedCacheMBAtStart{32u};
    std::uint64_t frameNumber{};
    std::array<bool, ShortcutCapture::runtimeKeys.size()> keysDown{};
    bool menuKeyDown{}, compactMenuKeyDown{}, toggleKeyDown{};
    photo::Session photoMode;
    bool ribbonTracePending{}, summaryWritten{};
};
// SKSE hooks live until process exit. Normal shutdown explicitly releases the
// renderer. If Skyrim exits without another frame, never join a worker or
// release engine pins from a global destructor under the Windows loader lock.
Runtime& runtime = *new Runtime{};

// Cell notifications may run outside the render loop. Only renderer callbacks own the snapshot.
std::atomic<bool> lateReady{}, resetPending{}, cellsDirty{true}, liveNativeRefsDirty{true};
std::atomic<bool> whitelistListeningEvents{};
// Heap-allocated so process exit never destroys the mutex under the Windows loader lock.
whitelist::DirtyEventQueue& whitelistEvents = *new whitelist::DirtyEventQueue{};
std::atomic<std::uint64_t> saveGeneration{};
// The SKSE save listener may run while the render thread is changing the profile.
std::atomic<bool> freezeHandoffOnLoad{};
// The renderer can consume resetPending while the old save is still visible.
// Block parent reads until SKSE completes the load, including failed loads.
std::atomic<bool> parentLoadPending{};
std::atomic<bool> shadowImmediateDirty{true};
std::atomic<std::uint64_t> shadowCellEventSeq{0};
std::atomic<DWORD> renderThread{};
DWORD startupThread{};
std::atomic<bool> loadingMenuOpen{};
bool FrameOwner() {
    if (!lateReady.load()) return false;
    const auto* main = RE::Main::GetSingleton();
    // A build with VR moves CommonLib's own main->threadID.
    return diagnostics::OwnsFrame(GetCurrentThreadId(), main ? REL::RelocateMember<std::uint32_t>(main, 0x28, 0x20) : 0, startupThread);
}
bool Transitioning() {
    return parentLoadPending.load() || resetPending.load() || loadingMenuOpen.load();
}
bool IsTransitioningFast() noexcept {
    return parentLoadPending.load(std::memory_order_relaxed) ||
           resetPending.load(std::memory_order_relaxed) ||
           loadingMenuOpen.load(std::memory_order_relaxed);
}

std::atomic<unsigned> drawFilter{};
std::atomic<std::uint64_t> filteredObjects{}, filteredTrees{}, filteredShadowDraws{}, filteredLocalShadowDraws{};
constexpr unsigned objects = 1, trees = 2, mapAllow = 4;
// The SKSE listener reports loads and saves, the renderer asks for the season.
std::mutex seasonLock;
SeasonTracker seasons;
using ForcedSeasonFn = std::uint32_t (*)();
ForcedSeasonFn forcedSeason{};
bool overrideGetter{};
std::atomic<unsigned> loadingScreens{};
// Set by the loader when the build does not match the loaded game.
std::mutex staleLock;
std::string staleBuild;
std::atomic<const char*> staleNotice{};

std::string ReadText(const char* file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
unsigned CalendarMonth() {
    const auto* calendar = RE::Calendar::GetSingleton();
    return calendar ? calendar->GetMonth() : 7u;
}
unsigned CurrentSeason() {
    // Never call another plugin, the game or the filesystem while holding seasonLock.
    const auto month = CalendarMonth();
    const auto forced = forcedSeason ? forcedSeason() : 0u;
    const LockScope breadcrumb("season");
    std::scoped_lock lock(seasonLock);
    seasons.Check(loadingScreens.load(), month);
    if (forcedSeason) seasons.ObserveExport(forced, month, overrideGetter);
    return seasons.Current(month);
}

SeasonPanel PanelSeasonStatus() {
    if (!lateReady.load() || !seasons.Detected()) return {};
    SeasonTracker snapshot;
    {
        std::scoped_lock lock(seasonLock);
        snapshot = seasons;
    }
    const auto month = CalendarMonth();
    const auto& session = runtime.seasonSession;
    const auto world = runtime.worldId.value_or(0);
    return {snapshot.Status(month, session.Displayed(), world, runtime.backend->SeasonFolder(), runtime.cachedSeasons,
                            session.Manual()),
            world ? std::string_view(runtime.cachedSeasons) : std::string_view{}, session.choice,
            session.CanApply(snapshot.Calendar(month), world && !runtime.inInterior)};
}

class CellEvents final : public RE::BSTEventSink<RE::TESCellFullyLoadedEvent>,
                         public RE::BSTEventSink<RE::TESCellAttachDetachEvent>,
                         public RE::BSTEventSink<RE::TESObjectLoadedEvent>,
                         public RE::BSTEventSink<RE::TESActivateEvent>,
                         public RE::BSTEventSink<RE::MenuOpenCloseEvent> {
  public:
    RE::BSEventNotifyControl ProcessEvent(const RE::MenuOpenCloseEvent* event,
                                          RE::BSTEventSource<RE::MenuOpenCloseEvent>*) override {
        if (event && event->menuName == RE::LoadingMenu::MENU_NAME) {
            loadingMenuOpen.store(event->opening);
            if (event->opening) {
                if (runtime.activeAtStart) activecell::Invalidate();
                ++loadingScreens;
                diagnostics::Loading(true);
                drawFilter.store(0);
                cellsDirty.store(true);
                liveNativeRefsDirty.store(true);
                if (whitelistListeningEvents.load(std::memory_order_relaxed)) whitelistEvents.MarkImmediateFullRebuild();
                shadowImmediateDirty.store(true, std::memory_order_release);
            }
        }
        // The next owner frame confirms the current pause state before rearming.
        if (event && event->opening)
            if (auto* ui = RE::UI::GetSingleton(); ui && ui->GameIsPaused()) diagnostics::Pause(true);
        return RE::BSEventNotifyControl::kContinue;
    }
    RE::BSEventNotifyControl ProcessEvent(const RE::TESActivateEvent* event,
                                          RE::BSTEventSource<RE::TESActivateEvent>*) override {
        const auto* tes = RE::TES::GetSingleton();
        if (event && tes && tes->interiorCell && event->actionRef && event->actionRef->IsPlayerRef() &&
            event->objectActivated && event->objectActivated->extraList.HasType(RE::ExtraDataType::kTeleport)) {
            const auto month = CalendarMonth();
            std::scoped_lock lock(seasonLock);
            seasons.Check(loadingScreens.load(), month);
        }
        return RE::BSEventNotifyControl::kContinue;
    }
    RE::BSEventNotifyControl ProcessEvent(const RE::TESCellFullyLoadedEvent* ev,
                                          RE::BSTEventSource<RE::TESCellFullyLoadedEvent>*) override {
        if (runtime.activeAtStart) activecell::Invalidate();
        cellsDirty.store(true);
        liveNativeRefsDirty.store(true, std::memory_order_relaxed);
        if (whitelistListeningEvents.load(std::memory_order_relaxed)) {
            whitelistEvents.MarkCellDirty((ev && ev->cell) ? ev->cell->GetFormID() : 0u);
        }
        shadowCellEventSeq.fetch_add(1u, std::memory_order_release);
        return RE::BSEventNotifyControl::kContinue;
    }
    RE::BSEventNotifyControl ProcessEvent(const RE::TESCellAttachDetachEvent* ev,
                                          RE::BSTEventSource<RE::TESCellAttachDetachEvent>*) override {
        // This event is per reference. A partial change breaks continuity
        // without requiring a full discovery pass over the attached grid.
        if (runtime.activeAtStart && ev && !ev->attached) activecell::Invalidate(false);
        cellsDirty.store(true);
        liveNativeRefsDirty.store(true, std::memory_order_relaxed);
        if (whitelistListeningEvents.load(std::memory_order_relaxed) && ev && ev->reference) {
            auto& ref = *ev->reference;
            // Lock-free pre-filter: only static references can ever enter ActiveCellWhitelist.
            if (ref.Is(RE::FormType::Reference) && !ref.IsActor() && !ref.IsDynamicForm()) {
                auto* base = ref.GetBaseObject();
                if (!base || base->Is(RE::FormType::Static)) {
                    whitelistEvents.MarkRefEvent(ref.GetFormID(), ev->attached);
                }
            }
        }
        shadowCellEventSeq.fetch_add(1u, std::memory_order_release);
        return RE::BSEventNotifyControl::kContinue;
    }
    RE::BSEventNotifyControl ProcessEvent(const RE::TESObjectLoadedEvent* ev,
                                          RE::BSTEventSource<RE::TESObjectLoadedEvent>*) override {
        if (runtime.activeAtStart && ev && !ev->loaded) activecell::Invalidate(false);
        if (ev && ev->formID) {
            liveNativeRefsDirty.store(true, std::memory_order_relaxed);
            if (whitelistListeningEvents.load(std::memory_order_relaxed)) {
                whitelistEvents.MarkRefEvent(ev->formID, ev->loaded);
            }
        }
        return RE::BSEventNotifyControl::kContinue;
    }
} events;

void ReadConfig(bool reloadExternalPresets = false) {
    if (auto config = Config::Load(runtime.startup.ini, runtime.startup.own, runtime.startup.environment)) {
        if (REL::Module::IsVR()) config->RestrictToStereoSurfaces();
        if (!runtime.passive.has_value()) {
            runtime.passive = config->benchmarkReferenceOnly;
            runtime.activeAtStart = config->activeCellStaticNanite;
        }
        if (runtime.activeAtStart != config->activeCellStaticNanite) {
            spdlog::warn("[ActiveSubmission] ActiveCellStaticNanite is fixed at startup. Restart to change it.");
            config->activeCellStaticNanite = runtime.activeAtStart;
        }
        if (*runtime.passive != config->benchmarkReferenceOnly)
            spdlog::warn("[Bench] BenchmarkReferenceOnly is fixed at startup. Restart to change it.");
        config->LockBenchmarkMode(*runtime.passive);
        if (runtime.haveDevice && (config->compactWorkBuffers != runtime.settings.compactWorkBuffers ||
                                   config->doubleTriangleCapacity != runtime.settings.doubleTriangleCapacity)) {
            spdlog::warn("[WorkBuffers] Index windows and triangle capacity are fixed at device creation. Restart to change them.");
            config->compactWorkBuffers = runtime.settings.compactWorkBuffers;
            config->doubleTriangleCapacity = runtime.settings.doubleTriangleCapacity;
        }
        if (runtime.haveDevice && config->unifiedVisBuffer && !runtime.unifiedVisAtStart) {
            spdlog::warn("[UnifiedVisBuffer] UnifiedVisBuffer must be enabled at startup to compile its shaders. Restart to enable it.");
            config->unifiedVisBuffer = false;
        }
        if (runtime.haveDevice && config->streamedMaterials && !runtime.streamedMatAtStart) {
            spdlog::warn("[StreamedMaterials] StreamedMaterials must be enabled at startup to compile its shaders and mount VFS. Restart to enable it.");
            config->streamedMaterials = false;
        }
        if (runtime.haveDevice && (config->materialStreamPoolMB != runtime.settings.materialStreamPoolMB ||
                                   config->materialStreamBudgetMBPerFrame != runtime.settings.materialStreamBudgetMBPerFrame)) {
            spdlog::warn("[StreamedMaterials] MaterialStreamPoolMB and MaterialStreamBudgetMBPerFrame are fixed at device creation. Restart to change them.");
            config->materialStreamPoolMB = runtime.settings.materialStreamPoolMB;
            config->materialStreamBudgetMBPerFrame = runtime.settings.materialStreamBudgetMBPerFrame;
        }
        if (runtime.haveDevice && config->gpuBvhCull && !runtime.gpuBvhAtStart) {
            spdlog::warn("[Milestone3] GpuBvhCull must be enabled at startup to compile its shaders and build BVH buffers. Restart to enable it.");
            config->gpuBvhCull = false;
        }
        if (runtime.haveDevice && runtime.gpuBvhAtStart && config->gpuBvhMinClusters < runtime.gpuBvhMinClustersAtStart) {
            spdlog::warn("[Milestone3] GpuBvhMinClusters cannot be lowered below startup threshold ({}) without restart; clamping.",
                         runtime.gpuBvhMinClustersAtStart);
            config->gpuBvhMinClusters = runtime.gpuBvhMinClustersAtStart;
        }
        if (runtime.haveDevice && config->compactStreamingPool != runtime.compactPoolAtStart) {
            spdlog::warn("[Milestone3] CompactStreamingPool is fixed at device creation. Restart to change it.");
            config->compactStreamingPool = runtime.compactPoolAtStart;
        }
        if (runtime.haveDevice && config->naniteBitstreamCompression != runtime.bitstreamCompressionAtStart) {
            spdlog::warn("[BitstreamCompression] NaniteBitstreamCompression is fixed at device creation. Restart to change it.");
            config->naniteBitstreamCompression = runtime.bitstreamCompressionAtStart;
        }
        if (runtime.haveDevice && config->snanV2Format != runtime.snanV2FormatAtStart) {
            spdlog::warn("[SnanV2Format] SnanV2Format is fixed at device creation. Restart to change it.");
            config->snanV2Format = runtime.snanV2FormatAtStart;
        }
        if (runtime.haveDevice && (config->compressedVramPool != runtime.compressedVramPoolAtStart ||
                                   config->decodedCacheMB != runtime.decodedCacheMBAtStart)) {
            spdlog::warn("[CompressedVramPool] CompressedVramPool and DecodedCacheMB are fixed at device creation. Restart to change them.");
            config->compressedVramPool = runtime.compressedVramPoolAtStart;
            config->decodedCacheMB = runtime.decodedCacheMBAtStart;
        }
        const bool oldUsesDag = runtime.settings.naniteShadowLod ||
                                runtime.settings.naniteShadowSwRaster ||
                                runtime.settings.naniteVsmPageCache ||
                                runtime.settings.multiViewCull;
        const bool newUsesDag = config->naniteShadowLod ||
                                config->naniteShadowSwRaster ||
                                config->naniteVsmPageCache ||
                                config->multiViewCull;
        const bool shadowSceneChanged =
            config->enableShadowCascadeBatching != runtime.settings.enableShadowCascadeBatching ||
            config->enablePointSpotShadowBatching != runtime.settings.enablePointSpotShadowBatching ||
            config->shadowBatchIncludeTrees != runtime.settings.shadowBatchIncludeTrees ||
            config->shadowBatchIncludeAlphaTest != runtime.settings.shadowBatchIncludeAlphaTest ||
            (oldUsesDag != newUsesDag);
        const bool shadowModeChanged =
            config->naniteShadowLod != runtime.settings.naniteShadowLod ||
            config->naniteShadowSwRaster != runtime.settings.naniteShadowSwRaster ||
            config->naniteVsmPageCache != runtime.settings.naniteVsmPageCache ||
            config->multiViewCull != runtime.settings.multiViewCull;
        if (shadowSceneChanged) {
            shadowImmediateDirty.store(true, std::memory_order_release);
            runtime.perf.Reset(filteredShadowDraws.load(std::memory_order_relaxed),
                               filteredLocalShadowDraws.load(std::memory_order_relaxed));
        } else if (shadowModeChanged) {
            runtime.perf.Reset(filteredShadowDraws.load(std::memory_order_relaxed),
                               filteredLocalShadowDraws.load(std::memory_order_relaxed));
        }
        if ((shadowSceneChanged || shadowModeChanged) && runtime.haveDevice && runtime.backend) {
            runtime.backend->OnShadowModeChanged(newUsesDag, config->naniteShadowSwRaster,
                                                 config->naniteVsmPageCache, config->multiViewCull);
        }
        const bool wasEnabled = runtime.settings.enabled;
        if (lateReady.load() && config->virtualTerrain && !terrain::Installed()) {
            spdlog::warn("[VirtualTerrain] enable at startup to install the distant land callback");
            config->virtualTerrain = false;
        }
        if (runtime.settings.virtualTerrain && !config->virtualTerrain) terrain::Reset();
        const bool fogPolicyChanged =
            config->enabled != runtime.settings.enabled ||
            config->matchImageFog != runtime.settings.matchImageFog ||
            config->repairWaterHorizon != runtime.settings.repairWaterHorizon ||
            config->syncMainCopies != runtime.settings.syncMainCopies ||
            config->enbLighting != runtime.settings.enbLighting ||
            config->groundShadows != runtime.settings.groundShadows ||
            config->distantRenderScale != runtime.settings.distantRenderScale ||
            config->enableReverseZ != runtime.settings.enableReverseZ;
        const bool tightCityChanged =
            config->tightCityExteriorFootprint != runtime.settings.tightCityExteriorFootprint;
        const bool parityFeatureChanged =
            config->softwareRaster != runtime.settings.softwareRaster ||
            config->softwareRasterMasked != runtime.settings.softwareRasterMasked ||
            config->forceSm5Raster != runtime.settings.forceSm5Raster ||
            config->unifiedVisBuffer != runtime.settings.unifiedVisBuffer ||
            config->streamedMaterials != runtime.settings.streamedMaterials ||
            config->gpuBvhCull != runtime.settings.gpuBvhCull ||
            config->gpuBvhMinClusters != runtime.settings.gpuBvhMinClusters ||
            config->compactStreamingPool != runtime.settings.compactStreamingPool ||
            config->naniteBitstreamCompression != runtime.settings.naniteBitstreamCompression ||
            config->naniteShadowErrorTexels != runtime.settings.naniteShadowErrorTexels ||
            shadowSceneChanged || shadowModeChanged;
        runtime.perf.benchmark.Interrupt();
        runtime.settings = *config;
        if (tightCityChanged) cellsDirty.store(true, std::memory_order_relaxed);
        if (runtime.haveDevice && runtime.backend && (parityFeatureChanged || reloadExternalPresets)) {
            runtime.backend->OnConfigReloaded(runtime.settings, runtime.frameNumber);
        }
        SettingsPanel::KeepKeys({config->menuKey, config->compactMenuKey, config->toggleKey});
        runtime.reflectionGate.Reset();
        freezeHandoffOnLoad.store(photo::FreezeOnLoad(runtime.settings));
        if (!config->enabled || config->benchmarkReferenceOnly || !wasEnabled)
            runtime.photoMode.Reset();
        runtime.enb.Configure(*config, !fogPolicyChanged, reloadExternalPresets);
        runtime.lighting.Retry();
        if (fogPolicyChanged) verifiedFog = {};
        shadowMaskFrame = UINT64_MAX;
        runtime.ribbonTracePending = config->ribbonProbe != RibbonProbe::Off;
    } else
        spdlog::warn("Unable to load {}. Keeping current settings.", autocook::Utf8(runtime.startup.ini));
}
void ToggleRenderer() {
    if (runtime.settings.benchmarkReferenceOnly) return;
    runtime.settings.enabled = !runtime.settings.enabled;
    freezeHandoffOnLoad.store(photo::FreezeOnLoad(runtime.settings));
    runtime.photoMode.Reset();
    spdlog::info("[Hotkey] frame {} renderer -> {}", runtime.frameNumber,
                 runtime.settings.enabled ? "enabled" : "disabled");
    RE::SendHUDMessage::ShowHUDMessage(runtime.settings.enabled ? runtime.settings.stereo ? "SkyrimNanite enabled" : "SkyrimNanite enabled - see Photo mode for status"
                                                                : "SkyrimNanite disabled");
}
// Writes the player's choices next to the builds, outside the mod folders, and applies them.
void SaveChoices(const SettingsPanel::Result& result) {
    const auto& file = runtime.startup.own;
    if (file.empty()) return;
    if (!Config::Save(file, result.changes, result.reset)) {
        spdlog::warn("[Panel] Cannot write {}", autocook::Utf8(file.filename()));
        return;
    }
    for (const auto& change : result.changes) spdlog::info("[Panel] {} = {}", change.key, change.value);
    const bool enabled = runtime.settings.enabled;
    const auto debugMode = runtime.settings.debugMode;
    ReadConfig(false);
    // Preserve the session switches when saving unrelated choices.
    runtime.settings.enabled = enabled;
    if (!result.reset) runtime.settings.debugMode = debugMode;
    freezeHandoffOnLoad.store(photo::FreezeOnLoad(runtime.settings));
}
const std::string& NativeLightingError() {
    static const std::string none;
    const auto* backend = dynamic_cast<const NaniteRuntimeBackend*>(runtime.backend.get());
    return backend ? backend->NativeLightingError() : none;
}
// Before each frame's traversal. The log and the player hear about a missing lighting once.
void UpdateLighting(bool outdoors) {
    runtime.lighting.Update(runtime.settings, runtime.backend->NativeLightingLoaded());
    if (!runtime.haveDevice || !runtime.settings.enabled) return;
    if (const auto reason = runtime.lighting.TakeReport(); reason != LightingFallback::Reason::None) {
        std::array<wchar_t, 1024> path{};
        ::GetModuleFileNameW(::GetModuleHandleW(L"CommunityShaders.dll"), path.data(), static_cast<DWORD>(path.size() - 1));
        const auto version = REL::GetFileVersion(path.data());
        spdlog::warn("[NativeLighting] frame {} keeps the game's own distance. {} (Community Shaders {}, {})", runtime.frameNumber,
                     LightingFallback::Describe(reason, NativeLightingError()), version ? version->string(".") : "of unknown version",
                     diagnostics::RedactProfiles(autocook::Utf8(path.data())));
        runtime.fallbackNotice = true;
    }
    if (outdoors && runtime.lighting.Current() != LightingFallback::Reason::None && std::exchange(runtime.fallbackNotice, false)) {
        const auto keys = runtime.settings.MenuKeys();
        RE::SendHUDMessage::ShowHUDMessage(std::format("SkyrimNanite: showing the game's own distance. {} says why.",
                                                       keys.empty() ? "SkyrimNanite.log" : keys).c_str());
    }
}
std::string SafeProfileId() {
    if (!runtime.startup.profileId.empty()) return runtime.startup.profileId;
    try {
        return autocook::Utf8(runtime.startup.profile.filename());
    } catch (...) {
        return {};
    }
}
std::size_t ActiveSeasonCount() {
    std::size_t seasonCount = 0;
    const auto seasonPanel = PanelSeasonStatus();
    for (unsigned s : {SeasonTracker::Winter, SeasonTracker::Spring, SeasonTracker::Summer, SeasonTracker::Autumn})
        if (SeasonSession::Available(s, seasonPanel.cached)) ++seasonCount;
    return seasonCount;
}
void QueueCacheInventoryRefresh(bool liveCookRunning) {
    if (!runtime.startup.automatic || runtime.startup.profile.empty()) return;
    runtime.cacheWorker.RequestRefresh(runtime.startup.profile, runtime.startup.cache,
                                       runtime.startup.ini, runtime.startup.own,
                                       SafeProfileId(), liveCookRunning, ActiveSeasonCount());
}
void DrawPanel() {
    if (!runtime.haveDevice || runtime.stopped) {
        runtime.preview = {};
        runtime.panelWasOpen = false;
        runtime.cacheStorageWasOpen = false;
        return;
    }
    const auto liveCookStatus = runtime.liveCook.Snapshot();
    const bool panelOpen = SettingsPanel::Open();
    if (!panelOpen) {
        runtime.preview = {};
        runtime.panelWasOpen = false;
        runtime.cacheStorageWasOpen = false;
        runtime.liveCookWasRunning = liveCookStatus.running;
        if (liveCookStatus.toast.empty()) return;
        auto* renderer = Renderer::GetSingleton();
        auto* target = renderer ? reinterpret_cast<ID3D11RenderTargetView*>(
                                      renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kFRAMEBUFFER].RTV) : nullptr;
        if (!target) return;
        D3D11StateGuard guard(runtime.pass);
        if (!guard) return;
        SettingsPanel::DrawToast(runtime.device.Get(), runtime.context.Get(), target, liveCookStatus.toast);
        return;
    }
    if (!runtime.panelWasOpen)
        runtime.cacheWorker.ClearMessage();
    const auto cacheSnap = runtime.cacheWorker.Snapshot();
    auto* renderer = Renderer::GetSingleton();
    auto* target = renderer ? reinterpret_cast<ID3D11RenderTargetView*>(
                                  renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kFRAMEBUFFER].RTV) : nullptr;
    if (!target) return;
    SettingsPanel::Result result;
    {
        std::string stale;
        {
            const LockScope breadcrumb("stale");
            const std::scoped_lock lock(staleLock);
            stale = staleBuild;
        }
        D3D11StateGuard guard(runtime.pass);
        if (!guard) return;
        result = SettingsPanel::Draw(runtime.device.Get(), runtime.context.Get(), target,
                                     {runtime.FrameSettings(), runtime.startup, runtime.backend->IsDatasetReady(), runtime.rebuildAsked,
                                      runtime.groundNoise.Available(), runtime.groundShadowsAtStart, std::move(stale),
                                      runtime.backend->MainRasterStatus(),
                                      LightingFallback::Describe(runtime.lighting.Current(), NativeLightingError()),
                                      runtime.ngioWarning, runtime.flatWorldMapReason, &runtime.visitCandidates, liveCookStatus,
                                      PanelSeasonStatus(),
                                      runtime.worldId.value_or(0) ? runtime.backend->SeasonNotice() : std::string_view{},
                                      cacheSnap.inventory.get(), cacheSnap.busy, cacheSnap.cleaning,
                                      cacheSnap.message});
    }
    const bool liveCookFlipped = runtime.liveCookWasRunning != liveCookStatus.running;
    runtime.panelWasOpen = true;
    runtime.liveCookWasRunning = liveCookStatus.running;
    runtime.preview = result.preview;
    if (result.seasonAction) runtime.seasonSession.pending = result.seasonAction;
    if (result.toggle) ToggleRenderer();
    bool cacheSettingsChanged = false;
    if (result.reset || !result.changes.empty()) {
        SaveChoices(result);
        runtime.inGameCookEnabled = autocook::Settings::Load(runtime.startup.ini, runtime.startup.own).inGameCook;
        cacheSettingsChanged = result.reset || std::ranges::any_of(result.changes, [](const auto& c) {
            return c.section && std::string_view(c.section) == "Cache";
        });
    }
    const bool openedCacheSection = result.cacheStorageOpen && !runtime.cacheStorageWasOpen;
    runtime.cacheStorageWasOpen = result.cacheStorageOpen;
    if (result.refreshCacheStorage) {
        runtime.cacheWorker.ClearMessage();
        QueueCacheInventoryRefresh(liveCookStatus.running);
    } else if (result.cacheStorageOpen && (openedCacheSection || liveCookFlipped || cacheSettingsChanged)) {
        QueueCacheInventoryRefresh(liveCookStatus.running);
    }
    if (result.cleanStaleCache) {
        if (runtime.liveCook.Running()) {
            runtime.cacheWorker.SetMessage("Refused: an in-game cache build is currently running.");
        } else {
            (void)runtime.cacheWorker.RequestClean(
                runtime.startup.profile, runtime.startup.cache, runtime.startup.ini, runtime.startup.own,
                SafeProfileId(), std::move(result.cleanStaleCache->names),
                result.cleanStaleCache->snapshotToken, false, ActiveSeasonCount());
        }
    }
    if (result.cookWorldNow) {
        if (runtime.cacheWorker.Cleaning()) {
            runtime.cacheWorker.SetMessage("Wait for cache cleanup to finish before starting a background build.");
        } else {
            const auto chosen = *result.cookWorldNow;
            runtime.liveCook.Start(runtime.startup, chosen);
            std::erase_if(runtime.visitCandidates, [&](const auto& c) { return c.SameWorld(chosen); });
        }
    }
    if (result.queueWorldNext) {
        const auto chosen = *result.queueWorldNext;
        if (!autocook::QueueVisit(runtime.startup.profile, chosen))
            spdlog::warn("[Panel] Could not queue visit to {}", chosen.editor);
        std::erase_if(runtime.visitCandidates, [&](const auto& c) { return c.SameWorld(chosen); });
    }
    if (result.debugMode) {
        runtime.settings.debugMode = *result.debugMode;
        freezeHandoffOnLoad.store(photo::FreezeOnLoad(runtime.settings));
        spdlog::info("[Panel] DebugMode = {}", *result.debugMode);
    }
    try {
        if (result.rebuild) {
            autocook::RequestRebuild(runtime.startup.profile, "You asked for a new build");
            runtime.rebuildAsked = true;
        } else if (result.keepBuild) {
            autocook::ClearRequests(runtime.startup.profile);
            runtime.rebuildAsked = false;
        }
    } catch (const std::exception& e) {
        spdlog::warn("[Panel] {}", e.what());
    }
}
thread_local bool tlsAuxWorldPass{};
bool PollHotkeys() {
    static constexpr auto kHotkeyVks = ShortcutCapture::runtimeKeys;
    auto down = [](int key) { return (::GetAsyncKeyState(key) & 0x8000) != 0; };
    DWORD pid{};
    ::GetWindowThreadProcessId(::GetForegroundWindow(), &pid);
    const bool chord = down(VK_CONTROL) && down(VK_SHIFT);
    const bool foreground = pid == ::GetCurrentProcessId();
    const bool blocked = SettingsPanel::BlockShortcuts(foreground, down(VK_CONTROL), down(VK_SHIFT), down(VK_MENU));
    const auto pressedNow = [&](const Hotkey& key, bool& held) { return key.Pressed(down, held) && foreground && !blocked; };
    const bool homeKey = pressedNow(runtime.settings.menuKey, runtime.menuKeyDown);
    const bool compactKey = pressedNow(runtime.settings.compactMenuKey, runtime.compactMenuKeyDown);
    const bool menuKey = runtime.inputInstalled && runtime.presentInstalled && (homeKey || compactKey);
    if (homeKey) SettingsPanel::NoteKeyTriggered(0);
    if (compactKey) SettingsPanel::NoteKeyTriggered(1);
    if (menuKey) SettingsPanel::Toggle();
    const bool toggleKey = pressedNow(runtime.settings.toggleKey, runtime.toggleKeyDown);
    if (toggleKey) {
        SettingsPanel::NoteKeyTriggered(2);
        ToggleRenderer();
    }
    const bool accept = foreground && !blocked && !menuKey && !toggleKey && (!runtime.settings.hotkeysRequireCtrlShift || chord);
    for (unsigned i = 0; i < runtime.keysDown.size(); ++i) {
        const bool pressed = down(kHotkeyVks[i]);
        if (!std::exchange(runtime.keysDown[i], pressed) && pressed && accept) {
            if (i == 0) {
                // Without modifiers only if the INI asks for it. The chord is ToggleKey above.
                if (!chord) ToggleRenderer();
            } else if (runtime.settings.stereo && i != 2) {
                // Debug views and photo mode draw one image across both eyes.
            } else if (i == 1) {
                runtime.settings.debugMode = (runtime.settings.debugMode + 1) % Config::debugModeCount;
                freezeHandoffOnLoad.store(photo::FreezeOnLoad(runtime.settings));
                spdlog::info("[Hotkey] frame {} F10 -> debug mode {}", runtime.frameNumber, runtime.settings.debugMode);
                RE::SendHUDMessage::ShowHUDMessage(
                    std::format("SkyrimNanite debug mode {}", runtime.settings.debugMode).c_str());
            } else if (i == 2) {
                spdlog::info("[Hotkey] frame {} F8 -> reload INI", runtime.frameNumber);
                ReadConfig(true);
                auto* hotkeyUi = RE::UI::GetSingleton();
                const bool consoleOpen = hotkeyUi && hotkeyUi->IsMenuOpen(RE::Console::MENU_NAME);
                const bool msgboxOpen = hotkeyUi && hotkeyUi->IsMenuOpen(RE::MessageBoxMenu::MENU_NAME);
                spdlog::info("[Hotkey] active settings enabled={} distantFX={} waterRepair={} terrainShadows={} "
                             "syncMainCopies={} preserveNativeDepthTies={} wideDetail={} predictiveStreaming={} "
                             "sw={} swMasked={} unifiedVis={} streamMat={} gpuBvh={} gpuBvhMinClusters={} compactPool={} bitstream={} "
                             "shBatch={} shLod={} shErr={:.2f} shSw={} shVsm={} shMv={} wl={} wlEarly={} wlNear={} wlScope={} "
                             "wlEnv={} wlRing={} wl2Sided={} wlCensus={} objBright={:.2f} objSat={:.2f} tightCity={} console={} msgbox={}",
                             runtime.settings.enabled, runtime.settings.enableDistantFx,
                             runtime.settings.repairWaterHorizon, runtime.settings.terrainShadows,
                             runtime.settings.syncMainCopies, runtime.settings.preserveNativeDepthTies,
                             runtime.settings.wideDetail, runtime.settings.predictiveStreaming,
                             runtime.settings.softwareRaster, runtime.settings.softwareRasterMasked,
                             runtime.settings.unifiedVisBuffer, runtime.settings.streamedMaterials,
                             runtime.settings.gpuBvhCull, runtime.settings.gpuBvhMinClusters,
                             runtime.settings.compactStreamingPool, runtime.settings.naniteBitstreamCompression,
                             runtime.settings.enableShadowCascadeBatching, runtime.settings.naniteShadowLod,
                             runtime.settings.naniteShadowErrorTexels, runtime.settings.naniteShadowSwRaster,
                             runtime.settings.naniteVsmPageCache, runtime.settings.multiViewCull,
                             runtime.settings.activeCellWhitelist, runtime.settings.activeCellEarlySuppress,
                             runtime.settings.activeCellNearShadows, runtime.settings.activeCellWhitelistScope,
                             runtime.settings.activeCellWhitelistAllowEnvMap, runtime.settings.activeCellWhitelistMinRing,
                             runtime.settings.activeCellWhitelistAllowTwoSided,
                             runtime.settings.activeCellWhitelistCensus,
                             runtime.settings.objectBrightness, runtime.settings.objectSaturation,
                             runtime.settings.tightCityExteriorFootprint, consoleOpen, msgboxOpen);
                if (runtime.backend) {
                    spdlog::info("[Hotkey] [FeatureState] {}",
                                 runtime.backend->DescribeFeatureState(runtime.settings, runtime.frameNumber).Format());
                }
                if (runtime.settings.debugMode)
                    spdlog::info("[Hotkey] view={} split={} featherPx={} sweep={} softwareRaster={}", runtime.settings.debugMode,
                                 runtime.settings.debugSplit, runtime.settings.debugSplitFeatherPx,
                                 runtime.settings.debugSplitSweep, runtime.settings.softwareRaster);
                if (runtime.backend)
                    runtime.backend->RequestShaderReload();
                if (auto logger = spdlog::default_logger()) logger->flush();
            } else if (chord) {
                static constexpr std::array actions{photo::Command::ToggleGeometry, photo::Command::Capture,
                                                     photo::Command::ToggleNeedles, photo::Command::ToggleSources,
                                                     photo::Command::ToggleDetail, photo::Command::ToggleHandoff};
                static_assert(actions.size() + 3 == kHotkeyVks.size());
                photo::Request(actions[i - 3]);
            }
        }
    }
    return foreground;
}

RE::TESWorldSpace* Exterior() {
    auto* tes = RE::TES::GetSingleton();
    return tes && !tes->interiorCell ? tes->GetRuntimeData2().worldSpace : nullptr;
}
// Match TESWorldSpace::GetTerrainManager, including when a child has its own
// dataset. Never follow a malformed plugin cycle indefinitely.
bool MatchesTerrain(const RE::TESWorldSpace* world, const Manager* mgr) {
    for (unsigned depth = 0; depth < 16; ++depth) {
        if (!world->parentWorld || !world->parentUseFlags.any(RE::TESWorldSpace::ParentUseFlag::kUseLODData))
            return mgr == world->terrainManager;
        world = world->parentWorld;
    }
    return false;
}

// The generated fans are initially disabled and may move between the
// persistent and sky cells. Index their authored placements once, before
// save loading. Do not walk the form table or either cell on every frame.
void IndexDynamicLod(RE::TESDataHandler& data) {
    auto* backend = dynamic_cast<NaniteRuntimeBackend*>(runtime.backend.get());
    if (!backend) return;
    const auto plugin = [&](const char* name) {
        const auto* file = data.LookupLoadedModByName(name);
        return file ? file : data.LookupLoadedLightModByName(name);
    };
    const auto* esp = plugin("DynDOLOD.esp");
    const auto* esm = plugin("DynDOLOD.esm");
    if (!esp && !esm) return;
    std::vector<RE::NiPointer<RE::TESObjectREFR>> pinned;
    {
        auto [forms, lock] = RE::TESForm::GetAllForms();
        if (!forms) return;
        RE::BSReadLockGuard guard(lock.get());
        for (const auto& [id, form] : *forms) {
            if ((!esp || !esp->IsFormInMod(id)) && (!esm || !esm->IsFormInMod(id))) continue;
            constexpr std::uint32_t persistentFullLod = 0x400u | 0x10000u;
            if (!form || (form->GetFormFlags() & persistentFullLod) != persistentFullLod) continue;
            auto* ref = form->As<RE::TESObjectREFR>();
            const auto* base = ref ? ref->GetBaseObject() : nullptr;
            if (base && base->Is(RE::FormType::MovableStatic)) pinned.emplace_back(ref);
        }
    }
    std::vector<DynamicLodPlacement> placements;
    for (const auto& ref : pinned) {
        const auto* world = ref->GetWorldspace();
        if (!world || ref->IsDeleted()) continue;
        const auto p = ref->GetPosition(), a = ref->GetAngle();
        const float pos[]{p.x, p.y, p.z}, rot[]{a.x, a.y, a.z};
        placements.push_back({world->GetFormID(), ref->GetFormID(), viewer::MakeSkyrimRefTransform(pos, rot, ref->GetScale())});
    }
    spdlog::info("[LiveRefs] indexed {} DynDOLOD FullLOD movable statics", placements.size());
    backend->SetDynamicLod(std::move(placements));
}

ChildCellEvidence GatherChildCellEvidence(const RE::TESObjectCELL* cell) {
    ChildCellEvidence ev{};
    if (!cell) return ev;
    const auto& d = cell->GetRuntimeData();
    ev.hasLand = d.cellLand != nullptr;
    ev.hasNavMesh = d.navMeshes != nullptr;
    ev.hasTempData = cell->cellFlags.any(RE::TESObjectCELL::Flag::kHasTempData);
    if (const auto* files = cell->sourceFiles.array; files && !files->empty()) {
        ev.hasSourceFiles = true;
        for (const auto* f : *files) {
            if (!f) {
                ev.hasNonGeneratedSource = true;
                continue;
            }
            const auto name = f->GetFilename();
            if (IsGeneratedLodPluginName(name)) {
                ev.hasGeneratedSource = true;
                if (IsDynDolodPluginName(name)) ev.hasDynDolodSource = true;
            } else {
                ev.hasNonGeneratedSource = true;
            }
        }
    }
    const auto inspectRef = [&](const RE::TESObjectREFR* ref) {
        if (!ref || ref->IsDeleted()) return;
        // Ignore runtime-created dynamic refs (0xFF) and actors so the player or NPCs
        // crossing an empty placeholder cell never flip the cell's mask.
        if ((ref->GetFormID() >> 24) == 0xFFu || ref->Is(RE::FormType::ActorCharacter)) return;
        if (const auto* base = ref->GetBaseObject();
            base && (base->Is(RE::FormType::NPC) || base->Is(RE::FormType::LeveledNPC)))
            return;
        const auto* owner = ref->GetFile(0);
        if (!owner || !IsGeneratedLodPluginName(owner->GetFilename()))
            ev.hasNonGeneratedRefs = true;
        else
            ev.hasGeneratedRefs = true;
    };
    for (const auto& ref : d.references) inspectRef(ref.get());
    for (const auto* ref : d.objectList) inspectRef(ref);
    return ev;
}

void IndexChildren(RE::TESDataHandler& data) {
    using World = RE::TESWorldSpace;
    const auto parent = [](const World& w) -> const World* {
        if (w.parentUseFlags.any(World::ParentUseFlag::kUseLODData)) return w.parentWorld;
        if (UsesMarkarthExterior(w.GetFormID(), w.parentWorld ? w.parentWorld->GetFormID() : 0,
                                 w.parentUseFlags.underlying(), w.flags.any(World::Flag::kSmallWorld))) {
            // Require an authored cell at Markarth's actual location even
            // when the winning map override has removed the parent link.
            for (const auto& [key, cell] : w.cellMap)
                if (cell && key.x == -43 && key.y == 1 && cell->GetRuntimeData().worldSpace == &w)
                    return RE::TESForm::LookupByID<World>(0x3c);
        }
        return nullptr;
    };
    std::unordered_map<std::uint32_t, bool> caches;
    const auto cooked = [&](std::uint32_t id) {
        const auto [it, added] = caches.try_emplace(id);
        if (added) it->second = runtime.backend->HasWorld(id);
        return it->second;
    };
    // Snapshot file-backed cells once at DataLoaded. Runtime-created empty
    // grid cells must not leave holes along the player's route.
    for (auto* w : data.GetFormArray<World>()) {
        if (!w || !parent(*w)) continue;
        const auto* dataset = LodDataset(w, parent, cooked);
        if (dataset == w) continue;
        auto& child = runtime.children[w->GetFormID()];
        child.dataset = dataset;
        ChildFootprintBuilder builder;
        builder.Reset(dataset->GetFormID());
        for (const auto& [key, cell] : w->cellMap) {
            if (!cell || cell->GetRuntimeData().worldSpace != w) continue;
            builder.Add(key.x, key.y, GatherChildCellEvidence(cell));
        }
        child.footprint = builder.Finalize(w->GetFormID(), runtime.perf.generatedMask);
        const auto& stats = builder.stats;
        spdlog::info("[ParentLOD] grid={:08X} dataset={:08X} footprint={}/{} "
                     "(core={} navm={} authoredRefs={} authoredTemp={} shared={} genOnly={} fallback={}) flags={:02X}",
                     w->GetFormID(), dataset->GetFormID(), child.footprint.excludedCount, w->cellMap.size(),
                     stats.core, stats.navMesh, stats.authoredRefs, stats.authoredTemp, stats.sharedWithGenerated,
                     stats.generatedOnly, stats.fallbackApplied, w->parentUseFlags.underlying());
    }
}

// Find the NiCamera under a MapCamera::cameraRoot subtree (depth-bounded, read-only).
RE::NiCamera* FindNiCameraInTree(RE::NiAVObject* node, unsigned depth = 0) {
    if (!node || depth > 8u) return nullptr;
    if (auto* cam = netimmerse_cast<RE::NiCamera*>(node)) return cam;
    if (auto* parent = node->AsNode()) {
        for (const auto& child : parent->GetChildren()) {
            if (!child) continue;
            if (auto* found = FindNiCameraInTree(child.get(), depth + 1u)) return found;
        }
    }
    return nullptr;
}

struct WorldMapContext {
    bool active{};
    bool mapMenuOpen{};
    bool localMapShowing{};
    RE::GPtr<RE::MapMenu> menu;
    const RE::TESWorldSpace* mapWorld{};
    std::uint32_t datasetId{};
};

void FailWorldMap(const char* reason, bool immediate = false) {
    // Count at most one rejection per frame, allowing brief 1-3 frame menu-open transitions
    // before latching off for this map session.
    constexpr unsigned kMaxWorldMapRejects = 4;
    if (!immediate) {
        if (runtime.worldMapLastRejectFrame == runtime.frameNumber)
            return;
        runtime.worldMapLastRejectFrame = runtime.frameNumber;
        if (++runtime.worldMapRejects < kMaxWorldMapRejects)
            return;
    }
    if (!std::exchange(runtime.worldMapFailed, true)) {
        spdlog::warn("[WorldMap] frame {} skipping 3D World Map for this map session (rejects={}): {}",
                     runtime.frameNumber, runtime.worldMapRejects, reason);
    }
}

WorldMapContext InspectWorldMap(bool inactive, bool loading) {
    WorldMapContext out;
    if (REL::Module::IsVR()) return out;
    auto* ui = RE::UI::GetSingleton();
    auto* mgr = Manager::GetActiveManager();
    if (!ui || !ui->IsMenuOpen(RE::MapMenu::MENU_NAME)) {
        runtime.worldMapFailed = false;
        runtime.worldMapRejects = 0;
        runtime.worldMapLastRejectFrame = 0;
        return out;
    }
    if (!mgr || !mgr->mapMode) {
        runtime.worldMapFailed = false;
        runtime.worldMapRejects = 0;
        runtime.worldMapLastRejectFrame = 0;
    }
    out.mapMenuOpen = true;
    out.menu = ui->GetMenu<RE::MapMenu>();
    const auto* rd1 = out.menu ? out.menu->GetRuntimeData() : nullptr;
    out.localMapShowing = rd1 && rd1->localMapMenu.GetRuntimeData().showingMap;
    const auto* rd2 = out.menu ? out.menu->GetRuntimeData2() : nullptr;
    out.mapWorld = (rd2 && rd2->worldSpace) ? rd2->worldSpace : (mgr ? mgr->worldSpace : nullptr);
    if (out.mapWorld) {
        const auto id = out.mapWorld->GetFormID();
        const auto it = runtime.children.find(id);
        out.datasetId = (it != runtime.children.end() && it->second.dataset) ? it->second.dataset->GetFormID() : id;
    }
    const bool overflowed = runtime.backend && runtime.backend->WorldMapOverflowed();
    const WorldMapFrameInputs in{
        .featureEnabled = runtime.settings.worldMap && !runtime.worldMapFailed && !overflowed,
        .rendererEnabled = runtime.settings.enabled,
        .mapMenuOpen = out.mapMenuOpen,
        .localMapShowing = out.localMapShowing,
        .terrainMapMode = mgr != nullptr && mgr->mapMode && out.mapWorld != nullptr && MatchesTerrain(out.mapWorld, mgr),
        .loadingOrMainMenu = inactive || loading,
        .transitioning = Transitioning(),
        .lightingReady = runtime.lighting.Current() == LightingFallback::Reason::None,
        .benchmarkOrTrace = runtime.settings.benchmarkRun != 0 || runtime.settings.traversalRun != 0 ||
                            runtime.settings.benchmarkReferenceOnly || runtime.settings.UsesPrewarm() ||
                            runtime.settings.captureImageStages != ImageTraceMode::Off ||
                            runtime.settings.ribbonProbe != RibbonProbe::Off,
        .mapWorldId = out.datasetId,
        .loadedWorldId = runtime.worldId.value_or(0),
    };
    out.active = ShouldRenderWorldMap(in);
    return out;
}

bool UpdateCull(RE::TESWorldSpace* world, bool loadingMenu = false) {
    auto* mgr = Manager::GetActiveManager();
    // Refresh read-only pointers to Skyrim's terrain/LOD scene roots. We suppress
    // vanilla Object/Tree LOD exclusively at SetupAndDrawPass and never call
    // BGSTerrainManager::SetCullState, which avoids racing terrain updates or
    // stranding cullLand/cullObjects across interior transitions.
    const RE::NiNode* objRoot = (world || runtime.worldMapActive) ? Manager::GetLODObjectRoot().get() : nullptr;
    const RE::NiNode* treeRoot = (world || runtime.worldMapActive) ? Manager::GetTreeNode().get() : nullptr;
    const RE::NiNode* landRoot = (world || runtime.worldMapActive) ? Manager::GetLODLandRoot().get() : nullptr;
    runtime.lodObjectRoot.store(objRoot, std::memory_order_relaxed);
    runtime.lodTreeRoot.store(treeRoot, std::memory_order_relaxed);
    runtime.lodLandRoot.store(landRoot, std::memory_order_relaxed);
    if (const auto sync = runtime.nativeLodTiles.SetCoverage(
            runtime.backend ? runtime.backend->GetNativeLodTileCoverage() : nullptr,
            runtime.settings.forceVanillaLODSuppression);
        sync.changed) {
        runtime.preservedLodLoggedModes.store(0, std::memory_order_relaxed);
        runtime.borderShapesLogged = 0;
        if (sync.worldspaceFormId != 0u) {
            spdlog::info("[ObjectLOD] world={:08X} coverage: occupiedCells={} instances={} attachedTiles={} "
                         "preservedEmptyTiles={} forceSuppress={} borderTiles={}",
                         sync.worldspaceFormId, sync.occupiedCells, sync.instances, sync.attachedForWorld,
                         sync.preservedForWorld, runtime.settings.forceVanillaLODSuppression, sync.bordersForWorld);
            for (const auto& fp : sync.newlyPreservedTiles) {
                spdlog::info("[ObjectLOD] Preserving empty-footprint native object LOD tile world={:08X} "
                             "level={} baseCell=({},{}) footprint=[{},{})x[{},{})",
                             sync.worldspaceFormId, fp.level, fp.cellX, fp.cellY,
                             fp.cellX, fp.cellX + static_cast<int>(fp.level),
                             fp.cellY, fp.cellY + static_cast<int>(fp.level));
            }
        }
    }
    // The main hook runs after traversal. Only the preceding main pass (or a
    // one-shot verified exterior resume) may authorize this frame, and reflection
    // callbacks cannot change the latch.
    const bool drewMain = std::exchange(runtime.mainPassReady, false);
    runtime.privateFrame = runtime.privateMain = false;
    const bool inMapMode = mgr && mgr->mapMode;
    const bool commonEligible = !Transitioning() && runtime.haveDevice && runtime.settings.enabled && !runtime.stopped &&
                                runtime.lighting.Current() == LightingFallback::Reason::None &&
                                !RE::BSShaderManager::State::GetSingleton().interior;
    const bool exteriorEligible = commonEligible && !inMapMode && world && runtime.exteriorFrame &&
                                  (!mgr || MatchesTerrain(world, mgr));
    const bool mapEligible = commonEligible && inMapMode && runtime.worldMapActive;
    const bool eligible = exteriorEligible || mapEligible;
    bool active;
    if (runtime.settings.UsesPrewarm()) {
        const bool exterior = exteriorEligible && !runtime.inInterior && !resetPending.load() && !parentLoadPending.load() &&
                              runtime.gridWorldId == world->GetFormID();
        active = runtime.backend->BeginDistantFrame(runtime.frameNumber, exterior ? runtime.worldId.value_or(0) : 0,
                                                    runtime.settings, exterior ? PerfWindow::ReadPose() : BenchmarkPose{},
                                                    drewMain);
        // Latch the same decision that controls the shader draw filter.
        runtime.privateFrame = !active;
    } else {
        const bool ready = runtime.backend->IsDatasetReady();
        bool resumeReady = false;
        if (eligible && !drewMain && ready &&
            (runtime.backend->IsResumedReady() || (mapEligible && !runtime.worldMapFailed))) {
            // Keep suppression armed across post-LoadingMenu loading-camera fade frames (up to 30)
            // or the initial 3D World Map open frame (at most 2 frames so a silent miss never hides landmarks).
            const unsigned maxHold = mapEligible ? 2u : 30u;
            if (runtime.resumedHoldFrames < maxHold) {
                ++runtime.resumedHoldFrames;
                resumeReady = true;
            } else if (runtime.resumedHoldFrames == maxHold) {
                ++runtime.resumedHoldFrames;
                if (mapEligible) {
                    FailWorldMap("no main world-map render pass arrived within 2 frames", true);
                } else {
                    spdlog::warn("[Suppress] frame {} resumed hold expired after {} frames without main pass",
                                 runtime.frameNumber, maxHold);
                }
            }
        } else if (!eligible || drewMain || !ready) {
            runtime.resumedHoldFrames = 0;
        }
        active = runtime.lighting.HidesVanilla(eligible, drewMain, resumeReady, ready, runtime.settings.forceVanillaLODSuppression);
    }
    const auto baseMask = runtime.settings.LodFilter(active, objects, trees);
    const auto mask = (mapEligible && baseMask != 0u) ? (baseMask | mapAllow) : baseMask;
    const bool reflSuppress = !inMapMode && runtime.reflectionGate.ShouldSuppress(
        runtime.settings.enabled, runtime.settings.enableWaterReflections, baseMask != 0u, loadingMenu,
        resetPending.load(std::memory_order_relaxed), parentLoadPending.load(std::memory_order_relaxed));
    runtime.reflectionFilterEnabled.store(reflSuppress, std::memory_order_relaxed);
    if (const auto previous = drawFilter.exchange(mask); previous != mask)
        spdlog::info("[Suppress] frame {} vanilla LOD filter {} -> {} (objects={} trees={} map={} refl={}, datasetReady={}, "
                     "enabled={}, world={:08X}, filtered so far obj/tree={}/{}, lodRoots={}/{}/{}, landCulled={})",
                     runtime.frameNumber, previous, mask, (mask & objects) != 0, (mask & trees) != 0,
                     (mask & mapAllow) != 0, reflSuppress, runtime.backend->IsDatasetReady(), runtime.settings.enabled,
                     world ? world->GetFormID() : runtime.worldId.value_or(0), filteredObjects.load(),
                     filteredTrees.load(), objRoot != nullptr, treeRoot != nullptr, landRoot != nullptr,
                     landRoot ? landRoot->GetAppCulled() : false);
    // Reuse the main-view safety decision independently of the object/tree
    // switches. A forced comparison, a warm resume, or the 3D World Map cannot authorize land.
    return exteriorEligible && active && mgr && drewMain;
}

void ResetHandoffModeLogs() {
    runtime.handoffLoggedSuppressedModes.store(0, std::memory_order_relaxed);
    runtime.handoffLoggedPassthroughModes.store(0, std::memory_order_relaxed);
}

void ClearHandoff() {
    if (runtime.handoffSuppressActive.exchange(false, std::memory_order_release)) {
        runtime.handoffSuppressed.Replace({});
        runtime.cells = runtime.grassCells = runtime.realCells;
    }
    ResetHandoffModeLogs();
    runtime.handoffBuiltMode = 0;
    runtime.handoffBuiltGrid = 0;
    runtime.handoffCenter.reset();
    runtime.handoffLastBuildFrame = 0;
    auto& state = runtime.photoMode.state;
    state.overriddenCells = state.suppressedGeometries = 0;
}

using TriShapeShowFn = void (*)(RE::BSTriShape*, RE::NiCullingProcess&, std::int32_t);
std::atomic<TriShapeShowFn> origTriShapeShow{};
std::atomic<bool> onVisibleInstallFailed{};
std::atomic<bool> onVisibleLoggedInstalled{};

// Single unified BSTriShape::OnVisible (VTABLE[0] slot 0x34) hook servicing:
// - Channel::Terrain (VirtualTerrain distant landscape handoff)
// - Channel::StaticWhitelist (ActiveCellWhitelist static-opaque early suppression)
// - Channel::SkinnedDynamic (zero-cost reserved extension slot for Track 5 skinned meshes)
// Runs on both the render thread and BSCullingJob worker threads via a wait-free router.
// Culling prior to Finish() is guarded by WorldRootCamera identity, alphaGroupIndex == -1,
// !useVirtualAppend, !frustumOrtho, !IsTransitioningFast, and 1:1 cubemap-frustum rejection;
// culling nested inside a non-kMAIN Finish() pass is additionally blocked via AuxWorldPassScope / tlsAuxWorldPass.
void UnifiedTriShapeOnVisible(RE::BSTriShape* shape, RE::NiCullingProcess& proc, std::int32_t group) {
    auto& router = on_visible::Router();
    if (router.AnyChannelActive()) {
        const early_suppress::VisibilityQuery q{
            shape,
            proc.camera,
            group,
            proc.useVirtualAppend,
            proc.frustum.fLeft,
            proc.frustum.fRight,
            proc.frustum.fTop,
            proc.frustum.fBottom,
            proc.frustum.bOrtho,
            false,
            &IsTransitioningFast,
            tlsAuxWorldPass,
        };
        if (router.Evaluate(q)) {
            return;
        }
    }
    origTriShapeShow.load(std::memory_order_acquire)(shape, proc, group);
}

void ArmEarlySuppressIfEnabled() {
    auto& router = on_visible::Router();
    const bool want = !REL::Module::IsVR() && !runtime.settings.stereo &&
                      runtime.whitelistSuppressActive.load(std::memory_order_acquire) &&
                      runtime.settings.activeCellEarlySuppress &&
                      !runtime.settings.activeCellWhitelistCensus &&
                      !whitelist_census::sampling &&
                      !runtime.handoffSuppressActive.load(std::memory_order_acquire);
    if (!want || !on_visible::EnsureHookInstalled()) {
        router.DisarmStaticWhitelist();
        return;
    }
    auto* worldCam = RE::Main::WorldRootCamera();
    if (!worldCam) {
        router.DisarmStaticWhitelist();
        return;
    }
    router.ArmStaticWhitelist(worldCam, on_visible::IsNonSquareViewport());
}

void EndWhitelistFrame() noexcept {
    runtime.whitelistFrameActive.store(false, std::memory_order_release);
    on_visible::Router().DisarmStaticWhitelist();
}

void ClearActiveCellWhitelist() {
    runtime.whitelistFrameActive.store(false, std::memory_order_release);
    whitelistListeningEvents.store(false, std::memory_order_release);
    on_visible::Router().ClearStaticWhitelist();
    if (runtime.whitelistSession.Initialized()) runtime.whitelistSession.Clear();
    whitelistEvents.Clear();
    runtime.rawNearShadows.Clear();
    if (runtime.whitelistSuppressActive.exchange(false, std::memory_order_release)) {
        runtime.whitelistSuppressed.Replace({});
        spdlog::info("[Whitelist] frame={} active=false (cleared)", runtime.frameNumber);
        if (auto logger = spdlog::default_logger()) logger->flush();
    }
    runtime.whitelistFormIds.clear();
    runtime.whitelistLiveNativeFormIds.clear();
    ++runtime.whitelistVersion;
    runtime.whitelistFilteredLiveVer = UINT64_MAX;
    runtime.whitelistFilteredWlVer = UINT64_MAX;
    runtime.whitelistOverlapsLiveNative = false;
    runtime.whitelistStats = {};
    runtime.whitelistWorldId = 0;
    runtime.whitelistSceneGen = 0;
    runtime.whitelistLastLargeRefRadius = 0;
    runtime.whitelistLastSpinHash = 0;
    runtime.whitelistCachedSpins.clear();
    runtime.whitelistCachedSpinsWorldId = 0;
    runtime.whitelistCachedSpinsSceneGen = 0;
    runtime.whitelistCachedSpinsSrcCount = static_cast<std::size_t>(-1);
    runtime.whitelistCenter.reset();
    runtime.whitelistLastBuildFrame = 0;
    runtime.whitelistLastEventSyncFrame = 0;
    runtime.whitelistLastValidityFrame = 0;
    runtime.whitelistGameplayFrame = 0;
    runtime.whitelistLastTopoCheckFrame = 0;
    runtime.whitelistBuiltEmpty = false;
    runtime.whitelistLogStartFrame = 0;
    runtime.whitelistLogStartEarly = 0;
    runtime.whitelistLogStartAuxSkips = 0;
    runtime.whitelistPerfFullBuilds = 0;
    runtime.whitelistPerfFullMsSum = 0.0;
    runtime.whitelistPerfFullMsMax = 0.0;
    runtime.whitelistPerfIncBuilds = 0;
    runtime.whitelistPerfIncMsSum = 0.0;
    runtime.whitelistPerfIncMsMax = 0.0;
    runtime.whitelistPerfValPasses = 0;
    runtime.whitelistPerfValMsSum = 0.0;
    runtime.whitelistPerfValMsMax = 0.0;
}

std::optional<std::pair<int, int>> GridCenter(RE::GridCellArray& grid) {
    if (!grid.cells || !grid.length) return {};
    if (auto* cell = grid.GetCell(grid.length / 2, grid.length / 2)) {
        const LockScope breadcrumb("cell");
        RE::BSSpinLockGuard lock(cell->GetRuntimeData().spinLock);
        if (auto* coords = cell->GetCoordinates()) return std::pair{coords->cellX, coords->cellY};
    }
    if (auto* player = RE::PlayerCharacter::GetSingleton()) {
        const auto pos = player->GetPosition();
        if (!(std::abs(pos.x) < 32768.f * 4096.f && std::abs(pos.y) < 32768.f * 4096.f)) return {};
        return std::pair{static_cast<int>(std::floor(pos.x / 4096.f)), static_cast<int>(std::floor(pos.y / 4096.f))};
    }
    return {};
}

std::optional<photo::Cell> PhotoCenter(std::optional<photo::Cell> grid, std::uint8_t length) {
    auto* player = RE::PlayerCharacter::GetSingleton();
    if (!grid || !player) return {};
    const auto pos = player->GetPosition();
    return photo::HandoffCenter(runtime.photoMode.state.handoffMode, length, *grid, pos.x, pos.y);
}

RE::Setting* FindNativeSetting(const char* key);

// TESForm::LookupByID drops the read lock before the caller can acquire a
// reference. Pin in the protected lookup and release the guard before calling
// any scene, cell or extra-data methods. Never retain these pins across frames.
RE::NiPointer<RE::TESObjectREFR> PinReference(RE::FormID id, bool* present = nullptr) {
    auto [map, lock] = RE::TESForm::GetAllForms();
    const LockScope breadcrumb("forms.read");
    return diagnostics::PinUnderLock<RE::BSReadLockGuard>(lock.get(), [&]() -> RE::TESForm* {
        if (!map) return nullptr;
        const auto found = map->find(id);
        return found == map->end() ? nullptr : found->second;
    }, [present](RE::TESForm* form) {
        if (present) *present = form != nullptr;
        return RE::NiPointer<RE::TESObjectREFR>(form ? form->As<RE::TESObjectREFR>() : nullptr);
    });
}

bool HasLiveVisible3D(RE::TESObjectREFR& ref) {
    using Form = RE::FormType;
    if (!ref.Is(Form::Reference) || ref.IsActor() || ref.IsDynamicForm() ||
        ref.IsDisabled() || ref.IsDeleted() || ref.IsDestroyed() || ref.IsMarkedForDeletion())
        return false;
    auto* base = ref.GetBaseObject();
    if (!base || !base->Is(Form::Static, Form::StaticCollection, Form::Tree, Form::MovableStatic,
                           Form::Activator, Form::Door, Form::Furniture, Form::Container))
        return false;
    RE::NiPointer<RE::NiAVObject> root(ref.Get3D());
    return HasVisibleScenePath(
        static_cast<const RE::NiAVObject*>(root.get()),
        static_cast<const RE::NiAVObject*>(RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0]),
        static_cast<const RE::NiAVObject*>(RE::Main::WorldRootNode()),
        [](const RE::NiAVObject& n) { return n.GetAppCulled(); });
}

bool StillFadingIn(RE::NiAVObject& model) {
    auto* fade = model.AsFadeNode();
    return fade && fade->GetRuntimeData().currentFade < .99f;
}

int LargeRefGridRadius(int loadedGridLength) {
    int gridSize = 11;
    if (auto* s = FindNativeSetting("uLargeRefLODGridSize:General")) {
        if (s->GetType() == RE::Setting::Type::kUnsignedInteger)
            gridSize = static_cast<int>(s->GetUnsignedInteger());
        else if (s->GetType() == RE::Setting::Type::kInteger)
            gridSize = static_cast<int>(s->GetInteger());
    }
    gridSize = std::clamp(gridSize, std::max(loadedGridLength, 5), 31);
    return gridSize / 2;
}

void ClearLiveNativeRefs() {
    runtime.objectHandoff.Reset();
    runtime.grassHandoff.Reset();
    runtime.partialCells.clear();
    runtime.lastEarly = runtime.lastHeld = 0;
    runtime.lastBaseMismatch = {};
    runtime.liveNativeFormIds.clear();
    runtime.handoffLiveNativeFormIds.clear();
    ++runtime.liveNativeVersion;
    runtime.liveNativeWorldId = 0;
    runtime.liveNativeCenter.reset();
    runtime.liveNativeHandoffMode = 0;
    runtime.liveNativeLastFrame = 0;
    runtime.liveNativeLastCount = static_cast<std::size_t>(-1);
}

// Collect REFR FormIDs that native Skyrim currently draws in 3D
// (uLargeRefLODGridSize Large References in skyCell/largeRefData and IsFullLOD
// persistent refs) so SkyrimNanite hides only those exact instances while native
// owns them. DynDOLOD proxies have different IDs and are checked at dispatch.
void UpdateLiveNativeRefs(RE::TESWorldSpace* world, RE::GridCellArray& grid, const HandoffGeometry* handoff = nullptr) {
    if (!world || !runtime.backend) {
        ClearLiveNativeRefs();
        return;
    }
    const auto curCenter = GridCenter(grid);
    const std::uint32_t worldId = world->GetFormID();
    const std::uint8_t effectiveHandoff = handoff ? runtime.photoMode.state.handoffMode : 0u;
    const bool dirty = liveNativeRefsDirty.exchange(false, std::memory_order_acq_rel);
    const bool stale = runtime.liveNativeWorldId != worldId ||
                       runtime.liveNativeCenter != curCenter ||
                       runtime.liveNativeHandoffMode != effectiveHandoff ||
                       (runtime.frameNumber - runtime.liveNativeLastFrame) >= 30;
    if (!dirty && !stale && !handoff)
        return;

    Progress(Phase::LiveRefs);
    const HitchScope scan(FrameHitch::Part::Refs);
    auto& allLive = runtime.liveAllScratch;
    auto& handoffLive = runtime.liveHandoffScratch;
    allLive.clear();
    handoffLive.clear();
    if (allLive.capacity() < runtime.liveNativeFormIds.size() + 64u)
        allLive.reserve(runtime.liveNativeFormIds.size() + 64u);
    if (handoff)
        handoffLive.assign(handoff->retained.begin(), handoff->retained.end());

    const auto* backend = dynamic_cast<const NaniteRuntimeBackend*>(runtime.backend.get());
    const auto* spins = backend ? backend->Spins(worldId) : nullptr;
    const auto candidates = runtime.backend->GetPersistentRefCandidates();
    const auto sceneGen = runtime.backend->SceneGeneration();
    if (runtime.samePlaceGeneration != sceneGen || runtime.samePlaceWorld != worldId) {
        runtime.samePlace.Reset(candidates);
        runtime.samePlaceGeneration = sceneGen;
        runtime.samePlaceWorld = worldId;
    }
    std::size_t skyHits{}, largeRefHits{}, persistentHits{}, fading{}, copies{};
    auto record = [&](RE::TESObjectREFR& ref, std::size_t& bucket, bool fullLod = false) {
        if (!HasLiveVisible3D(ref))
            return;
        const std::uint32_t fid = ref.GetFormID();
        if (!fid)
            return;
        // A new model is dithered in for about a second and shows what is behind it. Leave ours up until
        // then. Once handed over, a later fade with distance does not bring ours back.
        // Swaying FullLOD trees and independently rotating LargeRefs already
        // have a different pose during the first frame of that fade.
        const bool isSpinning = spins && spins->Spinning(fid);
        if (RE::NiPointer<RE::NiAVObject> model(ref.Get3D()); !fullLod && model && StillFadingIn(*model) &&
            !isSpinning && !std::ranges::binary_search(runtime.liveNativeFormIds, fid)) {
            ++fading;
            return;
        }
        ++bucket;
        allLive.push_back(fid);
        // Only a successfully collected shape hands off ownership. Position
        // alone also matches uncooked, unsupported and detached references.
        if (handoff && !handoff->replaced.contains(fid)) handoffLive.push_back(fid);
        if (fullLod || isSpinning) return;
        const auto* base = ref.GetBaseObject();
        if (!base || base->GetFormType() != RE::FormType::Static) return;
        const auto at = ref.GetPosition(), rot = ref.GetAngle();
        if (const auto ours = runtime.samePlace.FindUnique(fid, base->GetFormID(),
                                                           {at.x, at.y, at.z}, {rot.x, rot.y, rot.z}, ref.GetScale())) {
            allLive.push_back(*ours);
            if (handoff && !handoff->replaced.contains(fid)) handoffLive.push_back(*ours);
            ++copies;
        }
    };

    // 1. world->skyCell: attached Large References and sky-cell FullLOD refs.
    if (auto* skyCell = world->skyCell) {
        auto& pinned = runtime.livePinnedScratch;
        pinned.clear();
        auto& skyData = skyCell->GetRuntimeData();
        {
            const LockScope breadcrumb("cell");
            RE::BSSpinLockGuard cellLock(skyData.spinLock);
            pinned.assign(skyData.references.begin(), skyData.references.end());
        }
        for (const auto& ref : pinned)
            if (ref) record(*ref, skyHits);
        pinned.clear();
    }

    // 2. world->largeRefData.cellFormIDMapFiltered: outer uLargeRefLODGridSize cells not in realCells.
    const int scanR = std::min(LargeRefGridRadius(static_cast<int>(grid.length)) + 1, 16);
    if (curCenter) {
        const auto& filtered = world->largeRefData.cellFormIDMapFiltered;
        for (int dx = -scanR; dx <= scanR; ++dx) {
            for (int dy = -scanR; dy <= scanR; ++dy) {
                const int cx = curCenter->first + dx;
                const int cy = curCenter->second + dy;
                if (!runtime.realCells.IsVisible(cx, cy))
                    continue;
                if (cx < -32768 || cx > 32767 || cy < -32768 || cy > 32767)
                    continue;
                const auto it = filtered.find(RE::CellID(static_cast<std::int16_t>(cy), static_cast<std::int16_t>(cx)));
                if (it == filtered.end() || !it->second)
                    continue;
                const RE::FormID* arr = it->second;
                const std::uint32_t count = arr[0];
                if (count == 0u || count > 16384u)
                    continue;
                for (std::uint32_t k = 1u; k <= count; ++k) {
                    const std::uint32_t fid = arr[k];
                    if (!fid) continue;
                    if (auto ref = PinReference(fid))
                        record(*ref, largeRefHits);
                }
            }
        }
    }

    // 3. Probe SWLD FullLOD references anywhere in the worldspace, including during cell handoff.
    // Ordinary persistent references only need probing just outside the attached grid.
    for (const auto& cand : candidates) {
        if (!cand.isFullLod) {
            if (!curCenter || !runtime.realCells.IsVisible(cand.cellX, cand.cellY)) continue;
            if (std::max(std::abs(static_cast<int>(cand.cellX) - curCenter->first),
                         std::abs(static_cast<int>(cand.cellY) - curCenter->second)) > scanR + 1)
                continue;
        }
        if (auto ref = PinReference(cand.formId))
            record(*ref, persistentHits, cand.isFullLod != 0);
    }

    auto dedupe = [](std::vector<std::uint32_t>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    dedupe(allLive);
    dedupe(handoffLive);

    if (runtime.liveNativeLastCount != allLive.size() || runtime.liveNativeWorldId != worldId) {
        spdlog::info("[LiveRefs] world={:08X} center=({},{}) scanR={} unique={} (sky={} largeRef={} persistent={} copies={}) "
                     "handoffMode={} handoffKeep={} fading={}",
                     worldId, curCenter ? curCenter->first : 0, curCenter ? curCenter->second : 0, scanR,
                     allLive.size(), skyHits, largeRefHits, persistentHits, copies, effectiveHandoff, handoffLive.size(), fading);
        runtime.liveNativeLastCount = allLive.size();
    }

    runtime.liveNativeFormIds.swap(allLive);
    runtime.handoffLiveNativeFormIds.swap(handoffLive);
    ++runtime.liveNativeVersion;
    runtime.liveNativeWorldId = worldId;
    runtime.liveNativeCenter = curCenter;
    runtime.liveNativeHandoffMode = effectiveHandoff;
    runtime.liveNativeLastFrame = runtime.frameNumber;
}

// Called after the native traversal, never from cell notifications. Only
// check the short list of cooked references in cells changing owners.
void UpdateObjectHandoff(RE::TESWorldSpace* world, SkyrimFrameSnapshot& f) {
    using State = ObjectHandoff::State;
    using Model = ObjectHandoff::Model;
    if (f.parentLod || !f.settings.objectHandoff || !f.settings.UsesLitView() || f.fullGeometry ||
        runtime.photoMode.state.handoffMode || !runtime.exteriorFrame || runtime.privateFrame ||
        !runtime.backend->IsDatasetReady() || !f.settings.DrawFilterReady(drawFilter.load(), objects, trees)) {
        runtime.objectHandoff.Reset();
        runtime.lastEarly = runtime.lastHeld = 0;
        runtime.lastBaseMismatch = {};
        return;
    }
    Progress(Phase::Handoff);
    const auto start = FrameHitch::Clock::now();
    const auto* scene = RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0];
    const auto* root = RE::Main::WorldRootNode();
    unsigned linked{}, absent{}, detached{}, fading{}, streaming{};
    // Only where the finished native copy is shaded like ours, and both go through the plain composite.
    const bool blend = f.settings.groundShadows && f.settings.shadowRangeHandoff && f.nativeShadowRange > 0.f && !f.nativeLighting;
    const ObjectHandoff::PlacementPolicy policy(seasons, runtime.backend->SeasonFolder(), blend);
    enum Why { Drawn, Kind, Base, Cell, Culled, Count };
    std::array<unsigned, Count> ignored{};
    std::string native;
    auto check = [&](std::uint32_t form, std::uint32_t cell, Why& why) -> ObjectHandoff::ProbeResult {
        using Form = RE::FormType;
        auto ref = PinReference(form);
        // The data leaves out persistent references. The game sets further flags of its own on objects it shows
        // from afar, so its persistent and destroyed bits say nothing here.
        why = Kind;
        if (!ref) return State::Ignore;
        if (!ref->Is(Form::Reference) || ref->IsActor() || ref->IsDynamicForm() || ref->IsDisabled() ||
            ref->IsDeleted() || ref->IsMarkedForDeletion()) return State::Hidden;
        const auto* base = ref->GetBaseObject();
        why = Base;
        if (!base || !base->GetFormID() || !ObjectHandoff::SupportedBase(base->GetFormType())) return State::Hidden;
        why = Cell;
        auto* parent = ref->GetParentCell();
        if (!parent) return State::Ignore;
        if (parent == world->skyCell || parent == world->persistentCell) {
            // A large reference stays in the sky cell, which has no place of its own, after its real cell loads.
            const auto at = ref->GetPosition();
            if (!(std::abs(at.x) < 32768.f * 4096.f && std::abs(at.y) < 32768.f * 4096.f) ||
                viewer::CellGridIndex(static_cast<int>(std::floor(at.x / 4096.f)),
                                      static_cast<int>(std::floor(at.y / 4096.f))) != cell) return State::Hidden;
        } else {
            const LockScope breadcrumb("parent-cell");
            RE::BSSpinLockGuard cellLock(parent->GetRuntimeData().spinLock);
            if (!parent->IsAttached()) return State::Ignore;
            if (parent->GetRuntimeData().worldSpace != world) return State::Hidden;
            const auto* xy = parent->GetCoordinates();
            if (!xy || viewer::CellGridIndex(xy->cellX, xy->cellY) != cell) return State::Hidden;
        }
        why = Drawn;
        // A slow model load is not evidence that the native copy has appeared.
        // Only extend coverage for an enabled, exact, non-animated placement.
        auto classify = [&](Model model) {
            const bool rigid = (model == Model::Missing || model == Model::Detached) &&
                base->Is(Form::Static) && !ref->IsDestroyed() &&
                !ref->extraList.HasType(RE::ExtraDataType::kEnableStateParent) &&
                !ref->extraList.HasType(RE::ExtraDataType::kAnimGraphManager);
            return policy.Check(base->GetFormType(), base->GetFormID(), model, rigid, [&] {
                const auto at = ref->GetPosition(), rot = ref->GetAngle();
                return runtime.backend->QueryCookedPlacement(
                    form, base->GetFormID(), {at.x, at.y, at.z}, {rot.x, rot.y, rot.z}, ref->GetScale());
            });
        };
        RE::NiPointer<RE::NiAVObject> model(ref->Get3D());
        if (!model) {
            ++absent;
            return classify(Model::Missing);
        }
        // A buffered cell can have a complete but detached subtree. Only a
        // path to the exterior scene is positive attachment evidence.
        auto* node = model.get();
        for (unsigned depth = 0; node && depth < 128; ++depth, node = node->parent) {
            if (node->GetAppCulled()) {
                why = Culled;
                return State::Ignore;
            }
            if (node != scene && node != root) continue;
            ++linked;
            // The game fades a new model in, through a dither pattern. Until that is done ours covers it.
            if (!StillFadingIn(*model)) return classify(Model::Ready);
            const auto result = classify(Model::Fading);
            if (ObjectHandoff::Fading(result.state)) ++fading;
            return result;
        }
        ++detached;
        return classify(Model::Detached);
    };
    const auto large = f.hiddenFormIds;
    unsigned listed{};
    auto probe = [&](std::uint32_t form, std::uint32_t cell) {
        auto why = Drawn;
        const auto result = check(form, cell, why);
        const auto state = result.state;
        if (state == State::Ignore || state == State::Hidden) ++ignored[why];
        if (state == State::Streaming) ++streaming;
        if (std::ranges::binary_search(large, form) && ++listed <= 24) {
            const auto ref = PinReference(form);
            fmt::format_to(std::back_inserter(native), " {:08X}{}:{}{}/{:X}", form,
                           ref && ref->GetParentCell() == world->skyCell ? "s" : "",
                           state == State::Ignore ? "ignored" : state == State::Waiting ? "waiting"
                           : state == State::Streaming ? "streaming" : state == State::Hidden ? "hidden"
                           : ObjectHandoff::Fading(state) ? "fading" : "ready", static_cast<int>(why),
                           ref ? ref->GetFormFlags() : 0u);
        }
        return result;
    };
    runtime.objectHandoff.dissolveSeconds = blend ? .6 : 0.;
    const auto s = runtime.objectHandoff.Update(f.frameNumber,
        std::chrono::duration<double>(start.time_since_epoch()).count(), runtime.realCells, runtime.partialCells,
        [](std::uint32_t cell) { return runtime.backend->ObjectPlacements(cell); }, probe, large);
    f.objectHandoff = runtime.objectHandoff.Exceptions();
    f.objectDissolve = runtime.objectHandoff.Dissolving();
    f.dissolveWeight = runtime.objectHandoff.DissolveWeight();
    f.hiddenFormIds = runtime.objectHandoff.WithoutHeld(f.hiddenFormIds);
    if (s.joined || s.released || s.expired || s.early != runtime.lastEarly || s.held != runtime.lastHeld ||
        s.mismatches != runtime.lastBaseMismatch || (s.probes && f.frameNumber % 60 == 0)) {
        const auto ms = std::chrono::duration<double, std::milli>(FrameHitch::Clock::now() - start).count();
        spdlog::info("[ObjectHandoff] frame={} joined={} partial={} probes={} linked={} no3D={} detached={} "
                     "fading={} early={} held={} leaving={} released={} expired={} skippedPieces={} pieces={} cpuMs={:.3f} streaming={} "
                     "partialBaseMismatch={} joinedBaseMismatch={} heldBaseMismatch={} waitingBaseMismatch={} checkReady={} "
                     "firstRef={:08X} liveBase={:08X} cookedBase={:08X} firstWait={} world={:08X} season={}",
                     f.frameNumber, s.joined, s.partial, s.probes, linked, absent, detached, fading,
                     s.early, s.held, s.leaving, s.released, s.expired, s.skipped, f.objectHandoff.size(), ms, streaming,
                     s.mismatches.partial, s.mismatches.joined, s.mismatches.held, s.mismatches.waiting, policy.checkReady,
                     s.firstRef, s.liveBase, s.cookedBase,
                     s.firstWait, world->GetFormID(), runtime.backend->SeasonFolder());
        if (s.joined)
            spdlog::info("[ObjectHandoff] frame={} ignored kind={} base={} cell={} culled={}, already drawn as large references: {}{}",
                         f.frameNumber, ignored[Kind], ignored[Base], ignored[Cell], ignored[Culled], listed, native);
    }
    runtime.lastEarly = s.early;
    runtime.lastHeld = s.held;
    runtime.lastBaseMismatch = s.mismatches;
}

// Resolve only in an exterior after DataLoaded. Grass Cache Helper NG and NGIO
// write the settings in place. Cache the addresses, never the initial values.
void UpdateNativeGrass(unsigned gridLength) {
    static auto* start = FindNativeSetting("fGrassStartFadeDistance:Grass");
    static auto* range = FindNativeSetting("fGrassFadeRange:Grass");
    static auto* fades = FindNativeSetting("bEnableGrassFade:Grass");
    static auto* radius = FindNativeSetting("iGrassCellRadius:Grass");
    static auto* time = FindNativeSetting("fGrassFadeInTime:Grass");
    auto& live = runtime.nativeGrass;
    live = {start ? start->GetFloat() : -1.f, range ? range->GetFloat() : -1.f,
            fades ? int(fades->GetBool()) : -1, radius ? radius->GetInteger() : -1, time ? time->GetFloat() : 0.f};
    auto& cfg = runtime.settings;
    cfg.ResolveNativeGrass(live, gridLength);
    static bool logged{};
    if (!logged && gridLength && !runtime.photoMode.state.nativeDetailBoost) {
        logged = true;
        spdlog::info("[NativeGrassLimit] mode={} fGrassStartFadeDistance={} fGrassFadeRange={} bEnableGrassFade={} "
                     "iGrassCellRadius={} grid={} resolved={} (-1=missing, 0 limit=strict, auto upper bound before alpha test)",
                     cfg.autoNativeGrassLimit ? "auto" : cfg.nativeGrassLimit > 0.f ? "manual" : "strict",
                     live.start, live.range, live.enableFade, live.cellRadius, gridLength, cfg.nativeGrassLimit);
    }
}

// Grass follows its own schedule, so it needs its own mask.
void UpdateGrassHandoff(RE::TESWorldSpace* world) {
    if (!runtime.settings.UsesGrassHandoff()) {
        runtime.grassHandoff.Reset();
        return;
    }
    auto& mask = runtime.grassCells;
    const auto objectMask = mask;
    mask.Reset(world->GetFormID());
    mask.gridCenterX = objectMask.gridCenterX, mask.gridCenterY = objectMask.gridCenterY;
    mask.loadedHalfExtentUnits = objectMask.loadedHalfExtentUnits;
    runtime.grassHandoff.fadeOutSeconds = 1.;
    runtime.grassHandoff.Update(std::chrono::duration<double>(FrameHitch::Clock::now().time_since_epoch()).count(),
                                runtime.attachedCells, runtime.nativeGrass.FadeInSeconds(), mask);
    if (runtime.settings.walkTrace)
        for (const auto& e : runtime.grassHandoff.Events())
            spdlog::info("[GrassHandoff] frame={} cell=({},{}) objects={:.2f}s grass={:.2f}s after the cell attached",
                         runtime.frameNumber, e.x, e.y, e.complete, e.native);
}

unsigned NativeGrassCount(RE::ExtraDataList& list) {
    // As in CommonLib's ExtraDataList::GetLock (private). GetByType returns
    // a borrowed pointer *after* dropping the lock. Read the count before
    // unlocking instead. No cell spinlock is held here.
    const LockScope breadcrumb("cell.extra");
    auto& lock = REL::RelocateMemberIfNewer<RE::BSReadWriteLock>(SKSE::RUNTIME_SSE_1_6_629, &list, 0x10, 0x18);
    RE::BSReadLockGuard guard(lock);
    for (const auto& entry : list)
        if (entry.GetType() == RE::ExtraCellGrassData::EXTRADATATYPE)
            return static_cast<const RE::ExtraCellGrassData&>(entry).grassHandles.size();
    return 0;
}

void UpdateCells(RE::TESWorldSpace* world) {
    Progress(Phase::Cells);
    const HitchScope cells(FrameHitch::Part::Cells);
    runtime.partialCells.clear();
    runtime.attachedCells.clear();
    auto* tes = RE::TES::GetSingleton();
    auto* grid = tes ? tes->gridCells : nullptr;
    if (runtime.child && world) {
        // Neither a partial cell nor a photo handoff can admit parent shells.
        // Default preserves the full live square even if some slots are still empty, and
        // every actual slot while the engine rolls the grid over a boundary.
        // Opt-in TightCityExteriorFootprint skips empty runtime placeholder cells outside
        // the city's authored footprint (3x3 wall margins around navmeshed cells, 1x1 on
        // outer non-navmesh cells; never applies to Markarth 0x16d71).
        auto& mask = runtime.realCells;
        mask = runtime.child->footprint;
        const auto footprintCount = mask.excludedCount;
        const std::uint32_t gridWorldId = world->GetFormID();
        const bool tight = runtime.settings.tightCityExteriorFootprint && gridWorldId != 0x16d71;
        if (grid && grid->cells) {
            if (!tight) {
                if (const auto center = GridCenter(*grid))
                    mask.ExcludeGrid(center->first, center->second, grid->length);
            }
            for (unsigned i = 0; i < grid->length * grid->length; ++i) {
                if (auto* cell = grid->cells[i]) {
                    const LockScope breadcrumb("cell");
                    RE::BSSpinLockGuard lock(cell->GetRuntimeData().spinLock);
                    if (auto* pos = cell->GetCoordinates(); pos && mask.IsVisible(pos->cellX, pos->cellY)) {
                        if (!tight || ShouldExcludeChildLiveGridCell(gridWorldId, GatherChildCellEvidence(cell)))
                            mask.Exclude(pos->cellX, pos->cellY);
                    }
                }
            }
        }
        runtime.childMaskChanged = runtime.cells.cellVisibleBitmask != mask.cellVisibleBitmask;
        if (runtime.childMaskChanged) {
            const auto liveAdded = mask.excludedCount >= footprintCount ? (mask.excludedCount - footprintCount) : 0u;
            int minX = 128, maxX = -129, minY = 128, maxY = -129;
            for (int cy = -128; cy < 128; ++cy) {
                for (int cx = -128; cx < 128; ++cx) {
                    if (!mask.IsVisible(cx, cy)) {
                        minX = std::min(minX, cx);
                        maxX = std::max(maxX, cx);
                        minY = std::min(minY, cy);
                        maxY = std::max(maxY, cy);
                    }
                }
            }
            if (minX <= maxX) {
                spdlog::info("[ParentLOD] mask grid={:08X} footprint={} liveGridAdded={} total={} tight={} maskBounds=[{}..{},{}..{}]",
                             gridWorldId, footprintCount, liveAdded, mask.excludedCount, tight, minX, maxX, minY, maxY);
            } else {
                spdlog::info("[ParentLOD] mask grid={:08X} footprint={} liveGridAdded={} total={} tight={}",
                             gridWorldId, footprintCount, liveAdded, mask.excludedCount, tight);
            }
        }
        runtime.cells = runtime.grassCells = mask;
        return;
    }
    if (!world || !grid || !grid->cells) {
        ClearHandoff();
        ClearLiveNativeRefs();
        runtime.realCells.Reset(world ? world->GetFormID() : 0);
        runtime.cells = runtime.grassCells = runtime.realCells;
        return;
    }
    auto& state = runtime.photoMode.state;
    const bool handoff = state.handoffMode && runtime.settings.enabled && !runtime.inInterior &&
                         runtime.backend->IsDatasetReady() && origDraw.load();
    const auto gridLen = photo::NormalizeGridLength(grid->length);
    const auto gridCenter = handoff ? GridCenter(*grid) : std::nullopt;
    const auto center = handoff ? PhotoCenter(gridCenter, gridLen) : std::nullopt;
    runtime.realCells.Reset(world->GetFormID(), grid->worldCenter.x, grid->worldCenter.y, grid->length);
    std::optional<HandoffGeometry> next;
    if (center) {
        runtime.cells = runtime.grassCells = runtime.realCells;
        next.emplace();
        next->shapes.reserve(state.suppressedGeometries);
        next->pins.reserve(state.suppressedGeometries);
    }
    std::vector<RE::NiPointer<RE::TESObjectREFR>> refs;
    unsigned overridden{};
    for (unsigned x = 0; x < grid->length; ++x) {
        for (unsigned y = 0; y < grid->length; ++y) {
            auto* cell = grid->GetCell(x, y);
            if (!cell)
                continue;
            auto& data = cell->GetRuntimeData();
            const auto grassCount = runtime.settings.objectHandoff ? NativeGrassCount(cell->extraList) : 0u;
            {
                const LockScope breadcrumb("cell");
                RE::BSSpinLockGuard cellLock(data.spinLock);
                if (!cell->IsAttached() || data.worldSpace != world || !data.loadedData)
                    continue;
                auto* coords = cell->GetCoordinates();
                if (!coords) continue;
                const int cx = coords->cellX, cy = coords->cellY;
                if (runtime.settings.objectHandoff) {
                    runtime.attachedCells.push_back({cx, cy, data.loadedData->refsFullyLoaded, grassCount});
                }
                if (!data.loadedData->refsFullyLoaded) {
                    if (runtime.settings.objectHandoff) runtime.partialCells.push_back(viewer::CellGridIndex(cx, cy));
                    continue;
                }
                runtime.realCells.Exclude(cx, cy);
                if (!center) continue;
                if (!photo::OverrideCell(state.handoffMode, gridLen, cx - center->first, cy - center->second)) {
                    runtime.cells.Exclude(cx, cy);
                    continue;
                }
                ++overridden;
                refs.insert(refs.end(), data.references.begin(), data.references.end());
            }
        }
    }
    if (!next) {
        ClearHandoff();
        runtime.cells = runtime.grassCells = runtime.realCells;
        UpdateGrassHandoff(world);
        UpdateLiveNativeRefs(world, *grid);
        return;
    }
    // The cell masks must be complete before checking a moved reference.
    const auto collect = [&] {
        for (const auto& ref : refs)
            if (ref) next->Collect(*ref, *runtime.backend, runtime.realCells, runtime.cells);
        refs.clear();
    };
    collect();
    // Large references (uLargeRefLODGridSize / kIsFullLOD) live in world->skyCell,
    // and world-wide persistent references live in world->persistentCell (whose
    // cellState stays 0/unattached). Never query a parent cell or call into a
    // reference while holding another cell's lock.
    auto collectNearby = [&](RE::TESObjectCELL* cell, bool persistent) {
        if (!cell) return size_t{};
        auto& data = cell->GetRuntimeData();
        {
            const LockScope breadcrumb("cell");
            RE::BSSpinLockGuard cellLock(data.spinLock);
            if (persistent && data.worldSpace != world) return size_t{};
            refs.assign(data.references.begin(), data.references.end());
        }
        std::erase_if(refs, [&](const auto& ref) {
            if (!ref || ref->IsDisabled() || ref->IsDeleted() || ref->IsMarkedForDeletion()) return true;
            if (persistent) {
                auto* parent = ref->GetParentCell();
                if (!parent || (parent != cell && parent != world->skyCell && parent->GetRuntimeData().worldSpace != world))
                    return true;
            }
            const auto pos = ref->GetPosition();
            return !photo::OverridePersistentRef(state.handoffMode, pos.x, pos.y, center->first, center->second,
                                                  static_cast<int>(grid->length));
        });
        const auto matched = refs.size();
        collect();
        return matched;
    };
    const auto skyMatched = collectNearby(world->skyCell, false);
    const auto persistentMatched = collectNearby(world->persistentCell, true);
    state.overriddenCells = overridden;
    state.suppressedGeometries = static_cast<unsigned>(next->shapes.size());
    const bool modeChanged = runtime.handoffBuiltMode != state.handoffMode;
    if (modeChanged) ResetHandoffModeLogs();
    if (modeChanged || runtime.handoffBuiltGrid != gridLen || runtime.handoffCenter != center ||
        runtime.liveNativeCenter != gridCenter) {
        spdlog::info("[Handoff] active mode={} grid={} center=({},{}) overriddenCells={} suppressedGeometries={} "
                     "skyMatched={} persistentMatched={} gridCenter=({},{}) replacedForms={} missing={} retained={}",
                     state.handoffMode, gridLen, center->first, center->second, overridden, state.suppressedGeometries,
                     skyMatched, persistentMatched, gridCenter->first, gridCenter->second, next->replaced.size(),
                     next->missing, next->retained.size());
    }
    runtime.handoffBuiltMode = state.handoffMode;
    runtime.handoffBuiltGrid = gridLen;
    runtime.handoffCenter = center;
    runtime.handoffLastBuildFrame = runtime.frameNumber;
    UpdateLiveNativeRefs(world, *grid, &*next);
    runtime.handoffSuppressed.Replace(std::move(*next));
    runtime.handoffSuppressActive.store(true, std::memory_order_release);
}
void UpdateActiveCellWhitelist(RE::TESWorldSpace* world, RE::GridCellArray* grid) {
    if (!world || !grid || !grid->cells || !grid->length || !runtime.backend || !runtime.backend->IsDatasetReady()) {
        ClearActiveCellWhitelist();
        return;
    }
    const whitelist::Options opts{
        runtime.settings.activeCellWhitelistScope,
        runtime.settings.activeCellWhitelistAllowEnvMap,
        runtime.settings.activeCellWhitelistMinRing,
        runtime.settings.activeCellWhitelistAllowTwoSided,
    };
    const auto curCenter = GridCenter(*grid);
    const std::uint32_t worldId = world->GetFormID();
    const std::uint64_t sceneGen = runtime.backend->SceneGeneration();
    if (runtime.whitelistErrorBackoff.ShouldSkip(runtime.frameNumber, worldId, sceneGen, opts)) {
        return;
    }

    const bool activeNow = runtime.whitelistSuppressActive.load(std::memory_order_relaxed);
    const bool sessionInit = runtime.whitelistSession.Initialized();
    const bool optsChanged = runtime.whitelistBuiltOpts != opts;
    const bool worldOrGenChanged = runtime.whitelistWorldId != worldId || runtime.whitelistSceneGen != sceneGen;
    const bool centerChanged = runtime.whitelistCenter != curCenter || worldOrGenChanged;
    const bool hasEvents = whitelistEvents.HasPending();
    const bool hasImmediateFull = whitelistEvents.HasImmediateFullRebuild();
    const std::uint64_t sinceSync = runtime.frameNumber - runtime.whitelistLastEventSyncFrame;
    const std::uint64_t sinceValidity = runtime.frameNumber - runtime.whitelistLastValidityFrame;
    const std::uint64_t sinceTopoCheck = runtime.frameNumber - runtime.whitelistLastTopoCheckFrame;
    const std::uint64_t validityInterval =
        whitelist::ValidityPassIntervalFrames(runtime.whitelistStats.refsFadingIn, runtime.whitelistBuiltEmpty);

    // Recompute cached spin-exclusion list ONLY when world/sceneGen/spin-count changes (zero per-frame alloc/sort; LOW 7).
    const std::uint64_t prevSpinHash = runtime.whitelistLastSpinHash;
    const auto* concreteBackend = dynamic_cast<const NaniteRuntimeBackend*>(runtime.backend.get());
    const auto* spins = concreteBackend ? concreteBackend->Spins(worldId) : nullptr;
    const std::size_t spinSrcCount = spins ? spins->replacements.size() : 0u;
    if (runtime.whitelistCachedSpinsWorldId != worldId ||
        runtime.whitelistCachedSpinsSceneGen != sceneGen ||
        runtime.whitelistCachedSpinsSrcCount != spinSrcCount) {
        runtime.whitelistCachedSpins.clear();
        std::uint64_t h = 14695981039346656037ull;
        if (spins) {
            runtime.whitelistCachedSpins.reserve(spins->replacements.size() * 2u);
            for (const auto& pair : spins->replacements) {
                if (pair.live) runtime.whitelistCachedSpins.push_back(pair.live);
                if (pair.cooked) runtime.whitelistCachedSpins.push_back(pair.cooked);
            }
            std::sort(runtime.whitelistCachedSpins.begin(), runtime.whitelistCachedSpins.end());
            runtime.whitelistCachedSpins.erase(
                std::unique(runtime.whitelistCachedSpins.begin(), runtime.whitelistCachedSpins.end()),
                runtime.whitelistCachedSpins.end());
            for (const std::uint32_t id : runtime.whitelistCachedSpins) {
                h = (h ^ static_cast<std::uint64_t>(id)) * 1099511628211ull;
            }
        }
        runtime.whitelistCachedSpinsWorldId = worldId;
        runtime.whitelistCachedSpinsSceneGen = sceneGen;
        runtime.whitelistCachedSpinsSrcCount = spinSrcCount;
        runtime.whitelistLastSpinHash = h;
    }
    const bool spinChanged = sessionInit && (prevSpinHash != runtime.whitelistLastSpinHash);

    // Read uLargeRefLODGridSize on builds/topology checks rather than every steady frame (LOW 7).
    const bool checkRadiusNow = !sessionInit || optsChanged || centerChanged || spinChanged || sinceTopoCheck >= validityInterval;
    const int largeRefRadius = checkRadiusNow
        ? LargeRefGridRadius(static_cast<int>(grid->length))
        : runtime.whitelistLastLargeRefRadius;
    const bool radiusChanged = sessionInit && (runtime.whitelistLastLargeRefRadius != largeRefRadius);

    // Debounce ordinary dirty & overflow events; keep world/load/reset/opts/center/spin/radius changes immediate.
    bool needSync =
        !sessionInit || (!activeNow && !runtime.whitelistBuiltEmpty) ||
        optsChanged || centerChanged || spinChanged || radiusChanged || hasImmediateFull ||
        (hasEvents && (sinceSync >= whitelist::kEventDebounceFrames ||
                       whitelistEvents.TouchesPublished(runtime.whitelistFormIds)));

    // Cheap <= 26-cell topology readiness check at the validity cadence catches late refsFullyLoaded cells
    // or pending-cap overflows even if Skyrim emitted no further events (M2). Rate-limited by
    // whitelistLastTopoCheckFrame so a persistently >cap cell can never spin every frame.
    if (!needSync && sessionInit && sinceTopoCheck >= validityInterval) {
        runtime.whitelistLastTopoCheckFrame = runtime.frameNumber;
        if (runtime.whitelistSession.HasGridTopologyMismatch(*world, *grid, opts)) {
            needSync = true;
        }
    }
    const bool needValidity = !needSync && sessionInit && (sinceValidity >= validityInterval);

    if (needSync || needValidity) {
        const auto& spinExcluded = runtime.whitelistCachedSpins;
        HandoffGeometry next;
        auto pinFn = [](void* user, RE::BSGeometry* geom) {
            static_cast<HandoffGeometry*>(user)->pins.emplace_back(geom);
        };
        whitelist::CollectedWhitelist built{};
        whitelist::UpdateReport report{};
        const auto buildStart = std::chrono::steady_clock::now();
        if (needSync) {
            whitelistListeningEvents.store(true, std::memory_order_release);
            const auto batch = whitelistEvents.Drain();
            const bool forceFull = !sessionInit || optsChanged || worldOrGenChanged || spinChanged || radiusChanged;
            report = runtime.whitelistSession.Sync(
                *world, *grid, *runtime.backend, opts, sceneGen, largeRefRadius,
                spinExcluded, batch, forceFull, runtime.whitelistGameplayFrame, pinFn, &next, built);
            runtime.whitelistLastEventSyncFrame = runtime.frameNumber;
            if (report.mode == whitelist::UpdateMode::Full) {
                runtime.whitelistLastValidityFrame = runtime.frameNumber;
                runtime.whitelistLastTopoCheckFrame = runtime.frameNumber;
            }
        } else {
            report = runtime.whitelistSession.ValidateAdmitted(
                *world, *runtime.backend, opts, spinExcluded, runtime.whitelistGameplayFrame, pinFn, &next, built);
            runtime.whitelistLastValidityFrame = runtime.frameNumber;
        }
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - buildStart).count();

        if (report.mode == whitelist::UpdateMode::Full) {
            ++runtime.whitelistPerfFullBuilds;
            runtime.whitelistPerfFullMsSum += elapsedMs;
            runtime.whitelistPerfFullMsMax = std::max(runtime.whitelistPerfFullMsMax, elapsedMs);
        } else if (report.mode == whitelist::UpdateMode::Incremental) {
            ++runtime.whitelistPerfIncBuilds;
            runtime.whitelistPerfIncMsSum += elapsedMs;
            runtime.whitelistPerfIncMsMax = std::max(runtime.whitelistPerfIncMsMax, elapsedMs);
        } else if (report.mode == whitelist::UpdateMode::ValidityOnly) {
            ++runtime.whitelistPerfValPasses;
            runtime.whitelistPerfValMsSum += elapsedMs;
            runtime.whitelistPerfValMsMax = std::max(runtime.whitelistPerfValMsMax, elapsedMs);
        }

        // Only arm the 120-frame error backoff on genuine Sync/Validate failures, not temporary no-center returns (M-1).
        if (report.failed) {
            ClearActiveCellWhitelist();
            runtime.whitelistErrorBackoff.Arm(runtime.frameNumber, worldId, sceneGen, opts);
            return;
        }
        if (!runtime.whitelistSession.Initialized()) {
            ClearActiveCellWhitelist();
            return;
        }

        runtime.whitelistErrorBackoff.Clear();
        runtime.whitelistBuiltOpts = opts;
        runtime.whitelistWorldId = worldId;
        runtime.whitelistSceneGen = sceneGen;
        runtime.whitelistLastLargeRefRadius = largeRefRadius;
        runtime.whitelistCenter = curCenter;

        if (!report.snapshotChanged) {
            runtime.whitelistStats = runtime.whitelistSession.CurrentStats();
        } else {
            const std::uint32_t prevRefs = runtime.whitelistStats.refsAdmitted;
            runtime.whitelistLastBuildFrame = runtime.frameNumber;

            if (built.formIds.empty()) {
                on_visible::Router().ClearStaticWhitelist();
                const bool wasActive = runtime.whitelistSuppressActive.exchange(false, std::memory_order_release);
                if (wasActive) runtime.whitelistSuppressed.Replace({});
                runtime.whitelistFormIds.clear();
                runtime.whitelistLiveNativeFormIds.clear();
                ++runtime.whitelistVersion;
                runtime.whitelistFilteredLiveVer = UINT64_MAX;
                runtime.whitelistFilteredWlVer = UINT64_MAX;
                runtime.whitelistOverlapsLiveNative = false;
                runtime.whitelistStats = built.stats;
                runtime.whitelistBuiltEmpty = true;
                if (wasActive || optsChanged || centerChanged) {
                    spdlog::info(
                        "[Whitelist] frame={} active=false mode={} buildMs={:.2f} cells(scan={},reuse={},evict={}) "
                        "(0 eligible refs; scanned={} fading={} no3d={} rejCooked={} rejShape={})",
                        runtime.frameNumber, static_cast<unsigned>(report.mode), elapsedMs,
                        report.cellsScanned, report.cellsReused, report.cellsEvicted,
                        built.stats.refsScanned, built.stats.refsFadingIn, built.stats.refsPendingNo3d,
                        built.stats.refsRejectedCooked, built.stats.refsRejectedShape);
                    if (auto logger = spdlog::default_logger()) logger->flush();
                }
                return;
            }

            next.shapes = std::move(built.shapes);
            runtime.whitelistFormIds = std::move(built.formIds);
            ++runtime.whitelistVersion;
            runtime.whitelistStats = built.stats;
            runtime.whitelistBuiltEmpty = false;
            auto& router = on_visible::Router();
            router.DisarmStaticWhitelist();
            runtime.whitelistSuppressed.Replace(std::move(next));
            router.PublishStaticWhitelist(runtime.whitelistSuppressed.sortedPtrs);
            const bool wasActive = runtime.whitelistSuppressActive.exchange(true, std::memory_order_release);
            if (!wasActive) {
                runtime.whitelistLogStartFrame = runtime.frameNumber;
                runtime.whitelistLogStartNormal = runtime.whitelistSuppressedNormalDraws.load(std::memory_order_relaxed);
                runtime.whitelistLogStartDepth = runtime.whitelistSuppressedDepthDraws.load(std::memory_order_relaxed);
                runtime.whitelistLogStartEarly = router.ChannelSuppressed(early_suppress::Channel::StaticWhitelist);
                runtime.whitelistLogStartAuxSkips =
                    router.ChannelAuxPassSkips(early_suppress::Channel::StaticWhitelist);
                // Reset per-window build/validity accumulators on activation so pre-activation builds do not bleed in (L6).
                runtime.whitelistPerfFullBuilds = 0u;
                runtime.whitelistPerfFullMsSum = 0.0;
                runtime.whitelistPerfFullMsMax = 0.0;
                runtime.whitelistPerfIncBuilds = 0u;
                runtime.whitelistPerfIncMsSum = 0.0;
                runtime.whitelistPerfIncMsMax = 0.0;
                runtime.whitelistPerfValPasses = 0u;
                runtime.whitelistPerfValMsSum = 0.0;
                runtime.whitelistPerfValMsMax = 0.0;
            }
            const int refDelta = static_cast<int>(built.stats.refsAdmitted) - static_cast<int>(prevRefs);
            const bool majorChange = !wasActive || optsChanged || centerChanged || std::abs(refDelta) >= 5;
            const bool minorValidityChange = !majorChange && (report.validityEvicted > 0u || report.validityPromoted > 0u);
            if (majorChange || minorValidityChange) {
                const char* modeStr =
                    report.mode == whitelist::UpdateMode::Full ? "full"
                  : report.mode == whitelist::UpdateMode::Incremental ? "inc"
                  : report.mode == whitelist::UpdateMode::ValidityOnly ? "val" : "none";
                if (majorChange) {
                    spdlog::info(
                        "[Whitelist] frame={} active=true mode={} early={} near={} scope={} allowEnv={} minRing={} allow2Sided={} "
                        "buildMs={:.2f} cells(scan={},reuse={},evict={}) refEv={} val(chk={},pend={},evict={},promo={},upd={}) "
                        "refs={} (sky={}) shapes={} scanned={} fading={} no3d={} rejCooked={} rejShape={} "
                        "cat(mtn={},rock={},arch={},dng={},oth={}) zone(r0={},r1={},r2={},sky={})",
                        runtime.frameNumber, modeStr,
                        runtime.settings.activeCellEarlySuppress, runtime.settings.activeCellNearShadows,
                        opts.scope, opts.allowEnvMap, opts.minRing, opts.allowTwoSided,
                        elapsedMs, report.cellsScanned, report.cellsReused, report.cellsEvicted,
                        report.singleRefEvents,
                        report.validityCheckedAdmitted, report.validityCheckedPending,
                        report.validityEvicted, report.validityPromoted, report.validityUpdatedShapes,
                        built.stats.refsAdmitted, built.stats.skyRefsAdmitted, built.stats.shapesAdmitted,
                        built.stats.refsScanned, built.stats.refsFadingIn, built.stats.refsPendingNo3d,
                        built.stats.refsRejectedCooked, built.stats.refsRejectedShape,
                        built.stats.refsByCat[1], built.stats.refsByCat[2], built.stats.refsByCat[3],
                        built.stats.refsByCat[4], built.stats.refsByCat[0],
                        built.stats.refsByZone[0], built.stats.refsByZone[1], built.stats.refsByZone[2],
                        built.stats.refsByZone[3]);
                    if (auto logger = spdlog::default_logger()) logger->flush();
                } else {
                    // Minor (<5 ref) validity adjustments log without synchronous disk flush (L7).
                    spdlog::debug(
                        "[Whitelist] frame={} mode={} buildMs={:.2f} val(chk={},pend={},evict={},promo={},upd={}) refs={} shapes={}",
                        runtime.frameNumber, modeStr, elapsedMs,
                        report.validityCheckedAdmitted, report.validityCheckedPending,
                        report.validityEvicted, report.validityPromoted, report.validityUpdatedShapes,
                        built.stats.refsAdmitted, built.stats.shapesAdmitted);
                }
            }
        }
    }

    runtime.whitelistFrameActive.store(runtime.whitelistSuppressActive.load(std::memory_order_acquire),
                                       std::memory_order_release);
    ArmEarlySuppressIfEnabled();

    if (runtime.whitelistSuppressActive.load(std::memory_order_relaxed)) {
        const std::uint64_t elapsed = runtime.frameNumber - runtime.whitelistLogStartFrame;
        if (elapsed >= 120u) {
            auto& router = on_visible::Router();
            const std::uint64_t curN = runtime.whitelistSuppressedNormalDraws.load(std::memory_order_relaxed);
            const std::uint64_t curD = runtime.whitelistSuppressedDepthDraws.load(std::memory_order_relaxed);
            const std::uint64_t curE = router.ChannelSuppressed(early_suppress::Channel::StaticWhitelist);
            const std::uint64_t curAux = router.ChannelAuxPassSkips(early_suppress::Channel::StaticWhitelist);
            const double inv = 1.0 / static_cast<double>(elapsed);
            const double supN = static_cast<double>(curN - runtime.whitelistLogStartNormal) * inv;
            const double supD = static_cast<double>(curD - runtime.whitelistLogStartDepth) * inv;
            const double supE = static_cast<double>(curE - runtime.whitelistLogStartEarly) * inv;
            const std::uint64_t auxDelta = curAux - runtime.whitelistLogStartAuxSkips;
            const double fullAvgMs = runtime.whitelistPerfFullBuilds > 0u
                ? runtime.whitelistPerfFullMsSum / static_cast<double>(runtime.whitelistPerfFullBuilds) : 0.0;
            const double incAvgMs = runtime.whitelistPerfIncBuilds > 0u
                ? runtime.whitelistPerfIncMsSum / static_cast<double>(runtime.whitelistPerfIncBuilds) : 0.0;
            const double valAvgMs = runtime.whitelistPerfValPasses > 0u
                ? runtime.whitelistPerfValMsSum / static_cast<double>(runtime.whitelistPerfValPasses) : 0.0;
            spdlog::info(
                "[Whitelist] frame={} perf120 early={} earlyVis/f={:.1f} lateN/f={:.1f} lateD/f={:.1f} "
                "lateTotal/f={:.1f} auxSkips={} fullBuilds={} fullMsAvg={:.2f} fullMsMax={:.2f} "
                "incBuilds={} incMsAvg={:.2f} incMsMax={:.2f} valPasses={} valMsAvg={:.2f} valMsMax={:.2f} "
                "refs={} shapes={} xorInst={} fading={} no3d={}",
                runtime.frameNumber, router.IsStaticWhitelistArmed(), supE, supN, supD, supN + supD,
                auxDelta,
                runtime.whitelistPerfFullBuilds, fullAvgMs, runtime.whitelistPerfFullMsMax,
                runtime.whitelistPerfIncBuilds, incAvgMs, runtime.whitelistPerfIncMsMax,
                runtime.whitelistPerfValPasses, valAvgMs, runtime.whitelistPerfValMsMax,
                runtime.whitelistStats.refsAdmitted, runtime.whitelistStats.shapesAdmitted,
                runtime.backend->ActiveXorInstanceCount(), runtime.whitelistStats.refsFadingIn,
                runtime.whitelistStats.refsPendingNo3d);
            runtime.whitelistLogStartFrame = runtime.frameNumber;
            runtime.whitelistLogStartNormal = curN;
            runtime.whitelistLogStartDepth = curD;
            runtime.whitelistLogStartEarly = curE;
            runtime.whitelistLogStartAuxSkips = curAux;
            runtime.whitelistPerfFullBuilds = 0u;
            runtime.whitelistPerfFullMsSum = 0.0;
            runtime.whitelistPerfFullMsMax = 0.0;
            runtime.whitelistPerfIncBuilds = 0u;
            runtime.whitelistPerfIncMsSum = 0.0;
            runtime.whitelistPerfIncMsMax = 0.0;
            runtime.whitelistPerfValPasses = 0u;
            runtime.whitelistPerfValMsSum = 0.0;
            runtime.whitelistPerfValMsMax = 0.0;
        }
    }
}
void ClearShadowScene(bool dropGeoCache = true) {
    runtime.shadowRegistry.Clear();
    if (dropGeoCache)
        runtime.shadowRegistry.ClearGeometryCache();
    if (runtime.shadowScenePublished)
        runtime.backend->OnActiveShadowSceneCleared();
    runtime.shadowScenePublished = false;
}
void AcquireDevice() {
    auto* rd = Renderer::GetRendererDataSingleton();
    diagnostics::GameWindow(rd ? rd->renderWindows[0].hWnd : nullptr);
    auto* context = rd ? reinterpret_cast<ID3D11DeviceContext*>(rd->context) : nullptr;
    if (runtime.context.Get() == context)
        return;
    runtime.nativeLodTiles.SetCoverage(nullptr, false);
    if (runtime.activeAtStart) {
        activecell::experiment::Cancel();
        activecell::Reset();
    }
    if (runtime.settings.virtualTerrain) terrain::Reset();
    runtime.photoMode.ResetComparison();
    ClearHandoff();
    ClearActiveCellWhitelist();
    runtime.whitelistErrorBackoff.Clear();
    runtime.nearShadowsLogged = false;
    runtime.nearShadowsRejectLogged = false;
    ClearLiveNativeRefs();
    ClearShadowScene();
    if (runtime.haveDevice) {
        SettingsPanel::Shutdown();
        runtime.backend->OnShutdown();
    }
    runtime.haveDevice = false;
    runtime.unifiedVisAtStart = runtime.streamedMatAtStart = runtime.gpuBvhAtStart = runtime.compactPoolAtStart = runtime.bitstreamCompressionAtStart = false;
    runtime.gpuBvhMinClustersAtStart = 64u;
    runtime.snanV2FormatAtStart = runtime.compressedVramPoolAtStart = false;
    runtime.decodedCacheMBAtStart = 32u;
    runtime.ClearSnowCoverSrvs();
    runtime.context = context;
    runtime.grassBuffer = {};
    runtime.perf.SetDevice(nullptr);
    runtime.device.Reset();
    runtime.pass = {};
    runtime.worldId.reset();
    runtime.interiorReturn = false;
    if (!context)
        return;
    context->GetDevice(&runtime.device);
    runtime.perf.SetDevice(runtime.device.Get());
    diagnostics::WatchDevice(runtime.device.Get(), &ReportDriverReset);
    const auto hr = runtime.pass.Initialize(runtime.device.Get(), context);
    if (FAILED(hr)) {
        spdlog::error("Cannot isolate pipeline state (HRESULT {:08X})", static_cast<unsigned>(hr));
        return;
    }
    runtime.backend->OnDeviceReady(runtime.device.Get(), context, runtime.settings);
    runtime.unifiedVisAtStart = runtime.settings.unifiedVisBuffer;
    runtime.streamedMatAtStart = runtime.settings.streamedMaterials;
    runtime.gpuBvhAtStart = runtime.settings.gpuBvhCull;
    runtime.gpuBvhMinClustersAtStart = runtime.settings.gpuBvhMinClusters;
    runtime.compactPoolAtStart = runtime.settings.compactStreamingPool;
    runtime.bitstreamCompressionAtStart = runtime.settings.naniteBitstreamCompression;
    runtime.snanV2FormatAtStart = runtime.settings.snanV2Format;
    runtime.compressedVramPoolAtStart = runtime.settings.compressedVramPool;
    runtime.decodedCacheMBAtStart = runtime.settings.decodedCacheMB;
    runtime.haveDevice = true;
}

// Arm only after an accepted exterior main pass. A frame boundary clears the gate even
// on builds where only Begin or only End was installed. Worker threads never arm it.
thread_local bool ribbonActive{};
// Frame-local references to the exact output and depth views used for the main
// composite. They are never carried through a resize, menu or another frame.
struct WaterHorizonPass {
    ComPtr<ID3D11RenderTargetView> color;
    ComPtr<ID3D11DepthStencilView> depth;
    ComPtr<ID3D11Resource> postZ;
    D3D11_VIEWPORT viewport{};
    std::uint64_t frame{};
    viewer::NativeFogInput::Constants imageFog{};
    viewer::NativeFogInput::Constants exteriorFog{};
    ComPtr<ID3D11Resource> compositeNormals;
    ImageFogHistory candidate{};
    bool deferred{};
    bool enbActive{};
    ImageTraceMode traceMode{};
    std::uint32_t traceId{};
    std::unique_ptr<ImageStageTrace> trace;
} waterHorizon;
thread_local bool waterHorizonArmed{};

// One opt-in diagnostic frame (RibbonProbe=1). Watch two horizontal scanlines through
// the Dragonsreach roofs and the tree to the left. Copy before AND after the original
// draw, so an intervening fullscreen effect isn't attributed to the next geometry.
// No bindings change, and only the end-of-frame readback waits for the GPU.
struct RibbonCapture {
    // Reserve space for effects even when an early batch of ordinary geometry
    // exhausts its allowance. This path only runs for a single explicit trace.
    static constexpr UINT maxDraws = 1792;
    struct Sample {
        char name[96]{};
        UINT technique{}, shader{}, depthTest{}, depthFunction{}, write{};
        char depthTarget{'-'};
        UINT mainSlots{}, mainCopySlots{}, postSlots{}, otherSlots{};
    };
    std::array<Sample, maxDraws> samples{};
    UINT count{}, ordinary{}, dropped{}, x{}, y{}, w{}, h{}, colorBytes{}, rgbBytes{}, depthBytes{};
    UINT rows[2]{};
    DXGI_FORMAT colorFormat{}, depthFormat{};
    ComPtr<ID3D11Texture2D> target, colors, depth;
    ComPtr<ID3D11Resource> mainDepth, mainCopy, postZ;
    ComPtr<ID3D11Texture2D> copyStage, postStage;
    ComPtr<ID3D11DeviceContext> ctx;
    std::uint64_t frame{};

    // The synthetic entry separates our correction from the native fog draw.
    ComPtr<ID3D11Query> passed;
    UINT fogSample{maxDraws};

    void BeginRepair() {
        ComPtr<ID3D11Device> device;
        ctx->GetDevice(&device);
        if (count < maxDraws) {
            fogSample = count++;
            strcpy_s(samples[fogSample].name, "SkyrimNanite-FogRepair");
            CopyRows(fogSample, false);
        }
        D3D11_QUERY_DESC query{D3D11_QUERY_OCCLUSION, 0};
        if (SUCCEEDED(device->CreateQuery(&query, &passed)))
            ctx->Begin(passed.Get());
    }
    void EndRepair() const {
        if (passed)
            ctx->End(passed.Get());
        if (fogSample < maxDraws)
            CopyRows(fogSample, true);
    }

    void CopyRegion(UINT destY, UINT sourceY, UINT height) const {
        D3D11_BOX box{x, sourceY, 0, x + w, sourceY + height, 1};
        ctx->CopySubresourceRegion(colors.Get(), 0, 0, destY, 0, target.Get(), 0, &box);
    }
    void CopyRows(UINT draw, bool after) const {
        const UINT destY = 2 * h + 4 * draw + (after ? 2u : 0u);
        CopyRegion(destY, rows[0], 1);
        CopyRegion(destY + 1, rows[1], 1);
    }
    // Query the bindings left by SetupAndDrawPass, never touch renderer state.
    // A central draw routine may clear bindings before returning, so an empty
    // list is inconclusive. Match by underlying texture, not view identity.
    void RecordBindings(UINT draw) {
        auto& s = samples[draw];
        ComPtr<ID3D11DepthStencilView> dsv;
        ctx->OMGetRenderTargets(0, nullptr, &dsv);
        if (dsv) {
            ComPtr<ID3D11Resource> ds;
            dsv->GetResource(&ds);
            s.depthTarget = ds.Get() == mainDepth.Get() ? 'M' : ds.Get() == mainCopy.Get() ? 'C' :
                            ds.Get() == postZ.Get() ? 'Z' : '?';
        }
        ComPtr<ID3D11DepthStencilState> state;
        ctx->OMGetDepthStencilState(&state, nullptr);
        D3D11_DEPTH_STENCIL_DESC desc{};
        if (state)
            state->GetDesc(&desc);
        s.depthTest = state ? desc.DepthEnable != FALSE : 1;
        s.depthFunction = static_cast<UINT>(state ? desc.DepthFunc : D3D11_COMPARISON_LESS);
        s.write = state ? desc.DepthWriteMask != D3D11_DEPTH_WRITE_MASK_ZERO : 1;
        ID3D11ShaderResourceView* views[32]{};
        ctx->PSGetShaderResources(0, 32, views);
        for (UINT i = 0; i < 32; ++i) {
            if (!views[i])
                continue;
            ComPtr<ID3D11Resource> src;
            views[i]->GetResource(&src);
            D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
            views[i]->GetDesc(&srv);
            views[i]->Release();
            if (src.Get() == mainDepth.Get())
                s.mainSlots |= 1u << i;
            else if (src.Get() == mainCopy.Get())
                s.mainCopySlots |= 1u << i;
            else if (src.Get() == postZ.Get())
                s.postSlots |= 1u << i;
            else if (srv.Format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS || srv.Format == DXGI_FORMAT_R32_FLOAT ||
                     srv.Format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
                s.otherSlots |= 1u << i;
        }
    }
    bool Start(const SkyrimFrameSnapshot& f) {
        if (!f.mainRTV || !f.mainDSV || !f.context || !f.device)
            return false;
        frame = f.frameNumber;
        ctx = f.context;
        D3D11_RENDER_TARGET_VIEW_DESC rtv{};
        f.mainRTV->GetDesc(&rtv);
        colorFormat = rtv.Format;
        if (colorFormat == DXGI_FORMAT_R16G16B16A16_FLOAT) {
            colorBytes = 8;
            rgbBytes = 6;
        } else if (colorFormat == DXGI_FORMAT_R11G11B10_FLOAT || colorFormat == DXGI_FORMAT_R10G10B10A2_UNORM) {
            colorBytes = rgbBytes = 4;
        } else if (colorFormat == DXGI_FORMAT_R8G8B8A8_UNORM || colorFormat == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ||
                   colorFormat == DXGI_FORMAT_B8G8R8A8_UNORM || colorFormat == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) {
            colorBytes = 4;
            rgbBytes = 3;
        } else {
            return false;
        }
        ComPtr<ID3D11Resource> colorResource;
        f.mainRTV->GetResource(&colorResource);
        if (rtv.ViewDimension != D3D11_RTV_DIMENSION_TEXTURE2D || rtv.Texture2D.MipSlice ||
            FAILED(colorResource.As(&target)))
            return false;
        D3D11_TEXTURE2D_DESC desc{};
        target->GetDesc(&desc);
        const auto& v = f.viewport;
        if (!(v.Width >= 512 && v.Height >= 240 && v.TopLeftX >= 0 && v.TopLeftY >= 0 &&
              v.TopLeftX + v.Width <= desc.Width && v.TopLeftY + v.Height <= desc.Height))
            return false;
        // In display pixels at 5120x1440: x=2560..4160, y=80..560. The actual
        // kMAIN is often 3413x960 or uses a sub-viewport, so scale in both axes.
        x = static_cast<UINT>(v.TopLeftX + v.Width * 0.5f);
        y = static_cast<UINT>(v.TopLeftY + v.Height / 18.f);
        w = static_cast<UINT>(v.Width * 0.3125f);
        h = static_cast<UINT>(v.Height / 3.f);
        if (w > 2560 || h > 1440)
            return false;
        rows[0] = static_cast<UINT>(v.TopLeftY + v.Height * 232.f / 1440.f);
        rows[1] = static_cast<UINT>(v.TopLeftY + v.Height * 406.f / 1440.f);
        D3D11_TEXTURE2D_DESC stage{w, 2 * h + 4 * maxDraws, 1, 1, desc.Format, {1, 0},
                                 D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
        if (FAILED(f.device->CreateTexture2D(&stage, nullptr, &colors)))
            return false;
        CopyRegion(0, y, h);
        // D3D11 requires whole-subresource depth copies. Keep only a tight ROI
        // in the output and allow a colour-only capture if this view can't stage.
        ComPtr<ID3D11Texture2D> source;
        f.mainDSV->GetResource(&mainDepth);
        if (f.mainCopyDSV)
            f.mainCopyDSV->GetResource(&mainCopy);
        if (f.postZCopyDSV)
            f.postZCopyDSV->GetResource(&postZ);
        D3D11_DEPTH_STENCIL_VIEW_DESC dsv{};
        f.mainDSV->GetDesc(&dsv);
        if (dsv.ViewDimension == D3D11_DSV_DIMENSION_TEXTURE2D && !dsv.Texture2D.MipSlice &&
            (dsv.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || dsv.Format == DXGI_FORMAT_D32_FLOAT) &&
            SUCCEEDED(mainDepth.As(&source))) {
            source->GetDesc(&desc);
            if (desc.Width >= x + w && desc.Height >= y + h && desc.Width * desc.Height <= 10'000'000) {
                stage.Width = desc.Width;
                stage.Height = desc.Height;
                stage.Format = desc.Format;
                if (SUCCEEDED(f.device->CreateTexture2D(&stage, nullptr, &depth))) {
                    ctx->CopySubresourceRegion(depth.Get(), 0, 0, 0, 0, source.Get(), 0, nullptr);
                    depthFormat = dsv.Format;
                    depthBytes = 4;
                    auto copyDepth = [&](const ComPtr<ID3D11Resource>& resource, ComPtr<ID3D11Texture2D>& destination) {
                        ComPtr<ID3D11Texture2D> texture;
                        if (!resource || FAILED(resource.As(&texture)))
                            return;
                        D3D11_TEXTURE2D_DESC td{};
                        texture->GetDesc(&td);
                        if (td.Width == stage.Width && td.Height == stage.Height && td.Format == stage.Format &&
                            td.SampleDesc.Count == 1 && SUCCEEDED(f.device->CreateTexture2D(&stage, nullptr, &destination)))
                            ctx->CopySubresourceRegion(destination.Get(), 0, 0, 0, 0, texture.Get(), 0, nullptr);
                    };
                    copyDepth(mainCopy, copyStage);
                    copyDepth(postZ, postStage);
                }
            }
        }
        return true;
    }

    void Finish() {
        CopyRegion(h, y, h);
        auto dir = SKSE::log::log_directory();
        if (!dir)
            return;
        const auto name = std::format("SkyrimNanite-Ribbon-{}-{}-{}.bin", ::GetCurrentProcessId(), ::GetTickCount64(), frame);
        std::ofstream out(*dir / name, std::ios::binary | std::ios::noreplace);
        if (!out) {
            spdlog::warn("[Ribbon] Could not create {}", name);
            return;
        }
        // RBN1 little-endian uint32 header. Tightly packed, native DXGI texels in
        // order: kMAIN post-composite, kMAIN frame end, optional post-composite depth.
        const UINT header[]{0x314E4252u, x, y, w, h, static_cast<UINT>(colorFormat), colorBytes,
                            static_cast<UINT>(depthFormat), depthBytes, rows[0], rows[1]};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        ReadbackBudget budget;
        auto read = [&](ID3D11Texture2D* staging, UINT startX, UINT startY, UINT bytes, UINT height, bool trace) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            if (!budget.Map(ctx.Get(), staging, mapped))
                return false;
            struct Unmap {
                ID3D11DeviceContext* context;
                ID3D11Texture2D* texture;
                ~Unmap() { context->Unmap(texture, 0); }
            } unmap{ctx.Get(), staging};
            auto line = [&](UINT row) {
                return static_cast<const char*>(mapped.pData) + row * mapped.RowPitch;
            };
            for (UINT i = 0; i < height; ++i)
                out.write(line(startY + i) + startX * bytes, w * bytes);
            if (!trace)
                return out.good();
            auto changed = [&](UINT a, UINT b) {
                UINT n = 0;
                for (UINT i = 0; i < w; ++i)
                    n += std::memcmp(line(a) + i * bytes, line(b) + i * bytes, rgbBytes) != 0;
                return n;
            };
            for (UINT i = 0; i < count; ++i) {
                const UINT row = 2 * h + 4 * i;
                const UINT roof = changed(row, row + 2), tree = changed(row + 1, row + 3);
                const UINT prev0 = i ? row - 2 : rows[0] - y;
                const UINT prev1 = i ? row - 1 : rows[1] - y;
                const UINT gap0 = changed(prev0, row), gap1 = changed(prev1, row + 1);
                if (roof || tree || gap0 || gap1) {
                    const auto& s = samples[i];
                    spdlog::info("[Ribbon] kMAIN draw {} geom='{}' tech=0x{:X} shader={} changed rows={}/{} "
                                 "gap={}/{} dsv={} test={}/{} write={} srvMasks(M/C/Z/other)={:X}/{:X}/{:X}/{:X}",
                                 i, s.name, s.technique, s.shader, roof, tree, gap0, gap1, s.depthTarget,
                                 s.depthTest, s.depthFunction, s.write, s.mainSlots, s.mainCopySlots, s.postSlots, s.otherSlots);
                }
            }
            for (UINT i = 0; i < 2; ++i) {
                const UINT first = rows[i] - y;
                const UINT last = count ? 2 * h + 4 * count - 2 + i : first;
                spdlog::info("[Ribbon] y={} width={} draws={} composite->lastDraw={} lastDraw->end={} composite->end={}",
                             rows[i], w, count, changed(first, last), changed(last, h + first), changed(first, h + first));
            }
            return out.good();
        };
        bool ok = read(colors.Get(), 0, 0, colorBytes, 2 * h, true) &&
                        (!depth || read(depth.Get(), x, y, depthBytes, h, false));
        // RBX1 extension: optional kMAIN_COPY and post-Z planes in depthFormat,
        // then four native colour rows per draw (two before, two after).
        const UINT extra[]{0x31584252u, copyStage ? 1u : 0u, postStage ? 1u : 0u, count, dropped};
        out.write(reinterpret_cast<const char*>(extra), sizeof(extra));
        ok = ok && (!copyStage || read(copyStage.Get(), x, y, depthBytes, h, false)) &&
             (!postStage || read(postStage.Get(), x, y, depthBytes, h, false)) &&
             read(colors.Get(), 0, 2 * h, colorBytes, 4 * count, false);
        out.close();
        UINT64 samplesPassed{};
        if (passed && ctx->GetData(passed.Get(), &samplesPassed, sizeof(samplesPassed), 0) == S_OK)
            spdlog::info("[WaterHorizon] repair draw {} samples passed={}", fogSample, samplesPassed);
        spdlog::info("[Ribbon] file={} complete={} ROI=({}, {}) {}x{} color={} depth={} copyPlanes={}/{} dropped={}",
                     name, ok && out.good(), x, y, w, h, static_cast<UINT>(colorFormat),
                     static_cast<UINT>(depthFormat), extra[1], extra[2], dropped);
    }
};

struct RibbonTrace {
    bool logging{};
    unsigned effects{}, water{}, hidden{};
    std::unordered_set<std::string> names;
    std::unique_ptr<RibbonCapture> capture;
} ribbon;
void EndRibbonTrace() {
    if (waterHorizonArmed) {
        waterHorizonArmed = false;
        waterHorizon = {};
    }
    if (!ribbonActive)
        return;
    if (ribbon.logging) {
        if (auto capture = std::move(ribbon.capture)) {
            try {
                capture->Finish();
            } catch (const std::exception& e) {
                spdlog::warn("[Ribbon] readback failed: {}", e.what());
            }
        }
        spdlog::info("[Ribbon] post-world draws: effects={} water={} hidden={} namesLogged={}",
                     ribbon.effects, ribbon.water, ribbon.hidden, ribbon.names.size());
        ribbon.names.clear();
    }
    ribbonActive = false;
}

// There is a single writer at a time. Game tasks borrow RE objects only
// during the task. The render thread consumes plain data after publication.
struct ParentSample {
    std::shared_ptr<const world::ParentCatalog> catalog;
    std::vector<LiveParent> bindings;
    std::vector<std::uint32_t> words;
    ParentCounts counts{};
    std::atomic<bool> done{};
    bool sampled{};
    std::uint64_t generation{};

    std::vector<QuestBinding> questBindings;
    QuestReading quest;
    QuestGate::Time at{};
    bool full{};

    static std::optional<std::uint32_t> LiveSlot(const RE::TESFile* file) {
        if (!file) return {};
        if (file->IsLight()) {
            const auto index = file->GetSmallFileCompileIndex();
            if (index >= 0x1000u) return {};
            return 0xfe000000u | (std::uint32_t(index) << 12);
        }
        if (file->GetCompileIndex() >= 0xfeu) return {};
        return std::uint32_t(file->GetCompileIndex()) << 24;
    }

    void Read() {
        auto* data = RE::TESDataHandler::GetSingleton();
        if (!data || generation != saveGeneration.load() || Transitioning())
            return;
        auto lookup = [&](std::string_view name, bool light) -> std::optional<std::uint32_t> {
            auto* file = light ? data->LookupLoadedLightModByName(name) : data->LookupLoadedModByName(name);
            if (!file || file->IsLight() != light) return {};
            return LiveSlot(file);
        };
        auto read = [](std::uint32_t id, bool strict = false) -> ParentReading {
            auto ref = PinReference(id);
            if (!ref || ref->GetFormID() != id)
                return {};
            if (ref->IsDeleted() || !ref->IsPersistent())
                return {0u, ref->IsPersistent(), ref->IsDeleted(), false};
            if (strict && LiveSlot(ref->GetFile()) != world::ParentOwnerSlot(id)) return {};
            const auto* base = ref->GetBaseObject();
            return {base ? base->GetFormID() : 0u, true, false, ref->IsDisabled()};
        };
        if (full) {
            if (bindings.empty()) bindings = BindParents(*catalog, lookup);
            counts = SampleParents(bindings, std::span(words).first(viewer::RegularParentWords(*catalog)), read);
        }
        if (!catalog->questTrees.empty()) {
            if (full && questBindings.empty()) questBindings = BindQuestTrees(*catalog, lookup);
            at = QuestGate::Clock::now();
            quest = SampleQuestTrees(questBindings, [&](std::uint32_t id) { return read(id, true); },
                [&](std::size_t i, const QuestBinding& binding, bool disabled) {
                    const auto& t = catalog->questTrees[i];
                    const auto* tree = RE::TESForm::LookupByID<RE::TESObjectTREE>(binding.model);
                    if (!tree || tree->GetFormID() != binding.model || tree->IsDeleted() ||
                        LiveSlot(tree->GetFile()) != binding.modelWinner) return false;
                    const auto* path = tree->GetModel();
                    if (!path) return false;
                    auto p = world::NormalizeVirtualPath(path);
                    if (p.empty()) return false;
                    if (!p.starts_with("meshes\\")) p = "meshes\\" + p;
                    if (world::QuestPathHash(p, t.sourceHash) != t.pathHash) return false;
                    bool present{};
                    const auto child = PinReference(binding.reference, &present);
                    if (!present) return true; // The city is normally unloaded from the exterior.
                    if (!child || child->IsDeleted() || child->GetBaseObject() != tree) return false;
                    const auto* space = child->GetWorldspace();
                    if (!space) return false;
                    const auto pos = child->GetPosition();
                    const auto rot = child->GetAngle();
                    return MatchesQuestChild(binding, t,
                        {child->GetFormID(), tree->GetFormID(), space->GetFormID(), LiveSlot(child->GetFile()),
                         {pos.x, pos.y, pos.z}, {rot.x, rot.y, rot.z}, child->GetScale(), child->IsDisabled()},
                        disabled);
                });
        }
        sampled = generation == saveGeneration.load() && !Transitioning();
    }
};

struct ParentTracking {
    std::shared_ptr<ParentSample> sample;
    // Never inspect the worker's words while it is sampling. The renderer
    // must be able to expire a stale result even if the queue is blocked.
    std::vector<std::uint32_t> published;
    QuestGate gate;
    std::optional<QuestReading> lastReading;
    QuestGate::Time next{}, nextFull{};
    std::uint32_t lastResolved{};
    bool pending{}, tracking{}, reported{}, questLive{};

    void Update(bool ready, std::uint32_t currentWorld) {
        const auto source = ready ? runtime.backend->GetParentCatalog() : nullptr;
        if (!source || source->parents.empty() || source->worldspaceFormId != runtime.worldId.value_or(0)) {
            if (sample) *this = {};
            return;
        }
        const auto epoch = saveGeneration.load();
        const bool eligible = runtime.settings.trackEnableParents && runtime.exteriorFrame && !runtime.inInterior &&
                              runtime.settings.enabled && !resetPending.load() && !parentLoadPending.load() &&
                              currentWorld == source->worldspaceFormId;
        const bool live = eligible && !source->questTrees.empty();
        const bool fresh = !sample || sample->catalog != source || tracking != runtime.settings.trackEnableParents ||
                           sample->generation != epoch;
        if (fresh || questLive != live) {
            // Severs any weak queued job on a load or on either edge of a
            // warm interior / loading-screen transition. Preserve ordinary
            // verified parent state only within the same save and dataset.
            sample = std::make_shared<ParentSample>();
            sample->catalog = source;
            sample->generation = epoch;
            tracking = runtime.settings.trackEnableParents;
            if (fresh) published = viewer::InitialParentMask(*source, tracking);
            if (!source->questTrees.empty()) published.back() = 0;
            sample->words = published;
            questLive = live;
            gate = {};
            lastReading.reset();
            nextFull = next = {};
            pending = reported = false;
            if (!runtime.backend->SetParentMask(*source, published)) {
                *this = {};
                return;
            }
            if (runtime.photoMode.state.handoffMode) cellsDirty.store(true);
        }
        if (!eligible) return;
        const auto now = QuestGate::Clock::now();
        if (live) {
            gate.Expire(now);
            if (published.back() != gate.visible) {
                published.back() = gate.visible;
                if (!runtime.backend->SetParentMask(*source, published)) {
                    *this = {};
                    return;
                }
                spdlog::info("[QuestTree] expired visible=00");
            }
        }
        if (pending) {
            if (!sample->done.load(std::memory_order_acquire))
                return;
            pending = false;
            const bool valid = sample->sampled && sample->generation == saveGeneration.load() && !resetPending.load() &&
                               !parentLoadPending.load();
            if (valid && sample->full) {
                std::copy_n(sample->words.begin(), viewer::RegularParentWords(*source), published.begin());
            }
            if (live) {
                const auto observed = valid ? sample->quest : QuestReading{};
                gate.Observe(observed, sample->at, now);
                if (lastReading != observed || gate.visible != published.back())
                    spdlog::info("[QuestTree] bound={} enabled={:02X} missing={:02X} badModel={:02X} visible={:02X}",
                                 sample->questBindings.size(), observed.enabled, observed.missing,
                                 observed.badModel, gate.visible);
                lastReading = observed;
                published.back() = gate.visible;
            }
            if ((valid || live) && !runtime.backend->SetParentMask(*source, published)) {
                *this = {};
                return;
            }
            if (valid && sample->full) {
                const auto& c = sample->counts;
                if (c.changes && runtime.photoMode.state.handoffMode) cellsDirty.store(true);
                // A marker can become unreadable without altering a visibility bit.
                // Retain the prior bits, but expose the loss (and recovery) in traces.
                const bool coverageChanged = !reported || lastResolved != c.resolved;
                if (coverageChanged || c.changes)
                    spdlog::info("[EnableParents] world={:08X} resolved={}/{} disabled={} changes={} words={}",
                                 source->worldspaceFormId, c.resolved, source->parents.size(), c.disabled,
                                 c.changes, sample->words.size());
                if (coverageChanged) {
                    for (std::size_t n = 0; n < std::min(c.failed, c.examples.size()); ++n) {
                        const auto& [i, r] = c.examples[n];
                        const auto& p = sample->bindings[i];
                        spdlog::info("[ParentFallback] cooked={:08X} live={:08X} expectedBase={:08X} "
                                     "actualBase={:08X} persistent={} deleted={}",
                                     source->parents[i].formId, p.reference, p.base, r.base, r.persistent, r.deleted);
                    }
                }
                lastResolved = c.resolved;
                reported = true;
            }
        }
        if (now < next) return;
        next = now + (live ? QuestGate::period : std::chrono::seconds(1));
        if (auto* tasks = SKSE::GetTaskInterface()) {
            sample->full = now >= nextFull;
            if (sample->full) nextFull = now + std::chrono::seconds(1);
            sample->quest = {};
            sample->done.store(false, std::memory_order_relaxed);
            sample->sampled = false;
            tasks->AddTask([weak = std::weak_ptr<ParentSample>(sample)] {
                if (const auto job = weak.lock()) {
                    try {
                        job->Read();
                    } catch (const std::exception& e) {
                        spdlog::warn("[EnableParents] sampling failed: {}", e.what());
                    }
                    job->done.store(true, std::memory_order_release);
                }
            });
            pending = true;
        }
    }
} parentTracking;

RE::Setting* FindNativeSetting(const char* key) {
    if (auto* prefs = RE::INIPrefSettingCollection::GetSingleton())
        if (auto* setting = prefs->GetSetting(key)) return setting;
    auto* ini = RE::INISettingCollection::GetSingleton();
    return ini ? ini->GetSetting(key) : nullptr;
}

void TraceFrameBoundary(bool foreground, bool inGame) {
    // Same render thread as Dispatch. Log the completed interval before loading
    // a new grid or resetting render results. Keep fixed benchmarks uninstrumented.
    const auto& cfg = runtime.settings;
    const bool enabled = foreground && inGame && !cfg.benchmarkRun &&
                         (cfg.smoothCellHandoff || cfg.objectHandoff || cfg.traversalRun || cfg.walkTrace);
    if (!enabled && !frameHitch.Active()) return;
    const auto sample = frameHitch.Boundary(runtime.frameNumber, enabled, FrameHitch::Clock::now());
    if (!sample || !runtime.exteriorFrame || runtime.inInterior) return;
    using Part = FrameHitch::Part;
    const auto& s = *sample;
    const auto center = runtime.liveNativeCenter;
    int playerCellX = -999, playerCellY = -999;
    if (auto* player = RE::PlayerCharacter::GetSingleton()) {
        const auto pos = player->GetPosition();
        if (std::abs(pos.x) < 32768.f * 4096.f && std::abs(pos.y) < 32768.f * 4096.f) {
            playerCellX = static_cast<int>(std::floor(pos.x / 4096.f));
            playerCellY = static_cast<int>(std::floor(pos.y / 4096.f));
        }
    }
    spdlog::info("[Hitch] frame={} world={:08X} center=({},{}) playerCell=({},{}) cells={} liveRefs={} drew={} private={} "
                 "intervalMs={:.2f} baselineMs={:.2f} prepareMs={:.2f} parentsMs={:.2f} cellsMs={:.2f} refsMs={:.2f} scans={} "
                 "mainMs={:.2f} reflectionMs={:.2f} imageMs={:.2f} worldHookMs={:.2f} reflFinishMs={:.2f} "
                 "otherFinishMs={:.2f} shadowHookMs={:.2f} beginHookMs={:.2f} endHookMs={:.2f} betweenMs={:.2f} "
                 "otherMs={:.2f} grassUpdates={} grassInMainMs={:.2f} streamInMainMs={:.2f} "
                 "streamWaitMs={:.2f} streamed={} pending={} poolBlocked={} skipped={}",
                 s.frame, runtime.worldId.value_or(0), center ? center->first : -999, center ? center->second : -999,
                 playerCellX, playerCellY, runtime.realCells.excludedCount, runtime.liveNativeFormIds.size(),
                 runtime.mainPassReady, runtime.privateMain, s.totalMs, s.baselineMs, s[Part::Prepare], s[Part::Parents],
                 s[Part::Cells], s[Part::Refs], s.scans, s[Part::Main], s[Part::Reflection], s[Part::Image],
                 s[Part::World], s[Part::ReflectionFinish], s[Part::OtherFinish], s[Part::Shadow], s[Part::BeginHook],
                 s[Part::End], s[Part::Between], s[Part::Other], s.grassUpdates, s.grassMs, s.streamMs, s.streamWaitMs,
                 s.streamed, s.pending, s.poolBlocked, s.skipped);
}

// Sample the player directly. When the renderer is off Dispatch can return
// before updating live references, so its cached cell center can be stale.
// Player crossings and completion of a grid load are separate events.
void TraceWalk(std::uint32_t world) {
    auto& last = runtime.walk;
    if (!runtime.settings.walkTrace || !frameHitch.Active() || !world || !runtime.exteriorFrame) {
        last.world = 0;
        return;
    }
    auto* player = RE::PlayerCharacter::GetSingleton();
    if (!player) return;
    const auto p = player->GetPosition();
    if (!(std::abs(p.x) < 32768.f * 4096.f && std::abs(p.y) < 32768.f * 4096.f && std::isfinite(p.z))) return;
    const int x = static_cast<int>(std::floor(p.x / 4096.f));
    const int y = static_cast<int>(std::floor(p.y / 4096.f));
    const auto now = FrameHitch::Clock::now();
    const auto filter = drawFilter.load(std::memory_order_relaxed);
    const bool enabled = runtime.settings.enabled;
    if (last.world == world && last.x == x && last.y == y && last.enabled == enabled &&
        last.filter == filter && now < last.next) return;
    last = {world, filter, enabled, x, y, now + std::chrono::milliseconds(500)};
    spdlog::info("[Walk] frame={} world={:08X} enabled={} filter={} cell=({},{}) player=({:.2f},{:.2f},{:.2f}) yawRad={:.4f}",
                 runtime.frameNumber, world, enabled, filter, x, y, p.x, p.y, p.z, player->GetAngle().z);
}

void PrepareFrame() {
    Progress(Phase::Prepare);
    if (!runtime.endInstalled) EndWhitelistFrame(); // Begin-only fallback.
    if (runtime.activeAtStart) {
        census::End(); // Begin-only fallback.
        activecell::Synchronize();
    }
    whitelist_census::End(); // Begin-only fallback.
    EndRibbonTrace();
    if (!lateReady.load() || runtime.stopped)
        return;
    renderThread.store(::GetCurrentThreadId(), std::memory_order_relaxed);
    if (auto* main = RE::Main::GetSingleton(); main && main->GetRuntimeData().quitGame) {
        if (runtime.activeAtStart) {
            activecell::experiment::Cancel();
            activecell::Reset();
        }
        whitelist_census::End();
        runtime.stopped = true;
        runtime.enb = {};
        if (runtime.settings.virtualTerrain) terrain::Reset();
        diagnostics::Stop();
        runtime.photoMode.Reset();
        ClearHandoff();
        ClearActiveCellWhitelist();
        parentTracking = {};
        ClearShadowScene();
        UpdateCull(nullptr);
        if (runtime.haveDevice)
            runtime.backend->OnShutdown();
        SettingsPanel::Shutdown();
        runtime.liveCook.Stop();
        runtime.cacheWorker.Stop();
        runtime.lastChildMaskWorld = 0;
        runtime.lastChildMaskCenter.reset();
        runtime.lastChildMaskGridLen = 0;
        runtime.groundNoise.Shutdown();
        runtime.lastGroundNoiseWanted.reset();
        runtime.ClearSnowCoverSrvs();
        runtime.haveDevice = false;
        runtime.unifiedVisAtStart = runtime.streamedMatAtStart = runtime.gpuBvhAtStart = runtime.compactPoolAtStart = runtime.bitstreamCompressionAtStart = false;
        runtime.gpuBvhMinClustersAtStart = 64u;
        runtime.snanV2FormatAtStart = runtime.compressedVramPoolAtStart = false;
        runtime.decodedCacheMBAtStart = 32u;
        if (auto logger = spdlog::default_logger())
            logger->flush();
        return;
    }
    AcquireDevice();
    const bool foreground = PollHotkeys();
    auto requests = photo::Consume();
    const auto& command = requests.command;
    if (command == photo::Command::ToggleRenderer && !photo::Locked(runtime.settings))
        ToggleRenderer();
    auto* tes = RE::TES::GetSingleton();
    auto* ui = RE::UI::GetSingleton();
    const bool mainMenu = ui && ui->IsMenuOpen(RE::MainMenu::MENU_NAME);
    const bool loading = loadingMenuOpen.load() || (ui && ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME));
    diagnostics::Pause(!ui || mainMenu || ui->GameIsPaused());
    diagnostics::Loading(loading || parentLoadPending.load());
    TraceFrameBoundary(foreground, !mainMenu && !loading && !parentLoadPending.load() && !resetPending.load() &&
                                   tes && !tes->interiorCell);
    const HitchScope prepare(FrameHitch::Part::Prepare);
    // Capture the completed frame's render results before resetPending or a world
    // transition clears runtime.mainPassReady for the next frame's UpdateCull.
    const bool prevMainPassReady = runtime.mainPassReady;
    const bool prevPrivateMain = runtime.privateMain;
    const bool prevExteriorWorldRendered = std::exchange(runtime.exteriorWorldRendered, false);
    if (resetPending.exchange(false)) {
        if (runtime.activeAtStart) {
            activecell::experiment::Cancel();
            activecell::Reset();
        }
        whitelist_census::End();
        ClearActiveCellWhitelist();
        if (runtime.settings.virtualTerrain) terrain::Reset();
        runtime.photoMode.Reset();
        requests = {};
        verifiedFog = {};
        runtime.reflectionGate.Reset();
        ClearShadowScene();
        runtime.worldId.reset();
        runtime.interiorReturn = false;
        runtime.interiorCellId = 0;
        runtime.nullExteriorFrames = 0;
        runtime.resumedHoldFrames = 0;
    }
    // kPreLoadGame can arrive while the previous save is still on screen.
    // Never start verification or submit draws for that old exterior.
    const bool inactive = mainMenu || parentLoadPending.load();
    if (!inactive && !loading)
        if (const auto* notice = staleNotice.exchange(nullptr))
            RE::SendHUDMessage::ShowHUDMessage(notice);
    auto* world = inactive ? nullptr : Exterior();
    if (runtime.activeAtStart) {
        const bool reference = runtime.settings.benchmarkReferenceOnly;
        if (loading || Transitioning() || !world || !tes || !tes->gridCells || (!reference && !runtime.settings.enabled)) {
            activecell::experiment::Cancel();
            activecell::Reset();
        } else if (ui && !ui->GameIsPaused()) {
            const bool confirm = activecell::Confirm(runtime.frameNumber);
            const bool trial = !reference && !confirm && runtime.beginInstalled && runtime.endInstalled &&
                activecell::experiment::Begin(*world, *tes->gridCells, runtime.context.Get(), runtime.frameNumber);
            if (!trial && (confirm || runtime.frameNumber % (reference ? 90 : 15) == 0))
                census::Begin(*world, *tes->gridCells, runtime.frameNumber, runtime.context.Get(), reference);
        } else activecell::experiment::Cancel();
    }
    if (runtime.settings.activeCellWhitelistCensus && !loading && !Transitioning() && world && tes &&
        tes->gridCells && runtime.frameNumber % 30 == 0) {
        whitelist_census::Begin(*world, *tes->gridCells, runtime.frameNumber, runtime.backend.get(),
                                ui && ui->GameIsPaused());
    }
    auto* interiorCell = (!inactive && !loading && tes) ? tes->interiorCell : nullptr;
    const auto gridId = world ? world->GetFormID() : 0;
    const auto it = runtime.children.find(gridId);
    const auto* child = it == runtime.children.end() ? nullptr : &it->second;
    const auto* dataset = child ? child->dataset : world;
    const auto id = dataset ? dataset->GetFormID() : 0;
    const auto cellId = interiorCell ? interiorCell->GetFormID() : 0;
    if (!loading && !inactive) {
        const auto* player = RE::PlayerCharacter::GetSingleton();
        const auto pos = player ? player->GetPosition() : RE::NiPoint3{};
        auto index = [](float p) { return std::abs(p) < 32768.f * 4096.f ? int(std::floor(p / 4096.f)) : 0; };
        diagnostics::Location(gridId, index(pos.x), index(pos.y));
    }
    const bool keepWarm =
        shadow::KeepExteriorWarm(runtime.worldId.value_or(0) != 0, world != nullptr, tes && tes->interiorCell, mainMenu,
                                 loading, runtime.nullExteriorFrames);
    const bool entering = !inactive && runtime.worldId.value_or(0) && !id && tes && tes->interiorCell;
    const bool hotLoaded = id && runtime.liveCook.ConsumeReady(id);
    if (hotLoaded) spdlog::info("[Cache] Hot-loading newly built worldspace {:08X} live", id);
    // Auto follows loading screens. Explicit panel actions use the same async transition.
    bool seasonChanged = false;
    // The game can finish a loading screen without drawing a frame, so count them too.
    const auto screen = loadingScreens.load();
    auto& seasonSession = runtime.seasonSession;
    // With no exterior there is nothing to reload. Remember the choice for the next entry.
    if (!id && seasonSession.pending) seasonSession.Consume(0, false);
    const bool transition = loading || hotLoaded || runtime.worldId != id || runtime.seasonScreen != screen;
    if (id && (transition || seasonSession.pending)) {
        runtime.seasonScreen = screen;
        Progress(Phase::Season);
        if (transition) seasonSession.Follow(CurrentSeason());
        bool requested = false;
        if (seasonSession.pending) {
            const auto month = CalendarMonth();
            std::scoped_lock lock(seasonLock);
            requested = seasonSession.Consume(seasons.Calendar(month), true);
        }
        const auto season = seasonSession.Target(runtime.settings.seasons);
        if (requested || season != runtime.season || runtime.worldId != id || hotLoaded) {
            seasonChanged = runtime.backend->SetSeason(id, SeasonTracker::Folder(season));
            // Probe only at world/season changes, never while drawing the settings window.
            if (seasons.Detected()) runtime.cachedSeasons = runtime.backend->CachedSeasons(id);
        }
        if (runtime.activeAtStart && (seasonChanged || season != runtime.season)) activecell::Invalidate();
        runtime.season = season;
    }
    UpdateLighting(id && !loading);
    Progress(Phase::Transition);
    // Limit DXGI queries to entry, exit and occasional checks indoors.
    const bool checkBudget = entering || (runtime.interiorReturn && (id || runtime.frameNumber % 120 == 0));
    const bool discard = inactive || !runtime.settings.enabled || (checkBudget && !runtime.perf.CanKeepExterior(id != 0));
    // SceneBuilder filters TREE placements on load. Replace even a pending scene before
    // UpdateCull can suppress native LOD using the new policy. A grid-only change reuses it.
    const bool treesChanged = id && runtime.worldId == id && runtime.datasetExcludesTrees != runtime.settings.ExcludesTrees();
    const bool gridOnly = !hotLoaded && !treesChanged && id && runtime.worldId == id && runtime.gridWorldId != gridId && !seasonChanged;
    if (runtime.haveDevice && (gridOnly || hotLoaded || treesChanged || (!keepWarm && runtime.worldId != id) ||
                               (runtime.interiorReturn && discard) || (seasonChanged && runtime.worldId == id))) {
        if (treesChanged && runtime.activeAtStart) activecell::Invalidate();
        ClearShadowScene();
        parentTracking = {};
        verifiedFog = {};
        runtime.reflectionGate.Reset();
        runtime.photoMode.ResetComparison();
        ClearHandoff();
        ClearLiveNativeRefs();
        liveNativeRefsDirty.store(true, std::memory_order_relaxed);
        runtime.realCells.Reset(id);
        runtime.cells = runtime.grassCells = runtime.realCells;
        runtime.lastChildMaskWorld = 0;
        runtime.lastChildMaskCenter.reset();
        runtime.lastChildMaskGridLen = 0;
        cellsDirty.store(true);
        runtime.mainPassReady = false;
        runtime.resumedHoldFrames = 0;
        const auto change = discard ? WorldChange::Replace :
                            entering ? WorldChange::EnterInterior :
                            runtime.interiorReturn && id ? WorldChange::ReturnFromInterior : WorldChange::Replace;
        runtime.interiorReturn = change == WorldChange::EnterInterior;
        runtime.gridWorldId = gridId;
        runtime.child = child;
        runtime.firstGridDraw = gridOnly || child;
        runtime.gridStart = {};
        if (gridOnly) {
            runtime.backend->OnGridWorldChanged();
        } else {
            const char* name = dataset ? dataset->GetFormEditorID() : nullptr;
            // Do not fill the graphics card with a world that can only be drawn after a restart.
            runtime.backend->OnWorldspaceChanged(runtime.lighting.UntilRestart() ? 0u : id, name ? name : "", runtime.settings, change);
            runtime.datasetExcludesTrees = runtime.settings.ExcludesTrees();
        }
        runtime.worldId = id;
        shadowImmediateDirty.store(true, std::memory_order_release);
        runtime.perf.Reset(filteredShadowDraws.load(std::memory_order_relaxed),
                           filteredLocalShadowDraws.load(std::memory_order_relaxed));
    }
    if (runtime.haveDevice && runtime.interiorCellId != cellId) {
        ClearShadowScene();
        runtime.interiorCellId = cellId;
        shadowImmediateDirty.store(true, std::memory_order_release);
        runtime.perf.Reset(filteredShadowDraws.load(std::memory_order_relaxed),
                           filteredLocalShadowDraws.load(std::memory_order_relaxed));
    }
    runtime.exteriorFrame = world && !loading && (!child || (tes && tes->gridCells && tes->gridCells->cells));
    // Only after the loading screen has really entered an uncached exterior.
    // The builder already checked LAND, references, bounds and inheritance.
    if (runtime.exteriorFrame && !child && runtime.settings.enabled && !runtime.visitCandidates.empty() &&
        runtime.checkedVisit != gridId) {
        runtime.checkedVisit = gridId;
        auto& candidates = runtime.visitCandidates;
        const auto visit = std::ranges::find(candidates, gridId, &autocook::Candidate::id);
        if (visit != candidates.end()) {
            const auto chosen = *visit;
            candidates.erase(visit);
            if (runtime.inGameCookEnabled && runtime.startup.automatic && !runtime.startup.cache.empty() &&
                !runtime.liveCook.Running() && !runtime.cacheWorker.Cleaning()) {
                (void)runtime.liveCook.Start(runtime.startup, chosen);
            } else if (!autocook::QueueVisit(runtime.startup.profile, chosen)) {
                spdlog::warn("[Cache] Could not queue visit to {}", chosen.editor);
            }
        }
    }
    if (runtime.firstGridDraw && runtime.exteriorFrame && runtime.gridStart == std::chrono::steady_clock::time_point{}) {
        runtime.gridStart = std::chrono::steady_clock::now();
        spdlog::info("[ParentLOD] exterior frame={} grid={:08X} dataset={:08X}", runtime.frameNumber, gridId, id);
    }
    runtime.inInterior = interiorCell != nullptr;
    runtime.enb.BeginFrame(runtime.haveDevice && runtime.settings.enabled && runtime.exteriorFrame && !runtime.inInterior);
    runtime.shadowFrame = !mainMenu && !loading && (world != nullptr || interiorCell != nullptr);
    if (runtime.haveDevice && !inactive && id && runtime.worldId == id &&
        (runtime.backend->HasPendingDataset() || runtime.backend->NeedsAtlasReload(runtime.settings))) {
        Progress(Phase::Upload);
        D3D11StateGuard guard(runtime.pass);
        if (guard)
            runtime.backend->PollPendingDataset(runtime.settings);
    }
    const bool datasetReadyNow = runtime.backend->IsDatasetReady();
    {
        Progress(Phase::Parents);
        const HitchScope parents(FrameHitch::Part::Parents);
        parentTracking.Update(datasetReadyNow || runtime.settings.UsesPrewarm(), id);
    }
    if (datasetReadyNow && !runtime.lastDatasetReady) {
        liveNativeRefsDirty.store(true, std::memory_order_relaxed);
        whitelistEvents.MarkImmediateFullRebuild();
        if (runtime.settings.shadowBatchIncludeAlphaTest)
            shadowImmediateDirty.store(true, std::memory_order_release);
    }
    runtime.lastDatasetReady = datasetReadyNow;
    const bool anyShadowHook =
        runtime.shadowHooksInstalled || runtime.frustumHookInstalled || runtime.parabolicHookInstalled;
    const bool batch =
        anyShadowHook && runtime.settings.enabled &&
        (runtime.settings.enableShadowCascadeBatching || runtime.settings.enablePointSpotShadowBatching);
    if (!batch) {
        if (runtime.shadowScenePublished) {
            ClearShadowScene();
            shadowImmediateDirty.store(true, std::memory_order_release);
        } else {
            runtime.shadowRegistry.ClearGeometryCache();
        }
    }
    const auto shadowNowMs = shadow::ShadowRebuildDebounce::SteadyNowMs();
    if (shadowImmediateDirty.exchange(false, std::memory_order_acq_rel)) {
        runtime.shadowReadbackRetries = 0u;
        runtime.shadowDebounce.MarkImmediate();
    }
    const auto cellSeq = shadowCellEventSeq.load(std::memory_order_acquire);
    if (cellSeq != runtime.lastShadowCellSeq) {
        runtime.lastShadowCellSeq = cellSeq;
        runtime.shadowReadbackRetries = 0u;
        runtime.shadowDebounce.MarkCellEvent(shadowNowMs);
    }
    std::uint32_t coalescedCellEvents = 0u;
    if (batch && runtime.haveDevice && runtime.shadowFrame &&
        runtime.shadowDebounce.ConsumeReady(shadowNowMs,
                                            shadow::ShadowRebuildDebounce::kDefaultQuietMs,
                                            shadow::ShadowRebuildDebounce::kDefaultMaxWaitMs,
                                            &coalescedCellEvents)) {
        ClearShadowScene(/*dropGeoCache=*/false);
        std::vector<ShadowMeshData> meshes;
        std::vector<ShadowInstanceData> instances;
        Progress(Phase::Shadows);
        runtime.shadowRegistry.RebuildFromActiveScene(
            runtime.device.Get(), runtime.context.Get(), world, interiorCell, runtime.settings.shadowBatchIncludeTrees,
            runtime.settings.shadowBatchIncludeAlphaTest, meshes, instances, runtime.backend.get());
        if (runtime.shadowRegistry.LastRebuildTimedOut()) {
            if (runtime.shadowReadbackRetries < 3u) {
                ++runtime.shadowReadbackRetries;
                runtime.shadowDebounce.MarkCellEvent(shadow::ShadowRebuildDebounce::SteadyNowMs());
            }
        } else {
            runtime.shadowReadbackRetries = 0u;
        }
        if (coalescedCellEvents > 0u) {
            spdlog::debug("[Shadow] Coalesced {} cell attach/load events into 1 shadow scene rebuild",
                          coalescedCellEvents);
        }
        if (!shadowImmediateDirty.load(std::memory_order_acquire) && !resetPending.load()) {
            const bool useShadowDag = runtime.settings.naniteShadowLod ||
                                      runtime.settings.naniteShadowSwRaster ||
                                      runtime.settings.naniteVsmPageCache ||
                                      runtime.settings.multiViewCull;
            runtime.backend->OnActiveShadowSceneChanged(std::move(meshes), std::move(instances), useShadowDag);
            runtime.shadowScenePublished = true;
        }
    }
    if (runtime.frameNumber && runtime.frameNumber % 600 == 0 && batch)
        spdlog::info("Frame {} shadow draws suppressed: directional={} local={}", runtime.frameNumber,
                     filteredShadowDraws.load(), filteredLocalShadowDraws.load());
    runtime.perf.RecordFrame(runtime.frameNumber, runtime.shadowFrame, runtime.inInterior,
                             runtime.settings.enableShadowCascadeBatching,
                             runtime.settings.enablePointSpotShadowBatching, runtime.settings.shadowBatchIncludeTrees,
                             runtime.settings.shadowBatchIncludeAlphaTest,
                             filteredShadowDraws.load(std::memory_order_relaxed),
                             filteredLocalShadowDraws.load(std::memory_order_relaxed), runtime.settings,
                             prevMainPassReady, prevPrivateMain, drawFilter.load(std::memory_order_relaxed), id,
                             prevExteriorWorldRendered);
    Progress(Phase::Cull);
    const auto mapView = InspectWorldMap(inactive, loading);
    runtime.worldMapActive = mapView.active;
    if (runtime.worldMapActive != runtime.worldMapLastLoggedActive) {
        runtime.worldMapLastLoggedActive = runtime.worldMapActive;
        spdlog::info("[WorldMap] frame {} active={} world={:08X} loaded={:08X} localMap={} setting={}",
                     runtime.frameNumber, runtime.worldMapActive, mapView.datasetId, runtime.worldId.value_or(0),
                     mapView.localMapShowing, runtime.settings.worldMap);
    }
    const bool publicMain = UpdateCull(world, loading);
    if (runtime.haveDevice && runtime.exteriorFrame) {
        const bool wantNoise = runtime.settings.enabled && runtime.settings.evenGroundNoise;
        if (!runtime.lastGroundNoiseWanted || *runtime.lastGroundNoiseWanted != wantNoise ||
            runtime.frameNumber % 30 == 0) {
            const auto root = Manager::GetLODLandRoot();
            runtime.groundNoise.Update(runtime.device.Get(), root.get(), wantNoise);
            runtime.lastGroundNoiseWanted = wantNoise;
        }
    }
    TraceWalk(id);
    const bool active = runtime.haveDevice && runtime.exteriorFrame && !runtime.worldMapActive && !runtime.privateFrame &&
                        runtime.settings.DrawFilterReady(drawFilter.load(), objects, trees) &&
                        runtime.backend->IsDatasetReady();
    const auto batches = active ? runtime.backend->FullGeometryBatches() : 0u;
    auto& session = runtime.photoMode;
    const bool wasFull = session.state.full;
    const auto status = session.state.full && active ? runtime.backend->PhotoTextureStatus() : photo::TextureStatus{};
    const bool inExterior = runtime.exteriorFrame && !runtime.inInterior && !runtime.worldMapActive;
    auto* grid = !inactive && !loading && tes ? tes->gridCells : nullptr;
    const auto loadedGrid = photo::NormalizeGridLength(grid ? grid->length : 5u);
    if (const auto* notice =
            session.Advance(requests, runtime.settings, active, batches, GetTickCount64(), status, inExterior, loadedGrid)) {
        RE::SendHUDMessage::ShowHUDMessage(notice);
        spdlog::info("[Photo] frame={} {}", runtime.frameNumber, notice);
    }
    // When the replacement is disabled or a map owns the view, the main
    // callback may never run. Drop a pending or resident source set here.
    if (!session.state.full && runtime.backend &&
        runtime.backend->PhotoTextureStatus().state != photo::TextureState::Off)
        runtime.backend->DiscardPhotoTextures();
    if (wasFull != session.state.full || command == photo::Command::ToggleNeedles ||
        command == photo::Command::ToggleSources || command == photo::Command::ToggleDetail ||
        command == photo::Command::ToggleHandoff)
        spdlog::info("[Photo] frame={} active={} full={} finer={} handoff={} boost={} batches={} requestSources={} errorPx={:.2f}",
                     runtime.frameNumber, active, session.state.full, session.state.finer,
                     session.state.handoffMode, session.state.nativeDetailBoost, batches,
                     session.state.sources, session.state.AdaptiveErrorPx());
    session.nativeDetail.Apply(session.state.nativeDetailBoost, FindNativeSetting);
    if (inExterior && !runtime.child)
        UpdateNativeGrass(grid ? grid->length : 0u);
    if (runtime.settings.virtualTerrain) {
        const bool allow = publicMain && !runtime.privateFrame && !runtime.child && !loading && !runtime.inInterior &&
            !session.state.full && !session.state.handoffMode && !Transitioning() && runtime.backend->IsDatasetReady() &&
            !runtime.settings.debugMode && runtime.settings.distantRenderScale == 1.f &&
            runtime.settings.ImageTrace() != ImageTraceMode::Reference && runtime.settings.ribbonProbe == RibbonProbe::Off;
        using Clock = std::chrono::steady_clock;
        const auto start = runtime.settings.benchmarkRun ? Clock::now() : Clock::time_point{};
        terrain::Begin(runtime.frameNumber, world, grid, runtime.lodLandRoot.load(), *runtime.backend, allow);
        if (runtime.settings.benchmarkRun)
            runtime.terrainCheckMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    // Dispatch follows native traversal. Rebuild the pinned handoff geometry only
    // when the mode, active cells, grid size or center, or 60-frame async-3D refresh requires it.
    if (!runtime.exteriorFrame || runtime.worldMapActive || Transitioning()) {
        ClearHandoff();
        ClearActiveCellWhitelist();
        runtime.lastChildMaskWorld = 0;
        runtime.lastChildMaskCenter.reset();
        runtime.lastChildMaskGridLen = 0;
        cellsDirty.store(true);
    } else if (runtime.child) {
        ClearHandoff();
        ClearActiveCellWhitelist();
        const auto gridCenter = (grid && grid->cells) ? GridCenter(*grid) : std::nullopt;
        const auto gridLen = (grid && grid->cells) ? grid->length : 0u;
        const std::uint32_t gridWorldId = world ? world->GetFormID() : 0u;
        const bool tight = runtime.settings.tightCityExteriorFootprint && gridWorldId != 0x16d71;
        const bool dirty = cellsDirty.exchange(false); // Preserve notifications that arrive during the scan.
        if (dirty || runtime.lastChildMaskWorld != gridWorldId || runtime.lastChildMaskCenter != gridCenter ||
            runtime.lastChildMaskGridLen != gridLen || runtime.lastChildMaskTight != tight) {
            UpdateCells(world); // before the first shadow or reflection, even if main is late
            runtime.lastChildMaskWorld = gridWorldId;
            runtime.lastChildMaskCenter = gridCenter;
            runtime.lastChildMaskGridLen = gridLen;
            runtime.lastChildMaskTight = tight;
        } else {
            runtime.childMaskChanged = false;
        }
    } else if (session.state.handoffMode && !runtime.child) {
        runtime.lastChildMaskWorld = 0;
        runtime.lastChildMaskCenter.reset();
        runtime.lastChildMaskGridLen = 0;
        ClearActiveCellWhitelist();
        const auto gridCenter = (grid && grid->cells) ? GridCenter(*grid) : std::nullopt;
        const auto curCenter = PhotoCenter(gridCenter, loadedGrid);
        const bool dirty = cellsDirty.exchange(false);
        const bool stale = !runtime.handoffSuppressActive.load(std::memory_order_relaxed) ||
                           runtime.handoffBuiltMode != session.state.handoffMode ||
                           runtime.handoffBuiltGrid != session.state.loadedGridLength ||
                           runtime.handoffCenter != curCenter || runtime.liveNativeCenter != gridCenter ||
                           (liveNativeRefsDirty.load(std::memory_order_relaxed) &&
                            (runtime.frameNumber - runtime.handoffLastBuildFrame) >= 8) ||
                           (runtime.frameNumber - runtime.handoffLastBuildFrame) >= 60;
        if (dirty || stale)
            UpdateCells(world);
    } else {
        runtime.lastChildMaskWorld = 0;
        runtime.lastChildMaskCenter.reset();
        runtime.lastChildMaskGridLen = 0;
        ClearHandoff();
        const bool allowWhitelist =
            runtime.settings.activeCellWhitelist && publicMain && !runtime.settings.stereo && !REL::Module::IsVR() &&
            !runtime.activeAtStart &&
            !runtime.settings.benchmarkReferenceOnly && !runtime.settings.debugMode &&
            !runtime.settings.UsesPrewarm() && !session.state.full &&
            !runtime.handoffSuppressActive.load(std::memory_order_acquire) &&
            !loading && !runtime.inInterior && !runtime.privateFrame &&
            origDraw.load() != nullptr && runtime.backend->IsDatasetReady() &&
            runtime.lighting.Current() == LightingFallback::Reason::None &&
            prevMainPassReady && !runtime.firstGridDraw &&
            world && grid && grid->cells && grid->length > 0u;
        if (allowWhitelist) {
            // A menu can freeze a real fade for many rendered frames.
            if (ui && !ui->GameIsPaused()) ++runtime.whitelistGameplayFrame;
            UpdateActiveCellWhitelist(world, grid);
        } else {
            ClearActiveCellWhitelist();
        }
        cellsDirty.store(true);
    }
    photo::Publish(session.state);
    Progress(Phase::Native);
}

thread_local unsigned frameDepth{};
void Begin(Renderer* renderer, std::uint32_t window) {
    const bool owner = FrameOwner();
    if (owner && !window) Progress(Phase::Begin);
    {
        const HitchScope beginHook(FrameHitch::Part::BeginHook,
                                   lateReady.load() && window == 0 &&
                                       renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId());
        if (auto original = origBegin.load())
            original(renderer, window);
    }
    if (!owner)
        return;
    if (runtime.endInstalled && frameDepth++ != 0)
        return;
    if (window == 0 || REL::Module::IsVR()) { // VR begins once per frame
        if (!runtime.endInstalled)
            ++runtime.frameNumber;
        PrepareFrame();
    }
}
bool CloseFrame() {
    if (!FrameOwner() || (frameDepth && --frameDepth != 0))
        return false;
    EndRibbonTrace();
    // Use the final output so neither image fog nor host temporal filtering mixes unrelated IDs.
    if (runtime.settings.debugMode && runtime.settings.enabled && runtime.mainPassReady && runtime.haveDevice && !runtime.stopped) {
        auto* renderer = Renderer::GetSingleton();
        auto* target = renderer ? reinterpret_cast<ID3D11RenderTargetView*>(
            renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kFRAMEBUFFER].RTV) : nullptr;
        if (target) {
            D3D11StateGuard guard(runtime.pass);
            if (guard) runtime.backend->OnInspect(target, runtime.frameNumber);
        }
    }
    if (runtime.activeAtStart) {
        activecell::experiment::End();
        census::End();
    }
    whitelist_census::End();
    EndWhitelistFrame();
    runtime.rawNearShadows.Clear();
    if (runtime.settings.virtualTerrain) terrain::Close();
    ++runtime.frameNumber;
    if (!runtime.beginInstalled)
        PrepareFrame();
    return true;
}
void End(Renderer* renderer, std::uint32_t vrFlag) {
    const bool outerClosed = CloseFrame();
    if (outerClosed) {
        Progress(Phase::End);
        DrawPanel();
    }
    {
        const HitchScope end(FrameHitch::Part::End);
        if (auto original = origEnd.load())
            original(renderer, vrFlag);
    }
    if (outerClosed) Progress(Phase::Between);
    if (outerClosed && frameHitch.Active())
        frameHitch.MarkBetween(FrameHitch::Clock::now());
}
std::uintptr_t Present(std::uint32_t arg) {
    const bool outerClosed = CloseFrame();
    if (outerClosed) {
        Progress(Phase::End);
        DrawPanel();
    }
    std::uintptr_t result{};
    {
        const HitchScope end(FrameHitch::Part::End);
        result = origPresent.load()(arg);
    }
    if (outerClosed) Progress(Phase::Between);
    if (outerClosed && frameHitch.Active())
        frameHitch.MarkBetween(FrameHitch::Clock::now());
    return result;
}

unsigned Classify(RE::BSRenderPass& pass, std::uint32_t technique, const RE::NiNode* objRoot,
                  const RE::NiNode* treeRoot, const RE::NiNode* landRoot, bool allowWorldMap = false) {
    using Shader = RE::BSShader::Type;
    using Geometry = RE::BSGeometry::Type;
    using Flag = RE::BSShaderProperty::EShaderPropertyFlag;
    using Feature = RE::BSShaderMaterial::Feature;
    const auto shader = pass.shader ? pass.shader->shaderType.get() : Shader::None;
    const bool worldMapTech =
        (technique & static_cast<std::uint32_t>(RE::BSLightingShader::TechniqueFlag::kWorldMap)) != 0u;
    if (shader == Shader::Grass || shader == Shader::Water || shader == Shader::Sky ||
        (worldMapTech && (!allowWorldMap || shader == Shader::Effect || shader == Shader::Particle)))
        return 0;
    const auto geometry = pass.geometry ? pass.geometry->GetType().get() : Geometry::kGeometry;
    auto* property = pass.shaderProperty;
    if (geometry == Geometry::kSubIndexLandTriShape || (property && property->flags.any(Flag::kLODLandscape)))
        return 0;
    auto feature = Feature::kNone;
    if (property && property->material)
        feature = property->material->GetFeature();
    if (feature == Feature::kLODLand || feature == Feature::kLODLandNoise)
        return 0;
    if (shader == Shader::DistantTree)
        return trees;
    const bool lodMaterial = feature == Feature::kLODObjectsHD || geometry == Geometry::kMeshLODTriShape ||
                             geometry == Geometry::kLODMultiIndexTriShape ||
                             (property && property->flags.any(Flag::kLODObjects, Flag::kHDLODObjects));
    // The game sets the owner on the root of a reference's own model, at the same place in SE and AE. It is
    // only compared with null here, because this can run on a worker.
    const auto placed = [](const RE::NiAVObject& node) {
        return REL::RelocateMember<RE::TESObjectREFR*>(&node, 0x0F8, 0x110) != nullptr;
    };
    switch (ClassifyLodDraw<RE::NiAVObject>(pass.geometry, lodMaterial, objRoot, treeRoot, landRoot, placed)) {
    case LodDraw::Objects: return objects;
    case LodDraw::Trees: return trees;
    default: return 0;
    }
}
thread_local Accumulator* dispatching{};
enum class ShadowLightKind : std::uint8_t { Directional = 0, Frustum = 1, Parabolic = 2 };
struct DeferredShadowCascade {
    ShadowCascadeSnapshot snapshot{};
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11RasterizerState> rs;
    ComPtr<ID3D11DepthStencilState> dss;
    const void* dsvResource{};
    UINT dsvFirstSlice{};
    std::vector<std::uint32_t> suppressedIndices;
};
struct ActiveShadowLightPass {
    RE::BSShadowLight* light{};
    ShadowLightKind kind{ShadowLightKind::Directional};
    unsigned nextValidCascade{};
    unsigned auxPassCount{};
    std::vector<DeferredShadowCascade> deferredCascades;
};
struct CascadeDraw {
    Accumulator* owner{};
    ShadowLightKind kind{ShadowLightKind::Directional};
    ShadowCascadeSnapshot snapshot{};
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11RasterizerState> rs;
    ComPtr<ID3D11DepthStencilState> dss;
    std::vector<std::uint32_t>* suppressedIndices{};
    const void* dsvResource{};
    unsigned ordinal{};
    UINT dsvFirstSlice{};
    bool attempted{}, valid{}, matchesTarget{}, isProperTargetSubRect{}, isSingleArraySliceTarget{};
};
thread_local ActiveShadowLightPass* tlsShadow{};
thread_local CascadeDraw* currentCascade{};

void FlushDeferredShadowCascades(ActiveShadowLightPass& pass) {
    if (pass.deferredCascades.empty())
        return;
    if (runtime.backend && runtime.backend->IsShadowBatcherReady()) {
        std::array<ShadowCascadeSnapshot, 4> snaps{};
        const std::size_t n = std::min<std::size_t>(pass.deferredCascades.size(), snaps.size());
        for (std::size_t i = 0; i < n; ++i) {
            auto& d = pass.deferredCascades[i];
            snaps[i] = d.snapshot;
            snaps[i].suppressedInstanceIndices = {d.suppressedIndices.data(), d.suppressedIndices.size()};
        }
        D3D11StateGuard guard(runtime.pass);
        if (guard) {
            if (n == 1u)
                runtime.backend->OnRenderShadowCascade(snaps[0]);
            else
                runtime.backend->OnRenderShadowCascadesMultiView({snaps.data(), n});
        }
    }
    pass.deferredCascades.clear();
}

bool IsSupportedShadowDepthSrvFormat(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
    case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16_FLOAT:
        return true;
    default:
        return false;
    }
}

void LogNearShadowRejectOnce(std::uint64_t frame, std::string_view detail) {
    if (!std::exchange(runtime.nearShadowsRejectLogged, true)) {
        spdlog::info("[NearShadow] frame={} rejected ({})", frame, detail);
        if (auto logger = spdlog::default_logger()) logger->flush();
    }
}

void CaptureRawNearShadows(RE::BSShadowLight* light) {
    runtime.rawNearShadows.Clear();
    if (REL::Module::IsVR() || runtime.settings.stereo) return;
    if (!light || !light->GetIsDirectionalLight()) return;
    auto* renderer = Renderer::GetSingleton();
    if (!renderer) return;
    auto* dir = static_cast<RE::BSShadowDirectionalLight*>(light);
    const auto& ldata = dir->GetRuntimeData();
    const auto& ddata = dir->GetShadowDirectionalLightRuntimeData();
    const unsigned descCount = std::min<unsigned>(
        ldata.shadowmapDescriptors.size(), static_cast<unsigned>(viewer::NativeNearShadows::kMaxCascades));
    if (descCount == 0u) {
        LogNearShadowRejectOnce(runtime.frameNumber, "0 shadowmapDescriptors");
        return;
    }

    using DS = RE::RENDER_TARGETS_DEPTHSTENCIL;
    const auto& dsData = renderer->GetDepthStencilData();
    const auto runtimeDsCount = static_cast<std::int32_t>(
        std::min<std::size_t>(REL::Module::IsVR() ? static_cast<std::size_t>(DS::kVRTOTAL)
                                                  : static_cast<std::size_t>(DS::kTOTAL),
                              std::size(dsData.depthStencils)));

    std::int32_t primaryRt = -1;
    for (unsigned i = 0u; i < descCount; ++i) {
        const auto& d = ldata.shadowmapDescriptors[i];
        if (!d.isEnabled) continue;
        const auto rt = static_cast<std::int32_t>(d.renderTarget);
        if (rt >= 0 && rt < runtimeDsCount) {
            primaryRt = rt;
            break;
        }
    }
    if (primaryRt < 0) primaryRt = static_cast<std::int32_t>(DS::kSHADOWMAPS_ESRAM);
    if (primaryRt < 0 || primaryRt >= runtimeDsCount) {
        LogNearShadowRejectOnce(runtime.frameNumber, std::format("invalid primaryRt={}", primaryRt));
        return;
    }

    auto* rawPrimarySrv = reinterpret_cast<ID3D11ShaderResourceView*>(dsData.depthStencils[primaryRt].depthSRV);
    if (!rawPrimarySrv) {
        LogNearShadowRejectOnce(runtime.frameNumber, std::format("null depthSRV on rt={}", primaryRt));
        return;
    }
    D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    rawPrimarySrv->GetDesc(&srvDesc);
    const bool isArray = srvDesc.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    if ((!isArray && srvDesc.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D) ||
        !IsSupportedShadowDepthSrvFormat(srvDesc.Format)) {
        LogNearShadowRejectOnce(runtime.frameNumber,
                                std::format("unsupported SRV dim={} fmt={}",
                                            static_cast<unsigned>(srvDesc.ViewDimension),
                                            static_cast<unsigned>(srvDesc.Format)));
        return;
    }
    ComPtr<ID3D11Resource> primaryRes;
    ComPtr<ID3D11Texture2D> primaryTex;
    rawPrimarySrv->GetResource(&primaryRes);
    if (!primaryRes || FAILED(primaryRes.As(&primaryTex)) || !primaryTex) return;
    D3D11_TEXTURE2D_DESC texDesc{};
    primaryTex->GetDesc(&texDesc);
    if (texDesc.SampleDesc.Count != 1u || texDesc.Width < 64u || texDesc.Height < 64u) {
        LogNearShadowRejectOnce(runtime.frameNumber,
                                std::format("bad tex {}x{} samples={}", texDesc.Width, texDesc.Height,
                                            texDesc.SampleDesc.Count));
        return;
    }

    auto& out = runtime.rawNearShadows;
    out.primarySrv = rawPrimarySrv;
    out.isTextureArray = isArray;
    out.width = texDesc.Width;
    out.height = texDesc.Height;
    out.arraySize = isArray ? texDesc.ArraySize : 1u;

    std::uint32_t count = 0u;
    for (unsigned i = 0u; i < descCount; ++i) {
        const auto& d = ldata.shadowmapDescriptors[i];
        if (!d.isEnabled) continue;
        if (static_cast<std::int32_t>(d.renderTarget) != primaryRt) continue;
        const std::uint32_t slice = isArray ? d.shadowmapIndex : 0u;
        if (isArray && slice >= texDesc.ArraySize) continue;
        std::memcpy(&out.lightTransform[count], &d.lightTransform, sizeof(DirectX::XMFLOAT4X4));
        out.port[count] = std::bit_cast<std::array<std::int32_t, 4>>(d.port);
        out.startSplit[count] = ddata.startSplitDistances[i];
        out.endSplit[count] = ddata.endSplitDistances[i];
        float orthoW = 0.0f;
        if (d.camera) {
            const auto& fr = d.camera->GetRuntimeData2().viewFrustum;
            orthoW = std::abs(fr.fRight - fr.fLeft);
        }
        out.orthoWidth[count] = orthoW;
        out.arraySlice[count] = slice;
        ++count;
    }
    out.count = count;
    out.frame = count > 0u ? runtime.frameNumber : UINT64_MAX;
}

void ResolveNativeNearShadows(const SkyrimFrameSnapshot& f, viewer::NativeNearShadows& out) {
    out = {};
    if (REL::Module::IsVR() || f.settings.stereo) return;
    const auto& raw = runtime.rawNearShadows;
    if (raw.frame != f.frameNumber || raw.count == 0u || !raw.primarySrv) return;

    const DirectX::XMFLOAT3 eyeWorld = f.hasEngineCamera ? f.engineCameraPos : f.posAdjust;
    // Clip W increases away from the eye in every Skyrim/CS/ENB projection convention.
    const DirectX::XMFLOAT3 camForward{f.viewProjMat._14, f.viewProjMat._24, f.viewProjMat._34};
    std::uint32_t validCount = 0u;
    float maxSplit = 0.0f;
    const char* firstReject = nullptr;
    float firstRejectSpan = 0.0f;
    for (std::uint32_t i = 0u; i < raw.count && validCount < viewer::NativeNearShadows::kMaxCascades; ++i) {
        const auto& p = raw.port[i];
        auto built = viewer::BuildNativeNearShadowCascade(
            raw.lightTransform[i], p[0], p[1], p[2], p[3],
            raw.width, raw.height, raw.isTextureArray, raw.arraySlice[i],
            raw.startSplit[i], raw.endSplit[i], f.posAdjust, eyeWorld, camForward, raw.orthoWidth[i]);
        if (!built.valid) {
            if (!firstReject) {
                firstReject = built.rejectReason ? built.rejectReason : "unknown";
                firstRejectSpan = built.mappedSpan;
            }
            continue;
        }
        maxSplit = std::max(maxSplit, built.endSplit);
        out.cascades[validCount++] = built;
    }
    if (validCount == 0u || maxSplit <= 1.0f) {
        LogNearShadowRejectOnce(
            f.frameNumber,
            std::format("0/{} valid cascades reason={} span={:.4f} orthoW={:.1f} split0={:.0f}..{:.0f} tex={}x{} array={}",
                        raw.count, firstReject ? firstReject : "none", firstRejectSpan, raw.orthoWidth[0],
                        raw.startSplit[0], raw.endSplit[0], raw.width, raw.height, raw.isTextureArray));
        return;
    }

    out.primarySrv = raw.primarySrv.Get();
    out.isTextureArray = raw.isTextureArray;
    out.width = raw.width;
    out.height = raw.height;
    out.arraySize = raw.arraySize;
    out.cascadeCount = validCount;
    out.maxSplitDistance = maxSplit;
    out.active = true;

    if (!std::exchange(runtime.nearShadowsLogged, true)) {
        const auto& c0 = out.cascades[0];
        spdlog::info("[NearShadow] frame={} array={} tex={}x{}x{} cascades={} maxSplit={:.0f} "
                     "c0(split={:.0f}..{:.0f} slice={} texelU={:.2f} uv=[{:.3f},{:.3f}]..[{:.3f},{:.3f}] "
                     "transp={} abs={} portBaked={})",
                     f.frameNumber, out.isTextureArray,
                     out.width, out.height, out.arraySize, out.cascadeCount, out.maxSplitDistance,
                     c0.startSplit, c0.endSplit, c0.arraySlice, c0.texelWorldSize,
                     c0.uvBounds.x, c0.uvBounds.y, c0.uvBounds.z, c0.uvBounds.w,
                     c0.wasTransposed, c0.wasAbsolute, c0.portWasBaked);
        if (auto logger = spdlog::default_logger()) logger->flush();
    }
}

void RenderShadowLight(RE::BSShadowLight* light, ShadowLightKind kind, std::uint32_t& index, ShadowLightFn orig) {
    ActiveShadowLightPass pass;
    const bool onRender = light && lateReady.load() && renderThread.load() == ::GetCurrentThreadId() &&
                          runtime.shadowFrame && !runtime.stopped;
    const bool kindEnabled = onRender && (kind == ShadowLightKind::Directional
                                             ? runtime.settings.enableShadowCascadeBatching
                                             : runtime.settings.enablePointSpotShadowBatching);
    const bool active = onRender && !Transitioning() && runtime.settings.enabled && kindEnabled && runtime.shadowScenePublished &&
                        !shadowImmediateDirty.load(std::memory_order_acquire) &&
                        !runtime.shadowDebounce.IsImmediatePending() && !resetPending.load() &&
                        runtime.backend->IsShadowBatcherReady();
    if (active) {
        pass.light = light;
        pass.kind = kind;
    }
    auto* previous = std::exchange(tlsShadow, active ? &pass : nullptr);
    auto* savedCascade = std::exchange(currentCascade, nullptr);
    const HitchScope shadow(FrameHitch::Part::Shadow, onRender);
    const auto t0 = onRender ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    orig(light, index);
    if (active && !pass.deferredCascades.empty()) {
        FlushDeferredShadowCascades(pass);
    }
    if (kind == ShadowLightKind::Directional && onRender && !Transitioning() && runtime.settings.enabled &&
        runtime.settings.activeCellNearShadows && !resetPending.load() &&
        runtime.whitelistSuppressActive.load(std::memory_order_acquire)) {
        CaptureRawNearShadows(light);
    }
    if (onRender) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (kind == ShadowLightKind::Directional)
            runtime.perf.RecordShadow(ms);
        else
            runtime.perf.RecordLocalShadow(ms);
    }
    currentCascade = savedCascade;
    tlsShadow = previous;
}
void RenderDirectional(RE::BSShadowLight* light, std::uint32_t& index) {
    RenderShadowLight(light, ShadowLightKind::Directional, index, origShadowLightRender.load());
}
void RenderFrustum(RE::BSShadowLight* light, std::uint32_t& index) {
    RenderShadowLight(light, ShadowLightKind::Frustum, index, origFrustumLightRender.load());
}
void RenderParabolic(RE::BSShadowLight* light, std::uint32_t& index) {
    RenderShadowLight(light, ShadowLightKind::Parabolic, index, origParabolicLightRender.load());
}

enum class CaptureStatus : std::uint8_t { Captured = 0, IgnoredAuxPass = 1, Failed = 2 };

CaptureStatus CaptureCascade(CascadeDraw& draw) {
    auto& s = draw.snapshot;
    auto* state = RE::BSGraphics::RendererShadowState::GetSingleton();
    if (!state || !tlsShadow || !tlsShadow->light)
        return CaptureStatus::Failed;
    auto& sd = state->GetRuntimeData();
    s.viewProjRel = sd.cameraData.getEye(0).viewProjMat;
    const auto& pos = sd.posAdjust.getEye(0);
    s.posAdjust = {pos.x, pos.y, pos.z};
    auto matrix = DirectX::XMLoadFloat4x4(&s.viewProjRel);
    const auto det = DirectX::XMVectorGetX(DirectX::XMMatrixDeterminant(matrix));
    if (!std::isfinite(det) || det == 0 || !std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z))
        return CaptureStatus::Failed;
    auto* ctx = runtime.context.Get();
    UINT count = 1;
    ctx->RSGetViewports(&count, &s.viewport);
    ctx->OMGetRenderTargets(0, nullptr, &draw.dsv);
    const auto& vp = s.viewport;
    if (count != 1 || !draw.dsv)
        return CaptureStatus::Failed;
    // Directional cascades skip 256x256 sun-occlusion / ENB probe pre-passes (< 512) cleanly without warning.
    const float minVp = draw.kind == ShadowLightKind::Directional ? 512.0f : 128.0f;
    if (vp.Width < minVp || vp.Height < minVp) {
        static bool loggedAuxSkip = false;
        if (!loggedAuxSkip) {
            loggedAuxSkip = true;
            spdlog::debug("[Shadow] Ignoring non-cascade aux pass ordinal={} (vp={}x{}, minVp={})",
                          draw.ordinal, vp.Width, vp.Height, minVp);
        }
        return CaptureStatus::IgnoredAuxPass;
    }
    D3D11_RECT rect{static_cast<LONG>(vp.TopLeftX), static_cast<LONG>(vp.TopLeftY),
                    static_cast<LONG>(vp.TopLeftX + vp.Width), static_cast<LONG>(vp.TopLeftY + vp.Height)};

    // Verify a writable 2D depth-stencil texture is bound (works natively, under CS, and under ENB).
    auto* renderer = Renderer::GetSingleton();
    if (!renderer)
        return CaptureStatus::Failed;
    ComPtr<ID3D11Resource> resource;
    draw.dsv->GetResource(&resource);
    ComPtr<ID3D11Texture2D> depthTex;
    if (!resource || FAILED(resource.As(&depthTex)) || !depthTex)
        return CaptureStatus::Failed;
    D3D11_TEXTURE2D_DESC texDesc{};
    depthTex->GetDesc(&texDesc);
    if ((texDesc.BindFlags & D3D11_BIND_DEPTH_STENCIL) == 0)
        return CaptureStatus::Failed;
    D3D11_DEPTH_STENCIL_VIEW_DESC viewDesc{};
    draw.dsv->GetDesc(&viewDesc);
    if ((viewDesc.Flags & D3D11_DSV_READ_ONLY_DEPTH) != 0)
        return CaptureStatus::Failed;
    if (rect.left < 0 || rect.top < 0 || rect.right > static_cast<LONG>(texDesc.Width) ||
        rect.bottom > static_cast<LONG>(texDesc.Height))
        return CaptureStatus::Failed;
    draw.dsvResource = resource.Get();
    draw.isProperTargetSubRect = ((rect.right - rect.left) < static_cast<LONG>(texDesc.Width)) ||
                                 ((rect.bottom - rect.top) < static_cast<LONG>(texDesc.Height));
    draw.isSingleArraySliceTarget = (texDesc.ArraySize > 1u) &&
                                    (viewDesc.ViewDimension == D3D11_DSV_DIMENSION_TEXTURE2DARRAY) &&
                                    (viewDesc.Texture2DArray.ArraySize == 1u);
    draw.dsvFirstSlice =
        (viewDesc.ViewDimension == D3D11_DSV_DIMENSION_TEXTURE2DARRAY) ? viewDesc.Texture2DArray.FirstArraySlice : 0u;

    // Read shadowmapDescriptors LIVE (after origShadowLightRender has populated this frame's cascade descriptors!).
    const auto& ldata = tlsShadow->light->GetRuntimeData();
    const unsigned descCount = std::min(4u, ldata.shadowmapDescriptors.size());
    unsigned accumulatorMatch{}, accumulatorMatches{}, rectMatch{}, rectMatches{};
    for (unsigned i = 0; i < descCount; ++i) {
        const auto& d = ldata.shadowmapDescriptors[i];
        if (d.shaderAccumulator.get() == draw.owner) {
            accumulatorMatch = i;
            ++accumulatorMatches;
        }
        const auto port = std::bit_cast<std::array<int32_t, 4>>(d.port);
        D3D11_RECT drect{std::min(port[0], port[1]), std::min(port[2], port[3]), std::max(port[0], port[1]),
                         std::max(port[2], port[3])};
        if (::EqualRect(&drect, &rect)) {
            rectMatch = i;
            ++rectMatches;
        }
    }
    if (accumulatorMatches == 0 && rectMatches == 0 && descCount > 0) {
        while (tlsShadow->nextValidCascade < descCount &&
               !ldata.shadowmapDescriptors[tlsShadow->nextValidCascade].isEnabled) {
            ++tlsShadow->nextValidCascade;
        }
        if (tlsShadow->nextValidCascade >= descCount) {
            return CaptureStatus::IgnoredAuxPass;
        }
    }
    const unsigned fallbackSlot = std::min(tlsShadow->nextValidCascade, 3u);
    const unsigned match = accumulatorMatches == 1 ? accumulatorMatch
                         : rectMatches == 1        ? rectMatch
                                                   : fallbackSlot;
    if (match < descCount && !ldata.shadowmapDescriptors[match].isEnabled) {
        return CaptureStatus::IgnoredAuxPass;
    }

    // Compare the bound DSV texture against the matched descriptor's renderTarget slot (directional sun
    // cascades normally use kSHADOWMAPS_ESRAM = 2; local lights use kSHADOWMAPS = 4), bounds-checked.
    using DS = RE::RENDER_TARGETS_DEPTHSTENCIL;
    const auto& dsData = renderer->GetDepthStencilData();
    const auto runtimeDsCount = static_cast<std::int32_t>(
        std::min<std::size_t>(REL::Module::IsVR() ? static_cast<std::size_t>(DS::kVRTOTAL)
                                                  : static_cast<std::size_t>(DS::kTOTAL),
                              std::size(dsData.depthStencils)));
    const std::int32_t descRtRaw =
        match < descCount ? static_cast<std::int32_t>(ldata.shadowmapDescriptors[match].renderTarget) : -1;
    const std::int32_t targetRt = shadow::ResolveShadowDepthTargetIndex(
        match < descCount, descRtRaw, draw.kind == ShadowLightKind::Directional,
        static_cast<std::int32_t>(DS::kSHADOWMAPS_ESRAM), static_cast<std::int32_t>(DS::kSHADOWMAPS), runtimeDsCount);
    ID3D11Texture2D* expectedTargetTex =
        (targetRt >= 0) ? reinterpret_cast<ID3D11Texture2D*>(dsData.depthStencils[targetRt].texture) : nullptr;
    draw.matchesTarget = (expectedTargetTex != nullptr) && (resource.Get() == expectedTargetTex);

    // Partition stats/query rings cleanly: 0..3 directional, 4..7 frustum spots, 8..11 parabolic omni/hemi.
    const unsigned slotBase = draw.kind == ShadowLightKind::Directional ? 0u
                            : draw.kind == ShadowLightKind::Frustum     ? 4u
                                                                        : 8u;
    s.cascadeIndex = std::min(slotBase + (match & 3u), kMaxShadowCascades - 1u);
    s.shadowBiasScale = ldata.shadowBiasScale;
    s.scissorRect = rect;
    s.hasClipPlanes = false;
    if (s.isParabolic) {
        auto* niLight = tlsShadow->light->light.get();
        if (!niLight)
            return CaptureStatus::Failed;
        const auto& lr = niLight->GetLightRuntimeData();
        const float radius = lr.radius.x;
        if (!(radius > 1.0f) || !std::isfinite(radius))
            return CaptureStatus::Failed;
        const bool omni = tlsShadow->light->GetIsOmniLight();
        // Utility.hlsl: lowerHalf (bottom half of dual-paraboloid slot) uses ParabolaParam.y = -1, upperHalf uses +1.
        bool lowerHalf = omni && match == 1;
        if (omni && descCount >= 2) {
            const auto p0 = std::bit_cast<std::array<int32_t, 4>>(ldata.shadowmapDescriptors[0].port);
            const auto p1 = std::bit_cast<std::array<int32_t, 4>>(ldata.shadowmapDescriptors[1].port);
            const LONG y0 = std::min(p0[2], p0[3]);
            const LONG y1 = std::min(p1[2], p1[3]);
            if (y0 != y1)
                lowerHalf = (rect.top == std::max(y0, y1));
        }
        s.parabolaParam = {1.0f / radius, lowerHalf ? -1.0f : 1.0f};
        static std::uint32_t loggedPb = 0;
        if (loggedPb < 4) {
            ++loggedPb;
            float cbX = 0.0f, cbY = 0.0f;
            bool readCb = false;
            ComPtr<ID3D11Buffer> vsCb0;
            ctx->VSGetConstantBuffers(0, 1, &vsCb0);
            if (vsCb0) {
                D3D11_BUFFER_DESC cbd{};
                vsCb0->GetDesc(&cbd);
                if (cbd.ByteWidth >= 32) {
                    D3D11_BUFFER_DESC stg{};
                    stg.ByteWidth = 32;
                    stg.Usage = D3D11_USAGE_STAGING;
                    stg.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                    ComPtr<ID3D11Buffer> sb;
                    if (SUCCEEDED(runtime.device->CreateBuffer(&stg, nullptr, &sb))) {
                        D3D11_BOX bx{0, 0, 0, 32, 1, 1};
                        ctx->CopySubresourceRegion(sb.Get(), 0, 0, 0, 0, vsCb0.Get(), 0, &bx);
                        D3D11_MAPPED_SUBRESOURCE mr{};
                        if (SUCCEEDED(ctx->Map(sb.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mr))) {
                            const auto* f = static_cast<const float*>(mr.pData);
                            cbX = f[4];
                            cbY = f[5];
                            readCb = true;
                            ctx->Unmap(sb.Get(), 0);
                        }
                    }
                }
            }
            spdlog::info("[Shadow] Parabolic capture #{} (match={} omni={} descCount={}): derived=({:.6g}, {:.3g}) "
                         "vsCb0.ParabolaParam=({:.6g}, {:.3g}, ok={}) radius=({:.1f},{:.1f},{:.1f}) vp=({:.0f},{:.0f} "
                         "{:.0f}x{:.0f}) det={:.4g}",
                         loggedPb, match, omni, descCount, s.parabolaParam.x, s.parabolaParam.y, cbX, cbY, readCb,
                         lr.radius.x, lr.radius.y, lr.radius.z, vp.TopLeftX, vp.TopLeftY, vp.Width, vp.Height, det);
        }
    }
    D3D11_RECT loggedDescRect{};
    bool loggedDescEnabled{};
    std::uint32_t loggedDescRT{};
    if (match < descCount) {
        const auto& d = ldata.shadowmapDescriptors[match];
        loggedDescEnabled = d.isEnabled;
        loggedDescRT = static_cast<std::uint32_t>(d.renderTarget);
        const auto port = std::bit_cast<std::array<int32_t, 4>>(d.port);
        loggedDescRect = {std::min(port[0], port[1]), std::min(port[2], port[3]), std::max(port[0], port[1]),
                          std::max(port[2], port[3])};
        const auto activeMask = d.clipPlanes.activePlanes.underlying() & 0x3fu;
        bool planesOk = (activeMask & 0x3eu) == 0x3eu;
        for (unsigned j = 0; planesOk && j < 6; ++j) {
            if ((activeMask & (1u << j)) == 0) {
                s.clipPlanes[j] = {0.f, 0.f, 0.f, 1.f};
                continue;
            }
            const auto& p = d.clipPlanes.cullingPlanes[j];
            planesOk = shadow::WorldPlane(p.normal.x, p.normal.y, p.normal.z, p.constant, s.clipPlanes[j]);
        }
        s.hasClipPlanes = planesOk;
    }
    ctx->RSGetState(&draw.rs);
    ctx->OMGetDepthStencilState(&draw.dss, &s.stencilRef);
    s.liveCascadeRS = draw.rs.Get();
    s.liveCascadeDSS = draw.dss.Get();
    s.shadowDSV = draw.dsv.Get();
    ++tlsShadow->nextValidCascade;
    static std::uint32_t loggedCaptures = 0;
    if (loggedCaptures < 4) {
        ++loggedCaptures;
        spdlog::info("[Shadow] Captured cascade #{} (ord={}, descCount={}): vp=({:.0f},{:.0f} {:.0f}x{:.0f}) "
                     "descRect=({},{},{},{}) descEn={} descRT={} targetRt={} dsv={} slice={} arraySize={} "
                     "tex={}x{} fmt={} matchesTarget={} enb={} planes={} posAdjust=({:.1f},{:.1f},{:.1f}) det={:.4g}",
                     s.cascadeIndex, draw.ordinal, descCount, vp.TopLeftX, vp.TopLeftY, vp.Width, vp.Height,
                     loggedDescRect.left, loggedDescRect.top, loggedDescRect.right, loggedDescRect.bottom,
                     loggedDescEnabled, loggedDescRT, targetRt, static_cast<const void*>(draw.dsv.Get()),
                     draw.dsvFirstSlice, texDesc.ArraySize, texDesc.Width, texDesc.Height,
                     static_cast<unsigned>(texDesc.Format), draw.matchesTarget, runtime.startup.environment.enb,
                     s.hasClipPlanes, pos.x, pos.y, pos.z, det);
    }
    return CaptureStatus::Captured;
}
bool ProbeRibbonDraw(RE::BSRenderPass& pass, std::uint32_t technique, UINT& sample) {
    if (currentCascade || tlsShadow || !pass.shader || !pass.geometry || resetPending.load())
        return false;
    using Shader = RE::BSShader::Type;
    const auto shader = pass.shader->shaderType.get();
    const bool effectOrWater = shader == Shader::Effect || shader == Shader::Water;
    if (!effectOrWater && !ribbon.capture)
        return false;
    auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
    auto* mgr = Manager::GetActiveManager();
    if (!acc || acc->GetRuntimeData().renderMode != Mode::kNormal || Flags(*acc).firstPerson ||
        (mgr && mgr->mapMode))
        return false;
    const char* name = pass.geometry->name.c_str();
    if (auto* capture = ribbon.capture.get()) {
        if (capture->count < RibbonCapture::maxDraws && (effectOrWater || capture->ordinary < 1024)) {
            sample = capture->count++;
            capture->ordinary += !effectOrWater;
            auto& data = capture->samples[sample];
            strncpy_s(data.name, name ? name : "", _TRUNCATE);
            data.technique = technique;
            data.shader = static_cast<UINT>(shader);
            capture->CopyRows(sample, false);
        } else {
            ++capture->dropped;
        }
    }
    if (!effectOrWater)
        return false;
    const bool hide = runtime.settings.ribbonProbe == RibbonProbe::HideNamed &&
                      name && *name && runtime.settings.ribbonProbeGeometry == name;
    if (ribbon.logging) {
        if (shader == Shader::Water)
            ++ribbon.water;
        else
            ++ribbon.effects;
        if (hide)
            ++ribbon.hidden;
        if (ribbon.names.size() < 32 && ribbon.names.emplace(name ? name : "").second) {
            const auto& pos = pass.geometry->world.translate;
            spdlog::info("[Ribbon] {} geom='{}' tech=0x{:X} pos=({:.0f},{:.0f},{:.0f}) hidden={}",
                         shader == Shader::Water ? "Water" : "Effect", name ? name : "", technique,
                         pos.x, pos.y, pos.z, hide);
        }
    }
    return hide;
}

// Multiple fullscreen passes share this technique, including ISSAOCameraZ,
// ISMinify and ISSAOCompositeFog. Only the latter produced the blue band.
constexpr std::uint32_t kHorizonTechnique = 0x5C006076u;
static_assert(static_cast<unsigned>(RE::BSShader::Type::ImageSpace) == 5);

bool IsImageFogPass(const RE::BSRenderPass* pass) {
    if (!pass || !pass->shader || pass->shader->shaderType.get() != RE::BSShader::Type::ImageSpace) return false;
    const std::string_view fxp = pass->shader->fxpFilename ? pass->shader->fxpFilename : "";
    return fxp.starts_with("ISSAOComposite") && fxp.ends_with("Fog");
}
std::uint64_t stereoFogFrame = UINT64_MAX;

bool IsHorizonImagePass(const RE::BSRenderPass* pass) {
    if (!pass || currentCascade || tlsShadow || !pass->shader || !pass->geometry || resetPending.load())
        return false;
    const auto shader = pass->shader->shaderType.get();
    const char* fxp = pass->shader->fxpFilename;
    if (shader != RE::BSShader::Type::ImageSpace || !fxp || std::strcmp(fxp, "ISSAOCompositeFog") != 0)
        return false;
    const char* name = pass->geometry->name.c_str();
    auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
    auto* mgr = Manager::GetActiveManager();
    auto* water = RE::TESWaterSystem::GetSingleton();
    const bool normal = acc && acc->GetRuntimeData().renderMode == Mode::kNormal &&
                        !Flags(*acc).firstPerson && (!mgr || !mgr->mapMode);
    const bool dry = water && !water->playerUnderwater && !water->partiallyUnderwater;
    if (water && !dry) {
        verifiedFog = {};
        if (waterHorizonArmed && waterHorizon.deferred) {
            const auto n = ++runtime.deferredFogDropLogs;
            if (n <= 4 || (n & (n - 1)) == 0)
                spdlog::warn("[ImageFog] frame {} skipped deferred fog repair due to underwater transition (count={})",
                             runtime.frameNumber, n);
        }
    }
    if (ribbonActive && ribbon.logging)
        spdlog::info("[WaterHorizon] frame {} armed={} shader={} fxp='{}' geom='{}' normal={} dry={} sameFrame={}",
                     runtime.frameNumber, waterHorizonArmed, static_cast<unsigned>(shader),
                     fxp, name ? name : "",
                     normal, dry, runtime.frameNumber == waterHorizon.frame);
    return waterHorizonArmed && (!name || !*name) && normal && dry && runtime.frameNumber == waterHorizon.frame;
}

// The caller has already checked the exact image-space shader, target and
// post-Z. Hold the source views across the pipeline state swap only.
bool ResolveImageFog(const WaterHorizonPass& pass, viewer::NativeFogInput& input,
                     ComPtr<ID3D11ShaderResourceView> (&keep)[4], bool& calibrated) {
    calibrated = false;
    auto* renderer = Renderer::GetSingleton();
    if (!renderer || !(pass.imageFog.curve.x > 0.f) || pass.viewport.TopLeftX != 0 ||
        pass.viewport.TopLeftY != 0 || pass.viewport.MinDepth != 0 || pass.viewport.MaxDepth != 1)
        return false;
    ID3D11ShaderResourceView* views[4]{};
    runtime.context->PSGetShaderResources(0, 2, views);
    runtime.context->PSGetShaderResources(3, 2, views + 2);
    for (UINT i = 0; i < 4; ++i)
        keep[i].Attach(views[i]);
    const auto& swap = renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kSNOW_SWAP];
    bool calibratedMatch = false;
    constexpr DXGI_FORMAT expected[] = {DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
                                        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8_UNORM};
    for (UINT i = 0; i < 4; ++i) {
        if (!views[i])
            return false;
        D3D11_SHADER_RESOURCE_VIEW_DESC view{};
        views[i]->GetDesc(&view);
        if (view.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D || view.Texture2D.MostDetailedMip ||
            view.Format != expected[i])
            return false;
        ComPtr<ID3D11Resource> resource;
        ComPtr<ID3D11Texture2D> texture;
        views[i]->GetResource(&resource);
        if (!resource || (i == 0 && resource.Get() != reinterpret_cast<ID3D11Resource*>(swap.texture)) ||
            FAILED(resource.As(&texture)))
            return false;
        D3D11_TEXTURE2D_DESC desc{};
        texture->GetDesc(&desc);
        if (desc.ArraySize != 1 || desc.SampleDesc.Count != 1 || static_cast<float>(desc.Width) != pass.viewport.Width ||
            static_cast<float>(desc.Height) != pass.viewport.Height)
            return false;
        if (i == 2 && pass.compositeNormals && resource.Get() == pass.compositeNormals.Get())
            calibratedMatch = pass.deferred && pass.exteriorFog.sunViewAmount.w > 0.f;
        input.views[i] = views[i];
    }
    calibrated = calibratedMatch;
    input.constants = calibrated ? pass.exteriorFog : pass.imageFog;
    return true;
}

bool CaptureBeforeImagePass(const WaterHorizonPass& pass) {
    if (pass.deferred && runtime.settings.distantRenderScale == 1.f) {
        if (auto* renderer = Renderer::GetSingleton()) {
            const auto& main = renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kMAIN];
            auto* view = reinterpret_cast<ID3D11ShaderResourceView*>(main.SRV);
            const auto surface = GameSurface::Inspect(pass.color.Get(), main.texture);
            if (surface.Matches(GameSurface::Inspect(view, main.texture))) {
                // Unbind the native RTV while reading this subresource. Restore
                // all pipeline slots before the engine's image-space draw.
                D3D11StateGuard guard(runtime.pass);
                if (guard)
                    return runtime.backend->OnCaptureBeforeFog(pass.color.Get(), view);
            }
        }
    }
    return runtime.backend->OnCaptureBeforeFog(pass.color.Get(), nullptr);
}

void RepairAfterImagePass(const WaterHorizonPass& pass) {
    // The measured fullscreen pass has no hardware depth test and samples
    // the post-Z copy at t2. Never repair a reflection, alternate target or
    // another pass that happens to reuse the same technique.
    ComPtr<ID3D11RenderTargetView> bound;
    ComPtr<ID3D11DepthStencilView> dsv;
    runtime.context->OMGetRenderTargets(1, &bound, &dsv);
    bool sameColor = bound && bound.Get() == pass.color.Get();
    if (bound && !sameColor && pass.color) {
        // An alternate RTV is acceptable only for the same kMAIN subresource.
        ComPtr<ID3D11Resource> actual, expected;
        bound->GetResource(&actual);
        pass.color->GetResource(&expected);
        D3D11_RENDER_TARGET_VIEW_DESC a{}, b{};
        bound->GetDesc(&a);
        pass.color->GetDesc(&b);
        sameColor = actual && actual.Get() == expected.Get() && a.ViewDimension == D3D11_RTV_DIMENSION_TEXTURE2D &&
                    b.ViewDimension == a.ViewDimension && a.Format == b.Format && a.Texture2D.MipSlice == b.Texture2D.MipSlice;
    }
    ComPtr<ID3D11ShaderResourceView> t2;
    runtime.context->PSGetShaderResources(2, 1, &t2);
    ComPtr<ID3D11Resource> sampled;
    if (t2)
        t2->GetResource(&sampled);
    const bool samePostZ = sampled && sampled.Get() == pass.postZ.Get();
    const bool observation = pass.traceMode == ImageTraceMode::Reference && pass.traceId;
    const bool ready = (observation || runtime.mainPassReady) && !resetPending.load() &&
                       runtime.settings.enabled && !runtime.stopped;
    if (ribbonActive && ribbon.logging)
        spdlog::info("[WaterHorizon] frame {} boundRTV={} mainRTV={} sameColor={} dsv={} ready={} postZAtT2={}",
                     runtime.frameNumber, fmt::ptr(bound.Get()), fmt::ptr(pass.color.Get()),
                     sameColor, fmt::ptr(dsv.Get()), ready, samePostZ);
    if (!sameColor || dsv || !ready || !samePostZ)
        return;
    if (pass.candidate.nativeReverse) {
        // CS already fogged every surviving surface, including our synchronized
        // reverse-Z writes. Predict this pass only for the next matching frame.
        if (!observation) {
            verifiedFog = pass.candidate;
            static bool logged{};
            if (pass.deferred && !std::exchange(logged, true))
                spdlog::info("[ImageFog] frame {} using native reverse-Z ISSAOCompositeFog", pass.frame);
        }
        return;
    }
    viewer::NativeFogInput fog{};
    ComPtr<ID3D11ShaderResourceView> views[4];
    bool calibrated = false;
    const bool matched = runtime.settings.matchImageFog && ResolveImageFog(pass, fog, views, calibrated);
    if (pass.trace && matched && pass.traceMode == ImageTraceMode::Replacement) {
        spdlog::info("[ImageFog] frame={} deferred={} exterior={} amount={} power={} clamp={} near=({:.3f},{:.3f},{:.3f} d={:.1f}) far=({:.3f},{:.3f},{:.3f} d={:.1f})",
                     pass.frame, pass.deferred, calibrated, fog.constants.sunViewAmount.w,
                     fog.constants.curve.x, fog.constants.curve.y,
                     fog.constants.nearColorDistance.x, fog.constants.nearColorDistance.y, fog.constants.nearColorDistance.z, fog.constants.nearColorDistance.w,
                     fog.constants.farColorDistance.x, fog.constants.farColorDistance.y, fog.constants.farColorDistance.z, fog.constants.farColorDistance.w);
    }
    if (pass.trace && matched)
        pass.trace->Native(pass.color.Get(), t2.Get(), fog);
    if (pass.traceMode == ImageTraceMode::Reference) {
        if (pass.trace && matched)
            pass.trace->Finish(pass.color.Get(), false);
        return;
    }
    if (ribbonActive && ribbon.logging && runtime.settings.matchImageFog)
        spdlog::info("[ImageFog] frame={} inputs={} deferred={} power={} clamp={} A={} B={}", pass.frame, matched, pass.deferred,
                     pass.imageFog.curve.x, pass.imageFog.curve.y, pass.imageFog.curve.z, pass.imageFog.curve.w);
    // A resource change after the main draw must not restore raw, unfogged
    // RGB over the game's completed image-space pass.
    if (pass.deferred && !matched) {
        verifiedFog = {};
        const auto n = ++runtime.deferredFogDropLogs;
        if (n <= 4 || (n & (n - 1)) == 0)
            spdlog::warn("[ImageFog] frame {} deferred fog repair skipped: ResolveImageFog failed (count={})",
                         pass.frame, n);
        return;
    }
    if (pass.deferred && matched && pass.enbActive && !calibrated) {
        // ENB owns ISSAOCompositeFog and has already graded our unfogged surface with
        // its exact fog curves, filter, and live parameters. Never overwrite ENB's fog
        // with raw ungraded vanilla BSFogProperty constants.
        verifiedFog = pass.candidate;
        if (pass.trace)
            pass.trace->Finish(pass.color.Get(), false);
        static bool logged{};
        if (!std::exchange(logged, true))
            spdlog::info("[ImageFog] frame {} preserving native ENB ISSAOCompositeFog (uncalibrated preset)", pass.frame);
        return;
    }
    auto* capture = ribbonActive ? ribbon.capture.get() : nullptr;
    D3D11StateGuard guard(runtime.pass);
    if (guard && capture)
        capture->BeginRepair();
    const bool submitted = guard && runtime.backend->OnRepairWaterHorizon(pass.color.Get(), pass.depth.Get(),
                                                                         pass.viewport, t2.Get(), pass.deferred ? &fog : nullptr);
    if (matched && submitted)
        verifiedFog = pass.candidate;
    if (guard && capture)
        capture->EndRepair();
    if (pass.trace && matched)
        pass.trace->Finish(pass.color.Get(), submitted);
    if (submitted) {
        static bool logged = false;
        if (!logged || (ribbonActive && ribbon.logging))
            spdlog::info("[WaterHorizon] frame {} submitted masked RGB repair after ISSAOCompositeFog (0x5C006076)", pass.frame);
        logged = true;
    } else if (ribbonActive && ribbon.logging) {
        spdlog::warn("[WaterHorizon] frame {} repair skipped, state guard={} datasetReady={}",
                     pass.frame, static_cast<bool>(guard), runtime.backend->IsDatasetReady());
    }
}

const auto& TargetSlots(const RE::BSGraphics::RendererShadowState& shadow) {
    return REL::Module::IsVR() ? shadow.GetVRRuntimeData().renderTargets : shadow.GetRuntimeData().renderTargets;
}

// Skyrim VR draws water reflections as normal world passes into the sides of a cube. The index is -1 for any other target.
bool DrawsReflectionSide() {
    if (!REL::Module::IsVR()) return false;
    const auto* shadow = RE::BSGraphics::RendererShadowState::GetSingleton();
    return shadow && shadow->GetVRRuntimeData().cubeMapRenderTarget != ~0u;
}

// The late composite runs after the world viewport has been reset. Observe
// a native lighting draw while the live MRTs are still attached. Each
// Finish has its own scope, including recursive accumulators.
struct WorldObservation {
    WorldDrawTargets targets;
    Renderer* renderer{};
    RE::BSGraphics::RendererShadowState* shadow{};
    ID3D11RenderTargetView* forwardNormal{};
    unsigned draws{}, hints{};

    bool ShouldSample(RE::BSRenderPass* pass) {
        if (!pass || !pass->shader || pass->shader->shaderType.get() != RE::BSShader::Type::Lighting)
            return false;
        // The depth-only prepass can be thousands of draws long. Use cached
        // state as a hint, never as proof of an actual output binding.
        ++draws;
        if (draws <= 3 || std::has_single_bit(draws))
            return true;
        if (hints >= 4)
            return false;
        using RT = RE::RENDER_TARGETS;
        auto& slots = TargetSlots(*shadow);
        for (unsigned i = 1; i < 4; ++i) {
            if (slots[i] == RT::kNORMAL_TAAMASK_SSRMASK || slots[i] == RT::kNORMAL_TAAMASK_SSRMASK_SWAP) {
                ++hints;
                return true;
            }
        }
        return false;
    }

    bool Observe() {
        const bool complete = ObserveDevice();
        if (!targets.main && REL::Module::IsVR()) ObserveEngine();
        return complete;
    }

    // In VR the device can lag behind the state that the engine keeps.
    void ObserveEngine() {
        auto& state = shadow->GetVRRuntimeData();
        const auto& v = state.viewPort;
        if (state.renderTargets[0] != RE::RENDER_TARGETS::kMAIN || state.depthStencil != RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN ||
            v.topLeftX != 0 || v.topLeftY != 0 || v.minDepth != 0 || !WorldDrawTargets::SupportedDepth(v.maxDepth) ||
            v.width < 1 || v.height < 1)
            return;
        const auto& main = renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kMAIN];
        const auto& depth = renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN];
        targets = {reinterpret_cast<ID3D11RenderTargetView*>(main.RTV), nullptr,
                   reinterpret_cast<ID3D11DepthStencilView*>(depth.views[0]),
                   {0.f, 0.f, v.width, v.height, v.minDepth, v.maxDepth},
                   state.cameraData.getEye(0).viewProjMat, runtime.frameNumber, forwardNormal};
    }

    bool ObserveDevice() {
        using RT = RE::RENDER_TARGETS;
        auto& textures = renderer->GetRuntimeData().renderTargets;
        auto view = [&](auto id) { return reinterpret_cast<ID3D11RenderTargetView*>(textures[id].RTV); };
        auto& mainDepth = renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN];
        auto* primary = reinterpret_cast<ID3D11DepthStencilView*>(mainDepth.views[0]);
        ID3D11RenderTargetView* bound[4]{};
        ComPtr<ID3D11RenderTargetView> keep[4];
        ComPtr<ID3D11DepthStencilView> depth;
        runtime.context->OMGetRenderTargets(4, bound, &depth);
        for (unsigned i = 0; i < 4; ++i)
            keep[i].Attach(bound[i]);
        if (!bound[0] || bound[0] != view(RT::kMAIN) || !depth || !primary)
            return false;
        runtime.sawMainColorFrame = runtime.frameNumber;
        runtime.TryCaptureSnowCoverSrvs(true);
        if (depth.Get() != primary) {
            // A read-only DSV on the primary subresource is also valid.
            ComPtr<ID3D11Resource> resource;
            D3D11_DEPTH_STENCIL_VIEW_DESC desc{};
            depth->GetResource(&resource);
            depth->GetDesc(&desc);
            if (!resource || resource.Get() != reinterpret_cast<ID3D11Resource*>(mainDepth.texture) ||
                desc.ViewDimension != D3D11_DSV_DIMENSION_TEXTURE2D || desc.Texture2D.MipSlice)
                return false;
        }
        D3D11_VIEWPORT vp{};
        UINT count = 1;
        runtime.context->RSGetViewports(&count, &vp);
        if (count != 1 || vp.TopLeftX != 0 || vp.TopLeftY != 0 || vp.MinDepth != 0 ||
            !WorldDrawTargets::SupportedDepth(vp.MaxDepth) || vp.Width < 1 || vp.Height < 1)
            return false;
        // The other normal texture contains temporal history. Never infer
        // which one is active from an SKSE or renderer frame counter.
        auto* regular = view(RT::kNORMAL_TAAMASK_SSRMASK);
        auto* swapped = view(RT::kNORMAL_TAAMASK_SSRMASK_SWAP);
        ID3D11RenderTargetView* normal{};
        for (unsigned i = 1; i < 4; ++i) {
            if (bound[i] && (bound[i] == regular || bound[i] == swapped)) {
                if (normal)
                    return false;
                normal = bound[i];
            }
        }
        const auto& camera = REL::Module::IsVR() ? shadow->GetVRRuntimeData().cameraData.getEye(0)
                                                 : shadow->GetRuntimeData().cameraData.getEye(0);
        targets = {bound[0], normal, primary, vp, camera.viewProjMat, runtime.frameNumber, forwardNormal};
        return normal || !regular || !swapped || regular == swapped;
    }
};
thread_local WorldObservation* observingWorld{};

void LogHandoffDraw(const RE::BSRenderPass& pass, std::uint32_t technique, Accumulator* acc, std::uint32_t mode,
                    bool suppressMode) {
    const auto shader = pass.shader ? static_cast<unsigned>(pass.shader->shaderType.get()) : 0xFFFFFFFFu;
    const char* name = pass.geometry->name.c_str();
    if (suppressMode)
        spdlog::info("[Handoff] suppressing mode=0x{:02X} shader={} tech=0x{:X} geom='{}'",
                     mode, shader, technique, name ? name : "");
    else
        spdlog::info("[Handoff] passthrough mode=0x{:02X} acc={} shader={} tech=0x{:X} geom='{}'",
                     mode, fmt::ptr(acc), shader, technique, name ? name : "");
}

bool ShouldPreserveNativeObjectLodDraw(const RE::BSGeometry* geometry, const RE::NiNode* objRoot,
                                       std::shared_ptr<NativeLodBorder>& border) noexcept {
    if (!geometry)
        return false;
    const bool attachHooked = runtime.objectBlockAttachHooked.load(std::memory_order_acquire);
    if (attachHooked && !runtime.nativeLodTiles.HasDrawCandidates())
        return false;
    std::array<std::uintptr_t, 32> ancestors{};
    std::array<std::string_view, 32> names{};
    std::size_t count = 0u;
    const RE::NiAVObject* node = geometry;
    for (std::size_t depth = 0u; node && depth < ancestors.size(); ++depth, node = node->parent) {
        if (node == objRoot)
            break;
        ancestors[count] = reinterpret_cast<std::uintptr_t>(node);
        if (!attachHooked) {
            const char* s = node->name.c_str();
            names[count] = s ? std::string_view(s) : std::string_view{};
        }
        ++count;
    }
    return runtime.nativeLodTiles.ShouldPreserveAncestors(
        std::span<const std::uintptr_t>(ancestors.data(), count),
        attachHooked ? std::span<const std::string_view>{} : std::span<const std::string_view>(names.data(), count),
        !attachHooked, &border);
}

// Only the engine's static, tile-local BTO layout is eligible. Never substitute
// a buffer on a worker, on an inferred name, or for a native tree/land pass.
ID3D11Buffer* ResolveBorderDraw(NativeLodBorder& border, RE::BSGeometry& geometry) noexcept {
    if (renderThread.load(std::memory_order_relaxed) != ::GetCurrentThreadId() ||
        geometry.GetType().get() != RE::BSGeometry::Type::kSubIndexTriShape)
        return nullptr;
    // Skip even the first staging copy for shapes wholly inside the cooked region.
    const auto& [center, radius] = geometry.worldBound;
    const auto& e = border.extent;
    if (radius > 0 && center.x - radius >= e.left && center.x + radius <= e.right &&
        center.y - radius >= e.bottom && center.y + radius <= e.top)
        return nullptr;
    const auto& transform = geometry.world;
    if (transform.scale != static_cast<float>(border.tile.level) ||
        transform.translate.x != border.tile.cellX * NativeLodTileCoverage::kCellSize ||
        transform.translate.y != border.tile.cellY * NativeLodTileCoverage::kCellSize ||
        transform.rotate != RE::NiMatrix3{})
        return nullptr;
    auto* shape = geometry.AsTriShape();
    auto* gpu = geometry.GetGeometryRuntimeData().rendererData;
    using V = RE::BSGraphics::Vertex;
    if (!shape || !gpu || !gpu->vertexDesc.HasFlag(V::VF_VERTEX) || gpu->vertexDesc.HasFlag(V::VF_SKINNED) ||
        gpu->vertexDesc.HasFlag(V::VF_INSTANCEDATA))
        return nullptr;
    const auto& counts = shape->GetTrishapeRuntimeData();
    const auto stride = static_cast<UINT>(std::bit_cast<std::uint64_t>(gpu->vertexDesc) & 15u) * 4u;
    try {
        if (!border.cache) border.cache = std::make_shared<NativeLodBorderCache>();
        std::size_t kept = 0;
        auto* indices = border.cache->Resolve(border, runtime.device.Get(), runtime.context.Get(), runtime.frameNumber,
            reinterpret_cast<ID3D11Buffer*>(gpu->vertexBuffer), reinterpret_cast<ID3D11Buffer*>(gpu->indexBuffer),
            stride, counts.vertexCount, counts.triangleCount, &kept);
        if (kept && runtime.borderShapesLogged < NativeLodTileRegistry::kMaxLoggedTilesPerDataset) {
            ++runtime.borderShapesLogged;
            spdlog::info("[ObjectLOD] Border level={} baseCell=({},{}) native triangles kept={}/{}",
                         border.tile.level, border.tile.cellX, border.tile.cellY, kept, counts.triangleCount);
        }
        return indices;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

void Draw(RE::BSRenderPass* pass, std::uint32_t technique, bool alphaTest, std::uint32_t flags) {
    if (Transitioning()) {
        if (auto original = origDraw.load()) original(pass, technique, alphaTest, flags);
        return;
    }
    if (runtime.handoffSuppressActive.load(std::memory_order_relaxed) && !currentCascade && !tlsShadow && pass &&
        pass->geometry && !resetPending.load(std::memory_order_relaxed) &&
        !parentLoadPending.load(std::memory_order_relaxed)) {
        auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
        const bool fp = acc && Flags(*acc).firstPerson;
        const auto mode = acc ? static_cast<std::uint32_t>(acc->GetRuntimeData().renderMode) : 0xFFFFFFFFu;
        const bool suppressMode = acc && !fp && photo::ShouldSuppressHandoffRenderMode(mode);
        const auto bit = 1ull << (mode < 63u ? mode : 63u);
        auto& loggedModes = suppressMode ? runtime.handoffLoggedSuppressedModes : runtime.handoffLoggedPassthroughModes;
        const bool needsLog = !fp && (loggedModes.load(std::memory_order_relaxed) & bit) == 0;
        // Passthrough passes only need the geometry lock until the first matching draw.
        if (suppressMode || needsLog) {
            auto* mgr = Manager::GetActiveManager();
            if (!mgr || !mgr->mapMode) {
                const bool onRender = renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId();
                if (runtime.handoffSuppressed.Contains(pass->geometry, onRender)) {
                    if (needsLog && (loggedModes.fetch_or(bit, std::memory_order_relaxed) & bit) == 0)
                        LogHandoffDraw(*pass, technique, acc, mode, suppressMode);
                    if (suppressMode) return;
                }
            }
        }
    }
    if (runtime.whitelistFrameActive.load(std::memory_order_acquire) &&
        !runtime.handoffSuppressActive.load(std::memory_order_acquire) &&
        !tlsAuxWorldPass && !on_visible::Router().InAuxWorldPass() &&
        !currentCascade && !tlsShadow && pass && pass->geometry && !IsTransitioningFast()) {
        auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
        const bool fp = acc && Flags(*acc).firstPerson;
        const auto mode = acc ? static_cast<std::uint32_t>(acc->GetRuntimeData().renderMode) : 0xFFFFFFFFu;
        if (acc && !fp && photo::ShouldSuppressHandoffRenderMode(mode)) {
            auto* mgr = Manager::GetActiveManager();
            if (!mgr || !mgr->mapMode) {
                const bool onRender = renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId();
                if (runtime.whitelistSuppressed.Contains(pass->geometry, onRender)) {
                    if (mode == static_cast<std::uint32_t>(Mode::kNormal))
                        runtime.whitelistSuppressedNormalDraws.fetch_add(1u, std::memory_order_relaxed);
                    else
                        runtime.whitelistSuppressedDepthDraws.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
            }
        }
    }
    if (currentCascade && currentCascade->owner == dispatching) {
        auto& cascade = *currentCascade;
        if (!cascade.attempted) {
            // Let the first draw flush RendererShadowState (DSV, viewport, RS, DSS, cameraData) to D3D11 before capture.
            if (auto original = origDraw.load())
                original(pass, technique, alphaTest, flags);
            cascade.attempted = true;
            const auto status = CaptureCascade(cascade);
            cascade.valid = (status == CaptureStatus::Captured);
            static bool loggedFirstFail = false;
            if (status == CaptureStatus::Failed && !loggedFirstFail) {
                loggedFirstFail = true;
                spdlog::warn("[Shadow] CaptureCascade failed on first draw of ordinal={} (dsv={} vp={}x{})",
                             cascade.ordinal, static_cast<const void*>(cascade.dsv.Get()),
                             cascade.snapshot.viewport.Width, cascade.snapshot.viewport.Height);
            }
            return;
        }
        if (cascade.valid && pass && pass->geometry && runtime.backend->IsShadowBatcherReady()) {
            std::uint32_t evicted = UINT32_MAX;
            std::uint32_t suppressedIdx = UINT32_MAX;
            if (runtime.shadowRegistry.TrySuppress(pass->geometry, evicted, &suppressedIdx)) {
                ++cascade.snapshot.suppressedDrawsThisCascade;
                if (cascade.suppressedIndices && suppressedIdx != UINT32_MAX)
                    cascade.suppressedIndices->push_back(suppressedIdx);
                if (cascade.kind == ShadowLightKind::Directional)
                    filteredShadowDraws.fetch_add(1, std::memory_order_relaxed);
                else
                    filteredLocalShadowDraws.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (evicted != UINT32_MAX)
                runtime.backend->OnShadowInstanceEvicted(evicted);
        }
    }
    if (runtime.settings.stereo && IsImageFogPass(pass) && renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId())
        stereoFogFrame = runtime.frameNumber;
    const auto mask = drawFilter.load(std::memory_order_relaxed);
    if (mask && pass) {
        const auto* objRoot = runtime.lodObjectRoot.load(std::memory_order_relaxed);
        const auto kind = Classify(*pass, technique, objRoot,
                                   runtime.lodTreeRoot.load(std::memory_order_relaxed),
                                   runtime.lodLandRoot.load(std::memory_order_relaxed),
                                   (mask & mapAllow) != 0u);
        if (mask & kind) {
            auto* mgr = Manager::GetActiveManager();
            auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
            const bool inMap = mgr && mgr->mapMode;
            if (acc && (!inMap || (mask & mapAllow) != 0u)) {
                const auto mode = acc->GetRuntimeData().renderMode;
                const auto rawMode = static_cast<std::uint32_t>(mode);
                const bool fp = Flags(*acc).firstPerson;
                const bool side = DrawsReflectionSide();
                const bool suppressMode = inMap
                    ? ShouldSuppressWorldMapDraw(mask, kind, mapAllow, inMap, fp, rawMode)
                    : ((!fp && !side && photo::ShouldSuppressHandoffRenderMode(rawMode)) ||
                       (!fp && mode == Mode::kWaterReflectionPass &&
                        runtime.reflectionFilterEnabled.load(std::memory_order_relaxed) &&
                        !resetPending.load(std::memory_order_relaxed) &&
                        !parentLoadPending.load(std::memory_order_relaxed)));
                const auto bit = 1ull << (rawMode < 63u ? rawMode : 63u);
                if (inMap) {
                    if ((runtime.worldMapLoggedModes.load(std::memory_order_relaxed) & bit) == 0 &&
                        (runtime.worldMapLoggedModes.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                        spdlog::info("[WorldMap] first seen map LOD draw mode=0x{:02X} kind={} suppressed={} tech=0x{:X}",
                                     rawMode, kind == trees ? "tree" : "object", suppressMode, technique);
                    }
                } else if (!side && (runtime.lodLoggedModes.load(std::memory_order_relaxed) & bit) == 0 &&
                           (runtime.lodLoggedModes.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                    spdlog::info("[Suppress] first seen LOD draw mode=0x{:02X} kind={} suppressed={}",
                                 rawMode, kind == trees ? "tree" : "object", suppressMode);
                }
                if (suppressMode) {
                    std::shared_ptr<NativeLodBorder> border;
                    if (kind == objects && pass->geometry &&
                        ShouldPreserveNativeObjectLodDraw(pass->geometry, objRoot, border)) {
                        const auto preserved =
                            runtime.preservedObjectLodDraws.fetch_add(1, std::memory_order_relaxed) + 1;
                        if ((runtime.preservedLodLoggedModes.load(std::memory_order_relaxed) & bit) == 0 &&
                            (runtime.preservedLodLoggedModes.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                            spdlog::info("[ObjectLOD] first preserved empty-footprint draw mode=0x{:02X} map={} "
                                         "tech=0x{:X} total={}",
                                         rawMode, inMap, technique, preserved);
                        }
                    } else {
                        if (border) {
                            if (auto* indices = ResolveBorderDraw(*border, *pass->geometry)) {
                                // Retain the native materials, segment ranges and draw setup.
                                // Restore the original IB before any subsequent native pass.
                                auto& slot = pass->geometry->GetGeometryRuntimeData().rendererData->indexBuffer;
                                struct Restore {
                                    REX::W32::ID3D11Buffer*& slot;
                                    REX::W32::ID3D11Buffer* previous;
                                    ~Restore() { slot = previous; }
                                } restore{slot, slot};
                                slot = reinterpret_cast<REX::W32::ID3D11Buffer*>(indices);
                                if (auto original = origDraw.load()) original(pass, technique, alphaTest, flags);
                                return;
                            }
                        }
                        (kind == trees ? filteredTrees : filteredObjects).fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    }
    if ((ribbonActive || (technique == kHorizonTechnique && waterHorizonArmed)) && pass) {
        const bool repair = technique == kHorizonTechnique && IsHorizonImagePass(pass);
        UINT sample = RibbonCapture::maxDraws;
        if (ribbonActive && ProbeRibbonDraw(*pass, technique, sample))
            return;
        if (auto original = origDraw.load()) {
            WaterHorizonPass pending;
            if (repair) {
                const HitchScope image(FrameHitch::Part::Image);
                // Consume the arm before calling into the engine. An absent
                // snapshot or a nested draw must never replay an older frame.
                waterHorizonArmed = false;
                pending = std::exchange(waterHorizon, WaterHorizonPass{});
                if (!pending.candidate.nativeReverse && pending.traceMode != ImageTraceMode::Reference &&
                    !CaptureBeforeImagePass(pending)) {
                    if (pending.deferred) {
                        verifiedFog = {};
                        const auto n = ++runtime.deferredFogDropLogs;
                        if (n <= 4 || (n & (n - 1)) == 0)
                            spdlog::warn("[ImageFog] frame {} deferred fog repair skipped: CaptureBeforeImagePass failed (count={})",
                                         pending.frame, n);
                    }
                    pending = {};
                }
                if (pending.traceId) {
                    try {
                        pending.trace = std::make_unique<ImageStageTrace>();
                        pending.trace->Start(pending.traceId, pending.frame, pending.traceMode, pending.deferred,
                                             pending.imageFog, runtime.context.Get(), pending.color.Get());
                    } catch (const std::exception& e) {
                        spdlog::warn("[ImageTrace] not started {}", e.what());
                    }
                }
            }
            original(pass, technique, alphaTest, flags);
            if (sample < RibbonCapture::maxDraws && ribbon.capture) {
                ribbon.capture->CopyRows(sample, true);
                ribbon.capture->RecordBindings(sample);
            }
            if (pending.color && pending.frame == runtime.frameNumber) {
                const HitchScope image(FrameHitch::Part::Image);
                RepairAfterImagePass(pending);
            }
        }
        return;
    }
    if (auto original = origDraw.load()) {
        auto* sample = observingWorld;
        const bool lighting = sample && !currentCascade && sample->ShouldSample(pass);
        const auto shaderType = (pass && pass->shader) ? pass->shader->shaderType.get() : RE::BSShader::Type::None;
        const bool snowShader = shaderType == RE::BSShader::Type::Lighting ||
            shaderType == RE::BSShader::Type::Grass || shaderType == RE::BSShader::Type::DistantTree;
        const bool snowAllowed = runtime.settings.csSnowCover &&
            runtime.lighting.CommunityShaders() &&
            runtime.backend && runtime.backend->NativeSnowCoverCompiled();
        const bool captureSnow = !currentCascade && snowAllowed &&
            runtime.snowCoverFrame != runtime.frameNumber &&
            snowShader && renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId() && runtime.context;
        if (!snowAllowed && runtime.snowCoverFrame != UINT64_MAX &&
            renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId())
            runtime.ClearSnowCoverSrvs();
        if (whitelist_census::sampling && pass && pass->geometry) {
            auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
            const bool fp = acc && Flags(*acc).firstPerson;
            const auto mode = acc ? static_cast<std::uint32_t>(acc->GetRuntimeData().renderMode) : 0xFFFFFFFFu;
            const auto t0 = std::chrono::steady_clock::now();
            original(pass, technique, alphaTest, flags);
            const auto dt = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            if (acc && !fp) {
                whitelist_census::Observe(*pass, technique, alphaTest, mode, dt);
            }
        } else {
            if (!whitelist_census::sampling && whitelist_census::activeFrame.load(std::memory_order_relaxed)) {
                whitelist_census::offThreadDraws.fetch_add(1u, std::memory_order_relaxed);
            }
            original(pass, technique, alphaTest, flags);
        }
        if (lighting && observingWorld == sample && sample->Observe())
            observingWorld = nullptr;
        if (captureSnow && runtime.snowCoverFrame != runtime.frameNumber)
            runtime.TryCaptureSnowCoverSrvs(runtime.sawMainColorFrame == runtime.frameNumber);
    }
}
__declspec(noinline) void DrawCandidate(RE::BSRenderPass* pass, std::uint32_t technique, bool alphaTest,
                                        std::uint32_t flags) {
    // A recursive pass must never borrow the enclosing shape's permit.
    if (activecell::Scope::Active()) {
        activecell::Scope nested(nullptr, {}, 0);
        return Draw(pass, technique, alphaTest, flags);
    }
    auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
    if (!acc || Flags(*acc).firstPerson || unsigned(acc->GetRuntimeData().renderMode) || Transitioning())
        return Draw(pass, technique, alphaTest, flags);
    activecell::Scope scope(pass, {}, technique);
    Draw(pass, technique, alphaTest, flags);
}

__declspec(noinline) void DrawCensus(RE::BSRenderPass* pass, std::uint32_t technique, bool alphaTest,
                                     std::uint32_t flags) {
    activecell::Owner owner{};
    if (!Transitioning() && pass && pass->geometry) {
        auto* acc = dispatching ? dispatching : Accumulator::GetCurrentAccumulator();
        if (acc && !Flags(*acc).firstPerson) {
            const auto mode = static_cast<unsigned>(acc->GetRuntimeData().renderMode);
            owner = census::Observe(*pass, alphaTest, mode);
        }
    }
    activecell::Scope scope(pass, owner, technique);
    Draw(pass, technique, alphaTest, flags);
}

// Selected only at startup. The ordinary entry has no extra lookup or
// static submission detour when ActiveCellStaticNanite is disabled.
void DrawActive(RE::BSRenderPass* pass, std::uint32_t technique, bool alphaTest, std::uint32_t flags) {
    if (auto* filter = activecell::experiment::evaluating) {
        if (activecell::Scope::Active() ||
            (!alphaTest && pass && filter->Candidate(reinterpret_cast<std::uintptr_t>(pass->geometry), technique)
             && pass->shaderProperty))
            return DrawCandidate(pass, technique, alphaTest, flags);
    } else if (census::sampling) return DrawCensus(pass, technique, alphaTest, flags);
    Draw(pass, technique, alphaTest, flags);
}
DirectX::XMFLOAT3 Vector(const RE::NiPoint3& p) {
    return {p.x, p.y, p.z};
}
// ---- Live camera resolution ---------------------------------------------------------------------------------------
// RendererShadowState::cameraData after the main accumulator's Finish holds whatever camera the engine bound last
// (seen live on LoreRim AE 1.6.1170: a fixed narrow-FOV camera at posAdjust (-50, 600, 80), projY 23.8, far 20481).
// BSGraphics::State::cameraDataCacheA keeps one CameraStateData per (NiCamera, jitter) instead. Mirror its SE/AE
// layout ourselves: CommonLib's GetCameraStateRuntimeData() relocates to +0x8, but ViewData is alignas(16), so the
// view data really starts at +0x10.
#pragma warning(push)
#pragma warning(disable : 4324) // ViewData is alignas(16): padding after referenceCamera is the real layout
struct CameraStateMirror {
    RE::NiCamera* referenceCamera;      // 000 borrowed identity: compare only, never dereference
    RE::BSGraphics::ViewData viewData;  // 010
    RE::NiPoint3 posAdjust;             // 260
    RE::NiPoint3 currentPosAdjust;      // 26C
    RE::NiPoint3 previousPosAdjust;     // 278
    bool useJitter;                     // 284
};
#pragma warning(pop)
static_assert(offsetof(CameraStateMirror, viewData) == 0x10);
static_assert(offsetof(CameraStateMirror, posAdjust) == 0x260);
static_assert(offsetof(CameraStateMirror, currentPosAdjust) == 0x26C);
static_assert(offsetof(CameraStateMirror, previousPosAdjust) == 0x278);
static_assert(offsetof(CameraStateMirror, useJitter) == 0x284);
static_assert(sizeof(CameraStateMirror) == 0x290);
#ifndef ENABLE_SKYRIM_VR // CommonLib hides these members in a build for both layouts
static_assert(sizeof(RE::BSGraphics::CameraStateData) == sizeof(CameraStateMirror));
static_assert(offsetof(RE::BSGraphics::CameraStateData, camViewData) == 0x10);
static_assert(offsetof(RE::BSGraphics::CameraStateData, posAdjust) == 0x260);
#endif

struct ResolvedCamera {
    DirectX::XMFLOAT4X4 viewMat{}, projMat{}, viewProj{}, viewProjUnjittered{}, prevViewProjUnjittered{};
    DirectX::XMFLOAT3 posAdjust{}, prevPosAdjust{}, eye{};
    float error{FLT_MAX}; // |eye - WorldRootCamera translate|
    const char* source{"none"};
    bool jittered{};
};
// Shadow state captured on the stack when Finish begins (forensics + fallback only).
struct ShadowCamera {
    RE::BSGraphics::ViewData view{};
    RE::NiPoint3 posAdjust{}, prevPosAdjust{};
    bool valid{};
};
// The same for both eyes of Skyrim VR. The viewport covers both halves.
struct ShadowEyes {
    std::array<ShadowCamera, 2> eye;
    float viewNear{}, viewFar{};
    D3D11_VIEWPORT viewport{};
    static ShadowEyes Read(RE::BSGraphics::RendererShadowState& shadow) {
        auto& d = shadow.GetVRRuntimeData();
        ShadowEyes eyes;
        for (unsigned i = 0; i < 2; ++i)
            eyes.eye[i] = {d.cameraData.getEye(i), d.posAdjust.getEye(i), d.previousPosAdjust.getEye(i), true};
        eyes.viewNear = d.viewNear, eyes.viewFar = d.viewFar;
        const auto& v = d.viewPort;
        eyes.viewport = {v.topLeftX, v.topLeftY, v.width, v.height, v.minDepth, v.maxDepth};
        return eyes;
    }
    const char* Problem(const RE::NiPoint3& worldCamera) const {
        const auto camera = [](const ShadowCamera& c) { return vr::EyeCamera{c.view.viewMat, c.view.projMat, Vector(c.posAdjust)}; };
        return vr::Problem(camera(eye[0]), camera(eye[1]), Vector(worldCamera));
    }
};

DirectX::XMFLOAT3 EyeRel(const DirectX::XMFLOAT4X4& viewProj) {
    return viewer::D3D11NaniteRenderer::EyeFromViewProj(viewProj);
}
float Distance(const DirectX::XMFLOAT3& a, const RE::NiPoint3& b) {
    const float x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    return std::sqrt(x * x + y * y + z * z);
}
ResolvedCamera FromView(const RE::BSGraphics::ViewData& v, const RE::NiPoint3& pos, const RE::NiPoint3& prev,
                        const RE::NiPoint3& truth, const char* source, bool jittered) {
    ResolvedCamera c;
    c.viewMat = v.viewMat;
    c.projMat = v.projMat;
    c.viewProj = v.viewProjMat;
    c.viewProjUnjittered = v.viewProjMatrixUnjittered;
    c.prevViewProjUnjittered = v.previousViewProjMatrixUnjittered;
    c.posAdjust = Vector(pos);
    c.prevPosAdjust = Vector(prev);
    const auto rel = EyeRel(c.viewProj);
    c.eye = {rel.x + pos.x, rel.y + pos.y, rel.z + pos.z};
    c.error = Distance(c.eye, truth);
    c.source = source;
    c.jittered = jittered;
    return c;
}
std::span<const CameraStateMirror> CameraCache(RE::BSGraphics::State* state) {
    if (REL::Module::IsVR()) return {}; // ShadowEyes has both cameras
    auto& cache = state->GetRuntimeData().cameraDataCacheA;
    if (cache.empty() || cache.size() > 64)
        return {};
    return {reinterpret_cast<const CameraStateMirror*>(cache.data()), cache.size()};
}
void LogCameraForensics(RE::BSGraphics::State* state, RE::NiCamera* worldCam,
                        auto& post, const ShadowCamera& preFinishShadow) {
    const auto& truth = worldCam->world.translate;
    spdlog::info("[Camera] forensic dump frame {}: WorldRootCamera={} translate=({:.1f}, {:.1f}, {:.1f}) frustum "
                 "near={} far={}",
                 runtime.frameNumber, fmt::ptr(worldCam), truth.x, truth.y, truth.z,
                 worldCam->GetRuntimeData2().viewFrustum.fNear, worldCam->GetRuntimeData2().viewFrustum.fFar);
    const auto cache = CameraCache(state);
    spdlog::info("[Camera]   cameraDataCacheA entries={}", cache.size());
    for (std::size_t i = 0; i < cache.size(); ++i) {
        const auto& e = cache[i];
        const auto rel = EyeRel(e.viewData.viewProjMat);
        const auto& p = e.viewData.projMat;
        const float zNear = p._33 != 0 ? -p._34 * p._43 / p._33 : 0;
        const float zFar = p._34 != p._33 ? p._43 / (p._34 - p._33) : 0;
        spdlog::info("[Camera]   [{}] cam={}{} jitter={} posAdjust=({:.1f}, {:.1f}, {:.1f}) current=({:.1f}, {:.1f}, "
                     "{:.1f}) previous=({:.1f}, {:.1f}, {:.1f}) eyeRel=({:.2f}, {:.2f}, {:.2f}) proj _11={:.4f} "
                     "_22={:.4f} near={:.2f} far={:.1f} |posAdjust-world|={:.2f}",
                     i, fmt::ptr(e.referenceCamera), e.referenceCamera == worldCam ? " (WorldRootCamera)" : "",
                     e.useJitter, e.posAdjust.x, e.posAdjust.y, e.posAdjust.z, e.currentPosAdjust.x,
                     e.currentPosAdjust.y, e.currentPosAdjust.z, e.previousPosAdjust.x, e.previousPosAdjust.y,
                     e.previousPosAdjust.z, rel.x, rel.y, rel.z, p._11, p._22, zNear, zFar,
                     e.posAdjust.GetDistance(truth));
    }
    auto shadowLine = [&](const char* when, const RE::BSGraphics::ViewData& v, const RE::NiPoint3& pos) {
        spdlog::info("[Camera]   shadow {} posAdjust=({:.1f}, {:.1f}, {:.1f}) proj _11={:.4f} _22={:.4f} "
                     "|posAdjust-world|={:.2f}",
                     when, pos.x, pos.y, pos.z, v.projMat._11, v.projMat._22, pos.GetDistance(truth));
    };
    if (preFinishShadow.valid)
        shadowLine("before Finish", preFinishShadow.view, preFinishShadow.posAdjust);
    shadowLine("after Finish ", post.cameraData.getEye(0), post.posAdjust.getEye(0));
}
// Main pass: the WorldRootCamera's cache entry (jittered first, so the composite's SV_Depth matches the TAA/DLSS
// jittered scene depth), then the shadow state before/after Finish. Anything farther than kMaxCameraError from
// the engine camera is a non-world camera and is rejected.
constexpr float kMaxCameraError = 50.0f;
ResolvedCamera ResolveMainCamera(RE::BSGraphics::State* state,
                                 auto& post,
                                 RE::NiCamera* worldCam,
                                 const ShadowCamera& preFinishShadow) {
    const auto& truth = worldCam->world.translate;
    ResolvedCamera best;
    auto consider = [&](ResolvedCamera c) {
        if (c.error < kMaxCameraError && (best.error >= kMaxCameraError || (c.jittered && !best.jittered)))
            best = c;
        else if (best.error >= kMaxCameraError && c.error < best.error)
            best = c; // keep the nearest rejected candidate for the log
    };
    for (const auto& e : CameraCache(state)) {
        if (e.referenceCamera != worldCam)
            continue;
        // posAdjust and currentPosAdjust normally agree; take whichever reproduces the engine camera.
        auto a = FromView(e.viewData, e.posAdjust, e.previousPosAdjust, truth, "cameraDataCacheA.posAdjust",
                          e.useJitter);
        auto b = FromView(e.viewData, e.currentPosAdjust, e.previousPosAdjust, truth,
                          "cameraDataCacheA.currentPosAdjust", e.useJitter);
        consider(b.error < a.error ? b : a);
    }
    if (best.error < kMaxCameraError)
        return best;
    if (preFinishShadow.valid)
        consider(FromView(preFinishShadow.view, preFinishShadow.posAdjust, preFinishShadow.prevPosAdjust, truth,
                          "RendererShadowState(before Finish)", false));
    consider(FromView(post.cameraData.getEye(0), post.posAdjust.getEye(0), post.previousPosAdjust.getEye(0), truth,
                      "RendererShadowState(after Finish)", false));
    return best;
}

DirectX::XMFLOAT3 Color(const RE::NiColor& c, float scale = 1) {
    return {c.red * scale, c.green * scale, c.blue * scale};
}

void CaptureLighting(SkyrimFrameSnapshot& f) {
    auto& state = RE::BSShaderManager::State::GetSingleton();
    const auto& ambient = state.directionalAmbientTransform;
    f.directionalAmbientScale = ambient.scale;
    for (unsigned i = 0; i < 3; ++i) {
        const auto& row = ambient.rotate.entry[i];
        f.directionalAmbientTransform[i] = {row[0], row[1], row[2], ambient.translate[i]};
    }
    if (const auto* calendar = RE::Calendar::GetSingleton())
        f.gameHour = calendar->GetHour();
    if (const auto* sky = RE::Sky::GetSingleton()) {
        for (unsigned axis = 0; axis < 3; ++axis)
            for (unsigned side = 0; side < 2; ++side)
                f.directionalAmbient[axis][side] = Color(sky->directionalAmbientColors[axis][side]);
        float windSpeed = (std::isfinite(sky->windSpeed) && sky->windSpeed > 0.001f) ? sky->windSpeed : -1.0f;
        if (windSpeed < 0.0f) {
            const float cur = sky->currentWeather ? static_cast<float>(sky->currentWeather->data.windSpeed) / 255.0f : 0.25f;
            const float prev = sky->lastWeather ? static_cast<float>(sky->lastWeather->data.windSpeed) / 255.0f : cur;
            const float pct = std::isfinite(sky->currentWeatherPct) ? std::clamp(sky->currentWeatherPct, 0.0f, 1.0f) : 1.0f;
            windSpeed = prev + (cur - prev) * pct;
        }
        f.windSpeed = std::clamp(windSpeed, 0.0f, 2.0f);
        if (std::isfinite(sky->windAngle))
            f.windDir = {std::sin(sky->windAngle), std::cos(sky->windAngle)};
    }
    auto* scene = state.shadowSceneNode[0];
    if (!scene)
        return;
    const auto& data = scene->GetRuntimeData();
    if (auto* light = data.sunLight; light && light->light) {
        auto* sun = netimmerse_cast<RE::NiDirectionalLight*>(light->light.get());
        if (sun) {
            const auto& radiance = sun->GetLightRuntimeData();
            f.sunDir = Vector(sun->GetWorldDirection());
            f.sunColor = Color(radiance.diffuse, radiance.fade);
            f.sunAmbient = Color(radiance.ambient, radiance.fade);
        }
    }
    if (const auto& fog = data.fogProperty) {
        f.fogNearColor = Color(fog->nearColor);
        f.fogFarColor = Color(fog->farColor);
        f.fogNear = fog->nearDistance;
        f.fogFar = fog->farDistance;
        f.fogPower = fog->power;
        f.fogClamp = fog->clamp;
    }
}
enum class ReflectionPrepResult : std::uint8_t {
    Proceed,
    SkipClean,
    RejectFailure,
};

ReflectionPrepResult CapturePlane(SkyrimFrameSnapshot& f, Accumulator* acc, bool hasCubeMapRT) {
    auto* water = RE::TESWaterSystem::GetSingleton();
    if (!water) return ReflectionPrepResult::Proceed;
    std::optional<RE::NiPlane> plane;
    std::uint16_t flags{};
    unsigned count{}, face{};
    {
        const LockScope breadcrumb("water");
        RE::BSSpinLockGuard lock(water->lock);
        count = water->waterReflections.size();
        for (const auto& reflection : water->waterReflections) {
            if (!reflection || reflection->sorter.get() != acc) continue;
            plane = reflection->reflectPlane;
            flags = reflection->flags.underlying();
            face = reflection->currentCubeMapFace;
            break;
        }
    }
    if (plane) {
        const auto& p = *plane;
        const auto cls = water::ClassifyReflection(flags, Vector(p.normal), p.constant, hasCubeMapRT);
        if (cls.kind == water::ReflectionKind::Skip)
            return ReflectionPrepResult::SkipClean;
        if (cls.kind == water::ReflectionKind::Cubemap) {
            f.hasWaterReflectPlane = false;
            f.waterReflectPlane = {};
            return ReflectionPrepResult::Proceed;
        }
        if (cls.invalidPlane) {
            if (!runtime.reflectionLoggedInvalidPlane.exchange(true, std::memory_order_relaxed))
                spdlog::warn("[Reflection] frame {} invalid planar clip plane normal=({},{},{}) c={} flags=0x{:04X} face={}",
                             f.frameNumber, p.normal.x, p.normal.y, p.normal.z, p.constant, flags, face);
            return ReflectionPrepResult::RejectFailure;
        }
        f.waterReflectPlane = cls.clipPlane;
        f.hasWaterReflectPlane = cls.hasClipPlane;
        return ReflectionPrepResult::Proceed;
    }
    if (!hasCubeMapRT && !runtime.reflectionLoggedNoMatch.exchange(true, std::memory_order_relaxed))
        spdlog::warn("[Reflection] frame {} kWaterReflectionPass had no matching TESWaterReflections entry (count={}); "
                     "rendering without planar clip plane",
                     f.frameNumber, count);
    return ReflectionPrepResult::Proceed;
}

bool InspectReflectionTargets(ID3D11RenderTargetView* passRTV, ID3D11RenderTargetView* mainRTV,
                              ID3D11DepthStencilView* passDSV, water::ReflectionTargetDesc& outRtvDesc,
                              water::ReflectionTargetDesc& outDsvDesc) {
    outRtvDesc = {};
    outDsvDesc = {};
    if (passRTV) {
        ComPtr<ID3D11Resource> res;
        ComPtr<ID3D11Texture2D> tex;
        passRTV->GetResource(&res);
        if (res && SUCCEEDED(res.As(&tex))) {
            D3D11_TEXTURE2D_DESC td{};
            tex->GetDesc(&td);
            outRtvDesc = {td.Width, td.Height, td.SampleDesc.Count, false};
        }
    }
    if (passDSV) {
        ComPtr<ID3D11Resource> res;
        ComPtr<ID3D11Texture2D> tex;
        passDSV->GetResource(&res);
        D3D11_DEPTH_STENCIL_VIEW_DESC vd{};
        passDSV->GetDesc(&vd);
        if (res && SUCCEEDED(res.As(&tex))) {
            D3D11_TEXTURE2D_DESC td{};
            tex->GetDesc(&td);
            outDsvDesc = {td.Width, td.Height, td.SampleDesc.Count,
                          (vd.Flags & D3D11_DSV_READ_ONLY_DEPTH) != 0u};
        } else {
            outDsvDesc.readOnlyDepth = true;
        }
    }
    return water::AreReflectionTargetsCompatible(passRTV != nullptr, passRTV != nullptr && passRTV == mainRTV,
                                                 outRtvDesc, passDSV != nullptr, outDsvDesc);
}

void UpdateReflectionFilterGate(bool succeeded) {
    runtime.reflectionGate.OnReflectionResult(succeeded);
    const auto mask = drawFilter.load(std::memory_order_relaxed);
    const bool allow = runtime.reflectionGate.ShouldSuppress(
        runtime.settings.enabled, runtime.settings.enableWaterReflections, mask != 0u, false,
        resetPending.load(std::memory_order_relaxed), parentLoadPending.load(std::memory_order_relaxed));
    const bool prev = runtime.reflectionFilterEnabled.exchange(allow, std::memory_order_relaxed);
    if (prev && !allow)
        spdlog::warn("[Reflection] frame {} paused reflection LOD suppression after {} consecutive failed/skipped passes",
                     runtime.frameNumber, water::ReflectionSuppressionGate::kFailureThreshold);
}

// The main view is normally drawn once the accumulator has finished. With native
// lighting it is drawn inside the renderer's opaque pass, followed by overlays.
enum class MainStage { Complete, Surfaces, Overlays };

struct EarlyPass {
    Accumulator* owner{};
    const WorldDrawTargets* targets{};
    const ShadowCamera* camera{};
    const ShadowEyes* eyes{};
    bool drawn{};
    bool complete{};
    // Why the installed lighting did not get our surfaces. Without the call at its end the pass is unknown.
    LightingFallback::Reason missed{LightingFallback::Reason::Pass};
};
thread_local EarlyPass* earlyPass{}; // points into the current Finish stack
using BlendedDecalsFn = void (*)(Accumulator*, std::uint32_t);
std::atomic<BlendedDecalsFn> origBlendedDecals{};

// The renderer replaces slots 2 to 7 for the length of its deferred pass and leaves slots 0 and 1
// to Skyrim. On the 3D World Map (or without motion vectors) Skyrim leaves slot 1 unbound (kNONE).
bool CaptureNativeLighting(viewer::NativeLightingInputs& in, Renderer& renderer,
                           const RE::BSGraphics::RendererShadowState& shadow, bool worldMapPass = false) {
    using RT = RE::RENDER_TARGETS;
    constexpr std::uint32_t layout[]{RT::kMAIN, RT::kMOTION_VECTOR, RT::kRAWINDIRECT_DOWNSCALED, RT::kINDIRECT,
                                     RT::kINDIRECT_DOWNSCALED, RT::kRAWINDIRECT, RT::kRAWINDIRECT_PREVIOUS,
                                     RT::kRAWINDIRECT_PREVIOUS_DOWNSCALED};
    auto& textures = renderer.GetRuntimeData().renderTargets;
    const auto& slots = TargetSlots(shadow);
    for (std::size_t i = 0; i < std::size(layout); ++i) {
        const auto actual = static_cast<std::uint32_t>(slots[i]);
        // Skyrim VR has other passes without a second target.
        if (i == 1 && !REL::Module::IsVR() && actual == static_cast<std::uint32_t>(RT::kNONE)) {
            in.targets[1] = nullptr;
            continue;
        }
        if (actual != layout[i]) {
            if (worldMapPass) {
                static bool loggedMap{};
                if (!std::exchange(loggedMap, true))
                    spdlog::warn("[WorldMap] NativeLighting slot {} expected {} got {} (slots=[{},{},{},{},{},{},{},{}])",
                                 i, layout[i], actual,
                                 static_cast<std::uint32_t>(slots[0]), static_cast<std::uint32_t>(slots[1]),
                                 static_cast<std::uint32_t>(slots[2]), static_cast<std::uint32_t>(slots[3]),
                                 static_cast<std::uint32_t>(slots[4]), static_cast<std::uint32_t>(slots[5]),
                                 static_cast<std::uint32_t>(slots[6]), static_cast<std::uint32_t>(slots[7]));
            } else {
                static bool logged{};
                if (!std::exchange(logged, true))
                    spdlog::warn("[NativeLighting] slot {} expected {} got {}", i, layout[i], actual);
            }
            return false;
        }
        in.targets[i] = reinterpret_cast<ID3D11RenderTargetView*>(textures[layout[i]].RTV);
        if (!in.targets[i]) return false;
    }
    in.Capture(*runtime.context.Get());
    using DS = RE::RENDER_TARGETS_DEPTHSTENCIL;
    const auto& dss = renderer.GetDepthStencilData().depthStencils;
    in.hostDepthPostZ = reinterpret_cast<ID3D11ShaderResourceView*>(dss[DS::kPOST_ZPREPASS_COPY].depthSRV);
    in.hostDepthMain = reinterpret_cast<ID3D11ShaderResourceView*>(dss[DS::kMAIN].depthSRV);
    if ((!in.textures[38] || !in.textures[44]) && runtime.settings.csSnowCover &&
        runtime.backend && runtime.backend->NativeSnowCoverCompiled() &&
        runtime.snowCoverFrame == runtime.frameNumber) {
        for (std::size_t i = 0; i < runtime.snowCoverSrvs.size(); ++i)
            if (!in.textures[38 + i] && runtime.snowCoverSrvs[i])
                in.textures[38 + i] = runtime.snowCoverSrvs[i];
    }
    // The light grid is optional. A diffuse resolve needs only the shared, feature and per-frame buffers.
    const bool ready = in.constants[5] && in.constants[6] && in.constants[12] && in.textures[17];
    if (!ready && worldMapPass) {
        static bool loggedBufs{};
        if (!std::exchange(loggedBufs, true))
            spdlog::warn("[WorldMap] NativeLighting missing host resources: c5={} c6={} c12={} t17={}",
                         in.constants[5] != nullptr, in.constants[6] != nullptr,
                         in.constants[12] != nullptr, in.textures[17] != nullptr);
    }
    if (!ready) return false;
    static viewer::HostBufferSizes sizes; // Render thread only
    std::array<std::uint32_t, 3> now{};
    for (std::size_t i = 0; i < now.size(); ++i) {
        D3D11_BUFFER_DESC desc{};
        in.constants[viewer::HostBufferSizes::slots[i]]->GetDesc(&desc);
        now[i] = desc.ByteWidth;
    }
    if (const int slot = sizes.Check(now); slot >= 0) {
        static bool logged{};
        if (!std::exchange(logged, true))
            spdlog::warn("[NativeLighting] frame {}: Community Shaders changed the size of b{} after startup. The distance keeps "
                         "the built-in lighting until Skyrim restarts, so the compiled lighting never reads a layout it was "
                         "not built for.", runtime.frameNumber, slot);
        return false;
    }
    return true;
}

void ReportSession(const RE::TESWorldSpace& world) {
    if (std::exchange(runtime.summaryWritten, true)) return;
    try {
        diagnostics::Session session;
        const auto version = REL::Module::get().version();
        const auto& profile = runtime.startup.gameProfile;
        session.runtime = version.string(".") + (REL::Module::IsVR() ? " (VR)" : version.minor() == 5 ? " (SE)" : " (AE)");
        session.runtime += profile.store == profiles::Store::GOG ? " GOG" : " Steam";
        if (profile.IsExperimental()) session.runtime += " experimental";
        session.raster = runtime.backend->RasterMode();
        session.world = world.GetFormID();
        session.dataset = runtime.worldId.value_or(0);
        if (const auto* name = world.GetFormEditorID()) session.worldName = name;
        if (const auto& build = runtime.startup.build)
            session.recipe = std::format("{} key={:016X}", autocook::Name(build->detail), build->key);
        else
            session.recipe = "Data package";
        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC desc{};
        if (SUCCEEDED(runtime.device.As(&dxgi)) && SUCCEEDED(dxgi->GetAdapter(&adapter)) &&
            SUCCEEDED(adapter->GetDesc(&desc))) {
            session.gpu = autocook::Utf8(desc.Description);
            session.vramMiB = desc.DedicatedVideoMemory >> 20;
        }
        diagnostics::Summary(std::move(session));
    } catch (...) {
        spdlog::warn("[Session Summary] adapter or cache information unavailable");
    }
}

// Debug views and comparisons that show their own picture, never the installed lighting.
bool UsesOwnPicture() {
    return (runtime.settings.debugMode && !runtime.FrameSettings().UsesLitView()) || runtime.photoMode.state.full ||
           runtime.photoMode.state.sources || runtime.settings.ImageTrace() != ImageTraceMode::Off ||
           runtime.settings.ribbonProbe != RibbonProbe::Off;
}

void UseEye(SkyrimFrameSnapshot& f, const ShadowEyes& eyes, unsigned index) {
    const auto& e = eyes.eye[index];
    f.eyeIndex = index;
    f.viewMat = e.view.viewMat;
    f.projMat = e.view.projMat;
    f.viewProjMat = e.view.viewProjMat;
    f.viewProjUnjittered = e.view.viewProjMatrixUnjittered;
    f.prevViewProjUnjittered = e.view.previousViewProjMatrixUnjittered;
    f.posAdjust = Vector(e.posAdjust);
    f.prevPosAdjust = Vector(e.prevPosAdjust);
}
template <class Draw> void ForEachEye(SkyrimFrameSnapshot& f, const ShadowEyes& eyes, Draw&& draw) {
    const auto whole = f.viewport;
    for (unsigned i = 0; i < 2; ++i) {
        UseEye(f, eyes, i);
        f.viewport = vr::HalfOf(whole, i);
        draw();
    }
    f.viewport = whole;
}
// The settings window stays closed in Skyrim VR, so a saved INI applies by itself.
void WatchConfig() {
    if (runtime.frameNumber % 60) return;
    using Times = std::array<std::filesystem::file_time_type, 2>;
    static std::optional<Times> seen;
    std::error_code ec;
    const Times now{std::filesystem::last_write_time(runtime.startup.ini, ec),
                    std::filesystem::last_write_time(CustomIni(runtime.startup.ini), ec)};
    if (std::exchange(seen, now).value_or(now) == now) return;
    ReadConfig();
    spdlog::info("[VR] frame {} INI reloaded, enabled={}", runtime.frameNumber, runtime.settings.enabled);
    spdlog::default_logger()->flush();
}
void FinishEyes(const EarlyPass& early, const WorldDrawTargets& observed) {
    if (!runtime.settings.enabled || !runtime.exteriorFrame || runtime.stopped || Transitioning() ||
        !runtime.backend->IsDatasetReady())
        return;
    if (early.drawn) {
        runtime.mainPassReady = true;
        runtime.worldPass.Confirm(runtime.frameNumber);
        if (std::exchange(runtime.firstGridDraw, false)) runtime.gridStart = {};
    } else if (observed.main) {
        runtime.lighting.Missed(runtime.frameNumber, early.missed);
    }
}

void Dispatch(Accumulator* self, bool reflection, const WorldDrawTargets& observed,
              const ShadowCamera& preFinishShadow, MainStage stage = MainStage::Complete,
              LightingFallback::Reason missed = LightingFallback::Reason::None, const ShadowEyes* eyes = nullptr) {
    if (renderThread.load(std::memory_order_relaxed) != ::GetCurrentThreadId() || !runtime.haveDevice ||
        runtime.stopped || Transitioning())
        return;
    if (reflection && (!runtime.settings.enabled || !runtime.settings.enableWaterReflections || !runtime.lighting.AllowsReflection()))
        return;
    const bool observeTraversal = !reflection && (runtime.settings.traversalRun || runtime.perf.traversal.id);
    const bool activeCapture = runtime.activeAtStart && !reflection && census::CaptureRequested();
    if (!runtime.settings.enabled && !observeTraversal && !activeCapture)
        return;
    Progress(reflection ? Phase::Reflection : Phase::Render);
    const HitchScope dispatch(reflection ? FrameHitch::Part::Reflection : FrameHitch::Part::Main);
    auto* world = Exterior();
    auto* mgr = Manager::GetActiveManager();
    const bool inMapMode = mgr && mgr->mapMode;
    WorldMapContext mapView{};
    if (!reflection && inMapMode) mapView = InspectWorldMap(false, false);
    const bool worldMapPass = !reflection && inMapMode && runtime.worldMapActive && mapView.active;
    if (worldMapPass) {
        if (RE::BSShaderManager::State::GetSingleton().interior || !runtime.worldId.value_or(0))
            return;
    } else {
        if (!world || !runtime.exteriorFrame || runtime.gridWorldId != world->GetFormID() ||
            RE::BSShaderManager::State::GetSingleton().interior)
            return;
        if (mgr && (mgr->mapMode || !MatchesTerrain(world, mgr)))
            return;
    }
    // The loading screen renders a Tamriel-flagged scene with the loading-menu camera (seen live: posAdjust at the
    // menu origin, zero sun/fog). Never draw the distant world into it.
    if (auto* ui = RE::UI::GetSingleton(); ui && ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME))
        return;
    auto* renderer = Renderer::GetSingleton();
    auto* shadow = RE::BSGraphics::RendererShadowState::GetSingleton();
    auto* state = RE::BSGraphics::State::GetSingleton();
    if (!renderer || !shadow || !state)
        return;
    auto& rd = renderer->GetRuntimeData();
    if (reinterpret_cast<ID3D11DeviceContext*>(rd.context) != runtime.context.Get())
        return;
    if (eyes && stage == MainStage::Surfaces && TargetSlots(*shadow)[0] != RE::RENDER_TARGETS::kMAIN) {
        // Skyrim VR first finishes a small pass without the world's targets.
        if (earlyPass) earlyPass->missed = LightingFallback::Reason::Pass;
        return;
    }
    SkyrimFrameSnapshot f;
    f.isWorldMap = worldMapPass;
    f.settings = runtime.FrameSettings();
    f.settings.ApplyEnbAvailability(runtime.enb.frame.active);
    if (worldMapPass) {
        f.settings.enableDistantGrass = false;
        f.settings.enableDistantFx = false;
        f.settings.repairWaterHorizon = false;
        f.settings.matchImageFog = false;
        f.settings.preserveNativeDepthTies = false;
        f.settings.sceneDepthHiZ = false;
        f.settings.enbShading = false;
        f.settings.terrainShadows = false;
        f.settings.distantSunShadows = false;
        f.settings.groundShadows = false;
        f.settings.virtualTerrain = false;
        f.settings.smoothCellHandoff = false;
        f.settings.treeSway = false;
        f.settings.nativeDetail = false;
        f.settings.wideDetail = false;
        f.settings.staticLights = false;
        f.settings.surfaceMasks = false;
        f.settings.landSurface = false;
        f.settings.predictiveStreaming = false;
        f.settings.reuseDistantGrass = false;
    }
    viewer::NativeLightingInputs nativeInputs;
    viewer::NativeNearShadows resolvedNearShadows;
    static const bool communityShaders = ::GetModuleHandleW(L"CommunityShaders.dll") != nullptr;
    f.communityShaders = communityShaders;
    f.frameNumber = runtime.frameNumber;
    f.device = runtime.device.Get();
    f.context = runtime.context.Get();
    // Native reflection draws are never suppressed by the comparison; 3D World Map renders all cells.
    f.activeCells = worldMapPass ? &runtime.worldMapAllVisible : (reflection ? &runtime.realCells : &runtime.cells);
    f.grassActiveCells = worldMapPass ? nullptr : &runtime.grassCells;
    if (runtime.photoMode.state.handoffMode) f.settings.smoothCellHandoff = false;
    if (runtime.photoMode.state.nativeDetailBoost || runtime.photoMode.state.handoffMode)
        f.settings.nativeGrassLimit = 0.f;
    f.worldspaceFormId = runtime.worldId.value_or(0);
    f.parentLod = !worldMapPass && runtime.child != nullptr;
    f.isWaterReflectionPass = reflection;
    if (!reflection && !worldMapPass && world) {
        const auto* waterOwner = water::ResolveWaterOwnerWorld(
            world,
            [](const RE::TESWorldSpace& w) -> const RE::TESWorldSpace* { return w.parentWorld; },
            [](const RE::TESWorldSpace& w) noexcept {
                return w.parentUseFlags.any(RE::TESWorldSpace::ParentUseFlag::kUseWaterData);
            });
        if (waterOwner && waterOwner->lodWater &&
            !waterOwner->flags.any(RE::TESWorldSpace::Flag::kNoLODWater) &&
            std::isfinite(waterOwner->lodWaterHeight))
            f.lodWaterHeight = waterOwner->lodWaterHeight;
    }
    f.suppressedObjects = filteredObjects.load(std::memory_order_relaxed);
    f.suppressedTrees = filteredTrees.load(std::memory_order_relaxed);
    if (mgr) {
        f.culledObjectLOD = mgr->cachedCullState.cullObjects;
        f.culledTreeLOD = mgr->cachedCullState.cullTrees;
    }

    using RT = RE::RENDER_TARGETS;
    const auto& main = rd.renderTargets[RT::kMAIN];
    f.mainRTV = reinterpret_cast<ID3D11RenderTargetView*>(main.RTV);
    ID3D11RenderTargetView* swapped{};
    GameSurface surface;
    if (!reflection) {
        using DS = RE::RENDER_TARGETS_DEPTHSTENCIL;
        const auto& dss = renderer->GetDepthStencilData().depthStencils;
        const auto& depth = dss[DS::kMAIN];
        f.mainDSV = reinterpret_cast<ID3D11DepthStencilView*>(depth.views[0]);
        surface = GameSurface::Inspect(f.mainRTV, main.texture);
        if (!surface.Matches(GameSurface::Inspect(f.mainDSV, depth.texture))) {
            verifiedFog = {};
            return;
        }
        f.rtWidth = surface.width;
        f.rtHeight = surface.height;
        const auto colorView = [&](const auto& slot) -> ID3D11RenderTargetView* {
            if (slot.texture == main.texture) return nullptr;
            auto* view = reinterpret_cast<ID3D11RenderTargetView*>(slot.RTV);
            return surface.Matches(GameSurface::Inspect(view, slot.texture)) ? view : nullptr;
        };
        const auto& normal = rd.renderTargets[RT::kNORMAL_TAAMASK_SSRMASK];
        const auto& alternate = rd.renderTargets[RT::kNORMAL_TAAMASK_SSRMASK_SWAP];
        const auto& motion = rd.renderTargets[RT::kMOTION_VECTOR];
        f.normalRTV = colorView(normal);
        swapped = colorView(alternate);
        if (motion.texture != normal.texture && motion.texture != alternate.texture)
            f.motionRTV = colorView(motion);
        f.mainColorSRV = reinterpret_cast<ID3D11ShaderResourceView*>(main.SRV);
        f.depthSRV = reinterpret_cast<ID3D11ShaderResourceView*>(depth.depthSRV);
        if (!surface.Matches(GameSurface::Inspect(f.mainColorSRV, main.texture))) f.mainColorSRV = nullptr;
        if (!surface.Matches(GameSurface::Inspect(f.depthSRV, depth.texture))) f.depthSRV = nullptr;

        if (f.settings.enabled && f.settings.syncMainCopies) {
            const auto depthView = [&](const auto& slot) -> ID3D11DepthStencilView* {
                if (slot.texture == depth.texture) return nullptr;
                auto* view = reinterpret_cast<ID3D11DepthStencilView*>(slot.views[0]);
                return surface.Matches(GameSurface::Inspect(view, slot.texture)) ? view : nullptr;
            };
            const auto& colorCopy = rd.renderTargets[RT::kMAIN_COPY];
            f.mainCopyDSV = depthView(dss[DS::kMAIN_COPY]);
            f.postZCopyDSV = depthView(dss[DS::kPOST_ZPREPASS_COPY]);
            // Without the copy's depth test this would overwrite nearby objects.
            if (f.mainCopyDSV && colorCopy.texture != normal.texture &&
                colorCopy.texture != alternate.texture && colorCopy.texture != motion.texture)
                f.mainCopyRTV = colorView(colorCopy);
        }
    }
    f.screenWidth = state->screenWidth;
    f.screenHeight = state->screenHeight;
    f.drsScaleX = state->GetRuntimeData().dynamicResolutionWidthRatio;
    f.drsScaleY = state->GetRuntimeData().dynamicResolutionHeightRatio;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    f.context->OMGetRenderTargets(1, &rtv, &dsv);
    f.passRTV = rtv.Get();
    f.passDSV = dsv.Get();
    UINT viewportCount = 1;
    f.context->RSGetViewports(&viewportCount, &f.viewport);
    f.boundViewportCount = viewportCount;
    if (eyes) {
        f.viewport = observed.main ? observed.viewport : eyes->viewport;
        viewportCount = 1;
    }
    if (!reflection) {
        // Reject auxiliary/cubemap kNormal passes (e.g. CS/ENB dynamic cubemaps) before camera resolution and
        // CaptureNativeLighting so they never overwrite kMAIN, pollute camera logs, or trip WorldMap/NativeLighting fallbacks.
        const bool wrongTarget = !eyes && ((f.passRTV && f.passRTV != f.mainRTV) || (f.passDSV && f.passDSV != f.mainDSV));
        const bool tinyViewport = viewportCount > 0 && surface.IsSmallView(f.viewport, f.drsScaleX, f.drsScaleY);
        if (wrongTarget || tinyViewport) {
            if (runtime.settings.enabled) {
                static std::uint32_t skippedNonMain = 0;
                if (skippedNonMain++ < 4)
                    spdlog::info("[MainFilter] skipped non-main kNormal pass (frame {} wrongTarget={} tinyVp={} "
                                 "cubemapProj=false passRTV={} passDSV={} vp={}x{})",
                                 runtime.frameNumber, wrongTarget, tinyViewport, fmt::ptr(f.passRTV),
                                 fmt::ptr(f.passDSV), f.viewport.Width, f.viewport.Height);
            }
            return;
        }
    }
    auto& data = shadow->GetRuntimeData();
    f.viewNear = eyes ? eyes->viewNear : data.viewNear;
    f.viewFar = eyes ? eyes->viewFar : data.viewFar;
    auto* worldCam = RE::Main::WorldRootCamera();
    RE::NiCamera* activeCam = worldCam;
    if (worldMapPass) {
        RE::NiCamera* mapCam = nullptr;
        if (const auto* rd2 = mapView.menu ? mapView.menu->GetRuntimeData2() : nullptr)
            mapCam = FindNiCameraInTree(rd2->camera.cameraRoot.get());
        const RE::NiCamera* accCam = self ? self->camera : nullptr;
        if (accCam && (accCam == mapCam || accCam == worldCam || !mapCam))
            activeCam = const_cast<RE::NiCamera*>(accCam);
        else if (mapCam)
            activeCam = mapCam;
        if (!runtime.worldMapFirstCameraLogged) {
            runtime.worldMapFirstCameraLogged = true;
            spdlog::info("[WorldMap] camera selection: active={} acc={} mapCam={} worldCam={}",
                         fmt::ptr(activeCam), fmt::ptr(accCam), fmt::ptr(mapCam), fmt::ptr(worldCam));
        }
    }
    if (activeCam) {
        f.engineCameraPos = Vector(activeCam->world.translate);
        f.hasEngineCamera = true;
    }
    if (reflection) {
        const bool hasCubeMapRT =
            data.cubeMapRenderTarget < static_cast<std::uint32_t>(RE::RENDER_TARGET_CUBEMAP::kTOTAL);
        const auto prep = CapturePlane(f, self, hasCubeMapRT);
        if (prep == ReflectionPrepResult::SkipClean)
            return;
        if (prep == ReflectionPrepResult::RejectFailure) {
            UpdateReflectionFilterGate(false);
            return;
        }
        // Water reflections render with the mirrored camera bound for this pass.
        // Prefer post-Finish state, falling back to pre-Finish capture if corrupted/cleared.
        auto camera = data.cameraData.getEye(0);
        auto pos = Vector(data.posAdjust.getEye(0));
        auto prevPos = Vector(data.previousPosAdjust.getEye(0));
        if (!water::ValidateReflectionCamera(camera.viewProjMat, pos, prevPos)) {
            const auto prePos = Vector(preFinishShadow.posAdjust);
            const auto prePrev = Vector(preFinishShadow.prevPosAdjust);
            if (preFinishShadow.valid &&
                water::ValidateReflectionCamera(preFinishShadow.view.viewProjMat, prePos, prePrev)) {
                camera = preFinishShadow.view;
                pos = prePos;
                prevPos = prePrev;
            } else {
                if (!runtime.reflectionLoggedBadCamera.exchange(true, std::memory_order_relaxed))
                    spdlog::warn("[Reflection] frame {} invalid/singular reflection camera (preValid={}); skipping pass",
                                 runtime.frameNumber, preFinishShadow.valid);
                UpdateReflectionFilterGate(false);
                return;
            }
        }
        f.viewMat = camera.viewMat;
        f.projMat = camera.projMat;
        f.viewProjMat = camera.viewProjMat;
        f.viewProjUnjittered = camera.viewProjMatrixUnjittered;
        f.prevViewProjUnjittered = camera.previousViewProjMatrixUnjittered;
        f.posAdjust = pos;
        f.prevPosAdjust = prevPos;
    } else if (eyes) {
        if (!worldCam) return;
        if (const auto* problem = eyes->Problem(worldCam->world.translate)) {
            static std::uint64_t rejected{};
            if (rejected++ % 600 == 0)
                spdlog::warn("[VR] frame {} eye cameras: {}. Skipping pass ({} skipped).", runtime.frameNumber, problem, rejected);
            if (earlyPass) earlyPass->missed = LightingFallback::Reason::Pass;
            return;
        }
        UseEye(f, *eyes, 0);
    } else {
        if (!activeCam) {
            if (worldMapPass) FailWorldMap("no active map camera");
            return;
        }
        if (runtime.settings.enabled && !worldMapPass) {
            static bool forensicsLogged = false;
            if (!std::exchange(forensicsLogged, true))
                LogCameraForensics(state, activeCam, data, preFinishShadow);
        }
        const auto cam = ResolveMainCamera(state, data, activeCam, preFinishShadow);
        static const char* lastSource = nullptr;
        static std::uint64_t rejected = 0, resolved = 0;
        if (cam.error >= kMaxCameraError) {
            // Never draw distant geometry from a non-world camera.
            if (runtime.settings.enabled) {
                if (worldMapPass) {
                    spdlog::warn("[WorldMap] frame {} camera mismatch (best {} off by {:.1f} units, eye=({:.1f}, "
                                 "{:.1f}, {:.1f}) engine=({:.1f}, {:.1f}, {:.1f}))",
                                 runtime.frameNumber, cam.source, cam.error, cam.eye.x, cam.eye.y, cam.eye.z,
                                 f.engineCameraPos.x, f.engineCameraPos.y, f.engineCameraPos.z);
                    FailWorldMap("camera transform mismatch");
                } else if (rejected++ % 600 == 0) {
                    spdlog::warn("[Camera] frame {} no world-matching camera (best {} off by {:.1f} units, eye=({:.1f}, "
                                 "{:.1f}, {:.1f}) engine=({:.1f}, {:.1f}, {:.1f})). Skipping pass ({} skipped).",
                                 runtime.frameNumber, cam.source, cam.error, cam.eye.x, cam.eye.y, cam.eye.z,
                                 f.engineCameraPos.x, f.engineCameraPos.y, f.engineCameraPos.z, rejected);
                }
                lastSource = nullptr;
            }
            return;
        }
        if (runtime.settings.enabled) {
            if (cam.source != lastSource || resolved % 600 == 0) {
                const auto& fw = cam.viewMat;
                spdlog::info("[Camera] frame {} source={} jitter={} eye=({:.2f}, {:.2f}, {:.2f}) engine=({:.2f}, {:.2f}, "
                             "{:.2f}) |eye-engine|={:.3f} posAdjust=({:.1f}, {:.1f}, {:.1f}) forward=({:.3f}, {:.3f}, "
                             "{:.3f}) yaw={:.1f} proj _11={:.4f} _22={:.4f} _33={:.7f} _43={:.4f}",
                             runtime.frameNumber, cam.source, cam.jittered, cam.eye.x, cam.eye.y, cam.eye.z,
                             f.engineCameraPos.x, f.engineCameraPos.y, f.engineCameraPos.z, cam.error, cam.posAdjust.x,
                             cam.posAdjust.y, cam.posAdjust.z, fw._13, fw._23, fw._33,
                             std::atan2(fw._13, fw._23) * 57.29578f, cam.projMat._11, cam.projMat._22, cam.projMat._33,
                             cam.projMat._43);
                lastSource = cam.source;
            }
            ++resolved;
        }
        f.viewMat = cam.viewMat;
        f.projMat = cam.projMat;
        f.viewProjMat = cam.viewProj;
        f.viewProjUnjittered = cam.viewProjUnjittered;
        f.prevViewProjUnjittered = cam.prevViewProjUnjittered;
        f.posAdjust = cam.posAdjust;
        f.prevPosAdjust = cam.prevPosAdjust;
    }
    if (reflection) {
        water::ReflectionTargetDesc rtvDesc{}, dsvDesc{};
        if (!InspectReflectionTargets(f.passRTV, f.mainRTV, f.passDSV, rtvDesc, dsvDesc)) {
            if (!runtime.reflectionLoggedBadTargets.exchange(true, std::memory_order_relaxed))
                spdlog::warn("[Reflection] frame {} incompatible reflection targets (rtv={} isMain={} {}x{}x{} "
                             "dsv={} {}x{}x{} ro={}); skipping pass",
                             runtime.frameNumber, fmt::ptr(f.passRTV), f.passRTV == f.mainRTV, rtvDesc.width,
                             rtvDesc.height, rtvDesc.sampleCount, fmt::ptr(f.passDSV), dsvDesc.width, dsvDesc.height,
                             dsvDesc.sampleCount, dsvDesc.readOnlyDepth);
            UpdateReflectionFilterGate(false);
            return;
        }
        const auto resolvedVp = water::ResolveReflectionViewport(
            viewportCount, f.viewport, data.viewPort.width, data.viewPort.height, rtvDesc.width, rtvDesc.height);
        if (!resolvedVp.valid) {
            if (!runtime.reflectionLoggedBadTargets.exchange(true, std::memory_order_relaxed))
                spdlog::warn("[Reflection] frame {} unable to resolve reflection viewport (bound={} rt={}x{}); skipping",
                             runtime.frameNumber, viewportCount, rtvDesc.width, rtvDesc.height);
            UpdateReflectionFilterGate(false);
            return;
        }
        f.viewport = resolvedVp.viewport;
        f.viewportSynthesized = resolvedVp.synthesized;
        if (resolvedVp.synthesized &&
            !runtime.reflectionLoggedSynthViewport.exchange(true, std::memory_order_relaxed))
            spdlog::info("[Reflection] frame {} synthesized reflection viewport {}x{} (boundCount={})",
                         runtime.frameNumber, f.viewport.Width, f.viewport.Height, viewportCount);
    }
    if (!reflection) {
        const float screenAspect = f.screenHeight > 0 ? static_cast<float>(f.screenWidth) / f.screenHeight : 1.0f;
        const bool cubemapProj = !eyes && std::abs(f.projMat._11 - 1.0f) < 1e-3f && std::abs(f.projMat._22 - 1.0f) < 1e-3f &&
                                 std::abs(screenAspect - 1.0f) > 0.1f;
        if (cubemapProj) {
            if (runtime.settings.enabled) {
                static std::uint32_t skippedCubemap = 0;
                if (skippedCubemap++ < 4)
                    spdlog::info("[MainFilter] skipped non-main kNormal pass (frame {} wrongTarget=false tinyVp=false "
                                 "cubemapProj=true passRTV={} passDSV={} vp={}x{} proj11={:.3f} proj22={:.3f})",
                                 runtime.frameNumber, fmt::ptr(f.passRTV), fmt::ptr(f.passDSV), f.viewport.Width,
                                 f.viewport.Height, f.projMat._11, f.projMat._22);
            }
            return;
        }
        if (stage == MainStage::Surfaces) {
            if (!CaptureNativeLighting(nativeInputs, *renderer, *shadow, worldMapPass)) {
                if (worldMapPass) {
                    FailWorldMap("Community Shaders deferred G-buffer not active on map pass");
                } else {
                    static bool logged{};
                    if (!std::exchange(logged, true))
                        spdlog::warn("[NativeLighting] frame {} is not a recognised deferred pass", runtime.frameNumber);
                    if (earlyPass) earlyPass->missed = LightingFallback::Reason::Pass;
                }
                return;
            }
            f.nativeLighting = &nativeInputs;
            f.settings.enbLighting = false;
        }
        // Observed symmetrically in both passive (generated) and active (independent) modes:
        // Skyrim rendered a real main-target exterior WorldRootCamera pass this frame.
        if (!worldMapPass) runtime.exteriorWorldRendered = true;
    }
    if (activeCapture && !worldMapPass) {
        // Resolve the depth range from actual opaque bindings. Finish can leave
        // the narrower decal viewport bound or no viewport at all. Never let
        // the replay mask or its depth override escape into the main renderer.
        auto capture = f;
        if (observed.main && (!viewportCount || capture.viewport.Width < 1 || capture.viewport.Height < 1))
            capture.viewport = observed.viewport;
        capture.viewport.MinDepth = 0.f;
        capture.viewport.MaxDepth = 1.f;
        if (observed.Apply(capture, nullptr) ||
            ((viewportCount || observed.main) && capture.viewport.Width >= 1 && capture.viewport.Height >= 1)) {
            CaptureLighting(capture);
            if (auto* imageSpace = RE::ImageSpaceManager::GetSingleton())
                capture.ApplyImageSpaceSunlight(imageSpace->GetImageSpaceData().baseData.hdr.sunlightScale);
            census::Capture(capture);
        }
    }
    if (!runtime.settings.enabled)
        return;
    if (Transitioning()) return;
    if (!reflection && !worldMapPass && !runtime.photoMode.state.handoffMode && cellsDirty.exchange(false))
        UpdateCells(world);
    // UpdateCells can reallocate the leaving list. Borrow only the final span.
    if (!worldMapPass && !f.parentLod && !runtime.photoMode.state.handoffMode)
        f.grassLeaving = runtime.grassHandoff.Leaving();
    if (!worldMapPass) {
        if (!reflection && !runtime.handoffSuppressActive.load(std::memory_order_relaxed) &&
            runtime.whitelistFrameActive.load(std::memory_order_acquire) && !runtime.whitelistFormIds.empty()) {
            if (runtime.whitelistFilteredLiveVer != runtime.liveNativeVersion ||
                runtime.whitelistFilteredWlVer != runtime.whitelistVersion) {
                runtime.whitelistLiveNativeFormIds.clear();
                runtime.whitelistLiveNativeFormIds.reserve(runtime.liveNativeFormIds.size());
                auto wlIt = runtime.whitelistFormIds.begin();
                const auto wlEnd = runtime.whitelistFormIds.end();
                for (const std::uint32_t fid : runtime.liveNativeFormIds) {
                    while (wlIt != wlEnd && *wlIt < fid) ++wlIt;
                    if (wlIt == wlEnd || *wlIt != fid)
                        runtime.whitelistLiveNativeFormIds.push_back(fid);
                }
                runtime.whitelistOverlapsLiveNative =
                    runtime.whitelistLiveNativeFormIds.size() != runtime.liveNativeFormIds.size();
                runtime.whitelistFilteredLiveVer = runtime.liveNativeVersion;
                runtime.whitelistFilteredWlVer = runtime.whitelistVersion;
            }
            f.hiddenFormIds = runtime.whitelistOverlapsLiveNative
                                  ? std::span<const std::uint32_t>(runtime.whitelistLiveNativeFormIds)
                                  : std::span<const std::uint32_t>(runtime.liveNativeFormIds);
            f.activeCellWhitelistForms = std::span<const std::uint32_t>(runtime.whitelistFormIds);
            if (runtime.settings.activeCellNearShadows && !f.parentLod && stage != MainStage::Overlays) {
                ResolveNativeNearShadows(f, resolvedNearShadows);
                if (resolvedNearShadows.active)
                    f.nativeNearShadows = &resolvedNearShadows;
            }
        } else {
            f.hiddenFormIds = (reflection || !runtime.handoffSuppressActive.load(std::memory_order_relaxed))
                                  ? std::span<const std::uint32_t>(runtime.liveNativeFormIds)
                                  : std::span<const std::uint32_t>(runtime.handoffLiveNativeFormIds);
        }
        // This also runs in child worlds, which bypass UpdateLiveNativeRefs.
        // A detached or culled proxy immediately gives the cooked pieces back.
        const auto* backend = dynamic_cast<const NaniteRuntimeBackend*>(runtime.backend.get());
        if (const auto* spins = backend ? backend->Spins(f.worldspaceFormId) : nullptr) {
            f.hiddenFormIds = runtime.spinHandoff.Hidden(f.hiddenFormIds, spins->replacements,
                [](const SpinReplacement& pair) {
                    auto ref = PinReference(pair.live);
                    const auto* base = ref ? ref->GetBaseObject() : nullptr;
                    if (!base || !base->Is(pair.cityBuilding ? RE::FormType::Static : RE::FormType::MovableStatic) ||
                        !HasLiveVisible3D(*ref)) return false;
                    // Match UpdateLiveNativeRefs: wait for a static's first fade,
                    // but don't bring back its pieces on a later distance fade.
                    if (!pair.cityBuilding || std::ranges::binary_search(runtime.liveNativeFormIds, pair.live)) return true;
                    RE::NiPointer<RE::NiAVObject> model(ref->Get3D());
                    return model && !StillFadingIn(*model);
                });
        }
    }
    if (auto* player = RE::PlayerCharacter::GetSingleton())
        f.playerPos = Vector(player->GetPosition());
    CaptureLighting(f);
    if (!runtime.inInterior) {
        // Read the blended image space each frame, including transitions and
        // modifiers. Save the resulting radiance directly in the replay frame.
        if (auto* imageSpace = RE::ImageSpaceManager::GetSingleton()) {
            const float sunlight = imageSpace->GetImageSpaceData().baseData.hdr.sunlightScale;
            f.ApplyImageSpaceSunlight(sunlight);
            if (!reflection && f.frameNumber % 1200 == 0)
                spdlog::info("[Exterior] frame {} image-space sunlight scale={:.4f}", f.frameNumber, sunlight);
        }
    }
    // Native fog uses Skyrim's unmodified BSFogProperty, before our
    // optional ENB material and light adjustments.
    viewer::NativeFogInput::Constants imageFog{};
    bool nativeReverse = false;
    if (!reflection && f.communityShaders && f.ReversedSceneDepth() && f.depthSRV && f.mainDSV) {
        D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
        D3D11_DEPTH_STENCIL_VIEW_DESC depthDesc{};
        f.depthSRV->GetDesc(&srv);
        f.mainDSV->GetDesc(&depthDesc);
        nativeReverse = srv.Format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS &&
                        depthDesc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    }
    if (!reflection && f.settings.matchImageFog && f.settings.repairWaterHorizon &&
        f.projMat._34 == 1.f && f.projMat._33 > 1.f && f.projMat._33 < 1.01f &&
        f.projMat._43 < 0.f && f.projMat._43 > -1000.f &&
        f.fogPower > 0.f && f.fogPower <= 8.f && f.fogClamp > 0.f && f.fogClamp <= 1.f &&
        std::isfinite(f.fogNear) && std::isfinite(f.fogFar) && f.fogFar > f.fogNear + 1.f) {
        const auto valid = [](DirectX::XMFLOAT3 rgb) {
            return std::isfinite(rgb.x) && std::isfinite(rgb.y) && std::isfinite(rgb.z) &&
                   rgb.x >= 0.f && rgb.y >= 0.f && rgb.z >= 0.f;
        };
        if (valid(f.fogNearColor) && valid(f.fogFarColor)) {
            imageFog.nearColorDistance = {f.fogNearColor.x, f.fogNearColor.y, f.fogNearColor.z, f.fogNear};
            imageFog.farColorDistance = {f.fogFarColor.x, f.fogFarColor.y, f.fogFarColor.z, f.fogFar};
            imageFog.curve = {f.fogPower, f.fogClamp, f.projMat._33, -f.projMat._43};
        }
    }
    if (runtime.worldPass.Rejects(observed, f, swapped)) {
        static bool logged{};
        if (!std::exchange(logged, true))
            spdlog::info("[WorldTargets] frame {} skipped a second pass without the world's targets, worldDraws={} "
                         "viewport={}x{} count={} eye=({:.0f}, {:.0f}, {:.0f}) proj _11={:.4f} _22={:.4f}",
                         f.frameNumber, observed.main != nullptr, f.viewport.Width, f.viewport.Height, viewportCount,
                         f.posAdjust.x, f.posAdjust.y, f.posAdjust.z, f.projMat._11, f.projMat._22);
        return;
    }
    if (!reflection && stage == MainStage::Complete && !runtime.lighting.AllowsBuiltIn(runtime.privateFrame || UsesOwnPicture())) {
        // The game's own distance comes back with the next frame, because this one does not set mainPassReady.
        // Never let a World Map pass poison exterior LightingFallback.
        if (worldMapPass) FailWorldMap("Community Shaders deferred pass did not run on map frame");
        else runtime.lighting.Missed(f.frameNumber, missed);
        return;
    }
    static RE::Setting* shadowRange = FindNativeSetting("fShadowDistance:Display");
    if (shadowRange && !reflection) f.nativeShadowRange = shadowRange->GetFloat();
    std::optional<ExteriorLighting> exterior;
    if (!runtime.inInterior && f.settings.enbLighting) {
        exterior = runtime.enb.Adjust(f, !reflection);
        if (exterior && !reflection && f.settings.enbShading && f.depthSRV) {
            f.enbShadingActive = true;
            runtime.enb.Shade(f);
        }
        if (exterior && exterior->HasWindowLight())
            f.windowGlowScale = exterior->windowLightIntensity <= 0.f
                ? 0.f
                : std::clamp(std::sqrt(exterior->windowLightIntensity / 1.7f), 0.50f, 1.5f);
    }
    if (f.settings.virtualTerrain && !reflection && stage != MainStage::Overlays) {
        f.virtualTerrainGrid = terrain::Selected(f.frameNumber, self);
        f.virtualTerrainEnb = exterior.has_value();
        if (f.settings.benchmarkRun) f.terrainCheckMs = runtime.terrainCheckMs;
    }
    if (!reflection && (viewportCount == 0 || f.viewport.Width < 1 || f.viewport.Height < 1) && f.rtWidth &&
        f.rtHeight) {
        // Nothing bound after the main accumulator finished (seen live under ENB + Theo's Render Pipeline): the
        // scene was rendered into the top-left DRS-scaled region of kMAIN.
        f.viewport = surface.Scaled(f.drsScaleX, f.drsScaleY);
        f.viewportSynthesized = true;
    }
    const bool earlyMapComplete = worldMapPass && stage == MainStage::Complete && earlyPass && earlyPass->owner == self;
    if (!reflection) {
        // The renderer has already narrowed the depth range for its decals here. Compare
        // the size only, so the surfaces get the range its own world draws used.
        if (stage == MainStage::Surfaces || earlyMapComplete) f.viewport.MinDepth = 0.f, f.viewport.MaxDepth = 1.f;
        if (!surface.Contains(f.viewport)) return;
        const bool matched = observed.Apply(f, swapped);
        if (matched && stage != MainStage::Surfaces) runtime.worldPass.Confirm(f.frameNumber);
        if (stage == MainStage::Surfaces && !matched) {
            // A wrong range would sink distant surfaces into the ground.
            if (worldMapPass) {
                FailWorldMap("no confirmed world depth range on map pass");
            } else {
                if (earlyPass) earlyPass->missed = LightingFallback::Reason::DepthRange;
                static bool logged{};
                if (!std::exchange(logged, true))
                    spdlog::warn("[NativeLighting] frame {} has no confirmed world depth range", f.frameNumber);
            }
            return;
        }
        if (nativeReverse && !matched)
            f.normalRTV = nullptr;
        if (nativeReverse && matched && f.normalRTV && !observed.normal) {
            static bool logged{};
            if (!std::exchange(logged, true))
                spdlog::info("[WorldTargets] frame {} using CS forward normal and water mask from Finish entry", f.frameNumber);
        }
        if (f.frameNumber % 1200 == 0 || (f.settings.ribbonProbe != RibbonProbe::Off && runtime.ribbonTracePending))
            spdlog::info("[WorldTargets] frame={} matched={} maxDepth={:.10g} normal={}", f.frameNumber, matched,
                         f.worldMaxDepth, !matched || !f.normalRTV || (!nativeReverse && !observed.normal) ? "unknown" :
                         (f.normalRTV == swapped ? "swap" : "regular"));
    }
    D3D11StateGuard guard(runtime.pass);
    if (!guard) {
        if (reflection)
            UpdateReflectionFilterGate(false);
        return;
    }
    if (reflection) {
        runtime.backend->OnRenderWaterReflection(f);
        UpdateReflectionFilterGate(runtime.backend->LastReflectionSucceeded());
    } else {
        if (!worldMapPass && !runtime.grassBuffer.Bind(f)) {
            f.settings.nativeGrassLimit = 0.f;
            static bool warned{};
            if (!std::exchange(warned, true)) spdlog::warn("[NativeGrassLimit] Cannot create fade buffer, using strict exclusion");
        }
        if (runtime.privateFrame) {
            // Never arm copy diagnostics, ribbon probes, water repair or fog
            // history from an offscreen draw, even when feedback is now ready.
            runtime.privateMain = true;
            runtime.backend->OnRenderDistantWorld(f);
            return;
        }
        if (runtime.settings.syncMainCopies && runtime.backend->IsDatasetReady()) {
            static bool loggedSync = false;
            if (!loggedSync) {
                loggedSync = true;
                spdlog::info("[Sync] Masked kMAIN copy composite targets: colorCopyRTV={} depthCopyDSV={} postZCopyDSV={}",
                             f.mainCopyRTV != nullptr, f.mainCopyDSV != nullptr, f.postZCopyDSV != nullptr);
            }
        }
        const auto probe = runtime.settings.ribbonProbe;
        const bool probing = probe != RibbonProbe::Off && runtime.backend->IsDatasetReady();
        if (probing) {
            // Keep the depth test whenever copying colour. Disabling only the depth
            // attachment would let distant geometry overwrite foreground water.
            if (probe == RibbonProbe::DepthOnly || probe == RibbonProbe::PostZOnly)
                f.mainCopyRTV = nullptr;
            if (probe == RibbonProbe::PostZOnly)
                f.mainCopyDSV = nullptr;
            if (probe == RibbonProbe::MainOnly)
                f.postZCopyDSV = nullptr;
        }
        ImageFogHistory candidate{};
        if (!worldMapPass && (nativeReverse || imageFog.curve.x > 0) && runtime.backend->IsDatasetReady()) {
            auto* water = RE::TESWaterSystem::GetSingleton();
            const bool dry = water && !water->playerUnderwater && !water->partiallyUnderwater;
            candidate = ImageFogHistory::Candidate(f, dry, !runtime.inInterior, nativeReverse);
        }
        bool bothResolved = true;
        const auto traceMode = worldMapPass ? ImageTraceMode::Off : f.settings.ImageTrace();
        const bool observing = traceMode == ImageTraceMode::Reference;
        const bool deferred = !worldMapPass && !observing && candidate.Follows(verifiedFog);
        if (deferred) {
            // Preserve the raw BSFogProperty constants above, but shade the
            // surface only once. Both untouched native pixels and the guarded
            // repair get fog during the image-space pass.
            f.fogNear = f.fogFar = 0.f;
            // Full repair keeps nearby backdrops (<16,384 units) from exposing Cabbage ENB's
            // sky-blue ISSAOCompositeFog tint on overridden geometry and midground trees.
            f.blendNearFog = false;
        }
        // The game's own fog pass comes later and covers these surfaces too.
        if (eyes && stage == MainStage::Complete && stereoFogFrame != UINT64_MAX &&
            f.frameNumber >= stereoFogFrame && f.frameNumber - stereoFogFrame <= 1)
            f.fogNear = f.fogFar = 0.f;
        if (!worldMapPass && runtime.photoMode.state.active && !observing && stage != MainStage::Overlays) {
            f.fullGeometry = runtime.photoMode.state.full;
            if (runtime.photoMode.state.detailed && !f.fullGeometry)
                f.settings.errorThresholdPx = runtime.photoMode.state.AdaptiveErrorPx();
            f.finerNeedles = runtime.photoMode.state.finer;
            f.sourceTextures = runtime.photoMode.state.sources;
            if (stage == MainStage::Complete) f.recordSpot = runtime.photoMode.BeginCapture();
        }
        if (stage == MainStage::Overlays) {
            if (eyes) ForEachEye(f, *eyes, [&] { runtime.backend->OnRenderOverlays(f); });
            else runtime.backend->OnRenderOverlays(f);
        } else {
            if (!observing && !worldMapPass && world) UpdateObjectHandoff(world, f);
            Progress(Phase::Render);
            if (eyes) ForEachEye(f, *eyes, [&] {
                runtime.backend->OnRenderDistantWorld(f);
                bothResolved &= runtime.backend->NativeLightingResolved();
            });
            else runtime.backend->OnRenderDistantWorld(f);
            if (!runtime.summaryWritten && !observing && !worldMapPass && world && runtime.backend->IsDatasetReady() &&
                (stage != MainStage::Surfaces || runtime.backend->NativeLightingResolved()))
                ReportSession(*world);
        }
        if (stage == MainStage::Surfaces) {
            const bool drawn = runtime.backend->IsDatasetReady() && runtime.backend->NativeLightingResolved() && bothResolved;
            if (earlyPass) earlyPass->drawn = drawn;
            if (drawn) {
                runtime.lighting.Drawn(f.frameNumber);
                if (worldMapPass) {
                    runtime.worldMapRejects = 0;
                    runtime.worldMapLastRejectFrame = 0;
                }
            } else if (worldMapPass && runtime.backend->IsDatasetReady()) {
                FailWorldMap("NativeLighting did not resolve on map pass");
            } else if (!worldMapPass && runtime.backend->IsDatasetReady()) {
                runtime.lighting.NotResolved();
            }
            static bool logged{};
            if (drawn && !std::exchange(logged, true))
                spdlog::info("[NativeLighting] frame {} first pass lit by the installed renderer", f.frameNumber);
            return;
        }
        runtime.mainPassReady = !observing && runtime.backend->IsDatasetReady();
        if (worldMapPass && runtime.mainPassReady) {
            runtime.worldMapRejects = 0;
            runtime.worldMapLastRejectFrame = 0;
            if (earlyMapComplete) earlyPass->complete = true;
        }
        if (!worldMapPass && runtime.settings.virtualTerrain) terrain::End(self, runtime.mainPassReady);
        if (!worldMapPass && runtime.firstGridDraw && runtime.mainPassReady) {
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - runtime.gridStart);
            spdlog::info("[ParentLOD] drawn frame={} grid={:08X} dataset={:08X} excluded={} filter={} firstDrawMs={:.2f}",
                         f.frameNumber, runtime.gridWorldId, f.worldspaceFormId, runtime.cells.excludedCount,
                         drawFilter.load(), ms.count());
            runtime.firstGridDraw = false;
            runtime.gridStart = {};
        }
        const auto traceId = traceMode == ImageTraceMode::Off ? 0u : runtime.backend->ImageTraceId();
        if ((runtime.mainPassReady || (observing && traceId)) && f.settings.repairWaterHorizon &&
            f.mainRTV && f.mainDSV && f.depthSRV && f.postZCopyDSV && f.settings.syncMainCopies &&
            f.settings.UsesLitView()) {
            waterHorizon.frame = f.frameNumber;
            waterHorizon.imageFog = imageFog;
            waterHorizon.exteriorFog = {};
            waterHorizon.compositeNormals.Reset();
            if (deferred && !nativeReverse && exterior && exterior->HasImageFog() && f.normalRTV) {
                D3D11_RENDER_TARGET_VIEW_DESC desc{};
                f.normalRTV->GetDesc(&desc);
                auto adjusted = imageFog;
                if (desc.ViewDimension == D3D11_RTV_DIMENSION_TEXTURE2D && desc.Texture2D.MipSlice == 0 &&
                    desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM && exterior->PrepareImageFog(f, adjusted)) {
                    waterHorizon.exteriorFog = adjusted;
                    f.normalRTV->GetResource(waterHorizon.compositeNormals.GetAddressOf());
                }
            }
            waterHorizon.candidate = candidate;
            waterHorizon.deferred = deferred;
            waterHorizon.enbActive = runtime.enb.frame.active;
            waterHorizon.traceMode = traceMode;
            waterHorizon.traceId = traceId;
            waterHorizon.color = f.mainRTV;
            waterHorizon.depth = f.mainDSV;
            waterHorizon.viewport = f.viewport;
            f.postZCopyDSV->GetResource(waterHorizon.postZ.ReleaseAndGetAddressOf());
            waterHorizonArmed = true;
        }
        if (probing && !ribbonActive && (runtime.ribbonTracePending || probe == RibbonProbe::HideNamed)) {
            ribbonActive = true;
            ribbon.logging = std::exchange(runtime.ribbonTracePending, false);
            if (ribbon.logging) {
                ribbon.effects = ribbon.water = ribbon.hidden = 0;
                spdlog::info("[WaterHorizon] frame {} configured={} armed={} mainReady={} mainRTV={} mainDSV={} debug={}",
                             f.frameNumber, f.settings.repairWaterHorizon, waterHorizonArmed, runtime.mainPassReady,
                             fmt::ptr(f.mainRTV), fmt::ptr(f.mainDSV), f.settings.debugMode);
                if (probe == RibbonProbe::Trace && runtime.mainPassReady) {
                    try {
                        auto capture = std::make_unique<RibbonCapture>();
                        if (capture->Start(f))
                            ribbon.capture = std::move(capture);
                        else
                            spdlog::warn("[Ribbon] kMAIN capture unavailable, format={}", static_cast<UINT>(capture->colorFormat));
                    } catch (const std::exception& e) {
                        spdlog::warn("[Ribbon] kMAIN capture failed: {}", e.what());
                    }
                }
                spdlog::info("[Ribbon] frame={} mode={} sync={} mainColor={} mainDepth={} postZ={} hide='{}'",
                             f.frameNumber, static_cast<unsigned>(probe), f.settings.syncMainCopies,
                             fmt::ptr(f.mainCopyRTV), fmt::ptr(f.mainCopyDSV), fmt::ptr(f.postZCopyDSV),
                             f.settings.ribbonProbeGeometry);
            }
        }
    }
}

void ShadeNativeSun(const ShadowCamera& camera, bool ground = false);
// The game's coarse ground is only known to ignore the shadow mask without Community Shaders.
bool shadeCoarseGround{};
void BlendedDecals(Accumulator* self, std::uint32_t flags) {
    const bool probe = runtime.activeAtStart && census::sampling && self == dispatching;
    if (probe) activecell::Boundary(true);
    if (auto* pass = earlyPass; pass && pass->owner == self && !Transitioning() && shadeCoarseGround &&
        !runtime.worldMapActive && renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId())
        ShadeNativeSun(*pass->camera, true);
    // Before the original call: decals then also land on the new surfaces, and the
    // renderer lights and composites them together with its own.
    if (auto* pass = earlyPass; pass && pass->owner == self && !pass->drawn && !pass->complete &&
        renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId()) {
        pass->missed = LightingFallback::Reason::None;
        // This also draws the first frame of a new dataset, before anything has shown that it is ready. Only the
        // upload stays between frames.
        if (lateReady.load() && runtime.settings.enabled && !runtime.privateFrame &&
            (runtime.backend->IsDatasetReady() || !runtime.backend->HasPendingDataset())) {
            if (runtime.lighting.UsesHost() && !UsesOwnPicture()) {
                Dispatch(self, false, *pass->targets, *pass->camera, MainStage::Surfaces, LightingFallback::Reason::None, pass->eyes);
            } else if (!runtime.lighting.UsesHost() && runtime.worldMapActive) {
                // On ENB and Vanilla, draw the 3D World Map before blended decals/transparents
                // so Skyrim's semi-transparent 3D map clouds composite cleanly over Nanite geometry.
                Dispatch(self, false, *pass->targets, *pass->camera, MainStage::Complete);
            }
        }
    }
    origBlendedDecals.load()(self, flags);
    if (probe) activecell::Boundary(false);
}

// A call at a fixed offset inside a game function, on a runtime whose code was never checked, is hooked only
// while it still leads to the function the checked executables show. SE profiles are all checked.
bool TrustCallSite(std::uintptr_t site, std::uint64_t aeCalleeId, std::string_view name) {
    const auto& profile = runtime.startup.gameProfile;
    if (profile.CallSitesChecked()) return true;
    const auto callee = safe_hook::DirectCallTarget(site);
    const auto expected = REL::Module::IsAE() ? REL::ID{aeCalleeId}.address() : std::uintptr_t{};
    const bool ok = profiles::TrustCallSite(profile, callee, expected);
    if (!ok)
        spdlog::warn("[Runtime] {} on {} leads to {:X}, not ID {} at {:X}. Hook skipped. [{}]", name, profile.label,
                     callee, aeCalleeId, expected, safe_hook::FormatEntryBytesHex(site, 8));
    return ok;
}

// Community Shaders replaces these two calls of Main::RenderWorld, one right after the other.
std::uintptr_t DeferredCallSite() {
    return REL::RelocationID(99938, 106583).address() + REL::Relocate(0x319, 0x308, 0x321);
}
std::uintptr_t DeferredCallAnchor() {
    return REL::RelocationID(99938, 106583).address() + REL::Relocate(0x8E, 0x84, 0x8E);
}
viewer::DeferredCalls ReadDeferredCalls() {
    viewer::DeferredCalls calls{.renderer = ::GetModuleHandleW(L"CommunityShaders.dll"), .game = ::GetModuleHandleW(nullptr),
                                .self = ::GetModuleHandleW(L"SkyrimNanite.dll"), .site = safe_hook::CallOwner(DeferredCallSite()),
                                .anchor = safe_hook::CallOwner(DeferredCallAnchor())};
    calls.sitePlugin = calls.site && ::GetProcAddress(calls.site, "SKSEPlugin_Load");
    return calls;
}
// File names only. A path would carry the player's name into a public log.
std::string ModuleName(HMODULE module) {
    std::array<wchar_t, MAX_PATH> name{};
    if (!module || !::K32GetModuleBaseNameW(::GetCurrentProcess(), module, name.data(), static_cast<DWORD>(name.size() - 1))) return "none";
    return autocook::Utf8(name.data());
}
// The instructions of a call and of what it leads to, for a hook that nobody has seen yet.
std::string CallBytes(std::uintptr_t site) {
    const auto target = safe_hook::DirectCallTarget(site);
    return std::format("{} -> {}", safe_hook::FormatEntryBytesHex(site, 8), target ? safe_hook::FormatEntryBytesHex(target) : "no call");
}

void InstallNativeLightingHook() {
    const auto renderer = ::GetModuleHandleW(L"CommunityShaders.dll");
    const bool wantMapEarly = !REL::Module::IsVR() && (runtime.settings.worldMap || !runtime.startup.environment.flatWorldMap);
    if (!renderer && !runtime.settings.nativeLighting && !runtime.settings.groundShadows && !wantMapEarly) return;
    const auto site = DeferredCallSite();
    // Dynamic Terrain Deformation can wrap CS at DataLoaded. A restored game call,
    // unknown trampoline or dormant CS beside ENB is not evidence of a deferred pass.
    const auto calls = ReadDeferredCalls();
    const bool ownsCall = runtime.deferredPass.OwnsCall(calls);
    // Read before our own hook changes them.
    const auto siteBytes = CallBytes(site), anchorBytes = CallBytes(DeferredCallAnchor());
    if (ownsCall && calls.site != renderer)
        spdlog::info("[NativeLighting] {} is in front of the deferred pass of Community Shaders and stays in the chain",
                     ModuleName(calls.site));
    // InstallSafeCall5 captures the current target, including any intervening plugin.
    // With Community Shaders the call's owner proves the site. Without it (or when CS is dormant beside ENB)
    // the call is the game's own, and on a runtime nobody checked it must still lead to the blended-decals function.
    const bool dormantWithEnb = renderer && !ownsCall && runtime.startup.environment.enb;
    const bool wanted = (renderer && !dormantWithEnb)
                            ? (runtime.settings.nativeLighting && ownsCall)
                            : ((runtime.settings.groundShadows || wantMapEarly) &&
                               TrustCallSite(site, profiles::kAeDeferredCalleeId, "Main::RenderWorld deferred call"));
    const bool ok = wanted && safe_hook::InstallSafeCall5(site, &BlendedDecals, origBlendedDecals);
    shadeCoarseGround = ok && !renderer && runtime.settings.groundShadows;
    runtime.lighting.SetHost({renderer != nullptr, runtime.startup.environment.enb, ownsCall, ok && (!renderer || ownsCall)});
    spdlog::info("[NativeLighting] deferred pass hook installed={} rendererFound={} ownsCall={} runtime={} siteOwner={} anchorOwner={} "
                 "site=[{}] anchor=[{}]", ok, renderer != nullptr, ownsCall, REL::Module::get().version().string("."),
                 ModuleName(calls.site), ModuleName(calls.anchor), siteBytes, anchorBytes);
    // It also steps back for ENB, which is as it should be.
    if (viewer::DeferredPassOwnership::Dormant(calls))
        spdlog::log(runtime.startup.environment.enb ? spdlog::level::info : spdlog::level::warn,
                    "[NativeLighting] Community Shaders did not install its deferred hooks; check CommunityShaders.log "
                    "(a missing EngineFixes.dll or an incompatible mod turns all of them off)");
}

// The mask only once the world draw starts. ENB rewrites all of it when the game moves on to its next
// target. The ground when the opaque part is done, before water and our own surfaces.
void ShadeNativeSun(const ShadowCamera& camera, bool ground) {
    if (runtime.child && runtime.childMaskChanged) return; // previous frame's map still includes newly loaded cells
    static std::array<std::uint64_t, 2> lastFrames{UINT64_MAX, UINT64_MAX};
    auto& lastFrame = lastFrames[ground];
    if (!runtime.enb.frame.active || !runtime.settings.groundShadows || shadowMaskFrame != runtime.frameNumber ||
        !camera.valid || lastFrame == runtime.frameNumber || parentLoadPending.load() ||
        runtime.privateFrame || runtime.photoMode.state.full || runtime.photoMode.state.sources || !runtime.backend->IsDatasetReady())
        return;
    if (auto* mgr = Manager::GetActiveManager(); mgr && mgr->mapMode) return;
    if (auto* ui = RE::UI::GetSingleton(); ui && ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME)) return;
    const auto* worldCam = RE::Main::WorldRootCamera();
    if (!worldCam) return;
    const auto eye = Vector(camera.posAdjust), engine = Vector(worldCam->world.translate);
    if (std::abs(eye.x - engine.x) + std::abs(eye.y - engine.y) + std::abs(eye.z - engine.z) > 64.f) return;
    auto* renderer = Renderer::GetSingleton();
    auto* state = RE::BSGraphics::State::GetSingleton();
    static RE::Setting* range = FindNativeSetting("fShadowDistance:Display");
    if (!renderer || !state || !range) return;
    viewer::NativeSunView view;
    const auto& mask = renderer->GetRuntimeData().renderTargets[ground ? RE::RENDER_TARGETS::kMAIN : RE::RENDER_TARGETS::kSHADOW_MASK];
    const auto& depth = renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGETS_DEPTHSTENCIL::kMAIN];
    if (reinterpret_cast<ID3D11DeviceContext*>(renderer->GetRuntimeData().context) != runtime.context.Get()) return;
    view.target = reinterpret_cast<ID3D11RenderTargetView*>(mask.RTV);
    view.depth = reinterpret_cast<ID3D11ShaderResourceView*>(depth.depthSRV);
    const auto surface = GameSurface::Inspect(view.target, mask.texture);
    if (!surface.Matches(GameSurface::Inspect(view.depth, depth.texture))) return;
    view.viewport = {0.f, 0.f, surface.width * state->GetRuntimeData().dynamicResolutionWidthRatio,
                     surface.height * state->GetRuntimeData().dynamicResolutionHeightRatio, 0.f, 1.f};
    if (!surface.Contains(view.viewport)) return;
    view.viewProj = camera.view.viewProjMat;
    view.eye = eye;
    view.nativeRange = range->GetFloat();
    if (ground) {
        const auto* world = Exterior();
        const auto* tes = RE::TES::GetSingleton();
        const auto* grid = tes ? tes->gridCells : nullptr;
        if (!world || !grid || !grid->cells) return;
        view.ground = true;
        for (int i = 0; i < 2; ++i) view.loadedOrigin[i] = static_cast<int>(std::floor((i ? eye.y : eye.x) / 4096.f)) - 4;
        for (unsigned i = 0; i < grid->length * grid->length; ++i) {
            auto* cell = grid->cells[i];
            if (!cell) continue;
            // This pass precedes UpdateCells. Take the same locked snapshot
            // here, independent of photo overrides and the grass handoff.
            auto& data = cell->GetRuntimeData();
            const LockScope breadcrumb("cell");
            RE::BSSpinLockGuard lock(data.spinLock);
            if (!cell->IsAttached() || data.worldSpace != world || !data.loadedData) continue;
            if (const auto* at = cell->GetCoordinates())
                view.MarkAttachedCell(at->cellX, at->cellY, data.loadedData->refsFullyLoaded);
        }
    }
    lastFrame = runtime.frameNumber;
    bool drawn = false;
    if (D3D11DrawGuard guard(runtime.context.Get()); guard) drawn = runtime.backend->OnShadeNativeSun(view);
    static std::array<bool, 2> logged{};
    if (drawn && !std::exchange(logged[ground], true))
        spdlog::info("[Shadow] frame {} distant shadows reach the game's {}, {:.0f}x{:.0f}, native range {:.0f}", runtime.frameNumber,
                     ground ? "coarse ground" : "mask", view.viewport.Width, view.viewport.Height, view.nativeRange);
}

// The game keeps two centres and never gets past the older one: the ground ahead stays coarse for a
// whole cell too long and then switches at once. Give it the same moving point for both, unless an
// external controller (such as CS / Bottled Shaders' LODBlendRingFix) is already moving it smoothly.
void FadeGround(bool active) {
    static GroundFadeSession session;
    static bool loggedYield{};
    if (!active && !session.NeedsInactiveStep()) return;
    auto& s = RE::BSShaderManager::State::GetSingleton();
    GroundFadeSession::State state{
        {s.oldGridArrayCenter.x, s.oldGridArrayCenter.y},
        {s.gridArrayCenter.x, s.gridArrayCenter.y},
        s.gridArrayLerpStart,
    };
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto outcome = session.Step(state, active, now, runtime.settings.groundFadeSeconds, runtime.lighting.CommunityShaders());
    if (outcome == GroundFadeSession::Outcome::Fading || outcome == GroundFadeSession::Outcome::Restored) {
        s.oldGridArrayCenter = {state.oldCenter.x, state.oldCenter.y};
        s.gridArrayCenter = {state.center.x, state.center.y};
    } else if (outcome == GroundFadeSession::Outcome::Yielded && !std::exchange(loggedYield, true)) {
        spdlog::info("[GroundFade] external grid-center controller detected ({:.1f}, {:.1f}); yielding",
                     state.center.x, state.center.y);
    }
}

using ShadowMasksFn = void (*)(bool);
std::atomic<ShadowMasksFn> origShadowMasks{};
// The game fills its mask between the depth prepass and the world draw. Both finish the same
// accumulator, so this tells them apart.
void ShadowMasks(bool a_arg) {
    origShadowMasks.load()(a_arg);
    if (renderThread.load(std::memory_order_relaxed) != ::GetCurrentThreadId() ||
        !runtime.haveDevice || !runtime.context || runtime.stopped)
        return;
    const auto* mgr = Manager::GetActiveManager();
    const bool active = runtime.settings.enabled && !runtime.inInterior && !runtime.worldMapActive &&
                        (!mgr || !mgr->mapMode) && runtime.worldId.value_or(0) != 0 && !Transitioning();
    if (active && runtime.enb.frame.active && runtime.settings.groundShadows) shadowMaskFrame = runtime.frameNumber;
    FadeGround(active);
}
void InstallShadowMaskHook() {
    bool chained{};
    const bool ok = safe_hook::InstallSafeEntryDetour(REL::RelocationID(100422, 107140).address(), &ShadowMasks, origShadowMasks, chained);
    spdlog::info("[Shadow] mask hook installed={} chained={}", ok, chained);
}

void Finish(Accumulator* self, std::uint32_t flags) {
    // Workers may submit native passes. Do not let them inspect mutable frame
    // state, capture targets, enter an owner's early pass, or touch its context.
    if (renderThread.load(std::memory_order_relaxed) != GetCurrentThreadId() || Transitioning() || runtime.stopped) {
        auto* previous = std::exchange(dispatching, self);
        origFinish.load()(self, flags);
        dispatching = previous;
        return;
    }
    const auto mode = self->GetRuntimeData().renderMode;
    const bool shadowModeMatch =
        tlsShadow && tlsShadow->light &&
        ((tlsShadow->kind == ShadowLightKind::Directional && runtime.settings.enableShadowCascadeBatching &&
          (mode == Mode::kShadowMapPlain || mode == Mode::kShadowMapClamped)) ||
         (tlsShadow->kind == ShadowLightKind::Frustum && runtime.settings.enablePointSpotShadowBatching &&
          mode == Mode::kShadowMapPlain) ||
         (tlsShadow->kind == ShadowLightKind::Parabolic && runtime.settings.enablePointSpotShadowBatching &&
          mode == Mode::kShadowMapPb));
    if (shadowModeMatch && runtime.settings.enabled && !resetPending.load() &&
        !shadowImmediateDirty.load(std::memory_order_acquire) && !runtime.shadowDebounce.IsImmediatePending() &&
        runtime.backend->IsShadowBatcherReady()) {
        static thread_local std::vector<std::uint32_t> scratchIndices;
        std::vector<std::uint32_t> nestedIndices;
        auto& activeIndices = currentCascade ? nestedIndices : scratchIndices;
        activeIndices.clear();
        CascadeDraw cascade;
        cascade.owner = self;
        cascade.kind = tlsShadow->kind;
        cascade.suppressedIndices = &activeIndices;
        cascade.ordinal = tlsShadow->auxPassCount++;
        cascade.snapshot.clampedPancake = mode == Mode::kShadowMapClamped;
        cascade.snapshot.isParabolic = mode == Mode::kShadowMapPb;
        cascade.snapshot.frameNumber = runtime.frameNumber;
        cascade.snapshot.settings = runtime.FrameSettings();
        auto* previous = std::exchange(dispatching, self);
        auto* outer = std::exchange(currentCascade, &cascade);
        origFinish.load()(self, flags);
        currentCascade = outer;
        dispatching = previous;
        if (cascade.valid && cascade.snapshot.suppressedDrawsThisCascade > 0 && runtime.backend->IsShadowBatcherReady()) {
            if (!activeIndices.empty()) {
                std::sort(activeIndices.begin(), activeIndices.end());
                activeIndices.erase(std::unique(activeIndices.begin(), activeIndices.end()), activeIndices.end());
                cascade.snapshot.suppressedInstanceIndices = {activeIndices.data(), activeIndices.size()};
            }
            // Defer non-ENB directional cascades targeting independent storage inside the matched
            // ShadowmapDescriptor::renderTarget texture (typically kSHADOWMAPS_ESRAM = 2: either disjoint
            // proper sub-quadrants of a 2D atlas OR distinct single-slice Texture2DArray views). ENB and
            // non-matching / single-slice full-DSV targets draw immediately on Finish until verified live.
            std::array<shadow::MultiViewDeferredSlot, 4> deferredSlots{};
            const std::size_t existingCount =
                tlsShadow ? std::min<std::size_t>(tlsShadow->deferredCascades.size(), deferredSlots.size()) : 0u;
            for (std::size_t i = 0; i < existingCount; ++i) {
                const auto& prev = tlsShadow->deferredCascades[i];
                deferredSlots[i] = {
                    prev.dsvResource,
                    prev.dsvFirstSlice,
                    {static_cast<std::int32_t>(prev.snapshot.scissorRect.left),
                     static_cast<std::int32_t>(prev.snapshot.scissorRect.top),
                     static_cast<std::int32_t>(prev.snapshot.scissorRect.right),
                     static_cast<std::int32_t>(prev.snapshot.scissorRect.bottom)},
                };
            }
            const shadow::MultiViewDeferCheck deferCheck{
                cascade.kind == ShadowLightKind::Directional,
                runtime.settings.multiViewCull,
                currentCascade != nullptr,
                runtime.startup.environment.enb,
                cascade.matchesTarget,
                cascade.isProperTargetSubRect,
                cascade.isSingleArraySliceTarget,
                cascade.dsvResource,
                cascade.dsvFirstSlice,
                {static_cast<std::int32_t>(cascade.snapshot.scissorRect.left),
                 static_cast<std::int32_t>(cascade.snapshot.scissorRect.top),
                 static_cast<std::int32_t>(cascade.snapshot.scissorRect.right),
                 static_cast<std::int32_t>(cascade.snapshot.scissorRect.bottom)},
            };
            const bool canDefer =
                tlsShadow && shadow::CanDeferMultiViewCascade(
                                 deferCheck, std::span<const shadow::MultiViewDeferredSlot>{deferredSlots.data(),
                                                                                            existingCount});
            if (canDefer) {
                DeferredShadowCascade def;
                def.snapshot = cascade.snapshot;
                def.dsv = std::move(cascade.dsv);
                def.rs = std::move(cascade.rs);
                def.dss = std::move(cascade.dss);
                def.dsvResource = cascade.dsvResource;
                def.dsvFirstSlice = cascade.dsvFirstSlice;
                def.suppressedIndices.assign(activeIndices.begin(), activeIndices.end());
                tlsShadow->deferredCascades.push_back(std::move(def));
            } else {
                if (tlsShadow && !tlsShadow->deferredCascades.empty())
                    FlushDeferredShadowCascades(*tlsShadow);
                D3D11StateGuard guard(runtime.pass);
                if (guard)
                    runtime.backend->OnRenderShadowCascade(cascade.snapshot);
            }
        }
        return;
    }
    const bool firstPerson = Flags(*self).firstPerson;
    const bool isMainWorld = mode == Mode::kNormal && !firstPerson && !DrawsReflectionSide();
    const bool isReflection = mode == Mode::kWaterReflectionPass;
    const bool stereo = REL::Module::IsVR();
    ShadowCamera preFinishShadow{};
    std::optional<ShadowEyes> eyes;
    bool worldTargets{};
    WorldObservation observation{};
    bool isAuxNormal = false;
    if (isMainWorld || (isReflection && !stereo)) {
        if (auto* shadow = RE::BSGraphics::RendererShadowState::GetSingleton()) {
            if (stereo) {
                preFinishShadow = eyes.emplace(ShadowEyes::Read(*shadow)).eye[0];
                worldTargets = TargetSlots(*shadow)[0] == RE::RENDER_TARGETS::kMAIN;
                isAuxNormal = isMainWorld && !worldTargets;
            } else {
                auto& d = shadow->GetRuntimeData();
                preFinishShadow = {d.cameraData.getEye(0), d.posAdjust.getEye(0), d.previousPosAdjust.getEye(0), true};
                isAuxNormal = isMainWorld && d.renderTargets[0] != RE::RENDER_TARGETS::kMAIN;
            }
            if (isMainWorld && renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId() &&
                (runtime.settings.enabled || (runtime.activeAtStart && census::CaptureRequested())) &&
                runtime.haveDevice && runtime.context && !runtime.stopped &&
                !runtime.inInterior && runtime.worldId.value_or(0) && !resetPending.load()) {
                observation.renderer = Renderer::GetSingleton();
                observation.shadow = shadow;
                // At entry Skyrim has selected the current normals for this
                // world draw. CS temporarily replaces slot 2 with its G-buffer
                // and the water pass unbinds the normals before Finish returns.
                using RT = RE::RENDER_TARGETS;
                const auto& slots = TargetSlots(*shadow);
                if (observation.renderer && slots[0] == RT::kMAIN &&
                    (slots[1] == RT::kMOTION_VECTOR || slots[1] == RT::kNONE) &&
                    (slots[2] == RT::kNORMAL_TAAMASK_SSRMASK || slots[2] == RT::kNORMAL_TAAMASK_SSRMASK_SWAP))
                    observation.forwardNormal = reinterpret_cast<ID3D11RenderTargetView*>(
                        observation.renderer->GetRuntimeData().renderTargets[slots[2]].RTV);
                if (runtime.settings.enabled && !runtime.worldMapActive && observation.renderer && slots[0] == RT::kMAIN && !stereo)
                    ShadeNativeSun(preFinishShadow);
            }
        }
    }
    EarlyPass early{self, &observation.targets, &preFinishShadow, eyes ? &*eyes : nullptr};
    const bool canDrawEarly = runtime.settings.enabled && isMainWorld && observation.renderer && origBlendedDecals.load();
    auto* outerEarly = canDrawEarly ? std::exchange(earlyPass, &early) : nullptr;
    auto* previous = std::exchange(dispatching, self);
    auto* outer = std::exchange(currentCascade, nullptr);
    auto* outerObservation = std::exchange(observingWorld, observation.renderer ? &observation : nullptr);
    const bool outerAuxWorld = std::exchange(tlsAuxWorldPass, isAuxNormal);
    {
        const early_suppress::OnVisibleRouter::AuxWorldPassScope auxRouterScope(on_visible::Router(), isAuxNormal);
        const bool onRender = renderThread.load(std::memory_order_relaxed) == ::GetCurrentThreadId();
        const auto part = isMainWorld    ? FrameHitch::Part::World
                        : isReflection   ? FrameHitch::Part::ReflectionFinish
                                         : FrameHitch::Part::OtherFinish;
        const HitchScope finishScope(part, onRender);
        origFinish.load()(self, flags);
    }
    tlsAuxWorldPass = outerAuxWorld;
    observingWorld = outerObservation;
    currentCascade = outer;
    dispatching = previous;
    if (canDrawEarly) earlyPass = outerEarly;
    if (stereo) {
        if (lateReady.load()) {
            const auto stage = vr::LateStage(runtime.lighting, canDrawEarly, worldTargets && isMainWorld,
                                             runtime.settings.enableDistantFx, [&] {
                FinishEyes(early, observation.targets);
                return early.drawn;
            });
            if (stage == vr::Stage::Overlays)
                Dispatch(self, false, observation.targets, preFinishShadow, MainStage::Overlays, early.missed, &*eyes);
            else if (stage == vr::Stage::Complete)
                Dispatch(self, false, observation.targets, preFinishShadow, MainStage::Complete, LightingFallback::Reason::None, &*eyes);
        }
        if (lateReady.load() && worldTargets && runtime.context && !runtime.stopped)
            WatchConfig();
        return;
    }
    if (lateReady.load() && (isMainWorld || isReflection) && !early.complete)
        Dispatch(self, isReflection, observation.targets, preFinishShadow,
                 early.drawn ? MainStage::Overlays : MainStage::Complete, early.missed);
}
using ObjectBlockFn = void (*)(RE::BGSDistantObjectBlock*);
using QueuedObjectFinishFn = void (*)(void*);
using TerrainNodeVoidFn = void (*)(RE::BGSTerrainNode*);
using TerrainNodeDetachFn = void (*)(RE::BGSTerrainNode*, std::uint8_t);
using TerrainNodeShowFn = void (*)(RE::BGSTerrainNode*, bool);
using ObjectLayerReleaseFn = void (*)(void*);
using SeObjectLayerReleaseFn = void (*)(void*, void*);
std::atomic<ObjectBlockFn> origObjectBlockAttach{};
std::atomic<ObjectBlockFn> origObjectBlockPrepare{};
std::atomic<ObjectBlockFn> origObjectBlockDetach{};
std::atomic<QueuedObjectFinishFn> origQueuedObjectFinish{};
std::atomic<TerrainNodeVoidFn> origTerrainNodeUpdateSubsegments{};
std::atomic<TerrainNodeDetachFn> origTerrainNodeDetachAll{};
std::atomic<TerrainNodeVoidFn> origTerrainNodeEnterMapMode{};
std::atomic<TerrainNodeVoidFn> origTerrainNodeExitMapMode{};
std::atomic<TerrainNodeShowFn> origTerrainNodeSetVisible{};
std::atomic<ObjectLayerReleaseFn> objectLayerReleaseFn{};
std::atomic<SeObjectLayerReleaseFn> seObjectLayerReleaseFn{};
std::atomic<std::uintptr_t> seObjectLayerManagerSlot{};
std::atomic<std::uint64_t> guardedNullObjectBlockAttaches{};
std::atomic<std::uint64_t> guardedNullObjectBlockPrepares{};
std::atomic<std::uint64_t> guardedNullObjectBlockDetaches{};
std::atomic<std::uint64_t> guardedNullObjectBlockFinishes{};
std::atomic<std::uint64_t> guardedNullObjectBlockSubsegments{};
std::atomic<std::uint64_t> guardedNullObjectBlockTerrainOps{};

struct QueuedObjectInitialLoadLayout {
    std::uintptr_t vtable;                                              // 00
    RE::BGSTerrainNode* terrainNode;                                    // 08
    std::uintptr_t unk10;                                               // 10
    RE::BGSTerrainNode::Layer<RE::BGSDistantObjectBlock>* objectLayer;  // 18
};
static_assert(offsetof(QueuedObjectInitialLoadLayout, terrainNode) == 0x08);
static_assert(offsetof(QueuedObjectInitialLoadLayout, objectLayer) == 0x18);

bool IsLoadedNullObjectLayer(const RE::BGSTerrainNode::Layer<RE::BGSObjectBlock>* raw) noexcept {
    if (!raw)
        return false;
    const auto* layer = reinterpret_cast<const RE::BGSTerrainNode::Layer<RE::BGSDistantObjectBlock>*>(raw);
    const auto status = layer->flags & 0x70000000u;
    if (status != 0x30000000u && status != 0x40000000u)
        return false;
    return !layer->block || !layer->block->node;
}

void TrackObjectLodBlock(const RE::BGSDistantObjectBlock* block) {
    if (!block || !block->node)
        return;
    const auto addr = reinterpret_cast<std::uintptr_t>(block->node.get());
    const auto* terrainNode = block->terrainNode;
    if (!terrainNode) {
        runtime.nativeLodTiles.OnBlockDetached(addr);
        return;
    }
    const auto* mgr = terrainNode->manager;
    const auto* ws = mgr ? mgr->worldSpace : nullptr;
    const std::uint32_t worldId = ws ? ws->GetFormID() : 0u;
    const auto fp = NativeLodTileFootprint::FromTerrainNode(
        terrainNode->GetLODLevel(), terrainNode->baseCellX, terrainNode->baseCellY);
    if (const auto newlyPreserved = runtime.nativeLodTiles.OnBlockAttached(addr, worldId, fp)) {
        spdlog::info("[ObjectLOD] Preserving empty-footprint native object LOD tile world={:08X} "
                     "level={} baseCell=({},{}) footprint=[{},{})x[{},{})",
                     worldId, newlyPreserved->level, newlyPreserved->cellX, newlyPreserved->cellY,
                     newlyPreserved->cellX, newlyPreserved->cellX + static_cast<int>(newlyPreserved->level),
                     newlyPreserved->cellY, newlyPreserved->cellY + static_cast<int>(newlyPreserved->level));
    }
}

void UntrackObjectLodBlock(const RE::NiNode* node) {
    if (!node)
        return;
    runtime.nativeLodTiles.OnBlockDetached(reinterpret_cast<std::uintptr_t>(node));
}

void GuardedObjectBlockAttach(RE::BGSDistantObjectBlock* self) {
    if (!self || !self->node) {
        if (runtime.settings.guardNullObjectLodBlocks) {
            const auto n = guardedNullObjectBlockAttaches.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 8 || (n & (n - 1)) == 0) {
                spdlog::warn("[ObjectLOD] Prevented crash: BGSDistantObjectBlock::Attach({}) (count={}).",
                             self ? "null node" : "nullptr", n);
            }
            return;
        }
    } else {
        TrackObjectLodBlock(self);
    }
    if (const auto orig = origObjectBlockAttach.load(std::memory_order_acquire))
        orig(self);
}

void GuardedObjectBlockPrepare(RE::BGSDistantObjectBlock* self) {
    if (!self) {
        const auto n = guardedNullObjectBlockPrepares.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Prevented crash: BGSDistantObjectBlock::Prepare(nullptr) (count={}).", n);
        }
        return;
    }
    if (const auto orig = origObjectBlockPrepare.load(std::memory_order_acquire))
        orig(self);
    if (self->node)
        TrackObjectLodBlock(self);
}

void GuardedObjectBlockDetach(RE::BGSDistantObjectBlock* self) {
    if (!self) {
        if (runtime.settings.guardNullObjectLodBlocks) {
            const auto n = guardedNullObjectBlockDetaches.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 8 || (n & (n - 1)) == 0) {
                spdlog::warn("[ObjectLOD] Prevented crash: BGSDistantObjectBlock::Detach(nullptr) (count={}).", n);
            }
            return;
        }
    }
    const RE::NiNode* detachedNode = self ? self->node.get() : nullptr;
    UntrackObjectLodBlock(detachedNode);
    if (const auto orig = origObjectBlockDetach.load(std::memory_order_acquire))
        orig(self);
}

void GuardedQueuedObjectFinish(void* taskPtr) {
    auto* task = static_cast<QueuedObjectInitialLoadLayout*>(taskPtr);
    if (!guards::CanFinishQueuedObject(task)) {
        const auto n = guardedNullObjectBlockFinishes.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Prevented crash: BGSQueuedObjectInitialLoad::Finish with null {} (count={}).",
                         !task ? "task" : !task->terrainNode ? "terrainNode" : "objectLayer", n);
        }
        return;
    }
    auto* node = task->terrainNode;
    if (const auto orig = origQueuedObjectFinish.load(std::memory_order_acquire))
        orig(taskPtr);
    const auto* objLayer =
        reinterpret_cast<const RE::BGSTerrainNode::Layer<RE::BGSDistantObjectBlock>*>(node->objects);
    const auto* block = objLayer ? objLayer->block : nullptr;
    if (!block || !block->node) {
        // Clear bit 7 (kObjectsAttached = 0x80) while preserving non-null node->objects so
        // BGSTerrainNode::UpdateObjects neither re-queues the failed .bto nor dereferences block->node.
        const auto cleared = node->nodeState.underlying() & ~0x80u;
        node->nodeState = static_cast<RE::BGSTerrainNode::Flag>(cleared);
        const auto n = guardedNullObjectBlockFinishes.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Cleared attached bit on empty/null object LOD block "
                         "(count={}, level={}, baseCell=({}, {}), hasLayer={}, hasBlock={}).",
                         n, node->GetLODLevel(), node->baseCellX, node->baseCellY, objLayer != nullptr,
                         block != nullptr);
        }
    } else {
        TrackObjectLodBlock(block);
    }
}

void GuardedTerrainNodeUpdateSubsegments(RE::BGSTerrainNode* node) {
    if (!node || IsLoadedNullObjectLayer(node->objects)) {
        const auto n = guardedNullObjectBlockSubsegments.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Prevented crash: BGSTerrainNode::UpdateActiveGridObjectSubsegments "
                         "(count={}, level={}, baseCell=({}, {})).",
                         n, node ? node->GetLODLevel() : 0u, node ? node->baseCellX : 0, node ? node->baseCellY : 0);
        }
        return;
    }
    if (const auto orig = origTerrainNodeUpdateSubsegments.load(std::memory_order_acquire))
        orig(node);
}

void GuardedTerrainNodeDetachAll(RE::BGSTerrainNode* node, std::uint8_t flags) {
    const auto orig = origTerrainNodeDetachAll.load(std::memory_order_acquire);
    if (!orig)
        return;
    RE::BGSTerrainNode::Layer<RE::BGSObjectBlock>* deadMapObjects = nullptr;
    if (node && (flags & 0x10u) != 0u && IsLoadedNullObjectLayer(node->mapObjects)) {
        deadMapObjects = std::exchange(node->mapObjects, nullptr);
        const auto n = guardedNullObjectBlockTerrainOps.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Prevented crash: BGSTerrainNode::DetachAll null mapObjects block "
                         "(count={}, level={}, baseCell=({}, {})).",
                         n, node->GetLODLevel(), node->baseCellX, node->baseCellY);
        }
    }
    orig(node, flags);
    if (deadMapObjects) {
        if (const auto release = objectLayerReleaseFn.load(std::memory_order_acquire)) {
            release(deadMapObjects);
        } else if (const auto seRelease = seObjectLayerReleaseFn.load(std::memory_order_acquire)) {
            const auto slot = seObjectLayerManagerSlot.load(std::memory_order_acquire);
            std::uintptr_t mgr = 0u;
            if (slot && safe_hook::ReadMem(slot, &mgr, sizeof(mgr)) && mgr)
                seRelease(reinterpret_cast<void*>(mgr + guards::kSeObjectLayerPoolOffset), deadMapObjects);
        }
    }
}

void GuardedTerrainNodeEnterMapMode(RE::BGSTerrainNode* node) {
    const auto orig = origTerrainNodeEnterMapMode.load(std::memory_order_acquire);
    if (!orig)
        return;
    if (!node) {
        orig(node);
        return;
    }
    RE::BGSTerrainNode::Layer<RE::BGSObjectBlock>* hiddenObjects = nullptr;
    bool hidMapObjects = false;
    bool hadMapBit = false;
    if (IsLoadedNullObjectLayer(node->objects))
        hiddenObjects = std::exchange(node->objects, nullptr);
    if (IsLoadedNullObjectLayer(node->mapObjects)) {
        const auto state = node->nodeState.underlying();
        hadMapBit = (state & 0x100u) != 0u;
        if (!hadMapBit) {
            node->nodeState = static_cast<RE::BGSTerrainNode::Flag>(state | 0x100u);
            hidMapObjects = true;
        }
    }
    if (hiddenObjects || hidMapObjects) {
        const auto n = guardedNullObjectBlockTerrainOps.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Prevented crash: BGSTerrainNode::EnterMapMode null block "
                         "(count={}, level={}, baseCell=({}, {}), objects={}, mapObjects={}).",
                         n, node->GetLODLevel(), node->baseCellX, node->baseCellY, hiddenObjects != nullptr,
                         hidMapObjects);
        }
    }
    orig(node);
    if (hiddenObjects)
        node->objects = hiddenObjects;
    if (hidMapObjects && !hadMapBit)
        node->nodeState = static_cast<RE::BGSTerrainNode::Flag>(node->nodeState.underlying() & ~0x100u);
}

void GuardedTerrainNodeExitMapMode(RE::BGSTerrainNode* node) {
    const auto orig = origTerrainNodeExitMapMode.load(std::memory_order_acquire);
    if (!orig)
        return;
    if (!node) {
        orig(node);
        return;
    }
    RE::BGSTerrainNode::Layer<RE::BGSObjectBlock>* hiddenObjects = nullptr;
    RE::BGSTerrainNode::Layer<RE::BGSObjectBlock>* hiddenMapObjects = nullptr;
    if (IsLoadedNullObjectLayer(node->objects))
        hiddenObjects = std::exchange(node->objects, nullptr);
    if (IsLoadedNullObjectLayer(node->mapObjects))
        hiddenMapObjects = std::exchange(node->mapObjects, nullptr);
    if (hiddenObjects || hiddenMapObjects) {
        const auto n = guardedNullObjectBlockTerrainOps.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Prevented crash: BGSTerrainNode::ExitMapMode null block "
                         "(count={}, level={}, baseCell=({}, {}), objects={}, mapObjects={}).",
                         n, node->GetLODLevel(), node->baseCellX, node->baseCellY, hiddenObjects != nullptr,
                         hiddenMapObjects != nullptr);
        }
    }
    orig(node);
    if (hiddenObjects)
        node->objects = hiddenObjects;
    if (hiddenMapObjects)
        node->mapObjects = hiddenMapObjects;
}

void GuardedTerrainNodeSetVisible(RE::BGSTerrainNode* node, bool show) {
    const auto orig = origTerrainNodeSetVisible.load(std::memory_order_acquire);
    if (!orig)
        return;
    RE::BGSTerrainNode::Layer<RE::BGSObjectBlock>* hiddenObjects = nullptr;
    if (node && IsLoadedNullObjectLayer(node->objects)) {
        hiddenObjects = std::exchange(node->objects, nullptr);
        const auto n = guardedNullObjectBlockTerrainOps.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            spdlog::warn("[ObjectLOD] Prevented crash: BGSTerrainNode::SetVisible null block "
                         "(count={}, level={}, baseCell=({}, {})).",
                         n, node->GetLODLevel(), node->baseCellX, node->baseCellY);
        }
    }
    orig(node, show);
    if (hiddenObjects)
        node->objects = hiddenObjects;
}

bool MatchesBytes(std::uintptr_t addr, std::span<const std::uint8_t> expected) noexcept {
    if (expected.empty() || expected.size() > 64u)
        return false;
    std::array<std::uint8_t, 64> actual{};
    return safe_hook::ReadMem(addr, actual.data(), expected.size()) &&
           std::memcmp(actual.data(), expected.data(), expected.size()) == 0;
}

// Safely scans `BGSTerrainNode::UpdateObjects` for the unique null-deref branch sequence
// using ReadProcessMemory (never raw memcmp) and patches its jump displacement fail-closed.
bool PatchTerrainNodeUpdateObjectsNullBranch(std::uintptr_t updateObjectsAddr, std::size_t scanBytes,
                                             std::span<const std::uint8_t> expected,
                                             std::size_t patchOffsetInExpected,
                                             std::uint8_t replacementByte) {
    if (!updateObjectsAddr || scanBytes < expected.size() || scanBytes > 2048u)
        return false;
    std::array<std::uint8_t, 2048> code{};
    if (!safe_hook::ReadMem(updateObjectsAddr, code.data(), scanBytes))
        return false;
    const auto plan = guards::PlanUniqueBytePatch(std::span<const std::uint8_t>(code.data(), scanBytes), expected,
                                                  patchOffsetInExpected, replacementByte);
    if (!plan)
        return false;
    REL::safe_write<std::uint8_t>(updateObjectsAddr + plan->offset, plan->replacementByte);
    return true;
}

std::uintptr_t FindDetachAllReleaseTarget(std::uintptr_t detachAllAddr, std::size_t scanBytes,
                                          std::span<const std::uint8_t> releaseSitePattern,
                                          std::size_t callOffsetFromMatch) noexcept {
    if (!detachAllAddr || scanBytes < releaseSitePattern.size() + 5u || scanBytes > 1024u)
        return 0u;
    std::array<std::uint8_t, 1024> code{};
    if (!safe_hook::ReadMem(detachAllAddr, code.data(), scanBytes))
        return 0u;
    const auto callOff = guards::FindUniqueDirectCallAfterPattern(
        std::span<const std::uint8_t>(code.data(), scanBytes), releaseSitePattern, callOffsetFromMatch);
    if (!callOff || !TrustCallSite(detachAllAddr + *callOff, profiles::kAeLayerReleaseId, "DetachAll release"))
        return 0u;
    return safe_hook::DirectCallTarget(detachAllAddr + *callOff);
}

bool ResolveSeDetachAllRelease(std::uintptr_t detachAllAddr, std::size_t scanBytes, std::uintptr_t& outManagerSlot,
                               std::uintptr_t& outCallTarget) noexcept {
    outManagerSlot = outCallTarget = 0u;
    if (!detachAllAddr || scanBytes < 48u || scanBytes > 1024u)
        return false;
    std::array<std::uint8_t, 1024> code{};
    if (!safe_hook::ReadMem(detachAllAddr, code.data(), scanBytes))
        return false;
    const auto site = guards::FindSeDetachAllReleaseSite(std::span<const std::uint8_t>(code.data(), scanBytes));
    if (!site)
        return false;
    const std::uintptr_t slot =
        safe_hook::RelativeTarget(detachAllAddr + site->ripLoadOffset, 7u, code.data() + site->ripLoadOffset + 3u);
    const std::uintptr_t target = safe_hook::DirectCallTarget(detachAllAddr + site->callOffset);
    std::uintptr_t probe = 0u;
    if (!slot || !target || !safe_hook::ReadMem(slot, &probe, sizeof(probe)))
        return false;
    outManagerSlot = slot;
    outCallTarget = target;
    return true;
}

} // namespace

void ReportStaleBuild(const std::string& reason) {
    const auto& startup = runtime.startup; // Not changed after the first hooks
    {
        const std::scoped_lock lock(staleLock);
        if (staleBuild == reason) return;
        staleBuild = reason;
    }
    bool again = false;
    try {
        again = autocook::ReportMismatch(startup.profile, reason);
    } catch (const std::exception& e) {
        spdlog::warn("[Cache] {}", e.what());
    }
    spdlog::warn("[Cache] The build does not match the loaded game: {}. {}", reason,
                 again ? "It is built again at the next launch." : "The last build was made for the same reason, so it is left alone.");
    // The owner may be joining a cancelled load during device replacement.
    // Never enter the game task queue from this worker.
    staleNotice.store(again ? "SkyrimNanite: your mods changed. The distance is rebuilt at the next launch."
                            : "SkyrimNanite: the distance does not match your mods. See its settings.");
}
// On a pool thread, once. The game's device is gone, so only files and the log are touched.
void ReportDriverReset(std::uint32_t reason) {
    const auto& startup = runtime.startup; // Not changed after the first hooks
    if (!startup.automatic || !startup.build || startup.profile.empty()) {
        spdlog::error("[Device] 0x{:08X}. The distance in use is not one this plugin built, so its detail stays as it is.", reason);
        return;
    }
    bool rebuild = false;
    try {
        rebuild = autocook::ReportDriverReset(startup.profile, reason, *startup.build, startup.chosenDetail);
    } catch (const std::exception& e) {
        spdlog::warn("[Device] {}", e.what());
    }
    const bool high = startup.build->detail == autocook::Detail::High;
    if (rebuild)
        spdlog::error("[Device] The graphics driver reset while drawing High detail. Detail=auto builds Balanced at the next "
                      "launch, which needs less video memory and GPU time. Choose High in the settings to keep it.");
    else if (high && autocook::IsDriverReset(reason))
        spdlog::error("[Device] The graphics driver reset while drawing High detail, which was chosen by hand. If this "
                      "repeats, choose Balanced (or Automatic) in the settings and rebuild.");
    else
        spdlog::error("[Device] The graphics device was lost (0x{:08X}) while drawing {} detail.", reason,
                      autocook::Name(startup.build->detail));
}
void InstallEarlyHooks(Startup startup, std::unique_ptr<IRuntimeNaniteBackend> backend) {
    startupThread = GetCurrentThreadId();
    runtime.startup = std::move(startup);
    if (!runtime.startup.cache.empty()) {
        // One texture for all worlds. Only written when evening out dark noise improves distant-to-near ground parity.
        std::error_code ec;
        const auto noise = runtime.startup.cache / L"0000003C" / L"noise.dds";
        if (std::filesystem::is_regular_file(noise, ec)) runtime.groundNoise.SetFile(noise);
    }
    runtime.backend = backend ? std::move(backend) : std::make_unique<NullTelemetryBackend>();
    // PostLoad has seen all SKSE modules regardless of their load order.
    runtime.startup.environment.communityShaders = ::GetModuleHandleW(L"CommunityShaders.dll") != nullptr;
    ReadConfig(true);
    runtime.groundShadowsAtStart = runtime.settings.groundShadows;
    runtime.passive = runtime.settings.benchmarkReferenceOnly;
    if (*runtime.passive) {
        runtime.backend = std::make_unique<NullTelemetryBackend>();
        spdlog::info("[Bench] Passive reference mode. Replacement renderer and cache disabled until exit.");
    }
    const REL::Relocation<std::uintptr_t> begin{REL::RelocationID{75460, 77245}};
    const REL::Relocation<std::uintptr_t> end{REL::RelocationID{75461, 77246}};
    const REL::Relocation<std::uintptr_t> draw{REL::RelocationID{100854, 107644}};
    bool chained{};
    runtime.beginInstalled = safe_hook::InstallSafeEntryDetour(begin.address(), &Begin, origBegin, chained);
    runtime.endInstalled = safe_hook::InstallSafeEntryDetour(end.address(), &End, origEnd, chained);
    const char* endMode = "entry";
    if (!runtime.endInstalled && !REL::Module::IsVR()) {
        runtime.endInstalled = TrustCallSite(end.address() + 9, profiles::kAePresentCalleeId, "Renderer::End present call") &&
                               safe_hook::InstallSafeCall5(end.address() + 9, &Present, origPresent);
        endMode = runtime.endInstalled ? "call+9" : "Begin fallback";
    }
    runtime.presentInstalled = runtime.endInstalled;
    const bool drawInstalled = safe_hook::InstallSafeEntryDetour(draw.address(),
        runtime.activeAtStart ? &DrawActive : &Draw, origDraw, chained);
    spdlog::info("Renderer Begin={} End={} SetupAndDrawPass={}", runtime.beginInstalled, endMode, drawInstalled);
    if (runtime.activeAtStart)
        spdlog::info("[ActiveSubmission] Static submission hook installed={}", drawInstalled && activecell::Install());
    const REL::Relocation<std::uintptr_t> objAttach{REL::RelocationID{30741, 31581}};
    const REL::Relocation<std::uintptr_t> objDetach{REL::RelocationID{30739, 31577}};
    bool c1{}, c3{};
    const bool attachOk =
        safe_hook::InstallSafeEntryDetour(objAttach.address(), &GuardedObjectBlockAttach, origObjectBlockAttach, c1);
    const bool detachOk =
        safe_hook::InstallSafeEntryDetour(objDetach.address(), &GuardedObjectBlockDetach, origObjectBlockDetach, c3);
    runtime.objectBlockAttachHooked.store(attachOk, std::memory_order_release);
    if (runtime.settings.guardNullObjectLodBlocks) {
        const REL::Relocation<std::uintptr_t> objPrepare{REL::RelocationID{30746, 31587}};
        bool c2{}, c4{}, c5{}, c6{}, c7{}, c8{}, c9{};
        const bool prepareOk =
            safe_hook::InstallSafeEntryDetour(objPrepare.address(), &GuardedObjectBlockPrepare, origObjectBlockPrepare, c2);
        bool finishOk = false;
        bool updateBranchPatched = false;
        bool subsegOk = false;
        bool detachAllOk = false;
        bool enterMapOk = false;
        bool exitMapOk = false;
        bool setVisibleOk = false;
        if (REL::Module::IsAE()) {
            const auto ver = REL::Module::get().version();
            const REL::Relocation<std::uintptr_t> queuedFinish{REL::ID{guards::kAeQueuedFinishId}};
            if (MatchesBytes(queuedFinish.address(), guards::kAeFinishPrologue)) {
                finishOk = safe_hook::InstallSafeEntryDetour(queuedFinish.address(), &GuardedQueuedObjectFinish,
                                                             origQueuedObjectFinish, c4);
            } else {
                spdlog::warn("[ObjectLOD] QueuedFinish (ID {}) prologue mismatch: {}", guards::kAeQueuedFinishId,
                             safe_hook::FormatEntryBytesHex(queuedFinish.address(), 16));
            }
            const REL::Relocation<std::uintptr_t> updateObjects{REL::ID{guards::kAeUpdateObjectsId}};
            updateBranchPatched = PatchTerrainNodeUpdateObjectsNullBranch(
                updateObjects.address(), 0x344u, guards::kAeUpdateObjectsNullBranch,
                guards::kAeUpdateObjectsPatchOffset, guards::kAeUpdateObjectsPatchedDisp);

            const auto subsegSpec = guards::SelectAeSubsegmentsGuard(ver.major(), ver.minor(), ver.patch());
            const REL::Relocation<std::uintptr_t> updateSubseg{REL::ID{subsegSpec.addressLibId}};
            if (MatchesBytes(updateSubseg.address(), subsegSpec.prologue)) {
                subsegOk = safe_hook::InstallSafeEntryDetour(
                    updateSubseg.address(), &GuardedTerrainNodeUpdateSubsegments, origTerrainNodeUpdateSubsegments, c5);
            } else {
                spdlog::warn("[ObjectLOD] UpdateSubseg (ID {}) prologue mismatch: {}", subsegSpec.addressLibId,
                             safe_hook::FormatEntryBytesHex(updateSubseg.address(), 24));
            }

            const REL::Relocation<std::uintptr_t> detachAll{REL::ID{guards::kAeDetachAllId}};
            const auto releaseTarget = FindDetachAllReleaseTarget(
                detachAll.address(), 0x1FBu, guards::kAeDetachAllReleaseSite, guards::kAeDetachAllReleaseSite.size());
            if (releaseTarget && MatchesBytes(detachAll.address(), guards::kAeDetachAllPrologue)) {
                objectLayerReleaseFn.store(reinterpret_cast<ObjectLayerReleaseFn>(releaseTarget),
                                           std::memory_order_release);
                detachAllOk = safe_hook::InstallSafeEntryDetour(
                    detachAll.address(), &GuardedTerrainNodeDetachAll, origTerrainNodeDetachAll, c6);
            } else {
                spdlog::warn("[ObjectLOD] DetachAll (ID {}) mismatch (release={}): {}", guards::kAeDetachAllId,
                             releaseTarget != 0u, safe_hook::FormatEntryBytesHex(detachAll.address(), 16));
            }

            const REL::Relocation<std::uintptr_t> enterMap{REL::ID{guards::kAeEnterMapId}};
            if (MatchesBytes(enterMap.address(), guards::kAeEnterMapPrologue)) {
                enterMapOk = safe_hook::InstallSafeEntryDetour(
                    enterMap.address(), &GuardedTerrainNodeEnterMapMode, origTerrainNodeEnterMapMode, c7);
            } else {
                spdlog::warn("[ObjectLOD] EnterMap (ID {}) prologue mismatch: {}", guards::kAeEnterMapId,
                             safe_hook::FormatEntryBytesHex(enterMap.address(), 16));
            }

            const REL::Relocation<std::uintptr_t> exitMap{REL::ID{guards::kAeExitMapId}};
            if (MatchesBytes(exitMap.address(), guards::kAeExitMapPrologue)) {
                exitMapOk = safe_hook::InstallSafeEntryDetour(
                    exitMap.address(), &GuardedTerrainNodeExitMapMode, origTerrainNodeExitMapMode, c8);
            } else {
                spdlog::warn("[ObjectLOD] ExitMap (ID {}) prologue mismatch: {}", guards::kAeExitMapId,
                             safe_hook::FormatEntryBytesHex(exitMap.address(), 16));
            }

            const REL::Relocation<std::uintptr_t> setVisible{REL::ID{guards::kAeSetVisibleId}};
            if (MatchesBytes(setVisible.address(), guards::kAeSetVisiblePrologue)) {
                setVisibleOk = safe_hook::InstallSafeEntryDetour(
                    setVisible.address(), &GuardedTerrainNodeSetVisible, origTerrainNodeSetVisible, c9);
            } else {
                spdlog::warn("[ObjectLOD] SetVisible (ID {}) prologue mismatch: {}", guards::kAeSetVisibleId,
                             safe_hook::FormatEntryBytesHex(setVisible.address(), 16));
            }
        } else {
            const bool vr = REL::Module::IsVR();
            std::uintptr_t queuedFinish{};
            if (vr) {
                // The VR Address Library has no ID for this function, only for its vtable.
                const REL::Relocation<std::uintptr_t> table{REL::ID{guards::kSeQueuedFinishVtblId}};
                safe_hook::ReadMem(table.address() + guards::kQueuedFinishVtblSlot * sizeof(void*), &queuedFinish,
                                   sizeof(queuedFinish));
            } else {
                queuedFinish = REL::ID{guards::kSeQueuedFinishId}.address();
            }
            if (MatchesBytes(queuedFinish, guards::kSeFinishPrologue)) {
                finishOk = safe_hook::InstallSafeEntryDetour(queuedFinish, &GuardedQueuedObjectFinish,
                                                             origQueuedObjectFinish, c4);
            } else {
                spdlog::warn("[ObjectLOD] SE QueuedFinish (ID {}) prologue mismatch: {}", guards::kSeQueuedFinishId,
                             safe_hook::FormatEntryBytesHex(queuedFinish, 16));
            }

            const REL::Relocation<std::uintptr_t> updateObjects{REL::ID{guards::kSeUpdateObjectsId}};
            updateBranchPatched = PatchTerrainNodeUpdateObjectsNullBranch(
                updateObjects.address(), 0x29Bu,
                vr ? guards::kVrUpdateObjectsNullBranch : guards::kAeUpdateObjectsNullBranch,
                guards::kAeUpdateObjectsPatchOffset, guards::kAeUpdateObjectsPatchedDisp);

            const REL::Relocation<std::uintptr_t> updateSubseg{REL::ID{guards::kSeUpdateSubsegId}};
            if (MatchesBytes(updateSubseg.address(), guards::kSeSubsegPrologue)) {
                subsegOk = safe_hook::InstallSafeEntryDetour(
                    updateSubseg.address(), &GuardedTerrainNodeUpdateSubsegments, origTerrainNodeUpdateSubsegments, c5);
            } else {
                spdlog::warn("[ObjectLOD] SE UpdateSubseg (ID {}) prologue mismatch: {}", guards::kSeUpdateSubsegId,
                             safe_hook::FormatEntryBytesHex(updateSubseg.address(), 16));
            }

            const REL::Relocation<std::uintptr_t> detachAll{REL::ID{guards::kSeDetachAllId}};
            std::uintptr_t managerSlot = 0u, releaseTarget = 0u;
            if (MatchesBytes(detachAll.address(), guards::kAeDetachAllPrologue) &&
                ResolveSeDetachAllRelease(detachAll.address(), 0x265u, managerSlot, releaseTarget)) {
                seObjectLayerManagerSlot.store(managerSlot, std::memory_order_release);
                seObjectLayerReleaseFn.store(reinterpret_cast<SeObjectLayerReleaseFn>(releaseTarget),
                                             std::memory_order_release);
                detachAllOk = safe_hook::InstallSafeEntryDetour(
                    detachAll.address(), &GuardedTerrainNodeDetachAll, origTerrainNodeDetachAll, c6);
            } else {
                spdlog::warn("[ObjectLOD] SE DetachAll (ID {}) mismatch (slot={} release={}): {}",
                             guards::kSeDetachAllId, managerSlot != 0u, releaseTarget != 0u,
                             safe_hook::FormatEntryBytesHex(detachAll.address(), 16));
            }

            const REL::Relocation<std::uintptr_t> enterMap{REL::ID{guards::kSeEnterMapId}};
            if (MatchesBytes(enterMap.address(), guards::kAeEnterMapPrologue)) {
                enterMapOk = safe_hook::InstallSafeEntryDetour(
                    enterMap.address(), &GuardedTerrainNodeEnterMapMode, origTerrainNodeEnterMapMode, c7);
            } else {
                spdlog::warn("[ObjectLOD] SE EnterMap (ID {}) prologue mismatch: {}", guards::kSeEnterMapId,
                             safe_hook::FormatEntryBytesHex(enterMap.address(), 16));
            }

            const REL::Relocation<std::uintptr_t> exitMap{REL::ID{guards::kSeExitMapId}};
            if (MatchesBytes(exitMap.address(), guards::kAeExitMapPrologue)) {
                exitMapOk = safe_hook::InstallSafeEntryDetour(
                    exitMap.address(), &GuardedTerrainNodeExitMapMode, origTerrainNodeExitMapMode, c8);
            } else {
                spdlog::warn("[ObjectLOD] SE ExitMap (ID {}) prologue mismatch: {}", guards::kSeExitMapId,
                             safe_hook::FormatEntryBytesHex(exitMap.address(), 16));
            }

            const REL::Relocation<std::uintptr_t> setVisible{REL::ID{guards::kSeSetVisibleId}};
            if (MatchesBytes(setVisible.address(), guards::kAeSetVisiblePrologue)) {
                setVisibleOk = safe_hook::InstallSafeEntryDetour(
                    setVisible.address(), &GuardedTerrainNodeSetVisible, origTerrainNodeSetVisible, c9);
            } else {
                spdlog::warn("[ObjectLOD] SE SetVisible (ID {}) prologue mismatch: {}", guards::kSeSetVisibleId,
                             safe_hook::FormatEntryBytesHex(setVisible.address(), 16));
            }
        }
        spdlog::info("ObjectLOD null-block guards: Attach={} Prepare={} Detach={} Finish={} UpdateBranchPatch={} "
                     "Subseg={} DetachAll={} EnterMap={} ExitMap={} SetVisible={}",
                     attachOk, prepareOk, detachOk, finishOk, updateBranchPatched, subsegOk, detachAllOk, enterMapOk,
                     exitMapOk, setVisibleOk);
    } else {
        spdlog::info("ObjectLOD empty-tile hooks: Attach={} Detach={}", attachOk, detachOk);
    }
    if (auto logger = spdlog::default_logger())
        logger->flush();
}
void ObserveNativeLightingHook() {
    if (::GetModuleHandleW(L"CommunityShaders.dll")) {
        const auto calls = ReadDeferredCalls();
        runtime.deferredPass.ObservePostPostLoad(calls.renderer, calls.site);
        spdlog::info("[NativeLighting] kPostPostLoad Community Shaders ownsCall={} siteOwner={} anchorOwner={}",
                     calls.site == calls.renderer, ModuleName(calls.site), ModuleName(calls.anchor));
    }
}
void InstallLateHooks() {
    if (auto* data = RE::TESDataHandler::GetSingleton()) {
        // Copy names by the assigned slot, not by TESFile list or enumeration order.
        auto slots = [](auto** files, size_t count, bool light) {
            std::vector<std::string> names(count);
            for (size_t i = 0; files && i < count; ++i) {
                const auto* file = files[i];
                if (!file) continue;
                const size_t slot = light ? file->GetSmallFileCompileIndex() : file->GetCompileIndex();
                if (slot < count) names[slot] = PluginName(file->GetFilename());
            }
            return names;
        };
        auto full = slots(data->GetLoadedMods(), data->GetLoadedModCount(), false);
        auto light = slots(data->GetLoadedLightMods(), data->GetLoadedLightModCount(), true);
        runtime.perf.fullPlugins = static_cast<std::uint32_t>(full.size());
        runtime.perf.lightPlugins = static_cast<std::uint32_t>(light.size());
        const auto plugins = BenchmarkPlugins::FromSlots(full, light);
        runtime.perf.generatedMask = plugins.generatedMask;
        spdlog::info("[Bench] passive={} generatedMask={} full={} light={} commonOrder={:016X}",
                     runtime.settings.benchmarkReferenceOnly, plugins.generatedMask, full.size(), light.size(),
                     plugins.commonOrder);
        const auto& startup = runtime.startup;
        const auto cacheSettings = autocook::Settings::Load(startup.ini, startup.own);
        // A build beside the game costs too many frames in a headset.
        runtime.inGameCookEnabled = cacheSettings.inGameCook && !REL::Module::IsVR();
        if (!startup.cache.empty() && !runtime.settings.benchmarkReferenceOnly && cacheSettings.automatic &&
            cacheSettings.discover && cacheSettings.visited) {
            for (const auto& w : autocook::LoadCandidates(startup.cache)) {
                const bool isLight = w.id >> 24 == 0xfe;
                const auto& files = isLight ? light : full;
                const auto slot = isLight ? (w.id >> 12) & 0xfff : w.id >> 24;
                if (slot < files.size() && files[slot] == PluginName(w.owner) &&
                    !runtime.backend->HasWorld(w.id))
                    runtime.visitCandidates.push_back(w);
            }
        }
        const bool ngioNg = ::GetModuleHandleW(L"NGIO-NG.dll") != nullptr;
        if (ngioNg || ::GetModuleHandleW(L"GrassControl.dll") || ::GetModuleHandleW(L"NetScriptFramework.Runtime.dll")) {
            const auto dataRoot = startup.gameFolder.empty() ? std::filesystem::path(L"Data") : (startup.gameFolder / L"Data");
            std::string ngioIni = autocook::ReadText(dataRoot / L"SKSE/Plugins/GrassControl.ini");
            if (!ngioNg && ngioIni.empty())
                ngioIni = autocook::ReadText(dataRoot / L"NetScriptFramework/Plugins/GrassControl.config.txt");
            if (!ngioIni.empty()) {
                runtime.ngioWarning = ngioNg ? DetectNgioNgOverlap(ngioIni) : DetectNgioExtendedGrassOverlap(ngioIni);
                if (!runtime.ngioWarning.empty() && runtime.settings.enableDistantGrass)
                    spdlog::warn("[Grass] {}", runtime.ngioWarning);
            }
        }
        if (REL::Module::IsVR())
            if (const auto dir = SKSE::log::log_directory()) {
                std::ofstream out(*dir / "SkyrimNanite-LoadedOrder.txt");
                for (const auto& name : full) out << name << '\n';
            }
        runtime.flatWorldMapReason = DetectFlatWorldMap(::GetModuleHandleW(L"FlatMapMarkersSSE.dll") != nullptr, full, light);
        const bool flatMap = !runtime.flatWorldMapReason.empty();
        if (flatMap != runtime.startup.environment.flatWorldMap) {
            runtime.startup.environment.flatWorldMap = flatMap;
            ReadConfig(false);
        }
        if (flatMap) {
            spdlog::info("[WorldMap] flat/paper world map detected ({}); WorldMap={} (override in SkyrimNanite_Custom.ini or Shift+Home)",
                         runtime.flatWorldMapReason, runtime.settings.worldMap);
        }
        runtime.backend->SetLoadedPlugins(std::move(full), std::move(light));
        IndexDynamicLod(*data);
        IndexChildren(*data);
    }
    const bool enb = ::GetModuleHandleW(L"d3dcompiler_46e.dll") || ::GetModuleHandleW(L"enbseries.dll");
    spdlog::info("ENB={} CommunityShaders={}", enb, ::GetModuleHandleW(L"CommunityShaders.dll") != nullptr);
    if (!runtime.beginInstalled && !runtime.endInstalled) {
        spdlog::error("No validated frame boundary. Runtime disabled.");
        return;
    }
    REL::Relocation<std::uintptr_t> vtbl{Accumulator::VTABLE[0]};
    if (!safe_hook::PatchVTableSlotCAS(reinterpret_cast<void*>(vtbl.address()), false, 0x2A, &Finish, origFinish)) {
        spdlog::error("Accumulator slot 0x2A unavailable. Runtime disabled.");
        return;
    }
    if (!REL::Module::IsVR()) {
        REL::Relocation<std::uintptr_t> lightTable{RE::VTABLE_BSShadowDirectionalLight[0]};
        REL::Relocation<std::uintptr_t> frustumTable{RE::VTABLE_BSShadowFrustumLight[0]};
        REL::Relocation<std::uintptr_t> parabolicTable{RE::VTABLE_BSShadowParabolicLight[0]};
        runtime.shadowHooksInstalled =
            origDraw.load() && safe_hook::PatchVTableSlotCAS(reinterpret_cast<void*>(lightTable.address()), false, 0x0A,
                                                             &RenderDirectional, origShadowLightRender);
        runtime.frustumHookInstalled =
            origDraw.load() && safe_hook::PatchVTableSlotCAS(reinterpret_cast<void*>(frustumTable.address()), false, 0x0A,
                                                             &RenderFrustum, origFrustumLightRender);
        runtime.parabolicHookInstalled =
            origDraw.load() && safe_hook::PatchVTableSlotCAS(reinterpret_cast<void*>(parabolicTable.address()), false, 0x0A,
                                                             &RenderParabolic, origParabolicLightRender);
        spdlog::info("Shadow hooks installed: directional={} frustum={} parabolic={}", runtime.shadowHooksInstalled,
                     runtime.frustumHookInstalled, runtime.parabolicHookInstalled);
    }
    if (auto* sources = RE::ScriptEventSourceHolder::GetSingleton()) {
        sources->AddEventSink<RE::TESCellFullyLoadedEvent>(&events);
        sources->AddEventSink<RE::TESCellAttachDetachEvent>(&events);
        sources->AddEventSink<RE::TESObjectLoadedEvent>(&events);
        sources->AddEventSink<RE::TESActivateEvent>(&events);
    }
    if (auto* ui = RE::UI::GetSingleton()) ui->AddEventSink<RE::MenuOpenCloseEvent>(&events);
    if (const auto mod = ::GetModuleHandleW(L"po3_SeasonsOfSkyrim.dll")) {
        const auto ini = ReadText("Data/SKSE/Plugins/po3_SeasonsOfSkyrim.ini");
        {
            std::scoped_lock lock(seasonLock);
            seasons.Settings(ini);
        }
        std::array<wchar_t, 1024> path{};
        ::GetModuleFileNameW(mod, path.data(), static_cast<DWORD>(path.size() - 1));
        const auto version = REL::GetFileVersion(path.data());
        overrideGetter = version && SeasonTracker::HasOverrideGetter(version->major(), version->minor());
        forcedSeason = reinterpret_cast<ForcedSeasonFn>(::GetProcAddress(mod, "GetSeasonOverride"));
        spdlog::info("[Seasons] following Seasons of Skyrim {}, enabled={} forcedSeasonExport={} overrideGetter={}",
                     version ? version->string(".") : "unknown", runtime.settings.seasons, forcedSeason != nullptr, overrideGetter);
    }
    // Only the frame owner may initialize or replace the immediate context.
    if (!REL::Module::IsVR()) {
        RegisterPhotoMenu();
        runtime.inputInstalled = SettingsPanel::ListenToInput();
    }
    const auto menuKeys = runtime.settings.MenuKeys();
    spdlog::info("[Panel] {} opens the settings, input={} drawing={}", menuKeys.empty() ? "No key" : menuKeys, runtime.inputInstalled,
                 runtime.presentInstalled);
    InstallNativeLightingHook();
    if (!REL::Module::IsVR() && runtime.settings.virtualTerrain) terrain::Install();
    if (!REL::Module::IsVR() && runtime.settings.activeCellWhitelist && runtime.settings.activeCellEarlySuppress)
        on_visible::EnsureHookInstalled();
    InstallShadowMaskHook();
    diagnostics::Start();
    lateReady.store(true);
    if (auto logger = spdlog::default_logger())
        logger->flush();
}
void SeasonLoadSave(std::string_view save) {
    if (save.empty()) return;
    if (save.ends_with(".ess")) save.remove_suffix(4);
    const auto list = ReadText("Data/Seasons/Serialization.ini");
    const auto entry = SeasonTracker::Value(list, "Saves", save);
    std::scoped_lock lock(seasonLock);
    seasons.LoadSave(entry);
}
void SeasonSaveGame() {
    if (!Exterior()) return;
    const auto month = CalendarMonth();
    std::scoped_lock lock(seasonLock);
    seasons.Save(month);
}
void InvalidateWorld(bool loadingSave) {
    diagnostics::Loading(true);
    parentLoadPending.store(loadingSave);
    ++saveGeneration;
    drawFilter.store(0);
    runtime.whitelistFrameActive.store(false, std::memory_order_release);
    on_visible::Router().DisarmAll();
    runtime.reflectionFilterEnabled.store(false, std::memory_order_relaxed);
    cellsDirty.store(true);
    liveNativeRefsDirty.store(true, std::memory_order_relaxed);
    whitelistEvents.MarkImmediateFullRebuild();
    shadowImmediateDirty.store(true, std::memory_order_release);
    resetPending.store(true);
}
void FinishSaveLoad() {
    const auto generation = ++saveGeneration;
    parentLoadPending.store(false);
    // Do not wait for the first Nanite draw. A large exterior can be simulating
    // well before the asynchronous world upload is complete.
    if (!freezeHandoffOnLoad.load()) return;
    if (auto* tasks = SKSE::GetTaskInterface()) {
        tasks->AddTask([generation] {
            if (generation != saveGeneration.load() || parentLoadPending.load() ||
                !freezeHandoffOnLoad.load() || !Exterior()) return;
            auto* camera = RE::PlayerCamera::GetSingleton();
            auto* main = RE::Main::GetSingleton();
            if (!main || main->GetRuntimeData().quitGame || !camera || camera->IsInFreeCameraMode()) return;
            camera->ToggleFreeCameraMode(true);
            spdlog::info("[Photo] FreezeHandoffOnLoad freeCamera={} frozen={}",
                         camera->IsInFreeCameraMode(), main->GetRuntimeData().freezeTime);
        });
    }
}

namespace on_visible {

early_suppress::OnVisibleRouter& Router() noexcept {
    static auto* instance = new early_suppress::OnVisibleRouter{};
    return *instance;
}

bool EnsureHookInstalled() noexcept {
    if (!CanInstall(REL::Module::IsVR(), runtime.settings.stereo, runtime.settings.virtualTerrain,
                    runtime.settings.activeCellWhitelist, runtime.settings.activeCellEarlySuppress)) return false;
    if (origTriShapeShow.load(std::memory_order_acquire) != nullptr) {
        return true;
    }
    if (onVisibleInstallFailed.load(std::memory_order_acquire)) {
        return false;
    }
    REL::Relocation<std::uintptr_t> table{RE::BSTriShape::VTABLE[0]};
    const bool ok = safe_hook::PatchVTableSlotCAS(
        reinterpret_cast<void*>(table.address()), false, 0x34, &UnifiedTriShapeOnVisible, origTriShapeShow);
    if (!ok) {
        onVisibleInstallFailed.store(true, std::memory_order_release);
    }
    if (!onVisibleLoggedInstalled.exchange(true, std::memory_order_relaxed)) {
        spdlog::info("[OnVisibleRouter] unified BSTriShape::OnVisible (slot 0x34) installed={}", ok);
        if (auto logger = spdlog::default_logger()) logger->flush();
    }
    return ok;
}

bool IsHookInstalled() noexcept {
    return origTriShapeShow.load(std::memory_order_acquire) != nullptr;
}

bool IsNonSquareViewport() noexcept {
    if (auto* state = RE::BSGraphics::State::GetSingleton();
        state && state->screenWidth > 0 && state->screenHeight > 0) {
        const float aspect = static_cast<float>(state->screenWidth) / static_cast<float>(state->screenHeight);
        return std::abs(aspect - 1.0f) > 0.1f;
    }
    return false;
}

} // namespace on_visible
} // namespace snan::skse
