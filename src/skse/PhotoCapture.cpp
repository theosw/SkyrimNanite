#include "PhotoCapture.h"
#include "viewer/PhotoTextures.h"
#include "RuntimeBackend.h"
#include "viewer/ReplayFrame.h"
#include "world/EnableParents.h"
#include <Windows.h>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace snan::skse::photo {
namespace {
namespace fs = std::filesystem;

constexpr const char* files[] = {"view.snview", "view.rgba16f", "live.rgba16f", "spot.json.tmp"};

void CheckSpace(const fs::path& dir, std::uint64_t bytes) {
    // Reserve another MiB for the view header, JSON and file allocation units.
    constexpr auto reserve = (2ull << 30) + (1ull << 20);
    const auto available = fs::space(dir).available;
    if (available == std::numeric_limits<std::uintmax_t>::max() || available < reserve + bytes)
        throw std::runtime_error("Spot capture requires 2 GiB free after saving");
}

void CheckMain(const SkyrimFrameSnapshot& f, const viewer::ExternalRenderParams& p) {
    if (!f.context || !f.worldspaceFormId || f.isWaterReflectionPass || p.isWaterReflection ||
        !p.mainRTV || !p.skyrimDSV || f.mainRTV != p.mainRTV || f.mainDSV != p.skyrimDSV ||
        !p.rtWidth || !p.rtHeight || p.rtWidth > 16384 || p.rtHeight > 16384 ||
        p.cellVisibleBitmask.size() > (1u << 20))
        throw std::runtime_error("Need a valid main exterior view for spot capture");
}

std::string Describe(const SkyrimFrameSnapshot& f, const viewer::ExternalRenderParams& p,
                     bool full, bool finer, const world::ParentCatalog* parents) {
    const auto& c = f.settings;
    const auto& eye = p.cameraWorldPos;
    const auto& player = f.playerPos;
    for (float value : {eye.x, eye.y, eye.z, player.x, player.y, player.z, p.viewport.Width,
                        p.viewport.Height, p.errorThresholdPx, p.distantRenderScale,
                        c.grassMaxDistance, c.grassBrightness, c.nativeGrassLimit})
        if (!std::isfinite(value))
            throw std::runtime_error("Invalid spot position or settings");
    return std::format(R"({{
  "version": 1,
  "build": "0.5.1",
  "preset": "{:016X}", "parentMask": {}, "parentLoadOrder": "{:016X}",
  "world": "{:08X}",
  "frame": {},
  "width": {}, "height": {},
  "viewport": [{}, {}],
  "camera": [{}, {}, {}],
  "player": [{}, {}, {}],
  "geometry": "{}", "finerNeedles": {}, "sourceDDS": {},
  "sourceMaps": {{"loaded": {}, "requested": {}}},
  "errorThresholdPx": {}, "distantRenderScale": {},
  "nativeDetail": {}, "wideDetail": {}, "predictiveStreaming": {},
  "shadowOverlap": {}, "staticLights": {}, "surfaceMasks": {}, "compactWorkBuffers": {},
  "doubleTriangleCapacity": {},
  "grass": {}, "grassLOD": {}, "grassMaxDistance": {}, "grassBrightness": {}, "nativeGrassLimit": {},
  "opaqueDetail": {}, "normals": {}, "snow": {}, "directionalSnowStrength": {}, "treeCanopyFadeDistance": {},
  "terrainShadows": {},
  "enbLighting": {}, "matchImageFog": {}, "repairWaterHorizon": {},
  "view.snview": "Camera, lighting, active cell mask and input depth",
  "view.rgba16f": "Linear HDR before the distant pass",
  "live.rgba16f": "Linear HDR after the distant pass, before later game post-processing"
}}
)", c.BenchmarkPreset(), parents != nullptr, parents ? parents->loadOrderHash : 0ull,
        f.worldspaceFormId, f.frameNumber, p.rtWidth, p.rtHeight, p.viewport.Width, p.viewport.Height,
        eye.x, eye.y, eye.z, player.x, player.y, player.z, full ? "full" : "adaptive", finer,
        bool(p.photoTextures && p.photoTextures->lookup),
        p.photoTextures ? p.photoTextures->loaded : 0, p.photoTextures ? p.photoTextures->requested : 0,
        p.errorThresholdPx, p.distantRenderScale, p.nativeDetail, p.wideDetail, p.predictiveStreaming,
        p.shadowOverlap, p.staticLights, p.surfaceMasks, c.compactWorkBuffers, c.doubleTriangleCapacity,
        p.enableGrass, c.enableGrassLod,
        c.grassMaxDistance, c.grassBrightness, c.nativeGrassLimit, c.opaqueDetail, c.enableDistantNormals,
        c.enableDirectionalSnow, c.directionalSnowStrength, c.treeCanopyFadeDistance,
        p.terrainShadows, c.enbLighting, c.matchImageFog, p.repairWaterHorizon);
}
} // namespace

SpotCapture::~SpotCapture() noexcept {
    if (directory_.empty()) return;
    // The directory is exclusively created. Remove only successfully written
    // files, never another writer's file or a previously completed capture.
    try {
        std::error_code ec;
        if (savedVisibility_) fs::remove(directory_ / "view.parents", ec);
        while (written_) fs::remove(directory_ / files[--written_], ec);
        fs::remove(directory_, ec);
    } catch (...) {
        // Readers ignore leftovers without the final marker.
    }
}

void SpotCapture::Begin(const fs::path& logDir, const SkyrimFrameSnapshot& frame,
                        const viewer::ExternalRenderParams& params, bool full, bool finer,
                        const world::ParentCatalog* parents, std::span<const std::uint32_t> visibility) {
    if (!name_.empty() || logDir.empty() || !fs::is_directory(logDir))
        throw std::runtime_error("Need a fresh spot and an existing SKSE log directory");
    CheckMain(frame, params);
    const auto root = logDir / "SkyrimNanite-Spots";
    fs::create_directory(root);
    CheckSpace(root, 20ull * params.rtWidth * params.rtHeight + params.cellVisibleBitmask.size_bytes());
    if (parents ? parents->worldspaceFormId != frame.worldspaceFormId : !visibility.empty())
        throw std::runtime_error("Incompatible parent visibility in photo frame");
    metadata_ = Describe(frame, params, full, finer, parents);
    SYSTEMTIME t{};
    GetLocalTime(&t);
    name_ = std::format("{:04}{:02}{:02}-{:02}{:02}{:02}-{}-{}", t.wYear, t.wMonth, t.wDay,
                        t.wHour, t.wMinute, t.wSecond, GetCurrentProcessId(), frame.frameNumber);
    auto dir = root / name_;
    if (!fs::create_directory(dir))
        throw std::runtime_error("Spot already exists");
    directory_ = std::move(dir);
    if (parents) {
        world::SaveParentVisibility(directory_ / "view.parents", *parents, visibility);
        savedVisibility_ = true;
    }
    viewer::CaptureReplay(directory_ / files[0], *frame.context, params, frame.worldspaceFormId,
                          frame.settings.grassMaxDistance);
    written_ = 1;
    viewer::CaptureSceneColor(directory_ / files[1], *frame.context, params);
    written_ = 2;
    frame_ = frame.frameNumber;
    world_ = frame.worldspaceFormId;
    width_ = params.rtWidth;
    height_ = params.rtHeight;
    source_ = &frame;
}

void SpotCapture::Finish(const SkyrimFrameSnapshot& frame, const viewer::ExternalRenderParams& params) {
    if (std::exchange(source_, nullptr) != &frame || frame_ != frame.frameNumber ||
        world_ != frame.worldspaceFormId || width_ != params.rtWidth || height_ != params.rtHeight)
        throw std::runtime_error("Spot capture lost its original frame");
    CheckMain(frame, params);
    CheckSpace(directory_, 8ull * width_ * height_);
    viewer::CaptureSceneColor(directory_ / files[2], *frame.context, params);
    written_ = 3;
    const auto manifest = directory_ / files[3];
    std::ofstream out(manifest, std::ios::binary | std::ios::noreplace);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    written_ = 4;
    out << metadata_;
    out.close();
    // MoveFileW refuses to replace a pre-existing destination.
    if (!::MoveFileW(manifest.c_str(), (directory_ / "spot.json").c_str()))
        throw std::runtime_error("Could not publish spot metadata");
    directory_.clear();
}
} // namespace snan::skse::photo
