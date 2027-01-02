#include "PCH.h"
#include "TerrainHandoff.h"
#include "TerrainOwnership.h"
#include "OnVisibleHook.h"
#include <RE/B/BSLightingShaderProperty.h>
#include <RE/B/BSTriShape.h>
#include <RE/M/Main.h>
#include <RE/N/NiNode.h>
#include <RE/T/TESObjectLAND.h>

namespace snan::skse::terrain {
namespace {
using Acc = RE::BSShaderAccumulator;
using Shape = RE::BSTriShape;
using Feature = RE::BSShaderMaterial::Feature;
using Flag = RE::BSShaderProperty::EShaderPropertyFlag;
std::atomic<bool> terrainInstalled{};
std::atomic<const RE::NiNode*> landRoot{};
std::uint64_t lastSuppressedTotal{};
Ownership ownership;
std::uint64_t frameId{};

bool NativeLand(RE::NiAVObject& object) noexcept {
    auto* shape = object.AsTriShape();
    if (!shape || shape->GetType().get() != RE::BSGeometry::Type::kTriShape) return false;
    const auto& counts = shape->GetTrishapeRuntimeData();
    const auto& geometry = shape->GetGeometryRuntimeData();
    const auto* prop = geometry.shaderProperty.get();
    if (counts.vertexCount != 289 || counts.triangleCount != 512 || !geometry.rendererData ||
        !prop || !prop->flags.any(Flag::kMultiTextureLandscape) || !prop->material) return false;
    const auto feature = prop->material->GetFeature();
    return feature == Feature::kMultiTexLand || feature == Feature::kMultiTexLandLODBlend;
}

bool DistantLand(Shape& shape) noexcept {
    const auto* prop = shape.GetGeometryRuntimeData().shaderProperty.get();
    if (!prop || !prop->flags.any(Flag::kLODLandscape) || !prop->material ||
        shape.GetType().get() != RE::BSGeometry::Type::kTriShape) return false;
    const auto feature = prop->material->GetFeature();
    return (feature == Feature::kLODLand || feature == Feature::kLODLandNoise) &&
           BelowRoot(shape.parent, landRoot.load(std::memory_order_acquire));
}

// Wait-free Channel::Terrain predicate invoked by the unified BSTriShape::OnVisible slot-0x34 router.
// One visible shape feeds both the main color list and a camera-less shadow-mask/depth list; the router
// already verified main camera ownership, non-alpha group, non-ortho, and aux-pass guards.
bool DistantLandPredicate(const void* rawShape, void*) noexcept {
    auto* shape = const_cast<Shape*>(static_cast<const Shape*>(rawShape));
    return shape != nullptr && DistantLand(*shape);
}

std::optional<world::LandCoord> Center(RE::GridCellArray& grid) {
    auto* cell = grid.GetCell(2, 2);
    if (!cell) return {};
    RE::BSSpinLockGuard guard(cell->GetRuntimeData().spinLock);
    const auto* xy = cell->GetCoordinates();
    if (!xy) return {};
    return world::LandCoord{xy->cellX, xy->cellY};
}

enum class Check { Off, Grid, Unattached, Land, Duplicate, Boundary, Ready, Transform };
struct Probe {
    world::LandCoord center{-999,-999};
    unsigned cells{}, pendingRefs{}, rooted{};
    float error{};
};
Check Inspect(RE::TESWorldSpace* world, RE::GridCellArray* grid, IRuntimeNaniteBackend& backend,
              Ownership::View view, Probe& probe) {
    if (!grid || grid->length != 5 || !grid->cells) return Check::Grid;
    const auto center = Center(*grid);
    if (!center) return Check::Grid;
    probe.center = *center;
    world::TerrainBoundary boundary(*center);
    for (unsigned x = 0; x < 5; ++x) for (unsigned y = 0; y < 5; ++y) {
        auto* cell = grid->GetCell(x, y);
        if (!cell) return Check::Unattached;
        auto& data = cell->GetRuntimeData();
        RE::BSSpinLockGuard guard(data.spinLock);
        if (!cell->IsAttached() || data.worldSpace != world || !data.loadedData) return Check::Unattached;
        const auto* coords = cell->GetCoordinates();
        const auto* land = data.cellLand ? data.cellLand->loadedData : nullptr;
        if (!coords || !land) return Check::Land;
        if (!data.loadedData->refsFullyLoaded) {
            ++probe.pendingRefs;
            if (!ownership.Incoming(frameId, view, *center, {coords->cellX, coords->cellY})) return Check::Unattached;
            if (coords->landHideFlags.get() != RE::EXTERIOR_DATA::LandHideFlag::kNone) return Check::Unattached;
            probe.rooted = RootedQuadrants(data.loadedData->cell3D.get(), land->mesh, NativeLand);
            if (probe.rooted != 15) return Check::Unattached;
        }
        // The stored height array is relative to this CELL's bounding
        // box. A quadrant outside the frustum can have an identity or
        // stale scene transform. Read only the data under the cell lock.
        const auto range = land->heightExtents;
        if (!std::isfinite(range.x) || !std::isfinite(range.y) || range.x > range.y)
            return Check::Transform;
        const float origin = (range.x + range.y) * .5f;
        if (!boundary.AddCell({coords->cellX,coords->cellY}, land->heights, origin)) return Check::Duplicate;
        ++probe.cells;
    }
    if (!backend.PrepareTerrainBoundary(boundary, probe.error)) return Check::Boundary;
    return Check::Ready;
}
} // namespace

void Install() {
    auto& router = on_visible::Router();
    router.RegisterTerrainPredicate(&DistantLandPredicate, nullptr);
    const bool registration = on_visible::EnsureHookInstalled();
    terrainInstalled.store(registration, std::memory_order_release);
    spdlog::info("[VirtualTerrain] distant landscape visibility={} (unified slot 0x34)", registration);
}

bool Installed() noexcept {
    return terrainInstalled.load(std::memory_order_acquire) && on_visible::IsHookInstalled();
}

void Begin(std::uint64_t frame, RE::TESWorldSpace* world, RE::GridCellArray* grid,
           const RE::NiNode* root, IRuntimeNaniteBackend& backend, bool eligible) {
    auto& router = on_visible::Router();
    router.DisarmTerrain();
    ownership.Close();
    frameId = frame;
    Probe probe;
    auto check = Check::Off;
    const bool allowed = eligible && world && world->GetFormID() == 0x3cu && root && Installed();
    const Ownership::View view{root, allowed ? RE::Main::WorldRootCamera() : nullptr};
    if (allowed) check = Inspect(world, grid, backend, view, probe);
    const auto ready = check == Check::Ready ? std::optional{probe.center} : std::nullopt;
    const std::uint64_t curSuppressed = router.ChannelSuppressed(early_suppress::Channel::Terrain);
    const std::uint64_t count = curSuppressed - lastSuppressedTotal;
    lastSuppressedTotal = curSuppressed;
    landRoot.store(ready ? root : nullptr, std::memory_order_release);
    ownership.Begin(frame, view, ready, probe.pendingRefs != 0);
    if (ownership.OwnsCamera(view.camera)) {
        router.ArmTerrain(view.camera, on_visible::IsNonSquareViewport());
    } else {
        router.DisarmTerrain();
    }

    static Check previous = Check::Off;
    static std::optional<world::LandCoord> priorGrid;
    static unsigned priorPending{};
    const bool changed = previous != check || ready != priorGrid || priorPending != probe.pendingRefs;
    priorPending = probe.pendingRefs;
    previous = check;
    priorGrid = ready;
    if (changed || (frame % 180 == 0 && world)) {
        spdlog::info("[VirtualTerrain] frame={} check={} grid={},{} maxError={} cells={} previousSuppressed={} "
                     "pendingRefs={} rooted={}",
                     frame, unsigned(check), probe.center.first, probe.center.second, probe.error, probe.cells, count,
                     probe.pendingRefs, probe.rooted);
        if (changed) spdlog::default_logger()->flush();
    }
}

std::optional<world::LandCoord> Selected(std::uint64_t frame, const Acc* accumulator) noexcept {
    return ownership.Selected(frame, accumulator);
}

void End(Acc* accumulator, bool success) noexcept {
    on_visible::Router().DisarmTerrain();
    ownership.End(frameId, accumulator, success);
    landRoot.store(nullptr, std::memory_order_release);
}
void Close() noexcept {
    on_visible::Router().DisarmTerrain();
    ownership.Close();
    landRoot.store(nullptr, std::memory_order_release);
}
void Reset() noexcept {
    on_visible::Router().DisarmTerrain();
    ownership.Reset();
    landRoot.store(nullptr, std::memory_order_release);
    lastSuppressedTotal = on_visible::Router().ChannelSuppressed(early_suppress::Channel::Terrain);
}
} // namespace snan::skse::terrain
