#pragma once

#include "ActiveCellWhitelistCensus.h"
#include "viewer/ObjectPlacement.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace RE {
class BSGeometry;
class GridCellArray;
class TESWorldSpace;
template <class T>
class NiPointer;
} // namespace RE

namespace snan::skse {
class IRuntimeNaniteBackend;
} // namespace snan::skse

namespace snan::skse::whitelist {

struct Options {
    std::uint32_t scope{1u};   // 1 = primary static-opaque (mtn/rock/arch), 2 = all strict exterior statics
    bool allowEnvMap{true};    // allow kEnvMap / kProjectedUV (still blocks glow, emissive, parallax, TruePBR)
    std::uint32_t minRing{1u}; // minimum Chebyshev ring from center cell (0..2; default 1 preserves Ring-0 foreground shadows/textures)
    bool allowTwoSided{false}; // opt-in: allow opaque two-sided mountain/rock/cliff slabs (still blocks alpha-test/blend/foliage/decals)

    bool operator==(const Options&) const noexcept = default;
};

// Keep the index independent of engine headers. Callers supply the live form
// types, since a rigid-looking door or actor part is still engine-owned.
template<class Form>
constexpr bool IsStaticPlacement(Form reference, Form base, bool dynamic) noexcept {
    return reference == Form::Reference && base == Form::Static && !dynamic;
}

// Two-sided opt-in is strictly restricted to mountain/rock/cliff slabs (never architecture banners, leaves, or foliage).
inline bool CategoryAllowsTwoSided(whitelist_census::StaticCategory cat) noexcept {
    return cat == whitelist_census::StaticCategory::Mountain ||
           cat == whitelist_census::StaticCategory::RockCliff;
}

// Pure path/scope eligibility check (also unit-tested offline without Skyrim headers).
inline bool IsExcludedStaticModelPath(std::string_view path) noexcept {
    auto lowerEqAt = [&](std::size_t pos, std::string_view needle) noexcept {
        if (pos > path.size() || needle.size() > path.size() - pos) return false;
        for (std::size_t i = 0; i < needle.size(); ++i) {
            char ch = path[pos + i];
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
            if (ch == '/') ch = '\\';
            if (ch != needle[i]) return false;
        }
        return true;
    };
    auto contains = [&](std::string_view needle) noexcept {
        if (needle.empty() || needle.size() > path.size()) return false;
        for (std::size_t i = 0; i + needle.size() <= path.size(); ++i) {
            if (lowerEqAt(i, needle)) return true;
        }
        return false;
    };
    if (path.empty()) return true;
    if (contains("_lod") || contains("\\lod\\") || contains("anim") || contains("water") ||
        contains("waterfall") || contains("\\fx\\") || contains("effects\\") || contains("decal") ||
        contains("tree") || contains("grass") || contains("plant") || contains("shrub") ||
        contains("bush") || contains("flower") || contains("fern") || contains("kelp") ||
        contains("vine") || contains("moss") || contains("foliage") || contains("ivy") ||
        contains("leaf") || contains("leaves") || contains("banner") || contains("flag") ||
        contains("fire") || contains("flame") || contains("smoke") || contains("glow") ||
        contains("glass") || contains("window")) {
        return true;
    }
    return false;
}

inline bool ModelEligibleForScope(std::string_view path, std::uint32_t scope) noexcept {
    if (IsExcludedStaticModelPath(path)) return false;
    const auto cat = whitelist_census::ClassifyStaticCategory(path);
    if (scope <= 1u) {
        return whitelist_census::IsPrimaryTarget(cat);
    }
    return true;
}

inline bool CookedPlacementEligible(const viewer::CookedPlacementQuery& q, std::uint32_t disallowedMaterialFlags) noexcept {
    return q.status == viewer::CookedMatchStatus::Matched &&
           q.instanceCount > 0u &&
           (q.materialFlagsOr & disallowedMaterialFlags) == 0u;
}

struct ShapeEligibilityFlags {
    bool rigid{};
    bool skinned{};
    bool alphaBlend{};
    bool alphaTest{};
    bool decal{};
    bool twoSided{};
    bool nonLightingOrLod{};
    bool parallax{};
    bool truePbr{};
    bool vertexAlpha{};
    bool projectedSnow{};
    bool envMap{};
    bool glowOrActiveEmit{};
};

inline bool ShapeEligible(const ShapeEligibilityFlags& f, bool allowEnvMap,
                          bool allowTwoSided = false) noexcept {
    if (!f.rigid || f.skinned || f.alphaBlend || f.alphaTest || f.decal ||
        (!allowTwoSided && f.twoSided) ||
        f.nonLightingOrLod || f.parallax || f.truePbr || f.vertexAlpha || f.glowOrActiveEmit) {
        return false;
    }
    if (!allowEnvMap && (f.envMap || f.projectedSnow)) {
        return false;
    }
    return true;
}

struct BuildStats {
    std::uint32_t refsScanned{};
    std::uint32_t refsAdmitted{};
    std::uint32_t skyRefsAdmitted{};
    std::uint32_t shapesAdmitted{};
    std::uint32_t refsFadingIn{};
    std::uint32_t refsPendingNo3d{};
    std::uint32_t refsRejectedCooked{};
    std::uint32_t refsRejectedShape{};
    std::array<std::uint32_t, 5> refsByCat{};
    std::array<std::uint32_t, 4> refsByZone{}; // 0=r0, 1=r1, 2=r2, 3=sky
};

// Periodic admitted-only + pending validity cadence for UpdateActiveCellWhitelist():
// - Inspects ONLY admitted refs (~600) and pending fading/no-3D refs (never scans ~5,000 rejected refs),
//   catching script disables, moves, enable-parent flips, and fade-in / 3D-attach completion strictly
//   within <= 120 frames without render-thread full-grid stalls.
inline constexpr std::uint64_t ValidityPassIntervalFrames(std::uint32_t refsFadingIn,
                                                          bool builtEmpty = false) noexcept {
    if (refsFadingIn > 0u) return 60u;
    if (builtEmpty) return 90u;
    return 120u;
}

// currentFade also describes distance attenuation. A stationary node can stay
// below .99 indefinitely. Never admit on elapsed time alone or count duplicate
// probes of the same node in the same frame as independent observations.
struct FadeStability {
    std::uintptr_t root{};
    float value{};
    std::uint64_t lastSample{};
    unsigned samples{};
    std::vector<std::uintptr_t> sampledShapes;

    bool Ready(std::uintptr_t node, float fade, std::uint64_t frame,
               std::span<const std::uintptr_t> shapes) {
        if (!node || shapes.empty() || !(fade >= 0.f && fade <= 1.f)) {
            *this = {};
            return false;
        }
        if (fade >= .99f) {
            *this = {};
            return true;
        }
        // A plateau can be an offscreen pause. Once admitted, don't hand
        // back to a partly faded native model when the camera turns back.
        // The caller rechecks eligibility and supplies the sorted shape set.
        const bool same = node == root && frame >= lastSample && std::ranges::equal(sampledShapes, shapes);
        if (same && samples >= 3u) {
            lastSample = frame;
            return true;
        }
        if (!same || value != fade) {
            if (!same) sampledShapes.assign(shapes.begin(), shapes.end());
            root = node;
            value = fade;
            lastSample = frame;
            samples = 1u;
        } else if (frame - lastSample >= ValidityPassIntervalFrames(1u)) {
            lastSample = frame;
            ++samples;
        }
        return samples >= 3u;
    }
};

// Debounce window (in frames) for coalescing bursts of cell/object attach/load events and overflow rescans.
inline constexpr std::uint64_t kEventDebounceFrames = 15u;

// Retry backoff (in frames) after an unexpected Sync/Validate exception so persistent errors never spam every frame.
inline constexpr std::uint64_t kErrorBackoffFrames = 120u;

// Independent backoff state that survives ClearActiveCellWhitelist() zeroing cached world/scene state (M-1).
struct ErrorBackoff {
    std::uint64_t untilFrame{};
    std::uint32_t worldId{};
    std::uint64_t sceneGen{};
    Options opts{};

    void Arm(std::uint64_t frame, std::uint32_t wId, std::uint64_t sGen, const Options& o) noexcept {
        untilFrame = frame + kErrorBackoffFrames;
        worldId = wId;
        sceneGen = sGen;
        opts = o;
    }

    void Clear() noexcept {
        untilFrame = 0u;
        worldId = 0u;
        sceneGen = 0u;
        opts = {};
    }

    [[nodiscard]] bool ShouldSkip(std::uint64_t frame, std::uint32_t wId,
                                  std::uint64_t sGen, const Options& o) const noexcept {
        if (untilFrame == 0u || frame >= untilFrame) return false;
        return worldId == wId && sceneGen == sGen && opts == o;
    }
};

// ---------------------------------------------------------------------------
// Pure, unit-testable incremental per-cell whitelist index
// ---------------------------------------------------------------------------
struct CellKey {
    std::int32_t x{};
    std::int32_t y{};
    bool isSky{false};

    static constexpr CellKey Exterior(std::int32_t cx, std::int32_t cy) noexcept {
        return CellKey{cx, cy, false};
    }
    static constexpr CellKey Sky() noexcept {
        return CellKey{0, 0, true};
    }

    bool operator==(const CellKey&) const noexcept = default;
    bool operator<(const CellKey& o) const noexcept {
        // Exterior cells always sort BEFORE skyCell so exterior cell zone/dedup matches full Build() priority.
        if (isSky != o.isSky) return !isSky;
        if (x != o.x) return x < o.x;
        return y < o.y;
    }
};

struct CachedAdmittedRef {
    std::uint32_t formId{};
    std::uint32_t baseFormId{};
    std::array<float, 3> pos{};
    std::array<float, 3> rot{};
    float scale{1.0f};
    std::uint8_t category{};
    bool cookedAllowsTwoSided{false};
    std::uintptr_t rootPtr{}; // identity of NiAVObject* root when admitted (never dereferenced directly)
    std::vector<std::uintptr_t> shapePtrs; // sorted, unique BSGeometry* addresses
};

inline float WrappedAngleDelta(float a, float b) noexcept {
    constexpr float kTwoPi = 6.2831853071795864769f;
    constexpr float kPi = 3.14159265358979323846f;
    float d = std::fmod(a - b, kTwoPi);
    if (d > kPi) d -= kTwoPi;
    if (d < -kPi) d += kTwoPi;
    return std::abs(d);
}

inline bool TransformMatches(const CachedAdmittedRef& cached,
                             const std::array<float, 3>& pos,
                             const std::array<float, 3>& rot,
                             float scale) noexcept {
    if (!std::isfinite(pos[0]) || !std::isfinite(pos[1]) || !std::isfinite(pos[2]) ||
        !std::isfinite(rot[0]) || !std::isfinite(rot[1]) || !std::isfinite(rot[2]) ||
        !std::isfinite(scale)) {
        return false;
    }
    constexpr float kPosEps = 0.05f;
    constexpr float kRotEps = 1e-3f;
    constexpr float kScaleEps = 1e-3f;
    return std::abs(cached.pos[0] - pos[0]) <= kPosEps &&
           std::abs(cached.pos[1] - pos[1]) <= kPosEps &&
           std::abs(cached.pos[2] - pos[2]) <= kPosEps &&
           WrappedAngleDelta(cached.rot[0], rot[0]) <= kRotEps &&
           WrappedAngleDelta(cached.rot[1], rot[1]) <= kRotEps &&
           WrappedAngleDelta(cached.rot[2], rot[2]) <= kRotEps &&
           std::abs(cached.scale - scale) <= kScaleEps;
}

enum class RefEvalStatus : std::uint8_t {
    Admitted = 0,
    PendingFading,
    PendingNo3d,
    RejectedCooked,
    RejectedShape,
    RejectedExcluded,
};

// A script can return a live reference to the cooked transform without an
// attach event. Immutable asset rejections have to wait for a new scene.
constexpr RefEvalStatus CookedRejection(viewer::CookedMatchStatus status) noexcept {
    return status == viewer::CookedMatchStatus::TransformMismatch
        ? RefEvalStatus::PendingNo3d : RefEvalStatus::RejectedCooked;
}

struct RefEvalOutcome {
    RefEvalStatus status{RefEvalStatus::RejectedExcluded};
    CachedAdmittedRef admitted{};
    bool permanentlyDeleted{false};
};

enum class AdmittedValidity : std::uint8_t {
    ValidUnchanged = 0,
    ValidMetadataUpdated, // e.g., tiny nudge still matching cooked placement (updates cached pos/rot/scale, no snapshot churn)
    ValidShapesUpdated,   // rootPtr or shapePtrs changed (requires snapshot rebuild)
    EvictToPendingFading,
    EvictToPendingNo3d,
    EvictPermanent,
};

struct ActiveCellDesc {
    CellKey key{};
    std::uint32_t cellFormId{};
    std::uintptr_t cellPtr{};
    std::uint8_t zone{}; // 0=r0, 1=r1, 2=r2, 3=sky
};

struct CellScanResult {
    std::uint32_t refsScanned{};
    std::uint32_t refsRejectedCooked{};
    std::uint32_t refsRejectedShape{};
    std::vector<CachedAdmittedRef> admitted;
    std::vector<std::uint32_t> pendingFading;
    std::vector<std::uint32_t> pendingNo3d;
    // All FormIDs present in this exterior cell (admitted, pending, or rejected), used to mirror full Build()'s
    // exterior-first seenForms priority so Sky never shadows an exterior ref that is pending or rejected.
    std::vector<std::uint32_t> allSeenForms;
    bool pendingOverflowed{false};
    bool notReady{false}; // cell detached or lost refsFullyLoaded between descriptor collection and scan
};

struct DirtyEventBatch {
    struct RefEvent {
        std::uint32_t formId{};
        bool attachedOrLoaded{};
    };
    bool immediateFullRebuild{false}; // world/load/reset -> immediate full rebuild (no debounce)
    bool overflowRescanCells{false};  // event queue overflow -> debounced rescan of active cells
    std::vector<std::uint32_t> dirtyCellFormIds;
    std::vector<RefEvent> refEvents;

    [[nodiscard]] bool Empty() const noexcept {
        return !immediateFullRebuild && !overflowRescanCells && dirtyCellFormIds.empty() && refEvents.empty();
    }
};

// Thread-safe leaf-mutex event queue fed by SKSE cell/object event sinks (never holds Skyrim locks)
// and drained exclusively on the render thread in UpdateActiveCellWhitelist().
// Deduplicates ref events by FormID on enqueue and pre-reserves storage across drains so normal
// cell crossings (~2,000-4,000 events) neither overflow nor allocate on the hot path.
class DirtyEventQueue {
public:
    static constexpr std::size_t kMaxQueuedCellEvents = 128u;
    static constexpr std::size_t kMaxQueuedRefEvents = 8192u;

    DirtyEventQueue() {
        cellFormIds_.reserve(kMaxQueuedCellEvents);
        refStates_.reserve(kMaxQueuedRefEvents);
    }

    void MarkImmediateFullRebuild() noexcept {
        std::scoped_lock lock(mutex_);
        immediateFullRebuild_ = true;
        overflowRescanCells_ = false;
        cellFormIds_.clear();
        refStates_.clear();
        hasImmediateFull_.store(true, std::memory_order_release);
        hasOverflow_.store(false, std::memory_order_release);
        hasPending_.store(true, std::memory_order_release);
    }

    void MarkCellDirty(std::uint32_t cellFormId) noexcept {
        if (hasImmediateFull_.load(std::memory_order_acquire) ||
            hasOverflow_.load(std::memory_order_acquire)) {
            return;
        }
        try {
            std::scoped_lock lock(mutex_);
            if (immediateFullRebuild_ || overflowRescanCells_) return;
            if (cellFormId == 0u) {
                overflowRescanCells_ = true;
                cellFormIds_.clear();
                refStates_.clear();
                hasOverflow_.store(true, std::memory_order_release);
            } else if (std::find(cellFormIds_.begin(), cellFormIds_.end(), cellFormId) == cellFormIds_.end()) {
                if (cellFormIds_.size() >= kMaxQueuedCellEvents) {
                    overflowRescanCells_ = true;
                    cellFormIds_.clear();
                    refStates_.clear();
                    hasOverflow_.store(true, std::memory_order_release);
                } else {
                    cellFormIds_.push_back(cellFormId);
                }
            }
            hasPending_.store(true, std::memory_order_release);
        } catch (...) {
            hasOverflow_.store(true, std::memory_order_release);
            hasPending_.store(true, std::memory_order_release);
        }
    }

    void MarkRefEvent(std::uint32_t formId, bool attachedOrLoaded) noexcept {
        if (formId == 0u ||
            hasImmediateFull_.load(std::memory_order_acquire) ||
            hasOverflow_.load(std::memory_order_acquire)) {
            return;
        }
        try {
            std::scoped_lock lock(mutex_);
            if (immediateFullRebuild_ || overflowRescanCells_) return;
            const auto it = refStates_.find(formId);
            if (it != refStates_.end()) {
                it->second = attachedOrLoaded;
            } else if (refStates_.size() >= kMaxQueuedRefEvents) {
                overflowRescanCells_ = true;
                cellFormIds_.clear();
                refStates_.clear();
                hasOverflow_.store(true, std::memory_order_release);
            } else {
                refStates_.emplace(formId, attachedOrLoaded);
            }
            hasPending_.store(true, std::memory_order_release);
        } catch (...) {
            hasOverflow_.store(true, std::memory_order_release);
            hasPending_.store(true, std::memory_order_release);
        }
    }

    [[nodiscard]] bool HasPending() const noexcept {
        return hasPending_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool HasImmediateFullRebuild() const noexcept {
        return hasImmediateFull_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool HasOverflowRescan() const noexcept {
        return hasOverflow_.load(std::memory_order_acquire);
    }

    // The next draw must not keep suppressing old geometry through a rebind.
    // Keep debouncing unrelated streaming traffic.
    [[nodiscard]] bool TouchesPublished(std::span<const std::uint32_t> ids) {
        if (ids.empty() || !HasPending()) return false;
        std::scoped_lock lock(mutex_);
        return std::any_of(ids.begin(), ids.end(), [&](auto id) { return refStates_.contains(id); });
    }

    DirtyEventBatch Drain() {
        DirtyEventBatch out;
        if (!hasPending_.load(std::memory_order_acquire)) return out;
        std::scoped_lock lock(mutex_);
        out.immediateFullRebuild = immediateFullRebuild_;
        out.overflowRescanCells = overflowRescanCells_ || hasOverflow_.load(std::memory_order_acquire);
        out.dirtyCellFormIds.assign(cellFormIds_.begin(), cellFormIds_.end());
        out.refEvents.reserve(refStates_.size());
        for (const auto& [formId, state] : refStates_) {
            out.refEvents.push_back({formId, state});
        }
        // Keep bucket/vector capacity warm across drains to avoid per-crossing allocations.
        cellFormIds_.clear();
        refStates_.clear();
        immediateFullRebuild_ = false;
        overflowRescanCells_ = false;
        hasImmediateFull_.store(false, std::memory_order_release);
        hasOverflow_.store(false, std::memory_order_release);
        hasPending_.store(false, std::memory_order_release);
        return out;
    }

    void Clear() noexcept {
        if (!hasPending_.load(std::memory_order_acquire)) return;
        std::scoped_lock lock(mutex_);
        immediateFullRebuild_ = false;
        overflowRescanCells_ = false;
        cellFormIds_.clear();
        refStates_.clear();
        hasImmediateFull_.store(false, std::memory_order_release);
        hasOverflow_.store(false, std::memory_order_release);
        hasPending_.store(false, std::memory_order_release);
    }

private:
    std::mutex mutex_;
    bool immediateFullRebuild_{false};
    bool overflowRescanCells_{false};
    std::vector<std::uint32_t> cellFormIds_;
    std::unordered_map<std::uint32_t, bool> refStates_;
    std::atomic<bool> hasPending_{false};
    std::atomic<bool> hasImmediateFull_{false};
    std::atomic<bool> hasOverflow_{false};
};

enum class UpdateMode : std::uint8_t {
    None = 0,
    Full,
    Incremental,
    ValidityOnly,
};

struct UpdateReport {
    UpdateMode mode{UpdateMode::None};
    bool snapshotChanged{false};
    bool failed{false};
    std::uint32_t cellsScanned{};
    std::uint32_t cellsReused{};
    std::uint32_t cellsEvicted{};
    std::uint32_t singleRefEvents{};
    std::uint32_t validityCheckedAdmitted{};
    std::uint32_t validityCheckedPending{};
    std::uint32_t validityEvicted{};
    std::uint32_t validityPromoted{};
    std::uint32_t validityUpdatedShapes{};
};

struct AssembledSnapshot {
    std::vector<std::uintptr_t> sortedShapePtrs; // sorted, unique
    std::vector<std::uint32_t> formIds;          // sorted, unique
    BuildStats stats{};
};

class IncrementalWhitelistIndex {
public:
    static constexpr std::size_t kMaxPendingNo3dPerExteriorCell = 512u;
    static constexpr std::size_t kMaxPendingNo3dSkyCell = 2048u;
    static constexpr std::size_t kMaxDeferredDirtyCells = 64u;

    static constexpr std::size_t MaxPendingNo3dForKey(CellKey key) noexcept {
        return key.isSky ? kMaxPendingNo3dSkyCell : kMaxPendingNo3dPerExteriorCell;
    }

    struct CellBucket {
        CellKey key{};
        std::uint32_t cellFormId{};
        std::uintptr_t cellPtr{};
        std::uint8_t zone{};
        std::uint32_t refsScanned{};
        std::uint32_t refsRejectedCooked{};
        std::uint32_t refsRejectedShape{};
        bool pendingOverflowed{false};
        std::vector<CachedAdmittedRef> admitted;
        std::vector<std::uint32_t> pendingFading;
        std::vector<std::uint32_t> pendingNo3d;
        // Sorted unique FormIDs observed in this exterior bucket (empty for skyCell).
        std::vector<std::uint32_t> allSeenForms;
    };

    void Clear() noexcept {
        buckets_.clear();
        trackedForms_.clear();
        deferredDirtyCellIds_.clear();
        worldId_ = 0u;
        sceneGen_ = 0u;
        opts_ = {};
        largeRefMaxRadius_ = 0;
        center_.reset();
        spinExcluded_.clear();
        initialized_ = false;
    }

    [[nodiscard]] bool Initialized() const noexcept { return initialized_; }
    [[nodiscard]] std::size_t BucketCount() const noexcept { return buckets_.size(); }
    [[nodiscard]] bool TracksForm(std::uint32_t formId) const noexcept {
        return trackedForms_.find(formId) != trackedForms_.end();
    }
    [[nodiscard]] bool HasBucket(CellKey key) const noexcept {
        return buckets_.find(key) != buckets_.end();
    }
    [[nodiscard]] bool MatchesCell(CellKey key, std::uintptr_t cell) const noexcept {
        const auto it = buckets_.find(key);
        return cell && it != buckets_.end() && it->second.cellPtr == cell;
    }
    [[nodiscard]] bool HasOverflowedPendingBucket() const noexcept {
        for (const auto& [key, bucket] : buckets_) {
            if (bucket.pendingOverflowed) return true;
        }
        return false;
    }
    [[nodiscard]] std::optional<CellKey> FindExteriorKeyByCellFormId(std::uint32_t cellFormId) const noexcept {
        if (cellFormId == 0u) return std::nullopt;
        for (const auto& [key, bucket] : buckets_) {
            if (!key.isSky && bucket.cellFormId == cellFormId) return key;
        }
        return std::nullopt;
    }
    [[nodiscard]] bool BucketContainsForm(CellKey key, std::uint32_t formId) const noexcept {
        const auto it = buckets_.find(key);
        if (it == buckets_.end()) return false;
        const auto& b = it->second;
        for (const auto& r : b.admitted) {
            if (r.formId == formId) return true;
        }
        return std::find(b.pendingFading.begin(), b.pendingFading.end(), formId) != b.pendingFading.end() ||
               std::find(b.pendingNo3d.begin(), b.pendingNo3d.end(), formId) != b.pendingNo3d.end();
    }

    // Cheap topology check: compares active ready cell metadata (<= 26 entries) against cached buckets
    // (plus any deferred dirty cell IDs or pending-cap overflows) without reading any cell references.
    [[nodiscard]] bool HasActiveCellMismatch(std::span<const ActiveCellDesc> activeCells) const noexcept {
        if (!initialized_) return true;
        if (activeCells.size() != buckets_.size()) return true;
        for (const auto& desc : activeCells) {
            const auto it = buckets_.find(desc.key);
            if (it == buckets_.end()) return true;
            if (it->second.cellFormId != desc.cellFormId ||
                it->second.cellPtr != desc.cellPtr ||
                it->second.zone != desc.zone ||
                it->second.pendingOverflowed) {
                return true;
            }
            if (desc.cellFormId != 0u &&
                deferredDirtyCellIds_.find(desc.cellFormId) != deferredDirtyCellIds_.end()) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool NeedsFullRebuild(std::uint32_t worldId, std::uint64_t sceneGen,
                                        const Options& opts, int largeRefMaxRadius,
                                        std::span<const std::uint32_t> spinExcluded) const noexcept {
        if (!initialized_) return true;
        if (worldId_ != worldId || sceneGen_ != sceneGen || opts_ != opts ||
            largeRefMaxRadius_ != largeRefMaxRadius) {
            return true;
        }
        if (spinExcluded_.size() != spinExcluded.size()) return true;
        return !std::equal(spinExcluded_.begin(), spinExcluded_.end(), spinExcluded.begin());
    }

    template <class ScanCellFn, class EvalSingleRefFn, class ResolveRefBucketFn>
    UpdateReport SyncActiveCells(std::uint32_t worldId, std::uint64_t sceneGen, const Options& opts,
                                 std::pair<int, int> center, int largeRefMaxRadius,
                                 std::span<const std::uint32_t> spinExcluded,
                                 std::span<const ActiveCellDesc> activeCells, const DirtyEventBatch& events,
                                 bool forceFull, ScanCellFn&& scanCell, EvalSingleRefFn&& evalSingleRef,
                                 ResolveRefBucketFn&& resolveRefBucket) {
        UpdateReport report{};
        const bool doFull = forceFull || events.immediateFullRebuild ||
                            NeedsFullRebuild(worldId, sceneGen, opts, largeRefMaxRadius, spinExcluded);
        const bool centerChanged = !center_.has_value() || *center_ != center;

        if (doFull) {
            report.mode = UpdateMode::Full;
            report.cellsEvicted = static_cast<std::uint32_t>(buckets_.size());
            buckets_.clear();
            trackedForms_.clear();
            deferredDirtyCellIds_.clear();
            worldId_ = worldId;
            sceneGen_ = sceneGen;
            opts_ = opts;
            largeRefMaxRadius_ = largeRefMaxRadius;
            center_ = center;
            spinExcluded_.assign(spinExcluded.begin(), spinExcluded.end());
            initialized_ = true;

            for (const auto& desc : activeCells) {
                auto scan = scanCell(desc);
                if (scan.notReady) continue;
                CellBucket bucket{};
                bucket.key = desc.key;
                bucket.cellFormId = desc.cellFormId;
                bucket.cellPtr = desc.cellPtr;
                bucket.zone = desc.zone;
                ApplyScanResult(bucket, std::move(scan));
                buckets_.emplace(desc.key, std::move(bucket));
                ++report.cellsScanned;
            }
            PurgeExteriorFormsFromSky();
            RebuildTrackedForms();
            report.snapshotChanged = true;
            return report;
        }

        report.mode = UpdateMode::Incremental;
        center_ = center;

        // Build lookup map of currently active ready cells.
        std::map<CellKey, ActiveCellDesc> activeMap;
        for (const auto& desc : activeCells) {
            activeMap[desc.key] = desc;
        }

        // 1. Evict buckets that left the active set or whose cell identity changed.
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            const auto found = activeMap.find(it->first);
            if (found == activeMap.end() ||
                found->second.cellFormId != it->second.cellFormId ||
                found->second.cellPtr != it->second.cellPtr) {
                it = buckets_.erase(it);
                ++report.cellsEvicted;
                report.snapshotChanged = true;
            } else {
                ++it;
            }
        }

        // 2. Collect explicit dirty cell IDs + previously deferred cell IDs (for cells that were not ready yet).
        std::unordered_set<std::uint32_t> dirtyCellIds(events.dirtyCellFormIds.begin(),
                                                       events.dirtyCellFormIds.end());
        for (const std::uint32_t id : deferredDirtyCellIds_) {
            dirtyCellIds.insert(id);
        }
        std::set<CellKey> scannedKeys;
        std::unordered_set<std::uint32_t> matchedDirtyIds;

        for (const auto& [key, desc] : activeMap) {
            auto it = buckets_.find(key);
            const bool isNew = (it == buckets_.end());
            const bool explicitDirty =
                desc.cellFormId != 0u && dirtyCellIds.find(desc.cellFormId) != dirtyCellIds.end();
            const bool skyRadiusChanged = key.isSky && (centerChanged || report.cellsEvicted > 0u);
            const bool overflowedBucket = (!isNew && it->second.pendingOverflowed);
            const bool rescanAll = events.overflowRescanCells;
            if (explicitDirty) {
                matchedDirtyIds.insert(desc.cellFormId);
            }
            if (isNew || explicitDirty || skyRadiusChanged || overflowedBucket || rescanAll) {
                auto scan = scanCell(desc);
                if (scan.notReady) {
                    if (it != buckets_.end()) {
                        buckets_.erase(it);
                        ++report.cellsEvicted;
                        report.snapshotChanged = true;
                    }
                    continue;
                }
                CellBucket bucket{};
                bucket.key = desc.key;
                bucket.cellFormId = desc.cellFormId;
                bucket.cellPtr = desc.cellPtr;
                bucket.zone = desc.zone;
                ApplyScanResult(bucket, std::move(scan));
                buckets_[key] = std::move(bucket);
                scannedKeys.insert(key);
                ++report.cellsScanned;
                report.snapshotChanged = true;
            } else {
                if (it->second.zone != desc.zone) {
                    it->second.zone = desc.zone;
                    report.snapshotChanged = true;
                }
                ++report.cellsReused;
            }
        }

        // Keep undelivered dirty cell IDs until those cells become ready (bounded; cleared on overflow rescan).
        if (events.overflowRescanCells) {
            deferredDirtyCellIds_.clear();
        } else {
            for (const std::uint32_t id : matchedDirtyIds) {
                deferredDirtyCellIds_.erase(id);
            }
            for (const std::uint32_t id : events.dirtyCellFormIds) {
                if (id != 0u && matchedDirtyIds.find(id) == matchedDirtyIds.end()) {
                    if (deferredDirtyCellIds_.size() < kMaxDeferredDirtyCells) {
                        deferredDirtyCellIds_.insert(id);
                    }
                }
            }
        }

        // If any exterior cell was scanned (and Sky wasn't), purge exterior forms from Sky immediately (M1),
        // and refresh trackedForms_ before step 3 so ref-event O(1) TracksForm checks are never stale (LOW 1).
        if (!scannedKeys.empty()) {
            PurgeExteriorFormsFromSky();
        }
        if (!scannedKeys.empty() || report.cellsEvicted > 0u) {
            RebuildTrackedForms();
        }

        // 3. Apply individual ref attach/detach/load/unload events without rescanning unchanged cells.
        bool trackedDirty = false;
        if (!events.refEvents.empty() && !events.overflowRescanCells) {
            // Keep the latest state for each formId while preserving deterministic evaluation order.
            std::unordered_map<std::uint32_t, bool> latestState;
            latestState.reserve(events.refEvents.size());
            std::vector<std::uint32_t> uniqueForms;
            uniqueForms.reserve(events.refEvents.size());
            for (const auto& ev : events.refEvents) {
                if (ev.formId == 0u) continue;
                auto [it, inserted] = latestState.emplace(ev.formId, ev.attachedOrLoaded);
                if (inserted) {
                    uniqueForms.push_back(ev.formId);
                } else {
                    it->second = ev.attachedOrLoaded;
                }
            }

            for (const std::uint32_t formId : uniqueForms) {
                const auto targetKey = latestState[formId] ? resolveRefBucket(formId) : std::nullopt;
                if (!targetKey) {
                    // Detach/unload: O(1) skip for the ~5,000 untracked/rejected refs.
                    if (!TracksForm(formId)) continue;
                    ++report.singleRefEvents;
                    for (auto& [key, bucket] : buckets_) {
                        if (scannedKeys.find(key) != scannedKeys.end()) continue;
                        bool anyRemoved = false;
                        if (RemoveFormFromBucket(bucket, formId, /*moveAdmittedToPendingNo3d=*/true, &anyRemoved)) {
                            report.snapshotChanged = true;
                        }
                        if (anyRemoved) trackedDirty = true;
                    }
                    continue;
                }

                // Attach/load: resolve owning active bucket without scanning any cell.
                const bool targetWasScanned = (scannedKeys.find(*targetKey) != scannedKeys.end());
                const bool isTracked = TracksForm(formId);

                // M1 + LOW 1: Purge stale copies in other buckets ONLY when formId is actually tracked
                // (avoids linear bucket scans on untracked streaming refs during cell crossings).
                if (isTracked) {
                    for (auto& [otherKey, otherBucket] : buckets_) {
                        if (otherKey == *targetKey) continue;
                        bool anyRemoved = false;
                        if (RemoveFormFromBucket(otherBucket, formId, /*moveAdmittedToPendingNo3d=*/false, &anyRemoved)) {
                            report.snapshotChanged = true;
                        }
                        if (!otherKey.isSky && EraseSorted(otherBucket.allSeenForms, formId)) {
                            anyRemoved = true;
                        }
                        if (anyRemoved) trackedDirty = true;
                    }
                }

                if (targetWasScanned) continue;
                const auto bIt = buckets_.find(*targetKey);
                if (bIt == buckets_.end()) continue;
                if (!targetKey->isSky) {
                    InsertSortedUnique(bIt->second.allSeenForms, formId);
                }

                ++report.singleRefEvents;
                const RefEvalOutcome outcome = evalSingleRef(*targetKey, formId);
                bool anyTrackedChange = false;
                if (ApplySingleRefOutcome(bIt->second, formId, outcome, &anyTrackedChange)) {
                    report.snapshotChanged = true;
                }
                if (anyTrackedChange) trackedDirty = true;
            }
        }

        if (trackedDirty) {
            RebuildTrackedForms();
        }
        return report;
    }

    template <class ValidateAdmittedFn, class EvalPendingFn>
    UpdateReport RunValidityPass(ValidateAdmittedFn&& validateAdmitted, EvalPendingFn&& evalPending) {
        UpdateReport report{};
        report.mode = UpdateMode::ValidityOnly;
        if (!initialized_) return report;

        bool trackedDirty = false;
        for (auto& [key, bucket] : buckets_) {
            const std::size_t pendingCap = MaxPendingNo3dForKey(key);
            // Snapshot pending lists BEFORE validating admitted refs so refs evicted in step 1
            // are not redundantly re-probed in step 2 of the exact same pass.
            std::vector<std::uint32_t> fadingSnapshot = std::move(bucket.pendingFading);
            std::vector<std::uint32_t> no3dSnapshot = std::move(bucket.pendingNo3d);
            bucket.pendingFading.clear();
            bucket.pendingNo3d.clear();
            std::vector<std::uint32_t> newlyFading;
            std::vector<std::uint32_t> newlyNo3d;

            // 1. Validate ONLY admitted refs in this bucket (never walks rejected refs!).
            std::size_t writeIdx = 0u;
            for (std::size_t i = 0u; i < bucket.admitted.size(); ++i) {
                auto& entry = bucket.admitted[i];
                ++report.validityCheckedAdmitted;
                CachedAdmittedRef updated{};
                const AdmittedValidity status = validateAdmitted(key, entry, updated);
                if (status == AdmittedValidity::ValidUnchanged) {
                    if (writeIdx != i) bucket.admitted[writeIdx] = std::move(entry);
                    ++writeIdx;
                } else if (status == AdmittedValidity::ValidMetadataUpdated) {
                    entry.pos = updated.pos;
                    entry.rot = updated.rot;
                    entry.scale = updated.scale;
                    if (writeIdx != i) bucket.admitted[writeIdx] = std::move(entry);
                    ++writeIdx;
                } else if (status == AdmittedValidity::ValidShapesUpdated) {
                    NormalizeShapePtrs(updated.shapePtrs);
                    bucket.admitted[writeIdx] = std::move(updated);
                    ++writeIdx;
                    ++report.validityUpdatedShapes;
                    report.snapshotChanged = true;
                } else {
                    const std::uint32_t evictedId = entry.formId;
                    if (status == AdmittedValidity::EvictToPendingFading) {
                        PushUnique(newlyFading, evictedId);
                    } else if (status == AdmittedValidity::EvictToPendingNo3d) {
                        PushUnique(newlyNo3d, evictedId);
                    }
                    ++report.validityEvicted;
                    report.snapshotChanged = true;
                    trackedDirty = true;
                }
            }
            bucket.admitted.resize(writeIdx);

            // 2. Re-probe pre-existing pending fading & pending no-3D refs to promote newly ready ones.
            auto processPending = [&](const std::vector<std::uint32_t>& pending) {
                for (const std::uint32_t formId : pending) {
                    if (BucketHasAdmitted(bucket, formId)) {
                        trackedDirty = true;
                        continue;
                    }
                    ++report.validityCheckedPending;
                    RefEvalOutcome outcome = evalPending(key, formId);
                    if (outcome.status == RefEvalStatus::Admitted && !outcome.admitted.shapePtrs.empty()) {
                        NormalizeShapePtrs(outcome.admitted.shapePtrs);
                        bucket.admitted.push_back(std::move(outcome.admitted));
                        ++report.validityPromoted;
                        report.snapshotChanged = true;
                        trackedDirty = true;
                    } else if (outcome.status == RefEvalStatus::PendingFading) {
                        PushUnique(bucket.pendingFading, formId);
                    } else if (outcome.status == RefEvalStatus::PendingNo3d && !outcome.permanentlyDeleted) {
                        if (bucket.pendingNo3d.size() < pendingCap) {
                            PushUnique(bucket.pendingNo3d, formId);
                        } else {
                            bucket.pendingOverflowed = true;
                        }
                    } else {
                        if (outcome.status == RefEvalStatus::RejectedCooked) {
                            ++bucket.refsRejectedCooked;
                        } else if (outcome.status == RefEvalStatus::RejectedShape) {
                            ++bucket.refsRejectedShape;
                        }
                        trackedDirty = true;
                    }
                }
            };

            processPending(fadingSnapshot);
            processPending(no3dSnapshot);
            for (const auto id : newlyFading) {
                if (!BucketHasAdmitted(bucket, id)) PushUnique(bucket.pendingFading, id);
            }
            for (const auto id : newlyNo3d) {
                if (!BucketHasAdmitted(bucket, id)) {
                    if (bucket.pendingNo3d.size() < pendingCap) {
                        PushUnique(bucket.pendingNo3d, id);
                    } else {
                        bucket.pendingOverflowed = true;
                    }
                }
            }
        }

        if (trackedDirty || report.snapshotChanged) {
            RebuildTrackedForms();
        }
        return report;
    }

    // Deterministic flat snapshot assembly across all active buckets (exterior cells sorted first, skyCell last).
    // Mirrors full Build()'s global seenForms priority: any formId seen in an exterior cell (admitted, pending,
    // or rejected) takes precedence over a duplicate copy in Sky.
    [[nodiscard]] AssembledSnapshot Assemble() const {
        AssembledSnapshot out{};
        std::unordered_set<std::uint32_t> seenForms;
        std::unordered_set<std::uintptr_t> seenShapes;
        std::unordered_set<std::uint32_t> seenPendingFading;
        std::unordered_set<std::uint32_t> seenPendingNo3d;

        for (const auto& [key, bucket] : buckets_) {
            out.stats.refsScanned += bucket.refsScanned;
            out.stats.refsRejectedCooked += bucket.refsRejectedCooked;
            out.stats.refsRejectedShape += bucket.refsRejectedShape;

            // Mark exterior pending/rejected forms AFTER processing this exterior bucket's own admitted/pending
            // so exterior cells ALWAYS shadow duplicates in Sky (which sorts strictly last).
            for (const auto& ref : bucket.admitted) {
                if (!ref.formId || !seenForms.insert(ref.formId).second) continue;
                std::uint32_t addedShapes = 0u;
                for (const std::uintptr_t ptr : ref.shapePtrs) {
                    if (ptr != 0u && seenShapes.insert(ptr).second) {
                        out.sortedShapePtrs.push_back(ptr);
                        ++addedShapes;
                    }
                }
                if (addedShapes == 0u) continue;
                out.formIds.push_back(ref.formId);
                ++out.stats.refsAdmitted;
                if (bucket.zone == 3u) ++out.stats.skyRefsAdmitted;
                out.stats.shapesAdmitted += addedShapes;
                if (ref.category < out.stats.refsByCat.size()) {
                    ++out.stats.refsByCat[ref.category];
                }
                if (bucket.zone < out.stats.refsByZone.size()) {
                    ++out.stats.refsByZone[bucket.zone];
                }
            }
            for (const std::uint32_t id : bucket.pendingFading) {
                if (id != 0u && seenForms.find(id) == seenForms.end() && seenPendingFading.insert(id).second) {
                    ++out.stats.refsFadingIn;
                }
            }
            for (const std::uint32_t id : bucket.pendingNo3d) {
                if (id != 0u && seenForms.find(id) == seenForms.end() &&
                    seenPendingFading.find(id) == seenPendingFading.end() &&
                    seenPendingNo3d.insert(id).second) {
                    ++out.stats.refsPendingNo3d;
                }
            }
            if (!key.isSky) {
                for (const std::uint32_t id : bucket.allSeenForms) {
                    if (id != 0u) seenForms.insert(id);
                }
                for (const std::uint32_t id : bucket.pendingFading) {
                    if (id != 0u) seenForms.insert(id);
                }
                for (const std::uint32_t id : bucket.pendingNo3d) {
                    if (id != 0u) seenForms.insert(id);
                }
            }
        }

        std::sort(out.formIds.begin(), out.formIds.end());
        std::sort(out.sortedShapePtrs.begin(), out.sortedShapePtrs.end());
        return out;
    }

    template <class Fn>
    void ForEachCachedShapePtr(Fn&& fn) const {
        for (const auto& [key, bucket] : buckets_) {
            for (const auto& ref : bucket.admitted) {
                for (const std::uintptr_t ptr : ref.shapePtrs) {
                    if (ptr != 0u) fn(ptr);
                }
            }
        }
    }

    [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> CountPending() const {
        std::unordered_set<std::uint32_t> seenForms;
        std::unordered_set<std::uint32_t> seenFading;
        std::unordered_set<std::uint32_t> seenNo3d;
        for (const auto& [key, bucket] : buckets_) {
            for (const auto& r : bucket.admitted) {
                if (r.formId != 0u) seenForms.insert(r.formId);
            }
            for (const auto id : bucket.pendingFading) {
                if (id != 0u && seenForms.find(id) == seenForms.end()) seenFading.insert(id);
            }
            for (const auto id : bucket.pendingNo3d) {
                if (id != 0u && seenForms.find(id) == seenForms.end() &&
                    seenFading.find(id) == seenFading.end()) {
                    seenNo3d.insert(id);
                }
            }
            if (!key.isSky) {
                for (const auto id : bucket.allSeenForms) {
                    if (id != 0u) seenForms.insert(id);
                }
                for (const auto id : bucket.pendingFading) {
                    if (id != 0u) seenForms.insert(id);
                }
                for (const auto id : bucket.pendingNo3d) {
                    if (id != 0u) seenForms.insert(id);
                }
            }
        }
        return {static_cast<std::uint32_t>(seenFading.size()), static_cast<std::uint32_t>(seenNo3d.size())};
    }

private:
    static void NormalizeShapePtrs(std::vector<std::uintptr_t>& ptrs) {
        std::sort(ptrs.begin(), ptrs.end());
        ptrs.erase(std::unique(ptrs.begin(), ptrs.end()), ptrs.end());
    }

    static void NormalizeIds(std::vector<std::uint32_t>& ids) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }

    static void InsertSortedUnique(std::vector<std::uint32_t>& sorted, std::uint32_t id) {
        if (id == 0u) return;
        const auto it = std::lower_bound(sorted.begin(), sorted.end(), id);
        if (it == sorted.end() || *it != id) {
            sorted.insert(it, id);
        }
    }

    static bool EraseSorted(std::vector<std::uint32_t>& sorted, std::uint32_t id) {
        const auto it = std::lower_bound(sorted.begin(), sorted.end(), id);
        if (it != sorted.end() && *it == id) {
            sorted.erase(it);
            return true;
        }
        return false;
    }

    static void PushUnique(std::vector<std::uint32_t>& vec, std::uint32_t id) {
        if (id != 0u && std::find(vec.begin(), vec.end(), id) == vec.end()) {
            vec.push_back(id);
        }
    }

    static void EraseValue(std::vector<std::uint32_t>& vec, std::uint32_t id) {
        vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
    }

    static bool BucketHasAdmitted(const CellBucket& bucket, std::uint32_t formId) noexcept {
        for (const auto& r : bucket.admitted) {
            if (r.formId == formId) return true;
        }
        return false;
    }

    static void ApplyScanResult(CellBucket& bucket, CellScanResult&& scan) {
        bucket.refsScanned = scan.refsScanned;
        bucket.refsRejectedCooked = scan.refsRejectedCooked;
        bucket.refsRejectedShape = scan.refsRejectedShape;
        bucket.pendingOverflowed = scan.pendingOverflowed;
        bucket.admitted = std::move(scan.admitted);
        for (auto& r : bucket.admitted) {
            NormalizeShapePtrs(r.shapePtrs);
        }
        bucket.pendingFading = std::move(scan.pendingFading);
        bucket.pendingNo3d = std::move(scan.pendingNo3d);
        const std::size_t cap = MaxPendingNo3dForKey(bucket.key);
        if (bucket.pendingNo3d.size() > cap) {
            bucket.pendingNo3d.resize(cap);
            bucket.pendingOverflowed = true;
        }
        if (!bucket.key.isSky) {
            bucket.allSeenForms = std::move(scan.allSeenForms);
            for (const auto& r : bucket.admitted) {
                if (r.formId != 0u) bucket.allSeenForms.push_back(r.formId);
            }
            for (const auto id : bucket.pendingFading) {
                if (id != 0u) bucket.allSeenForms.push_back(id);
            }
            for (const auto id : bucket.pendingNo3d) {
                if (id != 0u) bucket.allSeenForms.push_back(id);
            }
            NormalizeIds(bucket.allSeenForms);
        } else {
            bucket.allSeenForms.clear();
        }
    }

    void PurgeExteriorFormsFromSky() {
        const auto skyIt = buckets_.find(CellKey::Sky());
        if (skyIt == buckets_.end()) return;
        auto& sky = skyIt->second;
        if (sky.admitted.empty() && sky.pendingFading.empty() && sky.pendingNo3d.empty()) return;

        std::unordered_set<std::uint32_t> extForms;
        for (const auto& [key, bucket] : buckets_) {
            if (key.isSky) continue;
            for (const auto id : bucket.allSeenForms) extForms.insert(id);
            for (const auto& r : bucket.admitted) extForms.insert(r.formId);
            for (const auto id : bucket.pendingFading) extForms.insert(id);
            for (const auto id : bucket.pendingNo3d) extForms.insert(id);
        }
        if (extForms.empty()) return;

        sky.admitted.erase(
            std::remove_if(sky.admitted.begin(), sky.admitted.end(),
                           [&](const CachedAdmittedRef& r) { return extForms.find(r.formId) != extForms.end(); }),
            sky.admitted.end());
        sky.pendingFading.erase(
            std::remove_if(sky.pendingFading.begin(), sky.pendingFading.end(),
                           [&](std::uint32_t id) { return extForms.find(id) != extForms.end(); }),
            sky.pendingFading.end());
        sky.pendingNo3d.erase(
            std::remove_if(sky.pendingNo3d.begin(), sky.pendingNo3d.end(),
                           [&](std::uint32_t id) { return extForms.find(id) != extForms.end(); }),
            sky.pendingNo3d.end());
    }

    static bool RemoveFormFromBucket(CellBucket& bucket, std::uint32_t formId,
                                     bool moveAdmittedToPendingNo3d, bool* outAnyRemoved = nullptr) {
        bool removedAdmitted = false;
        for (auto it = bucket.admitted.begin(); it != bucket.admitted.end(); ++it) {
            if (it->formId == formId) {
                bucket.admitted.erase(it);
                removedAdmitted = true;
                break;
            }
        }
        const std::size_t prevFading = bucket.pendingFading.size();
        const std::size_t prevNo3d = bucket.pendingNo3d.size();
        EraseValue(bucket.pendingFading, formId);
        if (removedAdmitted || (moveAdmittedToPendingNo3d && prevFading != bucket.pendingFading.size())) {
            const std::size_t cap = MaxPendingNo3dForKey(bucket.key);
            if (moveAdmittedToPendingNo3d) {
                if (bucket.pendingNo3d.size() < cap) {
                    PushUnique(bucket.pendingNo3d, formId);
                } else {
                    bucket.pendingOverflowed = true;
                }
            }
            if (outAnyRemoved) *outAnyRemoved = true;
            return removedAdmitted;
        }
        if (!moveAdmittedToPendingNo3d) EraseValue(bucket.pendingNo3d, formId);
        if (outAnyRemoved) {
            *outAnyRemoved = (bucket.pendingFading.size() != prevFading) || (bucket.pendingNo3d.size() != prevNo3d);
        }
        return false;
    }

    static bool ApplySingleRefOutcome(CellBucket& bucket, std::uint32_t formId, RefEvalOutcome outcome,
                                      bool* outTrackedChanged = nullptr) {
        const bool wasAdmitted = BucketHasAdmitted(bucket, formId);
        const std::size_t cap = MaxPendingNo3dForKey(bucket.key);
        if (outcome.status == RefEvalStatus::Admitted && !outcome.admitted.shapePtrs.empty()) {
            NormalizeShapePtrs(outcome.admitted.shapePtrs);
            EraseValue(bucket.pendingFading, formId);
            EraseValue(bucket.pendingNo3d, formId);
            for (auto& existing : bucket.admitted) {
                if (existing.formId == formId) {
                    const bool changed = (existing.rootPtr != outcome.admitted.rootPtr) ||
                                         (existing.shapePtrs != outcome.admitted.shapePtrs) ||
                                         (existing.category != outcome.admitted.category);
                    existing = std::move(outcome.admitted);
                    if (outTrackedChanged) *outTrackedChanged = true;
                    return changed;
                }
            }
            bucket.admitted.push_back(std::move(outcome.admitted));
            if (outTrackedChanged) *outTrackedChanged = true;
            return true;
        }

        bool anyRemoved = false;
        const bool removed = RemoveFormFromBucket(bucket, formId, /*moveAdmittedToPendingNo3d=*/false, &anyRemoved);
        if (outcome.status == RefEvalStatus::PendingFading) {
            PushUnique(bucket.pendingFading, formId);
            if (outTrackedChanged) *outTrackedChanged = true;
        } else if (outcome.status == RefEvalStatus::PendingNo3d && !outcome.permanentlyDeleted) {
            if (bucket.pendingNo3d.size() < cap) {
                PushUnique(bucket.pendingNo3d, formId);
                if (outTrackedChanged) *outTrackedChanged = true;
            } else {
                bucket.pendingOverflowed = true;
            }
        } else if (anyRemoved) {
            if (outTrackedChanged) *outTrackedChanged = true;
        }
        return removed || wasAdmitted;
    }

    void RebuildTrackedForms() {
        trackedForms_.clear();
        for (const auto& [key, bucket] : buckets_) {
            for (const auto& r : bucket.admitted) {
                if (r.formId != 0u) trackedForms_.insert(r.formId);
            }
            for (const auto id : bucket.pendingFading) {
                if (id != 0u) trackedForms_.insert(id);
            }
            for (const auto id : bucket.pendingNo3d) {
                if (id != 0u) trackedForms_.insert(id);
            }
        }
    }

    std::map<CellKey, CellBucket> buckets_;
    std::unordered_set<std::uint32_t> trackedForms_;
    std::unordered_set<std::uint32_t> deferredDirtyCellIds_;
    std::uint32_t worldId_{};
    std::uint64_t sceneGen_{};
    Options opts_{};
    int largeRefMaxRadius_{};
    std::optional<std::pair<int, int>> center_;
    std::vector<std::uint32_t> spinExcluded_;
    bool initialized_{false};
};

// Note: uses forward-declared RE::NiPointer<RE::BSGeometry> in the concrete BuildResult defined in
// ActiveCellWhitelist.cpp / via callback so this header stays light and unit-testable without CommonLibSSE.
struct CollectedWhitelist {
    std::unordered_set<const RE::BSGeometry*> shapes;
    std::vector<std::uint32_t> formIds; // sorted, unique
    BuildStats stats{};
};

using PinShapeFn = void (*)(void* user, RE::BSGeometry* shape);

// Strict fail-closed whole-reference active-cell whitelist builder (full scan).
// Copies NiPointer<TESObjectREFR> out under each cell spinLock before inspecting 3D/backend (deadlock-free).
// Every visible child geometry of an admitted reference MUST pass all opaque/rigid/shader checks; otherwise
// the entire reference fails closed to native Skyrim rendering.
CollectedWhitelist Build(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                         const IRuntimeNaniteBackend& backend, const Options& opts,
                         int largeRefMaxRadius, std::span<const std::uint32_t> excludedFormIds,
                         PinShapeFn pinShape, void* pinUser) noexcept;

// Stateful Skyrim incremental per-cell whitelist session wrapping IncrementalWhitelistIndex + explicit
// BSGeometry* pin retention (zero persistent TESObjectREFR refcounts held across frames).
class IncrementalSession {
public:
    IncrementalSession();
    ~IncrementalSession();
    IncrementalSession(const IncrementalSession&) = delete;
    IncrementalSession& operator=(const IncrementalSession&) = delete;

    void Clear() noexcept;
    [[nodiscard]] bool Initialized() const noexcept;
    [[nodiscard]] std::size_t BucketCount() const noexcept;
    [[nodiscard]] BuildStats CurrentStats() const noexcept;

    // Cheap topology readiness check (reads <= 26 cell headers, zero ref iteration): returns true if any
    // active grid cell became attached/refsFullyLoaded, detached, changed identity, or overflowed pending.
    [[nodiscard]] bool HasGridTopologyMismatch(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                                               const Options& opts) const noexcept;

    // Synchronizes active grid cells & dirty events incrementally (or full rebuild on world/opts/sceneGen/spin/radius
    // change or explicit immediate rebuild). Populates outCollected ONLY when report.snapshotChanged is true.
    UpdateReport Sync(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                      const IRuntimeNaniteBackend& backend, const Options& opts,
                      std::uint64_t sceneGen, int largeRefMaxRadius,
                      std::span<const std::uint32_t> excludedFormIds,
                      const DirtyEventBatch& events, bool forceFull, std::uint64_t frame,
                      PinShapeFn pinShape, void* pinUser,
                      CollectedWhitelist& outCollected) noexcept;

    // Runs the cheap admitted-only + pending validity pass (never acquires cell spinLocks or scans rejected refs).
    // Populates outCollected ONLY when report.snapshotChanged is true.
    UpdateReport ValidateAdmitted(RE::TESWorldSpace& world, const IRuntimeNaniteBackend& backend,
                                  const Options& opts, std::span<const std::uint32_t> excludedFormIds, std::uint64_t frame,
                                  PinShapeFn pinShape, void* pinUser,
                                  CollectedWhitelist& outCollected) noexcept;

private:
    struct Impl;
    Impl* impl_{nullptr};
};

} // namespace snan::skse::whitelist
