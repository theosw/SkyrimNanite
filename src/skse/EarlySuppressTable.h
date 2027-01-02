#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace snan::skse::early_suppress {

// Detects an obvious 1:1 square frustum (typical of dynamic cubemap passes) so that even if a mod
// temporarily reuses the WorldRootCamera pointer for a cubemap capture, early suppression passes it through.
[[nodiscard]] inline bool IsSquareCubemapFrustum(float left, float right, float top, float bottom) noexcept {
    const float w = std::abs(right - left);
    const float h = std::abs(top - bottom);
    const float m = std::max(w, h);
    return m > 1e-5f && std::abs(w - h) <= 1e-3f * m;
}

// Wait-free, lock-free snapshot table shared between the render thread (PrepareFrame / CloseFrame)
// and concurrent BSCullingJob worker threads (BSTriShape::OnVisible).
//
// Invariants:
// - PublishSnapshot / Clear / ArmCamera / Disarm are called ONLY on the render thread.
// - A culling job can straddle any number of publications. Readers pin and recheck a slot before
//   touching its vector. The single writer skips both the published slot and any outstanding pins.
//   If every slot is busy, the late draw filter handles this revision. Neither side waits.
// - Stored geometry addresses are compared as integers only and never dereferenced.
class EarlySuppressTable {
public:
    struct Slot {
        mutable std::atomic<unsigned> readers{};
        std::vector<std::uintptr_t> sortedPtrs;
        std::uintptr_t minPtr{UINTPTR_MAX};
        std::uintptr_t maxPtr{0};
    };

    static constexpr std::size_t kRingSlots = 4u;

    void PublishSnapshot(std::span<const std::uintptr_t> sortedUniquePtrs) {
        const auto* current = published_.load();
        for (std::size_t n = 0; !sortedUniquePtrs.empty() && n < kRingSlots; ++n) {
            auto& slot = slots_[writeSlot_];
            writeSlot_ = (writeSlot_ + 1u) % kRingSlots;
            if (&slot == current || slot.readers.load()) continue;
            slot.sortedPtrs.assign(sortedUniquePtrs.begin(), sortedUniquePtrs.end());
            slot.minPtr = slot.sortedPtrs.front();
            slot.maxPtr = slot.sortedPtrs.back();
            published_.store(&slot);
            return;
        }
        published_.store(nullptr);
    }

    void Clear() noexcept {
        Disarm();
        published_.store(nullptr);
    }

    void ArmCamera(const void* worldCam, bool nonSquareViewport) noexcept {
        requireNonSquareFrustum_.store(nonSquareViewport, std::memory_order_relaxed);
        worldCamera_.store(worldCam, std::memory_order_release);
    }

    void Disarm() noexcept {
        worldCamera_.store(nullptr, std::memory_order_release);
    }

    [[nodiscard]] bool IsArmed() const noexcept {
        return worldCamera_.load(std::memory_order_acquire) != nullptr &&
               published_.load(std::memory_order_acquire) != nullptr;
    }

    [[nodiscard]] bool RequiresNonSquareFrustum() const noexcept {
        return requireNonSquareFrustum_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool MatchesCameraAndShape(const void* shape, const void* camera) const noexcept {
        const void* armedCam = worldCamera_.load(std::memory_order_acquire);
        if (!armedCam || camera != armedCam || !shape) return false;
        const Slot* snap = published_.load();
        if (!snap) return false;
        // Keep publication and reader counts in one sequentially consistent order. A late
        // reader that missed the writer's count check must see the intervening unpublish.
        snap->readers.fetch_add(1);
        const auto addr = reinterpret_cast<std::uintptr_t>(shape);
        const bool hit = published_.load() == snap && addr >= snap->minPtr && addr <= snap->maxPtr &&
                         std::binary_search(snap->sortedPtrs.begin(), snap->sortedPtrs.end(), addr) &&
                         published_.load() == snap && worldCamera_.load(std::memory_order_acquire) == camera;
        snap->readers.fetch_sub(1);
        return hit;
    }

    [[nodiscard]] bool ShouldSuppress(const void* shape, const void* camera, std::int32_t alphaGroupIndex,
                                      bool useVirtualAppend, float frustumLeft, float frustumRight,
                                      float frustumTop, float frustumBottom, bool frustumOrtho) const noexcept {
        if (alphaGroupIndex != -1 || useVirtualAppend || !shape || frustumOrtho) return false;
        if (requireNonSquareFrustum_.load(std::memory_order_relaxed) &&
            IsSquareCubemapFrustum(frustumLeft, frustumRight, frustumTop, frustumBottom)) {
            return false;
        }
        return MatchesCameraAndShape(shape, camera);
    }

private:
    std::array<Slot, kRingSlots> slots_{};
    std::atomic<const Slot*> published_{nullptr};
    std::atomic<const void*> worldCamera_{nullptr};
    std::atomic<bool> requireNonSquareFrustum_{false};
    std::size_t writeSlot_{0};
};

// Channels dispatched through the single unified BSTriShape::OnVisible (VTABLE[0] slot 0x34) hook.
enum class Channel : std::uint8_t {
    Terrain = 0,         // VirtualTerrain distant landscape handoff (TerrainHandoff)
    StaticWhitelist = 1, // Active-cell static-opaque whitelist (ActiveCellWhitelist)
    SkinnedDynamic = 2,  // Reserved zero-cost extension slot for Track 5 skinned actor suppression
    Count = 3,
};

struct VisibilityQuery {
    const void* shape{};
    const void* camera{};
    std::int32_t alphaGroupIndex{-1};
    bool useVirtualAppend{false};
    float frustumLeft{};
    float frustumRight{};
    float frustumTop{};
    float frustumBottom{};
    bool frustumOrtho{false};
    bool transitioning{false};
    bool (*isTransitioning)() noexcept{nullptr};
    bool tlsAuxWorldPass{false};
};

// Unified wait-free BSTriShape::OnVisible slot-0x34 router.
// Consolidates TerrainHandoff, StaticWhitelist, and the reserved Track 5 SkinnedDynamic channel behind
// ONE single vtable hook.
//
// Pass protection:
// - Normal scene culling prior to BSShaderAccumulator::Finish is gated by strict main WorldRootCamera
//   identity, alphaGroupIndex == -1, !useVirtualAppend, !frustumOrtho, !transitioning, and the 1:1
//   square cubemap-frustum guard (protecting shadows, reflections, cubemaps, world map, and 1st-person).
// - Any culling invoked nested inside a non-kMAIN Finish() pass is additionally blocked across BOTH
//   the render thread (tlsAuxWorldPass) and worker threads via AuxWorldPassScope (auxWorldPassDepth_).
//
// Cache-line discipline:
// - Worker-mutated diagnostic counters sit on a dedicated alignas(64) cache line separate from the
//   read-mostly activeMask_ / auxWorldPassDepth_ / camera fields so concurrent BSCullingJob threads
//   never false-share read-mostly state when incrementing suppression counters.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // intentional 64-byte cache-line isolation for worker-incremented counters
#endif
class OnVisibleRouter {
public:
    using PredicateFn = bool (*)(const void* shape, void* user) noexcept;

    static constexpr std::uint8_t kBitTerrain = 1u << static_cast<std::uint8_t>(Channel::Terrain);
    static constexpr std::uint8_t kBitStaticWhitelist = 1u << static_cast<std::uint8_t>(Channel::StaticWhitelist);
    static constexpr std::uint8_t kBitSkinnedDynamic = 1u << static_cast<std::uint8_t>(Channel::SkinnedDynamic);

    class AuxWorldPassScope {
    public:
        AuxWorldPassScope(OnVisibleRouter& router, bool active) noexcept
            : router_(router), active_(active) {
            if (active_) router_.EnterAuxWorldPass();
        }
        ~AuxWorldPassScope() {
            if (active_) router_.LeaveAuxWorldPass();
        }
        AuxWorldPassScope(const AuxWorldPassScope&) = delete;
        AuxWorldPassScope& operator=(const AuxWorldPassScope&) = delete;

    private:
        OnVisibleRouter& router_;
        bool active_{false};
    };

    [[nodiscard]] bool AnyChannelActive() const noexcept {
        return activeMask_.load(std::memory_order_acquire) != 0u;
    }

    [[nodiscard]] std::uint8_t ActiveChannelMask() const noexcept {
        return activeMask_.load(std::memory_order_acquire);
    }

    // --- Channel 0: Terrain (VirtualTerrain distant landscape) ---
    void RegisterTerrainPredicate(PredicateFn fn, void* user = nullptr) noexcept {
        terrain_.user.store(user, std::memory_order_relaxed);
        terrain_.predicate.store(fn, std::memory_order_release);
    }

    void ArmTerrain(const void* worldCam, bool nonSquareViewport) noexcept {
        if (!worldCam || terrain_.predicate.load(std::memory_order_acquire) == nullptr) {
            DisarmTerrain();
            return;
        }
        terrain_.requireNonSquareFrustum.store(nonSquareViewport, std::memory_order_relaxed);
        terrain_.camera.store(worldCam, std::memory_order_release);
        activeMask_.fetch_or(kBitTerrain, std::memory_order_release);
    }

    void DisarmTerrain() noexcept {
        activeMask_.fetch_and(static_cast<std::uint8_t>(~kBitTerrain), std::memory_order_release);
        terrain_.camera.store(nullptr, std::memory_order_release);
    }

    [[nodiscard]] bool IsTerrainArmed() const noexcept {
        return (activeMask_.load(std::memory_order_acquire) & kBitTerrain) != 0u &&
               terrain_.camera.load(std::memory_order_acquire) != nullptr &&
               terrain_.predicate.load(std::memory_order_acquire) != nullptr;
    }

    // --- Channel 1: StaticWhitelist (ActiveCellWhitelist static-opaque) ---
    void PublishStaticWhitelist(std::span<const std::uintptr_t> sortedUniquePtrs) {
        staticWhitelist_.PublishSnapshot(sortedUniquePtrs);
    }

    void ArmStaticWhitelist(const void* worldCam, bool nonSquareViewport) noexcept {
        if (!worldCam) {
            DisarmStaticWhitelist();
            return;
        }
        staticWhitelist_.ArmCamera(worldCam, nonSquareViewport);
        if (staticWhitelist_.IsArmed()) {
            activeMask_.fetch_or(kBitStaticWhitelist, std::memory_order_release);
        } else {
            activeMask_.fetch_and(static_cast<std::uint8_t>(~kBitStaticWhitelist), std::memory_order_release);
        }
    }

    void DisarmStaticWhitelist() noexcept {
        activeMask_.fetch_and(static_cast<std::uint8_t>(~kBitStaticWhitelist), std::memory_order_release);
        staticWhitelist_.Disarm();
    }

    void ClearStaticWhitelist() noexcept {
        DisarmStaticWhitelist();
        staticWhitelist_.Clear();
    }

    [[nodiscard]] bool IsStaticWhitelistArmed() const noexcept {
        return (activeMask_.load(std::memory_order_acquire) & kBitStaticWhitelist) != 0u &&
               staticWhitelist_.IsArmed();
    }

    // --- Channel 2: SkinnedDynamic (Zero-cost reserved extension slot for Track 5) ---
    void RegisterSkinnedPredicate(PredicateFn fn, void* user = nullptr) noexcept {
        skinnedPred_.user.store(user, std::memory_order_relaxed);
        skinnedPred_.predicate.store(fn, std::memory_order_release);
    }

    void PublishSkinnedSnapshot(std::span<const std::uintptr_t> sortedUniquePtrs) {
        skinnedDynamic_.PublishSnapshot(sortedUniquePtrs);
    }

    void ArmSkinned(const void* worldCam, bool nonSquareViewport) noexcept {
        if (!worldCam) {
            DisarmSkinned();
            return;
        }
        skinnedDynamic_.ArmCamera(worldCam, nonSquareViewport);
        skinnedPred_.requireNonSquareFrustum.store(nonSquareViewport, std::memory_order_relaxed);
        skinnedPred_.camera.store(worldCam, std::memory_order_release);
        const bool hasBacking = skinnedDynamic_.IsArmed() ||
                                skinnedPred_.predicate.load(std::memory_order_acquire) != nullptr;
        if (hasBacking) {
            activeMask_.fetch_or(kBitSkinnedDynamic, std::memory_order_release);
        } else {
            activeMask_.fetch_and(static_cast<std::uint8_t>(~kBitSkinnedDynamic), std::memory_order_release);
        }
    }

    void DisarmSkinned() noexcept {
        activeMask_.fetch_and(static_cast<std::uint8_t>(~kBitSkinnedDynamic), std::memory_order_release);
        skinnedDynamic_.Disarm();
        skinnedPred_.camera.store(nullptr, std::memory_order_release);
    }

    void ClearSkinned() noexcept {
        DisarmSkinned();
        skinnedDynamic_.Clear();
    }

    [[nodiscard]] bool IsSkinnedArmed() const noexcept {
        return (activeMask_.load(std::memory_order_acquire) & kBitSkinnedDynamic) != 0u &&
               (skinnedDynamic_.IsArmed() ||
                (skinnedPred_.camera.load(std::memory_order_acquire) != nullptr &&
                 skinnedPred_.predicate.load(std::memory_order_acquire) != nullptr));
    }

    void DisarmAll() noexcept {
        DisarmTerrain();
        DisarmStaticWhitelist();
        DisarmSkinned();
    }

    // --- Unified Aux-Pass Guard ---
    void EnterAuxWorldPass() noexcept {
        auxWorldPassDepth_.fetch_add(1u, std::memory_order_acq_rel);
    }

    void LeaveAuxWorldPass() noexcept {
        auxWorldPassDepth_.fetch_sub(1u, std::memory_order_acq_rel);
    }

    [[nodiscard]] bool InAuxWorldPass() const noexcept {
        return auxWorldPassDepth_.load(std::memory_order_acquire) != 0u;
    }

    // --- Diagnostics (per-channel suppression & aux-pass skip counts) ---
    [[nodiscard]] std::uint64_t ChannelSuppressed(Channel ch) const noexcept {
        const auto idx = static_cast<std::size_t>(ch);
        if (idx >= counters_.channelSuppressed.size()) return 0u;
        return counters_.channelSuppressed[idx].load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t ChannelAuxPassSkips(Channel ch) const noexcept {
        const auto idx = static_cast<std::size_t>(ch);
        if (idx >= counters_.channelAuxSkips.size()) return 0u;
        return counters_.channelAuxSkips[idx].load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t AuxPassSkips() const noexcept {
        std::uint64_t total = 0u;
        for (const auto& c : counters_.channelAuxSkips) {
            total += c.load(std::memory_order_relaxed);
        }
        return total;
    }

    void ResetDiagnostics() noexcept {
        for (auto& c : counters_.channelSuppressed) c.store(0u, std::memory_order_relaxed);
        for (auto& c : counters_.channelAuxSkips) c.store(0u, std::memory_order_relaxed);
    }

    // Wait-free unified evaluation called from BSTriShape::OnVisible on render thread & BSCullingJob workers.
    // Returns true iff the shape is suppressed by an active channel; returns false to forward to original OnVisible.
    [[nodiscard]] bool Evaluate(const VisibilityQuery& q) noexcept {
        const std::uint8_t mask = activeMask_.load(std::memory_order_acquire);
        if (mask == 0u) return false;
        if (!q.shape || !q.camera || q.alphaGroupIndex != -1 || q.useVirtualAppend || q.frustumOrtho) {
            return false;
        }

        auto checkTransitioning = [&]() noexcept -> bool {
            if (q.transitioning) return true;
            return q.isTransitioning && q.isTransitioning();
        };
        const bool inAuxWorld =
            q.tlsAuxWorldPass || (auxWorldPassDepth_.load(std::memory_order_acquire) != 0u);
        const bool isSquareCubemap =
            IsSquareCubemapFrustum(q.frustumLeft, q.frustumRight, q.frustumTop, q.frustumBottom);

        // Channel 0: Terrain (VirtualTerrain distant landscape)
        if ((mask & kBitTerrain) != 0u) {
            const void* cam = terrain_.camera.load(std::memory_order_acquire);
            if (cam && q.camera == cam) {
                const auto pred = terrain_.predicate.load(std::memory_order_acquire);
                if (pred && pred(q.shape, terrain_.user.load(std::memory_order_relaxed))) {
                    if (inAuxWorld ||
                        (terrain_.requireNonSquareFrustum.load(std::memory_order_relaxed) && isSquareCubemap)) {
                        counters_.channelAuxSkips[static_cast<std::size_t>(Channel::Terrain)].fetch_add(
                            1u, std::memory_order_relaxed);
                        return false;
                    }
                    if (checkTransitioning()) return false;
                    counters_.channelSuppressed[static_cast<std::size_t>(Channel::Terrain)].fetch_add(
                        1u, std::memory_order_relaxed);
                    return true;
                }
            }
        }

        // Channel 1: StaticWhitelist (ActiveCellWhitelist static-opaque)
        if ((mask & kBitStaticWhitelist) != 0u) {
            if (staticWhitelist_.MatchesCameraAndShape(q.shape, q.camera)) {
                if (inAuxWorld || (staticWhitelist_.RequiresNonSquareFrustum() && isSquareCubemap)) {
                    counters_.channelAuxSkips[static_cast<std::size_t>(Channel::StaticWhitelist)].fetch_add(
                        1u, std::memory_order_relaxed);
                    return false;
                }
                if (checkTransitioning()) return false;
                counters_.channelSuppressed[static_cast<std::size_t>(Channel::StaticWhitelist)].fetch_add(
                    1u, std::memory_order_relaxed);
                return true;
            }
        }

        // Channel 2: SkinnedDynamic (Zero-cost reserved extension slot for Track 5)
        if ((mask & kBitSkinnedDynamic) != 0u) {
            bool matched = skinnedDynamic_.MatchesCameraAndShape(q.shape, q.camera);
            bool reqNonSq = skinnedDynamic_.RequiresNonSquareFrustum();
            if (!matched) {
                const void* cam = skinnedPred_.camera.load(std::memory_order_acquire);
                if (cam && q.camera == cam) {
                    const auto pred = skinnedPred_.predicate.load(std::memory_order_acquire);
                    if (pred && pred(q.shape, skinnedPred_.user.load(std::memory_order_relaxed))) {
                        matched = true;
                        reqNonSq = skinnedPred_.requireNonSquareFrustum.load(std::memory_order_relaxed);
                    }
                }
            }
            if (matched) {
                if (inAuxWorld || (reqNonSq && isSquareCubemap)) {
                    counters_.channelAuxSkips[static_cast<std::size_t>(Channel::SkinnedDynamic)].fetch_add(
                        1u, std::memory_order_relaxed);
                    return false;
                }
                if (checkTransitioning()) return false;
                counters_.channelSuppressed[static_cast<std::size_t>(Channel::SkinnedDynamic)].fetch_add(
                    1u, std::memory_order_relaxed);
                return true;
            }
        }

        return false;
    }

private:
    struct PredicateSlot {
        std::atomic<const void*> camera{nullptr};
        std::atomic<bool> requireNonSquareFrustum{false};
        std::atomic<PredicateFn> predicate{nullptr};
        std::atomic<void*> user{nullptr};
    };

    struct alignas(64) Counters {
        std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Channel::Count)> channelSuppressed{};
        std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Channel::Count)> channelAuxSkips{};
    };

    // Read-mostly hot state (shared across workers, mutated only at frame/pass boundaries on render thread).
    std::atomic<std::uint8_t> activeMask_{0u};
    std::atomic<std::uint32_t> auxWorldPassDepth_{0u};
    PredicateSlot terrain_{};
    EarlySuppressTable staticWhitelist_{};
    EarlySuppressTable skinnedDynamic_{};
    PredicateSlot skinnedPred_{};

    // Isolated cache line for worker-incremented counters (eliminates false sharing with read-mostly state).
    Counters counters_{};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace snan::skse::early_suppress
