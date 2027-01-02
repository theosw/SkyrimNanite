#pragma once

#include "ActiveCellMask.h"
#include "SeasonTracker.h"
#include "viewer/ObjectPlacement.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <span>
#include <vector>

namespace snan::skse {
struct SpinReplacement {
    std::uint32_t cooked{}, live{};
    bool cityBuilding{};
};

// FullLOD proxies can attach or disappear without a cell crossing. Check only
// matched references, including when a city is displaying its parent's dataset.
// Both inputs are sorted by cooked FormID. Keep the original span when possible.
class SpinHandoff {
  public:
    template<class Visible>
    std::span<const std::uint32_t> Hidden(std::span<const std::uint32_t> native,
                                          std::span<const SpinReplacement> replacements, Visible visible) {
        live_.clear();
        for (const auto& pair : replacements)
            if ((live_.empty() || live_.back() != pair.cooked) && visible(pair)) live_.push_back(pair.cooked);
        if (live_.empty()) return native;
        merged_.clear();
        std::ranges::set_union(native, live_, std::back_inserter(merged_));
        return merged_;
    }
  private:
    std::vector<std::uint32_t> live_, merged_;
};

// True only when node and every ancestor up to the root are unculled AND
// the chain reaches Skyrim's exterior WorldRootNode or shadowSceneNode[0].
// Rejects detached subtrees held in Skyrim's Exterior Cell Buffer (cellState 4),
// whose 3D nodes remain unculled with non-null cell parents even though Skyrim
// no longer renders them.
template <class Node, class IsCulled>
bool HasVisibleScenePath(const Node* node, const Node* shadowScene, const Node* worldRoot,
                         IsCulled isCulled) {
    if (!node || isCulled(*node) || !node->parent) return false;
    bool attached = false;
    const Node* p = node->parent;
    for (unsigned depth = 0; p && depth < 128; ++depth, p = p->parent) {
        if (isCulled(*p)) return false;
        if (!attached && ((shadowScene && p == shadowScene) || (worldRoot && p == worldRoot)))
            attached = true;
    }
    return attached && p == nullptr;
}

enum class LodDraw { None, Objects, Trees };
// The game's distant objects hang below its own LOD nodes and belong to no reference. A material alone proves
// nothing: a full model can use one too, as the aqueduct of Northern Scenery does, and must stay visible.
template <class Node, class Placed>
LodDraw ClassifyLodDraw(const Node* geometry, bool lodMaterial, const Node* objects, const Node* trees, const Node* land,
                        Placed placed) {
    if (lodMaterial) {
        for (unsigned depth = 0; geometry && depth < 128; ++depth, geometry = geometry->parent) {
            if (geometry == objects || geometry == trees || geometry == land) break;
            if (placed(*geometry)) return LodDraw::None;
        }
        return LodDraw::Objects;
    }
    if (!geometry || (!objects && !trees)) return LodDraw::None;
    const Node* node = geometry->parent;
    for (unsigned depth = 0; node && depth < 12; ++depth, node = node->parent) {
        if (node == land) return LodDraw::None;
        if (node == objects) return LodDraw::Objects;
        if (node == trees) return LodDraw::Trees;
    }
    return LodDraw::None;
}

// Runs once per adaptive main view. No RE objects, handles or borrowed
// storage survive this call. Entries are scoped to one committed scene.
class ObjectHandoff {
  public:
    using Piece = viewer::ObjectPlacement;
    // Waiting: no usable model yet, which may never change. Fading: the model is there, but the game still
    // blends it in, and only does so while the object is in view. Ours has to stay until that is done.
    // Streaming has positive live base/transform and committed geometry evidence.
    // Hidden explicitly cancels a stale cooked placement even in a partial cell.
    // Interactive forms can move as soon as native 3D takes over. Check their
    // fade each frame and never dissolve a stationary copy over a moving one.
    enum class State { Ignore, Waiting, Fading, Ready, Streaming, Hidden, InteractiveFade, Native };
    enum class Model { Missing, Detached, Fading, Ready };

    template<class Form>
    static constexpr bool Interactive(Form base) noexcept {
        return base == Form::MovableStatic || base == Form::Activator || base == Form::Door ||
               base == Form::Furniture || base == Form::Container;
    }
    template<class Form>
    static constexpr bool SupportedBase(Form base) noexcept {
        return base == Form::Static || base == Form::StaticCollection || base == Form::Tree || Interactive(base);
    }
    static constexpr bool Fading(State state) noexcept {
        return state == State::Fading || state == State::InteractiveFade;
    }

    // The scanner cooks interactive objects too. They need coverage while
    // attaching, but only a verified rigid STAT may outlive the join timeout.
    template<class Form>
    static State Classify(Form base, Model model, const viewer::CookedPlacementQuery& cooked, bool rigid,
                          bool seasonal = false) noexcept {
        if (!SupportedBase(base)) return State::Hidden;
        // Seasons applies its base swap in QueueReference. Before the first
        // model exists, only the scanner's swappable kinds may wait on a
        // base-only mismatch. Never extend this wait beyond the join deadline.
        if (seasonal && model == Model::Missing && cooked.status == viewer::CookedMatchStatus::BaseMismatch &&
            cooked.cookedBaseFormId && cooked.instanceCount && cooked.inObjectPlacements &&
            (base == Form::Tree || base == Form::Static || base == Form::Activator ||
             base == Form::MovableStatic || base == Form::Furniture))
            return State::Waiting;
        const auto pending = PendingStatic(cooked);
        if (pending == State::Hidden) return pending;
        if (model == Model::Ready) return Interactive(base) ? State::Native : State::Ready;
        if (model == Model::Fading) return Interactive(base) ? State::InteractiveFade : State::Fading;
        return base == Form::Static && rigid ? pending : State::Waiting;
    }
    static State PendingStatic(const viewer::CookedPlacementQuery& cooked) noexcept {
        using Match = viewer::CookedMatchStatus;
        if (cooked.status == Match::BaseMismatch || cooked.status == Match::TransformMismatch)
            return State::Hidden;
        if (cooked.status == Match::Matched && cooked.instanceCount && cooked.inObjectPlacements)
            return State::Streaming;
        return State::Waiting;
    }
    struct ProbeResult {
        State state;
        std::uint32_t mismatchedLiveBase{}, cookedBase{};

        ProbeResult(State s) noexcept : state(s) {}
        ProbeResult(State s, std::uint32_t base, const viewer::CookedPlacementQuery& cooked) noexcept : state(s) {
            if (cooked.status == viewer::CookedMatchStatus::BaseMismatch) {
                mismatchedLiveBase = base;
                cookedBase = cooked.cookedBaseFormId;
            }
        }
    };
    struct PlacementPolicy {
        bool seasonal, checkReady;

        // QueueReference can restore the original base when the new season
        // uses the ordinary world. An empty folder alone cannot rule this out.
        PlacementPolicy(const SeasonTracker& seasons, std::string_view folder, bool dissolve) noexcept
            : seasonal(!folder.empty() || seasons.CanSwapBases()), checkReady(seasonal || dissolve) {}

        template<class Form, class Lookup>
        ProbeResult Check(Form base, std::uint32_t liveBase, Model model, bool rigid, Lookup lookup) const {
            // A mismatched model must never dissolve over its replacement.
            if (model == Model::Ready && !checkReady)
                return Classify(base, model, {}, false);
            const auto cooked = lookup();
            return {Classify(base, model, cooked, rigid, seasonal), liveBase, cooked};
        }
    };
    struct MismatchCounts {
        unsigned partial{}, joined{}, held{}, waiting{};
        bool operator==(const MismatchCounts&) const = default;
    };
    struct Stats {
        unsigned joined{}, partial{}, probes{}, early{}, held{}, released{}, expired{}, skipped{}, leaving{};
        MismatchCounts mismatches{};
        std::uint32_t firstRef{}, liveBase{}, cookedBase{};
        bool firstWait{};
    };
    static constexpr double maxHoldSeconds = 1.0;
    static constexpr double watchSeconds = .5;
    static constexpr unsigned maxProbes = 2048; // At uGridsToLoad=5. A larger grid gets as much for each cell.
    static constexpr unsigned fadeProbeFrames = 8; // A fading object is looked at again only this often.
    static constexpr double gatherSeconds = .15;   // Most objects of a cell get ready within this time.

    // Above zero: ours blends out over the ready native copy instead of vanishing in one frame. One fade runs
    // at a time, for every object that was ready when it began, so the renderer needs one weight and one bit.
    double dissolveSeconds = 0.;

    // The cells that a diagonal step adds to the loaded square. As many leave it.
    static unsigned EdgeCells(const ActiveCellMask& cells) {
        return 2 * std::max(5u, static_cast<unsigned>(cells.loadedHalfExtentUnits / 2048.f)) - 1;
    }
    static unsigned ProbeBudget(const ActiveCellMask& cells) { return maxProbes * EdgeCells(cells) / 9; }

    void Reset() {
        frame_ = 0;
        waiting_.clear();
        exceptions_.clear();
        shownEarly_.clear();
        dissolving_.clear();
        leaving_.clear();
        fadeStart_ = queueStart_ = -1.;
        weight_ = 1.f;
    }
    std::span<const Piece> Exceptions() const { return exceptions_; }
    // Drawn on top of the native copy at this weight.
    std::span<const Piece> Dissolving() const { return dissolving_; }
    float DissolveWeight() const { return weight_; }

    // Large references are hidden one by one, because the game draws them far beyond its loaded cells. It
    // blends them in from nothing again when their cell loads, so a held one must not stay hidden.
    std::span<const std::uint32_t> WithoutHeld(std::span<const std::uint32_t> hidden) {
        if ((waiting_.empty() && shownEarly_.empty()) || hidden.empty()) return hidden;
        held_ = shownEarly_;
        for (const auto& item : waiting_)
            if (!item.watched) held_.push_back(item.form);
        std::ranges::sort(held_);
        shown_.clear();
        std::ranges::set_difference(hidden, held_, std::back_inserter(shown_));
        return shown_;
    }

    // A ready object in an incomplete cell needs an early hide. An object
    // still waiting when its cell completes needs the opposite exception.
    // Once the latter has handed over, never resurrect it on a later cull.
    // The exception is an object the game already drew on its own as a large
    // reference (sorted in "native"). Its fade restarts when its cell loads,
    // possibly a frame late, so it is watched for a moment and held from then on.
    template <class Candidates, class Probe>
    Stats Update(std::uint64_t frame, double now, const ActiveCellMask& cells,
                 std::span<const std::uint32_t> partial, Candidates candidates, Probe inspect,
                 std::span<const std::uint32_t> native = {}) {
        Stats s;
        if (frame && frame == frame_ && cells.worldspaceFormId == previous_.worldspaceFormId) return s;
        exceptions_.clear();
        dissolving_.clear();
        shownBefore_.swap(shownEarly_);
        std::ranges::sort(shownBefore_);
        shownEarly_.clear();
        const auto& mask = cells.cellVisibleBitmask;
        const auto& before = previous_.cellVisibleBitmask;
        unsigned changes = 0;
        for (std::size_t i = 0; i < mask.size(); ++i) changes += std::popcount(before[i] ^ mask[i]);
        const bool valid = frame_ && frame == frame_ + 1 && cells.worldspaceFormId &&
                           previous_.worldspaceFormId == cells.worldspaceFormId && previous_.excludedCount &&
                           cells.excludedCount && changes <= 2 * EdgeCells(cells) && now >= time_ && now - time_ < 0.5;
        if (!valid) {
            waiting_.clear();
            leaving_.clear();
            fadeStart_ = queueStart_ = -1.;
            weight_ = 1.f;
            resumed_ = true;
        } else {
            AdvanceFade(now);
            auto visible = [&](std::uint32_t cell) {
                return (mask[cell >> 5] & (1u << (cell & 31))) != 0;
            };
            // Count each reference once in its actual probe phase, including
            // the join frame and subsequent checks of held or watched refs.
            auto probe = [&](std::uint32_t form, std::uint32_t cell, unsigned& mismatches, bool allowBaseWait) {
                ++s.probes;
                ProbeResult result = inspect(form, cell);
                if (result.mismatchedLiveBase) {
                    // A mismatch that starts after the join, or returns after
                    // resolution, cannot start a fresh wait on a watched ref.
                    if (!allowBaseWait) result.state = State::Hidden;
                    ++mismatches;
                    if (result.state == State::Waiting) ++s.mismatches.waiting;
                    if (!s.firstRef) {
                        s.firstRef = form;
                        s.liveBase = result.mismatchedLiveBase;
                        s.cookedBase = result.cookedBase;
                        s.firstWait = result.state == State::Waiting;
                    }
                }
                return result;
            };
            // Pay for pending objects before accepting new ones. Split pieces
            // share a single scene-graph probe and an absolute deadline.
            std::erase_if(waiting_, [&](Pending& item) {
                if (visible(item.cell)) return true;
                if (!item.fading || (frame + item.form) % fadeProbeFrames == 0) {
                    const auto result = probe(item.form, item.cell, s.mismatches.held, item.awaitingBase);
                    const auto state = result.state;
                    if (state == State::Ignore || state == State::Hidden) return true;
                    item.awaitingBase = result.mismatchedLiveBase != 0;
                    if (item.watched) {
                        if (state == State::Ready || state == State::Native) return now >= item.until;
                        item.watched = false;
                        item.until = now + maxHoldSeconds;
                    }
                    if (state == State::Native) {
                        ++s.released;
                        return true;
                    }
                    item.fading = state == State::Fading;
                    if (state == State::Waiting && now >= item.until) {
                        ++s.expired;
                        return true;
                    }
                    item.leaving = state == State::Ready;
                }
                const auto stage = item.leaving ? Leave(item.form, frame, now) : Stage::Queued;
                if (stage == Stage::Gone) {
                    ++s.released;
                    return true;
                }
                const auto rows = candidates(item.cell);
                auto it = std::lower_bound(rows.begin(), rows.end(), Piece{item.cell, item.form, 0});
                if (it == rows.end() || it->form != item.form) return true;
                do {
                    if (stage == Stage::Fading) dissolving_.push_back(*it);
                    exceptions_.push_back(*it++);
                } while (it != rows.end() && it->form == item.form);
                ++s.held;
                return false;
            });
            const auto budget = ProbeBudget(cells);
            auto visit = [&](std::uint32_t cell, bool complete) {
                const auto rows = candidates(cell);
                for (std::size_t i = 0; i < rows.size();) {
                    if (s.probes >= budget) {
                        s.skipped += static_cast<unsigned>(rows.size() - i);
                        break;
                    }
                    const auto form = rows[i].form;
                    auto end = i + 1;
                    while (end < rows.size() && rows[end].form == form) ++end;
                    const auto result = probe(form, cell, complete ? s.mismatches.joined : s.mismatches.partial, true);
                    const auto state = result.state;
                    // The game's own copy of a large reference was on screen before. Ours has nothing to blend out.
                    const bool known = state == State::Ready && std::ranges::binary_search(native, form) &&
                                       !Leaving(form) && !std::ranges::binary_search(shownBefore_, form);
                    const auto stage = state == State::Ready && !known ? Leave(form, frame, now) : Stage::Gone;
                    const bool leaving = stage != Stage::Gone;
                    const bool ready = state == State::Ready || state == State::Native;
                    const bool pending = state == State::Waiting || state == State::Streaming || Fading(state);
                    const bool hold = complete && (pending || leaving);
                    const bool early = !complete && (state == State::Hidden || (ready && !leaving));
                    if (stage == Stage::Fading)
                        dissolving_.insert(dissolving_.end(), rows.begin() + i, rows.begin() + end);
                    if (leaving) {
                        if (!complete && std::ranges::binary_search(native, form)) shownEarly_.push_back(form);
                    } else if (complete ? ready : pending)
                        if (std::ranges::binary_search(native, form)) {
                            if (complete) waiting_.push_back({cell, form, now + watchSeconds, false, true});
                            else shownEarly_.push_back(form);
                        }
                    if (hold || early) {
                        exceptions_.insert(exceptions_.end(), rows.begin() + i, rows.begin() + end);
                        if (hold) {
                            waiting_.push_back({cell, form, now + maxHoldSeconds, state == State::Fading, false, leaving,
                                                result.mismatchedLiveBase != 0});
                            ++s.held;
                        } else ++s.early;
                    }
                    i = end;
                }
            };
            if (changes) {
                for (std::size_t i = 0; i < mask.size(); ++i) {
                    for (auto bits = before[i] & ~mask[i]; bits; bits &= bits - 1) {
                        ++s.joined;
                        visit(static_cast<std::uint32_t>(i * 32 + std::countr_zero(bits)), true);
                    }
                }
            }
            for (const auto cell : partial) {
                if (cell >= mask.size() * 32 || !visible(cell)) continue;
                ++s.partial;
                visit(cell, false);
            }
            std::sort(exceptions_.begin(), exceptions_.end());
            std::sort(dissolving_.begin(), dissolving_.end());
            std::erase_if(leaving_, [&](const Leaver& item) { return item.seen != frame; });
            s.leaving = static_cast<unsigned>(std::ranges::count(leaving_, Stage::Fading, &Leaver::stage));
            resumed_ = false;
        }
        previous_ = cells;
        time_ = now;
        frame_ = frame;
        return s;
    }

  private:
    struct Pending { std::uint32_t cell, form; double until; bool fading, watched{}, leaving{}, awaitingBase{}; };
    enum class Stage : std::uint8_t { Queued, Fading, Gone };
    struct Leaver { std::uint32_t form; Stage stage; std::uint64_t seen; };

    bool Leaving(std::uint32_t form) const {
        const auto it = std::ranges::lower_bound(leaving_, form, {}, &Leaver::form);
        return it != leaving_.end() && it->form == form;
    }
    void AdvanceFade(double now) {
        if (fadeStart_ >= 0. && now - fadeStart_ >= dissolveSeconds) {
            for (auto& item : leaving_)
                if (item.stage == Stage::Fading) item.stage = Stage::Gone;
            fadeStart_ = -1.;
        }
        if (fadeStart_ < 0. && queueStart_ >= 0. && now - queueStart_ >= gatherSeconds) {
            for (auto& item : leaving_)
                if (item.stage == Stage::Queued) item.stage = Stage::Fading;
            fadeStart_ = now;
            queueStart_ = -1.;
        }
        const auto u = fadeStart_ < 0. ? 0. : (now - fadeStart_) / dissolveSeconds;
        weight_ = static_cast<float>(1. - u * u * (3. - 2. * u));
    }
    // A ready object asks every frame until it is gone. After a break there is nothing left on screen to blend.
    Stage Leave(std::uint32_t form, std::uint64_t frame, double now) {
        if (dissolveSeconds <= 0.) return Stage::Gone;
        auto it = std::ranges::lower_bound(leaving_, form, {}, &Leaver::form);
        if (it == leaving_.end() || it->form != form) {
            it = leaving_.insert(it, {form, resumed_ ? Stage::Gone : Stage::Queued, frame});
            if (!resumed_ && queueStart_ < 0.) queueStart_ = now;
        }
        it->seen = frame;
        return it->stage;
    }

    ActiveCellMask previous_;
    std::uint64_t frame_{};
    double time_{};
    std::vector<Pending> waiting_;
    std::vector<Piece> exceptions_;
    std::vector<Piece> dissolving_;
    std::vector<Leaver> leaving_;
    double fadeStart_{-1.}, queueStart_{-1.};
    float weight_{1.f};
    bool resumed_{};
    std::vector<std::uint32_t> held_, shown_, shownEarly_, shownBefore_;
};
} // namespace snan::skse
