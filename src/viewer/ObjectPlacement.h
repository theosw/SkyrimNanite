#pragma once

#include <compare>
#include <cstdint>

namespace snan::viewer {
// Whether the committed scene can replace this reference in a forced
// handoff. A mismatched or disabled placement must keep its native owner.
enum class PlacementCoverage { Missing, Unavailable, Eligible };

// Read-only parity status comparing a live Skyrim TESObjectREFR against the
// committed cooked world.swld scene (used for BOS/transform/material verification).
enum class CookedMatchStatus : std::uint8_t {
    Missing,           // FormID not in cooked world.swld
    DisabledCondition, // Cooked instance has an enable-parent condition (strict fail-closed)
    BaseMismatch,      // Live baseFormId != cooked baseFormId (e.g. runtime BOS swap)
    TransformMismatch, // Live position or scale diverges from cooked placement
    AnimatedOrQuest,   // Cooked instance has spin animation or questTree flag
    Matched            // Exact cooked match (formId, baseFormId, position, scale, condition)
};

struct CookedPlacementQuery {
    CookedMatchStatus status = CookedMatchStatus::Missing;
    std::uint32_t instanceCount = 0;
    std::uint32_t materialFlagsOr = 0;
    std::uint32_t materialFlagsAnd = 0;
    std::uint32_t worldFlags = 0;
    bool hasSnow = false;
    bool inObjectPlacements = false;
    std::uint32_t cookedBaseFormId = 0; // In-memory query only. The live base can lag a seasonal cook.
};

// One row for each piece of an ordinary placed object. The index is local
// to the committed scene. No game pointers or runtime state enter the cook.
struct ObjectPlacement {
    std::uint32_t cell, form, instance;
    auto operator<=>(const ObjectPlacement&) const = default;
};
} // namespace snan::viewer
