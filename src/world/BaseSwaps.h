#pragma once

#include <array>
#include <bitset>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace snan::world {
// The DLL, not the config file, determines the selection and seeding rules.
enum class SwapVersion { v26, v30, v31, v32, v33, v34, v35, v40 };

// Base Object Swapper replaces placed models while the game loads them. No plugin
// records that, so a bake has to apply the same *_SWAP.ini rules to match the game.
struct SwapFile {
    std::string name; // As the game lists it. Files apply in case-sensitive name order.
    std::filesystem::path path;
    SwapVersion version{SwapVersion::v35};
};

struct SwapRange { float min{}, max{}; };
struct SwapMove { bool relative{}; std::array<SwapRange, 3> axes{}; };
struct SwapTransform {
    std::optional<SwapMove> position, rotation;
    std::optional<SwapRange> scale;
    uint32_t setFlags{}, clearFlags{};
    bool absoluteScale{}, ranged{};
    explicit operator bool() const noexcept { return position || rotation || scale || setFlags || clearFlags; }
};
struct SwapRule {
    std::vector<uint32_t> targets; // One is picked per reference. Empty for a transform.
    SwapTransform transform;
    float chance{100};
    enum class Roll { reference, location, random } roll{};
    uint64_t seed{};
    uint64_t entryHash{}; // BOS 4 mixes the original INI key into every fixed roll.
};
struct SwapCondition {
    struct Group {
        std::vector<uint32_t> require, exclude;
        bool operator==(const Group&) const = default;
    };
    std::vector<uint32_t> any, exclude;
    std::vector<SwapRule> rules;
    std::vector<Group> alternatives; // BOS 4 also requires one complete '+' group to match.
};
struct SwapPose {
    uint32_t base{};
    std::array<float, 3> pos{}, rot{};
    float scale{1.f};
    uint32_t flags{};
};

class BaseSwaps {
public:
    using Lookup = std::function<uint32_t(std::string_view)>; // "0x123~Mod.esp" or an editor ID, 0 if unknown.
    using Holds = std::function<bool(uint32_t)>; // Location, region, cell or worldspace.

    explicit BaseSwaps(SwapVersion version = SwapVersion::v35) : version_(version) {}
    static std::vector<SwapFile> Files(SwapVersion version,
        const std::unordered_map<std::string, std::filesystem::path>& indexedLoose);
    void AddPlugin(uint32_t prefix, std::string_view name);
    void Read(std::string_view ini, const Lookup& find, const Holds& knownFilter = {});
    // Reject most placements before looking up cell data. Low-bit collisions
    // only cost a normal lookup, which always compares the complete form ID.
    [[nodiscard]] bool MayAffect(uint32_t reference, uint32_t base) const noexcept {
        return candidates_[uint16_t(reference)] || candidates_[uint16_t(base)];
    }
    // Returns true if anything changed.
    bool Apply(uint32_t reference, SwapPose& pose, const Holds& holds, uint32_t locationOrCell = 0) const;
    [[nodiscard]] bool Empty() const noexcept {
        return forms_.empty() && references_.empty() && transforms_.empty() && conditionalForms_.empty() &&
               conditionalTransforms_.empty();
    }
    uint32_t rules{}, unresolved{};

private:
    using Rules = std::unordered_map<uint32_t, std::vector<SwapRule>>;
    using Conditional = std::unordered_map<uint32_t, std::vector<SwapCondition>>;
    Rules forms_, references_, transforms_;
    Conditional conditionalForms_, conditionalTransforms_;
    SwapVersion version_;
    std::bitset<65536> candidates_;
    std::unordered_map<uint32_t, uint64_t> pluginHashes_;
    std::optional<uint64_t> formSeed(uint32_t id) const;
};
}
