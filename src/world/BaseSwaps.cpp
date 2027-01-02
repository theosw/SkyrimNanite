#include "BaseSwaps.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace snan::world {
namespace {
// xoshiro256** seeded through SplitMix64 (public domain, Blackman and Vigna).
class Random {
public:
    using result_type = uint64_t;
    explicit Random(uint64_t seed) {
        for (auto& s : state_) {
            uint64_t z = (seed += 0x9e3779b97f4a7c15ull);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            s = z ^ (z >> 31);
        }
    }
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }
    result_type operator()() {
        const uint64_t result = std::rotl(state_[1] * 5, 7) * 9, t = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= t;
        state_[3] = std::rotl(state_[3], 45);
        return result;
    }

private:
    std::array<uint64_t, 4> state_{};
};

std::string_view trim(std::string_view s) {
    constexpr std::string_view space = " \t\r\n";
    const auto a = s.find_first_not_of(space);
    return a == s.npos ? std::string_view{} : s.substr(a, s.find_last_not_of(space) - a + 1);
}
std::vector<std::string_view> split(std::string_view s, char by) {
    std::vector<std::string_view> parts;
    for (;;) {
        const auto end = s.find(by);
        parts.push_back(trim(s.substr(0, end)));
        if (end == s.npos) return parts;
        s.remove_prefix(end + 1);
    }
}
bool sameText(std::string_view a, std::string_view b) {
    return std::ranges::equal(a, b, [](unsigned char x, unsigned char y) { return std::tolower(x) == std::tolower(y); });
}

bool hex(std::string_view s, uint32_t& value) {
    if (s.starts_with("0x") || s.starts_with("0X")) s.remove_prefix(2);
    if (s.empty()) return false;
    const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value, 16);
    return error == std::errc{} && end == s.data() + s.size();
}
uint32_t resolve(std::string_view s, const BaseSwaps::Lookup& find) {
    uint32_t id{};
    if (const auto mark = s.find('~'); mark != s.npos) {
        const auto digits = trim(s.substr(0, mark)), plugin = trim(s.substr(mark + 1));
        if (!hex(digits, id) || !id || plugin.empty()) return 0;
        if (digits.size() + 1 + plugin.size() != s.size()) return find(std::string(digits) + '~' + std::string(plugin));
    } else if (s.starts_with("0x") || s.starts_with("0X")) {
        return hex(s, id) ? id : 0;
    }
    return s.empty() ? 0 : find(s);
}
bool number(std::string_view s, float& value) {
    if (s.starts_with('+')) s.remove_prefix(1);
    if (s.empty()) return false;
    const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    return error == std::errc{} && end == s.data() + s.size() && std::isfinite(value);
}
bool range(std::string_view s, SwapRange& r, bool& ranged) {
    const auto slash = s.find('/');
    if (!number(trim(s.substr(0, slash)), r.min)) return false;
    r.max = r.min;
    if (slash != s.npos && !number(trim(s.substr(slash + 1)), r.max)) return false;
    ranged |= r.min != r.max;
    return r.min <= r.max && std::isfinite(r.max - r.min);
}

// Consume one property at a time. Commas inside a call separate axes or flag bits.
bool transform(std::string_view s, SwapTransform& t, SwapVersion version) {
    const bool modern = version >= SwapVersion::v30;
    if (s.empty() || sameText(s, "NONE")) return true;
    while (!s.empty()) {
        if (s.front() == ',') {
            s = trim(s.substr(1));
            continue;
        }
        const auto open = s.find('('), close = s.find(')');
        if (open == s.npos || close == s.npos || close < open) return false;
        const auto name = trim(s.substr(0, open));
        const auto arguments = s.substr(open + 1, close - open - 1);
        const auto args = split(arguments, ',');
        s = trim(s.substr(close + 1));
        const bool pos = name == "pos" || name == "posA" || name == "posR";
        if (pos || name == "rot" || name == "rotA" || name == "rotR") {
            if (args.size() != 3) return false;
            auto& m = (pos ? t.position : t.rotation).emplace();
            m.relative = name.ends_with('R');
            for (size_t i = 0; i < 3; ++i) {
                auto& axis = m.axes[i];
                if (!range(args[i], axis, t.ranged)) return false;
                if (!pos) {
                    axis.min *= std::numbers::pi_v<float> / 180.f;
                    axis.max *= std::numbers::pi_v<float> / 180.f;
                }
            }
        } else if (name == "scale" || name == "scaleR" || name == "scaleA") {
            t.absoluteScale = modern && name == "scaleA";
            if (args.size() != 1 || !range(args[0], t.scale.emplace(), t.ranged)) return false;
        } else if (modern && (name == "flags" || name == "flagsC")) {
            // Through 3.5 BOS tests for 'C' in the whole property, including
            // uppercase hex digits. flags(0xC00) therefore clears those bits.
            const bool clear = name == "flagsC" || (version < SwapVersion::v40 && arguments.contains('C'));
            auto& mask = clear ? t.clearFlags : t.setFlags;
            for (auto arg : args) {
                uint32_t bit{};
                if (!hex(arg, bit)) return false;
                mask |= bit;
            }
        } else if (name != "PosA" && name != "RotA") {
            return false;
        }
        // The DLL's property names are case sensitive. Lightened Skyrim uses
        // PosA/RotA, which it ignores, alongside valid lowercase flags(...).
    }
    return true;
}
bool traits(std::string_view s, SwapRule& rule, SwapVersion version) {
    if (s.empty() || sameText(s, "NONE") || s == "100") return true;
    // In particular "ChanceS(25)" is ignored by the DLL, even in 2.6.
    if (s.starts_with("Chance")) return true;
    const auto open = s.find('(');
    if (open == s.npos || !s.ends_with(')')) return false;
    const auto name = trim(s.substr(0, open));
    if (name == "chanceR") rule.roll = SwapRule::Roll::random;
    else if (name == "chanceL" && version >= SwapVersion::v30) rule.roll = SwapRule::Roll::location;
    else if (name != "chance" && name != "chanceS") return false;
    const auto args = split(s.substr(open + 1, s.size() - open - 2), ',');
    if (args.size() > 2 || !number(args[0], rule.chance) || rule.chance < 0 || rule.chance > 100) return false;
    if (version < SwapVersion::v31) rule.chance = std::trunc(rule.chance);
    if (args.size() == 2 && version >= SwapVersion::v32) {
        const auto seed = args[1];
        const auto [end, error] = std::from_chars(seed.data(), seed.data() + seed.size(), rule.seed);
        if (error != std::errc{} || end != seed.data() + seed.size()) return false;
    }
    return true;
}

// BOS 3.4+ uses 64-bit Boost.ContainerHash on the local ID and case-sensitive
// plugin filename. Reproduce the byte hash and hash_combine without requiring
// Boost in the standalone world library. Compute the byte hash once per plugin.
uint64_t combine(uint64_t seed, uint64_t value) {
    constexpr uint64_t m = 0xe9846af9b1a615dull;
    uint64_t x = seed + 0x9e3779b9u + value;
    x = (x ^ (x >> 32)) * m;
    x = (x ^ (x >> 32)) * m;
    return x ^ (x >> 28);
}
uint64_t fold(uint64_t x) {
    constexpr uint64_t k = 0xdf442d22ce4859b9ull;
#ifdef _MSC_VER
    uint64_t high{};
    const auto low = _umul128(x, k, &high);
    return low ^ high;
#else
    const auto product = static_cast<__uint128_t>(x) * k;
    return uint64_t(product) ^ uint64_t(product >> 64);
#endif
}
uint64_t hashName(std::string_view name) {
    constexpr uint64_t step = 0x9e3779b97f4a7c15ull;
    uint64_t salt = fold(step), hash = salt ^ name.size();
    // Includes a final zero-padded word, even for an exact multiple of eight.
    for (;;) {
        uint64_t word{};
        std::memcpy(&word, name.data(), std::min(name.size(), sizeof(word)));
        salt += step;
        hash ^= fold(word + salt);
        if (name.size() < sizeof(word)) return fold(hash + salt);
        name.remove_prefix(sizeof(word));
    }
}
}

std::vector<SwapFile> BaseSwaps::Files(SwapVersion version,
    const std::unordered_map<std::string, std::filesystem::path>& indexedLoose) {
    const std::string_view folder = version >= SwapVersion::v40 ? "baseobjectswapper\\" : "";
    std::vector<SwapFile> files;
    for (const auto& [key, path] : indexedLoose) {
        if (!key.ends_with(".ini") || !key.starts_with(folder) || key.find('\\', folder.size()) != key.npos) continue;
        // CLibUtil matches both the extension and suffix case-sensitively.
        const auto name = path.filename().string();
        if (name.ends_with(".ini") && name.contains("_SWAP")) files.push_back({name, path, version});
    }
    std::ranges::sort(files, {}, &SwapFile::name);
    return files;
}

void BaseSwaps::AddPlugin(uint32_t prefix, std::string_view name) {
    pluginHashes_[prefix] = hashName(name);
}

std::optional<uint64_t> BaseSwaps::formSeed(uint32_t id) const {
    if (version_ < SwapVersion::v34) return id;
    const uint32_t mask = id >> 24 == 0xfe ? 0xfffu : 0xffffffu;
    const auto it = pluginHashes_.find(id & ~mask);
    if (it == pluginHashes_.end()) return std::nullopt;
    return combine(combine(0, id & mask), it->second);
}

void BaseSwaps::Read(std::string_view ini, const Lookup& find, const Holds& knownFilter) {
    const bool modern = version_ >= SwapVersion::v30;
    // Merge repeated sections at their first occurrence as SimpleIni does.
    struct Section {
        std::string_view name, filter;
        std::vector<std::string_view> entries;
    };
    std::vector<Section> sections;
    Section* current = nullptr;
    for (auto line : split(ini, '\n')) {
        if (line.starts_with("\xef\xbb\xbf")) line = trim(line.substr(3));
        line = trim(line.substr(0, std::min(line.find_first_of(";#="), line.find("//"))));
        if (line.empty()) continue;
        if (line.front() != '[') {
            if (current) current->entries.push_back(line);
            continue;
        }
        current = nullptr;
        if (!line.ends_with(']')) continue;
        const auto name = trim(line.substr(1, line.size() - 2));
        const auto parts = split(name, '|');
        if (parts.size() > 2 || (parts.size() == 2 && parts[1].empty())) continue;
        auto it = std::ranges::find_if(sections, [&](const auto& s) { return sameText(s.name, name); });
        if (it == sections.end())
            it = sections.insert(it, Section{name, parts.size() == 2 ? parts[1] : std::string_view{}, {}});
        current = &*it;
    }
    // Files arrive in name order. 3.1.1 through 3.5 order the conditional
    // map by "filename|filter" and prefer the last entry within a group.
    if (version_ >= SwapVersion::v40) {
        // Apply searches backwards. BOS 4 prefers later files but keeps the
        // first matching section and entry within each file.
        std::ranges::reverse(sections);
        for (auto& section : sections) std::ranges::reverse(section.entries);
    } else if (version_ >= SwapVersion::v31)
        std::stable_sort(sections.begin(), sections.end(), [](const auto& a, const auto& b) { return a.filter < b.filter; });

    for (const auto& section : sections) {
        const auto kind = trim(section.name.substr(0, section.name.find('|')));
        const bool conditional = !section.filter.empty();
        const bool moves = sameText(kind, "Transforms") || (modern && sameText(kind, "Properties"));
        const bool refs = sameText(kind, "References") || sameText(kind, "Reference");
        if ((!refs && !moves && !sameText(kind, "Forms")) || (refs && conditional)) continue;

        SwapCondition filter;
        if (conditional) {
            // Partial keyword matches in 4.0 can impose an extra requirement
            // even when an exact place filter matches.
            if (version_ >= SwapVersion::v40 && section.filter.contains('*')) {
                ++unresolved;
                continue;
            }
            bool requireMatch = false, unknownExclusion = false, requireGroup = false;
            const auto known = [&](std::string_view name) {
                const auto id = resolve(name, find);
                if (id && (!knownFilter || knownFilter(id))) return id;
                ++unresolved;
                return 0u;
            };
            for (auto name : split(section.filter, ',')) {
                if (version_ >= SwapVersion::v40 && name.contains('+')) {
                    requireGroup = true;
                    SwapCondition::Group group;
                    bool valid = true;
                    for (auto part : split(name, '+')) {
                        const bool exclude = part.starts_with('-');
                        const auto id = known(exclude ? trim(part.substr(1)) : part);
                        if (!id) { valid = false; break; }
                        (exclude ? group.exclude : group.require).push_back(id);
                    }
                    if (valid) filter.alternatives.push_back(std::move(group));
                    continue;
                }
                const bool exclude = modern && name.starts_with('-');
                if (exclude) name = trim(name.substr(1));
                else requireMatch = true;
                if (const auto id = known(name)) (exclude ? filter.exclude : filter.any).push_back(id);
                else unknownExclusion |= exclude;
            }
            // Unknown keywords may still be assigned at runtime. Never broaden
            // a negative filter, or turn an empty positive list into "everywhere".
            if (unknownExclusion || (requireMatch && filter.any.empty()) || (requireGroup && filter.alternatives.empty())) continue;
        }

        for (const auto entry : section.entries) {
            const auto parts = split(entry, '|');
            const size_t at = moves ? 1 : 2;
            if (parts.size() < 2 || parts.size() > at + 2) { ++unresolved; continue; }
            const bool multi = parts[0].contains(',');
            if (multi && (moves || version_ < SwapVersion::v32)) { ++unresolved; continue; }
            const auto ids = [&](std::string_view field, bool sorted) {
                std::vector<uint32_t> result;
                for (const auto name : split(field, ',')) {
                    const auto id = resolve(name, find);
                    if (!id) {
                        if (!name.empty() && modern) return std::vector<uint32_t>{};
                    } else if (std::ranges::find(result, id) == result.end()) result.push_back(id);
                }
                if (sorted) std::ranges::sort(result);
                return result;
            };
            const auto keys = ids(parts[0], multi);
            if (keys.empty()) { ++unresolved; continue; }
            SwapRule rule;
            if (!moves) rule.targets = ids(parts[1], multi || version_ >= SwapVersion::v35);
            if ((!moves && rule.targets.empty()) ||
                (parts.size() > at && !transform(parts[at], rule.transform, version_)) ||
                (parts.size() > at + 1 && !traits(parts[at + 1], rule, version_))) {
                ++unresolved;
                continue;
            }
            if (moves && !rule.transform) continue;
            if (modern && !multi && rule.targets.size() == 1 && rule.targets.front() == keys.front() &&
                !rule.transform && !parts[1].contains(',')) continue;
            if (rule.roll == SwapRule::Roll::random && !rule.seed &&
                (rule.chance < 100 || rule.targets.size() > 1 || rule.transform.ranged)) continue;
            if (version_ >= SwapVersion::v40) rule.entryHash = combine(0, hashName(entry));

            const auto add = [&](uint32_t key, SwapRule data) {
                ++rules;
                candidates_.set(uint16_t(key));
                if (!conditional) {
                    (moves ? transforms_ : refs ? references_ : forms_)[key].push_back(std::move(data));
                } else {
                    auto& groups = (moves ? conditionalTransforms_ : conditionalForms_)[key];
                    if (modern) {
                        if (groups.empty() || groups.back().any != filter.any || groups.back().exclude != filter.exclude ||
                            groups.back().alternatives != filter.alternatives)
                            groups.push_back(filter);
                        groups.back().rules.push_back(std::move(data));
                    } else {
                        // 2.6 tries only the first matching individual condition.
                        for (auto id : filter.any) {
                            auto it = std::ranges::find_if(groups, [&](const auto& g) { return g.any.front() == id; });
                            if (it == groups.end()) it = groups.insert(it, SwapCondition{{id}, {}, {}, {}});
                            it->rules.push_back(data);
                        }
                    }
                }
            };
            if (!multi) {
                add(keys.front(), std::move(rule));
            } else if (rule.targets.size() == 1 && version_ >= SwapVersion::v33) {
                for (auto key : keys) add(key, rule);
            } else if (rule.targets.size() >= keys.size()) {
                // Multi-base lists assign unique targets once at config load.
                auto pool = std::move(rule.targets);
                Random sequence(combine(rule.seed, rule.entryHash));
                for (auto key : keys) {
                    Random random(rule.seed);
                    const auto index = std::uniform_int_distribution<size_t>(0, pool.size() - 1)(
                        version_ >= SwapVersion::v40 ? sequence : random);
                    SwapRule assigned;
                    assigned.entryHash = rule.entryHash;
                    assigned.transform = rule.transform;
                    assigned.targets.push_back(pool[index]);
                    pool.erase(pool.begin() + index);
                    add(key, std::move(assigned));
                }
            } else ++unresolved;
        }
    }
}

bool BaseSwaps::Apply(uint32_t reference, SwapPose& pose, const Holds& holds, uint32_t locationOrCell) const {
    const bool v4 = version_ >= SwapVersion::v40;
    const auto seedFor = [&](const SwapRule& rule, uint32_t base, bool properties) -> std::optional<uint64_t> {
        if (v4) {
            // BOS 4 ObjectData::GetPropertiesHash salts transform rolls with
            // the MSVC multi-character literal 'TRF', separately from chance.
            const auto hash = properties ? combine(rule.entryHash, 0x545246u) : rule.entryHash;
            const auto mix = [&](uint64_t seed) { return combine(combine(seed, hash), rule.seed); };
            if (rule.roll == SwapRule::Roll::location && locationOrCell) {
                const auto a = formSeed(locationOrCell), b = formSeed(base);
                if (!a || !b) return std::nullopt;
                return combine(mix(*a), *b);
            }
            // BOS normalizes the filename for references owned by slot zero.
            static const auto skyrim = hashName("Skyrim.esm");
            if (reference < 0x1000000u) return mix(combine(combine(0, reference), skyrim));
            if (const auto id = formSeed(reference)) return mix(*id);
            return std::nullopt;
        }
        if (rule.roll == SwapRule::Roll::random) return rule.seed;
        if (rule.roll != SwapRule::Roll::location || !locationOrCell) return formSeed(reference);
        if (version_ < SwapVersion::v34) {
            // CLibUtil's Szudzik pairing uses 32-bit intermediate arithmetic.
            const auto loc = locationOrCell;
            return loc >= base ? loc * loc + loc + base : base * base + loc;
        }
        const auto a = formSeed(locationOrCell), b = formSeed(base);
        if (!a || !b) return std::nullopt;
        return combine(combine(0, *a), *b);
    };
    struct Choice {
        uint32_t base{};
        const SwapTransform* change{};
        uint64_t seed{};
    };
    const auto choose = [&](std::span<const SwapRule> list, uint32_t swapped) -> Choice {
        for (size_t i = list.size(); i--;) {
            const auto& rule = list[i];
            const auto& set = rule.targets;
            uint64_t seed{};
            if (rule.chance < 100 || set.size() > 1) {
                const auto fixed = seedFor(rule, pose.base, false);
                if (!fixed) continue;
                seed = *fixed;
            }
            Random random(seed);
            if (rule.chance < 100) {
                if (version_ < SwapVersion::v31) {
                    if (std::uniform_int_distribution<uint32_t>(0, 100)(random) > uint32_t(rule.chance)) continue;
                } else if (std::uniform_real_distribution<float>(0.f, 100.f)(random) > rule.chance) continue;
                // 3.x resets the generator between odds and target choice.
                if (version_ != SwapVersion::v26 && !v4) random = Random(seed);
            }
            uint32_t target = swapped;
            if (set.size() == 1) target = set[0];
            else if (!set.empty()) target = set[std::uniform_int_distribution<size_t>(0, set.size() - 1)(random)];
            // Properties run after the new base is installed.
            if (rule.transform.ranged) {
                const auto fixed = seedFor(rule, target ? target : pose.base, true);
                if (!fixed) continue;
                seed = *fixed;
            }
            return {target, rule.transform ? &rule.transform : nullptr, seed};
        }
        return {};
    };
    const auto plain = [&](const Rules& table, uint32_t key, uint32_t swapped = 0) {
        const auto it = table.find(key);
        return it == table.end() ? Choice{} : choose(it->second, swapped);
    };
    const auto conditional = [&](const Conditional& table, uint32_t swapped = 0) -> Choice {
        const auto it = table.find(pose.base);
        if (it == table.end()) return {};
        const auto& groups = it->second;
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto& group = groups[version_ == SwapVersion::v26 ? i : groups.size() - 1 - i];
            if (std::ranges::any_of(group.exclude, holds) ||
                (!group.any.empty() && std::ranges::none_of(group.any, holds))) continue;
            if (!group.alternatives.empty() && std::ranges::none_of(group.alternatives, [&](const auto& terms) {
                    return std::ranges::all_of(terms.require, holds) && std::ranges::none_of(terms.exclude, holds);
                })) continue;
            auto result = choose(group.rules, swapped);
            if (result.base || result.change || version_ < SwapVersion::v31) return result;
        }
        return {};
    };

    auto swap = plain(references_, reference);
    if (!swap.base) swap = conditional(conditionalForms_);
    if (!swap.base) swap = plain(forms_, pose.base);
    auto properties = swap;
    if (!properties.change) properties = plain(transforms_, reference, swap.base);
    if (!properties.change) properties = conditional(conditionalTransforms_, swap.base);
    if (!properties.change) properties = plain(transforms_, pose.base, swap.base);
    if (!swap.base && !properties.change) return false;

    auto next = pose;
    if (swap.base) next.base = swap.base;
    if (const auto* change = properties.change) {
        // Through 3.5 each component restarts the generator. In 4.0 the
        // ranged components consume one sequence in position/rotation/scale order.
        Random random(properties.seed);
        const auto pick = [&](SwapRange r) {
            if (r.min == r.max) return r.min;
            if (!v4) random = Random(properties.seed);
            return std::uniform_real_distribution<float>(r.min, r.max)(random);
        };
        const auto apply = [&](const std::optional<SwapMove>& m, std::array<float, 3>& value, float limit) {
            if (!m) return;
            // Point3Range returns an exact vector before the per-axis clamp.
            const bool ranged = std::ranges::any_of(m->axes, [](SwapRange r) { return r.min != r.max; });
            for (size_t i = 0; i < 3; ++i) {
                const float v = ranged ? std::clamp(pick(m->axes[i]), -limit, limit) : m->axes[i].min;
                value[i] = m->relative ? value[i] + v : v;
            }
        };
        apply(change->position, next.pos, std::numeric_limits<float>::max());
        apply(change->rotation, next.rot, 2.f * std::numbers::pi_v<float>);
        // A persistent reference needs a representable 4096-unit grid cell.
        if (change->position && std::ranges::any_of(next.pos, [](float v) { return !(v >= -0x1p43f && v < 0x1p43f); }))
            return false;
        if (change->scale) {
            // Absolute scale is already in hundredths. Relative scale multiplies
            // the game's integer refScale and truncates the fractional part.
            const float factor = std::clamp(pick(*change->scale), 0.f, 1000.f);
            const float hundredths = change->absoluteScale ? factor : std::round(pose.scale * 100.f) * factor;
            if (!(hundredths >= 0 && hundredths < 65536.f)) return false;
            next.scale = float(uint16_t(hundredths)) / 100.f;
        }
        next.flags = (next.flags & ~change->clearFlags) | change->setFlags;
    }
    if (next.base == pose.base && next.pos == pose.pos && next.rot == pose.rot && next.scale == pose.scale &&
        next.flags == pose.flags) return false;
    pose = next;
    return true;
}
}
