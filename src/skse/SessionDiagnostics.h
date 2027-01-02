#pragma once
#include "viewer/CommunityLightingSettings.h"
#include <atomic>
#include <charconv>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace snan::skse::diagnostics {

inline constexpr unsigned major = 0, minor = 5, patch = 0;
inline std::string Version() { return std::format("{}.{}.{}", major, minor, patch); }

// Errors from the filesystem or a third-party library can include paths too.
// Accept both separators, including the doubled backslashes in quoted paths.
inline std::string RedactProfiles(std::string_view text) {
    std::string result;
    const auto slash = [](char c) { return c == '\\' || c == '/'; };
    for (size_t i = 0; i < text.size(); ++i) {
        if (!slash(text[i]) || i + 7 >= text.size()) continue;
        constexpr std::string_view users = "users";
        size_t n = 0;
        while (n < users.size() && (text[i + n + 1] | 32) == users[n]) ++n;
        if (n != users.size() || !slash(text[i + 6])) continue;
        const auto name = text.find_first_not_of("\\/", i + 6);
        if (name == text.npos) break;
        const auto next = text.find_first_of("\\/\r\n\"", name);
        result.append(text.substr(0, name));
        result.append("<redacted>");
        text = next == text.npos ? std::string_view{} : text.substr(next);
        i = 0;
    }
    result.append(text);
    return result;
}

// No paths, save names or MO profile names in the support block. A path passed
// instead of a label is reduced to its last component. Keep each field on one line.
inline std::string Label(std::string_view value) {
    const auto safe = RedactProfiles(value);
    value = safe;
    value.remove_prefix(value.find_last_of("/\\") + 1);
    if (value.empty()) return "unknown";
    std::string result(value.substr(0, 128));
    for (auto& c : result)
        if (static_cast<unsigned char>(c) < 32) c = ' ';
    return result;
}

// Match the installed CS conversion settings used in NativeLighting.cpp.
// CS 2.x selects its tonemap owner dynamically, even after the first draw.
inline std::string HostLighting(std::string_view json, const std::filesystem::path& communityShaders = {}) {
    if (json.empty()) return "Linear Lighting=unknown ACEScg=unknown";
    const auto flag = [&](std::string_view group, std::string_view name) {
        const auto start = json.find(group);
        if (start == json.npos) return false;
        auto object = json.substr(start, json.find('}', start) - start);
        const auto key = object.find(name);
        if (key == object.npos) return false;
        const auto colon = object.find(':', key);
        if (colon == object.npos) return false;
        const auto value = object.find_first_not_of(" \t\r\n", colon + 1);
        return value != object.npos && (object.substr(value).starts_with("true") || object[value] == '1');
    };
    const bool disabled = flag("\"Disable at Boot\"", "\"LinearLighting\"") ||
                          flag("\"Disable at Boot\"", "\"PostProcessing\"");
    return std::format("Linear Lighting={} ACEScg={} (settings)", disabled ? "disabled" : "runtime",
                       !disabled && viewer::ResolveACEScg(json, communityShaders));
}

// BOS 3.x reports registered rules after resolving its INIs. Per-file "found"
// counts include conflicts, and property overrides are not base object swaps.
inline std::optional<std::uint64_t> RegisteredSwaps(std::string_view log) {
    auto pos = log.rfind("**RESULT**");
    if (pos == log.npos) return {};
    log.remove_prefix(pos);
    std::uint64_t total{};
    bool found{};
    while ((pos = log.find('\n')) != log.npos) {
        log.remove_prefix(pos + 1);
        auto line = log.substr(0, log.find_first_of("\r\n"));
        if (line.contains("****")) return found ? std::optional(total) : std::nullopt;
        line.remove_prefix(line.find(']') + 1);
        const auto start = line.find_first_not_of(" \t");
        if (start == line.npos || !line.ends_with(" swaps")) continue;
        std::uint32_t count{};
        const auto [end, err] = std::from_chars(line.data() + start, line.data() + line.size(), count);
        if (err != std::errc{} || *end != ' ') return {};
        total += count;
        found = true;
    }
    return {}; // Incomplete log
}

struct Session {
    std::string runtime, gpu, host, lighting, raster, recipe, worldName, bos;
    std::uint64_t vramMiB{};
    std::uint32_t world{}, dataset{};
    std::optional<std::uint64_t> swaps;
    std::string Format() const {
        return std::format("[Session Summary]\n"
                           "  SkyrimNanite {} | Skyrim {}\n"
                           "  GPU {} | VRAM {} MiB\n"
                           "  Host {} | {} | SoftwareRaster={}\n"
                           "  Cache {} | World {} ({:08X}) | Dataset {:08X}\n"
                           "  BOS {} | Active swaps (registered rules)={}",
                           Version(), Label(runtime), Label(gpu), vramMiB, Label(host), Label(lighting),
                           Label(raster), Label(recipe), Label(worldName), world, dataset, Label(bos),
                           swaps ? std::to_string(*swaps) : "unknown");
    }
};

enum class Phase : std::uint8_t {
    Off, Begin, Prepare, Season, Transition, Upload, Parents, Shadows, Cells, LiveRefs,
    Cull, Native, Reflection, Handoff, Render, End, Between
};

// A sample is a single, tear-free timestamp and phase. Re-arm only on actual
// progress. The timer never asks the engine for menu, grid or lock state.
struct StallDetector {
    std::uint64_t reported{}, resumedAt{};
    bool background{};
    std::uint64_t Since(std::uint64_t sample) const noexcept {
        return (sample >> 8) > resumedAt ? sample >> 8 : resumedAt;
    }
    bool Poll(std::uint64_t now, std::uint64_t sample, bool suspended, bool foreground = true) noexcept {
        if (!foreground) {
            background = true;
            return false;
        }
        // The game can stop calling the frame hook altogether while unfocused.
        // Allow a full timeout after focus returns, even with the old heartbeat.
        if (std::exchange(background, false)) resumedAt = now;
        const auto time = Since(sample);
        if (suspended || Phase(sample & 255) == Phase::Off || now <= time || now - time <= 12000 ||
            sample == reported) return false;
        reported = sample;
        return true;
    }
    static constexpr std::uint64_t Sample(std::uint64_t now, Phase phase) {
        return (now << 8) | static_cast<std::uint8_t>(phase);
    }
};

inline bool OwnsFrame(unsigned current, unsigned main, unsigned startup) noexcept {
    return current && current == (main ? main : startup);
}

// The returned owner has to be constructed before the guard is destroyed.
// A raw LookupByID followed by a pin would leave a deletion window.
template<class Guard, class Lock, class Lookup, class Pin>
auto PinUnderLock(Lock& lock, Lookup lookup, Pin pin) {
    const Guard guard(lock);
    return pin(lookup());
}

void Start();
void Stop();
void Loading(bool loading);
void Pause(bool paused);
void GameWindow(void* window) noexcept;
void Location(std::uint32_t world, int x, int y);
void Progress(Phase phase) noexcept;
void Summary(Session session);
// Polls the game's device from the stall timer, about once a second. The first lost device is reported once,
// with the HRESULT of GetDeviceRemovedReason, on a pool thread. A device given again replaces the old one.
using DeviceLost = void (*)(std::uint32_t reason);
void WatchDevice(void* d3d11Device, DeviceLost lost) noexcept;
// The same check right now, for a caller that has just seen a failure.
void CheckDevice() noexcept;
struct LockScope {
    explicit LockScope(const char* name) noexcept;
    ~LockScope();
    LockScope(const LockScope&) = delete;
    LockScope& operator=(const LockScope&) = delete;
  private:
    const char* previous;
};
} // namespace snan::skse::diagnostics
