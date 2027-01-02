#pragma once
#include "Config.h"
#include "RuntimeProfiles.h"
#include "autocook/AutoCook.h"
#include <Windows.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <format>
#include <memory>

namespace snan::skse {
// The profile can still need an upgrade while startup builds are disabled.
inline std::string_view BuilderDisabledReason(const autocook::Plan& plan, bool rendering) {
    if (!plan.automatic) return "AutoBuild is off. To rebuild, set AutoBuild=true in [Cache] and restart Skyrim.";
    if (!rendering) return "Building is turned off.";
    return {};
}

struct BuilderLog {
    std::uint64_t size{}, written{};
    bool operator==(const BuilderLog&) const = default;
    bool FreshSince(BuilderLog before) const { return size && *this != before; }
};

struct BuilderActivity {
    std::uint64_t cpu100ns{}, ioBytes{};
    BuilderLog log;
};

// Only sustained inactivity is a timeout. The builder's 100 ms UI timer can
// consume a few CPU ticks even if a worker is completely stuck.
struct BuilderWatchdog {
    using Clock = std::chrono::steady_clock;
    static constexpr auto timeout = std::chrono::minutes(10);
    Clock::time_point lastProgress = Clock::now(), lastPoll = lastProgress;
    BuilderActivity previous{};

    bool Stalled(Clock::time_point now, BuilderActivity current) {
        // Don't charge the build for a sleeping computer or a suspended game.
        if (now - lastPoll > std::chrono::seconds(30) || current.log != previous.log || current.ioBytes != previous.ioBytes ||
            current.cpu100ns >= previous.cpu100ns + 1'000'000) // 100 ms in a five-second sample
            lastProgress = now;
        lastPoll = now;
        previous = current;
        return now - lastProgress >= timeout;
    }
};

struct BuilderResult {
    enum State { Exited, Missing, Blocked, TimedOut, WaitFailed } state;
    std::uint32_t code{}; // Process exit code or Win32 error.

    std::string Status(const std::filesystem::path& freshLog) const {
        switch (state) {
        case Missing: return "SkyrimNaniteBuilder.exe missing (check antivirus quarantine and reinstall the mod).";
        case Blocked: return std::format("Windows blocked SkyrimNaniteBuilder.exe (error {}). See SkyrimNanite.log.", code);
        case TimedOut: return "Builder timed out without progress. See SkyrimNanite.log.";
        case WaitFailed: return std::format("Could not wait for the builder (error {}). See SkyrimNanite.log.", code);
        case Exited:
            if (code == autocook::Skipped) return "Skipped for this launch. The distance is built at the next start.";
            if (code == autocook::Built) return {};
            if (!freshLog.empty()) return "Build failed. See " + autocook::Utf8(freshLog);
            return std::format("Build failed (exit code 0x{:X}). See SkyrimNanite.log.", code);
        }
        return {};
    }
};

// A child outside MO2's USVFS needs the backing folder. With Vortex, Windows
// may allow execution under Data but block the same file in staging. Compare
// path names only: resolving links here would collapse those two choices.
// create returns ERROR_SUCCESS once it owns a suspended child, or GetLastError().
template<class Create>
std::optional<BuilderResult> TryBuilderPaths(const std::filesystem::path& virtualExe,
                                             const std::filesystem::path& physicalExe, bool usvfs, Create create) {
    const auto& first = usvfs && !physicalExe.empty() ? physicalExe : virtualExe;
    const auto& second = usvfs ? virtualExe : physicalExe;
    const auto attempt = [&](const std::filesystem::path& exe) -> std::optional<BuilderResult> {
        const auto error = create(exe);
        if (!error) return {};
        const bool missing = error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND || error == ERROR_DIRECTORY;
        return BuilderResult{missing ? BuilderResult::Missing : BuilderResult::Blocked, error};
    };
    const auto failure = attempt(first);
    if (!failure || second.empty() ||
        ::CompareStringOrdinal(first.lexically_normal().c_str(), -1, second.lexically_normal().c_str(), -1, TRUE) == CSTR_EQUAL)
        return failure;
    const auto fallback = attempt(second);
    // A missing alternate path must not bury an access-denied diagnostic.
    if (fallback && failure->state == BuilderResult::Blocked) return failure;
    return fallback;
}

// Decided once, before the game creates its window.
struct Startup {
    profiles::Profile gameProfile{};   // The exact pair admitted by SKSEPlugin_Load
    std::filesystem::path gameFolder;   // Skyrim folder containing SkyrimSE.exe and Data
    std::filesystem::path ini, own;     // The mod's settings and the player's choices for this mod list
    std::filesystem::path cache;        // Folder with 0000003C and so on. Empty reads the one in Data.
    std::filesystem::path profile;      // Folder of this mod list, for a new build
    std::string profileId;              // Stable profile folder ID (matches Builder mutex & profile.filename())
    std::optional<autocook::Record> build;
    std::string status;                 // One line for the settings panel
    std::string winterRestartNotice;     // Applies to the build, even before entering an exterior
    Environment environment;
    bool automatic{};                   // This plugin looks after the cache
    autocook::Detail chosenDetail = autocook::Detail::Auto; // Detail as written, before the card decided

    std::string SeasonWarnings(std::string_view active) const {
        // Winter's own bake warning already includes the restart instruction.
        if (winterRestartNotice.empty() || active.contains("MainFormSwap_WIN.ini")) return std::string(active);
        if (active.empty()) return winterRestartNotice;
        return std::format("{}\n{}", winterRestartNotice, active);
    }
};

// Parses a "SNAN_BG_PROGRESS <0..100> <step>" line emitted by SkyrimNaniteBuilder --background.
inline bool ParseBackgroundProgress(std::string_view line, int& percent, std::string& step) {
    constexpr std::string_view prefix = "SNAN_BG_PROGRESS ";
    if (!line.starts_with(prefix)) return false;
    line.remove_prefix(prefix.size());
    int parsed{};
    const auto res = std::from_chars(line.data(), line.data() + line.size(), parsed);
    if (res.ec != std::errc{}) return false;
    percent = std::clamp(parsed, 0, 100);
    std::string_view rest(res.ptr, line.data() + line.size());
    while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
    while (!rest.empty() && (rest.back() == '\r' || rest.back() == '\n' || rest.back() == ' ')) rest.remove_suffix(1);
    step.assign(rest);
    return true;
}

// Runs SkyrimNaniteBuilder.exe --background quietly while playing to cook a newly visited
// modded worldspace (WARP CPU atlas = 0 VRAM, below-normal priority, capped threads, >=6 GiB free RAM),
// then signals the live renderer to hot-load finished worldspaces in place without restarting.
class LiveWorldCooker {
  public:
    struct Status {
        bool running{};
        std::uint32_t worldId{};
        std::string worldName;
        int percent{};
        std::string step;
        std::string toast; // Non-empty briefly at start, on completion, or on fallback
    };

    LiveWorldCooker();
    ~LiveWorldCooker();
    LiveWorldCooker(const LiveWorldCooker&) = delete;
    LiveWorldCooker& operator=(const LiveWorldCooker&) = delete;

    bool Running() const;
    // Persists the visit synchronously, checks free RAM/pagefile (>=6 GiB) and disk (>=2 GiB), and launches
    // SkyrimNaniteBuilder.exe --background. Falls back cleanly to next-launch cooking if resources are tight.
    bool Start(const Startup& startup, const autocook::Candidate& world);
    // Returns true once when `worldId` has finished cooking and is ready to hot-load live.
    bool ConsumeReady(std::uint32_t worldId);
    Status Snapshot() const;
    void Stop();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Compares the build of this mod list with the installed files and has it built when needed. Shows the
// builder's window and waits for it. Never throws.
Startup PrepareDistance(const std::filesystem::path& gameFolder, const std::filesystem::path& ini,
                        const profiles::Profile& gameProfile);
// A renamed D3D11 proxy also answers to ENB's own functions.
bool EnbLoaded();
} // namespace snan::skse
