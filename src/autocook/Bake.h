#pragma once
// Runs the native cooking tools for one profile and publishes the result. Used by SkyrimNaniteBuilder.exe
// only. Each tool is a process of its own, so its memory is back before the game goes on.
#include "AutoCook.h"
#include <atomic>
#include <functional>
#include <mutex>
#include <stop_token>

namespace snan::autocook {
struct BakeRequest {
    Game game;
    Plan plan; // With a decided detail.
    std::optional<ModOrganizer> mo2;
    fs::path tools;    // Folder with snan_cook_world.exe and the others
    fs::path folder;   // <location>\<id>, receives the build
    fs::path previous; // An earlier folder of this profile. May be the same one.
    fs::path log;
    std::string rebuiltFor;
    std::uint64_t key{};
    Candidates additions; // A validated visit-only update. Keep the current build in place.
    bool background{};          // In-game quiet cook: below-normal priority, sequential worlds, WARP atlas.
    std::uint32_t maxThreads{}; // Optional --threads cap forwarded to snan_cook_world.
};
struct BakeProgress {
    std::string step;
    double done{};
};
struct BakeResult {
    ExitCode code = Failed;
    std::string message;
    bool temporary{}; // The mod is damaged, not the build. Worth another try at every launch.
    Record record;
};
// report is called from this thread. A stop request ends the running tool and removes everything unfinished.
BakeResult Bake(const BakeRequest& request, const std::function<void(const BakeProgress&)>& report, std::stop_token stop);
// Keep the previous cache if its driver reset record cannot be transferred.
bool RetirePreviousCache(const fs::path& previous, const fs::path& folder);
// Publish only completed additions. Foreground builds retire failed optional worlds so broken mods
// do not prompt every launch; in-game background cooks (keepFailed=true) retain failed candidates
// so a transient RAM/disk failure is retried at the next foreground launch.
void PublishAdditions(const fs::path& build, const fs::path& staged, std::span<const Candidate> attempted,
                      bool keepFailed = false);
// Publish <build>.tmp, retaining the last good record if publication fails.
// A recipe-only upgrade must cover the worlds and seasons still selected from upgradeFrom.
void PublishReplacement(const BakeRequest& request, const Record& record,
                        std::span<const std::string> worlds, const fs::path& upgradeFrom);

// The tools print "Building: <step>" and "Progress: <0 to 1>". Turns those into one fraction of a whole cook.
class CookSteps {
    double from_{}, to_{};
    std::string step_;

public:
    // False if the line belongs in the log instead.
    bool Line(std::string_view line);
    double Done() const { return from_; }
    const std::string& Step() const { return step_; }
};
std::wstring Quote(const std::wstring& argument);
std::vector<std::wstring> CookArguments(const BakeRequest& request, const std::string& world, const fs::path& reuse,
                                        const fs::path& out);
} // namespace snan::autocook
