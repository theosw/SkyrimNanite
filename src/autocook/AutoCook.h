#pragma once
// Shared by the SKSE plugin, which decides at startup whether the distance has to be built, and by
// SkyrimNaniteBuilder.exe, which builds it. Everything here reads through the game's own paths, so
// Mod Organizer 2, Vortex and manual installs look alike.
#include "pipeline/ProfileSources.h"
#include "skse/RuntimeProfiles.h"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace snan::world { struct WorldspaceSummary; }
namespace snan::autocook {
namespace fs = std::filesystem;

enum class Detail { Auto, High, Balanced };
Detail ParseDetail(std::string_view text);
const char* Name(Detail detail);

// Section [Cache] of SkyrimNanite.ini, then of SkyrimNanite_Custom.ini next to it, then of what the player chose in
// the builder's window for all profiles, and in the game for this one (plus opt-in renderer inputs). Later files win.
struct Settings {
    bool automatic = true;
    bool seasons = true;
    bool discover = true;
    bool allWorlds = false;
    bool visited = true;
    bool inGameCook = true;
    Detail detail = Detail::Auto;
    fs::path location; // Empty chooses a drive.
    fs::path logs;     // LogPath: an absolute folder for build.log and a copy of SkyrimNanite.log.
    bool logsWithCache{}; // LogPath=cache: <CachePath>\Logs once a cache folder is set.
    std::vector<std::string> worlds{"Tamriel", "DLC2SolstheimWorld", "DLC01FalmerValley"};
    std::vector<std::string> excludeWorlds;
    bool virtualTerrain{};
    static Settings Load(const fs::path& ini, const fs::path& own);
};

struct Game {
    fs::path data;        // <game>\Data
    fs::path pluginLists; // The store's folder under %LOCALAPPDATA% containing plugins.txt
    fs::path prefs;       // The store's SkyrimPrefs.ini under Documents\My Games
    std::optional<fs::path> vrOrder; // Skyrim VR: the plugins of the last start. The file may not exist yet.
};
// The plugin knows the store from the runtime. Only a standalone builder has to infer it from files.
// pluginLists is empty when the game has never written a plugin list here.
using skse::profiles::Store;
Game FindGame(const fs::path& gameFolder, std::optional<Store> store, std::optional<bool> vr = std::nullopt);
Game FindGame(const fs::path& gameFolder, const fs::path& localAppData, const fs::path& myGames,
              std::optional<Store> store, std::optional<bool> vr = std::nullopt);

struct ModOrganizer {
    fs::path base; // Holds mods, profiles and overwrite.
    std::string profile;
};
// Only below MO2's virtual file system, and only for the usual folder layout. It names the profile and keeps
// builds out of the mod folders. Its files are read through Data, which is as fast as the mod folders.
std::optional<ModOrganizer> FindModOrganizer(const Game& game);
// Where a file really is, seen from below a virtual file system. Empty if that cannot be told.
fs::path PhysicalPath(const fs::path& file);

// One folder name for this list of mods. Stable across launches.
std::string ProfileId(const Game& game, const std::optional<ModOrganizer>& mo2);

struct Plan {
    Detail detail = Detail::High;
    bool snow{};                      // The game's simple snow, which the bake can repeat exactly.
    std::vector<std::string> seasons; // Active Tamriel variants, including spring/summer with swap rules.
    std::vector<std::string> worlds;
    std::vector<std::string> excludeWorlds;
    bool discover{}, allWorlds{}, visited{}, automatic{true};
    bool virtualTerrain{};
    bool winterUpdatePending{}; // UI only. SoS still has to write first-launch inputs.
    std::uint32_t AtlasSize() const { return detail == Detail::High ? 512 : 256; }
    std::uint32_t GrassStride() const { return detail == Detail::High ? 1 : 3; }
};
// detail stays Auto here. The builder decides it from the video memory.
Plan MakePlan(const Game& game, const Settings& settings);
const wchar_t* BuilderIntroduction(const Plan& plan, bool again, std::string_view reason);
// Independent of the active season. The generated list can appear after the bake in the same session.
std::string WinterRestartNotice(const Plan& plan, const fs::path& tamriel);

// The build stores only worlds that still qualify for a first visit. Form IDs are
// for this load order. Visits match by owning plugin, local ID and EditorID.
struct Candidate {
    std::uint32_t id{};
    std::string editor, owner;
    bool SameWorld(const Candidate& other) const;
    bool operator==(const Candidate&) const = default;
};
using Candidates = std::vector<Candidate>;
struct Selection {
    Candidates cook, remaining, visited;
};
std::vector<std::string> FilterExplicitWorlds(const Plan& plan, const std::vector<world::WorldspaceSummary>& worlds);
Selection SelectWorlds(const Plan& plan, const std::vector<world::WorldspaceSummary>& worlds,
                       std::span<const Candidate> visits);
Candidates LoadCandidates(const fs::path& build);
void SaveCandidates(const fs::path& build, std::span<const Candidate> worlds);
Candidates LoadVisits(const fs::path& profile);
void SaveVisits(const fs::path& profile, std::span<const Candidate> worlds);
// Queues just the file write. Never calls the game or the cooker.
bool QueueVisit(const fs::path& profile, const Candidate& world) noexcept;
// Synchronous visit write for immediate background cooking so visited_worlds.txt is flushed first.
bool RecordVisitNow(const fs::path& profile, const Candidate& world) noexcept;
// Seasons of Skyrim's own setting: 0 off, 1 to 4 fixed, 5 by the calendar.
std::vector<std::string> SeasonsToBake(std::string_view iniText, const fs::path& rules = {});
// Tamriel only. Read the bake's notices and check the currently installed terrain at a season change.
std::string SeasonNotice(const fs::path& data, const fs::path& world, std::string_view season, bool baked);
bool SimpleSnow(std::string_view prefsText);

// Changes with everything that decides what a bake contains, apart from the files it already lists
// in world.ssrc: load order, archives, swap and season rules, the grass cache and the plan.
std::uint64_t InputKey(const Game& game, const Plan& plan);
bool IsRestPoseUpgrade(std::uint64_t previous, std::uint64_t current);

// Private folders. Never below Data, so nothing lands in MO2's Overwrite.
fs::path UserFolder();                      // %LOCALAPPDATA%\SkyrimNanite
fs::path OwnSettings(std::string_view id);  // UserFolder\<id>.ini
fs::path GlobalSettings();                  // UserFolder\settings.ini
// Where build.log goes: LogPath, <CachePath>\Logs for LogPath=cache, else UserFolder\Logs.
fs::path LogFolder(const Settings& settings);

struct Drive {
    fs::path folder;
    std::uint64_t free{};
};
inline constexpr std::uint64_t kGiB = 1ull << 30;
inline constexpr std::uint64_t kComfortable = 20 * kGiB;
std::uint64_t FreeSpace(const fs::path& folder);
// A build of its own needs this much, including the temporary files of the seasons.
std::uint64_t SpaceNeeded(Detail detail);
// The user's folder, then a drive that already has this profile, then LOCALAPPDATA with comfortable
// room, then the game's drive, then the other internal drive with the most room.
fs::path ChooseLocation(const Settings& settings, const fs::path& gameFolder, std::string_view id);
// The others are only asked for when no usual drive has the build, so that a sleeping disk does not
// hold up every launch.
using OtherDrives = std::function<std::vector<Drive>()>;
fs::path ChooseDrive(const std::vector<Drive>& usual, const OtherDrives& others, std::string_view id);
// The first with comfortable room, else the one with the most.
fs::path PickDrive(const std::vector<Drive>& drives);
// Folders can be made here. Nothing is written to find out.
bool Writable(const fs::path& folder);
// The renderer still opens some files by their ANSI name.
bool Representable(const fs::path& folder);

// <location>\<id>\cache.ini names the finished build next to it.
struct Record {
    std::string build, rebuiltFor;
    std::uint64_t key{}, bytes{};
    Detail detail = Detail::High;
    std::uint32_t failedMeshes{}, failedPlacements{}, seconds{};
    std::string finished;
    std::string identityWarning; // Optional diagnostic, never part of InputKey.
};
std::optional<Record> LoadRecord(const fs::path& profileFolder);
void SaveRecord(const fs::path& profileFolder, const Record& record);

// Retry a failure when the builder version or inputs change, or when the user asks.
struct Failure {
    std::uint64_t key{};
    std::string message;
    std::uint64_t contentHash{}; // Plugin/archive size+mtime fingerprint (0 for legacy failed.ini).
};
std::uint64_t FailureFingerprint(const Game& game);
std::optional<Failure> LoadFailure(const fs::path& profileFolder);
void SaveFailure(const fs::path& profileFolder, const Failure& failure);

// A graphics driver reset (TDR) while a build was drawn, kept in <location>\<id>\gpu-hang.ini. Detail=auto
// reads it: one reset while a High build was drawn makes every later automatic build Balanced, because a
// card that reset once on High (for example 12 GB with a large mod list) is likely to do it again.
struct GpuHang {
    std::uint32_t count{};
    std::uint32_t reason{};       // HRESULT from ID3D11Device::GetDeviceRemovedReason
    Detail detail = Detail::High; // Of the build that was drawn
    std::string build;
};
// DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_RESET and DXGI_ERROR_DRIVER_INTERNAL_ERROR. A removed card or
// a driver update (DXGI_ERROR_DEVICE_REMOVED) says nothing about the detail.
bool IsDriverReset(std::uint32_t reason);
std::optional<GpuHang> LoadGpuHang(const fs::path& profileFolder);
GpuHang RecordGpuHang(const fs::path& profileFolder, std::uint32_t reason, Detail detail, std::string_view build);
// What Detail=auto builds: High needs 9.5 GB of video memory and no driver reset on an earlier High build.
Detail AutoDetail(std::uint64_t dedicatedVideoMemory, const std::optional<GpuHang>& hang);
// Called once when the game's device is lost. Records the reset. With Detail=auto and a High build, the next
// launch builds Balanced. True when that rebuild was requested.
bool ReportDriverReset(const fs::path& profileFolder, std::uint32_t reason, const Record& drawn, Detail chosen);

// The runtime found the build out of step with the loaded game, or the user asked for a new one.
std::string RebuildReason(const fs::path& profileFolder);
void RequestRebuild(const fs::path& profileFolder, std::string_view reason);
// The loaded game does not match the build. False if a build for this reason did not help already.
bool ReportMismatch(const fs::path& profileFolder, std::string_view reason);
void ClearRequests(const fs::path& profileFolder);

struct Verdict {
    fs::path build;     // Folder with 0000003C and so on. Empty when there is nothing to use.
    std::string reason; // Why it has to be built. Empty when the build is current.
    std::string failed; // The same inputs failed before.
    std::uint64_t key{};
    Candidates additions; // Only if the published build and all its inputs still match.
    bool Current() const { return reason.empty() && !build.empty(); }
};
inline constexpr char visitReason[] = "Building distance for newly visited worlds";
inline constexpr char restPoseReason[] = "The tree and grass cache needs a one-time rebuild";
using pipeline::InspectionMode;
using InspectionLog = std::function<void(std::string_view)>;
Verdict Inspect(const Game& game, const Plan& plan, const fs::path& profileFolder,
                InspectionMode mode = InspectionMode::Parallel, const InspectionLog& log = {});

// All world folders of a build, with their seasons.
std::vector<fs::path> WorldFolders(const fs::path& build);

// Safe cache inspection and explicit stale-build cleanup (never deletes active, pending, unknown,
// shared, or symlinked/junctioned entries; fails closed on any path escape, reparse point, concurrent
// cook, or change since preview).
struct CacheBuildEntry {
    std::string name;
    std::uint64_t bytes{};
    bool active{};
    bool temporary{};
    bool stale{};
    bool hasReparsePoint{};
    std::string note;
};
struct CacheSpaceEstimate {
    std::uint64_t lowBytes{};
    std::uint64_t highBytes{};
    std::string summary;
};
struct CacheInventory {
    std::string profileId;
    fs::path profilePath;
    std::string activeBuildName;
    std::uint64_t activeBuildBytes{};
    std::uint64_t totalProfileBytes{};
    std::uint64_t freeDiskBytes{};
    std::uint64_t reclaimableBytes{};
    CacheSpaceEstimate estimate;
    std::vector<CacheBuildEntry> builds;
    std::vector<std::string> staleNames;
    std::uint32_t unknownEntries{};
    std::uint32_t pendingBuilds{};
    bool cookActive{};
    bool sharedProfile{};
    bool hasUnsafePath{};
    std::string unsafeReason;
    std::uint64_t snapshotToken{};
};
struct CacheCleanupResult {
    bool ok{};
    std::uint32_t removedCount{};
    std::uint64_t reclaimedBytes{};
    std::vector<std::string> removedNames;
    std::string error;
};

std::string FormatByteSize(std::uint64_t bytes);
CacheSpaceEstimate EstimateBuildSpace(Detail detail, std::size_t seasonCount = 0,
                                      bool virtualTerrain = false, bool allWorlds = false);
bool IsBuildActiveForProfile(std::string_view profileId);
CacheInventory InspectCacheStorage(const fs::path& profileFolder, const fs::path& activeBuildPath,
                                   Detail detail, std::string_view profileId,
                                   bool inGameCookRunning = false, std::size_t seasonCount = 0,
                                   bool virtualTerrain = false, bool allWorlds = false);
CacheCleanupResult CleanStaleCacheBuilds(const fs::path& profileFolder, const fs::path& activeBuildPath,
                                         std::string_view profileId,
                                         std::span<const std::string> expectedNames,
                                         std::uint64_t expectedSnapshotToken,
                                         bool inGameCookRunning = false);

std::string Utf8(const fs::path& path);
fs::path FromUtf8(std::string_view text);
std::string ReadText(const fs::path& file);

enum ExitCode : int { Built = 0, Failed = 1, BadArguments = 2, Skipped = 3 };
} // namespace snan::autocook
