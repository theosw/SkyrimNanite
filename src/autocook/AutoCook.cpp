#include "AutoCook.h"
#include "core/Parallel.h"
#include "core/RestPoseRecipe.h"
#include "pipeline/ProfileSources.h"
#include "skse/Config.h"
#include "skse/SeasonTracker.h"
#include "world/SeasonSwaps.h"
#include "skse/SessionDiagnostics.h"
#include "world/EsmWorldScanner.h"
#include "world/Mo2Profile.h"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <KnownFolders.h>
#include <Psapi.h>
#include <ShlObj.h>
#include <SimpleIni.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cctype>
#include <format>
#include <fstream>
#include <mutex>
#include <set>
#include <unordered_set>
#include <xxhash.h>

namespace snan::autocook {
namespace {
// Raise this when the cooker writes something a finished build does not have yet.
constexpr std::string_view kBuildFormat = "one-click-3"; // Rebuild world.sfx and rescan BOS 3.x swaps.

std::string lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out)
        if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return out;
}
bool worldName(std::string_view name) {
    return !name.empty() && name.size() <= 255 && std::ranges::all_of(name, [](unsigned char c) {
        return std::isalnum(c) || c == '_';
    });
}
std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}
fs::path knownFolder(const GUID& id) {
    PWSTR raw{};
    fs::path result;
    if (SUCCEEDED(SHGetKnownFolderPath(id, 0, nullptr, &raw))) result = raw;
    CoTaskMemFree(raw);
    return result;
}
template <class F> void eachLine(std::string_view text, F f) {
    if (text.starts_with("\xef\xbb\xbf")) text.remove_prefix(3);
    while (!text.empty()) {
        const auto end = text.find('\n');
        if (const auto line = trim(text.substr(0, end)); !line.empty()) f(line);
        if (end == text.npos) return;
        text.remove_prefix(end + 1);
    }
}
// One value, with a trailing comment removed. The last assignment does not win, the first does,
// like the game's own reader.
std::string_view value(std::string_view text, std::string_view section, std::string_view key) {
    std::string_view found;
    bool inside = false, done = false;
    eachLine(text, [&](std::string_view line) {
        if (done || line.front() == ';' || line.front() == '#') return;
        if (line.front() == '[') {
            inside = lower(trim(line.substr(1, line.find(']') - 1))) == lower(section);
            return;
        }
        const auto split = line.find('=');
        if (!inside || split == line.npos || lower(trim(line.substr(0, split))) != lower(key)) return;
        found = trim(line.substr(split + 1));
        found = trim(found.substr(0, found.find_first_of(";#")));
        done = true;
    });
    return found;
}
class Key {
    std::uint64_t hash_ = 0;

public:
    void Text(std::string_view text) {
        const auto size = std::uint64_t(text.size());
        hash_ = XXH64(&size, sizeof(size), hash_);
        hash_ = XXH64(text.data(), text.size(), hash_);
    }
    void Number(std::uint64_t n) { hash_ = XXH64(&n, sizeof(n), hash_); }
    std::uint64_t Value() const { return hash_; }
};
template <class F> void list(const fs::path& pattern, F f) {
    WIN32_FIND_DATAW data{};
    const auto h = FindFirstFileExW(pattern.c_str(), FindExInfoBasic, &data, FindExSearchNameMatch, nullptr,
                                    FIND_FIRST_EX_LARGE_FETCH);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        f(std::wstring_view(data.cFileName), std::uint64_t(data.nFileSizeHigh) << 32 | data.nFileSizeLow,
          std::uint64_t(data.ftLastWriteTime.dwHighDateTime) << 32 | data.ftLastWriteTime.dwLowDateTime);
    } while (FindNextFileW(h, &data));
    FindClose(h);
}
bool isFile(const fs::path& path) {
    const auto a = GetFileAttributesW(path.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
bool isFolder(const fs::path& path) {
    const auto a = GetFileAttributesW(path.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}
void writeText(const fs::path& file, std::string_view text) {
    fs::create_directories(file.parent_path());
    auto temporary = file;
    temporary += L".tmp";
    {
        std::ofstream out(temporary, std::ios::binary);
        out.write(text.data(), std::streamsize(text.size()));
        out.close();
        if (!out) throw std::runtime_error("Cannot write " + Utf8(file));
    }
    if (!MoveFileExW(temporary.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING))
        throw std::system_error(int(GetLastError()), std::system_category(), "Cannot write " + Utf8(file));
}
std::uint64_t number(std::string_view text, int base = 10) {
    std::uint64_t n{};
    std::from_chars(text.data(), text.data() + text.size(), n, base);
    return n;
}
std::string oneLine(std::string_view text) {
    std::string out(text.substr(0, 400));
    for (auto& c : out)
        if (c == '\n' || c == '\r' || c == ';' || c == '#') c = ' ';
    return std::string(trim(out));
}
constexpr const wchar_t* kRequest = L"rebuild.txt";
constexpr const wchar_t* kFailure = L"failed.ini";
} // namespace

std::string Utf8(const fs::path& path) {
    const auto s = path.u8string();
    return {reinterpret_cast<const char*>(s.data()), s.size()};
}
fs::path FromUtf8(std::string_view text) {
    return std::u8string(reinterpret_cast<const char8_t*>(text.data()), text.size());
}
std::string ReadText(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

Detail ParseDetail(std::string_view text) {
    const auto s = lower(trim(text));
    return s == "high" ? Detail::High : s == "balanced" ? Detail::Balanced : Detail::Auto;
}
const char* Name(Detail detail) {
    return detail == Detail::High ? "high" : detail == Detail::Balanced ? "balanced" : "auto";
}

Settings Settings::Load(const fs::path& ini, const fs::path& own) {
    Settings s;
    for (const auto& file : {ini, skse::CustomIni(ini), GlobalSettings(), own}) {
        if (file.empty()) continue;
        CSimpleIniA in(true);
        if (in.LoadFile(file.c_str()) < 0) continue;
        constexpr auto section = "Cache";
        s.automatic = in.GetBoolValue(section, "AutoBuild", s.automatic);
        s.seasons = in.GetBoolValue(section, "BakeSeasons", s.seasons);
        s.virtualTerrain = in.GetBoolValue("SkyrimNanite", "VirtualTerrain", s.virtualTerrain);
        s.visited = in.GetBoolValue(section, "AutoCookVisitedWorlds", s.visited);
        s.inGameCook = in.GetBoolValue(section, "AutoCookInGame", s.inGameCook);
        if (const char* v = in.GetValue(section, "Detail")) s.detail = ParseDetail(v);
        if (const char* v = in.GetValue(section, "CachePath"); v && *trim(v).data()) {
            const auto path = FromUtf8(trim(v));
            if (path.is_absolute()) s.location = path;
        }
        if (const char* v = in.GetValue(section, "LogPath")) {
            const auto text = trim(v);
            const auto path = FromUtf8(text);
            // An empty value in a later file goes back to the usual folder.
            s.logsWithCache = lower(text) == "cache";
            s.logs = path.is_absolute() ? path : fs::path{};
        }
        if (const char* v = in.GetValue(section, "Worlds"); v && !trim(v).empty()) {
            s.worlds.clear();
            s.discover = false;
            s.allWorlds = false;
            for (std::string_view rest = v; !rest.empty();) {
                const auto comma = rest.find(',');
                const auto name = trim(rest.substr(0, comma));
                // These end up on a command line.
                if (lower(name) == "auto") {
                    s.discover = true;
                } else if (lower(name) == "all") {
                    s.discover = true;
                    s.allWorlds = true;
                } else if (worldName(name)) {
                    const auto id = lower(name);
                    // The other steps know this one by name.
                    auto world = id == "tamriel" || id == "0x3c" || id == "0x0000003c" || id == "0000003c" ? "Tamriel" : std::string(name);
                    if (std::ranges::none_of(s.worlds, [&](const auto& w) { return lower(w) == lower(world); }))
                        s.worlds.push_back(std::move(world));
                }
                if (comma == rest.npos) break;
                rest.remove_prefix(comma + 1);
            }
            if (s.discover || s.worlds.empty()) {
                auto defaults = Settings{}.worlds;
                for (auto& extra : s.worlds)
                    if (std::ranges::none_of(defaults, [&](const auto& w) { return lower(w) == lower(extra); }))
                        defaults.push_back(std::move(extra));
                s.worlds = std::move(defaults);
            }
        }
        if (const char* v = in.GetValue(section, "ExcludeWorlds")) {
            s.excludeWorlds.clear();
            for (std::string_view rest = v; !rest.empty();) {
                const auto sep = rest.find_first_of(",;");
                const auto name = trim(rest.substr(0, sep));
                if (worldName(name)) {
                    const auto id = lower(name);
                    auto world = id == "tamriel" || id == "0x3c" || id == "0x0000003c" || id == "0000003c" ? "Tamriel" : std::string(name);
                    if (std::ranges::none_of(s.excludeWorlds, [&](const auto& w) { return lower(w) == lower(world); }))
                        s.excludeWorlds.push_back(std::move(world));
                }
                if (sep == rest.npos) break;
                rest.remove_prefix(sep + 1);
            }
        }
    }
    return s;
}

Game FindGame(const fs::path& folder, std::optional<Store> store, std::optional<bool> vr) {
    return FindGame(folder, knownFolder(FOLDERID_LocalAppData), knownFolder(FOLDERID_Documents) / L"My Games", store, vr);
}

Game FindGame(const fs::path& folder, const fs::path& local, const fs::path& myGames,
              std::optional<Store> store, std::optional<bool> vr) {
    Game g{folder / L"Data"};
    const auto readProfile = [&](const wchar_t* name) {
        if (g.pluginLists.empty() && isFile(local / name / L"plugins.txt")) g.pluginLists = local / name;
        if (g.prefs.empty() && isFile(myGames / name / L"SkyrimPrefs.ini")) g.prefs = myGames / name / L"SkyrimPrefs.ini";
    };
    const bool isVr = vr ? *vr : isFile(folder / L"SkyrimVR.exe");
    if (isVr) {
        readProfile(L"Skyrim VR");
        g.vrOrder = myGames / L"Skyrim VR/SKSE/SkyrimNanite-LoadedOrder.txt";
    } else if (store ? *store == Store::GOG : isFile(folder / L"Galaxy64.dll")) {
        // Before a GOG profile has been initialized, the unsuffixed files can belong to a separate Steam install.
        readProfile(L"Skyrim Special Edition GOG");
    } else {
        if (!store && isFile(folder / L"EOSSDK-Win64-Shipping.dll")) readProfile(L"Skyrim Special Edition EPIC");
        readProfile(L"Skyrim Special Edition");
    }
    return g;
}

// A virtual file system answers questions about its handles with the virtual name. The memory manager
// still knows which file is mapped.
fs::path mappedPath(HANDLE file) {
    fs::path result;
    const auto section = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!section) return result;
    if (const auto view = MapViewOfFile(section, FILE_MAP_READ, 0, 0, 1)) {
        std::wstring name(32768, 0);
        name.resize(K32GetMappedFileNameW(GetCurrentProcess(), view, name.data(), DWORD(name.size())));
        wchar_t drives[512]{};
        if (!name.empty() && GetLogicalDriveStringsW(511, drives))
            for (const wchar_t* d = drives; *d && result.empty(); d += wcslen(d) + 1) {
                const wchar_t letter[]{d[0], L':', 0};
                wchar_t device[512]{};
                if (!QueryDosDeviceW(letter, device, 512)) continue;
                const std::wstring prefix = std::wstring(device) + L'\\';
                if (name.starts_with(prefix)) result = std::wstring(letter) + L'\\' + name.substr(prefix.size());
            }
        UnmapViewOfFile(view);
    }
    CloseHandle(section);
    return result;
}

fs::path PhysicalPath(const fs::path& file) {
    const auto readable = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, 0, nullptr);
    if (readable != INVALID_HANDLE_VALUE) {
        auto real = mappedPath(readable);
        CloseHandle(readable);
        if (!real.empty()) return real;
    }
    const auto h = CreateFileW(file.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    std::wstring name(1024, 0);
    auto n = GetFinalPathNameByHandleW(h, name.data(), DWORD(name.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (n > name.size()) {
        name.resize(n);
        n = GetFinalPathNameByHandleW(h, name.data(), DWORD(name.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    }
    CloseHandle(h);
    if (!n || n >= name.size()) return {};
    name.resize(n);
    if (name.starts_with(L"\\\\?\\UNC\\")) return L"\\\\" + name.substr(8);
    if (name.starts_with(L"\\\\?\\")) name.erase(0, 4);
    return name;
}

std::optional<ModOrganizer> FindModOrganizer(const Game& game) {
    if (!GetModuleHandleW(L"usvfs_x64.dll") || game.pluginLists.empty()) return {};
    const auto list = PhysicalPath(game.pluginLists / L"plugins.txt");
    if (list.empty()) return {};
    ModOrganizer m;
    const auto profile = list.parent_path(), profiles = profile.parent_path();
    m.base = profiles.parent_path();
    m.profile = Utf8(profile.filename());
    if (lower(Utf8(profiles.filename())) != "profiles" || !isFolder(m.base / L"mods") || !isFolder(m.base / L"overwrite") ||
        !isFile(profile / L"modlist.txt"))
        return {};
    // A list can keep its mods elsewhere and still have an empty folder here. This plugin is one of them.
    const auto own = PhysicalPath(game.data / L"SKSE" / L"Plugins" / L"SkyrimNanite.dll");
    const auto inside = lower(Utf8(own));
    if (!inside.starts_with(lower(Utf8(m.base / L"mods")) + '\\') &&
        !inside.starts_with(lower(Utf8(m.base / L"overwrite")) + '\\') &&
        !inside.starts_with(lower(Utf8(game.data)) + '\\'))
        return {};
    return m;
}

std::string ProfileId(const Game& game, const std::optional<ModOrganizer>& mo2) {
    auto place = lower(Utf8(mo2 ? mo2->base / L"profiles" / FromUtf8(mo2->profile) : game.data.parent_path()));
    // Keep Skyrim VR profiles and caches separate from desktop SE/AE even if an MO2 profile name or folder matches.
    if (game.vrOrder) place += "|skyrimvr";
    std::string name;
    for (const unsigned char c : mo2 ? mo2->profile : std::string("Skyrim"))
        if (std::isalnum(c) && c < 128) name += char(c);
        else if (!name.empty() && name.back() != '-') name += '-';
    while (name.ends_with('-')) name.pop_back();
    if (name.empty()) name = "Profile";
    if (name.size() > 32) name.resize(32);
    return std::format("{}-{:08x}", name, std::uint32_t(XXH64(place.data(), place.size(), 0)));
}

std::vector<std::string> SeasonsToBake(std::string_view text, const fs::path& rules) {
    using Tracker = skse::SeasonTracker;
    Tracker calendar;
    calendar.Settings(text); // SoS creates its INI after SKSEPlugin_Load. Empty selects its default calendar.
    std::vector<std::string> result;
    for (auto season : {Tracker::Winter, Tracker::Spring, Tracker::Summer, Tracker::Autumn}) {
        if (!calendar.Uses(season)) continue;
        const std::string name(Tracker::Folder(season));
        if (season == Tracker::Spring || season == Tracker::Summer) {
            if (rules.empty()) continue;
            const world::SeasonSwaps swaps(name, text);
            if (!swaps.InWorld("Tamriel")) continue;
            bool found = false;
            list(rules / FromUtf8("*_" + name + ".ini"), [&](std::wstring_view file, auto, auto) {
                if (!found) found = swaps.HasRules(ReadText(rules / file));
            });
            if (!found) continue;
        }
        result.push_back(name);
    }
    return result;
}

std::string SeasonNotice(const fs::path& data, const fs::path& world, std::string_view season, bool baked) {
    if (!world::IsSeason(season)) return {};
    if (!baked && (season == "spr" || season == "sum")) {
        const auto planned = SeasonsToBake(ReadText(data / L"SKSE/Plugins/po3_SeasonsOfSkyrim.ini"), data / L"Seasons");
        if (!std::ranges::contains(planned, season)) return {};
    }
    const auto dir = baked ? world / season : world;
    const auto name = season == "win" ? "Winter" : season == "spr" ? "Spring" : season == "sum" ? "Summer" : "Autumn";
    std::string notice;
    if (!baked)
        notice = std::format("{} has no cached folder ({}). Using unseasoned Tamriel.", name, season);
    else
        notice = ReadText(dir / "season.txt");

    // Skyrim's terrain can change independently of our cache. Check for loose xLODGen
    // diffuse tiles only at build/load time. Packed textures are invisible to Win32.
    if ((season == "win" || season == "aut") && !isFile(dir / "world.svt")) {
        const auto pattern = data / "Textures/Terrain/Tamriel" / FromUtf8(std::format("Tamriel.*.{}.dds", season));
        WIN32_FIND_DATAW tile{};
        const auto h = FindFirstFileExW(pattern.c_str(), FindExInfoBasic, &tile, FindExSearchNameMatch, nullptr, 0);
        if (h != INVALID_HANDLE_VALUE) FindClose(h);
        else {
            if (!notice.empty()) notice += '\n';
            notice += std::format("{} terrain LOD: no loose seasonal textures detected. Generate seasonal terrain "
                                  "with xLODGen if the ground does not match.", name);
        }
    }
    return notice;
}

bool SimpleSnow(std::string_view text) { return value(text, "Display", "bEnableImprovedSnow") == "0"; }

Plan MakePlan(const Game& game, const Settings& settings) {
    Plan plan;
    plan.detail = settings.detail;
    plan.worlds = settings.worlds;
    plan.excludeWorlds = settings.excludeWorlds;
    plan.discover = settings.discover;
    plan.allWorlds = settings.discover && settings.allWorlds;
    plan.visited = settings.discover && settings.visited;
    plan.automatic = settings.automatic;
    plan.virtualTerrain = settings.virtualTerrain;
    // Like Mo2Profile::selectFiles, the game loads these masters whenever present,
    // even when plugins.txt omits them. Filter before hashing and scheduling so
    // both the launcher and builder agree on exactly which worlds to expect.
    std::erase_if(plan.worlds, [&](const auto& world) {
        const auto name = lower(world);
        if (std::ranges::any_of(plan.excludeWorlds, [&](const auto& ex) { return lower(ex) == name; }))
            return true;
        return (name == "dlc2solstheimworld" && !isFile(game.data / L"Dragonborn.esm")) ||
               (name == "dlc01falmervalley" && !isFile(game.data / L"Dawnguard.esm"));
    });
    if (!game.prefs.empty()) plan.snow = SimpleSnow(ReadText(game.prefs));
    const auto plugins = game.data / L"SKSE" / L"Plugins";
    if (settings.seasons && isFile(plugins / L"po3_SeasonsOfSkyrim.dll")) {
        const auto ini = plugins / L"po3_SeasonsOfSkyrim.ini";
        const auto text = ReadText(ini);
        plan.seasons = SeasonsToBake(text, game.data / L"Seasons");
        plan.winterUpdatePending = std::ranges::contains(plan.worlds, "Tamriel") &&
            std::ranges::contains(plan.seasons, "win") && world::SeasonSwaps::UsesGeneratedList(text) &&
            (!isFile(ini) || !isFile(game.data / L"Seasons/MainFormSwap_WIN.ini"));
    }
    return plan;
}

const wchar_t* BuilderIntroduction(const Plan& plan, bool again, std::string_view reason) {
    if (reason == visitReason) return L"Building distant scenery for the new lands you visited. Skyrim starts when it is done.";
    if (plan.winterUpdatePending)
        return L"Seasons of Skyrim writes its winter snow list on first launch. Next time you start Skyrim, "
               L"SkyrimNanite will reuse this build for a winter update.";
    if (reason == restPoseReason)
        return L"Updating trees and grass to restore missing geometry. Unchanged models and textures are used again. "
               L"Skyrim starts when it is done.";
    if (again) return L"Your mods, load order or settings changed. Unchanged models and textures are used again. Skyrim starts when it is done.";
    return L"SkyrimNanite draws far away trees, buildings and grass from your own mods. This happens once, "
           L"then Skyrim starts. Shift+Home or Ctrl+Shift+N opens the settings in the game.";
}

std::string WinterRestartNotice(const Plan& plan, const fs::path& tamriel) {
    if (!std::ranges::contains(plan.seasons, "win")) return {};
    const auto baked = ReadText(tamriel / "win/season.txt");
    if (!plan.winterUpdatePending && !baked.contains("MainFormSwap_WIN.ini")) return {};
    return "Restart Skyrim once for full winter snow on distant rocks and buildings.";
}

namespace {
std::uint32_t localId(std::uint32_t id) {
    return id & ((id >> 24) == 0xfe ? 0xfffu : 0xffffffu);
}
bool valid(const Candidate& w) {
    return w.id && w.id < 0xff000000 && worldName(w.editor) && !w.owner.empty() && w.owner.size() <= 255 &&
           w.owner.find_first_of("\r\n\t\\/:") == w.owner.npos;
}
bool contains(std::span<const Candidate> list, const Candidate& w) {
    return std::ranges::any_of(list, [&](const auto& x) { return x.SameWorld(w); });
}
Candidates readList(const fs::path& file) {
    Candidates result;
    eachLine(ReadText(file), [&](std::string_view line) {
        if (line.size() < 12 || line[8] != '\t') return;
        Candidate w;
        auto [end, ec] = std::from_chars(line.data(), line.data() + 8, w.id, 16);
        const auto tab = line.find('\t', 9);
        if (ec != std::errc{} || end != line.data() + 8 || tab == line.npos) return;
        w.editor = line.substr(9, tab - 9);
        w.owner = line.substr(tab + 1);
        if (valid(w) && !contains(result, w)) result.push_back(std::move(w));
    });
    return result;
}
void writeList(const fs::path& file, std::span<const Candidate> worlds) {
    std::string text;
    for (const auto& w : worlds)
        if (valid(w)) text += std::format("{:08X}\t{}\t{}\r\n", w.id, w.editor, w.owner);
    writeText(file, text);
}
bool persistVisit(const fs::path& profile, const Candidate& world) noexcept {
    try {
        static std::mutex writing;
        const std::lock_guard lock(writing);
        auto visits = LoadVisits(profile);
        if (contains(visits, world)) return true;
        visits.push_back(world);
        SaveVisits(profile, visits);
        return true;
    } catch (...) {
        // A read-only or full drive must never interrupt play.
        OutputDebugStringW(L"SkyrimNanite: could not save a visited world.\n");
        return false;
    }
}
struct Visit { fs::path profile; Candidate world; };
void CALLBACK recordVisit(PTP_CALLBACK_INSTANCE, void* raw) noexcept {
    std::unique_ptr<Visit> visit(static_cast<Visit*>(raw));
    (void)persistVisit(visit->profile, visit->world);
}
} // namespace

bool Candidate::SameWorld(const Candidate& other) const {
    return localId(id) == localId(other.id) && lower(owner) == lower(other.owner) && lower(editor) == lower(other.editor);
}
Candidates LoadCandidates(const fs::path& build) { return readList(build / L"visit_candidates.txt"); }
void SaveCandidates(const fs::path& build, std::span<const Candidate> worlds) {
    writeList(build / L"visit_candidates.txt", worlds);
}
Candidates LoadVisits(const fs::path& profile) { return readList(profile / L"visited_worlds.txt"); }
void SaveVisits(const fs::path& profile, std::span<const Candidate> worlds) {
    writeList(profile / L"visited_worlds.txt", worlds);
}
bool QueueVisit(const fs::path& profile, const Candidate& world) noexcept try {
    if (profile.empty() || !valid(world)) return false;
    auto* visit = new Visit{profile, world};
    if (TrySubmitThreadpoolCallback(recordVisit, visit, nullptr)) return true;
    delete visit;
    return false;
} catch (...) { return false; }
bool RecordVisitNow(const fs::path& profile, const Candidate& world) noexcept {
    if (profile.empty() || !valid(world)) return false;
    return persistVisit(profile, world);
}

std::vector<std::string> FilterExplicitWorlds(const Plan& plan, const std::vector<world::WorldspaceSummary>& worlds) {
    if (plan.excludeWorlds.empty() || plan.worlds.empty()) return plan.worlds;
    std::unordered_set<std::uint32_t> excludedIds;
    std::unordered_set<std::string> excludedNames;
    for (const auto& spec : plan.excludeWorlds) {
        excludedNames.insert(lower(spec));
        try { excludedIds.insert(world::ResolveWorldspaceSpec(worlds, spec)); }
        catch (const std::runtime_error&) {}
    }
    std::vector<std::string> kept;
    kept.reserve(plan.worlds.size());
    for (const auto& spec : plan.worlds) {
        if (excludedNames.contains(lower(spec))) continue;
        bool excluded = false;
        try { excluded = excludedIds.contains(world::ResolveWorldspaceSpec(worlds, spec)); }
        catch (const std::runtime_error&) {}
        if (!excluded) kept.push_back(spec);
    }
    return kept;
}

Selection SelectWorlds(const Plan& plan, const std::vector<world::WorldspaceSummary>& worlds,
                       std::span<const Candidate> visits) {
    Selection result;
    if (!plan.discover) return result;
    std::unordered_set<std::uint32_t> selected, excluded;
    std::unordered_set<std::string> excludedNames;
    for (const auto& spec : plan.worlds) {
        try { selected.insert(world::ResolveWorldspaceSpec(worlds, spec)); }
        catch (const std::runtime_error&) {} // The explicit cook will report a missing or ambiguous world.
    }
    for (const auto& spec : plan.excludeWorlds) {
        excludedNames.insert(lower(spec));
        try { excluded.insert(world::ResolveWorldspaceSpec(worlds, spec)); }
        catch (const std::runtime_error&) {}
    }
    // Order from EnumerateWorldspaces: Tamriel, then most active references first.
    // Empty padding can add thousands of grid cells. Require authored LAND and placements.
    unsigned automatic = 0;
    for (const auto& w : worlds) {
        if (!w.hasLodCandidate || (w.flags & 0x30u) || w.landCellCount < 64 || w.refCount < 1000) continue;
        if (excluded.contains(w.formId) || excludedNames.contains(lower(w.editorId))) continue;
        Candidate c{w.formId, w.editorId, w.ownerPlugin};
        if (!valid(c)) continue;
        const bool visited = plan.visited && contains(visits, c);
        if (visited) result.visited.push_back(c);
        if (selected.contains(c.id)) continue;
        const bool large = plan.allWorlds || (w.landCellCount >= 512 && w.refCount >= 25000 && automatic < 3);
        if (large && !plan.allWorlds) ++automatic;
        if (large || visited) result.cook.push_back(c);
        else if (plan.visited) result.remaining.push_back(c);
    }
    return result;
}

namespace {
// Append to the published one-click-3 key. This recognizes a recipe-only
// upgrade without enumerating the profile a second time under the loader lock.
std::uint64_t withRestPoseRecipe(std::uint64_t inputs) {
    return XXH64(&kRestPoseRecipe, sizeof(kRestPoseRecipe), inputs);
}
} // namespace

bool IsRestPoseUpgrade(std::uint64_t previous, std::uint64_t current) {
    return previous != current && withRestPoseRecipe(previous) == current;
}

std::uint64_t InputKey(const Game& game, const Plan& plan) {
    Key key;
    key.Text(kBuildFormat);
    key.Text(Name(plan.detail));
    key.Number(plan.snow);
    if (plan.virtualTerrain) key.Text("virtual-terrain-3");
    if (plan.discover) {
        key.Text("auto-worlds-1");
        key.Number(plan.visited);
    }
    if (plan.allWorlds) key.Text("all-worlds-1");
    for (const auto* names : {&plan.seasons, &plan.worlds}) {
        key.Number(names->size());
        for (const auto& name : *names) key.Text(lower(name));
    }
    if (!plan.excludeWorlds.empty()) {
        auto sorted = plan.excludeWorlds;
        for (auto& name : sorted) name = lower(name);
        std::ranges::sort(sorted);
        key.Text("exclude-worlds-1");
        key.Number(sorted.size());
        for (const auto& name : sorted) key.Text(name);
    }
    // The order of all plugins and which of them load. Comments and line endings do not matter.
    for (const auto& file : {game.pluginLists / L"plugins.txt", game.data.parent_path() / L"Skyrim.ccc"}) {
        key.Number(0);
        eachLine(ReadText(file), [&](std::string_view line) {
            if (line.front() != '#' && line.front() != ';') key.Text(lower(line));
        });
    }
    if (game.vrOrder) {
        key.Text("skyrim-vr-1");
        for (const auto& name : world::VrMasters(*game.vrOrder)) key.Text(name);
    }
    // Directory order differs between file systems.
    std::set<std::string> names;
    const auto add = [&](std::wstring_view name, std::uint64_t size, std::uint64_t written, bool content) {
        auto text = lower(Utf8(fs::path(name)));
        if (content) text += std::format("|{}|{}", size, written);
        names.insert(std::move(text));
    };
    // Some lists have a plugin that writes these again at every start, unchanged and with a new date.
    const auto addText = [&](const fs::path& folder, std::wstring_view name) {
        const auto text = ReadText(folder / name);
        add(std::format(L"{}|{:016x}", name, XXH64(text.data(), text.size(), 0)), 0, 0, false);
    };
    // BOS sorts case-sensitive filenames. Retain their spelling and folder,
    // and refresh only profiles with swap files when the reader changes.
    const auto addSwap = [&](const fs::path& relative) {
        const auto text = ReadText(game.data / relative);
        names.insert(std::format("bos-4|{}|{:016x}", Utf8(relative), XXH64(text.data(), text.size(), 0)));
    };
    // A changed plugin or archive that the bake used is found through world.ssrc. This only has to notice new ones.
    list(game.data / L"*", [&](std::wstring_view name, std::uint64_t size, std::uint64_t written) {
        const auto text = lower(Utf8(fs::path(name)));
        if (text.ends_with(".bsa") || text.ends_with(".esp") || text.ends_with(".esm") || text.ends_with(".esl"))
            add(name, size, written, false);
        else if (text.ends_with(".ini") && text.contains("_swap")) addSwap(name);
    });
    list(game.data / L"BaseObjectSwapper" / L"*.ini", [&](std::wstring_view name, std::uint64_t, std::uint64_t) {
        if (lower(Utf8(fs::path(name))).contains("_swap")) addSwap(fs::path(L"BaseObjectSwapper") / name);
    });
    if (!plan.seasons.empty())
        list(game.data / L"Seasons" / L"*.ini", [&](std::wstring_view name, std::uint64_t, std::uint64_t) {
            // Rewritten with every save.
            if (lower(Utf8(fs::path(name))) != "serialization.ini") addText(game.data / L"Seasons", name);
        });
    const auto plugins = game.data / L"SKSE" / L"Plugins";
    for (const auto* dll : {L"po3_BaseObjectSwapper.dll", L"po3_SeasonsOfSkyrim.dll"})
        list(plugins / dll, [&](std::wstring_view name, std::uint64_t size, std::uint64_t written) { add(name, size, written, true); });
    key.Number(names.size());
    for (const auto& name : names) key.Text(name);
    if (!plan.seasons.empty()) {
        key.Text("season-notices-1"); // Existing seasonal builds lack winter provenance.
        key.Text("seasonal-grass-2"); // Refresh fallback grass without invalidating non-seasonal builds.
        // The whole file, since most of it decides what is swapped. The plugin rewrites it unchanged.
        eachLine(ReadText(plugins / L"po3_SeasonsOfSkyrim.ini"), [&](std::string_view line) {
            if (line.front() != '#' && line.front() != ';') key.Text(lower(line));
        });
    }
    std::uint64_t cells = 0, bytes = 0, newest = 0;
    list(game.data / L"Grass" / L"*.cgid", [&](std::wstring_view, std::uint64_t size, std::uint64_t written) {
        ++cells;
        bytes += size;
        newest = std::max(newest, written);
    });
    key.Number(cells);
    key.Number(bytes);
    key.Number(newest);
    return withRestPoseRecipe(key.Value());
}

fs::path UserFolder() {
    // Tests and automation keep their files away from the real ones.
    wchar_t own[1024]{};
    if (const auto n = GetEnvironmentVariableW(L"SKYRIMNANITE_USER_FOLDER", own, 1024); n && n < 1024) return own;
    return knownFolder(FOLDERID_LocalAppData) / L"SkyrimNanite";
}
fs::path OwnSettings(std::string_view id) { return UserFolder() / FromUtf8(std::string(id) + ".ini"); }
fs::path GlobalSettings() { return UserFolder() / L"settings.ini"; }
fs::path LogFolder(const Settings& s) {
    if (s.logsWithCache && !s.location.empty()) return s.location / L"Logs";
    if (!s.logs.empty()) return s.logs;
    return UserFolder() / L"Logs";
}

std::uint64_t FreeSpace(const fs::path& folder) {
    for (auto p = folder; !p.empty(); p = p.parent_path()) {
        ULARGE_INTEGER free{};
        if (isFolder(p)) return GetDiskFreeSpaceExW(p.c_str(), &free, nullptr, nullptr) ? free.QuadPart : 0;
        if (p == p.parent_path()) break;
    }
    return 0;
}
std::uint64_t SpaceNeeded(Detail detail) { return (detail == Detail::Balanced ? 6 : 12) * kGiB; }

bool Representable(const fs::path& folder) {
    wchar_t page[8]{};
    GetLocaleInfoEx(LOCALE_NAME_SYSTEM_DEFAULT, LOCALE_IDEFAULTANSICODEPAGE, page, 8);
    const auto code = UINT(_wtoi(page));
    if (!code || code == CP_UTF8) return true;
    BOOL replaced{};
    const auto& text = folder.native();
    return WideCharToMultiByte(code, WC_NO_BEST_FIT_CHARS, text.data(), int(text.size()), nullptr, 0, nullptr, &replaced) > 0 &&
           !replaced;
}

fs::path PickDrive(const std::vector<Drive>& drives) {
    for (const auto& drive : drives)
        if (drive.free >= kComfortable) return drive.folder;
    const auto best = std::ranges::max_element(drives, {}, &Drive::free);
    return best == drives.end() ? fs::path{} : best->folder;
}

bool Writable(const fs::path& folder) {
    auto place = folder;
    while (!isFolder(place) && place != place.parent_path()) place = place.parent_path();
    const auto h = CreateFileW(place.c_str(), FILE_ADD_SUBDIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    CloseHandle(h);
    return true;
}

fs::path ChooseDrive(const std::vector<Drive>& usual, const OtherDrives& others, std::string_view id) {
    const auto built = [&](const std::vector<Drive>& drives) {
        const auto found = std::ranges::find_if(drives, [&](const Drive& d) { return LoadRecord(d.folder / FromUtf8(id)).has_value(); });
        return found == drives.end() ? fs::path{} : found->folder;
    };
    if (auto folder = built(usual); !folder.empty()) return folder;
    auto rest = others();
    if (auto folder = built(rest); !folder.empty()) return folder;
    std::ranges::stable_sort(rest, std::ranges::greater{}, &Drive::free);
    auto all = usual;
    all.insert(all.end(), rest.begin(), rest.end());
    return PickDrive(all);
}

fs::path ChooseLocation(const Settings& settings, const fs::path& gameFolder, std::string_view id) {
    if (!settings.location.empty()) return settings.location;
    std::vector<Drive> usual;
    const auto offer = [](std::vector<Drive>& drives, const fs::path& folder) {
        if (Representable(folder)) drives.push_back({folder, FreeSpace(folder)});
    };
    offer(usual, UserFolder() / L"Cache");
    offer(usual, gameFolder.root_path() / L"SkyrimNaniteCache");
    return ChooseDrive(usual, [&] {
        std::vector<Drive> others;
        const auto letters = GetLogicalDrives();
        for (int i = 0; i < 26; ++i) {
            const fs::path root = std::wstring{wchar_t(L'A' + i), L':', L'\\'};
            if (!(letters >> i & 1) || GetDriveTypeW(root.c_str()) != DRIVE_FIXED) continue;
            if (lower(Utf8(root)) == lower(Utf8(gameFolder.root_path()))) continue;
            if (const auto folder = root / L"SkyrimNaniteCache"; Writable(folder)) offer(others, folder);
        }
        return others;
    }, id);
}

std::optional<Record> LoadRecord(const fs::path& folder) {
    const auto text = ReadText(folder / L"cache.ini");
    Record r;
    r.build = value(text, "Cache", "Build");
    if (r.build.empty() || r.build.find_first_of("\\/:.") != r.build.npos || !isFolder(folder / FromUtf8(r.build))) return {};
    r.key = number(value(text, "Cache", "Key"), 16);
    r.detail = ParseDetail(value(text, "Cache", "Detail"));
    r.rebuiltFor = value(text, "Cache", "RebuiltFor");
    r.bytes = number(value(text, "Cache", "Bytes"));
    r.seconds = std::uint32_t(number(value(text, "Cache", "Seconds")));
    r.failedMeshes = std::uint32_t(number(value(text, "Cache", "MissingMeshes")));
    r.failedPlacements = std::uint32_t(number(value(text, "Cache", "MissingPlacements")));
    r.finished = value(text, "Cache", "Finished");
    r.identityWarning = value(text, "Cache", "IdentityWarning");
    return r;
}
void SaveRecord(const fs::path& folder, const Record& r) {
    writeText(folder / L"cache.ini",
              std::format("; Written by SkyrimNanite. Delete this folder to build the distance again.\r\n[Cache]\r\nBuild={}\r\n"
                          "Key={:016x}\r\nDetail={}\r\nRebuiltFor={}\r\nBytes={}\r\nSeconds={}\r\nMissingMeshes={}\r\n"
                          "MissingPlacements={}\r\nFinished={}\r\n{}",
                          r.build, r.key, Name(r.detail), oneLine(r.rebuiltFor), r.bytes, r.seconds, r.failedMeshes,
                          r.failedPlacements, r.finished,
                          r.identityWarning.empty() ? "" : "IdentityWarning=" + oneLine(r.identityWarning) + "\r\n"));
}
std::uint64_t FailureFingerprint(const Game& game) {
    // Hashes plugin/archive sizes and write times so fixing a broken .esp/.bsa in place
    // clears a cached build failure without changing InputKey for valid caches.
    std::set<std::string> entries;
    list(game.data / L"*", [&](std::wstring_view name, std::uint64_t size, std::uint64_t written) {
        const auto text = lower(Utf8(fs::path(name)));
        if (text.ends_with(".bsa") || text.ends_with(".esp") || text.ends_with(".esm") || text.ends_with(".esl"))
            entries.insert(std::format("{}|{}|{}", text, size, written));
    });
    Key key;
    key.Text("failure-content-1");
    key.Number(entries.size());
    for (const auto& entry : entries) key.Text(entry);
    const auto h = key.Value();
    return h ? h : 1ull; // Reserve 0 as the legacy-unset sentinel.
}
std::optional<Failure> LoadFailure(const fs::path& folder) {
    const auto text = ReadText(folder / kFailure);
    const auto key = value(text, "Failed", "Key");
    // A fixed builder can retry even when its successful outputs use the same cache format.
    if (key.empty() || value(text, "Failed", "Version") != skse::diagnostics::Version()) return {};
    const auto content = value(text, "Failed", "Content");
    return Failure{number(key, 16), std::string(value(text, "Failed", "Message")),
                   content.empty() ? 0ull : number(content, 16)};
}
void SaveFailure(const fs::path& folder, const Failure& f) {
    auto text = std::format("[Failed]\r\nVersion={}\r\nKey={:016x}\r\n", skse::diagnostics::Version(), f.key);
    if (f.contentHash) text += std::format("Content={:016x}\r\n", f.contentHash);
    text += std::format("Message={}\r\n", oneLine(f.message));
    writeText(folder / kFailure, text);
}
bool IsDriverReset(std::uint32_t reason) {
    return reason == 0x887A0006u || reason == 0x887A0007u || reason == 0x887A0020u;
}
std::optional<GpuHang> LoadGpuHang(const fs::path& folder) {
    const auto text = ReadText(folder / L"gpu-hang.ini");
    GpuHang h;
    h.count = std::uint32_t(number(value(text, "GpuHang", "Count")));
    if (!h.count) return {};
    h.reason = std::uint32_t(number(value(text, "GpuHang", "Reason"), 16));
    h.detail = ParseDetail(value(text, "GpuHang", "Detail"));
    h.build = value(text, "GpuHang", "Build");
    return h;
}
GpuHang RecordGpuHang(const fs::path& folder, std::uint32_t reason, Detail detail, std::string_view build) {
    auto h = LoadGpuHang(folder).value_or(GpuHang{});
    // A High reset stays on record. A later reset of the Balanced build made because of it must not hide it.
    const bool kept = h.count && h.detail == Detail::High && IsDriverReset(h.reason);
    if (!kept || (detail == Detail::High && IsDriverReset(reason))) {
        h.reason = reason;
        h.detail = detail;
        h.build = oneLine(build);
    }
    ++h.count;
    writeText(folder / L"gpu-hang.ini",
              std::format("; Written by SkyrimNanite when the graphics driver reset while drawing. With Detail=auto a\r\n"
                          "; reset on High builds Balanced from then on. Choose High in the game's settings, or delete\r\n"
                          "; this file, to try High again.\r\n[GpuHang]\r\nCount={}\r\nReason={:08X}\r\nDetail={}\r\nBuild={}\r\n",
                          h.count, h.reason, Name(h.detail), h.build));
    return h;
}
Detail AutoDetail(std::uint64_t vram, const std::optional<GpuHang>& hang) {
    if (vram < (19ull << 29)) return Detail::Balanced; // 9.5 GB, as cards report a little less.
    if (hang && hang->detail == Detail::High && IsDriverReset(hang->reason)) return Detail::Balanced;
    return Detail::High;
}
bool ReportDriverReset(const fs::path& folder, std::uint32_t reason, const Record& drawn, Detail chosen) {
    RecordGpuHang(folder, reason, drawn.detail, drawn.build);
    if (!IsDriverReset(reason) || chosen != Detail::Auto || drawn.detail != Detail::High) return false;
    if (RebuildReason(folder).empty())
        RequestRebuild(folder, std::format("The graphics driver reset (0x{:08X}) while drawing High detail, so "
                                           "automatic detail builds Balanced", reason));
    return true;
}

std::string RebuildReason(const fs::path& folder) { return oneLine(ReadText(folder / kRequest)); }
void RequestRebuild(const fs::path& folder, std::string_view reason) { writeText(folder / kRequest, oneLine(reason)); }
bool ReportMismatch(const fs::path& folder, std::string_view reason) {
    // Building again for the same reason would end up here again.
    if (const auto record = LoadRecord(folder); !record || record->rebuiltFor == oneLine(reason)) return false;
    if (RebuildReason(folder).empty()) RequestRebuild(folder, reason);
    return true;
}
void ClearRequests(const fs::path& folder) {
    DeleteFileW((folder / kRequest).c_str());
    DeleteFileW((folder / kFailure).c_str());
}

std::vector<fs::path> WorldFolders(const fs::path& build) {
    std::vector<fs::path> found;
    std::error_code ec;
    for (const auto& world : fs::directory_iterator(build, ec)) {
        if (!isFile(world.path() / L"world.ssrc")) continue;
        found.push_back(world.path());
        for (const auto* season : {L"win", L"spr", L"sum", L"aut"})
            if (isFile(world.path() / season / L"world.ssrc")) found.push_back(world.path() / season);
    }
    std::ranges::sort(found);
    return found;
}

namespace {
// A build can lose a terrain file without changing a single source.
// Check only the prefixes at startup. The renderer still verifies the
// full geometry, paints and both texture digests before replacing BTR.
std::string terrainProblem(const fs::path& dir, const pipeline::ProfileSources& source) {
    using Prefix = std::array<std::uint32_t, 6>;
    const auto read = [&](const char* name, std::string_view magic) {
        Prefix p{};
        std::ifstream file(dir / name, std::ios::binary);
        auto* bytes = reinterpret_cast<char*>(p.data());
        if (!file.read(bytes, sizeof(p)) || std::string_view(bytes, 4) != magic || file.peek() == std::char_traits<char>::eof())
            return Prefix{};
        return p;
    };
    const auto order = [](const Prefix& p, size_t k) { return p[k] | (std::uint64_t(p[k + 1]) << 32); };
    const auto bad = [&](const char* name) {
        return "Missing or invalid virtual terrain file " + Utf8(dir.filename() / name);
    };
    const auto geometry = read("world.svt", "SVT1");
    if (geometry[1] != 2 || source.world != 0x3c || geometry[2] != source.world ||
        !geometry[3] || geometry[3] > 65536 || order(geometry, 4) != source.loadOrderHash)
        return bad("world.svt");
    const auto paint = read("world.svm", "SVM1");
    if ((paint[1] != 1 && paint[1] != 2) || paint[2] != source.world || paint[3] != geometry[3] ||
        order(paint, 4) != source.loadOrderHash)
        return bad("world.svm");
    const auto horizon = read("terrain.sthf", "STHF");
    if (horizon[1] != 1 || horizon[4] != source.world || order(horizon, 2) != source.loadOrderHash)
        return bad("terrain.sthf");
    const auto diffuse = read("terrain-diffuse.satl", "SATL");
    if (!diffuse[1] || !diffuse[2] || diffuse[3] != 0) return bad("terrain-diffuse.satl");
    const auto normal = read("terrain-normal.satl", "SATL");
    if (!normal[1] || !normal[2] || normal[3] != 1) return bad("terrain-normal.satl");
    return {};
}

// Log before entering the VFS. Keep the last checkpoint useful on a slow
// launch without writing a line for each of the thousands of loose assets.
struct InspectionProgress {
    using Clock = std::chrono::steady_clock;
    const InspectionLog& log;
    Clock::time_point start = Clock::now(), next = start;

    void Phase(std::string_view phase) {
        if (!log) return;
        const auto now = Clock::now();
        log(std::format("{} (+{} ms)", phase, std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count()));
        next = now + std::chrono::seconds(2);
    }
    bool Due(size_t i) const { return log && (!i || Clock::now() >= next); }
};

// The first input of a build that is not what it was. Empty if nothing changed.
std::string firstChange(const Game& game, const fs::path& build, bool virtualTerrain,
                        InspectionMode mode, InspectionProgress& progress) try {
    progress.Phase("WorldFolders");
    const auto worlds = WorldFolders(build);
    if (worlds.empty()) return "The build is incomplete";
    if (virtualTerrain) {
        const auto tamriel = build / L"0000003C";
        if (!isFile(tamriel / L"world.ssrc")) return "Missing Tamriel terrain profile";
        // SetSeason uses a seasonal directory only if it has placements.
        // A season omitted by the cooker continues to use the base world.
        for (const auto* name : {L"win", L"spr", L"sum", L"aut"}) {
            const auto dir = tamriel / name;
            if (isFile(dir / L"world.swld") && !isFile(dir / L"world.ssrc"))
                return "Missing seasonal Tamriel terrain profile";
        }
    }
    std::vector<pipeline::ProfileSources> loaded;
    if (mode == InspectionMode::Parallel) {
        loaded.resize(worlds.size());
        ParallelFor(worlds.size(), unsigned(worlds.size()), [&](std::size_t i) {
            loaded[i] = pipeline::LoadProfileSources(worlds[i] / L"world.ssrc");
        });
    }
    // The seasons share nearly all of their files with the usual world. Look each one up once.
    pipeline::ProfileSources all;
    std::unordered_set<std::uint64_t> seen;
    for (size_t i = 0; i < worlds.size(); ++i) {
        if (progress.Due(i))
            progress.Phase(std::format("LoadManifests {}/{} (at or after {})", i + 1, worlds.size(),
                                       Utf8(worlds[i].lexically_relative(build))));
        auto sources = mode == InspectionMode::SerialStartup
            ? pipeline::LoadProfileSources(worlds[i] / L"world.ssrc") : std::move(loaded[i]);
        if (virtualTerrain) {
            const auto& dir = worlds[i];
            const auto root = dir.parent_path() == build ? dir : dir.parent_path();
            if (lower(Utf8(root.filename())) == "0000003c") {
                auto reason = terrainProblem(dir, sources);
                if (!reason.empty()) return reason;
            }
        }
        for (const auto group : {&pipeline::ProfileSources::plugins, &pipeline::ProfileSources::archives, &pipeline::ProfileSources::assets})
            for (auto& e : sources.*group) {
                const std::uint64_t identity[]{XXH64(e.path.data(), e.path.size(), 0), e.size, e.written};
                if (seen.insert(XXH64(identity, sizeof(identity), 0)).second) (all.*group).push_back(std::move(e));
            }
    }
    return pipeline::FirstChangedSource(all, game.data, mode, [&](size_t i, std::string_view path) {
        if (progress.Due(i))
            progress.Phase(std::format("CheckLiveFiles {}/{} (at or after {})", i + 1, seen.size(), path));
    });
} catch (const std::exception& e) {
    return e.what();
}
} // namespace

Verdict Inspect(const Game& game, const Plan& plan, const fs::path& folder,
                InspectionMode mode, const InspectionLog& log) {
    Verdict v;
    InspectionProgress progress{log};
    // Never overlap directory enumeration with manifest or live source reads under USVFS.
    // SKSE for VR also loads plugins under the loader lock, where new threads cannot start.
    progress.Phase("InputKey");
    v.key = InputKey(game, plan);
    progress.Phase("ReadRecords");
    const auto request = RebuildReason(folder);
    const auto record = LoadRecord(folder);
    if (const auto failure = LoadFailure(folder);
        failure && failure->key == v.key && request.empty() &&
        (!failure->contentHash || failure->contentHash == FailureFingerprint(game)))
        v.failed = failure->message;
    if (!record) {
        v.reason = "There is no build for this profile yet";
        return v;
    }
    v.build = folder / FromUtf8(record->build);
    if (!request.empty()) {
        v.reason = request;
        return v;
    }
    if (record->key != v.key) {
        v.reason = IsRestPoseUpgrade(record->key, v.key) ? restPoseReason : "Your mods, load order or settings changed";
        return v;
    }
    v.reason = firstChange(game, v.build, plan.virtualTerrain && std::ranges::contains(plan.worlds, "Tamriel"),
                           mode, progress);
    if (v.reason.empty() && plan.automatic && plan.visited && v.failed.empty()) {
        progress.Phase("CheckVisits");
        const auto visits = LoadVisits(folder);
        if (!visits.empty())
            for (const auto& w : LoadCandidates(v.build))
                if (contains(visits, w) && !isFile(v.build / FromUtf8(std::format("{:08X}", w.id)) / L"world.ssrc"))
                    v.additions.push_back(w);
        if (!v.additions.empty()) v.reason = visitReason;
    }
    return v;
}

namespace {
bool isRegularNonReparseFile(const fs::path& p) {
    const auto a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY) && !(a & FILE_ATTRIBUTE_REPARSE_POINT);
}
bool hasReparseInAncestors(const fs::path& path) {
    if (path.empty()) return false;
    fs::path cur = path.lexically_normal();
    while (!cur.empty()) {
        if (cur == cur.root_path()) break;
        const auto a = GetFileAttributesW(cur.c_str());
        if (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT)) return true;
        const auto parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return false;
}
std::string canonicalDosPath(const fs::path& path, bool& outIsReparse) {
    outIsReparse = false;
    if (path.empty()) return {};
    const auto a = GetFileAttributesW(path.c_str());
    if (a == INVALID_FILE_ATTRIBUTES) return {};
    if (a & FILE_ATTRIBUTE_REPARSE_POINT) {
        outIsReparse = true;
        return {};
    }
    const auto h = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                               FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(h, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        outIsReparse = (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
        CloseHandle(h);
        return {};
    }
    std::wstring name(1024, 0);
    auto n = GetFinalPathNameByHandleW(h, name.data(), DWORD(name.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (n > name.size()) {
        name.resize(n);
        n = GetFinalPathNameByHandleW(h, name.data(), DWORD(name.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    }
    CloseHandle(h);
    if (!n || n >= name.size()) return {};
    name.resize(n);
    if (name.starts_with(L"\\\\?\\UNC\\")) name = L"\\\\" + name.substr(8);
    else if (name.starts_with(L"\\\\?\\")) name.erase(0, 4);
    while (name.size() > 3 && (name.back() == L'\\' || name.back() == L'/')) name.pop_back();
    return lower(Utf8(fs::path(name)));
}
bool isGeneratedBuildCoreName(std::string_view core) {
    // Exact Bake.cpp generated timestamp format:
    //   build-YYYYMMDD-HHMMSS         (21 chars)
    //   build-YYYYMMDD-HHMMSS-mmm     (23..28 chars, 1..6 digit sub-second/collision suffix)
    if (!core.starts_with("build-") || core.size() < 21 || core.size() > 28) return false;
    const auto allDigits = [](std::string_view s) {
        return !s.empty() && std::ranges::all_of(s, [](unsigned char c) { return c >= '0' && c <= '9'; });
    };
    if (!allDigits(core.substr(6, 8)) || core[14] != '-' || !allDigits(core.substr(15, 6))) return false;
    if (core.size() == 21) return true;
    return core[21] == '-' && allDigits(core.substr(22));
}
bool isValidOwnedBuildName(std::string_view name) {
    if (name.empty() || name.size() > 40) return false;
    std::string_view core = name;
    const auto low = lower(name);
    for (std::string_view suffix : {".tmp", ".staging", ".part"}) {
        if (low.ends_with(suffix)) {
            core = name.substr(0, name.size() - suffix.size());
            break;
        }
    }
    return isGeneratedBuildCoreName(core);
}
bool isCacheMarkerFileName(std::string_view nameLower) {
    return nameLower == "world.ssrc" || nameLower == "world.swld" || nameLower == "world.sman" ||
           nameLower == "visit_candidates.txt";
}
bool isPendingBuildName(std::string_view name) {
    const auto s = lower(name);
    return s.ends_with(".tmp") || s.ends_with(".staging") || s.ends_with(".part");
}
bool isKnownProfileMetadataFile(std::string_view name) {
    const auto s = lower(name);
    return s == "cache.ini" || s == "rebuild.txt" || s == "failed.ini" || s == "gpu-hang.ini" ||
           s == "visited_worlds.txt" || s.ends_with(".tmp");
}
std::wstring buildMutexName(std::string_view profileId) {
    return L"Local\\SkyrimNaniteBuild-" + FromUtf8(profileId).wstring();
}
struct ProfileBuildLock {
    HANDLE handle{};
    bool owned{};
    ~ProfileBuildLock() {
        if (handle) {
            if (owned) ReleaseMutex(handle);
            CloseHandle(handle);
        }
    }
    bool TryAcquire(std::string_view profileId) {
        if (profileId.empty()) return false;
        handle = CreateMutexW(nullptr, FALSE, buildMutexName(profileId).c_str());
        if (!handle) return false;
        const auto wait = WaitForSingleObject(handle, 0);
        if (wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED) {
            owned = true;
            return true;
        }
        CloseHandle(handle);
        handle = nullptr;
        return false;
    }
};
struct TreeScan {
    std::uint64_t bytes{};
    std::uint64_t files{};
    bool hasReparse{};
    bool hasOwnedMarker{};
    bool depthExceeded{};
};
TreeScan scanOwnedBuildTree(const fs::path& root) {
    TreeScan result;
    const auto rootAttr = GetFileAttributesW(root.c_str());
    if (rootAttr == INVALID_FILE_ATTRIBUTES) return result;
    if (rootAttr & FILE_ATTRIBUTE_REPARSE_POINT) {
        result.hasReparse = true;
        return result;
    }
    struct Frame { fs::path dir; unsigned depth; };
    std::vector<Frame> stack{{root, 0u}};
    while (!stack.empty()) {
        auto frame = std::move(stack.back());
        stack.pop_back();
        if (frame.depth > 8u) {
            result.depthExceeded = true;
            return result;
        }
        WIN32_FIND_DATAW data{};
        const auto h = FindFirstFileExW((frame.dir / L"*").c_str(), FindExInfoBasic, &data, FindExSearchNameMatch,
                                        nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (h == INVALID_HANDLE_VALUE) continue;
        do {
            const std::wstring_view fname(data.cFileName);
            if (fname == L"." || fname == L"..") continue;
            if (data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
                result.hasReparse = true;
                break;
            }
            const auto child = frame.dir / fname;
            if (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                if (frame.depth == 0u &&
                    (isRegularNonReparseFile(child / L"world.ssrc") || isRegularNonReparseFile(child / L"world.swld") ||
                     isRegularNonReparseFile(child / L"world.sman"))) {
                    result.hasOwnedMarker = true;
                }
                stack.push_back({child, frame.depth + 1u});
            } else {
                if (frame.depth == 0u && lower(Utf8(fs::path(fname))) == "visit_candidates.txt")
                    result.hasOwnedMarker = true;
                result.bytes += (std::uint64_t(data.nFileSizeHigh) << 32) | data.nFileSizeLow;
                ++result.files;
            }
        } while (FindNextFileW(h, &data));
        FindClose(h);
        if (result.hasReparse) return result;
    }
    return result;
}
bool hasSiblingReparseToProfile(const fs::path& profileFolder, std::string_view canonicalProfileLower) {
    const auto parent = profileFolder.parent_path();
    if (parent.empty() || parent == profileFolder || canonicalProfileLower.empty()) return false;
    const auto selfName = lower(Utf8(profileFolder.filename()));
    WIN32_FIND_DATAW data{};
    const auto h = FindFirstFileExW((parent / L"*").c_str(), FindExInfoBasic, &data, FindExSearchNameMatch,
                                    nullptr, FIND_FIRST_EX_LARGE_FETCH);
    if (h == INVALID_HANDLE_VALUE) return false;
    bool shared = false;
    do {
        const std::wstring_view fname(data.cFileName);
        if (fname == L"." || fname == L"..") continue;
        if (!(data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (!(data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) continue;
        if (lower(Utf8(fs::path(fname))) == selfName) continue;
        const auto target = PhysicalPath(parent / fname);
        if (target.empty()) continue;
        auto targetLower = lower(Utf8(target));
        while (targetLower.size() > 3 && (targetLower.back() == '\\' || targetLower.back() == '/'))
            targetLower.pop_back();
        if (targetLower == canonicalProfileLower || targetLower.starts_with(std::string(canonicalProfileLower) + "\\")) {
            shared = true;
            break;
        }
    } while (FindNextFileW(h, &data));
    FindClose(h);
    return shared;
}
bool safeDeleteOwnedTree(const fs::path& targetDir, std::string_view canonicalProfileLower, std::string& outError) {
    bool isReparse = false;
    const auto canonTarget = canonicalDosPath(targetDir, isReparse);
    if (isReparse || canonTarget.empty()) {
        outError = "Refused: target build is missing or is a symlink/junction.";
        return false;
    }
    auto canonParent = lower(Utf8(fs::path(FromUtf8(canonTarget)).parent_path()));
    while (canonParent.size() > 3 && (canonParent.back() == '\\' || canonParent.back() == '/'))
        canonParent.pop_back();
    if (canonParent != canonicalProfileLower) {
        outError = "Refused: target build resolved outside the active profile folder.";
        return false;
    }
    const auto preflight = scanOwnedBuildTree(targetDir);
    if (preflight.hasReparse || preflight.depthExceeded || !preflight.hasOwnedMarker) {
        outError = preflight.hasReparse
            ? "Refused: target build contains a symlink or junction."
            : preflight.depthExceeded
                ? "Refused: target build exceeded maximum directory depth."
                : "Refused: target build does not have verified SkyrimNanite cache markers.";
        return false;
    }

    auto deleteRegularFile = [&](const fs::path& filePath, DWORD fileAttr) -> bool {
        if (DeleteFileW(filePath.c_str())) return true;
        const auto err = GetLastError();
        if (err == ERROR_ACCESS_DENIED && (fileAttr & FILE_ATTRIBUTE_READONLY)) {
            SetFileAttributesW(filePath.c_str(), fileAttr & ~FILE_ATTRIBUTE_READONLY);
            if (DeleteFileW(filePath.c_str())) return true;
        }
        outError = std::format("Could not delete file {} (Win32 error {}).", Utf8(filePath.filename()), GetLastError());
        return false;
    };

    // Post-order deletion without ever following reparse points.
    // Delete SkyrimNanite marker files LAST in each directory so a partial/locked-file failure
    // leaves the folder identifiable as a stale build rather than stranding it as unrecognized.
    struct DirNode {
        fs::path dir;
        bool expanded{};
        std::vector<std::pair<fs::path, DWORD>> deferredMarkers;
    };
    std::vector<DirNode> stack{{targetDir, false, {}}};
    while (!stack.empty()) {
        auto& top = stack.back();
        const auto attr = GetFileAttributesW(top.dir.c_str());
        if (attr == INVALID_FILE_ATTRIBUTES) {
            stack.pop_back();
            continue;
        }
        if (attr & FILE_ATTRIBUTE_REPARSE_POINT) {
            outError = "Refused: reparse point appeared during cleanup.";
            return false;
        }
        if (!top.expanded) {
            top.expanded = true;
            const auto currentDir = top.dir;
            WIN32_FIND_DATAW data{};
            const auto h = FindFirstFileExW((currentDir / L"*").c_str(), FindExInfoBasic, &data, FindExSearchNameMatch,
                                            nullptr, FIND_FIRST_EX_LARGE_FETCH);
            if (h != INVALID_HANDLE_VALUE) {
                std::vector<fs::path> subdirs;
                std::vector<std::pair<fs::path, DWORD>> markers;
                bool failed = false;
                do {
                    const std::wstring_view fname(data.cFileName);
                    if (fname == L"." || fname == L"..") continue;
                    if (data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
                        outError = "Refused: encountered symlink or junction inside build folder.";
                        failed = true;
                        break;
                    }
                    const auto child = currentDir / fname;
                    if (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                        subdirs.push_back(child);
                    } else if (isCacheMarkerFileName(lower(Utf8(fs::path(fname))))) {
                        markers.emplace_back(child, data.dwFileAttributes);
                    } else {
                        if (!deleteRegularFile(child, data.dwFileAttributes)) {
                            failed = true;
                            break;
                        }
                    }
                } while (FindNextFileW(h, &data));
                FindClose(h);
                if (failed) return false;
                top.deferredMarkers = std::move(markers);
                for (auto& sub : subdirs) stack.push_back({std::move(sub), false, {}});
            }
            continue;
        }
        auto deferred = std::move(top.deferredMarkers);
        const auto dirToRemove = std::move(top.dir);
        stack.pop_back();
        for (const auto& [markerPath, markerAttr] : deferred) {
            const auto curAttr = GetFileAttributesW(markerPath.c_str());
            if (curAttr == INVALID_FILE_ATTRIBUTES) continue;
            if (curAttr & FILE_ATTRIBUTE_REPARSE_POINT) {
                outError = "Refused: reparse point appeared during cleanup.";
                return false;
            }
            if (!deleteRegularFile(markerPath, curAttr | (markerAttr & FILE_ATTRIBUTE_READONLY)))
                return false;
        }
        if (attr & FILE_ATTRIBUTE_READONLY)
            SetFileAttributesW(dirToRemove.c_str(), attr & ~FILE_ATTRIBUTE_READONLY);
        if (!RemoveDirectoryW(dirToRemove.c_str())) {
            outError = std::format("Could not remove directory {} (Win32 error {}).", Utf8(dirToRemove.filename()), GetLastError());
            return false;
        }
    }
    return true;
}
} // namespace

std::string FormatByteSize(std::uint64_t bytes) {
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiBVal = 1024.0 * 1024.0 * 1024.0;
    if (bytes >= std::uint64_t(kGiBVal)) return std::format("{:.2f} GiB", double(bytes) / kGiBVal);
    if (bytes >= std::uint64_t(kMiB)) return std::format("{:.1f} MiB", double(bytes) / kMiB);
    if (bytes >= std::uint64_t(kKiB)) return std::format("{:.1f} KiB", double(bytes) / kKiB);
    return std::format("{} B", bytes);
}

CacheSpaceEstimate EstimateBuildSpace(Detail detail, std::size_t seasonCount, bool virtualTerrain, bool allWorlds) {
    CacheSpaceEstimate est;
    // Base ranges reflect typical Balanced vs High builds; actual size varies substantially with
    // modlist density, texture resolution, world count, and seasons.
    std::uint64_t low = (detail == Detail::Balanced) ? 2ull * kGiB : (detail == Detail::High ? 5ull * kGiB : 3ull * kGiB);
    std::uint64_t high = SpaceNeeded(detail == Detail::Balanced ? Detail::Balanced : Detail::High);
    if (seasonCount > 0) {
        const auto s = std::min<std::size_t>(seasonCount, 4);
        low += s * (kGiB / 2);
        high += s * (2 * kGiB);
    }
    if (virtualTerrain) {
        low += kGiB / 2;
        high += 2 * kGiB;
    }
    if (allWorlds) {
        low += kGiB;
        high += 4 * kGiB;
    }
    est.lowBytes = low;
    est.highBytes = high;
    const auto roundGiB = [](std::uint64_t b) { return std::max<std::uint64_t>(1, (b + kGiB / 2) / kGiB); };
    est.summary = std::format("~{} - {} GiB (rough estimate; varies with modlist size, worlds, and seasons; rebuilds need extra temporary space)",
                              roundGiB(low), roundGiB(high));
    return est;
}

bool IsBuildActiveForProfile(std::string_view profileId) {
    if (profileId.empty()) return false;
    const auto h = OpenMutexW(SYNCHRONIZE, FALSE, buildMutexName(profileId).c_str());
    if (!h) return false;
    const auto wait = WaitForSingleObject(h, 0);
    if (wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED) {
        ReleaseMutex(h);
        CloseHandle(h);
        return false;
    }
    CloseHandle(h);
    return wait == WAIT_TIMEOUT;
}

CacheInventory InspectCacheStorage(const fs::path& profileFolder, const fs::path& activeBuildPath,
                                   Detail detail, std::string_view profileId,
                                   bool inGameCookRunning, std::size_t seasonCount,
                                   bool virtualTerrain, bool allWorlds) {
    CacheInventory inv;
    inv.profileId = std::string(profileId);
    inv.profilePath = profileFolder;
    inv.estimate = EstimateBuildSpace(detail, seasonCount, virtualTerrain, allWorlds);
    inv.cookActive = inGameCookRunning || IsBuildActiveForProfile(profileId);

    if (profileFolder.empty() || !profileFolder.is_absolute()) {
        inv.hasUnsafePath = true;
        inv.unsafeReason = "Active profile cache path is not set or not absolute; cleanup disabled.";
        return inv;
    }
    inv.freeDiskBytes = FreeSpace(profileFolder);

    if (profileFolder == profileFolder.parent_path() || profileFolder == profileFolder.root_path()) {
        inv.hasUnsafePath = true;
        inv.unsafeReason = "Profile path points to a drive root; cleanup disabled.";
        return inv;
    }
    if (hasReparseInAncestors(profileFolder)) {
        inv.hasUnsafePath = true;
        inv.unsafeReason = "Profile path or an ancestor is a symlink/junction; cleanup disabled.";
        return inv;
    }
    bool profileReparse = false;
    const auto canonProfile = canonicalDosPath(profileFolder, profileReparse);
    if (profileReparse) {
        inv.hasUnsafePath = true;
        inv.unsafeReason = "Profile folder is a symlink or junction; cleanup disabled.";
        return inv;
    }
    if (canonProfile.empty() || !isFolder(profileFolder)) {
        inv.unsafeReason = "Profile cache folder does not exist yet.";
        return inv;
    }
    if (!profileId.empty() && lower(Utf8(profileFolder.filename())) != lower(profileId)) {
        inv.sharedProfile = true;
        inv.unsafeReason = "Profile folder name does not match the active profile ID; cleanup disabled.";
    }
    if (!inv.sharedProfile && hasSiblingReparseToProfile(profileFolder, canonProfile)) {
        inv.sharedProfile = true;
        inv.unsafeReason = "Another profile links to this cache folder; cleanup disabled.";
    }

    // Verify cache.ini ownership without following symlinks.
    const auto cacheIni = profileFolder / L"cache.ini";
    const auto iniAttr = GetFileAttributesW(cacheIni.c_str());
    const bool iniIsReparse = iniAttr != INVALID_FILE_ATTRIBUTES && (iniAttr & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
    if (iniIsReparse) {
        inv.hasUnsafePath = true;
        inv.unsafeReason = "cache.ini is a symlink/reparse point; cleanup disabled.";
        return inv;
    }
    const auto record = LoadRecord(profileFolder);
    if (!record) {
        if (inv.unsafeReason.empty())
            inv.unsafeReason = "No valid active cache.ini record found; cleanup disabled.";
    } else {
        inv.activeBuildName = record->build;
    }

    // Check activeBuildPath currently loaded by the runtime (may differ from cache.ini if rebuilt mid-session).
    std::string runtimeActiveBuildLower;
    if (!activeBuildPath.empty()) {
        if (hasReparseInAncestors(activeBuildPath)) {
            inv.hasUnsafePath = true;
            inv.unsafeReason = "Active runtime build path contains a symlink/junction; cleanup disabled.";
            return inv;
        }
        bool activeReparse = false;
        const auto canonActive = canonicalDosPath(activeBuildPath, activeReparse);
        if (activeReparse) {
            inv.hasUnsafePath = true;
            inv.unsafeReason = "Active runtime build path is a symlink/junction; cleanup disabled.";
            return inv;
        }
        if (canonActive.empty()) {
            inv.hasUnsafePath = true;
            inv.unsafeReason = "Active runtime build path could not be verified; cleanup disabled.";
            return inv;
        }
        const auto prefix = canonProfile + "\\";
        if (canonActive.starts_with(prefix)) {
            auto rel = canonActive.substr(prefix.size());
            const auto slash = rel.find('\\');
            runtimeActiveBuildLower = slash == rel.npos ? rel : rel.substr(0, slash);
            if (inv.activeBuildName.empty() && !runtimeActiveBuildLower.empty())
                inv.activeBuildName = Utf8(activeBuildPath.filename());
        }
    }

    const auto recordBuildLower = record ? lower(record->build) : std::string{};
    Key snap;
    snap.Text("cache-inventory-v1");
    snap.Text(canonProfile);
    snap.Text(lower(profileId));
    snap.Text(recordBuildLower);
    snap.Number(record ? record->key : 0ull);
    snap.Text(record ? record->finished : std::string_view{});
    snap.Text(runtimeActiveBuildLower);

    WIN32_FIND_DATAW data{};
    const auto h = FindFirstFileExW((profileFolder / L"*").c_str(), FindExInfoBasic, &data, FindExSearchNameMatch,
                                    nullptr, FIND_FIRST_EX_LARGE_FETCH);
    if (h != INVALID_HANDLE_VALUE) {
        struct RawEntry {
            std::wstring wname;
            std::string utf8;
            DWORD attr{};
            std::uint64_t fileSize{};
        };
        std::vector<RawEntry> entries;
        do {
            const std::wstring_view fname(data.cFileName);
            if (fname == L"." || fname == L"..") continue;
            entries.push_back({std::wstring(fname), Utf8(fs::path(fname)), data.dwFileAttributes,
                               (std::uint64_t(data.nFileSizeHigh) << 32) | data.nFileSizeLow});
        } while (FindNextFileW(h, &data));
        FindClose(h);

        std::ranges::sort(entries, {}, [](const RawEntry& e) { return lower(e.utf8); });
        for (const auto& e : entries) {
            const auto full = profileFolder / e.wname;
            if (e.attr & FILE_ATTRIBUTE_REPARSE_POINT) {
                if (e.attr & FILE_ATTRIBUTE_DIRECTORY) {
                    if (isValidOwnedBuildName(e.utf8)) {
                        CacheBuildEntry entry;
                        entry.name = e.utf8;
                        entry.hasReparsePoint = true;
                        entry.note = "symlink/junction (skipped)";
                        inv.builds.push_back(std::move(entry));
                    } else {
                        ++inv.unknownEntries;
                    }
                } else {
                    ++inv.unknownEntries;
                }
                inv.hasUnsafePath = true;
                if (inv.unsafeReason.empty())
                    inv.unsafeReason = "Found a symlink or junction inside the profile folder; cleanup disabled.";
                continue;
            }
            if (!(e.attr & FILE_ATTRIBUTE_DIRECTORY)) {
                inv.totalProfileBytes += e.fileSize;
                if (!isKnownProfileMetadataFile(e.utf8)) ++inv.unknownEntries;
                continue;
            }

            const auto nameLower = lower(e.utf8);
            const bool isRecordActive = !recordBuildLower.empty() && nameLower == recordBuildLower;
            const bool isRuntimeActive = !runtimeActiveBuildLower.empty() && nameLower == runtimeActiveBuildLower;
            const bool isActiveDir = isRecordActive || isRuntimeActive;
            if (!isActiveDir && !isValidOwnedBuildName(e.utf8)) {
                ++inv.unknownEntries;
                continue;
            }

            const auto scan = scanOwnedBuildTree(full);
            inv.totalProfileBytes += scan.bytes;

            CacheBuildEntry entry;
            entry.name = e.utf8;
            entry.bytes = scan.bytes;
            entry.hasReparsePoint = scan.hasReparse;
            entry.active = isActiveDir;
            entry.temporary = isPendingBuildName(e.utf8);

            if (entry.active) {
                inv.activeBuildBytes += scan.bytes;
                entry.note = isRecordActive && isRuntimeActive ? "active build"
                           : isRuntimeActive ? "in use by current session" : "active in cache.ini";
            } else if (scan.hasReparse) {
                inv.hasUnsafePath = true;
                entry.note = "contains symlink/junction (preserved)";
                if (inv.unsafeReason.empty())
                    inv.unsafeReason = "Found a symlink or junction inside a build folder; cleanup disabled.";
            } else if (scan.depthExceeded) {
                ++inv.unknownEntries;
                entry.note = "unexpected directory depth (preserved)";
            } else if (entry.temporary) {
                ++inv.pendingBuilds;
                entry.note = "pending staging folder (preserved)";
            } else if (!scan.hasOwnedMarker) {
                ++inv.unknownEntries;
                entry.note = "unrecognized contents (preserved)";
            } else {
                entry.stale = record.has_value() && !inv.sharedProfile && !inv.hasUnsafePath && !inv.cookActive;
                entry.note = entry.stale ? "old build (reclaimable)" : "old build (cleanup paused)";
            }

            snap.Text(nameLower);
            snap.Number(entry.bytes);
            snap.Number(scan.files);
            snap.Number(std::uint64_t(entry.active) | (std::uint64_t(entry.temporary) << 1) |
                        (std::uint64_t(entry.stale) << 2) | (std::uint64_t(entry.hasReparsePoint) << 3) |
                        (std::uint64_t(scan.hasOwnedMarker) << 4));
            inv.builds.push_back(std::move(entry));
        }
    }

    // If any later entry triggered hasUnsafePath or sharedProfile or cookActive, enforce fail-closed across ALL entries.
    const bool allowCleanup = record.has_value() && !inv.hasUnsafePath && !inv.sharedProfile &&
                              !inv.cookActive && inv.unsafeReason.empty();
    for (auto& b : inv.builds) {
        if (!allowCleanup) {
            if (b.stale) {
                b.stale = false;
                b.note = inv.cookActive ? "old build (cook in progress)" : "old build (cleanup disabled)";
            }
        } else if (b.stale) {
            inv.staleNames.push_back(b.name);
            inv.reclaimableBytes += b.bytes;
        }
    }
    snap.Number(inv.staleNames.size());
    for (const auto& s : inv.staleNames) snap.Text(lower(s));
    const auto tok = snap.Value();
    inv.snapshotToken = tok ? tok : 1ull;
    return inv;
}

CacheCleanupResult CleanStaleCacheBuilds(const fs::path& profileFolder, const fs::path& activeBuildPath,
                                         std::string_view profileId,
                                         std::span<const std::string> expectedNames,
                                         std::uint64_t expectedSnapshotToken,
                                         bool inGameCookRunning) {
    CacheCleanupResult res;
    if (inGameCookRunning) {
        res.error = "Refused: an in-game cache build is currently running.";
        return res;
    }
    if (profileId.empty()) {
        res.error = "Refused: active profile ID is unknown.";
        return res;
    }
    if (expectedNames.empty() || expectedSnapshotToken == 0) {
        res.error = "Refused: no previewed stale builds were confirmed.";
        return res;
    }
    // Validate every caller-supplied name before touching disk.
    std::vector<std::string> requestedSorted;
    requestedSorted.reserve(expectedNames.size());
    for (const auto& name : expectedNames) {
        if (!isValidOwnedBuildName(name) || isPendingBuildName(name)) {
            res.error = "Refused: requested cleanup list contains an invalid or non-stale build name.";
            return res;
        }
        requestedSorted.push_back(lower(name));
    }
    std::ranges::sort(requestedSorted);
    if (std::ranges::adjacent_find(requestedSorted) != requestedSorted.end()) {
        res.error = "Refused: duplicate build name in cleanup selection.";
        return res;
    }

    // Hold the profile build mutex across re-inspection and deletion so no builder can race us.
    ProfileBuildLock buildLock;
    if (!buildLock.TryAcquire(profileId)) {
        res.error = "Refused: another build is currently running for this profile.";
        return res;
    }

    const auto fresh = InspectCacheStorage(profileFolder, activeBuildPath, Detail::Auto, profileId, false);
    if (fresh.hasUnsafePath || fresh.sharedProfile || fresh.cookActive || !fresh.unsafeReason.empty()) {
        res.error = !fresh.unsafeReason.empty()
            ? fresh.unsafeReason
            : "Refused: cache folder failed safety verification.";
        return res;
    }
    if (fresh.snapshotToken != expectedSnapshotToken) {
        res.error = "Refused: cache contents changed since preview. Refresh and review before deleting.";
        return res;
    }
    std::vector<std::string> freshSorted;
    freshSorted.reserve(fresh.staleNames.size());
    for (const auto& name : fresh.staleNames) freshSorted.push_back(lower(name));
    std::ranges::sort(freshSorted);
    if (freshSorted != requestedSorted) {
        res.error = "Refused: cleanup selection no longer matches the current stale builds.";
        return res;
    }

    bool profileReparse = false;
    const auto canonProfile = canonicalDosPath(profileFolder, profileReparse);
    if (profileReparse || canonProfile.empty()) {
        res.error = "Refused: profile folder could not be canonically verified.";
        return res;
    }

    for (const auto& entry : fresh.builds) {
        if (!entry.stale) continue;
        std::string deleteErr;
        if (!safeDeleteOwnedTree(profileFolder / FromUtf8(entry.name), canonProfile, deleteErr)) {
            const auto baseErr = deleteErr.empty() ? ("Could not safely remove " + entry.name) : deleteErr;
            if (res.removedCount > 0) {
                res.error = std::format("Removed {} old build{} before error: {}",
                                        res.removedCount, res.removedCount == 1 ? "" : "s", baseErr);
            } else {
                res.error = baseErr;
            }
            return res;
        }
        ++res.removedCount;
        res.reclaimedBytes += entry.bytes;
        res.removedNames.push_back(entry.name);
    }
    res.ok = true;
    return res;
}
} // namespace snan::autocook
