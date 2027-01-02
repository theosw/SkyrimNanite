#include "Bake.h"
#include "pipeline/ProfileSources.h"
#include "skse/SessionDiagnostics.h"
#include "skse/Startup.h"
#include "pipeline/VirtualTerrainMaterials.h"
#include "world/TerrainShadow.h"
#include "world/EsmWorldScanner.h"
#include <Windows.h>
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <format>
#include <fstream>
#include <random>
#include <thread>
using namespace snan;
using namespace snan::autocook;

namespace {
// Published one-click-3 key for makeGame(), auto detail, explicit Tamriel.
constexpr std::uint64_t prePartitionKey = 0x3249e22270364347ull;

struct Folder {
    fs::path path = fs::temp_directory_path() / ("snan-autocook-" + std::to_string(std::random_device{}()));
    Folder() {
        fs::create_directories(path);
        SetEnvironmentVariableW(L"SKYRIMNANITE_USER_FOLDER", (path / "user").c_str());
    }
    ~Folder() {
        SetEnvironmentVariableW(L"SKYRIMNANITE_USER_FOLDER", nullptr);
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};
void write(const fs::path& file, std::string_view text) {
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}
Game makeGame(const fs::path& root) {
    write(root / "Data/Skyrim.esm", "TES4");
    write(root / "Data/Mod.esp", "TES4");
    write(root / "Skyrim.ccc", "ccTest.esl\r\n");
    write(root / "lists/plugins.txt", "# comment\r\n*Mod.esp\r\nOff.esp\r\n");
    return {root / "Data", root / "lists", root / "SkyrimPrefs.ini"};
}
} // namespace

TEST_CASE("Skyrim VR has its own lists and an order of its own", "[synthetic][autocook][vr]") {
    Folder temp;
    const auto local = temp.path / "local", saves = temp.path / "My Games";
    write(temp.path / "Flat/SkyrimSE.exe", "");
    write(temp.path / "VR/SkyrimVR.exe", "");
    write(local / "Skyrim Special Edition/plugins.txt", "*Flat.esp");
    write(saves / "Skyrim Special Edition/SkyrimPrefs.ini", "[Display]");
    CHECK_FALSE(FindGame(temp.path / "Flat", local, saves, Store::Steam).vrOrder);
    const auto fresh = FindGame(temp.path / "VR", local, saves, Store::Steam);
    CHECK(fresh.pluginLists.empty());
    CHECK(fresh.prefs.empty());
    write(local / "Skyrim VR/plugins.txt", "*VR.esp");
    write(saves / "Skyrim VR/SkyrimPrefs.ini", "[Display]");
    const auto vr = FindGame(temp.path / "VR", local, saves, Store::Steam);
    CHECK(vr.pluginLists == local / "Skyrim VR");
    CHECK(vr.prefs == saves / "Skyrim VR/SkyrimPrefs.ini");
    REQUIRE(vr.vrOrder);
    CHECK(*vr.vrOrder == saves / "Skyrim VR/SKSE/SkyrimNanite-LoadedOrder.txt");

    // Combined folder containing both SkyrimSE.exe and SkyrimVR.exe: explicit vr flag disambiguates cleanly.
    write(temp.path / "Combined/SkyrimSE.exe", "");
    write(temp.path / "Combined/SkyrimVR.exe", "");
    const auto combinedFlat = FindGame(temp.path / "Combined", local, saves, Store::Steam, false);
    CHECK_FALSE(combinedFlat.vrOrder);
    CHECK(combinedFlat.pluginLists == local / "Skyrim Special Edition");
    const auto combinedVr = FindGame(temp.path / "Combined", local, saves, Store::Steam, true);
    REQUIRE(combinedVr.vrOrder);
    CHECK(combinedVr.pluginLists == local / "Skyrim VR");

    auto game = makeGame(temp.path);
    {
        Settings desktopSettings;
        desktopSettings.discover = false;
        CHECK(InputKey(game, MakePlan(game, desktopSettings)) != prePartitionKey);
    }
    const Plan plan;
    const auto flat = InputKey(game, plan);
    const ModOrganizer sharedMo2{"E:/MO2", "Default"};
    const auto flatProfile = ProfileId(game, sharedMo2);
    const auto flatDirectProfile = ProfileId(game, {});
    game.vrOrder = temp.path / "loaded.txt";
    CHECK(ProfileId(game, sharedMo2) != flatProfile);
    CHECK(ProfileId(game, {}) != flatDirectProfile);
    const auto first = InputKey(game, plan);
    CHECK(first != flat);
    write(*game.vrOrder, "skyrim.esm\nupdate.esm\ndawnguard.esm\nhearthfires.esm\ndragonborn.esm\nskyrimvr.esm\nmod.esp\n");
    CHECK(InputKey(game, plan) == first);
    write(*game.vrOrder, "skyrim.esm\nupdate.esm\ndragonborn.esm\nhearthfires.esm\ndawnguard.esm\nskyrimvr.esm\n");
    CHECK(InputKey(game, plan) != first);

    BakeRequest request;
    request.game = game;
    const auto given = CookArguments(request, "Tamriel", {}, "out");
    const auto at = std::ranges::find(given, L"--vr-order");
    REQUIRE(at != given.end());
    CHECK(*std::next(at) == game.vrOrder->wstring());
    request.game.vrOrder.reset();
    CHECK_FALSE(std::ranges::contains(CookArguments(request, "Tamriel", {}, "out"), L"--vr-order"));
}

// SKSE for Skyrim VR loads its plugins from its own DllMain, where no new thread can start.
TEST_CASE("A finished build is checked while Windows loads a library", "[synthetic][autocook][vr]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const Plan plan = MakePlan(game, {});
    const auto folder = temp.path / "cache/Profile-1";
    pipeline::ProfileSources sources;
    sources.world = 60;
    sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
    sources.full = {"skyrim.esm"};
    for (int i = 0; i < 2000; ++i) { // enough to be split up
        const auto name = std::format("{:04}.nif", i);
        write(game.data / "meshes" / name, "mesh");
        sources.assets.push_back(pipeline::IdentifyProfileFile("meshes\\" + name, game.data / "meshes" / name));
    }
    for (const auto* id : {"0000003C", "02000800", "04000BB5"}) {
        const auto world = folder / "build-1" / id;
        write(world / "world.swld", "placements");
        write(world / "world.sman", "geometry");
        pipeline::SaveProfileSources(world / "world.ssrc", sources);
    }
    Record record;
    record.build = "build-1";
    record.key = InputKey(game, plan);
    SaveRecord(folder, record);

    const auto ntdll = GetModuleHandleW(L"ntdll.dll");
    const auto lock = reinterpret_cast<LONG(NTAPI*)(ULONG, ULONG*, ULONG_PTR*)>(GetProcAddress(ntdll, "LdrLockLoaderLock"));
    const auto unlock = reinterpret_cast<LONG(NTAPI*)(ULONG, ULONG_PTR)>(GetProcAddress(ntdll, "LdrUnlockLoaderLock"));
    REQUIRE(lock);
    REQUIRE(unlock);
    // A bounded escape keeps a blocking regression from hanging the suite.
    const auto running = CreateEventW(nullptr, TRUE, FALSE, nullptr), done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::jthread watchdog([&] {
        SetEvent(running);
        if (WaitForSingleObject(done, 20000) == WAIT_OBJECT_0) return;
        constexpr char text[] = "The check waits for a thread that cannot start\n";
        DWORD written{};
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), text, sizeof(text) - 1, &written, nullptr);
        TerminateProcess(GetCurrentProcess(), 3);
    });
    WaitForSingleObject(running, INFINITE);
    std::string reasons[2];
    bool current[2]{};
    ULONG_PTR cookie{};
    const auto locked = lock(0, nullptr, &cookie);
    for (int changed = 0; changed < 2; ++changed) {
        if (changed) write(game.data / "meshes/1500.nif", "another mesh");
        const auto v = Inspect(game, plan, folder);
        current[changed] = v.Current();
        reasons[changed] = v.reason;
    }
    if (locked >= 0) unlock(0, cookie);
    SetEvent(done);
    watchdog.join();
    CloseHandle(running);
    CloseHandle(done);
    REQUIRE(locked >= 0);
    INFO(reasons[0]);
    CHECK(current[0]);
    CHECK_FALSE(current[1]);
    CHECK(reasons[1].contains("1500.nif"));
}

TEST_CASE("A GOG cache never borrows the Steam load order or preferences", "[synthetic][autocook][runtime]") {
    Folder temp;
    const auto local = temp.path / "local", saves = temp.path / "My Games";
    const auto steam = temp.path / "steam", gog = temp.path / "gog";
    const auto find = [&](const fs::path& folder, std::optional<Store> store = {}) {
        return FindGame(folder, local, saves, store);
    };
    write(gog / "Galaxy64.dll", "");
    write(local / "Skyrim Special Edition/plugins.txt", "*Steam.esp");
    write(saves / "Skyrim Special Edition/SkyrimPrefs.ini", "[Display]");
    CHECK(find(gog).data == gog / "Data");
    CHECK(find(gog).pluginLists.empty());
    CHECK(find(gog).prefs.empty());
    CHECK(find(steam, Store::GOG).pluginLists.empty());
    CHECK(find(steam, Store::GOG).prefs.empty());

    write(local / "Skyrim Special Edition GOG/plugins.txt", "*GOG.esp");
    CHECK(find(gog).pluginLists == local / "Skyrim Special Edition GOG");
    CHECK(find(gog).prefs.empty());
    write(saves / "Skyrim Special Edition GOG/SkyrimPrefs.ini", "[Display]");
    CHECK(find(gog).prefs == saves / "Skyrim Special Edition GOG/SkyrimPrefs.ini");
    CHECK(find(steam).pluginLists == local / "Skyrim Special Edition");
    CHECK(find(steam).prefs == saves / "Skyrim Special Edition/SkyrimPrefs.ini");

    // SKSE's verified identity wins over a missing or leftover Galaxy DLL.
    CHECK(find(steam, Store::GOG).pluginLists == find(gog).pluginLists);
    CHECK(find(steam, Store::GOG).prefs == find(gog).prefs);
    CHECK(find(gog, Store::Steam).pluginLists == find(steam).pluginLists);
    CHECK(find(gog, Store::Steam).prefs == find(steam).prefs);
}

TEST_CASE("The seasons to bake follow the plugin's own setting", "[synthetic][autocook]") {
    using V = std::vector<std::string>;
    CHECK(SeasonsToBake("") == V{"win", "aut"});
    CHECK(SeasonsToBake("[Settings]\r\nSeason Type = 0\r\n") == V{});
    CHECK(SeasonsToBake("[Settings]\nSeason Type = 1\n") == V{"win"});
    CHECK(SeasonsToBake("[Settings]\nSeason Type = 3\n") == V{});
    CHECK(SeasonsToBake("[Settings]\nSeason Type = 4\n") == V{"aut"});
    CHECK(SeasonsToBake("; note\n[Settings]\nseason type=5 ; calendar\n") == V{"win", "aut"});
    CHECK(SeasonsToBake("[Settings]\nOther = 1\n") == V{"win", "aut"});
    CHECK(SimpleSnow("[Display]\nbEnableImprovedSnow=0\n"));
    CHECK_FALSE(SimpleSnow("[Display]\nbEnableImprovedSnow=1\n"));
    CHECK_FALSE(SimpleSnow("[Other]\nbEnableImprovedSnow=0\n"));
}

TEST_CASE("Spring and summer need both a selected month and enabled swap rules", "[synthetic][autocook][seasons]") {
    using V = std::vector<std::string>;
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto plugins = game.data / "SKSE/Plugins", rules = game.data / "Seasons";
    const auto plan = [&] { return MakePlan(game, {}); };
    CHECK(plan().seasons.empty());
    write(plugins / "po3_SeasonsOfSkyrim.dll", "");
    const auto first = plan();
    CHECK(first.seasons == V{"win", "aut"});
    const auto key = InputKey(game, first);
    write(rules / "MainFormSwap_WIN.ini", "[Statics]\nRock|SnowRock");
    CHECK(InputKey(game, plan()) != key);

    const auto fixed = [&](int mode, std::string extra = "") {
        write(plugins / "po3_SeasonsOfSkyrim.ini", std::format("[Settings]\nSeason Type={}\n{}", mode, extra));
        return plan().seasons;
    };
    write(rules / "Empty_SUM.ini", "[Trees]\n; Pine|Birch\nPine|\n[Unknown]\nA|B");
    write(rules / "Empty_SPR.ini", "[Trees]\n");
    CHECK(fixed(2).empty());
    CHECK(fixed(3).empty());
    CHECK(fixed(5) == V{"win", "aut"});
    write(rules / "Plants_SuM.ini", "[LandTextures]\nGrass|SummerGrass");
    CHECK(fixed(3) == V{"sum"});
    CHECK(fixed(2).empty());
    CHECK(fixed(5) == V{"win", "sum", "aut"});
    write(rules / "Plants_SPR.ini", "[Trees]\nPine|Birch");
    CHECK(fixed(2) == V{"spr"});
    CHECK(fixed(2, "[Spring]\nTrees=false").empty());
    CHECK(fixed(2, "[Spring]\nWorldspaces=Other").empty());
    CHECK(fixed(5) == V{"win", "spr", "sum", "aut"});
    CHECK(fixed(5, "Mid Year=2\nSun's Height=2\nLast Seed=2 ; custom") == V{"win", "spr", "aut"});
    CHECK(fixed(5, "First Seed=3\nRain's Hand=3\nSecond Seed=3") == V{"win", "sum", "aut"});
    CHECK(fixed(0).empty());
}

TEST_CASE("First-launch winter inputs change the builder copy and the reminder in every season",
          "[synthetic][autocook][seasons]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto plugins = game.data / "SKSE/Plugins", tamriel = temp.path / "cache/0000003C";
    const auto ini = plugins / "po3_SeasonsOfSkyrim.ini", list = game.data / "Seasons/MainFormSwap_WIN.ini";
    const auto intro = [](const Plan& plan) { return std::wstring_view(BuilderIntroduction(plan, false, {})); };
    CHECK(intro(MakePlan(game, {})).contains(L"This happens once"));
    write(plugins / "po3_SeasonsOfSkyrim.dll", "");
    const auto first = MakePlan(game, {});
    REQUIRE(first.winterUpdatePending);
    CHECK_FALSE(intro(first).contains(L"This happens once"));
    CHECK(intro(first).contains(L"winter snow list"));
    CHECK(intro(first).contains(L"Next time you start Skyrim"));
    CHECK(intro(first).contains(L"reuse this build"));
    auto sameInputs = first;
    sameInputs.winterUpdatePending = false;
    CHECK(InputKey(game, sameInputs) == InputKey(game, first));

    write(ini, "[Settings]\nSeason Type=5");
    CHECK(MakePlan(game, {}).winterUpdatePending); // Only the snow list is missing.
    write(tamriel / "win/season.txt", "Missing MainFormSwap_WIN.ini. Restart Skyrim once.\nWinter grass fallback.");
    write(list, "[Statics]\nRock|SnowRock");
    skse::Startup startup;
    startup.winterRestartNotice = WinterRestartNotice(first, tamriel);
    const auto reminder = startup.SeasonWarnings(SeasonNotice(game.data, tamriel, "sum", false));
    CHECK(reminder == "Restart Skyrim once for full winter snow on distant rocks and buildings.");
    const auto autumn = SeasonNotice(game.data, tamriel, "aut", false);
    CHECK(startup.SeasonWarnings(autumn) == reminder + "\n" + autumn);
    const auto winter = SeasonNotice(game.data, tamriel, "win", true);
    CHECK(startup.SeasonWarnings(winter) == winter); // No duplicate restart instruction.
    const auto second = MakePlan(game, {});
    CHECK_FALSE(second.winterUpdatePending);
    CHECK(WinterRestartNotice(second, tamriel) == reminder); // The file appeared, but the bake still predates it.
    write(tamriel / "win/season.txt", "Winter grass fallback.");
    startup.winterRestartNotice = WinterRestartNotice(second, tamriel);
    CHECK(startup.SeasonWarnings(SeasonNotice(game.data, tamriel, "sum", false)).empty());
    CHECK(SeasonNotice(game.data, tamriel, "win", true).contains("Winter grass fallback."));
    CHECK(std::wstring_view(BuilderIntroduction(second, true, {})).contains(L"Unchanged models"));

    REQUIRE(fs::remove(ini));
    CHECK(MakePlan(game, {}).winterUpdatePending); // Only the settings are missing.
    REQUIRE(fs::remove(list));
    CHECK_FALSE(MakePlan(game, Settings{.seasons = false}).winterUpdatePending);
    write(ini, "[Settings]\nSeason Type=3");
    CHECK_FALSE(MakePlan(game, {}).winterUpdatePending);
    write(ini, "[Winter]\nIgnore auto generated WIN formswap=true");
    CHECK_FALSE(MakePlan(game, {}).winterUpdatePending);
}

TEST_CASE("Season notices distinguish missing bakes from missing terrain", "[synthetic][autocook][seasons]") {
    Folder temp;
    const auto data = temp.path / "Data", cache = temp.path / "cache";
    CHECK(SeasonNotice(data, cache, "", false).empty());
    CHECK(SeasonNotice(data, cache, "win", false).contains("unseasoned"));
    CHECK(SeasonNotice(data, cache, "aut", false).contains("xLODGen"));
    for (const auto season : {"spr", "sum"}) {
        CHECK(SeasonNotice(data, cache, season, false).empty());
        CHECK(SeasonNotice(data, cache, season, true).empty());
        write(data / "Seasons" / (std::string("Plants_") + season + ".ini"), "[Trees]\nPine|Birch");
        const auto notice = SeasonNotice(data, cache, season, false);
        CHECK(notice.contains("no cached folder"));
        CHECK_FALSE(notice.contains("xLODGen"));
    }
    write(cache / "win/season.txt", "Winter grass fallback.");
    write(data / "Textures/Terrain/Tamriel/Tamriel.4.0.0.SUM.dds", "tile");
    CHECK(SeasonNotice(data, cache, "win", true).contains("xLODGen"));
    CHECK(SeasonNotice(data, cache, "sum", true).empty());
    write(cache / "win/world.svt", "virtual");
    CHECK(SeasonNotice(data, cache, "win", true) == "Winter grass fallback.");
}

TEST_CASE("The cache goes to the first drive with comfortable room", "[synthetic][autocook]") {
    CHECK(PickDrive({{"C:/a", 21 * kGiB}, {"E:/b", 900 * kGiB}}) == "C:/a");
    CHECK(PickDrive({{"C:/a", 19 * kGiB}, {"E:/b", 900 * kGiB}}) == "E:/b");
    CHECK(PickDrive({{"C:/a", 9 * kGiB}, {"E:/b", 12 * kGiB}}) == "E:/b");
    CHECK(PickDrive({}).empty());
    Folder temp;
    Settings settings;
    settings.location = "Q:/mine";
    CHECK(ChooseLocation(settings, "C:/Skyrim", "id") == "Q:/mine");
}

TEST_CASE("Another drive takes the cache when the usual ones are full", "[synthetic][autocook]") {
    Folder temp;
    const auto c = temp.path / "c", game = temp.path / "game", d = temp.path / "d", e = temp.path / "e";
    int asked = 0;
    const auto choose = [&](std::uint64_t user, std::uint64_t own, std::vector<Drive> others) {
        asked = 0;
        return ChooseDrive({{c, user * kGiB}, {game, own * kGiB}}, [&] { ++asked; return others; }, "id");
    };
    CHECK(choose(7, 7, {{d, 30 * kGiB}, {e, 160 * kGiB}}) == e);
    CHECK(choose(7, 7, {{d, 160 * kGiB}, {e, 30 * kGiB}}) == d);
    CHECK(choose(7, 25, {{d, 160 * kGiB}}) == game);
    CHECK(choose(20, 7, {{d, 160 * kGiB}}) == c);
    CHECK(choose(7, 7, {{d, 12 * kGiB}, {e, 9 * kGiB}}) == d);
    CHECK(choose(7, 9, {{d, 8 * kGiB}}) == game);
    CHECK(choose(7, 7, {}) == c);

    const auto build = [](const fs::path& drive) {
        fs::create_directories(drive / "id" / "build-1");
        Record r;
        r.build = "build-1";
        SaveRecord(drive / "id", r);
    };
    // A build stays where it is, also after room was made on the usual drive.
    build(d);
    CHECK(choose(90, 90, {{d, 2 * kGiB}, {e, 500 * kGiB}}) == d);
    CHECK(asked == 1);
    // With one on a usual drive nobody wakes the others.
    build(game);
    CHECK(choose(7, 7, {{d, 500 * kGiB}}) == game);
    CHECK(asked == 0);
}

TEST_CASE("Asking whether a drive can be written leaves nothing behind", "[synthetic][autocook]") {
    Folder temp;
    CHECK(Writable(temp.path / "not yet" / "there"));
    CHECK(fs::is_empty(temp.path));
    CHECK_FALSE(Writable("\\\\?\\Volume{00000000-0000-0000-0000-000000000000}\\SkyrimNaniteCache"));
}

TEST_CASE("Settings come from the mod, then from the player", "[synthetic][autocook]") {
    Folder temp;
    write(temp.path / "mod.ini", "[Cache]\nAutoBuild=true\nDetail=auto\nCachePath=\nWorlds=0x3C, DLC2SolstheimWorld, bad\"name, 0x04000801, tamriel\n");
    auto s = Settings::Load(temp.path / "mod.ini", temp.path / "own.ini");
    CHECK(s.automatic);
    CHECK(s.detail == Detail::Auto);
    CHECK(s.location.empty());
    CHECK(s.worlds == std::vector<std::string>{"Tamriel", "DLC2SolstheimWorld", "0x04000801"});
    write(GlobalSettings(), "[Cache]\nCachePath=D:\\Cache\nDetail=balanced\n");
    write(temp.path / "own.ini", "[Cache]\nDetail=high\nAutoBuild=false\n");
    s = Settings::Load(temp.path / "mod.ini", temp.path / "own.ini");
    CHECK(s.detail == Detail::High);
    CHECK_FALSE(s.automatic);
    CHECK(s.location == "D:\\Cache");
    CHECK(LogFolder(s) == UserFolder() / "Logs");

    // Logs can follow the cache, or go to a folder of their own. A later empty value goes back.
    write(temp.path / "own.ini", "[Cache]\nLogPath=cache\n");
    s = Settings::Load(temp.path / "mod.ini", temp.path / "own.ini");
    CHECK(LogFolder(s) == fs::path("D:\\Cache") / "Logs");
    write(temp.path / "own.ini", "[Cache]\nLogPath=E:\\Logs\n");
    s = Settings::Load(temp.path / "mod.ini", temp.path / "own.ini");
    CHECK(LogFolder(s) == "E:\\Logs");
    write(temp.path / "own.ini", "[Cache]\nLogPath=relative\\logs\n"); // Never next to the game by accident.
    s = Settings::Load(temp.path / "mod.ini", temp.path / "own.ini");
    CHECK(LogFolder(s) == UserFolder() / "Logs");
    write(GlobalSettings(), "[Cache]\nLogPath=cache\n"); // No cache folder yet.
    write(temp.path / "own.ini", "");
    s = Settings::Load(temp.path / "mod.ini", temp.path / "own.ini");
    CHECK(LogFolder(s) == UserFolder() / "Logs");
}

TEST_CASE("SkyrimNanite_Custom.ini sets the cache folder and worlds until the player picks others", "[synthetic][autocook]") {
    Folder temp;
    const auto ini = temp.path / "Data/SkyrimNanite.ini", own = temp.path / "own.ini";
    const auto load = [&] { return Settings::Load(ini, own); };
    write(ini, "[Cache]\nAutoBuild=true\nDetail=auto\nCachePath=C:\\Shipped\nWorlds=auto\n");
    CHECK(load().location == "C:\\Shipped");
    const auto custom = temp.path / "Data/SkyrimNanite_Custom.ini";
    // Notepad may put a mark in front of the first section.
    write(custom, "\xef\xbb\xbf[Cache]\r\nCachePath=D:\\Mine \xc3\xa4\r\nWorlds=Tamriel,MyIsland\r\nBakeSeasons=false\r\n");
    auto s = load();
    CHECK(s.location == fs::path(L"D:\\Mine \u00e4"));
    CHECK(s.worlds == std::vector<std::string>{"Tamriel", "MyIsland"});
    CHECK_FALSE(s.discover);
    CHECK_FALSE(s.seasons);
    CHECK(s.automatic); // Not in the file, so as shipped.
    CHECK(ChooseLocation(s, "C:/Game", "id") == s.location);
    // The build follows it like any other setting.
    const auto game = makeGame(temp.path);
    const auto key = InputKey(game, MakePlan(game, s));
    fs::remove(custom);
    CHECK(InputKey(game, MakePlan(game, load())) != key);
    // An empty line, as copied from the shipped file, sets nothing. A path that is not absolute neither.
    for (const auto* path : {"", "relative\\folder"}) {
        write(custom, std::string("[Cache]\nCachePath=") + path + "\nDetail=balanced\n");
        CHECK(load().location == "C:\\Shipped");
        CHECK(load().detail == Detail::Balanced);
    }
    // "Change folder" in the builder's window and the panel in the game come later. Otherwise the game would look for
    // the build in the old place.
    write(custom, "[Cache]\nCachePath=D:\\Mine\nDetail=balanced\n");
    write(GlobalSettings(), "[Cache]\nCachePath=E:\\Picked\n");
    CHECK(load().location == "E:\\Picked");
    CHECK(load().detail == Detail::Balanced);
    write(own, "[Cache]\nDetail=high\n");
    CHECK(load().detail == Detail::High);
    // Without the shipped file it still counts, and no path at all reads no stray file.
    fs::remove(GlobalSettings());
    fs::remove(ini);
    CHECK(load().location == "D:\\Mine");
    CHECK(Settings::Load({}, {}).location.empty());
}

TEST_CASE("Only installed DLC joins the default bake, independently of plugins.txt", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    using Worlds = std::vector<std::string>;
    const auto settings = Settings::Load(temp.path / "missing.ini", {});
    CHECK(settings.worlds.empty());
    CHECK(settings.worldsUseDefaults);
    const auto plan = [&] { return MakePlan(game, settings); };
    CHECK(plan().worlds == Worlds{"Tamriel"});
    const auto key = InputKey(game, plan());
    write(game.data / "Dragonborn.esm", "TES4");
    CHECK(plan().worlds == Worlds{"Tamriel", "DLC2SolstheimWorld"});
    CHECK(InputKey(game, plan()) != key);
    write(game.data / "Dawnguard.esm", "TES4");
    CHECK(plan().worlds == Worlds{"Tamriel", "DLC2SolstheimWorld", "DLC01FalmerValley"});
    fs::remove(game.data / "Dragonborn.esm");
    CHECK(plan().worlds == Worlds{"Tamriel", "DLC01FalmerValley"});
    write(temp.path / "own.ini", "[Cache]\nWorlds=dlc2solstheimworld,MyIsland,0x06000800\n");
    CHECK(MakePlan(game, Settings::Load({}, temp.path / "own.ini")).worlds == Worlds{"MyIsland", "0x06000800"});
    fs::remove(game.data / "Dawnguard.esm");
    CHECK(InputKey(game, plan()) == key);
}

TEST_CASE("Auto accepts explicit additions and an exact override disables both discovery paths", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto ini = temp.path / "mod.ini", own = temp.path / "own.ini";
    const auto plan = [&] { return MakePlan(game, Settings::Load(ini, own)); };
    CHECK(plan().discover);
    CHECK(plan().visited);
    write(ini, "[Cache]\nWorlds=Extra, AUTO, Tamriel\n");
    const auto automatic = plan();
    CHECK(automatic.worlds == std::vector<std::string>{"Tamriel", "Extra"});
    CHECK_FALSE(automatic.virtualTerrain);
    write(own, "[SkyrimNanite]\nVirtualTerrain=true\n");
    CHECK(plan().virtualTerrain);
    CHECK(InputKey(game, plan()) != InputKey(game, automatic));
    write(own, "[Cache]\nAutoCookVisitedWorlds=false\n");
    CHECK(plan().discover);
    CHECK_FALSE(plan().visited);
    CHECK(InputKey(game, plan()) != InputKey(game, automatic));
    write(own, "[Cache]\nWorlds=Tamriel,Extra\n");
    CHECK_FALSE(plan().discover);
    CHECK_FALSE(plan().visited);
    CHECK(InputKey(game, plan()) != InputKey(game, automatic));
}

TEST_CASE("New lands need authored terrain and placements within the active grid", "[synthetic][autocook]") {
    Plan p;
    p.discover = p.visited = true;
    auto land = [](std::uint32_t id, std::uint32_t terrain, std::uint32_t refs) {
        world::WorldspaceSummary w;
        w.formId = id;
        w.ownerPlugin = "Isles.esm";
        w.editorId = "Island" + std::to_string(id);
        w.cellCount = 4096;
        w.landCellCount = terrain;
        w.refCount = refs;
        w.hasLodCandidate = true;
        return w;
    };
    std::vector worlds{land(1, 512, 25000), land(2, 512, 24999), land(3, 511, 25000),
                       land(4, 64, 1000), land(5, 63, 50000), land(6, 5331, 356), land(7, 1, 1)};
    auto result = SelectWorlds(p, worlds, {});
    REQUIRE(result.cook.size() == 1);
    CHECK(result.cook.front().id == 1);
    REQUIRE(result.remaining.size() == 3);
    CHECK(result.remaining.back().id == 4);
    auto excluded = worlds.front();
    excluded.flags = 0x10;
    CHECK(SelectWorlds(p, {excluded}, {}).cook.empty());
    excluded.flags = 0;
    excluded.hasLodCandidate = false; // e.g. an inherited walled city
    CHECK(SelectWorlds(p, {excluded}, {}).cook.empty());
    worlds = {land(1, 512, 45000), land(2, 512, 40000), land(3, 512, 35000),
              land(4, 512, 30000), land(5, 512, 29000), land(6, 512, 26000)};
    p.worlds = {"0x00000001", "island2"};
    result = SelectWorlds(p, worlds, {});
    REQUIRE(result.cook.size() == 3);
    CHECK(result.cook.front().id == 3);
    REQUIRE(result.remaining.size() == 1);
    CHECK(result.remaining.front().id == 6);
    p.visited = false;
    CHECK(SelectWorlds(p, worlds, result.remaining).remaining.empty());
    CHECK(SelectWorlds(p, worlds, result.remaining).cook.size() == 3);
}

TEST_CASE("ExcludeWorlds removes blacklisted worlds from default, auto and visited plans without altering empty InputKey", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    write(game.data / "Dragonborn.esm", "TES4");
    write(game.data / "Dawnguard.esm", "TES4");
    const auto ini = temp.path / "mod.ini", own = temp.path / "own.ini";
    write(ini, "[Cache]\nWorlds=auto\nExcludeWorlds=\n");
    const auto baseline = MakePlan(game, Settings::Load(ini, own));
    const auto baseKey = InputKey(game, baseline);
    CHECK(baseline.excludeWorlds.empty());
    CHECK(baseline.worlds == std::vector<std::string>{"Tamriel", "DLC2SolstheimWorld", "DLC01FalmerValley"});

    // Empty ExcludeWorlds must match an INI that omits the key entirely (no forced rebuild on upgrade).
    write(ini, "[Cache]\nWorlds=auto\n");
    CHECK(InputKey(game, MakePlan(game, Settings::Load(ini, own))) == baseKey);

    write(temp.path / "mod_Custom.ini", "[Cache]\nExcludeWorlds=DLC01FalmerValley, Island2; 0x00000003\n");
    const auto filtered = MakePlan(game, Settings::Load(ini, own));
    CHECK(filtered.worlds == std::vector<std::string>{"Tamriel", "DLC2SolstheimWorld"});
    CHECK(filtered.excludeWorlds == std::vector<std::string>{"DLC01FalmerValley", "Island2", "0x00000003"});
    CHECK(InputKey(game, filtered) != baseKey);

    auto land = [](std::uint32_t id, std::uint32_t terrain, std::uint32_t refs) {
        world::WorldspaceSummary w;
        w.formId = id;
        w.ownerPlugin = "Isles.esm";
        w.editorId = "Island" + std::to_string(id);
        w.cellCount = 4096;
        w.landCellCount = terrain;
        w.refCount = refs;
        w.hasLodCandidate = true;
        return w;
    };
    const std::vector worlds{land(1, 512, 45000), land(2, 512, 40000), land(3, 512, 35000),
                             land(4, 512, 30000), land(5, 512, 26000)};
    const std::vector<Candidate> visits{{2, "Island2", "Isles.esm"}};
    const auto sel = SelectWorlds(filtered, worlds, visits);
    // Island2 (by EditorID) and Island3 (by FormID) are excluded and do not consume auto slots; 1, 4, 5 fill the 3 slots.
    REQUIRE(sel.cook.size() == 3);
    CHECK(sel.cook[0].id == 1);
    CHECK(sel.cook[1].id == 4);
    CHECK(sel.cook[2].id == 5);
    CHECK(sel.visited.empty());
    CHECK(sel.remaining.empty());

    // Reordering ExcludeWorlds must not change InputKey.
    const auto filteredKey = InputKey(game, filtered);
    write(temp.path / "mod_Custom.ini", "[Cache]\nExcludeWorlds=0x00000003, DLC01FalmerValley; Island2\n");
    CHECK(InputKey(game, MakePlan(game, Settings::Load(ini, own))) == filteredKey);

    // Hex FormID exclusions also filter default/explicit worlds (and reverse FormID-in-Worlds / EditorID-in-ExcludeWorlds).
    std::vector<world::WorldspaceSummary> allWorlds = worlds;
    auto named = [](std::uint32_t id, std::string editor, std::string owner) {
        world::WorldspaceSummary w;
        w.formId = id;
        w.editorId = std::move(editor);
        w.ownerPlugin = std::move(owner);
        w.cellCount = 4096;
        w.landCellCount = 512;
        w.refCount = 50000;
        w.hasLodCandidate = true;
        return w;
    };
    allWorlds.push_back(named(0x0000003Cu, "Tamriel", "Skyrim.esm"));
    allWorlds.push_back(named(0x04000800u, "DLC2SolstheimWorld", "Dragonborn.esm"));
    allWorlds.push_back(named(0x02000800u, "DLC01FalmerValley", "Dawnguard.esm"));

    write(temp.path / "mod_Custom.ini", "[Cache]\nExcludeWorlds=0x04000800\n");
    const auto byFormId = MakePlan(game, Settings::Load(ini, own));
    CHECK(FilterExplicitWorlds(byFormId, allWorlds) == std::vector<std::string>{"Tamriel", "DLC01FalmerValley"});

    write(temp.path / "mod_Custom.ini", "[Cache]\nWorlds=Tamriel, 0x04000800\nExcludeWorlds=DLC2SolstheimWorld\n");
    const auto reverseMix = MakePlan(game, Settings::Load(ini, own));
    CHECK(FilterExplicitWorlds(reverseMix, allWorlds) == std::vector<std::string>{"Tamriel"});

    // Excluding all three default worlds with Worlds=auto still allows discovery of modded worlds.
    write(temp.path / "mod_Custom.ini", "[Cache]\nExcludeWorlds=Tamriel, DLC2SolstheimWorld, DLC01FalmerValley\n");
    const auto onlyModded = MakePlan(game, Settings::Load(ini, own));
    CHECK(onlyModded.worlds.empty());
    CHECK(onlyModded.discover);
    CHECK(SelectWorlds(onlyModded, allWorlds, {}).cook.size() == 3);
}

TEST_CASE("Visits persist once and follow the owner across slot changes and removals", "[synthetic][autocook]") {
    Folder temp;
    const auto profile = temp.path / "cache";
    const Candidate isle{0xfe022845, "MyIsland", "New Lands.esl"};
    CHECK_FALSE(QueueVisit(profile, {0, "Bad", "None"}));
    CHECK_FALSE(QueueVisit(profile, {1, "--out", "None"}));
    REQUIRE(QueueVisit(profile, isle));
    for (unsigned n = 0; n < 200 && LoadVisits(profile).empty(); ++n)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    REQUIRE(LoadVisits(profile) == Candidates{isle});
    std::ofstream(profile / "visited_worlds.txt", std::ios::app) << "FE022845\tMYISLAND\tnew lands.esl\n"
        "FE032845\tOther\tRemoved.esl\nnot an id\n12345678\t../bad\tMod.esp\n";
    const auto visits = LoadVisits(profile);
    REQUIRE(visits.size() == 2);
    Plan p;
    p.discover = p.visited = true;
    world::WorldspaceSummary w;
    w.formId = 0xfe005845;
    w.editorId = "MyIsland";
    w.ownerPlugin = "new lands.esl";
    w.hasLodCandidate = true;
    w.cellCount = w.landCellCount = 120;
    w.refCount = 1200;
    const auto result = SelectWorlds(p, {w}, visits);
    REQUIRE(result.cook.size() == 1);
    CHECK(result.cook.front().id == w.formId);
    CHECK(result.remaining.empty());
    SaveVisits(profile, result.visited);
    CHECK(LoadVisits(profile) == result.cook);
    w.ownerPlugin = "Replacement.esl";
    CHECK(SelectWorlds(p, {w}, visits).cook.empty());
    CHECK(SelectWorlds(p, {}, visits).visited.empty());
}

TEST_CASE("The key changes with the mod list and not with noise around it", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const Plan plan = MakePlan(game, {});
    const auto key = [&] { return InputKey(game, plan); };
    const auto first = key();
    CHECK(key() == first);
    write(temp.path / "lists/plugins.txt", "# another comment\n*mod.esp\nOff.esp\n");
    CHECK(key() == first);
    write(game.data / "readme.txt", "unrelated");
    CHECK(key() == first);
    write(temp.path / "lists/plugins.txt", "*Mod.esp\n*Off.esp\n");
    const auto enabled = key();
    CHECK(enabled != first);
    write(game.data / "New.bsa", "BSA");
    const auto archive = key();
    CHECK(archive != enabled);
    write(game.data / "Trees_SWAP.ini", "[Forms]\n");
    const auto swap = key();
    CHECK(swap != archive);
    // Written again at every start by a plugin of the list, with the same text.
    fs::last_write_time(game.data / "Trees_SWAP.ini", fs::last_write_time(game.data / "Trees_SWAP.ini") + std::chrono::hours(1));
    CHECK(key() == swap);
    write(game.data / "Trees_SWAP.ini", "[Forms]!");
    CHECK(key() != swap);
    write(game.data / "Trees_SWAP.ini", "[Forms]\n1|2\n");
    CHECK(key() != swap);
    const auto grass = key();
    write(game.data / "Grass/Tamrielx0000y0000.cgid", "grass");
    CHECK(key() != grass);
    auto other = plan;
    other.detail = Detail::Balanced;
    CHECK(InputKey(game, other) != key());
}

TEST_CASE("Only opted-in Tamriel and published seasons require complete terrain files",
          "[synthetic][autocook][virtual-terrain]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto folder = temp.path / "cache/terrain";
    const auto master = folder / "build-1/0000003C";
    auto plan = MakePlan(game, {});
    const auto select = [&](bool enabled) {
        plan.virtualTerrain = enabled;
        Record record;
        record.build = "build-1";
        record.key = InputKey(game, plan);
        SaveRecord(folder, record);
    };
    const auto inspect = [&] { return Inspect(game, plan, folder); };
    constexpr std::uint64_t order = 0x123456789abcdef0;
    const auto publish = [&](const fs::path& dir, std::uint32_t id = 60) {
        write(dir / "world.swld", "placements");
        write(dir / "world.sman", "geometry");
        pipeline::ProfileSources sources;
        sources.world = id;
        sources.loadOrderHash = order;
        sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
        sources.full = {"skyrim.esm"};
        pipeline::SaveProfileSources(dir / "world.ssrc", sources);
    };
    publish(master);
    publish(folder / "build-1/00012345", 0x12345);
    select(false);
    REQUIRE(inspect().Current());
    select(true);
    CHECK_FALSE(inspect().Current());

    world::LandSurface land;
    land.materials.emplace();
    for (auto& s : land.tiles[{0,0}].samples) {
        s.height = 32768;
        s.normal = {0,0,127};
    }
    const auto atlas = [](pipeline::AtlasKind kind) {
        pipeline::SnanTextureAtlas a;
        a.kind = kind;
        a.sliceSize = 8;
        a.paths.emplace_back();
        a.pixels.resize(a.TexelBytes(), 255);
        return a;
    };
    const auto field = world::BuildVirtualTerrain(land, 60, order);
    pipeline::TerrainMaterialStats stats;
    const auto material = pipeline::BuildTerrainMaterials(land, field, atlas(pipeline::AtlasKind::Diffuse),
                                                           atlas(pipeline::AtlasKind::Normal), stats);
    const world::TerrainHeightfield heights{0,0,2,2,{32768,32768,32768,32768}};
    const auto fill = [&](const fs::path& dir) {
        world::SaveVirtualTerrain(dir / "world.svt", field);
        pipeline::SaveTerrainMaterials(dir, field, material);
        world::SaveTerrain(dir / "terrain.sthf", heights, 60, order);
    };
    fill(master);
    REQUIRE(inspect().Current());
    for (const auto* name : {"world.svt", "world.svm", "terrain.sthf", "terrain-diffuse.satl", "terrain-normal.satl"}) {
        CAPTURE(name);
        const auto path = master / name;
        const auto original = ReadText(path);
        REQUIRE(fs::remove(path));
        CHECK(inspect().reason.find(name) != std::string::npos);
        write(path, std::string_view(original).substr(0, 24));
        CHECK(inspect().reason.find(name) != std::string::npos);
        write(path, std::string(original.size(), '\0'));
        CHECK(inspect().reason.find(name) != std::string::npos);
        write(path, original);
        REQUIRE(inspect().Current());
    }
    auto stale = field;
    stale.order ^= (1ull << 48);
    world::SaveVirtualTerrain(master / "world.svt", stale);
    CHECK(inspect().reason.find("world.svt") != std::string::npos);
    world::SaveVirtualTerrain(master / "world.svt", field);
    pipeline::SaveTerrainMaterials(master, stale, material);
    CHECK(inspect().reason.find("world.svm") != std::string::npos);
    pipeline::SaveTerrainMaterials(master, field, material);
    world::SaveTerrain(master / "terrain.sthf", heights, 60, stale.order);
    CHECK_FALSE(inspect().Current());
    world::SaveTerrain(master / "terrain.sthf", heights, 60, order);
    write(master / "terrain-normal.satl", ReadText(master / "terrain-diffuse.satl"));
    CHECK_FALSE(inspect().Current());
    fill(master);

    plan.seasons = {"win", "aut"};
    select(true);
    CHECK(inspect().Current()); // Omitted seasons fall back to ordinary Tamriel.
    const auto winter = master / "win";
    write(winter / "world.swld", "placements");
    CHECK_FALSE(inspect().Current());
    publish(winter);
    CHECK_FALSE(inspect().Current());
    fill(winter);
    REQUIRE(inspect().Current());
    REQUIRE(fs::remove(winter / "world.svm"));
    CHECK_FALSE(inspect().Current());
    select(false);
    CHECK(inspect().Current());
    // The other complete world must not mask a missing Tamriel record.
    REQUIRE(fs::remove(master / "world.ssrc"));
    select(true);
    CHECK(inspect().reason.find("Tamriel") != std::string::npos);
    plan.worlds = {"OtherWorld"};
    select(true);
    CHECK(inspect().Current());
}

TEST_CASE("Serial startup gates warm cache reads on the cook recipe", "[synthetic][autocook][startup-cache][cache-upgrade]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    Settings settings;
    settings.discover = false;
    const auto plan = MakePlan(game, settings);
    const auto folder = temp.path / "cache";
    const auto world = folder / "build-1/0000003C";
    const auto caller = std::this_thread::get_id();
    std::vector<std::string> phases;
    const auto inspect = [&] {
        phases.clear();
        return Inspect(game, plan, folder, InspectionMode::SerialStartup, [&](std::string_view line) {
            CHECK(std::this_thread::get_id() == caller);
            phases.emplace_back(line.substr(0, line.find(" (+")));
        });
    };
    const std::vector<std::string> early{"InputKey", "ReadRecords"};
    Record record;
    record.build = "build-1";
    record.key = InputKey(game, plan);
    SaveFailure(folder, {record.key, "No space"});
    CHECK(inspect().failed == "No space");
    CHECK(phases == early);
    write(folder / "failed.ini", std::format("[Failed]\r\nVersion=0.2.2\r\nKey={:016x}\r\nMessage=old\r\n", record.key));
    CHECK(inspect().failed.empty());

    pipeline::ProfileSources sources;
    sources.world = 60;
    sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
    sources.full = {"skyrim.esm"};
    for (const auto& dir : {world, world / "win"}) {
        write(dir / "world.swld", "placements");
        write(dir / "world.sman", "geometry");
        pipeline::SaveProfileSources(dir / "world.ssrc", sources);
    }
    // Even a complete warm cache can be missing entire models. The loader-lock
    // check must request a full refresh before reading sources or adding visits.
    auto old = record;
    old.key = prePartitionKey;
    SaveRecord(folder, old);
    SaveFailure(folder, {old.key, "Old build failed"});
    const auto stale = inspect();
    CHECK_FALSE(stale.Current());
    CHECK(stale.failed.empty());
    CHECK(stale.reason == restPoseReason);
    CHECK(std::wstring_view(BuilderIntroduction(plan, true, stale.reason)).contains(L"trees and grass"));
    CHECK(stale.additions.empty());
    CHECK(stale.key == record.key);
    CHECK(phases == early);
    CHECK(Inspect(game, plan, folder).reason == stale.reason);
    SaveRecord(folder, record);
    REQUIRE(inspect().Current());
    CHECK_FALSE(ReadText(folder / "cache.ini").contains("IdentityWarning="));
    REQUIRE(phases.size() >= 5);
    CHECK(phases[2] == "WorldFolders");
    CHECK(phases[3] == "LoadManifests 1/2 (at or after 0000003C)");
    CHECK(std::ranges::contains(phases, "CheckLiveFiles 1/1 (at or after skyrim.esm)"));

    record.identityWarning = std::string(pipeline::fallbackPrefix) + "skyrim.esm: fileIndex==0";
    SaveRecord(folder, record);
    const auto loaded = LoadRecord(folder);
    REQUIRE(loaded);
    CHECK(loaded->identityWarning == record.identityWarning);
    CHECK(inspect().Current());

    write(game.pluginLists / "plugins.txt", "*Changed.esp");
    write(world / "world.ssrc", "corrupt");
    CHECK(inspect().reason == "Your mods, load order or settings changed");
    CHECK(phases == early);
    RequestRebuild(folder, "Manual rebuild");
    CHECK(inspect().reason == "Manual rebuild");
    CHECK(phases == early);
}

TEST_CASE("A build is current until something it used changes", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const Plan plan = MakePlan(game, {});
    const auto folder = temp.path / "cache/Profile-1";
    CHECK(Inspect(game, plan, folder).build.empty());
    CHECK_FALSE(Inspect(game, plan, folder).reason.empty());

    write(game.data / "meshes/rock.nif", "rock");
    const auto world = folder / "build-1/0000003C";
    write(world / "world.swld", "placements");
    write(world / "world.sman", "geometry");
    pipeline::ProfileSources sources;
    sources.world = 60;
    sources.assets = {pipeline::IdentifyProfileFile("meshes\\rock.nif", game.data / "meshes/rock.nif"),
                      pipeline::IdentifyProfileFile("meshes\\missing.nif", game.data / "meshes/missing.nif", true)};
    sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
    sources.full = {"skyrim.esm"};
    pipeline::SaveProfileSources(world / "world.ssrc", sources);
    Record record;
    record.build = "build-1";
    record.key = InputKey(game, plan);
    record.rebuiltFor = "first";
    record.failedMeshes = 7;
    record.failedPlacements = 13;
    SaveRecord(folder, record);
    auto v = Inspect(game, plan, folder);
    INFO(v.reason);
    CHECK(v.Current());
    // No DLC installed. A Tamriel-only build stays current until a master appears.
    CHECK(Inspect(game, MakePlan(game, {}), folder).Current());
    write(game.data / "Dragonborn.esm", "TES4");
    CHECK_FALSE(Inspect(game, MakePlan(game, {}), folder).Current());
    fs::remove(game.data / "Dragonborn.esm");
    CHECK(Inspect(game, MakePlan(game, {}), folder).Current());
    const auto loaded = LoadRecord(folder);
    REQUIRE(loaded);
    CHECK(loaded->failedMeshes == 7);
    CHECK(loaded->failedPlacements == 13);
    CHECK(loaded->rebuiltFor == "first");

    // The game loaded something else. That is worth one new build, not one per launch.
    CHECK_FALSE(ReportMismatch(folder, "first"));
    CHECK(Inspect(game, plan, folder).Current());
    CHECK(ReportMismatch(folder, "Full slot 3 differs"));
    CHECK(Inspect(game, plan, folder).reason == "Full slot 3 differs");
    ClearRequests(folder);

    write(game.data / "meshes/missing.nif", "now it is here");
    CHECK_FALSE(Inspect(game, plan, folder).Current());
    fs::remove(game.data / "meshes/missing.nif");
    CHECK(Inspect(game, plan, folder).Current());
    write(game.data / "meshes/rock.nif", "a bigger rock");
    v = Inspect(game, plan, folder);
    CHECK_FALSE(v.Current());
    CHECK(v.reason.contains("rock.nif"));

    SaveFailure(folder, {v.key, "No space\nleft"});
    CHECK(Inspect(game, plan, folder).failed == "No space left");
    RequestRebuild(folder, "You asked");
    CHECK(Inspect(game, plan, folder).failed.empty());
    fs::remove_all(folder / "build-1");
    CHECK_FALSE(LoadRecord(folder));
}

TEST_CASE("Only this builder version remembers a failed build", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto plan = MakePlan(game, {});
    const auto folder = temp.path / "cache";
    const auto file = folder / "failed.ini";
    const auto key = InputKey(game, plan);
    const auto retry = [&] {
        const auto check = Inspect(game, plan, folder);
        CHECK_FALSE(check.Current());
        CHECK(check.failed.empty());
        CHECK(check.key == key);
    };
    const auto legacy = std::format("[Failed]\r\nKey={:016x}\r\nMessage=Missing master\r\n", key);
    write(file, legacy); // 0.2.3 did not store a version.
    retry();
    write(file, legacy + "Version=0.2.2\r\n");
    retry();
    SaveFailure(folder, {key, "Missing master"});
    CHECK(ReadText(file).contains("Version=" + skse::diagnostics::Version() + "\r\n"));
    CHECK(Inspect(game, plan, folder).failed == "Missing master");

    // Bug #1203574: replacing a broken plugin in place (same filename, changed size/mtime)
    // must clear the remembered failure and re-trigger the builder without changing InputKey.
    write(game.data / "Broken.esp", "TES4bad");
    const auto espKey = InputKey(game, plan);
    const auto badFp = FailureFingerprint(game);
    SaveFailure(folder, {espKey, "Invalid compressed record", badFp});
    CHECK(Inspect(game, plan, folder).failed == "Invalid compressed record");

    write(game.data / "Broken.esp", "TES4fixed_normal_esp");
    CHECK(InputKey(game, plan) == espKey);
    CHECK(FailureFingerprint(game) != badFp);
    const auto retried = Inspect(game, plan, folder);
    CHECK_FALSE(retried.Current());
    CHECK(retried.failed.empty());
}

TEST_CASE("A driver reset on an automatic High build makes the next build Balanced", "[synthetic][autocook][gpu-hang]") {
    // Nexus: a 12 GB card froze with DXGI_ERROR_DEVICE_HUNG on High and Auto, and not on Balanced.
    constexpr std::uint64_t k12 = 12 * kGiB, k8 = 8 * kGiB;
    constexpr std::uint32_t hung = 0x887A0006u, reset = 0x887A0007u, removed = 0x887A0005u, internal = 0x887A0020u;
    CHECK(IsDriverReset(hung));
    CHECK(IsDriverReset(reset));
    CHECK(IsDriverReset(internal));
    CHECK_FALSE(IsDriverReset(removed)); // A driver update or an unplugged card.
    CHECK_FALSE(IsDriverReset(0x80070057u));
    CHECK(AutoDetail(k12, {}) == Detail::High);
    CHECK(AutoDetail(k8, {}) == Detail::Balanced);
    CHECK(AutoDetail(19ull << 29, {}) == Detail::High);
    CHECK(AutoDetail((19ull << 29) - 1, {}) == Detail::Balanced);

    Folder temp;
    const auto game = makeGame(temp.path);
    const auto plan = MakePlan(game, {});
    const auto folder = temp.path / "cache";
    const auto makeBuild = [&](const char* name, Detail detail) {
        const auto world = folder / name / "0000003C";
        write(world / "world.swld", "placements");
        write(world / "world.sman", "geometry");
        pipeline::ProfileSources sources;
        sources.world = 60;
        sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
        sources.full = {"skyrim.esm"};
        pipeline::SaveProfileSources(world / "world.ssrc", sources);
        Record record;
        record.build = name;
        record.key = InputKey(game, plan);
        record.detail = detail;
        SaveRecord(folder, record);
    };
    makeBuild("b1", Detail::High);
    REQUIRE(Inspect(game, plan, folder).Current());
    CHECK_FALSE(LoadGpuHang(folder));
    const auto drawn = *LoadRecord(folder);

    SECTION("A removed device is recorded and changes nothing") {
        CHECK_FALSE(ReportDriverReset(folder, removed, drawn, Detail::Auto));
        REQUIRE(LoadGpuHang(folder));
        CHECK(LoadGpuHang(folder)->count == 1);
        CHECK(AutoDetail(k12, LoadGpuHang(folder)) == Detail::High);
        CHECK(Inspect(game, plan, folder).Current());
    }
    SECTION("A hand-picked High stays High") {
        CHECK_FALSE(ReportDriverReset(folder, hung, drawn, Detail::High));
        CHECK(Inspect(game, plan, folder).Current());
    }
    SECTION("Automatic rebuilds once, at Balanced, and stays there") {
        CHECK(ReportDriverReset(folder, hung, drawn, Detail::Auto));
        const auto hang = LoadGpuHang(folder);
        REQUIRE(hang);
        CHECK(hang->count == 1);
        CHECK(hang->reason == hung);
        CHECK(hang->detail == Detail::High);
        CHECK(hang->build == "b1");
        CHECK(AutoDetail(k12, hang) == Detail::Balanced);
        const auto check = Inspect(game, plan, folder);
        CHECK_FALSE(check.Current());
        CHECK(check.reason.contains("0x887A0006"));
        CHECK(check.reason.contains("Balanced"));

        // The Balanced build is made and the request is consumed. A later removal must not undo the reset.
        ClearRequests(folder);
        makeBuild("b2", Detail::Balanced);
        CHECK(Inspect(game, plan, folder).Current());
        CHECK_FALSE(ReportDriverReset(folder, removed, *LoadRecord(folder), Detail::Auto));
        CHECK_FALSE(ReportDriverReset(folder, reset, *LoadRecord(folder), Detail::Auto));
        CHECK(Inspect(game, plan, folder).Current()); // Balanced resets never ask for another build.
        CHECK(LoadGpuHang(folder)->count == 3);
        CHECK(LoadGpuHang(folder)->detail == Detail::High);
        CHECK(LoadGpuHang(folder)->build == "b1");
        CHECK(AutoDetail(k12, LoadGpuHang(folder)) == Detail::Balanced);
    }
    SECTION("A pending rebuild reason is kept") {
        RequestRebuild(folder, "Your mods changed");
        CHECK(ReportDriverReset(folder, hung, drawn, Detail::Auto));
        CHECK(RebuildReason(folder) == "Your mods changed");
        CHECK(AutoDetail(k12, LoadGpuHang(folder)) == Detail::Balanced);
    }
}

TEST_CASE("Upgrading a 0.2.0 cache rebuilds even an explicit world list once", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    Settings settings;
    settings.discover = false; // Keep the same inputs as 0.2.0, without auto discovery.
    const auto plan = MakePlan(game, settings);
    const auto folder = temp.path / "cache";
    const auto world = folder / "build-1/0000003C";
    write(world / "world.swld", "placements");
    write(world / "world.sman", "geometry");
    pipeline::ProfileSources sources;
    sources.world = 60;
    sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
    sources.full = {"skyrim.esm"};
    pipeline::SaveProfileSources(world / "world.ssrc", sources);
    // one-click-2 key for makeGame(), auto detail, Tamriel only.
    write(folder / "cache.ini", "[Cache]\r\nBuild=build-1\r\nKey=9b09ef7eaf67bc2d\r\nDetail=high\r\n");
    auto record = LoadRecord(folder);
    REQUIRE(record);
    const auto upgrade = Inspect(game, plan, folder);
    CHECK_FALSE(upgrade.Current());
    CHECK(upgrade.additions.empty());
    CHECK(upgrade.key != record->key);
    // Old failures must not invalidate a working cache.
    record->key = upgrade.key;
    SaveRecord(folder, *record);
    write(folder / "failed.ini", "[Failed]\r\nKey=3249e22270364347\r\nMessage=Old failure\r\n");
    CHECK(Inspect(game, plan, folder).Current());
}

TEST_CASE("Refreshing an old profile respects manual mode and keeps the last successful build",
          "[synthetic][autocook][cache-upgrade]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto ini = temp.path / "SkyrimNanite.ini", profile = temp.path / "cache";
    const auto world = profile / "build-1/0000003C";
    write(ini, "[Cache]\nWorlds=Tamriel\nAutoBuild=false\n");
    const auto manual = MakePlan(game, Settings::Load(ini, {}));
    REQUIRE_FALSE(manual.automatic);
    REQUIRE(manual.worlds == std::vector<std::string>{"Tamriel"});
    write(world / "world.swld", "placements");
    write(world / "world.sman", "geometry");
    pipeline::ProfileSources sources;
    sources.world = 60;
    sources.full = {"skyrim.esm"};
    sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
    pipeline::SaveProfileSources(world / "world.ssrc", sources);
    Record record;
    record.build = "build-1";
    record.key = prePartitionKey;
    SaveRecord(profile, record);
    const auto before = ReadText(profile / "cache.ini");
    const auto off = Inspect(game, manual, profile, InspectionMode::SerialStartup);
    CHECK_FALSE(off.Current());
    CHECK(off.reason.contains("tree"));
    CHECK(skse::BuilderDisabledReason(manual, true).contains("AutoBuild=true"));
    CHECK(off.additions.empty());
    CHECK(RebuildReason(profile).empty());

    auto automatic = manual;
    automatic.automatic = true;
    CHECK(skse::BuilderDisabledReason(automatic, true).empty());
    CHECK_FALSE(skse::BuilderDisabledReason(automatic, false).empty());
    const auto refresh = Inspect(game, automatic, profile);
    CHECK(refresh.build == world.parent_path());
    CHECK(refresh.key == off.key);
    REQUIRE(refresh.key != prePartitionKey);
    BakeRequest r;
    r.game = game;
    r.plan = automatic;
    r.plan.detail = record.detail;
    r.folder = r.previous = profile;
    r.tools = temp.path / "missing-tools";
    r.log = temp.path / "build.log";
    r.key = refresh.key;
    REQUIRE(IsRestPoseUpgrade(record.key, r.key));
    auto replacement = record;
    replacement.build = "build-2";
    replacement.key = InputKey(game, automatic);
    const auto stage = [&] {
        const auto next = profile / "build-2.tmp/0000003C";
        write(next / "world.swld", "placements");
        write(next / "world.sman", "corrected geometry");
        pipeline::SaveProfileSources(next / "world.ssrc", sources);
    };
    SECTION("cancel before the first world") {
        std::stop_source cancel;
        cancel.request_stop();
        CHECK(Bake(r, [](const BakeProgress&) {}, cancel.get_token()).code == Skipped);
    }
    SECTION("tool unavailable") {
        CHECK(Bake(r, [](const BakeProgress&) {}, {}).code == Failed);
    }
    SECTION("cannot publish cache.ini") {
        stage();
        fs::create_directory(profile / "cache.ini.tmp");
        REQUIRE_THROWS(PublishReplacement(r, replacement, r.plan.worlds, refresh.build));
        CHECK_FALSE(fs::exists(profile / "build-2"));
        fs::remove(profile / "cache.ini.tmp");
    }
    SECTION("a failed optional world or season cannot displace its last good copy") {
        stage();
        auto selected = r;
        if (GENERATE(false, true)) {
            write(world / "world.txt", "Tamriel");
            write(world / "win/world.ssrc", "winter");
            selected.plan.seasons.push_back("win");
        } else {
            write(refresh.build / "01000041/world.txt", "Island");
            write(refresh.build / "01000041/world.ssrc", "island");
            selected.plan.worlds.push_back("Island");
        }
        REQUIRE_THROWS(PublishReplacement(selected, replacement, selected.plan.worlds, refresh.build));
        CHECK_FALSE(fs::exists(profile / "build-2"));
    }
    SECTION("same failed inputs are retried on explicit request") {
        SaveFailure(profile, {refresh.key, "No space", FailureFingerprint(game)});
        const auto failed = Inspect(game, automatic, profile);
        CHECK_FALSE(failed.Current());
        CHECK(failed.failed == "No space");
        RequestRebuild(profile, "Try again");
        CHECK(Inspect(game, automatic, profile).failed.empty());
        ClearRequests(profile);
    }
    CHECK(ReadText(profile / "cache.ini") == before);
    CHECK(ReadText(world / "world.sman") == "geometry");
    CHECK(Inspect(game, automatic, profile).reason == refresh.reason);
    // The explicit Tamriel list can omit deselected worlds. Publish once, using
    // the builder's key, then check the actual new record in both startup modes.
    stage();
    PublishReplacement(r, replacement, r.plan.worlds, refresh.build);
    const auto done = Inspect(game, automatic, profile);
    CHECK(done.Current());
    CHECK(done.build == profile / "build-2");
    CHECK(ReadText(done.build / "0000003C/world.sman") == "corrected geometry");
    CHECK(Inspect(game, manual, profile, InspectionMode::SerialStartup).Current());
}

TEST_CASE("A visit adds only the requested world to an unchanged build", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto profile = temp.path / "cache";
    const auto build = profile / "build-1";
    const auto staged = profile / "build-2.tmp";
    const auto plan = MakePlan(game, {});
    Record r;
    r.build = "build-1";
    r.key = InputKey(game, plan);
    pipeline::ProfileSources sources;
    sources.plugins = {pipeline::IdentifyProfileFile("skyrim.esm", game.data / "Skyrim.esm")};
    sources.full = {"skyrim.esm"};
    const auto save = [&](const fs::path& folder, std::uint32_t id) {
        write(folder / "world.swld", "placements");
        write(folder / "world.sman", "geometry");
        sources.world = id;
        pipeline::SaveProfileSources(folder / "world.ssrc", sources);
    };
    save(build / "0000003C", 60);
    save(build / "0000003C/win", 60);
    const auto original = build / "0000003C/win/world.swld";
    const auto stamp = fs::last_write_time(original);
    SaveRecord(profile, r);
    const Candidate isle{0x01000800, "Island", "Mod.esp"}, other{0x01000801, "Other", "Mod.esp"};
    SaveCandidates(build, Candidates{isle, other});
    CHECK(Inspect(game, plan, profile).Current());
    SaveVisits(profile, Candidates{isle});
    const auto update = Inspect(game, plan, profile);
    CHECK_FALSE(update.Current());
    CHECK(update.build == build);
    REQUIRE(update.additions == Candidates{isle});
    auto manual = plan;
    manual.automatic = false;
    CHECK(Inspect(game, manual, profile).Current());
    RequestRebuild(profile, "New build requested");
    CHECK(Inspect(game, plan, profile).additions.empty());
    ClearRequests(profile);
    const auto plugins = ReadText(game.pluginLists / "plugins.txt");
    write(game.pluginLists / "plugins.txt", "*Different.esp\n");
    CHECK(Inspect(game, plan, profile).additions.empty());
    write(game.pluginLists / "plugins.txt", plugins);
    CHECK(Inspect(game, plan, profile).additions == update.additions);

    save(staged / "01000800", isle.id);
    PublishAdditions(build, staged, update.additions);
    CHECK(LoadCandidates(build) == Candidates{other});
    CHECK(Inspect(game, plan, profile).Current());
    CHECK(WorldFolders(build).size() == 3);
    CHECK(fs::last_write_time(original) == stamp);
    CHECK(ReadText(build / "01000800/world.swld") == "placements");
    // A transient in-game background failure must keep the world queued so the next
    // foreground launch retries it rather than permanently dropping it.
    SaveVisits(profile, Candidates{isle, other});
    PublishAdditions(build, staged, Inspect(game, plan, profile).additions, /*keepFailed=*/true);
    CHECK(LoadCandidates(build) == Candidates{other});
    CHECK(Inspect(game, plan, profile).additions == Candidates{other});
    // No completed output on a foreground launch retires the broken optional world
    // so it does not prompt again on every launch.
    PublishAdditions(build, staged, Inspect(game, plan, profile).additions, /*keepFailed=*/false);
    CHECK(Inspect(game, plan, profile).Current());
    CHECK(WorldFolders(build).size() == 3);
}

TEST_CASE("A list of mods keeps its name between launches", "[synthetic][autocook]") {
    const Game game{"C:/Skyrim/Data", "C:/lists", {}};
    const auto id = ProfileId(game, ModOrganizer{"E:/MO2", "Nanite - ENB (2)"});
    CHECK(id.starts_with("Nanite-ENB-2-"));
    CHECK(id == ProfileId(game, ModOrganizer{"e:/mo2", "Nanite - ENB (2)"}));
    CHECK(id != ProfileId(game, ModOrganizer{"E:/Other", "Nanite - ENB (2)"}));
    CHECK(ProfileId(game, {}).starts_with("Skyrim-"));
}

TEST_CASE("Outside a virtual file system the real path is the path", "[synthetic][autocook]") {
    Folder temp;
    write(temp.path / "file.txt", "text");
    CHECK(fs::equivalent(PhysicalPath(temp.path / "file.txt"), temp.path / "file.txt"));
    CHECK(fs::equivalent(PhysicalPath(temp.path), temp.path));
    CHECK(PhysicalPath(temp.path / "none").empty());
}

TEST_CASE("Startup tries distinct builder paths in mod manager order", "[synthetic][autocook][startup][builder-path]") {
    const fs::path game = L"C:/Game/Data/Tools/SkyrimNaniteBuilder.exe";
    const fs::path backing = L"D:/Mod Staging/Tools/SkyrimNaniteBuilder.exe";
    std::vector<fs::path> attempts;
    DWORD first = ERROR_SUCCESS, second = ERROR_SUCCESS;
    const auto create = [&](const fs::path& path) {
        attempts.push_back(path);
        return attempts.size() == 1 ? first : second;
    };
    SECTION("Vortex can launch under Data without touching staging") {
        CHECK_FALSE(skse::TryBuilderPaths(game, backing, false, create));
        CHECK(attempts == std::vector{game});
    }
    SECTION("USVFS tries the backing folder before Data") {
        first = ERROR_ACCESS_DENIED;
        CHECK_FALSE(skse::TryBuilderPaths(game, backing, true, create));
        CHECK(attempts == std::vector{backing, game});
    }
    SECTION("Vortex retries staging when the game path fails") {
        first = ERROR_PATH_NOT_FOUND;
        CHECK_FALSE(skse::TryBuilderPaths(game, backing, false, create));
        CHECK(attempts == std::vector{game, backing});
    }
    SECTION("Manual installs launch once even with case, dot and separator differences") {
        first = ERROR_FILE_NOT_FOUND;
        const auto failure = skse::TryBuilderPaths(game, LR"(c:\GAME\Data\.\Bin\..\tools\SKYRIMNANITEBUILDER.EXE)",
                                                   false, create);
        REQUIRE(failure);
        CHECK(failure->state == skse::BuilderResult::Missing);
        CHECK(attempts == std::vector{game});
    }
    SECTION("Unresolved backing path leaves just Data even under USVFS") {
        first = ERROR_ACCESS_DENIED;
        REQUIRE(skse::TryBuilderPaths(game, {}, true, create));
        CHECK(attempts == std::vector{game});
    }
    SECTION("A missing fallback does not mask a Windows block") {
        first = ERROR_ACCESS_DENIED;
        second = ERROR_FILE_NOT_FOUND;
        const auto failure = skse::TryBuilderPaths(game, backing, false, create);
        REQUIRE(failure);
        CHECK(failure->state == skse::BuilderResult::Blocked);
        CHECK(failure->code == ERROR_ACCESS_DENIED);
        CHECK(attempts == std::vector{game, backing});
    }
}

TEST_CASE("Startup sends players to the log for this launch only", "[synthetic][autocook][startup]") {
    using Result = skse::BuilderResult;
    const auto log = fs::path("Logs/build.log");
    const auto missing = Result{Result::Missing, ERROR_FILE_NOT_FOUND}.Status(log);
    CHECK(missing.contains("SkyrimNaniteBuilder.exe missing"));
    CHECK_FALSE(missing.contains("build.log"));
    const auto blocked = Result{Result::Blocked, ERROR_ACCESS_DENIED}.Status(log);
    CHECK(blocked.contains("Windows blocked SkyrimNaniteBuilder.exe (error 5)"));
    CHECK_FALSE(blocked.contains("build.log"));
    const auto timeout = Result{Result::TimedOut}.Status(log);
    CHECK(timeout.contains("timed out without progress"));
    CHECK(timeout.contains("SkyrimNanite.log"));
    CHECK_FALSE(timeout.contains("build.log"));
    const Result failed{Result::Exited, Failed};
    CHECK(failed.Status(log).contains("build.log"));
    CHECK(failed.Status({}).contains("SkyrimNanite.log"));
    CHECK_FALSE(failed.Status({}).contains("build.log"));
    CHECK(Result{Result::Exited, Skipped}.Status(log).starts_with("Skipped"));
    CHECK(Result{Result::Exited, Built}.Status(log).empty());
    const skse::BuilderLog old{123, 10};
    CHECK_FALSE(old.FreshSince(old));
    CHECK_FALSE(skse::BuilderLog{}.FreshSince(old));
    CHECK(skse::BuilderLog{123, 20}.FreshSince(old));
    CHECK(skse::BuilderLog{321, 10}.FreshSince(old));
}

TEST_CASE("Startup times out only after ten continuous minutes without builder activity", "[synthetic][autocook][startup]") {
    using namespace std::chrono_literals;
    skse::BuilderWatchdog guard;
    auto now = guard.lastProgress;
    skse::BuilderActivity sample;
    const auto idle = [&] {
        for (int i = 0; i < 119; ++i) {
            sample.cpu100ns += 156250; // One incidental UI tick per poll.
            REQUIRE_FALSE(guard.Stalled(now += 5s, sample));
        }
    };
    idle();
    SECTION("A stuck worker with a ticking UI times out") {
        CHECK(guard.Stalled(now += 5s, sample));
    }
    SECTION("A long cook can report work in different ways, even at the timeout boundary") {
        sample.cpu100ns += 50'000'000;
        REQUIRE_FALSE(guard.Stalled(now += 5s, sample));
        idle();
        ++sample.ioBytes;
        REQUIRE_FALSE(guard.Stalled(now += 5s, sample));
        idle();
        ++sample.log.size;
        REQUIRE_FALSE(guard.Stalled(now += 5s, sample));
        idle();
        CHECK(guard.Stalled(now += 5s, sample));
    }
    SECTION("Sleep does not consume the timeout") {
        REQUIRE_FALSE(guard.Stalled(now += 1h, sample));
        idle();
        CHECK(guard.Stalled(now += 5s, sample));
    }
}

TEST_CASE("Discovery names absent plugins and affected dependents in build.log", "[synthetic][autocook]") {
    Folder temp;
    BakeRequest r;
    r.game = makeGame(temp.path);
    write(r.game.pluginLists / "plugins.txt", "*Absent.esl\n*Mod.esp\n");
    // Minimal TES4 records. Stop at the missing cooker after discovery.
    const auto plugin = [](bool dependent) {
        std::string header("TES4");
        header.resize(24);
        std::string data("HEDR\x0c");
        data.resize(18);
        if (dependent) data.append("MAST\x0b\0Absent.esl\0", 17);
        header[4] = char(data.size());
        return header + data;
    };
    write(r.game.data / "Skyrim.esm", plugin(false));
    write(r.game.data / "Mod.esp", plugin(true));
    r.plan = MakePlan(r.game, {});
    r.tools = temp.path / "no tools";
    r.folder = r.previous = temp.path / "cache";
    r.log = temp.path / "build.log";
    const auto result = Bake(r, [](const BakeProgress&) {}, {});
    CHECK(result.temporary);
    const auto log = ReadText(r.log);
    CHECK(log.contains("[Warning] Missing active plugin: absent.esl"));
    CHECK(log.contains("[Warning] Skipped Mod.esp (missing master Absent.esl)"));
    CHECK(log.contains("snan_cook_world.exe"));
}

TEST_CASE("Moving the cache keeps the driver reset record", "[synthetic][autocook]") {
    Folder temp;
    const auto old = temp.path / "old", next = temp.path / "next";
    fs::create_directories(next);
    write(old / "gpu-hang.ini", "driver reset");
    SECTION("Successful transfer") {
        REQUIRE(RetirePreviousCache(old, next));
        CHECK(ReadText(next / "gpu-hang.ini") == "driver reset");
        CHECK_FALSE(fs::exists(old));
    }
    SECTION("A blocked transfer leaves the old record intact") {
        fs::create_directory(next / "gpu-hang.ini");
        CHECK_FALSE(RetirePreviousCache(old, next));
        CHECK(ReadText(old / "gpu-hang.ini") == "driver reset");
    }
}

TEST_CASE("An unusable LogPath still reaches the cook tool", "[synthetic][autocook]") {
    Folder temp;
    BakeRequest r;
    r.game = makeGame(temp.path);
    r.plan.worlds = {"Tamriel"};
    r.tools = temp.path / "no tools";
    r.folder = r.previous = temp.path / "cache";
    r.log = temp.path / "custom/build-background.log";
    SECTION("Cannot create the directory") { write(r.log.parent_path(), "file"); }
    SECTION("Cannot open the file") { fs::create_directories(r.log); }
    const auto result = Bake(r, [](const BakeProgress&) {}, {});
    CHECK(result.temporary);
    const auto log = ReadText(UserFolder() / "Logs/build-background.log");
    CHECK(log.contains("[Warning] Cannot write to LogPath"));
    CHECK(log.contains("Failed:"));
    CHECK(log.contains("snan_cook_world.exe"));
}

TEST_CASE("A damaged install is tried again and leaves nothing behind", "[synthetic][autocook]") {
    Folder temp;
    BakeRequest r;
    r.game = makeGame(temp.path);
    r.plan.detail = Detail::High;
    // More worlds are built beside the first one if there is memory for it, and fail the same way.
    r.plan.worlds = GENERATE(as<std::vector<std::string>>{}, std::vector<std::string>{"Tamriel"},
                             std::vector<std::string>{"Tamriel", "DLC2SolstheimWorld", "DLC01FalmerValley"});
    r.tools = temp.path / "no tools";
    r.folder = r.previous = temp.path / "cache/Profile-1";
    r.log = temp.path / "build.log";
    const auto result = Bake(r, [](const BakeProgress&) {}, {});
    CHECK(result.code == Failed);
    CHECK(result.temporary);
    CHECK(result.message.contains("snan_cook_world.exe"));
    CHECK(fs::is_empty(r.folder));
}

TEST_CASE("Tool output becomes steps that only move forward", "[synthetic][autocook]") {
    CookSteps steps;
    CHECK_FALSE(steps.Line("Missing models: 7, placements: 13"));
    CHECK(steps.Line("Building: Preparing distant models"));
    CHECK(steps.Step() == "Preparing models");
    const auto start = steps.Done();
    CHECK(steps.Line("Progress: 0.5000"));
    const auto half = steps.Done();
    CHECK(half > start);
    CHECK(steps.Line("Progress: 0.2500"));
    CHECK(steps.Done() == half);
    CHECK(steps.Line("Progress: nonsense"));
    CHECK(steps.Done() == half);
    CHECK(steps.Line("Building: Preparing surface textures"));
    CHECK(steps.Done() > half);
}

TEST_CASE("Arguments survive the command line", "[synthetic][autocook]") {
    CHECK(Quote(L"plain") == L"plain");
    CHECK(Quote(L"") == L"\"\"");
    CHECK(Quote(L"C:\\a b\\") == L"\"C:\\a b\\\\\"");
    CHECK(Quote(L"say \"hi\"") == L"\"say \\\"hi\\\"\"");

    BakeRequest r;
    r.game = {"C:/Skyrim/Data", "C:/lists", {}};
    r.plan.detail = Detail::Balanced;
    r.plan.seasons = {"win"};
    const auto has = [](const std::vector<std::wstring>& a, const wchar_t* text) { return std::ranges::contains(a, text); };
    const auto usual = CookArguments(r, "Tamriel", {}, "out");
    CHECK(has(usual, L"--game-data"));
    CHECK(has(usual, L"--plugin-lists"));
    CHECK(has(usual, L"--lenient"));
    CHECK(has(usual, L"256"));
    CHECK(has(usual, L"--grass-season"));
    CHECK(has(usual, L"--with-grass-lod"));
    CHECK_FALSE(has(usual, L"--reuse-cache"));
    CHECK(has(usual, L"--with-season"));
    CHECK_FALSE(has(usual, L"--virtual-terrain"));
    r.plan.virtualTerrain = true;
    const auto again = CookArguments(r, "Tamriel", "old", "out");
    CHECK(has(again, L"--virtual-terrain"));
    CHECK(has(again, L"--reuse-cache"));
    CHECK(has(again, L"--link-reuse"));
    CHECK(has(again, L"--with-grass-lod"));
    // Rocks and banks need the ground texture their plugin asks for, whatever is built.
    r.plan.detail = Detail::High;
    const auto high = CookArguments(r, "DLC2SolstheimWorld", {}, "out");
    for (const auto* arguments : {&usual, &again, &high}) CHECK(has(*arguments, L"--landscape-textures"));
    CHECK_FALSE(has(high, L"--with-season")); // Seasons only change Tamriel.
    CHECK_FALSE(has(high, L"--with-grass-lod"));
    CHECK_FALSE(has(high, L"--virtual-terrain"));
    CHECK_FALSE(has(high, L"--threads"));
    r.maxThreads = 3;
    const auto capped = CookArguments(r, "DLC2SolstheimWorld", {}, "out");
    CHECK(has(capped, L"--threads"));
    CHECK(has(capped, L"3"));
}

TEST_CASE("Worlds=all cooks every eligible outdoor worldspace while Worlds=auto keeps its exact InputKey", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    const auto ini = temp.path / "mod.ini", own = temp.path / "own.ini";
    write(ini, "[Cache]\nWorlds=auto\nAutoCookInGame=true\n");
    const auto autoSettings = Settings::Load(ini, own);
    CHECK(autoSettings.discover);
    CHECK_FALSE(autoSettings.allWorlds);
    CHECK(autoSettings.inGameCook);
    const auto autoPlan = MakePlan(game, autoSettings);
    const auto autoKey = InputKey(game, autoPlan);

    write(own, "[Cache]\nWorlds=all\nAutoCookInGame=false\n");
    const auto allSettings = Settings::Load(ini, own);
    CHECK(allSettings.discover);
    CHECK(allSettings.allWorlds);
    CHECK_FALSE(allSettings.inGameCook);
    const auto allPlan = MakePlan(game, allSettings);
    CHECK(allPlan.allWorlds);
    CHECK(InputKey(game, allPlan) != autoKey);

    // Reverting own INI back to Worlds=auto restores the exact original InputKey (zero forced rebuild).
    write(own, "[Cache]\nWorlds=auto\n");
    CHECK(InputKey(game, MakePlan(game, Settings::Load(ini, own))) == autoKey);

    auto land = [](std::uint32_t id, std::uint32_t terrain, std::uint32_t refs) {
        world::WorldspaceSummary w;
        w.formId = id;
        w.ownerPlugin = "Isles.esm";
        w.editorId = "Island" + std::to_string(id);
        w.cellCount = 4096;
        w.landCellCount = terrain;
        w.refCount = refs;
        w.hasLodCandidate = true;
        return w;
    };
    std::vector worlds{land(1, 512, 45000), land(2, 512, 40000), land(3, 512, 35000),
                       land(4, 512, 30000), land(5, 80, 1500), land(6, 63, 50000)};
    Plan p;
    p.discover = p.visited = p.allWorlds = true;
    p.excludeWorlds = {"Island2"};
    const auto sel = SelectWorlds(p, worlds, {});
    REQUIRE(sel.cook.size() == 4); // Islands 1, 3, 4, 5 (Island2 excluded, Island6 below 64 LAND cells)
    CHECK(sel.remaining.empty());
    CHECK(RecordVisitNow(temp.path, sel.cook.front()));
    CHECK(RecordVisitNow(temp.path, sel.cook.front())); // idempotent
    CHECK(LoadVisits(temp.path).size() == 1);
}

TEST_CASE("Enderal defaults to Vyn without overriding explicit worlds", "[synthetic][autocook]") {
    Folder temp;
    const auto game = makeGame(temp.path);
    using Worlds = std::vector<std::string>;

    // Skyrim retains its existing defaults.
    const auto defaults = Settings::Load({}, {});
    CHECK(defaults.worldsUseDefaults);
    CHECK(MakePlan(game, defaults).worlds == Worlds{"Tamriel"});

    // Enderal uses Vyn by default.
    write(game.data.parent_path() / "Enderal Launcher.exe", "");
    const auto enderal = MakePlan(game, defaults);
    CHECK(enderal.worlds == Worlds{"Vyn"});
    CHECK(enderal.discover);
    CHECK(enderal.visited);

    // An explicit Worlds= setting takes precedence.
    const auto ini = temp.path / "enderal.ini";
    write(ini, "[Cache]\nWorlds=MyIsland\n");

    const auto explicitSettings = Settings::Load(ini, {});
    CHECK_FALSE(explicitSettings.worldsUseDefaults);

    const auto explicitPlan = MakePlan(game, explicitSettings);
    CHECK(explicitPlan.worlds == Worlds{"MyIsland"});
    CHECK_FALSE(explicitPlan.discover);

    // AUTO uses game-specific defaults.
    write(ini, "[Cache]\nWorlds=auto\n");

    const auto autoSettings = Settings::Load(ini, {});
    CHECK(autoSettings.worlds.empty());
    CHECK(autoSettings.worldsUseDefaults);
    CHECK(autoSettings.discover);

    CHECK(MakePlan(game, autoSettings).worlds == Worlds{"Vyn"});

    // Explicit Tamriel remains selected alongside Enderal defaults.
    write(ini, "[Cache]\nWorlds=Tamriel,auto\n");

    const auto mixedSettings = Settings::Load(ini, {});
    CHECK(mixedSettings.worldsUseDefaults);
    CHECK(MakePlan(game, mixedSettings).worlds == Worlds{"Vyn", "Tamriel"});

    // AUTO retains discovery while respecting the explicit configuration.
    write(ini, "[Cache]\nWorlds=Vyn,AUTO\n");
    const auto automatic = MakePlan(game, Settings::Load(ini, {}));
    CHECK(automatic.discover);
    CHECK(automatic.worlds == Worlds{"Vyn"});
}

namespace {
struct JunctionGuard {
    fs::path link;
    bool active{};
    JunctionGuard(fs::path linkPath, const fs::path& targetPath) : link(std::move(linkPath)) {
        fs::create_directories(link.parent_path());
        std::wstring cmd = L"cmd.exe /c mklink /J \"" + link.wstring() + L"\" \"" + targetPath.wstring() + L"\"";
        STARTUPINFOW si{sizeof(si)};
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION pi{};
        if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            WaitForSingleObject(pi.hProcess, 10000);
            DWORD code = 1;
            GetExitCodeProcess(pi.hProcess, &code);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
            const auto attr = GetFileAttributesW(link.c_str());
            active = (code == 0) && attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
        }
    }
    ~JunctionGuard() {
        if (!link.empty()) RemoveDirectoryW(link.c_str());
    }
};
void makeOwnedBuild(const fs::path& dir, std::size_t payloadBytes) {
    write(dir / "0000003C/world.ssrc", "SSRC");
    write(dir / "0000003C/world.swld", std::string(payloadBytes, 'x'));
}
} // namespace

TEST_CASE("Cache manager reports storage, free disk, uncertain build estimates, and cleans only demonstrably stale builds",
          "[synthetic][autocook][cache-manager]") {
    CHECK(FormatByteSize(512) == "512 B");
    CHECK(FormatByteSize(2048) == "2.0 KiB");
    CHECK(FormatByteSize(3ull * 1024 * 1024) == "3.0 MiB");
    CHECK(FormatByteSize(2ull * kGiB) == "2.00 GiB");

    const auto balEst = EstimateBuildSpace(Detail::Balanced, 0, false, false);
    const auto highEst = EstimateBuildSpace(Detail::High, 2, true, true);
    CHECK(balEst.lowBytes > 0);
    CHECK(balEst.lowBytes < balEst.highBytes);
    CHECK(highEst.highBytes > balEst.highBytes);
    CHECK(balEst.summary.contains("estimate"));
    CHECK(balEst.summary.contains("varies"));

    Folder temp;
    const std::string profileId = "TestProfile-12345678";
    const auto profile = temp.path / "cache" / profileId;
    const auto sibling = temp.path / "cache" / "OtherProfile-87654321";

    const auto activeDir = profile / "build-20270101-120000";
    const auto staleA = profile / "build-20261229-100000";
    const auto staleB = profile / "build-20261230-100000";
    const auto pendingDir = profile / "build-20270101-130000.tmp";
    const auto userBuildDir = profile / "build-notes";
    const auto unknownDir = profile / "my-backup";

    makeOwnedBuild(activeDir, 1000);
    makeOwnedBuild(staleA, 2000);
    makeOwnedBuild(staleB, 3000);
    makeOwnedBuild(pendingDir, 500);
    write(userBuildDir / "notes.txt", "do not delete");
    write(unknownDir / "important.bin", "keep me");
    write(profile / "readme.txt", "user note");
    makeOwnedBuild(sibling / "build-20261220-000000", 1500);

    Record rec;
    rec.build = "build-20270101-120000";
    rec.key = 0x1122334455667788ull;
    rec.detail = Detail::High;
    rec.finished = "2027-01-01 12:00";
    SaveRecord(profile, rec);

    // If the running game still holds staleB open while cache.ini moved to activeDir,
    // BOTH activeDir and staleB must be preserved as active/in-use.
    {
        const auto inUseInv = InspectCacheStorage(profile, staleB, Detail::High, profileId, false);
        CHECK(inUseInv.unsafeReason.empty());
        CHECK(inUseInv.staleNames == std::vector<std::string>{"build-20261229-100000"});
        CHECK(inUseInv.reclaimableBytes == 2004u);
    }

    const auto inv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false, 1, false, false);
    CHECK(inv.profileId == profileId);
    CHECK(inv.profilePath == profile);
    CHECK(inv.activeBuildName == "build-20270101-120000");
    CHECK(inv.activeBuildBytes == 1004u);
    CHECK(inv.freeDiskBytes > 0u);
    CHECK(inv.totalProfileBytes >= 1004u + 2004u + 3004u + 504u);
    CHECK(inv.pendingBuilds == 1u);
    CHECK(inv.unknownEntries == 3u); // build-notes (no cache markers), my-backup, readme.txt
    CHECK_FALSE(inv.cookActive);
    CHECK_FALSE(inv.sharedProfile);
    CHECK_FALSE(inv.hasUnsafePath);
    CHECK(inv.unsafeReason.empty());
    CHECK(inv.snapshotToken != 0u);
    REQUIRE(inv.staleNames == std::vector<std::string>{"build-20261229-100000", "build-20261230-100000"});
    CHECK(inv.reclaimableBytes == 2004u + 3004u);

    const auto clean = CleanStaleCacheBuilds(profile, activeDir, profileId, inv.staleNames, inv.snapshotToken, false);
    INFO(clean.error);
    REQUIRE(clean.ok);
    CHECK(clean.removedCount == 2u);
    CHECK(clean.reclaimedBytes == 2004u + 3004u);
    CHECK(clean.removedNames == inv.staleNames);

    // Stale builds are gone; active, pending, unrecognized build-*, unknown files/dirs, and sibling profile remain intact.
    CHECK_FALSE(fs::exists(staleA));
    CHECK_FALSE(fs::exists(staleB));
    CHECK(fs::exists(activeDir / "0000003C/world.swld"));
    CHECK(fs::exists(pendingDir / "0000003C/world.swld"));
    CHECK(ReadText(userBuildDir / "notes.txt") == "do not delete");
    CHECK(ReadText(unknownDir / "important.bin") == "keep me");
    CHECK(ReadText(profile / "readme.txt") == "user note");
    CHECK(fs::exists(sibling / "build-20261220-000000/0000003C/world.swld"));

    const auto after = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
    CHECK(after.staleNames.empty());
    CHECK(after.reclaimableBytes == 0u);
}

TEST_CASE("Cache manager fails closed on symlinks/junctions, path escapes, shared profiles, changed selection, and concurrent cooks",
          "[synthetic][autocook][cache-manager]") {
    Folder temp;
    const std::string profileId = "SafeGuard-" + std::to_string(GetCurrentProcessId());
    const auto profile = temp.path / "cache" / profileId;
    const auto activeDir = profile / "build-20270101-120000";
    const auto staleA = profile / "build-20261229-100000";
    const auto staleB = profile / "build-20261230-100000";
    const auto outsideCanary = temp.path / "outside-canary";

    makeOwnedBuild(activeDir, 512);
    makeOwnedBuild(staleA, 1024);
    makeOwnedBuild(staleB, 1024);
    write(outsideCanary / "precious.txt", "never delete");
    Record rec;
    rec.build = "build-20270101-120000";
    rec.key = 0xabcdef0123456789ull;
    rec.finished = "2027-01-01 12:00";
    SaveRecord(profile, rec);

    const auto baseline = InspectCacheStorage(profile, activeDir, Detail::Balanced, profileId, false);
    REQUIRE(baseline.staleNames.size() == 2u);
    REQUIRE(baseline.snapshotToken != 0u);

    SECTION("Rejects path escapes, invalid names, empty lists, and zero tokens") {
        for (const std::vector<std::string>& bad : std::vector<std::vector<std::string>>{
                 {},
                 {"../outside-canary"},
                 {"..\\outside-canary"},
                 {"build-20261229-100000\\..\\outside-canary"},
                 {"build-20261229-100000.tmp"},
                 {"not-a-build"},
                 {"build-20261229-100000", "build-20261229-100000"},
             }) {
            const auto res = CleanStaleCacheBuilds(profile, activeDir, profileId, bad, baseline.snapshotToken, false);
            CHECK_FALSE(res.ok);
            CHECK(res.removedCount == 0u);
        }
        const auto zeroTok = CleanStaleCacheBuilds(profile, activeDir, profileId, baseline.staleNames, 0u, false);
        CHECK_FALSE(zeroTok.ok);
        CHECK(fs::exists(staleA));
        CHECK(fs::exists(staleB));
        CHECK(ReadText(outsideCanary / "precious.txt") == "never delete");
    }

    SECTION("Rejects changed selection and stale snapshot token") {
        const std::vector<std::string> subset{"build-20261229-100000"};
        const auto subRes = CleanStaleCacheBuilds(profile, activeDir, profileId, subset, baseline.snapshotToken, false);
        CHECK_FALSE(subRes.ok);
        CHECK(subRes.removedCount == 0u);

        // Mutate a stale build after preview -> snapshotToken must no longer match.
        write(staleA / "0000003C/extra.bin", "mutated");
        const auto changed = CleanStaleCacheBuilds(profile, activeDir, profileId, baseline.staleNames, baseline.snapshotToken, false);
        CHECK_FALSE(changed.ok);
        CHECK(changed.removedCount == 0u);
        CHECK(changed.error.contains("changed"));
        CHECK(fs::exists(staleA));
        CHECK(fs::exists(staleB));
    }

    SECTION("Refuses cleanup during in-game cook or active external builder mutex") {
        const auto inGameInv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, true);
        CHECK(inGameInv.cookActive);
        CHECK(inGameInv.staleNames.empty());
        const auto inGameClean = CleanStaleCacheBuilds(profile, activeDir, profileId, baseline.staleNames, baseline.snapshotToken, true);
        CHECK_FALSE(inGameClean.ok);
        CHECK(inGameClean.removedCount == 0u);

        HANDLE readyEvt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE stopEvt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        REQUIRE(readyEvt != nullptr);
        REQUIRE(stopEvt != nullptr);
        bool mutexAcquired = false;
        std::thread fakeBuilder([&] {
            const auto name = L"Local\\SkyrimNaniteBuild-" + FromUtf8(profileId).wstring();
            HANDLE mtx = CreateMutexW(nullptr, FALSE, name.c_str());
            if (mtx && WaitForSingleObject(mtx, 2000) == WAIT_OBJECT_0) {
                mutexAcquired = true;
                SetEvent(readyEvt);
                WaitForSingleObject(stopEvt, 10000);
                ReleaseMutex(mtx);
            } else {
                SetEvent(readyEvt);
            }
            if (mtx) CloseHandle(mtx);
        });
        WaitForSingleObject(readyEvt, 5000);
        REQUIRE(mutexAcquired);

        CHECK(IsBuildActiveForProfile(profileId));
        const auto mtxInv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
        CHECK(mtxInv.cookActive);
        CHECK(mtxInv.staleNames.empty());
        const auto mtxClean = CleanStaleCacheBuilds(profile, activeDir, profileId, baseline.staleNames, baseline.snapshotToken, false);
        CHECK_FALSE(mtxClean.ok);
        CHECK(mtxClean.removedCount == 0u);

        SetEvent(stopEvt);
        fakeBuilder.join();
        CloseHandle(readyEvt);
        CloseHandle(stopEvt);
        CHECK_FALSE(IsBuildActiveForProfile(profileId));
        CHECK(fs::exists(staleA));
        CHECK(fs::exists(staleB));
    }

    SECTION("Refuses mismatched profile ID, missing cache.ini, and shared sibling junction") {
        const auto wrongId = InspectCacheStorage(profile, activeDir, Detail::High, "DifferentProfile-99999999", false);
        CHECK(wrongId.sharedProfile);
        CHECK(wrongId.staleNames.empty());

        const auto siblingLink = temp.path / "cache" / "SiblingProfile-00000001";
        JunctionGuard sibJunc(siblingLink, profile);
        REQUIRE(sibJunc.active);
        const auto sharedInv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
        CHECK(sharedInv.sharedProfile);
        CHECK(sharedInv.staleNames.empty());
        const auto sharedClean = CleanStaleCacheBuilds(profile, activeDir, profileId, baseline.staleNames, baseline.snapshotToken, false);
        CHECK_FALSE(sharedClean.ok);
        CHECK(sharedClean.removedCount == 0u);

        fs::remove(profile / "cache.ini");
        const auto noIni = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
        CHECK(noIni.staleNames.empty());
        CHECK_FALSE(noIni.unsafeReason.empty());
    }

    SECTION("Fails closed on directory junctions at profile root, build root, or nested inside a build") {
        // 1. Profile folder itself is a junction.
        const auto linkedProfile = temp.path / "linked-root" / profileId;
        {
            JunctionGuard profJunc(linkedProfile, profile);
            REQUIRE(profJunc.active);
            const auto inv = InspectCacheStorage(linkedProfile, activeDir, Detail::High, profileId, false);
            CHECK(inv.hasUnsafePath);
            CHECK(inv.staleNames.empty());
            const auto res = CleanStaleCacheBuilds(linkedProfile, activeDir, profileId, baseline.staleNames, baseline.snapshotToken, false);
            CHECK_FALSE(res.ok);
            CHECK(res.removedCount == 0u);
        }

        // 2. Direct stale build folder is a junction pointing outside.
        {
            const auto linkedBuild = profile / "build-20261228-090000";
            JunctionGuard buildJunc(linkedBuild, outsideCanary);
            REQUIRE(buildJunc.active);
            const auto inv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
            CHECK(inv.hasUnsafePath);
            CHECK(inv.staleNames.empty());
            const auto res = CleanStaleCacheBuilds(profile, activeDir, profileId, baseline.staleNames, baseline.snapshotToken, false);
            CHECK_FALSE(res.ok);
            CHECK(res.removedCount == 0u);
            CHECK(ReadText(outsideCanary / "precious.txt") == "never delete");
        }

        // 3. Nested junction inside an otherwise valid stale build folder.
        {
            const auto nestedLink = staleA / "0000003C" / "escape-link";
            JunctionGuard nestedJunc(nestedLink, outsideCanary);
            REQUIRE(nestedJunc.active);
            const auto inv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
            CHECK(inv.hasUnsafePath);
            CHECK(inv.staleNames.empty());
            const auto res = CleanStaleCacheBuilds(profile, activeDir, profileId, baseline.staleNames, baseline.snapshotToken, false);
            CHECK_FALSE(res.ok);
            CHECK(res.removedCount == 0u);
            CHECK(ReadText(outsideCanary / "precious.txt") == "never delete");
        }
    }

    SECTION("Preserves user copy of a build folder even when it contains cache markers") {
        const auto userCopy = profile / "build-20261230-100000 - Copy";
        const auto subsecond = profile / "build-20261231-194708-143";
        makeOwnedBuild(userCopy, 777);
        makeOwnedBuild(subsecond, 888);

        const auto inv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
        CHECK(inv.unsafeReason.empty());
        CHECK(inv.unknownEntries == 1u); // userCopy must be preserved as unrecognized
        CHECK(inv.staleNames == std::vector<std::string>{
            "build-20261229-100000", "build-20261230-100000", "build-20261231-194708-143"});

        const auto res = CleanStaleCacheBuilds(profile, activeDir, profileId, inv.staleNames, inv.snapshotToken, false);
        INFO(res.error);
        REQUIRE(res.ok);
        CHECK(res.removedCount == 3u);
        CHECK(fs::exists(userCopy / "0000003C/world.swld"));
    }

    SECTION("Fails closed when non-empty activeBuildPath cannot be verified") {
        const auto missingActive = profile / "build-20270101-999999";
        const auto inv = InspectCacheStorage(profile, missingActive, Detail::High, profileId, false);
        CHECK(inv.hasUnsafePath);
        CHECK(inv.staleNames.empty());
        CHECK(inv.unsafeReason.contains("could not be verified"));
        const auto res = CleanStaleCacheBuilds(profile, missingActive, profileId, baseline.staleNames, baseline.snapshotToken, false);
        CHECK_FALSE(res.ok);
        CHECK(res.removedCount == 0u);
        CHECK(fs::exists(staleA));
        CHECK(fs::exists(staleB));
    }

    SECTION("Partial deletion keeps cache markers intact and reports earlier removed builds") {
        // Put a non-marker file in staleB and hold an exclusive lock on it so staleB fails partway
        // AFTER staleA is deleted; staleB's markers must remain intact so staleB is never stranded.
        const auto lockedFile = staleB / "0000003C/aaa_locked.bin";
        write(lockedFile, "locked payload");
        const auto inv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
        REQUIRE(inv.staleNames == std::vector<std::string>{"build-20261229-100000", "build-20261230-100000"});

        HANDLE lockH = CreateFileW(lockedFile.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
        REQUIRE(lockH != INVALID_HANDLE_VALUE);
        const auto partial = CleanStaleCacheBuilds(profile, activeDir, profileId, inv.staleNames, inv.snapshotToken, false);
        CloseHandle(lockH);

        CHECK_FALSE(partial.ok);
        CHECK(partial.removedCount == 1u);
        CHECK(partial.error.contains("Removed 1 old build before error"));
        CHECK_FALSE(fs::exists(staleA));
        // Marker files in staleB were deferred and must still be intact so staleB stays recognizable and retryable!
        CHECK(fs::exists(staleB / "0000003C/world.ssrc"));
        CHECK(fs::exists(staleB / "0000003C/world.swld"));

        const auto retryInv = InspectCacheStorage(profile, activeDir, Detail::High, profileId, false);
        CHECK(retryInv.staleNames == std::vector<std::string>{"build-20261230-100000"});
        const auto retryRes = CleanStaleCacheBuilds(profile, activeDir, profileId, retryInv.staleNames, retryInv.snapshotToken, false);
        INFO(retryRes.error);
        REQUIRE(retryRes.ok);
        CHECK(retryRes.removedCount == 1u);
        CHECK_FALSE(fs::exists(staleB));
    }
}
