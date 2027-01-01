#include "autocook/AutoCook.h"
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/WorldCooker.h"
#include "pipeline/WorldFxExtractor.h"
#include "pipeline/ProfileSources.h"
#include "pipeline/LandscapeMaterials.h"
#include "pipeline/MountainCasters.h"
#include "pipeline/QuestTrees.h"
#include "pipeline/GrassCacheBuilder.h"
#include "pipeline/GrassLod.h"
#include "pipeline/GroundNoise.h"
#include "pipeline/BinaryFile.h"
#include "pipeline/ReadAhead.h"
#include "pipeline/StageTimer.h"
#include "pipeline/StaticLightCache.h"
#include "world/EnableParents.h"
#include "world/Mo2Profile.h"
#include "world/StockObjectLod.h"
#include "world/TerrainShadow.h"
#include "world/LandSurface.h"
#include "world/SeasonSwaps.h"
#include "world/VirtualTerrain.h"
#include "pipeline/VirtualTerrainMaterials.h"
#include <meshoptimizer.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <format>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <thread>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
using namespace snan;
using namespace snan::pipeline;
namespace fs = std::filesystem;
namespace
{
std::string describeException(const char *stage, const std::exception &e)
{
    const char *what = e.what();
    const bool opaque = !what || !*what || std::string_view(what) == "Unknown exception";
    if (opaque)
        return std::format("[{}] {} ({})", stage, (what && *what) ? what : "empty exception", typeid(e).name());
    if (std::string_view(what).starts_with('[')) return what;
    return std::format("[{}] {}", stage, what);
}
unsigned positive(const std::string &s)
{
    unsigned value{};
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (error != std::errc{} || end != s.data() + s.size() || !value)
        throw std::invalid_argument("Expected positive integer, got " + s);
    return value;
}
void publishAlias(const fs::path &source, const fs::path &alias)
{
    io::PendingFile file(alias);
    std::error_code ec;
    fs::create_hard_link(source, file.temporary, ec);
    if (ec) fs::copy_file(source, file.temporary);
    file.publish();
}
void usage()
{
    std::cout << "snan_cook_world --check-profile CACHE --mo2-dir DIR --mo2-profile NAME [--stock-data DIR]\n"
                 "snan_cook_world --grass-lod CACHE_DIR [--layers 2|4]\n"
                 "snan_cook_world --add-season WORLD_DIR SEASONAL_WORLD_DIR win|spr|sum|aut\n"
                 "snan_cook_world --virtual-terrain-only --mo2-dir DIR --mo2-profile NAME --out DIR [--world FORM]\n"
                 "  --virtual-terrain adds world.svt, world.svm, terrain textures and shadows to an integrated cook.\n"
                 "  Add --terrain-geometry-only to either mode to skip the material bake.\n"
                 "snan_cook_world (--swld FILE | [--world 0x0000003C|EditorID] [--track-parents] [--static-lights | --lights-only] [--city-buildings [--quest-tree]] [--terrain-shadows [--mountain-shadows] [--land-surface]] [--landscape-textures [--projected-snow]] [--ground-noise | --dark-ground-noise]) "
                 "(--data DIR | (--mo2-dir DIR --mo2-profile NAME [--stock-data DIR] | --game-data DIR --plugin-lists DIR) [--vr-order FILE] [--lenient] [--include-dyndolod] [--stock-object-lod [--native-city-lod]]) [--extra-data DIR] --out DIR "
                 "[--grass-dir DIR] [--grass-worldspace NAME] [--grass-stride 1..16] [--grass-season win|spr|sum|aut] [--season win|spr|sum|aut] [--threads N] [--atlas-size N] [--max-atlas-slices 1..4096] [--format bc3|rgba8] [--package [--with-grass-lod] [--with-season win|spr|sum|aut]...] [--force | --reuse-cache DIR [--fast-reuse] [--link-reuse]]\n";
}
std::optional<uint32_t> tryParseHexOrDecWorld(std::string_view s)
{
    if (s.empty()) return std::nullopt;
    bool hex = s.starts_with("0x") || s.starts_with("0X");
    if (hex) s.remove_prefix(2);
    else if (s.size() == 8 && std::ranges::all_of(s, [](char c) {
                 return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
             }))
        hex = true;
    uint32_t id{};
    auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), id, hex ? 16 : 10);
    if (err != std::errc{} || end != s.data() + s.size() || !id) return std::nullopt;
    return id;
}
struct Settings
{
    fs::path swld, data, extra, out, grassDir, checkProfile;
    std::string grassWorld, worldSpec;
    GrassCookOptions grassOpts;
    world::Mo2Options mo2;
    bool landSurface = false, staticLights = false, lightsOnly = false;
    CookWorldOptions opts;
    bool trackParents = false, questTree = false, landscapeTextures = false, mountainShadows = false, projectedSnow = false;
    bool fastReuse = false, cityBuildings = false, terrainShadows = false, stockObjects = false, nativeCity = false;
    bool groundNoise = false, onlyDarkNoise = false, showProgress = false, grassLod = false;
    AtlasOptions atlasOpts{.maxSlices = 2048, .format = AtlasFormat::BC3};
    bool virtualTerrain{}, terrainOnly{}, geometryOnly{};
};
// Several parts of a bake talk at the same time. This keeps the lines of each thread whole.
class WholeLines final : std::streambuf
{
    std::ostream &stream_;
    std::streambuf *target_;
    size_t index_;
    std::string &line()
    {
        thread_local std::array<std::string, 3> lines;
        return lines[index_];
    }
    static std::mutex &gate()
    {
        static std::mutex mutex;
        return mutex;
    }
    std::streamsize xsputn(const char *text, std::streamsize count) override
    {
        auto &mine = line();
        mine.append(text, size_t(count));
        if (const auto end = mine.rfind('\n'); end != mine.npos)
        {
            const std::lock_guard guard(gate());
            target_->sputn(mine.data(), std::streamsize(end + 1));
            mine.erase(0, end + 1);
        }
        return count;
    }
    int_type overflow(int_type c) override
    {
        const char one = traits_type::to_char_type(c);
        if (!traits_type::eq_int_type(c, traits_type::eof())) xsputn(&one, 1);
        return traits_type::not_eof(c);
    }
    int sync() override
    {
        const std::lock_guard guard(gate());
        return target_->pubsync();
    }

  public:
    WholeLines(std::ostream &stream, size_t index) : stream_(stream), target_(stream.rdbuf(this)), index_(index) {}
    ~WholeLines()
    {
        stream_.rdbuf(target_);
        stream_ << line();
    }
};
// Work with a thread of its own. Unlike with std::async, one that waits never holds up another.
template <class T> class Side
{
    std::future<T> result_;
    std::jthread thread_; // Last, so that it ends before anything else goes.

  public:
    template <class F> explicit Side(F work)
    {
        std::packaged_task<T()> task(std::move(work));
        result_ = task.get_future();
        thread_ = std::jthread(std::move(task));
    }
    T Get() { return result_.get(); }
};
// Parts of the usual world that its seasons build on. They start early and wait here for each.
class Milestones
{
  public:
    enum Part : unsigned { Placements = 1, Models = 2, Colors = 4, Normals = 8, Everything = 16, GrassReady = 32 };
    void Done(Part part)
    {
        const std::lock_guard guard(mutex_);
        done_ |= part;
        changed_.notify_all();
    }
    void Stop()
    {
        const std::lock_guard guard(mutex_);
        stopped_ = true;
        changed_.notify_all();
    }
    void Wait(Part part)
    {
        std::unique_lock guard(mutex_);
        changed_.wait(guard, [&] { return stopped_ || (done_ & part); });
        if (!(done_ & part)) throw std::runtime_error("The usual world was not finished");
    }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    unsigned done_{};
    bool stopped_{};
};
// What the seasons of one world share with its usual bake. Only that one changes it.
struct Shared
{
    fs::path base; // The usual world's folder.
    fs::path previous; // An earlier build of the usual world, if its unchanged inputs can be told by their files.
    world::VirtualFileSystem meshes;
    world::Mo2Profile profile;
    ProfileSources sources;
    std::vector<world::SwapFile> swaps; // Of the scan.
    std::unique_ptr<world::WorldScan> scan;
    uint32_t targetWorld = 0x3cu;
    size_t scans = 1; // Worlds that come out of `scan`.
    std::atomic_size_t scanned{};
    CookMemo memo;
    std::unique_ptr<ReadAhead> ahead; // For a first build. Uses `meshes`.
    std::string baseGrassSeason;
    GrassCookStats baseGrassStats;
    Milestones parts;
};
// A few seasons beside the usual world need another 2 GB or so.
bool roomy()
{
    MEMORYSTATUSEX memory{sizeof(memory)};
    return GlobalMemoryStatusEx(&memory) && memory.ullAvailPhys > (8ull << 30);
}
int cook(Settings settings, Shared &shared, std::ostream &log, std::ostream &err, bool seasonal);
void addSeason(const fs::path &world, const fs::path &work, const std::string &season, std::ostream &log);

bool sameBinaryFile(const fs::path &a, const fs::path &b)
{
    if (!fs::exists(b) || fs::file_size(a) != fs::file_size(b)) return false;
    std::vector<char> x(size_t(fs::file_size(a))), y(x.size());
    std::ifstream(a, std::ios::binary).read(x.data(), std::streamsize(x.size()));
    std::ifstream(b, std::ios::binary).read(y.data(), std::streamsize(y.size()));
    return x == y;
}

int runGrassLod(int argc, wchar_t **argv)
try
{
    uint32_t layers = 4;
    if (argc == 4 && std::wstring_view(argv[2]) == L"--layers" &&
        (std::wstring_view(argv[3]) == L"2" || std::wstring_view(argv[3]) == L"4"))
        layers = std::wstring_view(argv[3]) == L"2" ? 2u : 4u;
    else if (argc != 2)
        throw std::runtime_error("Usage: snan_cook_world --grass-lod <cache directory> [--layers 2|4]");
    const fs::path dir(argv[1]);
    const auto start = std::chrono::steady_clock::now();
    SgrsGrassCache grass;
    std::string error;
    if (!LoadSgrsFile(dir / "grass.sgrs", grass, &error))
        throw std::runtime_error(error);
    const auto atlas = SnanTextureAtlas::Load(dir / "diffuse.satl");
    const auto lod = BakeGrassLod(grass, atlas, layers);
    SaveGrassLod(dir / "grass.slod", grass, atlas, lod);
    std::cout << "grass.slod meshes=" << lod.entries.size() << "/" << grass.meshes.size() << " bytes=" << lod.rgba.size()
              << " layers=" << lod.layerCount << " seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << '\n';
    for (const auto &entry : lod.entries)
        std::cout << "  " << entry.mesh << " " << grass.meshes[entry.mesh].nifPath << '\n';
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}

int runAddSeason(int argc, wchar_t **argv)
try
{
    if (argc != 4)
    {
        std::cerr << "Usage: snan_cook_world --add-season <world folder> <seasonal bake's world folder> win|spr|sum|aut\n";
        return 2;
    }
    const fs::path world = argv[1], from = argv[2], season = argv[3];
    if (!world::IsSeason(season.string())) throw std::runtime_error("The season must be win, spr, sum or aut");
    const auto base = LoadProfileSources(world / "world.ssrc"), extra = LoadProfileSources(from / "world.ssrc");
    if (base.world != extra.world || base.full != extra.full || base.light != extra.light ||
        base.plugins != extra.plugins || base.archives != extra.archives)
        throw std::runtime_error("The two bakes come from different worlds or load orders");
    const auto target = world / season;
    if (fs::exists(target)) throw std::runtime_error("This world already has that season: " + target.string());
    const auto work = world / (season.wstring() + L".tmp");
    fs::remove_all(work);
    fs::create_directories(work / "meshes");
    try
    {
        uintmax_t bytes = 0;
        for (const auto *name : {"world.swld", "world.sman", "world.ssrc", "world.smtl", "world.spar", "world.semi",
                                 "world.sani", "world.sfx", "world.slit", "world.land", "land.satl", "terrain.sthf",
                                 "world.svt", "world.svm", "terrain-diffuse.satl", "terrain-normal.satl",
                                 "mountains.sthf", "grass.sgrs", "grass.slod", "season.txt", "city-buildings.txt", "build.json"})
        {
            if (!fs::exists(from / name)) continue;
            fs::copy_file(from / name, work / name);
            bytes += fs::file_size(work / name);
        }
        for (const auto *name : {"diffuse.satl", "normal.satl"})
        {
            if (!fs::exists(from / name)) continue;
            const auto atlas = SnanTextureAtlas::Load(from / name);
            const auto own = atlas.SaveShared(work / name);
            bytes += fs::file_size(work / name);
            std::cout << name << ": " << own << " of " << atlas.paths.size() << " slices are new\n";
        }
        size_t added = 0;
        for (const auto &e : fs::directory_iterator(from / "meshes"))
        {
            if (e.path().extension() != ".snan") continue;
            if (sameBinaryFile(e.path(), world / "meshes" / e.path().filename())) continue;
            fs::copy_file(e.path(), work / "meshes" / e.path().filename());
            bytes += e.file_size();
            ++added;
        }
        (void)LoadProfileSources(work / "world.ssrc");
        fs::rename(work, target);
        std::cout << season.string() << ": " << added << " new meshes, " << bytes / 1000000 << " MB added\n";
    }
    catch (...)
    {
        std::error_code ec;
        fs::remove_all(work, ec);
        throw;
    }
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
} // namespace
int wmain(int argc, wchar_t **argv)
try
{
    const WholeLines lines[]{{std::cout, 0}, {std::cerr, 1}, {std::clog, 2}};
    if (argc >= 2 && std::wstring_view(argv[1]) == L"--grass-lod")
        return runGrassLod(argc - 1, argv + 1);
    if (argc >= 2 && std::wstring_view(argv[1]) == L"--add-season")
        return runAddSeason(argc - 1, argv + 1);
    Settings settings;
    auto &[swld, data, extra, out, grassDir, checkProfile, grassWorld, worldSpec, grassOpts, mo2, landSurface, staticLights,
           lightsOnly, opts, trackParents, questTree, landscapeTextures, mountainShadows, projectedSnow, fastReuse, cityBuildings,
           terrainShadows, stockObjects, nativeCity, groundNoise, onlyDarkNoise, showProgress, grassLod, atlasOpts,
           virtualTerrain, terrainOnly, geometryOnly] = settings;
    for (int i = 1; i < argc; ++i)
    {
        const auto key = autocook::Utf8(argv[i]);
        if (key == "--help")
        {
            usage();
            return 0;
        }
        if (key == "--include-dyndolod") { mo2.includeDynDolod = true; continue; }
        if (key == "--fast-reuse") { fastReuse = true; continue; }
        if (key == "--with-grass-lod") { grassLod = true; continue; }
        if (key == "--package") { opts.package = true; continue; }
        if (key == "--track-parents") { trackParents = true; continue; }
        if (key == "--city-buildings") { cityBuildings = true; continue; }
        if (key == "--quest-tree") { questTree = true; continue; }
        if (key == "--landscape-textures") { landscapeTextures = true; continue; }
        if (key == "--projected-snow") { projectedSnow = true; continue; }
        if (key == "--terrain-shadows") { terrainShadows = true; continue; }
        if (key == "--static-lights") { staticLights = true; continue; }
        if (key == "--lights-only") { lightsOnly = staticLights = true; continue; }
        if (key == "--land-surface") { landSurface = true; continue; }
        if (key == "--terrain-geometry-only") { geometryOnly = true; continue; }
        if (key == "--virtual-terrain" || key == "--virtual-terrain-only") {
            virtualTerrain = terrainShadows = true;
            terrainOnly |= key == "--virtual-terrain-only";
            continue;
        }
        if (key == "--ground-noise") { groundNoise = true; continue; }
        if (key == "--dark-ground-noise") { groundNoise = onlyDarkNoise = true; continue; }
        if (key == "--lenient") { mo2.lenient = true; continue; }
        if (key == "--progress") { showProgress = true; continue; }
        if (key == "--link-reuse") { opts.linkReuse = true; continue; }
        if (key == "--mountain-shadows") { mountainShadows = true; continue; }
        if (key == "--stock-object-lod") { stockObjects = true; continue; }
        if (key == "--native-city-lod") { nativeCity = true; continue; }
        if (key == "--force")
        {
            opts.forceRebuild = true;
            continue;
        }
        if (++i == argc)
            throw std::invalid_argument("Missing value for " + key);
        const auto value = autocook::Utf8(argv[i]);
        if (key == "--swld")
            swld = argv[i];
        else if (key == "--world")
            worldSpec = value;
        else if (key == "--data")
            data = argv[i];
        else if (key == "--mo2-dir") mo2.directory = argv[i];
        else if (key == "--check-profile") checkProfile = argv[i];
        else if (key == "--mo2-profile") mo2.profile = argv[i];
        else if (key == "--stock-data") mo2.stockData = argv[i];
        else if (key == "--vr-order") mo2.vrOrder = argv[i];
        else if (key == "--game-data") mo2.gameData = argv[i];
        else if (key == "--plugin-lists") mo2.pluginLists = argv[i];
        else if (key == "--grass-dir") grassDir = argv[i];
        else if (key == "--grass-worldspace") grassWorld = value;
        else if (key == "--grass-season")
        {
            if (value != "win" && value != "spr" && value != "sum" && value != "aut")
                throw std::invalid_argument("--grass-season must be win, spr, sum or aut");
            grassOpts.season = value;
        }
        else if (key == "--season")
        {
            if (!world::IsSeason(value)) throw std::invalid_argument("--season must be win, spr, sum or aut");
            mo2.season = value;
        }
        else if (key == "--with-season")
        {
            if (!world::IsSeason(value) || std::ranges::contains(mo2.moreSeasons, value))
                throw std::invalid_argument("--with-season must be win, spr, sum or aut, each at most once");
            mo2.moreSeasons.push_back(value);
        }
        else if (key == "--grass-stride")
        {
            grassOpts.thinningStride = positive(value);
            if (grassOpts.thinningStride > 16) throw std::invalid_argument("--grass-stride must be 1..16");
        }
        else if (key == "--extra-data")
            extra = argv[i];
        else if (key == "--out")
            out = argv[i];
        else if (key == "--reuse-cache")
            opts.reuseDirectory = argv[i];
        else if (key == "--threads")
            opts.threads = atlasOpts.threads = positive(value);
        else if (key == "--atlas-size")
            atlasOpts.sliceSize = positive(value);
        else if (key == "--max-atlas-slices")
            atlasOpts.maxSlices = positive(value);
        else if (key == "--format")
        {
            if (value == "bc3" || value == "BC3")
                atlasOpts.format = AtlasFormat::BC3;
            else if (value == "rgba8" || value == "RGBA8")
                atlasOpts.format = AtlasFormat::RGBA8;
            else
                throw std::invalid_argument("Expected bc3 or rgba8 for --format, got " + value);
        }
        else
            throw std::invalid_argument("Unknown option " + key);
    }
    bool profileMode = !mo2.directory.empty() || !mo2.profile.empty() || !mo2.gameData.empty();
    if (grassLod && !opts.package)
        throw std::invalid_argument("--with-grass-lod requires --package");
    if (opts.package && (!profileMode || !swld.empty() || out.empty() || !checkProfile.empty() ||
                         (fs::exists(out) && (!fs::is_directory(out) || !fs::is_empty(out)))))
        throw std::invalid_argument("--package requires an integrated profile scan and a new output directory");
    if (!mo2.season.empty() && (!profileMode || !swld.empty()))
        throw std::invalid_argument("--season requires an integrated MO2 scan");
    if (grassOpts.season.empty()) grassOpts.season = mo2.season;
    grassOpts.threads = opts.threads;
    grassOpts.skipMalformedCells = mo2.lenient && grassDir.empty();
    if (grassOpts.thinningStride == 1) grassOpts.scaleBoost = 1.f; // Nothing removed, nothing to make up for.
    // At most every tenth of a second. The builder window reads these lines.
    std::mutex reportMutex;
    auto reported = std::chrono::steady_clock::time_point{};
    const auto tick = [&](size_t done, size_t total) {
        const auto now = std::chrono::steady_clock::now();
        const std::lock_guard guard(reportMutex);
        if (!total || (done < total && now - reported < std::chrono::milliseconds(100))) return;
        reported = now;
        std::cout << std::format("Progress: {:.4f}", double(done) / double(total)) << std::endl;
    };
    if (showProgress) opts.progress = atlasOpts.progress = tick;
    if (trackParents && (!swld.empty() || !checkProfile.empty() || !profileMode))
        throw std::invalid_argument("--track-parents requires an integrated MO2 scan without --swld or --check-profile");
    if (staticLights && (!checkProfile.empty() || !swld.empty() || !profileMode || out.empty() ||
                         (fs::exists(out) && (!fs::is_directory(out) || !fs::is_empty(out)))))
        throw std::invalid_argument("Static lights require an integrated profile scan and fresh output directory");
    if (lightsOnly && (stockObjects || terrainShadows || trackParents || cityBuildings || landscapeTextures))
        throw std::invalid_argument("--lights-only is a standalone diagnostic scan");
    if (landSurface && (!terrainShadows || !checkProfile.empty()))
        throw std::invalid_argument("--land-surface requires an integrated --terrain-shadows cook");
    if (virtualTerrain && !checkProfile.empty())
        throw std::invalid_argument("--virtual-terrain requires an integrated world scan");
    if (geometryOnly && !virtualTerrain)
        throw std::invalid_argument("--terrain-geometry-only requires --virtual-terrain or --virtual-terrain-only");
    if (terrainOnly && (landSurface || staticLights || stockObjects || cityBuildings || trackParents ||
                        landscapeTextures || mountainShadows || grassLod || !grassDir.empty() || opts.package ||
                        !opts.reuseDirectory.empty() || groundNoise))
        throw std::invalid_argument("--virtual-terrain-only cannot also cook objects or other optional outputs");
    if (!checkProfile.empty()) {
        if (!profileMode || !out.empty() || !swld.empty() || !data.empty())
            throw std::invalid_argument("--check-profile CACHE requires MO2 options and no output path");
        const auto sources = LoadProfileSources(checkProfile / "world.ssrc");
        const auto cached = world::LoadSwldFile(checkProfile / "world.swld");
        if (sources.loadOrderHash != cached.loadOrderHash || sources.world != cached.worldspaceFormId)
            throw std::runtime_error("world.ssrc does not belong to this world cache");
        world::VirtualFileSystem vfs;
        const auto profile = world::MountMo2Profile(vfs, mo2);
        CheckMountedSources(sources, profile, vfs);
        std::cout << "Profile inputs match: " << sources.plugins.size() << " plugins, " << sources.archives.size()
                  << " archives, " << sources.assets.size() << " asset paths\n";
        return 0;
    }
    const bool integratedScan = staticLights || trackParents || cityBuildings || terrainShadows || landscapeTextures || !worldSpec.empty();
    if (!worldSpec.empty() && !swld.empty())
        throw std::invalid_argument("--world cannot be combined with --swld");
    if (questTree && !cityBuildings) throw std::invalid_argument("--quest-tree requires --city-buildings");
    if (projectedSnow && !landscapeTextures) throw std::invalid_argument("--projected-snow requires --landscape-textures");
    if (mountainShadows && !terrainShadows) throw std::invalid_argument("--mountain-shadows requires --terrain-shadows");
    if (swld.empty() != integratedScan || (data.empty() != profileMode) || out.empty())
    {
        usage();
        return 2;
    }
    if (integratedScan && (!profileMode || mo2.includeDynDolod || fs::exists(out / "world.swld") ||
                           fs::exists(out / "world.spar") || fs::exists(out / "world.smtl") ||
                           fs::exists(out / "world.semi")))
        throw std::invalid_argument("Integrated scans require MO2 mode, omitted DynDOLOD records and fresh world files");
    if (terrainShadows && (fs::is_symlink(out) || (fs::exists(out) && (!fs::is_directory(out) || !fs::is_empty(out)))))
        throw std::invalid_argument("--terrain-shadows requires a fresh output directory");
    if (stockObjects && (!profileMode || mo2.stockData.empty() || mo2.includeDynDolod || fs::is_symlink(out) ||
                         fs::exists(out / "stock-objects")))
        throw std::invalid_argument("--stock-object-lod requires MO2 mode, --stock-data and a new stock-objects stage");
    if (nativeCity && (!stockObjects || !cityBuildings || atlasOpts.format != AtlasFormat::BC3 ||
                       (atlasOpts.sliceSize != 256 && atlasOpts.sliceSize != 512) || fs::exists(out / "native-city")))
        throw std::invalid_argument("--native-city-lod requires --stock-object-lod, --city-buildings, 256 or 512 BC3 and a fresh stage");
    if (atlasOpts.maxSlices > kMaxAtlasSlices)
        throw std::invalid_argument("--max-atlas-slices exceeds the two-array limit of 4096");
    if (fastReuse && opts.reuseDirectory.empty())
        throw std::invalid_argument("--fast-reuse requires --reuse-cache");
    if (!opts.reuseDirectory.empty() && (!profileMode || opts.forceRebuild || fs::exists(out / "meshes") ||
        fs::exists(out / "world.sman") || fs::exists(out / "tamriel.sman")))
        throw std::invalid_argument("--reuse-cache requires MO2 mode and a fresh output directory without --force");
    opts.writeReuseIndex = profileMode;
    if (!mo2.moreSeasons.empty() && (!opts.package || !integratedScan || !mo2.season.empty() || questTree || stockObjects ||
                                     nativeCity || landSurface || staticLights || opts.maxMeshes))
        throw std::invalid_argument("--with-season requires a plain --package build of the usual world");

    const StageTimer timer(std::cout);
    // Configure meshoptimizer before starting any workers. Each concurrent
    // simplification can borrow a block. Larger jobs use its usual allocator.
    if (opts.reuseDirectory.empty() && roomy())
    {
        if (opts.package) opts.geometryCacheBytes = 128u << 20;
        try { meshopt_setAllocatorCache(std::clamp(opts.threads, 1u, 16u), 1u << 20); }
        catch (const std::bad_alloc &) {} // Optional scratch space.
    }
    std::jthread devices;
    if (opts.package) devices = std::jthread([] { PrepareAtlasDevices(6); });
    Shared shared;
    shared.base = out;
    shared.baseGrassSeason = grassOpts.season;
    shared.scans = 1 + mo2.moreSeasons.size();
    if (fastReuse) shared.previous = opts.reuseDirectory;
    opts.fastSources = fastReuse;
    opts.started = ProfileTimestamp();
    if (!mo2.moreSeasons.empty()) opts.memo = &shared.memo;
    // Returns what there is to say about the season.
    const auto addTo = [&](const std::string &season) {
        // Only a finished season gets the name that the plugin looks for.
        const auto work = out / (season + ".tmp");
        std::ostringstream log;
        try
        {
            auto next = settings;
            next.out = work;
            next.mo2.season = next.grassOpts.season = season;
            next.groundNoise = next.onlyDarkNoise = false;
            // Only for the models that the usual world does not have.
            next.opts.reuseDirectory = shared.previous.empty() ? fs::path{} : shared.previous / season;
            if (!fs::exists(next.opts.reuseDirectory / "geometry.sidx")) next.opts.reuseDirectory.clear();
            next.opts.progress = next.atlasOpts.progress = {};
            next.fastReuse = true;
            cook(std::move(next), shared, log, log, true);
            shared.parts.Wait(Milestones::Everything); // A season must not outlive a usual world that failed.
            addSeason(out, work, season, log);
        }
        catch (const std::exception &e)
        {
            // The usual world stays in place for that season.
            log << "Warning: Missing " << season << " folder. Using the unseasoned world. " << e.what() << '\n';
            std::error_code ec;
            fs::remove_all(work, ec);
        }
        return std::move(log).str();
    };
    int code{};
    {
        std::vector<std::unique_ptr<Side<std::string>>> beside;
        beside.reserve(mo2.moreSeasons.size());
        try
        {
            if (roomy())
                for (const auto &season : mo2.moreSeasons)
                    beside.push_back(std::make_unique<Side<std::string>>([&, season] { return addTo(season); }));
            code = cook(settings, shared, std::cout, std::cerr, false);
            shared.parts.Done(Milestones::Everything);
        }
        catch (...)
        {
            shared.parts.Stop();
            throw;
        }
        for (size_t i = 0; i < mo2.moreSeasons.size(); ++i)
        {
            const auto &season = mo2.moreSeasons[i];
            std::cout << "Season: " << season << "\nBuilding: Checking the finished world against your profile" << std::endl;
            std::cout << (beside.empty() ? addTo(season) : beside[i]->Get()) << std::flush;
        }
    }
    timer.Total();
    // Every file is complete. Taking the scan, the textures and the devices apart would only cost another second.
    std::cout << std::flush;
    std::clog << std::flush;
    TerminateProcess(GetCurrentProcess(), UINT(code));
    return code;
}
catch (const std::exception &e)
{
    std::cout << std::flush;
    std::clog << std::flush;
    const char *what = e.what();
    const bool opaque = !what || !*what || std::string_view(what) == "Unknown exception";
    if (opaque)
        std::cerr << ((what && *what) ? what : "empty exception") << " (" << typeid(e).name() << ")\n";
    else
        std::cerr << what << '\n';
    return 2;
}
catch (...)
{
    std::cout << std::flush;
    std::clog << std::flush;
    std::cerr << "Unhandled non-standard exception\n";
    return 2;
}
namespace
{
// The folder keeps only the meshes and texture slices that the world does not already have.
void addSeason(const fs::path &world, const fs::path &work, const std::string &season, std::ostream &log)
{
    static const std::unordered_set<std::string> names{
        "world.swld", "world.sman", "world.ssrc", "world.smtl", "world.spar", "world.semi", "world.sani", "animation.sidx", "world.sfx",
        "geometry.sidx", "sources.sidx", "diffuse.sidx", "normal.sidx", "terrain.sthf", "mountains.sthf",
        "world.svt", "world.svm", "terrain-diffuse.satl", "terrain-normal.satl",
        "grass.sgrs", "grass.sidx", "grass.slod", "season.txt",
        "city-buildings.txt", "diffuse.satl", "normal.satl", "meshes"};
    std::vector<fs::path> extra;
    for (const auto &e : fs::directory_iterator(work))
        if (!names.contains(autocook::Utf8(e.path().filename()))) extra.push_back(e.path());
    size_t added = 0;
    for (const auto &e : fs::directory_iterator(work / "meshes"))
    {
        // Named by the hash of their source. Two recipes can still give the same model.
        const auto usual = world / "meshes" / e.path().filename();
        if (e.path().extension() != ".snan" ||
            (fs::exists(usual) && fs::file_size(usual) == e.file_size() &&
             std::ranges::equal(io::MappedFile(usual).bytes(), io::MappedFile(e.path()).bytes())))
            extra.push_back(e.path());
        else ++added;
    }
    for (const auto &file : extra) fs::remove_all(file);
    (void)LoadProfileSources(work / "world.ssrc");
    fs::rename(work, world / season);
    log << season << ": " << added << " new meshes\n";
}
int cook(Settings settings, Shared &shared, std::ostream &log, std::ostream &err, bool seasonal)
{
    auto &[swld, data, extra, out, grassDir, checkProfile, grassWorld, worldSpec, grassOpts, mo2, landSurface, staticLights,
           lightsOnly, opts, trackParents, questTree, landscapeTextures, mountainShadows, projectedSnow, fastReuse, cityBuildings,
           terrainShadows, stockObjects, nativeCity, groundNoise, onlyDarkNoise, showProgress, grassLod, atlasOpts,
           virtualTerrain, terrainOnly, geometryOnly] = settings;
    const bool profileMode = !mo2.directory.empty() || !mo2.profile.empty() || !mo2.gameData.empty();
    const bool integratedScan = profileMode && swld.empty();
    const std::string scope = seasonal ? mo2.season + " " : "";
    if (seasonal) shared.parts.Wait(Milestones::Placements);
    StageTimer timer(log, scope);
    const auto progress = [&](const char *step) {
        if (opts.package && !seasonal) log << "Building: " << step << std::endl;
    };
    auto &meshes = shared.meshes;
    SwldWorldData world;
    world::TerrainHeightfield terrain;
    world::LandSurface surface;
    world::GroundAlbedoSample groundSample;
    world::SeasonalGrass seasonalGrass;
    std::vector<std::string> terrainSources;
    world::VirtualFileSystem fallback;
    if (virtualTerrain && !extra.empty() && extra != data)
        MountStockData(fallback, extra, true);
    world::ParentCatalog parents;
    world::EmittanceCatalog emittance;
    world::QuestTreePlan quest;
    size_t ordinaryMeshes = 0;
    std::vector<world::CityBuilding> plans;
    LandscapeBindings landscape;
    LandscapeReport landscapeReport;
    world::VirtualFileSystem textures;
    if (!integratedScan) world = world::LoadSwldFile(swld);
    std::unique_ptr<PreviousGeometry> previousGeometry;
    const world::SeasonFiles *rules = &shared.profile.season;
    const std::string *rulesWarning = &shared.profile.seasonWarning;
    struct Scanned
    {
        uint32_t world;
        std::unique_ptr<world::WorldScan> scan;
    };
    std::unique_ptr<Side<Scanned>> scanning;
    const world::ScanOutputs outputs{cityBuildings ? &plans : nullptr, terrainShadows ? &terrain : nullptr, &parents,
                                     questTree ? &quest : nullptr, &emittance,
                                     (landSurface || virtualTerrain) ? &surface : nullptr,
                                     onlyDarkNoise ? &groundSample : nullptr, &seasonalGrass};
    if (profileMode)
    {
        progress("Reading enabled mods and archives");
        if (!seasonal)
        {
            const auto mountStart = std::chrono::steady_clock::now();
            if (!opts.reuseDirectory.empty())
            {
                // Reading these takes seconds, and nothing needs them before the plugins are read.
                std::vector<fs::path> more;
                for (const auto &folder : {fs::path{}, fs::path("win"), fs::path("spr"), fs::path("sum"), fs::path("aut")})
                    for (const auto *name : {"diffuse.satl", "normal.satl", "grass.sgrs"})
                        if (const auto file = opts.reuseDirectory / folder / name; fastReuse && fs::exists(file)) more.push_back(file);
                previousGeometry = std::make_unique<PreviousGeometry>(opts.reuseDirectory, std::clamp(opts.threads / 2, 1u, 6u),
                                                                      std::move(more), opts.linkReuse ? out : fs::path{});
                opts.previous = previousGeometry.get();
            }
            // Reading the plugins needs no archive, so it goes on beside opening those.
            shared.profile = world::MountMo2Profile(meshes, mo2, [&](const world::Mo2Profile &found) {
                timer.Mark("mod folders");
                shared.sources = BeginProfileSources(found); // Before anything reads the plugins.
                shared.swaps = found.swaps;
                world::WorldScanOptions wanted{outputs};
                // Geometry-only cooks need the same WRLD default heights as textured ones.
                wanted.landMaterials = virtualTerrain;
                wanted.landscapeTextures = landscapeTextures;
                wanted.collectTerrainStatics = mountainShadows;
                wanted.collectStaticLights = staticLights;
                wanted.seasons = found.season.Active() || !found.moreSeasons.empty();
                wanted.lenient = mo2.lenient;
                wanted.swapFiles = shared.swaps;
                scanning = std::make_unique<Side<Scanned>>(
                    [wanted, integratedScan, lenient = mo2.lenient, plugins = found.plugins, omitted = found.omittedRecords,
                     target = shared.targetWorld, spec = worldSpec, city = cityBuildings] mutable {
                        Scanned result{target, {}};
                        if (const auto parsed = tryParseHexOrDecWorld(spec)) result.world = *parsed;
                        else if (!spec.empty()) {
                            std::vector<std::string> warnings;
                            result.world = world::FindWorldspaceId(plugins, spec, omitted, lenient ? &warnings : nullptr);
                            for (const auto& warning : warnings) std::cerr << "[Warning] Skipped " << warning << '\n';
                        }
                        if (result.world != 0x3cu) wanted.cityBuildings = nullptr;
                        if (integratedScan)
                            result.scan = std::make_unique<world::WorldScan>(plugins, result.world, omitted, wanted);
                        return result;
                    });
            });
            for (const auto &line : shared.profile.skipped) log << "Warning: " << line << '\n';
            AddProfileArchives(shared.sources, shared.profile);
            log << "Profile and archive index: " << std::chrono::duration<double>(
                std::chrono::steady_clock::now() - mountStart).count() << " s\n";
            timer.Mark("archives");
        }
        else
        {
            const auto &own = *std::ranges::find(shared.profile.moreSeasons, mo2.season, [](const auto &s) { return s.files.season; });
            rules = &own.files;
            rulesWarning = &own.warning;
            // While planning the season and waiting for the usual world's
            // models, one worker can verify and link its private geometry.
            if (opts.linkReuse && !opts.reuseDirectory.empty())
            {
                previousGeometry = std::make_unique<PreviousGeometry>(
                    opts.reuseDirectory, 1u, std::vector<fs::path>{}, out);
                opts.previous = previousGeometry.get();
            }
        }
        const auto &profile = shared.profile;
        // The generated plugins can supply an independent exterior tree even
        // when their ordinary object and tree LOD have been suppressed.
        if (questTree && std::ranges::any_of(profile.omittedRecords, [](const auto& name) {
                return name == "dyndolod.esm" || name == "dyndolod.esp";
            }))
            throw std::invalid_argument("--quest-tree conflicts with active DynDOLOD plugins");
        auto &targetWorld = shared.targetWorld;
        if (scanning)
        {
            progress("Finding objects placed by your plugins");
            auto scanned = scanning->Get();
            targetWorld = scanned.world;
            shared.scan = std::move(scanned.scan);
            timer.Mark("plugins");
        }
        const bool isTamriel = targetWorld == 0x3cu;
        if (!isTamriel && (stockObjects || nativeCity || questTree))
            throw std::invalid_argument("--stock-object-lod, --native-city-lod, and --quest-tree are only supported for Tamriel (0x0000003C)");
        if (!isTamriel && cityBuildings)
        {
            log << "Note: --city-buildings applies to Tamriel only; skipping for world "
                      << std::format("0x{:08X}\n", targetWorld);
            cityBuildings = false;
        }
        if (stockObjects)
        {
            if (!profile.omittedRecords.empty())
                throw std::runtime_error("Cannot stage stock object tiles with generated LOD plugins enabled");
            fs::create_directories(out);
            auto count = world::StageStockObjectLod(mo2.stockData / "Skyrim - Meshes1.bsa", out / "stock-objects");
            log << "Staged " << count << " local stock Tamriel object tiles for verification\n";
        }
        if (integratedScan)
        {
            auto wantedParts = outputs;
            if (!cityBuildings) wantedParts.cityBuildings = nullptr;
            if (seasonal) wantedParts.groundSample = nullptr;
            if (!seasonal) shared.parts.Done(Milestones::Placements);
            // The last one alone may use the scan up. Several can work on it at the same time.
            world = shared.scan->Finish(wantedParts, rules, shared.scanned + 1 == shared.scans);
            if (seasonalGrass.Active() && rules->season == grassOpts.season) grassOpts.ground = &seasonalGrass;
            if (++shared.scanned == shared.scans) shared.scan.reset();
            timer.Mark("placements");
            if (virtualTerrain)
            {
                const auto start = std::chrono::steady_clock::now();
                fs::create_directories(out);
                const auto path = out / "world.svt";
                io::PendingFile file(path);
                const auto dag = world::BuildVirtualTerrain(surface, world.worldspaceFormId, world.loadOrderHash);
                world::SaveVirtualTerrain(file.temporary, dag, opts.threads);
                if (world::LoadVirtualTerrain(file.temporary, dag.world, dag.order) != dag)
                    throw std::runtime_error("Virtual terrain round-trip mismatch");
                file.publish();
                log << std::format("world.svt: world={:08X} order={:016X} cells={} nodes={} leafTris={} bytes={} buildVerifyMs={:.3f}\n",
                                   dag.world, dag.order, dag.pages.size(), dag.clusters.size(), dag.pages.size() * 2048,
                                   fs::file_size(path), std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - start).count());
                if (dag.pages.size() > surface.tiles.size())
                    log << std::format("world.svt domain: authored={} defaultCells={}\n",
                                       surface.tiles.size(), dag.pages.size() - surface.tiles.size());
                timer.Mark("virtual terrain");
                if (!geometryOnly) {
                    TerrainMaterialStats stats;
                    auto paint = BakeTerrainMaterials(meshes, &fallback, surface, dag,
                        std::min(128u, atlasOpts.sliceSize), opts.threads, terrainSources, stats);
                    SaveTerrainMaterials(out, dag, paint);
                    const auto check = LoadTerrainMaterials(out, dag);
                    if (paint.pages != check.pages || paint.nativeEdges != check.nativeEdges)
                        throw std::runtime_error("Virtual terrain material round-trip mismatch");
                    log << std::format("world.svm: bases={} painted={} normals={} snow={} waterCells={} fallback={} "
                                       "diffuseSlices={} normalSlices={} noise={} mean={:.4f} nativeEdges={} bytes={} totalTerrainMs={:.3f}\n",
                                       stats.bases, stats.painted, stats.normals, stats.snow, stats.water, stats.missing,
                                       paint.diffuse.paths.size() - 1, paint.normal.paths.size() - 1, paint.noise, paint.noiseMean, paint.nativeEdges.size(),
                                       fs::file_size(out / "world.svm") + fs::file_size(out / "terrain-diffuse.satl") +
                                       fs::file_size(out / "terrain-normal.satl"),
                                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                    timer.Mark("terrain materials");
                }
                if (terrainOnly) {
                    world::SaveTerrain(out / "terrain.sthf", terrain, dag.world, dag.order);
                    if (world::LoadTerrain(out / "terrain.sthf", dag.world, dag.order) != terrain)
                        throw std::runtime_error("Terrain cache verification failed");
                    return 0;
                }
                if (!landSurface) surface = {};
            }
            if (!profile.swapWarning.empty()) log << "Warning: " << profile.swapWarning << '\n';
            if (world.stats.swapRules)
                log << "Base Object Swapper: " << world.stats.swapped << " objects swapped by "
                          << world.stats.swapRules << " rules, " << world.stats.swapUnresolved << " unresolved\n";
            if (!rulesWarning->empty()) log << "Warning: " << *rulesWarning << '\n';
            if (rules->Active())
                log << "Season " << rules->season << ": " << world.stats.seasonSwapped << " objects swapped, "
                          << world.stats.seasonHidden << " hidden and " << world.stats.seasonLand << " ground layers changed, "
                          << world.stats.seasonSnow << " models given snow by "
                          << world.stats.seasonRules << " rules, " << world.stats.seasonUnresolved << " unresolved\n";
            if (staticLights) {
                fs::create_directories(out);
                SaveStaticLights(out / "world.slit", world.worldspaceFormId, world.loadOrderHash, world.staticLights);
                if (LoadStaticLights(out / "world.slit", world.worldspaceFormId, world.loadOrderHash) != world.staticLights)
                    throw std::runtime_error("world.slit round-trip mismatch");
                log << "world.slit: " << world.staticLights.size() << " eligible exterior point lights\n";
                if (lightsOnly) return 0;
            }
            if (terrainShadows && terrain.samples.empty())
            {
                if (isTamriel)
                    throw std::runtime_error("--terrain-shadows requires usable Tamriel LAND heights within supported bounds");
                log << "Warning: world " << std::format("0x{:08X}", targetWorld)
                          << " has no usable LAND heightfield; skipping terrain.sthf\n";
                terrainShadows = false;
                mountainShadows = false;
            }
            if (cityBuildings) PrepareCityBuildings(world, plans, meshes);
            if (landscapeTextures) {
                landscape = PrepareLandscapeTextures(world, meshes, &landscapeReport);
                for (const auto &[reason, bases] : landscapeReport.rejected)
                    log << "Landscape textures left original: " << bases << " bases, " << reason << "\n";
            }
            ordinaryMeshes = world.meshes.size();
            if (questTree) PrepareQuestTrees(world, quest, meshes);
            const std::string label = !world.worldspaceEditorId.empty()
                                          ? world.worldspaceEditorId
                                          : std::format("0x{:08X}", targetWorld);
            log << "Scanned " << world.instances.size() << " " << label << " placements and "
                      << plans.size() << " city candidates, " << world.stats.editorMarkers << " editor markers omitted in "
                      << world.stats.parseMs / 1000. << " s\n";
            if (!world.stats.unresolvedParents.empty()) {
                log << "[ParentCoverage] Warning: unresolved enable-parent links in " << label << ". ";
                if (parents.parents.empty())
                    log << "No world.spar controls available. Linked placements require a catalog for live replacement.\n";
                else
                    log << "Affected placements will be omitted from distant LOD. "
                           "The rest of the worldspace builds and renders normally.\n";
                for (const auto& p : world.stats.unresolvedParents)
                    log << std::format("[ParentCoverage] parent={:08X} owner=\"{}\" winner=\"{}\" refs={} "
                                       "first REFR={:08X} flags={:02X} reason={}\n",
                                       p.parentFormId, p.ownerPlugin.empty() ? "<unknown>" : p.ownerPlugin,
                                       p.winningPlugin.empty() ? "<unknown>" : p.winningPlugin, p.count,
                                       p.firstChildFormId, p.flags, p.reason);
            }
        }
    }
    else {
        MountStockData(meshes, data, false);
        MountStockData(textures, data, true);
    }
    if (!virtualTerrain && !extra.empty() && extra != data)
        MountStockData(fallback, extra, true);
    WorldCookManifest manifest;
    const bool incremental = seasonal || !opts.forceRebuild && (!opts.reuseDirectory.empty() || fs::exists(out / "tamriel.sman"));
    timer.Mark("landscape and city plans");
    fs::create_directories(out);
    if (grassWorld.empty())
    {
        if (!world.worldspaceEditorId.empty()) grassWorld = world.worldspaceEditorId;
        else if (world.worldspaceFormId == 0x3cu) grassWorld = "Tamriel";
    }
    if (!grassDir.empty() && grassWorld.empty())
        throw std::invalid_argument("Supply --grass-worldspace for a non-Tamriel SWLD");
    // These need only the placements, so they run beside the models.
    struct Grass
    {
        SgrsGrassCache cache;
        GrassCookStats stats;
        std::string log;
    };
    const auto previousGrass = seasonal && !shared.previous.empty() ? shared.previous / mo2.season : shared.previous;
    // On a smaller machine keep the old memory bound and read the instances after the atlases finish.
    const bool keepGrass = grassLod && roomy();
    const auto makeGrass = [&] {
        Grass result;
        auto &[grass, grassStats, text] = result;
        if (grassWorld.empty() || (!profileMode && grassDir.empty())) return result;
        std::ostringstream side;
        StageTimer sideTimer(side, scope);
        auto start = std::chrono::steady_clock::now();
        bool reused = false;
        if (seasonal && SameGrassCells(grassDir, grassWorld, meshes, grassOpts, shared.baseGrassSeason))
        {
            // Other seasons keep cooking in parallel. A matching one needs the final UV flags.
            shared.parts.Wait(Milestones::GrassReady);
            if (LinkBaseGrass(shared.base, out, grass, keepGrass))
            {
                grassStats = shared.baseGrassStats;
                reused = true;
                side << "grass.sgrs: shared with the base world (same .cgid files)\n";
            }
        }
        if (!reused && opts.package && !previousGrass.empty() && grassDir.empty())
        {
            reused = ReuseGrassCache(previousGrass, out, grassWorld, meshes, grassOpts, opts.linkReuse, grass, grassStats, keepGrass);
            if (reused) side << "grass.sgrs: unchanged\n";
        }
        if (!reused) BuildDistantGrassCache(grassDir, grassWorld, meshes, grassOpts, grass, grassStats);
        for (const auto &problem : grassStats.skippedCells) side << "Skipped malformed grass cell: " << problem << '\n';
        if (!grassDir.empty() && grass.cells.empty()) throw std::runtime_error("No matching grass cells");
        if (!grass.cells.empty())
        {
            if (!reused)
            {
                io::PendingFile file(out / "grass.sgrs");
                std::string error;
                if (!SaveSgrsFile(file.temporary, grass, &error)) throw std::runtime_error(error);
                file.publish();
                if (opts.package && grassDir.empty())
                    SaveGrassIndex(out, grassWorld, meshes, grassOpts, grass, grassStats, shared.sources.started);
            }
            size_t instances = 0;
            for (const auto &cell : grass.cells) instances += cell.instanceCount;
            for (const auto &[season, count] : grassStats.seasons)
                if (!season.empty()) side << "Grass season " << season << ": " << count << " cells\n";
            side << "grass.sgrs: " << grass.cells.size() << " cells, " << grassStats.cookedNifs << "/"
                << grassStats.referencedNifs << " NIFs, " << grass.meshes.size() << " material meshes, "
                << grassStats.cappedNifs << " NIFs over mesh cap, " << grassStats.rawInstances << " raw, "
                << grassStats.retainedTufts << " thinned tufts, " << instances << " instances, "
                << fs::file_size(out / "grass.sgrs") / 1e6 << " MB, "
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
            for (const auto &errorMsg : grassStats.skippedMeshes) side << errorMsg << '\n';
        }
        if (!keepGrass) std::vector<SgrsGrassInstance>().swap(grass.instances);
        sideTimer.Mark("grass");
        text = std::move(side).str();
        return result;
    };
    struct Extras
    {
        std::vector<std::string> sources;
        std::string log;
        world::FxCatalog fx;
        WorldFxExtractStats fxStats;
    };
    const auto makeExtras = [&] {
        Extras result;
        auto &sourcePaths = result.sources;
        std::ostringstream side;
        StageTimer sideTimer(side, scope);
        try
        {
            result.fx = ExtractWorldFxAssets(world, meshes, opts.threads, profileMode ? &sourcePaths : nullptr,
                                             &fallback, &result.fxStats);
        }
        catch (const std::exception &e) { throw std::runtime_error(describeException("effects", e)); }
        catch (...) { throw std::runtime_error("[effects] non-standard exception"); }
        sideTimer.Mark("effects");
        if (groundNoise)
        try
        {
            // One texture for every world. The winning copy, whichever mod it comes from.
            const std::string path = "textures\\terrain\\noise.dds";
            AtlasOptions options;
            options.sliceSize = 1024;
            options.maxSlices = 2;
            const auto source = BakeDistantTextureAtlas(meshes, std::span(&path, 1), options, &fallback);
            const size_t stride = source.paths.empty() ? 0 : source.pixels.size() / source.paths.size();
            constexpr size_t noiseMip0Bytes = size_t(1024) * 1024 * 4;
            if (const auto slice = source.FindSlice(path);
                slice && stride >= noiseMip0Bytes && slice * stride + noiseMip0Bytes <= source.pixels.size())
            {
                const auto texels = std::span(source.pixels).subspan(slice * stride, noiseMip0Bytes);
                const auto brightness = GroundNoiseBrightness(texels, 1024);
                side << std::format("Distant ground noise leaves {:.0f}% of the brightness\n", brightness * 100);
                // One tile from elsewhere is enough. Tools leave out the edges, where only the game has any.
                bool own = false;
                for (int i = 0; onlyDarkNoise && i < 64 * 64; ++i)
                {
                    const auto tile = std::format("textures\\terrain\\{0}\\{0}.4.{1}.{2}.dds", world.worldspaceEditorId,
                                                  (i / 64 - 32) * 4, (i % 64 - 32) * 4);
                    const auto origin = meshes.Origin(tile);
                    if (origin.empty()) continue;
                    own = PaintedByGame(origin);
                    if (own) continue;
                    sourcePaths.push_back(tile);
                    break;
                }
                // Notice when a tool adds its ground later.
                if (own) sourcePaths.push_back(std::format("textures\\terrain\\{0}\\{0}.4.0.0.dds", world.worldspaceEditorId));
                std::optional<float> tileRatio;
                size_t measuredBlocks = 0;
                if (onlyDarkNoise && !own && brightness < kGroundNoiseDark && !groundSample.blocks.empty())
                {
                    struct Candidate {
                        const world::GroundAlbedoSample::Block* block;
                        std::string tilePath;
                    };
                    std::vector<Candidate> candidates;
                    std::vector<std::string> samplePaths;
                    std::unordered_set<std::string> seenPaths;
                    auto addPath = [&](const std::string& p) {
                        if (seenPaths.insert(p).second) samplePaths.push_back(p);
                    };
                    for (const auto& block : groundSample.blocks)
                    {
                        if (candidates.size() >= 16) break;
                        const auto tile = std::format("textures\\terrain\\{0}\\{0}.4.{1}.{2}.dds",
                                                      world.worldspaceEditorId, block.bx, block.by);
                        const auto origin = meshes.Origin(tile);
                        if (origin.empty() || PaintedByGame(origin)) continue;
                        candidates.push_back({&block, tile});
                        addPath(tile);
                        for (const auto& layer : block.layers)
                            if (layer.diffuseIndex < groundSample.diffusePaths.size())
                                addPath(groundSample.diffusePaths[layer.diffuseIndex]);
                    }
                    if (!candidates.empty())
                    {
                        AtlasOptions sampleOpts;
                        sampleOpts.sliceSize = 64;
                        sampleOpts.maxSlices = 256;
                        sampleOpts.threads = opts.threads;
                        const auto sampleAtlas = BakeDistantTextureAtlas(meshes, samplePaths, sampleOpts, &fallback);
                        const size_t sampleStride =
                            sampleAtlas.paths.empty() ? 0 : sampleAtlas.pixels.size() / sampleAtlas.paths.size();
                        auto sliceAvgRgb = [&](const std::string& p, std::array<float, 3>& rgb) -> bool {
                            const auto s = sampleAtlas.FindSlice(p);
                            if (!s || sampleStride < 64u * 64u * 4u ||
                                s * sampleStride + 64u * 64u * 4u > sampleAtlas.pixels.size())
                                return false;
                            const auto px = std::span(sampleAtlas.pixels).subspan(s * sampleStride, 64u * 64u * 4u);
                            double sr = 0, sg = 0, sb = 0;
                            for (size_t i = 0; i < 64u * 64u; ++i)
                            {
                                sr += px[i * 4];
                                sg += px[i * 4 + 1];
                                sb += px[i * 4 + 2];
                            }
                            const double inv = 1.0 / (255.0 * 64.0 * 64.0);
                            rgb = {float(sr * inv), float(sg * inv), float(sb * inv)};
                            return true;
                        };
                        auto luma = [](const std::array<float, 3>& c) {
                            return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
                        };
                        std::vector<GroundBlockLuminance> blockLumas;
                        blockLumas.reserve(candidates.size());
                        std::unordered_set<std::string> trackedDiffuse;
                        size_t trackedTiles = 0;
                        for (const auto& cand : candidates)
                        {
                            std::array<float, 3> tileRgb{};
                            if (!sliceAvgRgb(cand.tilePath, tileRgb)) continue;
                            std::array<float, 3> nearSum{};
                            float resolvedWeight = 0.f;
                            const float totalWeight = float(cand.block->cells);
                            if (cand.block->layers.empty() || totalWeight <= 0.f) continue;
                            std::vector<const std::string*> blockDiffuses;
                            for (const auto& layer : cand.block->layers)
                            {
                                std::array<float, 3> diffRgb{};
                                if (layer.diffuseIndex >= groundSample.diffusePaths.size() ||
                                    !sliceAvgRgb(groundSample.diffusePaths[layer.diffuseIndex], diffRgb))
                                    continue;
                                resolvedWeight += layer.weight;
                                nearSum[0] += layer.r * diffRgb[0];
                                nearSum[1] += layer.g * diffRgb[1];
                                nearSum[2] += layer.b * diffRgb[2];
                                blockDiffuses.push_back(&groundSample.diffusePaths[layer.diffuseIndex]);
                            }
                            if (resolvedWeight < 0.95f * totalWeight) continue;
                            const float invWeight = 1.f / resolvedWeight;
                            const std::array<float, 3> nearRgb{nearSum[0] * invWeight, nearSum[1] * invWeight,
                                                               nearSum[2] * invWeight};
                            blockLumas.push_back({luma(tileRgb), luma(nearRgb)});
                            if (trackedTiles < 8)
                            {
                                sourcePaths.push_back(cand.tilePath);
                                ++trackedTiles;
                            }
                            for (const auto* dp : blockDiffuses)
                                if (trackedDiffuse.insert(*dp).second) sourcePaths.push_back(*dp);
                        }
                        tileRatio = MedianGroundTileRatio(blockLumas, &measuredBlocks);
                        if (tileRatio)
                            side << std::format("Distant ground tiles are {:.2f}x near landscape ({} blocks)\n",
                                                *tileRatio, measuredBlocks);
                    }
                }
                if (onlyDarkNoise && !own && brightness < kGroundNoiseDark && !tileRatio)
                    side << "Could not measure distant-to-near ground brightness; falling back to dark-noise rule\n";
                const auto decision = DecideGroundNoise(onlyDarkNoise, own, brightness, tileRatio);
                if (decision == GroundNoiseDecision::KeepGameGround)
                    side << "Distant ground is the game's own and stays as it is\n";
                else if (decision == GroundNoiseDecision::KeepTunedGround)
                    side << "Distant ground tiles already match this ground noise and stay as they are\n";
                else if (decision == GroundNoiseDecision::Normalize)
                {
                    const auto dds = NormalizeGroundNoise(texels, 1024);
                    io::Writer file(out / "noise.dds");
                    file.bytes(dds.data(), dds.size());
                    file.finish();
                    side << "Distant ground noise evened out\n";
                }
            }
            else side << "Missing " << path << ". Distant ground keeps its own brightness\n";
            // A private cache depends on the winning copy. The kit replaces that copy with its own output.
            if (onlyDarkNoise) sourcePaths.push_back(path);
        }
        catch (const std::exception &e) { throw std::runtime_error(describeException("ground noise", e)); }
        catch (...) { throw std::runtime_error("[ground noise] non-standard exception"); }
        if (groundNoise) sideTimer.Mark("ground noise");
        result.log = std::move(side).str();
        return result;
    };
    Side<Grass> grassBeside(makeGrass);
    Side<Extras> extrasBeside(makeExtras);
    progress("Preparing distant models");
    if (seasonal)
    {
        shared.parts.Wait(Milestones::Models);
        timer.Mark("waiting for models");
    }
    if (!seasonal && integratedScan && opts.package && opts.reuseDirectory.empty() && roomy())
    {
        shared.ahead = std::make_unique<ReadAhead>(meshes, UnusedLevels(atlasOpts.sliceSize), 4);
        std::vector<std::string> models;
        for (const bool tree : {true, false}) // The order of the cook.
            for (const auto &mesh : world.meshes)
                if ((mesh.type == world::FormType::Tree) == tree) models.push_back(mesh.path);
        shared.ahead->Add(models, false);
    }
    if (shared.ahead)
        opts.cooked = [&ahead = *shared.ahead](const CookedMesh &mesh) {
            ahead.Add(mesh.diffusePaths, true);
            ahead.Add(mesh.normalPaths, true);
        };
    auto first = CookWorld(world, meshes, out, opts, manifest);
    opts.cooked = {};
    if (!seasonal) shared.parts.Done(Milestones::Models);
    log << std::fixed << std::setprecision(3) << (incremental ? "Incremental" : "Cold") << " cook "
              << first.wallTimeMs << " ms (" << first.wallTimeMs / 1000 << " s), " << first.totalMeshes << " meshes, "
              << first.cooked << " cooked, " << first.cacheHits << " cached, " << first.skippedNonRenderable
              << " skipped, " << first.strippedAlphaBlended << " pure alpha-blended submeshes stripped, " << first.failed << " failed\n"
              << first.totalClusters << " clusters, " << first.totalDiskBytes / 1e6 << " MB of SNAN\n";
    for (size_t i = 0; i < manifest.meshes.size(); ++i)
        if (manifest.meshes[i].status == CookStatus::Failed)
            err << world.meshes[i].path << " - " << manifest.meshes[i].error << '\n';
    if (first.failed)
    {
        const auto lost = std::ranges::count_if(world.instances, [&](const auto &r) {
            return r.meshIndex < manifest.meshes.size() && manifest.meshes[r.meshIndex].status == CookStatus::Failed;
        });
        log << "Missing models: " << first.failed << ", placements: " << lost << '\n';
    }
    timer.Mark("models");
    // Keep the benchmark replay out of the user-facing profile build.
    WorldCookStats warm;
    if (!profileMode)
    {
        opts.forceRebuild = false;
        warm = CookWorld(world, meshes, out, opts, manifest);
        log << "Warm cook " << warm.wallTimeMs << " ms, " << warm.cacheHits << " cache hits\n";
    }
    publishAlias(out / "tamriel.sman", out / "world.sman");
    if (const auto animations = ExtractWorldAnimations(world, meshes, manifest, opts.threads, opts.reuseDirectory,
                                                       opts.package ? out : fs::path{});
        !animations.parts.empty())
    {
        io::PendingFile aniFile(out / "world.sani");
        world::SaveAnimationCatalog(aniFile.temporary, animations);
        aniFile.publish();
        if (world::LoadAnimationCatalog(out / "world.sani", world.loadOrderHash, world.worldspaceFormId) != animations)
            throw std::runtime_error("world.sani round-trip mismatch");
        log << "world.sani: " << animations.parts.size() << " rigid-spin mesh parts\n";
    }
    timer.Mark("animations");
    progress("Preparing grass");
    auto [grass, grassStats, grassLog] = [&] {
        try { return grassBeside.Get(); }
        catch (const std::exception &e) { throw std::runtime_error(describeException("grass", e)); }
        catch (...) { throw std::runtime_error("[grass] non-standard exception"); }
    }();
    const bool wantCards = grassLod && !grass.cells.empty();
    log << grassLog;
    if (rules->season == "win")
    {
        auto notice = *rulesWarning;
        if (const auto grassWarning = WinterGrassNotice(grassStats); !grassWarning.empty())
        {
            log << "Warning: " << grassWarning << '\n';
            if (!notice.empty()) notice += '\n';
            notice += grassWarning;
        }
        io::Writer file(out / "season.txt");
        file.bytes(notice.data(), notice.size());
        file.finish();
    }
    timer.Mark("waiting for grass");
    const auto opaqueLandscapeUses = OpaqueLandscapeUses(landscape, world, manifest, landscapeReport.cutouts);
    std::vector<std::string> grassCandidates, grassOnly, foliageUses;
    std::vector<std::pair<std::string, float>> diffuseTests;
    for (const auto &mesh : manifest.meshes)
    {
        diffuseTests.append_range(mesh.diffuseTests);
        foliageUses.append_range(mesh.foliageUses);
    }
    if (!world.snow.empty()) diffuseTests.emplace_back(snan::world::projectedNoisePath, 0.f);
    if (!grass.cells.empty())
    {
        grassCandidates = FullHeightGrassTextures(grass, manifest.diffusePaths);
        grassOnly = GrassOnlyTextures(grass, manifest.diffusePaths);
        if (MarkUncroppedComplexGrass(grass, manifest.diffusePaths) > 0)
        {
            if (grass.instances.empty())
            {
                std::string error;
                if (!LoadSgrsFile(out / "grass.sgrs", grass, &error, true))
                    throw std::runtime_error(error);
                MarkUncroppedComplexGrass(grass, manifest.diffusePaths);
            }
            io::PendingFile file(out / "grass.sgrs");
            std::string error;
            if (!SaveSgrsFile(file.temporary, grass, &error)) throw std::runtime_error(error);
            file.publish();
            if (opts.package && grassDir.empty())
                SaveGrassIndex(out, grassWorld, meshes, grassOpts, grass, grassStats, shared.sources.started);
            const auto sharedCount = std::ranges::count_if(grass.meshes, [](const auto &m) {
                return (m.flags & kSgrsMeshUncroppedComplex) != 0u;
            });
            log << "grass.sgrs: " << sharedCount << " shared complex grass mesh(es) flagged for uncropped atlas UV\n";
        }
        // SGRS shaders always test this value, independently of stacked-DDS cropping.
        for (const auto &m : grass.meshes) diffuseTests.emplace_back(m.diffusePath, m.alphaThreshold);
        if (!keepGrass) grass = {};
    }
    if (!seasonal && !mo2.moreSeasons.empty())
    {
        shared.baseGrassStats = grassStats;
        shared.parts.Done(Milestones::GrassReady);
    }
    // Prioritize textures by total worldspace placement count weighted by mesh cluster complexity so both
    // heavily instanced rocks/trees/buildings AND large unique hero landmarks (e.g. Dragonsreach) receive
    // atlas slices ahead of tiny single-placement clutter when unique textures exceed the configured slice budget.
    std::vector<uint64_t> meshPlacementCounts(world.meshes.size(), 0);
    for (const auto &inst : world.instances)
        if (inst.meshIndex < meshPlacementCounts.size())
            ++meshPlacementCounts[inst.meshIndex];

    auto prioritizePaths = [&](bool diffuse) {
        std::unordered_map<std::string, uint64_t> weights;
        const auto &base = diffuse ? manifest.diffusePaths : manifest.normalPaths;
        // Only new textures move to the end. No ordinary atlas slot is displaced.
        std::unordered_set<std::string> questOnly;
        if (questTree) {
            for (size_t i = ordinaryMeshes; i < manifest.meshes.size(); ++i) {
                const auto &m = manifest.meshes[i];
                const auto &list = diffuse ? m.diffusePaths : m.normalPaths;
                questOnly.insert(list.begin(), list.end());
            }
        }
        weights.reserve(base.size());
        for (const auto &p : base)
            weights.emplace(p, 0);
        for (size_t mi = 0; mi < manifest.meshes.size(); ++mi)
        {
            if (questTree) {
                if (mi >= ordinaryMeshes) break;
                const auto &m = manifest.meshes[mi];
                for (const auto &p : diffuse ? m.diffusePaths : m.normalPaths) questOnly.erase(p);
            }
            // Optional MODS variants must not displace existing world materials.
            if (world.alternateMeshes.contains(uint32_t(mi))) continue;
            const uint64_t placements = (mi < meshPlacementCounts.size()) ? std::max<uint64_t>(1, meshPlacementCounts[mi]) : 1;
            const uint64_t complexity = std::max<uint64_t>(1, manifest.meshes[mi].clusterCount);
            const uint64_t w = placements * complexity;
            const auto &list = diffuse ? manifest.meshes[mi].diffusePaths : manifest.meshes[mi].normalPaths;
            for (const auto &p : list)
                weights[p] += w;
        }
        std::vector<std::string> ordered = base;
        std::ranges::sort(ordered, [&](const std::string &a, const std::string &b) {
            if (questTree && questOnly.contains(a) != questOnly.contains(b)) return questOnly.contains(b);
            const uint64_t wa = weights[a], wb = weights[b];
            return wa != wb ? wa > wb : a < b;
        });
        return ordered;
    };

    auto sourcePaths = std::move(grassStats.sources);
    sourcePaths.append_range(terrainSources);
    auto extras = [&] {
        try { return extrasBeside.Get(); }
        catch (const std::exception &e) { throw std::runtime_error(describeException("extras", e)); }
        catch (...) { throw std::runtime_error("[extras] non-standard exception"); }
    }();
    log << extras.log;
    sourcePaths.append_range(extras.sources);
    // The seasons take most of their slices from the usual world, so theirs hold only the rest.
    const bool direct = opts.package;
    struct Atlas
    {
        SnanTextureAtlas atlas;
        AtlasReuse reuse;
        AtlasDependencies dependencies;
        std::vector<std::string> ordered;
        double ms{};
        std::string log;
    };
    const auto fileName = [](bool diffuse) { return diffuse ? "tamriel_diffuse.satl" : "tamriel_normal.satl"; };
    const auto aliasName = [](bool diffuse) { return diffuse ? "diffuse.satl" : "normal.satl"; };
    const auto makeAtlas = [&](AtlasKind kind) {
        Atlas result;
        auto &[atlas, reuse, dependencies, ordered, ms, text] = result;
        auto options = atlasOpts;
        options.kind = kind;
        const bool diffuse = kind == AtlasKind::Diffuse;
        if (!diffuse) options.progress = {}; // One of the two speaks for both.
        options.nativeCityStage = nativeCity && diffuse ? out / "native-city" : fs::path{};
        ordered = prioritizePaths(diffuse);
        if (diffuse)
        {
            options.grassCandidates = grassCandidates;
            options.grassOnly = grassOnly;
            options.diffuseTests = diffuseTests;
            options.foliageUses = foliageUses;
            options.opaqueLandscapeUses = opaqueLandscapeUses;
            options.cityBuildings = cityBuildings;
            if (!world.snow.empty()) ordered.insert(ordered.begin(), snan::world::projectedNoisePath);
            std::erase_if(ordered, [&](const std::string &p) { return std::ranges::binary_search(grassStats.diffusePaths, p); });
            ordered.insert(ordered.begin(), grassStats.diffusePaths.begin(), grassStats.diffusePaths.end());
        }
        AppendLandscapePaths(ordered, landscape, diffuse);
        if (seasonal) shared.parts.Wait(diffuse ? Milestones::Colors : Milestones::Normals);
        std::ostringstream side;
        StageTimer sideTimer(side, scope);
        auto start = std::chrono::steady_clock::now();
        reuse.fastSources = fastReuse;
        auto indexName = diffuse ? "diffuse.sidx" : "normal.sidx";
        const auto name = fileName(diffuse), alias = aliasName(diffuse);
        if (direct) reuse.output = out / (seasonal ? alias : name);
        reuse.link = opts.linkReuse;
        if (seasonal)
        {
            reuse.season = true;
            reuse.previousSeason = opts.reuseDirectory;
            reuse.previousIndex = shared.base / indexName;
            reuse.previousAtlas = shared.base / alias;
        }
        else if (!opts.reuseDirectory.empty())
        {
            reuse.previousIndex = opts.reuseDirectory / indexName;
            reuse.previousAtlas = opts.reuseDirectory / (diffuse ? "diffuse.satl" : "normal.satl");
        }
        reuse.outputIndex = out / indexName;
        atlas = BakeDistantTextureAtlas(profileMode ? meshes : textures, ordered, options, &fallback,
                                            profileMode ? &reuse : nullptr, profileMode ? &dependencies : nullptr);
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (diffuse && opts.package && atlas.paths.size() < 2)
            throw std::runtime_error("[Error] diffuse.satl has only the white fallback. Check the texture archives and loose files before rebuilding.");
        if (!direct) atlas.Save(out / name);
        if (!seasonal) publishAlias(out / name, out / alias);
        if (!seasonal) shared.parts.Done(diffuse ? Milestones::Colors : Milestones::Normals);
        sideTimer.Mark(diffuse ? "colors" : "normals");
        text = std::move(side).str();
        return result;
    };
    Side<Atlas> normalsBeside([&] { return makeAtlas(AtlasKind::Normal); });
    AtlasDependencies dependencies;
    SnanTextureAtlas materialDiffuse;
    const auto makeCards = [&] {
        std::ostringstream side;
        StageTimer sideTimer(side, scope);
        std::string error;
        if (!keepGrass && !LoadSgrsFile(out / "grass.sgrs", grass, &error))
            throw std::runtime_error(error);
        const auto colors = SnanTextureAtlas::Load(out / "diffuse.satl");
        const auto target = out / "grass.slod";
        if (!previousGrass.empty() && ReuseGrassLod(previousGrass / "grass.slod", target, grass, colors, opts.linkReuse))
            side << "grass.slod: unchanged\n";
        else
        {
            const auto lod = BakeGrassLod(grass, colors);
            SaveGrassLod(target, grass, colors, lod);
            side << "grass.slod: " << lod.entries.size() << " meshes baked\n";
        }
        grass = {};
        sideTimer.Mark("grass cards");
        return std::move(side).str();
    };
    std::optional<Side<std::string>> cards;
    for (auto kind : {AtlasKind::Diffuse, AtlasKind::Normal})
    {
        const bool diffuse = kind == AtlasKind::Diffuse;
        progress(diffuse ? "Preparing colors and foliage" : "Preparing surface textures");
        const auto made = [&] {
            const char *stage = diffuse ? "colors" : "normals";
            try { return diffuse ? makeAtlas(kind) : normalsBeside.Get(); }
            catch (const std::exception &e) { throw std::runtime_error(describeException(stage, e)); }
            catch (...) { throw std::runtime_error(std::format("[{}] non-standard exception", stage)); }
        }();
        const auto &[atlas, reuse, inputs, ordered, ms, text] = made;
        log << text;
        dependencies.inputs.append_range(inputs.inputs);
        dependencies.staged.append_range(inputs.staged);
        // Include grass-only, projected snow and landscape textures, including
        // absent loose overrides. The geometry manifest alone omits these.
        if (profileMode) sourcePaths.append_range(ordered);
        if (diffuse)
        {
            // The diffuse file and its parent are complete. The cards can now finish
            // alongside the other atlas, terrain and source verification.
            if (wantCards && keepGrass) cards.emplace(makeCards);
            if (cityBuildings || landscapeTextures) materialDiffuse.paths = atlas.paths;
            size_t found = 0;
            for (const auto &p : grassStats.diffusePaths)
            {
                if (atlas.FindSlice(p)) ++found;
                else err << "Missing grass atlas slice: " << p << '\n';
            }
            log << "Grass diffuse slices: " << found << "/" << grassStats.diffusePaths.size() << '\n';
        }
        if (!diffuse && landscapeTextures)
        {
            const auto count = ResolveLandscapeTextures(landscape, world, manifest, materialDiffuse, atlas);
            const auto path = out / "world.smtl";
            uint32_t snowColor = 0, recovered = 0;
            if (!world.snow.empty() && materialDiffuse.FindSlice(snan::world::projectedNoisePath))
            {
                // Full-detail objects take their snow layer from the material's own model.
                std::vector<uint8_t> bytes, dds;
                std::vector<RawSubmeshInput> shapes;
                std::string source;
                if (!world.snowModel.empty() && meshes.ReadFile(world.snowModel, bytes) &&
                    LoadNifFromMemory(bytes, world.snowModel, {}, shapes) && !shapes.empty())
                {
                    source = snan::world::NormalizeVirtualPath(shapes.front().material.diffusePath);
                    if (!source.empty() && !source.starts_with("textures\\")) source.insert(0, "textures\\");
                    if (!source.empty() && meshes.ReadFile(source, dds)) snowColor = ReadDiffuseTail(dds);
                }
                if (!snowColor && projectedSnow && world.snowProjectorTint &&
                    meshes.ReadFile(snan::world::projectedDiffusePath, dds))
                {
                    source = snan::world::projectedDiffusePath;
                    // Skyrim's projected snow shader samples projecteddiffuse.dds .xyz only;
                    // parallax snow mods store height/mask data in alpha (not opacity).
                    snowColor = ScaleDiffuseTail(ReadDiffuseTail(dds), *world.snowProjectorTint);
                }
                log << "Projected snow: " << (snowColor ? source : "legacy approximation");
                if (snowColor)
                    log << " rgb " << (snowColor & 255) << ' ' << (snowColor >> 8 & 255) << ' ' << (snowColor >> 16 & 255);
                log << '\n';
            }
            SaveLandscapeTextures(path, landscape, world, manifest, snowColor);
            if (LoadLandscapeTextures(path, world, manifest, &recovered) != landscape || recovered != snowColor)
                throw std::runtime_error("Landscape material verification failed");
            log << "Landscape textures: " << landscape.size() << " material slots, "
                      << count << " placements updated\n";
        }
        if (!diffuse && cityBuildings)
        {
            const auto report = ApplyCityBuildings(world, plans, manifest, materialDiffuse, &atlas);
            if (questTree)
            {
                VerifyQuestTrees(world, quest, manifest, materialDiffuse, atlas);
                parents = std::move(quest.catalog);
                log << "Quest tree: " << parents.questTrees.size() << " live-only stages, "
                          << world.meshes.size() - ordinaryMeshes << " new meshes\n";
            }
            io::Writer file(out / "city-buildings.txt");
            file.bytes(report.data(), report.size());
            file.finish();
            log << report;
        }
        log << fileName(diffuse) << " (" << (atlas.format == AtlasFormat::BC3 ? "BC3" : "RGBA8") << ") - "
                  << atlas.paths.size() << "/" << ordered.size() + 1 << " slices including fallback, "
                  << atlas.TexelBytes() / 1e6 << " MB GPU texels, " << ms << " ms bake, "
                  << reuse.hits << " reused slices, " << reuse.identityHits << " source reads avoided\n";
        if (seasonal) log << aliasName(diffuse) << ": " << reuse.written << " of " << atlas.paths.size() << " slices are new\n";
        timer.Mark(diffuse ? "colors used" : "normals used");
    }
    // Once both atlases have resolved their inputs, loose-file checks can
    // overlap the terrain, catalogs and placement file. A separate land atlas
    // can still add inputs, so finish that path synchronously as before.
    const auto capture = [&] {
        auto sources = shared.sources;
        sources.loadOrderHash = world.loadOrderHash;
        sources.world = world.worldspaceFormId;
        for (uint32_t i = 0; i < world.meshes.size(); ++i) {
            const auto alternate = world.alternateMeshes.find(i);
            sourcePaths.push_back(alternate == world.alternateMeshes.end() ? world.meshes[i].path : alternate->second.path);
        }
        dependencies.UpdateProfilePaths(sourcePaths);
        CaptureProfileAssets(sources, meshes, sourcePaths);
        return sources;
    };
    std::optional<Side<ProfileSources>> gathering;
    if (profileMode && !landSurface) gathering.emplace(capture);
    {
        auto fx = std::move(extras.fx);
        auto &stats = extras.fxStats;
        BindWorldFxInstances(fx, world, stats);
        if (!fx.instances.empty())
        {
            io::PendingFile fxFile(out / "world.sfx");
            world::SaveFxCatalog(fxFile.temporary, fx);
            fxFile.publish();
            if (world::LoadFxCatalog(out / "world.sfx", world.loadOrderHash, world.worldspaceFormId) != fx)
                throw std::runtime_error("world.sfx round-trip mismatch");
            log << "world.sfx: " << fx.assets.size() << " FX assets (" << stats.waterfallInstances
                << " waterfalls, " << stats.rapidsInstances << " rapids, " << stats.fireInstances
                << " fires, " << stats.windowInstances << " windows, " << stats.lampInstances
                << " lamps), " << fx.textures.size() << " textures, "
                << fs::file_size(out / "world.sfx") / 1e6 << " MB\n";
        }
    }
    if (terrainShadows)
    {
        if (landSurface)
        {
            // Keep the new consumer list independent of object/grass slice
            // order, cutout handling and the two-bank object capacity.
            std::vector<std::string> paths;
            for (const auto& [form, path] : surface.diffuse) paths.push_back(path);
            sourcePaths.append_range(paths);
            AtlasOptions tileOptions;
            tileOptions.format = AtlasFormat::BC3;
            tileOptions.sliceSize = std::min(256u, atlasOpts.sliceSize);
            tileOptions.maxSlices = 256;
            auto tiles = BakeDistantTextureAtlas(meshes, paths, tileOptions, &fallback, nullptr, &dependencies);
            const auto atlasPath = out / "land.satl";
            tiles.Save(atlasPath);
            io::PendingFile pages(out / "world.land");
            const auto count = world::SaveLandSurface(pages.temporary, surface, {tiles.paths, tiles.pixels},
                                                     world.worldspaceFormId, world.loadOrderHash);
            surface = {};
            tiles = SnanTextureAtlas::Load(atlasPath);
            const auto check = world::LoadLandSurface(pages.temporary, {tiles.paths, tiles.pixels},
                                                      world.worldspaceFormId, world.loadOrderHash);
            pages.publish();
            log << "world.land: " << check.pages.size() << " cells, " << count << " textured quadrants, "
                      << tiles.paths.size() - 1 << " diffuse slices, " << fs::file_size(out / "world.land") / 1e6
                      << " MB compressed\n";
        }
        const auto path = out / "terrain.sthf";
        world::SaveTerrain(path, terrain, world.worldspaceFormId, world.loadOrderHash);
        if (world::LoadTerrain(path, world.worldspaceFormId, world.loadOrderHash) != terrain)
            throw std::runtime_error("Terrain cache verification failed");
        log << "terrain.sthf: " << terrain.width << " x " << terrain.height << " samples, "
                  << world::TerrainSpacing << " units apart, " << fs::file_size(path) / 1e6 << " MB\n";
        if (mountainShadows)
        {
            MountainCasterStats stats;
            if (auto casters = BuildMountainCasters(world, meshes, manifest, terrain, stats))
            {
                const auto file = out / "mountains.sthf";
                world::SaveTerrainCasters(file, terrain, *casters, world.worldspaceFormId, world.loadOrderHash);
                if (world::LoadTerrainCasters(file, terrain, world.worldspaceFormId, world.loadOrderHash) != *casters)
                    throw std::runtime_error("Mountain caster verification failed");
            }
            log << "Mountain shadows: " << stats.meshes << " meshes, " << stats.grounded << "/"
                      << stats.placements << " placements, " << stats.raisedSamples << " raised samples\n";
        }
    }
    if (integratedScan && !parents.parents.empty())
    {
        const auto path = out / "world.spar";
        world::SaveParentCatalog(path, parents);
        if (world::LoadParentCatalog(path, world.loadOrderHash, world.worldspaceFormId) != parents)
            throw std::runtime_error("Enable-parent catalog verification failed");
        log << "world.spar: " << parents.parents.size() << " persistent enable parents, "
                  << parents.owners.size() << " owning plugins, " << fs::file_size(path) << " bytes\n";
        auto report = [&](const char* rule, const world::ParentLinkStats& stats) {
            if (stats.count)
                log << std::format("[ParentInference] {} links={} first REFR={:08X} parent={:08X} control={:08X}\n",
                                         rule, stats.count, stats.firstChild, stats.firstParent, stats.firstControl);
        };
        report("colocated XMarker (raw self index)", world.stats.noncanonicalMarker);
        report("temporary placement via persistent marker", world.stats.temporaryParent);
    }
    if (integratedScan && !emittance.sources.empty())
    {
        const auto path = out / "world.semi";
        world::SaveEmittanceCatalog(path, emittance);
        if (world::LoadEmittanceCatalog(path, world.loadOrderHash, world.worldspaceFormId) != emittance)
            throw std::runtime_error("Emittance catalog verification failed");
        log << "world.semi: " << emittance.sources.size() << " XEMI sources, "
                  << emittance.assignments.size() << " placements, " << fs::file_size(path) << " bytes\n";
    }
    timer.Mark("terrain and catalogs");
    progress("Checking the finished world against your profile");
    if (integratedScan) world::SaveSwldFile(out / "world.swld", world);
    if (profileMode) {
        const auto sources = gathering ? gathering->Get() : capture();
        const auto file = out / "world.ssrc";
        SaveProfileSources(file, sources, swld);
        CheckMountedSources(LoadProfileSources(file, swld), shared.profile, meshes);
        log << "world.ssrc: " << sources.full.size() << " full, " << sources.light.size() << " light, "
                  << sources.archives.size() << " archives, " << sources.assets.size() << " asset paths\n";
    }
    timer.Mark("sources");
    if (wantCards)
    {
        try { log << (cards ? cards->Get() : makeCards()); }
        catch (const std::exception &e) { err << "Optional grass cards: " << e.what() << '\n'; }
        timer.Mark("waiting for grass cards");
    }
    return first.failed || warm.failed ? 1 : 0;
}
} // namespace
