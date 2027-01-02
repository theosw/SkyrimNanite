#include "core/NifLoader.h"
#include "core/Quantization.h"
#include "pipeline/GrassCacheBuilder.h"
#include "pipeline/GroundNoise.h"
#include "core/Parallel.h"
#include "world/CgidGrassLoader.h"
#include "world/Mo2Profile.h"
#pragma warning(push, 0)
#include <NifFile.hpp>
#pragma warning(pop)
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/CityDiffuse.h"
#include "pipeline/BinaryFile.h"
#include "pipeline/CutoutCoverage.h"
#include "pipeline/WorldCooker.h"
#include "pipeline/WorldFxExtractor.h"
#include "pipeline/ModelGeometryCache.h"
#include "pipeline/ProfileSources.h"
#include "pipeline/ProfileFileInfo.h"
#include "pipeline/ReadAhead.h"
#include "pipeline/StaticLightCache.h"
#include "pipeline/LandscapeMaterials.h"
#include "../../tests/WorldManifestFixture.h"
#include <xxhash.h>
#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <random>
#include <sstream>
#include <thread>
using namespace snan;
using namespace snan::pipeline;
namespace fs = std::filesystem;
namespace
{
class Scratch
{
  public:
    fs::path path = fs::current_path() / ("pipeline-test-" + std::to_string(std::random_device{}()));
    Scratch()
    {
        if (!fs::create_directory(path))
            throw std::runtime_error("Cannot create test directory");
    }
    ~Scratch()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};
TEST_CASE("Model geometry reuse checks every shape and rebuilds the material records", "[synthetic][model-cache]")
{
    std::vector<RawSubmeshInput> input(2);
    for (size_t i = 0; i < input.size(); ++i)
    {
        auto &s = input[i];
        s.vertices.resize(3);
        s.vertices[1].position = {1.f, 0.f, 0.f};
        s.vertices[2].position = {0.f, 1.f, float(i)};
        s.vertices[1].uv[0] = s.vertices[2].uv[1] = 1.f;
        s.indices = {0, 1, 2};
        s.material.diffusePath = "textures\\a.dds";
    }
    SnanAsset original;
    REQUIRE(BuildSnanAsset(input, {}, original));
    original.sourceHash = 1234;
    const auto key = ModelGeometryCache::Key(input);
    ModelGeometryCache tiny(1), cache(1u << 20);
    tiny.Store(key, std::vector(input), SnanAsset(original));
    SnanAsset hit;
    CHECK_FALSE(tiny.Get(key, input, hit));
    cache.Store(key, std::vector(input), std::move(original));
    input[0].material.diffusePath = "textures\\new.dds";
    input[1].material.normalPath = "textures\\new_n.dds";
    input[1].material.glossiness = 2.f;
    input[1].name = "renamed";
    CHECK(ModelGeometryCache::Key(input) == key);
    REQUIRE(cache.Get(key, input, hit));
    CHECK(hit.sourceHash == 0);
    SnanAsset rebuilt;
    REQUIRE(BuildSnanAsset(input, {}, rebuilt));
    std::ostringstream a(std::ios::binary), b(std::ios::binary);
    REQUIRE(WriteSnan(a, hit));
    REQUIRE(WriteSnan(b, rebuilt));
    CHECK(a.view() == b.view());

    // Supply the original key even when the inputs change to simulate a collision.
    auto wrong = input;
    wrong[1].vertices[0].position[0] = -0.f;
    CHECK_FALSE(cache.Get(key, wrong, hit));
    wrong = input;
    wrong[1].hasVertexColors = true;
    CHECK_FALSE(cache.Get(key, wrong, hit));
    wrong = input;
    wrong[1].material.flags |= kMaterialFlagFoliage;
    CHECK_FALSE(cache.Get(key, wrong, hit));
    wrong = input;
    std::swap(wrong[0].indices[0], wrong[0].indices[1]);
    CHECK_FALSE(cache.Get(key, wrong, hit));
    wrong = input;
    std::swap(wrong[0], wrong[1]);
    CHECK_FALSE(cache.Get(key, wrong, hit));
    CHECK_FALSE(cache.Get(key, std::span(input).first(1), hit));
}

TEST_CASE("Static light cache binds world and load order and rejects damaged records",
          "[synthetic][static-lights]")
{
    Scratch tmp;
    const auto file = tmp.path / "world.slit";
    std::vector<world::StaticLight> lamps{{0x23, 0x2, {-1.f, 0.f, -2.f}, 300.f, {255, 45, 28, 255}, 1.2f}};
    SaveStaticLights(file, 60, 42, lamps);
    CHECK(LoadStaticLights(file, 60, 42) == lamps);
    CHECK_THROWS(LoadStaticLights(file, 60, 41));
    CHECK_THROWS(LoadStaticLights(file, 61, 42));
    lamps.push_back(lamps.front());
    CHECK_THROWS(SaveStaticLights(file, 60, 42, lamps));
    CHECK(LoadStaticLights(file, 60, 42).size() == 1);
    {
        std::fstream s(file, std::ios::binary | std::ios::out | std::ios::in);
        s.seekp(-7, std::ios::end);
        s.put('X');
    }
    CHECK_THROWS(LoadStaticLights(file, 60, 42));
    fs::resize_file(file, fs::file_size(file) - 1);
    CHECK_THROWS(LoadStaticLights(file, 60, 42));
    SaveStaticLights(file, 60, 42, {});
    CHECK(LoadStaticLights(file, 60, 42).empty());
}
std::vector<uint8_t> read(const fs::path &p)
{
    std::ifstream in(p, std::ios::binary);
    REQUIRE(in.good());
    return {std::istreambuf_iterator<char>(in), {}};
}
void writeDds(const fs::path &path, bool bc1, unsigned size = 4, std::span<const uint32_t> rgba = {},
              unsigned height = 0)
{
    // Legacy DDS_HEADER + DDS_PIXELFORMAT, followed by a single 4x4 mip.
    uint32_t h[32]{};
    h[0] = 0x20534444;
    h[1] = 124;
    h[2] = 0x1007 | (bc1 ? 0x80000 : 8);
    h[3] = height ? height : size;
    h[4] = size;
    h[5] = bc1 ? 8 : size * 4;
    h[19] = 32;
    h[20] = bc1 ? 4 : 0x41;
    h[27] = 0x1000;
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    if (bc1)
        h[21] = 0x31545844;
    else
    {
        h[22] = 32;
        h[23] = 255;
        h[24] = 0xff00;
        h[25] = 0xff0000;
        h[26] = 0xff000000;
    }
    out.write(reinterpret_cast<const char *>(h), sizeof(h));
    if (bc1)
    {
        const uint8_t red[]{0, 0xf8, 0, 0, 0, 0, 0, 0};
        out.write(reinterpret_cast<const char *>(red), 8);
    }
    else if (!rgba.empty())
    {
        REQUIRE(rgba.size() == size * h[3]);
        out.write(reinterpret_cast<const char *>(rgba.data()), rgba.size_bytes());
    }
    else
    {
        for (unsigned y = 0; y < 4; ++y)
            for (unsigned x = 0; x < 4; ++x)
            {
                const uint8_t pixel[]{0, uint8_t(x < 2 ? 0 : 255), 0, 255};
                out.write(reinterpret_cast<const char *>(pixel), 4);
            }
    }
}
TEST_CASE("ParallelFor visits every index once and reports the lowest failure", "[synthetic][parallel]")
{
    for (unsigned threads : {0u, 1u, 2u, 8u})
    {
        CAPTURE(threads);
        std::array<std::atomic_uint, 257> visits{};
        ParallelFor(visits.size(), threads, [&](size_t i) { ++visits.at(i); });
        for (const auto &v : visits) CHECK(v.load() == 1);
        ParallelFor(0, threads, [](size_t) { throw std::runtime_error("unexpected work"); });

        const auto fail = [](size_t i) {
            if (i == 2)
            {
                // Give later failures a chance to arrive first.
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                throw std::runtime_error("item 2");
            }
            if (i == 3 || i == 17) throw std::runtime_error("later item");
        };
        CHECK_THROWS_WITH(ParallelFor(20, threads, fail), "item 2");
    }
}

TEST_CASE("Nested worker batches finish every item before propagating errors", "[synthetic][parallel]")
{
    std::array<std::atomic_uint, 12> totals{};
    auto batch = [&](size_t row) {
        ParallelFor(31, 4, [&](size_t part) {
            ++totals[row];
            if (part == 9 && (row == 3 || row == 7))
                throw std::runtime_error(std::to_string(row));
        });
    };
    CHECK_THROWS_WITH(ParallelFor(totals.size(), 6, batch), "3");
    for (const auto &total : totals) CHECK(total.load() == 31);
}

TEST_CASE("Batched profile checks retain manifest order, failures and cancellation", "[synthetic][profile-sources]")
{
    Scratch scratch;
    const auto dir = scratch.path / "meshes";
    fs::create_directories(dir);
    const auto rock = dir / "rock.snan";
    std::ofstream(rock) << "geometry";
    std::vector<fs::path> files(2063, rock);
    files[929] = dir / "other.snan";
    files.back() = dir / "missing.snan";
    const auto actual = IdentifyCookedMeshes(files, true);
    REQUIRE(actual.size() == files.size());
    CHECK(actual[928] == IdentifyProfileFile("meshes\\rock.snan", rock));
    CHECK(actual[929] == ProfileSources::Entry{"meshes\\other.snan"});
    CHECK(actual[930] == actual[928]);
    CHECK(actual.back() == ProfileSources::Entry{"meshes\\missing.snan"});
    CHECK_THROWS(IdentifyCookedMeshes(files, false));
    std::stop_source cancelled;
    cancelled.request_stop();
    CHECK(IdentifyCookedMeshes(files, false, cancelled.get_token()).empty());

    ProfileSources inputs;
    for (size_t i = 0; i < files.size(); ++i)
        inputs.assets.push_back({"meshes\\" + std::to_string(i) + ".nif"});
    CHECK_NOTHROW(CheckLiveSources(inputs, scratch.path, {}, {}));
    std::ofstream(dir / "997.nif") << "unexpected loose file";
    std::ofstream(dir / "2062.nif") << "another override";
    CHECK_THROWS_WITH(CheckLiveSources(inputs, scratch.path, {}, {}),
                      "Stale SkyrimNanite cache. Rebuild for the current profile. First mismatch: meshes\\997.nif");
    fs::remove(dir / "997.nif");
    CHECK_THROWS(CheckLiveSources(inputs, scratch.path, {}, {}));
    fs::remove(dir / "2062.nif");

    const auto started = ProfileTimestamp();
    CHECK(CheckLiveSourcesAndMeshes(inputs, scratch.path, {}, {}, files, actual, started));
    // A changed cooked mesh returns false (reload) rather than throwing (stale source).
    fs::last_write_time(files[42], fs::last_write_time(files[42]) - std::chrono::seconds(5));
    CHECK_FALSE(CheckLiveSourcesAndMeshes(inputs, scratch.path, {}, {}, files, actual, ProfileTimestamp()));
    // A concurrent write after 'started' throws.
    CHECK_THROWS(CheckLiveSourcesAndMeshes(inputs, scratch.path, {}, {}, files, actual, 1));
    // A stale source throws even when cooked meshes also changed.
    std::ofstream(dir / "997.nif") << "unexpected loose file";
    CHECK_THROWS_WITH(CheckLiveSourcesAndMeshes(inputs, scratch.path, {}, {}, files, actual, ProfileTimestamp()),
                      "Stale SkyrimNanite cache. Rebuild for the current profile. First mismatch: meshes\\997.nif");
}

TEST_CASE("Serial startup stops at the first changed dependency on the caller", "[synthetic][profile-sources][startup-cache]")
{
    Scratch temp;
    ProfileSources sources;
    for (size_t i = 0; i < 1024; ++i)
        sources.assets.push_back({std::format("meshes\\{}.nif", i)});
    fs::create_directory(temp.path / "meshes");
    std::ofstream(temp.path / "meshes/1.nif") << "loose";
    std::ofstream(temp.path / "meshes/512.nif") << "also loose";
    const auto caller = std::this_thread::get_id();
    std::vector<std::string> checked;
    const auto reason = FirstChangedSource(sources, temp.path, InspectionMode::SerialStartup,
        [&](size_t i, std::string_view path) {
            CHECK(std::this_thread::get_id() == caller);
            CHECK(i == checked.size());
            checked.emplace_back(path);
        });
    CHECK(checked == std::vector<std::string>{"meshes\\0.nif", "meshes\\1.nif"});
    CHECK(reason.ends_with("meshes\\1.nif"));
}

TEST_CASE("Weak source IDs use full content fingerprints in SSRC v2", "[synthetic][profile-sources][fallback-id]")
{
    using namespace snan::pipeline::detail;
    Scratch temp;
    const auto file = temp.path / "skyrim.esm";
    const auto guard = temp.path / "world.ssrc";
    std::ofstream(temp.path / "world.sman") << "geometry";
    std::ofstream(temp.path / "world.swld") << "placements";
    std::ofstream(file, std::ios::binary) << "TES4" << std::string(131072, 'a') << 'x';
    const auto time = fs::last_write_time(file);
    FileInfoApi api;
    const auto fault = GENERATE(0, 1, 2, 3, 4);
    CAPTURE(fault);
    if (fault == 0 || fault == 4)
        api.info = [](HANDLE, BY_HANDLE_FILE_INFORMATION*) -> BOOL {
            SetLastError(ERROR_NOT_SUPPORTED);
            return FALSE;
        };
    if (fault == 1 || fault == 4)
        api.basic = [](HANDLE, FILE_INFO_BY_HANDLE_CLASS, void*, DWORD) -> BOOL {
            SetLastError(ERROR_INVALID_PARAMETER);
            return FALSE;
        };
    if (fault == 2)
        api.info = [](HANDLE h, BY_HANDLE_FILE_INFORMATION* info) -> BOOL {
            if (!GetFileInformationByHandle(h, info)) return FALSE;
            info->nFileIndexLow = info->nFileIndexHigh = 0;
            return TRUE;
        };
    if (fault == 3)
        api.basic = [](HANDLE h, FILE_INFO_BY_HANDLE_CLASS kind, void* data, DWORD bytes) -> BOOL {
            if (!GetFileInformationByHandleEx(h, kind, data, bytes)) return FALSE;
            static_cast<FILE_BASIC_INFO*>(data)->ChangeTime.QuadPart = 0;
            return TRUE;
        };
    PluginHeader header{};
    const auto capture = [&] { return InspectInput("skyrim.esm", file, false, &header, api); };
    const auto entry = capture();
    REQUIRE(entry.ContentIdentified());
    CHECK(entry.index != 0);
    CHECK(entry.size == fs::file_size(file));
    CHECK(entry.written != 0);
    CHECK(entry.changed == entry.written);
    CHECK(entry.changed <= ProfileTimestamp());
    CHECK(entry == capture());
    CHECK(entry == InspectInput("skyrim.esm", file, false, nullptr, api));
    ProfileSources sources;
    sources.world = 60;
    sources.full = {entry.path};
    sources.plugins = {entry};
    SaveProfileSources(guard, sources);
    const auto loaded = LoadProfileSources(guard);
    REQUIRE(loaded.plugins == sources.plugins);
    CHECK_NOTHROW(CheckLiveSources(loaded, temp.path, sources.full, {}));
    CHECK(FirstChangedSource(loaded, temp.path, InspectionMode::SerialStartup).empty());

    fs::rename(file, temp.path / "old.esm");
    std::ofstream(file, std::ios::binary) << "TES4" << std::string(131072, 'a') << 'y';
    fs::last_write_time(file, time);
    const auto replacement = capture();
    CHECK(replacement.size == entry.size);
    CHECK(replacement.written == entry.written);
    CHECK(replacement.index != entry.index);
    CHECK_THROWS(CheckLiveSources(loaded, temp.path, sources.full, {}));
    CHECK(FirstChangedSource(loaded, temp.path, InspectionMode::SerialStartup).empty());
    CHECK_NOTHROW(CheckLiveSources(loaded, temp.path, sources.full, {}, {}, SourceMatch::SizeAndTime));

    // The same metadata failure on cooked outputs must disable reuse.
    const char* reasons[]{"GetFileInformationByHandle error 50", "GetFileInformationByHandleEx(FileBasicInfo) error 87",
                          "fileIndex==0", "changeTime==0",
                          "GetFileInformationByHandle error 50, GetFileInformationByHandleEx(FileBasicInfo) error 87"};
    CHECK_THROWS_WITH(InspectInput("meshes\\rock.snan", file, false, nullptr, api),
                      std::format("Cannot identify cache input meshes\\rock.snan: strong identity required for reuse ({})", reasons[fault]));
    std::ofstream(file) << "BAD!12345678";
    CHECK_THROWS_WITH(capture(), "Missing TES4 in skyrim.esm");
    std::ofstream(file) << "TES4";
    CHECK_THROWS_WITH(capture(), "Missing TES4 in skyrim.esm");
    fs::remove(file);
    CHECK_THROWS(capture());
    fs::create_directory(file);
    CHECK_THROWS(capture());
}

TEST_CASE("Weak loose file IDs require readable content and reject access errors", "[synthetic][profile-sources][fallback-id]")
{
    using namespace snan::pipeline::detail;
    Scratch temp;
    fs::create_directory(temp.path / "meshes");
    const auto file = temp.path / "meshes/rock.nif";
    std::ofstream(file) << "original";
    const auto time = fs::last_write_time(file);
    FileInfoApi api;
    api.info = [](HANDLE, BY_HANDLE_FILE_INFORMATION*) -> BOOL {
        SetLastError(ERROR_NOT_SUPPORTED);
        return FALSE;
    };
    const auto capture = [&] { return InspectInput("meshes\\rock.nif", file, true, nullptr, api); };
    ProfileSources sources;
    sources.assets.push_back(capture());
    REQUIRE(sources.assets.front().ContentIdentified());
    CHECK(FirstChangedSource(sources, temp.path).empty());
    fs::rename(file, temp.path / "old.nif");
    std::ofstream(file) << "modified";
    fs::last_write_time(file, time);
    CHECK(FirstChangedSource(sources, temp.path, InspectionMode::SerialStartup).empty());
    CHECK_THROWS(CheckLiveSources(sources, temp.path, {}, {}));
    fs::last_write_time(file, time - std::chrono::seconds(10));
    CHECK(FirstChangedSource(sources, temp.path, InspectionMode::SerialStartup).ends_with("meshes\\rock.nif"));

    const auto locked = CreateFileW(file.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    REQUIRE(locked != INVALID_HANDLE_VALUE);
    CHECK_THROWS(capture());
    CloseHandle(locked);
    api.info = [](HANDLE, BY_HANDLE_FILE_INFORMATION*) -> BOOL {
        SetLastError(ERROR_ACCESS_DENIED);
        return FALSE;
    };
    CHECK_THROWS_WITH(capture(), "Cannot identify cache input meshes\\rock.nif: access denied (GetFileInformationByHandle error 5)");
}

TEST_CASE("Automatic cache checks never read fallback archive contents", "[synthetic][profile-sources][fallback-id]")
{
    using namespace snan::pipeline::detail;
    Scratch temp;
    const auto file = temp.path / "skyrim.bsa";
    std::ofstream(file) << "archive";
    FileInfoApi api;
    api.basic = [](HANDLE, FILE_INFO_BY_HANDLE_CLASS, void*, DWORD) -> BOOL {
        SetLastError(ERROR_NOT_SUPPORTED);
        return FALSE;
    };
    ProfileSources sources;
    sources.archives.push_back(InspectInput("skyrim.bsa", file, false, nullptr, api));
    REQUIRE(sources.archives.front().ContentIdentified());
    // A sharing violation on any payload open makes unintended hashing observable.
    const auto locked = CreateFileW(file.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    REQUIRE(locked != INVALID_HANDLE_VALUE);
    CHECK(FirstChangedSource(sources, temp.path, InspectionMode::SerialStartup).empty());
    CHECK(CheckLiveSourcesAndMeshes(sources, temp.path, {}, {}, {}, {}, ProfileTimestamp(), {}, SourceMatch::SizeAndTime));
    CHECK_THROWS(CheckLiveSources(sources, temp.path, {}, {}));
    CloseHandle(locked);
    std::ofstream(file, std::ios::app) << "changed";
    CHECK(FirstChangedSource(sources, temp.path).ends_with("skyrim.bsa"));
}

TEST_CASE("Only unchanged pre-existing future mtimes are exempt on fallback drives", "[synthetic][profile-sources][fallback-id]")
{
    using namespace snan::pipeline::detail;
    Scratch temp;
    fs::create_directory(temp.path / "meshes");
    const auto file = temp.path / "meshes/rock.nif";
    std::ofstream(file) << "original";
    const auto future = fs::file_time_type::clock::now() + std::chrono::hours(24);
    fs::last_write_time(file, future);
    const auto started = ProfileTimestamp();
    world::VirtualFileSystem vfs;
    vfs.MountIndexedLooseRoots(std::array{temp.path}, std::array<std::string_view, 1>{"meshes"});
    FileInfoApi api;
    api.basic = [](HANDLE, FILE_INFO_BY_HANDLE_CLASS, void*, DWORD) -> BOOL {
        SetLastError(ERROR_NOT_SUPPORTED);
        return FALSE;
    };
    const auto capture = [&] { return InspectInput("meshes\\rock.nif", file, false, nullptr, api); };
    auto entry = capture();
    REQUIRE(entry.ContentIdentified());
    REQUIRE(entry.changed > started);
    CHECK_FALSE(ChangedDuringCook(entry, started, vfs));
    entry.volume = 1;
    CHECK(ChangedDuringCook(entry, started, vfs)); // Native change time is authoritative.
    fs::last_write_time(file, future + std::chrono::hours(1));
    CHECK(ChangedDuringCook(capture(), started, vfs));
    std::ofstream(file) << "new size and content";
    fs::last_write_time(file, future);
    CHECK(ChangedDuringCook(capture(), started, vfs));
    entry = capture();
    entry.changed = entry.written = started + 1;
    CHECK(ChangedDuringCook(entry, started, vfs));
    CHECK_FALSE(ChangedDuringCook(entry, 0, vfs));
}

TEST_CASE("Profile source checks bind both engine slot classes, interleaved order and virtual assets", "[synthetic][profile-sources]")
{
    Scratch scratch;
    const auto &data = scratch.path;
    const auto guard = data / "world.ssrc";
    std::ofstream(data / "world.sman") << "cooked";
    std::ofstream(data / "world.swld") << "placed";
    fs::create_directories(data / "meshes");
    const auto mesh = data / "meshes/rock.nif";
    std::ofstream(mesh) << "original";
    world::Mo2Profile profile;
    for (const std::string name : {"one.esm", "two.esp", "small.esl", "flagged.esp"}) {
        const std::array<uint32_t, 3> header{0x34534554u, 0u, name == "flagged.esp" ? 0x200u : 0u};
        profile.plugins.push_back(data / name);
        std::ofstream(data / name, std::ios::binary).write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    }
    profile.archives.push_back(data / "one.bsa");
    std::ofstream(profile.archives[0]) << "archive winner";
    world::VirtualFileSystem mounted;
    const std::array roots{data};
    const std::array<std::string_view, 2> dirs{"meshes", "textures"};
    mounted.MountIndexedLooseRoots(roots, dirs);
    auto s = BeginProfileSources(profile);
    s.world = 60;
    s.loadOrderHash = 42;
    const std::vector<std::string> paths{"meshes/rock.nif", "Meshes\\Rock.NIF", "textures/grass.dds"};
    CaptureProfileAssets(s, mounted, paths);
    REQUIRE(s.assets.size() == 2);
    REQUIRE(s.full.size() == 2);
    REQUIRE(s.light.size() == 2);
    SaveProfileSources(guard, s);
    const auto check = LoadProfileSources(guard);
    REQUIRE(check.assets == s.assets);
    CHECK(IdentifyProfileFile("meshes\\rock.nif", mesh) == s.assets.front());
    CHECK_THROWS(IdentifyProfileFile("missing.snan", data / "missing.snan"));
    CHECK(IdentifyProfileFile("missing.snan", data / "missing.snan", true) == ProfileSources::Entry{"missing.snan"});
    CHECK_THROWS(IdentifyProfileFile("directory", data, true));
    CHECK_THROWS(IdentifyProfileFile("..\\bad", mesh));
    CheckMountedSources(check, profile, mounted);
    CheckLiveSources(check, data, s.full, s.light);
    SECTION("The same load order cannot substitute a different manifest or parent table") {
        std::ofstream(data / "world.sman") << "forged";
        CHECK_THROWS(LoadProfileSources(guard));
        std::ofstream(data / "world.sman") << "cooked";
        std::ofstream(data / "world.spar") << "new";
        CHECK_THROWS(LoadProfileSources(guard));
        SaveProfileSources(guard, s);
        CHECK_NOTHROW(LoadProfileSources(guard));
        fs::remove(data / "world.spar");
        CHECK_THROWS(LoadProfileSources(guard));
        SaveProfileSources(guard, s);
        std::ofstream(data / "world.swld") << "other!";
        CHECK_THROWS(LoadProfileSources(guard));
    }
    SECTION("A late file edit cannot be stamped as a valid cook input") {
        s.started = 1;
        CHECK_THROWS(CaptureProfileAssets(s, mounted, paths));
    }
    SECTION("Full and light file swaps are not interchangeable") {
        std::swap(s.full[0], s.full[1]);
        CHECK_THROWS(CheckLiveSources(check, data, s.full, s.light));
        std::swap(s.light[0], s.light[1]);
        CHECK_THROWS(CheckLiveSources(check, data, check.full, s.light));
        CHECK_THROWS(CheckLiveSources(check, data, check.full, {}));
        std::swap(profile.plugins[1], profile.plugins[2]);
        CHECK_THROWS(CheckMountedSources(check, profile, mounted));
    }
    SECTION("A replacement mesh of the same length and write time is still a different file") {
        const auto time = fs::last_write_time(mesh);
        fs::rename(mesh, data / "old.nif");
        std::ofstream(mesh) << "modified";
        fs::last_write_time(mesh, time);
        CHECK_THROWS(CheckMountedSources(check, profile, mounted));
        CHECK_THROWS(CheckLiveSources(check, data, s.full, s.light));
    }
    SECTION("An unexpected loose file can shadow an archive") {
        fs::create_directories(data / "textures");
        std::ofstream(data / "textures/grass.dds") << "override";
        CHECK_THROWS(CheckLiveSources(check, data, s.full, s.light));
        world::VirtualFileSystem fresh;
        fresh.MountIndexedLooseRoots(roots, dirs);
        CHECK_THROWS(CheckMountedSources(check, profile, fresh));
    }
    SECTION("Missing sources and corrupt metadata keep replacement unavailable") {
        fs::remove(profile.archives[0]);
        CHECK_THROWS(CheckLiveSources(check, data, s.full, s.light));
        std::ofstream(guard, std::ios::app | std::ios::binary).put('\0');
        CHECK_THROWS(LoadProfileSources(guard));
        SaveProfileSources(guard, s);
        fs::resize_file(guard, fs::file_size(guard) - 2);
        CHECK_THROWS(LoadProfileSources(guard));
        s.assets[0].path = "meshes\\..\\other.nif";
        CHECK_THROWS(SaveProfileSources(guard, s));
    }
}

TEST_CASE("Complex grass is judged by the first texel of the last row", "[synthetic][grass]")
{
    Scratch temp;
    const auto sheet = [&](const char *name, size_t texel, uint32_t color) {
        std::vector<uint32_t> pixels(16, 0xff0000ff);
        pixels[texel] = color;
        writeDds(temp.path / name, false, 4, pixels);
    };
    sheet("complex.dds", 12, 0x00ff8080);
    sheet("corner.dds", 0, 0xffff8080);   // wrong end of the sheet
    sheet("neighbour.dds", 13, 0xffff8080);
    sheet("below.dds", 12, 0xff008080);   // unit length, but points down
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    sheet("short.dds", 12, 0x00ff8080);
    const uint32_t levels = 2; // The second one is missing, and the driver refuses such a file.
    std::fstream(temp.path / "short.dds", std::ios::binary | std::ios::in | std::ios::out)
        .seekp(28).write(reinterpret_cast<const char *>(&levels), sizeof(levels));
    const std::vector<std::string> paths{"complex.dds", "corner.dds", "neighbour.dds", "below.dds", "missing.dds", "", "short.dds"};
    bool unread = false;
    CHECK(FindComplexGrass(vfs, paths, &unread) == std::vector<bool>{true, false, false, false, false, false, false});
    CHECK_FALSE(unread);
    HANDLE locked = CreateFileW((temp.path / "corner.dds").c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    REQUIRE(locked != INVALID_HANDLE_VALUE);
    FindComplexGrass(vfs, paths, &unread);
    CloseHandle(locked);
    CHECK(unread);
}

TEST_CASE("Ground noise keeps its pattern but no longer darkens the ground", "[synthetic][ground-noise]")
{
    constexpr uint32_t side = 64;
    std::vector<uint8_t> dark(side * side * 4, 255);
    for (uint32_t i = 0; i < side * side; ++i)
        dark[i * 4] = uint8_t((i * 2654435761u >> 24) * (i & 1u ? 1u : 0u)); // average about a quarter, up to full white
    auto stats = [](std::span<const uint8_t> texels) {
        double sum = 0, squares = 0;
        const size_t n = texels.size() / 4;
        for (size_t i = 0; i < n; ++i) {
            const double f = GroundNoiseMultiplier(texels[i * 4] / 255.f);
            sum += f, squares += f * f;
        }
        return std::pair(sum / n, std::sqrt(squares / n - sum / n * sum / n));
    };
    CHECK(stats(dark).first < .7);
    const auto dds = NormalizeGroundNoise(dark, side);
    REQUIRE(dds.size() == 128 + 4 * (64 * 64 + 32 * 32 + 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1));
    const auto top = std::span(dds).subspan(128, side * side * 4);
    const auto [mean, ripple] = stats(top);
    CHECK(std::abs(mean - 1.) < .003);
    CHECK((ripple > .06 && ripple < .082));
    CHECK(std::abs(GroundNoiseMultiplier(dds[dds.size() - 4] / 255.f) - 1.f) < .005f);
    size_t order = 0; // brighter spots stay brighter
    for (size_t i = 1; i < side * side; ++i) order += (dark[i * 4] < dark[i * 4 - 4]) && (top[i * 4] > top[i * 4 - 4]);
    CHECK(order == 0);
    // Rebuilding on top of our own mod changes nothing worth seeing.
    const auto again = NormalizeGroundNoise(top, side);
    int worst = 0;
    for (size_t i = 0; i < top.size(); ++i) worst = std::max(worst, std::abs(int(again[128 + i]) - int(top[i])));
    CHECK(worst <= 1);
    CHECK_THROWS(NormalizeGroundNoise(dark, 48));
    // Only a noise that visibly darkens the ground is worth replacing.
    CHECK(GroundNoiseBrightness(dark, side) < kGroundNoiseDark);
    CHECK(GroundNoiseBrightness(top, side) > kGroundNoiseDark);
    CHECK_THROWS(GroundNoiseBrightness({}, side));
    CHECK(PaintedByGame("C:/Skyrim/Data/Skyrim - Textures7.bsa"));
    CHECK(PaintedByGame("D:/Lorerim/mods/Cleaned Skyrim SE Textures/Skyrim - Textures5.bsa"));
    CHECK_FALSE(PaintedByGame("C:/Skyrim/Data/textures/terrain/tamriel/tamriel.4.0.0.dds"));
    CHECK_FALSE(PaintedByGame("C:/Skyrim/Data/My LOD - Textures.bsa"));
    CHECK_FALSE(PaintedByGame({}));

    // MedianGroundTileRatio ignores snowy/partly-snowy and near-black blocks and returns the exact median.
    const std::vector<GroundBlockLuminance> mixedBlocks{
        {0.01f, 0.01f},   // void -> skipped
        {0.39f, 0.34f},   // partly snowy -> skipped (nearLuma >= 0.30)
        {0.62f, 0.58f},   // bright snow -> skipped
        {0.164f, 0.167f}, // 0.982
        {0.172f, 0.172f}, // 1.000
        {0.182f, 0.172f}, // 1.058
    };
    size_t used = 0;
    const auto nolvusRatio = MedianGroundTileRatio(mixedBlocks, &used);
    REQUIRE(nolvusRatio);
    CHECK(used == 3u);
    CHECK(std::abs(*nolvusRatio - 1.0f) < 1e-4f);
    const std::array<GroundBlockLuminance, 3> filteredOut{{{0.60f, 0.50f}, {0.38f, 0.32f}, {0.01f, 0.10f}}};
    CHECK_FALSE(MedianGroundTileRatio(filteredOut).has_value());

    // Explicit --ground-noise always normalizes regardless of tile ratio or brightness.
    CHECK(DecideGroundNoise(false, true, 0.99f, 1.45f) == GroundNoiseDecision::Normalize);
    // --dark-ground-noise skips game-painted distant ground tiles.
    CHECK(DecideGroundNoise(true, true, 0.55f, 1.47f) == GroundNoiseDecision::KeepGameGround);
    // Already-bright noise stays untouched.
    CHECK(DecideGroundNoise(true, false, 0.95f, 1.00f) == GroundNoiseDecision::AlreadyBright);
    // Nolvus-style untuned xLODGen + dark loose Vivid noise (0.669, ratio ~0.984) MUST normalize.
    CHECK(DecideGroundNoise(true, false, 0.669f, 0.984f) == GroundNoiseDecision::Normalize);
    // Untuned xLODGen + dark stock noise (0.55, ratio ~1.00, whether BSA, loose, or fallback) MUST normalize.
    CHECK(DecideGroundNoise(true, false, 0.55f, 1.00f) == GroundNoiseDecision::Normalize);
    // LoreRim-style tuned xLODGen + HD Terrain Noise 47057 (0.6765, ratio ~1.403) MUST keep tuned ground.
    CHECK(DecideGroundNoise(true, false, 0.6765f, 1.403f) == GroundNoiseDecision::KeepTunedGround);
    // Stock-like pre-brightened tiles (0.5497, ratio ~1.472) MUST keep tuned ground even if loose.
    CHECK(DecideGroundNoise(true, false, 0.5497f, 1.472f) == GroundNoiseDecision::KeepTunedGround);
    // Missing measurement (e.g. --swld pre-scan without LAND) preserves legacy dark-noise normalization.
    CHECK(DecideGroundNoise(true, false, 0.669f, std::nullopt) == GroundNoiseDecision::Normalize);
}

TEST_CASE("Use the authored opaque snow tail and reject incomplete or transparent sources", "[synthetic][snow]")
{
    Scratch temp;
    const auto path = temp.path / "projecteddiffuse.dds";
    CHECK(ReadOpaqueDiffuseTail({}) == 0);
    writeDds(path, true);
    CHECK(ReadOpaqueDiffuseTail(read(path)) == 0);
    // A red 4x4 mip, a green 2x2 mip and an unrelated final 1x1 color.
    const std::vector<uint32_t> red(16, 0xff0000ff);
    writeDds(path, false, 4, red);
    auto bytes = read(path);
    auto word = [&](size_t i, uint32_t v) { std::memcpy(bytes.data() + i * 4, &v, 4); };
    word(2, 0x2100f);
    word(7, 3);
    word(27, 0x401008);
    bytes.resize(bytes.size() + 20);
    for (unsigned i = 48; i < 52; ++i) word(i, 0xff00ff00);
    word(52, 0xff43a620);
    CHECK(ReadOpaqueDiffuseTail(bytes) == 0xff43a620u);
    word(52, 0x0043a620);
    CHECK(ReadOpaqueDiffuseTail(bytes) == 0);
    CHECK(ReadDiffuseTail(bytes) == 0xff43a620u); // Height in alpha is not opacity.
    CHECK(ScaleDiffuseTail(0xff43a620u, {1.f, 1.f, 1.f}) == 0xff43a620u);
    CHECK(ScaleDiffuseTail(0xff43a620u, {0.5f, 0.5f, 0.5f}) == 0xff225310u);
    CHECK(ScaleDiffuseTail(0xff43a620u, {0.f, 0.f, 0.f}) == 0xff000000u);
    CHECK(ScaleDiffuseTail(0, {0.8f, 0.8f, 0.8f}) == 0u);
    bytes.pop_back();
    CHECK(ReadOpaqueDiffuseTail(bytes) == 0);
}

void checkUpload(const SnanTextureAtlas &atlas)
{
    auto device = CreateAtlasDevice();
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    atlas.UploadToD3D11TextureArray(device.Get(), tex, srv);
    D3D11_TEXTURE2D_DESC desc{};
    tex->GetDesc(&desc);
    CHECK(desc.ArraySize == atlas.paths.size());
    CHECK(desc.Width == atlas.sliceSize);
    D3D11_SHADER_RESOURCE_VIEW_DESC view{};
    srv->GetDesc(&view);
    CHECK(view.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DARRAY);
    CHECK(view.Texture2DArray.MipLevels == desc.MipLevels);
}
} // namespace
TEST_CASE("File and memory NIF loaders produce identical cooked bytes", "[synthetic]")
{
    Scratch temp;
    const auto source = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    auto bytes = read(source);
    uint64_t fromDisk{}, fromMemory{};
    std::vector<RawSubmeshInput> a, b;
    std::string error;
    REQUIRE(LoadNif(source, {}, a, fromDisk, &error));
    REQUIRE(LoadNifFromMemory(bytes, "fixture", {}, b, fromMemory, &error));
    CHECK(fromDisk == fromMemory);
    CHECK(fromMemory == ComputeFnv1a64(bytes.data(), bytes.size()));
    SnanAsset first, second;
    REQUIRE(BuildSnanAsset(a, {}, first, &error));
    REQUIRE(BuildSnanAsset(b, {}, second, &error));
    REQUIRE(SaveSnanFile(temp.path / "a", first));
    REQUIRE(SaveSnanFile(temp.path / "b", second));
    CHECK(read(temp.path / "a") == read(temp.path / "b"));
    b.clear();
    REQUIRE(LoadNifFromMemory(bytes, "fixture", {}, b, &error));
    REQUIRE(BuildSnanAsset(b, {}, second, &error));
    REQUIRE(SaveSnanFile(temp.path / "unhashed", second));
    CHECK(read(temp.path / "a") == read(temp.path / "unhashed"));
    REQUIRE_FALSE(LoadNifFromMemory({}, "bad", {}, b, &error));
    CHECK(error.starts_with("bad: "));
    REQUIRE_FALSE(LoadNifFromMemory({}, "empty", {}, b, fromMemory, &error));
    CHECK(error.starts_with("empty: "));
}
TEST_CASE("NIF shader transforms and vertex colors drive cooked vertex data", "[synthetic][nif]")
{
    Scratch temp;
    nifly::NifFile nif;
    nif.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> positions{{0,0,0}, {4,0,0}, {0,0,8}};
    const std::vector<nifly::Vector2> uv{{.25f,.75f}, {1,0}, {0,1}};
    const std::vector<nifly::Triangle> tris{{0,1,2}};
    auto add = [&](const char *name, uint32_t flags, uint32_t type = nifly::BSLSP_DEFAULT) {
        auto *shape = nif.CreateShapeFromData(name, &positions, &tris, &uv);
        REQUIRE(shape);
        nif.SetColorsForShape(shape, std::vector<nifly::Color4>(3, {0.f, 1.f, 0.f, 0.f}));
        auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(nif.GetShader(shape));
        REQUIRE(shader);
        shader->alpha = 1.f;
        shader->shaderFlags1 = nifly::SLSF1_ZBUFFER_TEST;
        if (std::string_view(name) != "enabled")
            shader->shaderFlags1 |= nifly::SLSF1_VERTEX_ALPHA;
        shader->shaderFlags2 = flags | nifly::SLSF2_ZBUFFER_WRITE;
        shader->SetShaderType(type);
        shader->uvScale = {2.f, -1.f};
        shader->uvOffset = {-.25f, .125f};
    };
    add("disabled", 0);
    add("enabled", nifly::SLSF2_VERTEX_COLORS);
    add("projection", nifly::SLSF2_VERTEX_COLORS, nifly::BSLSP_ENVMAP);
    add("wind", nifly::SLSF2_TREE_ANIM | nifly::SLSF2_VERTEX_COLORS);
    add("tree", 0, nifly::BSLSP_TREEANIM);
    add("lod", nifly::SLSF2_VERTEX_COLORS, nifly::BSLSP_LODOBJECTSHD);
    const auto path = temp.path / "flags.nif";
    REQUIRE(nif.Save(path) == 0);
    std::vector<RawSubmeshInput> meshes;
    uint64_t hash{};
    REQUIRE(LoadNif(path, {}, meshes, hash));
    REQUIRE(meshes.size() == 6);
    for (const auto &mesh : meshes)
    {
        CAPTURE(mesh.name);
        const bool active = mesh.name != "disabled";
        CHECK(mesh.hasVertexColors == active);
        CHECK(bool(mesh.material.flags & kMaterialFlagVertexColor) == active);
        REQUIRE(mesh.vertices.size() == 3);
        const auto &v = mesh.vertices[0];
        CHECK(v.uv[0] == .25f);
        CHECK(v.uv[1] == -.625f);
        const bool projected = mesh.name == "projection";
        CHECK(bool(mesh.material.flags & kMaterialFlagProjectionAlpha) == projected);
        const uint32_t expected = !active ? 0xffffffffu : (mesh.name == "enabled" || projected) ? 0x0000ff00u : 0xff00ff00u;
        CHECK(v.color == expected);
    }
}

TEST_CASE("LoadNif ignores authored root NiNode transform while keeping child transforms", "[synthetic][nif]")
{
    Scratch temp;
    nifly::NifFile nif;
    nif.Create(nifly::NiVersion::getSSE());
    auto *root = nif.GetRootNode();
    REQUIRE(root);
    // Author a 180-degree Z rotation, translation, and non-unit scale on the root node (as many
    // Skyrim Whiterun/Solitude NIFs carry on BSFadeNode, which TESObjectREFR overwrites at load).
    root->transform.translation = {100.f, -250.f, 40.f};
    root->transform.scale = 3.f;
    root->transform.rotation[0] = {-1.f, 0.f, 0.f};
    root->transform.rotation[1] = {0.f, -1.f, 0.f};
    root->transform.rotation[2] = {0.f, 0.f, 1.f};

    const std::vector<nifly::Vector3> positions{{1.f, 0.f, 0.f}, {2.f, 0.f, 0.f}, {1.f, 2.f, 0.f}};
    const std::vector<nifly::Vector2> uv{{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}};
    const std::vector<nifly::Triangle> tris{{0, 1, 2}};
    auto *shape = nif.CreateShapeFromData("ChildShape", &positions, &tris, &uv);
    REQUIRE(shape);
    shape->transform.translation = {10.f, 5.f, 0.f};
    const auto path = temp.path / "root_xform.nif";
    REQUIRE(nif.Save(path) == 0);

    std::vector<RawSubmeshInput> meshes;
    uint64_t hash{};
    REQUIRE(LoadNif(path, {}, meshes, hash));
    REQUIRE(meshes.size() == 1);
    REQUIRE(meshes[0].vertices.size() == 3);
    CHECK(std::abs(meshes[0].vertices[0].position[0] - 11.f) < 1e-4f);
    CHECK(std::abs(meshes[0].vertices[0].position[1] - 5.f) < 1e-4f);
    CHECK(std::abs(meshes[0].vertices[0].position[2] - 0.f) < 1e-4f);
    CHECK(std::abs(meshes[0].vertices[1].position[0] - 12.f) < 1e-4f);
}

TEST_CASE("Untextured WindowGlow panes follow the final city placement", "[synthetic][fx]")
{
    Scratch temp;
    world::ScannedWorldspace w;
    SECTION("Detailed Dragonsreach")
    {
        w.meshes.push_back({"meshes\\architecture\\whiterun\\wrbuildings\\wrcastlemainbuilding01.nif"});
    }
    SECTION("Retained Dragonsreach HD proxy")
    {
        w.meshes.push_back({"meshes\\architecture\\whiterun\\wrbuildings\\wrcastlemainbuilding01_hdlod.nif"});
        CHECK_FALSE(world::IsEligibleDistantFxPath("meshes\\architecture\\whiterun\\wrbuildings\\wrcastlemainbuilding01lod.nif"));
        CHECK_FALSE(world::IsEligibleDistantFxPath("meshes\\architecture\\whiterun\\wrbuildings\\wrcastlebridge01_hdlod.nif"));
    }
    const auto path = temp.path / w.meshes.front().path;
    fs::create_directories(path.parent_path());
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> xyz{{0, 0, 0}, {4, 0, 0}, {0, 4, 0}};
    const std::vector<nifly::Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
    const std::vector<nifly::Triangle> tris{{0, 1, 2}};
    auto add = [&](const char *name, uint16_t blend, std::string texture) {
        auto *shape = file.CreateShapeFromData(name, &xyz, &tris, &uv);
        REQUIRE(shape);
        auto effect = std::make_unique<nifly::BSEffectShaderProperty>();
        effect->shaderFlags1 = nifly::SLSF1_EXTERNAL_EMITTANCE | nifly::SLSF1_ZBUFFER_TEST;
        effect->shaderFlags2 = 0;
        effect->sourceTexture = texture;
        effect->baseColor = {1, 1, 1, 1};
        effect->baseColorScale = 2.5f;
        auto id = shape->ShaderPropertyRef()->index;
        REQUIRE(file.GetHeader().ReplaceBlock(id, std::move(effect)) == id);
        auto alpha = std::make_unique<nifly::NiAlphaProperty>();
        alpha->flags = blend;
        file.AssignAlphaProperty(shape, std::move(alpha));
    };
    add("WindowGlow01", 4109, "");
    add("WindowGlow02", 4109, "textures\\missing.dds");
    add("WindowGlow03", 0, "");
    add("Mist", 4109, "");
    REQUIRE(file.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    WorldFxExtractStats stats;
    auto fx = ExtractWorldFxAssets(w, vfs, 1);
    REQUIRE(fx.materials.size() == 1);
    const auto flags = fx.materials.front().flags;
    CHECK((flags & world::kFxFlagExternalWindow) != 0);
    CHECK((flags & world::kFxFlagAdditive) != 0);
    CHECK((flags & world::kFxFlagLit) == 0);
    CHECK(fx.materials.front().baseColorScale == 2.5f);
    CHECK(fx.textures.empty());
    BindWorldFxInstances(fx, w, stats);
    CHECK(fx.instances.empty());
    w.instances.push_back({0x56ac0});
    w.instances.back().cellX = 6;
    BindWorldFxInstances(fx, w, stats);
    REQUIRE(fx.instances.size() == 1);
    CHECK(fx.instances.front().formId == 0x56ac0);
    CHECK(fx.instances.front().cellX == 6);
    CHECK(stats.windowInstances == 1);
    world::SaveFxCatalog(temp.path / "world.sfx", fx);
    CHECK(world::LoadFxCatalog(temp.path / "world.sfx", 0, 0) == fx);
}

TEST_CASE("Riften additive panes keep authored masks and landmark fires omit solid geometry", "[synthetic][fx]")
{
    Scratch temp;
    world::ScannedWorldspace w;
    w.meshes.push_back({"meshes\\architecture\\riften\\rtwarehouse01.nif"});
    w.meshes.push_back({"meshes\\effects\\fxsolitudelighthouseglow.nif"});
    w.instances.push_back({42});
    w.instances.push_back({43, 0, 1});
    w.instances.back().enableParentFormId = 123;
    fs::create_directories(temp.path / "textures");
    writeDds(temp.path / "textures/window_g.dds", false);
    fs::create_directories(temp.path / "textures/effects");
    writeDds(temp.path / "textures/effects/glowbig.dds", false);
    writeDds(temp.path / "textures/effects/pp_black.dds", false);
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> xyz{{0, 0, 0}, {4, 0, 0}, {0, 4, 0}};
    const std::vector<nifly::Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
    const std::vector<nifly::Triangle> tris{{0, 1, 2}};
    auto add = [&](const char *name, bool lighting, bool external, uint16_t blend, std::string texture) {
        auto *shape = file.CreateShapeFromData(name, &xyz, &tris, &uv);
        REQUIRE(shape);
        const uint32_t flags = nifly::SLSF1_ZBUFFER_TEST | (external ? nifly::SLSF1_EXTERNAL_EMITTANCE : 0u);
        if (lighting) {
            auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(shape));
            REQUIRE(shader);
            shader->SetShaderType(nifly::BSLSP_GLOWMAP);
            shader->shaderFlags1 = flags;
            shader->shaderFlags2 = nifly::SLSF2_GLOW_MAP;
            shader->emissiveMultiple = 2.5f;
            file.SetTextureSlot(shape, texture, 0);
        } else {
            auto shader = std::make_unique<nifly::BSEffectShaderProperty>();
            shader->shaderFlags1 = flags;
            shader->shaderFlags2 = 0;
            shader->sourceTexture = texture;
            shader->baseColor = {1, 1, 1, 1};
            shader->baseColorScale = 1.5f;
            auto id = shape->ShaderPropertyRef()->index;
            REQUIRE(file.GetHeader().ReplaceBlock(id, std::move(shader)) == id);
        }
        auto alpha = std::make_unique<nifly::NiAlphaProperty>();
        alpha->flags = blend;
        file.AssignAlphaProperty(shape, std::move(alpha));
    };
    add("WindowGlow01", false, true, 4109, "textures\\window_g.dds");
    add("WindowGlow02", true, true, 4109, "textures\\window_g.dds");
    add("WindowGlow03", true, true, 4109, "textures\\missing_g.dds");
    add("WindowGlow04", false, true, 4109, "textures\\missing_g.dds");
    add("WindowGlow05", true, true, 0, "textures\\window_g.dds");
    add("BigGlow", false, false, 4109, "textures\\window_g.dds");
    add("OuterHalo", false, false, 4109, "textures\\effects\\glowbig.dds");
    add("LightProxy", false, false, 4109, "textures\\effects\\pp_black.dds");
    add("Cloud", false, false, 4333, "textures\\window_g.dds");
    for (const auto& mesh : w.meshes) {
        const auto path = temp.path / mesh.path;
        fs::create_directories(path.parent_path());
        REQUIRE(file.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
    }
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    auto fx = ExtractWorldFxAssets(w, vfs, 2);
    REQUIRE(fx.assets.size() == 2);
    REQUIRE(fx.assets[0].submeshCount == 2);
    REQUIRE(fx.assets[1].submeshCount == 1);
    REQUIRE(fx.textures.size() == 1);
    REQUIRE(fx.materials.size() == 3);
    for (size_t i = 0; i < fx.materials.size(); ++i) {
        CHECK(fx.materials[i].sourceSlice == 1);
        CHECK((fx.materials[i].flags & world::kFxFlagAdditive) != 0);
        CHECK(bool(fx.materials[i].flags & world::kFxFlagExternalWindow) == (i < 2));
    }
    WorldFxExtractStats stats;
    BindWorldFxInstances(fx, w, stats);
    CHECK(stats.windowInstances == 1);
    CHECK(stats.fireInstances == 1);
    REQUIRE(fx.instances.size() == 2);
    CHECK(fx.instances[1].enableParentFormId == 123);
}

TEST_CASE("Only self-lit cutout lamp wicks with a readable glow mask are added", "[synthetic][fx]")
{
    Scratch temp;
    world::ScannedWorldspace w;
    w.meshes.push_back({"meshes\\clutter\\common\\candlelanternwithcandle01.nif"});
    w.instances.push_back({42});
    const auto path = temp.path / w.meshes.front().path;
    fs::create_directories(path.parent_path());
    fs::create_directories(temp.path / "textures");
    writeDds(temp.path / "textures/candle.dds", false);
    writeDds(temp.path / "textures/candle_g.dds", false);
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> xyz{{0, 0, 0}, {4, 0, 0}, {0, 4, 0}};
    const std::vector<nifly::Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
    const std::vector<nifly::Triangle> tris{{0, 1, 2}};
    const auto add = [&](const char *name, uint16_t flags, std::string mask) {
        auto *shape = file.CreateShapeFromData(name, &xyz, &tris, &uv);
        REQUIRE(shape);
        auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(shape));
        REQUIRE(shader);
        shader->shaderFlags1 = nifly::SLSF1_OWN_EMIT | nifly::SLSF1_ZBUFFER_TEST;
        shader->shaderFlags2 = nifly::SLSF2_ZBUFFER_WRITE;
        shader->emissiveColor = {1.f, .8f, .4f};
        shader->emissiveMultiple = 1.14f;
        std::string diffuse = "textures\\candle.dds";
        file.SetTextureSlot(shape, diffuse, 0);
        file.SetTextureSlot(shape, mask, 2);
        auto alpha = std::make_unique<nifly::NiAlphaProperty>();
        alpha->flags = flags;
        alpha->threshold = 128;
        file.AssignAlphaProperty(shape, std::move(alpha));
    };
    add("Wick", 4844, "textures\\candle_g.dds");
    add("Opaque", 0, "textures\\candle_g.dds");
    add("Missing", 4844, "textures\\missing_g.dds");
    add("NoMask", 4844, "");
    REQUIRE(file.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    auto fx = ExtractWorldFxAssets(w, vfs, 1);
    REQUIRE(fx.materials.size() == 1);
    const auto &mat = fx.materials.front();
    CHECK((mat.flags & world::kFxFlagLampGlow) != 0);
    CHECK((mat.flags & world::kFxFlagAdditive) != 0);
    CHECK((mat.flags & world::kFxFlagGlowMap) != 0);
    CHECK(mat.greyscaleSlice != 0);
    CHECK(mat.alphaThreshold == 128.f / 255.f);
    CHECK_FALSE(world::IsEligibleDistantFxPath("meshes\\clutter\\ruins\\ruinsfloorcandlelampsmoff.nif"));
}

TEST_CASE("Native water surfaces cannot become opaque white geometry", "[synthetic][water]")
{
    Scratch temp;
    const auto path = temp.path / "mixed.nif";
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> positions{{0, 0, 0}, {4, 0, 0}, {0, 4, 0}};
    const std::vector<nifly::Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
    const std::vector<nifly::Triangle> tris{{0, 1, 2}};
    auto *water = file.CreateShapeFromData("Liquid", &positions, &tris, &uv);
    REQUIRE(water);
    REQUIRE(water->ShaderPropertyRef());
    auto &header = file.GetHeader();
    const auto id = water->ShaderPropertyRef()->index;
    REQUIRE(header.ReplaceBlock(id, std::make_unique<nifly::BSWaterShaderProperty>()) == id);
    REQUIRE(dynamic_cast<nifly::BSWaterShaderProperty *>(file.GetShader(water)));
    REQUIRE(file.Save(path) == 0);
    std::vector<RawSubmeshInput> raw;
    std::uint64_t hash{};
    std::string error;
    CHECK_FALSE(LoadNif(path, {}, raw, hash, &error));
    CHECK(raw.empty());
    CHECK(error.ends_with(": No visible supported triangles"));
    auto *bank = file.CreateShapeFromData("Bank", &positions, &tris, &uv);
    REQUIRE(bank);
    REQUIRE(file.Save(path) == 0);
    const bool loaded = LoadNif(path, {}, raw, hash, &error);
    INFO(error);
    REQUIRE(loaded);
    REQUIRE(raw.size() == 1);
    CHECK(raw.front().name == "Bank");
}

TEST_CASE("Skyrim refraction planes cannot paint their distortion textures onto the landscape",
          "[synthetic][nif][refraction]")
{
    Scratch temp;
    const auto path = temp.path / "campfire.nif";
    nifly::NifFile nif;
    nif.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> xyz{{0,0,0}, {4,0,0}, {0,0,8}};
    const std::vector<nifly::Vector2> uv{{0,0}, {1,0}, {0,1}};
    const std::vector<nifly::Triangle> tris{{0,1,2}};
    const auto add = [&](std::string name, uint32_t flags, std::string diffuse) {
        auto *shape = nif.CreateShapeFromData(name, &xyz, &tris, &uv);
        REQUIRE(shape);
        auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(nif.GetShader(shape));
        REQUIRE(shader);
        shader->shaderFlags1 = flags;
        shader->shaderFlags2 = nifly::SLSF2_ZBUFFER_WRITE;
        shader->emissiveColor = {0, 0, 0};
        shader->alpha = 1.f;
        nif.SetTextureSlot(shape, diffuse, 0);
    };
    add("Heat", 0x82418309u, "textures\\effects\\vaportilenormal_n.dds");
    add("Ripple", nifly::SLSF1_REFRACTION, "textures\\water\\ripples.dds");
    add("TempRefract", nifly::SLSF1_TEMP_REFRACTION, "textures\\water\\temp.dds");
    const auto save = [&] { REQUIRE(nif.Save(path, {.optimize = false, .sortBlocks = false}) == 0); };
    save();
    std::vector<RawSubmeshInput> raw;
    uint64_t hash{};
    std::string error;
    CHECK_FALSE(LoadNif(path, {.skipAlphaBlendedOnly = false}, raw, hash, &error));
    CHECK(error.ends_with(": No visible supported triangles"));
    // Real step and column materials also set FIRE_REFRACTION by itself.
    add("Step", 0x82410381u, "textures\\steps.dds");
    add("Log", nifly::SLSF1_ZBUFFER_TEST, "textures\\logs.dds");
    save();
    REQUIRE(LoadNif(path, {}, raw, hash, &error));
    REQUIRE(raw.size() == 2);
    CHECK(raw[0].name == "Step");
    CHECK(raw[1].name == "Log");
    const std::vector<AlternateTexture> swaps{{4, "Log", "textures\\new.dds", "textures\\new_n.dds"}};
    REQUIRE(LoadNif(path, {.alternateTextures = swaps, .landscapeAlternates = true}, raw, hash, &error));
    REQUIRE(raw.size() == 2);
    CHECK(raw[1].material.diffusePath == "textures\\new.dds");
    CHECK_FALSE(LoadNif(path, {.requireRigidShell = true}, raw, hash, &error));
}

TEST_CASE("BSLightingShaderProperty gates specularStrength by SLSF1_SPECULAR without altering authored alpha test",
          "[synthetic][nif][shader-flags]")
{
    Scratch temp;
    const auto path = temp.path / "flags.nif";
    nifly::NifFile nif;
    nif.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> xyz{{0,0,0}, {4,0,0}, {0,0,8}};
    const std::vector<nifly::Vector2> uv{{0,0}, {1,0}, {0,1}};
    const std::vector<nifly::Triangle> tris{{0,1,2}};
    const auto addShape = [&](std::string name, uint32_t f1, float spec, float alphaVal, uint8_t threshold) {
        auto *shape = nif.CreateShapeFromData(name, &xyz, &tris, &uv);
        REQUIRE(shape);
        auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(nif.GetShader(shape));
        REQUIRE(shader);
        shader->shaderFlags1 = f1;
        shader->shaderFlags2 = nifly::SLSF2_ZBUFFER_WRITE;
        shader->specularStrength = spec;
        shader->alpha = alphaVal;
        auto a = std::make_unique<nifly::NiAlphaProperty>();
        a->flags = 1u << 9; // alpha test enabled
        a->threshold = threshold;
        nif.AssignAlphaProperty(shape, std::move(a));
        std::string diffuse = "textures\\test.dds";
        nif.SetTextureSlot(shape, diffuse, 0);
    };
    addShape("SpecOnFull", nifly::SLSF1_ZBUFFER_TEST | nifly::SLSF1_SPECULAR, 1.5f, 1.0f, 128);
    addShape("SpecOffFade", nifly::SLSF1_ZBUFFER_TEST, 1.5f, 0.5f, 127);
    REQUIRE(nif.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
    std::vector<RawSubmeshInput> raw;
    uint64_t hash{};
    std::string error;
    REQUIRE(LoadNif(path, {}, raw, hash, &error));
    REQUIRE(raw.size() == 2);
    CHECK(raw[0].name == "SpecOnFull");
    CHECK(raw[0].material.specularStrength == 1.5f);
    CHECK(raw[0].material.alphaThreshold == 128.f / 255.f);
    CHECK(raw[0].material.baseColor[3] == 1.0f);
    CHECK(raw[1].name == "SpecOffFade");
    CHECK(raw[1].material.specularStrength == 0.0f);
    CHECK(raw[1].material.alphaThreshold == 127.f / 255.f);
    CHECK(raw[1].material.baseColor[3] == 0.5f);
}

TEST_CASE("NifLoader extracts rigid cyclic spins from NiTransformController and NiControllerManager while rejecting doors and sways",
          "[synthetic][nif][spin]")
{
    Scratch temp;
    constexpr float kTwoPi = 6.28318530717958647692f;
    const std::vector<nifly::Vector3> xyz{{0, 0, 0}, {10, 0, 0}, {0, 0, 10}};
    const std::vector<nifly::Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
    const std::vector<nifly::Triangle> tris{{0, 1, 2}};

    auto makeTriShape = [&](nifly::NifFile &nif, std::string name, nifly::NiNode *parent) {
        auto *shape = nif.CreateShapeFromData(name, &xyz, &tris, &uv);
        REQUIRE(shape);
        std::string diffuse = "textures\\test.dds";
        nif.SetTextureSlot(shape, diffuse, 0);
        if (parent && parent != nif.GetRootNode())
        {
            auto &hdr = nif.GetHeader();
            const uint32_t sid = hdr.GetBlockID(shape);
            auto &rootKids = nif.GetRootNode()->childRefs;
            for (uint32_t idx = 0; idx < rootKids.GetSize(); ++idx)
            {
                if (rootKids.GetBlockRef(idx) == sid)
                {
                    rootKids.RemoveBlockRef(idx);
                    break;
                }
            }
            parent->childRefs.AddBlockRef(sid);
        }
        return shape;
    };

    // 1. Mixed static tower + spinning blades child node via direct NiTransformController (XYZ_ROTATION_KEY).
    {
        nifly::NifFile nif;
        nif.Create(nifly::NiVersion::getSSE());
        auto &hdr = nif.GetHeader();
        makeTriShape(nif, "Tower", nif.GetRootNode());

        auto spinNode = std::make_unique<nifly::NiNode>();
        spinNode->name.get() = "FanPivot";
        spinNode->transform.translation = {12.f, 24.f, 36.f};
        auto *spinNodePtr = spinNode.get();
        const uint32_t spinNodeId = hdr.AddBlock(std::move(spinNode));
        nif.GetRootNode()->childRefs.AddBlockRef(spinNodeId);
        makeTriShape(nif, "Blades", spinNodePtr);

        auto data = std::make_unique<nifly::NiTransformData>();
        data->rotationType = nifly::XYZ_ROTATION_KEY;
        data->yRotations.SetInterpolationType(nifly::LINEAR_KEY);
        nifly::NiAnimationKey<float> k0, k1;
        k0.type = k1.type = nifly::LINEAR_KEY;
        k0.time = 0.f; k0.value = 0.f;
        k1.time = 4.f; k1.value = kTwoPi;
        data->yRotations.AddKey(k0);
        data->yRotations.AddKey(k1);
        const uint32_t dataId = hdr.AddBlock(std::move(data));

        auto interp = std::make_unique<nifly::NiTransformInterpolator>();
        interp->dataRef.index = dataId;
        const uint32_t interpId = hdr.AddBlock(std::move(interp));

        auto ctrl = std::make_unique<nifly::NiTransformController>();
        ctrl->flags = 0x0008u; // active + CYCLE_LOOP
        ctrl->frequency = 1.f;
        ctrl->phase = 0.f;
        ctrl->interpolatorRef.index = interpId;
        ctrl->targetRef.index = spinNodeId;
        const uint32_t ctrlId = hdr.AddBlock(std::move(ctrl));
        spinNodePtr->controllerRef.index = ctrlId;

        const auto path = temp.path / "mixed_windmill.nif";
        REQUIRE(nif.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
        std::vector<RawSubmeshInput> subs;
        std::vector<RigidSpin> spins;
        uint64_t hash{};
        std::string err;
        REQUIRE(LoadNif(path, {.outSubmeshSpins = &spins}, subs, hash, &err));
        REQUIRE(subs.size() == 2u);
        REQUIRE(spins.size() == 2u);
        CHECK_FALSE(spins[0].Active());
        REQUIRE(spins[1].Active());
        CHECK(std::abs(spins[1].pivot[0] - 12.f) < 1e-3f);
        CHECK(std::abs(spins[1].pivot[1] - 24.f) < 1e-3f);
        CHECK(std::abs(spins[1].pivot[2] - 36.f) < 1e-3f);
        CHECK(std::abs(spins[1].axis[1] - 1.f) < 1e-3f);
        CHECK(std::abs(spins[1].omega - (kTwoPi / 4.f)) < 1e-3f);

        // Use the same NIF to exercise the private animation index. An empty VFS
        // proves that a hit needs no second load of the already verified mesh.
        world::VirtualFileSystem files, empty;
        files.MountLooseRoot(temp.path);
        SwldWorldData scene;
        scene.worldspaceFormId = 0x3c;
        scene.loadOrderHash = 42;
        scene.meshes = {{"mixed_windmill.nif", world::FormType::Static}};
        WorldCookManifest manifest;
        auto &mesh = manifest.meshes.emplace_back();
        mesh.status = CookStatus::Cooked;
        mesh.sourceHash = hash;
        mesh.submeshCount = 2;
        mesh.recipe = 19;
        mesh.animated = true;
        const auto fresh = ExtractWorldAnimations(scene, files, manifest, 1, {}, temp.path);
        REQUIRE(fresh.parts.size() == 1);
        REQUIRE(fresh.parts.front().submeshMask == 2);
        const auto file = temp.path / "world.sani";
        world::SaveAnimationCatalog(file, fresh);
        mesh.status = CookStatus::CacheHit;
        const auto cached = [&] { return ExtractWorldAnimations(scene, empty, manifest, 2, temp.path); };
        CHECK(cached() == fresh);
        ++mesh.sourceHash;
        CHECK(cached().parts.empty());
        --mesh.sourceHash;
        ++mesh.recipe;
        CHECK(cached().parts.empty());
        --mesh.recipe;
        ++mesh.submeshCount;
        CHECK(cached().parts.empty());
        --mesh.submeshCount;
        ++scene.loadOrderHash;
        CHECK(cached().parts.empty());
        --scene.loadOrderHash;
        CHECK(cached() == fresh);
        auto altered = fresh;
        altered.parts.front().spin.phase += .25f;
        world::SaveAnimationCatalog(file, altered);
        CHECK(cached().parts.empty());
        CHECK(ExtractWorldAnimations(scene, files, manifest, 1, temp.path) == fresh);
        world::SaveAnimationCatalog(file, fresh);
        fs::resize_file(temp.path / "animation.sidx", 7);
        CHECK(cached().parts.empty());
        CHECK(ExtractWorldAnimations(scene, files, manifest, 1, temp.path) == fresh);

        // A second candidate lost its transform data between the geometry and
        // animation passes. The valid first spin must not make this partial scan reusable.
        Scratch changed;
        std::ofstream(temp.path / "changed.nif", std::ios::binary) << "changed";
        world::VirtualFileSystem replaced;
        replaced.MountLooseRoot(temp.path);
        scene.meshes.push_back({"changed.nif", world::FormType::Static});
        manifest.meshes.push_back(mesh);
        for (const bool known : {true, false})
        {
            if (!known) manifest.meshes.back().animated.reset();
            CHECK(ExtractWorldAnimations(scene, replaced, manifest, 2, {}, changed.path) == fresh);
            CHECK_FALSE(fs::exists(changed.path / "animation.sidx"));
        }
    }

    // 2. Standalone spinning fan via NiControllerManager -> single NiControllerSequence + quaternion keys.
    {
        nifly::NifFile nif;
        nif.Create(nifly::NiVersion::getSSE());
        auto &hdr = nif.GetHeader();
        auto fanNode = std::make_unique<nifly::NiNode>();
        fanNode->name.get() = "FanHub";
        auto *fanPtr = fanNode.get();
        const uint32_t fanId = hdr.AddBlock(std::move(fanNode));
        nif.GetRootNode()->childRefs.AddBlockRef(fanId);
        makeTriShape(nif, "FanMesh", fanPtr);

        auto data = std::make_unique<nifly::NiTransformData>();
        data->rotationType = nifly::LINEAR_KEY;
        for (int i = 0; i <= 4; ++i)
        {
            const float a = static_cast<float>(i) * (kTwoPi / 4.f);
            nifly::NiAnimationKey<nifly::Quaternion> qk;
            qk.type = nifly::LINEAR_KEY;
            qk.time = static_cast<float>(i) * 1.25f; // 5.0 s per revolution
            qk.value = nifly::Quaternion(std::cos(0.5f * a), 0.f, 0.f, std::sin(0.5f * a));
            data->quaternionKeys.push_back(qk);
        }
        const uint32_t dataId = hdr.AddBlock(std::move(data));

        auto interp = std::make_unique<nifly::NiTransformInterpolator>();
        interp->dataRef.index = dataId;
        const uint32_t interpId = hdr.AddBlock(std::move(interp));

        auto seq = std::make_unique<nifly::NiControllerSequence>();
        seq->name.get() = "Spin";
        seq->cycleType = nifly::CYCLE_LOOP;
        seq->frequency = 1.f;
        nifly::ControllerLink link;
        link.nodeName.get() = "FanHub";
        link.interpolatorRef.index = interpId;
        seq->controlledBlocks.push_back(link);
        const uint32_t seqId = hdr.AddBlock(std::move(seq));

        auto mgr = std::make_unique<nifly::NiControllerManager>();
        mgr->controllerSequenceRefs.AddBlockRef(seqId);
        const uint32_t mgrId = hdr.AddBlock(std::move(mgr));
        nif.GetRootNode()->controllerRef.index = mgrId;

        const auto path = temp.path / "quat_fan.nif";
        REQUIRE(nif.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
        std::vector<RawSubmeshInput> subs;
        std::vector<RigidSpin> spins;
        uint64_t hash{};
        std::string err;
        REQUIRE(LoadNif(path, {.outSubmeshSpins = &spins}, subs, hash, &err));
        REQUIRE(subs.size() == 1u);
        REQUIRE(spins.size() == 1u);
        REQUIRE(spins[0].Active());
        CHECK(std::abs(spins[0].axis[2] - 1.f) < 1e-3f);
        CHECK(std::abs(spins[0].omega - (kTwoPi / 5.f)) < 1e-3f);
    }

    // 3. Reject non-full-revolution door swings (90 deg, CYCLE_CLAMP) and pendulum sways.
    {
        nifly::NifFile nif;
        nif.Create(nifly::NiVersion::getSSE());
        auto &hdr = nif.GetHeader();
        auto *shape = makeTriShape(nif, "Door", nif.GetRootNode());
        const uint32_t shapeId = hdr.GetBlockID(shape);

        auto data = std::make_unique<nifly::NiTransformData>();
        data->rotationType = nifly::XYZ_ROTATION_KEY;
        data->zRotations.SetInterpolationType(nifly::LINEAR_KEY);
        nifly::NiAnimationKey<float> k0, k1, k2;
        k0.type = k1.type = k2.type = nifly::LINEAR_KEY;
        k0.time = 0.f; k0.value = 0.f;
        k1.time = 1.f; k1.value = 0.5f;
        k2.time = 2.f; k2.value = 0.f; // sway back
        data->zRotations.AddKey(k0);
        data->zRotations.AddKey(k1);
        data->zRotations.AddKey(k2);
        const uint32_t dataId = hdr.AddBlock(std::move(data));

        auto interp = std::make_unique<nifly::NiTransformInterpolator>();
        interp->dataRef.index = dataId;
        const uint32_t interpId = hdr.AddBlock(std::move(interp));

        auto ctrl = std::make_unique<nifly::NiTransformController>();
        ctrl->flags = 0x0008u;
        ctrl->interpolatorRef.index = interpId;
        ctrl->targetRef.index = shapeId;
        shape->controllerRef.index = hdr.AddBlock(std::move(ctrl));

        const auto path = temp.path / "sway.nif";
        REQUIRE(nif.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
        std::vector<RawSubmeshInput> subs;
        std::vector<RigidSpin> spins;
        uint64_t hash{};
        REQUIRE(LoadNif(path, {.outSubmeshSpins = &spins}, subs, hash));
        REQUIRE(spins.size() == 1u);
        CHECK_FALSE(spins[0].Active());
    }
}

TEST_CASE("Real Skyrim stock windmill and waterwheel NIFs extract accurate rigid spins", "[corpus][nif][spin]")
{
    const fs::path dataDir = R"(D:\Lorerim\Stock Game\Data)";
    if (!fs::exists(dataDir / "Skyrim - Meshes0.bsa"))
        SKIP("Stock Skyrim mesh BSAs unavailable");
    world::VirtualFileSystem vfs;
    MountStockData(vfs, dataDir, false);

    struct SpinCheck { size_t active{}, total{}; RigidSpin sample{}; float axialExtent{}, radialExtent{}; };
    auto inspect = [&](const char *relPath) -> SpinCheck {
        std::vector<uint8_t> bytes;
        REQUIRE(vfs.ReadFile(relPath, bytes));
        std::vector<RawSubmeshInput> subs;
        std::vector<RigidSpin> spins;
        uint64_t hash{};
        std::string err;
        REQUIRE(LoadNifFromMemory(bytes, relPath, {.outSubmeshSpins = &spins}, subs, hash, &err));
        REQUIRE(spins.size() == subs.size());
        SpinCheck out{};
        out.total = spins.size();
        float axLo = FLT_MAX, axHi = -FLT_MAX, radMax = 0.f;
        for (size_t i = 0; i < spins.size(); ++i)
        {
            const auto &sp = spins[i];
            if (sp.Active())
            {
                if (!out.active) out.sample = sp;
                ++out.active;
                for (const auto &v : subs[i].vertices)
                {
                    const float dx = v.position[0] - out.sample.pivot[0];
                    const float dy = v.position[1] - out.sample.pivot[1];
                    const float dz = v.position[2] - out.sample.pivot[2];
                    const float proj = dx * out.sample.axis[0] + dy * out.sample.axis[1] + dz * out.sample.axis[2];
                    axLo = std::min(axLo, proj);
                    axHi = std::max(axHi, proj);
                    const float rx = dx - proj * out.sample.axis[0];
                    const float ry = dy - proj * out.sample.axis[1];
                    const float rz = dz - proj * out.sample.axis[2];
                    radMax = std::max(radMax, std::sqrt(rx * rx + ry * ry + rz * rz));
                }
            }
        }
        if (out.active)
        {
            out.axialExtent = axHi - axLo;
            out.radialExtent = 2.f * radMax;
        }
        std::cout << "[spin-corpus] " << relPath << ": spinning=" << out.active << "/" << out.total
                  << " pivot=(" << out.sample.pivot[0] << "," << out.sample.pivot[1] << "," << out.sample.pivot[2]
                  << ") axis=(" << out.sample.axis[0] << "," << out.sample.axis[1] << "," << out.sample.axis[2]
                  << ") omega=" << out.sample.omega
                  << " axial=" << out.axialExtent << " diam=" << out.radialExtent << "\n";
        return out;
    };

    const auto fan = inspect("meshes\\architecture\\farmhouse\\farmhousewindmill\\farmhousewindmillfan.nif");
    CHECK(fan.active > 0u);
    CHECK(fan.active == fan.total);
    CHECK(std::abs(fan.sample.axis[2]) < 1e-3f);          // Horizontal axle (not a helicopter!)
    CHECK(fan.axialExtent < 0.25f * fan.radialExtent);    // Thin along axle, wide across blades

    const auto ww1 = inspect("meshes\\architecture\\farmhouse\\lumbermill01waterwheel01.nif");
    CHECK(ww1.active > 0u);
    CHECK(std::abs(ww1.sample.axis[2]) < 1e-3f);          // Horizontal waterwheel axle
    CHECK(ww1.axialExtent < ww1.radialExtent);

    const auto ww2 = inspect("meshes\\architecture\\farmhouse\\lumbermill01waterwheel02.nif");
    CHECK(ww2.active > 0u);
    CHECK(std::abs(ww2.sample.axis[2]) < 1e-3f);
    CHECK(ww2.sample.omega * ww1.sample.omega < 0.f);     // Wheel 01 and 02 spin opposite directions

    const auto solWw = inspect("meshes\\architecture\\solitude\\farms\\ssawwaterwheel.nif");
    CHECK(solWw.active > 0u);
    CHECK(std::abs(solWw.sample.axis[2]) < 1e-3f);
    CHECK(solWw.axialExtent < solWw.radialExtent);

    const auto solMill = inspect("meshes\\architecture\\solitude\\swindmill.nif");
    CHECK(solMill.active > 0u);
    CHECK(solMill.active < solMill.total);                // Mixed static stone tower + spinning blades!
    CHECK(std::abs(solMill.sample.axis[2]) < 1e-3f);      // Horizontal diagonal shaft out of tower
    CHECK(solMill.axialExtent < 0.25f * solMill.radialExtent);

    const auto wrMill = inspect("meshes\\architecture\\whiterun\\wrbuildings\\wrfarmhousewindmill.nif");
    CHECK(wrMill.active == 0u); // Static tower only (fan is a separate MSTT placement).
}

TEST_CASE("Small fixed panes with an external glow map survive simplification", "[synthetic][nif][panes]")
{
    Scratch temp;
    const auto path = temp.path / "panes.nif";
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const auto add = [&](std::string name, unsigned panes) {
        std::vector<nifly::Vector3> xyz;
        std::vector<nifly::Vector2> uv;
        std::vector<nifly::Triangle> tris;
        for (unsigned i = 0; i < panes; ++i)
        {
            const float x = 8.f * (i % 9), z = 8.f * (i / 9);
            const auto start = uint16_t(xyz.size());
            xyz.insert(xyz.end(), {{x,0,z}, {x+4,0,z}, {x+4,0,z+4}, {x,0,z+4}, {x+2,0,z+2}});
            uv.insert(uv.end(), {{0,0}, {1,0}, {1,1}, {0,1}, {.5f,.5f}});
            for (unsigned j = 0; j < 4; ++j)
                tris.push_back({uint16_t(start+j), uint16_t(start+(j+1)%4), uint16_t(start+4)});
        }
        auto *shape = file.CreateShapeFromData(name, &xyz, &tris, &uv);
        REQUIRE(shape);
        auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(shape));
        REQUIRE(shader);
        shader->SetShaderType(nifly::BSLSP_GLOWMAP);
        shader->shaderFlags1 = nifly::SLSF1_ZBUFFER_TEST | nifly::SLSF1_EXTERNAL_EMITTANCE;
        shader->shaderFlags2 = nifly::SLSF2_ZBUFFER_WRITE | nifly::SLSF2_GLOW_MAP;
        shader->alpha = 1.f;
        shader->emissiveMultiple = 3.f;
        shader->emissiveColor = {1, 1, 1};
        std::string diffuse = "textures\\pane.dds", mask = "textures\\pane_m.dds";
        file.SetTextureSlot(shape, diffuse, 0);
        if (name != "NoMask")
            file.SetTextureSlot(shape, mask, 2);
        if (name == "Cutout")
        {
            auto alpha = std::make_unique<nifly::NiAlphaProperty>();
            alpha->flags = 1u << 9;
            file.AssignAlphaProperty(shape, std::move(alpha));
        }
        if (name == "SelfLit") shader->shaderFlags1 &= ~nifly::SLSF1_EXTERNAL_EMITTANCE;
        if (name == "Faint") shader->alpha = .5f;
        if (name == "Decal") shader->shaderFlags2 &= ~nifly::SLSF2_ZBUFFER_WRITE;
        if (name == "Unlit") shader->emissiveMultiple = 0;
    };
    add("Inn", 36);
    add("Limit", 64);
    add("Facade", 65);
    for (auto name : {"SelfLit", "NoMask", "Cutout", "Faint", "Decal", "Unlit"})
        add(name, 36);
    REQUIRE(file.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
    std::vector<RawSubmeshInput> raw;
    uint64_t hash{};
    std::string error;
    REQUIRE(LoadNif(path, {}, raw, hash, &error));
    REQUIRE(raw.size() == 9);
    for (const auto &shape : raw)
    {
        CAPTURE(shape.name);
        const bool external = shape.name == "Inn" || shape.name == "Limit" || shape.name == "Facade";
        CHECK(bool(shape.material.flags & kMaterialFlagExternalGlow) == external);
        CHECK((shape.material.flags & kMaterialFlagEmissive) != 0);
        SnanAsset asset;
        REQUIRE(BuildSnanAsset({shape}, {}, asset, &error));
        REQUIRE(asset.submeshes.size() == 1);
        if (shape.name == "Inn" || shape.name == "Limit")
        {
            CHECK(asset.submeshes[0].levelCount == 1);
            CHECK(asset.packedTriangles.size() == shape.indices.size() / 3);
        }
        else
            CHECK(asset.submeshes[0].levelCount > 1);
    }
}

TEST_CASE("Landscape MODS retain the original ordinals across filtered shapes", "[synthetic][mods][landscape]")
{
    Scratch temp;
    const auto path = temp.path / "bank.nif";
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> positions{{0, 0, 0}, {4, 0, 0}, {0, 4, 0}};
    const std::vector<nifly::Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
    const std::vector<nifly::Triangle> tris{{0, 1, 2}};
    const auto add = [&](const char *name, uint16_t alpha, bool hidden = false) {
        auto *shape = file.CreateShapeFromData(name, &positions, &tris, &uv);
        REQUIRE(shape);
        if (hidden) shape->flags |= 1u;
        auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(shape));
        REQUIRE(shader);
        shader->SetShaderType(nifly::BSLSP_ENVMAP);
        shader->shaderFlags1 = nifly::SLSF1_ZBUFFER_TEST | nifly::SLSF1_ENVIRONMENT_MAPPING |
                               nifly::SLSF1_VERTEX_ALPHA | nifly::SLSF1_REMAPPABLE_TEXTURES;
        shader->shaderFlags2 = nifly::SLSF2_ZBUFFER_WRITE | nifly::SLSF2_VERTEX_COLORS;
        shader->alpha = 1.f;
        shader->emissiveColor = {0, 0, 0};
        std::string original = "textures\\original.dds";
        file.SetTextureSlot(shape, original, 0);
        if (alpha)
        {
            auto a = std::make_unique<nifly::NiAlphaProperty>();
            a->flags = alpha;
            a->threshold = 28;
            file.AssignAlphaProperty(shape, std::move(a));
        }
    };
    add("Bank", 0);
    add("Blend", 4333);
    add("Hidden", 0, true);
    add("Field:2", 0);
    add("Roots", 4844);
    const auto save = [&] { REQUIRE(file.Save(path, {.optimize = false, .sortBlocks = false}) == 0); };
    save();
    const std::vector<AlternateTexture> full{
        {1, "Blend", "textures\\overlay.dds", "textures\\overlay_n.dds", {}, {}},
        {3, "Field:2", "textures\\field.dds", "textures\\field_n.dds", "textures\\m.dds", "textures\\e.dds"}};
    std::vector<RawSubmeshInput> plain, raw;
    uint64_t expected{}, hash{};
    REQUIRE(LoadNif(path, {}, plain, expected));
    REQUIRE(plain.size() == 3);
    auto swaps = full;
    std::string error;
    const auto load = [&](bool landscape = true, bool filter = true) {
        return LoadNif(path, {.skipHidden = filter, .skipAlphaBlendedOnly = filter,
                              .alternateTextures = swaps, .landscapeAlternates = landscape}, raw, hash, &error);
    };
    const bool loaded = load();
    INFO(error);
    REQUIRE(loaded);
    CHECK(hash == expected);
    REQUIRE(raw.size() == plain.size());
    for (size_t i = 0; i < raw.size(); ++i)
    {
        CHECK(raw[i].name == plain[i].name);
        CHECK(raw[i].indices == plain[i].indices);
        REQUIRE(raw[i].vertices.size() == plain[i].vertices.size());
        for (size_t j = 0; j < raw[i].vertices.size(); ++j)
        {
            CHECK(raw[i].vertices[j].position == plain[i].vertices[j].position);
            CHECK(raw[i].vertices[j].uv == plain[i].vertices[j].uv);
            CHECK(raw[i].vertices[j].color == plain[i].vertices[j].color);
        }
        CHECK(raw[i].material.flags == plain[i].material.flags);
        if (i != 1) CHECK(raw[i].material.diffusePath == plain[i].material.diffusePath);
    }
    REQUIRE(raw[1].name == "Field:2");
    CHECK(raw[1].material.diffusePath == full[1].diffuse);
    CHECK(raw[1].material.normalPath == full[1].normal);
    CHECK(raw[1].material.maskOrGlowPath == full[1].mask);
    CHECK(raw[1].material.envMapPath == full[1].environment);

    SECTION("The landscape table maps filtered indices without duplicating geometry")
    {
        const std::string source = "meshes\\landscape\\bank.nif";
        fs::create_directories((temp.path / source).parent_path());
        fs::copy_file(path, temp.path / source);
        fs::create_directories(temp.path / "textures");
        for (const auto &dds : {full[1].diffuse, full[1].normal, full[1].mask, full[1].environment,
                                std::string("textures\\bank.dds"), std::string("textures\\bank_n.dds")})
            writeDds(temp.path / dds, true);
        world::VirtualFileSystem vfs;
        vfs.MountLooseRoot(temp.path);
        SwldWorldData scene;
        scene.loadOrderHash = 0x1a2b3c4d;
        scene.worldspaceFormId = 60;
        scene.meshes = {{source}};
        scene.instances = {{0x801, 0x111, 0, 60}, {0x802, 0xfe123890, 0, 60}, {0x803, 0xfe123890, 0, 60}};
        auto &base = scene.bases.emplace_back();
        base.formId = 0xfe123890;
        base.path = source;
        base.alternateTextures = full;
        base.alternateTextures.insert(base.alternateTextures.begin(),
            {0, "Bank", "textures\\bank.dds", "textures\\bank_n.dds", full[1].mask, full[1].environment});
        const auto originals = scene.instances;
        const auto plan = PrepareLandscapeTextures(scene, vfs);
        REQUIRE(plan.size() == 2);
        CHECK(scene.meshes.size() == 1);
        CHECK(scene.alternateMeshes.empty());
        CHECK(plan[0].slot == 0);
        CHECK(plan[1].slot == 1);
        CHECK(plan[1].materialCount == 3);
        CHECK(plan[1].sourceHash == expected);
        CHECK(plan[1].diffuse == full[1].diffuse);
        // One NIF can be used with independent substitutions. Reject the middle
        // base after its first swap without changing the material on either side.
        auto variants = scene;
        auto rejected = base;
        rejected.formId = 0x111;
        rejected.alternateTextures.back().shape = "WrongName";
        variants.bases.push_back(rejected);
        auto other = base;
        other.formId = 0x112;
        other.alternateTextures.back().diffuse = "textures\\bank.dds";
        variants.bases.push_back(other);
        variants.instances.push_back({0x804, other.formId, 0, 60});
        LandscapeReport report;
        const auto together = PrepareLandscapeTextures(variants, vfs, &report);
        REQUIRE(together.size() == 4);
        REQUIRE(report.rejected.size() == 1);
        CHECK(report.rejected.at("shape name or ordinal") == 1);
        CHECK(together[0].baseFormId == other.formId);
        CHECK(together[1].diffuse == other.alternateTextures.back().diffuse);
        CHECK(together[1].sourceHash == expected);
        CHECK(together[2] == plan[0]);
        CHECK(together[3] == plan[1]);
        base.directionalMaterial = 1;
        CHECK(PrepareLandscapeTextures(scene, vfs).empty());
        scene.snow = {{base.formId + 1, 60.f, .85f}};
        CHECK(PrepareLandscapeTextures(scene, vfs).empty());
        scene.snow.front().baseFormId = base.formId;
        CHECK(PrepareLandscapeTextures(scene, vfs).size() == plan.size());
        scene.snow.clear();
        base.directionalMaterial = 0;
        base.alternateTextures.back().normal = "textures\\missing.dds";
        CHECK(PrepareLandscapeTextures(scene, vfs).empty());
        WorldCookManifest manifest;
        REQUIRE(CookWorld(scene, vfs, temp.path / "cache", {}, manifest).cooked == 1);
        REQUIRE(manifest.meshes[0].sourceHash == expected);
        SnanTextureAtlas diffuse, normal;
        diffuse.paths = {"", "textures\\original.dds", full[1].diffuse};
        AppendLandscapePaths(diffuse.paths, plan, true);
        CHECK(diffuse.paths == std::vector<std::string>{"", "textures\\original.dds", full[1].diffuse, "textures\\bank.dds"});
        normal.kind = AtlasKind::Normal;
        normal.paths = {"", full[1].normal};
        auto resolved = plan;
        CHECK(ResolveLandscapeTextures(resolved, scene, manifest, diffuse, normal) == 0);
        CHECK(resolved.empty());
        AppendLandscapePaths(normal.paths, plan, false);
        resolved = plan;
        CHECK(ResolveLandscapeTextures(resolved, scene, manifest, diffuse, normal) == 2);
        CHECK(resolved == plan);
        CHECK(scene.instances == originals);
        const auto table = temp.path / "world.smtl";
        SaveLandscapeTextures(table, resolved, scene, manifest);
        const auto readTable = [&] { return LoadLandscapeTextures(table, scene, manifest); };
        CHECK(readTable() == plan);
        scene.loadOrderHash++;
        CHECK_THROWS(readTable());
        scene.loadOrderHash--;
        scene.instances.back().type = world::FormType::Tree;
        CHECK_THROWS(readTable());
        scene.instances = originals;
        manifest.meshes[0].sourceHash++;
        CHECK_THROWS(readTable());
        manifest.meshes[0].sourceHash--;
        resolved[1].slot = 0;
        CHECK_THROWS(SaveLandscapeTextures(table, resolved, scene, manifest));
        resolved[1].slot = 3;
        CHECK_THROWS(SaveLandscapeTextures(table, resolved, scene, manifest));
        resolved = plan;
        resolved[1].normal[271] = 'x';
        CHECK_THROWS(SaveLandscapeTextures(table, resolved, scene, manifest));
        CHECK(readTable() == plan);
        std::fstream bad(table, std::ios::binary | std::ios::in | std::ios::out);
        bad.seekp(-1, std::ios::end);
        bad.put('1');
        bad.close();
        CHECK_THROWS(readTable());
        fs::resize_file(table, 30);
        CHECK_THROWS(readTable());
        SaveLandscapeTextures(table, {}, scene, manifest);
        CHECK(readTable().empty());
        uint32_t color = 1;
        CHECK(LoadLandscapeTextures(table, scene, manifest, &color).empty());
        CHECK(color == 0u);
        CHECK_THROWS(SaveLandscapeTextures(table, plan, scene, manifest, 0xff112233u));
        scene.snow = {{0x810, 60.f, .85f}};
        CHECK_THROWS(SaveLandscapeTextures(table, plan, scene, manifest, 0x00112233u));
        SaveLandscapeTextures(table, plan, scene, manifest, 0xff112233u);
        CHECK(LoadLandscapeTextures(table, scene, manifest, &color) == plan);
        CHECK(color == 0xff112233u);
        CHECK(readTable() == plan);
        std::fstream corruptColor(table, std::ios::in | std::ios::out | std::ios::binary);
        corruptColor.seekp(32);
        corruptColor.put(char(0x35));
        corruptColor.close();
        CHECK_THROWS(readTable());
    }

    CHECK_FALSE(load(false));              // Default policy still requires the unfiltered scene.
    CHECK_FALSE(load(true, false));        // A retained blended target is unsupported.
    swaps = {full[1]};
    CHECK_FALSE(load(false, false));       // Vertex alpha remains outside the city allowlist.
    CHECK(load());                         // A filtered shape need not have a swap.
    swaps[0].index = 1;
    CHECK_FALSE(load());                   // Post-filter index.
    swaps = {full[0]};
    CHECK_FALSE(load());                   // All alternate targets were filtered.
    swaps = full;
    swaps[0].shape = "blend";
    CHECK_FALSE(load());                   // Omitted targets still require exact names.
    swaps = {full[1], full[0]};
    CHECK_FALSE(load());                   // Unsorted even if one target was omitted.
    swaps = {full[1], full[1]};
    CHECK_FALSE(load());
    swaps = full;
    swaps[1].index = 4;
    swaps[1].shape = "Roots";
    REQUIRE(load());                       // A tested skirt keeps its own cutout.
    CHECK(raw[2].material.flags == plain[2].material.flags);
    CHECK(raw[2].material.alphaThreshold == plain[2].material.alphaThreshold);
    CHECK((raw[2].material.flags & kMaterialFlagAlphaTest) != 0);
    CHECK_FALSE(load(false));              // The city contract is unchanged.
    {
        auto *bank = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(file.GetShapes()[0]));
        REQUIRE(bank);
        const auto flags = bank->shaderFlags1;
        bank->SetShaderType(nifly::BSLSP_PARALLAX);
        bank->shaderFlags1 = nifly::SLSF1_ZBUFFER_TEST | nifly::SLSF1_PARALLAX;
        save();
        swaps = {{0, "Bank", "textures\\dirt.dds", "textures\\dirt_n.dds"}};
        REQUIRE(load());                   // Parallax rock. The height map is never cooked.
        CHECK(raw[0].material.diffusePath == "textures\\dirt.dds");
        CHECK_FALSE(load(false, false));
        bank->SetShaderType(nifly::BSLSP_ENVMAP);
        bank->shaderFlags1 = flags;
        save();
    }
    swaps = full;
    auto *root = file.GetRootNode();
    REQUIRE(root);
    auto &children = root->childRefs;
    REQUIRE(children.GetSize() == 5);
    const auto first = children.GetBlockRef(0);
    children.SetBlockRef(0, children.GetBlockRef(1));
    children.SetBlockRef(1, first);
    save();
    CHECK_FALSE(load());                   // The first swap now names a different ordinal.

    // The game counts shapes through plain child nodes, whatever the block order.
    swaps = {full[1]};
    auto *group = file.AddNode("Group", nifly::MatTransform());
    REQUIRE(group);
    group = file.FindBlockByName<nifly::NiNode>("Group");
    const auto nested = file.GetBlockID(file.FindBlockByName<nifly::NiShape>("Bank"));
    for (uint32_t i = 0; i < root->childRefs.GetSize(); ++i)
        if (root->childRefs.GetBlockRef(i) == nested) root->childRefs.SetBlockRef(i, file.GetBlockID(group));
    for (uint32_t i = root->childRefs.GetSize(); i-- > 5;) root->childRefs.RemoveBlockRef(i);
    group->childRefs.AddBlockRef(nested);
    save();
    REQUIRE(load());
    CHECK(raw[1].name == "Field:2");
    CHECK(raw[1].material.diffusePath == full[1].diffuse);
}

TEST_CASE("MODS swaps require matching shape name and ordinal and have distinct persistent keys", "[synthetic][city][mods]")
{
    Scratch temp;
    fs::create_directory(temp.path / "meshes");
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> positions{{0,0,0},{4,0,0},{0,0,8}};
    const std::vector<nifly::Vector2> uv{{0,0},{1,0},{0,1}};
    const std::vector<nifly::Triangle> tris{{0,1,2}};
    auto *s = file.CreateShapeFromData("Porch:18", &positions, &tris, &uv);
    REQUIRE(s);
    auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(s));
    REQUIRE(shader);
    shader->SetShaderType(nifly::BSLSP_ENVMAP);
    shader->shaderFlags1 = nifly::SLSF1_ZBUFFER_TEST | nifly::SLSF1_ENVIRONMENT_MAPPING;
    shader->shaderFlags2 = nifly::SLSF2_ZBUFFER_WRITE;
    shader->alpha = 1;
    shader->emissiveColor = {0,0,0};
    std::string originalPath = "textures\\original.dds";
    file.SetTextureSlot(s, originalPath, 0);
    const std::string path = "meshes\\fixture.nif";
    REQUIRE(file.Save(temp.path / path) == 0);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    SwldWorldData scene;
    scene.meshes = {{path, world::FormType::Static}};
    world::CityPart part{{}, path};
    part.alternateTextures = {{0, "Porch:18", "textures\\diffuse.dds", "textures\\normal.dds",
                                "textures\\mask.dds", "textures\\env.dds"}};
    std::vector<RawSubmeshInput> raw;
    std::string error;
    const auto load = [&] {
        return LoadNif(temp.path / path, {.alternateTextures = part.alternateTextures}, raw, part.sourceHash, &error);
    };
    const bool ok = load();
    INFO(error);
    REQUIRE(ok);
    REQUIRE(raw.size() == 1);
    CHECK(raw[0].material.diffusePath == part.alternateTextures[0].diffuse);
    CHECK(raw[0].material.maskOrGlowPath == part.alternateTextures[0].mask);
    CHECK(raw[0].material.envMapPath == part.alternateTextures[0].environment);
    const auto original = part;
    part.alternateTextures[0].index = 18;
    CHECK_FALSE(load());
    part = original;
    part.alternateTextures[0].shape = "Porch:0";
    CHECK_FALSE(load());
    part = original;
    part.alternateTextures[0].mask.clear();
    CHECK_FALSE(load());
    part = original;
    REQUIRE(RegisterAlternateMesh(scene, part));
    REQUIRE(RegisterAlternateMesh(scene, part));
    CHECK(scene.meshes.size() == 2);
    part.alternateTextures[0].normal = "textures\\other.dds";
    REQUIRE(RegisterAlternateMesh(scene, part));
    CHECK(scene.meshes.size() == 3);
    const auto cache = temp.path / "objects";
    WorldCookManifest manifest;
    CookWorldOptions opts;
    opts.writeReuseIndex = true;
    REQUIRE(CookWorld(scene, vfs, cache, opts, manifest).cooked == 3);
    REQUIRE(CookWorld(scene, vfs, cache, opts, manifest).cacheHits == 3);
    CHECK(manifest.meshes[0].sourceHash == original.sourceHash);
    CHECK(manifest.meshes[1].sourceHash != original.sourceHash);
    CHECK(manifest.meshes[1].sourceHash != manifest.meshes[2].sourceHash);
    fs::copy_file(cache / "tamriel.sman", cache / "world.sman");
    opts.reuseDirectory = cache;
    auto next = temp.path / "warm";
    REQUIRE(CookWorld(scene, vfs, next, opts, manifest).cacheHits == 3);
    for (size_t i = 0; i < 3; ++i)
    {
        SnanAsset asset;
        REQUIRE(LoadSnanFile(next / manifest.meshes[i].snanRelPath, asset));
        REQUIRE(asset.materials.size() == 1);
        CHECK(asset.sourceHash == manifest.meshes[i].sourceHash);
        const auto &m = asset.materials[0];
        if (i == 0)
            CHECK(m.diffusePath == "textures\\original.dds");
        else
        {
            const auto &swap = (i == 1 ? original : part).alternateTextures[0];
            CHECK(m.diffusePath == swap.diffuse);
            CHECK(m.normalPath == swap.normal);
            CHECK(m.maskOrGlowPath == swap.mask);
            CHECK(m.envMapPath == swap.environment);
        }
    }
    scene.alternateMeshes.at(1).textures[0].shape = "renamed";
    scene.alternateMeshes.erase(2);
    CHECK(CookWorld(scene, vfs, temp.path / "invalid", opts, manifest).failed == 2);
}

TEST_CASE("An absent source is a failed mesh even when the same basename exists elsewhere", "[synthetic][missing]")
{
    Scratch temp;
    const auto data = temp.path / "data";
    fs::create_directories(data / "other");
    const auto fixture = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    fs::copy_file(fixture, data / "other/rock.nif");
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(data);
    SwldWorldData scene;
    scene.meshes = {{"other/rock.nif", world::FormType::Static}, {"missing/rock.nif", world::FormType::Static}};
    WorldCookManifest manifest;
    const auto cache = temp.path / "cache";
    REQUIRE(CookWorld(scene, vfs, cache, {}, manifest).failed == 1);
    REQUIRE(manifest.meshes.size() == 2);
    CHECK(manifest.meshes[1].status == CookStatus::Failed);
    CHECK(manifest.meshes[1].error == "Mesh absent from VFS");
    CHECK(manifest.meshes[1].sourceHash == 0);
    fs::create_directories(data / "missing");
    fs::copy_file(fixture, data / "missing/rock.nif");
    REQUIRE(CookWorld(scene, vfs, cache, {}, manifest).failed == 0);
    CHECK(manifest.meshes[1].error.empty());
    CHECK(manifest.meshes[1].sourceHash == manifest.meshes[0].sourceHash);
}

TEST_CASE("Incremental cooking respects content, aliases and changed DAG settings", "[synthetic]")
{
    Scratch temp;
    const auto fixture = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    const auto data = temp.path / "data";
    fs::create_directory(data);
    fs::copy_file(fixture, data / "rock.nif");
    fs::copy_file(fixture, data / "tree.nif");
    fs::copy_file(fixture, data / "alias.nif");
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(data);
    SwldWorldData world;
    world.meshes = {{"rock.nif", world::FormType::Static}, {"tree.nif", world::FormType::Tree},
                    {"alias.nif", world::FormType::Tree}};
    const auto cache = temp.path / "cache";
    WorldCookManifest manifest;
    CookWorldOptions options;
    auto run = [&] { return CookWorld(world, vfs, cache, options, manifest); };
    auto cold = run();
    REQUIRE(cold.cooked == 2);
    REQUIRE(cold.cacheHits == 1);
    REQUIRE(manifest.meshes[0].snanRelPath != manifest.meshes[1].snanRelPath);
    REQUIRE(manifest.meshes[2].snanRelPath == manifest.meshes[1].snanRelPath);
    REQUIRE(run().cacheHits == 3);
    // Even a matching source hash cannot reuse old tangent axes, heat
    // distortion cards, collapsed glass or unclassified vertex masks.
    const auto tag = fs::path(cache / manifest.meshes[0].snanRelPath).replace_extension(".recipe");
    for (uint32_t version : {4u, 6u, 7u, 8u})
    {
        CAPTURE(version);
        const uint32_t fields[]{version, 0, 64, 128, 16, 0x3f000000, 0x3f000000, 0x3f800000, 0};
        const auto oldRecipe = ComputeFnv1a64(fields, sizeof(fields));
        std::ofstream(tag, std::ios::binary).write(reinterpret_cast<const char *>(&oldRecipe), sizeof(oldRecipe));
        REQUIRE(run().cooked == 1);
        REQUIRE(run().cacheHits == 3);
    }
    // A recipe-2 default object had no sidecar, even with a valid source hash.
    fs::remove(fs::path(cache / manifest.meshes[0].snanRelPath).replace_extension(".recipe"));
    REQUIRE(run().cooked == 1);
    options.maxMeshes = 1;
    REQUIRE(run().cacheHits == 1);
    options.dagConfig.partitionSize = 8;
    REQUIRE(run().cooked == 1);
    REQUIRE(run().cacheHits == 1);
    fs::remove(cache / "tamriel.sman");
    REQUIRE(run().cacheHits == 1);
    fs::resize_file(cache / manifest.meshes.front().snanRelPath, 4);
    REQUIRE(run().cooked == 1);
    const auto oldHash = manifest.meshes.front().sourceHash;
    std::ofstream(data / "rock.nif", std::ios::binary | std::ios::app).put(0);
    REQUIRE(run().cooked == 1);
    CHECK(manifest.meshes.front().sourceHash != oldHash);
}
TEST_CASE("Published geometry is reused read-only across profile builds", "[synthetic]")
{
    Scratch temp;
    const auto fixture = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    fs::copy_file(fixture, temp.path / "a.nif");
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    SwldWorldData scene;
    scene.meshes = {{"a.nif", world::FormType::Static}};
    WorldCookManifest manifest;
    CookWorldOptions opts;
    opts.writeReuseIndex = true;
    opts.package = true;
    auto source = temp.path / "first";
    REQUIRE(CookWorld(scene, vfs, source, opts, manifest).cooked == 1);
    fs::rename(source / "tamriel.sman", source / "world.sman");
    const auto path = manifest.meshes.front().snanRelPath;
    CHECK_FALSE(fs::exists(fs::path(source / path).replace_extension(".recipe")));
    REQUIRE_THROWS(CookWorld(scene, vfs, source, opts, manifest));
    const auto good = read(source / path);
    opts.reuseDirectory = source;
    REQUIRE(CookWorld(scene, vfs, temp.path / "second", opts, manifest).cacheHits == 1);
    CHECK(read(temp.path / "second" / path) == good);
    CHECK_FALSE(fs::equivalent(source / path, temp.path / "second" / path));
    fs::rename(temp.path / "second/tamriel.sman", temp.path / "second/world.sman");
    opts.reuseDirectory = temp.path / "second";
    REQUIRE(CookWorld(scene, vfs, temp.path / "third", opts, manifest).cacheHits == 1);
    CHECK(read(temp.path / "third" / path) == good);
    opts.reuseDirectory = source;
    opts.dagConfig.partitionSize = 8;
    REQUIRE(CookWorld(scene, vfs, temp.path / "changedRecipe", opts, manifest).cooked == 1);
    opts.dagConfig = {};
    std::fstream(source / path, std::ios::binary | std::ios::in | std::ios::out).put(char(good.front() ^ 1));
    REQUIRE(CookWorld(scene, vfs, temp.path / "damaged", opts, manifest).cooked == 1);
    CHECK(read(temp.path / "damaged" / path) == good);
    CHECK(read(source / path) != good);
    fs::copy_file(temp.path / "second" / path, source / path, fs::copy_options::overwrite_existing);
    fs::resize_file(source / "geometry.sidx", 9);
    REQUIRE(CookWorld(scene, vfs, temp.path / "badIndex", opts, manifest).cooked == 1);
}
TEST_CASE("Reading ahead can end at any time and lets go of the files", "[synthetic]")
{
    Scratch temp;
    fs::create_directory(temp.path / "textures");
    std::vector<std::string> paths;
    for (int i = 0; i < 100; ++i)
    {
        paths.push_back(std::format("textures\\{}.dds", i));
        if (i % 10) std::ofstream(temp.path / paths.back(), std::ios::binary) << std::string(size_t(i) * 9000, 'x');
    }
    world::VirtualFileSystem files;
    files.MountLooseRoot(temp.path);
    for (int round = 0; round < 20; ++round)
    {
        ReadAhead ahead(files, UnusedLevels(256), 4);
        ahead.Add({}, true);
        ahead.Add(std::span(paths).subspan(1, 1), round % 2);
        ahead.Add(paths, round % 2);
        ahead.Add(paths, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(round / 4));
    }
    for (const auto &path : paths) CHECK((fs::remove(temp.path / path) == !path.ends_with("0.dds")));
}

TEST_CASE("Unchanged models are known by their files and checked ahead of the cook", "[synthetic]")
{
    Scratch temp;
    const auto fixture = fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif";
    const auto data = temp.path / "data";
    fs::create_directory(data);
    const auto put = [&](const char *name, int extra) {
        fs::copy_file(fixture, data / name, fs::copy_options::overwrite_existing);
        std::ofstream out(data / name, std::ios::binary | std::ios::app);
        for (int i = 0; i < extra; ++i) out.put(0);
    };
    for (int i = 0; i < 4; ++i) put(("m" + std::to_string(i) + ".nif").c_str(), i);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(data);
    SwldWorldData scene;
    for (int i = 0; i < 4; ++i) scene.meshes.push_back({"m" + std::to_string(i) + ".nif", world::FormType::Static});
    CookWorldOptions opts;
    opts.writeReuseIndex = opts.package = opts.fastSources = true;
    // Sources written during a build are not trusted by the next one. These count as older.
    opts.started = ProfileTimestamp() + 36'000'000'000;
    WorldCookManifest cold, warm;
    const auto first = temp.path / "first";
    std::atomic_size_t told{};
    opts.cooked = [&](const CookedMesh &mesh) { told += fs::file_size(first / mesh.snanRelPath) == mesh.diskBytes; };
    REQUIRE(CookWorld(scene, vfs, first, opts, cold).cooked == 4);
    CHECK(told == 4);
    opts.cooked = {};
    fs::rename(first / "tamriel.sman", first / "world.sman");
    opts.reuseDirectory = first;

    const auto same = [&](const fs::path &folder) {
        for (size_t i = 0; i < 4; ++i)
        {
            const auto &m = warm.meshes[i];
            CHECK(m.snanRelPath == cold.meshes[i].snanRelPath);
            CHECK(m.extents.has_value() == cold.meshes[i].extents.has_value());
            CHECK(m.diffusePaths == cold.meshes[i].diffusePaths);
            CHECK(read(folder / m.snanRelPath) == read(first / cold.meshes[i].snanRelPath));
        }
    };
    {
        // All four files have the same geometry but carry different source hashes.
        // A single worker makes sure later variants can reuse the first DAG.
        const auto folder = temp.path / "variants";
        auto cached = opts;
        cached.reuseDirectory.clear();
        cached.threads = 1;
        cached.geometryCacheBytes = 16u << 20;
        // A writable source is still readable, but a separate identity
        // lookup would leave a reusable stamp for unprotected bytes.
        std::fstream editing(data / "m3.nif", std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(editing.is_open());
        REQUIRE(CookWorld(scene, vfs, folder, cached, warm).cooked == 4);
        same(folder);
        io::Reader saved(folder / "sources.sidx");
        saved.header(0x5849534d);
        REQUIRE(saved.count(4) == 3);
        CHECK(saved.string() == "m0.nif");
        CHECK(saved.string() == "m1.nif");
        CHECK(saved.string() == "m2.nif");
    }
    const unsigned threads = GENERATE(0u, 1u, 6u);
    CAPTURE(threads);
    {
        PreviousGeometry previous(first, threads, {first / "world.sman", first / "missing"});
        opts.previous = &previous;
        REQUIRE(previous.Meshes().size() == 4);
        CHECK(CookWorld(scene, vfs, temp.path / "warm", opts, warm).cacheHits == 4);
        same(temp.path / "warm");
    }
    {
        // As links, made ahead. One model is gone from the world, and another one has new settings.
        const auto folder = temp.path / "linked";
        const auto file = [&](size_t i) { return folder / cold.meshes[i].snanRelPath; };
        const auto other = temp.path / "other";
        {
            PreviousGeometry previous(first, threads, {}, folder);
            opts.previous = &previous;
            auto fewer = scene;
            fewer.meshes.pop_back();
            CHECK(CookWorld(fewer, vfs, folder, opts, warm).cacheHits == 3);
            for (size_t i = 0; i < 3; ++i) CHECK(fs::equivalent(file(i), first / cold.meshes[i].snanRelPath));
            CHECK_FALSE(fs::exists(file(3)));
        }
        const auto before = read(first / cold.meshes[0].snanRelPath);
        PreviousGeometry previous(first, threads, {}, other);
        opts.previous = &previous;
        opts.dagConfig.partitionSize = 8;
        CHECK(CookWorld(scene, vfs, other, opts, warm).cooked == 4);
        opts.dagConfig = {};
        CHECK_FALSE(fs::equivalent(other / cold.meshes[0].snanRelPath, first / cold.meshes[0].snanRelPath));
        CHECK(read(first / cold.meshes[0].snanRelPath) == before);
    }
    {
        // One source changed, one cooked file damaged on disk.
        put("m1.nif", 9);
        const auto damaged = first / cold.meshes[2].snanRelPath;
        const auto good = read(damaged);
        std::fstream(damaged, std::ios::binary | std::ios::in | std::ios::out).put(char(good.front() ^ 1));
        PreviousGeometry previous(first, threads);
        opts.previous = &previous;
        const auto stats = CookWorld(scene, vfs, temp.path / "changed", opts, warm);
        CHECK(stats.cooked == 2);
        CHECK(stats.cacheHits == 2);
        CHECK(warm.meshes[1].sourceHash != cold.meshes[1].sourceHash);
        CHECK(read(temp.path / "changed" / warm.meshes[2].snanRelPath) == good);
        CHECK(previous.Take(0));
        CHECK_FALSE(previous.Take(2));
    }
    {
        // Another cook in this process finds everything of the first one without writing a file.
        opts.previous = nullptr;
        opts.reuseDirectory.clear();
        CookMemo memo;
        opts.memo = &memo;
        WorldCookManifest base, season;
        REQUIRE(CookWorld(scene, vfs, temp.path / "base", opts, base).cooked == 4);
        put("m4.nif", 20);
        auto more = scene;
        std::swap(more.meshes[0], more.meshes[3]);
        more.meshes.push_back({"m4.nif", world::FormType::Static});
        const auto stats = CookWorld(more, vfs, temp.path / "season", opts, season);
        CHECK(stats.cooked == 1);
        CHECK(stats.cacheHits == 4);
        CHECK(season.meshes[0].snanRelPath == base.meshes[3].snanRelPath);
        CHECK(season.MeshFile(season.meshes[0]) == temp.path / "base" / base.meshes[3].snanRelPath);
        CHECK(season.MeshFile(season.meshes[4]) == temp.path / "season" / season.meshes[4].snanRelPath);
        CHECK(std::ranges::distance(fs::directory_iterator(temp.path / "season/meshes")) == 1);
        opts.reuseDirectory = temp.path / "season";
        fs::rename(opts.reuseDirectory / "tamriel.sman", opts.reuseDirectory / "world.sman");
        {
            // Do not duplicate the four shared identities in the season's index.
            io::Reader saved(opts.reuseDirectory / "sources.sidx");
            saved.header(0x5849534d);
            REQUIRE(saved.count(5) == 1);
            CHECK(saved.string() == "m4.nif");
        }
        const auto again = CookWorld(more, vfs, temp.path / "again", opts, warm);
        CHECK(again.cacheHits == 5);
        CHECK(again.cooked == 0);
        CHECK(warm.meshes[4].sourceHash == season.meshes[4].sourceHash);
        const auto file = season.meshes[4].snanRelPath;
        const auto linked = temp.path / "season-links";
        {
            PreviousGeometry ahead(opts.reuseDirectory, threads, {}, linked);
            opts.previous = &ahead;
            CHECK(CookWorld(more, vfs, linked, opts, warm).cacheHits == 5);
            CHECK(fs::equivalent(linked / file, opts.reuseDirectory / file));
            CHECK(std::ranges::distance(fs::directory_iterator(linked / "meshes")) == 1);
        }
        put("m4.nif", 21);
        const auto folder = temp.path / "edited";
        PreviousGeometry ahead(opts.reuseDirectory, threads, {}, folder);
        opts.previous = &ahead;
        const auto edited = CookWorld(more, vfs, folder, opts, warm);
        CHECK(edited.cacheHits == 4);
        CHECK(edited.cooked == 1);
        CHECK_FALSE(fs::exists(folder / file));
        CHECK(fs::equivalent(linked / file, opts.reuseDirectory / file));
        CHECK(warm.meshes[4].sourceHash != season.meshes[4].sourceHash);
    }
    std::ofstream(first / "geometry.sidx", std::ios::binary | std::ios::app).put(0);
    CHECK(PreviousGeometry(first, threads).Meshes().empty());
}

TEST_CASE("City sheet matching requires a known diffuse and normal pair", "[synthetic][city-panels]")
{
    REQUIRE(city::findSheet("textures\\lod\\wrbuildingslod01.dds", 256) == &city::sheets[0]);
    CHECK_FALSE(city::findSheet("textures\\other\\wrbuildingslod01.dds", 256));
    for (const auto &sheet : city::sheets)
    {
        CHECK(city::findSheet(sheet.diffuse, 512) == &sheet);
        CHECK_FALSE(city::findSheet(sheet.diffuse, 128));
        CHECK_FALSE(city::findSheet(sheet.normal, 512));
        CHECK(sheet.matches(sheet.retail, sheet.retailNormal));
        CHECK(sheet.matches(sheet.cleaned, sheet.cleanedNormal));
        CHECK_FALSE(sheet.matches(sheet.retail, sheet.cleanedNormal));
        CHECK_FALSE(sheet.matches(sheet.cleaned ^ 1, sheet.cleanedNormal));
        std::array<bool, 256 * 256> seen{};
        bool disjoint = true;
        for (const auto &p : sheet.panels)
        {
            REQUIRE(p.x + p.width <= 256);
            REQUIRE(p.y + p.height <= 256);
            REQUIRE(std::max(p.detailWidth, p.detailHeight) == 256);
            REQUIRE(std::min(p.detailWidth, p.detailHeight) > 0);
            for (const auto &other : sheet.panels)
                if (p.detail == other.detail) CHECK(p.sameMaterial(other));
            for (unsigned y = p.y; y < p.y + p.height; ++y)
                for (unsigned x = p.x; x < p.x + p.width; ++x)
                    if (std::exchange(seen[y * 256 + x], true)) disjoint = false;
        }
        CHECK(disjoint);
    }
}

TEST_CASE("Registered city panels preserve alpha and invalidate fast reuse when detail changes", "[city-panels][city-corpus]")
{
    wchar_t data[MAX_PATH]{};
    const auto n = GetEnvironmentVariableW(L"SNAN_TEST_DATA", data, MAX_PATH);
    const fs::path dir = n && n < MAX_PATH ? fs::path(data) : fs::path(L"D:/Lorerim/Stock Game/Data");
    const auto archive = dir / L"Skyrim - Textures5.bsa";
    if (!fs::exists(archive)) SKIP("Set SNAN_TEST_DATA to the local Skyrim Data directory for the retail sheet test");
    Scratch temp;
    world::VirtualFileSystem vfs, fallback;
    vfs.MountLooseRoot(temp.path);
    fallback.MountArchive(archive);
    const auto &roof = city::sheets[0];
    const auto &district = city::sheets[1];
    const auto makeDetail = [&](const city::Panel &p, uint32_t color) {
        const auto path = temp.path / p.detail;
        fs::create_directories(path.parent_path());
        std::vector<uint32_t> mip(p.detailWidth * p.detailHeight, color);
        writeDds(path, false, p.detailWidth, mip, p.detailHeight);
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        auto word = [&](unsigned index, uint32_t value) {
            file.seekp(index * 4);
            file.write(reinterpret_cast<const char *>(&value), 4);
        };
        word(2, 0x2100f);
        word(7, 9);
        word(27, 0x401008);
        file.seekp(0, std::ios::end);
        for (unsigned level = 1; level < 9; ++level)
        {
            const auto pixels = std::max(1u, p.detailWidth >> level) * std::max(1u, p.detailHeight >> level);
            file.write(reinterpret_cast<const char *>(mip.data()), pixels * 4);
        }
    };
    for (const auto &sheet : city::sheets)
        for (const auto &p : sheet.panels) makeDetail(p, 0x000000ff); // red with zero alpha
    writeDds(temp.path / "sentinel.dds", false);
    const std::vector<std::string> paths{std::string(roof.diffuse), std::string(district.diffuse), "sentinel.dds"};
    AtlasOptions opts{256, 4};
    const auto base = BakeDistantTextureAtlas(vfs, paths, opts, &fallback);
    REQUIRE(base.paths.size() == 4);
    AtlasReuse reuse;
    reuse.outputIndex = temp.path / "source.sidx";
    opts.cityBuildings = true;
    const auto cold = BakeDistantTextureAtlas(vfs, paths, opts, &fallback, &reuse);
    REQUIRE(cold.paths == base.paths);
    const size_t stride = base.pixels.size() / base.paths.size();
    const auto same = [&](const SnanTextureAtlas &a, const SnanTextureAtlas &b, size_t slice) {
        return std::memcmp(&a.pixels.at(slice * stride), &b.pixels.at(slice * stride), stride) == 0;
    };
    CHECK(same(base, cold, 3)); // RGB write mask and wrap sampler did not leak
    for (const auto &sheet : city::sheets)
    {
        const auto slice = cold.FindSlice(sheet.diffuse);
        REQUIRE(slice > 0);
        unsigned badAlpha = 0, badOutside = 0, badTint = 0;
        for (unsigned y = 0; y < 256; ++y)
            for (unsigned x = 0; x < 256; ++x)
            {
                const auto off = stride * slice + 4 * (y * 256 + x);
                const auto &rgb = cold.pixels;
                badAlpha += rgb[off + 3] != base.pixels[off + 3];
                const auto panel = std::ranges::find_if(sheet.panels, [&](const auto &p) {
                    return x >= p.x && y >= p.y && x < p.x + p.width && y < p.y + p.height;
                });
                // bleedEdges deliberately extends new RGB into transparent padding.
                // A zero-alpha neighbor at the chart edge can inherit the new color.
                if (panel == sheet.panels.end())
                    badOutside += rgb[off + 3] && std::memcmp(&rgb[off], &base.pixels[off], 3) != 0;
                else
                    badTint += std::abs(rgb[off] - panel->gain * 255.f) > 1 || rgb[off + 1] || rgb[off + 2];
            }
        CHECK(badAlpha == 0);
        CHECK(badOutside == 0);
        CHECK(badTint == 0);
    }
    // Every BC3 block has a separate eight-byte alpha plane. Check every
    // mip including 2x2 and 1x1, where RGB can come from several panels.
    AtlasOptions compressed{512, 4, AtlasKind::Diffuse, AtlasFormat::BC3};
    const auto bcBase = BakeDistantTextureAtlas(vfs, paths, compressed, &fallback);
    compressed.cityBuildings = true;
    const auto bcPanels = BakeDistantTextureAtlas(vfs, paths, compressed, &fallback);
    REQUIRE(bcBase.paths == base.paths);
    REQUIRE(bcPanels.paths == base.paths);
    REQUIRE(bcBase.pixels.size() == bcPanels.pixels.size());
    size_t alphaChanges = 0, colorChanges = 0;
    for (size_t off = 0; off < bcBase.pixels.size(); off += 16)
    {
        alphaChanges += std::memcmp(&bcPanels.pixels[off], &bcBase.pixels[off], 8) != 0;
        colorChanges += std::memcmp(&bcPanels.pixels[off + 8], &bcBase.pixels[off + 8], 8) != 0;
    }
    CHECK(alphaChanges == 0);
    CHECK(colorChanges > 1000);
    // A backup archive can feed the renderer but cannot establish which
    // textures won in the live profile. Stage only proven archive winners.
    compressed.nativeCityStage = temp.path / "not-mounted";
    CHECK(BakeDistantTextureAtlas(vfs, paths, compressed, &fallback).pixels == bcPanels.pixels);
    CHECK(fs::is_empty(compressed.nativeCityStage));
    CHECK_THROWS(BakeDistantTextureAtlas(vfs, paths, compressed, &fallback));
    world::VirtualFileSystem primary;
    primary.MountLooseRoot(temp.path);
    primary.MountArchive(archive);
    compressed.nativeCityStage = temp.path / "mounted";
    AtlasReuse cached;
    cached.outputIndex = temp.path / "native.sidx";
    const auto staged = BakeDistantTextureAtlas(primary, paths, compressed, nullptr, &cached);
    REQUIRE(staged.pixels == bcPanels.pixels);
    std::vector<uint8_t> original;
    for (const auto &sheet : city::sheets)
    {
        REQUIRE(primary.ReadFile(sheet.diffuse, original));
        const auto leaf = fs::path(sheet.diffuse).filename().replace_extension(".registered");
        CHECK(read(compressed.nativeCityStage / leaf) == original);
        REQUIRE(primary.ReadFile(sheet.normal, original));
        CHECK(read(compressed.nativeCityStage / fs::path(sheet.normal).filename()) == original);
    }
    cached.previousAtlas = temp.path / "native.satl";
    staged.Save(cached.previousAtlas);
    cached.previousIndex = cached.outputIndex;
    cached.outputIndex = temp.path / "again.sidx";
    cached.fastSources = true;
    compressed.nativeCityStage = temp.path / "again";
    AtlasDependencies both;
    CHECK(BakeDistantTextureAtlas(primary, paths, compressed, nullptr, &cached, &both).pixels == staged.pixels);
    auto profileInputs = [&](const AtlasDependencies &deps, bool keepRoof, bool keepDistrict) {
        std::vector<std::string> inputs{"Textures/LOD/WRBuildingsLOD01.dds", std::string(district.diffuse),
                                        "textures/other.dds"};
        deps.UpdateProfilePaths(inputs);
        const auto contains = [&](std::string_view key) {
            return std::ranges::any_of(inputs, [&](const auto &path) { return world::NormalizeVirtualPath(path) == key; });
        };
        CHECK(contains(roof.diffuse) == keepRoof);
        CHECK(contains(roof.normal) == keepRoof);
        CHECK(contains(district.diffuse) == keepDistrict);
        CHECK(contains(district.normal) == keepDistrict);
        CHECK(contains(R"(textures\other.dds)"));
        for (const auto &sheet : city::sheets)
            for (const auto &panel : sheet.panels) CHECK(contains(panel.detail));
    };
    profileInputs(both, false, false);
    CHECK(cached.hits == 3);
    CHECK(fs::is_regular_file(compressed.nativeCityStage / "wrbuildingslod01.registered"));
    // Even byte-identical loose copies win. Do not override the other half.
    fs::create_directories(temp.path / "textures/lod");
    fs::copy_file(compressed.nativeCityStage / "wrbuildingslod01_n.dds", temp.path / roof.normal);
    fs::copy_file(compressed.nativeCityStage / "wrbuildingslod02.registered", temp.path / district.diffuse);
    compressed.nativeCityStage = temp.path / "loose";
    AtlasDependencies neither;
    CHECK(BakeDistantTextureAtlas(primary, paths, compressed, nullptr, &cached, &neither).pixels == staged.pixels);
    CHECK(fs::is_empty(compressed.nativeCityStage));
    profileInputs(neither, true, true);
    fs::remove(temp.path / roof.normal);
    compressed.nativeCityStage = temp.path / "mixed";
    AtlasDependencies mixed;
    CHECK(BakeDistantTextureAtlas(primary, paths, compressed, nullptr, &cached, &mixed).pixels == staged.pixels);
    CHECK(fs::is_regular_file(compressed.nativeCityStage / "wrbuildingslod01.registered"));
    CHECK_FALSE(fs::exists(compressed.nativeCityStage / "wrbuildingslod02.registered"));
    profileInputs(mixed, false, true);
    fs::remove(temp.path / district.diffuse);
    compressed.nativeCityStage = temp.path / "original";
    CHECK(BakeDistantTextureAtlas(fallback, paths, compressed).FindSlice(roof.diffuse) != 0);
    REQUIRE(fallback.ReadFile(roof.diffuse, original));
    CHECK(read(compressed.nativeCityStage / "wrbuildingslod01.dds") == original);
    reuse.previousAtlas = temp.path / "diffuse.satl";
    cold.Save(reuse.previousAtlas);
    reuse.previousIndex = reuse.outputIndex;
    reuse.outputIndex = temp.path / "next.sidx";
    reuse.fastSources = true;
    const auto bake = [&] { return BakeDistantTextureAtlas(vfs, paths, opts, &fallback, &reuse); };
    CHECK(bake().pixels == cold.pixels);
    CHECK(reuse.hits == 3);
    makeDetail(roof.panels.front(), 0x00ff0000);
    const auto updated = bake();
    CHECK(reuse.hits == 2);
    CHECK_FALSE(same(updated, cold, 1));
    CHECK(same(updated, cold, 2));
    // Transposing a valid beam mip chain changes the registration. Veto
    // the sheet before writing its first panel, including unrelated roof RGB.
    auto beam = roof.panels.back();
    REQUIRE(beam.detailWidth < beam.detailHeight);
    std::swap(beam.detailWidth, beam.detailHeight);
    makeDetail(beam, 0xff00ff00);
    const auto transposed = bake();
    CHECK(same(transposed, base, 1));
    CHECK(same(transposed, cold, 2));
    makeDetail(roof.panels.back(), 0x000000ff);
    CHECK(bake().pixels == updated.pixels);
    // One bad material rejects the whole district. Never mix a changed normal
    // or reinterpret an unfamiliar diffuse sheet using a known base layout.
    writeDds(temp.path / district.panels.back().detail, true);
    CHECK(same(bake(), base, 2));
    fs::create_directories(temp.path / "textures/lod");
    writeDds(temp.path / roof.normal, true);
    CHECK(bake().pixels == base.pixels);
    fs::remove(temp.path / roof.normal);
    writeDds(temp.path / roof.diffuse, false);
    const auto custom = bake();
    opts.cityBuildings = false;
    CHECK(custom.pixels == bake().pixels);
    fs::remove(temp.path / roof.diffuse);
    CHECK(bake().pixels == base.pixels);
}

TEST_CASE("Pinned atlas bakes reject unknown adapters and invalidate default-device slices", "[synthetic][atlas-adapter]")
{
    constexpr auto key = L"SNAN_ADAPTER";
    struct RestoreAdapter
    {
        wchar_t value[128]{};
        DWORD length = GetEnvironmentVariableW(L"SNAN_ADAPTER", value, ARRAYSIZE(value));
        ~RestoreAdapter()
        {
            if (length < ARRAYSIZE(value))
                SetEnvironmentVariableW(L"SNAN_ADAPTER", length ? value : nullptr);
        }
    } saved;
    REQUIRE(saved.length < ARRAYSIZE(saved.value));
    auto device = CreateAtlasDevice();
    ComPtr<IDXGIDevice> dxgi;
    ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC desc{};
    REQUIRE(SUCCEEDED(device.As(&dxgi)));
    REQUIRE(SUCCEEDED(dxgi->GetAdapter(&adapter)));
    REQUIRE(SUCCEEDED(adapter->GetDesc(&desc)));

    Scratch temp;
    writeDds(temp.path / "test.dds", false);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::vector<std::string> paths{"test.dds"};
    const AtlasOptions options{16, 4, AtlasKind::Diffuse, AtlasFormat::BC3};
    AtlasReuse reuse;
    reuse.outputIndex = temp.path / "unpinned.sidx";
    REQUIRE(SetEnvironmentVariableW(key, nullptr));
    auto cold = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
    REQUIRE(cold.paths.size() == 2);
    reuse.previousAtlas = temp.path / "previous.satl";
    cold.Save(reuse.previousAtlas);
    reuse.previousIndex = reuse.outputIndex;
    reuse.outputIndex = temp.path / "pinned.sidx";
    auto bake = [&] { return BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse); };
    REQUIRE(SetEnvironmentVariableW(key, L"SkyrimNanite: nonexistent hardware"));
    REQUIRE_THROWS_AS(bake(), std::runtime_error);
    if (GetEnvironmentVariableW(L"SNAN_ATLAS_WARP", nullptr, 0))
    {
        REQUIRE(desc.VendorId == 0x1414);
        REQUIRE(SetEnvironmentVariableW(key, nullptr));
        // Keep the full byte comparison, but avoid formatting both raw BC3
        // vectors as console text in a verbose Catch2 run.
        const auto reused = bake();
        CAPTURE(reused.pixels.size(), cold.pixels.size());
        CHECK((reused.pixels == cold.pixels));
        CHECK(reuse.hits == 1);
        return; // Hardware pinning requires a hardware test run.
    }
    REQUIRE(SetEnvironmentVariableW(key, desc.Description));
    auto pinned = bake();
    CHECK(reuse.hits == 0);
    REQUIRE(pinned.paths == cold.paths);
    pinned.Save(reuse.previousAtlas);
    reuse.previousIndex = reuse.outputIndex;
    reuse.outputIndex = temp.path / "warm.sidx";
    reuse.fastSources = true;
    CHECK(bake().pixels == pinned.pixels);
    CHECK(reuse.hits == 1);
    REQUIRE(SetEnvironmentVariableW(key, nullptr));
    CHECK(bake().pixels == cold.pixels);
    CHECK(reuse.hits == 0);
}

TEST_CASE("Incremental atlas preserves current order, replaces changed DDS and rejects damaged mips", "[synthetic]")
{
    Scratch temp;
    writeDds(temp.path / "red.dds", true);
    writeDds(temp.path / "green.dds", false);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    std::vector<std::string> paths{"red.dds", "green.dds"};
    AtlasOptions options{16, 4, AtlasKind::Diffuse, AtlasFormat::BC3};
    AtlasReuse reuse;
    reuse.outputIndex = temp.path / "diffuse.sidx";
    // The cache deliberately avoids saving identities for very recent writes.
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    const auto cold = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
    REQUIRE(cold.paths.size() == 3);
    reuse.previousAtlas = temp.path / "diffuse.satl";
    cold.Save(reuse.previousAtlas);
    reuse.previousIndex = reuse.outputIndex;
    reuse.outputIndex = temp.path / "next.sidx";
    auto compare = [&](size_t expected) {
        const auto warm = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        const auto reference = BakeDistantTextureAtlas(vfs, paths, options);
        CHECK(reuse.hits == expected);
        CHECK(warm.pixels == reference.pixels);
        CHECK(warm.paths == reference.paths);
    };
    std::swap(paths[0], paths[1]);
    compare(2);
    CHECK(reuse.identityHits == 0); // Default mode reads both DDS files.
    world::SourceIdentity identity{};
    std::vector<uint8_t> bytes;
    REQUIRE(vfs.ReadOrMatch("green.dds", bytes, identity, nullptr) == world::SourceRead::Read);
    reuse.fastSources = true;
    compare(2);
    if (identity.volume)
        CHECK(reuse.identityHits == 2);
    const auto index = read(reuse.previousIndex);
    const auto version2 = reuse.previousIndex;
    REQUIRE(index.size() == 28 + 3 * 88 + 8);
    // v1 had the same fixed header followed only by the per-slice combined digest.
    reuse.previousIndex = temp.path / "old.sidx";
    {
        std::ofstream legacy(reuse.previousIndex, std::ios::binary);
        auto header = index;
        header[4] = 1;
        header[8] = 1; // Original cutout recipe. Opaque red and green remain reusable.
        legacy.write(reinterpret_cast<const char*>(header.data()), 28);
        for (size_t i = 0; i < 3; ++i)
            legacy.write(reinterpret_cast<const char*>(index.data() + 28 + i * 88), 8);
    }
    compare(2);
    CHECK(reuse.identityHits == 0);
    reuse.previousIndex = version2;
    options.sliceSize = 32;
    compare(0);
    options.sliceSize = 16;
    auto damaged = cold;
    damaged.pixels.back() ^= 1;
    damaged.Save(reuse.previousAtlas);
    compare(1);
    cold.Save(reuse.previousAtlas);
    const std::array<uint32_t, 16> black{};
    writeDds(temp.path / "green.dds", false, 4, black);
    compare(1);
    std::fstream(reuse.previousIndex, std::ios::binary | std::ios::in | std::ios::out)
        .seekp(128).put(char(index[128] ^ 1));
    compare(0);
    fs::resize_file(reuse.previousIndex, 4);
    compare(0);
}
namespace
{
struct ChainFormat
{
    std::string_view name;
    unsigned blockBytes{};
    DXGI_FORMAT dxgi{};
};

// Every level has a distinct red value. firstLevel lets the reference start two levels down
// without parsing the original header or calculating the number of bytes to skip.
void writeAtlasChain(const fs::path &path, ChainFormat format, unsigned width, unsigned height,
                     unsigned levels, unsigned firstLevel = 0)
{
    const bool dx10 = format.dxgi != DXGI_FORMAT_UNKNOWN;
    const bool bgra = format.name == "BGRA" || format.dxgi == DXGI_FORMAT_B8G8R8A8_UNORM;
    const auto blocks = [](unsigned n) { return (n + 3) / 4; };
    uint32_t h[37]{};
    h[0] = 0x20534444;
    h[1] = 124;
    h[2] = 0x21007 | (format.blockBytes ? 0x80000 : 8);
    h[3] = height;
    h[4] = width;
    h[5] = format.blockBytes ? blocks(width) * blocks(height) * format.blockBytes : width * 4;
    h[7] = levels;
    h[19] = 32;
    h[27] = 0x401008;
    if (dx10 || format.blockBytes)
    {
        h[20] = 4;
        std::memcpy(&h[21], dx10 ? "DX10" : format.name.data(), 4);
        h[32] = format.dxgi;
        h[33] = D3D11_RESOURCE_DIMENSION_TEXTURE2D;
        h[35] = 1;
    }
    else
    {
        h[20] = 0x41;
        h[22] = 32;
        h[23] = bgra ? 0xff0000 : 255;
        h[24] = 0xff00;
        h[25] = bgra ? 255 : 0xff0000;
        h[26] = 0xff000000;
    }
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char *>(h), dx10 ? 148 : 128);
    for (unsigned level = 0; level < levels; ++level)
    {
        const auto red = uint8_t(16 * (firstLevel + level + 1));
        if (!format.blockBytes)
        {
            // The extra opaque column on the 32..8 mips makes a weighted leaf chain.
            const auto stripe = width / 8 + (width < 64 ? 1u : 0u);
            std::vector<uint32_t> row(width, uint32_t(red) << (bgra ? 16 : 0));
            for (unsigned x = 0; x < stripe; ++x) row[x] |= 0xff000000u;
            for (unsigned y = 0; y < height; ++y)
                out.write(reinterpret_cast<const char *>(row.data()), row.size() * 4);
        }
        else
        {
            // All selectors are zero. Set only the first endpoint of each channel.
            std::array<uint8_t, 16> block{};
            if (format.dxgi == DXGI_FORMAT_BC7_UNORM)
            {
                block[0] = 0x40; // Mode 6. R0 at bit 7, A0 at bit 49, P0 = 0.
                block[1] = red >> 2;
                block[6] = 0xfe;
            }
            else if (format.name == "DXT1") block[1] = red; // RGB565
            else if (format.name == "DXT3" || format.name == "DXT5")
            {
                std::fill_n(block.begin(), format.name == "DXT3" ? 8 : 1, uint8_t(255));
                block[9] = red;
            }
            else
            {
                block[0] = red; // BC4 or the red channel of BC5
                block[8] = 64;
            }
            std::vector<uint8_t> row(blocks(width) * format.blockBytes);
            for (size_t i = 0; i < row.size(); i += format.blockBytes)
                std::copy_n(block.begin(), format.blockBytes, row.begin() + i);
            for (unsigned y = 0; y < blocks(height); ++y)
                out.write(reinterpret_cast<const char *>(row.data()), row.size());
        }
        width = std::max(1u, width / 2);
        height = std::max(1u, height / 2);
    }
}
} // namespace

TEST_CASE("Large DDS chains match hand-trimmed diffuse and normal sources", "[synthetic][atlas][cutout]")
{
    Scratch full, trimmed;
    const ChainFormat formats[]{
        {"DXT1", 8}, {"DXT3", 16}, {"DXT5", 16}, {"ATI1", 8}, {"BC4U", 8}, {"ATI2", 16}, {"BC5U", 16},
        {"BC5S", 16}, {"BC7", 16, DXGI_FORMAT_BC7_UNORM}, {"RGBA"}, {"BGRA"},
        {"DX10_RGBA", 0, DXGI_FORMAT_R8G8B8A8_UNORM}, {"DX10_BGRA", 0, DXGI_FORMAT_B8G8R8A8_UNORM}};
    std::vector<std::string> paths, foliage;
    std::vector<std::pair<std::string, float>> tests;
    for (const auto &format : formats)
    {
        const auto path = world::NormalizeVirtualPath(std::string(format.name) + ".dds");
        paths.push_back(path);
        writeAtlasChain(full.path / path, format, 512, 512, 10);
        writeAtlasChain(trimmed.path / path, format, 128, 128, 8, 2);
        if (!format.blockBytes)
        {
            tests.emplace_back(path, 70.f / 255.f);
            if (format.name.ends_with("RGBA")) foliage.push_back(path);
        }
    }
    world::VirtualFileSystem original, reference;
    original.MountLooseRoot(full.path);
    reference.MountLooseRoot(trimmed.path);
    for (auto kind : {AtlasKind::Diffuse, AtlasKind::Normal})
    {
        CAPTURE(kind);
        AtlasOptions options{64, 32, kind};
        options.threads = 2;
        options.diffuseTests = tests;
        options.foliageUses = foliage;
        AtlasReuse reuse;
        const auto actual = BakeDistantTextureAtlas(original, paths, options, nullptr, &reuse);
        const auto expected = BakeDistantTextureAtlas(reference, paths, options);
        REQUIRE(expected.paths.size() == paths.size() + 1);
        REQUIRE(actual.paths == expected.paths);
        REQUIRE(actual.pixels.size() == expected.pixels.size());
        const auto stride = expected.pixels.size() / expected.paths.size();
        for (size_t i = 1; i < expected.paths.size(); ++i)
        {
            CAPTURE(expected.paths[i]);
            const auto slice = std::span(actual.pixels).subspan(i * stride, stride);
            const bool diffuseCutout = kind == AtlasKind::Diffuse &&
                std::ranges::any_of(tests, [&](const auto &t) { return t.first == expected.paths[i]; });
            if (diffuseCutout)
            {
                // Authored diffuse cutouts keep up to 2K source mip 0 for ground-truth coverage calibration.
                // Full (512x512, level 0 red=16) and trimmed (128x128, level 0 red=48) therefore sample their own mip 0.
                CHECK(slice[0] == 16);
                CHECK(expected.pixels[i * stride] == 48);
            }
            else
            {
                CHECK(std::ranges::equal(slice, std::span(expected.pixels).subspan(i * stride, stride)));
                if (expected.paths[i] == "rgba.dds" || expected.paths[i] == "bc7.dds")
                    CHECK(slice[0] == 64); // The 64x64 level, not the finer level kept for filtering.
            }
        }
    }
}

TEST_CASE("Unusual and truncated DDS chains match whole-file reads", "[synthetic][atlas]")
{
    Scratch tmp;
    writeAtlasChain(tmp.path / "wide.dds", {"RGBA"}, 64, 32, 7);
    writeAtlasChain(tmp.path / "short.dds", {"RGBA"}, 64, 64, 3);
    writeAtlasChain(tmp.path / "odd.dds", {"RGBA"}, 48, 48, 6);
    const auto broken = tmp.path / "truncated.dds";
    writeAtlasChain(broken, {"RGBA"}, 64, 64, 7);
    fs::resize_file(broken, fs::file_size(broken) - 1);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(tmp.path);
    const std::vector<std::string> paths{"wide.dds", "short.dds", "truncated.dds", "odd.dds"};
    AtlasOptions options{8, 5};
    options.threads = 1;
    AtlasReuse reuse;
    const auto actual = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
    // At eight pixels grass candidates force a full upload without cropping or reusing grass mips.
    options.grassCandidates = paths;
    const auto whole = BakeDistantTextureAtlas(vfs, paths, options);
    REQUIRE(whole.paths == std::vector<std::string>{"", "wide.dds", "short.dds", "odd.dds"});
    CHECK(actual.paths == whole.paths);
    CHECK(actual.pixels == whole.pixels);
}

TEST_CASE("Atlas workers preserve slice order, reuse counts and index bytes at the cap", "[synthetic][atlas]")
{
    Scratch tmp;
    writeAtlasChain(tmp.path / "leaf.dds", {"RGBA"}, 256, 256, 9);
    writeDds(tmp.path / "red.dds", true);
    writeDds(tmp.path / "green.dds", false);
    writeDds(tmp.path / "blue.dds", false, 4, std::vector<uint32_t>(16, 0xffff0000u));
    writeDds(tmp.path / "white.dds", false, 4, std::vector<uint32_t>(16, 0xffffffffu));
    writeDds(tmp.path / "late.dds", false, 4, std::vector<uint32_t>(16, 0xff777777u));
    std::ofstream(tmp.path / "broken.dds", std::ios::binary) << "bad DDS";
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(tmp.path);
    const std::vector<std::string> seed{"late.dds", "green.dds", "red.dds", "leaf.dds"};
    const std::vector<std::string> paths{"leaf.dds", "broken.dds", "red.dds", "RED.DDS", "blue.dds", "missing.dds",
                                         "white.dds", "green.dds", "late.dds", "more.dds", "leaf.dds"};
    const std::vector<std::string> winners{"", "leaf.dds", "red.dds", "blue.dds", "white.dds", "green.dds"};
    AtlasOptions options{16, 6, AtlasKind::Diffuse, AtlasFormat::BC3};
    options.threads = 1;
    // The cooker persists identities only after a source has been stable for 250 ms.
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    AtlasReuse previous;
    previous.outputIndex = tmp.path / "seed.sidx";
    const auto old = BakeDistantTextureAtlas(vfs, seed, options, nullptr, &previous);
    REQUIRE(old.paths.size() == seed.size() + 1);
    old.Save(tmp.path / "seed.satl");
    world::SourceIdentity id;
    std::vector<uint8_t> bytes;
    REQUIRE(vfs.ReadOrMatch("red.dds", bytes, id, nullptr) == world::SourceRead::Read);

    AtlasReuse cold;
    cold.outputIndex = tmp.path / "cold.sidx";
    const auto expected = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &cold);
    REQUIRE(expected.paths == winners);
    // Without an index the baker reads each slice back immediately.
    // Compare that path with the one-device queue across bad and missing DDS files.
    CHECK(BakeDistantTextureAtlas(vfs, paths, options).pixels == expected.pixels);
    const auto index = read(cold.outputIndex);
    REQUIRE_FALSE(index.empty());
    for (auto threads : {1u, 2u, 8u})
    {
        options.threads = threads;
        // The devices come from the bakes before, from these workers and from the start of the program.
        std::jthread devices;
        if (threads == 8) devices = std::jthread([] { PrepareAtlasDevices(3); });
        for (bool fast : {false, true})
        {
            CAPTURE(threads, fast);
            AtlasReuse reuse;
            reuse.previousAtlas = tmp.path / "seed.satl";
            reuse.previousIndex = previous.outputIndex;
            reuse.outputIndex = tmp.path / "next.sidx";
            reuse.fastSources = fast;
            const auto result = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
            CHECK(result.paths == winners);
            CHECK(result.pixels == expected.pixels);
            CHECK(read(reuse.outputIndex) == index);
            CHECK(reuse.hits == 3); // An already-started late.dds must not count.
            CHECK(reuse.identityHits == (fast && id.volume ? 3u : 0u));
        }
    }
}

TEST_CASE("Skipping large DDS levels preserves the selected mip and every BC3 block", "[synthetic][atlas]")
{
    Scratch temp;
    const auto file = temp.path / "chain.dds";
    writeDds(file, false, 32, std::vector<uint32_t>(32 * 32, 0xff0000ffu));
    {
        std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        for (auto [word, value] : {std::pair{2, 0x2100fu}, {7, 6u}, {27, 0x401008u}})
            f.seekp(word * 4).write(reinterpret_cast<const char *>(&value), 4);
        f.seekp(0, std::ios::end);
        for (unsigned n = 16; n; n /= 2)
        {
            std::vector<uint32_t> mip(n * n, n == 8 ? 0xff00ff00u : 0xffff0000u);
            f.write(reinterpret_cast<const char *>(mip.data()), mip.size() * 4);
        }
    }
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::array<std::string, 1> paths{"chain.dds"};
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        AtlasOptions options{8, 2, AtlasKind::Diffuse, format};
        const auto limited = BakeDistantTextureAtlas(vfs, paths, options);
        REQUIRE(limited.paths.size() == 2);
        // Grass candidates upload all levels, but cannot crop an 8px square.
        options.grassCandidates = paths;
        CHECK(limited.pixels == BakeDistantTextureAtlas(vfs, paths, options).pixels);
        if (format == AtlasFormat::RGBA8)
            CHECK(limited.pixels[limited.pixels.size() / 2 + 1] == 255);
    }
}
TEST_CASE("Unicode atlas paths preserve diffuse and normal data and reject damaged files", "[synthetic][atlas]")
{
    Scratch temp;
    const auto cache = temp.path / L"Été-Игрок-天空";
    REQUIRE(fs::create_directory(cache));
    writeDds(temp.path / "red.dds", true);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::vector<std::string> paths{"red.dds"};
    for (auto kind : {AtlasKind::Diffuse, AtlasKind::Normal}) {
        const auto path = cache / (kind == AtlasKind::Diffuse ? L"地形_diffuse.satl" : L"地形_normal.satl");
        auto atlas = BakeDistantTextureAtlas(vfs, paths, {16, 4, kind, AtlasFormat::BC3});
        REQUIRE(atlas.paths.size() == 2);
        CHECK_THROWS(SnanTextureAtlas::Load(path));
        atlas.Save(path);
        auto restored = SnanTextureAtlas::Load(path);
        REQUIRE(restored.kind == kind);
        CHECK(restored.paths == atlas.paths);
        CHECK(restored.pixels == atlas.pixels);
        AtlasUpload upload(std::move(restored));
        CHECK_THROWS_AS(upload.Upload(nullptr), std::invalid_argument);
        const auto views = upload.Upload(CreateAtlasDevice().Get());
        REQUIRE(views[0]);
        fs::resize_file(path, fs::file_size(path) - 1);
        CHECK_THROWS(SnanTextureAtlas::Load(path));
        fs::resize_file(path, 0);
        CHECK_THROWS(SnanTextureAtlas::Load(path));
    }
}

TEST_CASE("An unsupported diffuse array reports the CreateTexture2D failure", "[synthetic][atlas]")
{
    // WARP feature level 9_3 has no texture arrays. Exercise the actual HRESULT
    // path with eight bytes of texels instead of deliberately exhausting VRAM.
    const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_9_3;
    ComPtr<ID3D11Device> device;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &level, 1,
                                        D3D11_SDK_VERSION, &device, nullptr, nullptr)));
    SnanTextureAtlas atlas;
    atlas.sliceSize = 1;
    atlas.paths = {"", "textures\\rock.dds"};
    atlas.pixels.resize(8, 255);
    AtlasUpload upload(std::move(atlas));
    try {
        (void)upload.Upload(device.Get());
        FAIL("An unsupported array cannot produce usable diffuse views");
    } catch (const std::runtime_error &e) {
        CHECK(std::string_view(e.what()).starts_with("Upload texture array failed (HRESULT 0x"));
    }
}

TEST_CASE("DDS blit, fallback, generated mips and array round trip", "[synthetic]")
{
    Scratch temp;
    writeDds(temp.path / "red.dds", true);
    writeDds(temp.path / "green.dds", false);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    std::vector<std::string> paths{"missing", "red.dds", "green.dds", "RED.DDS"};
    auto atlas = BakeDistantTextureAtlas(vfs, paths, {2, 4, AtlasKind::Diffuse});
    REQUIRE(atlas.paths.size() == 3);
    CHECK(atlas.FindSlice("missing") == 0);
    CHECK(atlas.FindSlice("RED.dds") == 1);
    const size_t stride = 20;
    REQUIRE(atlas.pixels.size() == 3 * stride);
    CHECK(std::all_of(atlas.pixels.begin(), atlas.pixels.begin() + stride, [](auto c) { return c == 255; }));
    for (size_t i = stride; i < 2 * stride; i += 4)
    {
        CHECK(atlas.pixels[i] == 255);
        CHECK(atlas.pixels[i + 1] == 0);
        CHECK(atlas.pixels[i + 2] == 0);
        CHECK(atlas.pixels[i + 3] == 255);
    }
    CHECK(atlas.pixels[2 * stride + 1] == 0);
    CHECK(atlas.pixels[2 * stride + 5] == 255);
    CHECK(atlas.pixels.back() == 255);
    CHECK(atlas.pixels[2 * stride + 17] >= 127);
    CHECK(atlas.pixels[2 * stride + 17] <= 128);
    atlas.Save(temp.path / "tiny.satl");
    auto restored = SnanTextureAtlas::Load(temp.path / "tiny.satl");
    CHECK(restored.pixels == atlas.pixels);
    CHECK(restored.paths == atlas.paths);
    checkUpload(restored);
    auto normal = BakeDistantTextureAtlas(vfs, paths, {1, 1, AtlasKind::Normal});
    CHECK(normal.pixels == std::vector<uint8_t>{128, 128, 255, 255});
    checkUpload(normal);
    fs::resize_file(temp.path / "tiny.satl", 23);
    CHECK_THROWS(SnanTextureAtlas::Load(temp.path / "tiny.satl"));

    // GPU BC3 (DXT5) compression: 4x smaller than RGBA8, preserves full mips & uploads as DXGI_FORMAT_BC3_UNORM.
    auto bc3Atlas = BakeDistantTextureAtlas(vfs, paths, {16, 4, AtlasKind::Diffuse, AtlasFormat::BC3});
    auto rgbaAtlas = BakeDistantTextureAtlas(vfs, paths, {16, 4, AtlasKind::Diffuse, AtlasFormat::RGBA8});
    REQUIRE(bc3Atlas.paths.size() == 3);
    REQUIRE(bc3Atlas.format == AtlasFormat::BC3);
    CHECK(bc3Atlas.pixels.size() * 3 < rgbaAtlas.pixels.size()); // ~4x smaller at 16x16 (16, 8, 4, 2, 1 mips)
    bc3Atlas.Save(temp.path / "bc3.satl");
    auto bc3Loaded = SnanTextureAtlas::Load(temp.path / "bc3.satl");
    CHECK(bc3Loaded.format == AtlasFormat::BC3);
    CHECK(bc3Loaded.pixels == bc3Atlas.pixels);
    CHECK(bc3Loaded.paths == bc3Atlas.paths);
    {
        auto device = CreateAtlasDevice();
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        bc3Loaded.UploadToD3D11TextureArray(device.Get(), tex, srv);
        D3D11_TEXTURE2D_DESC desc{};
        tex->GetDesc(&desc);
        CHECK(desc.Format == DXGI_FORMAT_BC3_UNORM);
        CHECK(desc.ArraySize == 3);
        CHECK(desc.Width == 16);
        CHECK(desc.MipLevels == 5);

        // Half size starts at the second stored level.
        ComPtr<ID3D11DeviceContext> context;
        device->GetImmediateContext(&context);
        const auto views = bc3Loaded.UploadToD3D11TextureArrays(device.Get(), true);
        ComPtr<ID3D11Resource> resource;
        views[0]->GetResource(&resource);
        ComPtr<ID3D11Texture2D> half, read;
        REQUIRE(SUCCEEDED(resource.As(&half)));
        half->GetDesc(&desc);
        CHECK(desc.Width == 8);
        CHECK(desc.MipLevels == 4);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(device->CreateTexture2D(&desc, nullptr, &read)));
        context->CopyResource(read.Get(), half.Get());
        const size_t sliceSpan = bc3Loaded.pixels.size() / bc3Loaded.paths.size();
        for (UINT slice = 0; slice < desc.ArraySize; ++slice) {
            D3D11_MAPPED_SUBRESOURCE map{};
            const auto at = D3D11CalcSubresource(0, slice, desc.MipLevels);
            REQUIRE(SUCCEEDED(context->Map(read.Get(), at, D3D11_MAP_READ, 0, &map)));
            CHECK(std::memcmp(map.pData, bc3Loaded.pixels.data() + slice * sliceSpan + 256, 32) == 0);
            context->Unmap(read.Get(), at);
        }
    }
}
TEST_CASE("BC3 alpha endpoints cover every block in each packed mip", "[synthetic][bc3-chain]")
{
    Scratch temp;
    world::VirtualFileSystem files;
    files.MountLooseRoot(temp.path);
    const std::array<std::string, 1> paths{"blocks.dds"};
    for (const unsigned size : {4u, 16u, 128u})
    {
        CAPTURE(size);
        std::mt19937 rng(149);
        std::vector<uint32_t> data(size * size);
        for (auto &pixel : data) pixel = rng();
        writeDds(temp.path / paths.front(), false, size, data);
        // A plain normal texture keeps its alpha and uses the same mip filter
        // in both formats. Compare every block to the uncompressed mip.
        const auto raw = BakeDistantTextureAtlas(files, paths, {size, 2, AtlasKind::Normal, AtlasFormat::RGBA8});
        const AtlasOptions options{size, 2, AtlasKind::Normal, AtlasFormat::BC3};
        const auto bc3 = BakeDistantTextureAtlas(files, paths, options);
        // A single slice has no next job to trigger its readback.
        AtlasReuse reuse;
        CHECK(BakeDistantTextureAtlas(files, paths, options, nullptr, &reuse).pixels == bc3.pixels);
        REQUIRE(raw.paths.size() == 2);
        REQUIRE(raw.paths == bc3.paths);
        size_t start = raw.pixels.size() / 2, block = bc3.pixels.size() / 2;
        for (unsigned n = size; n; n /= 2)
        {
            REQUIRE(start + n * n * 4 <= raw.pixels.size());
            for (unsigned y = 0; y < n; y += 4)
                for (unsigned x = 0; x < n; x += 4)
                {
                    unsigned lo = 255, hi = 0;
                    for (unsigned j = y; j < std::min(n, y + 4); ++j)
                        for (unsigned i = x; i < std::min(n, x + 4); ++i)
                        {
                            const unsigned a = raw.pixels[start + 4 * (n * j + i) + 3];
                            lo = std::min(lo, a);
                            hi = std::max(hi, a);
                        }
                    REQUIRE(block + 16 <= bc3.pixels.size());
                    CHECK(bc3.pixels[block] == hi);
                    CHECK(bc3.pixels[block + 1] == lo);
                    block += 16;
                }
            start += n * n * 4;
        }
        CHECK(block == bc3.pixels.size());
        CHECK(start == raw.pixels.size());
    }
}

TEST_CASE("Banked SATL round trip and D3D11 array boundaries", "[synthetic]")
{
    Scratch temp;
    const auto path = temp.path / "banked.satl";
    auto device = CreateAtlasDevice();
    for (const auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        SnanTextureAtlas atlas;
        atlas.sliceSize = 4;
        atlas.format = format;
        atlas.paths.resize(kAtlasBankSize + 1);
        atlas.paths.back() = "overflow.dds";
        const size_t stride = format == AtlasFormat::BC3 ? 3 * 16 : (16 + 4 + 1) * 4;
        atlas.pixels.resize(stride * atlas.paths.size());
        atlas.pixels[kAtlasBankSize * stride] = 123;
        atlas.Save(path);
        const auto loaded = SnanTextureAtlas::Load(path);
        CHECK(loaded.FindSlice("overflow.dds") == kAtlasBankSize);
        CHECK(loaded.pixels == atlas.pixels);
        auto views = loaded.UploadToD3D11TextureArrays(device.Get());
        for (size_t i = 0; i < views.size(); ++i)
        {
            REQUIRE(views[i].Get() != nullptr);
            D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
            views[i]->GetDesc(&desc);
            CHECK(desc.Texture2DArray.ArraySize == (i ? 1u : kAtlasBankSize));
            CHECK(desc.Texture2DArray.MipLevels == 3);
        }
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        CHECK_THROWS(loaded.UploadToD3D11TextureArray(device.Get(), tex, srv));
        fs::resize_file(path, fs::file_size(path) - 1);
        CHECK_THROWS(SnanTextureAtlas::Load(path));
        atlas.paths.resize(kMaxAtlasSlices + 1);
        atlas.pixels.resize(stride * atlas.paths.size());
        CHECK_THROWS_AS(atlas.Save(path), std::invalid_argument);
    }
}
TEST_CASE("Rest-pose pines retain upright geometry and alpha-tested multi-LOD foliage", "[tree-corpus]")
{
    const fs::path mo2 = L"D:/Lorerim";
    const auto stock = mo2 / "Stock Game/Data";
    const std::string path = "meshes\\landscape\\trees\\treepineforest01.nif";
    world::VirtualFileSystem vfs;
    SECTION("Stock Skyrim pine")
    {
        if (!fs::exists(stock / "Skyrim - Meshes1.bsa")) SKIP("Stock Skyrim mesh archives unavailable");
        MountStockData(vfs, stock, false);
    }
    SECTION("Happy Little Trees pine")
    {
        const auto mod = mo2 / "mods/Happy Little Trees";
        if (!fs::exists(mod / path)) SKIP("Happy Little Trees unavailable");
        vfs.MountLooseRoot(mod);
    }
    std::vector<uint8_t> bytes;
    REQUIRE(vfs.ReadFile(path, bytes));
    uint64_t hash{};
    std::string error;
    std::vector<RawSubmeshInput> shapes;
    INFO(error);
    std::vector<RawSubmeshInput> rigid;
    (void)LoadNifFromMemory(bytes, path, {}, rigid, hash);
    REQUIRE(LoadNifFromMemory(bytes, path, {.skipSkinned = false}, shapes, hash, &error));
    REQUIRE(shapes.size() > rigid.size());
    for (const auto& shape : shapes)
    {
        REQUIRE_FALSE(shape.indices.empty());
        CHECK(std::ranges::all_of(shape.indices, [&](auto i) { return i < shape.vertices.size(); }));
        CHECK(std::ranges::all_of(shape.vertices, [](const auto& v) {
            const auto finite = [](float x) { return std::isfinite(x); };
            return std::ranges::all_of(v.position, finite) && std::ranges::all_of(v.uv, finite) &&
                   std::ranges::all_of(v.normal, finite);
        }));
        CHECK(std::ranges::any_of(shape.vertices, [](const auto& v) { return v.uv[0] != 0 || v.uv[1] != 0; }));
        CHECK(std::ranges::any_of(shape.vertices, [](const auto& v) {
            return std::abs(v.normal[0]) + std::abs(v.normal[1]) + std::abs(v.normal[2]) > 0.9f;
        }));
    }
    Scratch temp;
    SwldWorldData scene;
    scene.meshes = {{path, world::FormType::Tree}};
    WorldCookManifest manifest;
    REQUIRE(CookWorld(scene, vfs, temp.path, {}, manifest).cooked == 1);
    SnanAsset asset;
    REQUIRE(LoadSnanFile(temp.path / manifest.meshes.front().snanRelPath, asset));
    REQUIRE(ValidateSnanAsset(asset).ok);
    CHECK(asset.aabbMax[2] > 100);
    CHECK(asset.aabbMax[2] - asset.aabbMin[2] > asset.aabbMax[0] - asset.aabbMin[0]);
    CHECK(std::ranges::any_of(asset.clusters, [](const auto& c) { return UnpackClusterLodLevel(c.packedMeta) > 0; }));
    constexpr auto flags = kMaterialFlagAlphaTest | kMaterialFlagFoliage;
    CHECK(std::ranges::any_of(asset.materials, [&](const auto& m) { return (m.flags & flags) == flags; }));

    // A previously rigid-only record for the same bytes must not shadow a rest-pose recipe.
    auto loose = temp.path / "data";
    fs::create_directories(loose / "actors/trees");
    {
        std::ofstream out(loose / "pine.nif", std::ios::binary);
        REQUIRE(out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()).good());
    }
    fs::copy_file(loose / "pine.nif", loose / "actors/trees/pine.nif");
    world::VirtualFileSystem aliases;
    aliases.MountLooseRoot(loose);
    scene.meshes = {{"pine.nif", world::FormType::Static}};
    CookWorld(scene, aliases, temp.path / "aliases", {}, manifest);
    auto rigidStatus = manifest.meshes[0].status;
    if (rigid.empty()) REQUIRE(rigidStatus == CookStatus::SkippedNonRenderable);
    scene.meshes = {{"pine.nif", world::FormType::Tree}, {"actors/trees/pine.nif", world::FormType::Tree}};
    CookWorld(scene, aliases, temp.path / "aliases", {}, manifest);
    REQUIRE(manifest.meshes[0].status == CookStatus::Cooked);
    CHECK(manifest.meshes[0].submeshCount == shapes.size());
    CHECK(manifest.meshes[1].submeshCount == rigid.size());

}
TEST_CASE("LoreRim Dragonsreach has a complete set of renderable building pieces", "[city-corpus]")
{
    const fs::path mo2 = L"D:/Lorerim";
    if (!fs::exists(mo2 / "profiles/UltraHillclimb/modlist.txt")) SKIP("LoreRim profile unavailable");
    world::VirtualFileSystem vfs;
    const auto profile = world::MountMo2Profile(vfs, {mo2, "UltraHillclimb"});
    std::vector<world::CityBuilding> plans;
    auto scene = world::ScanWorldspace(profile.plugins, 0x3c, profile.omittedRecords, &plans);
    PrepareCityBuildings(scene, plans, vfs);
    auto castle = std::ranges::find_if(plans, [](const auto &p) { return p.proxy.formId == 0x5d2be; });
    REQUIRE(castle != plans.end());
    INFO(castle->rejection);
    REQUIRE(castle->rejection.empty());
    REQUIRE(castle->parts.size() == 4);
    REQUIRE(castle->dependencies.size() == 2);
    // Cook only the proposed buildings, without requiring a GPU or reprocessing the profile.
    SwldWorldData subset;
    std::vector<size_t> indices;
    for (auto &plan : plans)
    {
        if (!plan.rejection.empty()) continue;
        indices.push_back(plan.proxy.meshIndex);
        subset.meshes.push_back(scene.meshes.at(plan.proxy.meshIndex));
        for (auto *group : {&plan.parts, &plan.dependencies})
            for (auto &part : *group)
            {
                indices.push_back(part.instance.meshIndex);
                auto alternate = scene.alternateMeshes.find(part.instance.meshIndex);
                if (alternate != scene.alternateMeshes.end())
                    subset.alternateMeshes.emplace(uint32_t(subset.meshes.size()), alternate->second);
                subset.meshes.push_back(scene.meshes.at(part.instance.meshIndex));
            }
    }
    Scratch temp;
    WorldCookManifest manifest, cooked;
    REQUIRE(CookWorld(subset, vfs, temp.path, {}, cooked).failed == 0);
    manifest.meshes.resize(scene.meshes.size());
    for (size_t i = 0; i != indices.size(); ++i)
        manifest.meshes.at(indices[i]) = cooked.meshes.at(i);
    SnanTextureAtlas diffuse;
    diffuse.paths.push_back({});
    for (const auto &path : cooked.diffusePaths)
        if (vfs.Exists(path)) diffuse.paths.push_back(path);
    SnanTextureAtlas normal;
    normal.kind = AtlasKind::Normal;
    normal.paths.push_back({});
    for (const auto &path : cooked.normalPaths)
        if (vfs.Exists(path)) normal.paths.push_back(path);
    auto porch = std::ranges::find_if(plans, [](const auto &p) { return p.keepAnchor && p.proxy.formId == 0x90baf; });
    if (porch != plans.end())
    {
        INFO(porch->rejection);
        REQUIRE(porch->rejection.empty());
        REQUIRE(porch->parts.size() == 3);
        CHECK(porch->parts[1].instance.meshIndex == porch->parts[2].instance.meshIndex);
        for (const auto &part : porch->parts)
        {
            const auto &m = manifest.meshes.at(part.instance.meshIndex);
            SnanAsset asset;
            REQUIRE(LoadSnanFile(temp.path / m.snanRelPath, asset));
            REQUIRE(asset.sourceHash != part.sourceHash);
            CHECK(asset.sourceHash == m.sourceHash);
            REQUIRE(asset.materials.size() == 4);
            for (const auto &swap : part.alternateTextures)
            {
                const auto &mat = asset.materials.at(swap.index);
                CHECK(mat.diffusePath == swap.diffuse);
                CHECK(mat.normalPath == swap.normal);
                CHECK(mat.maskOrGlowPath == swap.mask);
                CHECK(mat.envMapPath == swap.environment);
            }
        }
        // A failed normal atlas must never leave a partial porch or undo the stock replacement.
        auto copy = scene;
        auto alternatives = plans;
        ApplyCityBuildings(copy, alternatives, manifest, diffuse);
        for (const auto &part : porch->parts)
            CHECK(std::ranges::count(copy.instances, part.instance.formId, &world::WorldInstance::formId) == 0);
        CHECK(std::ranges::count(copy.instances, 0x1cd26u, &world::WorldInstance::formId) == 1);
        auto onlyPorch = *porch;
        ApplyCityBuildings(scene, std::span(&onlyPorch, 1), manifest, diffuse, &normal);
        CHECK_FALSE(onlyPorch.rejection.empty());
    }
    const auto report = ApplyCityBuildings(scene, plans, manifest, diffuse, &normal);
    if (porch != plans.end())
    {
        INFO(report);
        REQUIRE(porch->rejection.empty());
        for (const auto &part : porch->parts)
            CHECK(std::ranges::count(scene.instances, part.instance.formId, &world::WorldInstance::formId) == 1);
    }
    std::printf("%s", report.c_str());
    INFO(report);
    REQUIRE(castle->rejection.empty());
    CHECK(std::ranges::find(scene.instances, 0x5d2beu, &world::WorldInstance::formId) == scene.instances.end());
    for (auto id : {0x56ac0u, 0x56abfu, 0x56ac2u, 0x8fc42u, 0x5d2bfu, 0x5d2c0u})
        CHECK(std::ranges::count(scene.instances, id, &world::WorldInstance::formId) == 1);
}

TEST_CASE("City substitutions are atomic after mesh cooking and atlas selection", "[synthetic][city]")
{
    SwldWorldData scene;
    scene.worldspaceFormId = 60;
    scene.meshes = {{"meshes\\proxy.nif"}, {"meshes\\roof.nif"}, {"meshes\\hall.nif"}, {"meshes\\base.nif"}};
    world::WorldInstance p{21, 30, 0, 60};
    p.cellX = 6;
    p.cellY = -3;
    world::WorldInstance base{22, 31, 3, 60};
    scene.instances = {p, base};
    world::CityBuilding proposal{p};
    proposal.proxySourceHash = 10;
    proposal.parts = {{{10, 40, 1, 77}, "meshes\\roof.nif", 11}, {{11, 41, 2, 77}, "meshes\\hall.nif", 12}};
    proposal.dependencies = {{base, "meshes\\base.nif", 13}};
    WorldCookManifest manifest;
    manifest.meshes.resize(4);
    for (size_t i = 0; i != 4; ++i)
    {
        auto &m = manifest.meshes[i];
        m.status = CookStatus::CacheHit;
        m.sourceHash = 10 + i;
        m.snanRelPath = "asset.snan";
        m.diskBytes = 512;
        m.clusterCount = 1;
        m.diffusePaths.push_back("wall.dds");
    }
    SnanTextureAtlas diffuse;
    diffuse.paths = {"", "wall.dds"};
    auto apply = [&] { return ApplyCityBuildings(scene, std::span(&proposal, 1), manifest, diffuse); };
    // Catch2 needs to discover every sibling section before leaving the test.
    bool alreadyChecked = false;
    SECTION("attachment preserves the complete anchor and needs both cooked assets")
    {
        scene.stats.statics = 2;
        proposal.keepAnchor = true;
        SECTION("both pieces count as additions")
        {
            proposal.dependencies = {{p, scene.meshes[0].path, 10}};
            const auto report = apply();
            CHECK(report.contains("0 of 0 proxies replaced with 0 detailed placements"));
            CHECK(report.contains("1 of 1 anchors supplemented; 2 total placements added"));
            REQUIRE(scene.instances.size() == 4);
            CHECK(scene.instances[2] == p);
            CHECK(scene.instances[3] == base);
            CHECK(scene.stats.statics == 4);
            alreadyChecked = true;
        }
        SECTION("failed second piece retains entire original")
        {
            proposal.dependencies = {{p, scene.meshes[0].path, 10}};
            manifest.meshes[2].clusterCount = 0;
            CHECK(apply().contains("retained"));
            REQUIRE(scene.instances.size() == 2);
            CHECK(scene.instances[0] == p);
            CHECK(scene.instances[1] == base);
            alreadyChecked = true;
        }
        proposal.parts.resize(1);
        proposal.dependencies = {{p, scene.meshes[0].path, 10}};
        SECTION("verified attachment and unchanged full parent")
        {
            const auto report = apply();
            CHECK(report.contains("0 of 0 proxies replaced with 0 detailed placements"));
            CHECK(report.contains("1 of 1 anchors supplemented; 1 total placements added"));
            CHECK(report.contains("supplemented 0000000A"));
            REQUIRE(scene.instances.size() == 3);
            CHECK(scene.instances[0].worldspaceFormId == 60);
            CHECK(scene.instances[0].cellX == p.cellX);
            CHECK(scene.instances[0].cellY == p.cellY);
            CHECK(scene.instances[1] == p);
            CHECK(scene.instances[2] == base);
            CHECK(scene.stats.active == 3);
            CHECK(scene.stats.statics == 3);
            alreadyChecked = true;
        }
        SECTION("failed anchor") { manifest.meshes[0].status = CookStatus::Failed; }
        SECTION("stale attachment") { ++manifest.meshes[1].sourceHash; }
        SECTION("stale anchor") { ++manifest.meshes[0].sourceHash; }
        SECTION("missing attachment slice") { manifest.meshes[1].diffusePaths.push_back("missing.dds"); }
        SECTION("unavailable anchor slice") { manifest.meshes[0].diffusePaths.push_back("missing.dds"); }
        SECTION("empty attachment") { manifest.meshes[1].clusterCount = 0; }
        SECTION("missing dependency") { proposal.dependencies.clear(); }
        SECTION("duplicate identity") { proposal.parts[0].instance.formId = base.formId; }
    }
    SECTION("one missing NIF never enters the manifest")
    {
        Scratch temp;
        world::VirtualFileSystem vfs;
        fs::create_directory(temp.path / "meshes");
        fs::copy_file(fs::path(PROJECT_ROOT) / "third_party/nifly/tests/input/TestNifFile_Static_SE.nif",
                      temp.path / "meshes/proxy.nif");
        vfs.MountLooseRoot(temp.path);
        PrepareCityBuildings(scene, std::span(&proposal, 1), vfs);
        REQUIRE_FALSE(proposal.rejection.empty());
    }
    SECTION("one failed part") { manifest.meshes[2].status = CookStatus::Failed; }
    SECTION("all FX or skinned") { manifest.meshes[1].status = CookStatus::SkippedNonRenderable; }
    SECTION("missing tower dependency") { manifest.meshes[3].clusterCount = 0; }
    SECTION("tower dependency moved") { scene.instances[1].pos[0] += 1; base = scene.instances[1]; }
    SECTION("proxy changed during cooking") { ++manifest.meshes[0].sourceHash; }
    SECTION("winning mesh changed during cooking") { ++manifest.meshes[1].sourceHash; }
    SECTION("unavailable atlas slice") { manifest.meshes[2].diffusePaths.push_back("missing.dds"); }
    SECTION("complete group uses the same parent exclusion cell")
    {
        CHECK(apply().contains("replaced 0000000A"));
        REQUIRE(scene.instances.size() == 3);
        CHECK(scene.instances[2] == base);
        for (size_t i = 0; i != 2; ++i)
        {
            const auto &r = scene.instances[i];
            CHECK(r.formId == 10 + i);
            CHECK(r.worldspaceFormId == 60);
            CHECK(r.cellX == p.cellX);
            CHECK(r.cellY == p.cellY);
        }
        Scratch temp;
        world::SaveSwldFile(temp.path / "city.swld", scene);
        CHECK(world::LoadSwldFile(temp.path / "city.swld").instances == scene.instances);
        alreadyChecked = true;
    }
    if (alreadyChecked) return;
    CHECK(apply().contains("retained"));
    REQUIRE(scene.instances.size() == 2);
    CHECK(scene.instances[0] == p);
    CHECK(scene.instances[1] == base);
}

TEST_CASE("Full Tamriel cook and incremental replay", "[corpus]")
{
    const fs::path data = L"D:/Lorerim/Stock Game/Data";
    const auto swld = fs::path(PROJECT_ROOT) / "out/build/stage2_world/tamriel.swld";
    if (!fs::exists(swld) || !fs::exists(data / "Skyrim - Meshes0.bsa") || !fs::exists(data / "Skyrim - Meshes1.bsa"))
        SKIP("Stock meshes or Tamriel SWLD unavailable");
    const auto world = world::LoadSwldFile(swld);
    world::VirtualFileSystem vfs;
    vfs.MountArchive(data / "Skyrim - Meshes0.bsa");
    vfs.MountArchive(data / "Skyrim - Meshes1.bsa");
    const auto cache = fs::path(PROJECT_ROOT) / "out/build/stage2_pipeline/tamriel_cache";
    CookWorldOptions opts;
    opts.forceRebuild = true;
    WorldCookManifest manifest;
    auto cold = CookWorld(world, vfs, cache, opts, manifest);
    std::printf("Cold %.3f ms; meshes %llu cooked %llu hits %llu skipped %llu failed %llu clusters %llu bytes %llu\n",
                cold.wallTimeMs, cold.totalMeshes, cold.cooked, cold.cacheHits, cold.skippedNonRenderable, cold.failed,
                cold.totalClusters, cold.totalDiskBytes);
    REQUIRE(cold.totalMeshes == world.meshes.size());
    CHECK(cold.cooked + cold.cacheHits > 0.85 * cold.totalMeshes);
    CHECK(cold.totalMeshes == cold.cooked + cold.cacheHits + cold.skippedNonRenderable + cold.failed);
    for (size_t i = 0; i < manifest.meshes.size(); ++i)
        if (manifest.meshes[i].status == CookStatus::Failed)
        {
            INFO(world.meshes[i].path);
            INFO(manifest.meshes[i].error);
            std::printf("Failed %s - %s\n", world.meshes[i].path.c_str(), manifest.meshes[i].error.c_str());
            CHECK_FALSE(vfs.Exists(world.meshes[i].path)); // Present, renderable stock meshes must cook.
        }
    opts.forceRebuild = false;
    auto warm = CookWorld(world, vfs, cache, opts, manifest);
    std::printf("Warm %.3f ms; hits %llu, skipped %llu, failed %llu\n", warm.wallTimeMs, warm.cacheHits,
                warm.skippedNonRenderable, warm.failed);
    CHECK(warm.cacheHits == cold.cooked + cold.cacheHits);
    CHECK(warm.cooked == 0);
    CHECK(warm.skippedNonRenderable == cold.skippedNonRenderable);
    CHECK(warm.failed == cold.failed);
    CHECK(warm.totalDiskBytes == cold.totalDiskBytes);
    CHECK(warm.wallTimeMs < 1000);
    auto saved = LoadWorldCookManifest(cache / "tamriel.sman");
    REQUIRE(saved.meshes.size() == world.meshes.size());
    REQUIRE(saved.diffusePaths == manifest.diffusePaths);
    REQUIRE_FALSE(saved.normalPaths.empty());
    const fs::path tex = L"E:/Nolvus/Instances/Nolvus Awakening/STOCK GAME/Data";
    if (!fs::exists(tex / "Skyrim - Textures0.bsa"))
    {
        WARN("Texture archives unavailable; mesh benchmark completed");
        return;
    }
    world::VirtualFileSystem textures;
    MountStockData(textures, tex, true);
    const auto start = std::chrono::steady_clock::now();
    auto atlas = BakeDistantTextureAtlas(textures, saved.diffusePaths, {256, 257, AtlasKind::Diffuse});
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("Diffuse atlas %zu slices (including fallback), %zu bytes, %.3f ms\n", atlas.paths.size(),
                atlas.pixels.size(), ms);
    REQUIRE(atlas.paths.size() == 257);
    auto path = cache / "tamriel_diffuse.satl";
    atlas.Save(path);
    auto loaded = SnanTextureAtlas::Load(path);
    REQUIRE(loaded.paths == atlas.paths);
    REQUIRE(loaded.pixels == atlas.pixels);
    checkUpload(loaded);
}

namespace
{
// Decode both BC3 endpoints and indices so coverage and colour are checked after compression.
std::array<unsigned, 2> greenAlpha(const uint8_t *mip, unsigned size, unsigned x, unsigned y, AtlasFormat format)
{
    if (format == AtlasFormat::RGBA8)
    {
        const auto *t = mip + 4 * (y * size + x);
        return {t[1], t[3]};
    }
    const uint8_t *b = mip + 16 * ((y / 4) * ((size + 3) / 4) + x / 4);
    unsigned i = (y % 4) * 4 + x % 4;
    uint64_t indices = 0;
    std::memcpy(&indices, b + 2, 6);
    unsigned k = unsigned((indices >> (3 * i)) & 7);
    unsigned alpha;
    if (k < 2) alpha = b[k];
    else if (b[0] > b[1]) alpha = ((8 - k) * b[0] + (k - 1) * b[1]) / 7;
    else if (k < 6) alpha = ((6 - k) * b[0] + (k - 1) * b[1]) / 5;
    else alpha = k == 6 ? 0u : 255u;

    auto green = [&](unsigned at) {
        unsigned v = ((b[at] | (b[at + 1] << 8)) >> 5) & 63;
        return (v << 2) | (v >> 4);
    };
    unsigned g0 = green(8), g1 = green(10);
    unsigned g[] = {g0, g1, (2 * g0 + g1) / 3, (g0 + 2 * g1) / 3};
    return {g[(b[12 + i / 4] >> (2 * (i % 4))) & 3], alpha};
}
}

TEST_CASE("Grass-only UV eligibility excludes half-mapped and shared textures", "[synthetic][grass]")
{
    SgrsGrassCache grass;
    auto mesh = [&](const char *path, float v) {
        auto &m = grass.meshes.emplace_back();
        m.diffusePath = path;
        m.vertexOffset = uint32_t(grass.vertices.size());
        m.vertexCount = 3;
        for (float y : {0.f, 0.f, v}) grass.vertices.emplace_back().uvHalf = PackHalf2(0.f, y);
    };
    mesh("textures/leaf.dds", 1.f);
    mesh("textures/shared.dds", 1.f);
    mesh("textures/partial.dds", 1.f);
    mesh("textures/partial.dds", .5f);
    mesh("textures/tiled.dds", 2.f);
    const std::array<std::string, 1> usedByObjects{"SHARED.DDS"};
    CHECK(FullHeightGrassTextures(grass, usedByObjects) == std::vector<std::string>{"textures\\leaf.dds"});
    CHECK(GrassOnlyTextures(grass, usedByObjects) == std::vector<std::string>{
        "textures\\leaf.dds", "textures\\partial.dds", "textures\\tiled.dds"});

    // Shared complex grass sheets stay uncropped in diffuse.satl and get flagged for UV halving.
    grass.meshes[0].flags = kSgrsMeshComplex; // leaf.dds (grass-only)
    grass.meshes[1].flags = kSgrsMeshComplex | kSgrsMeshSphereNormals; // shared.dds (shared with objects)
    grass.meshes[2].flags = kSgrsMeshSphereNormals; // partial.dds (non-complex)
    CHECK(MarkUncroppedComplexGrass(grass, usedByObjects) == 1);
    CHECK((grass.meshes[0].flags & kSgrsMeshUncroppedComplex) == 0u);
    CHECK((grass.meshes[1].flags & kSgrsMeshUncroppedComplex) == kSgrsMeshUncroppedComplex);
    CHECK((grass.meshes[2].flags & kSgrsMeshUncroppedComplex) == 0u);
    CHECK(MarkUncroppedComplexGrass(grass, usedByObjects) == 0);
    // Unsharing clears the flag again.
    CHECK(MarkUncroppedComplexGrass(grass, {}) == 1);
    CHECK((grass.meshes[1].flags & kSgrsMeshUncroppedComplex) == 0u);
}

TEST_CASE("Stacked grass crops only confirmed diffuse stacks and invalidates reuse in both directions",
          "[synthetic][grass][cutout]")
{
    Scratch scratch;
    // The bottom half is a flat tangent-space normal with a low specular mask.
    constexpr unsigned size = 16;
    std::vector<uint32_t> data(2 * size * size, 0x0aff8080u);
    for (unsigned y = 0; y < size; ++y)
        for (unsigned x = 0; x < size; ++x)
            data[y * size + x] = x < size / 2 ? 0xff00ff00u : 0u;
    writeDds(scratch.path / "stack.dds", false, size, data, size * 2);
    writeDds(scratch.path / "square.dds", false, size, std::span(data).first(size * size));
    std::fill(data.begin() + size * size, data.end(), 0x0a002040u);
    writeDds(scratch.path / "dark.dds", false, size, data, size * 2);
    std::fill(data.begin() + size * size, data.end(), 0xffff8080u);
    writeDds(scratch.path / "opaque.dds", false, size, data, size * 2);
    const std::array<std::string, 4> paths{"stack.dds", "square.dds", "dark.dds", "opaque.dds"};
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        AtlasOptions opts{size, 5, AtlasKind::Diffuse, format};
        AtlasReuse reuse;
        reuse.outputIndex = scratch.path / "ordinary.sidx";
        const auto plain = BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse);
        REQUIRE(plain.paths.size() == 5);
        const size_t stride = plain.pixels.size() / plain.paths.size();
        CHECK(greenAlpha(plain.pixels.data() + stride, size, 3, 14, format)[1] < 64);
        reuse.previousAtlas = scratch.path / "ordinary.satl";
        plain.Save(reuse.previousAtlas);
        reuse.previousIndex = reuse.outputIndex;
        reuse.outputIndex = scratch.path / "grass.sidx";
        opts.grassCandidates = paths;
        const auto cropped = BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse);
        CHECK(reuse.hits == 0);
        REQUIRE(cropped.pixels.size() == plain.pixels.size());
        auto [green, alpha] = greenAlpha(cropped.pixels.data() + stride, size, 3, 14, format);
        CHECK(green == 255);
        CHECK(alpha == 255);
        CHECK(greenAlpha(cropped.pixels.data() + stride, size, 12, 14, format)[1] == 0);
        // Square art and a half that is no normal map stay whole. A bright mask over
        // unit normals does not: the shader reads the upper half of it as well.
        CHECK(std::equal(plain.pixels.begin() + 2 * stride, plain.pixels.begin() + 4 * stride, cropped.pixels.begin() + 2 * stride));
        CHECK(std::equal(cropped.pixels.begin() + 4 * stride, cropped.pixels.end(), cropped.pixels.begin() + stride));
        {
            AtlasOptions any{size, 5, AtlasKind::Diffuse, format};
            any.grassOnly = paths; // Partial UV range. The marker alone decides.
            CHECK(BakeDistantTextureAtlas(vfs, paths, any).pixels == cropped.pixels);
        }
        reuse.previousAtlas = scratch.path / "grass.satl";
        cropped.Save(reuse.previousAtlas);
        reuse.previousIndex = reuse.outputIndex;
        reuse.outputIndex = scratch.path / "next.sidx";
        reuse.fastSources = true;
        CHECK(BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse).pixels == cropped.pixels);
        CHECK(reuse.hits == 4);
        opts.grassCandidates = {};
        CHECK(BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse).pixels == plain.pixels);
        CHECK(reuse.hits == 0);
    }
}

TEST_CASE("Padded square grass atlases keep their diffuse half even with mostly empty normal tiles",
          "[synthetic][grass][cutout]")
{
    Scratch temp;
    constexpr unsigned size = 64;
    // A square grass optimizer sheet. Less than half the lower tiles are populated.
    std::vector<uint32_t> data(size * size);
    for (unsigned y = 0; y < size / 2; ++y)
        for (unsigned x = 0; x < size / 4; ++x) {
            data[y * size + x] = 0xff00ff00u;
            data[(y + size / 2) * size + x] = 0x38ff8080u;
        }
    writeDds(temp.path / "padded.dds", false, size, data);
    data[size * (size - 1)] = 0;
    writeDds(temp.path / "unmarked.dds", false, size, data);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::array<std::string, 2> paths{"padded.dds", "unmarked.dds"};
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3}) {
        AtlasOptions opts{size, 3, AtlasKind::Diffuse, format};
        opts.grassOnly = paths;
        const auto atlas = BakeDistantTextureAtlas(vfs, paths, opts);
        REQUIRE(atlas.paths.size() == 3);
        const auto stride = atlas.pixels.size() / 3;
        const auto* marked = atlas.pixels.data() + stride;
        CHECK(greenAlpha(marked, size, 5, 48, format) == std::array<unsigned, 2>{255, 255});
        CHECK(greenAlpha(marked + stride, size, 5, 48, format)[1] < 80);
    }
}

TEST_CASE("Complex grass corner detection inspects mip 0 even when lower mips blur the marker",
          "[synthetic][grass][cutout]")
{
    Scratch temp;
    // 64x64 sparse complex sheet baked to a 16x16 slice: only mip-0 texel (0, 63) carries the
    // unit normal marker while neighboring bottom-half texels are empty black padding, so a
    // downsampled blit blurs the corner well below unit length. Exact mip-0 corner detection
    // must still match Community Shaders and crop the upper diffuse half.
    constexpr unsigned srcSize = 64, sliceSize = 16;
    std::vector<uint32_t> data(srcSize * srcSize, 0u);
    for (unsigned y = 0; y < srcSize / 2; ++y)
        for (unsigned x = 0; x < srcSize; ++x)
            data[y * srcSize + x] = 0xff00ff00u;
    data[srcSize * (srcSize - 1)] = 0x38ff8080u;
    writeDds(temp.path / "sparse_complex.dds", false, srcSize, data);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::array<std::string, 1> paths{"sparse_complex.dds"};
    AtlasOptions opts{sliceSize, 2, AtlasKind::Diffuse, AtlasFormat::RGBA8};
    opts.grassOnly = paths;
    const auto atlas = BakeDistantTextureAtlas(vfs, paths, opts);
    REQUIRE(atlas.paths.size() == 2);
    const auto *slice = atlas.pixels.data() + atlas.pixels.size() / 2;
    // Lower rows of the cropped slice must hold the upper diffuse green instead of empty black normal padding.
    CHECK(greenAlpha(slice, sliceSize, 8, sliceSize - 2, AtlasFormat::RGBA8) == std::array<unsigned, 2>{255, 255});
}

TEST_CASE("Thin stacked grass is recognized before the atlas discards opaque details", "[synthetic][grass][cutout]")
{
    Scratch scratch;
    // In a 128-square uncropped blit every sample falls between one clear and
    // one opaque row. A source-resolution probe can see the fully opaque rows.
    constexpr unsigned w = 256, size = 128;
    std::vector<uint32_t> data(2 * w * w, 0x0aff8080u);
    for (unsigned y = 0; y < w; ++y)
        std::fill_n(data.begin() + y * w, w, (y & 2u) ? 0u : 0xff00ff00u);
    writeDds(scratch.path / "fine.dds", false, w, data, 2 * w);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    const std::array<std::string, 1> paths{"fine.dds"};
    AtlasOptions opts{size, 2, AtlasKind::Diffuse, AtlasFormat::RGBA8};
    opts.grassCandidates = paths;
    const auto result = BakeDistantTextureAtlas(vfs, paths, opts);
    REQUIRE(result.paths.size() == 2);
    const auto *slice = result.pixels.data() + result.pixels.size() / 2;
    CHECK(greenAlpha(slice, size, 3, 126, opts.format)[1] == 255);
    CHECK(greenAlpha(slice, size, 3, 127, opts.format)[1] == 0);
}

TEST_CASE("Grass keeps the colour and alpha of its own DDS levels", "[synthetic][grass][cutout]")
{
    Scratch temp;
    // Opaque green on the left, clear black on the right. Every smaller level is darker, like a real blade sheet.
    constexpr unsigned size = 64;
    const auto make = [&](const char *name, bool stack, unsigned levels, bool squareStack = false) {
        const auto file = temp.path / name;
        const auto level = [&](unsigned n, unsigned index) {
            std::vector<uint32_t> data(n * n * (stack ? 2 : 1), 0x0aff8080u);
            for (unsigned i = 0; i < n * n / (squareStack ? 2 : 1); ++i)
                data[i] = i % n < std::max(1u, n / 2) ? 0xff000000u | (240u - 30u * index) << 8 : 0u;
            return data;
        };
        writeDds(file, false, size, level(size, 0), stack ? 2 * size : 0);
        std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        for (auto [word, value] : {std::pair{2, 0x2100fu}, {7, levels}, {27, 0x401008u}})
            f.seekp(word * 4).write(reinterpret_cast<const char *>(&value), 4);
        f.seekp(0, std::ios::end);
        for (unsigned i = 1; i < levels; ++i)
        {
            const auto data = level(size >> i, i);
            f.write(reinterpret_cast<const char *>(data.data()), data.size() * 4);
        }
    };
    make("stack.dds", true, 7);
    make("square.dds", false, 5); // Ends at 4x4, as many BC exports do.
    make("squareStack.dds", false, 5, true); // A diffuse half only n/2 rows high at mip n.
    make("short.dds", false, 2);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::array<std::string, 4> paths{"stack.dds", "square.dds", "squarestack.dds", "short.dds"};
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        CAPTURE(format);
        AtlasOptions options{size, 5, AtlasKind::Diffuse, format};
        options.grassOnly = paths;
        const auto atlas = BakeDistantTextureAtlas(vfs, paths, options);
        REQUIRE(atlas.paths.size() == 5);
        const size_t stride = atlas.pixels.size() / 5;
        const size_t texel = format == AtlasFormat::BC3 ? 1 : 4;
        for (unsigned slice : {1u, 2u, 3u})
        {
            CAPTURE(slice);
            const auto *mip = atlas.pixels.data() + slice * stride;
            // Square stacks average the 8x8 diffuse mip below that size.
            for (unsigned n = size, index = 0; n >= (slice == 3 ? 8u : 4u); n /= 2, ++index)
            {
                CAPTURE(n);
                const auto [green, alpha] = greenAlpha(mip, n, 0, n - 1, format);
                CHECK(std::abs(int(green) - int(240u - 30u * index)) <= 8); // BC3 stores 5:6:5 endpoints.
                CHECK(alpha == 255);
                if (format == AtlasFormat::RGBA8) // No colour is spread into the clear half.
                    CHECK(greenAlpha(mip, n, n / 2, n - 1, format) == std::array<unsigned, 2>{0, 0});
                mip += n * n * texel;
            }
        }
        options.grassOnly = std::span(paths).first(3);
        const auto rebuilt = BakeDistantTextureAtlas(vfs, paths, options);
        // Too short to serve distant blades, so it is still rebuilt from its base level.
        CHECK(std::equal(rebuilt.pixels.begin() + 4 * stride, rebuilt.pixels.end(), atlas.pixels.begin() + 4 * stride));
    }
}

TEST_CASE("Cutout fitting keeps the original sampler area and BC3 alpha rounds", "[synthetic][cutout][coverage]")
{
    using cutout::Texel;
    // A scalar reference with the original wrap, subrow positions, comparison
    // rules and summation order. A tiny change can pick another mip scale.
    const auto area = [](std::span<const Texel> pixels, unsigned n, float test) {
        double sum = 0;
        for (unsigned y = 0; y < n; ++y)
            for (unsigned x = 0; x < n; ++x)
            {
                const unsigned i = (x + 1) % n, j = (y + 1) % n;
                const float a = pixels[y * n + x][3], b = pixels[y * n + i][3];
                const float c = pixels[j * n + x][3], d = pixels[j * n + i][3];
                if (std::max({a, b, c, d}) < test) continue;
                if (std::min({a, b, c, d}) >= test) { sum += 8; continue; }
                for (unsigned row = 0; row < 8; ++row)
                {
                    const float t = (row + .5f) / 8;
                    const float l = a + t * (c - a), r = b + t * (d - b);
                    const float lo = std::min(l, r), hi = std::max(l, r);
                    if (lo >= test) sum += 1;
                    else if (hi > test) sum += (hi - test) / (hi - lo);
                }
            }
        return sum / (pixels.size() * 8);
    };
    std::mt19937 rnd(146);
    for (unsigned n : {1u, 2u, 3u, 5u, 8u, 31u, 64u})
    {
        std::vector<Texel> pixels(n * n);
        for (auto &p : pixels) p[3] = uint8_t(rnd());
        for (const float test : {-1.f, 0.f, .25f, 32.f, 91.625f, 127.5f, 128.f, 254.99f, 255.f, 256.f})
        {
            CAPTURE(test, n);
            CHECK(cutout::filteredCoverage(pixels, n, test) == area(pixels, n, test));
        }
    }
    for (unsigned span = 1; span <= 255; ++span)
    {
        const unsigned lo = 255 - span;
        for (unsigned a = 0; a <= span; ++a)
        {
            std::array<Texel, 4> block{};
            block[0][3] = block[3][3] = uint8_t(lo);
            block[1][3] = 255;
            block[2][3] = uint8_t(lo + a);
            cutout::quantizeAlphaForMeasurement(block, 2);
            const unsigned index = (a * 7 + span / 2) / span;
            REQUIRE(block[2][3] == lo + (index * span + 3) / 7);
        }
        const float tie = float(span) - .5f;
        for (const float v : {std::nextafter(tie, 0.f), tie, std::nextafter(tie, 256.f)})
            CHECK(cutout::toByte(v) == std::lround(v));
    }
}

TEST_CASE("Thin grass survives linear wrap, mip transitions and a previous recipe", "[synthetic][cutout]")
{
    Scratch scratch;
    std::vector<uint32_t> blades(64 * 64);
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned y = 10 + i * 7; y < 34 + i * 7; ++y)
            for (unsigned x = 5 + i * 9; x < 7 + i * 9; ++x)
                blades[y * 64 + x] = 0xff00ff00u;
    writeDds(scratch.path / "blades.dds", false, 64, blades);
    std::ranges::fill(blades, 0x4000ff00u);
    writeDds(scratch.path / "faded.dds", false, 64, blades);
    std::ranges::fill(blades, 0u);
    writeDds(scratch.path / "empty.dds", false, 64, blades);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    const std::array<std::string, 3> paths{"blades.dds", "faded.dds", "empty.dds"};
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        const AtlasOptions options{64, 4, AtlasKind::Diffuse, format};
        AtlasReuse reuse;
        reuse.outputIndex = scratch.path / "diffuse.sidx";
        const auto atlas = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        REQUIRE(atlas.paths.size() == 4);
        const size_t stride = atlas.pixels.size() / 4;
        size_t offset = stride;
        std::vector<float> previous;
        for (unsigned n = 64; n; n /= 2)
        {
            const auto* mip = atlas.pixels.data() + offset;
            CHECK(greenAlpha(mip + stride, n, 0, 0, format)[1] == 64);
            CHECK(greenAlpha(mip + 2 * stride, n, 0, 0, format)[1] == 0);
            // Independent dense UV sampling including fractional LOD, using decoded GPU texels.
            std::vector<float> samples;
            auto alpha = [&](unsigned x, unsigned y) {
                return float(greenAlpha(mip, n, x % n, y % n, format)[1]);
            };
            for (unsigned y = 0; y < 128; ++y)
                for (unsigned x = 0; x < 128; ++x)
                {
                    const float u = (x + .5f) * n / 128.f + n - .5f;
                    const float v = (y + .5f) * n / 128.f + n - .5f;
                    const unsigned i = unsigned(u), j = unsigned(v);
                    const auto a = std::lerp(alpha(i, j), alpha(i + 1, j), u - i);
                    const auto b = std::lerp(alpha(i, j + 1), alpha(i + 1, j + 1), u - i);
                    samples.push_back(std::lerp(a, b, v - j));
                }
            if (n <= 16 && n >= 2)
                for (float fraction : {0.25f, 0.5f, 0.75f, 1.f})
                {
                    unsigned kept = 0;
                    for (size_t i = 0; i < samples.size(); ++i)
                        kept += std::lerp(previous[i], samples[i], fraction) >= 127.5f;
                    const double coverage = double(kept) / samples.size();
                    CAPTURE(n, fraction, coverage, format);
                    CHECK(coverage > .02);
                    CHECK(coverage < .075);
                }
            previous = std::move(samples);
            offset += format == AtlasFormat::BC3 ? std::max(16u, n * n) : n * n * 4;
        }
        // A valid old digest must not bypass the changed cutout recipe.
        reuse.previousAtlas = scratch.path / "previous.satl";
        atlas.Save(reuse.previousAtlas);
        reuse.previousIndex = scratch.path / "previous.sidx";
        auto index = read(reuse.outputIndex);
        REQUIRE(index.size() == 28 + 4 * 88 + 8);
        index[4] = index[8] = 1;
        {
            std::ofstream old(reuse.previousIndex, std::ios::binary);
            old.write(reinterpret_cast<const char*>(index.data()), 28);
            for (unsigned i = 0; i < 4; ++i)
                old.write(reinterpret_cast<const char*>(index.data() + 28 + i * 88), 8);
        }
        const auto upgraded = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        CHECK(reuse.hits == 2);
        CHECK(upgraded.pixels == atlas.pixels);
    }
}

TEST_CASE("Authored cutout area survives bilinear sampling and BC3", "[synthetic][cutout][authored]")
{
    Scratch scratch;
    std::vector<uint32_t> blades(64 * 64);
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned y = 10 + i * 7; y < 34 + i * 7; ++y)
            for (unsigned x = 5 + i * 9; x < 7 + i * 9; ++x)
                blades[y * 64 + x] = 0xff00ff00u;
    writeDds(scratch.path / "leaf.dds", false, 64, blades);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    const std::array<std::string, 1> paths{"leaf.dds"};
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
        for (float cutoff : {78.f, 96.f, 154.f})
        {
            AtlasOptions options{64, 2, AtlasKind::Diffuse, format};
            const std::vector<std::pair<std::string, float>> uses{{"LEAF.dds", cutoff / 255.f}};
            options.diffuseTests = uses;
            const auto atlas = BakeDistantTextureAtlas(vfs, paths, options);
            REQUIRE(atlas.paths.size() == 2);
            const uint8_t *mip = atlas.pixels.data() + atlas.pixels.size() / 2;
            double reference{};
            std::vector<float> previous;
            for (unsigned n = 64; n; n /= 2)
            {
                auto alpha = [&](unsigned x, unsigned y) {
                    return float(greenAlpha(mip, n, x % n, y % n, format)[1]);
                };
                std::vector<float> samples;
                for (unsigned y = 0; y < 256; ++y)
                    for (unsigned x = 0; x < 256; ++x)
                    {
                        const float u = (x + .5f) * n / 256.f + n - .5f;
                        const float v = (y + .5f) * n / 256.f + n - .5f;
                        const unsigned i = unsigned(u), j = unsigned(v);
                        const auto a = std::lerp(alpha(i, j), alpha(i + 1, j), u - i);
                        const auto b = std::lerp(alpha(i, j + 1), alpha(i + 1, j + 1), u - i);
                        samples.push_back(std::lerp(a, b, v - j));
                    }
                const auto pass = std::ranges::count_if(samples, [=](float a) { return a >= cutoff; });
                const double area = double(pass) / samples.size();
                if (n == 64) reference = area;
                CAPTURE(format, cutoff, n, area, reference);
                REQUIRE(reference > .03);
                if (n == 1)
                {
                    CHECK(area == 0);
                    // Exact 1x1 is binary. Keep the silhouette through the last blend.
                    double integral = 0;
                    for (unsigned j = 0; j < 8; ++j)
                    {
                        const float t = (j + .5f) / 8.f;
                        const auto passAtLod = std::ranges::count_if(previous, [&](float a) {
                            return std::lerp(a, samples.front(), t) >= cutoff;
                        });
                        integral += double(passAtLod) / previous.size() / 8.;
                    }
                    CAPTURE(integral);
                    CHECK(integral > reference * .6);
                    CHECK(integral < reference * 1.25);
                }
                else CHECK(std::abs(area - reference) < .012);
                if (n >= 8 && !previous.empty())
                {
                    unsigned kept = 0;
                    for (size_t i = 0; i < samples.size(); ++i)
                        kept += std::lerp(previous[i], samples[i], .5f) >= cutoff;
                    CHECK(std::abs(double(kept) / samples.size() - reference) < .024);
                }
                previous = std::move(samples);
                mip += format == AtlasFormat::BC3 ? std::max(16u, n * n) : n * n * 4;
            }
        }
}

TEST_CASE("Fitted alpha saturation cannot recolor a cutout junction", "[synthetic][cutout][authored]")
{
    Scratch scratch;
    constexpr unsigned side = 16;
    // One opaque green quadrant and three red singletons in a 4x4 footprint.
    // At a high cutoff the first fitted mip saturates the green texel, while
    // the three partially covered red texels get nearly tripled alpha.
    std::vector<uint32_t> rgba(side * side);
    rgba[0] = rgba[1] = rgba[side] = rgba[side + 1] = 0xff00ff00u;
    rgba[2] = rgba[side * 2] = rgba[side * 2 + 2] = 0xff0000ffu;
    writeDds(scratch.path / "junction.dds", false, side, rgba);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    const std::array<std::string, 1> paths{"junction.dds"};
    for (const auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        AtlasOptions options{side, 2, AtlasKind::Diffuse, format};
        std::array<std::pair<std::string, float>, 1> consumers{{{paths[0], 78.f / 255}}};
        options.diffuseTests = consumers;
        const auto low = BakeDistantTextureAtlas(vfs, paths, options);
        consumers[0].second = 192.f / 255;
        const auto high = BakeDistantTextureAtlas(vfs, paths, options);
        REQUIRE(low.paths.size() == 2);
        REQUIRE(high.paths == low.paths);
        CHECK(low.pixels != high.pixels);
        size_t offset = low.pixels.size() / 2;
        for (unsigned n = side; n; n /= 2)
        {
            const auto *a = low.pixels.data() + offset;
            const auto *b = high.pixels.data() + offset;
            const unsigned bytes = format == AtlasFormat::BC3 ? std::max(16u, n * n) : n * n * 4;
            if (format == AtlasFormat::BC3)
            {
                for (unsigned i = 0; i < bytes; i += 16)
                    CHECK(std::equal(a + i + 8, a + i + 16, b + i + 8));
            }
            else
            {
                for (unsigned i = 0; i < bytes; i += 4)
                    CHECK(std::equal(a + i, a + i + 3, b + i));
            }
            if (n == 4)
            {
                const auto [green, alpha] = greenAlpha(b, n, 0, 0, format);
                CAPTURE(format, alpha, green);
                CHECK(alpha >= 192);
                if (format == AtlasFormat::RGBA8)
                    CHECK(std::abs(int(green) - 146) <= 1);
            }
            offset += bytes;
        }
    }
}

TEST_CASE("Shared authored tests and grass crop bind both texture reuse paths", "[synthetic][cutout][authored]")
{
    Scratch temp;
    std::vector<uint32_t> pixels(64 * 64);
    for (unsigned i = 0; i < pixels.size(); ++i)
        if ((i + i / 64) % 11 < 3) pixels[i] = 0xff00ff00u;
    writeDds(temp.path / "leaf.dds", false, 64, pixels);
    writeDds(temp.path / "plain.dds", false);
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::array<std::string, 2> paths{"leaf.dds", "plain.dds"};
    AtlasOptions options{64, 3, AtlasKind::Diffuse, AtlasFormat::BC3};
    AtlasReuse reuse;
    reuse.outputIndex = temp.path / "ordinary.sidx";
    const auto legacy = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
    REQUIRE(legacy.paths.size() == 3);
    reuse.previousAtlas = temp.path / "ordinary.satl";
    legacy.Save(reuse.previousAtlas);
    reuse.previousIndex = reuse.outputIndex;
    reuse.outputIndex = temp.path / "authored.sidx";
    using Uses = std::vector<std::pair<std::string, float>>;
    const Uses single{{"LEAF.dds", 78.f / 255}};
    options.diffuseTests = single;
    reuse.fastSources = true;
    const auto fitted = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
    CHECK(reuse.hits == 1);
    CHECK(reuse.identityHits <= 1);
    CHECK(fitted.pixels != legacy.pixels);
    // Build a structurally valid legacy index with pre-fit recipe 3.
    auto bytes = read(reuse.previousIndex);
    REQUIRE(bytes.size() == 28 + 3 * 88 + 8);
    bytes[4] = 1;
    bytes[8] = 3;
    reuse.previousIndex = temp.path / "old.sidx";
    {
        std::ofstream old(reuse.previousIndex, std::ios::binary);
        old.write(reinterpret_cast<const char*>(bytes.data()), 28);
        for (unsigned i = 0; i < 3; ++i)
            old.write(reinterpret_cast<const char*>(bytes.data() + 28 + i * 88), 8);
    }
    CHECK(BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse).pixels == fitted.pixels);
    CHECK(reuse.hits == 1);
    // Even a matching per-slice digest cannot opt a legacy recipe into new fitting.
    const auto authored = read(reuse.outputIndex);
    {
        std::ofstream old(reuse.previousIndex, std::ios::binary);
        old.write(reinterpret_cast<const char*>(bytes.data()), 28);
        for (unsigned i = 0; i < 3; ++i)
            old.write(reinterpret_cast<const char*>(authored.data() + 28 + i * 88), 8);
    }
    fitted.Save(reuse.previousAtlas);
    CHECK(BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse).pixels == fitted.pixels);
    CHECK(reuse.hits == 1);
    reuse.previousAtlas = temp.path / "authored.satl";
    fitted.Save(reuse.previousAtlas);
    reuse.previousIndex = reuse.outputIndex;
    reuse.outputIndex = temp.path / "next.sidx";
    auto check = [&](const Uses &tests, size_t hits) {
        options.diffuseTests = tests;
        const auto warm = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        CHECK(reuse.hits == hits);
        CHECK(reuse.identityHits <= hits);
        CHECK(warm.pixels == BakeDistantTextureAtlas(vfs, paths, options).pixels);
        options.diffuseTests = {};
        return warm.pixels;
    };
    for (bool fast : {false, true})
    {
        reuse.fastSources = fast;
        CHECK(check(single, 2) == fitted.pixels);
        CHECK(check({single[0], single[0]}, 2) == fitted.pixels);
        const auto other = std::pair<std::string, float>{"leaf.dds", .65f};
        CHECK(check({other}, 1) != fitted.pixels);
        const auto joint = check({other, single[0]}, 1);
        CHECK(check({single[0], other, single[0]}, 1) == joint);
        CHECK(check({single[0], {"leaf.dds", 0.f}}, 1) == legacy.pixels);
        CHECK(check({single[0], other, {"leaf.dds", .3f}, {"leaf.dds", .4f}, {"leaf.dds", .5f}}, 1) == legacy.pixels);
        CHECK(check({}, 1) == legacy.pixels);
        options.grassCandidates = std::span(paths).first(1);
        CHECK(check(single, 1) == fitted.pixels);
        options.grassCandidates = {};
    }
    options.kind = AtlasKind::Normal;
    const auto normal = BakeDistantTextureAtlas(vfs, paths, options);
    options.diffuseTests = single;
    CHECK(BakeDistantTextureAtlas(vfs, paths, options).pixels == normal.pixels);
}

TEST_CASE("Weighted DDS leaf mips survive only when coverage stays bounded", "[synthetic][cutout][leafmips]")
{
    Scratch temp;
    // A visibly different colour in the supplied mips distinguishes copying
    // the weighted source chain from applying a global threshold multiplier.
    const auto make = [&](const char *name, bool weighted, bool bloated, bool broken, bool opaque) {
        const auto file = temp.path / name;
        std::vector<uint32_t> base(64 * 64);
        // Controlled weighted chain boosts interior stripe alpha (72 -> 85) so mean alpha
        // rises >=10% (+3.25) while filtered coverage stays <=1.18x across every mip down to 8x8.
        // Bloated chain widens the stripe (1.37x -> 2.92x, mimicking NVTT 0.5-calibrated mips
        // at low cutoffs) and must be rejected.
        const unsigned baseStripe = (weighted && !bloated) ? 16u : 8u;
        const uint32_t basePixel = (weighted && !bloated) ? 0x4800ff00u : 0xff00ff00u;
        for (unsigned i = 0; i < base.size(); ++i)
            base[i] = opaque || i % 64 < baseStripe ? basePixel : 0;
        writeDds(file, false, 64, base);
        std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        const auto header = [&](unsigned pos, uint32_t value) {
            f.seekp(pos * 4);
            f.write(reinterpret_cast<const char *>(&value), 4);
        };
        header(2, 0x2100fu);
        header(7, 7);
        header(27, 0x401008u);
        f.seekp(0, std::ios::end);
        for (unsigned n = 32; n; n /= 2)
        {
            const unsigned stripe = (weighted && !bloated) ? (n / 4u) : (n / 8u + (bloated ? 1u : 0u));
            const uint32_t alphaByte = (weighted && !bloated)
                ? (n == 32 ? 88u : n == 16 ? 96u : 115u)
                : 0xffu;
            const uint32_t mipPixel = (alphaByte << 24) | 0x000000ffu;
            for (unsigned i = 0; i < n * n; ++i)
            {
                const uint32_t c = (n < 8 || (broken && n == 16) || i % n < stripe) ? mipPixel : 0u;
                f.write(reinterpret_cast<const char *>(&c), 4);
            }
        }
    };
    make("leaf.dds", true, false, false, false);
    make("bloated.dds", true, true, false, false);
    make("plain.dds", false, false, false, false);
    make("broken.dds", true, false, true, false);
    make("opaque.dds", true, false, false, true);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::array<std::string, 5> paths{"leaf.dds", "bloated.dds", "plain.dds", "broken.dds", "opaque.dds"};
    std::vector<std::pair<std::string, float>> tests;
    for (const auto &p : paths) tests.emplace_back(p, 70.f / 255.f);
    auto shared = tests;
    shared.emplace_back("LEAF.DDS", 70.f / 255.f);
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        CAPTURE(format);
        AtlasOptions options{64, 6, AtlasKind::Diffuse, format};
        options.diffuseTests = tests;
        AtlasReuse reuse;
        reuse.outputIndex = temp.path / "original.sidx";
        const auto fitted = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        REQUIRE(fitted.paths.size() == 6);
        reuse.previousIndex = reuse.outputIndex;
        reuse.previousAtlas = temp.path / "original.satl";
        fitted.Save(reuse.previousAtlas);
        reuse.outputIndex = temp.path / "weighted.sidx";
        options.foliageUses = paths;
        const auto current = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        REQUIRE(current.paths == fitted.paths);
        REQUIRE(current.pixels.size() == fitted.pixels.size());
        CHECK(reuse.hits == 0);
        const size_t stride = current.pixels.size() / 6;
        // Bloated, plain, damaged and opaque sources take the coverage-fitted / ordinary paths byte-for-byte.
        CHECK(std::equal(current.pixels.begin() + 2 * stride, current.pixels.end(), fitted.pixels.begin() + 2 * stride));
        const size_t pixelBytes = format == AtlasFormat::BC3 ? 1 : 4;
        const auto *mip = current.pixels.data() + stride;
        for (unsigned n = 64; n >= 4; n /= 2)
        {
            const auto [green, alpha] = greenAlpha(mip, n, 0, 0, format);
            CAPTURE(n, green, alpha);
            CHECK((n == 64 ? green > 230 : green < 20));
            unsigned pass = 0;
            for (unsigned x = 0; x < n; ++x)
                pass += greenAlpha(mip, n, x, 0, format)[1] >= 70;
            if (n == 4) CHECK(pass < 4); // Supplied 4x4 is all red and opaque.
            else CHECK(pass == n / 4);
            mip += n * n * pixelBytes;
        }
        reuse.previousAtlas = temp.path / "weighted.satl";
        current.Save(reuse.previousAtlas);
        reuse.previousIndex = reuse.outputIndex;
        reuse.outputIndex.clear();
        for (bool fast : {false, true})
        {
            reuse.fastSources = fast;
            options.diffuseTests = tests;
            CHECK(BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse).pixels == current.pixels);
            CHECK(reuse.hits == 5);
            options.diffuseTests = shared; // An additional non-foliage consumer vetoes only leaf.dds.
            CHECK(BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse).pixels == fitted.pixels);
            CHECK(reuse.hits == 4);
        }
    }
}

TEST_CASE("Calibrated cutout with accepted weighted chain weights 4x4 RGB by 8x8 alpha",
          "[synthetic][cutout][leafmips][foliage-iou]")
{
    Scratch temp;
    const auto file = temp.path / "calibrated_weighted.dds";
    // 128x128 mip 0 baked to sliceSize=64 triggers source calibration (filling mip-0 colorWeights),
    // with alpha=128 (well above cut=70) so |topScale - 1| <= 0.05 and weightedFoliage() accepts 32/16/8.
    std::vector<uint32_t> mip0(128u * 128u, 0u);
    for (unsigned y = 0; y < 128u; ++y)
        for (unsigned x = 0; x < 32u; ++x)
            mip0[y * 128u + x] = 0x8000ff00u; // alpha=128, green
    writeDds(file, false, 128u, mip0);
    std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    const auto header = [&](unsigned pos, uint32_t value) {
        f.seekp(pos * 4);
        f.write(reinterpret_cast<const char *>(&value), 4);
    };
    header(2, 0x2100fu);
    header(7, 8u); // 128..1
    header(27, 0x401008u);
    f.seekp(0, std::ios::end);
    for (unsigned n = 64u; n; n /= 2u)
    {
        for (unsigned y = 0; y < n; ++y)
        {
            for (unsigned x = 0; x < n; ++x)
            {
                uint32_t c = 0u;
                if (n == 64u)
                    c = (x < 16u) ? 0x8000ff00u : 0u; // alpha=128, green (mean=32.0)
                else if (n == 32u)
                    c = (x < 8u) ? 0x94ff0000u : 0u; // alpha=148, distinct blue marker (mean=37.0)
                else if (n == 16u)
                    c = (x < 4u) ? 0x9cff0000u : 0u; // alpha=156, blue marker (mean=39.0)
                else if (n == 8u)
                {
                    // Distinct non-transparent alphas (250 green vs 72 red) across columns 0 and 1
                    // keep 8x8 mean (40.25 >= 39.0) and filtered coverage bounded while making
                    // 8x8 -> 4x4 RGB weighting stark: proper 8x8 alpha weights give G~186 / R~54;
                    // stale mip-0 row-0 colorWeights at indices 32..41 are 0, collapsing (ox=0, oy=2)
                    // to an unweighted 50/50 G~120 / R~120.
                    if (x == 0u) c = (250u << 24) | (240u << 8);
                    else if (x == 1u) c = (72u << 24) | 240u;
                }
                else
                {
                    c = 0xff0000ffu;
                }
                f.write(reinterpret_cast<const char *>(&c), 4);
            }
        }
    }
    f.close();

    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    const std::array<std::string, 1> paths{"calibrated_weighted.dds"};
    const std::array<std::pair<std::string, float>, 1> tests{{{"calibrated_weighted.dds", 70.f / 255.f}}};
    AtlasOptions options{64u, 6u, AtlasKind::Diffuse, AtlasFormat::RGBA8};
    options.diffuseTests = tests;
    options.foliageUses = paths;
    const auto baked = BakeDistantTextureAtlas(vfs, paths, options);
    REQUIRE(baked.paths.size() == 2u);
    const size_t stride = baked.pixels.size() / 2u;
    // Verify the authored 32x32 weighted leaf mip was actually accepted (blue marker > 200).
    const auto *mip32 = baked.pixels.data() + stride + (64u * 64u) * 4u;
    REQUIRE(mip32[2] > 200u);
    // Offset to 4x4 mip inside RGBA8 slice (64^2 + 32^2 + 16^2 + 8^2) * 4.
    const size_t mip4Offset = (64u * 64u + 32u * 32u + 16u * 16u + 8u * 8u) * 4u;
    const auto *mip4 = baked.pixels.data() + stride + mip4Offset;
    // Pixel (ox=0, oy=2) combines 8x8 texels (0,4),(1,4),(0,5),(1,5).
    const auto *px = mip4 + (2u * 4u + 0u) * 4u;
    const unsigned r = px[0];
    const unsigned g = px[1];
    const unsigned b = px[2];
    CAPTURE(r, g, b);
    CHECK(g >= 170u);
    CHECK(r <= 70u);
    CHECK(b <= 5u);
}

TEST_CASE("Source-mip-0 calibration prevents low-cutoff foliage bloat and preserves thin needles",
          "[synthetic][cutout][foliage-iou]")
{
    Scratch scratch;
    constexpr unsigned srcSize = 1024;
    // Build a deterministic sparse pine-needle & twig sheet (~4-6% alpha coverage, matching NotWL 1024x1024)
    // with fine 1.0-2.2 px needles and branches on transparent black background.
    std::vector<uint32_t> mip0(size_t(srcSize) * srcSize, 0u);
    uint32_t rng = 0x51a7f01eu;
    auto nextFloat = [&] {
        rng = rng * 1664525u + 1013904223u;
        return float(rng >> 8) / 16777216.f;
    };
    for (unsigned branch = 0; branch < 72; ++branch)
    {
        const float bx = 80.f + nextFloat() * (srcSize - 160.f);
        const float by = 80.f + nextFloat() * (srcSize - 160.f);
        const float baseAng = nextFloat() * 6.2831853f;
        for (unsigned n = 0; n < 24; ++n)
        {
            const float along = (float(n) / 24.f) * 112.f - 56.f;
            const float ang = baseAng + ((n & 1u) ? 0.58f : -0.58f) + (nextFloat() - 0.5f) * 0.25f;
            const float cx = bx + std::cos(baseAng) * along;
            const float cy = by + std::sin(baseAng) * along;
            const float len = 28.f + nextFloat() * 36.f;
            const float halfW = 1.6f + nextFloat() * 1.6f;
            const float dx = std::cos(ang), dy = std::sin(ang);
            const unsigned steps = unsigned(std::ceil(len * 2.f));
            for (unsigned s = 0; s <= steps; ++s)
            {
                const float t = float(s) / float(steps);
                const float px = cx + dx * (t * len);
                const float py = cy + dy * (t * len);
                const float r = halfW * (1.f - 0.35f * t);
                const int x0 = int(std::floor(px - r - 1.f)), x1 = int(std::ceil(px + r + 1.f));
                const int y0 = int(std::floor(py - r - 1.f)), y1 = int(std::ceil(py + r + 1.f));
                for (int yy = y0; yy <= y1; ++yy)
                    for (int xx = x0; xx <= x1; ++xx)
                    {
                        const float dist = std::hypot(float(xx) + 0.5f - px, float(yy) + 0.5f - py);
                        // Crisp foliage silhouette matching real NotWL/Ulvenwald alpha sheets.
                        const float cov = std::clamp((r - dist) * 2.f + 0.5f, 0.f, 1.f);
                        const uint32_t a = uint32_t(std::lround(cov * 255.f));
                        if (!a) continue;
                        const unsigned wx = unsigned((xx + int(srcSize)) % int(srcSize));
                        const unsigned wy = unsigned((yy + int(srcSize)) % int(srcSize));
                        auto &dst = mip0[size_t(wy) * srcSize + wx];
                        if (a > (dst >> 24)) dst = (a << 24) | 0x00249630u; // Forest pine green (BGR)
                    }
            }
        }
    }

    auto writeChainDds = [&](const fs::path &path, bool fullChain, bool nvttWeighted05) {
        std::vector<std::vector<uint32_t>> levels;
        levels.push_back(mip0);
        if (fullChain)
        {
            // Reference 0.5-threshold coverage for simulating NVTT's default alpha-coverage boost.
            const double orig128 = double(std::ranges::count_if(mip0, [](uint32_t p) { return (p >> 24) >= 128u; })) / mip0.size();
            for (unsigned n = srcSize / 2; n >= 1; n /= 2)
            {
                const auto &prev = levels.back();
                const unsigned pn = n * 2;
                std::vector<uint32_t> cur(size_t(n) * n);
                std::vector<float> boxA(size_t(n) * n);
                for (unsigned y = 0; y < n; ++y)
                    for (unsigned x = 0; x < n; ++x)
                    {
                        float r = 0, g = 0, b = 0, a = 0, w = 0;
                        for (unsigned dy = 0; dy < 2; ++dy)
                            for (unsigned dx = 0; dx < 2; ++dx)
                            {
                                const uint32_t p = prev[size_t(2 * y + dy) * pn + (2 * x + dx)];
                                const float pa = float(p >> 24);
                                const float pw = std::max(pa, 1e-2f);
                                r += float(p & 255u) * pw;
                                g += float((p >> 8) & 255u) * pw;
                                b += float((p >> 16) & 255u) * pw;
                                a += pa;
                                w += pw;
                            }
                        boxA[size_t(y) * n + x] = a * 0.25f;
                        cur[size_t(y) * n + x] =
                            uint32_t(cutout::toByte(r / w)) |
                            (uint32_t(cutout::toByte(g / w)) << 8) |
                            (uint32_t(cutout::toByte(b / w)) << 16) |
                            (uint32_t(cutout::toByte(a * 0.25f)) << 24);
                    }
                if (nvttWeighted05 && n >= 8)
                {
                    // Simulate NVTT/Photoshop "Preserve Alpha Coverage @ 0.5 (128)" plus typical
                    // artist mip boost that keeps >=128 full while bloating cutoff=68 to ~1.4x-2.0x.
                    float lo = 1.0f, hi = 4.0f, bestS = 1.0f;
                    double bestErr = 2.0;
                    for (int it = 0; it < 12; ++it)
                    {
                        const float mid = 0.5f * (lo + hi);
                        const double cov = double(std::ranges::count_if(boxA, [=](float v) {
                            return std::min(255.f, v * mid) >= 128.f;
                        })) / boxA.size();
                        const double err = std::abs(cov - orig128);
                        if (err < bestErr) { bestErr = err; bestS = mid; }
                        if (cov < orig128) lo = mid; else hi = mid;
                    }
                    const float mipBoost = (n <= 64) ? std::max(bestS, 1.6f) : std::max(bestS, 1.25f);
                    for (size_t i = 0; i < cur.size(); ++i)
                    {
                        const uint32_t a = cutout::toByte(std::min(255.f, boxA[i] * mipBoost));
                        cur[i] = (cur[i] & 0x00ffffffu) | (a << 24);
                    }
                }
                levels.push_back(std::move(cur));
            }
        }
        writeDds(path, false, srcSize, levels[0]);
        if (levels.size() > 1)
        {
            std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
            f.exceptions(std::ios::badbit | std::ios::failbit);
            for (auto [word, val] : {std::pair{2u, 0x2100fu}, {7u, uint32_t(levels.size())}, {27u, 0x401008u}})
                f.seekp(word * 4).write(reinterpret_cast<const char *>(&val), 4);
            f.seekp(0, std::ios::end);
            for (size_t lv = 1; lv < levels.size(); ++lv)
                f.write(reinterpret_cast<const char *>(levels[lv].data()), levels[lv].size() * 4);
        }
        return levels;
    };

    const auto boxLevels = writeChainDds(scratch.path / "box_needles.dds", true, false);
    const auto weightedLevels = writeChainDds(scratch.path / "weighted_needles.dds", true, true);
    (void)writeChainDds(scratch.path / "nomip_needles.dds", false, false);

    std::vector<cutout::Texel> mip0Texels(mip0.size());
    for (size_t i = 0; i < mip0.size(); ++i)
        mip0Texels[i][3] = uint8_t(mip0[i] >> 24);

    struct Metrics { double areaRatio, recall, iou, filteredRatio; };
    auto measureMask = [&](const uint8_t *mip, unsigned n, unsigned cut, AtlasFormat fmt) -> Metrics {
        std::vector<cutout::Texel> decoded(size_t(n) * n);
        size_t visible = 0;
        for (unsigned y = 0; y < n; ++y)
            for (unsigned x = 0; x < n; ++x)
            {
                const auto a = greenAlpha(mip, n, x, y, fmt)[1];
                decoded[size_t(y) * n + x][3] = uint8_t(a);
                visible += a >= cut;
            }
        size_t orig = 0, common = 0;
        for (unsigned y = 0; y < srcSize; ++y)
            for (unsigned x = 0; x < srcSize; ++x)
                if ((mip0[size_t(y) * srcSize + x] >> 24) >= cut)
                {
                    ++orig;
                    common += decoded[size_t(y * n / srcSize) * n + (x * n / srcSize)][3] >= cut;
                }
        const double base = double(orig) / mip0.size();
        const double area = double(visible) / (size_t(n) * n);
        const double isect = double(common) / mip0.size();
        const double baseFilt = cutout::filteredCoverage(mip0Texels, srcSize, float(cut));
        const double filt = cutout::filteredCoverage(decoded, n, float(cut));
        return {area / base, isect / base, isect / (base + area - isect), filt / baseFilt};
    };

    // Baseline metrics of raw uncalibrated DDS mips (plain box & NVTT-0.5-weighted) at Balanced 256 and 64.
    auto measureRawLevel = [&](const std::vector<uint32_t> &lvl, unsigned n, unsigned cut) -> Metrics {
        return measureMask(reinterpret_cast<const uint8_t *>(lvl.data()), n, cut, AtlasFormat::RGBA8);
    };
    const auto rawBox256 = measureRawLevel(boxLevels[2], 256, 68);
    const auto rawWeighted256 = measureRawLevel(weightedLevels[2], 256, 68);
    const auto rawWeighted64 = measureRawLevel(weightedLevels[4], 64, 68);
    CAPTURE(rawBox256.areaRatio, rawBox256.iou, rawWeighted256.areaRatio, rawWeighted256.iou,
            rawWeighted64.areaRatio, rawWeighted64.iou);
    REQUIRE(rawBox256.areaRatio > 1.15);      // Low cutoff=68 bloats even plain box-filtered mips.
    REQUIRE(rawWeighted256.areaRatio > 1.24); // NVTT-0.5 weighting bloats 256px further.
    REQUIRE(rawWeighted64.areaRatio > 1.55);  // NVTT-0.5 weighting severely bloats 64px (>1.55x!).

    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    const std::array<std::string, 3> paths{"box_needles.dds", "weighted_needles.dds", "nomip_needles.dds"};

    // Test low Skyrim foliage cutoffs (68/255, 40/255) AND high cutoff (128/255) at Balanced sliceSize=256
    // (exact GH #12 geometry: 1024x1024 -> 256px top mip and 64px / 32px coarse mips).
    for (unsigned cut : {40u, 68u, 128u})
    {
        CAPTURE(cut);
        std::vector<std::pair<std::string, float>> tests;
        for (const auto &p : paths) tests.emplace_back(p, float(cut) / 255.f);
        AtlasOptions opts{256, 4, AtlasKind::Diffuse, AtlasFormat::BC3};
        opts.diffuseTests = tests;
        opts.foliageUses = paths;
        const auto atlas = BakeDistantTextureAtlas(vfs, paths, opts);
        REQUIRE(atlas.paths.size() == 4);
        const size_t stride = atlas.pixels.size() / 4;
        const size_t off64 = 256u * 256u + 128u * 128u;
        const size_t off32 = off64 + 64u * 64u;

        for (unsigned slice = 1; slice <= 3; ++slice)
        {
            const auto *basePtr = atlas.pixels.data() + slice * stride;
            const auto m256 = measureMask(basePtr, 256, cut, AtlasFormat::BC3);
            const auto m64 = measureMask(basePtr + off64, 64, cut, AtlasFormat::BC3);
            const auto m32 = measureMask(basePtr + off32, 32, cut, AtlasFormat::BC3);
            CAPTURE(slice, paths[slice - 1], m256.areaRatio, m256.recall, m256.iou, m256.filteredRatio,
                    m64.areaRatio, m64.recall, m64.iou, m64.filteredRatio, m32.filteredRatio);

            // Top mip (256px): exact GPU bilinear coverage preservation + controlled passing area (no bloat & no vanishing).
            CHECK(m256.filteredRatio >= 0.94);
            CHECK(m256.filteredRatio <= 1.06);
            CHECK(m256.areaRatio >= 0.90);
            CHECK(m256.areaRatio <= (cut == 68u ? 1.15 : 1.30));

            // 64px mip: preserved GPU coverage + bounded passing area (eliminates >1.7x-2.1x bloat!).
            CHECK(m64.filteredRatio >= 0.92);
            CHECK(m64.filteredRatio <= 1.08);
            CHECK(m64.areaRatio >= 0.88);
            CHECK(m64.areaRatio <= (cut == 68u ? 1.25 : 1.40));

            // 32px mip: distant needles stay full & crisp (no bald canopy collapse).
            CHECK(m32.filteredRatio >= 0.90);
            CHECK(m32.filteredRatio <= 1.10);

            if (cut == 68u)
            {
                // Strictly better IoU than the uncalibrated raw DDS mips!
                CHECK(m256.iou > rawBox256.iou);
                CHECK(m256.iou > rawWeighted256.iou);
                CHECK(m64.iou > rawWeighted64.iou + 0.05);
            }
        }
        // All 3 DDS variants (plain box, NVTT-0.5-weighted, single-mip) share identical mip 0 and must bake identically!
        CHECK(std::equal(atlas.pixels.begin() + stride, atlas.pixels.begin() + 2 * stride,
                         atlas.pixels.begin() + 2 * stride));
        CHECK(std::equal(atlas.pixels.begin() + stride, atlas.pixels.begin() + 2 * stride,
                         atlas.pixels.begin() + 3 * stride));
    }

    // Shared multi-cutoff foliage sheet (e.g. cut=60 and cut=68 on the same texture, as in NotWL Sheets 16-18, 52-55):
    // minimax calibration must keep BOTH cutoffs bounded and crisp across top mip and 64px mip.
    {
        const std::array<std::string, 1> sharedPath{"box_needles.dds"};
        const std::vector<std::pair<std::string, float>> sharedTests{
            {"box_needles.dds", 60.f / 255.f},
            {"box_needles.dds", 68.f / 255.f},
        };
        AtlasOptions opts{256, 2, AtlasKind::Diffuse, AtlasFormat::BC3};
        opts.diffuseTests = sharedTests;
        opts.foliageUses = sharedPath;
        const auto atlas = BakeDistantTextureAtlas(vfs, sharedPath, opts);
        REQUIRE(atlas.paths.size() == 2);
        const auto *basePtr = atlas.pixels.data() + atlas.pixels.size() / 2;
        const size_t off64 = 256u * 256u + 128u * 128u;
        for (unsigned cut : {60u, 68u})
        {
            const auto m256 = measureMask(basePtr, 256, cut, AtlasFormat::BC3);
            const auto m64 = measureMask(basePtr + off64, 64, cut, AtlasFormat::BC3);
            CAPTURE(cut, m256.areaRatio, m256.filteredRatio, m256.iou, m64.areaRatio, m64.filteredRatio, m64.iou);
            CHECK(m256.filteredRatio >= 0.92);
            CHECK(m256.filteredRatio <= 1.10);
            CHECK(m256.areaRatio >= 0.90);
            CHECK(m256.areaRatio <= 1.18);
            CHECK(m64.filteredRatio >= 0.90);
            CHECK(m64.filteredRatio <= 1.12);
            CHECK(m64.areaRatio >= 0.88);
            CHECK(m64.areaRatio <= 1.25);
        }
    }

    // Upgrade from recipe 5. Opaque slices hit, cutout slices rebake.
    {
        writeDds(scratch.path / "opaque_bark.dds", false, 128, std::vector<uint32_t>(128 * 128, 0xff405060u));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const std::array<std::string, 2> pair{"box_needles.dds", "opaque_bark.dds"};
        const std::vector<std::pair<std::string, float>> oneTest{{"box_needles.dds", 68.f / 255.f}};
        AtlasOptions opts{128, 3, AtlasKind::Diffuse, AtlasFormat::BC3};
        opts.diffuseTests = oneTest;
        AtlasReuse reuse;
        reuse.outputIndex = scratch.path / "r6.sidx";
        const auto current = BakeDistantTextureAtlas(vfs, pair, opts, nullptr, &reuse);
        REQUIRE(current.paths.size() == 3);
        const auto prevAtlas = scratch.path / "r5.satl";
        current.Save(prevAtlas);
        auto idxBytes = read(reuse.outputIndex);
        REQUIRE(idxBytes.size() == 28 + 3 * 88 + 8);
        // Rewrite index header as a v1 recipe-5 index.
        const auto prevIdx = scratch.path / "r5.sidx";
        idxBytes[4] = 1; // version 1 (digest-only records, no trailing XXH64)
        idxBytes[8] = 5; // recipe 5
        {
            std::ofstream outIdx(prevIdx, std::ios::binary);
            outIdx.write(reinterpret_cast<const char *>(idxBytes.data()), 28);
            for (unsigned i = 0; i < 3; ++i)
                outIdx.write(reinterpret_cast<const char *>(idxBytes.data() + 28 + i * 88), 8);
        }

        reuse.previousAtlas = prevAtlas;
        reuse.previousIndex = prevIdx;
        reuse.outputIndex = scratch.path / "r6_upgraded.sidx";
        reuse.fastSources = true;
        const auto upgraded = BakeDistantTextureAtlas(vfs, pair, opts, nullptr, &reuse);
        CHECK(reuse.hits == 1); // opaque_bark.dds reused, box_needles.dds rebaked!
        CHECK(upgraded.pixels == current.pixels);

        // Warm reuse hits BOTH slices (including fastSources).
        reuse.previousAtlas = scratch.path / "r6_current.satl";
        upgraded.Save(reuse.previousAtlas);
        reuse.previousIndex = reuse.outputIndex;
        reuse.outputIndex.clear();
        const auto warm = BakeDistantTextureAtlas(vfs, pair, opts, nullptr, &reuse);
        CHECK(reuse.hits == 2);
        CHECK(warm.pixels == current.pixels);
    }
}

TEST_CASE("Sparse one-pixel pine needles survive a Balanced atlas bake", "[synthetic][cutout][pine]")
{
    Scratch scratch;
    constexpr unsigned side = 2048;
    std::vector<uint32_t> pixels(side * side);
    std::vector<cutout::Texel> source(side * side);
    // Sprays of slanted needles with varying opacity. At most eight painted
    // pixels fall in one 8x8 footprint, even for a fully opaque stroke.
    std::mt19937 rng(42);
    for (unsigned y = 0; y < side; y += 128)
        for (unsigned x = 0; x < side; x += 128)
        {
            const unsigned length = 40 + rng() % 60;
            const unsigned start = rng() % (128 - length);
            const unsigned count = 2 + rng() % 9;
            for (unsigned needle = 0; needle < count; ++needle)
            {
                const auto alpha = uint8_t(192 + rng() % 64);
                for (unsigned i = 0; i < length; ++i)
                {
                    const size_t index = (y + start + i) * side + x + needle * 9 + i / 3;
                    pixels[index] = (uint32_t(alpha) << 24) | 0x00008000u;
                    source[index][3] = alpha;
                }
            }
        }
    writeDds(scratch.path / "pine.dds", false, side, pixels);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    const std::array<std::string, 1> paths{"pine.dds"};
    for (unsigned cutoff : {80u, 96u, 128u, 192u})
    {
        const double target = cutout::filteredCoverage(source, side, float(cutoff));
        REQUIRE(target > .001);
        const std::array<std::pair<std::string, float>, 1> tests{{{paths[0], cutoff / 255.f}}};
        AtlasOptions options{256, 2, AtlasKind::Diffuse, AtlasFormat::BC3};
        options.diffuseTests = tests;
        // Without a foliage declaration the same source takes the original
        // 4x path. Its cached slice must not bypass the foliage solve.
        AtlasReuse reuse;
        reuse.outputIndex = scratch.path / "plain.sidx";
        const auto plain = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        REQUIRE(plain.paths.size() == 2);
        reuse.previousAtlas = scratch.path / "plain.satl";
        plain.Save(reuse.previousAtlas);
        reuse.previousIndex = reuse.outputIndex;
        reuse.outputIndex.clear();
        options.foliageUses = paths;
        const auto atlas = BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        REQUIRE(atlas.paths.size() == 2);
        CHECK(reuse.hits == 0);
        if (cutoff <= 96) CHECK(atlas.pixels == plain.pixels);
        const uint8_t *mip = atlas.pixels.data() + atlas.pixels.size() / 2;
        const uint8_t *baseline = plain.pixels.data() + plain.pixels.size() / 2;
        // Independently sample the first trilinear transition. Surviving
        // peaks in different locations can still thin out between mips.
        auto halfway = [&](const uint8_t *base) {
            constexpr unsigned samples = 1024;
            unsigned kept = 0;
            for (unsigned y = 0; y < samples; ++y)
                for (unsigned x = 0; x < samples; ++x)
                {
                    auto sample = [&](const uint8_t *level, unsigned n) {
                        const float u = (x + .5f) * n / samples + n - .5f;
                        const float v = (y + .5f) * n / samples + n - .5f;
                        const unsigned i = unsigned(u), j = unsigned(v);
                        auto alpha = [&](unsigned a, unsigned b) {
                            return float(greenAlpha(level, n, a % n, b % n, options.format)[1]);
                        };
                        return std::lerp(std::lerp(alpha(i, j), alpha(i + 1, j), u - i),
                                         std::lerp(alpha(i, j + 1), alpha(i + 1, j + 1), u - i), v - j);
                    };
                    kept += (sample(base, 256) + sample(base + 256 * 256, 128)) * .5f >= cutoff;
                }
            return double(kept) / (samples * samples);
        };
        if (cutoff >= 128)
        {
            const double oldMid = halfway(baseline), newMid = halfway(mip);
            CAPTURE(cutoff, oldMid, newMid, target);
            std::printf("pine cutoff %u half mip before %.6f after %.6f\n", cutoff, oldMid, newMid);
            CHECK(newMid > oldMid + target * .25);
            CHECK(newMid < target * 1.10);
        }
        for (unsigned n = 256; n >= 8; n /= 2)
        {
            auto coverage = [&](const uint8_t *level) {
                std::vector<cutout::Texel> decoded(n * n);
                for (unsigned y = 0; y < n; ++y)
                    for (unsigned x = 0; x < n; ++x)
                        decoded[y * n + x][3] = uint8_t(greenAlpha(level, n, x, y, options.format)[1]);
                return cutout::filteredCoverage(decoded, n, float(cutoff));
            };
            const double area = coverage(mip), before = coverage(baseline);
            CAPTURE(n, cutoff, area, before, target);
            std::printf("pine cutoff %u mip %u before %.6f after %.6f target %.6f\n", cutoff, n, before, area, target);
            if (cutoff >= 128 && n == 256) CHECK(before < target * .10);
            if (cutoff == 192) CHECK(before == 0);
            CHECK(area >= target * .85);
            CHECK(area <= target * 1.15);
            mip += n * n;
            baseline += n * n;
        }
    }
}

TEST_CASE("Filtered leaf area stays stable before the smallest mips", "[synthetic][cutout][canopy]")
{
    Scratch scratch;
    constexpr unsigned side = 256;
    std::vector<uint32_t> leaves(side * side);
    // A loose canopy with many edges passing through a single bilinear patch.
    // Rotate each elliptical leaf separately and include fragments crossing the wrap.
    uint32_t state = 13;
    auto random = [&] {
        state = state * 1664525u + 1013904223u;
        return float(state >> 8) / 16777216.f;
    };
    for (unsigned l = 0; l < 310; ++l) {
        const int x = int(random() * side), y = int(random() * side);
        const float angle = 6.2831853f * random(), c = std::cos(angle), s = std::sin(angle);
        const float rx = 5.f + 3.f * random(), ry = 1.25f + 2.5f * random();
        for (int v = -8; v <= 8; ++v)
            for (int u = -8; u <= 8; ++u) {
                const float a = (u * c - v * s) / rx, b = (u * s + v * c) / ry;
                if (a * a + b * b < 1.f)
                    leaves[((y + v + side) % side) * side + (x + u + side) % side] = 0xff00ff00u;
            }
    }
    writeDds(scratch.path / "canopy.dds", false, side, leaves);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    const std::array<std::string, 1> paths{"canopy.dds"};
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3}) {
        const AtlasOptions options{side, 2, AtlasKind::Diffuse, format};
        const auto atlas = BakeDistantTextureAtlas(vfs, paths, options);
        REQUIRE(atlas.paths.size() == 2);
        size_t offset = atlas.pixels.size() / 2;
        double reference = 0;
        for (unsigned n = side; n >= 16; n /= 2) {
            const auto *mip = atlas.pixels.data() + offset;
            // Uniform sampling on texel centers and the spaces between them.
            const auto alpha = [&](unsigned x, unsigned y) {
                return float(greenAlpha(mip, n, x % n, y % n, format)[1]);
            };
            unsigned passed = 0;
            constexpr unsigned samples = 8;
            for (unsigned y = 0; y < n; ++y)
                for (unsigned x = 0; x < n; ++x) {
                    const float a = alpha(x, y), b = alpha(x + 1, y);
                    const float c = alpha(x, y + 1), d = alpha(x + 1, y + 1);
                    for (unsigned j = 0; j < samples; ++j) {
                        const float v = (j + .5f) / samples;
                        const float lo = std::lerp(a, c, v), hi = std::lerp(b, d, v);
                        for (unsigned i = 0; i < samples; ++i)
                            passed += std::lerp(lo, hi, (i + .5f) / samples) >= 128.f;
                    }
                }
            const double area = double(passed) / (n * n * samples * samples);
            if (n == side) {
                reference = area;
                REQUIRE(reference > .15);
                REQUIRE(reference < .30);
            }
            CAPTURE(n, format, reference, area);
            CHECK(std::abs(area - reference) < .02);
            offset += n * n * (format == AtlasFormat::BC3 ? 1 : 4);
        }
    }
}

TEST_CASE("Pine needle cutouts retain coverage and unassociated green through mip 3", "[synthetic][cutout]")
{
    Scratch scratch;
    std::vector<uint32_t> image(64 * 64);
    uint32_t state = 0;
    auto random = [&](unsigned limit) {
        state = 1664525u * state + 1013904223u;
        return (state >> 16) % limit;
    };
    // Tapered, antialiased silhouettes with subpixel slants, including needles
    // that cross the boundary of the tile. Empty background is transparent black.
    for (unsigned needle = 0; needle < 80; ++needle)
    {
        unsigned x = random(64), y = random(64), length = 8 + random(14);
        float slope = (int(random(101)) - 50) / 100.f;
        float width = 1.5f + random(4);
        for (unsigned j = 0; j < length; ++j)
        {
            float center = y + j * slope;
            float radius = 0.5f * width * (1.f - float(j) / length);
            for (int row = int(std::floor(center - radius)); row <= int(std::ceil(center + radius)); ++row)
            {
                float overlap = std::max(0.f, std::min(row + .5f, center + radius) -
                                               std::max(row - .5f, center - radius));
                auto a = uint32_t(std::lround(255 * overlap));
                auto &pixel = image[64 * ((row + 64) % 64) + (x + j) % 64];
                if (a > (pixel >> 24)) pixel = (a << 24) | 0xff00;
            }
        }
    }
    const double reference = double(std::ranges::count_if(image, [](uint32_t p) { return p >> 31; })) / image.size();
    REQUIRE(reference > 0.31);
    REQUIRE(reference < 0.39);
    writeDds(scratch.path / "needles.dds", false, 64, image);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    std::array<std::string,1> paths{"needles.dds"};
    // The normal-atlas path runs the original D3D11 GenerateMips for this RGBA8 source.
    for (auto [kind, format] : {std::pair{AtlasKind::Normal, AtlasFormat::RGBA8},
                                std::pair{AtlasKind::Diffuse, AtlasFormat::RGBA8},
                                std::pair{AtlasKind::Diffuse, AtlasFormat::BC3}})
    {
        auto atlas = BakeDistantTextureAtlas(vfs, paths, {64, 2, kind, format});
        REQUIRE(atlas.paths.size() == 2);
        size_t offset = atlas.pixels.size() / 2;
        double mipZeroCoverage{};
        for (unsigned level = 0, n = 64; level <= 3; ++level, n /= 2)
        {
            unsigned pass = 0, minGreen = 255;
            for (unsigned y = 0; y < n; ++y)
                for (unsigned x = 0; x < n; ++x)
                {
                    auto [g, a] = greenAlpha(atlas.pixels.data() + offset, n, x, y, format);
                    pass += a >= 128;
                    minGreen = std::min(minGreen, g);
                }
            const double coverage = double(pass) / (n * n);
            if (level == 0)
            {
                mipZeroCoverage = coverage;
                if (format == AtlasFormat::RGBA8) CHECK(coverage == reference);
                else CHECK(std::abs(coverage - reference) < .01);
            }
            CAPTURE(level, format, coverage, mipZeroCoverage, minGreen);
            if (kind == AtlasKind::Diffuse)
            {
                CHECK(std::abs(coverage - mipZeroCoverage) <= mipZeroCoverage * 0.12);
                CHECK(minGreen == 255);
            }
            else if (level == 3) CHECK(coverage < reference * 0.88);
            std::printf("%s %s mip %u: %.3f%%, minimum green %u\n", kind == AtlasKind::Diffuse ? "Cutout" : "Naive",
                        format == AtlasFormat::BC3 ? "BC3" : "RGBA8", level, 100 * coverage, minGreen);
            offset += format == AtlasFormat::BC3 ? n * n : n * n * 4;
        }
    }
}

namespace
{
void writeTestGrassNif(const fs::path &path, bool mixed, float opacity = 1.f)
{
    nifly::NifFile nif;
    nif.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> vertices{{0,0,0}, {4,0,0}, {0,0,8}};
    const std::vector<nifly::Vector2> uv{{0,0}, {1,0}, {0,1}};
    const std::vector<nifly::Triangle> tris{{0,1,2}};
    auto add = [&](const char *name, uint16_t flags) {
        auto *s = nif.CreateShapeFromData(name, &vertices, &tris, &uv);
        REQUIRE(s);
        std::string texture = "Textures/Test/Leaf.dds";
        nif.SetTextureSlot(s, texture);
        auto *shader = dynamic_cast<nifly::BSLightingShaderProperty *>(nif.GetShader(s));
        REQUIRE(shader);
        shader->alpha = opacity;
        // Real grass packs leave this zero. The grass shader never reads it.
        if (!mixed) shader->uvScale = {0.f, 0.f};
        if (flags)
        {
            auto alpha = std::make_unique<nifly::NiAlphaProperty>();
            alpha->flags = flags;
            alpha->threshold = 96;
            nif.AssignAlphaProperty(s, std::move(alpha));
        }
    };
    if (mixed)
    {
        add("opaque", 0);
        add("fog", 1);
        add("fence", 512);
    }
    add("leaf", 513);
    REQUIRE(nif.Save(path) == 0);
}

// A legacy NiTriShape with no regular triangles. An optional rigid trunk
// makes the old loader return a valid but incomplete model instead of a skip.
void writePartitionPlant(const fs::path &path, bool trunk)
{
    nifly::NifFile nif;
    nif.Create(nifly::NiVersion::getSK());
    const std::vector<nifly::Vector3> vertices{{0,0,0}, {4,0,0}, {0,0,8}};
    const std::vector<nifly::Vector2> uv{{0,0}, {1,0}, {0,1}};
    const std::vector<nifly::Triangle> empty, faces{{0,1,2}};
    if (trunk) REQUIRE(nif.CreateShapeFromData("Trunk", &vertices, &faces, &uv));
    auto *leaves = nif.CreateShapeFromData("Leaves", &vertices, &empty, &uv);
    REQUIRE(leaves);
    std::string texture = "Textures/Test/Leaves.dds";
    nif.SetTextureSlot(leaves, texture);
    nif.CreateSkinning(leaves);
    auto &header = nif.GetHeader();
    auto *skin = header.GetBlock<nifly::NiSkinInstance>(leaves->SkinInstanceRef());
    REQUIRE(skin);
    auto *parts = header.GetBlock(skin->skinPartitionRef);
    REQUIRE(parts);
    parts->numPartitions = 1;
    parts->partitions.assign(1, {});
    auto &part = parts->partitions.front();
    part.hasVertexMap = part.hasFaces = true;
    part.numVertices = 3;
    part.vertexMap = {0,1,2};
    part.numTriangles = 1;
    part.triangles = faces;
    REQUIRE(nif.Save(path, {.optimize = false, .sortBlocks = false}) == 0);
}

void writeTestCell(const fs::path &path, uint32_t count, const std::string &mesh = "grass/Test.nif")
{
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    auto put = [&]<typename T>(const T &v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
    put(1u);
    put(uint32_t(mesh.size() + 1));
    f.write(mesh.c_str(), mesh.size() + 1);
    put(120.f);
    put(42u);
    put(std::array<uint8_t,3>{});
    put(1u);
    put(std::array<float,6>{0,0,0,64,64,64});
    put(0u);
    put(count);
    put(16u);
    for (uint32_t i = 0; i < count; ++i)
    {
        std::array<uint16_t,16> lanes{};
        lanes[0] = FloatToHalf(float(i));
        lanes[3] = FloatToHalf(.75f);
        lanes[5] = lanes[11] = FloatToHalf(1.f);
        lanes[8] = FloatToHalf(-1.f);
        lanes[13] = FloatToHalf(.25f);
        put(lanes);
    }
}
}

TEST_CASE("NIF filter drops only blend without alpha test", "[synthetic]")
{
    Scratch scratch;
    auto path = scratch.path / "mixed.nif";
    writeTestGrassNif(path, true);
    std::vector<RawSubmeshInput> meshes;
    uint64_t hash{};
    uint32_t stripped{};
    REQUIRE(LoadNif(path, {.skipAlphaBlendedOnly = false}, meshes, hash));
    REQUIRE(meshes.size() == 4);
    REQUIRE(LoadNif(path, {.strippedAlphaBlended = &stripped}, meshes, hash));
    CHECK(stripped == 1);
    std::vector<std::string> names;
    for (const auto &m : meshes) names.push_back(m.name);
    std::ranges::sort(names);
    CHECK(names == std::vector<std::string>{"fence", "leaf", "opaque"});
}

TEST_CASE("Authored alpha metadata survives cold, local and verified MO2 geometry hits", "[synthetic][cutout][authored]")
{
    Scratch scratch;
    writeTestGrassNif(scratch.path / "mixed.nif", true, .75f);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    SwldWorldData scene;
    scene.meshes = {{"mixed.nif", world::FormType::Static}};
    const auto cache = scratch.path / "first";
    CookWorldOptions opts;
    opts.writeReuseIndex = true;
    WorldCookManifest manifest;
    REQUIRE(CookWorld(scene, vfs, cache, opts, manifest).cooked == 1);
    const auto expected = manifest.meshes.at(0).diffuseTests;
    CHECK(std::ranges::any_of(expected, [](const auto &v) { return v.second == (96.f / 255.f) / .75f; }));
    CHECK(std::ranges::any_of(expected, [](const auto &v) { return v.second == 0.f; }));
    REQUIRE(CookWorld(scene, vfs, cache, opts, manifest).cacheHits == 1);
    REQUIRE(manifest.meshes[0].diffuseTests == expected);
    // A same-length damaged header must not silently lose the authored cutoff.
    const auto file = cache / manifest.meshes[0].snanRelPath;
    std::fstream(file, std::ios::binary | std::ios::in | std::ios::out).put('!');
    REQUIRE(CookWorld(scene, vfs, cache, opts, manifest).cooked == 1);
    REQUIRE(manifest.meshes[0].diffuseTests == expected);
    fs::rename(cache / "tamriel.sman", cache / "world.sman");
    opts.reuseDirectory = cache;
    REQUIRE(CookWorld(scene, vfs, scratch.path / "second", opts, manifest).cacheHits == 1);
    CHECK(manifest.meshes[0].diffuseTests == expected);
}

TEST_CASE("WorldCooker fails closed on non-default FoliageLodMode or trim option", "[synthetic][foliage-lod]")
{
    Scratch scratch;
    writeTestGrassNif(scratch.path / "mixed.nif", true, .75f);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    SwldWorldData scene;
    scene.meshes = {{"mixed.nif", world::FormType::Static}};

    {
        CookWorldOptions opts;
        opts.dagConfig.foliageLodMode = FoliageLodMode::PreserveAreaCards;
        WorldCookManifest manifest;
        const auto stats = CookWorld(scene, vfs, scratch.path / "mode_guard", opts, manifest);
        CHECK(stats.cooked == 0);
        CHECK(stats.failed == 1);
        REQUIRE(manifest.meshes.size() == 1);
        CHECK(manifest.meshes[0].status == CookStatus::Failed);
        CHECK(manifest.meshes[0].error.find("FoliageLodMode") != std::string::npos);
    }
    {
        CookWorldOptions opts;
        opts.dagConfig.foliageTrimEmptyCards = true;
        WorldCookManifest manifest;
        const auto stats = CookWorld(scene, vfs, scratch.path / "trim_guard", opts, manifest);
        CHECK(stats.cooked == 0);
        CHECK(stats.failed == 1);
        REQUIRE(manifest.meshes.size() == 1);
        CHECK(manifest.meshes[0].status == CookStatus::Failed);
        CHECK(manifest.meshes[0].error.find("FoliageLodMode") != std::string::npos);
    }
}

TEST_CASE("Opaque consumers survive local and imported SNAN hits without absorbing cutouts",
          "[synthetic][cutout][landscape]")
{
    Scratch scratch;
    writeTestGrassNif(scratch.path / "mixed.nif", true);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    SwldWorldData scene;
    scene.meshes = {{"mixed.nif", world::FormType::Static}};
    const auto cache = scratch.path / "first";
    CookWorldOptions opts;
    opts.writeReuseIndex = true;
    WorldCookManifest manifest;
    auto verify = [&] {
        const auto &m = manifest.meshes.at(0);
        REQUIRE(m.diffuseTests.size() == 3); // 1 opaque, 1 tested and 1 tested + blended, same path
        REQUIRE(m.opaqueUses == std::vector<std::string>{"textures\\test\\leaf.dds"});
    };
    REQUIRE(CookWorld(scene, vfs, cache, opts, manifest).cooked == 1);
    verify();
    REQUIRE(CookWorld(scene, vfs, cache, opts, manifest).cacheHits == 1);
    verify();
    fs::rename(cache / "tamriel.sman", cache / "world.sman");
    opts.reuseDirectory = cache;
    REQUIRE(CookWorld(scene, vfs, scratch.path / "second", opts, manifest).cacheHits == 1);
    verify();
}

TEST_CASE("Only registered landscapes with verified original consumers opt into ordinary mips",
          "[synthetic][cutout][landscape]")
{
    const std::string soil = "textures\\landscape\\soil.dds";
    SwldWorldData scene;
    scene.meshes = {{"meshes\\landscape\\bank.nif"}};
    WorldCookManifest manifest;
    auto &m = manifest.meshes.emplace_back();
    m.status = CookStatus::Cooked;
    m.sourceHash = 77;
    m.submeshCount = 2;
    m.clusterCount = 1;
    m.diskBytes = 1;
    m.snanRelPath = "meshes/bank.snan";
    m.diffusePaths = {soil};
    const LandscapeBindings bindings{{1, 0, 77, 0, 2, "textures\\landscape\\soil.dds", "textures\\landscape\\soil_n.dds"}};
    CHECK(OpaqueLandscapeUses(bindings, scene, manifest).empty());
    m.opaqueUses = {soil, soil};
    CHECK(OpaqueLandscapeUses({}, scene, manifest).empty());
    CHECK(OpaqueLandscapeUses(bindings, scene, manifest) == m.opaqueUses);
    CHECK(OpaqueLandscapeUses(bindings, scene, manifest, {soil}).empty()); // Also swapped onto a tested skirt.
    m.sourceHash = 78;
    CHECK(OpaqueLandscapeUses(bindings, scene, manifest).empty());
    m.sourceHash = 77;
    auto &other = manifest.meshes.emplace_back();
    other.status = CookStatus::CacheHit;
    other.diffusePaths = {soil}; // Incomplete consumer metadata.
    CHECK(OpaqueLandscapeUses(bindings, scene, manifest).empty());
    other.opaqueUses = {soil};
    CHECK(OpaqueLandscapeUses(bindings, scene, manifest).size() == 3);
    other.status = CookStatus::Failed;
    CHECK(OpaqueLandscapeUses(bindings, scene, manifest).empty());
}

TEST_CASE("Opaque landscape RGB ignores unrelated alpha only with complete proof, including reuse",
          "[synthetic][cutout][landscape]")
{
    Scratch temp;
    constexpr unsigned size = 16;
    std::vector<uint32_t> data(size * size);
    for (unsigned y = 0; y < size; ++y)
        for (unsigned x = 0; x < size; ++x)
            data[y * size + x] = ((x + y) & 1) ? 0xff00ff00u : 0x000000ffu;
    fs::create_directories(temp.path / "textures" / "landscape");
    const std::array<std::string, 9> paths{
        "textures\\landscape\\soil.dds", "textures\\landscape\\unknown.dds", "textures\\landscape\\leaf.dds",
        "textures\\landscape\\mixed.dds", "textures\\landscape\\foliage.dds", "textures\\landscape\\grass.dds",
        "textures\\landscape\\new.dds", "textures\\control.dds", "textures\\landscape\\duplicate.dds"};
    for (const auto &p : paths) writeDds(temp.path / p, false, size, data);
    const std::vector<std::pair<std::string, float>> tests{
        {paths[0], 0.f}, {paths[0], 0.f}, {paths[1], 0.f}, {paths[1], 0.f}, {paths[2], .35f}, {paths[3], 0.f},
        {paths[3], .5f}, {paths[4], 0.f}, {paths[5], 0.f}, {paths[7], 0.f}, {paths[8], 0.f}};
    // Include contradictory evidence deliberately. Neither an overcount nor an
    // undercount can authorize a slice, and a nonzero test always vetoes.
    std::vector<std::string> proofs(paths.begin(), paths.end());
    proofs.insert(proofs.end(), {paths[0], paths[3], paths[8]});
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(temp.path);
    for (auto format : {AtlasFormat::RGBA8, AtlasFormat::BC3})
    {
        CAPTURE(format);
        AtlasOptions opts{size, 10, AtlasKind::Diffuse, format};
        opts.diffuseTests = tests;
        opts.foliageUses = std::span(paths).subspan(4, 1);
        opts.grassCandidates = std::span(paths).subspan(5, 1);
        AtlasReuse reuse;
        reuse.outputIndex = temp.path / "original.sidx";
        const auto old = BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse);
        REQUIRE(old.paths.size() == paths.size() + 1);
        const size_t stride = old.pixels.size() / old.paths.size();
        reuse.previousIndex = reuse.outputIndex;
        reuse.previousAtlas = temp.path / "original.satl";
        old.Save(reuse.previousAtlas);
        reuse.outputIndex = temp.path / "ordinary.sidx";
        opts.opaqueLandscapeUses = proofs;
        const auto now = BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse);
        REQUIRE(now.paths == old.paths);
        REQUIRE(now.pixels.size() == old.pixels.size());
        CHECK(reuse.hits == paths.size() - 1);
        CHECK(std::equal(now.pixels.begin() + 2 * stride, now.pixels.end(), old.pixels.begin() + 2 * stride));
        const size_t mip = stride + size * size * (format == AtlasFormat::BC3 ? 1u : 4u);
        const auto green = greenAlpha(now.pixels.data() + mip, 8, 0, 0, format)[0];
        CHECK(greenAlpha(old.pixels.data() + mip, 8, 0, 0, format)[0] > 220);
        CHECK(green > 110);
        CHECK(green < 150);
        CHECK(BakeDistantTextureAtlas(vfs, paths, opts).pixels == now.pixels);
        reuse.previousAtlas = temp.path / "ordinary.satl";
        now.Save(reuse.previousAtlas);
        reuse.previousIndex = reuse.outputIndex;
        reuse.outputIndex.clear();
        for (bool fast : {false, true})
        {
            reuse.fastSources = fast;
            opts.opaqueLandscapeUses = proofs;
            CHECK(BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse).pixels == now.pixels);
            CHECK(reuse.hits == paths.size());
            opts.opaqueLandscapeUses = {};
            CHECK(BakeDistantTextureAtlas(vfs, paths, opts, nullptr, &reuse).pixels == old.pixels);
            CHECK(reuse.hits == paths.size() - 1);
        }
    }
}

TEST_CASE("A material opacity below the alpha test blocks fitting", "[synthetic][cutout][authored]")
{
    Scratch scratch;
    writeTestGrassNif(scratch.path / "mixed.nif", true, .25f);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    SwldWorldData scene;
    scene.meshes = {{"mixed.nif", world::FormType::Static}};
    WorldCookManifest manifest;
    REQUIRE(CookWorld(scene, vfs, scratch.path / "cache", {}, manifest).cooked == 1);
    CHECK(manifest.meshes.at(0).opaqueUses.empty());
    const auto &consumers = manifest.meshes.at(0).diffuseTests;
    REQUIRE_FALSE(consumers.empty());
    CHECK(std::ranges::all_of(consumers, [](const auto &v) { return v.second == 0; }));
}

TEST_CASE("Intermediate opacity gradients use ordinary mip filtering", "[synthetic]")
{
    Scratch scratch;
    std::vector<uint32_t> image(16 * 16);
    for (unsigned y = 0; y < 16; ++y)
        for (unsigned x = 0; x < 16; ++x)
            image[y * 16 + x] = ((40u + 11 * x) << 24) | (x * 16);
    writeDds(scratch.path / "mist.dds", false, 16, image);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    std::array<std::string,1> paths{"mist.dds"};
    auto diffuse = BakeDistantTextureAtlas(vfs, paths, {16, 2, AtlasKind::Diffuse});
    auto ordinary = BakeDistantTextureAtlas(vfs, paths, {16, 2, AtlasKind::Normal});
    REQUIRE(diffuse.paths.size() == 2);
    REQUIRE(diffuse.paths == ordinary.paths);
    size_t offset = diffuse.pixels.size() / 2;
    CHECK(std::ranges::equal(std::span(diffuse.pixels).subspan(offset), std::span(ordinary.pixels).subspan(offset)));
}

TEST_CASE("Packing a tuft preserves rounding at byte boundaries", "[synthetic][grass][grass-meta]")
{
    const auto reference = [](float yaw, float scale, float brightness) {
        constexpr float circle = 6.28318530717958647692f;
        float wrapped = std::fmod(yaw, circle);
        if (wrapped < 0) wrapped += circle;
        const auto byte = [](float value) { return uint32_t(std::lround(std::clamp(value, 0.f, 1.f) * 255.f)); };
        return 17u | (byte(wrapped / circle) << 8) | (byte((scale - .25f) / 2.f) << 16) |
               (byte(brightness / 1.5f) << 24);
    };
    for (int i = -256; i <= 510; ++i)
    {
        const float tie = (float(i) + .5f) / 255.f;
        for (float t : {std::nextafter(tie, -10.f), tie, std::nextafter(tie, 10.f)})
        {
            const auto yaw = t * 6.28318530717958647692f, scale = .25f + t * 2.f, brightness = t * 1.5f;
            CHECK(PackGrassInstanceMeta(17, yaw, scale, brightness) == reference(yaw, scale, brightness));
        }
    }
}

TEST_CASE("Distant grass cache bytes and counts are independent of worker count", "[synthetic][grass]")
{
    Scratch tmp;
    fs::create_directories(tmp.path / "grass");
    fs::create_directories(tmp.path / "meshes/grass");
    writeTestGrassNif(tmp.path / "meshes/grass/test.nif", false);
    writeTestGrassNif(tmp.path / "meshes/grass/mixed.nif", true);
    const std::array names{"grass/Test.nif", "grass/Missing.nif", "grass/Mixed.nif"};
    for (unsigned i = 0; i < 12; ++i)
        writeTestCell(tmp.path / "grass" / ("Tamrielx" + std::to_string(i) + "y0.cgid"), 3 + i, names[i % names.size()]);

    world::VirtualFileSystem vfs;
    vfs.MountIndexedLooseRoots(std::array{tmp.path}, std::array<std::string_view, 2>{"grass", "meshes"});
    SgrsGrassCache serial, parallel;
    GrassCookStats a, b;
    BuildDistantGrassCache({}, "Tamriel", vfs, {.threads = 1}, serial, a);
    BuildDistantGrassCache({}, "Tamriel", vfs, {.threads = 8}, parallel, b);
    REQUIRE(serial.cells.size() == 12);
    REQUIRE(serial.meshes.size() >= 2);
    REQUIRE_FALSE(serial.instances.empty());
    REQUIRE(a.skippedMeshes.size() == 1);
    REQUIRE(SaveSgrsFile(tmp.path / "one.sgrs", serial));
    REQUIRE(SaveSgrsFile(tmp.path / "eight.sgrs", parallel));
    CHECK(read(tmp.path / "one.sgrs") == read(tmp.path / "eight.sgrs"));
    CHECK(a.rawInstances == b.rawInstances);
    CHECK(a.retainedTufts == b.retainedTufts);
    CHECK(a.referencedNifs == b.referencedNifs);
    CHECK(a.cookedNifs == b.cookedNifs);
    CHECK(a.cappedNifs == b.cappedNifs);
    CHECK(a.diffusePaths == b.diffusePaths);
    CHECK(a.skippedMeshes == b.skippedMeshes);
    CHECK(a.seasons == b.seasons);
    CHECK(a.sources == b.sources);
}

TEST_CASE("Grass cooking uses winning cells, deterministic transforms and local mesh ranges", "[synthetic]")
{
    Scratch scratch;
    auto high = scratch.path / "high", low = scratch.path / "low";
    fs::create_directories(high / "grass");
    fs::create_directories(low / "grass");
    fs::create_directories(high / "meshes/grass");
    writeTestGrassNif(high / "meshes/grass/test.nif", false);
    writeTestCell(high / "grass/Tamrielx12y0.cgid", 6);
    writeTestCell(low / "grass/Tamrielx12y0.cgid", 30);
    writeTestCell(low / "grass/Tamrielx13y0.cgid", 1);
    writeTestCell(low / "grass/Otherx0y0.cgid", 10);
    world::VirtualFileSystem vfs;
    vfs.MountIndexedLooseRoots(std::array{high, low}, std::array<std::string_view,2>{"grass", "meshes"});
    GrassCookStats stats;
    SgrsGrassCache cache;
    BuildDistantGrassCache({}, "tamriel", vfs, {}, cache, stats);
    REQUIRE(cache.cells.size() == 2);
    CHECK(stats.rawInstances == 7);
    CHECK(stats.retainedTufts == 3);
    REQUIRE(cache.meshes.size() == 1);
    CHECK(cache.meshes[0].alphaThreshold == 96.f / 255.f);
    CHECK(cache.meshes[0].boundingRadius == 8.f);
    CHECK(stats.diffusePaths == std::vector<std::string>{"textures\\test\\leaf.dds"});
    REQUIRE(cache.vertices.size() == 3);
    CHECK(cache.vertices[1].uvHalf == PackHalf2(1,0));
    CHECK(cache.indices == std::vector<uint32_t>{0,1,2});
    // Unpainted plant, 8 units high. Its tip is fully exposed and its root is not.
    CHECK(cache.vertices[0].color == 0x00ffffffu);
    CHECK(cache.vertices[2].color == 0xffffffffu);
    CHECK(cache.vertices[1].clump == EncodeOctahedralSnorm16(4, 0, 4));
    CHECK(cache.meshes[0].flags == 0);
    REQUIRE(cache.instances.size() == 3);
    CHECK(cache.instances[1].pos[0] == 49155.f);
    // writeTestCell maps local +X to world -Y. Check the draw direction independently of the packer.
    const float angle = float((cache.instances[0].packed >> 8) & 255u) * (6.28318530718f / 255.f);
    CHECK(std::abs(std::cos(angle)) < .013f);
    CHECK(std::sin(angle) < -.999f);
    CHECK(cache.instances[0].packed == PackGrassInstanceMeta(0, -1.5707963f, 1.25f * 1.15f, .75f));
    CHECK(cache.cells[1].instanceOffset == 2);
    CHECK(cache.cells[0].aabbMax[2] > 11.f);
    auto file = scratch.path / "grass.sgrs";
    REQUIRE(SaveSgrsFile(file, cache));
    SgrsGrassCache readback;
    REQUIRE(LoadSgrsFile(file, readback));
    CHECK(readback.meshes[0].nifPath == "meshes\\grass\\test.nif");
    CHECK(std::ranges::equal(readback.vertices, cache.vertices, [](const auto &a, const auto &b) {
        return !std::memcmp(&a, &b, sizeof(a));
    }));
    {
        // Version 1 stored positions and UVs only, and no mesh flags.
        auto bytes = read(file);
        std::vector<uint8_t> old(bytes.begin(), bytes.begin() + 32 + 40);
        old[4] = 1;
        for (size_t i = 0; i < 3; ++i)
            old.insert(old.end(), bytes.begin() + 72 + 28 * i, bytes.begin() + 72 + 28 * i + 16);
        const auto names = cache.meshes[0].nifPath.size() + cache.meshes[0].diffusePath.size();
        old.insert(old.end(), bytes.begin() + 72 + 84, bytes.end() - names - 4);
        old.insert(old.end(), bytes.end() - names, bytes.end());
        std::ofstream(scratch.path / "v1", std::ios::binary).write(reinterpret_cast<const char *>(old.data()), old.size());
        SgrsGrassCache v1;
        REQUIRE(LoadSgrsFile(scratch.path / "v1", v1));
        CHECK(v1.vertices[1].uvHalf == cache.vertices[1].uvHalf);
        CHECK(v1.vertices[0].color == 0xffffffffu);
        CHECK(v1.instances.size() == cache.instances.size());
        CHECK(v1.meshes[0].nifPath == cache.meshes[0].nifPath);
    }
    REQUIRE(SaveSgrsFile(scratch.path / "roundtrip", readback));
    CHECK(read(file) == read(scratch.path / "roundtrip"));
    BuildDistantGrassCache({}, "Tamriel", vfs, {.threads=1}, cache, stats);
    REQUIRE(SaveSgrsFile(scratch.path / "repeat", cache));
    CHECK(read(file) == read(scratch.path / "repeat"));
    {
        // One file per season. Alphabetical order must not choose autumn.
        const auto seasonal = scratch.path / "seasonal";
        fs::create_directories(seasonal);
        for (const auto &[tag, count] : {std::pair{"AUT", 3}, {"SPR", 9}, {"SUM", 12}, {"WIN", 6}})
            writeTestCell(seasonal / (std::string("Tamrielx12y0.") + tag + ".cgid"), count);
        const auto cells = [&](const char *season) {
            GrassCookOptions options;
            options.season = season;
            SgrsGrassCache grass;
            GrassCookStats result;
            BuildDistantGrassCache(seasonal, "Tamriel", vfs, options, grass, result);
            REQUIRE(result.seasons.size() == 1);
            return std::pair{result.seasons.begin()->first, result.rawInstances};
        };
        CHECK(cells("") == std::pair{std::string("sum"), uint64_t(12)});
        CHECK(cells("aut") == std::pair{std::string("aut"), uint64_t(3)});
        writeTestCell(seasonal / "Tamrielx12y0.cgid", 15);
        CHECK(cells("") == std::pair{std::string(), uint64_t(15)});
        CHECK(cells("win") == std::pair{std::string("win"), uint64_t(6)});
    }
    std::ofstream(low / "grass/Tamrielx13y0.cgid", std::ios::app).put('x');
    REQUIRE_THROWS_WITH(BuildDistantGrassCache({}, "Tamriel", vfs, {}, cache, stats),
                        (low / "grass" / "Tamrielx13y0.cgid").string() + ": Trailing CGID data");
    BuildDistantGrassCache({}, "Tamriel", vfs, {.skipMalformedCells=true}, cache, stats);
    REQUIRE(stats.skippedCells.size() == 1);
    CHECK(stats.skippedCells.front().ends_with("Trailing CGID data"));
    REQUIRE(cache.cells.size() == 1);
    CHECK(cache.cells.front().cellX == 12);
    CHECK(stats.rawInstances == 6);
    CHECK(stats.retainedTufts == 2);
    CHECK(stats.sources.size() == 3); // one model, both cells
    writeTestCell(low / "grass/Tamrielx13y0.cgid", 1);
    BuildDistantGrassCache(low / "grass", "Tamriel", vfs, {.thinningStride=1, .maxCells=1}, cache, stats);
    CHECK(cache.cells.size() == 1);
    CHECK(cache.instances.size() == 30);
    REQUIRE_THROWS(BuildDistantGrassCache({}, "Tamriel", vfs, {.thinningStride=17}, cache, stats));
}

TEST_CASE("Fallback grass follows weighted source GNAM while sparse winter files win", "[synthetic][grass][seasons]")
{
    Scratch scratch;
    const auto root = scratch.path, dir = root / "grass";
    fs::create_directories(dir);
    fs::create_directories(root / "meshes/grass");
    for (const char *name : {"test.nif", "snow.nif", "frost.nif"})
        writeTestGrassNif(root / "meshes/grass" / name, false);
    writeTestCell(dir / "Tamrielx12y0.cgid", 900);
    auto land = std::make_shared<world::GrassLandscape>();
    auto tile = std::make_shared<world::GrassTile>();
    land->tiles[{12, 0}] = tile;
    auto &q = tile->at(0);
    q.layers[0] = 10;
    q.layers[1] = 11;
    land->models[1] = {"meshes\\grass\\test.nif", 40};
    land->models[2] = {"meshes\\grass\\snow.nif", 40};
    land->models[3] = {"meshes\\grass\\frost.nif", 80};
    land->grasses[10] = {1};
    land->grasses[11] = {1};
    land->grasses[20] = {};
    land->grasses[21] = {2};
    world::SeasonalGrass ground{land, {{10, 20}, {11, 21}}, 111};
    GrassCookOptions opts{.season = "win", .ground = &ground};
    world::VirtualFileSystem vfs;
    vfs.MountIndexedLooseRoots(std::array{root}, std::array<std::string_view, 2>{"grass", "meshes"});
    CHECK_FALSE(SameGrassCells({}, "Tamriel", vfs, opts, "sum"));
    GrassCookStats stats;
    SgrsGrassCache grass;
    const auto cook = [&] { BuildDistantGrassCache(dir, "Tamriel", vfs, opts, grass, stats); };
    q.paint[1].assign(289, 102); // 60% of matching coverage becomes bare snow.
    cook();
    CHECK(stats.rawInstances == 900);
    CHECK(grass.instances.empty());
    CHECK(grass.meshes.empty());
    CHECK(WinterGrassNotice(stats).contains("Seasonal ground rules"));
    CHECK(WinterGrassNotice(stats).contains("Grass Cache Helper NG"));
    q.paint[1].assign(289, 153);
    cook();
    REQUIRE(grass.meshes.size() == 1);
    CHECK(grass.meshes.front().nifPath == land->models[2].path);
    REQUIRE(grass.instances.size() == 300);
    CHECK(grass.instances[1].pos[0] == 49155.f);
    // At the quadrant corner, three surrounding snowy vertices outweigh the bare center.
    q.paint[1][0] = 0;
    q.paint[1][1] = q.paint[1][17] = q.paint[1][18] = 255;
    cook();
    REQUIRE_FALSE(grass.instances.empty());
    CHECK(grass.instances[0].pos[0] == 49152.f);
    q.paint[1].assign(289, 128); // A 50/50 tie is not a majority, in either layer order.
    cook();
    CHECK(grass.instances.size() == 300);
    std::swap(q.layers[0], q.layers[1]);
    cook();
    CHECK(grass.instances.size() == 300);
    std::swap(q.layers[0], q.layers[1]);
    // A 30% buried overlay ties two live overlays at 10% + 20%.
    q.layers = {0, 10, 11, 11};
    q.paint[1].assign(289, 77);
    q.paint[2].assign(289, 26);
    q.paint[3].assign(289, 51);
    cook();
    CHECK(grass.instances.size() == 300);
    q.paint[1].assign(289, 78);
    cook();
    CHECK(grass.instances.empty());
    q.layers = {10, 11};
    q.paint[2].clear();
    q.paint[3].clear();
    q.paint[1].assign(289, 153);
    // Only the base actually grows the source grass, despite the overlay's majority.
    land->grasses[11] = {3};
    cook();
    CHECK(grass.instances.empty());
    // Unknown cliff model: retain only where some viable layer exceeds 10%.
    land->grasses[10] = {3};
    cook();
    CHECK(grass.instances.size() == 300);
    q.paint[1].assign(289, 26); // 10% rounds up to 26/255.
    cook();
    CHECK(grass.instances.empty());
    q.paint[1].assign(289, 27);
    cook();
    CHECK(grass.instances.size() == 300);
    land->grasses[11] = {1};
    q.paint[1].assign(289, 255);
    land->models[2].density = 0;
    cook();
    CHECK(grass.instances.empty());
    land->models[2].density = 10; // GRAS percentage drops to one quarter of source.
    cook();
    CHECK(grass.instances.size() > 45);
    CHECK(grass.instances.size() < 105);
    const auto first = grass.instances;
    opts.threads = 1;
    cook();
    REQUIRE(grass.instances.size() == first.size());
    CHECK(std::memcmp(first.data(), grass.instances.data(), first.size() * sizeof(SgrsGrassInstance)) == 0);
    land->models[4] = {land->models[1].path, 10}; // Same mesh, different GRAS record.
    land->grasses[21] = {4};
    cook();
    REQUIRE(grass.meshes.size() == 1);
    CHECK(grass.meshes[0].nifPath == land->models[1].path);
    CHECK(grass.instances.size() == first.size());
    land->models[2].density = 60;
    land->grasses[21] = {2, 3};
    cook();
    REQUIRE(grass.meshes.size() == 2);
    CHECK(grass.instances.size() == 300); // Higher density never spawns extras or thins.
    // Four equally dense sources -> one equally dense replacement. Keep one quarter.
    land->models[2].density = land->models[3].density = 40;
    land->models[5] = {"meshes\\grass\\summer.nif", 40};
    land->models[6] = {"meshes\\grass\\spring.nif", 40};
    land->grasses[11] = {1, 3, 5, 6};
    land->grasses[21] = {2};
    cook();
    REQUIRE(grass.meshes.size() == 1);
    CHECK(grass.meshes[0].nifPath == land->models[2].path);
    CHECK(grass.instances.size() == first.size());
    // A shared mesh still participates in the weighted draw. Total stays 40/160.
    land->models[2].density = 30;
    land->grasses[21] = {4, 2};
    cook();
    REQUIRE(grass.meshes.size() == 2);
    CHECK(grass.instances.size() == first.size());
    const auto shared = std::ranges::count_if(grass.instances, [&](const auto& tuft) {
        return grass.meshes.at(tuft.packed & 255).nifPath == land->models[1].path;
    });
    CHECK(shared > 0);
    CHECK(shared < std::ssize(grass.instances) / 2);
    ground.swaps.erase(11);
    cook();
    REQUIRE(grass.meshes.size() == 1);
    CHECK(grass.meshes[0].nifPath == land->models[1].path);
    CHECK(grass.instances.size() == 300);
    ground.swaps[11] = 21;

    land->grasses[11] = {1};
    land->models[2].density = 40;
    land->grasses[21] = {2};
    BuildDistantGrassCache({}, "Tamriel", vfs, opts, grass, stats);
    const auto old = root / "old", next = root / "next";
    fs::create_directories(old);
    fs::create_directories(next);
    REQUIRE(SaveSgrsFile(old / "grass.sgrs", grass));
    SaveGrassIndex(old, "Tamriel", vfs, opts, grass, stats, ProfileTimestamp() + 36'000'000'000);
    REQUIRE(ReuseGrassCache(old, next, "Tamriel", vfs, opts, false, grass, stats));
    CHECK(stats.seasonalGround);
    ++ground.inputs;
    CHECK_FALSE(ReuseGrassCache(old, next, "Tamriel", vfs, opts, false, grass, stats));

    writeTestCell(dir / "Tamrielx13y0.cgid", 90);
    writeTestCell(dir / "Tamrielx13y0.WIN.cgid", 12);
    cook();
    REQUIRE(grass.cells.size() == 2);
    CHECK(grass.cells[0].instanceCount == 300);
    CHECK(grass.cells[1].instanceCount == 4);
    CHECK(grass.meshes.at(grass.instances.at(grass.cells[1].instanceOffset).packed & 255).nifPath == land->models[1].path);
    std::ofstream(dir / "Tamrielx13y0.WIN.cgid", std::ios::binary).write("\0\0\0\0", 4);
    cook();
    CHECK(grass.cells[1].instanceCount == 0);
    CHECK(stats.seasons.at("win") == 1);
    CHECK(stats.seasons.at("") == 1);
}

TEST_CASE("Seasonal grass shares only identical cell selections and can detach for different UVs", "[synthetic][grass][seasons]")
{
    Scratch scratch;
    const auto base = scratch.path, season = base / "sum", dir = base / "grass";
    fs::create_directories(season);
    fs::create_directories(dir);
    fs::create_directories(base / "meshes/grass");
    writeTestGrassNif(base / "meshes/grass/test.nif", false);
    writeTestCell(dir / "Tamrielx12y0.sum.cgid", 30);
    writeTestCell(dir / "Tamrielx13y0.cgid", 6);
    world::VirtualFileSystem vfs;
    vfs.MountIndexedLooseRoots(std::array{base}, std::array<std::string_view, 2>{"grass", "meshes"});
    const GrassCookOptions summer{.season = "sum"}, winter{.season = "win"};
    CHECK(SameGrassCells({}, "Tamriel", vfs, summer, "sum"));
    CHECK(SameGrassCells({}, "Tamriel", vfs, winter, "sum"));
    writeTestCell(dir / "Tamrielx13y0.win.cgid", 6);
    CHECK_FALSE(SameGrassCells(dir, "Tamriel", vfs, winter, "sum"));
    SgrsGrassCache grass, loaded;
    GrassCookStats stats;
    BuildDistantGrassCache({}, "Tamriel", vfs, summer, grass, stats);
    REQUIRE(SaveSgrsFile(base / "grass.sgrs", grass));
    CHECK(WinterGrassNotice(stats).contains("2 cells"));
    CHECK(WinterGrassNotice({.seasons = {{"win", 2}}}).empty());
    CHECK(WinterGrassNotice({}).empty());
    REQUIRE(LinkBaseGrass(base, season, loaded, false));
    CHECK(loaded.instances.empty());
    CHECK(loaded.cells.size() == grass.cells.size());
    REQUIRE(fs::equivalent(base / "grass.sgrs", season / "grass.sgrs"));
    REQUIRE(LoadSgrsFile(season / "grass.sgrs", loaded));
    CHECK(loaded.instances.size() == grass.instances.size());
    const auto original = read(base / "grass.sgrs");
    REQUIRE_FALSE(loaded.meshes.empty());
    loaded.meshes[0].flags |= kSgrsMeshComplex | kSgrsMeshUncroppedComplex;
    io::PendingFile replacement(season / "grass.sgrs");
    REQUIRE(SaveSgrsFile(replacement.temporary, loaded));
    replacement.publish();
    CHECK_FALSE(fs::equivalent(base / "grass.sgrs", season / "grass.sgrs"));
    CHECK(read(base / "grass.sgrs") == original);
}

TEST_CASE("A warm tree upgrade retries partition-only skips and replaces partial hard links",
          "[synthetic][cache-upgrade][tree-partitions]")
{
    Scratch scratch;
    const auto data = scratch.path / "data", old = scratch.path / "old", warm = scratch.path / "warm";
    const auto fresh = scratch.path / "fresh", again = scratch.path / "again";
    fs::create_directory(data);
    writePartitionPlant(data / "leaves.nif", false);
    writePartitionPlant(data / "tree.nif", true);
    writeTestGrassNif(data / "rigid.nif", false);
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(data);
    SwldWorldData scene;
    scene.meshes = {{"leaves.nif", world::FormType::Static}, {"tree.nif", world::FormType::Static},
                    {"rigid.nif", world::FormType::Static}};
    CookWorldOptions opts;
    opts.threads = 1;
    opts.package = opts.writeReuseIndex = opts.fastSources = true;
    opts.started = ProfileTimestamp() + 36'000'000'000;
    WorldCookManifest prior, corrected, reference, repeat;
    // Filtering the skinned shapes reproduces the old geometry from exactly the same NIFs.
    REQUIRE(CookWorld(scene, vfs, old, opts, prior).skippedNonRenderable == 1);
    REQUIRE(prior.meshes[0].status == CookStatus::SkippedNonRenderable);
    auto &partial = prior.meshes[1];
    REQUIRE(partial.totalTris == 1);
    const auto rest = std::format("meshes/{:016x}-rest.snan", partial.sourceHash);
    fs::rename(old / partial.snanRelPath, old / rest);
    partial.snanRelPath = rest;
    const auto before = read(old / rest);
    const uint32_t fields[]{9, 1, 64, 128, 16, 0x3f000000, 0x3f000000, 0x3f800000, 0};
    prior.meshes[0].recipe = partial.recipe = ComputeFnv1a64(fields, sizeof(fields));
    test::WriteTestWorldManifest(old / "world.sman", prior);
    const auto manifest = read(old / "world.sman");
    const uint64_t digest = XXH64(manifest.data(), manifest.size(), 0);
    // The source and payload digests are still valid. Bind the index to this recipe-9 SMAN.
    std::fstream(old / "geometry.sidx", std::ios::binary | std::ios::in | std::ios::out)
        .seekp(8).write(reinterpret_cast<const char *>(&digest), sizeof(digest));
    scene.meshes[0].type = scene.meshes[1].type = world::FormType::Tree;
    REQUIRE(CookWorld(scene, vfs, fresh, opts, reference).cooked == 3);
    opts.reuseDirectory = old;
    opts.linkReuse = true;
    const auto upgraded = CookWorld(scene, vfs, warm, opts, corrected);
    CHECK(upgraded.cooked == 2);
    CHECK(upgraded.cacheHits == 1);
    CHECK(upgraded.skippedNonRenderable == 0);
    REQUIRE(corrected.meshes[0].totalTris == 1);
    REQUIRE(corrected.meshes[1].totalTris == 2);
    CHECK(corrected.meshes[0].recipe != partial.recipe);
    CHECK(corrected.meshes[2].recipe == prior.meshes[2].recipe);
    CHECK(fs::equivalent(old / prior.meshes[2].snanRelPath, warm / prior.meshes[2].snanRelPath));
    CHECK_FALSE(fs::equivalent(old / rest, warm / rest));
    CHECK(read(old / rest) == before);
    CHECK(read(old / "world.sman") == manifest);
    for (const auto &m : reference.meshes)
        CHECK(read(warm / m.snanRelPath) == read(fresh / m.snanRelPath));
    fs::rename(warm / "tamriel.sman", warm / "world.sman");
    opts.reuseDirectory = warm;
    REQUIRE(CookWorld(scene, vfs, again, opts, repeat).cacheHits == 3);
}

TEST_CASE("An old grass index cannot retain a skipped partition-only plant", "[synthetic][cache-upgrade][grass]")
{
    Scratch scratch;
    const auto data = scratch.path / "data", old = scratch.path / "old", warm = scratch.path / "warm";
    const auto fresh = scratch.path / "fresh", again = scratch.path / "again";
    for (const auto &dir : {data / "meshes/grass", data / "grass", old, warm, fresh, again})
        fs::create_directories(dir);
    writeTestGrassNif(data / "meshes/grass/test.nif", false);
    writeTestCell(data / "grass/Tamrielx12y0.cgid", 6);
    writeTestCell(data / "grass/Tamrielx13y0.cgid", 6, "grass/Leaves.nif");
    const auto mount = [&] {
        world::VirtualFileSystem vfs;
        vfs.MountIndexedLooseRoots(std::array{data}, std::array<std::string_view, 2>{"grass", "meshes"});
        return vfs;
    };
    GrassCookOptions opts;
    opts.threads = 1;
    SgrsGrassCache prior, corrected, reference, repeat;
    GrassCookStats stats;
    // Build the earlier payload without the plant, then bind it to the same
    // files as the new cook, including the previously skipped model.
    BuildDistantGrassCache({}, "Tamriel", mount(), opts, prior, stats);
    REQUIRE(stats.skippedMeshes.size() == 1);
    REQUIRE(SaveSgrsFile(old / "grass.sgrs", prior));
    writePartitionPlant(data / "meshes/grass/leaves.nif", false);
    const auto vfs = mount();
    REQUIRE(vfs.Exists("meshes\\grass\\leaves.nif"));
    const auto started = ProfileTimestamp() + 36'000'000'000;
    SaveGrassIndex(old, "Tamriel", vfs, opts, prior, stats, started);
    // Recreate recipe 2 with a valid checksum, so this cannot pass on corruption alone.
    const auto index = read(old / "grass.sidx");
    REQUIRE(index.size() >= 24);
    uint64_t size{};
    std::memcpy(&size, index.data() + 16, sizeof(size));
    REQUIRE(size <= index.size() - 24);
    const auto key = std::format("2|tamriel|{}|{}|0|", opts.thinningStride, std::bit_cast<uint32_t>(opts.scaleBoost));
    const uint64_t n = key.size();
    std::string body(reinterpret_cast<const char *>(&n), sizeof(n));
    body += key;
    body.append(reinterpret_cast<const char *>(index.data() + 24 + size), index.size() - 24 - size);
    io::Writer writer(old / "grass.sidx");
    writer.bytes(index.data(), 8);
    writer.number(uint64_t(XXH64(body.data(), body.size(), 0)));
    writer.bytes(body.data(), body.size());
    writer.finish();
    const auto before = read(old / "grass.sgrs");
    REQUIRE_FALSE(ReuseGrassCache(old, warm, "Tamriel", vfs, opts, true, corrected, stats));
    CHECK_FALSE(fs::exists(warm / "grass.sgrs"));
    BuildDistantGrassCache({}, "Tamriel", vfs, opts, corrected, stats);
    CHECK(stats.skippedMeshes.empty());
    REQUIRE(corrected.meshes.size() == 2);
    CHECK(corrected.instances.size() > prior.instances.size());
    REQUIRE(SaveSgrsFile(warm / "grass.sgrs", corrected));
    SaveGrassIndex(warm, "Tamriel", vfs, opts, corrected, stats, started);
    BuildDistantGrassCache({}, "Tamriel", vfs, opts, reference, stats);
    REQUIRE(SaveSgrsFile(fresh / "grass.sgrs", reference));
    CHECK(read(old / "grass.sgrs") == before);
    CHECK(read(warm / "grass.sgrs") == read(fresh / "grass.sgrs"));
    CHECK(ReuseGrassCache(warm, again, "Tamriel", vfs, opts, true, repeat, stats, true));
    CHECK(fs::equivalent(warm / "grass.sgrs", again / "grass.sgrs"));
    CHECK(repeat.instances.size() == corrected.instances.size());
}

TEST_CASE("Distant grass is taken from an earlier build until one of its inputs changes", "[synthetic][grass]")
{
    Scratch scratch;
    const auto high = scratch.path / "high", low = scratch.path / "low";
    for (const auto &root : {high, low})
    {
        fs::create_directories(root / "grass");
        fs::create_directories(root / "meshes/grass");
    }
    writeTestGrassNif(low / "meshes/grass/test.nif", false);
    writeTestCell(low / "grass/Tamrielx12y0.cgid", 30);
    writeTestCell(low / "grass/Tamrielx13y0.cgid", 6);
    const auto mount = [&] {
        world::VirtualFileSystem vfs;
        vfs.MountIndexedLooseRoots(std::array{high, low}, std::array<std::string_view, 2>{"grass", "meshes"});
        return vfs;
    };
    const auto old = scratch.path / "old";
    fs::create_directories(old);
    SgrsGrassCache built;
    GrassCookStats stats;
    BuildDistantGrassCache({}, "Tamriel", mount(), {}, built, stats);
    REQUIRE(SaveSgrsFile(old / "grass.sgrs", built));
    // Files written during the bake are not trusted by the next one.
    SaveGrassIndex(old, "Tamriel", mount(), {}, built, stats, ProfileTimestamp());
    CHECK_FALSE(fs::exists(old / "grass.sidx"));
    SaveGrassIndex(old, "Tamriel", mount(), {}, built, stats, ProfileTimestamp() + 36'000'000'000);
    REQUIRE(fs::exists(old / "grass.sidx"));

    int run = 0;
    const auto reuse = [&](const GrassCookOptions &options = {}, const char *world = "Tamriel",
                           bool link = false, bool withInstances = false) {
        const auto folder = scratch.path / ("new" + std::to_string(run++));
        fs::create_directories(folder);
        SgrsGrassCache cache;
        GrassCookStats found;
        const bool ok = ReuseGrassCache(old, folder, world, mount(), options, link, cache, found, withInstances);
        CHECK(fs::exists(folder / "grass.sgrs") == ok);
        CHECK(fs::exists(folder / "grass.sidx") == ok);
        if (!ok) return false;
        CHECK(read(folder / "grass.sgrs") == read(old / "grass.sgrs"));
        CHECK(fs::equivalent(folder / "grass.sgrs", old / "grass.sgrs") == link);
        CHECK(cache.cells.size() == built.cells.size());
        CHECK(cache.meshes.size() == built.meshes.size());
        CHECK(cache.instances.size() == (withInstances ? built.instances.size() : 0));
        CHECK(found.diffusePaths == stats.diffusePaths);
        CHECK(found.sources == stats.sources);
        CHECK(found.seasons == stats.seasons);
        CHECK(found.rawInstances == stats.rawInstances);
        CHECK(found.retainedTufts == stats.retainedTufts);
        return true;
    };
    CHECK(reuse());
    CHECK(reuse({}, "Tamriel", true));
    CHECK(reuse({}, "Tamriel", true, true));
    CHECK(reuse({.threads = 1}));
    CHECK_FALSE(reuse({.thinningStride = 1}));
    CHECK_FALSE(reuse({}, "Other"));
    // Files that this world does not use.
    writeTestCell(high / "grass/Otherx0y0.cgid", 3);
    writeTestGrassNif(high / "meshes/grass/other.nif", false);
    CHECK(reuse());
    const auto undone = [&](const fs::path &file, auto change) {
        change();
        CHECK_FALSE(reuse());
        fs::remove(file);
        CHECK(reuse());
    };
    // A mod that wins over a cell or a plant, and one with another cell.
    undone(high / "grass/Tamrielx13y0.cgid", [&] { writeTestCell(high / "grass/Tamrielx13y0.cgid", 6); });
    undone(high / "grass/Tamrielx14y0.cgid", [&] { writeTestCell(high / "grass/Tamrielx14y0.cgid", 6); });
    undone(high / "meshes/grass/test.nif", [&] { writeTestGrassNif(high / "meshes/grass/test.nif", false); });
    const auto damaged = [&](const char *name) {
        const auto good = read(old / name);
        auto bad = good;
        bad[bad.size() / 2] ^= 1;
        const auto write = [&](const auto &bytes) {
            std::ofstream(old / name, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
        };
        write(bad);
        CHECK_FALSE(reuse());
        write(good);
        CHECK(reuse());
    };
    fs::remove(scratch.path / "new1/grass.sgrs"); // The linked one shares its bytes.
    fs::remove(scratch.path / "new1/grass.sidx");
    damaged("grass.sgrs");
    damaged("grass.sidx");
    writeTestCell(low / "grass/Tamrielx13y0.cgid", 6);
    CHECK_FALSE(reuse());
}

TEST_CASE("Cook twenty LoreRim grass cells near Whiterun", "[corpus][grass]")
{
    fs::path root = "D:/Lorerim", dir = root / "mods/LoreRim - Grass Cache/grass";
    wchar_t name[MAX_PATH]{};
    const auto length = GetEnvironmentVariableW(L"SNAN_TEST_GRASS_PROFILE", name, MAX_PATH);
    REQUIRE(length < MAX_PATH);
    const fs::path profile = length ? name : L"UltraDogfood";
    REQUIRE_FALSE(profile.has_parent_path());
    if (!length && (!fs::is_directory(dir) || !fs::exists(root / "profiles" / profile / "modlist.txt")))
        SKIP("LoreRim unavailable");
    Scratch scratch;
    size_t copied = 0;
    for (const auto &file : fs::directory_iterator(dir))
    {
        std::string worldspace;
        int32_t x, y;
        if (world::ParseCgidFilename(file.path(), worldspace, x, y) && worldspace == "Tamriel" &&
            x >= 0 && x <= 8 && y >= -6 && y <= 2)
        {
            fs::copy_file(file, scratch.path / file.path().filename());
            if (++copied == 20) break;
        }
    }
    REQUIRE(copied == 20);
    world::VirtualFileSystem vfs;
    world::MountMo2Profile(vfs, {root, profile});
    GrassCookStats stats;
    SgrsGrassCache cache;
    BuildDistantGrassCache(scratch.path, "Tamriel", vfs, {}, cache, stats);
    CHECK(cache.cells.size() == 20);
    REQUIRE(stats.cookedNifs > 0);
    CHECK(stats.cookedNifs == stats.referencedNifs);
    CHECK(stats.retainedTufts >= stats.rawInstances / 3);
    CHECK(stats.retainedTufts <= stats.rawInstances / 3 + cache.cells.size());
    REQUIRE_FALSE(stats.diffusePaths.empty());
    for (const auto &m : cache.meshes)
        REQUIRE(std::ranges::all_of(std::span(cache.indices).subspan(m.indexOffset, m.indexCount),
                                   [&](uint32_t i) { return i < m.vertexCount; }));
}

TEST_CASE("A season reuses its private slices independently of last year's base", "[synthetic][atlas][season-reuse]")
{
    Scratch scratch;
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(scratch.path);
    writeDds(scratch.path / "pine.dds", true);
    writeDds(scratch.path / "snow.dds", false);
    writeDds(scratch.path / "rock.dds", false);
    const AtlasOptions options{16, 8, AtlasKind::Diffuse, AtlasFormat::BC3};
    // Let the private source pass the cooker's 250 ms stability guard.
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    world::SourceIdentity snow;
    const bool identifiable = vfs.Identify("snow.dds", snow);
    const auto first = scratch.path / "first", next = scratch.path / "next";
    const auto base = [&](const fs::path &dir, std::vector<std::string> paths) {
        fs::create_directories(dir);
        AtlasReuse reuse;
        reuse.output = dir / "diffuse.satl";
        reuse.outputIndex = dir / "diffuse.sidx";
        BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
    };
    const std::vector<std::string> paths{"snow.dds", "pine.dds"};
    const auto winter = [&](const fs::path &dir, const std::string &name, const fs::path &old, size_t hits) {
        fs::create_directories(dir / name);
        AtlasReuse reuse;
        reuse.fastSources = true;
        reuse.season = true;
        reuse.previousAtlas = dir / "diffuse.satl";
        reuse.previousIndex = dir / "diffuse.sidx";
        reuse.previousSeason = old;
        reuse.output = dir / name / "diffuse.satl";
        reuse.outputIndex = dir / name / "diffuse.sidx";
        BakeDistantTextureAtlas(vfs, paths, options, nullptr, &reuse);
        CHECK(reuse.hits == hits);
        if (hits == 2 && identifiable) CHECK(reuse.identityHits >= 1);
        CHECK(reuse.written == 1);
        const auto saved = SnanTextureAtlas::Load(reuse.output);
        const auto fresh = BakeDistantTextureAtlas(vfs, paths, options);
        CHECK(saved.paths == fresh.paths);
        CHECK(saved.pixels == fresh.pixels);
    };
    base(first, {"pine.dds"});
    winter(first, "win", {}, 1);
    // Even after the old base is gone the snow can come from last winter.
    // The pine must use the new base at its new offset.
    fs::remove(first / "diffuse.satl");
    writeDds(scratch.path / "pine.dds", false, 4, std::vector<uint32_t>(16, 0xffff0000u));
    base(next, {"rock.dds", "pine.dds"});
    const auto old = first / "win";
    winter(next, "win", old, 2);
    SECTION("A changed source invalidates its slice")
    {
        writeDds(scratch.path / "snow.dds", true);
        winter(next, "updated", old, 1);
    }
    SECTION("Corrupt slice data cannot become a fast hit")
    {
        const auto path = old / "diffuse.satl";
        auto bytes = read(path);
        bytes.back() ^= 1;
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        winter(next, "repaired", old, 1);
    }
    SECTION("Truncated indices are optional")
    {
        fs::resize_file(old / "diffuse.sidx", 12);
        winter(next, "upgraded", old, 1);
    }
}

TEST_CASE("A season's texture file stores only its own slices and refuses a changed base", "[synthetic]")
{
    Scratch scratch;
    const auto world = scratch.path / "world", season = world / "win";
    fs::create_directories(season);
    SnanTextureAtlas summer;
    summer.sliceSize = 32;
    size_t stride = 0;
    for (uint32_t w = 32; w; w /= 2) stride += size_t(w) * w * 4;
    const auto add = [&](SnanTextureAtlas &a, const char *path, uint8_t value) {
        a.paths.push_back(path);
        a.pixels.insert(a.pixels.end(), stride, value);
    };
    add(summer, "", 1);
    add(summer, "textures\\pine.dds", 2);
    add(summer, "textures\\rock.dds", 3);
    add(summer, "textures\\wall.dds", 4);
    summer.Save(world / "diffuse.satl");
    SnanTextureAtlas winter;
    winter.sliceSize = 32;
    add(winter, "", 1);
    add(winter, "textures\\snowpine.dds", 9); // new
    add(winter, "textures\\wall.dds", 4);     // same, at another place
    add(winter, "textures\\rock.dds", 7);     // same name, other texels
    CHECK(winter.SaveShared(season / "diffuse.satl") == 2);
    CHECK(fs::file_size(season / "diffuse.satl") < 3 * stride);
    const auto back = SnanTextureAtlas::Load(season / "diffuse.satl");
    CHECK(back.paths == winter.paths);
    CHECK(back.pixels == winter.pixels);
    // A slice this season does not use may change. One it does use may not.
    summer.pixels[stride] ^= 1;
    summer.Save(world / "diffuse.satl");
    CHECK(SnanTextureAtlas::Load(season / "diffuse.satl").pixels == winter.pixels);
    summer.pixels[3 * stride] ^= 1;
    summer.Save(world / "diffuse.satl");
    CHECK_THROWS(SnanTextureAtlas::Load(season / "diffuse.satl"));
    fs::remove(world / "diffuse.satl");
    CHECK_THROWS(SnanTextureAtlas::Load(season / "diffuse.satl"));
}
