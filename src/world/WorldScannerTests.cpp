#include "AnimationCatalog.h"
#include "BaseSwaps.h"
#include "CgidGrassLoader.h"
#include "EmittanceCatalog.h"
#include "EnableParents.h"
#include "FxCatalog.h"
#include "LandSurface.h"
#include "SeasonalGrass.h"
#include "VirtualTerrain.h"
#include "Mo2Profile.h"
#include "ParentTestCases.h"
#include "StockObjectLod.h"
#include "WorldCacheFormat.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <cstring>
#include <format>
#include <fstream>
#include <future>
#include <tuple>
#include <map>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <miniz.h>
#include <lz4frame.h>
#include <xxhash.h>

namespace fs = std::filesystem;
using namespace snan::world;

namespace {
struct TempDir {
    fs::path path;
    TempDir() {
        do {
            path = fs::current_path() / ("world-test-" + std::to_string(std::random_device{}()));
        } while (!fs::create_directory(path));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};
}

TEST_CASE("Vanilla Tamriel scan, archive extraction and SWLD round trip", "[corpus]") {
    const fs::path data = R"(D:\Lorerim\Stock Game\Data)";
    std::vector<fs::path> plugins;
    for (const char* name : {"Skyrim.esm","Update.esm","Dawnguard.esm","HearthFires.esm","Dragonborn.esm"}) {
        if (!fs::exists(data / name)) SKIP("Missing " << (data / name));
        plugins.push_back(data / name);
    }
    VirtualFileSystem vfs;
    for (const char* name : {"Skyrim - Meshes0.bsa", "Skyrim - Meshes1.bsa"}) {
        if (!fs::exists(data / name)) SKIP("Missing " << (data / name));
        vfs.MountArchive(data / name);
    }
    auto scan = ScanWorldspace(plugins, 0x3c);
    CHECK(std::ranges::none_of(scan.meshes, [](const auto& m) { return IsAmbientFlightMesh(m.path); }));
    const auto& s = scan.stats;
    size_t hits = 0;
    std::vector<uint8_t> bytes;
    for (const auto& mesh : scan.meshes) {
        if (vfs.ReadFile(mesh.path, bytes) && bytes.size() >= 20 &&
            std::string_view(reinterpret_cast<const char*>(bytes.data()), 20) == "Gamebryo File Format") ++hits;
    }
    std::cout << "Tamriel: " << s.plugins << " plugins, " << s.parseMs << " ms, " << s.refsSeen
              << " REFR records, " << s.deleted << " deleted, " << s.disabled << " disabled, "
              << s.active << " instances, " << s.uniqueNifs << " NIFs, " << s.trees << " trees, "
              << s.statics << " statics, " << hits << " valid archive extractions\n";
    CHECK(s.parseMs < 3000.);
    CHECK(s.active > 100000);
    CHECK(s.uniqueNifs > 1000);
    CHECK(hits * 100 > s.uniqueNifs * 95);
    TempDir tmp;
    SaveSwldFile(tmp.path / "tamriel.swld", scan);
    auto cache = LoadSwldFile(tmp.path / "tamriel.swld");
    REQUIRE((cache.instances == scan.instances));
    REQUIRE_FALSE(scan.snow.empty());
    CHECK(cache.snow == scan.snow);
    REQUIRE((cache.meshes == scan.meshes));
    REQUIRE(cache.loadOrderHash == scan.loadOrderHash);
}

namespace {
using Blob = std::vector<uint8_t>;
template<class T> Blob pod(T value) {
    Blob bytes(sizeof(value));
    std::memcpy(bytes.data(), &value, bytes.size());
    return bytes;
}
Blob join(std::initializer_list<Blob> parts) {
    Blob bytes;
    for (const auto& part : parts) bytes.insert(bytes.end(), part.begin(), part.end());
    return bytes;
}
Blob textBytes(std::string_view s) { return {s.begin(), s.end()}; }
Blob zstr(std::string_view s) { return join({textBytes(s), {0}}); }
Blob deflate(const Blob& raw) {
    auto size = mz_compressBound(static_cast<mz_ulong>(raw.size()));
    Blob bytes(size);
    REQUIRE(mz_compress(bytes.data(), &size, raw.data(), static_cast<mz_ulong>(raw.size())) == MZ_OK);
    bytes.resize(size);
    return bytes;
}
Blob sub(std::string_view type, const Blob& body) {
    return join({textBytes(type), pod(uint16_t(body.size())), body});
}
Blob record(std::string_view type, uint32_t id, uint32_t flags, Blob data) {
    if (flags & 0x40000) data = join({pod(uint32_t(data.size())), deflate(data)});
    return join({textBytes(type), pod(uint32_t(data.size())), pod(flags), pod(id), Blob(4),
                 pod(uint16_t(44)), Blob(2), data});
}
Blob group(const Blob& label, uint32_t type, const Blob& members) {
    return join({textBytes("GRUP"), pod(uint32_t(24 + members.size())), label, pod(type), Blob(8), members});
}
Blob top(std::string_view type, const Blob& contents) { return group(textBytes(type), 0, contents); }
Blob tes4(uint32_t flags, const std::vector<std::string>& masters) {
    auto body = sub("HEDR", join({pod(1.7f), pod(10u), pod(0xa00u)}));
    for (const auto& m : masters) body = join({body, sub("MAST", zstr(m)), sub("DATA", Blob(8))});
    return record("TES4", 0, flags, body);
}
Blob ref(uint32_t id, uint32_t flags, uint32_t base, float x, float y, const Blob& extra = {}) {
    return record("REFR", id, flags, join({sub("NAME", pod(base)),
        sub("DATA", join({pod(x), pod(y), pod(1.f), pod(.5f), pod(.25f), pod(.75f)})), extra}));
}
Blob children(uint32_t cell, uint32_t kind, const Blob& refs) {
    return group(pod(cell), 6, group(pod(cell), kind, refs));
}
Blob wrld(const Blob& persistent, const Blob& grid) {
    return top("WRLD", join({record("WRLD", 0x3c, 0, {}),
        group(pod(0x3cu), 1, join({persistent, group(pod(0u), 4, group(pod(0u), 5, grid))}))}));
}
void save(const fs::path& path, const Blob& b) {
    std::ofstream out(path, std::ios::binary);
    REQUIRE(out.write(reinterpret_cast<const char*>(b.data()), b.size()).good());
}
}

TEST_CASE("Discover and scan the HearthFires world overrides in isolation", "[corpus][hearthfires]") {
    wchar_t path[32768]{};
    size_t length{};
    REQUIRE(_wgetenv_s(&length, path, std::size(path), L"SNAN_TEST_HEARTHFIRES") == 0);
    const fs::path master = length ? path : LR"(D:\Lorerim\Stock Game\Data\HearthFires.esm)";
    if (!length && !fs::exists(master)) SKIP("Missing " << master);
    INFO(master);
    // Only register the possible dependencies. Every world and placement
    // observed below must come from the real, read-only DLC.
    TempDir tmp;
    std::vector<fs::path> files;
    for (const auto* name : {"Skyrim.esm", "Update.esm", "Dawnguard.esm"}) {
        files.push_back(tmp.path / name);
        save(files.back(), tes4(1, {}));
    }
    files.push_back(master);
    const auto worlds = EnumerateWorldspaces(files);
    REQUIRE(worlds.size() == 6);
    CHECK(worlds.front().formId == 0x3c);
    CHECK(worlds.front().cellCount > 0);
    CHECK(worlds.front().refCount > 0);
    CHECK(FindWorldspaceId(files, "Tamriel") == 0x3c);
    const auto scan = ScanWorldspace(files, 0x3c);
    CHECK(scan.worldspaceEditorId == "Tamriel");
    CHECK(scan.stats.refsSeen > 0);

    // A short copy still has a complete WRLD. Even an unused final group
    // must fit in the file, or the load order could be silently incomplete.
    Blob shortened(fs::file_size(master) - 1);
    std::ifstream source(master, std::ios::binary);
    REQUIRE(source.read(reinterpret_cast<char*>(shortened.data()), shortened.size()).good());
    files.back() = tmp.path / "HearthFires.esm";
    save(files.back(), shortened);
    const auto error = Catch::Matchers::ContainsSubstring("HearthFires.esm: Record exceeds group (GRUP SNDR");
    CHECK_THROWS_WITH(EnumerateWorldspaces(files), error);
    CHECK_THROWS_WITH(FindWorldspaceId(files, "Tamriel"), error);
    CHECK_THROWS_WITH(ScanWorldspace(files, 0x3c), error);
}

TEST_CASE("Discovery and cooking diagnose the same stored record boundaries", "[synthetic][plugin-read]") {
    using Catch::Matchers::ContainsSubstring;
    TempDir tmp;
    const auto path = tmp.path / "HearthFires.esm";
    const auto header = tes4(1, {});
    const auto world = record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel")));
    const auto reject = [&](const Blob& body, const std::string& detail) {
        save(path, join({header, body}));
        const auto error = ContainsSubstring("HearthFires.esm: " + detail);
        CHECK_THROWS_WITH(EnumerateWorldspaces({path}), error);
        CHECK_THROWS_WITH(FindWorldspaceId({path}, "Tamriel"), error);
        CHECK_THROWS_WITH(ScanWorldspace({path}, 0x3c), error);
    };
    // One missing byte inside a complete GRUP. A sibling follows, so a
    // file-only bounds check would consume the first byte of its header.
    auto truncated = world;
    truncated.pop_back();
    const auto parent = top("WRLD", truncated);
    reject(join({parent, top("DIAL", {})}), std::format(
        "Record exceeds group (WRLD 0000003C at 0x{:X}, payload=14 bytes, available=13, parent end=0x{:X}",
        header.size() + 24, header.size() + parent.size()));

    auto bad = top("QUST", {});
    bad[4] = 25;
    reject(bad, "Record exceeds group (GRUP QUST");
    bad[4] = 0;
    reject(bad, "Invalid group length 0");
    reject(Blob(23), "Truncated record header");
    reject(top("WRLD", join({textBytes("WRLD"), pod(UINT32_MAX), Blob(16)})),
           "Record exceeds group (WRLD 00000000");
    reject(top("WRLD", join({textBytes("GRUP"), pod(UINT32_MAX), pod(0x3cu), pod(1u), Blob(8)})),
           "Record exceeds group (GRUP type 1 label 0000003C");
    Blob deep;
    for (int i = 0; i < 33; ++i) deep = top("WRLD", deep);
    reject(deep, "Excessive group nesting");

    // Irrelevant group contents are opaque. A valid extended subrecord in
    // a compressed WRLD must not change where the following group begins.
    const auto extended = join({sub("XXXX", pod(65536u)), sub("MHDT", Blob(65536)), sub("EDID", zstr("Tamriel"))});
    save(path, join({header, top("DIAL", truncated), top("QUST", {}),
                     top("WRLD", record("WRLD", 0x3c, 0x40000, extended)), top("PACK", {})}));
    const auto worlds = EnumerateWorldspaces({path});
    REQUIRE(worlds.size() == 1);
    CHECK(worlds.front().editorId == "Tamriel");
    CHECK(FindWorldspaceId({path}, "Tamriel") == 0x3c);
    CHECK(ScanWorldspace({path}, 0x3c).worldspaceEditorId == "Tamriel");
    reject(top("WRLD", record("WRLD", 0x3c, 0, join({sub("XXXX", pod(UINT32_MAX)), sub("MHDT", {})}))),
           "Truncated subrecord");
}

TEST_CASE("A broken child cannot consume the next world's compressed record", "[synthetic][plugin-read]") {
    TempDir tmp;
    const auto path = tmp.path / "Skyrim.esm";
    auto cell = record("CELL", 0x801, 0x40000, sub("XCLC", Blob(12)));
    cell.pop_back();
    save(path, join({tes4(1, {}), top("WRLD", join({
        record("WRLD", 0x800, 0x40000, sub("EDID", zstr("Broken"))),
        group(pod(0x800u), 1, cell),
        record("WRLD", 0x3c, 0x40000, sub("EDID", zstr("Tamriel")))
    }))}));
    const auto error = Catch::Matchers::ContainsSubstring("Record exceeds group (CELL 00000801");
    CHECK_THROWS_WITH(EnumerateWorldspaces({path}), error);
    CHECK_THROWS_WITH(ScanWorldspace({path}, 0x3c), error);
    std::vector<std::string> warnings;
    const auto worlds = EnumerateWorldspaces({path}, {}, &warnings);
    REQUIRE(warnings.size() == 1);
    CHECK_THAT(warnings.front(), error);
    REQUIRE(worlds.size() == 1);
    CHECK(worlds.front().editorId == "Tamriel");
    WorldScanOptions options;
    options.lenient = true;
    CHECK_THROWS_WITH(WorldScan({path}, 0x800, {}, options), error);
    WorldScan scan({path}, 0x3c, {}, options);
    CHECK(scan.Finish(options, nullptr, true).worldspaceEditorId == "Tamriel");
}

TEST_CASE("Large plugins keep the complete load-order hash and the same filtered records", "[synthetic][plugin-read]") {
    TempDir tmp;
    const auto path = tmp.path / "Skyrim.esm";
    const auto body = join({top("TREE", record("TREE", 0x830, 0x40000, sub("MODL", zstr("pine.nif")))),
        wrld({}, join({record("CELL", 0x820, 0, sub("XCLC", Blob(12))),
                       children(0x820, 9, ref(0x840, 0, 0x830, 1, 2))}))});
    save(path, join({tes4(1, {}), body}));
    const auto small = ScanWorldspace({path}, 0x3c);
    REQUIRE(small.instances.size() == 1);
    Blob filler;
    for (uint32_t i = 0; i < 20; ++i)
        filler.append_range(record("BOOK", 0x900 + i, 0, sub("DESC", Blob(60000, 32))));
    const auto large = [&] {
        save(path, join({tes4(1, {}), top("BOOK", filler), body}));
        return ScanWorldspace({path}, 0x3c);
    };
    const auto first = large();
    CHECK(first.instances == small.instances);
    CHECK(first.meshes == small.meshes);
    CHECK(first.loadOrderHash != small.loadOrderHash);
    CHECK(large().loadOrderHash == first.loadOrderHash);
    filler.back() = 33;
    CHECK(large().loadOrderHash != first.loadOrderHash);
    fs::resize_file(path, fs::file_size(path) - 1);
    CHECK_THROWS(ScanWorldspace({path}, 0x3c));
}

TEST_CASE("Winning placements can leave and reenter the selected world across a block boundary",
          "[synthetic][winning-placements]") {
    TempDir tmp;
    const auto master = tmp.path / "Skyrim.esm";
    const auto first = tmp.path / "Away.esp";
    const auto last = tmp.path / "Back.esp";
    const auto grid = [](uint32_t cell, const Blob& contents) {
        return join({record("CELL", cell, 0, sub("XCLC", join({pod(0), pod(0), pod(0u)}))),
                     children(cell, 9, contents)});
    };
    const auto other = [&](const Blob& contents) {
        return top("WRLD", join({record("WRLD", 0x3d, 0, {}),
            group(pod(0x3du), 1, group(pod(0u), 4, group(pod(0u), 5, grid(0x811, contents))))}));
    };
    Blob members;
    for (uint32_t i = 0; i < 4097; ++i) {
        const auto r = ref(0x1000 + i, 0, 0x830, 1, 2);
        members.insert(members.end(), r.begin(), r.end());
    }
    // Same low bits in distant pages must not alias. Sparse deletions
    // straddling a page boundary must leave the adjacent form untouched.
    const auto sparse = join({ref(0x80103f, 0, 0x830, 50, 50), ref(0x801040, 0, 0x830, 60, 60)});
    save(master, join({tes4(1, {}), top("STAT", record("STAT", 0x830, 0, sub("MODL", zstr("rock.nif")))),
                       wrld({}, grid(0x810, join({members, sparse})))}));
    // Removing an early entry moves the last winner into that slot. The
    // subsequent override must update the moved reference and no other.
    save(first, join({tes4(0, {"Skyrim.esm"}), other(join({ref(0x801040, 0, 0x830, 1, 1),
                                                ref(0x80103f, 0, 0x830, 2, 2), ref(0x1001, 0, 0x830, 10, 10)})),
                      wrld({}, grid(0x810, ref(0x2000, 0, 0x830, 20, 20)))}));
    save(last, join({tes4(0, {"Skyrim.esm"}), other(ref(0x1001, 0, 0x830, 30, 30)),
                     wrld({}, grid(0x810, ref(0x1001, 0, 0x830, 40, 40)))}));
    const auto away = ScanWorldspace({master, first}, 0x3c);
    REQUIRE(away.instances.size() == 4096);
    CHECK(away.instances[1].formId == 0x1002);
    CHECK(away.instances[62].formId == 0x103f);
    CHECK(away.instances[63].formId == 0x1040);
    CHECK(away.instances.back().formId == 0x2000);
    CHECK(away.instances.back().pos[0] == 20.f);
    WorldScan scan({master, first, last}, 0x3c, {}, {});
    const auto back = scan.Finish({});
    REQUIRE(back.instances.size() == 4097);
    CHECK(back.instances[1].formId == 0x1001);
    CHECK(back.instances[1].pos[0] == 40.f);
    CHECK(back.instances.back().pos[0] == 20.f);
    CHECK(scan.Finish({}, nullptr, true).instances == back.instances);
}

TEST_CASE("Enable parents resolve across worlds, overridden IDs and light slot remaps", "[synthetic][parents]") {
    TempDir tmp;
    const auto base = tmp.path / "Base.esm", light = tmp.path / "Light.esp", patch = tmp.path / "Patch.esp";
    const auto filler = tmp.path / "Filler.esl", ignored = tmp.path / "Ignored.esp";
    auto link = [](uint32_t parent, uint8_t flags = 0) {
        return sub("XESP", join({pod(parent), {flags, 0, 0, 0}}));
    };
    auto otherWorld = [](const Blob& placements) {
        return top("WRLD", join({record("WRLD", 0x1a26f, 0, {}),
            group(pod(0x1a26fu), 1, join({record("CELL", 0x81c, 0x400, {}), children(0x81c, 8, placements)}))}));
    };
    auto interior = [](const Blob& placements) {
        return top("CELL", join({record("CELL", 0x81b, 0, {}), children(0x81b, 8, placements)}));
    };
    auto child = [&](uint32_t id, uint32_t parent, uint8_t flags = 0) {
        return ref(id, 0, 0x830, 1, 2, link(parent, flags));
    };
    // The selected world has neither the markers' base mesh nor their parent cells.
    save(base, join({tes4(1, {}), top("STAT", record("STAT", 0x3b, 0x800000, {})),
        top("TREE", record("TREE", 0x830, 0, sub("MODL", zstr("elm.nif")))),
        wrld({}, join({record("CELL", 0x820, 0, sub("XCLC", join({pod(0), pod(0), Blob(4)}))),
            children(0x820, 9, join({child(0x900, 0x1111, 1), child(0x901, 0x1110),
                child(0x902, 0x1110, 1), child(0x903, 0x1112), child(0x904, 0x1113, 2),
                child(0x905, 0x1114), child(0x906, 0x1115), child(0x907, 0x1116),
                child(0x908, 0x1117), child(0x909, 0x1118), child(0x90a, 0xffff),
                ref(0x90b, 0x800, 0x830, 1, 2, link(0x1119)),
                ref(0x90c, 0x20, 0x830, 1, 2, link(0x111a))}))})),
        otherWorld(join({ref(0x1110, 0x400, 0x3b, 1, 2), ref(0x1112, 0x400, 0x3b, 1, 2, link(0x1110)),
            ref(0x1113, 0x400, 0x3b, 1, 2), ref(0x1114, 0x400, 0x3b, 1, 2),
            ref(0x1115, 0x400, 0x3b, 1, 2), ref(0x1116, 0x400, 0x3b, 1, 2),
            ref(0x1117, 0x400, 0x3b, 1, 2), ref(0x1118, 0x400, 0x3b, 1, 2),
            ref(0x1119, 0x400, 0x3b, 1, 2), ref(0x111a, 0x400, 0x3b, 1, 2)})),
        interior(ref(0x1111, 0xc00, 0x3b, 1, 2))}));
    save(filler, tes4(0, {}));
    save(light, join({tes4(0x200, {"Base.esm"}), otherWorld(ref(0x01000006, 0x400, 0x3b, 1, 2))}));
    // Light parent 006 has a compressed initially-disabled override. Other
    // markers are deleted, made temporary, chained or lose a unique NAME
    // in this same overriding file. 1116 must inherit 1111's disabled state.
    save(patch, join({tes4(0, {"Base.esm", "Light.esp"}),
        wrld({}, children(0x820, 9, child(0x02000900, 0x01000006))),
        otherWorld(join({ref(0x01000006, 0x40c00, 0x3b, 1, 2),
            record("REFR", 0x1114, 0x20, {}), ref(0x1115, 0, 0x3b, 1, 2),
            ref(0x1116, 0x400, 0x3b, 1, 2, link(0x1111)), record("REFR", 0x1117, 0x400, {}),
            ref(0x1118, 0x400, 0x3b, 1, 2, sub("NAME", pod(0x3bu)))}))}));
    save(ignored, join({tes4(0, {"Base.esm"}), otherWorld(record("REFR", 0x1110, 0x20, {}))}));

    const std::vector<fs::path> files{base, filler, light, patch, ignored};
    const std::array<std::string, 1> omit{"ignored.esp"};
    ParentCatalog catalog;
    auto scan = ScanWorldspace(files, 0x3c, omit, nullptr, nullptr, &catalog);
    CHECK(scan.instances == ScanWorldspace(files, 0x3c, omit).instances);
    CHECK(scan.stats.disabled == 1);
    CHECK(scan.stats.deleted == 1);
    CHECK(catalog.loadOrderHash == scan.loadOrderHash);
    CHECK(catalog.worldspaceFormId == 0x3c);
    CHECK((catalog.owners == std::map<uint32_t, std::string>{{0, "base.esm"}, {0xfe001000, "light.esp"}}));
    CHECK((catalog.parents == std::vector<EnableParent>{{0x1110, 0x3b, 0}, {0x1111, 0x3b, 1},
                                                        {0x1112, 0x3b, 0}, {0x1113, 0x3b, 0},
                                                        {0x1116, 0x3b, 1}, {0xfe001006, 0x3b, 1}}));
    REQUIRE(!scan.instances.empty());
    CHECK(scan.instances.back().enableParentFormId == 0xfe001006);
    ParentCatalog repeat;
    ScanWorldspace(files, 0x3c, omit, nullptr, nullptr, &repeat);
    CHECK(repeat == catalog);
    ScanWorldspace({base, light, patch}, 0x3c, {}, nullptr, nullptr, &repeat);
    REQUIRE(repeat.parents.size() == 6);
    CHECK(repeat.parents.back().formId == 0xfe000006);
    CHECK(repeat.owners.at(0xfe000000) == "light.esp");
    ScanWorldspace(files, 0x3c, {}, nullptr, nullptr, &repeat);
    // Deleting 1110 also invalidates 1112, which depended on it.
    CHECK((repeat.parents == std::vector<EnableParent>{{0x1111, 0x3b, 1}, {0x1113, 0x3b, 0},
                                                       {0x1116, 0x3b, 1}, {0xfe001006, 0x3b, 1}}));
    const std::array<std::string, 2> omitOwner{"light.esp", "ignored.esp"};
    ScanWorldspace(files, 0x3c, omitOwner, nullptr, nullptr, &repeat);
    CHECK(repeat.parents.size() == 5);
    CHECK(repeat.owners.size() == 1);
    ScanWorldspace(files, 0, {}, nullptr, nullptr, &repeat);
    CHECK(repeat == ParentCatalog{});

    SECTION("A malformed winning link cannot acquire an otherwise valid shared parent") {
        save(ignored, join({tes4(0, {"Base.esm"}), wrld({}, children(0x820, 9,
            join({ref(0x901, 0, 0x830, 1, 2, join({link(0x1111), link(0x1110)})),
                  ref(0x900, 0, 0x830, 1, 2, sub("XESP", join({pod(0x1111u), {1}})))})))}));
        ScanWorldspace(files, 0x3c, {}, nullptr, nullptr, &repeat);
        CHECK((repeat.parents == std::vector<EnableParent>{{0x1113, 0x3b, 0}, {0xfe001006, 0x3b, 1}}));
    }
    SECTION("Oversized light locals and wrong winning reference kinds fail closed") {
        // Ordinary placement resolution masks off the high local bits for ESL.
        // Do not let that legacy fallback bind an unrelated live parent.
        save(ignored, join({tes4(0, {"Base.esm", "Light.esp"}),
            wrld({}, children(0x820, 9, child(0x909, 0x01001006))),
            otherWorld(record("ACHR", 0x1110, 0x400, sub("NAME", pod(0x9000u))))}));
        ScanWorldspace(files, 0x3c, {}, nullptr, nullptr, &repeat);
        CHECK((repeat.parents == std::vector<EnableParent>{{0x1111, 0x3b, 1}, {0x1113, 0x3b, 0}, {0x1116, 0x3b, 1}}));
    }
}

TEST_CASE("A non-persistent marker override identifies the owner, winner and surviving children", "[synthetic][parents]") {
    TempDir tmp;
    const auto master = tmp.path / "Skyrim.esm", patch = tmp.path / "LCO_BloodletThrone.esp";
    const auto light = tmp.path / "Camp.esl";
    const auto child = [](uint32_t id, uint32_t parent, uint8_t flags = 0, uint32_t recordFlags = 0) {
        return ref(id, recordFlags, 0x830, 1, 2, sub("XESP", join({pod(parent), {flags, 0, 0, 0}})));
    };
    save(master, join({tes4(1, {}), top("STAT", record("STAT", 0x830, 0, sub("MODL", zstr("camp.nif")))),
        wrld(join({record("CELL", 0x810, 0x400, {}), children(0x810, 8, ref(0x16ecf, 0x400, 0x3b, 1, 2))}),
             join({record("CELL", 0x820, 0, sub("XCLC", Blob(12))), children(0x820, 9, join({
                 child(0x16ed0, 0x16ecf), child(0x16ece, 0x16ecf), child(0x16ed1, 0x16ecf, 1),
                 child(0x16ecd, 0x16ecf, 0, 0x800), child(0x16ed2, 0x14), child(0x16ed3, 0x14, 4)}))}))}));
    save(light, join({tes4(0x200, {"Skyrim.esm"}), wrld({}, children(0x820, 9,
        join({ref(0x01000800, 0, 0x3b, 1, 2), child(0x01000801, 0x01000800)})))}));
    save(patch, join({tes4(0, {"Skyrim.esm"}), wrld({}, children(0x820, 9, ref(0x16ecf, 0, 0x3b, 1, 2)))}));

    ParentCatalog catalog;
    const auto scan = ScanWorldspace({master, light, patch}, 0x3c, {}, nullptr, nullptr, &catalog);
    CHECK((catalog.parents == std::vector<EnableParent>{{0x14, 0x7, 0}}));
    CHECK(scan.instances.size() == 6);
    const auto& unresolved = scan.stats.unresolvedParents;
    REQUIRE(unresolved.size() == 4);
    CHECK(unresolved[0].reason == "unsupported-flags");
    CHECK(unresolved[0].flags == 4);
    const auto& marker = unresolved[1];
    CHECK(marker.parentFormId == 0x16ecf);
    CHECK(marker.ownerPlugin == "Skyrim.esm");
    CHECK(marker.winningPlugin == "LCO_BloodletThrone.esp");
    CHECK(marker.reason == "non-persistent");
    CHECK(marker.flags == 0);
    CHECK(marker.count == 2);
    CHECK(marker.firstChildFormId == 0x16ece);
    CHECK(unresolved[2].parentFormId == marker.parentFormId);
    CHECK(unresolved[2].flags == 1);
    CHECK(unresolved[2].count == 1);
    CHECK(unresolved[3].parentFormId == 0xfe000800);
    CHECK(unresolved[3].ownerPlugin == "Camp.esl");
    CHECK(unresolved[3].winningPlugin == "Camp.esl");
    CHECK(unresolved[3].reason == "non-persistent");
}

TEST_CASE("Opposing children inherit the winning upstream state through their own persistent controls", "[synthetic][parents]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    auto link = [](uint32_t id, uint8_t flags) {
        return sub("XESP", join({pod(id), {flags, 0xcd, 0x80, 0x01}})); // ignored padding
    };
    Blob controls = ref(0x5eacd, 0x400, 0x34, 1, 2);
    Blob placements;
    std::vector<EnableParent> expected;
    uint32_t child = 0x180000;
    for (const auto& c : test::opposingParents) {
        if (c.upstream != 0x5eacd)
            controls.append_range(ref(c.upstream, 0xc00, 0x3b, 1, 2));
        controls.append_range(ref(c.control, 0x400, 0x3b, 1, 2, link(c.upstream, c.inverse)));
        expected.push_back({c.control, 0x3bu, 1u ^ c.inverse});
        for (uint32_t i = 0; i < c.normalChildren + c.oppositeChildren; ++i)
            placements.append_range(ref(child++, 0, 0x830, 1, 2, link(c.control, uint8_t(i >= c.normalChildren))));
    }
    save(base, join({tes4(1, {}), top("TREE", record("TREE", 0x830, 0, sub("MODL", zstr("pine.nif")))),
        wrld(join({record("CELL", 0x810, 0x400, {}), children(0x810, 8, controls)}),
             join({record("CELL", 0x820, 0, sub("XCLC", Blob(12))), children(0x820, 9, placements)}))}));
    // Shared ancestor changes state after the controls have been read.
    save(patch, join({tes4(0, {"Skyrim.esm"}), wrld(children(0x810, 8, ref(0x5eacd, 0x40c00, 0x34, 1, 2)), {})}));
    ParentCatalog catalog;
    auto scan = ScanWorldspace({base, patch}, 0x3c, {}, nullptr, nullptr, &catalog);
    REQUIRE(scan.instances.size() == 123);
    CHECK(scan.instances == ScanWorldspace({base, patch}).instances);
    REQUIRE(catalog.parents == expected);
    size_t index = 0;
    for (const auto& c : test::opposingParents) {
        for (uint32_t i = 0; i < c.normalChildren + c.oppositeChildren; ++i) {
            const auto& r = scan.instances[index++];
            CHECK(r.enableParentFormId == c.control);
            CHECK(r.enableParentFlags == uint32_t(i >= c.normalChildren));
        }
    }
    const auto file = tmp.path / "world.spar";
    SaveParentCatalog(file, catalog);
    CHECK(LoadParentCatalog(file, scan.loadOrderHash, 60) == catalog);
}

TEST_CASE("Parent chains validate controls, distinguish PlayerRef and never import actors as scenery", "[synthetic][parents]") {
    TempDir tmp;
    auto link = [](uint32_t id, uint8_t flags = 0) {
        return sub("XESP", join({pod(id), {flags, 0, 0, 0}}));
    };
    auto marker = [&](uint32_t id, uint32_t next, uint8_t flags = 0) {
        return ref(id, 0x400, 0x3b, 1, 2, link(next, flags));
    };
    Blob controls = join({
        ref(0x900, 0xc00, 0x3b, 1, 2), marker(0x901, 0x900, 3), marker(0x902, 0x901, 1),
        marker(0x903, 0x901, 2), marker(0x904, 0x905), marker(0x905, 0x904, 1),
        marker(0x906, 0x904), marker(0x907, 0x907), marker(0x908, 0xffff),
        marker(0x909, 0x900, 4), marker(0x90a, 0x909), marker(0x90b, 0),
        ref(0x90c, 0x400, 0x3b, 1, 2, join({link(0x900), link(0x901)})),
        record("ACHR", 0x90d, 0xc00, join({sub("NAME", pod(0x830u)), sub("DATA", Blob(24))})),
        record("ACHR", 0x90e, 0xc00, join({sub("NAME", pod(0x840u)), link(0x14, 1)})),
        record("ACHR", 0x90f, 0, sub("NAME", pod(0x840u))),
        marker(0x910, 0x90d, 1), marker(0x911, 0x90f),
        record("ACHR", 0x912, 0x420, sub("NAME", pod(0x840u)))
    });
    Blob placements = ref(0x1000, 0, 0x830, 1, 2, link(0x14, 1));
    for (uint32_t id = 0x901; id <= 0x912; ++id)
        placements.append_range(ref(id + 0x1000, 0, 0x830, 1, 2, link(id)));
    placements.append_range(ref(0x2000, 0, 0x830, 1, 2, link(0)));
    bool player = true;
    auto file = tmp.path / "Skyrim.esm";
    SECTION("Real slot-zero master with no record claiming the built-in PlayerRef") {}
    SECTION("A different slot-zero master must not synthesize a player") { file = tmp.path / "Base.esm"; player = false; }
    SECTION("An explicit conflicting record vetoes the built-in binding") {
        controls.append_range(ref(0x14, 0x400, 0x3b, 1, 2));
        player = false;
    }
    save(file, join({tes4(1, {}), top("TREE", record("TREE", 0x830, 0, sub("MODL", zstr("pine.nif")))),
        wrld(join({record("CELL", 0x810, 0x400, {}), children(0x810, 8, controls)}),
             join({record("CELL", 0x820, 0, sub("XCLC", Blob(12))), children(0x820, 9, placements)}))}));
    ParentCatalog catalog;
    auto scan = ScanWorldspace({file}, 0x3c, {}, nullptr, nullptr, &catalog);
    REQUIRE(scan.instances.size() == 20);
    CHECK_FALSE(SupportedParentFlags(scan.instances.back().enableParentFlags));
    const auto& unresolved = scan.stats.unresolvedParents;
    REQUIRE_FALSE(unresolved.empty());
    CHECK(unresolved.front().parentFormId == 0);
    CHECK(unresolved.front().reason == "aliased-or-invalid-link");
    const auto cycle = std::ranges::find(unresolved, 0x904, &UnresolvedParentLink::parentFormId);
    REQUIRE(cycle != unresolved.end());
    CHECK(cycle->reason == "unresolved-chain");
    std::vector<EnableParent> expected{{0x901, 0x3b, 0}, {0x902, 0x3b, 1}, {0x903, 0x3b, 0},
                                       {0x90d, 0x830, 1}, {0x910, 0x3b, 0}};
    if (player) {
        expected.push_back({0x14, 0x7, 0});
        expected.push_back({0x90e, 0x840, 1});
        std::ranges::sort(expected, {}, &EnableParent::formId);
    }
    CHECK(catalog.parents == expected);
}

TEST_CASE("Only a canonical colocated XMarker can corroborate an extra self index", "[synthetic][parents]") {
    TempDir tmp;
    const auto game = tmp.path / "Skyrim.esm", mod = tmp.path / "Local.esp", patch = tmp.path / "Patch.esp";
    std::vector<fs::path> files{game, mod};
    constexpr uint32_t marker = 0x01000888, child = 0x01000889;
    uint32_t raw = 0x02000888, flags = 0x40000400, model = 0x3b, fileFlags = 0;
    uint32_t markerBaseFlags = 0, cellFlags = 0x400;
    uint8_t state = 1;
    float x = 10;
    Blob extra, more;
    bool accept = false;
    SECTION("Matching full owner and corroborated horizontal position") { accept = true; }
    SECTION("An editor-only marker is a control without a scene placement") { markerBaseFlags = 0x800000; accept = true; }
    SECTION("Deleted marker cell") { cellFlags |= 0x20; }
    SECTION("Unknown flags") { state = 4; }
    SECTION("Moved marker") { x = 20; }
    SECTION("Wrong base") { model = 0x830; }
    SECTION("Deleted marker") { flags |= 0x20; }
    SECTION("Different index") { raw = 0x03000888; }
    SECTION("Light-file alias") { fileFlags = 0x200; }
    SECTION("Scripted marker") { extra = sub("VMAD", Blob(8)); }
    SECTION("Duplicate link") { more = sub("XESP", join({pod(marker), Blob(4)})); }
    SECTION("Different winning file") {
        save(patch, join({tes4(0, {"Skyrim.esm", "Local.esp"}),
                          wrld(children(0x810, 8, ref(marker, flags, model, x, 20)), {})}));
        files.push_back(patch);
    }
    save(game, join({tes4(1, {}), top("STAT", join({
        record("STAT", 0x3b, markerBaseFlags, sub("MODL", zstr("markerx.nif"))),
        record("STAT", 0x830, 0, sub("MODL", zstr("stone.nif")))})),
        wrld(record("CELL", 0x810, cellFlags, {}), record("CELL", 0x820, 0, sub("XCLC", Blob(12))))}));
    save(mod, join({tes4(fileFlags, {"Skyrim.esm"}),
                    wrld(children(0x810, 8, ref(marker, flags, model, x, 20, extra)),
                         children(0x820, 9, ref(child, 0, 0x830, 10, 20,
                             join({sub("XESP", join({pod(raw), {state, 0, 0, 0}})), more}))))}));
    const auto legacy = ScanWorldspace(files);
    ParentCatalog catalog;
    const auto tracked = ScanWorldspace(files, 60, {}, nullptr, nullptr, &catalog);
    REQUIRE_FALSE(tracked.instances.empty());
    REQUIRE(legacy.instances.size() == tracked.instances.size());
    CHECK(legacy.stats.noncanonicalMarker.count == 0);
    CHECK(tracked.stats.temporaryParent.count == 0);
    CHECK(tracked.stats.noncanonicalMarker.count == uint32_t(accept));
    if (accept) {
        CHECK(tracked.instances == legacy.instances);
        CHECK(tracked.instances.size() == (markerBaseFlags ? 1u : 2u));
        CHECK(tracked.stats.noncanonicalMarker.firstChild == child);
        CHECK(tracked.stats.noncanonicalMarker.firstParent == raw);
        CHECK(tracked.stats.noncanonicalMarker.firstControl == marker);
        CHECK(tracked.instances.back().enableParentFlags == 1);
        CHECK((catalog.parents == std::vector<EnableParent>{{marker, 0x3b, 0}}));
    } else {
        CHECK(catalog.parents.empty());
        CHECK_FALSE(SupportedParentFlags(tracked.instances.back().enableParentFlags));
    }
}

TEST_CASE("A same-cell temporary placement can share one verified upstream condition", "[synthetic][parents]") {
    TempDir tmp;
    const auto game = tmp.path / "Skyrim.esm", mod = tmp.path / "Local.esp";
    save(game, join({tes4(1, {}), top("STAT", record("STAT", 0x830, 0, sub("MODL", zstr("candle.nif")))),
        top("MSTT", record("MSTT", 0x840, 0, sub("MODL", zstr("sign.nif")))),
        wrld(record("CELL", 0x810, 0x400, {}),
             join({record("CELL", 0x820, 0, sub("XCLC", Blob(12))),
                   record("CELL", 0x821, 0, sub("XCLC", Blob(12)))}))}));
    auto link = [](uint32_t id, uint8_t flags) {
        return sub("XESP", join({pod(id), {flags, 0, 0, 0}}));
    };
    constexpr uint32_t marker = 0x01000900, relay = 0x01000901, child = 0x01000910;
    uint32_t next = marker, controlBase = 0x3b, cell = 0x820, relayFlags = 0;
    uint8_t polarity = 0;
    bool accept = false;
    Blob extra, controlExtra;
    SECTION("Direct persistent marker") { accept = true; }
    SECTION("Opposite relay with Pop In") { accept = true; polarity = 3; }
    SECTION("Independent script") { extra = sub("VMAD", Blob(8)); }
    SECTION("Another cell at identical grid coordinates") { cell = 0x821; }
    SECTION("Ignored temporary") { relayFlags = 0x1000; }
    SECTION("Disabled temporary") { relayFlags = 0x800; }
    SECTION("Unknown relay flags") { polarity = 4; }
    SECTION("Missing upstream") { next = 0x01000fff; }
    SECTION("Self cycle") { next = relay; }
    SECTION("Persistent upstream is not an XMarker") { controlBase = 0x830; }
    SECTION("The marker has an unresolved upstream") { controlExtra = link(relay, 0); }
    Blob placements;
    for (uint8_t f = 0; f < 4; ++f)
        placements.append_range(ref(child + f, 0, 0x830, 12, 20, link(relay, f)));
    save(mod, join({tes4(0, {"Skyrim.esm"}),
        wrld(children(0x810, 8, ref(marker, 0xc00, controlBase, 1, 2, controlExtra)),
             join({children(cell, 9, ref(relay, relayFlags, 0x840, 15, 25,
                       join({link(next, polarity), sub("XRGD", Blob(12)), extra}))),
                   children(0x820, 9, placements)}))}));
    const auto legacy = ScanWorldspace({game, mod});
    ParentCatalog catalog;
    const auto tracked = ScanWorldspace({game, mod}, 60, {}, nullptr, nullptr, &catalog);
    REQUIRE(legacy.instances.size() == tracked.instances.size());
    CHECK(legacy.stats.temporaryParent.count == 0);
    CHECK(tracked.stats.noncanonicalMarker.count == 0);
    CHECK(tracked.stats.temporaryParent.count == (accept ? 4u : 0u));
    for (uint32_t f = 0; f < 4; ++f) {
        const auto i = std::ranges::find(legacy.instances, child + f, &WorldInstance::formId);
        REQUIRE(i != legacy.instances.end());
        REQUIRE(i->enableParentFormId == relay);
        REQUIRE(i->enableParentFlags == f);
        auto expected = *i;
        if (accept) {
            expected.enableParentFormId = marker;
            expected.enableParentFlags ^= polarity & 1u;
        }
        CHECK(tracked.instances.at(i - legacy.instances.begin()) == expected);
    }
    CHECK(std::ranges::find(catalog.parents, relay, &EnableParent::formId) == catalog.parents.end());
    if (accept) {
        CHECK(tracked.stats.temporaryParent.firstChild == child);
        CHECK(tracked.stats.temporaryParent.firstParent == relay);
        CHECK(tracked.stats.temporaryParent.firstControl == marker);
        CHECK((catalog.parents == std::vector<EnableParent>{{marker, 0x3b, 1}}));
    }
}

TEST_CASE("SPAR validates owner slots, sorted parent records and cache identity", "[synthetic][parents]") {
    TempDir tmp;
    const auto file = tmp.path / "world.spar";
    constexpr uint64_t hash = 0x1234567801020304ull;
    const ParentCatalog catalog{hash, 60, {{0, "base.esm"}, {0xfe001000, "light.esp"}},
                                {{0x822, 0xfe001040, 1}, {0xfe001006, 0x3b, 0}}};
    SaveParentCatalog(file, catalog);
    const auto golden = join({textBytes("SPAR"), pod(1u), pod(hash), pod(60u), pod(2u), pod(2u),
        pod(0u), pod(8u), textBytes("base.esm"), pod(0xfe001000u), pod(9u), textBytes("light.esp"),
        pod(0x822u), pod(0xfe001040u), pod(1u), pod(0xfe001006u), pod(0x3bu), pod(0u)});
    {
        std::ifstream f(file, std::ios::binary);
        Blob bytes(golden.size());
        REQUIRE(f.read(reinterpret_cast<char*>(bytes.data()), bytes.size()).good());
        CHECK(bytes == golden);
        CHECK(f.peek() == std::char_traits<char>::eof());
    }
    CHECK(LoadParentCatalog(file, hash, 60) == catalog);
    CHECK_THROWS(LoadParentCatalog(file, hash + 1, 60));
    CHECK_THROWS(LoadParentCatalog(file, hash, 61));
    auto reject = [&](const Blob& bytes) {
        save(file, bytes);
        CHECK_THROWS(LoadParentCatalog(file, hash, 60));
    };
    reject(join({golden, {1}}));
    for (size_t n : {0u, 27u, 32u, 36u, 49u, 60u, 83u, 84u})
        reject(Blob(golden.begin(), golden.begin() + n));
    auto replace = [&](size_t pos, const Blob& contents) {
        auto bytes = golden;
        REQUIRE(pos + contents.size() <= bytes.size());
        std::ranges::copy(contents, bytes.begin() + pos);
        reject(bytes);
    };
    replace(0, textBytes("SWLD"));
    replace(4, pod(2u));
    replace(20, pod(0xffffffffu));
    replace(24, pod(0xffffffffu));
    replace(28, pod(1u));
    replace(32, pod(260u));
    replace(36, textBytes("Base.esm"));
    replace(36, textBytes("../x.esm"));
    replace(36, textBytes("base.esl"));
    replace(36, {0});
    replace(44, pod(0u));
    replace(44, pod(0xff000000u));
    replace(61, pod(0u));
    replace(65, pod(0xfe001000u));
    replace(69, pod(2u));
    replace(73, pod(0x822u));
    replace(77, pod(0x0100003bu));
    auto invalid = catalog;
    invalid.owners.emplace(0x01000000u, "unused.esp");
    CHECK_THROWS(SaveParentCatalog(file, invalid));
    invalid = catalog;
    invalid.owners.at(0xfe001000) = "base.esm";
    CHECK_THROWS(SaveParentCatalog(file, invalid));
    invalid = catalog;
    std::ranges::reverse(invalid.parents);
    CHECK_THROWS(SaveParentCatalog(file, invalid));
    invalid = catalog;
    invalid.worldspaceFormId = 0xff00003c;
    CHECK_THROWS(SaveParentCatalog(file, invalid));
    invalid.worldspaceFormId = 0xfe001000;
    CHECK_THROWS(SaveParentCatalog(file, invalid));
}

TEST_CASE("Landscape STAT swaps follow winning light texture sets without changing placements", "[synthetic][mods][landscape]") {
    TempDir tmp;
    const auto master = tmp.path / "Base.esm", pad = tmp.path / "Blank.esl", tx = tmp.path / "Materials.esl";
    const auto patch = tmp.path / "Override.esp", last = tmp.path / "Last.esp";
    const auto model = sub("MODL", zstr("Landscape\\Field\\Bank.nif"));
    save(master, join({tes4(1, {}), top("STAT", join({record("STAT", 0x801, 0, model),
        record("STAT", 0x802, 0, model)})), wrld({}, join({
        record("CELL", 0x810, 0, sub("XCLC", join({pod(3), pod(-4)}))),
        children(0x810, 9, join({ref(0x820, 0, 0x801, 1, 2), ref(0x821, 0, 0x802, 3, 4)}))}))}));
    save(pad, tes4(0x200, {}));
    const auto material = [](uint32_t id, const std::string& name, uint32_t flags = 0) {
        return top("TXST", record("TXST", id, flags, join({
            sub("TX00", zstr("Landscape\\" + name + ".dds")),
            sub("TX01", zstr("Landscape\\" + name + "_n.dds"))})));
    };
    save(tx, join({tes4(0x200, {"Base.esm"}), material(0x01000890, "Field")}));
    auto overrideBase = [&](Blob data, Blob tail = {}, uint32_t flags = 0x8000) {
        return top("STAT", record("STAT", 0x801, flags, join({model,
            sub("MODS", join({pod(1u), pod(6u), textBytes("Bank:4"), pod(0x01000890u), pod(2u)})),
            sub("DNAM", data), tail})));
    };
    const auto deps = tes4(0, {"Base.esm", "Materials.esl"});
    save(patch, join({deps, overrideBase(Blob(8), sub("MNAM", Blob(1040)))}));
    const std::vector<fs::path> files{master, pad, tx, patch, last};
    auto scan = [&] { return ScanWorldspace(files, 0x3c, {}, nullptr, nullptr, nullptr, nullptr, true); };
    save(last, deps);
    const auto baseline = ScanWorldspace(files);
    REQUIRE(baseline.bases.size() == 2);
    CHECK(baseline.bases.front().alternateTextures.empty());
    auto w = scan();
    CHECK(w.instances == baseline.instances);
    REQUIRE(w.meshes.size() == 1);
    REQUIRE(w.bases.size() == 2);
    REQUIRE(w.bases.front().alternateTextures.size() == 1);
    const auto& swap = w.bases.front().alternateTextures.front();
    CHECK(swap.index == 2);
    CHECK(swap.shape == "Bank:4");
    CHECK(swap.diffuse == "textures\\landscape\\field.dds");
    CHECK(w.bases.back().alternateTextures.empty());
    save(last, join({deps, overrideBase(Blob(12)), material(0x01000890, "Marsh")}));
    w = scan();
    REQUIRE(w.bases.front().alternateTextures.size() == 1);
    CHECK(w.bases.front().alternateTextures.front().normal == "textures\\landscape\\marsh_n.dds");
    // DNAM can mark a projected snow material while the underlying rock
    // gets its own alternate textures. Neither changes the placement.
    const auto projected = join({pod(60.f), pod(0x817u), pod(1u)});
    const auto snow = top("MATO", record("MATO", 0x817, 0, sub("EDID", zstr("SnowMaterialMountain"))));
    for (uint32_t flags : {0u, 0x10800u, 0x18800u})
    {
        save(last, join({deps, overrideBase(projected, {}, flags), snow}));
        w = scan();
        REQUIRE(w.instances == baseline.instances);
        REQUIRE(w.bases.front().alternateTextures.size() == 1);
        REQUIRE(w.snow.size() == 1);
        CHECK(w.snow[0].baseFormId == 0x801);
        CHECK(w.snow[0].maxAngle == 60.f);
    }
    save(patch, join({deps, overrideBase(projected, {}, 0x18800), snow}));
    for (auto name : {"AshMaterial", "Stone"})
    {
        save(last, join({deps, top("MATO", record("MATO", 0x817, 0, sub("EDID", zstr(name))))}));
        w = scan();
        CHECK(w.snow.empty());
        CHECK(w.bases.front().alternateTextures.empty());
    }
    for (const auto& unsupported : {overrideBase(Blob(8), {}, 0x10800),
            overrideBase(join({pod(60.f), pod(0x817u), pod(3u)})), overrideBase(projected, {}, 0x18804),
            overrideBase(join({pod(181.f), pod(0x817u), pod(1u)}))}) {
        save(last, join({deps, unsupported}));
        CHECK(scan().bases.front().alternateTextures.empty());
    }
    save(patch, join({deps, overrideBase(Blob(8), sub("MNAM", Blob(1040)))}));
    for (const auto& winner : {material(0x01000890, "Lost", 0x20), material(0x01000890, "..\\Bad"),
            overrideBase(Blob(9)), overrideBase(join({pod(90.f), pod(0x817u)})),
            overrideBase(Blob(8), sub("VMAD", Blob(4))), overrideBase(Blob(12), sub("MNAM", Blob(1))),
            top("STAT", record("STAT", 0x801, 0, model))}) {
        save(last, join({deps, winner}));
        w = scan();
        REQUIRE(w.bases.size() == 2);
        CHECK(w.bases.front().alternateTextures.empty());
        CHECK(w.instances == baseline.instances);
    }
}

TEST_CASE("Whiterun inn MODS supplement is atomic across ESL remaps and winning overrides", "[synthetic][city][mods]") {
    TempDir tmp;
    const auto sk = tmp.path / "Skyrim.esm", jk = tmp.path / "JKs The Drunken Huntsman.esp";
    const auto tx = tmp.path / "PGPatcher.esp", pg = tmp.path / "PG_1.esp", pad = tmp.path / "Pad.esl";
    const auto placement = [](uint32_t id, uint32_t base, float x, float y, float z, float yaw, float scale) {
        return record("REFR", id, 0, join({sub("NAME", pod(base)), sub("XSCL", pod(scale)),
            sub("DATA", join({pod(x), pod(y), pod(z), pod(0.f), pod(0.f), pod(yaw)}))}));
    };
    auto site = [&](uint32_t cell, uint32_t id, uint32_t base) {
        return join({record("CELL", cell, 0, sub("XCLC", join({pod(5), pod(-2)}))),
            children(cell, 9, placement(id, base, 21917.302734375f, -6626.220214844f, -3200.f, 5.759586811f, 1.f))});
    };
    auto house = [](uint32_t id, uint32_t flags, std::string name) {
        return record("STAT", id, flags, join({sub("EDID", zstr(name)),
            sub("MODL", zstr("Architecture\\Whiterun\\WRBuildings\\" + name + ".nif"))}));
    };
    save(sk, join({tes4(1, {}), top("STAT", join({house(0x90bae, 0x8000, "WRHouse02LOD"),
        house(0x1cd25, 0, "WRHouse02")})), wrld({}, site(0x95fb, 0x90baf, 0x90bae)),
        top("WRLD", join({record("WRLD", 0x1a26f, 0, join({sub("EDID", zstr("WhiterunWorld")),
             sub("WNAM", pod(60u)), sub("PNAM", pod(uint16_t(127))), sub("DATA", {9})})),
             group(pod(0x1a26fu), 1, site(0x1a27a, 0x1cd26, 0x1cd25))}))}));
    save(pad, tes4(0x200, {}));
    const auto porch = [](uint32_t id, bool wide, std::string_view fault) {
        const std::string model = wide ? "SFarmPorch02" : "SFarmPorch01";
        auto entry = [&](std::string suffix, uint32_t set, uint32_t index) {
            auto name = model + ":" + suffix;
            return join({pod(uint32_t(name.size())), textBytes(name), pod(0x02000000u | set), pod(index)});
        };
        const auto path = std::string("_pgpatcher_dups\\") + (wide ? "3" : "1") +
                          "\\architecture\\solitude\\farms\\" + model + ".nif";
        auto mods = join({pod(3u), entry(fault == "name" ? "2" : "18", 0x10a, fault == "index" ? 1 : 2),
                          entry("1", 0x10b, 1), entry("0", 0xce, 0)});
        if (fault == "trailing") mods.push_back(0);
        return record("STAT", 0x01000000u | id, 0, join({sub("EDID", zstr("XJKDrunk" + model)),
            sub("MODL", zstr(path)), sub("MODS", mods), sub("DNAM", Blob(12)),
            fault == "script" ? sub("VMAD", Blob(4)) : Blob{}}));
    };
    auto set = [](uint32_t id, std::string name, std::string_view fault) {
        const auto path = "architecture\\whiterun\\" + name;
        return record("TXST", 0x01000000u | id, fault == "deleted" ? 0x20 : 0x40000, join({
            sub("TX00", zstr(path + ".dds")), sub("TX01", zstr(path + "_n.dds")),
            sub("TX02", zstr(path + "_m.dds")), sub("TX05", zstr("cubemaps\\dynamic1pxcubemap_black.dds")),
            fault == "clut" ? sub("TX03", zstr("palette.dds")) : Blob{},
            fault == "flags" ? sub("DNAM", pod(uint16_t(1))) : Blob{}}));
    };
    const auto run = [&](std::string_view fault, bool remap) {
        const auto a = placement(0x01000828, 0x01000829, 22142.8203125f, -6536.17626953f, -3027.2705078f, 1.059999585f, .83f);
        const auto b = placement(0x0100080c, 0x01000819, 22356.15234375f, -6946.904296875f, -3030.424072f, 4.19159317f, .83f);
        const auto c = placement(0x01000846, 0x01000819, 22565.033203125f, -6306.8828125f, -3029.07910156f, 2.62159228f,
                                 fault == "scale" ? .84f : .83f);
        const auto dup = placement(0x01000847, 0x01000819, 22565.f, -6307.f, -3029.f, 2.62f, .83f);
        save(jk, join({tes4(0x200, {"Skyrim.esm"}), top("WRLD", group(pod(0x1a26fu), 1,
            children(0x1a27a, 9, join({a, b, fault == "partial" ? Blob{} : c, fault == "duplicate" ? dup : Blob{}}))))}));
        save(tx, join({tes4(0x200, {"Skyrim.esm"}), top("TXST", join({set(0xce, "wrdragontile01", {}),
            set(0x10b, "wrtrims01", {}), set(0x10a, fault == "path" ? "wrwoodplaster02" : "wrwoodplaster01", fault)}))}));
        save(pg, join({tes4(0, {"Skyrim.esm", jk.filename().string(), tx.filename().string()}),
                       top("STAT", join({porch(0x829, true, {}), porch(0x819, false, fault)}))}));
        std::vector<fs::path> plugins{sk, jk, tx, pg};
        if (remap) plugins.insert(plugins.begin() + 1, pad);
        if (fault == "override") {
            const auto late = tmp.path / "Late.esp";
            save(late, join({tes4(0, {"Skyrim.esm", tx.filename().string()}), top("TXST", set(0x10b, "wrtrims01", "deleted"))}));
            plugins.push_back(late);
        }
        std::vector<CityBuilding> plans;
        auto scan = ScanWorldspace(plugins, 0x3c, {}, &plans);
        REQUIRE(scan.instances.size() == 1);
        CHECK(scan.instances == ScanWorldspace(plugins).instances);
        REQUIRE(plans.size() == 2);
        CHECK(plans[0].rejection.empty());
        CHECK(plans[1].keepAnchor);
        if (!fault.empty()) {
            CHECK_FALSE(plans[1].rejection.empty());
            CHECK(plans[1].parts.empty());
            return;
        }
        auto& proposal = plans[1];
        INFO(proposal.rejection);
        REQUIRE(proposal.rejection.empty());
        CHECK(proposal.requiredDetail == 0x1cd26);
        REQUIRE(proposal.parts.size() == 3);
        CHECK(proposal.parts.front().instance.formId == (remap ? 0xfe001828u : 0xfe000828u));
        const auto& swaps = proposal.parts.front().alternateTextures;
        REQUIRE(swaps.size() == 3);
        CHECK(swaps[2].shape == "SFarmPorch02:18");
        CHECK(swaps[2].diffuse == "textures\\architecture\\whiterun\\wrwoodplaster01.dds");
    };
    run({}, false);
    run({}, true);
    for (auto fault : {"partial","duplicate","scale","index","name","script","path","flags","clut","deleted","override","trailing"}) {
        CAPTURE(fault);
        run(fault, true);
    }
}

TEST_CASE("Only winning marker bases suppress placements, not shared paths or REFR open state", "[synthetic][markers]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    constexpr uint32_t marker = 1u << 23;
    auto model = [](std::string_view type, uint32_t id, uint32_t flags, std::string file) {
        return record(type, id, flags, sub("MODL", zstr(file)));
    };
    const auto refs = join({
        ref(0x900, 0x400, 0x830, 1, 2), ref(0x901, 0, 0x831, 3, 4),
        ref(0x902, 0, 0x832, 5, 6), ref(0x903, 0, 0x833, 7, 8),
        ref(0x904, 0, 0x834, 9, 10), ref(0x905, marker, 0x835, 11, 12),
        ref(0x906, 0, 0x836, 13, 14), ref(0x907, 0, 0x837, 15, 16)
    });
    const auto cell = record("CELL", 0x810, 0x400, {});
    save(base, join({tes4(1, {}),
        top("STAT", join({model("STAT", 0x830, marker, "Marker_Horse.nif"),
                          model("STAT", 0x831, 0, "shared.nif"),
                          model("STAT", 0x832, marker, "visible_marker.nif")})),
        top("ACTI", model("ACTI", 0x833, marker, "trigger.nif")),
        top("DOOR", join({model("DOOR", 0x834, marker, "door.nif"),
                          model("DOOR", 0x835, 0, "door.nif")})),
        top("FURN", model("FURN", 0x836, marker, "shared.nif")),
        top("CONT", model("CONT", 0x837, marker, "container.nif")),
        wrld(join({cell, children(0x810, 8, refs)}), {})}));
    save(patch, join({tes4(0, {"Skyrim.esm"}),
        top("STAT", join({model("STAT", 0x831, marker, "shared.nif"),
                          model("STAT", 0x832, 0, "visible_marker.nif")}))}));
    const auto first = ScanWorldspace({base});
    REQUIRE(first.stats.editorMarkers == 5);
    REQUIRE(first.instances.size() == 3);
    CHECK(first.instances[0].baseFormId == 0x831);
    const auto scan = ScanWorldspace({base, patch});
    CHECK(scan.stats.editorMarkers == 5);
    REQUIRE(scan.instances.size() == 3);
    CHECK(scan.instances[0].baseFormId == 0x832);
    CHECK(scan.instances[1].baseFormId == 0x835);
    CHECK(scan.instances[1].flags == marker);
    CHECK(scan.instances[2].baseFormId == 0x837);
    REQUIRE(scan.meshes.size() == 3);
    CHECK(scan.meshes[0].path == "meshes\\visible_marker.nif");
}

TEST_CASE("Flight controllers stay native after winning base overrides", "[synthetic][birds]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    const auto model = [](std::string_view type, uint32_t id, std::string_view file) {
        return record(type, id, 0, sub("MODL", zstr(file)));
    };
    save(base, join({tes4(1, {}),
        top("STAT", join({model("STAT", 0x830, "carving.nif"), model("STAT", 0x831, "Actors/Ambient/Hawk01.nif")})),
        top("MSTT", model("MSTT", 0x832, "Crow/FlyingCrow.nif")),
        top("ACTI", model("ACTI", 0x833, "Critters/FCHawk/FCHawkWithNest.nif")),
        wrld(join({record("CELL", 0x810, 0x400, {}), children(0x810, 8, join({
            ref(0x900, 0, 0x830, 1, 2), ref(0x901, 0, 0x831, 3, 4),
            ref(0x902, 0, 0x832, 5, 6), ref(0x903, 0, 0x833, 7, 8)}))}), {})}));
    save(patch, join({tes4(0, {"Skyrim.esm"}), top("STAT", join({
        model("STAT", 0x830, "Effects/FXBirdFlockFleePine.nif"), model("STAT", 0x831, "HawkShield.nif")}))}));
    const auto first = ScanWorldspace({base});
    REQUIRE(first.instances.size() == 1);
    CHECK(first.instances[0].baseFormId == 0x830);
    const auto scan = ScanWorldspace({base, patch});
    REQUIRE(scan.instances.size() == 1);
    CHECK(scan.instances[0].baseFormId == 0x831);
    REQUIRE(scan.meshes.size() == 1);
    CHECK(scan.meshes.front().path == "meshes\\hawkshield.nif");
    for (auto path : {R"(critters\birds\smallbird01.nif)", R"(critters\raven\ravenstatic01.nif)",
                      R"(dlc01\critters\dlc1skullhawknonest.nif)", R"(critters\seagull\sky_seagull01flapx.nif)",
                      R"(beyond skyrim\mr_siika\seagulls\sky_seagullcircleacw.nif)",
                      R"(mihail\hawk\critters\fchawk\fchawknonesteagle3.nif)", R"(mihail\hawk\terncritter.nif)",
                      R"(skybirds\bird02.nif)", R"(birds of skyrim\crow01.nif)", "birdflock01.nif"}) {
        CAPTURE(path);
        CHECK(IsAmbientFlightMesh(std::string("meshes\\") + path));
    }
    for (auto path : {"birdstatue.nif", "hawkshield.nif", "dragonbridge.nif", "ravenrock.nif", "railingbird.nif",
                      "norhosmuralhawk01.nif", "birdsnest01.nif", R"(critters\bee\critterbeehive.nif)",
                      R"(critters\moths\mothlunarinjar2.nif)", R"(dlc01\critters\dlc1bonehawkfeathers.nif)",
                      R"(critters\fchawk\fchawkgo.nif)", R"(critters\raven\ravenstaticdead01.nif)",
                      R"(skybirds\birdstatue.nif)", R"(actors\ambient\hawkshield.nif)"}) {
        CAPTURE(path);
        CHECK_FALSE(IsAmbientFlightMesh(std::string("meshes\\") + path));
    }
}

TEST_CASE("Base Object Swapper rules pick the same model, scale and winner as the game", "[synthetic][swaps]") {
    const auto find = [](std::string_view s) -> uint32_t {
        return s == "Old" ? 1u : s == "A" ? 2u : s == "B" ? 3u : s == "C" ? 4u : s == "Town" ? 9u : s == "0x5~M.esp" ? 5u : 0u;
    };
    const auto nowhere = [](uint32_t) { return false; };
    const auto run = [&](std::string_view ini, uint32_t reference, uint32_t place = 0) {
        BaseSwaps swaps(SwapVersion::v26);
        swaps.Read(ini, find);
        SwapPose pose{1, {10, 20, 30}, {1, 2, 3}, 1.f};
        swaps.Apply(reference, pose, [&](uint32_t form) { return form == place; });
        return pose;
    };
    // Random values come from the swapper's own CLibUtil generator.
    CHECK(run("[Forms]\nOld|A|scale(0.75/1.25)", 0xabcde).scale == .96f);
    CHECK(run("[Forms]\nOld|A|scale(0.75/1.25)", 0xc012345).scale == 1.22f);
    CHECK(run("[Forms]\nOld|A,B,C", 0xabcde).base == 3);
    CHECK(run("[Forms]\nOld|A,B,C", 0xc012345).base == 4);
    // Lowercase odds count: this reference rolls 43. Capitals are ignored and the last rule wins.
    CHECK(run("[Forms]\nOld|A\nOld|B|NONE|chanceS(42)", 0xabcde).base == 2);
    CHECK(run("[Forms]\nOld|A\nOld|B|NONE|chanceS(43)", 0xabcde).base == 3);
    CHECK(run("[Forms]\nOld|A\nOld|B|NONE|ChanceS(1)", 0xabcde).base == 3);
    CHECK(run("[Forms]\nOld|A\nOld|B|NONE|chanceR(50)", 0xabcde).base == 2);
    CHECK(run("[Forms]\nOld|A\nOld|B|NONE|chanceR(100)", 0xabcde).base == 3);
    // References beat conditions, which beat plain forms.
    constexpr std::string_view all = "\xef\xbb\xbf; note\r\n[Forms]\r\nOld|A\r\n[Forms|Town]\r\nOld|B\r\n[References]\r\n0x5~M.esp|C\r\n";
    CHECK(run(all, 7).base == 2);
    CHECK(run(all, 7, 9).base == 3);
    CHECK(run(all, 5, 9).base == 4);
    const auto moved = run("[Transforms]\nOld|posR(1,2,3),rotA(0,0,180),scale(2)", 7);
    CHECK(moved.base == 1);
    CHECK(moved.pos == std::array{11.f, 22.f, 33.f});
    CHECK(moved.rot[0] == 0.f);
    CHECK(std::abs(moved.rot[2] - 3.14159265f) < 1e-5f);
    CHECK(moved.scale == 2.f);
    BaseSwaps bad(SwapVersion::v26);
    bad.Read("Old|A\n[Forms]\nOld\nOld|Missing\nMissing|A\n[Forms|Nowhere]\nOld|A", find);
    CHECK(bad.unresolved == 4);
    SwapPose same{1, {}, {}, 1.f};
    CHECK_FALSE(bad.Apply(7, same, nowhere));

    // Through the scanner, with a location inherited from its parent.
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", ini = tmp.path / "Test_SWAP.ini";
    auto shrub = [](uint32_t id, std::string_view name, std::string_view file) {
        return record("TREE", id, 0, join({sub("EDID", zstr(name)), sub("MODL", zstr(file))}));
    };
    const auto cell = record("CELL", 0x810, 0, join({sub("XCLC", join({pod(0), pod(0), pod(0u)})), sub("XLCN", pod(0x841u))}));
    save(base, join({tes4(1, {}),
        top("LCTN", join({record("LCTN", 0x840, 0, sub("EDID", zstr("HoldLocation"))),
                          record("LCTN", 0x841, 0, join({sub("EDID", zstr("TownLocation")), sub("PNAM", pod(0x840u))}))})),
        top("TREE", join({shrub(0x830, "Shrub", "old.nif"), shrub(0x831, "Berry", "new.nif"),
                          shrub(0x832, "Fern", "fern.nif"), shrub(0x833, "LadyFern", "lady.nif")})),
        wrld({}, join({cell, children(0x810, 9, join({ref(0x900, 0, 0x830, 1, 2), ref(0x901, 0, 0x832, 3, 4)}))}))}));
    std::ofstream(ini) << "[Forms]\nshrub|berry\n[Forms|HoldLocation]\nFern|0x833~Skyrim.esm\n";
    const std::vector<SwapFile> files{{"Test_SWAP.ini", ini, SwapVersion::v26}};
    const auto plain = ScanWorldspace({base});
    const auto scan = ScanWorldspace({base}, 0x3c, {}, nullptr, nullptr, nullptr, nullptr, false, false, nullptr, nullptr,
                                     false, files);
    REQUIRE(scan.instances.size() == 2);
    CHECK(plain.instances[0].baseFormId == 0x830);
    CHECK(scan.instances[0].baseFormId == 0x831);
    CHECK(scan.instances[1].baseFormId == 0x833);
    CHECK(scan.meshes[scan.instances[0].meshIndex].path == "meshes\\new.nif");
    CHECK(scan.stats.swapped == 2);
    CHECK(scan.loadOrderHash != plain.loadOrderHash);
}

TEST_CASE("BOS pine transforms survive extraction and SWLD with the correct handoff cells", "[synthetic][swaps]") {
    TempDir tmp;
    const auto esm = tmp.path / "Skyrim.esm", ini = tmp.path / "Pines_SWAP.ini";
    const auto tree = record("TREE", 0x830, 0, join({sub("EDID", zstr("TreePineForest01")), sub("MODL", zstr("pine.nif"))}));
    const auto grid = join({record("CELL", 0x810, 0, sub("XCLC", Blob(12))),
        children(0x810, 9, join({ref(0x900, 0, 0x830, 10, 20), ref(0x901, 0, 0x830, 30, 40, sub("XSCL", pod(1.25f))),
            ref(0x902, 0, 0x830, 4090, 1, sub("EDID", zstr("EdgePineRef")))}))});
    const auto persistent = join({record("CELL", 0x811, 0x400, {}),
        children(0x811, 8, ref(0x903, 0x400, 0x830, 1, 2))});
    save(esm, join({tes4(1, {}), top("TREE", tree), wrld(persistent, grid)}));
    std::ofstream(ini) << "[Transforms]\nTreePineForest01|scale(2.0)\n"
                          "EdgePineRef|posR(20,-4,2),rotR(90,0,-45),scale(0.5)\n"
                          "0x903~Skyrim.esm|posA(-1,8192,30),rotA(0,45,450),scaleA(150)\n";
    uint64_t priorHash{};
    for (const auto version : {SwapVersion::v34, SwapVersion::v35, SwapVersion::v40}) {
        const std::vector<SwapFile> files{{"Pines_SWAP.ini", ini, version}};
        WorldScanOptions options;
        options.swapFiles = files;
        const auto world = WorldScan({esm}, 0x3c, {}, options).Finish({}, nullptr, true);
        CHECK(world.stats.swapped == 4);
        CHECK(world.stats.swapUnresolved == 0);
        CHECK(world.loadOrderHash != priorHash);
        priorHash = world.loadOrderHash;
        SaveSwldFile(tmp.path / "world.swld", world);
        const auto cached = LoadSwldFile(tmp.path / "world.swld");
        REQUIRE(cached.instances == world.instances);
        REQUIRE(cached.instances.size() == 4);
        CHECK(cached.instances[0].scale == 2.f);
        CHECK(cached.instances[1].scale == 2.5f);
        const auto& edge = cached.instances[2];
        CHECK(edge.type == FormType::Tree);
        CHECK(edge.pos == std::array{4110.f, -3.f, 3.f});
        CHECK(edge.cellX == 0);
        CHECK(edge.cellY == 0);
        CHECK(std::abs(edge.rot[0] - 2.0707963f) < 1e-5f);
        CHECK(edge.rot[1] == .25f);
        CHECK(std::abs(edge.rot[2] + .03539816f) < 1e-5f);
        CHECK(edge.scale == .5f);
        const auto& moved = cached.instances[3];
        CHECK(moved.cellX == -1);
        CHECK(moved.cellY == 2);
        CHECK(moved.pos == std::array{-1.f, 8192.f, 30.f});
        CHECK(moved.rot[0] == 0);
        CHECK(std::abs(moved.rot[1] - .78539816f) < 1e-5f);
        CHECK(std::abs(moved.rot[2] - 7.8539816f) < 1e-5f);
        CHECK(moved.scale == 1.5f);
    }
}

TEST_CASE("BOS uses one property source from the winning swap or original placement", "[synthetic][swaps]") {
    const auto find = [](std::string_view name) -> uint32_t { return name == "Town" ? 9 : 0; };
    for (const auto version : {SwapVersion::v35, SwapVersion::v40}) {
        BaseSwaps swaps(version);
        swaps.Read("[Forms]\n0x1|0x2\n0x3|0x2|scale(1.5)\n"
                   "[References]\n0x10|0x4|posR(1,2,3)\n"
                   "[Transforms]\n0x1|scale(2)\n0x2|scale(10)\n0x10|scale(8)\n0x11|scale(7)\n"
                   "[Transforms|Town]\n0x1|scale(5)\n", find);
        const auto run = [&](uint32_t refId, uint32_t base, bool town) {
            SwapPose p{base};
            CHECK(swaps.Apply(refId, p, [=](uint32_t id) { return town && id == 9; }));
            return p;
        };
        auto p = run(0x10, 1, true);
        CHECK(p.base == 4);
        CHECK(p.scale == 1.f);
        CHECK(p.pos == std::array{1.f, 2.f, 3.f});
        CHECK(run(0x11, 3, true).scale == 1.5f);
        CHECK(run(0x11, 1, true).scale == 7.f);
        CHECK(run(0x12, 1, true).scale == 5.f);
        p = run(0x12, 1, false);
        CHECK(p.base == 2);
        CHECK(p.scale == 2.f);
    }
}

TEST_CASE("BOS 4 preserves file priority and rejects unresolved transform requirements", "[synthetic][swaps]") {
    const auto find = [](std::string_view name) -> uint32_t { return name == "Town" ? 9 : 0; };
    const auto here = [](uint32_t id) { return id == 9; };
    BaseSwaps swaps(SwapVersion::v40);
    swaps.Read("[Transforms]\n0x1|scale(9)\n", find);
    swaps.Read("[Transforms]\n0x1|scale(2),flags(0xC00)\n0x1|scale(3)\n"
               "0x2|scale(4),rotR(1,2)\n0x2|scale(2/1)\n0x2|scale(1/2)|chanceR(100)\n"
               "0x2|scale(2)|Town|chance(50)\n0x2|posA(1,2,3),scale(nan)\n"
               "[Transforms|Town,*Item]\n0x2|scale(5)\n[Transforms|Town,Town+Keyword]\n0x2|scale(6)\n"
               "[Properties|Town,-Keyword]\n0x2|scale(7)\n", find);
    SwapPose p{1};
    REQUIRE(swaps.Apply(0x10, p, here));
    CHECK(p.scale == 2.f);
    CHECK(p.flags == 0xc00);
    p = {2};
    CHECK_FALSE(swaps.Apply(0x10, p, here));
    CHECK(p.scale == 1.f);
    CHECK(p.pos == std::array<float, 3>{});

    swaps.Read("[Transforms|Town,0xA+0xB,0xC+-0xD]\n0x3|scale(2)\n", find);
    const auto matches = [&](std::initializer_list<uint32_t> places) {
        SwapPose tree{3};
        return swaps.Apply(0x10, tree, [&](uint32_t id) { return std::ranges::contains(places, id); });
    };
    CHECK_FALSE(matches({9, 10}));
    CHECK_FALSE(matches({10, 11}));
    CHECK(matches({9, 10, 11}));
    CHECK(matches({9, 12}));
    CHECK_FALSE(matches({9, 12, 13}));
}

TEST_CASE("BOS 3 property overrides respect reference priority and flag masks", "[synthetic][swaps]") {
    const auto find = [](std::string_view name) -> uint32_t {
        return name == "Old" ? 1 : name == "Pine" ? 2 : name == "Oak" ? 3 : name == "Town" ? 4 : 0;
    };
    const auto here = [](uint32_t id) { return id == 4; };
    BaseSwaps swaps;
    swaps.Read("\xef\xbb\xbf; BOS 3.5\r\n[Version]\r\nVersion=3.5\r\n"
               " [Forms] ; swap and move\r\n Old | Pine | posR(1, -2, +3), rotA(0,90,180), scaleA(75) # note\r\n"
               "[References]\n 0x10 | Oak // a reference wins\n"
               "[Properties]\n0x10|flagsC(0x100,0x400), flags(0x800,0x40000000),scale(1.5)\n"
               "[Transforms|Town]\nOld|rotR(0,0,90),posA(10,20,30)\n", find);
    CHECK(swaps.rules == 4);
    CHECK(swaps.unresolved == 0);
    SwapPose pose{1, {10,20,30}, {}, 2.f, 0x501};
    REQUIRE(swaps.Apply(11, pose, here));
    CHECK(pose.base == 2);
    CHECK(pose.scale == .75f);
    CHECK(pose.pos == std::array{11.f,18.f,33.f});
    CHECK(std::abs(pose.rot[1] - 1.5707963f) < 1e-5f);
    CHECK(pose.flags == 0x501);
    pose = {1, {}, {}, 2.f, 0x501};
    REQUIRE(swaps.Apply(0x10, pose, here));
    CHECK(pose.base == 3);
    CHECK(pose.scale == 3.f);
    CHECK(pose.flags == 0x40000801);
    CHECK(pose.pos == std::array<float,3>{});

    BaseSwaps lightened;
    lightened.Read("[Transforms]\n0x11|,PosA(100,200,-30000),flags(0x00000800)\n"
                   "0x12|posA(100, 200, -30000)flags(0x20)\n", find);
    pose = {1};
    REQUIRE(lightened.Apply(0x11, pose, here));
    CHECK(pose.flags == 0x800);
    CHECK(pose.pos[2] == 0.f); // The DLL checks for lowercase "pos".
    REQUIRE(lightened.Apply(0x12, pose, here));
    CHECK(pose.flags == 0x820);
    CHECK(pose.pos[2] == -30000.f);
    lightened.Read("[Properties]\n0x13|flags(0xC00)\n0x14|flags(0xc00)\n", find);
    REQUIRE(lightened.Apply(0x13, pose, here));
    CHECK(pose.flags == 0x20);
    REQUIRE(lightened.Apply(0x14, pose, here));
    CHECK(pose.flags == 0xc20);
}

TEST_CASE("BOS 3 filters require a positive match and veto every excluded place", "[synthetic][swaps]") {
    const auto find = [](std::string_view s) -> uint32_t {
        return s == "Town" ? 10 : s == "Hold" ? 11 : s == "Mine" ? 12 : 0;
    };
    BaseSwaps swaps;
    swaps.Read("[Forms]\n0x1|0x2\n[Forms|Town, Hold, -Mine]\n0x1|0x3\n"
               "[Forms|Town, Hold, -Mine]\n0x1|0x4\n"
               "[Transforms|-Mine]\n0x1|posR(1,0,0)\n"
               "[Forms|UnknownKeyword]\n0x1|0x5\n[Properties|Town,-UnknownKeyword]\n0x1|flags(0x20)\n"
               "[Forms|-0xAA]\n0x1|0x6\n", find, [](uint32_t id) { return id < 13; });
    CHECK(swaps.unresolved == 3);
    const auto run = [&](uint32_t place, bool mine) {
        SwapPose pose{1};
        swaps.Apply(20, pose, [&](uint32_t id) { return id == place || (mine && id == 12); });
        CHECK(pose.flags == 0);
        return pose;
    };
    CHECK(run(10, false).base == 4);
    CHECK(run(11, false).base == 4);
    CHECK(run(0, false).base == 2);
    CHECK(run(0, false).pos[0] == 1);
    CHECK(run(10, true).base == 2);
    CHECK(run(10, true).pos[0] == 0);

    BaseSwaps ordered;
    ordered.Read("[Forms|Town]\n0x1|0x2\n[Forms|Hold]\n0x1|0x3\n", find);
    SwapPose pose{1};
    REQUIRE(ordered.Apply(1, pose, [](uint32_t) { return true; }));
    CHECK(pose.base == 2); // Reverse filename/filter order, not section order.
}

TEST_CASE("BOS 3 fixed rolls track DLL versions, local IDs and the original plugin name", "[synthetic][swaps]") {
    const auto find = [](std::string_view) { return 0u; };
    const auto nowhere = [](uint32_t) { return false; };
    const auto run = [&](SwapVersion version, std::string_view ini, uint32_t ref, uint32_t location = 0) {
        BaseSwaps swaps(version);
        swaps.AddPlugin(0, "Skyrim.esm");
        swaps.AddPlugin(0x04000000, "Skyrim.esm");
        swaps.AddPlugin(0xfe012000, "Test.esl");
        swaps.AddPlugin(0xfe034000, "Test.esl");
        swaps.Read(ini, find);
        SwapPose pose{0x830};
        swaps.Apply(ref, pose, nowhere, location);
        return pose;
    };
    constexpr auto fixed = "[Forms]\n0x830|0x4,0x3,0x2,0x4|scale(1/2)|chanceS(100)";
    CHECK(run(SwapVersion::v33, fixed, 0xabcde).scale == 1.43f);
    CHECK(run(SwapVersion::v34, fixed, 0xabcde).scale == 1.17f);
    CHECK(run(SwapVersion::v34, fixed, 0xabcde).base == 4); // Insertion order until 3.5.
    CHECK(run(SwapVersion::v35, fixed, 0xabcde).base == 2);
    CHECK(run(SwapVersion::v35, fixed, 0x040abcde).scale == 1.17f);
    CHECK(run(SwapVersion::v35, fixed, 0xfe012900).scale == 1.17f);
    CHECK(run(SwapVersion::v35, fixed, 0xfe034900).scale == 1.17f);
    constexpr auto chance = "[Forms]\n0x830|0x2|NONE|chance(43.25)";
    CHECK(run(SwapVersion::v30, chance, 0xabcde).base == 2);
    CHECK(run(SwapVersion::v31, chance, 0xabcde).base == 0x830);
    constexpr auto local = "[Transforms]\n0x830|scale(1/2)|chanceL(100)";
    CHECK(run(SwapVersion::v33, local, 0x900, 0x810).scale == 1.63f);
    CHECK(run(SwapVersion::v35, local, 0x901, 0x810).scale == 1.18f);
    CHECK(run(SwapVersion::v35, local, 0x902, 0x810).scale == 1.18f);
    constexpr auto seeded = "[Forms]\n0x830|0x4,0x3,0x2|scale(1/2)|chanceR(8.4, 42)";
    CHECK(run(SwapVersion::v31, seeded, 0x900).base == 0x830);
    CHECK(run(SwapVersion::v32, seeded, 0x900).base == 4);
    CHECK(run(SwapVersion::v35, seeded, 0x902).base == 2);
    CHECK(run(SwapVersion::v35, seeded, 0x903).scale == 1.08f);
    CHECK(run(SwapVersion::v35, "[Forms]\n0x830|0x2|NONE|chanceR(100)", 1).base == 2);

    // 4.0 salts the form hash with the complete entry and a separate
    // transform tag. Only ranged components advance the property sequence.
    constexpr auto scale = "[Transforms]\n0x830|scale(1/2)";
    CHECK(run(SwapVersion::v40, scale, 0x900).scale == 1.63f);
    CHECK(run(SwapVersion::v40, scale, 0x901).scale == 1.21f);
    CHECK(run(SwapVersion::v40, local, 0x900, 0x810).scale == 1.55f);
    CHECK(run(SwapVersion::v40, local, 0x901, 0x810).scale == 1.55f);
    constexpr auto repeatable = "[Transforms]\n0x830|scale(1/2)|chanceR(100,42)";
    CHECK(run(SwapVersion::v40, repeatable, 0x900).scale == 1.62f);
    CHECK(run(SwapVersion::v40, repeatable, 0x901).scale == 1.34f);
    constexpr auto vector = "[Transforms]\n0x830|posR(0/1,0/1,0),rotR(0,0,0/90),scale(1/2)";
    const auto moved = run(SwapVersion::v40, vector, 0x900);
    CHECK(std::abs(moved.pos[0] - .19030016f) < 1e-5f);
    CHECK(std::abs(moved.pos[1] - .10909588f) < 1e-5f);
    CHECK(std::abs(moved.rot[2] - .3185411f * 1.5707963f) < 1e-5f);
    CHECK(moved.scale == 1.99f);
}

TEST_CASE("BOS 3 skips uncertain and malformed entries without applying partial overrides", "[synthetic][swaps]") {
    const auto find = [](std::string_view) { return 0u; };
    const auto nowhere = [](uint32_t) { return false; };
    BaseSwaps swaps;
    swaps.Read("[Forms]\n0x1|0x2|flags(0x800)|chanceR(50)\n0x1|0x2,0x3|NONE|chanceR(100)\n"
               "0x1|0x3|scale(1/2)|chanceR(100,0)\n0x1|0x3|posA(2,3)\n0x1|0x3|scale(nan)\n"
               "0x1|0x2|posR(1,1,1),flags(bad-mask)\n0x1|0x2,Missing\n0x1|0x2|NONE|chanceS(??)\n"
               "0x1|0x2|NONE|seed(12)\n0x1|0x2|rotR(0,0,90/-90)\n"
               "[Transforms]\n0x1|flags(0x800)|chanceR(10,xyz)\n"
               "[Forms|]\n0x1|0x3\n[Forms|Missing|-Town]\n0x1|0x3\n[Unknown]\n0x1|0x3\n", find);
    CHECK(swaps.Empty());
    SwapPose pose{1};
    CHECK_FALSE(swaps.Apply(1, pose, nowhere));
    CHECK(pose.flags == 0);
    CHECK(pose.base == 1);
    swaps.Read("[Forms]\n0x1|0x2,0x3\n", find);
    CHECK_FALSE(swaps.Apply(1, pose, nowhere)); // No owning file for a fixed 3.5 roll.
    swaps.Read("[Forms]\n0x1|0x2|posA(1e32,0,0),flags(0x800)\n", find);
    CHECK_FALSE(swaps.Apply(1, pose, nowhere));
    CHECK(pose.base == 1);
    CHECK(pose.flags == 0);

    BaseSwaps multi;
    multi.Read("[Forms]\n0x1,0x2|0x3\n0x4,0x5|0x7,0x8|NONE|chanceR(100,42)\n", find);
    CHECK(multi.rules == 4);
    for (uint32_t id : {1u, 2u, 4u, 5u}) {
        pose = {id};
        REQUIRE(multi.Apply(10, pose, nowhere));
        CHECK(pose.base == (id <= 2 ? 3 : id + 3));
    }
}

TEST_CASE("BOS 3 scanner matches cell, region and parent world and omits hidden swaps", "[synthetic][swaps]") {
    TempDir tmp;
    const auto esm = tmp.path / "Skyrim.esm", ini = tmp.path / "Test_SWAP.ini";
    const auto tree = [](uint32_t id, std::string_view name) {
        return record("TREE", id, 0, join({sub("EDID", zstr(name)), sub("MODL", zstr(std::string(name) + ".nif"))}));
    };
    const auto cell = record("CELL", 0x810, 0, join({sub("EDID", zstr("TownCell")), sub("XCLC", Blob(12)),
                                                      sub("XCLR", pod(0x820u))}));
    const auto grid = join({cell, children(0x810, 9, join({ref(0x900, 0, 0x830, 1, 2), ref(0x901, 0, 0x831, 3, 4),
        ref(0x902, 0, 0x832, 5, 6), ref(0x903, 0, 0x830, 7, 8), ref(0x904, 0, 0x830, 9, 10),
        ref(0x905, 0x800, 0x830, 11, 12)}))});
    save(esm, join({tes4(1, {}),
        top("TREE", join({tree(0x830, "Pine"), tree(0x831, "Fir"), tree(0x832, "Oak"), tree(0x833, "Ash")})),
        top("REGN", record("REGN", 0x820, 0, sub("EDID", zstr("Highland")))),
        top("WRLD", join({record("WRLD", 0x3d, 0, sub("EDID", zstr("ParentWorld"))),
            record("WRLD", 0x3c, 0, join({sub("EDID", zstr("TestWorld")), sub("WNAM", pod(0x3du))})),
            group(pod(0x3cu), 1, group(pod(0u), 4, group(pod(0u), 5, grid)))}))}));
    std::ofstream(ini) << "[Forms|ParentWorld]\nPine|Ash\n[Forms|TownCell]\nFir|Ash\n[Forms|Highland]\nOak|Ash\n"
                          "[Properties|TestWorld]\nPine|scale(1/2)\n[References]\n0x903|Ash|flags(0x800)\n"
                          "[Transforms]\n0x904 ~ Skyrim.esm|flags(0x20)\n0x905|flagsC(0x800)\n";
    const std::vector<SwapFile> files{{"Test_SWAP.ini", ini, SwapVersion::v35}};
    const auto scan = [&] {
        WorldScanOptions options;
        options.swapFiles = files;
        return WorldScan({esm}, 0x3c, {}, options).Finish({}, nullptr, true);
    };
    const auto first = scan();
    REQUIRE(first.instances.size() == 3);
    for (auto& r : first.instances) CHECK(r.baseFormId == 0x833);
    CHECK(first.instances.front().scale == 1.40f);
    CHECK(first.stats.swapped == 5);
    CHECK(first.stats.deleted == 1);
    CHECK(first.stats.disabled == 2);
    CHECK(first.stats.swapUnresolved == 0);
    const auto stamp = fs::last_write_time(ini);
    fs::last_write_time(ini, stamp + std::chrono::hours(1));
    CHECK(scan().loadOrderHash == first.loadOrderHash);
    std::ofstream(ini) << "[Forms]\nPine|Fir\n";
    fs::last_write_time(ini, stamp);
    CHECK(scan().loadOrderHash != first.loadOrderHash);
}

TEST_CASE("Season rules follow the game's switches, order and worldspace list", "[synthetic][seasons]") {
    const std::string settings = "\xef\xbb\xbf; comment\n[Winter]\nSkip Tree = true\nWorldspaces = Tamriel | RiftenWorld ; list\n"
                                 "Furniture = false\n[Autumn]\nWorldspaces = Tamriel\n";
    const auto find = [](std::string_view s) -> uint32_t { return s.size() == 2 ? uint32_t(s[0]) * 256 + s[1] : 0; };
    const auto kindOf = [](uint32_t id) {
        switch (id >> 8) {
        case 'S': return SeasonKind::Static;
        case 'T': return SeasonKind::Tree;
        case 'F': return SeasonKind::Furniture;
        case 'L': return SeasonKind::Land;
        default: return SeasonKind::Other;
        }
    };
    const auto swapped = [&](const SeasonSwaps& s, std::string_view from) {
        const auto id = s.Apply(find(from));
        return std::string{char(id >> 8), char(id)};
    };
    SeasonSwaps s("win", settings);
    s.Read("[Statics]\nS1|S2\nS1|S2\nS3|S4\n[Trees]\nT1|T2\n", true, find, kindOf);
    CHECK(s.rules == 2); // The repeated line counts once. Generated tree rules are switched off.
    CHECK(swapped(s, "T1") == "T1");
    s.Read("[statics]\nS1|S5\nS3|S3\nS6|T1\nS7|missing\nS8\n[Trees]\nT1|T3\n[Furniture]\nF1|F2\n[LandTextures]\nL1|L2\n", false, find, kindOf);
    CHECK(swapped(s, "S1") == "S5");
    CHECK(swapped(s, "S3") == "S3"); // A swap to itself cancels the generated one.
    CHECK(swapped(s, "S6") == "S6");
    CHECK(swapped(s, "T1") == "T3");
    CHECK(swapped(s, "F1") == "F1");
    CHECK(swapped(s, "L1") == "L2");
    CHECK(s.unresolved == 3);
    CHECK(s.InWorld("tamriel"));
    CHECK(s.InWorld("RiftenWorld"));
    CHECK_FALSE(s.InWorld("Falskaar"));
    CHECK_FALSE(SeasonSwaps("aut", settings).InWorld("RiftenWorld"));
    CHECK(SeasonSwaps::UsesGeneratedList(settings));
    CHECK_FALSE(SeasonSwaps::UsesGeneratedList("[Winter]\nIgnore auto generated WIN formswap = TRUE\n"));
    CHECK(SeasonSwaps{}.Empty());

    // Through the scanner: after Base Object Swapper, with a hidden shrub and a stale ID that names its master.
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    auto shrub = [](uint32_t id, std::string_view name, std::string_view file) {
        return record("TREE", id, 0, join({sub("EDID", zstr(name)), sub("MODL", zstr(file))}));
    };
    const auto cell = record("CELL", 0x810, 0, sub("XCLC", join({pod(0), pod(0), pod(0u)})));
    save(base, join({tes4(1, {}),
        top("TREE", join({shrub(0x830, "Shrub", "old.nif"), shrub(0x831, "Berry", "berry.nif"), shrub(0x832, "BerrySnow", "snow.nif"),
                          shrub(0x833, "Fern", "fern.nif"), shrub(0x834, "Gone", "blank.nif")})),
        top("WRLD", join({record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel"))),
            group(pod(0x3cu), 1, group(pod(0u), 4, group(pod(0u), 5,
                join({cell, children(0x810, 9, join({ref(0x900, 0, 0x830, 1, 2), ref(0x901, 0, 0x833, 3, 4)}))}))))}))}));
    save(patch, tes4(0, {"Skyrim.esm"}));
    std::ofstream(tmp.path / "A_SWAP.ini") << "[Forms]\nShrub|Berry\n";
    std::ofstream(tmp.path / "A_WIN.ini") << "[Trees]\n0x000831~Patch.esp|BerrySnow\nFern|Gone\n";
    std::ofstream(tmp.path / "settings.ini") << "[Winter]\nWorldspaces = Tamriel\n";
    std::ofstream(tmp.path / "elsewhere.ini") << "[Winter]\nWorldspaces = Falskaar\n";
    const std::vector<SwapFile> swaps{{"A_SWAP.ini", tmp.path / "A_SWAP.ini"}};
    SeasonFiles season{"win", {{"A_WIN.ini", tmp.path / "A_WIN.ini"}}, {}, tmp.path / "settings.ini"};
    const auto scan = [&](const SeasonFiles* f) {
        return ScanWorldspace({base, patch}, 0x3c, {}, nullptr, nullptr, nullptr, nullptr, false, false, nullptr, nullptr, false, swaps, f);
    };
    const auto plain = scan(nullptr), winter = scan(&season);
    REQUIRE(plain.instances.size() == 2);
    REQUIRE(winter.instances.size() == 1);
    CHECK(winter.instances[0].baseFormId == 0x832);
    CHECK(winter.meshes[winter.instances[0].meshIndex].path == "meshes\\snow.nif");
    CHECK(winter.stats.seasonSwapped == 1);
    CHECK(winter.stats.seasonHidden == 1);
    CHECK(winter.loadOrderHash != plain.loadOrderHash);
    // A real mount before PostLoad and DataLoaded must still apply the user's winter rules.
    fs::create_directories(tmp.path / "SKSE/Plugins");
    fs::create_directories(tmp.path / "Seasons");
    fs::copy_file(tmp.path / "A_WIN.ini", tmp.path / "Seasons/A_WIN.ini");
    std::ofstream(tmp.path / "SKSE/Plugins/po3_SeasonsOfSkyrim.dll") << "test";
    std::ofstream(tmp.path / "plugins.txt") << "*Patch.esp\n";
    Mo2Options options;
    options.gameData = options.pluginLists = tmp.path;
    options.season = "win";
    VirtualFileSystem first;
    const auto mounted = MountMo2Profile(first, options);
    CHECK(mounted.season.settings.empty());
    CHECK(mounted.seasonWarning.contains("MainFormSwap_WIN.ini"));
    CHECK(scan(&mounted.season).instances == winter.instances);
    std::ofstream(tmp.path / "Seasons/MainFormSwap_WIN.ini") << "[Trees]\n";
    VirtualFileSystem second;
    CHECK(MountMo2Profile(second, options).seasonWarning.empty());
    season.settings = tmp.path / "elsewhere.ini";
    CHECK(scan(&season).instances == plain.instances);
}
TEST_CASE("Winter gives snow to static objects without a winter version", "[synthetic][seasons]") {
    TempDir tmp;
    const auto file = tmp.path / "Skyrim.esm";
    const auto cell = record("CELL", 0x810, 0, sub("XCLC", join({pod(0), pod(0), pod(0u)})));
    const auto mato = [](uint32_t id, std::string_view name) {
        return record("MATO", id, 0, join({sub("EDID", zstr(name)), sub("DATA", join({pod(.5f), pod(.3f), pod(40.f), Blob(40)}))}));
    };
    const auto stat = [](uint32_t id, uint32_t flags, std::string_view model, uint32_t material, float angle, uint32_t snowed = 0) {
        return record("STAT", id, flags, join({sub("MODL", zstr(model)), sub("DNAM", join({pod(angle), pod(material), pod(snowed)}))}));
    };
    save(file, join({tes4(1, {}),
        top("MATO", join({mato(0x910, "SOS_WIN_SnowMaterialObjectMP"), mato(0x911, "MossMaterial"), mato(0x912, "SnowMaterialRock")})),
        top("STAT", join({stat(0x840, 0, "house.nif", 0, 0.f), stat(0x841, 0, "mossy.nif", 0x911, 60.f), stat(0x842, 0, "rock.nif", 0x912, 70.f),
                          stat(0x843, 0, "listed.nif", 0, 90.f), stat(0x844, 0x40, "tree.nif", 0, 90.f), stat(0x845, 0, "drift.nif", 0, 90.f, 1),
                          stat(0x846, 0, "swapped.nif", 0, 90.f), stat(0x847, 0, "winter.nif", 0, 90.f), stat(0x848, 0, "sky/a.nif", 0, 90.f)})),
        top("WRLD", join({record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel"))),
            group(pod(0x3cu), 1, group(pod(0u), 4, group(pod(0u), 5, join({cell, children(0x810, 9, join({
                ref(0x900, 0, 0x840, 1, 2), ref(0x901, 0, 0x841, 3, 4), ref(0x902, 0, 0x842, 5, 6), ref(0x903, 0, 0x843, 7, 8),
                ref(0x904, 0, 0x844, 9, 1), ref(0x905, 0, 0x845, 2, 3), ref(0x906, 0, 0x846, 4, 5), ref(0x908, 0, 0x848, 6, 7)}))}))))}))}));
    std::ofstream(tmp.path / "A_WIN.ini") << "[Statics]\n0x846~Skyrim.esm|0x847~Skyrim.esm\n";
    std::ofstream(tmp.path / "A_NOSNOW.ini") << "[Blacklist]\n0x843~Skyrim.esm\n";
    std::ofstream(tmp.path / "settings.ini") << "[Winter]\nWorldspaces = Tamriel\n[Autumn]\nWorldspaces = Tamriel\n";
    SeasonFiles season{"win", {{"A_WIN.ini", tmp.path / "A_WIN.ini"}}, {{"A_NOSNOW.ini", tmp.path / "A_NOSNOW.ini"}}, tmp.path / "settings.ini"};
    const auto snowed = [&] {
        std::map<uint32_t, float> out;
        for (const auto& s : ScanWorldspace({file}, 0x3c, {}, nullptr, nullptr, nullptr, nullptr, false, false, nullptr, nullptr, false, {}, &season).snow)
            out[s.baseFormId] = s.maxAngle;
        return out;
    };
    CHECK(snowed() == std::map<uint32_t, float>{{0x840, 90.f}, {0x841, 60.f}, {0x842, 70.f}});
    season.season = "aut";
    CHECK(snowed() == std::map<uint32_t, float>{{0x842, 70.f}});
}

namespace {
struct SeasonResult {
    ScannedWorldspace world;
    TerrainHeightfield terrain;
    ParentCatalog parents;
    EmittanceCatalog emittance;
    LandSurface land;

    ScanOutputs outputs() { return {nullptr, &terrain, &parents, nullptr, &emittance, &land}; }
};

void checkSeason(const SeasonResult& actual, const SeasonResult& expected) {
    const auto& a = actual.world;
    const auto& b = expected.world;
    CHECK(a.loadOrderHash == b.loadOrderHash);
    CHECK(a.worldspaceFormId == b.worldspaceFormId);
    CHECK(a.worldspaceEditorId == b.worldspaceEditorId);
    CHECK(a.instances == b.instances);
    CHECK(a.meshes == b.meshes);
    CHECK(a.snow == b.snow);
    CHECK(a.snowLod == b.snowLod);
    CHECK(a.snowMaterials == b.snowMaterials);
    CHECK(a.snowModel == b.snowModel);
    CHECK(a.plainSnowProjector == b.plainSnowProjector);
    CHECK(a.snowProjectorTint == b.snowProjectorTint);
    CHECK(a.terrainStatics == b.terrainStatics);
    CHECK(a.staticLights == b.staticLights);
    CHECK(a.houseCandidates == b.houseCandidates);
    CHECK(a.cityHouses == b.cityHouses);
    CHECK(a.alternateMeshes.empty());
    CHECK(b.alternateMeshes.empty());
    const auto base = [](const BaseModel& m) {
        return std::tie(m.formId, m.type, m.path, m.editorId, m.distantLod, m.directionalMaterial, m.consideredSnow,
                        m.maxAngle, m.recordFlags, m.customAppearance, m.winningSlot, m.alternateTextures);
    };
    REQUIRE(a.bases.size() == b.bases.size());
    for (size_t i = 0; i < a.bases.size(); ++i) {
        CAPTURE(i);
        CHECK(base(a.bases[i]) == base(b.bases[i]));
    }
    const auto counts = [](const ScanStats& s) {
        return std::tie(s.plugins, s.refsSeen, s.deleted, s.disabled, s.editorMarkers, s.active, s.uniqueNifs,
                        s.trees, s.statics, s.swapped, s.swapRules, s.swapUnresolved, s.seasonSwapped,
                        s.seasonHidden, s.seasonLand, s.seasonSnow, s.seasonRules, s.seasonUnresolved);
    };
    const auto links = [](const ParentLinkStats& s) {
        return std::tie(s.count, s.firstChild, s.firstParent, s.firstControl);
    };
    CHECK(counts(a.stats) == counts(b.stats));
    CHECK(links(a.stats.noncanonicalMarker) == links(b.stats.noncanonicalMarker));
    CHECK(links(a.stats.temporaryParent) == links(b.stats.temporaryParent));
    CHECK(actual.terrain == expected.terrain);
    CHECK(actual.parents == expected.parents);
    CHECK(actual.emittance == expected.emittance);
    CHECK(actual.land.tiles == expected.land.tiles);
    CHECK(actual.land.diffuse == expected.land.diffuse);
}
}

TEST_CASE("Seasonal grass resolves winning GNAM and byte LAND paint without surfaces or diffuse maps", "[synthetic][seasons]") {
    TempDir tmp;
    const std::vector<fs::path> files{tmp.path / "Skyrim.esm", tmp.path / "Patch.esp"};
    const auto land = record("LAND", 0x811, 0x40000, join({
        sub("VHGT", join({pod(9.f), Blob(33 * 33 + 3)})),
        sub("BTXT", join({pod(0x820u), {3, 0, 255, 255}})),
        sub("ATXT", join({pod(0x821u), {3, 0, 0, 0}})),
        sub("VTXT", join({pod(uint16_t(18)), Blob(2), pod(.603f)}))}));
    const auto grid = join({record("CELL", 0x810, 0, sub("XCLC", join({pod(-1), pod(2), pod(0u)}))),
                            children(0x810, 9, land)});
    save(files[0], join({tes4(1, {}),
        top("GRAS", record("GRAS", 0x830, 0, join({sub("MODL", zstr("GRASS/Test.NIF")), sub("DATA", Blob{36})}))),
        top("LTEX", join({record("LTEX", 0x820, 0, sub("EDID", zstr("Old"))),
                          record("LTEX", 0x821, 0, sub("EDID", zstr("DeepSnow")))})),
        top("WRLD", join({record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel"))),
            group(pod(0x3cu), 1, group(pod(0u), 4, group(pod(0u), 5, grid)))}))}));
    save(files[1], join({tes4(0, {"Skyrim.esm"}),
        top("LTEX", record("LTEX", 0x820, 0, join({sub("EDID", zstr("LTundra01NoGrass")), sub("GNAM", pod(0x830u))})))}));
    const auto ini = tmp.path / "settings.ini";
    const SeasonFiles winter{"win", {{"A_WIN.ini", tmp.path / "A_WIN.ini"}}, {}, ini};
    std::ofstream(tmp.path / "A_WIN.ini") << "[LandTextures]\nLTundra01NoGrass|DeepSnow\n";
    std::ofstream(ini) << "[Winter]\nGrass = true\n";
    SeasonalGrass grass;
    WorldScanOptions options;
    options.seasonalGrass = &grass;
    options.seasons = true;
    WorldScan scan(files, 0x3c, {}, options);
    const auto result = scan.Finish(options, &winter);
    REQUIRE(grass.Active());
    CHECK(grass.inputs == result.loadOrderHash);
    CHECK(grass.swaps.at(0x820) == 0x821);
    CHECK(grass.land->grasses.at(0x820) == std::vector<uint32_t>{0x830});
    CHECK(grass.land->grasses.at(0x821).empty());
    CHECK(grass.land->models.at(0x830).path == "meshes\\grass\\test.nif");
    CHECK(grass.land->models.at(0x830).density == 36);
    const auto& q = grass.land->tiles.at({-1, 2})->at(3);
    CHECK(q.layers[0] == 0x820);
    CHECK(q.layers[1] == 0x821);
    CHECK(q.paint[1].at(18) == 154);
    std::ofstream(ini) << "[Winter]\nGrass = false\n";
    const auto off = scan.Finish(options, &winter, true);
    CHECK(off.loadOrderHash != result.loadOrderHash);
    CHECK_FALSE(grass.Active());
}

TEST_CASE("WorldScan finishes independent seasons in either order and concurrently", "[synthetic][seasons]") {
    TempDir tmp;
    const std::vector<fs::path> files{tmp.path / "Skyrim.esm", tmp.path / "Patch.esp"};
    const auto tree = [](uint32_t id, std::string_view name, std::string_view path) {
        return record("TREE", id, 0, join({sub("EDID", zstr(name)), sub("MODL", zstr(path))}));
    };
    const auto land = record("LAND", 0x811, 0x40000, join({
        sub("VHGT", join({pod(9.f), Blob(33 * 33 + 3)})), sub("BTXT", join({pod(0x820u), {1, 0, 255, 255}}))}));
    const auto grid = join({record("CELL", 0x810, 0, sub("XCLC", join({pod(0), pod(0), pod(0u)}))),
        children(0x810, 9, join({land, ref(0x900, 0, 0x830, 1, 2, sub("XESP", join({pod(0x910u), Blob(4)}))),
            ref(0x901, 0x8000, 0x840, 3, 4), ref(0x902, 0, 0x840, 5, 6, sub("XEMI", pod(0x850u))),
            ref(0x903, 0, 0x850, 7, 8)}))});
    const auto persistent = join({record("CELL", 0x812, 0x400, {}), children(0x812, 8, ref(0x910, 0x400, 0x3b, 1, 2))});
    save(files[0], join({tes4(1, {}),
        top("TREE", join({tree(0x830, "Shrub", "shrub.nif"), tree(0x831, "Berry", "berry.nif"),
                          tree(0x832, "BerrySnow", "snow.nif"), tree(0x833, "BerryRed", "red.nif")})),
        top("MATO", record("MATO", 0x860, 0, join({sub("EDID", zstr("SOS_WIN_SnowMaterialObjectMP")),
            sub("DATA", join({pod(.5f), pod(.3f), pod(40.f), Blob(40)}))}))),
        top("STAT", join({record("STAT", 0x3b, 0x800000, {}),
                          record("STAT", 0x840, 0x8000, sub("MODL", zstr("Landscape\\rock.nif")))})),
        top("LIGH", record("LIGH", 0x850, 0, join({sub("DATA", join({Blob(4), pod(512u), {120, 80, 30, 0}, Blob(36)})),
                                                   sub("FNAM", pod(1.f))}))),
        top("LTEX", join({record("LTEX", 0x820, 0, join({sub("EDID", zstr("Soil")), sub("TNAM", pod(0x822u))})),
                          record("LTEX", 0x821, 0, join({sub("EDID", zstr("Frost")), sub("TNAM", pod(0x823u))}))})),
        top("TXST", record("TXST", 0x822, 0, sub("TX00", zstr("Landscape\\soil.dds")))),
        top("WRLD", join({record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel"))),
            group(pod(0x3cu), 1, join({persistent, group(pod(0u), 4, group(pod(0u), 5, grid))}))}))}));
    save(files[1], join({tes4(0, {"Skyrim.esm"}),
        top("TXST", record("TXST", 0x823, 0, sub("TX00", zstr("Landscape\\frost.dds"))))}));
    const auto settings = tmp.path / "settings.ini";
    std::ofstream(settings) << "[Winter]\nWorldspaces = Tamriel\n[Autumn]\nWorldspaces = Tamriel\n";
    std::ofstream(tmp.path / "A_SWAP.ini") << "[Forms]\nShrub|Berry\n";
    std::ofstream(tmp.path / "A_WIN.ini") << "[Trees]\n0x831~Patch.esp|BerrySnow\n[LandTextures]\nSoil|Frost\n";
    std::ofstream(tmp.path / "A_AUT.ini") << "[Trees]\nBerry|BerryRed\n";
    const std::vector<SwapFile> swaps{{"A_SWAP.ini", tmp.path / "A_SWAP.ini"}};
    const SeasonFiles winter{"win", {{"A_WIN.ini", tmp.path / "A_WIN.ini"}}, {}, settings};
    const SeasonFiles autumn{"aut", {{"A_AUT.ini", tmp.path / "A_AUT.ini"}}, {}, settings};
    const std::array<const SeasonFiles*, 3> seasons{nullptr, &winter, &autumn};
    std::array<SeasonResult, 3> expected;
    for (size_t i = 0; i < seasons.size(); ++i) {
        auto& e = expected[i];
        e.world = ScanWorldspace(files, 0x3c, {}, nullptr, &e.terrain, &e.parents, nullptr, true, true,
                                 &e.emittance, &e.land, true, swaps, seasons[i]);
    }
    REQUIRE(expected[0].parents.parents.size() == 1);
    REQUIRE(expected[0].emittance.assignments.size() == 1);
    REQUIRE_FALSE(expected[0].terrain.samples.empty());
    REQUIRE(expected[0].world.terrainStatics.size() == 1);
    REQUIRE(expected[0].world.staticLights.size() == 1);
    REQUIRE(expected[1].world.stats.seasonLand == 1);
    REQUIRE(expected[1].world.snow.size() == 1);
    REQUIRE(expected[1].world.instances.at(0).baseFormId == 0x832);
    REQUIRE(expected[2].world.instances.at(0).baseFormId == 0x833);

    SeasonResult requested;
    WorldScanOptions options;
    static_cast<ScanOutputs&>(options) = requested.outputs();
    options.landscapeTextures = options.collectTerrainStatics = options.collectStaticLights = options.seasons = true;
    options.swapFiles = swaps;
    WorldScan scan(files, 0x3c, {}, options);
    // Only the season and swap files should be needed once the plugins have been parsed.
    for (const auto& file : files) fs::rename(file, file.string() + ".moved");
    const auto finish = [&](size_t i, bool last = false) {
        SeasonResult result;
        result.world = scan.Finish(result.outputs(), seasons[i], last);
        return result;
    };
    for (auto i : {0u, 1u, 2u, 2u, 1u, 0u}) {
        CAPTURE(i);
        checkSeason(finish(i), expected[i]);
    }
    // Start the finishes together, each with its own outputs. Keep Catch assertions on this thread.
    std::barrier<> start(3);
    std::array<std::future<SeasonResult>, 3> results;
    for (size_t i = 0; i < results.size(); ++i)
        results[i] = std::async(std::launch::async, [&, i] {
            start.arrive_and_wait();
            return finish(i);
        });
    for (size_t i = 0; i < results.size(); ++i) {
        CAPTURE(i);
        checkSeason(results[i].get(), expected[i]);
    }
    checkSeason(finish(1, true), expected[1]);
}

TEST_CASE("Compressed records unpacked ahead of the parser read like plain ones", "[synthetic][scan]") {
    TempDir tmp;
    const std::vector<fs::path> files{tmp.path / "Skyrim.esm", tmp.path / "Omitted.esp", tmp.path / "Patch.esp"};
    // Larger than what is read in one go.
    const auto unused = top("QUST", Blob(size_t(34) << 20, 0x5a));
    const auto damaged = [](uint32_t id, uint32_t flags) {
        return join({textBytes("REFR"), pod(20u), pod(flags | 0x40000u), pod(id), Blob(8), pod(100u), Blob(16, 0xee)});
    };
    const auto write = [&](uint32_t packed, const Blob& more = {}) {
        // Some of each kind, so that plain records lie between the others.
        const auto flags = [&](uint32_t i) { return i % 3 ? packed : 0u; };
        Blob trees, markers, placed, moved;
        for (uint32_t i = 0; i < 300; ++i)
            trees.append_range(record("TREE", 0x1000 + i, flags(i), join({sub("EDID", zstr(std::format("Tree{}", i))),
                sub("MODL", zstr(std::format("Landscape\\tree{}.nif", i)))})));
        for (uint32_t i = 0; i < 50; ++i) markers.append_range(ref(0x2000 + i, 0x400 | flags(i), 0x3b, 1, 2));
        for (uint32_t i = 0; i < 4000; ++i)
            placed.append_range(ref(0x3000 + i, flags(i), 0x1000 + i % 300, float(i % 64) * 60, float(i / 64) * 60,
                                    i % 5 ? Blob{} : sub("XESP", join({pod(0x2000 + i % 50), pod(i % 2)}))));
        for (uint32_t i = 0; i < 1000; ++i) moved.append_range(ref(0x3000 + i * 3, flags(i), 0x1000 + i % 7, 9, float(i)));
        placed.append_range(more);
        const auto cell = record("CELL", 0x820, packed, sub("XCLC", join({pod(0), pod(0), Blob(4)})));
        // The parser never looks at a temporary object of an interior, so a damaged one does not matter.
        save(files[0], join({tes4(1, {}), top("STAT", record("STAT", 0x3b, 0x800000, {})), unused, top("TREE", trees),
            top("CELL", join({record("CELL", 0x81b, packed, sub("EDID", zstr("Room"))), children(0x81b, 8, markers),
                              children(0x81b, 9, damaged(0x9000, 0))})),
            wrld({}, join({cell, children(0x820, 9, placed)}))}));
        save(files[1], join({tes4(0, {"Skyrim.esm"}), wrld({}, children(0x820, 9, damaged(0x3001, 0)))}));
        save(files[2], join({tes4(0, {"Skyrim.esm"}), wrld({}, children(0x820, 9, moved))}));
    };
    const std::array<std::string, 1> omit{"omitted.esp"};
    const auto hash = [&] {
        uint64_t h = 0;
        for (const auto& file : files) {
            const auto name = NormalizeVirtualPath(file.filename().string());
            std::ifstream in(file, std::ios::binary);
            const std::string bytes(std::istreambuf_iterator<char>(in), {});
            h = XXH64(name.data(), name.size(), h);
            h = XXH64(bytes.data(), bytes.size(), h);
            if (name == omit[0]) h = XXH64("OMIT", 4, h);
        }
        return h;
    };
    write(0);
    ParentCatalog plainParents, parents;
    const auto plain = ScanWorldspace(files, 0x3c, omit, nullptr, nullptr, &plainParents);
    CHECK(plain.loadOrderHash == hash());
    REQUIRE(plain.instances.size() > 3000);
    REQUIRE_FALSE(plainParents.parents.empty());
    write(0x40000);
    const auto expected = hash();
    for (int round = 0; round < 8; ++round) {
        auto scan = ScanWorldspace(files, 0x3c, omit, nullptr, nullptr, &parents);
        REQUIRE(scan.loadOrderHash == expected);
        for (auto& i : scan.instances) i.flags &= ~0x40000u;
        auto reference = plain.instances;
        for (auto& i : reference) i.flags &= ~0x40000u;
        REQUIRE((scan.instances == reference));
        REQUIRE((scan.meshes == plain.meshes));
        REQUIRE((parents.parents == plainParents.parents));
    }
    auto expectError = [](auto&& fn, const std::string& pluginPath, std::string_view tagForm, std::string_view detail) {
        try {
            fn();
            FAIL("Expected runtime_error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            INFO(msg);
            CHECK(msg.starts_with(pluginPath + ": "));
            CHECK(msg.contains(tagForm));
            CHECK(msg.contains(detail));
        }
    };
    expectError([&] { ScanWorldspace(files, 0x3c); }, files[1].string(), "REFR 00003001: ", "Invalid compressed record");
    write(0x40000, damaged(0x9001, 0));
    expectError([&] { ScanWorldspace(files, 0x3c, omit); }, files[0].string(), "REFR 00009001: ", "Invalid compressed record");
}

TEST_CASE("Compressed records tolerate trailing padding bytes and report exact record identity on errors", "[synthetic][scan]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm";
    auto rawRecord = [](std::string_view type, uint32_t id, uint32_t flags, const Blob& payload) {
        return join({textBytes(type), pod(uint32_t(payload.size())), pod(flags), pod(id), Blob(4),
                     pod(uint16_t(44)), Blob(2), payload});
    };
    auto paddedCompressed = [&](std::string_view type, uint32_t id, const Blob& body, const Blob& pad) {
        return rawRecord(type, id, 0x40000u, join({pod(uint32_t(body.size())), deflate(body), pad}));
    };
    const Blob treeBody = sub("MODL", zstr("Landscape\\pine.nif"));
    const Blob refBody = join({sub("NAME", pod(0x830u)),
                               sub("DATA", join({pod(12.f), pod(34.f), pod(5.f), pod(0.f), pod(0.f), pod(0.f)}))});
    const Blob landBody = sub("VHGT", join({pod(4.f), Blob(33 * 33 + 3, 0)}));
    const Blob cell = record("CELL", 0x820, 0x40000u, sub("XCLC", join({pod(0), pod(0), Blob(4)})));
    const Blob trailingPad{0x00, 0x00, 0xaa, 0x55};
    save(base, join({tes4(1, {}),
        top("TREE", paddedCompressed("TREE", 0x830, treeBody, trailingPad)),
        wrld({}, join({cell,
                       children(0x820, 9, join({paddedCompressed("REFR", 0x840, refBody, trailingPad),
                                                paddedCompressed("LAND", 0x802, landBody, trailingPad)}))}))}));
    TerrainHeightfield terrain;
    const auto scan = ScanWorldspace({base}, 0x3c, {}, nullptr, &terrain);
    REQUIRE(scan.instances.size() == 1);
    CHECK(scan.instances[0].formId == 0x840u);
    REQUIRE(terrain.samples.size() == 17 * 17);
    CHECK(terrain.samples[0] == 32768 + 4 * 4);

    auto expectError = [](auto&& fn, const std::string& pluginPath, std::string_view tagForm, std::string_view detail) {
        try {
            fn();
            FAIL("Expected runtime_error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            INFO(msg);
            CHECK(msg.starts_with(pluginPath + ": "));
            CHECK(msg.contains(tagForm));
            CHECK(msg.contains(detail));
        }
    };

    // Corrupt compressed LAND must identify LAND + FormID in settleLands().
    const Blob badLand = rawRecord("LAND", 0x802, 0x40000u, join({pod(100u), Blob(16, 0xee)}));
    save(base, join({tes4(1, {}), wrld({}, join({cell, children(0x820, 9, badLand)}))}));
    TerrainHeightfield badTerrain;
    expectError([&] { ScanWorldspace({base}, 0x3c, {}, nullptr, &badTerrain); },
                base.string(), "LAND 00000802: ", "Invalid compressed record");

    // Truncated (< 4 byte) compressed REFR must identify REFR + FormID.
    const Blob shortRef = rawRecord("REFR", 0x9002, 0x40000u, Blob{1, 2});
    save(base, join({tes4(1, {}), wrld({}, join({cell, children(0x820, 9, shortRef)}))}));
    expectError([&] { ScanWorldspace({base}, 0x3c); },
                base.string(), "REFR 00009002: ", "Truncated compressed record");

    // Corrupt compressed WRLD must identify WRLD + FormID in EnumerateWorldspaces().
    const Blob badWrld = top("WRLD", rawRecord("WRLD", 0x888, 0x40000u, join({pod(64u), Blob(12, 0xdd)})));
    save(base, join({tes4(1, {}), badWrld}));
    expectError([&] { EnumerateWorldspaces({base}); },
                base.string(), "WRLD 00000888: ", "Invalid compressed record");
}

TEST_CASE("WorldScan reports the missing plugin in load order", "[synthetic][seasons]") {
    TempDir tmp;
    const std::vector<fs::path> files{tmp.path / "Base.esm", tmp.path / "Missing.esp", tmp.path / "Later.esp"};
    save(files.front(), tes4(1, {}));
    save(files.back(), tes4(0, {"Base.esm"}));
    const auto message = files[1].string() + ": Missing file or TES4 header";
    CHECK_THROWS_WITH(WorldScan(files, 0x3c, {}, {}), message);
    CHECK_THROWS_WITH(ScanWorldspace(files), message);
}

TEST_CASE("LAND honors winning forms, cell coordinates and signed row deltas", "[synthetic][terrain]") {
    TempDir tmp;
    const auto first = tmp.path / "First.esm", base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    save(first, tes4(1, {}));
    auto page = [](float offset) {
        Blob delta(33 * 33 + 3);
        delta[0] = 1;
        delta[1] = 3;
        delta[2] = 0xff;
        delta[33] = 0xfe;
        delta[66] = 1;
        delta[67] = 2;
        return sub("VHGT", join({pod(offset), delta}));
    };
    auto cell = [](int32_t x, int32_t y, uint32_t flags = 0) {
        return record("CELL", 0x801, flags, sub("XCLC", join({pod(x), pod(y), Blob(4)})));
    };
    auto land = [](Blob b, uint32_t flags = 0x40000) {
        return children(0x801, 9, record("LAND", 0x802, flags, b));
    };
    save(base, join({tes4(1, {}), wrld({}, join({cell(-3, 1), land(page(-100.f))}))}));
    const auto master = tes4(0, {"Skyrim.esm"});
    auto savePatch = [&](Blob data) { save(patch, join({master, wrld({}, data)})); };
    savePatch(join({cell(-2, 7), land(page(-10.f))}));
    TerrainHeightfield t;
    const std::vector<fs::path> plugins{first, base, patch};
    const uint32_t world = 0x0100003c;
    auto scan = [&]() { return ScanWorldspace(plugins, world, {}, nullptr, &t); };
    const auto w = scan();
    CHECK(w.loadOrderHash == ScanWorldspace(plugins, world).loadOrderHash);
    REQUIRE(t.samples.size() == 17 * 17);
    CHECK(t.originX == -8192);
    CHECK(t.originY == 28672);
    CHECK(t.width == 17);
    CHECK(t.height == 17);
    CHECK(t.samples[0] == 32768 - 9 * 4);
    CHECK(t.samples[1] == 32768 - 7 * 4);
    CHECK(t.samples[17] == 32768 - 10 * 4);
    CHECK(t.samples[18] == 32768 - 8 * 4);
    const std::vector<std::string> omitted{"patch.esp"};
    ScanWorldspace(plugins, world, omitted, nullptr, &t);
    REQUIRE(t.samples.size() == 17 * 17);
    CHECK(t.originX == -12288);
    CHECK(t.samples.front() == 32768 - 99 * 4);
    for (auto b : {land({}, 0x20), land({}, 0), land(sub("VHGT", Blob(16))), land(page(1e9f)),
                   land(join({page(0), page(1)})), cell(1, 8, 0x20), cell(1, 8, 0x400), cell(INT32_MAX, 0)}) {
        savePatch(b);
        scan();
        CHECK(t.samples.empty());
    }
    savePatch(join({record("CELL", 0x01000805, 0, sub("XCLC", join({pod(-1), pod(1)}))),
                    children(0x01000805, 9, record("LAND", 0x01000806, 0, page(20.f)))}));
    scan();
    REQUIRE(t.width == 49);
    REQUIRE(t.samples.size() == 49 * 17);
    CHECK(t.samples[17] == 0);
    CHECK(t.samples[32] == 32768 + 21 * 4);
    ScanWorldspace(plugins, 0, {}, nullptr, &t);
    CHECK(t.samples.empty());
}

TEST_CASE("Full LAND pages keep odd samples, quadrant paint and winning diffuse sources", "[synthetic][terrain][land-surface]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    auto tx = [](uint32_t id, const std::string& name) {
        return record("TXST", id, 0, sub("TX00", zstr("Landscape\\" + name + ".dds")));
    };
    auto lt = [](uint32_t id, uint32_t txst) {
        return record("LTEX", id, 0, sub("TNAM", pod(txst)));
    };
    auto cell = [](uint32_t id, int x) {
        return record("CELL", id, 0, sub("XCLC", join({pod(int32_t(x)), pod(int32_t(1))})));
    };
    auto land = [](uint32_t cellId, float height, uint16_t vertex) {
        Blob deltas(33 * 33 + 3), colors(33 * 33 * 3, 255), normals(33 * 33 * 3);
        deltas[1] = 3;
        deltas[33] = 0xff;
        colors[3] = 174;
        normals[3] = 0xf0;
        normals[5] = 126;
        return children(cellId, 9, record("LAND", cellId + 1, 0x40000, join({
            sub("VNML", normals), sub("VHGT", join({pod(height), deltas})), sub("VCLR", colors),
            sub("BTXT", join({pod(0x810u), Blob{1, 0, 0xff, 0xff}})),
            sub("ATXT", join({pod(0x811u), Blob{1, 0, 0, 0}})),
            sub("VTXT", join({pod(vertex), Blob(2), pod(0.25f)}))})));
    };
    save(base, join({tes4(1, {}), top("TXST", join({tx(0x820, "Base"), tx(0x821, "Old")})),
                     top("LTEX", join({lt(0x810, 0x820), lt(0x811, 0x821)})),
                     wrld({}, join({cell(0x801, -1), land(0x801, 1.f, 34), cell(0x803, 0), land(0x803, 9.f, 0)}))}));
    const auto masters = tes4(0, {"Skyrim.esm"});
    save(patch, join({masters, top("TXST", tx(0x821, "Overlay"))}));
    LandSurface surface;
    TerrainHeightfield horizon;
    auto scan = [&] {
        return ScanWorldspace({base, patch}, 60, {}, nullptr, &horizon, nullptr, nullptr, false, false,
                              nullptr, &surface);
    };
    const auto order = scan().loadOrderHash;
    REQUIRE(surface.tiles.size() == 2);
    const auto& first = surface.tiles.at({-1, 1});
    CHECK(first.samples[1].height == 32768 + 16);
    CHECK(first.samples[33].height == 32768);
    CHECK(first.samples[32].height == 32768 + 36);
    CHECK(first.samples[32].height == horizon.samples.at(16));
    CHECK(first.samples[1].color[0] == 174);
    CHECK(first.samples[1].normal[0] == -16);
    CHECK(first.quads[1].weights[34][1] == 64);
    CHECK(surface.diffuse.at(0x811) == "textures\\landscape\\overlay.dds");
    const auto file = tmp.path / "world.land";
    const std::vector<std::string> paths{"", surface.diffuse.at(0x811), surface.diffuse.at(0x810)};
    Blob pixels(64, 1);
    const LandAtlasData atlas{paths, pixels};
    REQUIRE(SaveLandSurface(file, surface, atlas, 60, order) == 2);
    const auto pages = LoadLandSurface(file, atlas, 60, order);
    LandTile decoded;
    CHECK_FALSE(pages.Decode({1, 1}, decoded));
    REQUIRE(pages.Decode({-1, 1}, decoded));
    CHECK(decoded.samples == first.samples);
    CHECK(decoded.quads[1].layers[0] == 2);
    CHECK(decoded.quads[1].layers[1] == 1);
    CHECK(decoded.quads[1].weights[34][0] == 191);
    CHECK(decoded.quads[1].weights[34][1] == 64);
    CHECK(decoded.quads[1].weights[33][0] == 255);
    CHECK(decoded.quads[0].layers[0] == 0);
    CHECK_THROWS(LoadLandSurface(file, atlas, 61, order));
    CHECK_THROWS(LoadLandSurface(file, atlas, 60, order + 1));
    pixels.front() = 2;
    CHECK_THROWS(LoadLandSurface(file, atlas, 60, order));
    pixels.front() = 1;
    // A plausible replacement coordinate is structurally valid but must
    // fail the checksum before a tile can move to the wrong part of the map.
    {
        std::fstream bytes(file, std::ios::in | std::ios::out | std::ios::binary);
        const int32_t moved = -2;
        bytes.seekp(32).write(reinterpret_cast<const char*>(&moved), sizeof(moved));
        REQUIRE(bytes.good());
    }
    CHECK_THROWS(LoadLandSurface(file, atlas, 60, order));
    REQUIRE(SaveLandSurface(file, surface, atlas, 60, order) == 2);
    fs::resize_file(file, fs::file_size(file) - 1);
    CHECK_THROWS(LoadLandSurface(file, atlas, 60, order));
    // An invalid VTXT must not index beyond the paint grid or affect VHGT.
    save(patch, join({masters, wrld({}, land(0x801, 3.f, 289))}));
    scan();
    CHECK(surface.tiles.at({-1, 1}).quads[1].layers[0] == 0);
    CHECK(horizon.samples.at(0) == 32768 + 12);
    // The geometry cache must retain this cell even with unusable paint.
    const auto dag = BuildVirtualTerrain(surface, 60, order);
    REQUIRE(dag.pages.size() == 2);
    CHECK(dag.pages.front().samples[1] == surface.tiles.at({-1, 1}).samples[1]);
    CHECK(dag.pages.front().samples[32] == dag.pages.back().samples[0]);
    save(patch, join({masters, top("LTEX", record("LTEX", 0x810, 0x20, {}))}));
    scan();
    CHECK_FALSE(surface.diffuse.contains(0x810));
    CHECK_THROWS(SaveLandSurface(file, surface, atlas, 60, order));
}

TEST_CASE("Virtual terrain resolves winning landscape normals and water without changing LAND", "[synthetic][virtual-terrain]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Paint.esp";
    const auto tx = [](const std::string& name) {
        return top("TXST", record("TXST", 0x810, 0, join({sub("TX00", zstr("Landscape\\Rock.dds")),
                                                         sub("TX01", zstr(name))})));
    };
    const auto cell = [](uint32_t id, int x, uint8_t flags, float water) {
        return record("CELL", id, 0, join({sub("XCLC", join({pod(x), pod(-1)})),
                                          sub("DATA", Blob{flags, 0}), sub("XCLW", pod(water))}));
    };
    const auto land = [](uint32_t id, float baseHeight = 1.f) {
        return children(id, 9, record("LAND", id + 1, 0, join({
            sub("VHGT", join({pod(baseHeight), Blob(33 * 33 + 3)})),
            sub("BTXT", join({pod(0x811u), Blob{0, 0, 0xff, 0xff}}))})));
    };
    const auto world = [](const Blob& records, uint8_t flags = 0) {
        return top("WRLD", join({record("WRLD", 60, 0, join({sub("DNAM", join({pod(-1.f),pod(-14000.f)})),
            sub("NAM4", pod(-13000.f)), sub("DATA", Blob{flags})})),
            group(pod(60u), 1, group(pod(0u), 4, group(pod(0u), 5, records)))}));
    };
    save(base, join({tes4(1, {}), tx("Landscape\\Old_n.dds"),
        top("LTEX", record("LTEX", 0x811, 0, sub("TNAM", pod(0x810u)))),
        world(join({cell(0x820, 0, 2, 125.f), land(0x820),
                    cell(0x822, 1, 2, -2147483648.f), land(0x822, 3.f),
                    cell(0x824, 2, 10, 50.f), land(0x824),
                    cell(0x826, 3, 0, 60.f), land(0x826)}))}));
    const auto masters = tes4(0, {"Skyrim.esm"});
    save(patch, join({masters, tx("Landscape/Rock_n.DDS"), world(cell(0x820, 0, 2, -22.f))}));
    LandSurface surface;
    const auto scan = [&](bool enabled) {
        WorldScanOptions options{};
        options.landSurface = &surface;
        options.landMaterials = enabled;
        WorldScan inputs({base, patch}, 60, {}, options);
        return inputs.Finish(options, nullptr, true).loadOrderHash;
    };
    const auto order = scan(false);
    CHECK_FALSE(surface.materials);
    const auto original = surface.tiles;
    CHECK(scan(true) == order);
    CHECK(surface.tiles == original);
    REQUIRE(surface.materials);
    REQUIRE(surface.materials->nativeEdges.size() == 2);
    const auto& edges = surface.materials->nativeEdges;
    CHECK(edges.at({0, -1}).size() == 33);
    CHECK(edges.at({0, -1}).at(32) == 32768 + 4);
    CHECK(edges.at({1, -1}).at(32 + 16 * 33) == 32768 + 12);
    CHECK(surface.tiles.at({0, -1}).samples[32].height == 32768 + 12);
    REQUIRE(surface.materials->water.size() == 2);
    CHECK(surface.materials->water.at({0, -1}) == -22.f);
    CHECK(surface.materials->water.at({1, -1}) == -14000.f);
    CHECK(surface.materials->normal.at(0x811) == "textures\\landscape\\rock_n.dds");
    save(patch, join({masters, tx("..\\Bad.dds"), world({}, 8)}));
    scan(true);
    CHECK(surface.materials->normal.empty());
    CHECK(surface.materials->water.empty());
    CHECK(surface.diffuse.at(0x811) == "textures\\landscape\\rock.dds");
    save(patch, join({masters, top("TXST", record("TXST", 0x810, 0x20, {}))}));
    scan(true);
    CHECK(surface.materials->normal.empty());
    CHECK(surface.diffuse.empty());
    CHECK(surface.materials->water.at({0, -1}) == 125.f);
}

TEST_CASE("WRLD defaults require an exposed height and whole-cell bounds from the winning record",
          "[synthetic][virtual-terrain]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Realm.esp";
    const auto props = [](float z, float water, float x, uint8_t flags) {
        return join({sub("DNAM", join({pod(z), pod(water)})),
                     sub("NAM0", join({pod(x), pod(-51.f * 4096)})),
                     sub("NAM9", join({pod(80.f * 4096), pod(52.f * 4096)})), sub("DATA", Blob{flags})});
    };
    const auto data = props(0, -10000, -52.f * 4096, 0);
    const auto cell = record("CELL", 0x820, 0, sub("XCLC", join({pod(-42), pod(3)})));
    const auto land = children(0x820, 9, record("LAND", 0x821, 0, sub("VHGT", join({pod(6.f), Blob(33 * 33 + 3)}))));
    save(base, join({tes4(1, {}), top("WRLD", join({record("WRLD", 60, 0, data),
        group(pod(60u), 1, group(pod(0u), 4, group(pod(0u), 5, join({cell, land}))))}))}));
    const auto scan = [&](const Blob& fields, bool terrain = true) {
        save(patch, join({tes4(0, {"Skyrim.esm"}), top("WRLD", record("WRLD", 60, 0, fields))}));
        LandSurface result;
        WorldScanOptions options{};
        options.landSurface = &result;
        options.landMaterials = terrain;
        WorldScan inputs({base, patch}, 60, {}, options);
        (void)inputs.Finish(options, nullptr, true);
        return result;
    };
    const auto authored = scan(data, false);
    REQUIRE_FALSE(authored.materials);
    REQUIRE(authored.tiles.size() == 1);
    const auto realm = scan(data);
    REQUIRE(realm.tiles == authored.tiles);
    REQUIRE(realm.materials);
    REQUIRE(realm.materials->defaults);
    CHECK(realm.materials->defaults->height == 32768);
    const auto domain = TerrainDefaults(realm);
    REQUIRE(domain);
    CHECK((domain->begin == LandCoord{-52, -19}));
    CHECK((domain->end == LandCoord{-20, 13}));
    CHECK(domain->Size() == 1024);

    // A later override that omits or invalidates one field cannot reuse
    // the other half of an earlier WRLD record.
    for (const auto& overrideData : {sub("NAM4", pod(-10000.f)), props(-10000, -10000, -52.f * 4096, 0),
            props(-27000, -14000, -52.f * 4096, 0), props(0, -10000, -52.f * 4096 + 1, 0),
            props(0, -10000, -52.f * 4096, 8), join({data, sub("PNAM", pod(uint16_t{1}))})}) {
        const auto sparse = scan(overrideData);
        REQUIRE(sparse.materials);
        CHECK_FALSE(sparse.materials->defaults);
        CHECK(sparse.tiles == authored.tiles);
    }
}

TEST_CASE("Virtual terrain conserves the sparse LAND domain and rejects invalid hierarchies", "[synthetic][virtual-terrain]") {
    TempDir tmp;
    const auto file = tmp.path / "world.svt";
    LandSurface land;
    CHECK_THROWS(BuildVirtualTerrain(land, 60, 9));
    for (int y = -5; y < 6; ++y) for (int x = -5; x < 6; ++x) {
        if (x == 2 && y == 1) continue;
        auto& tile = land.tiles[{x, y}];
        for (auto& s : tile.samples) {
            s.height = 32768;
            s.normal = {0, 0, 127};
            s.color = {uint8_t(125 + x), uint8_t(125 + y), 255};
        }
    }
    land.tiles.at({0, 0}).samples[34].height = 65000;
    auto& extreme = land.tiles.at({-1, 1}).samples;
    extreme[84] = {1, {-128, 0, 127}, {0, 255, 0}};
    extreme[85] = {65535, {127, -128, 0}, {255, 0, 255}};
    extreme[86] = {32767, {0, 127, -128}, {128, 127, 0}};
    auto dag = BuildVirtualTerrain(land, 60, 9);
    REQUIRE(dag.pages.size() == 120);
    REQUIRE(dag.clusters.size() > dag.pages.size() * 4);
    CHECK(std::ranges::count_if(dag.clusters, [](const auto& n) { return (n.flags & 255) == 1; }) == 480);
    CHECK(std::ranges::count_if(dag.clusters, [](const auto& n) { return n.heights >> 16 == 65000; }) >= 2);
    CHECK_THROWS(BuildVirtualTerrain(land, 0, 9));
    SaveVirtualTerrain(file, dag);
    CHECK((LoadVirtualTerrain(file, 60, 9) == dag));
    CHECK_THROWS(LoadVirtualTerrain(file, 60, 10));
    CHECK_THROWS(LoadVirtualTerrain(file, 61, 9));
    CHECK_THROWS(LoadVirtualTerrain(file, 0, 9));
    // Check the topology even on a valid payload hash.
    dag.clusters[0].origin ^= 16;
    SaveVirtualTerrain(file, dag);
    CHECK_THROWS(LoadVirtualTerrain(file));
    dag.clusters[0].origin ^= 16;
    dag.pages[0].samples[32].color[1] ^= 128;
    SaveVirtualTerrain(file, dag);
    CHECK_THROWS(LoadVirtualTerrain(file));
    dag.pages[0].samples[32].color[1] ^= 128;
    SaveVirtualTerrain(file, dag);
    std::ofstream(file, std::ios::app | std::ios::binary).put('x');
    CHECK_THROWS(LoadVirtualTerrain(file));
    fs::resize_file(file, fs::file_size(file) - 2);
    CHECK_THROWS(LoadVirtualTerrain(file));
    land.tiles.at({0, 0}).samples[0].height += 1;
    CHECK_THROWS(BuildVirtualTerrain(land, 60, 9));
    land.tiles.at({0, 0}).samples[0].height = 32768;
    land.tiles.at({0, 0}).samples[1].height = 0;
    CHECK_THROWS(BuildVirtualTerrain(land, 60, 9));
}

TEST_CASE("Stock Tamriel has full resolution LAND, base palettes and painted layers", "[corpus][land-surface]") {
    const fs::path esm = R"(D:\Lorerim\Stock Game\Data\Skyrim.esm)";
    if (!fs::exists(esm)) SKIP("Missing " << esm);
    LandSurface surface;
    const auto world = ScanWorldspace({esm}, 60, {}, nullptr, nullptr, nullptr, nullptr, false, false, nullptr, &surface);
    CHECK(world.loadOrderHash == ScanWorldspace({esm}).loadOrderHash);
    size_t painted = 0, textured = 0;
    for (const auto& [xy, tile] : surface.tiles)
        for (const auto& q : tile.quads) {
            if (surface.diffuse.contains(q.layers[0])) ++textured;
            if (std::ranges::any_of(q.layers.begin() + 1, q.layers.end(),
                                    [&](uint32_t id) { return surface.diffuse.contains(id); })) ++painted;
        }
    std::cout << "[land] " << surface.tiles.size() << " cells, " << surface.diffuse.size()
              << " diffuse bindings, " << textured << " textured quadrants, " << painted << " painted\n";
    CHECK(surface.tiles.size() > 10000);
    CHECK(surface.diffuse.size() > 32);
    CHECK(textured > 24000);
    CHECK(painted > 18000);
}

TEST_CASE("Mountain candidates require complete winning static placements", "[synthetic][terrain][mountain]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    const auto model = sub("MODL", zstr("Landscape\\Mountains\\MountainPeak07.nif"));
    const auto cell = record("CELL", 0x801, 0, sub("XCLC", join({pod(0), pod(0)})));
    const auto name = sub("NAME", pod(0x810u)), scale = sub("XSCL", pod(1.f));
    const auto script = sub("VMAD", Blob(4));
    const auto refs = join({
        ref(0x901, 0x8000, 0x810, 10, 20),
        ref(0x902, 0x48000, 0x810, 11, 20, scale),
        ref(0x903, 0x8000, 0x810, 12, 20, script),
        ref(0x904, 0x8000, 0x810, 13, 20, sub("XESP", Blob(8))), // Even an unresolved parent vetoes.
        ref(0x905, 0x8000, 0x810, 14, 20, join({scale, scale})),
        ref(0x906, 0x8000, 0x810, 15, 20, name),
        ref(0x907, 0x8000, 0x811, 16, 20),
        ref(0x908, 0x8000, 0x812, 17, 20),
        ref(0x909, 0x8400, 0x810, 18, 20),
        ref(0x90a, 0x8800, 0x810, 19, 20),
        ref(0x90b, 0x8020, 0x810, 20, 20),
        ref(0x90c, 0,      0x810, 21, 20)
    });
    save(base, join({tes4(1, {}),
                     top("STAT", join({record("STAT", 0x810, 0x38800, model),
                                       record("STAT", 0x811, 0x8000, join({model, script}))})),
                     top("MSTT", record("MSTT", 0x812, 0x8000, model)),
                     wrld({}, join({cell, children(0x801, 9, refs),
                                    children(0x801, 8, ref(0x90d, 0x8000, 0x810, 22, 20))}))}));
    TerrainHeightfield land;
    const auto original = ScanWorldspace({base}, 0x3c, {}, nullptr, &land);
    REQUIRE(original.terrainStatics.empty());
    const auto run = [&](std::vector<fs::path> plugins) {
        return ScanWorldspace(plugins, 0x3c, {}, nullptr, &land, nullptr, nullptr, false, true);
    };
    const auto gated = run({base});
    CHECK(gated.instances == original.instances);
    CHECK(gated.loadOrderHash == original.loadOrderHash);
    const std::vector<uint32_t> expected{0x901, 0x902};
    REQUIRE(gated.terrainStatics == expected);
    save(patch, join({tes4(0, {"Skyrim.esm"}), wrld({}, children(0x801, 9, join({
        ref(0x901, 0x8000, 0x810, 10, 20, script),
        ref(0x902, 0x8000, 0x810, 11, 20, sub("XESP", join({pod(0x901u), Blob(4)})))
    })))}));
    REQUIRE(run({base, patch}).terrainStatics.empty());
    save(patch, join({tes4(0, {"Skyrim.esm"}), wrld({}, record("CELL", 0x801, 0x800, sub("XCLC", Blob(8))))}));
    REQUIRE(run({base, patch}).terrainStatics.empty());
}

TEST_CASE("An optional caster horizon is tied to exact LAND without changing receiver heights", "[synthetic][terrain][mountain]") {
    TempDir tmp;
    const auto path = tmp.path / "mountains.sthf";
    const TerrainHeightfield land{-4096, 8192, 4, 2, {32768, 32768, 32768, 32768, 0, 32768, 32768, 32768}};
    auto field = land;
    field.samples[3] += 1024;
    SaveTerrainCasters(path, land, field, 60, 123);
    const auto loaded = LoadTerrainCasters(path, land, 60, 123);
    REQUIRE(loaded == field);
    std::vector<uint16_t> before, after;
    REQUIRE(BuildTerrainSunMask(land, {1, 0, 1}, before));
    REQUIRE(BuildTerrainSunMask(loaded, {1, 0, 1}, after));
    CHECK(before[0] < land.samples[0]);
    CHECK(after[0] > land.samples[0]);
    CHECK(after[3] == before[3]);
    CHECK(after[4] == 0);
    CHECK(land.samples[3] == 32768);
    CHECK_THROWS(LoadTerrainCasters(path, land, 60, 124));
    CHECK_THROWS(LoadTerrainCasters(path, land, 61, 123));
    auto other = land;
    other.samples[3] += 5;
    CHECK_THROWS(LoadTerrainCasters(path, other, 60, 123));
    auto bad = field;
    bad.samples[4] = 1; // A caster must never create a receiver at a hole.
    CHECK_THROWS(SaveTerrainCasters(path, land, bad, 60, 123));
    bad = field;
    bad.samples[0] -= 1;
    CHECK_THROWS(SaveTerrainCasters(path, land, bad, 60, 123));
    bad = field;
    bad.originX += TerrainSpacing;
    CHECK_THROWS(SaveTerrainCasters(path, land, bad, 60, 123));
    CHECK(LoadTerrainCasters(path, land, 60, 123) == field);
}

TEST_CASE("Terrain cache validates metadata, contents, size and world identity", "[synthetic][terrain]") {
    TempDir tmp;
    const auto path = tmp.path / "terrain.sthf";
    TerrainHeightfield t{-4096, 8192, 2, 2, {0, 1, 32768, 65535}};
    SaveTerrain(path, t, 60, 123);
    CHECK(LoadTerrain(path, 60, 123) == t);
    CHECK_THROWS(LoadTerrain(path, 61, 123));
    CHECK_THROWS(LoadTerrain(path, 60, 124));
    auto corrupt = [&](std::streamoff offset) {
        SaveTerrain(path, t, 60, 123);
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(offset).put(char(0x7a));
        f.close();
        CHECK_THROWS(LoadTerrain(path, 60, 123));
    };
    corrupt(4);
    corrupt(25);
    corrupt(35);
    corrupt(51);
    SaveTerrain(path, t, 60, 123);
    fs::resize_file(path, fs::file_size(path) - 1);
    CHECK_THROWS(LoadTerrain(path, 60, 123));
    t.samples.pop_back();
    CHECK_THROWS(SaveTerrain(path, t, 60, 123));
    t.width = TerrainMaxDimension + 1;
    CHECK_THROWS(SaveTerrain(path, t, 60, 123));
}

TEST_CASE("Terrain horizon follows signed sun directions and propagates through gaps", "[synthetic][terrain]") {
    TerrainHeightfield t{0, 0, 7, 5, std::vector<uint16_t>(35, 32768)};
    t.samples[17] += 1024;
    std::vector<uint16_t> dst;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        if (!x && !y) continue;
        REQUIRE(BuildTerrainSunMask(t, {float(x), float(y), 1.f}, dst));
        REQUIRE(dst.size() == 35);
        const int step = x + 7 * y;
        CHECK(dst[17 - step] == 32768 + 1024 - 128);
        CHECK(dst[17 - 2 * step] == 32768 + 1024 - 256);
        CHECK(dst[17 + step] <= 32768);
    }
    t.samples[16] = 0;
    REQUIRE(BuildTerrainSunMask(t, {1, 0, 1}, dst));
    CHECK(dst[16] == 0);
    CHECK(dst[15] == 32768 + 1024 - 256);
    for (uint32_t y = 0; y < 5; ++y) t.samples[7 * y + 6] += 2048;
    REQUIRE(BuildTerrainSunMask(t, {1, 0.25f, 0.5f}, dst));
    CHECK(dst[7] == 32768 + 2048 - 6 * 64);
    CHECK_FALSE(BuildTerrainSunMask(t, {0, 0, 1}, dst));
    CHECK(dst.empty());
    CHECK_FALSE(BuildTerrainSunMask(t, {1, 1, -1}, dst));
    CHECK_FALSE(BuildTerrainSunMask(t, {1, NAN, 1}, dst));
    t.samples.pop_back();
    CHECK_FALSE(BuildTerrainSunMask(t, {1, 0, 1}, dst));
}



TEST_CASE("Quest trees need the complete inherited group and never become primary placements", "[synthetic][quest-tree]") {
    TempDir tmp;
    const auto first = tmp.path / "Unrelated.esm", sky = tmp.path / "Skyrim.esm";
    const auto filler = tmp.path / "Unused.esl", growth = tmp.path / "The Gildergreen Grows.esp";
    save(first, tes4(1, {}));
    save(filler, tes4(0x200, {}));
    constexpr uint32_t city = 0x1a26f;
    auto marker = [](uint32_t id, std::string_view label, uint32_t flags, const Blob& extra = {}) {
        return record("REFR", id, flags, join({sub("EDID", zstr(label)), sub("NAME", pod(0x3bu)),
                                               sub("DATA", Blob(24)), extra}));
    };
    auto place = [](uint32_t id, uint32_t base, uint32_t parent, float size, uint32_t flags = 0,
                    uint8_t link = 0, const Blob& extra = {}) {
        const std::array<float, 6> pose{13.f, 32.f, 45.f, 0.f, 0.f, 1.f};
        return record("REFR", id, flags, join({sub("NAME", pod(base)), sub("DATA", pod(pose)),
            sub("XSCL", pod(size)), sub("XESP", join({pod(parent), {link, 0xd1u, 0x84u, 0x20u}})), extra}));
    };
    auto tree = [](uint32_t id, std::string_view label) {
        return record("TREE", id, 0, join({sub("EDID", zstr(label)), sub("MODL", zstr(std::string(label) + ".nif"))}));
    };
    auto district = [](const Blob& markers, const Blob& trees) {
        return group(pod(city), 1, join({children(0x830, 8, markers), children(0x831, 9, trees)}));
    };
    constexpr uint32_t ext = 0x01000000;
    const auto dead = marker(0x800, "TempleTreeDead", 0x40000400);
    const auto mature = marker(0x801, "TempleTreeAlive", 0x40000c00);
    auto sapling = marker(0x802, "SaplingAndClutter", 0x40000c00);
    auto growthLast = marker(ext | 6, "TGGSaplingStage4", 0xc00);
    auto primary = ref(0x890, 0, 0x812, 3500, 2000);
    auto stage = place(ext | 7, 0x811, ext | 6, .82f, 0, 0, sub("XLRL", pod(0x833u)));
    Blob dormant, otherCell, overrideRefs;
    auto withoutName = [](float x) {
        const std::array<float, 6> pose{x, 32.f, 45.f, 0.f, 0.f, 0.f};
        return record("REFR", 0x891, 0x800, sub("DATA", pod(pose)));
    };
    std::string_view expectedRejection;
    bool accept = false;
    std::vector<std::string> omitted;
    SECTION("shifted masters, reversed local IDs, disabled markers and nonzero XESP padding") { accept = true; }
    SECTION("removed plugin") { omitted.emplace_back("the gildergreen grows.esp"); }
    SECTION("missing stage") { growthLast.clear(); }
    SECTION("renamed marker") { sapling = marker(0x802, "OtherClutter", 0xc00); }
    SECTION("temporary parent") { sapling = marker(0x802, "SaplingAndClutter", 0x800); }
    SECTION("deleted parent") { sapling = marker(0x802, "SaplingAndClutter", 0xc20); }
    SECTION("chained parent") { sapling = marker(0x802, "SaplingAndClutter", 0xc00, sub("XESP", Blob(8))); }
    SECTION("disabled child") { stage = place(ext | 7, 0x811, ext | 6, .82f, 0x800); }
    SECTION("opposite parent state") { stage = place(ext | 7, 0x811, ext | 6, .82f, 0, 1); }
    SECTION("scripted child") { stage = place(ext | 7, 0x811, ext | 6, .82f, 0, 0, sub("VMAD", Blob(2))); }
    SECTION("conflicting child") { stage = join({stage, place(ext | 8, 0x811, ext | 6, .8f)}); }
    SECTION("existing Tamriel representative") { primary = ref(0x890, 0, 0x812, 13, 32); }
    SECTION("dormant Tamriel alternative") { dormant = ref(0x891, 0x800, 0x812, 13, 32); }
    SECTION("unresolved dormant occupancy vetoes only the quest proposal") {
        expectedRejection = "unknown dormant placement near quest site";
        SECTION("missing NAME at the anchor") { dormant = withoutName(13.f); }
        SECTION("unresolved base at the anchor") { dormant = ref(0x891, 0x800, 0x81f, 13, 32); }
        SECTION("duplicate NAME cannot hide behind a known non-tree") {
            dormant = ref(0x891, 0x800, 0x813, 13, 32, sub("NAME", pod(0x812u)));
        }
        SECTION("malformed child payload in the anchor cell") {
            stage = join({stage, record("REFR", ext | 8, 0x800, textBytes("NAME"))});
        }
        SECTION("oversized uncompressed payload") {
            dormant = ref(0x891, 0x800, 0x812, 13, 32, sub("FULL", Blob(65535)));
        }
        SECTION("oversized declared expansion") {
            dormant = ref(0x891, 0x40800, 0x812, 13, 32, sub("FULL", Blob(65535)));
        }
        SECTION("persistent child without a grid retains its known position") {
            growthLast = join({growthLast, record("REFR", ext | 8, 0xc00, sub("DATA", Blob(24)))});
        }
        SECTION("unknown winner replaces a distant alternative") {
            dormant = ref(0x891, 0x800, 0x812, 3500, 2000);
            overrideRefs = withoutName(13.f);
        }
    }
    SECTION("malformed disabled tree position in the anchor cell") {
        dormant = record("REFR", 0x891, 0x800, join({sub("NAME", pod(0x812u)), sub("DATA", Blob(8))}));
        expectedRejection = "dormant tree near quest site";
    }
    SECTION("unrelated or superseded dormant references stay out of the way") {
        accept = true;
        SECTION("known non-tree at the anchor") { dormant = ref(0x891, 0x800, 0x813, 13, 32); }
        SECTION("missing NAME with a reliable distant position in the same cell") { dormant = withoutName(3000.f); }
        SECTION("unreadable disabled reference in a different cell") {
            otherCell = record("REFR", 0x891, 0x800, textBytes("NAME"));
        }
        SECTION("new winner moves a disabled tree away") {
            dormant = withoutName(13.f);
            overrideRefs = ref(0x891, 0x800, 0x812, 3500, 2000);
        }
        SECTION("delete supersedes malformed disabled winner") {
            dormant = record("REFR", 0x891, 0x800, textBytes("NAME"));
            overrideRefs = record("REFR", 0x891, 0x20, {});
        }
    }
    auto info = join({sub("EDID", zstr("WhiterunWorld")), sub("WNAM", pod(0x3cu)),
                      sub("PNAM", pod(uint16_t(0x7f))), sub("DATA", pod(uint8_t(9)))});
    auto grid = join({record("CELL", 0x840, 0, sub("XCLC", Blob(12))),
                      children(0x840, 9, join({primary, dormant}))});
    if (!otherCell.empty())
        grid = join({grid, record("CELL", 0x841, 0, sub("XCLC", join({pod(1), pod(0), Blob(4)}))),
                     children(0x841, 9, otherCell)});
    auto blocks = join({record("CELL", 0x830, 0x400, {}), record("CELL", 0x831, 0, sub("XCLC", Blob(12)))});
    save(sky, join({tes4(1, {}), top("STAT", record("STAT", 0x813, 0, sub("MODL", zstr("stone.nif")))),
        top("TREE", join({tree(0x810, "Winter"), tree(0x811, "Summer"),
        tree(0x812, "TreeWRTempleSapling01")})), wrld({}, grid), top("WRLD", join({
        record("WRLD", city, 0, info), group(pod(city), 1, blocks),
        district(join({dead, mature, sapling}), join({place(0x820, 0x810, 0x800, 1.f),
            place(0x821, 0x811, 0x801, 1.f), place(0x822, 0x812, 0x802, 1.f)}))}))}));
    auto markers = join({marker(ext | 3, "TGGSaplingStage2", 0xc00),
                         marker(ext | 9, "TGGSaplingStage3", 0xc00), growthLast});
    auto trees = join({place(ext | 4, 0x812, ext | 3, 1.3f), place(ext | 5, 0x811, ext | 9, .62f), stage});
    save(growth, join({tes4(0x200, {"Skyrim.esm"}), top("WRLD", district(markers, trees)),
        overrideRefs.empty() ? Blob{} : wrld({}, children(0x840, 9, overrideRefs))}));
    const std::vector<fs::path> files{first, sky, filler, growth};
    std::vector<CityBuilding> plans;
    ParentCatalog parents;
    QuestTreePlan trial;
    const auto stable = ScanWorldspace(files, 0x0100003c, omitted, &plans, nullptr, &parents);
    const auto scan = ScanWorldspace(files, 0x0100003c, omitted, &plans, nullptr, &parents, &trial);
    CHECK(scan.instances == stable.instances);
    CHECK(scan.meshes == stable.meshes);
    CHECK(parents.questTrees.empty());
    CHECK(parents.parents.empty());
    INFO(trial.rejection);
    if (!expectedRejection.empty()) CHECK(trial.rejection == expectedRejection);
    REQUIRE(trial.rejection.empty() == accept);
    if (!accept) return;
    auto& c = trial.catalog;
    REQUIRE(c.parents.size() == 6);
    REQUIRE(c.questTrees.size() == 6);
    CHECK(c.questTrees[0].formId == 0x01000820u);
    CHECK(c.questTrees[4].marker == 0xfe001009u);
    CHECK(c.questTrees[5].marker == 0xfe001006u);
    CHECK(c.questTrees[2].baseFormId == c.questTrees[3].baseFormId);
    CHECK(c.questTrees[1].baseFormId == c.questTrees[5].baseFormId);
    CHECK(c.owners.at(0xfe001000u) == questGrowthOwner);
    const auto file = tmp.path / "world.spar";
    REQUIRE_THROWS(SaveParentCatalog(file, c)); // mesh slots not yet resolved
    c.questMeshCount = 3;
    for (auto& r : c.questTrees) {
        r.meshIndex = r.baseFormId & 3u;
        r.sourceHash = 0x1234u + r.meshIndex;
        r.pathHash = QuestPathHash(trial.paths.at(r.role), r.sourceHash);
    }
    SaveParentCatalog(file, c);
    CHECK(LoadParentCatalog(file, c.loadOrderHash, c.worldspaceFormId) == c);
    CHECK_THROWS(LoadParentCatalog(file, c.loadOrderHash + 1, c.worldspaceFormId));
    CHECK_THROWS(LoadParentCatalog(file, c.loadOrderHash, 60));
    auto reject = [&](auto edit) {
        auto bad = c;
        edit(bad);
        CHECK_THROWS(SaveParentCatalog(file, bad));
    };
    reject([](auto& x) { x.questTrees[0].marker = x.questTrees[1].marker; });
    reject([](auto& x) { x.questTrees[4].meshIndex = 3; });
    reject([](auto& x) { x.questTrees[5].pos[0] += 150; });
    reject([](auto& x) { ++x.questTrees[5].sourceHash; });
    reject([](auto& x) { x.questTrees[0].sourceHash = x.questTrees[1].sourceHash; });
    reject([](auto& x) { x.questTrees[3].referenceWinner = 0x71000000; });
    reject([](auto& x) { x.questTrees[2].reserved = 1; });
    reject([](auto& x) { x.questTrees.resize(5); });
    reject([](auto& x) { x.parents.front().initiallyDisabled = 1; });
    const auto length = fs::file_size(file);
    std::ofstream(file, std::ios::binary | std::ios::app).put('x');
    CHECK_THROWS(LoadParentCatalog(file, c.loadOrderHash, c.worldspaceFormId));
    fs::resize_file(file, length - 1);
    CHECK_THROWS(LoadParentCatalog(file, c.loadOrderHash, c.worldspaceFormId));
    SaveParentCatalog(file, c);
    std::ofstream(file, std::ios::binary | std::ios::in).seekp(-20, std::ios::end).put('x');
    CHECK_THROWS(LoadParentCatalog(file, c.loadOrderHash, c.worldspaceFormId));
}

TEST_CASE("Standalone houses are proposals only for unambiguous inherited stock statics", "[synthetic][city-house]") {
    TempDir tmp;
    const auto first = tmp.path / "Other.esm", sky = tmp.path / "Skyrim.esm";
    save(first, tes4(1, {}));
    auto place = [](uint32_t id, float x, const Blob& extra = {}, uint32_t flags = 0, uint32_t base = 0x830) {
        const std::array<float, 6> pose{x, 23.f, -1.f, 0.f, 0.f, .4f};
        return record("REFR", id, flags, join({sub("NAME", pod(base)), sub("DATA", pod(pose)), extra}));
    };
    auto area = [](uint32_t id, uint32_t cell, const Blob& refs, uint16_t inherited, uint32_t groupType = 9) {
        auto info = join({sub("EDID", zstr("WhiterunWorld")), sub("WNAM", pod(0x3cu)),
                          sub("PNAM", pod(inherited)), sub("DATA", pod(uint8_t(9)))});
        return join({record("WRLD", id, 0, id == 0x3c ? Blob{} : info), group(pod(id), 1, join({
            record("CELL", cell, 0, sub("XCLC", Blob(12))), children(cell, groupType, refs)}))});
    };
    auto parent = place(0x900, 3500.f);
    auto metadata = join({sub("XEMI", pod(0x920u)), sub("XLRL", pod(0x921u))});
    auto child = place(0x910, 100.f, metadata);
    auto baseExtra = Blob{};
    uint32_t groupType = 9;
    uint16_t inheritance = 0x7f;
    std::string stem = "WRHouseOther01";
    bool accept = false;
    SECTION("real grid and legal emission and location metadata") { accept = true; }
    SECTION("no ordinary Tamriel use") { parent.clear(); }
    SECTION("inherited settings differ") { inheritance = 0x3f; }
    SECTION("not an authored house model") { stem = "WRShutter02"; }
    SECTION("duplicate child") { child = join({child, place(0x911, 120.f)}); }
    SECTION("dormant child alternative") { child = join({child, place(0x912, 120.f, {}, 0x800)}); }
    SECTION("dormant exterior alternative") { parent = join({parent, place(0x913, 120.f, {}, 0x800)}); }
    SECTION("deleted alternative is not a dormant placement") {
        child = join({child, place(0x912, 120.f, {}, 0x820)});
        accept = true;
    }
    SECTION("conditional child") { child = place(0x910, 100.f, sub("XESP", Blob(8))); }
    SECTION("disabled child") { child = place(0x910, 100.f, {}, 0x800); }
    SECTION("invalid cell ownership") { child = place(0x910, -10.f); }
    SECTION("duplicate metadata") { child = place(0x910, 100.f, join({metadata, metadata})); }
    SECTION("persistent group") { groupType = 8; }
    SECTION("placement has script") { child = place(0x910, 100.f, sub("VMAD", Blob(4))); }
    SECTION("custom STAT") { baseExtra = sub("VMAD", Blob(4)); }
    SECTION("invalid owner index cannot alias stock ID") { child = place(0x910, 100.f, {}, 0, 0x0f000830); }
    const auto name = "architecture\\whiterun\\wrbuildings\\" + stem + ".nif";
    const auto base = record("STAT", 0x830, 0, join({sub("EDID", zstr(stem)), sub("MODL", zstr(name)), baseExtra}));
    save(sky, join({tes4(1, {}), top("STAT", base), top("WRLD", join({area(0x3c, 0x800, parent, 0),
        area(0x1a26f, 0x810, child, inheritance, groupType)}))}));
    const std::vector<fs::path> paths{first, sky};
    std::vector<CityBuilding> plans;
    const auto ordinary = ScanWorldspace(paths, 0x0100003c);
    const auto scan = ScanWorldspace(paths, 0x0100003c, {}, &plans);
    CHECK(ordinary.houseCandidates.empty());
    CHECK(scan.meshes == ordinary.meshes);
    CHECK(scan.instances == ordinary.instances);
    CHECK(scan.cityHouses.empty());
    REQUIRE(scan.houseCandidates.size() == (accept ? 1u : 0u));
    if (accept) {
        const auto& r = scan.houseCandidates.front().child;
        CHECK(r.formId == 0x01000910);
        CHECK(r.worldspaceFormId == 0x0101a26f);
        CHECK(r.meshIndex == scan.instances.front().meshIndex);
    }
}

TEST_CASE("Separate house ownership is bounded, checked and backward readable", "[synthetic][city-house]") {
    TempDir tmp;
    const auto file = tmp.path / "world.swld";
    ScannedWorldspace scene;
    scene.worldspaceFormId = 60;
    scene.loadOrderHash = 123;
    scene.meshes = {{"meshes\\architecture\\whiterun\\wrbuildings\\wrhouseexample01.nif"}};
    scene.instances = {{0x901, 0x820, 0, 60}};
    auto version = [&] {
        std::ifstream f(file, std::ios::binary);
        uint32_t value{};
        REQUIRE(f.seekg(4).read(reinterpret_cast<char*>(&value), 4).good());
        return value;
    };
    SaveSwldFile(file, scene);
    CHECK(version() == 1);
    CHECK(LoadSwldFile(file).cityHouses.empty());
    scene.snow = {{0x880, 90.f, 1.f}};
    SaveSwldFile(file, scene);
    CHECK(version() == 2);
    scene.snowLod.falloffScale = .25f;
    SaveSwldFile(file, scene);
    CHECK(version() == 3);
    WorldInstance child{0x910, 0x820, 0, 0x1a26f};
    child.pos = {5200.f, -300.f, -12.f};
    child.cellX = 1;
    child.cellY = -1;
    scene.cityHouses = {{child, 0x901, 42}};
    SaveSwldFile(file, scene);
    CHECK(version() == 4);
    const auto result = LoadSwldFile(file);
    CHECK(result.instances == scene.instances);
    CHECK(result.cityHouses == scene.cityHouses);
    CHECK(result.snowLod == scene.snowLod);
    CHECK(result.stats.active == 2);
    scene.snowMaterials = {{{.35f, .4f, 48.f}, 1.5f}};
    SaveSwldFile(file, scene);
    CHECK(version() == 5);
    CHECK(LoadSwldFile(file).snowMaterials == scene.snowMaterials);
    CHECK(LoadSwldFile(file).cityHouses == scene.cityHouses);
    scene.snowMaterials.clear();
    scene.snow.clear();
    scene.snowLod = {};
    SaveSwldFile(file, scene);
    CHECK(version() == 4);
    CHECK(LoadSwldFile(file).cityHouses == scene.cityHouses);
    auto invalid = [&](auto change) {
        auto copy = scene;
        change(copy.cityHouses.front());
        CHECK_THROWS(SaveSwldFile(file, copy));
    };
    invalid([](auto& h) { h.child.worldspaceFormId = 60; });
    invalid([](auto& h) { h.child.cellY = 0; });
    invalid([](auto& h) { h.child.formId = h.exemplar; });
    invalid([](auto& h) { h.child.flags = 0x800; });
    invalid([](auto& h) { h.child.enableParentFormId = 0x789; });
    invalid([](auto& h) { h.child.type = FormType::Tree; });
    invalid([](auto& h) { h.exemplar = 0x987; });
    invalid([](auto& h) { h.sourceHash = 0; });
    invalid([](auto& h) {
        h.child.pos = {};
        h.child.cellX = h.child.cellY = 0;
    });
    auto nearby = scene;
    nearby.cityHouses.push_back(scene.cityHouses.front());
    ++nearby.cityHouses.back().child.formId;
    CHECK_THROWS(SaveSwldFile(file, nearby));
    auto changed = nearby;
    changed.cityHouses.back().child.pos[0] += 1500.f;
    ++changed.cityHouses.back().sourceHash;
    CHECK_THROWS(SaveSwldFile(file, changed));
    auto conditional = scene;
    conditional.instances.front().enableParentFormId = 0x777;
    CHECK_THROWS(SaveSwldFile(file, conditional));
    auto many = scene;
    many.cityHouses.push_back(scene.cityHouses.front());
    CHECK_THROWS(SaveSwldFile(file, many));
    many.cityHouses.resize(maxCityHouses + 1, scene.cityHouses.front());
    CHECK_THROWS(SaveSwldFile(file, many));
    const auto length = fs::file_size(file);
    auto changeDisk = [&](std::streamoff offset) {
        SaveSwldFile(file, scene);
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        const auto previous = f.seekg(offset).get();
        REQUIRE(previous != std::char_traits<char>::eof());
        f.seekp(offset).put(char(previous ^ 0x7a));
        f.close();
        CHECK_THROWS(LoadSwldFile(file));
    };
    changeDisk(8); // Different order hash.
    changeDisk(static_cast<std::streamoff>(length) - 108); // Count.
    changeDisk(static_cast<std::streamoff>(length) - 104); // Checksum.
    changeDisk(static_cast<std::streamoff>(length) - 1); // Source identity.
    SaveSwldFile(file, scene);
    fs::resize_file(file, length - 1);
    CHECK_THROWS(LoadSwldFile(file));
    SaveSwldFile(file, scene);
    fs::resize_file(file, length + 1);
    CHECK_THROWS(LoadSwldFile(file));
}

TEST_CASE("Mirrored city attachments require a unique same-author socket", "[synthetic][city]") {
    TempDir tmp;
    const auto first = tmp.path / "Base.esm", sky = tmp.path / "Skyrim.esm", town = tmp.path / "Town.esp";
    save(first, tes4(1, {}));
    auto model = [](uint32_t id, std::string edid, std::string file, uint32_t flags = 0) {
        return record("STAT", id, flags, join({sub("EDID", zstr(edid)), sub("MODL", zstr(file))}));
    };
    auto place = [](uint32_t id, bool cap = false, float move = 0, uint32_t flags = 0, const Blob& extra = {}) {
        // Deliberately use a different position, quarter-turn yaw and scale.
        const std::array<float, 6> data{500.f + (cap ? 23.81347656f : 0.f) + move,
            250.f - (cap ? 22.1640625f : 0.f), 10.f + (cap ? 1074.805664f : 0.f), 0.f, 0.f, 1.5707963f};
        return record("REFR", id, flags, join({sub("NAME", pod(cap ? 0x684ebu : 0x01000830u)),
            sub("DATA", pod(data)), sub("XSCL", pod(2.f)), extra}));
    };
    auto worldGroup = [](uint32_t id, uint32_t cell, const Blob& refs, uint16_t inherited = 0x7f) {
        auto info = join({sub("EDID", zstr("WhiterunWorld")), sub("WNAM", pod(0x3cu)),
                          sub("PNAM", pod(inherited)), sub("DATA", pod(uint8_t(9)))});
        return join({record("WRLD", id, 0, id == 0x3c ? Blob{} : info), group(pod(id), 1, join({
            record("CELL", cell, 0, sub("XCLC", Blob(12))), children(cell, 9, refs)}))});
    };
    save(sky, join({tes4(1, {}), top("STAT", model(0x684eb, "WRScafGuardTowerLarge01",
        "Architecture\\WhiteRun\\WRScaffold\\WRScafGuardTowerLarge01.nif", 0x8000))}));
    const auto anchor = model(0x01000830, "WR_RestoredDefences_BarracksTower",
                              "Architecture\\WRRestoredDefences_BarracksTower.nif");
    const auto part = place(0x01000831, true, 0, 0x8000);
    auto mirror = place(0x841), addition = part, parent = place(0x840);
    std::vector<fs::path> plugins{first, sky, town};
    uint32_t flags = 0x200;
    bool valid = false;
    SECTION("light plugin and translated rotated anchor") { valid = true; }
    SECTION("full plugin") { flags = 0; valid = true; }
    SECTION("different child pose") { mirror = place(0x841, false, .125f); }
    SECTION("different attachment offset") { addition = place(0x01000831, true, .25f, 0x8000); }
    SECTION("no distant flag") { addition = place(0x01000831, true); }
    SECTION("conditional") { addition = place(0x01000831, true, 0, 0x8000, sub("XESP", Blob(8))); }
    SECTION("duplicate parent anchor") { parent = join({parent, place(0x844)}); }
    SECTION("duplicate child anchor") { mirror = join({mirror, place(0x844)}); }
    SECTION("nearby parent copy") { parent = join({parent, place(0x844, true, 2, 0x8000)}); }
    SECTION("nearby child copy") { addition = join({addition, place(0x844, true, 2, 0x8000)}); }
    SECTION("different plugin wins same attachment") {
        plugins.push_back(tmp.path / "Override.esp");
        save(plugins.back(), join({tes4(0, {"Skyrim.esm", "Town.esp"}), top("WRLD", worldGroup(0x1a26f, 0x811, part))}));
    }
    save(town, join({tes4(flags, {"Skyrim.esm"}), top("STAT", anchor),
        top("WRLD", join({worldGroup(0x3c, 0x810, parent), worldGroup(0x1a26f, 0x811, join({mirror, addition}))}))}));
    std::vector<CityBuilding> plans;
    const auto scene = ScanWorldspace(plugins, 0x0100003c, {}, &plans);
    CHECK(scene.instances == ScanWorldspace(plugins, 0x0100003c).instances);
    REQUIRE_FALSE(plans.empty());
    for (const auto& plan : plans) {
        CHECK(plan.keepAnchor);
        INFO(plan.rejection);
        REQUIRE(plan.rejection.empty() == valid);
        if (!valid) continue;
        REQUIRE(plan.parts.size() == 1);
        REQUIRE(plan.dependencies.size() == 1);
        CHECK(plan.dependencies.front().instance == scene.instances.front());
        CHECK(plan.parts.front().instance.formId == (flags ? 0xfe000831u : 0x02000831u));
    }
}

TEST_CASE("An unconditional house tower requires both verified local HearthFires forms", "[synthetic][city]") {
    TempDir tmp;
    auto sky = tmp.path / "Skyrim.esm", dlc = tmp.path / "HearthFires.esm", town = tmp.path / "Town.esp";
    auto model = [](uint32_t id, std::string name, std::string folder, uint32_t flags = 0) {
        return record("STAT", id, flags, join({sub("EDID", zstr(name)), sub("MODL", zstr(folder + name + ".nif"))}));
    };
    auto place = [](uint32_t id, uint32_t base, uint32_t flags, const Blob& extra = {}) {
        const bool tower = base == 0x01003c7c, roof = base == 0x01003775;
        std::array<float, 6> data{500.f, 900.f, 0.f, 0.f, 0.f, 0.f};
        if (tower || roof)
            data = {488.03491f, 737.27066f, roof ? 213.69067f : 176.f, 0.f, 0.f, roof ? 1.5707963f : -1.5707963f};
        return record("REFR", id, flags, join({sub("NAME", pod(base)), sub("DATA", pod(data)),
            sub("XSCL", pod(tower || roof ? .63f : 1.f)), extra}));
    };
    auto worldGroup = [](uint32_t id, uint32_t cell, const Blob& refs, uint16_t inherited = 0x7f) {
        auto info = join({sub("EDID", zstr("WhiterunWorld")), sub("WNAM", pod(0x3cu)),
                          sub("PNAM", pod(inherited)), sub("DATA", pod(uint8_t(9)))});
        return join({record("WRLD", id, 0, id == 0x3c ? Blob{} : info), group(pod(id), 1, join({
            record("CELL", cell, 0, sub("XCLC", Blob(12))), children(cell, 9, refs)}))});
    };
    const std::string houses = "Architecture\\Whiterun\\WRBuildings\\", parts = "_BYOH\\Architecture\\BYOHHouse\\";
    save(sky, join({tes4(1, {}), top("STAT", join({model(0x917d5, "WRBreezehome01LOD", houses, 0x8000),
        model(0x2ac8b, "WRBreezehome01", houses)})), top("WRLD", join({
            worldGroup(0x3c, 0x810, place(0x917d3, 0x917d5, 0)),
            worldGroup(0x1a26f, 0x811, place(0x2ac8c, 0x2ac8b, 0x400))}))}));
    save(dlc, join({tes4(1, {}), top("STAT", join({model(0x3c7c, "BYOHBYOHWRtowerREXT01", parts),
        model(0x3775, "BYOHBYOHWRtowerRoofL01", parts)}))}));
    auto tower = place(0x02000800, 0x01003c7c, 0), roof = place(0x02000801, 0x01003775, 0);
    std::vector<fs::path> files{sky, dlc, town};
    bool valid = false;
    SECTION("matching pair") { valid = true; }
    SECTION("one piece only") { roof.clear(); }
    SECTION("conditional roof") { roof = place(0x02000801, 0x01003775, 0, sub("XESP", Blob(8))); }
    SECTION("duplicate tower") { tower = join({tower, place(0x02000802, 0x01003c7c, 0)}); }
    SECTION("mixed authors") {
        files.push_back(tmp.path / "Other.esp");
        save(files.back(), join({tes4(0, {"Skyrim.esm", "HearthFires.esm"}), top("WRLD", worldGroup(0x1a26f, 0x811, roof))}));
        roof.clear();
    }
    save(town, join({tes4(0, {"Skyrim.esm", "HearthFires.esm"}),
                     top("WRLD", worldGroup(0x1a26f, 0x811, join({tower, roof})))}));
    std::vector<CityBuilding> plans;
    const auto scene = ScanWorldspace(files, 0x3c, {}, &plans);
    CHECK(scene.instances == ScanWorldspace(files, 0x3c).instances);
    REQUIRE(plans.size() == 1);
    INFO(plans.front().rejection);
    REQUIRE(plans.front().rejection.empty() == valid);
    if (valid) {
        CHECK(plans.front().keepAnchor);
        REQUIRE(plans.front().parts.size() == 2);
        CHECK(plans.front().parts[0].instance.formId == 0x02000800);
        CHECK(plans.front().parts[1].instance.formId == 0x02000801);
    }
}

TEST_CASE("City proposals require winning unconditional child records and an identical pose", "[synthetic][city]") {
    TempDir tmp;
    const auto first = tmp.path / "Base.esm", sky = tmp.path / "Skyrim.esm", patch = tmp.path / "Town.esp";
    save(first, tes4(1, {})); // Deliberately move Skyrim.esm away from slot zero.
    const std::string dir = "Architecture\\WhiteRun\\WRBuildings\\";
    auto model = [&](uint32_t id, std::string name, const Blob& extra = {}) {
        return record("STAT", id, id == 0x830 ? 0x8000 : 0, join({sub("EDID", zstr(name)),
            sub("MODL", zstr(dir + name + ".nif")), extra}));
    };
    auto place = [](uint32_t id, uint32_t base, float x = 50.f, uint32_t flags = 0, const Blob& extra = {}) {
        const std::array<float, 6> data{x, 150.f, 210.f, 0.f, 0.f, 1.23f};
        return record("REFR", id, flags, join({sub("NAME", pod(base)), sub("DATA", pod(data)), extra}));
    };
    auto worldGroup = [](uint32_t id, uint32_t cell, const Blob& refs, uint16_t inherited = 0x7f) {
        auto info = join({sub("EDID", zstr("WhiterunWorld")), sub("WNAM", pod(0x3cu)),
                          sub("PNAM", pod(inherited)), sub("DATA", pod(uint8_t(9)))});
        return join({record("WRLD", id, 0, id == 0x3c ? Blob{} : info), group(pod(id), 1, join({
            record("CELL", cell, 0, sub("XCLC", Blob(12))), children(cell, 9, refs)}))});
    };
    save(sky, join({tes4(1, {}), top("STAT", join({model(0x830, "WRHouse02LOD"), model(0x831, "WRHouse02")})),
        top("WRLD", join({worldGroup(0x3c, 0x810, place(0x840, 0x830)),
            worldGroup(0x1a26f, 0x811, place(0x841, 0x831)), worldGroup(0x46033, 0x812, place(0x842, 0x831))}))}));
    const std::vector<fs::path> plugins{first, sky, patch};
    const auto master = tes4(0, {"Skyrim.esm"});
    std::vector<CityBuilding> plans;
    auto scan = [&] { return ScanWorldspace(plugins, 0x0100003c, {}, &plans); };
    auto child = [&](const Blob& refs) { save(patch, join({master, top("WRLD", worldGroup(0x1a26f, 0x811, refs))})); };
    SECTION("correct master-local placement and no child leakage") {
        child(place(0x841, 0x831));
        const auto world = scan();
        CHECK(world.instances == ScanWorldspace(plugins, 0x0100003c).instances);
        REQUIRE(world.instances.size() == 1);
        REQUIRE(plans.size() == 1);
        REQUIRE(plans.front().rejection.empty());
        REQUIRE(plans.front().parts.size() == 1);
        CHECK(plans.front().parts.front().instance.formId == 0x01000841);
        return;
    }
    // Displaced beyond the 80u Bethesda LOD-vs-full authoring tolerance (e.g., Jorrvaskr 6u, Stores 9u, Hall of the Dead 77u).
    SECTION("moved by patch") { child(place(0x841, 0x831, 200.f)); }
    SECTION("disabled") { child(place(0x841, 0x831, 50.f, 0x800)); }
    SECTION("deleted") { child(record("REFR", 0x841, 0x20, {})); }
    SECTION("enable parent") { child(place(0x841, 0x831, 50.f, 0, sub("XESP", join({pod(0x888u), Blob(4)})))); }
    SECTION("texture override") { save(patch, join({master, top("STAT", model(0x831, "WRHouse02", sub("MODS", Blob(4))))})); }
    SECTION("world stops sharing parent data") {
        save(patch, join({master, top("WRLD", worldGroup(0x1a26f, 0x811, {}, 0))}));
    }
    SECTION("native Tamriel copy") {
        save(patch, join({master, top("WRLD", worldGroup(0x3c, 0x810, place(0x01000843, 0x831)))}));
    }
    SECTION("second child at the same pose") { child(place(0x01000843, 0x831)); }
    scan();
    REQUIRE(plans.size() == 1);
    CHECK_FALSE(plans.front().rejection.empty());
}

TEST_CASE("Directional snow follows the winning material and base form, not the shared NIF", "[synthetic]") {
    TempDir tmp;
    const auto base = tmp.path / "Base.esm", patch = tmp.path / "Override.esp";
    auto stat = [](uint32_t id, uint32_t material) {
        return record("STAT", id, 0, join({sub("MODL", zstr("rock.nif")),
            sub("DNAM", join({pod(75.f), pod(material)}))}));
    };
    const auto cell = record("CELL", 0x820, 0, sub("XCLC", Blob(12)));
    save(base, join({tes4(1, {}), top("STAT", join({stat(0x830, 0x910), stat(0x831, 0)})),
        top("MATO", record("MATO", 0x910, 0, sub("EDID", zstr("SnowMaterialMountainLight1P")))),
        wrld({}, join({cell, children(0x820, 9, join({ref(0x840, 0, 0x830, 1, 2), ref(0x841, 0, 0x831, 5, 6)}))}))}));
    const auto w = ScanWorldspace({base});
    REQUIRE(w.meshes.size() == 1);
    REQUIRE(w.instances.size() == 2);
    REQUIRE(w.snow.size() == 1);
    CHECK(w.snow[0].baseFormId == 0x830);
    CHECK(w.snow[0].maxAngle == 75.f);
    CHECK(w.snow[0].strength < 0.5f);
    const auto path = tmp.path / "snow.swld";
    SaveSwldFile(path, w);
    CHECK(LoadSwldFile(path).snow == w.snow);
    fs::resize_file(path, fs::file_size(path) - 1);
    CHECK_THROWS(LoadSwldFile(path));
    save(patch, join({tes4(0, {"Base.esm"}),
        top("MATO", record("MATO", 0x910, 0, sub("EDID", zstr("IceShader01"))))}));
    CHECK(ScanWorldspace({base, patch}).snow.empty());
}

TEST_CASE("HD projected snow requires the winning default and an unmodified diffuse", "[synthetic][snow]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm", patch = tmp.path / "Patch.esp";
    auto hd = [](float blue = 1, uint32_t flags = 0, Blob other = {}, uint32_t singlePass = 1) {
        return top("MATO", record("MATO", 0x6ae38, 0x40000, join({
            sub("EDID", zstr("SnowLODMaterialHD")), other,
            sub("DATA", join({pod(.45f), pod(.25f), pod(50.f), pod(512.f), pod(0.f), pod(0.f), pod(1.f),
                              pod(1.f), pod(1.f), pod(1.f), pod(blue), pod(singlePass), pod(flags)}))})));
    };
    auto defaults = [](Blob entries, uint32_t flags = 0) {
        return top("DOBJ", record("DOBJ", 0x31, flags, sub("DNAM", entries)));
    };
    const auto key = join({textBytes("SLHD"), pod(0x6ae38u)});
    const auto other = join({textBytes("ALHD"), pod(0x6aabbu)});
    save(base, join({tes4(1, {}), defaults(join({other, key})), hd()}));
    const auto scan = [&](Blob records) {
        save(patch, join({tes4(0, {"Skyrim.esm"}), records}));
        return ScanWorldspace({base, patch}, 0x3c, {}, nullptr, nullptr, nullptr, nullptr, true);
    };
    CHECK_FALSE(ScanWorldspace({base}).plainSnowProjector);
    CHECK_FALSE(ScanWorldspace({base}).snowProjectorTint.has_value());
    CHECK(scan(defaults(other)).plainSnowProjector);
    CHECK(scan(defaults(other)).snowProjectorTint == std::optional<std::array<float, 3>>({1.f, 1.f, 1.f}));
    CHECK(scan(hd()).plainSnowProjector);
    CHECK(scan(hd()).snowProjectorTint == std::optional<std::array<float, 3>>({1.f, 1.f, 1.f}));
    CHECK_FALSE(scan(defaults(join({textBytes("SLHD"), pod(0x01000910u)}))).plainSnowProjector);
    CHECK_FALSE(scan(defaults(join({textBytes("SLHD"), pod(0x01000910u)}))).snowProjectorTint.has_value());
    CHECK_FALSE(scan(defaults(join({textBytes("SLHD"), pod(0u)}))).plainSnowProjector);
    CHECK_FALSE(scan(defaults(join({key, key}))).plainSnowProjector);
    CHECK_FALSE(scan(defaults(join({key, {0}}))).plainSnowProjector);
    CHECK_FALSE(scan(defaults(key, 0x20)).plainSnowProjector);
    const auto tinted = scan(hd(.9f));
    CHECK_FALSE(tinted.plainSnowProjector);
    CHECK(tinted.snowProjectorTint == std::optional<std::array<float, 3>>({1.f, 1.f, .9f}));
    CHECK_FALSE(scan(hd(1.5f)).snowProjectorTint.has_value());
    CHECK_FALSE(scan(hd(-0.1f)).snowProjectorTint.has_value());
    CHECK_FALSE(scan(hd(1, 1)).plainSnowProjector);
    CHECK_FALSE(scan(hd(1, 1)).snowProjectorTint.has_value());
    CHECK_FALSE(scan(hd(1, 0, {}, 0)).plainSnowProjector);
    CHECK_FALSE(scan(hd(1, 0, {}, 0)).snowProjectorTint.has_value());
    CHECK_FALSE(scan(hd(1, 0, {}, 0x3f800000)).plainSnowProjector);
    CHECK_FALSE(scan(hd(1, 0, {}, 0x3f800000)).snowProjectorTint.has_value());
    CHECK_FALSE(scan(hd(1, 0, sub("MODL", zstr("SnowShader.nif")))).plainSnowProjector);
    CHECK_FALSE(scan(hd(1, 0, sub("MODL", zstr("SnowShader.nif")))).snowProjectorTint.has_value());
    CHECK_FALSE(scan(top("MATO", record("MATO", 0x6ae38, 0x20, {}))).plainSnowProjector);
    CHECK_FALSE(scan(top("MATO", record("MATO", 0x6ae38, 0x20, {}))).snowProjectorTint.has_value());
    save(base, join({tes4(1, {}), defaults(other), hd()}));
    CHECK_FALSE(scan(hd()).plainSnowProjector);
    CHECK_FALSE(scan(hd()).snowProjectorTint.has_value());
    CHECK(scan(defaults(key)).plainSnowProjector);
    CHECK(scan(defaults(key)).snowProjectorTint == std::optional<std::array<float, 3>>({1.f, 1.f, 1.f}));
}

TEST_CASE("Snow LOD respects material overrides, namespaces and authored HD classes", "[synthetic]") {
    TempDir tmp;
    const auto base = tmp.path / "Base.esm", patch = tmp.path / "Patch.esp";
    auto stat = [](uint32_t id, uint32_t material, const char* lod) {
        return record("STAT", id, 0, join({sub("MODL", zstr("rock.nif")), sub("MNAM", zstr(lod)),
            sub("DNAM", join({pod(55.f), pod(material)}))}));
    };
    auto hd = [](float scale) {
        return record("MATO", 0x6ae38, 0x40000, join({sub("EDID", zstr("SnowLODMaterialHD")),
            sub("DATA", join({pod(scale), pod(0.12f), pod(100.f), Blob(40)}))}));
    };
    save(base, join({tes4(1, {}),
        top("STAT", join({stat(0x810, 0x910, ""), stat(0x811, 0x911, ""),
                          stat(0x812, 0x910, "rock_LOD_0L.nif"), stat(0x813, 0x912, "tree_LOD_0L.nif")})),
        top("MATO", join({record("MATO", 0x910, 0, sub("EDID", zstr("BDS_SnowMaterialWalkway"))),
                          record("MATO", 0x911, 0, join({sub("EDID", zstr("SnowMaterialBlacklight")), sub("MODL", zstr("Landscape/SnowMatShader.nif")),
                              sub("DATA", join({pod(0.35f), pod(0.4f), pod(48.f), Blob(16), pod(1.5f), Blob(20)}))})),
                          record("MATO", 0x912, 0, sub("EDID", zstr("IceShader01"))), hd(0.3f)}))}));
    save(patch, join({tes4(0, {"Base.esm"}), top("MATO", hd(0.6f))}));
    auto scan = ScanWorldspace({base, patch});
    REQUIRE(scan.snow.size() == 3);
    CHECK(scan.snow[0].strength > 0.5f);
    CHECK(scan.snow[1].strength > 0.5f);
    CHECK(scan.snow[2].strength < 0.5f);
    CHECK(scan.snowLod.falloffScale == 0.6f);
    CHECK(scan.snowLod.falloffBias == 0.12f);
    CHECK(scan.snowLod.noiseUvScale == 100.f);
    // Each base keeps its own material. One without settings falls back to the HD values.
    CHECK(scan.snowMaterials == std::vector<SnowLayerMaterial>{{scan.snowLod}, {{0.35f, 0.4f, 48.f}, 1.5f}, {scan.snowLod}});
    CHECK(scan.snowModel == "meshes\\landscape\\snowmatshader.nif");
    const auto path = tmp.path / "custom.swld";
    SaveSwldFile(path, scan);
    const auto loaded = LoadSwldFile(path);
    CHECK(loaded.snow == scan.snow);
    CHECK(loaded.snowLod == scan.snowLod);
    CHECK(loaded.snowMaterials == scan.snowMaterials);
    auto uneven = scan;
    uneven.snowMaterials.pop_back();
    CHECK_THROWS(SaveSwldFile(tmp.path / "uneven.swld", uneven));
    fs::resize_file(path, fs::file_size(path) - 1);
    CHECK_THROWS(LoadSwldFile(path));
    scan.snowLod.noiseUvScale = 0.f;
    CHECK_THROWS(SaveSwldFile(path, scan));
    save(patch, join({tes4(0, {"Base.esm"}), top("MATO", hd(-1.f))}));
    CHECK(ScanWorldspace({base, patch}).snowLod == SnowLodMaterial{});
    save(patch, join({tes4(0, {"Base.esm"}), top("MATO", record("MATO", 0x6ae38, 0x20, {}))}));
    CHECK(ScanWorldspace({base, patch}).snowLod == SnowLodMaterial{});
}

TEST_CASE("Master and light slots, winning records, persistent grids and cache validation", "[synthetic]") {
    TempDir tmp;
    auto file = [&](const char* name, const Blob& data) {
        auto path = tmp.path / name;
        save(path, data);
        return path;
    };
    auto filler = file("Unrelated.esm", tes4(1, {}));
    // The base is global full slot 1, local slot 0 in its own file and in both overrides.
    const auto stat = top("STAT", record("STAT", 0x830, 0, sub("MODL", zstr("old.nif"))));
    auto originalRefs = join({ref(0x840, 0, 0x830, 1, 2), ref(0x841, 0, 0x830, 1, 2),
                              ref(0x842, 0, 0x830, 1, 2), ref(0x843, 0, 0x830, 0, 0)});
    auto persistent = record("CELL", 0x810, 0x400, {});
    auto exterior = record("CELL", 0x820, 0, sub("XCLC", join({pod(-3), pod(2), Blob(4)})));
    auto base = file("Base.esm", join({tes4(1, {}), stat,
        wrld(persistent, join({exterior, children(0x820, 9, originalRefs)}))}));
    // Slot 0 is occupied by an ESL-flagged ESP; the .esl below gets light slot 1.
    auto light0 = file("First.esp", tes4(0x200, {}));
    Blob lod(4 * 260);
    auto lodPath = zstr("LOD/Rock.nif");
    std::ranges::copy(lodPath, lod.begin());
    auto newStat = top("STAT", record("STAT", 0x830, 0, join({sub("MODL", zstr("DATA/Meshes/Rock.NIF")),
        sub("EDID", zstr("OverriddenRock")), sub("MNAM", lod)})));
    auto modified = join({ref(0x840, 0x40000, 0x05000831, -8193, 4096, sub("XSCL", pod(2.5f))),
        record("REFR", 0x841, 0x20, {}), ref(0x842, 0x800, 0x830, 0, 0)});
    auto light = file("Small.esl", join({tes4(0, {"bASe.ESM"}), newStat,
        top("TREE", record("TREE", 0x01000831, 0, sub("MODL", zstr("tree.nif")))),
        wrld(children(0x810, 8, modified), children(0x820, 9, ref(0x01000845, 0, 0x830, 0, 0)))}));
    // A regular ESP references both the full master and the preceding light master.
    auto patch = file("Patch.esp", join({tes4(0, {"Base.esm", "Small.esl"}),
        wrld(children(0x810, 8, ref(0x02000846, 0x18400, 0x01000831, -1, -4097, join({
            sub("XESP", join({pod(0x01000845u), {1, 0, 0, 0}})),
            sub("XLOD", join({pod(1.f), pod(2.f), pod(3.f)}))}))), {})}));
    const uint32_t selected = 0x0100003c;
    const std::vector<fs::path> plugins{filler, base, light0, light, patch};
    auto scan = ScanWorldspace(plugins, selected);
    const std::array<std::string, 1> omitted{"unrelated.esm"};
    const auto filtered = ScanWorldspace(plugins, selected, omitted);
    CHECK(filtered.instances == scan.instances); // Omission reserves even an otherwise empty full slot.
    CHECK(filtered.loadOrderHash != scan.loadOrderHash);
    REQUIRE(scan.stats.plugins == 5);
    REQUIRE(scan.stats.deleted == 1);
    REQUIRE(scan.stats.disabled == 1);
    REQUIRE(scan.stats.trees == 2);
    REQUIRE(scan.stats.statics == 2);
    REQUIRE(scan.instances.size() == 4);
    REQUIRE(scan.meshes.size() == 2);
    const auto& moved = scan.instances[0];
    REQUIRE(moved.formId == 0x01000840);
    REQUIRE(moved.baseFormId == 0xfe001831);
    REQUIRE(moved.cellX == -3);
    REQUIRE(moved.cellY == 1);
    REQUIRE(moved.pos[0] == -8193.f);
    REQUIRE(moved.rot[2] == .75f);
    REQUIRE(moved.scale == 2.5f);
    REQUIRE(scan.meshes[moved.meshIndex].path == "meshes\\tree.nif");
    const auto& newFull = scan.instances[2];
    REQUIRE(newFull.formId == 0x02000846);
    REQUIRE(newFull.cellX == -1);
    REQUIRE(newFull.cellY == -2);
    REQUIRE(newFull.enableParentFormId == 0xfe001845);
    REQUIRE(newFull.enableParentFlags == 1);
    REQUIRE(newFull.flags == 0x18400);
    REQUIRE(newFull.hasXlod == 1);
    REQUIRE(newFull.distantLodData[2] == 3.f);
    const auto& newLight = scan.instances[3];
    REQUIRE(newLight.formId == 0xfe001845);
    REQUIRE(newLight.baseFormId == 0x01000830);
    REQUIRE(newLight.cellX == -3);
    REQUIRE(newLight.cellY == 2);
    REQUIRE(newLight.scale == 1.f);
    REQUIRE(scan.bases.front().editorId == "OverriddenRock");
    REQUIRE(scan.bases.front().distantLod[0] == "meshes\\lod\\rock.nif");
    REQUIRE(scan.meshes[newLight.meshIndex].path == "meshes\\rock.nif");
    REQUIRE((ScanWorldspace(plugins, 0).instances == scan.instances));
    REQUIRE(ScanWorldspace(plugins, 0x3c).instances.empty());
    // Without Small.esl, ignore the whole patch, including any overrides of Base.esm.
    CHECK(ScanWorldspace({base, patch}).instances == ScanWorldspace({base}).instances);
    auto path = tmp.path / "fixture.swld";
    SaveSwldFile(path, scan);
    auto cached = LoadSwldFile(path);
    REQUIRE(cached.worldspaceFormId == selected);
    REQUIRE(cached.loadOrderHash == scan.loadOrderHash);
    REQUIRE((cached.meshes == scan.meshes));
    REQUIRE((cached.instances == scan.instances));
    fs::resize_file(path, fs::file_size(path) - 1);
    REQUIRE_THROWS(LoadSwldFile(path));
    SaveSwldFile(path, scan);
    std::ofstream(path, std::ios::app | std::ios::binary).put('x');
    REQUIRE_THROWS(LoadSwldFile(path));
    scan.instances.front().meshIndex = UINT32_MAX;
    REQUIRE_THROWS(SaveSwldFile(path, scan));
}

namespace {
Blob archive(uint32_t version, bool defaultCompressed, bool invert, const Blob& raw, bool corrupt = false,
             const std::string& dir = "Meshes", const std::string& leaf = "fixture.nif",
             const LZ4F_preferences_t* preferences = nullptr) {
    Blob data = raw;
    if (defaultCompressed != invert) {
        if (version == 104) data = deflate(raw);
        else {
            Blob frame(LZ4F_compressFrameBound(raw.size(), preferences));
            auto size = LZ4F_compressFrame(frame.data(), frame.size(), raw.data(), raw.size(), preferences);
            REQUIRE_FALSE(LZ4F_isError(size));
            frame.resize(size);
            data = std::move(frame);
        }
        data = join({pod(static_cast<uint32_t>(raw.size() + unsigned(corrupt))), data});
    }
    auto embedded = textBytes(dir + "\\" + leaf);
    data = join({{static_cast<uint8_t>(embedded.size())}, embedded, data});
    auto folder = zstr(dir), name = zstr(leaf);
    auto folderOffset = uint32_t(36 + (version == 104 ? 16 : 24));
    auto offset = folderOffset + uint32_t(name.size());
    auto fileOffset = offset + 1u + uint32_t(folder.size()) + 16;
    return join({zstr("BSA"), pod(version), pod(36u), pod(0x103u | (defaultCompressed ? 4u : 0)),
        pod(1u), pod(1u), pod(uint32_t(folder.size())), pod(uint32_t(name.size())), pod(1u),
        Blob(8), pod(1u), version == 104 ? pod(offset) : join({Blob(4), pod(uint64_t(offset))}),
        {uint8_t(folder.size())}, folder, Blob(8), pod(uint32_t(data.size()) | (invert ? 0x40000000u : 0)),
        pod(fileOffset), name, data});
}
}
TEST_CASE("Stock object export only stages canonical Tamriel tiles in a new directory", "[synthetic]") {
    TempDir tmp;
    const auto file = tmp.path / "Skyrim - Meshes1.bsa", out = tmp.path / "stock-objects";
    const auto dir = R"(Meshes\Terrain\Tamriel\Objects)";
    const auto good = "Tamriel.16.-16.0.BTO";
    const auto data = join({textBytes("Gamebryo File Format, Version 20.2.0.7\n"), Blob(128, 70)});
    SECTION("An embedded compressed tile is copied unchanged and never overwritten") {
        save(file, archive(105, true, false, data, false, dir, good));
        REQUIRE(StageStockObjectLod(file, out) == 1u);
        const auto tile = out / "tamriel.16.-16.0.bto";
        REQUIRE(fs::file_size(tile) == data.size());
        REQUIRE_THROWS(StageStockObjectLod(file, out));
        std::ifstream in(tile, std::ios::binary);
        Blob read(data.size());
        in.read(reinterpret_cast<char*>(read.data()), static_cast<std::streamsize>(read.size()));
        REQUIRE(in.good());
        CHECK(read == data);
    }
    SECTION("A corrupt compressed payload fails") {
        save(file, archive(105, true, false, data, true, dir, good));
        REQUIRE_THROWS(StageStockObjectLod(file, out));
    }
    SECTION("An unrelated payload fails") {
        save(file, archive(105, false, false, Blob(100), false, dir, good));
        REQUIRE_THROWS(StageStockObjectLod(file, out));
    }
    SECTION("No path escape, other world, nested path, partial number, bad alignment or invented level") {
        unsigned attempt = 0;
        for (auto name : {"..\\evil.bto", "solstheim.4.0.0.bto", "dir\\tamriel.4.0.0.bto",
                          "tamriel.4.0.0junk.bto", "tamriel.8.4.0.bto", "tamriel.32.0.0.bto",
                          "tamriel.16.-0.0.bto", "tamriel.4..4.bto", "tamriel.4.0.0.btt"}) {
            CAPTURE(name);
            save(file, archive(105, false, false, data, false, dir, name));
            const auto stage = tmp.path / ("attempt-" + std::to_string(attempt++));
            REQUIRE_THROWS(StageStockObjectLod(file, stage));
            REQUIRE_FALSE(fs::exists(tmp.path / "evil.bto"));
            REQUIRE((!fs::exists(stage) || fs::is_empty(stage)));
        }
    }
}
TEST_CASE("Selective exterior texture mounts preserve the winning archive and loose priority", "[synthetic][glow]") {
    TempDir tmp;
    const auto base = tmp.path / "base.bsa", mod = tmp.path / "mod.bsa", other = tmp.path / "other.bsa";
    const auto nested = tmp.path / "nested.bsa", bad = tmp.path / "bad.bsa";
    const auto vanilla = textBytes("base"), replacement = textBytes("replacement");
    const std::string canonical = "Data/Textures/Doors/Tower_G.dds";
    const std::string alternate = "textures/doors/lamp_g.dds";
    save(base, archive(104, false, false, vanilla, false, "Textures/Doors", "Tower_G.DDS"));
    save(mod, archive(105, true, false, replacement, false, "Data/Textures/Doors", "tower_g.dds"));
    save(other, archive(105, false, false, vanilla, false, "Textures/Doors", "unwanted.dds"));
    save(nested, archive(104, false, true, vanilla, false, "Textures", "Doors/Lamp_G.dds"));
    save(bad, Blob(40));
    const std::array archives{base, mod, other, nested, bad, tmp.path / "absent.bsa"};
    const std::array files{canonical, alternate, canonical, std::string("textures/absent.dds")};
    auto mount = [&]() {
        VirtualFileSystem vfs;
        vfs.MountLooseRoot(tmp.path);
        vfs.MountOptionalFiles(archives, files);
        return vfs;
    };
    Blob output;
    SourceIdentity stamp;
    auto vfs = mount();
    REQUIRE(vfs.ReadOrMatch(canonical, output, stamp, nullptr) == SourceRead::Read);
    CHECK(output == replacement);
    CHECK_FALSE(vfs.Exists("textures/doors/unwanted.dds"));
    CHECK_FALSE(vfs.Exists("textures/absent.dds"));
    REQUIRE(vfs.ReadFile(alternate, output));
    CHECK(output == vanilla);
    SECTION("A cancelled loader does not mount remaining archives") {
        std::stop_source cancel;
        cancel.request_stop();
        VirtualFileSystem cancelled;
        cancelled.MountOptionalFiles(archives, files, cancel.get_token());
        CHECK_FALSE(cancelled.Exists(canonical));
    }
    SECTION("A replaced archive is re-read on the next activation") {
        fs::rename(mod, tmp.path / "old.bsa");
        save(mod, archive(105, true, false, textBytes("changed"), false, "Textures/Doors", "tower_g.dds"));
        if (stamp.volume) {
            SourceIdentity current;
            CHECK_THROWS(vfs.ReadOrMatch(canonical, output, current, nullptr));
        }
        REQUIRE(mount().ReadFile(canonical, output));
        CHECK(output == textBytes("changed"));
    }
    SECTION("A malformed table leaves a valid lower winner, failed decode cannot reveal it") {
        save(mod, Blob(40));
        REQUIRE(mount().ReadFile(canonical, output));
        CHECK(output == vanilla);
        save(mod, archive(105, true, false, replacement, true, "Textures/Doors", "tower_g.dds"));
        CHECK_FALSE(mount().ReadFile(canonical, output));
    }
    SECTION("A loose override wins and its removal takes effect on the next load") {
        const auto loose = tmp.path / "textures/doors/tower_g.dds";
        fs::create_directories(loose.parent_path());
        save(loose, textBytes("loose"));
        REQUIRE(mount().ReadOrMatch(canonical, output, stamp, nullptr) == SourceRead::Read);
        CHECK(output == textBytes("loose"));
        fs::remove(loose);
        REQUIRE(mount().ReadFile(canonical, output));
        CHECK(output == replacement);
    }
}
TEST_CASE("Large compressed entries retain their exact range and validation when mapped", "[synthetic][bsa-window]") {
    TempDir tmp;
    const auto path = tmp.path / "compressed.bsa";
    constexpr auto key = "meshes/fixture.nif";
    std::mt19937 random(34);
    Blob raw(300123);
    for (auto& b : raw) b = uint8_t(random());
    ArchiveScratch scratch(1u << 20);
    const VirtualFileSystem::OmitRange trim = [](std::span<uint8_t> head, uint64_t size) {
        head[2] = 21;
        return SourceOmit{14, size - 270};
    };
    auto expected = raw;
    VirtualFileSystem::ApplyOmit(trim, expected);
    for (const auto version : {104u, 105u}) {
        CAPTURE(version);
        for (bool corrupt : {false, true}) {
            auto file = archive(version, true, false, raw, corrupt);
            REQUIRE(file.size() > (256u << 10));
            // Trailing bytes must not be included in the mapped entry.
            file.insert(file.end(), 300, 0xab);
            save(path, file);
            VirtualFileSystem files;
            files.MountArchive(path);
            files.Warm(key, &trim);
            Blob mapped, ordinary;
            SourceIdentity first{}, second{};
            const auto read = files.ReadOrMatch(key, ordinary, first, nullptr, &trim);
            CHECK(read == (corrupt ? SourceRead::Failed : SourceRead::Read));
            CHECK(files.ReadOrMatch(key, mapped, second, nullptr, &trim, &scratch) == read);
            CHECK(first == second);
            if (!corrupt) {
                CHECK(mapped == expected);
                CHECK(mapped == ordinary);
            }
            CHECK(fs::remove(path));
        }
    }
}

TEST_CASE("Rolling LZ4 reads preserve the original dictionary, patched header and complete mip tail",
          "[synthetic][vfs][lz4-windows]") {
    TempDir tmp;
    const auto path = tmp.path / "mips.bsa";
    constexpr auto key = "textures/test.dds";
    constexpr size_t window = 256u << 10;
    Blob raw(9 * window + 123);
    std::mt19937 random(54);
    // References in later blocks reach into the header and across every window.
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = i < 65003 || i % 1019 == 0 ? uint8_t(random()) : raw[i - 65003];
    ArchiveScratch scratch(2 * window);
    Blob output;
    SourceIdentity stamp{};
    for (const auto block : {LZ4F_max64KB, LZ4F_max256KB, LZ4F_max4MB}) {
        CAPTURE(block);
        LZ4F_preferences_t options{};
        options.frameInfo.blockMode = LZ4F_blockLinked;
        options.frameInfo.blockSizeID = block;
        options.frameInfo.contentChecksumFlag = LZ4F_contentChecksumEnabled;
        options.frameInfo.blockChecksumFlag = LZ4F_blockChecksumEnabled;
        auto file = archive(105, true, false, raw, false, "textures", "test.dds", &options);
        save(path, file);
        VirtualFileSystem files;
        files.MountArchive(path);
        for (const SourceOmit range : {SourceOmit{}, SourceOmit{0, 128}, SourceOmit{12, 256},
                                      SourceOmit{0, raw.size()}, SourceOmit{128, window - 129},
                                      SourceOmit{128, 2 * window - 128}, SourceOmit{148, 5 * window},
                                      SourceOmit{12, raw.size() - 29}, SourceOmit{500, raw.size()}}) {
            CAPTURE(range.keep, range.skip);
            unsigned calls = 0;
            const SourceOmitRange trim = [&](std::span<uint8_t> header, uint64_t size) {
                ++calls;
                REQUIRE(header.size() == 256);
                REQUIRE(size == raw.size());
                header[2] ^= 255;
                header[240] ^= 255;
                return range;
            };
            auto expected = raw;
            VirtualFileSystem::ApplyOmit(trim, expected);
            REQUIRE(files.ReadOrMatch(key, output, stamp, nullptr, &trim, &scratch) == SourceRead::Read);
            CHECK(calls == 2);
            CHECK((output == expected));
        }
        // The full decoded stream must still pass the frame checksum, even when all its bytes are omitted.
        file.back() ^= 1;
        save(path, file);
        VirtualFileSystem damaged;
        damaged.MountArchive(path);
        const SourceOmitRange drop = [](auto, uint64_t size) { return SourceOmit{0, size}; };
        CHECK(damaged.ReadOrMatch(key, output, stamp, nullptr, &drop, &scratch) == SourceRead::Failed);
    }
}

TEST_CASE("ReadOrMatch patches and omits the same bytes from loose and archived files", "[synthetic][vfs]") {
    using Vfs = VirtualFileSystem;
    TempDir tmp;
    fs::create_directory(tmp.path / "meshes");
    const auto path = tmp.path / "fixture.bsa";
    constexpr auto key = "meshes/fixture.nif";
    ArchiveScratch scratch(4096), small(32);
    for (const unsigned size : {1031u, 31u}) {
        Blob raw(size);
        for (unsigned i = 0; i < size; ++i) raw[i] = uint8_t(i * 37u);
        save(tmp.path / key, raw);
        auto expected = raw;
        expected[3] = 0xab;
        expected.erase(expected.begin() + 8, expected.end() - 7);
        for (const auto source : {"loose", "stored", "compressed"}) {
            CAPTURE(size, source);
            Vfs vfs;
            if (std::string_view(source) == "loose") vfs.MountLooseRoot(tmp.path);
            else {
                // Data after the declared entry must never become part of the returned file.
                save(path, join({archive(105, std::string_view(source) == "compressed", false, raw), Blob(64, 0xcc)}));
                vfs.MountArchive(path);
            }
            unsigned calls = 0;
            const Vfs::OmitRange trim = [&](std::span<uint8_t> head, uint64_t length) {
                ++calls;
                REQUIRE(length == raw.size());
                REQUIRE(head.size() == std::min<size_t>(256, raw.size()));
                CHECK(std::ranges::equal(head, std::span(raw).first(head.size())));
                head[3] = 0xab;
                return Vfs::Omit{8, length - 15};
            };
            unsigned warmed = 0;
            const Vfs::OmitRange watch = [&](std::span<uint8_t> head, uint64_t length) {
                ++warmed;
                CHECK(length == raw.size());
                CHECK(std::ranges::equal(head, std::span(raw).first(std::min<size_t>(256, raw.size()))));
                return Vfs::Omit{8, length - 15};
            };
            vfs.Warm(key, &watch);
            vfs.Warm(key);
            vfs.Warm("meshes/missing.nif", &watch);
            CHECK(warmed == (std::string_view(source) == "compressed" ? 0u : 1u));
            Blob out;
            SourceIdentity id, next;
            REQUIRE(vfs.ReadOrMatch(key, out, id, nullptr, &trim) == SourceRead::Read);
            CHECK(out == expected);
            if (id.volume) {
                out = {42};
                REQUIRE(vfs.ReadOrMatch(key, out, next, &id, &trim) == SourceRead::Identical);
                CHECK(next == id);
                CHECK(out == Blob{42});
            }
            CHECK(calls == 1);
            // The second compressed entry is smaller. Do not expose stale bytes
            // from the first one, even when one of the buffers exceeds its limit.
            for (auto* buffers : {&scratch, &small}) {
                REQUIRE(vfs.ReadOrMatch(key, out, next, nullptr, &trim, buffers) == SourceRead::Read);
                CHECK(out == expected);
                if (id.volume) {
                    out = {42};
                    REQUIRE(vfs.ReadOrMatch(key, out, next, &id, &trim, buffers) == SourceRead::Identical);
                    CHECK(out == Blob{42});
                }
            }
            CHECK(calls == 3);
            for (auto range : {Vfs::Omit{}, Vfs::Omit{8, size - 7}, Vfs::Omit{8, UINT64_MAX}, Vfs::Omit{UINT64_MAX, 1}}) {
                CAPTURE(range.keep, range.skip);
                const Vfs::OmitRange whole = [range](auto, auto) { return range; };
                vfs.Warm(key, &whole);
                out.clear();
                REQUIRE(vfs.ReadOrMatch(key, out, next, nullptr, &whole) == SourceRead::Read);
                CHECK(out == raw);
                REQUIRE(vfs.ReadOrMatch(key, out, next, nullptr, &whole, &scratch) == SourceRead::Read);
                CHECK(out == raw);
            }
        }
    }
}

TEST_CASE("MountArchives preserves load order and reports damaged archives in place", "[synthetic][vfs]") {
    TempDir tmp;
    const auto a = tmp.path / "a.bsa", b = tmp.path / "b.bsa", bad = tmp.path / "bad.bsa", c = tmp.path / "c.bsa";
    save(a, archive(104, false, false, textBytes("first")));
    save(b, archive(105, true, false, textBytes("second")));
    save(c, archive(105, false, false, textBytes("third"), false, "Meshes", "other.nif"));
    save(bad, textBytes("bad archive"));
    for (auto paths : {std::array{a, c, bad, b}, std::array{b, c, bad, a}}) {
        CAPTURE(paths.back());
        VirtualFileSystem serial, batch, strict;
        for (const auto& file : paths) if (file != bad) serial.MountArchive(file);
        const auto errors = batch.MountArchives(paths, false);
        REQUIRE(errors.size() == paths.size());
        CHECK(errors[0].empty());
        CHECK(errors[1].empty());
        CHECK(errors[2].contains(bad.string()));
        CHECK(errors[3].empty());
        batch.MountArchive(c); // More archives leave the tables of the first ones alone.
        for (auto key : {"meshes/fixture.nif", "meshes/other.nif"}) {
            Blob expected, actual;
            REQUIRE(serial.ReadFile(key, expected));
            REQUIRE(batch.ReadFile(key, actual));
            CHECK(actual == expected);
            CHECK(batch.Origin(key) == serial.Origin(key));
        }
        CHECK_THROWS_WITH(strict.MountArchives(paths, true), errors[2]);
    }
}

TEST_CASE("v104/v105 embedded names, codec toggles and VFS priority", "[synthetic]") {
    TempDir tmp;
    const auto first = textBytes("Gamebryo File Format, first");
    Blob second(1u << 20);
    for (size_t i = 0; i < second.size(); ++i) second[i] = static_cast<uint8_t>(i / 29);
    const auto a = tmp.path / "one.bsa", b = tmp.path / "two.bsa";
    Blob output;
    constexpr auto key = "DATA/Meshes/FIXTURE.NIF";
    for (uint32_t version : {104u, 105u}) {
        for (bool byDefault : {false, true}) {
            for (bool invert : {false, true}) {
                save(a, archive(version, byDefault, invert, second));
                BsaReader reader(a);
                REQUIRE(reader.Exists(key));
                REQUIRE(reader.ReadFile(key, output));
                REQUIRE((output == second));
                VirtualFileSystem mounted;
                VirtualFileSystem batch;
                mounted.MountArchive(a);
                const std::array files{a};
                REQUIRE(batch.MountArchives(files, true).front().empty());
                REQUIRE(batch.Exists(key));
                SourceIdentity stamp, seen;
                REQUIRE(batch.ReadOrMatch(key, output, stamp, nullptr) == SourceRead::Read);
                REQUIRE(output == second);
                if (stamp.volume) {
                    REQUIRE(batch.Identify(key, seen));
                    CHECK(seen == stamp);
                }
                uint64_t read{};
                std::array<uint8_t, 51> prefix{};
                const auto tail = [&](std::span<const uint8_t> head, uint64_t size) {
                    CHECK(size == second.size());
                    CHECK(head.size() == prefix.size());
                    CHECK(std::ranges::equal(head, std::span(second).first(prefix.size())));
                    return VirtualFileSystem::FileRange{size - 64, 64};
                };
                Blob selected;
                uint64_t selectedBytes{};
                REQUIRE(batch.ReadSelected(key, prefix, tail, selected, selectedBytes));
                REQUIRE(mounted.ReadSelected(key, prefix, tail, output, read));
                CHECK(selected == output);
                CHECK(selectedBytes == read);
                CHECK(std::ranges::equal(output, std::span(second).last(64)));
                if (byDefault == invert) CHECK(read == prefix.size() + 64 + 1);
                const auto outside = [](auto, auto size) { return VirtualFileSystem::FileRange{size - 2, 3}; };
                CHECK_FALSE(mounted.ReadSelected(key, prefix, outside, output, read));
                CHECK(std::ranges::equal(output, std::span(second).last(64)));
            }
        }
        save(a, archive(version, false, true, first, true));
        REQUIRE_FALSE(BsaReader(a).ReadFile(key, output));
    }
    save(a, archive(104, false, true, first));
    const BsaReader listing(a);
    REQUIRE(listing.FilesIn("DATA/MESHES/") == std::vector<std::string>{"fixture.nif"});
    REQUIRE(listing.FilesIn("mesh").empty());
    REQUIRE(listing.FilesIn("meshes/subfolder").empty());
    REQUIRE_THROWS_AS(listing.FilesIn("../meshes"), std::invalid_argument);
    save(b, archive(105, true, false, second));
    VirtualFileSystem vfs;
    vfs.MountArchive(a);
    vfs.MountArchive(b);
    REQUIRE(vfs.Exists(key));
    REQUIRE(vfs.ReadFile(key, output));
    REQUIRE((output == second));
    SourceIdentity archiveId, checkId;
    REQUIRE(vfs.ReadOrMatch(key, output, archiveId, nullptr) == SourceRead::Read);
    CHECK(output == second);
    if (archiveId.volume) {
        output.clear();
        REQUIRE(vfs.ReadOrMatch(key, output, checkId, &archiveId) == SourceRead::Identical);
        CHECK(output.empty());
        CHECK(archiveId.archiveRange != 0);
        CHECK(archiveId.archiveFlags != 0);
        auto wrongEntry = archiveId;
        wrongEntry.archiveRange++;
        REQUIRE(vfs.ReadOrMatch(key, output, checkId, &wrongEntry) == SourceRead::Read);
        CHECK(output == second);
    }
    VirtualFileSystem reversed;
    reversed.MountArchive(b);
    reversed.MountArchive(a);
    REQUIRE(reversed.ReadOrMatch(key, output, checkId, &archiveId) == SourceRead::Read);
    CHECK(output == first);
    if (archiveId.volume) {
        fs::rename(a, tmp.path / "moved.bsa");
        save(a, archive(104, false, true, first));
        REQUIRE_THROWS_AS(reversed.ReadOrMatch(key, output, checkId, &archiveId), std::runtime_error);
    }
    for (auto name : {"high", "low"}) {
        auto root = tmp.path / name;
        fs::create_directories(root / "meshes");
        save(root / "meshes/fixture.nif", textBytes(name));
        vfs.MountLooseRoot(root);
    }
    REQUIRE(vfs.ReadFile(key, output));
    REQUIRE((output == textBytes("high")));
    {
        std::array<uint8_t, 3> head{};
        uint64_t read{};
        REQUIRE(vfs.ReadSelected(key, head, [](auto, auto) { return VirtualFileSystem::FileRange{1, 3}; }, output, read));
        CHECK(output == textBytes("igh"));
        CHECK(read == 4);
        REQUIRE(vfs.ReadSelected(key, head, [](auto, auto) { return VirtualFileSystem::FileRange{0, 2}; }, output, read));
        CHECK(output == textBytes("hi"));
        CHECK(read == 3);
        const auto huge = [](auto, auto) { return VirtualFileSystem::FileRange{2, UINT64_MAX}; };
        CHECK_FALSE(vfs.ReadSelected(key, head, huge, output, read));
        CHECK_FALSE(vfs.ReadSelected("..\\fixture.nif", head, huge, output, read));
        CHECK(output == textBytes("hi"));
    }
    SourceIdentity looseId;
    REQUIRE(vfs.ReadOrMatch(key, output, looseId, &archiveId) == SourceRead::Read);
    CHECK(output == textBytes("high"));
    if (looseId.volume) {
        REQUIRE(vfs.ReadOrMatch(key, output, checkId, &looseId) == SourceRead::Identical);
        CHECK(looseId.archiveRange == 0);
        CHECK(looseId.archiveFlags == 0);
        auto sameSize = tmp.path / "high/meshes/fixture.nif";
        auto originalTime = fs::last_write_time(sameSize);
        // A replacement with identical length and restored mtime must still miss.
        fs::rename(sameSize, tmp.path / "previous.nif");
        save(sameSize, textBytes("test"));
        fs::last_write_time(sameSize, originalTime);
        REQUIRE(vfs.ReadOrMatch(key, output, checkId, &looseId) == SourceRead::Read);
        CHECK(output == textBytes("test"));
        REQUIRE(vfs.ReadOrMatch(key, output, looseId, nullptr) == SourceRead::Read);
        // Allow a clock tick before changing only the content and NTFS change time.
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        save(sameSize, textBytes("high"));
        fs::last_write_time(sameSize, originalTime);
        REQUIRE(vfs.ReadOrMatch(key, output, checkId, &looseId) == SourceRead::Read);
        CHECK(output == textBytes("high"));
    }
    REQUIRE_FALSE(vfs.Exists("../high/meshes/fixture.nif"));
    REQUIRE_FALSE(vfs.ReadFile("meshes/missing.nif", output));
    REQUIRE((output == textBytes("high")));
}




TEST_CASE("Profile discovery sees priority winners before the full loose asset scan", "[synthetic][profile-ready]") {
    TempDir tmp;
    std::vector<fs::path> roots;
    for (unsigned i = 0; i < 10; ++i) {
        const auto& root = roots.emplace_back(tmp.path / std::to_string(i));
        fs::create_directories(root / "Seasons");
        fs::create_directories(root / "BaseObjectSwapper/Backup");
        fs::create_directories(root / "Meshes/Rocks");
        save(root / "Early.esp", textBytes("plugin"));
        save(root / "Legacy_SWAP.ini", textBytes("legacy"));
        save(root / "Seasons/Rules_WIN.ini", textBytes("season"));
        save(root / "BaseObjectSwapper/Pines_SWAP.ini", textBytes("swap"));
        save(root / "BaseObjectSwapper/ash_SWAP.ini", textBytes("second"));
        save(root / "BaseObjectSwapper/Fir_swap.ini", textBytes("ignored"));
        save(root / "BaseObjectSwapper/Backup/Old_SWAP.ini", textBytes("ignored"));
        save(root / "Meshes/Rocks/one.nif", textBytes("asset"));
    }
    for (size_t n : {2u, 10u}) {
        VirtualFileSystem vfs;
        unsigned calls{};
        const std::array<std::string_view, 3> folders{"seasons", "meshes", "baseobjectswapper"};
        vfs.MountIndexedLooseRoots(std::span(roots).first(n), folders, [&] {
            ++calls;
            CHECK(vfs.IndexedLoose().at("early.esp") == roots.front() / "Early.esp");
            CHECK(vfs.IndexedLoose().at("seasons\\rules_win.ini") == roots.front() / "Seasons/Rules_WIN.ini");
            CHECK(vfs.IndexedLoose().at("baseobjectswapper\\pines_swap.ini") == roots.front() / "BaseObjectSwapper/Pines_SWAP.ini");
            CHECK_FALSE(vfs.IndexedLoose().contains("baseobjectswapper\\backup\\old_swap.ini"));
            const auto legacy = BaseSwaps::Files(SwapVersion::v35, vfs.IndexedLoose());
            REQUIRE(legacy.size() == 1);
            CHECK(legacy.front().name == "Legacy_SWAP.ini");
            const auto swaps = BaseSwaps::Files(SwapVersion::v40, vfs.IndexedLoose());
            REQUIRE(swaps.size() == 2);
            CHECK(swaps.front().path == roots.front() / "BaseObjectSwapper/Pines_SWAP.ini");
            CHECK(swaps.front().version == SwapVersion::v40);
            CHECK(swaps.back().name == "ash_SWAP.ini");
            CHECK_FALSE(vfs.IndexedLoose().contains("meshes\\rocks\\one.nif"));
        });
        CHECK(calls == 1);
        CHECK(vfs.IndexedLoose().at("meshes\\rocks\\one.nif") == roots.front() / "Meshes/Rocks/one.nif");
    }
}

TEST_CASE("Skyrim VR is built for before it runs", "[synthetic][masters][vr]") {
    TempDir tmp;
    const auto data = tmp.path / "Data";
    fs::create_directories(data);
    for (const auto* name : {"Skyrim.esm", "Update.esm", "Dawnguard.esm", "HearthFires.esm", "Dragonborn.esm", "SkyrimVR.esm"})
        save(data / name, tes4(1, {}));
    save(data / "Light.esl", tes4(0x201, {}));
    save(data / "Flagged.esp", tes4(0x200, {"Skyrim.esm"}));
    save(data / "NoMaster.esp", tes4(0, {"Skyrim.esm", "Absent.esm"}));
    save(data / "NeedsThat.esp", tes4(0, {"NoMaster.esp"}));
    save(data / "Mod.esp", tes4(0, {"Skyrim.esm", "Light.esl"}));
    std::ofstream(tmp.path / "plugins.txt") << "*Light.esl\n*Flagged.esp\n*NeedsThat.esp\n*NoMaster.esp\n*Mod.esp\n";
    Mo2Options options;
    options.gameData = data;
    options.pluginLists = tmp.path;
    options.vrOrder = tmp.path / "loaded.txt";
    const auto names = [&] {
        VirtualFileSystem vfs;
        std::vector<std::string> result;
        for (const auto& path : MountMo2Profile(vfs, options).plugins) result.push_back(NormalizeVirtualPath(path.filename().string()));
        return result;
    };
    using Names = std::vector<std::string>;
    CHECK(names() == Names{"skyrim.esm", "update.esm", "dawnguard.esm", "hearthfires.esm", "dragonborn.esm", "skyrimvr.esm", "light.esl", "flagged.esp", "mod.esp"});
    // The list only settles the masters.
    std::ofstream(*options.vrOrder) << "skyrim.esm\nupdate.esm\ndragonborn.esm\nhearthfires.esm\ndawnguard.esm\nskyrimvr.esm\nother.esp\n";
    CHECK(names() == Names{"skyrim.esm", "update.esm", "dragonborn.esm", "hearthfires.esm", "dawnguard.esm", "skyrimvr.esm", "light.esl", "flagged.esp", "mod.esp"});
    std::ofstream(tmp.path / "plugins.txt") << "*Dawnguard.esm\n*Dragonborn.esm\n*Mod.esp\n*Light.esl\n";
    CHECK(names() == Names{"skyrim.esm", "update.esm", "dragonborn.esm", "hearthfires.esm", "dawnguard.esm", "skyrimvr.esm", "light.esl", "mod.esp"});
}

TEST_CASE("Missing masters skip records without shifting full or light Tamriel slots", "[synthetic][masters]") {
    TempDir tmp;
    const auto data = tmp.path / "Data";
    fs::create_directories(data);
    std::ofstream(tmp.path / "plugins.txt") << "*ccGone.esl\n*USSEP.esp\n*BrokenLight.esp\n*Later.esp\n*Last.esp\n";
    save(data / "Skyrim.esm", join({tes4(1, {}),
        top("WRLD", record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel")))),
        top("STAT", record("STAT", 0x830, 0, sub("MODL", zstr("rock.nif")))),
        wrld({}, record("CELL", 0x820, 0, sub("XCLC", Blob(12))))}));
    // Either deletion would destroy the valid placements below if any broken records leaked through.
    save(data / "USSEP.esp", join({tes4(1, {"Skyrim.esm", "ccGone.esl"}),
        top("WRLD", record("WRLD", 0x3c, 0x20, {}))}));
    save(data / "BrokenLight.esp", join({tes4(0x200, {"Skyrim.esm", "Other.esm"}),
        top("STAT", record("STAT", 0x830, 0x20, {}))}));
    save(data / "Later.esp", join({tes4(0, {"Skyrim.esm", "USSEP.esp"}),
        wrld({}, children(0x820, 9, ref(0x02000901, 0, 0x830, 1, 2)))}));
    save(data / "Last.esp", join({tes4(0x200, {"Skyrim.esm"}),
        wrld({}, children(0x820, 9, ref(0x01000902, 0, 0x830, 1, 2)))}));
    Mo2Options options;
    options.gameData = data;
    options.pluginLists = tmp.path;
    options.lenient = true;
    VirtualFileSystem vfs;
    const auto profile = MountMo2Profile(vfs, options);
    REQUIRE(profile.plugins.size() == 5);
    REQUIRE(profile.skipped.size() == 1);
    CHECK(profile.skipped.front().contains("ccgone.esl"));
    std::vector<std::string> warnings;
    const auto worlds = EnumerateWorldspaces(profile.plugins, {}, &warnings);
    REQUIRE(warnings == std::vector<std::string>{"USSEP.esp (missing master ccGone.esl)",
                                                 "BrokenLight.esp (missing master Other.esm)"});
    REQUIRE(worlds.size() == 1);
    CHECK(worlds.front().refCount == 2);
    CHECK(FindWorldspaceId(profile.plugins, "Tamriel") == 0x3c);
    const auto scan = ScanWorldspace(profile.plugins);
    REQUIRE(scan.instances.size() == 2);
    CHECK(scan.instances[0].formId == 0x02000901);
    CHECK(scan.instances[1].formId == 0xfe001902);
    CHECK(scan.instances[0].baseFormId == 0x830);
    CHECK(scan.instances[1].baseFormId == 0x830);
}

TEST_CASE("Later masters use local MAST order and preserve override order and WRLD owner", "[synthetic][masters]") {
    TempDir tmp;
    const std::vector<fs::path> files{tmp.path / "Skyrim.esm", tmp.path / "Early.esp", tmp.path / "Pad.esl",
                                      tmp.path / "Later.esm", tmp.path / "Light.esp"};
    const auto world = [](uint32_t id, const char* edid) {
        return top("WRLD", record("WRLD", id, 0, sub("EDID", zstr(edid))));
    };
    const auto model = [](uint32_t id, const char* path) {
        return top("STAT", record("STAT", id, 0, sub("MODL", zstr(path))));
    };
    save(files[0], join({tes4(1, {}), world(0x3c, "Tamriel"),
                         wrld({}, record("CELL", 0x820, 0, sub("XCLC", Blob(12))))}));
    // Local master 1 is light slot 1. Local master 2 is full slot 2. Self is full slot 1.
    save(files[1], join({tes4(0, {"Skyrim.esm", "Light.esp", "LATER.esm"}),
        world(0x01000800, "EarlyName"), model(0x02000830, "early.nif"),
        wrld({}, children(0x820, 9, join({ref(0x03000900, 0, 0x01000830, 1, 2),
                                          ref(0x05000901, 0, 0x02000830, 1, 2)})))}));
    save(files[2], tes4(0, {}));
    save(files[3], join({tes4(1, {"Skyrim.esm"}), model(0x01000830, "late.nif")}));
    save(files[4], join({tes4(0x200, {"Skyrim.esm"}), model(0x01000830, "light.nif"),
                        world(0x01000800, "LightWorld")}));
    std::vector<std::string> warnings;
    const auto worlds = EnumerateWorldspaces(files, {}, &warnings);
    CHECK(warnings.empty());
    REQUIRE(worlds.size() == 2);
    CHECK(worlds[1].ownerPlugin == "Light.esp");
    CHECK(FindWorldspaceId(files, "LightWorld") == 0xfe001800);
    CHECK(ScanWorldspace(files, 0xfe001800).worldspaceEditorId == "LightWorld");
    const auto scan = ScanWorldspace(files);
    REQUIRE(scan.instances.size() == 2);
    CHECK(scan.instances[0].formId == 0x01000900);
    CHECK(scan.instances[0].baseFormId == 0xfe001830);
    CHECK(scan.instances[1].formId == 0x01000901);
    CHECK(scan.instances[1].baseFormId == 0x02000830);
    CHECK(scan.meshes[scan.instances[1].meshIndex].path == "meshes\\late.nif");
}

TEST_CASE("Plugin lists and MAST names match Data filenames in UTF-8 and Windows ANSI", "[synthetic][masters]") {
    TempDir tmp;
    const auto data = tmp.path / "Data";
    fs::create_directories(data);
    const auto master = data / L"Caf\u00e9.esm";
    const auto patch = data / L"\u96ea.esp";
    std::string name = "CAF\xc3\x89.ESM";
    SECTION("UTF-8 with a BOM and different letter case") {}
    SECTION("System ANSI") {
        // The test executable uses the system ACP. Production tools have UTF-8 manifests.
        name = master.filename().string();
        if (fs::path(name) != master.filename()) SKIP("The system code page cannot encode this fixture");
    }
    std::ofstream(tmp.path / "plugins.txt", std::ios::binary) << "\xef\xbb\xbf*" << name << "\r\n*\xe9\x9b\xaa.esp\r\n";
    save(master, join({tes4(1, {}), top("WRLD", record("WRLD", 0x810, 0, sub("EDID", zstr("Old"))))}));
    save(patch, join({tes4(0, {name}), top("WRLD", record("WRLD", 0x810, 0, sub("EDID", zstr("Updated"))))}));
    Mo2Options options;
    options.gameData = data;
    options.pluginLists = tmp.path;
    VirtualFileSystem vfs;
    const auto profile = MountMo2Profile(vfs, options);
    REQUIRE(profile.plugins == std::vector<fs::path>{master, patch});
    CHECK(FindWorldspaceId(profile.plugins, "Updated") == 0x810);
    CHECK(ScanWorldspace(profile.plugins, 0x810).worldspaceEditorId == "Updated");
}

TEST_CASE("MO2 overlay resolves loose, archived and implicit plugin winners", "[synthetic]") {
    TempDir tmp;
    const auto root = tmp.path, profile = root / "profiles/test", stock = root / "Stock Game/Data";
    const auto high = root / "mods/High", low = root / "mods/Low", overwrite = root / "overwrite";
    fs::create_directories(profile);
    for (const auto& dir : {stock, high, low, overwrite}) fs::create_directories(dir / "Meshes");
    std::ofstream(profile / "modlist.txt") << "+High\n-Disabled\n*DLC\n+ignored_separator\n+Low\n";
    std::ofstream(profile / "plugins.txt") << "*Late.esp\n*Early.esm\n*DynDOLOD.esp\nDisabled.esp\n";
    std::ofstream(profile / "loadorder.txt") << "Skyrim.esm\nccTest.esl\nEarly.esm\nLate.esp\nDynDOLOD.esp\n";
    for (auto name : {"Skyrim.esm","ccTest.esl","Disabled.esp"}) save(stock / name, {});
    for (auto name : {"Early.esm","Late.esp","DynDOLOD.esp"}) save(low / name, {});
    save(high / "Late.esp", {});
    save(high / "Skyrim - Meshes0.bsa", archive(105, false, false, textBytes("stock")));
    save(low / "Early.bsa", archive(105, false, false, textBytes("early")));
    save(low / "Late - Textures.bsa", archive(105, false, false, textBytes("late")));
    save(low / "Disabled.bsa", archive(105, false, false, textBytes("disabled")));
    save(low / "Meshes/priority.nif", textBytes("low"));
    save(high / "Meshes/priority.nif", textBytes("high"));
    save(high / "Meshes/other.nif", textBytes("high"));
    save(overwrite / "Meshes/other.nif", textBytes("overwrite"));
    VirtualFileSystem vfs;
    auto config = MountMo2Profile(vfs, {root, "test", {}, false});
    CHECK(config.modCount == 2);
    CHECK(config.archiveCount == 3);
    CHECK(config.omittedRecords == std::vector<std::string>{"dyndolod.esp"});
    REQUIRE(config.plugins == std::vector<fs::path>{stock / "Skyrim.esm", stock / "ccTest.esl", low / "Early.esm",
                                                    high / "Late.esp", low / "DynDOLOD.esp"});
    Blob output;
    REQUIRE(vfs.ReadFile("Meshes/Priority.nif", output));
    CHECK(output == textBytes("high"));
    REQUIRE(vfs.ReadFile("Meshes/other.nif", output));
    CHECK(output == textBytes("overwrite"));
    REQUIRE(vfs.ReadFile("Meshes/fixture.nif", output));
    CHECK(output == textBytes("late"));
}

TEST_CASE("The Data folder alone gives the same profile, and a damaged one still loads", "[synthetic]") {
    TempDir tmp;
    const auto game = tmp.path / "Skyrim", data = game / "Data", lists = tmp.path / "lists";
    fs::create_directories(data / "Meshes/rocks");
    fs::create_directories(data / "Textures");
    fs::create_directories(lists);
    std::ofstream(game / "Skyrim.ccc") << "ccTest.esl\nccAbsent.esl\n";
    // A master after an ordinary plugin loads before it, and a leftover order file means nothing here.
    std::ofstream(lists / "plugins.txt") << "*Late.esp\n*Early.esm\n*Gone.esp\n*sub/odd.esp\nDisabled.esp\n";
    std::ofstream(lists / "loadorder.txt") << "Late.esp\nSkyrim.esm\n";
    for (auto name : {"Skyrim.esm", "ccTest.esl", "Disabled.esp", "Early.esm", "Late.esp"}) save(data / name, {});
    save(data / "Early.bsa", archive(105, false, false, textBytes("early")));
    save(data / "Late.bsa", archive(105, false, false, textBytes("late")));
    save(data / "Meshes/rocks/one.nif", textBytes("loose"));
    save(data / "Meshes/top.nif", textBytes("top"));
    Mo2Options options;
    options.gameData = data;
    options.pluginLists = lists;
    {
        VirtualFileSystem strict;
        CHECK_THROWS(MountMo2Profile(strict, options));
    }
    options.lenient = true;
    VirtualFileSystem vfs;
    auto profile = MountMo2Profile(vfs, options);
    REQUIRE(profile.plugins == std::vector<fs::path>{data / "Skyrim.esm", data / "ccTest.esl", data / "Early.esm", data / "Late.esp"});
    CHECK(profile.archiveCount == 2);
    CHECK(profile.skipped.size() == 2);
    Blob output;
    REQUIRE(vfs.ReadFile("meshes/rocks/one.nif", output));
    CHECK(output == textBytes("loose"));
    REQUIRE(vfs.ReadFile("meshes/top.nif", output));
    CHECK(output == textBytes("top"));
    REQUIRE(vfs.ReadFile("meshes/fixture.nif", output));
    CHECK(output == textBytes("late"));
    CHECK(vfs.Origin("meshes/fixture.nif").filename() == "Late.bsa");
    CHECK(vfs.Origin("Meshes/top.nif").filename() == "top.nif");
    CHECK(vfs.Origin("meshes/none.nif").empty());

    save(data / "Late.bsa", textBytes("not an archive"));
    VirtualFileSystem damaged;
    profile = MountMo2Profile(damaged, options);
    CHECK(profile.archiveCount == 1);
    CHECK(profile.skipped.size() == 3);
    options.lenient = false;
    std::ofstream(lists / "plugins.txt") << "*Late.esp\n";
    VirtualFileSystem strict;
    CHECK_THROWS(MountMo2Profile(strict, options));
}

TEST_CASE("Skyrim.ccc non-cc plugins and implicit MAST masters activate like TESDataHandler", "[synthetic][masters]") {
    TempDir tmp;
    const auto game = tmp.path / "Skyrim", data = game / "Data", lists = tmp.path / "lists";
    fs::create_directories(data);
    fs::create_directories(lists);

    // 1. Custom non-'cc' plugin in Skyrim.ccc (e.g. USSEP or pack entry) activates without '*' in plugins.txt.
    save(data / "Skyrim.esm", tes4(0x1, {}));
    save(data / "Unofficial Skyrim Special Edition Patch.esp", tes4(0x1, {"Skyrim.esm"}));
    save(data / "RSkyrimChildren.esm", tes4(0x1, {"Skyrim.esm"}));
    save(data / "ChildMod.esp", tes4(0x0, {"Skyrim.esm", "Unofficial Skyrim Special Edition Patch.esp"}));
    save(data / "Disabled.esp", tes4(0x0, {"Skyrim.esm"}));

    std::ofstream(game / "Skyrim.ccc") << "  Unofficial Skyrim Special Edition Patch.esp  \n";
    std::ofstream(lists / "plugins.txt") << "*RSkyrimChildren.esm\n*ChildMod.esp\nDisabled.esp\n";

    Mo2Options options;
    options.gameData = data;
    options.pluginLists = lists;
    {
        VirtualFileSystem vfs;
        const auto profile = MountMo2Profile(vfs, options);
        REQUIRE(profile.plugins == std::vector<fs::path>{
            data / "Skyrim.esm",
            data / "Unofficial Skyrim Special Edition Patch.esp",
            data / "RSkyrimChildren.esm",
            data / "ChildMod.esp"
        });
    }

    // 1b. Non-ESM-flagged .esp in Skyrim.ccc still activates unconditionally without '*' in plugins.txt,
    //     while real ESM-flagged masters stay ahead of non-master .esp files (matching TESDataHandler).
    save(data / "PlainCccPatch.esp", tes4(0x0, {"Skyrim.esm"}));
    save(data / "StandaloneChild.esp", tes4(0x0, {"Skyrim.esm"}));
    std::ofstream(game / "Skyrim.ccc") << "PlainCccPatch.esp\n";
    std::ofstream(lists / "plugins.txt") << "*RSkyrimChildren.esm\n*StandaloneChild.esp\n";
    {
        VirtualFileSystem vfs;
        const auto profile = MountMo2Profile(vfs, options);
        REQUIRE(profile.plugins == std::vector<fs::path>{
            data / "Skyrim.esm",
            data / "RSkyrimChildren.esm",
            data / "PlainCccPatch.esp",
            data / "StandaloneChild.esp"
        });
    }

    // 1c. In MO2 profile mode (!plain), a Skyrim.ccc .esp omitted from loadorder.txt inserts right after base ESMs,
    //     including when loadorder.txt is empty/missing (base ESMs stay ahead of Skyrim.ccc).
    {
        const auto mo2 = tmp.path / "MO2", prof = mo2 / "profiles" / "Default", stock = mo2 / "Stock Game" / "Data";
        fs::create_directories(prof);
        fs::create_directories(stock);
        save(stock / "Skyrim.esm", tes4(0x1, {}));
        save(stock / "Update.esm", tes4(0x1, {"Skyrim.esm"}));
        save(stock / "Unofficial Skyrim Special Edition Patch.esp", tes4(0x0, {"Skyrim.esm", "Update.esm"}));
        save(stock / "RegularMod.esp", tes4(0x0, {"Skyrim.esm"}));
        std::ofstream(mo2 / "Stock Game" / "Skyrim.ccc") << "  Unofficial Skyrim Special Edition Patch.esp\n";
        std::ofstream(prof / "modlist.txt") << "";
        std::ofstream(prof / "loadorder.txt") << "Skyrim.esm\nUpdate.esm\nRegularMod.esp\n";
        std::ofstream(prof / "plugins.txt") << "*RegularMod.esp\n";
        Mo2Options mo2Opts;
        mo2Opts.directory = mo2;
        mo2Opts.profile = "Default";
        {
            VirtualFileSystem vfs;
            const auto profile = MountMo2Profile(vfs, mo2Opts);
            REQUIRE(profile.plugins == std::vector<fs::path>{
                stock / "Skyrim.esm",
                stock / "Update.esm",
                stock / "Unofficial Skyrim Special Edition Patch.esp",
                stock / "RegularMod.esp"
            });
        }
        // Empty loadorder.txt: base ESMs must still precede Skyrim.ccc entries.
        std::ofstream(prof / "loadorder.txt", std::ios::trunc);
        {
            VirtualFileSystem vfs;
            const auto profile = MountMo2Profile(vfs, mo2Opts);
            REQUIRE(profile.plugins == std::vector<fs::path>{
                stock / "Skyrim.esm",
                stock / "Update.esm",
                stock / "Unofficial Skyrim Special Edition Patch.esp",
                stock / "RegularMod.esp"
            });
        }
    }

    // 2. Even without Skyrim.ccc, an active plugin's existing MAST master activates implicitly
    //    and preserves its relative plugins.txt slot when listed without '*'. Unreferenced Disabled.esp stays off.
    fs::remove(game / "Skyrim.ccc");
    std::ofstream(lists / "plugins.txt")
        << "Unofficial Skyrim Special Edition Patch.esp\n"
        << "*RSkyrimChildren.esm\n"
        << "*ChildMod.esp\n"
        << "Disabled.esp\n";
    {
        VirtualFileSystem vfs;
        const auto profile = MountMo2Profile(vfs, options);
        REQUIRE(profile.plugins == std::vector<fs::path>{
            data / "Skyrim.esm",
            data / "Unofficial Skyrim Special Edition Patch.esp",
            data / "RSkyrimChildren.esm",
            data / "ChildMod.esp"
        });
    }

    // 3. Even when completely absent from plugins.txt, transitive MAST masters still activate in master order.
    save(data / "BaseMaster.esm", tes4(0x1, {"Skyrim.esm"}));
    save(data / "Unofficial Skyrim Special Edition Patch.esp", tes4(0x1, {"Skyrim.esm", "BaseMaster.esm"}));
    std::ofstream(lists / "plugins.txt") << "*RSkyrimChildren.esm\n*ChildMod.esp\nDisabled.esp\n";
    {
        VirtualFileSystem vfs;
        const auto profile = MountMo2Profile(vfs, options);
        REQUIRE(profile.plugins.size() == 5);
        CHECK(profile.plugins[0] == data / "Skyrim.esm");
        CHECK(profile.plugins[4] == data / "ChildMod.esp");
        const auto has = [&](const char* name) {
            return std::ranges::find(profile.plugins, data / name) != profile.plugins.end();
        };
        CHECK(has("Unofficial Skyrim Special Edition Patch.esp"));
        CHECK(has("BaseMaster.esm"));
        CHECK(has("RSkyrimChildren.esm"));
        CHECK_FALSE(has("Disabled.esp"));
    }
}

TEST_CASE("CGID packed transforms, filenames and exact-length validation", "[synthetic][cgid]") {
    TempDir tmp;
    const auto file = tmp.path / "MyxWorldx-013y0024.WIN.cgid";
    const auto path = zstr("Landscape/Grass/Test.nif");
    std::array<uint16_t,16> lanes{0xbc00,0x4000,0x4200,0x3800, // -1,2,3; brightness .5
                                  0,0xbc00,0,0, 0x3c00,0,0,0x3c00, 0,0x3400,0,0};
    const auto header = join({pod(1u), pod(uint32_t(path.size())), path, pod(160.f),
                              pod(0xfe123456u), {1,1,0}, pod(1u)});
    const auto batch = join({pod(std::array<float,6>{-49153,98306,3,30,30,30}),
                             pod(0xababababu), pod(1u), pod(16u)});
    const auto valid = join({header, batch, pod(lanes)});
    save(file, valid);
    CgidCellGrass cell;
    std::string error;
    REQUIRE(ParseCgidFile(file, cell, &error));
    CHECK(cell.worldspaceName == "MyxWorld");
    CHECK(cell.cellX == -13);
    CHECK(cell.cellY == 24);
    REQUIRE(cell.shapes.size() == 1);
    const auto &shape = cell.shapes.front();
    CHECK(shape.meshPath == "Landscape/Grass/Test.nif");
    CHECK(shape.distance == 160.f);
    CHECK(shape.formId == 0xfe123456u);
    CHECK(shape.flags == std::array<uint8_t,3>{1,1,0});
    REQUIRE(shape.instances.size() == 1);
    CHECK(cell.totalInstances == 1);
    CHECK(shape.instances[0].pos == std::array<float,3>{-49153,98306,3});
    CHECK(shape.instances[0].rotation == std::array<float,9>{0,-1,0, 1,0,0, 0,0,1});
    CHECK(shape.instances[0].brightness == .5f);
    CHECK(shape.instances[0].scaleVariation == .25f);

    // The first two batches contain one instance each. With a stride
    // of three the second shape starts with a skipped instance.
    const auto selected = tmp.path / "MyxWorldx-013y0024.aut.cgid";
    auto pair = Blob(header.begin() + 4, header.end() - 4);
    auto lane = [&](uint16_t z) {
        auto v = lanes;
        v[2] = z;
        return pod(v);
    };
    const auto data = join({pod(3u), pair, pod(2u), batch, lane(0x3c00), batch, lane(0x4000),
                            pair, pod(0u), pair, pod(3u), batch, lane(0x4200), batch, lane(0x4400),
                            batch, lane(0x4500)});
    save(selected, data);
    int32_t x{}, y{};
    for (uint32_t stride = 1; stride <= 16; ++stride) {
        CAPTURE(stride);
        std::vector<float> heights, expected;
        std::vector<size_t> counts;
        VisitCgidSamples(selected, stride, x, y, [&](const auto& mesh, size_t count, auto instances) {
            CHECK(mesh == "Landscape/Grass/Test.nif");
            counts.push_back(count);
            for (const auto& v : instances) {
                CHECK(v.pos[0] == -49153.f);
                CHECK(v.pos[1] == 98306.f);
                CHECK(v.brightness == .5f);
                CHECK(v.yawX == 0.f);
                CHECK(v.yawY == -1.f);
                CHECK(v.scaleVariation == .25f);
                heights.push_back(v.pos[2]);
            }
        });
        CHECK(x == -13);
        CHECK(y == 24);
        CHECK(counts == std::vector<size_t>{2, 0, 3});
        for (unsigned i = 0; i < 5; i += stride) expected.push_back(float(i + 1));
        CHECK(heights == expected);
    }
    const CgidShapeVisitor discard = [](const auto&, size_t, auto) {};
    CHECK_THROWS(VisitCgidSamples(selected, 0, x, y, discard));
    for (size_t word = 0; word < 16; ++word) {
        auto damaged = data;
        const uint16_t nan = 0x7e01;
        // Even a field the cooker doesn't use on a tuft it doesn't keep.
        std::memcpy(damaged.data() + damaged.size() - 32 + 2 * word, &nan, sizeof(nan));
        save(selected, damaged);
        CHECK_THROWS(VisitCgidSamples(selected, 8, x, y, discard));
    }
    CHECK(fs::remove(selected));

    auto malformed = tmp.path / "MyxWorldx0000y0000.cgid";
    for (size_t n = 0; n < valid.size(); ++n) {
        save(malformed, {valid.begin(), valid.begin() + n});
        REQUIRE_FALSE(ParseCgidFile(malformed, cell, &error));
        REQUIRE_FALSE(error.empty());
    }
    for (auto offset : {size_t(0), size_t(4), size_t(8 + path.size() - 1), header.size() + 32}) {
        auto corrupt = valid;
        corrupt[offset] = 0xff;
        save(malformed, corrupt);
        REQUIRE_FALSE(ParseCgidFile(malformed, cell, &error));
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        for (auto invalid : {0x7c00u, 0xfc00u, 0x7e01u, 0xffffu}) {
            CAPTURE(i, invalid);
            auto bad = lanes;
            bad[i] = uint16_t(invalid);
            save(malformed, join({header, batch, pod(bad)}));
            REQUIRE_FALSE(ParseCgidFile(malformed, cell, &error));
            CHECK(error.find("Non-finite grass instance") != std::string::npos);
        }
    }
    auto limits = lanes;
    limits[2] = 0x7bff; // largest finite half
    limits[3] = 0x8000; // negative zero
    limits[14] = 1;
    limits[15] = 0x8001;
    save(malformed, join({header, batch, pod(limits)}));
    REQUIRE(ParseCgidFile(malformed, cell, &error));
    const auto &edge = cell.shapes.at(0).instances.at(0);
    CHECK(edge.pos[2] == 65504.f);
    CHECK(std::signbit(edge.brightness));
    CHECK(edge.extra == std::array<float,2>{0x1p-24f, -0x1p-24f});
    save(malformed, join({valid, {0}}));
    REQUIRE_FALSE(ParseCgidFile(malformed, cell, &error));
    auto scan = ScanGrassCacheDirectory(tmp.path, "myxworld");
    REQUIRE(scan.errors.size() == 1);
    CHECK(scan.cells.size() == 1);
    CHECK(scan.parsedFiles == 1);
    CHECK(scan.totalShapes == 1);
    CHECK(scan.totalInstances == 1);
    CHECK(scan.uniqueMeshPaths == std::vector<std::string>{"landscape\\grass\\test.nif"});

    for (auto invalid : {"x0000y0000.cgid", "Tamrielx-001y.cgid", "Tamrielx4y-1x.cgid",
                         "Tamrielx999999999999y0.cgid", "Tamrielx0y0.wrong.cgid"})
        CHECK_FALSE(ParseCgidFilename(invalid, cell.worldspaceName, cell.cellX, cell.cellY));
}

TEST_CASE("Static point lights resolve winning LIGH and REFR records independently of XEMI", "[synthetic][static-lights]") {
    TempDir tmp;
    const auto base = tmp.path / "Base.esm", patch = tmp.path / "Patch.esl";
    auto lamp = [](uint32_t id, uint32_t options, uint32_t radius = 256, float fade = 1.f,
                   const Blob& extra = {}) {
        const auto data = join({pod(-1), pod(radius), {200, 140, 90, 0}, pod(options), pod(1.f), Blob(28)});
        return record("LIGH", id, 0x40000, join({sub("DATA", data), sub("FNAM", pod(fade)), extra}));
    };
    auto cell = [](const Blob& placements) {
        return wrld({}, join({record("CELL", 0x820, 0, sub("XCLC", Blob(12))), children(0x820, 9, placements)}));
    };
    const auto adjustment = join({sub("XRDS", pod(-100.f)),
                                   sub("XLIG", join({pod(0.f), pod(.5f), pod(0.f), pod(1.f)}))});
    save(base, join({tes4(1, {}),
        top("STAT", record("STAT", 0x840, 0, sub("MODL", zstr("house.nif")))),
        top("LIGH", join({lamp(0x810, 0), lamp(0x811, 0), lamp(0x812, 0), lamp(0x813, 0),
                          lamp(0x814, 0), lamp(0x815, 0), lamp(0x816, 0), lamp(0x817, 0),
                          lamp(0x818, 0), lamp(0x819, 0)})),
        cell(join({
            ref(0x900, 0, 0x810, 4, 5), ref(0x901, 0, 0x810, 1, 2), ref(0x902, 0, 0x810, 1, 2),
            ref(0x903, 0, 0x810, 1, 2), ref(0x904, 0, 0x810, 1, 2), ref(0x905, 0, 0x810, 1, 2),
            ref(0x906, 0, 0x810, -1, 2), // position outside the winning cell
            ref(0x907, 0, 0x810, 1, 2, join({adjustment, adjustment})),
            ref(0x908, 0, 0x810, 1, 2, sub("XRDS", pod(-512.f))),
            ref(0x909, 0, 0x810, 1, 2, sub("XRDS", pod(std::numeric_limits<float>::infinity()))),
            ref(0x90a, 0, 0x810, 1, 2, sub("XLIG", Blob(12))),
            ref(0x90b, 0, 0x810, 1, 2, sub("VMAD", {})),
            ref(0x911, 0, 0x811, 4, 5), ref(0x912, 0, 0x812, 4, 5), ref(0x913, 0, 0x813, 4, 5),
            ref(0x914, 0, 0x814, 4, 5), ref(0x915, 0, 0x815, 4, 5), ref(0x916, 0, 0x816, 4, 5),
            ref(0x917, 0, 0x817, 4, 5), ref(0x918, 0, 0x818, 4, 5), ref(0x919, 0, 0x819, 4, 5),
            ref(0x920, 0, 0x840, 4, 5, sub("XEMI", pod(0x812u)))
        }))}));
    save(patch, join({tes4(0, {"Base.esm"}),
        wrld({}, children(0x820, 9, join({
            ref(0x01000809, 0, 0x810, 42, 73),
            ref(0x900, 0x60000, 0x810, 9, 7, adjustment),
            ref(0x901, 0x800, 0x810, 1, 2), record("REFR", 0x902, 0x20, {}),
            ref(0x903, 0, 0x810, 1, 2, sub("XESP", join({pod(0x911u), Blob(4)}))),
            ref(0x904, 0, 0x810, 1, 2, sub("XEMI", pod(0x812u)))
        }))),
        top("CELL", children(0x853, 9, ref(0x905, 0, 0x810, 1, 2))),
        top("LIGH", join({
            lamp(0x810, 9, 512, 1.25f), record("LIGH", 0x811, 0x20, {}),
            lamp(0x812, 4), lamp(0x813, 2), lamp(0x814, 0x20), lamp(0x815, 0x200),
            lamp(0x816, 0x1000), lamp(0x817, 0, 256, 1.f, sub("VMAD", {})),
            lamp(0x818, 0, 256, 1.f, sub("FNAM", pod(1.f))), lamp(0x819, 0, 0)
        }))}));
    const auto ordinary = ScanWorldspace({base, patch});
    REQUIRE(ordinary.staticLights.empty());
    EmittanceCatalog emi;
    const auto scan = ScanWorldspace({base, patch}, 0x3c, {}, nullptr, nullptr, nullptr, nullptr,
                                     false, false, &emi, nullptr, true);
    REQUIRE(scan.instances == ordinary.instances);
    REQUIRE(scan.instances.size() == 1);
    REQUIRE(emi.sources.size() == 1);
    CHECK(emi.sources[0].sourceFormId == 0x812u); // Color source despite being a negative light.
    const std::vector<StaticLight> expected{
        {0x900, 0x810, {9.f, 7.f, 1.f}, 412.f, {200, 140, 90, 255}, 1.75f},
        {0xfe000809u, 0x810, {42.f, 73.f, 1.f}, 512.f, {200, 140, 90, 255}, 1.25f}
    };
    CHECK(scan.staticLights == expected);
    const auto lightsOnly = ScanWorldspace({base, patch}, 0x3c, {}, nullptr, nullptr, nullptr, nullptr,
                                           false, false, nullptr, nullptr, true);
    CHECK(lightsOnly.staticLights == expected);
}

TEST_CASE("Vanilla Tamriel static lights include adjusted campfires", "[corpus][static-lights]") {
    const fs::path esm = R"(D:\Lorerim\Stock Game\Data\Skyrim.esm)";
    if (!fs::exists(esm)) SKIP("Missing " << esm);
    const auto scan = ScanWorldspace({esm}, 0x3cu, {}, nullptr, nullptr, nullptr, nullptr,
                                     false, false, nullptr, nullptr, true);
    std::cout << "Tamriel Skyrim.esm fixed exterior lights: " << scan.staticLights.size() << '\n';
    REQUIRE(std::ranges::all_of(scan.staticLights, ValidStaticLight));
    const auto fire = std::ranges::find(scan.staticLights, 0x15a60u, &StaticLight::formId);
    REQUIRE(fire != scan.staticLights.end());
    CHECK(fire->baseFormId == 0xaf8bau);
    CHECK(std::abs(fire->radius - 520.5271f) < 0.001f);
    CHECK(std::abs(fire->fade - 1.35f) < 0.001f);
}

TEST_CASE("XEMI external emittance resolves REGN/WTHR/LIGH, serializes SEMI, and evaluates time-of-day", "[synthetic][emittance]") {
    TempDir tmp;
    const auto base = tmp.path / "Base.esm";
    const auto patch = tmp.path / "Patch.esp";

    auto makeLigh = [](uint32_t id, uint8_t r, uint8_t g, uint8_t b, uint32_t flags = 0) {
        Blob data(48, 0);
        data[8] = r; data[9] = g; data[10] = b; data[11] = 0;
        return record("LIGH", id, flags, sub("DATA", data));
    };
    auto makeWthr = [](uint32_t id, std::array<std::array<uint8_t, 4>, 4> effectColors, uint32_t flags = 0) {
        Blob nam0(17u * 16u, 0);
        for (size_t phase = 0; phase < 4; ++phase) {
            const size_t o = 9u * 16u + phase * 4u;
            nam0[o + 0] = effectColors[phase][0];
            nam0[o + 1] = effectColors[phase][1];
            nam0[o + 2] = effectColors[phase][2];
            nam0[o + 3] = effectColors[phase][3];
        }
        return record("WTHR", id, flags, sub("NAM0", nam0));
    };
    auto makeRegn = [](uint32_t id, std::initializer_list<std::array<uint32_t, 3>> entries, uint32_t flags = 0) {
        Blob rdwt;
        for (const auto& e : entries)
            rdwt = join({rdwt, pod(e[0]), pod(e[1]), pod(e[2])});
        return record("REGN", id, flags, sub("RDWT", rdwt));
    };

    const uint32_t kStatHouse = 0x800u;
    const uint32_t kWthrWhiterun = 0x810u;
    const uint32_t kWthrWinterhold = 0x811u;
    const uint32_t kWthrSecondary = 0x812u;
    const uint32_t kRegnWhiterun = 0x820u;
    const uint32_t kRegnWinterhold = 0x821u;
    const uint32_t kLighCampfire = 0x830u;
    const uint32_t kLighDeleted = 0x831u;

    const std::array<std::array<uint8_t, 4>, 4> whiterunColors{{
        {120, 88, 28, 255}, {0, 0, 0, 255}, {180, 120, 36, 255}, {242, 176, 55, 255}
    }};
    const std::array<std::array<uint8_t, 4>, 4> winterholdColors{{
        {30, 70, 70, 255}, {0, 0, 0, 255}, {48, 120, 120, 255}, {72, 170, 170, 255}
    }};
    const std::array<std::array<uint8_t, 4>, 4> secondaryColors{{
        {10, 10, 10, 255}, {10, 10, 10, 255}, {10, 10, 10, 255}, {10, 10, 10, 255}
    }};

    save(base, join({
        tes4(1, {}),
        top("STAT", record("STAT", kStatHouse, 0, sub("MODL", zstr("architecture\\whiterun\\house.nif")))),
        top("LIGH", join({
            makeLigh(kLighCampfire, 226, 140, 63),
            makeLigh(kLighDeleted, 255, 0, 255)
        })),
        top("WTHR", join({
            makeWthr(kWthrWhiterun, whiterunColors),
            makeWthr(kWthrWinterhold, winterholdColors),
            makeWthr(kWthrSecondary, secondaryColors)
        })),
        top("REGN", join({
            // Zero weather entry must be skipped; highest chance (80 vs 20) wins.
            makeRegn(kRegnWhiterun, {{0u, 100u, 0u}, {kWthrSecondary, 20u, 0u}, {kWthrWhiterun, 80u, 0u}}),
            makeRegn(kRegnWinterhold, {{kWthrSecondary, 100u, 0u}})
        })),
        wrld({}, join({
            record("CELL", 0x900u, 0, sub("XCLC", join({pod(0), pod(0), Blob(4)}))),
            children(0x900u, 9, join({
                ref(0x1001u, 0, kStatHouse, 100.f, 200.f, sub("XEMI", pod(kRegnWhiterun))),
                ref(0x1002u, 0, kStatHouse, 300.f, 200.f, sub("XEMI", pod(kRegnWinterhold))),
                ref(0x1003u, 0, kStatHouse, 500.f, 200.f, sub("XEMI", pod(kLighCampfire))),
                ref(0x1004u, 0, kStatHouse, 700.f, 200.f, sub("XEMI", pod(kLighDeleted))),
                ref(0x1005u, 0, kStatHouse, 900.f, 200.f)
            }))
        }))
    }));

    // Patch overrides Winterhold region weather to kWthrWinterhold and deletes kLighDeleted.
    save(patch, join({
        tes4(0, {"Base.esm"}),
        top("LIGH", record("LIGH", kLighDeleted, 0x20, {})),
        top("REGN", makeRegn(kRegnWinterhold, {{kWthrWinterhold, 90u, 0u}, {kWthrSecondary, 10u, 0u}}))
    }));

    EmittanceCatalog emittance;
    auto scan = ScanWorldspace({base, patch}, 0x3cu, {}, nullptr, nullptr, nullptr, nullptr, false, false, &emittance);
    REQUIRE(scan.instances.size() == 5u);
    REQUIRE(emittance.loadOrderHash == scan.loadOrderHash);
    REQUIRE(emittance.worldspaceFormId == 0x3cu);
    REQUIRE(emittance.sources.size() == 3u); // kRegnWhiterun, kRegnWinterhold, kLighCampfire
    REQUIRE(emittance.assignments.size() == 3u); // 0x1001, 0x1002, 0x1003 (deleted & unlinked excluded)

    auto findSource = [&](uint32_t placementId) -> const EmittanceSource* {
        for (const auto& a : emittance.assignments) {
            if (a.placementFormId == placementId) {
                REQUIRE(a.sourceIndex >= 1u);
                REQUIRE(a.sourceIndex <= emittance.sources.size());
                return &emittance.sources[a.sourceIndex - 1u];
            }
        }
        return nullptr;
    };

    const auto* wr = findSource(0x1001u);
    const auto* wh = findSource(0x1002u);
    const auto* cf = findSource(0x1003u);
    REQUIRE(wr != nullptr);
    REQUIRE(wh != nullptr);
    REQUIRE(cf != nullptr);
    CHECK(findSource(0x1004u) == nullptr);
    CHECK(findSource(0x1005u) == nullptr);

    CHECK(wr->sourceFormId == kRegnWhiterun);
    CHECK(wr->kind == static_cast<uint32_t>(EmittanceKind::Region));
    CHECK(wr->colors == whiterunColors);

    CHECK(wh->sourceFormId == kRegnWinterhold);
    CHECK(wh->kind == static_cast<uint32_t>(EmittanceKind::Region));
    CHECK(wh->colors == winterholdColors);

    CHECK(cf->sourceFormId == kLighCampfire);
    CHECK(cf->kind == static_cast<uint32_t>(EmittanceKind::Light));
    for (size_t phase = 0; phase < 4; ++phase)
        CHECK(cf->colors[phase] == std::array<uint8_t, 4>{226, 140, 63, 255});

    // Binary SEMI round-trip & validation.
    const auto semiPath = tmp.path / "world.semi";
    SaveEmittanceCatalog(semiPath, emittance);
    const auto loaded = LoadEmittanceCatalog(semiPath, scan.loadOrderHash, 0x3cu);
    CHECK(loaded == emittance);
    CHECK_THROWS(LoadEmittanceCatalog(semiPath, scan.loadOrderHash ^ 1u, 0x3cu));
    CHECK_THROWS(LoadEmittanceCatalog(semiPath, scan.loadOrderHash, 0x3du));

    // Truncated SEMI must fail cleanly.
    std::ifstream in(semiPath, std::ios::binary);
    Blob raw((std::istreambuf_iterator<char>(in)), {});
    REQUIRE(raw.size() > 16u);
    const auto badPath = tmp.path / "bad.semi";
    save(badPath, {raw.begin(), raw.end() - 1});
    CHECK_THROWS(LoadEmittanceCatalog(badPath, scan.loadOrderHash, 0x3cu));
    raw[0] ^= 0xFFu;
    save(badPath, raw);
    CHECK_THROWS(LoadEmittanceCatalog(badPath, scan.loadOrderHash, 0x3cu));

    // Time-of-day weight & linear RGB evaluation.
    const auto wMidnight = ComputeEmittanceTimeWeights(0.0f);
    CHECK(wMidnight == std::array<float, 4>{0.f, 0.f, 0.f, 1.f});
    CHECK(ComputeEmittanceTimeWeights(24.0f) == wMidnight);
    CHECK(ComputeEmittanceTimeWeights(-2.0f) == wMidnight);
    CHECK(ComputeEmittanceTimeWeights(12.0f) == std::array<float, 4>{0.f, 1.f, 0.f, 0.f});
    CHECK(ComputeEmittanceTimeWeights(6.25f) == std::array<float, 4>{1.f, 0.f, 0.f, 0.f});
    CHECK(ComputeEmittanceTimeWeights(19.0f) == std::array<float, 4>{0.f, 0.f, 1.f, 0.f});

    const auto wrNoon = EvaluateEmittanceLinearRgb(*wr, 12.0f);
    const auto wrNight = EvaluateEmittanceLinearRgb(*wr, 0.0f);
    const auto whNight = EvaluateEmittanceLinearRgb(*wh, 0.0f);
    const auto cfNoon = EvaluateEmittanceLinearRgb(*cf, 12.0f);
    const auto cfNight = EvaluateEmittanceLinearRgb(*cf, 0.0f);

    CHECK(wrNoon == std::array<float, 3>{0.f, 0.f, 0.f});
    CHECK(wrNight[0] > wrNight[1]);
    CHECK(wrNight[1] > wrNight[2]);
    CHECK(whNight[1] > whNight[0]);
    CHECK(whNight[2] > whNight[0]);
    CHECK(cfNoon == cfNight);
    CHECK(cfNoon[0] > cfNoon[1]);
    CHECK(cfNoon[1] > cfNoon[2]);
}

TEST_CASE("AnimationCatalog (world.sani) serializes, round-trips, and rejects invalid entries", "[synthetic][animation]") {
    TempDir tmp;
    AnimationCatalog cat;
    cat.loadOrderHash = 0x1122334455667788ull;
    cat.worldspaceFormId = 0x3cu;
    cat.parts.push_back({12u, 0u, (1ull << 3) | (1ull << 7), {{10.f, 20.f, 30.f}, {0.f, 1.f, 0.f}, -0.8f, 0.25f}});
    cat.parts.push_back({4u, kAnimPartWholeMesh, 0x7ull, {{0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}, 1.25f, 0.0f}});

    const auto path = tmp.path / "world.sani";
    SaveAnimationCatalog(path, cat);
    const auto loaded = LoadAnimationCatalog(path, cat.loadOrderHash, 0x3cu);
    REQUIRE(loaded.parts.size() == 2u);
    CHECK(loaded.parts[0].meshIndex == 4u);
    CHECK(loaded.parts[0].flags == kAnimPartWholeMesh);
    CHECK(loaded.parts[1].meshIndex == 12u);
    CHECK(loaded.parts[1].submeshMask == ((1ull << 3) | (1ull << 7)));
    CHECK(loaded.parts[1].spin == cat.parts[0].spin);

    CHECK_THROWS(LoadAnimationCatalog(path, cat.loadOrderHash ^ 1u, 0x3cu));
    CHECK_THROWS(LoadAnimationCatalog(path, cat.loadOrderHash, 0x3du));

    std::ifstream in(path, std::ios::binary);
    Blob raw((std::istreambuf_iterator<char>(in)), {});
    REQUIRE(raw.size() == 24u + 2u * 48u);
    const auto bad = tmp.path / "bad.sani";
    save(bad, {raw.begin(), raw.end() - 1});
    CHECK_THROWS(LoadAnimationCatalog(bad, cat.loadOrderHash, 0x3cu));
    raw[0] ^= 0xFFu;
    save(bad, raw);
    CHECK_THROWS(LoadAnimationCatalog(bad, cat.loadOrderHash, 0x3cu));

    AnimationCatalog invalid = cat;
    invalid.parts[0].spin.omega = 0.0f;
    CHECK_THROWS(SaveAnimationCatalog(bad, invalid));
    invalid = cat;
    invalid.parts[0].spin.axis[1] = 0.0f; // zero-length axis
    CHECK_THROWS(SaveAnimationCatalog(bad, invalid));
}

TEST_CASE("Distant FX allowlist rejects atmospheric clutter and FxCatalog round-trips with checksum", "[synthetic][fx]") {
    // Strict allowlist: waterfalls, rapids, fires/campfires/bonfires accepted.
    CHECK(ClassifyDistantFxPath("meshes\\effects\\fxwaterfallbodytall_nw.nif") == DistantFxKind::Waterfall);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\fxwaterfallskirtslope.nif") == DistantFxKind::Waterfall);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\fxwaterfallthin512x128.nif") == DistantFxKind::Waterfall);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\fxrapidsfallsline01.nif") == DistantFxKind::Rapids);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\fxfirewithembers01.nif") == DistantFxKind::Fire);
    CHECK(ClassifyDistantFxPath("meshes\\clutter\\common\\campfire01burning.nif") == DistantFxKind::Fire);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\bonfire01.nif") == DistantFxKind::Fire);
    CHECK(ClassifyDistantFxPath("Meshes/Architecture/Solitude/Clutter/SLighthouseFire.NIF") == DistantFxKind::FireGlow);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\fxsolitudelighthouseglow.nif") == DistantFxKind::FireGlow);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\mgmagicfirepillarsmall.nif") == DistantFxKind::FireGlow);
    CHECK(ClassifyDistantFxPath("meshes\\clutter\\giant\\giantcampfire01burningnoland.nif") == DistantFxKind::FireGlow);
    CHECK(ClassifyDistantFxPath("meshes\\architecture\\riften\\rtwarehouse01.nif") == DistantFxKind::Window);
    CHECK(ClassifyDistantFxPath("meshes\\water\\tundrastreamtransition01.nif") == DistantFxKind::Rapids);
    CHECK(ClassifyDistantFxPath("meshes\\effects\\fxwaterfallskirtslopenomist.nif") == DistantFxKind::Waterfall);
    CHECK_FALSE(IsEligibleDistantFxPath("meshes\\architecture\\riften\\rtwarehouse01_lod.nif"));
    CHECK_FALSE(IsEligibleDistantFxPath("meshes\\effects\\fxsolitudelighthousebeam.nif"));
    CHECK_FALSE(IsEligibleDistantFxPath("meshes\\effects\\fxwaterfallskirtslopemist.nif"));

    // Strict denylist: fog, mist, smoke, spray, snow, clouds, birds, fish, beams, markers, windowglow rejected.
    for (std::string_view deny : {
             "meshes\\effects\\fxmistlow01.nif",
             "meshes\\effects\\fxfogplanes01.nif",
             "meshes\\effects\\fxsmokechimney01.nif",
             "meshes\\effects\\fxwaterfallmist01.nif",
             "meshes\\effects\\fxwaterfallspray01.nif",
             "meshes\\effects\\fxwaterfallthin512x128mist.nif",
             "meshes\\effects\\fxsnowblowing01.nif",
             "meshes\\sky\\cloudmountain01.nif",
             "meshes\\effects\\fxsunbeam01.nif",
             "meshes\\effects\\fxfirefly01.nif",
             "meshes\\effects\\fxwaterfallsalmon01.nif",
             "meshes\\architecture\\whiterun\\wrlodwindowglow01.nif",
             "meshes\\markers\\xmarker.nif",
             "meshes\\architecture\\whiterun\\wrclutter\\wrbrazier01.nif"
         }) {
        INFO(deny);
        CHECK_FALSE(IsEligibleDistantFxPath(deny));
    }

    CHECK_FALSE(IsDisallowedFxTexturePath("textures\\effects\\nwf_falls.dds"));
    CHECK_FALSE(IsDisallowedFxTexturePath("textures\\embershd\\mx_embers_g.dds"));
    CHECK(IsDisallowedFxTexturePath("textures\\effects\\blank.dds"));
    CHECK(IsDisallowedFxTexturePath("textures\\embershd\\mx_smoke02.dds"));
    CHECK(IsDisallowedFxTexturePath("textures\\effects\\fxsteamthinanim.dds"));
    CHECK(IsDisallowedFxTexturePath("textures\\effects\\vaportilenormal_n.dds"));

    TempDir tmp;
    FxCatalog cat;
    cat.loadOrderHash = 0xDEADBEEFCAFE1234ull;
    cat.worldspaceFormId = 0x3Cu;
    cat.textureSize = 4u;
    FxTextureSlice tex;
    tex.path = "textures\\effects\\nwf_falls.dds";
    tex.rgba.assign(4u * 4u * 4u, 200u);
    cat.textures.push_back(std::move(tex));
    FxMaterial mat;
    mat.flags = kFxFlagDoubleSided | kFxFlagLit;
    mat.sourceSlice = 1u;
    mat.uvScroll[1] = -0.85f;
    cat.materials.push_back(mat);
    cat.vertices = {
        {{0, 0, 0}, {0, -1, 0}, {0, 0}, 0xFFFFFFFFu},
        {{100, 0, 0}, {0, -1, 0}, {1, 0}, 0xFFFFFFFFu},
        {{0, 0, 100}, {0, -1, 0}, {0, 1}, 0xFFFFFFFFu},
    };
    cat.indices = {0, 1, 2};
    cat.submeshes.push_back({0u, 0u, 3u, 0u, 3u, {0, 0, 0}, {0, 0, 0}, {100, 0, 100}});
    cat.assets.push_back({5u, static_cast<uint32_t>(DistantFxKind::Waterfall), 0u, 1u, {50, 0, 50}, 75.f});
    cat.instances.push_back({0x12345u, 0u, {1000.f, 2000.f, 300.f}, {0, 0, 0.5f}, 1.25f, 0, 0, 0u, 0u});

    const auto sfxPath = tmp.path / "world.sfx";
    SaveFxCatalog(sfxPath, cat);
    const auto loaded = LoadFxCatalog(sfxPath, cat.loadOrderHash, 0x3Cu);
    CHECK(loaded == cat);

    CHECK_THROWS(LoadFxCatalog(sfxPath, cat.loadOrderHash ^ 1ull, 0x3Cu));
    CHECK_THROWS(LoadFxCatalog(sfxPath, cat.loadOrderHash, 0x04000800u));

    std::ifstream in(sfxPath, std::ios::binary);
    Blob raw((std::istreambuf_iterator<char>(in)), {});
    REQUIRE(raw.size() > 32u);
    const auto bad = tmp.path / "bad.sfx";
    save(bad, {raw.begin(), raw.end() - 1});
    CHECK_THROWS(LoadFxCatalog(bad, cat.loadOrderHash, 0x3Cu));
    raw.back() ^= 0x55u;
    save(bad, raw);
    CHECK_THROWS(LoadFxCatalog(bad, cat.loadOrderHash, 0x3Cu));
}

TEST_CASE("Tamriel CGID records end at EOF and match their stored world bounds", "[corpus][cgid]") {
    const fs::path dir = R"(D:\Lorerim\mods\LoreRim - Grass Cache\grass)";
    if (!fs::is_directory(dir)) SKIP("LoreRim grass cache unavailable");
    auto scan = ScanGrassCacheDirectory(dir, "Tamriel", 100);
    INFO((scan.errors.empty() ? "" : scan.errors.front()));
    REQUIRE(scan.errors.empty());
    REQUIRE(scan.parsedFiles == 100);
    REQUIRE(scan.cells.size() == 100);
    uint64_t visited = 0, outsideCell = 0, outsideBatch = 0;
    unsigned cellsWithSpill = 0;
    for (const auto &cell : scan.cells) {
        const auto before = outsideCell;
        for (const auto &s : cell.shapes)
            for (const auto &b : s.batches)
                for (const auto &i : std::span(s.instances).subspan(b.firstInstance, b.instanceCount)) {
                    ++visited;
                    bool inside = true;
                    for (unsigned k = 0; k < 3; ++k)
                        inside &= std::abs(i.pos[k] - b.center[k]) <= b.halfExtent[k];
                    outsideBatch += !inside;
                    const float x = cell.cellX * 4096.f, y = cell.cellY * 4096.f;
                    outsideCell += i.pos[0] < x || i.pos[0] > x + 4096 || i.pos[1] < y || i.pos[1] > y + 4096;
                }
        cellsWithSpill += outsideCell != before;
    }
    REQUIRE(visited > 0);
    CHECK(visited == scan.totalInstances);
    CHECK(outsideBatch == 0);
    std::cout << "CGID sample " << scan.parsedFiles << " files, " << scan.totalShapes << " shapes, "
              << scan.uniqueMeshPaths.size() << " paths, " << visited << " placements, " << outsideCell
              << " outside filename bounds across " << cellsWithSpill << " cells, " << outsideBatch
              << " outside stored batch bounds\n";
}

TEST_CASE("EnumerateWorldspaces and ResolveWorldspaceSpec discover exterior, DLC, ESL, and excluded worlds", "[synthetic][multiworld]") {
    TempDir tmp;
    const auto base = tmp.path / "Skyrim.esm";
    const auto dlc = tmp.path / "Dragonborn.esm";
    const auto esl = tmp.path / "TinyIsle.esl";
    const auto patch = tmp.path / "Patch.esp";

    auto makeWorld = [](uint32_t id, std::string_view edid, uint32_t wrldFlags, uint8_t dataFlags,
                        uint32_t parentWorld, uint16_t parentUse, const Blob& grid) {
        Blob body;
        if (!edid.empty()) body = join({body, sub("EDID", zstr(edid))});
        if (parentWorld) {
            body = join({body, sub("WNAM", pod(parentWorld)), sub("PNAM", pod(parentUse))});
        }
        if (dataFlags) body = join({body, sub("DATA", Blob{dataFlags})});
        return join({record("WRLD", id, wrldFlags, body),
                     group(pod(id), 1, group(pod(0u), 4, group(pod(0u), 5, grid)))});
    };
    auto extCell = [](uint32_t cellId, int32_t cx, int32_t cy, bool hasLand, const Blob& refs) {
        Blob child = refs;
        if (hasLand) child = join({record("LAND", cellId + 0x100u, 0, Blob(16)), child});
        return join({record("CELL", cellId, 0, sub("XCLC", join({pod(cx), pod(cy), Blob(4)}))),
                     children(cellId, 9, child)});
    };

    save(base, join({
        tes4(1, {}),
        top("STAT", record("STAT", 0x830, 0, sub("MODL", zstr("rock.nif")))),
        top("WRLD", join({
            makeWorld(0x3c, "Tamriel", 0, 0, 0, 0,
                      join({extCell(0x820, 0, 0, true, join({ref(0x900, 0, 0x830, 10, 20), ref(0x901, 0, 0x830, 30, 40)})),
                            extCell(0x821, 1, 0, false, ref(0x902, 0, 0x830, 4200, 20))})),
            // Child world inheriting LOD from Tamriel -> NOT a standalone candidate.
            makeWorld(0x1a26f, "WhiterunWorld", 0, 0, 0x3c, 0x03,
                      extCell(0x830, 5, -1, false, ref(0x910, 0, 0x830, 21000, -3000))),
            // Small-world flag (DATA & 0x01) -> NOT a candidate.
            makeWorld(0x1b000, "SmallArena", 0, 0x01, 0, 0,
                      extCell(0x840, 0, 0, true, ref(0x920, 0, 0x830, 10, 10))),
            // Out of [-128, 127] active cell mask window -> flagged outOfActiveCellWindow.
            makeWorld(0x1c000, "FarWorld", 0, 0, 0, 0,
                      extCell(0x850, 200, 0, true, ref(0x930, 0, 0x830, 200.f * 4096.f, 0.f))),
            // Deleted world -> omitted completely.
            record("WRLD", 0x1d000, 0x20, sub("EDID", zstr("DeletedWorld")))
        }))
    }));
    save(dlc, join({
        tes4(1, {"Skyrim.esm"}),
        top("WRLD", makeWorld(0x01000800, "DLC2SolstheimWorld", 0, 0, 0, 0,
                              extCell(0x01000820, 10, 12, true,
                                      join({ref(0x01000900, 0, 0x830, 41000, 50000),
                                            ref(0x01000901, 0, 0x830, 41500, 50200)}))))
    }));
    save(esl, join({
        tes4(0x200, {"Skyrim.esm"}),
        top("WRLD", makeWorld(0x01000800, "TinyIsleWorld", 0, 0, 0, 0,
                              extCell(0x01000820, -4, 3, true, ref(0x01000900, 0, 0x830, -15000, 13000))))
    }));
    // Patch deletes one Solstheim ref and leaves the other active.
    save(patch, join({
        tes4(0, {"Skyrim.esm", "Dragonborn.esm"}),
        top("WRLD", join({
            record("WRLD", 0x01000800, 0, sub("EDID", zstr("DLC2SolstheimWorld"))),
            group(pod(0x01000800u), 1, group(pod(0u), 4, group(pod(0u), 5,
                children(0x01000820, 9, record("REFR", 0x01000901, 0x20, {})))))
        }))
    }));

    const std::vector<fs::path> plugins{base, dlc, esl, patch};
    const auto worlds = EnumerateWorldspaces(plugins);
    REQUIRE(worlds.size() == 6u);
    CHECK(worlds[0].formId == 0x3cu); // Tamriel always sorted first

    auto find = [&](uint32_t id) -> const WorldspaceSummary& {
        auto it = std::ranges::find(worlds, id, &WorldspaceSummary::formId);
        REQUIRE(it != worlds.end());
        return *it;
    };

    const auto& tam = find(0x3cu);
    CHECK(tam.editorId == "Tamriel");
    CHECK(tam.cellCount == 2u);
    CHECK(tam.landCellCount == 1u);
    CHECK(tam.refCount == 3u);
    CHECK(tam.hasLodCandidate);
    CHECK_FALSE(tam.outOfActiveCellWindow);

    const auto& sol = find(0x01000800u);
    CHECK(sol.editorId == "DLC2SolstheimWorld");
    CHECK(sol.cellCount == 1u);
    CHECK(sol.landCellCount == 1u);
    CHECK(sol.refCount == 1u); // one deleted by Patch.esp
    CHECK(sol.hasLodCandidate);

    const auto& tiny = find(0xfe000800u);
    CHECK(tiny.editorId == "TinyIsleWorld");
    CHECK(tiny.refCount == 1u);
    CHECK(tiny.hasLodCandidate);

    CHECK_FALSE(find(0x1a26fu).hasLodCandidate);
    CHECK_FALSE(find(0x1b000u).hasLodCandidate);
    CHECK(find(0x1c000u).outOfActiveCellWindow);
    CHECK_FALSE(find(0x1c000u).hasLodCandidate);

    // ResolveWorldspaceSpec supports EditorID (case-insensitive), 0x hex, 8-char hex, decimal, and optional "all".
    for (const auto& w : worlds)
        CHECK(FindWorldspaceId(plugins, w.editorId) == w.formId);
    CHECK(FindWorldspaceId(plugins, "dlc2solstheimworld") == 0x01000800u);
    CHECK_THROWS(FindWorldspaceId(plugins, "DeletedWorld"));
    CHECK_THROWS(FindWorldspaceId(plugins, "DoesNotExist"));
    CHECK(ResolveWorldspaceSpec(worlds, "tamriel") == 0x3cu);
    CHECK(ResolveWorldspaceSpec(worlds, "dlc2solstheimworld") == 0x01000800u);
    CHECK(ResolveWorldspaceSpec(worlds, "TinyIsleWorld") == 0xfe000800u);
    CHECK(ResolveWorldspaceSpec(worlds, "0x01000800") == 0x01000800u);
    CHECK(ResolveWorldspaceSpec(worlds, "FE000800") == 0xfe000800u);
    CHECK(ResolveWorldspaceSpec(worlds, "60") == 0x3cu);
    CHECK(ResolveWorldspaceSpec(worlds, "all", true) == 0u);
    CHECK_THROWS(ResolveWorldspaceSpec(worlds, "all", false));
    CHECK_THROWS(ResolveWorldspaceSpec(worlds, "DoesNotExist"));

    // ScanWorldspace captures winning worldspaceEditorId for both full and ESL worldspaces.
    const auto scanSol = ScanWorldspace(plugins, 0x01000800u);
    CHECK(scanSol.worldspaceFormId == 0x01000800u);
    CHECK(scanSol.worldspaceEditorId == "DLC2SolstheimWorld");
    CHECK(scanSol.instances.size() == 1u);

    const auto scanEsl = ScanWorldspace(plugins, 0xfe000800u);
    CHECK(scanEsl.worldspaceFormId == 0xfe000800u);
    CHECK(scanEsl.worldspaceEditorId == "TinyIsleWorld");
    CHECK(scanEsl.instances.size() == 1u);

    // The last override and omitted plugins must agree with full enumeration.
    const std::array<std::string, 1> omitted{"patch.esp"};
    save(patch, join({tes4(0, {"Skyrim.esm", "Dragonborn.esm"}),
                      top("WRLD", record("WRLD", 0x01000800, 0, sub("EDID", zstr("Tamriel"))))}));
    CHECK_THROWS(FindWorldspaceId(plugins, "tamriel"));
    CHECK(FindWorldspaceId(plugins, "tamriel", omitted) == 0x3cu);
    CHECK(FindWorldspaceId(plugins, "DLC2SolstheimWorld", omitted) == 0x01000800u);
    CHECK_THROWS(FindWorldspaceId(plugins, "DLC2SolstheimWorld"));
    save(patch, join({tes4(0, {"Skyrim.esm", "Dragonborn.esm"}),
                      top("WRLD", record("WRLD", 0x01000800, 0x20, {}))}));
    CHECK_THROWS(FindWorldspaceId(plugins, "DLC2SolstheimWorld"));
    CHECK(FindWorldspaceId(plugins, "tamriel") == 0x3cu);

    // Isolate broken optional worlds at known WRLD and child group boundaries.
    // The ordinary strict scanner must still reject the same malformed data.
    save(patch, join({tes4(0, {"Skyrim.esm", "Dragonborn.esm"}),
                      top("WRLD", join({
                          record("WRLD", 0x02000abc, 0, Blob{1, 2}),
                          makeWorld(0x02000abd, "BadCells", 0, 0, 0, 0, Blob{1, 2}),
                          makeWorld(0x02000abe, "StillHere", 0, 0, 0, 0,
                                    extCell(0x02000ac0, 2, 3, true, ref(0x02000ac1, 0, 0x830, 10, 20))),
                          record("WRLD", 0x1a26f, 0, sub("EDID", zstr("WhiterunWorld")))
                      }))}));
    CHECK_THROWS(EnumerateWorldspaces(plugins));
    std::vector<std::string> warnings;
    const auto recovered = EnumerateWorldspaces(plugins, {}, &warnings);
    REQUIRE(warnings.size() == 2);
    CHECK(warnings.front().contains("Patch.esp WRLD 02000ABC"));
    CHECK(warnings.back().contains("Patch.esp WRLD 02000ABD"));
    CHECK_THROWS(ResolveWorldspaceSpec(recovered, "BadCells"));
    CHECK(ResolveWorldspaceSpec(recovered, "StillHere") == 0x02000abe);

    // FindWorldspaceId and WorldScan must also honor lenient mode when an unrelated WRLD is malformed.
    CHECK_THROWS(FindWorldspaceId(plugins, "DLC2SolstheimWorld"));
    std::vector<std::string> idWarnings;
    CHECK(FindWorldspaceId(plugins, "StillHere", {}, &idWarnings) == 0x02000abe);
    REQUIRE(idWarnings.size() == 1);
    CHECK(idWarnings.front().contains("Patch.esp WRLD 02000ABC"));

    WorldScanOptions strictScan;
    strictScan.seasons = true;
    CHECK_THROWS(WorldScan(plugins, 0x3cu, {}, strictScan));
    WorldScanOptions lenientScan;
    lenientScan.seasons = true;
    lenientScan.lenient = true;
    CHECK_NOTHROW(WorldScan(plugins, 0x3cu, {}, lenientScan).Finish(lenientScan, nullptr, true));
    const auto city = std::ranges::find(recovered, 0x1a26fu, &WorldspaceSummary::formId);
    REQUIRE(city != recovered.end());
    CHECK(city->parentWorld == 0);
    CHECK(city->parentUseFlags == 0);
}

TEST_CASE("All five walled cities support mod-owned, persistent, navmesh-flagged, snowy, and ENB-filtered replacements",
          "[synthetic][city]") {
    TempDir tmp;
    const auto sky = tmp.path / "Skyrim.esm";
    const auto overhaul = tmp.path / "CityOverhaul.esp";
    auto stat = [](uint32_t id, uint32_t flags, const std::string& edid, const std::string& modl,
                   const Blob& extra = {}) {
        return record("STAT", id, flags, join({sub("EDID", zstr(edid)), sub("MODL", zstr(modl)), extra}));
    };
    auto place = [](uint32_t id, uint32_t base, uint32_t flags, float x, float y, float z, float scale = 1.f,
                    const Blob& extra = {}) {
        const std::array<float, 6> data{x, y, z, 0.f, 0.f, 0.5f};
        Blob body = join({sub("NAME", pod(base)), sub("DATA", pod(data)), extra});
        if (scale != 1.f) body = join({body, sub("XSCL", pod(scale))});
        return record("REFR", id, flags, body);
    };
    auto cityWorld = [](uint32_t id, const std::string& edid, uint16_t pnam, uint8_t wdata,
                        uint32_t cellId, const Blob& refs) {
        Blob info = join({sub("EDID", zstr(edid)), sub("WNAM", pod(0x3cu)),
                          sub("PNAM", pod(pnam)), sub("DATA", pod(wdata))});
        return join({record("WRLD", id, 0, info),
                     group(pod(id), 1, join({record("CELL", cellId, 0, sub("XCLC", Blob(12))),
                                             children(cellId, 9, refs)}))});
    };
    const Blob snowMato = record("MATO", 0x900, 0, sub("EDID", zstr("SnowMaterialObject")));
    const Blob snowDnam = sub("DNAM", join({pod(60.f), pod(0x900u)}));
    const Blob stats = join({
        // Whiterun: mod-owned persistent building + ENB light overlay at same pose
        stat(0x801, 0x8000, "WRHouseTestLOD", "Architecture\\Whiterun\\WRBuildings\\WRHouseTestLOD.nif"),
        stat(0x802, 0x08008000, "WRHouseTest", "Architecture\\Whiterun\\WRBuildings\\WRHouseTest.nif"),
        // Solitude: navmesh-flagged STAT + 0.01 scale difference (like Erikur's House)
        stat(0x803, 0x8000, "STestHouse_LOD", "Architecture\\Solitude\\STestHouse_LOD.nif"),
        stat(0x804, 0x08008000, "STestHouse", "Architecture\\Solitude\\STestHouse.nif"),
        // Windhelm: LOD02 suffix + DNAM directional snow + 0x10800 snow static flags
        stat(0x805, 0x8000, "WHTestHallLOD02", "Architecture\\Windhelm\\WHTestHallLOD02.nif"),
        stat(0x806, 0x10800, "WHTestHall", "Architecture\\Windhelm\\WHTestHall.nif", snowDnam),
        // Riften: PNAM 0x77 vanilla flag
        stat(0x807, 0x8000, "RTTestHallLOD", "Architecture\\Riften\\RTTestHallLOD.nif"),
        stat(0x808, 0, "RTTestHall", "Architecture\\Riften\\RTTestHall.nif"),
        // Markarth: PNAM 0x44 vanilla flag + persistent REFR + EDID/XOWN benign subrecords
        stat(0x809, 0x8000, "MrkTestHallLOD", "Architecture\\Markarth\\MrkTestHallLOD.nif"),
        stat(0x80A, 0, "MrkTestHall", "Architecture\\Markarth\\MrkTestHall.nif"),
    });
    const Blob tamrielRefs = join({
        place(0x901, 0x801, 0, 100.f, 200.f, 10.f),
        place(0x903, 0x803, 0, 300.f, 400.f, 20.f, 1.01f),
        place(0x905, 0x805, 0, 500.f, 600.f, 30.f),
        place(0x907, 0x807, 0, 700.f, 800.f, 40.f),
        place(0x909, 0x809, 0, 900.f, 1000.f, 50.f),
    });
    const Blob tamriel = join({
        record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel"))),
        group(pod(0x3cu), 1, join({record("CELL", 0x700, 0, sub("XCLC", Blob(12))),
                                   children(0x700, 9, tamrielRefs)}))
    });
    save(sky, join({
        tes4(1, {}),
        top("MATO", snowMato),
        top("STAT", stats),
        top("WRLD", join({
            tamriel,
            cityWorld(0x1a26f, "WhiterunWorld", 0x7f, 9, 0x701,
                      place(0x911, 0x802, 0x400, 100.f, 200.f, 10.f)),
            cityWorld(0x37edf, "SolitudeWorld", 0x7f, 1, 0x702,
                      place(0x913, 0x804, 0x8000, 300.f, 400.f, 20.f, 1.00f)),
            cityWorld(0x1691d, "WindhelmWorld", 0x7f, 1, 0x703,
                      place(0x915, 0x806, 0, 500.f, 600.f, 30.f)),
            cityWorld(0x16bb4, "RiftenWorld", 0x77, 1, 0x704,
                      place(0x917, 0x808, 0, 700.f, 800.f, 40.f)),
            cityWorld(0x16d71, "MarkarthWorld", 0x44, 1, 0x705,
                      place(0x919, 0x80A, 0x400, 900.f, 1000.f, 50.f, 1.f,
                            join({sub("EDID", zstr("MrkTestRef")), sub("XOWN", pod(0x14u))}))),
        }))
    }));
    // Mod plugin adds an ENB particle-light overlay at the exact same pose as Solitude's house
    // AND a mod-owned proxy+child replacement in Windhelm!
    const Blob modStats = join({
        stat(0x01000850, 0, "ENBLightOverlay", "Architecture\\Solitude\\ENB - STestHouse.nif"),
        stat(0x01000851, 0x8000, "WHModHouseLOD", "Architecture\\Windhelm\\WHModHouseLOD.nif"),
        stat(0x01000852, 0, "WHModHouse", "Architecture\\Windhelm\\WHModHouse.nif"),
    });
    const Blob modTamriel = join({
        record("WRLD", 0x3c, 0, sub("EDID", zstr("Tamriel"))),
        group(pod(0x3cu), 1, join({record("CELL", 0x700, 0, sub("XCLC", Blob(12))),
                                   children(0x700, 9, place(0x01000950, 0x01000851, 0, 1200.f, 1300.f, 40.f))}))
    });
    const Blob modSol = cityWorld(0x37edf, "SolitudeWorld", 0x7f, 1, 0x702,
                                  place(0x01000951, 0x01000850, 0, 300.f, 400.f, 20.f));
    const Blob modWh = cityWorld(0x1691d, "WindhelmWorld", 0x7f, 1, 0x703,
                                 place(0x01000952, 0x01000852, 0, 1200.f, 1300.f, 40.f));
    save(overhaul, join({tes4(0, {"Skyrim.esm"}), top("STAT", modStats),
                         top("WRLD", join({modTamriel, modSol, modWh}))}));

    std::vector<CityBuilding> plans;
    const auto scene = ScanWorldspace({sky, overhaul}, 0x3cu, {}, &plans);
    REQUIRE(plans.size() == 6u);
    for (const auto& plan : plans) {
        INFO("proxy=" << std::hex << plan.proxy.formId << " rejection=" << plan.rejection);
        REQUIRE(plan.rejection.empty());
        REQUIRE(plan.parts.size() == 1u);
        CHECK_FALSE(plan.parts[0].path.contains("enb -"));
    }
    // Verify snowy Windhelm building also populated directional snow assignment.
    CHECK(std::ranges::any_of(scene.snow, [](const auto& s) { return s.baseFormId == 0x806u; }));
}

TEST_CASE("PGPatcher landscape paths and landscape-only TX04/TX02 swaps preserve strict non-landscape checks",
          "[synthetic][pgpatcher][landscape]") {
    CHECK(IsLandscapeMesh("meshes\\landscape\\mountains\\mountaincliff01.nif"));
    CHECK(IsLandscapeMesh("meshes\\_pgpatcher_dups\\12\\landscape\\mountains\\mountaincliff01.nif"));
    CHECK(IsLandscapeMesh("meshes\\_pgpatcher_dups\\0\\landscape\\rocks\\rock01.nif"));
    CHECK_FALSE(IsLandscapeMesh("meshes\\_pgpatcher_dups\\abc\\landscape\\rocks\\rock01.nif"));
    CHECK_FALSE(IsLandscapeMesh("meshes\\_pgpatcher_dups\\\\landscape\\rocks\\rock01.nif"));
    CHECK_FALSE(IsLandscapeMesh("meshes\\_pgpatcher_dups\\12\\architecture\\whiterun\\wrhouse01.nif"));
    CHECK_FALSE(IsLandscapeMesh("meshes\\_pgpatcher_dups\\12\\landscape\\..\\evil.nif"));
    CHECK_FALSE(IsLandscapeMesh("meshes\\_pgpatcher_dups\\12\\landscape\\rock01.dds"));

    TempDir tmp;
    const auto esp = tmp.path / "PGPatcherLandscape.esp";
    auto modsEntry = [](std::string_view shape, uint32_t txstId, uint32_t index) {
        Blob out = pod(uint32_t(1));
        out = join({out, pod(uint32_t(shape.size())), Blob(shape.begin(), shape.end()), pod(txstId), pod(index)});
        return sub("MODS", out);
    };
    auto txst = [](uint32_t id, Blob extra) {
        return record("TXST", id, 0, join({
            sub("TX00", zstr("landscape\\mountains\\mountain01.dds")),
            sub("TX01", zstr("landscape\\mountains\\mountain01_n.dds")),
            extra
        }));
    };
    auto stat = [&](uint32_t id, std::string path, uint32_t txstId) {
        return record("STAT", id, 0x8000, join({sub("MODL", zstr(path)), modsEntry("Rock:0", txstId, 0), sub("DNAM", Blob(8))}));
    };
    const Blob txsts = join({
        txst(0x701, sub("TX04", zstr("landscape\\mountains\\mountain01_p.dds"))), // Parallax height map -> landscape only
        txst(0x702, sub("TX02", zstr("landscape\\mountains\\mountain01_m.dds"))), // Standalone mask -> landscape only
        txst(0x703, sub("TX03", zstr("landscape\\mountains\\palette.dds")))       // CLUT -> always rejected
    });
    const Blob stats = join({
        stat(0x801, "_pgpatcher_dups\\42\\landscape\\mountains\\cliff01.nif", 0x701),
        stat(0x802, "_pgpatcher_dups\\7\\landscape\\rocks\\rock02.nif", 0x702),
        stat(0x803, "_pgpatcher_dups\\7\\landscape\\rocks\\rock03.nif", 0x703),
        stat(0x804, "architecture\\whiterun\\wrbuildings\\wrhouse01.nif", 0x701) // Non-landscape rejects TX04
    });
    const Blob refs = join({
        ref(0x901, 0, 0x801, 0, 0), ref(0x902, 0, 0x802, 1, 0),
        ref(0x903, 0, 0x803, 2, 0), ref(0x904, 0, 0x804, 3, 0)
    });
    const Blob cell = record("CELL", 0x810, 0, sub("XCLC", join({pod(3), pod(-4)})));
    save(esp, join({tes4(1, {}), top("TXST", txsts), top("STAT", stats),
                    wrld({}, join({cell, children(0x810, 9, refs)}))}));

    const auto scan = ScanWorldspace({esp}, 0x3cu, {}, nullptr, nullptr, nullptr, nullptr, true);
    auto findBase = [&](uint32_t id) -> const BaseModel* {
        for (const auto& b : scan.bases)
            if (b.formId == id) return &b;
        return nullptr;
    };
    const auto* b1 = findBase(0x801u);
    const auto* b2 = findBase(0x802u);
    const auto* b3 = findBase(0x803u);
    const auto* b4 = findBase(0x804u);
    REQUIRE(b1 != nullptr);
    REQUIRE(b2 != nullptr);
    REQUIRE(b3 != nullptr);
    REQUIRE(b4 != nullptr);
    REQUIRE(b1->alternateTextures.size() == 1u);
    CHECK(b1->alternateTextures[0].diffuse == "textures\\landscape\\mountains\\mountain01.dds");
    CHECK(b1->alternateTextures[0].normal == "textures\\landscape\\mountains\\mountain01_n.dds");
    REQUIRE(b2->alternateTextures.size() == 1u);
    CHECK(b2->alternateTextures[0].mask.empty());
    CHECK(b3->alternateTextures.empty()); // TX03 CLUT rejected
    CHECK(b4->alternateTextures.empty()); // Non-landscape rejects TX04 landscape-only TXST
}

TEST_CASE("Creation Club light master (flags=0x81) TREE REFRs in grp=9 scan cleanly", "[synthetic][cc-esl]") {
    TempDir tmp;
    const auto esm = tmp.path / "cceejsse001-hstead-test.esm";
    const Blob trees = record("TREE", 0x801, 0, sub("MODL", zstr("landscape\\trees\\treepineforest01.nif")));
    const Blob refs = join({
        ref(0x901, 0, 0x801, 38000.f, 1200.f),
        ref(0x902, 0, 0x801, 38400.f, 1400.f)
    });
    const Blob cell = record("CELL", 0x810, 0, sub("XCLC", join({pod(9), pod(0)})));
    // TES4 flags = 0x81 (ESM master 0x01 | ESL light plugin 0x80), matching AE Creation Club masters.
    save(esm, join({tes4(0x81u, {}), top("TREE", trees),
                    wrld({}, join({cell, children(0x810, 9, refs)}))}));

    const auto scan = ScanWorldspace({esm}, 0x3cu);
    CHECK(scan.stats.trees == 2u);
    CHECK(scan.instances.size() == 2u);
}

TEST_CASE("GroundAlbedoSample aggregates weighted LAND layers and VCLR per 4x4 block", "[synthetic][ground-noise]") {
    TempDir tmp;
    const auto esm = tmp.path / "ground-sample.esm";
    auto txst = [](uint32_t id, std::string_view diffuse) {
        return record("TXST", id, 0, sub("TX00", zstr(diffuse)));
    };
    auto ltex = [](uint32_t id, uint32_t txstId) {
        return record("LTEX", id, 0, sub("TNAM", pod(txstId)));
    };
    // Minimal valid VHGT (4-byte float offset + 1089 int8 deltas + 3 padding bytes).
    Blob vhgt(4 + 1089 + 3, 0);
    // Uniform VCLR = (128, 255, 64) across all 1089 vertices.
    Blob vclr(1089 * 3);
    for (size_t i = 0; i < 1089; ++i) {
        vclr[i * 3 + 0] = 128;
        vclr[i * 3 + 1] = 255;
        vclr[i * 3 + 2] = 64;
    }
    // 4 quadrants: all use base LTEX 0x710 (grass); quadrant 0 paints ATXT 0x711 (dirt) at 50% on all 289 vertices.
    Blob btxts;
    for (uint8_t q = 0; q < 4; ++q) {
        Blob b = join({pod(0x710u), pod(q), Blob{0, 0, 0}});
        btxts = join({btxts, sub("BTXT", b)});
    }
    Blob atxt = sub("ATXT", join({pod(0x711u), pod(uint8_t(0)), pod(uint8_t(0)), pod(uint16_t(0))}));
    Blob vtxtPayload;
    for (uint16_t v = 0; v < 289; ++v)
        vtxtPayload = join({vtxtPayload, pod(v), pod(uint16_t(0)), pod(0.5f)});
    const Blob land = record("LAND", 0x901, 0,
                             join({sub("VHGT", vhgt), sub("VCLR", vclr), btxts, atxt, sub("VTXT", vtxtPayload)}));
    // Place cell at (-1, 0), which belongs to 4x4 block (-4, 0) via floor division.
    const Blob cell = record("CELL", 0x810, 0, sub("XCLC", join({pod(-1), pod(0)})));
    save(esm, join({tes4(1, {}),
                    top("TXST", join({txst(0x700, "landscape\\grass01.dds"), txst(0x701, "landscape\\dirt01.dds")})),
                    top("LTEX", join({ltex(0x710, 0x700), ltex(0x711, 0x701)})),
                    wrld({}, join({cell, children(0x810, 9, land)}))}));

    GroundAlbedoSample sample;
    WorldScanOptions opts;
    opts.groundSample = &sample;
    WorldScan scan({esm}, 0x3cu, {}, opts);
    ScanOutputs out;
    out.groundSample = &sample;
    (void)scan.Finish(out, nullptr, true);

    REQUIRE(sample.blocks.size() == 1u);
    const auto& blk = sample.blocks[0];
    CHECK(blk.bx == -4);
    CHECK(blk.by == 0);
    CHECK(blk.cells == 1u);
    REQUIRE(blk.layers.size() == 2u);
    auto findLayer = [&](std::string_view suffix) -> const GroundAlbedoSample::Layer* {
        for (const auto& l : blk.layers)
            if (sample.diffusePaths[l.diffuseIndex].ends_with(suffix)) return &l;
        return nullptr;
    };
    const auto* grass = findLayer("grass01.dds");
    const auto* dirt = findLayer("dirt01.dds");
    REQUIRE(grass != nullptr);
    REQUIRE(dirt != nullptr);
    // Grass covers 7/8 of the cell (0.875) and dirt covers 1/8 (0.125), scaled by VCLR (128/255, 1.0, 64/255).
    CHECK(std::abs(grass->weight - 0.875f) < 1e-3f);
    CHECK(std::abs(grass->r - 0.875f * (128.f / 255.f)) < 1e-3f);
    CHECK(std::abs(grass->g - 0.875f) < 1e-3f);
    CHECK(std::abs(grass->b - 0.875f * (64.f / 255.f)) < 1e-3f);
    CHECK(std::abs(dirt->weight - 0.125f) < 1e-3f);
    CHECK(std::abs(dirt->r - 0.125f * (128.f / 255.f)) < 1e-3f);
    CHECK(std::abs(dirt->g - 0.125f) < 1e-3f);
    CHECK(std::abs(dirt->b - 0.125f * (64.f / 255.f)) < 1e-3f);

    // M1 regression guard: combining landSurface + groundSample with last=false then last=true
    // must populate both outputs without finishSurface resetting land->detail prematurely.
    LandSurface surface1, surface2;
    GroundAlbedoSample sample1, sample2;
    WorldScanOptions bothOpts;
    bothOpts.landSurface = &surface1;
    bothOpts.groundSample = &sample1;
    WorldScan bothScan({esm}, 0x3cu, {}, bothOpts);
    ScanOutputs firstOut;
    firstOut.landSurface = &surface1;
    firstOut.groundSample = &sample1;
    (void)bothScan.Finish(firstOut, nullptr, false);
    REQUIRE(surface1.tiles.size() == 1u);
    REQUIRE(sample1.blocks.size() == 1u);
    CHECK(sample1.blocks[0].cells == 1u);

    ScanOutputs secondOut;
    secondOut.landSurface = &surface2;
    secondOut.groundSample = &sample2;
    (void)bothScan.Finish(secondOut, nullptr, true);
    REQUIRE(surface2.tiles.size() == 1u);
    REQUIRE(sample2.blocks.size() == 1u);
    CHECK(sample2.blocks[0].cells == 1u);

    // M2 regression guard: truncated LTEX and truncated TXST records must not abort a default
    // --dark-ground-noise scan (landSurface == nullptr) while valid records still aggregate.
    const auto badEsm = tmp.path / "ground-sample-malformed.esm";
    // Truncated subrecord headers (declare length 20 with only 2 bytes present).
    const Blob badSub = join({Blob{'T', 'N', 'A', 'M'}, pod(uint16_t(20)), Blob{1, 2}});
    const Blob badTxSub = join({Blob{'T', 'X', '0', '0'}, pod(uint16_t(20)), Blob{'a', 'b'}});
    const Blob badTxst = record("TXST", 0x709, 0, badTxSub);
    const Blob badLtex = record("LTEX", 0x719, 0, badSub);
    save(badEsm, join({tes4(1, {}),
                       top("TXST", join({txst(0x700, "landscape\\grass01.dds"), txst(0x701, "landscape\\dirt01.dds"),
                                         badTxst})),
                       top("LTEX", join({ltex(0x710, 0x700), ltex(0x711, 0x701), badLtex})),
                       wrld({}, join({cell, children(0x810, 9, land)}))}));
    GroundAlbedoSample badSample;
    WorldScanOptions badOpts;
    badOpts.groundSample = &badSample;
    WorldScan badScan({badEsm}, 0x3cu, {}, badOpts);
    ScanOutputs badOut;
    badOut.groundSample = &badSample;
    (void)badScan.Finish(badOut, nullptr, true);
    REQUIRE(badSample.blocks.size() == 1u);
    CHECK(badSample.blocks[0].cells == 1u);
}

TEST_CASE("Summarize installed Tamriel grass cache", "[.][cgid-full]") {
    const fs::path dir = R"(D:\Lorerim\mods\LoreRim - Grass Cache\grass)";
    if (!fs::is_directory(dir)) SKIP("LoreRim grass cache unavailable");
    auto scan = ScanGrassCacheDirectory(dir, "Tamriel", 0, false);
    if (!scan.errors.empty()) std::cout << scan.errors.front() << '\n';
    REQUIRE(scan.errors.empty());
    REQUIRE(scan.parsedFiles > 0);
    std::cout << "CGID full " << scan.parsedFiles << " files, " << scan.totalShapes << " shapes, "
              << scan.uniqueMeshPaths.size() << " paths, " << scan.totalInstances << " placements\n";
}
