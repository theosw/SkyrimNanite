#include "core/Quantization.h"
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/GrassLod.h"
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include <limits>
#include <random>

using namespace snan;
using namespace snan::pipeline;
namespace fs = std::filesystem;
namespace
{
struct Fixture
{
    fs::path file = fs::current_path() / ("grass-lod-test-" + std::to_string(std::random_device{}()) + ".slod");
    SgrsGrassCache grass;
    SnanTextureAtlas atlas;
    std::array<uint32_t, 1> slices{1};

    Fixture()
    {
        const auto texture = "textures\\test.dds";
        grass.meshes.push_back({"test.nif", texture, .5f, 70.f, 0, 6, 0, 288});
        const auto uv = PackHalf2(.5f, .5f);
        grass.vertices = {{{-40, 0, 0}, uv}, {{40, 0, 0}, uv}, {{0, 0, 40}, uv},
                          {{0, -40, 0}, uv}, {{0, 40, 0}, uv}, {{0, 0, 40}, uv}};
        for (uint32_t i = 0; i < 288; ++i)
            grass.indices.push_back(i % 6);
        grass.instances.push_back({{1, 2, 3}, 0});
        grass.cells.push_back({0, 0, 0, 1});
        atlas.paths = {"", texture};
        atlas.sliceSize = 32;
        for (int w = 32; w > 0; w >>= 1)
            atlas.pixels.insert(atlas.pixels.end(), 2 * w * w * 4, 255);
    }
    ~Fixture()
    {
        std::error_code ec;
        fs::remove(file, ec);
    }
};
} // namespace

TEST_CASE("Reusing distant grass cards validates the staged file against the new world", "[synthetic][grass-lod][reuse]")
{
    Fixture old, fresh;
    const auto baked = BakeGrassLod(old.grass, old.atlas);
    REQUIRE_FALSE(baked.entries.empty());
    SaveGrassLod(old.file, old.grass, old.atlas, baked);
    bool link = true, expected = false;
    SECTION("Link if possible") { expected = true; }
    SECTION("Copy") { link = false; expected = true; }
    SECTION("No prior cards") { fs::remove(old.file); }
    SECTION("Truncated") { fs::resize_file(old.file, 80); }
    SECTION("Wrong layer count") { SaveGrassLod(old.file, old.grass, old.atlas, BakeGrassLod(old.grass, old.atlas, 2)); }
    SECTION("Changed instances") { fresh.grass.instances.front().pos[1] += 4.f; }
    SECTION("Changed diffuse") { fresh.atlas.pixels.back() = 0; }
    SECTION("Damaged payload")
    {
        std::fstream file(old.file, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(-1, std::ios::end);
        file.put(char(baked.rgba.back() ^ 1));
    }
    REQUIRE(ReuseGrassLod(old.file, fresh.file, fresh.grass, fresh.atlas, link) == expected);
    REQUIRE(fs::exists(fresh.file) == expected);
    if (expected)
    {
        CHECK(LoadGrassLod(fresh.file, fresh.grass, fresh.atlas, fresh.slices).rgba == baked.rgba);
        if (!link) CHECK_FALSE(fs::equivalent(old.file, fresh.file));
    }
}

TEST_CASE("Grass LOD requires matching source data and an intact payload", "[synthetic][grass-lod]")
{
    Fixture f;
    GrassLod lod;
    lod.entries.push_back({0, 1, 42, 20, 21});
    lod.rgba.resize(GrassLod::sliceBytes);
    SaveGrassLod(f.file, f.grass, f.atlas, lod);
    auto load = [&] { return LoadGrassLod(f.file, f.grass, f.atlas, f.slices); };
    REQUIRE(load().rgba == lod.rgba);
    SECTION("Placement edits")
    {
        f.grass.instances[0].pos[0]++;
    }
    SECTION("Alpha edits")
    {
        f.grass.meshes[0].alphaThreshold = .6f;
    }
    SECTION("Diffuse edits")
    {
        f.atlas.pixels.back()--;
    }
    SECTION("Path edits")
    {
        f.atlas.paths[1] = "textures\\other.dds";
    }
    SECTION("Resolved slice edits")
    {
        f.slices[0]++;
    }
    SECTION("Truncated payload")
    {
        fs::resize_file(f.file, fs::file_size(f.file) - 1);
    }
    SECTION("Corrupt payload")
    {
        std::fstream stream(f.file, std::ios::binary | std::ios::in | std::ios::out);
        stream.seekp(-1, std::ios::end);
        stream.put(1);
    }
    SECTION("Oversized count")
    {
        std::fstream stream(f.file, std::ios::binary | std::ios::in | std::ios::out);
        stream.seekp(12);
        stream.put(127);
    }
    REQUIRE_THROWS(load());
}

TEST_CASE("Grass LOD rejects invalid entries and unsupported geometry", "[synthetic][grass-lod]")
{
    Fixture f;
    GrassLod lod;
    lod.entries.push_back({0, 1, 42, 20, 21});
    lod.rgba.resize(GrassLod::sliceBytes);
    REQUIRE(lod.valid(f.slices));
    lod.entries[0].radius = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_FALSE(lod.valid(f.slices));
    lod.entries[0].radius = 42;
    lod.entries.push_back(lod.entries[0]);
    lod.rgba.resize(2 * GrassLod::sliceBytes);
    REQUIRE_FALSE(lod.valid(f.slices));
    f.grass.indices[0] = 999;
    REQUIRE(BakeGrassLod(f.grass, f.atlas).entries.empty());
    f.grass.indices[0] = 0;
    f.grass.meshes[0].indexCount = 3;
    REQUIRE(BakeGrassLod(f.grass, f.atlas).entries.empty());
}

TEST_CASE("Grass LOD bakes opaque cutouts into every direction and mip", "[synthetic][grass-lod]")
{
    Fixture f;
    SECTION("RGBA8 with relative texture path")
    {
        f.grass.meshes[0].diffusePath = "test.dds";
    }
    SECTION("BC3")
    {
        f.atlas.format = AtlasFormat::BC3;
        f.atlas.pixels.clear();
        for (int w = 32; w > 0; w >>= 1)
            f.atlas.pixels.insert(f.atlas.pixels.end(), 2 * ((w + 3) / 4) * ((w + 3) / 4) * 16, 255);
    }
    const auto lod = BakeGrassLod(f.grass, f.atlas);
    REQUIRE(lod.entries.size() == 1);
    REQUIRE(lod.valid(f.slices));
    size_t offset = 0;
    for (unsigned level = 0; level < GrassLod::mipCount; ++level)
    {
        const unsigned w = (GrassLod::size >> level) / 8;
        for (unsigned view = 0; view < 16; ++view)
        {
            uint32_t total = 0;
            for (unsigned y = 0; y < w; ++y)
                for (unsigned x = 0; x < 4 * w; ++x)
                {
                    auto i = offset + 4 * (((view / 2) * w + y) * 8 * w + (view % 2) * 4 * w + x);
                    total += lod.rgba[i + 3];
                }
            REQUIRE(total > 0);
        }
        offset += 4 * 64 * w * w;
    }
    REQUIRE(offset == lod.rgba.size());
}

TEST_CASE("Stacked grass cards never bake the normal half into diffuse", "[synthetic][grass-lod][stacked-boundary]")
{
    Fixture f;
    f.grass.meshes[0].flags = kSgrsMeshComplex | kSgrsMeshUncroppedComplex;
    f.atlas.pixels.clear();
    for (int slice = 0; slice < 2; ++slice)
        for (unsigned w = f.atlas.sliceSize; w; w >>= 1)
            for (unsigned i = 0; i < w * w; ++i)
                f.atlas.pixels.insert(f.atlas.pixels.end(), {std::uint8_t(i >= w * w / 2 ? 255 : 0), 255, 0, 255});
    for (const float v : {0.f, 1.f})
    {
        CAPTURE(v);
        for (auto &vertex : f.grass.vertices)
            vertex.uvHalf = PackHalf2(vertex.pos[2] / 40.f, v);
        const auto lod = BakeGrassLod(f.grass, f.atlas);
        REQUIRE(lod.entries.size() == 1);
        unsigned red = 0;
        for (size_t i = 0; i < lod.rgba.size(); i += 4)
            if (lod.rgba[i + 3]) red += lod.rgba[i];
        CHECK(red == 0);
    }
}

TEST_CASE("Grass cards keep priority, fill rejected views and stop at the slice limit", "[synthetic][grass-lod]")
{
    Fixture f;
    const auto reference = BakeGrassLod(f.grass, f.atlas);
    REQUIRE(reference.entries.size() == 1);
    const auto mesh = f.grass.meshes.front();
    f.grass.meshes.resize(GrassLod::maxSlices + 3, mesh);
    // Two meshes tie for first. Both pass the size checks, but one has no visible texels.
    f.atlas.paths.push_back("textures\\empty.dds");
    f.atlas.pixels.resize(f.atlas.pixels.size() * 3 / 2, 0);
    f.grass.meshes[0].diffusePath = f.atlas.paths.back();
    const auto last = uint32_t(f.grass.meshes.size() - 1);
    for (uint32_t i = 1; i <= last; ++i) f.grass.instances.push_back({{}, i});
    f.grass.instances.push_back({{}, last});
    f.grass.instances.push_back({{}, 0});
    f.grass.cells.front().instanceCount = uint32_t(f.grass.instances.size());
    const auto lod = BakeGrassLod(f.grass, f.atlas);
    REQUIRE(lod.entries.size() == GrassLod::maxSlices);
    REQUIRE(lod.rgba.size() == reference.rgba.size() * GrassLod::maxSlices);
    for (size_t i = 0; i < lod.entries.size(); ++i)
    {
        CHECK(lod.entries[i].mesh == (i ? i : last));
        CHECK(std::ranges::equal(std::span(lod.rgba).subspan(i * GrassLod::sliceBytes, GrassLod::sliceBytes),
                                 reference.rgba));
    }
}

TEST_CASE("Two-layer grass preserves the angular support and checks the recipe", "[synthetic][grass-lod]")
{
    Fixture f;
    const auto full = BakeGrassLod(f.grass, f.atlas);
    const auto dual = BakeGrassLod(f.grass, f.atlas, 2);
    REQUIRE(full.layerCount == 4);
    REQUIRE(dual.layerCount == 2);
    REQUIRE(dual.entries.size() == 1);
    REQUIRE(dual.rgba.size() == full.rgba.size());
    REQUIRE_THROWS(BakeGrassLod(f.grass, f.atlas, 3));

    // Every angular sector, including oblique and wrap-around views, must retain
    // support from either input layer. No contribution may leak to another sector.
    size_t start = 0;
    bool support = true;
    for (unsigned level = 0; level < GrassLod::mipCount; ++level)
    {
        const unsigned width = GrassLod::size >> level, w = width / 8;
        for (unsigned y = 0; y < width; ++y)
            for (unsigned x = 0; x < width; ++x)
            {
                const auto slot = (x / w) % 4;
                if (slot != 1 && slot != 2) continue;
                const size_t a = start + 4 * (y * width + x) + 3;
                const size_t b = slot == 1 ? a - 4 * w : a + 4 * w;
                support &= dual.rgba[a] >= std::max(full.rgba[a], full.rgba[b]);
                support &= bool(dual.rgba[a]) == bool(full.rgba[a] || full.rgba[b]);
                if (dual.rgba[a])
                    support &= dual.rgba[a - 1] == 255 && dual.rgba[a - 2] == 255 && dual.rgba[a - 3] == 255;
            }
        start += 4 * width * width;
    }
    CHECK(support);
    SaveGrassLod(f.file, f.grass, f.atlas, dual);
    const auto read = [&] { return LoadGrassLod(f.file, f.grass, f.atlas, f.slices); };
    auto restored = read();
    CHECK(restored.layerCount == 2);
    CHECK(restored.rgba == dual.rgba);
    restored.layerCount = 3;
    CHECK_FALSE(restored.valid(f.slices));
    REQUIRE_THROWS(SaveGrassLod(f.file, f.grass, f.atlas, restored));
    for (const auto recipe : {1, 3})
    {
        std::fstream stream(f.file, std::ios::binary | std::ios::in | std::ios::out);
        stream.seekp(8);
        stream.put(static_cast<char>(recipe));
        stream.close();
        REQUIRE_THROWS(read());
    }
}
