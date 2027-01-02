#include "core/DagBuilder.h"
#include "core/NifLoader.h"
#include "core/Quantization.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cstring>
#include <cwctype>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <random>
#include <set>
#include <span>
#include <sstream>
#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include <NifFile.hpp>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace fs = std::filesystem;
using namespace snan;
namespace
{
using V3 = std::array<float, 3>;
using Point = std::array<uint32_t, 3>;
constexpr float pi = std::numbers::pi_v<float>;
RawSubmeshInput terrain(unsigned n = 64)
{
    RawSubmeshInput mesh;
    for (unsigned y = 0; y <= n; ++y)
        for (unsigned x = 0; x <= n; ++x)
        {
            float u = float(x) / float(n), v = float(y) / float(n);
            RawVertex p;
            p.position = {u * 128 - 64, v * 128 - 64, 8 * std::sin(7 * u) * std::cos(11 * v)};
            p.uv = {u, v};
            mesh.vertices.push_back(p);
            if (x < n && y < n)
            {
                unsigned a = y * (n + 1) + x, b = a + n + 1;
                mesh.indices.insert(mesh.indices.end(), {a, a + 1, b, a + 1, b + 1, b});
            }
        }
    return mesh;
}
RawSubmeshInput sphere()
{
    constexpr unsigned slices = 96, stacks = 48;
    RawSubmeshInput mesh;
    mesh.vertices.push_back({{0, 0, 64}});
    for (unsigned j = 1; j < stacks; ++j)
        for (unsigned i = 0; i < slices; ++i)
        {
            float lat = pi * float(j) / stacks, ang = 2 * pi * float(i) / slices;
            RawVertex v;
            v.normal = {std::sin(lat) * std::cos(ang), std::sin(lat) * std::sin(ang), std::cos(lat)};
            for (int k = 0; k < 3; ++k)
                v.position[k] = 64 * v.normal[k];
            mesh.vertices.push_back(v);
        }
    unsigned south = static_cast<unsigned>(mesh.vertices.size());
    mesh.vertices.push_back({{0, 0, -64}});
    for (unsigned i = 0; i < slices; ++i)
    {
        unsigned next = (i + 1) % slices;
        mesh.indices.insert(mesh.indices.end(), {0, 1 + i, 1 + next});
        for (unsigned j = 1; j < stacks - 1; ++j)
        {
            unsigned a = 1 + (j - 1) * slices + i, b = a - i + next;
            mesh.indices.insert(mesh.indices.end(), {a, a + slices, b, b, a + slices, b + slices});
        }
        mesh.indices.insert(mesh.indices.end(), {south - slices + i, south, south - slices + next});
    }
    return mesh;
}
SnanAsset build(const std::vector<RawSubmeshInput> &meshes, DagBuildConfig cfg = {})
{
    SnanAsset asset;
    std::string err;
    bool success = BuildSnanAsset(meshes, cfg, asset, &err);
    INFO(err);
    REQUIRE(success);
    REQUIRE(ValidateSnanAsset(asset).ok);
    return asset;
}

struct TempDir
{
    fs::path path;
    TempDir()
    {
        do
        {
            path = fs::temp_directory_path() / ("snan-test-" + std::to_string(std::random_device{}()));
        } while (!fs::create_directory(path));
    }
    ~TempDir()
    {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};
std::vector<char> bytes(const fs::path &p)
{
    std::ifstream file(p, std::ios::binary | std::ios::ate);
    REQUIRE(file.good());
    auto len = file.tellg();
    std::vector<char> data(static_cast<size_t>(len));
    file.seekg(0);
    REQUIRE(file.read(data.data(), len).good());
    return data;
}
uintmax_t roundTrip(const SnanAsset &asset, const fs::path &dir)
{
    auto a = dir / "original.snan", b = dir / "loaded.snan";
    REQUIRE(SaveSnanFile(a, asset));
    SnanAsset loaded;
    REQUIRE(LoadSnanFile(a, loaded));
    REQUIRE(SaveSnanFile(b, loaded));
    bool identical = bytes(a) == bytes(b);
    REQUIRE(identical);
    return fs::file_size(a);
}

template <class Fn> void triangles(const SnanAsset &asset, const SnanGpuCluster &c, Fn fn)
{
    for (auto packed :
         std::span(asset.packedTriangles).subspan(c.triangleOffset, UnpackClusterTriangleCount(c.packedCounts)))
    {
        std::array<V3, 3> p{};
        for (unsigned j = 0; j < 3; ++j)
        {
            unsigned vertex = c.vertexOffset + ((packed >> (j * 8)) & 255);
            std::copy_n(asset.vertices[vertex].pos, 3, p[j].data());
        }
        fn(p);
    }
}

bool selected(const SnanAsset &asset, const SnanGpuCluster &c, float distance)
{
    auto over = [&](const SnanGpuGroup &g) {
        float z = 64 + distance - g.center[2];
        float d = std::sqrt(g.center[0] * g.center[0] + g.center[1] * g.center[1] + z * z);
        return g.error / std::max(0.1f, d - g.radius) * 0.5f > 1.f / 1080;
    };
    return over(asset.groups[c.parentGroup]) && (c.refinedGroup < 0 || !over(asset.groups[c.refinedGroup]));
}

void verifyCuts(const SnanAsset &asset, bool openTerrain)
{
    // Directed edge incidence identifies cracks and T-junctions without epsilon welding.
    // Only the original four sides of the terrain can have an unpaired edge.
    size_t previous = SIZE_MAX, decreases = 0;
    bool sawMixedDepth = false;
    for (unsigned step = 0; step < 20; ++step)
    {
        float distance = 10.f * std::pow(20000.f, float(step) / 19.f);
        CAPTURE(step, distance);
        struct Incidence
        {
            unsigned count{};
            int balance{};
        };
        std::map<std::pair<Point, Point>, Incidence> edges;
        size_t count = 0;
        std::set<unsigned> depths;
        for (const auto &c : asset.clusters)
        {
            if (!selected(asset, c, distance))
                continue;
            depths.insert(UnpackClusterLodLevel(c.packedMeta));
            triangles(asset, c, [&](const auto &p) {
                ++count;
                for (unsigned e = 0; e < 3; ++e)
                {
                    auto a = std::bit_cast<Point>(p[e]), b = std::bit_cast<Point>(p[(e + 1) % 3]);
                    auto &incidence = edges[std::minmax(a, b)];
                    ++incidence.count;
                    incidence.balance += a < b ? 1 : -1;
                }
            });
        }
        size_t cracks = 0;
        for (const auto &[edge, incidence] : edges)
        {
            if (incidence.count == 2 && incidence.balance == 0)
                continue;
            auto a = std::bit_cast<V3>(edge.first), b = std::bit_cast<V3>(edge.second);
            bool exterior = (a[0] == b[0] && std::abs(a[0]) == 64) || (a[1] == b[1] && std::abs(a[1]) == 64);
            if (!(openTerrain && exterior && incidence.count == 1))
            {
                std::cerr << "Unmatched edge " << a[0] << "," << a[1] << " to " << b[0] << "," << b[1]
                          << " incidence " << incidence.count << "/" << incidence.balance << '\n';
                ++cracks;
            }
        }
        REQUIRE(cracks == 0);
        REQUIRE(count > 0);
        REQUIRE(count <= previous);
        if (step && count < previous)
            ++decreases;
        sawMixedDepth |= depths.size() > 1;
        previous = count;
    }
    REQUIRE(decreases >= 2);
    REQUIRE(sawMixedDepth);
}

RawSubmeshInput cards()
{
    RawSubmeshInput mesh;
    mesh.material.flags = kMaterialFlagAlphaTest | kMaterialFlagFoliage | kMaterialFlagDoubleSided;
    for (unsigned card = 0; card < 12; ++card)
    {
        unsigned base = static_cast<unsigned>(mesh.vertices.size());
        float x = float(card % 4) * 3, y = float(card / 4) * 3;
        mesh.vertices.push_back({{x, y, 0}});
        constexpr unsigned rim = 64;
        for (unsigned i = 0; i < rim; ++i)
        {
            float angle = 2 * pi * float(i) / rim;
            mesh.vertices.push_back({{x + std::cos(angle), y + std::sin(angle), 0}});
            mesh.indices.insert(mesh.indices.end(), {base, base + 1 + i, base + 1 + (i + 1) % rim});
        }
    }
    return mesh;
}
float areaAtLevel(const SnanAsset &asset, unsigned depth)
{
    float area = 0;
    for (const auto &c : asset.clusters)
    {
        if (UnpackClusterLodLevel(c.packedMeta) != depth)
            continue;
        triangles(asset, c, [&](const auto &p) {
            area += 0.5f * std::abs((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) -
                                    (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]));
        });
    }
    return area;
}
} // namespace

TEST_CASE("GPU attribute quantization round trips")
{
    for (unsigned h = 0; h <= 0xffff; ++h)
    {
        if ((h & 0x7c00) == 0x7c00 && (h & 0x03ff))
            continue;
        if (FloatToHalf(HalfToFloat(static_cast<uint16_t>(h))) != h)
            FAIL("Half pattern " << h);
    }
    REQUIRE(std::isnan(HalfToFloat(FloatToHalf(NAN))));
    for (const auto &v :
         std::vector<V3>{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -1}, {-.6f, 0, -.8f}, {-.48f, .64f, .6f}})
    {
        auto r = DecodeOctahedralSnorm16(EncodeOctahedralSnorm16(v[0], v[1], v[2]));
        for (int j = 0; j < 3; ++j)
            REQUIRE(std::abs(r[j] - v[j]) < 0.0001f);
    }
    REQUIRE(PackTriangle(63, 7, 31) == 0x1f073fu);
    REQUIRE(PackConeSnorm8(-127, 0, 45, 127) == 0x7f2d0081u);
}

TEST_CASE("Terrain and sphere remain watertight through mixed-resolution cuts")
{
    bool openTerrain = false;
    SECTION("terrain")
    {
        openTerrain = true;
    }
    SECTION("sphere")
    {
    }
    DagBuildConfig cfg;
    cfg.partitionSize = 6;
    auto asset = build({openTerrain ? terrain() : sphere()}, cfg);
    REQUIRE(asset.submeshes.front().levelCount >= 2);
    REQUIRE(asset.groups.back().error == FLT_MAX);
    bool monotonic = true;
    for (const auto &c : asset.clusters)
        if (c.refinedGroup >= 0)
            monotonic &= asset.groups[c.parentGroup].error >= asset.groups[c.refinedGroup].error;
    REQUIRE(monotonic);
    verifyCuts(asset, openTerrain);
    TempDir temp;
    roundTrip(asset, temp.path);
}

TEST_CASE("One-cluster roots and global references survive submesh concatenation")
{
    auto asset = build({terrain(1), terrain(36)});
    const auto &first = asset.submeshes[0];
    REQUIRE(first.clusterCount == 1);
    REQUIRE(first.bvhNodeCount == 1);
    REQUIRE(asset.groups[0].error == FLT_MAX);
    REQUIRE(asset.clusters[0].refinedGroup == -1);
    REQUIRE(asset.bvhNodes[0].groupIndex == 0);
    for (const auto &s : asset.submeshes)
    {
        std::set<int> leaves;
        std::set<unsigned> nodes;
        auto traverse = [&](auto &&self, unsigned idx) -> void {
            REQUIRE(idx >= s.bvhNodeOffset);
            REQUIRE(idx < s.bvhNodeOffset + s.bvhNodeCount);
            REQUIRE(nodes.insert(idx).second);
            auto n = asset.bvhNodes[idx];
            if (n.groupIndex >= 0)
            {
                unsigned g = static_cast<unsigned>(n.groupIndex);
                REQUIRE(g >= s.groupOffset);
                REQUIRE(g < s.groupOffset + s.groupCount);
                REQUIRE(leaves.insert(n.groupIndex).second);
                auto group = asset.groups[g];
                REQUIRE(group.clusterOffset >= s.clusterOffset);
                REQUIRE(group.clusterOffset + group.clusterCount <= s.clusterOffset + s.clusterCount);
                for (auto &c : std::span(asset.clusters).subspan(group.clusterOffset, group.clusterCount))
                {
                    REQUIRE(c.parentGroup == g);
                    if (c.refinedGroup >= 0)
                    {
                        REQUIRE(static_cast<unsigned>(c.refinedGroup) >= s.groupOffset);
                        REQUIRE(static_cast<unsigned>(c.refinedGroup) < g);
                    }
                }
            }
            else
                for (unsigned i = 0; i < n.childCount; ++i)
                    self(self, n.childOffset + i);
        };
        for (unsigned level = 0; level < s.levelCount; ++level)
            traverse(traverse, s.bvhNodeOffset + level);
        REQUIRE(leaves.size() == s.groupCount);
        REQUIRE(nodes.size() == s.bvhNodeCount);
    }
}

TEST_CASE("Dilation preserves the silhouette area of alpha-tested foliage cards")
{
    auto input = cards();
    auto asset = build({input});
    auto levels = asset.submeshes[0].levelCount;
    REQUIRE(levels >= 2);
    for (const auto &c : asset.clusters)
        REQUIRE((c.packedCone >> 24) == 127);
    float original = areaAtLevel(asset, 0);
    REQUIRE(original == Catch::Approx(12 * 32.f * std::sin(2 * pi / 64)).epsilon(1e-5));
    input.material.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided;
    auto plain = build({input});
    float coarse = areaAtLevel(asset, 1), plainCoarse = areaAtLevel(plain, 1);
    REQUIRE(coarse > 0.97f * original);
    REQUIRE(coarse > plainCoarse);
}

TEST_CASE("Thin double-sided bough strips retain projected area through the default DAG", "[stage0][pine]")
{
    RawSubmeshInput mesh;
    mesh.material.flags = kMaterialFlagAlphaTest | kMaterialFlagFoliage | kMaterialFlagDoubleSided;
    mesh.material.alphaThreshold = 128.f / 255.f;
    // Keep all cards in one partition so each depth is a complete cut.
    for (unsigned card = 0; card < 24; ++card)
        for (unsigned i = 0; i <= 8; ++i)
        {
            const auto a = unsigned(mesh.vertices.size());
            for (unsigned side = 0; side < 2; ++side)
            {
                RawVertex v;
                v.position = {float(i) * 2, float(card) * 3 + float(side), 0};
                v.uv = {float(i) / 8, float(side)};
                v.normal = {0, 0, 1};
                mesh.vertices.push_back(v);
            }
            if (i < 8) mesh.indices.insert(mesh.indices.end(), {a, a + 2, a + 1, a + 1, a + 2, a + 3});
        }
    const auto asset = build({mesh});
    REQUIRE(asset.submeshes.front().levelCount >= 2);
    for (unsigned depth = 0; depth < asset.submeshes.front().levelCount; ++depth)
    {
        const float area = areaAtLevel(asset, depth);
        CAPTURE(depth, area);
        std::cout << "pine depth " << depth << " area " << area << '\n';
        CHECK(area == Catch::Approx(24 * 16.f).epsilon(.05f));
    }
}

TEST_CASE("Mirrored UVs split generated tangent frames at shared corners")
{
    RawSubmeshInput mesh;
    mesh.vertices = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}, {{0, -1, 0}}};
    mesh.vertices[1].uv = {1, 0};
    mesh.vertices[2].uv = {0, 1};
    mesh.vertices[3].uv = {0, 1};
    mesh.indices = {0, 1, 2, 1, 0, 3};
    auto asset = build({mesh});
    std::set<unsigned> signs;
    for (const auto &v : asset.vertices)
        if (v.pos[0] == 0 && v.pos[1] == 0)
        {
            signs.insert(v.aux & 1u);
            auto normal = DecodeOctahedralSnorm16(v.octNormal);
            REQUIRE(normal[2] > 0.999f);
        }
    REQUIRE(signs.size() == 2);
}

TEST_CASE("Material boundaries meet at bit-identical edges across independent DAGs")
{
    auto surface = terrain();
    RawSubmeshInput left, right;
    for (size_t i = 0; i < surface.indices.size(); i += 3)
    {
        float sumX = 0;
        for (size_t j = 0; j < 3; ++j)
            sumX += surface.vertices[surface.indices[i + j]].position[0];
        auto &part = sumX < 0 ? left : right;
        for (size_t j = 0; j < 3; ++j)
        {
            part.indices.push_back(static_cast<unsigned>(part.vertices.size()));
            part.vertices.push_back(surface.vertices[surface.indices[i + j]]);
        }
    }
    DagBuildConfig config;
    config.partitionSize = 6;
    auto asset = build({left, right}, config);
    // A signed zero from a mirrored transform must still lock every copy of
    // the same position, including corners split by tangent generation.
    for (auto &v : right.vertices)
        if (v.position[0] == 0)
            v.position[0] = -0.f;
    const auto mirrored = build({left, right}, config);
    REQUIRE(mirrored.packedTriangles == asset.packedTriangles);
    REQUIRE(mirrored.vertices.size() == asset.vertices.size());
    for (size_t i = 0; i < asset.vertices.size(); ++i)
        REQUIRE(std::ranges::equal(mirrored.vertices[i].pos, asset.vertices[i].pos));
    using Edge = std::pair<Point, Point>;
    std::set<Edge> original;
    for (unsigned y = 0; y < 64; ++y)
    {
        Point a = std::bit_cast<Point>(surface.vertices[y * 65 + 32].position);
        Point b = std::bit_cast<Point>(surface.vertices[(y + 1) * 65 + 32].position);
        original.insert(std::minmax(a, b));
    }
    for (unsigned step = 0; step < 20; ++step)
    {
        float distance = 10.f * std::pow(20000.f, float(step) / 19.f);
        for (const auto &submesh : asset.submeshes)
        {
            std::map<Edge, int> incidence;
            for (const auto &c : std::span(asset.clusters).subspan(submesh.clusterOffset, submesh.clusterCount))
            {
                if (!selected(asset, c, distance))
                    continue;
                triangles(asset, c, [&](const auto &p) {
                    for (unsigned i = 0; i < 3; ++i)
                    {
                        const auto &a = p[i];
                        const auto &b = p[(i + 1) % 3];
                        if (a[0] != 0 || b[0] != 0)
                            continue;
                        auto x = std::bit_cast<Point>(a), y = std::bit_cast<Point>(b);
                        incidence[std::minmax(x, y)] += x < y ? 1 : -1;
                    }
                });
            }
            std::set<Edge> boundary;
            for (const auto &[e, n] : incidence)
                if (n)
                    boundary.insert(e);
            bool lockedEdgesPreserved = boundary == original;
            CAPTURE(step, submesh.materialIndex);
            REQUIRE(lockedEdgesPreserved);
        }
    }
}

TEST_CASE("Legacy tree rest poses can store all faces in skin partitions", "[nif][tree-partitions]")
{
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSK());
    const std::vector<nifly::Vector3> vertices{{0,0,0}, {1,0,0}, {1,1,0}, {0,1,0}};
    const std::vector<nifly::Vector2> uv{{0,0}, {1,0}, {1,1}, {0,1}};
    const std::vector<nifly::Triangle> empty;
    auto *shape = file.CreateShapeFromData("Leaves", &vertices, &empty, &uv);
    REQUIRE(shape);
    file.CreateSkinning(shape);
    auto &header = file.GetHeader();
    auto *skin = header.GetBlock<nifly::NiSkinInstance>(shape->SkinInstanceRef());
    REQUIRE(skin);
    auto *parts = header.GetBlock(skin->skinPartitionRef);
    REQUIRE(parts);
    parts->numPartitions = 2;
    parts->partitions.assign(2, {});
    for (auto &part : parts->partitions)
    {
        part.hasVertexMap = part.hasFaces = true;
        part.numVertices = 3;
        part.numTriangles = 1;
        part.triangles = {{1, 2, 0}};
    }
    parts->partitions[0].vertexMap = {2, 0, 1};
    parts->partitions[1].vertexMap = {3, 0, 2};

    std::vector<uint32_t> expected;
    SECTION("map each partition into the original vertex stream")
    {
        expected = {0,1,2, 0,2,3};
    }
    SECTION("an existing shape list takes precedence")
    {
        shape->SetTriangles({{0,1,3}});
        expected = {0,1,3};
    }
    SECTION("reject an invalid local index instead of producing a partial mesh")
    {
        parts->partitions[1].triangles[0].p1 = 3;
    }
    SECTION("reject a mapping outside the shape")
    {
        parts->partitions[1].vertexMap[0] = 4;
    }
    std::ostringstream out;
    REQUIRE(file.Save(out, {.optimize = false, .sortBlocks = false}) == 0);
    const auto data = out.view();
    const std::span bytes{reinterpret_cast<const uint8_t *>(data.data()), data.size()};
    std::vector<RawSubmeshInput> meshes;
    CHECK_FALSE(LoadNifFromMemory(bytes, "tree", {}, meshes));
    std::string error;
    const bool ok = LoadNifFromMemory(bytes, "tree", {.skipSkinned = false}, meshes, &error);
    INFO(error);
    if (expected.empty())
    {
        REQUIRE_FALSE(ok);
        CHECK(meshes.empty());
        CHECK(error.find("Invalid") != std::string::npos);
        return;
    }
    REQUIRE(ok);
    REQUIRE(meshes.size() == 1);
    CHECK(meshes.front().vertices.size() == 4);
    CHECK(meshes.front().indices == expected);
    const auto asset = build(meshes, {.foliageBorderDilation = true});
    CHECK(asset.submeshes.size() == 1);
}

TEST_CASE("A non-finite SSE bitangent regenerates only its own frame", "[tangents]")
{
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> p{{0,0,0}, {1,0,0}, {0,1,0}}, n(3, {0,0,1});
    const std::vector<nifly::Vector2> uv{{0,0}, {1,0}, {0,1}};
    const std::vector<nifly::Triangle> indices{{0,1,2}};
    auto *shape = dynamic_cast<nifly::BSTriShape *>(file.CreateShapeFromData("Guard", &p, &indices, &uv, &n));
    REQUIRE(shape);
    file.CalcTangentsForShape(shape);
    REQUIRE(shape->vertData.size() == 3);
    shape->vertData[1].bitangentX = std::numeric_limits<float>::quiet_NaN();
    TempDir temp;
    const auto path = temp.path / "bad-bitangent.nif";
    REQUIRE(file.Save(path) == 0);
    std::vector<RawSubmeshInput> input;
    uint64_t hash{};
    REQUIRE(LoadNif(path, {}, input, hash));
    REQUIRE(input.size() == 1);
    REQUIRE(input.front().vertices.size() == 3);
    CHECK(input.front().vertices[0].tangent[0] > .999f);
    CHECK(input.front().vertices[1].tangent == V3{});
    CHECK(input.front().vertices[2].tangent[0] > .999f);
    const auto asset = build(input);
    REQUIRE_FALSE(asset.vertices.empty());
    for (const auto &v : asset.vertices)
        CHECK(DecodeOctahedralSnorm16(v.octTangent)[0] > .999f);
}

TEST_CASE("Authored Skyrim and generated tangent frames follow the same DDS axes", "[tangents]")
{
    // Rotated UVs. Increasing U runs along Y, increasing V runs along +/-X.
    for (bool legacy : {false, true})
    for (bool mirrored : {false, true})
    for (bool authored : {false, true})
    for (bool reflected : {false, true})
    {
        CAPTURE(legacy, mirrored, authored, reflected);
        nifly::NifFile file;
        file.Create(legacy ? nifly::NiVersion::getSK() : nifly::NiVersion::getSSE());
        const float x = mirrored ? -1.f : 1.f;
        const std::vector<nifly::Vector3> positions{{0,0,0}, {1,0,0}, {0,1,0}}, normals(3, {0,0,1});
        const std::vector<nifly::Vector2> uv{{0,0}, {0,x}, {1,0}};
        const std::vector<nifly::Triangle> tris{{0,1,2}};
        auto shape = file.CreateShapeFromData("Frame", &positions, &tris, &uv, &normals);
        REQUIRE(shape);
        // Nonuniform 90-degree rotation followed by a possible reflection.
        shape->transform.rotation = {0,-2,0, 3,0,0, 0,0,1};
        shape->transform.scale = reflected ? -2.f : 2.f;
        auto shader = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(shape));
        REQUIRE(shader);
        shader->uvScale = {3.f, .5f};
        shader->uvOffset = {.125f, -.25f};
        if (authored)
            file.CalcTangentsForShape(shape);
        else
            shape->SetTangents(false);
        TempDir temp;
        auto path = temp.path / "frame.nif";
        REQUIRE(file.Save(path) == 0);
        std::vector<RawSubmeshInput> input;
        uint64_t hash{};
        REQUIRE(LoadNif(path, {}, input, hash));
        REQUIRE(input.size() == 1);
        REQUIRE(input[0].vertices.size() == 3);
        const float sign = reflected ? -1.f : 1.f;
        const auto &first = input[0].vertices[0];
        REQUIRE(first.uv == std::array<float, 2>{.125f, -.25f});
        if (authored)
            CHECK(first.tangent[0] * -sign > .999f);
        else
            CHECK(first.tangent == V3{});
        const auto asset = build(input);
        REQUIRE_FALSE(asset.vertices.empty());
        for (const auto &v : asset.vertices)
        {
            const auto t = DecodeOctahedralSnorm16(v.octTangent);
            const auto n = DecodeOctahedralSnorm16(v.octNormal);
            const float bY = (n[2] * t[0] - n[0] * t[2]) * ((v.aux & 1u) ? -1.f : 1.f);
            CHECK(n[2] * sign > .999f);
            CHECK(t[0] * -sign > .999f);
            CHECK(bY * x * sign > .999f);
        }
    }
}

TEST_CASE("TruePBR requires a glow texture for opaque own emission", "[pbr]")
{
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    const std::vector<nifly::Vector3> pos{{0,0,0}, {1,0,0}, {0,1,0}}, normals(3, {0,0,1});
    const std::vector<nifly::Triangle> tris{{0,1,2}};
    const std::vector<nifly::Vector2> uv{{0,0}, {1,0}, {0,1}};
    auto* shape = file.CreateShapeFromData("Lattice", &pos, &tris, &uv, &normals);
    auto* shader = dynamic_cast<nifly::BSLightingShaderProperty*>(file.GetShader(shape));
    REQUIRE(shader);
    shader->shaderFlags1 = nifly::SLSF1_OWN_EMIT | nifly::SLSF1_ZBUFFER_TEST;
    shader->shaderFlags2 = nifly::SLSF2_ZBUFFER_WRITE;
    shader->emissiveColor = {.99f, .98f, .85f};
    shader->emissiveMultiple = 2.5f;
    std::string diffuse = "textures\\pbr\\wrwoodlattice01.dds";
    bool glow = false;
    SECTION("path alone identifies patched lattice") {}
    SECTION("shader bit alone identifies PBR") {
        diffuse = "textures\\lattice.dds";
        shader->shaderFlags2 |= 1u << 23;
    }
    SECTION("a real PBR glow map keeps emission") {
        std::string mask = "textures\\pbr\\lattice_g.dds";
        file.SetTextureSlot(shape, mask, 2);
        glow = true;
    }
    SECTION("unmasked vanilla coals still glow") {
        diffuse = "textures\\coal.dds";
        glow = true;
    }
    file.SetTextureSlot(shape, diffuse);
    TempDir temp;
    const auto path = temp.path / "lattice.nif";
    REQUIRE(file.Save(path) == 0);
    std::vector<RawSubmeshInput> meshes;
    uint64_t hash{};
    REQUIRE(LoadNif(path, {}, meshes, hash));
    REQUIRE(meshes.size() == 1);
    const auto& m = meshes.front().material;
    CHECK(bool(m.flags & kMaterialFlagOwnEmit) == glow);
    CHECK(m.baseColor[2] == (glow ? .85f : 1.f));
}

TEST_CASE("Legacy PBR upload restores neutral RGB only for unmasked own emission", "[pbr]")
{
    SnanMaterialRecord m;
    m.flags = kMaterialFlagOwnEmit | kMaterialFlagDoubleSided;
    m.baseColor[0] = .99f;
    m.baseColor[1] = .98f;
    m.baseColor[2] = .85f;
    m.baseColor[3] = .75f;
    m.diffusePath = "Textures/PBR/wood.dds";
    SECTION("legacy tint") {
        m.RepairLegacyPbrEmission();
        CHECK(m.flags == kMaterialFlagDoubleSided);
        CHECK(m.baseColor[0] == 1.f);
        CHECK(m.baseColor[1] == 1.f);
        CHECK(m.baseColor[2] == 1.f);
        CHECK(m.baseColor[3] == .75f);
        return;
    }
    SECTION("real mask") { m.maskOrGlowPath = "textures\\pbr\\wood_g.dds"; }
    SECTION("other texture folder") { m.diffusePath = "textures\\pbricks\\coal.dds"; }
    SECTION("ordinary PBR tint") { m.flags &= ~kMaterialFlagOwnEmit; }
    const auto original = m;
    m.RepairLegacyPbrEmission();
    CHECK(m.flags == original.flags);
    CHECK(std::ranges::equal(m.baseColor, original.baseColor));
}

TEST_CASE("NIF scene transforms, inherited visibility and lighting material survive import")
{
    nifly::NifFile file;
    file.Create(nifly::NiVersion::getSSE());
    auto root = file.GetRootNode();
    // Creation Engine overwrites the root NiNode transform with the REFR placement,
    // so non-identity root transforms must be ignored while child NiNodes compose.
    root->transform.translation = {100, 200, 300};
    root->transform.rotation = {-1, 0, 0, 0, -1, 0, 0, 0, 1};
    nifly::MatTransform parentXform;
    parentXform.translation = {10, 20, 30};
    parentXform.rotation = {0, -1, 0, 1, 0, 0, 0, 0, 1};
    auto parent = file.AddNode("Parent", parentXform, root);
    nifly::MatTransform branch;
    branch.translation = {2, 0, 0};
    branch.scale = -2;
    auto node = file.AddNode("Branch", branch, parent);
    std::vector<nifly::Vector3> pos{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, normals(3, {0, 0, 1});
    std::vector<nifly::Triangle> tris{{0, 1, 2}};
    std::vector<nifly::Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
    auto shape = file.CreateShapeFromData("Leaves", &pos, &tris, &uv, &normals);
    file.SetParentNode(shape, node);
    shape->transform.translation = {0, 1, 0};
    auto shader = dynamic_cast<nifly::BSLightingShaderProperty *>(file.GetShader(shape));
    REQUIRE(shader);
    shader->shaderFlags2 |= nifly::SLSF2_DOUBLE_SIDED | nifly::SLSF2_TREE_ANIM;
    auto alpha = std::make_unique<nifly::NiAlphaProperty>();
    alpha->flags = 513;
    alpha->threshold = 51;
    file.AssignAlphaProperty(shape, std::move(alpha));
    std::string diffuse = "textures\\plants\\leaf.dds";
    file.SetTextureSlot(shape, diffuse);
    auto hidden = file.AddNode("Hidden", {}, root);
    hidden->flags |= 1;
    file.SetParentNode(file.CreateShapeFromData("Invisible", &pos, &tris, &uv), hidden);
    TempDir temp;
    auto path = temp.path / "fixture.nif";
    REQUIRE(file.Save(path) == 0);
    std::vector<RawSubmeshInput> meshes;
    uint64_t hash{};
    REQUIRE(LoadNif(path, {}, meshes, hash));
    REQUIRE(meshes.size() == 1);
    auto &m = meshes.front();
    REQUIRE(m.vertices[0].position == V3{12, 22, 30});
    REQUIRE(m.vertices[1].position == V3{12, 20, 30});
    REQUIRE(m.vertices[0].normal[2] < -0.999f);
    REQUIRE(m.indices == std::vector<unsigned>{0, 2, 1});
    REQUIRE(m.material.diffusePath.ends_with("leaf.dds"));
    REQUIRE(m.material.alphaThreshold == Catch::Approx(0.2f));
    auto expected = kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend | kMaterialFlagDoubleSided |
                    kMaterialFlagFoliage | kMaterialFlagSnow;
    REQUIRE((m.material.flags & expected) == expected);
    snan::NifLoadOptions opts;
    opts.skipHidden = false;
    REQUIRE(LoadNif(path, opts, meshes, hash));
    REQUIRE(meshes.size() == 2);
}

TEST_CASE("Cook and round-trip the LoreRim static NIF corpus", "[corpus]")
{
    fs::path root = L"D:/Lorerim/mods";
    if (!fs::is_directory(root))
        SKIP("LoreRim mods directory unavailable");
    // Stratify by Skyrim mesh category so one large architecture mod cannot fill the sample.
    std::vector<fs::path> mods, paths;
    for (auto &entry : fs::directory_iterator(root))
        if (entry.is_directory())
            mods.push_back(entry.path());
    std::sort(mods.begin(), mods.end());
    size_t target = 0;
    for (auto category : {"architecture", "landscape/rocks", "plants"})
    {
        target = std::min(target + 17, size_t(50));
        for (const auto &mod : mods)
        {
            auto dir = mod / "meshes" / category;
            if (!fs::is_directory(dir))
                continue;
            for (auto &entry :
                 fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied))
            {
                auto ext = entry.path().extension().wstring();
                std::ranges::transform(ext, ext.begin(),
                                       [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
                if (entry.is_regular_file() && ext == L".nif")
                    paths.push_back(entry.path());
                if (paths.size() == target)
                    break;
            }
            if (paths.size() == target)
                break;
        }
    }
    REQUIRE_FALSE(paths.empty());
    TempDir temp;
    size_t trianglesIn = 0, clusters = 0, groups = 0, levels = 0, maxLevels = 0;
    uintmax_t nifBytes = 0, snanBytes = 0;
    double ms = 0;
    const auto corpusStart = std::chrono::steady_clock::now();
    for (const auto &path : paths)
    {
        INFO(path);
        std::vector<RawSubmeshInput> meshes;
        std::string error;
        uint64_t hash;
        auto start = std::chrono::steady_clock::now();
        bool ok = LoadNif(path, {}, meshes, hash, &error);
        INFO(error);
        REQUIRE(ok);
        auto asset = build(meshes);
        asset.sourceHash = hash;
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        auto source = bytes(path);
        REQUIRE(hash == ComputeFnv1a64(source.data(), source.size()));
        for (auto &m : meshes)
            trianglesIn += m.indices.size() / 3;
        for (auto &s : asset.submeshes)
        {
            levels += s.levelCount;
            maxLevels = std::max(maxLevels, size_t(s.levelCount));
        }
        clusters += asset.clusters.size();
        groups += asset.groups.size();
        nifBytes += source.size();
        snanBytes += roundTrip(asset, temp.path);
    }
    auto totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - corpusStart).count();
    std::cout << "LoreRim files=" << paths.size() << " load_build_ms=" << ms << " with_round_trip_ms=" << totalMs
              << " triangles=" << trianglesIn
              << " clusters=" << clusters << " groups=" << groups << " submesh_levels=" << levels
              << " max_levels=" << maxLevels << " nif_bytes=" << nifBytes << " snan_bytes=" << snanBytes
              << " snan/nif=" << double(snanBytes) / double(nifBytes) << '\n';
    REQUIRE(totalMs < 5000);
}

namespace
{
std::uint32_t CountRootTris(const SnanAsset &asset, std::uint32_t submeshIndex)
{
    const auto &sub = asset.submeshes[submeshIndex];
    std::uint32_t total = 0;
    for (std::uint32_t ci = sub.clusterOffset; ci < sub.clusterOffset + sub.clusterCount; ++ci)
    {
        const auto &c = asset.clusters[ci];
        if ((UnpackClusterFlags(c.packedMeta) & kClusterFlagTerminalRoot) != 0u)
            total += UnpackClusterTriangleCount(c.packedCounts);
    }
    return total;
}

bool HasMonotonicGroups(const SnanAsset &asset)
{
    for (const auto &c : asset.clusters)
    {
        if (c.refinedGroup < 0) continue;
        if (static_cast<std::uint32_t>(c.refinedGroup) >= c.parentGroup) return false;
        if (asset.groups[c.parentGroup].error < asset.groups[c.refinedGroup].error) return false;
    }
    return true;
}

// Mirrors TreeSupportSplit invariants without adding a Core -> Viewer header dependency in Stage0Tests.
bool CheckTwoSubmeshTreeLayout(const SnanAsset &a)
{
    if (a.materials.size() != 2 || a.submeshes.size() != 2) return false;
    const auto &s0 = a.submeshes[0];
    const auto &s1 = a.submeshes[1];
    if (s0.groupOffset != 0 || s0.clusterOffset != 0 || s0.groupCount != s1.groupOffset ||
        s0.clusterCount != s1.clusterOffset || s1.groupOffset + s1.groupCount != a.groups.size() ||
        s1.clusterOffset + s1.clusterCount != a.clusters.size())
        return false;
    for (const auto &sub : a.submeshes)
    {
        std::size_t next = sub.clusterOffset;
        for (std::size_t i = sub.groupOffset; i < sub.groupOffset + sub.groupCount; ++i)
        {
            const auto &g = a.groups[i];
            if (!g.clusterCount || g.clusterOffset != next || !std::isfinite(g.error) || g.error < 0.f)
                return false;
            for (std::size_t k = 0; k < g.clusterCount; ++k, ++next)
            {
                const auto &c = a.clusters[next];
                if (c.parentGroup != i || UnpackClusterMaterial(c.packedMeta) != sub.materialIndex)
                    return false;
                if (c.refinedGroup >= 0)
                {
                    if (static_cast<std::size_t>(c.refinedGroup) < sub.groupOffset ||
                        static_cast<std::size_t>(c.refinedGroup) >= i ||
                        a.groups[c.refinedGroup].error > g.error)
                        return false;
                }
            }
        }
        if (next != sub.clusterOffset + sub.clusterCount) return false;
    }
    return true;
}

RawSubmeshInput MakeFoliageCrown(unsigned cardCount, bool halfEmptyUv, bool uniformZNormal = false)
{
    RawSubmeshInput mesh;
    mesh.name = "leaf_crown";
    mesh.material.flags = kMaterialFlagAlphaTest | kMaterialFlagFoliage | kMaterialFlagDoubleSided;
    mesh.material.alphaThreshold = 0.5f;
    mesh.material.diffusePath = "textures/test_leaf.dds";
    constexpr std::array<V3, 6> dirs{{
        {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
    for (unsigned ci = 0; ci < cardCount; ++ci)
    {
        const float ang = 2.f * pi * float(ci) / float(cardCount);
        const float r = 40.f + float(ci % 5u) * 18.f;
        const float cx = r * std::cos(ang);
        const float cy = r * std::sin(ang);
        const float cz = 350.f + float((ci * 7u) % 24u) * 14.f;
        const V3 n = uniformZNormal ? V3{0, 0, 1} : dirs[ci % 6u];
        const V3 up = std::abs(n[2]) < 0.9f ? V3{0, 0, 1} : V3{1, 0, 0};
        const V3 t1 = uniformZNormal
                          ? V3{1, 0, 0}
                          : V3{n[1] * up[2] - n[2] * up[1], n[2] * up[0] - n[0] * up[2], n[0] * up[1] - n[1] * up[0]};
        const V3 t2 = uniformZNormal
                          ? V3{0, 1, 0}
                          : V3{n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]};
        const float u0 = (halfEmptyUv && (ci & 1u)) ? 0.55f : 0.05f;
        const float u1 = (halfEmptyUv && (ci & 1u)) ? 0.95f : 0.45f;
        const float s = 22.f;
        const unsigned base = static_cast<unsigned>(mesh.vertices.size());
        auto emit = [&](float a, float b, float u, float v) {
            RawVertex rv;
            rv.position = {cx + a * s * t1[0] + b * s * t2[0],
                           cy + a * s * t1[1] + b * s * t2[1],
                           cz + a * s * t1[2] + b * s * t2[2]};
            rv.normal = n;
            rv.tangent = t1;
            rv.uv = {u, v};
            mesh.vertices.push_back(rv);
        };
        emit(-1, -1, u0, 0.05f);
        emit(1, -1, u1, 0.05f);
        emit(1, 1, u1, 0.95f);
        emit(-1, 1, u0, 0.95f);
        mesh.indices.insert(mesh.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    return mesh;
}

RawSubmeshInput MakeBarkTrunkWithSeam(const RawVertex &seamAnchor)
{
    RawSubmeshInput bark;
    bark.name = "bark_trunk";
    bark.material.flags = 0u;
    const unsigned b = 0;
    RawVertex v0 = seamAnchor;
    v0.normal = {0, -1, 0};
    v0.uv = {0, 0};
    bark.vertices.push_back(v0);
    bark.vertices.push_back({{12.f, 0.f, 0.f}, {0, -1, 0}, {1, 0, 0}, 1.f, {1, 0}});
    bark.vertices.push_back({{-12.f, 0.f, 650.f}, {0, -1, 0}, {1, 0, 0}, 1.f, {0, 1}});
    bark.vertices.push_back({{12.f, 0.f, 650.f}, {0, -1, 0}, {1, 0, 0}, 1.f, {1, 1}});
    bark.indices = {b, b + 1, b + 2, b + 1, b + 3, b + 2};
    return bark;
}

const FoliageAlphaMask *LookupMask(const std::string &, void *userData)
{
    return static_cast<const FoliageAlphaMask *>(userData);
}
} // namespace

TEST_CASE("FoliageLodMode None preserves byte-exact default DAG output", "[stage0][dag][foliage-lod]")
{
    auto crown = MakeFoliageCrown(32u, false);
    auto bark = MakeBarkTrunkWithSeam(crown.vertices[0]);
    DagBuildConfig dflt;
    DagBuildConfig explicitNone;
    explicitNone.foliageLodMode = FoliageLodMode::None;
    explicitNone.foliageTrimEmptyCards = false;
    const SnanAsset a = build({crown, bark}, dflt);
    const SnanAsset b = build({crown, bark}, explicitNone);
    REQUIRE(a.vertices.size() == b.vertices.size());
    REQUIRE(std::memcmp(a.vertices.data(), b.vertices.data(), a.vertices.size() * sizeof(SnanGpuVertex)) == 0);
    REQUIRE(a.packedTriangles == b.packedTriangles);
    REQUIRE(a.clusters.size() == b.clusters.size());
    REQUIRE(std::memcmp(a.clusters.data(), b.clusters.data(), a.clusters.size() * sizeof(SnanGpuCluster)) == 0);
    REQUIRE(a.groups.size() == b.groups.size());
    REQUIRE(std::memcmp(a.groups.data(), b.groups.data(), a.groups.size() * sizeof(SnanGpuGroup)) == 0);
    REQUIRE(CheckTwoSubmeshTreeLayout(a));

    auto hashAsset = [](const SnanAsset &x) {
        std::uint64_t h = 14695981039346656037ull;
        auto mix = [&](const void *data, std::size_t bytes) {
            const auto *p = static_cast<const std::uint8_t *>(data);
            for (std::size_t i = 0; i < bytes; ++i)
            {
                h ^= p[i];
                h *= 1099511628211ull;
            }
        };
        mix(x.vertices.data(), x.vertices.size() * sizeof(SnanGpuVertex));
        mix(x.packedTriangles.data(), x.packedTriangles.size() * sizeof(std::uint32_t));
        mix(x.clusters.data(), x.clusters.size() * sizeof(SnanGpuCluster));
        mix(x.groups.data(), x.groups.size() * sizeof(SnanGpuGroup));
        return h;
    };
    const SnanAsset c = build({crown, bark}, dflt);
    CHECK(hashAsset(a) == hashAsset(c));
}

TEST_CASE("FoliageLodMode AlphaAwareDilation trims empty cards and clamps blooming dilation", "[stage0][dag][foliage-lod]")
{
    // Left half u in [0, 0.5) solid alpha=255, right half u in [0.5, 1.0) empty alpha=0.
    FoliageAlphaMask cleanMask;
    FoliageAlphaMip m0{64, 64, std::vector<uint8_t>(64 * 64, 0u)};
    for (unsigned y = 0; y < 64; ++y)
        for (unsigned x = 0; x < 32; ++x)
            m0.alpha[y * 64 + x] = 255u;
    cleanMask.mips.push_back(m0);
    cleanMask.mips.push_back(m0);

    auto crown = MakeFoliageCrown(32u, true);
    FoliageAlphaProvider prov{&LookupMask, &cleanMask};
    DagBuildConfig trimCfg;
    trimCfg.foliageLodMode = FoliageLodMode::AlphaAwareDilation;
    trimCfg.foliageTrimEmptyCards = true;
    SnanAsset trimmed, untrimmed;
    REQUIRE(BuildSnanAsset({crown}, trimCfg, trimmed, nullptr, &prov));
    DagBuildConfig baseCfg;
    baseCfg.foliageLodMode = FoliageLodMode::AlphaAwareDilation;
    baseCfg.foliageTrimEmptyCards = false;
    REQUIRE(BuildSnanAsset({crown}, baseCfg, untrimmed, nullptr, &prov));
    auto countLeafTris = [](const SnanAsset &a) {
        std::uint32_t t = 0;
        for (const auto &c : a.clusters)
            if (c.refinedGroup < 0) t += UnpackClusterTriangleCount(c.packedCounts);
        return t;
    };
    CHECK(countLeafTris(trimmed) == countLeafTris(untrimmed) / 2u);
    CHECK(HasMonotonicGroups(trimmed));

    // Straddle guard: solid + straddling u=0.50 + empty card; empty must be dropped while straddle survives.
    auto straddle = MakeFoliageCrown(3u, false);
    // Card 0: purely solid [0.05, 0.35]; Card 1: straddles u=0.50 [0.45, 0.55]; Card 2: purely empty [0.65, 0.90].
    straddle.vertices[0].uv = {0.05f, 0.05f}; straddle.vertices[1].uv = {0.35f, 0.05f};
    straddle.vertices[2].uv = {0.35f, 0.95f}; straddle.vertices[3].uv = {0.05f, 0.95f};
    straddle.vertices[4].uv = {0.45f, 0.05f}; straddle.vertices[5].uv = {0.55f, 0.05f};
    straddle.vertices[6].uv = {0.55f, 0.95f}; straddle.vertices[7].uv = {0.45f, 0.95f};
    straddle.vertices[8].uv = {0.65f, 0.05f}; straddle.vertices[9].uv = {0.90f, 0.05f};
    straddle.vertices[10].uv = {0.90f, 0.95f}; straddle.vertices[11].uv = {0.65f, 0.95f};
    SnanAsset straddleTrimmed;
    REQUIRE(BuildSnanAsset({straddle}, trimCfg, straddleTrimmed, nullptr, &prov));
    CHECK(countLeafTris(straddleTrimmed) == 4u);

    // Blooming mask (mip 4 coverage = 2x mip 0 coverage) must strictly reduce outward dilation vs clean mask.
    FoliageAlphaMask bloomMask = cleanMask;
    bloomMask.mips.resize(5, m0);
    std::fill(bloomMask.mips[4].alpha.begin(), bloomMask.mips[4].alpha.end(), uint8_t(255));
    auto disk = cards();
    disk.material.alphaThreshold = 0.5f;
    FoliageAlphaProvider cleanProv{&LookupMask, &cleanMask};
    FoliageAlphaProvider bloomProv{&LookupMask, &bloomMask};
    // Make UVs cover the solid left half so triangles aren't dropped.
    for (auto &v : disk.vertices) v.uv = {0.2f, 0.5f};
    DagBuildConfig noDilateCfg = baseCfg;
    noDilateCfg.foliageDilationMaxRatio = 0.f;
    SnanAsset cleanAsset, bloomAsset, noDilateAsset;
    REQUIRE(BuildSnanAsset({disk}, baseCfg, cleanAsset, nullptr, &cleanProv));
    REQUIRE(BuildSnanAsset({disk}, baseCfg, bloomAsset, nullptr, &bloomProv));
    REQUIRE(BuildSnanAsset({disk}, noDilateCfg, noDilateAsset, nullptr, &cleanProv));
    const float cleanArea = areaAtLevel(cleanAsset, 1u);
    const float bloomArea = areaAtLevel(bloomAsset, 1u);
    const float noDilateArea = areaAtLevel(noDilateAsset, 1u);
    CHECK(cleanArea > noDilateArea * 1.005f);
    CHECK(cleanArea > bloomArea);
    CHECK((cleanArea - noDilateArea) > (bloomArea - noDilateArea) * 1.25f);
}

RawSubmeshInput MakeStalledFoliageCrown(unsigned clumpCount)
{
    RawSubmeshInput mesh;
    mesh.name = "stalled_leaf_crown";
    mesh.material.flags = kMaterialFlagAlphaTest | kMaterialFlagFoliage | kMaterialFlagDoubleSided;
    mesh.material.alphaThreshold = 0.5f;
    mesh.material.diffusePath = "textures/test_leaf.dds";
    constexpr std::array<V3, 6> dirs{{
        {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
    for (unsigned ci = 0; ci < clumpCount; ++ci)
    {
        const float ang = 2.f * pi * float(ci) / float(clumpCount);
        const float r = 40.f + float(ci % 5u) * 18.f;
        const float cx = r * std::cos(ang);
        const float cy = r * std::sin(ang);
        const float cz = 350.f + float((ci * 7u) % 24u) * 14.f;
        const V3 n = dirs[ci % 6u];
        const V3 up = std::abs(n[2]) < 0.9f ? V3{0, 0, 1} : V3{1, 0, 0};
        const V3 t1 = {n[1] * up[2] - n[2] * up[1], n[2] * up[0] - n[0] * up[2], n[0] * up[1] - n[1] * up[0]};
        const V3 t2 = {n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]};
        const float s = 22.f;
        const std::array<V3, 3> corners{{
            {cx + s * t1[0], cy + s * t1[1], cz + s * t1[2]},
            {cx - 0.5f * s * t1[0] + 0.866f * s * t2[0],
             cy - 0.5f * s * t1[1] + 0.866f * s * t2[1],
             cz - 0.5f * s * t1[2] + 0.866f * s * t2[2]},
            {cx - 0.5f * s * t1[0] - 0.866f * s * t2[0],
             cy - 0.5f * s * t1[1] - 0.866f * s * t2[1],
             cz - 0.5f * s * t1[2] - 0.866f * s * t2[2]},
        }};
        // 3 distinct normal wedges sharing the exact 3 corner positions force Kind_Locked under Protect.
        const std::array<V3, 3> wedgeNormals{{n, t1, t2}};
        for (int w = 0; w < 3; ++w)
        {
            const unsigned base = static_cast<unsigned>(mesh.vertices.size());
            const V3 wn = wedgeNormals[size_t(w)];
            const V3 wt = wedgeNormals[size_t((w + 1) % 3)];
            const std::array<std::array<float, 2>, 3> uvs{{{0.05f, 0.05f}, {0.45f, 0.05f}, {0.25f, 0.95f}}};
            for (int k = 0; k < 3; ++k)
            {
                RawVertex rv;
                rv.position = corners[size_t(k)];
                rv.normal = wn;
                rv.tangent = wt;
                rv.uv = uvs[size_t(k)];
                mesh.vertices.push_back(rv);
            }
            mesh.indices.insert(mesh.indices.end(), {base, base + 1, base + 2});
        }
    }
    return mesh;
}

TEST_CASE("FoliageLodMode PreserveAreaCards and AssemblyFallback reduce roots preserving seams", "[stage0][dag][foliage-lod]")
{
    auto crown = MakeStalledFoliageCrown(64u);
    const auto seamPos = crown.vertices[0].position;
    auto bark = MakeBarkTrunkWithSeam(crown.vertices[0]);
    FoliageAlphaMask solidMask;
    solidMask.mips.push_back({8, 8, std::vector<uint8_t>(64, 255u)});
    FoliageAlphaProvider prov{&LookupMask, &solidMask};

    DagBuildConfig cfgNone, cfgB, cfgC;
    cfgNone.partitionSize = 4;
    cfgB.foliageLodMode = FoliageLodMode::PreserveAreaCards;
    cfgB.partitionSize = 4;
    cfgC.foliageLodMode = FoliageLodMode::AssemblyFallback;
    cfgC.partitionSize = 4;
    cfgC.foliageRootTriTarget = 16u;

    SnanAsset assetNone, assetB, assetC;
    std::string err;
    REQUIRE(BuildSnanAsset({crown, bark}, cfgNone, assetNone, &err));
    INFO(err);
    REQUIRE(BuildSnanAsset({crown, bark}, cfgB, assetB, &err, &prov));
    INFO(err);
    REQUIRE(BuildSnanAsset({crown, bark}, cfgC, assetC, &err, &prov));

    CHECK(ValidateSnanAsset(assetB).ok);
    CHECK(ValidateSnanAsset(assetC).ok);
    CHECK(HasMonotonicGroups(assetB));
    CHECK(HasMonotonicGroups(assetC));
    CHECK(CheckTwoSubmeshTreeLayout(assetB));
    CHECK(CheckTwoSubmeshTreeLayout(assetC));

    const auto rootNone = CountRootTris(assetNone, 0u);
    const auto rootB = CountRootTris(assetB, 0u);
    const auto rootC = CountRootTris(assetC, 0u);
    CHECK(rootNone >= 128u);
    CHECK(rootB < rootNone);
    CHECK(rootC <= 16u);

    // Cross-submesh locked seam vertex must remain bit-for-bit present in coarse and root clusters, and bark.
    auto hasExactPos = [](const SnanAsset &a, std::uint32_t subIdx, const V3 &p, bool coarseOnly, bool rootOnly) {
        const auto &sub = a.submeshes[subIdx];
        for (std::uint32_t ci = sub.clusterOffset; ci < sub.clusterOffset + sub.clusterCount; ++ci)
        {
            const auto &c = a.clusters[ci];
            if (coarseOnly && c.refinedGroup < 0) continue;
            if (rootOnly && (UnpackClusterFlags(c.packedMeta) & kClusterFlagTerminalRoot) == 0u) continue;
            const std::uint16_t vc = UnpackClusterVertexCount(c.packedCounts);
            for (std::uint16_t k = 0; k < vc; ++k)
            {
                const auto &vp = a.vertices[c.vertexOffset + k].pos;
                if (vp[0] == p[0] && vp[1] == p[1] && vp[2] == p[2]) return true;
            }
        }
        return false;
    };
    CHECK(hasExactPos(assetB, 0u, seamPos, true, false));
    CHECK(hasExactPos(assetB, 0u, seamPos, false, true));
    CHECK(hasExactPos(assetB, 1u, seamPos, false, false));
    CHECK(hasExactPos(assetC, 0u, seamPos, true, false));
    CHECK(hasExactPos(assetC, 0u, seamPos, false, true));
    CHECK(hasExactPos(assetC, 1u, seamPos, false, false));

    // Cumulative scale cap + AABB envelope clamp must keep all submesh-0 vertices within 3% padded original bounds.
    V3 envLo{FLT_MAX, FLT_MAX, FLT_MAX}, envHi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (const auto &v : crown.vertices)
    {
        for (int ax = 0; ax < 3; ++ax)
        {
            envLo[ax] = std::min(envLo[ax], v.position[ax]);
            envHi[ax] = std::max(envHi[ax], v.position[ax]);
        }
    }
    for (int ax = 0; ax < 3; ++ax)
    {
        const float pad = 0.03f * std::max(envHi[ax] - envLo[ax], 1.0f);
        envLo[ax] -= pad;
        envHi[ax] += pad;
    }
    auto inEnvelope = [&](const SnanAsset &a) {
        const auto &sub = a.submeshes[0];
        for (std::uint32_t ci = sub.clusterOffset; ci < sub.clusterOffset + sub.clusterCount; ++ci)
        {
            const auto &c = a.clusters[ci];
            const std::uint16_t vc = UnpackClusterVertexCount(c.packedCounts);
            for (std::uint16_t k = 0; k < vc; ++k)
            {
                const auto &vp = a.vertices[c.vertexOffset + k].pos;
                for (int ax = 0; ax < 3; ++ax)
                    if (vp[ax] < envLo[ax] || vp[ax] > envHi[ax]) return false;
            }
        }
        return true;
    };
    CHECK(inEnvelope(assetB));
    CHECK(inEnvelope(assetC));
}

TEST_CASE("FoliageLodMode AssemblyFallback single-cluster determinism, partial alpha, and null provider",
          "[stage0][dag][foliage-lod]")
{
    // Exact-capacity single-cluster crown (16 disconnected 2-tri cards = 32 tris, 64 verts) forces reallocation
    // inside allowAssembly; verifies C-1 fix and byte-exact determinism including coneApex/packedCone.
    auto single = MakeFoliageCrown(16u, false);
    FoliageAlphaMask halfMask;
    FoliageAlphaMip hm{16, 16, std::vector<uint8_t>(16 * 16, 0u)};
    for (unsigned y = 0; y < 16; ++y)
        for (unsigned x = 0; x < 8; ++x)
            hm.alpha[y * 16 + x] = ((x + y) & 1u) ? 255u : 0u;
    halfMask.mips.push_back(hm);
    FoliageAlphaProvider halfProv{&LookupMask, &halfMask};

    DagBuildConfig asmCfg;
    asmCfg.foliageLodMode = FoliageLodMode::AssemblyFallback;
    asmCfg.foliageRootTriTarget = 8u;
    SnanAsset a1, a2;
    std::string err;
    REQUIRE(BuildSnanAsset({single}, asmCfg, a1, &err, &halfProv));
    INFO(err);
    REQUIRE(BuildSnanAsset({single}, asmCfg, a2, &err, &halfProv));
    REQUIRE(ValidateSnanAsset(a1).ok);
    REQUIRE(HasMonotonicGroups(a1));
    CHECK(CountRootTris(a1, 0u) <= 8u);
    REQUIRE(a1.vertices.size() == a2.vertices.size());
    CHECK(std::memcmp(a1.vertices.data(), a2.vertices.data(), a1.vertices.size() * sizeof(SnanGpuVertex)) == 0);
    CHECK(a1.packedTriangles == a2.packedTriangles);
    REQUIRE(a1.clusters.size() == a2.clusters.size());
    CHECK(std::memcmp(a1.clusters.data(), a2.clusters.data(), a1.clusters.size() * sizeof(SnanGpuCluster)) == 0);
    REQUIRE(a1.groups.size() == a2.groups.size());
    CHECK(std::memcmp(a1.groups.data(), a2.groups.data(), a1.groups.size() * sizeof(SnanGpuGroup)) == 0);

    // Single-cluster crown + bark seam: baseLocks must keep the cross-submesh seam vertex bit-for-bit
    // in submesh 0's terminal root cluster even when while(clusters.size() > 1) never runs.
    auto seamBark = MakeBarkTrunkWithSeam(single.vertices[0]);
    const auto singleSeamPos = single.vertices[0].position;
    SnanAsset singleSeam;
    REQUIRE(BuildSnanAsset({single, seamBark}, asmCfg, singleSeam, &err, &halfProv));
    INFO(err);
    CHECK(ValidateSnanAsset(singleSeam).ok);
    CHECK(HasMonotonicGroups(singleSeam));
    CHECK(CheckTwoSubmeshTreeLayout(singleSeam));
    CHECK(CountRootTris(singleSeam, 0u) <= 8u);
    auto hasExactSubmeshPos = [](const SnanAsset &a, std::uint32_t subIdx, const V3 &p, bool rootOnly) {
        const auto &sub = a.submeshes[subIdx];
        for (std::uint32_t ci = sub.clusterOffset; ci < sub.clusterOffset + sub.clusterCount; ++ci)
        {
            const auto &c = a.clusters[ci];
            if (rootOnly && (UnpackClusterFlags(c.packedMeta) & kClusterFlagTerminalRoot) == 0u) continue;
            const std::uint16_t vc = UnpackClusterVertexCount(c.packedCounts);
            for (std::uint16_t k = 0; k < vc; ++k)
            {
                const auto &vp = a.vertices[c.vertexOffset + k].pos;
                if (vp[0] == p[0] && vp[1] == p[1] && vp[2] == p[2]) return true;
            }
        }
        return false;
    };
    CHECK(hasExactSubmeshPos(singleSeam, 0u, singleSeamPos, true));
    CHECK(hasExactSubmeshPos(singleSeam, 1u, singleSeamPos, false));

    // M-A (C-1 UAF sentinel): uniform +Z cards guarantee mindp == 1.0 (> 0.1) so meshopt produces a
    // nonzero coneApex; stale mesh.* pointers in emitGroup(prevRootId) corrupt this cluster's coneApex.
    auto singleZ = MakeFoliageCrown(16u, false, true);
    DagBuildConfig noneCfg;
    SnanAsset noneZ, asmZ;
    REQUIRE(BuildSnanAsset({singleZ}, noneCfg, noneZ, &err, nullptr));
    INFO(err);
    REQUIRE(BuildSnanAsset({singleZ}, asmCfg, asmZ, &err, &halfProv));
    INFO(err);
    REQUIRE(noneZ.clusters.size() == 1u);
    const auto &refC = noneZ.clusters[0];
    CHECK(std::abs(refC.coneApex[0]) + std::abs(refC.coneApex[1]) + std::abs(refC.coneApex[2]) > 1.0f);
    CHECK(CountRootTris(asmZ, 0u) <= 8u);
    const SnanGpuCluster *preAsm = nullptr;
    std::size_t preAsmCount = 0;
    for (const auto &c : asmZ.clusters)
    {
        if (c.refinedGroup < 0)
        {
            preAsm = &c;
            ++preAsmCount;
        }
    }
    REQUIRE(preAsmCount == 1u);
    CHECK(std::memcmp(preAsm->coneApex, refC.coneApex, sizeof(refC.coneApex)) == 0);
    CHECK(preAsm->packedCone == refC.packedCone);

    // Low 2: 6-bin fallback when locked cards exceed foliageRootTriTarget (6 locked tris > target 4).
    // Must keep ALL 6 hasLock triangles unconditionally and preserve every anchor in the terminal root.
    auto lockedCrown = MakeFoliageCrown(11u, false, true);
    RawSubmeshInput multiSeamBark;
    multiSeamBark.name = "multi_seam_bark";
    multiSeamBark.material.flags = 0u;
    for (unsigned ci = 0; ci < 3u; ++ci)
    {
        const unsigned base = static_cast<unsigned>(multiSeamBark.vertices.size());
        RawVertex v0 = lockedCrown.vertices[ci * 4u];
        v0.normal = {0, -1, 0};
        v0.uv = {0, 0};
        multiSeamBark.vertices.push_back(v0);
        multiSeamBark.vertices.push_back({{float(ci) * 10.f - 10.f, 0.f, 0.f}, {0, -1, 0}, {1, 0, 0}, 1.f, {1, 0}});
        multiSeamBark.vertices.push_back({{float(ci) * 10.f + 10.f, 0.f, 650.f}, {0, -1, 0}, {1, 0, 0}, 1.f, {0, 1}});
        multiSeamBark.indices.insert(multiSeamBark.indices.end(), {base, base + 1, base + 2});
    }
    DagBuildConfig fallbackCfg = asmCfg;
    fallbackCfg.foliageRootTriTarget = 4u;
    SnanAsset lockedAsm;
    REQUIRE(BuildSnanAsset({lockedCrown, multiSeamBark}, fallbackCfg, lockedAsm, &err, &halfProv));
    INFO(err);
    CHECK(ValidateSnanAsset(lockedAsm).ok);
    CHECK(HasMonotonicGroups(lockedAsm));
    CHECK(CheckTwoSubmeshTreeLayout(lockedAsm));
    CHECK(CountRootTris(lockedAsm, 0u) == 6u);
    for (unsigned ci = 0; ci < 3u; ++ci)
        CHECK(hasExactSubmeshPos(lockedAsm, 0u, lockedCrown.vertices[ci * 4u].position, true));

    // Partial-alpha and null-provider resilience on PreserveAreaCards and AssemblyFallback.
    auto crown = MakeStalledFoliageCrown(32u);
    DagBuildConfig cfgB, cfgC;
    cfgB.foliageLodMode = FoliageLodMode::PreserveAreaCards;
    cfgB.partitionSize = 4;
    cfgC.foliageLodMode = FoliageLodMode::AssemblyFallback;
    cfgC.partitionSize = 4;
    cfgC.foliageRootTriTarget = 16u;
    SnanAsset nullB, nullC;
    REQUIRE(BuildSnanAsset({crown}, cfgB, nullB, &err, nullptr));
    INFO(err);
    REQUIRE(BuildSnanAsset({crown}, cfgC, nullC, &err, nullptr));
    CHECK(ValidateSnanAsset(nullB).ok);
    CHECK(ValidateSnanAsset(nullC).ok);
    CHECK(HasMonotonicGroups(nullB));
    CHECK(HasMonotonicGroups(nullC));
    CHECK(CountRootTris(nullC, 0u) <= 16u);
}
