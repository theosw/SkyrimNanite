#include "viewer/SceneBuilder.h"

#include "autocook/AutoCook.h"
#include "core/Quantization.h"
#include "core/SnanV2Format.h"
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/GrassLod.h"
#include "pipeline/LandscapeMaterials.h"
#include "pipeline/WorldCooker.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/ExclusionRules.h"
#include "viewer/MaterialDetail.h"
#include "viewer/ParentVisibility.h"
#include "world/AnimationCatalog.h"
#include "world/BsaReader.h"
#include "world/EmittanceCatalog.h"
#include "world/FxCatalog.h"
#include "world/WorldCacheFormat.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <exception>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <spdlog/spdlog.h>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

using namespace DirectX;

namespace snan::viewer
{
    namespace
    {
        constexpr float kPi = 3.14159265358979f;

        // =====================================================================================
        // Small math helpers
        // =====================================================================================
        struct V3
        {
            float x = 0.0f, y = 0.0f, z = 0.0f;
        };
        inline V3 operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
        inline V3 operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
        inline V3 operator*(V3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
        inline float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        inline V3 Cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
        inline float Length(V3 a) { return std::sqrt(Dot(a, a)); }
        inline V3 Normalize(V3 a)
        {
            const float l = Length(a);
            return l > 1e-20f ? a * (1.0f / l) : V3{ 0.0f, 0.0f, 1.0f };
        }
        inline V3 Lerp(V3 a, V3 b, float t) { return a + (b - a) * t; }
        inline float Saturate(float v) { return std::clamp(v, 0.0f, 1.0f); }
        inline float SmoothStep(float e0, float e1, float x)
        {
            const float t = Saturate((x - e0) / (e1 - e0));
            return t * t * (3.0f - 2.0f * t);
        }

        // =====================================================================================
        // Deterministic noise
        // =====================================================================================
        inline std::uint32_t HashU32(std::uint32_t h)
        {
            h ^= h >> 16;
            h *= 0x7FEB352Du;
            h ^= h >> 15;
            h *= 0x846CA68Bu;
            h ^= h >> 16;
            return h;
        }

        inline float Hash3(int x, int y, int z, std::uint32_t seed)
        {
            std::uint32_t h = seed * 0x9E3779B1u;
            h = HashU32(h ^ static_cast<std::uint32_t>(x) * 0x85EBCA6Bu);
            h = HashU32(h ^ static_cast<std::uint32_t>(y) * 0xC2B2AE35u);
            h = HashU32(h ^ static_cast<std::uint32_t>(z) * 0x27D4EB2Fu);
            return static_cast<float>(h & 0x00FFFFFFu) / 16777215.0f;
        }

        // Value noise in [-1, 1].
        float ValueNoise(float x, float y, float z, std::uint32_t seed)
        {
            const float fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
            const int ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
            float tx = x - fx, ty = y - fy, tz = z - fz;
            tx = tx * tx * (3.0f - 2.0f * tx);
            ty = ty * ty * (3.0f - 2.0f * ty);
            tz = tz * tz * (3.0f - 2.0f * tz);
            float c[8];
            for (int i = 0; i < 8; ++i) {
                c[i] = Hash3(ix + (i & 1), iy + ((i >> 1) & 1), iz + ((i >> 2) & 1), seed);
            }
            const float x00 = c[0] + (c[1] - c[0]) * tx;
            const float x10 = c[2] + (c[3] - c[2]) * tx;
            const float x01 = c[4] + (c[5] - c[4]) * tx;
            const float x11 = c[6] + (c[7] - c[6]) * tx;
            const float y0 = x00 + (x10 - x00) * ty;
            const float y1 = x01 + (x11 - x01) * ty;
            return (y0 + (y1 - y0) * tz) * 2.0f - 1.0f;
        }

        float Fbm(V3 p, int octaves, std::uint32_t seed, float gain = 0.5f)
        {
            float sum = 0.0f, amp = 1.0f, norm = 0.0f;
            for (int o = 0; o < octaves; ++o) {
                sum += amp * ValueNoise(p.x, p.y, p.z, seed + static_cast<std::uint32_t>(o) * 101u);
                norm += amp;
                amp *= gain;
                p = p * 2.03f;
            }
            return sum / norm;
        }

        float Ridged(V3 p, int octaves, std::uint32_t seed)
        {
            float sum = 0.0f, amp = 1.0f, norm = 0.0f;
            for (int o = 0; o < octaves; ++o) {
                const float n = 1.0f - std::abs(ValueNoise(p.x, p.y, p.z, seed + static_cast<std::uint32_t>(o) * 131u));
                sum += amp * n * n;
                norm += amp;
                amp *= 0.5f;
                p = p * 2.07f;
            }
            return sum / norm;   // [0, 1]
        }

        // =====================================================================================
        // Mesh representation for generation
        // =====================================================================================
        struct MeshVertex
        {
            V3 pos;
            V3 normal;
            float u = 0.0f, v = 0.0f;
            std::uint32_t color = 0xFFFFFFFFu;
        };

        struct MeshData
        {
            std::vector<MeshVertex> vertices;
            std::vector<std::uint32_t> indices;
            std::uint32_t materialIndex = 0;
            bool lockOpenBorder = false;
        };

        void ComputeSmoothNormals(MeshData& m)
        {
            for (auto& v : m.vertices) {
                v.normal = {};
            }
            for (std::size_t i = 0; i + 2 < m.indices.size(); i += 3) {
                const V3 a = m.vertices[m.indices[i]].pos, b = m.vertices[m.indices[i + 1]].pos, c = m.vertices[m.indices[i + 2]].pos;
                const V3 n = Cross(b - a, c - a);
                for (int k = 0; k < 3; ++k) {
                    auto& vn = m.vertices[m.indices[i + static_cast<std::size_t>(k)]].normal;
                    vn = vn + n;
                }
            }
            for (auto& v : m.vertices) {
                v.normal = Normalize(v.normal);
            }
        }

        // Appends a triangle, skipping degenerate index triples; orients so that cross(b-a, c-a) . outward >= 0.
        void PushTri(MeshData& m, std::uint32_t a, std::uint32_t b, std::uint32_t c, V3 outward)
        {
            if (a == b || b == c || a == c) {
                return;
            }
            const V3 n = Cross(m.vertices[b].pos - m.vertices[a].pos, m.vertices[c].pos - m.vertices[a].pos);
            if (Dot(n, outward) < 0.0f) {
                std::swap(b, c);
            }
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(c);
        }

        // Closed lattice over the surface of a box [0..nx]x[0..ny]x[0..nz]; mapFn maps lattice coords -> vertex.
        template <typename MapFn>
        MeshData BuildBoxLattice(int nx, int ny, int nz, MapFn mapFn)
        {
            MeshData m;
            std::unordered_map<std::uint64_t, std::uint32_t> ids;
            auto vid = [&](int i, int j, int k) -> std::uint32_t {
                const std::uint64_t key = (static_cast<std::uint64_t>(i) << 42) | (static_cast<std::uint64_t>(j) << 21) | static_cast<std::uint64_t>(k);
                auto it = ids.find(key);
                if (it != ids.end()) {
                    return it->second;
                }
                const auto id = static_cast<std::uint32_t>(m.vertices.size());
                m.vertices.push_back(mapFn(i, j, k));
                ids.emplace(key, id);
                return id;
            };
            const int dims[3] = { nx, ny, nz };
            for (int axis = 0; axis < 3; ++axis) {
                const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
                for (int side = 0; side < 2; ++side) {
                    for (int u = 0; u < dims[a1]; ++u) {
                        for (int w = 0; w < dims[a2]; ++w) {
                            int c[4][3];
                            const int du[4] = { 0, 1, 1, 0 }, dw[4] = { 0, 0, 1, 1 };
                            for (int q = 0; q < 4; ++q) {
                                c[q][axis] = side ? dims[axis] : 0;
                                c[q][a1] = u + du[q];
                                c[q][a2] = w + dw[q];
                            }
                            std::uint32_t id[4];
                            for (int q = 0; q < 4; ++q) {
                                id[q] = vid(c[q][0], c[q][1], c[q][2]);
                            }
                            const V3 center = (m.vertices[id[0]].pos + m.vertices[id[2]].pos) * 0.5f;
                            V3 out{};
                            (axis == 0 ? out.x : axis == 1 ? out.y : out.z) = side ? 1.0f : -1.0f;
                            (void)center;
                            if (((u + w) & 1) == 0) {
                                PushTri(m, id[0], id[1], id[2], out);
                                PushTri(m, id[0], id[2], id[3], out);
                            } else {
                                PushTri(m, id[0], id[1], id[3], out);
                                PushTri(m, id[1], id[2], id[3], out);
                            }
                        }
                    }
                }
            }
            return m;
        }

        // Surface of revolution around +Z. profile = (radius, z) from bottom to top; radius 0 = pole.
        template <typename RadiusFn>
        MeshData BuildRevolution(const std::vector<std::pair<float, float>>& profile, int segments, RadiusFn radiusFn)
        {
            MeshData m;
            std::vector<std::vector<std::uint32_t>> rings(profile.size());
            for (std::size_t k = 0; k < profile.size(); ++k) {
                const float r = profile[k].first;
                const float z = profile[k].second;
                const float vCoord = static_cast<float>(k) / static_cast<float>(profile.size() - 1);
                if (r <= 0.0f) {
                    MeshVertex mv;
                    mv.pos = { 0.0f, 0.0f, z };
                    mv.u = 0.5f;
                    mv.v = vCoord;
                    rings[k].assign(static_cast<std::size_t>(segments), static_cast<std::uint32_t>(m.vertices.size()));
                    m.vertices.push_back(mv);
                    continue;
                }
                for (int i = 0; i < segments; ++i) {
                    const float theta = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(segments);
                    const float rr = radiusFn(r, z, theta, static_cast<int>(k));
                    MeshVertex mv;
                    mv.pos = { rr * std::cos(theta), rr * std::sin(theta), z };
                    mv.u = static_cast<float>(i) / static_cast<float>(segments);
                    mv.v = vCoord;
                    rings[k].push_back(static_cast<std::uint32_t>(m.vertices.size()));
                    m.vertices.push_back(mv);
                }
            }
            for (std::size_t k = 0; k + 1 < profile.size(); ++k) {
                for (int i = 0; i < segments; ++i) {
                    const int i1 = (i + 1) % segments;
                    const std::uint32_t v0 = rings[k][static_cast<std::size_t>(i)], v1 = rings[k][static_cast<std::size_t>(i1)];
                    const std::uint32_t v2 = rings[k + 1][static_cast<std::size_t>(i1)], v3 = rings[k + 1][static_cast<std::size_t>(i)];
                    // cross(v1-v0, v2-v0) is outward for a bottom->top profile traversed with increasing theta.
                    auto push = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
                        if (a != b && b != c && a != c) {
                            m.indices.insert(m.indices.end(), { a, b, c });
                        }
                    };
                    push(v0, v1, v2);
                    push(v0, v2, v3);
                }
            }
            return m;
        }

        // Spherified-cube lattice mapping.
        V3 CubeToSphere(float x, float y, float z)
        {
            const float x2 = x * x, y2 = y * y, z2 = z * z;
            return { x * std::sqrt(std::max(0.0f, 1.0f - y2 * 0.5f - z2 * 0.5f + y2 * z2 / 3.0f)),
                     y * std::sqrt(std::max(0.0f, 1.0f - z2 * 0.5f - x2 * 0.5f + z2 * x2 / 3.0f)),
                     z * std::sqrt(std::max(0.0f, 1.0f - x2 * 0.5f - y2 * 0.5f + x2 * y2 / 3.0f)) };
        }

        std::uint32_t PackColor(V3 c)
        {
            return PackRgba8(c.x, c.y, c.z, 1.0f);
        }

        // =====================================================================================
        // Mini cluster-LOD DAG builder (clusterlod.h-style)
        // =====================================================================================
        struct Sphere
        {
            V3 c;
            float r = 0.0f;
        };

        struct LodBounds
        {
            Sphere s;
            float error = 0.0f;
        };

        Sphere SphereFromPoints(const std::vector<V3>& pts)
        {
            Sphere s;
            if (pts.empty()) {
                return s;
            }
            V3 mn = pts[0], mx = pts[0];
            for (const V3& p : pts) {
                mn = { std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z) };
                mx = { std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z) };
            }
            s.c = (mn + mx) * 0.5f;
            for (const V3& p : pts) {
                s.r = std::max(s.r, Length(p - s.c));
            }
            s.r *= 1.0001f;
            return s;
        }

        Sphere MergeSpheres(const std::vector<Sphere>& spheres)
        {
            Sphere s;
            if (spheres.empty()) {
                return s;
            }
            V3 mn{ FLT_MAX, FLT_MAX, FLT_MAX }, mx{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
            for (const Sphere& sp : spheres) {
                mn = { std::min(mn.x, sp.c.x - sp.r), std::min(mn.y, sp.c.y - sp.r), std::min(mn.z, sp.c.z - sp.r) };
                mx = { std::max(mx.x, sp.c.x + sp.r), std::max(mx.y, sp.c.y + sp.r), std::max(mx.z, sp.c.z + sp.r) };
            }
            s.c = (mn + mx) * 0.5f;
            for (const Sphere& sp : spheres) {
                s.r = std::max(s.r, Length(sp.c - s.c) + sp.r);
            }
            s.r *= 1.0001f;
            return s;
        }

        std::uint32_t Part1By2(std::uint32_t x)
        {
            x &= 0x3FFu;
            x = (x | (x << 16)) & 0x030000FFu;
            x = (x | (x << 8)) & 0x0300F00Fu;
            x = (x | (x << 4)) & 0x030C30C3u;
            x = (x | (x << 2)) & 0x09249249u;
            return x;
        }

        std::vector<std::uint32_t> MortonOrder(const std::vector<V3>& pts)
        {
            V3 mn{ FLT_MAX, FLT_MAX, FLT_MAX }, mx{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
            for (const V3& p : pts) {
                mn = { std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z) };
                mx = { std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z) };
            }
            const float ext = std::max({ mx.x - mn.x, mx.y - mn.y, mx.z - mn.z, 1e-6f });
            std::vector<std::pair<std::uint32_t, std::uint32_t>> keys(pts.size());
            for (std::size_t i = 0; i < pts.size(); ++i) {
                const auto q = [&](float v, float lo) { return static_cast<std::uint32_t>(std::clamp((v - lo) / ext * 1023.0f, 0.0f, 1023.0f)); };
                keys[i] = { Part1By2(q(pts[i].x, mn.x)) | (Part1By2(q(pts[i].y, mn.y)) << 1) | (Part1By2(q(pts[i].z, mn.z)) << 2),
                            static_cast<std::uint32_t>(i) };
            }
            std::sort(keys.begin(), keys.end());
            std::vector<std::uint32_t> order(pts.size());
            for (std::size_t i = 0; i < keys.size(); ++i) {
                order[i] = keys[i].second;
            }
            return order;
        }

        struct Quadric
        {
            double a[10] = {};
            void AddPlane(double nx, double ny, double nz, double d, double w)
            {
                a[0] += w * nx * nx; a[1] += w * nx * ny; a[2] += w * nx * nz; a[3] += w * nx * d;
                a[4] += w * ny * ny; a[5] += w * ny * nz; a[6] += w * ny * d;
                a[7] += w * nz * nz; a[8] += w * nz * d;
                a[9] += w * d * d;
            }
            void Add(const Quadric& o)
            {
                for (int i = 0; i < 10; ++i) {
                    a[i] += o.a[i];
                }
            }
            [[nodiscard]] double Eval(double x, double y, double z) const
            {
                return a[0] * x * x + 2.0 * a[1] * x * y + 2.0 * a[2] * x * z + 2.0 * a[3] * x +
                       a[4] * y * y + 2.0 * a[5] * y * z + 2.0 * a[6] * y +
                       a[7] * z * z + 2.0 * a[8] * z + a[9];
            }
        };

        class MiniDagBuilder
        {
        public:
            MiniDagBuilder(SnanAsset& asset, std::vector<std::uint8_t> materialDoubleSided)
                : m_asset(asset), m_materialDoubleSided(std::move(materialDoubleSided))
            {
            }

            void AddSubmesh(const MeshData& mesh)
            {
                m_mesh = &mesh;
                const std::size_t vc = mesh.vertices.size();
                m_pos.resize(vc);
                for (std::size_t i = 0; i < vc; ++i) {
                    m_pos[i] = mesh.vertices[i].pos;
                }
                m_stamp.assign(vc, 0u);
                m_stampValue = 0;
                m_localIndex.assign(vc, 0u);
                m_owner.assign(vc, -1);
                m_locked.assign(vc, 0u);
                m_openBorder.assign(vc, 0u);
                if (mesh.lockOpenBorder) {
                    MarkOpenBorder(mesh.indices);
                }

                SnanSubmeshRecord sub{};
                sub.materialIndex = mesh.materialIndex;
                sub.groupOffset = static_cast<std::uint32_t>(m_asset.groups.size());
                sub.clusterOffset = static_cast<std::uint32_t>(m_asset.clusters.size());
                sub.bvhNodeOffset = static_cast<std::uint32_t>(m_asset.bvhNodes.size());

                Build(mesh.indices);

                sub.groupCount = static_cast<std::uint32_t>(m_asset.groups.size()) - sub.groupOffset;
                sub.clusterCount = static_cast<std::uint32_t>(m_asset.clusters.size()) - sub.clusterOffset;
                std::uint32_t maxDepth = 0;
                for (std::uint32_t g = sub.groupOffset; g < sub.groupOffset + sub.groupCount; ++g) {
                    maxDepth = std::max(maxDepth, m_asset.groups[g].depth);
                }
                sub.levelCount = sub.groupCount ? maxDepth + 1u : 0u;
                BuildBvh(sub);
                sub.bvhNodeCount = static_cast<std::uint32_t>(m_asset.bvhNodes.size()) - sub.bvhNodeOffset;

                V3 mn{ FLT_MAX, FLT_MAX, FLT_MAX }, mx{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
                for (std::uint32_t c = sub.clusterOffset; c < sub.clusterOffset + sub.clusterCount; ++c) {
                    const auto& cl = m_asset.clusters[c];
                    mn = { std::min(mn.x, cl.aabbMin[0]), std::min(mn.y, cl.aabbMin[1]), std::min(mn.z, cl.aabbMin[2]) };
                    mx = { std::max(mx.x, cl.aabbMax[0]), std::max(mx.y, cl.aabbMax[1]), std::max(mx.z, cl.aabbMax[2]) };
                }
                if (sub.clusterCount == 0) {
                    mn = mx = {};
                }
                sub.aabbMin[0] = mn.x; sub.aabbMin[1] = mn.y; sub.aabbMin[2] = mn.z;
                sub.aabbMax[0] = mx.x; sub.aabbMax[1] = mx.y; sub.aabbMax[2] = mx.z;
                m_asset.submeshes.push_back(sub);
                m_mesh = nullptr;
            }

        private:
            struct WorkCluster
            {
                std::vector<std::uint32_t> indices;   // global mesh vertex ids
                std::int32_t refined = -1;
                LodBounds bounds;
                std::uint32_t carried = 0;            // levels this cluster was carried forward un-simplified
            };

            static constexpr std::size_t kMaxVerts = kMaxClusterVertices;
            static constexpr std::size_t kMaxTris = kMaxClusterTriangles;
            static constexpr std::size_t kGroupTarget = 8;
            static constexpr std::size_t kGroupMax = 12;

            std::uint32_t NextStamp()
            {
                if (++m_stampValue == 0u) {
                    std::fill(m_stamp.begin(), m_stamp.end(), 0u);
                    m_stampValue = 1u;
                }
                return m_stampValue;
            }

            void MarkOpenBorder(const std::vector<std::uint32_t>& indices)
            {
                std::map<std::pair<std::uint32_t, std::uint32_t>, int> edgeCount;
                for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
                    for (int e = 0; e < 3; ++e) {
                        std::uint32_t a = indices[i + static_cast<std::size_t>(e)], b = indices[i + static_cast<std::size_t>((e + 1) % 3)];
                        if (a > b) {
                            std::swap(a, b);
                        }
                        ++edgeCount[{ a, b }];
                    }
                }
                for (const auto& [e, n] : edgeCount) {
                    if (n == 1) {
                        m_openBorder[e.first] = 1u;
                        m_openBorder[e.second] = 1u;
                    }
                }
            }

            // ---------------------------------------------------------------------------------
            // Clusterization: greedy adjacency growth seeded in Morton order.
            // ---------------------------------------------------------------------------------
            std::vector<std::vector<std::uint32_t>> Clusterize(const std::vector<std::uint32_t>& indices)
            {
                const std::size_t triCount = indices.size() / 3;
                std::vector<std::vector<std::uint32_t>> out;
                if (triCount == 0) {
                    return out;
                }
                std::vector<V3> centroids(triCount);
                for (std::size_t t = 0; t < triCount; ++t) {
                    centroids[t] = (m_pos[indices[t * 3]] + m_pos[indices[t * 3 + 1]] + m_pos[indices[t * 3 + 2]]) * (1.0f / 3.0f);
                }
                // vertex -> triangles CSR (keyed through a local vertex numbering).
                const std::uint32_t st = NextStamp();
                std::vector<std::uint32_t> localVerts;
                for (std::uint32_t idx : indices) {
                    if (m_stamp[idx] != st) {
                        m_stamp[idx] = st;
                        m_localIndex[idx] = static_cast<std::uint32_t>(localVerts.size());
                        localVerts.push_back(idx);
                    }
                }
                std::vector<std::uint32_t> start(localVerts.size() + 1, 0u);
                for (std::uint32_t idx : indices) {
                    ++start[m_localIndex[idx] + 1];
                }
                for (std::size_t i = 1; i < start.size(); ++i) {
                    start[i] += start[i - 1];
                }
                std::vector<std::uint32_t> fill(start.begin(), start.end() - 1);
                std::vector<std::uint32_t> vtris(indices.size());
                for (std::size_t t = 0; t < triCount; ++t) {
                    for (int k = 0; k < 3; ++k) {
                        vtris[fill[m_localIndex[indices[t * 3 + static_cast<std::size_t>(k)]]]++] = static_cast<std::uint32_t>(t);
                    }
                }

                const std::vector<std::uint32_t> order = MortonOrder(centroids);
                std::vector<std::uint8_t> assigned(triCount, 0u);
                std::vector<std::uint32_t> candStamp(triCount, 0u);
                std::vector<std::uint32_t> inCluster(localVerts.size(), 0u);
                std::uint32_t clusterId = 0;

                for (std::uint32_t seed : order) {
                    if (assigned[seed]) {
                        continue;
                    }
                    ++clusterId;
                    std::vector<std::uint32_t> tris;
                    std::vector<std::uint32_t> cands;
                    std::size_t vertCount = 0;
                    V3 centroidSum{};

                    auto add = [&](std::uint32_t t) {
                        assigned[t] = 1u;
                        tris.push_back(t);
                        centroidSum = centroidSum + centroids[t];
                        for (int k = 0; k < 3; ++k) {
                            const std::uint32_t lv = m_localIndex[indices[t * 3 + static_cast<std::size_t>(k)]];
                            if (inCluster[lv] != clusterId) {
                                inCluster[lv] = clusterId;
                                ++vertCount;
                            }
                            for (std::uint32_t j = start[lv]; j < start[lv + 1]; ++j) {
                                const std::uint32_t nt = vtris[j];
                                if (!assigned[nt] && candStamp[nt] != clusterId) {
                                    candStamp[nt] = clusterId;
                                    cands.push_back(nt);
                                }
                            }
                        }
                    };
                    add(seed);

                    while (tris.size() < kMaxTris) {
                        const V3 center = centroidSum * (1.0f / static_cast<float>(tris.size()));
                        std::int64_t best = -1;
                        std::size_t bestNew = 4;
                        float bestDist = FLT_MAX;
                        std::size_t write = 0;
                        for (std::size_t ci = 0; ci < cands.size(); ++ci) {
                            const std::uint32_t t = cands[ci];
                            if (assigned[t]) {
                                continue;
                            }
                            cands[write++] = t;
                            std::size_t newV = 0;
                            std::uint32_t seen[3] = { ~0u, ~0u, ~0u };
                            for (int k = 0; k < 3; ++k) {
                                const std::uint32_t lv = m_localIndex[indices[t * 3 + static_cast<std::size_t>(k)]];
                                if (inCluster[lv] != clusterId && lv != seen[0] && lv != seen[1]) {
                                    ++newV;
                                }
                                seen[k] = lv;
                            }
                            if (vertCount + newV > kMaxVerts) {
                                continue;
                            }
                            const V3 d = centroids[t] - center;
                            const float dist = Dot(d, d);
                            if (newV < bestNew || (newV == bestNew && dist < bestDist)) {
                                best = t;
                                bestNew = newV;
                                bestDist = dist;
                            }
                        }
                        cands.resize(write);
                        if (best < 0) {
                            break;
                        }
                        add(static_cast<std::uint32_t>(best));
                    }

                    std::vector<std::uint32_t> ci;
                    ci.reserve(tris.size() * 3);
                    for (std::uint32_t t : tris) {
                        ci.push_back(indices[t * 3]);
                        ci.push_back(indices[t * 3 + 1]);
                        ci.push_back(indices[t * 3 + 2]);
                    }
                    out.push_back(std::move(ci));
                }
                return out;
            }

            // ---------------------------------------------------------------------------------
            // Partition clusters into groups of ~8 by shared-vertex adjacency.
            // ---------------------------------------------------------------------------------
            std::vector<std::vector<std::uint32_t>> Partition(const std::vector<WorkCluster>& clusters)
            {
                const std::size_t n = clusters.size();
                std::vector<std::vector<std::uint32_t>> groups;
                if (n <= kGroupTarget) {
                    groups.emplace_back(n);
                    std::iota(groups[0].begin(), groups[0].end(), 0u);
                    return groups;
                }
                std::vector<std::pair<std::uint32_t, std::uint32_t>> vc;   // (vertex, cluster)
                for (std::size_t c = 0; c < n; ++c) {
                    const std::uint32_t st = NextStamp();
                    for (std::uint32_t v : clusters[c].indices) {
                        if (m_stamp[v] != st) {
                            m_stamp[v] = st;
                            vc.emplace_back(v, static_cast<std::uint32_t>(c));
                        }
                    }
                }
                std::sort(vc.begin(), vc.end());
                std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> adj(n);   // (neighbor, weight)
                std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;
                for (std::size_t i = 0; i < vc.size();) {
                    std::size_t j = i;
                    while (j < vc.size() && vc[j].first == vc[i].first) {
                        ++j;
                    }
                    for (std::size_t a = i; a < j; ++a) {
                        for (std::size_t b = a + 1; b < j && b < a + 8; ++b) {
                            edges.emplace_back(vc[a].second, vc[b].second);
                        }
                    }
                    i = j;
                }
                std::sort(edges.begin(), edges.end());
                for (std::size_t i = 0; i < edges.size();) {
                    std::size_t j = i;
                    while (j < edges.size() && edges[j] == edges[i]) {
                        ++j;
                    }
                    const auto w = static_cast<std::uint32_t>(j - i);
                    adj[edges[i].first].emplace_back(edges[i].second, w);
                    adj[edges[i].second].emplace_back(edges[i].first, w);
                    i = j;
                }

                std::vector<V3> centers(n);
                for (std::size_t c = 0; c < n; ++c) {
                    centers[c] = clusters[c].bounds.s.c;
                }
                const std::vector<std::uint32_t> order = MortonOrder(centers);
                std::vector<std::int32_t> groupOf(n, -1);
                std::vector<std::uint32_t> weight(n, 0u);
                for (std::uint32_t seed : order) {
                    if (groupOf[seed] >= 0) {
                        continue;
                    }
                    const auto gid = static_cast<std::int32_t>(groups.size());
                    groups.emplace_back();
                    auto& g = groups.back();
                    std::vector<std::uint32_t> frontier;
                    auto add = [&](std::uint32_t c) {
                        groupOf[c] = gid;
                        g.push_back(c);
                        for (const auto& [nb, w] : adj[c]) {
                            if (groupOf[nb] < 0) {
                                if (weight[nb] == 0u) {
                                    frontier.push_back(nb);
                                }
                                weight[nb] += w;
                            }
                        }
                    };
                    add(seed);
                    while (g.size() < kGroupTarget) {
                        std::int64_t best = -1;
                        std::uint32_t bestW = 0;
                        for (std::uint32_t f : frontier) {
                            if (groupOf[f] < 0 && weight[f] > bestW) {
                                bestW = weight[f];
                                best = f;
                            }
                        }
                        if (best < 0) {
                            break;
                        }
                        add(static_cast<std::uint32_t>(best));
                    }
                    for (std::uint32_t f : frontier) {
                        weight[f] = 0u;
                    }
                }

                // Merge tiny groups into their best-connected neighbour group.
                for (std::size_t gi = 0; gi < groups.size(); ++gi) {
                    if (groups[gi].size() >= 3 || groups[gi].empty()) {
                        continue;
                    }
                    std::map<std::int32_t, std::uint32_t> score;
                    for (std::uint32_t c : groups[gi]) {
                        for (const auto& [nb, w] : adj[c]) {
                            const std::int32_t og = groupOf[nb];
                            if (og >= 0 && og != static_cast<std::int32_t>(gi) && groups[static_cast<std::size_t>(og)].size() + groups[gi].size() <= kGroupMax) {
                                score[og] += w;
                            }
                        }
                    }
                    std::int32_t best = -1;
                    std::uint32_t bestW = 0;
                    for (const auto& [og, w] : score) {
                        if (w > bestW) {
                            bestW = w;
                            best = og;
                        }
                    }
                    if (best >= 0) {
                        for (std::uint32_t c : groups[gi]) {
                            groupOf[c] = best;
                            groups[static_cast<std::size_t>(best)].push_back(c);
                        }
                        groups[gi].clear();
                    }
                }
                groups.erase(std::remove_if(groups.begin(), groups.end(), [](const auto& g) { return g.empty(); }), groups.end());
                return groups;
            }

            // ---------------------------------------------------------------------------------
            // QEM half-edge-collapse simplifier with locked vertices (positions never move).
            // ---------------------------------------------------------------------------------
            std::vector<std::uint32_t> Simplify(const std::vector<std::uint32_t>& indices, std::size_t targetTris, float& outError)
            {
                outError = 0.0f;
                const std::uint32_t st = NextStamp();
                std::vector<std::uint32_t> globalOf;
                for (std::uint32_t idx : indices) {
                    if (m_stamp[idx] != st) {
                        m_stamp[idx] = st;
                        m_localIndex[idx] = static_cast<std::uint32_t>(globalOf.size());
                        globalOf.push_back(idx);
                    }
                }
                const std::size_t vn = globalOf.size();
                const std::size_t tn = indices.size() / 3;
                std::vector<std::array<std::uint32_t, 3>> tris(tn);
                for (std::size_t t = 0; t < tn; ++t) {
                    for (int k = 0; k < 3; ++k) {
                        tris[t][static_cast<std::size_t>(k)] = m_localIndex[indices[t * 3 + static_cast<std::size_t>(k)]];
                    }
                }
                std::vector<std::uint8_t> triAlive(tn, 1u);
                std::vector<std::uint8_t> vAlive(vn, 1u);
                std::vector<std::uint8_t> locked(vn, 0u);
                std::vector<std::uint8_t> border(vn, 0u);
                std::vector<std::uint32_t> version(vn, 0u);
                std::vector<std::vector<std::uint32_t>> vtris(vn);
                std::vector<Quadric> q(vn);
                std::vector<double> qArea(vn, 0.0);
                for (std::size_t v = 0; v < vn; ++v) {
                    locked[v] = (m_locked[globalOf[v]] || m_openBorder[globalOf[v]]) ? 1u : 0u;
                }
                auto P = [&](std::uint32_t lv) { return m_pos[globalOf[lv]]; };

                for (std::size_t t = 0; t < tn; ++t) {
                    const V3 a = P(tris[t][0]), b = P(tris[t][1]), c = P(tris[t][2]);
                    const V3 n = Cross(b - a, c - a);
                    const float len = Length(n);
                    for (std::uint32_t lv : tris[t]) {
                        vtris[lv].push_back(static_cast<std::uint32_t>(t));
                    }
                    if (len <= 1e-20f) {
                        continue;
                    }
                    const V3 un = n * (1.0f / len);
                    const double area = 0.5 * static_cast<double>(len);
                    const double d = -static_cast<double>(Dot(un, a));
                    for (std::uint32_t lv : tris[t]) {
                        q[lv].AddPlane(un.x, un.y, un.z, d, area);
                        qArea[lv] += area / 3.0;
                    }
                }

                // Boundary edges of the merged set (group boundary or open mesh border).
                std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> edgeTri;
                std::map<std::pair<std::uint32_t, std::uint32_t>, int> edgeCount;
                for (std::size_t t = 0; t < tn; ++t) {
                    for (int e = 0; e < 3; ++e) {
                        std::uint32_t a = tris[t][static_cast<std::size_t>(e)], b = tris[t][static_cast<std::size_t>((e + 1) % 3)];
                        if (a > b) {
                            std::swap(a, b);
                        }
                        ++edgeCount[{ a, b }];
                        edgeTri[{ a, b }] = static_cast<std::uint32_t>(t);
                    }
                }
                for (const auto& [e, cnt] : edgeCount) {
                    if (cnt != 1) {
                        continue;
                    }
                    border[e.first] = border[e.second] = 1u;
                    const auto& tr = tris[edgeTri[e]];
                    const V3 a = P(e.first), b = P(e.second);
                    const V3 tn3 = Cross(P(tr[1]) - P(tr[0]), P(tr[2]) - P(tr[0]));
                    const V3 edge = b - a;
                    const V3 bn = Normalize(Cross(edge, Normalize(tn3)));
                    const double w = static_cast<double>(Dot(edge, edge)) * 4.0;
                    const double d = -static_cast<double>(Dot(bn, a));
                    q[e.first].AddPlane(bn.x, bn.y, bn.z, d, w);
                    q[e.second].AddPlane(bn.x, bn.y, bn.z, d, w);
                }

                struct Cand
                {
                    double cost;
                    std::uint32_t u, v, verU, verV;
                    bool operator>(const Cand& o) const { return cost > o.cost; }
                };
                std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> heap;
                auto costOf = [&](std::uint32_t u, std::uint32_t v) {
                    Quadric s = q[u];
                    s.Add(q[v]);
                    const V3 p = P(v);
                    return std::max(0.0, s.Eval(p.x, p.y, p.z));
                };
                auto pushEdge = [&](std::uint32_t u, std::uint32_t v) {
                    if (!locked[u]) {
                        heap.push({ costOf(u, v), u, v, version[u], version[v] });
                    }
                };
                for (const auto& [e, cnt] : edgeCount) {
                    (void)cnt;
                    pushEdge(e.first, e.second);
                    pushEdge(e.second, e.first);
                }

                std::size_t aliveTris = tn;
                std::vector<std::uint32_t> nbU, nbV;
                auto gatherNeighbors = [&](std::uint32_t x, std::vector<std::uint32_t>& out) {
                    out.clear();
                    for (std::uint32_t t : vtris[x]) {
                        if (!triAlive[t]) {
                            continue;
                        }
                        for (std::uint32_t y : tris[t]) {
                            if (y != x && std::find(out.begin(), out.end(), y) == out.end()) {
                                out.push_back(y);
                            }
                        }
                    }
                };

                double maxErr = 0.0;
                while (aliveTris > targetTris && !heap.empty()) {
                    const Cand c = heap.top();
                    heap.pop();
                    const std::uint32_t u = c.u, v = c.v;
                    if (!vAlive[u] || !vAlive[v] || version[u] != c.verU || version[v] != c.verV) {
                        continue;
                    }
                    // Edge must still exist; count triangles sharing it.
                    std::size_t shared = 0;
                    for (std::uint32_t t : vtris[u]) {
                        if (triAlive[t] && (tris[t][0] == v || tris[t][1] == v || tris[t][2] == v)) {
                            ++shared;
                        }
                    }
                    if (shared == 0) {
                        continue;
                    }
                    // Border vertices may only slide along their border edge.
                    if (border[u] && shared != 1) {
                        continue;
                    }
                    // Link condition.
                    gatherNeighbors(u, nbU);
                    gatherNeighbors(v, nbV);
                    std::size_t common = 0;
                    for (std::uint32_t x : nbU) {
                        if (std::find(nbV.begin(), nbV.end(), x) != nbV.end()) {
                            ++common;
                        }
                    }
                    if (common != shared) {
                        continue;
                    }
                    // Flip / degeneracy check.
                    bool ok = true;
                    const V3 pv = P(v);
                    for (std::uint32_t t : vtris[u]) {
                        if (!triAlive[t]) {
                            continue;
                        }
                        const auto& tr = tris[t];
                        if (tr[0] == v || tr[1] == v || tr[2] == v) {
                            continue;
                        }
                        V3 p[3] = { P(tr[0]), P(tr[1]), P(tr[2]) };
                        const V3 nOld = Cross(p[1] - p[0], p[2] - p[0]);
                        for (int k = 0; k < 3; ++k) {
                            if (tr[static_cast<std::size_t>(k)] == u) {
                                p[k] = pv;
                            }
                        }
                        const V3 nNew = Cross(p[1] - p[0], p[2] - p[0]);
                        const float lo = Length(nOld), ln = Length(nNew);
                        if (ln <= 1e-12f * std::max(lo, 1e-20f) || ln <= 1e-20f || Dot(nOld, nNew) < 0.25f * lo * ln) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        continue;
                    }

                    // Apply u -> v.
                    for (std::uint32_t t : vtris[u]) {
                        if (!triAlive[t]) {
                            continue;
                        }
                        auto& tr = tris[t];
                        if (tr[0] == v || tr[1] == v || tr[2] == v) {
                            triAlive[t] = 0u;
                            --aliveTris;
                            continue;
                        }
                        for (auto& x : tr) {
                            if (x == u) {
                                x = v;
                            }
                        }
                        vtris[v].push_back(t);
                    }
                    vAlive[u] = 0u;
                    q[v].Add(q[u]);
                    qArea[v] += qArea[u];
                    ++version[v];
                    const double areaNorm = std::max(qArea[v], 1e-12);
                    maxErr = std::max(maxErr, std::sqrt(c.cost / areaNorm));

                    gatherNeighbors(v, nbV);
                    for (std::uint32_t x : nbV) {
                        pushEdge(v, x);
                        pushEdge(x, v);
                    }
                }

                std::vector<std::uint32_t> out;
                out.reserve(aliveTris * 3);
                for (std::size_t t = 0; t < tn; ++t) {
                    if (triAlive[t]) {
                        for (std::uint32_t lv : tris[t]) {
                            out.push_back(globalOf[lv]);
                        }
                    }
                }
                outError = static_cast<float>(maxErr);
                return out;
            }

            // ---------------------------------------------------------------------------------
            // DAG build loop (mirrors clodBuild).
            // ---------------------------------------------------------------------------------
            LodBounds PreciseBounds(const std::vector<std::uint32_t>& indices)
            {
                std::vector<V3> pts;
                pts.reserve(indices.size());
                for (std::uint32_t i : indices) {
                    pts.push_back(m_pos[i]);
                }
                return { SphereFromPoints(pts), 0.0f };
            }

            void Build(const std::vector<std::uint32_t>& indices)
            {
                std::vector<WorkCluster> clusters;
                for (auto& ci : Clusterize(indices)) {
                    WorkCluster wc;
                    wc.bounds = PreciseBounds(ci);
                    wc.indices = std::move(ci);
                    clusters.push_back(std::move(wc));
                }

                std::uint32_t depth = 0;
                while (clusters.size() > 1 && depth < 40) {
                    const auto groups = Partition(clusters);

                    // Lock vertices shared between different groups at this level.
                    std::vector<std::uint32_t> touched;
                    for (std::size_t g = 0; g < groups.size(); ++g) {
                        for (std::uint32_t c : groups[g]) {
                            for (std::uint32_t v : clusters[c].indices) {
                                if (m_owner[v] < 0) {
                                    m_owner[v] = static_cast<std::int32_t>(g);
                                    touched.push_back(v);
                                } else if (m_owner[v] != static_cast<std::int32_t>(g)) {
                                    m_locked[v] = 1u;
                                }
                            }
                        }
                    }

                    std::vector<WorkCluster> pending;
                    bool progress = false;
                    for (const auto& group : groups) {
                        std::vector<std::uint32_t> merged;
                        std::vector<Sphere> spheres;
                        float childError = 0.0f;
                        for (std::uint32_t c : group) {
                            merged.insert(merged.end(), clusters[c].indices.begin(), clusters[c].indices.end());
                            spheres.push_back(clusters[c].bounds.s);
                            childError = std::max(childError, clusters[c].bounds.error);
                        }
                        LodBounds bounds{ MergeSpheres(spheres), childError };

                        const std::size_t mergedTris = merged.size() / 3;
                        float err = 0.0f;
                        std::vector<std::uint32_t> simplified;
                        if (group.size() > 1 || mergedTris > kMaxTris / 2) {
                            simplified = Simplify(merged, mergedTris / 2, err);
                        } else {
                            simplified = merged;
                        }
                        if (static_cast<double>(simplified.size()) > static_cast<double>(merged.size()) * 0.85) {
                            // Stuck (boundary mostly locked). Instead of terminating this part of the DAG early, carry
                            // the clusters forward un-simplified: next level they are regrouped with different
                            // neighbours, so their old group boundary becomes simplifiable. This is equivalent to an
                            // identity simplification and keeps the cut crack-free (boundaries were locked at this level).
                            const bool carry = groups.size() > 1 && std::all_of(group.begin(), group.end(),
                                [&](std::uint32_t c) { return clusters[c].carried < 3u; });
                            if (carry) {
                                for (std::uint32_t c : group) {
                                    WorkCluster wc = clusters[c];
                                    ++wc.carried;
                                    pending.push_back(std::move(wc));
                                }
                            } else {
                                bounds.error = FLT_MAX;   // terminal: simplification is stuck for good
                                OutputGroup(clusters, group, bounds, depth, true);
                            }
                            continue;
                        }
                        progress = true;
                        bounds.error = std::max(bounds.error, err);
                        const std::int32_t refined = OutputGroup(clusters, group, bounds, depth, false);
                        for (auto& ci : Clusterize(simplified)) {
                            WorkCluster wc;
                            wc.indices = std::move(ci);
                            wc.refined = refined;
                            wc.bounds = bounds;
                            pending.push_back(std::move(wc));
                        }
                    }
                    for (std::uint32_t v : touched) {
                        m_owner[v] = -1;
                        m_locked[v] = 0u;
                    }
                    if (!progress) {
                        // Nothing simplified at this level: the pending set holds only carried clusters -> terminal.
                        std::vector<WorkCluster> carriedClusters;
                        carriedClusters.swap(pending);
                        const auto finalGroups = Partition(carriedClusters);
                        for (const auto& group : finalGroups) {
                            std::vector<Sphere> spheres;
                            for (std::uint32_t c : group) {
                                spheres.push_back(carriedClusters[c].bounds.s);
                            }
                            OutputGroup(carriedClusters, group, LodBounds{ MergeSpheres(spheres), FLT_MAX }, depth, true);
                        }
                        clusters.clear();
                        break;
                    }
                    clusters.swap(pending);
                    ++depth;
                }

                if (!clusters.empty()) {
                    std::vector<std::uint32_t> all(clusters.size());
                    std::iota(all.begin(), all.end(), 0u);
                    std::vector<Sphere> spheres;
                    for (const auto& c : clusters) {
                        spheres.push_back(c.bounds.s);
                    }
                    LodBounds b{ MergeSpheres(spheres), FLT_MAX };
                    OutputGroup(clusters, all, b, depth, true);
                }
            }

            std::int32_t OutputGroup(const std::vector<WorkCluster>& clusters, const std::vector<std::uint32_t>& members,
                const LodBounds& bounds, std::uint32_t depth, bool terminal)
            {
                const auto gid = static_cast<std::int32_t>(m_asset.groups.size());
                SnanGpuGroup g{};
                g.center[0] = bounds.s.c.x;
                g.center[1] = bounds.s.c.y;
                g.center[2] = bounds.s.c.z;
                g.radius = bounds.s.r;
                g.error = bounds.error;
                g.clusterOffset = static_cast<std::uint32_t>(m_asset.clusters.size());
                g.clusterCount = static_cast<std::uint32_t>(members.size());
                g.depth = depth;
                m_asset.groups.push_back(g);

                const std::uint32_t material = m_mesh->materialIndex;
                const bool doubleSided = material < m_materialDoubleSided.size() && m_materialDoubleSided[material] != 0u;
                for (std::uint32_t ci : members) {
                    EmitCluster(clusters[ci], static_cast<std::uint32_t>(gid), depth, material,
                        static_cast<std::uint8_t>((doubleSided ? kClusterFlagDoubleSided : 0u) | (terminal ? kClusterFlagTerminalRoot : 0u)));
                }
                return gid;
            }

            void EmitCluster(const WorkCluster& wc, std::uint32_t parentGroup, std::uint32_t depth, std::uint32_t material, std::uint8_t flags)
            {
                SnanGpuCluster c{};
                const std::uint32_t st = NextStamp();
                std::vector<std::uint32_t> local;
                for (std::uint32_t idx : wc.indices) {
                    if (m_stamp[idx] != st) {
                        m_stamp[idx] = st;
                        m_localIndex[idx] = static_cast<std::uint32_t>(local.size());
                        local.push_back(idx);
                    }
                }
                c.vertexOffset = static_cast<std::uint32_t>(m_asset.vertices.size());
                c.triangleOffset = static_cast<std::uint32_t>(m_asset.packedTriangles.size());
                std::vector<V3> pts;
                for (std::uint32_t gv : local) {
                    const MeshVertex& mv = m_mesh->vertices[gv];
                    SnanGpuVertex v{};
                    v.pos[0] = mv.pos.x;
                    v.pos[1] = mv.pos.y;
                    v.pos[2] = mv.pos.z;
                    v.octNormal = EncodeOctahedralSnorm16(mv.normal.x, mv.normal.y, mv.normal.z);
                    const V3 ref = std::abs(mv.normal.z) < 0.9f ? V3{ 0.0f, 0.0f, 1.0f } : V3{ 1.0f, 0.0f, 0.0f };
                    const V3 tan = Normalize(Cross(ref, mv.normal));
                    v.octTangent = EncodeOctahedralSnorm16(tan.x, tan.y, tan.z);
                    v.uvHalf = PackHalf2(mv.u, mv.v);
                    v.colorRgba8 = mv.color;
                    v.aux = 0u;
                    m_asset.vertices.push_back(v);
                    pts.push_back(mv.pos);
                }
                for (std::size_t t = 0; t + 2 < wc.indices.size(); t += 3) {
                    m_asset.packedTriangles.push_back(PackTriangle(static_cast<std::uint8_t>(m_localIndex[wc.indices[t]]),
                        static_cast<std::uint8_t>(m_localIndex[wc.indices[t + 1]]), static_cast<std::uint8_t>(m_localIndex[wc.indices[t + 2]])));
                }

                const Sphere s = SphereFromPoints(pts);
                V3 mn = pts[0], mx = pts[0];
                for (const V3& p : pts) {
                    mn = { std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z) };
                    mx = { std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z) };
                }
                c.center[0] = s.c.x; c.center[1] = s.c.y; c.center[2] = s.c.z;
                c.radius = s.r;
                c.aabbMin[0] = mn.x; c.aabbMin[1] = mn.y; c.aabbMin[2] = mn.z;
                c.aabbMax[0] = mx.x; c.aabbMax[1] = mx.y; c.aabbMax[2] = mx.z;
                c.refinedGroup = wc.refined;
                c.parentGroup = parentGroup;
                c.packedCounts = PackClusterCounts(static_cast<std::uint16_t>(local.size()), static_cast<std::uint16_t>(wc.indices.size() / 3));
                c.packedMeta = PackClusterMeta(static_cast<std::uint16_t>(material), static_cast<std::uint8_t>(std::min(depth, 255u)), flags);
                ComputeCone(wc.indices, s, c);
                m_asset.clusters.push_back(c);
            }

            // meshopt_computeClusterBounds-compatible normal cone (axis/cutoff s8 + apex).
            void ComputeCone(const std::vector<std::uint32_t>& indices, const Sphere& s, SnanGpuCluster& c)
            {
                std::vector<std::array<float, 4>> planes;
                V3 sum{};
                for (std::size_t t = 0; t + 2 < indices.size(); t += 3) {
                    const V3 a = m_pos[indices[t]], b = m_pos[indices[t + 1]], d = m_pos[indices[t + 2]];
                    const V3 n = Cross(b - a, d - a);
                    const float len = Length(n);
                    if (len <= 0.0f) {
                        continue;
                    }
                    const V3 un = n * (1.0f / len);
                    planes.push_back({ un.x, un.y, un.z, -Dot(un, a) });
                    sum = sum + un;
                }
                c.coneApex[0] = s.c.x;
                c.coneApex[1] = s.c.y;
                c.coneApex[2] = s.c.z;
                c.packedCone = PackConeSnorm8(0, 0, 0, 127);
                if (planes.empty() || Length(sum) < 1e-6f) {
                    return;
                }
                const V3 axis = Normalize(sum);
                float mindp = 1.0f;
                for (const auto& p : planes) {
                    mindp = std::min(mindp, p[0] * axis.x + p[1] * axis.y + p[2] * axis.z);
                }
                if (mindp <= 0.1f) {
                    return;
                }
                float maxt = 0.0f;
                for (const auto& p : planes) {
                    const float dc = s.c.x * p[0] + s.c.y * p[1] + s.c.z * p[2] + p[3];
                    const float dn = axis.x * p[0] + axis.y * p[1] + axis.z * p[2];
                    maxt = std::max(maxt, dc / dn);
                }
                const V3 apex = s.c - axis * maxt;
                c.coneApex[0] = apex.x;
                c.coneApex[1] = apex.y;
                c.coneApex[2] = apex.z;
                const float cutoff = std::sqrt(1.0f - mindp * mindp);
                auto q8 = [](float v) { return static_cast<int>(v * 127.0f + (v >= 0.0f ? 0.5f : -0.5f)); };
                const int ax = q8(axis.x), ay = q8(axis.y), az = q8(axis.z);
                const float e = std::abs(static_cast<float>(ax) / 127.0f - axis.x) + std::abs(static_cast<float>(ay) / 127.0f - axis.y) +
                                std::abs(static_cast<float>(az) / 127.0f - axis.z);
                const int cs8 = std::min(127, static_cast<int>(127.0f * (cutoff + e) + 1.0f));
                c.packedCone = PackConeSnorm8(static_cast<std::int8_t>(ax), static_cast<std::int8_t>(ay), static_cast<std::int8_t>(az), static_cast<std::int8_t>(cs8));
            }

            // Per-level BVH forest over this submesh's groups (clodBuildHierarchy layout).
            void BuildBvh(const SnanSubmeshRecord& sub)
            {
                const std::uint32_t base = static_cast<std::uint32_t>(m_asset.bvhNodes.size());
                const std::uint32_t levels = sub.levelCount;
                m_asset.bvhNodes.resize(base + levels);
                auto merge = [&](std::uint32_t first, std::uint32_t count, SnanGpuBvhNode& node) {
                    std::vector<Sphere> spheres;
                    float err = 0.0f;
                    for (std::uint32_t i = 0; i < count; ++i) {
                        const auto& ch = m_asset.bvhNodes[first + i];
                        spheres.push_back({ { ch.center[0], ch.center[1], ch.center[2] }, ch.radius });
                        err = std::max(err, ch.error);
                    }
                    const Sphere s = MergeSpheres(spheres);
                    node.center[0] = s.c.x; node.center[1] = s.c.y; node.center[2] = s.c.z;
                    node.radius = s.r;
                    node.error = err;
                    node.groupIndex = -1;
                    node.childOffset = first;
                    node.childCount = count;
                };
                for (std::uint32_t level = 0; level < levels; ++level) {
                    std::uint32_t first = static_cast<std::uint32_t>(m_asset.bvhNodes.size());
                    std::uint32_t count = 0;
                    for (std::uint32_t g = sub.groupOffset; g < sub.groupOffset + sub.groupCount; ++g) {
                        const auto& grp = m_asset.groups[g];
                        if (grp.depth != level) {
                            continue;
                        }
                        SnanGpuBvhNode leaf{};
                        leaf.center[0] = grp.center[0]; leaf.center[1] = grp.center[1]; leaf.center[2] = grp.center[2];
                        leaf.radius = grp.radius;
                        leaf.error = grp.error;
                        leaf.groupIndex = static_cast<std::int32_t>(g);
                        m_asset.bvhNodes.push_back(leaf);
                        ++count;
                    }
                    while (count > 8u) {
                        const std::uint32_t parentFirst = static_cast<std::uint32_t>(m_asset.bvhNodes.size());
                        std::uint32_t parents = 0;
                        for (std::uint32_t i = 0; i < count; i += 8u) {
                            SnanGpuBvhNode p{};
                            merge(first + i, std::min(8u, count - i), p);
                            m_asset.bvhNodes.push_back(p);
                            ++parents;
                        }
                        first = parentFirst;
                        count = parents;
                    }
                    SnanGpuBvhNode root{};
                    if (count > 0) {
                        merge(first, count, root);
                    } else {
                        root.groupIndex = -1;
                        root.childOffset = 0;
                        root.childCount = 0;
                    }
                    m_asset.bvhNodes[base + level] = root;
                }
            }

            SnanAsset& m_asset;
            std::vector<std::uint8_t> m_materialDoubleSided;
            const MeshData* m_mesh = nullptr;
            std::vector<V3> m_pos;
            std::vector<std::uint32_t> m_stamp;
            std::uint32_t m_stampValue = 0;
            std::vector<std::uint32_t> m_localIndex;
            std::vector<std::int32_t> m_owner;
            std::vector<std::uint8_t> m_locked;
            std::vector<std::uint8_t> m_openBorder;
        };

        SnanMaterialRecord MakeMaterial(float r, float g, float b, std::uint32_t flags, const char* name)
        {
            SnanMaterialRecord m{};
            m.baseColor[0] = r;
            m.baseColor[1] = g;
            m.baseColor[2] = b;
            m.baseColor[3] = 1.0f;
            m.flags = flags;
            m.diffusePath = std::string("procedural/") + name;
            return m;
        }

        SnanAsset FinalizeAsset(std::vector<SnanMaterialRecord> materials, std::vector<MeshData>& meshes, std::uint64_t hashSeed)
        {
            SnanAsset asset{};
            asset.materials = std::move(materials);
            std::vector<std::uint8_t> ds;
            for (const auto& m : asset.materials) {
                ds.push_back((m.flags & kMaterialFlagDoubleSided) ? 1u : 0u);
            }
            MiniDagBuilder builder(asset, ds);
            for (auto& mesh : meshes) {
                ComputeSmoothNormals(mesh);
                builder.AddSubmesh(mesh);
            }
            V3 mn{ FLT_MAX, FLT_MAX, FLT_MAX }, mx{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
            for (const auto& v : asset.vertices) {
                mn = { std::min(mn.x, v.pos[0]), std::min(mn.y, v.pos[1]), std::min(mn.z, v.pos[2]) };
                mx = { std::max(mx.x, v.pos[0]), std::max(mx.y, v.pos[1]), std::max(mx.z, v.pos[2]) };
            }
            asset.aabbMin[0] = mn.x; asset.aabbMin[1] = mn.y; asset.aabbMin[2] = mn.z;
            asset.aabbMax[0] = mx.x; asset.aabbMax[1] = mx.y; asset.aabbMax[2] = mx.z;
            const V3 c = (mn + mx) * 0.5f;
            float r = 0.0f;
            for (const auto& v : asset.vertices) {
                r = std::max(r, Length(V3{ v.pos[0], v.pos[1], v.pos[2] } - c));
            }
            asset.boundingSphere[0] = c.x;
            asset.boundingSphere[1] = c.y;
            asset.boundingSphere[2] = c.z;
            asset.boundingSphere[3] = r;
            if (asset.materials.size() > 0 && (asset.materials[0].flags & kMaterialFlagFoliage)) {
                asset.flags |= kAssetFlagFoliage;
            }
            asset.flags |= kAssetFlagHasVertexColors | kAssetFlagHasTangents;
            asset.sourceHash = ComputeFnv1a64(asset.vertices.data(), asset.vertices.size() * sizeof(SnanGpuVertex)) ^ hashSeed;
            return asset;
        }

        // =====================================================================================
        // Shapes
        // =====================================================================================
        MeshData MakeRockMesh(int n, std::uint32_t seed, float radius, V3 stretch, float amp, float freq, bool ridged, V3 rockColor, bool snowCaps)
        {
            MeshData m = BuildBoxLattice(n, n, n, [&](int i, int j, int k) {
                const float x = static_cast<float>(i) / static_cast<float>(n) * 2.0f - 1.0f;
                const float y = static_cast<float>(j) / static_cast<float>(n) * 2.0f - 1.0f;
                const float z = static_cast<float>(k) / static_cast<float>(n) * 2.0f - 1.0f;
                const V3 dir = Normalize(CubeToSphere(x, y, z));
                const V3 np = dir * freq;
                const float noise = ridged ? (Ridged(np, 5, seed) * 2.0f - 0.8f) : Fbm(np, 5, seed);
                const float r = radius * (1.0f + amp * noise);
                MeshVertex v;
                v.pos = { dir.x * r * stretch.x, dir.y * r * stretch.y, dir.z * r * stretch.z };
                v.u = 0.5f + std::atan2(dir.y, dir.x) / (2.0f * kPi);
                v.v = 0.5f + std::asin(std::clamp(dir.z, -1.0f, 1.0f)) / kPi;
                const float tint = 0.85f + 0.15f * Fbm(np * 3.0f, 3, seed + 7u);
                V3 col = rockColor * tint;
                if (snowCaps) {
                    const float snow = SmoothStep(0.25f, 0.55f, dir.z + 0.12f * Fbm(np * 2.0f, 3, seed + 11u));
                    col = Lerp(col, V3{ 0.93f, 0.94f, 0.97f }, snow);
                }
                v.color = PackColor(col);
                return v;
            });
            return m;
        }

        float TileHeightLocal(std::uint32_t variant, float lx, float ly)
        {
            constexpr float kTile = 8192.0f;
            const float u = lx / kTile + 0.5f, w = ly / kTile + 0.5f;
            const float window = std::pow(std::max(0.0f, std::sin(kPi * Saturate(u)) * std::sin(kPi * Saturate(w))), 0.6f);
            const float hills = Fbm({ lx / 2600.0f, ly / 2600.0f, static_cast<float>(variant) * 7.31f }, 5, 1000u + variant) * 0.5f + 0.5f;
            return 750.0f * hills * window;
        }

        MeshData MakeTerrainTile(int g, std::uint32_t variant)
        {
            constexpr float kTile = 8192.0f;
            MeshData m;
            m.lockOpenBorder = true;
            for (int j = 0; j <= g; ++j) {
                for (int i = 0; i <= g; ++i) {
                    const float x = (static_cast<float>(i) / static_cast<float>(g) - 0.5f) * kTile;
                    const float y = (static_cast<float>(j) / static_cast<float>(g) - 0.5f) * kTile;
                    MeshVertex v;
                    v.pos = { x, y, TileHeightLocal(variant, x, y) };
                    v.u = static_cast<float>(i) / static_cast<float>(g);
                    v.v = static_cast<float>(j) / static_cast<float>(g);
                    const float n = Fbm({ x / 900.0f, y / 900.0f, 3.0f }, 3, 77u + variant);
                    const V3 grass{ 0.40f, 0.43f, 0.27f }, dirt{ 0.42f, 0.36f, 0.27f };
                    v.color = PackColor(Lerp(grass, dirt, Saturate(n * 0.8f + 0.4f)));
                    m.vertices.push_back(v);
                }
            }
            const auto id = [&](int i, int j) { return static_cast<std::uint32_t>(j * (g + 1) + i); };
            for (int j = 0; j < g; ++j) {
                for (int i = 0; i < g; ++i) {
                    const V3 up{ 0.0f, 0.0f, 1.0f };
                    if (((i + j) & 1) == 0) {
                        PushTri(m, id(i, j), id(i + 1, j), id(i + 1, j + 1), up);
                        PushTri(m, id(i, j), id(i + 1, j + 1), id(i, j + 1), up);
                    } else {
                        PushTri(m, id(i, j), id(i + 1, j), id(i, j + 1), up);
                        PushTri(m, id(i + 1, j), id(i + 1, j + 1), id(i, j + 1), up);
                    }
                }
            }
            return m;
        }

        std::vector<std::pair<float, float>> ResampleProfile(const std::vector<std::pair<float, float>>& pts, int perSegment)
        {
            std::vector<std::pair<float, float>> out;
            for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
                for (int s = 0; s < perSegment; ++s) {
                    const float t = static_cast<float>(s) / static_cast<float>(perSegment);
                    const float r = pts[i].first + (pts[i + 1].first - pts[i].first) * t;
                    const float z = pts[i].second + (pts[i + 1].second - pts[i].second) * t;
                    // keep poles exact
                    out.emplace_back((s == 0 && pts[i].first == 0.0f) ? 0.0f : r, z);
                }
            }
            out.push_back(pts.back());
            return out;
        }

        void ColorizeAll(MeshData& m, V3 base, std::uint32_t seed, float variation)
        {
            for (auto& v : m.vertices) {
                const float n = Fbm(v.pos * (1.0f / 120.0f), 3, seed);
                v.color = PackColor(base * (1.0f + variation * n));
            }
        }

        SnanAsset MakeTowerAsset(std::uint32_t seed, int segments, int rows)
        {
            const std::vector<std::pair<float, float>> bodyKeys = {
                { 0.0f, 0.0f }, { 300.0f, 0.0f }, { 290.0f, 80.0f }, { 240.0f, 160.0f }, { 225.0f, 1350.0f },
                { 270.0f, 1380.0f }, { 270.0f, 1500.0f }, { 235.0f, 1500.0f }, { 0.0f, 1500.0f }
            };
            const auto body = ResampleProfile(bodyKeys, std::max(2, rows / 8));
            MeshData stone = BuildRevolution(body, segments, [&](float r, float z, float theta, int) {
                const float blocks = 0.025f * Fbm({ std::cos(theta) * 6.0f, std::sin(theta) * 6.0f, z / 60.0f }, 3, seed);
                const float crenel = (z > 1380.0f && std::sin(theta * 12.0f) > 0.3f) ? 1.04f : 1.0f;
                return r * (1.0f + blocks) * crenel;
            });
            stone.materialIndex = 0;
            ColorizeAll(stone, { 0.66f, 0.63f, 0.57f }, seed + 3u, 0.12f);

            const std::vector<std::pair<float, float>> roofKeys = { { 0.0f, 1490.0f }, { 285.0f, 1490.0f }, { 0.0f, 2150.0f } };
            MeshData roof = BuildRevolution(ResampleProfile(roofKeys, std::max(2, rows / 4)), segments, [&](float r, float z, float theta, int) {
                return r * (1.0f + 0.02f * Fbm({ std::cos(theta) * 9.0f, std::sin(theta) * 9.0f, z / 40.0f }, 2, seed + 5u));
            });
            roof.materialIndex = 1;
            ColorizeAll(roof, { 0.52f, 0.16f, 0.12f }, seed + 9u, 0.10f);

            std::vector<MeshData> meshes;
            meshes.push_back(std::move(stone));
            meshes.push_back(std::move(roof));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "tower_stone"),
                                   MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "tower_roof") },
                meshes, 0x70E3ull + seed);
        }

        SnanAsset MakePineAsset(std::uint32_t seed, int segments)
        {
            const float height = 1150.0f + 250.0f * Hash3(static_cast<int>(seed), 1, 2, 3u);
            const std::vector<std::pair<float, float>> trunkKeys = {
                { 0.0f, -40.0f }, { 45.0f, -40.0f }, { 34.0f, 300.0f }, { 14.0f, height * 0.85f }, { 0.0f, height * 0.9f }
            };
            MeshData trunk = BuildRevolution(ResampleProfile(trunkKeys, 6), std::max(8, segments / 3), [&](float r, float z, float theta, int) {
                return r * (1.0f + 0.08f * Fbm({ std::cos(theta) * 3.0f, std::sin(theta) * 3.0f, z / 50.0f }, 2, seed));
            });
            trunk.materialIndex = 0;
            ColorizeAll(trunk, { 0.36f, 0.25f, 0.16f }, seed + 1u, 0.15f);

            MeshData foliage;
            foliage.materialIndex = 1;
            const int tiers = 4;
            for (int t = 0; t < tiers; ++t) {
                const float z0 = height * (0.18f + 0.19f * static_cast<float>(t));
                const float tierH = height * (0.42f - 0.05f * static_cast<float>(t));
                const float radius = height * (0.33f - 0.065f * static_cast<float>(t));
                const std::vector<std::pair<float, float>> keys = { { 0.0f, z0 + tierH * 0.12f }, { radius, z0 }, { 0.0f, z0 + tierH } };
                MeshData tier = BuildRevolution(ResampleProfile(keys, 6), segments, [&](float r, float z, float theta, int) {
                    const float jag = 0.18f * std::abs(std::sin(theta * 7.0f + static_cast<float>(t) * 1.7f)) +
                                      0.10f * Fbm({ std::cos(theta) * 5.0f, std::sin(theta) * 5.0f, z / 80.0f }, 3, seed + 31u * static_cast<std::uint32_t>(t));
                    return r * (0.85f + jag);
                });
                const auto base = static_cast<std::uint32_t>(foliage.vertices.size());
                foliage.vertices.insert(foliage.vertices.end(), tier.vertices.begin(), tier.vertices.end());
                for (std::uint32_t idx : tier.indices) {
                    foliage.indices.push_back(base + idx);
                }
            }
            ColorizeAll(foliage, { 0.14f, 0.31f, 0.15f }, seed + 2u, 0.25f);

            std::vector<MeshData> meshes;
            meshes.push_back(std::move(trunk));
            meshes.push_back(std::move(foliage));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "pine_bark"),
                                   MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor | kMaterialFlagDoubleSided | kMaterialFlagFoliage, "pine_needles") },
                meshes, 0x9113ull + seed);
        }

        SnanAsset MakeWallAsset(std::uint32_t seed)
        {
            constexpr float hx = 10000.0f, hy = 200.0f, hz = 3000.0f;
            const int nx = 96, ny = 4, nz = 32;
            MeshData m = BuildBoxLattice(nx, ny, nz, [&](int i, int j, int k) {
                const V3 p{ (static_cast<float>(i) / nx * 2.0f - 1.0f) * hx, (static_cast<float>(j) / ny * 2.0f - 1.0f) * hy,
                            (static_cast<float>(k) / nz * 2.0f - 1.0f) * hz + hz };
                const V3 rel{ p.x / hx, p.y / hy, (p.z - hz) / hz };
                const V3 dir = Normalize(rel);
                const float d = 35.0f * Fbm(p * (1.0f / 700.0f), 4, seed);
                MeshVertex v;
                v.pos = p + dir * d;
                v.u = static_cast<float>(i) / nx;
                v.v = static_cast<float>(k) / nz;
                v.color = PackColor(V3{ 0.55f, 0.50f, 0.44f } * (0.9f + 0.1f * Fbm(p * (1.0f / 300.0f), 2, seed + 4u)));
                return v;
            });
            std::vector<MeshData> meshes;
            meshes.push_back(std::move(m));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "wall_stone") }, meshes, 0x3A11ull + seed);
        }
    }

    // =========================================================================================
    // Public: procedural assets
    // =========================================================================================
    const char* ProceduralShapeName(ProceduralShape shape) noexcept
    {
        switch (shape) {
        case ProceduralShape::Rock: return "Rock";
        case ProceduralShape::Boulder: return "Boulder";
        case ProceduralShape::Mountain: return "Mountain";
        case ProceduralShape::Tower: return "Tower";
        case ProceduralShape::PineTree: return "PineTree";
        case ProceduralShape::TerrainTile: return "TerrainTile";
        case ProceduralShape::Wall: return "Wall";
        case ProceduralShape::HeroRock: return "HeroRock";
        }
        return "Unknown";
    }

    SnanAsset GenerateProceduralAsset(ProceduralShape shape, std::uint32_t seed, std::uint32_t detail)
    {
        auto det = [&](int def) { return detail ? static_cast<int>(detail) : def; };
        std::vector<MeshData> meshes;
        switch (shape) {
        case ProceduralShape::Rock: {
            const V3 stretch{ 1.0f + 0.4f * Hash3(static_cast<int>(seed), 0, 0, 9u), 0.8f + 0.3f * Hash3(static_cast<int>(seed), 1, 0, 9u), 0.55f + 0.25f * Hash3(static_cast<int>(seed), 2, 0, 9u) };
            meshes.push_back(MakeRockMesh(det(20), seed, 150.0f, stretch, 0.32f, 1.6f, false, { 0.50f, 0.48f, 0.45f }, false));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "rock") }, meshes, 0x60C4ull + seed);
        }
        case ProceduralShape::Boulder:
            meshes.push_back(MakeRockMesh(det(16), seed, 260.0f, { 1.2f, 1.0f, 0.75f }, 0.18f, 1.1f, false, { 0.40f, 0.44f, 0.34f }, false));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "boulder_moss") }, meshes, 0xB01Dull + seed);
        case ProceduralShape::Mountain:
            meshes.push_back(MakeRockMesh(det(44), seed, 4000.0f, { 1.0f, 1.0f, 0.62f }, 0.45f, 1.3f, true, { 0.50f, 0.48f, 0.46f }, true));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor | kMaterialFlagSnow, "mountain") }, meshes, 0x3077ull + seed);
        case ProceduralShape::Tower:
            return MakeTowerAsset(seed, det(48), 64);
        case ProceduralShape::PineTree:
            return MakePineAsset(seed, det(40));
        case ProceduralShape::TerrainTile:
            meshes.push_back(MakeTerrainTile(det(96), seed));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "tundra") }, meshes, 0x7E44ull + seed);
        case ProceduralShape::Wall:
            return MakeWallAsset(seed);
        case ProceduralShape::HeroRock:
            meshes.push_back(MakeRockMesh(det(96), seed, 200.0f, { 1.0f, 0.9f, 0.8f }, 0.30f, 1.8f, true, { 0.56f, 0.52f, 0.47f }, false));
            return FinalizeAsset({ MakeMaterial(1.0f, 1.0f, 1.0f, kMaterialFlagVertexColor, "hero_granite") }, meshes, 0x4E50ull + seed);
        }
        return {};
    }

    const SnanAsset& GetCachedProceduralAsset(ProceduralShape shape, std::uint32_t seed, std::uint32_t detail)
    {
        static std::mutex mutex;
        static std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, std::unique_ptr<SnanAsset>> cache;
        const auto key = std::make_tuple(static_cast<std::uint32_t>(shape), seed, detail);
        {
            std::lock_guard lock(mutex);
            auto it = cache.find(key);
            if (it != cache.end()) {
                return *it->second;
            }
        }
        auto asset = std::make_unique<SnanAsset>(GenerateProceduralAsset(shape, seed, detail));
        std::lock_guard lock(mutex);
        auto [it, inserted] = cache.emplace(key, std::move(asset));
        (void)inserted;
        return *it->second;
    }

    bool LoadSnanAssets(const std::vector<std::filesystem::path>& pathsOrFolders, std::vector<SnanAsset>& outAssets,
        std::vector<std::string>& outNames, std::string* outReport)
    {
        std::vector<std::filesystem::path> files;
        for (const auto& p : pathsOrFolders) {
            std::error_code ec;
            if (std::filesystem::is_directory(p, ec)) {
                for (const auto& e : std::filesystem::directory_iterator(p, ec)) {
                    if (e.is_regular_file() && e.path().extension() == ".snan") {
                        files.push_back(e.path());
                    }
                }
            } else if (std::filesystem::is_regular_file(p, ec)) {
                files.push_back(p);
            }
        }
        std::sort(files.begin(), files.end());
        std::string report;
        bool any = false;
        for (const auto& f : files) {
            SnanAsset a;
            std::string err;
            if (LoadSnanFile(f, a, &err)) {
                outAssets.push_back(std::move(a));
                outNames.push_back(autocook::Utf8(f.filename()));
                any = true;
            } else {
                report += autocook::Utf8(f) + ": " + err + "\n";
            }
        }
        if (outReport) {
            *outReport = report;
        }
        return any;
    }

    // =========================================================================================
    // Scenes
    // =========================================================================================
    XMFLOAT4X4 MakeInstanceTransform(float x, float y, float z, float yawRadians, float uniformScale)
    {
        const XMMATRIX m = XMMatrixScaling(uniformScale, uniformScale, uniformScale) * XMMatrixRotationZ(yawRadians) * XMMatrixTranslation(x, y, z);
        XMFLOAT4X4 out;
        XMStoreFloat4x4(&out, m);
        return out;
    }

    namespace
    {
        constexpr float kTamrielTile = 8192.0f;
        constexpr int kTamrielTiles = 25;
        constexpr float kTamrielHalf = kTamrielTile * kTamrielTiles * 0.5f;   // 102,400

        void TileOf(float x, float y, int& tx, int& ty)
        {
            tx = std::clamp(static_cast<int>(std::floor((x + kTamrielHalf) / kTamrielTile)), 0, kTamrielTiles - 1);
            ty = std::clamp(static_cast<int>(std::floor((y + kTamrielHalf) / kTamrielTile)), 0, kTamrielTiles - 1);
        }

        std::uint32_t TileVariant(int tx, int ty) { return HashU32(static_cast<std::uint32_t>(tx * 73 + ty * 151)) % 3u; }
        std::uint32_t TileRotation(int tx, int ty) { return HashU32(static_cast<std::uint32_t>(tx * 31 + ty * 17 + 5)) % 4u; }

        std::uint32_t CellOf(const Scene& s, float x, float y)
        {
            if (s.cellsPerRow == 0) {
                return 0xFFFFFFFFu;
            }
            const float half = s.worldExtent * 0.5f;
            const auto cx = static_cast<std::uint32_t>(std::clamp(static_cast<int>((x + half) / s.cellSize), 0, static_cast<int>(s.cellsPerRow) - 1));
            const auto cy = static_cast<std::uint32_t>(std::clamp(static_cast<int>((y + half) / s.cellSize), 0, static_cast<int>(s.cellsPerRow) - 1));
            return cy * s.cellsPerRow + cx;
        }

        std::uint32_t AddAssetTo(Scene& s, const SnanAsset& a, const std::string& name)
        {
            s.assets.push_back(a);
            s.assetNames.push_back(name);
            return static_cast<std::uint32_t>(s.assets.size() - 1);
        }
    }

    float TamrielTerrainHeight(float x, float y)
    {
        int tx = 0, ty = 0;
        TileOf(x, y, tx, ty);
        const float cx = -kTamrielHalf + (static_cast<float>(tx) + 0.5f) * kTamrielTile;
        const float cy = -kTamrielHalf + (static_cast<float>(ty) + 0.5f) * kTamrielTile;
        const float angle = static_cast<float>(TileRotation(tx, ty)) * (kPi * 0.5f);
        // world = R(angle) * local + c  ->  local = R(-angle) * (world - c)
        const float dx = x - cx, dy = y - cy;
        const float ca = std::cos(-angle), sa = std::sin(-angle);
        const float lx = ca * dx - sa * dy;
        const float ly = sa * dx + ca * dy;
        return TileHeightLocal(TileVariant(tx, ty), lx, ly);
    }

    Scene BuildTamrielScaleBenchmarkScene(std::uint32_t targetInstances, const std::vector<std::filesystem::path>& optionalSnanPaths)
    {
        Scene s;
        s.name = "Tamriel-scale benchmark";
        s.worldExtent = kTamrielTile * kTamrielTiles;
        s.cellSize = 4096.0f;
        s.cellsPerRow = static_cast<std::uint32_t>(s.worldExtent / s.cellSize);
        s.zFar = 400000.0f;

        std::uint32_t terrain[3];
        for (std::uint32_t v = 0; v < 3; ++v) {
            terrain[v] = AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::TerrainTile, v), "TerrainTile" + std::to_string(v));
        }
        std::uint32_t mountains[2];
        for (std::uint32_t v = 0; v < 2; ++v) {
            mountains[v] = AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::Mountain, 40u + v), "Mountain" + std::to_string(v));
        }
        const std::uint32_t tower = AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::Tower, 7u), "Tower");
        std::vector<std::uint32_t> pines, rocks, boulders;
        for (std::uint32_t v = 0; v < 2; ++v) {
            pines.push_back(AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::PineTree, 20u + v), "Pine" + std::to_string(v)));
        }
        for (std::uint32_t v = 0; v < 3; ++v) {
            rocks.push_back(AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::Rock, 30u + v), "Rock" + std::to_string(v)));
        }
        boulders.push_back(AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::Boulder, 50u), "Boulder"));

        std::vector<std::uint32_t> external;
        if (!optionalSnanPaths.empty()) {
            std::vector<SnanAsset> loaded;
            std::vector<std::string> names;
            LoadSnanAssets(optionalSnanPaths, loaded, names);
            for (std::size_t i = 0; i < loaded.size(); ++i) {
                external.push_back(AddAssetTo(s, loaded[i], names[i]));
            }
        }

        auto add = [&](std::uint32_t asset, float x, float y, float z, float yaw, float scale) {
            SceneInstance inst;
            inst.assetIndex = asset;
            inst.world = MakeInstanceTransform(x, y, z, yaw, scale);
            inst.cellIndex = CellOf(s, x, y);
            s.instances.push_back(inst);
        };

        // Terrain: 25 x 25 tiles with flat (z = 0) seams -> continuous ground.
        for (int ty = 0; ty < kTamrielTiles; ++ty) {
            for (int tx = 0; tx < kTamrielTiles; ++tx) {
                const float cx = -kTamrielHalf + (static_cast<float>(tx) + 0.5f) * kTamrielTile;
                const float cy = -kTamrielHalf + (static_cast<float>(ty) + 0.5f) * kTamrielTile;
                add(terrain[TileVariant(tx, ty)], cx, cy, 0.0f, static_cast<float>(TileRotation(tx, ty)) * (kPi * 0.5f), 1.0f);
            }
        }

        std::mt19937 rng(0x5EEDu);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        auto rand01 = [&]() { return uni(rng); };
        auto mountainMask = [](float x, float y) { return Fbm({ x / 40000.0f, y / 40000.0f, 0.5f }, 3, 4242u) * 0.5f + 0.5f; };

        const std::uint32_t target = std::max<std::uint32_t>(targetInstances, static_cast<std::uint32_t>(s.instances.size()) + 16u);
        const std::uint32_t remaining = target - static_cast<std::uint32_t>(s.instances.size());
        const std::uint32_t mountainCount = std::min<std::uint32_t>(remaining / 250u + 1u, 400u);
        const std::uint32_t towerCount = std::min<std::uint32_t>(remaining / 330u + 1u, 300u);

        for (std::uint32_t placed = 0, attempts = 0; placed < mountainCount && attempts < mountainCount * 50u; ++attempts) {
            const float x = (rand01() * 2.0f - 1.0f) * (kTamrielHalf - 6000.0f);
            const float y = (rand01() * 2.0f - 1.0f) * (kTamrielHalf - 6000.0f);
            if (mountainMask(x, y) < 0.55f) {
                continue;
            }
            const float scale = 1.0f + 1.6f * rand01();
            add(mountains[placed % 2u], x, y, -900.0f * scale, rand01() * 2.0f * kPi, scale);
            ++placed;
        }
        for (std::uint32_t i = 0; i < towerCount; ++i) {
            const float x = (rand01() * 2.0f - 1.0f) * (kTamrielHalf - 500.0f);
            const float y = (rand01() * 2.0f - 1.0f) * (kTamrielHalf - 500.0f);
            add(tower, x, y, TamrielTerrainHeight(x, y) - 30.0f, rand01() * 2.0f * kPi, 0.8f + 0.5f * rand01());
        }

        while (s.instances.size() < target) {
            const float x = (rand01() * 2.0f - 1.0f) * (kTamrielHalf - 100.0f);
            const float y = (rand01() * 2.0f - 1.0f) * (kTamrielHalf - 100.0f);
            const float z = TamrielTerrainHeight(x, y);
            const float pick = rand01();
            const float yaw = rand01() * 2.0f * kPi;
            if (!external.empty() && pick < 0.15f) {
                add(external[static_cast<std::size_t>(rand01() * static_cast<float>(external.size())) % external.size()], x, y, z, yaw, 1.0f);
            } else if (pick < 0.62f) {
                add(pines[static_cast<std::size_t>(rand01() * 2.0f) % pines.size()], x, y, z - 10.0f, yaw, 0.7f + 0.7f * rand01());
            } else if (pick < 0.88f) {
                add(rocks[static_cast<std::size_t>(rand01() * 3.0f) % rocks.size()], x, y, z - 40.0f, yaw, 0.5f + 2.0f * rand01());
            } else {
                add(boulders[0], x, y, z - 80.0f, yaw, 0.8f + 1.4f * rand01());
            }
        }

        const float camX = -30000.0f, camY = -42000.0f;
        s.cameraPosition = { camX, camY, TamrielTerrainHeight(camX, camY) + 1800.0f };
        s.cameraTarget = { camX + 60000.0f, camY + 80000.0f, 0.0f };
        return s;
    }

    Scene BuildMicroTriangleScene()
    {
        // One sheet of abutting tiles. At 1080p the fine cut has roughly
        // 0.57 px^2 per triangle, with no occlusion or material overdraw.
        Scene scene;
        scene.name = "Micro triangles (256 x 144 tiles)";
        scene.cameraPosition = {0.f, -935.f, 0.f};
        scene.cameraTarget = {0.f, 0.f, 0.f};
        auto& asset = scene.assets.emplace_back();
        asset.materials.emplace_back();
        for (unsigned level = 0; level < 2; ++level) {
            const unsigned side = level ? 4 : 7;
            auto& group = asset.groups.emplace_back();
            group.clusterOffset = level;
            group.clusterCount = 1;
            group.depth = level;
            group.radius = 5.5f;
            group.error = level ? FLT_MAX : 1.65f;
            auto& c = asset.clusters.emplace_back();
            c.parentGroup = level;
            c.refinedGroup = level ? 0 : -1;
            c.radius = group.radius;
            c.aabbMin[0] = c.aabbMin[2] = -3.75f;
            c.aabbMax[0] = c.aabbMax[2] = 3.75f;
            c.vertexOffset = static_cast<unsigned>(asset.vertices.size());
            c.triangleOffset = static_cast<unsigned>(asset.packedTriangles.size());
            c.packedMeta = PackClusterMeta(0, static_cast<std::uint8_t>(level), 0);
            c.packedCounts = PackClusterCounts(static_cast<std::uint16_t>((side+1)*(side+1)),
                                              static_cast<std::uint16_t>(2*side*side));
            c.packedCone = PackConeSnorm8(0, 0, 0, 127);
            for (unsigned y = 0; y <= side; ++y) {
                for (unsigned x = 0; x <= side; ++x) {
                    const float u = float(x) / float(side), v = float(y) / float(side);
                    auto& vertex = asset.vertices.emplace_back();
                    vertex.pos[0] = 7.5f * (u - 0.5f);
                    vertex.pos[2] = 7.5f * (v - 0.5f);
                    vertex.uvHalf = PackHalf2(u, v);
                    vertex.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
                    vertex.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
                    vertex.colorRgba8 = 0xff806040u + unsigned(150.f*u) + (unsigned(120.f*v) << 8);
                    if (x == side || y == side) continue;
                    const auto a = static_cast<std::uint8_t>(y * (side+1) + x);
                    const auto b = static_cast<std::uint8_t>(a + side + 1);
                    asset.packedTriangles.push_back(PackTriangle(a, std::uint8_t(a+1), b));
                    asset.packedTriangles.push_back(PackTriangle(std::uint8_t(a+1), std::uint8_t(b+1), b));
                }
            }
        }
        for (int y = 0; y < 144; ++y)
            for (int x = 0; x < 256; ++x)
                scene.instances.emplace_back().world = MakeInstanceTransform(
                    7.5f * (float(x)-127.5f), 0.f, 7.5f * (float(y)-71.5f), 0.f, 1.f);
        return scene;
    }

    Scene BuildOcclusionWallScene()
    {
        Scene s;
        s.name = "Occlusion wall";
        s.zFar = 300000.0f;
        s.occludedFieldCell = 0;
        s.occluderCell = 1;
        s.rearFieldCell = 2;

        const std::uint32_t wall = AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::Wall, 3u), "Wall");
        const std::uint32_t towerA = AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::Tower, 11u), "Tower");
        std::vector<std::uint32_t> rocks;
        for (std::uint32_t v = 0; v < 3; ++v) {
            rocks.push_back(AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::Rock, 60u + v), "Rock" + std::to_string(v)));
        }
        const std::uint32_t hero = AddAssetTo(s, GetCachedProceduralAsset(ProceduralShape::HeroRock, 5u, 64u), "HeroRock64");

        auto add = [&](std::uint32_t asset, float x, float y, float z, float yaw, float scale, std::uint32_t cell) {
            SceneInstance inst;
            inst.assetIndex = asset;
            inst.world = MakeInstanceTransform(x, y, z, yaw, scale);
            inst.cellIndex = cell;
            s.instances.push_back(inst);
        };

        // Occluder: 20,000 x 400 x 6,000 wall, 2,500 units in front of the camera.
        add(wall, 0.0f, 2500.0f, 0.0f, 0.0f, 1.0f, s.occluderCell);

        // Dense detailed field hidden behind the wall.
        std::mt19937 rng(77u);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        for (int j = 0; j < 40; ++j) {
            for (int i = 0; i < 40; ++i) {
                const float x = (static_cast<float>(i) - 19.5f) * 600.0f + (uni(rng) - 0.5f) * 200.0f;
                const float y = 4500.0f + static_cast<float>(j) * 600.0f + (uni(rng) - 0.5f) * 200.0f;
                const std::uint32_t pick = static_cast<std::uint32_t>(i + j) % 7u;
                if (pick == 0u) {
                    add(hero, x, y, 120.0f, uni(rng) * 6.28f, 1.2f, s.occludedFieldCell);
                } else if (pick == 3u) {
                    add(towerA, x, y, 0.0f, uni(rng) * 6.28f, 1.0f, s.occludedFieldCell);
                } else {
                    add(rocks[pick % 3u], x, y, 60.0f, uni(rng) * 6.28f, 1.0f + uni(rng), s.occludedFieldCell);
                }
            }
        }

        // Unoccluded field behind the camera (for the 180-degree turn test).
        for (int j = 0; j < 20; ++j) {
            for (int i = 0; i < 20; ++i) {
                const float x = (static_cast<float>(i) - 9.5f) * 700.0f;
                const float y = -3000.0f - static_cast<float>(j) * 700.0f;
                add((i + j) % 4 == 0 ? hero : rocks[static_cast<std::size_t>(i + j) % 3u], x, y, 100.0f, uni(rng) * 6.28f, 1.0f + uni(rng), s.rearFieldCell);
            }
        }

        s.cameraPosition = { 0.0f, 0.0f, 200.0f };
        s.cameraTarget = { 0.0f, 10000.0f, 200.0f };
        return s;
    }

    Scene BuildSingleHeroFlyInScene()
    {
        Scene s;
        s.name = "Hero fly-in";
        s.zFar = 1000000.0f;
        const SnanAsset& heroAsset = GetCachedProceduralAsset(ProceduralShape::HeroRock, 1u);
        const std::uint32_t hero = AddAssetTo(s, heroAsset, "HeroRock");
        SceneInstance inst;
        inst.assetIndex = hero;
        inst.world = MakeInstanceTransform(0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
        inst.cellIndex = 0;
        s.instances.push_back(inst);
        s.heroRadius = heroAsset.boundingSphere[3];
        s.cameraPosition = { 0.0f, -2000.0f, 150.0f };
        s.cameraTarget = { 0.0f, 0.0f, 0.0f };
        return s;
    }

    Scene BuildAssetGalleryScene(std::vector<SnanAsset> assets, std::vector<std::string> names)
    {
        Scene s;
        s.name = "Asset gallery";
        s.zFar = 1000000.0f;
        float maxRadius = 1.0f;
        for (const auto& a : assets) {
            maxRadius = std::max(maxRadius, a.boundingSphere[3]);
        }
        const auto n = static_cast<std::uint32_t>(assets.size());
        const auto perRow = static_cast<std::uint32_t>(std::ceil(std::sqrt(static_cast<float>(std::max(n, 1u)))));
        const float spacing = maxRadius * 2.5f;
        for (std::uint32_t i = 0; i < n; ++i) {
            const float cx = (static_cast<float>(i % perRow) - 0.5f * static_cast<float>(perRow - 1)) * spacing;
            const float cy = static_cast<float>(i / perRow) * spacing;
            const auto& a = assets[i];
            SceneInstance inst;
            inst.assetIndex = i;
            inst.world = MakeInstanceTransform(cx - a.boundingSphere[0], cy - a.boundingSphere[1], -a.aabbMin[2], 0.0f, 1.0f);
            s.instances.push_back(inst);
        }
        s.assets = std::move(assets);
        s.assetNames = std::move(names);
        s.cameraPosition = { 0.0f, -spacing * 1.5f, maxRadius };
        s.cameraTarget = { 0.0f, spacing * 0.5f * static_cast<float>(perRow), maxRadius * 0.5f };
        return s;
    }

    // =========================================================================================
    // Pure alpha-blend FX filter + disk-backed (metadata + roots only) .snan reader
    // =========================================================================================
    std::uint32_t FilterAlphaBlendFxSubmeshes(SnanAsset& a, bool* outFullyFiltered)
    {
        if (outFullyFiltered) {
            *outFullyFiltered = false;
        }
        auto isFx = [&](const SnanSubmeshRecord& sm) {
            if (sm.materialIndex >= a.materials.size()) {
                return false;
            }
            const std::uint32_t f = a.materials[sm.materialIndex].flags;
            return (f & kMaterialFlagAlphaBlend) != 0u && (f & kMaterialFlagAlphaTest) == 0u;
        };
        std::uint32_t fxCount = 0;
        for (const auto& sm : a.submeshes) {
            fxCount += isFx(sm) ? 1u : 0u;
        }
        if (fxCount == 0) {
            return 0;
        }
        if (fxCount == a.submeshes.size()) {
            if (outFullyFiltered) {
                *outFullyFiltered = true;
            }
            return fxCount;
        }
        constexpr std::uint32_t kDrop = 0xFFFFFFFFu;
        std::vector<std::uint32_t> groupMap(a.groups.size(), kDrop), clusterMap(a.clusters.size(), kDrop), bvhMap(a.bvhNodes.size(), kDrop);
        std::vector<SnanSubmeshRecord> subs;
        std::vector<SnanGpuGroup> groups;
        std::vector<SnanGpuCluster> clusters;
        std::vector<SnanGpuBvhNode> bvh;
        for (const auto& sm : a.submeshes) {
            if (isFx(sm)) {
                continue;
            }
            SnanSubmeshRecord ns = sm;
            ns.groupOffset = static_cast<std::uint32_t>(groups.size());
            ns.clusterOffset = static_cast<std::uint32_t>(clusters.size());
            ns.bvhNodeOffset = static_cast<std::uint32_t>(bvh.size());
            for (std::uint32_t g = sm.groupOffset; g < sm.groupOffset + sm.groupCount && g < a.groups.size(); ++g) {
                groupMap[g] = static_cast<std::uint32_t>(groups.size());
                groups.push_back(a.groups[g]);
            }
            for (std::uint32_t c = sm.clusterOffset; c < sm.clusterOffset + sm.clusterCount && c < a.clusters.size(); ++c) {
                clusterMap[c] = static_cast<std::uint32_t>(clusters.size());
                clusters.push_back(a.clusters[c]);
            }
            for (std::uint32_t n = sm.bvhNodeOffset; n < sm.bvhNodeOffset + sm.bvhNodeCount && n < a.bvhNodes.size(); ++n) {
                bvhMap[n] = static_cast<std::uint32_t>(bvh.size());
                bvh.push_back(a.bvhNodes[n]);
            }
            subs.push_back(ns);
        }
        // Remap every reference; any reference into a dropped (or unowned) range means the DAG is not separable.
        auto contiguous = [](const std::vector<std::uint32_t>& map, std::uint32_t first, std::uint32_t count) -> bool {
            if (count == 0) {
                return true;
            }
            if (static_cast<std::size_t>(first) + count > map.size() || map[first] == kDrop) {
                return false;
            }
            for (std::uint32_t k = 1; k < count; ++k) {
                if (map[first + k] != map[first] + k) {
                    return false;
                }
            }
            return true;
        };
        for (std::size_t i = 0; i < groups.size(); ++i) {
            SnanGpuGroup& g = groups[i];
            if (!contiguous(clusterMap, g.clusterOffset, g.clusterCount)) {
                return 0;
            }
            g.clusterOffset = g.clusterCount ? clusterMap[g.clusterOffset] : 0u;
        }
        for (SnanGpuCluster& c : clusters) {
            if (c.parentGroup >= groupMap.size() || groupMap[c.parentGroup] == kDrop) {
                return 0;
            }
            c.parentGroup = groupMap[c.parentGroup];
            if (c.refinedGroup >= 0) {
                const auto rg = static_cast<std::size_t>(c.refinedGroup);
                if (rg >= groupMap.size() || groupMap[rg] == kDrop) {
                    return 0;
                }
                c.refinedGroup = static_cast<std::int32_t>(groupMap[rg]);
            }
        }
        for (SnanGpuBvhNode& n : bvh) {
            if (n.groupIndex >= 0) {
                const auto gi = static_cast<std::size_t>(n.groupIndex);
                if (gi >= groupMap.size() || groupMap[gi] == kDrop) {
                    return 0;
                }
                n.groupIndex = static_cast<std::int32_t>(groupMap[gi]);
            } else {
                if (!contiguous(bvhMap, n.childOffset, n.childCount)) {
                    return 0;
                }
                n.childOffset = n.childCount ? bvhMap[n.childOffset] : 0u;
            }
        }
        a.submeshes = std::move(subs);
        a.groups = std::move(groups);
        a.clusters = std::move(clusters);
        a.bvhNodes = std::move(bvh);
        return fxCount;
    }

    bool ExtractSubmeshSubset(const SnanAsset& src, std::uint64_t keepMask, bool diskBacked, SnanAsset& out,
                              const SnanDiskSource* srcDisk = nullptr, SnanDiskSource* outDisk = nullptr)
    {
        if (!keepMask) return false;
        constexpr std::uint32_t kDrop = 0xFFFFFFFFu;
        std::vector<std::uint32_t> groupMap(src.groups.size(), kDrop);
        std::vector<std::uint32_t> clusterMap(src.clusters.size(), kDrop);
        std::vector<std::uint32_t> bvhMap(src.bvhNodes.size(), kDrop);
        SnanAsset dst;
        dst.flags = src.flags;
        dst.sourceHash = src.sourceHash;
        dst.materials = src.materials;
        const bool isV2Disk = diskBacked && srcDisk && srcDisk->isSnanV2;
        const bool v2Compressed = isV2Disk && src.vertices.empty();
        SnanDiskSource dstDisk{};
        if (isV2Disk) {
            dstDisk.fileIndex = srcDisk->fileIndex;
            dstDisk.fileVertexCount = srcDisk->fileVertexCount;
            dstDisk.fileTriangleCount = srcDisk->fileTriangleCount;
            dstDisk.isSnanV2 = true;
            dstDisk.snanV2RecomputedCones = srcDisk->snanV2RecomputedCones;
            dstDisk.snanV2PosExp = srcDisk->snanV2PosExp;
            dstDisk.snbcPayloadFileOffset = srcDisk->snbcPayloadFileOffset;
        }

        for (const auto& sm : src.submeshes) {
            if (sm.materialIndex >= 64u || ((keepMask >> sm.materialIndex) & 1ull) == 0ull)
                continue;
            SnanSubmeshRecord ns = sm;
            ns.groupOffset = static_cast<std::uint32_t>(dst.groups.size());
            ns.clusterOffset = static_cast<std::uint32_t>(dst.clusters.size());
            ns.bvhNodeOffset = static_cast<std::uint32_t>(dst.bvhNodes.size());
            for (std::uint32_t g = sm.groupOffset; g < sm.groupOffset + sm.groupCount && g < src.groups.size(); ++g) {
                groupMap[g] = static_cast<std::uint32_t>(dst.groups.size());
                dst.groups.push_back(src.groups[g]);
                if (isV2Disk) {
                    if (g >= srcDisk->snbcGroupSpans.size()) return false;
                    dstDisk.snbcGroupSpans.push_back(srcDisk->snbcGroupSpans[g]);
                }
            }
            for (std::uint32_t c = sm.clusterOffset; c < sm.clusterOffset + sm.clusterCount && c < src.clusters.size(); ++c) {
                clusterMap[c] = static_cast<std::uint32_t>(dst.clusters.size());
                dst.clusters.push_back(src.clusters[c]);
                if (isV2Disk) {
                    if (c >= srcDisk->snbcClusterSpans.size()) return false;
                    dstDisk.snbcClusterSpans.push_back(srcDisk->snbcClusterSpans[c]);
                }
            }
            for (std::uint32_t n = sm.bvhNodeOffset; n < sm.bvhNodeOffset + sm.bvhNodeCount && n < src.bvhNodes.size(); ++n) {
                bvhMap[n] = static_cast<std::uint32_t>(dst.bvhNodes.size());
                dst.bvhNodes.push_back(src.bvhNodes[n]);
            }
            dst.submeshes.push_back(ns);
        }
        if (dst.submeshes.empty() || dst.groups.empty() || dst.clusters.empty())
            return false;

        auto contiguous = [](const std::vector<std::uint32_t>& map, std::uint32_t first, std::uint32_t count) -> bool {
            if (count == 0) return true;
            if (static_cast<std::size_t>(first) + count > map.size() || map[first] == kDrop) return false;
            for (std::uint32_t k = 1; k < count; ++k)
                if (map[first + k] != map[first] + k) return false;
            return true;
        };
        for (std::size_t gi = 0; gi < dst.groups.size(); ++gi) {
            SnanGpuGroup& g = dst.groups[gi];
            if (!contiguous(clusterMap, g.clusterOffset, g.clusterCount)) return false;
            g.clusterOffset = g.clusterCount ? clusterMap[g.clusterOffset] : 0u;
            if (isV2Disk) {
                dstDisk.snbcGroupSpans[gi].clusterOffset = g.clusterOffset;
                dstDisk.snbcGroupSpans[gi].clusterCount = g.clusterCount;
            }
        }
        for (SnanGpuCluster& c : dst.clusters) {
            if (c.parentGroup >= groupMap.size() || groupMap[c.parentGroup] == kDrop) return false;
            c.parentGroup = groupMap[c.parentGroup];
            if (c.refinedGroup >= 0) {
                const auto rg = static_cast<std::size_t>(c.refinedGroup);
                if (rg >= groupMap.size() || groupMap[rg] == kDrop) return false;
                c.refinedGroup = static_cast<std::int32_t>(groupMap[rg]);
            }
        }
        for (SnanGpuBvhNode& n : dst.bvhNodes) {
            if (n.groupIndex >= 0) {
                const auto gi = static_cast<std::size_t>(n.groupIndex);
                if (gi >= groupMap.size() || groupMap[gi] == kDrop) return false;
                n.groupIndex = static_cast<std::int32_t>(groupMap[gi]);
            } else {
                if (!contiguous(bvhMap, n.childOffset, n.childCount)) return false;
                n.childOffset = n.childCount ? bvhMap[n.childOffset] : 0u;
            }
        }

        // Compact in-memory geometry (all clusters in static mode; those of kept groups only in disk-backed mode).
        const auto kept = DistantSun::KeptGroups(dst);
        float mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
        float mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
        for (std::size_t ci = 0; ci < dst.clusters.size(); ++ci) {
            SnanGpuCluster& c = dst.clusters[ci];
            for (int k = 0; k < 3; ++k) {
                mn[k] = std::min(mn[k], c.aabbMin[k]);
                mx[k] = std::max(mx[k], c.aabbMax[k]);
            }
            const bool inMemory = !diskBacked || kept[c.parentGroup];
            if (!inMemory) continue;
            if (v2Compressed) {
                auto& cs = dstDisk.snbcClusterSpans[ci];
                if (static_cast<std::size_t>(cs.wordOffset) + cs.wordCount > srcDisk->snbcPinnedWords.size())
                    return false;
                const auto newWordOff = static_cast<std::uint32_t>(dstDisk.snbcPinnedWords.size());
                dstDisk.snbcPinnedWords.insert(dstDisk.snbcPinnedWords.end(),
                                               srcDisk->snbcPinnedWords.begin() + cs.wordOffset,
                                               srcDisk->snbcPinnedWords.begin() + cs.wordOffset + cs.wordCount);
                cs.wordOffset = newWordOff;
                continue;
            }
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
            if (static_cast<std::size_t>(c.vertexOffset) + vc > src.vertices.size() ||
                static_cast<std::size_t>(c.triangleOffset) + tc > src.packedTriangles.size())
                return false;
            const auto newVo = static_cast<std::uint32_t>(dst.vertices.size());
            const auto newTo = static_cast<std::uint32_t>(dst.packedTriangles.size());
            dst.vertices.insert(dst.vertices.end(), src.vertices.begin() + c.vertexOffset,
                                src.vertices.begin() + c.vertexOffset + vc);
            dst.packedTriangles.insert(dst.packedTriangles.end(), src.packedTriangles.begin() + c.triangleOffset,
                                       src.packedTriangles.begin() + c.triangleOffset + tc);
            c.vertexOffset = newVo;
            c.triangleOffset = newTo;
        }
        std::memcpy(dst.aabbMin, mn, sizeof(mn));
        std::memcpy(dst.aabbMax, mx, sizeof(mx));
        dst.boundingSphere[0] = 0.5f * (mn[0] + mx[0]);
        dst.boundingSphere[1] = 0.5f * (mn[1] + mx[1]);
        dst.boundingSphere[2] = 0.5f * (mn[2] + mx[2]);
        const float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
        dst.boundingSphere[3] = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
        out = std::move(dst);
        if (outDisk) {
            *outDisk = isV2Disk ? std::move(dstDisk) : (srcDisk ? *srcDisk : SnanDiskSource{});
        }
        return true;
    }

    namespace
    {
        // Mirror of the private on-disk material record of SnanFormat.cpp (68 bytes, string table slices).
        struct DiskMaterialMirror
        {
            std::uint32_t flags;
            float alphaThreshold;
            float baseColor[4];
            float specularStrength;
            float glossiness;
            float emissiveMultiple;
            std::uint32_t diffuseOffset, diffuseLength, normalOffset, normalLength, maskOffset, maskLength, envOffset, envLength;
        };
        static_assert(sizeof(DiskMaterialMirror) == 68);

        struct Win32File
        {
            HANDLE h = INVALID_HANDLE_VALUE;
            ~Win32File()
            {
                if (h != INVALID_HANDLE_VALUE) {
                    CloseHandle(h);
                }
            }
            bool ReadAt(std::uint64_t offset, void* dst, std::uint64_t bytes, std::uint64_t& counter) const
            {
                auto* out = static_cast<std::uint8_t*>(dst);
                while (bytes > 0) {
                    OVERLAPPED ov{};
                    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
                    ov.OffsetHigh = static_cast<DWORD>(offset >> 32u);
                    const DWORD chunk = static_cast<DWORD>(std::min<std::uint64_t>(bytes, 64ull << 20u));
                    DWORD got = 0;
                    if (!ReadFile(h, out, chunk, &got, &ov) || got == 0) {
                        return false;
                    }
                    out += got;
                    offset += got;
                    bytes -= got;
                    counter += got;
                }
                return true;
            }
        };

        // Reads the listed element spans (begin, count) of one section with coalesced positional reads and appends them,
        // span by span, to `out`; newOffset[i] = position of span i in `out`.
        template <typename T>
        bool ReadSpans(const Win32File& f, std::uint64_t sectionOffset, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& spans,
            std::vector<T>& out, std::vector<std::uint32_t>& newOffset, std::uint64_t& bytesRead)
        {
            constexpr std::uint32_t kGapElements = static_cast<std::uint32_t>((64u << 10u) / sizeof(T));
            std::vector<std::uint32_t> order(spans.size());
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return spans[a].first < spans[b].first; });
            newOffset.assign(spans.size(), 0u);
            std::vector<T> temp;
            std::size_t i = 0;
            while (i < order.size()) {
                const std::uint32_t begin = spans[order[i]].first;
                std::uint64_t end = static_cast<std::uint64_t>(begin) + spans[order[i]].second;
                std::size_t j = i + 1;
                while (j < order.size() && spans[order[j]].first <= end + kGapElements) {
                    end = std::max<std::uint64_t>(end, static_cast<std::uint64_t>(spans[order[j]].first) + spans[order[j]].second);
                    ++j;
                }
                temp.resize(static_cast<std::size_t>(end - begin));
                if (!f.ReadAt(sectionOffset + static_cast<std::uint64_t>(begin) * sizeof(T), temp.data(), temp.size() * sizeof(T), bytesRead)) {
                    return false;
                }
                for (std::size_t k = i; k < j; ++k) {
                    const auto& sp = spans[order[k]];
                    newOffset[order[k]] = static_cast<std::uint32_t>(out.size());
                    out.insert(out.end(), temp.begin() + (sp.first - begin), temp.begin() + (sp.first - begin + sp.second));
                }
                i = j;
            }
            return true;
        }
    }

    bool LoadSnanMetadataAndRoots(const std::filesystem::path& path, std::uint32_t fileIndex, bool filterAlphaBlendFx,
        SnanAsset& outAsset, SnanDiskSource& outDisk, SnanPartialLoadStats* outStats, std::string* outError,
        bool keepSnanV2Compressed)
    {
        auto fail = [&](const std::string& msg) {
            if (outError) {
                *outError = autocook::Utf8(path) + ": " + msg;
            }
            return false;
        };
        outAsset = SnanAsset{};
        outDisk = SnanDiskSource{};
        SnanPartialLoadStats stats;
        Win32File f;
        f.h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (f.h == INVALID_HANDLE_VALUE) {
            return fail("cannot open");
        }
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(f.h, &size)) {
            return fail("cannot stat");
        }
        stats.fileBytes = static_cast<std::uint64_t>(size.QuadPart);
        // Probe magic + version first so .snan v2 routes to the clean-room v2 partial loader without affecting v1.
        std::uint32_t magicVer[2]{};
        if (!f.ReadAt(0, magicVer, sizeof(magicVer), stats.bytesRead)) {
            return fail("truncated header");
        }
        if (magicVer[0] == kSnanMagic && magicVer[1] == kSnanV2Version) {
            CloseHandle(f.h);
            f.h = INVALID_HANDLE_VALUE;
            SnanV2PartialAsset partial;
            std::string v2Err;
            if (!LoadSnanV2MetadataAndRoots(path, partial, kSnanV2DefaultPinnedKeptError, &v2Err)) {
                return fail(v2Err);
            }
            stats.fileBytes = partial.fileBytes;
            stats.bytesRead = partial.bytesRead;

            auto origSubmeshes = partial.metadata.submeshes;
            auto origMaterials = partial.metadata.materials;
            if (filterAlphaBlendFx) {
                stats.fxSubmeshesFiltered = FilterAlphaBlendFxSubmeshes(partial.metadata, &stats.fullyFiltered);
                if (stats.fullyFiltered) {
                    outAsset = std::move(partial.metadata);
                    if (outStats) *outStats = stats;
                    return true;
                }
                if (stats.fxSubmeshesFiltered > 0u) {
                    auto isFx = [&](const SnanSubmeshRecord& sm) {
                        if (sm.materialIndex >= origMaterials.size()) return false;
                        const std::uint32_t fl = origMaterials[sm.materialIndex].flags;
                        return (fl & kMaterialFlagAlphaBlend) != 0u && (fl & kMaterialFlagAlphaTest) == 0u;
                    };
                    std::vector<SnanV2SnbcGroupSpan> filteredGS;
                    std::vector<SnanV2SnbcClusterSpan> filteredCS;
                    filteredGS.reserve(partial.metadata.groups.size());
                    filteredCS.reserve(partial.metadata.clusters.size());
                    for (const auto& sm : origSubmeshes) {
                        if (isFx(sm)) continue;
                        for (std::uint32_t g = sm.groupOffset; g < sm.groupOffset + sm.groupCount && g < partial.groupSpans.size(); ++g) {
                            filteredGS.push_back(partial.groupSpans[g]);
                        }
                        for (std::uint32_t c = sm.clusterOffset; c < sm.clusterOffset + sm.clusterCount && c < partial.clusterSpans.size(); ++c) {
                            filteredCS.push_back(partial.clusterSpans[c]);
                        }
                    }
                    if (filteredGS.size() != partial.metadata.groups.size() ||
                        filteredCS.size() != partial.metadata.clusters.size()) {
                        return fail("FX submesh remap disagreed with SNBC span tables");
                    }
                    for (std::size_t gi = 0; gi < filteredGS.size(); ++gi) {
                        filteredGS[gi].clusterOffset = partial.metadata.groups[gi].clusterOffset;
                        filteredGS[gi].clusterCount = partial.metadata.groups[gi].clusterCount;
                    }
                    partial.groupSpans = std::move(filteredGS);
                    partial.clusterSpans = std::move(filteredCS);
                }
            }

            SnanAsset& a = partial.metadata;
            const auto kept = DistantSun::KeptGroups(a);
            std::uint64_t allDecodedBytes = 0;
            std::uint64_t pinnedDecodedBytes = 0;
            for (std::uint32_t ci = 0; ci < a.clusters.size(); ++ci) {
                const SnanGpuCluster& c = a.clusters[ci];
                const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
                const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
                const std::uint64_t cb = static_cast<std::uint64_t>(vc) * sizeof(SnanGpuVertex) + tc * 4ull;
                allDecodedBytes += cb;
                if (kept[c.parentGroup]) {
                    pinnedDecodedBytes += cb;
                }
            }

            if (!keepSnanV2Compressed) {
                // CPU-decode pinned roots for default-OFF / non-CompressedVramPool consumers.
                std::vector<SnanGpuVertex> decV;
                std::vector<std::uint32_t> decT;
                for (std::uint32_t ci = 0; ci < a.clusters.size(); ++ci) {
                    SnanGpuCluster& c = a.clusters[ci];
                    if (!kept[c.parentGroup]) continue;
                    const auto& cs = partial.clusterSpans[ci];
                    if (static_cast<std::uint64_t>(cs.wordOffset) + cs.wordCount > partial.pinnedWords.size()) {
                        return fail("pinned SNBC span outside pinnedWords");
                    }
                    const auto rec = std::span<const std::uint32_t>(partial.pinnedWords).subspan(cs.wordOffset, cs.wordCount);
                    if (!DecodeClusterBitstream(rec, decV, decT, nullptr, &v2Err) ||
                        decV.size() != UnpackClusterVertexCount(c.packedCounts) ||
                        decT.size() != UnpackClusterTriangleCount(c.packedCounts)) {
                        return fail("CPU decode of .snan v2 pinned cluster failed: " + v2Err);
                    }
                    c.vertexOffset = static_cast<std::uint32_t>(a.vertices.size());
                    c.triangleOffset = static_cast<std::uint32_t>(a.packedTriangles.size());
                    a.vertices.insert(a.vertices.end(), decV.begin(), decV.end());
                    a.packedTriangles.insert(a.packedTriangles.end(), decT.begin(), decT.end());
                }
                stats.rootGeometryBytes = a.vertices.size() * sizeof(SnanGpuVertex) + a.packedTriangles.size() * 4ull;
            } else {
                stats.rootGeometryBytes = static_cast<std::uint64_t>(partial.pinnedWords.size()) * 4ull;
            }
            stats.diskGeometryBytes = static_cast<std::uint64_t>(partial.totalPayloadWords - partial.pinnedWordCount) * 4ull;

            outDisk.fileIndex = fileIndex;
            outDisk.fileVertexCount = partial.decodedVertexCount;
            outDisk.fileTriangleCount = partial.decodedTriangleCount;
            outDisk.isSnanV2 = true;
            outDisk.snanV2RecomputedCones = (partial.containerFlags & kSnanV2FlagRecomputedSnappedCones) != 0u;
            outDisk.snanV2PosExp = partial.posExp;
            outDisk.snbcPayloadFileOffset = partial.snbcPayloadFileOffset;
            outDisk.snbcGroupSpans = std::move(partial.groupSpans);
            outDisk.snbcClusterSpans = std::move(partial.clusterSpans);
            if (keepSnanV2Compressed) {
                outDisk.snbcPinnedWords = std::move(partial.pinnedWords);
            }
            outAsset = std::move(a);
            if (outStats) *outStats = stats;
            return true;
        }

        stats.bytesRead = 0;
        SnanFileHeader hdr{};
        if (!f.ReadAt(0, &hdr, sizeof(hdr), stats.bytesRead)) {
            return fail("truncated header");
        }
        if (hdr.magic != kSnanMagic || hdr.version != kSnanVersion) {
            return fail("invalid magic / version");
        }
        const std::uint64_t metaBegin = sizeof(SnanFileHeader);
        const std::uint64_t submeshBytes = static_cast<std::uint64_t>(hdr.submeshCount) * sizeof(SnanSubmeshRecord);
        const std::uint64_t materialBytes = static_cast<std::uint64_t>(hdr.materialCount) * sizeof(DiskMaterialMirror);
        const std::uint64_t groupBytes = static_cast<std::uint64_t>(hdr.groupCount) * sizeof(SnanGpuGroup);
        const std::uint64_t clusterBytes = static_cast<std::uint64_t>(hdr.clusterCount) * sizeof(SnanGpuCluster);
        const std::uint64_t bvhBytes = static_cast<std::uint64_t>(hdr.bvhNodeCount) * sizeof(SnanGpuBvhNode);
        const std::uint64_t vertexSection = metaBegin + submeshBytes + materialBytes + groupBytes + clusterBytes + bvhBytes;
        const std::uint64_t triangleSection = vertexSection + static_cast<std::uint64_t>(hdr.vertexCount) * sizeof(SnanGpuVertex);
        const std::uint64_t stringSection = triangleSection + static_cast<std::uint64_t>(hdr.triangleCount) * 4u;
        if (stringSection + hdr.stringTableBytes > static_cast<std::uint64_t>(size.QuadPart)) {
            return fail("truncated sections");
        }

        // One read for every metadata section (they are contiguous), one for the string table.
        std::vector<std::uint8_t> meta(static_cast<std::size_t>(vertexSection - metaBegin));
        if (!meta.empty() && !f.ReadAt(metaBegin, meta.data(), meta.size(), stats.bytesRead)) {
            return fail("truncated metadata");
        }
        std::string strings(hdr.stringTableBytes, '\0');
        if (hdr.stringTableBytes && !f.ReadAt(stringSection, strings.data(), strings.size(), stats.bytesRead)) {
            return fail("truncated string table");
        }
        std::size_t cursor = 0;
        auto take = [&](auto& vec, std::uint32_t count) {
            using T = typename std::decay_t<decltype(vec)>::value_type;
            vec.resize(count);
            if (count) {
                std::memcpy(vec.data(), meta.data() + cursor, static_cast<std::size_t>(count) * sizeof(T));
            }
            cursor += static_cast<std::size_t>(count) * sizeof(T);
        };
        SnanAsset& a = outAsset;
        a.flags = hdr.flags;
        a.sourceHash = hdr.sourceHash;
        std::memcpy(a.aabbMin, hdr.aabbMin, sizeof(a.aabbMin));
        std::memcpy(a.aabbMax, hdr.aabbMax, sizeof(a.aabbMax));
        std::memcpy(a.boundingSphere, hdr.boundingSphere, sizeof(a.boundingSphere));
        std::vector<DiskMaterialMirror> diskMaterials;
        take(a.submeshes, hdr.submeshCount);
        take(diskMaterials, hdr.materialCount);
        take(a.groups, hdr.groupCount);
        take(a.clusters, hdr.clusterCount);
        take(a.bvhNodes, hdr.bvhNodeCount);
        auto str = [&](std::uint32_t off, std::uint32_t len, std::string& dst) {
            if (static_cast<std::size_t>(off) + len > strings.size()) {
                return false;
            }
            dst.assign(strings.data() + off, len);
            return true;
        };
        a.materials.reserve(diskMaterials.size());
        for (const auto& dm : diskMaterials) {
            SnanMaterialRecord m;
            m.flags = dm.flags;
            m.alphaThreshold = dm.alphaThreshold;
            std::memcpy(m.baseColor, dm.baseColor, sizeof(m.baseColor));
            m.specularStrength = dm.specularStrength;
            m.glossiness = dm.glossiness;
            m.emissiveMultiple = dm.emissiveMultiple;
            if (!str(dm.diffuseOffset, dm.diffuseLength, m.diffusePath) || !str(dm.normalOffset, dm.normalLength, m.normalPath) ||
                !str(dm.maskOffset, dm.maskLength, m.maskOrGlowPath) || !str(dm.envOffset, dm.envLength, m.envMapPath)) {
                return fail("invalid string table slice");
            }
            a.materials.push_back(std::move(m));
        }

        // Structural validation (ValidateSnanAsset rules, vertex / triangle bounds against the header counts).
        if (a.submeshes.empty() && !a.clusters.empty()) {
            return fail("clusters without submeshes");
        }
        for (const auto& sm : a.submeshes) {
            if ((sm.materialIndex >= a.materials.size() && !a.materials.empty()) ||
                static_cast<std::size_t>(sm.groupOffset) + sm.groupCount > a.groups.size() ||
                static_cast<std::size_t>(sm.clusterOffset) + sm.clusterCount > a.clusters.size() ||
                static_cast<std::size_t>(sm.bvhNodeOffset) + sm.bvhNodeCount > a.bvhNodes.size()) {
                return fail("submesh range out of bounds");
            }
        }
        for (const auto& g : a.groups) {
            if (!std::isfinite(g.center[0]) || !std::isfinite(g.center[1]) || !std::isfinite(g.center[2]) || !std::isfinite(g.radius) ||
                g.radius < 0.0f || std::isnan(g.error) || g.error < 0.0f ||
                static_cast<std::size_t>(g.clusterOffset) + g.clusterCount > a.clusters.size()) {
                return fail("invalid group");
            }
        }
        for (const auto& c : a.clusters) {
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
            if (vc == 0u || vc > kMaxClusterVertices || tc == 0u || tc > kMaxClusterTriangles ||
                static_cast<std::uint64_t>(c.vertexOffset) + vc > hdr.vertexCount || static_cast<std::uint64_t>(c.triangleOffset) + tc > hdr.triangleCount ||
                c.parentGroup >= a.groups.size() || (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) >= a.groups.size())) {
                return fail("invalid cluster");
            }
            if (c.refinedGroup >= 0 && a.groups[c.parentGroup].error < a.groups[static_cast<std::size_t>(c.refinedGroup)].error) {
                return fail("non-monotonic DAG error");
            }
        }
        for (const auto& n : a.bvhNodes) {
            if (n.groupIndex >= 0 ? static_cast<std::size_t>(n.groupIndex) >= a.groups.size()
                                  : static_cast<std::size_t>(n.childOffset) + n.childCount > a.bvhNodes.size()) {
                return fail("invalid BVH node");
            }
        }

        if (filterAlphaBlendFx) {
            stats.fxSubmeshesFiltered = FilterAlphaBlendFxSubmeshes(a, &stats.fullyFiltered);
            if (stats.fullyFiltered) {
                if (outStats) {
                    *outStats = stats;
                }
                return true;
            }
        }

        // The renderer's pinned set: load exactly the geometry of its clusters.
        const auto kept = DistantSun::KeptGroups(a);
        std::vector<std::uint32_t> rootClusters;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> vSpans, tSpans;
        std::uint64_t allBytes = 0;
        for (std::uint32_t ci = 0; ci < a.clusters.size(); ++ci) {
            const SnanGpuCluster& c = a.clusters[ci];
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
            allBytes += static_cast<std::uint64_t>(vc) * sizeof(SnanGpuVertex) + tc * 4ull;
            if (kept[c.parentGroup]) {
                rootClusters.push_back(ci);
                vSpans.emplace_back(c.vertexOffset, vc);
                tSpans.emplace_back(c.triangleOffset, tc);
            }
        }
        std::vector<std::uint32_t> vNew, tNew;
        if (!ReadSpans(f, vertexSection, vSpans, a.vertices, vNew, stats.bytesRead) ||
            !ReadSpans(f, triangleSection, tSpans, a.packedTriangles, tNew, stats.bytesRead)) {
            return fail("truncated root geometry");
        }
        for (std::size_t k = 0; k < rootClusters.size(); ++k) {
            SnanGpuCluster& c = a.clusters[rootClusters[k]];
            c.vertexOffset = vNew[k];
            c.triangleOffset = tNew[k];
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
            for (std::uint32_t t = 0; t < tc; ++t) {
                const std::uint32_t tri = a.packedTriangles[c.triangleOffset + t];
                if ((tri & 0xFFu) >= vc || ((tri >> 8u) & 0xFFu) >= vc || ((tri >> 16u) & 0xFFu) >= vc) {
                    return fail("root cluster triangle index out of range");
                }
            }
        }
        stats.rootGeometryBytes = a.vertices.size() * sizeof(SnanGpuVertex) + a.packedTriangles.size() * 4ull;
        stats.diskGeometryBytes = allBytes - std::min(allBytes, stats.rootGeometryBytes);
        outDisk.fileIndex = fileIndex;
        outDisk.vertexSectionOffset = vertexSection;
        outDisk.triangleSectionOffset = triangleSection;
        outDisk.fileVertexCount = hdr.vertexCount;
        outDisk.fileTriangleCount = hdr.triangleCount;
        if (outStats) {
            *outStats = stats;
        }
        return true;
    }

    namespace {
        bool PathContainsCI(std::string_view path, std::string_view needle) noexcept {
            if (needle.empty() || needle.size() > path.size()) return false;
            for (std::size_t i = 0; i + needle.size() <= path.size(); ++i) {
                bool match = true;
                for (std::size_t j = 0; j < needle.size(); ++j) {
                    char c = path[i + j];
                    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
                    if (c == '/') c = '\\';
                    if (c != needle[j]) {
                        match = false;
                        break;
                    }
                }
                if (match) return true;
            }
            return false;
        }

        // Selectively promotes near-field rock/cliff/mountain/glacier opaque slices into full-size Bank 0
        // on <=8 GB cards when ActiveCellWhitelist=true and HalfSizeTextures=SmallCards (~35-60 slices on
        // Tamriel -> ~17-22 MiB diffuse+normal total, avoiding arbitrary mid-city architecture cutoffs or
        // large VRAM spikes). Caps total promoted keepFull slots at 1536 (<= 2048) and always leaves at
        // least one non-zero slice eligible for Bank 1 so selective splitting stays active.
        void PromoteWhitelistSlicesToFull(const pipeline::SnanTextureAtlas& source, std::vector<std::uint8_t>& keepFull,
                                          WhitelistAtlasKeepStats* outStats) noexcept {
            constexpr std::uint32_t kMaxBank0Slots = 1536u;
            constexpr std::uint32_t kMaxExtraRockCliff = 256u;
            static_assert(kMaxBank0Slots <= pipeline::kAtlasBankSize);

            WhitelistAtlasKeepStats stats{};
            const auto& paths = source.paths;
            const auto count = static_cast<std::uint32_t>(paths.size());
            if (count <= 2u || keepFull.size() != paths.size()) {
                if (outStats) *outStats = stats;
                return;
            }
            std::uint32_t usedSlots = 1u; // Slice 0 fallback always stays in Bank 0.
            for (std::uint32_t i = 1u; i < count; ++i) {
                if (keepFull[i]) {
                    ++usedSlots;
                    ++stats.existingFull;
                }
            }
            // Leave at least one non-zero slice eligible for Bank 1 so AtlasUpload's selective split stays active.
            const auto canAdd = [&]() noexcept {
                return usedSlots < kMaxBank0Slots && (usedSlots + 1u) < count;
            };
            for (std::uint32_t i = 1u; i < count && canAdd() && stats.rockCliffKept < kMaxExtraRockCliff; ++i) {
                if (keepFull[i]) continue;
                if (IsNearFieldCliffOrRockTexturePath(paths[i])) {
                    keepFull[i] = 1u;
                    ++usedSlots;
                    ++stats.rockCliffKept;
                }
            }
            if (stats.rockCliffKept > 0u && source.sliceSize > 0u) {
                const std::uint64_t fullSliceBytes = source.pixels.size() / count;
                const std::uint64_t blocksPerSide = (static_cast<std::uint64_t>(source.sliceSize) + 3ull) / 4ull;
                const std::uint64_t mip0Bc3 = blocksPerSide * blocksPerSide * 16ull;
                const std::uint64_t halfBc1 = fullSliceBytes > mip0Bc3 ? (fullSliceBytes - mip0Bc3) / 2ull : 0ull;
                const std::uint64_t perSliceDelta = (source.kind == pipeline::AtlasKind::Normal)
                    ? (mip0Bc3 / 2ull)
                    : (fullSliceBytes > halfBc1 ? fullSliceBytes - halfBc1 : fullSliceBytes);
                stats.addedBytes = perSliceDelta * stats.rockCliffKept;
            }
            if (outStats) *outStats = stats;
        }
    } // namespace

    bool IsNearFieldCliffOrRockTexturePath(std::string_view path) noexcept
    {
        if (path.empty()) return false;
        if (PathContainsCI(path, "\\plants\\") || PathContainsCI(path, "\\flora\\") ||
            PathContainsCI(path, "\\clutter\\") || PathContainsCI(path, "\\actors\\") ||
            PathContainsCI(path, "\\armor\\") || PathContainsCI(path, "\\weapons\\") ||
            PathContainsCI(path, "\\effects\\") || PathContainsCI(path, "\\lod\\") ||
            PathContainsCI(path, "_lod")) {
            return false;
        }
        return PathContainsCI(path, "\\mountains\\") || PathContainsCI(path, "\\rocks\\") ||
               PathContainsCI(path, "\\cliffs\\") || PathContainsCI(path, "\\glacier") ||
               PathContainsCI(path, "mountain") || PathContainsCI(path, "cliff") ||
               PathContainsCI(path, "rock") || PathContainsCI(path, "boulder");
    }

    pipeline::AtlasUpload PrepareNormalUpload(pipeline::SnanTextureAtlas&& source, Scene& scene, bool halfOpaque,
        bool keepWhitelistFull, WhitelistAtlasKeepStats* outKeepStats)
    {
        if (outKeepStats) *outKeepStats = {};
        if (!halfOpaque || source.paths.empty()) return pipeline::AtlasUpload(std::move(source));
        std::vector<std::uint8_t> keepFull(source.paths.size());
        for (std::size_t ai = 0; ai < scene.assetNormalSlices.size(); ++ai) {
            const auto& slices = scene.assetNormalSlices[ai];
            for (std::size_t mi = 0; mi < slices.size(); ++mi)
                if (slices[mi] && (scene.assets.at(ai).materials.at(mi).flags &
                    (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend | kMaterialFlagFoliage)))
                    keepFull.at(slices[mi]) = 1;
        }
        if (keepWhitelistFull) {
            PromoteWhitelistSlicesToFull(source, keepFull, outKeepStats);
        }
        pipeline::AtlasUpload upload(std::move(source), {}, keepFull);
        if (upload.Remapped())
            for (auto& table : scene.assetNormalSlices)
                for (auto& slice : table) slice = upload.DeviceSlice(slice);
        return upload;
    }

    pipeline::AtlasUpload PrepareDiffuseUpload(pipeline::SnanTextureAtlas&& source, Scene& scene,
        std::span<std::uint32_t> grassSlices, pipeline::GrassLod& lod, bool halfOpaque,
        bool keepWhitelistFull, WhitelistAtlasKeepStats* outKeepStats)
    {
        if (outKeepStats) *outKeepStats = {};
        if (source.kind != pipeline::AtlasKind::Diffuse) throw std::invalid_argument("Expected a diffuse SATL");
        // A diffuse DDS can contain a nontrivial alpha channel even on a solid
        // wall. The opaque NaniteDraw permutation reads only RGB. A single
        // cutout, blended material or grass use anywhere vetoes that shortcut.
        // Unreferenced slices keep alpha for runtime lookups by path.
        constexpr std::uint8_t rgb = 1, rgba = 2;
        std::vector<std::uint8_t> usage(source.paths.size());
        for (std::size_t ai = 0; ai < scene.assetDiffuseSlices.size(); ++ai) {
            const auto& slices = scene.assetDiffuseSlices[ai];
            for (std::size_t mi = 0; mi < slices.size(); ++mi) {
                const bool opaque = ai < scene.assets.size() && mi < scene.assets[ai].materials.size() &&
                    !(scene.assets[ai].materials[mi].flags & (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend |
                        (halfOpaque ? kMaterialFlagFoliage : 0u)));
                if (slices[mi]) usage.at(slices[mi]) |= opaque ? rgb : rgba;
            }
        }
        for (const auto slice : grassSlices)
            if (slice) usage.at(slice) |= rgba;
        for (const auto& entry : lod.entries)
            if (entry.diffuse) usage.at(entry.diffuse) |= rgba;
        std::vector<std::uint8_t> keepFull;
        if (halfOpaque) {
            keepFull.resize(usage.size());
            for (std::size_t i = 1; i < usage.size(); ++i) keepFull[i] = (usage[i] & rgba) != 0;
            if (keepWhitelistFull) {
                PromoteWhitelistSlicesToFull(source, keepFull, outKeepStats);
            }
        }
        for (auto& entry : usage) entry = entry == rgb;
        pipeline::AtlasUpload upload(std::move(source), usage, keepFull);
        if (!upload.Remapped()) return upload;

        // At this point all source lookups and SLOD validation are complete.
        // Map every consumer exactly once, including copied landscape materials
        // and the upper 12 bits of the packed snow. Never edit a SATL.
        for (auto& table : scene.assetDiffuseSlices)
            for (auto& slice : table) slice = upload.DeviceSlice(slice);
        for (auto& instance : scene.instances) {
            if (instance.snow.x == 0.f) continue;
            // The sign tells EncodeSnowMaterial from EncodeSnowProjection.
            const auto packed = static_cast<std::uint32_t>(std::abs(instance.snow.x));
            instance.snow.x = std::copysign(static_cast<float>((upload.DeviceSlice(packed >> 12) << 12) | (packed & 4095u)),
                                            instance.snow.x);
        }
        for (auto& slice : grassSlices) slice = upload.DeviceSlice(slice);
        for (auto& entry : lod.entries) entry.diffuse = upload.DeviceSlice(entry.diffuse);
        return upload;
    }

    std::vector<std::uint32_t> ResolveGrassDiffuseSlices(const SgrsGrassCache& grass, const pipeline::SnanTextureAtlas& atlas)
    {
        std::unordered_map<std::string, std::uint32_t> sliceOf;
        for (std::uint32_t i = 1; i < atlas.paths.size(); ++i) {
            sliceOf.emplace(atlas.paths[i], i);
        }
        std::vector<std::uint32_t> slices;
        slices.reserve(grass.meshes.size());
        for (const auto& m : grass.meshes) {
            std::string p = world::NormalizeVirtualPath(m.diffusePath);
            if (!p.empty() && !p.starts_with("textures\\")) {
                p = "textures\\" + p;
            }
            const auto it = p.empty() ? sliceOf.end() : sliceOf.find(p);
            slices.push_back(it == sliceOf.end() ? 0u : it->second);
        }
        return slices;
    }

    XMFLOAT4X4 MakeSkyrimRefTransform(const float pos[3], const float rot[3], float scale)
    {
        const XMMATRIX m = XMMatrixScaling(scale, scale, scale) *
                           XMMatrixRotationZ(-rot[2]) * XMMatrixRotationY(-rot[1]) * XMMatrixRotationX(-rot[0]) *
                           XMMatrixTranslation(pos[0], pos[1], pos[2]);
        XMFLOAT4X4 out;
        XMStoreFloat4x4(&out, m);
        return out;
    }

    void ResolveNormalAtlas(Scene& scene, const pipeline::SnanTextureAtlas& atlas)
    {
        if (atlas.kind != pipeline::AtlasKind::Normal)
            throw std::invalid_argument("Expected a normal SATL");
        scene.assetNormalSlices.clear();
        scene.normalMaterials = 0;
        for (auto& asset : scene.assets) {
            auto& slices = scene.assetNormalSlices.emplace_back();
            for (auto& m : asset.materials) {
                std::uint32_t slice = 0;
                // Single-sided architecture often shares an alpha-tested atlas across solid
                // tiles and railings. Its authored tangent-space normal is still meaningful.
                // Keep tangent-space leaf maps for the near TREE pass. A shared
                // STAT still uses the card normal (decided per instance in VS).
                const auto path = world::NormalizeVirtualPath(m.normalPath);
                const bool card = (m.flags & kMaterialFlagAlphaTest) && (m.flags & kMaterialFlagDoubleSided);
                const bool foliage = (m.flags & kMaterialFlagFoliage) != 0;
                if (!path.empty() && !path.ends_with("_msn.dds") &&
                    !(m.flags & kMaterialFlagAlphaBlend) && card == foliage) {
                    slice = atlas.FindSlice(path.starts_with("textures\\") ? path : "textures\\" + path);
                }
                slices.push_back(slice);
                m.normalMaskMean = NormalMaskMean(atlas, slice);
                scene.normalMaterials += slice != 0u;
            }
        }
    }

    bool HasCompleteLandscapeNormals(const Scene& scene, const pipeline::SnanTextureAtlas& atlas)
    {
        return scene.requiredLandscapeNormals.empty() ||
               (atlas.kind == pipeline::AtlasKind::Normal &&
                std::ranges::all_of(scene.requiredLandscapeNormals, [&](const auto& path) { return atlas.FindSlice(path); }));
    }

    bool HasCompleteQuestNormals(const Scene& scene, const pipeline::SnanTextureAtlas& atlas)
    {
        if (!scene.parents || scene.parents->questTrees.empty()) return true;
        if (atlas.kind != pipeline::AtlasKind::Normal || atlas.paths.size() < 2) return false;
        // Only verify identity and coverage. Keep the established renderer
        // policy for foliage cards and model-space normal maps.
        std::size_t checked = 0;
        for (const auto& inst : scene.instances) if (inst.questTree) {
            ++checked;
            for (const auto& mat : scene.assets[inst.assetIndex].materials) {
                const auto p = world::NormalizeVirtualPath(mat.normalPath);
                if (p.empty() || !atlas.FindSlice(p.starts_with("textures\\") ? p : "textures\\" + p)) return false;
            }
        }
        return checked == world::questRoles.size();
    }

    XMFLOAT2 EncodeSnowProjection(const world::SnowLodMaterial& material, bool light, std::uint32_t noiseSlice,
                                 float maxAngle)
    {
        // HD LOD meshes use alpha ~0.4 for light and ~0.5 for heavy. Full-detail NIF alpha is
        // unrelated. Fold the 2.5 * (0.5 - alpha) adjustment into the material threshold here.
        if (!material.valid() || noiseSlice >= pipeline::kMaxAtlasSlices ||
            !(maxAngle > 0.f && maxAngle <= 180.f)) return {};
        float bias = material.falloffBias + (light ? 0.25f : 0.f);
        // Approximate the STAT's restricted slope range with one soft threshold. Map the
        // HD bias into [cos(maxAngle), 1] without clipping again or amplifying the noise.
        // Leave unrestricted surfaces and already excluded slopes exactly as authored.
        if (maxAngle < 90.f && bias < 1.f)
            bias += (1.f - bias) * std::cos(XMConvertToRadians(maxAngle));
        // Two pairs of 12-bit fields fit exactly as integer magnitudes in two floats.
        // A valid UV scale is at least one, so the second word is never zero.
        // Keep its sign for the class, which the slope-adjusted bias cannot identify.
        const auto biasQ = static_cast<std::uint32_t>(std::round((bias + 1.f) * 1024.f));
        const auto scaleQ = static_cast<std::uint32_t>(std::round(material.falloffScale * 1024.f));
        const auto uvQ = static_cast<std::uint32_t>(std::round(material.noiseUvScale));
        const float uvAndScale = static_cast<float>((uvQ << 12) | scaleQ);
        return {static_cast<float>((noiseSlice << 12) | biasQ), light ? -uvAndScale : uvAndScale};
    }

    XMFLOAT2 EncodeSnowMaterial(const world::SnowLayerMaterial& material, std::uint32_t noiseSlice, float maxAngle)
    {
        // What the game computes for its snow layer, measured from its own shader constants:
        // slope * mask > c + (1 - c) * (bias + scale * noise), with c = cos(maxAngle).
        if (!material.valid() || noiseSlice >= pipeline::kMaxAtlasSlices ||
            !(maxAngle > 0.f && maxAngle <= 180.f)) return {};
        const float c = std::cos(XMConvertToRadians(maxAngle));
        const auto fixed = [](float v) {
            return static_cast<std::uint32_t>(std::clamp(std::round(v * 256.f), 0.f, 1023.f));
        };
        const auto biasQ = fixed(c + (1.f - c) * material.falloff.falloffBias + 1.f);
        const auto scaleQ = fixed((1.f - c) * material.falloff.falloffScale);
        const auto uvQ = static_cast<std::uint32_t>(std::round(material.falloff.noiseUvScale));
        const auto bumpQ = static_cast<std::uint32_t>(std::clamp(std::round(material.bumpScale * 10.f), 0.f, 15.f));
        return {-static_cast<float>((noiseSlice << 12) | (biasQ << 2) | (bumpQ >> 2)),
                static_cast<float>((uvQ << 12) | (scaleQ << 2) | (bumpQ & 3u))};
    }

    bool BuildRealTamrielScene(const std::filesystem::path& swldPath, const std::filesystem::path& manifestPath,
        const std::filesystem::path& atlasPath, Scene& outScene, pipeline::SnanTextureAtlas* outAtlas, std::string* outError,
        const RealTamrielLoadOptions& options)
    {
        auto fail = [&](const std::string& msg) {
            if (outError) {
                *outError = msg;
            }
            return false;
        };
        world::ScannedWorldspace swld;
        pipeline::WorldCookManifest manifest;
        pipeline::LandscapeBindings landscape;
        std::uint32_t snowColor = 0;
        pipeline::SnanTextureAtlas atlas;
        try {
            swld = world::LoadSwldFile(swldPath);
            if (options.runtimeWorldspace && swld.worldspaceFormId != options.runtimeWorldspace) {
                return fail("SWLD worldspace does not match its cache directory.");
            }
            manifest = pipeline::LoadWorldCookManifest(manifestPath);
            const auto materialFile = swldPath.parent_path() / "world.smtl";
            if (swldPath.filename() == "world.swld" && std::filesystem::exists(materialFile))
                landscape = pipeline::LoadLandscapeTextures(materialFile, swld, manifest, &snowColor);
        } catch (const std::exception& e) {
            return fail(std::string("Failed to load world cache: ") + e.what());
        }
        try {
            if (!atlasPath.empty()) {
                atlas = pipeline::SnanTextureAtlas::Load(atlasPath);
            }
            if (options.runtimeWorldspace && (atlas.kind != pipeline::AtlasKind::Diffuse || atlas.paths.size() < 2)) {
                return fail("Invalid diffuse atlas " + autocook::Utf8(atlasPath.filename()) +
                            ": expected diffuse data with at least one non-fallback texture.");
            }
        } catch (const std::exception& e) {
            return fail("Cannot read diffuse atlas " + autocook::Utf8(atlasPath.filename()) + ": " + e.what());
        }
        if (manifest.meshes.size() != swld.meshes.size()) {
            return fail("Manifest mesh count (" + std::to_string(manifest.meshes.size()) + ") does not match the SWLD (" +
                        std::to_string(swld.meshes.size()) + ").");
        }

        Scene s;
        if (swld.worldspaceFormId == 0x3cu) {
            s.name = "Real Tamriel (" + autocook::Utf8(swldPath.filename()) + ")";
        } else {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "World 0x%08X", swld.worldspaceFormId);
            s.name = std::string(buf) + " (" + autocook::Utf8(swldPath.filename()) + ")";
        }
        const auto parentPath = swldPath.parent_path() / "world.spar";
        try {
            if (swldPath.filename() == "world.swld" && std::filesystem::exists(parentPath)) {
                s.parents = std::make_shared<const world::ParentCatalog>(
                    world::LoadParentCatalog(parentPath, swld.loadOrderHash, swld.worldspaceFormId));
            }
        } catch (const std::exception& e) {
            return fail(std::string("Invalid enable parent data: ") + e.what());
        }
        auto semiPath = swldPath;
        semiPath.replace_extension(".semi");
        try {
            if (std::filesystem::exists(semiPath)) {
                s.emittance = std::make_shared<const world::EmittanceCatalog>(
                    world::LoadEmittanceCatalog(semiPath, swld.loadOrderHash, swld.worldspaceFormId));
            }
        } catch (const std::exception& e) {
            return fail(std::string("Invalid emittance data: ") + e.what());
        }
        auto saniPath = swldPath;
        saniPath.replace_extension(".sani");
        try {
            if (std::filesystem::exists(saniPath)) {
                s.animations = std::make_shared<const world::AnimationCatalog>(
                    world::LoadAnimationCatalog(saniPath, swld.loadOrderHash, swld.worldspaceFormId));
            }
        } catch (const std::exception& e) {
            return fail(std::string("Invalid animation data: ") + e.what());
        }
        auto sfxPath = swldPath;
        sfxPath.replace_extension(".sfx");
        std::shared_ptr<world::FxCatalog> fx;
        try {
            if (std::filesystem::exists(sfxPath)) {
                fx = std::make_shared<world::FxCatalog>(
                    world::LoadFxCatalog(sfxPath, swld.loadOrderHash, swld.worldspaceFormId));
            }
        } catch (const std::exception& e) {
            return fail(std::string("Invalid distant FX data: ") + e.what());
        }
        auto emittanceFor = [&](std::uint32_t formId) -> std::uint8_t {
            return s.emittance ? s.emittance->IndexFor(formId) : 0u;
        };

        // Which meshes are referenced and cooked? Editor-only markers (XMarker, XMarkerHeading, critter / furniture /
        // civil-war markers: never drawn in game), animated translucent FX and emissive window-glow cards are not
        // distant-world geometry.
        const std::size_t meshCount = manifest.meshes.size();
        std::vector<std::uint8_t> excluded(meshCount, 0u);
        // Keep user rules separate from geometry eligibility. Landscape bindings,
        // quest trees and other placements may still need the same asset.
        const auto* rules = options.exclusions.get();
        std::vector<std::uint8_t> excludedNifs(rules ? meshCount : 0);
        for (std::size_t i = 0; i < meshCount; ++i) {
            if (rules) excludedNifs[i] = rules->MatchesNif(swld.meshes[i].path);
            std::string lower = swld.meshes[i].path;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(c == '/' ? '\\' : std::tolower(c)); });
            const std::size_t slash = lower.find_last_of('\\');
            const std::string file = slash == std::string::npos ? lower : lower.substr(slash + 1);
            // windowglow: emissive night-time window cards (e.g. wrlodwindowglow01.nif), additive decals only.
            if (world::IsAmbientFlightMesh(lower) ||
                file.find("marker") != std::string::npos || file.find("windowglow") != std::string::npos ||
                lower.find("\\markers\\") != std::string::npos ||
                lower.find("\\effects\\") != std::string::npos || lower.starts_with("effects\\") ||
                lower == "meshes\\nat\\mist.nif" || (lower.starts_with("meshes\\sky\\") && file.contains("cloud"))) {
                excluded[i] = 1u;
            }
        }
        std::vector<std::uint8_t> used(meshCount, 0u);
        for (const auto& inst : swld.instances) {
            if (inst.meshIndex < meshCount && !excluded[inst.meshIndex]) {
                used[inst.meshIndex] = 1u;
            }
        }
        auto ready = [](pipeline::CookStatus s) { return s == pipeline::CookStatus::Cooked || s == pipeline::CookStatus::CacheHit; };
        if (s.parents && !s.parents->questTrees.empty()) {
            if (meshCount != s.parents->questMeshCount)
                return fail("Quest tree catalog does not match SWLD mesh count.");
            for (const auto& r : s.parents->questTrees) {
                const auto i = r.meshIndex; // Already bounded when loading the catalog.
                const auto& mesh = swld.meshes[i];
                const auto& cooked = manifest.meshes[i];
                if (excluded[i] || mesh.type != world::FormType::Tree ||
                    mesh.path != world::NormalizeVirtualPath(mesh.path) || !mesh.path.starts_with("meshes\\") ||
                    !mesh.path.ends_with(".nif") || world::QuestPathHash(mesh.path, r.sourceHash) != r.pathHash ||
                    !ready(cooked.status) || cooked.sourceHash != r.sourceHash || !cooked.error.empty() || !cooked.recipe ||
                    cooked.snanRelPath != std::format("meshes/{:016x}-rest.snan", r.sourceHash) ||
                    !cooked.submeshCount || !cooked.clusterCount || !cooked.diskBytes || cooked.diskBytes > (64ull << 20))
                    return fail("Quest tree mesh does not match SWLD/SMAN.");
                for (const auto& house : swld.cityHouses)
                    if (house.child.formId == r.formId || house.child.meshIndex == i)
                        return fail("Quest tree aliases a standalone building.");
                // Conditional trees never appear in the primary table. Ensure
                // both the full and disk-backed loaders pull the orphan slots.
                used[i] = 1u;
            }
            const auto& trees = s.parents->questTrees;
            for (const auto& p : swld.instances) {
                if (std::ranges::any_of(trees, [&](const auto& r) {
                        return p.formId == r.formId || p.enableParentFormId == r.marker;
                    }) ||
                    ((p.type == world::FormType::Tree || p.type == world::FormType::Static) &&
                     std::abs(p.pos[0] - trees[2].pos[0]) <= 128.f &&
                     std::abs(p.pos[1] - trees[2].pos[1]) <= 128.f &&
                     std::abs(p.pos[2] - trees[2].pos[2]) <= 128.f))
                    return fail("Quest tree ownership overlaps an ordinary placement.");
            }
        }
        std::vector<std::uint32_t> toLoad;
        for (std::uint32_t i = 0; i < meshCount; ++i) {
            if (used[i] && ready(manifest.meshes[i].status) && !manifest.meshes[i].snanRelPath.empty()) {
                toLoad.push_back(i);
            }
        }

        // Parallel .snan load + validation. Disk-backed: metadata + root groups only (the non-root payload stays in
        // the file and the renderer streams it); otherwise the full asset. Both drop pure alpha-blend FX submeshes.
        // A season folder only has the meshes that its world, one folder up, does not.
        const std::filesystem::path root = manifestPath.parent_path();
        std::error_code none;
        const bool season = std::filesystem::is_directory(root.parent_path() / "meshes", none);
        const auto meshFile = [&](const std::string& relative, std::filesystem::path* outV1Fallback = nullptr, bool* outIsV2 = nullptr) {
            if (outIsV2) *outIsV2 = false;
            std::error_code ec;
            auto v1Own = root / relative;
            const bool hasOwnV1 = std::filesystem::is_regular_file(v1Own, ec);
            auto v1Resolved = (season && !hasOwnV1) ? (root.parent_path() / relative) : v1Own;
            if (outV1Fallback) *outV1Fallback = v1Resolved;
            if (options.preferSnanV2) {
                // Look up only the sibling produced by the matching repacker.
                // Season precedence: season v2 -> season v1 -> parent v2 -> parent v1 (never let parent v2 shadow season v1).
                std::filesystem::path relP(relative);
                std::string relStr = relP.generic_string();
                if (relStr.starts_with("meshes/")) {
                    const auto v2Rel = std::filesystem::path("meshes_v2") / SnanV2Sibling(relStr.substr(7));
                    auto v2Own = root / v2Rel;
                    if (std::filesystem::is_regular_file(v2Own, ec)) {
                        if (outIsV2) *outIsV2 = true;
                        return v2Own;
                    }
                    if (season && !hasOwnV1) {
                        auto v2Parent = root.parent_path() / v2Rel;
                        if (std::filesystem::is_regular_file(v2Parent, ec)) {
                            if (outIsV2) *outIsV2 = true;
                            return v2Parent;
                        }
                    }
                }
            }
            return v1Resolved;
        };
        std::vector<SnanAsset> loaded(toLoad.size());
        std::vector<SnanDiskSource> loadedDisk(toLoad.size());
        std::vector<std::filesystem::path> resolvedPaths(toLoad.size());
        std::vector<std::uint8_t> ok(toLoad.size(), 0u);   // 1 = renderable, 2 = nothing but FX
        std::atomic<std::size_t> next{ 0 };
        std::atomic<std::uint64_t> bytes{ 0 }, residentBytes{ 0 }, onDiskBytes{ 0 };
        std::atomic<std::uint32_t> fxSubmeshes{ 0 };
        std::atomic<std::uint32_t> v2FallbackWarned{ 0 };
        std::atomic<bool> workerFailed{false};
        {
            const unsigned workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::vector<std::jthread> pool;
            for (unsigned w = 0; w < workers; ++w) {
                pool.emplace_back([&] {
                    try {
                        for (std::size_t k = next++; k < toLoad.size() && !workerFailed.load(); k = next++) {
                            const auto& cooked = manifest.meshes[toLoad[k]];
                            std::filesystem::path v1Fallback;
                            bool isV2File = false;
                            const std::filesystem::path primaryFile = meshFile(cooked.snanRelPath, &v1Fallback, &isV2File);

                            auto tryLoadOne = [&](const std::filesystem::path& file, bool asV2) -> std::uint8_t {
                                SnanAsset candAsset;
                                SnanDiskSource candDisk;
                                std::uint8_t status = 0u;
                                std::uint64_t fileBytes = 0;
                                std::uint64_t readBytes = 0, rootB = 0, diskB = 0;
                                std::uint32_t fx = 0u;
                                if (options.diskBackedGeometry) {
                                    SnanPartialLoadStats ps;
                                    if (LoadSnanMetadataAndRoots(file, static_cast<std::uint32_t>(k), options.filterAlphaBlendFx,
                                                                 candAsset, candDisk, &ps, nullptr, options.keepSnanV2Compressed)) {
                                        fx = ps.fxSubmeshesFiltered;
                                        status = ps.fullyFiltered ? 2u : 1u;
                                        fileBytes = ps.fileBytes;
                                        readBytes = ps.bytesRead;
                                        rootB = ps.rootGeometryBytes;
                                        diskB = ps.diskGeometryBytes;
                                    }
                                } else if (asV2) {
                                    if (LoadSnanV2AsAsset(file, candAsset) && ValidateSnanAsset(candAsset).ok) {
                                        bool fully = false;
                                        if (options.filterAlphaBlendFx) {
                                            fx = FilterAlphaBlendFxSubmeshes(candAsset, &fully);
                                        }
                                        status = fully ? 2u : 1u;
                                        std::error_code fsec;
                                        fileBytes = std::filesystem::file_size(file, fsec);
                                        readBytes = fileBytes;
                                        rootB = candAsset.vertices.size() * sizeof(SnanGpuVertex) + candAsset.packedTriangles.size() * 4ull;
                                    }
                                } else if (LoadSnanFile(file, candAsset) && ValidateSnanAsset(candAsset).ok) {
                                    bool fully = false;
                                    if (options.filterAlphaBlendFx) {
                                        fx = FilterAlphaBlendFxSubmeshes(candAsset, &fully);
                                    }
                                    status = fully ? 2u : 1u;
                                    if (options.runtimeWorldspace) {
                                        std::error_code fsec;
                                        fileBytes = std::filesystem::file_size(file, fsec);
                                    }
                                    readBytes = cooked.diskBytes;
                                    rootB = candAsset.vertices.size() * sizeof(SnanGpuVertex) + candAsset.packedTriangles.size() * 4ull;
                                }
                                // A new repacker might itself have been given the old v1.
                                // Partition recovery adds whole submeshes. Compare before FX removal.
                                const bool restV2 = asV2 && cooked.snanRelPath.ends_with("-rest.snan");
                                const auto submeshes = status == 2u ? fx : candAsset.submeshes.size() + fx;
                                if (status && (options.runtimeWorldspace || restV2) &&
                                    ((!asV2 && fileBytes != cooked.diskBytes) || candAsset.sourceHash != cooked.sourceHash ||
                                     (restV2 && submeshes != cooked.submeshCount))) {
                                    status = 0u;
                                }
                                if (status) {
                                    resolvedPaths[k] = file;
                                    fxSubmeshes += fx;
                                    bytes += readBytes;
                                    residentBytes += rootB;
                                    onDiskBytes += diskB;
                                    if (status == 1u) {
                                        loaded[k] = std::move(candAsset);
                                        loadedDisk[k] = std::move(candDisk);
                                    }
                                }
                                return status;
                            };

                            std::uint8_t st = tryLoadOne(primaryFile, isV2File);
                            if (!st && isV2File && v1Fallback != primaryFile) {
                                std::error_code fec;
                                if (std::filesystem::is_regular_file(v1Fallback, fec)) {
                                    st = tryLoadOne(v1Fallback, false);
                                    if (st && v2FallbackWarned.fetch_add(1u) < 16u) {
                                        spdlog::warn("[SnanV2Format] Failed to load '{}'; fell back cleanly to .snan v1 '{}'.",
                                                     autocook::Utf8(primaryFile), autocook::Utf8(v1Fallback));
                                    }
                                }
                            }
                            ok[k] = st;
                        }
                    } catch (...) {
                        // Exceptions escaping a child thread terminate the game, even when the caller has a handler.
                        workerFailed.store(true);
                    }
                });
            }
        }
        if (workerFailed.load())
            return fail("Exception while loading cooked geometry.");
        if (options.runtimeWorldspace) {
            for (std::size_t k = 0; k < toLoad.size(); ++k) {
                if (!ok[k])
                    return fail("Missing, unreadable or mismatched cooked mesh: " + manifest.meshes[toLoad[k]].snanRelPath);
            }
        }

        // Texture path -> atlas slice (same normalization as the Stage 2c cooker).
        std::unordered_map<std::string, std::uint32_t> sliceOf;
        for (std::uint32_t i = 1; i < atlas.paths.size(); ++i) {
            sliceOf.emplace(atlas.paths[i], i);
        }
        auto resolveSlice = [&](const std::string& diffusePath) -> std::uint32_t {
            std::string p = world::NormalizeVirtualPath(diffusePath);
            if (p.empty()) {
                return 0u;
            }
            if (!p.starts_with("textures\\")) {
                p = "textures\\" + p;
            }
            const auto it = sliceOf.find(p);
            return it == sliceOf.end() ? 0u : it->second;
        };

        s.zFar = 1000000.0f;
        s.cellSize = 4096.0f;
        s.cellsPerRow = kCellGridSide;
        std::vector<std::uint32_t> assetOfMesh(meshCount, kInvalidCell);
        std::shared_ptr<DiskBackingStore> store;
        if (options.diskBackedGeometry) {
            store = std::make_shared<DiskBackingStore>();
        }
        for (std::size_t k = 0; k < toLoad.size(); ++k) {
            if (ok[k] == 2u) {
                excluded[toLoad[k]] = 1u;   // pure alpha-blend FX mesh: its placements count as filtered
                ++s.fxFilteredMeshes;
                continue;
            }
            if (!ok[k]) {
                continue;
            }
            const std::uint32_t meshIndex = toLoad[k];
            if (store) {
                SnanDiskSource d = std::move(loadedDisk[k]);
                d.fileIndex = static_cast<std::uint32_t>(store->files.size());
                store->files.push_back(resolvedPaths[k]);
                s.assetDiskSources.push_back(std::move(d));
            }
            assetOfMesh[meshIndex] = static_cast<std::uint32_t>(s.assets.size());
            std::vector<std::uint32_t> slices;
            slices.reserve(loaded[k].materials.size());
            for (const auto& m : loaded[k].materials) {
                const std::uint32_t slice = resolveSlice(m.diffusePath);
                slices.push_back(slice);
                s.texturedMaterials += slice != 0u ? 1u : 0u;
                ++s.totalMaterials;
            }
            s.assetDiffuseSlices.push_back(std::move(slices));
            s.assetNames.push_back(swld.meshes[meshIndex].path);
            s.assets.push_back(std::move(loaded[k]));
        }
        s.diskBytes = bytes.load();
        s.fxFilteredSubmeshes = fxSubmeshes.load();
        s.residentGeometryBytes = residentBytes.load();
        s.onDiskGeometryBytes = onDiskBytes.load();
        s.diskStore = std::move(store);

        // The cluster's material index stays local to the original NIF.
        // Only duplicate the small material block, once per STAT. The asset,
        // DAG, streaming pages and ordinary placements retain their identity.
        std::unordered_map<std::uint32_t, InstanceMaterials> ranges;
        std::vector<std::uint32_t> originalCounts(s.assets.size(), 0u);
        for (const auto& binding : landscape) {
            const auto index = assetOfMesh[binding.meshIndex];
            if (index == kInvalidCell) return fail("Missing landscape mesh.");
            auto& asset = s.assets[index];
            auto& slices = s.assetDiffuseSlices[index];
            const auto width = binding.materialCount;
            if (asset.sourceHash != binding.sourceHash || asset.submeshes.size() != width ||
                asset.submeshes[binding.slot].materialIndex != binding.slot ||
                (!originalCounts[index] && asset.materials.size() != width))
                return fail("Landscape material layout does not match the source mesh.");
            originalCounts[index] = width;
            const auto diffuse = resolveSlice(binding.diffuse);
            // A tested skirt keeps its own threshold and vertex alpha under the new texture.
            const auto flags = asset.materials[binding.slot].flags;
            if ((!atlasPath.empty() && !diffuse) || (flags & kMaterialFlagFoliage) ||
                ((flags & kMaterialFlagAlphaBlend) && !(flags & kMaterialFlagAlphaTest)))
                return fail("Missing or unsupported landscape texture.");
            const auto [it, first] = ranges.try_emplace(binding.baseFormId, std::uint32_t(asset.materials.size()), width);
            const auto offset = it->second.offset;
            if (first) {
                // Resize before taking iterators. Always copy the original, even
                // when two different winning STATs share this mesh.
                asset.materials.resize(size_t(offset) + width);
                slices.resize(size_t(offset) + width);
                std::copy_n(asset.materials.begin(), width, asset.materials.begin() + offset);
                std::copy_n(slices.begin(), width, slices.begin() + offset);
                s.totalMaterials += width;
                s.texturedMaterials += std::uint32_t(std::count_if(slices.begin(), slices.begin() + width,
                    [](auto slice) { return slice != 0; }));
            }
            auto& material = asset.materials[offset + binding.slot];
            material.diffusePath = binding.diffuse;
            material.normalPath = binding.normal;
            auto& slice = slices[offset + binding.slot];
            s.texturedMaterials += !slice && diffuse;
            slice = diffuse;
            s.requiredLandscapeNormals.emplace_back(binding.normal);
        }

        // Only mark unresolved slots after applying landscape overrides. A missing
        // original can have a perfectly valid per-STAT replacement. Do this before
        // splitting animated meshes so they inherit the flag without duplicate logs.
        if (!atlasPath.empty() && s.texturedMaterials < s.totalMaterials) {
            std::set<std::pair<std::string_view, std::string_view>> shown;
            for (std::size_t i = 0; i < s.assets.size(); ++i) {
                auto& materials = s.assets[i].materials;
                for (std::size_t j = 0; j < materials.size(); ++j) {
                    if (s.assetDiffuseSlices[i][j]) continue;
                    auto& material = materials[j];
                    material.flags |= kMissingDiffuse;
                    const auto& path = material.diffusePath;
                    if (shown.size() < 25 && shown.emplace(s.assetNames[i], path).second)
                        spdlog::warn("[MissingDiffuse] mesh='{}' diffuse='{}'", s.assetNames[i], path.empty() ? "<empty>" : path);
                }
            }
            spdlog::warn("[MissingDiffuse] world={:08X} slice=0 materials={} uniquePairsShown={}",
                         swld.worldspaceFormId, s.totalMaterials - s.texturedMaterials, shown.size());
        }

        // Resolve optional rigid-spin animations (world.sani): whole-mesh spins attach directly;
        // mixed static+spinning meshes (e.g. swindmill.nif) split into static + spinning assets in memory.
        struct SpinChild { std::uint32_t assetIndex{}; RigidSpin spin{}; };
        std::unordered_map<std::uint32_t, RigidSpin> meshWholeSpin;
        std::unordered_map<std::uint32_t, std::vector<SpinChild>> meshSpinChildren;
        std::unordered_set<std::uint32_t> meshNoStaticRemainder;
        if (s.animations && !s.animations->parts.empty()) {
            std::unordered_map<std::uint32_t, std::vector<world::AnimatedMeshPart>> byMesh;
            for (const auto& part : s.animations->parts)
                byMesh[part.meshIndex].push_back(part);
            for (const auto& [meshIndex, parts] : byMesh) {
                if (meshIndex >= meshCount) continue;
                const std::uint32_t assetIdx = assetOfMesh[meshIndex];
                if (assetIdx == kInvalidCell || originalCounts[assetIdx]) continue;
                std::uint64_t presentMask = 0u;
                for (const auto& sm : s.assets[assetIdx].submeshes)
                    if (sm.materialIndex < 64u) presentMask |= (1ull << sm.materialIndex);
                if (!presentMask) continue;
                if (parts.size() == 1 && (parts[0].submeshMask & presentMask) == presentMask) {
                    meshWholeSpin[meshIndex] = parts[0].spin;
                    continue;
                }
                const SnanAsset origAsset = s.assets[assetIdx];
                const auto origSlices = s.assetDiffuseSlices[assetIdx];
                const auto origName = s.assetNames[assetIdx];
                const bool diskBacked = assetIdx < s.assetDiskSources.size() && s.assetDiskSources[assetIdx].Valid();
                const SnanDiskSource origDisk = diskBacked ? s.assetDiskSources[assetIdx] : SnanDiskSource{};
                std::uint64_t animatedUnion = 0u;
                std::vector<SpinChild> children;
                for (const auto& part : parts) {
                    const std::uint64_t partMask = part.submeshMask & presentMask;
                    if (!partMask) continue;
                    SnanAsset spinAsset;
                    SnanDiskSource spinDisk;
                    if (!ExtractSubmeshSubset(origAsset, partMask, diskBacked, spinAsset,
                                              diskBacked ? &origDisk : nullptr, diskBacked ? &spinDisk : nullptr))
                        continue;
                    const auto childIdx = static_cast<std::uint32_t>(s.assets.size());
                    if (s.diskStore) s.assetDiskSources.push_back(std::move(spinDisk));
                    s.assetDiffuseSlices.push_back(origSlices);
                    s.assetNames.push_back(origName + "#spin");
                    s.assets.push_back(std::move(spinAsset));
                    originalCounts.push_back(0u);
                    children.push_back({childIdx, part.spin});
                    animatedUnion |= partMask;
                }
                if (children.empty()) continue;
                const std::uint64_t staticMask = presentMask & ~animatedUnion;
                if (staticMask) {
                    SnanAsset staticAsset;
                    SnanDiskSource staticDisk;
                    if (ExtractSubmeshSubset(origAsset, staticMask, diskBacked, staticAsset,
                                             diskBacked ? &origDisk : nullptr, diskBacked ? &staticDisk : nullptr)) {
                        s.assets[assetIdx] = std::move(staticAsset);
                        if (diskBacked) s.assetDiskSources[assetIdx] = std::move(staticDisk);
                    } else {
                        // Cannot cleanly isolate static remainder; keep whole mesh static to prevent double blades.
                        continue;
                    }
                } else {
                    meshNoStaticRemainder.insert(meshIndex);
                }
                meshSpinChildren[meshIndex] = std::move(children);
            }
        }
        auto withPlacementPhase = [](RigidSpin sp, std::uint32_t formId) -> RigidSpin {
            if (!sp.Active() || !formId) return sp;
            std::uint32_t h = formId * 0x9E3779B1u;
            h ^= h >> 16u;
            h *= 0x85EBCA6Bu;
            h ^= h >> 13u;
            constexpr float kTwoPi = 6.28318530717958647692f;
            sp.phase = std::fmod(sp.phase + (static_cast<float>(h & 0xFFFFu) / 65536.0f) * kTwoPi, kTwoPi);
            return sp;
        };

        // Placements.
        double sum[3] = { 0.0, 0.0, 0.0 };
        std::uint32_t landmarkCount = 0;
        constexpr XMFLOAT3 cityCenter{20480.0f, -8192.0f, -4000.0f}; // Whiterun exterior, cell (5, -2)
        double whiterunSum[3] = { 0.0, 0.0, 0.0 };
        std::uint32_t whiterunCount = 0;
        float minXY[2] = { FLT_MAX, FLT_MAX }, maxXY[2] = { -FLT_MAX, -FLT_MAX };
        std::unordered_map<std::uint32_t, XMFLOAT2> snowByBase;
        const auto noiseSlice = resolveSlice(world::projectedNoisePath);
        if (snowColor && !noiseSlice && !atlasPath.empty())
            return fail("Missing noise texture for projected snow material.");
        if (noiseSlice) s.snowColor = snowColor;
        for (size_t i = 0; i < swld.snow.size(); ++i) {
            const auto& info = swld.snow[i];
            snowByBase.emplace(info.baseFormId, swld.snowMaterials.empty()
                ? EncodeSnowProjection(swld.snowLod, info.strength < 0.5f, noiseSlice, info.maxAngle)
                : EncodeSnowMaterial(swld.snowMaterials[i], noiseSlice, info.maxAngle));
        }
        std::map<std::uint32_t, UnresolvedParentSummary> unresolved;
        std::size_t skippedPlacements = 0, skippedTrees = 0;
        // Bound the extra memory by the number of FX references even for a
        // wildcard matching every tree. An SFX-only REFR can be named directly.
        std::unordered_map<std::uint32_t, bool> skipFx;
        if (rules && fx) {
            for (const auto& instance : fx->instances)
                if (instance.formId) skipFx.emplace(instance.formId, rules->MatchesRef(instance.formId));
        }
        const auto skipPlacement = [&](const world::WorldInstance& wi) {
            if (!rules || !((wi.meshIndex < meshCount && excludedNifs[wi.meshIndex]) ||
                            (rules->ExcludeTrees() && wi.type == world::FormType::Tree) ||
                            rules->MatchesBase(wi.baseFormId) || rules->MatchesRef(wi.formId)))
                return false;
            ++skippedPlacements;
            if (wi.type == world::FormType::Tree) ++skippedTrees;
            if (auto it = skipFx.find(wi.formId); it != skipFx.end()) it->second = true;
            return true;
        };
        s.instances.reserve(swld.instances.size() + swld.cityHouses.size() + (s.parents ? s.parents->questTrees.size() : 0));
        for (const auto& wi : swld.instances) {
            if (skipPlacement(wi)) continue;
            if (wi.meshIndex < meshCount && excluded[wi.meshIndex]) {
                ++s.filteredInstances;
                continue;
            }
            const std::uint32_t asset = wi.meshIndex < meshCount ? assetOfMesh[wi.meshIndex] : kInvalidCell;
            if (asset == kInvalidCell) {
                ++s.skippedInstances;
                continue;
            }
            SceneInstance inst;
            inst.assetIndex = asset;
            const float instScale = wi.scale > 0.0f ? wi.scale : 1.0f;
            inst.world = MakeSkyrimRefTransform(wi.pos.data(), wi.rot.data(), instScale);
            inst.cellIndex = CellGridIndex(wi.cellX, wi.cellY);
            inst.treePlacement = wi.type == world::FormType::Tree;
            inst.formId = wi.formId;
            inst.worldFlags = wi.flags;
            inst.cellX = static_cast<std::int16_t>(std::clamp(wi.cellX, -32768, 32767));
            inst.cellY = static_cast<std::int16_t>(std::clamp(wi.cellY, -32768, 32767));
            inst.baseFormId = wi.baseFormId;
            inst.rotation = wi.rot;
            inst.scale = instScale;
            if (originalCounts[asset]) {
                const auto it = ranges.find(wi.baseFormId);
                inst.materials = it == ranges.end() ? InstanceMaterials{0u, originalCounts[asset]} : it->second;
            }
            if (wi.enableParentFormId || wi.enableParentFlags) {
                ++s.conditionalInstances;
                if (s.parents) {
                    const auto bit = ParentCondition(*s.parents, wi.enableParentFormId, wi.enableParentFlags);
                    if (!bit || (options.replayLegacyParentFlags && wi.enableParentFlags > 1)) {
                        auto& summary = unresolved[wi.enableParentFormId];
                        if (!summary.count)
                            summary = {wi.enableParentFormId, wi.formId, 0, wi.enableParentFlags};
                        ++summary.count;
                        ++s.unresolvedParents;
                        // Omit the entire placement, including any animated submeshes.
                        if (options.requireParentCoverage) continue;
                    } else {
                        inst.condition = *bit;
                    }
                }
            }
            if (const auto it = snowByBase.find(wi.baseFormId); it != snowByBase.end()) {
                inst.snow = it->second;
                ++s.snowInstances;
            }
            inst.emittanceIndex = emittanceFor(wi.formId);
            if (const auto wit = meshWholeSpin.find(wi.meshIndex); wit != meshWholeSpin.end()) {
                inst.spin = withPlacementPhase(wit->second, wi.formId);
                ++s.animatedInstances;
                s.instances.push_back(inst);
            } else if (const auto cit = meshSpinChildren.find(wi.meshIndex); cit != meshSpinChildren.end()) {
                if (!meshNoStaticRemainder.contains(wi.meshIndex))
                    s.instances.push_back(inst);
                for (const auto& child : cit->second) {
                    SceneInstance spinInst = inst;
                    spinInst.assetIndex = child.assetIndex;
                    spinInst.materials = {};
                    spinInst.spin = withPlacementPhase(child.spin, wi.formId);
                    ++s.animatedInstances;
                    s.instances.push_back(spinInst);
                }
            } else {
                s.instances.push_back(inst);
            }
            minXY[0] = std::min(minXY[0], wi.pos[0]);
            minXY[1] = std::min(minXY[1], wi.pos[1]);
            maxXY[0] = std::max(maxXY[0], wi.pos[0]);
            maxXY[1] = std::max(maxXY[1], wi.pos[1]);

            std::string lower = swld.meshes[wi.meshIndex].path;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            // Dragonsreach in the Tamriel worldspace is wrcastlemainbuilding01lod.nif (the city itself is WhiterunWorld).
            if (lower.find("wrcastlemainbuilding") != std::string::npos || lower.find("dragonsreach") != std::string::npos) {
                for (int k = 0; k < 3; ++k) {
                    sum[k] += wi.pos[static_cast<std::size_t>(k)];
                }
                ++landmarkCount;
            } else if (lower.find("architecture\\whiterun\\") != std::string::npos &&
                       std::abs(wi.pos[0] - cityCenter.x) < 3 * 4096 &&
                       std::abs(wi.pos[1] - cityCenter.y) < 3 * 4096) {
                // Modded towns elsewhere in Tamriel reuse the same Whiterun kit.
                for (int k = 0; k < 3; ++k) {
                    whiterunSum[k] += wi.pos[static_cast<std::size_t>(k)];
                }
                ++whiterunCount;
            }
        }
        s.unresolvedParentDetails.reserve(unresolved.size());
        for (const auto& [id, summary] : unresolved) s.unresolvedParentDetails.push_back(summary);
        // SWLD v4 owns independent WhiterunWorld houses in a separate table.
        // A native Tamriel placement may never opt out of its cell via flags,
        // mesh name or FormID. Its instance and the shared asset are untouched.
        for (const auto& house : swld.cityHouses) {
            const auto& wi = house.child;
            if (skipPlacement(wi)) continue;
            const auto asset = assetOfMesh[wi.meshIndex]; // Validated SWLD plus matching manifest length above.
            if (asset == kInvalidCell || manifest.meshes[wi.meshIndex].sourceHash != house.sourceHash ||
                s.assets[asset].sourceHash != house.sourceHash || s.assets[asset].materials.empty() ||
                (!atlasPath.empty() && std::ranges::find(s.assetDiffuseSlices[asset], 0u) != s.assetDiffuseSlices[asset].end()))
                return fail("Standalone house has no matching static mesh or material.");
            SceneInstance inst;
            inst.assetIndex = asset;
            inst.world = MakeSkyrimRefTransform(wi.pos.data(), wi.rot.data(), wi.scale);
            inst.cellIndex = kInvalidCell; // No native parent placement exists to take over in the active grid.
            inst.emittanceIndex = emittanceFor(wi.formId);
            if (const auto wit = meshWholeSpin.find(wi.meshIndex); wit != meshWholeSpin.end()) {
                inst.spin = withPlacementPhase(wit->second, wi.formId);
                ++s.animatedInstances;
                s.instances.push_back(inst);
            } else if (const auto cit = meshSpinChildren.find(wi.meshIndex); cit != meshSpinChildren.end()) {
                if (!meshNoStaticRemainder.contains(wi.meshIndex))
                    s.instances.push_back(inst);
                for (const auto& child : cit->second) {
                    SceneInstance spinInst = inst;
                    spinInst.assetIndex = child.assetIndex;
                    spinInst.materials = {};
                    spinInst.spin = withPlacementPhase(child.spin, wi.formId);
                    ++s.animatedInstances;
                    s.instances.push_back(spinInst);
                }
            } else {
                s.instances.push_back(inst);
            }
        }
        std::size_t skippedFx = 0;
        if (fx && !skipFx.empty()) {
            skippedFx = std::erase_if(fx->instances, [&](const world::FxInstance& instance) {
                const auto it = skipFx.find(instance.formId);
                return it != skipFx.end() && it->second;
            });
        }
        s.fx = std::move(fx);
        spdlog::info("[Exclusions] world={:08X} rules={} placementsSkipped={} distantFxSkipped={} treesLoaded={} treesExcluded={}",
                     swld.worldspaceFormId, rules ? rules->Size() : 0, skippedPlacements, skippedFx,
                     std::ranges::count(s.instances, true, &SceneInstance::treePlacement), skippedTrees);

        // Quest trees have their own validated ownership and never take user filters.
        // Only inherited exterior coordinates, on a separate worldspace.
        // A grid bit would mask the tree at exactly the point at which no
        // equivalent native Tamriel REFR can take over. The condition is
        // always nonzero and initially hidden, including in authored replay.
        if (s.parents) for (const auto& r : s.parents->questTrees) {
            const auto i = r.meshIndex, asset = assetOfMesh[i];
            if (asset == kInvalidCell)
                return fail("Missing quest tree geometry.");
            const auto& a = s.assets[asset];
            const auto& m = manifest.meshes[i];
            const auto& slices = s.assetDiffuseSlices[asset];
            bool opaque = false, foliage = false;
            for (const auto& mat : a.materials) {
                if (mat.flags & kMaterialFlagAlphaBlend)
                    return fail("Unsupported quest tree blending.");
                opaque |= (mat.flags & kMaterialFlagAlphaTest) == 0;
                foliage |= (mat.flags & kMaterialFlagAlphaTest) && (mat.flags & kMaterialFlagFoliage);
            }
            if (!opaque || !foliage || !(a.flags & kAssetFlagFoliage) || a.sourceHash != r.sourceHash ||
                a.submeshes.size() != m.submeshCount || a.clusters.size() != m.clusterCount ||
                (!atlasPath.empty() && std::ranges::find(slices, 0u) != slices.end()))
                return fail("Quest tree geometry or diffuse materials do not match.");
            SceneInstance inst;
            inst.assetIndex = asset;
            const float angles[3]{0.f, 0.f, r.yaw};
            inst.world = MakeSkyrimRefTransform(r.pos.data(), angles, r.scale);
            inst.treePlacement = inst.questTree = true;
            inst.condition = QuestCondition(*s.parents, r.role);
            s.instances.push_back(inst);
        }
        if (options.runtimeWorldspace && !s.texturedMaterials)
            return fail("No world materials resolve in the diffuse atlas " + autocook::Utf8(atlasPath.filename()) + ".");
        if (s.instances.empty()) {
            if (skippedPlacements) return fail("No renderable placements remain after applying [Exclusions].");
            return fail("No renderable placements: every referenced mesh failed to load.");
        }
        if (minXY[0] <= maxXY[0])
            s.worldExtent = std::max(maxXY[0] - minXY[0], maxXY[1] - minXY[1]);

        // Default vista: Whiterun on Tamriel when present; otherwise placement midpoint for any worldspace.
        XMFLOAT3 target = cityCenter;
        if (whiterunCount > 0) {
            target = { static_cast<float>(whiterunSum[0] / whiterunCount), static_cast<float>(whiterunSum[1] / whiterunCount),
                       static_cast<float>(whiterunSum[2] / whiterunCount) };
        } else if (landmarkCount > 0) {
            target = { static_cast<float>(sum[0] / landmarkCount), static_cast<float>(sum[1] / landmarkCount), static_cast<float>(sum[2] / landmarkCount) };
        } else if (minXY[0] <= maxXY[0] && minXY[1] <= maxXY[1]) {
            target = { 0.5f * (minXY[0] + maxXY[0]), 0.5f * (minXY[1] + maxXY[1]), 0.0f };
        }
        s.cameraTarget = target;
        s.cameraPosition = { target.x - 4000.0f, target.y - 14000.0f, target.z + 3500.0f };

        if (outAtlas) {
            *outAtlas = std::move(atlas);
        }
        s.loadOrderHash = swld.loadOrderHash;
        outScene = std::move(s);
        return true;
    }

    bool UploadScene(D3D11NaniteRenderer& renderer, const Scene& scene, std::string* outError)
    {
        renderer.ClearScene();
        renderer.SetDiskBackingStore(scene.diskStore);
        renderer.SetSnowColor(scene.snowColor);
        for (std::size_t i = 0; i < scene.assets.size(); ++i) {
            const std::span<const std::uint32_t> slices = i < scene.assetDiffuseSlices.size() ? std::span<const std::uint32_t>(scene.assetDiffuseSlices[i])
                                                                                                : std::span<const std::uint32_t>{};
            renderer.AddAsset(scene.assets[i], slices, i < scene.assetDiskSources.size() ? scene.assetDiskSources[i] : SnanDiskSource{},
                i < scene.assetNormalSlices.size() ? std::span<const std::uint32_t>(scene.assetNormalSlices[i]) : std::span<const std::uint32_t>{},
                i < scene.assetGlowSlices.size() ? std::span<const std::uint32_t>(scene.assetGlowSlices[i]) : std::span<const std::uint32_t>{});
        }
        for (const auto& inst : scene.instances) {
            renderer.AddInstance(inst.assetIndex, inst.world, inst.cellIndex, inst.snow, inst.condition,
                                 inst.treePlacement, inst.questTree, inst.materials, inst.emittanceIndex, inst.spin,
                                 inst.formId, inst.worldFlags, inst.cellX, inst.cellY,
                                 inst.baseFormId, inst.rotation, inst.scale);
        }
        const bool ok = scene.parents ? renderer.CommitScene(outError, InitialParentMask(*scene.parents))
                                      : renderer.CommitScene(outError);
        if (ok && scene.fx && renderer.Context()) {
            (void)renderer.UploadFxCatalog(scene.fx.get(), scene.parents.get(), nullptr, scene.emittance.get());
        }
        return ok;
    }

    bool UploadSceneMove(D3D11NaniteRenderer& renderer, Scene& scene, std::string* outError)
    {
        renderer.ClearScene();
        renderer.SetDiskBackingStore(scene.diskStore);
        renderer.SetSnowColor(scene.snowColor);
        for (std::size_t i = 0; i < scene.assets.size(); ++i) {
            const std::span<const std::uint32_t> slices = i < scene.assetDiffuseSlices.size() ? std::span<const std::uint32_t>(scene.assetDiffuseSlices[i])
                                                                                                : std::span<const std::uint32_t>{};
            renderer.AddAsset(std::move(scene.assets[i]), slices, i < scene.assetDiskSources.size() ? scene.assetDiskSources[i] : SnanDiskSource{},
                i < scene.assetNormalSlices.size() ? std::span<const std::uint32_t>(scene.assetNormalSlices[i]) : std::span<const std::uint32_t>{},
                i < scene.assetGlowSlices.size() ? std::span<const std::uint32_t>(scene.assetGlowSlices[i]) : std::span<const std::uint32_t>{});
        }
        std::vector<SnanAsset>().swap(scene.assets);
        for (const auto& inst : scene.instances) {
            renderer.AddInstance(inst.assetIndex, inst.world, inst.cellIndex, inst.snow, inst.condition,
                                 inst.treePlacement, inst.questTree, inst.materials, inst.emittanceIndex, inst.spin,
                                 inst.formId, inst.worldFlags, inst.cellX, inst.cellY,
                                 inst.baseFormId, inst.rotation, inst.scale);
        }
        const bool ok = scene.parents ? renderer.CommitScene(outError, InitialParentMask(*scene.parents))
                                      : renderer.CommitScene(outError);
        if (ok && scene.fx && renderer.Context()) {
            (void)renderer.UploadFxCatalog(scene.fx.get(), scene.parents.get(), nullptr, scene.emittance.get());
        }
        return ok;
    }
}
