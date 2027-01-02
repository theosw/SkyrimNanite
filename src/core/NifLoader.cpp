#include "core/NifLoader.h"
#include "core/Quantization.h"

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include <NifFile.hpp>
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <spanstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace snan
{
namespace
{
using namespace nifly;
std::string lowercase(std::string s)
{
    for (auto &c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
struct VertexSettings
{
    Vector2 uvScale{1.f, 1.f}, uvOffset{};
    bool color = true, opacity = true;
};
SnanMaterialRecord materialFor(NifFile &file, NiShape *shape, VertexSettings &vertex)
{
    SnanMaterialRecord m;
    file.GetTextureSlot(shape, m.diffusePath, 0);
    file.GetTextureSlot(shape, m.normalPath, 1);
    file.GetTextureSlot(shape, m.maskOrGlowPath, 2);
    file.GetTextureSlot(shape, m.envMapPath, 4);
    if (m.envMapPath.empty())
        file.GetTextureSlot(shape, m.envMapPath, 5);
    const auto *alpha = file.GetAlphaProperty(shape);
    if (alpha)
    {
        if (alpha->flags & (1u << 9))
            m.flags |= kMaterialFlagAlphaTest;
        if (alpha->flags & 1u)
            m.flags |= kMaterialFlagAlphaBlend;
        m.alphaThreshold = float(alpha->threshold) / 255.f;
    }
    auto shader = dynamic_cast<BSShaderProperty *>(file.GetShader(shape));
    if (!shader)
        return m;
    const auto f1 = shader->shaderFlags1, f2 = shader->shaderFlags2;
    vertex.uvScale = shader->GetUVScale();
    vertex.uvOffset = shader->GetUVOffset();
    vertex.color = (f2 & SLSF2_VERTEX_COLORS) != 0;
    if (f2 & SLSF2_DOUBLE_SIDED)
        m.flags |= kMaterialFlagDoubleSided;
    if ((f2 & SLSF2_GLOW_MAP) || (f1 & (SLSF1_OWN_EMIT | SLSF1_EXTERNAL_EMITTANCE)))
        m.flags |= kMaterialFlagEmissive;
    if ((f2 & (SLSF2_ASSUME_SHADOWMASK | SLSF2_TREE_ANIM | SLSF2_MULTI_INDEX_SNOW)) || (f1 & SLSF1_OWN_EMIT))
        m.flags |= kMaterialFlagSnow;
    bool tree = (f2 & SLSF2_TREE_ANIM) != 0;
    auto effect = dynamic_cast<BSEffectShaderProperty *>(shader);
    if (auto lighting = dynamic_cast<BSLightingShaderProperty *>(shader))
    {
        auto type = lighting->GetShaderType();
        tree |= type == BSLSP_TREEANIM;
        // Lighting forces VC for animated trees. Their alpha drives wind, and object
        // LOD variants also omit vertex alpha from the opacity test.
        vertex.color |= tree || type == BSLSP_MULTITEXTURELANDSCAPE;
        vertex.opacity = !tree && type != BSLSP_LODOBJECTS && type != BSLSP_LODOBJECTSHD &&
                         !(f2 & (SLSF2_LOD_OBJECTS | SLSF2_HD_LOD_OBJECTS));
        const auto &version = file.GetHeader().GetVersion();
        const bool fixedSurface = (version.IsSK() || version.IsSSE()) && !tree && !alpha && lighting->alpha == 1.f &&
            (f1 & SLSF1_ZBUFFER_TEST) && (f2 & SLSF2_ZBUFFER_WRITE) &&
            shader->controllerRef.IsEmpty() && shape->controllerRef.IsEmpty() &&
            !shape->HasSkinInstance() && !shape->IsSkinned() && !dynamic_cast<BSDynamicTriShape *>(shape);
        // Vertex alpha on solid landscape pieces masks projected materials,
        // independently of the opacity of the underlying surface.
        if (fixedSurface && (type == BSLSP_DEFAULT || type == BSLSP_ENVMAP) && vertex.color && vertex.opacity &&
            shape->HasVertexColors() && (f1 & SLSF1_VERTEX_ALPHA))
            m.flags |= kMaterialFlagProjectionAlpha;
        if (type == BSLSP_SNOW || type == BSLSP_MULTIINDEXSNOW)
            m.flags |= kMaterialFlagSnow;
        if (type == BSLSP_GLOWMAP)
        {
            m.flags |= kMaterialFlagEmissive;
            // Slot 2 is also used for non-glow masks. Require the actual
            // Skyrim lighting technique and a solid, externally lit surface.
            if (fixedSurface && (f1 & SLSF1_EXTERNAL_EMITTANCE) && (f2 & SLSF2_GLOW_MAP) &&
                std::isfinite(lighting->emissiveMultiple) && lighting->emissiveMultiple > 0 &&
                lowercase(m.diffusePath).ends_with(".dds") && lowercase(m.maskOrGlowPath).ends_with(".dds"))
                m.flags |= kMaterialFlagExternalGlow;
        }
        const bool rigidOpaque = (version.IsSK() || version.IsSSE()) && !tree && !alpha && lighting->alpha == 1.f &&
            (f1 & SLSF1_ZBUFFER_TEST) && (f2 & SLSF2_ZBUFFER_WRITE) &&
            !shape->HasSkinInstance() && !shape->IsSkinned() && !dynamic_cast<BSDynamicTriShape *>(shape);
        // TruePBR patchers can leave OWN_EMIT and its tint after removing the glow map.
        constexpr uint32_t truePbr = 1u << 23;
        if (rigidOpaque && (f1 & SLSF1_OWN_EMIT) && !(f1 & SLSF1_EXTERNAL_EMITTANCE) &&
            !(m.flags & kMaterialFlagExternalGlow) && !m.PbrWithoutGlow((f2 & truePbr) != 0) &&
            std::isfinite(lighting->emissiveMultiple) && lighting->emissiveMultiple > 0.01f &&
            std::isfinite(lighting->emissiveColor.x) && std::isfinite(lighting->emissiveColor.y) &&
            std::isfinite(lighting->emissiveColor.z))
        {
            const float emR = std::clamp(lighting->emissiveColor.x, 0.f, 1.f);
            const float emG = std::clamp(lighting->emissiveColor.y, 0.f, 1.f);
            const float emB = std::clamp(lighting->emissiveColor.z, 0.f, 1.f);
            if (std::max({emR, emG, emB}) > 0.01f)
            {
                m.flags |= kMaterialFlagOwnEmit;
                m.baseColor[0] = emR;
                m.baseColor[1] = emG;
                m.baseColor[2] = emB;
            }
        }
        m.specularStrength = (f1 & SLSF1_SPECULAR) ? lighting->specularStrength : 0.0f;
        m.glossiness = lighting->glossiness;
        m.baseColor[3] = lighting->alpha;
        m.emissiveMultiple = lighting->emissiveMultiple;
    }
    else if (effect)
    {
        if (m.maskOrGlowPath.empty())
            m.maskOrGlowPath = effect->greyscaleTexture.get();
        auto c = effect->baseColor;
        m.baseColor[0] = c.r;
        m.baseColor[1] = c.g;
        m.baseColor[2] = c.b;
        m.baseColor[3] = c.a;
        m.emissiveMultiple = effect->baseColorScale;
    }
    if (vertex.color && shape->HasVertexColors())
        m.flags |= kMaterialFlagVertexColor;
    auto label = lowercase(shape->name.get() + " " + m.diffusePath);
    auto card = (m.flags & kMaterialFlagAlphaTest) && (m.flags & kMaterialFlagDoubleSided);
    if (tree || (card && (effect || label.contains("leaf") || label.contains("leav") || label.contains("tree") ||
                          label.contains("plant") || label.contains("grass"))))
        m.flags |= kMaterialFlagFoliage;
    return m;
}

std::array<float, 3> xyz(Vector3 v)
{
    return {v.x, v.y, v.z};
}

// These shaders operate on the scene behind a surface. A heat-haze plane
// often puts a distortion normal in slot zero and has no alpha property.
// FIRE_REFRACTION alone also appears on ordinary stair and column meshes.
bool nativeSurface(NifFile &file, NiShape *shape)
{
    const auto *shader = file.GetShader(shape);
    if (dynamic_cast<const BSWaterShaderProperty *>(shader) || dynamic_cast<const WaterShaderProperty *>(shader))
        return true;
    const auto &version = file.GetHeader().GetVersion();
    const auto *bs = dynamic_cast<const BSShaderProperty *>(shader);
    return bs && (version.IsSK() || version.IsSSE()) &&
           (bs->shaderFlags1 & (SLSF1_REFRACTION | SLSF1_TEMP_REFRACTION));
}

void extract(NifFile &file, NiShape *shape, const MatTransform &world, const NifLoadOptions &opts,
             const std::unordered_set<NiAVObject *> &ancestors, std::vector<RawSubmeshInput> &out)
{
    // Keep adjacent geometry such as a riverbank or a campfire's logs.
    if (nativeSurface(file, shape))
        return;
    std::vector<Triangle> tris;
    if (!shape->GetTriangles(tris) || tris.empty())
    {
        // Some Skyrim trees keep the selected NiTriShape's vertices in the shape
        // and its faces only in skin partitions. SSE BSTriShape is handled by nifly.
        auto &header = file.GetHeader();
        if (opts.skipSkinned || !header.GetVersion().IsSK() || !dynamic_cast<NiTriShape *>(shape))
            return;
        auto *skin = header.GetBlock<NiSkinInstance>(shape->SkinInstanceRef());
        auto *parts = skin ? header.GetBlock(skin->skinPartitionRef) : nullptr;
        if (!parts)
            return;
        // nifly maps partition-local indices and discards invalid faces. Reject
        // incomplete mappings just like out-of-range shape indices below.
        size_t expected = 0;
        for (const auto &part : parts->partitions)
            expected += part.numTriangles;
        if (!expected)
            return;
        parts->PrepareTrueTriangles();
        for (const auto &part : parts->partitions)
            tris.insert(tris.end(), part.trueTriangles.begin(), part.trueTriangles.end());
        if (tris.size() != expected)
            throw std::runtime_error("Invalid skin partition on " + shape->name.get());
    }
    const auto *positions = file.GetVertsForShape(shape);
    if (!positions || positions->empty())
        throw std::runtime_error("Missing positions on " + shape->name.get());
    const auto *dynamic = dynamic_cast<BSDynamicTriShape *>(shape);
    if (dynamic && dynamic->dynamicData.size() != positions->size())
        throw std::runtime_error("Invalid dynamic position stream on " + shape->name.get());
    const auto *normals = file.GetNormalsForShape(shape);
    const auto *tangents = file.GetTangentsForShape(shape);
    const auto *bitangents = file.GetBitangentsForShape(shape);
    const auto *uv = shape->HasUVs() ? file.GetUvsForShape(shape) : nullptr;
    Matrix3 inverse;
    if (world.scale == 0 || !world.rotation.Invert(&inverse))
        return; // collapsed geometry
    const auto normalMatrix = inverse.Transpose();
    const float sign = world.scale < 0 ? -1.f : 1.f;
    const bool reflected = (world.rotation.Determinant() < 0) != (sign < 0);
    RawSubmeshInput mesh;
    mesh.name = shape->name.get();
    VertexSettings vertex;
    mesh.material = materialFor(file, shape, vertex);
    if (opts.grass)
    {
        vertex.uvScale = {1.f, 1.f};
        vertex.uvOffset = {};
        // The grass shader takes painted colors straight from the vertex stream.
        vertex.color = true;
        const auto *shader = dynamic_cast<BSShaderProperty *>(file.GetShader(shape));
        mesh.sphereNormals = shader && (shader->shaderFlags2 & SLSF2_EFFECT_LIGHTING);
    }
    constexpr auto fixedFlags = kMaterialFlagExternalGlow | kMaterialFlagProjectionAlpha;
    if ((mesh.material.flags & fixedFlags) &&
        (!uv || uv->size() != positions->size() || std::ranges::any_of(ancestors, [](NiAVObject *node) {
             return !node->controllerRef.IsEmpty() || dynamic_cast<NiSwitchNode *>(node);
         })))
        mesh.material.flags &= ~fixedFlags;
    if (opts.skipAlphaBlendedOnly && (mesh.material.flags & kMaterialFlagAlphaBlend) &&
        !(mesh.material.flags & kMaterialFlagAlphaTest))
    {
        if (opts.strippedAlphaBlended) ++*opts.strippedAlphaBlended;
        return;
    }
    const auto *colors = vertex.color && shape->HasVertexColors() ? file.GetColorsForShape(shape) : nullptr;
    mesh.hasVertexColors = colors && colors->size() == positions->size();
    mesh.vertices.resize(positions->size());
    for (size_t i = 0; i < positions->size(); ++i)
    {
        auto &v = mesh.vertices[i];
        auto local = (*positions)[i];
        if (dynamic)
        {
            const auto &d = dynamic->dynamicData[i];
            local = {d.x, d.y, d.z};
        }
        v.position = xyz(world.ApplyTransform(local));
        Vector3 n{};
        if (normals && i < normals->size())
        {
            n = normalMatrix * (*normals)[i] * sign;
            n.Normalize();
            v.normal = xyz(n);
        }
        // Skyrim stores +V as "tangent" and +U as "bitangent". Nifly returns
        // these streams unchanged for both BSTriShape and legacy NiGeometry.
        // SNAN, like meshoptimizer, uses +U for normal-map red and +V for green.
        // Leave incomplete frames unset for the per-corner UV generator.
        if (tangents && bitangents && i < tangents->size() && i < bitangents->size() && !n.IsZero())
        {
            auto u = (*bitangents)[i];
            if (dynamic)
                u.x = dynamic->dynamicData[i].w;
            u = world.ApplyTransformToDiff(u);
            const auto vAxis = world.ApplyTransformToDiff((*tangents)[i]);
            u.Normalize();
            const float orientation = n.cross(u).dot(vAxis);
            // Some otherwise valid SSE shapes have NaN in the float component
            // of a single bitangent. Regenerate just the missing UV frame.
            if (std::isfinite(orientation) && orientation != 0)
            {
                v.tangent = xyz(u);
                v.tangentSign = orientation < 0 ? -1.f : 1.f;
            }
        }
        if (uv && i < uv->size())
            v.uv = {(*uv)[i].u * vertex.uvScale.u + vertex.uvOffset.u,
                    (*uv)[i].v * vertex.uvScale.v + vertex.uvOffset.v};
        if (mesh.hasVertexColors)
        {
            auto c = (*colors)[i];
            v.color = PackRgba8(c.r, c.g, c.b, vertex.opacity ? c.a : 1.f);
        }
    }
    mesh.indices.reserve(tris.size() * 3);
    for (auto tri : tris)
    {
        if (std::max({tri.p1, tri.p2, tri.p3}) >= positions->size())
            throw std::runtime_error("Invalid triangle on " + mesh.name);
        if (reflected)
            std::swap(tri.p2, tri.p3);
        mesh.indices.insert(mesh.indices.end(), {tri.p1, tri.p2, tri.p3});
    }
    out.push_back(std::move(mesh));
}

void applyAlternateTextures(NifFile &file, const snan::NifLoadOptions &opts,
                            std::vector<RawSubmeshInput> &raw)
{
    const auto swaps = opts.alternateTextures;
    auto *root = file.GetRootNode();
    auto shapes = file.GetShapes();
    const auto fail = [](std::string_view why) {
        throw std::runtime_error("Unsupported static MODS swap or shape mismatch: " + std::string(why));
    };
    if (!root || dynamic_cast<NiSwitchNode *>(root) || !root->controllerRef.IsEmpty() ||
        file.GetHeader().GetRootBlockIds().size() != 1 || shapes.size() > 256 || swaps.size() > shapes.size() ||
        (!opts.landscapeAlternates && root->childRefs.GetSize() != shapes.size()))
        fail("scene layout");
    // Ordinals and extraction walk the scene depth first. A cliff can keep its roots in
    // a plain child node. Every target still needs its exact name at that ordinal.
    if (opts.landscapeAlternates)
    {
        std::vector<NiShape *> ordered;
        std::unordered_set<uint32_t> seen;
        const auto walk = [&](const auto &self, NiNode *node, unsigned depth) -> void {
            if (depth > 16 || dynamic_cast<NiSwitchNode *>(node) || !node->controllerRef.IsEmpty())
                fail("switched or animated node");
            for (uint32_t i = 0; i < node->childRefs.GetSize(); ++i)
            {
                const auto id = node->childRefs.GetBlockRef(i);
                auto *child = file.GetHeader().GetBlock<NiAVObject>(id);
                if (!child) continue;
                if (!seen.insert(id).second) fail("shared node");
                if (auto *shape = dynamic_cast<NiShape *>(child)) ordered.push_back(shape);
                else if (auto *group = dynamic_cast<NiNode *>(child)) self(self, group, depth + 1);
            }
        };
        walk(walk, root, 0);
        if (ordered.size() != shapes.size()) fail("scene layout");
        shapes = std::move(ordered);
    }
    // Otherwise file and child order must agree before filtering. The default city contract
    // requires every shape. Some landscape NIFs include blended decals in MODS
    // even though the ordinary extractor drops those shapes from the asset.
    std::array<RawSubmeshInput *, 256> retained{};
    std::unordered_set<std::string> names;
    size_t next = 0;
    for (size_t i = 0; i < shapes.size(); ++i)
    {
        auto *s = shapes[i];
        const auto &name = s->name.get();
        if (!opts.landscapeAlternates && root->childRefs.GetBlockRef(uint32_t(i)) != file.GetBlockID(s))
            fail("shape order");
        // A landscape target is found by its ordinal, and both lists are walked in
        // step, so a repeated name elsewhere in the file is not ambiguous.
        if (!names.insert(lowercase(name)).second && !opts.landscapeAlternates)
            fail("repeated name");
        if (s->HasSkinInstance() || s->IsSkinned() || !s->controllerRef.IsEmpty() ||
            dynamic_cast<BSDynamicTriShape *>(s))
            fail("skinned or animated shape");
        if (opts.landscapeAlternates)
        {
            const auto *alpha = file.GetAlphaProperty(s);
            const bool blendOnly = alpha && (alpha->flags & 1u) && !(alpha->flags & (1u << 9));
            if ((opts.skipHidden && (s->flags & 1u)) || (opts.skipAlphaBlendedOnly && blendOnly) ||
                nativeSurface(file, s))
                continue;
        }
        if (next == raw.size() || name != raw[next].name)
            fail("retained shapes");
        retained[i] = &raw[next++];
    }
    if (next != raw.size())
        fail("retained shapes");
    uint32_t previous = 0;
    bool first = true, applied = false;
    for (const auto &swap : swaps)
    {
        if ((!first && swap.index <= previous) || swap.index >= shapes.size() || swap.shape.empty() ||
            swap.shape != shapes[swap.index]->name.get() || swap.diffuse.empty() || swap.normal.empty() ||
            swap.environment.empty() != swap.mask.empty())
            fail("shape name or ordinal");
        first = false;
        previous = swap.index;
        auto *target = retained[swap.index];
        if (!target) continue;
        auto *shape = shapes[swap.index];
        auto *shader = dynamic_cast<BSLightingShaderProperty *>(file.GetShader(shape));
        const bool env = !swap.environment.empty();
        // Texture-set records and BSShaderTextureSet slots have different order.
        // Restrict the recipe to opaque, tangent-space lighting with no CLUT,
        // displacement, palette, glow or animated shader parameters.
        uint32_t allow1 = SLSF1_SPECULAR | SLSF1_RECEIVE_SHADOWS | SLSF1_CAST_SHADOWS |
            SLSF1_OWN_EMIT | SLSF1_REMAPPABLE_TEXTURES | SLSF1_ENVIRONMENT_MAPPING | SLSF1_ZBUFFER_TEST;
        // Opaque landscape shapes may retain vertex alpha without an alpha property.
        // The vertex stream, material flags and coverage are unchanged by a TXST.
        // Parallax rock is the norm in modern texture packs. Its height map is never
        // cooked, so a new diffuse and normal are the whole swap here.
        if (opts.landscapeAlternates) allow1 |= SLSF1_VERTEX_ALPHA | SLSF1_PARALLAX;
        // Tested skirts keep their threshold and vertex alpha. Decal and fade bits
        // only order draws. Untested blends stay unsupported.
        const auto *alpha = file.GetAlphaProperty(shape);
        const bool cutout = opts.landscapeAlternates && alpha && (alpha->flags & (1u << 9));
        if (cutout) allow1 |= SLSF1_DECAL | SLSF1_DYNAMIC_DECAL;
        const uint32_t allow2 = SLSF2_ZBUFFER_WRITE | SLSF2_VERTEX_COLORS | SLSF2_ENVMAP_LIGHT_FADE |
            SLSF2_DOUBLE_SIDED | (opts.landscapeAlternates ? SLSF2_NO_FADE : 0u);
        const uint32_t type = shader ? uint32_t(shader->GetShaderType()) : uint32_t(BSLSP_DEFAULT);
        const bool plain = type == BSLSP_DEFAULT || (opts.landscapeAlternates && type == BSLSP_PARALLAX);
        if (!shader || !shape->HasUVs() || (alpha && !cutout) || !shader->controllerRef.IsEmpty() ||
            shader->alpha != 1.f || !(env ? type == BSLSP_ENVMAP : plain) ||
            (shader->shaderFlags1 & ~allow1) || (shader->shaderFlags2 & ~allow2) ||
            (opts.landscapeAlternates && (!(shader->shaderFlags1 & SLSF1_ZBUFFER_TEST) ||
                                          (!cutout && !(shader->shaderFlags2 & SLSF2_ZBUFFER_WRITE)))) ||
            bool(shader->shaderFlags1 & SLSF1_ENVIRONMENT_MAPPING) != env ||
            shader->emissiveColor.x != 0 || shader->emissiveColor.y != 0 || shader->emissiveColor.z != 0)
            fail("shader");
        auto &m = target->material;
        m.diffusePath = swap.diffuse;
        m.normalPath = swap.normal;
        m.maskOrGlowPath = swap.mask;
        m.envMapPath = swap.environment;
        applied = true;
    }
    if (!applied) fail("only dropped shapes");
}

struct LocalSpin
{
    Vector3 axis{};
    float omega{};
    float phase{};
};

std::optional<LocalSpin> analyzeTransformSpin(const NiKeyframeData *data, float frequency, float phase)
{
    if (!data)
        return std::nullopt;
    constexpr float kTwoPi = 6.28318530717958647692f;
    const float freq = (std::isfinite(frequency) && frequency > 0.f) ? frequency : 1.f;
    const float ph = std::isfinite(phase) ? phase : 0.f;

    // Reject sliding / translating or pulsing / scaling animations.
    if (data->translations.GetNumKeys() >= 2)
    {
        const Vector3 p0 = data->translations.GetKey(0).value;
        for (uint32_t i = 1; i < data->translations.GetNumKeys(); ++i)
        {
            const Vector3 d = data->translations.GetKey(i).value - p0;
            if (d.x * d.x + d.y * d.y + d.z * d.z > 1.0f)
                return std::nullopt;
        }
    }
    if (data->scales.GetNumKeys() >= 2)
    {
        const float s0 = data->scales.GetKey(0).value;
        for (uint32_t i = 1; i < data->scales.GetNumKeys(); ++i)
        {
            if (std::abs(data->scales.GetKey(i).value - s0) > 0.05f)
                return std::nullopt;
        }
    }

    if (data->rotationType == XYZ_ROTATION_KEY)
    {
        const NiAnimationKeyGroup<float> *groups[3] = {&data->xRotations, &data->yRotations, &data->zRotations};
        int spinAxis = -1;
        float spinDelta = 0.f;
        float spinDt = 0.f;
        float staticAngles[3] = {0.f, 0.f, 0.f};
        for (int a = 0; a < 3; ++a)
        {
            const auto *g = groups[a];
            const uint32_t n = g->GetNumKeys();
            if (n == 0)
                continue;
            const float first = g->GetKey(0).value;
            staticAngles[a] = std::isfinite(first) ? first : 0.f;
            if (n < 2)
                continue;
            float lo = first, hi = first;
            for (uint32_t i = 0; i < n; ++i)
            {
                const float v = g->GetKey(i).value;
                if (!std::isfinite(v))
                    return std::nullopt;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            if (hi - lo <= 0.05f)
                continue;
            if (spinAxis >= 0)
                return std::nullopt; // Multi-axis rotation (wobble/tumbling), not a pure rigid spin.
            const float t0 = g->GetKey(0).time;
            const float t1 = g->GetKey(n - 1).time;
            const float delta = g->GetKey(n - 1).value - first;
            if (!std::isfinite(t0) || !std::isfinite(t1) || t1 - t0 <= 0.05f || std::abs(delta) < 0.5f)
                return std::nullopt;
            for (uint32_t i = 0; i + 1 < n; ++i)
            {
                const float step = g->GetKey(i + 1).value - g->GetKey(i).value;
                if (step * delta < -1e-3f)
                    return std::nullopt; // Non-monotonic (e.g. pendulum sway).
            }
            spinAxis = a;
            spinDelta = delta;
            spinDt = t1 - t0;
        }
        if (spinAxis < 0)
            return std::nullopt;
        const float revs = std::round(std::abs(spinDelta) / kTwoPi);
        if (revs < 1.0f || std::abs(std::abs(spinDelta) - revs * kTwoPi) > 0.25f)
            return std::nullopt;
        const float omega = (spinDelta / spinDt) * freq;
        if (!std::isfinite(omega) || std::abs(omega) < 0.02f || std::abs(omega) > 50.0f)
            return std::nullopt;
        Vector3 ax{spinAxis == 0 ? 1.f : 0.f, spinAxis == 1 ? 1.f : 0.f, spinAxis == 2 ? 1.f : 0.f};
        // Gamebryo XYZ_ROTATION_KEY composes R = Rz(z) * Ry(y) * Rx(x) (right-handed column-vector matrices).
        // Verify: R(t) = R_outer * R_spin(t) * R_inner = [R_outer * R_spin(dt) * R_outer^T] * R(0),
        // so the parent-space spin axis is R_outer * localAxis.
        auto rotY = [](Vector3 v, float a) -> Vector3 {
            const float c = std::cos(a), s = std::sin(a);
            return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
        };
        auto rotZ = [](Vector3 v, float a) -> Vector3 {
            const float c = std::cos(a), s = std::sin(a);
            return {c * v.x - s * v.y, s * v.x + c * v.y, v.z};
        };
        if (spinAxis == 0 && std::abs(staticAngles[1]) > 1e-4f)
            ax = rotY(ax, staticAngles[1]);
        if (spinAxis <= 1 && std::abs(staticAngles[2]) > 1e-4f)
            ax = rotZ(ax, staticAngles[2]);
        ax.Normalize();
        return LocalSpin{ax, omega, ph};
    }

    if (data->rotationType == LINEAR_KEY || data->rotationType == QUADRATIC_KEY || data->rotationType == TBC_KEY)
    {
        const auto &keys = data->quaternionKeys;
        if (keys.size() < 3)
            return std::nullopt;
        const float t0 = keys.front().time;
        const float t1 = keys.back().time;
        if (!std::isfinite(t0) || !std::isfinite(t1) || t1 - t0 <= 0.05f)
            return std::nullopt;
        auto normQ = [](Quaternion q) -> std::optional<Quaternion> {
            const float l2 = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
            if (!std::isfinite(l2) || l2 < 1e-8f)
                return std::nullopt;
            const float inv = 1.f / std::sqrt(l2);
            return Quaternion(q.w * inv, q.x * inv, q.y * inv, q.z * inv);
        };
        bool haveAxis = false;
        Vector3 refAxis{};
        float totalAngle = 0.f;
        for (size_t i = 0; i + 1 < keys.size(); ++i)
        {
            const auto q1 = normQ(keys[i].value);
            const auto q2 = normQ(keys[i + 1].value);
            if (!q1 || !q2)
                return std::nullopt;
            // Parent-frame delta rotation dq = q2 * conj(q1).
            float w = q2->w * q1->w + q2->x * q1->x + q2->y * q1->y + q2->z * q1->z;
            float x = q1->w * q2->x - q2->w * q1->x - q2->y * q1->z + q2->z * q1->y;
            float y = q1->w * q2->y - q2->w * q1->y - q2->z * q1->x + q2->x * q1->z;
            float z = q1->w * q2->z - q2->w * q1->z - q2->x * q1->y + q2->y * q1->x;
            if (w < -1e-4f)
            {
                w = -w; x = -x; y = -y; z = -z;
            }
            const float vlen = std::sqrt(x * x + y * y + z * z);
            const float dtheta = 2.f * std::atan2(vlen, std::clamp(w, 0.f, 1.f));
            if (dtheta < 1e-4f)
                continue;
            Vector3 ax{x / vlen, y / vlen, z / vlen};
            if (haveAxis)
            {
                if (w <= 1e-4f && ax.dot(refAxis) < 0.f)
                    ax = {-ax.x, -ax.y, -ax.z};
                if (ax.dot(refAxis) < 0.96f)
                    return std::nullopt;
            }
            else
            {
                refAxis = ax;
                haveAxis = true;
            }
            totalAngle += dtheta;
        }
        if (!haveAxis)
            return std::nullopt;
        const float revs = std::round(totalAngle / kTwoPi);
        if (revs < 1.0f || std::abs(totalAngle - revs * kTwoPi) > 0.25f)
            return std::nullopt;
        const float omega = (totalAngle / (t1 - t0)) * freq;
        if (!std::isfinite(omega) || std::abs(omega) < 0.02f || std::abs(omega) > 50.0f)
            return std::nullopt;
        return LocalSpin{refAxis, omega, ph};
    }
    return std::nullopt;
}

std::unordered_map<NiAVObject *, LocalSpin> collectRigidSpins(NifFile &file)
{
    std::unordered_map<NiAVObject *, LocalSpin> spins;
    auto &header = file.GetHeader();
    const uint32_t numBlocks = header.GetNumBlocks();
    std::unordered_map<std::string, NiAVObject *> byName;
    for (uint32_t id = 0; id < numBlocks; ++id)
    {
        if (auto *obj = header.GetBlock<NiAVObject>(id))
        {
            const std::string nm = obj->name.get();
            if (!nm.empty())
                byName.try_emplace(lowercase(nm), obj);
        }
    }

    for (uint32_t id = 0; id < numBlocks; ++id)
    {
        auto *obj = header.GetBlock<NiAVObject>(id);
        if (!obj || obj->controllerRef.IsEmpty())
            continue;
        std::unordered_set<uint32_t> seenCtrl;
        uint32_t cid = obj->controllerRef.index;
        while (cid != NIF_NPOS && seenCtrl.insert(cid).second)
        {
            auto *ctrl = header.GetBlock<NiTimeController>(cid);
            if (!ctrl)
                break;
            if (auto *kf = dynamic_cast<NiKeyframeController *>(ctrl))
            {
                const uint32_t cycleBits = (kf->flags >> 1u) & 3u;
                if (cycleBits == 0u) // CYCLE_LOOP
                {
                    auto *interp = header.GetBlock<NiTransformInterpolator>(kf->interpolatorRef.index);
                    const NiKeyframeData *data = interp
                        ? header.GetBlock<NiKeyframeData>(interp->dataRef)
                        : header.GetBlock<NiKeyframeData>(kf->dataRef);
                    if (auto spin = analyzeTransformSpin(data, kf->frequency, kf->phase))
                        spins.try_emplace(obj, *spin);
                }
            }
            else if (auto *mgr = dynamic_cast<NiControllerManager *>(ctrl))
            {
                std::vector<NiControllerSequence *> seqs;
                for (const auto &sref : mgr->controllerSequenceRefs)
                    if (auto *seq = header.GetBlock<NiControllerSequence>(sref))
                        seqs.push_back(seq);
                // Only animate single-sequence ambient loops (windmills, waterwheels); skip multi-state doors/traps.
                if (seqs.size() == 1 && seqs[0]->cycleType == CYCLE_LOOP)
                {
                    auto *seq = seqs[0];
                    for (const auto &link : seq->controlledBlocks)
                    {
                        const std::string targetName = lowercase(link.nodeName.get());
                        const auto it = byName.find(targetName);
                        if (it == byName.end())
                            continue;
                        auto *interp = header.GetBlock<NiTransformInterpolator>(link.interpolatorRef.index);
                        if (!interp)
                            continue;
                        auto *data = header.GetBlock<NiKeyframeData>(interp->dataRef);
                        if (auto spin = analyzeTransformSpin(data, seq->frequency, seq->phase))
                            spins.try_emplace(it->second, *spin);
                    }
                }
            }
            cid = ctrl->nextControllerRef.index;
        }
    }
    return spins;
}

void visit(nifly::NifFile &file, NiAVObject *object, const MatTransform &parent, const snan::NifLoadOptions &opts,
           std::unordered_set<NiAVObject *> &ancestors, std::vector<RawSubmeshInput> &result,
           const std::unordered_map<NiAVObject *, LocalSpin> *nodeSpins, const snan::RigidSpin &inheritedSpin,
           std::vector<snan::RigidSpin> *outSpins, bool isRoot = false)
{
    if (opts.requireRigidShell && (!object->controllerRef.IsEmpty() || dynamic_cast<NiSwitchNode *>(object)))
        throw std::runtime_error("Controlled or selectable shell");
    if (opts.skipHidden && (object->flags & 1))
        return;
    auto name = lowercase(object->name.get());
    if (opts.skipEditorMarkers && (name.contains("editormarker") || name.contains("editor marker")))
        return;
    if (opts.skipCollision &&
        (name.starts_with("bhk") || name.starts_with("collision") || dynamic_cast<RootCollisionNode *>(object)))
        return;
    // Skyrim overwrites the root NiNode/BSFadeNode's local transform with the placing REFR's
    // position, rotation, and scale, discarding any authoring transform left on the root node.
    auto world = (isRoot && dynamic_cast<NiNode *>(object)) ? parent : parent.ComposeTransforms(object->transform);
    snan::RigidSpin currentSpin = inheritedSpin;
    if (!currentSpin.Active() && nodeSpins)
    {
        if (const auto it = nodeSpins->find(object); it != nodeSpins->end())
        {
            Vector3 ax = parent.ApplyTransformToDir(it->second.axis);
            const float len = std::sqrt(ax.x * ax.x + ax.y * ax.y + ax.z * ax.z);
            if (std::isfinite(len) && len > 1e-5f)
            {
                ax = ax * (1.f / len);
                const float handed = ((parent.rotation.Determinant() < 0.f) != (parent.scale < 0.f)) ? -1.f : 1.f;
                const Vector3 pivot = (isRoot && dynamic_cast<NiNode *>(object)) ? Vector3{} : world.translation;
                currentSpin = {{pivot.x, pivot.y, pivot.z}, {ax.x, ax.y, ax.z}, it->second.omega * handed,
                               it->second.phase};
            }
        }
    }
    if (auto shape = dynamic_cast<NiShape *>(object))
    {
        if (opts.requireRigidShell)
        {
            auto *shader = dynamic_cast<BSLightingShaderProperty *>(file.GetShader(shape));
            auto *alpha = file.GetAlphaProperty(shape);
            if (shape->HasSkinInstance() || shape->IsSkinned() || dynamic_cast<BSDynamicTriShape *>(shape) ||
                !shape->HasUVs() || !shader || !shader->controllerRef.IsEmpty() || shader->alpha != 1.f ||
                (alpha && !alpha->controllerRef.IsEmpty()))
                throw std::runtime_error("Animated or unsupported shell material");
        }
        if (!opts.skipSkinned || !(shape->HasSkinInstance() || shape->IsSkinned()))
        {
            const size_t before = result.size();
            extract(file, shape, world, opts, ancestors, result);
            if (outSpins && result.size() > before)
                outSpins->push_back(currentSpin);
        }
    }
    else if (auto node = dynamic_cast<NiNode *>(object))
    {
        if (!ancestors.insert(node).second)
            throw std::runtime_error("Cycle in NIF scene graph");
        if (auto selector = dynamic_cast<NiSwitchNode *>(node))
        {
            // Bake the authored switch state. A distance LOD starts with its finest child.
            unsigned index = dynamic_cast<NiLODNode *>(selector) ? 0 : selector->index;
            if (index < node->childRefs.GetSize())
                if (auto child = file.GetHeader().GetBlock<NiAVObject>(node->childRefs.GetBlockRef(index)))
                    visit(file, child, world, opts, ancestors, result, nodeSpins, currentSpin, outSpins);
        }
        else
        {
            for (auto &ref : node->childRefs)
                if (auto child = file.GetHeader().GetBlock(ref))
                    visit(file, child, world, opts, ancestors, result, nodeSpins, currentSpin, outSpins);
        }
        ancestors.erase(node);
    }
}
} // namespace

bool NifHasTransformAnimationData(std::span<const std::uint8_t> bytes) noexcept
{
    const size_t scanLen = std::min<size_t>(bytes.size(), 16384u);
    const std::string_view head(reinterpret_cast<const char *>(bytes.data()), scanLen);
    return head.find("NiTransformData") != std::string_view::npos ||
           head.find("NiKeyframeData") != std::string_view::npos;
}

bool LoadNif(const std::filesystem::path &path, const snan::NifLoadOptions &opts,
             std::vector<RawSubmeshInput> &outSubmeshes, uint64_t &outSourceHash, std::string *outError)
{
    try
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        auto size = in.tellg();
        if (size <= 0)
            throw std::runtime_error("Cannot read NIF");
        std::vector<uint8_t> bytes(static_cast<size_t>(size));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), size))
            throw std::runtime_error("Incomplete NIF read");
        return LoadNifFromMemory(bytes, path.string(), opts, outSubmeshes, outSourceHash, outError);
    }
    catch (const std::exception &e)
    {
        if (outError)
            *outError = path.string() + ": " + e.what();
        return false;
    }
}

static void decodeNif(std::span<const uint8_t> bytes, const NifLoadOptions &opts, nifly::NifFile &file,
                      std::vector<RawSubmeshInput> &result, std::vector<RigidSpin> &spins)
{
    if (bytes.empty())
        throw std::runtime_error("Cannot read NIF");
    std::ispanstream stream{std::span<const char>(reinterpret_cast<const char*>(bytes.data()), bytes.size())};
    auto status = file.Load(stream);
    if (status != 0 || !stream)
        throw std::runtime_error("NIF parse failed (status " + std::to_string(status) + ")");
    std::unordered_set<nifly::NiAVObject *> ancestors;
    auto &header = file.GetHeader();
    std::unordered_map<nifly::NiAVObject *, LocalSpin> nodeSpins;
    if (opts.outSubmeshSpins && NifHasTransformAnimationData(bytes))
        nodeSpins = collectRigidSpins(file);
    nifly::MatTransform identity;
    identity.Clear();
    auto roots = header.GetRootBlockIds();
    if (roots.empty())
        roots.push_back(0);
    for (auto id : roots)
        if (auto object = header.GetBlock<nifly::NiAVObject>(id))
            visit(file, object, identity, opts, ancestors, result,
                  nodeSpins.empty() ? nullptr : &nodeSpins, RigidSpin{},
                  opts.outSubmeshSpins ? &spins : nullptr, true);
    if (result.empty())
        throw std::runtime_error("No visible supported triangles");
    if (opts.requireRigidShell && (roots.size() != 1 || !file.GetRootNode() ||
        result.size() > 256 || result.size() != file.GetShapes().size()))
        throw std::runtime_error("Incomplete or ambiguous shell");
}

uint64_t InspectLandscapeVariants(std::span<const uint8_t> bytes, std::span<LandscapeVariant> variants)
{
    nifly::NifFile file;
    std::vector<RawSubmeshInput> original;
    std::vector<RigidSpin> spins;
    try
    {
        decodeNif(bytes, {}, file, original, spins);
        if (original.size() > 256)
            throw std::runtime_error("Unsupported static MODS swap or shape mismatch: scene layout");
    }
    catch (const std::exception &e)
    {
        for (auto &v : variants)
        {
            v.shapes.clear();
            v.error = e.what();
        }
        return 0;
    }
    // Layout and shader checks are per substitution. A partial failure in one
    // variant must not leave any substituted material in the next one.
    for (auto &v : variants)
    {
        v.shapes.clear();
        v.error.clear();
        try
        {
            v.shapes.reserve(original.size());
            for (const auto &sub : original)
                v.shapes.push_back({.material = sub.material, .name = sub.name});
            applyAlternateTextures(file, {.alternateTextures = v.textures, .landscapeAlternates = true}, v.shapes);
        }
        catch (const std::exception &e)
        {
            v.shapes.clear();
            v.error = e.what();
        }
    }
    return ComputeFnv1a64(bytes.data(), bytes.size());
}

static bool loadNif(std::span<const std::uint8_t> bytes, std::string_view debugName, const NifLoadOptions &opts,
                    std::vector<RawSubmeshInput> &outSubmeshes, uint64_t *outSourceHash, std::string *outError)
{
    try
    {
        nifly::NifFile file;
        std::vector<RawSubmeshInput> result;
        std::vector<RigidSpin> spins;
        decodeNif(bytes, opts, file, result, spins);
        if (!opts.alternateTextures.empty())
            applyAlternateTextures(file, opts, result);
        if (outSourceHash)
            *outSourceHash = ComputeFnv1a64(bytes.data(), bytes.size());
        outSubmeshes = std::move(result);
        if (opts.outSubmeshSpins)
            *opts.outSubmeshSpins = std::move(spins);
        return true;
    }
    catch (const std::exception &e)
    {
        if (outError)
            *outError = std::string(debugName) + ": " + e.what();
        return false;
    }
}

bool LoadNifFromMemory(std::span<const std::uint8_t> bytes, std::string_view debugName, const NifLoadOptions &opts,
                       std::vector<RawSubmeshInput> &outSubmeshes, uint64_t &outSourceHash, std::string *outError)
{
    return loadNif(bytes, debugName, opts, outSubmeshes, &outSourceHash, outError);
}

bool LoadNifFromMemory(std::span<const std::uint8_t> bytes, std::string_view debugName, const NifLoadOptions &opts,
                       std::vector<RawSubmeshInput> &outSubmeshes, std::string *outError)
{
    return loadNif(bytes, debugName, opts, outSubmeshes, nullptr, outError);
}
} // namespace snan
