#include "PCH.h"
#include "ActiveCellWhitelist.h"
#include "ObjectHandoff.h"
#include "RuntimeBackend.h"
#include "SessionDiagnostics.h"
#include "core/SnanFormat.h"
#include "viewer/SceneBuilder.h"
#include <RE/B/BSFadeNode.h>
#include <RE/B/bhkNiCollisionObject.h>
#include <RE/B/bhkRigidBody.h>
#include <RE/H/hkpRigidBody.h>
#include <RE/M/Main.h>
#include <RE/S/SceneGraph.h>
#include <RE/T/TESObjectSTAT.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace snan::skse::whitelist {
namespace {

constexpr std::uint32_t kBaseDisallowedCookedMaterialFlags =
    kMaterialFlagAlphaTest | kMaterialFlagFoliage | viewer::kMissingDiffuse;

bool IsPermanentlyExcludedRef(RE::TESObjectREFR& ref) {
    const auto* base = ref.GetBaseObject();
    return !base || !IsStaticPlacement(ref.GetFormType(), base->GetFormType(), ref.IsDynamicForm()) ||
           ref.IsDeleted() || ref.IsDestroyed() || ref.IsMarkedForDeletion() ||
           ref.extraList.HasType(RE::ExtraDataType::kEnableStateParent) ||
           ref.extraList.HasType(RE::ExtraDataType::kRefrPath) ||
           ref.extraList.HasType(RE::ExtraDataType::kAnimGraphManager) ||
           ref.extraList.HasType(RE::ExtraDataType::kAttachRef);
}

bool InExteriorScene(RE::NiAVObject* root) {
    return HasVisibleScenePath(
        static_cast<const RE::NiAVObject*>(root),
        static_cast<const RE::NiAVObject*>(RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0]),
        static_cast<const RE::NiAVObject*>(RE::Main::WorldRootNode()),
        [](const RE::NiAVObject& node) { return node.GetAppCulled(); });
}

using FadeMap = std::unordered_map<std::uint32_t, FadeStability>;

bool FadeReady(RE::NiAVObject& root, std::uint32_t form, FadeMap* history, std::uint64_t frame,
               std::span<const std::uintptr_t> shapes) {
    auto* node = root.AsFadeNode();
    const float fade = node ? node->GetRuntimeData().currentFade : 1.f;
    if (fade >= .99f && fade <= 1.f) {
        if (history) history->erase(form);
        return true;
    }
    return history && (*history)[form].Ready(reinterpret_cast<std::uintptr_t>(&root), fade, frame, shapes);
}

std::vector<std::uintptr_t> ShapeAddresses(std::span<RE::BSGeometry* const> shapes) {
    std::vector<std::uintptr_t> addresses;
    addresses.reserve(shapes.size());
    for (auto* shape : shapes) addresses.push_back(reinterpret_cast<std::uintptr_t>(shape));
    std::sort(addresses.begin(), addresses.end());
    addresses.erase(std::unique(addresses.begin(), addresses.end()), addresses.end());
    return addresses;
}

bool NodeHasDynamicBehavior(RE::NiAVObject& node) {
    if (node.GetControllers() != nullptr || node.AsSwitchNode() != nullptr) {
        return true;
    }
    if (node.collisionObject) {
        auto* collision = node.collisionObject->AsBhkNiCollisionObject();
        auto* body = collision && collision->body ? collision->body->AsBhkRigidBody() : nullptr;
        auto* rigid = body ? body->GetRigidBody() : nullptr;
        if (rigid) {
            const auto mt = rigid->motion.type.get();
            if (mt != RE::hkpMotion::MotionType::kFixed && mt != RE::hkpMotion::MotionType::kInvalid) {
                return true;
            }
        }
    }
    return false;
}

ShapeEligibilityFlags InspectTriShape(RE::BSGeometry& geom, bool rigidAncestry) {
    using Flag = RE::BSShaderProperty::EShaderPropertyFlag;
    using Feature = RE::BSShaderMaterial::Feature;
    ShapeEligibilityFlags out{};

    const auto& data = geom.GetGeometryRuntimeData();
    const auto* lightingProp = netimmerse_cast<RE::BSLightingShaderProperty*>(data.shaderProperty.get());
    const auto* prop = static_cast<const RE::BSShaderProperty*>(lightingProp);

    const bool triShape = !geom.AsDynamicTriShape() &&
                          geom.GetType().get() == RE::BSGeometry::Type::kTriShape;
    const bool animatedProp = (prop && prop->GetControllers() != nullptr) ||
                              (data.alphaProperty && data.alphaProperty->GetControllers() != nullptr);
    out.rigid = rigidAncestry && triShape && !animatedProp;

    out.skinned = data.skinInstance || (prop && prop->flags.any(Flag::kSkinned));
    out.alphaBlend = data.alphaProperty && data.alphaProperty->GetAlphaBlending();
    out.alphaTest = data.alphaProperty && data.alphaProperty->GetAlphaTesting();
    out.decal = prop && prop->flags.any(Flag::kDecal, Flag::kDynamicDecal);
    out.twoSided = prop && prop->flags.any(Flag::kTwoSided);

    const bool badShaderFlags = !lightingProp || !prop->material ||
        prop->material->GetType() == RE::BSShaderMaterial::Type::kWater ||
        prop->flags.any(Flag::kTreeAnim, Flag::kBillboard, Flag::kRefraction, Flag::kTempRefraction,
                        Flag::kRefractionFalloff, Flag::kLODObjects, Flag::kHDLODObjects, Flag::kLODLandscape,
                        Flag::kMultiTextureLandscape);
    out.nonLightingOrLod = badShaderFlags;

    const auto feature = (prop && prop->material) ? prop->material->GetFeature() : Feature::kNone;
    out.parallax = feature == Feature::kParallax || feature == Feature::kParallaxOcc ||
                   feature == Feature::kMultilayerParallax ||
                   (prop && prop->flags.any(Flag::kParallax, Flag::kParallaxOcclusion, Flag::kMultiLayerParallax));
    // SLSF2_UNUSED01 (kMenuScreen) is repurposed by Community Shaders True PBR.
    out.truePbr = prop && prop->flags.any(Flag::kMenuScreen);
    out.vertexAlpha = prop && prop->flags.any(Flag::kVertexAlpha);
    out.projectedSnow = prop && prop->flags.any(Flag::kProjectedUV, Flag::kSnow, Flag::kMultiIndexSnow);
    out.envMap = feature == Feature::kEnvironmentMap || (prop && prop->flags.any(Flag::kEnvMap));

    const bool activeOwnEmit = prop && prop->flags.any(Flag::kOwnEmit) && lightingProp &&
                               lightingProp->emissiveMult > 0.001f && lightingProp->emissiveColor &&
                               (lightingProp->emissiveColor->red > 0.001f ||
                                lightingProp->emissiveColor->green > 0.001f ||
                                lightingProp->emissiveColor->blue > 0.001f);
    out.glowOrActiveEmit = (prop && prop->flags.any(Flag::kGlowMap)) || activeOwnEmit;
    return out;
}

enum class ShapeCollectResult : std::uint8_t {
    Ok = 0,
    TemporarilyCulled,
    Ineligible,
};

// Strict whole-reference tree walk: distinguishes transient app-culled subtrees (recoverable on a future
// validity pass) from permanent dynamic/shader/material incompatibility.
ShapeCollectResult CollectRigidOpaqueShapes(RE::NiAVObject& obj, bool allowEnvMap, bool allowTwoSided,
                                            std::vector<RE::BSGeometry*>& outShapes, unsigned depth = 0u) {
    if (depth >= 64u) return ShapeCollectResult::Ineligible;
    if (obj.GetAppCulled()) return ShapeCollectResult::TemporarilyCulled;
    if (NodeHasDynamicBehavior(obj)) return ShapeCollectResult::Ineligible;

    if (auto* geom = obj.AsGeometry()) {
        const auto flags = InspectTriShape(*geom, true);
        if (!ShapeEligible(flags, allowEnvMap, allowTwoSided)) return ShapeCollectResult::Ineligible;
        outShapes.push_back(geom);
        return ShapeCollectResult::Ok;
    }

    bool sawCulled = false;
    if (auto* node = obj.AsNode()) {
        for (const auto& child : node->GetChildren()) {
            if (!child) continue;
            const auto r = CollectRigidOpaqueShapes(*child, allowEnvMap, allowTwoSided, outShapes, depth + 1u);
            if (r == ShapeCollectResult::Ineligible) return ShapeCollectResult::Ineligible;
            if (r == ShapeCollectResult::TemporarilyCulled) sawCulled = true;
        }
    }
    return sawCulled ? ShapeCollectResult::TemporarilyCulled : ShapeCollectResult::Ok;
}

// Deadlock-free form lookup that pins TESObjectREFR while holding the forms read lock
// and releases the guard before any 3D/scene inspection. Never retained across frames.
RE::NiPointer<RE::TESObjectREFR> PinReference(RE::FormID id) {
    auto [map, lock] = RE::TESForm::GetAllForms();
    const diagnostics::LockScope breadcrumb("wl-forms");
    return diagnostics::PinUnderLock<RE::BSReadLockGuard>(lock.get(), [&]() -> RE::TESForm* {
        if (!map) return nullptr;
        const auto found = map->find(id);
        return found == map->end() ? nullptr : found->second;
    }, [](RE::TESForm* form) {
        return RE::NiPointer<RE::TESObjectREFR>(form ? form->As<RE::TESObjectREFR>() : nullptr);
    });
}

using PinMap = std::unordered_map<std::uintptr_t, RE::NiPointer<RE::BSGeometry>>;

RefEvalOutcome EvaluateReference(RE::TESObjectREFR& ref, const IRuntimeNaniteBackend& backend,
                                 const Options& opts, std::span<const std::uint32_t> excludedFormIds,
                                 FadeMap* history, std::uint64_t frame,
                                 std::vector<RE::BSGeometry*>& refShapes,
                                 PinMap* pinMap) {
    RefEvalOutcome out{};
    out.permanentlyDeleted = ref.IsDeleted() || ref.IsDestroyed() || ref.IsMarkedForDeletion();
    if (IsPermanentlyExcludedRef(ref)) {
        out.status = RefEvalStatus::RejectedExcluded;
        return out;
    }

    const std::uint32_t formId = ref.GetFormID();
    if (!formId) {
        out.status = RefEvalStatus::RejectedExcluded;
        return out;
    }
    if (!excludedFormIds.empty() &&
        std::binary_search(excludedFormIds.begin(), excludedFormIds.end(), formId)) {
        out.status = RefEvalStatus::RejectedExcluded;
        return out;
    }

    auto* base = ref.GetBaseObject();
    if (!base || !base->Is(RE::FormType::Static)) {
        out.status = RefEvalStatus::RejectedExcluded;
        return out;
    }
    auto* stat = base->As<RE::TESObjectSTAT>();
    if (!stat || stat->numAlternateTextures != 0) {
        out.status = RefEvalStatus::RejectedExcluded;
        return out;
    }

    const char* rawModel = stat->GetModel();
    if (!rawModel || !*rawModel) {
        out.status = RefEvalStatus::RejectedExcluded;
        return out;
    }
    const std::string_view modelView(rawModel);
    if (!ModelEligibleForScope(modelView, opts.scope)) {
        out.status = RefEvalStatus::RejectedExcluded;
        return out;
    }

    if (ref.IsDisabled()) {
        out.status = history ? RefEvalStatus::PendingNo3d : RefEvalStatus::RejectedExcluded;
        return out;
    }

    const auto cat = whitelist_census::ClassifyStaticCategory(modelView);
    RE::NiPointer<RE::NiAVObject> root(ref.Get3D());
    if (!InExteriorScene(root.get())) {
        out.status = RefEvalStatus::PendingNo3d;
        return out;
    }

    const bool allowTwoSidedRef = opts.allowTwoSided && CategoryAllowsTwoSided(cat);
    const std::uint32_t disallowedCooked =
        kBaseDisallowedCookedMaterialFlags | (allowTwoSidedRef ? 0u : kMaterialFlagDoubleSided);

    const auto pos = ref.GetPosition();
    const auto rot = ref.GetAngle();
    const float scale = ref.GetScale();
    const auto cooked = backend.QueryCookedPlacement(
        formId, stat->GetFormID(), {pos.x, pos.y, pos.z}, {rot.x, rot.y, rot.z}, scale);
    if (!CookedPlacementEligible(cooked, disallowedCooked)) {
        out.status = history ? CookedRejection(cooked.status) : RefEvalStatus::RejectedCooked;
        return out;
    }

    // Require EVERY cooked submesh of the reference to be double-sided (materialFlagsAnd) before
    // admitting live two-sided shapes, so mixed single/double-sided meshes fail closed cleanly.
    const bool cookedAllowsTwoSided =
        allowTwoSidedRef && ((cooked.materialFlagsAnd & kMaterialFlagDoubleSided) != 0u);
    refShapes.clear();
    const auto collectRes = CollectRigidOpaqueShapes(*root, opts.allowEnvMap, cookedAllowsTwoSided, refShapes);
    if (collectRes == ShapeCollectResult::TemporarilyCulled) {
        out.status = RefEvalStatus::PendingNo3d;
        return out;
    }
    if (collectRes != ShapeCollectResult::Ok || refShapes.empty()) {
        out.status = RefEvalStatus::RejectedShape;
        return out;
    }
    auto addresses = ShapeAddresses(refShapes);
    if (!FadeReady(*root, formId, history, frame, addresses)) {
        out.status = RefEvalStatus::PendingFading;
        return out;
    }

    out.status = RefEvalStatus::Admitted;
    out.admitted.formId = formId;
    out.admitted.baseFormId = stat->GetFormID();
    out.admitted.pos = {pos.x, pos.y, pos.z};
    out.admitted.rot = {rot.x, rot.y, rot.z};
    out.admitted.scale = scale;
    out.admitted.category = static_cast<std::uint8_t>(cat);
    out.admitted.cookedAllowsTwoSided = cookedAllowsTwoSided;
    out.admitted.rootPtr = reinterpret_cast<std::uintptr_t>(root.get());
    out.admitted.shapePtrs = std::move(addresses);
    for (RE::BSGeometry* geom : refShapes) {
        const auto addr = reinterpret_cast<std::uintptr_t>(geom);
        if (pinMap && pinMap->find(addr) == pinMap->end()) {
            pinMap->emplace(addr, RE::NiPointer<RE::BSGeometry>(geom));
        }
    }
    return out;
}

AdmittedValidity ValidateAdmittedReference(RE::TESObjectREFR* ref, const CachedAdmittedRef& entry,
                                           const IRuntimeNaniteBackend& backend,
                                           const Options& opts,
                                           std::span<const std::uint32_t> excludedFormIds,
                                           std::vector<RE::BSGeometry*>& refShapes,
                                           PinMap& pinMap, FadeMap& history, std::uint64_t frame,
                                           CachedAdmittedRef& outUpdated) {
    if (!ref) return AdmittedValidity::EvictPermanent;
    if (IsPermanentlyExcludedRef(*ref)) return AdmittedValidity::EvictPermanent;
    if (ref->IsDisabled()) return AdmittedValidity::EvictToPendingNo3d;
    if (!excludedFormIds.empty() &&
        std::binary_search(excludedFormIds.begin(), excludedFormIds.end(), entry.formId)) {
        return AdmittedValidity::EvictPermanent;
    }

    auto* pcell = ref->GetParentCell();
    if (pcell && pcell->IsInteriorCell()) return AdmittedValidity::EvictPermanent;

    auto* base = ref->GetBaseObject();
    if (!base || base->GetFormID() != entry.baseFormId || !base->Is(RE::FormType::Static)) {
        return AdmittedValidity::EvictPermanent;
    }
    auto* stat = base->As<RE::TESObjectSTAT>();
    if (!stat || stat->numAlternateTextures != 0) {
        return AdmittedValidity::EvictPermanent;
    }

    const auto pos = ref->GetPosition();
    const auto rot = ref->GetAngle();
    const float scale = ref->GetScale();
    const std::array<float, 3> curPos{pos.x, pos.y, pos.z};
    const std::array<float, 3> curRot{rot.x, rot.y, rot.z};
    bool metadataChanged = false;
    if (!TransformMatches(entry, curPos, curRot, scale)) {
        // Re-check cooked placement before evicting so micro-nudges inside cooked tolerance do not flap
        // between evicted and re-admitted every validity interval (L8).
        const auto cat = static_cast<whitelist_census::StaticCategory>(entry.category);
        const bool allowTwoSidedRef = opts.allowTwoSided && CategoryAllowsTwoSided(cat);
        const std::uint32_t disallowedCooked =
            kBaseDisallowedCookedMaterialFlags | (allowTwoSidedRef ? 0u : kMaterialFlagDoubleSided);
        const auto cooked = backend.QueryCookedPlacement(entry.formId, entry.baseFormId, curPos, curRot, scale);
        const bool cookedTwoSidedNow =
            allowTwoSidedRef && ((cooked.materialFlagsAnd & kMaterialFlagDoubleSided) != 0u);
        if (!CookedPlacementEligible(cooked, disallowedCooked) ||
            cookedTwoSidedNow != entry.cookedAllowsTwoSided) {
            return AdmittedValidity::EvictToPendingNo3d;
        }
        metadataChanged = true;
    }

    RE::NiPointer<RE::NiAVObject> root(ref->Get3D());
    if (!InExteriorScene(root.get())) {
        return AdmittedValidity::EvictToPendingNo3d;
    }
    refShapes.clear();
    const auto collectRes = CollectRigidOpaqueShapes(*root, opts.allowEnvMap, entry.cookedAllowsTwoSided, refShapes);
    if (collectRes == ShapeCollectResult::TemporarilyCulled) {
        return AdmittedValidity::EvictToPendingNo3d;
    }
    if (collectRes != ShapeCollectResult::Ok || refShapes.empty()) {
        return AdmittedValidity::EvictPermanent;
    }

    auto newShapePtrs = ShapeAddresses(refShapes);
    if (!FadeReady(*root, entry.formId, &history, frame, newShapePtrs)) {
        return AdmittedValidity::EvictToPendingFading;
    }

    const auto newRootPtr = reinterpret_cast<std::uintptr_t>(root.get());
    if (newRootPtr == entry.rootPtr && newShapePtrs == entry.shapePtrs) {
        if (metadataChanged) {
            outUpdated = entry;
            outUpdated.pos = curPos;
            outUpdated.rot = curRot;
            outUpdated.scale = scale;
            return AdmittedValidity::ValidMetadataUpdated;
        }
        return AdmittedValidity::ValidUnchanged;
    }

    outUpdated = entry;
    outUpdated.pos = curPos;
    outUpdated.rot = curRot;
    outUpdated.scale = scale;
    outUpdated.rootPtr = newRootPtr;
    outUpdated.shapePtrs = std::move(newShapePtrs);
    for (RE::BSGeometry* geom : refShapes) {
        const auto addr = reinterpret_cast<std::uintptr_t>(geom);
        if (pinMap.find(addr) == pinMap.end()) {
            pinMap.emplace(addr, RE::NiPointer<RE::BSGeometry>(geom));
        }
    }
    return AdmittedValidity::ValidShapesUpdated;
}

bool CollectActiveCellDescriptors(RE::TESWorldSpace& world, RE::GridCellArray& grid, const Options& opts,
                                  int& outCenterX, int& outCenterY,
                                  std::vector<ActiveCellDesc>& outDescs,
                                  std::map<CellKey, RE::TESObjectCELL*>* outLiveCells = nullptr) {
    if (!grid.cells || grid.length == 0u) return false;
    auto* center = grid.GetCell(grid.length / 2u, grid.length / 2u);
    if (!center) return false;
    {
        const diagnostics::LockScope breadcrumb("wl-cell");
        RE::BSSpinLockGuard lock(center->GetRuntimeData().spinLock);
        auto* pos = center->GetCoordinates();
        if (!pos) return false;
        outCenterX = pos->cellX;
        outCenterY = pos->cellY;
    }

    const int halfGrid = static_cast<int>(grid.length / 2u);
    outDescs.clear();
    outDescs.reserve(static_cast<std::size_t>(grid.length) * grid.length + 1u);
    if (outLiveCells) outLiveCells->clear();

    for (unsigned gx = 0; gx < grid.length; ++gx) {
        for (unsigned gy = 0; gy < grid.length; ++gy) {
            auto* cell = grid.GetCell(gx, gy);
            if (!cell) continue;
            auto& d = cell->GetRuntimeData();
            const diagnostics::LockScope breadcrumb("wl-cell");
            RE::BSSpinLockGuard lock(d.spinLock);
            auto* pos = cell->GetCoordinates();
            if (!pos || d.worldSpace != &world || !cell->IsAttached() || !d.loadedData ||
                !d.loadedData->refsFullyLoaded) {
                continue;
            }
            const int radius = std::max(std::abs(pos->cellX - outCenterX), std::abs(pos->cellY - outCenterY));
            if (radius > halfGrid || radius < static_cast<int>(opts.minRing)) continue;
            const std::uint8_t zone = radius == 0 ? 0u : (radius == 1 ? 1u : 2u);
            const CellKey key = CellKey::Exterior(pos->cellX, pos->cellY);
            outDescs.push_back({key, cell->GetFormID(), reinterpret_cast<std::uintptr_t>(cell), zone});
            if (outLiveCells) (*outLiveCells)[key] = cell;
        }
    }

    if (auto* skyCell = world.skyCell) {
        const CellKey skyKey = CellKey::Sky();
        outDescs.push_back({skyKey, skyCell->GetFormID(), reinterpret_cast<std::uintptr_t>(skyCell), 3u});
        if (outLiveCells) (*outLiveCells)[skyKey] = skyCell;
    }
    return true;
}

} // namespace

CollectedWhitelist Build(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                         const IRuntimeNaniteBackend& backend, const Options& opts,
                         int largeRefMaxRadius, std::span<const std::uint32_t> excludedFormIds,
                         PinShapeFn pinShape, void* pinUser) noexcept try {
    CollectedWhitelist out{};
    if (!grid.cells || grid.length == 0u || !backend.IsDatasetReady()) return out;

    auto* center = grid.GetCell(grid.length / 2u, grid.length / 2u);
    if (!center) return out;
    int centerX = 0, centerY = 0;
    {
        const diagnostics::LockScope breadcrumb("wl-cell");
        RE::BSSpinLockGuard lock(center->GetRuntimeData().spinLock);
        auto* pos = center->GetCoordinates();
        if (!pos) return out;
        centerX = pos->cellX;
        centerY = pos->cellY;
    }

    struct CandidateRef {
        RE::NiPointer<RE::TESObjectREFR> ref;
        std::uint8_t zone{}; // 0=r0, 1=r1, 2=r2, 3=sky
    };
    std::vector<CandidateRef> candidates;
    candidates.reserve(8192u);

    const int halfGrid = static_cast<int>(grid.length / 2u);
    for (unsigned gx = 0; gx < grid.length; ++gx) {
        for (unsigned gy = 0; gy < grid.length; ++gy) {
            auto* cell = grid.GetCell(gx, gy);
            if (!cell) continue;
            auto& d = cell->GetRuntimeData();
            const diagnostics::LockScope breadcrumb("wl-cell");
            RE::BSSpinLockGuard lock(d.spinLock);
            auto* pos = cell->GetCoordinates();
            if (!pos || d.worldSpace != &world || !cell->IsAttached() || !d.loadedData ||
                !d.loadedData->refsFullyLoaded) {
                continue;
            }
            const int radius = std::max(std::abs(pos->cellX - centerX), std::abs(pos->cellY - centerY));
            if (radius > halfGrid || radius < static_cast<int>(opts.minRing)) continue;
            const std::uint8_t zone = radius == 0 ? 0u : (radius == 1 ? 1u : 2u);
            for (const auto& ref : d.references) {
                if (ref) candidates.push_back({ref, zone});
            }
        }
    }

    if (auto* skyCell = world.skyCell) {
        auto& d = skyCell->GetRuntimeData();
        std::vector<RE::NiPointer<RE::TESObjectREFR>> skyRefs;
        skyRefs.reserve(8192u);
        {
            const diagnostics::LockScope breadcrumb("wl-cell");
            RE::BSSpinLockGuard lock(d.spinLock);
            skyRefs.assign(d.references.begin(), d.references.end());
        }
        const int maxSkyR = std::max(largeRefMaxRadius, halfGrid);
        for (auto& ref : skyRefs) {
            if (!ref) continue;
            const auto pos = ref->GetPosition();
            if (!(std::abs(pos.x) < 32768.0f * 4096.0f && std::abs(pos.y) < 32768.0f * 4096.0f)) continue;
            const int cx = static_cast<int>(std::floor(pos.x / 4096.0f));
            const int cy = static_cast<int>(std::floor(pos.y / 4096.0f));
            const int radius = std::max(std::abs(cx - centerX), std::abs(cy - centerY));
            if (radius < static_cast<int>(opts.minRing) || radius > maxSkyR) continue;
            candidates.push_back({std::move(ref), 3u});
        }
    }

    std::vector<RE::BSGeometry*> refShapes;
    refShapes.reserve(16u);
    std::unordered_set<std::uint32_t> seenForms;
    seenForms.reserve(candidates.size());

    for (const auto& cand : candidates) {
        auto& ref = *cand.ref;
        ++out.stats.refsScanned;
        const std::uint32_t formId = ref.GetFormID();
        if (!formId || !seenForms.insert(formId).second) continue;

        const auto outcome = EvaluateReference(ref, backend, opts, excludedFormIds, nullptr, 0, refShapes, nullptr);
        if (outcome.status == RefEvalStatus::PendingFading) {
            ++out.stats.refsFadingIn;
            continue;
        }
        if (outcome.status == RefEvalStatus::PendingNo3d) {
            ++out.stats.refsPendingNo3d;
            continue;
        }
        if (outcome.status == RefEvalStatus::RejectedCooked) {
            ++out.stats.refsRejectedCooked;
            continue;
        }
        if (outcome.status == RefEvalStatus::RejectedShape) {
            ++out.stats.refsRejectedShape;
            continue;
        }
        if (outcome.status != RefEvalStatus::Admitted) continue;

        std::uint32_t addedShapes = 0u;
        for (RE::BSGeometry* geom : refShapes) {
            if (out.shapes.insert(geom).second) {
                if (pinShape) pinShape(pinUser, geom);
                ++addedShapes;
            }
        }
        if (addedShapes == 0u) continue;

        out.formIds.push_back(formId);
        ++out.stats.refsAdmitted;
        if (cand.zone == 3u) ++out.stats.skyRefsAdmitted;
        out.stats.shapesAdmitted += addedShapes;
        ++out.stats.refsByCat[outcome.admitted.category];
        ++out.stats.refsByZone[cand.zone];
    }

    std::sort(out.formIds.begin(), out.formIds.end());
    return out;
} catch (const std::exception& e) {
    spdlog::warn("[Whitelist] Build exception: {}", e.what());
    return {};
} catch (...) {
    spdlog::warn("[Whitelist] Build unknown exception");
    return {};
}

// ---------------------------------------------------------------------------
// IncrementalSession implementation
// ---------------------------------------------------------------------------
struct IncrementalSession::Impl {
    IncrementalWhitelistIndex index;
    PinMap pinnedShapes;
    FadeMap fades;
    BuildStats lastStats{};
    int lastCenterX{};
    int lastCenterY{};
    int lastMaxSkyR{};

    void Clear() noexcept {
        index.Clear();
        pinnedShapes.clear();
        fades.clear();
        lastStats = {};
        lastCenterX = lastCenterY = lastMaxSkyR = 0;
    }

    bool Owns(const RE::TESObjectREFR& ref, CellKey key, RE::TESWorldSpace& world) const {
        auto* parent = ref.GetParentCell();
        return parent && (index.MatchesCell(key, reinterpret_cast<std::uintptr_t>(parent)) ||
                          (key.isSky && parent == world.persistentCell));
    }

    RefEvalOutcome Evaluate(RE::TESObjectREFR& ref, const IRuntimeNaniteBackend& backend, const Options& opts,
                            std::span<const std::uint32_t> excluded, std::uint64_t frame,
                            std::vector<RE::BSGeometry*>& shapes) {
        auto result = EvaluateReference(ref, backend, opts, excluded, &fades, frame, shapes, &pinnedShapes);
        if (result.status != RefEvalStatus::Admitted && result.status != RefEvalStatus::PendingFading)
            fades.erase(ref.GetFormID());
        return result;
    }

    void PruneUnusedPins() {
        std::erase_if(fades, [&](const auto& pair) { return !index.TracksForm(pair.first); });
        std::unordered_set<std::uintptr_t> live;
        live.reserve(pinnedShapes.size());
        index.ForEachCachedShapePtr([&](std::uintptr_t ptr) { live.insert(ptr); });
        for (auto it = pinnedShapes.begin(); it != pinnedShapes.end();) {
            if (live.find(it->first) == live.end()) {
                it = pinnedShapes.erase(it);
            } else {
                ++it;
            }
        }
    }

    CollectedWhitelist Materialize(PinShapeFn pinShape, void* pinUser) {
        auto assembled = index.Assemble();
        lastStats = assembled.stats;

        CollectedWhitelist out{};
        out.formIds = std::move(assembled.formIds);
        out.stats = assembled.stats;
        out.shapes.reserve(assembled.sortedShapePtrs.size());

        std::uint32_t pinnedCount = 0u;
        for (const std::uintptr_t addr : assembled.sortedShapePtrs) {
            const auto it = pinnedShapes.find(addr);
            // Never publish a cooked FormID without its entire matching native suppression set.
            if (it == pinnedShapes.end() || !it->second)
                throw std::logic_error("Missing geometry pin in whitelist snapshot");
            RE::BSGeometry* geom = it->second.get();
            if (out.shapes.insert(geom).second) {
                if (pinShape) pinShape(pinUser, geom);
                ++pinnedCount;
            }
        }
        out.stats.shapesAdmitted = pinnedCount;
        lastStats.shapesAdmitted = pinnedCount;
        return out;
    }
};

IncrementalSession::IncrementalSession() : impl_(new Impl{}) {}
IncrementalSession::~IncrementalSession() { delete impl_; }

void IncrementalSession::Clear() noexcept {
    if (impl_) impl_->Clear();
}

bool IncrementalSession::Initialized() const noexcept {
    return impl_ && impl_->index.Initialized();
}

std::size_t IncrementalSession::BucketCount() const noexcept {
    return impl_ ? impl_->index.BucketCount() : 0u;
}

BuildStats IncrementalSession::CurrentStats() const noexcept {
    return impl_ ? impl_->lastStats : BuildStats{};
}

bool IncrementalSession::HasGridTopologyMismatch(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                                                 const Options& opts) const noexcept try {
    if (!impl_ || !impl_->index.Initialized()) return true;
    int centerX = 0, centerY = 0;
    std::vector<ActiveCellDesc> activeCells;
    if (!CollectActiveCellDescriptors(world, grid, opts, centerX, centerY, activeCells)) {
        return true;
    }
    return impl_->index.HasActiveCellMismatch(activeCells);
} catch (...) {
    return true;
}

UpdateReport IncrementalSession::Sync(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                                      const IRuntimeNaniteBackend& backend, const Options& opts,
                                      std::uint64_t sceneGen, int largeRefMaxRadius,
                                      std::span<const std::uint32_t> excludedFormIds,
                                      const DirtyEventBatch& events, bool forceFull, std::uint64_t frame,
                                      PinShapeFn pinShape, void* pinUser,
                                      CollectedWhitelist& outCollected) noexcept try {
    if (!impl_ || !grid.cells || grid.length == 0u || !backend.IsDatasetReady()) {
        Clear();
        return {};
    }

    int centerX = 0, centerY = 0;
    std::vector<ActiveCellDesc> activeCells;
    std::map<CellKey, RE::TESObjectCELL*> liveCells;
    if (!CollectActiveCellDescriptors(world, grid, opts, centerX, centerY, activeCells, &liveCells)) {
        Clear();
        return {};
    }

    const int halfGrid = static_cast<int>(grid.length / 2u);
    const int maxSkyR = std::max(largeRefMaxRadius, halfGrid);
    if (forceFull || events.immediateFullRebuild || events.overflowRescanCells ||
        impl_->index.NeedsFullRebuild(world.GetFormID(), sceneGen, opts, maxSkyR, excludedFormIds))
        impl_->fades.clear();
    for (const auto& event : events.refEvents) impl_->fades.erase(event.formId);
    impl_->lastCenterX = centerX;
    impl_->lastCenterY = centerY;
    impl_->lastMaxSkyR = maxSkyR;

    std::vector<RE::BSGeometry*> refShapes;
    refShapes.reserve(16u);

    auto scanCell = [&](const ActiveCellDesc& desc) -> CellScanResult {
        CellScanResult scan{};
        const auto cellIt = liveCells.find(desc.key);
        if (cellIt == liveCells.end() || !cellIt->second) {
            scan.notReady = true;
            return scan;
        }
        RE::TESObjectCELL* cell = cellIt->second;

        std::vector<RE::NiPointer<RE::TESObjectREFR>> refs;
        {
            auto& d = cell->GetRuntimeData();
            const diagnostics::LockScope breadcrumb("wl-cell");
            RE::BSSpinLockGuard lock(d.spinLock);
            if (!desc.key.isSky) {
                if (d.worldSpace != &world || !cell->IsAttached() || !d.loadedData ||
                    !d.loadedData->refsFullyLoaded) {
                    scan.notReady = true;
                    return scan;
                }
            }
            refs.reserve(d.references.size());
            for (const auto& r : d.references) {
                if (r) refs.push_back(r);
            }
        }

        const std::size_t pendingCap = IncrementalWhitelistIndex::MaxPendingNo3dForKey(desc.key);
        const bool sameCell = impl_->index.MatchesCell(desc.key, desc.cellPtr);
        std::unordered_set<std::uint32_t> seenInCell;
        seenInCell.reserve(refs.size());
        if (!desc.key.isSky) scan.allSeenForms.reserve(refs.size());

        for (const auto& r : refs) {
            if (!r) continue;
            if (desc.key.isSky) {
                const auto pos = r->GetPosition();
                if (!(std::abs(pos.x) < 32768.0f * 4096.0f && std::abs(pos.y) < 32768.0f * 4096.0f)) continue;
                const int cx = static_cast<int>(std::floor(pos.x / 4096.0f));
                const int cy = static_cast<int>(std::floor(pos.y / 4096.0f));
                const int radius = std::max(std::abs(cx - centerX), std::abs(cy - centerY));
                if (radius < static_cast<int>(opts.minRing) || radius > maxSkyR) continue;
            }
            ++scan.refsScanned;
            const std::uint32_t formId = r->GetFormID();
            if (!formId || !seenInCell.insert(formId).second) continue;
            if (!desc.key.isSky) scan.allSeenForms.push_back(formId);

            if (!sameCell) impl_->fades.erase(formId);
            auto outcome = impl_->Evaluate(*r, backend, opts, excludedFormIds, frame, refShapes);
            if ((outcome.status == RefEvalStatus::Admitted || outcome.status == RefEvalStatus::PendingFading) &&
                r->GetParentCell() != cell && !(desc.key.isSky && world.persistentCell && r->GetParentCell() == world.persistentCell)) {
                impl_->fades.erase(formId);
                outcome.status = RefEvalStatus::PendingNo3d;
            }
            switch (outcome.status) {
            case RefEvalStatus::Admitted:
                scan.admitted.push_back(std::move(outcome.admitted));
                break;
            case RefEvalStatus::PendingFading:
                scan.pendingFading.push_back(formId);
                break;
            case RefEvalStatus::PendingNo3d:
                if (scan.pendingNo3d.size() < pendingCap) {
                    scan.pendingNo3d.push_back(formId);
                } else {
                    scan.pendingOverflowed = true;
                }
                break;
            case RefEvalStatus::RejectedCooked:
                ++scan.refsRejectedCooked;
                break;
            case RefEvalStatus::RejectedShape:
                ++scan.refsRejectedShape;
                break;
            case RefEvalStatus::RejectedExcluded:
                break;
            }
        }
        return scan;
    };

    auto resolveRefBucket = [&](std::uint32_t formId) -> std::optional<CellKey> {
        RE::NiPointer<RE::TESObjectREFR> ref = PinReference(formId);
        if (!ref || IsPermanentlyExcludedRef(*ref)) return std::nullopt;
        auto* base = ref->GetBaseObject();
        if (!base || !base->Is(RE::FormType::Static)) return std::nullopt;
        auto* parentCell = ref->GetParentCell();
        if (parentCell && !parentCell->IsInteriorCell()) {
            if (auto extKey = impl_->index.FindExteriorKeyByCellFormId(parentCell->GetFormID())) {
                return extKey;
            }
            if (world.skyCell && parentCell == world.skyCell && impl_->index.HasBucket(CellKey::Sky())) {
                const auto pos = ref->GetPosition();
                if (std::abs(pos.x) < 32768.0f * 4096.0f && std::abs(pos.y) < 32768.0f * 4096.0f) {
                    const int cx = static_cast<int>(std::floor(pos.x / 4096.0f));
                    const int cy = static_cast<int>(std::floor(pos.y / 4096.0f));
                    const int radius = std::max(std::abs(cx - centerX), std::abs(cy - centerY));
                    if (radius >= static_cast<int>(opts.minRing) && radius <= maxSkyR) {
                        return CellKey::Sky();
                    }
                }
            }
        }
        if (impl_->index.BucketContainsForm(CellKey::Sky(), formId)) {
            return CellKey::Sky();
        }
        return std::nullopt;
    };

    auto evalSingleRef = [&](CellKey key, std::uint32_t formId) -> RefEvalOutcome {
        RE::NiPointer<RE::TESObjectREFR> ref = PinReference(formId);
        if (!ref) {
            RefEvalOutcome miss{};
            miss.permanentlyDeleted = true;
            return miss;
        }
        if (key.isSky) {
            const auto pos = ref->GetPosition();
            if (!(std::abs(pos.x) < 32768.0f * 4096.0f && std::abs(pos.y) < 32768.0f * 4096.0f)) {
                return {};
            }
            const int cx = static_cast<int>(std::floor(pos.x / 4096.0f));
            const int cy = static_cast<int>(std::floor(pos.y / 4096.0f));
            const int radius = std::max(std::abs(cx - centerX), std::abs(cy - centerY));
            if (radius < static_cast<int>(opts.minRing) || radius > maxSkyR) {
                return {};
            }
        }
        if (!impl_->Owns(*ref, key, world)) return {};
        return impl_->Evaluate(*ref, backend, opts, excludedFormIds, frame, refShapes);
    };

    const UpdateReport report = impl_->index.SyncActiveCells(
        world.GetFormID(), sceneGen, opts, {centerX, centerY}, maxSkyR, excludedFormIds,
        activeCells, events, forceFull, scanCell, evalSingleRef, resolveRefBucket);

    if (report.snapshotChanged) {
        outCollected = impl_->Materialize(pinShape, pinUser);
        impl_->PruneUnusedPins();
    } else {
        const auto [fading, no3d] = impl_->index.CountPending();
        impl_->lastStats.refsFadingIn = fading;
        impl_->lastStats.refsPendingNo3d = no3d;
    }
    return report;
} catch (const std::exception& e) {
    spdlog::warn("[Whitelist] Incremental Sync exception: {}", e.what());
    Clear();
    UpdateReport err{};
    err.failed = true;
    err.snapshotChanged = true;
    return err;
} catch (...) {
    spdlog::warn("[Whitelist] Incremental Sync unknown exception");
    Clear();
    UpdateReport err{};
    err.failed = true;
    err.snapshotChanged = true;
    return err;
}

UpdateReport IncrementalSession::ValidateAdmitted(RE::TESWorldSpace& world,
                                                  const IRuntimeNaniteBackend& backend,
                                                  const Options& opts,
                                                  std::span<const std::uint32_t> excludedFormIds, std::uint64_t frame,
                                                  PinShapeFn pinShape, void* pinUser,
                                                  CollectedWhitelist& outCollected) noexcept try {
    if (!impl_ || !impl_->index.Initialized() || !backend.IsDatasetReady()) {
        return {};
    }
    std::vector<RE::BSGeometry*> refShapes;
    refShapes.reserve(16u);

    auto validateFn = [&](CellKey key, const CachedAdmittedRef& entry, CachedAdmittedRef& outUpdated) -> AdmittedValidity {
        auto ref = PinReference(entry.formId);
        const auto status = ref && !impl_->Owns(*ref, key, world)
            ? AdmittedValidity::EvictToPendingNo3d
            : ValidateAdmittedReference(ref.get(), entry, backend, opts, excludedFormIds, refShapes,
                                        impl_->pinnedShapes, impl_->fades, frame, outUpdated);
        if (status == AdmittedValidity::EvictToPendingNo3d || status == AdmittedValidity::EvictPermanent)
            impl_->fades.erase(entry.formId);
        return status;
    };

    auto evalPendingFn = [&](CellKey key, std::uint32_t formId) -> RefEvalOutcome {
        RE::NiPointer<RE::TESObjectREFR> ref = PinReference(formId);
        if (!ref) {
            RefEvalOutcome miss{};
            miss.permanentlyDeleted = true;
            return miss;
        }
        if (key.isSky) {
            const auto pos = ref->GetPosition();
            if (!(std::abs(pos.x) < 32768.0f * 4096.0f && std::abs(pos.y) < 32768.0f * 4096.0f)) {
                return {};
            }
            const int cx = static_cast<int>(std::floor(pos.x / 4096.0f));
            const int cy = static_cast<int>(std::floor(pos.y / 4096.0f));
            const int radius = std::max(std::abs(cx - impl_->lastCenterX), std::abs(cy - impl_->lastCenterY));
            if (radius < static_cast<int>(opts.minRing) || radius > impl_->lastMaxSkyR) {
                return {};
            }
        }
        if (!impl_->Owns(*ref, key, world)) {
            impl_->fades.erase(formId);
            return {RefEvalStatus::PendingNo3d};
        }
        return impl_->Evaluate(*ref, backend, opts, excludedFormIds, frame, refShapes);
    };

    const UpdateReport report = impl_->index.RunValidityPass(validateFn, evalPendingFn);
    if (report.snapshotChanged) {
        outCollected = impl_->Materialize(pinShape, pinUser);
        impl_->PruneUnusedPins();
    } else {
        const auto [fading, no3d] = impl_->index.CountPending();
        impl_->lastStats.refsFadingIn = fading;
        impl_->lastStats.refsPendingNo3d = no3d;
    }
    return report;
} catch (const std::exception& e) {
    spdlog::warn("[Whitelist] ValidateAdmitted exception: {}", e.what());
    Clear();
    UpdateReport err{};
    err.failed = true;
    err.snapshotChanged = true;
    return err;
} catch (...) {
    spdlog::warn("[Whitelist] ValidateAdmitted unknown exception");
    Clear();
    UpdateReport err{};
    err.failed = true;
    err.snapshotChanged = true;
    return err;
}

} // namespace snan::skse::whitelist
