#pragma once

// SkyrimNanite Stage 1 - scene construction.
//
// * Loads real .snan assets (snan::LoadSnanFile) from files or folders.
// * Generates genuine multi-level cluster-LOD DAG assets procedurally (rocks, boulders, mountains, towers, pine
//   trees, terrain tiles, occluder walls, a dense hero rock). The built-in builder mirrors meshoptimizer's
//   clusterlod.h pipeline: clusterize -> partition clusters into groups -> lock group boundaries -> QEM
//   simplify each group to ~50% -> re-clusterize, with merged group bounds and max-accumulated errors so the
//   DAG cut is crack-free and the projected error is monotonic. Every asset passes ValidateSnanAsset().
// * Builds the Stage 1 scene presets used by the viewer, the --benchmark mode and the GPU tests.

#include "core/SgrsFormat.h"
#include "core/SnanFormat.h"
#include "viewer/D3D11NaniteRenderer.h"

#include <DirectXMath.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace snan::pipeline
{
    struct SnanTextureAtlas;
    struct GrassLod;
    class AtlasUpload;
}
namespace snan::world
{
    struct SnowLodMaterial;
    struct SnowLayerMaterial;
    struct ParentCatalog;
    struct EmittanceCatalog;
    struct AnimationCatalog;
    struct FxCatalog;
}

namespace snan::viewer
{
    class ExclusionRules;

    // Runtime-only bit in the low 16 material flags, mirrored in NaniteDraw
    // and DistantSun. Procedural scenes intentionally use untextured slice 0.
    inline constexpr std::uint32_t kMissingDiffuse = 1u << 10;

    enum class ProceduralShape : std::uint32_t
    {
        Rock = 0,
        Boulder,
        Mountain,
        Tower,
        PineTree,
        TerrainTile,
        Wall,
        HeroRock
    };

    [[nodiscard]] const char* ProceduralShapeName(ProceduralShape shape) noexcept;

    // The second component is negative for light snow, positive for heavy,
    // and zero only when no valid projection exists. CPU/GPU only, not on disk.
    [[nodiscard]] DirectX::XMFLOAT2 EncodeSnowProjection(const world::SnowLodMaterial& material,
                                                         bool light, std::uint32_t noiseSlice,
                                                         float maxAngle = 90.f);
    // One winning material by the game's own rule. Needs SWLD v5. The first component is negative.
    // Threshold and noise strength keep 10 bits each, which leaves 4 bits for the bump scale.
    [[nodiscard]] DirectX::XMFLOAT2 EncodeSnowMaterial(const world::SnowLayerMaterial& material,
                                                       std::uint32_t noiseSlice, float maxAngle);

    struct SceneInstance
    {
        std::uint32_t assetIndex = 0;
        DirectX::XMFLOAT4X4 world{};
        std::uint32_t cellIndex = 0xFFFFFFFFu;
        DirectX::XMFLOAT2 snow{}; // EncodeSnowProjection, or zero to leave the surface bare
        std::uint32_t condition{}; // 1-based visibility bit, zero for unconditional instances
        bool treePlacement = false; // Record type belongs to this placement, even for shared meshes.
        bool questTree = false; // Independently owned, only visible with a verified live condition.
        InstanceMaterials materials;
        std::uint8_t emittanceIndex = 0; // 0 = no XEMI / legacy fallback; 1..255 = EmittanceCatalog source index
        RigidSpin spin{};                // Optional asset-local rigid cyclic spin (omega == 0 -> static)
        std::uint32_t formId = 0;        // Skyrim REFR FormID (0 for synthetic / child-worldspace placements)
        std::uint32_t worldFlags = 0;    // SWLD REFR record flags (e.g. 0x400 Persistent, 0x10000 IsFullLOD)
        std::int16_t cellX = 0;
        std::int16_t cellY = 0;
        std::uint32_t baseFormId = 0;
        std::array<float, 3> rotation{};
        float scale = 1.0f;
    };

    struct UnresolvedParentSummary
    {
        std::uint32_t parentFormId{}, firstChildFormId{}, count{}, flags{}; // Flags of the first child.
    };

    struct Scene
    {
        std::string name;
        std::uint64_t loadOrderHash{}; // Source identity for optional per-world caches.
        std::shared_ptr<const world::ParentCatalog> parents;
        std::shared_ptr<const world::EmittanceCatalog> emittance;
        std::shared_ptr<const world::AnimationCatalog> animations;
        std::shared_ptr<const world::FxCatalog> fx;
        std::vector<SnanAsset> assets;
        std::vector<std::string> assetNames;
        std::vector<SceneInstance> instances;
        // Optional, parallel to assets: diffuse Texture2DArray slice per asset material (empty -> slice 0).
        std::vector<std::vector<std::uint32_t>> assetDiffuseSlices;
        std::vector<std::vector<std::uint32_t>> assetNormalSlices;
        std::vector<std::vector<std::uint32_t>> assetGlowSlices;
        std::vector<std::string> requiredLandscapeNormals;
        std::uint32_t normalMaterials = 0, snowInstances = 0;
        std::uint32_t snowColor = 0; // Optional 0xffBBGGRR projected diffuse.

        DirectX::XMFLOAT3 cameraPosition{ 0.0f, -2000.0f, 500.0f };
        DirectX::XMFLOAT3 cameraTarget{ 0.0f, 0.0f, 0.0f };
        float zFar = 1000000.0f;

        float worldExtent = 0.0f;        // side length of the square world (0 = unbounded)
        float cellSize = 4096.0f;        // Skyrim exterior cell size
        std::uint32_t cellsPerRow = 0;

        // Preset-specific metadata (0xFFFFFFFF when unused).
        std::uint32_t occluderCell = 0xFFFFFFFFu;
        std::uint32_t occludedFieldCell = 0xFFFFFFFFu;
        std::uint32_t rearFieldCell = 0xFFFFFFFFu;
        float heroRadius = 0.0f;

        // Real-world (cooked Tamriel) statistics.
        std::uint32_t skippedInstances = 0;     // placements whose mesh failed / was non-renderable
        std::uint32_t filteredInstances = 0;    // editor markers & FX (never part of the distant world)
        std::uint32_t conditionalInstances = 0; // ordinary XESP placements after mesh and path filtering
        std::uint32_t unresolvedParents = 0;    // linked placements missing a condition in an installed SPAR
        std::vector<UnresolvedParentSummary> unresolvedParentDetails; // One entry per parent, sorted by FormID.
        std::uint32_t texturedMaterials = 0;    // materials resolved to a non-fallback atlas slice
        std::uint32_t totalMaterials = 0;
        std::uint64_t diskBytes = 0;
        std::uint32_t fxFilteredSubmeshes = 0;  // pure alpha-blend FX submeshes (fog / mist ribbons) removed
        std::uint32_t fxFilteredMeshes = 0;     // meshes that were nothing but alpha-blend FX
        std::uint32_t animatedInstances = 0;    // placements driven by rigid cyclic spin animations (world.sani)
        std::uint64_t residentGeometryBytes = 0;// vertex + triangle bytes loaded into RAM
        std::uint64_t onDiskGeometryBytes = 0;  // non-root vertex + triangle bytes left in the .snan files

        // Disk-backed streaming: assets[i] is PARTIAL (root groups only) when assetDiskSources[i].Valid().
        std::shared_ptr<const DiskBackingStore> diskStore;
        std::vector<SnanDiskSource> assetDiskSources;   // parallel to assets (empty -> every asset in memory)
    };
    using SceneData = Scene;

    // Procedural DAG asset generation. detail = 0 selects the shape's default tessellation.
    [[nodiscard]] SnanAsset GenerateProceduralAsset(ProceduralShape shape, std::uint32_t seed, std::uint32_t detail = 0);
    // Thread-safe process-wide cache (procedural generation is deterministic).
    [[nodiscard]] const SnanAsset& GetCachedProceduralAsset(ProceduralShape shape, std::uint32_t seed, std::uint32_t detail = 0);

    // Accepts .snan files and/or folders (non-recursive scan for *.snan). Invalid files are skipped and reported.
    bool LoadSnanAssets(const std::vector<std::filesystem::path>& pathsOrFolders, std::vector<SnanAsset>& outAssets,
        std::vector<std::string>& outNames, std::string* outReport = nullptr);

    // Presets.
    [[nodiscard]] Scene BuildTamrielScaleBenchmarkScene(std::uint32_t targetInstances = 100000,
        const std::vector<std::filesystem::path>& optionalSnanPaths = {});
    [[nodiscard]] Scene BuildOcclusionWallScene();
    [[nodiscard]] Scene BuildMicroTriangleScene();
    [[nodiscard]] Scene BuildSingleHeroFlyInScene();
    // Grid of the given assets (e.g. .snan files passed on the viewer command line).
    [[nodiscard]] Scene BuildAssetGalleryScene(std::vector<SnanAsset> assets, std::vector<std::string> names);

    // Real cooked Skyrim world (Stage 2a .swld placements + Stage 2c .sman/.snan cache + optional .satl atlas).
    // * Surviving placements use Skyrim's REFR transform (see MakeSkyrimRefTransform).
    // * cellIndex = CellGridIndex(cellX, cellY), identical to the live ActiveCellMask bit layout.
    // * Separate SWLD v4 houses use kInvalidCell after source and ownership checks.
    // * Each material's diffusePath is resolved to its atlas slice (0 = fallback).
    // * The camera defaults to a vista over Whiterun / Dragonsreach (derived from the placements).
    // atlasPath may be empty. outAtlas (optional) receives the loaded atlas for GPU upload.
    struct RealTamrielLoadOptions
    {
        // true: metadata + root-group geometry only (LoadSnanMetadataAndRoots); every other DAG group stays on disk
        // and is streamed by the renderer's DiskPageLoader (requires a geometry streaming pool).
        bool diskBackedGeometry = false;
        // Drop submeshes whose material is alpha-blended but not alpha-tested (animated fog / mist FX ribbons).
        bool filterAlphaBlendFx = true;
        // Nonzero for live replacement and captured views. Require this world, a diffuse atlas, and every referenced
        // renderable mesh marked cooked in the manifest. Explicit cook failures remain skippable.
        std::uint32_t runtimeWorldspace = 0;
        // Omit placements without a usable condition in an installed SPAR.
        // Archived offline replays can opt into the old unconditional fallback.
        bool requireParentCoverage = true;
        bool replayLegacyParentFlags = false;
        bool preferSnanV2 = false;         // Opt-in: prefer a matching sibling in meshes_v2 when present.
        bool keepSnanV2Compressed = false; // True when CompressedVramPool=true: keep .snan v2 pinned SNBC words without CPU decode
        std::shared_ptr<const ExclusionRules> exclusions;
    };
    bool BuildRealTamrielScene(const std::filesystem::path& swldPath, const std::filesystem::path& manifestPath,
        const std::filesystem::path& atlasPath, Scene& outScene, pipeline::SnanTextureAtlas* outAtlas, std::string* outError = nullptr,
        const RealTamrielLoadOptions& options = {});

    // Optional normal atlas is independent of the diffuse ordering and may have missing paths.
    void ResolveNormalAtlas(Scene& scene, const pipeline::SnanTextureAtlas& atlas);
    bool HasCompleteLandscapeNormals(const Scene& scene, const pipeline::SnanTextureAtlas& atlas);
    bool HasCompleteQuestNormals(const Scene& scene, const pipeline::SnanTextureAtlas& atlas);

    struct SnanPartialLoadStats
    {
        std::uint32_t fxSubmeshesFiltered = 0;
        bool fullyFiltered = false;              // every submesh was alpha-blend FX: nothing to render
        std::uint64_t bytesRead = 0;             // actual file bytes read
        std::uint64_t fileBytes = 0;             // includes geometry deferred to the disk streamer
        std::uint64_t rootGeometryBytes = 0;     // root vertex + triangle bytes now in RAM
        std::uint64_t diskGeometryBytes = 0;     // non-root vertex + triangle bytes left on disk
    };
    // Fast .snan reader for disk-backed streaming: header, submeshes, materials, groups, clusters, BVH and ONLY the
    // vertices / triangles of the root DAG groups (groups no cluster refines). The non-root payload is never read.
    // outAsset is PARTIAL (see SnanDiskSource): root clusters address the compacted outAsset.vertices / packedTriangles,
    // every other cluster keeps its file-local offsets. Structural invariants are validated against the header counts.
    bool LoadSnanMetadataAndRoots(const std::filesystem::path& path, std::uint32_t fileIndex, bool filterAlphaBlendFx,
        SnanAsset& outAsset, SnanDiskSource& outDisk, SnanPartialLoadStats* outStats = nullptr, std::string* outError = nullptr,
        bool keepSnanV2Compressed = false);
    // Removes pure alpha-blend FX submeshes (alpha-blend without alpha-test) with their groups, clusters and BVH nodes.
    // Returns the number of removed submeshes (0 if the DAG ranges are not separable per submesh).
    std::uint32_t FilterAlphaBlendFxSubmeshes(SnanAsset& asset, bool* outFullyFiltered = nullptr);

    struct WhitelistAtlasKeepStats {
        std::uint32_t existingFull{};
        std::uint32_t rockCliffKept{};
        std::uint64_t addedBytes{};
    };

    // Pure texture-path classifier for selective full-resolution rock/cliff/mountain/glacier promotion
    // on <=8 GB GPUs when ActiveCellWhitelist=true and HalfSizeTextures=SmallCards.
    [[nodiscard]] bool IsNearFieldCliffOrRockTexturePath(std::string_view path) noexcept;

    // After resolving file slices and validating optional SLOD, consume the SATL
    // and translate all diffuse references to the actual D3D11 texture arrays.
    [[nodiscard]] pipeline::AtlasUpload PrepareDiffuseUpload(pipeline::SnanTextureAtlas&& source, Scene& scene,
        std::span<std::uint32_t> grassSlices, pipeline::GrassLod& lod, bool halfOpaque = false,
        bool keepWhitelistFull = false, WhitelistAtlasKeepStats* outKeepStats = nullptr);
    [[nodiscard]] pipeline::AtlasUpload PrepareNormalUpload(pipeline::SnanTextureAtlas&& source, Scene& scene,
        bool halfOpaque, bool keepWhitelistFull = false, WhitelistAtlasKeepStats* outKeepStats = nullptr);

    // Diffuse atlas slice of every grass mesh (same path normalization as the world materials; 0 = white).
    [[nodiscard]] std::vector<std::uint32_t> ResolveGrassDiffuseSlices(const SgrsGrassCache& grass, const pipeline::SnanTextureAtlas& atlas);

    // Skyrim REFR placement -> row-vector world matrix. Gamebryo's NiMatrix3::SetEulerAnglesXYZ builds
    // Rx(x) * Ry(y) * Rz(z) from clockwise elementary rotations (applied to column vectors), i.e. in standard
    // counter-clockwise terms v' = Rx(-x) Ry(-y) Rz(-z) * scale * v + pos  (positive Z rotation turns north -> east).
    [[nodiscard]] DirectX::XMFLOAT4X4 MakeSkyrimRefTransform(const float pos[3], const float rotRadians[3], float scale);

    // Height of the Tamriel benchmark landscape at a world position.
    [[nodiscard]] float TamrielTerrainHeight(float x, float y);

    // Uploads every asset & instance and commits the GPU scene.
    bool UploadScene(D3D11NaniteRenderer& renderer, const Scene& scene, std::string* outError = nullptr);
    // Same, but moves the assets into the renderer (scene.assets is emptied; instances and metadata stay).
    bool UploadSceneMove(D3D11NaniteRenderer& renderer, Scene& scene, std::string* outError = nullptr);

    [[nodiscard]] DirectX::XMFLOAT4X4 MakeInstanceTransform(float x, float y, float z, float yawRadians, float uniformScale);
}
