#pragma once

#include "core/ClusterBitstreamCodec.h"
#include "core/SnanFormat.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace snan
{
    // -----------------------------------------------------------------------
    // Unified .snan v2 Container Format (Clean-Room GPLv3)
    // Spec: docs/SNAN_V2_FORMAT.md
    // -----------------------------------------------------------------------
    inline constexpr std::uint32_t kSnanV2Version = 2u;
    inline constexpr std::uint32_t kSnanV2HeaderSize = 128u;
    inline constexpr std::uint16_t kSnanV2MaxSections = 64u;
    inline constexpr std::uint32_t kSnanV2MaxSubmeshes = 65536u;
    inline constexpr std::uint32_t kSnanV2MaxMaterials = 65536u;
    inline constexpr std::uint32_t kSnanV2MaxGroups = 1u << 22u;
    inline constexpr std::uint32_t kSnanV2MaxClusters = 1u << 24u;
    inline constexpr std::uint32_t kSnanV2MaxBvhNodes = 1u << 23u;
    inline constexpr std::uint32_t kSnanV2MaxStringTableBytes = 16u << 20u;
    inline constexpr std::uint64_t kSnanV2MaxTotalExtractedStringBytes = 32ull << 20u;
    inline constexpr float kSnanV2DefaultPinnedKeptError = 100.0f; // Matches DistantSun::keptError

    // Relative to the separate v2 directory. A rest pose keeps the same
    // NIF hash across extraction changes, so its sibling also names the recipe.
    [[nodiscard]] std::filesystem::path SnanV2Sibling(std::filesystem::path v1);

    enum SnanV2ContainerFlags : std::uint32_t
    {
        kSnanV2FlagNone = 0u,
        kSnanV2FlagSnappedPositions = 1u << 0u,
        kSnanV2FlagRecomputedSnappedCones = 1u << 1u,
        kSnanV2FlagHasOptionalSections = 1u << 2u,
        kSnanV2FlagKnownMask = kSnanV2FlagSnappedPositions |
                               kSnanV2FlagRecomputedSnappedCones |
                               kSnanV2FlagHasOptionalSections
    };

    enum SnanV2SectionFlags : std::uint16_t
    {
        kSnanV2SectionOptional = 0u,
        kSnanV2SectionRequired = 1u << 0u
    };

    enum SnanV2SnbcFlags : std::uint32_t
    {
        kSnanV2SnbcFlagNone = 0u,
        kSnanV2SnbcFlagPinnedPrefix = 1u << 0u
    };

    inline constexpr std::uint8_t kSnanV2ProfileHighPrecision = 0u;
    inline constexpr std::uint8_t kSnanV2ProfileBalanced = 1u;
    inline constexpr std::uint8_t kSnanV2ProfileNone = 0xFFu;

    inline constexpr std::uint32_t MakeFourCC(char a, char b, char c, char d) noexcept
    {
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(a)) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b)) << 8u) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c)) << 16u) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(d)) << 24u);
    }

    inline constexpr std::uint32_t kFourCC_SUBM = MakeFourCC('S', 'U', 'B', 'M');
    inline constexpr std::uint32_t kFourCC_MATL = MakeFourCC('M', 'A', 'T', 'L');
    inline constexpr std::uint32_t kFourCC_STRT = MakeFourCC('S', 'T', 'R', 'T');
    inline constexpr std::uint32_t kFourCC_GRPS = MakeFourCC('G', 'R', 'P', 'S');
    inline constexpr std::uint32_t kFourCC_CLST = MakeFourCC('C', 'L', 'S', 'T');
    inline constexpr std::uint32_t kFourCC_BVHN = MakeFourCC('B', 'V', 'H', 'N');
    inline constexpr std::uint32_t kFourCC_SNBC = MakeFourCC('S', 'N', 'B', 'C');
    inline constexpr std::uint32_t kFourCC_RAWG = MakeFourCC('R', 'A', 'W', 'G');
    inline constexpr std::uint32_t kFourCC_VOXL = MakeFourCC('V', 'O', 'X', 'L');
    inline constexpr std::uint32_t kFourCC_TESS = MakeFourCC('T', 'E', 'S', 'S');
    inline constexpr std::uint32_t kFourCC_PART = MakeFourCC('P', 'A', 'R', 'T');
    inline constexpr std::uint32_t kFourCC_SKIN = MakeFourCC('S', 'K', 'I', 'N');

    // -----------------------------------------------------------------------
    // Binary On-Disk & GPU-Ready Structures (exact layout: docs/SNAN_V2_FORMAT.md)
    // -----------------------------------------------------------------------

    struct SnanV2FileHeader
    {
        std::uint32_t magic = kSnanMagic;
        std::uint32_t version = kSnanV2Version;
        std::uint32_t headerSize = kSnanV2HeaderSize;
        std::uint32_t containerFlags = kSnanV2FlagNone;

        std::uint32_t assetFlags = kAssetFlagNone;
        std::int8_t posExp = 0;
        std::uint8_t snbcProfile = kSnanV2ProfileNone;
        std::uint16_t sectionCount = 0u;
        std::uint32_t submeshCount = 0u;
        std::uint32_t materialCount = 0u;

        std::uint32_t groupCount = 0u;
        std::uint32_t clusterCount = 0u;
        std::uint32_t bvhNodeCount = 0u;
        std::uint32_t decodedVertexCount = 0u;

        std::uint32_t decodedTriangleCount = 0u;
        std::uint32_t pinnedRootGroupCount = 0u;
        std::uint32_t pinnedRootClusterCount = 0u;
        std::uint32_t reserved0 = 0u;

        std::uint64_t sectionDirOffset = kSnanV2HeaderSize;
        std::uint64_t totalFileBytes = 0u;
        std::uint64_t sourceHash = 0u;

        float aabbMin[3] = { 0.0f, 0.0f, 0.0f };
        float aabbMax[3] = { 0.0f, 0.0f, 0.0f };
        float boundingSphere[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    };
    static_assert(sizeof(SnanV2FileHeader) == 128);

    struct SnanV2SectionEntry
    {
        std::uint32_t fourCC = 0u;
        std::uint16_t version = 1u;
        std::uint16_t flags = 0u;
        std::uint64_t byteOffset = 0u;
        std::uint64_t byteSize = 0u;
        std::uint32_t itemCount = 0u;
        std::uint32_t itemStride = 0u;
    };
    static_assert(sizeof(SnanV2SectionEntry) == 32);

    struct SnanV2DiskMaterial
    {
        std::uint32_t flags = 0u;
        float alphaThreshold = 0.5f;
        float baseColor[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float specularStrength = 1.0f;
        float glossiness = 32.0f;
        float emissiveMultiple = 0.0f;
        std::uint32_t diffuseOffset = 0u;
        std::uint32_t diffuseLength = 0u;
        std::uint32_t normalOffset = 0u;
        std::uint32_t normalLength = 0u;
        std::uint32_t maskOffset = 0u;
        std::uint32_t maskLength = 0u;
        std::uint32_t envOffset = 0u;
        std::uint32_t envLength = 0u;
    };
    static_assert(sizeof(SnanV2DiskMaterial) == 68);

    struct SnanV2SnbcHeader
    {
        std::uint32_t magic = kBitstreamMagic;
        std::uint32_t version = 1u;
        std::uint32_t groupCount = 0u;
        std::uint32_t clusterCount = 0u;
        std::uint32_t pinnedGroupCount = 0u;
        std::uint32_t pinnedWordCount = 0u;
        std::uint32_t totalPayloadWords = 0u;
        std::uint32_t flags = kSnanV2SnbcFlagPinnedPrefix;
        float pinnedKeptError = kSnanV2DefaultPinnedKeptError;
        std::uint32_t reserved[3] = { 0u, 0u, 0u };
    };
    static_assert(sizeof(SnanV2SnbcHeader) == 48);

    struct SnanV2SnbcGroupSpan
    {
        std::uint32_t wordOffset = 0u;
        std::uint32_t wordCount = 0u;
        std::uint32_t clusterOffset = 0u;
        std::uint32_t clusterCount = 0u;
    };
    static_assert(sizeof(SnanV2SnbcGroupSpan) == 16);

    struct SnanV2SnbcClusterSpan
    {
        std::uint32_t wordOffset = 0u;
        std::uint32_t wordCount = 0u;
    };
    static_assert(sizeof(SnanV2SnbcClusterSpan) == 8);

    struct SnanV2RawGeomHeader
    {
        std::uint32_t version = 1u;
        std::uint32_t vertexCount = 0u;
        std::uint32_t triangleCount = 0u;
        std::uint32_t reserved = 0u;
    };
    static_assert(sizeof(SnanV2RawGeomHeader) == 16);

    // Optional Section A: VOXL (T2 terminal coarse 4x4x4 voxel foliage nodes)
    struct SnanV2VoxelHeader
    {
        std::uint32_t version = 1u;
        std::uint32_t nodeCount = 0u;
        std::uint32_t cellPayloadCount = 0u;
        std::uint32_t flags = 0u;
    };
    static_assert(sizeof(SnanV2VoxelHeader) == 16);

    struct alignas(16) SnanV2VoxelNodeGpu
    {
        std::uint32_t groupIndex = 0u;
        std::uint32_t materialIndex = 0u;
        float aabbMin[3] = { 0.0f, 0.0f, 0.0f };
        float opacityScale = 1.0f;
        float aabbMax[3] = { 0.0f, 0.0f, 0.0f };
        std::uint32_t nodeFlags = 0u;
        std::uint64_t occupancyMask = 0ull;
        std::uint32_t packedAlbedoRgba8 = 0xFFFFFFFFu;
        std::uint32_t packedNormalOct = 0u;
        std::uint32_t payloadOffset = 0u;
        std::uint32_t payloadCount = 0u;
    };
    static_assert(sizeof(SnanV2VoxelNodeGpu) == 64);

    struct SnanV2VoxelCellGpu
    {
        std::uint32_t albedoRgba8 = 0xFFFFFFFFu;
        std::uint32_t normalOct = 0u;
    };
    static_assert(sizeof(SnanV2VoxelCellGpu) == 8);

    // Optional Section B: TESS (T3 tessellation seam flags + worldPerUv + BC4 heightmap refs)
    struct SnanV2TessHeader
    {
        std::uint32_t version = 1u;
        std::uint32_t clusterCount = 0u;
        std::uint32_t heightmapCount = 0u;
        std::uint32_t edgeFlagWordCount = 0u;
        std::uint32_t flags = 0u;
        std::uint32_t reserved[3] = { 0u, 0u, 0u };
    };
    static_assert(sizeof(SnanV2TessHeader) == 32);

    struct alignas(16) SnanV2HeightmapRef
    {
        std::uint32_t pathStringOffset = 0u;
        std::uint32_t pathStringLength = 0u;
        float displacementScale = 0.0f;
        float displacementBias = 0.0f;
        std::uint32_t materialIndex = 0u;
        std::uint32_t texWidth = 0u;
        std::uint32_t texHeight = 0u;
        std::uint32_t flags = 0u;
    };
    static_assert(sizeof(SnanV2HeightmapRef) == 32);

    struct alignas(16) SnanV2ClusterTessGpu
    {
        float worldPerUv = 0.0f;
        float maxDisplacement = 0.0f;
        std::uint32_t edgeFlagWordOffset = 0u;
        std::uint16_t heightmapIndex = 0xFFFFu;
        std::uint16_t clusterTessFlags = 0u;
    };
    static_assert(sizeof(SnanV2ClusterTessGpu) == 16);

    // Optional Section C: PART (T6 inline BVH/DAG partTransformIndex assembly table)
    struct SnanV2PartHeader
    {
        std::uint32_t version = 1u;
        std::uint32_t partCount = 0u;
        std::uint32_t mappingMode = 0u; // 0 = per-cluster, 1 = per-group
        std::uint32_t flags = 0u;
    };
    static_assert(sizeof(SnanV2PartHeader) == 16);

    struct alignas(16) SnanV2PartRecordGpu
    {
        float restTransform3x4[12] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        float boundSphere[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    };
    static_assert(sizeof(SnanV2PartRecordGpu) == 64);

    // Optional Section D: SKIN (T5/T4 sparse 1/2/4-bone skinned stream + source NIF vertexCount)
    struct SnanV2SkinHeader
    {
        std::uint32_t version = 1u;
        std::uint32_t sourceNifVertexCount = 0u;
        std::uint32_t boneCount = 0u;
        std::uint32_t maxInfluencesPerVertex = 4u;
        std::uint32_t clusterCount = 0u;
        std::uint32_t influenceWordCount = 0u;
        std::uint32_t sourceRemapCount = 0u;
        std::uint32_t flags = 0u; // Bit 0: hasSourceVertexRemap
    };
    static_assert(sizeof(SnanV2SkinHeader) == 32);

    struct alignas(16) SnanV2BoneRecord
    {
        std::uint32_t nameStringOffset = 0u;
        std::uint32_t nameStringLength = 0u;
        std::int32_t parentBoneIndex = -1;
        std::uint32_t reserved = 0u;
        float invBindMatrix3x4[12] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        float boneBoundSphere[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    };
    static_assert(sizeof(SnanV2BoneRecord) == 80);

    struct alignas(16) SnanV2ClusterSkinGpu
    {
        std::uint32_t influenceWordOffset = 0xFFFFFFFFu;
        std::uint16_t influenceMode = 0u; // 0=rigid, 1=1-bone, 2=2-bone, 4=4-bone
        std::uint16_t rigidBoneIndex = 0xFFFFu;
        std::uint32_t sourceRemapOffset = 0xFFFFFFFFu;
        std::uint32_t flags = 0u;
    };
    static_assert(sizeof(SnanV2ClusterSkinGpu) == 16);

    // -----------------------------------------------------------------------
    // High-Level In-Memory Optional Extension & Container Representations
    // -----------------------------------------------------------------------

    struct SnanV2VoxelSection
    {
        std::vector<SnanV2VoxelNodeGpu> nodes;
        std::vector<SnanV2VoxelCellGpu> cells;
    };

    struct SnanV2HeightmapEntry
    {
        std::string path;
        float displacementScale = 0.0f;
        float displacementBias = 0.0f;
        std::uint32_t materialIndex = 0u;
        std::uint32_t texWidth = 0u;
        std::uint32_t texHeight = 0u;
        std::uint32_t flags = 0u;
    };

    struct SnanV2TessSection
    {
        std::vector<SnanV2HeightmapEntry> heightmaps;
        std::vector<SnanV2ClusterTessGpu> clusters;
        std::vector<std::uint32_t> edgeFlagWords;
    };

    struct SnanV2PartSection
    {
        std::uint32_t mappingMode = 0u; // 0 = per-cluster, 1 = per-group
        std::vector<SnanV2PartRecordGpu> parts;
        std::vector<std::uint16_t> partIndices; // 0xFFFF = static root / identity
    };

    struct SnanV2BoneEntry
    {
        std::string name;
        std::int32_t parentBoneIndex = -1;
        float invBindMatrix3x4[12] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        float boneBoundSphere[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    };

    struct SnanV2SkinSection
    {
        std::uint32_t sourceNifVertexCount = 0u;
        std::uint32_t maxInfluencesPerVertex = 4u;
        std::vector<SnanV2BoneEntry> bones;
        std::vector<SnanV2ClusterSkinGpu> clusters;
        std::vector<std::uint32_t> influenceWords;
        std::vector<std::uint32_t> sourceRemap; // empty or decodedVertexCount entries
    };

    struct SnanV2Extensions
    {
        std::optional<SnanV2VoxelSection> voxel;
        std::optional<SnanV2TessSection> tess;
        std::optional<SnanV2PartSection> part;
        std::optional<SnanV2SkinSection> skin;

        [[nodiscard]] bool AnyPresent() const noexcept
        {
            return voxel.has_value() || tess.has_value() || part.has_value() || skin.has_value();
        }
    };

    struct SnanV2CookOptions
    {
        BitstreamProfile profile = BitstreamProfile::HighPrecision;
        float pinnedKeptError = kSnanV2DefaultPinnedKeptError;
        bool recomputeSnappedCones = true;
        bool stripAuxCanopyBits = false;
        bool allowRawFallback = false;
    };

    struct SnanV2ConeAuditStats
    {
        std::uint64_t totalClusters = 0u;
        std::uint64_t singleSidedClusters = 0u;
        std::uint64_t doubleSidedOrFoliageClusters = 0u;
        std::uint64_t activeConesReclaimed = 0u; // Single-sided with cutoffS8 < 127
        std::uint64_t disabledCones = 0u;        // Single-sided forced to cutoffS8 == 127
        std::uint64_t apexPushedCount = 0u;
        std::uint64_t cutoffBumpedCount = 0u;
        std::uint64_t conservativeViolations = 0u;

        void Accumulate(const SnanV2ConeAuditStats& o) noexcept
        {
            totalClusters += o.totalClusters;
            singleSidedClusters += o.singleSidedClusters;
            doubleSidedOrFoliageClusters += o.doubleSidedOrFoliageClusters;
            activeConesReclaimed += o.activeConesReclaimed;
            disabledCones += o.disabledCones;
            apexPushedCount += o.apexPushedCount;
            cutoffBumpedCount += o.cutoffBumpedCount;
            conservativeViolations += o.conservativeViolations;
        }
    };

    // Full in-memory representation of a .snan v2 file (SNBC-backed, optional RAWG, optional extensions).
    struct SnanV2EncodedAsset
    {
        SnanAsset metadata; // submeshes, materials, groups, clusters, bvhNodes, bounds, flags, sourceHash (vertices/packedTriangles empty unless hasRawGeom)
        std::uint32_t containerFlags = kSnanV2FlagNone;
        std::int8_t posExp = 0;
        std::uint8_t snbcProfile = kSnanV2ProfileNone;
        std::uint32_t decodedVertexCount = 0u;
        std::uint32_t decodedTriangleCount = 0u;
        std::uint32_t pinnedRootGroupCount = 0u;
        std::uint32_t pinnedRootClusterCount = 0u;

        bool hasSnbc = false;
        float pinnedKeptError = kSnanV2DefaultPinnedKeptError;
        std::uint32_t pinnedWordCount = 0u;
        std::vector<SnanV2SnbcGroupSpan> groupSpans;
        std::vector<SnanV2SnbcClusterSpan> clusterSpans;
        std::vector<std::uint32_t> payloadWords;

        bool hasRawGeom = false; // If true, metadata.vertices & metadata.packedTriangles hold raw geometry

        SnanV2Extensions extensions;
    };

    // Partial load result for zero-reencode runtime streaming (metadata + SNBC tables + pinned prefix only).
    struct SnanV2PartialAsset
    {
        SnanAsset metadata; // vertices/packedTriangles empty (pinned SNBC words live in pinnedWords)
        std::uint32_t containerFlags = kSnanV2FlagNone;
        std::int8_t posExp = 0;
        std::uint8_t snbcProfile = kSnanV2ProfileNone;
        float pinnedKeptError = kSnanV2DefaultPinnedKeptError;
        std::uint32_t decodedVertexCount = 0u;
        std::uint32_t decodedTriangleCount = 0u;
        std::uint32_t pinnedRootGroupCount = 0u;
        std::uint32_t pinnedRootClusterCount = 0u;
        std::uint32_t pinnedWordCount = 0u;
        std::uint32_t totalPayloadWords = 0u;
        std::uint64_t snbcPayloadFileOffset = 0u; // Absolute file offset of payloadWords[0]
        std::uint64_t fileBytes = 0u;
        std::uint64_t bytesRead = 0u;
        std::vector<SnanV2SnbcGroupSpan> groupSpans;
        std::vector<SnanV2SnbcClusterSpan> clusterSpans;
        std::vector<std::uint32_t> pinnedWords; // Exact [0 .. pinnedWordCount) SNBC payload
    };

    // -----------------------------------------------------------------------
    // Shared Core Helpers & Serialization API
    // -----------------------------------------------------------------------

    // Computes pinned group mask: pinned iff root (no cluster refines it) OR groups[g].error > keptError.
    [[nodiscard]] std::vector<std::uint8_t> ComputeSnanV2PinnedGroups(
        const std::vector<SnanGpuGroup>& groups,
        const std::vector<SnanGpuCluster>& clusters,
        float keptError = kSnanV2DefaultPinnedKeptError);

    // Clean-room cook-time exact snapped backface normal cone computation + double-precision conservative verification.
    void ComputeSnappedBackfaceCone(std::span<const SnanGpuVertex> snappedVerts,
                                    std::span<const std::uint32_t> packedTris,
                                    const float sphereCenter[3],
                                    float sphereRadius,
                                    bool disableCone,
                                    float outApex[3],
                                    std::uint32_t& outPackedCone,
                                    bool* outApexPushed = nullptr,
                                    bool* outCutoffBumped = nullptr);

    // Independent double-precision verifier of the exact shader backface cone inequality (NaniteCullCS.hlsl:885).
    // Returns true iff cutoffS8 == 127 OR every non-degenerate triangle satisfies dot(apex - p, n) <= 0
    // AND dot(n, axisHat) > 0 AND cutoffS8/127 >= |axis_q| * sin(theta_max).
    [[nodiscard]] bool VerifyBackfaceConeConservative(std::span<const SnanGpuVertex> verts,
                                                      std::span<const std::uint32_t> packedTris,
                                                      const float apex[3],
                                                      std::uint32_t packedCone) noexcept;

    // Converts a validated .snan v1 SnanAsset into a .snan v2 SnanV2EncodedAsset with cook-time SNBC pages
    // and exact recomputed snapped bounds & backface normal cones.
    [[nodiscard]] bool BuildSnanV2FromAsset(const SnanAsset& srcV1,
                                            SnanV2EncodedAsset& outV2,
                                            const SnanV2CookOptions& options = {},
                                            const SnanV2Extensions* extensions = nullptr,
                                            SnanV2ConeAuditStats* outConeStats = nullptr,
                                            std::string* outError = nullptr);

    // Serializes a .snan v2 container into a contiguous byte buffer (16-byte aligned sections, zero pad).
    [[nodiscard]] bool WriteSnanV2Bytes(const SnanV2EncodedAsset& asset,
                                        std::vector<std::uint8_t>& outBytes,
                                        std::string* outError = nullptr);

    // Atomically validates & writes a .snan v2 file to disk.
    [[nodiscard]] bool SaveSnanV2File(const std::filesystem::path& path,
                                      const SnanV2EncodedAsset& asset,
                                      std::string* outError = nullptr);

    // Strict fail-closed full validator for raw .snan v2 bytes (docs/SNAN_V2_FORMAT.md §2-§3).
    [[nodiscard]] bool ValidateSnanV2Bytes(std::span<const std::uint8_t> bytes,
                                           SnanV2FileHeader* outHeader = nullptr,
                                           std::string* outError = nullptr);

    // Strict fail-closed full loader for .snan v2 bytes / file.
    [[nodiscard]] bool LoadSnanV2Bytes(std::span<const std::uint8_t> bytes,
                                       SnanV2EncodedAsset& outV2,
                                       std::string* outError = nullptr);
    [[nodiscard]] bool LoadSnanV2File(const std::filesystem::path& path,
                                      SnanV2EncodedAsset& outV2,
                                      std::string* outError = nullptr);

    // Decodes a validated SnanV2EncodedAsset into a standard uncompressed SnanAsset.
    [[nodiscard]] bool DecodeSnanV2ToAsset(const SnanV2EncodedAsset& v2,
                                           SnanAsset& outAsset,
                                           const BitstreamCanopyParams* canopy = nullptr,
                                           std::string* outError = nullptr);

    // Convenience: loads & decodes a .snan v2 file straight into a standard SnanAsset.
    [[nodiscard]] bool LoadSnanV2AsAsset(const std::filesystem::path& path,
                                         SnanAsset& outAsset,
                                         std::string* outError = nullptr);

    // Partial zero-reencode loader: reads metadata + SNBC tables + pinned prefix [0 .. pinnedWordCount),
    // enforcing pinnedKeptError <= maxAcceptedKeptError and validating all pinned cluster bitstreams.
    [[nodiscard]] bool LoadSnanV2MetadataAndRoots(const std::filesystem::path& path,
                                                  SnanV2PartialAsset& outPartial,
                                                  float maxAcceptedKeptError = kSnanV2DefaultPinnedKeptError,
                                                  std::string* outError = nullptr);

    // Reads the first 8 bytes of a .snan / .snan2 file to inspect version (1 or 2).
    [[nodiscard]] bool ProbeSnanFileVersion(const std::filesystem::path& path,
                                            std::uint32_t& outVersion,
                                            std::string* outError = nullptr);
} // namespace snan
