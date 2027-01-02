#pragma once

#include "core/SnanFormat.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace snan
{
    // -----------------------------------------------------------------------
    // Clean-room Variable-Bit-Rate Cluster Bitstream Format (SNBC v1)
    // Spec: docs/NANITE_BITSTREAM_COMPRESSION.md
    // -----------------------------------------------------------------------
    inline constexpr std::uint32_t kBitstreamMagic = 0x43424E53u; // "SNBC"
    inline constexpr std::uint32_t kBitstreamVersion = 1u;
    inline constexpr std::uint32_t kBitstreamMaxVertices = 128u;
    inline constexpr std::uint32_t kBitstreamMaxTriangles = 128u;
    inline constexpr std::int8_t kBitstreamMinPosExp = -24;
    inline constexpr std::int8_t kBitstreamMaxPosExp = 24;
    inline constexpr std::int8_t kBitstreamMinUvExp = -16;
    inline constexpr std::int8_t kBitstreamMaxUvExp = 12;
    inline constexpr std::int32_t kBitstreamMaxQuantCoord = 8388608; // 2^23 (exact int32 -> float32)
    inline constexpr std::uint32_t kBitstreamMaxPosBits = 25u;
    inline constexpr std::uint32_t kBitstreamMaxOctBits = 16u;
    inline constexpr std::uint32_t kBitstreamMaxUvBits = 16u;
    inline constexpr std::uint32_t kBitstreamMaxColorBits = 8u;
    inline constexpr std::uint32_t kBitstreamMaxIndexBits = 4096u;
    inline constexpr std::uint32_t kBitstreamMaxPageClusters = 65536u;
    inline constexpr std::uint32_t kBitstreamMaxPageWords = 16u << 20u; // 64 MiB safety cap
    inline constexpr std::uint32_t kBitstreamFixedClusterHeaderWords = 10u;
    inline constexpr std::uint32_t kBitstreamDefaultAuxBase = 0x0000FF00u;

    inline constexpr std::uint32_t kBitstreamDecodeFlagPatchCluster = 1u << 0u;

    // 64-byte GPU command record (exact 1:1 layout with BitstreamDecodeCmd in NaniteBitstreamDecodeCS.hlsl).
    struct alignas(16) BitstreamDecodeCmdGpu
    {
        std::uint32_t clusterIndex = 0u;
        std::uint32_t dstVertexOffset = 0u;
        std::uint32_t dstTriangleOffset = 0u;
        std::uint32_t srcWordOffset = 0u;

        std::uint32_t srcWordLimit = 0u;
        std::uint32_t dstVertexCapacity = 0u;
        std::uint32_t dstTriangleCapacity = 0u;
        std::uint32_t flags = 0u;

        float canopyCenter[3] = { 0.0f, 0.0f, 0.0f };
        float canopyDensity = 0.0f;

        float canopyInverse[3] = { 0.0f, 0.0f, 0.0f };
        float pad0 = 0.0f;
    };
    static_assert(sizeof(BitstreamDecodeCmdGpu) == 64);

    // Optional runtime TreeCanopy parameters (applied identically on CPU reference & GPU compute decoder).
    struct BitstreamCanopyParams
    {
        float center[3] = { 0.0f, 0.0f, 0.0f };
        float inverse[3] = { 0.0f, 0.0f, 0.0f };
        float density = 0.0f;
    };

    enum class BitstreamProfile : std::uint8_t
    {
        HighPrecision = 0, // 10b leaf / 9b coarse normals, 8b tangents, scale-adaptive 2^-11 UVs
        Balanced = 1,      // 10b leaf / 9b coarse normals, 7b tangents, scale-adaptive 2^-11 UVs
    };

    struct BitstreamEncodeConfig
    {
        BitstreamProfile profile = BitstreamProfile::HighPrecision;
        // Strip upper 16 canopy bits before encoding so aux stays 1-bit/constant when GPU applies TreeCanopy.
        bool stripAuxCanopyBits = false;
    };

    struct BitstreamClusterStats
    {
        std::uint64_t clusterCount = 0u;
        std::uint64_t vertexCount = 0u;
        std::uint64_t triangleCount = 0u;
        std::uint64_t headerWords = 0u;
        std::uint64_t payloadWords = 0u;
        std::uint64_t posBits = 0u;
        std::uint64_t normalBits = 0u;
        std::uint64_t tangentBits = 0u;
        std::uint64_t uvBits = 0u;
        std::uint64_t colorBits = 0u;
        std::uint64_t auxBits = 0u;
        std::uint64_t indexBits = 0u;
        std::uint64_t padBits = 0u;
        std::uint64_t stripHits = 0u;

        void Accumulate(const BitstreamClusterStats& other) noexcept
        {
            clusterCount += other.clusterCount;
            vertexCount += other.vertexCount;
            triangleCount += other.triangleCount;
            headerWords += other.headerWords;
            payloadWords += other.payloadWords;
            posBits += other.posBits;
            normalBits += other.normalBits;
            tangentBits += other.tangentBits;
            uvBits += other.uvBits;
            colorBits += other.colorBits;
            auxBits += other.auxBits;
            indexBits += other.indexBits;
            padBits += other.padBits;
            stripHits += other.stripHits;
        }
    };

    // Exact IEEE-754 power-of-two float32 (2^exp, exp in [-126, +127]).
    [[nodiscard]] float BitstreamPowerOfTwoFloat(std::int32_t exp) noexcept;

    // Computes ONE asset-wide crack-free power-of-two grid exponent E in [-24, +24].
    // Rejects assets with non-finite bounds/vertices or coordinates exceeding 2^23 * 2^24.
    [[nodiscard]] bool ComputeAssetPositionExponent(const SnanAsset& asset, std::int8_t& outPosExp,
                                                    std::string* outError = nullptr);

    // Snaps vertex positions in-place onto the exact 2^posExp grid (matching decoder bit-for-bit).
    // Rejects non-finite positions or quantized coordinates outside [-2^23, +2^23].
    [[nodiscard]] bool SnapVerticesToPositionGrid(std::span<SnanGpuVertex> vertices, std::int8_t posExp,
                                                  std::string* outError = nullptr);

    // Strictly conservative culling bounds & cone update for a snapped asset (spec §2.4 items 1-4):
    // inflates cluster/submesh/asset AABBs by halfStep = 2^(E-1), cluster/group/BVH/asset spheres by
    // rDelta = sqrt(3)/2 * 2^E, and sets packedCone cutoffS8 = 127 when cones are not recomputed.
    void ApplySnappedBoundsInflation(SnanAsset& asset, std::int8_t posExp) noexcept;

    // Encodes one cluster into a self-describing, word-aligned SNBC v1 cluster record.
    [[nodiscard]] bool EncodeClusterBitstream(std::span<const SnanGpuVertex> vertices,
                                              std::span<const std::uint32_t> packedTriangles,
                                              std::int8_t posExp,
                                              std::uint8_t lodLevel,
                                              const BitstreamEncodeConfig& config,
                                              std::vector<std::uint32_t>& outWords,
                                              BitstreamClusterStats* outStats = nullptr,
                                              std::string* outError = nullptr);

    // Strict fail-closed validation of a single cluster record (header, padding, every vertex, full index decode).
    [[nodiscard]] bool ValidateClusterBitstream(std::span<const std::uint32_t> words,
                                                std::uint32_t* outVertexCount = nullptr,
                                                std::uint32_t* outTriangleCount = nullptr,
                                                std::uint32_t* outClusterWords = nullptr,
                                                std::string* outError = nullptr);

    // Deterministic CPU reference decoder (bit-exact with NaniteBitstreamDecodeCS.hlsl).
    [[nodiscard]] bool DecodeClusterBitstream(std::span<const std::uint32_t> words,
                                              std::vector<SnanGpuVertex>& outVertices,
                                              std::vector<std::uint32_t>& outTriangles,
                                              const BitstreamCanopyParams* canopy = nullptr,
                                              std::string* outError = nullptr);

    // Packs N pre-encoded cluster records into an SNBC v1 page (header + offset table + back-to-back clusters).
    [[nodiscard]] bool BuildClusterBitstreamPage(std::span<const std::vector<std::uint32_t>> clusterRecords,
                                                 std::vector<std::uint32_t>& outPageWords,
                                                 std::string* outError = nullptr);

    // Strict fail-closed page validator (header, back-to-back offset table, every cluster record).
    [[nodiscard]] bool ValidateClusterBitstreamPage(std::span<const std::uint32_t> pageWords,
                                                    std::uint32_t* outClusterCount = nullptr,
                                                    std::string* outError = nullptr);

    // Decodes every cluster in a validated SNBC v1 page.
    [[nodiscard]] bool DecodeClusterBitstreamPage(std::span<const std::uint32_t> pageWords,
                                                  std::vector<std::vector<SnanGpuVertex>>& outVerticesPerCluster,
                                                  std::vector<std::vector<std::uint32_t>>& outTrianglesPerCluster,
                                                  const BitstreamCanopyParams* canopy = nullptr,
                                                  std::string* outError = nullptr);

    // Convenience helper: encodes all clusters of an SnanAsset into a single SNBC v1 page using one asset-wide posExp.
    // If fixedPosExp is non-null, encodes strictly on *fixedPosExp (caller MUST compute posExp once before snapping
    // roots or calling ApplySnappedBoundsInflation so roots and encoded children share the exact same grid).
    [[nodiscard]] bool EncodeAssetToBitstreamPage(const SnanAsset& asset,
                                                  const BitstreamEncodeConfig& config,
                                                  std::vector<std::uint32_t>& outPageWords,
                                                  std::int8_t* outPosExp = nullptr,
                                                  BitstreamClusterStats* outTotals = nullptr,
                                                  std::string* outError = nullptr,
                                                  const std::int8_t* fixedPosExp = nullptr);
} // namespace snan
