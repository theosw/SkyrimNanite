#pragma once

// SkyrimNanite - self-contained D3D11.1 GPU-driven Nanite renderer.
//
// * Headless (offscreen, for Catch2 GPU tests / --benchmark) or swapchain (interactive viewer) mode.
// * External mode (SkyrimNanite.dll): borrows Skyrim's live device + immediate context, renders the distant world
//   into private Reverse-Z targets and composites it into Skyrim's own G-buffer / depth-stencil
//   (RenderIntoExternalTargets).
// * Any number of SnanAssets are packed into unified GPU buffers; instances reference them by index.
// * Per frame: 2-phase GPU culling (previous-frame Hi-Z, then current-frame Hi-Z re-test), DAG cut,
//   per-material-bucket triangle compaction and ONE DrawInstancedIndirect per bucket per phase.
// * GPU paged geometry streaming: pinned root DAG groups + a fixed LRU pool. Non-root groups come either from a CPU
//   backing store (in-memory assets) or straight from the .snan files on disk (disk-backed assets, read by a
//   background DiskPageLoader thread; the render thread never touches the disk).
// * Optional GPU distant grass (Stage 2e-B): sliding window of NGIO grass instances around the camera, one cull
//   dispatch + ONE DrawInstancedIndirect into the same Reverse-Z distant targets as the Nanite world.

#include "core/SgrsFormat.h"
#include "pipeline/GrassLod.h"
#include "viewer/TerrainLighting.h"
#include "viewer/DistantSun.h"
#include "viewer/LandPass.h"
#include "viewer/VirtualTerrainPass.h"
#include "viewer/TreeCanopy.h"
#include "viewer/PersistentRefCandidate.h"
#include "viewer/GrassLeaving.h"
#include "viewer/ObjectPlacement.h"
#include "viewer/NativeLighting.h"
#include "viewer/NativeNearShadows.h"
#include "viewer/MaterialStreamCache.h"
#include "viewer/CompactPoolAllocator.h"
#include "core/ClusterBitstreamCodec.h"
#include "core/SnanFormat.h"
#include "core/SnanV2Format.h"

#include <DirectXMath.h>
#include <d3d11_1.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <string>
#include <unordered_map>
#include <vector>

namespace snan::world
{
    struct FxCatalog;
    struct EmittanceCatalog;
    struct ParentCatalog;
}

namespace snan::viewer
{
    struct PreparedSunDagShaders;
    struct PreparedSunDagShadersDeleter { void operator()(PreparedSunDagShaders* p) const noexcept; };
    using PreparedSunDagShadersPtr = std::unique_ptr<PreparedSunDagShaders, PreparedSunDagShadersDeleter>;

    struct PreparedSwRasterShaders;
    struct PreparedSwRasterShadersDeleter { void operator()(PreparedSwRasterShaders* p) const noexcept; };
    using PreparedSwRasterShadersPtr = std::unique_ptr<PreparedSwRasterShaders, PreparedSwRasterShadersDeleter>;
    using Microsoft::WRL::ComPtr;
    class DiskPageLoader;
    struct PhotoTextureDraw;

    // ------------------------------------------------------------------------------------------
    // Constants mirrored in Shaders/NaniteCommon.hlsli
    // ------------------------------------------------------------------------------------------
    inline constexpr std::uint32_t kMaxMaterialBuckets = 64u;
    inline constexpr std::uint32_t kDispatchRowGroups = 32768u;
    inline constexpr std::uint32_t kInvalidCell = 0xFFFFFFFFu;
    inline constexpr std::uint32_t kMaxClusterIndex = 0x00FFFFFFu;
    inline constexpr std::uint32_t kMaxDagLevels = 32u;
    inline constexpr std::uint32_t kQueryRingSize = 4u;
    // Live Skyrim exterior window (snan::skse::ActiveCellMask): 256 x 256 cells, one bit each.
    inline constexpr std::uint32_t kCellGridSide = 256u;
    inline constexpr std::uint32_t kCellMaskWords = kCellGridSide * kCellGridSide / 32u;
    inline constexpr std::uint32_t kMaterialSliceShift = 16u;
    inline constexpr std::uint32_t kMaxDiffuseSlice = 0xFFFFu;
    // GPU paged geometry streaming: the Stats raw UAV holds the kStatCount counters, then RequestedGroupBits[words],
    // then UsedGroupBits[words] (1 bit per DAG group each). Mirrored as STREAM_FEEDBACK_BASE in NaniteCommon.hlsli.
    inline constexpr std::uint32_t kStreamFeedbackBaseBytes = 72u;
    inline constexpr std::uint32_t kNoDiskFile = 0xFFFFFFFFu;
    inline constexpr std::uint32_t kOverflowDecodedCache = 32u; // Mirrors NaniteDecodedCacheCS.hlsl OVERFLOW_DECODED_CACHE
    inline constexpr std::uint32_t kTier1BlockWords = 4u;       // 16-byte blocks for Tier-1 compressed SNBC VRAM allocator
    // GPU distant grass: every visible grass instance emits ceil(triangles / kGrassChunkTriangles) chunk records, drawn
    // by ONE DrawInstancedIndirect with 3 * kGrassChunkTriangles vertices per instance. Mirrored in NaniteGrass.hlsl.
    inline constexpr std::uint32_t kGrassChunkTriangles = 32u;
    inline constexpr std::uint32_t kGrassMaxChunksPerMesh = 255u;
    inline constexpr std::uint32_t kGrassStatCount = 16u;

    // ActiveCellMask bit index of an exterior cell; kInvalidCell (always visible) outside the 256x256 window.
    [[nodiscard]] constexpr std::uint32_t CellGridIndex(std::int32_t cellX, std::int32_t cellY) noexcept
    {
        constexpr std::int32_t half = static_cast<std::int32_t>(kCellGridSide / 2u);
        if (cellX < -half || cellX >= half || cellY < -half || cellY >= half) {
            return kInvalidCell;
        }
        return static_cast<std::uint32_t>((cellY + half) * static_cast<std::int32_t>(kCellGridSide) + (cellX + half));
    }

    namespace ws
    {
        inline constexpr std::uint32_t kP1Chunks = 0u;
        inline constexpr std::uint32_t kP2Chunks = 4u;
        inline constexpr std::uint32_t kP1Candidates = 8u;
        inline constexpr std::uint32_t kP2Candidates = 12u;
        inline constexpr std::uint32_t kP1Survivors = 16u;
        inline constexpr std::uint32_t kP2Survivors = 20u;
        inline constexpr std::uint32_t kP2Instances = 24u;
        inline constexpr std::uint32_t kP1TotalTris = 28u;
        inline constexpr std::uint32_t kSwTotal = 32u;
        inline constexpr std::uint32_t kCoverageArgs = kSwTotal + 4u;
        inline constexpr std::uint32_t kSwMaskedArgs = kCoverageArgs;
        inline constexpr std::uint32_t kCoverageLimit = kCoverageArgs + 12u;
        inline constexpr std::uint32_t kSwMaskedTotal = 52u;
        inline constexpr std::uint32_t kBucketTris = 64u;
        static_assert(kCoverageLimit + 4u <= kSwMaskedTotal);
        static_assert(kSwMaskedTotal + 4u <= kBucketTris);
        inline constexpr std::uint32_t kBucketBase = 576u;
        inline constexpr std::uint32_t kSizeBytes = 1088u;
        static_assert(kMaxMaterialBuckets == 64u); // six bucket bits plus two coverage flags
        static_assert(kBucketBase + 2u * kMaxMaterialBuckets * 4u == kSizeBytes);
    }

    namespace args
    {
        inline constexpr std::uint32_t kP1GroupCull = 0u;
        inline constexpr std::uint32_t kP1ClusterCull = 12u;
        inline constexpr std::uint32_t kP1Emit = 24u;
        inline constexpr std::uint32_t kP2InstanceCull = 36u;
        inline constexpr std::uint32_t kP2GroupCull = 48u;
        inline constexpr std::uint32_t kP2ClusterCull = 60u;
        inline constexpr std::uint32_t kP2Emit = 72u;
        inline constexpr std::uint32_t kMaxIndexWindows = 8u;
        inline constexpr std::uint32_t kSecondIndexWindowEmit = 84u;
        inline constexpr std::uint32_t kDrawBase = kSecondIndexWindowEmit + 12u * (kMaxIndexWindows - 1u);
        inline constexpr std::uint32_t kSwDepth = kDrawBase + kMaxIndexWindows * kMaxMaterialBuckets * 20u;
        inline constexpr std::uint32_t kSizeBytes = kSwDepth + 12u;
    }

    enum StatIndex : std::uint32_t
    {
        kStatVisibleInstances = 0,
        kStatDagSelectedClusters = 1,
        kStatHiZCulledClusters = 2,
        kStatConeCulledClusters = 3,
        kStatFrustumCulledClusters = 4,
        kStatVisibleTriangles = 5,
        kStatPhase2RescuedClusters = 6,
        kStatDrawnClusters = 7,
        kStatHiZCulledInstances = 8,
        kStatCellCulledInstances = 9,
        kStatFrustumCulledInstances = 10,
        kStatLodLevelSum = 11,
        kStatCandidateClusters = 12,
        kStatPhase1DeferredClusters = 13,
        kStatPhase2RescuedInstances = 14,
        kStatOverflowFlags = 15,
        kStatSoftwareClusters = 16,
        kStatSoftwareTriangles = 17,
        kStatCount = 18
    };
    static_assert(kStatCount * sizeof(std::uint32_t) == kStreamFeedbackBaseBytes);

    enum class DebugMode : std::uint32_t
    {
        Lit = 0,
        ClusterId = 1,
        LodLevel = 2,
        Normals = 3,
        Overdraw = 4,
        Wireframe = 5,
        Raster = 6,
        Triangles = 7
    };

    enum InstanceFlags : std::uint32_t
    {
        kInstanceFlagNone = 0u,
        kInstanceFlagNonUniformScale = 1u << 0u,
        kInstanceFlagFoliageTransition = 1u << 1u,
        kInstanceFlagTreePlacement = 1u << 2u,
        kInstanceFlagAnimated = 1u << 3u,
        kInstanceFlagFullLod = 1u << 4u,
        kInstanceFlagShadowOverlap = 1u << 5u, // Eligible for a shadow-only copy just inside the grid.
        kInstanceFlagTreeSway = 1u << 6u,      // Any TREE placement, including bare/winter trees.
        kInstanceFlagEmittanceShift = 8u
    };

    // ------------------------------------------------------------------------------------------
    // GPU structures (bit-exact with NaniteCommon.hlsli)
    // ------------------------------------------------------------------------------------------
    struct NaniteInstanceGpu
    {
        float world0[4];
        float world1[4];
        float world2[4];
        float normal0[4]; // normal0/1/2.w = encoded snow projection (two floats) and determinant sign
        float normal1[4];
        float normal2[4];
        float maxScale;
        std::uint32_t assetIndex;
        std::uint32_t materialBase;
        std::uint32_t materialCount;
        std::uint32_t treeSupportSplit; // See TreeSupport.h.
        std::uint32_t flags;
        std::uint32_t originalOffset; // range of unsimplified cluster IDs in SortedGroups (static uploads)
        std::uint32_t originalCount;
    };
    static_assert(sizeof(NaniteInstanceGpu) == 128);

    // Phase one can reject an instance without reading transforms or materials.
    struct InstanceBoundsGpu
    {
        float worldSphere[4];
        std::uint32_t cellIndex;
        std::uint32_t condition;
    };
    static_assert(sizeof(InstanceBoundsGpu) == 24);

    struct NaniteAssetGpu
    {
        float aabbMin[3];
        std::uint32_t levelOffset;
        float aabbMax[3];
        std::uint32_t levelCount;
        float lodSphere[4];
        std::uint32_t groupOffset;
        std::uint32_t groupCount;
        std::uint32_t clusterOffset;
        std::uint32_t clusterCount;
    };
    static_assert(sizeof(NaniteAssetGpu) == 64);

    struct NaniteLevelGpu
    {
        std::uint32_t groupListOffset;
        std::uint32_t groupCount;
        float maxGroupError;
        float minRefinedError;
    };
    static_assert(sizeof(NaniteLevelGpu) == 16);

    struct NaniteMaterialGpu
    {
        float baseColor[4];
        std::uint32_t flags;            // low 16: SnanMaterialFlags, high 16: diffuse Texture2DArray slice
        std::uint16_t bucket;
        std::uint16_t normalSlice; // upper half of the HLSL bucketAndNormal word, 0 = geometric normal
        float alphaThreshold;
        std::uint32_t specGlossHalf;    // f16x2 (specularStrength, glossiness)
    };
    static_assert(sizeof(NaniteMaterialGpu) == 32);

    using AmbientRows = std::array<DirectX::XMFLOAT4, 3>; // RGB rows, scaled world XYZ then bias
    static_assert(sizeof(AmbientRows) == 48);

    struct NaniteFrameConstants
    {
        DirectX::XMFLOAT4X4 viewProj;       // row_major, row-vector convention (v * M)
        DirectX::XMFLOAT4X4 prevViewProj;
        DirectX::XMFLOAT4 frustumPlanes[6];
        DirectX::XMFLOAT3 cameraPos;
        float projY;
        float zNear;
        float zFar;
        float screenWidth;
        float screenHeight;
        float errorThresholdPx;
        std::uint32_t reverseZ;
        std::uint32_t enableHiZ;
        std::uint32_t enableBackfaceCone;
        std::uint32_t debugMode;
        std::uint32_t prevHiZValid;
        std::uint32_t hizMipCount;
        std::uint32_t instanceCount;
        DirectX::XMFLOAT3 sunDir;
        float fogDensity;
        DirectX::XMFLOAT3 sunColor;
        float ambientStrength;
        DirectX::XMFLOAT3 skyColor;
        std::uint32_t fogMode;          // 0 = exponential (viewer), 1 = Skyrim BSFogProperty
        DirectX::XMFLOAT3 groundColor;
        float fogNear;
        DirectX::XMFLOAT3 fogColor;     // exponential fog color / Skyrim fog near color
        float fogFar;
        DirectX::XMFLOAT3 fogFarColor;
        float fogPower;
        DirectX::XMFLOAT4 clipPlane;
        std::uint32_t chunkCapacity;
        std::uint32_t candidateCapacity;
        std::uint32_t survivorCapacity;
        std::uint32_t visibleTriCapacity;
        std::uint32_t phase2InstanceCapacity;
        std::uint32_t enableClipPlane;
        float fogClamp;
        float terrainBlend;
        std::uint32_t streamingEnabled;         // 1: GroupResidentBits gate the DAG cut + streaming feedback
        std::uint32_t streamGroupWords;         // uint words per group bitmask
        std::uint32_t assetResidentWordOffset;  // first asset "fully resident" word in the residency buffer
        std::uint32_t useAmbientMatrix;
        AmbientRows ambientMatrix;
        DirectX::XMFLOAT4 terrainScaleBias;
        DirectX::XMFLOAT4 windowGlow;
        std::uint32_t instanceMaskWordOffset;   // word offset in CellMask for per-instance visibility bits (0 = disabled)
        float nativeDetail;
        std::uint32_t geometryOptions;       // bit 0: wide detail, bit 1: prediction, bit 2: object handoff
        std::uint32_t hasDistantSun;
        DistantSun::Projection distantSun;
        float dissolveWeight;
        std::uint32_t inspectionMode; // final framebuffer palette, independent of culling
        float distantSunBlend;        // from distantSunPrevious to distantSun, 1 = only the current map
        float treeSwayDisableDist;    // UE 5.8 WPO disable distance (world units, 0 = disabled / FramePad1)
        DistantSun::Projection distantSunPrevious;
        DirectX::XMFLOAT4 treeWind;      // xy = normalized wind dir, z = amplitude (world units, 0 = off), w = time (s)
        DirectX::XMFLOAT4 foliageColorAdjust{ 1.f, 1.f, 1.f, 1.f }; // x = treeBright, y = treeSat, z = grassBright, w = grassSat
        DirectX::XMFLOAT4 objectColorAdjust{ 1.f, 1.f, 0.f, 0.f };  // x = objectBright, y = objectSat, zw = unused
    };
    static_assert(sizeof(NaniteFrameConstants) % 16 == 0);
    static_assert(sizeof(NaniteFrameConstants) == 736);

    // Captured from the same frame's unmodified BSFogProperty and standard-Z
    // projection. Inputs only live across the synchronous late draw.
    struct NativeFogInput
    {
        struct Constants {
            DirectX::XMFLOAT4 nearColorDistance{};
            DirectX::XMFLOAT4 farColorDistance{};
            DirectX::XMFLOAT4 curve{};  // power, clamp, projection A/B (distance = B / (A - depth))
            DirectX::XMFLOAT4 sunViewAmount{}; // normalized toward-sun in composite view space. Zero w keeps native repair.
            DirectX::XMFLOAT4 sunColor{};
            DirectX::XMFLOAT4 ambientBase{};
        } constants;
        ID3D11ShaderResourceView* views[4]{};  // native t0, t1, t3, t4
    };
    static_assert(offsetof(NativeFogInput::Constants, sunViewAmount) == 48);
    static_assert(sizeof(NativeFogInput::Constants) == 96);

    struct NaniteCompositeConstants
    {
        DirectX::XMFLOAT4X4 invViewProjRel;
        DirectX::XMFLOAT4X4 skyViewProjRel;
        DirectX::XMFLOAT4X4 skyCurUnjitteredRel;
        DirectX::XMFLOAT4X4 skyPrevUnjitteredRel;
        DirectX::XMFLOAT4X4 worldToView;
        float viewportOrigin[2];
        float viewportSize[2];
        float maxDepth;
        float sourceScale[2];
        float minDepth;
        DirectX::XMFLOAT4 lodWaterDepth; // depth at NDC (x,y,1), tolerance in w or 0 if unknown
        std::uint32_t grassOnly;
        std::uint32_t padding[3]; // padding[0]: 1 when main target is DXGI_FORMAT_R11G11B10_FLOAT
        DirectX::XMFLOAT4 screenShade;  // sun shadow strength, occlusion exponent, scene depth a and b
        DirectX::XMFLOAT4 screenSun;    // towards the sun, pixels per unit at view depth 1
        DirectX::XMFLOAT4 privateDepth; // private depth a and b, z = 1 with the sun map
        DistantSun::Projection shadeSun; // camera-relative
        DirectX::XMFLOAT4 cellWaterEye;   // world-space eye, depth tolerance in w or 0 without a table
        DirectX::XMFLOAT4 cellWaterDepth; // native depth is 1 + x + y / view depth
    };
    static_assert(sizeof(NaniteCompositeConstants) == 528);

    // Grass mesh descriptor (48 bytes, mirrors GrassMesh in NaniteGrass.hlsl).
    struct GrassMeshGpu
    {
        // Keep the indexed source VS fields in one contiguous load.
        std::uint32_t vertexOffset;
        std::uint32_t diffuseSlice;
        float alphaThreshold;
        std::uint32_t indexOffset;
        std::uint32_t triangleCount;
        float boundingRadius;
        std::uint32_t chunkCount;
        std::uint32_t topology; // low half the source draw, high half the thinned draw or zero
        std::uint32_t lodSlice; // one-based slice in byte 0, two mip alpha drops in bytes 1/2; zero keeps source
        float lodRadius, lodZCenter, lodHalfHeight;
        std::uint32_t materialFlags; // kSgrsMesh*
    };
    static_assert(sizeof(GrassMeshGpu) == 52);
    static_assert(offsetof(GrassMeshGpu, alphaThreshold) == 8);
    static_assert(offsetof(GrassMeshGpu, boundingRadius) == 20);
    static_assert(offsetof(GrassMeshGpu, lodSlice) == 32);

    struct GrassConstants
    {
        float maxDistance;
        float fadeStart;
        float nativeLimit;
        std::uint32_t workgroupCount;
        std::uint32_t chunkCapacity;
        std::uint32_t hizValid;
        std::uint32_t meshCount;
        std::uint32_t topologyCount;
        DirectX::XMFLOAT4 pixelToNdc;
        float fullDistance;
        float thinPixels; // plants with a smaller radius on screen use the thinned draw, zero disables
        std::uint32_t leavingCount;
        std::uint32_t mipBiasIndex;
        std::uint32_t leaving[kMaxGrassLeaving]; // cell << 16 | share of its plants still drawn, 16 bit
        float brightnessScale = 1.f;
        float saturationScale = 1.f;
        float pad[2]{};
    };
    static_assert(offsetof(GrassConstants, brightnessScale) == 192);
    static_assert(offsetof(GrassConstants, saturationScale) == 196);
    static_assert(sizeof(GrassConstants) == 208);

    enum GrassStatIndex : std::uint32_t
    {
        kGrassStatTested = 0,
        kGrassStatActiveCellCulled = 1,
        kGrassStatDistanceCulled = 2,
        kGrassStatFrustumCulled = 3,
        kGrassStatHiZCulled = 4,
        kGrassStatVisible = 5,
        kGrassStatChunks = 6,          // requested (may exceed the capacity; the draw is clamped)
        kGrassStatOverflow = 7
    };

    struct NaniteDispatchConstants
    {
        std::uint32_t phase = 1u;
        std::uint32_t params[7] = {};
    };
    static_assert(sizeof(NaniteDispatchConstants) == 32);

    // NaniteDrawCB in NaniteDraw.hlsl, shared by indexed and expanded draws.
    struct NaniteDrawConstants
    {
        std::uint32_t bucket, phase, normalBanks, materialOptions;
        float snowStrength, invCanopyFadeDistance;
        float padding[2]{};
    };
    static_assert(sizeof(NaniteDrawConstants) == 32);

    // ------------------------------------------------------------------------------------------
    // Public API types
    // ------------------------------------------------------------------------------------------
    struct RendererConfig
    {
        std::uint32_t width = 1920u;
        std::uint32_t height = 1080u;
        HWND hwnd = nullptr;                    // nullptr -> headless offscreen renderer
        bool enableDebugLayer = false;
        bool enableTimestamps = true;
        bool profileRaster = false;       // standalone only, including an empty draw outside the timed interval
        bool visibilityOnly = false;      // pin requested single-pass or replay backend in tools
        std::uint32_t chunkCapacity = 1u << 20;            // per phase
        std::uint32_t candidateCapacity = 1u << 22;        // per phase
        std::uint32_t survivorCapacity = 1u << 21;         // per phase
        std::uint32_t visibleTriangleCapacity = 32u << 20; // both phases, 12 bytes per indexed or 8 per non-indexed triangle
        // GPU paged cluster geometry streaming (applied at CommitScene). 0 = static full upload of every vertex and
        // triangle. > 0 = the coarsest (root) DAG groups of every asset stay pinned resident and every finer group
        // streams on demand into a fixed pool of this many MB, uploading at most streamBudgetMBPerFrame per frame.
        std::uint32_t geometryPoolMB = 0;
        std::uint32_t streamBudgetMBPerFrame = 8;
        // Indexed grass reserves one slot per placement and a second for every
        // SLOD-capable tuft. The fallback stores kGrassChunkTriangles per slot.
        std::uint32_t grassChunkCapacity = 9u << 18;
        bool indexedObjects = true; // fall back to vertex pulling if index allocation fails
        bool rebuildFinalHiZ = false; // comparison option for the external renderer
        bool indexedGrass = true;     // hardware vertex reuse across faces of the same grass tuft
        bool collectGrassStats = true; // enable the optional counters and blocking readback for tools
        // Split each phase across a reusable indexed stream. The external renderer
        // also selects smaller windows on cards with up to 12 GiB of dedicated VRAM.
        bool compactWorkBuffers = false;
        std::uint32_t compactIndexWindows = 2;
        bool reuseGrass = false; // Compile the culling that ExternalRenderParams::reuseGrass needs.
        bool unifiedVisBuffer = false; // Opt-in unified SW+HW VisBuffer + 8x8 tiled 4-bin material resolve.
        bool streamedMaterials = false; // Opt-in pure D3D11.0 demand-streamed BC/RGBA material page cache.
        std::uint32_t materialStreamPoolMB = 256u;
        std::uint32_t materialStreamBudgetMBPerFrame = 4u;
        bool gpuBvhCull = false;                 // Opt-in GPU hierarchical BVH traversal over SnanGpuBvhNode forests.
        std::uint32_t gpuBvhMinClusters = 64u;   // Minimum asset cluster count for hybrid GPU BVH routing (0 = all assets).
        bool compactStreamingPool = false;       // Opt-in segregated page-slab geometry streaming pool packing.
        bool naniteBitstreamCompression = false; // Opt-in VBR cluster bitstream compression + SM5.0 GPU transcode-on-stream.
        bool prewarmWpoCutoff = false;           // Opt-in startup prewarm of NANITE_WPO_CUTOFF=1 shaders when TreeSwayDisableDistance > 0.
        bool compressedVramPool = false;         // Opt-in 2-tier compressed GPU VRAM pool (compressed pinned roots + active-cut LRU decoded cache).
        std::uint32_t decodedCacheMB = 32u;      // Tier-2 decoded active-cut GPU LRU cache budget in MiB (range 8..256; 0 B when CompressedVramPool=false).
        // A game hook must not wait for a GPU query to recycle a telemetry slot.
        bool nonblockingReadback = false;
        bool stereoFeedback = false; // Each eye submits a separate geometry feedback index.

        [[nodiscard]] constexpr bool CanRecord(bool pending) const noexcept {
            return !pending || !nonblockingReadback;
        }
        // Fewer indices at a time never lower the triangle limit. They only cost another emission pass
        // over the survivors for every further window that is actually filled. budgetBytes is what the
        // system lets this process use, which other programs can push far below the card's size. Without it
        // (0) only cards with up to 8 GiB change.
        void ApplyIndexBudget(std::uint64_t dedicatedBytes, std::uint64_t budgetBytes = 0) noexcept {
            const bool upTo8Gib = dedicatedBytes <= (8ull << 30);
            const bool upTo12Gib = budgetBytes && (dedicatedBytes <= (12ull << 30) || budgetBytes < (11ull << 30));
            if (!indexedObjects || !dedicatedBytes || !(upTo8Gib || upTo12Gib) || visibleTriangleCapacity <= (16u << 20)) return;
            const std::uint32_t windows = upTo8Gib && visibleTriangleCapacity > (32u << 20) ? 8u : 4u;
            compactIndexWindows = compactWorkBuffers ? std::max(compactIndexWindows, windows) : windows;
            compactWorkBuffers = true;
        }
        [[nodiscard]] constexpr std::uint32_t PhysicalTriangleCapacity() const noexcept {
            return indexedObjects && compactWorkBuffers && compactIndexWindows > 1 && visibleTriangleCapacity ?
                (visibleTriangleCapacity - 1u) / compactIndexWindows + 1u : visibleTriangleCapacity;
        }
    };

    // Disk-backed streaming: the .snan files the renderer may read non-root DAG groups from (index = fileIndex).
    struct DiskBackingStore
    {
        std::vector<std::filesystem::path> files;
    };

    // How one asset is backed on disk. Valid() -> the asset is PARTIAL: only the clusters of its root DAG groups
    // (groups no cluster refines) reference SnanAsset::vertices / packedTriangles (compacted, roots only); every
    // other cluster keeps its .snan file-local vertexOffset / triangleOffset and is read from disk on demand.
    // Requires geometry streaming (CommitScene fails for partial assets with a zero pool).
    struct SnanDiskSource
    {
        std::uint32_t fileIndex = kNoDiskFile;
        std::uint64_t vertexSectionOffset = 0;      // file byte offset of vertices[0] (.snan v1)
        std::uint64_t triangleSectionOffset = 0;    // file byte offset of packedTriangles[0] (.snan v1)
        std::uint32_t fileVertexCount = 0;
        std::uint32_t fileTriangleCount = 0;
        // Opt-in .snan v2 zero-reencode fields (empty / 0 B heap when .snan v1).
        bool isSnanV2 = false;
        bool snanV2RecomputedCones = false;
        std::int8_t snanV2PosExp = 0;
        std::uint64_t snbcPayloadFileOffset = 0;
        std::vector<SnanV2SnbcGroupSpan> snbcGroupSpans;
        std::vector<SnanV2SnbcClusterSpan> snbcClusterSpans;
        std::vector<std::uint32_t> snbcPinnedWords;
        [[nodiscard]] bool Valid() const noexcept { return fileIndex != kNoDiskFile; }
    };

    // One background disk read: the covering vertex & triangle ranges of all clusters of one non-root DAG group.
    // Built on demand from StreamCluster file offsets (no per-group table is kept resident).
    struct DiskGroupPayloadRef
    {
        std::uint32_t snanFileIndex = kNoDiskFile;
        std::uint64_t vertexFileByteOffset = 0;
        std::uint32_t vertexCount = 0;
        std::uint64_t triangleFileByteOffset = 0;
        std::uint32_t triangleCount = 0;
    };

    // GPU paged geometry streaming telemetry (CPU side, current as of the last UpdateStreaming / FlushStreamingSync).
    struct GeometryStreamingStats
    {
        bool enabled = false;
        std::uint32_t totalGroups = 0;
        std::uint32_t residentGroups = 0;         // including pinned roots
        std::uint32_t pinnedRootGroups = 0;
        std::uint32_t streamedInThisFrame = 0;    // groups uploaded since the last frame began
        std::uint32_t evictedThisFrame = 0;
        std::uint32_t pendingRequests = 0;        // requested, not yet resident (budget / pool limited)
        bool poolBlockedThisFrame = false;        // no evictable group could supply enough slots
        bool budgetBlockedThisFrame = false;      // another closure would exceed this frame's upload budget
        std::uint32_t tooLargeThisFrame = 0;      // full ancestor closure exceeds total pool capacity
        std::uint64_t totalStreamedIn = 0;
        std::uint32_t prefetchRequests = 0;       // hints from newest feedback, excluding resident / demanded groups
        std::uint32_t prefetchedThisFrame = 0;
        std::uint64_t totalPrefetched = 0;        // groups uploaded with spare capacity (included in totalStreamedIn)
        std::uint64_t totalPrefetchHits = 0;      // first subsequent use on the visible DAG cut
        std::uint64_t prefetchDiscards = 0;       // evicted before any such use
        std::uint64_t totalEvicted = 0;
        std::uint32_t poolSlotsUsed = 0;          // one slot = one cluster (slotVertices + slotTriangles)
        std::uint32_t poolSlotsTotal = 0;
        std::uint32_t slotVertices = 0;
        std::uint32_t slotTriangles = 0;
        double poolUsedMB = 0.0;
        double poolBudgetMB = 0.0;
        double pinnedMB = 0.0;                    // always-resident root geometry (outside the pool budget)
        double uploadedMBThisFrame = 0.0;
        double cpuMsThisFrame = 0.0;              // includes cpuWaitMsThisFrame
        double cpuWaitMsThisFrame = 0.0;          // blocking feedback maps (FlushStreamingSync, or a full 4-deep ring)
        std::uint64_t feedbackFrame = 0;          // GPU frame of the newest processed feedback readback
        std::uint32_t feedbackReadbacks = 0;      // readbacks processed since the last frame began
        std::uint32_t feedbackDropped = 0;        // readback slots overwritten before the GPU finished them (total)
        // Disk-backed streaming (DiskPageLoader).
        bool diskBacked = false;                  // at least one asset streams its non-root groups from disk
        std::uint32_t diskBackedAssets = 0;
        std::uint32_t diskReadsInFlight = 0;      // queued or being read by the worker thread
        std::uint32_t diskPayloadsReady = 0;      // read, waiting for upload budget / pool space
        std::uint32_t diskReadsThisFrame = 0;     // completed reads drained since the last frame began
        std::uint32_t diskDeferredThisFrame = 0;  // requests skipped this frame because their payload was still on disk
        std::uint32_t openFileHandles = 0;
        std::uint64_t diskReadsTotal = 0;
        std::uint64_t diskReadErrors = 0;
        double diskReadMBTotal = 0.0;
        double diskReadMsTotal = 0.0;             // worker-thread I/O time (never on the render thread)
        double diskReadyMB = 0.0;                 // CPU payload cache (bounded)
        double cpuBackingStoreMB = 0.0;           // CPU copies of streamable geometry (0 when every asset is disk-backed)
        // Compact variable-size page-slab pool telemetry (only populated when CompactStreamingPool=true).
        bool compactPool = false;
        std::uint32_t compactVertexPagesUsed = 0;
        std::uint32_t compactVertexPagesTotal = 0;
        std::uint32_t compactTrianglePagesUsed = 0;
        std::uint32_t compactTrianglePagesTotal = 0;
        std::uint64_t compactExactBytes = 0;
        std::uint64_t compactSlottedBytes = 0;
        // Bitstream cluster compression + GPU transcode telemetry (only populated when NaniteBitstreamCompression=true).
        bool bitstreamCompression = false;
        std::uint64_t bitstreamCompressedUploadBytes = 0;
        std::uint64_t bitstreamUncompressedUploadBytes = 0;
        std::uint64_t bitstreamTranscodedClusters = 0;
        std::uint64_t bitstreamTranscodedTriangles = 0;
        std::uint64_t bitstreamFallbackClusters = 0;
        std::uint64_t bitstreamEncodeErrors = 0;
        std::uint64_t bitstreamTranscodeDroppedSamples = 0;
        double bitstreamTranscodeGpuMsTotal = 0.0;
        double bitstreamTranscodeGpuMsLastFrame = 0.0;
        double bitstreamTranscodeGpuMsPeak = 0.0;
        // 2-tier compressed GPU VRAM pool + decoded active-cut LRU cache telemetry (only populated when CompressedVramPool=true).
        bool compressedVramPool = false;
        double compressedPinnedVramMB = 0.0;
        double compressedPoolVramMB = 0.0;
        double decodedCacheVramMB = 0.0;
        std::uint32_t decodedCacheSlotsTotal = 0;
        std::uint32_t decodedCacheSlotsUsed = 0;
        std::uint64_t decodedCacheHits = 0;
        std::uint64_t decodedCacheMisses = 0;
        std::uint64_t decodedCacheEvictions = 0;
        std::uint64_t decodedCacheOverflows = 0;
        double decodedCacheDecodeGpuMsLastFrame = 0.0;
        double decodedCacheDecodeGpuMsPeak = 0.0;
    };

    // Distant grass GPU telemetry (blocking readback, see ReadbackGrassStats).
    struct GrassFrameStats
    {
        bool valid = false;
        std::array<std::uint32_t, kGrassStatCount> raw{};
        [[nodiscard]] std::uint32_t Tested() const noexcept { return raw[kGrassStatTested]; }
        [[nodiscard]] std::uint32_t ActiveCellCulled() const noexcept { return raw[kGrassStatActiveCellCulled]; }
        [[nodiscard]] std::uint32_t DistanceCulled() const noexcept { return raw[kGrassStatDistanceCulled]; }
        [[nodiscard]] std::uint32_t FrustumCulled() const noexcept { return raw[kGrassStatFrustumCulled]; }
        [[nodiscard]] std::uint32_t HiZCulled() const noexcept { return raw[kGrassStatHiZCulled]; }
        [[nodiscard]] std::uint32_t Visible() const noexcept { return raw[kGrassStatVisible]; }
        [[nodiscard]] std::uint32_t Chunks() const noexcept { return raw[kGrassStatChunks]; }
        [[nodiscard]] std::uint32_t Overflow() const noexcept { return raw[kGrassStatOverflow]; }
    };

    enum class GrassCardOrder { Off, Ordered, Append };

    struct GrassSummary
    {
        bool loaded = false;
        bool enabled = true;
        GrassCardOrder cardOrder{}; // last submitted main view, independent of GPU stats readback
        [[nodiscard]] const char* CardOrderName() const noexcept
        {
            if (cardOrder == GrassCardOrder::Ordered) return "ordered";
            if (cardOrder == GrassCardOrder::Append) return "append";
            return "off";
        }
        float maxDistance = 24000.0f;
        std::uint32_t meshCount = 0;
        std::uint32_t vertexCount = 0;
        std::uint32_t indexCount = 0;
        std::uint32_t cellCount = 0;
        std::uint64_t instanceCount = 0;
        std::uint32_t lodMeshes = 0;
        std::uint32_t windowCells = 0;            // cells currently in the sliding GPU window
        std::uint32_t windowInstances = 0;
        std::uint32_t windowCapacity = 0;
        std::uint32_t windowUpdates = 0;
        double lastWindowUpdateMs = 0.0;          // CPU gather + upload of the last cell-crossing window rebuild
        double windowMB = 0.0;                    // instance MiB actually uploaded, including any block padding
        std::uint32_t windowUploadCalls = 0;      // boxed instance updates, excludes the one descriptor upload
        std::uint32_t windowDescriptorBytes = 0;
        double cpuMB = 0.0;                       // CPU grass cache (instances + meshes)
        std::uint64_t gpuBytes = 0;
    };

    struct Camera
    {
        DirectX::XMFLOAT3 position{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 forward{ 0.0f, 1.0f, 0.0f };
        DirectX::XMFLOAT3 up{ 0.0f, 0.0f, 1.0f };      // Skyrim world: Z-up
        float fovYRadians = 1.0471976f;                // 60 degrees
        float zNear = 10.0f;
        float zFar = 1000000.0f;

        // Standalone replay only. Preserve the game's jitter, asymmetric
        // frustum and floating origin instead of rebuilding from Euler angles.
        struct RelativeProjection {
            DirectX::XMFLOAT4X4 viewProj;
            DirectX::XMFLOAT3 posAdjust;
            float projY;
        };
        std::optional<RelativeProjection> recorded;
    };

    struct RenderSettings
    {
        bool reverseZ = true;                   // true: D32_FLOAT reverse-Z, false: D24 standard-Z (Skyrim SE)
        bool enableHiZ = true;                  // 2-phase Hi-Z occlusion culling
        bool enableBackfaceCone = true;
        bool softwareRaster = false;
        bool softwareRasterMasked = false;
        bool forceSm5Raster = false;
        bool unifiedVisBuffer = false;
        bool streamedMaterials = false;
        bool gpuBvhCull = true;
        // 0 = inherit RendererConfig::gpuBvhMinClusters; values above startup raise the active hybrid threshold live.
        std::uint32_t gpuBvhMinClusters = 0u;
        float errorThresholdPx = 1.0f;
        DebugMode debugMode = DebugMode::Lit;
        bool isWorldMap = false;
        bool enableGrass = true;                // distant grass pass (when a grass cache is uploaded)
        DirectX::XMFLOAT3 windowGlowColor{ 0.0f, 0.0f, 0.0f };
        // Optional per-instance XEMI emittance palette ([0]=unlinked, [1..255]=XEMI sources).
        // When null, slot 0 receives windowGlowColor for backwards compatibility.
        const std::array<DirectX::XMFLOAT4, 256>* emittancePalette = nullptr;
        float animationTimeSeconds = 0.0f;      // Elapsed seconds for rigid cyclic distant animations
        DirectX::XMFLOAT4 treeWind{ 0.0f, 0.0f, 0.0f, 0.0f }; // xy = wind dir, z = sway amplitude (0 = off), w = time
        float treeSwayDisableDistance = 0.0f;   // UE 5.8 WPO disable distance (world units, 0 = off)
        bool enableDistantFx = true;
    };

    enum class RasterBackend : std::uint8_t { Hardware, Nvapi, Sm5, Coverage };

    [[nodiscard]] inline constexpr const char* RasterBackendName(RasterBackend backend) noexcept
    {
        switch (backend) {
        case RasterBackend::Nvapi: return "NVAPI";
        case RasterBackend::Sm5: return "SM5";
        case RasterBackend::Coverage: return "Coverage";
        default: return "HW";
        }
    }

    struct GpuFrameStats
    {
        bool valid = false;
        std::uint64_t frameIndex = 0;
        std::array<std::uint32_t, kStatCount> raw{};
        bool nvapi = false; // compatibility with the runtime's per-frame raster counters
        bool classifiedForRaster = false; // zero eligible clusters is also a valid scheduling hint
        RasterBackend rasterBackend = RasterBackend::Hardware;

        [[nodiscard]] std::uint32_t VisibleInstances() const noexcept { return raw[kStatVisibleInstances]; }
        [[nodiscard]] std::uint32_t DagSelectedClusters() const noexcept { return raw[kStatDagSelectedClusters]; }
        [[nodiscard]] std::uint32_t HiZCulledClusters() const noexcept { return raw[kStatHiZCulledClusters]; }
        [[nodiscard]] std::uint32_t ConeCulledClusters() const noexcept { return raw[kStatConeCulledClusters]; }
        [[nodiscard]] std::uint32_t FrustumCulledClusters() const noexcept { return raw[kStatFrustumCulledClusters]; }
        [[nodiscard]] std::uint32_t VisibleTriangles() const noexcept { return raw[kStatVisibleTriangles]; }
        [[nodiscard]] std::uint32_t Phase2RescuedClusters() const noexcept { return raw[kStatPhase2RescuedClusters]; }
        [[nodiscard]] std::uint32_t DrawnClusters() const noexcept { return raw[kStatDrawnClusters]; }
        [[nodiscard]] std::uint32_t HiZCulledInstances() const noexcept { return raw[kStatHiZCulledInstances]; }
        [[nodiscard]] std::uint32_t CellCulledInstances() const noexcept { return raw[kStatCellCulledInstances]; }
        [[nodiscard]] std::uint32_t OverflowFlags() const noexcept { return raw[kStatOverflowFlags]; }
        [[nodiscard]] double AverageLodLevel() const noexcept
        {
            return DrawnClusters() ? static_cast<double>(raw[kStatLodLevelSum]) / DrawnClusters() : 0.0;
        }
    };

    // Main-view handoff. Readbacks can lag submissions by several frames.
    // A quiet CPU queue alone says nothing about the latest rendered cut.
    struct PrewarmProgress
    {
        bool active = false;
        bool failed = false;
        std::uint64_t firstFrame = 0;
        std::uint64_t nextObservation = 0;
        std::uint32_t quietBatches = 0;

        void Begin(std::uint64_t frame) noexcept
        {
            *this = {};
            active = true;
            firstFrame = nextObservation = frame;
        }

        void CheckGpu(const GpuFrameStats& gpu) noexcept
        {
            if (active && gpu.frameIndex >= firstFrame && (!gpu.valid || gpu.OverflowFlags()))
                failed = true;
        }

        void Observe(std::uint64_t submitted, const GeometryStreamingStats& s, const GpuFrameStats& gpu) noexcept
        {
            if (!active)
                return;
            if (gpu.valid)
                CheckGpu(gpu); // an empty latest slot can simply mean the first result has not arrived
            if (s.diskReadErrors || s.feedbackDropped)
                failed = true;
            // Cached payloads may outlive the last request. Only demand,
            // residency changes and in-flight work invalidate a quiet cut.
            if (s.pendingRequests || s.streamedInThisFrame || s.evictedThisFrame || s.diskReadsInFlight ||
                s.diskReadsThisFrame || s.diskDeferredThisFrame || s.tooLargeThisFrame ||
                s.poolBlockedThisFrame || s.budgetBlockedThisFrame) {
                quietBatches = 0;
                nextObservation = submitted;
                return;
            }
            if (failed || !gpu.valid || gpu.frameIndex < nextObservation ||
                (s.enabled && (!s.feedbackReadbacks || s.feedbackFrame < nextObservation)))
                return;
            // One observation per poll, even if several staging copies finished together.
            nextObservation = (s.enabled && s.feedbackFrame < gpu.frameIndex ? s.feedbackFrame : gpu.frameIndex) + 1;
            if (quietBatches < kQueryRingSize)
                ++quietBatches;
        }

        [[nodiscard]] bool Ready() const noexcept { return active && !failed && quietBatches == kQueryRingSize; }
    };

    struct GpuPassTimings
    {
        // Subintervals of the original cull/draw timers. The empty control
        // runs after the total timestamp and never contributes to totalMs.
        struct Raster
        {
            double clearMs{}, hardware1Ms{}, software1Ms{}, hardware2Ms{}, software2Ms{};
            double replayMs{}, resolveMs{}, emptyMs{};
        } raster;
        bool valid = false;
        std::uint64_t frameIndex = 0;
        double phase1CullMs = 0.0;
        double phase1DrawMs = 0.0;
        double hizBuild1Ms = 0.0;
        double phase2CullMs = 0.0;
        double phase2DrawMs = 0.0;
        double hizBuild2Ms = 0.0;
        double landMs = 0.0;
        double grassMs = 0.0;                     // distant grass cull + draw
        double compositeMs = 0.0;                 // external pass, including the two depth snapshots
        double totalMs = 0.0;
        bool disjoint = false;                    // driver explicitly marked this clock interval unreliable

        static GpuPassTimings FromTimestamps(std::uint64_t frame, bool complete,
            const D3D11_QUERY_DATA_TIMESTAMP_DISJOINT& clock, const std::array<UINT64, 10>& ticks);
    };

    // Upscalers store width / display width as a float and the game multiplies it back, so 626 rows can arrive as
    // 625.99994. Every whole-pixel path (Hi-Z, software raster, grass reuse) then turned off and the last row was
    // cut from the view size. The tolerance is below the rasterizer's own 1/256 pixel grid. A size that really is
    // fractional stays as it is.
    [[nodiscard]] D3D11_VIEWPORT WholePixelViewport(D3D11_VIEWPORT viewport) noexcept;

    // Everything SkyrimNanite.dll hands to the renderer for one distant-world (or water reflection) pass.
    // Matrices are row-major, row-vector convention (clip = float4(world - posAdjust, 1) * M), exactly as in
    // Skyrim's BSGraphics camera state. All views are borrowed for the duration of the call only.
    struct ExternalRenderParams
    {
        // Borrowed Skyrim targets (main world pass).
        ID3D11RenderTargetView* mainRTV = nullptr;          // RENDER_TARGETS::kMAIN (HDR)
        ID3D11RenderTargetView* normalRTV = nullptr;        // kNORMAL_TAAMASK_SSRMASK (optional)
        ID3D11RenderTargetView* motionRTV = nullptr;        // kMOTION_VECTOR (optional)
        ID3D11DepthStencilView* skyrimDSV = nullptr;        // DEPTHSTENCIL::kMAIN (optional)
        ID3D11RenderTargetView* mainCopyRTV = nullptr;      // RENDER_TARGETS::kMAIN_COPY (optional, Nanite-masked)
        ID3D11DepthStencilView* mainCopyDSV = nullptr;      // DEPTHSTENCIL::kMAIN_COPY (optional, Nanite-masked)
        ID3D11DepthStencilView* postZCopyDSV = nullptr;     // DEPTHSTENCIL::kPOST_ZPREPASS_COPY (optional, Nanite-masked)
        ID3D11ShaderResourceView* skyrimDepthSRV = nullptr; // read-only view of skyrimDSV (optional, never bound with the DSV)
        ID3D11ShaderResourceView* mainColorSRV = nullptr;   // borrowed read-only view of mainRTV before compositing
        bool preserveNativeDepthTies = false;               // optional exterior D24 tie guard, requires both views above
        bool sceneDepthHiZ = false;
        bool hostRemapsDepthTest = false; // Host maps LESS_EQUAL to GREATER_EQUAL on reversed scene targets.
        bool terrainShadows = false;
        bool nativeDetail = false;
        bool wideDetail = false;
        bool predictiveStreaming = false;
        bool distantSunShadows = false;
        // Track A M1 (opt-in default-OFF): Cluster-DAG texel/error-driven shadow LOD cut for DistantSun.
        bool naniteShadowLod = false;
        float naniteShadowErrorTexels = 1.0f;
        // Above zero: keep drawing objects beyond this distance, also where the game has its own copy. The
        // game shades that copy only inside its own shadow range, so it would stay sunlit until then.
        float nativeShadowRange = 0.0f;
        bool groundShadows = false; // Keep every eligible object in the sun map, loaded cells included.
        bool parentLod = false; // Child-owned cells veto even independent placements and sun casters.
        bool shadowOverlap = false;
        bool staticLights = false;
        bool surfaceMasks = false;
        bool landSurface = false;
        std::optional<world::LandCoord> virtualTerrainGrid;
        bool smoothCellHandoff = false;
        bool virtualTerrainEnb = false;
        std::uint64_t mainFrameNumber = 0;
        double mainFrameSeconds = 0; // monotonic time for the handoff fade and inspection sweep
        bool repairWaterHorizon = false;
        std::optional<float> lodWaterHeight; // world-space Z of native LOD water when known
        bool blendNearFog = false; // Full-resolution deferred exterior fog only.
        // Water reflection pass: the targets bound at the injection point (cube face / reflection RT).
        ID3D11RenderTargetView* passRTV = nullptr;
        ID3D11DepthStencilView* passDSV = nullptr;
        D3D11_VIEWPORT viewport{};
        std::uint32_t rtWidth = 0;
        std::uint32_t rtHeight = 0;
        std::uint32_t eyeIndex = 0; // Skyrim VR: one call per eye, 0 first, with its half of the targets as the viewport

        // Camera & projection in the host's native depth convention.
        bool ReversedSceneDepth() const;
        DirectX::XMFLOAT4X4 viewProj{};                     // jittered (TAA), camera-relative
        DirectX::XMFLOAT4X4 prevViewProj{};
        DirectX::XMFLOAT4X4 viewProjUnjittered{};
        DirectX::XMFLOAT4X4 prevViewProjUnjittered{};
        DirectX::XMFLOAT4X4 view{};                         // world -> view (normal encoding); zero = identity
        DirectX::XMFLOAT3 cameraWorldPos{};                 // absolute eye position (LOD + cone culling)
        DirectX::XMFLOAT3 posAdjust{};
        DirectX::XMFLOAT3 prevPosAdjust{};
        float projY = 1.0f;                                 // proj[1][1]
        float zNear = 15.0f;
        float zFar = 1000000.0f;                            // far plane of the private Reverse-Z pass

        // Live Skyrim lighting & fog.
        DirectX::XMFLOAT3 sunDir{ 0.0f, 0.0f, 1.0f };       // towards the sun
        DirectX::XMFLOAT3 sunColor{ 1.0f, 1.0f, 1.0f };
        DirectX::XMFLOAT3 skyAmbient{ 0.3f, 0.3f, 0.3f };
        DirectX::XMFLOAT3 groundAmbient{ 0.2f, 0.2f, 0.2f };
        std::optional<AmbientRows> ambientMatrix; // absent in the viewer, legacy replays and DALC fallback
        DirectX::XMFLOAT3 fogNearColor{};
        DirectX::XMFLOAT3 fogFarColor{};
        float fogNear = 0.0f;
        float fogFar = 0.0f;                                // fogFar <= fogNear disables fog
        float fogPower = 1.0f;
        float fogClamp = 1.0f;
        DirectX::XMFLOAT3 windowGlowColor{ 0.0f, 0.0f, 0.0f };
        // Optional per-instance XEMI emittance palette ([0]=unlinked, [1..255]=XEMI sources).
        // When null, slot 0 receives windowGlowColor for backwards compatibility.
        const std::array<DirectX::XMFLOAT4, 256>* emittancePalette = nullptr;

        // Darkening of the distant surfaces worked out from depth. Zero is off.
        float screenShadow = 0.0f;
        float screenOcclusion = 0.0f;
        float skyCover = 0.0f; // Sky light lost under full cover. Needs one of the two above and the sun map.
        bool enbShadingActive = false; // ENB shading owns screenShadow/screenOcclusion this frame (0 at night).

        // Water reflection / 3D World Map mode.
        bool isWaterReflection = false;
        bool isWorldMap = false;
        bool hasClipPlane = false;
        DirectX::XMFLOAT4 clipPlane{};                      // keep dot(float4(worldPos, 1), clipPlane) >= 0

        // GPU cell mask (ActiveCellMask words). Uploaded only when it differs from the last upload.
        std::span<const std::uint32_t> cellVisibleBitmask{};
        // Reverse cell ownership for these pieces only. Live and parent masks still win.
        std::span<const ObjectPlacement> objectHandoff{};
        // Scoped active-cell static-opaque whitelist FormIDs whose excluded-cell cooked instances
        // are flipped visible via the same XOR plane (zero shader changes; default empty).
        std::span<const std::uint32_t> activeCellWhitelistForms{};
        // Borrowed live directional shadow cascades for near-range active-cell receivers (null when off).
        const NativeNearShadows* nativeNearShadows = nullptr;
        std::span<const ObjectPlacement> objectDissolve{}; // blended over the game's finished copy at the weight below
        float dissolveWeight = 1.0f;
        // Optional loaded-cell exclusions for grass when the object handoff moves inward.
        std::span<const std::uint32_t> grassCellVisibleBitmask{};
        std::span<const GrassLeaving> grassLeaving{}; // visible above, but thinning out

        // Renderer settings (reverseZ is ignored: the main pass is always Reverse-Z D32, reflections use passDSV).
        bool enableHiZ = true;
        bool enableBackfaceCone = true;
        bool softwareRaster = false;
        bool softwareRasterMasked = false;
        bool forceSm5Raster = false;
        bool unifiedVisBuffer = false;
        bool streamedMaterials = false;
        bool gpuBvhCull = true;
        std::uint32_t gpuBvhMinClusters = 0u;
        float errorThresholdPx = 2.0f;
        float distantRenderScale = 1.0f;
        DebugMode debugMode = DebugMode::Lit;
        // Live hosts call DrawInspection after their postprocessing. Offline callers
        // keep the original immediate debug output in the supplied color target.
        bool inspectAtPresent = false;
        float debugSplit = 0.f, debugSplitFeatherPx = 0.f;
        bool enableGrass = true;                            // distant grass (when a grass cache is uploaded)
        // Private main-view comparisons. Neither option changes a reflection or a shadow pass.
        bool fullGeometry = false;
        bool finerNeedles = false;
        const PhotoTextureDraw* photoTextures = nullptr;   // borrowed for this main view only
        float animationTimeSeconds = 0.0f;                 // elapsed seconds for rigid cyclic animations
        DirectX::XMFLOAT4 treeWind{ 0.0f, 0.0f, 0.0f, 0.0f }; // xy = wind dir, z = sway amplitude (0 = off), w = time
        float treeSwayDisableDistance = 0.0f;              // UE 5.8 WPO disable distance (world units, 0 = off)
        bool enableDistantFx = true;
        // Main view only. Draw the grass of one section per frame and move the rest to the new camera (DistantReuse.h).
        bool reuseGrass = false;
        // Main view only. Light the scene with the installed renderer's own shader, into its G-buffer.
        const NativeLightingInputs* nativeLighting = nullptr;
        bool csSnowCover = true;                           // Apply CS Snow Cover when compiled and SRVs are bound.
    };

    struct SceneGpuSummary
    {
        std::uint32_t assetCount = 0;
        std::uint32_t instanceCount = 0;
        std::uint32_t clusterCount = 0;
        std::uint32_t groupCount = 0;
        std::uint32_t vertexCount = 0;
        std::uint32_t triangleCount = 0;
        std::uint32_t materialCount = 0;
        std::uint32_t bucketCount = 0;
        std::uint64_t gpuBytes = 0;               // estimate for primary scene and work buffers, excludes textures and grass
        std::uint64_t visibleTriangleBytes = 0;
        std::uint64_t candidateBytes = 0;
        std::uint64_t clusterScratchBytes = 0;
        std::uint64_t geometryBytes = 0;          // vertex + triangle buffers actually allocated (pinned + pool when streaming)
        std::uint64_t staticGeometryBytes = 0;    // vertex + triangle bytes a static full upload needs
        bool streaming = false;
    };

    // Allocated size of one buffer or texture from its description, with all mips and slices. Without the
    // driver's alignment. Zero for staging resources, which live in system memory.
    [[nodiscard]] std::uint64_t VideoMemoryBytes(ID3D11Resource* resource);

    // What the plugin keeps on the graphics card, in bytes. Every resource counts once.
    struct VideoMemoryUse
    {
        std::uint64_t geometry = 0; // vertices and triangles: pinned roots and the streaming pool
        std::uint64_t scene = 0;    // clusters, groups, instances, materials, visibility
        std::uint64_t diffuse = 0, normals = 0, glow = 0; // atlases
        std::uint64_t grass = 0;
        std::uint64_t work = 0;     // culling queues and the visible triangle indices
        std::uint64_t targets = 0;  // private render targets, depth and Hi-Z
        std::uint64_t other = 0;    // effects, sun map, terrain shadows, masks, lamps, batched shadows
        [[nodiscard]] constexpr std::uint64_t Total() const noexcept
        {
            return geometry + scene + diffuse + normals + glow + grass + work + targets + other;
        }
    };

    // Of the whole process, game included. Both are 0 if the system does not say.
    struct VideoMemoryBudget
    {
        std::uint64_t usage = 0, budget = 0;
    };

    // ------------------------------------------------------------------------------------------
    // Renderer
    // ------------------------------------------------------------------------------------------
    // Relative to one asset. An empty range selects its original full table.
    struct InstanceMaterials
    {
        std::uint32_t offset{}, count{};
    };

    class DistantReuse;

    class D3D11NaniteRenderer
    {
    public:
        D3D11NaniteRenderer();   // out of line: owns a std::unique_ptr<DiskPageLoader>
        ~D3D11NaniteRenderer();
        D3D11NaniteRenderer(const D3D11NaniteRenderer&) = delete;
        D3D11NaniteRenderer& operator=(const D3D11NaniteRenderer&) = delete;

        // Headless runs may reuse one device across consecutive renderers.
        // Initialize takes exclusive use of its immediate context until Shutdown,
        // including ClearState and Flush. Use InitializeExternal for a game device.
        [[nodiscard]] bool Initialize(const RendererConfig& config, std::string* outError = nullptr,
            ID3D11Device* headlessDevice = nullptr);
        // Borrowed-device mode (Skyrim): no device or swapchain creation, no ClearState on the borrowed context.
        // Shaders are compiled from shaderDir (e.g. <Skyrim>/Data/SKSE/Plugins/SkyrimNanite/Shaders).
        [[nodiscard]] bool InitializeExternal(ID3D11Device* borrowedDevice, ID3D11DeviceContext* borrowedContext,
            const RendererConfig& config, const std::filesystem::path& shaderDir, std::string* outError = nullptr);
        void Shutdown();
        [[nodiscard]] bool Resize(std::uint32_t width, std::uint32_t height, std::string* outError = nullptr);

        // --- Scene -----------------------------------------------------------------------------
        void ClearScene();
        // Pressure/unload path. Also frees the shared grass cell mask. Call
        // ClearGrass first. The device, shaders, queries and work buffers stay.
        void ReleaseSceneBuffers();
        // Create on the context thread. The result is restricted to scene and grass
        // uploads. It owns device references but has no context, shaders or targets.
        // Null means resource creation must stay on the context thread.
        [[nodiscard]] std::unique_ptr<D3D11NaniteRenderer> NewUploadTarget() const;
        // Accept a complete upload on its originating renderer, between scenes.
        [[nodiscard]] bool AdoptUpload(D3D11NaniteRenderer& source);
        // Leave the exterior without holding any game surfaces or allowing
        // delayed GPU samples from this view to affect the next one.
        void InvalidateExternalHistory() noexcept;
        // Returns the asset index. Assets must pass ValidateSnanAsset. materialDiffuseSlices[i] is the diffuse
        // Texture2DArray slice of asset.materials[i] (missing entries -> slice 0, the white fallback).
        // disk.Valid() -> partial disk-backed asset (see SnanDiskSource); requires SetDiskBackingStore + streaming.
        std::uint32_t AddAsset(const SnanAsset& asset, std::span<const std::uint32_t> materialDiffuseSlices = {},
            const SnanDiskSource& disk = {}, std::span<const std::uint32_t> normalSlices = {},
            std::span<const std::uint32_t> glowSlices = {});
        std::uint32_t AddAsset(SnanAsset&& asset, std::span<const std::uint32_t> materialDiffuseSlices = {},
            const SnanDiskSource& disk = {}, std::span<const std::uint32_t> normalSlices = {},
            std::span<const std::uint32_t> glowSlices = {});
        // Files referenced by SnanDiskSource::fileIndex (applied at CommitScene).
        void SetDiskBackingStore(std::shared_ptr<const DiskBackingStore> store) { m_diskStore = std::move(store); }
        // world: row-vector (DirectXMath) object->world matrix. cellIndex = kInvalidCell -> always visible.
        std::uint32_t AddInstance(std::uint32_t assetIndex, const DirectX::XMFLOAT4X4& world, std::uint32_t cellIndex = kInvalidCell,
            DirectX::XMFLOAT2 snow = {}, std::uint32_t condition = 0, bool treePlacement = false, bool questTree = false,
            InstanceMaterials materials = {}, std::uint8_t emittanceIndex = 0, RigidSpin spin = {},
            std::uint32_t formId = 0, std::uint32_t worldFlags = 0, std::int16_t cellX = 0, std::int16_t cellY = 0,
            std::uint32_t baseFormId = 0, const std::array<float, 3>& rotation = {}, float scale = 1.0f);
        [[nodiscard]] std::uint32_t AnimatedInstanceCount() const noexcept { return static_cast<std::uint32_t>(m_animatedInstances.size()); }
        [[nodiscard]] bool CommitScene(std::string* outError = nullptr, std::span<const std::uint32_t> conditions = {});
        // Frees the CPU copies kept for re-committing; the committed GPU scene stays renderable.
        void ReleaseSceneSourceData();
        void SetCellVisible(std::uint32_t cellIndex, bool visible);   // GPU bitmask update only, no rebuild
        [[nodiscard]] bool IsCellVisible(std::uint32_t cellIndex) const;
        // Replaces the leading words of the cell bitmask (e.g. ActiveCellMask::cellVisibleBitmask).
        void SetCellVisibilityMask(std::span<const std::uint32_t> words);
        // Bit n-1 controls instances with condition n. Zero is unconditional.
        bool SetConditionVisibilityMask(std::span<const std::uint32_t> words);
        [[nodiscard]] std::span<const std::uint32_t> ConditionVisibilityMask() const noexcept {
            if (!m_sceneCommitted) return {};
            return std::span<const std::uint32_t>(m_cellBits).subspan(m_cellWords, m_conditionWords);
        }
        // Per-instance live-3D exclusion (hides specific Nanite instances while native Skyrim draws their 3D,
        // e.g. uLargeRefLODGridSize Large References and IsFullLOD persistent references outside the active 5x5 grid).
        void SetHiddenInstances(std::span<const std::uint32_t> instanceIndices);
        void SetHiddenFormIds(std::span<const std::uint32_t> formIds);
        [[nodiscard]] std::uint32_t HiddenInstanceCount() const noexcept { return static_cast<std::uint32_t>(m_hiddenInstances.size()); }
        [[nodiscard]] std::span<const PersistentRefCandidate> PersistentRefCandidates() const noexcept { return m_persistentRefs; }
        [[nodiscard]] std::uint64_t SceneGeneration() const noexcept { return m_sceneGeneration; }
        [[nodiscard]] std::span<const ObjectPlacement> ObjectPlacements(std::uint32_t cell) const;
        [[nodiscard]] PlacementCoverage PhotoCoverage(std::uint32_t form, std::uint32_t cell) const;
        [[nodiscard]] CookedPlacementQuery QueryCookedPlacement(
            std::uint32_t formId, std::uint32_t baseFormId,
            const std::array<float, 3>& pos, const std::array<float, 3>& rot, float scale) const noexcept;
        [[nodiscard]] std::uint32_t ActiveXorInstanceCount() const noexcept {
            return static_cast<std::uint32_t>(m_activeXorInstances.size());
        }
        // Diffuse Texture2DArray (slice 0 = white). nullptr binds the internal 1x1 white single-slice fallback.
        void SetNormalAtlas(ID3D11ShaderResourceView* primary, ID3D11ShaderResourceView* overflow = nullptr);
        [[nodiscard]] bool LandSurfaceReady() const noexcept { return bool(m_land); }
        [[nodiscard]] bool CellHistoryReady() const noexcept { return bool(m_cellHistory.srv); }
        // First blend pass of a crossing only. The count excludes depth and
        // ownership rejects. A missing query result is distinct from zero.
        struct CellFadeSample {
            std::uint64_t frame{}, pixels{};
            std::uint32_t cells{};
        };
        [[nodiscard]] std::optional<CellFadeSample> CellFadeResult() const noexcept { return m_cellHistory.result; }
        void SetSurfaceLighting(ID3D11ShaderResourceView* grid, ID3D11ShaderResourceView* primary,
                                ID3D11ShaderResourceView* overflow) noexcept {
            m_lampGrid = grid;
            m_specular = primary;
            m_specularOverflow = overflow;
        }
        [[nodiscard]] bool StaticLightsActive() const noexcept { return (m_frame.geometryOptions & 8u) != 0; }
        [[nodiscard]] bool SurfaceMasksActive() const noexcept { return (m_frame.geometryOptions & 16u) != 0; }
        void SetLandSurface(std::unique_ptr<LandPass> land) noexcept { m_land = std::move(land); }
        // World-space Z of the native water in each exterior cell, by CellGridIndex. An empty span clears it,
        // and then only ExternalRenderParams::lodWaterHeight is known.
        bool SetCellWater(std::span<const float> heights) noexcept;
        [[nodiscard]] bool CellWaterReady() const noexcept { return bool(m_cellWater); }
        void SetVirtualTerrain(std::unique_ptr<VirtualTerrainPass> pass) noexcept { m_virtualTerrain = std::move(pass); }
        [[nodiscard]] bool HasVirtualTerrain() const noexcept { return m_virtualTerrain != nullptr; }
        [[nodiscard]] bool PrepareTerrainBoundary(const world::TerrainBoundary& boundary, float& error) noexcept {
            return m_virtualTerrain && m_virtualTerrain->PrepareBoundary(boundary, error);
        }
        // Explicit fixed-camera captures only. Like the grass counter readback, this waits for the GPU.
        [[nodiscard]] TerrainStats ReadbackTerrainStats() const {
            return m_virtualTerrain ? m_virtualTerrain->Readback(m_context.Get()) : TerrainStats{};
        }
        std::optional<TerrainTimings> MeasureTerrain(std::uint32_t run, unsigned warmup, unsigned samples,
                                                      double checkMs = 0.) noexcept {
            if (!m_virtualTerrain) return {};
            return m_virtualTerrain->Benchmark(m_device.Get(), run, warmup, samples, checkMs);
        }
        bool SetTerrain(world::TerrainHeightfield field, bool synchronous = false,
                        world::TerrainHeightfield casters = {}) noexcept;
        [[nodiscard]] bool TerrainShadowReady() const noexcept { return m_terrainBinding.current != nullptr; }
        [[nodiscard]] bool DistantSunReady() const noexcept { return m_frame.hasDistantSun != 0u; }
        [[nodiscard]] const DistantSun& SunMap() const noexcept { return m_distantSun; }
        [[nodiscard]] bool DistantSunFailed() const noexcept { return m_distantSun.failed; }
        [[nodiscard]] HRESULT DistantSunFailHr() const noexcept { return m_distantSun.failHr; }
        [[nodiscard]] const char* DistantSunFailStage() const noexcept { return m_distantSun.failStage; }
        [[nodiscard]] std::uint64_t DistantSunRefreshes() const noexcept { return m_distantSun.refreshes; }
        // Darken the red channel of the game's shadow mask where only distant objects cast.
        // Call after the game filled it and before it lights the world. Uses the last sun map.
        bool ShadeNativeSun(const NativeSunView& view);
        // Synchronous diagnostic only. Zero if inactive, UINT32_MAX for
        // overflow or unavailable counters. Never block the game on this.
        [[nodiscard]] std::uint32_t ReadbackDistantSunChunks() const;
        [[nodiscard]] DistantSun::Timings ReadbackDistantSunTimings(bool blocking = false);
        // Process-local content-hashed DXBC cache helper shared by DistantSun & ShadowCascadeBatcher (thread-safe).
        static bool CompileCachedShaderFile(const std::filesystem::path& shaderDir, const wchar_t* file,
                                            const char* entry, const char* target, const D3D_SHADER_MACRO* macros,
                                            std::vector<std::uint8_t>& outBytecode, std::string* outError = nullptr);
        static bool PrecompileSunDagBlobs(const std::filesystem::path& shaderDir, std::string* outError = nullptr);
        static PreparedSunDagShadersPtr PrepareSunDagShadersOffThread(ID3D11Device* device,
            const std::filesystem::path& shaderDir, std::string* outError = nullptr);
        bool InstallPreparedSunDagShaders(PreparedSunDagShaders& prepared, std::string* outError = nullptr);
        [[nodiscard]] bool HasSunDagShaders() const noexcept { return m_sunDagShadersCompiled; }
        [[nodiscard]] bool UsingSunDagActive() const noexcept {
            return m_frame.hasDistantSun != 0u && m_distantSun.valid && m_distantSun.drawnWithDag;
        }
        bool PrewarmSunDagShaders(std::string* outError = nullptr);
        [[nodiscard]] const std::string& LastSunDagError() const noexcept { return m_sunDagLastError; }
        void SetSnowColor(std::uint32_t rgba) {
            // Bits 8..31 hold RGB. Bit 2 distinguishes a valid black source from no source.
            m_snowColor = (rgba >> 24) == 255u ? (rgba << 8) | 4u : 0u;
        }
        void SetMaterialDetail(bool normals, bool snow, std::uint32_t opaqueDetail = 0,
                               float snowStrength = 1.f, float canopyFadeDistance = 0.f) {
            m_enableNormals = normals;
            m_snowStrength = snowStrength >= 0.f && snowStrength <= 1.f ? snowStrength : 1.f;
            m_enableSnow = snow && m_snowStrength > 0.f;
            m_invCanopyFadeDistance = canopyFadeDistance >= 1.f && canopyFadeDistance <= 200000.f
                ? 1.f / canopyFadeDistance : 0.f;
            m_opaqueDetail = opaqueDetail <= 2 ? opaqueDetail : 0;
        }
        // Bias another module gives the anisotropic samplers of OpaqueDetail=2, or 0.
        [[nodiscard]] float UpscalerMipBias() const noexcept { return m_upscalerMipBias; }
        void SetDiffuseAtlas(ID3D11ShaderResourceView* atlasSrv, ID3D11ShaderResourceView* overflowSrv = nullptr);
        void SetGlowAtlas(ID3D11ShaderResourceView* glowSrv);
        // Decodes raw DDS glow maps into a 512x512 mipmapped BC1 Texture2DArray (slice 0 = black, slices 1..N = maps).
        bool UploadGlowAtlas(std::span<const std::vector<std::uint8_t>> ddsBlobs, std::string* outError = nullptr);
        [[nodiscard]] ID3D11ShaderResourceView* GlowAtlas() const noexcept { return m_glowAtlasSrv.Get(); }
        // Distant FX sidecar (world.sfx). External windows require the matching XEMI catalog.
        bool UploadFxCatalog(const world::FxCatalog* catalog, const world::ParentCatalog* parents = nullptr,
                             std::string* outError = nullptr, const world::EmittanceCatalog* emittance = nullptr);
        void ClearFxCatalog();
        [[nodiscard]] std::uint32_t FxInstanceCount() const noexcept { return static_cast<std::uint32_t>(m_fx.instances.size()); }
        [[nodiscard]] std::uint32_t FxDrawnInstancesLastFrame() const noexcept { return m_fx.drawnInstancesLastFrame; }

        // --- GPU paged geometry streaming ------------------------------------------------------
        // Pool / per-frame upload budget for the next CommitScene (poolBytes = 0 -> static full upload).
        void SetGeometryStreaming(std::uint64_t poolBytes, std::uint64_t uploadBudgetBytesPerFrame);
        void SetGeometryStreamingMB(std::uint32_t poolMB, std::uint32_t uploadBudgetMBPerFrame)
        {
            SetGeometryStreaming(static_cast<std::uint64_t>(poolMB) << 20u, static_cast<std::uint64_t>(uploadBudgetMBPerFrame) << 20u);
        }
        [[nodiscard]] bool IsStreamingGeometry() const noexcept { return m_stream.enabled; }
        [[nodiscard]] const GeometryStreamingStats& StreamingStats() const noexcept { return m_streamStats; }
        // Deterministic tests / benchmarks: waits for every in-flight feedback readback and services every request
        // that fits the pool (no per-frame upload budget). Normal frames never stall (RenderFrame /
        // RenderIntoExternalTargets poll the feedback ring with D3D11_MAP_FLAG_DO_NOT_WAIT).
        void FlushStreamingSync();
        // Monotonic residency invariant + pool accounting check. Empty string = OK.
        [[nodiscard]] std::string ValidateStreamingInvariants() const;
        [[nodiscard]] bool IsGroupResident(std::uint32_t groupIndex) const noexcept;
        // Disk-backed streaming: waits until the background reader has finished every queued read and moves the
        // payloads into the ready cache (FlushStreamingSync already does this; deterministic tests / --benchmark).
        void FlushDiskStreamingForTests();

        // --- Distant grass (Stage 2e-B) ---------------------------------------------------------
        // Uploads the unique grass meshes once and keeps the instances on the CPU for the sliding window.
        // meshDiffuseSlices[i] = diffuse Texture2DArray slice of grass.meshes[i] (missing -> 0, white).
        [[nodiscard]] bool UploadGrassCache(SgrsGrassCache grass, std::span<const std::uint32_t> meshDiffuseSlices,
            std::string* outError = nullptr, const pipeline::GrassLod* lod = nullptr);
        void ClearGrass();
        void SetDistantGrass(bool enabled, float maxDistance, float nativeLimit = 0.0f, float fullDistance = 0.0f);
        void SetGrassLod(bool enabled) noexcept { m_useGrassLod = enabled; }
        void SetGrassBrightness(float scale) noexcept;
        void SetFoliageColorAdjust(float grassBrightness, float grassSaturation,
                                    float treeBrightness, float treeSaturation) noexcept;
        void SetObjectColorAdjust(float objectBrightness, float objectSaturation) noexcept;
        void SetGrassThinning(float pixels) noexcept { m_grassThinPixels = pixels; }
        [[nodiscard]] bool HasGrass() const noexcept { return m_grass.loaded; }
        [[nodiscard]] const GrassSummary& GrassInfo() const noexcept { return m_grassSummary; }
        // Synchronous (stalling) readback of the last frame's grass cull counters.
        [[nodiscard]] GrassFrameStats ReadbackGrassStats();

        // --- Frame -----------------------------------------------------------------------------
        void RenderFrame(const Camera& camera, const RenderSettings& settings);
        // External mode. Main pass: 2-phase cull + draw into private Reverse-Z targets, then one fullscreen
        // composite into Skyrim's targets + depth. Water reflection: draws straight into passRTV/passDSV.
        // Returns false if the parameters are unusable (nothing is drawn).
        bool RenderIntoExternalTargets(const ExternalRenderParams& params);
        // Verify and load the locally compiled copy of the host's lighting shader. False leaves it unavailable.
        bool LoadNativeLighting(const std::filesystem::path& directory, const std::filesystem::path& hostShaders,
                                std::string* outError, bool virtualTerrain = false, bool stereo = false);
        [[nodiscard]] bool NativeLightingLoaded() const noexcept { return m_native.resolve != nullptr; }
        // True when the last main pass wrote the host's G-buffer instead of its final colour.
        [[nodiscard]] bool NativeLightingResolved() const noexcept { return m_native.views[m_native.eye].resolved; }
        [[nodiscard]] bool NativeSnowCoverCompiled() const noexcept { return m_native.snowCoverCompiled; }
        [[nodiscard]] bool NativeSnowCoverActive() const noexcept { return m_native.snowCoverActive; }
        // Grass and effects over the finished host image. Only once per eye, after a resolved main pass in the same frame.
        bool RenderOverlays(const ExternalRenderParams& params);
        // Draw only the matching main view, after the host has finished shading and grading.
        bool DrawInspection(ID3D11RenderTargetView* target, std::uint64_t frame);
        [[nodiscard]] std::uint32_t FullGeometryBatches() const noexcept {
            return m_sceneCommitted && !m_stream.enabled ? static_cast<std::uint32_t>(m_originalBatches.size()) : 0;
        }
        // Private main view only. No native depth input or writes to borrowed targets.
        // A true result means accepted for processing. Suppression is a separate,
        // next-frame decision after PrewarmReady() and the caller's scene checks.
        bool PrewarmExternalView(const ExternalRenderParams& params);
        [[nodiscard]] bool PrewarmReady() const noexcept { return m_prewarm.Ready(); }
        void ResetPrewarm() noexcept;
        [[nodiscard]] std::uint64_t NextFrameIndex() const noexcept { return m_frameIndex; }
        // True when the optional D24 precheck ran for this external draw.
        [[nodiscard]] bool NativeDepthTiesActive() const { return m_nativeTiesActive; }
        // Single-use snapshot between the main composite and matching fog draw.
        // Passing a deferred-fog color SRV requires an isolated context. Without
        // one, the full copy preserves the caller's pipeline bindings.
        bool CaptureBeforeFog(ID3D11RenderTargetView* color, ID3D11ShaderResourceView* deferredColor = nullptr);
        [[nodiscard]] bool HasFogMask() const { return m_capturedColor && m_maskedFog; }
        bool RepairWaterHorizon(ID3D11RenderTargetView* color, ID3D11DepthStencilView* depth,
                                const D3D11_VIEWPORT& viewport, ID3D11ShaderResourceView* postZ,
                                const NativeFogInput* fog = nullptr);
        // Camera position (in the matrix' own space) of a perspective row-vector view-projection matrix.
        [[nodiscard]] static DirectX::XMFLOAT3 EyeFromViewProj(const DirectX::XMFLOAT4X4& viewProj);
        // True when triangles whose cross(b - a, c - a) normal faces the eye project counter-clockwise.
        [[nodiscard]] static bool ProjectionKeepsCounterClockwise(const DirectX::XMFLOAT4X4& viewProj, const DirectX::XMFLOAT3& eye);
        void Present(bool vsync);
        [[nodiscard]] bool FrameHasHiZHistory() const noexcept { return m_frame.prevHiZValid != 0; }
        void InvalidateHiZHistory() noexcept { ForgetHiZ(); m_reuseStale = true; }
        // Main views since the start that used older grass, and how many of those drew all of it.
        [[nodiscard]] std::pair<std::uint64_t, std::uint64_t> ReuseCounts() const noexcept;
        [[nodiscard]] std::string ReuseEdges() const;
        // Atomically recompiles renderer HLSL shaders from m_shaderDir. Keeps existing shaders on any error.
        [[nodiscard]] bool ReloadShaders(std::string* outError = nullptr);

        // Synchronous (stalling) readbacks of the most recently rendered frame - deterministic tests/benchmark.
        [[nodiscard]] GpuFrameStats ReadbackLastFrameStats();
        [[nodiscard]] GpuPassTimings ReadbackLastFrameTimings();
        // Standalone benchmarks can keep the GPU busy while draining the oldest
        // submission. Fail if the requested frame has already left the ring.
        [[nodiscard]] bool ReadbackFrame(std::uint64_t frameIndex, GpuFrameStats& stats, GpuPassTimings& timings);
        // Change standalone measurement mode between batches on one device.
        // The extra timestamp queries must have been reserved at initialization.
        [[nodiscard]] bool SetRasterBenchmarkMode(bool profile, bool visibilityOnly);
        // Non-stalling: latest results that the 4-frame query ring has already resolved.
        [[nodiscard]] const GpuFrameStats& LatestStats() const noexcept { return m_latestStats; }
        [[nodiscard]] const GpuFrameStats& LatestMainStats() const noexcept { return m_latestMainStats; }
        // Delimit a burst of submissions with no intervening GPU polling.
        void DeferReadbacksForTests(bool defer) { CollectQueryResults(true); m_deferReadbacks = defer; }
        // Standalone RenderFrame has no eye parameter. Label or drop its pending copy before flushing.
        bool SetFeedbackForTests(bool rightEye, bool drop) {
            auto& rb = m_stream.readback[(m_stream.readbackCursor - 1u) % kQueryRingSize];
            if (!rb.pending) return false;
            rb.eye = rightEye ? 1u : 0u;
            if (drop) {
                rb.pending = false;
                ++m_streamStats.feedbackDropped;
            }
            return true;
        }
        // Sticky until the exterior is invalidated. Several readbacks (including
        // reflections) can complete together and overwrite LatestStats().
        [[nodiscard]] const std::optional<GpuFrameStats>& RejectedMainFrame() const noexcept { return m_rejectedMain; }
        // Separate sticky slot for 3D World Map overflows so a map overflow never tears down exterior rendering.
        [[nodiscard]] const std::optional<GpuFrameStats>& RejectedWorldMapFrame() const noexcept { return m_rejectedWorldMap; }
        void ClearRejectedWorldMapFrame() noexcept { m_rejectedWorldMap.reset(); }
        [[nodiscard]] const GpuPassTimings& LatestTimings() const noexcept { return m_latestTimings; }

        [[nodiscard]] bool ReadbackColorRgba8(std::vector<std::uint32_t>& outPixels);
        // Depth values in [0,1] (D32 float or D24 unorm decoded).
        [[nodiscard]] bool ReadbackDepth(std::vector<float>& outDepth);

        // --- Introspection ---------------------------------------------------------------------
        [[nodiscard]] std::uint32_t IndirectDrawCallsLastFrame() const noexcept { return m_drawCallsLastFrame; }
        // Allocated per-pixel queue and visibility bytes, including cached buffers.
        [[nodiscard]] std::uint64_t VisibilityStorageBytes() const noexcept;
        [[nodiscard]] bool UsingNvapiRaster() const noexcept { return m_softwareRaster && !m_indexedCoverage && m_packedRaster; }
        [[nodiscard]] bool UsingMaskedSoftwareRaster() const noexcept { return m_softwareRaster && !m_indexedCoverage && m_softwareRasterMasked; }
        [[nodiscard]] bool IsSoftwareMaskedPending() const noexcept { return m_swMaskedPending; }
        [[nodiscard]] bool HasSoftwareMaskedShaders() const noexcept { return m_swMaskedCompiled; }
        [[nodiscard]] bool HasNvapiProbeComplete() const noexcept { return m_nvapiProbed; }
        [[nodiscard]] bool HasNvapiPackedShaders(bool masked) const noexcept {
            return masked ? (m_csSwPacked != nullptr && m_csSwPackedMasked != nullptr) : (m_csSwPacked != nullptr);
        }
        [[nodiscard]] std::uint64_t ShaderReloadGeneration() const noexcept { return m_shaderReloadGeneration; }
        [[nodiscard]] const RendererConfig& ActiveConfig() const noexcept { return m_config; }
        [[nodiscard]] const std::filesystem::path& ShaderDir() const noexcept { return m_shaderDir; }
        void SetAllowSyncSwRasterCompile(bool allow) noexcept { m_allowSyncSwRasterCompile = allow; }
        void SetSoftwareMaskedPending(bool pending) noexcept { m_swMaskedPending = pending; }
        static PreparedSwRasterShadersPtr PrepareSwRasterShadersOffThread(
            ID3D11Device* device, const std::filesystem::path& shaderDir, const RendererConfig& cfg,
            bool wantOpaqueNvapi, bool wantMasked, std::uint64_t generation = 0u, std::string* outError = nullptr);
        bool InstallPreparedSwRasterShaders(PreparedSwRasterShaders& prepared, std::string* outError = nullptr);
        [[nodiscard]] bool UsingUnifiedVisBuffer() const noexcept { return m_unifiedVisBuffer; }
        struct UnifiedVisStats
        {
            bool active = false;
            std::uint32_t binTiles[4] = {};
            std::uint32_t nonEmptyTiles = 0;
            std::uint32_t opaquePixels = 0;
            std::uint32_t swPixels = 0;
            std::uint32_t hwPixels = 0;
            std::uint32_t totalTiles = 0;
            std::uint32_t phaseCount = 0;
        };
        [[nodiscard]] const UnifiedVisStats& LatestUnifiedVisStats() const noexcept { return m_unifiedVisStats; }
        // Synchronous (stalling) diagnostic readback of the last frame's unified VisBuffer tile/pixel counters.
        [[nodiscard]] UnifiedVisStats ReadbackUnifiedVisStats() const;
        // Opt-in pure D3D11.0 demand-streamed material page cache (default OFF).
        void SetMaterialStreamCatalog(std::shared_ptr<const PhotoCatalog> catalog, MaterialSourceLoader loader);
        void ClearMaterialStreamCatalog() noexcept;
        void SetMaterialStreamingMB(std::uint32_t poolMB, std::uint32_t budgetMBPerFrame) noexcept;
        void FlushMaterialStreamingSync(std::uint32_t maxIterations = 8u);
        [[nodiscard]] bool UsingStreamedMaterials() const noexcept { return m_streamedMaterialsActive; }
        [[nodiscard]] MaterialStreamStats MaterialStreamingStats() const noexcept;
        [[nodiscard]] bool ValidateMaterialStreamingInvariants(std::string* outReason = nullptr) const;
        struct BvhCullStats
        {
            bool active = false;
            std::uint32_t rootsEmitted = 0;
            std::uint32_t nodesVisited = 0;
            std::uint32_t nodesPrunedError = 0;
            std::uint32_t nodesPrunedFrustum = 0;
            std::uint32_t leavesVisited = 0;
            std::uint32_t candidatesEmitted = 0;
        };
        [[nodiscard]] bool UsingGpuBvhCull() const noexcept {
            return m_config.gpuBvhCull && m_bvhShadersCompiled && m_bvhSceneReady &&
                   m_csBvhInstanceCull != nullptr && m_csBvhBuildArgs != nullptr && m_csBvhTraverse != nullptr &&
                   m_bvhIndirectArgs.buffer != nullptr && m_bvhIndirectArgs.uav != nullptr;
        }
        [[nodiscard]] bool RanGpuBvhLastFrame() const noexcept { return m_bvhRanLastFrame; }
        [[nodiscard]] std::uint32_t GpuBvhMinClusters() const noexcept { return m_gpuBvhMinClustersActive; }
        [[nodiscard]] std::uint32_t GpuBvhEligibleAssetCount() const noexcept { return m_bvhEligibleAssets; }
        [[nodiscard]] const std::string& GpuBvhFallbackReason() const noexcept { return m_bvhFallbackReason; }
        [[nodiscard]] bool UsingCompactStreamingPool() const noexcept { return m_stream.enabled && m_stream.compact; }
        [[nodiscard]] bool UsingBitstreamCompression() const noexcept { return m_stream.enabled && m_stream.bitstream; }
        [[nodiscard]] bool UsingCompressedVramPool() const noexcept { return m_stream.compressedVramPool; }
        [[nodiscard]] bool HasBitstreamDecodeShader() const noexcept { return m_csBitstreamDecode != nullptr; }
        [[nodiscard]] const std::string& BitstreamFallbackReason() const noexcept { return m_bitstreamFallbackReason; }
        [[nodiscard]] const std::string& CompressedVramPoolFallbackReason() const noexcept { return m_compressedVramFallbackReason; }
        [[nodiscard]] bool IsAssetBitstreamCompressed(std::uint32_t assetIndex) const noexcept
        {
            return m_stream.enabled && m_stream.bitstream &&
                   assetIndex < m_stream.assetBitstream.size() && m_stream.assetBitstream[assetIndex] != 0u;
        }
        // Test-only diagnostic hooks for deterministic fallback & immutability verification (off by default).
        void SetForceBitstreamCpuFallbackForTests(bool enable) noexcept { m_forceBitstreamCpuFallbackForTests = enable; }
        void SetForceBitstreamBufferAllocFailForTests(bool enable) noexcept { m_forceBitstreamBufferAllocFailForTests = enable; }
        void SetForceDecodedCacheSlotsForTests(std::uint32_t usableSlots) noexcept { m_forceDecodedCacheUsableSlotsForTests = usableSlots; }
        void FlushDecodedCacheStatsForTests();
        [[nodiscard]] bool ReadbackAssetGpuBoundsForTests(std::uint32_t assetIndex, float outAabbMin[3],
                                                          float outAabbMax[3], float outLodSphere[4]) const;
        // Synchronous diagnostic readback of the last frame's GPU BVH traversal counters (never called on hot path).
        [[nodiscard]] BvhCullStats ReadbackBvhCullStats() const;
        // Submission state. Delayed statistics report the completed frame,
        // including a hardware fallback when an index window fills up.
        [[nodiscard]] RasterBackend ActiveRasterBackend() const noexcept {
            if (!m_softwareRaster) return RasterBackend::Hardware;
            if (m_indexedCoverage) return RasterBackend::Coverage;
            return m_packedRaster ? RasterBackend::Nvapi : RasterBackend::Sm5;
        }
        [[nodiscard]] const char* ActiveRasterMode() const noexcept { return RasterBackendName(ActiveRasterBackend()); }
        [[nodiscard]] std::uint32_t ComputeDispatchesLastFrame() const noexcept { return m_dispatchesLastFrame; }
        [[nodiscard]] bool IndexedObjects() const noexcept { return m_config.indexedObjects; }
        [[nodiscard]] bool CompactWorkBuffers() const noexcept { return m_config.compactWorkBuffers; }
        [[nodiscard]] std::uint32_t IndexWindowCount() const noexcept { return CompactWorkBuffers() ? m_config.compactIndexWindows : 1u; }
        [[nodiscard]] std::uint32_t VisibleTriangleCapacity() const noexcept { return m_config.visibleTriangleCapacity; }
        [[nodiscard]] const SceneGpuSummary& Summary() const noexcept { return m_summary; }
        [[nodiscard]] std::uint32_t Width() const noexcept { return m_width; }
        [[nodiscard]] std::uint32_t Height() const noexcept { return m_height; }
        [[nodiscard]] ID3D11Device* Device() const noexcept { return m_device.Get(); }
        [[nodiscard]] ID3D11DeviceContext* Context() const noexcept { return m_context.Get(); }
        // First stored level covers 2x2 full-resolution pixels, plus odd trailing edges.
        [[nodiscard]] ID3D11Texture2D* HiZTexture() const noexcept { return m_hiz[0].tex.Get(); }
        [[nodiscard]] ID3D11RenderTargetView* BackBufferRtv() const noexcept { return m_backBufferRtv.Get(); }
        [[nodiscard]] const std::string& AdapterName() const noexcept { return m_adapterName; }
        [[nodiscard]] std::uint32_t CellCount() const noexcept { return m_cellCount; }
        [[nodiscard]] bool IsExternal() const noexcept { return m_external; }
        [[nodiscard]] bool HasScene() const noexcept { return m_sceneCommitted; }
        // Front-face winding used by the last pass (true: counter-clockwise).
        [[nodiscard]] bool LastFrontCounterClockwise() const noexcept { return m_lastFrontCCW; }
        // Process-local video memory (IDXGIAdapter3::QueryVideoMemoryInfo).
        [[nodiscard]] VideoMemoryBudget QueryVideoMemory() const;
        [[nodiscard]] std::uint64_t QueryProcessVideoMemoryBytes() const { return QueryVideoMemory().usage; }
        // Reads the resources that exist right now. Call it after a draw: grass and targets are created there.
        // Leaves out LandSurface, ReuseDistantGrass and photo mode textures, which are off by default.
        [[nodiscard]] VideoMemoryUse MeasureVideoMemory() const;
        // Debug layer only: returns (and clears) D3D11 warning/error messages emitted so far.
        [[nodiscard]] std::vector<std::string> DrainDebugMessages();

    private:
        struct GpuBuffer
        {
            ComPtr<ID3D11Buffer> buffer;
            ComPtr<ID3D11ShaderResourceView> srv;
            ComPtr<ID3D11UnorderedAccessView> uav;
        };

        struct PendingAsset
        {
            SnanAsset asset;
            std::vector<std::uint32_t> diffuseSlices;
            std::vector<std::uint32_t> normalSlices;
            std::vector<std::uint32_t> glowSlices;
            SnanDiskSource disk;
        };

        // Targets and fixed-function choices for one cull + draw execution.
        struct PassTargets
        {
            ID3D11RenderTargetView* rtvs[6] = {};
            DebugMode inspect = DebugMode::Lit;
            std::uint32_t rtvCount = 0;
            ID3D11DepthStencilView* dsv = nullptr;
            ID3D11ShaderResourceView* depthSrv = nullptr;
            ID3D11ShaderResourceView* sceneDepth = nullptr;
            float sceneDepthScale{}, sceneDepthOffset{};
            const ExternalRenderParams* composite = nullptr;
            DirectX::XMFLOAT4X4 compositeViewProj{};
            D3D11_VIEWPORT viewport{};
            ID3D11DepthStencilState* depthState = nullptr;
            bool gbuffer = false;
            bool photoDepthOnly = false;
            bool material = false; // surface data for the native resolve, no shading
            bool reverseZ = true;
            bool frontCCW = false;
        };

        struct PendingInstance
        {
            std::uint32_t assetIndex = 0;
            DirectX::XMFLOAT4X4 world{};
            std::uint32_t cellIndex = kInvalidCell;
            DirectX::XMFLOAT2 snow{};
            std::uint32_t condition{};
            bool treePlacement = false;
            bool questTree = false;
            InstanceMaterials materials;
            std::uint8_t emittanceIndex = 0;
            RigidSpin spin{};
            std::uint32_t formId = 0;
            std::uint32_t worldFlags = 0;
            std::int16_t cellX = 0;
            std::int16_t cellY = 0;
            std::uint32_t baseFormId = 0;
            std::array<float, 3> rotation{};
            float scale = 1.0f;
        };

        struct AnimatedInstance
        {
            std::uint32_t instanceIndex = 0;
            DirectX::XMFLOAT4X4 baseWorld{};
            RigidSpin spin{};
            NaniteInstanceGpu templateGpu{};
        };

        enum RasterStamp : std::size_t
        {
            ClearBegin, ClearEnd, RasterEnd, ReplayEnd, ResolveEnd,
            EmptyBegin, EmptyEnd, RasterStampCount
        };

        struct QuerySlot
        {
            ComPtr<ID3D11Query> disjoint;
            std::array<ComPtr<ID3D11Query>, 10> stamps;
            std::array<ComPtr<ID3D11Query>, RasterStampCount> rasterStamps;
            bool profileRaster = false;
            bool unifiedVisBuffer = false;
            ComPtr<ID3D11Buffer> statsStaging;
            bool pending = false;
            bool retired = false;
            bool externalMain = false;
            bool isWorldMap = false;
            RasterBackend rasterBackend = RasterBackend::Hardware;
            bool safetyOnly = false;
            bool hasTimestamps = false;
            bool statsResolved = false;
            bool timingsResolved = false;
            std::uint64_t frameIndex = 0;
            GpuFrameStats stats{};
            GpuPassTimings timings{};
        };

        bool RenderExternalView(const ExternalRenderParams& params, bool prewarm, DebugMode inspect = DebugMode::Lit);
        bool PrepareInspection(const ExternalRenderParams& params, const DirectX::XMFLOAT4X4& projection);
        bool CreateDevice(std::string* outError, ID3D11Device* headlessDevice);
        bool CompileShaders(std::string* outError);
        bool CreateStaticResources(std::string* outError);
        bool CreateSizeDependentResources(std::string* outError);
        bool CreateDepthResources(bool reverseZ, std::string* outError);
        bool CreateWorkBuffers(std::string* outError);

        bool CreateStructuredBuffer(GpuBuffer& out, std::uint32_t stride, std::uint32_t count, const void* data, bool uav, std::string* outError);
        bool CreateRawBuffer(GpuBuffer& out, std::uint32_t bytes, bool uav, bool srv, bool indirectArgs, std::string* outError, bool indexBuffer = false);

        void UpdateFrameConstants(const Camera& camera, const RenderSettings& settings);
        void FinalizeFrameConstants(const RenderSettings& settings, bool reverseZ, bool useHiZ, bool sceneSeed);
        void UploadFrameConstants(const NaniteFrameConstants& constants);
        bool ExecutePasses(const RenderSettings& settings, const PassTargets& targets, bool useHiZ, bool updateHistory,
            bool drawGrass = false);
        bool EnsureExternalTargets(std::uint32_t width, std::uint32_t height, std::string* outError);
        void ShadeDistantColor(const ExternalRenderParams& params);
        void CompositeIntoSkyrim(const ExternalRenderParams& params, const DirectX::XMFLOAT4X4& viewProjRelRevZ);
        bool EnsureNativeTargets();
        void UpdateHostDepthCopy(const ExternalRenderParams& p);
        void ResolveNativeLighting(const ExternalRenderParams& params, const DirectX::XMFLOAT4X4& viewProjRelRevZ, bool grass);
        void SetFrameFog(const ExternalRenderParams& params);
        void UploadCellMaskIfDirty();
        void UpdateAnimatedInstances(float timeSeconds);
        bool InitializeCommon(std::string* outError);
        void SetDispatchConstants(std::uint32_t phase, std::initializer_list<std::uint32_t> params);
        void BindCullResources(bool bindIndirectArgsUav);
        void UnbindCompute();
        struct OriginalBatch { std::uint32_t first, count; };
        void RunCullPhase(std::uint32_t phase, const OriginalBatch* originals = nullptr);
        void DrawPhase(std::uint32_t phase, const RenderSettings& settings, const PassTargets& targets, bool skipOpaque = false);
        void DrawWindow(std::uint32_t phase, const RenderSettings& settings, const PassTargets& targets,
                        std::uint32_t drawTable, bool skipOpaque = false);
        void BuildHiZ(const PassTargets& targets);
        ID3D11SamplerState* BindObjectTextures();
        bool EnsureSoftwareRaster(bool forceSm5, bool masked = false);
        bool EnsureSoftwareMaskedRaster();
        bool EnsureUnifiedVisBuffer();
        void ReleaseUnifiedVisResources();
        bool EnsureMaterialStreamCache();
        void DrawPhaseOpaqueVisWrite(std::uint32_t phase, const PassTargets& targets);
        void MergeSoftwareToUnifiedVis(const PassTargets& targets);
        void ResolveUnifiedVisBuffer(std::uint32_t phase, const PassTargets& targets, bool hasSw, bool recordStats);
        bool UpdateDrawConstants(const PassTargets& targets, UINT bucket, UINT phase, bool detailed);
        void EmitCoveredIndices(bool frontCCW);
        void RasterSoftware(const PassTargets& targets, bool payload);
        void ResolveSoftware(const PassTargets& targets);
        void BuildIndirectArgs(std::uint32_t counterOffset, std::uint32_t capacity, std::uint32_t itemsPerGroup, std::uint32_t argsOffset);
        void Dispatch2D(std::uint32_t groups);

        void CollectQueryResults(bool blocking);
        bool ResolveSlot(QuerySlot& slot, bool blocking);

        // GPU paged geometry streaming.
        static constexpr std::uint32_t kNoGroup = 0xFFFFFFFFu;

        struct StreamGroup
        {
            std::uint32_t clusterOffset = 0;      // global cluster range (contiguous)
            std::uint32_t clusterCount = 0;
            std::uint32_t parentOffset = 0;       // into m_stream.edges: coarser groups holding clusters simplified from this group
            std::uint32_t parentCount = 0;
            std::uint32_t asset = 0;
            std::uint32_t uploadBytes = 0;        // vertex + triangle bytes of all clusters
            std::uint32_t residentChildren = 0;   // finer groups currently resident (never evict while > 0)
            std::uint32_t depth = 0;
            std::uint64_t lastUsed = 0;           // frame index of the last GPU "used" feedback (or of the upload)
            std::uint32_t lruPrev = kNoGroup;
            std::uint32_t lruNext = kNoGroup;
            std::uint32_t visitStamp = 0;
            bool resident = false;
            bool pinned = false;
            bool speculative = false;
            bool disk = false;                    // non-pinned group of a disk-backed asset: payload comes from disk
        };

        struct StreamCluster
        {
            std::uint32_t srcVertex = 0;          // into m_stream.vertices (CPU backing store) or the .snan vertex section
            std::uint32_t srcTriangle = 0;        // into m_stream.triangles or the .snan triangle section
            std::uint32_t packedCounts = 0;
            std::uint32_t slot = 0xFFFFFFFFu;     // pool slot while resident (non-pinned, fixed mode)
        };
        static_assert(sizeof(StreamCluster) == 16);

        struct StreamReadbackSlot
        {
            std::uint64_t predictionEpoch = 0;
            ComPtr<ID3D11Buffer> staging;
            bool pending = false;
            std::uint32_t eye = 0;
            std::uint64_t frameIndex = 0;
        };

        // A disk read that completed: vertices (8 words each) then packed triangles of one group's covering ranges,
        // or (when bitstream == true) packed SNBC v1 cluster records indexed by clusterOffsets.
        struct DiskPayload
        {
            std::vector<std::uint32_t> words;
            std::uint32_t vertexBegin = 0;        // file-local index of words[0]'s vertex (raw mode)
            std::uint32_t vertexWords = 0;        // raw mode
            std::uint32_t triangleBegin = 0;      // raw mode
            std::uint64_t readyFrame = 0;         // frame the read completed (stale payloads are dropped)
            bool bitstream = false;
            std::vector<std::uint32_t> clusterOffsets; // [clusterCount + 1] word offsets into words (bitstream mode)
        };

        enum DiskState : std::uint8_t
        {
            kDiskNone = 0,
            kDiskInFlight = 1,
            kDiskReady = 2,
            kDiskFailed = 3
        };

        enum class UploadBatchMode : std::uint8_t
        {
            None = 0,
            Scatter = 1,
            Bitstream = 2,
            CompressedTier1 = 3
        };

        struct DecodedCacheConstants
        {
            std::uint32_t currentEpoch = 0u;
            std::uint32_t totalClusters = 0u;
            std::uint32_t usableSlots = 0u;
            std::uint32_t maxMisses = 0u;
            std::uint32_t slotVertices = 0u;
            std::uint32_t slotTriangles = 0u;
            std::uint32_t totalPoolVertices = 0u;
            std::uint32_t totalPoolTriangles = 0u;
            std::uint32_t clockOffset = 0u;
            std::uint32_t countByteOffset = 0u;
            std::uint32_t countCap = 0u;
            std::uint32_t passFlags = 0u;
            std::uint32_t uploadCmdCount = 0u;
            std::uint32_t pad[3] = {};
        };
        static_assert(sizeof(DecodedCacheConstants) == 64);

        struct DecodedCacheTimingSlot
        {
            ComPtr<ID3D11Query> disjoint;
            ComPtr<ID3D11Query> start;
            ComPtr<ID3D11Query> end;
            ComPtr<ID3D11Buffer> stateStaging; // 144 B copy of CacheState
            bool pending = false;
            bool retired = false;
            bool hasTimestamps = false;
            std::uint64_t frameIndex = 0;
        };

        struct DecodedCacheState
        {
            // Compiled compute shaders (NaniteDecodedCacheCS.hlsl, strictly null when CompressedVramPool=false).
            ComPtr<ID3D11ComputeShader> csCompressedUpload;
            ComPtr<ID3D11ComputeShader> csResetPass;
            ComPtr<ID3D11ComputeShader> csBuildCollectArgs;
            ComPtr<ID3D11ComputeShader> csCollectU4;
            ComPtr<ID3D11ComputeShader> csCollectU2;
            ComPtr<ID3D11ComputeShader> csBuildScanArgs;
            ComPtr<ID3D11ComputeShader> csCountVictims;
            ComPtr<ID3D11ComputeShader> csPrefixVictims;
            ComPtr<ID3D11ComputeShader> csGatherVictims;
            ComPtr<ID3D11ComputeShader> csAssign;
            ComPtr<ID3D11ComputeShader> csBuildDecodeArgs;
            ComPtr<ID3D11Buffer> cb;

            [[nodiscard]] bool ShadersReady() const noexcept
            {
                return csCompressedUpload && csResetPass && csBuildCollectArgs && csCollectU4 && csCollectU2 &&
                       csBuildScanArgs && csCountVictims && csPrefixVictims && csGatherVictims && csAssign &&
                       csBuildDecodeArgs && cb;
            }

            // Tier-1 Compressed VRAM Pool buffers (0 B when inactive).
            GpuBuffer compressedVramWords;    // StructuredBuffer<uint> + UAV: [0..pinnedWords) + non-root pool
            GpuBuffer compressedClusterMeta;  // StructuredBuffer<uint2> + UAV: (srcWordOff, wordCount:12 | assetIdx:20)
            GpuBuffer compressedCanopies;     // StructuredBuffer<float4>: 2 per asset

            // Tier-2 Decoded Active-Cut GPU LRU Cache metadata buffers (0 B when inactive).
            GpuBuffer clusterCacheSlot;       // uint[clusterCount], 0 = uncached, 1..usableSlots = slot
            GpuBuffer clusterTouchStamp;      // uint[clusterCount], epoch dedup
            GpuBuffer slotOwner;              // uint[totalSlots], 0xFFFFFFFF = free
            GpuBuffer slotLastUsedEpoch;      // uint[totalSlots], LRU epoch
            GpuBuffer missList;               // uint[maxMisses]
            GpuBuffer victimSlots;            // uint[maxMisses]
            GpuBuffer decodeCmds;             // BitstreamDecodeCmdGpu[maxMisses]
            GpuBuffer cacheState;             // RWByteAddressBuffer, 144 B
            GpuBuffer indirectArgs;           // RWByteAddressBuffer, 64 B, DRAWINDIRECT_ARGS
            ComPtr<ID3D11Buffer> surveyOverflowScratch; // 16 B GPU scratch to preserve Photo Mode survey overflow across clearStats()

            std::uint32_t totalClusters = 0u;
            std::uint32_t slotVertices = 0u;
            std::uint32_t slotTriangles = 0u;
            std::uint32_t totalSlots = 0u;
            std::uint32_t usableSlots = 0u;
            std::uint32_t maxMisses = 0u;
            std::uint32_t totalPoolVertices = 0u;
            std::uint32_t totalPoolTriangles = 0u;
            std::uint32_t epoch = 0u;
            std::uint32_t activePassEpoch = 0u;
            std::uint32_t clockOffset = 0u;
            std::uint32_t tier1PinnedWords = 0u;
            std::uint32_t tier1PoolWords = 0u;
            std::uint32_t tier1TotalWords = 0u;
            std::uint64_t decodedCacheBytes = 0ull;

            std::array<DecodedCacheTimingSlot, 8> readbackRing{};
            std::uint32_t readbackCursor = 0u;
            std::uint64_t lastTimingFrame = 0u;
        };

        struct BitstreamTimingSlot
        {
            ComPtr<ID3D11Query> disjoint;
            ComPtr<ID3D11Query> start;
            ComPtr<ID3D11Query> end;
            bool pending = false;
            bool retired = false;
            std::uint64_t frameIndex = 0;
        };

        struct PreEncodedBitstreamAsset
        {
            bool enabled = false;
            std::int8_t posExp = 0;
            std::vector<std::uint32_t> words;          // packed SNBC cluster records (in-memory assets only)
            std::vector<std::uint32_t> clusterOffset;  // asset-local cluster -> word offset (0xFFFFFFFF for pinned)
            std::vector<std::uint32_t> clusterWords;   // asset-local cluster -> word count
        };

        struct StreamingState
        {
            bool enabled = false;
            bool compact = false;
            bool bitstream = false;
            bool compressedVramPool = false;
            std::uint64_t poolBytesSetting = 0;
            std::uint64_t budgetBytesSetting = 8ull << 20u;
            std::uint32_t groupWords = 0;
            std::uint32_t assetWords = 0;
            std::uint32_t slotVertices = 0;
            std::uint32_t slotTriangles = 0;
            std::uint32_t slotCount = 0;
            std::uint32_t poolVertices = 0;
            std::uint32_t poolTriangles = 0;
            std::uint64_t compactPoolBytes = 0;
            std::uint64_t speculativeBytes = 0;
            CompactPoolAllocator vertexAlloc;
            CompactPoolAllocator triangleAlloc;
            std::uint32_t pinnedVertices = 0;
            std::uint32_t pinnedTriangles = 0;
            std::vector<StreamGroup> groups;
            std::vector<std::uint32_t> edges;             // parent lists (CSR)
            std::vector<StreamCluster> clusters;
            std::vector<CompactAllocHandle> compactVHandles; // sized to clusterCount only when compact == true (L1)
            std::vector<CompactAllocHandle> compactTHandles;
            // Tier-1 compressed VRAM pool non-root allocator (16-byte / 4-word blocks; empty when compressedVramPool == false).
            CompactPoolAllocator tier1Alloc;
            std::vector<CompactAllocHandle> tier1Handles;
            std::uint64_t tier1PoolBytes = 0;
            std::vector<SnanGpuVertex> vertices;          // CPU backing store (every cluster)
            std::vector<std::uint32_t> triangles;
            std::vector<std::uint32_t> freeSlots;
            std::vector<std::uint32_t> residencyBits;     // [groupWords] groups, [assetWords] assets fully resident
            std::vector<std::uint32_t> assetResidentGroups;
            std::vector<std::uint32_t> assetGroupCount;
            std::vector<std::uint32_t> assetGroupOffset;
            std::vector<std::uint32_t> pending;           // requested, not yet resident
            std::uint32_t speculativeSlots = 0;
            std::vector<std::uint32_t> predicted;         // expendable, never counted as demand
            std::vector<std::uint32_t> central;           // bitmask for visible priority at equal depth
            std::uint64_t predictionEpoch = 1;            // discard stale hints on cuts, disable or prewarm
            bool predicting = false;
            DirectX::XMFLOAT3 lastEye{}, lastForward{}, lead{};
            DirectX::XMFLOAT4 inverseTurn{};
            std::vector<std::uint32_t> requestStamp;      // dedupe of pending
            std::uint32_t requestEpoch = 0;
            std::uint32_t visitEpoch = 0;
            std::uint32_t lruHead = kNoGroup;             // most recently used
            std::uint32_t lruTail = kNoGroup;             // least recently used
            std::uint64_t lastFeedbackFrame = 0;
            bool haveFeedback = false;
            // A missing readback must never age the other eye's visible groups.
            std::array<std::uint64_t, 2> eyeFeedback{};
            [[nodiscard]] bool IsCold(std::uint64_t used, bool stereo) const noexcept {
                return stereo ? used < eyeFeedback[0] && used < eyeFeedback[1] : used < lastFeedbackFrame;
            }
            bool residencyDirty = false;
            std::array<StreamReadbackSlot, kQueryRingSize> readback{};
            std::uint32_t readbackCursor = 0;
            std::uint32_t residentCount = 0;
            std::uint32_t pinnedCount = 0;
            std::uint64_t pinnedBytes = 0;
            std::uint64_t uploadedBytesThisFrame = 0;
            // Upload batch (mapped lazily, flushed by DispatchStreamUploads).
            std::uint32_t uploadDataCapacityWords = 0;
            std::uint32_t uploadCmdCapacity = 0;
            std::uint32_t bitstreamUploadCmdCapacity = 0;
            UploadBatchMode batchMode = UploadBatchMode::None;
            std::uint32_t batchCmds = 0;
            std::uint32_t batchWords = 0;
            std::uint32_t* mappedData = nullptr;
            std::uint32_t* mappedCmds = nullptr;
            BitstreamDecodeCmdGpu* mappedBitstreamCmds = nullptr;
            // Bitstream compression backing store & per-asset metadata (empty when bitstream == false -> 0 B overhead).
            std::vector<std::uint8_t> assetBitstream;       // per asset: 1 = SNBC v1 active
            std::vector<std::int8_t> assetPosExp;           // per asset: crack-free power-of-two grid exponent E
            std::vector<std::uint8_t> clusterLod;           // per cluster: LOD level (for disk-backed worker encoding)
            std::vector<std::uint32_t> bitstreamWords;      // in-memory compressed SNBC cluster records
            std::vector<std::uint32_t> bitstreamClusterOffset; // per cluster word offset into bitstreamWords (0xFFFFFFFF if none)
            std::vector<std::uint32_t> bitstreamClusterWords;  // per cluster word count
            // Disk-backed streaming.
            bool anyDisk = false;
            bool allDisk = false;
            std::vector<TreeCanopy> canopies;
            std::vector<SnanDiskSource> assetDisk;        // per asset (invalid = in-memory)
            std::vector<std::uint8_t> diskState;          // per group (DiskState)
            std::unordered_map<std::uint32_t, DiskPayload> diskReady;
            std::vector<std::pair<std::uint32_t, std::uint64_t>> diskReadyOrder;   // FIFO (group, readyFrame), oldest first
            std::uint64_t diskReadyBytes = 0;
            std::uint64_t diskInFlightBytes = 0;
            std::uint32_t diskInFlight = 0;
            std::uint64_t diskCacheCapBytes = 64ull << 20u;
        };

        bool CommitSceneImpl(bool allowBitstream, std::string* outError,
                             std::span<const std::uint32_t> conditions, bool* outBitstreamAllocFailed);
        bool BuildStreamingState(std::vector<SnanGpuVertex>& vertices, std::vector<std::uint32_t>& triangles,
            std::vector<SnanGpuCluster>& clusters, const std::vector<SnanGpuGroup>& groups, const std::vector<NaniteAssetGpu>& assets,
            std::vector<SnanDiskSource> assetDisk, std::vector<TreeCanopy> canopies,
            std::vector<PreEncodedBitstreamAsset> preBitstream, std::string* outError,
            bool* outBitstreamAllocFailed = nullptr);
        bool BuildCompressedVramResources(bool streamingMode,
            std::vector<SnanGpuVertex>& vertices, std::vector<std::uint32_t>& triangles,
            std::vector<SnanGpuCluster>& clusters, const std::vector<SnanGpuGroup>& groups,
            const std::vector<NaniteAssetGpu>& assets, std::vector<SnanDiskSource> assetDisk,
            std::vector<TreeCanopy> canopies, std::vector<PreEncodedBitstreamAsset> preBitstream,
            std::string* outError, bool* outAllocFailed);
        void ResetDecodedCacheSceneResources();
        std::uint32_t AllocateDecodedCacheEpoch();
        void UpdateDecodedCacheCB(const DecodedCacheConstants& c);
        void EnsureActiveClustersDecoded(bool isSun, bool isSunDag, std::uint32_t phase, bool includeSwSurvivors);
        void ResolveDecodedCacheReadbacks(bool blocking);
        bool EvictForTier1Closure(const CompactPoolAllocator::ClassNeed& bNeed, bool& exhaustedCold);
        bool AllocateClosureTier1(std::span<const std::uint32_t> closure);
        void ResolveBitstreamTimings(bool blocking);
        bool EnsureScatterCmdBuffer();
        void ResetStreamingState();
        void BeginStreamingFrame();
        void UpdatePrediction(const ExternalRenderParams* view);
        void UpdateStreaming(bool blocking, bool unlimitedBudget);
        void CollectStreamingFeedback(bool blocking);
        void ProcessStreamingRequests(bool unlimitedBudget, bool blockingDisk);
        bool RequestDiskRead(std::uint32_t g, bool unlimited);
        void DrainDiskCompletions();
        bool EvictForSlots(std::uint32_t slotsNeeded);
        struct CompactColdBudget {
            bool computed = false;
            std::uint64_t coldVUnits = 0ull;
            std::uint64_t coldTUnits = 0ull;
        };
        bool EvictForClosure(const CompactPoolAllocator::ClassNeed& vNeed, const CompactPoolAllocator::ClassNeed& tNeed,
                             CompactColdBudget& coldBudget, bool& exhaustedCold);
        bool AllocateClosureCompact(std::span<const std::uint32_t> closure);
        void EvictGroup(std::uint32_t g);
        [[nodiscard]] bool MakeGroupResident(std::uint32_t g, bool speculative = false);
        [[nodiscard]] bool QueueClusterUpload(std::uint32_t clusterIndex, std::uint32_t assetIndex,
                                              std::uint32_t localClusterIndex, const DiskPayload* payload);
        void DispatchStreamUploads();
        void UploadResidencyIfDirty();
        void LruRemove(std::uint32_t g);
        void LruPushFront(std::uint32_t g);
        void TouchGroup(std::uint32_t g, std::uint64_t frame);
        void SetResidentBit(std::uint32_t g, bool resident);
        void RefreshStreamingStats();

        // Distant grass.
        bool CreateGrassResources(std::string* outError);
        void UpdateGrassWindow(const DirectX::XMFLOAT3& cameraWorldPos);
        void DrawGrassPass(const PassTargets& targets, bool hizValid);
        ID3D11ShaderResourceView* GrassCellMask(std::span<const std::uint32_t> words);
        [[nodiscard]] bool GrassActive(const RenderSettings& settings) const noexcept;

        RendererConfig m_config{};
        std::uint32_t m_width = 0;          // allocated target size
        std::uint32_t m_height = 0;
        std::uint32_t m_viewW = 0;          // logical (viewport) size of the current pass
        std::uint32_t m_viewH = 0;
        bool m_external = false;
        const D3D11NaniteRenderer* m_uploadOwner = nullptr; // identity only, never dereferenced
        std::filesystem::path m_shaderDir;
        std::unordered_map<std::wstring, std::uint64_t> m_shaderHashes;
        std::string m_adapterName;

        ComPtr<ID3D11Device> m_device;
        ComPtr<ID3D11DeviceContext> m_context;
        ComPtr<IDXGISwapChain1> m_swapChain;
        ComPtr<ID3D11RenderTargetView> m_backBufferRtv;
        ComPtr<ID3D11Texture2D> m_backBuffer;

        // Shaders
        ComPtr<ID3D11ComputeShader> m_csInstanceCull;
        ComPtr<ID3D11ComputeShader> m_csPredict;
        ComPtr<ID3D11ComputeShader> m_csOriginals;
        ComPtr<ID3D11ComputeShader> m_csBuildArgs;
        ComPtr<ID3D11ComputeShader> m_csGroupCull;
        ComPtr<ID3D11ComputeShader> m_csBvhInstanceCull;
        ComPtr<ID3D11ComputeShader> m_csBvhBuildArgs;
        ComPtr<ID3D11ComputeShader> m_csBvhTraverse;
        GpuBuffer m_bvhNodes;
        GpuBuffer m_bvhRoots;
        GpuBuffer m_assetBvhMeta;
        GpuBuffer m_bvhIndirectArgs;
        GpuBuffer m_bvhStats;
        ComPtr<ID3D11Buffer> m_bvhStatsStaging;
        bool m_bvhShadersCompiled = false;
        bool m_bvhSceneReady = false;
        bool m_bvhRanLastFrame = false;
        bool m_gpuBvhActiveThisFrame = false;
        std::uint32_t m_gpuBvhMinClustersActive = 0u;
        std::uint32_t m_bvhEligibleAssets = 0u;
        std::string m_bvhFallbackReason;
        ComPtr<ID3D11ComputeShader> m_csClusterCull;
        ComPtr<ID3D11ComputeShader> m_csBucketPrefix;
        ComPtr<ID3D11ComputeShader> m_csEmitTriangles;
        ComPtr<ID3D11ComputeShader> m_csHiZPair;
        ComPtr<ID3D11ComputeShader> m_csHybridCull, m_csHybridPrefix, m_csCoverageCull;
        ComPtr<ID3D11ComputeShader> m_csSwDepth, m_csSwPayload, m_csEmitCovered;
        ComPtr<ID3D11ComputeShader> m_csHybridCullMasked, m_csHybridPrefixMasked, m_csSwDepthMasked, m_csSwPayloadMasked, m_csSwPackedMasked;
        struct Inspection {
            ComPtr<ID3D11RenderTargetView> rtv;
            ComPtr<ID3D11ShaderResourceView> srv, scene;
            NaniteCompositeConstants constants{};
            std::uint64_t frame{};
            bool ready{}, owned{};
        } m_inspection;
        ComPtr<ID3D11PixelShader> m_psInspect[2][2], m_psInspectResolve[2], m_psWipe;
        ComPtr<ID3D11PixelShader> m_psInspectResolveMasked[2];
        ComPtr<ID3D11PixelShader> m_psVisResolve[3]; // standalone, forward MRT, native material
        ComPtr<ID3D11PixelShader> m_psVisResolveMasked[3];
        GpuBuffer m_swSurvivors, m_visDepth, m_visPayload;
        ComPtr<ID3D11ComputeShader> m_csSwPacked;
        GpuBuffer m_visPacked;
        bool m_nvapiProbed = false;
        bool m_nvapiMaskedProbed = false;
        bool m_swMaskedProbed = false;
        bool m_swMaskedCompiled = false;
        bool m_swMaskedPending = false;
        bool m_allowSyncSwRasterCompile = true;
        std::uint64_t m_shaderReloadGeneration = 0u;
        bool m_packedRaster = false;
        bool m_indexedCoverage = false;
        bool m_softwareRaster = false;
        bool m_softwareRasterMasked = false;
        ComPtr<ID3D11Texture2D> m_unifiedVisIdTex;
        ComPtr<ID3D11RenderTargetView> m_unifiedVisIdRtv;
        ComPtr<ID3D11ShaderResourceView> m_unifiedVisIdSrv;
        GpuBuffer m_visTileLists;
        GpuBuffer m_visTileCounts;
        GpuBuffer m_visTileDrawArgs;
        ComPtr<ID3D11Buffer> m_visTileCountsStaging;
        std::uint32_t m_visMaxTiles = 0;
        bool m_unifiedVisShadersCompiled = false;
        bool m_unifiedVisBuffer = false;
        bool m_streamedMaterialsActive = false;
        bool m_streamedMaterialsShadersCompiled = false;
        bool m_materialStreamInitFailed = false;
        UINT m_diffuseAtlasDim = 128u;
        UINT m_normalAtlasDim = 128u;
        std::unique_ptr<MaterialStreamCache> m_materialStream;
        ComPtr<ID3D11PixelShader> m_psStreamLit[2];
        ComPtr<ID3D11PixelShader> m_psStreamNativeMaterial;
        ComPtr<ID3D11PixelShader> m_psStreamVisResolve[3];
        ComPtr<ID3D11PixelShader> m_psStreamVisResolveMasked[3];
        ComPtr<ID3D11PixelShader> m_psStreamVisBinResolve[4][3];
        UnifiedVisStats m_unifiedVisStats{};
        ComPtr<ID3D11VertexShader> m_vsVisWrite;
        ComPtr<ID3D11PixelShader> m_psVisWrite;
        ComPtr<ID3D11PixelShader> m_psVisMerge;
        ComPtr<ID3D11ComputeShader> m_csVisTileClassify;
        ComPtr<ID3D11ComputeShader> m_csVisTileBuildArgs;
        ComPtr<ID3D11VertexShader> m_vsVisTile;
        ComPtr<ID3D11PixelShader> m_psVisBinResolve[4][3];
        ComPtr<ID3D11PixelShader> m_psVisBinInspect[4][2];
        ComPtr<ID3D11ComputeShader> m_csHiZReduce;
        ComPtr<ID3D11VertexShader> m_vsDraw[2];
        ComPtr<ID3D11VertexShader> m_vsLit[2];
        // Track 2 M0 (opt-in TreeSwayDisableDistance > 0): lazily compiled NANITE_WPO_CUTOFF=1 variants
        // so default-OFF shaders stay 100% SHA-256 bit-exact with baseline DXBC.
        struct WpoCutoffShaders {
            ComPtr<ID3D11VertexShader> vsDraw[2];
            ComPtr<ID3D11VertexShader> vsLit[2];
            ComPtr<ID3D11ComputeShader> csInstanceCull;
            ComPtr<ID3D11ComputeShader> csClusterCull;
            ComPtr<ID3D11ComputeShader> csHybridCull;
            ComPtr<ID3D11ComputeShader> csCoverageCull;
            ComPtr<ID3D11ComputeShader> csBvhInstanceCull;
            ComPtr<ID3D11ComputeShader> csBvhTraverse;
            ComPtr<ID3D11ComputeShader> csSwDepth;
            ComPtr<ID3D11ComputeShader> csSwPayload;
            ComPtr<ID3D11ComputeShader> csSwPacked;
            ComPtr<ID3D11ComputeShader> csEmitCovered;
            ComPtr<ID3D11ComputeShader> csHybridCullMasked;
            ComPtr<ID3D11ComputeShader> csSwDepthMasked;
            ComPtr<ID3D11ComputeShader> csSwPayloadMasked;
            ComPtr<ID3D11ComputeShader> csSwPackedMasked;
            ComPtr<ID3D11PixelShader> psVisResolve[3];
            ComPtr<ID3D11PixelShader> psInspectResolve[2];
            ComPtr<ID3D11PixelShader> psStreamVisResolve[3];
            ComPtr<ID3D11PixelShader> psVisResolveMasked[3];
            ComPtr<ID3D11PixelShader> psInspectResolveMasked[2];
            ComPtr<ID3D11PixelShader> psStreamVisResolveMasked[3];
            ComPtr<ID3D11VertexShader> vsVisWrite;
            ComPtr<ID3D11PixelShader> psVisBinResolve[4][3];
            ComPtr<ID3D11PixelShader> psVisBinInspect[4][2];
            ComPtr<ID3D11PixelShader> psStreamVisBinResolve[4][3];
            bool baseReady = false;
            bool swReady = false;
            bool swPackedProbed = false;
            bool swPackedMaskedProbed = false;
            bool swMaskedReady = false;
            bool unifiedVisReady = false;
            bool failed = false;
            void Reset() noexcept { *this = {}; }
        } m_wpo;
        bool m_wpoCutoffActive = false;
        bool EnsureWpoCutoffShaders(bool needSw, bool needSwMasked, bool needPacked, bool needPackedMasked, bool needUnifiedVis);
        ComPtr<ID3D11PixelShader> m_psLit[2][2];
        struct NativeTarget
        {
            ComPtr<ID3D11RenderTargetView> rtv;
            ComPtr<ID3D11ShaderResourceView> srv;
        };
        struct
        {
            ComPtr<ID3D11PixelShader> material[2], resolve, grassMaterial, grassLodMaterial, grassResolve;
            ComPtr<ID3D11VertexShader> grassVs[2]; // [indexed]
            ComPtr<ID3D11Buffer> constants, zeros;
            std::array<NativeTarget, 5> targets;
            std::uint32_t width{}, height{};
            struct View // what an eye was drawn with, for its overlays
            {
                std::uint32_t width{}, height{};
                D3D11_VIEWPORT viewport{};
                NaniteFrameConstants frame{};
                DirectX::XMFLOAT4X4 viewProjRel{};
                bool resolved{}, grass{}, frontCCW{};
            };
            std::array<View, 2> views;
            std::uint32_t eye{}; // of the last main pass
            UINT mipBiasIndex = 36 * 4 + 3; // Developer shaders require c36.w.
            bool overlays{}, combined{}, terrainPages{}, snowCoverCompiled{}, snowCoverActive{};
            ComPtr<ID3D11Texture2D> sceneDepth, hostCopy, hostCopy16; // the textures the views below belong to
            ComPtr<ID3D11ShaderResourceView> sceneDepthSrv;
            ComPtr<ID3D11UnorderedAccessView> hostCopyUav, hostCopy16Uav;
        } m_native;
        ComPtr<ID3D11ComputeShader> m_csNativeDepth[2]; // [reversedSceneDepth]
        // [gbuffer][alphaTest]
        ComPtr<ID3D11PixelShader> m_psDraw[2][2];
        ComPtr<ID3D11VertexShader> m_vsFullscreen;
        // [normal][motion]
        ComPtr<ID3D11PixelShader> m_psComposite[2][2];
        ComPtr<ID3D11PixelShader> m_psDepthCopy;
        ComPtr<ID3D11PixelShader> m_psVisibleDepth;
        ComPtr<ID3D11PixelShader> m_psVisibleCopy;
        ComPtr<ID3D11PixelShader> m_psWithOwnership[2][2];
        ComPtr<ID3D11PixelShader> m_psNativeTies[2][2], m_psNativeTiesWithOwnership[2][2];
        ComPtr<ID3D11PixelShader> m_psNativeTieDepth;
        ComPtr<ID3D11ComputeShader> m_csNativeTies;
        bool m_nativeTiesActive{};
        ComPtr<ID3D11PixelShader> m_psScreenShade;
        ComPtr<ID3D11PixelShader> m_psScreenShadeNear;
        ComPtr<ID3D11Buffer> m_nearShadowCb;
        ComPtr<ID3D11SamplerState> m_samplerShadowCmp;
        std::unique_ptr<DistantReuse> m_reuse;
        bool m_reusing{}, m_reuseStale{}, m_reuseFailed{};
        std::uint64_t m_reuseFrame{}; // The host frame that last used it.
        ComPtr<ID3D11PixelShader> m_psWaterHorizon;
        ComPtr<ID3D11PixelShader> m_psImageFog;
        ComPtr<ID3D11PixelShader> m_psMaskedFog;
        ComPtr<ID3D11ComputeShader> m_csCompareRGB;
        ComPtr<ID3D11ComputeShader> m_csFogBackdrop;
        ComPtr<ID3D11ShaderResourceView> m_fogBackdropSrv;
        ComPtr<ID3D11UnorderedAccessView> m_fogBackdropUav;
        ComPtr<ID3D11BlendState> m_bsNearFog;
        ComPtr<ID3D11BlendState> m_bsDissolve; // first target only: alpha blend, target alpha kept
        bool m_fogBackdropReady{}, m_fogBackdropUnavailable{};
        // Native ownership is consumed before fog can reuse the packed mask.
        ComPtr<ID3D11ShaderResourceView> m_packedMaskSrv;
        ComPtr<ID3D11UnorderedAccessView> m_packedMaskUav;
        UINT m_maskWidth{}, m_maskHeight{};
        bool m_maskedFog{}, m_fogMaskFits{}, m_maskUnavailable{};
        ComPtr<ID3D11Buffer> m_imageFogCb;
        ComPtr<ID3D11RenderTargetView> m_ownedRtv;
        ComPtr<ID3D11ShaderResourceView> m_ownedSrv;
        ComPtr<ID3D11ShaderResourceView> m_lateSceneDepth;
        ComPtr<ID3D11Resource> m_latePostZ;
        ComPtr<ID3D11RenderTargetView> m_lateColor, m_capturedColor;
        ComPtr<ID3D11Texture2D> m_beforeFog;
        ComPtr<ID3D11ShaderResourceView> m_beforeFogSrv;
        DXGI_FORMAT m_beforeFogFormat = DXGI_FORMAT_UNKNOWN;
        UINT m_ownedWidth{}, m_ownedHeight{};
        void BeginReuse(const ExternalRenderParams& params, bool fullView);
        bool PrepareOwnership(const ExternalRenderParams& params);
        bool CompatibleSurfaceViews(const ExternalRenderParams& params, double& a, double& b) const;
        bool PrepareNativeTies(const ExternalRenderParams& params);
        void TransitionCells(const ExternalRenderParams& params, float depthA, float depthB);
        struct CellHistory {
            ComPtr<ID3D11ShaderResourceView> srv;
            ComPtr<ID3D11RenderTargetView> rtv;
            ComPtr<ID3D11BlendState> blend;
            ComPtr<ID3D11Buffer> constants;
            std::array<std::uint32_t, kCellMaskWords> visible{};
            std::vector<ObjectPlacement> objectHandoff;
            DirectX::XMFLOAT4X4 viewProj{};
            DirectX::XMFLOAT3 eye{}, adjustment{};
            std::uint32_t width{}, height{};
            std::uint64_t frame{};
            double captured{};
            ComPtr<ID3D11Query> coverage;
            CellFadeSample pending{};
            std::optional<CellFadeSample> result;
            bool fading{};
        } m_cellHistory;
        ComPtr<ID3D11PixelShader> m_psCellHistory, m_psCellBlend;
        bool CaptureFogBackdrop(const ExternalRenderParams& params);
        bool EnsurePackedMask(UINT width, UINT height);
        void DispatchPackedMask(ID3D11ComputeShader* shader, ID3D11ShaderResourceView* const (&inputs)[6]);
        bool CaptureFogMask(ID3D11ShaderResourceView* color, ID3D11Resource* expected);
        ComPtr<ID3D11BlendState> m_bsMultiply;
        ComPtr<ID3D11BlendState> m_bsWaterHorizon;

        // Fixed-function state
        ComPtr<ID3D11Buffer> m_frameCb;
        ComPtr<ID3D11Buffer> m_dispatchCb;
        ComPtr<ID3D11Buffer> m_drawCb;
        ComPtr<ID3D11Buffer> m_emittanceCb;
        ComPtr<ID3D11Buffer> m_compositeCb;
        std::array<DirectX::XMFLOAT4, 256> m_lastEmittance{};
        bool m_emittanceDirty = true;
        void UpdateEmittanceConstants(const DirectX::XMFLOAT3& fallbackGlow,
                                      const std::array<DirectX::XMFLOAT4, 256>* palette);
        ComPtr<ID3D11RasterizerState> m_rsCullBackCW;     // front = clockwise
        ComPtr<ID3D11RasterizerState> m_rsCullBackCCW;    // front = counter-clockwise
        ComPtr<ID3D11RasterizerState> m_rsCullNone, m_rsCullNoneCCW;
        ComPtr<ID3D11RasterizerState> m_rsCullBackCWAlpha, m_rsCullBackCCWAlpha;
        ComPtr<ID3D11RasterizerState> m_rsCullNoneAlpha, m_rsCullNoneCCWAlpha;
        ComPtr<ID3D11DepthStencilState> m_dsReverse;
        ComPtr<ID3D11DepthStencilState> m_dsReverseEqual;
        ComPtr<ID3D11DepthStencilState> m_dsStandard;
        ComPtr<ID3D11DepthStencilState> m_dsStandardLessEqual;
        ComPtr<ID3D11DepthStencilState> m_dsReadOnlyReverse;
        ComPtr<ID3D11DepthStencilState> m_dsReadOnlyStandard;
        ComPtr<ID3D11DepthStencilState> m_dsDisabled;
        ComPtr<ID3D11SamplerState> m_samplerLinearWrap;
        ComPtr<ID3D11SamplerState> m_samplerLinearClamp;
        ComPtr<ID3D11SamplerState> m_opaqueSamplers[2];
        ComPtr<ID3D11Texture2D> m_fallbackAtlasTex;
        ComPtr<ID3D11ShaderResourceView> m_fallbackAtlasSrv;
        ComPtr<ID3D11Texture2D> m_fallbackGlowTex;
        ComPtr<ID3D11ShaderResourceView> m_fallbackGlowSrv;
        ComPtr<ID3D11Texture2D> m_ownedGlowTex;
        ComPtr<ID3D11ShaderResourceView> m_glowAtlasSrv;
        ComPtr<ID3D11PixelShader> m_psGlowBlit[2]; // [0] = 256x256 (>16 maps), [1] = 512x512 (<=16 maps)
        ComPtr<ID3D11ShaderResourceView> m_diffuseAtlasSrv, m_overflowAtlasSrv;
        ComPtr<ID3D11ShaderResourceView> m_normalAtlasSrv, m_normalOverflowSrv;
        std::unique_ptr<LandPass> m_land;
        std::unique_ptr<VirtualTerrainPass> m_virtualTerrain;
        std::unique_ptr<TerrainLighting> m_terrain;
        TerrainLighting::Binding m_terrainBinding{};
        ComPtr<ID3D11ShaderResourceView> m_lampGrid, m_specular, m_specularOverflow;
        ComPtr<ID3D11ShaderResourceView> m_cellWater; // R32_FLOAT, kCellGridSide squared
        DistantSun m_distantSun;
        GpuBuffer m_sunCasterCells;
        ComPtr<ID3D11ComputeShader> m_csSunCount, m_csSunCull, m_csSunArgs;
        ComPtr<ID3D11VertexShader> m_vsSun;
        ComPtr<ID3D11PixelShader> m_psSun, m_psSunRange;
        // Track A M1: lazily compiled DistantSun Cluster-DAG shaders (never compiled when NaniteShadowLod=false).
        ComPtr<ID3D11ComputeShader> m_csSunDagInstCull, m_csSunDagBuildArgs, m_csSunDagGroupCull;
        ComPtr<ID3D11ComputeShader> m_csSunDagPrefixArgs, m_csSunDagCoarseFallback, m_csSunDagFinalizeRetry, m_csSunDagEmitIndices;
        ComPtr<ID3D11VertexShader> m_vsSunDagDepth, m_vsSunDagAlpha;
        ComPtr<ID3D11PixelShader> m_psSunDagAlpha;
        bool m_sunDagShadersCompiled = false;
        bool m_sunDagShadersFailed = false;
        std::string m_sunDagLastError;
        bool EnsureSunDagShaders(std::string* outError = nullptr);
        bool PrepareDistantSun(const ExternalRenderParams* view);
        void DrawDistantSun();
        void DrawDistantSunDag();
        ComPtr<ID3D11PixelShader> m_psNativeSun, m_psCoarseGround;
        ComPtr<ID3D11BlendState> m_bsMinRed;
        ComPtr<ID3D11Buffer> m_nativeSunCb;
        bool m_enableNormals = true, m_enableSnow = true;
        float m_snowStrength = 1.f, m_invCanopyFadeDistance = 0.f;
        std::uint32_t m_snowColor = 0;
        std::uint32_t m_opaqueDetail = 0;
        float m_upscalerMipBias = 0.0f;
        ComPtr<ID3D11BlendState> m_bsOpaque;
        ComPtr<ID3D11BlendState> m_bsAdditive;
        ComPtr<ID3D11BlendState> m_bsFxAlpha;
        ComPtr<ID3D11BlendState> m_bsFxAdditive;

        // Render targets
        ComPtr<ID3D11Texture2D> m_colorTex;
        ComPtr<ID3D11RenderTargetView> m_colorRtv;
        // External mode intermediates.
        ComPtr<ID3D11Texture2D> m_distantColorTex;          // R16G16B16A16_FLOAT
        ComPtr<ID3D11RenderTargetView> m_distantColorRtv;
        ComPtr<ID3D11ShaderResourceView> m_distantColorSrv;
        ComPtr<ID3D11Texture2D> m_distantNormalTex;         // R10G10B10A2_UNORM world normal
        ComPtr<ID3D11RenderTargetView> m_distantNormalRtv;
        ComPtr<ID3D11ShaderResourceView> m_distantNormalSrv;
        ComPtr<ID3D11Texture2D> m_depthTex;
        ComPtr<ID3D11DepthStencilView> m_depthDsv;
        ComPtr<ID3D11ShaderResourceView> m_depthSrv;
        bool m_depthIsReverse = true;
        // One per eye. The pyramid starts at the corner of the viewport, not of the target.
        struct HiZHistory {
            ComPtr<ID3D11Texture2D> tex;
            ComPtr<ID3D11ShaderResourceView> srvAll;
            std::vector<ComPtr<ID3D11ShaderResourceView>> mipSrvs;
            std::vector<ComPtr<ID3D11UnorderedAccessView>> mipUavs;
            std::uint32_t mipCount = 1;
            std::uint32_t width = 0, height = 0; // full resolution that the levels were made for
            std::uint32_t viewW = 0, viewH = 0;  // logical size of the last external main pass
            DirectX::XMFLOAT4X4 viewProj{};
            bool valid = false;
        };
        std::array<HiZHistory, 2> m_hiz;
        std::uint32_t m_eye = 0;
        [[nodiscard]] HiZHistory& Hiz() noexcept { return m_hiz[m_eye]; }
        void ForgetHiZ() noexcept { for (auto& h : m_hiz) h.valid = false; }
        [[nodiscard]] HRESULT CreateHiZ(HiZHistory& history, std::uint32_t width, std::uint32_t height);

        // Scene buffers
        GpuBuffer m_vertices;
        GpuBuffer m_triangles;
        GpuBuffer m_clusters;
        GpuBuffer m_groups;
        GpuBuffer m_assets;
        GpuBuffer m_levels;
        GpuBuffer m_sortedGroups;
        GpuBuffer m_instances;
        GpuBuffer m_instanceBounds;
        GpuBuffer m_materials;
        GpuBuffer m_cellMask;
        GpuBuffer m_residency;              // GroupResidentBits + asset fully-resident bits (1-word dummy when static)
        GpuBuffer m_streamUploadCmds;       // dynamic uint4 (cluster, dstVertex, dstTriangle, srcWord)
        GpuBuffer m_streamBitstreamCmds;    // dynamic BitstreamDecodeCmdGpu (64 B, allocated only when m_stream.bitstream)
        GpuBuffer m_streamUploadData;       // dynamic uint words (raw V+T or compressed SNBC words)
        ComPtr<ID3D11ComputeShader> m_csStreamScatter;
        ComPtr<ID3D11ComputeShader> m_csBitstreamDecode;
        std::string m_bitstreamFallbackReason;
        std::string m_compressedVramFallbackReason;
        bool m_forceBitstreamCpuFallbackForTests = false;
        bool m_forceBitstreamBufferAllocFailForTests = false;
        std::uint32_t m_forceDecodedCacheUsableSlotsForTests = 0u;
        DecodedCacheState m_decodedCache;
        std::array<BitstreamTimingSlot, 8> m_bitstreamTiming{};
        std::uint32_t m_bitstreamTimingCursor = 0;
        std::uint64_t m_bitstreamTimingLastFrame = 0;
        StreamingState m_stream;
        GeometryStreamingStats m_streamStats{};
        std::shared_ptr<const DiskBackingStore> m_diskStore;
        std::unique_ptr<DiskPageLoader> m_diskLoader;

        // Distant grass.
        struct GrassState
        {
            bool loaded = false;
            bool enabled = true;
            float maxDistance = 24000.0f;
            float nativeLimit = 0.0f;
            float fullDistance = 0.0f;
            SgrsGrassCache cpu;                                  // meshes + every instance (sliding window source)
            std::vector<std::uint32_t> cellGrid;                 // per cell record: CellGridIndex
            std::vector<DirectX::XMFLOAT4> cellRootBounds;       // XY extents of the placement origins per source cell
            std::vector<std::uint32_t> cellCullSpheres;          // packed conservative bounds, zero if unrepresentable
            std::vector<std::uint32_t> cellFirstGroup;           // retained descriptor offset by immutable SGRS cell
            std::vector<std::uint32_t> descriptors;              // uint4 per cull workgroup, followed by indexed draw ranges
            struct Topology {
                std::uint32_t firstIndex;
                std::uint32_t indexCount;
                std::uint32_t windowCount;
                std::uint32_t source = UINT32_MAX; // thinned draws fill the range of this one from its end
            };
            std::vector<Topology> topologies;
            std::vector<std::uint32_t> cellTopologyCounts;       // empty on the chunk fallback
            ComPtr<ID3D11ShaderResourceView> lodTexture;
            bool lodWindow = false;
            bool indexedWindow = false;
            bool windowValid = false;
            std::int32_t windowCellX = 0;
            std::int32_t windowCellY = 0;
            float windowDistance = 0.0f;
            std::uint32_t windowInstanceCount = 0;
            std::uint32_t workgroupCount = 0;
            std::uint32_t cardTileCapacity = 0;
            std::uint32_t argsBytes = 0;
            std::uint32_t windowCapacity = 0;
            std::uint32_t visibleCapacity = 0;                   // entries in m_grassVisible, at least the chunk capacity
            std::uint32_t descriptorCapacity = 0;
            bool statsPending = false;
        };
        GrassState m_grass;
        bool m_useGrassLod = true; // Standalone callers opt in by passing the companion at upload.
        float m_grassThinPixels = 5.f;
        float m_grassBrightness = 1.f;
        float m_grassSaturation = 1.f;
        float m_treeBrightness = 1.f;
        float m_treeSaturation = 1.f;
        float m_objectBrightness = 1.f;
        float m_objectSaturation = 1.f;
        GrassSummary m_grassSummary{};
        GpuBuffer m_grassVertices;
        GpuBuffer m_grassIndices;
        GpuBuffer m_grassMeshes;
        GpuBuffer m_grassYawBounds;         // optional, 256 rotated AABBs per mesh
        GpuBuffer m_grassInstances;          // sliding window
        GpuBuffer m_grassDescriptors;        // workgroups and draw ranges
        GpuBuffer m_grassCellMask;
        std::array<std::uint32_t, kCellMaskWords> m_grassCellBits{};
        GpuBuffer m_grassVisible;            // instance indices or packed chunks for the fallback
        GpuBuffer m_grassArgs;               // indirect arguments (raw)
        ComPtr<ID3D11Buffer> m_grassIndexBuffer;
        GpuBuffer m_grassStats;              // raw counters
        ComPtr<ID3D11Buffer> m_grassCb;
        ComPtr<ID3D11Buffer> m_grassStatsStaging;
        ComPtr<ID3D11ComputeShader> m_csGrassCull;
        ComPtr<ID3D11ComputeShader> m_csGrassArgs;
        ComPtr<ID3D11ComputeShader> m_csGrassCardArgs;
        ComPtr<ID3D11ComputeShader> m_csGrassCardScatter;
        ComPtr<ID3D11VertexShader> m_vsGrass;
        ComPtr<ID3D11VertexShader> m_vsIndexedGrass;
        ComPtr<ID3D11VertexShader> m_vsGrassLod;
        ComPtr<ID3D11PixelShader> m_psGrassLod[2];
        ComPtr<ID3D11PixelShader> m_psGrass[2];   // [gbuffer]

        // Distant FX overlay pass (world.sfx -> NaniteFx.hlsl).
        struct FxDrawInstanceGpu
        {
            float world0[4];
            float world1[4];
            float world2[4];
            float pivot[3];
            std::uint32_t materialAndFade; // low 16: materialIndex, high 16: f16(maxDistance / 16)
        };
        static_assert(sizeof(FxDrawInstanceGpu) == 64);

        struct FxPassConstants
        {
            DirectX::XMFLOAT4X4 viewProj;
            float origin[3];
            float timeSec;
            std::uint32_t cameraRelative;
            std::uint32_t vertexOffset;
            std::uint32_t instanceBase;
            std::uint32_t compacted;
        };
        static_assert(sizeof(FxPassConstants) == 96);

        struct FxCpuSubmesh
        {
            std::uint32_t materialIndex{};
            std::uint32_t vertexOffset{};
            std::uint32_t indexOffset{};
            std::uint32_t indexCount{};
            float pivot[3]{};
            bool additive{};
            bool doubleSided{};
            bool testDepth{};
            DirectX::XMFLOAT3 lo{}, hi{};
        };
        struct FxCpuAsset
        {
            std::uint32_t firstSubmesh{};
            std::uint32_t submeshCount{};
            std::uint32_t kind{};
        };
        struct FxCpuInstance
        {
            float world0[4]{};
            float world1[4]{};
            float world2[4]{};
            float sphereCenter[3]{};
            float sphereRadius{};
            std::uint32_t assetIndex{};
            std::uint32_t cellIndex{kInvalidCell};
            std::uint32_t condition{};
            std::uint32_t formId{};
            float maxDistance{250000.f};
            std::uint16_t maxDistHalf{};
            std::int16_t windowSource{}; // 1..255 = XEMI palette, -1 = timed exterior glow
            std::uint32_t windowOwner{UINT32_MAX}; // opaque instance for this draw
        };
        struct FxState
        {
            bool ready = false;
            GpuBuffer vertices;
            ComPtr<ID3D11Buffer> indexBuffer;
            GpuBuffer materials;
            ComPtr<ID3D11Texture2D> atlasTex;
            ComPtr<ID3D11ShaderResourceView> atlasSrv;
            ComPtr<ID3D11Buffer> instanceBuffer;
            ComPtr<ID3D11ShaderResourceView> instanceSrv;
            std::uint32_t instanceCapacity = 0;
            std::vector<FxCpuAsset> assets;
            std::vector<FxCpuSubmesh> submeshes;
            std::vector<FxCpuInstance> instances;
            struct DrawBatch {
                std::uint32_t submeshIndex{};
                std::uint32_t instanceBase{};
                std::uint32_t instanceCount{};
                bool additive{};
                bool doubleSided{};
                std::uint32_t indirectOffset = UINT_MAX;
            };
            std::vector<std::pair<std::uint32_t, std::uint32_t>> visiblePairs; // (submeshIdx, instIdx)
            std::vector<FxDrawInstanceGpu> stagedInstances;
            std::vector<DrawBatch> batches;
            std::uint32_t drawnInstancesLastFrame = 0;
        };
        FxState m_fx;
        float m_fxTime = 0.0f;
        ComPtr<ID3D11VertexShader> m_vsFx;
        ComPtr<ID3D11PixelShader> m_psFx;
        ComPtr<ID3D11Buffer> m_fxCb;
        ComPtr<ID3D11ComputeShader> m_csFxCull;
        ComPtr<ID3D11Buffer> m_fxCullCb;
        void CullFxBatches(const ExternalRenderParams& view);
        std::vector<std::uint32_t> m_hiddenFormIdSet;
        void DrawFxPass(ID3D11RenderTargetView* rtv, ID3D11DepthStencilView* dsv, const D3D11_VIEWPORT& vp,
                        const DirectX::XMFLOAT4X4& viewProj, const DirectX::XMFLOAT3& origin,
                        bool cameraRelative, bool reverseZ, bool frontCCW, const ExternalRenderParams* main = nullptr);
        void DrawFxBatches(ID3D11RenderTargetView* rtv, ID3D11DepthStencilView* dsv, const D3D11_VIEWPORT& vp,
                           const DirectX::XMFLOAT4X4& viewProj, const DirectX::XMFLOAT3& origin,
                           bool cameraRelative, bool reverseZ, bool frontCCW);

        // Work buffers
        GpuBuffer m_workState;
        GpuBuffer m_stats;
        GpuBuffer m_candidates;
        GpuBuffer m_clusterScratch; // sequentially stores chunks, then survivors, once per phase
        GpuBuffer m_phase2Instances;
        GpuBuffer m_indirectArgs;
        GpuBuffer m_visibleTris;
        std::uint32_t m_phase2InstanceCapacity = 1;

        // Scene CPU state
        std::vector<PendingAsset> m_pendingAssets;
        std::vector<PendingInstance> m_pendingInstances;
        std::vector<AnimatedInstance> m_animatedInstances;
        float m_lastAnimTime = 0.0f;
        bool m_animDirty = false;
        std::vector<std::uint32_t> m_cellBits;
        std::size_t m_cellWords{};
        std::size_t m_conditionWords{};
        std::size_t m_instanceMaskOffset{};
        std::size_t m_instanceMaskWords{};
        std::uint32_t m_cellCount = 0;
        bool m_cellMaskDirty = false, m_conditionsDirty = false;
        std::uint32_t m_instanceCount = 0;
        struct FormInstance {
            std::uint32_t form, instance, cell, condition;
            auto operator<=>(const FormInstance&) const = default;
        };
        struct InstanceCookedMeta {
            static constexpr std::uint8_t kHasSnow = 1u << 0;
            static constexpr std::uint8_t kAnimated = 1u << 1;
            static constexpr std::uint8_t kQuestTree = 1u << 2;
            static constexpr std::uint8_t kObjectPlacement = 1u << 3;
            std::uint32_t baseFormId{};
            std::uint16_t materialFlagsOr{};
            std::uint16_t materialFlagsAnd{};
            std::uint32_t worldFlags{};
            std::array<float, 3> pos{};
            std::array<float, 3> rot{};
            float scale{1.0f};
            std::uint8_t flags{};
        };
        std::vector<FormInstance> m_formInstances; // sorted by (formId, instanceIndex)
        std::vector<InstanceCookedMeta> m_instanceCookedMeta; // indexed by instanceIndex
        std::vector<PersistentRefCandidate> m_persistentRefs;
        std::uint64_t m_sceneGeneration = 0;
        std::vector<ObjectPlacement> m_objectPlacements;
        std::vector<ObjectPlacement> m_objectHandoff, m_objectDissolve;
        std::vector<std::uint32_t> m_activeXorInstances;
        std::vector<std::uint32_t> m_scratchXorInstances;
        std::vector<std::uint32_t> m_scratchWhitelistAll;
        std::vector<std::uint32_t> m_scratchWhitelistVisible;
        std::vector<ObjectPlacement> m_scratchDissolve;
        bool m_hadWhitelistForms{false};
        void UpdateObjectHandoff(std::span<const ObjectPlacement> objects, std::span<const ObjectPlacement> dissolve,
                                 std::span<const std::uint32_t> whitelistForms = {});
        std::vector<std::uint32_t> m_hiddenInstances;
        std::vector<std::uint32_t> m_scratchHiddenInstances;
        std::vector<std::uint32_t> m_scratchHiddenFormInstances;
        std::vector<OriginalBatch> m_originalBatches;
        std::vector<std::uint8_t> m_bucketClass;           // bit 0: double-sided, bit 1: alpha-tested
        std::uint32_t m_bucketCount = 0;
        SceneGpuSummary m_summary{};
        bool m_sceneCommitted = false;

        // Frame state
        NaniteFrameConstants m_frame{};
        PrewarmProgress m_prewarm{};
        bool m_prevReverseZ = true;
        bool m_lastWasWorldMap = false;
        std::uint64_t m_frameIndex = 0;
        bool m_lastFrontCCW = false;
        std::uint32_t m_drawCallsLastFrame = 0;
        std::uint32_t m_dispatchesLastFrame = 0;

        std::array<QuerySlot, kQueryRingSize> m_querySlots{};
        // The head can finish even while subsequent skipped main passes
        // accumulate overflow in the tail. Neither slot publishes telemetry.
        std::array<QuerySlot, 2> m_skippedMain{};
        bool m_deferReadbacks = false;
        std::uint32_t m_lastSlot = 0;
        GpuFrameStats m_latestStats{};
        GpuFrameStats m_latestMainStats{};
        std::optional<GpuFrameStats> m_rejectedMain;
        std::optional<GpuFrameStats> m_rejectedWorldMap;
        GpuPassTimings m_latestTimings{};
    };
}
