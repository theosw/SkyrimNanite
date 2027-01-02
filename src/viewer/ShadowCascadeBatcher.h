#pragma once

// SkyrimNanite Stage 3a-A: GPU-driven active-grid static shadow cascade batcher (D3D11 / SM5.0).
//
// Packs every uploaded static shadow caster into unified structured buffers once (UploadScene). Per cascade
// (RenderCascade) the GPU frustum-culls all instances against the cascade's world-space clip planes, appends
// 64-triangle chunk records into three compact buckets and draws each bucket with ONE DrawInstancedIndirect:
//
//   bucket 0  opaque, back-face culled     PS = nullptr        D3D11_CULL_BACK
//   bucket 1  opaque, double-sided          PS = nullptr        D3D11_CULL_NONE   (only if the scene has any)
//   bucket 2  alpha-tested                  PSShadowAlphaTest   D3D11_CULL_NONE   (only if the scene has any)
//
// So a whole cascade costs at most 3 draw calls regardless of instance count. The pass binds the cascade's
// kSHADOWMAPS DSV, viewport and a MANDATORY scissor rect (ScissorEnable is forced on in the cloned rasterizer
// state), so nothing bleeds into neighbouring atlas quadrants. It does NOT save/restore the caller's pipeline state;
// the SKSE hook wraps it in its own state guard. Shader SRVs/UAVs and the DSV it bound are unbound on exit.

#include "core/ShadowBatchFormat.h"
#include "core/SnanFormat.h"

#include <DirectXMath.h>
#include <d3d11.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace snan::viewer
{
    struct PreparedDagScene;
    struct PreparedDagSceneDeleter { void operator()(PreparedDagScene* p) const noexcept; };
    using PreparedDagScenePtr = std::unique_ptr<PreparedDagScene, PreparedDagSceneDeleter>;

    struct PreparedShadowShaders;
    struct PreparedShadowShadersDeleter { void operator()(PreparedShadowShaders* p) const noexcept; };
    using PreparedShadowShadersPtr = std::unique_ptr<PreparedShadowShaders, PreparedShadowShadersDeleter>;
    struct ShadowCascadeDesc
    {
        std::uint32_t cascadeIndex = 0;              // 0..kMaxShadowCascades-1 (timing ring / stats slot)
        // Row-major camera-relative view-projection: clip = mul(float4(worldPos - posAdjust, 1), viewProjRel).
        DirectX::XMFLOAT4X4 viewProjRel{};
        DirectX::XMFLOAT3 posAdjust{};
        // World-space frustum planes: a sphere is inside a plane when dot(plane.xyz, center) + plane.w >= -radius.
        // NOTE: for clamped (pancake) cascades the caller must NOT pass a near plane that would reject casters
        // behind the shadow near plane; replace it with (0,0,0,1) or set hasClipPlanes = false.
        DirectX::XMFLOAT4 clipPlanes[6]{};
        bool hasClipPlanes = true;
        D3D11_VIEWPORT viewport{};                   // atlas quadrant viewport
        D3D11_RECT scissorRect{};                    // atlas quadrant scissor; empty -> derived from the viewport
        ID3D11DepthStencilView* shadowDSV = nullptr; // kSHADOWMAPS DSV (required)
        ID3D11RasterizerState* liveCascadeRS = nullptr;   // optional: bias / depth clip / winding are cloned from it
        ID3D11DepthStencilState* liveCascadeDSS = nullptr; // optional: default is LESS_EQUAL depth test + write
        UINT stencilRef = 0;                         // stencil reference used with liveCascadeDSS
        bool clampedPancake = true;                  // kShadowMapClamped: clip.z = max(clip.z, 0) in the VS
        bool isParabolic = false;                    // kShadowMapPb: dual-paraboloid omni/hemisphere point light
        DirectX::XMFLOAT2 parabolaParam{ 0.0f, 1.0f }; // x = 1 / radius, y = +1 (front) or -1 (back)
        // Optional exact subset of instance indices suppressed by this cascade (1:1 with Skyrim's own culling).
        // Empty -> cull all uploaded instances against clipPlanes.
        std::span<const std::uint32_t> activeInstanceIndices{};
        // Local lights can reuse a query ring multiple times within a frame.
        std::uint64_t sourceFrame = 0;
        std::uint64_t sourcePass = 0;
        // Track A M1 (Cluster-DAG shadow LOD cut, only used when the scene was uploaded via UploadDagScene /
        // UploadSceneWithDag): geometric error target in shadow-map texels (clamped to [0.25, 8.0]).
        float errorTexels = 1.0f;
        bool enableConeCull = true;
        // Track A M2 (strictly opt-in, default-OFF): SW micro-tri compute shadow depth rasterization (<= 1024 px) &
        // VSM-Lite dirty-page static shadow page cache (64x64 pages <= 1024 px, 128x128 pages up to 2048 px).
        bool enableSwRaster = false;
        float swMaxClusterExtentPx = 12.0f;
        bool enableVsmPageCache = false;
        // Track 2 M0 (strictly opt-in, default-OFF; replay/test opt-in when sync shadow shader compile is enabled):
        // UE 5.8 WPO Disable Distance for swaying tree casters (kShadowFlagTreeSway). Trees at XY distance >=
        // treeSwayDisableDistance from wpoCameraPos are 100% static and dirty 0 VSM-Lite pages even while wind blows.
        DirectX::XMFLOAT4 treeWind{ 0.0f, 0.0f, 0.0f, 0.0f }; // xy = wind dir, z = amplitude (0 = off), w = time
        DirectX::XMFLOAT3 wpoCameraPos{ 0.0f, 0.0f, 0.0f };
        bool hasWpoCameraPos = false;
        float treeSwayDisableDistance = 0.0f;
    };

    struct ShadowCascadeStats
    {
        std::uint64_t sourceFrame = 0;
        std::uint64_t sourcePass = 0;
        std::uint32_t activeCount = 0; // explicit subset submitted with these GPU counters, zero for full-scene culling
        std::uint32_t totalInstances = 0;
        std::uint32_t visibleOpaqueInstances = 0;
        std::uint32_t visibleDoubleSidedInstances = 0;
        std::uint32_t visibleAlphaTestInstances = 0;
        std::uint32_t opaqueChunks = 0;       // Legacy: 64-tri chunks. DAG mode: surviving opaque clusters.
        std::uint32_t doubleSidedChunks = 0;  // Legacy: 64-tri chunks. DAG mode: surviving double-sided clusters.
        std::uint32_t alphaTestChunks = 0;    // Legacy: 64-tri chunks. DAG mode: surviving alpha-tested clusters.
        std::uint32_t opaqueTris = 0;         // DAG mode: exact emitted triangles in bucket 0.
        std::uint32_t doubleSidedTris = 0;    // DAG mode: exact emitted triangles in bucket 1.
        std::uint32_t alphaTestTris = 0;      // DAG mode: exact emitted triangles in bucket 2.
        std::uint32_t swChunks = 0;           // M2 SW shadow raster: surviving opaque clusters rasterized in compute.
        std::uint32_t swTris = 0;             // M2 SW shadow raster: exact triangles rasterized in compute.
        std::uint32_t vsmDirtyPages = 0;      // M2 VSM-Lite: number of dirty pages rasterized this cascade (0..256; 64x64 <= 1024, 128x128 <= 2048).
        std::uint32_t vsmCachedPages = 0;     // M2 VSM-Lite: number of cached pages reused this cascade (0..256).
        std::uint32_t indirectDraws = 0;
        std::uint32_t overflowFlags = 0;   // Legacy: bit b bucket overflow. DAG: bit0 chunks, bit1 survivors, bit2 indices, bit3 fallback, bit4 sw.
        double cullMs = 0.0;
        double drawMs = 0.0;
        double gpuMs = 0.0;
        bool dagMode = false;
        bool vsmCacheHit = false;             // M2 VSM-Lite: true when 0 dirty pages and full cull/raster was skipped.
        bool valid = false;                // GPU counters / timings resolved for this record
    };

    class ShadowCascadeBatcher
    {
    public:
        ShadowCascadeBatcher() = default;
        ~ShadowCascadeBatcher();
        ShadowCascadeBatcher(const ShadowCascadeBatcher&) = delete;
        ShadowCascadeBatcher& operator=(const ShadowCascadeBatcher&) = delete;

        // Compiles NaniteShadowCS.hlsl / NaniteShadowDraw.hlsl from shaderDir and creates all scene-independent
        // resources. The context must be the immediate context RenderCascade is called on.
        bool Initialize(ID3D11Device* device, ID3D11DeviceContext* context, const std::filesystem::path& shaderDir,
            std::string* outError = nullptr);
        void Shutdown();

        // Texture2DArray SRV of the diffuse atlas used by alpha-tested casters (slice 0 = untextured).
        // nullptr -> internal 1x1 opaque white Texture2DArray.
        void SetDiffuseAtlas(ID3D11ShaderResourceView* atlasSrv, ID3D11ShaderResourceView* overflowSrv = nullptr);

        // Uploads all meshes / instances into unified GPU buffers (replaces any previous scene).
        // An empty instance list clears the scene and succeeds.
        bool UploadScene(std::span<const ShadowMeshData> meshes, std::span<const ShadowInstanceData> instances,
            std::string* outError = nullptr);
        // Track A M1 (opt-in NaniteShadowLod=true): precompile DAG HLSL blobs into the process-local DXBC cache
        // (pure CPU, thread-safe, zero D3D device calls) or prewarm D3D shader objects on the device.
        static bool PrecompileDagShaderBlobs(const std::filesystem::path& shaderDir, std::string* outError = nullptr,
            bool includeM2 = false);
        // Thread-safe off-thread shader compilation + D3D11 shader object creation (eliminates render-thread
        // compile & disk-scan hitches on live F8 / Shift+Home toggles).
        static PreparedShadowShadersPtr PrepareShadowShadersOffThread(ID3D11Device* device,
            const std::filesystem::path& shaderDir, bool wantDag, bool wantSw, bool wantVsm, bool wantMv,
            std::string* outError = nullptr);
        bool InstallPreparedShadowShaders(PreparedShadowShaders& prepared, std::string* outError = nullptr);
        void SetAllowSyncM2M3Compile(bool allow) noexcept { m_allowSyncM2M3Compile = allow; }
        bool HasDagShaders() const noexcept { return m_dagShadersCompiled; }
        bool HasSwShaders() const noexcept { return m_swShadersCompiled; }
        bool HasVsmShaders() const noexcept { return m_vsmShadersCompiled; }
        bool HasMultiViewShaders() const noexcept { return m_mvShadersCompiled; }
        bool PrewarmDagShaders(std::string* outError = nullptr) { return EnsureDagShaders(outError); }
        bool PrewarmM2Shaders(bool swRaster, bool vsmCache, std::string* outError = nullptr);
        bool PrewarmMultiViewShaders(std::string* outError = nullptr) { return EnsureMultiViewResources(0u, outError); }
        // Thread-safe O(N) CPU-side packing of Cluster-DAG GPU buffers (callable on a background worker so the
        // render thread only runs D3D buffer creation in UploadPreparedDagScene).
        static PreparedDagScenePtr PrepareDagSceneCpu(std::span<const std::shared_ptr<const SnanAsset>> assets,
            std::span<const std::vector<std::uint32_t>> assetDiffuseSlices,
            std::span<const ShadowDagInstanceData> instances, std::string* outError = nullptr,
            const std::atomic<std::uint64_t>* cancelGen = nullptr, std::uint64_t expectedGen = 0);
        static PreparedDagScenePtr PrepareDagSceneCpu(std::span<const SnanAsset> assets,
            std::span<const std::vector<std::uint32_t>> assetDiffuseSlices,
            std::span<const ShadowDagInstanceData> instances, std::string* outError = nullptr);
        bool UploadPreparedDagScene(const PreparedDagScene& prepared, std::string* outError = nullptr);
        // Track A M1 (opt-in NaniteShadowLod=true): uploads pre-built SnanAsset cluster DAGs directly.
        bool UploadDagScene(std::span<const SnanAsset> assets,
            std::span<const std::vector<std::uint32_t>> assetDiffuseSlices,
            std::span<const ShadowDagInstanceData> instances, std::string* outError = nullptr);
        // Track A M1 convenience overload: builds Cluster-DAGs from raw ShadowMeshData meshes (meshes with > 128
        // triangles or > 64 vertices use BuildSnanAsset with a per-mesh flat root-cluster fallback; smaller meshes
        // pack directly into a 1-cluster DAG) and uploads them.
        bool UploadSceneWithDag(std::span<const ShadowMeshData> meshes, std::span<const ShadowInstanceData> instances,
            std::string* outError = nullptr);
        // Thread-safe CPU-only conversion from one ShadowMeshData to a shadow Cluster-DAG SnanAsset (used by
        // UploadSceneWithDag and NaniteRuntimeBackend's background shadow DAG worker).
        static bool BuildShadowDagFromMesh(const ShadowMeshData& src, SnanAsset& outAsset, std::string* outError = nullptr);
        // Test-only override to shrink GPU scratch capacities so overflow zeroing can be verified deterministically.
        void SetDagCapacityOverrideForTests(std::uint32_t maxGroupChunks, std::uint32_t maxSurvivors,
            std::uint32_t maxIndexTris) noexcept
        {
            m_dagTestGroupChunkCap = maxGroupChunks;
            m_dagTestSurvivorCap = maxSurvivors;
            m_dagTestIndexTriCap = maxIndexTris;
        }
        void ClearScene();
        void InvalidateVsmCache() noexcept;
        // Test-only hook to simulate VSM scratch texture allocation failure during pan shifts.
        void SetForceVsmScratchFailureForTests(bool force) noexcept { m_forceVsmScratchFailure = force; }

        bool IsDagMode() const noexcept { return m_dagMode; }
        bool RanSwRasterLastFrame() const noexcept { return m_ranSwThisFrame; }
        bool RanVsmPageCacheLastFrame() const noexcept { return m_ranVsmThisFrame; }
        bool RanMultiViewLastFrame() const noexcept { return m_ranMvThisFrame; }
        std::uint64_t LastActivityFrame() const noexcept { return m_activityFrame; }
        bool HasActivityFrame() const noexcept { return m_hasActivityFrame; }
        // True when at least one cascade executed on currentFrame or the immediately preceding frame
        // (tolerating shadow-before-main or shadow-after-main order while clearing stale flags when idle).
        bool ActivityIsFresh(std::uint64_t currentFrame) const noexcept
        {
            if (!m_hasActivityFrame) {
                return false;
            }
            return currentFrame == 0u || (currentFrame >= m_activityFrame && (currentFrame - m_activityFrame) <= 1u);
        }

        // O(1) CPU update; the 1-bit-per-instance hidden mask is re-uploaded lazily (a few bytes) on the next
        // RenderCascade. Returns false for an out-of-range index or without a scene.
        bool SetInstanceHidden(std::uint32_t instanceIndex, bool hidden);
        bool IsInstanceHidden(std::uint32_t instanceIndex) const noexcept;

        // Culls + draws the static casters into one cascade quadrant. Never blocks unless outStats is non-null,
        // in which case the GPU counters/timestamps of THIS cascade are read back synchronously (tests / debug).
        bool RenderCascade(const ShadowCascadeDesc& cascade, ShadowCascadeStats* outStats = nullptr);

        // Track A M3 (opt-in MultiViewCull=true): collapses 1..4 directional cascades or generic ortho/perspective
        // views (including VR stereo left/right eyes) into ONE single-pass GPU multi-view cull + index emission
        // followed by back-to-back per-view draws. Falls back cleanly to sequential RenderCascade when not in DAG
        // mode, when SW raster is requested on any view, when > 4 views are supplied, or while async M3 shaders
        // are still compiling off-thread.
        bool RenderCascadesMultiView(std::span<const ShadowCascadeDesc> views,
            std::span<ShadowCascadeStats> outStats = {});

        // Non-blocking: newest resolved stats of a cascade (valid == false until one resolves).
        ShadowCascadeStats ReadbackLatestStats(std::uint32_t cascadeIndex);

        bool IsInitialized() const noexcept { return m_initialized; }
        bool HasScene() const noexcept { return m_instanceCount > 0; }
        std::uint32_t MeshCount() const noexcept { return m_meshCount; }
        std::uint32_t InstanceCount() const noexcept { return m_instanceCount; }
        std::uint64_t GpuBytes() const noexcept { return m_gpuBytes; }
        double LatestCascadeGpuMs(std::uint32_t cascadeIndex) const noexcept;

        // Scene composition (instances per bucket after mesh/instance flag merge, before culling).
        std::uint32_t BucketInstanceCount(std::uint32_t bucket) const noexcept;
        std::uint32_t BucketChunkCapacity(std::uint32_t bucket) const noexcept;

        static constexpr std::uint32_t kBucketCount = 3u;
        static constexpr std::uint32_t kQueryRingSize = 4u;
        static constexpr std::uint32_t kMaxMultiViews = 4u;

    private:
        template <class T>
        using ComPtr = Microsoft::WRL::ComPtr<T>;

        struct QuerySlot
        {
            ComPtr<ID3D11Query> disjoint;
            ComPtr<ID3D11Query> begin;
            ComPtr<ID3D11Query> afterCull;
            ComPtr<ID3D11Query> end;
            ComPtr<ID3D11Buffer> counters;   // staging copy of the bucket counters
            ShadowCascadeStats partial{};    // CPU-known fields (total instances, draws)
            std::uint64_t sequence = 0;      // submission order: only a newer slot may replace `latest`
            std::uint64_t sceneGeneration = 0;
            bool dagMode = false;
            bool vsmSkipReadback = false;    // stationary VSM hit: no CS counter copy needed
            bool pending = false;
        };

        struct VsmCascadeState
        {
            bool valid = false;
            bool hasPrevLinear = false;
            double prevInvLin[9]{};
            // Immutable anchor from the last full redraw (never rebased on reuse/pan -> zero drift).
            double anchorInvLin[9]{};
            double anchorTrans[3]{};
            double anchorPosAdjust[3]{};
            std::int64_t accumShiftX = 0;
            std::int64_t accumShiftY = 0;
            // Current frame projection (used only by SetInstanceHidden to project evicted spheres into current pixels).
            DirectX::XMFLOAT4X4 viewProjRel{};
            DirectX::XMFLOAT3 posAdjust{};
            std::uint32_t quadOriginX = 0;
            std::uint32_t quadOriginY = 0;
            std::uint32_t quadW = 0;
            std::uint32_t quadH = 0;
            bool reverseDepth = false;
            bool clampedPancake = true;
            bool enableConeCull = true;
            bool frontCCW = false;
            float errorTexels = 1.0f;
            INT depthBias = 0;
            float depthBiasClamp = 0.0f;
            float slopeScaledDepthBias = 0.0f;
            std::uint32_t activeListCount = 0;
            std::uint64_t activeListHash = 0;
            std::array<std::uint32_t, 8> pendingDirtyMask{};
            // Track 2 M0: per-sway-instance previous-frame active sway state (enables one-shot
            // invalidation on swaying->static transitions so cached pages never freeze a deflected pose).
            std::vector<std::uint8_t> prevSwaying;
            float prevSwayAmp = 0.0f;
        };

        struct CascadeRing
        {
            std::array<QuerySlot, kQueryRingSize> slots{};
            std::uint32_t next = 0;
            std::uint64_t submitted = 0;
            std::uint64_t latestSequence = 0;
            ShadowCascadeStats latest{};
        };

        struct MvQuerySlot
        {
            ComPtr<ID3D11Query> disjoint;
            ComPtr<ID3D11Query> begin;
            ComPtr<ID3D11Query> afterCull;
            std::array<ComPtr<ID3D11Query>, kMaxMultiViews> afterView{};
            ComPtr<ID3D11Buffer> counters;
            std::array<ShadowCascadeStats, kMaxMultiViews> partials{};
            std::array<std::uint32_t, kMaxMultiViews> cascadeIndices{};
            std::array<std::uint64_t, kMaxMultiViews> sequences{};
            std::uint64_t sceneGeneration = 0;
            std::uint32_t viewCount = 0;
            std::uint32_t activeViewsMask = 0;
            bool skipReadback = false;
            bool pending = false;
        };

        bool CompileShaders(const std::filesystem::path& shaderDir, std::string* outError);
        bool EnsureDagShaders(std::string* outError);
        bool EnsureDagWpoShaders(std::string* outError = nullptr);
        bool EnsureDagStaticBuffers(std::string* outError);
        bool EnsureSwRasterResources(std::uint32_t quadW, std::uint32_t quadH, std::string* outError);
        struct VsmQuadTarget;
        bool EnsureVsmResources(std::uint32_t cascadeIndex, std::uint32_t quadW, std::uint32_t quadH,
            std::string* outError);
        VsmQuadTarget* EnsureVsmScratch(std::uint32_t quadW, std::uint32_t quadH);
        bool EnsureMultiViewResources(std::uint32_t viewCount, std::string* outError);
        bool EnsureMultiViewWpoShaders(std::string* outError = nullptr);
        bool EnsureMultiViewStaticBuffers(std::string* outError);
        bool EnsureMultiViewScratchCapacity(std::uint32_t viewCount);
        bool EnsureM2CommonStates();
        void RecomputeAuxBytes() noexcept;
        bool CreateStaticResources(std::string* outError);
        bool RenderCascadeDag(const ShadowCascadeDesc& cascade, ShadowCascadeStats* outStats);
        bool ResolveSlot(std::uint32_t cascadeIndex, QuerySlot& slot, bool blocking);
        bool ResolveMvSlot(MvQuerySlot& slot, bool blocking, std::span<ShadowCascadeStats> outStats = {});
        ID3D11RasterizerState* GetRasterizerState(const D3D11_RASTERIZER_DESC& desc);
        void UploadHiddenMaskIfDirty();
        bool EnsureActiveIndicesCapacity(std::uint32_t count);

        ComPtr<ID3D11Device> m_device;
        ComPtr<ID3D11DeviceContext> m_context;
        std::filesystem::path m_shaderDir;

        ComPtr<ID3D11ComputeShader> m_csCull;
        ComPtr<ID3D11ComputeShader> m_csArgs;
        ComPtr<ID3D11VertexShader> m_vsDepth;
        ComPtr<ID3D11VertexShader> m_vsAlpha;
        ComPtr<ID3D11VertexShader> m_vsParabolicDepth;
        ComPtr<ID3D11VertexShader> m_vsParabolicAlpha;
        ComPtr<ID3D11PixelShader> m_psAlpha;

        // Track A M1: lazily compiled Cluster-DAG shadow shaders & static buffers (untouched when default-OFF).
        bool m_dagShadersCompiled = false;
        bool m_dagMode = false;
        ComPtr<ID3D11ComputeShader> m_csDagInstCull;
        ComPtr<ID3D11ComputeShader> m_csDagBuildGroupArgs;
        ComPtr<ID3D11ComputeShader> m_csDagGroupClusterCull;
        ComPtr<ID3D11ComputeShader> m_csDagPrefixArgs;
        ComPtr<ID3D11ComputeShader> m_csDagCoarseFallback;
        ComPtr<ID3D11ComputeShader> m_csDagFinalizeRetry;
        ComPtr<ID3D11ComputeShader> m_csDagEmitIndices;
        ComPtr<ID3D11VertexShader> m_vsDagDepth;
        ComPtr<ID3D11VertexShader> m_vsDagAlpha;
        ComPtr<ID3D11VertexShader> m_vsDagParabolicDepth;
        ComPtr<ID3D11VertexShader> m_vsDagParabolicAlpha;
        ComPtr<ID3D11PixelShader> m_psDagAlpha;
        ComPtr<ID3D11Buffer> m_dagCascadeCB;
        // Track 2 M0: lazily compiled NANITE_SHADOW_WPO=1 variants (0 VRAM/compile cost when no swaying casters; replay/test opt-in).
        bool m_dagWpoShadersCompiled = false;
        bool m_dagWpoShadersFailed = false;
        ComPtr<ID3D11ComputeShader> m_csDagInstCullWpo;
        ComPtr<ID3D11ComputeShader> m_csDagGroupClusterCullWpo;
        ComPtr<ID3D11ComputeShader> m_csDagCoarseFallbackWpo;
        ComPtr<ID3D11VertexShader> m_vsDagDepthWpo;
        ComPtr<ID3D11VertexShader> m_vsDagAlphaWpo;
        ComPtr<ID3D11VertexShader> m_vsDagParabolicDepthWpo;
        ComPtr<ID3D11VertexShader> m_vsDagParabolicAlphaWpo;
        ComPtr<ID3D11Buffer> m_dagWpoCascadeCB;
        ComPtr<ID3D11Buffer> m_dagCounters;
        ComPtr<ID3D11ShaderResourceView> m_dagCountersSrv;
        ComPtr<ID3D11UnorderedAccessView> m_dagCountersUav;
        ComPtr<ID3D11Buffer> m_dagArgs;
        ComPtr<ID3D11UnorderedAccessView> m_dagArgsUav;

        // Track A M1: DAG scene buffers (only allocated by UploadDagScene / UploadSceneWithDag).
        ComPtr<ID3D11Buffer> m_dagSceneCB;
        ComPtr<ID3D11Buffer> m_dagAssets;
        ComPtr<ID3D11ShaderResourceView> m_dagAssetsSrv;
        ComPtr<ID3D11Buffer> m_dagLevels;
        ComPtr<ID3D11ShaderResourceView> m_dagLevelsSrv;
        ComPtr<ID3D11Buffer> m_dagSortedGroups;
        ComPtr<ID3D11ShaderResourceView> m_dagSortedGroupsSrv;
        ComPtr<ID3D11Buffer> m_dagGroups;
        ComPtr<ID3D11ShaderResourceView> m_dagGroupsSrv;
        ComPtr<ID3D11Buffer> m_dagClusters;
        ComPtr<ID3D11ShaderResourceView> m_dagClustersSrv;
        ComPtr<ID3D11Buffer> m_dagMaterials;
        ComPtr<ID3D11ShaderResourceView> m_dagMaterialsSrv;
        ComPtr<ID3D11Buffer> m_dagVertices;
        ComPtr<ID3D11ShaderResourceView> m_dagVerticesSrv;
        ComPtr<ID3D11Buffer> m_dagPackedTris;
        ComPtr<ID3D11ShaderResourceView> m_dagPackedTrisSrv;
        ComPtr<ID3D11Buffer> m_dagInstances;
        ComPtr<ID3D11ShaderResourceView> m_dagInstancesSrv;
        ComPtr<ID3D11Buffer> m_dagGroupChunks;
        ComPtr<ID3D11ShaderResourceView> m_dagGroupChunksSrv;
        ComPtr<ID3D11UnorderedAccessView> m_dagGroupChunksUav;
        ComPtr<ID3D11Buffer> m_dagSurvivors;
        ComPtr<ID3D11ShaderResourceView> m_dagSurvivorsSrv;
        ComPtr<ID3D11UnorderedAccessView> m_dagSurvivorsUav;
        ComPtr<ID3D11Buffer> m_dagVisibleIndices;
        ComPtr<ID3D11UnorderedAccessView> m_dagVisibleIndicesUav;
        std::uint32_t m_dagGroupChunkCapacity = 0;
        std::uint32_t m_dagSurvivorCapacity = 0;
        std::uint32_t m_dagIndexTriCapacity = 0;
        std::uint32_t m_dagTestGroupChunkCap = 0;
        std::uint32_t m_dagTestSurvivorCap = 0;
        std::uint32_t m_dagTestIndexTriCap = 0;
        std::uint64_t m_dagSumLevelChunks = 0;
        std::uint64_t m_dagSumLeafClusters = 0;
        std::uint64_t m_dagSumLeafTris = 0;
        std::array<bool, kBucketCount> m_dagBucketUsed{};
        std::vector<std::array<float, 4>> m_dagWorldSpheres;
        struct DagSwayInstance
        {
            std::uint32_t instanceIndex = 0;
            float originX = 0.0f;
            float originY = 0.0f;
            std::array<float, 4> worldSphere{};
        };
        std::vector<DagSwayInstance> m_dagSwayInstances;
        std::vector<std::uint8_t> m_dagIsSwayInstance;

        // Track A M2: lazily allocated SW micro-tri shadow depth rasterizer (0 VRAM when default-OFF).
        bool m_allowSyncM2M3Compile = true;
        bool m_swShadersCompiled = false;
        ComPtr<ID3D11ComputeShader> m_csSwRaster;
        ComPtr<ID3D11VertexShader> m_vsSwCopyTiles;
        ComPtr<ID3D11PixelShader> m_psSwDepthCopy;
        ComPtr<ID3D11Texture2D> m_swDepthTex;
        ComPtr<ID3D11UnorderedAccessView> m_swDepthUav;
        std::uint32_t m_swDepthW = 0;
        std::uint32_t m_swDepthH = 0;
        bool m_swDepthClean = false;
        UINT m_swDepthClearBits = 0x3F800000u;
        ComPtr<ID3D11Buffer> m_dagSwSurvivors;
        ComPtr<ID3D11ShaderResourceView> m_dagSwSurvivorsSrv;
        ComPtr<ID3D11UnorderedAccessView> m_dagSwSurvivorsUav;
        std::uint32_t m_dagSwSurvivorCapacity = 0;
        ComPtr<ID3D11DepthStencilState> m_dssLess;
        ComPtr<ID3D11DepthStencilState> m_dssGreater;
        ComPtr<ID3D11DepthStencilState> m_dssAlways;
        ComPtr<ID3D11RasterizerState> m_rsFullscreenScissor;

        // Track A M2: lazily allocated VSM-Lite dirty-page static shadow cache (0 VRAM when default-OFF).
        struct VsmQuadTarget
        {
            ComPtr<ID3D11Texture2D> tex;
            ComPtr<ID3D11DepthStencilView> dsv;
            ComPtr<ID3D11ShaderResourceView> srv;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
        };
        bool m_vsmShadersCompiled = false;
        ComPtr<ID3D11VertexShader> m_vsVsmFullscreen;
        ComPtr<ID3D11VertexShader> m_vsVsmClearPages;
        ComPtr<ID3D11PixelShader> m_psVsmShift;
        ComPtr<ID3D11PixelShader> m_psVsmComposite;
        ComPtr<ID3D11Buffer> m_vsmCB;
        std::array<VsmQuadTarget, kMaxShadowCascades> m_vsmQuads{};
        std::array<VsmQuadTarget, 2> m_vsmScratches{};
        std::uint32_t m_vsmScratchEvict = 0;
        bool m_forceVsmScratchFailure = false;
        std::array<VsmCascadeState, kMaxShadowCascades> m_vsmStates{};

        // Track A M3: lazily allocated Multi-View Single-Pass Culling (0 VRAM when default-OFF).
        bool m_mvShadersCompiled = false;
        bool m_mvOverflowFallback = false;
        ComPtr<ID3D11ComputeShader> m_csMvInstCull;
        ComPtr<ID3D11ComputeShader> m_csMvBuildGroupArgs;
        ComPtr<ID3D11ComputeShader> m_csMvGroupClusterCull;
        ComPtr<ID3D11ComputeShader> m_csMvPrefixArgs;
        ComPtr<ID3D11ComputeShader> m_csMvCoarseFallback;
        ComPtr<ID3D11ComputeShader> m_csMvFinalizeRetry;
        ComPtr<ID3D11ComputeShader> m_csMvEmitIndices;
        bool m_mvWpoShadersCompiled = false;
        bool m_mvWpoShadersFailed = false;
        ComPtr<ID3D11ComputeShader> m_csMvInstCullWpo;
        ComPtr<ID3D11ComputeShader> m_csMvGroupClusterCullWpo;
        ComPtr<ID3D11ComputeShader> m_csMvCoarseFallbackWpo;
        ComPtr<ID3D11Buffer> m_mvCB;
        ComPtr<ID3D11Buffer> m_mvWpoCB;
        ComPtr<ID3D11Buffer> m_mvCounters;
        ComPtr<ID3D11UnorderedAccessView> m_mvCountersUav;
        ComPtr<ID3D11Buffer> m_mvArgs;
        ComPtr<ID3D11UnorderedAccessView> m_mvArgsUav;
        std::array<MvQuerySlot, kQueryRingSize> m_mvSlots{};
        std::uint32_t m_mvSlotNext = 0;
        std::vector<std::uint32_t> m_mvPackedActiveScratch;
        std::vector<std::uint8_t> m_mvInstMaskScratch;

        ComPtr<ID3D11Buffer> m_cascadeCB;
        ComPtr<ID3D11Buffer> m_counters;
        ComPtr<ID3D11UnorderedAccessView> m_countersUav;
        ComPtr<ID3D11Buffer> m_args;
        ComPtr<ID3D11UnorderedAccessView> m_argsUav;
        ComPtr<ID3D11SamplerState> m_sampler;
        ComPtr<ID3D11DepthStencilState> m_defaultDss;
        ComPtr<ID3D11Texture2D> m_whiteAtlas;
        ComPtr<ID3D11ShaderResourceView> m_whiteAtlasSrv;
        ComPtr<ID3D11ShaderResourceView> m_atlasSrv, m_overflowAtlasSrv;
        ComPtr<ID3D11Buffer> m_activeIndices;
        ComPtr<ID3D11ShaderResourceView> m_activeIndicesSrv;
        std::uint32_t m_activeIndicesCapacity = 0;

        // Scene
        ComPtr<ID3D11Buffer> m_sceneCB;
        std::array<ComPtr<ID3D11Buffer>, kBucketCount> m_drawCB{};
        ComPtr<ID3D11Buffer> m_vertices;
        ComPtr<ID3D11ShaderResourceView> m_verticesSrv;
        ComPtr<ID3D11Buffer> m_indices;
        ComPtr<ID3D11ShaderResourceView> m_indicesSrv;
        ComPtr<ID3D11Buffer> m_meshes;
        ComPtr<ID3D11ShaderResourceView> m_meshesSrv;
        ComPtr<ID3D11Buffer> m_instances;
        ComPtr<ID3D11ShaderResourceView> m_instancesSrv;
        ComPtr<ID3D11Buffer> m_hiddenMask;
        ComPtr<ID3D11ShaderResourceView> m_hiddenMaskSrv;
        ComPtr<ID3D11Buffer> m_visible;
        ComPtr<ID3D11ShaderResourceView> m_visibleSrv;
        ComPtr<ID3D11UnorderedAccessView> m_visibleUav;

        std::vector<std::uint32_t> m_hiddenBits;
        bool m_hiddenDirty = false;
        std::array<std::uint32_t, kBucketCount> m_bucketInstances{};
        std::array<std::uint32_t, kBucketCount> m_bucketCapacity{};
        std::array<std::uint32_t, kBucketCount> m_bucketBase{};
        std::uint32_t m_meshCount = 0;
        std::uint32_t m_instanceCount = 0;
        std::uint32_t m_dispatchRowGroups = 1;
        std::uint32_t m_dispatchX = 0;
        std::uint32_t m_dispatchY = 0;
        std::uint64_t m_sceneBytes = 0;
        std::uint64_t m_sceneGeneration = 0;
        std::uint64_t m_staticBytes = 0;
        std::uint64_t m_m2Bytes = 0;
        std::uint64_t m_m3Bytes = 0;
        std::uint64_t m_gpuBytes = 0;

        std::vector<std::pair<D3D11_RASTERIZER_DESC, ComPtr<ID3D11RasterizerState>>> m_rsCache;
        std::array<CascadeRing, kMaxShadowCascades> m_rings{};
        void RecordFrameActivity(std::uint64_t sourceFrame, bool sw, bool vsm, bool mv) noexcept
        {
            if (sourceFrame != 0u) {
                if (!m_hasActivityFrame || sourceFrame != m_activityFrame) {
                    m_ranSwThisFrame = false;
                    m_ranVsmThisFrame = false;
                    m_ranMvThisFrame = false;
                    m_activityFrame = sourceFrame;
                    m_hasActivityFrame = true;
                }
                m_ranSwThisFrame = m_ranSwThisFrame || sw;
                m_ranVsmThisFrame = m_ranVsmThisFrame || vsm;
                m_ranMvThisFrame = m_ranMvThisFrame || mv;
            } else {
                m_hasActivityFrame = false;
                m_activityFrame = 0u;
                m_ranSwThisFrame = sw;
                m_ranVsmThisFrame = vsm;
                m_ranMvThisFrame = mv;
            }
        }
        bool m_hasActivityFrame = false;
        std::uint64_t m_activityFrame = 0u;
        bool m_ranSwThisFrame = false;
        bool m_ranVsmThisFrame = false;
        bool m_ranMvThisFrame = false;
        bool m_initialized = false;
    };
}
