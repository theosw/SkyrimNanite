#include "viewer/ShadowCascadeBatcher.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "core/DagBuilder.h"

#include <DirectXPackedVector.h>
#include <d3dcompiler.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace snan::viewer
{
    namespace
    {
        // GPU mirrors of the HLSL structs (NaniteShadowCS.hlsl / NaniteShadowDraw.hlsl).
        struct ShadowInstanceGpu
        {
            float worldRow0[4];
            float worldRow1[4];
            float worldRow2[4];
            float worldSphere[4];
            std::uint32_t meshIndex;
            std::uint32_t flags;
            std::uint32_t chunkCount;
            std::uint32_t pad;
        };
        static_assert(sizeof(ShadowInstanceGpu) == 80);

        struct ShadowMeshGpu
        {
            std::uint32_t vertexOffset;
            std::uint32_t indexOffset;
            std::uint32_t triangleCount;
            std::uint32_t chunkCount;
            std::uint32_t diffuseSlice;
            float alphaThreshold;
            std::uint32_t flags;
            std::uint32_t pad;
        };
        static_assert(sizeof(ShadowMeshGpu) == 32);

        struct ShadowSceneCB
        {
            std::uint32_t instanceCount;
            std::uint32_t dispatchRowGroups;
            std::uint32_t meshCount;
            std::uint32_t pad;
            std::uint32_t bucketBase[4];
            std::uint32_t bucketCapacity[4];
        };
        static_assert(sizeof(ShadowSceneCB) == 48);

        struct ShadowCascadeCB
        {
            DirectX::XMFLOAT4X4 viewProjRel;
            float posAdjust[3];
            std::uint32_t clampedPancake;
            DirectX::XMFLOAT4 clipPlanes[6];
            std::uint32_t hasClipPlanes;
            std::uint32_t activeIndexCount;
            std::uint32_t activeDispatchRowGroups;
            std::uint32_t isParabolic;
            float parabolaParam[4];
        };
        static_assert(sizeof(ShadowCascadeCB) == 208);

        struct ShadowDrawCB
        {
            std::uint32_t bucketBase;
            std::uint32_t bucketCapacity;
            std::uint32_t bucketIndex;
            std::uint32_t pad;
        };
        static_assert(sizeof(ShadowDrawCB) == 16);

        constexpr std::uint32_t kCounterBytes = 32u;           // chunks[3], overflow, visible[3], pad
        constexpr std::uint32_t kDagCounterBytes = 112u;       // NaniteShadowDagCS.hlsl DagWorkCounters (+ M2 SW counts + 256-bit tile mask)
        constexpr std::uint32_t kDagCounterReadbackBytes = 80u;// First 20 uints read back to CPU stats
        constexpr std::uint32_t kDagArgsBytes = 128u;          // 3x Draw (60B)+4B + Dispatch(12B)+4B + Retry(12B)+4B + SwDispatch(12B)+4B + SwCopyDraw(16B)
        constexpr std::uint32_t kArgsBytes = 16u * ShadowCascadeBatcher::kBucketCount;
        constexpr std::uint32_t kMaxDispatchGroups = 65535u;
        constexpr std::uint32_t kDagRowGroups = 32768u;
        constexpr std::uint64_t kMaxChunkRecords = 1ull << 26;   // 512 MB of uint2 records: hard sanity cap

        // Track A M1 GPU mirrors (NaniteShadowDagCS.hlsl / NaniteShadowDagDraw.hlsl).
        struct ShadowDagInstanceGpu
        {
            float worldRow0[4];
            float worldRow1[4];
            float worldRow2[4];
            float worldSphere[4];
            std::uint32_t assetIndex;
            std::uint32_t flags;
            float maxScale;
            std::uint32_t pad;
        };
        static_assert(sizeof(ShadowDagInstanceGpu) == 80);

        struct ShadowDagAssetGpu
        {
            std::uint32_t levelOffset;
            std::uint32_t levelCount;
            std::uint32_t groupOffset;
            std::uint32_t groupCount;
            std::uint32_t clusterOffset;
            std::uint32_t clusterCount;
            std::uint32_t materialBase;
            std::uint32_t materialCount;
            float localSphere[4];
            float lodSphere[4];
        };
        static_assert(sizeof(ShadowDagAssetGpu) == 64);

        struct ShadowDagLevelGpu
        {
            std::uint32_t groupListOffset;
            std::uint32_t groupCount;
            float maxGroupError;
            float minRefinedError;
        };
        static_assert(sizeof(ShadowDagLevelGpu) == 16);

        struct ShadowDagVertexGpu
        {
            float pos[3];
            std::uint32_t uvHalf;
        };
        static_assert(sizeof(ShadowDagVertexGpu) == 16);

        struct ShadowDagMaterialGpu
        {
            std::uint32_t flags;
            std::uint32_t diffuseSlice;
            float alphaThreshold;
            std::uint32_t pad;
        };
        static_assert(sizeof(ShadowDagMaterialGpu) == 16);

        struct ShadowDagSceneCB
        {
            std::uint32_t instanceCount;
            std::uint32_t dispatchRowGroups;
            std::uint32_t assetCount;
            std::uint32_t groupChunkCapacity;
            std::uint32_t survivorCapacity;
            std::uint32_t indexTriCapacity;
            std::uint32_t pad0;
            std::uint32_t pad1;
        };
        static_assert(sizeof(ShadowDagSceneCB) == 32);

        struct ShadowDagCascadeCB
        {
            DirectX::XMFLOAT4X4 viewProjRel;
            float posAdjust[3];
            std::uint32_t clampedPancake;
            DirectX::XMFLOAT4 clipPlanes[6];
            std::uint32_t hasClipPlanes;
            std::uint32_t activeIndexCount;
            std::uint32_t activeDispatchRowGroups;
            std::uint32_t isParabolic;
            float parabolaParam[4];
            float lightEyeWorld[3];
            float zNear;
            float orthoErrorWorld;
            float perspProjScale;
            float errorTexels;
            std::uint32_t enableConeCull;
            float lightRayDir[3];
            std::uint32_t cascadeFlags;
            // Track A M2: VSM-Lite dirty-page mask + SW micro-tri shadow raster settings (bytes 256..367)
            std::uint32_t pageDirtyMask[8];
            float quadWidth;
            float quadHeight;
            float swMaxClusterExtentPx;
            std::uint32_t swFlags;
            float depthBias;
            float depthBiasClamp;
            float slopeScaledDepthBias;
            std::uint32_t swSurvivorCapacity;
            std::uint32_t vsmExposeRect0[4];
            std::uint32_t vsmExposeRect1[4];
            std::int32_t swClipRect[4];
        };
        static_assert(sizeof(ShadowDagCascadeCB) == 368);

        struct ShadowDagCascadeWpoCB
        {
            ShadowDagCascadeCB base;
            // Track 2 M0: UE 5.8 WPO Disable Distance + Tree Wind (bytes 368..399)
            float treeWind[4];
            float wpoCameraAndCutoff[4];
        };
        static_assert(sizeof(ShadowDagCascadeWpoCB) == 400);

        struct ShadowVsmCB
        {
            std::uint32_t pageDirtyMask[8];
            std::int32_t shiftPxX;
            std::int32_t shiftPxY;
            float shiftZ;
            float clearDepth;
            std::uint32_t quadOriginX;
            std::uint32_t quadOriginY;
            std::uint32_t quadWidth;
            std::uint32_t quadHeight;
        };
        static_assert(sizeof(ShadowVsmCB) == 64);

        // Track A M3: Multi-View Single-Pass Culling GPU mirrors (NaniteShadowMultiViewCS.hlsl).
        struct ShadowViewParamsGpu
        {
            DirectX::XMFLOAT4X4 viewProjRel;
            float posAdjust[3];
            std::uint32_t clampedPancake;
            DirectX::XMFLOAT4 clipPlanes[6];
            std::uint32_t hasClipPlanes;
            std::uint32_t isParabolic;
            float parabolaParam[2];
            float lightEyeWorld[3];
            float zNear;
            float orthoErrorWorld;
            float perspProjScale;
            float errorTexels;
            std::uint32_t enableConeCull;
            float lightRayDir[3];
            std::uint32_t viewFlags;
            std::uint32_t pageDirtyMask[8];
            std::uint32_t vsmExposeRect0[4];
            std::uint32_t vsmExposeRect1[4];
            float quadWidth;
            float quadHeight;
            std::uint32_t viewPad0;
            std::uint32_t viewPad1;
        };
        static_assert(sizeof(ShadowViewParamsGpu) == 320);

        struct ShadowViewParamsWpoGpu
        {
            ShadowViewParamsGpu base;
            float treeWind[4];
            float wpoCameraAndCutoff[4];
        };
        static_assert(sizeof(ShadowViewParamsWpoGpu) == 352);

        struct ShadowMultiViewCB
        {
            std::uint32_t viewCount;
            std::uint32_t activeViewsMask;
            std::uint32_t sharedActiveCount;
            std::uint32_t sharedActiveRowGroups;
            std::uint32_t multiViewFlags;
            std::uint32_t pad0;
            std::uint32_t pad1;
            std::uint32_t pad2;
            ShadowViewParamsGpu views[ShadowCascadeBatcher::kMaxMultiViews];
        };
        static_assert(sizeof(ShadowMultiViewCB) == 1312);

        struct ShadowMultiViewWpoCB
        {
            std::uint32_t viewCount;
            std::uint32_t activeViewsMask;
            std::uint32_t sharedActiveCount;
            std::uint32_t sharedActiveRowGroups;
            std::uint32_t multiViewFlags;
            std::uint32_t pad0;
            std::uint32_t pad1;
            std::uint32_t pad2;
            ShadowViewParamsWpoGpu views[ShadowCascadeBatcher::kMaxMultiViews];
        };
        static_assert(sizeof(ShadowMultiViewWpoCB) == 1440);

        constexpr std::uint32_t kMvCounterBytes = 192u;
        constexpr std::uint32_t kMvCounterReadbackBytes = 128u; // First 32 uints (through MV_CNT_BUCKET_TRIS[11])
        constexpr std::uint32_t kMvArgsBytes = 272u;            // 12x20B Draw + 16B Dispatch + 16B Retry
        constexpr std::uint32_t kMvFlagPackedViewMask = 1u;
        constexpr std::uint32_t kMvViewFlagVsmMask = 1u;
        constexpr std::uint32_t kMvViewFlagVsmPageMask = 2u;
        constexpr std::uint32_t kMvViewFlagSkipInstCull = 4u;

        constexpr std::uint32_t kSwFlagEnable = 1u;
        constexpr std::uint32_t kSwFlagVsmMask = 2u;
        constexpr std::uint32_t kSwFlagReverseZ = 4u;
        constexpr std::uint32_t kSwFlagFrontCCW = 8u;
        constexpr std::uint32_t kSwFlagVsmPageMask = 16u;

        constexpr std::uint32_t kVsmMaxQuadDim = 2048u;

        // 16x16 (256-bit) VSM page grid: 64x64-texel pages up to 1024 px, 128x128-texel pages up to 2048 px.
        constexpr std::uint32_t VsmPageShift(std::uint32_t quadDim) noexcept
        {
            return (quadDim > 1024u) ? 7u : 6u;
        }

        constexpr std::uint32_t VsmPageSize(std::uint32_t quadDim) noexcept
        {
            return 1u << VsmPageShift(quadDim);
        }

        constexpr std::uint32_t VsmGridDim(std::uint32_t quadDim) noexcept
        {
            const std::uint32_t shift = VsmPageShift(quadDim);
            const std::uint32_t page = 1u << shift;
            return std::clamp<std::uint32_t>((quadDim + page - 1u) >> shift, 1u, 16u);
        }

        void VsmSetPageBit(std::array<std::uint32_t, 8>& mask, std::uint32_t gx, std::uint32_t gy) noexcept
        {
            if (gx < 16u && gy < 16u) {
                const std::uint32_t bitIdx = (gy << 4u) | gx;
                mask[bitIdx >> 5u] |= 1u << (bitIdx & 31u);
            }
        }

        bool VsmGetPageBit(const std::array<std::uint32_t, 8>& mask, std::uint32_t gx, std::uint32_t gy) noexcept
        {
            if (gx >= 16u || gy >= 16u) {
                return false;
            }
            const std::uint32_t bitIdx = (gy << 4u) | gx;
            return ((mask[bitIdx >> 5u] >> (bitIdx & 31u)) & 1u) != 0u;
        }

        std::uint32_t VsmCountDirtyPages(const std::array<std::uint32_t, 8>& mask) noexcept
        {
            std::uint32_t total = 0u;
            for (std::uint32_t w : mask) {
                while (w != 0u) {
                    w &= (w - 1u);
                    ++total;
                }
            }
            return total;
        }

        bool Invert3x3Double(const double m[9], double invOut[9]) noexcept
        {
            const double c00 = m[4] * m[8] - m[5] * m[7];
            const double c01 = -(m[3] * m[8] - m[5] * m[6]);
            const double c02 = m[3] * m[7] - m[4] * m[6];
            const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
            if (!std::isfinite(det) || std::abs(det) < 1e-30) {
                return false;
            }
            const double invDet = 1.0 / det;
            invOut[0] = c00 * invDet;
            invOut[1] = -(m[1] * m[8] - m[2] * m[7]) * invDet;
            invOut[2] = (m[1] * m[5] - m[2] * m[4]) * invDet;
            invOut[3] = c01 * invDet;
            invOut[4] = (m[0] * m[8] - m[2] * m[6]) * invDet;
            invOut[5] = -(m[0] * m[5] - m[2] * m[3]) * invDet;
            invOut[6] = c02 * invDet;
            invOut[7] = -(m[0] * m[7] - m[1] * m[6]) * invDet;
            invOut[8] = (m[0] * m[4] - m[1] * m[3]) * invDet;
            return true;
        }

        // Scale-invariant max pixel / NDC-depth deviation across [-1,1]x[-1,1]x[0,1] from M = invA * curB.
        void ComputeVolumeLinearErrors(const double invA[9], const double curB[9],
            std::uint32_t quadW, std::uint32_t quadH,
            double& outErrPxX, double& outErrPxY, double& outErrZ) noexcept
        {
            double m[9]{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    m[r * 3 + c] = invA[r * 3 + 0] * curB[0 * 3 + c] +
                                   invA[r * 3 + 1] * curB[1 * 3 + c] +
                                   invA[r * 3 + 2] * curB[2 * 3 + c];
                }
            }
            const double eX = std::abs(m[0] - 1.0) + std::abs(m[3]) + std::abs(m[6]);
            const double eY = std::abs(m[1]) + std::abs(m[4] - 1.0) + std::abs(m[7]);
            const double eZ = std::abs(m[2]) + std::abs(m[5]) + std::abs(m[8] - 1.0);
            outErrPxX = eX * 0.5 * static_cast<double>(quadW);
            outErrPxY = eY * 0.5 * static_cast<double>(quadH);
            outErrZ = eZ;
        }

        void VsmMarkSphereDirty(const DirectX::XMFLOAT4X4& vp, const DirectX::XMFLOAT3& posAdj,
            std::uint32_t quadW, std::uint32_t quadH, const std::array<float, 4>& sphere,
            std::array<std::uint32_t, 8>& outMask) noexcept
        {
            if (quadW == 0u || quadH == 0u || std::abs(vp._44) < 1e-6f) {
                outMask.fill(0xFFFFFFFFu);
                return;
            }
            const float invW = 1.0f / vp._44;
            const float dx = sphere[0] - posAdj.x;
            const float dy = sphere[1] - posAdj.y;
            const float dz = sphere[2] - posAdj.z;
            const float cx = (dx * vp._11 + dy * vp._21 + dz * vp._31 + vp._41) * invW;
            const float cy = (dx * vp._12 + dy * vp._22 + dz * vp._32 + vp._42) * invW;
            const float rx = std::hypot(vp._11, vp._21, vp._31) * std::abs(invW) * sphere[3];
            const float ry = std::hypot(vp._12, vp._22, vp._32) * std::abs(invW) * sphere[3];
            const float pxMin = ((cx - rx) * 0.5f + 0.5f) * static_cast<float>(quadW) - 2.0f;
            const float pxMax = ((cx + rx) * 0.5f + 0.5f) * static_cast<float>(quadW) + 2.0f;
            const float pyMin = (-(cy + ry) * 0.5f + 0.5f) * static_cast<float>(quadH) - 2.0f;
            const float pyMax = (-(cy - ry) * 0.5f + 0.5f) * static_cast<float>(quadH) + 2.0f;
            if (pxMax < 0.0f || pxMin >= static_cast<float>(quadW) || pyMax < 0.0f || pyMin >= static_cast<float>(quadH)) {
                return;
            }
            const std::uint32_t shiftX = VsmPageShift(quadW);
            const std::uint32_t shiftY = VsmPageShift(quadH);
            const int maxCol = static_cast<int>(VsmGridDim(quadW)) - 1;
            const int maxRow = static_cast<int>(VsmGridDim(quadH)) - 1;
            const auto gx0 = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::floor(pxMin)) >> shiftX, 0, maxCol));
            const auto gx1 = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::floor(pxMax)) >> shiftX, 0, maxCol));
            const auto gy0 = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::floor(pyMin)) >> shiftY, 0, maxRow));
            const auto gy1 = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::floor(pyMax)) >> shiftY, 0, maxRow));
            for (std::uint32_t gy = gy0; gy <= gy1; ++gy) {
                for (std::uint32_t gx = gx0; gx <= gx1; ++gx) {
                    VsmSetPageBit(outMask, gx, gy);
                }
            }
        }

        // Decomposes an arbitrary 16x16 dirty-page bitmask into 0, 1, or 2 tight scissor rectangles.
        // Handles 1D pans (1 strip), 2D diagonal L-pans (vertical strip + remaining horizontal strip = 0% clean-page fill),
        // and localized eviction clusters cleanly.
        std::uint32_t VsmBuildDirtyScissorRects(const std::array<std::uint32_t, 8>& mask,
            std::uint32_t quadOriginX, std::uint32_t quadOriginY, std::uint32_t quadW, std::uint32_t quadH,
            std::array<D3D11_RECT, 2>& outRects) noexcept
        {
            const std::uint32_t pageW = VsmPageSize(quadW);
            const std::uint32_t pageH = VsmPageSize(quadH);
            const std::uint32_t numCols = VsmGridDim(quadW);
            const std::uint32_t numRows = VsmGridDim(quadH);
            auto makeRect = [&](std::uint32_t c0, std::uint32_t r0, std::uint32_t c1, std::uint32_t r1) -> D3D11_RECT {
                D3D11_RECT r{};
                r.left = static_cast<LONG>(quadOriginX + std::min(c0 * pageW, quadW));
                r.top = static_cast<LONG>(quadOriginY + std::min(r0 * pageH, quadH));
                r.right = static_cast<LONG>(quadOriginX + std::min((c1 + 1u) * pageW, quadW));
                r.bottom = static_cast<LONG>(quadOriginY + std::min((r1 + 1u) * pageH, quadH));
                return r;
            };
            auto bboxOf = [&](const std::array<std::uint32_t, 8>& m, std::uint32_t& c0, std::uint32_t& r0,
                              std::uint32_t& c1, std::uint32_t& r1) -> bool {
                c0 = 16u; r0 = 16u; c1 = 0u; r1 = 0u;
                bool any = false;
                for (std::uint32_t r = 0u; r < numRows; ++r) {
                    for (std::uint32_t c = 0u; c < numCols; ++c) {
                        if (VsmGetPageBit(m, c, r)) {
                            c0 = std::min(c0, c); r0 = std::min(r0, r);
                            c1 = std::max(c1, c); r1 = std::max(r1, r);
                            any = true;
                        }
                    }
                }
                return any;
            };

            std::uint32_t c0{}, r0{}, c1{}, r1{};
            if (!bboxOf(mask, c0, r0, c1, r1)) {
                return 0u;
            }
            // Check for a contiguous band of full dirty columns (e.g. horizontal or diagonal pan).
            std::uint32_t fullColStart = 16u, fullColEnd = 0u;
            bool hasFullCols = false;
            bool fullColContiguous = true;
            for (std::uint32_t c = 0u; c < numCols; ++c) {
                bool allDirty = true;
                for (std::uint32_t r = 0u; r < numRows; ++r) {
                    if (!VsmGetPageBit(mask, c, r)) { allDirty = false; break; }
                }
                if (allDirty) {
                    if (!hasFullCols) { fullColStart = c; hasFullCols = true; }
                    else if (c != fullColEnd + 1u) { fullColContiguous = false; }
                    fullColEnd = c;
                }
            }
            if (hasFullCols && fullColContiguous && !(fullColStart == 0u && fullColEnd + 1u == numCols)) {
                std::array<std::uint32_t, 8> rem = mask;
                for (std::uint32_t r = 0u; r < numRows; ++r) {
                    for (std::uint32_t c = fullColStart; c <= fullColEnd; ++c) {
                        const std::uint32_t bitIdx = (r << 4u) | c;
                        rem[bitIdx >> 5u] &= ~(1u << (bitIdx & 31u));
                    }
                }
                outRects[0] = makeRect(fullColStart, 0u, fullColEnd, numRows - 1u);
                std::uint32_t rc0{}, rr0{}, rc1{}, rr1{};
                if (bboxOf(rem, rc0, rr0, rc1, rr1)) {
                    outRects[1] = makeRect(rc0, rr0, rc1, rr1);
                    return 2u;
                }
                return 1u;
            }
            outRects[0] = makeRect(c0, r0, c1, r1);
            return 1u;
        }

        std::uint64_t HashActiveIndices(std::span<const std::uint32_t> indices) noexcept
        {
            std::uint64_t h = 14695981039346656037ull;
            for (std::uint32_t v : indices) {
                h ^= v;
                h *= 1099511628211ull;
            }
            return h;
        }

        bool AnalyzeRowScale(const std::array<float, 4>& r0, const std::array<float, 4>& r1,
                             const std::array<float, 4>& r2, float& outMaxScale) noexcept
        {
            const float sx = std::sqrt(r0[0] * r0[0] + r1[0] * r1[0] + r2[0] * r2[0]);
            const float sy = std::sqrt(r0[1] * r0[1] + r1[1] * r1[1] + r2[1] * r2[1]);
            const float sz = std::sqrt(r0[2] * r0[2] + r1[2] * r1[2] + r2[2] * r2[2]);
            outMaxScale = std::max({ sx, sy, sz });
            const float minScale = std::min({ sx, sy, sz });
            const float det = r0[0] * (r1[1] * r2[2] - r1[2] * r2[1]) -
                              r0[1] * (r1[0] * r2[2] - r1[2] * r2[0]) +
                              r0[2] * (r1[0] * r2[1] - r1[1] * r2[0]);
            const float scaleSq = outMaxScale * outMaxScale;
            const float d01 = std::abs(r0[0] * r0[1] + r1[0] * r1[1] + r2[0] * r2[1]);
            const float d02 = std::abs(r0[0] * r0[2] + r1[0] * r1[2] + r2[0] * r2[2]);
            const float d12 = std::abs(r0[1] * r0[2] + r1[1] * r1[2] + r2[1] * r2[2]);
            const bool sheared = (outMaxScale > 1e-6f) && (d01 > 1e-3f * scaleSq || d02 > 1e-3f * scaleSq || d12 > 1e-3f * scaleSq);
            if (sheared) {
                // Frobenius norm upper-bounds the operator 2-norm ||A||_2 under shear so lodSphere scaling stays conservative.
                outMaxScale = std::sqrt(sx * sx + sy * sy + sz * sz);
            }
            if (!(det > 0.0f) || !(outMaxScale > 1e-6f) || (outMaxScale - minScale) > 1e-3f * outMaxScale || sheared) {
                return true; // non-uniform, sheared, or mirrored
            }
            return false;
        }

        DirectX::XMFLOAT3 PerspectiveEyeFromViewProj(const DirectX::XMFLOAT4X4& vp) noexcept
        {
            const double a[3][3] = {
                { vp._11, vp._21, vp._31 },
                { vp._12, vp._22, vp._32 },
                { vp._14, vp._24, vp._34 }
            };
            const double b[3] = { -vp._41, -vp._42, -vp._44 };
            auto det3 = [](const double m[3][3]) {
                return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            };
            const double d = det3(a);
            if (std::abs(d) < 1e-30) {
                return { 0.0f, 0.0f, 0.0f };
            }
            float out[3]{};
            for (int k = 0; k < 3; ++k) {
                double m[3][3];
                for (int r = 0; r < 3; ++r) {
                    for (int col = 0; col < 3; ++col) {
                        m[r][col] = (col == k) ? b[r] : a[r][col];
                    }
                }
                out[k] = static_cast<float>(det3(m) / d);
            }
            return { out[0], out[1], out[2] };
        }

        void SetError(std::string* outError, const std::string& msg)
        {
            if (outError) {
                *outError = msg;
            }
        }

        std::string HrToString(HRESULT hr)
        {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned>(hr));
            return buf;
        }

        template <class T>
        using ComPtr = Microsoft::WRL::ComPtr<T>;

        HRESULT CreateStructured(ID3D11Device* device, UINT stride, UINT count, const void* data, bool uav,
            ComPtr<ID3D11Buffer>& buffer, ComPtr<ID3D11ShaderResourceView>& srv, ComPtr<ID3D11UnorderedAccessView>* outUav)
        {
            count = std::max(count, 1u);
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = stride * count;
            bd.Usage = D3D11_USAGE_DEFAULT;
            bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0u);
            bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            bd.StructureByteStride = stride;
            D3D11_SUBRESOURCE_DATA init{};
            init.pSysMem = data;
            HRESULT hr = device->CreateBuffer(&bd, data ? &init : nullptr, buffer.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                return hr;
            }
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = DXGI_FORMAT_UNKNOWN;
            sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
            sd.Buffer.FirstElement = 0;
            sd.Buffer.NumElements = count;
            hr = device->CreateShaderResourceView(buffer.Get(), &sd, srv.ReleaseAndGetAddressOf());
            if (FAILED(hr) || !uav || !outUav) {
                return hr;
            }
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_UNKNOWN;
            ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            ud.Buffer.FirstElement = 0;
            ud.Buffer.NumElements = count;
            return device->CreateUnorderedAccessView(buffer.Get(), &ud, outUav->ReleaseAndGetAddressOf());
        }

        HRESULT CreateConstantBuffer(ID3D11Device* device, UINT bytes, const void* data, bool dynamic, ComPtr<ID3D11Buffer>& out)
        {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = bytes;
            bd.Usage = dynamic ? D3D11_USAGE_DYNAMIC : D3D11_USAGE_IMMUTABLE;
            bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            bd.CPUAccessFlags = dynamic ? D3D11_CPU_ACCESS_WRITE : 0u;
            D3D11_SUBRESOURCE_DATA init{};
            init.pSysMem = data;
            return device->CreateBuffer(&bd, data ? &init : nullptr, out.ReleaseAndGetAddressOf());
        }

        HRESULT CreateRawUavBuffer(ID3D11Device* device, UINT bytes, UINT extraMisc, ComPtr<ID3D11Buffer>& buffer,
            ComPtr<ID3D11UnorderedAccessView>& uav, UINT extraBind = 0u)
        {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = bytes;
            bd.Usage = D3D11_USAGE_DEFAULT;
            bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | extraBind;
            bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS | extraMisc;
            HRESULT hr = device->CreateBuffer(&bd, nullptr, buffer.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                return hr;
            }
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R32_TYPELESS;
            ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            ud.Buffer.FirstElement = 0;
            ud.Buffer.NumElements = bytes / 4u;
            ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
            return device->CreateUnorderedAccessView(buffer.Get(), &ud, uav.ReleaseAndGetAddressOf());
        }

        bool RectEmpty(const D3D11_RECT& r) noexcept
        {
            return r.right <= r.left || r.bottom <= r.top;
        }
    }

    ShadowCascadeBatcher::~ShadowCascadeBatcher()
    {
        Shutdown();
    }

    // =========================================================================================
    // Lifetime
    // =========================================================================================
    bool ShadowCascadeBatcher::Initialize(ID3D11Device* device, ID3D11DeviceContext* context, const std::filesystem::path& shaderDir,
        std::string* outError)
    {
        Shutdown();
        if (!device || !context) {
            SetError(outError, "ShadowCascadeBatcher::Initialize requires a device and an immediate context.");
            return false;
        }
        if (device->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_0) {
            SetError(outError, "ShadowCascadeBatcher requires feature level 11_0 (DrawInstancedIndirect + cs_5_0).");
            return false;
        }
        m_device = device;
        m_context = context;
        m_shaderDir = shaderDir;
        if (!CompileShaders(shaderDir, outError) || !CreateStaticResources(outError)) {
            Shutdown();
            return false;
        }
        m_initialized = true;
        m_gpuBytes = m_staticBytes;
        return true;
    }

    void ShadowCascadeBatcher::Shutdown()
    {
        ClearScene();
        m_rsCache.clear();
        m_rings = {};
        m_csCull.Reset();
        m_csArgs.Reset();
        m_vsDepth.Reset();
        m_vsAlpha.Reset();
        m_vsParabolicDepth.Reset();
        m_vsParabolicAlpha.Reset();
        m_psAlpha.Reset();
        m_csDagInstCull.Reset();
        m_csDagBuildGroupArgs.Reset();
        m_csDagGroupClusterCull.Reset();
        m_csDagPrefixArgs.Reset();
        m_csDagCoarseFallback.Reset();
        m_csDagFinalizeRetry.Reset();
        m_csDagEmitIndices.Reset();
        m_vsDagDepth.Reset();
        m_vsDagAlpha.Reset();
        m_vsDagParabolicDepth.Reset();
        m_vsDagParabolicAlpha.Reset();
        m_psDagAlpha.Reset();
        m_dagCascadeCB.Reset();
        m_csDagInstCullWpo.Reset();
        m_csDagGroupClusterCullWpo.Reset();
        m_csDagCoarseFallbackWpo.Reset();
        m_vsDagDepthWpo.Reset();
        m_vsDagAlphaWpo.Reset();
        m_vsDagParabolicDepthWpo.Reset();
        m_vsDagParabolicAlphaWpo.Reset();
        m_dagWpoCascadeCB.Reset();
        m_dagWpoShadersCompiled = false;
        m_dagWpoShadersFailed = false;
        m_dagCounters.Reset();
        m_dagCountersSrv.Reset();
        m_dagCountersUav.Reset();
        m_dagArgs.Reset();
        m_dagArgsUav.Reset();
        m_dagShadersCompiled = false;
        m_csSwRaster.Reset();
        m_vsSwCopyTiles.Reset();
        m_psSwDepthCopy.Reset();
        m_swDepthTex.Reset();
        m_swDepthUav.Reset();
        m_swDepthW = 0;
        m_swDepthH = 0;
        m_swDepthClean = false;
        m_swDepthClearBits = 0x3F800000u;
        m_dagSwSurvivors.Reset();
        m_dagSwSurvivorsSrv.Reset();
        m_dagSwSurvivorsUav.Reset();
        m_dagSwSurvivorCapacity = 0;
        m_dssLess.Reset();
        m_dssGreater.Reset();
        m_dssAlways.Reset();
        m_rsFullscreenScissor.Reset();
        m_swShadersCompiled = false;
        m_vsVsmFullscreen.Reset();
        m_vsVsmClearPages.Reset();
        m_psVsmShift.Reset();
        m_psVsmComposite.Reset();
        m_vsmCB.Reset();
        for (VsmQuadTarget& qt : m_vsmQuads) {
            qt = {};
        }
        for (VsmQuadTarget& sc : m_vsmScratches) {
            sc = {};
        }
        m_vsmScratchEvict = 0;
        m_vsmShadersCompiled = false;
        InvalidateVsmCache();
        m_csMvInstCull.Reset();
        m_csMvBuildGroupArgs.Reset();
        m_csMvGroupClusterCull.Reset();
        m_csMvPrefixArgs.Reset();
        m_csMvCoarseFallback.Reset();
        m_csMvFinalizeRetry.Reset();
        m_csMvEmitIndices.Reset();
        m_csMvInstCullWpo.Reset();
        m_csMvGroupClusterCullWpo.Reset();
        m_csMvCoarseFallbackWpo.Reset();
        m_mvCB.Reset();
        m_mvWpoCB.Reset();
        m_mvWpoShadersCompiled = false;
        m_mvWpoShadersFailed = false;
        m_mvCounters.Reset();
        m_mvCountersUav.Reset();
        m_mvArgs.Reset();
        m_mvArgsUav.Reset();
        m_mvSlots = {};
        m_mvSlotNext = 0;
        m_mvPackedActiveScratch.clear();
        m_mvInstMaskScratch.clear();
        m_mvShadersCompiled = false;
        m_mvOverflowFallback = false;
        m_allowSyncM2M3Compile = true;
        ++m_sceneGeneration;
        m_shaderDir.clear();
        m_cascadeCB.Reset();
        m_counters.Reset();
        m_countersUav.Reset();
        m_args.Reset();
        m_argsUav.Reset();
        m_sampler.Reset();
        m_defaultDss.Reset();
        m_whiteAtlas.Reset();
        m_whiteAtlasSrv.Reset();
        m_atlasSrv.Reset();
        m_overflowAtlasSrv.Reset();
        m_activeIndices.Reset();
        m_activeIndicesSrv.Reset();
        m_activeIndicesCapacity = 0;
        m_context.Reset();
        m_device.Reset();
        m_staticBytes = 0;
        m_m2Bytes = 0;
        m_m3Bytes = 0;
        m_gpuBytes = 0;
        m_initialized = false;
    }

    bool ShadowCascadeBatcher::CompileShaders(const std::filesystem::path& shaderDir, std::string* outError)
    {
        auto compile = [&](const wchar_t* file, const char* entry, const char* target, const D3D_SHADER_MACRO* macros,
                           ComPtr<ID3DBlob>& blob) -> bool {
            const std::filesystem::path path = shaderDir / file;
            const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_WARNINGS_ARE_ERRORS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
            ComPtr<ID3DBlob> errors;
            const HRESULT hr = D3DCompileFromFile(path.c_str(), macros, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry, target, flags, 0,
                blob.ReleaseAndGetAddressOf(), errors.GetAddressOf());
            if (FAILED(hr)) {
                std::string msg = "Shader compilation failed: " + path.string() + " [" + entry + " / " + target + "] " + HrToString(hr);
                if (errors) {
                    msg += "\n";
                    msg.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
                }
                SetError(outError, msg);
                return false;
            }
            return true;
        };

        const D3D_SHADER_MACRO depthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO alphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbDepthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbAlphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };

        ComPtr<ID3DBlob> blob;
        if (!compile(L"NaniteShadowCS.hlsl", "CSShadowCull", "cs_5_0", nullptr, blob) ||
            FAILED(m_device->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, m_csCull.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreateComputeShader(CSShadowCull) failed.");
            }
            return false;
        }
        if (!compile(L"NaniteShadowCS.hlsl", "CSShadowArgs", "cs_5_0", nullptr, blob) ||
            FAILED(m_device->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, m_csArgs.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreateComputeShader(CSShadowArgs) failed.");
            }
            return false;
        }
        if (!compile(L"NaniteShadowDraw.hlsl", "VSShadowMain", "vs_5_0", depthOnly, blob) ||
            FAILED(m_device->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, m_vsDepth.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreateVertexShader(VSShadowMain) failed.");
            }
            return false;
        }
        if (!compile(L"NaniteShadowDraw.hlsl", "VSShadowMain", "vs_5_0", alphaTest, blob) ||
            FAILED(m_device->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, m_vsAlpha.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreateVertexShader(VSShadowMain, SHADOW_ALPHA_TEST) failed.");
            }
            return false;
        }
        if (!compile(L"NaniteShadowDraw.hlsl", "VSShadowMain", "vs_5_0", pbDepthOnly, blob) ||
            FAILED(m_device->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, m_vsParabolicDepth.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreateVertexShader(VSShadowMain, SHADOW_PARABOLOID) failed.");
            }
            return false;
        }
        if (!compile(L"NaniteShadowDraw.hlsl", "VSShadowMain", "vs_5_0", pbAlphaTest, blob) ||
            FAILED(m_device->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, m_vsParabolicAlpha.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreateVertexShader(VSShadowMain, SHADOW_PARABOLOID|SHADOW_ALPHA_TEST) failed.");
            }
            return false;
        }
        if (!compile(L"NaniteShadowDraw.hlsl", "PSShadowAlphaTest", "ps_5_0", alphaTest, blob) ||
            FAILED(m_device->CreatePixelShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, m_psAlpha.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreatePixelShader(PSShadowAlphaTest) failed.");
            }
            return false;
        }
        return true;
    }

    bool ShadowCascadeBatcher::CreateStaticResources(std::string* outError)
    {
        ID3D11Device* dev = m_device.Get();
        HRESULT hr = CreateConstantBuffer(dev, sizeof(ShadowCascadeCB), nullptr, true, m_cascadeCB);
        if (FAILED(hr)) {
            SetError(outError, "CreateBuffer(ShadowCascadeCB) failed: " + HrToString(hr));
            return false;
        }
        hr = CreateRawUavBuffer(dev, kCounterBytes, 0u, m_counters, m_countersUav);
        if (FAILED(hr)) {
            SetError(outError, "CreateBuffer(BucketCounters) failed: " + HrToString(hr));
            return false;
        }
        hr = CreateRawUavBuffer(dev, kArgsBytes, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, m_args, m_argsUav);
        if (FAILED(hr)) {
            SetError(outError, "CreateBuffer(ShadowArgs) failed: " + HrToString(hr));
            return false;
        }

        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = D3D11_TEXTURE_ADDRESS_WRAP;
        sd.AddressV = D3D11_TEXTURE_ADDRESS_WRAP;
        sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        hr = dev->CreateSamplerState(&sd, m_sampler.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            SetError(outError, "CreateSamplerState failed: " + HrToString(hr));
            return false;
        }

        D3D11_DEPTH_STENCIL_DESC dd{};
        dd.DepthEnable = TRUE;
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        dd.StencilEnable = FALSE;
        dd.StencilReadMask = D3D11_DEFAULT_STENCIL_READ_MASK;
        dd.StencilWriteMask = D3D11_DEFAULT_STENCIL_WRITE_MASK;
        dd.FrontFace = { D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_COMPARISON_ALWAYS };
        dd.BackFace = dd.FrontFace;
        hr = dev->CreateDepthStencilState(&dd, m_defaultDss.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            SetError(outError, "CreateDepthStencilState failed: " + HrToString(hr));
            return false;
        }

        const std::uint32_t white = 0xFFFFFFFFu;
        D3D11_TEXTURE2D_DESC td{};
        td.Width = 1;
        td.Height = 1;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_IMMUTABLE;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA init{ &white, 4u, 4u };
        hr = dev->CreateTexture2D(&td, &init, m_whiteAtlas.ReleaseAndGetAddressOf());
        if (SUCCEEDED(hr)) {
            D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
            vd.Format = td.Format;
            vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
            vd.Texture2DArray.MostDetailedMip = 0;
            vd.Texture2DArray.MipLevels = 1;
            vd.Texture2DArray.FirstArraySlice = 0;
            vd.Texture2DArray.ArraySize = 1;
            hr = dev->CreateShaderResourceView(m_whiteAtlas.Get(), &vd, m_whiteAtlasSrv.ReleaseAndGetAddressOf());
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create the fallback white Texture2DArray: " + HrToString(hr));
            return false;
        }

        for (CascadeRing& ring : m_rings) {
            for (QuerySlot& slot : ring.slots) {
                D3D11_QUERY_DESC qd{};
                qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
                hr = dev->CreateQuery(&qd, slot.disjoint.ReleaseAndGetAddressOf());
                qd.Query = D3D11_QUERY_TIMESTAMP;
                if (SUCCEEDED(hr)) {
                    hr = dev->CreateQuery(&qd, slot.begin.ReleaseAndGetAddressOf());
                }
                if (SUCCEEDED(hr)) {
                    // Optional mid-pass split query for cull/draw breakdown; never fail initialization if unsupported.
                    if (FAILED(dev->CreateQuery(&qd, slot.afterCull.ReleaseAndGetAddressOf()))) {
                        slot.afterCull.Reset();
                    }
                    hr = dev->CreateQuery(&qd, slot.end.ReleaseAndGetAddressOf());
                }
                if (SUCCEEDED(hr)) {
                    D3D11_BUFFER_DESC bd{};
                    bd.ByteWidth = kDagCounterReadbackBytes;
                    bd.Usage = D3D11_USAGE_STAGING;
                    bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                    hr = dev->CreateBuffer(&bd, nullptr, slot.counters.ReleaseAndGetAddressOf());
                }
                if (FAILED(hr)) {
                    SetError(outError, "Failed to create the shadow timestamp query ring: " + HrToString(hr));
                    return false;
                }
            }
        }

        m_staticBytes = sizeof(ShadowCascadeCB) + kCounterBytes + kArgsBytes + 4u;
        return true;
    }

    void ShadowCascadeBatcher::SetDiffuseAtlas(ID3D11ShaderResourceView* atlasSrv, ID3D11ShaderResourceView* overflowSrv)
    {
        if (m_atlasSrv.Get() != atlasSrv || m_overflowAtlasSrv.Get() != overflowSrv) {
            InvalidateVsmCache();
        }
        m_atlasSrv = atlasSrv;
        m_overflowAtlasSrv = overflowSrv;
    }

    // =========================================================================================
    // Scene
    // =========================================================================================
    void ShadowCascadeBatcher::ClearScene()
    {
        m_hasActivityFrame = false;
        m_activityFrame = 0u;
        m_ranSwThisFrame = false;
        m_ranVsmThisFrame = false;
        m_ranMvThisFrame = false;
        // Let old queries finish without blocking or publishing counts from another cell.
        for (auto& ring : m_rings) {
            ring.latest = {};
            ring.latestSequence = ring.submitted;
        }
        m_sceneCB.Reset();
        for (auto& cb : m_drawCB) {
            cb.Reset();
        }
        m_vertices.Reset();
        m_verticesSrv.Reset();
        m_indices.Reset();
        m_indicesSrv.Reset();
        m_meshes.Reset();
        m_meshesSrv.Reset();
        m_instances.Reset();
        m_instancesSrv.Reset();
        m_hiddenMask.Reset();
        m_hiddenMaskSrv.Reset();
        m_visible.Reset();
        m_visibleSrv.Reset();
        m_visibleUav.Reset();
        m_dagSceneCB.Reset();
        m_dagAssets.Reset();
        m_dagAssetsSrv.Reset();
        m_dagLevels.Reset();
        m_dagLevelsSrv.Reset();
        m_dagSortedGroups.Reset();
        m_dagSortedGroupsSrv.Reset();
        m_dagGroups.Reset();
        m_dagGroupsSrv.Reset();
        m_dagClusters.Reset();
        m_dagClustersSrv.Reset();
        m_dagMaterials.Reset();
        m_dagMaterialsSrv.Reset();
        m_dagVertices.Reset();
        m_dagVerticesSrv.Reset();
        m_dagPackedTris.Reset();
        m_dagPackedTrisSrv.Reset();
        m_dagInstances.Reset();
        m_dagInstancesSrv.Reset();
        m_dagGroupChunks.Reset();
        m_dagGroupChunksSrv.Reset();
        m_dagGroupChunksUav.Reset();
        m_dagSurvivors.Reset();
        m_dagSurvivorsSrv.Reset();
        m_dagSurvivorsUav.Reset();
        m_dagVisibleIndices.Reset();
        m_dagVisibleIndicesUav.Reset();
        m_dagSwSurvivors.Reset();
        m_dagSwSurvivorsSrv.Reset();
        m_dagSwSurvivorsUav.Reset();
        m_dagSwSurvivorCapacity = 0;
        m_dagWorldSpheres.clear();
        m_dagSwayInstances.clear();
        m_dagIsSwayInstance.clear();
        InvalidateVsmCache();
        m_dagGroupChunkCapacity = 0;
        m_dagSurvivorCapacity = 0;
        m_dagIndexTriCapacity = 0;
        m_dagSumLevelChunks = 0;
        m_dagSumLeafClusters = 0;
        m_dagSumLeafTris = 0;
        m_dagBucketUsed = {};
        m_dagMode = false;
        m_mvOverflowFallback = false;
        ++m_sceneGeneration;
        m_hiddenBits.clear();
        m_hiddenDirty = false;
        m_bucketInstances = {};
        m_bucketCapacity = {};
        m_bucketBase = {};
        m_meshCount = 0;
        m_instanceCount = 0;
        m_dispatchRowGroups = 1;
        m_dispatchX = 0;
        m_dispatchY = 0;
        m_sceneBytes = 0;
        RecomputeAuxBytes();
    }

    bool ShadowCascadeBatcher::UploadScene(std::span<const ShadowMeshData> meshes, std::span<const ShadowInstanceData> instances,
        std::string* outError)
    {
        ClearScene();
        if (!m_initialized) {
            SetError(outError, "ShadowCascadeBatcher::UploadScene called before Initialize.");
            return false;
        }
        if (instances.empty()) {
            return true;
        }
        if (meshes.empty()) {
            SetError(outError, "ShadowCascadeBatcher::UploadScene: instances reference meshes but no mesh was supplied.");
            return false;
        }
        if (meshes.size() > 0xFFFFFFFFull || instances.size() > 0x7FFFFFFFull) {
            SetError(outError, "ShadowCascadeBatcher::UploadScene: scene too large.");
            return false;
        }

        // ---- meshes -> unified vertex / index buffers -----------------------------------------------------
        std::uint64_t totalVertices = 0;
        std::uint64_t totalIndices = 0;
        for (std::size_t m = 0; m < meshes.size(); ++m) {
            const ShadowMeshData& mesh = meshes[m];
            if (mesh.indices.size() % 3u != 0u) {
                SetError(outError, "ShadowCascadeBatcher::UploadScene: mesh " + std::to_string(m) + " index count is not a multiple of 3.");
                return false;
            }
            for (std::uint32_t index : mesh.indices) {
                if (index >= mesh.vertices.size()) {
                    SetError(outError, "ShadowCascadeBatcher::UploadScene: mesh " + std::to_string(m) + " has an out-of-range index.");
                    return false;
                }
            }
            totalVertices += mesh.vertices.size();
            totalIndices += mesh.indices.size();
        }
        if (totalVertices > 0x7FFFFFFFull || totalIndices > 0x7FFFFFFFull) {
            SetError(outError, "ShadowCascadeBatcher::UploadScene: vertex / index totals exceed 2^31.");
            return false;
        }

        std::vector<ShadowVertex> vertices;
        std::vector<std::uint32_t> indices;
        std::vector<ShadowMeshGpu> meshGpu(meshes.size());
        vertices.reserve(static_cast<std::size_t>(totalVertices));
        indices.reserve(static_cast<std::size_t>(totalIndices));
        for (std::size_t m = 0; m < meshes.size(); ++m) {
            const ShadowMeshData& mesh = meshes[m];
            ShadowMeshGpu& g = meshGpu[m];
            const auto triangles = static_cast<std::uint32_t>(mesh.indices.size() / 3u);
            g.vertexOffset = static_cast<std::uint32_t>(vertices.size());
            g.indexOffset = static_cast<std::uint32_t>(indices.size());
            g.triangleCount = triangles;
            g.chunkCount = (triangles + kShadowChunkTriangles - 1u) / kShadowChunkTriangles;
            g.diffuseSlice = mesh.diffuseAtlasSlice;
            g.alphaThreshold = mesh.alphaThreshold;
            g.flags = (mesh.isAlphaTest ? kShadowFlagAlphaTest : 0u) | (mesh.isDoubleSided ? kShadowFlagDoubleSided : 0u);
            g.pad = 0;
            vertices.insert(vertices.end(), mesh.vertices.begin(), mesh.vertices.end());
            indices.insert(indices.end(), mesh.indices.begin(), mesh.indices.end());
        }

        // ---- instances, buckets, hidden mask --------------------------------------------------------------
        std::vector<ShadowInstanceGpu> instGpu(instances.size());
        std::array<std::uint64_t, kBucketCount> capacity{};
        const auto instanceCount = static_cast<std::uint32_t>(instances.size());
        m_hiddenBits.assign((instanceCount + 31u) / 32u, 0u);
        for (std::uint32_t i = 0; i < instanceCount; ++i) {
            const ShadowInstanceData& src = instances[i];
            if (src.meshIndex >= meshes.size()) {
                ClearScene();
                SetError(outError, "ShadowCascadeBatcher::UploadScene: instance " + std::to_string(i) + " references mesh " +
                    std::to_string(src.meshIndex) + " of " + std::to_string(meshes.size()) + ".");
                return false;
            }
            const ShadowMeshGpu& mesh = meshGpu[src.meshIndex];
            ShadowInstanceGpu& g = instGpu[i];
            std::memcpy(g.worldRow0, src.worldRow0.data(), sizeof(g.worldRow0));
            std::memcpy(g.worldRow1, src.worldRow1.data(), sizeof(g.worldRow1));
            std::memcpy(g.worldRow2, src.worldRow2.data(), sizeof(g.worldRow2));
            std::memcpy(g.worldSphere, src.worldSphere.data(), sizeof(g.worldSphere));
            g.meshIndex = src.meshIndex;
            g.flags = (src.flags | mesh.flags) & (kShadowFlagAlphaTest | kShadowFlagDoubleSided);
            g.chunkCount = mesh.chunkCount;
            g.pad = 0;
            if ((src.flags & kShadowFlagHidden) != 0u) {
                m_hiddenBits[i >> 5u] |= 1u << (i & 31u);
            }
            const std::uint32_t bucket = (g.flags & kShadowFlagAlphaTest) ? 2u : ((g.flags & kShadowFlagDoubleSided) ? 1u : 0u);
            if (g.chunkCount > 0u) {
                ++m_bucketInstances[bucket];
                capacity[bucket] += g.chunkCount;
            }
        }
        const std::uint64_t totalRecords = capacity[0] + capacity[1] + capacity[2];
        if (totalRecords > kMaxChunkRecords) {
            ClearScene();
            SetError(outError, "ShadowCascadeBatcher::UploadScene: " + std::to_string(totalRecords) + " chunk records exceed the cap.");
            return false;
        }
        std::uint32_t base = 0;
        for (std::uint32_t b = 0; b < kBucketCount; ++b) {
            m_bucketBase[b] = base;
            m_bucketCapacity[b] = static_cast<std::uint32_t>(capacity[b]);
            base += m_bucketCapacity[b];
        }

        // ---- GPU buffers ----------------------------------------------------------------------------------
        ID3D11Device* dev = m_device.Get();
        HRESULT hr = CreateStructured(dev, sizeof(ShadowVertex), static_cast<UINT>(vertices.size()), vertices.empty() ? nullptr : vertices.data(),
            false, m_vertices, m_verticesSrv, nullptr);
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 4u, static_cast<UINT>(indices.size()), indices.empty() ? nullptr : indices.data(), false, m_indices,
                m_indicesSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(ShadowMeshGpu), static_cast<UINT>(meshGpu.size()), meshGpu.data(), false, m_meshes, m_meshesSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(ShadowInstanceGpu), instanceCount, instGpu.data(), false, m_instances, m_instancesSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 4u, static_cast<UINT>(m_hiddenBits.size()), m_hiddenBits.data(), false, m_hiddenMask, m_hiddenMaskSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 8u, static_cast<UINT>(totalRecords), nullptr, true, m_visible, m_visibleSrv, &m_visibleUav);
        }

        const std::uint32_t groups = (instanceCount + 63u) / 64u;
        m_dispatchRowGroups = std::min(groups, kMaxDispatchGroups);
        m_dispatchX = m_dispatchRowGroups;
        m_dispatchY = (groups + m_dispatchRowGroups - 1u) / m_dispatchRowGroups;

        if (SUCCEEDED(hr)) {
            ShadowSceneCB scb{};
            scb.instanceCount = instanceCount;
            scb.dispatchRowGroups = m_dispatchRowGroups;
            scb.meshCount = static_cast<std::uint32_t>(meshes.size());
            for (std::uint32_t b = 0; b < kBucketCount; ++b) {
                scb.bucketBase[b] = m_bucketBase[b];
                scb.bucketCapacity[b] = m_bucketCapacity[b];
            }
            hr = CreateConstantBuffer(dev, sizeof(scb), &scb, false, m_sceneCB);
        }
        for (std::uint32_t b = 0; b < kBucketCount && SUCCEEDED(hr); ++b) {
            const ShadowDrawCB dcb{ m_bucketBase[b], m_bucketCapacity[b], b, 0u };
            hr = CreateConstantBuffer(dev, sizeof(dcb), &dcb, false, m_drawCB[b]);
        }
        if (FAILED(hr)) {
            ClearScene();
            SetError(outError, "ShadowCascadeBatcher::UploadScene: GPU buffer creation failed: " + HrToString(hr));
            return false;
        }

        m_meshCount = static_cast<std::uint32_t>(meshes.size());
        m_instanceCount = instanceCount;
        m_hiddenDirty = false;
        m_sceneBytes = static_cast<std::uint64_t>(std::max<std::size_t>(vertices.size(), 1u)) * sizeof(ShadowVertex) +
            static_cast<std::uint64_t>(std::max<std::size_t>(indices.size(), 1u)) * 4u + meshGpu.size() * sizeof(ShadowMeshGpu) +
            instGpu.size() * sizeof(ShadowInstanceGpu) + m_hiddenBits.size() * 4u + std::max<std::uint64_t>(totalRecords, 1u) * 8u +
            sizeof(ShadowSceneCB) + kBucketCount * sizeof(ShadowDrawCB);
        RecomputeAuxBytes();
        return true;
    }

    void ShadowCascadeBatcher::InvalidateVsmCache() noexcept
    {
        for (VsmCascadeState& st : m_vsmStates) {
            st.valid = false;
            st.hasPrevLinear = false;
            st.accumShiftX = 0;
            st.accumShiftY = 0;
            st.pendingDirtyMask.fill(0u);
            st.prevSwaying.clear();
            st.prevSwayAmp = 0.0f;
        }
    }

    bool ShadowCascadeBatcher::SetInstanceHidden(std::uint32_t instanceIndex, bool hidden)
    {
        if (instanceIndex >= m_instanceCount) {
            return false;
        }
        std::uint32_t& word = m_hiddenBits[instanceIndex >> 5u];
        const std::uint32_t bit = 1u << (instanceIndex & 31u);
        const std::uint32_t updated = hidden ? (word | bit) : (word & ~bit);
        if (updated != word) {
            word = updated;
            m_hiddenDirty = true;
            if (m_dagMode && instanceIndex < m_dagWorldSpheres.size()) {
                const auto& baseSphere = m_dagWorldSpheres[instanceIndex];
                const bool isSway = (instanceIndex < m_dagIsSwayInstance.size()) && (m_dagIsSwayInstance[instanceIndex] != 0u);
                for (VsmCascadeState& st : m_vsmStates) {
                    if (st.valid) {
                        std::array<float, 4> sphere = baseSphere;
                        if (isSway && st.prevSwayAmp > 0.0f) {
                            sphere[3] += 1.6f * st.prevSwayAmp;
                        }
                        VsmMarkSphereDirty(st.viewProjRel, st.posAdjust, st.quadW, st.quadH, sphere, st.pendingDirtyMask);
                    }
                }
            } else {
                InvalidateVsmCache();
            }
        }
        return true;
    }

    bool ShadowCascadeBatcher::IsInstanceHidden(std::uint32_t instanceIndex) const noexcept
    {
        return instanceIndex < m_instanceCount && ((m_hiddenBits[instanceIndex >> 5u] >> (instanceIndex & 31u)) & 1u) != 0u;
    }

    void ShadowCascadeBatcher::UploadHiddenMaskIfDirty()
    {
        if (m_hiddenDirty && m_hiddenMask) {
            m_context->UpdateSubresource(m_hiddenMask.Get(), 0, nullptr, m_hiddenBits.data(), 0, 0);
            m_hiddenDirty = false;
        }
    }

    std::uint32_t ShadowCascadeBatcher::BucketInstanceCount(std::uint32_t bucket) const noexcept
    {
        return bucket < kBucketCount ? m_bucketInstances[bucket] : 0u;
    }

    std::uint32_t ShadowCascadeBatcher::BucketChunkCapacity(std::uint32_t bucket) const noexcept
    {
        return bucket < kBucketCount ? m_bucketCapacity[bucket] : 0u;
    }

    // =========================================================================================
    // State
    // =========================================================================================
    ID3D11RasterizerState* ShadowCascadeBatcher::GetRasterizerState(const D3D11_RASTERIZER_DESC& desc)
    {
        for (const auto& [key, state] : m_rsCache) {
            if (std::memcmp(&key, &desc, sizeof(desc)) == 0) {
                return state.Get();
            }
        }
        if (m_rsCache.size() >= 64u) {
            m_rsCache.clear();   // live bias tweaks churned; keep the cache bounded
        }
        ComPtr<ID3D11RasterizerState> state;
        if (FAILED(m_device->CreateRasterizerState(&desc, state.GetAddressOf()))) {
            return nullptr;
        }
        m_rsCache.emplace_back(desc, state);
        return state.Get();
    }

    bool ShadowCascadeBatcher::EnsureActiveIndicesCapacity(std::uint32_t count)
    {
        if (count <= m_activeIndicesCapacity && m_activeIndices && m_activeIndicesSrv) {
            return true;
        }
        std::uint32_t cap = std::max(4096u, m_activeIndicesCapacity);
        while (cap < count) {
            cap *= 2u;
        }
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = cap * sizeof(std::uint32_t);
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = sizeof(std::uint32_t);
        ComPtr<ID3D11Buffer> buf;
        if (FAILED(m_device->CreateBuffer(&bd, nullptr, buf.GetAddressOf()))) {
            return false;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_UNKNOWN;
        sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        sd.Buffer.FirstElement = 0;
        sd.Buffer.NumElements = cap;
        ComPtr<ID3D11ShaderResourceView> srv;
        if (FAILED(m_device->CreateShaderResourceView(buf.Get(), &sd, srv.GetAddressOf()))) {
            return false;
        }
        m_activeIndices = std::move(buf);
        m_activeIndicesSrv = std::move(srv);
        m_activeIndicesCapacity = cap;
        return true;
    }

    // =========================================================================================
    // Render
    // =========================================================================================
    bool ShadowCascadeBatcher::RenderCascade(const ShadowCascadeDesc& cascade, ShadowCascadeStats* outStats)
    {
        if (outStats) {
            *outStats = {};
        }
        if (!m_initialized || !HasScene() || !cascade.shadowDSV || cascade.cascadeIndex >= kMaxShadowCascades ||
            cascade.viewport.Width <= 0.0f || cascade.viewport.Height <= 0.0f) {
            return false;
        }
        if (m_dagMode) {
            return RenderCascadeDag(cascade, outStats);
        }
        RecordFrameActivity(cascade.sourceFrame, false, false, false);
        ID3D11DeviceContext* ctx = m_context.Get();

        // ---- rasterizer states (cloned live bias, forced scissor) -----------------------------------------
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_BACK;
        rd.FrontCounterClockwise = FALSE;
        rd.DepthBias = 0;
        rd.DepthBiasClamp = 0.0f;
        rd.SlopeScaledDepthBias = 0.0f;
        rd.DepthClipEnable = TRUE;
        if (cascade.liveCascadeRS) {
            D3D11_RASTERIZER_DESC live{};
            cascade.liveCascadeRS->GetDesc(&live);
            rd.DepthBias = live.DepthBias;
            rd.DepthBiasClamp = live.DepthBiasClamp;
            rd.SlopeScaledDepthBias = live.SlopeScaledDepthBias;
            rd.DepthClipEnable = live.DepthClipEnable;
            rd.FrontCounterClockwise = live.FrontCounterClockwise;
        }
        rd.ScissorEnable = TRUE;
        rd.MultisampleEnable = FALSE;
        rd.AntialiasedLineEnable = FALSE;
        ID3D11RasterizerState* rsBack = GetRasterizerState(rd);
        rd.CullMode = D3D11_CULL_NONE;
        ID3D11RasterizerState* rsNone = GetRasterizerState(rd);
        if (!rsBack || !rsNone) {
            return false;
        }

        D3D11_RECT scissor = cascade.scissorRect;
        if (RectEmpty(scissor)) {
            scissor.left = static_cast<LONG>(std::floor(cascade.viewport.TopLeftX));
            scissor.top = static_cast<LONG>(std::floor(cascade.viewport.TopLeftY));
            scissor.right = static_cast<LONG>(std::ceil(cascade.viewport.TopLeftX + cascade.viewport.Width));
            scissor.bottom = static_cast<LONG>(std::ceil(cascade.viewport.TopLeftY + cascade.viewport.Height));
        }

        UploadHiddenMaskIfDirty();

        // ---- optional exact suppressed-instance subset ---------------------------------------------------
        std::uint32_t activeCount = 0;
        std::uint32_t dispatchRowGroups = m_dispatchRowGroups;
        std::uint32_t dispatchX = m_dispatchX;
        std::uint32_t dispatchY = m_dispatchY;
        if (!cascade.activeInstanceIndices.empty()) {
            const auto req = static_cast<std::uint32_t>(cascade.activeInstanceIndices.size());
            if (EnsureActiveIndicesCapacity(req)) {
                D3D11_MAPPED_SUBRESOURCE am{};
                if (SUCCEEDED(ctx->Map(m_activeIndices.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &am))) {
                    std::memcpy(am.pData, cascade.activeInstanceIndices.data(), req * sizeof(std::uint32_t));
                    ctx->Unmap(m_activeIndices.Get(), 0);
                    activeCount = req;
                    const std::uint32_t groups = (activeCount + 63u) / 64u;
                    dispatchRowGroups = std::min(groups, kMaxDispatchGroups);
                    dispatchX = dispatchRowGroups;
                    dispatchY = (groups + dispatchRowGroups - 1u) / dispatchRowGroups;
                }
            }
        }

        // ---- cascade constants ----------------------------------------------------------------------------
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(ctx->Map(m_cascadeCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            return false;
        }
        ShadowCascadeCB ccb{};
        ccb.viewProjRel = cascade.viewProjRel;
        ccb.posAdjust[0] = cascade.posAdjust.x;
        ccb.posAdjust[1] = cascade.posAdjust.y;
        ccb.posAdjust[2] = cascade.posAdjust.z;
        ccb.clampedPancake = cascade.clampedPancake ? 1u : 0u;
        for (int p = 0; p < 6; ++p) {
            ccb.clipPlanes[p] = cascade.clipPlanes[p];
        }
        // When an explicit Skyrim-culled active index list is supplied, every entry already passed Skyrim's own
        // BSCullingProcess for this cascade; skip redundant world-plane rejection so nothing is over-culled.
        ccb.hasClipPlanes = (activeCount == 0 && cascade.hasClipPlanes) ? 1u : 0u;
        ccb.activeIndexCount = activeCount;
        ccb.activeDispatchRowGroups = dispatchRowGroups;
        ccb.isParabolic = cascade.isParabolic ? 1u : 0u;
        ccb.parabolaParam[0] = cascade.parabolaParam.x;
        ccb.parabolaParam[1] = cascade.parabolaParam.y;
        ccb.parabolaParam[2] = 0.0f;
        ccb.parabolaParam[3] = 0.0f;
        std::memcpy(mapped.pData, &ccb, sizeof(ccb));
        ctx->Unmap(m_cascadeCB.Get(), 0);

        // ---- timing / stats slot (never stalls unless outStats was requested) ------------------------------
        CascadeRing& ring = m_rings[cascade.cascadeIndex];
        for (QuerySlot& s : ring.slots) {
            ResolveSlot(cascade.cascadeIndex, s, false);
        }
        QuerySlot* slot = &ring.slots[ring.next];
        if (slot->pending && !ResolveSlot(cascade.cascadeIndex, *slot, outStats != nullptr)) {
            slot = nullptr;   // GPU is > kQueryRingSize cascades behind: skip timing rather than stall
        }
        if (slot) {
            ctx->Begin(slot->disjoint.Get());
            ctx->End(slot->begin.Get());
        }

        // ---- cull + args ----------------------------------------------------------------------------------
        const UINT zero[4] = { 0u, 0u, 0u, 0u };
        ctx->ClearUnorderedAccessViewUint(m_countersUav.Get(), zero);

        ID3D11Buffer* csCbs[2] = { m_sceneCB.Get(), m_cascadeCB.Get() };
        ID3D11ShaderResourceView* csSrvs[7] = { m_instancesSrv.Get(), nullptr, m_hiddenMaskSrv.Get(), nullptr, nullptr,
            nullptr, activeCount > 0 ? m_activeIndicesSrv.Get() : nullptr };
        ID3D11UnorderedAccessView* csUavs[3] = { m_visibleUav.Get(), m_countersUav.Get(), m_argsUav.Get() };
        ctx->CSSetShader(m_csCull.Get(), nullptr, 0);
        ctx->CSSetConstantBuffers(0, 2, csCbs);
        ctx->CSSetShaderResources(0, 7, csSrvs);
        ctx->CSSetUnorderedAccessViews(0, 3, csUavs, nullptr);
        ctx->Dispatch(dispatchX, dispatchY, 1);
        ctx->CSSetShader(m_csArgs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);

        ID3D11ShaderResourceView* nullSrvs[11] = {};
        ID3D11UnorderedAccessView* nullUavs[3] = {};
        ID3D11Buffer* nullCbs[2] = {};
        ctx->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
        ctx->CSSetShaderResources(0, 7, nullSrvs);
        ctx->CSSetConstantBuffers(0, 2, nullCbs);
        ctx->CSSetShader(nullptr, nullptr, 0);
        if (slot && slot->afterCull) {
            ctx->End(slot->afterCull.Get());
        }

        // ---- draw -----------------------------------------------------------------------------------------
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->HSSetShader(nullptr, nullptr, 0);
        ctx->DSSetShader(nullptr, nullptr, 0);
        ctx->GSSetShader(nullptr, nullptr, 0);
        ID3D11ShaderResourceView* vsSrvs[6] = { m_instancesSrv.Get(), m_meshesSrv.Get(), nullptr, m_verticesSrv.Get(), m_indicesSrv.Get(),
            m_visibleSrv.Get() };
        ctx->VSSetShaderResources(0, 6, vsSrvs);
        ctx->VSSetConstantBuffers(1, 1, m_cascadeCB.GetAddressOf());
        ctx->RSSetViewports(1, &cascade.viewport);
        ctx->RSSetScissorRects(1, &scissor);
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
        ctx->OMSetDepthStencilState(cascade.liveCascadeDSS ? cascade.liveCascadeDSS : m_defaultDss.Get(),
            cascade.liveCascadeDSS ? cascade.stencilRef : 0u);
        ctx->OMSetRenderTargets(0, nullptr, cascade.shadowDSV);

        std::uint32_t draws = 0;
        bool alphaBound = false;
        for (std::uint32_t b = 0; b < kBucketCount; ++b) {
            if (m_bucketCapacity[b] == 0u) {
                continue;   // scene has no instance in this bucket: draw never issued
            }
            ctx->VSSetConstantBuffers(2, 1, m_drawCB[b].GetAddressOf());
            ctx->RSSetState(b == 0u ? rsBack : rsNone);
            if (b == 2u) {
                ID3D11ShaderResourceView* atlas[] = {
                    m_atlasSrv ? m_atlasSrv.Get() : m_whiteAtlasSrv.Get(),
                    m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_whiteAtlasSrv.Get()
                };
                ctx->VSSetShader(cascade.isParabolic ? m_vsParabolicAlpha.Get() : m_vsAlpha.Get(), nullptr, 0);
                ctx->PSSetShader(m_psAlpha.Get(), nullptr, 0);
                ctx->PSSetShaderResources(10, 2, atlas);
                ctx->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
                alphaBound = true;
            } else {
                ctx->VSSetShader(cascade.isParabolic ? m_vsParabolicDepth.Get() : m_vsDepth.Get(), nullptr, 0);
                ctx->PSSetShader(nullptr, nullptr, 0);
            }
            ctx->DrawInstancedIndirect(m_args.Get(), b * 16u);
            ++draws;
        }

        ctx->VSSetShaderResources(0, 6, nullSrvs);
        if (alphaBound) {
            ctx->PSSetShaderResources(10, 2, nullSrvs);
        }
        ctx->OMSetRenderTargets(0, nullptr, nullptr);

        // ---- close the timing slot ------------------------------------------------------------------------
        if (slot) {
            ctx->End(slot->end.Get());
            D3D11_BOX box{ 0u, 0u, 0u, kCounterBytes, 1u, 1u };
            ctx->CopySubresourceRegion(slot->counters.Get(), 0, 0, 0, 0, m_counters.Get(), 0, &box);
            ctx->End(slot->disjoint.Get());
            slot->partial = {};
            slot->partial.sourceFrame = cascade.sourceFrame;
            slot->partial.sourcePass = cascade.sourcePass;
            slot->partial.activeCount = activeCount;
            slot->partial.totalInstances = m_instanceCount;
            slot->partial.indirectDraws = draws;
            slot->dagMode = false;
            slot->vsmSkipReadback = false;
            slot->sequence = ++ring.submitted;
            slot->sceneGeneration = m_sceneGeneration;
            slot->pending = true;
            ring.next = (ring.next + 1u) % kQueryRingSize;
        }

        if (outStats) {
            if (slot && ResolveSlot(cascade.cascadeIndex, *slot, true)) {
                *outStats = ring.latest;
            } else {
                outStats->totalInstances = m_instanceCount;
                outStats->indirectDraws = draws;
            }
        }
        return true;
    }

    bool ShadowCascadeBatcher::ResolveSlot(std::uint32_t cascadeIndex, QuerySlot& slot, bool blocking)
    {
        if (!slot.pending) {
            return true;
        }
        ID3D11DeviceContext* ctx = m_context.Get();
        const UINT getFlags = blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH;

        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        UINT64 t0 = 0;
        UINT64 tMid = 0;
        UINT64 t1 = 0;
        auto wait = [&](ID3D11Query* q, void* data, UINT size) -> bool {
            HRESULT hr;
            while ((hr = ctx->GetData(q, data, size, getFlags)) == S_FALSE) {
                if (!blocking) {
                    return false;
                }
                std::this_thread::yield();
            }
            return SUCCEEDED(hr);
        };
        const bool djOk = wait(slot.disjoint.Get(), &dj, sizeof(dj));
        if (!djOk && !blocking) {
            return false;
        }
        const bool t0Ok = wait(slot.begin.Get(), &t0, sizeof(t0));
        const bool tMidOk = slot.afterCull ? wait(slot.afterCull.Get(), &tMid, sizeof(tMid)) : true;
        const bool t1Ok = wait(slot.end.Get(), &t1, sizeof(t1));
        if (!blocking && (!t0Ok || !tMidOk || !t1Ok)) {
            return false;
        }

        ShadowCascadeStats st = slot.partial;
        if (slot.vsmSkipReadback) {
            st.dagMode = true;
            st.valid = true;
        } else {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            HRESULT hr;
            while ((hr = ctx->Map(slot.counters.Get(), 0, D3D11_MAP_READ, blocking ? 0u : D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped)) ==
                   DXGI_ERROR_WAS_STILL_DRAWING) {
                if (!blocking) {
                    return false;
                }
                std::this_thread::yield();
            }
            if (SUCCEEDED(hr)) {
                if (slot.dagMode) {
                    std::uint32_t c[20]{};
                    std::memcpy(c, mapped.pData, sizeof(c));
                    ctx->Unmap(slot.counters.Get(), 0);
                    st.visibleOpaqueInstances = c[1];
                    st.visibleDoubleSidedInstances = 0u;
                    st.visibleAlphaTestInstances = 0u;
                    st.opaqueChunks = c[2];
                    st.doubleSidedChunks = c[3];
                    st.alphaTestChunks = c[4];
                    st.opaqueTris = c[5];
                    st.doubleSidedTris = c[6];
                    st.alphaTestTris = c[7];
                    st.overflowFlags = c[8];
                    st.swChunks = c[14];
                    st.swTris = c[15];
                    st.dagMode = true;
                    st.valid = true;
                    if (st.overflowFlags != 0u && cascadeIndex < kMaxShadowCascades &&
                        slot.sceneGeneration == m_sceneGeneration) {
                        // Never allow an overflowed / coarse / empty depth render to persist as a VSM cache hit.
                        m_vsmStates[cascadeIndex].valid = false;
                        m_vsmStates[cascadeIndex].pendingDirtyMask.fill(0u);
                    }
                } else {
                    std::uint32_t c[8]{};
                    std::memcpy(c, mapped.pData, sizeof(c));
                    ctx->Unmap(slot.counters.Get(), 0);
                    st.opaqueChunks = std::min(c[0], m_bucketCapacity[0]);
                    st.doubleSidedChunks = std::min(c[1], m_bucketCapacity[1]);
                    st.alphaTestChunks = std::min(c[2], m_bucketCapacity[2]);
                    st.overflowFlags = c[3];
                    st.visibleOpaqueInstances = c[4];
                    st.visibleDoubleSidedInstances = c[5];
                    st.visibleAlphaTestInstances = c[6];
                    st.dagMode = false;
                    st.valid = true;
                }
            }
        }
        if (djOk && t0Ok && tMidOk && t1Ok && !dj.Disjoint && dj.Frequency > 0 && t1 >= t0) {
            const double scale = 1000.0 / static_cast<double>(dj.Frequency);
            st.cullMs = (slot.afterCull && tMid >= t0) ? static_cast<double>(tMid - t0) * scale : 0.0;
            st.drawMs = (slot.afterCull && t1 >= tMid) ? static_cast<double>(t1 - tMid) * scale : 0.0;
            st.gpuMs = static_cast<double>(t1 - t0) * scale;
        }
        slot.pending = false;
        CascadeRing& ring = m_rings[cascadeIndex];
        if (st.valid && slot.sequence > ring.latestSequence) {
            ring.latest = st;
            ring.latestSequence = slot.sequence;
        }
        return true;
    }

    ShadowCascadeStats ShadowCascadeBatcher::ReadbackLatestStats(std::uint32_t cascadeIndex)
    {
        if (!m_initialized || cascadeIndex >= kMaxShadowCascades) {
            return {};
        }
        for (QuerySlot& s : m_rings[cascadeIndex].slots) {
            ResolveSlot(cascadeIndex, s, false);
        }
        for (MvQuerySlot& ms : m_mvSlots) {
            ResolveMvSlot(ms, false);
        }
        return m_rings[cascadeIndex].latest;
    }

    double ShadowCascadeBatcher::LatestCascadeGpuMs(std::uint32_t cascadeIndex) const noexcept
    {
        return cascadeIndex < kMaxShadowCascades ? m_rings[cascadeIndex].latest.gpuMs : 0.0;
    }

    // =========================================================================================
    // Track A M1: Cluster-DAG texel/error-driven shadow LOD cut (opt-in)
    // =========================================================================================
    struct PreparedDagScene
    {
        std::vector<ShadowDagAssetGpu> assetsGpu;
        std::vector<ShadowDagLevelGpu> levelsGpu;
        std::vector<std::uint32_t> sortedGroupsGpu;
        std::vector<SnanGpuGroup> groupsGpu;
        std::vector<SnanGpuCluster> clustersGpu;
        std::vector<ShadowDagMaterialGpu> materialsGpu;
        std::vector<ShadowDagVertexGpu> verticesGpu;
        std::vector<std::uint32_t> packedTrisGpu;
        std::vector<ShadowDagInstanceGpu> instGpu;
        std::vector<std::uint32_t> hiddenBits;
        std::array<bool, ShadowCascadeBatcher::kBucketCount> bucketUsed{};
        std::array<std::uint32_t, ShadowCascadeBatcher::kBucketCount> bucketInstances{};
        std::uint64_t sumLevelChunks = 0u;
        std::uint64_t sumLeafClusters = 0u;
        std::uint64_t sumLeafTris = 0u;
        std::uint32_t instanceCount = 0u;
    };

    void PreparedDagSceneDeleter::operator()(PreparedDagScene* p) const noexcept
    {
        delete p;
    }

    struct PreparedShadowShaders
    {
        template <class T>
        using ComPtr = Microsoft::WRL::ComPtr<T>;

        bool hasDag = false;
        ComPtr<ID3D11ComputeShader> csDagInstCull, csDagBuildGroupArgs, csDagGroupClusterCull;
        ComPtr<ID3D11ComputeShader> csDagPrefixArgs, csDagCoarseFallback, csDagFinalizeRetry, csDagEmitIndices;
        ComPtr<ID3D11VertexShader> vsDagDepth, vsDagAlpha, vsDagParabolicDepth, vsDagParabolicAlpha;
        ComPtr<ID3D11PixelShader> psDagAlpha;
        std::array<std::vector<std::uint8_t>, 12> dagDxbc;

        bool hasSw = false;
        ComPtr<ID3D11ComputeShader> csSwRaster;
        ComPtr<ID3D11VertexShader> vsSwCopyTiles;
        ComPtr<ID3D11PixelShader> psSwDepthCopy;
        std::array<std::vector<std::uint8_t>, 3> swDxbc;

        bool hasVsm = false;
        ComPtr<ID3D11VertexShader> vsVsmFullscreen, vsVsmClearPages;
        ComPtr<ID3D11PixelShader> psVsmShift, psVsmComposite;
        std::array<std::vector<std::uint8_t>, 4> vsmDxbc;

        bool hasMv = false;
        ComPtr<ID3D11ComputeShader> csMvInstCull, csMvBuildGroupArgs, csMvGroupClusterCull;
        ComPtr<ID3D11ComputeShader> csMvPrefixArgs, csMvCoarseFallback, csMvFinalizeRetry, csMvEmitIndices;
        std::array<std::vector<std::uint8_t>, 7> mvDxbc;
    };

    void PreparedShadowShadersDeleter::operator()(PreparedShadowShaders* p) const noexcept
    {
        delete p;
    }

    PreparedShadowShadersPtr ShadowCascadeBatcher::PrepareShadowShadersOffThread(ID3D11Device* device,
        const std::filesystem::path& shaderDir, bool wantDag, bool wantSw, bool wantVsm, bool wantMv,
        std::string* outError)
    {
        if (shaderDir.empty()) {
            SetError(outError, "ShadowCascadeBatcher::PrepareShadowShadersOffThread: empty shaderDir.");
            return nullptr;
        }
        PreparedShadowShadersPtr out(new PreparedShadowShaders());
        const bool mtDevice = device && ((device->GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED) == 0u);

        const D3D_SHADER_MACRO depthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO alphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbDepthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbAlphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO swCopy[] = { { "SHADOW_SW_COPY", "1" }, { nullptr, nullptr } };

        auto compileCs = [&](const wchar_t* file, const char* entry, const D3D_SHADER_MACRO* macros,
                             ComPtr<ID3D11ComputeShader>& dstCs, std::vector<std::uint8_t>& dstDxbc,
                             std::string* err) -> bool {
            std::vector<std::uint8_t> dxbc;
            if (!D3D11NaniteRenderer::CompileCachedShaderFile(shaderDir, file, entry, "cs_5_0", macros, dxbc, err)) {
                return false;
            }
            if (mtDevice) {
                if (FAILED(device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, dstCs.ReleaseAndGetAddressOf()))) {
                    SetError(err, std::string("CreateComputeShader failed for ") + entry);
                    return false;
                }
            } else {
                dstDxbc = std::move(dxbc);
            }
            return true;
        };
        auto compileVs = [&](const wchar_t* file, const char* entry, const D3D_SHADER_MACRO* macros,
                             ComPtr<ID3D11VertexShader>& dstVs, std::vector<std::uint8_t>& dstDxbc,
                             std::string* err) -> bool {
            std::vector<std::uint8_t> dxbc;
            if (!D3D11NaniteRenderer::CompileCachedShaderFile(shaderDir, file, entry, "vs_5_0", macros, dxbc, err)) {
                return false;
            }
            if (mtDevice) {
                if (FAILED(device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, dstVs.ReleaseAndGetAddressOf()))) {
                    SetError(err, std::string("CreateVertexShader failed for ") + entry);
                    return false;
                }
            } else {
                dstDxbc = std::move(dxbc);
            }
            return true;
        };
        auto compilePs = [&](const wchar_t* file, const char* entry, const D3D_SHADER_MACRO* macros,
                             ComPtr<ID3D11PixelShader>& dstPs, std::vector<std::uint8_t>& dstDxbc,
                             std::string* err) -> bool {
            std::vector<std::uint8_t> dxbc;
            if (!D3D11NaniteRenderer::CompileCachedShaderFile(shaderDir, file, entry, "ps_5_0", macros, dxbc, err)) {
                return false;
            }
            if (mtDevice) {
                if (FAILED(device->CreatePixelShader(dxbc.data(), dxbc.size(), nullptr, dstPs.ReleaseAndGetAddressOf()))) {
                    SetError(err, std::string("CreatePixelShader failed for ") + entry);
                    return false;
                }
            } else {
                dstDxbc = std::move(dxbc);
            }
            return true;
        };

        auto appendErr = [&](const std::string& e) {
            if (outError && !e.empty()) {
                if (!outError->empty()) {
                    *outError += "; ";
                }
                *outError += e;
            }
        };

        if (wantDag) {
            std::string err;
            if (compileCs(L"NaniteShadowDagCS.hlsl", "CSShadowDagInstanceCull", nullptr, out->csDagInstCull, out->dagDxbc[0], &err) &&
                compileCs(L"NaniteShadowDagCS.hlsl", "CSShadowDagBuildGroupArgs", nullptr, out->csDagBuildGroupArgs, out->dagDxbc[1], &err) &&
                compileCs(L"NaniteShadowDagCS.hlsl", "CSShadowDagGroupClusterCull", nullptr, out->csDagGroupClusterCull, out->dagDxbc[2], &err) &&
                compileCs(L"NaniteShadowDagCS.hlsl", "CSShadowDagPrefixAndArgs", nullptr, out->csDagPrefixArgs, out->dagDxbc[3], &err) &&
                compileCs(L"NaniteShadowDagCS.hlsl", "CSShadowDagCoarseFallback", nullptr, out->csDagCoarseFallback, out->dagDxbc[4], &err) &&
                compileCs(L"NaniteShadowDagCS.hlsl", "CSShadowDagFinalizeRetry", nullptr, out->csDagFinalizeRetry, out->dagDxbc[5], &err) &&
                compileCs(L"NaniteShadowDagCS.hlsl", "CSShadowDagEmitIndices", nullptr, out->csDagEmitIndices, out->dagDxbc[6], &err) &&
                compileVs(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", depthOnly, out->vsDagDepth, out->dagDxbc[7], &err) &&
                compileVs(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", alphaTest, out->vsDagAlpha, out->dagDxbc[8], &err) &&
                compileVs(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", pbDepthOnly, out->vsDagParabolicDepth, out->dagDxbc[9], &err) &&
                compileVs(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", pbAlphaTest, out->vsDagParabolicAlpha, out->dagDxbc[10], &err) &&
                compilePs(L"NaniteShadowDagDraw.hlsl", "PSShadowDagAlphaTest", alphaTest, out->psDagAlpha, out->dagDxbc[11], &err)) {
                out->hasDag = true;
            } else {
                appendErr(err);
            }
        }
        if (wantSw) {
            std::string err;
            if (compileCs(L"NaniteShadowSwRasterCS.hlsl", "CSShadowSwRaster", nullptr, out->csSwRaster, out->swDxbc[0], &err) &&
                compileVs(L"NaniteShadowSwRasterCS.hlsl", "VSShadowSwCopyTiles", swCopy, out->vsSwCopyTiles, out->swDxbc[1], &err) &&
                compilePs(L"NaniteShadowSwRasterCS.hlsl", "PSShadowSwDepthCopy", swCopy, out->psSwDepthCopy, out->swDxbc[2], &err)) {
                out->hasSw = true;
            } else {
                appendErr(err);
            }
        }
        if (wantVsm) {
            std::string err;
            if (compileVs(L"NaniteShadowVsm.hlsl", "VSShadowVsmFullscreen", nullptr, out->vsVsmFullscreen, out->vsmDxbc[0], &err) &&
                compileVs(L"NaniteShadowVsm.hlsl", "VSShadowVsmClearPages", nullptr, out->vsVsmClearPages, out->vsmDxbc[1], &err) &&
                compilePs(L"NaniteShadowVsm.hlsl", "PSShadowVsmShift", nullptr, out->psVsmShift, out->vsmDxbc[2], &err) &&
                compilePs(L"NaniteShadowVsm.hlsl", "PSShadowVsmComposite", nullptr, out->psVsmComposite, out->vsmDxbc[3], &err)) {
                out->hasVsm = true;
            } else {
                appendErr(err);
            }
        }
        if (wantMv) {
            std::string err;
            if (compileCs(L"NaniteShadowMultiViewCS.hlsl", "CSMultiViewInstanceCull", nullptr, out->csMvInstCull, out->mvDxbc[0], &err) &&
                compileCs(L"NaniteShadowMultiViewCS.hlsl", "CSMultiViewBuildGroupArgs", nullptr, out->csMvBuildGroupArgs, out->mvDxbc[1], &err) &&
                compileCs(L"NaniteShadowMultiViewCS.hlsl", "CSMultiViewGroupClusterCull", nullptr, out->csMvGroupClusterCull, out->mvDxbc[2], &err) &&
                compileCs(L"NaniteShadowMultiViewCS.hlsl", "CSMultiViewPrefixAndArgs", nullptr, out->csMvPrefixArgs, out->mvDxbc[3], &err) &&
                compileCs(L"NaniteShadowMultiViewCS.hlsl", "CSMultiViewCoarseFallback", nullptr, out->csMvCoarseFallback, out->mvDxbc[4], &err) &&
                compileCs(L"NaniteShadowMultiViewCS.hlsl", "CSMultiViewFinalizeRetry", nullptr, out->csMvFinalizeRetry, out->mvDxbc[5], &err) &&
                compileCs(L"NaniteShadowMultiViewCS.hlsl", "CSMultiViewEmitIndices", nullptr, out->csMvEmitIndices, out->mvDxbc[6], &err)) {
                out->hasMv = true;
            } else {
                appendErr(err);
            }
        }
        return out;
    }

    bool ShadowCascadeBatcher::InstallPreparedShadowShaders(PreparedShadowShaders& prepared, std::string* outError)
    {
        if (!m_initialized || !m_device) {
            SetError(outError, "ShadowCascadeBatcher::InstallPreparedShadowShaders called before Initialize.");
            return false;
        }
        ID3D11Device* dev = m_device.Get();
        auto installCs = [&](ComPtr<ID3D11ComputeShader>& src, const std::vector<std::uint8_t>& dxbc,
                             ComPtr<ID3D11ComputeShader>& dst) -> bool {
            if (src) {
                dst = std::move(src);
                return true;
            }
            return !dxbc.empty() && SUCCEEDED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };
        auto installVs = [&](ComPtr<ID3D11VertexShader>& src, const std::vector<std::uint8_t>& dxbc,
                             ComPtr<ID3D11VertexShader>& dst) -> bool {
            if (src) {
                dst = std::move(src);
                return true;
            }
            return !dxbc.empty() && SUCCEEDED(dev->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };
        auto installPs = [&](ComPtr<ID3D11PixelShader>& src, const std::vector<std::uint8_t>& dxbc,
                             ComPtr<ID3D11PixelShader>& dst) -> bool {
            if (src) {
                dst = std::move(src);
                return true;
            }
            return !dxbc.empty() && SUCCEEDED(dev->CreatePixelShader(dxbc.data(), dxbc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };

        bool ok = true;
        if (prepared.hasDag && !m_dagShadersCompiled) {
            ComPtr<ID3D11ComputeShader> c0, c1, c2, c3, c4, c5, c6;
            ComPtr<ID3D11VertexShader> v0, v1, v2, v3;
            ComPtr<ID3D11PixelShader> p0;
            if (installCs(prepared.csDagInstCull, prepared.dagDxbc[0], c0) &&
                installCs(prepared.csDagBuildGroupArgs, prepared.dagDxbc[1], c1) &&
                installCs(prepared.csDagGroupClusterCull, prepared.dagDxbc[2], c2) &&
                installCs(prepared.csDagPrefixArgs, prepared.dagDxbc[3], c3) &&
                installCs(prepared.csDagCoarseFallback, prepared.dagDxbc[4], c4) &&
                installCs(prepared.csDagFinalizeRetry, prepared.dagDxbc[5], c5) &&
                installCs(prepared.csDagEmitIndices, prepared.dagDxbc[6], c6) &&
                installVs(prepared.vsDagDepth, prepared.dagDxbc[7], v0) &&
                installVs(prepared.vsDagAlpha, prepared.dagDxbc[8], v1) &&
                installVs(prepared.vsDagParabolicDepth, prepared.dagDxbc[9], v2) &&
                installVs(prepared.vsDagParabolicAlpha, prepared.dagDxbc[10], v3) &&
                installPs(prepared.psDagAlpha, prepared.dagDxbc[11], p0) &&
                EnsureDagStaticBuffers(outError)) {
                m_csDagInstCull = std::move(c0);
                m_csDagBuildGroupArgs = std::move(c1);
                m_csDagGroupClusterCull = std::move(c2);
                m_csDagPrefixArgs = std::move(c3);
                m_csDagCoarseFallback = std::move(c4);
                m_csDagFinalizeRetry = std::move(c5);
                m_csDagEmitIndices = std::move(c6);
                m_vsDagDepth = std::move(v0);
                m_vsDagAlpha = std::move(v1);
                m_vsDagParabolicDepth = std::move(v2);
                m_vsDagParabolicAlpha = std::move(v3);
                m_psDagAlpha = std::move(p0);
                m_dagShadersCompiled = true;
            } else {
                ok = false;
            }
        }
        if (prepared.hasSw && !m_swShadersCompiled) {
            ComPtr<ID3D11ComputeShader> c0;
            ComPtr<ID3D11VertexShader> v0;
            ComPtr<ID3D11PixelShader> p0;
            if (installCs(prepared.csSwRaster, prepared.swDxbc[0], c0) &&
                installVs(prepared.vsSwCopyTiles, prepared.swDxbc[1], v0) &&
                installPs(prepared.psSwDepthCopy, prepared.swDxbc[2], p0) &&
                EnsureM2CommonStates()) {
                m_csSwRaster = std::move(c0);
                m_vsSwCopyTiles = std::move(v0);
                m_psSwDepthCopy = std::move(p0);
                m_swShadersCompiled = true;
            } else {
                ok = false;
            }
        }
        if (prepared.hasVsm && !m_vsmShadersCompiled) {
            ComPtr<ID3D11VertexShader> v0, v1;
            ComPtr<ID3D11PixelShader> p0, p1;
            if (installVs(prepared.vsVsmFullscreen, prepared.vsmDxbc[0], v0) &&
                installVs(prepared.vsVsmClearPages, prepared.vsmDxbc[1], v1) &&
                installPs(prepared.psVsmShift, prepared.vsmDxbc[2], p0) &&
                installPs(prepared.psVsmComposite, prepared.vsmDxbc[3], p1) &&
                (m_vsmCB || SUCCEEDED(CreateConstantBuffer(dev, sizeof(ShadowVsmCB), nullptr, true, m_vsmCB))) &&
                EnsureM2CommonStates()) {
                m_vsVsmFullscreen = std::move(v0);
                m_vsVsmClearPages = std::move(v1);
                m_psVsmShift = std::move(p0);
                m_psVsmComposite = std::move(p1);
                m_vsmShadersCompiled = true;
                RecomputeAuxBytes();
            } else {
                ok = false;
            }
        }
        if (prepared.hasMv && !m_mvShadersCompiled) {
            ComPtr<ID3D11ComputeShader> c0, c1, c2, c3, c4, c5, c6;
            if (installCs(prepared.csMvInstCull, prepared.mvDxbc[0], c0) &&
                installCs(prepared.csMvBuildGroupArgs, prepared.mvDxbc[1], c1) &&
                installCs(prepared.csMvGroupClusterCull, prepared.mvDxbc[2], c2) &&
                installCs(prepared.csMvPrefixArgs, prepared.mvDxbc[3], c3) &&
                installCs(prepared.csMvCoarseFallback, prepared.mvDxbc[4], c4) &&
                installCs(prepared.csMvFinalizeRetry, prepared.mvDxbc[5], c5) &&
                installCs(prepared.csMvEmitIndices, prepared.mvDxbc[6], c6) &&
                EnsureMultiViewStaticBuffers(outError)) {
                m_csMvInstCull = std::move(c0);
                m_csMvBuildGroupArgs = std::move(c1);
                m_csMvGroupClusterCull = std::move(c2);
                m_csMvPrefixArgs = std::move(c3);
                m_csMvCoarseFallback = std::move(c4);
                m_csMvFinalizeRetry = std::move(c5);
                m_csMvEmitIndices = std::move(c6);
                m_mvShadersCompiled = true;
                RecomputeAuxBytes();
            } else {
                ok = false;
            }
        }
        return ok;
    }

    void ShadowCascadeBatcher::RecomputeAuxBytes() noexcept
    {
        std::uint64_t m2 = 0u;
        if (m_swDepthTex) {
            m2 += static_cast<std::uint64_t>(m_swDepthW) * m_swDepthH * 4u;
        }
        if (m_dagSwSurvivors) {
            m2 += static_cast<std::uint64_t>(m_dagSwSurvivorCapacity) * 16u;
        }
        for (const VsmQuadTarget& q : m_vsmQuads) {
            if (q.tex) {
                m2 += static_cast<std::uint64_t>(q.width) * q.height * 4u;
            }
        }
        for (const VsmQuadTarget& sc : m_vsmScratches) {
            if (sc.tex) {
                m2 += static_cast<std::uint64_t>(sc.width) * sc.height * 4u;
            }
        }
        if (m_vsmCB) {
            m2 += sizeof(ShadowVsmCB);
        }
        std::uint64_t m3 = 0u;
        if (m_mvCB) {
            m3 += sizeof(ShadowMultiViewCB);
        }
        if (m_mvWpoCB) {
            m3 += sizeof(ShadowMultiViewWpoCB);
        }
        if (m_dagWpoCascadeCB) {
            m2 += sizeof(ShadowDagCascadeWpoCB);
        }
        if (m_mvCounters) {
            m3 += kMvCounterBytes;
        }
        if (m_mvArgs) {
            m3 += kMvArgsBytes;
        }
        m_m2Bytes = m2;
        m_m3Bytes = m3;
        m_gpuBytes = m_staticBytes + m_sceneBytes + m_m2Bytes + m_m3Bytes;
    }

    bool ShadowCascadeBatcher::EnsureDagStaticBuffers(std::string* outError)
    {
        if (m_dagCascadeCB && m_dagCounters && m_dagCountersSrv && m_dagCountersUav && m_dagArgs && m_dagArgsUav) {
            return true;
        }
        ID3D11Device* dev = m_device.Get();
        HRESULT hr = CreateConstantBuffer(dev, sizeof(ShadowDagCascadeCB), nullptr, true, m_dagCascadeCB);
        if (SUCCEEDED(hr)) {
            hr = CreateRawUavBuffer(dev, kDagCounterBytes, 0u, m_dagCounters, m_dagCountersUav, D3D11_BIND_SHADER_RESOURCE);
        }
        if (SUCCEEDED(hr)) {
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = DXGI_FORMAT_R32_TYPELESS;
            sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
            sd.BufferEx.FirstElement = 0;
            sd.BufferEx.NumElements = kDagCounterBytes / 4u;
            sd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
            hr = dev->CreateShaderResourceView(m_dagCounters.Get(), &sd, m_dagCountersSrv.ReleaseAndGetAddressOf());
        }
        if (SUCCEEDED(hr)) {
            hr = CreateRawUavBuffer(dev, kDagArgsBytes, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, m_dagArgs, m_dagArgsUav);
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create DAG shadow static buffers: " + HrToString(hr));
            return false;
        }
        m_staticBytes += sizeof(ShadowDagCascadeCB) + kDagCounterBytes + kDagArgsBytes;
        RecomputeAuxBytes();
        return true;
    }

    bool ShadowCascadeBatcher::EnsureM2CommonStates()
    {
        ID3D11Device* dev = m_device.Get();
        auto makeDss = [&](D3D11_COMPARISON_FUNC func, ComPtr<ID3D11DepthStencilState>& dst) -> HRESULT {
            D3D11_DEPTH_STENCIL_DESC dd{};
            dd.DepthEnable = TRUE;
            dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
            dd.DepthFunc = func;
            dd.StencilEnable = FALSE;
            dd.StencilReadMask = D3D11_DEFAULT_STENCIL_READ_MASK;
            dd.StencilWriteMask = D3D11_DEFAULT_STENCIL_WRITE_MASK;
            dd.FrontFace = { D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_COMPARISON_ALWAYS };
            dd.BackFace = dd.FrontFace;
            return dev->CreateDepthStencilState(&dd, dst.ReleaseAndGetAddressOf());
        };
        if ((!m_dssLess && FAILED(makeDss(D3D11_COMPARISON_LESS, m_dssLess))) ||
            (!m_dssGreater && FAILED(makeDss(D3D11_COMPARISON_GREATER, m_dssGreater))) ||
            (!m_dssAlways && FAILED(makeDss(D3D11_COMPARISON_ALWAYS, m_dssAlways)))) {
            return false;
        }
        if (!m_rsFullscreenScissor) {
            D3D11_RASTERIZER_DESC rd{};
            rd.FillMode = D3D11_FILL_SOLID;
            rd.CullMode = D3D11_CULL_NONE;
            rd.DepthClipEnable = FALSE;
            rd.ScissorEnable = TRUE;
            if (FAILED(dev->CreateRasterizerState(&rd, m_rsFullscreenScissor.ReleaseAndGetAddressOf()))) {
                return false;
            }
        }
        return true;
    }

    bool ShadowCascadeBatcher::PrecompileDagShaderBlobs(const std::filesystem::path& shaderDir, std::string* outError,
        bool includeM2)
    {
        if (shaderDir.empty()) {
            SetError(outError, "ShadowCascadeBatcher::PrecompileDagShaderBlobs: empty shaderDir.");
            return false;
        }
        const D3D_SHADER_MACRO depthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO alphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbDepthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbAlphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO swCopy[] = { { "SHADOW_SW_COPY", "1" }, { nullptr, nullptr } };
        std::vector<std::uint8_t> dxbc;
        auto pre = [&](const wchar_t* file, const char* entry, const char* target, const D3D_SHADER_MACRO* macros) {
            return D3D11NaniteRenderer::CompileCachedShaderFile(shaderDir, file, entry, target, macros, dxbc, outError);
        };
        const bool m1Ok =
               pre(L"NaniteShadowDagCS.hlsl", "CSShadowDagInstanceCull", "cs_5_0", nullptr) &&
               pre(L"NaniteShadowDagCS.hlsl", "CSShadowDagBuildGroupArgs", "cs_5_0", nullptr) &&
               pre(L"NaniteShadowDagCS.hlsl", "CSShadowDagGroupClusterCull", "cs_5_0", nullptr) &&
               pre(L"NaniteShadowDagCS.hlsl", "CSShadowDagPrefixAndArgs", "cs_5_0", nullptr) &&
               pre(L"NaniteShadowDagCS.hlsl", "CSShadowDagCoarseFallback", "cs_5_0", nullptr) &&
               pre(L"NaniteShadowDagCS.hlsl", "CSShadowDagFinalizeRetry", "cs_5_0", nullptr) &&
               pre(L"NaniteShadowDagCS.hlsl", "CSShadowDagEmitIndices", "cs_5_0", nullptr) &&
               pre(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", depthOnly) &&
               pre(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", alphaTest) &&
               pre(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", pbDepthOnly) &&
               pre(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", pbAlphaTest) &&
               pre(L"NaniteShadowDagDraw.hlsl", "PSShadowDagAlphaTest", "ps_5_0", alphaTest);
        if (!m1Ok || !includeM2) {
            return m1Ok;
        }
        // Best-effort M2 precompile: never fail M1 prewarm if optional M2 shaders are absent.
        std::string m2Err;
        auto preM2 = [&](const wchar_t* file, const char* entry, const char* target, const D3D_SHADER_MACRO* macros) {
            return D3D11NaniteRenderer::CompileCachedShaderFile(shaderDir, file, entry, target, macros, dxbc, &m2Err);
        };
        (void)(preM2(L"NaniteShadowSwRasterCS.hlsl", "CSShadowSwRaster", "cs_5_0", nullptr) &&
               preM2(L"NaniteShadowSwRasterCS.hlsl", "VSShadowSwCopyTiles", "vs_5_0", swCopy) &&
               preM2(L"NaniteShadowSwRasterCS.hlsl", "PSShadowSwDepthCopy", "ps_5_0", swCopy) &&
               preM2(L"NaniteShadowVsm.hlsl", "VSShadowVsmFullscreen", "vs_5_0", nullptr) &&
               preM2(L"NaniteShadowVsm.hlsl", "VSShadowVsmClearPages", "vs_5_0", nullptr) &&
               preM2(L"NaniteShadowVsm.hlsl", "PSShadowVsmShift", "ps_5_0", nullptr) &&
               preM2(L"NaniteShadowVsm.hlsl", "PSShadowVsmComposite", "ps_5_0", nullptr));
        return true;
    }

    bool ShadowCascadeBatcher::EnsureDagShaders(std::string* outError)
    {
        if (m_dagShadersCompiled) {
            return true;
        }
        if (!m_initialized || !m_device || m_shaderDir.empty()) {
            SetError(outError, "ShadowCascadeBatcher::EnsureDagShaders called before Initialize.");
            return false;
        }
        if (!m_allowSyncM2M3Compile) {
            SetError(outError, "ShadowCascadeBatcher::EnsureDagShaders: synchronous render-thread compile disabled.");
            return false;
        }
        std::vector<std::uint8_t> dxbc;
        auto compile = [&](const wchar_t* file, const char* entry, const char* target, const D3D_SHADER_MACRO* macros) -> bool {
            return D3D11NaniteRenderer::CompileCachedShaderFile(m_shaderDir, file, entry, target, macros, dxbc, outError);
        };

        const D3D_SHADER_MACRO depthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO alphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "0" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbDepthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbAlphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "1" }, { nullptr, nullptr } };

        if (!compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagInstanceCull", "cs_5_0", nullptr) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csDagInstCull.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagBuildGroupArgs", "cs_5_0", nullptr) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csDagBuildGroupArgs.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagGroupClusterCull", "cs_5_0", nullptr) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csDagGroupClusterCull.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagPrefixAndArgs", "cs_5_0", nullptr) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csDagPrefixArgs.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagCoarseFallback", "cs_5_0", nullptr) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csDagCoarseFallback.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagFinalizeRetry", "cs_5_0", nullptr) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csDagFinalizeRetry.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagEmitIndices", "cs_5_0", nullptr) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csDagEmitIndices.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", depthOnly) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsDagDepth.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", alphaTest) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsDagAlpha.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", pbDepthOnly) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsDagParabolicDepth.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", pbAlphaTest) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsDagParabolicAlpha.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "PSShadowDagAlphaTest", "ps_5_0", alphaTest) ||
            FAILED(m_device->CreatePixelShader(dxbc.data(), dxbc.size(), nullptr, m_psDagAlpha.ReleaseAndGetAddressOf()))) {
            if (outError && outError->empty()) {
                SetError(outError, "CreateShader failed for NaniteShadowDag shaders.");
            }
            return false;
        }

        if (!EnsureDagStaticBuffers(outError)) {
            return false;
        }
        m_dagShadersCompiled = true;
        return true;
    }

    bool ShadowCascadeBatcher::EnsureDagWpoShaders(std::string* outError)
    {
        if (m_dagWpoShadersCompiled) {
            return true;
        }
        if (m_dagWpoShadersFailed) {
            return false;
        }
        if (!m_initialized || !m_device || m_shaderDir.empty()) {
            SetError(outError, "ShadowCascadeBatcher::EnsureDagWpoShaders called before Initialize.");
            return false;
        }
        if (!m_allowSyncM2M3Compile) {
            SetError(outError, "ShadowCascadeBatcher::EnsureDagWpoShaders: synchronous render-thread compile disabled.");
            return false;
        }
        std::vector<std::uint8_t> dxbc;
        auto compile = [&](const wchar_t* file, const char* entry, const char* target, const D3D_SHADER_MACRO* macros) -> bool {
            return D3D11NaniteRenderer::CompileCachedShaderFile(m_shaderDir, file, entry, target, macros, dxbc, outError);
        };
        const D3D_SHADER_MACRO csWpo[] = { { "NANITE_SHADOW_WPO", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO depthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "0" }, { "NANITE_SHADOW_WPO", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO alphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "0" }, { "NANITE_SHADOW_WPO", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbDepthOnly[] = { { "SHADOW_ALPHA_TEST", "0" }, { "SHADOW_PARABOLOID", "1" }, { "NANITE_SHADOW_WPO", "1" }, { nullptr, nullptr } };
        const D3D_SHADER_MACRO pbAlphaTest[] = { { "SHADOW_ALPHA_TEST", "1" }, { "SHADOW_PARABOLOID", "1" }, { "NANITE_SHADOW_WPO", "1" }, { nullptr, nullptr } };

        ComPtr<ID3D11ComputeShader> c0, c1, c2;
        ComPtr<ID3D11VertexShader> v0, v1, v2, v3;
        ComPtr<ID3D11Buffer> wpoCb;
        if (!compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagInstanceCull", "cs_5_0", csWpo) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c0.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagGroupClusterCull", "cs_5_0", csWpo) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c1.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagCS.hlsl", "CSShadowDagCoarseFallback", "cs_5_0", csWpo) ||
            FAILED(m_device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c2.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", depthOnly) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, v0.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", alphaTest) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, v1.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", pbDepthOnly) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, v2.ReleaseAndGetAddressOf())) ||
            !compile(L"NaniteShadowDagDraw.hlsl", "VSShadowDagMain", "vs_5_0", pbAlphaTest) ||
            FAILED(m_device->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, v3.ReleaseAndGetAddressOf())) ||
            FAILED(CreateConstantBuffer(m_device.Get(), sizeof(ShadowDagCascadeWpoCB), nullptr, true, wpoCb))) {
            m_dagWpoShadersFailed = true;
            return false;
        }
        m_csDagInstCullWpo = std::move(c0);
        m_csDagGroupClusterCullWpo = std::move(c1);
        m_csDagCoarseFallbackWpo = std::move(c2);
        m_vsDagDepthWpo = std::move(v0);
        m_vsDagAlphaWpo = std::move(v1);
        m_vsDagParabolicDepthWpo = std::move(v2);
        m_vsDagParabolicAlphaWpo = std::move(v3);
        m_dagWpoCascadeCB = std::move(wpoCb);
        m_dagWpoShadersCompiled = true;
        RecomputeAuxBytes();
        return true;
    }

    bool ShadowCascadeBatcher::PrewarmM2Shaders(bool swRaster, bool vsmCache, std::string* outError)
    {
        if (!m_initialized || !m_device || m_shaderDir.empty()) {
            return false;
        }
        bool ok = true;
        if (swRaster) {
            ok = EnsureSwRasterResources(0u, 0u, outError) && ok;
        }
        if (vsmCache) {
            ok = EnsureVsmResources(kMaxShadowCascades, 0u, 0u, outError) && ok;
        }
        return ok;
    }

    bool ShadowCascadeBatcher::EnsureSwRasterResources(std::uint32_t quadW, std::uint32_t quadH, std::string* outError)
    {
        if (!m_initialized || !m_device || m_shaderDir.empty()) {
            return false;
        }
        ID3D11Device* dev = m_device.Get();
        if (!m_swShadersCompiled) {
            if (!m_allowSyncM2M3Compile) {
                return false;
            }
            std::vector<std::uint8_t> dxbc;
            const D3D_SHADER_MACRO swCopy[] = { { "SHADOW_SW_COPY", "1" }, { nullptr, nullptr } };
            auto compile = [&](const wchar_t* file, const char* entry, const char* target, const D3D_SHADER_MACRO* macros) -> bool {
                return D3D11NaniteRenderer::CompileCachedShaderFile(m_shaderDir, file, entry, target, macros, dxbc, outError);
            };
            if (!compile(L"NaniteShadowSwRasterCS.hlsl", "CSShadowSwRaster", "cs_5_0", nullptr) ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, m_csSwRaster.ReleaseAndGetAddressOf())) ||
                !compile(L"NaniteShadowSwRasterCS.hlsl", "VSShadowSwCopyTiles", "vs_5_0", swCopy) ||
                FAILED(dev->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsSwCopyTiles.ReleaseAndGetAddressOf())) ||
                !compile(L"NaniteShadowSwRasterCS.hlsl", "PSShadowSwDepthCopy", "ps_5_0", swCopy) ||
                FAILED(dev->CreatePixelShader(dxbc.data(), dxbc.size(), nullptr, m_psSwDepthCopy.ReleaseAndGetAddressOf())) ||
                !EnsureM2CommonStates()) {
                return false;
            }
            m_swShadersCompiled = true;
        }
        if (quadW == 0u || quadH == 0u) {
            return true; // shader-only prewarm
        }
        if (!m_swDepthTex || m_swDepthW != quadW || m_swDepthH != quadH) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = quadW;
            td.Height = quadH;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_R32_UINT;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            ComPtr<ID3D11Texture2D> tex;
            ComPtr<ID3D11UnorderedAccessView> uav;
            if (FAILED(dev->CreateTexture2D(&td, nullptr, tex.GetAddressOf())) ||
                FAILED(dev->CreateUnorderedAccessView(tex.Get(), nullptr, uav.GetAddressOf()))) {
                return false;
            }
            m_swDepthTex = std::move(tex);
            m_swDepthUav = std::move(uav);
            m_swDepthW = quadW;
            m_swDepthH = quadH;
            m_swDepthClean = false;
        }
        const std::uint32_t reqSwCap = std::clamp<std::uint32_t>(m_dagSurvivorCapacity, 4096u, 262144u);
        if (!m_dagSwSurvivors || m_dagSwSurvivorCapacity < reqSwCap) {
            ComPtr<ID3D11Buffer> buf;
            ComPtr<ID3D11ShaderResourceView> srv;
            ComPtr<ID3D11UnorderedAccessView> uav;
            if (FAILED(CreateStructured(dev, 16u, reqSwCap, nullptr, true, buf, srv, &uav))) {
                return false;
            }
            m_dagSwSurvivors = std::move(buf);
            m_dagSwSurvivorsSrv = std::move(srv);
            m_dagSwSurvivorsUav = std::move(uav);
            m_dagSwSurvivorCapacity = reqSwCap;
        }
        RecomputeAuxBytes();
        return true;
    }

    bool ShadowCascadeBatcher::EnsureVsmResources(std::uint32_t cascadeIndex,
        std::uint32_t quadW, std::uint32_t quadH, std::string* outError)
    {
        if (!m_initialized || !m_device || m_shaderDir.empty()) {
            return false;
        }
        ID3D11Device* dev = m_device.Get();
        if (!m_vsmShadersCompiled) {
            if (!m_allowSyncM2M3Compile) {
                return false;
            }
            std::vector<std::uint8_t> dxbc;
            auto compile = [&](const wchar_t* file, const char* entry, const char* target) -> bool {
                return D3D11NaniteRenderer::CompileCachedShaderFile(m_shaderDir, file, entry, target, nullptr, dxbc, outError);
            };
            if (!compile(L"NaniteShadowVsm.hlsl", "VSShadowVsmFullscreen", "vs_5_0") ||
                FAILED(dev->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsVsmFullscreen.ReleaseAndGetAddressOf())) ||
                !compile(L"NaniteShadowVsm.hlsl", "VSShadowVsmClearPages", "vs_5_0") ||
                FAILED(dev->CreateVertexShader(dxbc.data(), dxbc.size(), nullptr, m_vsVsmClearPages.ReleaseAndGetAddressOf())) ||
                !compile(L"NaniteShadowVsm.hlsl", "PSShadowVsmShift", "ps_5_0") ||
                FAILED(dev->CreatePixelShader(dxbc.data(), dxbc.size(), nullptr, m_psVsmShift.ReleaseAndGetAddressOf())) ||
                !compile(L"NaniteShadowVsm.hlsl", "PSShadowVsmComposite", "ps_5_0") ||
                FAILED(dev->CreatePixelShader(dxbc.data(), dxbc.size(), nullptr, m_psVsmComposite.ReleaseAndGetAddressOf())) ||
                FAILED(CreateConstantBuffer(dev, sizeof(ShadowVsmCB), nullptr, true, m_vsmCB)) ||
                !EnsureM2CommonStates()) {
                return false;
            }
            m_vsmShadersCompiled = true;
            RecomputeAuxBytes();
        }
        if (cascadeIndex >= kMaxShadowCascades || quadW == 0u || quadH == 0u) {
            return true; // shader-only prewarm
        }
        VsmQuadTarget& qt = m_vsmQuads[cascadeIndex];
        if (!qt.tex || qt.width != quadW || qt.height != quadH) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = quadW;
            td.Height = quadH;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_R32_TYPELESS;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
            ComPtr<ID3D11Texture2D> tex;
            ComPtr<ID3D11DepthStencilView> dsv;
            ComPtr<ID3D11ShaderResourceView> srv;
            D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
            dd.Format = DXGI_FORMAT_D32_FLOAT;
            dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = DXGI_FORMAT_R32_FLOAT;
            sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MipLevels = 1;
            if (FAILED(dev->CreateTexture2D(&td, nullptr, tex.GetAddressOf())) ||
                FAILED(dev->CreateDepthStencilView(tex.Get(), &dd, dsv.GetAddressOf())) ||
                FAILED(dev->CreateShaderResourceView(tex.Get(), &sd, srv.GetAddressOf()))) {
                return false;
            }
            qt.tex = std::move(tex);
            qt.dsv = std::move(dsv);
            qt.srv = std::move(srv);
            qt.width = quadW;
            qt.height = quadH;
            m_vsmStates[cascadeIndex].valid = false;
            m_vsmStates[cascadeIndex].pendingDirtyMask.fill(0u);
        }
        RecomputeAuxBytes();
        return true;
    }

    ShadowCascadeBatcher::VsmQuadTarget* ShadowCascadeBatcher::EnsureVsmScratch(
        std::uint32_t quadW, std::uint32_t quadH)
    {
        if (!m_device || quadW == 0u || quadH == 0u) {
            return nullptr;
        }
        if (m_forceVsmScratchFailure) {
            return nullptr;
        }
        for (VsmQuadTarget& sc : m_vsmScratches) {
            if (sc.tex && sc.width == quadW && sc.height == quadH) {
                return &sc;
            }
        }
        VsmQuadTarget* dst = nullptr;
        for (VsmQuadTarget& sc : m_vsmScratches) {
            if (!sc.tex) {
                dst = &sc;
                break;
            }
        }
        if (!dst) {
            dst = &m_vsmScratches[m_vsmScratchEvict & 1u];
            m_vsmScratchEvict ^= 1u;
        }
        ID3D11Device* dev = m_device.Get();
        D3D11_TEXTURE2D_DESC td{};
        td.Width = quadW;
        td.Height = quadH;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R32_TYPELESS;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11DepthStencilView> dsv;
        ComPtr<ID3D11ShaderResourceView> srv;
        D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
        dd.Format = DXGI_FORMAT_D32_FLOAT;
        dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R32_FLOAT;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sd.Texture2D.MipLevels = 1;
        if (FAILED(dev->CreateTexture2D(&td, nullptr, tex.GetAddressOf())) ||
            FAILED(dev->CreateDepthStencilView(tex.Get(), &dd, dsv.GetAddressOf())) ||
            FAILED(dev->CreateShaderResourceView(tex.Get(), &sd, srv.GetAddressOf()))) {
            return nullptr;
        }
        dst->tex = std::move(tex);
        dst->dsv = std::move(dsv);
        dst->srv = std::move(srv);
        dst->width = quadW;
        dst->height = quadH;
        RecomputeAuxBytes();
        return dst;
    }

    template <class AssetAccessor>
    static PreparedDagScenePtr PrepareDagSceneCpuImpl(std::size_t assetCount, AssetAccessor&& getAsset,
        std::span<const std::vector<std::uint32_t>> assetDiffuseSlices,
        std::span<const ShadowDagInstanceData> instances, std::string* outError,
        const std::atomic<std::uint64_t>* cancelGen, std::uint64_t expectedGen)
    {
        if (instances.empty()) {
            return PreparedDagScenePtr(new PreparedDagScene());
        }
        if (assetCount == 0u) {
            SetError(outError, "ShadowCascadeBatcher::PrepareDagSceneCpu: instances supplied with no assets.");
            return nullptr;
        }
        for (const auto& src : instances) {
            if (src.assetIndex >= assetCount) {
                SetError(outError, "ShadowCascadeBatcher::PrepareDagSceneCpu: instance references out-of-range asset.");
                return nullptr;
            }
        }

        // Single O(N) pre-pass to compute exact totals so every vector reserves ONCE (avoiding O(N^2) MSVC reserve).
        std::size_t totalMaterials = 0u;
        std::size_t totalVertices = 0u;
        std::size_t totalPackedTris = 0u;
        std::size_t totalClusters = 0u;
        std::size_t totalGroups = 0u;
        std::size_t totalLevels = 0u;
        for (std::size_t ai = 0; ai < assetCount; ++ai) {
            if (cancelGen && cancelGen->load(std::memory_order_relaxed) != expectedGen) {
                return nullptr;
            }
            const SnanAsset& a = getAsset(ai);
            totalMaterials += std::max<std::size_t>(a.materials.size(), 1u);
            totalVertices += a.vertices.size();
            totalPackedTris += a.packedTriangles.size();
            totalClusters += a.clusters.size();
            totalGroups += a.groups.size();
            std::uint32_t maxDepth = 0u;
            for (const auto& g : a.groups) {
                maxDepth = std::max(maxDepth, g.depth & 0x1FFFFFFFu);
            }
            totalLevels += a.groups.empty() ? 0u : static_cast<std::size_t>(std::min(maxDepth + 1u, 32u));
        }

        PreparedDagScenePtr out(new PreparedDagScene());
        auto& assetsGpu = out->assetsGpu;
        auto& levelsGpu = out->levelsGpu;
        auto& sortedGroupsGpu = out->sortedGroupsGpu;
        auto& groupsGpu = out->groupsGpu;
        auto& clustersGpu = out->clustersGpu;
        auto& materialsGpu = out->materialsGpu;
        auto& verticesGpu = out->verticesGpu;
        auto& packedTrisGpu = out->packedTrisGpu;

        assetsGpu.reserve(assetCount);
        levelsGpu.reserve(totalLevels);
        sortedGroupsGpu.reserve(totalGroups);
        groupsGpu.reserve(totalGroups);
        clustersGpu.reserve(totalClusters);
        materialsGpu.reserve(totalMaterials);
        verticesGpu.reserve(totalVertices);
        packedTrisGpu.reserve(totalPackedTris);

        std::vector<std::uint32_t> assetLevelChunks(assetCount, 0u);
        std::vector<std::uint32_t> assetLeafClusters(assetCount, 0u);
        std::vector<std::uint32_t> assetLeafTris(assetCount, 0u);
        std::vector<std::uint8_t> assetBucketMask(assetCount, 0u);
        std::vector<std::uint8_t> isRoot;

        for (std::size_t ai = 0; ai < assetCount; ++ai) {
            if (cancelGen && cancelGen->load(std::memory_order_relaxed) != expectedGen) {
                return nullptr;
            }
            const SnanAsset& a = getAsset(ai);
            const auto gBase = static_cast<std::uint32_t>(groupsGpu.size());
            const auto cBase = static_cast<std::uint32_t>(clustersGpu.size());
            const auto vBase = static_cast<std::uint32_t>(verticesGpu.size());
            const auto tBase = static_cast<std::uint32_t>(packedTrisGpu.size());
            const auto mBase = static_cast<std::uint32_t>(materialsGpu.size());

            const std::size_t matCount = std::max<std::size_t>(a.materials.size(), 1u);
            const auto* slices = ai < assetDiffuseSlices.size() ? &assetDiffuseSlices[ai] : nullptr;
            for (std::size_t mi = 0; mi < matCount; ++mi) {
                ShadowDagMaterialGpu mg{};
                if (mi < a.materials.size()) {
                    const auto& srcM = a.materials[mi];
                    mg.flags = ((srcM.flags & kMaterialFlagAlphaTest) ? 1u : 0u) |
                               ((srcM.flags & kMaterialFlagDoubleSided) ? 2u : 0u) |
                               ((srcM.flags & kMaterialFlagAlphaBlend) ? 64u : 0u);
                    mg.diffuseSlice = (slices && mi < slices->size()) ? (*slices)[mi] : 0u;
                    mg.alphaThreshold = std::clamp(srcM.alphaThreshold, 0.0f, 1.0f);
                } else {
                    mg.alphaThreshold = 0.5f;
                }
                materialsGpu.push_back(mg);
            }

            for (const auto& sv : a.vertices) {
                ShadowDagVertexGpu dv{};
                dv.pos[0] = sv.pos[0];
                dv.pos[1] = sv.pos[1];
                dv.pos[2] = sv.pos[2];
                dv.uvHalf = sv.uvHalf;
                verticesGpu.push_back(dv);
            }
            packedTrisGpu.insert(packedTrisGpu.end(), a.packedTriangles.begin(), a.packedTriangles.end());

            isRoot.assign(a.groups.size(), 1u);
            for (const auto& c : a.clusters) {
                if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < isRoot.size()) {
                    isRoot[static_cast<std::size_t>(c.refinedGroup)] = 0u;
                }
            }

            std::uint32_t leafCl = 0u, leafTr = 0u;
            std::uint8_t bMask = 0u;
            for (SnanGpuCluster c : a.clusters) {
                c.vertexOffset += vBase;
                c.triangleOffset += tBase;
                if (c.refinedGroup >= 0) {
                    c.refinedGroup += static_cast<std::int32_t>(gBase);
                }
                c.parentGroup += gBase;
                const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
                if (c.refinedGroup < 0) {
                    ++leafCl;
                    leafTr += tc;
                }
                const std::uint32_t mi = std::min<std::uint32_t>(UnpackClusterMaterial(c.packedMeta), static_cast<std::uint32_t>(matCount - 1u));
                const auto& mat = materialsGpu[mBase + mi];
                const bool isAlpha = (mat.flags & 1u) != 0u;
                if ((mat.flags & 64u) == 0u || isAlpha) {
                    const bool isDs = ((mat.flags & 2u) != 0u) || (((c.packedMeta >> 24u) & 2u) != 0u);
                    const std::uint32_t bucket = isAlpha ? 2u : (isDs ? 1u : 0u);
                    bMask |= static_cast<std::uint8_t>(1u << bucket);
                }
                clustersGpu.push_back(c);
            }
            assetLeafClusters[ai] = std::max(leafCl, static_cast<std::uint32_t>(a.clusters.empty() ? 0u : 1u));
            assetLeafTris[ai] = leafTr;
            assetBucketMask[ai] = bMask;

            std::uint32_t maxDepth = 0u;
            for (std::size_t gi = 0; gi < a.groups.size(); ++gi) {
                SnanGpuGroup g = a.groups[gi];
                const std::uint32_t depth = g.depth & 0x1FFFFFFFu;
                g.depth = depth | (isRoot[gi] ? 0x80000000u : 0u);
                if (isRoot[gi] && g.error < 1e20f) {
                    g.error = FLT_MAX;
                }
                g.clusterOffset += cBase;
                maxDepth = std::max(maxDepth, depth);
                groupsGpu.push_back(g);
            }

            const std::uint32_t levelCount = a.groups.empty() ? 0u : std::min(maxDepth + 1u, 32u);
            ShadowDagAssetGpu ag{};
            ag.levelOffset = static_cast<std::uint32_t>(levelsGpu.size());
            ag.levelCount = levelCount;
            ag.groupOffset = gBase;
            ag.groupCount = static_cast<std::uint32_t>(a.groups.size());
            ag.clusterOffset = cBase;
            ag.clusterCount = static_cast<std::uint32_t>(a.clusters.size());
            ag.materialBase = mBase;
            ag.materialCount = static_cast<std::uint32_t>(matCount);

            std::uint32_t chunksForAsset = 0u;
            for (std::uint32_t l = 0; l < levelCount; ++l) {
                ShadowDagLevelGpu lv{};
                lv.groupListOffset = static_cast<std::uint32_t>(sortedGroupsGpu.size());
                lv.maxGroupError = 0.0f;
                lv.minRefinedError = FLT_MAX;
                for (std::size_t gi = 0; gi < a.groups.size(); ++gi) {
                    const SnanGpuGroup& g = groupsGpu[gBase + gi];
                    const std::uint32_t lvl = std::min(g.depth & 0x1FFFFFFFu, 31u);
                    if (lvl != l) {
                        continue;
                    }
                    sortedGroupsGpu.push_back(gBase + static_cast<std::uint32_t>(gi));
                    ++lv.groupCount;
                    lv.maxGroupError = std::max(lv.maxGroupError, g.error);
                    for (std::uint32_t ci = 0; ci < g.clusterCount; ++ci) {
                        const SnanGpuCluster& c = clustersGpu[g.clusterOffset + ci];
                        const float re = c.refinedGroup < 0 ? 0.0f : groupsGpu[static_cast<std::size_t>(c.refinedGroup)].error;
                        lv.minRefinedError = std::min(lv.minRefinedError, re);
                    }
                }
                if (lv.groupCount == 0u) {
                    lv.minRefinedError = 0.0f;
                }
                chunksForAsset += (lv.groupCount + 3u) >> 2u;
                levelsGpu.push_back(lv);
            }
            assetLevelChunks[ai] = chunksForAsset;

            // Tight local bounding sphere (vertices + clusters) for frustum culling fallback.
            float mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
            float mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
            for (const auto& sv : a.vertices) {
                for (int k = 0; k < 3; ++k) {
                    mn[k] = std::min(mn[k], sv.pos[k]);
                    mx[k] = std::max(mx[k], sv.pos[k]);
                }
            }
            for (const auto& c : a.clusters) {
                for (int k = 0; k < 3; ++k) {
                    mn[k] = std::min(mn[k], c.aabbMin[k]);
                    mx[k] = std::max(mx[k], c.aabbMax[k]);
                }
            }
            if (a.vertices.empty() && a.clusters.empty()) {
                mn[0] = mn[1] = mn[2] = mx[0] = mx[1] = mx[2] = 0.0f;
            }
            const float cx = 0.5f * (mn[0] + mx[0]);
            const float cy = 0.5f * (mn[1] + mx[1]);
            const float cz = 0.5f * (mn[2] + mx[2]);
            float rad = 0.0f;
            for (const auto& sv : a.vertices) {
                rad = std::max(rad, std::hypot(sv.pos[0] - cx, sv.pos[1] - cy, sv.pos[2] - cz));
            }
            for (const auto& c : a.clusters) {
                rad = std::max(rad, std::hypot(c.center[0] - cx, c.center[1] - cy, c.center[2] - cz) + c.radius);
            }
            ag.localSphere[0] = cx;
            ag.localSphere[1] = cy;
            ag.localSphere[2] = cz;
            ag.localSphere[3] = rad;

            // LOD sphere containing ALL vertices, cluster spheres, AND DAG group spheres (required for
            // conservative dMin/dMax level windowing under perspective and paraboloid lights).
            float lmn[3] = { mn[0], mn[1], mn[2] };
            float lmx[3] = { mx[0], mx[1], mx[2] };
            for (const auto& g : a.groups) {
                for (int k = 0; k < 3; ++k) {
                    lmn[k] = std::min(lmn[k], g.center[k] - g.radius);
                    lmx[k] = std::max(lmx[k], g.center[k] + g.radius);
                }
            }
            const float lcx = 0.5f * (lmn[0] + lmx[0]);
            const float lcy = 0.5f * (lmn[1] + lmx[1]);
            const float lcz = 0.5f * (lmn[2] + lmx[2]);
            float lrad = 0.0f;
            for (const auto& sv : a.vertices) {
                lrad = std::max(lrad, std::hypot(sv.pos[0] - lcx, sv.pos[1] - lcy, sv.pos[2] - lcz));
            }
            for (const auto& c : a.clusters) {
                lrad = std::max(lrad, std::hypot(c.center[0] - lcx, c.center[1] - lcy, c.center[2] - lcz) + c.radius);
            }
            for (const auto& g : a.groups) {
                lrad = std::max(lrad, std::hypot(g.center[0] - lcx, g.center[1] - lcy, g.center[2] - lcz) + g.radius);
            }
            ag.lodSphere[0] = lcx;
            ag.lodSphere[1] = lcy;
            ag.lodSphere[2] = lcz;
            ag.lodSphere[3] = lrad > 0.0f ? (lrad + 1e-3f) : 0.0f;
            assetsGpu.push_back(ag);
        }

        const auto instanceCount = static_cast<std::uint32_t>(instances.size());
        out->instanceCount = instanceCount;
        out->instGpu.resize(instanceCount);
        out->hiddenBits.assign((instanceCount + 31u) / 32u, 0u);

        for (std::uint32_t i = 0; i < instanceCount; ++i) {
            const auto& src = instances[i];
            float derivedScale = 1.0f;
            const bool nonUniform = AnalyzeRowScale(src.worldRow0, src.worldRow1, src.worldRow2, derivedScale);
            const float maxScale = (src.maxScale > 0.0f && std::isfinite(src.maxScale)) ? std::max(src.maxScale, derivedScale) : derivedScale;
            ShadowDagInstanceGpu& dst = out->instGpu[i];
            std::memcpy(dst.worldRow0, src.worldRow0.data(), sizeof(dst.worldRow0));
            std::memcpy(dst.worldRow1, src.worldRow1.data(), sizeof(dst.worldRow1));
            std::memcpy(dst.worldRow2, src.worldRow2.data(), sizeof(dst.worldRow2));
            if (src.worldSphere[3] > 0.0f) {
                std::memcpy(dst.worldSphere, src.worldSphere.data(), sizeof(dst.worldSphere));
            } else {
                const auto& ls = assetsGpu[src.assetIndex].localSphere;
                dst.worldSphere[0] = src.worldRow0[0] * ls[0] + src.worldRow0[1] * ls[1] + src.worldRow0[2] * ls[2] + src.worldRow0[3];
                dst.worldSphere[1] = src.worldRow1[0] * ls[0] + src.worldRow1[1] * ls[1] + src.worldRow1[2] * ls[2] + src.worldRow1[3];
                dst.worldSphere[2] = src.worldRow2[0] * ls[0] + src.worldRow2[1] * ls[1] + src.worldRow2[2] * ls[2] + src.worldRow2[3];
                dst.worldSphere[3] = ls[3] * maxScale;
            }
            const bool instNonUniform = nonUniform || ((src.flags & kShadowFlagNonUniform) != 0u);
            const bool instDoubleSided = (src.flags & kShadowFlagDoubleSided) != 0u;
            const bool instAlphaTest = (src.flags & kShadowFlagAlphaTest) != 0u;
            const bool instTreeSway = (src.flags & kShadowFlagTreeSway) != 0u;
            dst.assetIndex = src.assetIndex;
            dst.flags = (instNonUniform ? 1u : 0u) | (instDoubleSided ? 2u : 0u) |
                        (instAlphaTest ? 4u : 0u) | (instTreeSway ? 8u : 0u);
            dst.maxScale = maxScale;
            dst.pad = 0u;
            if ((src.flags & kShadowFlagHidden) != 0u) {
                out->hiddenBits[i >> 5u] |= 1u << (i & 31u);
            }
            std::uint8_t bMask = assetBucketMask[src.assetIndex];
            if (bMask != 0u) {
                if (instAlphaTest) {
                    bMask = static_cast<std::uint8_t>(1u << 2u);
                } else if (instDoubleSided && (bMask & 1u) != 0u) {
                    bMask = static_cast<std::uint8_t>((bMask & ~1u) | (1u << 1u));
                }
            }
            for (std::uint32_t b = 0; b < ShadowCascadeBatcher::kBucketCount; ++b) {
                if ((bMask & (1u << b)) != 0u) {
                    out->bucketUsed[b] = true;
                    ++out->bucketInstances[b];
                }
            }
            out->sumLevelChunks += assetLevelChunks[src.assetIndex];
            out->sumLeafClusters += assetLeafClusters[src.assetIndex];
            out->sumLeafTris += assetLeafTris[src.assetIndex];
        }
        return out;
    }

    PreparedDagScenePtr ShadowCascadeBatcher::PrepareDagSceneCpu(
        std::span<const std::shared_ptr<const SnanAsset>> assets,
        std::span<const std::vector<std::uint32_t>> assetDiffuseSlices,
        std::span<const ShadowDagInstanceData> instances, std::string* outError,
        const std::atomic<std::uint64_t>* cancelGen, std::uint64_t expectedGen)
    {
        for (const auto& sp : assets) {
            if (!sp) {
                SetError(outError, "ShadowCascadeBatcher::PrepareDagSceneCpu: null asset pointer.");
                return nullptr;
            }
        }
        return PrepareDagSceneCpuImpl(
            assets.size(), [&](std::size_t i) -> const SnanAsset& { return *assets[i]; },
            assetDiffuseSlices, instances, outError, cancelGen, expectedGen);
    }

    PreparedDagScenePtr ShadowCascadeBatcher::PrepareDagSceneCpu(
        std::span<const SnanAsset> assets,
        std::span<const std::vector<std::uint32_t>> assetDiffuseSlices,
        std::span<const ShadowDagInstanceData> instances, std::string* outError)
    {
        return PrepareDagSceneCpuImpl(
            assets.size(), [&](std::size_t i) -> const SnanAsset& { return assets[i]; },
            assetDiffuseSlices, instances, outError, nullptr, 0u);
    }

    bool ShadowCascadeBatcher::UploadPreparedDagScene(const PreparedDagScene& p, std::string* outError)
    {
        if (!m_initialized) {
            SetError(outError, "ShadowCascadeBatcher::UploadPreparedDagScene called before Initialize.");
            return false;
        }
        if (p.instanceCount == 0u) {
            ClearScene();
            return true;
        }
        if (p.assetsGpu.empty()) {
            SetError(outError, "ShadowCascadeBatcher::UploadPreparedDagScene: instances supplied with no assets.");
            return false;
        }
        if (!EnsureDagShaders(outError)) {
            return false;
        }

        // Clamp GPU scratch capacities rather than rejecting heavy scenes (e.g. Solitude at 14M LOD0 tris
        // emits only ~3.4M triangles per cascade after DAG LOD selection); CSShadowDagCoarseFallback
        // handles any rare per-cascade scratch overflow safely on-GPU without losing shadows.
        constexpr std::uint64_t kMaxDagGroupChunks = 1ull << 20;
        constexpr std::uint64_t kMaxDagSurvivors = 1ull << 20;
        constexpr std::uint64_t kMaxDagIndexTris = 8ull << 20;

        const std::uint32_t groupChunkCap = m_dagTestGroupChunkCap != 0u
            ? m_dagTestGroupChunkCap
            : static_cast<std::uint32_t>(std::clamp<std::uint64_t>(p.sumLevelChunks, 4096ull, kMaxDagGroupChunks));
        const std::uint32_t survivorCap = m_dagTestSurvivorCap != 0u
            ? m_dagTestSurvivorCap
            : static_cast<std::uint32_t>(std::clamp<std::uint64_t>(p.sumLeafClusters, 4096ull, kMaxDagSurvivors));
        const std::uint32_t indexTriCap = m_dagTestIndexTriCap != 0u
            ? m_dagTestIndexTriCap
            : static_cast<std::uint32_t>(std::clamp<std::uint64_t>(p.sumLeafTris, 65536ull, kMaxDagIndexTris));

        // Allocate into local ComPtrs so any failure leaves the previously uploaded scene intact.
        ComPtr<ID3D11Buffer> dagInstances, dagAssets, hiddenMask, dagLevels, dagSortedGroups, dagGroups;
        ComPtr<ID3D11Buffer> dagClusters, dagMaterials, dagVertices, dagPackedTris;
        ComPtr<ID3D11Buffer> dagGroupChunks, dagSurvivors, dagVisibleIndices, dagSceneCB;
        ComPtr<ID3D11ShaderResourceView> dagInstancesSrv, dagAssetsSrv, hiddenMaskSrv, dagLevelsSrv;
        ComPtr<ID3D11ShaderResourceView> dagSortedGroupsSrv, dagGroupsSrv, dagClustersSrv, dagMaterialsSrv;
        ComPtr<ID3D11ShaderResourceView> dagVerticesSrv, dagPackedTrisSrv, dagGroupChunksSrv, dagSurvivorsSrv;
        ComPtr<ID3D11UnorderedAccessView> dagGroupChunksUav, dagSurvivorsUav, dagVisibleIndicesUav;

        ID3D11Device* dev = m_device.Get();
        HRESULT hr = CreateStructured(dev, sizeof(ShadowDagInstanceGpu), p.instanceCount, p.instGpu.data(), false, dagInstances, dagInstancesSrv, nullptr);
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(ShadowDagAssetGpu), static_cast<UINT>(p.assetsGpu.size()), p.assetsGpu.data(), false, dagAssets, dagAssetsSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 4u, static_cast<UINT>(p.hiddenBits.size()), p.hiddenBits.data(), false, hiddenMask, hiddenMaskSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(ShadowDagLevelGpu), static_cast<UINT>(p.levelsGpu.size()), p.levelsGpu.empty() ? nullptr : p.levelsGpu.data(), false, dagLevels, dagLevelsSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 4u, static_cast<UINT>(p.sortedGroupsGpu.size()), p.sortedGroupsGpu.empty() ? nullptr : p.sortedGroupsGpu.data(), false, dagSortedGroups, dagSortedGroupsSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(SnanGpuGroup), static_cast<UINT>(p.groupsGpu.size()), p.groupsGpu.empty() ? nullptr : p.groupsGpu.data(), false, dagGroups, dagGroupsSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(SnanGpuCluster), static_cast<UINT>(p.clustersGpu.size()), p.clustersGpu.empty() ? nullptr : p.clustersGpu.data(), false, dagClusters, dagClustersSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(ShadowDagMaterialGpu), static_cast<UINT>(p.materialsGpu.size()), p.materialsGpu.data(), false, dagMaterials, dagMaterialsSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, sizeof(ShadowDagVertexGpu), static_cast<UINT>(p.verticesGpu.size()), p.verticesGpu.empty() ? nullptr : p.verticesGpu.data(), false, dagVertices, dagVerticesSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 4u, static_cast<UINT>(p.packedTrisGpu.size()), p.packedTrisGpu.empty() ? nullptr : p.packedTrisGpu.data(), false, dagPackedTris, dagPackedTrisSrv, nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 16u, groupChunkCap, nullptr, true, dagGroupChunks, dagGroupChunksSrv, &dagGroupChunksUav);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateStructured(dev, 16u, survivorCap, nullptr, true, dagSurvivors, dagSurvivorsSrv, &dagSurvivorsUav);
        }
        if (SUCCEEDED(hr)) {
            hr = CreateRawUavBuffer(dev, 12u * indexTriCap, 0u, dagVisibleIndices, dagVisibleIndicesUav, D3D11_BIND_INDEX_BUFFER);
        }

        const std::uint32_t groups = (p.instanceCount + 63u) / 64u;
        const std::uint32_t dispatchRowGroups = std::min(groups, kMaxDispatchGroups);
        const std::uint32_t dispatchX = dispatchRowGroups;
        const std::uint32_t dispatchY = (groups + dispatchRowGroups - 1u) / dispatchRowGroups;

        if (SUCCEEDED(hr)) {
            ShadowDagSceneCB scb{};
            scb.instanceCount = p.instanceCount;
            scb.dispatchRowGroups = dispatchRowGroups;
            scb.assetCount = static_cast<std::uint32_t>(p.assetsGpu.size());
            scb.groupChunkCapacity = groupChunkCap;
            scb.survivorCapacity = survivorCap;
            scb.indexTriCapacity = indexTriCap;
            hr = CreateConstantBuffer(dev, sizeof(scb), &scb, false, dagSceneCB);
        }
        if (FAILED(hr)) {
            SetError(outError, "ShadowCascadeBatcher::UploadPreparedDagScene: GPU buffer creation failed: " + HrToString(hr));
            return false;
        }

        ClearScene();
        m_dagInstances = std::move(dagInstances);
        m_dagInstancesSrv = std::move(dagInstancesSrv);
        m_dagAssets = std::move(dagAssets);
        m_dagAssetsSrv = std::move(dagAssetsSrv);
        m_hiddenMask = std::move(hiddenMask);
        m_hiddenMaskSrv = std::move(hiddenMaskSrv);
        m_dagLevels = std::move(dagLevels);
        m_dagLevelsSrv = std::move(dagLevelsSrv);
        m_dagSortedGroups = std::move(dagSortedGroups);
        m_dagSortedGroupsSrv = std::move(dagSortedGroupsSrv);
        m_dagGroups = std::move(dagGroups);
        m_dagGroupsSrv = std::move(dagGroupsSrv);
        m_dagClusters = std::move(dagClusters);
        m_dagClustersSrv = std::move(dagClustersSrv);
        m_dagMaterials = std::move(dagMaterials);
        m_dagMaterialsSrv = std::move(dagMaterialsSrv);
        m_dagVertices = std::move(dagVertices);
        m_dagVerticesSrv = std::move(dagVerticesSrv);
        m_dagPackedTris = std::move(dagPackedTris);
        m_dagPackedTrisSrv = std::move(dagPackedTrisSrv);
        m_dagGroupChunks = std::move(dagGroupChunks);
        m_dagGroupChunksSrv = std::move(dagGroupChunksSrv);
        m_dagGroupChunksUav = std::move(dagGroupChunksUav);
        m_dagSurvivors = std::move(dagSurvivors);
        m_dagSurvivorsSrv = std::move(dagSurvivorsSrv);
        m_dagSurvivorsUav = std::move(dagSurvivorsUav);
        m_dagVisibleIndices = std::move(dagVisibleIndices);
        m_dagVisibleIndicesUav = std::move(dagVisibleIndicesUav);
        m_dagSceneCB = std::move(dagSceneCB);
        m_dagGroupChunkCapacity = groupChunkCap;
        m_dagSurvivorCapacity = survivorCap;
        m_dagIndexTriCapacity = indexTriCap;
        m_dagSumLevelChunks = p.sumLevelChunks;
        m_dagSumLeafClusters = p.sumLeafClusters;
        m_dagSumLeafTris = p.sumLeafTris;
        m_dagBucketUsed = p.bucketUsed;
        m_bucketInstances = p.bucketInstances;
        for (std::uint32_t b = 0; b < kBucketCount; ++b) {
            m_bucketCapacity[b] = m_dagBucketUsed[b] ? m_dagSurvivorCapacity : 0u;
        }
        m_hiddenBits = p.hiddenBits;
        m_dagWorldSpheres.resize(p.instGpu.size());
        m_dagSwayInstances.clear();
        m_dagIsSwayInstance.assign(p.instGpu.size(), 0u);
        for (std::size_t i = 0; i < p.instGpu.size(); ++i) {
            std::memcpy(m_dagWorldSpheres[i].data(), p.instGpu[i].worldSphere, sizeof(m_dagWorldSpheres[i]));
            if ((p.instGpu[i].flags & 8u) != 0u) {
                DagSwayInstance sw{};
                sw.instanceIndex = static_cast<std::uint32_t>(i);
                sw.originX = p.instGpu[i].worldRow0[3];
                sw.originY = p.instGpu[i].worldRow1[3];
                sw.worldSphere = m_dagWorldSpheres[i];
                m_dagSwayInstances.push_back(sw);
                m_dagIsSwayInstance[i] = 1u;
            }
        }
        m_dispatchRowGroups = dispatchRowGroups;
        m_dispatchX = dispatchX;
        m_dispatchY = dispatchY;
        m_meshCount = static_cast<std::uint32_t>(p.assetsGpu.size());
        m_instanceCount = p.instanceCount;
        m_hiddenDirty = false;
        m_dagMode = true;
        m_sceneBytes =
            static_cast<std::uint64_t>(p.instGpu.size()) * sizeof(ShadowDagInstanceGpu) +
            static_cast<std::uint64_t>(p.assetsGpu.size()) * sizeof(ShadowDagAssetGpu) +
            static_cast<std::uint64_t>(m_hiddenBits.size()) * 4u +
            static_cast<std::uint64_t>(std::max<std::size_t>(p.levelsGpu.size(), 1u)) * sizeof(ShadowDagLevelGpu) +
            static_cast<std::uint64_t>(std::max<std::size_t>(p.sortedGroupsGpu.size(), 1u)) * 4u +
            static_cast<std::uint64_t>(std::max<std::size_t>(p.groupsGpu.size(), 1u)) * sizeof(SnanGpuGroup) +
            static_cast<std::uint64_t>(std::max<std::size_t>(p.clustersGpu.size(), 1u)) * sizeof(SnanGpuCluster) +
            static_cast<std::uint64_t>(p.materialsGpu.size()) * sizeof(ShadowDagMaterialGpu) +
            static_cast<std::uint64_t>(std::max<std::size_t>(p.verticesGpu.size(), 1u)) * sizeof(ShadowDagVertexGpu) +
            static_cast<std::uint64_t>(std::max<std::size_t>(p.packedTrisGpu.size(), 1u)) * 4u +
            static_cast<std::uint64_t>(m_dagGroupChunkCapacity) * 16u +
            static_cast<std::uint64_t>(m_dagSurvivorCapacity) * 16u +
            static_cast<std::uint64_t>(m_dagIndexTriCapacity) * 12u +
            sizeof(ShadowDagSceneCB);
        RecomputeAuxBytes();
        return true;
    }

    bool ShadowCascadeBatcher::UploadDagScene(std::span<const SnanAsset> assets,
        std::span<const std::vector<std::uint32_t>> assetDiffuseSlices,
        std::span<const ShadowDagInstanceData> instances, std::string* outError)
    {
        if (!m_initialized) {
            SetError(outError, "ShadowCascadeBatcher::UploadDagScene called before Initialize.");
            return false;
        }
        if (instances.empty()) {
            ClearScene();
            return true;
        }
        auto prepared = PrepareDagSceneCpu(assets, assetDiffuseSlices, instances, outError);
        if (!prepared) {
            return false;
        }
        return UploadPreparedDagScene(*prepared, outError);
    }

    bool ShadowCascadeBatcher::BuildShadowDagFromMesh(const ShadowMeshData& src, SnanAsset& outAsset, std::string* outError)
    {
        outAsset = {};
        if (src.indices.size() % 3u != 0u) {
            SetError(outError, "ShadowCascadeBatcher::BuildShadowDagFromMesh: index count is not a multiple of 3.");
            return false;
        }
        for (std::uint32_t idx : src.indices) {
            if (idx >= src.vertices.size()) {
                SetError(outError, "ShadowCascadeBatcher::BuildShadowDagFromMesh: out-of-range vertex index.");
                return false;
            }
        }
        SnanMaterialRecord mat{};
        mat.flags = (src.isAlphaTest ? kMaterialFlagAlphaTest : 0u) |
                    (src.isDoubleSided ? kMaterialFlagDoubleSided : 0u);
        mat.alphaThreshold = std::clamp(src.alphaThreshold, 0.0f, 1.0f);

        const std::size_t triCount = src.indices.size() / 3u;
        if (triCount == 0u || src.vertices.empty()) {
            outAsset.materials.push_back(mat);
            return true;
        }

        // Pack arbitrary geometry into <= 128-tri / <= 64-vert leaf root clusters without meshopt simplification.
        // Used directly for tiny props and as a per-mesh fallback if BuildSnanAsset rejects an unusual NIF mesh.
        auto packFlatRootClusters = [&]() {
            outAsset = {};
            outAsset.materials.push_back(mat);
            std::vector<std::uint32_t> remapStamp(src.vertices.size(), 0u);
            std::vector<std::uint8_t> remapLocal(src.vertices.size(), 0u);
            std::uint32_t curStamp = 1u;

            std::size_t ti = 0u;
            while (ti < triCount) {
                const auto vOff = static_cast<std::uint32_t>(outAsset.vertices.size());
                const auto tOff = static_cast<std::uint32_t>(outAsset.packedTriangles.size());
                std::uint32_t clVerts = 0u;
                std::uint32_t clTris = 0u;
                float mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
                float mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };

                while (ti < triCount && clTris < kMaxClusterTriangles) {
                    const std::uint32_t i0 = src.indices[ti * 3u];
                    const std::uint32_t i1 = src.indices[ti * 3u + 1u];
                    const std::uint32_t i2 = src.indices[ti * 3u + 2u];
                    std::uint32_t need = 0u;
                    if (remapStamp[i0] != curStamp) ++need;
                    if (i1 != i0 && remapStamp[i1] != curStamp) ++need;
                    if (i2 != i0 && i2 != i1 && remapStamp[i2] != curStamp) ++need;
                    if (clVerts + need > kMaxClusterVertices && clTris > 0u) {
                        break;
                    }
                    auto mapV = [&](std::uint32_t srcIdx) -> std::uint8_t {
                        if (remapStamp[srcIdx] != curStamp) {
                            remapStamp[srcIdx] = curStamp;
                            remapLocal[srcIdx] = static_cast<std::uint8_t>(clVerts++);
                            const auto& sv = src.vertices[srcIdx];
                            SnanGpuVertex dv{};
                            dv.pos[0] = sv.x; dv.pos[1] = sv.y; dv.pos[2] = sv.z;
                            const std::uint16_t hu = DirectX::PackedVector::XMConvertFloatToHalf(sv.u);
                            const std::uint16_t hv = DirectX::PackedVector::XMConvertFloatToHalf(sv.v);
                            dv.uvHalf = static_cast<std::uint32_t>(hu) | (static_cast<std::uint32_t>(hv) << 16u);
                            outAsset.vertices.push_back(dv);
                            mn[0] = std::min(mn[0], sv.x); mx[0] = std::max(mx[0], sv.x);
                            mn[1] = std::min(mn[1], sv.y); mx[1] = std::max(mx[1], sv.y);
                            mn[2] = std::min(mn[2], sv.z); mx[2] = std::max(mx[2], sv.z);
                        }
                        return remapLocal[srcIdx];
                    };
                    const std::uint8_t l0 = mapV(i0);
                    const std::uint8_t l1 = mapV(i1);
                    const std::uint8_t l2 = mapV(i2);
                    outAsset.packedTriangles.push_back(
                        static_cast<std::uint32_t>(l0) |
                        (static_cast<std::uint32_t>(l1) << 8u) |
                        (static_cast<std::uint32_t>(l2) << 16u));
                    ++clTris;
                    ++ti;
                }
                ++curStamp;
                if (curStamp == 0u) {
                    std::fill(remapStamp.begin(), remapStamp.end(), 0u);
                    curStamp = 1u;
                }
                const float cx = 0.5f * (mn[0] + mx[0]);
                const float cy = 0.5f * (mn[1] + mx[1]);
                const float cz = 0.5f * (mn[2] + mx[2]);
                float rad = 0.0f;
                for (std::uint32_t vi = 0u; vi < clVerts; ++vi) {
                    const auto& dv = outAsset.vertices[vOff + vi];
                    rad = std::max(rad, std::hypot(dv.pos[0] - cx, dv.pos[1] - cy, dv.pos[2] - cz));
                }
                SnanGpuCluster cl{};
                cl.center[0] = cx; cl.center[1] = cy; cl.center[2] = cz;
                cl.radius = rad;
                std::memcpy(cl.aabbMin, mn, sizeof(mn));
                std::memcpy(cl.aabbMax, mx, sizeof(mx));
                cl.vertexOffset = vOff;
                cl.triangleOffset = tOff;
                cl.refinedGroup = -1;
                cl.parentGroup = 0u;
                cl.packedCounts = PackClusterCounts(static_cast<std::uint16_t>(clVerts), static_cast<std::uint16_t>(clTris));
                cl.packedMeta = PackClusterMeta(0u, 0u, src.isDoubleSided ? kClusterFlagDoubleSided : 0u);
                cl.packedCone = (127u << 24u); // cutoffS8 = 127 disables cone cull safely
                outAsset.clusters.push_back(cl);
            }

            constexpr std::uint32_t kClustersPerGroup = 8u;
            const auto totalClusters = static_cast<std::uint32_t>(outAsset.clusters.size());
            for (std::uint32_t c0 = 0u; c0 < totalClusters; c0 += kClustersPerGroup) {
                const std::uint32_t cCnt = std::min(kClustersPerGroup, totalClusters - c0);
                const auto grpIdx = static_cast<std::uint32_t>(outAsset.groups.size());
                float gmn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
                float gmx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
                for (std::uint32_t k = 0u; k < cCnt; ++k) {
                    auto& cl = outAsset.clusters[c0 + k];
                    cl.parentGroup = grpIdx;
                    for (int axis = 0; axis < 3; ++axis) {
                        gmn[axis] = std::min(gmn[axis], cl.aabbMin[axis]);
                        gmx[axis] = std::max(gmx[axis], cl.aabbMax[axis]);
                    }
                }
                const float gcx = 0.5f * (gmn[0] + gmx[0]);
                const float gcy = 0.5f * (gmn[1] + gmx[1]);
                const float gcz = 0.5f * (gmn[2] + gmx[2]);
                float grad = 0.0f;
                for (std::uint32_t k = 0u; k < cCnt; ++k) {
                    const auto& cl = outAsset.clusters[c0 + k];
                    grad = std::max(grad, std::hypot(cl.center[0] - gcx, cl.center[1] - gcy, cl.center[2] - gcz) + cl.radius);
                }
                SnanGpuGroup grp{};
                grp.center[0] = gcx; grp.center[1] = gcy; grp.center[2] = gcz;
                grp.radius = grad;
                grp.error = FLT_MAX;
                grp.clusterOffset = c0;
                grp.clusterCount = cCnt;
                grp.depth = 0u;
                outAsset.groups.push_back(grp);
            }
        };

        if (triCount <= kMaxClusterTriangles && src.vertices.size() <= kMaxClusterVertices) {
            packFlatRootClusters();
            return true;
        }

        RawSubmeshInput sub{};
        sub.name = "shadow_mesh";
        sub.material = mat;
        sub.vertices.resize(src.vertices.size());
        for (std::size_t vi = 0; vi < src.vertices.size(); ++vi) {
            const auto& sv = src.vertices[vi];
            auto& rv = sub.vertices[vi];
            rv.position = { sv.x, sv.y, sv.z };
            rv.normal = { 0.0f, 0.0f, 1.0f };
            rv.tangent = { 1.0f, 0.0f, 0.0f };
            rv.tangentSign = 1.0f;
            rv.uv = { sv.u, sv.v };
        }
        sub.indices = src.indices;
        DagBuildConfig cfg{};
        cfg.normalWeight = 0.0f;
        cfg.uvWeight = src.isAlphaTest ? 1.0f : 0.0f;
        std::string dagErr;
        if (!BuildSnanAsset({ sub }, cfg, outAsset, &dagErr)) {
            // Single-mesh degenerate fallback: pack into un-simplified root clusters rather than failing the scene.
            packFlatRootClusters();
        }
        return true;
    }

    bool ShadowCascadeBatcher::UploadSceneWithDag(std::span<const ShadowMeshData> meshes,
        std::span<const ShadowInstanceData> instances, std::string* outError)
    {
        if (instances.empty()) {
            ClearScene();
            return true;
        }
        if (meshes.empty()) {
            SetError(outError, "ShadowCascadeBatcher::UploadSceneWithDag: instances reference meshes but no mesh was supplied.");
            return false;
        }

        std::vector<SnanAsset> assets(meshes.size());
        std::vector<std::vector<std::uint32_t>> diffuseSlices(meshes.size());
        for (std::size_t m = 0; m < meshes.size(); ++m) {
            diffuseSlices[m] = { meshes[m].diffuseAtlasSlice };
            std::string meshErr;
            if (!BuildShadowDagFromMesh(meshes[m], assets[m], &meshErr)) {
                SetError(outError, "ShadowCascadeBatcher::UploadSceneWithDag: mesh " + std::to_string(m) + ": " + meshErr);
                return false;
            }
        }

        std::vector<ShadowDagInstanceData> dagInstances;
        dagInstances.reserve(instances.size());
        for (const auto& inst : instances) {
            if (inst.meshIndex >= meshes.size()) {
                SetError(outError, "ShadowCascadeBatcher::UploadSceneWithDag: instance references out-of-range mesh.");
                return false;
            }
            ShadowDagInstanceData di{};
            di.assetIndex = inst.meshIndex;
            di.worldRow0 = inst.worldRow0;
            di.worldRow1 = inst.worldRow1;
            di.worldRow2 = inst.worldRow2;
            di.worldSphere = inst.worldSphere;
            di.maxScale = 0.0f; // derive from transform
            di.flags = inst.flags & (kShadowFlagHidden | kShadowFlagNonUniform | kShadowFlagDoubleSided |
                                     kShadowFlagAlphaTest | kShadowFlagTreeSway);
            dagInstances.push_back(di);
        }
        return UploadDagScene(assets, diffuseSlices, dagInstances, outError);
    }

    bool ShadowCascadeBatcher::RenderCascadeDag(const ShadowCascadeDesc& cascade, ShadowCascadeStats* outStats)
    {
        ID3D11DeviceContext* ctx = m_context.Get();

        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_BACK;
        rd.FrontCounterClockwise = FALSE;
        rd.DepthBias = 0;
        rd.DepthBiasClamp = 0.0f;
        rd.SlopeScaledDepthBias = 0.0f;
        rd.DepthClipEnable = TRUE;
        if (cascade.liveCascadeRS) {
            D3D11_RASTERIZER_DESC live{};
            cascade.liveCascadeRS->GetDesc(&live);
            rd.DepthBias = live.DepthBias;
            rd.DepthBiasClamp = live.DepthBiasClamp;
            rd.SlopeScaledDepthBias = live.SlopeScaledDepthBias;
            rd.DepthClipEnable = live.DepthClipEnable;
            rd.FrontCounterClockwise = live.FrontCounterClockwise;
        }
        rd.ScissorEnable = TRUE;
        rd.MultisampleEnable = FALSE;
        rd.AntialiasedLineEnable = FALSE;
        ID3D11RasterizerState* rsBack = GetRasterizerState(rd);
        rd.CullMode = D3D11_CULL_NONE;
        ID3D11RasterizerState* rsNone = GetRasterizerState(rd);
        if (!rsBack || !rsNone) {
            return false;
        }

        D3D11_RECT scissor = cascade.scissorRect;
        if (RectEmpty(scissor)) {
            scissor.left = static_cast<LONG>(std::floor(cascade.viewport.TopLeftX));
            scissor.top = static_cast<LONG>(std::floor(cascade.viewport.TopLeftY));
            scissor.right = static_cast<LONG>(std::ceil(cascade.viewport.TopLeftX + cascade.viewport.Width));
            scissor.bottom = static_cast<LONG>(std::ceil(cascade.viewport.TopLeftY + cascade.viewport.Height));
        }

        UploadHiddenMaskIfDirty();

        std::uint32_t activeCount = 0;
        std::uint32_t dispatchRowGroups = m_dispatchRowGroups;
        std::uint32_t dispatchX = m_dispatchX;
        std::uint32_t dispatchY = m_dispatchY;
        if (!cascade.activeInstanceIndices.empty()) {
            const auto req = static_cast<std::uint32_t>(cascade.activeInstanceIndices.size());
            if (EnsureActiveIndicesCapacity(req)) {
                D3D11_MAPPED_SUBRESOURCE am{};
                if (SUCCEEDED(ctx->Map(m_activeIndices.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &am))) {
                    std::memcpy(am.pData, cascade.activeInstanceIndices.data(), req * sizeof(std::uint32_t));
                    ctx->Unmap(m_activeIndices.Get(), 0);
                    activeCount = req;
                    const std::uint32_t groups = (activeCount + 63u) / 64u;
                    dispatchRowGroups = std::min(groups, kMaxDispatchGroups);
                    dispatchX = dispatchRowGroups;
                    dispatchY = (groups + dispatchRowGroups - 1u) / dispatchRowGroups;
                }
            }
        }

        const float errorTexels = std::isfinite(cascade.errorTexels) ? std::clamp(cascade.errorTexels, 0.25f, 8.0f) : 1.0f;
        const DirectX::XMFLOAT4X4& vp = cascade.viewProjRel;
        const bool isOrtho = !cascade.isParabolic &&
            (std::abs(vp._14) + std::abs(vp._24) + std::abs(vp._34) < 1e-5f) &&
            (std::abs(vp._44) > 1e-5f);

        bool reverseDepth = false;
        if (cascade.liveCascadeDSS) {
            D3D11_DEPTH_STENCIL_DESC dsd{};
            cascade.liveCascadeDSS->GetDesc(&dsd);
            reverseDepth = dsd.DepthEnable &&
                (dsd.DepthFunc == D3D11_COMPARISON_GREATER || dsd.DepthFunc == D3D11_COMPARISON_GREATER_EQUAL);
        }
        const float clearDepth = reverseDepth ? 0.0f : 1.0f;
        const UINT clearBits = reverseDepth ? 0u : 0x3F800000u;

        const auto quadOriginX = static_cast<std::uint32_t>(std::max(0L, static_cast<LONG>(std::lround(cascade.viewport.TopLeftX))));
        const auto quadOriginY = static_cast<std::uint32_t>(std::max(0L, static_cast<LONG>(std::lround(cascade.viewport.TopLeftY))));
        const auto quadW = static_cast<std::uint32_t>(std::max(1L, static_cast<LONG>(std::lround(cascade.viewport.Width))));
        const auto quadH = static_cast<std::uint32_t>(std::max(1L, static_cast<LONG>(std::lround(cascade.viewport.Height))));

        // Drain completed query slots (both multi-view and single-view) and acquire this frame's slot BEFORE
        // inspecting m_vsmStates so any deferred overflow readback (including from an earlier RenderCascadesMultiView)
        // invalidates m_vsmStates[ci] before cache-hit evaluation and can never be overwritten by nextVsmSt!
        for (MvQuerySlot& ms : m_mvSlots) {
            ResolveMvSlot(ms, outStats != nullptr);
        }
        CascadeRing& ring = m_rings[cascade.cascadeIndex];
        for (QuerySlot& s : ring.slots) {
            ResolveSlot(cascade.cascadeIndex, s, false);
        }
        QuerySlot* slot = &ring.slots[ring.next];
        if (slot->pending && !ResolveSlot(cascade.cascadeIndex, *slot, outStats != nullptr)) {
            slot = nullptr;
        }

        // ---- Track A M2B: VSM-Lite dirty-page static shadow cache evaluation -----------------------------
        // Evaluate against the IMMUTABLE full-redraw anchor in volume-normalized pixel / NDC units so
        // slow sun rotation, cascade rescaling, and sub-texel pan drift are strictly bounded (< 0.05 px)
        // on all cascade widths (1024..20480u), and forbid Z-shifting cached depth (|totalDz| < 1e-5) so
        // near-pancaked and far-clipped casters stay bit-exact. Commit state only after GPU work succeeds.
        bool useVsm = false;
        bool vsmShiftNeeded = false;
        std::int32_t vsmShiftX = 0;
        std::int32_t vsmShiftY = 0;
        std::array<std::uint32_t, 8> evictMask{};
        evictMask.fill(0xFFFFFFFFu);
        std::array<std::uint32_t, 4> exposeRect0{ 0u, 0u, 0u, 0u };
        std::array<std::uint32_t, 4> exposeRect1{ 0u, 0u, 0u, 0u };
        const std::uint32_t pageShiftX = VsmPageShift(quadW);
        const std::uint32_t pageShiftY = VsmPageShift(quadH);
        const std::uint32_t pageW = 1u << pageShiftX;
        const std::uint32_t pageH = 1u << pageShiftY;
        const std::uint32_t numCols = VsmGridDim(quadW);
        const std::uint32_t numRows = VsmGridDim(quadH);
        const std::uint32_t totalPages = numCols * numRows;
        std::uint32_t evictPages = totalPages;
        std::uint32_t exposedPx = 0u;
        std::uint32_t dirtyPages = totalPages;

        VsmCascadeState& vsmSt = m_vsmStates[cascade.cascadeIndex];
        VsmCascadeState nextVsmSt = vsmSt;
        bool commitVsmState = false;
        if (!cascade.enableVsmPageCache) {
            nextVsmSt.valid = false;
            nextVsmSt.hasPrevLinear = false;
            nextVsmSt.accumShiftX = 0;
            nextVsmSt.accumShiftY = 0;
            nextVsmSt.pendingDirtyMask.fill(0u);
            nextVsmSt.prevSwaying.clear();
            nextVsmSt.prevSwayAmp = 0.0f;
            commitVsmState = true;
        } else if (isOrtho && !cascade.isParabolic && quadW <= kVsmMaxQuadDim && quadH <= kVsmMaxQuadDim) {
            const double invCur = 1.0 / static_cast<double>(vp._44);
            const double curLin[9] = {
                vp._11 * invCur, vp._12 * invCur, vp._13 * invCur,
                vp._21 * invCur, vp._22 * invCur, vp._23 * invCur,
                vp._31 * invCur, vp._32 * invCur, vp._33 * invCur
            };
            const double curTrans[3] = {
                vp._41 * invCur, vp._42 * invCur, vp._43 * invCur
            };
            double curInvLin[9]{};
            if (!Invert3x3Double(curLin, curInvLin)) {
                nextVsmSt.valid = false;
                nextVsmSt.hasPrevLinear = false;
                nextVsmSt.pendingDirtyMask.fill(0u);
                nextVsmSt.prevSwaying.clear();
                nextVsmSt.prevSwayAmp = 0.0f;
                commitVsmState = true;
            } else {
                constexpr double kMaxLinearErrPx = 0.05;
                constexpr double kMaxLinearErrZ = 1e-4;
                double prevErrPxX = 0.0, prevErrPxY = 0.0, prevErrZ = 0.0;
                if (vsmSt.hasPrevLinear) {
                    ComputeVolumeLinearErrors(vsmSt.prevInvLin, curLin, quadW, quadH, prevErrPxX, prevErrPxY, prevErrZ);
                }
                const bool sunRotated = vsmSt.hasPrevLinear &&
                    (prevErrPxX >= kMaxLinearErrPx || prevErrPxY >= kMaxLinearErrPx || prevErrZ >= kMaxLinearErrZ);
                if (sunRotated) {
                    // Direct-to-atlas bypass while sun is actively rotating or cascade scale changes: zero VSM
                    // composite overhead on ALL cascades (C0..C3). Repopulates cleanly on the first settled frame.
                    nextVsmSt.valid = false;
                    nextVsmSt.accumShiftX = 0;
                    nextVsmSt.accumShiftY = 0;
                    nextVsmSt.pendingDirtyMask.fill(0u);
                    nextVsmSt.prevSwaying.clear();
                    nextVsmSt.prevSwayAmp = 0.0f;
                    std::memcpy(nextVsmSt.prevInvLin, curInvLin, sizeof(curInvLin));
                    nextVsmSt.hasPrevLinear = true;
                    commitVsmState = true;
                    useVsm = false;
                    dirtyPages = totalPages;
                } else if (EnsureVsmResources(cascade.cascadeIndex, quadW, quadH, nullptr)) {
                    useVsm = true;
                    const std::uint64_t activeHash = activeCount > 0u ? HashActiveIndices(cascade.activeInstanceIndices) : 0ull;
                    bool canReuse = vsmSt.valid &&
                        vsmSt.quadW == quadW && vsmSt.quadH == quadH &&
                        vsmSt.reverseDepth == reverseDepth &&
                        vsmSt.clampedPancake == cascade.clampedPancake &&
                        vsmSt.enableConeCull == cascade.enableConeCull &&
                        vsmSt.frontCCW == (rd.FrontCounterClockwise != FALSE) &&
                        std::abs(vsmSt.errorTexels - errorTexels) < 1e-5f &&
                        vsmSt.depthBias == rd.DepthBias &&
                        std::abs(vsmSt.depthBiasClamp - rd.DepthBiasClamp) < 1e-6f &&
                        std::abs(vsmSt.slopeScaledDepthBias - rd.SlopeScaledDepthBias) < 1e-6f &&
                        vsmSt.activeListCount == activeCount &&
                        vsmSt.activeListHash == activeHash;

                    if (canReuse) {
                        double ancErrPxX = 0.0, ancErrPxY = 0.0, ancErrZ = 0.0;
                        ComputeVolumeLinearErrors(vsmSt.anchorInvLin, curLin, quadW, quadH, ancErrPxX, ancErrPxY, ancErrZ);
                        if (ancErrPxX >= kMaxLinearErrPx || ancErrPxY >= kMaxLinearErrPx || ancErrZ >= kMaxLinearErrZ) {
                            canReuse = false;
                        } else {
                            // Evaluate TOTAL shift from the immutable full-redraw anchor (zero accumulated drift!).
                            const double posC[3] = {
                                static_cast<double>(cascade.posAdjust.x),
                                static_cast<double>(cascade.posAdjust.y),
                                static_cast<double>(cascade.posAdjust.z)
                            };
                            double rOrigin[3];
                            for (int k = 0; k < 3; ++k) {
                                rOrigin[k] = -(vsmSt.anchorTrans[0] * vsmSt.anchorInvLin[0 * 3 + k] +
                                               vsmSt.anchorTrans[1] * vsmSt.anchorInvLin[1 * 3 + k] +
                                               vsmSt.anchorTrans[2] * vsmSt.anchorInvLin[2 * 3 + k]) +
                                             (vsmSt.anchorPosAdjust[k] - posC[k]);
                            }
                            double shiftNdc[3];
                            for (int c = 0; c < 3; ++c) {
                                shiftNdc[c] = rOrigin[0] * curLin[0 * 3 + c] +
                                              rOrigin[1] * curLin[1 * 3 + c] +
                                              rOrigin[2] * curLin[2 * 3 + c] + curTrans[c];
                            }
                            const double totalShiftPxXf = shiftNdc[0] * 0.5 * static_cast<double>(quadW);
                            const double totalShiftPxYf = -shiftNdc[1] * 0.5 * static_cast<double>(quadH);
                            const double totalDz = shiftNdc[2];
                            const auto totalDx = static_cast<std::int64_t>(std::llround(totalShiftPxXf));
                            const auto totalDy = static_cast<std::int64_t>(std::llround(totalShiftPxYf));
                            const std::int64_t stepDx = totalDx - vsmSt.accumShiftX;
                            const std::int64_t stepDy = totalDy - vsmSt.accumShiftY;
                            if (std::abs(totalShiftPxXf - static_cast<double>(totalDx)) >= 2e-3 ||
                                std::abs(totalShiftPxYf - static_cast<double>(totalDy)) >= 2e-3 ||
                                std::abs(totalDz) >= 1e-5 ||
                                std::abs(stepDx) >= static_cast<std::int64_t>(quadW) ||
                                std::abs(stepDy) >= static_cast<std::int64_t>(quadH)) {
                                canReuse = false;
                            } else {
                                vsmShiftX = static_cast<std::int32_t>(stepDx);
                                vsmShiftY = static_cast<std::int32_t>(stepDy);
                                vsmShiftNeeded = (vsmShiftX != 0 || vsmShiftY != 0);
                                nextVsmSt.accumShiftX = totalDx;
                                nextVsmSt.accumShiftY = totalDy;
                                evictMask.fill(0u);

                                // Carry any pending eviction dirty pages from prev coordinates into cur coordinates.
                                for (std::uint32_t gy = 0u; gy < numRows; ++gy) {
                                    for (std::uint32_t gx = 0u; gx < numCols; ++gx) {
                                        if (!VsmGetPageBit(vsmSt.pendingDirtyMask, gx, gy)) {
                                            continue;
                                        }
                                        const int nx0 = static_cast<int>(gx * pageW) + vsmShiftX;
                                        const int nx1 = static_cast<int>(std::min((gx + 1u) * pageW, quadW)) - 1 + vsmShiftX;
                                        const int ny0 = static_cast<int>(gy * pageH) + vsmShiftY;
                                        const int ny1 = static_cast<int>(std::min((gy + 1u) * pageH, quadH)) - 1 + vsmShiftY;
                                        if (nx1 < 0 || nx0 >= static_cast<int>(quadW) || ny1 < 0 || ny0 >= static_cast<int>(quadH)) {
                                            continue;
                                        }
                                        const auto cgx0 = static_cast<std::uint32_t>(std::clamp(nx0 >> pageShiftX, 0, static_cast<int>(numCols) - 1));
                                        const auto cgx1 = static_cast<std::uint32_t>(std::clamp(nx1 >> pageShiftX, 0, static_cast<int>(numCols) - 1));
                                        const auto cgy0 = static_cast<std::uint32_t>(std::clamp(ny0 >> pageShiftY, 0, static_cast<int>(numRows) - 1));
                                        const auto cgy1 = static_cast<std::uint32_t>(std::clamp(ny1 >> pageShiftY, 0, static_cast<int>(numRows) - 1));
                                        for (std::uint32_t r = cgy0; r <= cgy1; ++r)
                                            for (std::uint32_t c = cgx0; c <= cgx1; ++c)
                                                VsmSetPageBit(evictMask, c, r);
                                    }
                                }
                                evictPages = VsmCountDirtyPages(evictMask);
                                // Track 2 M0: UE 5.8 WPO Disable Distance dirty-page invalidation for swaying trees.
                                // Gate CPU invalidation on GPU WPO shader availability so sync-disabled / fallback runs never dirty pages without GPU sway.
                                const float rawSwayAmp = (std::isfinite(cascade.treeWind.z) && cascade.treeWind.z > 0.0f) ? cascade.treeWind.z : 0.0f;
                                const float curSwayAmp = (!m_dagSwayInstances.empty() && rawSwayAmp > 0.0f && EnsureDagWpoShaders(nullptr))
                                    ? rawSwayAmp : 0.0f;
                                nextVsmSt.prevSwayAmp = curSwayAmp;
                                if (!m_dagSwayInstances.empty()) {
                                    const float wpoCamX = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.x : cascade.posAdjust.x;
                                    const float wpoCamY = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.y : cascade.posAdjust.y;
                                    const float swayCutoff = (std::isfinite(cascade.treeSwayDisableDistance) && cascade.treeSwayDisableDistance > 1e-3f)
                                        ? cascade.treeSwayDisableDistance : 0.0f;
                                    nextVsmSt.prevSwaying.assign(m_dagSwayInstances.size(), 0u);
                                    const float maxSwayPad = 1.6f * std::max(curSwayAmp, vsmSt.prevSwayAmp);
                                    for (std::size_t si = 0; si < m_dagSwayInstances.size(); ++si) {
                                        const auto& sw = m_dagSwayInstances[si];
                                        const bool hidden = (sw.instanceIndex < m_instanceCount) &&
                                            (((m_hiddenBits[sw.instanceIndex >> 5u] >> (sw.instanceIndex & 31u)) & 1u) != 0u);
                                        const bool wasSwaying = (si < vsmSt.prevSwaying.size()) && (vsmSt.prevSwaying[si] != 0u);
                                        bool isSwaying = false;
                                        if (!hidden && curSwayAmp > 0.0f) {
                                            const float distXY = std::hypot(sw.originX - wpoCamX, sw.originY - wpoCamY);
                                            const bool inGlobalFade = (distXY - sw.worldSphere[3]) < 80000.0f;
                                            isSwaying = inGlobalFade && ((swayCutoff <= 0.0f) || (distXY < swayCutoff));
                                        }
                                        nextVsmSt.prevSwaying[si] = isSwaying ? 1u : 0u;
                                        if (isSwaying || wasSwaying) {
                                            std::array<float, 4> padded = sw.worldSphere;
                                            padded[3] += maxSwayPad;
                                            VsmMarkSphereDirty(vp, cascade.posAdjust, quadW, quadH, padded, evictMask);
                                        }
                                    }
                                    evictPages = VsmCountDirtyPages(evictMask);
                                } else {
                                    nextVsmSt.prevSwaying.clear();
                                }

                                // Compute pixel-exact disjoint exposed border strips (avoids 64-px over-invalidation on small pans).
                                std::uint32_t remX0 = 0u, remX1 = quadW;
                                if (vsmShiftX > 0) {
                                    const auto sx = static_cast<std::uint32_t>(vsmShiftX);
                                    exposeRect0 = { 0u, 0u, sx, quadH };
                                    remX0 = sx;
                                    exposedPx += sx * quadH;
                                } else if (vsmShiftX < 0) {
                                    const auto sx = static_cast<std::uint32_t>(-vsmShiftX);
                                    exposeRect0 = { quadW - sx, 0u, quadW, quadH };
                                    remX1 = quadW - sx;
                                    exposedPx += sx * quadH;
                                }
                                if (vsmShiftY > 0 && remX0 < remX1) {
                                    const auto sy = static_cast<std::uint32_t>(vsmShiftY);
                                    exposeRect1 = { remX0, 0u, remX1, sy };
                                    exposedPx += (remX1 - remX0) * sy;
                                } else if (vsmShiftY < 0 && remX0 < remX1) {
                                    const auto sy = static_cast<std::uint32_t>(-vsmShiftY);
                                    exposeRect1 = { remX0, quadH - sy, remX1, quadH };
                                    exposedPx += (remX1 - remX0) * sy;
                                }

                                if (evictPages == 0u && exposedPx == 0u) {
                                    dirtyPages = 0u;
                                } else {
                                    const std::uint64_t pageArea = static_cast<std::uint64_t>(pageW) * pageH;
                                    const std::uint32_t stripPages = static_cast<std::uint32_t>(
                                        (static_cast<std::uint64_t>(exposedPx) + pageArea - 1ull) / pageArea);
                                    dirtyPages = std::clamp<std::uint32_t>(evictPages + stripPages, 1u, totalPages);
                                }
                            }
                        }
                    }
                    if (!canReuse) {
                        evictMask.fill(0u);
                        for (std::uint32_t r = 0u; r < numRows; ++r)
                            for (std::uint32_t c = 0u; c < numCols; ++c)
                                VsmSetPageBit(evictMask, c, r);
                        evictPages = totalPages;
                        dirtyPages = totalPages;
                        exposedPx = 0u;
                        exposeRect0 = { 0u, 0u, 0u, 0u };
                        exposeRect1 = { 0u, 0u, 0u, 0u };
                        vsmShiftNeeded = false;
                        // Reset immutable full-redraw anchor.
                        std::memcpy(nextVsmSt.anchorInvLin, curInvLin, sizeof(curInvLin));
                        std::memcpy(nextVsmSt.anchorTrans, curTrans, sizeof(curTrans));
                        nextVsmSt.anchorPosAdjust[0] = static_cast<double>(cascade.posAdjust.x);
                        nextVsmSt.anchorPosAdjust[1] = static_cast<double>(cascade.posAdjust.y);
                        nextVsmSt.anchorPosAdjust[2] = static_cast<double>(cascade.posAdjust.z);
                        nextVsmSt.accumShiftX = 0;
                        nextVsmSt.accumShiftY = 0;
                        // Record initial swaying mask on cold/full redraw so next frame detects swaying -> static.
                        const float rawSwayAmp = (std::isfinite(cascade.treeWind.z) && cascade.treeWind.z > 0.0f) ? cascade.treeWind.z : 0.0f;
                        const float curSwayAmp = (!m_dagSwayInstances.empty() && rawSwayAmp > 0.0f && EnsureDagWpoShaders(nullptr))
                            ? rawSwayAmp : 0.0f;
                        nextVsmSt.prevSwayAmp = curSwayAmp;
                        if (!m_dagSwayInstances.empty()) {
                            const float wpoCamX = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.x : cascade.posAdjust.x;
                            const float wpoCamY = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.y : cascade.posAdjust.y;
                            const float swayCutoff = (std::isfinite(cascade.treeSwayDisableDistance) && cascade.treeSwayDisableDistance > 1e-3f)
                                ? cascade.treeSwayDisableDistance : 0.0f;
                            nextVsmSt.prevSwaying.assign(m_dagSwayInstances.size(), 0u);
                            for (std::size_t si = 0; si < m_dagSwayInstances.size(); ++si) {
                                const auto& sw = m_dagSwayInstances[si];
                                const bool hidden = (sw.instanceIndex < m_instanceCount) &&
                                    (((m_hiddenBits[sw.instanceIndex >> 5u] >> (sw.instanceIndex & 31u)) & 1u) != 0u);
                                if (!hidden && curSwayAmp > 0.0f) {
                                    const float distXY = std::hypot(sw.originX - wpoCamX, sw.originY - wpoCamY);
                                    const bool inGlobalFade = (distXY - sw.worldSphere[3]) < 80000.0f;
                                    nextVsmSt.prevSwaying[si] = (inGlobalFade && ((swayCutoff <= 0.0f) || (distXY < swayCutoff))) ? 1u : 0u;
                                }
                            }
                        } else {
                            nextVsmSt.prevSwaying.clear();
                        }
                    }
                    nextVsmSt.valid = true;
                    std::memcpy(nextVsmSt.prevInvLin, curInvLin, sizeof(curInvLin));
                    nextVsmSt.hasPrevLinear = true;
                    nextVsmSt.viewProjRel = vp;
                    nextVsmSt.posAdjust = cascade.posAdjust;
                    nextVsmSt.quadOriginX = quadOriginX;
                    nextVsmSt.quadOriginY = quadOriginY;
                    nextVsmSt.quadW = quadW;
                    nextVsmSt.quadH = quadH;
                    nextVsmSt.reverseDepth = reverseDepth;
                    nextVsmSt.clampedPancake = cascade.clampedPancake;
                    nextVsmSt.enableConeCull = cascade.enableConeCull;
                    nextVsmSt.frontCCW = (rd.FrontCounterClockwise != FALSE);
                    nextVsmSt.errorTexels = errorTexels;
                    nextVsmSt.depthBias = rd.DepthBias;
                    nextVsmSt.depthBiasClamp = rd.DepthBiasClamp;
                    nextVsmSt.slopeScaledDepthBias = rd.SlopeScaledDepthBias;
                    nextVsmSt.activeListCount = activeCount;
                    nextVsmSt.activeListHash = activeHash;
                    nextVsmSt.pendingDirtyMask.fill(0u);
                    commitVsmState = true;
                }
            }
        }

        auto uploadVsmCB = [&](const std::array<std::uint32_t, 8>& mask, std::int32_t sx, std::int32_t sy, float sz) -> bool {
            ShadowVsmCB vcb{};
            std::memcpy(vcb.pageDirtyMask, mask.data(), sizeof(vcb.pageDirtyMask));
            vcb.shiftPxX = sx;
            vcb.shiftPxY = sy;
            vcb.shiftZ = sz;
            vcb.clearDepth = clearDepth;
            vcb.quadOriginX = 0u;
            vcb.quadOriginY = 0u;
            vcb.quadWidth = quadW;
            vcb.quadHeight = quadH;
            D3D11_MAPPED_SUBRESOURCE vm{};
            if (FAILED(ctx->Map(m_vsmCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &vm))) {
                return false;
            }
            std::memcpy(vm.pData, &vcb, sizeof(vcb));
            ctx->Unmap(m_vsmCB.Get(), 0);
            return true;
        };

        VsmQuadTarget* vsmScratch = nullptr;
        auto runVsmPingPongShift = [&]() {
            VsmQuadTarget& qt = m_vsmQuads[cascade.cascadeIndex];
            VsmQuadTarget& scratch = *vsmScratch;
            const D3D11_VIEWPORT localVp{ 0.0f, 0.0f, static_cast<float>(quadW), static_cast<float>(quadH), 0.0f, 1.0f };
            const D3D11_RECT localFull{ 0L, 0L, static_cast<LONG>(quadW), static_cast<LONG>(quadH) };
            ID3D11ShaderResourceView* nullSrv = nullptr;
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            ctx->IASetInputLayout(nullptr);
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
            ctx->HSSetShader(nullptr, nullptr, 0);
            ctx->DSSetShader(nullptr, nullptr, 0);
            ctx->GSSetShader(nullptr, nullptr, 0);
            ctx->RSSetViewports(1, &localVp);
            ctx->RSSetScissorRects(1, &localFull);
            ctx->RSSetState(m_rsFullscreenScissor.Get());
            ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
            ctx->OMSetDepthStencilState(m_dssAlways.Get(), 0u);
            ctx->OMSetRenderTargets(0, nullptr, scratch.dsv.Get());
            ctx->VSSetShader(m_vsVsmFullscreen.Get(), nullptr, 0);
            ctx->PSSetShader(m_psVsmShift.Get(), nullptr, 0);
            ctx->PSSetConstantBuffers(0, 1, m_vsmCB.GetAddressOf());
            ID3D11ShaderResourceView* prevSrv = qt.srv.Get();
            ctx->PSSetShaderResources(0, 1, &prevSrv);
            ctx->Draw(3u, 0u);
            ctx->PSSetShaderResources(0, 1, &nullSrv);
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            std::swap(qt, scratch);
        };

        auto runVsmComposite = [&]() {
            ID3D11ShaderResourceView* nullSrv = nullptr;
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            ctx->IASetInputLayout(nullptr);
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
            ctx->HSSetShader(nullptr, nullptr, 0);
            ctx->DSSetShader(nullptr, nullptr, 0);
            ctx->GSSetShader(nullptr, nullptr, 0);
            ctx->VSSetShader(m_vsVsmFullscreen.Get(), nullptr, 0);
            ctx->PSSetShader(m_psVsmComposite.Get(), nullptr, 0);
            ctx->PSSetConstantBuffers(0, 1, m_vsmCB.GetAddressOf());
            ID3D11ShaderResourceView* cacheSrv = m_vsmQuads[cascade.cascadeIndex].srv.Get();
            ctx->PSSetShaderResources(0, 1, &cacheSrv);
            ctx->RSSetViewports(1, &cascade.viewport);
            ctx->RSSetScissorRects(1, &scissor);
            ctx->RSSetState(m_rsFullscreenScissor.Get());
            ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
            ctx->OMSetDepthStencilState(reverseDepth ? m_dssGreater.Get() : m_dssLess.Get(), 0u);
            ctx->OMSetRenderTargets(0, nullptr, cascade.shadowDSV);
            ctx->Draw(3u, 0u);
            ctx->PSSetShaderResources(0, 1, &nullSrv);
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
        };

        if (slot) {
            ctx->Begin(slot->disjoint.Get());
            ctx->End(slot->begin.Get());
        }

        // ---- VSM-Lite Stationary Fast Path: 0 dirty XY pixels -> skip cull & raster completely! ----------
        if (useVsm && vsmShiftNeeded) {
            vsmScratch = EnsureVsmScratch(quadW, quadH);
            if (!vsmScratch) {
                useVsm = false;
                vsmShiftNeeded = false;
                dirtyPages = totalPages;
                nextVsmSt.valid = false;
                nextVsmSt.accumShiftX = 0;
                nextVsmSt.accumShiftY = 0;
                nextVsmSt.pendingDirtyMask.fill(0u);
                nextVsmSt.prevSwaying.clear();
                nextVsmSt.prevSwayAmp = 0.0f;
                m_vsmStates[cascade.cascadeIndex].valid = false;
                m_vsmStates[cascade.cascadeIndex].pendingDirtyMask.fill(0u);
                m_vsmStates[cascade.cascadeIndex].prevSwaying.clear();
                m_vsmStates[cascade.cascadeIndex].prevSwayAmp = 0.0f;
            }
        }
        if (useVsm && dirtyPages == 0u) {
            if (!uploadVsmCB(evictMask, vsmShiftX, vsmShiftY, 0.0f)) {
                if (slot) {
                    ctx->End(slot->end.Get());
                    ctx->End(slot->disjoint.Get());
                }
                return false;
            }
            if (slot && slot->afterCull) {
                ctx->End(slot->afterCull.Get());
            }
            std::uint32_t fastDraws = 1u;
            if (vsmShiftNeeded) {
                runVsmPingPongShift();
                ++fastDraws;
            }
            runVsmComposite();
            if (commitVsmState) {
                vsmSt = nextVsmSt;
            }
            RecordFrameActivity(cascade.sourceFrame, false, true, false);
            if (slot) {
                ctx->End(slot->end.Get());
                ctx->End(slot->disjoint.Get());
                slot->partial = {};
                slot->partial.sourceFrame = cascade.sourceFrame;
                slot->partial.sourcePass = cascade.sourcePass;
                slot->partial.activeCount = activeCount;
                slot->partial.totalInstances = m_instanceCount;
                slot->partial.indirectDraws = fastDraws;
                slot->partial.vsmDirtyPages = 0u;
                slot->partial.vsmCachedPages = totalPages;
                slot->partial.vsmCacheHit = true;
                slot->partial.dagMode = true;
                slot->dagMode = true;
                slot->vsmSkipReadback = true;
                slot->sequence = ++ring.submitted;
                slot->sceneGeneration = m_sceneGeneration;
                slot->pending = true;
                ring.next = (ring.next + 1u) % kQueryRingSize;
            }
            if (outStats) {
                if (slot && ResolveSlot(cascade.cascadeIndex, *slot, true)) {
                    *outStats = ring.latest;
                } else {
                    outStats->totalInstances = m_instanceCount;
                    outStats->indirectDraws = fastDraws;
                    outStats->vsmDirtyPages = 0u;
                    outStats->vsmCachedPages = totalPages;
                    outStats->vsmCacheHit = true;
                    outStats->dagMode = true;
                }
            }
            return true;
        }

        // ---- Track A M2A: SW micro-tri shadow depth raster eligibility -----------------------------------
        const bool useSwRaster = cascade.enableSwRaster && isOrtho && !cascade.isParabolic &&
            quadW <= 1024u && quadH <= 1024u &&
            EnsureSwRasterResources(quadW, quadH, nullptr);
        const std::uint32_t swCap = useSwRaster
            ? (m_dagTestSurvivorCap != 0u ? std::min(m_dagSwSurvivorCapacity, m_dagTestSurvivorCap) : m_dagSwSurvivorCapacity)
            : 0u;

        ShadowDagCascadeCB ccb{};
        ccb.viewProjRel = vp;
        ccb.posAdjust[0] = cascade.posAdjust.x;
        ccb.posAdjust[1] = cascade.posAdjust.y;
        ccb.posAdjust[2] = cascade.posAdjust.z;
        ccb.clampedPancake = cascade.clampedPancake ? 1u : 0u;
        for (int p = 0; p < 6; ++p) {
            ccb.clipPlanes[p] = cascade.clipPlanes[p];
        }
        // Keep group/cluster frustum culling enabled even when activeCount > 0 (CSShadowDagInstanceCull skips
        // instance-level rejection when ActiveIndexCount > 0 so Skyrim-selected casters are never over-culled).
        ccb.hasClipPlanes = cascade.hasClipPlanes ? 1u : 0u;
        ccb.activeIndexCount = activeCount;
        ccb.activeDispatchRowGroups = dispatchRowGroups;
        ccb.isParabolic = cascade.isParabolic ? 1u : 0u;
        ccb.parabolaParam[0] = cascade.parabolaParam.x;
        ccb.parabolaParam[1] = cascade.parabolaParam.y;
        ccb.errorTexels = errorTexels;
        ccb.zNear = 1.0f;
        std::memcpy(ccb.pageDirtyMask, evictMask.data(), sizeof(ccb.pageDirtyMask));
        std::memcpy(ccb.vsmExposeRect0, exposeRect0.data(), sizeof(ccb.vsmExposeRect0));
        std::memcpy(ccb.vsmExposeRect1, exposeRect1.data(), sizeof(ccb.vsmExposeRect1));
        if (useVsm) {
            ccb.swClipRect[0] = 0;
            ccb.swClipRect[1] = 0;
            ccb.swClipRect[2] = static_cast<std::int32_t>(quadW) - 1;
            ccb.swClipRect[3] = static_cast<std::int32_t>(quadH) - 1;
        } else {
            const LONG l0 = std::clamp<LONG>(scissor.left - static_cast<LONG>(quadOriginX), 0L, static_cast<LONG>(quadW));
            const LONG t0 = std::clamp<LONG>(scissor.top - static_cast<LONG>(quadOriginY), 0L, static_cast<LONG>(quadH));
            const LONG r0 = std::clamp<LONG>(scissor.right - static_cast<LONG>(quadOriginX), 0L, static_cast<LONG>(quadW));
            const LONG b0 = std::clamp<LONG>(scissor.bottom - static_cast<LONG>(quadOriginY), 0L, static_cast<LONG>(quadH));
            ccb.swClipRect[0] = static_cast<std::int32_t>(l0);
            ccb.swClipRect[1] = static_cast<std::int32_t>(t0);
            ccb.swClipRect[2] = static_cast<std::int32_t>(r0) - 1;
            ccb.swClipRect[3] = static_cast<std::int32_t>(b0) - 1;
        }
        ccb.quadWidth = static_cast<float>(quadW);
        ccb.quadHeight = static_cast<float>(quadH);
        ccb.swMaxClusterExtentPx = std::isfinite(cascade.swMaxClusterExtentPx)
            ? std::clamp(cascade.swMaxClusterExtentPx, 4.0f, 64.0f) : 12.0f;
        const bool vsmPartial = useVsm && (dirtyPages < totalPages);
        ccb.swFlags = (useSwRaster ? kSwFlagEnable : 0u) |
                      (vsmPartial ? kSwFlagVsmMask : 0u) |
                      ((vsmPartial && evictPages > 0u) ? kSwFlagVsmPageMask : 0u) |
                      (reverseDepth ? kSwFlagReverseZ : 0u) |
                      (rd.FrontCounterClockwise ? kSwFlagFrontCCW : 0u);
        ccb.depthBias = static_cast<float>(rd.DepthBias);
        ccb.depthBiasClamp = rd.DepthBiasClamp;
        ccb.slopeScaledDepthBias = rd.SlopeScaledDepthBias;
        ccb.swSurvivorCapacity = swCap;
        const float windAmp = (std::isfinite(cascade.treeWind.z) && cascade.treeWind.z > 0.0f) ? cascade.treeWind.z : 0.0f;
        const bool useDagWpo = !m_dagSwayInstances.empty() && windAmp > 0.0f && EnsureDagWpoShaders(nullptr);

        DirectX::XMVECTOR det{};
        const DirectX::XMMATRIX invVp = DirectX::XMMatrixInverse(&det, DirectX::XMLoadFloat4x4(&vp));
        const bool invValid = std::abs(DirectX::XMVectorGetX(det)) > 1e-30f;

        if (cascade.isParabolic) {
            DirectX::XMFLOAT3 eyeRel{ 0.0f, 0.0f, 0.0f };
            if (invValid) {
                const DirectX::XMVECTOR h = DirectX::XMVector4Transform(DirectX::XMVectorSet(0.0f, 0.0f, 0.0f, 1.0f), invVp);
                const float w = DirectX::XMVectorGetW(h);
                if (std::abs(w) > 1e-6f) {
                    DirectX::XMStoreFloat3(&eyeRel, DirectX::XMVectorScale(h, 1.0f / w));
                }
            }
            ccb.lightEyeWorld[0] = eyeRel.x + cascade.posAdjust.x;
            ccb.lightEyeWorld[1] = eyeRel.y + cascade.posAdjust.y;
            ccb.lightEyeWorld[2] = eyeRel.z + cascade.posAdjust.z;
            ccb.orthoErrorWorld = 0.0f;
            ccb.perspProjScale = 0.5f * std::min(cascade.viewport.Width, cascade.viewport.Height);
            ccb.enableConeCull = 0u;
        } else if (isOrtho) {
            const float invW44 = 1.0f / std::abs(vp._44);
            const float sx = std::hypot(vp._11, vp._21, vp._31) * invW44 * (0.5f * cascade.viewport.Width);
            const float sy = std::hypot(vp._12, vp._22, vp._32) * invW44 * (0.5f * cascade.viewport.Height);
            const float maxScale = std::max(sx, sy);
            ccb.orthoErrorWorld = (maxScale > 1e-9f) ? (errorTexels / maxScale) : 1e-3f;
            ccb.lightEyeWorld[0] = cascade.posAdjust.x;
            ccb.lightEyeWorld[1] = cascade.posAdjust.y;
            ccb.lightEyeWorld[2] = cascade.posAdjust.z;
            if (invValid) {
                auto unproj = [&](float x, float y, float z) {
                    const DirectX::XMVECTOR h = DirectX::XMVector4Transform(DirectX::XMVectorSet(x, y, z, 1.0f), invVp);
                    return DirectX::XMVectorDivide(h, DirectX::XMVectorSplatW(h));
                };
                const DirectX::XMVECTOR p0 = unproj(0.0f, 0.0f, 0.0f);
                const DirectX::XMVECTOR p1 = unproj(0.25f, 0.0f, 0.0f);
                const DirectX::XMVECTOR p2 = unproj(0.0f, 0.25f, 0.0f);
                const DirectX::XMVECTOR pFar = unproj(0.0f, 0.0f, 0.5f);
                const DirectX::XMVECTOR ray = DirectX::XMVector3Normalize(
                    reverseDepth ? DirectX::XMVectorSubtract(p0, pFar) : DirectX::XMVectorSubtract(pFar, p0));
                const DirectX::XMVECTOR n = DirectX::XMVector3Cross(
                    DirectX::XMVectorSubtract(p1, p0), DirectX::XMVectorSubtract(p2, p0));
                const bool projFrontCCW = DirectX::XMVectorGetX(DirectX::XMVector3Dot(n, DirectX::XMVectorNegate(ray))) > 0.0f;
                DirectX::XMFLOAT3 rayF{};
                DirectX::XMStoreFloat3(&rayF, ray);
                ccb.lightRayDir[0] = rayF.x;
                ccb.lightRayDir[1] = rayF.y;
                ccb.lightRayDir[2] = rayF.z;
                ccb.enableConeCull = (cascade.enableConeCull && (static_cast<bool>(rd.FrontCounterClockwise) == projFrontCCW)) ? 1u : 0u;
            }
        } else {
            const DirectX::XMFLOAT3 eyeRel = PerspectiveEyeFromViewProj(vp);
            ccb.lightEyeWorld[0] = eyeRel.x + cascade.posAdjust.x;
            ccb.lightEyeWorld[1] = eyeRel.y + cascade.posAdjust.y;
            ccb.lightEyeWorld[2] = eyeRel.z + cascade.posAdjust.z;
            const DirectX::XMVECTOR c0 = DirectX::XMVectorSet(vp._11, vp._21, vp._31, 0.0f);
            const DirectX::XMVECTOR c1 = DirectX::XMVectorSet(vp._12, vp._22, vp._32, 0.0f);
            const DirectX::XMVECTOR c3 = DirectX::XMVectorSet(vp._14, vp._24, vp._34, 0.0f);
            const float len3 = DirectX::XMVectorGetX(DirectX::XMVector3Length(c3));
            float projScale = 0.5f * std::max(cascade.viewport.Width, cascade.viewport.Height);
            if (len3 > 1e-6f) {
                const DirectX::XMVECTOR fwd = DirectX::XMVectorScale(c3, 1.0f / len3);
                const DirectX::XMVECTOR u0 = DirectX::XMVectorSubtract(c0, DirectX::XMVectorScale(fwd, DirectX::XMVectorGetX(DirectX::XMVector3Dot(c0, fwd))));
                const DirectX::XMVECTOR u1 = DirectX::XMVectorSubtract(c1, DirectX::XMVectorScale(fwd, DirectX::XMVectorGetX(DirectX::XMVector3Dot(c1, fwd))));
                const float ux = DirectX::XMVectorGetX(DirectX::XMVector3Length(u0)) / len3;
                const float uy = DirectX::XMVectorGetX(DirectX::XMVector3Length(u1)) / len3;
                projScale = 0.5f * std::max(cascade.viewport.Width * ux, cascade.viewport.Height * uy);
            }
            ccb.perspProjScale = std::max(projScale, 1.0f);
            ccb.orthoErrorWorld = 0.0f;
            const float c2Len = std::hypot(vp._13, vp._23, vp._33);
            if (c2Len > 1e-6f) {
                const float distNear = std::abs(vp._13 * eyeRel.x + vp._23 * eyeRel.y + vp._33 * eyeRel.z + vp._43) / c2Len;
                if (std::isfinite(distNear) && distNear > 1.0f) {
                    ccb.zNear = distNear;
                }
            }
            if (invValid) {
                auto unproj = [&](float x, float y) {
                    const DirectX::XMVECTOR h = DirectX::XMVector4Transform(DirectX::XMVectorSet(x, y, 0.5f, 1.0f), invVp);
                    return DirectX::XMVectorDivide(h, DirectX::XMVectorSplatW(h));
                };
                const DirectX::XMVECTOR p0 = unproj(0.0f, 0.0f);
                const DirectX::XMVECTOR p1 = unproj(0.25f, 0.0f);
                const DirectX::XMVECTOR p2 = unproj(0.0f, 0.25f);
                const DirectX::XMVECTOR n = DirectX::XMVector3Cross(
                    DirectX::XMVectorSubtract(p1, p0), DirectX::XMVectorSubtract(p2, p0));
                const bool projFrontCCW = DirectX::XMVectorGetX(DirectX::XMVector3Dot(
                    n, DirectX::XMVectorSubtract(DirectX::XMLoadFloat3(&eyeRel), p0))) > 0.0f;
                ccb.enableConeCull = (cascade.enableConeCull && (static_cast<bool>(rd.FrontCounterClockwise) == projFrontCCW)) ? 1u : 0u;
            }
        }

        ID3D11Buffer* activeCascadeCB = useDagWpo ? m_dagWpoCascadeCB.Get() : m_dagCascadeCB.Get();
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(ctx->Map(activeCascadeCB, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            if (slot) {
                ctx->End(slot->end.Get());
                ctx->End(slot->disjoint.Get());
            }
            return false;
        }
        if (useDagWpo) {
            ShadowDagCascadeWpoCB wcb{};
            wcb.base = ccb;
            const float wpoCamX = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.x : cascade.posAdjust.x;
            const float wpoCamY = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.y : cascade.posAdjust.y;
            wcb.treeWind[0] = cascade.treeWind.x;
            wcb.treeWind[1] = cascade.treeWind.y;
            wcb.treeWind[2] = windAmp;
            wcb.treeWind[3] = cascade.treeWind.w;
            wcb.wpoCameraAndCutoff[0] = wpoCamX;
            wcb.wpoCameraAndCutoff[1] = wpoCamY;
            wcb.wpoCameraAndCutoff[2] = (std::isfinite(cascade.treeSwayDisableDistance) && cascade.treeSwayDisableDistance > 0.0f)
                ? cascade.treeSwayDisableDistance : 0.0f;
            wcb.wpoCameraAndCutoff[3] = 0.0f;
            std::memcpy(mapped.pData, &wcb, sizeof(wcb));
        } else {
            std::memcpy(mapped.pData, &ccb, sizeof(ccb));
        }
        ctx->Unmap(activeCascadeCB, 0);

        // ---- Cluster-DAG cull + index emit (+ optional M2 SW micro-tri shadow raster) --------------------
        const UINT zero[4] = { 0u, 0u, 0u, 0u };
        ctx->ClearUnorderedAccessViewUint(m_dagCountersUav.Get(), zero);
        ctx->ClearUnorderedAccessViewUint(m_dagArgsUav.Get(), zero);
        if (useSwRaster && (!m_swDepthClean || m_swDepthClearBits != clearBits)) {
            const UINT swClear[4] = { clearBits, clearBits, clearBits, clearBits };
            ctx->ClearUnorderedAccessViewUint(m_swDepthUav.Get(), swClear);
            m_swDepthClearBits = clearBits;
            m_swDepthClean = true;
        }

        ID3D11Buffer* csCbs[2] = { m_dagSceneCB.Get(), activeCascadeCB };
        ctx->CSSetConstantBuffers(0, 2, csCbs);

        // Pass 1: CSShadowDagInstanceCull -> GroupChunks (u0)
        ID3D11ShaderResourceView* srvsP1[11] = {
            m_dagInstancesSrv.Get(), m_dagAssetsSrv.Get(), m_hiddenMaskSrv.Get(), m_dagLevelsSrv.Get(),
            m_dagSortedGroupsSrv.Get(), m_dagGroupsSrv.Get(),
            activeCount > 0 ? m_activeIndicesSrv.Get() : nullptr,
            m_dagClustersSrv.Get(), m_dagMaterialsSrv.Get(), m_dagPackedTrisSrv.Get(), nullptr
        };
        ID3D11UnorderedAccessView* uavsP1[5] = {
            m_dagGroupChunksUav.Get(), m_dagCountersUav.Get(), m_dagArgsUav.Get(), nullptr, nullptr
        };
        ctx->CSSetShaderResources(0, 11, srvsP1);
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP1, nullptr);
        ctx->CSSetShader(useDagWpo ? m_csDagInstCullWpo.Get() : m_csDagInstCull.Get(), nullptr, 0);
        ctx->Dispatch(dispatchX, dispatchY, 1);

        // Pass 2: CSShadowDagBuildGroupArgs -> DagIndirectArgs[64]
        ctx->CSSetShader(m_csDagBuildGroupArgs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);

        // Pass 3: CSShadowDagGroupClusterCull: GroupChunksSrv (t10) -> HwSurvivors (u0) + SwSurvivors (u4).
        // Unbind m_dagArgsUav (u2) before DispatchIndirect to avoid D3D11 UAV/indirect-arg hazards.
        ID3D11UnorderedAccessView* uavsP3[5] = {
            m_dagSurvivorsUav.Get(), m_dagCountersUav.Get(), nullptr, nullptr,
            useSwRaster ? m_dagSwSurvivorsUav.Get() : nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP3, nullptr);
        ID3D11ShaderResourceView* chunksSrv = m_dagGroupChunksSrv.Get();
        ctx->CSSetShaderResources(10, 1, &chunksSrv);
        ctx->CSSetShader(useDagWpo ? m_csDagGroupClusterCullWpo.Get() : m_csDagGroupClusterCull.Get(), nullptr, 0);
        ctx->DispatchIndirect(m_dagArgs.Get(), 64u);

        // Pass 4: CSShadowDagPrefixAndArgs -> Draw[0,20,40] + Emit[64] + Retry[80] + SwDispatch[96] + SwCopy[112]
        ID3D11ShaderResourceView* nullSrv1 = nullptr;
        ctx->CSSetShaderResources(10, 1, &nullSrv1);
        ID3D11UnorderedAccessView* uavsP4[5] = {
            nullptr, m_dagCountersUav.Get(), m_dagArgsUav.Get(), nullptr, nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP4, nullptr);
        ctx->CSSetShader(m_csDagPrefixArgs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);

        // Pass 5: CSShadowDagCoarseFallback (0 groups on normal frames; root-only crack-free fallback on overflow).
        ID3D11UnorderedAccessView* uavsP5[5] = {
            m_dagSurvivorsUav.Get(), m_dagCountersUav.Get(), nullptr, nullptr, nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP5, nullptr);
        ctx->CSSetShader(useDagWpo ? m_csDagCoarseFallbackWpo.Get() : m_csDagCoarseFallback.Get(), nullptr, 0);
        ctx->DispatchIndirect(m_dagArgs.Get(), 80u);

        // Pass 6: CSShadowDagFinalizeRetry (immediate 1-thread no-op when normal pass succeeded).
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP4, nullptr);
        ctx->CSSetShader(m_csDagFinalizeRetry.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);

        // Pass 7: CSShadowDagEmitIndices: SurvivorsSrv (t10) -> VisibleShadowIndices (u3).
        ID3D11UnorderedAccessView* uavsP7[5] = {
            nullptr, m_dagCountersUav.Get(), nullptr, m_dagVisibleIndicesUav.Get(), nullptr
        };
        ctx->CSSetUnorderedAccessViews(0, 5, uavsP7, nullptr);
        ID3D11ShaderResourceView* survSrv = m_dagSurvivorsSrv.Get();
        ctx->CSSetShaderResources(10, 1, &survSrv);
        ctx->CSSetShader(m_csDagEmitIndices.Get(), nullptr, 0);
        ctx->DispatchIndirect(m_dagArgs.Get(), 64u);

        // Strict CS unbind before SW raster or IA / VS bind
        ID3D11UnorderedAccessView* nullUavs[5] = {};
        ID3D11ShaderResourceView* nullSrvs[11] = {};
        ID3D11Buffer* nullCbs[2] = {};
        ctx->CSSetUnorderedAccessViews(0, 5, nullUavs, nullptr);
        ctx->CSSetShaderResources(0, 11, nullSrvs);
        if (slot && slot->afterCull) {
            ctx->End(slot->afterCull.Get());
        }

        // ---- Track A M2A: SW Compute Micro-Tri Shadow Depth Raster (measured as Draw time!) --------------
        if (useSwRaster) {
            m_swDepthClean = false;
            ID3D11ShaderResourceView* swSrvs[6] = {
                m_dagSwSurvivorsSrv.Get(), m_dagInstancesSrv.Get(), m_dagClustersSrv.Get(),
                m_dagVerticesSrv.Get(), m_dagPackedTrisSrv.Get(), m_dagCountersSrv.Get()
            };
            ID3D11UnorderedAccessView* swUav = m_swDepthUav.Get();
            ctx->CSSetShaderResources(0, 6, swSrvs);
            ctx->CSSetUnorderedAccessViews(0, 1, &swUav, nullptr);
            ctx->CSSetShader(m_csSwRaster.Get(), nullptr, 0);
            ctx->DispatchIndirect(m_dagArgs.Get(), 96u);
            ctx->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);
            ctx->CSSetShaderResources(0, 6, nullSrvs);
        }
        ctx->CSSetConstantBuffers(0, 2, nullCbs);
        ctx->CSSetShader(nullptr, nullptr, 0);

        // ---- VSM-Lite cache preparation (shift surviving pixels and/or clear dirty 64x64 pages) ----------
        ID3D11DepthStencilView* targetDsv = cascade.shadowDSV;
        D3D11_VIEWPORT targetVp = cascade.viewport;
        std::array<D3D11_RECT, 2> drawScissors{ scissor, scissor };
        std::uint32_t drawScissorCount = 1u;
        std::uint32_t draws = 0;

        if (useVsm) {
            if (!uploadVsmCB(evictMask, vsmShiftX, vsmShiftY, 0.0f)) {
                if (slot) {
                    ctx->End(slot->end.Get());
                    ctx->End(slot->disjoint.Get());
                }
                return false;
            }
            targetVp = { 0.0f, 0.0f, static_cast<float>(quadW), static_cast<float>(quadH), 0.0f, 1.0f };
            const D3D11_RECT localFull{ 0L, 0L, static_cast<LONG>(quadW), static_cast<LONG>(quadH) };
            drawScissors[0] = localFull;
            drawScissors[1] = localFull;

            if (dirtyPages >= totalPages) {
                // Full invalidation: hardware Fast-Z clear of this cascade's dedicated texture.
                ctx->ClearDepthStencilView(m_vsmQuads[cascade.cascadeIndex].dsv.Get(), D3D11_CLEAR_DEPTH, clearDepth, 0);
            } else if (vsmShiftNeeded) {
                // Zero-copy ping-pong shift: PSShadowVsmShift reads prev qt.srv and writes m_vsmScratch.dsv, then swaps!
                runVsmPingPongShift();
                ++draws;
            } else {
                // Clear ONLY evicted dirty 64x64 pages (no pan).
                ctx->IASetInputLayout(nullptr);
                ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
                ctx->HSSetShader(nullptr, nullptr, 0);
                ctx->DSSetShader(nullptr, nullptr, 0);
                ctx->GSSetShader(nullptr, nullptr, 0);
                ctx->RSSetViewports(1, &targetVp);
                ctx->RSSetScissorRects(1, &localFull);
                ctx->RSSetState(m_rsFullscreenScissor.Get());
                ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
                ctx->OMSetDepthStencilState(m_dssAlways.Get(), 0u);
                ctx->OMSetRenderTargets(0, nullptr, m_vsmQuads[cascade.cascadeIndex].dsv.Get());
                ctx->VSSetShader(m_vsVsmClearPages.Get(), nullptr, 0);
                ctx->VSSetConstantBuffers(0, 1, m_vsmCB.GetAddressOf());
                ctx->PSSetShader(nullptr, nullptr, 0);
                ctx->Draw(256u * 6u, 0u);
                ++draws;
            }
            targetDsv = m_vsmQuads[cascade.cascadeIndex].dsv.Get();

            if (dirtyPages < totalPages) {
                if (evictPages == 0u) {
                    // Pure pan: up to 2 pixel-exact disjoint exposed border strips (zero clean-pixel fill!).
                    drawScissorCount = 0u;
                    if (exposeRect0[0] < exposeRect0[2] && exposeRect0[1] < exposeRect0[3]) {
                        drawScissors[drawScissorCount++] = {
                            static_cast<LONG>(exposeRect0[0]), static_cast<LONG>(exposeRect0[1]),
                            static_cast<LONG>(exposeRect0[2]), static_cast<LONG>(exposeRect0[3])
                        };
                    }
                    if (exposeRect1[0] < exposeRect1[2] && exposeRect1[1] < exposeRect1[3]) {
                        drawScissors[drawScissorCount++] = {
                            static_cast<LONG>(exposeRect1[0]), static_cast<LONG>(exposeRect1[1]),
                            static_cast<LONG>(exposeRect1[2]), static_cast<LONG>(exposeRect1[3])
                        };
                    }
                    if (drawScissorCount == 0u) {
                        drawScissors[0] = localFull;
                        drawScissorCount = 1u;
                    }
                } else if (exposedPx == 0u) {
                    drawScissorCount = VsmBuildDirtyScissorRects(evictMask, 0u, 0u, quadW, quadH, drawScissors);
                    if (drawScissorCount == 0u) {
                        drawScissors[0] = localFull;
                        drawScissorCount = 1u;
                    }
                } else {
                    // Combined pan + localized eviction: tight bounding scissor enclosing both.
                    LONG bx0 = static_cast<LONG>(quadW), by0 = static_cast<LONG>(quadH), bx1 = 0L, by1 = 0L;
                    auto expand = [&](LONG x0, LONG y0, LONG x1, LONG y1) {
                        if (x0 < x1 && y0 < y1) {
                            bx0 = std::min(bx0, x0); by0 = std::min(by0, y0);
                            bx1 = std::max(bx1, x1); by1 = std::max(by1, y1);
                        }
                    };
                    expand(static_cast<LONG>(exposeRect0[0]), static_cast<LONG>(exposeRect0[1]),
                           static_cast<LONG>(exposeRect0[2]), static_cast<LONG>(exposeRect0[3]));
                    expand(static_cast<LONG>(exposeRect1[0]), static_cast<LONG>(exposeRect1[1]),
                           static_cast<LONG>(exposeRect1[2]), static_cast<LONG>(exposeRect1[3]));
                    for (std::uint32_t r = 0u; r < numRows; ++r) {
                        for (std::uint32_t c = 0u; c < numCols; ++c) {
                            if (VsmGetPageBit(evictMask, c, r)) {
                                expand(static_cast<LONG>(c * pageW), static_cast<LONG>(r * pageH),
                                       static_cast<LONG>(std::min((c + 1u) * pageW, quadW)),
                                       static_cast<LONG>(std::min((r + 1u) * pageH, quadH)));
                            }
                        }
                    }
                    drawScissors[0] = (bx0 < bx1 && by0 < by1) ? D3D11_RECT{ bx0, by0, bx1, by1 } : localFull;
                    drawScissorCount = 1u;
                }
            }
        }

        // ---- Merge SW raster depth into targetDsv via self-clearing 64x64 tile copy (0 instances if sw==0) --
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->HSSetShader(nullptr, nullptr, 0);
        ctx->DSSetShader(nullptr, nullptr, 0);
        ctx->GSSetShader(nullptr, nullptr, 0);
        ctx->RSSetViewports(1, &targetVp);
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);

        if (useSwRaster) {
            ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
            ctx->VSSetShader(m_vsSwCopyTiles.Get(), nullptr, 0);
            ctx->PSSetShader(m_psSwDepthCopy.Get(), nullptr, 0);
            ctx->VSSetConstantBuffers(1, 1, &activeCascadeCB);
            ctx->PSSetConstantBuffers(1, 1, &activeCascadeCB);
            ID3D11ShaderResourceView* countersSrv = m_dagCountersSrv.Get();
            ctx->VSSetShaderResources(0, 1, &countersSrv);
            ctx->RSSetState(m_rsFullscreenScissor.Get());
            ctx->OMSetDepthStencilState(reverseDepth ? m_dssGreater.Get() : m_dssLess.Get(), 0u);
            ID3D11UnorderedAccessView* swUav = m_swDepthUav.Get();
            ctx->OMSetRenderTargetsAndUnorderedAccessViews(0, nullptr, targetDsv, 1, 1, &swUav, nullptr);
            for (std::uint32_t r = 0u; r < drawScissorCount; ++r) {
                ctx->RSSetScissorRects(1, &drawScissors[r]);
                ctx->DrawInstancedIndirect(m_dagArgs.Get(), 112u);
                ++draws;
            }
            ID3D11UnorderedAccessView* nullPsUav = nullptr;
            ctx->OMSetRenderTargetsAndUnorderedAccessViews(0, nullptr, targetDsv, 1, 1, &nullPsUav, nullptr);
            ctx->VSSetShaderResources(0, 1, nullSrvs);
            m_swDepthClean = true;
        } else {
            ctx->OMSetRenderTargets(0, nullptr, targetDsv);
        }

        // ---- Indexed 3-bucket HW shadow draw -------------------------------------------------------------
        ctx->IASetIndexBuffer(m_dagVisibleIndices.Get(), DXGI_FORMAT_R32_UINT, 0);
        ID3D11ShaderResourceView* vsSrvs[6] = {
            m_dagInstancesSrv.Get(), m_dagClustersSrv.Get(), m_dagVerticesSrv.Get(),
            m_dagMaterialsSrv.Get(), m_dagSurvivorsSrv.Get(), m_dagAssetsSrv.Get()
        };
        ctx->VSSetShaderResources(0, 6, vsSrvs);
        ctx->VSSetConstantBuffers(1, 1, &activeCascadeCB);
        ctx->OMSetDepthStencilState(cascade.liveCascadeDSS ? cascade.liveCascadeDSS : m_defaultDss.Get(),
            cascade.liveCascadeDSS ? cascade.stencilRef : 0u);

        ID3D11VertexShader* vsDepth = useDagWpo ? m_vsDagDepthWpo.Get() : m_vsDagDepth.Get();
        ID3D11VertexShader* vsAlpha = useDagWpo ? m_vsDagAlphaWpo.Get() : m_vsDagAlpha.Get();
        ID3D11VertexShader* vsPbDepth = useDagWpo ? m_vsDagParabolicDepthWpo.Get() : m_vsDagParabolicDepth.Get();
        ID3D11VertexShader* vsPbAlpha = useDagWpo ? m_vsDagParabolicAlphaWpo.Get() : m_vsDagParabolicAlpha.Get();

        bool alphaBound = false;
        for (std::uint32_t b = 0; b < kBucketCount; ++b) {
            if (!m_dagBucketUsed[b]) {
                continue;
            }
            ctx->RSSetState(b == 0u ? rsBack : rsNone);
            if (b == 2u) {
                ID3D11ShaderResourceView* atlas[] = {
                    m_atlasSrv ? m_atlasSrv.Get() : m_whiteAtlasSrv.Get(),
                    m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_whiteAtlasSrv.Get()
                };
                ctx->VSSetShader(cascade.isParabolic ? vsPbAlpha : vsAlpha, nullptr, 0);
                ctx->PSSetShader(m_psDagAlpha.Get(), nullptr, 0);
                ctx->PSSetShaderResources(10, 2, atlas);
                ctx->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
                alphaBound = true;
            } else {
                ctx->VSSetShader(cascade.isParabolic ? vsPbDepth : vsDepth, nullptr, 0);
                ctx->PSSetShader(nullptr, nullptr, 0);
            }
            for (std::uint32_t r = 0u; r < drawScissorCount; ++r) {
                ctx->RSSetScissorRects(1, &drawScissors[r]);
                ctx->DrawIndexedInstancedIndirect(m_dagArgs.Get(), b * 20u);
                ++draws;
            }
        }

        ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
        ctx->VSSetShaderResources(0, 6, nullSrvs);
        if (alphaBound) {
            ctx->PSSetShaderResources(10, 2, nullSrvs);
        }
        ctx->OMSetRenderTargets(0, nullptr, nullptr);

        // ---- Composite updated VSM-Lite quadrant into Skyrim's shadow atlas DSV --------------------------
        if (useVsm) {
            runVsmComposite();
            ++draws;
        }
        if (commitVsmState) {
            // Never commit a redraw as valid without a query slot to monitor overflow readback.
            if (useVsm && !slot) {
                nextVsmSt.valid = false;
            }
            vsmSt = nextVsmSt;
        }

        if (slot) {
            ctx->End(slot->end.Get());
            D3D11_BOX box{ 0u, 0u, 0u, kDagCounterReadbackBytes, 1u, 1u };
            ctx->CopySubresourceRegion(slot->counters.Get(), 0, 0, 0, 0, m_dagCounters.Get(), 0, &box);
            ctx->End(slot->disjoint.Get());
            slot->partial = {};
            slot->partial.sourceFrame = cascade.sourceFrame;
            slot->partial.sourcePass = cascade.sourcePass;
            slot->partial.activeCount = activeCount;
            slot->partial.totalInstances = m_instanceCount;
            slot->partial.indirectDraws = draws;
            slot->partial.vsmDirtyPages = useVsm ? dirtyPages : totalPages;
            slot->partial.vsmCachedPages = useVsm ? (totalPages - std::min(dirtyPages, totalPages)) : 0u;
            slot->partial.vsmCacheHit = false;
            slot->partial.dagMode = true;
            slot->dagMode = true;
            slot->vsmSkipReadback = false;
            slot->sequence = ++ring.submitted;
            slot->sceneGeneration = m_sceneGeneration;
            slot->pending = true;
            ring.next = (ring.next + 1u) % kQueryRingSize;
        }

        if (outStats) {
            if (slot && ResolveSlot(cascade.cascadeIndex, *slot, true)) {
                *outStats = ring.latest;
            } else {
                outStats->totalInstances = m_instanceCount;
                outStats->indirectDraws = draws;
                outStats->vsmDirtyPages = useVsm ? dirtyPages : totalPages;
                outStats->vsmCachedPages = useVsm ? (totalPages - std::min(dirtyPages, totalPages)) : 0u;
                outStats->dagMode = true;
            }
        }
        RecordFrameActivity(cascade.sourceFrame, useSwRaster, useVsm, false);
        return true;
    }

    // =========================================================================================
    // Track A M3: Multi-View Single-Pass Culling (1..4 ortho cascades or VR stereo perspective)
    // =========================================================================================
    bool ShadowCascadeBatcher::EnsureMultiViewStaticBuffers(std::string* outError)
    {
        if (m_mvCB && m_mvCounters && m_mvCountersUav && m_mvArgs && m_mvArgsUav && m_mvSlots[0].disjoint) {
            return true;
        }
        ID3D11Device* dev = m_device.Get();
        HRESULT hr = m_mvCB ? S_OK : CreateConstantBuffer(dev, sizeof(ShadowMultiViewCB), nullptr, true, m_mvCB);
        if (SUCCEEDED(hr) && !m_mvCounters) {
            hr = CreateRawUavBuffer(dev, kMvCounterBytes, 0u, m_mvCounters, m_mvCountersUav);
        }
        if (SUCCEEDED(hr) && !m_mvArgs) {
            hr = CreateRawUavBuffer(dev, kMvArgsBytes, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, m_mvArgs, m_mvArgsUav);
        }
        for (MvQuerySlot& slot : m_mvSlots) {
            if (FAILED(hr)) {
                break;
            }
            if (!slot.disjoint) {
                D3D11_QUERY_DESC qd{};
                qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
                hr = dev->CreateQuery(&qd, slot.disjoint.ReleaseAndGetAddressOf());
                qd.Query = D3D11_QUERY_TIMESTAMP;
                if (SUCCEEDED(hr)) {
                    hr = dev->CreateQuery(&qd, slot.begin.ReleaseAndGetAddressOf());
                }
                if (SUCCEEDED(hr)) {
                    hr = dev->CreateQuery(&qd, slot.afterCull.ReleaseAndGetAddressOf());
                }
                for (std::uint32_t v = 0; v < kMaxMultiViews && SUCCEEDED(hr); ++v) {
                    hr = dev->CreateQuery(&qd, slot.afterView[v].ReleaseAndGetAddressOf());
                }
                if (SUCCEEDED(hr)) {
                    D3D11_BUFFER_DESC bd{};
                    bd.ByteWidth = kMvCounterReadbackBytes;
                    bd.Usage = D3D11_USAGE_STAGING;
                    bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                    hr = dev->CreateBuffer(&bd, nullptr, slot.counters.ReleaseAndGetAddressOf());
                }
            }
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create Multi-View shadow static buffers: " + HrToString(hr));
            return false;
        }
        RecomputeAuxBytes();
        return true;
    }

    bool ShadowCascadeBatcher::EnsureMultiViewResources(std::uint32_t /*viewCount*/, std::string* outError)
    {
        if (!m_initialized || !m_device || m_shaderDir.empty()) {
            return false;
        }
        if (!m_mvShadersCompiled) {
            if (!m_allowSyncM2M3Compile) {
                return false;
            }
            ID3D11Device* dev = m_device.Get();
            std::vector<std::uint8_t> dxbc;
            auto compile = [&](const char* entry) -> bool {
                return D3D11NaniteRenderer::CompileCachedShaderFile(
                    m_shaderDir, L"NaniteShadowMultiViewCS.hlsl", entry, "cs_5_0", nullptr, dxbc, outError);
            };
            ComPtr<ID3D11ComputeShader> c0, c1, c2, c3, c4, c5, c6;
            if (!compile("CSMultiViewInstanceCull") ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c0.ReleaseAndGetAddressOf())) ||
                !compile("CSMultiViewBuildGroupArgs") ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c1.ReleaseAndGetAddressOf())) ||
                !compile("CSMultiViewGroupClusterCull") ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c2.ReleaseAndGetAddressOf())) ||
                !compile("CSMultiViewPrefixAndArgs") ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c3.ReleaseAndGetAddressOf())) ||
                !compile("CSMultiViewCoarseFallback") ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c4.ReleaseAndGetAddressOf())) ||
                !compile("CSMultiViewFinalizeRetry") ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c5.ReleaseAndGetAddressOf())) ||
                !compile("CSMultiViewEmitIndices") ||
                FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c6.ReleaseAndGetAddressOf())) ||
                !EnsureMultiViewStaticBuffers(outError)) {
                return false;
            }
            m_csMvInstCull = std::move(c0);
            m_csMvBuildGroupArgs = std::move(c1);
            m_csMvGroupClusterCull = std::move(c2);
            m_csMvPrefixArgs = std::move(c3);
            m_csMvCoarseFallback = std::move(c4);
            m_csMvFinalizeRetry = std::move(c5);
            m_csMvEmitIndices = std::move(c6);
            m_mvShadersCompiled = true;
        }
        return EnsureMultiViewStaticBuffers(outError);
    }

    bool ShadowCascadeBatcher::EnsureMultiViewWpoShaders(std::string* outError)
    {
        if (m_mvWpoShadersCompiled) {
            return true;
        }
        if (m_mvWpoShadersFailed) {
            return false;
        }
        if (!m_initialized || !m_device || m_shaderDir.empty()) {
            return false;
        }
        if (!m_allowSyncM2M3Compile) {
            return false;
        }
        ID3D11Device* dev = m_device.Get();
        std::vector<std::uint8_t> dxbc;
        const D3D_SHADER_MACRO mvWpo[] = { { "NANITE_SHADOW_WPO", "1" }, { nullptr, nullptr } };
        auto compile = [&](const char* entry) -> bool {
            return D3D11NaniteRenderer::CompileCachedShaderFile(
                m_shaderDir, L"NaniteShadowMultiViewCS.hlsl", entry, "cs_5_0", mvWpo, dxbc, outError);
        };
        ComPtr<ID3D11ComputeShader> c0, c1, c2;
        ComPtr<ID3D11Buffer> mvWpoCb;
        if (!compile("CSMultiViewInstanceCull") ||
            FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c0.ReleaseAndGetAddressOf())) ||
            !compile("CSMultiViewGroupClusterCull") ||
            FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c1.ReleaseAndGetAddressOf())) ||
            !compile("CSMultiViewCoarseFallback") ||
            FAILED(dev->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, c2.ReleaseAndGetAddressOf())) ||
            FAILED(CreateConstantBuffer(dev, sizeof(ShadowMultiViewWpoCB), nullptr, true, mvWpoCb))) {
            m_mvWpoShadersFailed = true;
            return false;
        }
        m_csMvInstCullWpo = std::move(c0);
        m_csMvGroupClusterCullWpo = std::move(c1);
        m_csMvCoarseFallbackWpo = std::move(c2);
        m_mvWpoCB = std::move(mvWpoCb);
        m_mvWpoShadersCompiled = true;
        RecomputeAuxBytes();
        return true;
    }

    bool ShadowCascadeBatcher::EnsureMultiViewScratchCapacity(std::uint32_t viewCount)
    {
        if (!m_dagMode || viewCount <= 1u) {
            return true;
        }
        constexpr std::uint64_t kMaxDagGroupChunks = 1ull << 20;
        constexpr std::uint64_t kMaxDagSurvivors = 1ull << 20;
        constexpr std::uint64_t kMaxDagIndexTris = 8ull << 20;

        // Multi-view coalesces shared levels across views (~1.1-1.5x packets) while holding surviving clusters and
        // triangles for all V views simultaneously. Never override explicit test capacity caps.
        const std::uint32_t reqChunks = m_dagTestGroupChunkCap != 0u
            ? m_dagGroupChunkCapacity
            : static_cast<std::uint32_t>(std::clamp<std::uint64_t>(m_dagSumLevelChunks * 2ull, 4096ull, kMaxDagGroupChunks));
        const std::uint32_t reqSurv = m_dagTestSurvivorCap != 0u
            ? m_dagSurvivorCapacity
            : static_cast<std::uint32_t>(std::clamp<std::uint64_t>(m_dagSumLeafClusters * viewCount, 4096ull, kMaxDagSurvivors));
        const std::uint32_t reqTris = m_dagTestIndexTriCap != 0u
            ? m_dagIndexTriCapacity
            : static_cast<std::uint32_t>(std::clamp<std::uint64_t>(m_dagSumLeafTris * viewCount, 65536ull, kMaxDagIndexTris));

        const bool growChunks = reqChunks > m_dagGroupChunkCapacity;
        const bool growSurv = reqSurv > m_dagSurvivorCapacity;
        const bool growTris = reqTris > m_dagIndexTriCapacity;
        if (!growChunks && !growSurv && !growTris) {
            return true;
        }

        ID3D11Device* dev = m_device.Get();
        ComPtr<ID3D11Buffer> newChunks, newSurv, newIdx, newSceneCB;
        ComPtr<ID3D11ShaderResourceView> newChunksSrv, newSurvSrv;
        ComPtr<ID3D11UnorderedAccessView> newChunksUav, newSurvUav, newIdxUav;

        HRESULT hr = S_OK;
        if (growChunks) {
            hr = CreateStructured(dev, 16u, reqChunks, nullptr, true, newChunks, newChunksSrv, &newChunksUav);
        }
        if (SUCCEEDED(hr) && growSurv) {
            hr = CreateStructured(dev, 16u, reqSurv, nullptr, true, newSurv, newSurvSrv, &newSurvUav);
        }
        if (SUCCEEDED(hr) && growTris) {
            hr = CreateRawUavBuffer(dev, 12u * reqTris, 0u, newIdx, newIdxUav, D3D11_BIND_INDEX_BUFFER);
        }
        const std::uint32_t finalChunks = growChunks ? reqChunks : m_dagGroupChunkCapacity;
        const std::uint32_t finalSurv = growSurv ? reqSurv : m_dagSurvivorCapacity;
        const std::uint32_t finalTris = growTris ? reqTris : m_dagIndexTriCapacity;
        if (SUCCEEDED(hr)) {
            ShadowDagSceneCB scb{};
            scb.instanceCount = m_instanceCount;
            scb.dispatchRowGroups = m_dispatchRowGroups;
            scb.assetCount = m_meshCount;
            scb.groupChunkCapacity = finalChunks;
            scb.survivorCapacity = finalSurv;
            scb.indexTriCapacity = finalTris;
            hr = CreateConstantBuffer(dev, sizeof(scb), &scb, false, newSceneCB);
        }
        if (FAILED(hr)) {
            return false;
        }

        const std::uint64_t oldScratchBytes =
            static_cast<std::uint64_t>(m_dagGroupChunkCapacity) * 16u +
            static_cast<std::uint64_t>(m_dagSurvivorCapacity) * 16u +
            static_cast<std::uint64_t>(m_dagIndexTriCapacity) * 12u;
        const std::uint64_t newScratchBytes =
            static_cast<std::uint64_t>(finalChunks) * 16u +
            static_cast<std::uint64_t>(finalSurv) * 16u +
            static_cast<std::uint64_t>(finalTris) * 12u;

        if (growChunks) {
            m_dagGroupChunks = std::move(newChunks);
            m_dagGroupChunksSrv = std::move(newChunksSrv);
            m_dagGroupChunksUav = std::move(newChunksUav);
            m_dagGroupChunkCapacity = finalChunks;
        }
        if (growSurv) {
            m_dagSurvivors = std::move(newSurv);
            m_dagSurvivorsSrv = std::move(newSurvSrv);
            m_dagSurvivorsUav = std::move(newSurvUav);
            m_dagSurvivorCapacity = finalSurv;
            for (std::uint32_t b = 0; b < kBucketCount; ++b) {
                if (m_dagBucketUsed[b]) {
                    m_bucketCapacity[b] = m_dagSurvivorCapacity;
                }
            }
        }
        if (growTris) {
            m_dagVisibleIndices = std::move(newIdx);
            m_dagVisibleIndicesUav = std::move(newIdxUav);
            m_dagIndexTriCapacity = finalTris;
        }
        m_dagSceneCB = std::move(newSceneCB);
        m_sceneBytes = (m_sceneBytes - std::min(m_sceneBytes, oldScratchBytes)) + newScratchBytes;
        RecomputeAuxBytes();
        return true;
    }

    bool ShadowCascadeBatcher::ResolveMvSlot(MvQuerySlot& slot, bool blocking, std::span<ShadowCascadeStats> outStats)
    {
        if (!slot.pending || !slot.disjoint) {
            return false;
        }
        ID3D11DeviceContext* ctx = m_context.Get();
        const UINT flags = blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH;
        auto waitQuery = [&](ID3D11Query* q, void* dst, UINT size) -> bool {
            for (;;) {
                const HRESULT hr = ctx->GetData(q, dst, size, flags);
                if (hr == S_OK) {
                    return true;
                }
                if (!blocking || hr != S_FALSE) {
                    return false;
                }
                std::this_thread::yield();
            }
        };

        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        if (!waitQuery(slot.disjoint.Get(), &dj, sizeof(dj))) {
            return false;
        }
        std::uint64_t tBegin = 0, tAfterCull = 0;
        std::array<std::uint64_t, kMaxMultiViews> tAfterView{};
        bool timesOk = waitQuery(slot.begin.Get(), &tBegin, sizeof(tBegin)) &&
                       waitQuery(slot.afterCull.Get(), &tAfterCull, sizeof(tAfterCull));
        for (std::uint32_t v = 0; v < slot.viewCount && timesOk; ++v) {
            timesOk = waitQuery(slot.afterView[v].Get(), &tAfterView[v], sizeof(tAfterView[v]));
        }

        std::uint32_t c[32]{};
        bool countersOk = slot.skipReadback;
        if (!slot.skipReadback) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            HRESULT hr = E_FAIL;
            for (;;) {
                hr = ctx->Map(slot.counters.Get(), 0, D3D11_MAP_READ, blocking ? 0u : D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
                if (hr != DXGI_ERROR_WAS_STILL_DRAWING) {
                    break;
                }
                if (!blocking) {
                    return false;
                }
                std::this_thread::yield();
            }
            if (SUCCEEDED(hr)) {
                std::memcpy(c, mapped.pData, sizeof(c));
                ctx->Unmap(slot.counters.Get(), 0);
                countersOk = true;
            }
        }

        const bool validTiming = timesOk && !dj.Disjoint && dj.Frequency > 0 && tAfterCull >= tBegin;
        const double scale = validTiming ? (1000.0 / static_cast<double>(dj.Frequency)) : 0.0;
        const double totalCullMs = validTiming ? static_cast<double>(tAfterCull - tBegin) * scale : 0.0;
        std::uint32_t activeCullViews = 0u;
        for (std::uint32_t v = 0; v < slot.viewCount; ++v) {
            if ((slot.activeViewsMask & (1u << v)) != 0u) {
                ++activeCullViews;
            }
        }
        const double perActiveCullMs = activeCullViews > 0u ? (totalCullMs / static_cast<double>(activeCullViews)) : 0.0;

        const bool sameScene = (slot.sceneGeneration == m_sceneGeneration);
        if (sameScene && countersOk && !slot.skipReadback && c[2] != 0u) {
            // An observed multi-view scratch overflow drops subsequent frames of THIS scene back to sequential
            // per-cascade rendering so each cascade gets the full per-view scratch budget (8M tris / 1M survivors).
            m_mvOverflowFallback = true;
        }
        for (std::uint32_t v = 0; v < slot.viewCount; ++v) {
            ShadowCascadeStats st = slot.partials[v];
            const bool viewCulled = (slot.activeViewsMask & (1u << v)) != 0u;
            if (countersOk) {
                if (viewCulled && !slot.skipReadback) {
                    st.overflowFlags = c[2];
                    st.visibleOpaqueInstances = c[4u + v];
                    st.opaqueChunks = c[8u + v * 3u + 0u];
                    st.doubleSidedChunks = c[8u + v * 3u + 1u];
                    st.alphaTestChunks = c[8u + v * 3u + 2u];
                    st.opaqueTris = c[20u + v * 3u + 0u];
                    st.doubleSidedTris = c[20u + v * 3u + 1u];
                    st.alphaTestTris = c[20u + v * 3u + 2u];
                }
                st.dagMode = true;
                st.valid = true;
            }
            if (validTiming) {
                const std::uint64_t prevT = (v == 0u) ? tAfterCull : tAfterView[v - 1u];
                st.cullMs = viewCulled ? perActiveCullMs : 0.0;
                st.drawMs = (tAfterView[v] >= prevT) ? static_cast<double>(tAfterView[v] - prevT) * scale : 0.0;
                st.gpuMs = st.cullMs + st.drawMs;
            }
            const std::uint32_t ci = slot.cascadeIndices[v];
            if (ci < kMaxShadowCascades) {
                if (sameScene && viewCulled && !slot.skipReadback && st.overflowFlags != 0u) {
                    // Never allow an overflowed / coarse / empty multi-view render to persist as a VSM cache hit.
                    m_vsmStates[ci].valid = false;
                    m_vsmStates[ci].pendingDirtyMask.fill(0u);
                }
                CascadeRing& ring = m_rings[ci];
                if (st.valid && slot.sequences[v] > ring.latestSequence) {
                    ring.latest = st;
                    ring.latestSequence = slot.sequences[v];
                }
            }
            if (v < outStats.size()) {
                outStats[v] = st;
            }
        }
        slot.pending = false;
        return true;
    }

    bool ShadowCascadeBatcher::RenderCascadesMultiView(std::span<const ShadowCascadeDesc> views,
        std::span<ShadowCascadeStats> outStats)
    {
        for (auto& s : outStats) {
            s = {};
        }
        if (views.empty()) {
            return true;
        }
        auto fallbackSequential = [&]() -> bool {
            bool ok = true;
            for (std::size_t i = 0; i < views.size(); ++i) {
                ShadowCascadeStats* st = i < outStats.size() ? &outStats[i] : nullptr;
                ok = RenderCascade(views[i], st) && ok;
            }
            return ok;
        };
        if (!m_initialized || !HasScene()) {
            return false;
        }
        if (!m_dagMode || views.size() > kMaxMultiViews) {
            return fallbackSequential();
        }
        // Drain completed MV and single-view query slots and acquire this frame's slot BEFORE evaluating
        // m_vsmStates so any deferred overflow readback both engages sequential fallback AND invalidates
        // m_vsmStates before reuse!
        for (MvQuerySlot& ms : m_mvSlots) {
            ResolveMvSlot(ms, false);
        }
        for (const ShadowCascadeDesc& d : views) {
            if (d.cascadeIndex < kMaxShadowCascades) {
                for (QuerySlot& s : m_rings[d.cascadeIndex].slots) {
                    ResolveSlot(d.cascadeIndex, s, !outStats.empty());
                }
            }
        }
        MvQuerySlot* slot = &m_mvSlots[m_mvSlotNext];
        if (slot->pending && !ResolveMvSlot(*slot, !outStats.empty())) {
            slot = nullptr;
        }
        if (m_mvOverflowFallback) {
            return fallbackSequential();
        }
        const auto viewCount = static_cast<std::uint32_t>(views.size());
        bool anySwRaster = false;
        bool anyVsm = false;
        std::uint32_t usedCascadeMask = 0u;
        bool duplicateCascadeIdx = false;
        for (std::uint32_t v = 0; v < viewCount; ++v) {
            const auto& d = views[v];
            if (!d.shadowDSV || d.viewport.Width <= 0.0f || d.viewport.Height <= 0.0f || d.cascadeIndex >= kMaxShadowCascades) {
                return false;
            }
            if (d.enableSwRaster) {
                anySwRaster = true;
            }
            if (d.enableVsmPageCache) {
                anyVsm = true;
            }
            const std::uint32_t bit = 1u << d.cascadeIndex;
            if ((usedCascadeMask & bit) != 0u) {
                duplicateCascadeIdx = true;
            }
            usedCascadeMask |= bit;
        }
        if (anySwRaster || (anyVsm && duplicateCascadeIdx)) {
            return fallbackSequential();
        }
        if (m_instanceCount >= (1u << 24u)) {
            return fallbackSequential();
        }
        if (!EnsureMultiViewResources(viewCount, nullptr) || !EnsureMultiViewScratchCapacity(viewCount)) {
            return fallbackSequential();
        }

        ID3D11DeviceContext* ctx = m_context.Get();
        UploadHiddenMaskIfDirty();

        struct PerViewPrep
        {
            ID3D11RasterizerState* rsBack = nullptr;
            ID3D11RasterizerState* rsNone = nullptr;
            D3D11_RECT scissor{};
            std::uint32_t quadOriginX = 0;
            std::uint32_t quadOriginY = 0;
            std::uint32_t quadW = 1;
            std::uint32_t quadH = 1;
            bool isOrtho = false;
            bool reverseDepth = false;
            float clearDepth = 1.0f;
            float errorTexels = 1.0f;
            bool useVsm = false;
            bool vsmShiftNeeded = false;
            std::int32_t vsmShiftX = 0;
            std::int32_t vsmShiftY = 0;
            std::array<std::uint32_t, 8> evictMask{};
            std::array<std::uint32_t, 4> exposeRect0{};
            std::array<std::uint32_t, 4> exposeRect1{};
            std::uint32_t evictPages = 256u;
            std::uint32_t exposedPx = 0u;
            std::uint32_t dirtyPages = 256u;
            std::uint32_t totalPages = 256u;
            std::uint32_t pageShiftX = 6u;
            std::uint32_t pageShiftY = 6u;
            std::uint32_t pageW = 64u;
            std::uint32_t pageH = 64u;
            std::uint32_t numCols = 16u;
            std::uint32_t numRows = 16u;
            VsmCascadeState nextVsmSt{};
            bool commitVsmState = false;
            ShadowViewParamsGpu gpuParams{};
            float treeWind[4]{};
            float wpoCameraAndCutoff[4]{};
        };

        std::array<PerViewPrep, kMaxMultiViews> prep{};
        std::uint32_t activeViewsMask = 0u;
        bool anyNonEmptyActiveList = false;
        std::uint32_t defaultActiveViewMask = 0u;

        for (std::uint32_t v = 0; v < viewCount; ++v) {
            const ShadowCascadeDesc& cascade = views[v];
            PerViewPrep& pv = prep[v];

            D3D11_RASTERIZER_DESC rd{};
            rd.FillMode = D3D11_FILL_SOLID;
            rd.CullMode = D3D11_CULL_BACK;
            rd.FrontCounterClockwise = FALSE;
            rd.DepthBias = 0;
            rd.DepthBiasClamp = 0.0f;
            rd.SlopeScaledDepthBias = 0.0f;
            rd.DepthClipEnable = TRUE;
            if (cascade.liveCascadeRS) {
                D3D11_RASTERIZER_DESC live{};
                cascade.liveCascadeRS->GetDesc(&live);
                rd.DepthBias = live.DepthBias;
                rd.DepthBiasClamp = live.DepthBiasClamp;
                rd.SlopeScaledDepthBias = live.SlopeScaledDepthBias;
                rd.DepthClipEnable = live.DepthClipEnable;
                rd.FrontCounterClockwise = live.FrontCounterClockwise;
            }
            rd.ScissorEnable = TRUE;
            rd.MultisampleEnable = FALSE;
            rd.AntialiasedLineEnable = FALSE;
            pv.rsBack = GetRasterizerState(rd);
            rd.CullMode = D3D11_CULL_NONE;
            pv.rsNone = GetRasterizerState(rd);
            if (!pv.rsBack || !pv.rsNone) {
                return false;
            }

            pv.scissor = cascade.scissorRect;
            if (RectEmpty(pv.scissor)) {
                pv.scissor.left = static_cast<LONG>(std::floor(cascade.viewport.TopLeftX));
                pv.scissor.top = static_cast<LONG>(std::floor(cascade.viewport.TopLeftY));
                pv.scissor.right = static_cast<LONG>(std::ceil(cascade.viewport.TopLeftX + cascade.viewport.Width));
                pv.scissor.bottom = static_cast<LONG>(std::ceil(cascade.viewport.TopLeftY + cascade.viewport.Height));
            }

            pv.errorTexels = std::isfinite(cascade.errorTexels) ? std::clamp(cascade.errorTexels, 0.25f, 8.0f) : 1.0f;
            const DirectX::XMFLOAT4X4& vp = cascade.viewProjRel;
            pv.isOrtho = !cascade.isParabolic &&
                (std::abs(vp._14) + std::abs(vp._24) + std::abs(vp._34) < 1e-5f) &&
                (std::abs(vp._44) > 1e-5f);

            if (cascade.liveCascadeDSS) {
                D3D11_DEPTH_STENCIL_DESC dsd{};
                cascade.liveCascadeDSS->GetDesc(&dsd);
                pv.reverseDepth = dsd.DepthEnable &&
                    (dsd.DepthFunc == D3D11_COMPARISON_GREATER || dsd.DepthFunc == D3D11_COMPARISON_GREATER_EQUAL);
            }
            pv.clearDepth = pv.reverseDepth ? 0.0f : 1.0f;
            pv.quadOriginX = static_cast<std::uint32_t>(std::max(0L, static_cast<LONG>(std::lround(cascade.viewport.TopLeftX))));
            pv.quadOriginY = static_cast<std::uint32_t>(std::max(0L, static_cast<LONG>(std::lround(cascade.viewport.TopLeftY))));
            pv.quadW = static_cast<std::uint32_t>(std::max(1L, static_cast<LONG>(std::lround(cascade.viewport.Width))));
            pv.quadH = static_cast<std::uint32_t>(std::max(1L, static_cast<LONG>(std::lround(cascade.viewport.Height))));
            pv.pageShiftX = VsmPageShift(pv.quadW);
            pv.pageShiftY = VsmPageShift(pv.quadH);
            pv.pageW = 1u << pv.pageShiftX;
            pv.pageH = 1u << pv.pageShiftY;
            pv.numCols = VsmGridDim(pv.quadW);
            pv.numRows = VsmGridDim(pv.quadH);
            pv.totalPages = pv.numCols * pv.numRows;
            pv.dirtyPages = pv.totalPages;
            pv.evictPages = pv.totalPages;
            pv.evictMask.fill(0xFFFFFFFFu);

            // VSM-Lite per-cascade anchor evaluation (exact same drift-bounded math as RenderCascadeDag).
            VsmCascadeState& vsmSt = m_vsmStates[cascade.cascadeIndex];
            pv.nextVsmSt = vsmSt;
            const auto activeCount = static_cast<std::uint32_t>(cascade.activeInstanceIndices.size());
            if (!cascade.enableVsmPageCache) {
                pv.nextVsmSt.valid = false;
                pv.nextVsmSt.hasPrevLinear = false;
                pv.nextVsmSt.accumShiftX = 0;
                pv.nextVsmSt.accumShiftY = 0;
                pv.nextVsmSt.pendingDirtyMask.fill(0u);
                pv.nextVsmSt.prevSwaying.clear();
                pv.nextVsmSt.prevSwayAmp = 0.0f;
                pv.commitVsmState = true;
            } else if (pv.isOrtho && !cascade.isParabolic && pv.quadW <= kVsmMaxQuadDim && pv.quadH <= kVsmMaxQuadDim) {
                const double invCur = 1.0 / static_cast<double>(vp._44);
                const double curLin[9] = {
                    vp._11 * invCur, vp._12 * invCur, vp._13 * invCur,
                    vp._21 * invCur, vp._22 * invCur, vp._23 * invCur,
                    vp._31 * invCur, vp._32 * invCur, vp._33 * invCur
                };
                const double curTrans[3] = { vp._41 * invCur, vp._42 * invCur, vp._43 * invCur };
                double curInvLin[9]{};
                if (!Invert3x3Double(curLin, curInvLin)) {
                    pv.nextVsmSt.valid = false;
                    pv.nextVsmSt.hasPrevLinear = false;
                    pv.nextVsmSt.pendingDirtyMask.fill(0u);
                    pv.nextVsmSt.prevSwaying.clear();
                    pv.nextVsmSt.prevSwayAmp = 0.0f;
                    pv.commitVsmState = true;
                } else {
                    constexpr double kMaxLinearErrPx = 0.05;
                    constexpr double kMaxLinearErrZ = 1e-4;
                    double prevErrPxX = 0.0, prevErrPxY = 0.0, prevErrZ = 0.0;
                    if (vsmSt.hasPrevLinear) {
                        ComputeVolumeLinearErrors(vsmSt.prevInvLin, curLin, pv.quadW, pv.quadH, prevErrPxX, prevErrPxY, prevErrZ);
                    }
                    const bool sunRotated = vsmSt.hasPrevLinear &&
                        (prevErrPxX >= kMaxLinearErrPx || prevErrPxY >= kMaxLinearErrPx || prevErrZ >= kMaxLinearErrZ);
                    if (sunRotated) {
                        pv.nextVsmSt.valid = false;
                        pv.nextVsmSt.accumShiftX = 0;
                        pv.nextVsmSt.accumShiftY = 0;
                        pv.nextVsmSt.pendingDirtyMask.fill(0u);
                        pv.nextVsmSt.prevSwaying.clear();
                        pv.nextVsmSt.prevSwayAmp = 0.0f;
                        std::memcpy(pv.nextVsmSt.prevInvLin, curInvLin, sizeof(curInvLin));
                        pv.nextVsmSt.hasPrevLinear = true;
                        pv.commitVsmState = true;
                        pv.useVsm = false;
                        pv.dirtyPages = pv.totalPages;
                    } else if (EnsureVsmResources(cascade.cascadeIndex, pv.quadW, pv.quadH, nullptr)) {
                        pv.useVsm = true;
                        const std::uint64_t activeHash = activeCount > 0u ? HashActiveIndices(cascade.activeInstanceIndices) : 0ull;
                        bool canReuse = vsmSt.valid &&
                            vsmSt.quadW == pv.quadW && vsmSt.quadH == pv.quadH &&
                            vsmSt.reverseDepth == pv.reverseDepth &&
                            vsmSt.clampedPancake == cascade.clampedPancake &&
                            vsmSt.enableConeCull == cascade.enableConeCull &&
                            vsmSt.frontCCW == (rd.FrontCounterClockwise != FALSE) &&
                            std::abs(vsmSt.errorTexels - pv.errorTexels) < 1e-5f &&
                            vsmSt.depthBias == rd.DepthBias &&
                            std::abs(vsmSt.depthBiasClamp - rd.DepthBiasClamp) < 1e-6f &&
                            std::abs(vsmSt.slopeScaledDepthBias - rd.SlopeScaledDepthBias) < 1e-6f &&
                            vsmSt.activeListCount == activeCount &&
                            vsmSt.activeListHash == activeHash;
                        if (canReuse) {
                            double ancErrPxX = 0.0, ancErrPxY = 0.0, ancErrZ = 0.0;
                            ComputeVolumeLinearErrors(vsmSt.anchorInvLin, curLin, pv.quadW, pv.quadH, ancErrPxX, ancErrPxY, ancErrZ);
                            if (ancErrPxX >= kMaxLinearErrPx || ancErrPxY >= kMaxLinearErrPx || ancErrZ >= kMaxLinearErrZ) {
                                canReuse = false;
                            } else {
                                const double posC[3] = {
                                    static_cast<double>(cascade.posAdjust.x),
                                    static_cast<double>(cascade.posAdjust.y),
                                    static_cast<double>(cascade.posAdjust.z)
                                };
                                double rOrigin[3];
                                for (int k = 0; k < 3; ++k) {
                                    rOrigin[k] = -(vsmSt.anchorTrans[0] * vsmSt.anchorInvLin[0 * 3 + k] +
                                                   vsmSt.anchorTrans[1] * vsmSt.anchorInvLin[1 * 3 + k] +
                                                   vsmSt.anchorTrans[2] * vsmSt.anchorInvLin[2 * 3 + k]) +
                                                 (vsmSt.anchorPosAdjust[k] - posC[k]);
                                }
                                double shiftNdc[3];
                                for (int c = 0; c < 3; ++c) {
                                    shiftNdc[c] = rOrigin[0] * curLin[0 * 3 + c] +
                                                  rOrigin[1] * curLin[1 * 3 + c] +
                                                  rOrigin[2] * curLin[2 * 3 + c] + curTrans[c];
                                }
                                const double totalShiftPxXf = shiftNdc[0] * 0.5 * static_cast<double>(pv.quadW);
                                const double totalShiftPxYf = -shiftNdc[1] * 0.5 * static_cast<double>(pv.quadH);
                                const double totalDz = shiftNdc[2];
                                const auto totalDx = static_cast<std::int64_t>(std::llround(totalShiftPxXf));
                                const auto totalDy = static_cast<std::int64_t>(std::llround(totalShiftPxYf));
                                const std::int64_t stepDx = totalDx - vsmSt.accumShiftX;
                                const std::int64_t stepDy = totalDy - vsmSt.accumShiftY;
                                if (std::abs(totalShiftPxXf - static_cast<double>(totalDx)) >= 2e-3 ||
                                    std::abs(totalShiftPxYf - static_cast<double>(totalDy)) >= 2e-3 ||
                                    std::abs(totalDz) >= 1e-5 ||
                                    std::abs(stepDx) >= static_cast<std::int64_t>(pv.quadW) ||
                                    std::abs(stepDy) >= static_cast<std::int64_t>(pv.quadH)) {
                                    canReuse = false;
                                } else {
                                    pv.vsmShiftX = static_cast<std::int32_t>(stepDx);
                                    pv.vsmShiftY = static_cast<std::int32_t>(stepDy);
                                    pv.vsmShiftNeeded = (pv.vsmShiftX != 0 || pv.vsmShiftY != 0);
                                    pv.nextVsmSt.accumShiftX = totalDx;
                                    pv.nextVsmSt.accumShiftY = totalDy;
                                    pv.evictMask.fill(0u);
                                    for (std::uint32_t gy = 0u; gy < pv.numRows; ++gy) {
                                        for (std::uint32_t gx = 0u; gx < pv.numCols; ++gx) {
                                            if (!VsmGetPageBit(vsmSt.pendingDirtyMask, gx, gy)) {
                                                continue;
                                            }
                                            const int nx0 = static_cast<int>(gx * pv.pageW) + pv.vsmShiftX;
                                            const int nx1 = static_cast<int>(std::min((gx + 1u) * pv.pageW, pv.quadW)) - 1 + pv.vsmShiftX;
                                            const int ny0 = static_cast<int>(gy * pv.pageH) + pv.vsmShiftY;
                                            const int ny1 = static_cast<int>(std::min((gy + 1u) * pv.pageH, pv.quadH)) - 1 + pv.vsmShiftY;
                                            if (nx1 < 0 || nx0 >= static_cast<int>(pv.quadW) || ny1 < 0 || ny0 >= static_cast<int>(pv.quadH)) {
                                                continue;
                                            }
                                            const auto cgx0 = static_cast<std::uint32_t>(std::clamp(nx0 >> pv.pageShiftX, 0, static_cast<int>(pv.numCols) - 1));
                                            const auto cgx1 = static_cast<std::uint32_t>(std::clamp(nx1 >> pv.pageShiftX, 0, static_cast<int>(pv.numCols) - 1));
                                            const auto cgy0 = static_cast<std::uint32_t>(std::clamp(ny0 >> pv.pageShiftY, 0, static_cast<int>(pv.numRows) - 1));
                                            const auto cgy1 = static_cast<std::uint32_t>(std::clamp(ny1 >> pv.pageShiftY, 0, static_cast<int>(pv.numRows) - 1));
                                            for (std::uint32_t r = cgy0; r <= cgy1; ++r)
                                                for (std::uint32_t c = cgx0; c <= cgx1; ++c)
                                                    VsmSetPageBit(pv.evictMask, c, r);
                                        }
                                    }
                                    pv.evictPages = VsmCountDirtyPages(pv.evictMask);
                                    const float rawSwayAmp = (std::isfinite(cascade.treeWind.z) && cascade.treeWind.z > 0.0f) ? cascade.treeWind.z : 0.0f;
                                    const float curSwayAmp = (!m_dagSwayInstances.empty() && rawSwayAmp > 0.0f &&
                                        EnsureMultiViewWpoShaders(nullptr) && EnsureDagWpoShaders(nullptr)) ? rawSwayAmp : 0.0f;
                                    pv.nextVsmSt.prevSwayAmp = curSwayAmp;
                                    if (!m_dagSwayInstances.empty()) {
                                        const float wpoCamX = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.x : cascade.posAdjust.x;
                                        const float wpoCamY = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.y : cascade.posAdjust.y;
                                        const float swayCutoff = (std::isfinite(cascade.treeSwayDisableDistance) && cascade.treeSwayDisableDistance > 1e-3f)
                                            ? cascade.treeSwayDisableDistance : 0.0f;
                                        pv.nextVsmSt.prevSwaying.assign(m_dagSwayInstances.size(), 0u);
                                        const float maxSwayPad = 1.6f * std::max(curSwayAmp, vsmSt.prevSwayAmp);
                                        for (std::size_t si = 0; si < m_dagSwayInstances.size(); ++si) {
                                            const auto& sw = m_dagSwayInstances[si];
                                            const bool hidden = (sw.instanceIndex < m_instanceCount) &&
                                                (((m_hiddenBits[sw.instanceIndex >> 5u] >> (sw.instanceIndex & 31u)) & 1u) != 0u);
                                            const bool wasSwaying = (si < vsmSt.prevSwaying.size()) && (vsmSt.prevSwaying[si] != 0u);
                                            bool isSwaying = false;
                                            if (!hidden && curSwayAmp > 0.0f) {
                                                const float distXY = std::hypot(sw.originX - wpoCamX, sw.originY - wpoCamY);
                                                const bool inGlobalFade = (distXY - sw.worldSphere[3]) < 80000.0f;
                                                isSwaying = inGlobalFade && ((swayCutoff <= 0.0f) || (distXY < swayCutoff));
                                            }
                                            pv.nextVsmSt.prevSwaying[si] = isSwaying ? 1u : 0u;
                                            if (isSwaying || wasSwaying) {
                                                std::array<float, 4> padded = sw.worldSphere;
                                                padded[3] += maxSwayPad;
                                                VsmMarkSphereDirty(vp, cascade.posAdjust, pv.quadW, pv.quadH, padded, pv.evictMask);
                                            }
                                        }
                                        pv.evictPages = VsmCountDirtyPages(pv.evictMask);
                                    } else {
                                        pv.nextVsmSt.prevSwaying.clear();
                                    }
                                    std::uint32_t remX0 = 0u, remX1 = pv.quadW;
                                    if (pv.vsmShiftX > 0) {
                                        const auto sx = static_cast<std::uint32_t>(pv.vsmShiftX);
                                        pv.exposeRect0 = { 0u, 0u, sx, pv.quadH };
                                        remX0 = sx;
                                        pv.exposedPx += sx * pv.quadH;
                                    } else if (pv.vsmShiftX < 0) {
                                        const auto sx = static_cast<std::uint32_t>(-pv.vsmShiftX);
                                        pv.exposeRect0 = { pv.quadW - sx, 0u, pv.quadW, pv.quadH };
                                        remX1 = pv.quadW - sx;
                                        pv.exposedPx += sx * pv.quadH;
                                    }
                                    if (pv.vsmShiftY > 0 && remX0 < remX1) {
                                        const auto sy = static_cast<std::uint32_t>(pv.vsmShiftY);
                                        pv.exposeRect1 = { remX0, 0u, remX1, sy };
                                        pv.exposedPx += (remX1 - remX0) * sy;
                                    } else if (pv.vsmShiftY < 0 && remX0 < remX1) {
                                        const auto sy = static_cast<std::uint32_t>(-pv.vsmShiftY);
                                        pv.exposeRect1 = { remX0, pv.quadH - sy, remX1, pv.quadH };
                                        pv.exposedPx += (remX1 - remX0) * sy;
                                    }
                                    if (pv.evictPages == 0u && pv.exposedPx == 0u) {
                                        pv.dirtyPages = 0u;
                                    } else {
                                        const std::uint64_t pageArea = static_cast<std::uint64_t>(pv.pageW) * pv.pageH;
                                        const std::uint32_t stripPages = static_cast<std::uint32_t>(
                                            (static_cast<std::uint64_t>(pv.exposedPx) + pageArea - 1ull) / pageArea);
                                        pv.dirtyPages = std::clamp<std::uint32_t>(pv.evictPages + stripPages, 1u, pv.totalPages);
                                    }
                                }
                            }
                        }
                        if (!canReuse) {
                            pv.evictMask.fill(0u);
                            for (std::uint32_t r = 0u; r < pv.numRows; ++r)
                                for (std::uint32_t c = 0u; c < pv.numCols; ++c)
                                    VsmSetPageBit(pv.evictMask, c, r);
                            pv.evictPages = pv.totalPages;
                            pv.dirtyPages = pv.totalPages;
                            pv.exposedPx = 0u;
                            pv.exposeRect0 = { 0u, 0u, 0u, 0u };
                            pv.exposeRect1 = { 0u, 0u, 0u, 0u };
                            pv.vsmShiftNeeded = false;
                            std::memcpy(pv.nextVsmSt.anchorInvLin, curInvLin, sizeof(curInvLin));
                            std::memcpy(pv.nextVsmSt.anchorTrans, curTrans, sizeof(curTrans));
                            pv.nextVsmSt.anchorPosAdjust[0] = static_cast<double>(cascade.posAdjust.x);
                            pv.nextVsmSt.anchorPosAdjust[1] = static_cast<double>(cascade.posAdjust.y);
                            pv.nextVsmSt.anchorPosAdjust[2] = static_cast<double>(cascade.posAdjust.z);
                            pv.nextVsmSt.accumShiftX = 0;
                            pv.nextVsmSt.accumShiftY = 0;
                            const float rawSwayAmp = (std::isfinite(cascade.treeWind.z) && cascade.treeWind.z > 0.0f) ? cascade.treeWind.z : 0.0f;
                            const float curSwayAmp = (!m_dagSwayInstances.empty() && rawSwayAmp > 0.0f &&
                                EnsureMultiViewWpoShaders(nullptr) && EnsureDagWpoShaders(nullptr)) ? rawSwayAmp : 0.0f;
                            pv.nextVsmSt.prevSwayAmp = curSwayAmp;
                            if (!m_dagSwayInstances.empty()) {
                                const float wpoCamX = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.x : cascade.posAdjust.x;
                                const float wpoCamY = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.y : cascade.posAdjust.y;
                                const float swayCutoff = (std::isfinite(cascade.treeSwayDisableDistance) && cascade.treeSwayDisableDistance > 1e-3f)
                                    ? cascade.treeSwayDisableDistance : 0.0f;
                                pv.nextVsmSt.prevSwaying.assign(m_dagSwayInstances.size(), 0u);
                                for (std::size_t si = 0; si < m_dagSwayInstances.size(); ++si) {
                                    const auto& sw = m_dagSwayInstances[si];
                                    const bool hidden = (sw.instanceIndex < m_instanceCount) &&
                                        (((m_hiddenBits[sw.instanceIndex >> 5u] >> (sw.instanceIndex & 31u)) & 1u) != 0u);
                                    if (!hidden && curSwayAmp > 0.0f) {
                                        const float distXY = std::hypot(sw.originX - wpoCamX, sw.originY - wpoCamY);
                                        const bool inGlobalFade = (distXY - sw.worldSphere[3]) < 80000.0f;
                                        pv.nextVsmSt.prevSwaying[si] = (inGlobalFade && ((swayCutoff <= 0.0f) || (distXY < swayCutoff))) ? 1u : 0u;
                                    }
                                }
                            } else {
                                pv.nextVsmSt.prevSwaying.clear();
                            }
                        }
                        pv.nextVsmSt.valid = true;
                        std::memcpy(pv.nextVsmSt.prevInvLin, curInvLin, sizeof(curInvLin));
                        pv.nextVsmSt.hasPrevLinear = true;
                        pv.nextVsmSt.viewProjRel = vp;
                        pv.nextVsmSt.posAdjust = cascade.posAdjust;
                        pv.nextVsmSt.quadOriginX = pv.quadOriginX;
                        pv.nextVsmSt.quadOriginY = pv.quadOriginY;
                        pv.nextVsmSt.quadW = pv.quadW;
                        pv.nextVsmSt.quadH = pv.quadH;
                        pv.nextVsmSt.reverseDepth = pv.reverseDepth;
                        pv.nextVsmSt.clampedPancake = cascade.clampedPancake;
                        pv.nextVsmSt.enableConeCull = cascade.enableConeCull;
                        pv.nextVsmSt.frontCCW = (rd.FrontCounterClockwise != FALSE);
                        pv.nextVsmSt.errorTexels = pv.errorTexels;
                        pv.nextVsmSt.depthBias = rd.DepthBias;
                        pv.nextVsmSt.depthBiasClamp = rd.DepthBiasClamp;
                        pv.nextVsmSt.slopeScaledDepthBias = rd.SlopeScaledDepthBias;
                        pv.nextVsmSt.activeListCount = activeCount;
                        pv.nextVsmSt.activeListHash = activeHash;
                        pv.nextVsmSt.pendingDirtyMask.fill(0u);
                        pv.commitVsmState = true;
                        if (pv.vsmShiftNeeded && !EnsureVsmScratch(pv.quadW, pv.quadH)) {
                            pv.useVsm = false;
                            pv.vsmShiftNeeded = false;
                            pv.dirtyPages = pv.totalPages;
                            pv.evictPages = pv.totalPages;
                            pv.nextVsmSt.valid = false;
                            pv.nextVsmSt.accumShiftX = 0;
                            pv.nextVsmSt.accumShiftY = 0;
                            pv.nextVsmSt.pendingDirtyMask.fill(0u);
                            pv.nextVsmSt.prevSwaying.clear();
                            pv.nextVsmSt.prevSwayAmp = 0.0f;
                            m_vsmStates[cascade.cascadeIndex].valid = false;
                            m_vsmStates[cascade.cascadeIndex].pendingDirtyMask.fill(0u);
                            m_vsmStates[cascade.cascadeIndex].prevSwaying.clear();
                            m_vsmStates[cascade.cascadeIndex].prevSwayAmp = 0.0f;
                        }
                    }
                }
            }

            if (!(pv.useVsm && pv.dirtyPages == 0u)) {
                activeViewsMask |= (1u << v);
                if (!cascade.activeInstanceIndices.empty()) {
                    anyNonEmptyActiveList = true;
                } else {
                    defaultActiveViewMask |= (1u << v);
                }
            }

            ShadowViewParamsGpu& gp = pv.gpuParams;
            gp.viewProjRel = vp;
            gp.posAdjust[0] = cascade.posAdjust.x;
            gp.posAdjust[1] = cascade.posAdjust.y;
            gp.posAdjust[2] = cascade.posAdjust.z;
            gp.clampedPancake = cascade.clampedPancake ? 1u : 0u;
            for (int p = 0; p < 6; ++p) {
                gp.clipPlanes[p] = cascade.clipPlanes[p];
            }
            gp.hasClipPlanes = cascade.hasClipPlanes ? 1u : 0u;
            gp.isParabolic = cascade.isParabolic ? 1u : 0u;
            gp.parabolaParam[0] = cascade.parabolaParam.x;
            gp.parabolaParam[1] = cascade.parabolaParam.y;
            gp.errorTexels = pv.errorTexels;
            gp.zNear = 1.0f;
            std::memcpy(gp.pageDirtyMask, pv.evictMask.data(), sizeof(gp.pageDirtyMask));
            std::memcpy(gp.vsmExposeRect0, pv.exposeRect0.data(), sizeof(gp.vsmExposeRect0));
            std::memcpy(gp.vsmExposeRect1, pv.exposeRect1.data(), sizeof(gp.vsmExposeRect1));
            gp.quadWidth = static_cast<float>(pv.quadW);
            gp.quadHeight = static_cast<float>(pv.quadH);
            const float mvWpoCamX = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.x : cascade.posAdjust.x;
            const float mvWpoCamY = cascade.hasWpoCameraPos ? cascade.wpoCameraPos.y : cascade.posAdjust.y;
            pv.treeWind[0] = cascade.treeWind.x;
            pv.treeWind[1] = cascade.treeWind.y;
            pv.treeWind[2] = (std::isfinite(cascade.treeWind.z) && cascade.treeWind.z > 0.0f) ? cascade.treeWind.z : 0.0f;
            pv.treeWind[3] = cascade.treeWind.w;
            pv.wpoCameraAndCutoff[0] = mvWpoCamX;
            pv.wpoCameraAndCutoff[1] = mvWpoCamY;
            pv.wpoCameraAndCutoff[2] = (std::isfinite(cascade.treeSwayDisableDistance) && cascade.treeSwayDisableDistance > 0.0f)
                ? cascade.treeSwayDisableDistance : 0.0f;
            pv.wpoCameraAndCutoff[3] = 0.0f;
            const bool vsmPartial = pv.useVsm && (pv.dirtyPages < pv.totalPages);
            gp.viewFlags = (vsmPartial ? kMvViewFlagVsmMask : 0u) |
                           ((vsmPartial && pv.evictPages > 0u) ? kMvViewFlagVsmPageMask : 0u) |
                           (!cascade.activeInstanceIndices.empty() ? kMvViewFlagSkipInstCull : 0u);

            DirectX::XMVECTOR det{};
            const DirectX::XMMATRIX invVp = DirectX::XMMatrixInverse(&det, DirectX::XMLoadFloat4x4(&vp));
            const bool invValid = std::abs(DirectX::XMVectorGetX(det)) > 1e-30f;

            if (cascade.isParabolic) {
                DirectX::XMFLOAT3 eyeRel{ 0.0f, 0.0f, 0.0f };
                if (invValid) {
                    const DirectX::XMVECTOR h = DirectX::XMVector4Transform(DirectX::XMVectorSet(0.0f, 0.0f, 0.0f, 1.0f), invVp);
                    const float w = DirectX::XMVectorGetW(h);
                    if (std::abs(w) > 1e-6f) {
                        DirectX::XMStoreFloat3(&eyeRel, DirectX::XMVectorScale(h, 1.0f / w));
                    }
                }
                gp.lightEyeWorld[0] = eyeRel.x + cascade.posAdjust.x;
                gp.lightEyeWorld[1] = eyeRel.y + cascade.posAdjust.y;
                gp.lightEyeWorld[2] = eyeRel.z + cascade.posAdjust.z;
                gp.orthoErrorWorld = 0.0f;
                gp.perspProjScale = 0.5f * std::min(cascade.viewport.Width, cascade.viewport.Height);
                gp.enableConeCull = 0u;
            } else if (pv.isOrtho) {
                const float invW44 = 1.0f / std::abs(vp._44);
                const float sx = std::hypot(vp._11, vp._21, vp._31) * invW44 * (0.5f * cascade.viewport.Width);
                const float sy = std::hypot(vp._12, vp._22, vp._32) * invW44 * (0.5f * cascade.viewport.Height);
                const float maxScale = std::max(sx, sy);
                gp.orthoErrorWorld = (maxScale > 1e-9f) ? (pv.errorTexels / maxScale) : 1e-3f;
                gp.lightEyeWorld[0] = cascade.posAdjust.x;
                gp.lightEyeWorld[1] = cascade.posAdjust.y;
                gp.lightEyeWorld[2] = cascade.posAdjust.z;
                if (invValid) {
                    auto unproj = [&](float x, float y, float z) {
                        const DirectX::XMVECTOR h = DirectX::XMVector4Transform(DirectX::XMVectorSet(x, y, z, 1.0f), invVp);
                        return DirectX::XMVectorDivide(h, DirectX::XMVectorSplatW(h));
                    };
                    const DirectX::XMVECTOR p0 = unproj(0.0f, 0.0f, 0.0f);
                    const DirectX::XMVECTOR p1 = unproj(0.25f, 0.0f, 0.0f);
                    const DirectX::XMVECTOR p2 = unproj(0.0f, 0.25f, 0.0f);
                    const DirectX::XMVECTOR pFar = unproj(0.0f, 0.0f, 0.5f);
                    const DirectX::XMVECTOR ray = DirectX::XMVector3Normalize(
                        pv.reverseDepth ? DirectX::XMVectorSubtract(p0, pFar) : DirectX::XMVectorSubtract(pFar, p0));
                    const DirectX::XMVECTOR n = DirectX::XMVector3Cross(
                        DirectX::XMVectorSubtract(p1, p0), DirectX::XMVectorSubtract(p2, p0));
                    const bool projFrontCCW = DirectX::XMVectorGetX(DirectX::XMVector3Dot(n, DirectX::XMVectorNegate(ray))) > 0.0f;
                    DirectX::XMFLOAT3 rayF{};
                    DirectX::XMStoreFloat3(&rayF, ray);
                    gp.lightRayDir[0] = rayF.x;
                    gp.lightRayDir[1] = rayF.y;
                    gp.lightRayDir[2] = rayF.z;
                    gp.enableConeCull = (cascade.enableConeCull && (static_cast<bool>(rd.FrontCounterClockwise) == projFrontCCW)) ? 1u : 0u;
                }
            } else {
                const DirectX::XMFLOAT3 eyeRel = PerspectiveEyeFromViewProj(vp);
                gp.lightEyeWorld[0] = eyeRel.x + cascade.posAdjust.x;
                gp.lightEyeWorld[1] = eyeRel.y + cascade.posAdjust.y;
                gp.lightEyeWorld[2] = eyeRel.z + cascade.posAdjust.z;
                const DirectX::XMVECTOR c0 = DirectX::XMVectorSet(vp._11, vp._21, vp._31, 0.0f);
                const DirectX::XMVECTOR c1 = DirectX::XMVectorSet(vp._12, vp._22, vp._32, 0.0f);
                const DirectX::XMVECTOR c3 = DirectX::XMVectorSet(vp._14, vp._24, vp._34, 0.0f);
                const float len3 = DirectX::XMVectorGetX(DirectX::XMVector3Length(c3));
                float projScale = 0.5f * std::max(cascade.viewport.Width, cascade.viewport.Height);
                if (len3 > 1e-6f) {
                    const DirectX::XMVECTOR fwd = DirectX::XMVectorScale(c3, 1.0f / len3);
                    const DirectX::XMVECTOR u0 = DirectX::XMVectorSubtract(c0, DirectX::XMVectorScale(fwd, DirectX::XMVectorGetX(DirectX::XMVector3Dot(c0, fwd))));
                    const DirectX::XMVECTOR u1 = DirectX::XMVectorSubtract(c1, DirectX::XMVectorScale(fwd, DirectX::XMVectorGetX(DirectX::XMVector3Dot(c1, fwd))));
                    const float ux = DirectX::XMVectorGetX(DirectX::XMVector3Length(u0)) / len3;
                    const float uy = DirectX::XMVectorGetX(DirectX::XMVector3Length(u1)) / len3;
                    projScale = 0.5f * std::max(cascade.viewport.Width * ux, cascade.viewport.Height * uy);
                }
                gp.perspProjScale = std::max(projScale, 1.0f);
                gp.orthoErrorWorld = 0.0f;
                const float c2Len = std::hypot(vp._13, vp._23, vp._33);
                if (c2Len > 1e-6f) {
                    const float distNear = std::abs(vp._13 * eyeRel.x + vp._23 * eyeRel.y + vp._33 * eyeRel.z + vp._43) / c2Len;
                    if (std::isfinite(distNear) && distNear > 1.0f) {
                        gp.zNear = distNear;
                    }
                }
                if (invValid) {
                    auto unproj = [&](float x, float y) {
                        const DirectX::XMVECTOR h = DirectX::XMVector4Transform(DirectX::XMVectorSet(x, y, 0.5f, 1.0f), invVp);
                        return DirectX::XMVectorDivide(h, DirectX::XMVectorSplatW(h));
                    };
                    const DirectX::XMVECTOR p0 = unproj(0.0f, 0.0f);
                    const DirectX::XMVECTOR p1 = unproj(0.25f, 0.0f);
                    const DirectX::XMVECTOR p2 = unproj(0.0f, 0.25f);
                    const DirectX::XMVECTOR n = DirectX::XMVector3Cross(
                        DirectX::XMVectorSubtract(p1, p0), DirectX::XMVectorSubtract(p2, p0));
                    const bool projFrontCCW = DirectX::XMVectorGetX(DirectX::XMVector3Dot(
                        n, DirectX::XMVectorSubtract(DirectX::XMLoadFloat3(&eyeRel), p0))) > 0.0f;
                    gp.enableConeCull = (cascade.enableConeCull && (static_cast<bool>(rd.FrontCounterClockwise) == projFrontCCW)) ? 1u : 0u;
                }
            }
        }

        // Pack union of per-view active instance indices into (viewMask << 24) | instIdx when any view supplies one.
        std::uint32_t sharedActiveCount = 0u;
        std::uint32_t dispatchRowGroups = m_dispatchRowGroups;
        std::uint32_t dispatchX = m_dispatchX;
        std::uint32_t dispatchY = m_dispatchY;
        std::uint32_t mvFlags = 0u;
        if (activeViewsMask != 0u && anyNonEmptyActiveList) {
            if (m_mvInstMaskScratch.size() < m_instanceCount) {
                m_mvInstMaskScratch.assign(m_instanceCount, 0u);
            }
            m_mvPackedActiveScratch.clear();
            if (defaultActiveViewMask == 0u) {
                for (std::uint32_t v = 0; v < viewCount; ++v) {
                    if ((activeViewsMask & (1u << v)) == 0u) {
                        continue;
                    }
                    const auto bit = static_cast<std::uint8_t>(1u << v);
                    for (std::uint32_t idx : views[v].activeInstanceIndices) {
                        if (idx >= m_instanceCount) {
                            continue;
                        }
                        if (m_mvInstMaskScratch[idx] == 0u) {
                            m_mvPackedActiveScratch.push_back(idx);
                        }
                        m_mvInstMaskScratch[idx] |= bit;
                    }
                }
                for (std::uint32_t& entry : m_mvPackedActiveScratch) {
                    const std::uint32_t idx = entry;
                    const std::uint32_t vm = m_mvInstMaskScratch[idx];
                    m_mvInstMaskScratch[idx] = 0u;
                    entry = (vm << 24u) | idx;
                }
                if (m_mvPackedActiveScratch.empty()) {
                    // All active-list entries were out of range -> zero visible instances across all active views.
                    activeViewsMask = 0u;
                }
            } else {
                const auto defBits = static_cast<std::uint8_t>(defaultActiveViewMask);
                for (std::uint32_t v = 0; v < viewCount; ++v) {
                    if ((activeViewsMask & (1u << v)) == 0u || views[v].activeInstanceIndices.empty()) {
                        continue;
                    }
                    const auto bit = static_cast<std::uint8_t>(1u << v);
                    for (std::uint32_t idx : views[v].activeInstanceIndices) {
                        if (idx < m_instanceCount) {
                            m_mvInstMaskScratch[idx] |= bit;
                        }
                    }
                }
                m_mvPackedActiveScratch.resize(m_instanceCount);
                for (std::uint32_t idx = 0; idx < m_instanceCount; ++idx) {
                    const std::uint32_t vm = static_cast<std::uint32_t>(defBits | m_mvInstMaskScratch[idx]);
                    m_mvInstMaskScratch[idx] = 0u;
                    m_mvPackedActiveScratch[idx] = (vm << 24u) | idx;
                }
            }
            if (activeViewsMask != 0u && !m_mvPackedActiveScratch.empty()) {
                const auto req = static_cast<std::uint32_t>(m_mvPackedActiveScratch.size());
                if (!EnsureActiveIndicesCapacity(req)) {
                    return fallbackSequential();
                }
                D3D11_MAPPED_SUBRESOURCE am{};
                if (FAILED(ctx->Map(m_activeIndices.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &am))) {
                    return false;
                }
                std::memcpy(am.pData, m_mvPackedActiveScratch.data(), req * sizeof(std::uint32_t));
                ctx->Unmap(m_activeIndices.Get(), 0);
                sharedActiveCount = req;
                mvFlags = kMvFlagPackedViewMask;
                const std::uint32_t groups = (sharedActiveCount + 63u) / 64u;
                dispatchRowGroups = std::min(groups, kMaxDispatchGroups);
                dispatchX = dispatchRowGroups;
                dispatchY = (groups + dispatchRowGroups - 1u) / dispatchRowGroups;
            }
        }

        // Begin multi-view timestamp query slot (already resolved & acquired before VSM evaluation above).
        if (slot) {
            ctx->Begin(slot->disjoint.Get());
            ctx->End(slot->begin.Get());
        }

        // ---- Single-Pass Multi-View Compute Culling + Unified Index Emission (0 or 7 dispatches total) ---
        bool anyViewWpo = false;
        if (!m_dagSwayInstances.empty() && activeViewsMask != 0u) {
            for (std::uint32_t v = 0; v < viewCount; ++v) {
                if ((activeViewsMask & (1u << v)) != 0u && prep[v].treeWind[2] > 0.0f) {
                    anyViewWpo = true;
                    break;
                }
            }
        }
        const bool useMvWpo = anyViewWpo && EnsureMultiViewWpoShaders(nullptr) && EnsureDagWpoShaders(nullptr);
        if (activeViewsMask != 0u) {
            ID3D11Buffer* activeMvCB = useMvWpo ? m_mvWpoCB.Get() : m_mvCB.Get();
            D3D11_MAPPED_SUBRESOURCE mm{};
            if (FAILED(ctx->Map(activeMvCB, 0, D3D11_MAP_WRITE_DISCARD, 0, &mm))) {
                if (slot) {
                    ctx->End(slot->afterCull.Get());
                    for (std::uint32_t v = 0; v < viewCount; ++v) {
                        ctx->End(slot->afterView[v].Get());
                    }
                    ctx->End(slot->disjoint.Get());
                }
                return false;
            }
            if (useMvWpo) {
                ShadowMultiViewWpoCB mvcb{};
                mvcb.viewCount = viewCount;
                mvcb.activeViewsMask = activeViewsMask;
                mvcb.sharedActiveCount = sharedActiveCount;
                mvcb.sharedActiveRowGroups = dispatchRowGroups;
                mvcb.multiViewFlags = mvFlags;
                for (std::uint32_t v = 0; v < viewCount; ++v) {
                    mvcb.views[v].base = prep[v].gpuParams;
                    std::memcpy(mvcb.views[v].treeWind, prep[v].treeWind, sizeof(mvcb.views[v].treeWind));
                    std::memcpy(mvcb.views[v].wpoCameraAndCutoff, prep[v].wpoCameraAndCutoff, sizeof(mvcb.views[v].wpoCameraAndCutoff));
                }
                std::memcpy(mm.pData, &mvcb, sizeof(mvcb));
            } else {
                ShadowMultiViewCB mvcb{};
                mvcb.viewCount = viewCount;
                mvcb.activeViewsMask = activeViewsMask;
                mvcb.sharedActiveCount = sharedActiveCount;
                mvcb.sharedActiveRowGroups = dispatchRowGroups;
                mvcb.multiViewFlags = mvFlags;
                for (std::uint32_t v = 0; v < viewCount; ++v) {
                    mvcb.views[v] = prep[v].gpuParams;
                }
                std::memcpy(mm.pData, &mvcb, sizeof(mvcb));
            }
            ctx->Unmap(activeMvCB, 0);

            const UINT zero[4] = { 0u, 0u, 0u, 0u };
            ctx->ClearUnorderedAccessViewUint(m_mvCountersUav.Get(), zero);
            ctx->ClearUnorderedAccessViewUint(m_mvArgsUav.Get(), zero);

            ID3D11Buffer* csCbs[2] = { m_dagSceneCB.Get(), activeMvCB };
            ctx->CSSetConstantBuffers(0, 2, csCbs);

            // Pass 1: CSMultiViewInstanceCull -> coalesced view-masked 4-group packets (u0)
            ID3D11ShaderResourceView* srvsP1[11] = {
                m_dagInstancesSrv.Get(), m_dagAssetsSrv.Get(), m_hiddenMaskSrv.Get(), m_dagLevelsSrv.Get(),
                m_dagSortedGroupsSrv.Get(), m_dagGroupsSrv.Get(),
                sharedActiveCount > 0u ? m_activeIndicesSrv.Get() : nullptr,
                m_dagClustersSrv.Get(), m_dagMaterialsSrv.Get(), m_dagPackedTrisSrv.Get(), nullptr
            };
            ID3D11UnorderedAccessView* uavsP1[4] = {
                m_dagGroupChunksUav.Get(), m_mvCountersUav.Get(), m_mvArgsUav.Get(), nullptr
            };
            ctx->CSSetShaderResources(0, 11, srvsP1);
            ctx->CSSetUnorderedAccessViews(0, 4, uavsP1, nullptr);
            ctx->CSSetShader(useMvWpo ? m_csMvInstCullWpo.Get() : m_csMvInstCull.Get(), nullptr, 0);
            ctx->Dispatch(dispatchX, dispatchY, 1u);

            // Pass 2: CSMultiViewBuildGroupArgs -> MvIndirectArgs[240]
            ctx->CSSetShader(m_csMvBuildGroupArgs.Get(), nullptr, 0);
            ctx->Dispatch(1u, 1u, 1u);

            // Pass 3: CSMultiViewGroupClusterCull (unbind MvIndirectArgs UAV before DispatchIndirect)
            ID3D11UnorderedAccessView* uavsP3[4] = {
                m_dagSurvivorsUav.Get(), m_mvCountersUav.Get(), nullptr, nullptr
            };
            ctx->CSSetUnorderedAccessViews(0, 4, uavsP3, nullptr);
            ID3D11ShaderResourceView* chunksSrv = m_dagGroupChunksSrv.Get();
            ctx->CSSetShaderResources(10, 1, &chunksSrv);
            ctx->CSSetShader(useMvWpo ? m_csMvGroupClusterCullWpo.Get() : m_csMvGroupClusterCull.Get(), nullptr, 0);
            ctx->DispatchIndirect(m_mvArgs.Get(), 240u);

            // Pass 4: CSMultiViewPrefixAndArgs -> 12x DrawIndirect[0..239] + Emit[240] + Retry[256]
            ID3D11ShaderResourceView* nullSrv1 = nullptr;
            ctx->CSSetShaderResources(10, 1, &nullSrv1);
            ID3D11UnorderedAccessView* uavsP4[4] = {
                nullptr, m_mvCountersUav.Get(), m_mvArgsUav.Get(), nullptr
            };
            ctx->CSSetUnorderedAccessViews(0, 4, uavsP4, nullptr);
            ctx->CSSetShader(m_csMvPrefixArgs.Get(), nullptr, 0);
            ctx->Dispatch(1u, 1u, 1u);

            // Pass 5: CSMultiViewCoarseFallback (0 groups on normal frames; root-only crack-free fallback on overflow)
            ctx->CSSetUnorderedAccessViews(0, 4, uavsP3, nullptr);
            ctx->CSSetShader(useMvWpo ? m_csMvCoarseFallbackWpo.Get() : m_csMvCoarseFallback.Get(), nullptr, 0);
            ctx->DispatchIndirect(m_mvArgs.Get(), 256u);

            // Pass 6: CSMultiViewFinalizeRetry (immediate 1-thread no-op when normal pass succeeded)
            ctx->CSSetUnorderedAccessViews(0, 4, uavsP4, nullptr);
            ctx->CSSetShader(m_csMvFinalizeRetry.Get(), nullptr, 0);
            ctx->Dispatch(1u, 1u, 1u);

            // Pass 7: CSMultiViewEmitIndices -> VisibleShadowIndices (u3) across all 12 view*bucket spans
            ID3D11UnorderedAccessView* uavsP7[4] = {
                nullptr, m_mvCountersUav.Get(), nullptr, m_dagVisibleIndicesUav.Get()
            };
            ctx->CSSetUnorderedAccessViews(0, 4, uavsP7, nullptr);
            ID3D11ShaderResourceView* survSrv = m_dagSurvivorsSrv.Get();
            ctx->CSSetShaderResources(10, 1, &survSrv);
            ctx->CSSetShader(m_csMvEmitIndices.Get(), nullptr, 0);
            ctx->DispatchIndirect(m_mvArgs.Get(), 240u);

            ID3D11UnorderedAccessView* nullUavs[4] = {};
            ID3D11ShaderResourceView* nullSrvs[11] = {};
            ID3D11Buffer* nullCbs[2] = {};
            ctx->CSSetUnorderedAccessViews(0, 4, nullUavs, nullptr);
            ctx->CSSetShaderResources(0, 11, nullSrvs);
            ctx->CSSetConstantBuffers(0, 2, nullCbs);
            ctx->CSSetShader(nullptr, nullptr, 0);
        }
        if (slot) {
            ctx->End(slot->afterCull.Get());
        }

        // ---- Back-to-back per-view HW shadow draws (zero CS<->VS ping-pong between views!) ---------------
        auto uploadVsmCB = [&](const PerViewPrep& pv) -> bool {
            ShadowVsmCB vcb{};
            std::memcpy(vcb.pageDirtyMask, pv.evictMask.data(), sizeof(vcb.pageDirtyMask));
            vcb.shiftPxX = pv.vsmShiftX;
            vcb.shiftPxY = pv.vsmShiftY;
            vcb.shiftZ = 0.0f;
            vcb.clearDepth = pv.clearDepth;
            vcb.quadOriginX = 0u;
            vcb.quadOriginY = 0u;
            vcb.quadWidth = pv.quadW;
            vcb.quadHeight = pv.quadH;
            D3D11_MAPPED_SUBRESOURCE vm{};
            if (FAILED(ctx->Map(m_vsmCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &vm))) {
                return false;
            }
            std::memcpy(vm.pData, &vcb, sizeof(vcb));
            ctx->Unmap(m_vsmCB.Get(), 0);
            return true;
        };
        auto runVsmShift = [&](std::uint32_t ci, const PerViewPrep& pv) -> bool {
            VsmQuadTarget* scratch = EnsureVsmScratch(pv.quadW, pv.quadH);
            if (!scratch) {
                return false;
            }
            VsmQuadTarget& qt = m_vsmQuads[ci];
            const D3D11_VIEWPORT localVp{ 0.0f, 0.0f, static_cast<float>(pv.quadW), static_cast<float>(pv.quadH), 0.0f, 1.0f };
            const D3D11_RECT localFull{ 0L, 0L, static_cast<LONG>(pv.quadW), static_cast<LONG>(pv.quadH) };
            ID3D11ShaderResourceView* nullSrv = nullptr;
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            ctx->IASetInputLayout(nullptr);
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
            ctx->HSSetShader(nullptr, nullptr, 0);
            ctx->DSSetShader(nullptr, nullptr, 0);
            ctx->GSSetShader(nullptr, nullptr, 0);
            ctx->RSSetViewports(1, &localVp);
            ctx->RSSetScissorRects(1, &localFull);
            ctx->RSSetState(m_rsFullscreenScissor.Get());
            ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
            ctx->OMSetDepthStencilState(m_dssAlways.Get(), 0u);
            ctx->OMSetRenderTargets(0, nullptr, scratch->dsv.Get());
            ctx->VSSetShader(m_vsVsmFullscreen.Get(), nullptr, 0);
            ctx->PSSetShader(m_psVsmShift.Get(), nullptr, 0);
            ctx->PSSetConstantBuffers(0, 1, m_vsmCB.GetAddressOf());
            ID3D11ShaderResourceView* prevSrv = qt.srv.Get();
            ctx->PSSetShaderResources(0, 1, &prevSrv);
            ctx->Draw(3u, 0u);
            ctx->PSSetShaderResources(0, 1, &nullSrv);
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            std::swap(qt, *scratch);
            return true;
        };
        auto runVsmComposite = [&](const ShadowCascadeDesc& cascade, const PerViewPrep& pv) {
            ID3D11ShaderResourceView* nullSrv = nullptr;
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
            ctx->IASetInputLayout(nullptr);
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
            ctx->HSSetShader(nullptr, nullptr, 0);
            ctx->DSSetShader(nullptr, nullptr, 0);
            ctx->GSSetShader(nullptr, nullptr, 0);
            ctx->VSSetShader(m_vsVsmFullscreen.Get(), nullptr, 0);
            ctx->PSSetShader(m_psVsmComposite.Get(), nullptr, 0);
            ctx->PSSetConstantBuffers(0, 1, m_vsmCB.GetAddressOf());
            ID3D11ShaderResourceView* cacheSrv = m_vsmQuads[cascade.cascadeIndex].srv.Get();
            ctx->PSSetShaderResources(0, 1, &cacheSrv);
            ctx->RSSetViewports(1, &cascade.viewport);
            ctx->RSSetScissorRects(1, &pv.scissor);
            ctx->RSSetState(m_rsFullscreenScissor.Get());
            ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
            ctx->OMSetDepthStencilState(pv.reverseDepth ? m_dssGreater.Get() : m_dssLess.Get(), 0u);
            ctx->OMSetRenderTargets(0, nullptr, cascade.shadowDSV);
            ctx->Draw(3u, 0u);
            ctx->PSSetShaderResources(0, 1, &nullSrv);
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
        };

        ID3D11ShaderResourceView* vsSrvs[6] = {
            m_dagInstancesSrv.Get(), m_dagClustersSrv.Get(), m_dagVerticesSrv.Get(),
            m_dagMaterialsSrv.Get(), m_dagSurvivorsSrv.Get(), m_dagAssetsSrv.Get()
        };
        ID3D11ShaderResourceView* nullSrvs6[6] = {};
        std::array<std::uint32_t, kMaxMultiViews> drawsPerView{};

        for (std::uint32_t v = 0; v < viewCount; ++v) {
            const ShadowCascadeDesc& cascade = views[v];
            const PerViewPrep& pv = prep[v];
            const std::uint32_t ci = cascade.cascadeIndex;
            std::uint32_t draws = 0u;

            if (pv.useVsm && pv.dirtyPages == 0u) {
                if (!uploadVsmCB(pv)) {
                    for (std::uint32_t r = v; r < viewCount; ++r) {
                        m_vsmStates[views[r].cascadeIndex].valid = false;
                        if (slot) ctx->End(slot->afterView[r].Get());
                    }
                    if (slot) ctx->End(slot->disjoint.Get());
                    return false;
                }
                if (pv.vsmShiftNeeded) {
                    if (!runVsmShift(ci, pv)) {
                        for (std::uint32_t r = v; r < viewCount; ++r) {
                            m_vsmStates[views[r].cascadeIndex].valid = false;
                            if (slot) ctx->End(slot->afterView[r].Get());
                        }
                        if (slot) ctx->End(slot->disjoint.Get());
                        return false;
                    }
                    ++draws;
                }
                runVsmComposite(cascade, pv);
                ++draws;
            } else {
                ID3D11DepthStencilView* targetDsv = cascade.shadowDSV;
                D3D11_VIEWPORT targetVp = cascade.viewport;
                std::array<D3D11_RECT, 2> drawScissors{ pv.scissor, pv.scissor };
                std::uint32_t drawScissorCount = 1u;

                if (pv.useVsm) {
                    if (!uploadVsmCB(pv)) {
                        for (std::uint32_t r = v; r < viewCount; ++r) {
                            m_vsmStates[views[r].cascadeIndex].valid = false;
                            if (slot) ctx->End(slot->afterView[r].Get());
                        }
                        if (slot) ctx->End(slot->disjoint.Get());
                        return false;
                    }
                    targetVp = { 0.0f, 0.0f, static_cast<float>(pv.quadW), static_cast<float>(pv.quadH), 0.0f, 1.0f };
                    const D3D11_RECT localFull{ 0L, 0L, static_cast<LONG>(pv.quadW), static_cast<LONG>(pv.quadH) };
                    drawScissors[0] = localFull;
                    drawScissors[1] = localFull;
                    if (pv.dirtyPages >= pv.totalPages) {
                        ctx->ClearDepthStencilView(m_vsmQuads[ci].dsv.Get(), D3D11_CLEAR_DEPTH, pv.clearDepth, 0);
                    } else if (pv.vsmShiftNeeded) {
                        if (!runVsmShift(ci, pv)) {
                            for (std::uint32_t r = v; r < viewCount; ++r) {
                                m_vsmStates[views[r].cascadeIndex].valid = false;
                                if (slot) ctx->End(slot->afterView[r].Get());
                            }
                            if (slot) ctx->End(slot->disjoint.Get());
                            return false;
                        }
                        ++draws;
                    } else {
                        ctx->IASetInputLayout(nullptr);
                        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                        ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
                        ctx->HSSetShader(nullptr, nullptr, 0);
                        ctx->DSSetShader(nullptr, nullptr, 0);
                        ctx->GSSetShader(nullptr, nullptr, 0);
                        ctx->RSSetViewports(1, &targetVp);
                        ctx->RSSetScissorRects(1, &localFull);
                        ctx->RSSetState(m_rsFullscreenScissor.Get());
                        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
                        ctx->OMSetDepthStencilState(m_dssAlways.Get(), 0u);
                        ctx->OMSetRenderTargets(0, nullptr, m_vsmQuads[ci].dsv.Get());
                        ctx->VSSetShader(m_vsVsmClearPages.Get(), nullptr, 0);
                        ctx->VSSetConstantBuffers(0, 1, m_vsmCB.GetAddressOf());
                        ctx->PSSetShader(nullptr, nullptr, 0);
                        ctx->Draw(256u * 6u, 0u);
                        ++draws;
                    }
                    targetDsv = m_vsmQuads[ci].dsv.Get();
                    if (pv.dirtyPages < pv.totalPages) {
                        if (pv.evictPages == 0u) {
                            drawScissorCount = 0u;
                            if (pv.exposeRect0[0] < pv.exposeRect0[2] && pv.exposeRect0[1] < pv.exposeRect0[3]) {
                                drawScissors[drawScissorCount++] = {
                                    static_cast<LONG>(pv.exposeRect0[0]), static_cast<LONG>(pv.exposeRect0[1]),
                                    static_cast<LONG>(pv.exposeRect0[2]), static_cast<LONG>(pv.exposeRect0[3])
                                };
                            }
                            if (pv.exposeRect1[0] < pv.exposeRect1[2] && pv.exposeRect1[1] < pv.exposeRect1[3]) {
                                drawScissors[drawScissorCount++] = {
                                    static_cast<LONG>(pv.exposeRect1[0]), static_cast<LONG>(pv.exposeRect1[1]),
                                    static_cast<LONG>(pv.exposeRect1[2]), static_cast<LONG>(pv.exposeRect1[3])
                                };
                            }
                            if (drawScissorCount == 0u) {
                                drawScissors[0] = localFull;
                                drawScissorCount = 1u;
                            }
                        } else if (pv.exposedPx == 0u) {
                            drawScissorCount = VsmBuildDirtyScissorRects(pv.evictMask, 0u, 0u, pv.quadW, pv.quadH, drawScissors);
                            if (drawScissorCount == 0u) {
                                drawScissors[0] = localFull;
                                drawScissorCount = 1u;
                            }
                        } else {
                            LONG bx0 = static_cast<LONG>(pv.quadW), by0 = static_cast<LONG>(pv.quadH), bx1 = 0L, by1 = 0L;
                            auto expand = [&](LONG x0, LONG y0, LONG x1, LONG y1) {
                                if (x0 < x1 && y0 < y1) {
                                    bx0 = std::min(bx0, x0); by0 = std::min(by0, y0);
                                    bx1 = std::max(bx1, x1); by1 = std::max(by1, y1);
                                }
                            };
                            expand(static_cast<LONG>(pv.exposeRect0[0]), static_cast<LONG>(pv.exposeRect0[1]),
                                   static_cast<LONG>(pv.exposeRect0[2]), static_cast<LONG>(pv.exposeRect0[3]));
                            expand(static_cast<LONG>(pv.exposeRect1[0]), static_cast<LONG>(pv.exposeRect1[1]),
                                   static_cast<LONG>(pv.exposeRect1[2]), static_cast<LONG>(pv.exposeRect1[3]));
                            for (std::uint32_t r = 0u; r < pv.numRows; ++r) {
                                for (std::uint32_t c = 0u; c < pv.numCols; ++c) {
                                    if (VsmGetPageBit(pv.evictMask, c, r)) {
                                        expand(static_cast<LONG>(c * pv.pageW), static_cast<LONG>(r * pv.pageH),
                                               static_cast<LONG>(std::min((c + 1u) * pv.pageW, pv.quadW)),
                                               static_cast<LONG>(std::min((r + 1u) * pv.pageH, pv.quadH)));
                                    }
                                }
                            }
                            drawScissors[0] = (bx0 < bx1 && by0 < by1) ? D3D11_RECT{ bx0, by0, bx1, by1 } : localFull;
                            drawScissorCount = 1u;
                        }
                    }
                }

                // Draw view v using its [v*3 + 0..2] indirect draw args (only when view participated in cull).
                if ((activeViewsMask & (1u << v)) != 0u) {
                    const bool viewDrawWpo = useMvWpo && pv.treeWind[2] > 0.0f;
                    ID3D11Buffer* viewDrawCB = viewDrawWpo ? m_dagWpoCascadeCB.Get() : m_dagCascadeCB.Get();
                    ShadowDagCascadeCB drawBase{};
                    drawBase.viewProjRel = cascade.viewProjRel;
                    drawBase.posAdjust[0] = cascade.posAdjust.x;
                    drawBase.posAdjust[1] = cascade.posAdjust.y;
                    drawBase.posAdjust[2] = cascade.posAdjust.z;
                    drawBase.clampedPancake = cascade.clampedPancake ? 1u : 0u;
                    drawBase.isParabolic = cascade.isParabolic ? 1u : 0u;
                    drawBase.parabolaParam[0] = cascade.parabolaParam.x;
                    drawBase.parabolaParam[1] = cascade.parabolaParam.y;
                    D3D11_MAPPED_SUBRESOURCE dm{};
                    if (FAILED(ctx->Map(viewDrawCB, 0, D3D11_MAP_WRITE_DISCARD, 0, &dm))) {
                        for (std::uint32_t r = v; r < viewCount; ++r) {
                            m_vsmStates[views[r].cascadeIndex].valid = false;
                            if (slot) ctx->End(slot->afterView[r].Get());
                        }
                        if (slot) ctx->End(slot->disjoint.Get());
                        return false;
                    }
                    if (viewDrawWpo) {
                        ShadowDagCascadeWpoCB drawWpo{};
                        drawWpo.base = drawBase;
                        std::memcpy(drawWpo.treeWind, pv.treeWind, sizeof(drawWpo.treeWind));
                        std::memcpy(drawWpo.wpoCameraAndCutoff, pv.wpoCameraAndCutoff, sizeof(drawWpo.wpoCameraAndCutoff));
                        std::memcpy(dm.pData, &drawWpo, sizeof(drawWpo));
                    } else {
                        std::memcpy(dm.pData, &drawBase, sizeof(drawBase));
                    }
                    ctx->Unmap(viewDrawCB, 0);

                    ctx->IASetInputLayout(nullptr);
                    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    ctx->IASetIndexBuffer(m_dagVisibleIndices.Get(), DXGI_FORMAT_R32_UINT, 0);
                    ctx->HSSetShader(nullptr, nullptr, 0);
                    ctx->DSSetShader(nullptr, nullptr, 0);
                    ctx->GSSetShader(nullptr, nullptr, 0);
                    ctx->VSSetShaderResources(0, 6, vsSrvs);
                    ctx->VSSetConstantBuffers(1, 1, &viewDrawCB);
                    ctx->RSSetViewports(1, &targetVp);
                    ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
                    ctx->OMSetDepthStencilState(cascade.liveCascadeDSS ? cascade.liveCascadeDSS : m_defaultDss.Get(),
                        cascade.liveCascadeDSS ? cascade.stencilRef : 0u);
                    ctx->OMSetRenderTargets(0, nullptr, targetDsv);

                    ID3D11VertexShader* vsDepth = viewDrawWpo ? m_vsDagDepthWpo.Get() : m_vsDagDepth.Get();
                    ID3D11VertexShader* vsAlpha = viewDrawWpo ? m_vsDagAlphaWpo.Get() : m_vsDagAlpha.Get();
                    ID3D11VertexShader* vsPbDepth = viewDrawWpo ? m_vsDagParabolicDepthWpo.Get() : m_vsDagParabolicDepth.Get();
                    ID3D11VertexShader* vsPbAlpha = viewDrawWpo ? m_vsDagParabolicAlphaWpo.Get() : m_vsDagParabolicAlpha.Get();

                    bool alphaBound = false;
                    for (std::uint32_t b = 0; b < kBucketCount; ++b) {
                        if (!m_dagBucketUsed[b]) {
                            continue;
                        }
                        ctx->RSSetState(b == 0u ? pv.rsBack : pv.rsNone);
                        if (b == 2u) {
                            ID3D11ShaderResourceView* atlas[] = {
                                m_atlasSrv ? m_atlasSrv.Get() : m_whiteAtlasSrv.Get(),
                                m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_whiteAtlasSrv.Get()
                            };
                            ctx->VSSetShader(cascade.isParabolic ? vsPbAlpha : vsAlpha, nullptr, 0);
                            ctx->PSSetShader(m_psDagAlpha.Get(), nullptr, 0);
                            ctx->PSSetShaderResources(10, 2, atlas);
                            ctx->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
                            alphaBound = true;
                        } else {
                            ctx->VSSetShader(cascade.isParabolic ? vsPbDepth : vsDepth, nullptr, 0);
                            ctx->PSSetShader(nullptr, nullptr, 0);
                        }
                        const UINT argOffset = (v * kBucketCount + b) * 20u;
                        for (std::uint32_t r = 0u; r < drawScissorCount; ++r) {
                            ctx->RSSetScissorRects(1, &drawScissors[r]);
                            ctx->DrawIndexedInstancedIndirect(m_mvArgs.Get(), argOffset);
                            ++draws;
                        }
                    }

                    ctx->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
                    ctx->VSSetShaderResources(0, 6, nullSrvs6);
                    if (alphaBound) {
                        ctx->PSSetShaderResources(10, 2, nullSrvs6);
                    }
                    ctx->OMSetRenderTargets(0, nullptr, nullptr);
                }

                if (pv.useVsm) {
                    runVsmComposite(cascade, pv);
                    ++draws;
                }
            }

            if (pv.commitVsmState) {
                m_vsmStates[ci] = pv.nextVsmSt;
                // Never commit a VSM redraw as valid without a query slot to monitor overflow readback.
                if (pv.useVsm && pv.dirtyPages > 0u && !slot) {
                    m_vsmStates[ci].valid = false;
                }
            }
            drawsPerView[v] = draws;
            if (slot) {
                ctx->End(slot->afterView[v].Get());
            }
        }

        if (slot) {
            if (activeViewsMask != 0u) {
                D3D11_BOX box{ 0u, 0u, 0u, kMvCounterReadbackBytes, 1u, 1u };
                ctx->CopySubresourceRegion(slot->counters.Get(), 0, 0, 0, 0, m_mvCounters.Get(), 0, &box);
            }
            ctx->End(slot->disjoint.Get());
            slot->viewCount = viewCount;
            slot->activeViewsMask = activeViewsMask;
            slot->sceneGeneration = m_sceneGeneration;
            slot->skipReadback = (activeViewsMask == 0u);
            for (std::uint32_t v = 0; v < viewCount; ++v) {
                const ShadowCascadeDesc& cascade = views[v];
                const PerViewPrep& pv = prep[v];
                const std::uint32_t ci = cascade.cascadeIndex;
                ShadowCascadeStats partial{};
                partial.sourceFrame = cascade.sourceFrame;
                partial.sourcePass = cascade.sourcePass;
                partial.activeCount = static_cast<std::uint32_t>(cascade.activeInstanceIndices.size());
                partial.totalInstances = m_instanceCount;
                partial.indirectDraws = drawsPerView[v];
                partial.vsmDirtyPages = pv.useVsm ? pv.dirtyPages : pv.totalPages;
                partial.vsmCachedPages = pv.useVsm ? (pv.totalPages - std::min(pv.dirtyPages, pv.totalPages)) : 0u;
                partial.vsmCacheHit = pv.useVsm && (pv.dirtyPages == 0u);
                partial.dagMode = true;
                slot->partials[v] = partial;
                slot->cascadeIndices[v] = ci;
                slot->sequences[v] = ++m_rings[ci].submitted;
            }
            slot->pending = true;
            m_mvSlotNext = (m_mvSlotNext + 1u) % kQueryRingSize;
        }

        if (!outStats.empty()) {
            if (!slot || !ResolveMvSlot(*slot, true, outStats)) {
                for (std::uint32_t v = 0; v < viewCount && v < outStats.size(); ++v) {
                    const PerViewPrep& pv = prep[v];
                    outStats[v].totalInstances = m_instanceCount;
                    outStats[v].indirectDraws = drawsPerView[v];
                    outStats[v].vsmDirtyPages = pv.useVsm ? pv.dirtyPages : pv.totalPages;
                    outStats[v].vsmCachedPages = pv.useVsm ? (pv.totalPages - std::min(pv.dirtyPages, pv.totalPages)) : 0u;
                    outStats[v].vsmCacheHit = pv.useVsm && (pv.dirtyPages == 0u);
                    outStats[v].dagMode = true;
                }
            }
        }
        bool mvRanVsm = false;
        std::uint64_t mvFrame = 0u;
        for (std::uint32_t v = 0; v < viewCount; ++v) {
            if (prep[v].useVsm) {
                mvRanVsm = true;
            }
            if (mvFrame == 0u && views[v].sourceFrame != 0u) {
                mvFrame = views[v].sourceFrame;
            }
        }
        RecordFrameActivity(mvFrame, false, mvRanVsm, true);
        return true;
    }
}
