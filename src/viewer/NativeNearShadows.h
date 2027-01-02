#pragma once

#include <DirectXMath.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

struct ID3D11ShaderResourceView;

namespace snan::viewer {

struct NativeNearShadowCascade {
    // Row-major, row-vector convention: mul(float4(rel, 1), relToLight) -> (u, v, depth, 1).
    // posAdjust is pre-folded on CPU in double precision to avoid float32 precision loss far from origin.
    DirectX::XMFLOAT4X4 relToLight{};
    DirectX::XMFLOAT4 uvBounds{}; // x=minU, y=minV, z=maxU, w=maxV (inset 1.5 texels inside cascade port)
    float startSplit{};           // linear view-space start distance (world units)
    float endSplit{};             // linear view-space end distance (world units)
    float texelWorldSize{1.0f};   // approximate world units per shadow map texel (for normal-offset bias)
    std::uint32_t arraySlice{};   // slice index when isTextureArray == true
    bool valid{};
    bool wasTransposed{};
    bool wasAbsolute{};
    bool portWasBaked{};
    const char* rejectReason{};
    float mappedSpan{};
};

// Borrowed live directional shadow-map snapshot captured from BSShadowDirectionalLight after its
// cascades finish rendering. Valid only during the current render-thread frame.
struct NativeNearShadows {
    static constexpr std::size_t kMaxCascades = 3u;
    ID3D11ShaderResourceView* primarySrv{};   // kSHADOWMAPS_ESRAM (or matched descriptor target) depth SRV
    bool isTextureArray{};
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t arraySize{1u};
    std::uint32_t cascadeCount{};
    std::array<NativeNearShadowCascade, kMaxCascades> cascades{};
    float maxSplitDistance{};
    bool active{};
};

// Shared 16-byte aligned constant buffer layout for both NaniteComposite.hlsl (b1) and CommunityLighting.hlsl (b7).
struct alignas(16) NativeNearShadowCB {
    DirectX::XMFLOAT4X4 relToLight[NativeNearShadows::kMaxCascades]{};
    DirectX::XMFLOAT4 uvBounds[NativeNearShadows::kMaxCascades]{};
    // x = startSplit, y = endSplit, z = texelWorldSize, w = float(arraySlice)
    DirectX::XMFLOAT4 cascadeParams[NativeNearShadows::kMaxCascades]{};
    // x = maxSplitDistance, y = rcpTexW, z = rcpTexH, w = shadowStrength (ENB) / unused (CS)
    DirectX::XMFLOAT4 shadowMeta{};
    std::uint32_t cascadeCount{};
    // bit 0 = isTextureArray
    std::uint32_t flags{};
    float pad0{};
    float pad1{};
};
static_assert(sizeof(NativeNearShadowCB) == 320u);
static_assert(offsetof(NativeNearShadowCB, uvBounds) == 192u);
static_assert(offsetof(NativeNearShadowCB, cascadeParams) == 240u);
static_assert(offsetof(NativeNearShadowCB, shadowMeta) == 288u);
static_assert(offsetof(NativeNearShadowCB, cascadeCount) == 304u);

namespace near_shadow_detail {

inline bool IsFiniteMatrix(const DirectX::XMFLOAT4X4& m) noexcept {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(m.m[r][c])) return false;
        }
    }
    return true;
}

inline DirectX::XMFLOAT4X4 Transpose4x4(const DirectX::XMFLOAT4X4& m) noexcept {
    DirectX::XMFLOAT4X4 t{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            t.m[r][c] = m.m[c][r];
    return t;
}

struct Vec4D {
    double x{}, y{}, z{}, w{};
};

inline Vec4D TransformRowVecD(double px, double py, double pz, const DirectX::XMFLOAT4X4& m) noexcept {
    return {
        px * m.m[0][0] + py * m.m[1][0] + pz * m.m[2][0] + m.m[3][0],
        px * m.m[0][1] + py * m.m[1][1] + pz * m.m[2][1] + m.m[3][1],
        px * m.m[0][2] + py * m.m[1][2] + pz * m.m[2][2] + m.m[3][2],
        px * m.m[0][3] + py * m.m[1][3] + pz * m.m[2][3] + m.m[3][3],
    };
}

} // namespace near_shadow_detail

// Validates and normalizes a live BSShadowDirectionalLight ShadowmapDescriptor::lightTransform into a
// camera-relative row-vector matrix mapping `rel -> (u, v, depth, 1)` directly in texture UV space.
// Fails closed (valid = false) if any matrix entry, probe projection, or UV bound is invalid.
[[nodiscard]] inline NativeNearShadowCascade BuildNativeNearShadowCascade(
    const DirectX::XMFLOAT4X4& rawLightTransform,
    std::int32_t portLeft, std::int32_t portRight, std::int32_t portTop, std::int32_t portBottom,
    std::uint32_t texW, std::uint32_t texH, bool isArray, std::uint32_t arraySlice,
    float startSplit, float endSplit,
    const DirectX::XMFLOAT3& posAdjust, const DirectX::XMFLOAT3& eyeWorld,
    const DirectX::XMFLOAT3& camForward, float orthoWidth = 0.0f) noexcept {
    NativeNearShadowCascade out{};
    if (texW < 64u || texH < 64u || !std::isfinite(endSplit) || endSplit <= 1.0f ||
        !std::isfinite(startSplit) || startSplit < 0.0f ||
        !near_shadow_detail::IsFiniteMatrix(rawLightTransform)) {
        out.rejectReason = "bad-dims-split-or-matrix";
        return out;
    }
    if (!std::isfinite(posAdjust.x) || !std::isfinite(posAdjust.y) || !std::isfinite(posAdjust.z) ||
        !std::isfinite(eyeWorld.x) || !std::isfinite(eyeWorld.y) || !std::isfinite(eyeWorld.z) ||
        !std::isfinite(camForward.x) || !std::isfinite(camForward.y) || !std::isfinite(camForward.z)) {
        out.rejectReason = "nonfinite-camera";
        return out;
    }

    // Determine normalized port UV rectangle inside the texture.
    double portU0 = 0.0, portV0 = 0.0, portU1 = 1.0, portV1 = 1.0;
    bool subRectAtlas = false;
    if (!isArray) {
        const std::int32_t pL = std::min(portLeft, portRight);
        const std::int32_t pR = std::max(portLeft, portRight);
        const std::int32_t pT = std::min(portTop, portBottom);
        const std::int32_t pB = std::max(portTop, portBottom);
        if (pL >= 0 && pT >= 0 && pR > pL && pB > pT &&
            pR <= static_cast<std::int32_t>(texW) && pB <= static_cast<std::int32_t>(texH)) {
            portU0 = static_cast<double>(pL) / static_cast<double>(texW);
            portU1 = static_cast<double>(pR) / static_cast<double>(texW);
            portV0 = static_cast<double>(pT) / static_cast<double>(texH);
            portV1 = static_cast<double>(pB) / static_cast<double>(texH);
            subRectAtlas = (pR - pL) < static_cast<std::int32_t>(texW) ||
                           (pB - pT) < static_cast<std::int32_t>(texH);
        }
    }

    const double fwdLen = std::sqrt(double(camForward.x) * camForward.x +
                                    double(camForward.y) * camForward.y +
                                    double(camForward.z) * camForward.z);
    const double fx = fwdLen > 1e-5 ? double(camForward.x) / fwdLen : 0.0;
    const double fy = fwdLen > 1e-5 ? double(camForward.y) / fwdLen : 1.0;
    const double fz = fwdLen > 1e-5 ? double(camForward.z) / fwdLen : 0.0;
    // Guard against endSplit < 133.3 where clamping [100, endSplit*0.75] would invert bounds.
    const double probeDist = std::min(std::max(0.5 * (double(startSplit) + double(endSplit)), 100.0),
                                      double(endSplit) * 0.75);
    const double pAbsX = double(eyeWorld.x) + fx * probeDist;
    const double pAbsY = double(eyeWorld.y) + fy * probeDist;
    const double pAbsZ = double(eyeWorld.z) + fz * probeDist;
    const double pRelX = pAbsX - double(posAdjust.x);
    const double pRelY = pAbsY - double(posAdjust.y);
    const double pRelZ = pAbsZ - double(posAdjust.z);

    // Detect row-vector (v * M: col3 == {0,0,0,1}) vs column-vector (M * v: row3 == {0,0,0,1}).
    const float col3Err = std::abs(rawLightTransform.m[0][3]) + std::abs(rawLightTransform.m[1][3]) +
                          std::abs(rawLightTransform.m[2][3]);
    const float row3Err = std::abs(rawLightTransform.m[3][0]) + std::abs(rawLightTransform.m[3][1]) +
                          std::abs(rawLightTransform.m[3][2]);
    const bool transpose = (col3Err > 1e-4f && row3Err <= 1e-4f);
    DirectX::XMFLOAT4X4 mat = transpose ? near_shadow_detail::Transpose4x4(rawLightTransform) : rawLightTransform;

    const double rawScaleU = std::sqrt(double(mat.m[0][0]) * mat.m[0][0] +
                                       double(mat.m[1][0]) * mat.m[1][0] +
                                       double(mat.m[2][0]) * mat.m[2][0]);
    // Fail closed unless orthoWidth is valid and its mapped UV/NDC span matches a known class;
    // never guess UV vs NDC from a single probe point (a centered NDC probe near (0,0) looks like UV).
    if (!std::isfinite(orthoWidth) || !(orthoWidth > 1.0f) || !(rawScaleU > 1e-9)) {
        out.rejectReason = "missing-ortho-width";
        return out;
    }
    const double orthoMappedSpan = rawScaleU * double(orthoWidth);
    out.mappedSpan = static_cast<float>(orthoMappedSpan);
    const double portSpanU = portU1 - portU0;

    enum class MatrixSpace { Unknown, Ndc, BakedSubRectUv, FullUv };
    MatrixSpace space = MatrixSpace::Unknown;
    if (std::abs(orthoMappedSpan - 2.0) <= 0.25) {
        space = MatrixSpace::Ndc;
    } else if (subRectAtlas && std::abs(orthoMappedSpan - portSpanU) <= std::max(0.15 * portSpanU, 0.05) &&
               std::abs(orthoMappedSpan - 1.0) > 0.15) {
        space = MatrixSpace::BakedSubRectUv;
    } else if (std::abs(orthoMappedSpan - 1.0) <= 0.15) {
        space = MatrixSpace::FullUv;
    } else {
        out.rejectReason = "ortho-span-mismatch";
        return out;
    }

    const auto evalValid = [&](double px, double py, double pz, bool& isNdc, bool& portBaked) noexcept -> bool {
        const auto v = near_shadow_detail::TransformRowVecD(px, py, pz, mat);
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) || !std::isfinite(v.w)) return false;
        if (std::abs(v.w - 1.0) > 1e-2) return false;
        if (v.z < -0.15 || v.z > 1.15) return false;
        switch (space) {
        case MatrixSpace::Ndc:
            if (v.x >= -1.05 && v.x <= 1.05 && v.y >= -1.05 && v.y <= 1.05) {
                isNdc = true;
                portBaked = false;
                return true;
            }
            return false;
        case MatrixSpace::BakedSubRectUv:
            if (v.x >= portU0 - 0.05 && v.x <= portU1 + 0.05 && v.y >= portV0 - 0.05 && v.y <= portV1 + 0.05) {
                isNdc = false;
                portBaked = true;
                return true;
            }
            return false;
        case MatrixSpace::FullUv:
            if (v.x >= -0.05 && v.x <= 1.05 && v.y >= -0.05 && v.y <= 1.05) {
                isNdc = false;
                portBaked = !subRectAtlas;
                return true;
            }
            return false;
        default:
            return false;
        }
    };

    bool isNdc = false;
    bool portBaked = true;
    bool wasAbsolute = true;
    if (!evalValid(pAbsX, pAbsY, pAbsZ, isNdc, portBaked)) {
        wasAbsolute = false;
        if (!evalValid(pRelX, pRelY, pRelZ, isNdc, portBaked)) {
            out.rejectReason = "probe-oob";
            return out;
        }
    }

    // Build double-precision matrix in camera-relative space so row 3 absorbs posAdjust without float32 jitter.
    double d[4][4]{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            d[r][c] = static_cast<double>(mat.m[r][c]);

    if (wasAbsolute) {
        for (int c = 0; c < 4; ++c) {
            d[3][c] += double(posAdjust.x) * d[0][c] +
                       double(posAdjust.y) * d[1][c] +
                       double(posAdjust.z) * d[2][c];
        }
    }
    if (isNdc) {
        // Map NDC [-1,1] -> UV [0,1] (D3D11 Y flipped: v = -0.5*y + 0.5).
        for (int r = 0; r < 4; ++r) {
            d[r][0] = d[r][0] * 0.5;
            d[r][1] = d[r][1] * -0.5;
        }
        d[3][0] += 0.5;
        d[3][1] += 0.5;
    }
    if (subRectAtlas && !portBaked) {
        const double su = portU1 - portU0;
        const double sv = portV1 - portV0;
        for (int r = 0; r < 4; ++r) {
            d[r][0] *= su;
            d[r][1] *= sv;
        }
        d[3][0] += portU0;
        d[3][1] += portV0;
    }

    // Compute approximate world units per shadow texel from the UV column magnitudes.
    const double scaleU = std::sqrt(d[0][0] * d[0][0] + d[1][0] * d[1][0] + d[2][0] * d[2][0]);
    const double scaleV = std::sqrt(d[0][1] * d[0][1] + d[1][1] * d[1][1] + d[2][1] * d[2][1]);
    const double uvPerWorld = 0.5 * (scaleU * double(texW) + scaleV * double(texH));
    if (!(uvPerWorld > 1e-6) || !std::isfinite(uvPerWorld)) {
        return out;
    }
    const float texelWorldSize = static_cast<float>(std::clamp(1.0 / uvPerWorld, 0.25, 64.0));

    const double padU = 1.5 / static_cast<double>(texW);
    const double padV = 1.5 / static_cast<double>(texH);
    const double minU = portU0 + padU;
    const double minV = portV0 + padV;
    const double maxU = portU1 - padU;
    const double maxV = portV1 - padV;
    if (!(maxU > minU && maxV > minV)) {
        return out;
    }

    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out.relToLight.m[r][c] = static_cast<float>(d[r][c]);
    if (!near_shadow_detail::IsFiniteMatrix(out.relToLight)) {
        return {};
    }

    out.uvBounds = {static_cast<float>(minU), static_cast<float>(minV),
                    static_cast<float>(maxU), static_cast<float>(maxV)};
    out.startSplit = startSplit;
    out.endSplit = endSplit;
    out.texelWorldSize = texelWorldSize;
    out.arraySlice = arraySlice;
    out.wasTransposed = transpose;
    out.wasAbsolute = wasAbsolute;
    out.portWasBaked = portBaked;
    out.valid = true;
    return out;
}

inline void FillNativeNearShadowCB(const NativeNearShadows& src, float shadowStrength,
                                   NativeNearShadowCB& dst) noexcept {
    dst = {};
    if (!src.active || !src.primarySrv || src.cascadeCount == 0u || src.width == 0u || src.height == 0u) {
        return;
    }
    const std::uint32_t count = std::min<std::uint32_t>(src.cascadeCount, NativeNearShadows::kMaxCascades);
    dst.cascadeCount = count;
    dst.flags = src.isTextureArray ? 1u : 0u;
    dst.shadowMeta = {
        src.maxSplitDistance,
        1.0f / static_cast<float>(src.width),
        1.0f / static_cast<float>(src.height),
        std::clamp(shadowStrength, 0.0f, 1.0f),
    };
    for (std::uint32_t i = 0u; i < count; ++i) {
        const auto& c = src.cascades[i];
        dst.relToLight[i] = c.relToLight;
        dst.uvBounds[i] = c.uvBounds;
        dst.cascadeParams[i] = {c.startSplit, c.endSplit, c.texelWorldSize, static_cast<float>(c.arraySlice)};
    }
}

// Resolves ENB/Vanilla near-cascade darkening strength without popping at dusk/night.
// When ENB shading owns this frame, screenShadow == 0 intentionally means night/overcast (sun luma <= 0.25)
// and must stay 0 rather than falling back to the Vanilla sun-share estimate.
[[nodiscard]] inline float ComputeNearShadowStrength(
    float screenShadow, bool enbShadingActive,
    const DirectX::XMFLOAT3& sunDir, const DirectX::XMFLOAT3& sunColor,
    const DirectX::XMFLOAT3& skyAmbient, const DirectX::XMFLOAT3& groundAmbient) noexcept {
    if (screenShadow > 0.f) {
        return std::clamp(screenShadow * 1.15f, 0.f, 0.72f);
    }
    if (enbShadingActive) {
        return 0.f;
    }
    if (sunDir.z > 0.04f) {
        const float sunLuma = 0.2126f * sunColor.x + 0.7152f * sunColor.y + 0.0722f * sunColor.z;
        const float ambLuma = 0.5f * (0.2126f * (skyAmbient.x + groundAmbient.x) +
                                      0.7152f * (skyAmbient.y + groundAmbient.y) +
                                      0.0722f * (skyAmbient.z + groundAmbient.z));
        const float denom = sunLuma + ambLuma;
        if (denom > 1e-4f) {
            const float day = std::clamp((sunDir.z - 0.04f) / 0.16f, 0.f, 1.f);
            return std::clamp((sunLuma / denom) * 0.70f, 0.f, 0.65f) * day;
        }
    }
    return 0.f;
}

} // namespace snan::viewer
