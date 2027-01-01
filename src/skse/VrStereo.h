#pragma once
#include <DirectXMath.h>
#include <cmath>
#include <d3d11.h>

namespace snan::skse::vr {
enum class Stage { Skip, Overlays, Complete };

// An installed decals hook alone does not mean the host drew the surfaces.
template <class Lighting, class Finish>
Stage LateStage(const Lighting& lighting, bool canDrawEarly, bool mainTarget, bool distantFx, Finish finishEyes) {
    if (canDrawEarly && lighting.UsesHost()) {
        if (finishEyes()) return distantFx ? Stage::Overlays : Stage::Skip;
        if (lighting.UsesHost()) return Stage::Skip;
    }
    return mainTarget ? Stage::Complete : Stage::Skip;
}

// Skyrim VR draws both eyes side by side into one target. An odd column belongs to the right eye.
inline D3D11_VIEWPORT HalfOf(D3D11_VIEWPORT view, unsigned eye) noexcept {
    const float half = std::floor(view.Width * .5f);
    view.TopLeftX += eye ? half : 0.f;
    view.Width = eye ? view.Width - half : half;
    return view;
}

// The matrices are relative to posAdjust.
struct EyeCamera {
    DirectX::XMFLOAT4X4 view{}, proj{};
    DirectX::XMFLOAT3 posAdjust{};
    DirectX::XMVECTOR Position() const noexcept {
        using namespace DirectX;
        return XMVectorAdd(XMMatrixInverse(nullptr, XMLoadFloat4x4(&view)).r[3], XMLoadFloat3(&posAdjust));
    }
};

// What rules out a pair of cameras, or null. Eyes are about 4.5 units apart at the default world scale.
inline const char* Problem(const EyeCamera& left, const EyeCamera& right, const DirectX::XMFLOAT3& worldCamera) noexcept {
    using namespace DirectX;
    for (const auto* eye : {&left, &right}) {
        const auto proj = XMLoadFloat4x4(&eye->proj);
        if (XMMatrixIsNaN(proj) || XMMatrixIsInfinite(proj) || eye->proj._11 == 0.f || eye->proj._34 != 1.f || eye->proj._44 != 0.f)
            return "no perspective projection";
    }
    const auto a = left.Position(), b = right.Position();
    const float apart = XMVectorGetX(XMVector3Length(XMVectorSubtract(a, b)));
    if (!(apart >= .5f && apart <= 20.f)) return "eyes too close together or too far apart";
    const auto middle = XMVectorScale(XMVectorAdd(a, b), .5f);
    const float off = XMVectorGetX(XMVector3Length(XMVectorSubtract(middle, XMLoadFloat3(&worldCamera))));
    return off <= 50.f ? nullptr : "not at the world camera";
}
} // namespace snan::skse::vr
