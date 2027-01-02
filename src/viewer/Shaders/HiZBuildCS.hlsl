// SkyrimNanite - Hierarchical-Z pyramid build (cs_5_0).
//
// Fold the full-resolution source directly into the first half-size level.
//   Standard-Z (Skyrim SE D24, near=0/far=1): keep the FARTHEST depth = max()
//   Reverse-Z  (internal D32_FLOAT, near=1/far=0): keep the FARTHEST depth = min()
// Mip dimensions are max(1, floor(src / 2)). When a source dimension is odd, the last destination texel
// also folds in the 3rd source texel, so every source texel is covered by exactly one destination texel and
// the pyramid can never report a nearer depth than what is really there (never falsely culls).
//
// Map a full-resolution pixel p to min(p >> (level + 1), lastTexel).

#include "StereoCommon.hlsli"

Texture2D<float>   SrcDepth : register(t0);
Texture2D<float>   SceneDepth : register(t1);
StructuredBuffer<uint> SoftwareZ : register(t2);
ByteAddressBuffer PackedVis : register(t3);
RWTexture2D<float> DstDepth : register(u0);

cbuffer NaniteDispatchCB : register(b1)
{
    uint Phase;
    uint SrcWidth;
    uint SrcHeight;
    uint DstWidth;
    uint DstHeight;
    uint SrcCorner; // y << 16 | x of the view within the depth targets
    uint Param5;
    uint Param6;
};

float MergeSceneDepth(float depth, float scene)
{
    // D24 clear is sky. Convert each pixel into private reverse Z before
    // folding. Bias away from the eye for D24 rounding and conversion.
    if (scene > 0.0f && scene < 1.0f)
        depth = max(depth, mad(scene, asfloat(Param5), asfloat(Param6)) - 2e-6f);
    return depth;
}

float4 ReadDepthQuad(Texture2D<float> tex, int3 p)
{
    return float4(tex.Load(p), tex.Load(p, int2(1, 0)),
                  tex.Load(p, int2(0, 1)), tex.Load(p, int2(1, 1)));
}

float FoldDepth(float a, float b)
{
    return (Phase & 8u) != 0 ? min(a, b) : max(a, b);
}

float ReduceDepth(uint2 dst)
{
    const uint2 p = dst * 2u;
    const uint2 corner = uint2(SrcCorner & 0xffffu, SrcCorner >> 16u);
    const uint2 size = uint2(SrcWidth, SrcHeight);
    float z = (Phase & 8u) != 0 ? 1.0f : 0.0f;
    [branch] if (all(p + 1u < size) && all(p + 3u != size))
    {
        const int3 origin = EyeDepthTexel(p, corner);
        float4 d = ReadDepthQuad(SrcDepth, origin);
        if (Phase & 1u)
        {
            const float4 s = ReadDepthQuad(SceneDepth, origin);
            d.x = MergeSceneDepth(d.x, s.x);
            d.y = MergeSceneDepth(d.y, s.y);
            d.z = MergeSceneDepth(d.z, s.z);
            d.w = MergeSceneDepth(d.w, s.w);
        }
        [branch] if (Phase & 2u)
        {
            const uint i = p.y * SrcWidth + p.x;
            uint4 sw;
            [branch] if (Phase & 4u)
                sw = uint4(PackedVis.Load4(i * 8u).yw, PackedVis.Load4((i + SrcWidth) * 8u).yw);
            else
                sw = uint4(SoftwareZ[i], SoftwareZ[i+1], SoftwareZ[i+SrcWidth], SoftwareZ[i+SrcWidth+1]);
            d = max(d, asfloat(sw));
        }
        z = FoldDepth(z, d.x);
        z = FoldDepth(z, d.y);
        z = FoldDepth(z, d.z);
        z = FoldDepth(z, d.w);
    }
    else
    {
        // Includes 1-pixel axes and the extra trailing row/column on odd axes.
        // Logical viewport dimensions may be smaller than the SRV allocation.
        const uint2 last = uint2(dst.x + 1u == DstWidth  ? SrcWidth  - 1u : p.x + 1u,
                                 dst.y + 1u == DstHeight ? SrcHeight - 1u : p.y + 1u);
        [loop] for (uint y = p.y; y <= last.y; ++y)
        {
            [loop] for (uint x = p.x; x <= last.x; ++x)
            {
                const int3 q = EyeDepthTexel(int2(x, y), corner);
                float d = SrcDepth.Load(q);
                if (Phase & 1u)
                    d = MergeSceneDepth(d, SceneDepth.Load(q));
                if (Phase & 2u)
                {
                    const uint i = y * SrcWidth + x;
                    d = max(d, asfloat((Phase & 4u) ? PackedVis.Load(i * 8u + 4u) : SoftwareZ[i]));
                }
                z = FoldDepth(z, d);
            }
        }
    }
    return z;
}

[numthreads(8, 8, 1)]
void HiZReduceCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x < DstWidth && id.y < DstHeight)
        DstDepth[id.xy] = ReduceDepth(id.xy);
}

RWTexture2D<float> NextDepth : register(u1);
groupshared float gsFirst[64];

// The host only pairs when both first-output dimensions are even.
// Every second-level cell is then local to exactly one aligned thread group.
[numthreads(8, 8, 1)]
void HiZPairCS(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    const bool valid = id.x < DstWidth && id.y < DstHeight;
    float z = (Phase & 8u) != 0 ? 1.0f : 0.0f;
    [branch] if (valid)
    {
        z = ReduceDepth(id.xy);
        DstDepth[id.xy] = z;
    }
    gsFirst[lane] = z;
    GroupMemoryBarrierWithGroupSync();
    [branch] if (valid && (lane & 9u) == 0u)
    {
        // This lane is the top left of a 2x2 quad. Mask both low
        // coordinate bits explicitly to bound the shared-memory indices.
        const uint baseLane = lane & 54u;
        float d = FoldDepth(z, gsFirst[baseLane + 1u]);
        d = FoldDepth(d, gsFirst[baseLane + 8u]);
        NextDepth[id.xy >> 1u] = FoldDepth(d, gsFirst[baseLane + 9u]);
    }
}
