// SkyrimNanite - SM5.0 GPU compute transcode-on-stream decoder for SNBC v1 cluster bitstreams (cs_5_0).
//
// Clean-room GPLv3 implementation matching docs/NANITE_BITSTREAM_COMPRESSION.md and
// src/core/ClusterBitstreamCodec.cpp bit-for-bit.
//
// One threadgroup [64, 1, 1] per cluster command.
//   - All 64 threads validate header + bounds (overflow-safe subtraction) and decode vertices in parallel.
//   - Lane 0 decodes the greedy strip + dynamic high-watermark triangle index bitstream.
//   - Fail-closed: any header, count-mismatch, or vertex-range violation zeroes ALL destination
//     vertex and triangle slots (clamped to pool capacities), and any index-stream violation zeroes
//     ALL tc triangle slots (degenerate 0,0,0), while still patching ClustersRW[clusterIndex]
//     offsets to that degenerate slot when patching is requested and valid.

#include "NaniteCommon.hlsli"

#define BITSTREAM_MAX_VERTICES          128u
#define BITSTREAM_MAX_TRIANGLES         128u
#define BITSTREAM_MIN_POS_EXP           (-24)
#define BITSTREAM_MAX_POS_EXP           24
#define BITSTREAM_MIN_UV_EXP            (-16)
#define BITSTREAM_MAX_UV_EXP            12
#define BITSTREAM_MAX_QUANT_COORD       8388608
#define BITSTREAM_MAX_POS_BITS          25u
#define BITSTREAM_MAX_UV_BITS           16u
#define BITSTREAM_MAX_COLOR_BITS        8u
#define BITSTREAM_MAX_INDEX_BITS        4096u
#define BITSTREAM_FIXED_HEADER_WORDS    10u
#define BITSTREAM_DEFAULT_AUX_BASE      0x0000FF00u
#define DECODE_FLAG_PATCH_CLUSTER       1u

struct BitstreamDecodeCmd
{
    uint4  dst;                 // x=clusterIndex, y=dstVertexOffset, z=dstTriangleOffset, w=srcWordOffset
    uint4  limits;              // x=srcWordLimit, y=dstVertexCapacity, z=dstTriangleCapacity, w=flags
    float4 canopyCenterDensity; // xyz=center, w=density (<=0 disables canopy encode)
    float4 canopyInverse;       // xyz=inverse, w=pad
};

StructuredBuffer<BitstreamDecodeCmd> DecodeCmds    : register(t0);
StructuredBuffer<uint>               BitstreamData : register(t1);
RWStructuredBuffer<SnanGpuVertex>    PoolVertices  : register(u0);
RWStructuredBuffer<uint>             PoolTriangles : register(u1);
RWStructuredBuffer<SnanGpuCluster>   ClustersRW    : register(u2);

groupshared uint gDecodeError;

SnanGpuVertex ZeroVertex()
{
    SnanGpuVertex v;
    v.pos = float3(0.0f, 0.0f, 0.0f);
    v.octNormal = 0u;
    v.octTangent = 0u;
    v.uvHalf = 0u;
    v.colorRgba8 = 0u;
    v.aux = 0u;
    return v;
}

int SignExtend8(uint byteVal)
{
    return (int(byteVal << 24u)) >> 24;
}

int SignExtend16(uint halfVal)
{
    return (int(halfVal << 16u)) >> 16;
}

uint NormPresetToBits(uint preset)
{
    if (preset == 1u) return 7u;
    if (preset == 2u) return 8u;
    if (preset == 3u) return 9u;
    if (preset == 4u) return 10u;
    if (preset == 5u) return 11u;
    if (preset == 6u) return 12u;
    if (preset == 7u) return 16u;
    return 0u;
}

uint TanPresetToBits(uint preset)
{
    if (preset == 1u) return 6u;
    if (preset == 2u) return 7u;
    if (preset == 3u) return 8u;
    if (preset == 4u) return 9u;
    if (preset == 5u) return 10u;
    if (preset == 6u) return 12u;
    if (preset == 7u) return 16u;
    return 0u;
}

uint OctMaxQForBits(uint bits)
{
    if (bits == 0u) return 0u;
    if (bits >= 16u) return 65534u;
    return (1u << bits) - 2u;
}

int UnquantizeSnorm16Axis(uint q, uint gridBits)
{
    if (gridBits >= 16u)
    {
        return int(q) - 32767;
    }
    const uint maxQ = OctMaxQForBits(gridBits);
    const uint scaled = (q * 65534u + (maxQ >> 1u)) / maxQ;
    return int(scaled) - 32767;
}

uint PackSnorm16Pair(int sx, int sy)
{
    return (uint(sx) & 0xFFFFu) | ((uint(sy) & 0xFFFFu) << 16u);
}

// Pure-integer IEEE-754 binary32 -> binary16 (round-to-nearest), bit-exact with Quantization.h::FloatToHalf.
uint FloatToHalfExact(float value)
{
    const uint bits = asuint(value);
    const uint sign = (bits >> 16u) & 0x8000u;
    const int exp = int((bits >> 23u) & 0xFFu) - 127 + 15;
    uint mant = bits & 0x007FFFFFu;

    if (exp <= 0)
    {
        if (exp < -10)
        {
            return sign;
        }
        mant |= 0x00800000u;
        const uint shift = uint(14 - exp);
        const uint roundBit = 1u << (shift - 1u);
        mant = (mant + roundBit) >> shift;
        return sign | mant;
    }
    if (exp >= 31)
    {
        if (exp == 128 + 15 && mant != 0u)
        {
            return sign | 0x7E00u;
        }
        return sign | 0x7C00u;
    }

    mant += 0x00001000u;
    if ((mant & 0x00800000u) != 0u)
    {
        mant = 0u;
        const int newExp = exp + 1;
        if (newExp >= 31)
        {
            return sign | 0x7C00u;
        }
        return sign | (uint(newExp) << 10u);
    }
    return sign | (uint(exp) << 10u) | (mant >> 13u);
}

// Bit-level IEEE-754 non-finite (NaN or Inf) test immune to refactoringAllowed folding.
bool IsNonFiniteFloat(float x)
{
    return (asuint(x) & 0x7F800000u) == 0x7F800000u;
}

uint ApplyCanopyExact(float3 pos, uint aux, float4 centerDensity, float4 invExtent)
{
    const float density = centerDensity.w;
    if (IsNonFiniteFloat(density) || !(density > 0.0f) ||
        IsNonFiniteFloat(pos.x) || IsNonFiniteFloat(pos.y) || IsNonFiniteFloat(pos.z) ||
        IsNonFiniteFloat(centerDensity.x) || IsNonFiniteFloat(centerDensity.y) || IsNonFiniteFloat(centerDensity.z) ||
        IsNonFiniteFloat(invExtent.x) || IsNonFiniteFloat(invExtent.y) || IsNonFiniteFloat(invExtent.z))
    {
        return aux & 0xFFFFu;
    }
    precise float qx = clamp((pos.x - centerDensity.x) * invExtent.x, -1.0f, 1.0f);
    precise float qy = clamp((pos.y - centerDensity.y) * invExtent.y, -1.0f, 1.0f);
    precise float qz = clamp((pos.z - centerDensity.z) * invExtent.z, -1.0f, 1.0f);
    precise float sx = qx * 0.5f + 0.5f;
    precise float sy = qy * 0.5f + 0.5f;
    precise float sz = qz * 0.5f + 0.5f;
    precise float fx = sx * 15.0f + 0.5f;
    precise float fy = sy * 15.0f + 0.5f;
    precise float fz = sz * 15.0f + 0.5f;
    precise float fd = clamp(density, 0.0f, 1.0f) * 15.0f + 0.5f;
    const uint ex = uint(fx) & 15u;
    const uint ey = uint(fy) & 15u;
    const uint ez = uint(fz) & 15u;
    const uint ed = uint(fd) & 15u;
    return (aux & 0xFFFFu) | ((ex | (ey << 4u) | (ez << 8u) | (ed << 12u)) << 16u);
}

// Branch-safe LSB-first bitstream reader (spec §2.3 ReadBitsSafe).
uint ReadBitsSafe(uint wordBase, uint totalBits, uint bitPos, uint count, inout bool ok)
{
    if (count == 0u)
    {
        return 0u;
    }
    if (count > 32u || bitPos > totalBits || count > totalBits - bitPos)
    {
        ok = false;
        return 0u;
    }
    const uint wIdx = bitPos >> 5u;
    const uint bOff = bitPos & 31u;
    uint val = BitstreamData[wordBase + wIdx] >> bOff;
    if (bOff != 0u && count > (32u - bOff))
    {
        val |= BitstreamData[wordBase + wIdx + 1u] << (32u - bOff);
    }
    const uint mask = (count == 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return val & mask;
}

uint ReadVertexRef(uint wordBase, uint idxEnd, uint vc, inout uint bp, inout uint hwm, inout bool ok)
{
    const uint isOld = ReadBitsSafe(wordBase, idxEnd, bp, 1u, ok);
    bp += 1u;
    if (!ok)
    {
        return 0u;
    }
    if (isOld == 0u)
    {
        if (hwm >= vc)
        {
            ok = false;
            return 0u;
        }
        const uint outIdx = hwm;
        hwm += 1u;
        return outIdx;
    }
    if (hwm == 0u)
    {
        ok = false;
        return 0u;
    }
    const uint refBits = (hwm <= 1u) ? 0u : (firstbithigh(hwm - 1u) + 1u);
    const uint idx = ReadBitsSafe(wordBase, idxEnd, bp, refBits, ok);
    bp += refBits;
    if (!ok || idx >= hwm)
    {
        ok = false;
        return 0u;
    }
    return idx;
}

[numthreads(64, 1, 1)]
void BitstreamDecodeCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint cmdCap = 0u, cmdStride = 0u;
    DecodeCmds.GetDimensions(cmdCap, cmdStride);
    const uint cmdIndex = LinearGroupIndex(gid);
    if (cmdIndex >= Param0 || cmdIndex >= cmdCap)
    {
        return;
    }

    if (gi == 0u)
    {
        gDecodeError = 0u;
    }

    uint bsWords = 0u, bsStride = 0u;
    BitstreamData.GetDimensions(bsWords, bsStride);
    uint pvCap = 0u, pvStride = 0u;
    PoolVertices.GetDimensions(pvCap, pvStride);
    uint ptCap = 0u, ptStride = 0u;
    PoolTriangles.GetDimensions(ptCap, ptStride);
    uint clusterCap = 0u, clusterStride = 0u;
    ClustersRW.GetDimensions(clusterCap, clusterStride);

    const BitstreamDecodeCmd cmd = DecodeCmds[cmdIndex];
    const uint clusterIndex = cmd.dst.x;
    const uint dstVOff = cmd.dst.y;
    const uint dstTOff = cmd.dst.z;
    const uint srcOff = cmd.dst.w;
    const uint srcLimit = min(cmd.limits.x, bsWords);
    const uint dstVCap = min(cmd.limits.y, pvCap);
    const uint dstTCap = min(cmd.limits.z, ptCap);
    const bool patchCluster = (cmd.limits.w & DECODE_FLAG_PATCH_CLUSTER) != 0u;
    const bool clusterInBounds = (!patchCluster || clusterIndex < clusterCap);

    bool headerOk = clusterInBounds && (srcOff <= srcLimit && BITSTREAM_FIXED_HEADER_WORDS <= (srcLimit - srcOff));
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u, w8 = 0u, w9 = 0u;
    if (headerOk)
    {
        w0 = BitstreamData[srcOff + 0u];
        w1 = BitstreamData[srcOff + 1u];
        w2 = BitstreamData[srcOff + 2u];
        w3 = BitstreamData[srcOff + 3u];
        w4 = BitstreamData[srcOff + 4u];
        w5 = BitstreamData[srcOff + 5u];
        w6 = BitstreamData[srcOff + 6u];
        w7 = BitstreamData[srcOff + 7u];
        w8 = BitstreamData[srcOff + 8u];
        w9 = BitstreamData[srcOff + 9u];
    }

    const uint vc = w0 & 0xFFu;
    const uint tc = (w0 >> 8u) & 0xFFu;
    const int posExp = SignExtend8((w0 >> 16u) & 0xFFu);
    const uint colorMode = (w0 >> 24u) & 3u;
    const uint auxMode = (w0 >> 26u) & 3u;
    const uint uvMode = (w0 >> 28u) & 1u;
    const bool hasAuxBaseWord = ((w0 >> 29u) & 1u) != 0u;

    uint rawExpectedVc = 0u;
    uint rawExpectedTc = 0u;
    uint expectedVc = 0u;
    uint expectedTc = 0u;
    if (patchCluster)
    {
        if (clusterInBounds)
        {
            const uint expectedCounts = ClustersRW[clusterIndex].packedCounts;
            rawExpectedVc = expectedCounts & 0xFFFFu;
            rawExpectedTc = expectedCounts >> 16u;
            // Clamp zeroing footprint to [0, 128] so corrupt packedCounts cannot wipe neighboring pool slots.
            expectedVc = min(rawExpectedVc, BITSTREAM_MAX_VERTICES);
            expectedTc = min(rawExpectedTc, BITSTREAM_MAX_TRIANGLES);
        }
    }
    else
    {
        if (headerOk && vc >= 1u && vc <= BITSTREAM_MAX_VERTICES && tc >= 1u && tc <= BITSTREAM_MAX_TRIANGLES)
        {
            expectedVc = vc;
            expectedTc = tc;
        }
        else
        {
            // Standalone callers must set dstVertexCapacity / dstTriangleCapacity to this slot's end.
            expectedVc = (dstVOff <= dstVCap) ? min(BITSTREAM_MAX_VERTICES, dstVCap - dstVOff) : 0u;
            expectedTc = (dstTOff <= dstTCap) ? min(BITSTREAM_MAX_TRIANGLES, dstTCap - dstTOff) : 0u;
        }
    }

    const bool dstFits =
        (dstVOff <= dstVCap && expectedVc <= (dstVCap - dstVOff)) &&
        (dstTOff <= dstTCap && expectedTc <= (dstTCap - dstTOff));

    const int3 posMinQ = int3(int(w1), int(w2), int(w3));
    const uint posBitsX = w4 & 31u;
    const uint posBitsY = (w4 >> 5u) & 31u;
    const uint posBitsZ = (w4 >> 10u) & 31u;
    const uint normPreset = (w4 >> 15u) & 7u;
    const uint tanPreset = (w4 >> 18u) & 7u;
    const uint normBitsX = (w4 >> 21u) & 31u;
    const uint normBitsY = (w4 >> 26u) & 31u;
    const uint normGridBits = NormPresetToBits(normPreset);
    const uint normMaxQ = OctMaxQForBits(normGridBits);
    const uint normMinX = w5 & 0xFFFFu;
    const uint normMinY = w5 >> 16u;

    const uint tanBitsX = w7 & 31u;
    const uint tanBitsY = (w7 >> 5u) & 31u;
    const uint tanGridBits = TanPresetToBits(tanPreset);
    const uint tanMaxQ = OctMaxQForBits(tanGridBits);
    const uint tanMinX = w6 & 0xFFFFu;
    const uint tanMinY = w6 >> 16u;

    const uint uvBitsU = (w7 >> 10u) & 31u;
    const uint uvBitsV = (w7 >> 15u) & 31u;
    const int uvExp = SignExtend8((w7 >> 20u) & 0xFFu);
    const int uvMinU = SignExtend16(w8 & 0xFFFFu);
    const int uvMinV = SignExtend16(w8 >> 16u);

    const uint indexBitCount = w9 & 0xFFFFu;
    const uint clusterWords = w9 >> 16u;

    if (headerOk)
    {
        if ((w0 >> 30u) != 0u || (w4 >> 31u) != 0u || (w7 >> 28u) != 0u) headerOk = false;
        if (vc == 0u || vc > BITSTREAM_MAX_VERTICES || tc == 0u || tc > BITSTREAM_MAX_TRIANGLES) headerOk = false;
        if (patchCluster && (vc != rawExpectedVc || tc != rawExpectedTc)) headerOk = false;
        if (!dstFits) headerOk = false;
        if (posExp < BITSTREAM_MIN_POS_EXP || posExp > BITSTREAM_MAX_POS_EXP) headerOk = false;
        if (colorMode > 2u) headerOk = false;
        if (hasAuxBaseWord && auxMode != 1u && auxMode != 2u) headerOk = false;
        if (posMinQ.x < -BITSTREAM_MAX_QUANT_COORD || posMinQ.x > BITSTREAM_MAX_QUANT_COORD ||
            posMinQ.y < -BITSTREAM_MAX_QUANT_COORD || posMinQ.y > BITSTREAM_MAX_QUANT_COORD ||
            posMinQ.z < -BITSTREAM_MAX_QUANT_COORD || posMinQ.z > BITSTREAM_MAX_QUANT_COORD) headerOk = false;
        if (posBitsX > BITSTREAM_MAX_POS_BITS || posBitsY > BITSTREAM_MAX_POS_BITS || posBitsZ > BITSTREAM_MAX_POS_BITS) headerOk = false;
        if (normBitsX > normGridBits || normBitsY > normGridBits) headerOk = false;
        if (normPreset != 0u && (normMinX > normMaxQ || normMinY > normMaxQ)) headerOk = false;
        if (tanBitsX > tanGridBits || tanBitsY > tanGridBits) headerOk = false;
        if (tanPreset != 0u && (tanMinX > tanMaxQ || tanMinY > tanMaxQ)) headerOk = false;
        if (uvMode == 1u)
        {
            if (uvBitsU != 0u || uvBitsV != 0u || uvExp != 0 || w8 != 0u) headerOk = false;
        }
        else
        {
            if (uvBitsU > BITSTREAM_MAX_UV_BITS || uvBitsV > BITSTREAM_MAX_UV_BITS) headerOk = false;
            if (uvExp < BITSTREAM_MIN_UV_EXP || uvExp > BITSTREAM_MAX_UV_EXP) headerOk = false;
        }
        if (indexBitCount > BITSTREAM_MAX_INDEX_BITS) headerOk = false;
    }

    const uint extWords = (colorMode == 1u ? 1u : (colorMode == 2u ? 2u : 0u)) + (hasAuxBaseWord ? 1u : 0u);
    const uint headerWords = BITSTREAM_FIXED_HEADER_WORDS + extWords;
    if (headerOk && headerWords > (srcLimit - srcOff))
    {
        headerOk = false;
    }

    uint colorConstOrMin = 0xFFFFFFFFu;
    uint colBitsR = 0u, colBitsG = 0u, colBitsB = 0u, colBitsA = 0u;
    uint auxBase = BITSTREAM_DEFAULT_AUX_BASE;
    if (headerOk)
    {
        uint cursor = srcOff + BITSTREAM_FIXED_HEADER_WORDS;
        if (colorMode == 1u)
        {
            colorConstOrMin = BitstreamData[cursor];
            cursor += 1u;
        }
        else if (colorMode == 2u)
        {
            colorConstOrMin = BitstreamData[cursor];
            const uint cBits = BitstreamData[cursor + 1u];
            cursor += 2u;
            colBitsR = cBits & 0xFu;
            colBitsG = (cBits >> 4u) & 0xFu;
            colBitsB = (cBits >> 8u) & 0xFu;
            colBitsA = (cBits >> 12u) & 0xFu;
            if ((cBits >> 16u) != 0u ||
                colBitsR > BITSTREAM_MAX_COLOR_BITS || colBitsG > BITSTREAM_MAX_COLOR_BITS ||
                colBitsB > BITSTREAM_MAX_COLOR_BITS || colBitsA > BITSTREAM_MAX_COLOR_BITS)
            {
                headerOk = false;
            }
        }
        if (hasAuxBaseWord)
        {
            auxBase = BitstreamData[cursor];
            if (auxMode == 1u && (auxBase & 1u) != 0u)
            {
                headerOk = false;
            }
        }
    }

    const uint uvStride = (uvMode == 1u) ? 32u : (uvBitsU + uvBitsV);
    const uint colStride = (colorMode == 2u) ? (colBitsR + colBitsG + colBitsB + colBitsA) : 0u;
    const uint auxStride = (auxMode == 1u) ? 1u : ((auxMode == 3u) ? 32u : 0u);
    const uint vertexStrideBits = posBitsX + posBitsY + posBitsZ + normBitsX + normBitsY +
                                  tanBitsX + tanBitsY + uvStride + colStride + auxStride;
    const uint totalBits = vc * vertexStrideBits + indexBitCount;
    const uint payloadWords = (totalBits + 31u) >> 5u;
    if (headerOk)
    {
        if (clusterWords != headerWords + payloadWords || clusterWords > (srcLimit - srcOff))
        {
            headerOk = false;
        }
        else
        {
            const uint tailBits = totalBits & 31u;
            if (tailBits != 0u)
            {
                const uint lastWord = BitstreamData[srcOff + clusterWords - 1u];
                if ((lastWord >> tailBits) != 0u)
                {
                    headerOk = false;
                }
            }
        }
    }

    // Barrier 1: gDecodeError initialized before parallel vertex decode.
    GroupMemoryBarrierWithGroupSync();

    const uint bitBaseWord = srcOff + headerWords;
    if (headerOk)
    {
        const float posScale = asfloat(uint(127 + posExp) << 23u);
        const float uvScale = (uvMode == 0u) ? asfloat(uint(127 + uvExp) << 23u) : 1.0f;

        [loop]
        for (uint v = gi; v < vc; v += 64u)
        {
            uint bp = v * vertexStrideBits;
            bool ok = true;

            const uint dqX = ReadBitsSafe(bitBaseWord, totalBits, bp, posBitsX, ok); bp += posBitsX;
            const uint dqY = ReadBitsSafe(bitBaseWord, totalBits, bp, posBitsY, ok); bp += posBitsY;
            const uint dqZ = ReadBitsSafe(bitBaseWord, totalBits, bp, posBitsZ, ok); bp += posBitsZ;
            const uint dqNx = ReadBitsSafe(bitBaseWord, totalBits, bp, normBitsX, ok); bp += normBitsX;
            const uint dqNy = ReadBitsSafe(bitBaseWord, totalBits, bp, normBitsY, ok); bp += normBitsY;
            const uint dqTx = ReadBitsSafe(bitBaseWord, totalBits, bp, tanBitsX, ok); bp += tanBitsX;
            const uint dqTy = ReadBitsSafe(bitBaseWord, totalBits, bp, tanBitsY, ok); bp += tanBitsY;

            uint uvHalf = 0u;
            uint dqU = 0u, dqV = 0u;
            if (uvMode == 1u)
            {
                uvHalf = ReadBitsSafe(bitBaseWord, totalBits, bp, 32u, ok); bp += 32u;
            }
            else
            {
                dqU = ReadBitsSafe(bitBaseWord, totalBits, bp, uvBitsU, ok); bp += uvBitsU;
                dqV = ReadBitsSafe(bitBaseWord, totalBits, bp, uvBitsV, ok); bp += uvBitsV;
            }

            uint dqR = 0u, dqG = 0u, dqB = 0u, dqA = 0u;
            if (colorMode == 2u)
            {
                dqR = ReadBitsSafe(bitBaseWord, totalBits, bp, colBitsR, ok); bp += colBitsR;
                dqG = ReadBitsSafe(bitBaseWord, totalBits, bp, colBitsG, ok); bp += colBitsG;
                dqB = ReadBitsSafe(bitBaseWord, totalBits, bp, colBitsB, ok); bp += colBitsB;
                dqA = ReadBitsSafe(bitBaseWord, totalBits, bp, colBitsA, ok); bp += colBitsA;
            }

            uint auxRaw = 0u;
            if (auxMode == 1u)
            {
                auxRaw = ReadBitsSafe(bitBaseWord, totalBits, bp, 1u, ok); bp += 1u;
            }
            else if (auxMode == 3u)
            {
                auxRaw = ReadBitsSafe(bitBaseWord, totalBits, bp, 32u, ok); bp += 32u;
            }

            // Overflow-safe check that posMinQ + dq stays in [-2^23, +2^23] (2^23 + 2^25 < 2^31).
            const int3 qPos = int3(asuint(posMinQ) + uint3(dqX, dqY, dqZ));
            if (dqX > uint(BITSTREAM_MAX_QUANT_COORD - posMinQ.x) ||
                dqY > uint(BITSTREAM_MAX_QUANT_COORD - posMinQ.y) ||
                dqZ > uint(BITSTREAM_MAX_QUANT_COORD - posMinQ.z))
            {
                ok = false;
            }

            uint octNormal = w5;
            if (normPreset != 0u)
            {
                const uint qnx = normMinX + dqNx;
                const uint qny = normMinY + dqNy;
                if (qnx > normMaxQ || qny > normMaxQ)
                {
                    ok = false;
                }
                else
                {
                    octNormal = PackSnorm16Pair(UnquantizeSnorm16Axis(qnx, normGridBits),
                                                UnquantizeSnorm16Axis(qny, normGridBits));
                }
            }

            uint octTangent = w6;
            if (tanPreset != 0u)
            {
                const uint qtx = tanMinX + dqTx;
                const uint qty = tanMinY + dqTy;
                if (qtx > tanMaxQ || qty > tanMaxQ)
                {
                    ok = false;
                }
                else
                {
                    octTangent = PackSnorm16Pair(UnquantizeSnorm16Axis(qtx, tanGridBits),
                                                 UnquantizeSnorm16Axis(qty, tanGridBits));
                }
            }

            if (uvMode == 0u)
            {
                const int qu = uvMinU + int(dqU);
                const int qv = uvMinV + int(dqV);
                if (qu < -65536 || qu > 65535 || qv < -65536 || qv > 65535)
                {
                    ok = false;
                }
                else
                {
                    const float uf = float(qu) * uvScale;
                    const float vf = float(qv) * uvScale;
                    uvHalf = FloatToHalfExact(uf) | (FloatToHalfExact(vf) << 16u);
                }
            }

            uint colorRgba8 = colorConstOrMin;
            if (colorMode == 2u)
            {
                const uint cr = (colorConstOrMin & 0xFFu) + dqR;
                const uint cg = ((colorConstOrMin >> 8u) & 0xFFu) + dqG;
                const uint cb = ((colorConstOrMin >> 16u) & 0xFFu) + dqB;
                const uint ca = ((colorConstOrMin >> 24u) & 0xFFu) + dqA;
                if (cr > 255u || cg > 255u || cb > 255u || ca > 255u)
                {
                    ok = false;
                }
                else
                {
                    colorRgba8 = cr | (cg << 8u) | (cb << 16u) | (ca << 24u);
                }
            }

            uint aux = BITSTREAM_DEFAULT_AUX_BASE;
            if (auxMode == 1u)
            {
                aux = auxBase | auxRaw;
            }
            else if (auxMode == 2u)
            {
                aux = auxBase;
            }
            else if (auxMode == 3u)
            {
                aux = auxRaw;
            }

            if (ok)
            {
                SnanGpuVertex o;
                o.pos = float3(qPos) * posScale;
                o.octNormal = octNormal;
                o.octTangent = octTangent;
                o.uvHalf = uvHalf;
                o.colorRgba8 = colorRgba8;
                o.aux = (cmd.canopyCenterDensity.w > 0.0f)
                    ? ApplyCanopyExact(o.pos, aux, cmd.canopyCenterDensity, cmd.canopyInverse) : aux;
                PoolVertices[dstVOff + v] = o;
            }
            else
            {
                InterlockedOr(gDecodeError, 1u);
                PoolVertices[dstVOff + v] = ZeroVertex();
            }
        }
    }
    else
    {
        const uint safeZeroV = (dstVOff <= dstVCap) ? min(expectedVc, dstVCap - dstVOff) : 0u;
        [loop]
        for (uint v = gi; v < safeZeroV; v += 64u)
        {
            PoolVertices[dstVOff + v] = ZeroVertex();
        }
    }

    // Barrier 2: all vertex threads finish before reading gDecodeError.
    GroupMemoryBarrierWithGroupSync();

    const bool anyError = (!headerOk || gDecodeError != 0u);
    if (anyError)
    {
        const uint safeZeroV = (dstVOff <= dstVCap) ? min(expectedVc, dstVCap - dstVOff) : 0u;
        const uint safeZeroT = (dstTOff <= dstTCap) ? min(expectedTc, dstTCap - dstTOff) : 0u;
        if (headerOk)
        {
            [loop]
            for (uint v = gi; v < safeZeroV; v += 64u)
            {
                PoolVertices[dstVOff + v] = ZeroVertex();
            }
        }
        [loop]
        for (uint t = gi; t < safeZeroT; t += 64u)
        {
            PoolTriangles[dstTOff + t] = 0u;
        }
    }
    else if (gi == 0u)
    {
        const uint idxStart = vc * vertexStrideBits;
        const uint idxEnd = idxStart + indexBitCount;
        uint bp = idxStart;
        uint hwm = 0u;
        uint prev0 = 0u, prev1 = 0u, prev2 = 0u;
        bool triOk = true;

        [loop]
        for (uint t = 0u; t < tc; ++t)
        {
            const uint op = ReadBitsSafe(bitBaseWord, idxEnd, bp, 2u, triOk);
            bp += 2u;
            uint i0 = 0u, i1 = 0u, i2 = 0u;
            if (op == 3u)
            {
                i0 = ReadVertexRef(bitBaseWord, idxEnd, vc, bp, hwm, triOk);
                i1 = ReadVertexRef(bitBaseWord, idxEnd, vc, bp, hwm, triOk);
                i2 = ReadVertexRef(bitBaseWord, idxEnd, vc, bp, hwm, triOk);
            }
            else
            {
                if (t == 0u)
                {
                    triOk = false;
                }
                else if (op == 0u)
                {
                    i0 = prev1; i1 = prev0;
                }
                else if (op == 1u)
                {
                    i0 = prev2; i1 = prev1;
                }
                else
                {
                    i0 = prev0; i1 = prev2;
                }
                i2 = ReadVertexRef(bitBaseWord, idxEnd, vc, bp, hwm, triOk);
            }

            if (!triOk || i0 >= vc || i1 >= vc || i2 >= vc)
            {
                triOk = false;
                break;
            }
            prev0 = i0;
            prev1 = i1;
            prev2 = i2;
            PoolTriangles[dstTOff + t] = i0 | (i1 << 8u) | (i2 << 16u);
        }

        if (!triOk || bp != idxEnd)
        {
            // Fail closed: zero ALL tc triangle slots so no partial/stale triangles survive.
            [loop]
            for (uint t = 0u; t < tc; ++t)
            {
                PoolTriangles[dstTOff + t] = 0u;
            }
        }
    }

    // Patch cluster offsets whenever patching is requested, clusterIndex is valid, and destination fits in pool capacity.
    if (gi == 0u && patchCluster && clusterInBounds && dstFits)
    {
        ClustersRW[clusterIndex].vertexOffset = dstVOff;
        ClustersRW[clusterIndex].triangleOffset = dstTOff;
    }
}
