#include "core/ClusterBitstreamCodec.h"
#include "core/Quantization.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace snan
{
namespace
{
    void SetError(std::string* outError, const std::string& msg)
    {
        if (outError) {
            *outError = msg;
        }
    }

    constexpr std::uint32_t BitsNeeded(std::uint32_t maxDelta) noexcept
    {
        return maxDelta == 0u ? 0u : static_cast<std::uint32_t>(std::bit_width(maxDelta));
    }

    constexpr std::uint32_t NormPresetToBits(std::uint32_t preset) noexcept
    {
        constexpr std::array<std::uint32_t, 8> kTable{{ 0u, 7u, 8u, 9u, 10u, 11u, 12u, 16u }};
        return preset < kTable.size() ? kTable[preset] : 0u;
    }

    constexpr std::uint32_t TanPresetToBits(std::uint32_t preset) noexcept
    {
        constexpr std::array<std::uint32_t, 8> kTable{{ 0u, 6u, 7u, 8u, 9u, 10u, 12u, 16u }};
        return preset < kTable.size() ? kTable[preset] : 0u;
    }

    constexpr std::uint32_t OctMaxQForBits(std::uint32_t bits) noexcept
    {
        if (bits == 0u) return 0u;
        if (bits >= 16u) return 65534u;
        return (1u << bits) - 2u;
    }

    inline std::uint32_t QuantizeSnorm16Axis(std::int16_t rawS16, std::uint32_t gridBits) noexcept
    {
        const std::int32_t clamped = std::clamp<std::int32_t>(rawS16, -32767, 32767);
        const std::uint32_t u = static_cast<std::uint32_t>(clamped + 32767);
        if (gridBits >= 16u) {
            return u;
        }
        const std::uint32_t maxQ = OctMaxQForBits(gridBits);
        return (u * maxQ + 32767u) / 65534u;
    }

    inline std::int16_t UnquantizeSnorm16Axis(std::uint32_t q, std::uint32_t gridBits) noexcept
    {
        if (gridBits >= 16u) {
            return static_cast<std::int16_t>(static_cast<std::int32_t>(q) - 32767);
        }
        const std::uint32_t maxQ = OctMaxQForBits(gridBits);
        const std::uint32_t scaled = (q * 65534u + (maxQ >> 1u)) / maxQ;
        return static_cast<std::int16_t>(static_cast<std::int32_t>(scaled) - 32767);
    }

    inline std::uint32_t PackSnorm16Pair(std::int16_t x, std::int16_t y) noexcept
    {
        return static_cast<std::uint32_t>(static_cast<std::uint16_t>(x)) |
               (static_cast<std::uint32_t>(static_cast<std::uint16_t>(y)) << 16u);
    }

    inline std::uint32_t ApplyCanopyExact(const float pos[3], std::uint32_t aux, const BitstreamCanopyParams& canopy) noexcept
    {
        const float density = canopy.density;
        if (!(density > 0.0f) || !std::isfinite(density) ||
            !std::isfinite(pos[0]) || !std::isfinite(pos[1]) || !std::isfinite(pos[2]) ||
            !std::isfinite(canopy.center[0]) || !std::isfinite(canopy.center[1]) || !std::isfinite(canopy.center[2]) ||
            !std::isfinite(canopy.inverse[0]) || !std::isfinite(canopy.inverse[1]) || !std::isfinite(canopy.inverse[2])) {
            return aux & 0xFFFFu;
        }
        const auto coord = [&](float val, int axis) noexcept -> std::uint32_t {
            const float q = std::clamp((val - canopy.center[axis]) * canopy.inverse[axis], -1.0f, 1.0f);
            const float s = q * 0.5f + 0.5f;
            const float f = s * 15.0f + 0.5f;
            return static_cast<std::uint32_t>(f) & 15u;
        };
        const std::uint32_t ex = coord(pos[0], 0);
        const std::uint32_t ey = coord(pos[1], 1);
        const std::uint32_t ez = coord(pos[2], 2);
        const float fd = std::clamp(density, 0.0f, 1.0f) * 15.0f + 0.5f;
        const std::uint32_t ed = static_cast<std::uint32_t>(fd) & 15u;
        return (aux & 0xFFFFu) | ((ex | (ey << 4u) | (ez << 8u) | (ed << 12u)) << 16u);
    }

    class BitWriter
    {
    public:
        void WriteBits(std::uint32_t value, std::uint32_t count)
        {
            if (count == 0u) return;
            const std::uint32_t mask = (count == 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);
            value &= mask;
            const std::size_t wIdx = m_bitCount >> 5u;
            const std::uint32_t bOff = static_cast<std::uint32_t>(m_bitCount & 31u);
            if (wIdx >= m_words.size()) {
                m_words.resize(wIdx + 1u, 0u);
            }
            m_words[wIdx] |= (value << bOff);
            if (bOff != 0u && count > (32u - bOff)) {
                if (wIdx + 1u >= m_words.size()) {
                    m_words.resize(wIdx + 2u, 0u);
                }
                m_words[wIdx + 1u] |= (value >> (32u - bOff));
            }
            m_bitCount += count;
        }

        [[nodiscard]] std::uint32_t BitCount() const noexcept { return static_cast<std::uint32_t>(m_bitCount); }
        [[nodiscard]] const std::vector<std::uint32_t>& Words() const noexcept { return m_words; }

    private:
        std::vector<std::uint32_t> m_words;
        std::size_t m_bitCount = 0u;
    };

    // Mirrors ReadBitsSafe in NaniteBitstreamDecodeCS.hlsl identically.
    inline std::uint32_t ReadBitsSafe(std::span<const std::uint32_t> buf, std::uint32_t wordBase,
                                      std::uint32_t totalBits, std::uint32_t bitPos,
                                      std::uint32_t count, bool& ok) noexcept
    {
        if (count == 0u) {
            return 0u;
        }
        if (count > 32u || bitPos > totalBits || count > totalBits - bitPos) {
            ok = false;
            return 0u;
        }
        const std::uint32_t wIdx = bitPos >> 5u;
        const std::uint32_t bOff = bitPos & 31u;
        if (wordBase > buf.size() || wIdx >= buf.size() - wordBase) {
            ok = false;
            return 0u;
        }
        std::uint32_t val = buf[wordBase + wIdx] >> bOff;
        if (bOff != 0u && count > (32u - bOff)) {
            if (wIdx + 1u >= buf.size() - wordBase) {
                ok = false;
                return 0u;
            }
            val |= buf[wordBase + wIdx + 1u] << (32u - bOff);
        }
        const std::uint32_t mask = (count == 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);
        return val & mask;
    }

    struct ParsedClusterHeader
    {
        std::uint32_t vc = 0u;
        std::uint32_t tc = 0u;
        std::int32_t posExp = 0;
        std::uint32_t colorMode = 0u;
        std::uint32_t auxMode = 0u;
        std::uint32_t uvMode = 0u;
        bool hasAuxBaseWord = false;

        std::int32_t posMinQ[3] = { 0, 0, 0 };
        std::uint32_t posBits[3] = { 0u, 0u, 0u };

        std::uint32_t normPreset = 0u;
        std::uint32_t normGridBits = 0u;
        std::uint32_t normMaxQ = 0u;
        std::uint32_t normBitsX = 0u;
        std::uint32_t normBitsY = 0u;
        std::uint32_t normMinRaw = 0u;
        std::uint32_t normMinX = 0u;
        std::uint32_t normMinY = 0u;

        std::uint32_t tanPreset = 0u;
        std::uint32_t tanGridBits = 0u;
        std::uint32_t tanMaxQ = 0u;
        std::uint32_t tanBitsX = 0u;
        std::uint32_t tanBitsY = 0u;
        std::uint32_t tanMinRaw = 0u;
        std::uint32_t tanMinX = 0u;
        std::uint32_t tanMinY = 0u;

        std::uint32_t uvBitsU = 0u;
        std::uint32_t uvBitsV = 0u;
        std::int32_t uvExp = 0;
        std::int32_t uvMinU = 0;
        std::int32_t uvMinV = 0;

        std::uint32_t colorConstOrMin = 0xFFFFFFFFu;
        std::uint32_t colorBits[4] = { 0u, 0u, 0u, 0u };
        std::uint32_t auxBase = kBitstreamDefaultAuxBase;

        std::uint32_t indexBitCount = 0u;
        std::uint32_t clusterWords = 0u;
        std::uint32_t headerWords = 0u;
        std::uint32_t vertexStrideBits = 0u;
        std::uint32_t totalBits = 0u;
    };

    bool ParseClusterHeader(std::span<const std::uint32_t> words, ParsedClusterHeader& h, std::string* outError)
    {
        if (words.size() < kBitstreamFixedClusterHeaderWords) {
            SetError(outError, "Truncated cluster bitstream header.");
            return false;
        }
        const std::uint32_t w0 = words[0];
        const std::uint32_t w1 = words[1];
        const std::uint32_t w2 = words[2];
        const std::uint32_t w3 = words[3];
        const std::uint32_t w4 = words[4];
        const std::uint32_t w5 = words[5];
        const std::uint32_t w6 = words[6];
        const std::uint32_t w7 = words[7];
        const std::uint32_t w8 = words[8];
        const std::uint32_t w9 = words[9];

        if ((w0 >> 30u) != 0u || (w4 >> 31u) != 0u || (w7 >> 28u) != 0u) {
            SetError(outError, "Non-zero reserved bits in cluster bitstream header.");
            return false;
        }

        h.vc = w0 & 0xFFu;
        h.tc = (w0 >> 8u) & 0xFFu;
        h.posExp = static_cast<std::int8_t>((w0 >> 16u) & 0xFFu);
        h.colorMode = (w0 >> 24u) & 3u;
        h.auxMode = (w0 >> 26u) & 3u;
        h.uvMode = (w0 >> 28u) & 1u;
        h.hasAuxBaseWord = ((w0 >> 29u) & 1u) != 0u;

        if (h.vc == 0u || h.vc > kBitstreamMaxVertices || h.tc == 0u || h.tc > kBitstreamMaxTriangles) {
            SetError(outError, "Cluster vertex/triangle count out of [1, 128].");
            return false;
        }
        if (h.posExp < kBitstreamMinPosExp || h.posExp > kBitstreamMaxPosExp) {
            SetError(outError, "Cluster position exponent out of [-24, +24].");
            return false;
        }
        if (h.colorMode > 2u) {
            SetError(outError, "Invalid cluster colorMode.");
            return false;
        }
        if (h.hasAuxBaseWord && h.auxMode != 1u && h.auxMode != 2u) {
            SetError(outError, "hasAuxBaseWord is only valid for auxMode 1 or 2.");
            return false;
        }

        h.posMinQ[0] = static_cast<std::int32_t>(w1);
        h.posMinQ[1] = static_cast<std::int32_t>(w2);
        h.posMinQ[2] = static_cast<std::int32_t>(w3);
        for (int k = 0; k < 3; ++k) {
            if (h.posMinQ[k] < -kBitstreamMaxQuantCoord || h.posMinQ[k] > kBitstreamMaxQuantCoord) {
                SetError(outError, "Cluster posMinQ exceeds [-2^23, +2^23].");
                return false;
            }
        }

        h.posBits[0] = w4 & 31u;
        h.posBits[1] = (w4 >> 5u) & 31u;
        h.posBits[2] = (w4 >> 10u) & 31u;
        if (h.posBits[0] > kBitstreamMaxPosBits || h.posBits[1] > kBitstreamMaxPosBits || h.posBits[2] > kBitstreamMaxPosBits) {
            SetError(outError, "Cluster posBits exceeds 25.");
            return false;
        }

        h.normPreset = (w4 >> 15u) & 7u;
        h.tanPreset = (w4 >> 18u) & 7u;
        h.normBitsX = (w4 >> 21u) & 31u;
        h.normBitsY = (w4 >> 26u) & 31u;
        h.normGridBits = NormPresetToBits(h.normPreset);
        h.normMaxQ = OctMaxQForBits(h.normGridBits);
        if (h.normBitsX > h.normGridBits || h.normBitsY > h.normGridBits) {
            SetError(outError, "Cluster normBits exceeds normal preset grid width.");
            return false;
        }
        h.normMinRaw = w5;
        h.normMinX = w5 & 0xFFFFu;
        h.normMinY = w5 >> 16u;
        if (h.normPreset != 0u && (h.normMinX > h.normMaxQ || h.normMinY > h.normMaxQ)) {
            SetError(outError, "Cluster normMinQ exceeds octahedral maxQ.");
            return false;
        }

        h.tanBitsX = w7 & 31u;
        h.tanBitsY = (w7 >> 5u) & 31u;
        h.tanGridBits = TanPresetToBits(h.tanPreset);
        h.tanMaxQ = OctMaxQForBits(h.tanGridBits);
        if (h.tanBitsX > h.tanGridBits || h.tanBitsY > h.tanGridBits) {
            SetError(outError, "Cluster tanBits exceeds tangent preset grid width.");
            return false;
        }
        h.tanMinRaw = w6;
        h.tanMinX = w6 & 0xFFFFu;
        h.tanMinY = w6 >> 16u;
        if (h.tanPreset != 0u && (h.tanMinX > h.tanMaxQ || h.tanMinY > h.tanMaxQ)) {
            SetError(outError, "Cluster tanMinQ exceeds octahedral maxQ.");
            return false;
        }

        h.uvBitsU = (w7 >> 10u) & 31u;
        h.uvBitsV = (w7 >> 15u) & 31u;
        h.uvExp = static_cast<std::int8_t>((w7 >> 20u) & 0xFFu);
        if (h.uvMode == 1u) {
            if (h.uvBitsU != 0u || h.uvBitsV != 0u || h.uvExp != 0 || w8 != 0u) {
                SetError(outError, "Non-zero UV grid metadata when uvMode == 1.");
                return false;
            }
        } else {
            if (h.uvBitsU > kBitstreamMaxUvBits || h.uvBitsV > kBitstreamMaxUvBits) {
                SetError(outError, "Cluster uvBits exceeds 16.");
                return false;
            }
            if (h.uvExp < kBitstreamMinUvExp || h.uvExp > kBitstreamMaxUvExp) {
                SetError(outError, "Cluster uvExp out of [-16, +12].");
                return false;
            }
            h.uvMinU = static_cast<std::int16_t>(w8 & 0xFFFFu);
            h.uvMinV = static_cast<std::int16_t>(w8 >> 16u);
        }

        h.indexBitCount = w9 & 0xFFFFu;
        h.clusterWords = w9 >> 16u;
        if (h.indexBitCount > kBitstreamMaxIndexBits) {
            SetError(outError, "Cluster indexBitCount exceeds 4096.");
            return false;
        }

        std::uint32_t cursor = kBitstreamFixedClusterHeaderWords;
        const std::uint32_t extWords =
            (h.colorMode == 1u ? 1u : (h.colorMode == 2u ? 2u : 0u)) +
            (h.hasAuxBaseWord ? 1u : 0u);
        if (words.size() < static_cast<std::size_t>(cursor) + extWords) {
            SetError(outError, "Truncated cluster extension header words.");
            return false;
        }

        h.colorConstOrMin = 0xFFFFFFFFu;
        h.colorBits[0] = h.colorBits[1] = h.colorBits[2] = h.colorBits[3] = 0u;
        if (h.colorMode == 1u) {
            h.colorConstOrMin = words[cursor++];
        } else if (h.colorMode == 2u) {
            h.colorConstOrMin = words[cursor++];
            const std::uint32_t cBits = words[cursor++];
            if ((cBits >> 16u) != 0u) {
                SetError(outError, "Non-zero reserved bits in colorBitsPacked.");
                return false;
            }
            for (int c = 0; c < 4; ++c) {
                h.colorBits[c] = (cBits >> (c * 4)) & 0xFu;
                if (h.colorBits[c] > kBitstreamMaxColorBits) {
                    SetError(outError, "Cluster color channel bit width exceeds 8.");
                    return false;
                }
            }
        }

        h.auxBase = kBitstreamDefaultAuxBase;
        if (h.hasAuxBaseWord) {
            h.auxBase = words[cursor++];
            if (h.auxMode == 1u && (h.auxBase & 1u) != 0u) {
                SetError(outError, "Cluster auxBase has bit 0 set when auxMode == 1.");
                return false;
            }
        }

        h.headerWords = cursor;
        const std::uint32_t uvStride = h.uvMode == 1u ? 32u : (h.uvBitsU + h.uvBitsV);
        const std::uint32_t colStride = h.colorMode == 2u
            ? (h.colorBits[0] + h.colorBits[1] + h.colorBits[2] + h.colorBits[3]) : 0u;
        const std::uint32_t auxStride = h.auxMode == 1u ? 1u : (h.auxMode == 3u ? 32u : 0u);
        h.vertexStrideBits = h.posBits[0] + h.posBits[1] + h.posBits[2] +
                             h.normBitsX + h.normBitsY + h.tanBitsX + h.tanBitsY +
                             uvStride + colStride + auxStride;
        h.totalBits = h.vc * h.vertexStrideBits + h.indexBitCount;
        const std::uint32_t payloadWords = (h.totalBits + 31u) >> 5u;
        if (h.clusterWords != h.headerWords + payloadWords) {
            SetError(outError, "Cluster word count does not match exact header + payload word count.");
            return false;
        }
        if (words.size() < h.clusterWords) {
            SetError(outError, "Cluster bitstream buffer shorter than declared clusterWords.");
            return false;
        }
        // Zero trailing pad bits in the final payload word.
        const std::uint32_t tailBits = h.totalBits & 31u;
        if (tailBits != 0u) {
            const std::uint32_t lastWord = words[h.clusterWords - 1u];
            if ((lastWord >> tailBits) != 0u) {
                SetError(outError, "Non-zero trailing padding bits in cluster bitstream.");
                return false;
            }
        }
        return true;
    }

    bool DecodeClusterInternal(std::span<const std::uint32_t> words, const ParsedClusterHeader& h,
                               std::vector<SnanGpuVertex>* outVertices,
                               std::vector<std::uint32_t>* outTriangles,
                               const BitstreamCanopyParams* canopy,
                               std::string* outError)
    {
        if (outVertices) {
            outVertices->assign(h.vc, SnanGpuVertex{});
        }
        if (outTriangles) {
            outTriangles->assign(h.tc, 0u);
        }

        const float posScale = BitstreamPowerOfTwoFloat(h.posExp);
        const float uvScale = h.uvMode == 0u ? BitstreamPowerOfTwoFloat(h.uvExp) : 1.0f;
        const std::uint32_t bitBaseWord = h.headerWords;

        for (std::uint32_t v = 0u; v < h.vc; ++v) {
            std::uint32_t bp = v * h.vertexStrideBits;
            bool ok = true;
            auto read = [&](std::uint32_t n) noexcept -> std::uint32_t {
                const std::uint32_t r = ReadBitsSafe(words, bitBaseWord, h.totalBits, bp, n, ok);
                bp += n;
                return r;
            };

            const std::uint32_t dqX = read(h.posBits[0]);
            const std::uint32_t dqY = read(h.posBits[1]);
            const std::uint32_t dqZ = read(h.posBits[2]);
            const std::uint32_t dqNx = read(h.normBitsX);
            const std::uint32_t dqNy = read(h.normBitsY);
            const std::uint32_t dqTx = read(h.tanBitsX);
            const std::uint32_t dqTy = read(h.tanBitsY);
            std::uint32_t uvHalf = 0u;
            std::uint32_t dqU = 0u, dqV = 0u;
            if (h.uvMode == 1u) {
                uvHalf = read(32u);
            } else {
                dqU = read(h.uvBitsU);
                dqV = read(h.uvBitsV);
            }
            std::uint32_t dqC[4] = { 0u, 0u, 0u, 0u };
            if (h.colorMode == 2u) {
                for (int c = 0; c < 4; ++c) dqC[c] = read(h.colorBits[c]);
            }
            std::uint32_t auxRaw = 0u;
            if (h.auxMode == 1u) auxRaw = read(1u);
            else if (h.auxMode == 3u) auxRaw = read(32u);

            if (!ok) {
                SetError(outError, "Bitstream read out of bounds during vertex decode.");
                return false;
            }

            // Validate quantized integer ranges (exact int32 -> float32, no overflow).
            const std::int64_t qx64 = static_cast<std::int64_t>(h.posMinQ[0]) + static_cast<std::int64_t>(dqX);
            const std::int64_t qy64 = static_cast<std::int64_t>(h.posMinQ[1]) + static_cast<std::int64_t>(dqY);
            const std::int64_t qz64 = static_cast<std::int64_t>(h.posMinQ[2]) + static_cast<std::int64_t>(dqZ);
            if (qx64 < -kBitstreamMaxQuantCoord || qx64 > kBitstreamMaxQuantCoord ||
                qy64 < -kBitstreamMaxQuantCoord || qy64 > kBitstreamMaxQuantCoord ||
                qz64 < -kBitstreamMaxQuantCoord || qz64 > kBitstreamMaxQuantCoord) {
                SetError(outError, "Decoded quantized position exceeds [-2^23, +2^23].");
                return false;
            }

            std::uint32_t octNormal = h.normMinRaw;
            if (h.normPreset != 0u) {
                const std::uint32_t qnx = h.normMinX + dqNx;
                const std::uint32_t qny = h.normMinY + dqNy;
                if (qnx > h.normMaxQ || qny > h.normMaxQ) {
                    SetError(outError, "Decoded octahedral normal exceeds maxQ.");
                    return false;
                }
                octNormal = PackSnorm16Pair(UnquantizeSnorm16Axis(qnx, h.normGridBits),
                                            UnquantizeSnorm16Axis(qny, h.normGridBits));
            }

            std::uint32_t octTangent = h.tanMinRaw;
            if (h.tanPreset != 0u) {
                const std::uint32_t qtx = h.tanMinX + dqTx;
                const std::uint32_t qty = h.tanMinY + dqTy;
                if (qtx > h.tanMaxQ || qty > h.tanMaxQ) {
                    SetError(outError, "Decoded octahedral tangent exceeds maxQ.");
                    return false;
                }
                octTangent = PackSnorm16Pair(UnquantizeSnorm16Axis(qtx, h.tanGridBits),
                                             UnquantizeSnorm16Axis(qty, h.tanGridBits));
            }

            if (h.uvMode == 0u) {
                const std::int32_t qu = h.uvMinU + static_cast<std::int32_t>(dqU);
                const std::int32_t qv = h.uvMinV + static_cast<std::int32_t>(dqV);
                if (qu < -65536 || qu > 65535 || qv < -65536 || qv > 65535) {
                    SetError(outError, "Decoded UV integer coordinate exceeds [-65536, +65535].");
                    return false;
                }
                const float uf = static_cast<float>(qu) * uvScale;
                const float vf = static_cast<float>(qv) * uvScale;
                uvHalf = PackHalf2(uf, vf);
            }

            std::uint32_t colorRgba8 = h.colorConstOrMin;
            if (h.colorMode == 2u) {
                std::uint32_t packed = 0u;
                for (int c = 0; c < 4; ++c) {
                    const std::uint32_t ch = ((h.colorConstOrMin >> (c * 8)) & 0xFFu) + dqC[c];
                    if (ch > 255u) {
                        SetError(outError, "Decoded vertex color channel exceeds 255.");
                        return false;
                    }
                    packed |= (ch << (c * 8));
                }
                colorRgba8 = packed;
            }

            std::uint32_t aux = kBitstreamDefaultAuxBase;
            if (h.auxMode == 1u) {
                aux = h.auxBase | auxRaw;
            } else if (h.auxMode == 2u) {
                aux = h.auxBase;
            } else if (h.auxMode == 3u) {
                aux = auxRaw;
            }

            SnanGpuVertex dst{};
            dst.pos[0] = static_cast<float>(static_cast<std::int32_t>(qx64)) * posScale;
            dst.pos[1] = static_cast<float>(static_cast<std::int32_t>(qy64)) * posScale;
            dst.pos[2] = static_cast<float>(static_cast<std::int32_t>(qz64)) * posScale;
            dst.octNormal = octNormal;
            dst.octTangent = octTangent;
            dst.uvHalf = uvHalf;
            dst.colorRgba8 = colorRgba8;
            dst.aux = (canopy && canopy->density > 0.0f) ? ApplyCanopyExact(dst.pos, aux, *canopy) : aux;
            if (outVertices) {
                (*outVertices)[v] = dst;
            }
        }

        // Triangle index bitstream decode (greedy strip + dynamic HWM).
        const std::uint32_t idxStart = h.vc * h.vertexStrideBits;
        const std::uint32_t idxEnd = idxStart + h.indexBitCount;
        std::uint32_t bp = idxStart;
        std::uint32_t hwm = 0u;
        std::uint32_t prev0 = 0u, prev1 = 0u, prev2 = 0u;
        bool ok = true;

        auto readIdxBits = [&](std::uint32_t n) noexcept -> std::uint32_t {
            const std::uint32_t r = ReadBitsSafe(words, bitBaseWord, idxEnd, bp, n, ok);
            bp += n;
            return r;
        };

        auto readVertexRef = [&]() noexcept -> std::uint32_t {
            const std::uint32_t isOld = readIdxBits(1u);
            if (!ok) return 0u;
            if (isOld == 0u) {
                if (hwm >= h.vc) {
                    ok = false;
                    return 0u;
                }
                return hwm++;
            }
            if (hwm == 0u) {
                ok = false;
                return 0u;
            }
            const std::uint32_t refBits = (hwm <= 1u) ? 0u : static_cast<std::uint32_t>(std::bit_width(hwm - 1u));
            const std::uint32_t idx = readIdxBits(refBits);
            if (!ok || idx >= hwm) {
                ok = false;
                return 0u;
            }
            return idx;
        };

        for (std::uint32_t t = 0u; t < h.tc; ++t) {
            const std::uint32_t op = readIdxBits(2u);
            if (!ok) {
                SetError(outError, "Truncated triangle index bitstream.");
                return false;
            }
            std::uint32_t i0 = 0u, i1 = 0u, i2 = 0u;
            if (op == 3u) {
                i0 = readVertexRef();
                i1 = readVertexRef();
                i2 = readVertexRef();
            } else {
                if (t == 0u) {
                    SetError(outError, "First triangle in index bitstream must use restart op (3).");
                    return false;
                }
                if (op == 0u) { i0 = prev1; i1 = prev0; }
                else if (op == 1u) { i0 = prev2; i1 = prev1; }
                else { i0 = prev0; i1 = prev2; }
                i2 = readVertexRef();
            }
            if (!ok || i0 >= h.vc || i1 >= h.vc || i2 >= h.vc) {
                SetError(outError, "Invalid vertex reference in triangle index bitstream.");
                return false;
            }
            prev0 = i0;
            prev1 = i1;
            prev2 = i2;
            if (outTriangles) {
                (*outTriangles)[t] = i0 | (i1 << 8u) | (i2 << 16u);
            }
        }

        if (bp != idxEnd) {
            SetError(outError, "Triangle index bitstream did not consume exact indexBitCount bits.");
            return false;
        }
        return true;
    }

    inline std::uint64_t UndirectedEdgeKey(std::uint32_t a, std::uint32_t b) noexcept
    {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32u) | static_cast<std::uint64_t>(b);
    }
} // namespace

    float BitstreamPowerOfTwoFloat(std::int32_t exp) noexcept
    {
        const std::int32_t clamped = std::clamp<std::int32_t>(exp, -126, 127);
        const std::uint32_t bits = static_cast<std::uint32_t>(127 + clamped) << 23u;
        return std::bit_cast<float>(bits);
    }

    bool ComputeAssetPositionExponent(const SnanAsset& asset, std::int8_t& outPosExp, std::string* outError)
    {
        outPosExp = 0;
        double maxAbs = 1.0;
        double lo[3] = { std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity() };
        double hi[3] = { -std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity() };
        bool haveBounds = false;

        auto includePoint = [&](const float p[3]) -> bool {
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(p[k])) return false;
                const double v = static_cast<double>(p[k]);
                maxAbs = std::max(maxAbs, std::abs(v));
                lo[k] = std::min(lo[k], v);
                hi[k] = std::max(hi[k], v);
            }
            haveBounds = true;
            return true;
        };

        if (!asset.vertices.empty()) {
            for (const auto& v : asset.vertices) {
                if (!includePoint(v.pos)) {
                    SetError(outError, "Non-finite vertex position in asset.");
                    return false;
                }
            }
        }
        for (const auto& c : asset.clusters) {
            if (!includePoint(c.aabbMin) || !includePoint(c.aabbMax)) {
                SetError(outError, "Non-finite cluster AABB in asset.");
                return false;
            }
        }
        if (!haveBounds) {
            if (!includePoint(asset.aabbMin) || !includePoint(asset.aabbMax)) {
                SetError(outError, "Non-finite asset AABB.");
                return false;
            }
        }

        double maxExt = 1.0;
        for (int k = 0; k < 3; ++k) {
            if (hi[k] > lo[k]) {
                maxExt = std::max(maxExt, hi[k] - lo[k]);
            }
        }

        double minParentErr = std::numeric_limits<double>::infinity();
        for (const auto& c : asset.clusters) {
            if (c.parentGroup < asset.groups.size()) {
                const double pe = static_cast<double>(asset.groups[c.parentGroup].error);
                if (std::isfinite(pe) && pe > 0.0 && pe < 1e15) {
                    minParentErr = std::min(minParentErr, pe);
                }
            }
        }

        double targetStep = maxExt / 4096.0;
        if (std::isfinite(minParentErr)) {
            targetStep = std::min(targetStep, 0.5 * minParentErr);
        }
        const double minSafeStep = maxAbs / static_cast<double>(1 << 22);
        targetStep = std::max(targetStep, minSafeStep);
        if (!(targetStep > 0.0) || !std::isfinite(targetStep)) {
            SetError(outError, "Invalid position quantization target step.");
            return false;
        }

        constexpr double kMaxQuantDouble = static_cast<double>(kBitstreamMaxQuantCoord);
        int exp = std::clamp(std::ilogb(targetStep), static_cast<int>(kBitstreamMinPosExp), static_cast<int>(kBitstreamMaxPosExp));
        // Guarantee |q| <= 2^23 without ever risking llround(double) overflow for huge coordinates.
        while (exp < static_cast<int>(kBitstreamMaxPosExp) &&
               maxAbs * std::ldexp(1.0, -exp) > kMaxQuantDouble) {
            ++exp;
        }
        if (maxAbs * std::ldexp(1.0, -exp) > kMaxQuantDouble) {
            SetError(outError, "Asset coordinate magnitude exceeds SNBC v1 position grid range.");
            return false;
        }

        outPosExp = static_cast<std::int8_t>(exp);
        return true;
    }

    bool SnapVerticesToPositionGrid(std::span<SnanGpuVertex> vertices, std::int8_t posExp, std::string* outError)
    {
        if (posExp < kBitstreamMinPosExp || posExp > kBitstreamMaxPosExp) {
            SetError(outError, "posExp out of [-24, +24].");
            return false;
        }
        constexpr double kMaxQuantDouble = static_cast<double>(kBitstreamMaxQuantCoord);
        const float invScale = BitstreamPowerOfTwoFloat(-static_cast<std::int32_t>(posExp));
        const float scale = BitstreamPowerOfTwoFloat(static_cast<std::int32_t>(posExp));
        for (const auto& v : vertices) {
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(v.pos[k])) {
                    SetError(outError, "Non-finite vertex position cannot be snapped.");
                    return false;
                }
                const double scaled = static_cast<double>(v.pos[k]) * static_cast<double>(invScale);
                if (std::abs(scaled) > kMaxQuantDouble) {
                    SetError(outError, "Snapped vertex position exceeds [-2^23, +2^23].");
                    return false;
                }
            }
        }
        for (auto& v : vertices) {
            for (int k = 0; k < 3; ++k) {
                const auto q = static_cast<std::int32_t>(
                    std::llround(static_cast<double>(v.pos[k]) * static_cast<double>(invScale)));
                v.pos[k] = static_cast<float>(q) * scale;
            }
        }
        return true;
    }

    void ApplySnappedBoundsInflation(SnanAsset& asset, std::int8_t posExp) noexcept
    {
        const float step = BitstreamPowerOfTwoFloat(static_cast<std::int32_t>(posExp));
        const float halfStep = BitstreamPowerOfTwoFloat(static_cast<std::int32_t>(posExp) - 1);
        // Strictly >= sqrt(3) / 2 * step = 0.86602540378443864676... * step.
        // Round UP via nextafter(+inf) after double-precision addition so even huge radii (e.g. 200000 at E=0)
        // never lose the margin to float32 round-to-nearest downward rounding.
        const double rDeltaD = 0.8660254037844387 * static_cast<double>(step);
        auto inflateRadius = [&](float r) noexcept -> float {
            if (!std::isfinite(r)) return r;
            const double exact = static_cast<double>(r) + rDeltaD;
            float f = static_cast<float>(exact);
            if (static_cast<double>(f) < exact) {
                f = std::nextafter(f, std::numeric_limits<float>::infinity());
            }
            return f;
        };

        for (int k = 0; k < 3; ++k) {
            asset.aabbMin[k] -= halfStep;
            asset.aabbMax[k] += halfStep;
        }
        asset.boundingSphere[3] = inflateRadius(asset.boundingSphere[3]);

        for (auto& sm : asset.submeshes) {
            for (int k = 0; k < 3; ++k) {
                sm.aabbMin[k] -= halfStep;
                sm.aabbMax[k] += halfStep;
            }
        }
        for (auto& g : asset.groups) {
            g.radius = inflateRadius(g.radius);
        }
        for (auto& n : asset.bvhNodes) {
            n.radius = inflateRadius(n.radius);
        }
        for (auto& c : asset.clusters) {
            for (int k = 0; k < 3; ++k) {
                c.aabbMin[k] -= halfStep;
                c.aabbMax[k] += halfStep;
            }
            c.radius = inflateRadius(c.radius);
            // Strictly conservative backface cone rule (spec §2.4 item 4): disable cone culling (cutoffS8 = 127)
            // whenever cones have not been recomputed from snapped vertices.
            c.packedCone = (c.packedCone & 0x00FFFFFFu) | 0x7F000000u;
        }
    }

    bool EncodeClusterBitstream(std::span<const SnanGpuVertex> vertices,
                                std::span<const std::uint32_t> packedTriangles,
                                std::int8_t posExp,
                                std::uint8_t lodLevel,
                                const BitstreamEncodeConfig& config,
                                std::vector<std::uint32_t>& outWords,
                                BitstreamClusterStats* outStats,
                                std::string* outError)
    {
        outWords.clear();
        if (outStats) *outStats = {};

        const std::uint32_t vc = static_cast<std::uint32_t>(vertices.size());
        const std::uint32_t tc = static_cast<std::uint32_t>(packedTriangles.size());
        if (vc == 0u || vc > kBitstreamMaxVertices || tc == 0u || tc > kBitstreamMaxTriangles) {
            SetError(outError, "Cluster vertex/triangle count out of [1, 128].");
            return false;
        }
        if (posExp < kBitstreamMinPosExp || posExp > kBitstreamMaxPosExp) {
            SetError(outError, "Cluster posExp out of [-24, +24].");
            return false;
        }

        // Validate input triangle indices and finite positions up front.
        std::array<std::array<std::uint32_t, 3>, kBitstreamMaxTriangles> rawTris{};
        for (std::uint32_t t = 0u; t < tc; ++t) {
            const std::uint32_t p = packedTriangles[t];
            const std::uint32_t i0 = p & 0xFFu;
            const std::uint32_t i1 = (p >> 8u) & 0xFFu;
            const std::uint32_t i2 = (p >> 16u) & 0xFFu;
            if (i0 >= vc || i1 >= vc || i2 >= vc) {
                SetError(outError, "Input triangle index exceeds cluster vertexCount.");
                return false;
            }
            rawTris[t] = { i0, i1, i2 };
        }

        constexpr double kMaxQuantDouble = static_cast<double>(kBitstreamMaxQuantCoord);
        const double invPosScale = std::ldexp(1.0, -static_cast<int>(posExp));
        for (std::uint32_t v = 0u; v < vc; ++v) {
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(vertices[v].pos[k])) {
                    SetError(outError, "Non-finite input vertex position.");
                    return false;
                }
                const double scaled = static_cast<double>(vertices[v].pos[k]) * invPosScale;
                if (std::abs(scaled) > kMaxQuantDouble) {
                    SetError(outError, "Quantized input vertex position exceeds [-2^23, +2^23].");
                    return false;
                }
            }
        }

        // 1. Greedy strip ordering over undirected edges (deterministic).
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> edgeMap;
        edgeMap.reserve(tc * 3u);
        for (std::uint32_t t = 0u; t < tc; ++t) {
            const auto& tri = rawTris[t];
            edgeMap[UndirectedEdgeKey(tri[0], tri[1])].push_back(t);
            edgeMap[UndirectedEdgeKey(tri[1], tri[2])].push_back(t);
            edgeMap[UndirectedEdgeKey(tri[2], tri[0])].push_back(t);
        }

        std::array<std::uint8_t, kBitstreamMaxTriangles> used{};
        std::array<std::uint32_t, kBitstreamMaxTriangles> triOrder{};
        std::uint32_t orderedCount = 0u;
        std::uint32_t scan = 0u;
        while (orderedCount < tc) {
            while (scan < tc && used[scan]) ++scan;
            if (scan >= tc) break;
            std::uint32_t cur = scan;
            while (true) {
                used[cur] = 1u;
                triOrder[orderedCount++] = cur;
                const auto& tri = rawTris[cur];
                std::uint32_t nextTri = kBitstreamMaxTriangles;
                const std::array<std::pair<std::uint32_t, std::uint32_t>, 3> revEdges{{
                    { tri[1], tri[0] }, { tri[2], tri[1] }, { tri[0], tri[2] }
                }};
                for (const auto& [eu, ev] : revEdges) {
                    const auto it = edgeMap.find(UndirectedEdgeKey(eu, ev));
                    if (it == edgeMap.end()) continue;
                    for (const std::uint32_t nb : it->second) {
                        if (used[nb]) continue;
                        // Prefer neighbor containing the exact reversed directed edge (eu, ev).
                        const auto& nt = rawTris[nb];
                        if ((nt[0] == eu && nt[1] == ev) || (nt[1] == eu && nt[2] == ev) || (nt[2] == eu && nt[0] == ev)) {
                            nextTri = nb;
                            break;
                        }
                    }
                    if (nextTri != kBitstreamMaxTriangles) break;
                }
                if (nextTri == kBitstreamMaxTriangles) break;
                cur = nextTri;
            }
        }

        // 2. First-use vertex renumbering along strip order (append unreferenced vertices at end).
        std::array<std::int32_t, kBitstreamMaxVertices> oldToNew{};
        oldToNew.fill(-1);
        std::array<std::uint32_t, kBitstreamMaxVertices> newToOld{};
        std::uint32_t nextVertId = 0u;
        std::array<std::array<std::uint32_t, 3>, kBitstreamMaxTriangles> reorderedTris{};
        for (std::uint32_t oi = 0u; oi < tc; ++oi) {
            const auto& tri = rawTris[triOrder[oi]];
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t oldIdx = tri[k];
                if (oldToNew[oldIdx] < 0) {
                    oldToNew[oldIdx] = static_cast<std::int32_t>(nextVertId);
                    newToOld[nextVertId] = oldIdx;
                    ++nextVertId;
                }
                reorderedTris[oi][k] = static_cast<std::uint32_t>(oldToNew[oldIdx]);
            }
        }
        for (std::uint32_t oldIdx = 0u; oldIdx < vc; ++oldIdx) {
            if (oldToNew[oldIdx] < 0) {
                oldToNew[oldIdx] = static_cast<std::int32_t>(nextVertId);
                newToOld[nextVertId] = oldIdx;
                ++nextVertId;
            }
        }

        // Gather permuted vertices and quantize attributes.
        std::array<std::int32_t, kBitstreamMaxVertices> qPosX{}, qPosY{}, qPosZ{};
        std::int32_t minQx = std::numeric_limits<std::int32_t>::max(), maxQx = std::numeric_limits<std::int32_t>::min();
        std::int32_t minQy = minQx, maxQy = maxQx;
        std::int32_t minQz = minQx, maxQz = maxQx;

        bool normAllSame = true, tanAllSame = true;
        const std::uint32_t firstNormRaw = vertices[newToOld[0]].octNormal;
        const std::uint32_t firstTanRaw = vertices[newToOld[0]].octTangent;
        for (std::uint32_t v = 0u; v < vc; ++v) {
            const SnanGpuVertex& sv = vertices[newToOld[v]];
            qPosX[v] = static_cast<std::int32_t>(std::llround(static_cast<double>(sv.pos[0]) * invPosScale));
            qPosY[v] = static_cast<std::int32_t>(std::llround(static_cast<double>(sv.pos[1]) * invPosScale));
            qPosZ[v] = static_cast<std::int32_t>(std::llround(static_cast<double>(sv.pos[2]) * invPosScale));
            minQx = std::min(minQx, qPosX[v]); maxQx = std::max(maxQx, qPosX[v]);
            minQy = std::min(minQy, qPosY[v]); maxQy = std::max(maxQy, qPosY[v]);
            minQz = std::min(minQz, qPosZ[v]); maxQz = std::max(maxQz, qPosZ[v]);
            normAllSame &= (sv.octNormal == firstNormRaw);
            tanAllSame &= (sv.octTangent == firstTanRaw);
        }

        const std::uint32_t posBitsX = BitsNeeded(static_cast<std::uint32_t>(static_cast<std::int64_t>(maxQx) - minQx));
        const std::uint32_t posBitsY = BitsNeeded(static_cast<std::uint32_t>(static_cast<std::int64_t>(maxQy) - minQy));
        const std::uint32_t posBitsZ = BitsNeeded(static_cast<std::uint32_t>(static_cast<std::int64_t>(maxQz) - minQz));

        // Normals: 0=const raw; else 4 (10b) for leaf lodLevel==0, 3 (9b) for coarse lodLevel>=1.
        const std::uint32_t normPreset = normAllSame ? 0u : (lodLevel == 0u ? 4u : 3u);
        const std::uint32_t normGridBits = NormPresetToBits(normPreset);
        std::array<std::uint32_t, kBitstreamMaxVertices> qNx{}, qNy{};
        std::uint32_t minNx = 0xFFFFFFFFu, maxNx = 0u, minNy = 0xFFFFFFFFu, maxNy = 0u;
        if (normPreset != 0u) {
            for (std::uint32_t v = 0u; v < vc; ++v) {
                const std::uint32_t raw = vertices[newToOld[v]].octNormal;
                qNx[v] = QuantizeSnorm16Axis(static_cast<std::int16_t>(raw & 0xFFFFu), normGridBits);
                qNy[v] = QuantizeSnorm16Axis(static_cast<std::int16_t>(raw >> 16u), normGridBits);
                minNx = std::min(minNx, qNx[v]); maxNx = std::max(maxNx, qNx[v]);
                minNy = std::min(minNy, qNy[v]); maxNy = std::max(maxNy, qNy[v]);
            }
        }
        const std::uint32_t normBitsX = normPreset == 0u ? 0u : BitsNeeded(maxNx - minNx);
        const std::uint32_t normBitsY = normPreset == 0u ? 0u : BitsNeeded(maxNy - minNy);
        const std::uint32_t normMinPacked = normPreset == 0u ? firstNormRaw : (minNx | (minNy << 16u));

        // Tangents: 0=const raw; else 3 (8b) HighPrecision or 2 (7b) Balanced.
        const std::uint32_t tanPreset = tanAllSame ? 0u
            : (config.profile == BitstreamProfile::Balanced ? 2u : 3u);
        const std::uint32_t tanGridBits = TanPresetToBits(tanPreset);
        std::array<std::uint32_t, kBitstreamMaxVertices> qTx{}, qTy{};
        std::uint32_t minTx = 0xFFFFFFFFu, maxTx = 0u, minTy = 0xFFFFFFFFu, maxTy = 0u;
        if (tanPreset != 0u) {
            for (std::uint32_t v = 0u; v < vc; ++v) {
                const std::uint32_t raw = vertices[newToOld[v]].octTangent;
                qTx[v] = QuantizeSnorm16Axis(static_cast<std::int16_t>(raw & 0xFFFFu), tanGridBits);
                qTy[v] = QuantizeSnorm16Axis(static_cast<std::int16_t>(raw >> 16u), tanGridBits);
                minTx = std::min(minTx, qTx[v]); maxTx = std::max(maxTx, qTx[v]);
                minTy = std::min(minTy, qTy[v]); maxTy = std::max(maxTy, qTy[v]);
            }
        }
        const std::uint32_t tanBitsX = tanPreset == 0u ? 0u : BitsNeeded(maxTx - minTx);
        const std::uint32_t tanBitsY = tanPreset == 0u ? 0u : BitsNeeded(maxTy - minTy);
        const std::uint32_t tanMinPacked = tanPreset == 0u ? firstTanRaw : (minTx | (minTy << 16u));

        // UVs: scale-adaptive power-of-two linear grid (fallback uvMode=1 for non-finite or extreme spans).
        std::array<float, kBitstreamMaxVertices> uVals{}, vVals{};
        bool uvFinite = true;
        float maxUvAbs = 0.5f;
        for (std::uint32_t v = 0u; v < vc; ++v) {
            const auto uv = UnpackHalf2(vertices[newToOld[v]].uvHalf);
            if (!std::isfinite(uv[0]) || !std::isfinite(uv[1])) {
                uvFinite = false;
                break;
            }
            uVals[v] = uv[0];
            vVals[v] = uv[1];
            maxUvAbs = std::max({ maxUvAbs, std::abs(uv[0]), std::abs(uv[1]) });
        }

        std::uint32_t uvMode = uvFinite ? 0u : 1u;
        std::int8_t uvExp = 0;
        std::array<std::int32_t, kBitstreamMaxVertices> qU{}, qV{};
        std::int32_t minQu = 0, maxQu = 0, minQv = 0, maxQv = 0;
        std::uint32_t uvBitsU = 0u, uvBitsV = 0u;
        std::uint32_t uvMinPacked = 0u;

        if (uvMode == 0u) {
            // Cap quantized UV step at <= 2^-9 (halfStep <= 1/1024 UV) so mixed-scale or tiled clusters
            // never suffer coarse UV quantization; clusters exceeding [-64, +64) or >= 32 bits/v fall back
            // to lossless uvMode=1 (raw f16x2).
            constexpr int kMaxLossyUvExp = -9;
            int e = std::clamp(std::max(-11, std::ilogb(maxUvAbs) - 10),
                               static_cast<int>(kBitstreamMinUvExp), kMaxLossyUvExp);
            bool fits = false;
            for (; e <= kMaxLossyUvExp; ++e) {
                const double invS = std::ldexp(1.0, -e);
                std::int64_t loU = std::numeric_limits<std::int64_t>::max(), hiU = std::numeric_limits<std::int64_t>::min();
                std::int64_t loV = loU, hiV = hiU;
                bool finiteScaled = true;
                for (std::uint32_t v = 0u; v < vc; ++v) {
                    const double su = static_cast<double>(uVals[v]) * invS;
                    const double sv = static_cast<double>(vVals[v]) * invS;
                    if (std::abs(su) > 1e12 || std::abs(sv) > 1e12) {
                        finiteScaled = false;
                        break;
                    }
                    const auto qu = std::llround(su);
                    const auto qv = std::llround(sv);
                    loU = std::min(loU, static_cast<std::int64_t>(qu)); hiU = std::max(hiU, static_cast<std::int64_t>(qu));
                    loV = std::min(loV, static_cast<std::int64_t>(qv)); hiV = std::max(hiV, static_cast<std::int64_t>(qv));
                }
                if (!finiteScaled) continue;
                if (loU >= -32768 && loU <= 32767 && loV >= -32768 && loV <= 32767 &&
                    hiU - loU <= 65535 && hiV - loV <= 65535 &&
                    hiU <= 65535 && hiV <= 65535 && loU >= -65536 && loV >= -65536) {
                    const std::uint32_t bU = BitsNeeded(static_cast<std::uint32_t>(hiU - loU));
                    const std::uint32_t bV = BitsNeeded(static_cast<std::uint32_t>(hiV - loV));
                    if (bU + bV < 32u) {
                        uvExp = static_cast<std::int8_t>(e);
                        minQu = static_cast<std::int32_t>(loU); maxQu = static_cast<std::int32_t>(hiU);
                        minQv = static_cast<std::int32_t>(loV); maxQv = static_cast<std::int32_t>(hiV);
                        uvBitsU = bU;
                        uvBitsV = bV;
                        for (std::uint32_t v = 0u; v < vc; ++v) {
                            qU[v] = static_cast<std::int32_t>(std::llround(static_cast<double>(uVals[v]) * invS));
                            qV[v] = static_cast<std::int32_t>(std::llround(static_cast<double>(vVals[v]) * invS));
                        }
                        fits = true;
                        break;
                    }
                }
            }
            if (fits) {
                uvMinPacked = static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(minQu))) |
                              (static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(minQv))) << 16u);
            } else {
                uvMode = 1u;
                uvExp = 0;
                uvBitsU = uvBitsV = 0u;
                uvMinPacked = 0u;
            }
        }

        // Lossless vertex colors (Mode 0: all 0xFFFFFFFF, Mode 1: const RGBA8, Mode 2: per-channel min + delta).
        std::uint32_t colMin[4] = { 255u, 255u, 255u, 255u };
        std::uint32_t colMax[4] = { 0u, 0u, 0u, 0u };
        for (std::uint32_t v = 0u; v < vc; ++v) {
            const std::uint32_t c = vertices[newToOld[v]].colorRgba8;
            for (int ch = 0; ch < 4; ++ch) {
                const std::uint32_t byteVal = (c >> (ch * 8)) & 0xFFu;
                colMin[ch] = std::min(colMin[ch], byteVal);
                colMax[ch] = std::max(colMax[ch], byteVal);
            }
        }
        const std::uint32_t colMinPacked = colMin[0] | (colMin[1] << 8u) | (colMin[2] << 16u) | (colMin[3] << 24u);
        std::uint32_t colBits[4] = {
            BitsNeeded(colMax[0] - colMin[0]), BitsNeeded(colMax[1] - colMin[1]),
            BitsNeeded(colMax[2] - colMin[2]), BitsNeeded(colMax[3] - colMin[3])
        };
        std::uint32_t colorMode = 0u;
        if (colBits[0] == 0u && colBits[1] == 0u && colBits[2] == 0u && colBits[3] == 0u) {
            colorMode = (colMinPacked == 0xFFFFFFFFu) ? 0u : 1u;
        } else {
            colorMode = 2u;
        }

        // Lossless aux (Mode 0: all 0x0000FF00, Mode 1: base|hand, Mode 2: const base, Mode 3: raw 32b/v).
        std::array<std::uint32_t, kBitstreamMaxVertices> auxVals{};
        bool auxHighConst = true;
        bool auxHandConst = true;
        const std::uint32_t firstAux = config.stripAuxCanopyBits
            ? (vertices[newToOld[0]].aux & 0xFFFFu) : vertices[newToOld[0]].aux;
        const std::uint32_t firstAuxHigh = firstAux & ~1u;
        const std::uint32_t firstAuxHand = firstAux & 1u;
        for (std::uint32_t v = 0u; v < vc; ++v) {
            const std::uint32_t a = config.stripAuxCanopyBits
                ? (vertices[newToOld[v]].aux & 0xFFFFu) : vertices[newToOld[v]].aux;
            auxVals[v] = a;
            auxHighConst &= ((a & ~1u) == firstAuxHigh);
            auxHandConst &= ((a & 1u) == firstAuxHand);
        }
        std::uint32_t auxMode = 3u;
        bool hasAuxBaseWord = false;
        std::uint32_t auxBase = kBitstreamDefaultAuxBase;
        if (auxHighConst) {
            if (auxHandConst) {
                if (firstAux == kBitstreamDefaultAuxBase) {
                    auxMode = 0u;
                } else {
                    auxMode = 2u;
                    auxBase = firstAux;
                    hasAuxBaseWord = (auxBase != kBitstreamDefaultAuxBase);
                }
            } else {
                auxMode = 1u;
                auxBase = firstAuxHigh;
                hasAuxBaseWord = (auxBase != kBitstreamDefaultAuxBase);
            }
        }

        // 3. Pack fixed-stride vertex bitstream.
        BitWriter bw;
        for (std::uint32_t v = 0u; v < vc; ++v) {
            bw.WriteBits(static_cast<std::uint32_t>(static_cast<std::int64_t>(qPosX[v]) - minQx), posBitsX);
            bw.WriteBits(static_cast<std::uint32_t>(static_cast<std::int64_t>(qPosY[v]) - minQy), posBitsY);
            bw.WriteBits(static_cast<std::uint32_t>(static_cast<std::int64_t>(qPosZ[v]) - minQz), posBitsZ);
            if (normPreset != 0u) {
                bw.WriteBits(qNx[v] - minNx, normBitsX);
                bw.WriteBits(qNy[v] - minNy, normBitsY);
            }
            if (tanPreset != 0u) {
                bw.WriteBits(qTx[v] - minTx, tanBitsX);
                bw.WriteBits(qTy[v] - minTy, tanBitsY);
            }
            if (uvMode == 1u) {
                bw.WriteBits(vertices[newToOld[v]].uvHalf, 32u);
            } else {
                bw.WriteBits(static_cast<std::uint32_t>(qU[v] - minQu), uvBitsU);
                bw.WriteBits(static_cast<std::uint32_t>(qV[v] - minQv), uvBitsV);
            }
            if (colorMode == 2u) {
                const std::uint32_t c = vertices[newToOld[v]].colorRgba8;
                for (int ch = 0; ch < 4; ++ch) {
                    const std::uint32_t byteVal = (c >> (ch * 8)) & 0xFFu;
                    bw.WriteBits(byteVal - colMin[ch], colBits[ch]);
                }
            }
            if (auxMode == 1u) {
                bw.WriteBits(auxVals[v] & 1u, 1u);
            } else if (auxMode == 3u) {
                bw.WriteBits(auxVals[v], 32u);
            }
        }
        const std::uint32_t vertTotalBits = bw.BitCount();

        // 4. Pack greedy strip + dynamic HWM triangle index bitstream.
        std::uint32_t hwm = 0u;
        std::array<std::uint32_t, 3> prev{};
        std::uint32_t stripHits = 0u;
        auto writeVertRef = [&](std::uint32_t idx) {
            if (idx == hwm) {
                bw.WriteBits(0u, 1u);
                ++hwm;
            } else {
                bw.WriteBits(1u, 1u);
                const std::uint32_t refBits = (hwm <= 1u) ? 0u : static_cast<std::uint32_t>(std::bit_width(hwm - 1u));
                bw.WriteBits(idx, refBits);
            }
        };

        for (std::uint32_t t = 0u; t < tc; ++t) {
            const auto& tri = reorderedTris[t];
            bool matched = false;
            if (t > 0u) {
                const std::array<std::array<std::uint32_t, 3>, 3> rots{{
                    { tri[0], tri[1], tri[2] },
                    { tri[1], tri[2], tri[0] },
                    { tri[2], tri[0], tri[1] }
                }};
                const std::array<std::pair<std::uint32_t, std::uint32_t>, 3> edges{{
                    { prev[1], prev[0] },
                    { prev[2], prev[1] },
                    { prev[0], prev[2] }
                }};
                for (std::uint32_t ei = 0u; ei < 3u && !matched; ++ei) {
                    for (const auto& r : rots) {
                        if (r[0] == edges[ei].first && r[1] == edges[ei].second) {
                            bw.WriteBits(ei, 2u);
                            writeVertRef(r[2]);
                            prev = r;
                            matched = true;
                            ++stripHits;
                            break;
                        }
                    }
                }
            }
            if (!matched) {
                bw.WriteBits(3u, 2u);
                writeVertRef(tri[0]);
                writeVertRef(tri[1]);
                writeVertRef(tri[2]);
                prev = tri;
            }
        }
        const std::uint32_t indexBitCount = bw.BitCount() - vertTotalBits;
        if (indexBitCount > kBitstreamMaxIndexBits) {
            SetError(outError, "Encoded indexBitCount exceeded kBitstreamMaxIndexBits.");
            return false;
        }

        // 5. Assemble fixed header + optional extension words + bitstream words.
        const std::uint32_t extWords =
            (colorMode == 1u ? 1u : (colorMode == 2u ? 2u : 0u)) + (hasAuxBaseWord ? 1u : 0u);
        const std::uint32_t headerWords = kBitstreamFixedClusterHeaderWords + extWords;
        const std::uint32_t payloadWords = (bw.BitCount() + 31u) >> 5u;
        const std::uint32_t clusterWords = headerWords + payloadWords;
        if (clusterWords > 0xFFFFu) {
            SetError(outError, "Encoded cluster record exceeds 16-bit clusterWords limit.");
            return false;
        }

        outWords.reserve(clusterWords);
        const std::uint32_t w0 =
            (vc & 0xFFu) |
            ((tc & 0xFFu) << 8u) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(posExp)) << 16u) |
            ((colorMode & 3u) << 24u) |
            ((auxMode & 3u) << 26u) |
            ((uvMode & 1u) << 28u) |
            ((hasAuxBaseWord ? 1u : 0u) << 29u);
        const std::uint32_t w4 =
            (posBitsX & 31u) |
            ((posBitsY & 31u) << 5u) |
            ((posBitsZ & 31u) << 10u) |
            ((normPreset & 7u) << 15u) |
            ((tanPreset & 7u) << 18u) |
            ((normBitsX & 31u) << 21u) |
            ((normBitsY & 31u) << 26u);
        const std::uint32_t w7 =
            (tanBitsX & 31u) |
            ((tanBitsY & 31u) << 5u) |
            ((uvBitsU & 31u) << 10u) |
            ((uvBitsV & 31u) << 15u) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(uvExp)) << 20u);
        const std::uint32_t w9 = (indexBitCount & 0xFFFFu) | ((clusterWords & 0xFFFFu) << 16u);

        outWords.push_back(w0);
        outWords.push_back(static_cast<std::uint32_t>(minQx));
        outWords.push_back(static_cast<std::uint32_t>(minQy));
        outWords.push_back(static_cast<std::uint32_t>(minQz));
        outWords.push_back(w4);
        outWords.push_back(normMinPacked);
        outWords.push_back(tanMinPacked);
        outWords.push_back(w7);
        outWords.push_back(uvMinPacked);
        outWords.push_back(w9);

        if (colorMode == 1u) {
            outWords.push_back(colMinPacked);
        } else if (colorMode == 2u) {
            outWords.push_back(colMinPacked);
            outWords.push_back((colBits[0] & 0xFu) | ((colBits[1] & 0xFu) << 4u) |
                               ((colBits[2] & 0xFu) << 8u) | ((colBits[3] & 0xFu) << 12u));
        }
        if (hasAuxBaseWord) {
            outWords.push_back(auxBase);
        }
        outWords.insert(outWords.end(), bw.Words().begin(), bw.Words().end());
        // Pad in case bw.Words() is shorter than payloadWords (cannot happen when bw.BitCount() > 0, safe guard).
        while (outWords.size() < clusterWords) {
            outWords.push_back(0u);
        }

        if (outStats) {
            outStats->clusterCount = 1u;
            outStats->vertexCount = vc;
            outStats->triangleCount = tc;
            outStats->headerWords = headerWords;
            outStats->payloadWords = payloadWords;
            outStats->posBits = static_cast<std::uint64_t>(posBitsX + posBitsY + posBitsZ) * vc;
            outStats->normalBits = static_cast<std::uint64_t>(normBitsX + normBitsY) * vc;
            outStats->tangentBits = static_cast<std::uint64_t>(tanBitsX + tanBitsY) * vc;
            outStats->uvBits = static_cast<std::uint64_t>(uvMode == 1u ? 32u : (uvBitsU + uvBitsV)) * vc;
            outStats->colorBits = colorMode == 2u
                ? static_cast<std::uint64_t>(colBits[0] + colBits[1] + colBits[2] + colBits[3]) * vc : 0u;
            outStats->auxBits = auxMode == 1u ? vc : (auxMode == 3u ? static_cast<std::uint64_t>(32u) * vc : 0u);
            outStats->indexBits = indexBitCount;
            outStats->padBits = static_cast<std::uint64_t>(payloadWords) * 32u - bw.BitCount();
            outStats->stripHits = stripHits;
        }
        return true;
    }

    bool ValidateClusterBitstream(std::span<const std::uint32_t> words,
                                  std::uint32_t* outVertexCount,
                                  std::uint32_t* outTriangleCount,
                                  std::uint32_t* outClusterWords,
                                  std::string* outError)
    {
        ParsedClusterHeader h{};
        if (!ParseClusterHeader(words, h, outError)) {
            return false;
        }
        if (!DecodeClusterInternal(words.first(h.clusterWords), h, nullptr, nullptr, nullptr, outError)) {
            return false;
        }
        if (outVertexCount) *outVertexCount = h.vc;
        if (outTriangleCount) *outTriangleCount = h.tc;
        if (outClusterWords) *outClusterWords = h.clusterWords;
        return true;
    }

    bool DecodeClusterBitstream(std::span<const std::uint32_t> words,
                                std::vector<SnanGpuVertex>& outVertices,
                                std::vector<std::uint32_t>& outTriangles,
                                const BitstreamCanopyParams* canopy,
                                std::string* outError)
    {
        outVertices.clear();
        outTriangles.clear();
        ParsedClusterHeader h{};
        if (!ParseClusterHeader(words, h, outError)) {
            return false;
        }
        if (!DecodeClusterInternal(words.first(h.clusterWords), h, &outVertices, &outTriangles, canopy, outError)) {
            outVertices.clear();
            outTriangles.clear();
            return false;
        }
        return true;
    }

    bool BuildClusterBitstreamPage(std::span<const std::vector<std::uint32_t>> clusterRecords,
                                   std::vector<std::uint32_t>& outPageWords,
                                   std::string* outError)
    {
        outPageWords.clear();
        if (clusterRecords.empty() || clusterRecords.size() > kBitstreamMaxPageClusters) {
            SetError(outError, "Page clusterCount out of [1, kBitstreamMaxPageClusters].");
            return false;
        }
        const std::uint32_t n = static_cast<std::uint32_t>(clusterRecords.size());
        std::uint64_t totalWords = 4ull + n;
        for (const auto& rec : clusterRecords) {
            std::uint32_t recWords = 0u;
            if (!ValidateClusterBitstream(rec, nullptr, nullptr, &recWords, outError) || recWords != rec.size()) {
                SetError(outError, "Invalid cluster record passed to BuildClusterBitstreamPage.");
                return false;
            }
            totalWords += rec.size();
            if (totalWords > kBitstreamMaxPageWords) {
                SetError(outError, "Cluster bitstream page exceeds kBitstreamMaxPageWords.");
                return false;
            }
        }

        outPageWords.reserve(static_cast<std::size_t>(totalWords));
        outPageWords.push_back(kBitstreamMagic);
        outPageWords.push_back(kBitstreamVersion);
        outPageWords.push_back(n);
        outPageWords.push_back(static_cast<std::uint32_t>(totalWords));

        std::uint32_t offset = 4u + n;
        for (const auto& rec : clusterRecords) {
            outPageWords.push_back(offset);
            offset += static_cast<std::uint32_t>(rec.size());
        }
        for (const auto& rec : clusterRecords) {
            outPageWords.insert(outPageWords.end(), rec.begin(), rec.end());
        }
        return true;
    }

    bool ValidateClusterBitstreamPage(std::span<const std::uint32_t> pageWords,
                                      std::uint32_t* outClusterCount,
                                      std::string* outError)
    {
        if (pageWords.size() < 4u) {
            SetError(outError, "Truncated SNBC page header.");
            return false;
        }
        if (pageWords[0] != kBitstreamMagic) {
            SetError(outError, "Invalid SNBC page magic.");
            return false;
        }
        if (pageWords[1] != kBitstreamVersion) {
            SetError(outError, "Unsupported SNBC page version or non-zero flags.");
            return false;
        }
        const std::uint32_t n = pageWords[2];
        const std::uint32_t totalWords = pageWords[3];
        if (n == 0u || n > kBitstreamMaxPageClusters) {
            SetError(outError, "SNBC page clusterCount out of [1, 65536].");
            return false;
        }
        if (totalWords > kBitstreamMaxPageWords || totalWords != pageWords.size()) {
            SetError(outError, "SNBC page totalWords mismatch or exceeds limit.");
            return false;
        }
        if (4u > totalWords || n > totalWords - 4u) {
            SetError(outError, "SNBC page offset table exceeds totalWords.");
            return false;
        }
        const std::uint32_t firstExpected = 4u + n;
        if (pageWords[4] != firstExpected) {
            SetError(outError, "SNBC page clusterWordOffset[0] must equal 4 + clusterCount.");
            return false;
        }
        for (std::uint32_t i = 0u; i < n; ++i) {
            const std::uint32_t off = pageWords[4u + i];
            const std::uint32_t nextOff = (i + 1u < n) ? pageWords[4u + i + 1u] : totalWords;
            if (off >= nextOff || nextOff > totalWords) {
                SetError(outError, "SNBC page clusterWordOffset table not strictly increasing within totalWords.");
                return false;
            }
            const std::uint32_t spanWords = nextOff - off;
            std::uint32_t declaredWords = 0u;
            if (!ValidateClusterBitstream(pageWords.subspan(off, spanWords), nullptr, nullptr, &declaredWords, outError)) {
                return false;
            }
            if (declaredWords != spanWords) {
                SetError(outError, "SNBC page contains gap words between cluster records.");
                return false;
            }
        }
        if (outClusterCount) *outClusterCount = n;
        return true;
    }

    bool DecodeClusterBitstreamPage(std::span<const std::uint32_t> pageWords,
                                    std::vector<std::vector<SnanGpuVertex>>& outVerticesPerCluster,
                                    std::vector<std::vector<std::uint32_t>>& outTrianglesPerCluster,
                                    const BitstreamCanopyParams* canopy,
                                    std::string* outError)
    {
        outVerticesPerCluster.clear();
        outTrianglesPerCluster.clear();
        std::uint32_t n = 0u;
        if (!ValidateClusterBitstreamPage(pageWords, &n, outError)) {
            return false;
        }
        outVerticesPerCluster.resize(n);
        outTrianglesPerCluster.resize(n);
        const std::uint32_t totalWords = pageWords[3];
        for (std::uint32_t i = 0u; i < n; ++i) {
            const std::uint32_t off = pageWords[4u + i];
            const std::uint32_t nextOff = (i + 1u < n) ? pageWords[4u + i + 1u] : totalWords;
            if (!DecodeClusterBitstream(pageWords.subspan(off, nextOff - off),
                                        outVerticesPerCluster[i], outTrianglesPerCluster[i], canopy, outError)) {
                outVerticesPerCluster.clear();
                outTrianglesPerCluster.clear();
                return false;
            }
        }
        return true;
    }

    bool EncodeAssetToBitstreamPage(const SnanAsset& asset,
                                    const BitstreamEncodeConfig& config,
                                    std::vector<std::uint32_t>& outPageWords,
                                    std::int8_t* outPosExp,
                                    BitstreamClusterStats* outTotals,
                                    std::string* outError,
                                    const std::int8_t* fixedPosExp)
    {
        outPageWords.clear();
        if (outTotals) *outTotals = {};
        if (asset.clusters.empty()) {
            SetError(outError, "Cannot encode asset with zero clusters.");
            return false;
        }

        std::int8_t posExp = 0;
        if (fixedPosExp) {
            posExp = *fixedPosExp;
            if (posExp < kBitstreamMinPosExp || posExp > kBitstreamMaxPosExp) {
                SetError(outError, "Caller-supplied fixedPosExp out of [-24, +24].");
                return false;
            }
        } else if (!ComputeAssetPositionExponent(asset, posExp, outError)) {
            return false;
        }

        std::vector<std::vector<std::uint32_t>> records;
        records.reserve(asset.clusters.size());
        BitstreamClusterStats totals{};
        for (const auto& c : asset.clusters) {
            const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
            const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
            if (static_cast<std::size_t>(c.vertexOffset) + vc > asset.vertices.size() ||
                static_cast<std::size_t>(c.triangleOffset) + tc > asset.packedTriangles.size()) {
                SetError(outError, "Asset cluster vertex/triangle slice out of bounds.");
                return false;
            }
            const std::uint8_t lod = UnpackClusterLodLevel(c.packedMeta);
            std::vector<std::uint32_t> rec;
            BitstreamClusterStats st{};
            if (!EncodeClusterBitstream(std::span<const SnanGpuVertex>(asset.vertices).subspan(c.vertexOffset, vc),
                                        std::span<const std::uint32_t>(asset.packedTriangles).subspan(c.triangleOffset, tc),
                                        posExp, lod, config, rec, &st, outError)) {
                return false;
            }
            totals.Accumulate(st);
            records.push_back(std::move(rec));
        }
        if (!BuildClusterBitstreamPage(records, outPageWords, outError)) {
            return false;
        }
        if (outPosExp) *outPosExp = posExp;
        if (outTotals) *outTotals = totals;
        return true;
    }
} // namespace snan
