#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace snan::skse {

// Skyrim native object LOD (.bto / BGSTerrainNode) levels:
// Vanilla & Bruma use 4, 8, 16; DynDOLOD/xLODGen can also emit level 32.
[[nodiscard]] constexpr bool IsValidObjectLodLevel(std::uint32_t level) noexcept {
    return level == 4u || level == 8u || level == 16u || level == 32u;
}

// Cell-grid footprint [cellX, cellX + level) x [cellY, cellY + level) of a native
// object LOD tile (.bto / BGSTerrainNode).
struct NativeLodTileFootprint {
    std::uint32_t level{};
    std::int32_t cellX{};
    std::int32_t cellY{};

    bool operator==(const NativeLodTileFootprint&) const = default;

    [[nodiscard]] constexpr bool Valid() const noexcept {
        if (!IsValidObjectLodLevel(level))
            return false;
        if (cellX < -32768 || cellX > 32767 || cellY < -32768 || cellY > 32767)
            return false;
        const auto step = static_cast<std::int32_t>(level);
        return (cellX % step) == 0 && (cellY % step) == 0;
    }

    [[nodiscard]] constexpr bool ContainsCell(std::int32_t cx, std::int32_t cy) const noexcept {
        if (!Valid())
            return false;
        const auto step = static_cast<std::int32_t>(level);
        return cx >= cellX && cx < cellX + step && cy >= cellY && cy < cellY + step;
    }

    [[nodiscard]] static constexpr std::optional<NativeLodTileFootprint> FromTerrainNode(
        std::uint32_t lodLevel, std::int32_t baseCellX, std::int32_t baseCellY) noexcept {
        const NativeLodTileFootprint fp{lodLevel, baseCellX, baseCellY};
        return fp.Valid() ? std::optional<NativeLodTileFootprint>{fp} : std::nullopt;
    }
};

struct ParsedNativeLodTile {
    std::string_view worldName;
    NativeLodTileFootprint footprint;
    bool operator==(const ParsedNativeLodTile&) const = default;
};

namespace detail {

[[nodiscard]] constexpr char ToAsciiLower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool EqualsAsciiIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ToAsciiLower(a[i]) != ToAsciiLower(b[i]))
            return false;
    }
    return true;
}

// Strict canonical base-10 integer parser: rejects empty strings, '+', whitespace,
// "-0", and leading zeros on multi-digit values ("04", "-04").
[[nodiscard]] inline bool ParseCanonicalInt32(std::string_view token, std::int32_t& out) noexcept {
    if (token.empty())
        return false;
    std::size_t digitStart = 0u;
    if (token[0] == '-') {
        if (token.size() < 2u || token[1] == '0')
            return false;
        digitStart = 1u;
    } else if (token[0] == '0' && token.size() > 1u) {
        return false;
    }
    for (std::size_t i = digitStart; i < token.size(); ++i) {
        if (token[i] < '0' || token[i] > '9')
            return false;
    }
    std::int32_t value{};
    const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (ec != std::errc{} || ptr != token.data() + token.size())
        return false;
    out = value;
    return true;
}

[[nodiscard]] inline bool ContainsSortedAddr(const std::vector<std::uintptr_t>& sorted,
                                             std::uintptr_t minAddr, std::uintptr_t maxAddr,
                                             std::uintptr_t needle) noexcept {
    if (sorted.empty() || needle < minAddr || needle > maxAddr)
        return false;
    return std::binary_search(sorted.begin(), sorted.end(), needle);
}

} // namespace detail

// Parses a canonical Skyrim object LOD tile identifier or path:
//   "bsheartland.4.24.28.bto"
//   "meshes\\terrain\\bsheartland\\objects\\bsheartland.8.24.24.bto"
//   "Tamriel.16.-16.0.BTO"
//   "tamriel.4.-8.-12"
// Rejects non-.bto extensions (.btr, .btt, .nif), generic NIF node names ("obj",
// "objSnowHD", "Scene Root"), path escapes (".."), misaligned coords, "-0", and
// invalid LOD levels.
[[nodiscard]] inline std::optional<ParsedNativeLodTile> ParseNativeLodTileName(std::string_view text) noexcept {
    if (text.empty())
        return std::nullopt;
    for (char c : text) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc <= 0x20u || uc >= 0x7Fu)
            return std::nullopt;
    }
    if (text.find("..") != std::string_view::npos)
        return std::nullopt;

    const std::size_t sep = text.find_last_of("\\/");
    std::string_view leaf = (sep == std::string_view::npos) ? text : text.substr(sep + 1u);
    if (leaf.empty())
        return std::nullopt;

    if (leaf.size() >= 4u && leaf[leaf.size() - 4u] == '.' &&
        detail::EqualsAsciiIgnoreCase(leaf.substr(leaf.size() - 3u), "bto")) {
        leaf.remove_suffix(4u);
    }

    const std::size_t dotY = leaf.rfind('.');
    if (dotY == std::string_view::npos || dotY == 0u)
        return std::nullopt;
    const std::string_view yToken = leaf.substr(dotY + 1u);
    const std::string_view beforeY = leaf.substr(0u, dotY);

    const std::size_t dotX = beforeY.rfind('.');
    if (dotX == std::string_view::npos || dotX == 0u)
        return std::nullopt;
    const std::string_view xToken = beforeY.substr(dotX + 1u);
    const std::string_view beforeX = beforeY.substr(0u, dotX);

    const std::size_t dotL = beforeX.rfind('.');
    if (dotL == std::string_view::npos || dotL == 0u)
        return std::nullopt;
    const std::string_view levelToken = beforeX.substr(dotL + 1u);
    const std::string_view worldName = beforeX.substr(0u, dotL);

    if (worldName.empty() || worldName.find('.') != std::string_view::npos)
        return std::nullopt;

    std::int32_t levelSigned{}, cellX{}, cellY{};
    if (!detail::ParseCanonicalInt32(levelToken, levelSigned) || levelSigned <= 0 ||
        !detail::ParseCanonicalInt32(xToken, cellX) ||
        !detail::ParseCanonicalInt32(yToken, cellY)) {
        return std::nullopt;
    }

    const auto fp = NativeLodTileFootprint::FromTerrainNode(
        static_cast<std::uint32_t>(levelSigned), cellX, cellY);
    if (!fp)
        return std::nullopt;
    return ParsedNativeLodTile{worldName, *fp};
}

// Keep the outer extent in world units as well as the conservative cell mask.
// A cliff reaching partway into a cell doesn't replace everything in that cell.
struct NativeLodExtent {
    double left{std::numeric_limits<double>::max()}, bottom{std::numeric_limits<double>::max()};
    double right{std::numeric_limits<double>::lowest()}, top{std::numeric_limits<double>::lowest()};

    void Include(double x0, double y0, double x1, double y1) noexcept {
        left = std::min(left, x0);
        bottom = std::min(bottom, y0);
        right = std::max(right, x1);
        top = std::max(top, y1);
    }
    bool operator==(const NativeLodExtent&) const = default;
};

class NativeLodBorderCache;
struct NativeLodBorder {
    NativeLodTileFootprint tile;
    NativeLodExtent extent;
    // Only the render thread touches this member. Detach drops the registry's
    // reference, while an in-flight draw keeps its own reference to the block.
    std::shared_ptr<NativeLodBorderCache> cache;
};

// Compact, immutable-after-Finalize spatial occupancy index of cells touched by cooked
// Nanite geometry in a loaded worldspace.
//
// - Fast path: 256x256 bitset (8 KiB, L1-resident) covering [-128, 127] x [-128, 127].
// - Overflow: sorted deduplicated packed cell keys for coordinates outside [-128, 127].
// - Fail-closed: invalid/empty coverage, mismatched worldspace, or invalid/unparseable
//   tile footprints always return false (suppress native object LOD as before).
class NativeLodTileCoverage {
  public:
    static constexpr std::int32_t kGridSide = 256;
    static constexpr std::int32_t kGridHalf = kGridSide / 2; // [-128, 127]
    static constexpr double kCellSize = 4096.0;
    static constexpr std::int32_t kMaxInstanceSpanCells = 256;

    NativeLodTileCoverage() = default;
    explicit NativeLodTileCoverage(std::uint32_t worldspaceFormId, std::string worldEditorId = {}) noexcept
        : worldspaceFormId_(worldspaceFormId), worldEditorId_(std::move(worldEditorId)) {}

    void MarkCell(std::int32_t cx, std::int32_t cy) {
        if (cx < -32768 || cx > 32767 || cy < -32768 || cy > 32767)
            return;
        extent_.Include(cx * kCellSize, cy * kCellSize, (cx + 1) * kCellSize, (cy + 1) * kCellSize);
        SetCellBit(cx, cy);
    }

    // Only mixed tiles straddling the outer edge by at least a full cell
    // qualify. Sparse interior cells, lakes and holes are not native permits.
    [[nodiscard]] std::optional<NativeLodExtent> BorderExtent(const NativeLodTileFootprint& tile) const noexcept {
        if (!IsValid() || !tile.Valid())
            return std::nullopt;
        const auto step = static_cast<std::int32_t>(tile.level);
        const bool straddles = extent_.left >= (tile.cellX + 1) * kCellSize ||
                               extent_.bottom >= (tile.cellY + 1) * kCellSize ||
                               extent_.right <= (tile.cellX + step - 1) * kCellSize ||
                               extent_.top <= (tile.cellY + step - 1) * kCellSize;
        if (straddles && OverlapsFootprint(tile))
            return extent_;
        return std::nullopt;
    }

  private:
    void SetCellBit(std::int32_t cx, std::int32_t cy) {
        if (InDenseGrid(cx, cy)) {
            const std::size_t bx = static_cast<std::size_t>(cx + kGridHalf);
            const std::size_t by = static_cast<std::size_t>(cy + kGridHalf);
            const std::size_t idx = by * static_cast<std::size_t>(kGridSide) + bx;
            auto& word = denseBits_[idx >> 5u];
            const std::uint32_t bit = 1u << (idx & 31u);
            if ((word & bit) == 0u) {
                word |= bit;
                ++denseOccupiedCount_;
            }
            return;
        }
        overflowCells_.push_back(PackCellKey(cx, cy));
        finalized_ = false;
    }

  public:
    // Marks every cell overlapping the world-space XY AABB [minX, maxX] x [minY, maxY].
    // Uses half-open cell intervals [cx*4096, (cx+1)*4096): a non-degenerate box ending
    // cleanly at an exact boundary (e.g. [0, 4096]) marks only cell 0, while [0, 4096.01]
    // crosses into cell 1 and marks both. Degenerate points (min == max) mark floor(v/4096).
    void MarkWorldBoundsXY(float minX, float minY, float maxX, float maxY) {
        MarkWorldBoundsXYDouble(static_cast<double>(minX), static_cast<double>(minY),
                                static_cast<double>(maxX), static_cast<double>(maxY));
    }

    // Transforms a mesh-space AABB [localMin, localMax] by a Skyrim row-vector 4x4 world
    // matrix (16 floats, row-major; translation in m[12..14]) and marks every touched cell.
    void MarkTransformedAabb(const float localMin[3], const float localMax[3], const float worldRowMajor[16]) {
        if (!localMin || !localMax || !worldRowMajor)
            return;
        const bool txOk = std::isfinite(worldRowMajor[12]) && std::isfinite(worldRowMajor[13]);
        bool matOk = txOk;
        for (int row = 0; row < 3 && matOk; ++row) {
            for (int col = 0; col < 3; ++col) {
                if (!std::isfinite(worldRowMajor[row * 4 + col])) {
                    matOk = false;
                    break;
                }
            }
        }
        if (!matOk) {
            if (txOk)
                MarkWorldBoundsXYDouble(worldRowMajor[12], worldRowMajor[13], worldRowMajor[12], worldRowMajor[13]);
            return;
        }
        const bool aabbOk = std::isfinite(localMin[0]) && std::isfinite(localMin[1]) && std::isfinite(localMin[2]) &&
                            std::isfinite(localMax[0]) && std::isfinite(localMax[1]) && std::isfinite(localMax[2]) &&
                            localMin[0] <= localMax[0] && localMin[1] <= localMax[1] && localMin[2] <= localMax[2];
        if (!aabbOk) {
            MarkWorldBoundsXYDouble(worldRowMajor[12], worldRowMajor[13], worldRowMajor[12], worldRowMajor[13]);
            return;
        }

        const double cx = 0.5 * (static_cast<double>(localMin[0]) + static_cast<double>(localMax[0]));
        const double cy = 0.5 * (static_cast<double>(localMin[1]) + static_cast<double>(localMax[1]));
        const double cz = 0.5 * (static_cast<double>(localMin[2]) + static_cast<double>(localMax[2]));
        const double ex = 0.5 * (static_cast<double>(localMax[0]) - static_cast<double>(localMin[0]));
        const double ey = 0.5 * (static_cast<double>(localMax[1]) - static_cast<double>(localMin[1]));
        const double ez = 0.5 * (static_cast<double>(localMax[2]) - static_cast<double>(localMin[2]));

        const double m00 = worldRowMajor[0], m01 = worldRowMajor[1];
        const double m10 = worldRowMajor[4], m11 = worldRowMajor[5];
        const double m20 = worldRowMajor[8], m21 = worldRowMajor[9];
        const double tx = worldRowMajor[12], ty = worldRowMajor[13];

        const double wx = m00 * cx + m10 * cy + m20 * cz + tx;
        const double wy = m01 * cx + m11 * cy + m21 * cz + ty;
        const double hx = std::abs(m00) * ex + std::abs(m10) * ey + std::abs(m20) * ez;
        const double hy = std::abs(m01) * ex + std::abs(m11) * ey + std::abs(m21) * ez;
        MarkWorldBoundsXYDouble(wx - hx, wy - hy, wx + hx, wy + hy);
    }

    // Marks the rotation-invariant conservative XY footprint of a spinning instance.
    void MarkSpinningSphere(const float pivotLocal[3], float spinRadiusLocal, const float worldRowMajor[16]) {
        if (!pivotLocal || !worldRowMajor || !std::isfinite(spinRadiusLocal) || spinRadiusLocal < 0.0f)
            return;
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(pivotLocal[i]))
                return;
        }
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 3; ++col) {
                if (!std::isfinite(worldRowMajor[row * 4 + col]))
                    return;
            }
        }
        const auto axisScale = [&](int row) noexcept -> double {
            const double a = worldRowMajor[row * 4 + 0];
            const double b = worldRowMajor[row * 4 + 1];
            const double c = worldRowMajor[row * 4 + 2];
            return std::sqrt(a * a + b * b + c * c);
        };
        const double maxScale = std::max({axisScale(0), axisScale(1), axisScale(2)});
        const double px = pivotLocal[0], py = pivotLocal[1], pz = pivotLocal[2];
        const double wx = worldRowMajor[0] * px + worldRowMajor[4] * py + worldRowMajor[8] * pz + worldRowMajor[12];
        const double wy = worldRowMajor[1] * px + worldRowMajor[5] * py + worldRowMajor[9] * pz + worldRowMajor[13];
        const double r = static_cast<double>(spinRadiusLocal) * maxScale;
        MarkWorldBoundsXYDouble(wx - r, wy - r, wx + r, wy + r);
    }

    void IncrementInstanceCount() noexcept { ++instanceCount_; }

    void Finalize() {
        if (!overflowCells_.empty()) {
            std::sort(overflowCells_.begin(), overflowCells_.end());
            overflowCells_.erase(std::unique(overflowCells_.begin(), overflowCells_.end()), overflowCells_.end());
        }
        finalized_ = true;
    }

    [[nodiscard]] bool IsCellOccupied(std::int32_t cx, std::int32_t cy) const noexcept {
        if (cx < -32768 || cx > 32767 || cy < -32768 || cy > 32767)
            return false;
        if (InDenseGrid(cx, cy)) {
            const std::size_t bx = static_cast<std::size_t>(cx + kGridHalf);
            const std::size_t by = static_cast<std::size_t>(cy + kGridHalf);
            const std::size_t idx = by * static_cast<std::size_t>(kGridSide) + bx;
            return (denseBits_[idx >> 5u] & (1u << (idx & 31u))) != 0u;
        }
        if (overflowCells_.empty())
            return false;
        const std::uint32_t key = PackCellKey(cx, cy);
        if (finalized_)
            return std::binary_search(overflowCells_.begin(), overflowCells_.end(), key);
        return std::find(overflowCells_.begin(), overflowCells_.end(), key) != overflowCells_.end();
    }

    [[nodiscard]] bool OverlapsFootprint(const NativeLodTileFootprint& tile) const noexcept {
        if (!tile.Valid())
            return false;
        const auto step = static_cast<std::int32_t>(tile.level);
        const std::int32_t maxX = tile.cellX + step; // exclusive
        const std::int32_t maxY = tile.cellY + step; // exclusive

        // Fast path: tile lies completely inside [-128, 127]^2.
        // Because cellX is divisible by level and 128 is divisible by 4/8/16/32,
        // all `level` bits of each row reside within a single uint32_t word.
        if (tile.cellX >= -kGridHalf && maxX <= kGridHalf &&
            tile.cellY >= -kGridHalf && maxY <= kGridHalf) {
            const std::uint32_t bx = static_cast<std::uint32_t>(tile.cellX + kGridHalf);
            const std::uint32_t by0 = static_cast<std::uint32_t>(tile.cellY + kGridHalf);
            const std::size_t wordCol = static_cast<std::size_t>(bx >> 5u);
            const std::uint32_t bitOff = bx & 31u;
            const std::uint32_t rowMask = (tile.level == 32u)
                ? 0xFFFFFFFFu
                : (((1u << tile.level) - 1u) << bitOff);
            for (std::uint32_t dy = 0u; dy < tile.level; ++dy) {
                const std::size_t wordIdx = static_cast<std::size_t>(by0 + dy) * 8u + wordCol;
                if ((denseBits_[wordIdx] & rowMask) != 0u)
                    return true;
            }
            return false;
        }

        // General path: check clipped dense portion, then overflow list.
        const std::int32_t dMinX = std::max(tile.cellX, -kGridHalf);
        const std::int32_t dMaxX = std::min(maxX, kGridHalf);
        const std::int32_t dMinY = std::max(tile.cellY, -kGridHalf);
        const std::int32_t dMaxY = std::min(maxY, kGridHalf);
        for (std::int32_t cy = dMinY; cy < dMaxY; ++cy) {
            for (std::int32_t cx = dMinX; cx < dMaxX; ++cx) {
                const std::size_t bx = static_cast<std::size_t>(cx + kGridHalf);
                const std::size_t by = static_cast<std::size_t>(cy + kGridHalf);
                const std::size_t idx = by * static_cast<std::size_t>(kGridSide) + bx;
                if ((denseBits_[idx >> 5u] & (1u << (idx & 31u))) != 0u)
                    return true;
            }
        }
        for (const std::uint32_t key : overflowCells_) {
            const auto ox = static_cast<std::int32_t>(static_cast<std::int16_t>(key >> 16u));
            const auto oy = static_cast<std::int32_t>(static_cast<std::int16_t>(key & 0xFFFFu));
            if (tile.ContainsCell(ox, oy))
                return true;
        }
        return false;
    }

    // Returns true iff this coverage is populated for a valid worldspace, the tile's
    // worldspace matches (when non-zero), the footprint is valid, and ZERO cooked
    // Nanite geometry touches any cell inside the tile footprint.
    [[nodiscard]] bool ShouldPreserveTile(std::optional<NativeLodTileFootprint> tile,
                                          std::uint32_t tileWorldspaceFormId = 0u) const noexcept {
        if (!IsValid() || !tile || !tile->Valid())
            return false;
        if (tileWorldspaceFormId != 0u && tileWorldspaceFormId != worldspaceFormId_)
            return false;
        return !OverlapsFootprint(*tile);
    }

    [[nodiscard]] bool ShouldPreserveTileName(std::string_view tileName) const noexcept {
        if (!IsValid())
            return false;
        const auto parsed = ParseNativeLodTileName(tileName);
        if (!parsed)
            return false;
        if (!worldEditorId_.empty() && !detail::EqualsAsciiIgnoreCase(parsed->worldName, worldEditorId_))
            return false;
        return !OverlapsFootprint(parsed->footprint);
    }

    [[nodiscard]] bool IsValid() const noexcept {
        return worldspaceFormId_ != 0u && (denseOccupiedCount_ > 0u || !overflowCells_.empty());
    }
    [[nodiscard]] std::uint32_t WorldspaceFormId() const noexcept { return worldspaceFormId_; }
    [[nodiscard]] std::string_view WorldEditorId() const noexcept { return worldEditorId_; }
    [[nodiscard]] std::uint32_t OccupiedCellCount() const noexcept {
        return denseOccupiedCount_ + static_cast<std::uint32_t>(overflowCells_.size());
    }
    [[nodiscard]] std::uint32_t InstanceCount() const noexcept { return instanceCount_; }

  private:
    [[nodiscard]] static constexpr bool InDenseGrid(std::int32_t cx, std::int32_t cy) noexcept {
        return cx >= -kGridHalf && cx < kGridHalf && cy >= -kGridHalf && cy < kGridHalf;
    }

    [[nodiscard]] static constexpr std::uint32_t PackCellKey(std::int32_t cx, std::int32_t cy) noexcept {
        return (static_cast<std::uint32_t>(static_cast<std::uint16_t>(cx)) << 16u) |
               static_cast<std::uint32_t>(static_cast<std::uint16_t>(cy));
    }

    void MarkWorldBoundsXYDouble(double minX, double minY, double maxX, double maxY) {
        if (!std::isfinite(minX) || !std::isfinite(minY) || !std::isfinite(maxX) || !std::isfinite(maxY))
            return;
        if (minX > maxX || minY > maxY)
            return;
        constexpr double kMaxWorld = 32768.0 * kCellSize;
        if (maxX < -kMaxWorld || minX >= kMaxWorld || maxY < -kMaxWorld || minY >= kMaxWorld)
            return;

        auto axisRange = [](double lo, double hi) noexcept -> std::pair<std::int32_t, std::int32_t> {
            constexpr double kInvCell = 1.0 / kCellSize;
            const double loCell = std::floor(lo * kInvCell);
            double hiCell = std::floor(hi * kInvCell);
            if (hi > lo && hi == hiCell * kCellSize)
                hiCell -= 1.0;
            const auto minC = static_cast<std::int32_t>(std::clamp(loCell, -32768.0, 32767.0));
            const auto maxC = static_cast<std::int32_t>(std::clamp(hiCell, -32768.0, 32767.0));
            return {minC, std::max(minC, maxC)};
        };

        const auto [minCx, maxCx] = axisRange(minX, maxX);
        const auto [minCy, maxCy] = axisRange(minY, maxY);
        extent_.Include(minX, minY, maxX, maxY);
        if ((maxCx - minCx) >= kMaxInstanceSpanCells || (maxCy - minCy) >= kMaxInstanceSpanCells) {
            const auto midCx = static_cast<std::int32_t>(std::clamp(std::floor(0.5 * (minX + maxX) / kCellSize), -32768.0, 32767.0));
            const auto midCy = static_cast<std::int32_t>(std::clamp(std::floor(0.5 * (minY + maxY) / kCellSize), -32768.0, 32767.0));
            MarkCell(midCx, midCy);
            return;
        }
        for (std::int32_t cy = minCy; cy <= maxCy; ++cy) {
            for (std::int32_t cx = minCx; cx <= maxCx; ++cx) {
                SetCellBit(cx, cy);
            }
        }
    }

    NativeLodExtent extent_;
    std::uint32_t worldspaceFormId_{};
    std::string worldEditorId_;
    std::array<std::uint32_t, static_cast<std::size_t>(kGridSide * kGridSide / 32)> denseBits_{};
    std::vector<std::uint32_t> overflowCells_;
    std::uint32_t denseOccupiedCount_{};
    std::uint32_t instanceCount_{};
    bool finalized_{true};
};

// Builds a finalized NativeLodTileCoverage directly from a cooked viewer::Scene (or any
// structurally matching test scene) without requiring any cache format changes.
template <class SceneT>
[[nodiscard]] std::shared_ptr<const NativeLodTileCoverage> BuildNativeLodTileCoverageFromScene(
    std::uint32_t worldspaceFormId, std::string worldEditorId, const SceneT& scene,
    std::uint32_t invalidCell = 0xFFFFFFFFu) {
    auto cov = std::make_shared<NativeLodTileCoverage>(worldspaceFormId, std::move(worldEditorId));
    for (const auto& inst : scene.instances) {
        cov->IncrementInstanceCount();
        if (inst.cellIndex != invalidCell) {
            cov->MarkCell(static_cast<std::int32_t>(inst.cellX), static_cast<std::int32_t>(inst.cellY));
        }
        static_assert(sizeof(inst.world) == 16u * sizeof(float));
        const float* worldMat = &inst.world.m[0][0];
        if (inst.assetIndex < scene.assets.size()) {
            const auto& asset = scene.assets[inst.assetIndex];
            cov->MarkTransformedAabb(asset.aabbMin, asset.aabbMax, worldMat);
            if (inst.spin.Active()) {
                float rSpin = 0.0f;
                const float* p = inst.spin.pivot;
                const bool pivotOk = std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
                if (pivotOk) {
                    const float* s = asset.boundingSphere;
                    if (std::isfinite(s[0]) && std::isfinite(s[1]) && std::isfinite(s[2]) &&
                        std::isfinite(s[3]) && s[3] > 0.0f) {
                        const float dx = s[0] - p[0], dy = s[1] - p[1], dz = s[2] - p[2];
                        rSpin = std::max(rSpin, std::sqrt(dx * dx + dy * dy + dz * dz) + s[3]);
                    }
                    if (std::isfinite(asset.aabbMin[0]) && std::isfinite(asset.aabbMin[1]) && std::isfinite(asset.aabbMin[2]) &&
                        std::isfinite(asset.aabbMax[0]) && std::isfinite(asset.aabbMax[1]) && std::isfinite(asset.aabbMax[2]) &&
                        asset.aabbMin[0] <= asset.aabbMax[0] && asset.aabbMin[1] <= asset.aabbMax[1] &&
                        asset.aabbMin[2] <= asset.aabbMax[2]) {
                        for (int k = 0; k < 8; ++k) {
                            const float cx = (k & 1) ? asset.aabbMax[0] : asset.aabbMin[0];
                            const float cy = (k & 2) ? asset.aabbMax[1] : asset.aabbMin[1];
                            const float cz = (k & 4) ? asset.aabbMax[2] : asset.aabbMin[2];
                            const float dx = cx - p[0], dy = cy - p[1], dz = cz - p[2];
                            rSpin = std::max(rSpin, std::sqrt(dx * dx + dy * dy + dz * dz));
                        }
                    }
                    if (rSpin > 0.0f)
                        cov->MarkSpinningSphere(p, rSpin, worldMat);
                }
            }
        } else {
            cov->MarkWorldBoundsXY(worldMat[12], worldMat[13], worldMat[12], worldMat[13]);
        }
    }
    if (scene.fx) {
        for (const auto& fi : scene.fx->instances) {
            cov->MarkCell(static_cast<std::int32_t>(fi.cellX), static_cast<std::int32_t>(fi.cellY));
            float rWorld = 0.0f;
            if (fi.fxAssetIndex < scene.fx->assets.size() && std::isfinite(fi.scale)) {
                const auto& fa = scene.fx->assets[fi.fxAssetIndex];
                if (std::isfinite(fa.boundsCenter[0]) && std::isfinite(fa.boundsCenter[1]) &&
                    std::isfinite(fa.boundsCenter[2]) && std::isfinite(fa.boundsRadius) && fa.boundsRadius > 0.0f) {
                    const float cDist = std::sqrt(fa.boundsCenter[0] * fa.boundsCenter[0] +
                                                  fa.boundsCenter[1] * fa.boundsCenter[1] +
                                                  fa.boundsCenter[2] * fa.boundsCenter[2]);
                    rWorld = (cDist + fa.boundsRadius) * std::abs(fi.scale);
                }
            }
            cov->MarkWorldBoundsXY(fi.pos[0] - rWorld, fi.pos[1] - rWorld, fi.pos[0] + rWorld, fi.pos[1] + rWorld);
        }
    }
    cov->Finalize();
    return cov;
}

// Pure draw-decision helper shared across exterior kNormal (0x00), depth prepass /
// kShadowMask (0x0C), water reflection (0x15), and 3D world map passes so all passes
// make the exact same preserve/suppress decision for a given tile.
enum class NativeObjectLodDecision : std::uint8_t {
    Passthrough = 0,       // Render mode is not suppressed (e.g. shadow pass, first-person)
    Suppress = 1,          // Suppress native object LOD (occupied/mixed, unknown, or forced)
    PreserveEmptyTile = 2, // Preserve native object LOD tile (empty Nanite footprint)
};

struct NativeObjectLodDrawQuery {
    bool passWouldSuppress{};
    bool forceVanillaSuppression{};
    std::uint32_t tileWorldspaceFormId{};
    std::optional<NativeLodTileFootprint> tile;
};

[[nodiscard]] inline NativeObjectLodDecision DecideNativeObjectLodDraw(
    const NativeLodTileCoverage* coverage, const NativeObjectLodDrawQuery& query) noexcept {
    if (!query.passWouldSuppress)
        return NativeObjectLodDecision::Passthrough;
    if (query.forceVanillaSuppression || !coverage || !coverage->IsValid())
        return NativeObjectLodDecision::Suppress;
    if (coverage->ShouldPreserveTile(query.tile, query.tileWorldspaceFormId))
        return NativeObjectLodDecision::PreserveEmptyTile;
    return NativeObjectLodDecision::Suppress;
}

// Thread-safe runtime registry mapping attached BGSDistantObjectBlock root NiNode*
// addresses to their BGSTerrainNode (worldspace, level, baseCellX, baseCellY) tiles,
// maintaining flat sorted pointer sets for fast Draw()-time lookup.
//
// - Never dereferences stored addresses (compares opaque uintptr_t values only).
// - Zero lock & zero ancestor walk when there are no empty or border blocks.
// - The highest registered ancestor owns the decision, including partial draws.
class NativeLodTileRegistry {
  public:
    static constexpr std::size_t kMaxLoggedTilesPerDataset = 32u;

    struct SyncReport {
        bool changed{};
        std::uint32_t worldspaceFormId{};
        std::uint32_t occupiedCells{};
        std::uint32_t instances{};
        std::uint32_t attachedForWorld{};
        std::uint32_t preservedForWorld{};
        std::uint32_t bordersForWorld{};
        std::vector<NativeLodTileFootprint> newlyPreservedTiles;
    };

    // Called from BGSDistantObjectBlock::{Attach,Prepare} / BGSQueuedObjectInitialLoad::Finish.
    // Returns the tile footprint once (up to kMaxLoggedTilesPerDataset per dataset) when this
    // attachment causes a new empty-footprint tile to be preserved.
    std::optional<NativeLodTileFootprint> OnBlockAttached(std::uintptr_t nodeAddr,
                                                          std::uint32_t worldspaceFormId,
                                                          std::optional<NativeLodTileFootprint> footprint) {
        if (!nodeAddr)
            return std::nullopt;
        if (!worldspaceFormId || !footprint || !footprint->Valid()) {
            OnBlockDetached(nodeAddr);
            return std::nullopt;
        }
        const std::unique_lock lock(gate_);
        if (const auto it = attachedBlocks_.find(nodeAddr); it != attachedBlocks_.end() &&
            it->second.worldspaceFormId == worldspaceFormId && it->second.footprint == *footprint)
            return std::nullopt;
        attachedBlocks_[nodeAddr] = {worldspaceFormId, *footprint, {}};
        std::vector<NativeLodTileFootprint> newly;
        RebuildLocked(&newly);
        for (const auto& fp : newly) {
            if (fp == *footprint)
                return fp;
        }
        return std::nullopt;
    }

    // Called from BGSDistantObjectBlock::Detach before the engine detaches the node.
    void OnBlockDetached(std::uintptr_t nodeAddr) {
        if (!nodeAddr)
            return;
        const std::unique_lock lock(gate_);
        if (attachedBlocks_.erase(nodeAddr) > 0u)
            RebuildLocked(nullptr);
    }

    // Called once per frame on the render thread in UpdateCull.
    // Lock-free no-op when coverage pointer and forceSuppress are unchanged.
    SyncReport SetCoverage(std::shared_ptr<const NativeLodTileCoverage> next, bool forceSuppress) {
        if (next.get() == publishedCoverageRaw_.load(std::memory_order_acquire) &&
            forceSuppress == publishedForceSuppress_.load(std::memory_order_acquire)) {
            return {};
        }
        const std::unique_lock lock(gate_);
        if (next.get() == coverage_.get() && forceSuppress == forceSuppress_) {
            publishedCoverageRaw_.store(coverage_.get(), std::memory_order_release);
            publishedForceSuppress_.store(forceSuppress_, std::memory_order_release);
            return {};
        }
        const bool coverageChanged = next.get() != coverage_.get();
        coverage_ = std::move(next);
        forceSuppress_ = forceSuppress;
        publishedCoverageRaw_.store(coverage_.get(), std::memory_order_release);
        publishedForceSuppress_.store(forceSuppress_, std::memory_order_release);

        if (coverageChanged) {
            loggedPreservedTiles_.clear();
            if (coverage_ && coverage_->IsValid()) {
                const std::uint32_t activeWorld = coverage_->WorldspaceFormId();
                std::erase_if(attachedBlocks_, [activeWorld](const auto& kv) {
                    return kv.second.worldspaceFormId != activeWorld;
                });
            }
        }

        SyncReport report;
        report.changed = true;
        if (coverage_ && coverage_->IsValid()) {
            report.worldspaceFormId = coverage_->WorldspaceFormId();
            report.occupiedCells = coverage_->OccupiedCellCount();
            report.instances = coverage_->InstanceCount();
        }
        RebuildLocked(&report.newlyPreservedTiles, &report.attachedForWorld, &report.preservedForWorld);
        report.bordersForWorld = borderCount_;
        return report;
    }

    [[nodiscard]] bool HasPreservedTiles() const noexcept {
        return hasPreserved_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool HasDrawCandidates() const noexcept {
        return hasCandidates_.load(std::memory_order_acquire);
    }

    // Evaluates an object LOD geometry's ancestor chain (ancestors[0] = geometry,
    // ancestors.back() = highest node below lodObjectRoot).
    // True permits the whole draw. A false result with a border permits only
    // independently verified components of this particular attached shape.
    [[nodiscard]] bool ShouldPreserveAncestors(std::span<const std::uintptr_t> ancestors,
                                               std::span<const std::string_view> ancestorNames = {},
                                               bool allowNameFallback = false,
                                               std::shared_ptr<NativeLodBorder>* border = nullptr) const noexcept {
        if (border) border->reset();
        if (!allowNameFallback && !HasDrawCandidates())
            return false;
        const std::shared_lock lock(gate_);
        if (forceSuppress_ || !coverage_ || !coverage_->IsValid())
            return false;
        for (std::size_t i = ancestors.size(); i > 0u; --i) {
            const std::uintptr_t addr = ancestors[i - 1u];
            if (detail::ContainsSortedAddr(suppressedRoots_, suppressedMin_, suppressedMax_, addr)) {
                if (border && borderCount_)
                    *border = attachedBlocks_.find(addr)->second.border;
                return false;
            }
            if (detail::ContainsSortedAddr(preservedRoots_, preservedMin_, preservedMax_, addr))
                return true;
        }
        if (allowNameFallback) {
            for (std::size_t i = ancestorNames.size(); i > 0u; --i) {
                const auto name = ancestorNames[i - 1u];
                if (name.empty())
                    continue;
                if (ParseNativeLodTileName(name).has_value())
                    return coverage_->ShouldPreserveTileName(name);
            }
        }
        return false;
    }

    void ClearForTests() {
        const std::unique_lock lock(gate_);
        attachedBlocks_.clear();
        coverage_.reset();
        forceSuppress_ = false;
        publishedCoverageRaw_.store(nullptr, std::memory_order_release);
        publishedForceSuppress_.store(false, std::memory_order_release);
        preservedRoots_.clear();
        suppressedRoots_.clear();
        loggedPreservedTiles_.clear();
        preservedMin_ = suppressedMin_ = UINTPTR_MAX;
        preservedMax_ = suppressedMax_ = 0u;
        hasPreserved_.store(false, std::memory_order_release);
        borderCount_ = 0;
        hasCandidates_.store(false, std::memory_order_release);
    }

  private:
    struct AttachedBlock {
        std::uint32_t worldspaceFormId{};
        NativeLodTileFootprint footprint;
        std::shared_ptr<NativeLodBorder> border;
    };

    void RebuildLocked(std::vector<NativeLodTileFootprint>* outNewlyPreserved,
                       std::uint32_t* outAttachedForWorld = nullptr,
                       std::uint32_t* outPreservedForWorld = nullptr) {
        preservedRoots_.clear();
        suppressedRoots_.clear();
        preservedMin_ = suppressedMin_ = UINTPTR_MAX;
        preservedMax_ = suppressedMax_ = 0u;
        std::uint32_t attachedForWorld = 0u;
        std::uint32_t preservedForWorld = 0u;
        borderCount_ = 0;

        if (!forceSuppress_ && coverage_ && coverage_->IsValid()) {
            const std::uint32_t activeWorld = coverage_->WorldspaceFormId();
            for (auto& [addr, info] : attachedBlocks_) {
                if (info.worldspaceFormId != activeWorld) {
                    info.border.reset();
                    suppressedRoots_.push_back(addr);
                    continue;
                }
                ++attachedForWorld;
                const NativeObjectLodDrawQuery q{
                    .passWouldSuppress = true,
                    .forceVanillaSuppression = forceSuppress_,
                    .tileWorldspaceFormId = info.worldspaceFormId,
                    .tile = info.footprint,
                };
                if (DecideNativeObjectLodDraw(coverage_.get(), q) == NativeObjectLodDecision::PreserveEmptyTile) {
                    info.border.reset();
                    preservedRoots_.push_back(addr);
                    ++preservedForWorld;
                    if (outNewlyPreserved && loggedPreservedTiles_.size() < kMaxLoggedTilesPerDataset &&
                        std::find(loggedPreservedTiles_.begin(), loggedPreservedTiles_.end(), info.footprint) ==
                            loggedPreservedTiles_.end()) {
                        loggedPreservedTiles_.push_back(info.footprint);
                        outNewlyPreserved->push_back(info.footprint);
                    }
                } else {
                    if (auto extent = coverage_->BorderExtent(info.footprint)) {
                        if (!info.border || info.border->extent != *extent)
                            info.border = std::make_shared<NativeLodBorder>(info.footprint, *extent);
                        ++borderCount_;
                    } else {
                        info.border.reset();
                    }
                    suppressedRoots_.push_back(addr);
                }
            }
        } else {
            for (auto& [addr, info] : attachedBlocks_) {
                info.border.reset();
                suppressedRoots_.push_back(addr);
            }
        }

        std::sort(preservedRoots_.begin(), preservedRoots_.end());
        preservedRoots_.erase(std::unique(preservedRoots_.begin(), preservedRoots_.end()), preservedRoots_.end());
        std::sort(suppressedRoots_.begin(), suppressedRoots_.end());
        suppressedRoots_.erase(std::unique(suppressedRoots_.begin(), suppressedRoots_.end()), suppressedRoots_.end());

        if (!preservedRoots_.empty()) {
            preservedMin_ = preservedRoots_.front();
            preservedMax_ = preservedRoots_.back();
        }
        if (!suppressedRoots_.empty()) {
            suppressedMin_ = suppressedRoots_.front();
            suppressedMax_ = suppressedRoots_.back();
        }
        hasPreserved_.store(!preservedRoots_.empty(), std::memory_order_release);
        hasCandidates_.store(!preservedRoots_.empty() || borderCount_ != 0, std::memory_order_release);
        if (outAttachedForWorld)
            *outAttachedForWorld = attachedForWorld;
        if (outPreservedForWorld)
            *outPreservedForWorld = preservedForWorld;
    }

    mutable std::shared_mutex gate_;
    std::unordered_map<std::uintptr_t, AttachedBlock> attachedBlocks_;
    std::shared_ptr<const NativeLodTileCoverage> coverage_;
    bool forceSuppress_{};
    std::atomic<const NativeLodTileCoverage*> publishedCoverageRaw_{};
    std::atomic<bool> publishedForceSuppress_{};
    std::vector<std::uintptr_t> preservedRoots_;
    std::vector<std::uintptr_t> suppressedRoots_;
    std::uintptr_t preservedMin_{UINTPTR_MAX}, preservedMax_{0u};
    std::uintptr_t suppressedMin_{UINTPTR_MAX}, suppressedMax_{0u};
    std::atomic<bool> hasPreserved_{false};
    std::atomic<bool> hasCandidates_{false};
    std::uint32_t borderCount_{};
    std::vector<NativeLodTileFootprint> loggedPreservedTiles_;
};

} // namespace snan::skse
