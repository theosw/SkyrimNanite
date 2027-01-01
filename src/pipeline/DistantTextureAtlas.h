#pragma once
#include "world/BsaReader.h"
#include <array>
#include <d3d11.h>
#include <functional>
#include <span>
#include <unordered_map>
#include <utility>
#include <wrl/client.h>

namespace snan::pipeline
{
using Microsoft::WRL::ComPtr;
inline constexpr uint32_t kAtlasBankSize = D3D11_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION;
inline constexpr uint32_t kMaxAtlasSlices = 2 * kAtlasBankSize;
using AtlasViews = std::array<ComPtr<ID3D11ShaderResourceView>, 2>;
enum class AtlasKind : uint32_t
{
    Diffuse,
    Normal
};
enum class AtlasFormat : uint32_t
{
    RGBA8 = 0,
    BC3 = 1
};
struct AtlasOptions
{
    uint32_t sliceSize = 256, maxSlices = kAtlasBankSize; // Includes one global fallback at slice zero.
    AtlasKind kind = AtlasKind::Diffuse;
    AtlasFormat format = AtlasFormat::RGBA8;
    std::span<const std::string> grassCandidates{}; // Normalized grass-only paths, scoped to this bake.
    // Grass-only paths with any UV range. Cropped only when they carry the marker
    // that makes the grass shader itself read the upper half.
    std::span<const std::string> grassOnly{};
    // One entry per consumer. A zero threshold signals another use of this diffuse alpha.
    std::span<const std::pair<std::string, float>> diffuseTests{};
    // One per foliage consumer, including repeated paths. A non-foliage use vetoes DDS mip reuse.
    std::span<const std::string> foliageUses{};
    // Registered city panels only. Unknown texture sheets keep their authored layout.
    bool cityBuildings = false;
    // Optional new directory for verified archived inputs used by the native city proxies.
    std::filesystem::path nativeCityStage{};
    // One entry per proven opaque original use of a registered landscape diffuse.
    // A missing proof, an extra consumer or a shared cutout retains the old policy.
    std::span<const std::string> opaqueLandscapeUses{};
    // Paths done and in total. Called from the worker threads.
    std::function<void(size_t, size_t)> progress{};
    // Textures prepared side by side. Zero uses every logical processor.
    unsigned threads = 0;
    // Dedicated Virtual Terrain atlas. Its shader consumes RGB only, independent of path.
    bool terrainRGB = false;
};
// Optional cooker-only record of indirect inputs and staged overrides.
// Accumulates across bakes for one profile. SATL and the runtime stay unchanged.
struct AtlasDependencies
{
    std::vector<std::string> inputs, staged;
    void UpdateProfilePaths(std::vector<std::string> &paths) const;
};
// Optional cooker-only index, separate from the runtime SATL format.
struct AtlasReuse
{
    std::filesystem::path previousAtlas, previousIndex, outputIndex;
    size_t hits{}, identityHits{};
    bool fastSources = false;
    // Write the finished atlas here directly. The returned atlas then has its paths but no texels.
    std::filesystem::path output;
    // With `output`: write it as a season of previousAtlas, which must be the same file one folder up
    // once the season's folder is in place. Stores only the slices that differ, like SaveShared().
    bool season = false;
    // With `output`: an atlas equal to the previous one becomes a hard link to it. Only for a private
    // cache whose older build is deleted afterwards.
    bool link = false;
    size_t written{}; // Slices stored in `output`.
    // Optional earlier season folder. Only its private slices are candidates.
    std::filesystem::path previousSeason;
};
struct SnanTextureAtlas
{
    uint32_t sliceSize{};
    AtlasKind kind{};
    AtlasFormat format = AtlasFormat::RGBA8;
    // Slice-major, tight rows (RGBA8 texels or BC3 16-byte 4x4 blocks), largest mip first down to 1x1.
    std::vector<std::string> paths;
    std::vector<uint8_t> pixels;
    uint32_t FindSlice(std::string_view path) const;
    size_t TexelBytes() const; // Also for an atlas that was written without keeping its texels.
    void Save(const std::filesystem::path &path) const;
    // For a season folder inside a world's folder. Stores only the slices that differ from the
    // same file one folder up, and returns their number. Load puts the full atlas back together.
    size_t SaveShared(const std::filesystem::path &path) const;
    static SnanTextureAtlas Load(const std::filesystem::path &path);
    // Views retain their textures. The second view is null for single-array caches.
    // half leaves out the largest level, which holds three quarters of the memory.
    [[nodiscard]] AtlasViews UploadToD3D11TextureArrays(ID3D11Device *device, bool half = false) const;
    void UploadToD3D11TextureArray(ID3D11Device *device, ComPtr<ID3D11Texture2D> &outTex,
                                   ComPtr<ID3D11ShaderResourceView> &outSrv) const;

  private:
    mutable std::unordered_map<std::string, uint32_t> lookup_;
    mutable size_t lookupBuiltCount_{};
};

// Construct only after validating all consumers of the original SATL (including
// grass.slod). The private upload buffer can reuse its storage for BC1 color.
// File indices and the on-disk format remain unchanged.
class AtlasUpload
{
  public:
    AtlasUpload() = default;
    // rgbOnly is indexed by SATL slice. Set a byte only if every consumer
    // reads RGB alone. An empty mask preserves the original diffuse contract.
    // Auto half size groups cutouts into a full-size bank before slice IDs are published.
    explicit AtlasUpload(SnanTextureAtlas &&source, std::span<const uint8_t> rgbOnly = {},
                         std::span<const uint8_t> keepFull = {});
    [[nodiscard]] std::span<const uint32_t> FileOrder(unsigned bank) const { return order_.at(bank); }
    [[nodiscard]] AtlasViews Upload(ID3D11Device *device, bool half = false) const;
    [[nodiscard]] const auto &Paths() const noexcept { return source_.paths; }
    [[nodiscard]] bool Remapped() const noexcept { return !remap_.empty(); }
    [[nodiscard]] uint32_t DeviceSlice(uint32_t fileSlice) const
    {
        return Remapped() ? remap_.at(fileSlice) : fileSlice;
    }
    [[nodiscard]] size_t BytesSaved() const noexcept { return saved_; }
    [[nodiscard]] size_t TexelBytes() const noexcept { return source_.pixels.size() - saved_; }
    // Active-grid alpha casters can ask for a path after scene upload.
    // A slice that lost alpha must leave those draws with Skyrim.
    [[nodiscard]] bool DroppedAlpha(uint32_t fileSlice) const { return !dropped_.empty() && dropped_.at(fileSlice); }

  private:
    SnanTextureAtlas source_;
    std::array<std::vector<uint32_t>, 2> order_;
    std::vector<uint32_t> remap_;
    std::vector<uint8_t> dropped_;
    std::array<bool, 2> bc1_{};
    std::array<bool, 2> fullSize_{};
    size_t saved_{};
};

ComPtr<ID3D11Device> CreateAtlasDevice();
// The part of an ordinary texture that a bake with this slice size leaves out.
world::VirtualFileSystem::OmitRange UnusedLevels(uint32_t sliceSize);
// Diffuse RGB from a complete DDS chain's authored 1x1 level. Return 0 for an
// unsupported source, or 0xffBBGGRR in the same UNORM space as the terrain.
uint32_t ReadOpaqueDiffuseTail(std::span<const uint8_t> bytes);
// The same average for a surface that ignores alpha, such as snow with height in that channel.
uint32_t ReadDiffuseTail(std::span<const uint8_t> bytes);
// Modulate a packed 0xffBBGGRR diffuse tail color by an RGB tint in [0, 1] (e.g. SnowLODMaterialHD SinglePassColor).
uint32_t ScaleDiffuseTail(uint32_t color, std::array<float, 3> tint) noexcept;
// Community Shaders' test for complex grass: the first texel of the last row is
// a unit normal. Reads one texel per texture. Results follow the input order.
// Sets `unread` if a file is there but could not be read.
std::vector<bool> FindComplexGrass(const world::VirtualFileSystem &vfs, std::span<const std::string> paths,
                                   bool *unread = nullptr);
// Makes devices and shaders for the bakes to come, so that the first ones need not wait for the driver.
// Can run beside them.
void PrepareAtlasDevices(unsigned count);
SnanTextureAtlas BakeDistantTextureAtlas(const world::VirtualFileSystem &vfs, std::span<const std::string> paths,
                                         const AtlasOptions &options = {}, const world::VirtualFileSystem *fallback = nullptr,
                                         AtlasReuse *reuse = nullptr, AtlasDependencies *dependencies = nullptr);
} // namespace snan::pipeline
