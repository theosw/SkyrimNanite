#include "FxCatalog.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <xxhash.h>

namespace snan::world {
namespace {

constexpr std::array<char, 4> kSfxMagic{'S', 'F', 'X', '1'};
constexpr uint32_t kSfxVersion = 1u;

std::string normalizeLower(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (char c : input) {
        if (c == '/') c = '\\';
        else c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        out.push_back(c);
    }
    return out;
}

template <class T>
void writePod(std::vector<uint8_t>& buf, const T& value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    buf.insert(buf.end(), bytes, bytes + sizeof(T));
}

template <class T>
void writeVec(std::vector<uint8_t>& buf, const std::vector<T>& vec) {
    if (vec.empty()) return;
    const auto* bytes = reinterpret_cast<const uint8_t*>(vec.data());
    buf.insert(buf.end(), bytes, bytes + vec.size() * sizeof(T));
}

template <class T>
T readPod(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos + sizeof(T) > buf.size()) throw std::runtime_error("Truncated world.sfx");
    T v{};
    std::memcpy(&v, buf.data() + pos, sizeof(T));
    pos += sizeof(T);
    return v;
}

template <class T>
void readVec(const std::vector<uint8_t>& buf, size_t& pos, size_t count, std::vector<T>& out) {
    const size_t bytes = count * sizeof(T);
    if (count > 0 && (bytes / sizeof(T) != count || pos + bytes > buf.size()))
        throw std::runtime_error("Truncated world.sfx array");
    out.resize(count);
    if (bytes) std::memcpy(out.data(), buf.data() + pos, bytes);
    pos += bytes;
}

bool hasAnySubstring(std::string_view haystack, std::span<const std::string_view> needles) noexcept {
    for (auto n : needles) {
        if (haystack.find(n) != std::string_view::npos) return true;
    }
    return false;
}

} // namespace

DistantFxKind ClassifyDistantFxPath(std::string_view rawPath) noexcept {
    if (rawPath.empty()) return DistantFxKind::None;
    const std::string p = normalizeLower(rawPath);
    if (!p.ends_with(".nif")) return DistantFxKind::None;
    const size_t slash = p.find_last_of('\\');
    const std::string_view file = slash == std::string_view::npos ? std::string_view(p)
                                                                  : std::string_view(p).substr(slash + 1);
    // Hard-reject atmospheric fog, mist, smoke, spray, steam, snow ribbons, clouds,
    // birds, fish, insects, light beams, decals, and markers before checking allowlist.
    static constexpr auto kDeny = std::to_array<std::string_view>({
        "mist", "fog", "smoke", "spray", "steam", "vapor", "dust", "snow", "cloud",
        "sunbeam", "godray", "beam", "ray", "haze", "heat", "aurora",
        "bird", "hawk", "bat", "moth", "butterfly", "fish", "salmon", "insect", "fly",
        "spark", "cinder", "ambient", "marker", "windowglow", "portal", "rift",
        "web", "cobweb", "decal", "splatter", "blood", "puddle", "ripple", "splash", "foamring",
        "blowingleaves", "falling", "drips", "drip", "bubble", "lightshaft", "wisps", "wisp",
    });
    static constexpr auto kDenyExtra = std::to_array<std::string_view>({
        "candle", "sconce", "torch", "lantern", "chandelier"
    });
    static constexpr auto kDenyDirs = std::to_array<std::string_view>({
        "\\markers\\", "\\sky\\", "\\ambient\\"
    });
    // This is the modeled foam skirt without mist. Keep the general mist
    // exclusion, including for other waterfalls and their spray variants.
    if (p == "meshes\\effects\\fxwaterfallskirtslopenomist.nif")
        return DistantFxKind::Waterfall;
    if (hasAnySubstring(file, kDeny) || hasAnySubstring(p, kDenyDirs))
        return DistantFxKind::None;

    // Nolvus keeps the round WindowGlow panes on the HD proxy itself.
    // Other LODs, including the city-wide glow proxy, stay excluded.
    if (p == "meshes\\architecture\\whiterun\\wrbuildings\\wrcastlemainbuilding01_hdlod.nif" ||
        (p.starts_with("meshes\\architecture\\whiterun\\wrbuildings\\wrcastle") && !file.contains("lod")) ||
        (p.starts_with("meshes\\architecture\\riften\\rt") && !file.contains("lod")))
        return DistantFxKind::Window;
    if (p == "meshes\\clutter\\common\\candlelanternwithcandle01.nif" ||
        (p.starts_with("meshes\\clutter\\ruins\\ruinsfloorcandlelamp") &&
         (file.ends_with("on.nif") || file.ends_with("on02.nif"))))
        return DistantFxKind::Lamp;
    if (hasAnySubstring(file, kDenyExtra)) return DistantFxKind::None;

    if (p == "meshes\\architecture\\solitude\\clutter\\slighthousefire.nif" ||
        p == "meshes\\effects\\fxsolitudelighthouseglow.nif" ||
        p == "meshes\\effects\\mgmagicfirepillar01.nif" ||
        p == "meshes\\effects\\mgmagicfirepillarsmall.nif" ||
        p.ends_with("\\clutter\\giant\\giantcampfire01burning.nif") ||
        p.ends_with("\\clutter\\giant\\giantcampfire01burningnoland.nif"))
        return DistantFxKind::FireGlow;
    if (p == "meshes\\effects\\fxcreekflatlong01.nif" ||
        p == "meshes\\effects\\mxcreekflatlong01.nif" ||
        p == "meshes\\effects\\mxtundrastreamtransition01.nif" ||
        p.ends_with("\\water\\tundrastreamtransition01.nif"))
        return DistantFxKind::Rapids;
    if (file.starts_with("fxwaterfall") || file.contains("waterfall"))
        return DistantFxKind::Waterfall;
    if (file.starts_with("fxrapids") || file.contains("rapidsfalls") || file.contains("rapidsring"))
        return DistantFxKind::Rapids;
    if (file.starts_with("fxfire") ||
        (file.starts_with("campfire") && (file.contains("burning") || file.contains("embers") || file.contains("fire"))) ||
        file.contains("bonfire") ||
        (file.contains("brazier") && (file.contains("fire") || file.contains("lit") || file.contains("burning"))))
        return DistantFxKind::Fire;
    return DistantFxKind::None;
}

bool IsEligibleDistantFxPath(std::string_view normalizedPath) noexcept {
    return ClassifyDistantFxPath(normalizedPath) != DistantFxKind::None;
}

bool IsDisallowedFxTexturePath(std::string_view rawPath) noexcept {
    if (rawPath.empty()) return true;
    const std::string p = normalizeLower(rawPath);
    if (!p.ends_with(".dds")) return true;
    const size_t slash = p.find_last_of('\\');
    const std::string_view file = slash == std::string_view::npos ? std::string_view(p)
                                                                  : std::string_view(p).substr(slash + 1);
    if (file == "blank.dds" || file == "null.dds" || file == "black.dds") return true;
    if (file.ends_with("_n.dds") || file.ends_with("_msn.dds")) return true;
    static constexpr auto kDenyTex = std::to_array<std::string_view>({
        "smoke", "steam", "mist", "fog", "cloud", "dust", "refract", "distort",
        "haze", "heat", "normal", "ripple", "splash", "spray", "snowflake"
    });
    if (hasAnySubstring(file, kDenyTex)) return true;
    // Ash, but not "flash": GlowSlightFlash is the glow around the usual fire.
    for (size_t at = file.find("ash"); at != std::string_view::npos; at = file.find("ash", at + 1))
        if (at < 2 || file.substr(at - 2, 2) != "fl") return true;
    return false;
}

void SaveFxCatalog(const std::filesystem::path& file, const FxCatalog& catalog) {
    if (catalog.textureSize == 0 || catalog.textureSize > 512 || (catalog.textureSize & (catalog.textureSize - 1)) != 0)
        throw std::invalid_argument("Invalid FxCatalog textureSize");
    const size_t texBytes = size_t(catalog.textureSize) * catalog.textureSize * 4u;
    if (catalog.textures.size() > 255u)
        throw std::invalid_argument("Too many FxCatalog textures (max 255)");
    for (const auto& t : catalog.textures) {
        if (t.path.empty() || t.path.size() > 2048 || t.rgba.size() != texBytes)
            throw std::invalid_argument("Invalid FxCatalog texture slice");
    }
    for (const auto& m : catalog.materials) {
        if (m.sourceSlice > catalog.textures.size() || m.greyscaleSlice > catalog.textures.size())
            throw std::invalid_argument("FxMaterial texture slice out of range");
    }
    for (const auto& sm : catalog.submeshes) {
        if (sm.materialIndex >= catalog.materials.size() ||
            sm.vertexOffset + sm.vertexCount > catalog.vertices.size() ||
            sm.indexOffset + sm.indexCount > catalog.indices.size() ||
            (sm.indexCount % 3u) != 0u || sm.indexCount == 0u)
            throw std::invalid_argument("Invalid FxSubmesh ranges");
    }
    for (const auto& a : catalog.assets) {
        if (a.firstSubmesh + a.submeshCount > catalog.submeshes.size() || a.submeshCount == 0u)
            throw std::invalid_argument("Invalid FxAsset submesh range");
    }
    for (const auto& inst : catalog.instances) {
        if (inst.fxAssetIndex >= catalog.assets.size() || !std::isfinite(inst.scale) || inst.scale <= 0.f)
            throw std::invalid_argument("Invalid FxInstance");
    }

    std::vector<uint8_t> payload;
    payload.reserve(64 + catalog.textures.size() * (texBytes + 64) +
                    catalog.vertices.size() * sizeof(FxVertex) +
                    catalog.indices.size() * sizeof(uint32_t) +
                    catalog.instances.size() * sizeof(FxInstance));

    writePod(payload, catalog.textureSize);
    writePod(payload, static_cast<uint32_t>(catalog.textures.size()));
    writePod(payload, static_cast<uint32_t>(catalog.materials.size()));
    writePod(payload, static_cast<uint32_t>(catalog.vertices.size()));
    writePod(payload, static_cast<uint32_t>(catalog.indices.size()));
    writePod(payload, static_cast<uint32_t>(catalog.submeshes.size()));
    writePod(payload, static_cast<uint32_t>(catalog.assets.size()));
    writePod(payload, static_cast<uint32_t>(catalog.instances.size()));

    for (const auto& t : catalog.textures) {
        writePod(payload, static_cast<uint32_t>(t.path.size()));
        payload.insert(payload.end(), t.path.begin(), t.path.end());
        payload.insert(payload.end(), t.rgba.begin(), t.rgba.end());
    }
    writeVec(payload, catalog.materials);
    writeVec(payload, catalog.vertices);
    writeVec(payload, catalog.indices);
    writeVec(payload, catalog.submeshes);
    writeVec(payload, catalog.assets);
    writeVec(payload, catalog.instances);

    const uint64_t digest = XXH64(payload.data(), payload.size(), catalog.loadOrderHash ^ catalog.worldspaceFormId);

    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open world.sfx for writing: " + file.string());
    out.write(kSfxMagic.data(), 4);
    out.write(reinterpret_cast<const char*>(&kSfxVersion), 4);
    out.write(reinterpret_cast<const char*>(&catalog.loadOrderHash), 8);
    out.write(reinterpret_cast<const char*>(&catalog.worldspaceFormId), 4);
    out.write(reinterpret_cast<const char*>(&digest), 8);
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    if (!out.good()) throw std::runtime_error("Failed writing world.sfx: " + file.string());
}

FxCatalog LoadFxCatalog(const std::filesystem::path& file, uint64_t expectedHash, uint32_t expectedWorld) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open world.sfx: " + file.string());
    const auto sz = in.tellg();
    if (sz < 28 || sz > 256ll * 1024 * 1024)
        throw std::runtime_error("Invalid world.sfx file size");
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(raw.data()), sz))
        throw std::runtime_error("Failed reading world.sfx");

    if (std::memcmp(raw.data(), kSfxMagic.data(), 4) != 0)
        throw std::runtime_error("Invalid world.sfx magic");
    size_t pos = 4;
    const uint32_t version = readPod<uint32_t>(raw, pos);
    const uint64_t orderHash = readPod<uint64_t>(raw, pos);
    const uint32_t worldId = readPod<uint32_t>(raw, pos);
    const uint64_t storedDigest = readPod<uint64_t>(raw, pos);
    if (version != kSfxVersion || orderHash != expectedHash || worldId != expectedWorld)
        throw std::runtime_error("world.sfx version, load order, or worldspace mismatch");

    const size_t payloadStart = pos;
    const uint64_t actualDigest = XXH64(raw.data() + payloadStart, raw.size() - payloadStart, orderHash ^ worldId);
    if (actualDigest != storedDigest)
        throw std::runtime_error("Corrupt world.sfx checksum");

    FxCatalog out;
    out.loadOrderHash = orderHash;
    out.worldspaceFormId = worldId;
    out.textureSize = readPod<uint32_t>(raw, pos);
    if (out.textureSize == 0 || out.textureSize > 512 || (out.textureSize & (out.textureSize - 1)) != 0)
        throw std::runtime_error("Invalid world.sfx textureSize");
    const uint32_t texCount = readPod<uint32_t>(raw, pos);
    const uint32_t matCount = readPod<uint32_t>(raw, pos);
    const uint32_t vertCount = readPod<uint32_t>(raw, pos);
    const uint32_t idxCount = readPod<uint32_t>(raw, pos);
    const uint32_t subCount = readPod<uint32_t>(raw, pos);
    const uint32_t assetCount = readPod<uint32_t>(raw, pos);
    const uint32_t instCount = readPod<uint32_t>(raw, pos);
    if (texCount > 255u || matCount > 65536u || vertCount > 4000000u || idxCount > 12000000u ||
        subCount > 65536u || assetCount > 65536u || instCount > 262144u)
        throw std::runtime_error("Unbounded world.sfx counts");

    const size_t texBytes = size_t(out.textureSize) * out.textureSize * 4u;
    out.textures.resize(texCount);
    for (uint32_t i = 0; i < texCount; ++i) {
        const uint32_t pathLen = readPod<uint32_t>(raw, pos);
        if (pathLen == 0 || pathLen > 2048 || pos + pathLen + texBytes > raw.size())
            throw std::runtime_error("Truncated world.sfx texture entry");
        out.textures[i].path.assign(reinterpret_cast<const char*>(raw.data() + pos), pathLen);
        pos += pathLen;
        out.textures[i].rgba.assign(raw.data() + pos, raw.data() + pos + texBytes);
        pos += texBytes;
    }
    readVec(raw, pos, matCount, out.materials);
    readVec(raw, pos, vertCount, out.vertices);
    readVec(raw, pos, idxCount, out.indices);
    readVec(raw, pos, subCount, out.submeshes);
    readVec(raw, pos, assetCount, out.assets);
    readVec(raw, pos, instCount, out.instances);
    if (pos != raw.size())
        throw std::runtime_error("Unexpected trailing bytes in world.sfx");

    for (const auto& m : out.materials) {
        if (m.sourceSlice > out.textures.size() || m.greyscaleSlice > out.textures.size())
            throw std::runtime_error("Invalid world.sfx material texture slice");
    }
    for (const auto& sm : out.submeshes) {
        if (sm.materialIndex >= out.materials.size() ||
            sm.vertexOffset + sm.vertexCount > out.vertices.size() ||
            sm.indexOffset + sm.indexCount > out.indices.size() ||
            (sm.indexCount % 3u) != 0u || sm.indexCount == 0u)
            throw std::runtime_error("Invalid world.sfx submesh");
    }
    for (const auto& a : out.assets) {
        if (a.firstSubmesh + a.submeshCount > out.submeshes.size() || a.submeshCount == 0u)
            throw std::runtime_error("Invalid world.sfx asset");
    }
    for (const auto& inst : out.instances) {
        if (inst.fxAssetIndex >= out.assets.size() || !std::isfinite(inst.scale) || inst.scale <= 0.f)
            throw std::runtime_error("Invalid world.sfx instance");
    }
    return out;
}

} // namespace snan::world
