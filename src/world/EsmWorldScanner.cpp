#include "EsmWorldScanner.h"
#include "SeasonalGrass.h"
#include "LandSurface.h"
#include "Mo2Profile.h"
#include "BsaReader.h"
#include "EnableParents.h"
#include "Inflate.h"
#include "core/Parallel.h"
#include "core/MappedFile.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <format>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <miniz.h>
#include <xxhash.h>

namespace snan::world {
bool IsAmbientFlightMesh(std::string_view path) noexcept {
    // Rigid flight controllers are lost in the static draw. Classify the model,
    // not the plugin, EDID or a substring like "hawk" (also on shields and murals).
    if (!path.ends_with(".nif")) return false;
    const auto file = path.substr(path.find_last_of('\\') + 1);
    if (file.starts_with("fxbird") || file.starts_with("birdflock") || file.starts_with("flyingcrow") ||
        file.starts_with("fxtg09nocturnalbirds") || file.starts_with("sky_seagull") ||
        file.starts_with("fchawknonest") || file.starts_with("fchawkwithnest") ||
        file == "dlc1skullhawknonest.nif" || file == "terncritter.nif") return true;

    // Includes nested replacers. Leave nests, beehives, ingredients, dead
    // containers and jar displays in the critters directory intact.
    const bool critter = path.contains("\\critters\\");
    if (critter && (file.starts_with("smallbird") || file.starts_with("ravenstatic0") ||
                    file.starts_with("ravenstaticghost") || file.starts_with("crittermoth") ||
                    file == "firefly.nif" || file == "ancestormoth.nif")) return true;
    if (critter || path.contains("\\actors\\ambient\\") || path.contains("\\skybirds\\") ||
        path.contains("\\birds of skyrim\\") || path.contains("\\birdsofskyrim\\")) {
        for (std::string_view name : {"bird", "hawk", "crow", "raven", "eagle", "seagull", "flock", "bat"}) {
            if (!file.starts_with(name)) continue;
            const auto suffix = file.substr(name.size(), file.size() - name.size() - 4);
            if (suffix.starts_with("fly") || suffix.starts_with("flock") || suffix.starts_with("circle") ||
                suffix.find_first_not_of("0123456789_-") == suffix.npos) return true;
        }
    }
    return false;
}

namespace {
namespace fs = std::filesystem;
using Bytes = std::span<const uint8_t>;
std::string utf8(const fs::path& path) {
    const auto text = path.u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}
constexpr uint32_t tag(const char (&s)[5]) {
    return uint32_t(s[0]) | (uint32_t(s[1]) << 8) | (uint32_t(s[2]) << 16) | (uint32_t(s[3]) << 24);
}
template<class T> T field(Bytes bytes, size_t offset = 0) {
    if (offset > bytes.size() || sizeof(T) > bytes.size() - offset) throw std::runtime_error("Truncated field");
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}
std::string str(Bytes bytes) {
    const auto end = std::find(bytes.begin(), bytes.end(), 0);
    return {bytes.begin(), end};
}
std::string lowerText(std::string_view s) {
    std::string out(s);
    for (auto& c : out) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return out;
}
template<class F> void subrecords(Bytes bytes, F&& visit) {
    std::optional<uint32_t> extended;
    while (!bytes.empty()) {
        const auto id = field<uint32_t>(bytes);
        uint32_t size = field<uint16_t>(bytes, 4);
        bytes = bytes.subspan(6);
        if (id == tag("XXXX")) {
            if (size != 4 || extended) throw std::runtime_error("Bad XXXX length");
            extended = field<uint32_t>(bytes);
            bytes = bytes.subspan(4);
            continue;
        }
        if (extended) size = *extended;
        extended.reset();
        if (size > bytes.size()) throw std::runtime_error("Truncated subrecord");
        visit(id, bytes.first(size));
        bytes = bytes.subspan(size);
    }
    if (extended) throw std::runtime_error("Dangling XXXX length");
}
struct Header {
    float version{};
    uint32_t recordCount{}, nextObject{};
    std::vector<std::string> masters;
};
Header header(Bytes bytes) {
    Header h;
    bool found = false;
    subrecords(bytes, [&](uint32_t id, Bytes v) {
        if (id == tag("HEDR")) {
            h.version = field<float>(v);
            h.recordCount = field<uint32_t>(v, 4);
            h.nextObject = field<uint32_t>(v, 8);
            found = true;
        }
        if (id == tag("MAST")) h.masters.push_back(str(v));
    });
    if (!found) throw std::runtime_error("Missing HEDR");
    return h;
}

struct Slot {
    uint32_t prefix;
    bool light;
};
struct ParentSource {
    EnableParent control;
    uint32_t upstream{};
    bool opposite{}, actor{};
    uint32_t winningSlot{};
    enum class State { unseen, unresolved, resolved } state{State::unseen};
};
struct Ref {
    WorldInstance instance;
    uint32_t cell{}, winningSlot{}, emittanceSource{};
    bool hasData{};
    bool simple{true}, plain{true}, validParentLink{true};
    bool cityConditional{};
    bool localControl{}, localMarker{};
    uint8_t extraSelfIndex{};
    bool house{}, terrainStatic{}, staticLight{};
    bool questFields{};
    uint8_t questRole{0xff};
    // The bounded dormant probe can resolve a position without a base, or vice versa.
    bool questDormantBase{}, questDormantPosition{};
    float radiusOffset{}, fadeOffset{};
};
struct Cell {
    int32_t x{}, y{};
    uint32_t world{};
    bool grid{}, deleted{};
    bool disabled{};
    uint32_t location{};
    std::vector<uint32_t> regions{};
};
struct Context {
    uint32_t world{}, cell{};
    int32_t group{-1};
    bool interior{};
};
std::optional<FormType> modelType(uint32_t id) {
    switch (id) {
    case tag("STAT"): return FormType::Static;
    case tag("TREE"): return FormType::Tree;
    case tag("MSTT"): return FormType::MovableStatic;
    case tag("ACTI"): return FormType::Activator;
    case tag("DOOR"): return FormType::Door;
    case tag("FURN"): return FormType::Furniture;
    case tag("CONT"): return FormType::Container;
    default: return {};
    }
}
// kIsMarker applies to these base forms. The same bit on REFR is open state.
// Check the winning base, never the path or EDID: visible objects can share a NIF.
bool editorMarker(const BaseModel& base) {
    constexpr uint32_t isMarker = 1u << 23;
    return (base.recordFlags & isMarker) != 0 &&
           (base.type == FormType::Static || base.type == FormType::Activator ||
            base.type == FormType::Door || base.type == FormType::Furniture);
}
std::string modelPath(Bytes value) {
    auto p = NormalizeVirtualPath(str(value));
    if (!p.ends_with(".nif")) return {};
    if (!p.starts_with("meshes\\")) p.insert(0, "meshes\\");
    return p;
}
int32_t gridCoord(float position) {
    const double x = std::floor(static_cast<double>(position) / 4096.);
    if (!(x >= INT32_MIN && x <= INT32_MAX)) throw std::runtime_error("Invalid persistent position");
    return static_cast<int32_t>(x);
}

constexpr int samplesPerCell = 4096 / TerrainSpacing;
static_assert(samplesPerCell == 16);
struct CellAlbedo {
    std::vector<std::pair<uint32_t, float>> ltexWeights;
    std::array<float, 3> vclr{1.f, 1.f, 1.f};
};
constexpr int32_t floorBlock4(int32_t c) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(c) & ~3u); }
std::shared_ptr<CellAlbedo> summarizeLandTile(const LandTile& tile) {
    std::unordered_map<uint32_t, float> weights;
    for (const auto& q : tile.quads) {
        std::array<float, 8> slotSum{};
        for (size_t v = 0; v < 289; ++v) {
            std::array<float, 8> eff{};
            eff[0] = 1.f;
            for (size_t sl = 1; sl < 8; ++sl) {
                if (!q.layers[sl]) continue;
                const float wk = q.weights[v][sl] / 255.f;
                for (size_t prev = 0; prev < sl; ++prev) eff[prev] *= (1.f - wk);
                eff[sl] = wk;
            }
            for (size_t sl = 0; sl < 8; ++sl) slotSum[sl] += eff[sl];
        }
        for (size_t sl = 0; sl < 8; ++sl) {
            if (q.layers[sl] && slotSum[sl] > 0.f)
                weights[q.layers[sl]] += (slotSum[sl] / 289.f) * 0.25f;
        }
    }
    if (weights.empty()) return {};
    auto out = std::make_shared<CellAlbedo>();
    out->ltexWeights.assign(weights.begin(), weights.end());
    std::ranges::sort(out->ltexWeights, {}, &std::pair<uint32_t, float>::first);
    double sr = 0, sg = 0, sb = 0;
    for (const auto& s : tile.samples) {
        sr += s.color[0];
        sg += s.color[1];
        sb += s.color[2];
    }
    const double inv = 1.0 / (255.0 * double(tile.samples.size()));
    out->vclr = {float(sr * inv), float(sg * inv), float(sb * inv)};
    return out;
}
struct Land {
    uint32_t cell{};
    uint64_t order{};
    std::array<uint16_t, (samplesPerCell + 1) * (samplesPerCell + 1)> samples{};
    std::shared_ptr<LandTile> detail; // Shared between the seasons of one scan, never changed after the read.
    std::shared_ptr<GrassTile> painting;
    std::shared_ptr<CellAlbedo> albedo; // Compact near-ground sample for --dark-ground-noise blocks.
    // The record as it is in the plugin, until settleLands(). Most are compressed, and most get replaced.
    std::vector<uint8_t> stored;
    bool compressed{};
    uint32_t plugin{};
};

// VHGT stores the offset in eighths of world height. The first delta of
// each row is relative to the first vertex of the preceding row, not its end.
bool decodeLand(Bytes data, Land& land) {
    if (data.size() != 4 + 33 * 33 + 3) return false;
    float first = field<float>(data);
    size_t pos = 4, dst = 0;
    for (int y = 0; y < 33; ++y) {
        float h = first;
        for (int x = 0; x < 33; ++x) {
            h += field<int8_t>(data, pos++);
            if (x == 0) first = h;
            if (!(h >= -8191.75f && h <= 8191.75f)) return false;
            const auto code = static_cast<uint16_t>(32768 + std::lround(h * 4.f));
            if (land.detail) land.detail->samples[size_t(y * 33 + x)].height = code;
            if ((x | y) & 1) continue;
            land.samples[dst++] = code;
        }
    }
    return true;
}

std::string signature(uint32_t recTag) {
    char sig[4]{static_cast<char>(recTag & 0xffu), static_cast<char>((recTag >> 8) & 0xffu),
                static_cast<char>((recTag >> 16) & 0xffu), static_cast<char>((recTag >> 24) & 0xffu)};
    for (char& c : sig) if (c < 32 || c > 126) c = '?';
    return {sig, 4};
}

std::string recordLabel(uint32_t recTag, uint32_t recForm) {
    if (!recTag) return {};
    if (recForm) return std::format("{} {:08X}: ", signature(recTag), recForm);
    return std::format("{}: ", signature(recTag));
}

struct PluginEntry {
    uint32_t id, label, form; // GRUP label/type or record flags/local FormID.
    Bytes data;
};

// Discovery, cooking and read-ahead advance by the stored size, even when
// skipping a group. Only GRUP counts the header in its declared length.
constexpr size_t recordHeaderSize = 24;
constexpr unsigned maxGroupDepth = 32;
PluginEntry nextEntry(Bytes& rest, Bytes file) {
    if (rest.size() < recordHeaderSize)
        throw std::runtime_error(std::format("Truncated record header at 0x{:X} ({} bytes left)",
                                            rest.data() - file.data(), rest.size()));
    const auto id = field<uint32_t>(rest), size = field<uint32_t>(rest, 4);
    const auto label = field<uint32_t>(rest, 8), form = field<uint32_t>(rest, 12);
    const bool group = id == tag("GRUP");
    if (group && size < recordHeaderSize)
        throw std::runtime_error(std::format("Invalid group length {} at 0x{:X}", size, rest.data() - file.data()));
    const size_t length = group ? size - recordHeaderSize : size;
    if (length > rest.size() - recordHeaderSize) {
        const auto offset = size_t(rest.data() - file.data());
        const auto entry = !group ? std::format("{} {:08X}", signature(id), form)
                         : !form ? std::format("GRUP {}", signature(label))
                                 : std::format("GRUP type {} label {:08X}", form, label);
        throw std::runtime_error(std::format(
            "Record exceeds group ({} at 0x{:X}, payload={} bytes, available={}, parent end=0x{:X}, file size={})",
            entry, offset, length, rest.size() - recordHeaderSize, offset + rest.size(), file.size()));
    }
    // Keep the cursor arithmetic in size_t even for a UINT32_MAX payload.
    const auto data = rest.subspan(recordHeaderSize, length);
    rest = rest.subspan(recordHeaderSize + length);
    return {id, label, form, data};
}

// The fields of a record. The result can point into `scratch`.
Bytes unpack(Bytes data, bool compressed, std::vector<uint8_t>& scratch, uint32_t recTag = 0, uint32_t recForm = 0) {
    if (!compressed) return data;
    const auto prefix = recordLabel(recTag, recForm);
    if (data.size() < 4) throw std::runtime_error(prefix + "Truncated compressed record");
    const uint32_t size = field<uint32_t>(data);
    if (size > (1u << 29)) throw std::runtime_error(prefix + "Oversized compressed record");
    data = data.subspan(4);
    scratch.resize(std::max(size, 1u));
    const auto r = InflateDetailed(data, scratch.data(), size);
    if (!r.ok) {
        throw std::runtime_error(std::format(
            "{}Invalid compressed record (status={}, in={}, used={}, out={}/{})",
            prefix, static_cast<int>(r.status), data.size(), r.used, r.made, size));
    }
    return Bytes(scratch).first(size);
}

// Enumeration, EditorID lookup and the full scan must all use the same runtime IDs.
struct LoadOrder {
    std::unordered_map<std::string, Slot> slots;
    std::unordered_map<uint32_t, std::string> pluginNames; // Original case for diagnostics and fixed swap rolls.
    PluginNames filenames;
    uint32_t skyrim{UINT32_MAX};
    std::vector<Slot> masters; // In this file's MAST order, followed by the file itself.

    static bool lightPlugin(const std::string& name, uint32_t flags) {
        return (flags & 0x200u) || name.ends_with(".esl");
    }
    void registerSlots(const std::vector<fs::path>& plugins) {
        // Only the TES4 prefix is needed here. Keep the bounded read-ahead of the
        // record pass and never reorder overrides to accommodate a later master.
        std::vector<uint32_t> flags(plugins.size());
        ParallelFor(plugins.size(), 8, [&](size_t i) {
            std::array<uint32_t, 3> prefix{};
            std::ifstream in(plugins[i], std::ios::binary);
            if (!in.read(reinterpret_cast<char*>(prefix.data()), sizeof(prefix)))
                throw std::runtime_error(utf8(plugins[i]) + ": Missing file or TES4 header");
            if (prefix[0] != tag("TES4")) throw std::runtime_error(utf8(plugins[i]) + ": Missing TES4");
            flags[i] = prefix[2];
        });
        uint32_t fullCount = 0, lightCount = 0;
        for (size_t i = 0; i < plugins.size(); ++i) {
            const auto filename = utf8(plugins[i].filename());
            const auto name = NormalizeVirtualPath(filename);
            const bool light = lightPlugin(name, flags[i]);
            if (light ? lightCount >= 4096 : fullCount >= 254)
                throw std::runtime_error(filename + ": Plugin slot limit exceeded");
            const Slot slot{light ? 0xfe000000u | (lightCount++ << 12) : fullCount++ << 24, light};
            if (!slots.emplace(name, slot).second) throw std::runtime_error(filename + ": Duplicate plugin");
            pluginNames.emplace(slot.prefix, filename);
            filenames.Add(name);
            if (name == "skyrim.esm" && !light) skyrim = slot.prefix;
        }
    }

    // Consume TES4. A missing MAST must suppress the whole record set: dropping
    // just that entry would redirect every subsequent local index to the wrong owner.
    std::string bind(const std::string& name, Bytes& bytes, std::vector<uint8_t>& scratch) {
        if (bytes.size() < recordHeaderSize || field<uint32_t>(bytes) != tag("TES4")) throw std::runtime_error("Missing TES4");
        const auto size = field<uint32_t>(bytes, 4), flags = field<uint32_t>(bytes, 8);
        const auto self = slots.at(name);
        if (lightPlugin(name, flags) != self.light) throw std::runtime_error("Plugin changed during scan");
        bytes = bytes.subspan(recordHeaderSize);
        if (size > bytes.size()) throw std::runtime_error("Truncated TES4");
        const auto h = header(unpack(bytes.first(size), (flags & 0x40000u) != 0, scratch, tag("TES4"), 0));
        bytes = bytes.subspan(size);
        if (h.masters.size() > 255) throw std::runtime_error("Plugin slot limit exceeded");
        masters.clear();
        for (const auto& master : h.masters) {
            const auto key = filenames.Match(master);
            const auto it = slots.find(key);
            if (it == slots.end() || key == name)
                return std::format("{} ({} master {})", pluginNames.at(self.prefix),
                                   key == name ? "self-referencing" : "missing", master);
            masters.push_back(it->second);
        }
        masters.push_back(self);
        return {};
    }

    uint32_t resolve(uint32_t id) const {
        // TESFile::GetRuntimeFormID keeps built-ins global in Skyrim's load order.
        // Merged plugins can retain a pre-merge self index (e.g. SMIM). Any
        // index past the external MASTs still names this file, even for ESL.
        if (!id || (skyrim == 0 && id < 0x800u)) return id;
        const auto index = id >> 24;
        const auto& slot = index < masters.size() ? masters[index] : masters.back();
        return slot.prefix | (id & (slot.light ? 0xfffu : 0xffffffu));
    }
};

bool readLand(Bytes data, Land& land) {
    unsigned fields = 0;
    bool valid = false;
    subrecords(data, [&](uint32_t sub, Bytes v) {
        if (sub == tag("VHGT")) {
            ++fields;
            valid = decodeLand(v, land);
        }
    });
    return fields == 1 && valid;
}

struct PendingSwap {
    uint32_t index{}, textureSet{};
    std::string shape;
};
struct TextureSet {
    uint32_t winningSlot{};
    std::string diffuse, normal, mask, environment;
    bool landscapeOnly{}; // Set when parallax TX04 or standalone TX02 was ignored for landscape consumers.
};
bool textureName(Bytes bytes, std::string& out) {
    if (bytes.size() < 6 || bytes.size() > 260 || bytes.back() || !out.empty()) return false;
    bytes = bytes.first(bytes.size() - 1);
    for (auto c : bytes)
        if (c < 32 || c > 126 || c == ':' || c == '*' || c == '?' || c == '|' ||
            c == '"' || c == '<' || c == '>') return false;
    auto name = str(bytes);
    std::ranges::replace(name, '/', '\\');
    if (name.starts_with('\\') || name.find("\\\\") != std::string::npos ||
        name.starts_with('.') || name.find("\\.") != std::string::npos || name.find("..") != std::string::npos)
        return false;
    auto path = NormalizeVirtualPath(name);
    if (!path.ends_with(".dds") || path.ends_with("_msn.dds")) return false;
    out = path.starts_with("textures\\") ? std::move(path) : "textures\\" + path;
    return true;
}

// The compressed records of one plugin that the parser is likely to ask for, unpacked ahead of it.
// Either side takes a record first, so nobody waits for more than the one being unpacked.
class Unpacked {
public:
    // Speculative only. Stop on a broken boundary and let the parser decide
    // whether it needs that group and report the error in plugin order.
    void Find(Bytes file) {
        size_t total = 0;
        try { findRecords(file, file, total, false, 0); }
        catch (const std::runtime_error&) {}
        if (items_.empty()) return;
        buffer_ = std::make_unique_for_overwrite<uint8_t[]>(total);
        states_ = std::make_unique<std::atomic<State>[]>(items_.size());
    }
    void Run() {
        for (size_t i = 0; i < items_.size() && !abandoned_; ++i) fill(i);
    }
    void Abandon() { abandoned_ = true; }
    // Has to be asked for the records in their order. Empty if this one is not known or damaged.
    Bytes Get(Bytes data) {
        while (cursor_ < items_.size() && items_[cursor_].data.data() < data.data()) ++cursor_;
        if (cursor_ == items_.size() || items_[cursor_].data.data() != data.data()) return {};
        fill(cursor_);
        auto& state = states_[cursor_];
        for (State now; (now = state.load(std::memory_order_acquire)) <= State::Taken;) state.wait(now);
        if (state != State::Good) return {};
        return {buffer_.get() + items_[cursor_].at, field<uint32_t>(data)};
    }

private:
    enum class State : uint8_t { Waiting, Taken, Good, Bad };
    struct Item { Bytes data; size_t at; };
    void findRecords(Bytes file, Bytes rest, size_t& total, bool interior, unsigned depth) {
        constexpr size_t limit = size_t(128) << 20;
        if (depth > maxGroupDepth) return;
        while (!rest.empty()) {
            const auto [id, flags, form, data] = nextEntry(rest, file);
            if (id == tag("GRUP")) {
                // In a top-level group the flags field is the record type.
                if (!form && flags != tag("CELL") && flags != tag("WRLD") && !read(flags)) continue;
                findRecords(file, data, total, form ? interior : flags == tag("CELL"), depth + 1);
                continue;
            }
            if (!(flags & 0x40000u) || data.size() < 4 || !read(id) ||
                ((interior || id == tag("ACHR")) && (id == tag("REFR") || id == tag("ACHR")) && !(flags & 0x400u))) continue;
            const size_t length = std::max(field<uint32_t>(data), 1u);
            if (length > limit - total) continue;
            items_.push_back({data, total});
            total += length;
        }
    }
    static bool read(uint32_t id) {
        switch (id) {
        case tag("GRAS"): case tag("MATO"): case tag("CELL"): case tag("WRLD"): case tag("TXST"): case tag("LTEX"): case tag("DOBJ"):
        case tag("LIGH"): case tag("LCTN"): case tag("REGN"): case tag("WTHR"): case tag("REFR"): case tag("ACHR"): return true;
        default: return modelType(id).has_value();
        }
    }
    void fill(size_t i) {
        auto& state = states_[i];
        if (auto free = State::Waiting; !state.compare_exchange_strong(free, State::Taken)) return;
        const auto [data, at] = items_[i];
        const bool good = Inflate(data.subspan(4), buffer_.get() + at, field<uint32_t>(data));
        state.store(good ? State::Good : State::Bad, std::memory_order_release);
        state.notify_all();
    }
    std::vector<Item> items_;
    std::unique_ptr<uint8_t[]> buffer_;
    std::unique_ptr<std::atomic<State>[]> states_;
    size_t cursor_{};
    std::atomic_bool abandoned_{};
};

// Reads the plugins ahead of the parser, which has to go through them one at a time.
class PluginBytes {
public:
    // Of the `omitted` ones only the place in the load order counts.
    PluginBytes(const std::vector<fs::path>& plugins, std::span<const std::string> omitted)
        : plugins_(plugins), omitted_(omitted), files_(plugins.size()) {
        const auto count = std::min<size_t>(plugins.size(), std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
        try {
            for (size_t i = 0; i < count; ++i) workers_.emplace_back([this] { run(); });
            workers_.emplace_back([this] { hashAll(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~PluginBytes() { stop(); }
    struct Plugin {
        Bytes bytes;
        Unpacked* unpacked{};
    };
    // In order. The bytes stay valid until the next call.
    Plugin Take(size_t i) {
        const auto old = std::move(current_); // Freed after the lock.
        std::unique_lock lock(mutex_);
        if (old) {
            ahead_ -= old->bytes.size();
            old->unpacked.Abandon();
        }
        taken_ = i;
        changed_.notify_all();
        current_ = wait(lock, i);
        if (current_->error) std::rethrow_exception(current_->error);
        return {current_->bytes, &current_->unpacked};
    }
    // Identifies the load order by the names and contents of all plugins. Only once the last one is taken.
    uint64_t Hash() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return hashed_; });
        if (hashError_) std::rethrow_exception(hashError_);
        return hash_;
    }

private:
    static constexpr size_t kAhead = size_t(384) << 20, kPart = size_t(32) << 20;
    struct File {
        std::unique_ptr<uint8_t[]> memory;
        std::optional<MappedFile> mapping;
        Bytes bytes;
        Unpacked unpacked;
        std::exception_ptr error;
        unsigned users{2}; // The parser and the hash.
    };
    void stop() {
        const std::lock_guard lock(mutex_);
        stop_ = true;
        if (current_) current_->unpacked.Abandon();
        for (auto& file : files_) if (file) file->unpacked.Abandon();
        changed_.notify_all();
    }
    // Null if the threads have to end.
    std::shared_ptr<File> wait(std::unique_lock<std::mutex>& lock, size_t i) {
        changed_.wait(lock, [&] { return stop_ || files_[i]; });
        if (stop_) return {};
        auto file = files_[i];
        if (!--file->users) files_[i].reset();
        return file;
    }
    std::string name(size_t i) const { return NormalizeVirtualPath(utf8(plugins_[i].filename())); }
    bool omitted(const std::string& name) const { return std::ranges::find(omitted_, name) != omitted_.end(); }
    static void read(const fs::path& path, std::ifstream& in, std::span<uint8_t> to) {
        const auto part = [&](std::ifstream& stream, size_t from) {
            const auto piece = to.subspan(from, std::min(kPart, to.size() - from));
            if (!stream.seekg(std::streamoff(from)).read(reinterpret_cast<char*>(piece.data()), std::streamsize(piece.size())))
                throw std::runtime_error("Read failed");
        };
        if (to.size() <= kPart) return part(in, 0);
        ParallelFor((to.size() + kPart - 1) / kPart, 4, [&](size_t i) {
            std::ifstream own(path, std::ios::binary);
            part(own, i * kPart);
        });
    }
    void run() {
        for (size_t i; (i = next_++) < plugins_.size();) {
            const auto file = std::make_shared<File>();
            size_t reserved = 0;
            try {
                std::ifstream in(plugins_[i], std::ios::binary | std::ios::ate);
                const auto length = in.tellg();
                if (length < 24) throw std::runtime_error("Missing file or TES4 header");
                {
                    // The plugin the parser waits for always goes ahead, however large.
                    std::unique_lock lock(mutex_);
                    changed_.wait(lock, [&] { return stop_ || i == taken_ || ahead_ + size_t(length) <= kAhead; });
                    if (stop_) return;
                    ahead_ += reserved = size_t(length);
                }
                // The scanner and the hasher can read a large master directly.
                // Keep the bounded look-ahead and the stream fallback for VFS files.
                if (reserved >= 1u << 20) {
                    try { file->mapping.emplace(plugins_[i]); }
                    catch (const std::system_error&) {}
                }
                if (file->mapping) {
                    file->bytes = file->mapping->bytes();
                    if (file->bytes.size() != reserved) throw std::runtime_error("Plugin changed during scan");
                } else {
                    file->memory = std::make_unique_for_overwrite<uint8_t[]>(reserved);
                    read(plugins_[i], in, {file->memory.get(), reserved});
                    file->bytes = {file->memory.get(), reserved};
                }
                if (!omitted(name(i))) file->unpacked.Find(file->bytes);
            } catch (...) {
                file->bytes = {};
                file->memory.reset();
                file->error = std::current_exception();
            }
            {
                const std::lock_guard lock(mutex_);
                if (stop_) return;
                if (file->error) ahead_ -= reserved;
                files_[i] = file;
                changed_.notify_all();
            }
            if (!file->error) file->unpacked.Run();
        }
    }
    // Every step needs the one before, so this cannot be split. It easily keeps ahead of the parser.
    void hashAll() {
        uint64_t hash = 0;
        std::exception_ptr error;
        try {
            for (size_t i = 0; i < plugins_.size(); ++i) {
                std::unique_lock lock(mutex_);
                const auto file = wait(lock, i);
                if (!file || file->error) return; // The parser reports it.
                lock.unlock();
                const auto plugin = name(i);
                hash = XXH64(plugin.data(), plugin.size(), hash);
                hash = XXH64(file->bytes.data(), file->bytes.size(), hash);
                constexpr auto excluded = tag("OMIT");
                if (omitted(plugin)) hash = XXH64(&excluded, sizeof(excluded), hash);
            }
        } catch (...) {
            error = std::current_exception();
        }
        const std::lock_guard lock(mutex_);
        hash_ = hash;
        hashError_ = error;
        hashed_ = true;
        changed_.notify_all();
    }
    const std::vector<fs::path>& plugins_;
    std::span<const std::string> omitted_;
    std::vector<std::shared_ptr<File>> files_;
    std::shared_ptr<File> current_;
    std::mutex mutex_;
    std::condition_variable changed_;
    size_t ahead_{}, taken_{};
    uint64_t hash_{};
    std::exception_ptr hashError_;
    bool stop_{}, hashed_{};
    std::atomic_size_t next_{};
    std::vector<std::jthread> workers_; // Last, so the threads end before what they use.
};

// A scan edits placements in groups, then walks all the winners once per
// season. Keep them together in blocks to avoid a second copy during growth.
// Only the parser changes the form index. All seasonal copies can share it.
// Nearby form IDs often belong to the same cell. Each occupied page
// stores one-based slots, so a missing form costs no separate hash node.
constexpr uint32_t refsPerPage = 64;
using RefIndex = std::unordered_map<uint32_t, std::array<uint32_t, refsPerPage>>;
struct WinningRefs {
    static constexpr size_t blockSize = 4096;
    RefIndex& index;
    std::vector<std::vector<Ref>> blocks;

    auto All() { return std::views::join(blocks); }
    auto All() const { return std::views::join(blocks); }
    size_t size() const { return blocks.empty() ? 0 : (blocks.size() - 1) * blockSize + blocks.back().size(); }
    Ref& Entry(size_t n) { return blocks[n / blockSize][n % blockSize]; }
    const Ref& Entry(size_t n) const { return blocks[n / blockSize][n % blockSize]; }
    uint32_t Slot(uint32_t id) const {
        const auto it = index.find(id / refsPerPage);
        return it == index.end() ? 0 : it->second[id % refsPerPage];
    }
    const Ref& at(uint32_t id) const {
        if (const auto* ref = find(id)) return *ref;
        throw std::out_of_range("Missing winning reference");
    }
    Ref* find(uint32_t id) {
        const auto slot = Slot(id);
        return slot ? &Entry(slot - 1) : nullptr;
    }
    const Ref* find(uint32_t id) const {
        const auto slot = Slot(id);
        return slot ? &Entry(slot - 1) : nullptr;
    }
    void erase(uint32_t id) {
        const auto slot = Slot(id);
        if (!slot) return;
        auto& tail = blocks.back();
        if (slot != size()) {
            Entry(slot - 1) = tail.back();
            const auto moved = tail.back().instance.formId;
            index.at(moved / refsPerPage)[moved % refsPerPage] = slot;
        }
        tail.pop_back();
        if (tail.empty()) blocks.pop_back();
        index.at(id / refsPerPage)[id % refsPerPage] = 0;
    }
    void Put(const Ref& ref) {
        const auto id = ref.instance.formId;
        auto& slot = index[id / refsPerPage][id % refsPerPage];
        if (slot) {
            Entry(slot - 1) = ref;
            return;
        }
        const auto n = size();
        if (n == UINT32_MAX) throw std::length_error("Too many winning references");
        if (n % blockSize == 0) blocks.emplace_back().reserve(blockSize);
        blocks.back().push_back(ref);
        slot = uint32_t(n + 1);
    }
};
struct Scanner : LoadOrder {
    explicit Scanner(RefIndex& index) : refs{index, {}} {}

    ScannedWorldspace result;
    std::unordered_map<uint32_t, BaseModel> bases;
    std::unordered_map<uint32_t, std::vector<PendingSwap>> swaps;
    std::unordered_map<uint32_t, TextureSet> textureSets;
    struct SnowMaterial { float strength{}; SnowLayerMaterial values; std::string model; bool own{}; };
    std::unordered_map<uint32_t, SnowMaterial> snowMaterials;
    WinningRefs refs;
    std::unordered_map<uint32_t, Cell> cells;
    std::unordered_set<uint32_t> deletedWorlds;
    std::vector<CityBuilding>* cityBuildings{};
    bool landscapeTextures{}, collectTerrainStatics{}, collectStaticLights{};
    bool lenient{};
    std::string currentPlugin;
    static constexpr uint32_t snowLodHd = 0x0006ae38;
    bool defaultSnowHd{}, plainSnowHd{}, singlePassSnowHd{};
    std::array<float, 3> singlePassSnowColor{1.f, 1.f, 1.f};
    uint32_t currentRecordTag{}, currentRecordForm{};
    std::unordered_set<uint32_t> sharedCities;
    std::vector<uint8_t> scratch;
    Unpacked* unpacked{}; // Of the plugin being read.
    TerrainHeightfield* terrain{};
    LandSurface* landSurface{};
    GroundAlbedoSample* groundSample{};
    std::shared_ptr<GrassLandscape> grassLand;
    SeasonalGrass* seasonalGrass{};
    std::vector<std::vector<Slot>> pluginMasters;
    std::unordered_map<uint32_t, uint32_t> landTextures;
    std::unordered_map<uint32_t, std::string> landDiffuse;
    struct LandInputs {
        std::unordered_map<uint32_t, std::string> normal;
        std::unordered_map<uint32_t, std::optional<float>> water;
        std::optional<float> defaultWater, lodWater;
        std::optional<float> defaultLand;
        std::optional<LandCoord> minimum, maximum;
        bool noWater{}, inheritedLand{};
        static std::optional<LandCoord> bounds(Bytes v) {
            if (v.size() != 8) return {};
            const float x = field<float>(v) / 4096.f, y = field<float>(v, 4) / 4096.f;
            if (!(x >= -128 && x <= 128 && y >= -128 && y <= 128) ||
                std::trunc(x) != x || std::trunc(y) != y) return {};
            return LandCoord{int(x), int(y)};
        }
        static std::optional<float> height(Bytes v, size_t offset = 0) {
            if (v.size() != offset + 4) return {};
            const float h = field<float>(v, offset);
            // Includes invalid/sentinel XCLW values. Geometry has the same
            // representable interval and never depends on a water plane.
            if (!(h > -65536.f && h < 65536.f)) return {};
            return h;
        }
    };
    std::optional<LandInputs> landInputs;
    ParentCatalog* parents{};
    QuestTreePlan* quest{};
    EmittanceCatalog* emittance{};
    std::unordered_map<uint32_t, std::array<uint8_t, 4>> lightEmittance;
    std::unordered_map<uint32_t, StaticLight> pointBases;
    std::unordered_map<uint32_t, std::array<std::array<uint8_t, 4>, 4>> weatherEmittance;
    std::unordered_map<uint32_t, uint32_t> regionWeather;
    std::unordered_set<uint32_t> smallHarvestables;
    std::unordered_map<uint32_t, ParentSource> parentCandidates;
    std::unordered_map<uint32_t, std::string> parentOwners;
    std::unordered_map<uint32_t, Land> lands;
    std::unordered_map<uint32_t, Cell> terrainCells;
    uint64_t landOrder{};
    uint32_t pluginNumber{};
    // Only filled when swap files are supplied.
    std::span<const SwapFile> swapFiles;
    std::unordered_map<std::string, uint32_t> places; // Location, region, cell and world editor IDs.
    std::unordered_map<uint32_t, std::string> swapRefNames; // Only the few named placements, by winning REFR.
    std::unordered_set<uint32_t> swapPlaces; // Numeric filters can have no editor ID.
    std::unordered_map<uint32_t, uint32_t> swapWorldParents;
    std::unordered_map<uint32_t, uint32_t> parentLocation;
    // Only filled when a season is asked for.
    bool collectSeasons{};
    const SeasonFiles* seasonFiles{};
    SeasonSwaps season;
    std::unordered_map<uint32_t, std::string> materialNames;
    std::unordered_set<uint32_t> bareInWinter, noSnow;
    std::unordered_map<uint32_t, std::string> worldNames, landNames;
    std::unordered_map<std::string, std::vector<Slot>> mastersOf;

    struct CityWorldSpec {
        uint32_t localId;
        std::string_view edid;
        std::string_view archPrefix;
        uint16_t requiredPnamMask;
        uint8_t expectedDataMask;
    };
    static constexpr std::array<CityWorldSpec, 5> kCityWorldSpecs{{
        {0x1a26fu, "whiterunworld", "meshes\\architecture\\whiterun\\", 0x7fu, 9u},
        {0x37edfu, "solitudeworld", "meshes\\architecture\\solitude\\", 0x7fu, 1u},
        {0x1691du, "windhelmworld", "meshes\\architecture\\windhelm\\", 0x7fu, 1u},
        {0x16bb4u, "riftenworld",   "meshes\\architecture\\riften\\",   0x77u, 1u},
        {0x16d71u, "markarthworld", "meshes\\architecture\\markarth\\", 0x44u, 1u},
    }};
    const CityWorldSpec* citySpecForWorld(uint32_t world) const {
        if (skyrim == UINT32_MAX) return nullptr;
        for (const auto& spec : kCityWorldSpecs)
            if (world == (skyrim | spec.localId)) return &spec;
        return nullptr;
    }
    static const CityWorldSpec* citySpecForProxyPath(std::string_view path) {
        if (path.ends_with("\\wrrestoreddefences_barrackstower.nif")) return &kCityWorldSpecs[0];
        for (const auto& spec : kCityWorldSpecs)
            if (path.starts_with(spec.archPrefix)) return &spec;
        return nullptr;
    }
    bool trackCity(uint32_t world) const {
        return cityBuildings && skyrim != UINT32_MAX && result.worldspaceFormId == (skyrim | 0x3c) &&
               citySpecForWorld(world) != nullptr;
    }
    bool selected(uint32_t world) const {
        return !result.worldspaceFormId || world == result.worldspaceFormId || trackCity(world);
    }
    bool strictForm(uint32_t local) const {
        const uint32_t index = local >> 24;
        return index < masters.size() && (local & 0xffffffu) != 0 &&
               (!masters[index].light || !(local & 0xfff000u));
    }

    // TES5 uses non-NUL-terminated length-prefixed names. An index is the
    // shape ordinal, not the integer suffix of the name.
    bool decodeSwaps(Bytes b, std::vector<PendingSwap>& decodedSwaps) const {
        if (b.size() < 4) return false;
        const uint32_t n = field<uint32_t>(b);
        if (!n || n > 64) return false;
        b = b.subspan(4);
        for (uint32_t i = 0; i < n; ++i) {
            if (b.size() < 12) return false;
            const auto len = field<uint32_t>(b);
            if (!len || len > 255 || len > b.size() - 12) return false;
            const auto name = b.subspan(4, len);
            if (std::ranges::any_of(name, [](uint8_t c) { return c < 32 || c > 126; })) return false;
            const auto id = field<uint32_t>(b, 4 + len), index = field<uint32_t>(b, 8 + len);
            if (!strictForm(id) || index >= 256) return false;
            const auto shape = str(name);
            for (const auto& prev : decodedSwaps)
                if (prev.index == index || prev.shape == shape) return false;
            decodedSwaps.push_back({index, resolve(id), shape});
            b = b.subspan(12 + len);
        }
        std::ranges::sort(decodedSwaps, {}, &PendingSwap::index);
        return b.empty();
    }

    void readTextureSet(uint32_t local, uint32_t flags, Bytes bytes) {
        const auto key = resolve(local);
        textureSets.erase(key); // A deleted or unsupported winner masks its predecessor.
        if (!strictForm(local) || (flags & ~0x40000u) || bytes.size() > 65536 ||
            ((flags & 0x40000u) && (bytes.size() < 4 || field<uint32_t>(bytes) > 65536))) return;
        TextureSet set;
        set.winningSlot = masters.back().prefix;
        bool valid = true, haveFlags = false;
        try {
            subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                switch (sub) {
                case tag("EDID"): case tag("OBND"): break;
                case tag("TX00"): valid &= textureName(v, set.diffuse); break;
                case tag("TX01"): valid &= textureName(v, set.normal); break;
                case tag("TX02"): valid &= textureName(v, set.mask); break;
                case tag("TX04"): set.landscapeOnly = true; break; // Parallax height map is close-range only.
                case tag("TX05"): valid &= textureName(v, set.environment); break;
                case tag("DNAM"):
                    valid &= !haveFlags && v.size() == 2 && field<uint16_t>(v) == 0;
                    haveFlags = true;
                    break;
                default: valid = false; // CLUT (TX03), decals, extra channels, scripts, unknown data
                }
            });
        } catch (const std::runtime_error&) {
            return; // An unsupported winner must never expose an older TXST.
        }
        // Standalone shine/env mask without an environment map is ignored for landscape TXSTs only.
        if (set.environment.empty() && !set.mask.empty()) {
            set.mask.clear();
            set.landscapeOnly = true;
        }
        if (valid && !set.diffuse.empty() && !set.normal.empty() && set.mask.empty() == set.environment.empty())
            textureSets.emplace(key, std::move(set));
    }

    void resolveSwaps(BaseModel& base) {
        if (!base.customAppearance || !base.alternateTextures.empty()) return;
        // Resolve projected swaps after the winning MATO has been read. A
        // deleted or non-snow override must also disable its texture binding.
        if (base.directionalMaterial && (!snowMaterials.contains(base.directionalMaterial) ||
            !(base.maxAngle > 0 && base.maxAngle <= 180))) return;
        const auto it = swaps.find(base.formId);
        if (it == swaps.end()) return;
        const bool isLandscape = IsLandscapeMesh(base.path);
        std::vector<AlternateTexture> out;
        for (const auto& pending : it->second) {
            auto set = textureSets.find(pending.textureSet);
            if (set == textureSets.end()) return;
            const auto& t = set->second;
            if (t.landscapeOnly && !isLandscape) return;
            out.push_back({pending.index, pending.shape, t.diffuse, t.normal, t.mask, t.environment});
        }
        base.alternateTextures = std::move(out);
    }

    Bytes payload(Bytes data, uint32_t flags) {
        const bool compressed = (flags & 0x40000) != 0;
        if (compressed && unpacked)
            if (const auto ready = unpacked->Get(data); !ready.empty()) return ready;
        return unpack(data, compressed, scratch, currentRecordTag, currentRecordForm);
    }
    void readDefaults(uint32_t local, uint32_t flags, Bytes bytes) {
        // DOBJ overrides are sparse. Other plugins can add keys without replacing SLHD.
        if (!landscapeTextures || skyrim != 0 || resolve(local) != 0x31) return;
        if (!strictForm(local) || (flags & (0x20 | 0x800))) {
            defaultSnowHd = false;
            return;
        }
        bool valid = true, found = false, selectedHd = false;
        unsigned fields = 0;
        subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
            if (sub != tag("DNAM") || ++fields != 1 || v.size() % 8) {
                valid = false;
                return;
            }
            for (size_t i = 0; i < v.size(); i += 8) {
                if (field<uint32_t>(v, i) != tag("SLHD")) continue;
                const auto target = field<uint32_t>(v, i + 4);
                if (found) valid = false;
                found = true;
                selectedHd = strictForm(target) && resolve(target) == snowLodHd;
            }
        });
        if (!valid || !fields) defaultSnowHd = false;
        else if (found) defaultSnowHd = selectedHd;
    }
    static bool strictFormIn(uint32_t local, const std::vector<Slot>& fileMasters) {
        const uint32_t index = local >> 24;
        return index < fileMasters.size() && (local & 0xffffffu) != 0 &&
               (!fileMasters[index].light || !(local & 0xfff000u));
    }
    static uint32_t resolveIn(uint32_t id, const std::vector<Slot>& fileMasters, uint32_t skyrimSlot) {
        if (!id || (skyrimSlot == 0 && id < 0x800u)) return id;
        const auto index = id >> 24;
        const auto& slot = index < fileMasters.size() ? fileMasters[index] : fileMasters.back();
        return slot.prefix | (id & (slot.light ? 0xfffu : 0xffffffu));
    }
    // BTXT provides layer zero. ATXT selects a painted layer and VTXT is
    // a sparse list of (17*y+x, two unused bytes, coverage). Missing base
    // textures leave native terrain visible. Invalid optional painting only
    // affects LAND detail, never the shadow horizon from a usable VHGT.
    static void readLandDetailWith(Bytes bytes, LandTile& tile, const std::vector<Slot>& fileMasters,
                                   uint32_t skyrimSlot, GrassTile* grass = nullptr) {
        bool normals = false, colors = false, valid = true;
        std::array<std::array<bool, 8>, 4> seen{};
        size_t quadrant = 0, layer = 0;
        subrecords(bytes, [&](uint32_t id, Bytes data) {
            if (id == tag("VTXT")) {
                if (!layer || data.size() % 8 || data.size() > 289 * 8) { valid = false; return; }
                auto& q = tile.quads[quadrant];
                if (grass) (*grass)[quadrant].paint[layer].resize(289);
                for (size_t i = 0; i < data.size(); i += 8) {
                    const auto vertex = field<uint16_t>(data, i);
                    const float weight = field<float>(data, i + 4);
                    if (vertex >= 289 || !std::isfinite(weight)) { valid = false; break; }
                    q.weights[vertex][layer] = uint8_t(std::lround(255.f * std::clamp(weight, 0.f, 1.f)));
                    if (grass) (*grass)[quadrant].paint[layer][vertex] = q.weights[vertex][layer];
                }
                layer = 0;
                return;
            }
            layer = 0;
            if (id == tag("BTXT") || id == tag("ATXT")) {
                if (data.size() != 8) { valid = false; return; }
                quadrant = data[4];
                const size_t slot = id == tag("BTXT") ? 0u : 1u + field<uint16_t>(data, 6);
                if (quadrant >= 4 || slot >= 8 || seen[quadrant][slot]) { valid = false; return; }
                seen[quadrant][slot] = true;
                const auto form = field<uint32_t>(data);
                tile.quads[quadrant].layers[slot] =
                    strictFormIn(form, fileMasters) ? resolveIn(form, fileMasters, skyrimSlot) : 0;
                layer = slot;
            } else if (id == tag("VNML") || id == tag("VCLR")) {
                const bool normal = id == tag("VNML");
                bool& found = normal ? normals : colors;
                if (found || data.size() != 3 * tile.samples.size()) { valid = false; return; }
                found = true;
                for (size_t i = 0; i < tile.samples.size(); ++i) {
                    auto& s = tile.samples[i];
                    if (normal) std::memcpy(s.normal.data(), data.data() + 3 * i, 3);
                    else std::memcpy(s.color.data(), data.data() + 3 * i, 3);
                }
            }
        });
        if (!valid) tile.quads = {};
        if (grass) for (size_t i = 0; i < 4; ++i) (*grass)[i].layers = tile.quads[i].layers;
    }
    void readLight(uint32_t local, uint32_t flags, Bytes bytes) {
        const auto key = resolve(local);
        lightEmittance.erase(key);
        pointBases.erase(key);
        if (flags & 0x20) return;
        // LIGH is also used as an XEMI color source. Keep that lookup independent
        // of eligibility as a placed light, including short legacy DATA records.
        StaticLight point{};
        point.baseFormId = key;
        bool eligible = collectStaticLights && strictForm(local) && !(flags & ~(0x40000u | 0x10000u));
        unsigned data = 0, fade = 0;
        subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
            if (emittance && sub == tag("DATA") && v.size() >= 12)
                lightEmittance[key] = {v[8], v[9], v[10], 255u};
            if (!eligible) return;
            if (sub == tag("DATA")) {
                // Dynamic is set on even fixed vanilla exterior lights. Use
                // steady output for flicker. Exclude carried, negative, off,
                // pulse, spot, shadow and portal-restricted lights.
                constexpr uint32_t accepted = 0x1 | 0x8 | 0x40;
                if (++data != 1 || v.size() != 48 || (field<uint32_t>(v, 12) & ~accepted)) {
                    eligible = false;
                    return;
                }
                point.radius = static_cast<float>(field<uint32_t>(v, 4));
                point.color = {v[8], v[9], v[10], 255};
            } else if (sub == tag("FNAM")) {
                if (++fade != 1 || v.size() != 4) eligible = false;
                else point.fade = field<float>(v);
            } else if (sub == tag("VMAD") || sub == tag("DEST") || sub == tag("MODL")) {
                eligible = false;
            }
        });
        if (eligible && data && fade && point.radius > 0 && point.radius <= 4096 &&
            point.fade > 0 && point.fade <= 16) pointBases.emplace(key, point);
    }
    void record(uint32_t id, uint32_t local, uint32_t flags, Bytes bytes, Context ctx) {
        currentRecordTag = id;
        currentRecordForm = resolve(local);
        // A malformed winning override outside the cell children must not
        // leave a stale control in the catalog.
        const bool refGroup = ctx.cell && (ctx.group == 8 || ctx.group == 9 || ctx.group == 10);
        const bool actor = id == tag("ACHR");
        if (parents && (actor || id == tag("REFR")) && !refGroup)
            parentCandidates.erase(resolve(local));
        if (collectStaticLights && (actor || (id == tag("REFR") && !refGroup))) {
            if (auto* r = refs.find(resolve(local))) r->staticLight = false;
        }
        if (!swapFiles.empty() && (id == tag("LCTN") || id == tag("REGN"))) {
            const auto key = resolve(local);
            if (flags & 0x20) swapPlaces.erase(key);
            else swapPlaces.insert(key);
            if (id == tag("LCTN")) parentLocation.erase(key);
            if (!(flags & 0x20)) subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                if (sub == tag("EDID")) places[lowerText(str(v))] = key;
                if (sub == tag("PNAM") && id == tag("LCTN") && v.size() == 4)
                    parentLocation[key] = resolve(field<uint32_t>(v));
            });
            if (id == tag("LCTN")) return;
        }
        if (id == tag("DOBJ")) {
            readDefaults(local, flags, bytes);
            return;
        }
        if (grassLand && id == tag("GRAS")) {
            const auto key = resolve(local);
            grassLand->models.erase(key);
            if (!strictForm(local) || (flags & (0x20 | 0x800))) return;
            GrassLandscape::Model model;
            subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                if (sub == tag("MODL")) model.path = modelPath(v);
                if (sub == tag("DATA") && !v.empty()) model.density = v[0];
            });
            if (!model.path.empty()) grassLand->models.emplace(key, std::move(model));
            return;
        }
        if ((landSurface || groundSample || grassLand) && (id == tag("LTEX") || id == tag("TXST"))) {
            const auto key = resolve(local);
            const bool ltex = id == tag("LTEX");
            if (ltex && (landSurface || grassLand) && collectSeasons) {
                landNames.erase(key);
                if (grassLand) grassLand->grasses.erase(key);
                if (strictForm(local) && !(flags & (0x20 | 0x800))) {
                    if (grassLand) grassLand->grasses.try_emplace(key);
                    subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                        if (sub == tag("EDID")) landNames[key] = lowerText(str(v));
                        if (grassLand && sub == tag("GNAM") && v.size() == 4 && strictForm(field<uint32_t>(v)))
                            grassLand->grasses[key].push_back(resolve(field<uint32_t>(v)));
                    });
                }
            }
            if (ltex) landTextures.erase(key);
            else {
                landDiffuse.erase(key);
                if (landInputs) landInputs->normal.erase(key);
            }
            // The landscape path does not loosen the strict alternate
            // texture-set checks used for original object materials.
            if (strictForm(local) && !(flags & (0x20 | 0x800))) {
                uint32_t count = 0, target = 0, normals = 0;
                std::string diffuse, normal;
                try {
                    subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                        if (ltex && sub == tag("TNAM")) {
                            ++count;
                            if (v.size() == 4 && strictForm(field<uint32_t>(v))) target = resolve(field<uint32_t>(v));
                        } else if (!ltex && sub == tag("TX00")) {
                            ++count;
                            textureName(v, diffuse);
                        } else if (landInputs && !ltex && sub == tag("TX01")) {
                            ++normals;
                            textureName(v, normal);
                        }
                    });
                } catch (const std::runtime_error&) {
                    if (landSurface) throw;
                    count = 0;
                    target = 0;
                    diffuse.clear();
                }
                if (count == 1 && target) landTextures.emplace(key, target);
                if (count == 1 && !diffuse.empty()) landDiffuse.emplace(key, std::move(diffuse));
                if (landInputs && normals == 1 && !normal.empty())
                    landInputs->normal.emplace(key, std::move(normal));
            }
            if (ltex) return;
        }
        if (id == tag("TXST")) {
            if (cityBuildings || landscapeTextures) readTextureSet(local, flags, bytes);
            return;
        }
        if ((emittance || collectStaticLights) && id == tag("LIGH")) {
            readLight(local, flags, bytes);
            return;
        }
        if (emittance && id == tag("WTHR")) {
            const auto key = resolve(local);
            weatherEmittance.erase(key);
            if (flags & 0x20) return;
            subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                // TESWeather::ColorTypes::kEffectLighting = slot 9 (4 x RGBA = 16 bytes at offset 144).
                constexpr size_t kEffectSlotOffset = 9u * 16u;
                if (sub == tag("NAM0") && v.size() >= kEffectSlotOffset + 16u) {
                    std::array<std::array<uint8_t, 4>, 4> colors{};
                    for (size_t phase = 0; phase < 4; ++phase) {
                        const size_t o = kEffectSlotOffset + phase * 4u;
                        colors[phase] = {v[o], v[o + 1], v[o + 2], 255u};
                    }
                    weatherEmittance[key] = colors;
                }
            });
            return;
        }
        if (emittance && id == tag("REGN")) {
            const auto key = resolve(local);
            regionWeather.erase(key);
            if (flags & 0x20) return;
            uint32_t bestWeather = 0, bestChance = 0;
            bool haveWeather = false;
            subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                if (sub != tag("RDWT")) return;
                // RDWT entries are 12 bytes: weatherFormId (u32), chance (u32), globalFormId (u32).
                for (size_t i = 0; i + 12u <= v.size(); i += 12u) {
                    const uint32_t rawWeather = field<uint32_t>(v, i);
                    const uint32_t chance = field<uint32_t>(v, i + 4u);
                    if (!rawWeather) continue;
                    const uint32_t resolvedWeather = resolve(rawWeather);
                    if (!haveWeather || chance > bestChance) {
                        bestWeather = resolvedWeather;
                        bestChance = chance;
                        haveWeather = true;
                    }
                }
            });
            if (haveWeather && bestWeather) regionWeather[key] = bestWeather;
            return;
        }
        if (terrain && id == tag("CELL")) {
            terrainCells.erase(resolve(local));
            if (landInputs) landInputs->water.erase(resolve(local));
        }
        if (terrain && id == tag("LAND")) {
            const auto key = resolve(local);
            lands.erase(key); // A later record may delete, move or remove VHGT.
            if (!key || !ctx.cell || ctx.group != 9 || ctx.interior ||
                ctx.world != result.worldspaceFormId || (flags & (0x20 | 0x800))) return;
            if (bytes.empty()) {
                payload(bytes, flags); // Fails if there should be something to unpack.
                return;
            }
            Land land{ctx.cell, ++landOrder};
            if (landSurface) {
                // The textures of this one refer to the masters of its plugin.
                land.detail = std::make_shared<LandTile>();
                const auto data = payload(bytes, flags);
                if (!readLand(data, land)) return;
                if (grassLand) land.painting = std::make_shared<GrassTile>();
                readLandDetailWith(data, *land.detail, masters, skyrim, land.painting.get());
            } else {
                land.stored.assign(bytes.begin(), bytes.end());
                land.compressed = (flags & 0x40000) != 0;
                land.plugin = pluginNumber;
            }
            lands.emplace(key, std::move(land));
        } else if (id == tag("MATO")) {
            const auto key = resolve(local);
            if (key == snowLodHd) {
                result.snowLod = {};
                plainSnowHd = false;
                singlePassSnowHd = false;
                singlePassSnowColor = {1.f, 1.f, 1.f};
            }
            snowMaterials.erase(key); // winning records can also remove or change a projection
            materialNames.erase(key);
            if (flags & 0x20) return;
            bool plain = key == snowLodHd && landscapeTextures && skyrim == 0 && strictForm(local) && !(flags & 0x800);
            bool singlePass = plain;
            std::array<float, 3> singlePassColor{1.f, 1.f, 1.f};
            unsigned names = 0, settings = 0;
            SnowMaterial snow;
            subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                if (sub == tag("DATA") && v.size() >= 12) {
                    // Material UV scale and the projection direction lie between the noise scale and the dampener.
                    const SnowLayerMaterial values{{field<float>(v), field<float>(v, 4), field<float>(v, 8)},
                                                   v.size() >= 32 ? field<float>(v, 28) : 1.f};
                    snow.own = values.valid();
                    if (snow.own) snow.values = values;
                }
                if (sub == tag("MODL") && !v.empty()) snow.model = NormalizeVirtualPath(str(v));
                if (plain || singlePass) {
                    // Only support a single vertical, unflagged projector. A model or
                    // a different material layout needs more than a diffuse substitution.
                    if (sub == tag("EDID")) {
                        const bool ok = ++names == 1 && v.size() == 18 && !v.back() && str(v) == "SnowLODMaterialHD";
                        plain &= ok;
                        singlePass &= ok;
                    } else if (sub == tag("DATA")) {
                        const bool shape = ++settings == 1 && v.size() == 52 &&
                            field<float>(v, 16) == 0 && field<float>(v, 20) == 0 && field<float>(v, 24) == 1 &&
                            field<uint32_t>(v, 44) == 1 && // integer Single Pass
                            !field<uint32_t>(v, 48);
                        const float uvScale = v.size() == 52 ? field<float>(v, 12) : 0.f;
                        const float dampener = v.size() == 52 ? field<float>(v, 28) : -1.f;
                        const std::array<float, 3> rgb = v.size() == 52
                            ? std::array<float, 3>{field<float>(v, 32), field<float>(v, 36), field<float>(v, 40)}
                            : std::array<float, 3>{-1.f, -1.f, -1.f};
                        plain &= shape && uvScale == 512.f && dampener == 1.f &&
                            rgb[0] == 1.f && rgb[1] == 1.f && rgb[2] == 1.f;
                        singlePass &= shape && std::isfinite(uvScale) && uvScale > 0.f &&
                            std::isfinite(dampener) && dampener >= 0.f && dampener <= 16.f &&
                            std::ranges::all_of(rgb, [](float c) { return std::isfinite(c) && c >= 0.f && c <= 1.f; });
                        if (singlePass) singlePassColor = rgb;
                    } else {
                        plain = false;
                        singlePass = false;
                    }
                }
                if (key == snowLodHd && sub == tag("DATA") && v.size() >= 48) {
                    const SnowLodMaterial material{field<float>(v), field<float>(v, 4), field<float>(v, 8)};
                    if (material.valid()) result.snowLod = material;
                    else {
                        plain = false;
                        singlePass = false;
                    }
                }
                if (sub != tag("EDID")) return;
                const auto editorId = str(v);
                const auto name = NormalizeVirtualPath(editorId);
                if (collectSeasons) materialNames[key] = name;
                // Object LOD selects snow by MATO editor ID, including namespaced mod materials.
                // A lowercase suffix in a word such as Blacklight isn't a Light variant.
                if (name.contains("snow")) {
                    const bool light = editorId.contains("Light") || name.contains("light1p") || name.contains("_light");
                    snow.strength = light ? 0.45f : 0.85f;
                }
            });
            if (snow.strength > 0) snowMaterials[key] = std::move(snow);
            if (key == snowLodHd) {
                plainSnowHd = plain && names == 1 && settings == 1;
                singlePassSnowHd = singlePass && names == 1 && settings == 1;
                if (singlePassSnowHd) singlePassSnowColor = singlePassColor;
            }
        } else if (auto type = modelType(id)) {
            auto key = resolve(local);
            if (cityBuildings || landscapeTextures) swaps.erase(key);
            if (quest) smallHarvestables.erase(key);
            if (flags & 0x20) { bases.erase(key); return; }
            BaseModel base{};
            bool shortPlant = false, harvestable = false;
            base.winningSlot = masters.back().prefix;
            // Keep the additional record bits seen together on snowy
            // landscape statics out of the ordinary swap path, while allowing
            // benign city building flags when decoding city MODS swaps.
            constexpr uint32_t snowStaticFlags = 0x10800u;
            constexpr uint32_t cityStaticExtraFlags =
                0x200u | 0x10000u | 0x20000u | 0x80000u | snowStaticFlags |
                0x04000000u | 0x08000000u | 0x10000000u | 0x20000000u | 0x40000000u;
            const auto extraFlags = flags & ~(0x40000u | 0x8000u);
            bool projectedSwap = false;
            bool eligible = (cityBuildings || landscapeTextures) && *type == FormType::Static && strictForm(local) &&
                            (!extraFlags || (landscapeTextures && extraFlags == snowStaticFlags) ||
                             (cityBuildings && (extraFlags & ~cityStaticExtraFlags) == 0u));
            unsigned models = 0, mods = 0, directions = 0, lods = 0;
            std::vector<PendingSwap> pending;
            base.formId = key;
            base.type = *type;
            base.recordFlags = flags;
            subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                if (quest && *type == FormType::Tree) {
                    if (sub == tag("PFIG")) harvestable = v.size() == 4;
                    if (sub == tag("OBND") && v.size() == 12) {
                        shortPlant = true;
                        for (size_t k = 0; k < 6; k += 2) {
                            const int span = field<int16_t>(v, 6 + k) - field<int16_t>(v, k);
                            shortPlant = shortPlant && span > 0 && span <= 256;
                        }
                    }
                }
                if (sub == tag("EDID")) base.editorId = str(v);
                if (sub == tag("MODL")) base.path = modelPath(v);
                if (eligible) {
                    const bool landscape = landscapeTextures && IsLandscapeMesh(base.path);
                    switch (sub) {
                    case tag("EDID"): case tag("OBND"): case tag("MODT"): break;
                    case tag("MODL"): eligible = ++models == 1; break;
                    case tag("MODS"): eligible = ++mods == 1 && models == 1 && decodeSwaps(v, pending); break;
                    case tag("DNAM"): {
                        // An explicit Considered Snow STAT can replace the
                        // underlying rock without replacing its projection.
                        const bool plain = (v.size() == 8 && landscape) ||
                                           (v.size() == 12 && field<uint32_t>(v, 8) == 0);
                        projectedSwap = landscape && v.size() == 12 && field<uint32_t>(v, 8) == 1 &&
                                        strictForm(field<uint32_t>(v, 4));
                        const bool citySnow = cityBuildings && !landscape && (v.size() == 8 || v.size() == 12) &&
                                              (field<uint32_t>(v, 4) == 0 || strictForm(field<uint32_t>(v, 4)));
                        eligible = ++directions == 1 && (projectedSwap || citySnow || (plain && field<uint32_t>(v, 4) == 0));
                        break;
                    }
                    case tag("MNAM"):
                        eligible = (landscape || cityBuildings) && ++lods == 1 && !v.empty() &&
                                   v.size() <= 4 * 260 && v.size() % 260 == 0;
                        break;
                    default: eligible = false;
                    }
                }
                if (sub == tag("MODS") || sub == tag("VMAD") || sub == tag("DEST"))
                    base.customAppearance = true;
                if (sub == tag("DNAM") && *type == FormType::Static && v.size() >= 8) {
                    base.maxAngle = field<float>(v);
                    base.directionalMaterial = resolve(field<uint32_t>(v, 4));
                    base.consideredSnow = v.size() >= 12 && (field<uint32_t>(v, 8) & 1);
                }
                if (sub == tag("MNAM") && *type == FormType::Static) {
                    // TES5 stores up to four 260-byte NUL-padded paths.
                    for (size_t i = 0; i < 4 && i * 260 < v.size(); ++i)
                        base.distantLod[i] = modelPath(v.subspan(i*260, std::min<size_t>(260, v.size()-i*260)));
                }
            });
            if (eligible && (!extraFlags || projectedSwap || cityBuildings) && mods == 1 && !base.path.empty() &&
                (cityBuildings || IsLandscapeMesh(base.path)))
                swaps.emplace(key, std::move(pending));
            if (shortPlant && harvestable) smallHarvestables.insert(key);
            base.ambientFlight = IsAmbientFlightMesh(base.path);
            bases.insert_or_assign(key, std::move(base));
        } else if (id == tag("WRLD")) {
            const uint32_t key = resolve(local);
            if (flags & 0x20) deletedWorlds.insert(key);
            else deletedWorlds.erase(key);
            const bool swapWorld = !swapFiles.empty() && swapFiles.front().version >= SwapVersion::v33;
            if (swapWorld) {
                swapWorldParents.erase(key);
                if (flags & 0x20) swapPlaces.erase(key);
                else swapPlaces.insert(key);
            }
            if ((collectSeasons || swapWorld) && !(flags & 0x20)) {
                auto parseMeta = [&] {
                    subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                        if (sub == tag("EDID")) {
                            worldNames[key] = str(v);
                            if (swapWorld) places[lowerText(worldNames[key])] = key;
                        }
                        if (swapWorld && sub == tag("WNAM") && v.size() == 4)
                            swapWorldParents[key] = resolve(field<uint32_t>(v));
                    });
                };
                if (lenient && result.worldspaceFormId && key != result.worldspaceFormId && !trackCity(key)) {
                    try { parseMeta(); }
                    catch (const std::runtime_error& e) {
                        std::cerr << "[Warning] Skipped " << currentPlugin
                                  << std::format(" WRLD {:08X}: {}\n", key, e.what());
                    }
                } else {
                    parseMeta();
                }
            }
            if (!(flags & 0x20) && result.worldspaceFormId && key == result.worldspaceFormId) {
                if (landInputs) {
                    landInputs->defaultLand.reset();
                    landInputs->minimum.reset();
                    landInputs->maximum.reset();
                    landInputs->inheritedLand = false;
                    landInputs->defaultWater.reset();
                    landInputs->lodWater.reset();
                    landInputs->noWater = false;
                }
                subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                    if (sub == tag("EDID")) {
                        auto edid = str(v);
                        if (!edid.empty()) result.worldspaceEditorId = std::move(edid);
                    }
                    if (!landInputs) return;
                    if (sub == tag("DNAM")) {
                        landInputs->defaultLand = v.size() == 8 ? LandInputs::height(v.first(4)) : std::nullopt;
                        landInputs->defaultWater = LandInputs::height(v, 4);
                    }
                    if (sub == tag("NAM0")) landInputs->minimum = LandInputs::bounds(v);
                    if (sub == tag("NAM9")) landInputs->maximum = LandInputs::bounds(v);
                    if (sub == tag("PNAM")) landInputs->inheritedLand = v.size() != 2 || (v[0] & 1) != 0;
                    if (sub == tag("NAM4")) landInputs->lodWater = LandInputs::height(v);
                    if (sub == tag("DATA") && !v.empty()) landInputs->noWater = (v[0] & 8) != 0;
                });
            }
            if (const auto* spec = trackCity(key) ? citySpecForWorld(key) : nullptr) {
                sharedCities.erase(key);
                if (flags & 0x20) return;
                uint32_t parent{};
                uint16_t inherited{};
                uint8_t data{};
                std::string name;
                subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                    if (sub == tag("EDID")) name = NormalizeVirtualPath(str(v));
                    if (sub == tag("WNAM") && v.size() == 4) parent = resolve(field<uint32_t>(v));
                    if (sub == tag("PNAM") && v.size() == 2) inherited = field<uint16_t>(v);
                    if (sub == tag("DATA") && v.size() == 1) data = v[0];
                });
                // Only canonical walled exterior cities sharing Tamriel coordinates.
                // WNAM alone also admits unrelated caves, siege copies and WhiterunDragonsreachWorld.
                if (parent == result.worldspaceFormId &&
                    (inherited & spec->requiredPnamMask) == spec->requiredPnamMask &&
                    name == spec->edid && (data & 0x7fu) == spec->expectedDataMask)
                    sharedCities.insert(key);
            }
        } else if (id == tag("CELL") && ctx.world && selected(ctx.world)) {
            Cell cell{};
            std::optional<float> water;
            bool hasWater = false;
            cell.world = ctx.world;
            cell.deleted = (flags & 0x20) != 0;
            cell.disabled = (flags & 0x800) != 0;
            subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                if (sub == tag("XCLC")) {
                    cell.x = field<int32_t>(v);
                    cell.y = field<int32_t>(v, 4);
                    cell.grid = !(flags & 0x400);
                }
                if (landInputs && sub == tag("DATA") && !v.empty()) hasWater = (v[0] & 0x0b) == 2;
                if (landInputs && sub == tag("XCLW")) water = LandInputs::height(v);
                if (swapFiles.empty()) return;
                if (sub == tag("EDID") && !cell.deleted) places[lowerText(str(v))] = resolve(local);
                if (sub == tag("XLCN") && v.size() == 4) cell.location = resolve(field<uint32_t>(v));
                if (sub == tag("XCLR"))
                    for (size_t i = 0; i + 4 <= v.size(); i += 4) cell.regions.push_back(resolve(field<uint32_t>(v, i)));
            });
            cells[resolve(local)] = cell;
            if (terrain && ctx.world == result.worldspaceFormId && cell.grid && !cell.deleted && !(flags & 0x800)) {
                terrainCells.emplace(resolve(local), cell);
                if (landInputs && hasWater) landInputs->water.emplace(resolve(local), water);
            }
        } else if ((id == tag("REFR") || (parents && actor)) && refGroup) {
            auto key = resolve(local);
            if (!swapRefNames.empty()) swapRefNames.erase(key);
            // A persistent marker in another world or an interior can control
            // exterior children. Actors are controls only, never placements.
            bool candidate = parents && (flags & 0x400) && !(flags & (0x20 | 0x1000)) && strictForm(local);
            if (parents) {
                auto previous = parentCandidates.find(key);
                if (previous != parentCandidates.end()) {
                    if (previous->second.actor != actor) candidate = false;
                    parentCandidates.erase(previous);
                }
                if (skyrim == 0 && key == 0x14u) candidate = false; // Conflicts with the built-in PlayerRef.
            }
            uint32_t parentBase = 0;
            uint32_t upstream = 0;
            bool opposite = false;
            const bool placement = !actor && !ctx.interior && ctx.world && selected(ctx.world);
            if (!placement) {
                refs.erase(key); // A winning placement can move out of the selected world.
                if (!candidate) return;
            }
            if (placement && !trackCity(ctx.world)) ++result.stats.refsSeen;
            Ref ref{};
            auto& r = ref.instance;
            ref.plain = cityBuildings && trackCity(ctx.world) && ctx.group == 9 && strictForm(local);
            ref.house = ref.plain;
            unsigned houseSeen = 0;
            // A persistent or conditional object must never contribute to a
            // static horizon. Re-evaluate this evidence on every override.
            bool simpleCaster = collectTerrainStatics && placement && ctx.world == result.worldspaceFormId &&
                                ctx.group == 9 && (flags & ~0x40000u) == 0x8000u && strictForm(local);
            unsigned casterSeen = 0;
            // Temporary world placements only. Besides record compression
            // allow Never Fades, Doesn't Light Water and Doesn't Light Landscape.
            constexpr uint32_t pointFlags = 0x40000u | 0x10000u | 0x100u | 0x20000u;
            bool simpleLight = collectStaticLights && placement && ctx.world == result.worldspaceFormId &&
                               ctx.group == 9 && !(flags & ~pointFlags) && strictForm(local);
            unsigned lightSeen = 0;
            ref.cell = ctx.cell;
            ref.winningSlot = masters.back().prefix;
            r.flags = flags;
            r.worldspaceFormId = ctx.world;
            r.formId = key;
            const bool readPlacement = placement && !(flags & (0x20 | 0x800));
            // Extra evidence for two narrow XESP cases. Ordinary FormID resolution
            // and the legacy scan do not depend on these fields.
            const bool owned = parents && readPlacement && skyrim == 0 && ctx.world == result.worldspaceFormId &&
                               !masters.back().light && ref.winningSlot && strictForm(local) &&
                               ParentOwnerSlot(key) == ref.winningSlot;
            const bool localMarker = owned && candidate && ctx.group == 8 &&
                                     (flags & ~(0x40000000u | 0x40000u)) == 0x400u;
            bool localShape = localMarker || (owned && ctx.group == 9 && (flags & ~0x40000u) == 0);
            unsigned localFields = 0;
            const bool questMarker = quest && candidate && ctx.group == 8;
            bool questFieldsOK = quest && placement && ctx.world == (skyrim | 0x1a26fu) &&
                                 (questMarker || (readPlacement && ref.plain));
            unsigned questFields = 0;
            if (readPlacement || candidate) {
                subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                    if (localShape) {
                        unsigned bit = 0;
                        if (sub == tag("NAME") && v.size() == 4 && strictForm(field<uint32_t>(v))) bit = 1;
                        if (sub == tag("DATA") && v.size() == 24) bit = 2;
                        if (!localMarker && sub == tag("XESP") && v.size() == 8 &&
                            SupportedParentFlags(field<uint8_t>(v, 4))) bit = 4;
                        if (!localMarker && sub == tag("XRGD")) bit = 8;
                        if (localMarker && sub == tag("EDID")) bit = 16;
                        if (localMarker && sub == tag("XLRT")) bit = 32;
                        localShape = bit && !(localFields & bit);
                        localFields |= bit;
                    }
                    if (questFieldsOK) {
                        // Only an ordinary direct XESP link, plus location and optional scale.
                        // Marker metadata is read even when initially disabled. This does
                        // not make a disabled REFR an eligible placement.
                        unsigned bit = 0;
                        if (sub == tag("NAME") && v.size() == 4 && strictForm(field<uint32_t>(v))) bit = 1;
                        if (sub == tag("DATA") && v.size() == 24) bit = 2;
                        if (questMarker && sub == tag("EDID") && v.size() >= 2 && v.size() <= 64 &&
                            v.back() == 0 && std::ranges::count(v, uint8_t{}) == 1) {
                            const auto name = NormalizeVirtualPath(str(v));
                            const auto role = std::ranges::find(questRoles, name);
                            if (role != questRoles.end()) {
                                bit = 4;
                                ref.questRole = uint8_t(role - questRoles.begin());
                            }
                        }
                        if (!questMarker && sub == tag("XESP") && v.size() == 8 && strictForm(field<uint32_t>(v)) &&
                            field<uint8_t>(v, 4) == 0) bit = 4;
                        if (!questMarker && sub == tag("XSCL") && v.size() == 4) bit = 8;
                        if (!questMarker && sub == tag("XLRL") && v.size() == 4 && strictForm(field<uint32_t>(v)))
                            bit = 16;
                        questFieldsOK = bit && !(questFields & bit);
                        questFields |= bit;
                    }
                    if (candidate && sub == tag("NAME")) {
                        candidate = !parentBase && v.size() == 4 && strictForm(field<uint32_t>(v));
                        if (candidate) parentBase = resolve(field<uint32_t>(v));
                    }
                    if (candidate && sub == tag("XESP")) {
                        candidate = !upstream && v.size() == 8 && strictForm(field<uint32_t>(v)) &&
                                    SupportedParentFlags(field<uint8_t>(v, 4));
                        if (candidate) {
                            upstream = resolve(field<uint32_t>(v));
                            opposite = (field<uint8_t>(v, 4) & oppositeParent) != 0;
                        }
                    }
                    if (!readPlacement) return; // Disabled parents never reintroduce disabled children.
                    if (simpleLight) {
                        // Unknowns (including enable parents, emittance, scripts
                        // and scale edits) and duplicate fields veto a light.
                        unsigned bit = 0;
                        if (sub == tag("NAME") && v.size() == 4 && strictForm(field<uint32_t>(v))) bit = 1;
                        if (sub == tag("DATA") && v.size() == 24) bit = 2;
                        if (sub == tag("XRDS") && v.size() == 4) {
                            ref.radiusOffset = field<float>(v);
                            bit = 4;
                        }
                        if (sub == tag("XLIG") && (v.size() == 16 || v.size() == 20) &&
                            field<float>(v) == 0 && field<float>(v, 8) == 0 &&
                            (v.size() == 16 || field<uint32_t>(v, 16) == 0)) {
                            ref.fadeOffset = field<float>(v, 4);
                            bit = 8;
                        }
                        if (sub == tag("XLRL") && v.size() == 4 && strictForm(field<uint32_t>(v))) bit = 16;
                        simpleLight = bit && !(lightSeen & bit);
                        lightSeen |= bit;
                    }
                    if (simpleCaster) {
                        unsigned bit = 0;
                        if (sub == tag("NAME") && v.size() == 4 && strictForm(field<uint32_t>(v))) bit = 1;
                        if (sub == tag("DATA") && v.size() == 24) bit = 2;
                        if (sub == tag("XSCL") && v.size() == 4) bit = 4;
                        simpleCaster = bit && !(casterSeen & bit); // Reject XESP, scripts, duplicates and unknowns.
                        casterSeen |= bit;
                    }
                    if (ref.plain || ref.house) {
                        const bool fieldOK =
                            (sub == tag("NAME") && v.size() == 4 && !r.baseFormId && strictForm(field<uint32_t>(v))) ||
                            (sub == tag("DATA") && v.size() == 24 && !ref.hasData) ||
                            (sub == tag("XSCL") && v.size() == 4 && r.scale == 1.f);
                        ref.plain = ref.plain && fieldOK;
                        const unsigned bit = sub == tag("XEMI") ? 1u : sub == tag("XLRL") ? 2u : sub == tag("XSCL") ? 4u : 0u;
                        ref.house = ref.house && !(houseSeen & bit) && (fieldOK ||
                            ((sub == tag("XEMI") || sub == tag("XLRL")) && v.size() == 4 && strictForm(field<uint32_t>(v))));
                        houseSeen |= bit;
                    }
                    // XEMI supplies exterior emittance. USSEP also adds XLRL
                    // (location) on the tower porch. Neither replaces the model.
                    if (cityBuildings && sub != tag("NAME") && sub != tag("DATA") &&
                        sub != tag("XSCL") && sub != tag("XEMI") && sub != tag("XLRL")) ref.simple = false;
                    if (cityBuildings && (sub == tag("XESP") || sub == tag("VMAD") || sub == tag("XTEL")))
                        ref.cityConditional = true;
                    switch (sub) {
                    case tag("EDID"):
                        if (!swapFiles.empty() && !v.empty()) swapRefNames[key] = lowerText(str(v));
                        break;
                    case tag("NAME"): r.baseFormId = resolve(field<uint32_t>(v)); break;
                    case tag("DATA"):
                        r.pos = field<std::array<float, 3>>(v);
                        r.rot = field<std::array<float, 3>>(v, 12);
                        ref.hasData = true;
                        break;
                    case tag("XSCL"): r.scale = field<float>(v); break;
                    case tag("XEMI"):
                        if (v.size() == 4) ref.emittanceSource = resolve(field<uint32_t>(v));
                        break;
                    case tag("XESP"): {
                        const auto raw = field<uint32_t>(v);
                        if (parents) {
                            const bool single = ref.validParentLink && !r.enableParentFormId && v.size() == 8;
                            ref.validParentLink = single && strictForm(raw);
                            // One past the file's own index. Never accept a light
                            // mask, a null local, another field or a special slot.
                            ref.extraSelfIndex = single && owned && (raw >> 24) == masters.size() &&
                                                 (raw >> 24) < 0xfe && (raw & 0xffffffu) != 0
                                                 ? uint8_t(raw >> 24) : 0;
                        }
                        r.enableParentFormId = resolve(raw);
                        r.enableParentFlags = field<uint8_t>(v, 4);
                        // A null malformed subrecord must stay distinct from
                        // an unconditional placement with no XESP at all.
                        if (!ref.validParentLink && !ref.extraSelfIndex) r.enableParentFlags = 0xffu;
                        break;
                    }
                    case tag("XLOD"):
                        r.hasXlod = 1;
                        r.distantLodData = field<std::array<float, 3>>(v);
                        break;
                    }
                });
            }
            ref.terrainStatic = simpleCaster && (casterSeen & 3u) == 3u;
            ref.staticLight = simpleLight && (lightSeen & 3u) == 3u;
            // Veto only. Disabled winners still never enter result.instances, the
            // child list or parent visibility logic. Keep this optional probe small.
            if (cityBuildings && placement && (flags & 0x820u) == 0x800u &&
                (ctx.world == result.worldspaceFormId || ctx.world == (skyrim | 0x1a26fu))) {
                bool valid = bytes.size() <= 65536;
                unsigned names = 0, positions = 0;
                try {
                    if ((flags & 0x40000u) && field<uint32_t>(bytes) > 65536) valid = false;
                    if (valid) subrecords(payload(bytes, flags), [&](uint32_t sub, Bytes v) {
                        if (sub == tag("NAME")) {
                            if (quest) ref.questDormantBase = ++names == 1 && v.size() == 4 && strictForm(field<uint32_t>(v));
                            if (r.baseFormId || v.size() != 4) valid = false;
                            else r.baseFormId = resolve(field<uint32_t>(v));
                        } else if (sub == tag("DATA")) {
                            if (ref.hasData || v.size() != 24) valid = false;
                            else {
                                r.pos = field<std::array<float, 3>>(v);
                                ref.hasData = std::ranges::all_of(r.pos, [](float x) { return std::isfinite(x); });
                            }
                            if (quest) ref.questDormantPosition = ++positions == 1 && v.size() == 24 && ref.hasData;
                        }
                    });
                } catch (const std::runtime_error&) {
                    ref.questDormantBase = ref.questDormantPosition = false;
                    valid = false; // Unknown position vetoes proposals in the same grid cell.
                }
                ref.hasData = valid && ref.hasData && r.baseFormId;
            }
            ref.questFields = questFieldsOK && (questFields & 7u) == 7u;
            if (localShape && std::ranges::all_of(r.pos, [](float x) { return std::isfinite(x); })) {
                ref.localMarker = localMarker && (localFields & 3u) == 3u && parentBase == 0x3bu;
                ref.localControl = !localMarker && (localFields & 7u) == 7u;
            }
            if (candidate && parentBase && parentBase != key)
                parentCandidates.emplace(key, ParentSource{{key, parentBase, (flags >> 11) & 1u},
                                                            upstream, opposite, actor, ref.winningSlot});
            if (placement) refs.Put(ref);
        }
    }
    void walk(Bytes file, Bytes bytes, Context ctx = {}, unsigned depth = 0) {
        if (depth > maxGroupDepth) throw std::runtime_error("Excessive group nesting");
        while (!bytes.empty()) {
            const auto [id, label, form, data] = nextEntry(bytes, file);
            if (id != tag("GRUP")) {
                record(id, form, label, data, ctx);
                continue;
            }
            auto child = ctx;
            child.group = static_cast<int32_t>(form);
            if (form == 0) {
                if (!modelType(label) && label != tag("MATO") && label != tag("CELL") &&
                    label != tag("WRLD") &&
                    !((cityBuildings || landscapeTextures || landSurface || groundSample) && label == tag("TXST")) &&
                    !((landSurface || groundSample || grassLand) && label == tag("LTEX")) &&
                    !(grassLand && label == tag("GRAS")) &&
                    !(landscapeTextures && label == tag("DOBJ")) &&
                    !(collectStaticLights && label == tag("LIGH")) &&
                    !(!swapFiles.empty() && (label == tag("LCTN") || label == tag("REGN"))) &&
                    !(emittance && (label == tag("LIGH") || label == tag("WTHR") || label == tag("REGN")))) continue;
                child.interior = label == tag("CELL");
            }
            if (form == 1) child.world = resolve(label);
            if (form == 6 || form == 8 || form == 9 || form == 10) child.cell = resolve(label);
            if (form == 1 && lenient && result.worldspaceFormId && child.world != result.worldspaceFormId &&
                !trackCity(child.world)) {
                try { walk(file, data, child, depth + 1); }
                catch (const std::runtime_error& e) {
                    std::cerr << "[Warning] Skipped " << currentPlugin
                              << std::format(" WRLD {:08X}: {}\n", child.world, e.what());
                }
            } else {
                walk(file, data, child, depth + 1);
            }
        }
    }

    void plugin(const fs::path& path, Bytes bytes, std::span<const std::string> omittedRecords) {
        ++result.stats.plugins;
        const auto file = bytes;
        const auto name = NormalizeVirtualPath(utf8(path.filename()));
        if (const auto problem = bind(name, bytes, scratch); !problem.empty()) {
            // Bake captures the cooker's stderr in build.log even with discovery disabled.
            std::cerr << "[Warning] Skipped " << problem << '\n';
            return;
        }
        const auto slot = masters.back();
        if (collectSeasons) mastersOf[name].assign(masters.begin(), masters.end() - 1);
        if (pluginNumber < pluginMasters.size()) pluginMasters[pluginNumber] = masters;
        // Keep runtime indices intact for dependent plugins while suppressing generated LOD records.
        if (std::ranges::find(omittedRecords, name) == omittedRecords.end()) {
            if (parents && IsParentOwnerName(name)) {
                parentOwners.emplace(slot.prefix, name);
                // Skyrim's built-in PLYR has no placed REFR in the plugin.
                // Only bind it with the actual Skyrim master in slot zero.
                if (name == "skyrim.esm" && slot.prefix == 0)
                    parentCandidates.emplace(0x14u, ParentSource{{0x14u, 0x7u, 0u}});
            }
            walk(file, bytes);
        }
    }
    bool simpleStatic(const WorldInstance& r, uint32_t expectedFlags, bool allowAlternates = false) const {
        const auto& base = bases.at(r.baseFormId);
        const auto& ref = refs.at(r.formId);
        return r.type == FormType::Static && ref.simple && (r.flags & ~0x40000u) == expectedFlags &&
               cells.at(ref.cell).world == r.worldspaceFormId &&
               (!base.customAppearance || (allowAlternates && !base.alternateTextures.empty())) &&
               !(base.recordFlags & ~(0x40000u | 0x8000u)) && !base.directionalMaterial &&
               r.scale > 0 && std::isfinite(r.scale) && r.rot[0] == 0 && r.rot[1] == 0;
    }

    bool simpleBuilding(const WorldInstance& r) const {
        return (r.formId & 0xff000000u) == skyrim && (r.baseFormId & 0xff000000u) == skyrim &&
               simpleStatic(r, 0);
    }

    bool eligibleCityStatic(const WorldInstance& r) const {
        const auto& base = bases.at(r.baseFormId);
        const auto& ref = refs.at(r.formId);
        constexpr uint32_t allowedRefFlags = 0x40000u | 0x8000u | 0x400u | 0x10000u | 0x200u | 0x08000000u;
        constexpr uint32_t allowedBaseFlags =
            0x40000u | 0x8000u | 0x10000u | 0x20000u | 0x80000u | 0x200u | 0x10800u |
            0x04000000u | 0x08000000u | 0x10000000u | 0x20000000u | 0x40000000u;
        return r.type == FormType::Static && !ref.cityConditional &&
               (r.flags & ~allowedRefFlags) == 0u &&
               cells.at(ref.cell).world == r.worldspaceFormId &&
               (!base.customAppearance || !base.alternateTextures.empty()) &&
               (base.recordFlags & ~allowedBaseFlags) == 0u &&
               r.scale > 0.f && std::isfinite(r.scale) &&
               std::ranges::all_of(r.pos, [](float x) { return std::isfinite(x); }) &&
               std::ranges::all_of(r.rot, [](float x) { return std::isfinite(x); });
    }

    static bool matchesCityPose(const WorldInstance& a, const WorldInstance& b, float maxPosDelta = 0.25f) {
        constexpr float tau = 6.28318530718f;
        if (std::abs(a.scale - b.scale) > 0.02f) return false;
        for (unsigned i = 0; i < 3; ++i) {
            if (std::abs(a.pos[i] - b.pos[i]) > maxPosDelta) return false;
            if (std::abs(std::remainder(a.rot[i] - b.rot[i], tau)) > 0.01f) return false;
        }
        return true;
    }

    static std::string_view fileStem(std::string_view path) {
        const size_t slash = path.find_last_of('\\');
        std::string_view file = slash == std::string_view::npos ? path : path.substr(slash + 1);
        if (file.ends_with(".nif")) file.remove_suffix(4);
        return file;
    }

    static std::optional<std::string_view> stripCityLodSuffix(std::string_view stem) {
        static constexpr std::array<std::string_view, 6> kSuffixes{
            "_lod02", "lod02", "_lod01", "lod01", "_lod", "lod"
        };
        for (const auto suffix : kSuffixes) {
            if (stem.size() > suffix.size() && stem.ends_with(suffix))
                return stem.substr(0, stem.size() - suffix.size());
        }
        return std::nullopt;
    }

    static uint32_t ownerSlot(uint32_t id) { return ParentOwnerSlot(id); }

    // Compare the authored attachment in anchor space. No absolute world
    // positions or load-order slots enter the recipe.
    static bool matchesSocket(const WorldInstance& p, const WorldInstance& r, float x, float y, float z,
                              float scale = 1.f, float yaw = 0.f) {
        constexpr float tau = 6.28318530718f;
        const float c = std::cos(p.rot[2]), s = std::sin(p.rot[2]);
        const float dx = (r.pos[0] - p.pos[0]) / p.scale, dy = (r.pos[1] - p.pos[1]) / p.scale;
        return r.cellX == p.cellX && r.cellY == p.cellY && std::abs(r.scale / p.scale - scale) < .00001f &&
               std::abs(std::remainder(r.rot[2] - p.rot[2] - yaw, tau)) < .00001f &&
               std::abs(c*dx - s*dy - x) <= .0625f && std::abs(s*dx + c*dy - y) <= .0625f &&
               std::abs((r.pos[2] - p.pos[2]) / p.scale - z) <= .0625f;
    }

    // Both worlds already have the complete same building. Only consider an
    // attachment authored with both winning anchors, never surrounding clutter.
    void barracks(CityBuilding& plan, const std::vector<WorldInstance>& children, uint32_t city) const {
        const auto& p = plan.proxy;
        const auto& anchor = bases.at(p.baseFormId);
        const uint32_t author = ownerSlot(p.baseFormId);
        if (author == skyrim || refs.at(p.formId).winningSlot != author || !simpleStatic(p, 0) ||
            NormalizeVirtualPath(anchor.editorId) != "wr_restoreddefences_barrackstower") {
            plan.rejection = "unverified or conditional barracks anchor";
            return;
        }
        const auto nearbyAnchor = [&](const WorldInstance& r) {
            if (bases.at(r.baseFormId).path != anchor.path) return false;
            for (unsigned i = 0; i < 3; ++i)
                if (std::abs(r.pos[i] - p.pos[i]) > 128.f) return false;
            return true;
        };
        const WorldInstance* mirror = nullptr;
        for (const auto& r : children) {
            if (r.worldspaceFormId != city || !nearbyAnchor(r)) continue;
            if (mirror || r.baseFormId != p.baseFormId || r.pos != p.pos || r.rot != p.rot || r.scale != p.scale ||
                r.cellX != p.cellX || r.cellY != p.cellY || !simpleStatic(r, 0) || refs.at(r.formId).winningSlot != author) {
                plan.rejection = "ambiguous or mismatched child anchor";
                return;
            }
            mirror = &r;
        }
        if (!mirror || std::ranges::count_if(result.instances, nearbyAnchor) != 1) {
            plan.rejection = "missing or duplicate barracks anchor";
            return;
        }
        // Verified scaffold socket in model space, independent of position, yaw,
        // uniform scale and full/light load slot. The cooker checks both NIFs.
        for (const auto& r : children) {
            if (r.worldspaceFormId != city || r.baseFormId != (skyrim | 0x684ebu) ||
                ownerSlot(r.formId) != author || refs.at(r.formId).winningSlot != author || !simpleStatic(r, 0x8000u)) continue;
            const auto& b = bases.at(r.baseFormId);
            if (!(b.recordFlags & 0x8000u) || NormalizeVirtualPath(b.editorId) != "wrscafguardtowerlarge01" ||
                b.path != "meshes\\architecture\\whiterun\\wrscaffold\\wrscafguardtowerlarge01.nif") continue;
            if (matchesSocket(p, r, 11.08203125f, 11.90673828f, 537.402832f))
                plan.parts.push_back({r, b.path});
        }
        if (plan.parts.size() != 1) plan.rejection = "no unique unconditional scaffold at the verified socket";
        else plan.dependencies.push_back({p, anchor.path});
    }

    // Do not replace the persistent house or import conditional remodel
    // variants. Only the two independently placed HearthFires pieces qualify.
    void houseTower(CityBuilding& plan, const std::vector<WorldInstance>& children, uint32_t city) const {
        const auto& p = plan.proxy;
        auto master = slots.find("hearthfires.esm");
        if (master == slots.end() || master->second.light || p.baseFormId != (skyrim | 0x917d5u) ||
            bases.at(p.baseFormId).path != "meshes\\architecture\\whiterun\\wrbuildings\\wrbreezehome01lod.nif") return;
        auto it = std::ranges::lower_bound(children, skyrim | 0x2ac8cu, {}, &WorldInstance::formId);
        if (it == children.end() || it->formId != (skyrim | 0x2ac8cu) || it->baseFormId != (skyrim | 0x2ac8bu) ||
            it->worldspaceFormId != city || !simpleStatic(*it, 0x400u) ||
            it->pos != p.pos || it->rot != p.rot || it->scale != p.scale ||
            bases.at(it->baseFormId).path != "meshes\\architecture\\whiterun\\wrbuildings\\wrbreezehome01.nif") return;
        const uint32_t hearth = master->second.prefix;
        const WorldInstance *tower = nullptr, *roof = nullptr;
        for (const auto& r : children) {
            if (r.worldspaceFormId != city || (r.baseFormId != (hearth | 0x3c7cu) &&
                                               r.baseFormId != (hearth | 0x3775u))) continue;
            const bool top = r.baseFormId == (hearth | 0x3775u);
            if (!matchesSocket(p, r, -11.965091f, -162.72934f, top ? 213.69067f : 176.f,
                               .63f, top ? 1.5707963f : -1.5707963f)) continue;
            auto& piece = top ? roof : tower;
            const auto& b = bases.at(r.baseFormId);
            const auto name = top ? "byohbyohwrtowerroofl01" : "byohbyohwrtowerrext01";
            if (piece || !simpleStatic(r, 0) || ownerSlot(r.formId) != refs.at(r.formId).winningSlot ||
                NormalizeVirtualPath(b.editorId) != name ||
                b.path != std::format("meshes\\_byoh\\architecture\\byohhouse\\{}.nif", name)) return;
            piece = &r;
        }
        if (!tower && !roof) return;
        plan.keepAnchor = true;
        if (!tower || !roof || ownerSlot(tower->formId) != ownerSlot(roof->formId)) {
            plan.rejection = "incomplete or mismatched house tower pair";
            return;
        }
        plan.parts = {{*tower, bases.at(tower->baseFormId).path}, {*roof, bases.at(roof->baseFormId).path}};
        plan.dependencies.push_back({p, bases.at(p.baseFormId).path});
    }

    void dragonsreach(CityBuilding& plan, const std::vector<WorldInstance>& children) const {
        // Skyrim.esm local IDs, exact authored poses. Two tower sections are already
        // in Tamriel. Importing those a second time causes coincident surfaces.
        struct Section {
            uint32_t ref, base;
            const char* name;
            std::array<float, 3> pos;
        };
        constexpr Section castle[]{
            {0x5d2be, 0x8fc40, "wrcastlemainbuilding01lod", {28313.123f, 1734.38745f, -1191.52759f}},
            {0x56ac0, 0x56abb, "wrcastlemainbuilding01",    {28313.123f, 1734.38745f, -1191.52759f}},
            {0x56abf, 0x56abc, "wrcastleentrance01",        {27589.0449f, 1010.31006f, -1703.52759f}},
            {0x56ac2, 0x56abd, "wrcastlewoodtower01",       {28313.123f, 1734.38745f, 1022.14581f}},
            {0x8fc42, 0x8fc41, "wrcastlestonetowertop01",   {29218.21875f, 2639.48413f, -167.52759f}},
            {0x5d2bf, 0x56abe, "wrcastlestonetower01",      {29218.21875f, 2639.48413f, -167.52759f}},
            {0x5d2c0, 0x5a08d, "wrcastlestonetower01porch", {29218.21875f, 2639.48413f, -167.52759f}}
        };
        for (const auto& section : castle) {
            const bool parent = section.ref == 0x5d2be || section.ref == 0x5d2bf || section.ref == 0x5d2c0;
            const auto& list = parent ? result.instances : children;
            const uint32_t id = skyrim | section.ref;
            auto it = std::ranges::lower_bound(list, id, {}, &WorldInstance::formId);
            const std::string path = std::string("meshes\\architecture\\whiterun\\wrbuildings\\") + section.name + ".nif";
            const bool ussepPorch = section.ref == 0x5d2c0 && it != list.end() &&
                                    it->pos == std::array{29212.f, 2636.f, -168.f};
            if (it == list.end() || it->formId != id || it->baseFormId != (skyrim | section.base) ||
                it->worldspaceFormId != (skyrim | (parent ? 0x3cu : 0x1a26fu)) || !simpleBuilding(*it) ||
                (it->pos != section.pos && !ussepPorch) || it->scale != 1.f || it->rot[2] != 0.785398185f ||
                bases.at(it->baseFormId).path != path ||
                NormalizeVirtualPath(bases.at(it->baseFormId).editorId) != section.name) {
                plan.rejection = std::format("missing or changed castle section {:08X}", id);
                return;
            }
            if (id != plan.proxy.formId)
                (parent ? plan.dependencies : plan.parts).push_back({*it, path});
        }
    }

    // One independent supplement to a successful, stock house replacement.
    // Resolve plugin-local IDs through the actual load order, including ESL.
    bool huntsmanPorch(CityBuilding& plan, const WorldInstance& detail,
                       const std::vector<WorldInstance>& children, uint32_t city) const {
        const auto& p = plan.proxy;
        const auto jk = slots.find("jks the drunken huntsman.esp");
        const auto pg = slots.find("pg_1.esp"), sets = slots.find("pgpatcher.esp");
        if (jk == slots.end() || pg == slots.end() || sets == slots.end() ||
            p.baseFormId != (skyrim | 0x90baeu) || detail.formId != (skyrim | 0x1cd26u) ||
            detail.baseFormId != (skyrim | 0x1cd25u) || refs.at(p.formId).cell != (skyrim | 0x95fbu) ||
            refs.at(detail.formId).cell != (skyrim | 0x1a27au) || refs.at(p.formId).winningSlot != skyrim ||
            refs.at(detail.formId).winningSlot != skyrim || bases.at(p.baseFormId).winningSlot != skyrim ||
            bases.at(detail.baseFormId).winningSlot != skyrim ||
            NormalizeVirtualPath(bases.at(p.baseFormId).editorId) != "wrhouse02lod" ||
            bases.at(detail.baseFormId).path != "meshes\\architecture\\whiterun\\wrbuildings\\wrhouse02.nif")
            return false;
        struct Socket { uint32_t ref, base; float x, y, z, yaw; };
        constexpr Socket sockets[]{
            {0x828, 0x829, 240.325934f,  -34.778378f, 172.729492f,  1.58359808f},
            {0x80c, 0x819, 219.713008f, -497.145305f, 169.575928f, -1.56799364f},
            {0x846, 0x819, 720.619755f,  -47.310730f, 170.920898f, -3.13799453f}
        };
        struct Surface { uint32_t id; const char *suffix, *stem; };
        constexpr Surface materials[]{
            {0xce, "0", "wrdragontile01"}, {0x10b, "1", "wrtrims01"}, {0x10a, "18", "wrwoodplaster01"}
        };
        const auto owner = jk->second.prefix;
        std::vector<CityPart> parts;
        for (const auto& socket : sockets) {
            const auto id = owner | socket.ref;
            auto r = std::ranges::lower_bound(children, id, {}, &WorldInstance::formId);
            if (r == children.end() || r->formId != id || r->baseFormId != (owner | socket.base) ||
                r->worldspaceFormId != city || refs.at(id).winningSlot != owner ||
                refs.at(id).cell != refs.at(detail.formId).cell || !refs.at(id).plain ||
                !simpleStatic(*r, 0, true) || !matchesSocket(p, *r, socket.x, socket.y, socket.z, .83f, socket.yaw))
                return false;
            const auto& b = bases.at(r->baseFormId);
            const bool wide = socket.base == 0x829;
            const std::string shape = wide ? "SFarmPorch02" : "SFarmPorch01";
            const auto model = NormalizeVirtualPath(shape);
            if (b.winningSlot != pg->second.prefix || (b.recordFlags & ~0x40000u) ||
                NormalizeVirtualPath(b.editorId) != "xjkdrunk" + model ||
                b.path != std::format("meshes\\_pgpatcher_dups\\{}\\architecture\\solitude\\farms\\{}.nif",
                                      wide ? 3 : 1, model) || b.alternateTextures.size() != 3)
                return false;
            for (uint32_t i = 0; i < 3; ++i) {
                const auto& m = materials[i];
                const auto set = sets->second.prefix | m.id;
                const auto path = std::string("textures\\architecture\\whiterun\\") + m.stem;
                const AlternateTexture expected{i, shape + ":" + m.suffix, path + ".dds", path + "_n.dds",
                                                path + "_m.dds", "textures\\cubemaps\\dynamic1pxcubemap_black.dds"};
                if (b.alternateTextures[i] != expected || swaps.at(b.formId)[i].textureSet != set ||
                    textureSets.at(set).winningSlot != sets->second.prefix) return false;
            }
            const auto duplicate = [&](const WorldInstance& other) {
                if (other.formId == id || (other.worldspaceFormId != city &&
                                           other.worldspaceFormId != p.worldspaceFormId)) return false;
                for (unsigned axis = 0; axis < 3; ++axis)
                    if (std::abs(other.pos[axis] - r->pos[axis]) > 128.f) return false;
                const auto& path = bases.at(other.baseFormId).path;
                return path.ends_with("\\sfarmporch01.nif") || path.ends_with("\\sfarmporch02.nif");
            };
            if (std::ranges::any_of(result.instances, duplicate) || std::ranges::any_of(children, duplicate))
                return false;
            parts.push_back({*r, b.path, 0, b.alternateTextures});
        }
        plan.parts = std::move(parts);
        plan.dependencies.push_back({p, bases.at(p.baseFormId).path});
        plan.requiredDetail = detail.formId;
        return true;
    }

    // Unlike a proxy swap these candidates have no native placement at the
    // child position. They cannot be added until the final scene has passed
    // geometric occupancy, support and material checks in the integrated cook.
    void planStandaloneHouses(const std::vector<WorldInstance>& children) {
        const auto city = skyrim | 0x1a26fu;
        if (!sharedCities.contains(city)) return;
        // A dormant native alternative or quest variant at this site is a
        // veto, never a reason to create or reactivate an ordinary placement.
        std::vector<const Ref*> dormant;
        for (const auto& ref : refs.All()) {
            const auto& r = ref.instance;
            if ((r.flags & 0x820u) != 0x800u || (r.worldspaceFormId != city &&
                r.worldspaceFormId != result.worldspaceFormId)) continue;
            const auto b = bases.find(r.baseFormId);
            if (!ref.hasData || (b != bases.end() && IsCityHouseFamily(b->second.path))) dormant.push_back(&ref);
        }
        for (auto r : children) {
            if (r.worldspaceFormId != city || !simpleBuilding(r) || r.scale != 1.f) continue;
            const auto& ref = refs.at(r.formId);
            const auto& cell = cells.at(ref.cell);
            const auto& b = bases.at(r.baseFormId);
            if (!ref.house || !cell.grid || cell.disabled || std::floor(double(r.pos[0]) / 4096.) != r.cellX ||
                std::floor(double(r.pos[1]) / 4096.) != r.cellY || !std::isfinite(r.pos[2]) || !std::isfinite(r.rot[2]) ||
                b.winningSlot != skyrim || (b.recordFlags & ~0x40000u) || !IsCityHousePath(b.path) ||
                !b.path.ends_with("\\" + NormalizeVirtualPath(b.editorId) + ".nif") ||
                std::ranges::any_of(b.distantLod, [](const auto& path) { return !path.empty(); })) continue;
            const auto stem = b.path.substr(0, b.path.size() - 4);
            const auto lod = stem + "lod.nif", alt = stem + "_lod.nif";
            if (std::ranges::any_of(result.meshes, [&](const auto& m) { return m.path == lod || m.path == alt; }))
                continue;
            const auto parent = std::ranges::find_if(result.instances, [&](const auto& p) {
                return p.baseFormId == r.baseFormId && p.type == FormType::Static;
            });
            if (parent == result.instances.end() || result.meshes[parent->meshIndex].type != FormType::Static)
                continue;
            // Another child, including a mod-owned or conditional copy, can
            // make this site ambiguous even if that copy itself is ineligible.
            if (std::ranges::any_of(children, [&](const auto& other) {
                    return other.formId != r.formId && other.worldspaceFormId == city &&
                           std::abs(other.pos[0] - r.pos[0]) <= 128.f &&
                           std::abs(other.pos[1] - r.pos[1]) <= 128.f &&
                           std::abs(other.pos[2] - r.pos[2]) <= 128.f &&
                           IsCityHouseFamily(bases.at(other.baseFormId).path);
                })) continue;
            if (std::ranges::any_of(dormant, [&](const Ref* d) {
                    const auto& p = d->instance;
                    if (d->hasData) return std::abs(p.pos[0] - r.pos[0]) <= 128.f &&
                                             std::abs(p.pos[1] - r.pos[1]) <= 128.f &&
                                             std::abs(p.pos[2] - r.pos[2]) <= 128.f;
                    const auto c = cells.find(d->cell);
                    return c != cells.end() && c->second.grid && c->second.x == r.cellX && c->second.y == r.cellY;
                })) continue;
            r.meshIndex = parent->meshIndex;
            result.houseCandidates.push_back({r});
            // One overflow marker causes rejection of the entire unbounded set.
            if (result.houseCandidates.size() > maxCityHouses) return;
        }
    }

    void planCityBuildings(std::vector<WorldInstance>& children,
                           const std::unordered_map<std::string, uint32_t>& paths) {
        if (result.worldspaceFormId != (skyrim | 0x3c)) return;
        std::ranges::sort(children, {}, &WorldInstance::formId);
        planStandaloneHouses(children);
        // Only parent placements have a canonical mesh index. Children
        // still need to be checked by their current base object.
        std::vector<std::vector<const WorldInstance*>> byMesh(result.meshes.size());
        for (const auto& p : result.instances) byMesh[p.meshIndex].push_back(&p);
        std::vector<const CityWorldSpec*> proxies;
        proxies.reserve(result.meshes.size());
        for (const auto& mesh : result.meshes) proxies.push_back(citySpecForProxyPath(mesh.path));
        std::unordered_map<uint32_t, size_t> owners;
        for (const auto& p : result.instances) {
            const bool castle = p.formId == (skyrim | 0x5d2be);
            const auto* spec = castle ? &kCityWorldSpecs[0] : proxies[p.meshIndex];
            if (!spec) continue;
            const auto& base = bases.at(p.baseFormId);
            const bool isBarracks = base.path.ends_with("\\wrrestoreddefences_barrackstower.nif");
            const std::string_view stem = fileStem(base.path);
            const auto stripped = stripCityLodSuffix(stem);
            if (!castle && !isBarracks) {
                if (!stripped) continue;
                // Whiterun terrain skirts and Markarth crag/landscape LODs are terrain shells, not buildings.
                if (base.path.contains("\\wrterrain\\") || stem.contains("terrain") || stem.contains("landscape") ||
                    stem.contains("crag") || stem.contains("windowglow") || stem.contains("marker") ||
                    base.path.contains("\\effects\\")) continue;
            }
            auto& plan = cityBuildings->emplace_back();
            plan.proxy = p;
            plan.keepAnchor = isBarracks;
            const uint32_t city = skyrim | spec->localId;
            if (!sharedCities.contains(city)) plan.rejection = "unverified child world or inheritance flags";
            else if (isBarracks) barracks(plan, children, city);
            else if (castle) {
                if (!simpleBuilding(p) || !(base.recordFlags & 0x8000u))
                    plan.rejection = "conditional, non-stock or modified proxy";
                else
                    dragonsreach(plan, children);
            } else if (p.formId == (skyrim | 0x917d3u)) {
                // Breezehome is a persistent player home with conditional remodel variants;
                // only verified unconditional HearthFires tower supplements apply.
                houseTower(plan, children, city);
                if (!plan.keepAnchor && plan.rejection.empty())
                    plan.rejection = "no unique unconditional STAT at the identical pose";
            } else if (!eligibleCityStatic(p)) {
                plan.rejection = "conditional or invalid city proxy";
            } else {
                if (stripped) {
                    const std::string_view targetStem = *stripped;
                    const std::string exactPath =
                        base.path.substr(0, base.path.size() - 4 - (stem.size() - targetStem.size())) + ".nif";
                    if (!exactPath.contains("castle") || spec->localId != 0x1a26fu) {
                        // Tier 1: exact stem match. First try tight pose match (0.25u); if absent, allow
                        // Bethesda's authored LOD-vs-full offsets up to 80u (e.g., Jorrvaskr 6u, Stores 9u,
                        // Wind District 35u, Hall of the Dead 77u) while still rejecting moved patches (>=96u).
                        auto matchExactStem = [&](float tol) {
                            for (const auto& r : children) {
                                if (r.worldspaceFormId != city || !matchesCityPose(r, p, tol)) continue;
                                const auto& b = bases.at(r.baseFormId);
                                const std::string_view childStem = fileStem(b.path);
                                if ((b.path == exactPath || childStem == targetStem) && eligibleCityStatic(r))
                                    plan.parts.push_back({r, b.path, 0, b.alternateTextures});
                            }
                        };
                        matchExactStem(0.25f);
                        if (plan.parts.empty()) matchExactStem(80.f);
                        // Tier 2: same-pose structural replacement (e.g., mod-overhauled building or compound anchored
                        // at exact proxy origin). Filter out ENB particle-light overlays and non-building clutter, and
                        // never steal a child already claimed by another proxy.
                        if (plan.parts.empty()) {
                            std::vector<CityPart> samePoseParts;
                            for (const auto& r : children) {
                                if (r.worldspaceFormId != city || !matchesCityPose(r, p, 0.25f)) continue;
                                if (owners.contains(r.formId) || !eligibleCityStatic(r)) continue;
                                const auto& b = bases.at(r.baseFormId);
                                if (b.path == base.path || !b.path.contains("\\architecture\\")) continue;
                                const std::string_view cStem = fileStem(b.path);
                                if (stripCityLodSuffix(cStem) || cStem.starts_with("enb -") ||
                                    cStem.contains("particlelight") || cStem.contains("lightemit") ||
                                    cStem.contains("marker") || cStem.contains("windowglow") ||
                                    cStem.contains("clutter") || b.path.contains("\\effects\\")) continue;
                                samePoseParts.push_back({r, b.path, 0, b.alternateTextures});
                            }
                            if (!samePoseParts.empty() && samePoseParts.size() <= 8) {
                                // Only accept a compound if all parts have distinct paths (duplicate same-path children remain ambiguous).
                                bool dupPath = false;
                                for (size_t i = 0; i < samePoseParts.size() && !dupPath; ++i)
                                    for (size_t j = i + 1; j < samePoseParts.size(); ++j)
                                        if (samePoseParts[i].path == samePoseParts[j].path) { dupPath = true; break; }
                                if (!dupPath) plan.parts = std::move(samePoseParts);
                            }
                        }
                    }
                }
                if (!plan.keepAnchor && plan.rejection.empty() && plan.parts.empty())
                    plan.rejection = "no unique unconditional STAT at the identical pose";
                else if (!plan.keepAnchor && plan.rejection.empty() && plan.parts.size() > 1) {
                    // Reject duplicate copies of the exact same mesh at the same pose.
                    for (size_t i = 0; i < plan.parts.size(); ++i)
                        for (size_t j = i + 1; j < plan.parts.size(); ++j)
                            if (plan.parts[i].path == plan.parts[j].path)
                                plan.rejection = "duplicate child placement at the identical pose";
                }
            }
            if (!plan.rejection.empty()) continue;
            for (const auto& part : plan.parts) {
                // Include mod-created references in duplicate checks.
                // Same city, same mesh and effectively the same site.
                const auto duplicate = [&](const WorldInstance& r) {
                    if (r.formId == part.instance.formId ||
                        (r.worldspaceFormId != city && r.worldspaceFormId != p.worldspaceFormId)) return false;
                    for (unsigned axis = 0; axis != 3; ++axis)
                        if (std::abs(r.pos[axis] - part.instance.pos[axis]) > 128.f) return false;
                    return bases.at(r.baseFormId).path == part.path;
                };
                const auto mesh = paths.find(part.path);
                const bool inParent = mesh != paths.end() &&
                    std::ranges::any_of(byMesh[mesh->second], [&](const auto* r) { return duplicate(*r); });
                if (inParent || std::ranges::any_of(children, duplicate))
                    plan.rejection = "coincident detailed placement";
                auto [it, inserted] = owners.emplace(part.instance.formId, cityBuildings->size() - 1);
                if (!inserted) {
                    plan.rejection = "multiple proxies claim the same child";
                    (*cityBuildings)[it->second].rejection = plan.rejection;
                }
            }
            if (plan.rejection.empty() && p.formId == (skyrim | 0x90bafu) &&
                plan.parts.size() == 1 && slots.contains("jks the drunken huntsman.esp")) {
                CityBuilding porch;
                porch.proxy = p;
                porch.keepAnchor = true;
                if (!huntsmanPorch(porch, plan.parts.front().instance, children, city))
                    porch.rejection = "incomplete, changed or ambiguous inn porch";
                cityBuildings->push_back(std::move(porch));
            }
        }
    }
    void finishTerrain() {
        if (!terrain || deletedWorlds.contains(result.worldspaceFormId)) return;
        int64_t xmin = INT32_MAX, ymin = INT32_MAX, xmax = INT32_MIN, ymax = INT32_MIN;
        std::vector<Land*> sorted;
        for (auto& [id, land] : lands) {
            auto it = terrainCells.find(land.cell);
            if (it == terrainCells.end()) continue;
            const auto& c = it->second;
            xmin = std::min<int64_t>(xmin, c.x);
            ymin = std::min<int64_t>(ymin, c.y);
            xmax = std::max<int64_t>(xmax, int64_t(c.x) + 1);
            ymax = std::max<int64_t>(ymax, int64_t(c.y) + 1);
            sorted.push_back(&land);
        }
        // Fail open on sparse, unsupported extents without allocating a giant rectangle.
        if (sorted.empty() || xmin * 4096 < INT32_MIN || ymin * 4096 < INT32_MIN ||
            xmax * 4096 > INT32_MAX || ymax * 4096 > INT32_MAX) return;
        const auto w = (xmax - xmin) * samplesPerCell + 1;
        const auto h = (ymax - ymin) * samplesPerCell + 1;
        if (w > TerrainMaxDimension || h > TerrainMaxDimension) return;
        TerrainHeightfield output{int32_t(xmin * 4096), int32_t(ymin * 4096), uint32_t(w), uint32_t(h), {}};
        output.samples.resize(size_t(w * h));
        // Different LAND forms can share coordinates. Resolve those and mismatched
        // shared edges deterministically in winning record order.
        std::ranges::sort(sorted, {}, &Land::order);
        for (const auto* land : sorted) {
            const auto& cell = terrainCells.at(land->cell);
            const size_t offset = size_t(((cell.y - ymin) * w + cell.x - xmin) * samplesPerCell);
            for (size_t y = 0; y <= samplesPerCell; ++y)
                std::copy_n(land->samples.data() + y * (samplesPerCell + 1), samplesPerCell + 1,
                            output.samples.data() + offset + y * output.width);
        }
        *terrain = std::move(output);
        // Sample before finishSurface() consumes and resets land->detail.
        if (groundSample) finishGroundSample(sorted);
        if (landSurface) finishSurface(sorted);
    }
    static std::vector<LandCoord> selectGroundBlocks(const std::map<LandCoord, size_t>& blockCounts,
                                                     std::vector<int32_t>& xs, std::vector<int32_t>& ys) {
        std::vector<LandCoord> chosen;
        if (blockCounts.empty() || xs.empty()) return chosen;
        std::nth_element(xs.begin(), xs.begin() + xs.size() / 2, xs.end());
        std::nth_element(ys.begin(), ys.begin() + ys.size() / 2, ys.end());
        const int64_t medX = xs[xs.size() / 2], medY = ys[ys.size() / 2];
        struct Ranked {
            LandCoord coord;
            size_t count;
            int64_t dist2;
        };
        std::vector<Ranked> ranked;
        ranked.reserve(blockCounts.size());
        for (const auto& [coord, count] : blockCounts) {
            const int64_t dx = int64_t(coord.first) + 2 - medX;
            const int64_t dy = int64_t(coord.second) + 2 - medY;
            ranked.push_back({coord, count, dx * dx + dy * dy});
        }
        auto tier = [](size_t n) { return n >= 12 ? 0 : n >= 4 ? 1 : 2; };
        std::ranges::sort(ranked, [&](const Ranked& a, const Ranked& b) {
            if (tier(a.count) != tier(b.count)) return tier(a.count) < tier(b.count);
            if (a.dist2 != b.dist2) return a.dist2 < b.dist2;
            return a.coord < b.coord;
        });
        constexpr size_t kMaxBlocks = 24;
        const size_t keep = std::min(kMaxBlocks, ranked.size());
        chosen.reserve(keep);
        for (size_t i = 0; i < keep; ++i)
            chosen.push_back(ranked[i].coord);
        return chosen;
    }
    void finishGroundSample(const std::vector<Land*>& sorted) {
        std::map<LandCoord, const Land*> winners;
        std::map<LandCoord, size_t> blockCounts;
        std::vector<int32_t> xs, ys;
        xs.reserve(sorted.size());
        ys.reserve(sorted.size());
        for (const auto* land : sorted) {
            const auto& c = terrainCells.at(land->cell);
            winners[{c.x, c.y}] = land;
        }
        for (const auto& [coord, _] : winners) {
            xs.push_back(coord.first);
            ys.push_back(coord.second);
            ++blockCounts[{floorBlock4(coord.first), floorBlock4(coord.second)}];
        }
        const auto rankedBlocks = selectGroundBlocks(blockCounts, xs, ys);
        const std::set<LandCoord> selected(rankedBlocks.begin(), rankedBlocks.end());
        std::unordered_map<std::string, uint32_t> pathToIndex;
        std::map<LandCoord, GroundAlbedoSample::Block> outBlocks;
        for (const auto& [coord, land] : winners) {
            const LandCoord bcoord{floorBlock4(coord.first), floorBlock4(coord.second)};
            if (!selected.contains(bcoord)) continue;
            std::shared_ptr<CellAlbedo> cellAlbedo = land->albedo;
            if (!cellAlbedo && land->detail) cellAlbedo = summarizeLandTile(*land->detail);
            if (!cellAlbedo || cellAlbedo->ltexWeights.empty()) continue;
            std::vector<std::pair<uint32_t, float>> resolved;
            float wtot = 0.f;
            for (const auto& [ltex, weight] : cellAlbedo->ltexWeights) {
                const auto lt = landTextures.find(ltex);
                if (lt == landTextures.end()) continue;
                const auto df = landDiffuse.find(lt->second);
                if (df == landDiffuse.end()) continue;
                auto [it, inserted] = pathToIndex.emplace(df->second, uint32_t(groundSample->diffusePaths.size()));
                if (inserted) groundSample->diffusePaths.push_back(df->second);
                resolved.emplace_back(it->second, weight);
                wtot += weight;
            }
            if (wtot < 0.5f) continue;
            auto& block = outBlocks[bcoord];
            block.bx = bcoord.first;
            block.by = bcoord.second;
            ++block.cells;
            const float inv = 1.f / wtot;
            for (const auto& [idx, weight] : resolved) {
                const float w = weight * inv;
                auto it = std::ranges::find(block.layers, idx, &GroundAlbedoSample::Layer::diffuseIndex);
                if (it == block.layers.end()) {
                    block.layers.push_back({idx, w, w * cellAlbedo->vclr[0], w * cellAlbedo->vclr[1],
                                            w * cellAlbedo->vclr[2]});
                } else {
                    it->weight += w;
                    it->r += w * cellAlbedo->vclr[0];
                    it->g += w * cellAlbedo->vclr[1];
                    it->b += w * cellAlbedo->vclr[2];
                }
            }
        }
        groundSample->blocks.reserve(outBlocks.size());
        for (const auto& bcoord : rankedBlocks) {
            const auto it = outBlocks.find(bcoord);
            if (it != outBlocks.end() && it->second.cells > 0)
                groundSample->blocks.push_back(std::move(it->second));
        }
    }
    void finishSurface(const std::vector<Land*>& sorted) {
        // Match the shadow grid's last-writer rule. Propagate each winner
        // to already processed neighbours, including diagonal corners.
        auto& tiles = landSurface->tiles;
        if (landInputs) {
            auto& materials = landSurface->materials.emplace();
            const auto& in = *landInputs;
            // DNAM is in world units, unlike VHGT offsets. A submerged
            // background needs no mesh. Missing data keeps the sparse cut.
            if (in.defaultLand && in.defaultWater && *in.defaultLand > *in.defaultWater &&
                in.minimum && in.maximum && !in.inheritedLand && !in.noWater) {
                const auto code = 32768 + std::lround(*in.defaultLand * .5f);
                if (code > 0 && code <= 65535)
                    materials.defaults = LandDefaults{*in.minimum, *in.maximum, uint16_t(code)};
            }
        }
        for (auto* land : sorted) {
            const auto& c = terrainCells.at(land->cell);
            if (c.x < -128 || c.x >= 128 || c.y < -128 || c.y >= 128) continue;
            auto& tile = tiles[{c.x, c.y}];
            if (landInputs) landSurface->materials->nativeEdges.erase({c.x, c.y});
            if (landInputs && !landInputs->noWater) {
                auto& planes = landSurface->materials->water;
                planes.erase({c.x, c.y});
                const auto it = landInputs->water.find(land->cell);
                if (it != landInputs->water.end()) {
                    const auto fallback = landInputs->defaultWater ? landInputs->defaultWater : landInputs->lodWater;
                    if (const auto plane = it->second ? it->second : fallback) planes[{c.x, c.y}] = *plane;
                }
            }
            tile = *land->detail;
            land->detail.reset();
            for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                const auto other = tiles.find({c.x + dx, c.y + dy});
                if (other == tiles.end()) continue;
                for (int y = dy > 0 ? 32 : 0; y <= (dy < 0 ? 0 : 32); ++y) {
                    for (int x = dx > 0 ? 32 : 0; x <= (dx < 0 ? 0 : 32); ++x) {
                        const auto dst = size_t((y - dy * 32) * 33 + x - dx * 32);
                        auto& previous = other->second.samples[dst].height;
                        const auto winner = tile.samples[size_t(y * 33 + x)].height;
                        // Up to three successive neighbours can write the
                        // same corner. Preserve the cell's first value.
                        if (landInputs && previous != winner)
                            landSurface->materials->nativeEdges[other->first].try_emplace(uint16_t(dst), previous);
                        previous = winner;
                    }
                }
            }
        }
        const bool snowed = seasonal(result.worldspaceFormId);
        for (auto& [coord, tile] : tiles) {
            for (auto& q : tile.quads) {
                if (snowed) for (auto& form : q.layers) {
                    const auto to = season.Apply(form);
                    const auto set = landTextures.find(to);
                    if (!form || to == form || set == landTextures.end() || !landDiffuse.contains(set->second)) continue;
                    form = to;
                    ++result.stats.seasonLand;
                }
                for (const auto form : q.layers) {
                    if (const auto it = landTextures.find(form); it != landTextures.end()) {
                        if (const auto d = landDiffuse.find(it->second); d != landDiffuse.end()) {
                            landSurface->diffuse.emplace(form, d->second);
                            if (landInputs) {
                                const auto n = landInputs->normal.find(it->second);
                                if (n != landInputs->normal.end()) landSurface->materials->normal.emplace(form, n->second);
                            }
                        }
                    }
                }
            }
        }
    }
    std::string planQuestTrees(const std::vector<WorldInstance>& children) const {
        const auto city = skyrim | 0x1a26fu;
        if (!parents || !cityBuildings || skyrim == UINT32_MAX || !sharedCities.contains(city))
            return "no inherited WhiterunWorld";
        const auto growth = slots.find(std::string(questGrowthOwner));
        if (growth == slots.end()) return "missing growth plugin";
        auto& copy = quest->catalog;
        copy = *parents;
        std::array<uint32_t, questRoles.size()> markers{};
        for (const auto& ref : refs.All()) {
            const auto id = ref.instance.formId;
            if (ref.questRole >= markers.size() || !ref.questFields || ref.instance.worldspaceFormId != city)
                continue;
            const auto n = ref.questRole;
            const auto parent = parentCandidates.find(id);
            const auto cell = cells.find(ref.cell);
            const auto owner = n < 3 ? skyrim : growth->second.prefix;
            if (markers[n] || parent == parentCandidates.end() || parent->second.upstream || parent->second.actor ||
                parent->second.state != ParentSource::State::unseen || parent->second.control.baseFormId != (skyrim | 0x3bu) ||
                cell == cells.end() || cell->second.deleted || cell->second.disabled || cell->second.world != city || cell->second.grid ||
                ParentOwnerSlot(id) != owner || ref.winningSlot != owner ||
                parent->second.control.initiallyDisabled != uint32_t(n != 0) ||
                (ref.instance.flags & ~(0x40000000u | 0x40000u | 0x800u)) != 0x400u)
                return "invalid, shared or ambiguous marker " + std::string(questRoles[n]);
            markers[n] = id;
            copy.parents.push_back(parent->second.control);
        }
        if (std::ranges::find(markers, 0u) != markers.end() || copy.parents.size() > 65535)
            return "missing or ineligible quest marker";
        std::ranges::sort(copy.parents, {}, &EnableParent::formId);

        // The stock sapling is the anchor. Its marker also controls nearby
        // ornamental shrubs, so do not promote all children of a marker.
        const WorldInstance* anchor = nullptr;
        for (const auto& r : children) {
            if (r.worldspaceFormId != city || r.enableParentFormId != markers[2] ||
                r.type != FormType::Tree || NormalizeVirtualPath(bases.at(r.baseFormId).editorId) !=
                    "treewrtemplesapling01") continue;
            if (anchor) return "ambiguous sapling anchor";
            anchor = &r;
        }
        if (!anchor) return "missing sapling anchor";
        auto nearAnchor = [&](const WorldInstance& p) {
            for (size_t j = 0; j < 3; ++j)
                if (std::abs(p.pos[j] - anchor->pos[j]) > 128.f) return false;
            return true;
        };
        // A dormant alternative can be enabled later. Never convert it
        // into a candidate, and veto the group when a competing tree could
        // occupy this site. Use the same read-only probe as standalone houses.
        for (const auto& ref : refs.All()) {
            const auto id = ref.instance.formId;
            const auto& p = ref.instance;
            if ((p.flags & 0x820u) != 0x800u || (p.worldspaceFormId != city &&
                p.worldspaceFormId != result.worldspaceFormId)) continue;
            // The six verified persistent markers are controls, never alternative trees.
            if (std::ranges::find(markers, id) != markers.end()) continue;
            const auto cell = cells.find(ref.cell);
            if (cell == cells.end() || cell->second.deleted) continue;
            // Keep the veto local even for a truncated or over-budget record. A
            // persistent cell has no useful grid coordinates, so use a reliable
            // DATA position whenever available, including when NAME is absent.
            const bool sameCell = cell->second.grid && cell->second.x == anchor->cellX &&
                                  cell->second.y == anchor->cellY;
            if (!(ref.questDormantPosition ? nearAnchor(p) : sameCell)) continue;
            const auto base = bases.find(p.baseFormId);
            if (!ref.questDormantBase || base == bases.end())
                return "unknown dormant placement near quest site";
            if (base->second.type == FormType::Tree) return "dormant tree near quest site";
        }
        for (const auto& p : result.instances)
            if ((nearAnchor(p) && (p.type == FormType::Tree || p.type == FormType::Static)) ||
                std::ranges::find(markers, p.enableParentFormId) != markers.end())
                return "existing or shared Tamriel representative";

        for (size_t i = 0; i < markers.size(); ++i) {
            const WorldInstance* chosen = nullptr;
            for (const auto& r : children) {
                if (r.worldspaceFormId != city || r.type != FormType::Tree || !nearAnchor(r)) continue;
                // Harvestable TREE records can be flowers at the base of the tree.
                if (!r.enableParentFormId && r.scale > 0 && r.scale <= 1.f &&
                    smallHarvestables.contains(r.baseFormId)) continue;
                if (std::ranges::find(markers, r.enableParentFormId) == markers.end())
                    return "unrecognized competing tree at quest site";
                if (r.enableParentFormId != markers[i]) continue;
                if (chosen) return "ambiguous stage at quest site";
                chosen = &r;
            }
            if (!chosen) return "missing tree for " + std::string(questRoles[i]);
            const auto& r = *chosen;
            const auto& ref = refs.at(r.formId);
            const auto& cell = cells.at(ref.cell);
            const auto& b = bases.at(r.baseFormId);
            if (!ref.questFields || !ref.validParentLink || !cell.grid || cell.disabled || cell.world != city ||
                (r.flags & ~0x40000u) || (b.recordFlags & ~0x40000u) || b.customAppearance ||
                ParentOwnerSlot(r.formId) != ParentOwnerSlot(markers[i]) || r.enableParentFlags ||
                r.rot[0] != 0 || r.rot[1] != 0 || !std::isfinite(r.rot[2]) || !std::isfinite(r.pos[2]) ||
                !(r.scale >= .4f && r.scale <= 2.f) || std::floor(double(r.pos[0]) / 4096.) != r.cellX ||
                std::floor(double(r.pos[1]) / 4096.) != r.cellY)
                return "unsupported tree state " + std::string(questRoles[i]);
            for (const auto slot : {skyrim, ParentOwnerSlot(r.formId), ParentOwnerSlot(r.baseFormId),
                                    ref.winningSlot, b.winningSlot}) {
                const auto it = parentOwners.find(slot);
                if (it == parentOwners.end()) return "missing quest tree owner";
                copy.owners.emplace(slot, it->second);
            }
            copy.questTrees.push_back({uint32_t(i), r.formId, r.baseFormId, markers[i], UINT32_MAX,
                                       city, ref.winningSlot, b.winningSlot, r.cellX, r.cellY, r.pos, r.rot[2], r.scale});
            quest->paths[i] = b.path;
        }
        return {};
    }

    // Resolve only after the last override. A visiting node stays unresolved
    // on a cycle, missing ancestor or unsupported owner. Memoizing both outcomes
    // bounds work by the number of controls, even for deep shared chains.
    bool resolveParent(ParentSource& start) {
        using State = ParentSource::State;
        std::vector<ParentSource*> path;
        auto* node = &start;
        while (node->state != State::resolved) {
            if (node->state == State::unresolved) return false;
            node->state = State::unresolved;
            if (!parentOwners.contains(ParentOwnerSlot(node->control.formId)) ||
                !parentOwners.contains(ParentOwnerSlot(node->control.baseFormId))) return false;
            if (!node->upstream) {
                node->state = State::resolved;
                break;
            }
            path.push_back(node);
            const auto it = parentCandidates.find(node->upstream);
            if (it == parentCandidates.end()) return false;
            node = &it->second;
        }
        auto disabled = node->control.initiallyDisabled;
        while (!path.empty()) {
            node = path.back();
            path.pop_back();
            disabled ^= uint32_t(node->opposite);
            node->control.initiallyDisabled = disabled;
            node->state = State::resolved;
        }
        return true;
    }
    bool ownedMarker(uint32_t id, uint32_t slot) const {
        const auto it = parentCandidates.find(id);
        return ParentOwnerSlot(id) == slot && it != parentCandidates.end() && it->second.winningSlot == slot &&
               !it->second.actor && !it->second.upstream && it->second.control.baseFormId == 0x3b &&
               parentOwners.contains(slot) && parentOwners.contains(0);
    }
    // Only the integrated XESP scan may use these rules. Consult the untouched
    // winning references, so a previous repair cannot justify a second hop.
    bool recoverLocalParent(WorldInstance& child, const Ref& source) {
        const auto id = child.enableParentFormId;
        if (!id || !source.localControl || child.type != FormType::Static) return false;
        const auto winner = refs.find(id);
        if (!winner) return false;
        const auto& parent = *winner;
        const auto& p = parent.instance;
        const auto& cell = cells.at(source.cell);
        if (parent.winningSlot != source.winningSlot || p.worldspaceFormId != child.worldspaceFormId ||
            !cell.grid || cell.disabled || cell.world != child.worldspaceFormId)
            return false;
        if (source.extraSelfIndex) {
            // CommonLib TESFile::GetRuntimeFormID maps non-master indices to
            // this file. Require a canonical, colocated winning XMarker too.
            // An editor marker may have no entry in the renderable SWLD.
            const auto markerCell = cells.find(parent.cell);
            if (!parent.localMarker || !ownedMarker(id, source.winningSlot) || markerCell == cells.end() ||
                markerCell->second.deleted || markerCell->second.disabled || markerCell->second.world != cell.world ||
                p.pos[0] != child.pos[0] || p.pos[1] != child.pos[1] ||
                std::floor(double(p.pos[0]) / 4096.) != child.cellX || std::floor(double(p.pos[1]) / 4096.) != child.cellY)
                return false;
            const auto raw = (uint32_t(source.extraSelfIndex) << 24) | (id & 0xffffffu);
            result.stats.noncanonicalMarker.record(child.formId, raw, id);
            return true;
        }
        // A temporary scene object is eligible only when its own condition is
        // a strict direct link. Both objects then follow the same live marker.
        if (!source.validParentLink || !parent.localControl || !parent.validParentLink ||
            parent.cell != source.cell || (p.type != FormType::Static && p.type != FormType::MovableStatic) ||
            !std::ranges::binary_search(result.instances, id, {}, &WorldInstance::formId) ||
            !ownedMarker(p.enableParentFormId, source.winningSlot))
            return false;
        child.enableParentFormId = p.enableParentFormId;
        child.enableParentFlags ^= p.enableParentFlags & oppositeParent;
        result.stats.temporaryParent.record(child.formId, id, child.enableParentFormId);
        return true;
    }
    void finishParents() {
        parents->worldspaceFormId = result.worldspaceFormId;
        parents->loadOrderHash = result.loadOrderHash;
        std::unordered_set<uint32_t> withheld;
        for (auto& r : result.instances) {
            if (!r.enableParentFormId) continue;
            const auto& source = refs.at(r.formId);
            if (!source.validParentLink || !parentCandidates.contains(r.enableParentFormId)) {
                if (!recoverLocalParent(r, source) && !source.validParentLink) {
                    // Withhold any aliased control.
                    withheld.insert(r.enableParentFormId);
                    parentCandidates.erase(r.enableParentFormId);
                    r.enableParentFlags = 0xffu;
                }
            }
        }

        // A later malformed XESP can invalidate an earlier child's control.
        // Diagnose only after all repairs and vetoes, in winning REFR order.
        std::unordered_set<uint32_t> emitted;
        std::map<std::tuple<uint32_t, uint32_t, std::string_view>, UnresolvedParentLink> unresolved;
        for (const auto& r : result.instances) {
            const auto id = r.enableParentFormId, flags = r.enableParentFlags;
            if (!id && !flags) continue;
            auto it = parentCandidates.find(id);
            std::string_view reason;
            if (!id || withheld.contains(id)) reason = "aliased-or-invalid-link";
            else if (!SupportedParentFlags(flags)) reason = "unsupported-flags";
            else if (it == parentCandidates.end()) {
                const auto* parent = refs.find(id);
                if (!parent) reason = "missing-ref";
                else if (parent->instance.flags & 0x20) reason = "deleted-ref";
                else if (!(parent->instance.flags & 0x400)) reason = "non-persistent";
                else reason = "invalid-control";
            } else if (!resolveParent(it->second)) reason = "unresolved-chain";
            if (!reason.empty()) {
                auto& group = unresolved[{id, flags, reason}];
                if (!group.count) {
                    group = {id, flags, 0, r.formId, reason};
                    if (id) group.ownerPlugin = pluginNames.at(ParentOwnerSlot(id));
                    if (const auto* parent = refs.find(id))
                        group.winningPlugin = pluginNames.at(parent->winningSlot);
                    else if (it != parentCandidates.end())
                        group.winningPlugin = pluginNames.at(it->second.winningSlot);
                }
                ++group.count;
                continue;
            }
            if (!emitted.insert(id).second) continue;
            // Keep the immediate control. A live read of that reference can
            // supersede the derived initial state without re-walking the chain.
            const auto& control = it->second.control;
            for (auto slot : {ParentOwnerSlot(control.formId), ParentOwnerSlot(control.baseFormId)}) {
                parents->owners.emplace(slot, parentOwners.at(slot));
            }
            parents->parents.push_back(control);
        }
        std::ranges::sort(parents->parents, {}, &EnableParent::formId);
        for (auto& [key, group] : unresolved) result.stats.unresolvedParents.push_back(std::move(group));
    }
    void finishEmittance() {
        emittance->loadOrderHash = result.loadOrderHash;
        emittance->worldspaceFormId = result.worldspaceFormId;
        auto resolveSource = [&](uint32_t sourceId, EmittanceSource& out) -> bool {
            if (!sourceId) return false;
            if (const auto it = lightEmittance.find(sourceId); it != lightEmittance.end()) {
                out.sourceFormId = sourceId;
                out.kind = static_cast<uint32_t>(EmittanceKind::Light);
                out.colors.fill(it->second);
                return true;
            }
            if (const auto rit = regionWeather.find(sourceId); rit != regionWeather.end()) {
                if (const auto wit = weatherEmittance.find(rit->second); wit != weatherEmittance.end()) {
                    out.sourceFormId = sourceId;
                    out.kind = static_cast<uint32_t>(EmittanceKind::Region);
                    out.colors = wit->second;
                    return true;
                }
            }
            return false;
        };
        std::unordered_map<uint32_t, uint32_t> placementToSource;
        auto recordPlacement = [&](uint32_t placementId, uint32_t fallbackSource = 0) {
            if (!placementId) return;
            uint32_t srcId = 0;
            if (const auto* ref = refs.find(placementId)) srcId = ref->emittanceSource;
            if (!srcId) srcId = fallbackSource;
            EmittanceSource resolved{};
            if (resolveSource(srcId, resolved))
                placementToSource.try_emplace(placementId, srcId);
        };
        for (const auto& r : result.instances) recordPlacement(r.formId);
        for (const auto& h : result.cityHouses) recordPlacement(h.child.formId);
        if (cityBuildings) {
            for (const auto& b : *cityBuildings) {
                uint32_t proxySrc = 0;
                if (const auto* ref = refs.find(b.proxy.formId)) proxySrc = ref->emittanceSource;
                for (const auto& part : b.parts) recordPlacement(part.instance.formId, proxySrc);
            }
        }
        std::unordered_map<uint32_t, uint32_t> counts;
        for (const auto& [placementId, srcId] : placementToSource) ++counts[srcId];
        std::vector<std::pair<uint32_t, uint32_t>> ranked(counts.begin(), counts.end());
        if (ranked.size() > kMaxEmittanceSources) {
            std::ranges::sort(ranked, [](const auto& a, const auto& b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            });
            ranked.resize(kMaxEmittanceSources);
        }
        std::ranges::sort(ranked, {}, &std::pair<uint32_t, uint32_t>::first);
        std::unordered_map<uint32_t, uint32_t> sourceToIndex;
        emittance->sources.reserve(ranked.size());
        for (const auto& [srcId, _] : ranked) {
            EmittanceSource s{};
            if (!resolveSource(srcId, s)) continue;
            emittance->sources.push_back(s);
            sourceToIndex[srcId] = static_cast<uint32_t>(emittance->sources.size()); // 1-based
        }
        emittance->assignments.reserve(placementToSource.size());
        for (const auto& [placementId, srcId] : placementToSource) {
            if (const auto it = sourceToIndex.find(srcId); it != sourceToIndex.end())
                emittance->assignments.push_back({placementId, it->second});
        }
        std::ranges::sort(emittance->assignments, {}, &EmittanceAssignment::placementFormId);
    }
    // Which of several forms with one editor ID counts depends on the order of these maps, and a copy of a
    // map has another order. So this is settled once, before the seasons work on copies.
    struct Names {
        std::unordered_map<std::string, uint32_t> swaps, season;
        uint32_t winterMaterial{};
    };
    std::shared_ptr<const Names> forms;
    // Only the ground that no later plugin replaced is unpacked. That goes side by side.
    void settleLands(const std::vector<fs::path>& plugins) {
        std::vector<std::pair<const uint32_t, Land>*> stored;
        for (auto& land : lands) if (!land.second.stored.empty()) stored.push_back(&land);
        std::set<LandCoord> selectedBlocks;
        if (groundSample && !landSurface && !stored.empty()) {
            std::map<LandCoord, size_t> blockCounts;
            std::vector<int32_t> xs, ys;
            xs.reserve(stored.size());
            ys.reserve(stored.size());
            for (const auto* entry : stored) {
                const auto it = terrainCells.find(entry->second.cell);
                if (it == terrainCells.end()) continue;
                xs.push_back(it->second.x);
                ys.push_back(it->second.y);
                ++blockCounts[{floorBlock4(it->second.x), floorBlock4(it->second.y)}];
            }
            const auto rankedBlocks = selectGroundBlocks(blockCounts, xs, ys);
            selectedBlocks.insert(rankedBlocks.begin(), rankedBlocks.end());
        }
        std::vector<uint8_t> good(stored.size());
        ParallelFor(stored.size(), std::thread::hardware_concurrency(), [&](size_t i) {
            auto& land = stored[i]->second;
            thread_local std::vector<uint8_t> unpacked;
            try {
                const auto data = unpack(land.stored, land.compressed, unpacked, tag("LAND"), stored[i]->first);
                good[i] = readLand(data, land);
                if (good[i] && (grassLand || !selectedBlocks.empty()) && land.plugin < pluginMasters.size() &&
                    !pluginMasters[land.plugin].empty()) {
                    const auto it = terrainCells.find(land.cell);
                    const bool sample = it != terrainCells.end() &&
                        selectedBlocks.contains({floorBlock4(it->second.x), floorBlock4(it->second.y)});
                    if (it != terrainCells.end() && (grassLand || sample)) {
                        LandTile tmp{};
                        if (grassLand) land.painting = std::make_shared<GrassTile>();
                        readLandDetailWith(data, tmp, pluginMasters[land.plugin], skyrim, land.painting.get());
                        if (sample) land.albedo = summarizeLandTile(tmp);
                    }
                }
            } catch (const std::exception& e) {
                throw std::runtime_error(utf8(plugins[land.plugin]) + ": " + e.what());
            }
            std::vector<uint8_t>().swap(land.stored);
        });
        std::vector<std::vector<Slot>>().swap(pluginMasters);
        for (size_t i = 0; i < stored.size(); ++i) if (!good[i]) lands.erase(uint32_t(stored[i]->first));
        if (grassLand) {
            std::vector<Land*> painted;
            for (auto& [key, land] : lands)
                if (land.painting && terrainCells.contains(land.cell)) painted.push_back(&land);
            std::ranges::sort(painted, {}, &Land::order);
            for (auto* land : painted) {
                const auto& c = terrainCells.at(land->cell);
                grassLand->tiles[{c.x, c.y}] = std::move(land->painting);
            }
        }
    }
    void settleNames() {
        auto names = std::make_shared<Names>();
        if (!swapFiles.empty()) {
            for (const auto& [id, base] : bases) if (!base.editorId.empty()) names->swaps.emplace(lowerText(base.editorId), id);
            for (auto& [id, name] : swapRefNames) names->swaps.emplace(std::move(name), id);
            swapRefNames.clear();
        }
        if (collectSeasons) {
            for (const auto& [id, name] : landNames) names->season.emplace(name, id);
            for (const auto& [id, base] : bases) if (!base.editorId.empty()) names->season.emplace(lowerText(base.editorId), id);
            const auto material = std::ranges::find_if(materialNames, [](const auto& m) {
                return m.second == "sos_win_snowmaterialobjectmp";
            });
            if (material != materialNames.end()) names->winterMaterial = material->first;
        }
        forms = std::move(names);
    }
    BaseSwaps readSwaps() {
        if (swapFiles.empty()) return BaseSwaps{};
        BaseSwaps rules(swapFiles.front().version);
        const auto version = static_cast<uint32_t>(swapFiles.front().version);
        result.loadOrderHash = XXH64(&version, sizeof(version), result.loadOrderHash);
        for (const auto& [prefix, name] : pluginNames) rules.AddPlugin(prefix, name);
        const auto& names = forms->swaps;
        const auto find = [&](std::string_view text) -> uint32_t {
            if (const auto mark = text.find('~'); mark != text.npos) {
                const auto slot = slots.find(NormalizeVirtualPath(std::string(text.substr(mark + 1))));
                if (slot == slots.end()) return 0;
                const auto id = uint32_t(std::strtoul(std::string(text.substr(0, mark)).c_str(), nullptr, 16));
                return slot->second.prefix | (id & (slot->second.light ? 0xfffu : 0xffffffu));
            }
            const auto key = lowerText(text);
            if (const auto it = names.find(key); it != names.end()) return it->second;
            const auto place = places.find(key);
            return place == places.end() ? 0u : place->second;
        };
        for (const auto& file : swapFiles) {
            std::ifstream in(file.path, std::ios::binary);
            const std::string text(std::istreambuf_iterator<char>(in), {});
            if (!in.good() && !in.eof()) throw std::runtime_error("Cannot read " + file.path.string());
            rules.Read(text, find, [&](uint32_t id) { return swapPlaces.contains(id) || cells.contains(id); });
            // A changed rule changes the world just like a changed plugin.
            result.loadOrderHash = XXH64(file.name.data(), file.name.size(), result.loadOrderHash);
            result.loadOrderHash = XXH64(text.data(), text.size(), result.loadOrderHash);
        }
        result.stats.swapRules = rules.rules;
        result.stats.swapUnresolved = rules.unresolved;
        return rules;
    }
    void readSeason() {
        if (!seasonFiles || !seasonFiles->Active()) return;
        const auto read = [](const fs::path& path) {
            std::ifstream in(path, std::ios::binary);
            std::string text(std::istreambuf_iterator<char>(in), {});
            if (!in.good() && !in.eof()) throw std::runtime_error("Cannot read " + path.string());
            return text;
        };
        const auto hash = [&](std::string_view s) { result.loadOrderHash = XXH64(s.data(), s.size(), result.loadOrderHash); };
        const auto settings = seasonFiles->settings.empty() ? std::string{} : read(seasonFiles->settings);
        season = SeasonSwaps(seasonFiles->season, settings);
        hash(seasonFiles->season);
        hash(settings);
        const auto& names = forms->season;
        const auto isLand = [&](uint32_t id) { return landNames.contains(id) || (grassLand && grassLand->grasses.contains(id)); };
        const auto known = [&](uint32_t id) { return bases.contains(id) || isLand(id); };
        const auto global = [](Slot slot, uint32_t id) { return slot.prefix | (id & (slot.light ? 0xfffu : 0xffffffu)); };
        const auto find = [&](std::string_view text) -> uint32_t {
            const auto mark = text.find('~');
            if (mark == text.npos) {
                const auto it = names.find(lowerText(text));
                return it == names.end() ? 0u : it->second;
            }
            const auto plugin = NormalizeVirtualPath(std::string(text.substr(mark + 1)));
            const auto slot = slots.find(plugin);
            auto digits = text.substr(0, mark);
            if (digits.starts_with("0x") || digits.starts_with("0X")) digits.remove_prefix(2);
            uint32_t id{};
            const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), id, 16);
            if (slot == slots.end() || error != std::errc{} || end != digits.data() + digits.size()) return 0;
            if (const auto form = global(slot->second, id); known(form)) return form;
            // Some lists give the ID the way xEdit shows it, with the owning master in the first byte.
            const auto& owners = mastersOf[plugin];
            if ((id >> 24) >= owners.size()) return 0;
            const auto form = global(owners[id >> 24], id);
            return known(form) ? form : 0u;
        };
        const auto kindOf = [&](uint32_t id) {
            const auto it = bases.find(id);
            if (it == bases.end()) return isLand(id) ? SeasonKind::Land : SeasonKind::Other;
            switch (it->second.type) {
            case FormType::Static: return SeasonKind::Static;
            case FormType::Tree: return SeasonKind::Tree;
            case FormType::MovableStatic: return SeasonKind::MovableStatic;
            case FormType::Activator: return SeasonKind::Activator;
            case FormType::Furniture: return SeasonKind::Furniture;
            default: return SeasonKind::Other;
            }
        };
        for (const auto& file : seasonFiles->files) {
            const auto text = read(file.path);
            season.Read(text, lowerText(file.name) == "mainformswap_win.ini", find, kindOf);
            hash(file.name);
            hash(text);
        }
        for (const auto& file : seasonFiles->noSnow) {
            const auto text = read(file.path);
            // The game also accepts single placed objects here. Baked snow belongs to the base object.
            SeasonSwaps::ReadBlacklist(text, find, noSnow);
            hash(file.name);
            hash(text);
        }
        result.stats.seasonRules = season.rules;
        result.stats.seasonUnresolved = season.unresolved;
    }
    bool seasonal(uint32_t world) const {
        const auto name = worldNames.find(world);
        return !season.Empty() && name != worldNames.end() && season.InWorld(name->second);
    }
    // False when the season hides this object.
    bool applySeason(WorldInstance& r) {
        if (!seasonal(r.worldspaceFormId)) return true;
        const auto base = season.Apply(r.baseFormId);
        if (base == r.baseFormId) {
            bareInWinter.insert(base);
            return true;
        }
        r.baseFormId = base;
        const auto& path = bases.at(base).path;
        if (path.empty() || path.ends_with("\\blank.nif") || path.ends_with("\\dummyobject01.nif")) {
            ++result.stats.seasonHidden;
            return false;
        }
        ++result.stats.seasonSwapped;
        return true;
    }
    // In winter the game also gives snow to every static object without a winter version.
    void addWinterSnow() {
        if (!seasonFiles || seasonFiles->season != "win") return;
        const auto material = forms->winterMaterial;
        if (!material || !snowMaterials.contains(material)) return;
        for (const auto form : bareInWinter) {
            const auto it = bases.find(form);
            if (it == bases.end() || it->second.type != FormType::Static || it->second.consideredSnow || noSnow.contains(form)) continue;
            auto& base = it->second;
            constexpr uint32_t treeLod = 0x40, marker = 0x800000, headingMarker = 0x4;
            if (base.recordFlags & (treeLod | marker | headingMarker)) continue;
            // Snow and ice stay. Other layers such as moss are replaced.
            if (const auto own = materialNames.find(base.directionalMaterial);
                own != materialNames.end() && (own->second.contains("snow") || own->second.contains("ice"))) continue;
            constexpr std::array bare{"effects\\", "sky\\", "lod\\", "wetrocks", "dyndolod", "marker", "brazier"};
            if (std::ranges::any_of(bare, [&](const char* s) { return base.path.contains(s); })) continue;
            base.directionalMaterial = material;
            if (!(base.maxAngle > 0 && base.maxAngle <= 180)) base.maxAngle = 90;
            ++result.stats.seasonSnow;
        }
    }
    void applySwap(const BaseSwaps& rules, const Ref& ref, WorldInstance& r) {
        if (!rules.MayAffect(r.formId, r.baseFormId)) return;
        const auto cell = cells.find(ref.cell);
        const auto holds = [&](uint32_t form) {
            if (form == r.worldspaceFormId) return true;
            if (const auto parent = swapWorldParents.find(r.worldspaceFormId);
                parent != swapWorldParents.end() && form == parent->second) return true;
            if (cell == cells.end()) return false;
            if (form == ref.cell || std::ranges::find(cell->second.regions, form) != cell->second.regions.end()) return true;
            auto location = cell->second.location;
            for (unsigned depth = 0; location && depth < 32; ++depth) {
                if (location == form) return true;
                const auto parent = parentLocation.find(location);
                location = parent == parentLocation.end() ? 0 : parent->second;
            }
            return false;
        };
        SwapPose pose{r.baseFormId, r.pos, r.rot, r.scale, r.flags};
        const auto location = cell == cells.end() ? 0 : cell->second.location;
        if (!rules.Apply(r.formId, pose, holds, location ? location : ref.cell)) return;
        // Something this bake has no model for, such as a light, keeps its original.
        if (!(pose.flags & 0x820) && pose.base != r.baseFormId && !bases.contains(pose.base)) return;
        r.baseFormId = pose.base;
        r.flags = pose.flags;
        r.pos = pose.pos;
        r.rot = pose.rot;
        r.scale = pose.scale;
        ++result.stats.swapped;
    }
    void finish() {
        const auto rules = readSwaps();
        readSeason();
        if (seasonalGrass && grassLand && season.GrassEnabled() && seasonal(result.worldspaceFormId)) {
            seasonalGrass->land = grassLand;
            seasonalGrass->inputs = result.loadOrderHash;
            for (const auto& [id, list] : grassLand->grasses) {
                const auto target = season.Apply(id);
                if (id != target && grassLand->grasses.contains(target)) seasonalGrass->swaps.emplace(id, target);
            }
        }
        result.plainSnowProjector = defaultSnowHd && plainSnowHd;
        if (defaultSnowHd && singlePassSnowHd) result.snowProjectorTint = singlePassSnowColor;
        else result.snowProjectorTint.reset();
        finishTerrain();
        std::vector<WorldInstance> children;
        result.instances.reserve(refs.size());
        for (auto& ref : refs.All()) {
            auto& r = ref.instance;
            const bool city = trackCity(r.worldspaceFormId);
            // Only live placements have data. A flagsC rule must not resurrect
            // a deleted or initially disabled record with no placement.
            if (!rules.Empty() && ref.hasData && !(r.flags & 0x820)) applySwap(rules, ref, r);
            if (r.flags & 0x20) { if (!city) ++result.stats.deleted; continue; }
            if (r.flags & 0x800) { if (!city) ++result.stats.disabled; continue; }
            if (!ref.hasData || deletedWorlds.contains(r.worldspaceFormId)) continue;
            if (ref.staticLight) {
                if (const auto it = pointBases.find(r.baseFormId); it != pointBases.end()) {
                    auto light = it->second;
                    light.formId = r.formId;
                    light.pos = r.pos;
                    light.radius += ref.radiusOffset;
                    light.fade += ref.fadeOffset;
                    const auto cell = cells.find(ref.cell);
                    if (ValidStaticLight(light) && cell != cells.end() && cell->second.grid &&
                        !cell->second.disabled && !cell->second.deleted && cell->second.world == r.worldspaceFormId &&
                        cell->second.x == gridCoord(r.pos[0]) && cell->second.y == gridCoord(r.pos[1]))
                        result.staticLights.push_back(light);
                }
            }
            if (!season.Empty() && !applySeason(r)) continue; // Season rules name the object the swapper left there.
            auto base = bases.find(r.baseFormId);
            if (base == bases.end() || base->second.path.empty()) continue;
            auto cell = cells.find(ref.cell);
            if (cell == cells.end() || cell->second.deleted) continue;
            if (editorMarker(base->second)) {
                if (!city) ++result.stats.editorMarkers;
                continue;
            }
            if (base->second.ambientFlight) continue;
            r.type = base->second.type;
            // The owning exterior cell still loads a moved temporary REFR.
            // Persistent cells have no grid, so use the final placement there.
            r.cellX = cell->second.grid ? cell->second.x : gridCoord(r.pos[0]);
            r.cellY = cell->second.grid ? cell->second.y : gridCoord(r.pos[1]);
            if (city || (landscapeTextures && IsLandscapeMesh(base->second.path))) resolveSwaps(base->second);
            if (ref.terrainStatic && !cell->second.disabled && cell->second.grid &&
                cell->second.world == r.worldspaceFormId && r.type == FormType::Static &&
                (base->second.recordFlags & 0x8000u) && !base->second.customAppearance)
                result.terrainStatics.push_back(r.formId);
            if (city) children.push_back(r);
            else result.instances.push_back(r);
        }
        std::ranges::sort(result.instances, {}, &WorldInstance::formId);
        std::ranges::sort(result.staticLights, {}, &StaticLight::formId);
        std::ranges::sort(result.terrainStatics);
        std::unordered_map<std::string, uint32_t> paths;
        for (auto& r : result.instances) {
            const auto& base = bases.at(r.baseFormId);
            auto [it, added] = paths.try_emplace(base.path, static_cast<uint32_t>(paths.size()));
            if (added) result.meshes.push_back({base.path, r.type});
            r.meshIndex = it->second;
            result.stats.trees += r.type == FormType::Tree;
            result.stats.statics += r.type == FormType::Static;
        }
        result.stats.active = result.instances.size();
        result.stats.uniqueNifs = paths.size();
        if (parents) finishParents();
        if (quest) quest->rejection = planQuestTrees(children);
        if (cityBuildings && skyrim != UINT32_MAX) planCityBuildings(children, paths);
        if (emittance) finishEmittance();
        addWinterSnow();
        result.bases.reserve(bases.size());
        for (auto& [key, base] : bases) if (!base.path.empty()) result.bases.push_back(std::move(base));
        std::ranges::sort(result.bases, {}, &BaseModel::formId);
        std::map<std::string, size_t> snowModels;
        for (const auto& base : result.bases) {
            const auto it = snowMaterials.find(base.directionalMaterial);
            if (it != snowMaterials.end() && base.maxAngle > 0 && base.maxAngle <= 180) {
                // Prefer the authored light/heavy LOD model over the material name when present.
                const auto& lod = base.distantLod.front();
                const float strength = lod.ends_with("_0l.nif") ? 0.45f :
                                       lod.ends_with("_0h.nif") ? 0.85f : it->second.strength;
                result.snow.push_back({base.formId, base.maxAngle, strength});
                result.snowMaterials.push_back(it->second.own ? it->second.values : SnowLayerMaterial{result.snowLod});
                if (!it->second.model.empty()) ++snowModels[it->second.model];
            }
        }
        if (!snowModels.empty()) {
            auto model = std::ranges::max_element(snowModels, {}, [](const auto& m) { return m.second; })->first;
            result.snowModel = model.starts_with("meshes\\") ? std::move(model) : "meshes\\" + model;
        }
    }
};
}
struct WorldScan::Impl {
    RefIndex index;
    Scanner scanner{index};
    TerrainHeightfield heights; // Only wanted for the land surface.
    double parseMs{};
};
WorldScan::~WorldScan() = default;
WorldScan::WorldScan(const std::vector<fs::path>& plugins, uint32_t worldspaceFormId,
                     std::span<const std::string> omittedRecords, const WorldScanOptions& options)
    : impl_(std::make_unique<Impl>()) {
    const auto start = std::chrono::steady_clock::now();
    auto& scanner = impl_->scanner;
    const bool one = worldspaceFormId != 0;
    scanner.landscapeTextures = options.landscapeTextures;
    scanner.cityBuildings = options.cityBuildings;
    scanner.quest = options.quest;
    scanner.landSurface = one ? options.landSurface : nullptr;
    scanner.groundSample = one ? options.groundSample : nullptr;
    if (scanner.landSurface && options.landMaterials) scanner.landInputs.emplace();
    if (one && options.seasons && options.seasonalGrass) scanner.grassLand = std::make_shared<GrassLandscape>();
    if ((scanner.groundSample || scanner.grassLand) && !scanner.landSurface) scanner.pluginMasters.resize(plugins.size());
    scanner.terrain = !one ? nullptr
                           : !options.terrain && (options.landSurface || options.groundSample || scanner.grassLand)
                                 ? &impl_->heights
                                 : options.terrain;
    scanner.collectTerrainStatics = scanner.terrain && options.collectTerrainStatics;
    scanner.collectStaticLights = one && options.collectStaticLights;
    scanner.parents = one ? options.parents : nullptr;
    scanner.emittance = options.emittance;
    scanner.swapFiles = options.swapFiles;
    scanner.collectSeasons = options.seasons;
    scanner.lenient = options.lenient;
    scanner.result.worldspaceFormId = worldspaceFormId;
    scanner.registerSlots(plugins);
    PluginBytes files(plugins, omittedRecords);
    for (size_t i = 0; i < plugins.size(); ++i) {
        scanner.pluginNumber = uint32_t(i);
        scanner.currentPlugin = utf8(plugins[i].filename());
        try {
            const auto [bytes, unpacked] = files.Take(i);
            scanner.unpacked = unpacked;
            scanner.plugin(plugins[i], bytes, omittedRecords);
        } catch (const std::exception& e) { throw std::runtime_error(utf8(plugins[i]) + ": " + e.what()); }
    }
    scanner.unpacked = nullptr;
    scanner.result.loadOrderHash = files.Hash();
    scanner.settleLands(plugins);
    scanner.settleNames();
    impl_->parseMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
ScannedWorldspace WorldScan::Finish(const ScanOutputs& out, const SeasonFiles* season, bool last) {
    const auto start = std::chrono::steady_clock::now();
    if (const auto& scanner = impl_->scanner;
        !!out.cityBuildings != !!scanner.cityBuildings || !!out.quest != !!scanner.quest ||
        (scanner.parents && !out.parents) || (scanner.landSurface && !out.landSurface) ||
        (scanner.emittance && !out.emittance) || (!scanner.groundSample && out.groundSample) ||
        (season && season->Active() && !scanner.collectSeasons))
        throw std::logic_error("A scan can only finish what it collected");
    // Finishing moves the records out. All but the last use work on a copy.
    std::optional<Scanner> copy;
    if (!last) copy.emplace(impl_->scanner);
    auto& scanner = last ? impl_->scanner : *copy;
    TerrainHeightfield heights;
    if (scanner.cityBuildings) (scanner.cityBuildings = out.cityBuildings)->clear();
    if (scanner.quest) *(scanner.quest = out.quest) = {};
    if (scanner.landSurface) *(scanner.landSurface = out.landSurface) = {};
    scanner.groundSample = out.groundSample;
    scanner.seasonalGrass = out.seasonalGrass;
    if (scanner.seasonalGrass) *scanner.seasonalGrass = {};
    if (scanner.groundSample) *scanner.groundSample = {};
    if (scanner.terrain) *(scanner.terrain = out.terrain ? out.terrain : &heights) = {};
    if (scanner.parents) *(scanner.parents = out.parents) = {};
    if (scanner.emittance) *(scanner.emittance = out.emittance) = {};
    scanner.seasonFiles = season && season->Active() ? season : nullptr;
    scanner.finish();
    scanner.result.stats.parseMs = impl_->parseMs + std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    return std::move(scanner.result);
}
ScannedWorldspace ScanWorldspace(const std::vector<fs::path>& plugins, uint32_t worldspaceFormId,
                                 std::span<const std::string> omittedRecords, std::vector<CityBuilding>* cityBuildings,
                                 TerrainHeightfield* terrain, ParentCatalog* parents, QuestTreePlan* quest,
                                 bool landscapeTextures, bool collectTerrainStatics, EmittanceCatalog* emittance,
                                 LandSurface* landSurface, bool collectStaticLights,
                                 std::span<const SwapFile> swapFiles, const SeasonFiles* season) {
    if (landSurface) *landSurface = {};
    if (terrain) *terrain = {};
    if (parents) *parents = {};
    WorldScanOptions options;
    static_cast<ScanOutputs&>(options) = {cityBuildings, terrain, parents, quest, emittance, landSurface};
    options.landscapeTextures = landscapeTextures;
    options.collectTerrainStatics = collectTerrainStatics;
    options.collectStaticLights = collectStaticLights;
    options.seasons = season && season->Active();
    options.swapFiles = swapFiles;
    return WorldScan(plugins, worldspaceFormId, omittedRecords, options).Finish(options, season, true);
}

namespace {
struct EnumWorldState {
    uint32_t formId{};
    std::string editorId;
    std::string ownerPlugin;
    uint32_t parentWorld{};
    uint16_t parentUseFlags{};
    uint8_t flags{};
    bool deleted{};
    struct GridCell {
        int32_t x{}, y{};
        bool deleted{};
    };
    std::unordered_map<uint32_t, GridCell> cells;
    std::unordered_set<uint32_t> landCells;
    std::unordered_map<uint32_t, bool> refs; // refId -> active (non-deleted, non-initially-disabled)
};

struct WorldEnumerator : LoadOrder {
    bool namesOnly{};
    std::vector<std::string>* warnings{};
    std::unordered_set<uint32_t> broken;
    std::vector<uint8_t> scratch;
    std::unordered_map<uint32_t, EnumWorldState> worlds;
    std::string currentPlugin;

    void skipWorld(uint32_t id, const std::exception& error) {
        broken.insert(id);
        const std::string_view msg = error.what();
        const std::string prefix = std::format("WRLD {:08X}: ", id);
        warnings->push_back(msg.starts_with(prefix) ? std::format("{} {}", currentPlugin, msg)
                                                    : std::format("{} {}{}", currentPlugin, prefix, msg));
    }

    Bytes payload(Bytes bytes, uint32_t flags, uint32_t recTag, uint32_t recForm) {
        return unpack(bytes, (flags & 0x40000u) != 0, scratch, recTag, recForm);
    }

    void walk(Bytes file, Bytes bytes, uint32_t curWorld = 0, uint32_t curCell = 0, unsigned depth = 0) {
        if (depth > maxGroupDepth) throw std::runtime_error("Excessive group nesting");
        while (!bytes.empty()) {
            const auto [id, label, form, data] = nextEntry(bytes, file);
            if (id == tag("GRUP")) {
                if (form == 0 && label != tag("WRLD")) continue;
                // A world-children group contains cells and references. Its
                // WRLD record, including the EditorID, is outside the group.
                if (namesOnly && form == 1) continue;
                uint32_t nextWorld = curWorld;
                uint32_t nextCell = curCell;
                if (form == 1) nextWorld = resolve(label);
                if (form == 6 || form == 8 || form == 9 || form == 10) nextCell = resolve(label);
                if (form == 1 && warnings) {
                    try { walk(file, data, nextWorld, nextCell, depth + 1); }
                    catch (const std::runtime_error& e) { skipWorld(nextWorld, e); }
                } else walk(file, data, nextWorld, nextCell, depth + 1);
                continue;
            }
            if (id == tag("WRLD")) {
                const uint32_t key = resolve(form);
                auto& w = worlds[key];
                w.formId = key;
                // An override may be the first record we see for a later master.
                w.ownerPlugin = pluginNames.at(ParentOwnerSlot(key));
                w.deleted = (label & 0x20u) != 0;
                if (!w.deleted) try {
                    // A winning override may remove the parent or small-world flag.
                    w.parentWorld = 0;
                    w.parentUseFlags = 0;
                    w.flags = 0;
                    subrecords(payload(data, label, id, key), [&](uint32_t sub, Bytes v) {
                        if (sub == tag("EDID")) {
                            auto edid = str(v);
                            if (!edid.empty()) w.editorId = std::move(edid);
                        } else if (sub == tag("WNAM") && v.size() == 4) {
                            w.parentWorld = resolve(field<uint32_t>(v));
                        } else if (sub == tag("PNAM") && v.size() == 2) {
                            w.parentUseFlags = field<uint16_t>(v);
                        } else if (sub == tag("DATA") && v.size() == 1) {
                            w.flags = v[0];
                        }
                    });
                } catch (const std::runtime_error& e) {
                    if (!warnings) throw;
                    skipWorld(key, e);
                }
            } else if (id == tag("CELL") && curWorld) {
                auto& w = worlds[curWorld];
                if (!w.formId) w.formId = curWorld;
                const uint32_t cellId = resolve(form);
                const bool del = (label & 0x20u) != 0;
                const bool persistent = (label & 0x400u) != 0;
                if (!persistent) {
                    int32_t cx = 0, cy = 0;
                    bool hasGrid = false;
                    if (!del) {
                        subrecords(payload(data, label, id, cellId), [&](uint32_t sub, Bytes v) {
                            if (sub == tag("XCLC") && v.size() >= 8) {
                                cx = field<int32_t>(v);
                                cy = field<int32_t>(v, 4);
                                hasGrid = true;
                            }
                        });
                    }
                    if (del) {
                        w.cells[cellId].deleted = true;
                    } else if (hasGrid) {
                        w.cells[cellId] = {cx, cy, false};
                    }
                }
            } else if (id == tag("LAND") && curWorld && curCell) {
                auto& w = worlds[curWorld];
                if (!w.formId) w.formId = curWorld;
                if (label & 0x20u) w.landCells.erase(curCell);
                else w.landCells.insert(curCell);
            } else if (id == tag("REFR") && curWorld) {
                auto& w = worlds[curWorld];
                if (!w.formId) w.formId = curWorld;
                const uint32_t refId = resolve(form);
                // Header flags only (no zlib decompression): active when neither deleted (0x20) nor disabled (0x800).
                w.refs[refId] = (label & (0x20u | 0x800u)) == 0;
            }
        }
    }

    void plugin(const fs::path& path, std::span<const std::string> omittedRecords) {
        // Name lookup touches only a few pages of even the largest masters.
        // Keep the stream path for virtual files that cannot be mapped.
        std::optional<MappedFile> mapping;
        try { mapping.emplace(path); }
        catch (const std::system_error&) {}
        std::vector<uint8_t> file;
        if (!mapping) {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            const auto length = f.tellg();
            if (length < 24) throw std::runtime_error("Missing file or TES4 header");
            file.resize(static_cast<size_t>(length));
            if (!f.seekg(0).read(reinterpret_cast<char*>(file.data()), length)) throw std::runtime_error("Read failed");
        }
        const auto all = mapping ? mapping->bytes() : Bytes(file);
        auto bytes = all;
        currentPlugin = utf8(path.filename());
        const auto name = NormalizeVirtualPath(currentPlugin);
        if (const auto problem = bind(name, bytes, scratch); !problem.empty()) {
            if (warnings) warnings->push_back(problem);
            return;
        }
        if (std::ranges::find(omittedRecords, name) != omittedRecords.end()) return;
        walk(all, bytes);
    }
};

std::vector<WorldspaceSummary> readWorlds(const std::vector<fs::path>& plugins,
                                         std::span<const std::string> omittedRecords, bool namesOnly,
                                         std::vector<std::string>* warnings = nullptr) {
    WorldEnumerator en;
    en.namesOnly = namesOnly;
    en.warnings = warnings;
    en.registerSlots(plugins);
    for (const auto& path : plugins) {
        try { en.plugin(path, omittedRecords); }
        catch (const std::exception& e) { throw std::runtime_error(utf8(path) + ": " + e.what()); }
    }
    std::vector<WorldspaceSummary> out;
    out.reserve(en.worlds.size());
    for (const auto& [id, w] : en.worlds) {
        if (w.deleted || w.editorId.empty() || en.broken.contains(id)) continue;
        WorldspaceSummary s{};
        s.formId = id;
        s.editorId = w.editorId;
        if (namesOnly) {
            out.push_back(std::move(s));
            continue;
        }
        s.ownerPlugin = w.ownerPlugin;
        s.parentWorld = w.parentWorld;
        s.parentUseFlags = w.parentUseFlags;
        s.flags = w.flags;
        int32_t minX = INT32_MAX, maxX = INT32_MIN, minY = INT32_MAX, maxY = INT32_MIN;
        for (const auto& [cid, c] : w.cells) {
            if (c.deleted) continue;
            ++s.cellCount;
            minX = std::min(minX, c.x);
            maxX = std::max(maxX, c.x);
            minY = std::min(minY, c.y);
            maxY = std::max(maxY, c.y);
            if (w.landCells.contains(cid)) ++s.landCellCount;
        }
        if (s.cellCount > 0) {
            s.minCellX = minX;
            s.maxCellX = maxX;
            s.minCellY = minY;
            s.maxCellY = maxY;
            s.outOfActiveCellWindow = minX < -128 || maxX > 127 || minY < -128 || maxY > 127;
        }
        for (const auto& [rid, active] : w.refs)
            if (active) ++s.refCount;
        const bool inheritsLod = s.parentWorld != 0 && (s.parentUseFlags & 0x03u) != 0;
        const bool smallWorld = (s.flags & 0x01u) != 0;
        s.hasLodCandidate = !inheritsLod && !smallWorld && s.refCount > 0 && !s.outOfActiveCellWindow;
        out.push_back(std::move(s));
    }
    std::ranges::sort(out, [](const WorldspaceSummary& a, const WorldspaceSummary& b) {
        if ((a.formId == 0x3cu) != (b.formId == 0x3cu)) return a.formId == 0x3cu;
        if (a.refCount != b.refCount) return a.refCount > b.refCount;
        return a.formId < b.formId;
    });
    return out;
}

} // namespace

std::vector<WorldspaceSummary> EnumerateWorldspaces(const std::vector<fs::path>& plugins,
                                                    std::span<const std::string> omittedRecords,
                                                    std::vector<std::string>* warnings) {
    return readWorlds(plugins, omittedRecords, false, warnings);
}

uint32_t FindWorldspaceId(const std::vector<fs::path>& plugins, std::string_view spec,
                          std::span<const std::string> omittedRecords,
                          std::vector<std::string>* warnings) {
    return ResolveWorldspaceSpec(readWorlds(plugins, omittedRecords, true, warnings), spec);
}

uint32_t ResolveWorldspaceSpec(const std::vector<WorldspaceSummary>& worlds, std::string_view spec, bool allowAll) {
    if (spec.empty()) throw std::runtime_error("Empty worldspace specifier");
    auto lower = [](std::string_view s) {
        std::string r(s);
        for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return r;
    };
    const std::string lc = lower(spec);
    if (allowAll && lc == "all") return 0;

    // 1. Exact case-insensitive EditorID match.
    std::vector<uint32_t> edidMatches;
    for (const auto& w : worlds) {
        if (lower(w.editorId) == lc) edidMatches.push_back(w.formId);
    }
    if (edidMatches.size() == 1) return edidMatches[0];
    if (edidMatches.size() > 1)
        throw std::runtime_error("Ambiguous worldspace EditorID '" + std::string(spec) + "'; pass hex FormID instead");

    // 2. Numeric FormID: "0x..." hex, 8-char hex (e.g. "04000800"), or decimal (e.g. "60").
    std::string_view num = spec;
    bool hex = num.starts_with("0x") || num.starts_with("0X");
    if (hex) num.remove_prefix(2);
    else if (num.size() == 8 && std::ranges::all_of(num, [](char c) {
                 return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
             }))
        hex = true;
    uint32_t id{};
    auto [end, err] = std::from_chars(num.data(), num.data() + num.size(), id, hex ? 16 : 10);
    if (err == std::errc{} && end == num.data() + num.size() && id != 0) {
        return id;
    }
    throw std::runtime_error("Unknown worldspace '" + std::string(spec) + "'");
}
}

