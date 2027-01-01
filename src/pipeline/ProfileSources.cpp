#include "ProfileSources.h"
#include "ProfileFileInfo.h"
#include "BinaryFile.h"
#include "core/Parallel.h"
#include "world/Mo2Profile.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <format>
#include <iostream>
#include <memory>
#include <mutex>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <xxhash.h>

namespace snan::pipeline {
namespace {
namespace fs = std::filesystem;
using Entry = ProfileSources::Entry;
constexpr uint32_t magic = 0x43525353; // SSRC
constexpr uint32_t version = 2;
constexpr uint32_t pluginLimit = 254 + 4096, archiveLimit = 8192, assetLimit = 262144;

std::string nameOf(const fs::path& file) {
    auto s = file.filename().u8string();
    return world::NormalizeVirtualPath({reinterpret_cast<const char*>(s.data()), s.size()});
}
bool validName(const std::string& path) {
    return !path.empty() && path.size() <= 2048 && world::NormalizeVirtualPath(path) == path;
}
bool plugin(std::string_view path) {
    return path.find('\\') == std::string::npos &&
           (path.ends_with(".esm") || path.ends_with(".esp") || path.ends_with(".esl"));
}
bool asset(std::string_view path) {
    return (path.starts_with("meshes\\") && path.ends_with(".nif")) ||
           (path.starts_with("textures\\") && path.ends_with(".dds")) ||
           (path.starts_with("grass\\") && path.ends_with(".cgid"));
}

struct RawIdentity {
    uint64_t volume{}, index{}, size{}, written{}, changed{};
};

constexpr DWORD sharing = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
struct Close { void operator()(HANDLE h) const { CloseHandle(h); } };
using Handle = std::unique_ptr<void, Close>;

uint64_t ticks(FILETIME time) {
    return uint64_t(time.dwHighDateTime) << 32 | time.dwLowDateTime;
}

// Hash the complete file, including any TES4 prefix already consumed on this handle.
uint64_t fingerprint(HANDLE h, uint64_t size, const detail::PluginHeader* header) {
    std::unique_ptr<XXH64_state_t, decltype(&XXH64_freeState)> state(XXH64_createState(), XXH64_freeState);
    if (!state) throw std::bad_alloc();
    XXH64_reset(state.get(), 0);
    if (header) {
        if (size < sizeof(*header)) throw std::runtime_error("file shrank during header read");
        XXH64_update(state.get(), header->data(), sizeof(*header));
        size -= sizeof(*header);
    }
    std::array<char, 65536> block;
    for (;;) {
        DWORD bytes{};
        if (!ReadFile(h, block.data(), DWORD(block.size()), &bytes, nullptr))
            throw std::runtime_error(std::format("ReadFile error {}", GetLastError()));
        if (!bytes) break;
        if (bytes > size) throw std::runtime_error("file grew during read");
        XXH64_update(state.get(), block.data(), bytes);
        size -= bytes;
    }
    if (size) throw std::runtime_error("short file read");
    const auto hash = XXH64_digest(state.get());
    return hash ? hash : 1;
}

void warnFallback(std::string_view name, const std::string& reason) {
    // A whole drive can lack IDs. Report each distinct cause once to the builder log.
    static std::mutex mutex;
    static std::unordered_set<std::string> reported;
    const std::lock_guard lock(mutex);
    if (!reported.insert(reason).second) return;
    const auto line = std::format("{}{}: {}", fallbackPrefix, name, reason);
    if (auto logger = spdlog::get("SkyrimNanite")) logger->warn("{}", line);
    else std::clog << line << '\n' << std::flush;
}

RawIdentity IdentifyRawFile(const wchar_t* path, std::string_view displayName, bool optional, bool expectAbsent,
                            detail::PluginHeader* header = nullptr, detail::FileInfoApi api = {}, bool verifyContent = false) {
    if (optional && expectAbsent) {
        const DWORD attrs = GetFileAttributesW(path);
        if (attrs == INVALID_FILE_ATTRIBUTES) {
            const auto code = GetLastError();
            if (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND) {
                return {};
            }
        }
    }
    const auto h = CreateFileW(path, header || verifyContent ? GENERIC_READ : FILE_READ_ATTRIBUTES,
                               sharing, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const auto code = GetLastError();
        if (optional && (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND)) {
            return {};
        }
        throw std::runtime_error("Cannot inspect cache input " + std::string(displayName) + " (error " +
                                 std::to_string(code) + ")");
    }
    Handle owner(h);
    BY_HANDLE_FILE_INFORMATION info{};
    FILE_BASIC_INFO basic{};
    const bool gotInfo = api.info(h, &info) != FALSE;
    const DWORD infoError = gotInfo ? ERROR_SUCCESS : GetLastError();
    const bool gotBasic = api.basic(h, FileBasicInfo, &basic, sizeof(basic)) != FALSE;
    const DWORD basicError = gotBasic ? ERROR_SUCCESS : GetLastError();
    const auto index = uint64_t(info.nFileIndexHigh) << 32 | info.nFileIndexLow;
    uint64_t size = uint64_t(info.nFileSizeHigh) << 32 | info.nFileSizeLow;
    std::string reason;
    if (!gotInfo) reason = std::format("GetFileInformationByHandle error {}", infoError);
    else if (!index) reason = "fileIndex==0";
    if (!gotBasic || !basic.ChangeTime.QuadPart) {
        if (!reason.empty()) reason += ", ";
        reason += gotBasic ? "changeTime==0" : std::format("GetFileInformationByHandleEx(FileBasicInfo) error {}", basicError);
    }
    const auto fail = [&](std::string_view what) {
        return std::runtime_error(std::format("Cannot identify cache input {}: {}{}", displayName, what,
                                              reason.empty() ? "" : " (" + reason + ")"));
    };
    if ((gotInfo && (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) ||
        (gotBasic && (basic.FileAttributes & FILE_ATTRIBUTE_DIRECTORY))) throw fail("directory");
    if (header) {
        DWORD bytes{};
        if (!ReadFile(h, header->data(), sizeof(*header), &bytes, nullptr))
            throw fail(std::format("ReadFile error {}", GetLastError()));
        if (bytes != sizeof(*header) || (*header)[0] != 0x34534554)
            throw std::runtime_error("Missing TES4 in " + std::string(displayName));
    }
    if (reason.empty() && !verifyContent)
        return {info.dwVolumeSerialNumber, index, size, uint64_t(basic.LastWriteTime.QuadPart),
                uint64_t(basic.ChangeTime.QuadPart)};

    // Only SSRC sources may use weaker metadata. Cooked outputs must still
    // disable exterior reuse if their strong handle identity is unavailable.
    if (!plugin(displayName) && !displayName.ends_with(".bsa") && !asset(displayName))
        throw fail("strong identity required for reuse");
    if (infoError == ERROR_ACCESS_DENIED || basicError == ERROR_ACCESS_DENIED) throw fail("access denied");
    if (!reason.empty()) warnFallback(displayName, reason);
    // A metadata-only open keeps the strong path cheap. When we have to reopen
    // for reading, sample both size and mtime again on the new handle.
    const bool reopen = !header && !verifyContent;
    if (reopen) {
        const auto readable = CreateFileW(path, GENERIC_READ, sharing, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (readable == INVALID_HANDLE_VALUE) throw fail(std::format("CreateFileW error {}", GetLastError()));
        owner.reset(readable);
    }
    if (GetFileType(owner.get()) != FILE_TYPE_DISK) throw fail("not a regular file");
    if (reopen || !gotInfo || (header && size < sizeof(*header))) {
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(owner.get(), &length)) throw fail(std::format("GetFileSizeEx error {}", GetLastError()));
        size = uint64_t(length.QuadPart);
    }
    uint64_t written = gotBasic ? uint64_t(basic.LastWriteTime.QuadPart) : 0;
    if (!written && gotInfo) written = ticks(info.ftLastWriteTime);
    if (reopen || !written) {
        FILETIME time{};
        if (!GetFileTime(owner.get(), nullptr, nullptr, &time)) throw fail(std::format("GetFileTime error {}", GetLastError()));
        written = ticks(time);
    }
    try {
        return {Entry::contentVolume, fingerprint(owner.get(), size, header), size, written, written ? written : 1};
    } catch (const std::runtime_error& e) {
        throw fail(e.what());
    }
}

bool MatchesRaw(const Entry& e, const RawIdentity& r) noexcept {
    return e.volume == r.volume && e.index == r.index && e.size == r.size &&
           e.written == r.written && e.changed == r.changed;
}

bool SameSizeAndTime(const Entry& e, const wchar_t* path) {
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (!GetFileAttributesExW(path, GetFileExInfoStandard, &data)) {
        const auto code = GetLastError();
        if (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND) return !e.index;
        throw std::runtime_error("Cannot inspect cache input " + e.path + " (error " + std::to_string(code) + ")");
    }
    const auto written = ticks(data.ftLastWriteTime);
    const auto size = uint64_t(data.nFileSizeHigh) << 32 | data.nFileSizeLow;
    return e.index && !(data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && e.size == size && e.written == written;
}

void AppendUtf8ToWide(std::wstring& dst, std::string_view utf8) {
    if (utf8.empty()) return;
    const size_t baseLen = dst.size();
    // Fast ASCII path avoids MultiByteToWideChar for 99.9% of Skyrim asset paths.
    bool ascii = true;
    for (unsigned char c : utf8) {
        if (c >= 0x80u) {
            ascii = false;
            break;
        }
    }
    if (ascii) {
        dst.resize(baseLen + utf8.size());
        for (size_t i = 0; i < utf8.size(); ++i)
            dst[baseLen + i] = static_cast<wchar_t>(static_cast<unsigned char>(utf8[i]));
        return;
    }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0)
        throw std::runtime_error("Invalid UTF-8 path: " + std::string(utf8));
    dst.resize(baseLen + static_cast<size_t>(needed));
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), dst.data() + baseLen, needed);
}
} // namespace

Entry detail::InspectInput(std::string name, const fs::path& file, bool optional, PluginHeader* header, FileInfoApi api) {
    if (!validName(name)) throw std::runtime_error("Invalid cache input path: " + name);
    if (optional && file.empty()) return {name};
    const auto raw = IdentifyRawFile(file.c_str(), name, optional, false, header, api);
    return {std::move(name), raw.volume, raw.index, raw.size, raw.written, raw.changed};
}

ProfileSources::Entry IdentifyProfileFile(std::string name, const fs::path& file, bool optional) {
    return detail::InspectInput(std::move(name), file, optional);
}

namespace {
// A modded world can have tens of thousands of metadata lookups. Keep
// the loader itself busy, bound extra threads, and preserve the first
// mismatch in manifest order even when a later block finishes first.
void visitFiles(size_t n, std::stop_token stop, const auto& visit) {
    if (!n || stop.stop_requested()) return;
    constexpr size_t limit = 12;
    const auto hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    const auto workers = std::clamp<size_t>(std::min<size_t>(hw, (n + 127) / 128), 1, limit);
    ParallelFor(workers, unsigned(workers), [&](size_t lane) {
        for (auto i = n * lane / workers, end = n * (lane + 1) / workers; i < end; ++i) {
            if (stop.stop_requested()) return;
            visit(i, lane);
        }
    });
}

Entry mountedAsset(const world::VirtualFileSystem& vfs, const std::string& path) {
    const auto& files = vfs.IndexedLoose();
    auto it = files.find(path);
    return it == files.end() ? Entry{path} : IdentifyProfileFile(path, it->second);
}

void mismatch(const std::string& name) {
    throw std::runtime_error("Stale SkyrimNanite cache. Rebuild for the current profile. First mismatch: " + name);
}

template<class T, class F>
void sameOrder(const T& expected, const auto& current, F name, std::string_view category) {
    for (size_t i = 0; i < std::min(expected.size(), current.size()); ++i) {
        if (expected[i] != current[i])
            mismatch(std::string(category) + " " + std::to_string(i) + " expected " + name(expected[i]) +
                     ", found " + name(current[i]));
    }
    if (expected.size() != current.size())
        mismatch(std::string(category) + " expected " + std::to_string(expected.size()) + ", found " +
                 std::to_string(current.size()));
}

using Bindings = std::array<uint64_t, 4>;
Bindings bindings(const fs::path& dir, const fs::path& swld) {
    const fs::path paths[]{swld.empty() ? dir / "world.swld" : swld,
                           dir / "world.sman", dir / "world.spar", dir / "world.smtl"};
    Bindings result{};
    std::unique_ptr<XXH64_state_t, decltype(&XXH64_freeState)> state(XXH64_createState(), XXH64_freeState);
    if (!state) throw std::bad_alloc();
    std::array<char, 65536> block;
    for (size_t i = 0; i < result.size(); ++i) {
        if (i >= 2 && !fs::exists(paths[i])) continue;
        auto remaining = fs::file_size(paths[i]);
        if (!remaining || remaining > 512ull * 1024 * 1024)
            throw std::runtime_error("Invalid cache manifest size: " + paths[i].filename().string());
        std::ifstream input(paths[i], std::ios::binary);
        XXH64_reset(state.get(), 0);
        while (remaining) {
            const auto n = std::min<uintmax_t>(remaining, block.size());
            if (!input.read(block.data(), n)) throw std::runtime_error("Cannot read cache manifest");
            XXH64_update(state.get(), block.data(), n);
            remaining -= n;
        }
        if (input.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Cache manifest changed during read");
        result[i] = XXH64_digest(state.get());
    }
    return result;
}

uint64_t digest(const ProfileSources& s, const Bindings& files) {
    uint64_t hash = XXH64(&s.world, sizeof(s.world), s.loadOrderHash);
    const auto add = [&hash](const std::string& name) { hash = XXH64(name.data(), name.size(), hash); };
    for (const auto* group : {&s.plugins, &s.archives, &s.assets}) {
        const auto size = uint32_t(group->size());
        hash = XXH64(&size, sizeof(size), hash);
        for (const auto& e : *group) {
            add(e.path);
            const std::array words{e.volume, e.index, e.size, e.written, e.changed};
            hash = XXH64(words.data(), sizeof(words), hash);
        }
    }
    for (const auto* slots : {&s.full, &s.light}) {
        const auto count = uint32_t(slots->size());
        hash = XXH64(&count, sizeof(count), hash);
        for (const auto& n : *slots) add(n);
    }
    return XXH64(files.data(), sizeof(files), hash);
}

void checkStructure(const ProfileSources& s) {
    if (!s.world || s.plugins.empty() || s.plugins.size() != s.full.size() + s.light.size() ||
        s.full.size() > 254 || s.light.size() > 4096 ||
        s.archives.size() > archiveLimit || s.assets.size() > assetLimit)
        throw std::runtime_error("Invalid profile source counts");
    size_t f = 0, l = 0;
    std::unordered_set<std::string> seen;
    for (const auto* group : {&s.plugins, &s.archives, &s.assets}) {
        for (const auto& e : *group) {
            if (!validName(e.path) || !seen.insert(e.path).second ||
                (!e.index && (group != &s.assets || e.volume || e.size || e.written || e.changed)) ||
                (e.index && !e.changed))
                throw std::runtime_error("Invalid or duplicate profile source");
            if (group == &s.plugins) {
                if (!plugin(e.path)) throw std::runtime_error("Invalid source plugin");
                if (f < s.full.size() && e.path == s.full[f]) ++f;
                else if (l < s.light.size() && e.path == s.light[l]) ++l;
                else throw std::runtime_error("Invalid source plugin slot");
            } else if (group == &s.archives) {
                if (e.path.contains('\\') || !e.path.ends_with(".bsa")) throw std::runtime_error("Invalid source BSA");
            } else if (!asset(e.path)) throw std::runtime_error("Invalid source asset");
        }
    }
}
} // namespace

uint64_t ProfileTimestamp() noexcept {
    FILETIME now{};
    GetSystemTimePreciseAsFileTime(&now);
    return uint64_t(now.dwHighDateTime) << 32 | now.dwLowDateTime;
}

ProfileSources BeginProfileSources(const world::Mo2Profile& profile) {
    ProfileSources s;
    s.started = ProfileTimestamp();
    s.plugins.resize(profile.plugins.size());
    std::vector<uint8_t> lightFlags(profile.plugins.size());
    visitFiles(s.plugins.size(), {}, [&](size_t i, size_t) {
        const auto& file = profile.plugins[i];
        const auto name = nameOf(file);
        // Check the TES4 header and the file identity on the same open handle.
        std::array<uint32_t, 3> header{};
        s.plugins[i] = detail::InspectInput(name, file, false, &header);
        lightFlags[i] = (header[2] & 0x200u) || name.ends_with(".esl");
    });
    for (size_t i = 0; i < s.plugins.size(); ++i)
        (lightFlags[i] ? s.light : s.full).push_back(s.plugins[i].path);
    AddProfileArchives(s, profile);
    return s;
}

void AddProfileArchives(ProfileSources& s, const world::Mo2Profile& profile) {
    s.archives.resize(profile.archives.size());
    visitFiles(s.archives.size(), {}, [&](size_t i, size_t) {
        const auto& file = profile.archives[i];
        s.archives[i] = IdentifyProfileFile(nameOf(file), file);
    });
}

bool detail::ChangedDuringCook(const Entry& entry, uint64_t started, const world::VirtualFileSystem& vfs) {
    if (!started || entry.changed <= started) return false;
    // Native change times remain authoritative. An extracted file can have a
    // future mtime even before its contents are first read on a fallback drive.
    return !entry.ContentIdentified() || !vfs.MatchesFutureStamp(entry.path, entry.size, entry.written);
}

void CaptureProfileAssets(ProfileSources& s, const world::VirtualFileSystem& vfs, std::span<const std::string> paths) {
    std::vector<std::string> keys;
    keys.reserve(paths.size());
    for (const auto& raw : paths) {
        auto name = world::NormalizeVirtualPath(raw);
        if (asset(name)) keys.push_back(std::move(name));
    }
    std::ranges::sort(keys);
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    s.assets.resize(keys.size());
    visitFiles(s.assets.size(), {}, [&](size_t i, size_t) {
        s.assets[i] = mountedAsset(vfs, keys[i]);
        if (detail::ChangedDuringCook(s.assets[i], s.started, vfs))
            throw std::runtime_error("Source changed during the cook: " + keys[i] + ". Retry with stable inputs.");
    });
}

void SaveProfileSources(const fs::path& file, const ProfileSources& s, const fs::path& swld) {
    checkStructure(s);
    const auto files = bindings(file.parent_path(), swld);
    io::Writer w(file);
    w.number(magic);
    w.number(version);
    w.number(s.loadOrderHash);
    w.number(s.world);
    for (const auto* group : {&s.plugins, &s.archives, &s.assets}) {
        w.number(uint32_t(group->size()));
        for (const auto& e : *group) {
            w.string(e.path);
            w.number(e.volume);
            w.number(e.index);
            w.number(e.size);
            w.number(e.written);
            w.number(e.changed);
        }
    }
    for (const auto* slots : {&s.full, &s.light}) {
        w.number(uint32_t(slots->size()));
        for (const auto& name : *slots) w.string(name);
    }
    for (const auto h : files) w.number(h);
    w.number(digest(s, files));
    w.finish();
}

ProfileSources LoadProfileSources(const fs::path& file, const fs::path& swld) {
    if (fs::file_size(file) > 64u * 1024 * 1024) throw std::runtime_error("Oversized world.ssrc");
    io::Reader r(file);
    if (r.number<uint32_t>() != magic || r.number<uint32_t>() != version)
        throw std::runtime_error("Unsupported world.ssrc, rebuild with the matching profile cooker");
    ProfileSources s;
    s.loadOrderHash = r.number<uint64_t>();
    s.world = r.number<uint32_t>();
    for (auto* group : {&s.plugins, &s.archives, &s.assets}) {
        const auto count = r.count(group == &s.plugins ? pluginLimit : group == &s.archives ? archiveLimit : assetLimit);
        for (uint32_t i = 0; i < count; ++i)
            group->push_back({r.string(), r.number<uint64_t>(), r.number<uint64_t>(), r.number<uint64_t>(),
                              r.number<uint64_t>(), r.number<uint64_t>()});
    }
    for (auto* slots : {&s.full, &s.light}) {
        const auto count = r.count(slots == &s.full ? 254 : 4096);
        for (uint32_t i = 0; i < count; ++i) slots->push_back(r.string());
    }
    Bindings files{};
    for (auto& h : files) h = r.number<uint64_t>();
    if (r.number<uint64_t>() != digest(s, files)) throw std::runtime_error("Invalid world.ssrc digest");
    r.finish();
    checkStructure(s);
    if (files != bindings(file.parent_path(), swld))
        throw std::runtime_error("Cache manifests do not match world.ssrc, rebuild the complete cache");
    return s;
}

void CheckMountedSources(const ProfileSources& expected, const world::Mo2Profile& profile,
                         const world::VirtualFileSystem& vfs) {
    const auto actual = BeginProfileSources(profile);
    const auto name = [](const Entry& e) { return e.path; };
    sameOrder(expected.plugins, actual.plugins, name, "plugin");
    sameOrder(expected.archives, actual.archives, name, "archive");
    visitFiles(expected.assets.size(), {}, [&](size_t i, size_t) {
        const auto& e = expected.assets[i];
        if (e != mountedAsset(vfs, e.path)) mismatch(e.path);
    });
}

namespace {
// All inputs of one bake, looked up through the game's Data folder. Lanes keep their path buffers.
class LiveFiles {
    const ProfileSources& sources_;
    const SourceMatch match_;
    size_t base_{};
    std::array<std::wstring, 12> paths_;

public:
    LiveFiles(const ProfileSources& sources, const fs::path& data, SourceMatch match) : sources_(sources), match_(match) {
        std::wstring base = data.native();
        if (!base.empty() && base.back() != L'\\' && base.back() != L'/') base.push_back(L'\\');
        base_ = base.size();
        for (auto& path : paths_) {
            path = base;
            path.reserve(base_ + 256);
        }
    }
    size_t Count() const { return sources_.plugins.size() + sources_.archives.size() + sources_.assets.size(); }
    void Check(size_t i, size_t lane, const SourceProgress& beforeCheck = {}) {
        const auto nPlugins = sources_.plugins.size(), nFixed = nPlugins + sources_.archives.size();
        const bool optional = i >= nFixed;
        const auto& e = i < nPlugins ? sources_.plugins[i] : optional ? sources_.assets[i - nFixed] : sources_.archives[i - nPlugins];
        auto& path = paths_[lane];
        path.resize(base_);
        AppendUtf8ToWide(path, e.path);
        if (beforeCheck) beforeCheck(i, e.path);
        if (match_ == SourceMatch::SizeAndTime) {
            if (!SameSizeAndTime(e, path.c_str())) mismatch(e.path);
            return;
        }
        const auto raw = IdentifyRawFile(path.c_str(), e.path, optional, optional && e.index == 0,
                                         nullptr, {}, e.ContentIdentified());
        if (!MatchesRaw(e, raw)) mismatch(e.path);
    }
};
void sameSlots(const ProfileSources& expected, std::span<const std::string> full, std::span<const std::string> light) {
    const auto name = [](const std::string& n) { return n; };
    sameOrder(expected.full, full, name, "full slot");
    sameOrder(expected.light, light, name, "light slot");
}
} // namespace

void CheckLiveSources(const ProfileSources& expected, const fs::path& data, std::span<const std::string> full,
                      std::span<const std::string> light, std::stop_token stop, SourceMatch match) {
    sameSlots(expected, full, light);
    LiveFiles files(expected, data, match);
    visitFiles(files.Count(), stop, [&](size_t i, size_t lane) { files.Check(i, lane); });
}

std::string FirstChangedSource(const ProfileSources& expected, const fs::path& data,
                               InspectionMode mode, const SourceProgress& beforeCheck) try {
    LiveFiles files(expected, data, SourceMatch::SizeAndTime);
    if (mode == InspectionMode::SerialStartup) {
        for (size_t i = 0; i < files.Count(); ++i) files.Check(i, 0, beforeCheck);
    } else {
        visitFiles(files.Count(), {}, [&](size_t i, size_t lane) { files.Check(i, lane); });
    }
    return {};
} catch (const std::exception& e) {
    return e.what();
}

bool CheckLiveSourcesAndMeshes(const ProfileSources& expected, const fs::path& data,
                               std::span<const std::string> full, std::span<const std::string> light,
                               std::span<const fs::path> meshes,
                               std::span<const ProfileSources::Entry> expectedMeshes,
                               uint64_t started, std::stop_token stop, SourceMatch match) {
    sameSlots(expected, full, light);
    LiveFiles files(expected, data, match);
    const size_t nSources = files.Count();
    const size_t nMeshes = meshes.size() == expectedMeshes.size() ? meshes.size() : 0;
    std::atomic<bool> meshesMatch{meshes.size() == expectedMeshes.size()};
    visitFiles(nSources + nMeshes, stop, [&](size_t i, size_t lane) {
        if (i < nSources) return files.Check(i, lane);
        const size_t mi = i - nSources;
        const auto& exp = expectedMeshes[mi];
        RawIdentity raw{};
        try {
            raw = IdentifyRawFile(meshes[mi].c_str(), exp.path, true, false);
        } catch (const std::runtime_error&) {
            // Identity lookup unavailable on a virtual filesystem forces reload, not source failure.
            meshesMatch.store(false, std::memory_order_relaxed);
            return;
        }
        if (raw.changed > started)
            throw std::runtime_error("Exterior cache changed during load: " + exp.path);
        if (!MatchesRaw(exp, raw))
            meshesMatch.store(false, std::memory_order_relaxed);
    });
    return !stop.stop_requested() && meshesMatch.load(std::memory_order_relaxed);
}

std::vector<ProfileSources::Entry> IdentifyCookedMeshes(std::span<const fs::path> files, bool allowMissing,
                                                        std::stop_token stop) {
    std::vector<Entry> result(files.size());
    visitFiles(files.size(), stop, [&](size_t i, size_t) {
        result[i] = IdentifyProfileFile("meshes\\" + files[i].filename().string(), files[i], allowMissing);
    });
    if (stop.stop_requested()) result.clear();
    return result;
}
} // namespace snan::pipeline
