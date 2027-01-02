#include "BsaReader.h"
#include "Inflate.h"
#include "core/Parallel.h"
#include <algorithm>
#include <atomic>
#include <thread>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <lz4frame.h>
#include <xxhash.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

namespace snan::world {
namespace {
namespace fs = std::filesystem;
using Bytes = std::span<const uint8_t>;

// Windows answers one of these questions at a time, for all programs together.
bool onLocalNtfs(HANDLE handle) {
    wchar_t path[512]{}, filesystem[32]{};
    const auto n = GetFinalPathNameByHandleW(handle, path, DWORD(std::size(path)), VOLUME_NAME_GUID | FILE_NAME_OPENED);
    if (!n || n >= std::size(path) || !std::wstring_view(path).starts_with(L"\\\\?\\Volume{")) return false;
    auto slash = std::wstring_view(path).find(L"}\\");
    if (slash == std::wstring_view::npos) return false;
    path[slash + 2] = L'\0';
    return GetDriveTypeW(path) == DRIVE_FIXED &&
        GetVolumeInformationByHandleW(handle, nullptr, 0, nullptr, nullptr, nullptr, filesystem, DWORD(std::size(filesystem))) &&
        std::wstring_view(filesystem) == L"NTFS";
}
// The same, but asks only once for each volume.
bool onLocalNtfs(HANDLE handle, uint64_t volume) {
    // A server passes on the serial number of its own disk, which can be a copy of one here.
    FILE_REMOTE_PROTOCOL_INFO remote{};
    if (GetFileInformationByHandleEx(handle, FileRemoteProtocolInfo, &remote, sizeof(remote))) return false;
    static std::shared_mutex mutex;
    static std::unordered_set<uint64_t> good;
    {
        const std::shared_lock guard(mutex);
        if (good.contains(volume)) return true;
    }
    if (!onLocalNtfs(handle)) return false;
    const std::lock_guard guard(mutex);
    good.insert(volume);
    return true;
}
// Limit metadata-only reuse to files on a local NTFS volume. Query the opened
// handle so that a junction or file link cannot disguise a network volume.
bool identityOf(HANDLE handle, SourceIdentity& id) {
    FILE_ID_INFO file{};
    FILE_BASIC_INFO basic{};
    FILE_STANDARD_INFO standard{};
    if (!GetFileInformationByHandleEx(handle, FileIdInfo, &file, sizeof(file)) ||
        !GetFileInformationByHandleEx(handle, FileBasicInfo, &basic, sizeof(basic)) ||
        !GetFileInformationByHandleEx(handle, FileStandardInfo, &standard, sizeof(standard)) ||
        !file.VolumeSerialNumber || !basic.CreationTime.QuadPart || !basic.ChangeTime.QuadPart ||
        !basic.LastWriteTime.QuadPart || standard.EndOfFile.QuadPart <= 0 || standard.DeletePending ||
        (basic.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_REPARSE_POINT)) ||
        !onLocalNtfs(handle, file.VolumeSerialNumber))
        return false;
    id.volume = file.VolumeSerialNumber;
    std::memcpy(id.fileId.data(), file.FileId.Identifier, sizeof(file.FileId.Identifier));
    id.size = uint64_t(standard.EndOfFile.QuadPart);
    id.created = uint64_t(basic.CreationTime.QuadPart);
    id.changed = uint64_t(basic.ChangeTime.QuadPart);
    id.written = uint64_t(basic.LastWriteTime.QuadPart);
    return id.fileId[0] || id.fileId[1];
}
template<typename T> T take(Bytes& bytes) {
    if (bytes.size() < sizeof(T)) throw std::runtime_error("Truncated archive table");
    T value;
    std::memcpy(&value, bytes.data(), sizeof(T));
    bytes = bytes.subspan(sizeof(T));
    return value;
}

// A full read decodes directly to the output. For a large DDS, alternate
// two windows so LZ4 can still refer to the previous 64 KiB of history.
// Neither the dictionary nor the checksum may see the patched DDS header.
constexpr size_t windowBytes = 256u << 10;
template<class Consume>
bool decompressFrame(Bytes input, size_t size, std::span<uint8_t> storage, Consume consume) {
    LZ4F_dctx* raw{};
    if (LZ4F_isError(LZ4F_createDecompressionContext(&raw, LZ4F_VERSION))) return false;
    std::unique_ptr<LZ4F_dctx, decltype(&LZ4F_freeDecompressionContext)> ctx(raw, LZ4F_freeDecompressionContext);
    LZ4F_decompressOptions_t options{};
    options.stableDst = 1;
    size_t written = 0;
    uint8_t dummy{};
    while (!input.empty()) {
        const bool rolling = storage.size() < size;
        auto next = storage.subspan(rolling ? written % storage.size() : written);
        size_t src = input.size(), dst = std::min(size - written, next.size());
        if (rolling) dst = std::min(dst, windowBytes);
        const auto result = LZ4F_decompress(ctx.get(), dst ? next.data() : &dummy, &dst, input.data(), &src, &options);
        if (LZ4F_isError(result) || (!dst && !src)) return false;
        input = input.subspan(src);
        if (dst) consume(written, Bytes(next.first(dst)));
        written += dst;
        if (!result) return input.empty() && written == size;
    }
    return false;
}
}

size_t PathHash::operator()(std::string_view path) const noexcept { return size_t(XXH64(path.data(), path.size(), 0)); }

std::string NormalizeVirtualPath(std::string_view path) {
    std::string result;
    for (size_t i = 0; i < path.size();) {
        const size_t end = path.find_first_of("/\\", i);
        const auto part = path.substr(i, end == path.npos ? end : end - i);
        if (i == 0 && part.empty()) return {};
        if (part == ".." || part.ends_with(' ') || (part != "." && part.ends_with('.'))) return {};
        if (!part.empty() && part != ".") {
            if (!result.empty()) result += '\\';
            for (unsigned char c : part) {
                if (c < 32 || c == ':' || c == '"' || c == '<' || c == '>' ||
                    c == '|' || c == '*' || c == '?') return {};
                result += char(c >= 'A' && c <= 'Z' ? c + 32 : c);
            }
        }
        if (end == path.npos) break;
        i = end + 1;
    }
    if (result.starts_with("data\\")) result.erase(0, 5);
    return result;
}

namespace {
// Appends the name of a file in a folder that is already normal. False if it is not a plain file name.
bool appendLeaf(std::string& out, std::string_view leaf) {
    if (leaf.empty() || leaf.back() == '.' || leaf.back() == ' ') return false;
    const auto size = out.size();
    out.resize(size + leaf.size());
    bool plain = true;
    for (size_t i = 0; i < leaf.size(); ++i) {
        const auto c = static_cast<unsigned char>(leaf[i]);
        plain &= c >= 32 && c != ':' && c != '"' && c != '<' && c != '>' && c != '|' && c != '*' && c != '?' && c != '/' && c != '\\';
        out[size + i] = char(c >= 'A' && c <= 'Z' ? c + 32 : c);
    }
    if (!plain) out.resize(size);
    return plain;
}
}

struct BsaReader::Selection {
    std::unordered_set<std::string> files;
    std::unordered_set<std::string> folders;
};

BsaReader::BsaReader(const fs::path& archive) : BsaReader(archive, nullptr) {}

BsaReader::BsaReader(const fs::path& archive, const Selection* selection, Directory* bulk) : archive_(archive) {
    // Tie parsed offsets to the same file as subsequent texture reads. Keep the
    // handle open while loading the directory so a writer cannot replace it.
    HANDLE raw = CreateFileW(archive.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    std::unique_ptr<void, decltype(&CloseHandle)> pinned(raw == INVALID_HANDLE_VALUE ? nullptr : raw, CloseHandle);
    if (pinned && !identityOf(raw, mounted_)) mounted_ = {};
    std::ifstream file(archive, std::ios::binary);
    const auto fail = [&] { throw std::runtime_error("Invalid or unsupported BSA: " + archive.string()); };
    uint32_t h[9];
    if (!file.read(reinterpret_cast<char*>(h), sizeof(h)) || h[0] != 0x00415342 ||
        (h[1] != 104 && h[1] != 105) || h[2] != 36 || (h[3] & 3) != 3) fail();
    version_ = h[1];
    embedNames_ = (h[3] & 0x100) != 0;
    const uint64_t length = fs::file_size(archive);
    const uint64_t folderTable = uint64_t(h[4]) * (version_ == 104 ? 16 : 24);
    const uint64_t blocksSize = uint64_t(h[4]) + h[6] + uint64_t(h[5]) * 16;
    const uint64_t tableSize = folderTable + blocksSize + h[7];
    if (tableSize + 36 > length || tableSize > (1ull << 30)) fail();
    std::vector<uint8_t> table(static_cast<size_t>(tableSize));
    if (!file.read(reinterpret_cast<char*>(table.data()), table.size())) fail();
    Bytes records = Bytes(table).first(folderTable);
    Bytes names = Bytes(table).last(h[7]);
    if (bulk) {
        for (auto& part : *bulk) part.reserve(h[5] / indexParts * 5 / 4 + 1);
    } else if (!selection) entries_.reserve(h[5]);
    std::string text; // Grows, so the views into it come last.
    struct Named { size_t offset, size; Entry entry; };
    std::vector<Named> found;
    if (!selection) found.reserve(h[5]);
    uint64_t total = 0;
    for (uint32_t i = 0; i < h[4]; ++i) {
        take<uint64_t>(records);
        auto count = take<uint32_t>(records);
        uint64_t offset;
        if (version_ == 105) {
            take<uint32_t>(records);
            offset = take<uint64_t>(records);
        } else offset = take<uint32_t>(records);
        // Stored folder offsets include the size of the trailing filename table.
        const uint64_t bias = 36ull + h[7];
        if (offset < bias + folderTable || offset >= bias + folderTable + blocksSize) fail();
        Bytes block = Bytes(table).first(folderTable + blocksSize).subspan(offset - bias);
        const auto folderLen = take<uint8_t>(block);
        if (!folderLen || folderLen > block.size() || block[folderLen - 1] != 0) fail();
        std::string folder(reinterpret_cast<const char*>(block.data()), folderLen - 1);
        if (!folder.empty()) folder += '\\';
        // Keep validating every record, even in unrelated folders. Normalize
        // with a dummy leaf so a leading Data\ is handled exactly as below.
        auto prefix = NormalizeVirtualPath(folder + "_");
        const bool validFolder = !prefix.empty();
        if (validFolder) prefix.pop_back();
        const bool wantedFolder = !selection || selection->folders.contains(prefix);
        block = block.subspan(folderLen);
        total += count;
        if (total > h[5]) fail();
        for (uint32_t j = 0; j < count; ++j) {
            take<uint64_t>(block);
            const auto sizeFlags = take<uint32_t>(block);
            const auto fileOffset = take<uint32_t>(block);
            const uint32_t size = sizeFlags & ~0x40000000u;
            if (uint64_t(fileOffset) + size > length || fileOffset < tableSize + 36) fail();
            auto end = std::find(names.begin(), names.end(), 0);
            if (end == names.end()) fail();
            auto n = static_cast<size_t>(end - names.begin());
            const std::string_view leaf(reinterpret_cast<const char*>(names.data()), n);
            names = names.subspan(n + 1);
            // Some archives store subdirectories in the leaf itself.
            if (!wantedFolder && !leaf.empty() && leaf != "." && !leaf.contains('\\') && !leaf.contains('/')) continue;
            const auto start = text.size();
            text += prefix;
            if (!validFolder || !appendLeaf(text, leaf)) {
                text.resize(start);
                text += NormalizeVirtualPath(folder + std::string(leaf));
            }
            const auto path = std::string_view(text).substr(start);
            if (path.empty() || (selection && !selection->files.contains(std::string(path)))) text.resize(start);
            else found.push_back({start, path.size(), {fileOffset, size, bool(h[3] & 4) != bool(sizeFlags & 0x40000000)}});
        }
    }
    // Some packers reserve a larger filename table than the actual NUL-terminated names.
    if (total != h[5]) fail();
    names_ = std::make_shared<const std::string>(std::move(text));
    for (const auto& item : found) {
        const auto name = std::string_view(*names_).substr(item.offset, item.size);
        if (bulk) (*bulk)[partOf(name)].emplace_back(name, item.entry);
        else entries_.insert_or_assign(name, item.entry);
    }
}

bool BsaReader::Exists(std::string_view path) const {
    return entries_.contains(NormalizeVirtualPath(path));
}

std::vector<std::string> BsaReader::FilesIn(std::string_view directory) const {
    auto prefix = NormalizeVirtualPath(directory);
    if (prefix.empty()) throw std::invalid_argument("Invalid BSA directory");
    prefix += '\\';
    std::vector<std::string> result;
    for (const auto& [path, entry] : entries_) {
        if (path.starts_with(prefix) && path.size() > prefix.size() && path.find('\\', prefix.size()) == path.npos)
            result.emplace_back(path.substr(prefix.size()));
    }
    std::ranges::sort(result);
    return result;
}

bool BsaReader::ReadFile(std::string_view path, std::vector<uint8_t>& outBytes) const {
    auto it = entries_.find(NormalizeVirtualPath(path));
    if (it == entries_.end()) return false;
    return ReadEntry(it->second, outBytes);
}
bool BsaReader::ReadEntry(const Entry& entry, std::vector<uint8_t>& outBytes) const {
    std::ifstream in(archive_, std::ios::binary);
    std::vector<uint8_t> stored(entry.size);
    if (!in.seekg(entry.offset).read(reinterpret_cast<char*>(stored.data()), entry.size)) return false;
    return DecodeEntry(entry, stored, outBytes);
}

bool BsaReader::Stamp(const Entry& entry, SourceIdentity& stamp) const {
    if (!mounted_.volume) return false;
    if (mounted_ != stamp)
        throw std::runtime_error("Archive changed since mounting. Rerun with stable files: " + archive_.string());
    stamp.archiveRange = (uint64_t(entry.offset) << 32) | entry.size;
    stamp.archiveFlags = (uint64_t(version_) << 2) | (embedNames_ ? 2u : 0u) | (entry.compressed ? 1u : 0u);
    return true;
}
namespace {
// Keep page requests and decoding on the corresponding open file. Only the
// view has to stay alive after MapViewOfFile succeeds.
struct MappedEntry {
    std::unique_ptr<void, decltype(&UnmapViewOfFile)> view{nullptr, UnmapViewOfFile};
    Bytes bytes;

    MappedEntry(HANDLE file, uint64_t offset, uint64_t size) {
        static const DWORD granularity = [] {
            SYSTEM_INFO info{};
            GetSystemInfo(&info);
            return info.dwAllocationGranularity;
        }();
        const auto extra = offset % granularity;
        const auto aligned = offset - extra;
        std::unique_ptr<void, decltype(&CloseHandle)> map(
            CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr), CloseHandle);
        if (!map) return;
        view.reset(MapViewOfFile(map.get(), FILE_MAP_READ, DWORD(aligned >> 32), DWORD(aligned), extra + size));
        if (view) bytes = Bytes(static_cast<const uint8_t*>(view.get()) + extra, size);
    }
    bool prefetch() const {
        if (!view) return false;
        WIN32_MEMORY_RANGE_ENTRY range{const_cast<uint8_t*>(bytes.data()), bytes.size()};
        return PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) != FALSE;
    }
};

constexpr size_t omitHead = 256;
SourceOmit omitted(const SourceOmitRange& omit, std::span<uint8_t> bytes, size_t size) {
    const auto head = bytes.first(std::min(omitHead, bytes.size()));
    const auto range = omit(head, size);
    if (!range.skip || range.keep > head.size() || range.skip > size - range.keep) return {};
    return range;
}

std::span<uint8_t> buffer(std::vector<uint8_t>& storage, size_t size) {
    if (storage.size() < size) std::vector<uint8_t>(size).swap(storage);
    return std::span(storage).first(size);
}
}

bool BsaReader::DecodeEntry(const Entry& entry, Bytes bytes, std::vector<uint8_t>& outBytes,
                            const SourceOmitRange* omit, ArchiveScratch* scratch) const {
    if (embedNames_) {
        if (bytes.empty() || bytes.size() <= bytes.front()) return false;
        bytes = bytes.subspan(size_t(bytes.front()) + 1);
    }
    if (!entry.compressed) {
        outBytes.assign(bytes.begin(), bytes.end());
        if (omit) VirtualFileSystem::ApplyOmit(*omit, outBytes);
        return true;
    }
    if (bytes.size() < 4) return false;
    auto size = take<uint32_t>(bytes);
    if (size > 0x40000000u) return false;
    std::vector<uint8_t> temporary;
    if (version_ == 105 && omit && scratch && scratch->limit >= 2 * windowBytes && size >= 4 * windowBytes) {
        // Keep the header and the selected tail without materializing every
        // level. Still consume and validate the entire linked frame.
        auto windows = buffer(scratch->decoded, 2 * windowBytes);
        outBytes.clear();
        size_t tail = 0;
        return decompressFrame(bytes, size, windows, [&](size_t offset, Bytes block) {
            if (offset < omitHead) {
                const size_t n = std::min(omitHead - offset, block.size());
                outBytes.insert(outBytes.end(), block.begin(), block.begin() + n);
                if (outBytes.size() < omitHead) return;
                const auto [keep, skip] = omitted(*omit, outBytes, size);
                tail = keep + skip;
                outBytes.erase(outBytes.begin() + ptrdiff_t(keep),
                               outBytes.begin() + ptrdiff_t(std::min(omitHead, tail)));
                outBytes.reserve(size - skip);
                block = block.subspan(n);
                offset += n;
            }
            if (offset < tail) block = block.subspan(std::min(tail - offset, block.size()));
            outBytes.insert(outBytes.end(), block.begin(), block.end());
        });
    }
    const bool reuse = omit && scratch && size && size <= scratch->limit;
    auto decoded = buffer(reuse ? scratch->decoded : temporary, size);
    if (version_ == 105) {
        if (!decompressFrame(bytes, size, decoded, [](size_t, Bytes) {})) return false;
    } else {
        if (!Inflate(bytes, decoded.data(), size)) return false;
    }
    if (reuse) {
        // The callback may patch the header. Copy only that and the selected mip tail.
        const auto [keep, skip] = omitted(*omit, decoded, size);
        outBytes.resize(size - skip);
        if (keep) std::memcpy(outBytes.data(), decoded.data(), keep);
        if (size > keep + skip)
            std::memcpy(outBytes.data() + keep, decoded.data() + keep + skip, size - keep - skip);
    } else {
        if (omit) VirtualFileSystem::ApplyOmit(*omit, temporary);
        outBytes.swap(temporary);
    }
    return true;
}

void VirtualFileSystem::MountLooseRoot(const fs::path& root) {
    if (!fs::is_directory(root)) throw std::runtime_error("Missing loose root: " + root.string());
    roots_.push_back(root);
}
void VirtualFileSystem::MountIndexedLooseRoots(std::span<const fs::path> roots,
                                              std::span<const std::string_view> subdirs) {
    MountIndexedLooseRoots(roots, subdirs, {});
}
void VirtualFileSystem::MountIndexedLooseRoots(std::span<const fs::path> roots,
                                              std::span<const std::string_view> subdirs,
                                              const std::function<void()>& profileReady) {
    using File = std::pair<std::string, fs::path>;
    struct Job { size_t root; fs::path folder; };
    std::vector<Job> jobs;
    std::vector<std::vector<File>> files;
    // A wide profile already spreads over its mods. The game's own Data folder is one root,
    // so its folders are split instead.
    const bool split = roots.size() < 8;
    std::vector<size_t> lengths;
    for (const auto& root : roots) lengths.push_back((root / "x").native().size() - 1);
    const auto indexStart = fs::file_time_type::clock::now();
    std::mutex stampMutex;
    const auto index = [&](size_t job, const fs::directory_entry& entry, bool top) {
        if (!entry.is_regular_file()) return;
        // MSVC directory entries cache FILETIME and size from enumeration.
        // Keep only exceptional dates, keyed by physical path to respect overrides.
        if (!top) {
            std::error_code ec;
            const auto written = entry.last_write_time(ec);
            if (!ec && written > indexStart) {
                const auto size = entry.file_size(ec);
                if (!ec) {
                    const std::lock_guard lock(stampMutex);
                    futureStamps_.try_emplace(entry.path(), FileStamp{size, uint64_t(written.time_since_epoch().count())});
                }
            }
        }
        // Every path here starts with that of its root. Taking them apart name by name is slow.
        const auto utf8 = fs::path(std::wstring_view(entry.path().native()).substr(lengths[jobs[job].root])).u8string();
        auto key = NormalizeVirtualPath({reinterpret_cast<const char*>(utf8.data()), utf8.size()});
        if (key.empty()) return;
        if (!top || key.ends_with(".esm") || key.ends_with(".esp") || key.ends_with(".esl") || key.ends_with(".bsa") ||
            (key.ends_with(".ini") && key.contains("_swap")))
            files[job].emplace_back(std::move(key), entry.path());
    };
    const auto run = [&](size_t first, auto work) {
        std::vector<std::exception_ptr> errors(jobs.size());
        files.resize(jobs.size());
        std::atomic_size_t next{first};
        {
            std::vector<std::jthread> workers;
            const auto count = std::min<size_t>(jobs.size() - first, std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
            for (size_t n = 0; n < count; ++n)
                workers.emplace_back([&] {
                    for (size_t i; (i = next++) < jobs.size();)
                        try { work(i); } catch (...) { errors[i] = std::current_exception(); }
                });
        }
        for (auto& error : errors) if (error) std::rethrow_exception(error);
    };
    const auto deep = [&](size_t i, const fs::path& folder) {
        for (const auto& file : fs::recursive_directory_iterator(folder)) index(i, file, false);
    };
    for (size_t i = 0; i < roots.size(); ++i) jobs.push_back({i, roots[i]});
    std::vector<std::vector<fs::path>> later(roots.size());
    run(0, [&](size_t i) {
        for (const auto& entry : fs::directory_iterator(jobs[i].folder)) {
            if (!entry.is_directory()) { index(i, entry, true); continue; }
            auto name = entry.path().filename().u8string();
            auto key = NormalizeVirtualPath({reinterpret_cast<const char*>(name.data()), name.size()});
            if (std::ranges::find(subdirs, key) == subdirs.end()) continue;
            // BOS 4 enumerates only direct children. Publish them before the
            // scanner starts, even when large profiles defer asset indexing.
            if (key == "baseobjectswapper") {
                for (const auto& inner : fs::directory_iterator(entry)) index(i, inner, false);
                continue;
            }
            if (key == "seasons") { deep(i, entry.path()); continue; }
            if (!split) { later[i].push_back(entry.path()); continue; }
            for (const auto& inner : fs::directory_iterator(entry)) {
                if (inner.is_directory()) later[i].push_back(inner.path());
                else index(i, inner, false);
            }
        }
    });
    const auto publish = [&](size_t first) {
        // Jobs in each pass follow the priority order of their roots.
        for (size_t i = first; i < jobs.size(); ++i)
            for (auto& [key, path] : files[i]) indexedLoose_.try_emplace(std::move(key), std::move(path));
    };
    publish(0);
    // The plugin list, swaps, archives and season rules are now known. The
    // plugin scanner can start while the remaining asset folders are indexed.
    if (profileReady) profileReady();
    const size_t first = jobs.size();
    for (size_t i = 0; i < later.size(); ++i)
        for (auto& folder : later[i]) jobs.push_back({i, std::move(folder)});
    if (jobs.size() > first) {
        run(first, [&](size_t i) { deep(i, jobs[i].folder); });
        publish(first);
    }
}
bool VirtualFileSystem::MatchesFutureStamp(const std::string& key, uint64_t size, uint64_t written) const {
    const auto file = indexedLoose_.find(key);
    if (file == indexedLoose_.end()) return false;
    const auto stamp = futureStamps_.find(file->second);
    return stamp != futureStamps_.end() && stamp->second.size == size && stamp->second.written == written;
}
void VirtualFileSystem::MountArchive(const fs::path& path) {
    archives_.emplace_back(path);
    index(archives_.size() - 1);
}
void VirtualFileSystem::index(size_t archive) {
    for (const auto& [name, entry] : archives_[archive].entries_)
        archiveIndex_[BsaReader::partOf(name)].insert_or_assign(name, Location{uint32_t(archive), entry});
}
const VirtualFileSystem::Location* VirtualFileSystem::findArchive(std::string_view key) const {
    const auto& part = archiveIndex_[BsaReader::partOf(key)];
    const auto it = part.find(key);
    return it == part.end() ? nullptr : &it->second;
}
std::vector<std::string> VirtualFileSystem::MountArchives(std::span<const fs::path> paths, bool strict) {
    std::vector<std::optional<BsaReader>> opened(paths.size());
    std::vector<std::string> errors(paths.size());
    std::vector<std::exception_ptr> thrown(paths.size());
    std::vector<BsaReader::Directory> records(paths.size());
    ParallelFor(paths.size(), std::thread::hardware_concurrency(), [&](size_t i) {
        try {
            opened[i] = BsaReader(paths[i], nullptr, &records[i]);
        }
        catch (...) { opened[i].reset(); thrown[i] = std::current_exception(); }
    });
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!thrown[i]) continue;
        if (strict) std::rethrow_exception(thrown[i]);
        try { std::rethrow_exception(thrown[i]); }
        catch (const std::bad_alloc&) { throw; }
        catch (const std::exception& e) { errors[i] = *e.what() ? e.what() : "unknown error"; }
    }
    std::vector<uint32_t> number(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!opened[i]) continue;
        number[i] = uint32_t(archives_.size());
        archives_.push_back(std::move(*opened[i]));
    }
    ParallelFor(BsaReader::indexParts, std::thread::hardware_concurrency(), [&](size_t p) {
        auto& part = archiveIndex_[p];
        size_t entries = part.size();
        for (size_t i = 0; i < paths.size(); ++i) if (opened[i]) entries += records[i][p].size();
        part.reserve(entries);
        for (size_t i = 0; i < paths.size(); ++i)
            if (opened[i]) for (const auto& [name, entry] : records[i][p])
                part.insert_or_assign(name, Location{number[i], entry});
    });
    return errors;
}
void VirtualFileSystem::MountOptionalFiles(std::span<const fs::path> archives, std::span<const std::string> files,
                                            std::stop_token stop) {
    BsaReader::Selection wanted;
    for (const auto& file : files) {
        auto key = NormalizeVirtualPath(file);
        if (key.empty() || indexedLoose_.contains(key)) continue;
        if (std::ranges::any_of(roots_, [&](const auto& root) { return fs::is_regular_file(root / key); })) continue;
        wanted.folders.insert(key.substr(0, key.rfind('\\') + 1));
        wanted.files.insert(std::move(key));
    }
    for (auto it = archives.rbegin(); it != archives.rend() && !wanted.files.empty(); ++it) {
        if (stop.stop_requested()) return;
        try {
            BsaReader reader(*it, &wanted);
            if (reader.entries_.empty()) continue;
            const auto& mounted = archives_.emplace_back(std::move(reader));
            index(archives_.size() - 1);
            for (const auto& [key, entry] : mounted.entries_) wanted.files.erase(std::string(key));
        } catch (const std::runtime_error&) {
            // Optional texture archives used to be mounted independently.
            // An invalid table must not hide a valid lower-priority winner.
        }
    }
}
bool VirtualFileSystem::Exists(std::string_view path) const {
    auto key = NormalizeVirtualPath(path);
    if (key.empty()) return false;
    if (indexedLoose_.contains(key)) return true;
    for (const auto& root : roots_) if (fs::is_regular_file(root / key)) return true;
    return findArchive(key) != nullptr;
}
VirtualFileSystem::Resolved VirtualFileSystem::Resolve(const std::string& key) const {
    if (key.empty()) return {};
    if (auto loose = indexedLoose_.find(key); loose != indexedLoose_.end()) return {loose->second};
    for (const auto& root : roots_) {
        const auto file = root / key;
        if (fs::is_regular_file(file)) return {file};
    }
    const auto* found = findArchive(key);
    if (!found) return {};
    const auto& archive = archives_[found->archive];
    return {archive.archive_, &archive, &found->entry};
}

std::filesystem::path VirtualFileSystem::Origin(std::string_view path) const { return Resolve(NormalizeVirtualPath(path)).physical; }

bool VirtualFileSystem::ReadSelected(std::string_view path, std::span<uint8_t> prefix, const SelectRange& select,
                                     std::vector<uint8_t>& out, uint64_t& readBytes) const {
    readBytes = 0;
    const auto key = NormalizeVirtualPath(path);
    const auto [physical, archive, entry] = Resolve(key);
    if (physical.empty() || !select) return false;
    // Bound the range to the logical file, not the containing archive.
    const auto valid = [](FileRange r, uint64_t length) {
        return r.size && r.offset <= length && r.size <= length - r.offset;
    };
    if (entry && entry->compressed) {
        std::vector<uint8_t> bytes;
        readBytes = entry->size;
        if (!archive->ReadEntry(*entry, bytes)) return false;
        const auto part = select(std::span(bytes).first(std::min(prefix.size(), bytes.size())), bytes.size());
        if (!valid(part, bytes.size())) return false;
        out.assign(bytes.data() + part.offset, bytes.data() + part.offset + part.size);
        return true;
    }
    std::ifstream stream(physical, std::ios::binary | std::ios::ate);
    const auto end = stream.tellg();
    if (end < 0) return false;
    const auto size = static_cast<uint64_t>(end);
    uint64_t offset = entry ? entry->offset : 0;
    uint64_t length = entry ? entry->size : size;
    if (!valid({offset, length}, size) || !stream.seekg(offset)) return false;
    if (entry && archive->embedNames_) {
        uint8_t n{};
        if (!stream.read(reinterpret_cast<char*>(&n), 1) || length <= uint64_t(n) + 1) return false;
        offset += 1u + n;
        length -= 1u + n;
        ++readBytes;
        if (!stream.seekg(offset)) return false;
    }
    auto head = prefix.first(std::min<size_t>(prefix.size(), length));
    if (head.size() && !stream.read(reinterpret_cast<char*>(head.data()), head.size())) return false;
    readBytes += head.size();
    const auto part = select(head, length);
    if (!valid(part, length)) return false;
    std::vector<uint8_t> result(static_cast<size_t>(part.size));
    const size_t have = part.offset < head.size() ? std::min<size_t>(head.size() - part.offset, result.size()) : 0;
    if (have) std::memcpy(result.data(), head.data() + part.offset, have);
    if (have < result.size()) {
        if (!stream.seekg(offset + part.offset + have)
                .read(reinterpret_cast<char*>(result.data() + have), result.size() - have)) return false;
        readBytes += result.size() - have;
    }
    out.swap(result);
    return true;
}

void VirtualFileSystem::ApplyOmit(const OmitRange& omit, std::vector<uint8_t>& bytes) {
    const auto [keep, skip] = omitted(omit, bytes, bytes.size());
    if (!skip) return;
    bytes.erase(bytes.begin() + ptrdiff_t(keep), bytes.begin() + ptrdiff_t(keep + skip));
}

void VirtualFileSystem::Warm(std::string_view path, const OmitRange* omit) const {
    const auto [physical, archive, entry] = Resolve(NormalizeVirtualPath(path));
    if (physical.empty()) return;
    HANDLE raw = CreateFileW(physical.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) return;
    const std::unique_ptr<void, decltype(&CloseHandle)> file(raw, CloseHandle);
    LARGE_INTEGER length{};
    if (!GetFileSizeEx(raw, &length)) return;
    uint64_t at = entry ? entry->offset : 0, end = entry ? at + entry->size : uint64_t(length.QuadPart);
    if (entry && entry->compressed && omit && entry->size >= (128u << 10) &&
        end <= uint64_t(length.QuadPart) && MappedEntry(raw, at, entry->size).prefetch()) return;
    thread_local std::vector<uint8_t> buffer(size_t(1) << 20);
    const auto read = [&](uint64_t from, uint64_t size) -> size_t {
        OVERLAPPED position{};
        position.Offset = DWORD(from);
        position.OffsetHigh = DWORD(from >> 32);
        DWORD count{};
        return ::ReadFile(raw, buffer.data(), DWORD(std::min<uint64_t>(size, buffer.size())), &count, &position) ? count : 0;
    };
    if (omit && !(entry && entry->compressed)) {
        if (entry && archive->embedNames_) {
            if (!read(at, 1)) return;
            at += 1u + buffer[0];
        }
        if (at >= end) return;
        const auto head = read(at, std::min<uint64_t>(omitHead, end - at));
        const auto [keep, skip] = (*omit)(std::span(buffer).first(head), end - at);
        if (skip && keep <= head && skip <= end - at - keep) at += keep + skip;
    }
    while (at < end) {
        const auto count = read(at, end - at);
        if (!count) return;
        at += count;
    }
}
bool VirtualFileSystem::Identify(std::string_view path, SourceIdentity& current) const {
    current = {};
    const auto [physical, archive, entry] = Resolve(NormalizeVirtualPath(path));
    if (physical.empty()) return false;
    HANDLE raw = CreateFileW(physical.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) return false;
    const std::unique_ptr<void, decltype(&CloseHandle)> file(raw, CloseHandle);
    SourceIdentity stamp{};
    if (!identityOf(raw, stamp)) return false;
    if (entry && !archive->Stamp(*entry, stamp)) return false;
    current = stamp;
    return true;
}
SourceRead VirtualFileSystem::ReadOrMatch(std::string_view path, std::vector<uint8_t>& out,
                                          SourceIdentity& current, const SourceIdentity* previous,
                                          const OmitRange* omit, ArchiveScratch* scratch) const {
    current = {};
    const auto whole = [&] {
        if (!ReadFile(path, out)) return SourceRead::Failed;
        if (omit) ApplyOmit(*omit, out);
        return SourceRead::Read;
    };
    const auto [physical, archive, entry] = Resolve(NormalizeVirtualPath(path));
    if (physical.empty()) return SourceRead::Failed;
    // Deny replacement and writes during both identity checks and any content read.
    // If another process already has write access, use the ordinary content-only path.
    HANDLE raw = CreateFileW(physical.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) return whole();
    std::unique_ptr<void, decltype(&CloseHandle)> file(raw, CloseHandle);
    SourceIdentity stamp{};
    if (identityOf(raw, stamp)) {
        if (entry) {
            if (!archive->Stamp(*entry, stamp)) return whole();
        }
        current = stamp;
        if (previous && stamp == *previous) return SourceRead::Identical;
    } else {
        return whole();
    }

    uint64_t offset = entry ? entry->offset : 0;
    auto size = entry ? uint64_t(entry->size) : stamp.size;
    if (offset > stamp.size || size > stamp.size - offset) return SourceRead::Failed;
    const auto read = [&](uint64_t at, uint8_t* to, uint64_t length) {
        LARGE_INTEGER position{};
        position.QuadPart = LONGLONG(at);
        if (!SetFilePointerEx(raw, position, nullptr, FILE_BEGIN)) return false;
        for (uint64_t pos = 0; pos < length;) {
            const auto chunk = DWORD(std::min<uint64_t>(length - pos, 16u << 20));
            DWORD count{};
            if (!::ReadFile(raw, to + pos, chunk, &count, nullptr) || !count) return false;
            pos += count;
        }
        return true;
    };
    if (omit && !(entry && entry->compressed)) {
        if (entry && archive->embedNames_) {
            uint8_t n{};
            if (!size || !read(offset, &n, 1) || size <= n) return SourceRead::Failed;
            offset += 1u + n;
            size -= 1u + n;
        }
        std::vector<uint8_t> bytes(size_t(std::min<uint64_t>(omitHead, size)));
        if (!read(offset, bytes.data(), bytes.size())) return SourceRead::Failed;
        auto [keep, skip] = (*omit)(bytes, size);
        if (!skip || keep > bytes.size() || skip > size - keep) keep = bytes.size(), skip = 0;
        bytes.resize(size_t(size - skip));
        if (!read(offset + keep + skip, bytes.data() + keep, size - keep - skip)) return SourceRead::Failed;
        out.swap(bytes);
        return SourceRead::Read;
    }
    // A compressed texture can need tens of MiB of input for just a few
    // KiB of lower mips. Decode from the verified file handle while it still
    // denies replacement and writes. Fall back to a buffered read on failure.
    if (entry && entry->compressed && omit && scratch && size >= (128u << 10)) {
        const MappedEntry input(raw, offset, size);
        if (input.view)
            return archive->DecodeEntry(*entry, input.bytes, out, omit, scratch) ? SourceRead::Read : SourceRead::Failed;
    }
    std::vector<uint8_t> temporary;
    const bool reuse = entry && omit && scratch && size <= scratch->limit;
    auto bytes = buffer(reuse ? scratch->stored : temporary, size_t(size));
    if (!read(offset, bytes.data(), size)) return SourceRead::Failed;
    if (entry)
        return archive->DecodeEntry(*entry, bytes, out, omit, scratch) ? SourceRead::Read : SourceRead::Failed;
    out.swap(temporary);
    return SourceRead::Read;
}

bool VirtualFileSystem::ReadFile(std::string_view path, std::vector<uint8_t>& out) const {
    auto key = NormalizeVirtualPath(path);
    if (key.empty()) return false;
    auto readLoose = [&](const fs::path& loose) {
        std::ifstream f(loose, std::ios::binary | std::ios::ate);
        const auto size = f.tellg();
        if (size < 0) return false;
        std::vector<uint8_t> contents(static_cast<size_t>(size));
        if (!f.seekg(0).read(reinterpret_cast<char*>(contents.data()), size)) return false;
        out.swap(contents);
        return true;
    };
    if (auto it = indexedLoose_.find(key); it != indexedLoose_.end()) return readLoose(it->second);
    for (const auto& root : roots_) {
        const auto loose = root / key;
        if (fs::is_regular_file(loose)) return readLoose(loose);
    }
    const auto* found = findArchive(key);
    return found && archives_[found->archive].ReadEntry(found->entry, out);
}
}

