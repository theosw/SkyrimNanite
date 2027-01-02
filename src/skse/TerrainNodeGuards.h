#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

namespace snan::skse::guards {

// The admitted runtimes (Steam and GOG, with both of their version identities) are in RuntimeProfiles.h.
// The AE guard bytes were checked on 1.6.1130, 1.6.1170, GOG 1.6.1179 and 1.7.104. Address Library spacing alone
// cannot predict prologues on 1.6.640 and GOG 1.6.659. Keep the runtime byte checks on every version.

constexpr bool IsAe1799OrNewer(std::uint16_t major, std::uint16_t minor, std::uint16_t patch) noexcept {
    return major > 1u || (major == 1u && (minor > 7u || (minor == 7u && patch >= 99u)));
}

// Finds `needle` inside `haystack` and requires a unique match (fail-closed if 0 or >= 2 matches).
inline std::optional<std::size_t> FindUniqueBytePattern(std::span<const std::uint8_t> haystack,
                                                        std::span<const std::uint8_t> needle) noexcept {
    if (needle.empty() || needle.size() > haystack.size())
        return std::nullopt;
    std::optional<std::size_t> found;
    const std::size_t limit = haystack.size() - needle.size();
    for (std::size_t i = 0; i <= limit; ++i) {
        if (std::memcmp(haystack.data() + i, needle.data(), needle.size()) == 0) {
            if (found.has_value())
                return std::nullopt; // Ambiguous match: refuse to guess.
            found = i;
        }
    }
    return found;
}

// Locates a unique `pattern` followed at `callOffsetFromMatch` by a 5-byte direct call (`E8 rel32`).
inline std::optional<std::size_t> FindUniqueDirectCallAfterPattern(std::span<const std::uint8_t> code,
                                                                   std::span<const std::uint8_t> pattern,
                                                                   std::size_t callOffsetFromMatch) noexcept {
    const auto match = FindUniqueBytePattern(code, pattern);
    if (!match)
        return std::nullopt;
    const std::size_t callSite = *match + callOffsetFromMatch;
    if (callSite < *match || callSite + 5u > code.size() || code[callSite] != 0xE8u)
        return std::nullopt;
    return callSite;
}

struct BytePatchPlan {
    std::size_t offset{};
    std::uint8_t expectedByte{};
    std::uint8_t replacementByte{};
};

// Locates a unique `expected` instruction sequence inside `code` and returns the exact byte offset to patch.
inline std::optional<BytePatchPlan> PlanUniqueBytePatch(std::span<const std::uint8_t> code,
                                                        std::span<const std::uint8_t> expected,
                                                        std::size_t patchOffsetInExpected,
                                                        std::uint8_t replacementByte) noexcept {
    if (patchOffsetInExpected >= expected.size())
        return std::nullopt;
    const auto match = FindUniqueBytePattern(code, expected);
    if (!match)
        return std::nullopt;
    return BytePatchPlan{*match + patchOffsetInExpected, expected[patchOffsetInExpected], replacementByte};
}

// Finish installs the incoming layer over node->objects before dereferencing
// its block at +0x28. Even a valid existing layer cannot rescue a null input.
template<class Task>
bool CanFinishQueuedObject(const Task* task) noexcept {
    return task && task->terrainNode && task->objectLayer;
}

// Address Library IDs for the 7 BGSTerrainNode / BGSQueuedObjectInitialLoad null-block guards.
inline constexpr std::uint64_t kSeQueuedFinishId = 31100u;
inline constexpr std::uint64_t kAeQueuedFinishId = 31908u;
inline constexpr std::uint64_t kSeQueuedFinishVtblId = 255519u;
inline constexpr std::uint64_t kAeQueuedFinishVtblId = 204782u;
inline constexpr std::size_t kQueuedFinishVtblSlot = 2u;

inline constexpr std::uint64_t kSeUpdateObjectsId = 31050u;
inline constexpr std::uint64_t kAeUpdateObjectsId = 31837u;

inline constexpr std::uint64_t kSeDetachAllId = 31052u;
inline constexpr std::uint64_t kAeDetachAllId = 31839u;

inline constexpr std::uint64_t kSeUpdateSubsegId = 31060u;
inline constexpr std::uint64_t kAeUpdateSubsegIdPre1799 = 31847u;
inline constexpr std::uint64_t kAeUpdateSubsegId1799Plus = 523589u;

inline constexpr std::uint64_t kSeEnterMapId = 31062u;
inline constexpr std::uint64_t kAeEnterMapId = 31853u;

inline constexpr std::uint64_t kSeExitMapId = 31063u;
inline constexpr std::uint64_t kAeExitMapId = 31854u;

inline constexpr std::uint64_t kSeSetVisibleId = 31065u;
inline constexpr std::uint64_t kAeSetVisibleId = 31857u;

// Verified SE 1.5.97 byte signatures (disassembled live via Capstone from decrypted SE 1.5.97 .text).
inline constexpr std::array<std::uint8_t, 10> kSeFinishPrologue{
    0x40, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x41, 0x08};

inline constexpr std::array<std::uint8_t, 13> kSeSubsegPrologue{
    0x48, 0x89, 0x4C, 0x24, 0x08, 0x55, 0x56, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x70};

// In SE 1.5.97, BGSTerrainNode::DetachAll inlines the ObjectLayerRelease wrapper:
//   mov rdx, [rbx+0x28]; test rdx, rdx; je +0x17; mov [rbx+0x28], rbp;
//   mov rcx, [rip+disp32]; add rcx, 0xD0; call ObjectLayerPool::Release(pool, layer)
inline constexpr std::array<std::uint8_t, 13> kSeDetachAllReleasePrefix{
    0x48, 0x8B, 0x53, 0x28, 0x48, 0x85, 0xD2, 0x74, 0x17, 0x48, 0x89, 0x6B, 0x28};
inline constexpr std::array<std::uint8_t, 3> kSeDetachAllMovRcxRip{0x48, 0x8B, 0x0D};
inline constexpr std::array<std::uint8_t, 7> kSeDetachAllAddRcxPool{0x48, 0x81, 0xC1, 0xD0, 0x00, 0x00, 0x00};
inline constexpr std::uintptr_t kSeObjectLayerPoolOffset = 0xD0u;

struct SeDetachAllReleaseSite {
    std::size_t ripLoadOffset{}; // offset of `48 8B 0D disp32` (7-byte instruction)
    std::size_t callOffset{};    // offset of `E8 rel32` (5-byte call)
};

inline std::optional<SeDetachAllReleaseSite> FindSeDetachAllReleaseSite(std::span<const std::uint8_t> code) noexcept {
    const auto match = FindUniqueBytePattern(code, kSeDetachAllReleasePrefix);
    if (!match)
        return std::nullopt;
    const std::size_t ripLoad = *match + kSeDetachAllReleasePrefix.size();
    const std::size_t addPool = ripLoad + 7u;
    const std::size_t callOff = addPool + kSeDetachAllAddRcxPool.size();
    if (callOff + 5u > code.size())
        return std::nullopt;
    if (std::memcmp(code.data() + ripLoad, kSeDetachAllMovRcxRip.data(), kSeDetachAllMovRcxRip.size()) != 0)
        return std::nullopt;
    if (std::memcmp(code.data() + addPool, kSeDetachAllAddRcxPool.data(), kSeDetachAllAddRcxPool.size()) != 0)
        return std::nullopt;
    if (code[callOff] != 0xE8u)
        return std::nullopt;
    return SeDetachAllReleaseSite{ripLoad, callOff};
}

// Verified AE (1.6.1130, 1.6.1170, GOG 1.6.1179, 1.7.104) and shared SE/AE byte signatures.
// Note: BGSTerrainNode::UpdateObjects null-deref branch (38B), DetachAll prologue (15B),
// EnterMapMode prologue (10B), ExitMapMode prologue (10B), and SetVisible prologue (10B)
// are byte-for-byte identical between SE 1.5.97, AE 1.6.1170, and AE 1.7.104.
inline constexpr std::array<std::uint8_t, 10> kAeFinishPrologue{
    0x40, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x51, 0x18};

// AE 1.6.1130, 1.6.1170, GOG 1.6.1179 & 1.7.104 BGSTerrainNode::UpdateObjects null-deref bug:
//   mov rax, [rax+0x28] ; block
//   test rax, rax
//   je +0x12            ; jumps to [rax+8] (hide branch) instead of +0x1D (past if/else)
inline constexpr std::array<std::uint8_t, 38> kAeUpdateObjectsNullBranch{
    0x48, 0x8B, 0x40, 0x28,                         // mov rax, [rax+0x28]
    0x48, 0x85, 0xC0,                               // test rax, rax
    0x74, 0x12,                                     // je +0x12 (buggy -> [rax+8])
    0x45, 0x84, 0xED,                               // test r13b, r13b
    0x74, 0x0D,                                     // je +0x0D (hide when rax != null)
    0x48, 0x8B, 0x40, 0x08,                         // mov rax, [rax+8]
    0x83, 0xA0, 0xF4, 0x00, 0x00, 0x00, 0xFE,       // and dword ptr [rax+0xf4], ~1
    0xEB, 0x0B,                                     // jmp +0x0B
    0x48, 0x8B, 0x40, 0x08,                         // mov rax, [rax+8] (CRASH site)
    0x83, 0x88, 0xF4, 0x00, 0x00, 0x00, 0x01,       // or  dword ptr [rax+0xf4], 1
};
// Skyrim VR 1.4.15 has the same branch, with the flags of a node at +0x10C.
inline constexpr std::array<std::uint8_t, 38> kVrUpdateObjectsNullBranch = [] {
    auto code = kAeUpdateObjectsNullBranch;
    code[20] = code[33] = 0x0Cu;
    code[21] = code[34] = 0x01u;
    return code;
}();
inline constexpr std::size_t kAeUpdateObjectsPatchOffset = 8u;
inline constexpr std::uint8_t kAeUpdateObjectsPatchedDisp = 0x1Du;

inline constexpr std::array<std::uint8_t, 12> kAeSubsegProloguePre1799{
    0x48, 0x89, 0x4C, 0x24, 0x08, 0x55, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x70};

inline constexpr std::array<std::uint8_t, 21> kAeSubsegPrologue1799Plus{
    0x48, 0x89, 0x4C, 0x24, 0x08, 0x53, 0x55, 0x56, 0x57, 0x41, 0x54,
    0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 0x58};

inline constexpr std::array<std::uint8_t, 15> kAeDetachAllPrologue{
    0x40, 0x57, 0x48, 0x83, 0xEC, 0x30, 0x48, 0xC7, 0x44, 0x24, 0x20, 0xFE, 0xFF, 0xFF, 0xFF};

inline constexpr std::array<std::uint8_t, 13> kAeDetachAllReleaseSite{
    0x48, 0x8B, 0x4B, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x09, 0x48, 0x89, 0x6B, 0x28};

inline constexpr std::array<std::uint8_t, 10> kAeEnterMapPrologue{
    0x48, 0x89, 0x5C, 0x24, 0x08, 0x57, 0x48, 0x83, 0xEC, 0x30};

inline constexpr std::array<std::uint8_t, 10> kAeExitMapPrologue{
    0x40, 0x57, 0x48, 0x83, 0xEC, 0x20, 0x8B, 0x41, 0x40, 0x48};

inline constexpr std::array<std::uint8_t, 10> kAeSetVisiblePrologue{
    0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xEC, 0x20};

struct SubsegmentsGuardSpec {
    std::uint64_t addressLibId{};
    std::span<const std::uint8_t> prologue{};
};

// AE 1.7.99+ (1.7.104, Address Library v5) retired ID 31847 and re-ID'd
// BGSTerrainNode::UpdateActiveGridObjectSubsegments to 523589 with a 21-byte prologue.
constexpr SubsegmentsGuardSpec SelectAeSubsegmentsGuard(std::uint16_t major, std::uint16_t minor,
                                                        std::uint16_t patch) noexcept {
    if (IsAe1799OrNewer(major, minor, patch))
        return {kAeUpdateSubsegId1799Plus, kAeSubsegPrologue1799Plus};
    return {kAeUpdateSubsegIdPre1799, kAeSubsegProloguePre1799};
}

// Validates that the first >= 5 bytes at `code` are whole, position-independent x64 prologue
// instructions (no RIP-relative operands, no branches) safe for Detours' verbatim copy.
inline std::size_t SafePrologueLength(const std::uint8_t* code, std::size_t size) noexcept {
    auto modrmLen = [&](std::size_t at) -> std::size_t {
        if (at >= size)
            return 0u;
        const std::uint8_t mod = code[at] >> 6;
        const std::uint8_t rm = code[at] & 7u;
        if (mod == 0u && rm == 5u)
            return 0u; // RIP-relative addressing cannot be copied verbatim
        std::size_t len = 1u;
        if (mod != 3u && rm == 4u) {
            if (at + 1u >= size)
                return 0u;
            if (mod == 0u && (code[at + 1u] & 7u) == 5u)
                return 0u;
            ++len;
        }
        return len + (mod == 1u ? 1u : (mod == 2u ? 4u : 0u));
    };

    std::size_t at = 0u;
    while (at < 5u) {
        if (at >= size)
            return 0u;
        std::size_t i = at;
        bool hasRexW = false;
        if (code[i] == 0x66u) {
            ++i;
            if (i >= size) return 0u;
        }
        if ((code[i] & 0xF0u) == 0x40u) {
            hasRexW = (code[i] & 0x08u) != 0u;
            ++i;
            if (i >= size) return 0u;
        }
        const std::uint8_t op = code[i];
        std::size_t len = 0u;
        if (op >= 0x50u && op <= 0x57u) {
            len = 1u;
        } else if (op == 0x6Au) {
            len = 2u;
        } else if (op == 0x90u) {
            len = 1u;
        } else if (op >= 0xB8u && op <= 0xBFu) {
            len = 1u + (hasRexW ? 8u : 4u);
        } else if (op == 0x0Fu && i + 1u < size && (code[i + 1u] == 0xB6u || code[i + 1u] == 0xB7u)) {
            const std::size_t m = modrmLen(i + 2u);
            if (m == 0u) return 0u;
            len = 2u + m;
        } else if (op == 0x89u || op == 0x8Bu || op == 0x8Du || op == 0x31u || op == 0x33u ||
                   op == 0x30u || op == 0x32u || op == 0x84u || op == 0x85u ||
                   op == 0x01u || op == 0x03u || op == 0x29u || op == 0x2Bu) {
            const std::size_t m = modrmLen(i + 1u);
            if (m == 0u) return 0u;
            len = 1u + m;
        } else if (op == 0x83u || op == 0x81u) {
            const std::size_t m = modrmLen(i + 1u);
            if (m == 0u) return 0u;
            len = 1u + m + (op == 0x83u ? 1u : 4u);
        } else if (op == 0xC7u) {
            const std::size_t m = modrmLen(i + 1u);
            if (m == 0u) return 0u;
            len = 1u + m + 4u;
        } else {
            return 0u;
        }
        at = i + len;
    }
    return at <= size ? at : 0u;
}

} // namespace snan::skse::guards
