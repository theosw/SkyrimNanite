#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace snan::viewer {

inline constexpr std::uint32_t kCompactInvalidHandle = 0xFFFFFFFFu;
inline constexpr std::uint32_t kCompactZeroPage = 0xFFFFFFFEu;

struct CompactAllocHandle {
    std::uint32_t page = kCompactInvalidHandle;
    std::uint16_t slot = 0u;
    std::uint16_t exactCount = 0u;
    std::uint32_t offset = 0u;

    [[nodiscard]] constexpr bool Valid() const noexcept {
        return page != kCompactInvalidHandle;
    }
};

// O(1) fixed-page segregated size-class slab allocator.
// Pages are recycled immediately across size classes when empty, avoiding
// unbounded external fragmentation while rounding allocations to size classes
// (with partial-page sharing and larger-class fallback borrowing when full).
class CompactPoolAllocator {
public:
    static constexpr std::array<std::uint32_t, 18> kAllClasses{{
        8u, 16u, 24u, 32u, 40u, 48u, 56u, 64u, 80u, 96u, 112u, 128u,
        160u, 192u, 256u, 384u, 512u, 1024u
    }};
    static constexpr std::uint32_t kNoPage = 0xFFFFFFFFu;
    static constexpr std::uint8_t kNoClass = 0xFFu;

    [[nodiscard]] static std::uint32_t RoundUpClassSize(std::uint32_t count) noexcept {
        if (count == 0u) return 0u;
        for (const std::uint32_t c : kAllClasses) {
            if (count <= c) return c;
        }
        return count;
    }

    void Initialize(std::uint32_t totalUnits, std::uint32_t minPageUnits, std::uint32_t maxItemUnits) {
        m_classes.clear();
        m_pages.clear();
        m_freePages.clear();
        m_partialHead.fill(kNoPage);
        m_freeSlotCount.fill(0u);
        m_usedSlottedUnits = 0u;
        m_usedExactUnits = 0u;
        m_liveAllocations = 0u;

        const std::uint32_t itemCap = std::max(1u, RoundUpClassSize(maxItemUnits));
        m_pageUnits = std::max(minPageUnits, itemCap);
        // Ensure every active class fits inside a 64-bit freeMask (<= 64 slots/page).
        for (const std::uint32_t c : kAllClasses) {
            if (c > m_pageUnits) break;
            if (m_pageUnits / c <= 64u) {
                m_classes.push_back(c);
            }
        }
        if (m_classes.empty()) {
            m_classes.push_back(m_pageUnits);
        } else if (m_classes.back() < m_pageUnits && m_pageUnits / m_classes.back() > 1u) {
            m_classes.push_back(m_pageUnits);
        }

        m_pageCount = totalUnits / m_pageUnits;
        m_capacityUnits = m_pageCount * m_pageUnits;
        m_pages.resize(m_pageCount);
        m_freePages.reserve(m_pageCount);
        for (std::uint32_t i = m_pageCount; i > 0u; --i) {
            m_freePages.push_back(i - 1u);
        }
    }

    void Reset() noexcept {
        m_freePages.clear();
        m_freePages.reserve(m_pageCount);
        m_partialHead.fill(kNoPage);
        m_freeSlotCount.fill(0u);
        for (Page& p : m_pages) {
            p = Page{};
        }
        for (std::uint32_t i = m_pageCount; i > 0u; --i) {
            m_freePages.push_back(i - 1u);
        }
        m_usedSlottedUnits = 0u;
        m_usedExactUnits = 0u;
        m_liveAllocations = 0u;
    }

    [[nodiscard]] std::uint32_t ClassForCount(std::uint32_t count) const noexcept {
        if (count == 0u || m_classes.empty()) return kNoClass;
        for (std::size_t i = 0; i < m_classes.size(); ++i) {
            if (count <= m_classes[i]) return static_cast<std::uint32_t>(i);
        }
        return kNoClass;
    }

    [[nodiscard]] std::uint32_t ClassSize(std::uint32_t cls) const noexcept {
        return cls < m_classes.size() ? m_classes[cls] : 0u;
    }

    [[nodiscard]] std::uint32_t ClassCapacity(std::uint32_t cls) const noexcept {
        if (cls >= m_classes.size() || m_classes[cls] == 0u) return 0u;
        return m_pageUnits / m_classes[cls];
    }

    [[nodiscard]] std::uint32_t PageUnits() const noexcept { return m_pageUnits; }
    [[nodiscard]] std::uint32_t CapacityUnits() const noexcept { return m_capacityUnits; }
    [[nodiscard]] std::uint32_t UsedSlottedUnits() const noexcept { return m_usedSlottedUnits; }
    [[nodiscard]] std::uint32_t UsedExactUnits() const noexcept { return m_usedExactUnits; }
    [[nodiscard]] std::uint32_t LiveAllocations() const noexcept { return m_liveAllocations; }
    [[nodiscard]] std::uint32_t ActivePages() const noexcept {
        return m_pageCount - static_cast<std::uint32_t>(m_freePages.size());
    }
    [[nodiscard]] std::uint32_t FreePageCount() const noexcept {
        return static_cast<std::uint32_t>(m_freePages.size());
    }
    [[nodiscard]] std::uint32_t TotalPages() const noexcept { return m_pageCount; }
    [[nodiscard]] std::uint32_t ClassCount() const noexcept {
        return static_cast<std::uint32_t>(m_classes.size());
    }

    [[nodiscard]] std::uint8_t HandleClass(const CompactAllocHandle& h) const noexcept {
        if (!h.Valid() || h.page == kCompactZeroPage || h.page >= m_pageCount) return kNoClass;
        return m_pages[h.page].classIdx;
    }

    [[nodiscard]] std::uint32_t HandleSlottedUnits(const CompactAllocHandle& h) const noexcept {
        if (!h.Valid() || h.page == kCompactZeroPage || h.page >= m_pageCount) return 0u;
        return m_pages[h.page].slotSize;
    }

    [[nodiscard]] bool HandleFreesWholePage(const CompactAllocHandle& h, std::uint32_t groupSlotsOnPage = 1u) const noexcept {
        if (!h.Valid() || h.page == kCompactZeroPage || h.page >= m_pageCount) return false;
        const Page& p = m_pages[h.page];
        return p.classIdx != kNoClass && p.usedCount > 0u && p.usedCount <= groupSlotsOnPage;
    }

    struct ClassNeed {
        std::array<std::uint32_t, kAllClasses.size() + 1u> counts{};
        bool valid = true;
    };

    [[nodiscard]] std::uint64_t TotalNeededSlottedUnits(const ClassNeed& need) const noexcept {
        std::uint64_t total = 0ull;
        for (std::size_t i = 0; i < m_classes.size(); ++i) {
            total += static_cast<std::uint64_t>(need.counts[i]) * m_classes[i];
        }
        return total;
    }

    [[nodiscard]] std::uint32_t ComputeDeficitClassMask(const ClassNeed& need) const noexcept {
        if (!need.valid) return 0u;
        auto freeSlots = m_freeSlotCount;
        std::uint64_t availPages = m_freePages.size();
        std::uint32_t deficitMask = 0u;
        for (int cls = static_cast<int>(m_classes.size()) - 1; cls >= 0; --cls) {
            std::uint32_t rem = need.counts[static_cast<std::size_t>(cls)];
            if (rem == 0u) continue;
            const std::uint32_t direct = std::min(rem, freeSlots[static_cast<std::size_t>(cls)]);
            rem -= direct;
            freeSlots[static_cast<std::size_t>(cls)] -= direct;
            if (rem > 0u && availPages > 0ull) {
                const std::uint32_t cap = m_pageUnits / m_classes[static_cast<std::size_t>(cls)];
                if (cap == 0u) {
                    deficitMask |= (1u << static_cast<std::uint32_t>(cls));
                    continue;
                }
                const std::uint64_t pagesNeeded = (static_cast<std::uint64_t>(rem) + cap - 1ull) / cap;
                const std::uint64_t usePages = std::min(pagesNeeded, availPages);
                availPages -= usePages;
                const std::uint64_t gained = usePages * cap;
                if (gained >= rem) {
                    freeSlots[static_cast<std::size_t>(cls)] += static_cast<std::uint32_t>(gained - rem);
                    rem = 0u;
                } else {
                    rem -= static_cast<std::uint32_t>(gained);
                }
            }
            if (rem > 0u) {
                for (std::size_t b = static_cast<std::size_t>(cls) + 1u; b < m_classes.size() && rem > 0u; ++b) {
                    const std::uint32_t borrowed = std::min(rem, freeSlots[b]);
                    freeSlots[b] -= borrowed;
                    rem -= borrowed;
                }
            }
            if (rem > 0u) {
                deficitMask |= (1u << static_cast<std::uint32_t>(cls));
            }
        }
        return deficitMask;
    }

    [[nodiscard]] ClassNeed ComputeNeed(std::span<const std::uint32_t> counts) const noexcept {
        ClassNeed need{};
        for (const std::uint32_t count : counts) {
            if (count == 0u) continue;
            const std::uint32_t cls = ClassForCount(count);
            if (cls == kNoClass || count > 0xFFFFu) {
                need.valid = false;
                return need;
            }
            ++need.counts[cls];
        }
        return need;
    }

    [[nodiscard]] bool CanAllocate(const ClassNeed& need) const noexcept {
        if (!need.valid) return false;
        auto freeSlots = m_freeSlotCount;
        std::uint64_t availPages = m_freePages.size();
        for (int cls = static_cast<int>(m_classes.size()) - 1; cls >= 0; --cls) {
            std::uint32_t rem = need.counts[static_cast<std::size_t>(cls)];
            if (rem == 0u) continue;
            const std::uint32_t direct = std::min(rem, freeSlots[static_cast<std::size_t>(cls)]);
            rem -= direct;
            freeSlots[static_cast<std::size_t>(cls)] -= direct;
            if (rem > 0u && availPages > 0ull) {
                const std::uint32_t cap = m_pageUnits / m_classes[static_cast<std::size_t>(cls)];
                if (cap == 0u) return false;
                const std::uint64_t pagesNeeded = (static_cast<std::uint64_t>(rem) + cap - 1ull) / cap;
                const std::uint64_t usePages = std::min(pagesNeeded, availPages);
                availPages -= usePages;
                const std::uint64_t gained = usePages * cap;
                if (gained >= rem) {
                    freeSlots[static_cast<std::size_t>(cls)] += static_cast<std::uint32_t>(gained - rem);
                    rem = 0u;
                } else {
                    rem -= static_cast<std::uint32_t>(gained);
                }
            }
            if (rem > 0u) {
                for (std::size_t b = static_cast<std::size_t>(cls) + 1u; b < m_classes.size() && rem > 0u; ++b) {
                    const std::uint32_t borrowed = std::min(rem, freeSlots[b]);
                    freeSlots[b] -= borrowed;
                    rem -= borrowed;
                }
            }
            if (rem > 0u) return false;
        }
        return true;
    }

    [[nodiscard]] bool CanAllocate(std::span<const std::uint32_t> counts) const noexcept {
        return CanAllocate(ComputeNeed(counts));
    }

    [[nodiscard]] bool Allocate(std::uint32_t count, CompactAllocHandle& outHandle) noexcept {
        outHandle = {};
        if (count == 0u) {
            outHandle.page = kCompactZeroPage;
            outHandle.slot = 0u;
            outHandle.exactCount = 0u;
            outHandle.offset = 0u;
            return true;
        }
        std::uint32_t cls = ClassForCount(count);
        if (cls == kNoClass || count > 0xFFFFu) return false;

        std::uint32_t pageIdx = m_partialHead[cls];
        if (pageIdx == kNoPage) {
            if (!m_freePages.empty()) {
                pageIdx = m_freePages.back();
                m_freePages.pop_back();
                Page& p = m_pages[pageIdx];
                const std::uint32_t slotSize = m_classes[cls];
                const std::uint32_t cap = m_pageUnits / slotSize;
                p.classIdx = static_cast<std::uint8_t>(cls);
                p.capacity = static_cast<std::uint8_t>(cap);
                p.usedCount = 0u;
                p.slotSize = static_cast<std::uint16_t>(slotSize);
                p.exactUnits = 0u;
                p.freeMask = (cap >= 64u) ? ~0ull : ((1ull << cap) - 1ull);
                p.prev = kNoPage;
                p.next = kNoPage;
                m_freeSlotCount[cls] += cap;
                PushPartial(cls, pageIdx);
            } else {
                // Borrow from the smallest larger class with a free partial slot when pages are exhausted (M2).
                for (std::uint32_t b = cls + 1u; b < static_cast<std::uint32_t>(m_classes.size()); ++b) {
                    if (m_partialHead[b] != kNoPage) {
                        cls = b;
                        pageIdx = m_partialHead[b];
                        break;
                    }
                }
                if (pageIdx == kNoPage) return false;
            }
        }

        Page& p = m_pages[pageIdx];
        const auto bit = static_cast<std::uint32_t>(std::countr_zero(p.freeMask));
        if (bit >= p.capacity) return false;
        p.freeMask &= ~(1ull << bit);
        ++p.usedCount;
        p.exactUnits += count;
        --m_freeSlotCount[cls];
        if (p.freeMask == 0ull) {
            UnlinkPartial(cls, pageIdx);
        }

        outHandle.page = pageIdx;
        outHandle.slot = static_cast<std::uint16_t>(bit);
        outHandle.exactCount = static_cast<std::uint16_t>(count);
        outHandle.offset = pageIdx * m_pageUnits + bit * p.slotSize;
        m_usedSlottedUnits += p.slotSize;
        m_usedExactUnits += count;
        ++m_liveAllocations;
        return true;
    }

    void Free(CompactAllocHandle& handle) noexcept {
        if (!handle.Valid()) return;
        if (handle.page == kCompactZeroPage) {
            handle = {};
            return;
        }
        const std::uint32_t pageIdx = handle.page;
        if (pageIdx >= m_pageCount) {
            handle = {};
            return;
        }
        Page& p = m_pages[pageIdx];
        if (p.classIdx == kNoClass || handle.slot >= p.capacity) {
            handle = {};
            return;
        }
        const std::uint64_t bitMask = 1ull << handle.slot;
        if ((p.freeMask & bitMask) != 0ull) {
            handle = {};
            return;
        }
        const bool wasFull = (p.freeMask == 0ull);
        p.freeMask |= bitMask;
        --p.usedCount;
        p.exactUnits -= handle.exactCount;
        ++m_freeSlotCount[p.classIdx];
        m_usedSlottedUnits -= p.slotSize;
        m_usedExactUnits -= handle.exactCount;
        --m_liveAllocations;

        if (p.usedCount == 0u) {
            if (!wasFull) {
                UnlinkPartial(p.classIdx, pageIdx);
            }
            m_freeSlotCount[p.classIdx] -= p.capacity;
            p = Page{};
            m_freePages.push_back(pageIdx);
        } else if (wasFull) {
            PushPartial(p.classIdx, pageIdx);
        }
        handle = {};
    }

    [[nodiscard]] std::string Validate() const {
        if (ActivePages() + static_cast<std::uint32_t>(m_freePages.size()) != m_pageCount) {
            return "compact pool: active + free page count mismatch";
        }
        std::vector<std::uint8_t> seen(m_pageCount, 0u);
        for (const std::uint32_t fp : m_freePages) {
            if (fp >= m_pageCount || seen[fp]) return "compact pool: invalid or duplicate free page";
            if (m_pages[fp].classIdx != kNoClass || m_pages[fp].usedCount != 0u) {
                return "compact pool: free page holds residual state";
            }
            seen[fp] = 1u;
        }
        std::array<std::uint32_t, kAllClasses.size() + 1u> freeSlots{};
        std::uint64_t sumSlotted = 0ull;
        std::uint64_t sumExact = 0ull;
        std::uint64_t sumLive = 0ull;
        for (std::uint32_t i = 0; i < m_pageCount; ++i) {
            const Page& p = m_pages[i];
            if (p.classIdx == kNoClass) {
                if (!seen[i]) return "compact pool: orphaned empty page";
                continue;
            }
            if (seen[i]) return "compact pool: active page appears in free list";
            if (p.classIdx >= m_classes.size() || p.slotSize != m_classes[p.classIdx]) {
                return "compact pool: page class metadata mismatch";
            }
            const std::uint32_t cap = m_pageUnits / p.slotSize;
            if (p.capacity != cap || cap == 0u || cap > 64u) {
                return "compact pool: page capacity mismatch";
            }
            const std::uint64_t validMask = (cap >= 64u) ? ~0ull : ((1ull << cap) - 1ull);
            if ((p.freeMask & ~validMask) != 0ull) {
                return "compact pool: page freeMask has out-of-range bits";
            }
            const auto freeCount = static_cast<std::uint32_t>(std::popcount(p.freeMask));
            if (freeCount + p.usedCount != p.capacity) {
                return "compact pool: page freeMask popcount + usedCount != capacity";
            }
            if (p.usedCount == 0u) {
                return "compact pool: active page has zero used slots";
            }
            if (p.exactUnits > static_cast<std::uint32_t>(p.usedCount) * p.slotSize) {
                return "compact pool: page exactUnits exceeds slotted units";
            }
            freeSlots[p.classIdx] += freeCount;
            sumSlotted += static_cast<std::uint64_t>(p.usedCount) * p.slotSize;
            sumExact += p.exactUnits;
            sumLive += p.usedCount;
            seen[i] = 2u;
        }
        std::vector<std::uint8_t> inPartial(m_pageCount, 0u);
        for (std::size_t cls = 0; cls < m_classes.size(); ++cls) {
            if (freeSlots[cls] != m_freeSlotCount[cls]) {
                return "compact pool: class free slot counter mismatch";
            }
            std::uint32_t prev = kNoPage;
            std::uint32_t cur = m_partialHead[cls];
            while (cur != kNoPage) {
                if (cur >= m_pageCount || inPartial[cur]) {
                    return "compact pool: corrupt or cyclic partial list";
                }
                const Page& p = m_pages[cur];
                if (p.classIdx != cls || p.prev != prev || p.freeMask == 0ull || p.usedCount == 0u) {
                    return "compact pool: invalid node in partial list";
                }
                inPartial[cur] = 1u;
                prev = cur;
                cur = p.next;
            }
        }
        for (std::uint32_t i = 0; i < m_pageCount; ++i) {
            const Page& p = m_pages[i];
            if (p.classIdx != kNoClass && p.freeMask != 0ull && !inPartial[i]) {
                return "compact pool: partial page missing from partial list";
            }
        }
        if (sumSlotted != m_usedSlottedUnits || sumExact != m_usedExactUnits || sumLive != m_liveAllocations) {
            return "compact pool: global used/exact units or live count mismatch";
        }
        return {};
    }

private:
    struct Page {
        std::uint8_t classIdx = kNoClass;
        std::uint8_t capacity = 0u;
        std::uint8_t usedCount = 0u;
        std::uint8_t pad = 0u;
        std::uint16_t slotSize = 0u;
        std::uint16_t pad2 = 0u;
        std::uint32_t exactUnits = 0u;
        std::uint64_t freeMask = 0ull;
        std::uint32_t prev = kNoPage;
        std::uint32_t next = kNoPage;
    };

    void PushPartial(std::uint32_t cls, std::uint32_t pageIdx) noexcept {
        Page& p = m_pages[pageIdx];
        const std::uint32_t head = m_partialHead[cls];
        p.prev = kNoPage;
        p.next = head;
        if (head != kNoPage) {
            m_pages[head].prev = pageIdx;
        }
        m_partialHead[cls] = pageIdx;
    }

    void UnlinkPartial(std::uint32_t cls, std::uint32_t pageIdx) noexcept {
        Page& p = m_pages[pageIdx];
        if (p.prev != kNoPage) {
            m_pages[p.prev].next = p.next;
        } else {
            m_partialHead[cls] = p.next;
        }
        if (p.next != kNoPage) {
            m_pages[p.next].prev = p.prev;
        }
        p.prev = kNoPage;
        p.next = kNoPage;
    }

    std::uint32_t m_pageUnits = 256u;
    std::uint32_t m_pageCount = 0u;
    std::uint32_t m_capacityUnits = 0u;
    std::vector<std::uint32_t> m_classes;
    std::vector<Page> m_pages;
    std::vector<std::uint32_t> m_freePages;
    std::array<std::uint32_t, kAllClasses.size() + 1u> m_partialHead{};
    std::array<std::uint32_t, kAllClasses.size() + 1u> m_freeSlotCount{};
    std::uint32_t m_usedSlottedUnits = 0u;
    std::uint32_t m_usedExactUnits = 0u;
    std::uint32_t m_liveAllocations = 0u;
};

} // namespace snan::viewer
