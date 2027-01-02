#pragma once
#include "Startup.h"
#include "RasterStatus.h"
#include "SeasonTracker.h"
#include <d3d11.h>
#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace snan::skse {
// Shared by the DirectInput sink, the panel and the asynchronous shortcut poll.
// Access under input.lock. Keep collecting key edges even when actions are blocked.
struct ShortcutCapture {
    static constexpr std::array keys{"MenuKey", "CompactMenuKey", "ToggleKey"};
    static constexpr std::array labels{"Open settings", "Alternate shortcut", "Toggle distance"};
    static constexpr std::array runtimeKeys{VK_F9, VK_F10, VK_F8, VK_F7, VK_F11, VK_F3, VK_F4, VK_F2, VK_F1};
    std::optional<std::size_t> slot;
    std::optional<Hotkey> candidate;
    const char* error{};
    bool drain{};

    // DirectInput sets bit 7 for E0-prefixed keys. Round-trip the physical
    // scan so that keypad aliases cannot bind a different key (e.g. Home).
    static unsigned ScanCode(int vk) {
        // Some Windows layouts return the non-extended keypad scan for
        // these navigation keys even with MAPVK_VK_TO_VSC_EX.
        if (vk == VK_HOME) return 0xC7;
        if (vk == VK_END) return 0xCF;
        if (vk == VK_INSERT) return 0xD2;
        const auto scan = ::MapVirtualKeyW(UINT(vk), MAPVK_VK_TO_VSC_EX);
        return (scan & 0xFF) | ((scan & 0xFF00) == 0xE000 ? 0x80u : 0u);
    }
    static int VirtualKey(unsigned scan) {
        if (scan == 0xC7) return VK_HOME;
        if (scan == 0xCF) return VK_END;
        if (scan == 0xD2) return VK_INSERT;
        if (scan == 0x1D || scan == 0x9D) return VK_CONTROL;
        if (scan == 0x2A || scan == 0x36) return VK_SHIFT;
        if (scan == 0x38 || scan == 0xB8) return VK_MENU;
        const auto code = (scan & 0x7Fu) | ((scan & 0x80u) ? 0xE000u : 0u);
        const int vk = int(::MapVirtualKeyW(code, MAPVK_VSC_TO_VK_EX));
        return vk && ScanCode(vk) == scan ? vk : 0;
    }
    void Cancel() {
        slot.reset();
        candidate.reset();
        error = nullptr;
    }
    void Start(std::size_t index) {
        Cancel();
        if (index < keys.size()) slot = index;
    }
    void Press(Hotkey key) {
        if (!slot) return;
        if (key.key == VK_ESCAPE) return Cancel();
        if (candidate || key.key == VK_CONTROL || key.key == VK_SHIFT || key.key == VK_MENU) return;
        candidate = key;
    }
    // A press can arrive between polls, including the press that just became the
    // new menu shortcut. Seed all held bits once under the new bindings.
    bool BlockActions() { return slot.has_value() || std::exchange(drain, false); }
    std::optional<Config::Change> Collect(const Config& config) {
        if (!slot || !candidate) return {};
        const auto key = *std::exchange(candidate, std::nullopt);
        const std::array bindings{config.menuKey, config.compactMenuKey, config.toggleKey};
        const bool chord = key.ctrl && key.shift;
        const bool legacy = !config.hotkeysRequireCtrlShift;
        const bool alphaNum = (key.key >= 'A' && key.key <= 'Z') || (key.key >= '0' && key.key <= '9');
        const bool anyMod = key.ctrl || key.shift || key.alt;
        if (!Hotkey::Supported(key.key)) {
            error = "Use a letter, digit, F1-F24, Home, End or Insert.";
        } else if (alphaNum && !anyMod) {
            error = "Add Ctrl, Shift or Alt for letter and number keys.";
        } else if ((key.alt && key.key == VK_F4) ||
                   (key.key == VK_F9 && legacy && !chord) ||
                   ((key.key == VK_F8 || key.key == VK_F10) && (legacy || chord)) ||
                   (chord && std::find(runtimeKeys.begin() + 3, runtimeKeys.end(), key.key) != runtimeKeys.end())) {
            error = "Reserved shortcut. Try another combination.";
        } else {
            for (std::size_t i = 0; i < bindings.size(); ++i)
                if (i != *slot && bindings[i] == key) {
                    error = "Already assigned. Try another combination.";
                    return {};
                }
            const auto name = keys[*slot];
            Cancel();
            drain = true;
            return Config::Change{"SkyrimNanite", name, key.Text()};
        }
        return {};
    }
};

// The player's settings window. It has an ImGui context of its own, takes the mouse and keyboard while it
// is open, and needs no other mod. Game thread only.
class SettingsPanel {
  public:
    using Change = Config::Change;
    // Drags affect the next frame. Only released values reach the player's INI.
    struct Preview {
        std::optional<float> grassBrightness, grassSaturation, treeBrightness, treeSaturation,
            objectBrightness, objectSaturation, treeSwayStrength, treeSwayDisableDistance,
            debugSplit, debugSplitFeatherPx;
    };
    struct CacheCleanRequest {
        std::vector<std::string> names;
        std::uint64_t snapshotToken{};
    };
    struct Result {
        std::vector<Change> changes;
        Preview preview;
        bool toggle{}, rebuild{}, keepBuild{}, reset{};
        bool cacheStorageOpen{};
        bool refreshCacheStorage{};
        std::optional<CacheCleanRequest> cleanStaleCache;
        std::optional<std::uint32_t> debugMode;
        std::optional<unsigned> seasonAction;
        void ToggleRebuild(bool queued) { keepBuild = queued; rebuild = !queued; }
        std::optional<autocook::Candidate> cookWorldNow;
        std::optional<autocook::Candidate> queueWorldNext;
    };
    struct View {
        const Config& settings;
        const Startup& startup;
        bool ready{};       // The distance is on the graphics card
        bool rebuildAsked{};
        bool noiseFound{};  // There is an evened out noise to switch
        bool groundShadows{}; // As the game was started
        std::string stale;  // The build does not match the loaded game
        RasterStatus raster;
        std::string fallback; // Why the distance stays with the game although a build is there
        std::string ngioWarning; // Non-empty when NGIO extended grass overlaps SkyrimNanite
        std::string flatWorldMapReason; // Non-empty when a Flat/Paper World Map mod was detected
        const autocook::Candidates* unbuiltWorlds{}; // Discovered outdoor worlds not yet cooked
        LiveWorldCooker::Status liveCook;
        SeasonPanel seasons;
        std::string_view seasonNotice;
        const autocook::CacheInventory* cacheStorage{};
        bool cacheStorageBusy{};
        bool cacheStorageCleaning{};
        std::string_view cacheCleanMessage;
    };
    struct LayoutMetrics {
        float uiScale{};
        float topY{};
        float panelWidth{};
        float maxWindowHeight{};
        float maxBodyHeight{};
    };
    static float ComputeMaxBodyHeight(float maxWindowHeight, float uiScale, float bodyTopY, float footerReserve) noexcept {
        return std::max(80.f * uiScale, maxWindowHeight - bodyTopY - footerReserve);
    }
    static LayoutMetrics ComputeLayoutMetrics(float displayHeight) noexcept {
        const float safeH = std::max(displayHeight, 480.f);
        const float scale = std::clamp(safeH / 1080.f, .8f, 3.f);
        const float topY = safeH * .06f;
        const float maxWindowH = safeH * .88f;
        // Baseline reserve for title bar, master toggle + short status note, tab bar, and pinned Undo/Close footer.
        // At draw time, Contents() recomputes the exact remaining space from ImGui::GetCursorPosY() and footer height.
        const float maxBodyH = std::max(160.f * scale, ComputeMaxBodyHeight(maxWindowH, scale, 160.f * scale, 80.f * scale));
        return {scale, topY, 520.f * scale, maxWindowH, maxBodyH};
    }
    // Once, before other mods read input. False if the game has no input devices yet.
    static bool ListenToInput();
    static bool Open();
    // Presses of these stay between the player and this mod. F9 alone would load the last quicksave.
    static void KeepKeys(const std::array<Hotkey, 3>& keys);
    // Tell the input sink that PollHotkeys just fired ownKeys[index], so late DirectInput button events stay swallowed.
    static void NoteKeyTriggered(std::size_t index);
    // Sync DirectInput modifiers and block actions during capture and its first poll after completion.
    static bool BlockShortcuts(bool foreground, bool ctrl, bool shift, bool alt);
    static void Toggle();
    static Result Draw(ID3D11Device* device, ID3D11DeviceContext* context, ID3D11RenderTargetView* target, const View& view);
    // Passive non-interactive corner pill shown during background modded-worldspace cooking.
    static void DrawToast(ID3D11Device* device, ID3D11DeviceContext* context, ID3D11RenderTargetView* target, std::string_view message);
    static void Shutdown();
};
} // namespace snan::skse
