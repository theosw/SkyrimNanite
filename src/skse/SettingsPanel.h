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
    // Keep DirectInput modifier tracking aligned with window focus and async key state (clears stuck Alt after Alt-Tab).
    static void SyncModifiers(bool foreground, bool ctrl, bool shift, bool alt);
    static void Toggle();
    static Result Draw(ID3D11Device* device, ID3D11DeviceContext* context, ID3D11RenderTargetView* target, const View& view);
    // Passive non-interactive corner pill shown during background modded-worldspace cooking.
    static void DrawToast(ID3D11Device* device, ID3D11DeviceContext* context, ID3D11RenderTargetView* target, std::string_view message);
    static void Shutdown();
};
} // namespace snan::skse
