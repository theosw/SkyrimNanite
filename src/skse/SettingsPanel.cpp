#include "PCH.h"
#include "SettingsPanel.h"
#include <imgui.h>
#include <imgui_impl_dx11.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <format>
#include <mutex>

namespace snan::skse {
namespace {
using Microsoft::WRL::ComPtr;

struct Press { int key; bool mouse, down; };
struct {
    std::mutex lock;
    std::vector<Press> presses;
    float x{}, y{}, wheel{};
} input;
std::atomic<bool> open{};
ImGuiContext* gui{};
ID3D11Device* guiDevice{};
std::chrono::steady_clock::time_point lastFrame{};
ImVec2 pointer{-1, -1};
float uiScale{};
autocook::Detail chosenDetail{};
bool highReset{}; // The driver reset while a High build was drawn
bool chosenAllWorlds{};
bool inheritedAllWorlds{};
bool chosenInGameCook{true};
bool chosenBitstream{};
bool chosenCompressedVramPool{};
bool readChoices{};
bool cachePreviewOpen{};
std::uint64_t cachePreviewToken{};
bool readExperimentalChoices{};
bool chosenGpuBvh{};
bool chosenCompactPool{};
int draftMinClusters{64};

ImGuiKey Translate(std::uint32_t scan) {
    switch (scan) {
    case 0x0F: return ImGuiKey_Tab;
    case 0x1C: return ImGuiKey_Enter;
    case 0x39: return ImGuiKey_Space;
    case 0xC8: return ImGuiKey_UpArrow;
    case 0xD0: return ImGuiKey_DownArrow;
    case 0xCB: return ImGuiKey_LeftArrow;
    case 0xCD: return ImGuiKey_RightArrow;
    default: return ImGuiKey_None;
    }
}

// The shortcuts, packed so that the input thread can read them at any time.
struct OwnKey {
    std::atomic<std::uint32_t> packed{};
    std::atomic<std::uint64_t> triggeredAtMs{};
    bool held{};
};
std::array<OwnKey, 3> ownKeys;
// Modifier state tracked directly from the synchronized DirectInput event stream so
// quick Ctrl+Shift+F9 taps never leak F9 Quick Load if modifiers lift before dispatch,
// while clearing cleanly on focus loss (Alt-Tab) and timing out stale bits.
HotkeyModifierTracker diMods;

std::uint32_t Pack(const Hotkey& h) {
    if (!h.key) return 0;
    const auto scan = ::MapVirtualKeyW(UINT(h.key), MAPVK_VK_TO_VSC_EX);
    // DirectInput marks the extended keys with the top bit.
    const auto code = (scan & 0xFF) | ((scan & 0xFF00) == 0xE000 ? 0x80u : 0u);
    return code | std::uint32_t(h.ctrl) << 8 | std::uint32_t(h.shift) << 9 | std::uint32_t(h.alt) << 10;
}
// From a press with the right modifiers until the key is up again.
bool IsOwnKey(const RE::ButtonEvent& button, std::uint64_t now) {
    for (auto& own : ownKeys) {
        const auto key = own.packed.load(std::memory_order_relaxed);
        if (!key || (key & 0xFF) != button.GetIDCode()) continue;
        const auto asyncDown = [](int vk) { return (::GetAsyncKeyState(vk) & 0x8000) != 0; };
        const bool ctrl = diMods.Ctrl(asyncDown(VK_CONTROL), now);
        const bool shift = diMods.Shift(asyncDown(VK_SHIFT), now);
        const bool alt = diMods.Alt(asyncDown(VK_MENU), now);
        const auto trig = own.triggeredAtMs.load(std::memory_order_relaxed);
        const bool recentTrigger = trig != 0 && now >= trig && (now - trig) <= HotkeyModifierTracker::kMaxStaleMs;
        if (button.IsDown())
            own.held = recentTrigger || (ctrl == bool(key & 0x100) && shift == bool(key & 0x200) && alt == bool(key & 0x400));
        if (own.held || recentTrigger) {
            if (button.IsUp()) own.held = false;
            return true;
        }
    }
    return false;
}

class Input final : public RE::BSTEventSink<RE::InputEvent*> {
  public:
    RE::BSEventNotifyControl ProcessEvent(RE::InputEvent* const* events, RE::BSTEventSource<RE::InputEvent*>*) override {
        // Other mods pass an empty list from memory that cannot be written to.
        if (!events || !*events) return RE::BSEventNotifyControl::kContinue;
        const bool shown = open.load(std::memory_order_relaxed);
        // The game still sees keys go up, or it would think that a key held while opening is held forever.
        auto** link = const_cast<RE::InputEvent**>(events);
        const std::scoped_lock guard(input.lock);
        const auto now = ::GetTickCount64();
        for (auto* event = *events; event;) {
            auto* next = event->next;
            bool keep = !shown;
            const auto* button = event->AsButtonEvent();
            if (button && event->GetDevice() == RE::INPUT_DEVICE::kKeyboard)
                diMods.Observe(button->GetIDCode(), !button->IsUp(), now);
            if (button && event->GetDevice() == RE::INPUT_DEVICE::kKeyboard && IsOwnKey(*button, now)) keep = false;
            else if (!shown) {
                // Nothing to do.
            } else if (button) {
                keep = button->IsUp();
                const auto id = button->GetIDCode();
                const bool changed = button->IsDown() || button->IsUp();
                if (event->GetDevice() == RE::INPUT_DEVICE::kMouse) {
                    using Key = RE::BSWin32MouseDevice::Key;
                    if (id == Key::kWheelUp && button->IsPressed()) input.wheel += 1;
                    else if (id == Key::kWheelDown && button->IsPressed()) input.wheel -= 1;
                    else if (id < 3 && changed) input.presses.push_back({int(id), true, button->IsPressed()});
                } else if (event->GetDevice() == RE::INPUT_DEVICE::kKeyboard && changed) {
                    if (id == 0x01) {
                        if (button->IsDown()) open.store(false);
                    } else if (const auto key = Translate(id); key != ImGuiKey_None)
                        input.presses.push_back({key, false, button->IsPressed()});
                }
            } else if (event->GetEventType() == RE::INPUT_EVENT_TYPE::kMouseMove) {
                const auto* move = static_cast<RE::MouseMoveEvent*>(event);
                input.x += float(move->mouseInputX);
                input.y += float(move->mouseInputY);
            }
            if (keep) {
                if (*link != event) *link = event;
                link = &event->next;
            }
            event = next;
        }
        if (*link) *link = nullptr;
        return RE::BSEventNotifyControl::kContinue;
    }
} listener;

void Style(float scale) {
    auto& style = ImGui::GetStyle();
    style = {};
    ImGui::StyleColorsDark();
    style.WindowRounding = 8;
    style.FrameRounding = style.GrabRounding = 4;
    style.WindowPadding = {18, 16};
    style.FramePadding = {10, 5};
    style.ItemSpacing = {10, 8};
    style.WindowBorderSize = 1;
    auto* c = style.Colors;
    c[ImGuiCol_WindowBg] = {.07f, .08f, .09f, .96f};
    c[ImGuiCol_TitleBg] = c[ImGuiCol_TitleBgActive] = {.10f, .12f, .14f, 1};
    c[ImGuiCol_Border] = {.28f, .32f, .36f, .8f};
    c[ImGuiCol_FrameBg] = {.16f, .19f, .22f, 1};
    c[ImGuiCol_FrameBgHovered] = c[ImGuiCol_FrameBgActive] = {.22f, .27f, .31f, 1};
    c[ImGuiCol_Button] = {.19f, .34f, .42f, 1};
    c[ImGuiCol_ButtonHovered] = {.24f, .43f, .53f, 1};
    c[ImGuiCol_ButtonActive] = {.16f, .29f, .36f, 1};
    c[ImGuiCol_CheckMark] = c[ImGuiCol_SliderGrab] = c[ImGuiCol_SliderGrabActive] = {.45f, .78f, .92f, 1};
    c[ImGuiCol_Header] = c[ImGuiCol_HeaderHovered] = c[ImGuiCol_HeaderActive] = {.19f, .34f, .42f, 1};
    c[ImGuiCol_Tab] = {.12f, .15f, .18f, 1};
    c[ImGuiCol_TabHovered] = {.24f, .43f, .53f, 1};
    c[ImGuiCol_TabActive] = {.19f, .34f, .42f, 1};
    c[ImGuiCol_TabUnfocused] = {.12f, .15f, .18f, 1};
    c[ImGuiCol_TabUnfocusedActive] = {.19f, .34f, .42f, 1};
    c[ImGuiCol_ScrollbarBg] = {.10f, .12f, .14f, .85f};
    c[ImGuiCol_ScrollbarGrab] = {.30f, .42f, .48f, 1};
    c[ImGuiCol_ScrollbarGrabHovered] = {.38f, .56f, .65f, 1};
    c[ImGuiCol_ScrollbarGrabActive] = {.45f, .78f, .92f, 1};
    c[ImGuiCol_TextDisabled] = {.62f, .66f, .70f, 1};
    style.TabRounding = 4;
    style.ScrollbarRounding = 4;
    style.ScrollbarSize = 14;
    style.ScaleAllSizes(scale);
    style.MouseCursorScale = scale;
}

bool Begin(ID3D11Device* device, ID3D11DeviceContext* context, float width, float height, bool interactive) {
    if (!gui) {
        IMGUI_CHECKVERSION();
        gui = ImGui::CreateContext();
        ImGui::SetCurrentContext(gui);
        auto& io = ImGui::GetIO();
        io.IniFilename = io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    }
    ImGui::SetCurrentContext(gui);
    auto& io = ImGui::GetIO();
    io.MouseDrawCursor = interactive;
    const float scale = std::clamp(height / 1080.f, .8f, 3.f);
    if (guiDevice != device || std::abs(scale - uiScale) > .01f) {
        if (guiDevice) ImGui_ImplDX11_Shutdown();
        guiDevice = nullptr;
        io.Fonts->Clear();
        wchar_t windows[MAX_PATH]{};
        ::GetWindowsDirectoryW(windows, MAX_PATH);
        const auto font = std::filesystem::path(windows) / L"Fonts" / L"segoeui.ttf";
        std::error_code ec;
        if (std::filesystem::is_regular_file(font, ec)) io.Fonts->AddFontFromFileTTF(font.string().c_str(), 19.f * scale);
        else {
            ImFontConfig config;
            config.SizePixels = 16.f * scale;
            io.Fonts->AddFontDefault(&config);
        }
        Style(uiScale = scale);
        if (!ImGui_ImplDX11_Init(device, context)) return false;
        guiDevice = device;
    }
    io.DisplaySize = {width, height};
    const auto now = std::chrono::steady_clock::now();
    io.DeltaTime = std::clamp(std::chrono::duration<float>(now - lastFrame).count(), .0001f, .1f);
    lastFrame = now;
    if (interactive) {
        if (pointer.x < 0) pointer = {width / 2, height / 2};
        const std::scoped_lock guard(input.lock);
        pointer.x = std::clamp(pointer.x + std::exchange(input.x, 0.f) * scale, 0.f, width - 1);
        pointer.y = std::clamp(pointer.y + std::exchange(input.y, 0.f) * scale, 0.f, height - 1);
        io.AddMousePosEvent(pointer.x, pointer.y);
        for (const auto& p : input.presses)
            if (p.mouse) io.AddMouseButtonEvent(p.key, p.down);
            else io.AddKeyEvent(ImGuiKey(p.key), p.down);
        input.presses.clear();
        if (const float wheel = std::exchange(input.wheel, 0.f)) io.AddMouseWheelEvent(0, wheel);
    }
    ImGui_ImplDX11_NewFrame();
    ImGui::NewFrame();
    return true;
}

const char* OnOff(bool on) { return on ? "true" : "false"; }
void Hint(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", text);
}
void Note(const std::string& text) {
    ImGui::PushTextWrapPos(0);
    ImGui::TextDisabled("%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void Contents(const SettingsPanel::View& v, SettingsPanel::Result& r, float maxWindowHeight) {
    const auto& s = v.settings;
    const auto toggle = [&](const char* label, bool on, const char* key, const char* hint) {
        if (ImGui::Checkbox(label, &on)) r.changes.push_back({"SkyrimNanite", key, OnOff(on)});
        Hint(hint);
    };
    const auto& style = ImGui::GetStyle();
    const float footerReserve = style.ItemSpacing.y * 3.f + ImGui::GetFrameHeight() + style.WindowPadding.y + 8.f * uiScale;
    const auto bodyHeightBudget = [&]() {
        return SettingsPanel::ComputeMaxBodyHeight(maxWindowHeight, uiScale, ImGui::GetCursorPosY(), footerReserve);
    };

    // Pinned top header: master toggle + status note remain visible across all tabs.
    bool enabled = s.enabled;
    if (ImGui::Checkbox("Draw the new distance", &enabled)) r.toggle = true;
    Hint("Switch back and forth to compare with the game's own distance. Lasts until you close the game.");
    if (const auto key = s.toggleKey.Text(); key != "none") {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", key.c_str());
    }
    Note(!enabled ? "Off. You see the game's own distance." :
         !v.fallback.empty() ? "You see the game's own distance. " + v.fallback :
         v.ready ? "On" : !v.stale.empty() ? "Waiting for a new build. You see the game's own distance." :
         "Shows as soon as you are outside in a world that was built.");

    ImGui::Spacing();
    bool buildTabActive = false;
    if (ImGui::BeginTabBar("##SkyrimNaniteTabs")) {
        if (ImGui::BeginTabItem("Picture")) {
            ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, {FLT_MAX, bodyHeightBudget()});
            if (ImGui::BeginChild("##TabPicture", {0.f, 0.f}, ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NavFlattened)) {
                if (const auto& seasons = v.seasons; !seasons.status.empty()) {
                    ImGui::SeparatorText("Seasons");
                    ImGui::TextWrapped("%s", seasons.status.c_str());
                    constexpr std::array labels{"Base", "Winter (win)", "Spring (spr)", "Summer (sum)", "Autumn (aut)", "Auto (SoS)"};
                    ImGui::SetNextItemWidth(ImGui::CalcTextSize("Summer (sum)     ").x + ImGui::GetFrameHeight());
                    if (ImGui::BeginCombo("Season", labels[seasons.choice])) {
                        for (unsigned item : std::array<unsigned, 6>{SeasonSession::Auto, SeasonTracker::Winter, SeasonTracker::Spring,
                                                                   SeasonTracker::Summer, SeasonTracker::Autumn, SeasonSession::Base}) {
                            if (!SeasonSession::Available(item, seasons.cached)) continue;
                            if (ImGui::Selectable(labels[item], seasons.choice == item)) r.seasonAction = item;
                            if (seasons.choice == item) ImGui::SetItemDefaultFocus();
                        }
                        ImGui::EndCombo();
                    }
                    Hint("Changes distant scenery only. Auto follows Seasons of Skyrim.");
                    if (seasons.choice != SeasonSession::Auto) {
                        ImGui::SameLine();
                        ImGui::TextDisabled("(this session only)");
                    } else if (seasons.canApply) {
                        ImGui::SameLine();
                        if (ImGui::Button("Apply calendar now")) r.seasonAction = SeasonSession::Apply;
                        Hint("Update distant scenery now. Nearby objects still follow Seasons of Skyrim.");
                    }
                    if (const auto warnings = v.startup.SeasonWarnings(v.seasonNotice); !warnings.empty()) {
                        ImGui::PushStyleColor(ImGuiCol_Text, {1.f, .82f, .35f, 1.f});
                        ImGui::TextWrapped("%s", warnings.c_str());
                        ImGui::PopStyleColor();
                        if (v.startup.automatic && SeasonPanel::NeedsRebuild(v.seasonNotice, !v.startup.winterRestartNotice.empty())) {
                            ImGui::PushID("Seasons");
                            if (ImGui::Button(v.rebuildAsked ? "Keep the current build" : "Rebuild at next launch"))
                                r.ToggleRebuild(v.rebuildAsked);
                            ImGui::PopID();
                        }
                    }
                }
                toggle("Distant grass", s.enableDistantGrass, "EnableDistantGrass", "Grass beyond the game's own. Turning it on may need a loading screen.");
                if (s.enableDistantGrass) {
                    static float distance{};
                    if (!ImGui::IsAnyItemActive()) distance = s.grassMaxDistance / 4096.f;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Grass distance  ").x);
                    ImGui::SliderFloat("Grass distance", &distance, 4.f, 24.f, "%.0f cells", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "GrassMaxDistance", std::format("{:.0f}", distance * 4096.f)});
                    Hint("Shorter is faster.");

                    float brightness = s.grassBrightness;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Grass brightness  ").x);
                    ImGui::SliderFloat("Grass brightness", &brightness, 0.25f, 2.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.grassBrightness = brightness;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "GrassBrightness", std::format("{:.2f}", brightness)});
                    Hint("Match distant grass brightness to your ENB, Community Shaders, or grass mods.");

                    float grassSat = s.grassSaturation;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Grass saturation  ").x);
                    ImGui::SliderFloat("Grass saturation", &grassSat, 0.f, 2.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.grassSaturation = grassSat;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "GrassSaturation", std::format("{:.2f}", grassSat)});
                    Hint("Adjust distant grass color saturation live (0.00x grayscale to 2.00x vivid, 1.00x default).");
                    if (s.nativeGrassLimit > 0.f)
                        ImGui::TextDisabled(s.autoNativeGrassLimit ? "Native grass range up to %.0f units (auto)" :
                                                                    "Native grass limit %.0f units", s.nativeGrassLimit);
                    else
                        ImGui::TextDisabled("Loaded cells left to Skyrim%s", s.autoNativeGrassLimit ? " (auto)" : "");
                    Hint("Auto follows the game's grass fade and each plant's alpha test.\n"
                         "Set NativeGrassLimit in SkyrimNanite_Custom.ini to override it.");
                    if (!v.ngioWarning.empty()) {
                        ImGui::PushStyleColor(ImGuiCol_Text, {1.f, .82f, .35f, 1.f});
                        ImGui::PushTextWrapPos(0);
                        ImGui::TextUnformatted(v.ngioWarning.c_str());
                        ImGui::PopTextWrapPos();
                        ImGui::PopStyleColor();
                    }
                }
                toggle("Distant fires and waterfalls", s.enableDistantFx, "EnableDistantFX", "Fires, smoke and waterfalls on distant buildings and cliffs.");
                toggle("3D World Map", s.worldMap, "WorldMap",
                       "Draw 3D cities, rocks, and trees on the 3D World Map using the loaded exterior world.\n"
                       "Auto-skips Paper/FWMF maps, never affects the Local Map, and keeps the game's map when opened indoors.");
                if (!v.flatWorldMapReason.empty()) {
                    Note(s.worldMap
                             ? std::format("Paper/flat map detected ({}), manually overridden on", v.flatWorldMapReason)
                             : std::format("Auto-skipped: paper/flat map detected ({})", v.flatWorldMapReason));
                }
                toggle("Distant tree sway", s.treeSway, "TreeSway", "Sway distant 3D trees with Skyrim's live weather wind.");
                if (s.treeSway) {
                    float sway = s.treeSwayStrength;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Tree sway strength  ").x);
                    ImGui::SliderFloat("Tree sway strength", &sway, 0.1f, 3.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.treeSwayStrength = sway;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "TreeSwayStrength", std::format("{:.2f}", sway)});
                    Hint("Scale how much distant 3D trees bend and flutter in the wind.");

                    float swayDisable = s.treeSwayDisableDistance;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Sway disable distance  ").x);
                    const char* swayDistFmt = swayDisable <= 0.f ? "Off (0)" : "%.0f u";
                    ImGui::SliderFloat("Sway disable distance", &swayDisable, 0.f, 80000.f, swayDistFmt, ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.treeSwayDisableDistance = swayDisable;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "TreeSwayDisableDistance", std::format("{:.0f}", swayDisable)});
                    Hint("Smoothly fade distant 3D Nanite tree wind sway to 100% static past this distance (0 = off; sway ends at 80000 u).");
                }
                {
                    float treeBright = s.treeBrightness;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Tree brightness  ").x);
                    ImGui::SliderFloat("Tree brightness", &treeBright, 0.25f, 2.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.treeBrightness = treeBright;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "TreeBrightness", std::format("{:.2f}", treeBright)});
                    Hint("Match distant 3D tree foliage brightness to your ENB, Community Shaders, or tree mods.");

                    float treeSat = s.treeSaturation;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Tree saturation  ").x);
                    ImGui::SliderFloat("Tree saturation", &treeSat, 0.f, 2.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.treeSaturation = treeSat;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "TreeSaturation", std::format("{:.2f}", treeSat)});
                    Hint("Adjust distant 3D tree foliage saturation live (0.00x grayscale to 2.00x vivid, 1.00x default).");

                    float objectBright = s.objectBrightness;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Object brightness  ").x);
                    ImGui::SliderFloat("Object brightness", &objectBright, 0.25f, 2.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.objectBrightness = objectBright;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "ObjectBrightness", std::format("{:.2f}", objectBright)});
                    Hint("Match distant non-foliage object brightness (rocks, cliffs, buildings) to your ENB or Community Shaders preset. Leaves terrain, trees, grass, active cells and lights unchanged.");

                    float objectSat = s.objectSaturation;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Object saturation  ").x);
                    ImGui::SliderFloat("Object saturation", &objectSat, 0.f, 2.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.objectSaturation = objectSat;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "ObjectSaturation", std::format("{:.2f}", objectSat)});
                    Hint("Adjust distant non-foliage object color saturation live (0.00x grayscale to 2.00x vivid, 1.00x default).");
                    if (s.objectBrightness != 1.f || s.objectSaturation != 1.f) {
                        if (ImGui::SmallButton("Reset object color##ObjectColor")) {
                            r.changes.push_back({"SkyrimNanite", "ObjectBrightness", "1.00"});
                            r.changes.push_back({"SkyrimNanite", "ObjectSaturation", "1.00"});
                        }
                        Hint("Restore ObjectBrightness and ObjectSaturation to neutral 1.00x.");
                    }
                }
                if (v.startup.environment.communityShaders && !v.startup.environment.enb)
                    toggle("CS Snow Cover", s.csSnowCover, "CSSnowCover",
                           "Apply Community Shaders Snow Cover accumulation, altitude snowline, and foliage tint to distant surfaces.");
                if (v.noiseFound) toggle("Even distant ground", s.evenGroundNoise, "EvenGroundNoise",
                    "Evens out dark ground noise when distant ground tiles are darker than near cells. Turn off or Rebuild if distant ground looks too bright.");
                if (v.startup.environment.enb) {
                    toggle("Light like ENB", s.enbLighting, "ENBLighting", "Follows the light and fog of your ENB preset.");
                    toggle("ENB shadows and ambient occlusion", s.enbShading, "ENBShading", "Gives distant objects the shading that ENB gives nearby ones.");
                    toggle("Shadows on distant ground", s.groundShadows, "GroundShadows",
                           "Distant trees and buildings also shade the ground. Turning it on needs a restart.");
                    if (s.groundShadows && !v.groundShadows) Note("Shadows on distant ground start with the next launch.");
                }
            }
            ImGui::EndChild();
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Build & Cache")) {
            buildTabActive = true;
            ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, {FLT_MAX, bodyHeightBudget()});
            if (ImGui::BeginChild("##TabBuild", {0.f, 0.f}, ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NavFlattened)) {
                ImGui::PushTextWrapPos(0);
                ImGui::TextUnformatted(v.startup.status.c_str());
                ImGui::PopTextWrapPos();
                if (!v.stale.empty()) Note("It does not match the loaded game: " + v.stale);
                if (v.startup.automatic) {
                    if (v.startup.build) {
                        const auto& b = *v.startup.build;
                        Note(std::format("{} detail, took {} min {} s", b.detail == autocook::Detail::High ? "High" : "Balanced", b.seconds / 60, b.seconds % 60));
                        if (b.failedMeshes)
                            Note(std::format("{} models with {} placements are missing from your mods and were left out", b.failedMeshes, b.failedPlacements));
                    }
                    auto safeUtf8 = [](const std::filesystem::path& p) -> std::string {
                        try { return autocook::Utf8(p); } catch (...) { return "<invalid path>"; }
                    };
                    Note("Saved in " + safeUtf8(v.startup.profile));
                    const char* names[]{"Automatic", "High", "Balanced"};
                    if (!readChoices) {
                        const auto cs = autocook::Settings::Load(v.startup.ini, v.startup.own);
                        chosenDetail = cs.detail;
                        chosenAllWorlds = cs.allWorlds;
                        inheritedAllWorlds = autocook::Settings::Load(v.startup.ini, {}).allWorlds;
                        chosenInGameCook = cs.inGameCook;
                        const auto hang = autocook::LoadGpuHang(v.startup.profile);
                        highReset = hang && hang->detail == autocook::Detail::High && autocook::IsDriverReset(hang->reason);
                        readChoices = true;
                    }
                    int detail = int(chosenDetail);
                    ImGui::SetNextItemWidth(ImGui::CalcTextSize("Automatic").x * 2.2f);
                    if (ImGui::Combo("Detail", &detail, names, 3)) {
                        chosenDetail = autocook::Detail(detail);
                        r.changes.push_back({"Cache", "Detail", autocook::Name(chosenDetail)});
                    }
                    Hint("High keeps full textures and all grass, for cards with 10 GB or more. Balanced needs less video memory.\n"
                         "Automatic looks at your card. A change is built at the next launch.");
                    if (highReset && chosenDetail == autocook::Detail::Auto)
                        Note("The graphics driver reset while High detail was drawn, so Automatic builds Balanced. Choose High to try it again.");
                    if (ImGui::Checkbox("Build all modded worldspaces", &chosenAllWorlds))
                        r.changes.push_back({"Cache", "Worlds", chosenAllWorlds ? "all" : (inheritedAllWorlds ? "auto" : "")});
                    Hint("Cook every eligible outdoor modded worldspace in your load order on the next launch (sets Worlds=all).\n"
                         "Off restores your INI default (Worlds=auto or any custom Worlds= list in SkyrimNanite_Custom.ini).");
                    if (ImGui::Checkbox("Build visited worlds in background", &chosenInGameCook))
                        r.changes.push_back({"Cache", "AutoCookInGame", OnOff(chosenInGameCook)});
                    Hint("When entering an unbuilt modded worldspace, cook it quietly in the background (CPU-only atlas, 0 VRAM)\n"
                         "and load it live once finished. Requires 6 GB free RAM; otherwise falls back to next launch.");
                    if (v.liveCook.running) {
                        Note(std::format("Building {}: {}", v.liveCook.worldName, v.liveCook.step));
                        ImGui::ProgressBar(float(v.liveCook.percent) / 100.f, {-1.f, 0.f});
                    }
                    if (v.unbuiltWorlds && !v.unbuiltWorlds->empty()) {
                        const auto header = std::format("Modded worldspaces ({} unbuilt)###UnbuiltWorlds", v.unbuiltWorlds->size());
                        if (ImGui::CollapsingHeader(header.c_str())) {
                            ImGui::BeginChild("UnbuiltWorldsList", {0.f, std::min(180.f * uiScale, float(v.unbuiltWorlds->size()) * 32.f * uiScale + 12.f)}, ImGuiChildFlags_Border, ImGuiWindowFlags_NavFlattened);
                            for (std::size_t i = 0; i < v.unbuiltWorlds->size(); ++i) {
                                const auto& w = (*v.unbuiltWorlds)[i];
                                ImGui::PushID(int(i));
                                ImGui::BeginDisabled(v.liveCook.running || v.cacheStorageCleaning);
                                if (ImGui::SmallButton("Build now")) r.cookWorldNow = w;
                                ImGui::EndDisabled();
                                Hint("Cook this worldspace in the background right now (no restart needed).");
                                ImGui::SameLine();
                                if (ImGui::SmallButton("Next launch")) r.queueWorldNext = w;
                                Hint("Queue this worldspace to build automatically on your next Skyrim launch.");
                                ImGui::SameLine();
                                ImGui::Text("%s", w.editor.c_str());
                                ImGui::SameLine();
                                ImGui::TextDisabled("(%s)", w.owner.c_str());
                                ImGui::PopID();
                            }
                            ImGui::EndChild();
                        }
                    }
                    if (v.rebuildAsked) Note("A new build starts with the next launch.");
                    if (ImGui::Button(v.rebuildAsked ? "Keep the current build" : "Rebuild at the next launch"))
                        r.ToggleRebuild(v.rebuildAsked);

                    if (!v.startup.profile.empty()) {
                        ImGui::Spacing();
                        if (v.cacheStorage && cachePreviewOpen && cachePreviewToken != v.cacheStorage->snapshotToken) {
                            cachePreviewOpen = false;
                            cachePreviewToken = 0;
                        }
                        if (v.cacheStorageBusy || v.cacheStorageCleaning) {
                            cachePreviewOpen = false;
                            cachePreviewToken = 0;
                        }
                        if (ImGui::CollapsingHeader("Cache storage")) {
                            r.cacheStorageOpen = true;
                            if (!v.cacheStorage) {
                                if (v.cacheStorageCleaning) {
                                    Note("Removing old builds...");
                                } else if (v.cacheStorageBusy) {
                                    Note("Scanning cache storage...");
                                } else {
                                    Note("Cache storage inventory unavailable.");
                                    if (ImGui::SmallButton("Refresh##CacheStorageRetry"))
                                        r.refreshCacheStorage = true;
                                }
                                if (!v.cacheCleanMessage.empty())
                                    Note(std::string(v.cacheCleanMessage));
                            } else {
                                const auto& inv = *v.cacheStorage;
                                if (!inv.profileId.empty())
                                    Note("Active profile: " + inv.profileId);
                                Note("Cache path: " + safeUtf8(inv.profilePath));
                                if (!inv.activeBuildName.empty())
                                    Note(std::format("Active build: {} ({})", inv.activeBuildName, autocook::FormatByteSize(inv.activeBuildBytes)));
                                else
                                    Note("Active build: none");
                                Note(std::format("Cache storage: {}   |   Free disk: {}",
                                                 autocook::FormatByteSize(inv.totalProfileBytes),
                                                 autocook::FormatByteSize(inv.freeDiskBytes)));
                                Note("Estimated build space: " + inv.estimate.summary);
                                if (inv.staleNames.empty()) {
                                    Note("Old builds: none (0 B reclaimable)");
                                } else {
                                    Note(std::format("Old builds: {} stale (up to {} reclaimable; shared files may be hard-linked)",
                                                     inv.staleNames.size(), autocook::FormatByteSize(inv.reclaimableBytes)));
                                }
                                if (inv.pendingBuilds > 0 || inv.unknownEntries > 0) {
                                    Note(std::format("Preserved automatically: {} pending, {} non-cache item{}",
                                                     inv.pendingBuilds, inv.unknownEntries, inv.unknownEntries == 1 ? "" : "s"));
                                }
                                if (v.cacheStorageCleaning) {
                                    Note("Removing old builds in background...");
                                } else if (v.cacheStorageBusy) {
                                    Note("Refreshing cache storage...");
                                } else if (!inv.unsafeReason.empty()) {
                                    ImGui::PushStyleColor(ImGuiCol_Text, {1.f, .82f, .35f, 1.f});
                                    ImGui::TextWrapped("%s", inv.unsafeReason.c_str());
                                    ImGui::PopStyleColor();
                                } else if (inv.cookActive || v.liveCook.running) {
                                    Note("A cache build is running; cleanup is disabled until it finishes.");
                                }
                                const bool busy = v.cacheStorageBusy || v.cacheStorageCleaning;
                                const bool canClean = !busy && !inv.staleNames.empty() && !inv.cookActive && !v.liveCook.running &&
                                                      !inv.hasUnsafePath && !inv.sharedProfile && inv.unsafeReason.empty();
                                ImGui::BeginDisabled(busy);
                                if (ImGui::SmallButton("Refresh##CacheStorage")) {
                                    cachePreviewOpen = false;
                                    cachePreviewToken = 0;
                                    r.refreshCacheStorage = true;
                                }
                                ImGui::EndDisabled();
                                Hint("Re-scan this profile's cache folder and free disk space in the background.");
                                ImGui::SameLine();
                                ImGui::BeginDisabled(!canClean);
                                if (ImGui::SmallButton(cachePreviewOpen ? "Hide cleanup preview" : "Preview old build cleanup...")) {
                                    cachePreviewOpen = !cachePreviewOpen;
                                    cachePreviewToken = cachePreviewOpen ? inv.snapshotToken : 0;
                                }
                                ImGui::EndDisabled();
                                Hint("Review demonstrably stale old builds owned by this profile before confirming deletion.");

                                if (cachePreviewOpen && canClean) {
                                    ImGui::BeginChild("CacheCleanPreview", {0.f, std::min(150.f * uiScale, float(inv.staleNames.size() + 3) * 26.f * uiScale + 16.f)}, ImGuiChildFlags_Border, ImGuiWindowFlags_NavFlattened);
                                    ImGui::TextWrapped("Builds to remove (%zu, up to %s total):", inv.staleNames.size(),
                                                       autocook::FormatByteSize(inv.reclaimableBytes).c_str());
                                    for (const auto& b : inv.builds) {
                                        if (!b.stale) continue;
                                        ImGui::BulletText("%s (up to %s)", b.name.c_str(), autocook::FormatByteSize(b.bytes).c_str());
                                    }
                                    Note(std::format("Preserves active build ({}), pending builds, unknown items, and other profiles.",
                                                     inv.activeBuildName.empty() ? "none" : inv.activeBuildName));
                                    ImGui::EndChild();

                                    ImGui::PushStyleColor(ImGuiCol_Button, {.62f, .20f, .18f, 1.f});
                                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, {.75f, .26f, .22f, 1.f});
                                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, {.50f, .15f, .14f, 1.f});
                                    if (ImGui::Button("Confirm delete old builds")) {
                                        r.cleanStaleCache = SettingsPanel::CacheCleanRequest{inv.staleNames, inv.snapshotToken};
                                        cachePreviewOpen = false;
                                        cachePreviewToken = 0;
                                    }
                                    ImGui::PopStyleColor(3);
                                    ImGui::SameLine();
                                    if (ImGui::Button("Cancel##CacheClean")) {
                                        cachePreviewOpen = false;
                                        cachePreviewToken = 0;
                                    }
                                }
                                if (!v.cacheCleanMessage.empty())
                                    Note(std::string(v.cacheCleanMessage));
                            }
                        }
                    }
                }
            }
            ImGui::EndChild();
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Experimental")) {
            ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, {FLT_MAX, bodyHeightBudget()});
            if (ImGui::BeginChild("##TabExperimental", {0.f, 0.f}, ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NavFlattened)) {
                ImGui::SeparatorText("Experimental (opt-in)");
                Note("Off by default. Enable to test upcoming performance and visibility features.");
                if (!readExperimentalChoices) {
                    if (const auto saved = Config::Load(v.startup.ini, v.startup.own, v.startup.environment)) {
                        chosenGpuBvh = saved->gpuBvhCull;
                        chosenCompactPool = saved->compactStreamingPool;
                        draftMinClusters = static_cast<int>(std::clamp(saved->gpuBvhMinClusters, 0u, 4096u));
                        chosenBitstream = saved->naniteBitstreamCompression;
                        chosenCompressedVramPool = saved->compressedVramPool;
                    } else {
                        chosenGpuBvh = s.gpuBvhCull;
                        chosenCompactPool = s.compactStreamingPool;
                        draftMinClusters = static_cast<int>(std::clamp(s.gpuBvhMinClusters, 0u, 4096u));
                        chosenBitstream = s.naniteBitstreamCompression;
                        chosenCompressedVramPool = s.compressedVramPool;
                    }
                    readExperimentalChoices = true;
                }
                if (ImGui::Checkbox("GPU BVH culling (restart to enable)", &chosenGpuBvh))
                    r.changes.push_back({"SkyrimNanite", "GpuBvhCull", OnOff(chosenGpuBvh)});
                Hint("Hierarchical GPU BVH culling for large multi-cluster assets. Restart required to enable; threshold can be raised live.");
                if (chosenGpuBvh && !s.gpuBvhCull)
                    Note("GPU BVH culling will enable at the next launch (uncheck to cancel).");
                ImGui::Indent();
                ImGui::BeginDisabled(!chosenGpuBvh);
                ImGui::SetNextItemWidth(ImGui::CalcTextSize("4096 clusters  ").x * 1.8f);
                ImGui::SliderInt("BVH min clusters", &draftMinClusters, 0, 4096, "%d clusters",
                                 ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::IsItemDeactivatedAfterEdit())
                    r.changes.push_back({"SkyrimNanite", "GpuBvhMinClusters", std::to_string(draftMinClusters)});
                Hint("Assets with fewer clusters stay on the zero-overhead flat group cull path (default 64; 0 forces BVH on all assets; 0..4096).");
                if (chosenGpuBvh && s.gpuBvhCull && static_cast<std::uint32_t>(draftMinClusters) < s.gpuBvhMinClusters)
                    Note("Lowering BVH min clusters below the startup threshold takes effect at the next launch.");
                ImGui::EndDisabled();
                ImGui::Unindent();
                if (ImGui::Checkbox("Compact geometry streaming pool (restart)", &chosenCompactPool))
                    r.changes.push_back({"SkyrimNanite", "CompactStreamingPool", OnOff(chosenCompactPool)});
                Hint("Variable-size segregated slab allocator for streamed geometry clusters (reduces pool waste vs fixed worst-case slots). Restart required.");
                if (chosenCompactPool != s.compactStreamingPool)
                    Note(chosenCompactPool ? "Compact streaming pool will enable at the next launch (uncheck to cancel)."
                                           : "Compact streaming pool will disable at the next launch (re-check to cancel).");
                toggle("Active-cell static whitelist", s.activeCellWhitelist, "ActiveCellWhitelist",
                       "Replace eligible rocks, cliffs and buildings in nearby cells. The player cell is excluded by default.");
                ImGui::Indent();
                ImGui::BeginDisabled(!s.activeCellWhitelist);
                toggle("Early pre-batch suppression", s.activeCellEarlySuppress, "ActiveCellEarlySuppress",
                       "Skip whitelisted static-opaque shapes before BSBatchRenderer pass sorting on the main world camera (shadows/reflections stay native).");
                toggle("Near-range cascade shadows (MinRing=0)", s.activeCellNearShadows, "ActiveCellNearShadows",
                       "Sample Skyrim's live directional shadow cascades on near-range whitelisted surfaces and cap foreground ENB composite cost.");
                ImGui::EndDisabled();
                ImGui::Unindent();
                toggle("Tight city exterior footprint", s.tightCityExteriorFootprint, "TightCityExteriorFootprint",
                       "Skip empty runtime placeholder cells outside a walled city's authored footprint so outskirts overhauls stay visible closer to the walls. Keeps cells with authored content, land, or navmesh; never changes Markarth.");
                if (ImGui::Checkbox("Bitstream cluster compression (restart)", &chosenBitstream))
                    r.changes.push_back({"SkyrimNanite", "NaniteBitstreamCompression", OnOff(chosenBitstream)});
                Hint("Opt-in variable-bit-rate cluster bitstream compression + SM5.0 GPU compute transcode-on-stream into CompactStreamingPool.\n"
                     "Cuts PCIe streaming upload bandwidth (~2.6x) and in-memory CPU backing (DiskBackedStreaming=false) while leaving .snan v1 files unchanged. Restart required.");
                if (chosenBitstream != s.naniteBitstreamCompression)
                    Note(chosenBitstream ? "Saved for next launch (activates GPU bitstream transcode on restart)."
                                         : "Will disable on next launch.");
                if (ImGui::Checkbox("2-tier compressed VRAM pool (restart)", &chosenCompressedVramPool))
                    r.changes.push_back({"SkyrimNanite", "CompressedVramPool", OnOff(chosenCompressedVramPool)});
                Hint("Opt-in 2-tier compressed GPU VRAM pool storing both pinned roots and resident pages compressed in VRAM, decoding active clusters into DecodedCacheMB.\n"
                     "Allocates 0 B extra VRAM when off. Restart required.");
                if (chosenCompressedVramPool != s.compressedVramPool)
                    Note(chosenCompressedVramPool ? "Saved for next launch (activates 2-tier compressed VRAM pool on restart)."
                                                  : "Will disable on next launch.");
                toggle("Nanite Shadow LOD", s.naniteShadowLod, "NaniteShadowLod",
                       "Choose shadow detail for distant sunlight and batched shadows based on projected size (requires Community Shaders DistantSunShadows for distant sunlight).");
                toggle("Batch directional shadows", s.enableShadowCascadeBatching, "EnableShadowCascadeBatching",
                       "Batch static sun shadows. The options below only apply to batched directional sun shadows.");
                ImGui::Indent();
                ImGui::BeginDisabled(!s.enableShadowCascadeBatching);
                toggle("Multi-view single-pass shadow cull", s.multiViewCull, "MultiViewCull",
                       "Cull non-ENB directional shadow cascades in one GPU compute pass (atlas sub-quadrants or Texture2DArray slices; ENB stays on per-cascade DAG).");
                toggle("VSM-Lite shadow page cache", s.naniteVsmPageCache, "NaniteVsmPageCache",
                       "Reuse unchanged regions of the static shadow map (supports up to 2048 px cascades; ~20 MiB VRAM at 1024 px, ~80 MiB at 2048 px; larger maps fall back to Cluster-DAG).");
                toggle("Software raster for tiny shadow triangles", s.naniteShadowSwRaster, "NaniteShadowSwRaster",
                       "Use a GPU compute shader to draw small opaque shadow triangles (requires <= 1024 px cascade quadrants).");
                ImGui::EndDisabled();
                ImGui::Unindent();

                ImGui::SeparatorText("Rasterizer & Debug");
                toggle("SoftwareRaster", s.softwareRaster, "SoftwareRaster",
                       "Experimental. Draw small opaque clusters in compute. Large objects and foliage stay on hardware.");
                ImGui::Indent();
                ImGui::BeginDisabled(!s.softwareRaster);
                toggle("SoftwareRasterMasked (foliage cutouts)", s.softwareRasterMasked, "SoftwareRasterMasked",
                       "Experimental. Also route small alpha-tested foliage clusters through software rasterization.");
                ImGui::EndDisabled();
                ImGui::Unindent();
                using Mode = RasterStatus::Mode;
                if (!enabled || !v.ready || !v.fallback.empty()) ImGui::TextDisabled("Inactive");
                else if (v.raster.mode == Mode::Waiting) ImGui::TextDisabled("Waiting for main view");
                else if (v.raster.mode == Mode::Hardware) ImGui::TextUnformatted("HW");
                else if (v.raster.mode == Mode::Coverage)
                    ImGui::Text("Hybrid (Coverage)   SW %u   HW %u", v.raster.software, v.raster.hardware);
                else ImGui::Text("Hybrid (%s)   SW %u   HW %u", v.raster.mode == Mode::Nvapi ? "NVAPI 64-bit" : "SM5",
                                 v.raster.software, v.raster.hardware);
                Hint("Triangles in the last completed main view. Excludes grass and terrain.");
                static constexpr const char* views[]{"Lit", "Clusters", "LOD level", "Normals", "Overdraw", "Wireframe",
                                                     "Heatmap (SW/HW)", "Triangles"};
                static_assert(std::size(views) == Config::debugModeCount);
                int mode = int(s.debugMode);
                ImGui::SetNextItemWidth(ImGui::CalcTextSize("Heatmap (SW/HW)").x + ImGui::GetFrameHeight() * 2);
                if (ImGui::Combo("Debug view", &mode, views, int(std::size(views)))) r.debugMode = unsigned(mode);
                Hint("Session only. Heatmap shows software in orange and hardware in blue. LOD, normals, overdraw and wireframe use hardware.");
                if (mode != 0) {
                    ImGui::BeginDisabled(s.debugSplitSweep);
                    float percent = 100.f * s.debugSplit;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Split wipe  ").x);
                    ImGui::SliderFloat("Split wipe", &percent, 0.f, 100.f, "%.1f%%", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.debugSplit = percent / 100.f;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "DebugSplit", std::format("{:.3f}", percent / 100.f)});
                    Hint("0% shows the full debug view. Drag right to reveal Lit on the left. 100% is fully Lit.");
                    ImGui::EndDisabled();

                    float feather = s.debugSplitFeatherPx;
                    ImGui::SetNextItemWidth(-ImGui::CalcTextSize("Soft fade  ").x);
                    ImGui::SliderFloat("Soft fade", &feather, 0.f, 300.f, "%.0f px", ImGuiSliderFlags_AlwaysClamp);
                    if (ImGui::IsItemActive()) r.preview.debugSplitFeatherPx = feather;
                    if (ImGui::IsItemDeactivatedAfterEdit())
                        r.changes.push_back({"SkyrimNanite", "DebugSplitFeatherPx", std::format("{:.0f}", feather)});
                    Hint("0 px draws a crisp divider. Increase the width for a softer blend.");
                    toggle("Auto-sweep", s.debugSplitSweep, "DebugSplitSweep", "Sweep left and right every seven seconds.");
                }
            }
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    if (!buildTabActive) {
        cachePreviewOpen = false;
        cachePreviewToken = 0;
    }

    // Pinned footer: always visible without scrolling across all tabs and UI scales.
    ImGui::Separator();
    if (ImGui::Button("Undo my changes")) {
        r.reset = true;
        readChoices = false;
        readExperimentalChoices = false;
        cachePreviewOpen = false;
        cachePreviewToken = 0;
    }
    Hint("Goes back to SkyrimNanite.ini, and to your SkyrimNanite_Custom.ini if you have one.");
    ImGui::SameLine();
    if (ImGui::Button("Close")) open.store(false);
    ImGui::SameLine();
    const auto keys = s.MenuKeys();
    ImGui::TextDisabled(keys.empty() ? "Esc" : "Esc or %s", keys.c_str());
}
} // namespace

bool SettingsPanel::ListenToInput() {
    auto* devices = RE::BSInputDeviceManager::GetSingleton();
    if (!devices) return false;
    devices->PrependEventSink<RE::InputEvent*>(&listener);
    return true;
}
void SettingsPanel::KeepKeys(const std::array<Hotkey, 3>& keys) {
    for (std::size_t i = 0; i < keys.size(); ++i) ownKeys[i].packed.store(Pack(keys[i]));
}
void SettingsPanel::NoteKeyTriggered(std::size_t index) {
    if (index < ownKeys.size()) ownKeys[index].triggeredAtMs.store(::GetTickCount64(), std::memory_order_relaxed);
}
void SettingsPanel::SyncModifiers(bool foreground, bool ctrl, bool shift, bool alt) {
    const std::scoped_lock guard(input.lock);
    diMods.Sync(foreground, ctrl, shift, alt, ::GetTickCount64());
}
bool SettingsPanel::Open() { return open.load(std::memory_order_relaxed); }
void SettingsPanel::Toggle() {
    const std::scoped_lock guard(input.lock);
    input.presses.clear();
    input.x = input.y = input.wheel = 0;
    pointer = {-1, -1};
    readChoices = false;
    readExperimentalChoices = false;
    cachePreviewOpen = false;
    cachePreviewToken = 0;
    open.store(!open.load());
}

SettingsPanel::Result SettingsPanel::Draw(ID3D11Device* device, ID3D11DeviceContext* context, ID3D11RenderTargetView* target, const View& view) {
    Result result;
    ComPtr<ID3D11Resource> resource;
    ComPtr<ID3D11Texture2D> texture;
    target->GetResource(&resource);
    if (!resource || FAILED(resource.As(&texture))) return result;
    D3D11_TEXTURE2D_DESC desc{};
    texture->GetDesc(&desc);
    if (!Begin(device, context, float(desc.Width), float(desc.Height), true)) {
        open.store(false);
        spdlog::warn("[Panel] The settings window is not available on this device");
        return result;
    }
    const auto layout = ComputeLayoutMetrics(float(desc.Height));
    // Anchor top-center (pivot.y = 0) so auto-resizing tab bodies grow downward inside
    // [topY, topY + maxWindowHeight] and never push the pinned Undo/Close footer off-screen.
    ImGui::SetNextWindowPos({float(desc.Width) * .5f, layout.topY}, ImGuiCond_Appearing, {.5f, 0.f});
    ImGui::SetNextWindowSizeConstraints({layout.panelWidth, 0}, {layout.panelWidth, layout.maxWindowHeight});
    if (ImGui::Begin("SkyrimNanite", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse))
        Contents(view, result, layout.maxWindowHeight);
    ImGui::End();
    ImGui::Render();
    context->OMSetRenderTargets(1, &target, nullptr);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    return result;
}

void SettingsPanel::DrawToast(ID3D11Device* device, ID3D11DeviceContext* context, ID3D11RenderTargetView* target, std::string_view message) {
    if (message.empty() || !device || !context || !target) return;
    ComPtr<ID3D11Resource> resource;
    ComPtr<ID3D11Texture2D> texture;
    target->GetResource(&resource);
    if (!resource || FAILED(resource.As(&texture))) return;
    D3D11_TEXTURE2D_DESC desc{};
    texture->GetDesc(&desc);
    if (!Begin(device, context, float(desc.Width), float(desc.Height), false)) return;
    ImGui::SetNextWindowPos({20.f * uiScale, 20.f * uiScale}, ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.78f);
    constexpr ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                       ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                       ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs;
    if (ImGui::Begin("##SkyrimNaniteToast", nullptr, flags))
        ImGui::TextUnformatted(message.data(), message.data() + message.size());
    ImGui::End();
    ImGui::Render();
    context->OMSetRenderTargets(1, &target, nullptr);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
}

void SettingsPanel::Shutdown() {
    open.store(false);
    readChoices = false;
    readExperimentalChoices = false;
    cachePreviewOpen = false;
    cachePreviewToken = 0;
    if (!gui) return;
    ImGui::SetCurrentContext(gui);
    if (guiDevice) ImGui_ImplDX11_Shutdown();
    guiDevice = nullptr;
    ImGui::DestroyContext(gui);
    gui = nullptr;
}
} // namespace snan::skse
