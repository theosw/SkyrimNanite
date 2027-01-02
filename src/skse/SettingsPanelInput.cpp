#include "PCH.h"
#include "SettingsPanel.h"
#include "SettingsPanelInput.h"
#include <imgui.h>

namespace snan::skse {
using panel_input::input;
using panel_input::open;

namespace {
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
    const auto code = ShortcutCapture::ScanCode(h.key);
    return code | std::uint32_t(h.ctrl) << 8 | std::uint32_t(h.shift) << 9 | std::uint32_t(h.alt) << 10;
}
Hotkey CapturedKey(std::uint32_t scan, std::uint64_t now) {
    const auto down = [](int vk) { return (::GetAsyncKeyState(vk) & 0x8000) != 0; };
    return {ShortcutCapture::VirtualKey(scan), diMods.Ctrl(down(VK_CONTROL), now),
            diMods.Shift(down(VK_SHIFT), now), diMods.Alt(down(VK_MENU), now)};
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
            const bool keyboard = button && event->GetDevice() == RE::INPUT_DEVICE::kKeyboard;
            if (keyboard) diMods.Observe(button->GetIDCode(), !button->IsUp(), now);
            if (keyboard && shown && input.capture.slot && button->IsDown()) {
                input.capture.Press(CapturedKey(button->GetIDCode(), now));
                keep = false;
            } else if (keyboard && IsOwnKey(*button, now)) keep = false;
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
} // namespace

bool SettingsPanel::ListenToInput() {
    auto* devices = RE::BSInputDeviceManager::GetSingleton();
    if (!devices) return false;
    devices->PrependEventSink<RE::InputEvent*>(&listener);
    return true;
}
void SettingsPanel::KeepKeys(const std::array<Hotkey, 3>& keys) {
    const std::scoped_lock guard(input.lock);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto packed = Pack(keys[i]);
        if (ownKeys[i].packed.exchange(packed) != packed) {
            ownKeys[i].held = false;
            ownKeys[i].triggeredAtMs.store(0);
        }
    }
}
void SettingsPanel::NoteKeyTriggered(std::size_t index) {
    if (index < ownKeys.size()) ownKeys[index].triggeredAtMs.store(::GetTickCount64(), std::memory_order_relaxed);
}
bool SettingsPanel::BlockShortcuts(bool foreground, bool ctrl, bool shift, bool alt) {
    const std::scoped_lock guard(input.lock);
    diMods.Sync(foreground, ctrl, shift, alt, ::GetTickCount64());
    if (!foreground || !open.load()) input.capture.Cancel();
    return input.capture.BlockActions();
}
} // namespace snan::skse
