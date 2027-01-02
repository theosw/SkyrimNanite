#pragma once
#include "SettingsPanel.h"
#include <atomic>
#include <mutex>
#include <vector>

namespace snan::skse::panel_input {
struct Press { int key; bool mouse, down; };
struct Queue {
    std::mutex lock;
    std::vector<Press> presses;
    ShortcutCapture capture;
    float x{}, y{}, wheel{};
};
inline Queue input;
inline std::atomic<bool> open{};
} // namespace snan::skse::panel_input
