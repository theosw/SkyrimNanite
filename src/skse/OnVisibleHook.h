#pragma once

#include "EarlySuppressTable.h"

namespace snan::skse::on_visible {

// Slot 0x34 is only verified for the desktop ABI. Neither eye can opt in
// through a shared INI, a late reload, or a different router channel.
constexpr bool CanInstall(bool vr, bool stereo, bool terrain, bool whitelist, bool early) noexcept {
    return !vr && !stereo && (terrain || (whitelist && early));
}

// Process-wide unified wait-free BSTriShape::OnVisible (VTABLE[0] slot 0x34) router.
early_suppress::OnVisibleRouter& Router() noexcept;

// Installs the single CAS hook on RE::BSTriShape::VTABLE[0] slot 0x34 once (latched on failure).
bool EnsureHookInstalled() noexcept;

// True once the single slot-0x34 CAS hook has been installed.
bool IsHookInstalled() noexcept;

// True when the current game viewport aspect ratio is non-square (enables 1:1 cubemap frustum guard).
bool IsNonSquareViewport() noexcept;

} // namespace snan::skse::on_visible
