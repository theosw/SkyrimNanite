#pragma once

#include <filesystem>

namespace snan::world {
// Accept the actual game Data directory for both MO2 and deployed installations.
inline bool IsEnderal(const std::filesystem::path& gameData) {
    std::error_code ec;
    return std::filesystem::is_regular_file(gameData.parent_path() / "Enderal Launcher.exe", ec);
}
} // namespace snan::world
