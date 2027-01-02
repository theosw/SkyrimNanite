#pragma once
#include <cstdint>

namespace snan
{
// Revision of NIF extraction with skipSkinned=false. Keep the launcher,
// mesh/grass reuse and optional v2 siblings on the same revision.
inline constexpr std::uint32_t kRestPoseRecipe = 10; // Recover partition-only faces.
}
