#pragma once
// The exact game executables SkyrimNanite admits. Pure data, so the tests need neither SKSE nor the game.
//
// Each profile carries two identities, as in Theo's Render Pipeline (src/SkyrimRuntime.h):
//   file  the executable's own version (REL::Module). It names versionlib-*.bin and selects hooks and layouts.
//   skse  what SKSE passes to Query and Load. GOG builds of SKSE set the fourth field to 1
//         (RUNTIME_TYPE_GOG): GOG 1.6.1179 reports 1.6.1179.1 while its executable and its Address Library
//         file say 1.6.1179.0. Never mask that field: Load requires both identities to name the same profile.
//
// Support is the user-facing status. Evidence describes the checks behind the hook policy.
// A successful offline audit or a user report alone does not promote a runtime to standard support.

#include <array>
#include <cstdint>
#include <string_view>

namespace snan::skse::profiles {

struct Version {
    std::uint16_t major{}, minor{}, patch{}, build{};
    constexpr bool operator==(const Version&) const = default;
};

enum class Store : std::uint8_t { Steam, GOG };
enum class Support : std::uint8_t { Standard, Experimental };

enum class Evidence : std::uint8_t {
    // The whole plugin has run in this game.
    Played,
    // Every site in scripts/runtime_audit.py passes on this executable offline.
    Executable,
    // Every ID resolves in this version's Address Library table, but no executable was available to check
    // the code. Calls inside game functions also need to match the expected targets.
    AddressLibrary,
    // Skyrim VR 1.4.15: direct VR hook sites were established on an earlier VR port, not by
    // scripts/runtime_audit.py, and current unified-DLL headset validation is still pending.
    VrPort,
};

struct Profile {
    Version file;
    Version skse;
    Store store;
    Support support;
    Evidence evidence;
    std::string_view label;

    [[nodiscard]] constexpr bool IsExperimental() const noexcept { return support == Support::Experimental; }

    // Whether the calls at fixed offsets inside functions (Main::RenderWorld +0x308, Renderer::End +9)
    // were seen in this executable. If not, those hooks also need the expected callee.
    [[nodiscard]] constexpr bool CallSitesChecked() const noexcept { return evidence != Evidence::AddressLibrary; }
};

// Address Library table SHA-256 values these profiles were audited with (Address Library All in One v13,
// Nexus 32444 file 13; v11 has the same AE tables up to 1.6.1179):
//   1.6.640   4E4BEC0AF54CC99580908A714EA1418C877D634437F97BB208EA07F889850EC7
//   1.6.659   74116DFC7D9CFE591C1363E95AD144609262566F78B6CB18F4CE880085F441F1
//   1.6.1130  5314EF0ECE3B9300E811030329628F3917C04FAA7DD600300540D74FF71A527A
//   1.6.1170  C4093C569A3C83B26587F4B9EA4C55DE9AE6E73B84A2AF9FB3FBD30E2FE0D452
//   1.6.1179  3EE46B2F3A8A24B9CDA1F2AA63B0F0F47DEA347E52701A6739327E5EA1B5838E
//   1.7.104   8AAB3DD251D135B849BD983F86A4A205C920FA3E81F8E30C0E63CCFEF9423842
// Executables verified offline (SHA-256):
//   Steam 1.6.1130  93C5D690B517DD3E5C5359C45F41E9464203521178273A02F90F657C845DC4A5
//   GOG 1.6.1179    9B0FC7880C4B12D436BFB59BCAE64868F176DBC04010ADBD9BC2ECB64BC8ED3F
//   Steam 1.7.104   846EFCCF0C1374D71F892907F46549560F2FCB0A75CB87A3EED438BAA0F1402F
inline constexpr std::array kProfiles{
    Profile{{1, 5, 97, 0}, {1, 5, 97, 0}, Store::Steam, Support::Standard, Evidence::Played, "Steam 1.5.97"},
    Profile{{1, 6, 640, 0}, {1, 6, 640, 0}, Store::Steam, Support::Experimental, Evidence::AddressLibrary, "Steam 1.6.640"},
    Profile{{1, 6, 659, 0}, {1, 6, 659, 1}, Store::GOG, Support::Experimental, Evidence::AddressLibrary, "GOG 1.6.659"},
    Profile{{1, 6, 1130, 0}, {1, 6, 1130, 0}, Store::Steam, Support::Experimental, Evidence::Executable, "Steam 1.6.1130"},
    Profile{{1, 6, 1170, 0}, {1, 6, 1170, 0}, Store::Steam, Support::Standard, Evidence::Played, "Steam 1.6.1170"},
    Profile{{1, 6, 1179, 0}, {1, 6, 1179, 1}, Store::GOG, Support::Experimental, Evidence::Executable, "GOG 1.6.1179"},
    Profile{{1, 7, 104, 0}, {1, 7, 104, 0}, Store::Steam, Support::Experimental, Evidence::Executable, "Steam 1.7.104"},
};

// Only a plugin built with SNAN_VR admits this one. SKSEVR reports 1 in the fourth field, which means GOG elsewhere.
// Uses Evidence::VrPort so CallSitesChecked() preserves the verified VR hook policy while never claiming
// "tested in game" or scripts/runtime_audit.py offline audit ("executable checked offline") for modern unified builds.
inline constexpr Profile kVrProfile{{1, 4, 15, 0}, {1, 4, 15, 1}, Store::Steam, Support::Experimental, Evidence::VrPort, "Skyrim VR 1.4.15"};

// By the version SKSE passes to Query and Load. Exact: no field is masked.
[[nodiscard]] constexpr const Profile* FindSkse(Version version, bool vrBuild = false) noexcept {
    if (vrBuild && kVrProfile.skse == version) return &kVrProfile;
    for (const auto& profile : kProfiles)
        if (profile.skse == version) return &profile;
    return nullptr;
}

// By the executable's file version (REL::Module::get().version()).
[[nodiscard]] constexpr const Profile* FindFile(Version version, bool vrBuild = false) noexcept {
    if (vrBuild && kVrProfile.file == version) return &kVrProfile;
    for (const auto& profile : kProfiles)
        if (profile.file == version) return &profile;
    return nullptr;
}

// Load admits a game only when SKSE and the executable agree on one profile. A Steam SKSE on a GOG
// executable (or the other way round) is refused rather than given the other store's sites.
[[nodiscard]] constexpr const Profile* Admit(Version skse, Version file, bool vrBuild = false) noexcept {
    const auto* profile = FindSkse(skse, vrBuild);
    return profile && FindFile(file, vrBuild) == profile ? profile : nullptr;
}

[[nodiscard]] constexpr std::string_view EvidenceName(Evidence evidence) noexcept {
    switch (evidence) {
    case Evidence::Played: return "tested in game";
    case Evidence::Executable: return "executable checked offline";
    case Evidence::AddressLibrary: return "Address Library only";
    case Evidence::VrPort: return "experimental VR port, headset validation pending";
    }
    return "unknown";
}

// These AE targets agree on Steam 1.6.1130, Steam 1.6.1170, GOG 1.6.1179 and Steam 1.7.104.
inline constexpr std::uint64_t kAeDeferredCalleeId = 106587u; // Main::RenderWorld +0x308
inline constexpr std::uint64_t kAeAnchorCalleeId = 106609u;   // Main::RenderWorld +0x84 (also TRP's 1.6.640 evidence)
inline constexpr std::uint64_t kAePresentCalleeId = 109135u;  // Renderer::End +9
inline constexpr std::uint64_t kAeLayerReleaseId = 31633u;    // BGSTerrainNode::DetachAll release

// A fixed call site is trusted when its executable was checked, or when the call still leads to the function
// the checked executables show. Another plugin's trampoline in front of it is then refused, not chained.
[[nodiscard]] constexpr bool TrustCallSite(const Profile& profile, std::uintptr_t callee,
                                           std::uintptr_t expected) noexcept {
    return profile.CallSitesChecked() || (callee != 0u && callee == expected);
}

} // namespace snan::skse::profiles
