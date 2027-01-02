#pragma once
#include "BaseSwaps.h"
#include "BsaReader.h"
#include "SeasonSwaps.h"
#include <map>
#include <optional>

namespace snan::world {
// Indexed files use UTF-8. Both plugins.txt and TES4 MAST can also contain legacy ANSI bytes.
class PluginNames {
public:
    void Add(const std::string& normalizedUtf8);
    std::string Match(std::string_view bytes) const;
private:
    struct Less {
        bool operator()(const std::wstring& a, const std::wstring& b) const;
    };
    std::map<std::wstring, std::string, Less> nonAscii_;
};

struct Mo2Options {
    std::filesystem::path directory, profile, stockData;
    bool includeDynDolod{};
    std::string season; // win, spr, sum or aut reads that season's Seasons of Skyrim rules.
    std::vector<std::string> moreSeasons; // For bakes that share this mount.
    // Any other mod manager. The game's Data folder as the game sees it, and the folder with plugins.txt.
    std::filesystem::path gameData, pluginLists;
    // Leave out a missing plugin or an unreadable archive, as the game does, instead of stopping.
    bool lenient{};
    // Skyrim VR sorts the official masters by file date. The plugin writes the order it saw to this file, which may not exist yet.
    std::optional<std::filesystem::path> vrOrder;
};

// The official masters in the order of that file, or in their usual one without it.
std::vector<std::string> VrMasters(const std::filesystem::path& loadedList);

struct Mo2Season {
    SeasonFiles files;
    std::string warning;
};

struct Mo2Profile {
    std::vector<std::filesystem::path> plugins; // Includes reserved slots for omitted record sets.
    std::vector<std::string> omittedRecords;
    size_t modCount{}, archiveCount{};
    std::vector<std::string> skipped; // Lenient only. One line for each input that was left out.
    std::vector<SwapFile> swaps; // Empty unless a supported Base Object Swapper is enabled.
    std::string swapWarning;
    SeasonFiles season;
    std::string seasonWarning;
    std::vector<Mo2Season> moreSeasons; // One for each asked for.
    std::vector<std::filesystem::path> archives; // Actual mount order, including the base archives.
};

// `ready` gets the profile as soon as its plugins, swaps and seasons are known, before the archives are open.
Mo2Profile MountMo2Profile(VirtualFileSystem& vfs, const Mo2Options& options,
                           const std::function<void(const Mo2Profile&)>& ready = {});
}
