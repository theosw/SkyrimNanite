#pragma once
#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace snan::skse {
// The season Seasons of Skyrim shows right now. Its script function reports the calendar's
// season instead, which can differ: a save brings back the season it was made in, or summer if
// the mod does not know the save. The mod checks the calendar after every loading screen that
// ends outdoors, and when you use a door indoors. The first check after loading a save changes
// nothing.
class SeasonTracker {
  public:
    enum Season : unsigned { None, Winter, Spring, Summer, Autumn };
    static constexpr std::string_view Folder(unsigned season) {
        constexpr std::array<std::string_view, 5> names{"", "win", "spr", "sum", "aut"};
        return season < names.size() ? names[season] : "";
    }

    // The value of `key` in one section of an INI. Empty when it is missing.
    static std::string_view Value(std::string_view ini, std::string_view section, std::string_view key) {
        if (ini.starts_with("\xEF\xBB\xBF")) ini.remove_prefix(3); // Notepad and Mod Organizer add this mark.
        bool inside = false;
        while (!ini.empty()) {
            const auto end = ini.find('\n');
            const auto line = Trim(ini.substr(0, end));
            ini = end == ini.npos ? std::string_view{} : ini.substr(end + 1);
            if (line.starts_with('[')) inside = line.ends_with(']') && Same(line.substr(1, line.size() - 2), section);
            else if (const auto eq = line.find('='); inside && !line.starts_with(';') && eq != line.npos &&
                     Same(Trim(line.substr(0, eq)), key))
                return Trim(line.substr(eq + 1));
        }
        return {};
    }

    void Settings(std::string_view ini) {
        detected_ = true;
        constexpr std::array<std::string_view, 12> months{"Morning Star", "Sun's Dawn", "First Seed", "Rain's Hand",
            "Second Seed", "Mid Year", "Sun's Height", "Last Seed", "Hearthfire", "Frost Fall", "Sun's Dusk", "Evening Star"};
        constexpr std::array<unsigned, 12> usual{1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1};
        const auto setting = [&](std::string_view key) {
            const auto text = Value(ini, "Settings", key);
            return Number(Trim(text.substr(0, text.find_first_of(";#"))));
        };
        mode_ = setting("Season Type").value_or(5);
        for (size_t i = 0; i < months.size(); ++i) {
            const auto season = setting(months[i]).value_or(usual[i]);
            months_[i] = season > Autumn ? unsigned(None) : season;
        }
    }

    [[nodiscard]] bool Detected() const { return detected_; }
    // Settings is published once at DataLoaded. Handoff need not read the
    // mutable calendar or save state, or acquire the season lock per frame.
    [[nodiscard]] bool CanSwapBases() const noexcept { return Detected() && mode_ >= 1 && mode_ <= 5; }
    [[nodiscard]] bool Forced() const { return forced_ >= Winter && forced_ <= Autumn && mode_ && mode_ <= 5; }
    // SoS 1.8.6 exports GetCurrentSeasonType under BOTH names. From 1.9.0
    // GetSeasonOverride returns the override itself (0 = none, 1..4 = season).
    static constexpr bool HasOverrideGetter(unsigned major, unsigned minor) {
        return major > 1 || (major == 1 && minor >= 9);
    }
    void ObserveExport(unsigned value, unsigned month, bool overrideGetter) {
        // On older builds a different season proves a live override. A match
        // alone cannot prove one, but can corroborate a serialized override.
        if (!overrideGetter && value == FromCalendar(month) && value != forced_) value = None;
        Force(value);
    }
    [[nodiscard]] unsigned Calendar(unsigned month) const { return FromCalendar(month); }

    // Planning uses the same calendar as the runtime, before save and script overrides.
    [[nodiscard]] bool Uses(Season season) const {
        for (unsigned month = 0; month < months_.size(); ++month)
            if (FromCalendar(month) == season) return true;
        return false;
    }

    // `entry` is this save's line in Seasons\Serialization.ini: "season" or "season|forced season".
    void LoadSave(std::string_view entry) {
        const auto bar = entry.find('|');
        current_ = Number(entry.substr(0, bar)).value_or(Summer);
        forced_ = bar == entry.npos ? 0 : Number(entry.substr(bar + 1)).value_or(0);
        loaded_ = true;
    }
    // Call with the number of the loading screen, as often as you like. Months count from 0.
    void Check(unsigned screen, unsigned month) {
        if (std::exchange(loaded_, false)) kept_ = screen;
        else if (kept_ != screen) current_ = FromCalendar(month);
    }
    void Save(unsigned month) { current_ = FromCalendar(month); } // Saving outdoors.
    void Force(unsigned season) { forced_ = season <= Autumn ? season : unsigned(None); }
    [[nodiscard]] unsigned Current(unsigned month) {
        if (!mode_ || mode_ > 5) return None;
        if (Forced()) return forced_;
        if (!current_) Save(month);
        return current_;
    }

    // The exterior may still be showing the old season even after Save updates current_.
    // Reading the panel must never consume the first check after a load.
    [[nodiscard]] std::string Status(unsigned month, unsigned displayed, std::uint32_t world,
                                     std::string_view folder, std::string_view cached, bool manual = false) const {
        if (!detected_) return {};
        const auto name = [](unsigned season) {
            constexpr std::array names{"None", "Winter", "Spring", "Summer", "Autumn"};
            return season < names.size() ? names[season] : "Unknown";
        };
        std::string text;
        if (!world) {
            if (!manual) {
                auto preview = *this;
                displayed = preview.Current(month);
            }
            text = std::format("Active: {} (no exterior loaded)", manual && displayed == None ? "Base" : name(displayed));
        } else {
            const auto base = world == 0x3c ? "base Tamriel" : "base world";
            text = std::format("Active: {} ({})    Cached: {}", manual && displayed == None ? "Base" : name(displayed), folder.empty() ? base : folder,
                               cached.empty() ? "none" : cached);
        }
        const auto calendar = FromCalendar(month);
        if (calendar != displayed)
            text += std::format("\nCalendar: {} ({})", name(calendar),
                                manual || Forced() ? "season override active" : "applies on next door or fast travel");
        return text;
    }

  private:
    unsigned FromCalendar(unsigned month) const {
        return mode_ && mode_ < 5 ? mode_ : mode_ == 5 && month < months_.size() ? months_[month] : unsigned(None);
    }
    static std::string_view Trim(std::string_view s) {
        const auto a = s.find_first_not_of(" \t\r");
        return a == s.npos ? std::string_view{} : s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
    }
    static bool Same(std::string_view a, std::string_view b) {
        const auto low = [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; };
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (low(a[i]) != low(b[i])) return false;
        return true;
    }
    static std::optional<unsigned> Number(std::string_view s) {
        unsigned value{};
        const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size() ? std::optional(value) : std::nullopt;
    }

    unsigned mode_ = 0, current_ = None, forced_ = None;
    bool detected_ = false, loaded_ = false;
    std::optional<unsigned> kept_; // The loading screen that brought the save's season back.
    std::array<unsigned, 12> months_{};
};

// Owned by the frame thread. Panel actions never enter Config or the save's SoS state.
struct SeasonSession {
    static constexpr unsigned Base = SeasonTracker::None, Auto = SeasonTracker::Autumn + 1, Apply = Auto + 1;
    unsigned choice = Auto;
    unsigned followed{}; // Last exterior transition, independent of a manual choice.
    std::optional<unsigned> applied; // Calendar preview expires at the next SoS transition.
    std::optional<unsigned> pending;

    void Follow(unsigned season) { followed = season; applied.reset(); }
    bool Manual() const { return choice != Auto; }
    unsigned Displayed() const { return Manual() ? choice : applied.value_or(followed); }
    unsigned Target(bool enabled) const { return enabled || Manual() || applied ? Displayed() : Base; }
    bool CanApply(unsigned calendar, bool exterior) const {
        return exterior && !Manual() && calendar != Displayed();
    }
    static bool Available(unsigned item, std::string_view cached) {
        return item == Auto || item == Base || (item < Auto && cached.contains(SeasonTracker::Folder(item)));
    }
    // Consumed once, by PrepareFrame, alongside world and loading-screen changes.
    bool Consume(unsigned calendar, bool exterior) {
        const auto request = std::exchange(pending, {});
        if (!request || *request > Apply) return false;
        if (*request == Apply) {
            if (!CanApply(calendar, exterior)) return false;
            applied = calendar;
        } else {
            applied.reset();
            choice = *request;
        }
        return true;
    }
};

struct SeasonPanel {
    std::string status;
    std::string_view cached;
    unsigned choice = SeasonSession::Auto;
    bool canApply{};
    static bool NeedsRebuild(std::string_view notice, bool firstLaunch) {
        return firstLaunch || notice.contains("MainFormSwap_WIN.ini") || notice.contains("no cached folder");
    }
};
} // namespace snan::skse
