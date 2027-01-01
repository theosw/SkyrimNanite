#include "PCH.h"
#include "NaniteRuntimeBackend.h"
#include "SkyrimHookLayer.h"
#include "Startup.h"
#include "SessionDiagnostics.h"
#include "RuntimeProfiles.h"
#include <spdlog/pattern_formatter.h>

namespace {
using namespace snan::skse;
Startup startup;
class SupportFormatter final : public spdlog::formatter {
    spdlog::pattern_formatter standard;
  public:
    void format(const spdlog::details::log_msg& message, spdlog::memory_buf_t& destination) override {
        const std::string_view text(message.payload.data(), message.payload.size());
        if (text.find_first_of("/\\") == text.npos) return standard.format(message, destination);
        auto safe = message;
        const auto redacted = diagnostics::RedactProfiles(text);
        safe.payload = spdlog::string_view_t(redacted.data(), redacted.size());
        standard.format(safe, destination);
    }
    std::unique_ptr<spdlog::formatter> clone() const override { return std::make_unique<SupportFormatter>(); }
};
std::filesystem::path GameFolder() {
    std::wstring exe(32768, 0);
    exe.resize(::GetModuleFileNameW(nullptr, exe.data(), DWORD(exe.size())));
    return std::filesystem::path(exe).parent_path();
}
void Message(SKSE::MessagingInterface::Message* message) {
    if (!message)
        return;
    switch (message->type) {
    case SKSE::MessagingInterface::kPostLoad: {
        auto backend = std::make_unique<NaniteRuntimeBackend>(L"Data/SKSE/Plugins/SkyrimNanite",
                                                              SKSE::log::log_directory().value_or(std::filesystem::path{}));
        if (!startup.cache.empty()) backend->UseCache(startup.cache, &ReportStaleBuild);
        InstallEarlyHooks(std::move(startup), std::move(backend));
        break;
    }
    case SKSE::MessagingInterface::kPostPostLoad:
        ObserveNativeLightingHook();
        break;
    case SKSE::MessagingInterface::kDataLoaded:
        InstallLateHooks();
        break;
    case SKSE::MessagingInterface::kNewGame:
    case SKSE::MessagingInterface::kPreLoadGame:
        InvalidateWorld(message->type == SKSE::MessagingInterface::kPreLoadGame);
        SeasonLoadSave(message->type == SKSE::MessagingInterface::kPreLoadGame && message->data
                           ? std::string_view(static_cast<const char*>(message->data), message->dataLen)
                           : std::string_view{});
        break;
    case SKSE::MessagingInterface::kSaveGame:
        SeasonSaveGame();
        break;
    case SKSE::MessagingInterface::kPostLoadGame:
        FinishSaveLoad();
        break;
    }
}
profiles::Version Plain(const REL::Version& v) {
    return {v.major(), v.minor(), v.patch(), v.build()};
}
#ifdef ENABLE_SKYRIM_VR
constexpr bool kVrBuild = true;
#else
constexpr bool kVrBuild = false;
#endif
// Query and Load both check SKSE's packed runtime. AE loaders can go straight to Load.
bool Supported(const REL::Version& skse) {
    return profiles::FindSkse(Plain(skse), kVrBuild) != nullptr;
}
} // namespace

extern "C" __declspec(dllexport) constinit auto SKSEPlugin_Version = []() noexcept {
    SKSE::PluginVersionData version{};
    version.PluginName("SkyrimNanite");
    version.PluginVersion(REL::Version{diagnostics::major, diagnostics::minor, diagnostics::patch});
    version.UsesAddressLibrary();
    version.UsesUpdatedStructs();
    return version;
}();
extern "C" __declspec(dllexport) bool SKSEPlugin_Query(const SKSE::QueryInterface* skse, SKSE::PluginInfo* info) {
    if (!info || !skse)
        return false;
    info->infoVersion = SKSE::PluginInfo::kVersion;
    info->name = SKSEPlugin_Version.pluginName;
    info->version = SKSEPlugin_Version.pluginVersion;
    return !skse->IsEditor() && Supported(skse->RuntimeVersion());
}
extern "C" __declspec(dllexport) bool SKSEPlugin_Load(const SKSE::LoadInterface* skse) {
    if (!skse || skse->IsEditor() || !Supported(skse->RuntimeVersion()))
        return false;
    SKSE::Init(skse, SKSE::InitInfo{.log = false});
    if (auto dir = SKSE::log::log_directory()) {
        auto sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>((*dir / "SkyrimNanite.log").string(), true);
        auto log = std::make_shared<spdlog::logger>("SkyrimNanite", sink);
        log->set_formatter(std::make_unique<SupportFormatter>());
        // Avoid synchronous fflush() on every info log from the render thread; flush on warnings/errors
        // and explicitly at lifecycle/diagnostic checkpoints.
        log->flush_on(spdlog::level::warn);
        // LogPath in [Cache] keeps a second copy next to build.log, for players who keep everything in one place.
        try {
            const auto game = GameFolder();
            const auto ini = game / L"Data/SKSE/Plugins/SkyrimNanite.ini";
            const auto folder = snan::autocook::LogFolder(snan::autocook::Settings::Load(ini, {}));
            std::error_code ec;
            if (folder != snan::autocook::UserFolder() / L"Logs") {
                std::filesystem::create_directories(folder, ec);
                auto copy = std::make_shared<spdlog::sinks::basic_file_sink_mt>((folder / L"SkyrimNanite.log").string(), true);
                copy->set_formatter(std::make_unique<SupportFormatter>()); // The same redaction as the usual log.
                log->sinks().push_back(std::move(copy));
            }
        } catch (const std::exception&) {} // The usual log still works.
        spdlog::set_default_logger(std::move(log));
    }
    // The executable's own version selects the Address Library file and every hook site. It must name the
    // same profile as SKSE's version, so a GOG executable never gets Steam sites or the other way round.
    const auto file = REL::Module::get().version();
    const auto* profile = profiles::Admit(Plain(skse->RuntimeVersion()), Plain(file), kVrBuild);
    if (!profile) {
        spdlog::error("SKSE reports {} but SkyrimSE.exe is {}. Install SKSE64 for this game version and store.",
                      skse->RuntimeVersion().string("."), file.string("."));
        if (auto logger = spdlog::default_logger()) logger->flush();
        return false;
    }
    SKSE::AllocTrampoline(128);
    const auto* bus = SKSE::GetMessagingInterface();
    if (!bus || !bus->RegisterListener(Message)) return false;
    spdlog::info("SkyrimNanite loaded on {} ({}{}, {}, plugin {})", skse->RuntimeVersion().string("."), profile->label,
                 profile->IsExperimental() ? ", experimental" : "", profiles::EvidenceName(profile->evidence),
                 diagnostics::Version());
    if (profile->evidence == profiles::Evidence::AddressLibrary)
        spdlog::warn("[Runtime] Only the Address Library was checked for {}. Some hooks may be skipped. "
                     "Include SkyrimNanite.log when reporting issues.", profile->label);
    if (auto logger = spdlog::default_logger())
        logger->flush();
    // The game has no window and no graphics device yet, so a build has the whole PC to itself.
    const auto game = GameFolder();
    startup = PrepareDistance(game, game / L"Data/SKSE/Plugins/SkyrimNanite.ini", *profile);
    return true;
}
