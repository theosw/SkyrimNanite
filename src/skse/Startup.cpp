#include "PCH.h"
#include "Startup.h"
#include <Psapi.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <mutex>
#include <stop_token>
#include <thread>
#include <unordered_set>
#include <vector>

namespace snan::skse {
namespace {
namespace fs = std::filesystem;

void FlushLog() {
    if (auto logger = spdlog::default_logger()) logger->flush();
}

struct Close { void operator()(HANDLE h) const { ::CloseHandle(h); } };
using Handle = std::unique_ptr<void, Close>;

std::uint64_t Ticks(FILETIME t) {
    return (std::uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime;
}
BuilderLog ReadLogStamp(const fs::path& path) {
    WIN32_FILE_ATTRIBUTE_DATA file{};
    if (!::GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &file) ||
        (file.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return {};
    return {(std::uint64_t(file.nFileSizeHigh) << 32) | file.nFileSizeLow, Ticks(file.ftLastWriteTime)};
}

BuilderActivity Activity(HANDLE job, HANDLE process, const fs::path& log) {
    // A cooker can be busy for minutes while its parent waits on a pipe. Account
    // for the entire job, including reads of progress lines that don't go to disk.
    JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION totals{};
    auto& cpu = totals.BasicInfo;
    auto& io = totals.IoInfo;
    std::uint64_t ticks{};
    if (job && ::QueryInformationJobObject(job, JobObjectBasicAndIoAccountingInformation, &totals, sizeof(totals), nullptr)) {
        ticks = cpu.TotalUserTime.QuadPart + cpu.TotalKernelTime.QuadPart;
    } else {
        FILETIME start{}, end{}, kernel{}, user{};
        if (::GetProcessTimes(process, &start, &end, &kernel, &user)) ticks = Ticks(kernel) + Ticks(user);
        ::GetProcessIoCounters(process, &io);
    }
    return {ticks, io.ReadTransferCount + io.WriteTransferCount, ReadLogStamp(log)};
}

const wchar_t* StoreArgument(profiles::Store store) {
    return store == profiles::Store::GOG ? L" --store gog" : L" --store steam";
}
const wchar_t* EditionArgument(bool vr) {
    return vr ? L" --vr" : L" --desktop";
}

BuilderResult RunBuilder(const fs::path& gameFolder, const fs::path& ini, profiles::Store store, bool vr,
                         const std::string& reason, const fs::path& log) {
    const auto virtualExe = gameFolder / L"Data/SKSE/Plugins/SkyrimNanite/Tools/SkyrimNaniteBuilder.exe";
    const bool usvfs = ::GetModuleHandleW(L"usvfs_x64.dll") != nullptr;
    const auto quote = [](const std::wstring& s) { return L" \"" + s + L"\""; };
    auto text = reason;
    std::erase(text, '"');
    const auto args = L" --game" + quote(gameFolder.wstring()) + StoreArgument(store) + EditionArgument(vr) +
                      L" --ini" + quote(ini.wstring()) +
                      L" --reason" + quote(autocook::FromUtf8(text).wstring()) + L" --parent " +
                      std::to_wstring(::GetCurrentProcessId());
    PROCESS_INFORMATION info{};
    const auto create = [&](const fs::path& exe) -> DWORD {
        // CreateProcessW can modify its command line, even on a failed attempt.
        auto command = L"\"" + exe.wstring() + L"\"" + args;
        STARTUPINFOW start{sizeof(start)};
        start.dwFlags = STARTF_USESHOWWINDOW;
        start.wShowWindow = SW_SHOWNORMAL;
        spdlog::info("[Cache] Starting {} (USVFS={})", autocook::Utf8(exe), usvfs);
        FlushLog();
        if (::CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_SUSPENDED, nullptr,
                             exe.parent_path().c_str(), &start, &info)) return ERROR_SUCCESS;
        const auto error = ::GetLastError();
        spdlog::warn("[Cache] CreateProcessW failed for {} (Win32 error {})", autocook::Utf8(exe), error);
        return error;
    };
    if (auto failure = TryBuilderPaths(virtualExe, autocook::PhysicalPath(virtualExe), usvfs, create)) return *failure;
    Handle process(info.hProcess), thread(info.hThread);
    // Closing the game must not leave a build behind that nobody waits for.
    Handle job(::CreateJobObjectW(nullptr, nullptr));
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job || !::SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)) ||
        !::AssignProcessToJobObject(job.get(), process.get())) {
        spdlog::warn("[Cache] Cannot track the builder job (error {}). Monitoring the builder process.", ::GetLastError());
        job.reset();
    }
    const auto stop = [&] {
        if (!job || !::TerminateJobObject(job.get(), autocook::Failed))
            ::TerminateProcess(process.get(), autocook::Failed);
        ::WaitForSingleObject(process.get(), 5000);
    };
    if (!::AllowSetForegroundWindow(info.dwProcessId))
        spdlog::info("[Cache] Windows declined foreground permission for the builder");
    if (::ResumeThread(thread.get()) == DWORD(-1)) {
        const auto error = ::GetLastError();
        stop();
        return {BuilderResult::Blocked, error};
    }
    spdlog::info("[Cache] Waiting for SkyrimNaniteBuilder.exe (PID {})", info.dwProcessId);
    FlushLog();
    BuilderWatchdog watchdog;
    for (;;) {
        const auto wait = ::WaitForSingleObject(process.get(), 5000);
        if (wait == WAIT_OBJECT_0) {
            DWORD code{};
            if (::GetExitCodeProcess(process.get(), &code)) return {BuilderResult::Exited, code};
            return {BuilderResult::WaitFailed, ::GetLastError()};
        }
        if (wait != WAIT_TIMEOUT) {
            const auto error = ::GetLastError();
            stop();
            return {BuilderResult::WaitFailed, error};
        }
        if (watchdog.Stalled(BuilderWatchdog::Clock::now(), Activity(job.get(), process.get(), log))) {
            if (::WaitForSingleObject(process.get(), 0) == WAIT_OBJECT_0) continue;
            spdlog::error("[Cache] No builder CPU, I/O or log progress for 10 minutes. Stopping PID {}.", info.dwProcessId);
            stop();
            return {BuilderResult::TimedOut};
        }
    }
}

bool HasKitCache(const fs::path& data) {
    std::error_code ec;
    for (const auto& world : fs::directory_iterator(data / L"SKSE/Plugins/SkyrimNanite/Cache", ec))
        if (fs::is_regular_file(world.path() / L"world.ssrc", ec)) return true;
    return false;
}

void Prepare(const fs::path& gameFolder, Startup& s) {
    const auto start = std::chrono::steady_clock::now();
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
    const bool vr = s.gameProfile.file == profiles::kVrProfile.file;
    const auto game = autocook::FindGame(gameFolder, s.gameProfile.store, vr);
    const auto mo2 = autocook::FindModOrganizer(game);
    const auto id = autocook::ProfileId(game, mo2);
    s.profileId = id;
    s.own = autocook::OwnSettings(id);
    auto config = Config::Load(s.ini, s.own, s.environment);
    if (vr && config) config->RestrictToStereoSurfaces();
    if (std::error_code ec; std::filesystem::is_regular_file(CustomIni(s.ini), ec))
        spdlog::info("[Config] {} wins over {}", autocook::Utf8(CustomIni(s.ini).filename()), autocook::Utf8(s.ini.filename()));
    if (HasKitCache(game.data)) {
        s.status = "Uses the build in the Data folder, which another mod installed";
        spdlog::info("[Cache] {}", s.status);
        return;
    }
    if (game.pluginLists.empty()) {
        s.status = "Skyrim has no plugin list yet. The distance is built at the next start.";
        spdlog::warn("[Cache] {}", s.status);
        return;
    }
    auto settings = autocook::Settings::Load(s.ini, s.own);
    if (vr) settings.virtualTerrain = false;
    const auto plan = autocook::MakePlan(game, settings);
    s.chosenDetail = settings.detail;
    if (plan.worlds.empty() && !plan.discover) {
        s.status = plan.excludeWorlds.empty()
            ? "None of the selected DLC worlds are installed"
            : "All selected worlds are excluded";
        spdlog::info("[Cache] {}", s.status);
        return;
    }
    const auto location = [&](const autocook::Settings& now) {
        return autocook::ChooseLocation(now, gameFolder, id) / autocook::FromUtf8(id);
    };
    s.automatic = true;
    s.profile = location(settings);
    spdlog::info("[Cache] Checking the installed build");
    FlushLog();
    const auto verdict = autocook::Inspect(game, plan, s.profile, autocook::InspectionMode::SerialStartup,
        [](std::string_view line) {
            spdlog::info("[Cache] Inspect phase: {}", line);
            FlushLog();
        });
    spdlog::info("[Cache] {} mod list: {} (checked in {:.0f} ms)", mo2 ? "Mod Organizer" : "Data folder",
                 verdict.Current() ? "up to date" : verdict.reason, ms());
    FlushLog();
    const auto use = [&] {
        s.build = autocook::LoadRecord(s.profile);
        if (!s.build) return;
        if (!s.build->identityWarning.empty()) spdlog::warn("{}", s.build->identityWarning);
        s.cache = s.profile / autocook::FromUtf8(s.build->build);
        s.winterRestartNotice = autocook::WinterRestartNotice(plan, s.cache / L"0000003C");
        s.environment.balanced = s.build->detail == autocook::Detail::Balanced;
        s.status = std::format("Built {}, {:.1f} GB", s.build->finished, double(s.build->bytes) / 1e9);
    };
    if (verdict.Current()) return use();
    if (!verdict.failed.empty()) {
        s.status = "The last build failed: " + verdict.failed;
        spdlog::error("[Cache] {}. Retrying after a builder or mod change, or a manual rebuild.", s.status);
        return;
    }
    const auto disabled = BuilderDisabledReason(plan, config && config->enabled && !config->benchmarkReferenceOnly);
    if (!disabled.empty()) {
        s.status = std::format("{}. {}", verdict.reason, disabled);
        spdlog::info("[Cache] {}", s.status);
        return;
    }
    const auto log = autocook::LogFolder(settings) / L"build.log";
    const auto before = ReadLogStamp(log);
    const auto result = RunBuilder(gameFolder, s.ini, s.gameProfile.store, vr, verdict.reason, log);
    if (result.state == BuilderResult::Exited)
        spdlog::info("[Cache] The builder returned {} after {:.0f} s", result.code, ms() / 1000);
    FlushLog();
    if (result.state == BuilderResult::Exited && result.code == autocook::Built) {
        // The player may have picked another folder.
        s.profile = location(autocook::Settings::Load(s.ini, s.own));
        use();
        if (s.build && s.build->failedMeshes)
            spdlog::info("[Cache] {} models with {} placements are missing from the installed mods and were left out",
                         s.build->failedMeshes, s.build->failedPlacements);
        return;
    }
    s.status = result.Status(ReadLogStamp(log).FreshSince(before) ? log : fs::path{});
    spdlog::warn("[Cache] {}", s.status);
    FlushLog();
}
} // namespace

bool EnbLoaded() {
    std::array<HMODULE, 2048> modules{};
    DWORD bytes{};
    if (!::K32EnumProcessModules(::GetCurrentProcess(), modules.data(), sizeof(modules), &bytes)) return false;
    const auto count = std::min(modules.size(), bytes / sizeof(HMODULE));
    for (std::size_t i = 0; i < count; ++i)
        if (::GetProcAddress(modules[i], "ENBGetSDKVersion")) return true;
    return false;
}

Startup PrepareDistance(const fs::path& gameFolder, const fs::path& ini, const profiles::Profile& gameProfile) {
    Startup s;
    s.gameProfile = gameProfile;
    s.gameFolder = gameFolder;
    s.ini = ini;
    s.environment.enb = EnbLoaded();
    s.environment.flatWorldMap = ::GetModuleHandleW(L"FlatMapMarkersSSE.dll") != nullptr;
    try {
        Prepare(gameFolder, s);
    } catch (const std::exception& e) {
        s.status = std::string("The distance could not be checked: ") + e.what();
        spdlog::error("[Cache] {}", s.status);
        FlushLog();
        s.cache.clear();
    }
    return s;
}

struct LiveWorldCooker::Impl {
    mutable std::mutex mutex;
    std::jthread worker;
    bool running{};
    std::uint32_t worldId{};
    std::unordered_set<std::uint32_t> readyWorlds;
    std::string worldName;
    int percent{};
    std::string step;
    std::chrono::steady_clock::time_point runningToastUntil{};
    std::string flashToast;
    std::chrono::steady_clock::time_point flashUntil{};
    HANDLE activeJob{};
};

namespace {
std::unordered_set<std::uint32_t> ScanCookedWorlds(const fs::path& cache) {
    std::unordered_set<std::uint32_t> ids;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(cache, ec)) {
        if (!entry.is_directory(ec)) continue;
        const auto name = autocook::Utf8(entry.path().filename());
        if (name.size() != 8) continue;
        std::uint32_t id{};
        const auto res = std::from_chars(name.data(), name.data() + 8, id, 16);
        if (res.ec != std::errc{} || res.ptr != name.data() + 8 || !id) continue;
        if (fs::is_regular_file(entry.path() / L"world.swld", ec) &&
            fs::is_regular_file(entry.path() / L"world.sman", ec))
            ids.insert(id);
    }
    return ids;
}
} // namespace

LiveWorldCooker::LiveWorldCooker() = default;
LiveWorldCooker::~LiveWorldCooker() { Stop(); }

bool LiveWorldCooker::Running() const {
    if (!impl_) return false;
    const std::scoped_lock lock(impl_->mutex);
    return impl_->running;
}

void LiveWorldCooker::Stop() {
    if (!impl_) return;
    {
        const std::scoped_lock lock(impl_->mutex);
        if (impl_->activeJob) ::TerminateJobObject(impl_->activeJob, autocook::Skipped);
    }
    if (impl_->worker.joinable()) {
        impl_->worker.request_stop();
        impl_->worker.join();
    }
    const std::scoped_lock lock(impl_->mutex);
    impl_->running = false;
    impl_->activeJob = nullptr;
}

bool LiveWorldCooker::ConsumeReady(std::uint32_t worldId) {
    if (!impl_ || !worldId) return false;
    const std::scoped_lock lock(impl_->mutex);
    return impl_->readyWorlds.erase(worldId) > 0;
}

LiveWorldCooker::Status LiveWorldCooker::Snapshot() const {
    Status s;
    if (!impl_) return s;
    const std::scoped_lock lock(impl_->mutex);
    s.running = impl_->running;
    s.worldId = impl_->worldId;
    s.worldName = impl_->worldName;
    s.percent = impl_->percent;
    s.step = impl_->step;
    const auto now = std::chrono::steady_clock::now();
    if (impl_->running && now < impl_->runningToastUntil) {
        s.toast = std::format("Skyrim Nanite: Building distant scenery for {} ({}%)", impl_->worldName, impl_->percent);
    } else if (!impl_->running && !impl_->flashToast.empty() && now < impl_->flashUntil) {
        s.toast = impl_->flashToast;
    }
    return s;
}

bool LiveWorldCooker::Start(const Startup& startup, const autocook::Candidate& world) {
    if (!startup.automatic || startup.gameFolder.empty() || startup.cache.empty() || startup.profile.empty() || !world.id)
        return false;
    if (!impl_) impl_ = std::make_unique<Impl>();

    // Always persist the visit synchronously first so even if resources are low or the player
    // exits mid-cook, the next launch finishes cooking this worldspace automatically.
    if (!autocook::RecordVisitNow(startup.profile, world))
        spdlog::warn("[Cache] Could not persist visit to {}", world.editor);

    {
        const std::scoped_lock lock(impl_->mutex);
        if (impl_->running) return false;
    }
    if (impl_->worker.joinable()) impl_->worker.join();

    // Safety gates: never pressure RAM, commit charge, or disk while Skyrim is actively playing.
    MEMORYSTATUSEX mem{sizeof(mem)};
    constexpr std::uint64_t kMinFreeRam = 6ull << 30;
    if (!::GlobalMemoryStatusEx(&mem) || mem.ullAvailPhys < kMinFreeRam || mem.ullAvailPageFile < kMinFreeRam) {
        const double freeGb = double(mem.ullAvailPhys) / double(1ull << 30);
        const double commitGb = double(mem.ullAvailPageFile) / double(1ull << 30);
        spdlog::info("[Cache] Skipping in-game background cook for {} ({:.1f} GiB RAM, {:.1f} GiB commit < 6.0 GiB); queued for next launch",
                     world.editor, freeGb, commitGb);
        const std::scoped_lock lock(impl_->mutex);
        impl_->flashToast = std::format("Skyrim Nanite: {} will build on next launch (low free RAM)", world.editor);
        impl_->flashUntil = std::chrono::steady_clock::now() + std::chrono::seconds(6);
        return false;
    }
    constexpr std::uint64_t kMinFreeDisk = 2ull << 30;
    if (autocook::FreeSpace(startup.profile) < kMinFreeDisk) {
        spdlog::info("[Cache] Skipping in-game background cook for {} (< 2 GiB free disk); queued for next launch", world.editor);
        const std::scoped_lock lock(impl_->mutex);
        impl_->flashToast = std::format("Skyrim Nanite: {} will build on next launch (low disk space)", world.editor);
        impl_->flashUntil = std::chrono::steady_clock::now() + std::chrono::seconds(6);
        return false;
    }

    {
        const std::scoped_lock lock(impl_->mutex);
        impl_->running = true;
        impl_->worldId = world.id;
        impl_->worldName = world.editor;
        impl_->percent = 0;
        impl_->step = "Starting";
        impl_->runningToastUntil = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        impl_->flashToast.clear();
    }

    const fs::path gameFolder = startup.gameFolder;
    const auto store = startup.gameProfile.store;
    const bool vr = startup.gameProfile.file == profiles::kVrProfile.file;
    const fs::path ini = startup.ini;
    const fs::path cache = startup.cache;
    try {
        impl_->worker = std::jthread([this, gameFolder, store, vr, ini, cache, world](std::stop_token stop) noexcept {
            auto finish = [&](std::vector<std::uint32_t> newlyReady, bool showFallbackToast) noexcept {
                try {
                    const std::scoped_lock lock(impl_->mutex);
                    impl_->running = false;
                    impl_->activeJob = nullptr;
                    if (!newlyReady.empty()) {
                        impl_->percent = 100;
                        for (const auto id : newlyReady) impl_->readyWorlds.insert(id);
                        impl_->flashToast = std::format("Skyrim Nanite: {} distant scenery ready", world.editor);
                        impl_->flashUntil = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    } else if (showFallbackToast) {
                        impl_->flashToast = std::format("Skyrim Nanite: {} will build on next launch", world.editor);
                        impl_->flashUntil = std::chrono::steady_clock::now() + std::chrono::seconds(6);
                    }
                } catch (...) {
                    const std::scoped_lock lock(impl_->mutex);
                    impl_->running = false;
                    impl_->activeJob = nullptr;
                }
            };

            try {
                const auto existingBefore = ScanCookedWorlds(cache);
                const auto virtualExe = gameFolder / L"Data/SKSE/Plugins/SkyrimNanite/Tools/SkyrimNaniteBuilder.exe";
                const bool usvfs = ::GetModuleHandleW(L"usvfs_x64.dll") != nullptr;
                const auto quote = [](const std::wstring& s) { return L" \"" + s + L"\""; };
                const auto args = L" --background --game" + quote(gameFolder.wstring()) + StoreArgument(store) +
                                  EditionArgument(vr) + L" --ini" + quote(ini.wstring()) +
                                  L" --reason" + quote(autocook::FromUtf8(autocook::visitReason).wstring()) + L" --parent " +
                                  std::to_wstring(::GetCurrentProcessId());

                SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
                HANDLE rawRead{}, rawWrite{};
                if (!::CreatePipe(&rawRead, &rawWrite, &inherit, 1 << 16)) {
                    spdlog::warn("[Cache] Background cook pipe failed for {} (error {})", world.editor, ::GetLastError());
                    finish({}, !stop.stop_requested());
                    return;
                }
                Handle read(rawRead), write(rawWrite);
                ::SetHandleInformation(rawRead, HANDLE_FLAG_INHERIT, 0);
                HANDLE rawNull = ::CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr);
                if (rawNull == INVALID_HANDLE_VALUE) rawNull = nullptr;
                Handle null(rawNull);

                // Restrict inherited handles strictly to our pipe write end + NUL stdin so the child
                // never inherits unrelated Skyrim/plugin handles.
                HANDLE inheritHandles[2]{};
                DWORD inheritCount = 0;
                inheritHandles[inheritCount++] = rawWrite;
                if (rawNull) inheritHandles[inheritCount++] = rawNull;

                SIZE_T attrSize = 0;
                ::InitializeProcThreadAttributeList(nullptr, 1, 0, &attrSize);
                std::vector<std::byte> attrStorage(attrSize);
                auto* attrList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrStorage.data());
                const bool haveAttrList =
                    attrSize > 0 &&
                    ::InitializeProcThreadAttributeList(attrList, 1, 0, &attrSize) &&
                    ::UpdateProcThreadAttribute(attrList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inheritHandles,
                                                inheritCount * sizeof(HANDLE), nullptr, nullptr);
                struct AttrListGuard {
                    LPPROC_THREAD_ATTRIBUTE_LIST list{};
                    ~AttrListGuard() { if (list) ::DeleteProcThreadAttributeList(list); }
                } attrGuard{haveAttrList ? attrList : nullptr};

                PROCESS_INFORMATION info{};
                const auto create = [&](const fs::path& exe) -> DWORD {
                    auto command = L"\"" + exe.wstring() + L"\"" + args;
                    STARTUPINFOEXW start{};
                    start.StartupInfo.cb = haveAttrList ? sizeof(STARTUPINFOEXW) : sizeof(STARTUPINFOW);
                    start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
                    start.StartupInfo.hStdInput = rawNull;
                    start.StartupInfo.hStdOutput = start.StartupInfo.hStdError = rawWrite;
                    start.lpAttributeList = haveAttrList ? attrList : nullptr;
                    const DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS |
                                        (haveAttrList ? EXTENDED_STARTUPINFO_PRESENT : 0u);
                    spdlog::info("[Cache] Starting background cook for {} ({:08X}) via {} (USVFS={})",
                                 world.editor, world.id, autocook::Utf8(exe), usvfs);
                    FlushLog();
                    if (::CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE, flags, nullptr,
                                         exe.parent_path().c_str(), &start.StartupInfo, &info))
                        return ERROR_SUCCESS;
                    return ::GetLastError();
                };
                if (auto failure = TryBuilderPaths(virtualExe, autocook::PhysicalPath(virtualExe), usvfs, create)) {
                    spdlog::warn("[Cache] Background cook could not launch for {} (code {})", world.editor, failure->code);
                    finish({}, !stop.stop_requested());
                    return;
                }
                Handle process(info.hProcess), thread(info.hThread);
                Handle job(::CreateJobObjectW(nullptr, nullptr));
                JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                if (!job || !::SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)) ||
                    !::AssignProcessToJobObject(job.get(), process.get())) {
                    job.reset();
                }
                {
                    const std::scoped_lock lock(impl_->mutex);
                    impl_->activeJob = job.get();
                }
                struct JobPtrGuard {
                    Impl* impl{};
                    ~JobPtrGuard() noexcept {
                        const std::scoped_lock lock(impl->mutex);
                        impl->activeJob = nullptr;
                    }
                } jobPtrGuard{impl_.get()};
                const std::stop_callback onStop(stop, [&] {
                    if (job) ::TerminateJobObject(job.get(), autocook::Skipped);
                    else ::TerminateProcess(process.get(), autocook::Skipped);
                });
                if (::ResumeThread(thread.get()) == DWORD(-1)) {
                    if (job) ::TerminateJobObject(job.get(), autocook::Failed);
                    else ::TerminateProcess(process.get(), autocook::Failed);
                    finish({}, !stop.stop_requested());
                    return;
                }
                write.reset();
                null.reset();

                std::string buf;
                std::array<char, 4096> chunk;
                auto drainPipe = [&] {
                    for (;;) {
                        DWORD avail = 0;
                        if (!::PeekNamedPipe(rawRead, nullptr, 0, nullptr, &avail, nullptr) || avail == 0) break;
                        DWORD got = 0;
                        const DWORD toRead = std::min<DWORD>(avail, DWORD(chunk.size()));
                        if (!::ReadFile(rawRead, chunk.data(), toRead, &got, nullptr) || got == 0) break;
                        buf.append(chunk.data(), got);
                        size_t from = 0;
                        for (size_t end; (end = buf.find('\n', from)) != buf.npos; from = end + 1) {
                            std::string_view line(buf.data() + from, end - from);
                            int pct{};
                            std::string st;
                            if (ParseBackgroundProgress(line, pct, st)) {
                                const std::scoped_lock lock(impl_->mutex);
                                impl_->percent = pct;
                                if (!st.empty()) impl_->step = std::move(st);
                            }
                        }
                        buf.erase(0, from);
                    }
                };
                while (!stop.stop_requested()) {
                    drainPipe();
                    if (::WaitForSingleObject(process.get(), 100) == WAIT_OBJECT_0) break;
                }
                drainPipe();
                ::WaitForSingleObject(process.get(), 5000);
                DWORD code = autocook::Failed;
                ::GetExitCodeProcess(process.get(), &code);

                std::vector<std::uint32_t> newlyReady;
                if (!stop.stop_requested() && code == autocook::Built) {
                    const auto after = ScanCookedWorlds(cache);
                    for (const auto id : after)
                        if (!existingBefore.contains(id)) newlyReady.push_back(id);
                }
                if (!newlyReady.empty()) {
                    spdlog::info("[Cache] Background cook finished for {} ({} world(s) ready); hot-loading live",
                                 world.editor, newlyReady.size());
                } else if (!stop.stop_requested()) {
                    spdlog::info("[Cache] Background cook for {} ended with code {} (queued for next launch)", world.editor, code);
                }
                FlushLog();
                finish(std::move(newlyReady), !stop.stop_requested());
            } catch (const std::exception& e) {
                spdlog::warn("[Cache] Background cook exception for {}: {}", world.editor, e.what());
                FlushLog();
                finish({}, !stop.stop_requested());
            } catch (...) {
                spdlog::warn("[Cache] Background cook unknown exception for {}", world.editor);
                FlushLog();
                finish({}, !stop.stop_requested());
            }
        });
    } catch (const std::exception& e) {
        spdlog::warn("[Cache] Could not start background cook thread for {}: {}", world.editor, e.what());
        const std::scoped_lock lock(impl_->mutex);
        impl_->running = false;
        impl_->activeJob = nullptr;
        return false;
    }
    return true;
}
} // namespace snan::skse
