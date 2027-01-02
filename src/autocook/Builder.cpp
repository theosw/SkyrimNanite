// SkyrimNaniteBuilder.exe. Started by the plugin before Skyrim creates its window. Shows what is going
// on while the distance is built from the player's own mods, then goes away.
#include "Bake.h"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <CommCtrl.h>
#include <ShObjIdl.h>
#include <SimpleIni.h>
#include <dxgi.h>
#include <shellapi.h>
#include <wrl/client.h>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <span>
#include <thread>

using namespace snan::autocook;
using Microsoft::WRL::ComPtr;
namespace {
constexpr wchar_t kTitle[] = L"SkyrimNanite";
fs::path failureLog; // The log of this run, once the settings are read.

struct Options {
    fs::path game, ini, lists, prefs, location, tools;
    std::optional<Store> store;
    std::optional<bool> vr;
    std::string reason;
    DWORD parent{};
    bool headless{};
    bool background{};
};

std::wstring wide(std::string_view s) { return FromUtf8(s).wstring(); }
std::wstring lowered(std::wstring s) {
    CharLowerBuffW(s.data(), DWORD(s.size()));
    return s;
}

Options parse(int argc, wchar_t** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view key = argv[i];
        if (key == L"--headless") { o.headless = true; continue; }
        if (key == L"--background") { o.background = true; o.headless = true; continue; }
        if (key == L"--vr") { o.vr = true; continue; }
        if (key == L"--desktop") { o.vr = false; continue; }
        if (++i == argc) throw std::invalid_argument("Missing value for " + Utf8(fs::path(key)));
        const fs::path value = argv[i];
        if (key == L"--store") {
            if (value == L"gog") o.store = Store::GOG;
            else if (value == L"steam") o.store = Store::Steam;
            else throw std::invalid_argument("Expected steam or gog for --store");
        }
        else if (key == L"--game") o.game = value;
        else if (key == L"--ini") o.ini = value;
        else if (key == L"--plugin-lists") o.lists = value;
        else if (key == L"--prefs") o.prefs = value;
        else if (key == L"--location") o.location = value;
        else if (key == L"--reason") o.reason = Utf8(value);
        else if (key == L"--parent") o.parent = DWORD(_wtoi(argv[i]));
        else throw std::invalid_argument("Unknown option " + Utf8(fs::path(key)));
    }
    if (o.game.empty())
        throw std::invalid_argument("Usage: SkyrimNaniteBuilder --game <Skyrim folder> [--ini FILE] [--headless] [--background] "
                                    "[--store steam|gog] [--plugin-lists DIR] [--prefs FILE] [--location DIR]");
    std::wstring self(32768, 0);
    self.resize(GetModuleFileNameW(nullptr, self.data(), DWORD(self.size())));
    o.tools = fs::path(self).parent_path();
    return o;
}

// Full textures and every tuft of grass need the memory. Cards below 10 GB get the smaller set, and so does a
// card whose driver reset while it drew an earlier High build.
Detail detailForThisCard(const fs::path& profileFolder) {
    ComPtr<IDXGIFactory1> factory;
    SIZE_T most = 0;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT i = 0; factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf()) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(adapter->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
                most = std::max(most, d.DedicatedVideoMemory);
        }
    }
    return AutoDetail(most, LoadGpuHang(profileFolder));
}

struct Setup {
    BakeRequest request;
    fs::path location;
    std::string id;
};
Setup prepare(const Options& o) {
    Setup s;
    auto& r = s.request;
    r.game = FindGame(o.game, o.store, o.vr);
    if (!o.lists.empty()) r.game.pluginLists = o.lists;
    if (!o.prefs.empty()) r.game.prefs = o.prefs;
    if (r.game.pluginLists.empty())
        throw std::runtime_error("Skyrim has no plugin list yet. Start the game once without SkyrimNanite.");
    r.mo2 = FindModOrganizer(r.game);
    s.id = ProfileId(r.game, r.mo2);
    auto settings = Settings::Load(o.ini, OwnSettings(s.id));
    if (r.game.vrOrder) settings.virtualTerrain = false;
    r.plan = MakePlan(r.game, settings);
    s.location = o.location.empty() ? ChooseLocation(settings, o.game, s.id) : o.location;
    if (s.location.empty()) throw std::runtime_error("No drive to keep the distance on. Set CachePath in SkyrimNanite_Custom.ini, next to SkyrimNanite.ini.");
    r.tools = o.tools;
    r.log = LogFolder(settings) / (o.background ? L"build-background.log" : L"build.log");
    r.folder = s.location / FromUtf8(s.id);
    r.previous = r.folder;
    r.rebuiltFor = o.reason.empty() ? RebuildReason(r.folder) : o.reason;
    r.background = o.background;
    if (o.background) {
        const unsigned hw = std::thread::hardware_concurrency();
        r.maxThreads = std::clamp(hw / 3u, 2u, 4u);
    }
    return s;
}

BakeResult runBake(BakeRequest request, const std::function<void(const BakeProgress&)>& report, std::stop_token stop) {
    // The key covers the setting as written. The card's answer only decides what is built.
    const auto detail = request.plan.detail == Detail::Auto ? detailForThisCard(request.previous) : request.plan.detail;
    // Validate again under the builder mutex, including loose assets and plugin timestamps.
    const auto previous = LoadRecord(request.previous);
    if (request.folder == request.previous && previous && previous->detail == detail &&
        request.plan.visited && !LoadVisits(request.folder).empty()) {
        auto check = Inspect(request.game, request.plan, request.folder);
        request.key = check.key;
        request.additions = std::move(check.additions);
    } else {
        request.key = InputKey(request.game, request.plan);
    }
    // Never run a full rebuild in background while Skyrim is actively playing.
    if (request.background && request.additions.empty()) return {Skipped, "No valid background world additions"};
    request.plan.detail = detail;
    const auto failureFingerprint = FailureFingerprint(request.game);
    auto result = Bake(request, report, stop);
    if (result.code == Failed && !result.temporary && request.additions.empty()) {
        try {
            SaveFailure(request.folder, {request.key, result.message, failureFingerprint});
            DeleteFileW((request.folder / L"rebuild.txt").c_str());
        } catch (const std::exception&) {} // The log already has the reason.
    }
    return result;
}

class Window {
    enum : int { Skip = 100, Change = 101 };
    const Options& options_;
    Setup setup_;
    HWND window_{}, step_{}, percent_{}, bar_{}, place_{}, time_{}, skip_{}, change_{};
    HFONT font_{}, large_{};
    int dpi_ = 96;
    bool pickingFolder_{};
    std::mutex lock_;
    BakeProgress progress_{"Starting", 0};
    std::optional<BakeResult> result_;
    std::jthread worker_;
    std::chrono::steady_clock::time_point start_{};
    std::wstring shownStep_, shownTime_, shownPercent_;
    ExitCode code_ = Skipped;

    int px(int v) const { return MulDiv(v, dpi_, 96); }
    static void set(HWND h, const std::wstring& text, std::wstring& shown) {
        if (text != shown) SetWindowTextW(h, (shown = text).c_str());
    }
    HWND child(const wchar_t* type, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id = 0, HFONT font = nullptr) {
        const auto made = CreateWindowExW(0, type, text, WS_CHILD | WS_VISIBLE | style, px(x), px(y), px(w), px(h), window_,
                                          reinterpret_cast<HMENU>(INT_PTR(id)), GetModuleHandleW(nullptr), nullptr);
        SendMessageW(made, WM_SETFONT, WPARAM(font ? font : font_), TRUE);
        return made;
    }
    void showPlace() {
        SetWindowTextW(place_, std::format(L"Saved in {}   ({:.0f} GB free)", setup_.location.wstring(),
                                           double(FreeSpace(setup_.location)) / 1e9).c_str());
    }
    int ask(const wchar_t* heading, const std::wstring& content, std::span<const TASKDIALOG_BUTTON> buttons, int standard) {
        TASKDIALOGCONFIG c{sizeof(c)};
        c.hwndParent = window_;
        c.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION | TDF_POSITION_RELATIVE_TO_WINDOW;
        c.pszWindowTitle = kTitle;
        c.pszMainInstruction = heading;
        c.pszContent = content.c_str();
        c.pszMainIcon = TD_WARNING_ICON;
        c.pButtons = buttons.data();
        c.cButtons = UINT(buttons.size());
        c.nDefaultButton = standard;
        int pressed = 0;
        return SUCCEEDED(TaskDialogIndirect(&c, &pressed, nullptr, nullptr)) ? pressed : IDCANCEL;
    }
    void stopWork() {
        KillTimer(window_, 1);
        worker_.request_stop();
        if (worker_.joinable()) worker_.join();
        result_.reset();
    }
    void startWork() {
        const auto need = SpaceNeeded(setup_.request.plan.detail);
        while (FreeSpace(setup_.location) < need) {
            const TASKDIALOG_BUTTON buttons[]{{Change, L"Choose a folder"}, {Skip, L"Play without it for now"}};
            const auto text = std::format(L"SkyrimNanite needs up to {} GB while it builds. {} has {:.0f} GB free.", need / kGiB,
                                          setup_.location.root_path().wstring(), double(FreeSpace(setup_.location)) / 1e9);
            if (ask(L"Not enough free space", text, buttons, Change) != Change) return leave(Skipped);
            pickFolder();
        }
        showPlace();
        progress_ = {"Starting", 0};
        start_ = std::chrono::steady_clock::now();
        worker_ = std::jthread([this, request = setup_.request](std::stop_token stop) {
            auto result = runBake(request, [this](const BakeProgress& p) {
                const std::lock_guard guard(lock_);
                progress_ = p;
            }, stop);
            const std::lock_guard guard(lock_);
            result_ = std::move(result);
        });
        SetTimer(window_, 1, 100, nullptr);
    }
    bool pickFolder() {
        // Pause completion timer while the modal folder dialog is open so a fast finish never
        // destroys the parent window and slams the folder picker shut mid-selection.
        struct PickScope {
            Window& self;
            explicit PickScope(Window& s) : self(s) {
                self.pickingFolder_ = true;
                if (self.window_) KillTimer(self.window_, 1);
                if (self.change_) EnableWindow(self.change_, FALSE);
            }
            ~PickScope() {
                self.pickingFolder_ = false;
                if (self.change_) EnableWindow(self.change_, TRUE);
                if (self.window_ && IsWindow(self.window_) && self.worker_.joinable()) SetTimer(self.window_, 1, 100, nullptr);
            }
        } scope(*this);
        ComPtr<IFileOpenDialog> dialog;
        if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) return false;
        dialog->SetOptions(FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        dialog->SetTitle(L"Choose where SkyrimNanite keeps the distance it builds");
        ComPtr<IShellItem> item;
        PWSTR raw{};
        if (dialog->Show(window_) != S_OK || FAILED(dialog->GetResult(&item)) || FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw)))
            return false;
        fs::path chosen = raw;
        CoTaskMemFree(raw);
        const TASKDIALOG_BUTTON ok[]{{IDOK, L"OK"}};
        const auto inside = [&](const fs::path& parent) {
            return lowered(chosen.wstring() + L'\\').starts_with(lowered(parent.wstring() + L'\\'));
        };
        const auto& mo2 = setup_.request.mo2;
        if (inside(setup_.request.game.data) || (mo2 && (inside(mo2->base / L"mods") || inside(mo2->base / L"overwrite")))) {
            ask(L"Please choose another folder", L"Your mod manager looks after this one. A separate folder keeps your mods tidy.", ok, IDOK);
            return false;
        }
        if (!Representable(chosen)) {
            ask(L"Please choose another folder", L"The name contains letters that Skyrim cannot open on this PC.", ok, IDOK);
            return false;
        }
        if (chosen == chosen.root_path()) chosen /= L"SkyrimNaniteCache";
        std::error_code ec;
        fs::create_directories(chosen, ec);
        fs::create_directories(UserFolder(), ec);
        CSimpleIniA ini(true);
        ini.LoadFile(GlobalSettings().c_str());
        ini.SetValue("Cache", "CachePath", Utf8(chosen).c_str());
        if (ini.SaveFile(GlobalSettings().c_str()) < 0) return false;
        // A build that is already there stays useful, and is removed once the new one is complete.
        setup_.location = chosen;
        setup_.request.folder = chosen / FromUtf8(setup_.id);
        showPlace();
        return true;
    }
    // Nothing may keep writing to the old folder, or fill its drive, while the player chooses a new one.
    // The build stops first and starts again in the folder that was chosen, or in the same one.
    void changeFolder() {
        {
            const std::lock_guard guard(lock_);
            if (result_) return; // Finished. The timer is about to close the window.
        }
        EnableWindow(change_, FALSE);
        set(step_, L"Paused while you choose a folder", shownStep_);
        set(time_, L"", shownTime_);
        stopWork();
        pickFolder(); // A cancelled choice starts again in the same folder.
        EnableWindow(change_, TRUE);
        startWork();
    }
    void leave(ExitCode code) {
        code_ = code;
        DestroyWindow(window_);
    }
    void tick() {
        if (pickingFolder_) return;
        BakeProgress now;
        std::optional<BakeResult> result;
        {
            const std::lock_guard guard(lock_);
            now = progress_;
            result = result_;
        }
        if (result) {
            KillTimer(window_, 1);
            if (result->code == Failed) {
                const TASKDIALOG_BUTTON buttons[]{{IDOK, L"Start Skyrim"}, {Change, L"Show the log"}};
                std::error_code ec;
                const auto count = fs::is_regular_file(setup_.request.log, ec) ? 2u : 1u;
                const auto text = wide(result->message) + L".\n\nSkyrim starts with its usual distance. SkyrimNanite tries again " +
                                  (result->temporary ? L"at the next launch."
                                                     : L"after an update, a change to your mods, or a manual rebuild.");
                if (ask(L"The distance could not be built", text, {buttons, count}, IDOK) == Change)
                    ShellExecuteW(nullptr, L"open", setup_.request.log.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            }
            return leave(result->code);
        }
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        set(step_, wide(now.step), shownStep_);
        set(percent_, std::format(L"{:.0f} %", std::floor(now.done * 100)), shownPercent_);
        SendMessageW(bar_, PBM_SETPOS, WPARAM(now.done * 1000), 0);
        std::wstring left;
        if (seconds > 20 && now.done > .1) {
            const auto minutes = int(std::ceil(seconds * (1 - now.done) / now.done / 60));
            left = minutes <= 1 ? L"Less than a minute left" : std::format(L"About {} minutes left", minutes);
        }
        set(time_, left, shownTime_);
    }
    LRESULT handle(UINT message, WPARAM w, LPARAM l) {
        switch (message) {
        case WM_TIMER: tick(); return 0;
        case WM_CTLCOLORSTATIC: {
            const auto control = reinterpret_cast<HWND>(l);
            SetBkMode(reinterpret_cast<HDC>(w), TRANSPARENT);
            SetTextColor(reinterpret_cast<HDC>(w), GetSysColor(control == place_ || control == time_ ? COLOR_GRAYTEXT : COLOR_WINDOWTEXT));
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_WINDOW));
        }
        case WM_COMMAND:
            if (LOWORD(w) == Skip || LOWORD(w) == IDCANCEL) {
                EnableWindow(skip_, FALSE);
                stopWork();
                leave(Skipped);
            } else if (LOWORD(w) == Change) {
                changeFolder();
            }
            return 0;
        case WM_CLOSE: SendMessageW(window_, WM_COMMAND, Skip, 0); return 0;
        case WM_DESTROY: PostQuitMessage(0); return 0;
        }
        return DefWindowProcW(window_, message, w, l);
    }
    static LRESULT CALLBACK procedure(HWND h, UINT message, WPARAM w, LPARAM l) {
        if (message == WM_NCCREATE) {
            auto* self = static_cast<Window*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
            SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->window_ = h;
        }
        auto* self = reinterpret_cast<Window*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        return self ? self->handle(message, w, l) : DefWindowProcW(h, message, w, l);
    }

public:
    Window(const Options& options, Setup setup) : options_(options), setup_(std::move(setup)) {}
    ExitCode Run() {
        const auto instance = GetModuleHandleW(nullptr);
        WNDCLASSEXW c{sizeof(c)};
        c.lpfnWndProc = &procedure;
        c.hInstance = instance;
        c.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        c.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        c.hbrBackground = GetSysColorBrush(COLOR_WINDOW);
        c.lpszClassName = L"SkyrimNaniteBuilder";
        RegisterClassExW(&c);
        MONITORINFO area{sizeof(area)};
        GetMonitorInfoW(MonitorFromPoint({}, MONITOR_DEFAULTTOPRIMARY), &area);
        constexpr DWORD style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        window_ = CreateWindowExW(WS_EX_APPWINDOW, c.lpszClassName, kTitle, style, area.rcWork.left, area.rcWork.top, 100, 100,
                                  nullptr, nullptr, instance, this);
        if (!window_) return Failed;
        dpi_ = int(GetDpiForWindow(window_));
        RECT size{0, 0, px(580), px(262)};
        AdjustWindowRectExForDpi(&size, style, FALSE, WS_EX_APPWINDOW, UINT(dpi_));
        const int w = size.right - size.left, h = size.bottom - size.top;
        SetWindowPos(window_, nullptr, (area.rcWork.left + area.rcWork.right - w) / 2,
                     (area.rcWork.top + area.rcWork.bottom - h) / 2, w, h, SWP_NOZORDER);
        NONCLIENTMETRICSW m{sizeof(m)};
        SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, sizeof(m), &m, 0, UINT(dpi_));
        font_ = CreateFontIndirectW(&m.lfMessageFont);
        auto big = m.lfMessageFont;
        big.lfHeight = MulDiv(big.lfHeight, 3, 2);
        big.lfWeight = FW_SEMIBOLD;
        large_ = CreateFontIndirectW(&big);

        const bool again = LoadRecord(setup_.request.previous).has_value();
        child(L"STATIC", again ? L"Updating the distance for your mods" : L"Building the distance for your mods", SS_NOPREFIX,
              24, 18, 532, 28, 0, large_);
        child(L"STATIC", BuilderIntroduction(setup_.request.plan, again, setup_.request.rebuiltFor),
              SS_NOPREFIX, 24, 52, 532, 50); // Room for a third line in a wider font.
        step_ = child(L"STATIC", L"Starting", SS_NOPREFIX | SS_ENDELLIPSIS, 24, 104, 440, 20);
        percent_ = child(L"STATIC", L"", SS_RIGHT, 476, 104, 80, 20);
        bar_ = child(PROGRESS_CLASSW, L"", 0, 24, 128, 532, 18);
        SendMessageW(bar_, PBM_SETRANGE32, 0, 1000);
        place_ = child(L"STATIC", L"", SS_NOPREFIX | SS_PATHELLIPSIS, 24, 154, 532, 20);
        time_ = child(L"STATIC", L"", SS_NOPREFIX, 24, 176, 300, 20);
        change_ = child(L"BUTTON", L"Change folder\u2026", WS_TABSTOP, 24, 212, 130, 30, Change);
        skip_ = child(L"BUTTON", L"Skip for this launch", WS_TABSTOP, 396, 212, 160, 30, Skip);
        showPlace();
        ShowWindow(window_, SW_SHOWNORMAL);
        UpdateWindow(window_);
        if (!SetForegroundWindow(window_)) {
            // Respect foreground locking. Make the progress window easy to find on the taskbar.
            FLASHWINFO flash{sizeof(flash), window_, FLASHW_TRAY | FLASHW_TIMERNOFG, 3, 0};
            FlashWindowEx(&flash);
        }
        startWork();
        MSG message{};
        while (GetMessageW(&message, nullptr, 0, 0) > 0)
            if (!IsDialogMessageW(window_, &message)) {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        worker_.request_stop();
        if (worker_.joinable()) worker_.join();
        // The game creates its window next. It should not open behind the desktop.
        if (options_.parent) AllowSetForegroundWindow(options_.parent);
        return code_;
    }
};

int run(int argc, wchar_t** argv) {
    const auto options = parse(argc, argv);
    std::error_code ec;
    fs::create_directories(UserFolder() / L"Logs", ec);
    auto setup = prepare(options);
    // Recheck the player's choice in case it changed after startup inspected the profile.
    // Direct, manual invocations are still allowed.
    if (!setup.request.plan.automatic && (options.parent || options.background)) return Skipped;
    // LogPath can name another folder. A failure after this point is written there too.
    fs::create_directories(setup.request.log.parent_path(), ec);
    failureLog = setup.request.log;
    if (options.background) {
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
        // Keep in-game background atlas baking completely off the active GPU / VRAM budget.
        SetEnvironmentVariableW(L"SNAN_ATLAS_WARP", L"1");
        SetEnvironmentVariableW(L"SNAN_ADAPTER", nullptr);
    }
    // Two games, or a game and a test, must not build the same folder at once.
    const auto mutex = CreateMutexW(nullptr, FALSE, wide("Local\\SkyrimNaniteBuild-" + setup.id).c_str());
    struct MutexGuard {
        HANDLE h{};
        ~MutexGuard() { if (h) CloseHandle(h); }
    } mutexGuard{mutex};
    if (WaitForSingleObject(mutex, 0) == WAIT_TIMEOUT) throw std::runtime_error("Another copy is already building this profile");
    fs::remove(setup.request.log, ec);
    if (!options.headless) return Window(options, std::move(setup)).Run();

    const auto shown = [](const std::string& s) { std::cout << s << std::endl; };
    shown(std::format("Building {} into {}", setup.id, Utf8(setup.request.folder)));
    std::string step;
    int lastPct = -1;
    const auto result = runBake(setup.request, [&](const BakeProgress& p) {
        const int pct = std::clamp(int(std::floor(p.done * 100.0 + 0.5)), 0, 100);
        if (options.background) {
            if (pct != lastPct || p.step != step) {
                lastPct = pct;
                step = p.step;
                shown(std::format("SNAN_BG_PROGRESS {} {}", pct, step));
            }
        } else if (p.step != step) {
            shown(std::format("{:3.0f} % {}", p.done * 100, step = p.step));
        }
    }, {});
    if (result.code == Built)
        shown(std::format("Finished in {} s, {:.1f} GB, {} missing models with {} placements", result.record.seconds,
                          double(result.record.bytes) / 1e9, result.record.failedMeshes, result.record.failedPlacements));
    else std::cerr << result.message << '\n';
    return result.code;
}
} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    (void)CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    bool background = false;
    for (int i = 1; i < __argc; ++i)
        if (std::wstring_view(__wargv[i]) == L"--background") background = true;
    try {
        return run(__argc, __wargv);
    } catch (const std::invalid_argument& e) {
        std::cerr << e.what() << '\n';
        return BadArguments;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        const auto log = !failureLog.empty() ? failureLog
                                             : UserFolder() / L"Logs" / (background ? L"build-background.log" : L"build.log");
        std::ofstream(log, std::ios::app) << "Failed: " << e.what() << '\n';
        return Failed;
    }
}
