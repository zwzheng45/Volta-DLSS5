// Volta DLSS 5 loader / injector (dlss5.exe), modeled on XXMI-Launcher.
//
// Supports both XXMI injection modes without touching any files inside the game folder:
//   - hook   (default, XXMI InjectMode.HOOK): installs SetWindowsHookExW(WH_CBT) before game launch / manual start
//            (or a targeted WH_GETMESSAGE hook when the target window already exists), waits for voltanr_hook.dll
//            to confirm attachment via Local\VoltaNRHookEvent, and immediately calls UnhookWindowsHookEx.
//   - direct (XXMI InjectMode.DIRECT, used by WWMI/EFMI): waits for the target process (or creates it via
//            CreateProcessW, optionally suspended or with PROC_THREAD_ATTRIBUTE_PARENT_PROCESS) and injects
//            voltanr_hook.dll via OpenProcess + VirtualAllocEx + WriteProcessMemory + CreateRemoteThread(LoadLibraryW).
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <shellapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>
#include <vector>

#include "hook_ipc.h"
#include "vdlss.h"

namespace {

std::atomic<bool> g_interrupted{false};

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type)
{
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_interrupted.store(true, std::memory_order_release);
        return TRUE;
    }
    return FALSE;
}

constexpr const wchar_t* kCancelEventName = L"Local\\VoltaNRLoaderCancel";
HANDLE g_cancel_event = nullptr;

bool is_cancelled()
{
    if (g_interrupted.load(std::memory_order_acquire)) return true;
    return g_cancel_event && WaitForSingleObject(g_cancel_event, 0) == WAIT_OBJECT_0;
}

void wait_or_cancel(DWORD ms)
{
    if (g_cancel_event) {
        WaitForSingleObject(g_cancel_event, ms);
    } else {
        Sleep(ms);
    }
}

enum class InjectMode { Hook, Direct };

struct LoaderOptions {
    InjectMode mode = InjectMode::Hook;
    bool mode_explicit = false;
    std::wstring game_preset;
    std::vector<std::wstring> targets;
    std::wstring launch_exe;
    std::vector<std::wstring> launch_args;
    std::wstring parent_exe;
    bool use_shell = false;
    bool suspended = false;
    bool elevate = false;
    bool no_window = false;
    bool follow = false;
    bool wait_ready = true;
    int timeout_s = 60;

    std::wstring dll_path;
    std::wstring reshade_path;
    std::wstring pack_path;
    std::wstring log_path;
    std::wstring dump_dir;

    int width = 0, height = 0;
    int max_height = 1080;
    int temporal = VD_TEMPORAL_ZERO;
    float intensity = 1.0f;
    float style = 0.0f;
    float tone = 1.0f;
    float structure = 1.0f;
    bool fixed_noise = false;
    int sched = VD_SCHED_BLOCKING;
    int reuse = 0;
    bool start_enabled = true;
    bool split = false;
    bool stats = false;
    int init_delay_ms = 0;
    bool delay_explicit = false;
    int dump_frame = -1;
    bool hdr10 = false;
    float white_nits = 0.0f;
};

FILE* g_loader_log = nullptr;

void lprint(bool is_err, const char* fmt, ...)
{
    char msg[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, args);
    va_end(args);
    std::fputs(msg, is_err ? stderr : stdout);
    if (g_loader_log) {
        std::fputs(msg, g_loader_log);
        std::fflush(g_loader_log);
    }
}

const char* kUsage =
    "usage: dlss5 [options] [-- <game args...>]\n"
    "  --game nte|sp        preset for Neverness to Everness (HTGame.exe) or Silver Palace\n"
    "  --target name.exe    target process executable name (repeatable; default: both games)\n"
    "  --launch path|auto   launch the game executable directly (omit for XXMI Manual mode)\n"
    "  --shell              use ShellExecuteW instead of CreateProcessW when launching\n"
    "  --suspended          start suspended and inject before resuming (with --launch --mode direct)\n"
    "  --parent path.exe    spawn suspended parent & spoof parent process (XXMI EFMI pattern)\n"
    "  --mode hook|direct   injection mode: hook (SetWindowsHookEx, default) or direct (CreateRemoteThread)\n"
    "  --delay ms           in-DLL init delay before D3D12 hooking (default 0)\n"
    "  --timeout s          max seconds to wait for target process / injection (default 60)\n"
    "  --elevate            relaunch elevated via UAC (needed when official launcher runs as Admin)\n"
    "  --no-window          hide the elevated console window when used with --elevate\n"
    "  --follow             after injection, keep tailing voltanr_hook.log until exit or Ctrl+C\n"
    "  --no-wait-ready      exit immediately after injection/unhook without waiting for engine init\n"
    "  --dll path           path to voltanr_hook.dll (default: next to dlss5.exe)\n"
    "  --reshade path       inject external ReShade binary (e.g. ReShade64.asi) via DIRECT LoadLibraryW\n"
    "  --pack file          model pack (default: vdlss_small.pack next to exe or ..\\packs)\n"
    "  --log file           hook log file path (default: voltanr_hook.log next to DLL)\n"
    "  --size WxH           processing resolution (default: automatic up to --max-height)\n"
    "  --max-height n       limit of automatic resolution choice (default 1080)\n"
    "  --temporal zero|off  temporal history mode (default: zero)\n"
    "  --style name|v       standard (default), natural, cinematic, or raw normalized float\n"
    "  --tone v             local tone strength (default 1.0)\n"
    "  --structure v        local structure strength (default 1.0)\n"
    "  --intensity v        0..1 (default 1.0)\n"
    "  --fixed-noise        same noise pattern every frame\n"
    "  --reuse n            reuse last delta for n frames between full network passes (default 0)\n"
    "  --spin               CUDA spin scheduling\n"
    "  --split              start in split-screen compare\n"
    "  --stats              show on-screen performance statistics\n"
    "  --start-disabled     start switched off (Ctrl+Alt+F10 toggles)\n"
    "  --hdr auto|hdr10     auto (default): HDR as the game declares it; hdr10: a 10-bit back buffer is HDR10\n"
    "                       (for a game that switched HDR on before dlss5 attached to it)\n"
    "  --hdr-white nits     HDR: the brightness of white, the game's paper white (default 203)\n"
    "  --dump dir           diagnostic dump directory\n"
    "  --dump-frame n       auto-dump Nth processed bridge frame (for testing)\n";

std::wstring exe_directory()
{
    wchar_t buf[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring s(buf, n);
    const size_t slash = s.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"." : s.substr(0, slash);
}

std::wstring full_path(const std::wstring& path)
{
    wchar_t buf[MAX_PATH] = {};
    const DWORD n = GetFullPathNameW(path.c_str(), MAX_PATH, buf, nullptr);
    return (n > 0 && n < MAX_PATH) ? std::wstring(buf, n) : path;
}

bool file_exists(const std::wstring& path)
{
    if (path.empty()) return false;
    const DWORD attr = GetFileAttributesW(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring parent_directory(const std::wstring& path)
{
    const size_t slash = path.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"." : path.substr(0, slash);
}

std::wstring quote_arg(const std::wstring& arg)
{
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    size_t backslashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            backslashes++;
        } else if (c == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
            backslashes = 0;
        } else {
            out.append(backslashes, L'\\');
            backslashes = 0;
            out.push_back(c);
        }
    }
    out.append(backslashes * 2, L'\\');
    out.push_back(L'"');
    return out;
}

std::wstring join_args(const std::vector<std::wstring>& args)
{
    std::wstring out;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) out.push_back(L' ');
        out += quote_arg(args[i]);
    }
    return out;
}

bool is_elevated()
{
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    TOKEN_ELEVATION elev{};
    DWORD size = 0;
    const BOOL ok = GetTokenInformation(token, TokenElevation, &elev, sizeof(elev), &size);
    CloseHandle(token);
    return ok && elev.TokenIsElevated != 0;
}

bool relaunch_elevated(int argc, wchar_t** argv, const std::wstring& log_path, bool no_window)
{
    wchar_t self_path[MAX_PATH] = {};
    if (!GetModuleFileNameW(nullptr, self_path, MAX_PATH)) return false;
    std::vector<std::wstring> forwarded;
    for (int i = 1; i < argc; ++i) {
        if (_wcsicmp(argv[i], L"--elevate") == 0) continue;
        forwarded.emplace_back(argv[i]);
    }
    const std::wstring params = join_args(forwarded);
    const std::wstring dir = exe_directory();
    const std::wstring loader_log = parent_directory(log_path) + L"\\dlss5_loader.log";
    DeleteFileW(loader_log.c_str());
    DeleteFileW(log_path.c_str());

    hook_ipc::CrossIlSecurity sec;
    HANDLE cancel_event = CreateEventW(sec.get(), TRUE, FALSE, kCancelEventName);
    if (cancel_event) ResetEvent(cancel_event);

    SHELLEXECUTEINFOW sei{};
    sei.cbSize = sizeof(sei);
    sei.fMask = SEE_MASK_NOCLOSEPROCESS;
    sei.lpVerb = L"runas";
    sei.lpFile = self_path;
    sei.lpParameters = params.c_str();
    sei.lpDirectory = dir.c_str();
    sei.nShow = no_window ? SW_HIDE : SW_SHOWNORMAL;
    std::printf("relaunching elevated: %ls %ls\n", self_path, params.c_str());
    if (!ShellExecuteExW(&sei)) {
        std::fprintf(stderr, "UAC elevation refused or failed (error %lu)\n", GetLastError());
        if (cancel_event) CloseHandle(cancel_event);
        return false;
    }
    if (!sei.hProcess) {
        std::printf("elevated process started (no handle returned)\n");
        if (cancel_event) CloseHandle(cancel_event);
        return true;
    }

    std::printf("elevated process started (PID %lu); mirroring logs...\n", GetProcessId(sei.hProcess));
    long long loader_off = 0, hook_off = 0;
    auto mirror = [](const std::wstring& path, long long& offset) {
        FILE* f = _wfopen(path.c_str(), L"rb");
        if (!f) return;
        _fseeki64(f, 0, SEEK_END);
        const long long size = _ftelli64(f);
        if (size > offset) {
            _fseeki64(f, offset, SEEK_SET);
            char buf[4096];
            size_t n = 0;
            while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
                std::fwrite(buf, 1, n, stdout);
                offset += static_cast<long long>(n);
            }
            std::fflush(stdout);
        }
        std::fclose(f);
    };

    while (WaitForSingleObject(sei.hProcess, 150) == WAIT_TIMEOUT) {
        mirror(loader_log, loader_off);
        mirror(log_path, hook_off);
    }
    mirror(loader_log, loader_off);
    mirror(log_path, hook_off);
    DWORD exit_code = 0;
    GetExitCodeProcess(sei.hProcess, &exit_code);
    CloseHandle(sei.hProcess);
    if (cancel_event) CloseHandle(cancel_event);
    std::printf("elevated dlss5 exited with code %lu\n", exit_code);
    return exit_code == 0;
}

void enable_debug_privilege()
{
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) return;
    LUID luid{};
    if (LookupPrivilegeValueW(nullptr, SE_DEBUG_NAME, &luid)) {
        TOKEN_PRIVILEGES tp{};
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Luid = luid;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), nullptr, nullptr);
    }
    CloseHandle(token);
}

// XXMI-style registry MuiCache + known-path lookup for --game nte / sp --launch auto.
std::wstring detect_game_exe(const std::wstring& preset)
{
    std::vector<std::wstring> known;
    std::wstring exe_name;
    if (_wcsicmp(preset.c_str(), L"nte") == 0) {
        exe_name = L"HTGame.exe";
        known = {
            L"D:\\Neverness To Everness\\Client\\WindowsNoEditor\\HT\\Binaries\\Win64\\HTGame.exe",
            L"C:\\Program Files\\Neverness To Everness\\Client\\WindowsNoEditor\\HT\\Binaries\\Win64\\HTGame.exe",
        };
    } else if (_wcsicmp(preset.c_str(), L"sp") == 0) {
        exe_name = L"SilverPalaceClient-Win64-Shipping.exe";
        known = {
            L"D:\\SilverPalaceLauncherGlobal\\Silver Palace\\SilverPalace\\Binaries\\Win64\\SilverPalaceClient-Win64-Shipping.exe",
            L"C:\\Program Files\\SilverPalaceLauncherGlobal\\Silver Palace\\SilverPalace\\Binaries\\Win64\\SilverPalaceClient-Win64-Shipping.exe",
        };
    }

    for (const auto& p : known)
        if (file_exists(p)) return p;

    if (!exe_name.empty()) {
        HKEY key = nullptr;
        if (RegOpenKeyExW(HKEY_CURRENT_USER, L"SOFTWARE\\Classes\\Local Settings\\Software\\Microsoft\\Windows\\Shell\\MuiCache", 0, KEY_READ, &key) ==
            ERROR_SUCCESS) {
            wchar_t name[1024];
            for (DWORD i = 0;; ++i) {
                DWORD name_len = 1024;
                if (RegEnumValueW(key, i, name, &name_len, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) break;
                std::wstring s(name, name_len);
                const size_t pos = s.find(exe_name);
                if (pos != std::wstring::npos) {
                    const std::wstring candidate = s.substr(0, pos + exe_name.size());
                    if (file_exists(candidate)) {
                        RegCloseKey(key);
                        return candidate;
                    }
                }
            }
            RegCloseKey(key);
        }
    }
    return L"";
}

// --------------------------------------------------------------------------------------- Process & window lookup

struct FoundProcess {
    DWORD pid = 0;
    std::wstring exe;
};

FoundProcess find_running_target(const std::vector<std::wstring>& targets)
{
    FoundProcess found;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return found;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    if (Process32FirstW(snap, &pe)) {
        do {
            for (const auto& t : targets) {
                if (_wcsicmp(pe.szExeFile, t.c_str()) == 0) {
                    found.pid = pe.th32ProcessID;
                    found.exe = pe.szExeFile;
                    CloseHandle(snap);
                    return found;
                }
            }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return found;
}

bool is_pid_alive(DWORD pid)
{
    if (!pid) return false;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    bool alive = false;
    if (Process32FirstW(snap, &pe)) {
        do {
            if (pe.th32ProcessID == pid) {
                alive = true;
                break;
            }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return alive;
}

struct WindowMatch {
    DWORD pid = 0;
    HWND hwnd = nullptr;
    DWORD tid = 0;
    bool require_visible = true;
};

BOOL CALLBACK enum_windows_for_pid(HWND hwnd, LPARAM lp)
{
    auto* m = reinterpret_cast<WindowMatch*>(lp);
    DWORD pid = 0;
    const DWORD tid = GetWindowThreadProcessId(hwnd, &pid);
    if (pid != m->pid) return TRUE;
    if (m->require_visible && (!IsWindowVisible(hwnd) || IsIconic(hwnd))) return TRUE;
    m->hwnd = hwnd;
    m->tid = tid;
    return FALSE;
}

WindowMatch find_window_for_pid(DWORD pid, bool require_visible)
{
    WindowMatch m{};
    m.pid = pid;
    m.require_visible = require_visible;
    EnumWindows(&enum_windows_for_pid, reinterpret_cast<LPARAM>(&m));
    return m;
}

// --------------------------------------------------------------------------------------- Process launch (XXMI style)

struct LaunchedProcess {
    DWORD pid = 0;
    HANDLE process = nullptr;
    HANDLE thread = nullptr;
    HANDLE dummy_parent = nullptr;

    void resume()
    {
        if (thread) {
            ResumeThread(thread);
            CloseHandle(thread);
            thread = nullptr;
        }
    }

    void stop_dummy_parent()
    {
        if (dummy_parent) {
            TerminateProcess(dummy_parent, 0);
            CloseHandle(dummy_parent);
            dummy_parent = nullptr;
        }
    }

    void close()
    {
        if (thread) {
            CloseHandle(thread);
            thread = nullptr;
        }
        if (process) {
            CloseHandle(process);
            process = nullptr;
        }
        stop_dummy_parent();
    }

    ~LaunchedProcess() { close(); }
};

bool launch_game(const LoaderOptions& opt, LaunchedProcess& out)
{
    const std::wstring exe = full_path(opt.launch_exe);
    if (!file_exists(exe)) {
        std::fprintf(stderr, "launch executable not found: %ls\n", exe.c_str());
        return false;
    }
    const std::wstring work_dir = parent_directory(exe);
    const std::wstring args_str = join_args(opt.launch_args);

    if (opt.use_shell) {
        std::printf("launching via ShellExecuteW: %ls\n", exe.c_str());
        const INT_PTR rc = reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", exe.c_str(), args_str.c_str(), work_dir.c_str(), SW_SHOWNORMAL));
        if (rc <= 32) {
            std::fprintf(stderr, "ShellExecuteW failed (code %lld)\n", static_cast<long long>(rc));
            return false;
        }
        return true;
    }

    // Optional XXMI EFMI parent-process override (suspended_process.py).
    if (!opt.parent_exe.empty()) {
        const std::wstring parent = full_path(opt.parent_exe);
        if (!file_exists(parent)) {
            std::fprintf(stderr, "parent executable not found: %ls\n", parent.c_str());
            return false;
        }
        STARTUPINFOW psi{};
        psi.cb = sizeof(psi);
        PROCESS_INFORMATION ppi{};
        std::wstring pcmd = quote_arg(parent);
        if (!CreateProcessW(parent.c_str(), pcmd.data(), nullptr, nullptr, FALSE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                            nullptr, parent_directory(parent).c_str(), &psi, &ppi)) {
            std::fprintf(stderr, "CreateProcessW(parent) failed: %lu\n", GetLastError());
            return false;
        }
        CloseHandle(ppi.hThread);
        out.dummy_parent = ppi.hProcess;

        SIZE_T attr_size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
        std::vector<unsigned char> attr_buf(attr_size);
        auto* attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
        if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size) ||
            !UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_PARENT_PROCESS, &out.dummy_parent, sizeof(HANDLE), nullptr, nullptr)) {
            std::fprintf(stderr, "UpdateProcThreadAttribute(PARENT_PROCESS) failed: %lu\n", GetLastError());
            return false;
        }

        STARTUPINFOEXW siex{};
        siex.StartupInfo.cb = sizeof(siex);
        siex.lpAttributeList = attr_list;
        PROCESS_INFORMATION pi{};
        std::wstring cmdline = quote_arg(exe);
        if (!args_str.empty()) cmdline += L" " + args_str;
        const DWORD flags = CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT;
        std::printf("launching with parent override (%ls): %ls\n", hook_ipc::basename_of(parent.c_str()), exe.c_str());
        const BOOL ok = CreateProcessW(exe.c_str(), cmdline.data(), nullptr, nullptr, FALSE, flags, nullptr, work_dir.c_str(), &siex.StartupInfo, &pi);
        DeleteProcThreadAttributeList(attr_list);
        if (!ok) {
            std::fprintf(stderr, "CreateProcessW(with parent) failed: %lu\n", GetLastError());
            return false;
        }
        out.pid = pi.dwProcessId;
        out.process = pi.hProcess;
        out.thread = pi.hThread;
        if (!opt.suspended) out.resume();
        return true;
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring cmdline = quote_arg(exe);
    if (!args_str.empty()) cmdline += L" " + args_str;
    const DWORD flags = opt.suspended ? CREATE_SUSPENDED : 0;
    std::printf("launching%s: %ls\n", opt.suspended ? " (suspended)" : "", exe.c_str());
    if (!CreateProcessW(exe.c_str(), cmdline.data(), nullptr, nullptr, FALSE, flags, nullptr, work_dir.c_str(), &si, &pi)) {
        std::fprintf(stderr, "CreateProcessW failed: %lu\n", GetLastError());
        return false;
    }
    out.pid = pi.dwProcessId;
    out.process = pi.hProcess;
    out.thread = pi.hThread;
    if (!opt.suspended) {
        CloseHandle(out.thread);
        out.thread = nullptr;
    }
    return true;
}

// --------------------------------------------------------------------------------------- Injection: HOOK mode

struct HookGuard {
    HHOOK global_cbt = nullptr;
    HHOOK targeted_getmsg = nullptr;
    HMODULE dll = nullptr;

    void unhook()
    {
        if (targeted_getmsg) {
            UnhookWindowsHookEx(targeted_getmsg);
            targeted_getmsg = nullptr;
        }
        if (global_cbt) {
            UnhookWindowsHookEx(global_cbt);
            global_cbt = nullptr;
        }
        if (dll) {
            FreeLibrary(dll);
            dll = nullptr;
        }
    }

    ~HookGuard() { unhook(); }
};

bool run_hook_mode(const LoaderOptions& opt, HANDLE inject_event, const hook_ipc::HookSharedState* shared, LaunchedProcess& launched)
{
    HookGuard guard;
    guard.dll = LoadLibraryW(opt.dll_path.c_str());
    if (!guard.dll) {
        std::fprintf(stderr, "LoadLibraryW(%ls) failed: %lu\n", opt.dll_path.c_str(), GetLastError());
        return false;
    }

    auto cbt_proc = reinterpret_cast<HOOKPROC>(reinterpret_cast<void*>(GetProcAddress(guard.dll, "VoltaCBTProc")));
    auto getmsg_proc = reinterpret_cast<HOOKPROC>(reinterpret_cast<void*>(GetProcAddress(guard.dll, "VoltaGetMsgProc")));
    if (!cbt_proc || !getmsg_proc) {
        std::fprintf(stderr, "voltanr_hook.dll is missing exported hook procedures (VoltaCBTProc / VoltaGetMsgProc)\n");
        return false;
    }

    // If a target process is already running with a window and we aren't launching a new one,
    // prefer a targeted WH_GETMESSAGE hook on that thread (zero system-wide desktop hook).
    bool targeted = false;
    if (opt.launch_exe.empty()) {
        const FoundProcess existing = find_running_target(opt.targets);
        if (existing.pid) {
            WindowMatch wm = find_window_for_pid(existing.pid, true);
            if (!wm.hwnd) wm = find_window_for_pid(existing.pid, false);
            if (wm.hwnd && wm.tid) {
                guard.targeted_getmsg = SetWindowsHookExW(WH_GETMESSAGE, getmsg_proc, guard.dll, wm.tid);
                if (guard.targeted_getmsg) {
                    targeted = true;
                    std::printf("target %ls (PID %lu) already running: installed targeted WH_GETMESSAGE hook on tid %lu\n",
                                existing.exe.c_str(), existing.pid, wm.tid);
                    PostMessageW(wm.hwnd, WM_NULL, 0, 0);
                }
            }
        }
    }

    if (!targeted) {
        guard.global_cbt = SetWindowsHookExW(WH_CBT, cbt_proc, guard.dll, 0);
        if (!guard.global_cbt) {
            std::fprintf(stderr, "SetWindowsHookExW(WH_CBT) failed: %lu\n", GetLastError());
            return false;
        }
        std::printf("armed WH_CBT hook for:");
        for (const auto& t : opt.targets) std::printf(" %ls", t.c_str());
        std::printf("\n");
    }

    if (!opt.launch_exe.empty()) {
        if (!launch_game(opt, launched)) {
            guard.unhook();
            return false;
        }
    } else if (!targeted) {
        std::printf("waiting up to %d s for the game to start (launch it from the official launcher now; Ctrl+C to cancel)...\n",
                    opt.timeout_s);
    }

    // Pump messages while waiting for Local\VoltaNRHookEvent so Windows hook delivery never stalls the desktop.
    const ULONGLONG deadline = GetTickCount64() + static_cast<ULONGLONG>(opt.timeout_s) * 1000ULL;
    ULONGLONG last_nudge = GetTickCount64();
    bool injected = false;
    while (!g_interrupted.load(std::memory_order_acquire)) {
        const ULONGLONG now = GetTickCount64();
        if (now >= deadline) break;
        const DWORD slice = static_cast<DWORD>(std::min<ULONGLONG>(100, deadline - now));
        const DWORD wait = MsgWaitForMultipleObjects(1, &inject_event, FALSE, slice, QS_ALLINPUT);
        if (wait == WAIT_OBJECT_0) {
            injected = true;
            break;
        }
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        // If a target window already exists and hasn't triggered WH_CBT yet, nudge it with targeted WH_GETMESSAGE + WM_NULL.
        if (!guard.targeted_getmsg && now - last_nudge >= 500) {
            last_nudge = now;
            const FoundProcess fp = find_running_target(opt.targets);
            if (fp.pid) {
                WindowMatch wm = find_window_for_pid(fp.pid, true);
                if (!wm.hwnd) wm = find_window_for_pid(fp.pid, false);
                if (wm.hwnd && wm.tid) {
                    guard.targeted_getmsg = SetWindowsHookExW(WH_GETMESSAGE, getmsg_proc, guard.dll, wm.tid);
                    if (guard.targeted_getmsg) {
                        PostMessageW(wm.hwnd, WM_NULL, 0, 0);
                    }
                }
            }
        }
    }

    guard.unhook();
    std::printf("unhooked global/targeted Windows hook\n");

    if (g_interrupted.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "cancelled by user\n");
        return false;
    }
    if (!injected) {
        std::fprintf(stderr, "timed out after %d s waiting for injection\n", opt.timeout_s);
        if (!is_elevated()) {
            std::fprintf(stderr, "hint: if the game was launched by an elevated launcher, rerun dlss5 with --elevate or as Administrator\n");
        }
        return false;
    }

    std::printf("injected into %ls (PID %ld)\n", shared->injected_exe, static_cast<long>(shared->injected_pid));
    return true;
}

// --------------------------------------------------------------------------------------- Injection: DIRECT mode

bool inject_into_handle(HANDLE proc, DWORD pid, const std::wstring& dll_path, HANDLE inject_event, int timeout_ms)
{
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) {
        lprint(true, "direct inject [120]: failed to resolve kernel32.dll\n");
        return false;
    }
    auto pLoadLibraryW = reinterpret_cast<LPTHREAD_START_ROUTINE>(reinterpret_cast<void*>(GetProcAddress(k32, "LoadLibraryW")));
    if (!pLoadLibraryW) {
        lprint(true, "direct inject [130]: failed to resolve LoadLibraryW\n");
        return false;
    }

    const size_t bytes = (dll_path.size() + 1) * sizeof(wchar_t);
    void* remote = VirtualAllocEx(proc, nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!remote) {
        lprint(true, "direct inject [200]: VirtualAllocEx failed for PID %lu (error %lu)\n", pid, GetLastError());
        return false;
    }

    SIZE_T written = 0;
    if (!WriteProcessMemory(proc, remote, dll_path.c_str(), bytes, &written) || written != bytes) {
        lprint(true, "direct inject [300]: WriteProcessMemory failed for PID %lu (error %lu)\n", pid, GetLastError());
        VirtualFreeEx(proc, remote, 0, MEM_RELEASE);
        return false;
    }

    HANDLE thread = CreateRemoteThread(proc, nullptr, 0, pLoadLibraryW, remote, 0, nullptr);
    if (!thread) {
        const DWORD err = GetLastError();
        lprint(true, "direct inject [400]: CreateRemoteThread failed for PID %lu (error %lu)\n", pid, err);
        VirtualFreeEx(proc, remote, 0, MEM_RELEASE);
        return false;
    }

    const DWORD wait = WaitForSingleObject(thread, DWORD(std::max(timeout_ms, 5000)));
    DWORD exit_code = 0;
    GetExitCodeThread(thread, &exit_code);
    CloseHandle(thread);
    VirtualFreeEx(proc, remote, 0, MEM_RELEASE);

    if (wait == WAIT_TIMEOUT) {
        lprint(true, "direct inject [500]: remote LoadLibraryW thread timed out for PID %lu\n", pid);
        return false;
    }
    if (wait != WAIT_OBJECT_0) {
        lprint(true, "direct inject [510]: WaitForSingleObject failed (0x%08lx)\n", wait);
        return false;
    }

    // On x64, GetExitCodeThread only returns the low 32 bits of HMODULE (which can legally be 0),
    // so confirm injection via Local\VoltaNRHookEvent rather than exit_code != 0 alone.
    if (WaitForSingleObject(inject_event, 3000) != WAIT_OBJECT_0) {
        lprint(true, "direct inject [600]: LoadLibraryW returned (low32=0x%08lx) but hook event was not signaled\n", exit_code);
        return false;
    }
    return true;
}

bool run_direct_mode(const LoaderOptions& opt, HANDLE inject_event, const hook_ipc::HookSharedState* shared, LaunchedProcess& launched)
{
    enable_debug_privilege();

    if (!opt.launch_exe.empty()) {
        if (!launch_game(opt, launched)) return false;

        if (opt.suspended && launched.process) {
            lprint(false, "injecting directly into suspended PID %lu...\n", launched.pid);
            const bool ok = inject_into_handle(launched.process, launched.pid, opt.dll_path, inject_event, opt.timeout_s * 1000);
            launched.resume();
            if (!ok) return false;
            lprint(false, "injected into %ls (PID %ld) and resumed\n", shared->injected_exe, static_cast<long>(shared->injected_pid));
            return true;
        }
    } else {
        lprint(false, "waiting up to %d s for target process (DIRECT mode, 10 ms poll):", opt.timeout_s);
        for (const auto& t : opt.targets) lprint(false, " %ls", t.c_str());
        lprint(false, "\n");
    }

    const ULONGLONG deadline = GetTickCount64() + static_cast<ULONGLONG>(opt.timeout_s) * 1000ULL;
    DWORD pid = launched.pid;
    std::wstring exe_name = pid ? std::wstring(hook_ipc::basename_of(opt.launch_exe.c_str())) : L"";

    while (!pid && !g_interrupted.load(std::memory_order_acquire) && GetTickCount64() < deadline) {
        const FoundProcess fp = find_running_target(opt.targets);
        if (fp.pid) {
            pid = fp.pid;
            exe_name = fp.exe;
            break;
        }
        Sleep(10);
    }

    if (g_interrupted.load(std::memory_order_acquire)) {
        lprint(true, "cancelled by user\n");
        return false;
    }
    if (!pid) {
        lprint(true, "direct inject [100]: target process not found within %d s\n", opt.timeout_s);
        return false;
    }

    HANDLE proc = launched.process;
    bool owned_handle = false;
    if (!proc) {
        const DWORD access = PROCESS_CREATE_THREAD | PROCESS_QUERY_INFORMATION | PROCESS_VM_OPERATION | PROCESS_VM_WRITE | PROCESS_VM_READ;
        proc = OpenProcess(access, FALSE, pid);
        if (!proc) {
            const DWORD err = GetLastError();
            lprint(true, "direct inject [100]: OpenProcess(%ls, PID %lu) failed (error %lu)\n", exe_name.c_str(), pid, err);
            if (err == ERROR_ACCESS_DENIED) {
                lprint(true, "hint: ACCESS_DENIED — rerun with --elevate / as Administrator, or anti-cheat stripped handles\n");
            }
            return false;
        }
        owned_handle = true;
    }

    lprint(false, "injecting directly into %ls (PID %lu)...\n", exe_name.c_str(), pid);
    const bool ok = inject_into_handle(proc, pid, opt.dll_path, inject_event, opt.timeout_s * 1000);
    if (owned_handle) CloseHandle(proc);
    if (!ok) {
        lprint(true, "direct inject failed for %ls (PID %lu)\n", exe_name.c_str(), pid);
        return false;
    }

    lprint(false, "injected into %ls (PID %ld)\n", shared->injected_exe, static_cast<long>(shared->injected_pid));
    return true;
}

bool is_module_loaded(DWORD pid, const std::wstring& dll_path)
{
    const wchar_t* base = hook_ipc::basename_of(dll_path.c_str());
    for (int attempt = 0; attempt < 5; ++attempt) {
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
        if (snap == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_BAD_LENGTH) {
                Sleep(10);
                continue;
            }
            return false;
        }
        MODULEENTRY32W me{};
        me.dwSize = sizeof(me);
        bool found = false;
        if (Module32FirstW(snap, &me)) {
            do {
                if (_wcsicmp(me.szExePath, dll_path.c_str()) == 0 || _wcsicmp(me.szModule, base) == 0) {
                    found = true;
                    break;
                }
            } while (Module32NextW(snap, &me));
        }
        CloseHandle(snap);
        return found;
    }
    return false;
}

bool inject_raw_into_handle(HANDLE proc, DWORD pid, const std::wstring& dll_path, int timeout_ms)
{
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) {
        lprint(true, "direct inject [120]: failed to resolve kernel32.dll\n");
        return false;
    }
    auto pLoadLibraryW = reinterpret_cast<LPTHREAD_START_ROUTINE>(reinterpret_cast<void*>(GetProcAddress(k32, "LoadLibraryW")));
    if (!pLoadLibraryW) {
        lprint(true, "direct inject [130]: failed to resolve LoadLibraryW\n");
        return false;
    }

    const size_t bytes = (dll_path.size() + 1) * sizeof(wchar_t);
    void* remote = VirtualAllocEx(proc, nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!remote) {
        lprint(true, "direct inject [200]: VirtualAllocEx failed for PID %lu (error %lu)\n", pid, GetLastError());
        return false;
    }

    SIZE_T written = 0;
    if (!WriteProcessMemory(proc, remote, dll_path.c_str(), bytes, &written) || written != bytes) {
        lprint(true, "direct inject [300]: WriteProcessMemory failed for PID %lu (error %lu)\n", pid, GetLastError());
        VirtualFreeEx(proc, remote, 0, MEM_RELEASE);
        return false;
    }

    HANDLE thread = CreateRemoteThread(proc, nullptr, 0, pLoadLibraryW, remote, 0, nullptr);
    if (!thread) {
        const DWORD err = GetLastError();
        lprint(true, "direct inject [400]: CreateRemoteThread failed for PID %lu (error %lu)\n", pid, err);
        VirtualFreeEx(proc, remote, 0, MEM_RELEASE);
        return false;
    }

    const DWORD wait = WaitForSingleObject(thread, DWORD(std::max(timeout_ms, 10000)));
    DWORD exit_code = 0;
    GetExitCodeThread(thread, &exit_code);
    CloseHandle(thread);
    VirtualFreeEx(proc, remote, 0, MEM_RELEASE);

    if (wait == WAIT_TIMEOUT) {
        lprint(true, "direct inject [500]: remote LoadLibraryW thread timed out for PID %lu\n", pid);
        return false;
    }
    if (wait != WAIT_OBJECT_0) {
        lprint(true, "direct inject [510]: WaitForSingleObject failed (0x%08lx)\n", wait);
        return false;
    }

    const bool loaded = is_module_loaded(pid, dll_path);
    if (!loaded && (exit_code == 0 || (exit_code & 0xFFFFu) != 0)) {
        lprint(true,
               "direct inject [600]: LoadLibraryW failed for %ls (PID %lu, low32=0x%08lx, module_loaded=no); "
               "ensure the game was closed before arming, check .asi name / ReShade.ini, or security/anti-cheat block\n",
               dll_path.c_str(), pid, exit_code);
        return false;
    }
    lprint(false, "LoadLibraryW finished (low32=0x%08lx, module_loaded=%s)\n", exit_code, loaded ? "yes" : "unknown");
    return true;
}

bool run_reshade_direct_mode(const LoaderOptions& opt, LaunchedProcess& launched, DWORD& out_pid, std::wstring& out_exe)
{
    enable_debug_privilege();

    if (!opt.launch_exe.empty()) {
        if (!launch_game(opt, launched)) return false;
        out_pid = launched.pid;
        out_exe = hook_ipc::basename_of(opt.launch_exe.c_str());

        if (opt.suspended && launched.process) {
            lprint(false, "injecting ReShade directly into suspended PID %lu...\n", launched.pid);
            const bool ok = inject_raw_into_handle(launched.process, launched.pid, opt.reshade_path, opt.timeout_s * 1000);
            launched.resume();
            if (!ok) return false;
            lprint(false, "injected ReShade into %ls (PID %lu) and resumed\n", out_exe.c_str(), out_pid);
            return true;
        }
    } else {
        lprint(false, "waiting up to %d s for target process (ReShade DIRECT mode, 10 ms poll):", opt.timeout_s);
        for (const auto& t : opt.targets) lprint(false, " %ls", t.c_str());
        lprint(false, "\n");
    }

    const ULONGLONG deadline = GetTickCount64() + static_cast<ULONGLONG>(opt.timeout_s) * 1000ULL;
    DWORD pid = launched.pid;
    std::wstring exe_name = pid ? std::wstring(hook_ipc::basename_of(opt.launch_exe.c_str())) : L"";

    while (!pid && !is_cancelled() && GetTickCount64() < deadline) {
        const FoundProcess fp = find_running_target(opt.targets);
        if (fp.pid) {
            pid = fp.pid;
            exe_name = fp.exe;
            break;
        }
        wait_or_cancel(10);
    }

    if (is_cancelled()) {
        lprint(true, "cancelled by user\n");
        return false;
    }
    if (!pid) {
        lprint(true, "direct inject [100]: target process not found within %d s\n", opt.timeout_s);
        return false;
    }

    if (opt.delay_explicit && opt.init_delay_ms > 0) {
        lprint(false, "waiting %d ms before injecting ReShade into %ls (PID %lu)...\n", opt.init_delay_ms, exe_name.c_str(), pid);
        Sleep(DWORD(opt.init_delay_ms));
    }

    HANDLE proc = launched.process;
    bool owned_handle = false;
    if (!proc) {
        const DWORD access = PROCESS_CREATE_THREAD | PROCESS_QUERY_INFORMATION | PROCESS_VM_OPERATION | PROCESS_VM_WRITE | PROCESS_VM_READ;
        proc = OpenProcess(access, FALSE, pid);
        if (!proc) {
            const DWORD err = GetLastError();
            lprint(true, "direct inject [100]: OpenProcess(%ls, PID %lu) failed (error %lu)\n", exe_name.c_str(), pid, err);
            if (err == ERROR_ACCESS_DENIED) {
                lprint(true, "hint: ACCESS_DENIED — rerun with --elevate / as Administrator, or anti-cheat stripped handles\n");
            }
            return false;
        }
        owned_handle = true;
    }

    lprint(false, "injecting ReShade directly into %ls (PID %lu)...\n", exe_name.c_str(), pid);
    const bool ok = inject_raw_into_handle(proc, pid, opt.reshade_path, opt.timeout_s * 1000);
    if (owned_handle) CloseHandle(proc);
    if (!ok) {
        lprint(true, "ReShade direct inject failed for %ls (PID %lu)\n", exe_name.c_str(), pid);
        return false;
    }

    out_pid = pid;
    out_exe = exe_name;
    lprint(false, "injected ReShade into %ls (PID %lu)\n", out_exe.c_str(), out_pid);
    return true;
}

void tail_new_log_bytes(const std::wstring& log_path, long long& offset);

bool wait_post_reshade(const LoaderOptions& opt, DWORD pid, LaunchedProcess& launched)
{
    long long log_offset = 0;

    if (launched.dummy_parent) {
        const ULONGLONG win_deadline = GetTickCount64() + 15000ULL;
        while (!g_interrupted.load(std::memory_order_acquire) && GetTickCount64() < win_deadline) {
            if (find_window_for_pid(pid, true).hwnd) break;
            if (!is_pid_alive(pid)) break;
            Sleep(200);
        }
        launched.stop_dummy_parent();
    }

    if (opt.follow) {
        lprint(false, "following %ls (Ctrl+C to detach; game keeps running)...\n", opt.log_path.c_str());
        while (!is_cancelled() && is_pid_alive(pid)) {
            tail_new_log_bytes(opt.log_path, log_offset);
            wait_or_cancel(150);
        }
        tail_new_log_bytes(opt.log_path, log_offset);
        return true;
    }

    bool ok = true;
    if (opt.wait_ready) {
        const ULONGLONG ready_deadline = GetTickCount64() + static_cast<ULONGLONG>(std::min(std::max(opt.timeout_s, 15), 90)) * 1000ULL;
        bool saw_log = false;
        while (!is_cancelled() && GetTickCount64() < ready_deadline) {
            if (file_exists(opt.log_path)) {
                saw_log = true;
                tail_new_log_bytes(opt.log_path, log_offset);
                FILE* f = _wfopen(opt.log_path.c_str(), L"rb");
                if (f) {
                    std::string buf;
                    char chunk[4096];
                    size_t n = 0;
                    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) buf.append(chunk, n);
                    std::fclose(f);
                    if (buf.find("Skipping swap chain") != std::string::npos) {
                        ok = false;
                        break;
                    }
                    if (buf.find("[Volta DLSS 5] attached to") != std::string::npos ||
                        buf.find("Finished exiting.") != std::string::npos) {
                        break;
                    }
                }
            }
            if (!is_pid_alive(pid)) break;
            wait_or_cancel(150);
        }
        tail_new_log_bytes(opt.log_path, log_offset);
        if (is_cancelled()) {
            lprint(true, "cancelled by user\n");
            ok = false;
        } else if (!saw_log) {
            lprint(true, "warning: ReShade.log did not appear at %ls\n", opt.log_path.c_str());
            ok = false;
        }
    }
    return ok;
}

// --------------------------------------------------------------------------------------- Status wait & log tail

void tail_new_log_bytes(const std::wstring& log_path, long long& offset)
{
    FILE* f = _wfopen(log_path.c_str(), L"rb");
    if (!f) return;
    _fseeki64(f, 0, SEEK_END);
    const long long size = _ftelli64(f);
    if (size > offset) {
        _fseeki64(f, offset, SEEK_SET);
        char buf[4096];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
            std::fwrite(buf, 1, n, stdout);
            offset += static_cast<long long>(n);
        }
        std::fflush(stdout);
    }
    std::fclose(f);
}

bool wait_post_injection(const LoaderOptions& opt, const hook_ipc::HookSharedState* shared, LaunchedProcess& launched)
{
    const DWORD pid = static_cast<DWORD>(shared->injected_pid);
    long long log_offset = 0;
    LONG last_flags = 0;

    auto print_flag_transitions = [&]() {
        const LONG flags = shared->status_flags;
        const LONG added = flags & ~last_flags;
        if (added & hook_ipc::kStatusHooksInstalled) std::printf("status: D3D12/DXGI hooks installed\n");
        if (added & hook_ipc::kStatusEngineReady) std::printf("status: DLSS 5 engine ready\n");
        if (added & hook_ipc::kStatusBridgeActive) std::printf("status: D3D12 bridge %s\n", shared->last_status);
        if (added & hook_ipc::kStatusFailed) std::fprintf(stderr, "status: FAILED - %s\n", shared->last_status);
        last_flags = flags;
    };

    // Wait briefly until hooks + engine are initialized (or failure / process exit).
    if (opt.wait_ready || opt.follow) {
        const ULONGLONG ready_deadline = GetTickCount64() + static_cast<ULONGLONG>(std::max(opt.timeout_s, 15)) * 1000ULL;
        const LONG want = hook_ipc::kStatusHooksInstalled | hook_ipc::kStatusEngineReady;
        while (!g_interrupted.load(std::memory_order_acquire) && GetTickCount64() < ready_deadline) {
            print_flag_transitions();
            if (opt.follow) tail_new_log_bytes(opt.log_path, log_offset);
            if (last_flags & hook_ipc::kStatusFailed) break;
            if ((last_flags & want) == want) break;
            if (!is_pid_alive(pid)) break;
            Sleep(50);
        }
        print_flag_transitions();
    }

    // Stop dummy parent process once game window is up (XXMI EFMI pattern).
    if (launched.dummy_parent) {
        const ULONGLONG win_deadline = GetTickCount64() + 15000ULL;
        while (!g_interrupted.load(std::memory_order_acquire) && GetTickCount64() < win_deadline) {
            if (find_window_for_pid(pid, true).hwnd) break;
            if (!is_pid_alive(pid)) break;
            Sleep(200);
        }
        launched.stop_dummy_parent();
    }

    if (opt.follow) {
        std::printf("following %ls (Ctrl+C to detach; game keeps running)...\n", opt.log_path.c_str());
        while (!g_interrupted.load(std::memory_order_acquire) && is_pid_alive(pid)) {
            print_flag_transitions();
            tail_new_log_bytes(opt.log_path, log_offset);
            Sleep(150);
        }
        tail_new_log_bytes(opt.log_path, log_offset);
    }

    return (shared->status_flags & hook_ipc::kStatusFailed) == 0;
}

// --------------------------------------------------------------------------------------- CLI parsing

bool parse_options(int argc, wchar_t** argv, LoaderOptions& opt)
{
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        if (a == L"--") {
            for (int j = i + 1; j < argc; ++j) opt.launch_args.emplace_back(argv[j]);
            break;
        }
        auto value = [&]() -> const wchar_t* { return i + 1 < argc ? argv[++i] : L""; };
        if (a == L"--help" || a == L"-h") {
            return false;
        } else if (a == L"--game") {
            opt.game_preset = value();
        } else if (a == L"--target") {
            opt.targets.emplace_back(value());
        } else if (a == L"--launch") {
            opt.launch_exe = value();
        } else if (a == L"--shell") {
            opt.use_shell = true;
        } else if (a == L"--suspended") {
            opt.suspended = true;
        } else if (a == L"--parent") {
            opt.parent_exe = value();
        } else if (a == L"--mode") {
            const std::wstring m = value();
            opt.mode_explicit = true;
            if (_wcsicmp(m.c_str(), L"hook") == 0) opt.mode = InjectMode::Hook;
            else if (_wcsicmp(m.c_str(), L"direct") == 0) opt.mode = InjectMode::Direct;
            else {
                std::fprintf(stderr, "unknown --mode %ls (expected hook or direct)\n", m.c_str());
                return false;
            }
        } else if (a == L"--delay") {
            opt.init_delay_ms = _wtoi(value());
            opt.delay_explicit = true;
        } else if (a == L"--timeout") {
            opt.timeout_s = std::max(1, _wtoi(value()));
        } else if (a == L"--elevate") {
            opt.elevate = true;
        } else if (a == L"--no-window") {
            opt.no_window = true;
        } else if (a == L"--follow" || a == L"--wait") {
            opt.follow = true;
        } else if (a == L"--no-wait-ready") {
            opt.wait_ready = false;
        } else if (a == L"--dll") {
            opt.dll_path = value();
        } else if (a == L"--reshade") {
            opt.reshade_path = value();
        } else if (a == L"--pack") {
            opt.pack_path = value();
        } else if (a == L"--log") {
            opt.log_path = value();
        } else if (a == L"--size") {
            if (swscanf(value(), L"%dx%d", &opt.width, &opt.height) != 2) return false;
        } else if (a == L"--max-height") {
            opt.max_height = _wtoi(value());
        } else if (a == L"--temporal") {
            opt.temporal = _wcsicmp(value(), L"off") == 0 ? VD_TEMPORAL_OFF : VD_TEMPORAL_ZERO;
        } else if (a == L"--style") {
            const wchar_t* v = value();
            if (_wcsicmp(v, L"standard") == 0) opt.style = 0.0f;
            else if (_wcsicmp(v, L"natural") == 0) opt.style = 1.0f / 128.0f;
            else if (_wcsicmp(v, L"cinematic") == 0) opt.style = 2.0f / 128.0f;
            else opt.style = float(_wtof(v));
        } else if (a == L"--tone") {
            opt.tone = float(_wtof(value()));
        } else if (a == L"--structure") {
            opt.structure = float(_wtof(value()));
        } else if (a == L"--intensity") {
            opt.intensity = float(_wtof(value()));
        } else if (a == L"--fixed-noise") {
            opt.fixed_noise = true;
        } else if (a == L"--reuse") {
            opt.reuse = std::max(0, _wtoi(value()));
        } else if (a == L"--spin") {
            opt.sched = VD_SCHED_SPIN;
        } else if (a == L"--split") {
            opt.split = true;
        } else if (a == L"--stats") {
            opt.stats = true;
        } else if (a == L"--start-disabled") {
            opt.start_enabled = false;
        } else if (a == L"--hdr") {
            const wchar_t* v = value();
            if (_wcsicmp(v, L"hdr10") == 0) opt.hdr10 = true;
            else if (_wcsicmp(v, L"auto") == 0) opt.hdr10 = false;
            else return false;
        } else if (a == L"--hdr-white") {
            opt.white_nits = float(_wtof(value()));
        } else if (a == L"--dump") {
            opt.dump_dir = value();
        } else if (a == L"--dump-frame") {
            opt.dump_frame = _wtoi(value());
        } else {
            std::fprintf(stderr, "unknown option %ls\n", a.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

int wmain(int argc, wchar_t** argv)
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    LoaderOptions opt;
    if (!parse_options(argc, argv, opt)) {
        std::fputs(kUsage, stderr);
        return 2;
    }

    if (opt.elevate && !is_elevated()) {
        std::printf("requesting UAC elevation...\n");
        std::wstring log_path;
        if (!opt.log_path.empty()) {
            log_path = full_path(opt.log_path);
        } else if (!opt.reshade_path.empty()) {
            log_path = parent_directory(full_path(opt.reshade_path)) + L"\\ReShade.log";
        } else {
            log_path = exe_directory() + L"\\voltanr_hook.log";
        }
        return relaunch_elevated(argc, argv, log_path, opt.no_window) ? 0 : 1;
    }

    // Apply presets & default targets (nte / sp are UE + ACE games -> XXMI WWMI/EFMI default: DIRECT + 500ms delay).
    if (!opt.game_preset.empty()) {
        if (_wcsicmp(opt.game_preset.c_str(), L"nte") == 0) {
            if (opt.targets.empty()) {
                opt.targets = {L"HTGame.exe", L"HT-Win64-Shipping.exe"};
            }
            if (!opt.mode_explicit) opt.mode = InjectMode::Direct;
            if (!opt.delay_explicit) opt.init_delay_ms = 500;
        } else if (_wcsicmp(opt.game_preset.c_str(), L"sp") == 0) {
            if (opt.targets.empty()) {
                opt.targets = {L"SilverPalaceClient-Win64-Shipping.exe"};
            }
            if (!opt.mode_explicit) opt.mode = InjectMode::Direct;
            if (!opt.delay_explicit) opt.init_delay_ms = 500;
        } else {
            std::fprintf(stderr, "unknown --game preset %ls (expected nte or sp)\n", opt.game_preset.c_str());
            return 2;
        }
    }

    if (_wcsicmp(opt.launch_exe.c_str(), L"auto") == 0) {
        opt.launch_exe = detect_game_exe(opt.game_preset);
        if (opt.launch_exe.empty()) {
            std::fprintf(stderr, "could not autodetect executable for --game %ls; pass --launch <full path>\n", opt.game_preset.c_str());
            return 1;
        }
    }

    if (!opt.launch_exe.empty() && opt.targets.empty()) {
        opt.targets.emplace_back(hook_ipc::basename_of(opt.launch_exe.c_str()));
    }
    if (opt.targets.empty()) {
        opt.targets = {L"HTGame.exe", L"HT-Win64-Shipping.exe", L"SilverPalaceClient-Win64-Shipping.exe"};
    }

    const std::wstring here = exe_directory();
    if (!opt.reshade_path.empty()) {
        opt.reshade_path = full_path(opt.reshade_path);
        if (!file_exists(opt.reshade_path)) {
            std::fprintf(stderr, "ReShade binary not found: %ls\n", opt.reshade_path.c_str());
            return 1;
        }
        if (opt.mode_explicit && opt.mode != InjectMode::Direct) {
            std::fprintf(stderr, "--reshade requires --mode direct (ReShade does not export VoltaCBTProc)\n");
            return 2;
        }
        opt.mode = InjectMode::Direct;

        const wchar_t* rbase = hook_ipc::basename_of(opt.reshade_path.c_str());
        if (_wcsicmp(rbase, L"d3d12.dll") == 0 || _wcsicmp(rbase, L"dxgi.dll") == 0 || _wcsicmp(rbase, L"ReShade64.dll") == 0) {
            std::fprintf(stderr,
                         "warning: external DX12 injection of '%ls' usually fails (d3d12.dll/dxgi.dll defer System32 hooks; "
                         "ReShade64.dll checks <game_dir>\\ReShade.ini). Rename to ReShade64.asi instead.\n",
                         rbase);
        }

        if (opt.log_path.empty()) opt.log_path = parent_directory(opt.reshade_path) + L"\\ReShade.log";
        opt.log_path = full_path(opt.log_path);
        DeleteFileW(opt.log_path.c_str());
        const std::wstring loader_log_path = parent_directory(opt.log_path) + L"\\dlss5_loader.log";
        g_loader_log = _wfopen(loader_log_path.c_str(), L"wb");
        lprint(false, "elevated: %s | mode: reshade direct (CreateRemoteThread) | delay: %d ms\n",
               is_elevated() ? "yes" : "no", opt.delay_explicit ? opt.init_delay_ms : 0);
        lprint(false, "reshade: %ls | log: %ls\n", opt.reshade_path.c_str(), opt.log_path.c_str());

        if (!is_elevated() && opt.launch_exe.empty()) {
            bool official_admin_game = false;
            for (const auto& t : opt.targets) {
                if (_wcsicmp(t.c_str(), L"HTGame.exe") == 0 || _wcsicmp(t.c_str(), L"SilverPalaceClient-Win64-Shipping.exe") == 0)
                    official_admin_game = true;
            }
            if (official_admin_game) {
                lprint(false,
                       "warning: running without Administrator rights. Official launchers run elevated, so Windows UIPI may block "
                       "injection — pass --elevate or run from an Admin terminal.\n");
            }
        }

        SetConsoleCtrlHandler(&console_ctrl_handler, TRUE);
        hook_ipc::CrossIlSecurity cancel_sec;
        g_cancel_event = CreateEventW(cancel_sec.get(), TRUE, FALSE, kCancelEventName);
        if (g_cancel_event && GetLastError() != ERROR_ALREADY_EXISTS) {
            ResetEvent(g_cancel_event);
        }
        HANDLE mutex = CreateMutexW(nullptr, TRUE, hook_ipc::kLoaderMutexName);
        if (!mutex || GetLastError() == ERROR_ALREADY_EXISTS) {
            lprint(true, "another instance of dlss5 is already running\n");
            if (mutex) CloseHandle(mutex);
            if (g_cancel_event) { CloseHandle(g_cancel_event); g_cancel_event = nullptr; }
            if (g_loader_log) { std::fclose(g_loader_log); g_loader_log = nullptr; }
            return 1;
        }

        LaunchedProcess launched;
        DWORD injected_pid = 0;
        std::wstring injected_exe;
        const bool injected = run_reshade_direct_mode(opt, launched, injected_pid, injected_exe);
        bool ok = false;
        if (injected) {
            ok = wait_post_reshade(opt, injected_pid, launched);
            lprint(false, "ReShade overlay: Home | Volta DLSS 5 hotkeys (Ctrl+Alt+): F10 on/off | F11 split | F7 stats | F6 dump\n");
            lprint(false, "ReShade log: %ls\n", opt.log_path.c_str());
        }
        if (g_loader_log) {
            std::fclose(g_loader_log);
            g_loader_log = nullptr;
        }
        if (g_cancel_event) {
            CloseHandle(g_cancel_event);
            g_cancel_event = nullptr;
        }
        CloseHandle(mutex);
        return ok ? 0 : 1;
    }

    if (opt.dll_path.empty()) opt.dll_path = here + L"\\voltanr_hook.dll";
    opt.dll_path = full_path(opt.dll_path);
    if (!file_exists(opt.dll_path)) {
        std::fprintf(stderr, "hook DLL not found: %ls\n", opt.dll_path.c_str());
        return 1;
    }

    if (opt.pack_path.empty()) {
        opt.pack_path = here + L"\\vdlss_small.pack";
        if (!file_exists(opt.pack_path)) opt.pack_path = here + L"\\..\\packs\\vdlss_small.pack";
    }
    opt.pack_path = full_path(opt.pack_path);
    if (!file_exists(opt.pack_path)) {
        std::fprintf(stderr, "model pack not found: %ls\n", opt.pack_path.c_str());
        return 1;
    }

    if (opt.log_path.empty()) opt.log_path = parent_directory(opt.dll_path) + L"\\voltanr_hook.log";
    opt.log_path = full_path(opt.log_path);
    if (opt.dump_dir.empty()) opt.dump_dir = parent_directory(opt.dll_path) + L"\\dump12_hook";
    opt.dump_dir = full_path(opt.dump_dir);

    // Clear stale log before starting so --follow / inspection sees the current session.
    DeleteFileW(opt.log_path.c_str());
    const std::wstring loader_log_path = parent_directory(opt.log_path) + L"\\dlss5_loader.log";
    g_loader_log = _wfopen(loader_log_path.c_str(), L"wb");
    lprint(false, "elevated: %s | delay: %d ms\n", is_elevated() ? "yes" : "no", opt.init_delay_ms);

    // Warn about UIPI when waiting for official-launcher games without admin rights.
    if (!is_elevated() && opt.launch_exe.empty()) {
        bool official_admin_game = false;
        for (const auto& t : opt.targets) {
            if (_wcsicmp(t.c_str(), L"HTGame.exe") == 0 || _wcsicmp(t.c_str(), L"SilverPalaceClient-Win64-Shipping.exe") == 0)
                official_admin_game = true;
        }
        if (official_admin_game) {
            std::printf("warning: running without Administrator rights. Official launchers (NTEGame.exe / SilverPalaceLauncherGlobal.exe) "
                        "run elevated, so Windows UIPI may block hooking/injection — pass --elevate or run from an Admin terminal.\n");
        }
    }

    SetConsoleCtrlHandler(&console_ctrl_handler, TRUE);

    // Single-instance mutex (matching XXMI 3dmloader result == 100).
    HANDLE mutex = CreateMutexW(nullptr, TRUE, hook_ipc::kLoaderMutexName);
    if (!mutex || GetLastError() == ERROR_ALREADY_EXISTS) {
        std::fprintf(stderr, "another instance of dlss5 is already running\n");
        if (mutex) CloseHandle(mutex);
        return 1;
    }

    hook_ipc::CrossIlSecurity sec;
    HANDLE map = CreateFileMappingW(INVALID_HANDLE_VALUE, sec.get(), PAGE_READWRITE, 0, sizeof(hook_ipc::HookSharedState),
                                    hook_ipc::kConfigMapName);
    if (!map) {
        std::fprintf(stderr, "CreateFileMappingW failed: %lu\n", GetLastError());
        CloseHandle(mutex);
        return 1;
    }
    auto* shared = static_cast<hook_ipc::HookSharedState*>(MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(hook_ipc::HookSharedState)));
    if (!shared) {
        std::fprintf(stderr, "MapViewOfFile failed: %lu\n", GetLastError());
        CloseHandle(map);
        CloseHandle(mutex);
        return 1;
    }

    std::memset(shared, 0, sizeof(*shared));
    shared->magic = hook_ipc::kMagic;
    shared->version = hook_ipc::kVersion;
    shared->target_count = std::min<int>(int(opt.targets.size()), hook_ipc::kMaxTargets);
    for (int i = 0; i < shared->target_count; ++i)
        hook_ipc::copy_wstr(shared->targets[i], 64, opt.targets[size_t(i)].c_str());
    hook_ipc::copy_wstr(shared->pack_path, MAX_PATH, opt.pack_path.c_str());
    hook_ipc::copy_wstr(shared->log_path, MAX_PATH, opt.log_path.c_str());
    hook_ipc::copy_wstr(shared->dump_dir, MAX_PATH, opt.dump_dir.c_str());
    shared->width = opt.width;
    shared->height = opt.height;
    shared->max_height = opt.max_height;
    shared->temporal = opt.temporal;
    shared->intensity = opt.intensity;
    shared->style = opt.style;
    shared->tone = opt.tone;
    shared->structure = opt.structure;
    shared->fixed_noise = opt.fixed_noise ? 1 : 0;
    shared->sched = opt.sched;
    shared->reuse = opt.reuse;
    shared->start_enabled = opt.start_enabled ? 1 : 0;
    shared->split = opt.split ? 1 : 0;
    shared->stats = opt.stats ? 1 : 0;
    shared->init_delay_ms = opt.init_delay_ms;
    shared->dump_frame = opt.dump_frame;
    shared->hdr10 = opt.hdr10 ? 1 : 0;
    shared->white_nits = opt.white_nits;

    HANDLE inject_event = CreateEventW(sec.get(), TRUE, FALSE, hook_ipc::kInjectEventName);
    if (!inject_event) {
        std::fprintf(stderr, "CreateEventW failed: %lu\n", GetLastError());
        UnmapViewOfFile(shared);
        CloseHandle(map);
        CloseHandle(mutex);
        return 1;
    }
    ResetEvent(inject_event);

    lprint(false, "mode: %s | dll: %ls | pack: %ls | log: %ls\n",
           opt.mode == InjectMode::Hook ? "hook (SetWindowsHookEx)" : "direct (CreateRemoteThread)",
           opt.dll_path.c_str(), opt.pack_path.c_str(), opt.log_path.c_str());

    LaunchedProcess launched;
    const bool injected = opt.mode == InjectMode::Hook
                              ? run_hook_mode(opt, inject_event, shared, launched)
                              : run_direct_mode(opt, inject_event, shared, launched);

    bool ok = false;
    if (injected) {
        ok = wait_post_injection(opt, shared, launched);
        lprint(false, "hotkeys (in-game, Ctrl+Alt+): F10 on/off | F11 split | F8 resolution | F7 stats | F6 dump | F5 reuse | F4 style\n");
        lprint(false, "hook log: %ls\n", opt.log_path.c_str());
    }

    if (g_loader_log) {
        std::fclose(g_loader_log);
        g_loader_log = nullptr;
    }

    CloseHandle(inject_event);
    UnmapViewOfFile(shared);
    CloseHandle(map);
    CloseHandle(mutex);
    return ok ? 0 : 1;
}
