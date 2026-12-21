"""Entry point for the standalone DX12 ReShade external-injection one-click launchers."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import winreg

CANCEL_EVENT = "Local\\VoltaNRLoaderCancel"
TH32CS_SNAPPROCESS = 0x00000002
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
EVENT_MODIFY_STATE = 0x0002


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode_line(raw: bytes) -> str:
    try:
        return raw.decode("utf-8").rstrip("\r\n")
    except UnicodeDecodeError:
        return raw.decode("mbcs", errors="replace").rstrip("\r\n")


def find_running_processes(target_names: list[str]) -> list[tuple[str, int]]:
    wanted = {name.casefold() for name in target_names}
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return []
    found: list[tuple[str, int]] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        if k32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                if entry.szExeFile.casefold() in wanted:
                    found.append((entry.szExeFile, int(entry.th32ProcessID)))
                if not k32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        k32.CloseHandle(snap)
    return found


def signal_cancel_event() -> bool:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenEventW.restype = wintypes.HANDLE
    k32.SetEvent.argtypes = [wintypes.HANDLE]
    k32.SetEvent.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    handle = k32.OpenEventW(EVENT_MODIFY_STATE, False, CANCEL_EVENT)
    if not handle:
        return False
    try:
        return bool(k32.SetEvent(handle))
    finally:
        k32.CloseHandle(handle)


def check_gpu_preference(target_names: list[str]) -> tuple[str, str, str]:
    """Read-only check of Windows UserGpuPreferences for any matching target executable."""
    wanted = {name.casefold() for name in target_names}
    key_path = r"Software\Microsoft\DirectX\UserGpuPreferences"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_READ) as key:
            index = 0
            while True:
                try:
                    name, value, _ = winreg.EnumValue(key, index)
                except OSError:
                    break
                index += 1
                if Path(name).name.casefold() in wanted:
                    if "gpupreference=2;" in str(value).casefold():
                        return (
                            "pinned",
                            f"显卡首选项：已为 {Path(name).name} 锁定高性能 GPU（V100）。",
                            f"GPU preference: High Performance (V100) pinned for {Path(name).name}.",
                        )
                    return (
                        "other",
                        f"显卡首选项：{Path(name).name} 当前未设为高性能 GPU，若提示显卡不匹配请在 Windows 图形设置中改为高性能。",
                        f"GPU preference: {Path(name).name} is not set to High Performance. Change it in Windows Graphics Settings if needed.",
                    )
    except OSError:
        pass
    return (
        "unset",
        "显卡首选项：未检测到高性能 GPU 锁定。若 V100 为无输出计算卡，请在 Windows「设置 → 系统 → 屏幕 → 显示卡」中将游戏主程序设为高性能。",
        "GPU preference: High Performance not pinned yet. For headless V100 setups, assign the game EXE to High Performance in Windows Graphics Settings.",
    )


def clean_child_env() -> dict[str, str]:
    """Strip PyInstaller --onefile temp dir and private vars before spawning dlss5.exe."""
    env = dict(os.environ)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mei_norm = os.path.normcase(os.path.normpath(str(meipass)))
        parts = env.get("PATH", "").split(os.pathsep)
        env["PATH"] = os.pathsep.join(
            p for p in parts if p and os.path.normcase(os.path.normpath(p)) != mei_norm
        )
    for key in list(env):
        if key.startswith("_PYI_") or key in ("_MEIPASS2", "TCL_LIBRARY", "TK_LIBRARY"):
            env.pop(key, None)
    return env


class InjectLauncher:
    def __init__(self, profile_path: Path | None = None, home: Path | None = None):
        frozen = getattr(sys, "frozen", False)
        resource_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        resolved_profile = profile_path or (resource_dir / "game_profile.json")
        self.profile = json.loads(resolved_profile.read_text(encoding="utf-8"))
        self.home = (home or (Path(sys.executable).parent if frozen else Path(__file__).resolve().parents[1] / "build")).resolve()
        self.bundle = self.home / "Volta-Data"
        self.loader = self.bundle / "dlss5.exe"
        self.reshade = self.bundle / "ReShade64.asi"
        self.reshade_ini = self.bundle / "ReShade.ini"
        self.reshade_log = self.bundle / "ReShade.log"
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._cancel_requested = False
        self._verified_stats: dict[str, tuple[int, int]] | None = None

    @property
    def game_id(self) -> str:
        return self.profile["game_id"]

    @property
    def zh_name(self) -> str:
        return self.profile["zh_name"]

    @property
    def en_name(self) -> str:
        return self.profile["en_name"]

    @property
    def targets(self) -> list[str]:
        return list(self.profile["targets"])

    def verify_bundle(self, *, use_cache: bool = False) -> tuple[bool, list[str], list[str]]:
        if not self.bundle.is_dir():
            self._verified_stats = None
            return (
                False,
                ["未找到 Volta-Data 文件夹。请先完整解压整个压缩包，保持启动器与 Volta-Data 同级。"],
                ["Volta-Data folder not found. Extract the entire ZIP and keep Volta-Data next to the launcher."],
            )
        if use_cache and self._verified_stats is not None and self.reshade_ini.is_file():
            unchanged = True
            for rel, prev in self._verified_stats.items():
                path = self.bundle / rel
                if not path.is_file():
                    unchanged = False
                    break
                st = path.stat()
                if (st.st_size, st.st_mtime_ns) != prev:
                    unchanged = False
                    break
            if unchanged:
                return (
                    True,
                    ["离线文件与 Small 模型校验通过（零游戏目录改动）。"],
                    ["Offline files and Small model verified (zero game-folder changes)."],
                )

        missing_zh, missing_en = [], []
        mismatch_zh, mismatch_en = [], []
        stats: dict[str, tuple[int, int]] = {}
        for rel, expected in self.profile["sha256"].items():
            path = self.bundle / rel
            if not path.is_file():
                missing_zh.append(f"缺少文件：Volta-Data/{rel}")
                missing_en.append(f"Missing file: Volta-Data/{rel}")
            elif digest(path) != expected:
                mismatch_zh.append(f"校验失败：Volta-Data/{rel}")
                mismatch_en.append(f"Checksum mismatch: Volta-Data/{rel}")
            else:
                st = path.stat()
                stats[rel] = (st.st_size, st.st_mtime_ns)
        if not self.reshade_ini.is_file():
            missing_zh.append("缺少文件：Volta-Data/ReShade.ini")
            missing_en.append("Missing file: Volta-Data/ReShade.ini")
        if missing_zh or mismatch_zh:
            self._verified_stats = None
            return (
                False,
                [*missing_zh, *mismatch_zh, "请重新完整解压一键包后再试。"],
                [*missing_en, *mismatch_en, "Extract the full one-click ZIP again and retry."],
            )
        self._verified_stats = stats
        return (
            True,
            ["离线文件与 Small 模型校验通过（零游戏目录改动）。"],
            ["Offline files and Small model verified (zero game-folder changes)."],
        )

    def running_targets(self) -> list[tuple[str, int]]:
        return find_running_processes(self.targets)

    def gpu_status(self) -> tuple[str, str, str]:
        return check_gpu_preference(self.targets)

    def open_data_folder(self) -> None:
        target = self.bundle if self.bundle.is_dir() else self.home
        os.startfile(str(target))

    def cancel(self) -> None:
        with self._lock:
            self._cancel_requested = True
            proc = self._proc
        signal_cancel_event()
        if proc and proc.poll() is None:
            # If the non-elevated wrapper is waiting on UAC or child exit, give the cross-IL event
            # a moment to cleanly stop the elevated child; the UI thread handles final cleanup.
            pass

    def arm_injection(self, report, timeout: int = 300) -> tuple[bool, str, str, list[str]]:
        ok, zh_err, en_err = self.verify_bundle(use_cache=True)
        if not ok:
            return False, "\n".join(zh_err), "\n".join(en_err), []
        running = self.running_targets()
        if running:
            procs = ", ".join(f"{name} (PID {pid})" for name, pid in running)
            return (
                False,
                f"检测到游戏已在运行：{procs}\n请先完全退出游戏，再点击「开始注入等待」，最后从官方启动器启动游戏。",
                f"Game is already running: {procs}\nClose the game completely first, click Arm Injection, then launch from the official launcher.",
                [],
            )

        with self._lock:
            self._cancel_requested = False

        # Match the verified direct CLI invocation exactly (no --no-window / SW_HIDE,
        # so the elevated dlss5.exe stays interactive and avoids hidden-window timer coalescing).
        cmd = [
            str(self.loader),
            "--elevate",
            "--game",
            self.game_id,
            "--reshade",
            str(self.reshade),
            "--timeout",
            str(timeout),
        ]
        report("stage", "uac")
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.bundle),
            env=clean_child_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        with self._lock:
            self._proc = proc
            already_cancelled = self._cancel_requested
        if already_cancelled:
            signal_cancel_event()

        lines: list[str] = []
        attached_info = ""
        uac_refused = False
        cancelled = False
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = decode_line(raw)
                if not line:
                    continue
                lines.append(line)
                report("log", line)
                low = line.lower()
                if "waiting up to" in low:
                    report("stage", "waiting")
                elif "injecting reshade directly into" in low:
                    report("stage", "injecting")
                elif "uac elevation refused" in low:
                    uac_refused = True
                elif "cancelled by user" in low:
                    cancelled = True
                elif "[volta dlss 5] attached to" in low:
                    match = re.search(r"\((\d+x\d+[^)]*)\)", line)
                    attached_info = match.group(1) if match else "DX12"
                    report("stage", "attached")
            code = proc.wait()
        finally:
            with self._lock:
                self._proc = None
                if self._cancel_requested:
                    cancelled = True

        if cancelled:
            return False, "已取消注入等待。", "Injection wait cancelled.", lines
        if uac_refused:
            return (
                False,
                "未获得管理员权限（UAC 被取消或拒绝）。由于官方启动器以管理员运行，请允许 UAC 后重试。",
                "Administrator permission (UAC) was declined. Allow UAC so the injector can attach to the elevated game process.",
                lines,
            )
        if code == 0 and attached_info:
            return (
                True,
                f"挂载成功（{attached_info}）。游戏内按 Home 打开 Volta DLSS 5 面板，Ctrl+Alt+F10/F11/F7/F6 为常用热键。",
                f"Attached ({attached_info}). Press Home in-game for the Volta DLSS 5 panel (hotkeys: Ctrl+Alt+F10/F11/F7/F6).",
                lines,
            )
        if code == 0:
            return (
                True,
                "注入完成。游戏内按 Home 打开 Volta DLSS 5 面板，详情见 Volta-Data\\ReShade.log。",
                "Injection complete. Press Home in-game for the Volta DLSS 5 panel; see Volta-Data\\ReShade.log for details.",
                lines,
            )
        tail = "\n".join(lines[-8:]) if lines else f"dlss5.exe exit code {code}"
        return (
            False,
            f"注入未完成（返回码 {code}）。请查看下方日志或 Volta-Data\\ReShade.log。\n{tail}",
            f"Injection did not complete (exit code {code}). Check the log below or Volta-Data\\ReShade.log.\n{tail}",
            lines,
        )

    def inject_test(self, exe: Path, game_args: list[str], timeout: int = 30) -> tuple[int, str]:
        ok, zh_err, en_err = self.verify_bundle()
        if not ok:
            return 1, "\n".join(en_err)
        cmd = [
            str(self.loader),
            "--reshade",
            str(self.reshade),
            "--launch",
            str(exe.resolve()),
            "--suspended",
            "--follow",
            "--timeout",
            str(timeout),
            "--",
            *game_args,
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(self.bundle),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return proc.returncode, decode_line(proc.stdout) if proc.stdout else ""


def _write_cli_log(log_path: Path | None, text: str) -> None:
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text + "\n", encoding="utf-8")
    try:
        if sys.stdout:
            print(text, flush=True)
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    game_args: list[str] = []
    if "--" in raw:
        split = raw.index("--")
        game_args = raw[split + 1 :]
        raw = raw[:split]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--timeout", type=int, default=30)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true")
    action.add_argument("--check-running", action="store_true")
    action.add_argument("--inject-test", type=Path)
    args = parser.parse_args(raw)

    backend = InjectLauncher(profile_path=args.profile, home=args.home)
    if not any((args.verify, args.check_running, args.inject_test)):
        from inject_launcher_ui import show

        show(backend)
        return 0

    log_path = args.log or (backend.bundle / "launcher-cli.log" if backend.bundle.is_dir() else backend.home / "launcher-cli.log")
    if args.verify:
        ok, zh, en = backend.verify_bundle()
        _write_cli_log(log_path, "\n".join([*zh, *en]))
        return 0 if ok else 1
    if args.check_running:
        running = backend.running_targets()
        summary = ", ".join(f"{name}:{pid}" for name, pid in running) if running else "none"
        _write_cli_log(log_path, summary)
        return 2 if running else 0
    code, output = backend.inject_test(args.inject_test, game_args, timeout=args.timeout)
    _write_cli_log(log_path, output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
