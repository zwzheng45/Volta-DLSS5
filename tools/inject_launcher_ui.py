"""Windows bilingual front end for the Volta DLSS 5 DX12 ReShade one-click launchers."""
from __future__ import annotations

import ctypes
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import messagebox, ttk

TEXT = {
    "title": ("Volta DLSS 5 · {zh} DX12 启动器", "Volta DLSS 5 · {en} DX12 Launcher"),
    "header": ("Volta DLSS 5   /   {zh} · DX12", "Volta DLSS 5   /   {en} · DX12"),
    "checking": ("正在校验离线包文件…", "Verifying offline bundle…"),
    "ready": ("就绪 · 点击下方按钮开始等待游戏启动", "Ready · Click Arm Injection below"),
    "bad_bundle": ("离线包校验未通过", "Bundle verification failed"),
    "game_running": ("请先完全退出游戏再启动注入", "Close the game completely first"),
    "uac": ("等待确认管理员权限（UAC）…", "Waiting for Administrator (UAC) approval…"),
    "waiting": ("等待游戏启动（请在官方启动器点击「启动游戏」）…", "Waiting for game launch (click Start in the official launcher)…"),
    "injecting": ("已检测到进程，正在注入 ReShade64.asi…", "Process detected, injecting ReShade64.asi…"),
    "attached": ("已挂载 DX12 交换链！", "Attached to DX12 swap chain!"),
    "done": ("挂载成功 · 游戏内按 Home 打开 Volta DLSS 5", "Attached · Press Home in-game for Volta DLSS 5"),
    "cancelled": ("已取消注入等待", "Injection wait cancelled"),
    "failed": ("注入未完成", "Injection did not complete"),
    "arm": ("开始注入等待", "Arm Injection"),
    "cancel": ("取消等待", "Cancel"),
    "recheck": ("重新检查", "Re-check"),
    "open_dir": ("打开数据目录", "Open Data Folder"),
    "notice": (
        "零改动游戏目录、不改模、不改动本机证书或反作弊组件。请先关闭游戏再点「开始注入等待」。\n"
        "注：联网游戏带有反作弊（ACE），使用无签名 ReShade 插件存在被拦截或账号风控风险，请自行评估。",
        "Zero files written to the game directory; no certificate or anti-cheat changes. Close the game before arming.\n"
        "Note: Online games with AntiCheatExpert (ACE) may block unsigned ReShade add-ons or flag accounts. Use at your own risk.",
    ),
    "guide": (
        "使用步骤：\n"
        "1. 确认《{zh}》客户端已完全退出。\n"
        "2. 点击右下角「开始注入等待」，在弹出的 UAC 窗口点「是」。\n"
        "3. 在《{zh}》官方启动器点击「启动游戏」，程序将在启动瞬间自动注入 ReShade64.asi。\n"
        "4. 进入游戏后按 Home 打开 Volta DLSS 5 面板（含 NR 皮肤、NR 多遍处理等选项）。\n"
        "   常用热键（Ctrl+Alt+）：F10 开关 / F11 分屏 / F7 统计 / F6 导出诊断帧。",
        "How to use:\n"
        "1. Make sure {en} is completely closed.\n"
        "2. Click Arm Injection and approve the UAC prompt.\n"
        "3. Start the game from its official launcher. ReShade64.asi is injected automatically at startup.\n"
        "4. Press Home in-game to open the Volta DLSS 5 panel (NR Skin, NR Passes, resolution, etc.).\n"
        "   Hotkeys (Ctrl+Alt+): F10 toggle / F11 split / F7 stats / F6 diagnostic dump.",
    ),
    "close_confirm": (
        "当前正在等待游戏启动，关闭窗口将取消注入等待。是否关闭？",
        "Injection wait is active. Closing this window will cancel it. Close anyway?",
    ),
}


def _details(parent, height: int):
    box = ttk.Frame(parent)
    text = tk.Text(
        box,
        width=1,
        height=height,
        wrap="word",
        font=("Segoe UI", 10),
        padx=10,
        pady=6,
        background="white",
        foreground="#254058",
        relief="flat",
        state="disabled",
    )
    scroll = ttk.Scrollbar(box, command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    text.pack(fill="both", expand=True)
    return box, text


def _display(text: tk.Text, content: str) -> None:
    text.configure(state="normal")
    text.delete("1.0", "end")
    text.insert("1.0", content)
    text.configure(state="disabled")
    text.yview_moveto(1.0 if content.count("\n") > 12 else 0.0)


class _LauncherWindow:
    def __init__(self, root: tk.Tk, backend):
        self.root, self.backend = root, backend
        self.language = 0 if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 4 else 1
        self.events: Queue = Queue()
        self.busy = False
        self.arming = False
        self.bundle_ok = False
        self.bundle_msg = ([], [])
        self.running: list[tuple[str, int]] = []
        self.gpu_msg = ("unset", "", "")
        self.status_key = "checking"
        self.result_msg: tuple[bool, str, str] | None = None
        self.live_lines: list[str] = []

        style = ttk.Style(root)
        style.theme_use("clam")
        bg, ink, accent = "#f5f7fa", "#192639", "#067563"
        style.configure(".", background=bg, foreground=ink, font=("Segoe UI", 10))
        style.configure("TButton", padding=(12, 6), width=0)
        style.configure("Primary.TButton", background=accent, foreground="white", width=16)
        style.map(
            "Primary.TButton",
            background=[("disabled", "#dce3e8"), ("active", "#055f51")],
            foreground=[("disabled", "#657587")],
        )
        style.configure("Path.TLabel", foreground=accent, font=("Segoe UI", 11, "bold"))
        style.configure("Warn.TLabel", foreground="#a13f13", font=("Segoe UI", 11, "bold"))
        style.configure("Horizontal.TProgressbar", thickness=5, borderwidth=0, background=accent, troughcolor="#e2e8ed")

        panel = ttk.Frame(root, padding=(24, 18))
        panel.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(4, weight=1)

        self.header = ttk.Label(panel, font=("Segoe UI", 16, "bold"))
        self.header.grid(row=0, column=0, sticky="w")
        self.toggle = ttk.Button(panel, command=self.switch_language)
        self.toggle.grid(row=0, column=1, sticky="e")

        self.target_label = ttk.Label(panel, foreground="#516077")
        self.target_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.gpu_label = ttk.Label(panel, foreground="#516077", justify="left", wraplength="420p")
        self.gpu_label.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 12))

        self.status = ttk.Label(panel, style="Path.TLabel")
        self.status.grid(row=3, column=0, columnspan=2, sticky="w", pady=(0, 6))

        box, self.detail = _details(panel, 11)
        box.grid(row=4, column=0, columnspan=2, sticky="nsew")

        self.progress = ttk.Progressbar(panel)
        self.progress.grid(row=5, column=0, columnspan=2, pady=10, sticky="ew")

        self.notice = ttk.Label(panel, foreground="#516077", justify="left", wraplength="420p")
        self.notice.grid(row=6, column=0, columnspan=2, sticky="ew")
        panel.bind(
            "<Configure>",
            lambda e: (
                self.notice.configure(wraplength=max(260, e.width - 48)),
                self.gpu_label.configure(wraplength=max(260, e.width - 48)),
            ),
        )

        actions = ttk.Frame(panel)
        actions.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(16, 0))
        self.open_btn = ttk.Button(actions, command=self.open_data_folder)
        self.open_btn.pack(side="left")
        self.recheck_btn = ttk.Button(actions, command=self.run_check)
        self.recheck_btn.pack(side="left", padx=(10, 0))
        self.primary_btn = ttk.Button(actions, style="Primary.TButton", command=self.on_primary)
        self.primary_btn.pack(side="right")

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.translate()
        self.run_check()

    def text(self, key: str) -> str:
        raw = TEXT[key][self.language]
        return raw.format(zh=self.backend.zh_name, en=self.backend.en_name)

    def switch_language(self) -> None:
        self.language ^= 1
        self.translate()

    def translate(self) -> None:
        self.root.title(self.text("title"))
        self.header.configure(text=self.text("header"))
        self.toggle.configure(text=("English", "简体中文")[self.language])
        self.open_btn.configure(text=self.text("open_dir"))
        self.recheck_btn.configure(text=self.text("recheck"))
        self.notice.configure(text=self.text("notice"))
        targets = ", ".join(self.backend.targets)
        prefix = "目标进程（原生 DX12）：" if self.language == 0 else "Target process (native DX12): "
        self.target_label.configure(text=prefix + targets)
        self.refresh()

    def refresh(self) -> None:
        self.toggle.configure(state="disabled" if self.busy and not self.arming else "normal")
        self.recheck_btn.configure(state="disabled" if self.busy else "normal")
        self.open_btn.configure(state="normal")
        if self.arming:
            self.primary_btn.configure(text=self.text("cancel"), state="normal")
        else:
            can_arm = not self.busy and self.bundle_ok and not self.running
            self.primary_btn.configure(text=self.text("arm"), state="normal" if can_arm else "disabled")

        if self.gpu_msg[1]:
            self.gpu_label.configure(text=self.gpu_msg[1 + self.language])

        warn = self.status_key in ("bad_bundle", "game_running", "failed")
        self.status.configure(
            text=self.text(self.status_key),
            style="Warn.TLabel" if warn else "Path.TLabel",
        )
        _display(self.detail, self._compose_detail())

    def _compose_detail(self) -> str:
        if self.arming:
            header = self.text(self.status_key)
            if self.live_lines:
                return header + "\n\n" + "\n".join(self.live_lines[-16:])
            return header + "\n\n" + self.text("guide")
        if self.result_msg is not None:
            _, zh_res, en_res = self.result_msg
            summary = zh_res if self.language == 0 else en_res
            if self.live_lines:
                return summary + "\n\n" + "\n".join(self.live_lines[-10:])
            return summary
        if not self.bundle_ok and self.bundle_msg[0]:
            return "\n".join(self.bundle_msg[self.language])
        if self.running:
            procs = ", ".join(f"{name} (PID {pid})" for name, pid in self.running)
            if self.language == 0:
                return (
                    f"检测到游戏进程已在运行：{procs}\n\n"
                    "请先完全关闭游戏客户端，然后点击「重新检查」，再点击「开始注入等待」。\n"
                    "（提前打开游戏会导致反作弊拦截外部注入或错过 DX12 设备创建时机。）"
                )
            return (
                f"Target game process is already running: {procs}\n\n"
                "Close the game completely first, click Re-check, then click Arm Injection.\n"
                "(Starting the game before arming misses D3D12 init or gets blocked by anti-cheat.)"
            )
        check_lines = "\n".join(self.bundle_msg[self.language])
        return (check_lines + "\n\n" if check_lines else "") + self.text("guide")

    def open_data_folder(self) -> None:
        try:
            self.backend.open_data_folder()
        except OSError as exc:
            messagebox.showerror(self.text("failed"), str(exc), parent=self.root)

    def run_check(self) -> None:
        if self.busy:
            return
        self.busy = True
        self.result_msg = None
        self.live_lines = []
        self.status_key = "checking"
        self.progress.configure(mode="indeterminate")
        self.progress.start(14)
        self.refresh()

        def worker():
            try:
                ok, zh, en = self.backend.verify_bundle()
                running = self.backend.running_targets()
                gpu = self.backend.gpu_status()
                self.events.put(("checked", (ok, zh, en, running, gpu)))
            except Exception as exc:
                self.events.put(("error", str(exc) or type(exc).__name__))

        Thread(target=worker, daemon=True).start()
        self.root.after(40, self.poll)

    def on_primary(self) -> None:
        if self.arming:
            self.primary_btn.configure(state="disabled")
            self.backend.cancel()
            return
        if self.busy:
            return
        self.busy = True
        self.arming = True
        self.result_msg = None
        self.live_lines = []
        self.status_key = "uac"
        self.progress.configure(mode="indeterminate")
        self.progress.start(14)
        self.refresh()

        def report(kind: str, payload: str) -> None:
            self.events.put((kind, payload))

        def worker():
            try:
                res = self.backend.arm_injection(report, timeout=300)
                self.events.put(("armed_done", res))
            except Exception as exc:
                self.events.put(("error", str(exc) or type(exc).__name__))

        Thread(target=worker, daemon=True).start()
        self.root.after(40, self.poll)

    def poll(self) -> None:
        done = False
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "stage":
                self.status_key = value
                self.refresh()
            elif kind == "log":
                self.live_lines.append(value)
                _display(self.detail, self._compose_detail())
            elif kind == "checked":
                ok, zh, en, running, gpu = value
                self.bundle_ok = ok
                self.bundle_msg = (zh, en)
                self.running = running
                self.gpu_msg = gpu
                self.status_key = "bad_bundle" if not ok else ("game_running" if running else "ready")
                done = True
            elif kind == "armed_done":
                ok, zh_msg, en_msg, lines = value
                self.arming = False
                self.live_lines = lines
                self.result_msg = (ok, zh_msg, en_msg)
                if ok:
                    self.status_key = "done"
                elif "取消" in zh_msg:
                    self.status_key = "cancelled"
                else:
                    self.status_key = "failed"
                done = True
            elif kind == "error":
                self.arming = False
                self.status_key = "failed"
                self.result_msg = (False, str(value), str(value))
                done = True

        if done:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)
            self.busy = False
            self.refresh()
        else:
            self.root.after(40, self.poll)

    def close(self) -> None:
        if self.arming:
            if not messagebox.askyesno(self.text("title"), self.text("close_confirm"), parent=self.root, default="no"):
                return
            self.backend.cancel()
        self.root.destroy()


def show(backend) -> None:
    ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    root.withdraw()
    _LauncherWindow(root, backend)
    root.update_idletasks()
    width = max(560, root.winfo_reqwidth())
    height = max(470, root.winfo_reqheight())
    root.minsize(width, height)
    root.geometry(f"{width}x{height}")
    root.deiconify()
    root.mainloop()
