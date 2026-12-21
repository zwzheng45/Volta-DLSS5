"""Windows front end for the Volta DLSS 5 ReShade installer."""
from __future__ import annotations

import ctypes
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


TEXT = {
    "title": ("Volta DLSS 5 · ReShade 安装器", "Volta DLSS 5 · ReShade Installer"),
    "game": ("游戏程序 · 选择实际运行游戏的 EXE", "Game executable · Choose the EXE that renders the game"),
    "file": ("Small 模型包或自有权重 · .pack / .safetensors", "Small model pack or your own weights · .pack / .safetensors"),
    "needed": ("请选择模型文件后再安装", "Select a model file to install"),
    "included": ("已含 Small 模型，可离线安装。", "Small model included. Ready for offline installation."),
    "missing": ("未找到 Small 模型。请完整解压安装包后重试。", "Small model missing. Extract the entire archive and try again."),
    "browse": ("浏览…", "Browse…"),
    "mode": ("接入方式", "Integration"),
    "auto": ("自动检测", "Automatic"),
    "present": ("仅 Present", "Present only"),
    "dlss": ("DLSS 接管", "DLSS via OptiScaler"),
    "choose": ("选择游戏后可查看检测到的超分接口和安装方案。", "Select a game to see detected upscalers and the installation plan."),
    "preview": ("安装预览", "Installation plan"),
    "back": ("返回预览", "Back to plan"),
    "inspect": ("检查与修复", "Check & Repair"),
    "fix": ("修复", "Repair"),
    "issues": ("检查发现问题", "Issues found"),
    "healthy": ("检查通过", "No issues found"),
    "unavailable": ("暂时无法生成安装预览", "Installation preview unavailable"),
    "offer": ("点击“修复”将按已安装的方案处理。", "Choose Repair to use the installed configuration."),
    "native": ("确认更改游戏原版 DLL", "Confirm changes to original game DLLs"),
    "allow": ("同意本次更改", "Allow these changes"),
    "deny": ("不同意，取消操作", "No, cancel"),
    "scope": ("本次授权仅适用于以下变更。不同意或关闭此窗口将取消整个操作。", "Permission applies only to the changes below. Declining or closing this window cancels the entire operation."),
    "cancelled": ("操作已取消", "Operation cancelled"),
    "notice": ("仅适用于允许模组的单机游戏。请先退出游戏。安装时会按需联网获取并校验缺失的 ReShade 和 OptiScaler。",
               "Use only in single-player games that allow mods. Close the game first. Setup downloads and verifies missing ReShade and OptiScaler files as needed."),
    "offline_notice": ("仅适用于允许模组的单机游戏。请先退出游戏。", "Use only in single-player games that allow mods. Close the game first."),
    "start": ("安装", "Install"),
    "upgrade": ("更新", "Update"),
    "uninstall": ("卸载", "Uninstall"),
    "confirm": ("仅卸载此安装器管理的文件。确认从下列游戏卸载？", "Remove only files managed by this installer for this game?"),
    "scan": ("正在检测游戏和模型…", "Checking the game and model…"),
    "check": ("正在检查已安装的文件…", "Checking installed files…"),
    "repair": ("正在修复…", "Repairing…"),
    "prepare": ("正在检查安装文件…", "Checking installation files…"),
    "model": ("正在准备模型…", "Preparing the model…"),
    "reshade": ("正在获取并校验 ReShade…", "Getting and verifying ReShade…"),
    "optiscaler": ("正在获取并校验 OptiScaler…", "Getting and verifying OptiScaler…"),
    "extract": ("正在解压依赖文件…", "Extracting dependencies…"),
    "install": ("正在安装文件…", "Installing files…"),
    "remove": ("正在卸载…", "Uninstalling…"),
    "done": ("安装完成。按 Home 打开 ReShade，进入 Volta DLSS 5 面板。", "Installed. Press Home to open ReShade and select Volta DLSS 5."),
    "enable": ("请在游戏的画质设置中选择已接入的超分技术。", "Select a supported upscaler in the game's graphics settings."),
    "repaired": ("修复完成。可再次检查安装。", "Repair complete. You can check the files again."),
    "removed": ("卸载完成。", "Uninstalled."),
    "backup": ("备份目录", "Backup folder"),
    "failed": ("操作失败", "Operation failed"),
    "close": ("游戏仍在运行。请完全退出游戏后重试。", "The game is running. Close it completely and try again."),
    "wait": ("操作仍在进行，请等待完成后再关闭。", "Wait for the operation to finish before closing setup."),
}


def _details(parent, height):
    """Selectable, wrapped output for file lists and long paths."""
    box = ttk.Frame(parent)
    text = tk.Text(box, width=1, height=height, wrap="word", font=("Segoe UI", 10), padx=10, pady=6,
                   background="white", foreground="#254058", relief="flat", state="disabled")
    scroll = ttk.Scrollbar(box, command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    text.pack(fill="both", expand=True)
    return box, text


def _display(text, content):
    text.configure(state="normal")
    text.delete("1.0", "end")
    text.insert("1.0", content)
    text.configure(state="disabled")
    text.yview_moveto(0)


class _Installer:
    def __init__(self, root, backend, initial_exe):
        self.root, self.backend = root, backend
        self.bundled = getattr(backend, "bundled", False) is True
        self.pack_checked = False
        self.exe = Path(initial_exe) if initial_exe else None
        self.model = None
        self.manual_model = self.busy = self.writing = self.managed = False
        self.preview = self.result = None
        self.preview_error = None
        self.cancelled = False
        self.events = Queue()
        self.mode = tk.StringVar(root, "auto")
        self.language = 0 if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3ff == 4 else 1
        self.labels, self.inputs = [], []

        style = ttk.Style(root)
        style.theme_use("clam")
        bg, ink, accent = "#f5f7fa", "#192639", "#067563"
        style.configure(".", background=bg, foreground=ink, font=("Segoe UI", 10))
        style.configure("TEntry", padding=6)
        style.map("TEntry", fieldbackground=[("readonly", "white")])
        style.configure("TButton", padding=(12, 6), width=0)
        style.configure("Primary.TButton", background=accent, foreground="white", width=14)
        style.map("Primary.TButton", background=[("disabled", "#dce3e8"), ("active", "#055f51")],
                  foreground=[("disabled", "#657587")])
        style.configure("Path.TLabel", foreground=accent, font=("Segoe UI", 11, "bold"))
        style.configure("Horizontal.TProgressbar", thickness=5, borderwidth=0,
                        background=accent, troughcolor="#e2e8ed")

        panel = ttk.Frame(root, padding=(24, 18))
        panel.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(7, weight=1)
        ttk.Label(panel, text="Volta DLSS 5   /   ReShade", font=("Segoe UI", 16, "bold")).grid(row=0, column=0, sticky="w")
        self.toggle = ttk.Button(panel, command=self.switch_language)
        self.toggle.grid(row=0, column=1, sticky="e")
        self.paths = []
        fields = ("game",) if self.bundled else ("game", "file")
        for index, key in enumerate(fields):
            row = 1 + index * 2
            self.label(ttk.Label(panel), key).grid(row=row, column=0, columnspan=2, sticky="w", pady=(14, 4))
            path = ttk.Entry(panel, state="readonly", width=54, font=("Segoe UI", 10))
            path.grid(row=row + 1, column=0, sticky="ew", padx=(0, 10))
            self.paths.append(path)
            button = self.label(ttk.Button(panel, command=lambda k=key: self.choose(k)), "browse")
            button.grid(row=row + 1, column=1, sticky="ew")
            self.inputs.append(button)
        if self.bundled:
            self.model_info = ttk.Label(panel)
            self.model_info.grid(row=3, column=0, columnspan=2, sticky="w", pady=(14, 0))

        options = ttk.Frame(panel)
        options.grid(row=5, column=0, columnspan=2, sticky="w", pady=(18, 10))
        self.label(ttk.Label(options), "mode").pack(side="left")
        for key in ("auto", "present", "dlss"):
            radio = ttk.Radiobutton(options, variable=self.mode, value=key, command=self.scan)
            self.label(radio, key).pack(side="left", padx=(16, 0))
            self.inputs.append(radio)
        heading = ttk.Frame(panel)
        heading.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        self.status = ttk.Label(heading, style="Path.TLabel")
        self.status.pack(side="left")
        self.back = self.label(ttk.Button(heading, command=self.show_preview), "back")
        box, self.detail = _details(panel, 4)
        box.grid(row=7, column=0, columnspan=2, sticky="nsew")
        self.progress = ttk.Progressbar(panel)
        self.progress.grid(row=8, column=0, columnspan=2, pady=8, sticky="ew")
        notice = self.label(ttk.Label(panel, foreground="#516077", justify="left", wraplength="350p"),
                            "offline_notice" if self.bundled else "notice")
        notice.grid(row=9, column=0, columnspan=2, sticky="ew")
        panel.bind("<Configure>", lambda e: notice.configure(wraplength=max(220, e.width - 48)))
        actions = ttk.Frame(panel)
        actions.grid(row=10, column=0, columnspan=2, sticky="ew", pady=(16, 0))
        self.remove = self.label(ttk.Button(actions, command=lambda: self.start(True)), "uninstall")
        self.remove.pack(side="left")
        self.inspect = self.label(ttk.Button(actions, command=self.check), "inspect")
        self.inspect.pack(side="left", padx=(10, 0))
        self.install = ttk.Button(actions, style="Primary.TButton", command=self.start)
        self.install.pack(side="right")
        self.repair = self.label(ttk.Button(actions, style="Primary.TButton",
                                           command=lambda: self.start(repair=True)), "fix")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.translate()
        self.scan()

    def text(self, key):
        return TEXT[key][self.language]

    def label(self, widget, key):
        self.labels.append((widget, key))
        return widget

    def switch_language(self):
        self.language ^= 1
        self.translate()

    def translate(self):
        self.root.title(self.text("title"))
        self.toggle.configure(text=("English", "简体中文")[self.language])
        for widget, key in self.labels:
            widget.configure(text=self.text(key))
        self.refresh()

    def refresh(self):
        for widget in [self.toggle, self.back, *self.inputs]:
            widget.configure(state="disabled" if self.busy else "normal")
        ready = not self.busy and self.model is not None
        self.install.configure(text=self.text("upgrade" if self.managed else "start"),
                               state="normal" if ready and self.preview else "disabled")
        for widget in (self.inspect, self.remove):
            widget.configure(state="normal" if self.managed and not self.busy else "disabled")
        has_issues = self.result is not None and self.result[0]
        self.repair.configure(state="normal" if ready and has_issues else "disabled")
        if has_issues:
            self.install.pack_forget()
            self.repair.pack(side="right")
        else:
            self.repair.pack_forget()
            self.install.pack(side="right")
        if not self.busy:
            if self.bundled and self.pack_checked:
                missing = self.model is None
                self.model_info.configure(text=self.text("missing" if missing else "included"),
                                          foreground="#a13f13" if missing else "#067563")
            for entry, value in zip(self.paths, (self.exe or "", self.model or self.text("needed"))):
                entry.configure(state="normal")
                entry.delete(0, "end")
                entry.insert(0, str(value))
                entry.configure(state="readonly")
                entry.xview_moveto(1)
            if self.result is None:
                self.back.pack_forget()
                title = "preview"
                details = self.preview[self.language] if self.preview else self.text("choose")
                if self.preview_error:
                    title, details = "unavailable", self.preview_error
            else:
                self.back.pack(side="right")
                title = "issues" if has_issues else "healthy"
                details = self.result[self.language + 1]
                if has_issues and ready:
                    details += "\n\n" + self.text("offer")
            self.status.configure(text=self.text("cancelled" if self.cancelled else title))
            _display(self.detail, details)

    def show_preview(self):
        self.result, self.cancelled = None, False
        self.refresh()

    def choose(self, key):
        pattern = "*.exe" if key == "game" else "*.pack *.safetensors"
        path = filedialog.askopenfilename(parent=self.root, title=self.text(key), filetypes=[(self.text(key), pattern)])
        if not path:
            return
        if key == "game":
            self.exe = Path(path)
            self.scan()
        else:
            self.model, self.manual_model = Path(path), True
            self.cancelled = False
            self.refresh()

    def scan(self):
        exe, mode = self.exe, self.mode.get()
        selected = self.model if self.manual_model else None
        self.preview = self.preview_error = self.result = None
        self.managed = self.cancelled = False
        self.refresh()

        def check(_report):
            model = selected or self.backend.find_pack(exe)
            if not exe:
                return model, None, False, None
            managed = self.backend.managed(exe)
            try:
                return model, self.backend.preview(exe, mode), managed, None
            except (OSError, ValueError) as exc:
                # A conflict in a new plan must not block inspecting the existing installation.
                return model, None, managed, str(exc)

        self.work("scan", check)

    def check(self):
        exe = self.exe
        self.work("check", lambda _report: self.backend.check(exe))

    def start(self, remove=False, *, repair=False):
        if self.busy or (repair and not (self.result and self.result[0])):
            return
        if remove and not messagebox.askyesno(self.text("uninstall"), f"{self.text('confirm')}\n\n{self.exe}",
                                              parent=self.root, default="no"):
            self.cancelled = True
            self.refresh()
            return
        exe, model, mode = self.exe, self.model, self.mode.get()
        stage = "remove" if remove else "repair" if repair else "prepare"
        self.work(stage, lambda report: self.backend.run(
            exe, model, mode, report, remove=remove, repair=repair, confirm=self.request_consent))

    def request_consent(self, zh, en):
        # Called on the installer thread. Each request has a fresh, one-use response.
        answer = Queue(maxsize=1)
        self.events.put(("confirm", ((zh, en), answer)))
        return answer.get()

    def ask_native(self, changes):
        dialog = tk.Toplevel(self.root)
        dialog.withdraw()
        dialog.transient(self.root)
        dialog.title(self.text("native"))
        panel = ttk.Frame(dialog, padding=18)
        panel.pack(fill="both", expand=True)
        width = self.root.winfo_width()
        note = ttk.Label(panel, text=self.text("scope"), wraplength=max(260, width - 36))
        note.pack(fill="x")
        box, detail = _details(panel, 10)
        box.pack(fill="both", expand=True, pady=12)
        _display(detail, f"{self.exe}\n\n{changes}")
        approved = False

        def allow():
            nonlocal approved
            approved = True
            dialog.destroy()

        deny = ttk.Button(panel, text=self.text("deny"), command=dialog.destroy, default="active")
        deny.pack(side="right")
        deny.bind("<Return>", lambda _: dialog.destroy())
        ttk.Button(panel, text=self.text("allow"), command=allow).pack(side="left")
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.update_idletasks()
        dialog.minsize(max(width, dialog.winfo_reqwidth()), dialog.winfo_reqheight())
        dialog.deiconify()
        dialog.grab_set()
        deny.focus_set()
        self.root.wait_window(dialog)
        return approved

    def work(self, stage, task):
        self.busy, self.writing = True, stage not in ("scan", "check")
        self.cancelled = False
        self.refresh()
        self.status.configure(text=self.text(stage))
        self.progress.configure(mode="indeterminate")
        self.progress.start(14)

        def run():
            try:
                result = task(lambda key: self.events.put(("progress", key)))
                self.events.put((stage, result))
            except InterruptedError:
                self.events.put(("cancelled", None))
            except Exception as exc:
                self.events.put(("error", str(exc) or type(exc).__name__))

        Thread(target=run, daemon=True).start()
        self.root.after(50, self.poll)

    def poll(self):
        while True:
            try:
                stage, value = self.events.get_nowait()
            except Empty:
                self.root.after(50, self.poll)
                return
            if stage == "confirm":
                changes, answer = value
                accepted = False
                try:
                    accepted = self.ask_native(changes[self.language])
                except tk.TclError:
                    # A destroyed or unavailable dialog cannot grant permission.
                    pass
                finally:
                    answer.put(accepted)
                continue
            if stage != "progress":
                break
            self.status.configure(text=self.text(value) if value in TEXT else str(value))
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self.busy = self.writing = False
        if stage == "scan":
            self.model, self.preview, self.managed, self.preview_error = value
            self.pack_checked = True
        elif stage == "check":
            self.result = value
        elif stage == "cancelled":
            self.cancelled = True
        elif stage == "error":
            busy = value.lower().startswith("close ") or "running" in value.lower() or "WinError 32" in value
            hint = self.text("close") + "\n\n" if busy else ""
            messagebox.showerror(self.text("failed"), hint + value, parent=self.root)
        else:
            detail = self.text({"remove": "removed", "repair": "repaired"}.get(stage, "done"))
            if stage == "prepare" and self.mode.get() != "present":
                detail += "\n" + self.text("enable")
            if value:
                detail += f"\n\n{self.text('backup')}\n{value}"
            messagebox.showinfo(self.text("title"), detail, parent=self.root)
            self.scan()
            return
        self.refresh()

    def close(self):
        if self.writing:
            messagebox.showinfo(self.text("title"), self.text("wait"), parent=self.root)
        else:
            self.root.destroy()


def show(backend, initial_exe=None):
    """Start the installer on the main thread."""
    ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    root.withdraw()
    _Installer(root, backend, initial_exe)
    root.update_idletasks()
    root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
    root.deiconify()
    root.mainloop()
