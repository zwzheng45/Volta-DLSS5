"""Exercise the installer with hidden Tk windows and a backend that does no file I/O."""
from __future__ import annotations

from pathlib import Path
import sys
from threading import get_ident
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import installer_ui as ui


EXE = Path("Example") / ("very long game folder " * 8) / "Game.exe"
DLL = "Plugins/" + "Content/" * 24 + "libxess.dll"


class Backend:
    bundled = True
    model = Path("Volta-Data/vdlss_small.pack")
    installed = True
    issue = True
    changes = ("备份并替换 " + DLL, "Back up and replace " + DLL)

    def __init__(self):
        self.workers, self.calls, self.writes = [], [], []

    def find_pack(self, exe):
        return self.model

    def managed(self, exe):
        return self.installed

    def preview(self, exe, mode):
        self.workers.append(get_ident())
        routes = {"auto": "DLSS → XeSS / FSR / XeSS", "dlss": "DLSS → XeSS", "present": "Present"}
        return ("自动检测 " + routes[mode] + "\n" + DLL, "Detected " + routes[mode] + "\n" + DLL)

    def check(self, exe):
        self.workers.append(get_ident())
        if self.issue:
            return True, "文件缺失\n" + DLL, "Missing file\n" + DLL
        return False, "校验通过", "Verified"

    def run(self, exe, model, mode, report, remove=False, *, repair=False, confirm=None):
        self.workers.append(get_ident())
        self.calls.append((exe, model, mode, remove, repair))
        report("remove" if remove else "install")
        if not confirm(*self.changes):
            raise InterruptedError("declined")
        self.writes.append(self.calls[-1])
        self.installed, self.issue = not remove, False


class InstallerUITests(unittest.TestCase):
    def setUp(self):
        self.root = ui.tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.messages = self.enterContext(patch.object(ui, "messagebox"))
        self.files = self.enterContext(patch.object(ui, "filedialog"))
        self.backend = Backend()
        self.dialogs, self.answers = [], []

        def hide(dialog):
            # Deliberately never map the window. Exercise the real controls and close handler.
            def respond():
                try:
                    self.respond(dialog)
                finally:
                    if dialog.winfo_exists():
                        dialog.destroy()

            dialog.after(1, respond)

        self.enterContext(patch.object(ui.tk.Toplevel, "deiconify", hide))
        self.enterContext(patch.object(ui.tk.Toplevel, "grab_set", lambda dialog: None))

    def respond(self, dialog):
        panel = dialog.winfo_children()[0]
        buttons = {c.cget("text"): c for c in panel.winfo_children() if isinstance(c, ui.ttk.Button)}
        detail = next(c for box in panel.winfo_children() for c in box.winfo_children() if isinstance(c, ui.tk.Text))
        deny = buttons[self.win.text("deny")]
        self.dialogs.append((get_ident(), str(deny.cget("default")), detail.get("1.0", "end-1c")))
        choice = self.answers.pop(0) if self.answers else "close"
        if choice == "close":
            dialog.tk.call(dialog.protocol("WM_DELETE_WINDOW"))
        else:
            buttons[self.win.text(choice)].invoke()

    def open_window(self, initial=EXE):
        self.win = ui._Installer(self.root, self.backend, initial)
        self.settle()
        return self.win

    def settle(self):
        deadline = monotonic() + 4
        while self.win.busy and monotonic() < deadline:
            self.root.update()
            sleep(0.005)
        self.assertFalse(self.win.busy)
        self.assertFalse(self.root.winfo_ismapped())
        self.assertNotIn(get_ident(), self.backend.workers)

    def test_preview_and_languages(self):
        w = self.open_window()
        self.assertEqual(len(w.paths), 1)
        self.assertEqual(w.paths[0].get(), str(EXE))
        for _ in range(2):
            self.assertEqual(w.model_info.cget("text"), w.text("included"))
            self.assertEqual(w.inspect.cget("text"), ("检查与修复", "Check & Repair")[w.language])
            self.assertEqual(w.detail.get("1.0", "end-1c"), w.preview[w.language])
            self.assertIn("DLSS → XeSS / FSR / XeSS", w.preview[w.language])
            self.assertIn(DLL, w.preview[w.language])
            w.toggle.invoke()
        self.assertEqual(self.backend.calls, [])

    def test_check_only_then_explicit_repair(self):
        w = self.open_window()
        w.inspect.invoke()
        self.settle()
        self.assertEqual(self.backend.calls, [])
        for _ in range(2):
            self.assertIn(w.result[1 + w.language], w.detail.get("1.0", "end-1c"))
            self.assertEqual(w.repair.winfo_manager(), "pack")
            w.toggle.invoke()
        self.answers.append("allow")
        w.repair.invoke()
        self.settle()
        self.assertEqual(self.backend.writes, [(EXE, self.backend.model, "auto", False, True)])
        w.inspect.invoke()
        self.settle()
        self.assertEqual(w.status.cget("text"), w.text("healthy"))
        self.assertFalse(w.repair.winfo_manager())
        w.back.invoke()
        self.assertEqual(w.status.cget("text"), w.text("preview"))
        self.assertEqual(len(self.backend.calls), 1)

    def test_consent_is_per_operation_and_declining_cancels(self):
        self.backend.installed = False
        w = self.open_window()
        for answer in ("allow", "deny", "close"):
            self.answers.append(answer)
            w.install.invoke()
            self.settle()
            thread, default, text = self.dialogs[-1]
            self.assertEqual((thread, default), (get_ident(), "active"))
            self.assertIn(str(EXE), text)
            self.assertIn(self.backend.changes[w.language], text)
            if answer != "allow":
                self.assertEqual(w.status.cget("text"), w.text("cancelled"))
            w.toggle.invoke()
        self.assertEqual(len(self.dialogs), 3)
        self.assertEqual(len(self.backend.writes), 1)
        self.messages.showerror.assert_not_called()

    def test_conflicting_plan_does_not_block_check_or_repair_retry(self):
        self.backend.preview = Mock(side_effect=ValueError("Conflict in " + DLL))
        w = self.open_window()
        self.assertIn(DLL, w.detail.get("1.0", "end-1c"))
        self.assertTrue(w.install.instate(["disabled"]))
        w.inspect.invoke()
        self.settle()
        self.assertEqual(self.backend.calls, [])
        self.answers.extend(("close", "allow"))
        w.repair.invoke()
        self.settle()
        self.assertEqual(self.backend.writes, [])
        self.assertTrue(w.result[0])
        w.repair.invoke()
        self.settle()
        self.assertEqual(len(self.dialogs), 2)
        self.assertEqual(self.backend.writes, [(EXE, self.backend.model, "auto", False, True)])

    def test_missing_model_allows_check_and_uninstall(self):
        self.backend.model = None
        w = self.open_window()
        self.assertEqual(w.model_info.cget("text"), w.text("missing"))
        self.assertTrue(w.install.instate(["disabled"]))
        w.inspect.invoke()
        self.settle()
        self.assertTrue(w.repair.instate(["disabled"]))
        self.messages.askyesno.return_value = True
        self.answers.extend(("deny", "allow"))
        w.remove.invoke()
        self.settle()
        self.assertEqual(self.backend.writes, [])
        w.remove.invoke()
        self.settle()
        self.assertEqual(self.backend.writes, [(EXE, None, "auto", True, False)])
        self.assertEqual(self.messages.askyesno.call_args.kwargs["default"], "no")

    def test_manual_model_and_mode_overrides(self):
        self.backend.bundled = False
        self.backend.model = None
        self.backend.installed = False
        w = self.open_window(None)
        self.assertEqual(len(w.paths), 2)
        self.files.askopenfilename.side_effect = [str(EXE), "user.safetensors"]
        w.choose("game")
        self.settle()
        w.choose("file")
        for mode, route in (("present", "Present"), ("dlss", "DLSS → XeSS")):
            w.mode.set(mode)
            w.scan()
            self.settle()
            self.assertIn(route, w.detail.get("1.0", "end-1c"))
            self.assertEqual(w.model, Path("user.safetensors"))
        self.backend.run = Mock(side_effect=ValueError("Close Game.exe before installation"))
        w.install.invoke()
        self.settle()
        self.assertIn(w.text("close"), self.messages.showerror.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
