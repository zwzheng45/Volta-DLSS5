"""End-to-end release, DX12 injection, cancel-event, and hidden-UI tests for the Silver Palace & NTE one-click ZIPs."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from zipfile import ZipFile

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import inject_launcher_app as app  # noqa: E402
import inject_launcher_ui as ui  # noqa: E402
import install_reshade as core  # noqa: E402
from package_addon import OUTPUT as STANDARD_ZIP  # noqa: E402
from package_inject_packs import GAMES, NTE_ZIP, SILVER_ZIP  # noqa: E402

VENV_PY = core.ROOT / "tools/venv/Scripts/python.exe"
FAKEGAME12 = core.NATIVE / "fakegame12.exe"


def _test_image_path() -> Path:
    try:
        from test_image import game_image

        return Path(game_image())
    except ModuleNotFoundError:
        out = subprocess.check_output(
            [str(VENV_PY), "-c", f"import sys; sys.path.insert(0, {str(TOOLS_DIR)!r}); from test_image import game_image; print(game_image())"],
            text=True,
            timeout=30,
        ).strip()
        return Path(out)


class InjectPackReleaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=core.BUILD))).resolve()

    def _offline_env(self) -> dict[str, str]:
        return dict(
            os.environ,
            NO_PROXY="",
            HTTP_PROXY="http://127.0.0.1:1",
            HTTPS_PROXY="http://127.0.0.1:1",
        )

    def test_zip_layout_notices_and_standard_separation(self):
        for key, zip_path in (("sp", SILVER_ZIP), ("nte", NTE_ZIP)):
            spec = GAMES[key]
            exe_name = f"{spec['exe_name']}.exe"
            with ZipFile(zip_path) as archive:
                self.assertIsNone(archive.testzip())
                names = set(archive.namelist())
                required = {
                    "README.txt",
                    exe_name,
                    "Volta-Data/dlss5.exe",
                    "Volta-Data/ReShade64.asi",
                    "Volta-Data/volta-dlss5.addon64",
                    "Volta-Data/vdlss_small.pack",
                    "Volta-Data/ReShade.ini",
                    f"Volta-Data/{spec['preset_ini']}",
                    "Volta-Data/reshade-shaders/Shaders/VoltaDLSS5.fx",
                    "Volta-Data/Licenses/LICENSE",
                    "Volta-Data/Licenses/LAUNCHER-NOTICES.txt",
                    "Volta-Data/Licenses/THIRD_PARTY.txt",
                    "Volta-Data/Licenses/SOURCES.txt",
                    "Volta-Data/Licenses/ReShade.txt",
                }
                self.assertTrue(required.issubset(names), f"Missing in {zip_path.name}: {sorted(required - names)}")
                self.assertFalse(
                    any("optiscaler" in n.lower() or "libxess" in n.lower() or "fidelityfx" in n.lower() for n in names),
                    f"Unexpected upscaler runtime bundled in {zip_path.name}",
                )
                readme_raw = archive.read("README.txt")
                self.assertTrue(readme_raw.startswith(b"\xef\xbb\xbf"), "README.txt must be UTF-8 with BOM")
                ini_text = archive.read("Volta-Data/ReShade.ini").decode("utf-8")
                self.assertIsNone(re.search(r"[A-Za-z]:\\", ini_text), f"Absolute path leaked in ReShade.ini:\n{ini_text}")
                self.assertIn(f"PresetPath=.\\{spec['preset_ini']}", ini_text)
                notices_text = archive.read("Volta-Data/Licenses/LAUNCHER-NOTICES.txt").decode("utf-8")
                self.assertIn("PyInstaller", notices_text)
                self.assertNotIn("py7zr", notices_text)
                self.assertNotIn("pefile", notices_text)

        if STANDARD_ZIP.is_file():
            with ZipFile(STANDARD_ZIP) as archive:
                self.assertIsNone(archive.testzip())
                self.assertFalse(
                    any(
                        n.startswith("Volta-Data/") or n.endswith((".pack", "ReShade64.asi", "Volta-SilverPalace.exe", "Volta-NTE.exe"))
                        for n in archive.namelist()
                    )
                )

    def test_extracted_chinese_path_verify_dx12_inject_and_tamper(self):
        img = _test_image_path()
        for key, zip_path in (("sp", SILVER_ZIP), ("nte", NTE_ZIP)):
            spec = GAMES[key]
            case_dir = self.root / f"{key} 离线包 测试"
            bundle_dir = case_dir / "解压目录"
            host_dir = case_dir / "游戏目录 宿主"
            host_dir.mkdir(parents=True)
            with ZipFile(zip_path) as archive:
                archive.extractall(bundle_dir)

            launcher = bundle_dir / f"{spec['exe_name']}.exe"
            data_dir = bundle_dir / "Volta-Data"
            cli_log = case_dir / "cli.log"

            # 1. Clean offline checksum verification.
            res = subprocess.run(
                [str(launcher), "--verify", "--log", str(cli_log)],
                cwd=case_dir,
                env=self._offline_env(),
                timeout=60,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            log_text = cli_log.read_text(encoding="utf-8")
            self.assertEqual(res.returncode, 0, log_text)
            self.assertIn("verified", log_text.lower())

            # 2. Live DX12 external ReShade64.asi injection into fakegame12.exe in a separate folder.
            host_exe = host_dir / "fakegame12.exe"
            shutil.copy2(FAKEGAME12, host_exe)
            ini_path = data_dir / "ReShade.ini"
            ini_path.write_text(ini_path.read_text(encoding="utf-8") + "DumpFrame=5\r\n", encoding="utf-8")

            inject_log = case_dir / "inject.log"
            res = subprocess.run(
                [
                    str(launcher),
                    "--inject-test",
                    str(host_exe),
                    "--timeout",
                    "20",
                    "--log",
                    str(inject_log),
                    "--",
                    str(img),
                    "1280",
                    "720",
                    "--seconds",
                    "3",
                ],
                cwd=case_dir,
                env=self._offline_env(),
                timeout=60,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            inject_text = inject_log.read_text(encoding="utf-8")
            self.assertEqual(res.returncode, 0, inject_text)

            # Host game directory must remain 100% untouched.
            self.assertEqual([p.name for p in host_dir.iterdir()], ["fakegame12.exe"])

            # ReShade.log must live in Volta-Data with zero WARN/ERROR and clean addon + marker load.
            rs_log = data_dir / "ReShade.log"
            self.assertTrue(rs_log.is_file(), inject_text)
            rs_text = rs_log.read_text(encoding="utf-8", errors="replace")
            self.assertIn('Registered add-on "Volta DLSS 5"', rs_text)
            self.assertIn("VoltaDLSS5.fx", rs_text)
            self.assertIn("[Volta DLSS 5] attached to D3D12 swap chain", rs_text)
            bad_lines = [ln for ln in rs_text.splitlines() if "| WARN  |" in ln or "| ERROR |" in ln]
            self.assertEqual(bad_lines, [], f"Unexpected warnings/errors in {rs_log}:\n" + "\n".join(bad_lines))

            # Verify default relative dump directory pixel-exact output using tools/venv check_shared_dump.py.
            dump_dir = data_dir / "volta-dlss5-dump"
            self.assertTrue((dump_dir / "meta.txt").is_file(), f"No dump in {dump_dir}\n{rs_text}")
            if VENV_PY.is_file():
                chk = subprocess.run(
                    [str(VENV_PY), str(core.ROOT / "tools/check_shared_dump.py"), str(dump_dir)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

            # 3. Tampered pack must fail --verify cleanly.
            (data_dir / "vdlss_small.pack").write_bytes(b"corrupted")
            tamper_log = case_dir / "tamper.log"
            res = subprocess.run(
                [str(launcher), "--verify", "--log", str(tamper_log)],
                cwd=case_dir,
                env=self._offline_env(),
                timeout=60,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            tamper_text = tamper_log.read_text(encoding="utf-8")
            self.assertEqual(res.returncode, 1, tamper_text)
            self.assertIn("checksum mismatch", tamper_text.lower())

    def test_cross_il_cancel_event_stops_waiting_loader(self):
        bundle_dir = self.root / "cancel-test"
        with ZipFile(SILVER_ZIP) as archive:
            archive.extract("Volta-Data/dlss5.exe", bundle_dir)
            archive.extract("Volta-Data/ReShade64.asi", bundle_dir)
        data_dir = bundle_dir / "Volta-Data"
        proc = subprocess.Popen(
            [
                str(data_dir / "dlss5.exe"),
                "--target",
                "VoltaCancelTestNonExistent.exe",
                "--reshade",
                str(data_dir / "ReShade64.asi"),
                "--timeout",
                "30",
            ],
            cwd=data_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            sleep(0.35)
            self.assertIsNone(proc.poll(), "dlss5.exe exited prematurely before cancel signal")
            self.assertTrue(app.signal_cancel_event(), "Failed to signal Local\\VoltaNRLoaderCancel")
            out, _ = proc.communicate(timeout=3)
            text = app.decode_line(out)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("cancelled by user", text.lower(), text)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


class FakeBackend:
    zh_name = "白银之城"
    en_name = "Silver Palace"
    targets = ["SilverPalaceClient-Win64-Shipping.exe"]

    def __init__(self):
        self.bundle_ok = True
        self.running: list[tuple[str, int]] = []
        self.cancel_event = Event()
        self.cancelled_called = False
        self.succeed_arm = True

    def verify_bundle(self):
        if self.bundle_ok:
            return True, ["离线校验通过"], ["Offline bundle verified"]
        return False, ["缺少模型包"], ["Missing model pack"]

    def running_targets(self):
        return list(self.running)

    def gpu_status(self):
        return "pinned", "已锁定高性能 GPU", "High Performance GPU pinned"

    def open_data_folder(self):
        pass

    def cancel(self):
        self.cancelled_called = True
        self.cancel_event.set()

    def arm_injection(self, report, timeout=300):
        report("stage", "waiting")
        report("log", "waiting up to 300 s...")
        if self.cancel_event.wait(0.2):
            return False, "已取消注入等待。", "Injection wait cancelled.", ["cancelled by user"]
        if self.succeed_arm:
            report("stage", "attached")
            return True, "挂载成功（3840x2160）。", "Attached (3840x2160).", ["[Volta DLSS 5] attached to D3D12"]
        return False, "注入失败", "Injection failed", ["direct inject [600]"]


class InjectLauncherUITests(unittest.TestCase):
    def setUp(self):
        self.root = ui.tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.enterContext(patch.object(ui, "messagebox"))
        self.backend = FakeBackend()

    def settle(self, win: ui._LauncherWindow, limit: float = 3.0) -> None:
        deadline = monotonic() + limit
        while win.busy and monotonic() < deadline:
            self.root.update()
            sleep(0.01)

    def test_ready_toggle_language_and_arm_success(self):
        win = ui._LauncherWindow(self.root, self.backend)
        self.settle(win)
        self.assertEqual(win.status_key, "ready")
        self.assertEqual(str(win.primary_btn["state"]), "normal")

        old_lang = win.language
        win.switch_language()
        self.assertNotEqual(win.language, old_lang)

        win.on_primary()
        self.settle(win)
        self.assertEqual(win.status_key, "done")
        self.assertFalse(win.arming)

    def test_bad_bundle_and_running_game_block_arm(self):
        self.backend.bundle_ok = False
        win = ui._LauncherWindow(self.root, self.backend)
        self.settle(win)
        self.assertEqual(win.status_key, "bad_bundle")
        self.assertEqual(str(win.primary_btn["state"]), "disabled")

        self.backend.bundle_ok = True
        self.backend.running = [("SilverPalaceClient-Win64-Shipping.exe", 1234)]
        win.run_check()
        self.settle(win)
        self.assertEqual(win.status_key, "game_running")
        self.assertEqual(str(win.primary_btn["state"]), "disabled")

    def test_cancel_while_waiting(self):
        win = ui._LauncherWindow(self.root, self.backend)
        self.settle(win)
        win.on_primary()
        deadline = monotonic() + 2.0
        while win.status_key != "waiting" and monotonic() < deadline:
            self.root.update()
            sleep(0.01)
        self.assertTrue(win.arming)
        win.on_primary()  # triggers cancel
        self.settle(win)
        self.assertTrue(self.backend.cancelled_called)
        self.assertEqual(win.status_key, "cancelled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
