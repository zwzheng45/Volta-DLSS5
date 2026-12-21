"""Run with python tools/test_install_reshade.py. All installed files are temporary fixtures."""
from __future__ import annotations

import configparser
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

# Also support "python -m unittest tools.test_install_reshade" from the repository root.
with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import install_reshade as installer


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class InstallTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.game = root / "Example Game"
        self.exe = put(self.game / "Game.exe", b"game")
        self.build = root / "build"
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=str(root / "local")))
        self.package = self.build / "optiscaler-pinned"
        self.pack = put(self.build / "packs/vdlss_small.pack", b"pack")
        reshade = put(root / "ReShade64.dll", b"ReShade")
        for name in ("volta-dlss5.addon64", "VoltaDLSS5.fx", "volta_xess_provider.dll", "volta_fsr.dll"):
            put(self.build / "native" / name, name.encode())
        self.enterContext(patch.multiple(installer, BUILD=self.build, NATIVE=self.build / "native",
                                         RESHADE=reshade, DLL_FILE=(reshade.name, installer.digest(reshade))))
        self.tasklist = self.enterContext(patch.object(installer.subprocess, "check_output"))
        self.tasklist.return_value.decode.return_value = ""
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def prepare_opti(self):
        keys = """EnableDlssInputs EnableXeSSInputs EnableFsr2Inputs EnableFsr3Inputs EnableFfxInputs
                  UseFsr2Inputs UseFsr3Inputs UseFfxInputs FGInput FGOutput OverlayMenu LoadAsiPlugins
                  CheckForUpdate LogToFile LogLevel LogToConsole OpenConsole
                  Dxgi Registry""".split()
        template = ("[Upscalers]\nDx12Upscaler=auto\n[Libraries]\nXeSSPath=auto\n"
                    "[UpscaleRatio]\nUpscaleRatioOverrideEnabled=auto\nUpscaleRatioOverrideValue=auto\n"
                    "[Plugins]\nLoadReshade=auto\n[ProcessFilter]\nTargetProcessName=auto\n"
                    "[Inputs]\n" + "".join(f"{key}=auto\n" for key in keys))
        pins = {}
        for name in installer.OPTISCALER_SHA256:
            data = template.encode() if name == "OptiScaler.ini" else name.encode()
            pins[name] = installer.digest(put(self.package / name, data))
        self.enterContext(patch.object(installer, "OPTISCALER_SHA256", pins))

    def deploy(self, *args):
        with patch.object(sys, "argv", ["install_reshade.py", str(self.exe), *args]):
            installer.main()

    def snapshot(self):
        return {p.relative_to(self.game): p.read_bytes() for p in self.game.rglob("*") if p.is_file()}

    def test_auto_finds_dlss_in_game_subdirectories(self):
        self.prepare_opti()
        for name in ("NVNGX_DLSS.dll", "SL.DLSS.dll"):
            with self.subTest(name=name):
                base = self.game / name.split(".")[0]
                self.exe = put(base / "Example.exe", b"game")
                original = put(base / "bin/plugins" / name, b"game library")
                self.deploy()
                self.assertEqual((base / "dxgi.dll").read_bytes(), b"OptiScaler.dll")
                self.assertEqual(original.read_bytes(), b"game library")

    def test_unreal_detects_project_and_engine_plugins_only(self):
        for plugins in ("Project/Plugins", "Engine/Plugins"):
            with self.subTest(plugins=plugins):
                root = self.game / plugins.split("/")[0]
                exe = put(root / "Project/Binaries/Win64/Example-Win64-Shipping.exe", b"game")
                put(root / "OtherProject/Plugins/nvngx_dlss.dll", b"unrelated")
                self.assertFalse(installer.detect(exe))
                put(root / plugins / "Runtime/NVIDIA/DLSS/Binaries/Win64/nvngx_dlss.dll", b"game library")
                self.assertTrue(installer.detect(exe))
                self.assertFalse(installer.detect(exe, "present"))

    def test_auto_ignores_backups_and_optiscaler(self):
        for directory in ("Backup", "old/BACKUPS", "OptiScaler", "tools/optiscaler", "Saved", "Saves"):
            put(self.game / directory / "plugins/nvngx_dlss.dll", b"not in use")
            put(self.game / directory / "sl.dlss.dll", b"not in use")
        self.assertFalse(installer.detect(self.exe))
        self.deploy()
        self.assertEqual((self.game / "dxgi.dll").read_bytes(), b"ReShade")

    def test_auto_uses_dlss_and_preserves_user_settings(self):
        self.prepare_opti()
        original = put(self.game / "nvngx_dlss.dll", b"original")
        put(self.game / "dxgi.dll", b"ReShade")
        ini = put(self.game / "ReShade.ini", b"[VOLTA-DLSS5]\nLanguage=en\nPasses=2\nPass2FollowPass1=0\n"
                  b"Pass2Style=2\nPass2Skin=37\n[OTHER]\nRoute=9\n")
        self.deploy()
        self.assertEqual(original.read_bytes(), b"original")
        self.assertEqual((self.game / "dxgi.dll").read_bytes(), b"OptiScaler.dll")
        self.assertEqual((self.game / "ReShade64.dll").read_bytes(), b"ReShade")
        config = configparser.ConfigParser()
        config.read([ini, self.game / "OptiScaler.ini"], encoding="utf-8-sig")
        self.assertEqual(config["Upscalers"]["Dx12Upscaler"], "xess")
        self.assertTrue(config["Inputs"].getboolean("EnableDlssInputs"))
        self.assertEqual(config["OTHER"]["Route"], "9")
        for key, value in dict(Language="en", Passes="2", Pass2FollowPass1="0", Pass2Style="2",
                               Pass2Skin="37", Route="0", Position="5", OptiScalerDlssOnly="1",
                               ManageDlssOutput="1").items():
            self.assertEqual(config["VOLTA-DLSS5"][key], value, key)

    def test_auto_without_dlss_needs_no_optiscaler(self):
        before = self.snapshot()
        self.deploy("--dry-run")
        self.assertEqual(self.snapshot(), before)
        self.tasklist.assert_not_called()
        self.deploy()
        self.assertEqual((self.game / "dxgi.dll").read_bytes(), b"ReShade")
        self.assertEqual((self.game / "vdlss_small.pack").read_bytes(), b"pack")
        self.assertFalse(any(self.game.glob("OptiScaler*")))

    def test_present_skips_optiscaler_even_with_dlss(self):
        put(self.game / "nvngx_dlss.dll", b"original")
        self.deploy("--mode", "present")
        self.assertEqual((self.game / "dxgi.dll").read_bytes(), b"ReShade")
        self.assertFalse(any(self.game.glob("OptiScaler*")))

    def test_dlss_can_be_selected_without_local_dlss_dll(self):
        self.prepare_opti()
        self.deploy("--mode", "dlss")
        self.assertEqual((self.game / "dxgi.dll").read_bytes(), b"OptiScaler.dll")
        self.assertFalse((self.game / "nvngx_dlss.dll").exists())

    def test_upgrade_preserves_panel_and_optiscaler_choices(self):
        self.prepare_opti()
        put(self.game / "nvngx_dlss.dll", b"original")
        self.deploy()
        ini = put(self.game / "ReShade.ini", b"; Custom profile\r\n[VOLTA-DLSS5]\r\nRoute=1\r\nPosition=3\r\nTemporal=0\r\n"
                  b"Language=en\r\nSkin=85\r\nEditStrength=1.25\r\nPasses=3\r\nPass2FollowPass1=0\r\nPass2Skin=37\r\n"
                  b"DeltaPasses=0.5\r\nOptiScalerDlssOnly=1\r\nManageDlssOutput=1\r\n")
        opti = self.game / "OptiScaler.ini"
        opti.write_bytes(opti.read_bytes().replace(b"Dx12Upscaler=xess", b"Dx12Upscaler=fsr31")
                         .replace(b"UpscaleRatioOverrideEnabled=false", b"UpscaleRatioOverrideEnabled=true")
                         .replace(b"UpscaleRatioOverrideValue=auto", b"UpscaleRatioOverrideValue=1.5"))
        output = put(self.game / "OptiScaler/volta_output.ini", b"[Volta]\r\nNative=1\r\n")
        settings = {p: p.read_bytes() for p in (ini, opti, output)}
        put(self.build / "native/volta-dlss5.addon64", b"updated add-on")
        self.deploy()
        self.assertEqual((self.game / "volta-dlss5.addon64").read_bytes(), b"updated add-on")
        for path, data in settings.items():
            self.assertEqual(path.read_bytes(), data, path.name)

    def test_reinstall_is_a_noop(self):
        self.prepare_opti()
        receipt = installer.receipt_path(self.exe)
        for mode in ("present", "dlss"):
            with self.subTest(mode=mode):
                self.deploy("--mode", mode)
                before, record = self.snapshot(), receipt.read_bytes()
                backups = set(receipt.parent.iterdir())
                self.tasklist.reset_mock()
                self.deploy("--mode", mode)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(receipt.read_bytes(), record)
                self.assertEqual(set(receipt.parent.iterdir()), backups)
                self.tasklist.assert_not_called()

    def test_present_to_dlss_to_present_and_uninstall(self):
        self.prepare_opti()
        put(self.game / "nvngx_dlss.dll", b"original library")
        put(self.game / "OptiScaler/user.txt", b"unmanaged")
        ini = put(self.game / "ReShade.ini", b"[VOLTA-DLSS5]\nSkin=54\nLanguage=en\n")
        original = self.snapshot()
        self.deploy("--mode", "present")
        present = self.snapshot()
        self.deploy("--mode", "dlss")
        self.assertEqual((self.game / "dxgi.dll").read_bytes(), b"OptiScaler.dll")
        self.assertEqual((self.game / "ReShade64.dll").read_bytes(), b"ReShade")
        self.assertIn(b"ManageDlssOutput=1", ini.read_bytes())
        self.deploy("--mode", "present")
        for key in (b"ManageDlssOutput=0", b"OptiScalerDlssOnly=0", b"Skin=54", b"Language=en"):
            self.assertIn(key, ini.read_bytes())
        present[Path("ReShade.ini")] = ini.read_bytes()
        self.assertEqual(self.snapshot(), present)
        self.deploy("--uninstall")
        self.assertEqual(self.snapshot(), original)
        self.assertFalse(installer.receipt_path(self.exe).exists())

    def test_external_dll_change_blocks_uninstall_before_any_writes(self):
        self.prepare_opti()
        self.deploy("--mode", "dlss")
        receipt = installer.receipt_path(self.exe)
        record = receipt.read_bytes()
        self.tasklist.reset_mock()
        for name, data in (("OptiScaler/libxess.dll", b"external"), ("dxgi.dll", b"external"), ("dxgi.dll", b"ReShade")):
            with self.subTest(name=name, replacement=data):
                dll = self.game / name
                managed = dll.read_bytes()
                dll.write_bytes(data)
                before = self.snapshot()
                with self.assertRaisesRegex(ValueError, dll.name):
                    installer.install(self.exe, {}, False, remove=True)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(receipt.read_bytes(), record)
                self.tasklist.assert_not_called()
                dll.write_bytes(managed)

    def test_managed_uninstall_restores_originals_and_keeps_unowned_files(self):
        self.prepare_opti()
        put(self.game / "dxgi.dll", b"ReShade")
        put(self.game / "ReShade64.dll", b"ReShade")  # Already identical, so the installer must not claim it.
        put(self.game / "ReShade.ini", b"; Original profile\n[OTHER]\nCustom=1\n")
        put(self.game / "reshade-shaders/Shaders/User.fx", b"user shader")
        original = self.snapshot()
        self.deploy("--mode", "dlss")
        put(self.game / "ReShade.ini", b"[VOLTA-DLSS5]\nSkin=25\n")
        installed = self.snapshot()
        self.tasklist.reset_mock()
        self.deploy("--uninstall", "--dry-run")
        self.assertEqual(self.snapshot(), installed)
        self.tasklist.assert_not_called()
        self.deploy("--uninstall")
        self.assertEqual(self.snapshot(), original)
        receipt = installer.receipt_path(self.exe)
        self.assertFalse(receipt.exists())
        self.assertIn(installed[Path("ReShade.ini")], [p.read_bytes() for p in receipt.parent.glob("*/ReShade.ini")])
        with self.assertRaisesRegex(ValueError, "No installation record"):
            installer.install(self.exe, {}, False, remove=True)
        self.assertEqual(self.snapshot(), original)

    def test_conflicting_loader_aborts_before_writes(self):
        put(self.game / "dxgi.dll", b"unrelated")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "dxgi.dll"):
            files = installer.plan(self.exe, self.pack, self.package, "auto")
            installer.install(self.exe, files, False)
        self.assertEqual(self.snapshot(), before)
        self.tasklist.assert_not_called()

    def native_game(self):
        # Use tiny fixtures for ownership tests. The release test uses actual x64 vendor DLLs.
        self.enterContext(patch.object(installer.sr, "compatible", return_value=True))
        for adapter in installer.sr.NATIVE.values():
            put(self.build / "native" / adapter.binary, adapter.binary.encode())
        for name in ("plugins/amd_fidelityfx_dx12.dll", "libxess.dll"):
            put(self.game / name, name.encode())

    def proposed(self, mode="auto", **kw):
        return installer.plan(self.exe, self.pack, self.package, mode, **kw)

    def apply(self, files, yes=True, **kw):
        return installer.install(self.exe, files, False, confirm=lambda zh, en: yes, **kw)

    def test_native_only_consent_backup_and_fresh_consent_on_removal(self):
        self.native_game()
        original = self.snapshot()
        files = self.proposed()
        self.assertEqual(len(files.native), 2)
        self.assertFalse(files.dlss)
        for consent in (None, lambda zh, en: False):
            with self.assertRaises(InterruptedError):
                installer.install(self.exe, files, False, confirm=consent)
            self.assertEqual(original, self.snapshot())
            self.assertFalse(installer.receipt_path(self.exe).exists())
        self.apply(files)
        self.assertFalse(installer.check(self.exe)[0])
        for name in files.native:
            self.assertEqual((self.game / installer.sr.backend_name(name)).read_bytes(), original[Path(name)])
        installed = self.snapshot()
        with self.assertRaises(InterruptedError):
            self.apply({}, False, remove=True)
        self.assertEqual(installed, self.snapshot())
        self.assertIsNone(installer.install(self.exe, self.proposed(), False))
        self.apply({}, remove=True)
        self.assertEqual(original, self.snapshot())

    def test_ue_plugins_and_coexisting_dlss_provider_remain_separate(self):
        self.prepare_opti()
        self.native_game()
        self.exe = put(self.game / "Project/Binaries/Win64/game.exe", b"game")
        xess = put(self.game / "Engine/Plugins/XeSS/Binaries/Win64/libxess.dll", b"Intel")
        put(self.exe.parent / "sl.dlss.dll", b"Streamline")
        initial = self.snapshot()
        files = self.proposed()
        self.assertEqual(len(files.native), 1)
        self.assertTrue(files.dlss)
        self.apply(files)
        self.assertEqual(xess.read_bytes(), b"volta_native_xess.dll")
        self.assertEqual((self.exe.parent / "OptiScaler/libxess.dll").read_bytes(), b"volta_xess_provider.dll")
        self.assertFalse(installer.check(self.exe)[0])
        self.apply({}, remove=True)
        self.assertEqual(initial, self.snapshot())

    def test_invalid_or_unversioned_dll_is_left_alone(self):
        original = put(self.game / "libxess.dll", b"unknown")
        self.assertIn("Unsupported", installer.preview(self.exe, "auto", installer.NATIVE, None)[1])
        self.deploy()
        self.assertFalse((self.game / "backend").exists())
        self.assertEqual(original.read_bytes(), b"unknown")

    def test_changed_game_library_blocks_repair_and_restore(self):
        self.native_game()
        self.apply(self.proposed())
        xess = self.game / "libxess.dll"
        xess.write_bytes(b"new game version")
        snapshot = self.snapshot()
        self.assertTrue(installer.check(self.exe)[0])
        with self.assertRaisesRegex(ValueError, "libxess.dll"):
            self.apply(self.proposed(repair=True))
        with self.assertRaisesRegex(ValueError, "libxess.dll"):
            self.apply({}, remove=True)
        self.assertEqual(snapshot, self.snapshot())

    def test_missing_managed_adapter_requires_approval_even_with_valid_backup(self):
        self.native_game()
        original = self.snapshot()
        self.apply(self.proposed())
        xess = self.game / "libxess.dll"
        xess.unlink()
        with self.assertRaises(InterruptedError):
            self.apply(self.proposed(repair=True), False)
        self.apply(self.proposed(repair=True))
        self.assertFalse(installer.check(self.exe)[0])
        xess.unlink()
        self.apply({}, remove=True)
        self.assertEqual(original, self.snapshot())

    def test_manual_upgrade_receipt_reconciled_on_repair(self):
        self.deploy()
        for directory in (self.game, installer.NATIVE):
            (directory / "volta-dlss5.addon64").write_bytes(b"current release")
        self.assertTrue(installer.check(self.exe)[0])
        self.deploy("--repair")
        self.assertFalse(installer.check(self.exe)[0])
        self.deploy("--uninstall")

    def test_wrong_section_detected_on_audit(self):
        self.prepare_opti()
        self.deploy("--mode", "dlss")
        opti = self.game / "OptiScaler.ini"
        opti.write_bytes(opti.read_bytes().replace(b"[Inputs]", b"[Unrelated]"))
        self.assertIn("EnableDlssInputs", installer.check(self.exe)[2])

    def test_repair_restores_backend_only_with_new_consent(self):
        self.native_game()
        self.apply(self.proposed())
        path = self.game / "backend/volta_xess_backend.dll"
        path.unlink()
        self.assertTrue(installer.check(self.exe)[0])
        with self.assertRaises(InterruptedError):
            self.apply(self.proposed(repair=True), False)
        self.assertFalse(path.exists())
        self.apply(self.proposed(repair=True))
        self.assertEqual(path.read_bytes(), b"libxess.dll")
        self.assertFalse(installer.check(self.exe)[0])

    def test_repair_managed_configuration_keeps_user_controls(self):
        self.prepare_opti()
        self.deploy("--mode", "dlss")
        ini = self.game / "ReShade.ini"
        ini.write_bytes(ini.read_bytes().replace(b"ManageDlssOutput=1", b"ManageDlssOutput=0") + b"Pass2Skin=37\r\n")
        opti = self.game / "OptiScaler.ini"
        opti.write_bytes(opti.read_bytes().replace(b"EnableDlssInputs=true", b"EnableDlssInputs=false"))
        (self.game / "vdlss_small.pack").unlink()
        status, _, details = installer.check(self.exe)
        self.assertTrue(status)
        for key in ("ManageDlssOutput", "EnableDlssInputs", "vdlss_small.pack"):
            self.assertIn(key, details)
        self.deploy("--repair")
        self.assertIn(b"Pass2Skin=37", ini.read_bytes())
        self.assertFalse(installer.check(self.exe)[0])

    def test_keep_foreign_dxgi_and_confirm_alternate_loader(self):
        self.prepare_opti()
        dxgi = put(self.game / "dxgi.dll", b"HDR plugin")
        with self.assertRaises(InterruptedError):
            self.apply(self.proposed("dlss"), False)
        self.apply(self.proposed("dlss"))
        self.assertEqual((self.game / "winmm.dll").read_bytes(), b"OptiScaler.dll")
        self.assertEqual(dxgi.read_bytes(), b"HDR plugin")
        self.apply({}, remove=True)
        self.assertFalse((self.game / "winmm.dll").exists())
        self.assertEqual(dxgi.read_bytes(), b"HDR plugin")

    def test_native_rollback_after_failure_and_corrupt_backup_protection(self):
        self.native_game()
        before = self.snapshot()
        replace = os.replace
        def fail(src, dst):
            if dst == self.game / "dxgi.dll":
                raise OSError("abort")
            replace(src, dst)
        with patch.object(os, "replace", fail), self.assertRaisesRegex(OSError, "abort"):
            self.apply(self.proposed())
        self.assertEqual(before, self.snapshot())
        backup = self.apply(self.proposed())
        (backup / "libxess.dll").write_bytes(b"corrupt")
        self.assertTrue(installer.check(self.exe)[0])
        installed = self.snapshot()
        with self.assertRaisesRegex(ValueError, "backup"):
            self.apply({}, remove=True)
        self.assertEqual(installed, self.snapshot())

    def test_partial_staging_write_cleans_only_own_file_and_rolls_back(self):
        put(self.game / "ReShade.ini", b"original settings")
        put(self.game / ".volta-other.tmp", b"unrelated temporary file")
        before = self.snapshot()

        def fail_copy(src, stream):
            self.assertEqual(Path(stream.name).parent, self.game)
            self.assertEqual((self.game / "ReShade.ini").read_bytes(), b"new")
            self.assertTrue((self.game / "volta-dlss5.addon64").is_file())
            stream.write(src.read(2))
            raise OSError("incomplete staging write")

        files = {"ReShade.ini": b"new", "volta-dlss5.addon64": b"addon", "dxgi.dll": installer.RESHADE}
        with patch.object(installer.shutil, "copyfileobj", fail_copy), self.assertRaisesRegex(OSError, "incomplete staging"):
            installer.install(self.exe, files, False)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(installer.receipt_path(self.exe).exists())

    def test_failure_restores_overwritten_files_and_removes_new_files(self):
        put(self.game / "ReShade.ini", b"original settings")
        before = self.snapshot()
        replace = os.replace

        def fail_last(src, dst):
            if dst == self.game / "dxgi.dll":
                self.assertEqual((self.game / "ReShade.ini").read_bytes(), b"new")
                self.assertTrue((self.game / "volta-dlss5.addon64").is_file())
                raise OSError("simulated failure")
            replace(src, dst)

        files = {"ReShade.ini": b"new", "volta-dlss5.addon64": b"addon", "dxgi.dll": b"loader"}
        with patch.object(os, "replace", fail_last), self.assertRaisesRegex(OSError, "simulated failure"):
            installer.install(self.exe, files, False)
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
