"""Exercise the actual frozen installer from the offline ZIP. No game or user profile is used."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import install_reshade as core
    from package_addon import OFFLINE, OUTPUT


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=core.BUILD))).resolve()
        self.bundle = self.root / "离线包"
        self.local = self.root / "local"
        self.profile = self.local / "Volta-DLSS5"
        self.game = self.root / "Game 目录"
        self.game.mkdir()
        self.exe = self.game / "VoltaSetupTestFixture.exe"
        self.exe.write_bytes(b"never run")

    def setup_command(self, action, *args, expected=0):
        env = dict(os.environ, LOCALAPPDATA=str(self.local), NO_PROXY="",
                   HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1")
        process = subprocess.run([self.bundle / "Volta-Setup.exe", self.exe, action, *args],
                                 cwd=self.root, env=env, timeout=90, creationflags=subprocess.CREATE_NO_WINDOW)
        log = (self.profile / "setup.log").read_text(encoding="utf-8")
        self.assertEqual(process.returncode, expected, log)
        self.assertFalse((self.profile / "runtime-cache").exists(), log)
        return log

    def test_release_separation(self):
        with ZipFile(OUTPUT) as archive:
            self.assertIn("Volta-Setup.exe", archive.namelist())
            self.assertFalse(any(n.startswith("Volta-Data/") or n.endswith((".safetensors", ".pack", "ReShade64.dll",
                                  "OptiScaler.dll", "libxess.dll")) for n in archive.namelist()))
            self.assertIsNone(archive.testzip())

    def test_clean_offline_install_update_uninstall(self):
        with ZipFile(OFFLINE) as archive:
            self.assertEqual([n for n in archive.namelist() if n.endswith((".safetensors", ".pack"))],
                             ["Volta-Data/vdlss_small.pack"])
            archive.extractall(self.bundle)
        pack = self.bundle / "Volta-Data/vdlss_small.pack"
        expected = core.digest(core.BUILD / "packs/vdlss_small.pack")
        self.assertEqual(core.digest(pack), expected)
        # The runtime cache is empty and neither --mode nor --model is provided.
        dlss = self.game / "Plugins/DLSS/nvngx_dlss.dll"
        dlss.parent.mkdir(parents=True)
        dlss.write_bytes(b"native")
        ini = self.game / "ReShade.ini"
        original = b"[GENERAL]\nPresetPath=MyPreset.ini\n[VOLTA-DLSS5]\nPass2Skin=42\n"
        ini.write_bytes(original)
        self.setup_command("--install")
        self.assertEqual(dlss.read_bytes(), b"native")
        self.assertEqual(core.digest(self.game / "vdlss_small.pack"), expected)
        self.assertEqual(core.digest(self.game / "volta-dlss5.addon64"), core.digest(core.NATIVE / "volta-dlss5.addon64"))
        self.assertEqual(core.digest(self.game / "dxgi.dll"), core.OPTISCALER_SHA256["OptiScaler.dll"])
        self.assertEqual(core.digest(self.game / "ReShade64.dll"), core.DLL_FILE[1])
        self.assertIn(b"ManageDlssOutput=1", ini.read_bytes())
        self.assertIn(b"Pass2Skin=42", ini.read_bytes())
        config = self.game / "OptiScaler.ini"
        text = config.read_text(encoding="utf-8")
        self.assertIn("Dx12Upscaler=xess", text)
        self.assertIn(f"XeSSPath={self.game / 'OptiScaler/libxess.dll'}", text)
        config.write_text(text.replace("Dx12Upscaler=xess", "Dx12Upscaler=VoltaFSR"), encoding="utf-8")
        self.setup_command("--install")
        self.assertIn(b"Dx12Upscaler=VoltaFSR", config.read_bytes())
        self.setup_command("--uninstall")
        self.assertEqual(ini.read_bytes(), original)
        self.assertEqual({p for p in self.game.rglob("*") if p.is_file()}, {dlss, ini, self.exe})

        dlss.unlink()
        self.setup_command("--install")
        self.assertEqual(core.digest(self.game / "dxgi.dll"), core.DLL_FILE[1])
        self.assertFalse(config.exists())
        self.assertEqual(core.digest(self.game / "vdlss_small.pack"), expected)
        self.setup_command("--uninstall")
        self.assertEqual(ini.read_bytes(), original)

        pack.write_bytes(b"truncated")
        self.assertIn("checksum mismatch", self.setup_command("--install", expected=1))
        self.assertEqual({p for p in self.game.rglob("*") if p.is_file()}, {ini, self.exe})

    def test_offline_native_fsr_xess_approval_repair_uninstall(self):
        with ZipFile(OFFLINE) as archive:
            archive.extractall(self.bundle)
        vendors = self.bundle / "Volta-Data/optiscaler-pinned/OptiScaler"
        libraries = {
            "amd_fidelityfx_upscaler_dx12.dll": ("volta_native_ffx.dll", "volta_fsr_backend.dll"),
            "libxess.dll": ("volta_native_xess.dll", "volta_xess_backend.dll"),
        }
        for name in libraries:
            self.assertEqual(core.digest(vendors / name), core.OPTISCALER_SHA256[f"OptiScaler/{name}"])
            shutil.copyfile(vendors / name, self.game / name)

        def snapshot():
            return {p.relative_to(self.game): core.digest(p) for p in self.game.rglob("*") if p.is_file()}

        def approve(action, previous=None):
            # Reject an unapproved install and stale tokens from the previous operation.
            before = snapshot()
            stale = ("--approve", previous) if previous else ()
            denied = self.setup_command(action, *stale, expected=1)
            self.assertIn("require approval", denied)
            self.assertEqual(snapshot(), before)
            preview = self.setup_command(action, "--dry-run")
            self.assertEqual(snapshot(), before)
            tokens = re.findall(r"^--approve ([0-9a-f]{64})$", preview, re.MULTILINE)
            self.assertEqual(len(tokens), 1, preview)
            self.assertNotEqual(tokens[0], previous)
            self.setup_command(action, "--approve", tokens[0])
            return tokens[0]

        originals = snapshot()
        install_token = approve("--install")
        self.assertEqual(core.digest(self.game / "dxgi.dll"), core.DLL_FILE[1])
        self.assertFalse((self.game / "OptiScaler.ini").exists())
        self.assertFalse((self.game / "OptiScaler").exists())
        self.assertIn(b"ManageDlssOutput=0", (self.game / "ReShade.ini").read_bytes())
        self.assertEqual(core.digest(self.game / "volta-dlss5.addon64"), core.digest(core.NATIVE / "volta-dlss5.addon64"))
        for name, (adapter, backend) in libraries.items():
            self.assertEqual(core.digest(self.game / name), core.digest(core.NATIVE / adapter))
            self.assertEqual(core.digest(self.game / "backend" / backend), originals[Path(name)])
        self.setup_command("--check")
        installed = snapshot()

        missing = self.game / "backend/volta_xess_backend.dll"
        missing.unlink()
        self.assertIn(missing.name, self.setup_command("--check", expected=2))
        self.assertFalse(missing.exists())
        repair_token = approve("--repair", install_token)
        self.assertEqual(snapshot(), installed)
        self.setup_command("--check")
        approve("--uninstall", repair_token)
        self.assertEqual(snapshot(), originals)


if __name__ == "__main__":
    unittest.main(verbosity=2)
