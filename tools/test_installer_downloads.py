"""Offline installer cache tests. Run with python tools/test_installer_downloads.py."""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    import installer_downloads as downloads


class DownloadTests(unittest.TestCase):
    def setUp(self):
        build = Path(__file__).resolve().parents[1] / "build"
        build.mkdir(exist_ok=True)
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory(dir=build)))
        self.setup = self.cache / "setup.exe"
        self.dll = self.cache / "ReShade64.dll"
        self.opti = self.cache / "optiscaler-pinned"
        self.events = []
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as package:
            package.writestr(self.dll.name, b"runtime")
        self.data = buf.getvalue()
        pin = ("bin/setup.exe", "https://example.org/setup.exe", downloads.digest(self.data))
        self.enterContext(patch.object(downloads, "INSTALLER_FILE", pin))
        self.enterContext(patch.object(downloads, "DLL_FILE", ("bin/ReShade64.dll", downloads.digest(b"runtime"))))
        self.open = self.enterContext(patch.object(downloads.urllib.request, "build_opener")).return_value.open
        self.open.side_effect = AssertionError("unexpected network access")

    def ensure(self, dlss=False):
        return downloads.ensure_runtimes(self.cache, dlss, self.events.append)

    def test_present_only_then_repair_from_original_setup(self):
        self.open.side_effect = [io.BytesIO(self.data)]
        self.assertEqual(self.ensure(), (self.dll, self.opti))
        self.assertEqual(self.events, ["reshade"])
        self.assertFalse(self.opti.exists())
        self.assertEqual(self.setup.read_bytes(), self.data)
        self.dll.write_bytes(b"damaged")
        self.ensure()
        self.assertEqual(self.dll.read_bytes(), b"runtime")
        self.open.assert_called_once()

    def test_bad_download_never_replaces_cache(self):
        self.setup.write_bytes(b"prior file")
        self.open.side_effect = [io.BytesIO(b"wrong download")]
        with self.assertRaisesRegex(ValueError, "SHA-256.*setup.exe"):
            self.ensure()
        self.assertEqual(self.setup.read_bytes(), b"prior file")
        self.assertEqual(list(self.cache.iterdir()), [self.setup])

    def test_bad_dll_never_replaces_cache(self):
        self.setup.write_bytes(self.data)
        self.dll.write_bytes(b"prior DLL")
        with patch.object(downloads, "DLL_FILE", (self.dll.name, downloads.digest(b"other"))):
            with self.assertRaisesRegex(ValueError, "SHA-256.*ReShade64.dll"):
                self.ensure()
        self.assertEqual(self.dll.read_bytes(), b"prior DLL")

    def test_cached_files_need_no_archives_or_network(self):
        self.dll.write_bytes(b"runtime")
        self.opti.mkdir()
        (self.opti / "OptiScaler.dll").write_bytes(b"opti")
        with patch.object(downloads, "OPTISCALER_SHA256", {"OptiScaler.dll": downloads.digest(b"opti")}):
            self.assertEqual(self.ensure(True), (self.dll, self.opti))
        self.assertEqual(self.events, [])

    def test_pinned_7z_offline_repair_checks_all_members_before_use(self):
        try:
            import py7zr
        except ImportError:
            self.skipTest("use the setup venv to test actual 7z archives")
        self.setup.write_bytes(self.data)
        archive = self.cache / "opti.7z"
        files = {"OptiScaler.ini": b"config", "OptiScaler/libxess.dll": b"xess"}
        with py7zr.SevenZipFile(archive, "w") as package:
            for name, data in files.items():
                package.writestr(data, name)
            package.writestr(b"not needed", "setup.bat")
        pin = (archive.name, "https://example.org/opti.7z", downloads.digest(archive))
        hashes = {name: downloads.digest(data) for name, data in files.items()}
        with patch.object(downloads, "OPTISCALER_FILE", pin), patch.object(downloads, "OPTISCALER_SHA256", hashes):
            self.ensure(True)
            self.assertEqual(self.events, ["reshade", "optiscaler", "extract"])
            self.assertFalse((self.opti / "setup.bat").exists())
            ini = self.opti / "OptiScaler.ini"
            ini.write_bytes(b"damaged")
            with patch.dict(hashes, {"OptiScaler/libxess.dll": downloads.digest(b"other")}):
                with self.assertRaisesRegex(ValueError, "SHA-256.*libxess.dll"):
                    self.ensure(True)
            self.assertEqual(ini.read_bytes(), b"damaged")
            self.ensure(True)
            self.assertEqual(ini.read_bytes(), b"config")

    def test_official_asset_fallback_and_offline_hint(self):
        self.dll.write_bytes(b"runtime")
        self.open.side_effect = [OSError("offline"), OSError("offline")]
        with self.assertRaisesRegex(OSError, "offline setup.*OptiScaler.*7z"):
            self.ensure(True)
        urls = [call.args[0].full_url for call in self.open.call_args_list]
        self.assertEqual(urls, [downloads.OPTISCALER_FILE[1], downloads.OPTISCALER_ASSET])

    def test_rejects_insecure_redirect(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            downloads._HTTPSRedirect().redirect_request(None, None, 302, "", {}, "http://example.org/insecure")


if __name__ == "__main__":
    unittest.main()
