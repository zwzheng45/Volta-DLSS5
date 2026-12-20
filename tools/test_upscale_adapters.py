"""CPU-only ABI tests for the standalone Win64 upscaler adapters. No vendor DLLs or GPU needed.

    python tools/test_upscale_adapters.py
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from build_native import COMMON, CXX, SRC

ADAPTERS = ("xess", "ngx", "fsr2", "fsr3")


def compile_fixture(folder: Path) -> None:
    backend = folder / "backend"
    backend.mkdir()
    for name in ("test_upscale_adapters", *("volta_" + api for api in ADAPTERS)):
        out = folder / (name + ".dll")
        subprocess.run([str(CXX), *COMMON, "-shared", "-Wl,--exclude-all-symbols", "-o", str(out),
                        str(SRC / (name + ".cpp"))], check=True)
    stub = folder / "test_upscale_adapters.dll"
    shutil.copyfile(stub, folder / "volta-dlss5.addon64")
    for api in ADAPTERS:
        shutil.copyfile(stub, backend / f"volta_{api}_backend.dll")


def check_output(addon: ctypes.CDLL, folder: Path) -> None:
    import configparser
    root = folder / "profile"
    root.mkdir()
    opti = root / "OptiScaler.ini"
    opti.write_text("[Upscalers]\nDx12Upscaler=xess\n[Inputs]\nEnableDlssInputs=true\n", encoding="ascii")
    call = addon.test_output
    call.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
    assert call(str(root), -1) == 2 and call(str(root), 1) == -2
    for path in ("libxess.dll", "backend/volta_xess_backend.dll", "custom/VoltaFSR/ffx/volta_fsr.dll",
                 "custom/VoltaFSR/ffx/backend/volta_fsr_backend.dll"):
        dll = root / "OptiScaler" / path
        dll.parent.mkdir(exist_ok=True, parents=True)
        dll.touch()
    for output in (0, 1, 2, 1, 0, 2):
        assert call(str(root), output) == output and call(str(root), -1) == output
        profile = configparser.ConfigParser()
        profile.read([opti, root / "OptiScaler/volta_output.ini"], encoding="ascii")
        assert profile["Upscalers"]["Dx12Upscaler"] == ("VoltaFSR" if output == 1 else "xess")
        assert profile["Volta"].getboolean("Native") == (output == 0)
        assert profile["UpscaleRatio"].getboolean("UpscaleRatioOverrideEnabled") == (output == 0)
        assert profile["UpscaleRatio"]["UpscaleRatioOverrideValue"] == ("1.0" if output == 0 else "auto")
        assert profile["Inputs"].getboolean("EnableDlssInputs")
    print("PASS DLSS output Native / FSR / XeSS selection and sizing")


def test_native(folder: Path) -> None:
    fixture = folder / "volta-dlss5.addon64"
    provider = folder / "volta_xess_provider.dll"
    common = [str(CXX), *COMMON, "-shared", "-Wl,--exclude-all-symbols"]
    subprocess.run([*common, "-o", str(fixture), str(SRC / "test_xess_native.cpp"), "-ld3d12", "-ldxgi"], check=True)
    subprocess.run([*common, "-DVOLTA_XESS_PROVIDER", "-o", str(provider), str(SRC / "volta_xess.cpp")], check=True)
    shutil.copyfile(fixture, folder / "backend" / "volta_xess_backend.dll")
    for native in (0, 1):
        (folder / "volta_output.ini").write_text(f"[Volta]\nNative={native}\n", encoding="ascii")
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--native", str(folder), str(native)],
                       check=True, timeout=45)


def run(folder: Path) -> None:
    def check(fixture: ctypes.CDLL, api: str, *args: int) -> None:
        dll = ctypes.CDLL(str(folder / f"volta_{api}.dll"))
        test = getattr(fixture, "test_" + ("fsr" if api.startswith("fsr") else api))
        test.argtypes = [ctypes.c_void_p, *([ctypes.c_int] * len(args))]
        line = test(dll._handle, *args)
        if line:
            raise AssertionError(f"{api} failure at native/test_upscale_adapters.cpp:{line}")
        print(f"PASS {api}" + (" without add-on" if api == "xess" and not args[0] else ""))

    if (folder / "backend" / "OptiScaler.dll").is_file():
        check(ctypes.CDLL(str(folder / "volta-dlss5.addon64")), "ngx")
        print("PASS OptiScaler.dll filename (stub only)")
        return
    check(ctypes.CDLL(str(folder / "test_upscale_adapters.dll")), "xess", 0)
    addon = ctypes.CDLL(str(folder / "volta-dlss5.addon64"))
    check_output(addon, folder)
    check(addon, "xess", 1)
    check(addon, "ngx")
    check(addon, "fsr2", 0)
    check(addon, "fsr3", 1)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--native":
        folder = Path(sys.argv[2])
        native = int(sys.argv[3])
        fixture = ctypes.CDLL(str(folder / "volta-dlss5.addon64"))
        provider = ctypes.CDLL(str(folder / "volta_xess_provider.dll"))
        fixture.test_xess_native.argtypes = [ctypes.c_void_p, ctypes.c_int]
        line = fixture.test_xess_native(provider._handle, native)
        if line:
            raise AssertionError(f"Native={native} failure at native/test_xess_native.cpp:{line}")
        print(f"PASS XeSS provider WARP Native={native}")
    elif len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run(Path(sys.argv[2]))
    else:
        # The worker exits before cleanup, releasing the loaded fixture DLLs on Windows.
        with tempfile.TemporaryDirectory(prefix="volta-adapters-") as tmp:
            compile_fixture(Path(tmp))
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", tmp], check=True)
            # Verify the filename that selects the upstream OptiScaler input mode. Only the
            # local stub is used. A separate process also gets a new DLL lookup cache.
            backend = Path(tmp) / "backend"
            (backend / "volta_ngx_backend.dll").rename(backend / "OptiScaler.dll")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", tmp], check=True)
            test_native(Path(tmp))
