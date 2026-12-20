r"""Exercise the FFX provider with a user-supplied AMD upscaler and the D3D12 ReShade host.

    python tools/test_fsr_real.py "C:\path\to\amd_fidelityfx_upscaler_dx12.dll" [pack] [--version-index 0]

Checks a constant depth plane and a reversed-Z depth discontinuity with identical motion.
The version index is zero-based in the list returned by this DLL on the selected GPU.

Use a trusted x64 AMD FidelityFX upscaler. The host runs a copy of the specified DLL in
a temporary folder. The export check verifies the API shape only. No game or OptiScaler
installation is needed.
"""
from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import test_addon as addon
import check_shared_dump
from test_image import GAME_HEIGHT, GAME_WIDTH


def check_backend(path: Path) -> None:
    if not path.is_absolute() or path.suffix.lower() != ".dll" or not path.is_file():
        raise ValueError("supply an absolute path to an existing AMD upscaler DLL")
    # Inspect the PE without loading the supplied DLL into Python.
    with path.open("rb") as file:
        head = file.read(64)
        if len(head) != 64 or head[:2] != b"MZ":
            raise ValueError("invalid DLL header")
        file.seek(struct.unpack_from("<I", head, 60)[0])
        if file.read(6) != b"PE\0\0\x64\x86":
            raise ValueError("the upscaler must be an x64 Windows DLL")
    required = {"ffxCreateContext", "ffxDestroyContext", "ffxConfigure", "ffxQuery", "ffxDispatch"}
    _, exports = addon.inspect_pe(path)
    missing = required.difference(exports)
    if missing:
        raise ValueError(f"missing FFX exports in {path}: {', '.join(sorted(missing))}")


def brightness_grid(rgb: np.ndarray) -> np.ndarray:
    """A 32 by 18 thumbnail of block averages, insensitive to sharpening and subpixel shifts."""
    height, width = rgb.shape[:2]
    return rgb.reshape(18, height // 18, 32, width // 32, 3).mean(axis=(1, 3, 4))


def check_upscale(dump: Path) -> None:
    # The host draws 80% of the source image at zero speed. FSR takes the top left
    # 640x360 of that 1280x720 frame, so the result should show 40% on each axis.
    image = np.fromfile(addon.IMAGE, dtype=np.uint8).reshape(GAME_HEIGHT, GAME_WIDTH, 4)
    expected = brightness_grid(image[:GAME_HEIGHT * 2 // 5, :GAME_WIDTH * 2 // 5, :3])
    actual = brightness_grid(addon.rgb8(addon.dump_words(dump, "source.raw")))
    for y in (0, 9):
        for x in (0, 16):
            reference = expected[y:y + 9, x:x + 16].ravel()
            quadrant = actual[y:y + 9, x:x + 16].ravel()
            corr = np.corrcoef(reference, quadrant)[0, 1] if quadrant.std() > 1 else 0.0
            print(f"  FSR quadrant ({x // 16}, {y // 9}): mean {quadrant.mean():.1f}/255, correlation {corr:.4f}")
            if not (0.70 < corr and 0.5 * reference.mean() < quadrant.mean() < 1.5 * reference.mean()):
                raise ValueError("FSR output does not match the upscaled top-left portion of the test image")


def check_dump(dump: Path, occlusion: bool, reuse: bool = False) -> None:
    meta = [int(v) for v in (dump / "meta.txt").read_text().split()]
    mode = 2 if reuse else 0
    if meta[:2] != [1280, 720] or meta[3:6] != [1, 640, 360] or meta[9:12] != [mode, 1, 1] or meta[7] != check_shared_dump.SDR:
        raise ValueError(f"unexpected frame metadata: {meta}")
    pitch = meta[2]
    if pitch < 1280 * 4 or any((dump / name).stat().st_size < pitch * 719 + 1280 * 4 for name in ("source.raw", "result.raw")):
        raise ValueError("invalid row pitch or truncated frame dump")
    uv = np.fromfile(dump / "motion.f32", np.float32).reshape(360, 640, 2)
    expected = np.empty_like(uv)
    # With 1/3 cadence, frame 26 follows frame 24 by two steps. Interpolating
    # the first field must also reject any footprint overlapping an invalid sample.
    steps = 2 if reuse else 1
    expected[:] = (steps / 640, steps * 0.5 / 360)
    expected[:, -steps:] = expected[-steps:, :] = 2.0
    if occlusion:
        # The one-pixel offset maps x=319 from the far side (.25) onto the near side (.75).
        # On the second step, the path from x=318 crosses that same boundary.
        expected[:, 320 - steps:320] = 2.0
    error = np.abs(uv - expected)
    if not error.max() < 1e-6:
        y, x, _ = np.unravel_index(np.argmax(error), error.shape)
        raise ValueError(f"incorrect motion at x={x}, y={y}: expected {expected[y, x]}, got {uv[y, x]}")
    print(f"  motion UV max error {error.max():g}, {np.count_nonzero(uv[..., 0] == 2.0)} rejected pixels")
    check_upscale(dump)
    if not check_shared_dump.check(dump):
        raise ValueError("diagnostic frame failed the downsampling or composition check")


def run_case(backend: Path, provider: Path, pack: Path, version_index: int, occlusion: bool, reuse: bool = False) -> None:
    depth = "step (reversed Z)" if occlusion else "flat"
    with TemporaryDirectory(prefix="fsr_real_", dir=addon.NATIVE) as tmp:
        frame = 26 if reuse else 25
        settings = {"Width": 640, "Height": 360, "Position": 0, "Temporal": 2, "Reuse": 2 if reuse else 0, "DumpFrame": frame}
        folder, dump = addon.stage_game("game", pack, settings, stage=Path(tmp), program=addon.FAKEGAME12, reshade=addon.RESHADE)
        ffx = folder / "custom" / "VoltaFSR" / "ffx"
        (ffx / "backend").mkdir(parents=True)
        shutil.copy2(provider, ffx)
        shutil.copy2(backend, ffx / "backend" / "volta_fsr_backend.dll")
        (folder / "real-fsr.test").write_text(f"{version_index} {int(occlusion)}\n", encoding="ascii")
        (folder / "input.txt").write_text(f"16 640 360 0 0 640 360 {1 / 640:.10g} {1 / 360:.10g} 1 -1 0 0\n")
        np.broadcast_to(np.array([1, 0.5], np.float16), (360, 640, 2)).tofile(folder / "input.raw")

        args = [str(folder / addon.FAKEGAME12.name), str(addon.IMAGE), str(GAME_WIDTH), str(GAME_HEIGHT),
                "--motion-addon", str(folder), "--format", "rgba8", "--window", "1280x720", "--fps", "60",
                "--seconds", "6", "--speed", "0", "--teardown", "--adapter", "nvidia"]
        print(f"Testing {backend}, version index {version_index}, depth {depth}, reuse {reuse}", flush=True)
        result = subprocess.run(args, cwd=folder, capture_output=True, text=True, errors="replace", timeout=120)
        logfile = folder / "ReShade.log"
        log = logfile.read_text(encoding="utf-8", errors="replace") if logfile.is_file() else ""
        output = result.stdout + result.stderr
        addon.show(output, log)
        if result.returncode or addon.TEARDOWN_LINE not in output or "real FSR dispatch succeeded" not in output:
            raise ValueError(f"real FSR host did not complete cleanly (exit {result.returncode})")
        if f"selected version {version_index} (" not in output or f"depth {depth}" not in output:
            raise ValueError("host did not select the requested FSR version and depth test")
        report = addon.Run(folder, dump, result.returncode, output, log, "D3D12")
        report.expect_processing()
        report.expect('Registered add-on "Volta DLSS 5"', "D3D12 motion vectors active (640x360)", f"(frame {frame})",
                      "D3D12 depth rejection active (640x360)",
                      'Unregistered add-on "Volta DLSS 5"')
        report.absent("Add-ons are still loaded")
        if not report.ok:
            raise ValueError("ReShade diagnostics failed")
        check_dump(dump, occlusion, reuse)


def run(backend: Path, pack: Path, version_index: int = 0) -> None:
    if not 0 <= version_index < 256:  # the host checks the exact count after querying the selected adapter
        raise ValueError("--version-index must be in 0..255 and available on the selected GPU")
    check_backend(backend)
    provider = addon.NATIVE / "volta_fsr.dll"
    for path in (provider, addon.FAKEGAME12, addon.RESHADE, addon.ADDON, addon.IMAGE, pack):
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
    for occlusion in (False, True):
        run_case(backend, provider, pack, version_index, occlusion)
    run_case(backend, provider, pack, version_index, occlusion=True, reuse=True)
    print("Real FSR upscaling, ReShade motion and depth rejection tests passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exercise the real AMD FSR upscaler with the Volta DLSS 5 ReShade add-on.")
    parser.add_argument("dll", type=Path, help="absolute path to a trusted AMD FidelityFX D3D12 upscaler DLL")
    parser.add_argument("pack", nargs="?", type=Path, default=addon.ROOT / "build" / "packs" / "vdlss_small.pack")
    parser.add_argument("--version-index", type=int, default=0, help="zero-based FFX upscaler version index (default: 0)")
    arguments = parser.parse_args()
    try:
        run(arguments.dll, arguments.pack.resolve(), arguments.version_index)
    except (OSError, ValueError, struct.error, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"FAIL  {error}") from error
