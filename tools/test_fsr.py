"""Exercise the optional FFX provider against a stub upscaler and a real D3D12/ReShade/CUDA pipeline.

    python tools/test_fsr.py [pack]

The fixture has the five public FFX entry points. No OptiScaler or AMD files are required.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import test_addon as addon


def run(pack: Path, case: str, *, temporal: int, position: int, reuse: int, expected: bool) -> None:
    folder, dump = addon.stage_game(case, pack, {"Width": 640, "Height": 360, "Temporal": temporal, "Position": position,
                                                "Reuse": reuse, "DumpFrame": 32},
                                    effects=addon.INVERT, program=addon.FAKEGAME12, stage=addon.NATIVE / "fsr_test", reshade=addon.RESHADE)
    provider = folder / "custom" / "VoltaFSR" / "ffx"
    if case == "ambiguous":
        (folder / "multiple-dispatch.test").touch()
    (provider / "backend").mkdir(parents=True)
    shutil.copy2(addon.NATIVE / "volta_fsr.dll", provider)
    shutil.copy2(addon.NATIVE / "test_fsr_backend.dll", provider / "backend" / "volta_fsr_backend.dll")
    # One repeated, known motion field. The output measures both per-axis scaling and jitter compensation.
    (folder / "input.txt").write_text("16 320 180 0 0 320 180 -0.003125 0.00555555556 1 -1 0.000390625 -0.00069444444\n")
    np.broadcast_to(np.array([1.0, 0.5], np.float16), (180, 320, 2)).tofile(folder / "input.raw")
    args = [str(folder / addon.FAKEGAME12.name), str(addon.IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "3",
            "--format", "bgra8", "--window", "1280x720", "--motion-addon", str(folder), "--teardown", "--fps", "60"]
    result = subprocess.run(args, cwd=folder, capture_output=True, text=True, timeout=60)
    log = (folder / "ReShade.log").read_text(encoding="utf-8", errors="replace")
    addon.show(result.stdout + result.stderr, log)
    assert result.returncode == 0 and addon.TEARDOWN_LINE in result.stdout
    assert (dump / "result.raw").exists() and "auto diagnostic dump written" in log
    path = dump / "motion.f32"
    assert path.is_file() == expected and ("D3D12 motion vectors active" in log) == expected
    if expected:
        uv = np.fromfile(path, np.float32).reshape(360, 640, 2)
        # Frame 32 follows frame 30 by two steps with 1/3 cadence. Ignore only out-of-view edges.
        steps = 2 if reuse == 2 else 1
        error = np.abs(uv[12:-12, 12:-12] - np.array([-0.875 / 320, 0.375 / 180]) * steps)
        assert error.max() < 1e-6, f"incorrect normalized motion, max error {error.max()}"
    if position == 1:
        assert "DLSS 5 runs after the ReShade effects" in log
    assert addon.check_shared_dump.check(dump)
    print(f"  {case} passed")


if __name__ == "__main__":
    model = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else addon.ROOT / "build" / "packs" / "vdlss_small.pack"
    run(model, "before", temporal=2, position=0, reuse=0, expected=True)
    run(model, "after_reuse", temporal=2, position=1, reuse=2, expected=True)
    run(model, "zero", temporal=1, position=0, reuse=0, expected=False)
    run(model, "ambiguous", temporal=2, position=0, reuse=0, expected=False)
