"""D3D12 regression for the alternating upscaler/Present cadence seen with frame generation.

    python tools/test_intermittent.py [pack] [--case single --case multiple]

Runs real ReShade and the traced Volta add-on with the synthetic FFX backend.
No game, AMD runtime or frame generation library is loaded. A valid dispatch,
two ambiguous dispatches or an unsubmitted recording occurs every other frame.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import test_addon as addon
from test_image import GAME_HEIGHT, GAME_WIDTH


TRACE = addon.NATIVE / "volta-trace.addon64"
ADAPTER = addon.NATIVE / "volta_native_ffx.dll"
STUB = addon.NATIVE / "test_fsr_backend.dll"
FRAMES = 300
WARMUP = 100
# Position 5 automatically falls back to Present, 0 selects it directly, 3 and 4
# require a usable scene. Keep Route automatic in all cases to observe FSR.
CASES = {
    "single": (5, "single"),
    "multiple": (5, "multiple"),
    "unsubmitted": (5, "unsubmitted"),
    "present": (0, "multiple"),
    "before": (3, "single"),
    "after": (4, "unsubmitted"),
}


def check_trace(path: Path, position: int, pattern: str) -> None:
    with path.open(newline="", encoding="utf-8-sig") as file:
        frames = [row for row in csv.DictReader(file) if row["event"] == "End"]
    if [int(row["id"]) for row in frames] != list(range(1, FRAMES + 1)):
        raise ValueError(f"expected consecutive End events 1..{FRAMES}, got {len(frames)} rows")
    paused = position in (3, 4)
    expected = {
        "position": position, "route": 0, "enabled": 1, "view": 0, "temporal": 2,
        "reported_input": 2, "reported_backend": 2, "reported_reason": "locked" if paused else "present",
        "active_route": 0 if paused else 4, "history_input": 0, "stage": 0, "paused": int(paused),
        "applied": 0, "reset": 0, "motion": 0, "depth": 0, "mode": 0,
    }
    previous = int(frames[WARMUP - 1]["processed"])
    tokens: set[int] = set()
    for row in frames[WARMUP:]:
        frame = int(row["id"])
        call = frame % 2 == 0
        raw = 2 if call else 0
        # The raw diagnostic remains per-frame even when the control panel and
        # history stay stable. Never accept a test that silently ran no FFX calls.
        reason = "locked" if paused else ("missing" if position == 5 else "")
        if call:
            if pattern == "multiple":
                reason = "multiple"
            elif pattern == "unsubmitted":
                reason = "invalid"
            elif position == 5:
                reason = "incompatible"
        previous += int(not paused)
        fields = {**expected, "input": raw, "backend": raw, "reason": reason, "processed": previous}
        for key, value in fields.items():
            if row.get(key) != str(value):
                raise ValueError(f"End {frame}: expected {key}={value!r}, got {row.get(key)!r} "
                                 f"(token={row['token']}, flags={row['dispatch_flags']}, reason={row['reason']!r})")
        flags = int(row["dispatch_flags"])
        token = int(row["token"])
        if not call:
            if token or flags:
                raise ValueError(f"End {frame}: a missing input reused a recording")
            continue
        # nr_scheduler.cpp: token stamped, backend succeeded, submitted, ambiguous.
        if not token or token in tokens or flags & 0xC000 != 0xC000:
            raise ValueError(f"End {frame}: invalid FSR token {token} or dispatch flags {flags:#x}")
        if bool(flags & 1) != (pattern != "unsubmitted") or bool(flags & 32) != (pattern == "multiple"):
            raise ValueError(f"End {frame}: expected {pattern} scheduling, got flags {flags:#x}")
        tokens.add(token)
    print(f"  {FRAMES - WARMUP} steady End events, {len(tokens)} FSR recordings, "
          f"reported FSR throughout, {'paused throughout' if paused else 'exactly one Present pass per frame'}, no resets")


def run_case(pack: Path, name: str) -> None:
    position, pattern = CASES[name]
    print(f"Testing {name}: {pattern} every other frame, Position={position}", flush=True)
    with TemporaryDirectory(prefix="intermittent_", dir=addon.NATIVE) as tmp:
        settings = {"Route": 0, "Position": position, "Width": 640, "Height": 360, "Temporal": 2, "Reuse": 0,
                    "DumpFrame": -1, "TraceFrames": FRAMES, "TracePixels": 0}
        folder, dump = addon.stage_game("game", pack, settings, stage=Path(tmp), program=addon.FAKEGAME12,
                                        reshade=addon.RESHADE, addon=False)
        # The FFX adapter resolves the receiving add-on by its regular module name.
        shutil.copy2(TRACE, folder / addon.ADDON.name)
        shutil.copy2(ADAPTER, folder / "amd_fidelityfx_dx12.dll")
        (folder / "backend").mkdir()
        shutil.copy2(STUB, folder / "backend" / "volta_fsr_backend.dll")
        (folder / "intermittent-fsr.test").touch()
        if pattern == "multiple":
            (folder / "multiple-dispatch.test").touch()
        elif pattern == "unsubmitted":
            (folder / "unsubmitted-fsr.test").touch()
        (folder / "input.txt").write_text(f"16 320 180 0 0 320 180 {1/320:.10g} {1/180:.10g} 1 -1 0 0\n", encoding="ascii")
        np.zeros((180, 320, 2), np.float16).tofile(folder / "input.raw")
        args = [str(folder / addon.FAKEGAME12.name), str(addon.IMAGE), str(GAME_WIDTH), str(GAME_HEIGHT),
                "--motion-addon", str(folder), "--format", "rgba8", "--window", "640x360", "--fps", "90",
                "--seconds", "30", "--speed", "0", "--teardown", "--adapter", "nvidia"]
        proc = subprocess.run(args, cwd=folder, capture_output=True, text=True, errors="replace", timeout=90)
        output = proc.stdout + proc.stderr
        log = (folder / "ReShade.log").read_text(encoding="utf-8", errors="replace")
        try:
            if (proc.returncode or addon.TEARDOWN_LINE not in output or f"intermittent FSR: {pattern}" not in output
                    or f"fake game: {FRAMES + 1} frames" not in output):
                raise ValueError(f"host did not finish cleanly (exit {proc.returncode})")
            if ('Unregistered add-on "Volta DLSS 5"' not in log or "Add-ons are still loaded" in log
                    or "NR scene active:" in log or (dump / "pixels.csv").exists()):
                raise ValueError("unexpected add-on lifecycle, scene activation or pixel capture")
            check_trace(dump / "present.csv", position, pattern)
        except (OSError, KeyError, ValueError):
            addon.show(output, log)
            raise


def run(pack: Path, cases: list[str] | None) -> None:
    for path in (pack, TRACE, ADAPTER, STUB, addon.IMAGE, addon.RESHADE, addon.FAKEGAME12):
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
    for case in cases or CASES:
        run_case(pack, case)
    print("Intermittent D3D12 FSR regression passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", nargs="?", type=Path, default=addon.ROOT / "build" / "packs" / "vdlss_small.pack")
    parser.add_argument("--case", action="append", choices=CASES, help="run only selected scenarios")
    args = parser.parse_args()
    try:
        run(args.pack.resolve(), args.case)
    except (OSError, KeyError, ValueError, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"FAIL  {error}") from error
