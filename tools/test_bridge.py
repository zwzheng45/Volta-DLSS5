"""In-process path without injection: the D3D12 stand-in game calls the bridge itself (fakegame12 --inline) and
dumps its first frame, which is then checked numerically (check_shared_dump) and against the ordinary runtime path.

    python test_bridge.py [pack]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_shared_dump  # noqa: E402
from test_image import game_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "native"
IMAGE = game_image()

# back buffer format, window size (None = whole screen), processing size, split, further options of the game
CASES = [
    ("rgb10", None, (1920, 1080), False, []),
    ("bgra8", None, (1600, 900), False, []),
    ("rgba8", (2560, 1440), (1280, 720), False, []),
    ("rgb10", (1920, 1080), (960, 540), True, []),
    ("bgra8", (1366, 768), (640, 360), False, []),
    # HDR10 (ST.2084, BT.2020) and scRGB, with the white at the default 203 nits and elsewhere
    ("rgb10", None, (1920, 1080), False, ["--hdr"]),
    ("rgba16f", (2560, 1440), (1280, 720), False, []),
    ("rgb10", (1920, 1080), (960, 540), True, ["--hdr", "--paper-white", "300", "--nr-white", "300"]),
    ("rgba16f", (1366, 768), (640, 360), True, ["--paper-white", "120", "--nr-white", "120"]),
]


def run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    text = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        print(text)
        raise SystemExit(f"{Path(command[0]).name} failed with exit code {result.returncode}")
    return text


def main() -> None:
    pack = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "packs" / "vdlss_small.pack"
    failures = 0
    for index, (fmt, window, (ww, wh), split, extra) in enumerate(CASES):
        folder = NATIVE / "dump12" / f"case{index}"
        folder.mkdir(parents=True, exist_ok=True)
        command = [str(NATIVE / "fakegame12.exe"), str(IMAGE), "1920", "1080", "--seconds", "2", "--format", fmt, "--inline", str(pack),
                   "--size", f"{ww}x{wh}", "--temporal", "off", "--dump", str(folder), "--dump-frame", "0"]
        if window:
            command += ["--window", f"{window[0]}x{window[1]}"]
        if split:
            command += ["--split"]
        command += extra
        text = run(command)
        print("\n".join("    " + line for line in text.splitlines() if "fake game" in line or "bridge" in line))
        reference = folder / "reference.r10"
        run([str(NATIVE / "vdcli.exe"), str(pack), str(ww), str(wh), str(folder / "work.bgra"), str(reference), "0", "0", "1"])
        if not check_shared_dump.check(folder, reference):
            failures += 1
    print("bridge test:", "all cases passed" if failures == 0 else f"{failures} case(s) FAILED")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
