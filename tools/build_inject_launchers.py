"""Build the standalone bilingual GUI launchers for Silver Palace and Neverness to Everness."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from installer_notices import launcher_notices

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
WORK = BUILD / "inject-launcher-work"


def build_launcher(exe_name: str, profile: dict) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    credits = WORK / "LAUNCHER-NOTICES.txt"
    credits.write_text(launcher_notices(), encoding="utf-8")

    stage = WORK / exe_name
    stage.mkdir(parents=True, exist_ok=True)
    profile_file = stage / "game_profile.json"
    profile_file.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        "--noupx",
        "--onefile",
        "--windowed",
        "--log-level",
        "WARN",
        "--name",
        exe_name,
        "--specpath",
        str(stage),
        "--distpath",
        str(BUILD),
        "--workpath",
        str(stage / "work"),
        "--paths",
        str(ROOT / "tools"),
        "--exclude-module",
        "py7zr",
        "--exclude-module",
        "pefile",
        "--add-data",
        f"{profile_file}{os.pathsep}.",
        "--add-data",
        f"{credits}{os.pathsep}.",
        "--add-data",
        f"{ROOT / 'LICENSE'}{os.pathsep}.",
        str(ROOT / "tools" / "inject_launcher_app.py"),
    ]
    subprocess.run(args, cwd=ROOT, check=True)
    output = BUILD / f"{exe_name}.exe"
    print(f"Built {output} ({output.stat().st_size:,} bytes)", flush=True)
    return output
