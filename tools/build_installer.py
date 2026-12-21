"""Build the Windows installer from the project binaries. Never embed a model or game runtime."""
from pathlib import Path
import os
import subprocess
import sys

from installer_notices import notices

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
WORK = BUILD / "installer-work"
NATIVE = ("volta-dlss5.addon64", "VoltaDLSS5.fx", "volta_xess_provider.dll", "volta_fsr.dll",
          "volta_native_ffx.dll", "volta_native_xess.dll",
          "model_tool.exe", "vdlss_small.vdt")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    credits = WORK / "INSTALLER-NOTICES.txt"
    credits.write_text(notices(), encoding="utf-8")
    args = [sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", "--noupx", "--onefile",
            "--windowed", "--log-level", "WARN", "--name", "Volta-Setup", "--specpath", str(WORK),
            "--distpath", str(BUILD), "--workpath", str(WORK / "work"), "--paths", str(ROOT / "tools")]
    for name in NATIVE:
        args.extend(["--add-data", f"{BUILD / 'native' / name}{os.pathsep}native"])
    for source in (credits, ROOT / "LICENSE"):
        args.extend(["--add-data", f"{source}{os.pathsep}."])
    subprocess.run([*args, str(ROOT / "tools" / "installer_app.py")], cwd=ROOT, check=True)
    print(f"Built {BUILD / 'Volta-Setup.exe'}")


if __name__ == "__main__":
    main()
