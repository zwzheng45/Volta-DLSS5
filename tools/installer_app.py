"""Entry point for Windows setup. The one-click bundle uses only local dependencies."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import install_reshade as core
from installer_downloads import ensure_runtimes


class Setup:
    def __init__(self):
        frozen = getattr(sys, "frozen", False)
        self.home = Path(sys.executable).parent if frozen else core.BUILD
        self.data = Path(os.environ["LOCALAPPDATA"]) / "Volta-DLSS5"
        self.native = Path(__file__).resolve().parent / "native" if frozen else core.NATIVE
        self.cache = self.data / "runtime-cache"
        self.bundle = self.home / "Volta-Data"
        self.bundled = self.bundle.is_dir()

    @staticmethod
    def detect(exe: Path, mode: str) -> bool:
        return core.detect(exe.resolve(), mode)

    def managed(self, exe: Path) -> bool:
        return core.receipt_path(exe, self.data).is_file()

    def preview(self, exe: Path, mode: str) -> tuple[str, str]:
        return core.preview(exe.resolve(), mode, self.native, self.data)

    def check(self, exe: Path) -> tuple[bool, str, str]:
        return core.check(exe.resolve(), self.data)

    def find_pack(self, exe: Path | None) -> Path | None:
        if self.bundled:
            pack = self.bundle / "vdlss_small.pack"
            return pack if pack.is_file() else None
        candidates = [self.home, self.home / "model-tool", self.data]
        if exe:
            candidates.insert(0, exe.parent)
        return next((path / "vdlss_small.pack" for path in candidates if (path / "vdlss_small.pack").is_file()), None)

    def prepare_model(self, model: Path, work: Path) -> Path:
        """Use only the kernel plan built into our template, never arbitrary code from a user pack."""
        template = self.native / "vdlss_small.vdt"
        with template.open("rb") as stream:
            expected = stream.read(72)[40:72].hex()
        if model.suffix.lower() == ".pack" and core.digest(model) == expected:
            return model
        if self.bundled and model == (self.bundle / "vdlss_small.pack").resolve():
            raise ValueError("模型校验失败，请重新解压一键包。\nModel checksum mismatch. Extract the full ZIP again.")
        if model.suffix.lower() not in (".pack", ".safetensors"):
            raise ValueError("Select a compatible Small .pack or logical .safetensors file.")
        output = work / "vdlss_small.pack"
        result = subprocess.run([self.native / "model_tool.exe", model, output, template],
                                cwd=work, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise ValueError(result.stderr.decode("utf-8", errors="replace").strip() or "Incompatible Small model.")
        if core.digest(output) != expected:
            raise ValueError("Invalid model_tool output")
        return output

    def run(self, exe: Path, model: Path | None, mode: str, report, remove: bool = False, *,
            repair=False, confirm=None, dry_run=False) -> Path | None:
        exe = exe.resolve()
        if not exe.is_file() or exe.suffix.lower() != ".exe":
            raise ValueError(f"Invalid game executable: {exe}")
        core.require_closed(exe)
        if remove:
            report("remove")
            return core.install(exe, {}, dry_run, remove=True, storage=self.data, confirm=confirm)
        if not model or not model.is_file():
            raise ValueError("Select a Small model file.")
        if repair:
            receipt = core.read_receipt(exe, self.data)
            if not receipt:
                raise ValueError(f"No installation record for {exe}")
            dlss = receipt.get("dlss", "OptiScaler.ini" in receipt["files"])
        else:
            dlss = self.detect(exe, mode)
        self.data.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.data) as folder:
            report("model")
            pack = self.prepare_model(model.resolve(), Path(folder))
            if self.bundled:
                # plan() verifies each required local DLL/INI against the embedded hashes.
                reshade, package = self.bundle / "ReShade64.dll", self.bundle / "optiscaler-pinned"
            else:
                reshade, package = ensure_runtimes(self.cache, dlss, report)
            report("install")
            files = core.plan(exe, pack, package, mode, native=self.native, reshade=reshade,
                              storage=self.data, repair=repair)
            return core.install(exe, files, dry_run, storage=self.data, confirm=confirm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path, nargs="?")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mode", choices=("auto", "dlss", "present"), default="auto")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--install", action="store_true")
    action.add_argument("--uninstall", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--repair", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--approve")
    args = parser.parse_args()
    setup = Setup()
    if not any((args.install, args.uninstall, args.check, args.repair, args.dry_run)):
        from installer_ui import show
        show(setup, args.exe)
        return 0
    if not args.exe:
        parser.error("Missing game executable")
    setup.data.mkdir(parents=True, exist_ok=True)
    with (setup.data / "setup.log").open("w", encoding="utf-8") as log:
        def report(message):
            print(message, file=log, flush=True)
        try:
            if args.check:
                issues, zh, en = setup.check(args.exe)
                report(zh + "\n" + en)
                return 2 if issues else 0
            backup = setup.run(args.exe, args.model or setup.find_pack(args.exe), args.mode, report, args.uninstall,
                               repair=args.repair, confirm=core.command_confirmation(report, args.approve),
                               dry_run=args.dry_run)
            report(f"OK {backup or ''}")
            return 0
        except Exception as error:
            report(f"{type(error).__name__}: {error}")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
