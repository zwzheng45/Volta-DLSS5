"""Verified, reusable runtime cache for the standalone installer. Never run a downloaded setup program."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit

from fetch_reshade_sdk import DLL_FILE, INSTALLER_FILE
from install_reshade import OPTISCALER_SHA256, digest

OPTISCALER_FILE = (
    "OptiScaler_v10.0.0-pre1_20261217_ce7aba6e.7z",
    "https://github.com/optiscaler/OptiScaler-nightly/releases/download/nightly-20261217/"
    "OptiScaler_v10.0.0-pre1_20261217_ce7aba6e.7z",
    "05fbbbf55aa8dc65725246da984630ff318c25083fb79634090add4b899975df",
)
# GitHub's API endpoint for the very same release asset, independent of the tagged download URL.
OPTISCALER_ASSET = "https://api.github.com/repos/optiscaler/OptiScaler-nightly/releases/assets/893902834"


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing a non-HTTPS download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _valid(path: Path, expected: str) -> bool:
    return path.is_file() and digest(path) == expected


def _verify(path: Path, expected: str) -> None:
    if not _valid(path, expected):
        raise ValueError(f"SHA-256 verification failed for {path.name} (expected {expected})")


def _archive(cache: Path, work: Path, pin: tuple[str, str, str], *fallbacks: str) -> Path:
    name, source, expected = pin
    target = cache / Path(name).name
    if _valid(target, expected):
        return target
    pending = work / target.name
    opener = urllib.request.build_opener(_HTTPSRedirect())
    for url in (source, *fallbacks):
        if urlsplit(url).scheme != "https":
            raise ValueError("Refusing a non-HTTPS download")
        request = urllib.request.Request(url, headers={"User-Agent": "Volta-DLSS5-Setup", "Accept": "application/octet-stream"})
        try:
            with opener.open(request, timeout=60) as response, pending.open("wb") as output:
                shutil.copyfileobj(response, output)
        except (OSError, HTTPException) as error:
            failure = error
            continue
        _verify(pending, expected)
        pending.replace(target)
        return target
    raise OSError(f"Download failed ({failure}). For offline setup, save {source} to {target}") from failure


def _extract_opti(archive: Path, destination: Path) -> None:
    try:
        import py7zr
    except ImportError:
        seven_zip = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "7-Zip/7z.exe"
        if not seven_zip.is_file():
            raise RuntimeError("OptiScaler extraction requires py7zr or 7-Zip") from None
        subprocess.run([str(seven_zip), "x", "-y", f"-o{destination}", str(archive), *OPTISCALER_SHA256],
                       capture_output=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        with py7zr.SevenZipFile(archive, "r") as package:
            package.extract(path=destination, targets=list(OPTISCALER_SHA256))
    for name, expected in OPTISCALER_SHA256.items():
        _verify(destination / name, expected)


def ensure_runtimes(cache: Path, need_dlss: bool, report=print) -> tuple[Path, Path]:
    """Return the ReShade DLL and the optional OptiScaler root. Recheck files even when offline."""
    dll, opti = cache / Path(DLL_FILE[0]).name, cache / "optiscaler-pinned"
    need_reshade = not _valid(dll, DLL_FILE[1])
    missing = [name for name, expected in OPTISCALER_SHA256.items() if need_dlss and not _valid(opti / name, expected)]
    if not need_reshade and not missing:
        return dll, opti
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        if need_reshade:
            report("reshade")
            setup = _archive(cache, work, INSTALLER_FILE)
            pending = work / dll.name
            with zipfile.ZipFile(setup) as package, package.open(dll.name) as src, pending.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            _verify(pending, DLL_FILE[1])
            pending.replace(dll)
        if missing:
            report("optiscaler")
            archive = _archive(cache, work, OPTISCALER_FILE, OPTISCALER_ASSET)
            report("extract")
            _extract_opti(archive, work)
            for name in missing:
                target = opti / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (work / name).replace(target)
    return dll, opti
