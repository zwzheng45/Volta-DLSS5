"""Discover native D3D12 upscalers without loading any game code."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class Adapter:
    label: str
    binary: str
    backend: str
    vendor: bytes
    versions: tuple[tuple[int, int], ...]


# Check the version family, publisher metadata, architecture AND the complete
# name/ordinal table. The FFX loader has identical entry points but resolves
# sibling providers relative to its own path, so never move the loader.
FFX = Adapter("FSR", "volta_native_ffx.dll", "volta_fsr_backend.dll",
              b"Advanced Micro Devices, Inc.", ((1, 0), (1, 1)))
FSR = Adapter("FSR", "volta_native_ffx.dll", "volta_fsr_backend.dll",
              b"Advanced Micro Devices, Inc.", ((3, 1), (4, 0), (4, 1)))
XESS = Adapter("XeSS", "volta_native_xess.dll", "volta_xess_backend.dll", b"Intel Corporation", ((2, 0),))
NATIVE = {"amd_fidelityfx_dx12.dll": FFX, "amd_fidelityfx_upscaler_dx12.dll": FSR, "libxess.dll": XESS}
DLSS = {"nvngx_dlss.dll", "sl.dlss.dll"}
SKIP = {".git", "optiscaler", "backup", "backups", "saves", "saved", "backend", "volta-data",
        "win32", "x86", "win32_shipping", "redist", "_commonredist"}


def roots(exe: Path):
    base = exe.parent
    yield "", base
    if base.name.lower() == "win64" and base.parent.name.lower() == "binaries":
        yield "@project", base.parent.parent / "Plugins"
        yield "@engine", base.parent.parent.parent / "Engine/Plugins"


def libraries(exe: Path):
    for prefix, root in roots(exe):
        if root == root.parent or not root.is_dir() or root.resolve() != root:
            continue
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP and not d.startswith("@")
                             and not os.path.islink(os.path.join(folder, d))
                             and not getattr(os.path, "isjunction", os.path.islink)(os.path.join(folder, d)))
            for name in sorted(files):
                lower = name.lower()
                if lower not in DLSS and lower not in NATIVE:
                    continue
                path = Path(folder) / name
                if path.is_file() and path.resolve() == path:
                    yield lower, (PurePosixPath(prefix) / path.relative_to(root)).as_posix(), path


def target(exe: Path, name: str) -> Path:
    """Resolve only canonical paths within the game and its two recognized UE plugin roots."""
    parts = PurePosixPath(name).parts
    if (not parts or any(x in ("", ".", "..") or x.endswith((" ", ".")) for x in parts)
            or "/".join(parts) != name or any(c in name for c in "\\:\0") or name.startswith("/")):
        raise ValueError(f"Invalid game path: {name}")
    prefix = parts[0] if parts[0].startswith("@") else ""
    root = dict(roots(exe)).get(prefix)
    if root is None:
        raise ValueError(f"Unknown plugin root: {name}")
    path = root.joinpath(*(parts[1:] if prefix else parts))
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"Refusing to write through a link: {path}")
    return path


def backend_name(name: str) -> str:
    key = PurePosixPath(name)
    return (key.parent / "backend" / NATIVE[key.name.lower()].backend).as_posix()


def compatible(source: Path, adapter: Adapter, native: Path) -> bool:
    """Compatibility check only. Never infer trust from PE metadata or execute the file."""
    import pefile

    def exports(pe):
        return sorted((sym.ordinal, sym.name or b"") for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols)

    try:
        with pefile.PE(str(source), fast_load=True) as pe:
            if pe.FILE_HEADER.Machine != 0x8664 or not pe.FILE_HEADER.Characteristics & 0x2000:
                return False
            pe.parse_data_directories(directories=[0, 2])
            version = pe.VS_FIXEDFILEINFO[0].FileVersionMS
            if (version >> 16, version & 65535) not in adapter.versions:
                return False
            info = [table.entries for blocks in pe.FileInfo for block in blocks
                    for table in getattr(block, "StringTable", ())]
            if not any(i.get(b"CompanyName") == adapter.vendor
                       and b"Loader" not in i.get(b"FileDescription", b"")
                       and (b"XeSS" if adapter == XESS else b"FidelityFX") in i.get(b"ProductName", b"")
                       for i in info):
                return False
            original = exports(pe)
        with pefile.PE(str(native / adapter.binary), fast_load=True) as wrapper:
            wrapper.parse_data_directories(directories=[0])
            return bool(original) and original == exports(wrapper)
    except (pefile.PEFormatError, AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False
