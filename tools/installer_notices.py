"""Collect third-party notices in the setup build environment, before freezing."""
from __future__ import annotations

import platform
import re
import sys
from importlib.metadata import Distribution, distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def _archive_packages():
    """Follow py7zr's runtime requirements for this interpreter, excluding extras."""
    pending = ["py7zr"]
    seen = set()
    while pending:
        name = canonicalize_name(pending.pop(0))
        if name in seen:
            continue
        seen.add(name)
        package = distribution(name)
        yield package
        for value in package.requires or ():
            requirement = Requirement(value)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)


def _credits(package: Distribution) -> list[str]:
    meta = package.metadata
    lines = [f"{package.name} {package.version}"]
    for value in (meta.get("Author") or meta.get("Author-email"),
                  meta.get("License-Expression") or meta.get("License")):
        if value:
            lines.append(value)
    links = dict(item.split(", ", 1) for item in meta.get_all("Project-URL", []))
    source = links.get("Source") or links.get("Source Code") or meta.get("Home-page")
    if source:
        lines.append(source)

    # Some LGPL wheels put the authors of the underlying codecs in METADATA,
    # while the accompanying license file only contains the common LGPL text.
    lines.extend(line.lstrip("*- ") for line in meta.get_payload().splitlines() if "Copyright (" in line)
    if package.name in ("inflate64", "multivolumefile"):
        init = package.locate_file(f"{package.name}/__init__.py").read_text(encoding="utf-8")
        lines.extend(re.findall(r'Copyright \(C\) [^"\n]+', init))
    return lines


def _build_notices(packages, heading: str, subheading: str) -> str:
    """Return bilingual component credits and verbatim local license texts for the given packages."""
    base = Path(sys.base_prefix)
    python_terms = (base / "LICENSE.txt").read_text(encoding="utf-8")
    runtime = [f"CPython {platform.python_version()} (Windows)"]
    for name, script in (("Tcl", "tcl8.6/init.tcl"), ("Tk", "tk8.6/tk.tcl")):
        text = (base / "tcl" / script).read_text(encoding="utf-8")
        version = re.search(rf"package require -exact {name}\s+([\d.]+)", text)
        if not version:
            raise ValueError(f"Missing {name} version in {script}")
        runtime.append(f"{name} {version[1]}")
        runtime.extend(re.findall(r"^# (Copyright .+)", text, re.MULTILINE))

    # The Windows CPython distribution includes both Tcl and Tk terms in
    # LICENSE.txt. Tk also ships a separate copy in its script directory.
    tk_terms = (base / "tcl/tk8.6/license.terms").read_text(encoding="utf-8")
    if tk_terms not in python_terms:
        python_terms += "\n" + tk_terms
    documents = {python_terms: ["CPython, Tcl, Tk / LICENSE.txt"]}
    entries = ["\n".join(runtime)]
    for package in packages:
        credits = _credits(package)
        files = [item for item in package.files or ()
                 if item.parts[0].endswith(".dist-info")
                 and item.name.upper().startswith(("LICENSE", "COPYING", "AUTHORS", "NOTICE"))]
        if not files:
            raise FileNotFoundError(f"Missing license for {package.name} {package.version}")
        for item in files:
            text = item.read_text(encoding="utf-8")
            documents.setdefault(text, []).append(f"{package.name} / {item.name}")
        entries.append("\n".join(credits))

    sections = [heading, subheading, *entries, "许可与署名原文 / License and attribution texts"]
    for text, titles in documents.items():
        sections.append("=" * 72 + "\n" + "\n".join(titles) + "\n\n" + text)
    return "\n\n".join(sections) + "\n"


def notices() -> str:
    """Return bilingual component credits and verbatim local license texts."""
    return _build_notices(
        (distribution("pyinstaller"), distribution("pefile"), *_archive_packages()),
        "Volta DLSS 5 安装器第三方声明 / Installer third-party notices",
        "运行时、PyInstaller 启动器及解压组件 / Runtime, PyInstaller bootloader and archive components",
    )


def launcher_notices() -> str:
    """Return third-party notices for the lightweight DX12 injection launcher (no pefile/py7zr)."""
    return _build_notices(
        (distribution("pyinstaller"),),
        "Volta DLSS 5 DX12 启动器第三方声明 / DX12 launcher third-party notices",
        "运行时与 PyInstaller 启动器 / Runtime and PyInstaller bootloader",
    )


def reshade_notices(path: Path) -> str:
    """Extract the text resources from the exact ReShade DLL in the offline bundle."""
    import pefile
    sections = []
    with pefile.PE(str(path), fast_load=True) as dll:
        dll.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]])
        resources = next(e for e in dll.DIRECTORY_ENTRY_RESOURCE.entries if e.id == 10)
        entries = {entry.id: entry for entry in resources.directory.entries}
        for index in range(701, 712):
            info = entries[index].directory.entries[0].data.struct
            text = dll.get_data(info.OffsetToData, info.Size).decode("utf-8-sig")
            sections.append(f"ReShade 6.8.0 / {index}\n\n" + text.replace("\r\n", "\n"))
    return "\n\n".join(sections)
