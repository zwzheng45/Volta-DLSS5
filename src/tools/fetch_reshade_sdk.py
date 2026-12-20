"""Fetches what the ReShade add-on needs to be built and tested, into tools/reshade-sdk (which is not part of the
repository):

    python fetch_reshade_sdk.py [--headers] [--to folder]

  include/   the add-on API headers of ReShade 6.8.0 (API version 20)       github.com/crosire/reshade, tag v6.8.0
  imgui/     imgui.h and imconfig.h of Dear ImGui 1.92.5 (docking branch)   github.com/ocornut/imgui, tag v1.92.5-docking
  bin/       ReShade64.dll, taken out of the installer of ReShade 6.8.0 "with full add-on support" (reshade.me):
             what test_addon.py puts next to the stand-in game. Left out with --headers.

The versions belong together: ReShade hands its add-ons a table of ImGui functions that is laid out for the ImGui
version it was built with, and addon.cpp is written against these headers. Every file is checked against a pinned
SHA-256; one that is already there and matches is left alone.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESHADE = "https://raw.githubusercontent.com/crosire/reshade/v6.8.0/include/"
IMGUI = "https://raw.githubusercontent.com/ocornut/imgui/v1.92.5-docking/"
INSTALLER = "https://reshade.me/downloads/ReShade_Setup_6.8.0_Addon.exe"

HEADERS = {
    "include/reshade.hpp": (RESHADE + "reshade.hpp", "cf3cd150920ea310b4b1e2e4f11ab8d7221a9fc18755f4891a026563311b524c"),
    "include/reshade_api.hpp": (RESHADE + "reshade_api.hpp", "8d83ec8a620c48da7a20d975bd27b3345b24d3f0d5b78ae4c4fe633d61b804eb"),
    "include/reshade_api_device.hpp": (RESHADE + "reshade_api_device.hpp", "a716c44b6fbb064dbbb0826687728f21aa71ed45e13564e4dc1cdf36da5bdfa0"),
    "include/reshade_api_format.hpp": (RESHADE + "reshade_api_format.hpp", "68caa17fef712043e810ab88770c15af009aa3c7693e5c115ddc324f2d0809a7"),
    "include/reshade_api_pipeline.hpp": (RESHADE + "reshade_api_pipeline.hpp", "5bda8e07260c2c60f0fd18a78b11782aed8f69e5d24b5757874614caafdf416f"),
    "include/reshade_api_resource.hpp": (RESHADE + "reshade_api_resource.hpp", "32cdafe6d783813f3ac72ad43e426638d8d0fef56bcb558fad218a14cfb75ee3"),
    "include/reshade_events.hpp": (RESHADE + "reshade_events.hpp", "2717f56e2bd89af6d708c9c316353d6581c5a41d4526629fadba51d13be57a89"),
    "include/reshade_overlay.hpp": (RESHADE + "reshade_overlay.hpp", "ed914b12fbc41ed038287b0163c0bc934772afcff2c22392044c6008adc5ae79"),
    "imgui/imgui.h": (IMGUI + "imgui.h", "07562842049eaca4e47c3fcdcc9d8eafd442695b9856d6f6639e92e1bb6c737e"),
    "imgui/imconfig.h": (IMGUI + "imconfig.h", "6e5687893594ebfaf8569280cfea83d025904a8a4e23bec073086f6c5bc8f7fb"),
}
INSTALLER_FILE = ("bin/ReShade_Setup_6.8.0_Addon.exe", INSTALLER, "afe4c8f13048306307983b8b3d41d5bf00a86820440b0e57dea10950e1176445")
DLL_FILE = ("bin/ReShade64.dll", "0cee63f9c9f13f3ac909c5b4903f4dbb4b719a7ab3b4f13b0deaf83c814b94f7")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(target: Path, url: str, expected: str) -> bool:
    if target.is_file() and digest(target) == expected:
        print(f"  ok       {target.name}")
        return True
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    except OSError as error:
        print(f"  FAILED   {target.name}: {url}: {error}")
        return False
    found = hashlib.sha256(data).hexdigest()
    if found != expected:
        print(f"  FAILED   {target.name}: {url} has SHA-256 {found}, expected {expected}")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print(f"  fetched  {target.name}  ({len(data)} bytes)")
    return True


def main() -> None:
    arguments = sys.argv[1:]
    headers_only = "--headers" in arguments
    folder = Path(arguments[arguments.index("--to") + 1]) if "--to" in arguments else ROOT / "tools" / "reshade-sdk"
    print(f"ReShade 6.8.0 add-on SDK in {folder}")
    ok = all([fetch(folder / name, url, expected) for name, (url, expected) in HEADERS.items()])
    if not headers_only:
        name, url, expected = INSTALLER_FILE
        dll = folder / DLL_FILE[0]
        if dll.is_file() and digest(dll) == DLL_FILE[1]:
            print(f"  ok       {dll.name}")
        elif fetch(folder / name, url, expected):
            with zipfile.ZipFile(folder / name) as archive:     # the installer carries the DLLs in a zip archive at its end
                dll.write_bytes(archive.read("ReShade64.dll"))
            if digest(dll) == DLL_FILE[1]:
                print(f"  unpacked {dll.name}")
            else:
                print(f"  FAILED   {dll.name}: unexpected SHA-256 {digest(dll)}")
                ok = False
        else:
            ok = False
    if not ok:
        raise SystemExit("some files are missing: the add-on cannot be built or tested without them")
    print("complete" + (" (headers only)" if headers_only else ""))


if __name__ == "__main__":
    main()
