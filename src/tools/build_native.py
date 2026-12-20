"""Build the native programs with the project-local llvm-mingw toolchain.

    python build_native.py [target ...]      (default: every target)

Targets: vdcli (runtime harness), voltanr (capture overlay host), fakegame / fakegame12 (D3D11 / D3D12 stand-ins
for a game), voltanr_hook (the DLL that runs inside the game), dlss5 (the loader that injects it), addon (the
ReShade add-on volta-dlss5.addon64), addon_capture (a second add-on that test_addon.py uses to see the presented
frames). The two add-ons need the ReShade and Dear ImGui headers in tools/reshade-sdk (fetch_reshade_sdk.py).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLCHAIN = next((ROOT / "tools" / "llvm-mingw").glob("llvm-mingw-*"))
CXX = TOOLCHAIN / "bin" / "clang++.exe"
SRC = ROOT / "src" / "native"
OUT = ROOT / "build" / "native"
RESHADE_SDK = ROOT / "tools" / "reshade-sdk"    # include/reshade*.hpp (ReShade 6.8.0), imgui/imgui.h + imconfig.h (1.92.5-docking)
ADDON_FLAGS = ["-shared", "-Wl,--exclude-all-symbols", "-isystem", str(RESHADE_SDK / "include"), "-isystem", str(RESHADE_SDK / "imgui")]
ADDON_NEEDS = [RESHADE_SDK / "include" / "reshade.hpp", RESHADE_SDK / "imgui" / "imgui.h"]

# WIDL_EXPLICIT_AGGREGATE_RETURNS: D3D12 methods that return structs, declared the way MSVC-built d3d12.dll expects.
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-static", "-municode", "-DUNICODE", "-D_UNICODE", "-DWIDL_EXPLICIT_AGGREGATE_RETURNS"]
RUNTIME = [SRC / "vdlss.cpp", SRC / "cuda_api.cpp"]
BRIDGE = [SRC / "d3d12_bridge.cpp", *RUNTIME]
TARGETS = {
    "vdcli": {"sources": [SRC / "vdcli.cpp", *RUNTIME], "libs": [], "flags": ["-mconsole"]},
    "voltanr": {"sources": [SRC / "voltanr.cpp", *RUNTIME],
                "libs": ["-ld3d11", "-ldxgi", "-ld3dcompiler", "-ldwmapi", "-luser32", "-lgdi32", "-lshcore", "-lwinmm", "-lole32", "-lshell32", "-ladvapi32"],
                "flags": ["-mconsole"]},
    "fakegame": {"sources": [SRC / "fakegame.cpp"], "libs": ["-ld3d11", "-ldxgi", "-ld3dcompiler", "-luser32", "-lgdi32"], "flags": ["-mconsole"]},
    "fakegame12": {"sources": [SRC / "fakegame12.cpp", *BRIDGE], "libs": ["-ld3d12", "-ldxgi", "-ld3dcompiler", "-luser32", "-lgdi32"],
                   "flags": ["-mconsole"]},
    "voltanr_hook": {"sources": [SRC / "hook.cpp", *BRIDGE], "libs": ["-luser32", "-lgdi32", "-ladvapi32"],
                     "flags": ["-shared", "-Wl,--exclude-all-symbols"], "output": "voltanr_hook.dll"},
    "addon": {"sources": [SRC / "addon.cpp", SRC / "nr_session.cpp", *BRIDGE], "libs": ["-luser32", "-lgdi32", "-ladvapi32", "-lntdll"],
              "flags": ADDON_FLAGS, "output": "volta-dlss5.addon64", "needs": ADDON_NEEDS},
    "addon_capture": {"sources": [SRC / "addon_capture.cpp"], "libs": [], "flags": ADDON_FLAGS, "output": "volta-test-capture.addon64",
                      "needs": ADDON_NEEDS},
    "dlss5": {"sources": [SRC / "loader.cpp"], "libs": ["-luser32", "-lshell32", "-ladvapi32"], "flags": ["-mconsole"]},
}


def build(name: str) -> None:
    target = TARGETS[name]
    if not all(Path(s).exists() for s in target["sources"]):
        print(f"skip {name}: sources missing")
        return
    missing = [str(p) for p in target.get("needs", []) if not Path(p).exists()]
    if missing:
        print(f"skip {name}: missing {', '.join(missing)}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / target.get("output", f"{name}.exe")
    command = [str(CXX), *COMMON, *target["flags"], "-o", str(output), *(str(s) for s in target["sources"]), *target["libs"]]
    result = subprocess.run(command, capture_output=True, text=True)
    text = (result.stdout + result.stderr).strip()
    if text:
        print(text)
    if result.returncode != 0:
        raise SystemExit(f"build of {name} failed")
    print(f"built {output} ({output.stat().st_size / 1024:.0f} KiB)")


def main() -> None:
    for name in sys.argv[1:] or list(TARGETS):
        build(name)


if __name__ == "__main__":
    main()
