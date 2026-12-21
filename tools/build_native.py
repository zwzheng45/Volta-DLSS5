"""Build the native programs with the project-local llvm-mingw toolchain.

    python build_native.py [target ...]      (default: every target)

Targets: vdcli (runtime harness), voltanr (capture overlay host), fakegame / fakegame11 / fakegame12 (D3D11 / D3D12 stand-ins
for a game), voltanr_hook (the DLL that runs inside the game), dlss5 (the loader that injects it), addon (the
ReShade add-on volta-dlss5.addon64, with VoltaDLSS5.fx copied next to it), addon_capture (a second add-on that
test_addon.py uses to see the presented frames), volta_fsr (OptiScaler FFX provider), volta_native_ffx,
volta_ngx, volta_xess, volta_native_xess, volta_fsr2, volta_fsr3 (DX12 adapters), model_tool, test_scene_apply, test_fsr_backend
(stub for test_fsr.py). The two add-ons need the ReShade and Dear ImGui headers in
tools/reshade-sdk (fetch_reshade_sdk.py).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = next((ROOT / "tools" / "llvm-mingw").glob("llvm-mingw-*"))
CXX = TOOLCHAIN / "bin" / "clang++.exe"
SRC = ROOT / "native"
OUT = ROOT / "build" / "native"
RESHADE_SDK = ROOT / "tools" / "reshade-sdk"    # include/reshade*.hpp (ReShade 6.8.0), imgui/imgui.h + imconfig.h (1.92.5-docking)
ADDON_FLAGS = ["-shared", "-Wl,--exclude-all-symbols", "-isystem", str(RESHADE_SDK / "include"), "-isystem", str(RESHADE_SDK / "imgui")]
ADDON_NEEDS = [RESHADE_SDK / "include" / "reshade.hpp", RESHADE_SDK / "imgui" / "imgui.h"]

# WIDL_EXPLICIT_AGGREGATE_RETURNS: D3D12 methods that return structs, declared the way MSVC-built d3d12.dll expects.
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-static", "-municode", "-DUNICODE", "-D_UNICODE", "-DWIDL_EXPLICIT_AGGREGATE_RETURNS"]
RUNTIME = [SRC / "vdlss.cpp", SRC / "cuda_api.cpp"]
BRIDGE = [SRC / "d3d12_bridge.cpp", *RUNTIME]
TARGETS = {
    "test_nr_scheduler": {"sources": [SRC / "test_nr_scheduler.cpp", SRC / "nr_scheduler.cpp", SRC / "scene_apply.cpp"],
                          "libs": ["-ld3d12", "-ldxgi"], "flags": ["-mconsole"]},
    "test_temporal_stability": {"sources": [SRC / "test_temporal_stability.cpp", *RUNTIME], "libs": [], "flags": ["-mconsole"]},
    "test_nr_look": {"sources": [SRC / "test_nr_look.cpp", *RUNTIME], "libs": [], "flags": ["-mconsole"]},
    "model_tool": {"sources": [SRC / "model_tool.cpp"], "libs": ["-lbcrypt"], "flags": ["-mconsole"]},
    "test_scene_apply": {"sources": [SRC / "test_scene_apply.cpp", SRC / "scene_apply.cpp"],
                         "libs": ["-ld3d12", "-ldxgi"], "flags": ["-mconsole"]},
    "vdcli": {"sources": [SRC / "vdcli.cpp", *RUNTIME], "libs": [], "flags": ["-mconsole"]},
    "voltanr": {"sources": [SRC / "voltanr.cpp", *RUNTIME],
                "libs": ["-ld3d11", "-ldxgi", "-ld3dcompiler", "-ldwmapi", "-luser32", "-lgdi32", "-lshcore", "-lwinmm", "-lole32", "-lshell32", "-ladvapi32"],
                "flags": ["-mconsole"]},
    "fakegame": {"sources": [SRC / "fakegame.cpp"], "libs": ["-ld3d11", "-ldxgi", "-ld3dcompiler", "-luser32", "-lgdi32"], "flags": ["-mconsole"]},
    "fakegame11": {"sources": [SRC / "fakegame11.cpp"], "libs": ["-ld3d11", "-ldxgi", "-ld3dcompiler", "-luser32", "-lgdi32"], "flags": ["-mconsole"]},
    "fakegame12": {"sources": [SRC / "fakegame12.cpp", *BRIDGE], "libs": ["-ld3d12", "-ldxgi", "-ld3dcompiler", "-luser32", "-lgdi32"],
                   "flags": ["-mconsole"]},
    "voltanr_hook": {"sources": [SRC / "hook.cpp", *BRIDGE], "libs": ["-luser32", "-lgdi32", "-ladvapi32"],
                     "flags": ["-shared", "-Wl,--exclude-all-symbols"], "output": "voltanr_hook.dll"},
    # VoltaDLSS5.fx goes into ReShade's Shaders folder: the technique that marks the place of the pass among the effects
    "addon": {"sources": [SRC / "addon.cpp", SRC / "nr_session.cpp", SRC / "d3d11_bridge.cpp", SRC / "motion_feed.cpp",
                          SRC / "nr_scheduler.cpp", SRC / "scene_apply.cpp", *BRIDGE], "libs": ["-luser32", "-lgdi32", "-ladvapi32", "-lntdll"],
              "flags": ADDON_FLAGS, "output": "volta-dlss5.addon64", "needs": ADDON_NEEDS, "files": [SRC / "VoltaDLSS5.fx"]},
    "volta_fsr": {"sources": [SRC / "volta_fsr.cpp"], "libs": [],
                  "flags": ["-shared", "-Wl,--exclude-all-symbols"], "output": "volta_fsr.dll"},
    "volta_xess_provider": {"sources": [SRC / "volta_xess.cpp"], "libs": [],
                            "flags": ["-DVOLTA_XESS_PROVIDER", "-shared", "-Wl,--exclude-all-symbols"], "output": "volta_xess_provider.dll"},
    "volta_native_xess": {"sources": [SRC / "volta_xess.cpp", SRC / "volta_native_xess.cpp", SRC / "volta_native_xess.def"],
                          "libs": [], "flags": ["-DVOLTA_NATIVE_XESS", "-shared", "-Wl,--exclude-all-symbols"],
                          "output": "volta_native_xess.dll"},
    "volta_native_ffx": {"sources": [SRC / "volta_fsr.cpp"], "libs": [],
                         "flags": ["-DVOLTA_NATIVE_FFX", "-shared", "-Wl,--exclude-all-symbols"], "output": "volta_native_ffx.dll"},
    "test_fsr_backend": {"sources": [SRC / "test_fsr_backend.cpp"], "libs": [],
                         "flags": ["-shared", "-Wl,--exclude-all-symbols"], "output": "test_fsr_backend.dll"},
    "test_ngx_backend": {"sources": [SRC / "test_ngx_backend.cpp"], "libs": [],
                         "flags": ["-shared", "-Wl,--exclude-all-symbols"], "output": "test_ngx_backend.dll"},
    "addon_capture": {"sources": [SRC / "addon_capture.cpp"], "libs": [], "flags": ADDON_FLAGS, "output": "volta-test-capture.addon64",
                      "needs": ADDON_NEEDS},
    "dlss5": {"sources": [SRC / "loader.cpp"], "libs": ["-luser32", "-lshell32", "-ladvapi32"], "flags": ["-mconsole"]},
}
TARGETS["addon_trace"] = {**TARGETS["addon"], "sources": [*TARGETS["addon"]["sources"], SRC / "frame_probe.cpp"],
                          "flags": [*ADDON_FLAGS, "-DVOLTA_FRAME_TRACE"], "output": "volta-trace.addon64"}
for adapter in ("volta_xess", "volta_ngx", "volta_fsr2", "volta_fsr3"):
    TARGETS[adapter] = {"sources": [SRC / f"{adapter}.cpp"], "libs": [],
                        "flags": ["-shared", "-Wl,--exclude-all-symbols"], "output": f"{adapter}.dll"}


def embed_look_kernel() -> None:
    """Ship the new frame kernels inside the add-on, independent of the user's pack version."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from vdlss.build import build as build_cuda

    cubin, _ = build_cuda("frame", {"NR_LOOK": 1}, verbose=False)
    data = cubin.read_bytes()
    header = OUT / "nr_look_cubin.h"
    lines = ["alignas(16) static constexpr unsigned char kNrLookCubin[] = {"]
    for start in range(0, len(data), 24):
        lines.append("    " + ", ".join(f"0x{x:02x}" for x in data[start:start + 24]) + ",")
    header.write_text("\n".join([*lines, "};", ""]), encoding="ascii")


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
    flags = list(target["flags"])
    if name in ("addon", "addon_trace", "test_nr_look"):
        embed_look_kernel()
        flags.extend(["-DVD_NR_LOOK", "-I", str(OUT)])
    command = [str(CXX), *COMMON, *flags, "-o", str(output), *(str(s) for s in target["sources"]), *target["libs"]]
    result = subprocess.run(command, capture_output=True, text=True)
    text = (result.stdout + result.stderr).strip()
    if text:
        print(text)
    if result.returncode != 0:
        raise SystemExit(f"build of {name} failed")
    print(f"built {output} ({output.stat().st_size / 1024:.0f} KiB)")
    for extra in target.get("files", []):       # shipped along as they are
        shutil.copy2(extra, OUT / Path(extra).name)
        print(f"copied {OUT / Path(extra).name}")


def main() -> None:
    for name in sys.argv[1:] or list(TARGETS):
        build(name)


if __name__ == "__main__":
    main()
