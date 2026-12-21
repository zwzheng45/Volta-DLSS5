r"""Exercise pre/post-upscale NR and verify the actual D3D12 frame presented by ReShade.

    python tools/test_scene.py "C:\path\to\amd_fidelityfx_dx12.dll" [pack] [--version-index 0]
    python tools/test_scene.py "C:\path\to\amd_fidelityfx_dx12.dll" --case before --case after
    python tools/test_scene.py --xess "C:\path\to\libxess.dll" [pack] [--case after]
    python tools/test_scene.py --xess "C:\path\to\libxess.dll" --look --case before --case after
    python tools/test_scene.py --ngx "C:\path\to\amd_fidelityfx_dx12.dll" --case before
    python tools/test_scene.py --ngx --xess "C:\path\to\libxess.dll" --case after

Supply a trusted AMD or Intel x64 DLL. Each case runs in its own temporary game folder.
The reference loads a copy of the unmodified library. The others load a local
adapter that forwards to a private copy of the same library. No game is opened.
The optional NGX test stub calls back into this host to run real FSR or XeSS.
It exercises the outer DLSS input adapter without running OptiScaler or NVIDIA DLSS.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import check_shared_dump
import test_addon as addon
from test_fsr_real import brightness_grid, check_backend
from test_image import GAME_HEIGHT, GAME_WIDTH


ADAPTER = addon.NATIVE / "volta_native_ffx.dll"
XESS_ADAPTER = addon.NATIVE / "volta_xess.dll"
NGX_ADAPTER = addon.NATIVE / "volta_ngx.dll"
NGX_STUB = addon.NATIVE / "test_ngx_backend.dll"
FSR_PROVIDER = addon.NATIVE / "volta_fsr.dll"
CASES = {
    "disabled": {"Position": 4, "Enabled": 0},
    "wrong-route": {"Route": 1, "Position": 4},
    "before": {"Position": 3},
    "after": {"Position": 4},
    "auto": {"Route": 0, "Position": 5},
    "toggle": {"Route": 0, "Position": 5, "TraceFrames": 360, "TraceToggles": 1, "ShowStats": 1},
    "stress": {"Route": 0, "Position": 5, "TraceFrames": 360, "TraceToggles": 2, "ShowStats": 1,
               "TraceAllocations": 1, "Width": 1280, "Height": 720},
    "present": {"Route": 4, "Position": 5},
}


@dataclass
class Scene:
    original: np.ndarray   # The game's render target before upscaling
    initial: np.ndarray    # Upscaled frame zero, no previous NR result available
    output: np.ndarray     # Upscaled texture consumed by the game, before adding the HUD
    presented: np.ndarray  # The same frame captured in ReShade, including the HUD


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_toggles(path: Path, rapid: bool = False) -> None:
    with path.open(encoding="utf-8-sig", newline="") as file:
        events = list(csv.DictReader(file))
    panel = [r for r in events if r["event"] == "panel"]
    require({r["enabled"] for r in panel} == {"0", "1"} and len({r["flags"] for r in panel}) == 1,
            "the panel moved or was not exercised across NR toggles")
    frames = {int(r["id"]): r for r in events if r["event"] == "End"}
    windows = [(i + 1, i + 3) for i in range(60, 300, 20)] if rapid else [(91, 120), (191, 220)]
    for frame in range(60, 321):
        r = frames[frame]
        off = any(start <= frame <= stop for start, stop in windows)
        require(r["enabled"] == str(int(not off)), f"unexpected toggled state at {frame}")
        if off:
            require(r["processed"] == frames[frame - 1]["processed"], f"inference during pause at {frame}")
            require(r["applied"] == r["motion"] == "0", f"NR still active on disabled frame {frame}")
            require(r["scene_depth"] == r["delta_source"] == r["delta_age"] == "0",
                    f"stale scene diagnostics on disabled frame {frame}")
        elif any(frame == stop + 1 for _, stop in windows):
            require(r["reset"] == "1" and r["applied"] == "0", f"history survived toggle at {frame}")
        elif not any(stop < frame <= stop + 10 for _, stop in windows):
            require(r["stage"] == "4" and r["applied"] == r["motion"] == "1",
                    f"auto failed to settle after toggling on frame {frame}")
            require(r["depth"] == r["scene_depth"] == r["delta_age"] == "1" and
                    int(r["delta_source"]) + 1 == int(r["token"]), f"unprotected or stale projection on frame {frame}")
    measured = [r for r in frames.values() if int(r["measured_token"])]
    require(len(measured) > (75 if rapid else 100), "missing retired GPU samples")
    for r in measured:
        require(int(r["measured_token"]) < int(r["token"]) and float(r["scene_gpu_ms"]) > 0 and
                0 <= int(r["scene_rejected"]) <= int(r["scene_samples"]) == 80 * 45,
                f"bad scene counters or timing on frame {r['id']}")
    if rapid:
        resources = (path.parent / "resources.csv").read_text(encoding="ascii")
        for label in ("CUDA.input", "CUDA.output", "CUDA.delta", "SceneApply.image", "SceneApply.inputs"):
            require(re.search(rf"Volta\.{re.escape(label)}\.\d+,0x[1-9a-f]", resources), f"missing GPU range for {label}")
    print(f"  stable scene and panel through {len(windows)} off/on cycles ({len(panel)} panel samples)")


def check_xess_backend(path: Path) -> None:
    require(path.is_absolute() and path.suffix.lower() == ".dll" and path.is_file(),
            "supply an absolute path to an existing Intel XeSS DLL")
    # Only inspect the on-disk PE here. The host loads a private copy.
    with path.open("rb") as file:
        head = file.read(64)
        require(len(head) == 64 and head[:2] == b"MZ", "invalid XeSS DLL header")
        file.seek(struct.unpack_from("<I", head, 60)[0])
        require(file.read(6) == b"PE\0\0\x64\x86", "the XeSS DLL must be x64")
    required = {"xessD3D12CreateContext", "xessGetInputResolution", "xessD3D12Init", "xessD3D12Execute", "xessDestroyContext"}
    _, exports = addon.inspect_pe(path)
    missing = required.difference(exports)
    require(not missing, f"missing XeSS exports: {', '.join(sorted(missing))}")


def read_scene(report: addon.Run) -> Scene:
    def read(name: str, w: int = 1280, h: int = 720) -> np.ndarray:
        return np.fromfile(report.folder / f"scene-{name}.raw", np.uint32).reshape(h, w)

    shown = addon.captured(report)
    require(shown is not None and shown.shape == (720, 1280), "missing or incomplete ReShade screenshot")
    original = read("input", 640, 360)
    require(np.array_equal(original, read("returned", 640, 360)), "the upscaler changed the game's original colour texture")
    return Scene(original, read("first"), read("output"), shown)


def with_hud(words: np.ndarray) -> np.ndarray:
    expected = words.copy()
    # draw_scene_hud in native/fakegame12.cpp, tight RGBA8 pixels.
    expected[616:688, 32:256] = 37 | (128 << 8) | (232 << 16) | (255 << 24)
    expected[624:680, 40:168] = 241 | (57 << 8) | (118 << 16) | (255 << 24)
    return expected


def verify_baseline(scene: Scene) -> None:
    source = brightness_grid(addon.rgb8(scene.original))
    output = brightness_grid(addon.rgb8(scene.output))
    for y in (0, 9):
        for x in (0, 16):
            a = source[y:y + 9, x:x + 16].ravel()
            b = output[y:y + 9, x:x + 16].ravel()
            require(a.std() > 1 and b.std() > 1 and np.corrcoef(a, b)[0, 1] > 0.7,
                    f"unmodified upscaler output does not match the input in quadrant ({x // 16}, {y // 9})")


def check_delta(expected: np.ndarray, observed: np.ndarray, before: bool) -> None:
    # Zero camera motion, a flat surface and fixed noise keep the field stable.
    # Before upscaling, spatial reconstruction and temporal history can reshape a
    # local contrast change. Compare the signed effect at the render resolution.
    if before:
        observed = observed.reshape(360, 2, 640, 2, 3).mean(axis=(1, 3))
    energy = np.sum(expected * expected, dtype=np.float64)
    measured = np.sum(observed * observed, dtype=np.float64)
    require(min(energy, measured) > 0.01 * expected.size, "missing visible NR effect")
    agreement = np.sum(expected * observed, dtype=np.float64) / np.sqrt(energy * measured)
    gain = np.sqrt(measured / energy)
    print(f"  signed NR delta agreement {agreement:.4f}, relative RMS {gain:.4f}")
    require(agreement > (0.5 if before else 0.85) and 0.5 < gain < 1.5,
            "the image change does not agree with one application of the model delta")


def check_processed(report: addon.Run, name: str, scene: Scene, base: Scene, api: str) -> None:
    before = name == "before"
    present = name == "present"
    if present:
        report.absent("NR scene active:")
    else:
        stage = "before" if before else "after"
        report.expect(f"NR scene active: {stage} upscale ({api})")
        report.absent(f"NR scene active: {'after' if before else 'before'} upscale ({api})")
    report.expect_processing()
    dump = report.dump
    w, h = (640, 360) if before else (1280, 720)
    meta = [int(v) for v in (dump / "meta.txt").read_text().split()]
    require(meta[:2] == [w, h] and meta[3:8] == [1, 640, 360, 0, check_shared_dump.SDR] and meta[9] == 0,
            f"wrong stage or unexpected model dump: {meta}")
    pitch = meta[2]
    require(pitch >= w * 4 and all((dump / f"{key}.raw").stat().st_size >= (h - 1) * pitch + w * 4
                                   for key in ("source", "result")), "invalid diagnostic readback")
    require(check_shared_dump.check(dump), "model dump failed the image composition checks")
    src = addon.rgb8(addon.dump_words(dump, "source.raw"))
    result = addon.rgb8(addon.dump_words(dump, "result.raw"))
    expected = base.presented if present else scene.original if before else base.output
    error = np.abs(src - addon.rgb8(expected))
    print(f"  model input vs expected stage: mean error {error.mean():.5f}/255")
    require(error.mean() < 0.25, "the model did not receive the unmodified image from the requested stage")
    if not before:
        # A HUD composited after upscaling is absent from the post-upscale input and
        # present in the forced Present input. Check that area independently.
        hud_error = error[616:688, 32:256].mean()
        print(f"  HUD area vs expected stage: mean error {hud_error:.5f}/255")
        require(hud_error < 0.25, "HUD appeared at the wrong processing stage")
    if present:
        observed = addon.rgb8(scene.presented) - addon.rgb8(with_hud(scene.output))
    else:
        observed = addon.rgb8(scene.output) - addon.rgb8(base.output)
    check_delta(result - src, observed, before)


def verify(report: addon.Run, name: str, base: Scene | None, api: str) -> Scene:
    report.absent("Add-ons are still loaded")
    scene = read_scene(report)
    if name != "present":
        addon.compare_frames(report, scene.presented, with_hud(scene.output), f"{api} output + untouched HUD, no extra Present pass")
    if base is None:
        verify_baseline(scene)
    else:
        report.expect('Registered add-on "Volta DLSS 5"', 'Unregistered add-on "Volta DLSS 5"')
        require(np.array_equal(scene.original, base.original), "test scene changed between runs")
        addon.compare_frames(report, scene.initial, base.initial, f"first {api} frame before any delta is available")
        if name in ("disabled", "wrong-route", "present"):
            addon.compare_frames(report, scene.output, base.output, f"unmodified {api} scene")
        if name in ("disabled", "wrong-route"):
            report.absent("NR scene active:", "auto diagnostic dump written")
            require(not (report.dump / "result.raw").exists(), f"{name} still processed a frame")
            if name == "wrong-route":
                report.expect("NR paused")
        else:
            check_processed(report, name, scene, base, api)
    require(report.ok, f"{name} diagnostics failed")
    return scene


def check_ngx(output: str, log: str, name: str) -> None:
    stats = re.search(r"NGX test stub: (\d+) frames, one inner dispatch each, (\d+) replaced inputs, release 1", output)
    host = re.search(r"fake game: (\d+) frames", output)
    require(stats and host and int(stats[1]) == int(host[1]) > 0, "NGX did not delegate exactly once per host frame")
    require((int(stats[2]) > 0) == (name == "before"), "unexpected NGX pre-upscale input replacement count")
    if name == "wrong-route":
        require("NR paused: requested route or stage unavailable (input DLSS)" in log,
                "the nested backend hid the outer DLSS input route")


def inner_adapter(xess: bool, ngx: bool) -> Path:
    if xess:
        return addon.NATIVE / "volta_xess_provider.dll" if ngx else XESS_ADAPTER
    return FSR_PROVIDER if ngx else ADAPTER


def run_case(backend: Path, pack: Path, version: int, name: str, base: Scene | None = None, *,
             xess: bool = False, ngx: bool = False) -> Scene:
    api = "XeSS" if xess else "FSR"
    route = "NGX test stub -> " if ngx else "native "
    print(f"\nTesting {route}{api} {name}" + ("" if xess else f", version index {version}"), flush=True)
    with TemporaryDirectory(prefix=f"{api.lower()}_scene_", dir=addon.NATIVE) as tmp:
        # Let the upscaler's own history converge before comparing to the later reference screenshot.
        settings = {"Width": 640, "Height": 360, "Temporal": 2, "FixedNoise": 1, "Reuse": 0, "DumpFrame": 300,
                    "Route": 3 if xess else 2, **CASES.get(name, {})}
        toggle = name in ("toggle", "stress")
        if ngx and name not in ("auto", "present") and not toggle:
            # Lock to DLSS. The negative case deliberately locks to the inner backend.
            settings["Route"] = (3 if xess else 2) if name == "wrong-route" else 1
        # Match the exact temporal sample in both processes. XeSS can produce slightly
        # different pixels on adjacent frames, even with a still camera. At 60 fps this
        # is also late enough for ReShade's startup banner to have disappeared.
        capture_frame = 420
        folder, dump = addon.stage_game("game", pack, settings, stage=Path(tmp), program=addon.FAKEGAME12,
                                        reshade=addon.RESHADE, addon=base is not None and not toggle, capture_frame=capture_frame)
        if toggle:
            shutil.copy2(addon.NATIVE / "volta-trace.addon64", folder / addon.ADDON.name)
        target = folder / ("libxess.dll" if xess else "amd_fidelityfx_dx12.dll")
        if base is None:
            shutil.copy2(backend, target)
        else:
            shutil.copy2(inner_adapter(xess, ngx), target)
            (folder / "backend").mkdir()
            shutil.copy2(backend, folder / "backend" / f"volta_{api.lower()}_backend.dll")
            if ngx:
                shutil.copy2(NGX_ADAPTER, folder / NGX_ADAPTER.name)
                shutil.copy2(NGX_STUB, folder / "backend" / "volta_ngx_backend.dll")
                (folder / "scene-ngx.test").touch()
        (folder / f"scene-{api.lower()}.test").touch()
        if not xess:
            (folder / "real-fsr.test").write_text(f"{version} 0\n", encoding="ascii")
        (folder / "input.txt").write_text(f"16 640 360 0 0 640 360 {1 / 640:.10g} {1 / 360:.10g} 1 -1 0 0\n")
        np.zeros((360, 640, 2), dtype=np.float16).tofile(folder / "input.raw")
        args = [str(folder / addon.FAKEGAME12.name), str(addon.IMAGE), str(GAME_WIDTH), str(GAME_HEIGHT),
                "--motion-addon", str(folder), "--format", "rgba8", "--window", "1280x720", "--fps", "60",
                "--seconds", "45", "--speed", "0", "--teardown", "--adapter", "nvidia"]
        result = subprocess.run(args, cwd=folder, capture_output=True, text=True, errors="replace", timeout=120)
        output = result.stdout + result.stderr
        logfile = folder / "ReShade.log"
        log = logfile.read_text(encoding="utf-8", errors="replace") if logfile.is_file() else ""
        addon.show(output, log)
        require(result.returncode == 0 and addon.TEARDOWN_LINE in output and f"real {api} dispatch succeeded" in output,
                f"{api} host did not finish cleanly (exit {result.returncode})")
        require(f"fake game: {capture_frame} frames " in output, "capture did not stop on the requested frame")
        if xess:
            require("returned 0, input 640x360" in output and "xessDestroyContext returned 0" in output,
                    "XeSS input resolution or context destruction failed")
        else:
            require(f"selected version {version} (" in output, "wrong FSR version")
        if ngx and base is not None:
            check_ngx(output, log, name)
        if toggle:
            check_toggles(dump / "present.csv", name == "stress")
            require(base is not None, "missing reference")
            return base
        return verify(addon.Run(folder, dump, result.returncode, output, log, "D3D12"), name, base, api)


def run(backend: Path, pack: Path, version: int, cases: list[str] | None, *, xess: bool = False, ngx: bool = False) -> None:
    if xess:
        require(version == 0, "--version-index is only supported for FSR")
        check_xess_backend(backend)
    else:
        require(0 <= version < 256, "version index out of range")
        check_backend(backend)
    adapters = [inner_adapter(xess, ngx)]
    if ngx:
        adapters.extend((NGX_ADAPTER, NGX_STUB))
    for path in (*adapters, addon.FAKEGAME12, addon.RESHADE, addon.ADDON, addon.CAPTURE, addon.IMAGE, pack):
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
    reference = run_case(backend, pack, version, "reference", xess=xess)
    for name in cases or [c for c in CASES if c not in ("toggle", "stress")]:
        run_case(backend, pack, version, name, reference, xess=xess, ngx=ngx)
    print(f"{'NGX test stub ->' if ngx else 'Native'} {'XeSS' if xess else 'FSR'} scene checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path, help="absolute path to a trusted x64 AMD FFX or Intel XeSS runtime")
    parser.add_argument("pack", nargs="?", type=Path, default=addon.ROOT / "build" / "packs" / "vdlss_small.pack")
    parser.add_argument("--version-index", type=int, default=0, help="zero-based FFX version index")
    parser.add_argument("--xess", action="store_true", help="test Intel XeSS-SR instead of AMD FSR")
    parser.add_argument("--ngx", action="store_true", help="wrap FSR or XeSS with the test NGX stub to check nested routing")
    parser.add_argument("--case", choices=CASES, action="append", help="run selected cases with a direct runtime reference")
    parser.add_argument("--look", action="store_true", help="process the scene with two independently configured NR passes")
    args = parser.parse_args()
    if args.look:
        for settings in CASES.values():
            settings.update(Passes=2, Skin=80, Pass2FollowPass1=0, Pass2Style=2, Pass2Skin=30,
                            Pass2Tone=0.6, Pass2Structure=0.8, EditStrength=0.9, DeltaPasses=0.5)
    try:
        run(args.dll, args.pack.resolve(), args.version_index, args.case, xess=args.xess, ngx=args.ngx)
    except (OSError, ValueError, struct.error, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"FAIL  {error}") from error
