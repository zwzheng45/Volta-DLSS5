"""End-to-end verification of the ReShade add-on (volta-dlss5.addon64) against a D3D11 or D3D12 stand-in game
(fakegame11.exe or fakegame12.exe without --inline), with ReShade loaded as dxgi.dll next to it.

    python test_addon.py [--api 11|12] [--no-hotkeys] [--reshade ReShade64.dll] [--look-only] [pack]
    python test_addon.py --screenshots <folder> [pack]      pictures of the panel and of the statistics, to look at

Needs the 64-bit DLL of ReShade 6.8.0 or later *with full add-on support* (the standard build does not load
add-ons): tools/reshade-sdk/bin/ReShade64.dll, which fetch_reshade_sdk.py fetches, or another one via --reshade.

Checks:
  0. Static PE audit: no static d3d11/d3d12/dxgi/nvcuda/MinGW runtime imports. Check the ReShade exports and
     VoltaSubmitMotionD3D12.
  1. rgb10 back buffer, 960x540, split view. The game releases its device before it exits. The pack lies next
     to the add-on.
  2. rgba8 back buffer, 640x360, a moving picture with the network on every second frame: a frame it ran on (a,
     with the pack in the place shared between games), and a frame that applies the previous delta again (b).
  3. bgra8 back buffer, 1280x720, a still picture. The game exits without releasing anything.
  4. The same as 3 with a ReShade effect (colour inversion) switched on: the pass runs before the effects.
  5. No model pack: the game runs untouched and the log says why.
  6. The game renders on another GPU than the network runs on.
  7. HDR output: an HDR10 swap chain (a), scRGB with the white set to 300 nits (b), and HDR10 that the game
     switches on while it runs (c). On D3D11, compare the captured raw HDR inputs with textures read back by
     the game before Present in (a) and (b).
  8. The game changes its resolution while it runs.
  9. D3D12 only: voltanr_hook.dll (dlss5.exe) processes the same game: the add-on stands by.
 10. The model pack is missing when the game starts and is put in place while it runs.
 11. Ctrl+Alt+F11 is pressed while the game runs: the split view comes on and is kept in ReShade.ini.
 12. Original Direct3D 11 game (fakegame.exe): compare the input and output with ReShade screenshots taken
     without the add-on and with it.
 13. Ctrl+Alt+F11 is pressed while ReShade's overlay is open (ReShade then keeps the keyboard from the game).
 14. Position=1, the pass after the ReShade effects: the network is given the inverted picture, and what it
     makes of that is presented as it is.
 15. Position=2, the pass at the technique VoltaDLSS5 (native/VoltaDLSS5.fx), which stands between two effects:
     the network is given the picture with the first effect in it, and the second effect is applied to the result.
 16. Position=2 with that technique switched off: the pass runs before the effects, as in 4.
 17. Position=1, and ReShade's effects are switched off while the game runs: every frame is processed, also the
     one that waited for effects which did not come.
 18. Position=1 with HDR10 output.
 19. NR appearance: stock pack, edit strength, two passes with an extra fraction of the last change,
     independent skin controls, reuse of a four-pass result and HDR split views. Use --look-only to run just these cases.

The cases that process frames dump one and verify it pixel-for-pixel via check_shared_dump + vdcli. Cases 3-5, 8,
9, 11 and 14-17 also look at the frame that ReShade presents, through a second add-on (volta-test-capture.addon64):
it must be the processed frame (3, 8, 14, 17), the processed frame with the effect on top (4, 15, 16), the game's
own frame (5), the frame as the hook processed it, once (9), or the game's own frame on the left and the processed
one on the right (11).

Cases 11 and 13 send real key presses only while the game's window is the foreground window. Use --no-hotkeys
to skip them. Cases 6, 7a, 7c, 9, 12 and 18 are skipped where the machine cannot run them.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_shared_dump  # noqa: E402
from test_hook import HOOK_DLL, LOADER, VDCLI, inspect_pe, verify_dump, wait_for_fakegame_exit  # noqa: E402
from test_image import game_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "native"
IMAGE = game_image()
ADDON = NATIVE / "volta-dlss5.addon64"
CAPTURE = NATIVE / "volta-test-capture.addon64"
MARKER_FX = NATIVE / "VoltaDLSS5.fx"        # as build_native.py ships it
FAKEGAME12 = NATIVE / "fakegame12.exe"
FAKEGAME11 = NATIVE / "fakegame11.exe"
ORIGINAL_GAME11 = NATIVE / "fakegame.exe"
RESHADE = ROOT / "tools" / "reshade-sdk" / "bin" / "ReShade64.dll"

# Two effects whose work on a frame can be told exactly: every channel inverted, and red and blue exchanged.
EFFECT_FX = """
texture BackBufferTex : COLOR;
sampler BackBuffer { Texture = BackBufferTex; };
void VS(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{
    uv.x = (id == 2) ? 2.0 : 0.0;
    uv.y = (id == 1) ? 2.0 : 0.0;
    pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
float4 PS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    return float4(%s, 1.0);
}
technique %s { pass { VertexShader = VS; PixelShader = PS; } }
"""
EFFECTS = {"VoltaTestInvert": "1.0 - tex2D(BackBuffer, uv).rgb", "VoltaTestSwap": "tex2D(BackBuffer, uv).bgr"}
INVERT = ("VoltaTestInvert",)


def inverted(words: np.ndarray) -> np.ndarray:
    return words ^ np.uint32(0x00FFFFFF)


def swapped(words: np.ndarray) -> np.ndarray:
    return (words & np.uint32(0xFF00FF00)) | ((words & np.uint32(0xFF)) << np.uint32(16)) | ((words >> np.uint32(16)) & np.uint32(0xFF))

TEARDOWN_LINE = "teardown: the device was released with 0 reference(s) left"


@dataclass
class Run:
    folder: Path
    dump: Path
    code: int
    output: str
    log: str
    api: str
    ok: bool = True

    def fail(self, message: str) -> None:
        print(f"  FAIL  {message}")
        self.ok = False

    def passed(self, message: str) -> None:
        print(f"  ok    {message}")

    def check(self, condition: bool, good: str, bad: str) -> bool:
        if condition:
            self.passed(good)
        else:
            self.fail(bad)
        return condition

    def expect(self, *tokens: str) -> None:
        for token in tokens:
            if token not in self.log:
                self.fail(f"expected in ReShade.log, but missing: {token!r}")

    def absent(self, *tokens: str) -> None:
        for token in tokens:
            if token in self.log:
                self.fail(f"must not be in ReShade.log: {token!r}")

    def expect_processing(self) -> None:
        self.expect("engine ready", f"attached to {self.api} swap chain", "auto diagnostic dump written")


def check_pe_hygiene() -> bool:
    print("=== Case 0: PE hygiene check (volta-dlss5.addon64) ===")
    imports, exports = inspect_pe(ADDON)
    print(f"  imports ({len(imports)}): {', '.join(imports)}")
    print(f"  exports ({len(exports)}): {', '.join(exports)}")
    forbidden = ("d3d11", "d3d12", "dxgi", "nvcuda", "libc++", "libunwind", "libwinpthread", "reshade")
    bad = [imp for imp in imports if any(tok in imp.lower() for tok in forbidden)]
    ok = True
    if bad:
        print(f"  FAIL  forbidden static imports found: {bad}")
        ok = False
    expected = {"AddonInit", "AddonUninit", "NAME", "DESCRIPTION", "VoltaSubmitMotionD3D12", "VoltaSubmitMotionDepthD3D12",
                "VoltaBeginUpscaleD3D12", "VoltaEndUpscaleD3D12", "VoltaFrameGenerationD3D12"}
    if set(exports) != expected:
        print(f"  FAIL  expected exports {sorted(expected)}, got {sorted(exports)}")
        ok = False
    if ok:
        print("  ok    imports and exports as expected")
    return ok


def stage_game(name: str, pack: Path | None, settings: dict[str, object], *, stage: Path, program: Path, reshade: Path,
               effects: tuple[str, ...] = (), capture: tuple[float, ...] = (),
               overlay: bool = False, language: str = "en", reshade_language: str = "", focus: str = "Volta DLSS 5",
               extra: tuple[str, ...] = (), place: str = "config", addon: bool = True,
               effects_off: float | None = None, capture_frame: int = 0) -> tuple[Path, Path]:
    """A game folder with ReShade, the add-on(s) and their configuration; returns it and the dump directory.

    effects: the techniques that are switched on, in the order ReShade renders them - of EFFECTS, and VoltaDLSS5,
    the place of the pass. With any of them, all the effect files are there, the others switched off.
    effects_off: seconds after which ReShade's effects are switched off as a whole.
    place: where the add-on finds the pack. "config": PackPath in ReShade.ini; "beside": next to the add-on;
    "shared": %LOCALAPPDATA%\\Volta-DLSS5, which run_game points into the folder; "later": nowhere yet."""
    folder = stage / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(program, folder / program.name)
    shutil.copy2(reshade, folder / "dxgi.dll")
    if addon:
        shutil.copy2(ADDON, folder / ADDON.name)
    dump = folder / "dump"
    general = ["[GENERAL]", "EffectSearchPaths=.\\shaders", "TextureSearchPaths=.\\shaders", "PresetPath=.\\preset.ini", "NoReloadOnInit=0"]
    (folder / "shaders").mkdir()
    if effects:
        for technique, colour in EFFECTS.items():
            (folder / "shaders" / f"{technique}.fx").write_text(EFFECT_FX % (colour, technique))
        shutil.copy2(MARKER_FX, folder / "shaders" / MARKER_FX.name)
        order = ",".join(f"{technique}@{technique}.fx" for technique in effects)
        (folder / "preset.ini").write_text(f"Techniques={order}\nTechniqueSorting={order}\n")
    else:
        (folder / "preset.ini").write_text("Techniques=\n")
    volta: dict[str, object] = {"DumpDir": dump, "DumpFrame": 5, "Temporal": 0, "FixedNoise": 1}
    if pack is None or place == "config":
        volta["PackPath"] = pack if pack else folder / "missing.pack"
    elif place != "later":
        target = folder / "vdlss_small.pack" if place == "beside" else folder / "local" / "Volta-DLSS5" / "vdlss_small.pack"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(pack, target)       # the pack is large
        except OSError:
            shutil.copy2(pack, target)
    if language:
        volta["Language"] = language
    volta.update(settings)
    lines = [*general, "", "[OVERLAY]", "TutorialProgress=4", *([f"Language={reshade_language}"] if reshade_language else []), "",
             "[VOLTA-DLSS5]", *(f"{key}={value}" for key, value in volta.items()), ""]
    if capture or capture_frame or overlay or effects_off is not None:
        shutil.copy2(CAPTURE, folder / CAPTURE.name)
        (folder / "capture").mkdir()
        lines += ["[VOLTA-TEST]", f"Dir={folder / 'capture'}", f"Frame={capture_frame}", f"Times={','.join(str(t) for t in capture)}", f"Overlay={int(overlay)}",
                  f"Focus={focus}", *([f"EffectsOff={effects_off}"] if effects_off is not None else []), ""]
    (folder / "ReShade.ini").write_text("\n".join([*lines, *extra, ""]))
    return folder, dump


def foreground_program() -> str:
    """The path of the program that owns the foreground window ("" if it cannot be told)."""
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    process_id = ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(process_id))
    handle = kernel32.OpenProcess(0x1000, False, process_id.value)       # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    name, size = ctypes.create_unicode_buffer(1024), ctypes.c_ulong(1024)
    found = kernel32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size))
    kernel32.CloseHandle(handle)
    return name.value if found else ""


def show(output: str, log: str) -> None:
    for line in output.splitlines():
        if line.strip():
            print(f"  game:   {line.strip()}")
    for line in log.splitlines():
        if "[Volta DLSS 5]" in line or "| ERROR |" in line or "| WARN  |" in line or ("add-on" in line.lower() and "Searching" not in line):
            print(f"  log:    {line.split('|', 2)[-1].strip()}")


def run_case(name: str, pack: Path | None, settings: dict[str, object], game_args: list[str], *, program: Path, launcher: list[str] | None = None,
             midway: tuple[float, object] | None = None, **staging) -> Run:
    """midway: (seconds, function of the folder) - something done to the game folder while the game runs."""
    folder, dump = stage_game(name, pack, settings, program=program, **staging)
    # the place shared between games is looked up below %LOCALAPPDATA%: keep the user's own out of the test
    environment = {**os.environ, "LOCALAPPDATA": str(folder / "local")} if pack is None or staging.get("place") in ("shared", "later") else None
    if launcher is None:
        process = subprocess.Popen([str(folder / program.name), *game_args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   cwd=folder, env=environment)
        try:
            if midway:
                time.sleep(midway[0])
                midway[1](folder)
            output, _ = process.communicate(timeout=120)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        code = process.returncode
    else:       # dlss5.exe starts the game and returns; the game's own output is not seen
        wait_for_fakegame_exit(5.0, folder / program.name)
        res = subprocess.run([*launcher, "--launch", str(folder / program.name), "--", *game_args], capture_output=True, text=True, timeout=60,
                             cwd=folder)
        code, output = res.returncode, "\n".join(f"(dlss5.exe) {line}" for line in (res.stdout + res.stderr).splitlines())
        wait_for_fakegame_exit(30.0, folder / program.name)
    log_file = folder / "ReShade.log"
    api = "D3D12" if program == FAKEGAME12 else "D3D11"
    run = Run(folder, dump, code, output, log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else "", api)
    show(run.output, run.log)
    if code != 0:
        run.fail(f"exit code {code}")
    if staging.get("addon", True):
        run.expect('Registered add-on "Volta DLSS 5"')
    run.absent("Add-ons are still loaded")
    if "--teardown" in game_args and launcher is None:
        if TEARDOWN_LINE not in output:
            run.fail("the game did not get to release its device")
        run.expect('Unregistered add-on "Volta DLSS 5"')
    return run


def verify_processing(run: Run, pack: Path, ww: int, wh: int, *, transfer: int = check_shared_dump.SDR, white: float | None = None) -> None:
    run.expect_processing()
    if not verify_dump(run.dump, pack, ww, wh, transfer=transfer, white=white):
        run.ok = False


def dump_words(dump: Path, name: str) -> np.ndarray:
    w, h, pitch, fmt = [int(v) for v in (dump / "meta.txt").read_text().split()][:4]
    return check_shared_dump.read_rows(dump / name, w, h, pitch, 8 if fmt == 3 else 4)


def verify_game_input(run: Run) -> None:
    """Check the whole HDR surface, including alpha, independently of the bridge's own dump."""
    if not run.ok:
        return
    original = run.folder / "original"
    if not all((original / file).is_file() for file in ("meta.txt", "source.raw")):
        run.fail("the game did not write its original HDR frame")
        return
    same = np.array_equal(dump_words(original, "source.raw"), dump_words(run.dump, "source.raw"))
    run.check(same, "the add-on received the game's HDR pixels bit for bit", "the captured HDR input differs from the game's raw frame")


def captured(run: Run, index: int | str = 0) -> np.ndarray | None:
    """The words of a frame as ReShade presented it, [h][w]. index: its number among the timed captures, or "toggle"."""
    base = run.folder / "capture" / f"capture_{index}"
    if not base.with_suffix(".raw").is_file() or not base.with_suffix(".txt").is_file():
        run.fail(f"the presented frame was not captured ({base.name})")
        return None
    w, h = [int(v) for v in base.with_suffix(".txt").read_text().split()]
    return np.frombuffer(base.with_suffix(".raw").read_bytes(), dtype=np.uint32).reshape(h, w)


def rgb8(words: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(words).view(np.uint8).reshape(*words.shape, 4)[..., :3].astype(np.int32)


def compare_frames(run: Run, shown: np.ndarray | None, expected: np.ndarray, what: str, least: float = 100.0) -> None:
    """8-bit colour channels of two frames, which must be identical - or, with `least`, in that share of the pixels."""
    if shown is None:
        return
    if shown.shape != expected.shape:
        run.fail(f"{what}: {shown.shape[1]}x{shown.shape[0]} against {expected.shape[1]}x{expected.shape[0]}")
        return
    difference = np.abs(rgb8(shown) - rgb8(expected))
    if least < 100.0:
        pixels = float((difference.max(axis=-1) == 0).mean()) * 100
        run.check(pixels >= least, f"{what}: {pixels:.3f}% of the pixels identical ({shown.shape[1]}x{shown.shape[0]})",
                  f"{what}: only {pixels:.3f}% of the pixels identical")
        return
    same = float((difference == 0).mean()) * 100
    run.check(int(difference.max()) == 0, f"{what}: identical ({shown.shape[1]}x{shown.shape[0]}, every channel of every pixel)",
              f"{what}: only {same:.4f}% identical, largest difference {int(difference.max())}/255")


def verify_reused_frame(run: Run) -> None:
    """A dumped frame on which the network did not run: the delta of the frame before, applied to this picture."""
    run.expect_processing()
    folder = run.dump
    if not (folder / "meta.txt").is_file():
        run.fail(f"no dump written to {folder}")
        return
    w, h, pitch, fmt, ww, wh = [int(v) for v in (folder / "meta.txt").read_text().split()][:6]
    source, top, _ = check_shared_dump.decode(check_shared_dump.read_rows(folder / "source.raw", w, h, pitch), fmt)
    result, _, _ = check_shared_dump.decode(check_shared_dump.read_rows(folder / "result.raw", w, h, pitch), fmt)
    work = np.frombuffer((folder / "work.bgra").read_bytes(), dtype=np.uint8).reshape(wh, ww, 4)[..., [2, 1, 0]].astype(np.int32)
    packed = np.frombuffer((folder / "delta.r10").read_bytes(), dtype=np.uint32).reshape(wh, ww)
    delta = (np.stack((packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023), axis=-1).astype(np.float32) - 512.0) / 511.0
    print(f"  back buffer {w}x{h} {check_shared_dump.FORMAT_NAMES[fmt]}, processing {ww}x{wh}")
    exact = np.clip(source.astype(np.float32) / top + check_shared_dump.upsample_bilinear(delta, h, w), 0.0, 1.0) * top
    error = float(np.abs(exact - result).max())
    run.check(error <= 0.51, f"result vs this frame + the upsampled delta: max {error:.3f}/{top} (rounding bound 0.5)",
              f"result vs this frame + the upsampled delta: max {error:.3f}/{top}")
    stale = float(np.abs(check_shared_dump.area_average(source, wh, ww) * (255.0 / top) - work).max())
    run.check(stale > 2.0, f"the network input is not this frame but an earlier one (differs by up to {stale:.1f}/255): the delta was reused",
              f"the network input matches this frame (max {stale:.3f}/255): the network ran although the delta should have been reused")
    run.check(float(np.abs(result - source).max()) > 0, "the reused delta changed the frame", "the result equals the source")


def conclude(run: Run) -> bool:
    return run.ok


def read_delta(path: Path) -> np.ndarray:
    """Signed channel values, in steps of 1/511."""
    return check_shared_dump.decode(np.fromfile(path, dtype=np.uint32), 2)[0] - 512


def read_bgra(path: Path) -> np.ndarray:
    return check_shared_dump.decode(np.fromfile(path, dtype=np.uint32), 0)[0] / 255.0


def verify_half_edit(run: Run, reference: Path) -> None:
    """Half a change in stops is the geometric mean of the two linear intensities."""
    original = read_bgra(run.dump / "work.bgra")
    unedited = original + read_delta(reference) / 511.0
    actual = read_delta(run.dump / "delta.r10")
    # Stay clear of the black floor. The reference has already been rounded once to R10.
    valid = (original > 0.02) & (unedited > 0.02)
    if not run.check(bool(valid.any()), f"{int(valid.sum())} channels above black", "no usable channels for the edit test"):
        return
    src, dst = original[valid], unedited[valid]
    light = check_shared_dump.srgb_decode(src)

    def midpoint(bound: float) -> np.ndarray:
        target = check_shared_dump.srgb_decode(np.clip(dst + bound / 511.0, 0.0, 1.0))
        return (check_shared_dump.srgb_encode(np.sqrt(light * target)) - src) * 511.0

    error = np.maximum(midpoint(-0.5) - actual[valid], actual[valid] - midpoint(0.5))
    run.check(float(error.max()) <= 0.51, "half edit matches the geometric mean within R10 rounding",
              f"half edit exceeds the predicted interval by up to {error.max():.3f} R10 steps")


def verify_two_passes(run: Run, pack: Path, extra: float, intensity: float) -> None:
    """Replay the two inferences separately through the ordinary single-pass command-line path."""
    work = run.dump / "work.bgra"
    first, second = run.dump / "pass1.bgra", run.dump / "pass2.r10"
    ww, wh = (run.dump / "meta.txt").read_text().split()[4:6]
    for src, dst, mode in ((work, first, "1"), (first, second, "0")):
        res = subprocess.run([str(VDCLI), str(pack), ww, wh, str(src), str(dst), "0", mode, "1"],
                             capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            run.fail(f"vdcli failed for {dst.name}: {res.stdout + res.stderr}")
            return
    # Only the last change is amplified. The overall blend applies once, against the untouched input.
    final = np.clip(read_bgra(first) + (1.0 + extra) * read_delta(second) / 511.0, 0.0, 1.0)
    expected = (final - read_bgra(work)) * intensity * 511.0
    error = np.abs(expected - read_delta(run.dump / "delta.r10"))
    bound = 0.5 * (1.0 + extra) * intensity + 0.51  # rounding the vdcli delta, then rounding the final delta
    run.check(float(error.max()) <= bound, f"two vdcli passes + {extra:g} of the last change: max {error.max():.3f} R10 steps",
              f"two-pass error {error.max():.3f} R10 steps exceeds the rounding bound of {bound:.3f}")


def look_cases(pack: Path, run_game) -> list[tuple[str, bool | None]]:
    results = []
    game = [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "3", "--format", "bgra8",
            "--window", "1280x720", "--fps", "60", "--teardown"]

    def test(case: str, label: str, **settings) -> Run:
        print(f"\n=== Case {case}: {label} ===")
        args = [*game, "--speed", "1200" if settings.get("Reuse") else "0"]
        run = run_game(f"case{case}", pack, {"Width": 640, "Height": 360, **settings}, args)
        run.expect_processing()
        if not (run.dump / "meta.txt").is_file():
            run.fail("no frame dump")
        elif settings.get("Reuse"):
            verify_reused_frame(run)
        elif not settings:
            run.ok &= verify_dump(run.dump, pack, 640, 360)
        elif settings.get("EditStrength") != 0:
            run.ok &= check_shared_dump.check(run.dump)
        return run

    stock = test("19a", "existing configuration, default single pass")
    results.append(("Case 19a", stock.ok))

    off = test("19b", "zero edit strength even with two passes and maximum extra change", EditStrength=0, Passes=2, DeltaPasses=3)
    if off.ok:
        same = np.array_equal(dump_words(off.dump, "source.raw"), dump_words(off.dump, "result.raw"))
        off.check(same and not read_delta(off.dump / "delta.r10").any(),
                  "zero edit gives a neutral delta and a bit-exact frame", "zero edit changed the frame or left a nonzero delta")
    results.append(("Case 19b", off.ok))

    half = test("19c", "half the edit in stops", EditStrength=0.5)
    if half.ok and stock.ok:
        compare_frames(half, dump_words(half.dump, "source.raw"), dump_words(stock.dump, "source.raw"), "same still picture")
        verify_half_edit(half, stock.dump / "reference.r10")
    results.append(("Case 19c", half.ok and stock.ok))

    # A saved skin override must be ignored while following pass 1. Change just that flag in the next run.
    two = dict(Passes=2, DeltaPasses=0.5, Intensity=0.75, Pass2Skin=0, Pass2Customized=1)
    follow = test("19d", "follow pass 1 with a saved override", Pass2FollowPass1=1, **two)
    if follow.ok:
        verify_two_passes(follow, pack, two["DeltaPasses"], two["Intensity"])
    results.append(("Case 19d", follow.ok))

    custom = test("19e", "independent skin on pass 2", Pass2FollowPass1=0, **two)
    if custom.ok and follow.ok:
        compare_frames(custom, dump_words(custom.dump, "source.raw"), dump_words(follow.dump, "source.raw"), "same still picture")
        changed = int(np.count_nonzero(read_delta(custom.dump / "delta.r10") - read_delta(follow.dump / "delta.r10")))
        custom.check(changed > 0, f"independent skin changed {changed} channels", "pass 2 ignored the independent skin setting")
    results.append(("Case 19e", custom.ok and follow.ok))

    reuse = test("19f", "four passes with independent settings, reusing the final delta on a moving frame",
                 Passes=4, Skin=80, EditStrength=1.25, DeltaPasses=0.5, Reuse=1, DumpFrame=5,
                 Pass2FollowPass1=0, Pass2Style=2, Pass2Tone=0.6, Pass2Structure=0.8, Pass2Skin=30,
                 Pass3FollowPass1=1, Pass4FollowPass1=0, Pass4Style=1, Pass4Skin=60)
    results.append(("Case 19f", reuse.ok))

    for case, label, fmt, transfer in (("19g", "scRGB", "rgba16f", check_shared_dump.SCRGB),
                                        ("19h", "HDR10", "rgb10", check_shared_dump.PQ)):
        print(f"\n=== Case {case}: {label} split view with custom passes and history ===")
        settings = dict(Width=640, Height=360, Temporal=1, View=2, Passes=2, Skin=75, EditStrength=0.8,
                        DeltaPasses=1, Pass2FollowPass1=0, Pass2Style=1, Pass2Skin=25, HdrWhite=300)
        hdr = [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "3", "--format", fmt,
               "--window", "1280x720", "--fps", "60", "--paper-white", "300", "--teardown"]
        if transfer == check_shared_dump.PQ:
            hdr.append("--hdr")
        run = run_game("case" + case, pack, settings, hdr)
        if transfer == check_shared_dump.PQ and "does not take the HDR10 colour space" in run.output:
            print("  SKIP  this display setup does not accept an HDR10 swap chain")
            results.append(("Case " + case, None))
            continue
        run.expect_processing()
        if (run.dump / "meta.txt").is_file():
            meta = [int(v) for v in (run.dump / "meta.txt").read_text().split()]
            run.check(meta[6:9] == [640, transfer, 300000], "split view and HDR settings", f"unexpected metadata {meta}")
            run.ok &= check_shared_dump.check(run.dump)
        else:
            run.fail("no HDR dump")
        results.append(("Case " + case, run.ok))
    return results


def screenshots(pack: Path, out: Path, run_game, *, look_only: bool = False) -> None:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    game = [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "7", "--format", "bgra8", "--window", "1920x1080"]
    shots = [("panel-en", {"Width": 1280, "Height": 720}, dict(overlay=True, language="", reshade_language="en-US"), game),
             ("panel-zh", {"Width": 1280, "Height": 720, "View": 2, "Reuse": 1}, dict(overlay=True, language="", reshade_language="zh-CN"), game),
             ("panel-no-pack", {}, dict(overlay=True, language="", reshade_language="zh-CN"), game),
             # the entry in ReShade's own list of add-ons, opened (ReShade remembers that in [ADDON] OverlayCollapsed)
             ("addons-tab", {"Width": 1280, "Height": 720}, dict(overlay=True, language="", reshade_language="en-US", focus="###addons",
                                                                 extra=("[ADDON]", f"OverlayCollapsed=Volta DLSS 5@{ADDON.name}")), game),
             ("stats", {"Width": 960, "Height": 540, "ShowStats": 1}, dict(language="en"), game),
             # the place of the pass: after the effects; at the technique VoltaDLSS5, which is off; and with it on
             ("panel-after", {"Width": 1280, "Height": 720, "Position": 1}, dict(overlay=True, language="", reshade_language="en-US", effects=INVERT),
              game),
             ("panel-custom-off", {"Width": 1280, "Height": 720, "Position": 2},
              dict(overlay=True, language="", reshade_language="zh-CN", effects=INVERT), game),
             ("panel-custom-on", {"Width": 1280, "Height": 720, "Position": 2},
              dict(overlay=True, language="", reshade_language="zh-CN", effects=("VoltaTestInvert", "VoltaDLSS5", "VoltaTestSwap")), game)]
    if ORIGINAL_GAME11.is_file():
        shots.append(("panel-d3d11", {}, dict(overlay=True, language="", reshade_language="zh-CN", program=ORIGINAL_GAME11),
                      [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "7", "--window", "1920x1080"]))
    if look_only:
        shots = []
    look = dict(Width=960, Height=540, Temporal=2, Passes=4, Skin=100, EditStrength=1.25, DeltaPasses=0.5,
                Pass2FollowPass1=0, Pass2Style=2, Pass2Tone=0.6, Pass2Structure=0.8, Pass2Skin=30,
                Pass4FollowPass1=0, Pass4Style=1, Pass4Tone=0.75, Pass4Structure=0.9, Pass4Skin=60)
    for locale in ("en-US", "zh-CN"):
        shots.append((f"panel-look-{locale[:2]}", look, dict(overlay=True, language="", reshade_language=locale), game))
    failed = []
    for name, settings, staging, args in shots:
        print(f"\n=== {name} ===")
        run = run_game(f"shot-{name}", None if name == "panel-no-pack" else pack, settings, args, capture=(5.5,), **staging)
        frame = captured(run)
        if not run.ok:
            failed.append(name)
        if frame is None:
            continue
        image = Image.frombuffer("RGBA", (frame.shape[1], frame.shape[0]), np.ascontiguousarray(frame).tobytes(), "raw", "BGRA", 0, 1).convert("RGB")
        image.save(out / f"{name}.png")
        height = image.height if name.startswith("panel-look-") else min(image.height, 900)
        image.crop((0, 0, min(image.width, 760), height)).save(out / f"{name}-crop.png")
        print(f"  wrote {out / (name + '.png')}")
    if failed:
        raise SystemExit(f"failed to capture: {', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Volta DLSS 5 ReShade add-on tests.")
    parser.add_argument("--api", type=int, choices=(11, 12), default=12, help="Direct3D version (default: 12)")
    parser.add_argument("--no-hotkeys", action="store_true", help="skip tests that send real keyboard input")
    parser.add_argument("--look-only", action="store_true", help="only run the NR appearance tests or take their English and Chinese screenshots")
    parser.add_argument("--screenshots", type=Path, metavar="DIR", help="save panel and statistics screenshots instead of running tests")
    parser.add_argument("--reshade", type=Path, default=RESHADE, metavar="DLL", help="path to ReShade64.dll with full add-on support")
    parser.add_argument("pack", nargs="?", type=Path, default=ROOT / "build" / "packs" / "vdlss_small.pack")
    args = parser.parse_args()
    pack = args.pack.resolve()
    program = FAKEGAME11 if args.api == 11 else FAKEGAME12
    stage = NATIVE / ("addon_test11" if args.api == 11 else "addon_test")
    run_game = partial(run_case, program=program, stage=stage, reshade=args.reshade)
    for needed in (ADDON, CAPTURE, MARKER_FX, program, args.reshade, IMAGE, pack):
        if not needed.is_file():
            raise SystemExit(f"missing {needed}")
    print(f"Direct3D {args.api} ({program.name}), working directory: {stage}")
    if args.screenshots:
        screenshots(pack, args.screenshots, run_game, look_only=args.look_only)
        return
    if args.look_only:
        return report(look_cases(pack, run_game))

    results: list[tuple[str, bool | None]] = [("Case 0", check_pe_hygiene())]
    game = [str(IMAGE), "1920", "1080", "--adapter", "nvidia"]
    still = [*game, "--seconds", "9", "--format", "bgra8", "--window", "1920x1080", "--speed", "0"]
    moving = [*game, "--seconds", "5", "--format", "rgba8", "--window", "1600x900", "--fps", "120", "--speed", "1200", "--teardown"]

    print("\n=== Case 1: rgb10, 960x540, split view; the game releases its device ===")
    run = run_game("case1", pack, {"Width": 960, "Height": 540, "View": 2}, [*game, "--seconds", "6", "--format", "rgb10", "--window", "1920x1080",
                                                                              "--teardown"], place="beside")
    verify_processing(run, pack, 960, 540)
    results.append(("Case 1", conclude(run)))

    print("\n=== Case 2a: rgba8, 640x360, network on every second frame: a frame it ran on ===")
    run = run_game("case2a", pack, {"Width": 640, "Height": 360, "Reuse": 1, "DumpFrame": 4}, moving, place="shared")
    verify_processing(run, pack, 640, 360)
    results.append(("Case 2a", conclude(run)))

    print("\n=== Case 2b: the same, a frame that applies the previous delta again ===")
    run = run_game("case2b", pack, {"Width": 640, "Height": 360, "Reuse": 1, "DumpFrame": 5}, moving)
    verify_reused_frame(run)
    results.append(("Case 2b", conclude(run)))

    print("\n=== Case 3: bgra8, 1280x720, still picture; the game exits without releasing anything ===")
    plain = run_game("case3", pack, {"Width": 1280, "Height": 720}, still, capture=(7.0,))
    verify_processing(plain, pack, 1280, 720)
    if plain.ok:
        compare_frames(plain, captured(plain), dump_words(plain.dump, "result.raw"), "the frame ReShade presents vs the processed frame")
    results.append(("Case 3", conclude(plain)))

    print("\n=== Case 4: the same with a ReShade effect (colour inversion) on ===")
    run = run_game("case4", pack, {"Width": 1280, "Height": 720}, [*still, "--teardown"], effects=INVERT, capture=(7.0,))
    run.expect("Successfully compiled", "DLSS 5 runs before the ReShade effects")
    verify_processing(run, pack, 1280, 720)
    if run.ok and plain.ok:
        compare_frames(run, dump_words(run.dump, "source.raw"), dump_words(plain.dump, "source.raw"),
                       "network input with the effect on vs without (the pass runs before the effects)")
        compare_frames(run, captured(run), inverted(dump_words(run.dump, "result.raw")),
                       "the frame ReShade presents vs the inverted processed frame (the effect sees the result)")
    results.append(("Case 4", conclude(run) and plain.ok))

    print("\n=== Case 5: no model pack ===")
    run = run_game("case5", None, {}, [*still, "--teardown"], capture=(7.0,))
    run.expect("model pack not found")
    run.absent("attached to D3D")
    run.check(not run.dump.exists(), "nothing was processed", "a dump was written without a pack")
    if plain.ok:
        compare_frames(run, captured(run), dump_words(plain.dump, "source.raw"), "the frame ReShade presents vs the game's own frame")
    results.append(("Case 5", conclude(run)))

    print("\n=== Case 6: the game renders on another GPU ===")
    run = run_game("case6", pack, {}, [str(IMAGE), "1920", "1080", "--adapter", "amd", "--seconds", "5", "--format", "bgra8", "--window", "1280x720",
                                       "--teardown"])
    if "rendering on" not in run.output:
        print("  SKIP  no second GPU to render on")
        results.append(("Case 6", None))
    else:
        run.expect("engine ready", "the game renders on another GPU than")
        run.absent("attached to D3D")
        run.check(not run.dump.exists(), "nothing was processed", "a dump was written")
        results.append(("Case 6", conclude(run)))

    print("\n=== Case 7a: HDR10 output ===")
    # The D3D11 host can dump a raw texture. Keep these pictures still so the two captures can be on different frames.
    hdr_input = ["--speed", "0", "--dump", "original", "--dump-frame", "0"] if args.api == 11 else []
    run = run_game("case7a", pack, {}, [*game, "--seconds", "5", "--format", "rgb10", "--window", "1280x720", "--hdr", "--teardown", *hdr_input])
    if "does not take the HDR10 colour space" in run.output:
        print("  SKIP  this display setup does not accept an HDR10 swap chain")
        results.append(("Case 7a", None))
    else:
        run.expect("HDR10 (PQ, BT.2020)")
        run.absent("is not supported")
        verify_processing(run, pack, 1280, 720, transfer=check_shared_dump.PQ, white=203.0)
        if hdr_input:
            verify_game_input(run)
        results.append(("Case 7a", conclude(run)))

    print("\n=== Case 7b: scRGB output, the white set to 300 nits ===")
    run = run_game("case7b", pack, {"Width": 960, "Height": 540, "HdrWhite": 300},
                   [*game, "--seconds", "5", "--format", "rgba16f", "--window", "1600x900", "--paper-white", "300", "--teardown", *hdr_input])
    run.expect("scRGB")
    verify_processing(run, pack, 960, 540, transfer=check_shared_dump.SCRGB, white=300.0)
    if hdr_input:
        verify_game_input(run)
    results.append(("Case 7b", conclude(run)))

    print("\n=== Case 7c: the game switches HDR10 on while it runs ===")
    run = run_game("case7c", pack, {"DumpFrame": 300},
                   [*game, "--seconds", "9", "--format", "rgb10", "--window", "1280x720", "--hdr", "--hdr-late", "3", "--fps", "60", "--teardown"])
    if "does not take the HDR10 colour space" in run.output:
        print("  SKIP  this display setup does not accept an HDR10 swap chain")
        results.append(("Case 7c", None))
    else:
        run.expect("processing at 1280x720, SDR", "processing at 1280x720, HDR10 (PQ, BT.2020)")
        verify_processing(run, pack, 1280, 720, transfer=check_shared_dump.PQ, white=203.0)
        results.append(("Case 7c", conclude(run)))

    print("\n=== Case 8: the game changes its resolution (1920x1080 -> 1280x720) ===")
    run = run_game("case8", pack, {"MaxHeight": 540, "DumpFrame": 300},
                   [*game, "--seconds", "9", "--format", "bgra8", "--window", "1920x1080", "--speed", "0", "--fps", "60", "--resize", "1280x720@3",
                    "--teardown"], capture=(7.5,))
    run.expect("back buffer 1920x1080", "back buffer 1280x720")
    if "resized to 1280x720" not in run.output:
        run.fail("the game did not resize")
    verify_processing(run, pack, 960, 540)
    if run.ok:
        result = dump_words(run.dump, "result.raw")
        run.check(result.shape == (720, 1280), "the dumped frame is from after the change (1280x720)", f"the dumped frame is {result.shape[1]}x{result.shape[0]}")
        compare_frames(run, captured(run), result, "the frame ReShade presents vs the processed frame")
    results.append(("Case 8", conclude(run)))

    print("\n=== Case 9: voltanr_hook.dll (dlss5.exe) processes the same game ===")
    if args.api == 11:
        print("  N/A   voltanr_hook.dll only processes Direct3D 12 games")
    elif not LOADER.is_file() or not HOOK_DLL.is_file():
        print("  SKIP  dlss5.exe / voltanr_hook.dll are not built")
        results.append(("Case 9", None))
    else:
        hook_dump = stage / "case9-hook"
        hook_log = stage / "case9-hook.log"
        if hook_dump.exists():
            shutil.rmtree(hook_dump)
        hook_log.unlink(missing_ok=True)
        launcher = [str(LOADER), "--pack", str(pack), "--log", str(hook_log), "--dump", str(hook_dump), "--dump-frame", "5", "--size", "1280x720",
                    "--temporal", "off", "--fixed-noise", "--timeout", "15", "--mode", "hook"]
        run = run_game("case9", pack, {"Width": 1280, "Height": 720}, still, launcher=launcher, capture=(7.0,))
        hook_text = hook_log.read_text(encoding="utf-8", errors="replace") if hook_log.is_file() else ""
        for line in hook_text.splitlines():
            if any(k in line for k in ("engine ready", "attached to D3D12", "auto diagnostic", "failed", "FAILED")):
                print(f"  hook:   {line}")
        run.expect("standing by: voltanr_hook.dll (dlss5.exe) is in charge of this game")
        run.absent("attached to D3D12 swap chain")
        run.check(not run.dump.exists(), "the add-on processed nothing", "the add-on wrote a dump although the hook is at work")
        if not verify_dump(hook_dump, pack, 1280, 720):
            run.fail("the hook did not process the game")
        elif plain.ok:
            compare_frames(run, dump_words(hook_dump, "source.raw"), dump_words(plain.dump, "source.raw"),
                           "what the hook was given vs the game's own frame (nothing was applied before it)")
            # the hook works on the swap chain the game holds, which is ReShade's: its pass comes before ReShade's
            compare_frames(run, captured(run), dump_words(hook_dump, "result.raw"),
                           "the frame ReShade presents vs the hook's processed frame (processed once, not twice)")
        results.append(("Case 9", conclude(run)))

    print("\n=== Case 10: the model pack is put in place while the game runs ===")

    def deliver(folder: Path) -> None:
        try:
            os.link(pack, folder / "vdlss_small.pack")
        except OSError:
            shutil.copy2(pack, folder / "vdlss_small.pack")
        print("  test:   the pack was put next to the add-on")

    run = run_game("case10", pack, {"Width": 1280, "Height": 720}, [*still, "--teardown"], place="later", midway=(3.0, deliver))
    run.expect("model pack not found")
    verify_processing(run, pack, 1280, 720)
    results.append(("Case 10", conclude(run)))

    pressed: list[bool] = []

    def press_split_key(folder: Path) -> None:
        # the keys go to whatever has the keyboard: only when that is the game
        owner = foreground_program()
        if not owner or Path(owner).resolve() != (folder / program.name).resolve():
            print(f"  test:   no key was pressed: the foreground window belongs to {owner or 'an unknown program'}")
            return
        user32 = ctypes.windll.user32
        keys = (0x11, 0x12, 0x7A)       # Ctrl, Alt, F11
        for key in keys:
            user32.keybd_event(key, 0, 0, 0)
        time.sleep(0.15)
        for key in reversed(keys):
            user32.keybd_event(key, 0, 2, 0)
        pressed.append(True)
        print("  test:   Ctrl+Alt+F11 was pressed")

    def split_view(number: int, overlay: bool) -> bool | None:
        if args.no_hotkeys:
            print("  SKIP  --no-hotkeys")
            return None
        pressed.clear()
        foreground = ["--foreground"] if args.api == 11 else []
        run = run_game(f"case{number}", pack, {"Width": 1280, "Height": 720}, [*still, "--teardown", *foreground], capture=(7.0,),
                       overlay=overlay, midway=(3.0, press_split_key))
        if not run.ok:
            return False
        if not pressed:
            print("  SKIP  the game's window did not have the keyboard")
            return None
        verify_processing(run, pack, 1280, 720)
        shown = captured(run)
        if run.ok and plain.ok and shown is not None:
            middle = shown.shape[1] // 2
            # When open, the overlay covers the left of the picture and its pointer may be anywhere.
            left = slice(middle - 200 if overlay else 0, middle - 2)
            least = 99.9 if overlay else 100.0
            compare_frames(run, shown[:, left], dump_words(plain.dump, "source.raw")[:, left],
                           "left of the middle vs the game's own frame", least=least)
            compare_frames(run, shown[:, middle:], dump_words(plain.dump, "result.raw")[:, middle:], "right half vs the processed frame", least=least)
            if not overlay:
                run.check(bool((rgb8(shown[:, middle - 2:middle]) == 255).all()), "the white line between the halves is there", "no white line between the halves")
        saved = (run.folder / "ReShade.ini").read_text(encoding="utf-8", errors="replace")
        run.check("View=2" in saved, "the split view was written to ReShade.ini", "ReShade.ini does not have View=2")
        return run.ok and plain.ok

    print("\n=== Case 11: Ctrl+Alt+F11 while the game runs ===")
    results.append(("Case 11", split_view(11, overlay=False)))

    print("\n=== Case 12: the original Direct3D 11 game (fakegame.exe) ===")
    if not ORIGINAL_GAME11.is_file():
        print(f"  SKIP  {ORIGINAL_GAME11} is not built")
        results.append(("Case 12", None))
    else:
        game11 = [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "8", "--window", "1920x1080", "--speed", "0"]
        bare = run_game("case12-bare", pack, {}, game11, capture=(5.0,), program=ORIGINAL_GAME11, addon=False)
        run = run_game("case12", pack, {"Width": 1280, "Height": 720}, game11, capture=(5.0,), program=ORIGINAL_GAME11)
        verify_processing(run, pack, 1280, 720)
        if run.ok and bare.ok:
            compare_frames(run, captured(bare), dump_words(run.dump, "source.raw"), "the unmodified Direct3D 11 frame vs the network input")
            compare_frames(run, captured(run), dump_words(run.dump, "result.raw"), "the presented Direct3D 11 frame vs the processed frame")
        results.append(("Case 12", conclude(run) and bare.ok))

    print("\n=== Case 13: Ctrl+Alt+F11 while ReShade's overlay is open ===")
    results.append(("Case 13", split_view(13, overlay=True)))

    # The pass among the effects. ReShade compiles its effects while the first frames are presented; the frame that
    # is dumped comes seconds later.
    paced = [*still, "--fps", "60", "--teardown"]
    game_frame = dump_words(plain.dump, "source.raw") if plain.ok else None

    print("\n=== Case 14: the pass after the ReShade effects ===")
    run = run_game("case14", pack, {"Width": 1280, "Height": 720, "Position": 1, "DumpFrame": 240}, paced, effects=INVERT, capture=(7.0,))
    run.expect("Successfully compiled", "DLSS 5 runs after the ReShade effects")
    verify_processing(run, pack, 1280, 720)
    if run.ok and game_frame is not None:
        compare_frames(run, dump_words(run.dump, "source.raw"), inverted(game_frame),
                       "network input vs the game's frame inverted (the pass is given the picture with the effect in it)")
        compare_frames(run, captured(run), dump_words(run.dump, "result.raw"),
                       "the frame ReShade presents vs the processed frame (nothing is applied after the pass)")
    results.append(("Case 14", conclude(run) and plain.ok))

    print("\n=== Case 15: the pass at the technique VoltaDLSS5, between two effects ===")
    run = run_game("case15", pack, {"Width": 1280, "Height": 720, "Position": 2, "DumpFrame": 240}, paced,
                   effects=("VoltaTestInvert", "VoltaDLSS5", "VoltaTestSwap"), capture=(7.0,))
    run.expect("Successfully compiled", "DLSS 5 runs at the place of the technique VoltaDLSS5")
    verify_processing(run, pack, 1280, 720)
    if run.ok and game_frame is not None:
        compare_frames(run, dump_words(run.dump, "source.raw"), inverted(game_frame),
                       "network input vs the game's frame inverted (the first effect comes before the pass)")
        compare_frames(run, captured(run), swapped(dump_words(run.dump, "result.raw")),
                       "the frame ReShade presents vs the processed frame with red and blue exchanged (the second effect sees the result)")
    results.append(("Case 15", conclude(run) and plain.ok))

    print("\n=== Case 16: the pass at the technique VoltaDLSS5, which is switched off ===")
    run = run_game("case16", pack, {"Width": 1280, "Height": 720, "Position": 2, "DumpFrame": 240}, paced, effects=INVERT, capture=(7.0,))
    run.expect("Successfully compiled", "DLSS 5 runs before the ReShade effects: the technique VoltaDLSS5 is not rendered")
    run.absent("DLSS 5 runs at the place of the technique VoltaDLSS5")
    verify_processing(run, pack, 1280, 720)
    if run.ok and game_frame is not None:
        compare_frames(run, dump_words(run.dump, "source.raw"), game_frame, "network input vs the game's own frame (the pass runs before the effects)")
        compare_frames(run, captured(run), inverted(dump_words(run.dump, "result.raw")),
                       "the frame ReShade presents vs the inverted processed frame (the effect sees the result)")
    results.append(("Case 16", conclude(run) and plain.ok))

    print("\n=== Case 17: the pass after the effects, which are switched off while the game runs ===")
    # Leave time for ReShade's startup banner to disappear before comparing every pixel.
    run = run_game("case17", pack, {"Width": 1280, "Height": 720, "Position": 1, "DumpFrame": 150}, paced, effects=INVERT, capture=(5.5, 7.5),
                   effects_off=6.5)
    run.expect("Successfully compiled", "DLSS 5 runs after the ReShade effects", "the effects were switched off",
               "DLSS 5 ran at the end of a frame", "DLSS 5 runs on the game's frame as it is")
    verify_processing(run, pack, 1280, 720)
    if run.ok and plain.ok:
        compare_frames(run, dump_words(run.dump, "source.raw"), inverted(game_frame), "network input while the effects are on vs the game's frame inverted")
        compare_frames(run, captured(run, 0), dump_words(run.dump, "result.raw"), "the frame ReShade presents while the effects are on vs the processed frame")
        processed = dump_words(plain.dump, "result.raw")
        compare_frames(run, captured(run, "toggle"), processed,
                       "the first frame without effects vs the game's frame processed (it waited for the effects and was processed at its end)")
        compare_frames(run, captured(run, 1), processed, "a later frame vs the game's frame processed")
    results.append(("Case 17", conclude(run) and plain.ok))

    print("\n=== Case 18: the pass after the ReShade effects, HDR10 output ===")
    hdr_game = [*game, "--seconds", "12", "--format", "rgb10", "--window", "1280x720", "--hdr", "--speed", "0", "--fps", "60", "--teardown"]
    bare = run_game("case18-plain", pack, {"DumpFrame": 240}, hdr_game)
    if "does not take the HDR10 colour space" in bare.output:
        print("  SKIP  this display setup does not accept an HDR10 swap chain")
        results.append(("Case 18", None))
    else:
        verify_processing(bare, pack, 1280, 720, transfer=check_shared_dump.PQ, white=203.0)
        run = run_game("case18", pack, {"Position": 1, "DumpFrame": 240}, hdr_game, effects=INVERT)
        run.expect("Successfully compiled", "HDR10 (PQ, BT.2020)", "DLSS 5 runs after the ReShade effects")
        verify_processing(run, pack, 1280, 720, transfer=check_shared_dump.PQ, white=203.0)
        if run.ok and bare.ok:
            colour = np.uint32(0x3FFFFFFF)      # the three 10-bit channels
            same = float(((dump_words(run.dump, "source.raw") & colour) == ((dump_words(bare.dump, "source.raw") ^ colour) & colour)).mean()) * 100
            run.check(same == 100.0, "network input vs the game's HDR10 frame inverted: identical (every channel of every pixel)",
                      f"network input vs the game's HDR10 frame inverted: only {same:.4f}% of the pixels identical")
        results.append(("Case 18", conclude(run) and bare.ok))

    report(results + look_cases(pack, run_game))


def report(results: list[tuple[str, bool | None]]) -> None:
    print()
    for name, ok in results:
        print(f"  {name:8s} {'passed' if ok else 'SKIPPED' if ok is None else 'FAILED'}")
    failures = sum(1 for _, ok in results if ok is False)
    skipped = sum(1 for _, ok in results if ok is None)
    print("\naddon test:", ("ALL CASES PASSED" if failures == 0 else f"{failures} CASE(S) FAILED") + (f", {skipped} skipped" if skipped else ""))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
