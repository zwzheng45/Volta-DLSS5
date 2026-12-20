"""End-to-end verification of the ReShade add-on (volta-dlss5.addon64) against the plain D3D12 stand-in game
(fakegame12.exe without --inline), with ReShade loaded as dxgi.dll next to it.

    python test_addon.py [--reshade ReShade64.dll] [pack]
    python test_addon.py --screenshots <folder> [pack]      pictures of the panel and of the statistics, to look at

Needs the 64-bit DLL of ReShade 6.8.0 or later *with full add-on support* (the standard build does not load
add-ons): tools/reshade-sdk/bin/ReShade64.dll, which fetch_reshade_sdk.py fetches, or another one via --reshade.

Checks:
  0. Static PE audit: no static d3d12/dxgi/nvcuda/MinGW runtime imports; AddonInit, AddonUninit, NAME and
     DESCRIPTION exported.
  1. rgb10 back buffer, 960x540, split view. The game releases its device before it exits. The pack lies next
     to the add-on.
  2. rgba8 back buffer, 640x360, a moving picture with the network on every second frame: a frame it ran on (a,
     with the pack in the place shared between games), and a frame that applies the previous delta again (b).
  3. bgra8 back buffer, 1280x720, a still picture. The game exits without releasing anything.
  4. The same as 3 with a ReShade effect (colour inversion) switched on.
  5. No model pack: the game runs untouched and the log says why.
  6. The game renders on another GPU than the network runs on.
  7. The game switches HDR on.
  8. The game changes its resolution while it runs.
  9. voltanr_hook.dll (dlss5.exe) processes the same game: the add-on stands by.
 10. The model pack is missing when the game starts and is put in place while it runs.
 11. Ctrl+Alt+F11 is pressed while the game runs: the split view comes on and is kept in ReShade.ini.
 12. A Direct3D 11 game (fakegame.exe): the log says that only Direct3D 12 is supported and the picture is the
     same as without the add-on.
 13. Ctrl+Alt+F11 is pressed while ReShade's overlay is open (ReShade then keeps the keyboard from the game).

The cases that process frames dump one and verify it pixel-for-pixel via check_shared_dump + vdcli. Cases 3-5, 8,
9 and 11 also look at the frame that ReShade presents, through a second add-on (volta-test-capture.addon64): it
must be the processed frame (3, 8), the processed frame with the effect on top (4), the game's own frame (5), the
frame as the hook processed it, once (9), or the game's own frame on the left and the processed one on the
right (11).

Cases 11 and 13 send real key presses, and only while the game's window is the foreground window; otherwise they
are skipped. Cases 6, 7 and 9 are skipped where the machine cannot run them.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_shared_dump  # noqa: E402
from test_hook import HOOK_DLL, LOADER, inspect_pe, verify_dump, wait_for_fakegame_exit  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "build" / "native"
IMAGE = NATIVE / "test" / "input.bgra"
ADDON = NATIVE / "volta-dlss5.addon64"
CAPTURE = NATIVE / "volta-test-capture.addon64"
FAKEGAME = NATIVE / "fakegame12.exe"
FAKEGAME11 = NATIVE / "fakegame.exe"
RESHADE = ROOT / "tools" / "reshade-sdk" / "bin" / "ReShade64.dll"
STAGE = NATIVE / "addon_test"

INVERT_FX = """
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
    return float4(1.0 - tex2D(BackBuffer, uv).rgb, 1.0);
}
technique VoltaTestInvert { pass { VertexShader = VS; PixelShader = PS; } }
"""

TEARDOWN_LINE = "teardown: the device was released with 0 reference(s) left"


@dataclass
class Run:
    folder: Path
    dump: Path
    code: int
    output: str
    log: str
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


def check_pe_hygiene() -> bool:
    print("=== Case 0: PE hygiene check (volta-dlss5.addon64) ===")
    imports, exports = inspect_pe(ADDON)
    print(f"  imports ({len(imports)}): {', '.join(imports)}")
    print(f"  exports ({len(exports)}): {', '.join(exports)}")
    forbidden = ("d3d12", "dxgi", "nvcuda", "libc++", "libunwind", "libwinpthread", "reshade")
    bad = [imp for imp in imports if any(tok in imp.lower() for tok in forbidden)]
    ok = True
    if bad:
        print(f"  FAIL  forbidden static imports found: {bad}")
        ok = False
    expected = {"AddonInit", "AddonUninit", "NAME", "DESCRIPTION"}
    if set(exports) != expected:
        print(f"  FAIL  expected exports {sorted(expected)}, got {sorted(exports)}")
        ok = False
    if ok:
        print("  ok    imports and exports as expected")
    return ok


def stage_game(name: str, pack: Path | None, settings: dict[str, object], *, effect: bool = False, capture: tuple[float, ...] = (),
               overlay: bool = False, language: str = "en", reshade_language: str = "", focus: str = "Volta DLSS 5",
               extra: tuple[str, ...] = (), place: str = "config", program: Path = FAKEGAME, addon: bool = True) -> tuple[Path, Path]:
    """A game folder with ReShade, the add-on(s) and their configuration; returns it and the dump directory.

    place: where the add-on finds the pack. "config": PackPath in ReShade.ini; "beside": next to the add-on;
    "shared": %LOCALAPPDATA%\\Volta-DLSS5, which run_game points into the folder; "later": nowhere yet."""
    folder = STAGE / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(program, folder / program.name)
    shutil.copy2(RESHADE, folder / "dxgi.dll")
    if addon:
        shutil.copy2(ADDON, folder / ADDON.name)
    dump = folder / "dump"
    general = ["[GENERAL]", "EffectSearchPaths=.\\shaders", "TextureSearchPaths=.\\shaders", "PresetPath=.\\preset.ini", "NoReloadOnInit=0"]
    (folder / "shaders").mkdir()
    if effect:
        (folder / "shaders" / "VoltaTestInvert.fx").write_text(INVERT_FX)
        (folder / "preset.ini").write_text("Techniques=VoltaTestInvert@VoltaTestInvert.fx\nTechniqueSorting=VoltaTestInvert@VoltaTestInvert.fx\n")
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
    if capture or overlay:
        shutil.copy2(CAPTURE, folder / CAPTURE.name)
        (folder / "capture").mkdir()
        lines += ["[VOLTA-TEST]", f"Dir={folder / 'capture'}", f"Times={','.join(str(t) for t in capture)}", f"Overlay={int(overlay)}",
                  f"Focus={focus}", ""]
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


def run_game(name: str, pack: Path | None, settings: dict[str, object], game_args: list[str], *, launcher: list[str] | None = None,
             midway: tuple[float, object] | None = None, **staging) -> Run:
    """midway: (seconds, function of the folder) - something done to the game folder while the game runs."""
    folder, dump = stage_game(name, pack, settings, **staging)
    wait_for_fakegame_exit(5.0)
    # the place shared between games is looked up below %LOCALAPPDATA%: keep the user's own out of the test
    environment = {**os.environ, "LOCALAPPDATA": str(folder / "local")} if pack is None or staging.get("place") in ("shared", "later") else None
    if launcher is None:
        program = staging.get("program", FAKEGAME)
        process = subprocess.Popen([str(folder / program.name), *game_args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   cwd=folder, env=environment)
        if midway:
            time.sleep(midway[0])
            midway[1](folder)
        output, _ = process.communicate(timeout=120)
        code = process.returncode
    else:       # dlss5.exe starts the game and returns; the game's own output is not seen
        res = subprocess.run([*launcher, "--launch", str(folder / "fakegame12.exe"), "--", *game_args], capture_output=True, text=True, timeout=60,
                             cwd=folder)
        code, output = res.returncode, "\n".join(f"(dlss5.exe) {line}" for line in (res.stdout + res.stderr).splitlines())
        wait_for_fakegame_exit(30.0)
    log_file = folder / "ReShade.log"
    run = Run(folder, dump, code, output, log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else "")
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


def verify_processing(run: Run, pack: Path, ww: int, wh: int) -> None:
    run.expect("engine ready", "attached to D3D12 swap chain", "auto diagnostic dump written")
    if not verify_dump(run.dump, pack, ww, wh):
        run.ok = False


def dump_words(dump: Path, name: str) -> np.ndarray:
    w, h, pitch = [int(v) for v in (dump / "meta.txt").read_text().split()][:3]
    return check_shared_dump.read_rows(dump / name, w, h, pitch)


def captured(run: Run, index: int = 0) -> np.ndarray | None:
    """The words of a frame as ReShade presented it, [h][w]."""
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
    run.expect("engine ready", "attached to D3D12 swap chain", "auto diagnostic dump written")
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


def screenshots(pack: Path, out: Path) -> None:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    game = [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "7", "--format", "bgra8", "--window", "1920x1080"]
    shots = [("panel-en", {"Width": 1280, "Height": 720}, dict(overlay=True, language="", reshade_language="en-US"), game),
             ("panel-zh", {"Width": 1280, "Height": 720, "View": 2, "Reuse": 1}, dict(overlay=True, language="", reshade_language="zh-CN"), game),
             ("panel-no-pack", {}, dict(overlay=True, language="", reshade_language="zh-CN"), game),
             # the entry in ReShade's own list of add-ons, opened (ReShade remembers that in [ADDON] OverlayCollapsed)
             ("addons-tab", {"Width": 1280, "Height": 720}, dict(overlay=True, language="", reshade_language="en-US", focus="###addons",
                                                                 extra=("[ADDON]", f"OverlayCollapsed=Volta DLSS 5@{ADDON.name}")), game),
             ("stats", {"Width": 960, "Height": 540, "ShowStats": 1}, dict(language="en"), game)]
    if FAKEGAME11.is_file():
        shots.append(("panel-d3d11", {}, dict(overlay=True, language="", reshade_language="zh-CN", program=FAKEGAME11),
                      [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "7", "--window", "1920x1080"]))
    for name, settings, staging, args in shots:
        print(f"\n=== {name} ===")
        run = run_game(f"shot-{name}", None if name == "panel-no-pack" else pack, settings, args, capture=(5.5,), **staging)
        frame = captured(run)
        if frame is None:
            continue
        image = Image.frombuffer("RGBA", (frame.shape[1], frame.shape[0]), np.ascontiguousarray(frame).tobytes(), "raw", "BGRA", 0, 1).convert("RGB")
        image.save(out / f"{name}.png")
        image.crop((0, 0, min(image.width, 760), min(image.height, 900))).save(out / f"{name}-crop.png")
        print(f"  wrote {out / (name + '.png')}")


def main() -> None:
    global RESHADE
    arguments = sys.argv[1:]
    shots_dir = None
    while arguments and arguments[0] in ("--screenshots", "--reshade"):
        if arguments[0] == "--screenshots":
            shots_dir = Path(arguments[1])
        else:
            RESHADE = Path(arguments[1])
        arguments = arguments[2:]
    pack = Path(arguments[0]) if arguments else ROOT / "build" / "packs" / "vdlss_small.pack"
    for needed in (ADDON, CAPTURE, FAKEGAME, RESHADE, IMAGE, pack):
        if not needed.is_file():
            raise SystemExit(f"missing {needed}")
    if shots_dir:
        screenshots(pack, shots_dir)
        return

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
    run = run_game("case4", pack, {"Width": 1280, "Height": 720}, [*still, "--teardown"], effect=True, capture=(7.0,))
    run.expect("Successfully compiled")
    verify_processing(run, pack, 1280, 720)
    if run.ok and plain.ok:
        compare_frames(run, dump_words(run.dump, "source.raw"), dump_words(plain.dump, "source.raw"),
                       "network input with the effect on vs without (the pass runs before the effects)")
        inverted = dump_words(run.dump, "result.raw") ^ np.uint32(0x00FFFFFF)
        compare_frames(run, captured(run), inverted, "the frame ReShade presents vs the inverted processed frame (the effect sees the result)")
    results.append(("Case 4", conclude(run) and plain.ok))

    print("\n=== Case 5: no model pack ===")
    run = run_game("case5", None, {}, [*still, "--teardown"], capture=(7.0,))
    run.expect("model pack not found")
    run.absent("attached to D3D12 swap chain")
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
        run.absent("attached to D3D12 swap chain")
        run.check(not run.dump.exists(), "nothing was processed", "a dump was written")
        results.append(("Case 6", conclude(run)))

    print("\n=== Case 7: the game switches HDR on ===")
    run = run_game("case7", pack, {}, [*game, "--seconds", "5", "--format", "rgb10", "--window", "1280x720", "--hdr", "--teardown"])
    if "does not take the HDR10 colour space" in run.output:
        print("  SKIP  this display setup does not accept an HDR10 swap chain")
        results.append(("Case 7", None))
    else:
        run.expect("engine ready", "HDR output is not supported")
        run.absent("attached to D3D12 swap chain")
        run.check(not run.dump.exists(), "nothing was processed", "a dump was written")
        results.append(("Case 7", conclude(run)))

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
    if not LOADER.is_file() or not HOOK_DLL.is_file():
        print("  SKIP  dlss5.exe / voltanr_hook.dll are not built")
        results.append(("Case 9", None))
    else:
        hook_dump = STAGE / "case9-hook"
        hook_log = STAGE / "case9-hook.log"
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

    print("\n=== Case 11: Ctrl+Alt+F11 while the game runs ===")

    pressed: list[bool] = []

    def press_split_key(folder: Path) -> None:
        # the keys go to whatever has the keyboard: only when that is the game
        owner = foreground_program()
        if not owner or Path(owner).resolve() != (folder / "fakegame12.exe").resolve():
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

    run = run_game("case11", pack, {"Width": 1280, "Height": 720}, [*still, "--teardown"], capture=(7.0,), midway=(3.0, press_split_key))
    if not pressed:
        print("  SKIP  the game's window did not have the keyboard")
        results.append(("Case 11", None))
    else:
        verify_processing(run, pack, 1280, 720)
        shown = captured(run)
        if run.ok and plain.ok and shown is not None:
            middle = shown.shape[1] // 2
            compare_frames(run, shown[:, :middle - 2], dump_words(plain.dump, "source.raw")[:, :middle - 2],
                           "left half of the presented frame vs the game's own frame")
            compare_frames(run, shown[:, middle:], dump_words(plain.dump, "result.raw")[:, middle:], "right half vs the processed frame")
            run.check(bool((rgb8(shown[:, middle - 2:middle]) == 255).all()), "the white line between the halves is there", "no white line between the halves")
        saved = (run.folder / "ReShade.ini").read_text(encoding="utf-8", errors="replace")
        run.check("View=2" in saved, "the split view was written to ReShade.ini", "ReShade.ini does not have View=2")
        results.append(("Case 11", conclude(run)))

    print("\n=== Case 12: a Direct3D 11 game ===")
    if not FAKEGAME11.is_file():
        print(f"  SKIP  {FAKEGAME11} is not built")
        results.append(("Case 12", None))
    else:
        game11 = [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "8", "--window", "1920x1080", "--speed", "0"]
        bare = run_game("case12-bare", pack, {}, game11, capture=(5.0,), program=FAKEGAME11, addon=False)
        run = run_game("case12", pack, {"Width": 1280, "Height": 720}, game11, capture=(5.0,), program=FAKEGAME11)
        run.expect("this game renders with Direct3D 11: only Direct3D 12 is supported")
        run.absent("engine ready", "attached to")
        run.check(not run.dump.exists(), "nothing was processed", "a frame was processed")
        reference = captured(bare)
        if reference is not None:
            compare_frames(run, captured(run), reference, "the frame ReShade presents vs the one without the add-on")
        results.append(("Case 12", conclude(run) and bare.ok))

    print("\n=== Case 13: Ctrl+Alt+F11 while ReShade's overlay is open ===")
    pressed.clear()
    run = run_game("case13", pack, {"Width": 1280, "Height": 720}, [*still, "--teardown"], capture=(7.0,), overlay=True,
                   midway=(3.0, press_split_key))
    if not pressed:
        print("  SKIP  the game's window did not have the keyboard")
        results.append(("Case 13", None))
    else:
        verify_processing(run, pack, 1280, 720)
        shown = captured(run)
        if run.ok and plain.ok and shown is not None:
            # the overlay covers the left of the picture, and its mouse pointer may be anywhere
            middle = shown.shape[1] // 2
            compare_frames(run, shown[:, middle:], dump_words(plain.dump, "result.raw")[:, middle:], "right half of the presented frame vs the processed frame",
                           least=99.9)
            compare_frames(run, shown[:, middle - 200:middle - 2], dump_words(plain.dump, "source.raw")[:, middle - 200:middle - 2],
                           "a strip left of the middle vs the game's own frame", least=99.9)
        saved = (run.folder / "ReShade.ini").read_text(encoding="utf-8", errors="replace")
        run.check("View=2" in saved, "the split view was written to ReShade.ini", "ReShade.ini does not have View=2")
        results.append(("Case 13", conclude(run)))

    print()
    for name, ok in results:
        print(f"  {name:8s} {'passed' if ok else 'SKIPPED' if ok is None else 'FAILED'}")
    failures = sum(1 for _, ok in results if ok is False)
    skipped = sum(1 for _, ok in results if ok is None)
    print("\naddon test:", ("ALL CASES PASSED" if failures == 0 else f"{failures} CASE(S) FAILED") + (f", {skipped} skipped" if skipped else ""))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
