"""End-to-end verification of the in-game D3D12 hook (voltanr_hook.dll) and XXMI-style loader (dlss5.exe)
against the plain D3D12 stand-in game (fakegame12.exe without --inline).

    python test_hook.py [pack]

Checks:
  0. Static PE audit of voltanr_hook.dll: no static d3d12/dxgi/nvcuda/MinGW runtime DLL imports,
     and only VoltaCBTProc + VoltaGetMsgProc exported.
  1. HOOK mode + --launch (WH_CBT early hook), rgb10, split-screen compare.
  2. HOOK mode late-attach (targeted WH_GETMESSAGE on already-running game), bgra8, Tier-3 queue capture.
  3. DIRECT mode late-attach (CreateRemoteThread LoadLibraryW + --delay 200), rgba8.
  4. DIRECT mode + --launch --suspended (inject before entry point resumes), rgb10, Tier-1 CreateSwapChain capture.
  5. HDR10: the hook is in the game from the start and sees it declare the colour space of its swap chain.
  6. scRGB (a float back buffer), late-attach: recognised by the format.
  7. HDR10, late-attach: the declaration was before the hook's time, so dlss5 is told (--hdr hdr10), with the
     white at 300 nits.
  8. HDR10 switched on while the hook is attached: the frames before are processed as SDR, those after as HDR10.

Every case dumps a processed frame and verifies it pixel-for-pixel via check_shared_dump + vdcli.
"""
from __future__ import annotations

import csv
import ctypes
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_shared_dump  # noqa: E402
from test_image import game_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "native"
IMAGE = game_image()
LOADER = NATIVE / "dlss5.exe"
HOOK_DLL = NATIVE / "voltanr_hook.dll"
FAKEGAME = NATIVE / "fakegame12.exe"
VDCLI = NATIVE / "vdcli.exe"


def inspect_pe(path: Path) -> tuple[list[str], list[str]]:
    with open(path, "rb") as f:
        head = f.read(4096)
        pe = struct.unpack_from("<I", head, 0x3C)[0]
        _, sections = struct.unpack_from("<HH", head, pe + 4)
        opt = pe + 24
        magic = struct.unpack_from("<H", head, opt)[0]
        dirs = opt + (112 if magic == 0x20B else 96)
        exp_rva, _ = struct.unpack_from("<II", head, dirs)
        imp_rva, _ = struct.unpack_from("<II", head, dirs + 8)
        st = opt + struct.unpack_from("<H", head, pe + 20)[0]
        f.seek(st)
        tbl = f.read(40 * sections)
        layout = [struct.unpack_from("<IIII", tbl, i * 40 + 8) for i in range(sections)]

        def at(rva: int) -> int | None:
            for vs, va, rs, ra in layout:
                if va <= rva < va + max(vs, rs):
                    return ra + rva - va
            return None

        imports: list[str] = []
        off = at(imp_rva) if imp_rva else None
        while off is not None and len(imports) < 200:
            f.seek(off)
            entry = f.read(20)
            if len(entry) < 20:
                break
            name_rva = struct.unpack_from("<I", entry, 12)[0]
            if not name_rva:
                break
            where = at(name_rva)
            if where is None:
                break
            f.seek(where)
            imports.append(f.read(128).split(b"\0")[0].decode("latin-1"))
            off += 20

        exports: list[str] = []
        exp_off = at(exp_rva) if exp_rva else None
        if exp_off is not None:
            f.seek(exp_off)
            ed = f.read(40)
            n_names = struct.unpack_from("<I", ed, 24)[0]
            names_rva = struct.unpack_from("<I", ed, 32)[0]
            noff = at(names_rva)
            if noff is not None:
                f.seek(noff)
                rvas = struct.unpack_from(f"<{n_names}I", f.read(4 * n_names))
                for r in rvas:
                    o = at(r)
                    if o is not None:
                        f.seek(o)
                        exports.append(f.read(128).split(b"\0")[0].decode("latin-1"))
    return imports, exports


def check_pe_hygiene() -> bool:
    print("=== Case 0: PE hygiene check (voltanr_hook.dll) ===")
    imports, exports = inspect_pe(HOOK_DLL)
    print(f"  imports ({len(imports)}): {', '.join(imports)}")
    print(f"  exports ({len(exports)}): {', '.join(exports)}")
    forbidden = ("d3d12", "dxgi", "nvcuda", "libc++", "libgcc", "libstdc++", "libwinpthread")
    bad_imports = [imp for imp in imports if any(tok in imp.lower() for tok in forbidden)]
    ok = True
    if bad_imports:
        print(f"  FAIL  forbidden static imports found: {bad_imports}")
        ok = False
    else:
        print("  ok    no forbidden graphics/CUDA/MinGW runtime static imports")
    expected_exports = {"VoltaCBTProc", "VoltaGetMsgProc"}
    if set(exports) != expected_exports:
        print(f"  FAIL  expected exports {sorted(expected_exports)}, got {sorted(exports)}")
        ok = False
    else:
        print("  ok    only expected hook callbacks exported")
    return ok


def wait_for_fakegame_exit(timeout_s: float = 20.0, program: Path = FAKEGAME) -> None:
    """A launcher returns before its child. Only wait for this fixture's own executable."""
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_wchar_p,
                                                 ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    program = program.resolve()

    def active() -> bool:
        listing = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {program.name}", "/FO", "CSV", "/NH"],
                                 capture_output=True, text=True, errors="replace", check=True)
        for row in csv.reader(listing.stdout.splitlines()):
            if len(row) < 2 or row[0].casefold() != program.name.casefold():
                continue
            handle = kernel.OpenProcess(0x1000, False, int(row[1]))  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                continue
            try:
                name = ctypes.create_unicode_buffer(32768)
                size = ctypes.c_ulong(len(name))
                if kernel.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size)) and Path(name.value) == program:
                    return True
            finally:
                kernel.CloseHandle(handle)
        return False

    deadline = time.monotonic() + timeout_s
    while active():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Test host still running after {timeout_s:g}s: {program}")
        time.sleep(0.2)


def verify_dump(folder: Path, pack: Path, ww: int, wh: int, *, transfer: int | None = None, white: float | None = None) -> bool:
    """transfer, white: what the frame must have been processed as (check_shared_dump.SDR / PQ / SCRGB, nits)."""
    if not (folder / "meta.txt").is_file():
        print(f"  FAIL  no dump written to {folder}")
        return False
    meta = [int(v) for v in (folder / "meta.txt").read_text().split()]
    got_transfer, got_white = (meta[7] if len(meta) > 7 else 0), (meta[8] / 1000.0 if len(meta) > 8 else 0.0)
    if transfer is not None and got_transfer != transfer:
        print(f"  FAIL  the frame was processed as {check_shared_dump.TRANSFER_NAMES.get(got_transfer, got_transfer)}, "
              f"not as {check_shared_dump.TRANSFER_NAMES[transfer]}")
        return False
    if white is not None and abs(got_white - white) > 0.01:
        print(f"  FAIL  the frame was processed with the white at {got_white:g} nits, not at {white:g}")
        return False
    reference = folder / "reference.r10"
    res = subprocess.run([str(VDCLI), str(pack), str(ww), str(wh), str(folder / "work.bgra"), str(reference), "0", "0", "1"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(f"  FAIL  vdcli failed: {res.stdout + res.stderr}")
        return False
    return check_shared_dump.check(folder, reference)


def run_case(label: str, pack: Path, folder: Path, log_path: Path, ww: int, wh: int, *,
             launch_via_loader: bool, loader_args: list[str], game_args: list[str], expect_log: list[str],
             transfer: int = check_shared_dump.SDR, white: float | None = None) -> bool:
    print(f"\n=== {label} ===")
    wait_for_fakegame_exit(5.0)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    base_loader = [str(LOADER), "--pack", str(pack), "--log", str(log_path), "--dump", str(folder), "--dump-frame", "5",
                   "--size", f"{ww}x{wh}", "--temporal", "off", "--fixed-noise", "--timeout", "15", *loader_args]

    game_proc = None
    if launch_via_loader:
        cmd = [*base_loader, "--launch", str(FAKEGAME), "--", *game_args]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        print("  loader:", " | ".join(line.strip() for line in (res.stdout + res.stderr).splitlines() if line.strip()))
        wait_for_fakegame_exit(20.0)
    else:
        game_proc = subprocess.Popen([str(FAKEGAME), *game_args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(1.5)
        cmd = [*base_loader, "--target", "fakegame12.exe"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        print("  loader:", " | ".join(line.strip() for line in (res.stdout + res.stderr).splitlines() if line.strip()))
        game_out, _ = game_proc.communicate(timeout=20)
        for line in game_out.splitlines():
            if line.strip():
                print(f"  game:   {line.strip()}")

    ok = res.returncode == 0
    if not ok:
        print(f"  FAIL  dlss5.exe exited with code {res.returncode}")

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    for line in log_text.splitlines():
        if any(k in line for k in ("attached", "vtable", "captured", "observed", "engine ready", "attached to D3D12", "auto diagnostic", "failed", "FAILED",
                                   "colour space", "back buffer")):
            print(f"  log:    {line}")
    for token in expect_log:
        if token not in log_text:
            print(f"  FAIL  expected log token missing: {token!r}")
            ok = False

    ok = verify_dump(folder, pack, ww, wh, transfer=transfer, white=white) and ok
    return ok


def main() -> None:
    pack = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "packs" / "vdlss_small.pack"
    root_out = NATIVE / "dump12_hook_test"
    failures = 0

    if not check_pe_hygiene():
        failures += 1

    cases = [
        (
            "Case 1: HOOK mode (--launch, WH_CBT) rgb10 + split",
            root_out / "case1_hook_launch",
            root_out / "case1.log",
            960, 540,
            True,
            ["--mode", "hook", "--split"],
            [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "5", "--format", "rgb10", "--window", "1920x1080"],
            ["vtable hooks installed", "engine ready", "attached to D3D12 swapchain", "auto diagnostic dump written"],
        ),
        (
            "Case 2: HOOK mode late-attach (targeted WH_GETMESSAGE) bgra8",
            root_out / "case2_hook_late",
            root_out / "case2.log",
            1280, 720,
            False,
            ["--mode", "hook"],
            [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "6", "--format", "bgra8", "--window", "1600x900"],
            ["observed DIRECT command queue", "ExecuteCommandLists fallback", "auto diagnostic dump written"],
        ),
        (
            "Case 3: DIRECT mode late-attach (CreateRemoteThread + --delay 200) rgba8",
            root_out / "case3_direct_late",
            root_out / "case3.log",
            640, 360,
            False,
            ["--mode", "direct", "--delay", "200"],
            [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "6", "--format", "rgba8", "--window", "1920x1080"],
            ["sleeping init_delay_ms = 200 ms", "attached to D3D12 swapchain", "auto diagnostic dump written"],
        ),
        (
            "Case 4: DIRECT mode (--launch --suspended) rgb10",
            root_out / "case4_direct_suspended",
            root_out / "case4.log",
            1280, 720,
            True,
            ["--mode", "direct", "--suspended"],
            [str(IMAGE), "1920", "1080", "--adapter", "nvidia", "--seconds", "5", "--format", "rgb10", "--window", "1920x1080"],
            ["vtable hooks installed", "attached to D3D12 swapchain", "auto diagnostic dump written"],
        ),
    ]
    game = [str(IMAGE), "1920", "1080", "--adapter", "nvidia"]
    hdr_cases = [
        (
            "Case 5: HDR10, the hook sees the game declare it (DIRECT mode, --launch --suspended)",
            root_out / "case5_hdr10", root_out / "case5.log", 1280, 720, True,
            ["--mode", "direct", "--suspended"],
            [*game, "--seconds", "5", "--format", "rgb10", "--window", "1920x1080", "--hdr"],
            ["colour space 12", "HDR10 (PQ, BT.2020)", "auto diagnostic dump written"],
            check_shared_dump.PQ, 203.0,
        ),
        (
            "Case 6: scRGB, late-attach (HOOK mode)",
            root_out / "case6_scrgb", root_out / "case6.log", 960, 540, False,
            ["--mode", "hook"],
            [*game, "--seconds", "6", "--format", "rgba16f", "--window", "1600x900"],
            ["scRGB", "auto diagnostic dump written"],
            check_shared_dump.SCRGB, 203.0,
        ),
        (
            "Case 7: HDR10 declared before the hook attached: --hdr hdr10, white at 300 nits (HOOK mode late-attach)",
            root_out / "case7_hdr10_told", root_out / "case7.log", 1280, 720, False,
            ["--mode", "hook", "--hdr", "hdr10", "--hdr-white", "300"],
            [*game, "--seconds", "6", "--format", "rgb10", "--window", "1920x1080", "--hdr", "--paper-white", "300"],
            ["HDR10 (PQ, BT.2020)", "auto diagnostic dump written"],
            check_shared_dump.PQ, 300.0,
        ),
        (
            "Case 8: HDR10 switched on while the hook is attached (HOOK mode late-attach)",
            root_out / "case8_hdr10_late", root_out / "case8.log", 1280, 720, False,
            ["--mode", "hook", "--dump-frame", "240"],
            [*game, "--seconds", "11", "--format", "rgb10", "--window", "1920x1080", "--hdr", "--hdr-late", "5", "--fps", "60"],
            ["processing at 1280x720, SDR", "colour space 12", "HDR10 (PQ, BT.2020)", "auto diagnostic dump written"],
            check_shared_dump.PQ, 203.0,
        ),
    ]

    for label, folder, log_path, ww, wh, via_loader, l_args, g_args, expect in cases:
        if not run_case(label, pack, folder, log_path, ww, wh,
                        launch_via_loader=via_loader, loader_args=l_args, game_args=g_args, expect_log=expect):
            failures += 1
    for label, folder, log_path, ww, wh, via_loader, l_args, g_args, expect, transfer, white in hdr_cases:
        if not run_case(label, pack, folder, log_path, ww, wh, launch_via_loader=via_loader, loader_args=l_args, game_args=g_args,
                        expect_log=expect, transfer=transfer, white=white):
            failures += 1

    print("\nhook test:", "ALL CASES PASSED" if failures == 0 else f"{failures} CASE(S) FAILED")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
