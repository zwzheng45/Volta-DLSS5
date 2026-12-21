"""Check the 72 exports of the pinned native XeSS adapter in temporary folders.

    python tools/test_native_xess.py [--gpu]

Only documented APIs are exercised on the actual Intel DLL. The auxiliary
export test uses a local fixture with synthetic Win64 signatures.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import multiprocessing
import shutil
import subprocess
import tempfile
from pathlib import Path

import pefile

from build_native import COMMON, CXX, OUT
from install_reshade import OPTISCALER_SHA256, digest

ADAPTER = OUT / "volta_native_xess.dll"
VENDOR = OUT.parent / "optiscaler-pinned" / "OptiScaler" / "libxess.dll"
BACKEND = Path("backend/volta_xess_backend.dll")
AUX = (*range(1, 29), 38, 52, *range(59, 64))


def exports(path: Path) -> dict[int, str]:
    with pefile.PE(str(path), fast_load=True) as image:
        image.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
        items = image.DIRECTORY_ENTRY_EXPORT.symbols
        assert len(items) == 72 and all(s.name and s.address for s in items)
        return {s.ordinal: s.name.decode("ascii") for s in items}


def version(dll: ct.WinDLL, key: str | int) -> tuple[int, tuple[int, ...]]:
    values = (ct.c_uint16 * 4)()
    function = dll[key]
    function.argtypes = [ct.POINTER(ct.c_uint16)]
    return function(values), tuple(values)


def check_version(folder: Path, expected: tuple[int, tuple[int, ...]]) -> None:
    dll = ct.WinDLL(str(folder / "libxess.dll"))
    assert version(dll, "xessGetVersion") == version(dll, 49) == expected


def check_auxiliary(folder: Path, names: dict[int, str]) -> None:
    dll = ct.WinDLL(str(folder / "libxess.dll"))
    for ordinal in AUX:
        # Alternate GP and XMM registers, with two additional stack arguments.
        pair = [ct.c_int64, ct.c_double] if ordinal % 2 else [ct.c_double, ct.c_int64]
        for key in (names[ordinal], ordinal):
            function = dll[key]
            function.argtypes = pair * 3
            function.restype = ct.c_double
            assert function(1, 2, 3, 4, 5, 6) == ordinal + 0.25, key


def child(function, *args) -> None:
    # Each process has its own loader state and releases the files on exit.
    process = multiprocessing.Process(target=function, args=args)
    process.start()
    process.join(30)
    if process.is_alive():
        process.kill()
        process.join()
    assert process.exitcode == 0, f"{function.__name__} failed ({process.exitcode})"


def run() -> None:
    if digest(VENDOR) != OPTISCALER_SHA256["OptiScaler/libxess.dll"]:
        raise ValueError("Expected the pinned Intel XeSS-SR 2.0.2.68 DLL")
    names = exports(VENDOR)
    assert names == exports(ADAPTER) and sorted(names) == list(range(1, 73))
    print("PASS 72 Intel XeSS export names and ordinals")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        shutil.copy2(ADAPTER, folder / "libxess.dll")
        # The same filename next to the adapter must not satisfy the private path.
        shutil.copy2(VENDOR, folder / BACKEND.name)
        child(check_version, folder, (-11, (0, 0, 0, 0)))
        (folder / BACKEND.parent).mkdir()
        shutil.copy2(VENDOR, folder / BACKEND)
        reference = version(ct.WinDLL(str(VENDOR)), "xessGetVersion")
        assert reference[0] == 0
        child(check_version, folder, reference)
        print(f"PASS private backend path and xessGetVersion by name and ordinal: {reference[1]}")

        # Synthesize *only* the missing private interfaces, in the temporary
        # folder. Distinct return values detect misdirected names and ordinals.
        fixture = []
        for ordinal in AUX:
            pair = ("long long", "double") if ordinal % 2 else ("double", "long long")
            params = ", ".join(f"{t} a{i}" for i, t in enumerate(pair * 3))
            check = " && ".join(f"a{i} == {i + 1}" for i in range(6))
            fixture.append(f'extern "C" __declspec(dllexport) double {names[ordinal]}({params}) '
                           f'{{ return {check} ? {ordinal}.25 : -1; }}')
        (folder / BACKEND).unlink()
        subprocess.run([str(CXX), *COMMON, "-shared", "-o", str(folder / BACKEND), "-x", "c++", "-"],
                       text=True, input="\n".join(fixture), check=True)
        child(check_auxiliary, folder, names)
        print(f"PASS {len(AUX)} auxiliary Win64 calls by name and ordinal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also compare D3D12 scenes to unmodified XeSS")
    args = parser.parse_args()
    run()
    if args.gpu:
        import test_scene

        test_scene.XESS_ADAPTER = ADAPTER
        test_scene.run(VENDOR, OUT.parent / "packs" / "vdlss_small.pack", 0,
                       ["disabled", "before", "after", "auto"], xess=True)
