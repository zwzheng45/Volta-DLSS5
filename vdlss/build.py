"""Offline kernel build: CUDA C++ -> PTX (NVRTC) -> cubin for sm_70 (ptxas), with resource statistics.

    python -m vdlss.build stats win32 IN_MODE=0 OUT_MODE=1
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from . import cuenv

OUT = cuenv.ROOT / "build" / "ptx"
PTXAS = cuenv.CUDA_ROOT / "bin" / "ptxas.exe"
NVDISASM = cuenv.CUDA_ROOT / "bin" / "nvdisasm.exe"


def compile_ptx(module: str, defines: dict[str, object] | None = None, arch: str = "compute_70") -> str:
    from cupy_backends.cuda.libs import nvrtc

    source = (cuenv.KERNEL_DIR / f"{module}.cu").read_text(encoding="utf-8")
    options = [
        "--std=c++17", f"-I{cuenv.KERNEL_DIR}", f"-I{cuenv.CUDA_ROOT / 'include'}", f"--gpu-architecture={arch}",
    ] + [f"-D{k}={v}" for k, v in (defines or {}).items()]
    program = nvrtc.createProgram(source, f"{module}.cu", (), ())
    try:
        try:
            nvrtc.compileProgram(program, options)
        except Exception:
            raise RuntimeError(nvrtc.getProgramLog(program)) from None
        return nvrtc.getPTX(program)
    finally:
        nvrtc.destroyProgram(program)


def variant_name(module: str, defines: dict[str, object] | None) -> str:
    suffix = "_".join(f"{k}{v}" for k, v in sorted((defines or {}).items()))
    return f"{module}__{suffix}" if suffix else module


def build(module: str, defines: dict[str, object] | None = None, *, verbose: bool = True) -> tuple[Path, str]:
    """Returns (cubin path, ptxas statistics text)."""
    import hashlib

    OUT.mkdir(parents=True, exist_ok=True)
    name = variant_name(module, defines)
    ptx_path = OUT / f"{name}.ptx"
    cubin_path = OUT / f"{name}.cubin"
    log_path = OUT / f"{name}.log"
    stamp_path = OUT / f"{name}.sha"
    digest = hashlib.sha256()
    digest.update((cuenv.KERNEL_DIR / f"{module}.cu").read_bytes())
    for header in sorted(cuenv.KERNEL_DIR.glob("*.cuh")):
        digest.update(header.read_bytes())
    digest.update(repr(sorted((defines or {}).items())).encode())
    stamp = digest.hexdigest()
    if cubin_path.exists() and log_path.exists() and stamp_path.exists() and stamp_path.read_text() == stamp:
        return cubin_path, log_path.read_text(encoding="utf-8")
    ptx = compile_ptx(module, defines)
    ptx_path.write_bytes(ptx if isinstance(ptx, bytes) else ptx.encode("utf-8"))
    result = subprocess.run([str(PTXAS), "-arch=sm_70", "-O3", "-v", str(ptx_path), "-o", str(cubin_path)],
                            capture_output=True, text=True)
    log = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(f"ptxas failed for {name}:\n{log}")
    log_path.write_text(log, encoding="utf-8")
    stamp_path.write_text(stamp)
    return cubin_path, log


def stats(module: str, defines: dict[str, object] | None = None) -> None:
    cubin, log = build(module, defines)
    for line in log.splitlines():
        if "Used" in line or "Function properties" in line or "Compiling entry" in line or "stack" in line:
            print("  " + line.replace("ptxas info    : ", ""))
    disasm = subprocess.run([str(NVDISASM), "-hex", str(cubin)], capture_output=True, text=True).stdout
    counts: dict[str, int] = {}
    current = None
    for line in disasm.splitlines():
        m = re.match(r"\s*\.text\.(\w+):", line)
        if m:
            current = m.group(1)
            continue
        m = re.match(r"\s*/\*[0-9a-f]+\*/\s+([A-Z][A-Z0-9_.]*)", line)
        if m and current:
            op = m.group(1).split(".")[0]
            counts[op] = counts.get(op, 0) + 1
    total = sum(counts.values())
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:24]
    print(f"  SASS instructions (static): {total}")
    print("  " + "  ".join(f"{k}:{v}" for k, v in top))


def main() -> None:
    command, module, *rest = sys.argv[1:]
    defines = dict(item.split("=", 1) for item in rest)
    if command == "stats":
        print(f"{variant_name(module, defines)}:")
        stats(module, defines)
    elif command == "build":
        cubin, log = build(module, defines)
        print(cubin)
        print(log)
    else:
        raise SystemExit("usage: python -m vdlss.build stats|build <module> [NAME=VALUE ...]")


if __name__ == "__main__":
    main()
