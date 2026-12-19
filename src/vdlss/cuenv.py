"""CUDA environment bootstrap: torch's bundled NVRTC + the project-local CUDA headers, then CuPy."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CUDA_ROOT = ROOT / "tools" / "cuda" / "root"
KERNEL_DIR = ROOT / "src" / "kernels"

import torch  # noqa: E402  (its lib directory carries nvrtc64_120_0.dll and the builtins)

_TORCH_LIB = Path(torch.__file__).parent / "lib"
os.add_dll_directory(str(_TORCH_LIB))
os.environ["PATH"] = str(_TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("CUDA_PATH", str(CUDA_ROOT))

import cupy as cp  # noqa: E402

DEFAULT_OPTIONS = ("--std=c++17", f"-I{KERNEL_DIR}")


def load_module(name: str, *, defines: dict[str, object] | None = None, options: tuple[str, ...] = ()) -> "cp.RawModule":
    """Compile ``src/kernels/<name>.cu`` with NVRTC for the current device."""
    source = (KERNEL_DIR / f"{name}.cu").read_text(encoding="utf-8")
    # CuPy caches compiled modules by source text and options: make header edits part of the key.
    import hashlib
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(KERNEL_DIR.glob("*.cuh")))).hexdigest()[:16]
    source += f"\n// headers {digest}\n"
    flags = DEFAULT_OPTIONS + tuple(f"-D{k}={v}" for k, v in (defines or {}).items()) + tuple(options)
    return cp.RawModule(code=source, options=flags, backend="nvrtc")


def sync() -> None:
    cp.cuda.Stream.null.synchronize()
