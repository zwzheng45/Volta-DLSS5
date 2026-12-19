"""Check that CuPy can JIT a wmma kernel for sm_70 with torch's bundled NVRTC and our CUDA headers."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import torch  # noqa: E402  (loads the CUDA runtime DLLs bundled with torch)

TORCH_LIB = Path(torch.__file__).parent / "lib"
os.add_dll_directory(str(TORCH_LIB))
os.environ["PATH"] = str(TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")
os.environ["CUDA_PATH"] = str(ROOT / "tools" / "cuda" / "root")

import cupy as cp  # noqa: E402

INC = [ROOT / "tools" / "cuda" / "root" / "include"]

SRC = r"""
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

// Dump the per-lane fragment contents so the Volta wmma layouts can be read back.
extern "C" __global__ void dump_layout(const half* a_mat, const half* b_mat, const half* c_mat,
                                       half* a_out, half* b_out, half* c_out, float* cf_out)
{
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
    wmma::load_matrix_sync(a, a_mat, 16);
    wmma::load_matrix_sync(b, b_mat, 16);
    wmma::load_matrix_sync(c, c_mat, 16, wmma::mem_row_major);
    wmma::fill_fragment(cf, 0.0f);
    int lane = threadIdx.x & 31;
    for (int i = 0; i < 16; i++) { a_out[lane * 16 + i] = a.x[i]; b_out[lane * 16 + i] = b.x[i]; }
    for (int i = 0; i < 8; i++) { c_out[lane * 8 + i] = c.x[i]; }
    // identity-probe: cf = A * I  -> the accumulator layout of the float fragment
    wmma::mma_sync(cf, a, b, cf);
    for (int i = 0; i < 8; i++) { cf_out[lane * 8 + i] = cf.x[i]; }
}
"""


def main() -> None:
    print("cupy", cp.__version__, "| device", cp.cuda.runtime.getDeviceCount(), "| cc", cp.cuda.Device(0).compute_capability)
    options = ("--std=c++17",) + tuple(f"-I{p}" for p in INC)
    module = cp.RawModule(code=SRC, options=options, backend="nvrtc")
    fn = module.get_function("dump_layout")
    idx = cp.arange(256, dtype=cp.float32).reshape(16, 16)
    a_mat = idx.astype(cp.float16)
    eye = cp.eye(16, dtype=cp.float16)
    a_out = cp.zeros((32, 16), cp.float16); b_out = cp.zeros((32, 16), cp.float16)
    c_out = cp.zeros((32, 8), cp.float16); cf_out = cp.zeros((32, 8), cp.float32)
    fn((1,), (32,), (a_mat, eye * 0 + idx.astype(cp.float16), a_mat, a_out, b_out, c_out, cf_out))
    cp.cuda.Stream.null.synchronize()
    a = cp.asnumpy(a_out).astype(int); b = cp.asnumpy(b_out).astype(int); c = cp.asnumpy(c_out).astype(int)
    print("A fragment (row,col) per lane, element i:")
    for lane in range(32):
        print(f"  lane {lane:2d}: " + " ".join(f"{v // 16:2d},{v % 16:<2d}" for v in a[lane]))
    print("B fragment (row=k,col=n) per lane:")
    for lane in range(32):
        print(f"  lane {lane:2d}: " + " ".join(f"{v // 16:2d},{v % 16:<2d}" for v in b[lane]))
    print("C (half accumulator) fragment (row,col) per lane:")
    for lane in range(32):
        print(f"  lane {lane:2d}: " + " ".join(f"{v // 16:2d},{v % 16:<2d}" for v in c[lane]))
    # float accumulator layout through A*I
    fn((1,), (32,), (a_mat, eye, a_mat, a_out, b_out, c_out, cf_out))
    cf = cp.asnumpy(cf_out).astype(int)
    same = (cf == cp.asnumpy(c_out).astype(int)).all()
    print("float accumulator layout == half accumulator layout:", bool(same))


if __name__ == "__main__":
    sys.exit(main())
