"""Dump the Volta wmma m32n8k16 fragment layouts (A, B, half/float accumulators)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import torch  # noqa: E402

TORCH_LIB = Path(torch.__file__).parent / "lib"
os.add_dll_directory(str(TORCH_LIB))
os.environ["PATH"] = str(TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")
os.environ["CUDA_PATH"] = str(ROOT / "tools" / "cuda" / "root")

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

SRC = r"""
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

extern "C" __global__ void dump_layout(const half* a_mat, const half* b_mat, const half* c_mat,
                                       half* a_out, half* b_out, half* c_out, float* cf_out)
{
    wmma::fragment<wmma::matrix_a, 32, 8, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 32, 8, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 32, 8, 16, half> c;
    wmma::fragment<wmma::accumulator, 32, 8, 16, float> cf;
    wmma::load_matrix_sync(a, a_mat, 16);
    wmma::load_matrix_sync(b, b_mat, 8);
    wmma::load_matrix_sync(c, c_mat, 8, wmma::mem_row_major);
    wmma::fill_fragment(cf, 0.0f);
    int lane = threadIdx.x & 31;
    for (int i = 0; i < 16; i++) { a_out[lane * 16 + i] = a.x[i]; b_out[lane * 16 + i] = b.x[i]; }
    for (int i = 0; i < 8; i++) { c_out[lane * 8 + i] = c.x[i]; }
    wmma::mma_sync(cf, a, b, cf);
    for (int i = 0; i < 8; i++) { cf_out[lane * 8 + i] = cf.x[i]; }
}
"""


def main() -> None:
    module = cp.RawModule(code=SRC, options=("--std=c++17",), backend="nvrtc")
    fn = module.get_function("dump_layout")
    a_mat = cp.arange(32 * 16, dtype=cp.float32).reshape(32, 16).astype(cp.float16)   # value = row*16+col
    b_idx = cp.arange(16 * 8, dtype=cp.float32).reshape(16, 8).astype(cp.float16)      # value = k*8+n
    c_mat = cp.arange(32 * 8, dtype=cp.float32).reshape(32, 8).astype(cp.float16)      # value = row*8+n
    sel = cp.zeros((16, 8), cp.float16); sel[cp.arange(8), cp.arange(8)] = 1            # C[r][n] = A[r][n]
    a_out = cp.zeros((32, 16), cp.float16); b_out = cp.zeros((32, 16), cp.float16)
    c_out = cp.zeros((32, 8), cp.float16); cf_out = cp.zeros((32, 8), cp.float32)
    fn((1,), (32,), (a_mat, b_idx, c_mat, a_out, b_out, c_out, cf_out))
    a = cp.asnumpy(a_out).astype(int); b = cp.asnumpy(b_out).astype(int); c = cp.asnumpy(c_out).astype(int)
    rows_a = a // 16; cols_a = a % 16
    print("A: lane -> row :", [int(r[0]) for r in rows_a])
    print("A: every lane holds one full row with x[i] = col i:",
          bool((rows_a == rows_a[:, :1]).all() and (cols_a == np.arange(16)[None]).all()))
    rows_c = c // 8; cols_c = c % 8
    print("C(half): lane -> row :", [int(r[0]) for r in rows_c])
    print("C(half): one row per lane, x[i] = col i:",
          bool((rows_c == rows_c[:, :1]).all() and (cols_c == np.arange(8)[None]).all()))
    print("A row map == C row map:", bool((rows_a[:, 0] == rows_c[:, 0]).all()))
    print("B fragment (k,n) per lane:")
    for lane in range(32):
        print(f"  lane {lane:2d}: " + " ".join(f"{v // 8:2d},{v % 8}" for v in b[lane]))
    fn((1,), (32,), (a_mat, sel, c_mat, a_out, b_out, c_out, cf_out))
    cf = cp.asnumpy(cf_out).astype(int)
    rows_f = cf // 16; cols_f = cf % 16
    print("C(float): lane -> row :", [int(r[0]) for r in rows_f])
    print("C(float): one row per lane, x[i] = col i:",
          bool((rows_f == rows_f[:, :1]).all() and (cols_f == np.arange(8)[None]).all()))
    print("C(float) row map == A row map:", bool((rows_f[:, 0] == rows_a[:, 0]).all()))
    print("C(float) fragment (row,col) per lane:")
    for lane in range(32):
        print(f"  lane {lane:2d}: " + " ".join(f"{int(r):2d},{int(k)}" for r, k in zip(rows_f[lane], cols_f[lane])))


if __name__ == "__main__":
    main()
