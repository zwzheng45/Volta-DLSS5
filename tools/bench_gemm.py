"""Benchmark + check of the generic tiled GEMM kernel on the global-stage shapes."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from vdlss import cuenv, pack
from vdlss.cuenv import cp


def run(fn, A, Bp, C, R, Dp, M, K, N, ma, nb, warps):
    tiles_n = (N // 8) // nb
    tiles_m = -(-M // (32 * ma))
    tasks = tiles_n * tiles_m
    blocks = -(-tasks // warps)
    fn((blocks,), (32 * warps,), (A, Bp, C, R, Dp, np.int32(M), np.int32(K), np.int32(N), np.int32(tiles_n)))


def main() -> None:
    torch.manual_seed(0)
    shapes = [(640, 1024, 4096), (640, 4096, 1024), (640, 1024, 3072), (2160, 512, 512), (8160, 256, 768), (32640, 128, 384), (240, 1024, 4096)]
    for (M, K, N) in shapes:
        a = (torch.randn(M, K, device="cuda") * 0.5).half()
        w = (torch.randn(K, N, device="cuda") * 0.05).half()
        ref = (a.float() @ w.float())
        A = cp.asarray(a); Bp = cp.asarray(pack.pack_b(w.cpu()).cuda()); C = cp.zeros((M, N), cp.float16)
        t0 = time.perf_counter()
        for _ in range(20):
            torch_out = a @ w
        torch.cuda.synchronize()
        torch_ms = (time.perf_counter() - t0) / 20 * 1e3
        gmac = M * K * N / 1e9
        print(f"M={M} K={K} N={N}  ({gmac:.2f} GMAC)   torch/cuBLAS fp16: {torch_ms:.3f} ms ({gmac / torch_ms:.1f} TMAC/s)")
        for ma, nb in ((1, 8), (2, 8), (4, 4), (4, 8), (8, 4), (8, 2)):
            if (N // 8) % nb:
                continue
            try:
                fn = cuenv.load_module("gemm", defines={"MA": ma, "NB": nb}).get_function("gemm")
                best = None
                for warps in (1, 2, 4):
                    try:
                        run(fn, A, Bp, C, A, Bp, M, K, N, ma, nb, warps); cuenv.sync()
                    except Exception:
                        continue
                    t0 = time.perf_counter()
                    for _ in range(20):
                        run(fn, A, Bp, C, A, Bp, M, K, N, ma, nb, warps)
                    cuenv.sync()
                    ms = (time.perf_counter() - t0) / 20 * 1e3
                    if best is None or ms < best[0]:
                        best = (ms, warps)
                got = torch.as_tensor(C, device="cuda").float()
                rel = float((got - ref).abs().mean() / ref.abs().mean())
                print(f"    MA={ma} NB={nb}: {best[0]:7.3f} ms  {gmac / best[0]:5.1f} TMAC/s  (warps/block {best[1]})  rel err {rel:.2e}")
            except Exception as error:
                print(f"    MA={ma} NB={nb}: failed: {str(error)[:120]}")


if __name__ == "__main__":
    main()
