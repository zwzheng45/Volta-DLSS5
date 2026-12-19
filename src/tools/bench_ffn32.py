"""Micro-benchmark + correctness check of the fused C32 feed-forward kernel variants on the V100."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from safetensors import safe_open

from vdlss import cuenv
from vdlss.cuenv import cp

ROOT = cuenv.ROOT
WEIGHTS = ROOT / "models" / "weights" / "dlssnr-small-weights-logical.safetensors"


def pack_b(weight: torch.Tensor) -> torch.Tensor:
    """[K][N] -> Volta m32n8k16 B fragments, order (n8 chunk, k16 chunk), 8 lane roles x 16 halves each."""
    k_total, n_total = weight.shape
    assert k_total % 16 == 0 and n_total % 8 == 0
    w = weight.reshape(k_total // 16, 4, 4, n_total // 8, 2, 4)      # kc, j, lane&3, nc, hi, i
    # fragment (nc, kc) -> role u = (lane&3) + 4*hi -> element 4*j + i
    packed = w.permute(3, 0, 4, 2, 1, 5)                              # nc, kc, hi, lane&3, j, i
    return packed.reshape(-1).contiguous()


def main() -> None:
    from mlxdlss import model as M

    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        w1 = f.get_tensor("block0.layer0.weight1").float()
        w2 = f.get_tensor("block0.layer0.weight2").float()
        cosv = f.get_tensor("block0.layer0.ffn_cos_skip").float()

    height, width = 1088, 1920
    ntok = height * width
    torch.manual_seed(0)
    x = (torch.randn(ntok, 32) * 0.5).half().cuda()
    nref = 1 << 16
    xr = x[:nref].float()
    w1c, w2c, cosc = w1.cuda(), w2.cuda(), cosv.cuda()
    ref = M.e4m3_round_trip(M.quadratic_gate_activation(xr @ w1c)) @ w2c + xr * cosc
    plain = M.quadratic_gate_activation(xr @ w1c) @ w2c + xr * cosc

    w2x = torch.cat([w2, torch.diag(cosv)], dim=0)                    # [160][32]
    xc = cp.asarray(x); yc = cp.zeros_like(xc)
    w1g = cp.asarray(w1.half().cuda().contiguous()); w2g = cp.asarray(w2x.half().cuda().contiguous())
    cosg = cp.asarray(cosv.half().cuda())
    w1p = cp.asarray(pack_b(w1).half().cuda()); w2p = cp.asarray(pack_b(w2x).half().cuda())
    args = (xc, yc, w1g, w2g, cosg, w1p, w2p, np.int32(ntok))
    gmac = ntok * 2 * 32 * 128 / 1e9

    variants = [
        dict(BENCH_ACT=2, VD_E4M3=1, BENCH_RES=0, BENCH_BPACK=0),
        dict(BENCH_ACT=2, VD_E4M3=0, BENCH_RES=0, BENCH_BPACK=0),
        dict(BENCH_ACT=1, VD_E4M3=1, BENCH_RES=0, BENCH_BPACK=0),
        dict(BENCH_ACT=1, VD_E4M3=0, BENCH_RES=0, BENCH_BPACK=0),
        dict(BENCH_ACT=0, VD_E4M3=0, BENCH_RES=0, BENCH_BPACK=0),
        dict(BENCH_ACT=0, VD_E4M3=0, BENCH_RES=1, BENCH_BPACK=0),
        dict(BENCH_ACT=0, VD_E4M3=0, BENCH_RES=1, BENCH_BPACK=1),
        dict(BENCH_ACT=1, VD_E4M3=0, BENCH_RES=1, BENCH_BPACK=1),
        dict(BENCH_ACT=1, VD_E4M3=1, BENCH_RES=1, BENCH_BPACK=1),
        dict(BENCH_ACT=2, VD_E4M3=1, BENCH_RES=1, BENCH_BPACK=1),
    ]
    for defines in variants:
        fn = cuenv.load_module("bench_ffn32", defines=defines).get_function("ffn32")
        best = None
        for threads, blocks in ((64, 80 * 16), (128, 80 * 8), (192, 80 * 8), (256, 80 * 4)):
            try:
                fn((blocks,), (threads,), args); cuenv.sync()
            except Exception as error:  # too many registers for this block size
                continue
            reps = 20
            t0 = time.perf_counter()
            for _ in range(reps):
                fn((blocks,), (threads,), args)
            cuenv.sync()
            ms = (time.perf_counter() - t0) / reps * 1e3
            if best is None or ms < best[0]:
                best = (ms, threads, blocks)
        got = torch.as_tensor(yc[:nref], device="cuda").float()
        target = ref if defines["VD_E4M3"] else plain
        err = (got - target).abs()
        tag = " ".join(f"{k.split('_')[-1]}={v}" for k, v in defines.items())
        check = f"rel err {float(err.mean() / target.abs().mean()):.2e} max {float(err.max()):.2e}" if defines["BENCH_ACT"] else "(no activation)"
        print(f"{tag:<34} {best[0]:6.3f} ms  {gmac / best[0]:5.1f} TMAC/s  (threads {best[1]}, blocks {best[2]})  {check}")


if __name__ == "__main__":
    main()
