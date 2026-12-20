"""Per-launch GPU time of the Volta engine (profile mode: every launch is synchronised and timed)."""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors import safe_open

from vdlss import cuenv
from vdlss.cuenv import cp
from vdlss.engine import Engine
from vdlss.refcap import WEIGHTS


def empty_launch_overhead(eng: Engine) -> float:
    """Cost of a synchronised launch that does no work (subtracted from every timed launch)."""
    fn = eng.fn("resample", "pool2", POOL_ROUND=1)
    import numpy as np
    dummy = cp.zeros(64, cp.float16)
    args = (dummy, dummy, np.int32(0), np.int32(0), np.int32(0), np.int32(0), np.int32(8))
    for _ in range(10):
        fn((1,), (32,), args)
    cuenv.sync()
    samples = []
    for _ in range(200):
        cuenv.sync()
        t0 = time.perf_counter()
        fn((1,), (32,), args)
        cuenv.sync()
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return samples[len(samples) // 2]


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    detail = "--detail" in sys.argv
    sizes = [a for a in sys.argv[2:] if not a.startswith("--")] or ["1920x1088"]
    from mlxdlss import topology as T

    with safe_open(str(WEIGHTS[which]), framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(name) for name in f.keys()}
    topo = T.infer_logical({k: tuple(v.shape) for k, v in weights.items()})
    eng = Engine(weights, topo)
    overhead = None

    for size in sizes:
        w, h = (int(v) for v in size.split("x"))
        feats = cp.asarray((torch.randn(h, w, 16, device="cuda") * 0.3).half())
        for _ in range(3):
            eng.forward(feats)
        cuenv.sync()
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            eng.forward(feats)
        cuenv.sync()
        total = (time.perf_counter() - t0) / reps * 1e3
        if overhead is None:
            overhead = empty_launch_overhead(eng)

        runs = 5
        eng.profile = {}
        for _ in range(runs):
            eng.forward(feats)
        profile, eng.profile = eng.profile, None
        launches = sum(len(v) for v in profile.values()) // runs
        by_kind = defaultdict(float)
        rows = []
        for label, values in profile.items():
            n = len(values) // runs
            ms = (sum(values) / runs - n * overhead) * 1e3
            by_kind[label.split()[0]] += ms
            rows.append((ms, n, label))
        gpu = sum(by_kind.values())
        print(f"== {which} {w}x{h}: wall {total:.2f} ms unsynchronised | {launches} launches | "
              f"GPU work {gpu:.2f} ms (empty synchronised launch = {overhead*1e6:.0f} us, subtracted)")
        for kind, ms in sorted(by_kind.items(), key=lambda kv: -kv[1]):
            print(f"   {kind:<14} {ms:7.3f} ms")
        if detail:
            for ms, n, label in sorted(rows, reverse=True)[:45]:
                print(f"      {ms:7.3f} ms  x{n:<2d} {label}")


if __name__ == "__main__":
    main()
