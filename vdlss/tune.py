"""Measured kernel and tile shape of every dense-layer shape of a network extent.

Two kernels run the dense layers: gemm16 (shared-memory tiles, needs K % 32 == 0 and N % 64 == 0) and gemm (register
tiles over operand-B fragments).  A layer that suits gemm16 is tried with gemm as well: gemm is faster for many
layers with few rows, in the deep stages.

A candidate is timed the way the runtime executes a plan: as part of a CUDA graph, on the device.  Timed from the
host, launch by launch, the many layers that need less device time than a launch costs all look alike, and the
table that comes out is slower inside a graph.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .cuenv import cp
from .engine import GEMM_TUNING_FILE, Engine

TILES = [(4, 4), (4, 2), (2, 4), (2, 2), (2, 8), (1, 8), (1, 4), (4, 1), (2, 1), (1, 2)]
SPLITS = [1, 2, 4, 8]
MAX_SHARED = 48 * 1024

CTA16_TILES = [
    (128, 128, 32, 2, 4),
    (128, 128, 64, 2, 4),
    (64, 128, 32, 2, 4),
    (64, 128, 64, 2, 4),
    (64, 64, 32, 2, 2),
    (64, 64, 64, 2, 2),
    (128, 64, 32, 4, 2),
    (64, 192, 32, 2, 3),
]

# A layer that suits gemm16 needs a second copy of its weight to run with gemm.  gemm has to win by this share of the
# time, and by this many microseconds for every MiB of that copy (without the second condition the five default
# plans carry 94 MiB more weights and gain at most 0.05 ms per frame).
GEMM_MARGIN = 0.03
GEMM_US_PER_MIB = 1.0
GRAPH_CALLS = 24
ROUNDS = 5

_BUSY = cp.RawKernel(r'''
extern "C" __global__ void busy(float* out, int iterations)
{
    float s = (float)threadIdx.x;
    for (int i = 0; i < iterations; i++) s = s * 1.0000001f + 1e-7f;
    if (s == 12345.0f) out[0] = s;
}''', "busy")


def candidates(m: int, k: int, n: int):
    """gemm16 candidates (six numbers) where the shape suits it, then gemm candidates (three numbers)."""
    if k % 32 == 0 and n % 64 == 0:
        for bm, bn, bk, wm, wn in CTA16_TILES:
            if n % bn != 0 or k % bk != 0:
                continue
            for ks in (1, 2, 4):
                if k % (bk * ks) != 0:
                    continue
                if ks > 1 and (m * n * ks > 16 * 1024 * 1024 or m > 4096):
                    continue
                yield (bm, bn, bk, wm, wn, ks)
    for ma, nb in TILES:
        if (n // 8) % nb:
            continue
        for ks in SPLITS:
            if (ma * nb) % ks or (k // 16) < ks * 2 or ks * ma * nb * 512 > MAX_SHARED:
                continue
            yield (ma, nb, ks)


def choose(results: list[tuple[float, tuple]], weight_mib: float) -> tuple[float, tuple]:
    """The fastest candidate, unless it is a gemm candidate that does not beat the fastest gemm16 candidate by
    GEMM_MARGIN and GEMM_US_PER_MIB: then that gemm16 candidate."""
    results = sorted(results)
    best = results[0]
    best16 = next((r for r in results if len(r[1]) == 6), None)
    if best16 is None or len(best[1]) == 6:
        return best
    gain = best16[0] - best[0]
    return best if gain >= best16[0] * GEMM_MARGIN and gain >= weight_mib * GEMM_US_PER_MIB else best16


def _measure(stream, call) -> float:
    """Device microseconds per call, with GRAPH_CALLS calls in one CUDA graph.  The graph is queued behind a kernel
    that keeps the device busy, so that it starts the moment that kernel ends."""
    for _ in range(3):
        call()
    stream.synchronize()
    stream.begin_capture()
    try:
        for _ in range(GRAPH_CALLS):
            call()
    finally:
        graph = stream.end_capture()
    graph.launch(stream)
    stream.synchronize()
    sink = cp.zeros(16, cp.float32)
    best = float("inf")
    for _ in range(ROUNDS):
        start, end = cp.cuda.Event(), cp.cuda.Event()
        _BUSY((640,), (256,), (sink, np.int32(60000)))
        start.record(stream)
        graph.launch(stream)
        end.record(stream)
        end.synchronize()
        best = min(best, cp.cuda.get_elapsed_time(start, end) / GRAPH_CALLS * 1e3)
    return best


def load_table() -> dict[str, list[int]]:
    return json.loads(GEMM_TUNING_FILE.read_text(encoding="utf-8")) if GEMM_TUNING_FILE.exists() else {}


def tune(eng: Engine, hn: int, wn: int, *, verbose: bool = True, only_missing: bool = False) -> float:
    """Tunes every dense-layer shape of the network extent, stores the winners in the engine and the JSON table.
    Returns the per-frame saving against the rule of thumb (ms)."""
    table = load_table()
    saved_tuning = dict(eng.gemm_tuning)
    saved = 0.0
    stream = cp.cuda.Stream(non_blocking=True)      # graphs cannot be captured on the default stream
    with stream:
        feats = cp.asarray((torch.randn(hn, wn, 16, device="cuda") * 0.3).half())
        torch.cuda.synchronize()
        eng.gemm_log = []
        eng.forward(feats)
        stream.synchronize()
        log, eng.gemm_log = eng.gemm_log, None
        shapes: dict[tuple[int, int, int], list] = {}
        for call in log:
            a, n = call[1], call[3]
            m = 1
            for v in a.shape[:-1]:
                m *= int(v)
            shapes.setdefault((m, int(a.shape[-1]), n), []).append(call)
        for key, calls in sorted(shapes.items(), key=lambda kv: -kv[0][0]):
            m, k, n = key
            name = f"{m},{k},{n}"
            if only_missing and len(table.get(name, ())) in ((3, 6) if k % 32 == 0 and n % 64 == 0 else (3,)):
                continue
            eng.gemm_tuning.pop(key, None)
            default = eng.gemm_config(m, k, n)
            layer, a, weight, _n, res, act, rnd = calls[0]
            results = []
            for cand in dict.fromkeys([*candidates(m, k, n), default]):
                eng.gemm_tuning[key] = cand
                try:
                    results.append((_measure(stream, lambda: eng.gemm(layer, a, weight, n, res=res, act=act, rnd=rnd)), cand))
                except Exception as exc:  # a variant that cannot launch (registers, shared memory)
                    if stream.is_capturing():
                        stream.end_capture()
                    if verbose:
                        print(f"      {cand}: {type(exc).__name__} {str(exc)[:80]}")
            base = next((us for us, cand in results if cand == default), float("nan"))
            best_us, best = choose(results, k * n * 2 / 2**20)
            eng.gemm_tuning[key] = best
            table[name] = list(best)
            saved += (base - best_us) * len(calls) / 1e3
            if verbose:
                top = "  ".join(f"{'/'.join(str(x) for x in c)}:{us:.1f}" for us, c in sorted(results)[:3])
                print(f"   M{m:<7} K{k:<5} N{n:<5} x{len(calls):<2} rule {'/'.join(str(x) for x in default)} {base:.1f} us"
                      f" -> {'/'.join(str(x) for x in best)} {best_us:.1f} us   [{top}]")
    for key, value in saved_tuning.items():
        eng.gemm_tuning.setdefault(key, value)
    eng._buffers.pop("gemm16_ks", None)     # sized for the largest split-K candidate: the plans need less
    GEMM_TUNING_FILE.write_text(json.dumps(dict(sorted(table.items())), indent=0), encoding="utf-8")
    return saved
