"""Measured tile shape (MA, NB) and K split of every dense-layer shape of a network extent."""
from __future__ import annotations

import json
import time

import torch

from . import cuenv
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


def candidates(m: int, k: int, n: int):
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
        return
    for ma, nb in TILES:
        if (n // 8) % nb:
            continue
        for ks in SPLITS:
            if (ma * nb) % ks or (k // 16) < ks * 2 or ks * ma * nb * 512 > MAX_SHARED:
                continue
            yield (ma, nb, ks)


def _measure(eng: Engine, call, reps: int) -> float:
    name, a, weight, n, res, act, rnd = call
    for _ in range(3):
        eng.gemm(name, a, weight, n, res=res, act=act, rnd=rnd)
    cuenv.sync()
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            eng.gemm(name, a, weight, n, res=res, act=act, rnd=rnd)
        cuenv.sync()
        best = min(best, (time.perf_counter() - t0) / reps * 1e3)
    return best


def load_table() -> dict[str, list[int]]:
    return json.loads(GEMM_TUNING_FILE.read_text(encoding="utf-8")) if GEMM_TUNING_FILE.exists() else {}


def tune(eng: Engine, hn: int, wn: int, *, verbose: bool = True, only_missing: bool = False) -> float:
    """Tunes every dense-layer shape of the network extent, stores the winners in the engine and the JSON table.
    Returns the per-frame saving against the rule of thumb (ms)."""
    table = load_table()
    feats = cp.asarray((torch.randn(hn, wn, 16, device="cuda") * 0.3).half())
    saved_tuning = dict(eng.gemm_tuning)
    eng.gemm_log = []
    eng.forward(feats)
    cuenv.sync()
    log, eng.gemm_log = eng.gemm_log, None
    shapes: dict[tuple[int, int, int], list] = {}
    for call in log:
        a, n = call[1], call[3]
        m = 1
        for v in a.shape[:-1]:
            m *= int(v)
        shapes.setdefault((m, int(a.shape[-1]), n), []).append(call)
    saved = 0.0
    for key, calls in sorted(shapes.items(), key=lambda kv: -kv[0][0]):
        m, k, n = key
        if only_missing and f"{m},{k},{n}" in table:
            want_len = 6 if (k % 32 == 0 and n % 64 == 0) else 3
            if len(table[f"{m},{k},{n}"]) == want_len:
                continue
        eng.gemm_tuning.pop(key, None)
        default = eng.gemm_config(m, k, n)
        results = []
        for cand in candidates(m, k, n):
            eng.gemm_tuning[key] = cand
            try:
                results.append((_measure(eng, calls[0], 20), cand))
            except Exception as exc:  # a variant that cannot launch (registers, shared memory)
                if verbose:
                    print(f"      {cand}: {type(exc).__name__} {str(exc)[:80]}")
        results.sort()
        base = next((ms for ms, cand in results if cand == default), float("nan"))
        best_ms, best = results[0]
        eng.gemm_tuning[key] = best
        table[f"{m},{k},{n}"] = list(best)
        saved += (base - best_ms) * len(calls)
        if verbose:
            top = "  ".join(f"{'/'.join(str(x) for x in c)}:{ms:.3f}" for ms, c in results[:3])
            print(f"   M{m:<7} K{k:<5} N{n:<5} x{len(calls):<2} rule {default} {base:.3f} ms -> best {best} {best_ms:.3f} ms   [{top}]")
    for key, value in saved_tuning.items():
        eng.gemm_tuning.setdefault(key, value)
    GEMM_TUNING_FILE.write_text(json.dumps(dict(sorted(table.items())), indent=0), encoding="utf-8")
    return saved
