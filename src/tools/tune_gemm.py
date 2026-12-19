"""Measure the tile shape (MA, NB) and K split of every dense-layer shape of a network extent.

    python tune_gemm.py small 1920x1088 1280x768 ...

The winners go to src/vdlss/gemm_tuning.json (merged with what is already there).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safetensors import safe_open

from vdlss import tune
from vdlss.engine import Engine
from vdlss.refcap import WEIGHTS


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    sizes = sys.argv[2:] or ["1920x1088"]
    from mlxdlss import topology as T

    with safe_open(str(WEIGHTS[which]), framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(name) for name in f.keys()}
    topo = T.infer_logical({k: tuple(v.shape) for k, v in weights.items()})
    eng = Engine(weights, topo, gemm_tuning={})
    for size in sizes:
        w, h = (int(v) for v in size.split("x"))
        print(f"== {which} {w}x{h}")
        saved = tune.tune(eng, h, w)
        print(f"   total saved against the rule of thumb: {saved:.2f} ms per frame")


if __name__ == "__main__":
    main()
