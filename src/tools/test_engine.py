"""Teacher-forced per-block checks and the end-to-end comparison of the Volta engine against the reference."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from vdlss import cuenv
from vdlss.cuenv import cp
from vdlss.engine import Engine, _gpu
from vdlss.refcap import ReferenceCapture, compare


def t(array) -> torch.Tensor:
    return torch.as_tensor(array, device="cuda").float()


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    width, height = (int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "640x360").split("x"))
    cap = ReferenceCapture(which, "reference")
    with torch.no_grad():
        cap.run(width, height)
    topo = cap.topology
    eng = Engine(cap.weights(), topo)
    blocks = cap.blocks
    print(f"model {which}: {topo.block_count} blocks, network extent {cap.geometry.network_width}x{cap.geometry.network_height}")

    print("-- teacher-forced blocks --")
    for block in topo.blocks:
        i = block.index
        rec = blocks.get(i)
        if rec is None or "in" not in rec:
            continue
        x = _gpu(rec["in"][0])
        if block.family in ("window", "downsample", "upsample") and block.channels >= 64:
            out = eng.window_block(i, x, publish=False, tag="t")
            compare(f"block {i:2d} {block.family:<10} C{block.channels} raw", t(out), rec["raw"][0])
        elif block.family in ("split", "split_transition"):
            out = eng.split_block(i, x)
            compare(f"block {i:2d} {block.family:<10} C512 out", t(out), rec["out"][0])
        elif block.family == "global":
            out = eng.global_block(i, x)
            compare(f"block {i:2d} global     C1024 out", t(out), rec["out"][0])
        if block.family == "downsample":
            raw = _gpu(rec["raw"][0])
            out = eng.downsample(i, raw, pad=i == topo.last_encoder_downsample)
            compare(f"block {i:2d} downsample transition", t(out), rec["_downsample_window_out"][0])
        if block.family == "upsample":
            stage = (32, 64, 128, 256).index(block.channels)
            skip_index = topo.encoder_stage(stage)[-2] if len(topo.encoder_stage(stage)) > 1 else None
            skip = _gpu(blocks[skip_index]["out"][0]) if skip_index is not None else _gpu(blocks[topo.encoder_stage(stage)[0]]["in"][0])
            merged = eng.upsample_input(i, _gpu(rec["_upsample_window_in"][0]), skip)
            compare(f"block {i:2d} upsample merge", t(merged), rec["in"][0])

    print("-- end to end --")
    feats = _gpu(cap.extra["features"][0])
    head = eng.forward(feats)
    cuenv.sync()
    ref_head = cap.extra["head"][0]
    compare("head (4 channels)", t(head), ref_head)

    from mlxdlss.composition import compose_head
    mine = compose_head(cap.geometry.crop(t(head).cpu().numpy()), cap.frame)
    ref = compose_head(cap.geometry.crop(ref_head.cpu().numpy()), cap.frame)
    d = np.abs(mine - ref)
    mse = float(np.mean((mine - ref) ** 2))
    effect = np.abs(ref - cap.frame).mean() * 255
    corr = np.corrcoef((mine - cap.frame).ravel(), (ref - cap.frame).ravel())[0, 1]
    print(f"  composed RGB vs reference: mean|d| {d.mean()*255:.3f}/255  max {d.max()*255:.1f}  PSNR {10*np.log10(1/max(mse,1e-12)):.1f} dB  "
          f"(effect {effect:.2f}/255, effect corr {corr:.4f})")

    reps = 10
    eng.forward(feats); cuenv.sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        eng.forward(feats)
    cuenv.sync()
    print(f"  forward at {cap.geometry.network_width}x{cap.geometry.network_height}: {(time.perf_counter() - t0) / reps * 1e3:.2f} ms")

    from PIL import Image
    out_dir = cuenv.ROOT / "build" / "ref"
    Image.fromarray((np.clip(mine, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out_dir / f"engine_{which}_{width}x{height}.png")
    Image.fromarray((np.clip(ref, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out_dir / f"reference_{which}_{width}x{height}.png")


if __name__ == "__main__":
    main()
