"""Temporal behaviour of the frame pipeline without engine motion vectors (the capture scenario).

Modes: 'indep' (independent frames, noise index advances), 'fixed' (independent, constant noise index),
'zero' (history at the same pixel), 'motion' (true motion, the reference for quality).
Static scene: frame-to-frame change of the output.  Pan: change after undoing the pan, and distance to 'motion'.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from safetensors import safe_open

from vdlss.cuenv import cp
from vdlss.engine import Engine
from vdlss.frame import OUT_DELTA10, FramePipeline, pack_bgra, unpack_delta10
from vdlss.refcap import TEST_IMAGE, WEIGHTS


def run(pipe: FramePipeline, frames8, mode: str, motion_uv):
    pipe.reset()
    outs = []
    for k, frame8 in enumerate(frames8):
        color = cp.asarray(pack_bgra(frame8))
        h, w = frame8.shape[:2]
        if mode == "indep":
            packed = pipe.process(color, out_mode=OUT_DELTA10)
        elif mode == "fixed":
            packed = pipe.process(color, out_mode=OUT_DELTA10, frame_index=0)
        elif mode == "zero":
            packed = pipe.process(color, temporal="zero", out_mode=OUT_DELTA10)
        else:
            motion = cp.empty((h, w, 2), cp.float32)
            motion[..., 0] = motion_uv[0]; motion[..., 1] = motion_uv[1]
            packed = pipe.process(color, temporal="motion", motion=motion, out_mode=OUT_DELTA10)
        outs.append(np.clip(frame8.astype(np.float32) / 255.0 + unpack_delta10(cp.asnumpy(packed)), 0, 1))
    return outs


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    width, height = (int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1280x720").split("x"))
    count = 8
    from mlxdlss import topology as T

    with safe_open(str(WEIGHTS[which]), framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(name) for name in f.keys()}
    topo = T.infer_logical({k: tuple(v.shape) for k, v in weights.items()})
    pipe = FramePipeline(Engine(weights, topo))

    source = Image.open(TEST_IMAGE).convert("RGB")
    scale = max((width + 96) / source.width, (height + 96) / source.height)
    big = np.asarray(source.resize((int(source.width * scale + 1), int(source.height * scale + 1)), Image.BILINEAR), dtype=np.uint8)

    for label, sx, sy in (("static", 0, 0), ("slow pan 1 px", 1, 0), ("pan 4x2 px", 4, 2), ("fast pan 12x6 px", 12, 6)):
        frames8 = [np.ascontiguousarray(big[k * sy : k * sy + height, k * sx : k * sx + width]) for k in range(count)]
        motion_uv = (sx / width, sy / height)
        results = {mode: run(pipe, frames8, mode, motion_uv) for mode in ("indep", "fixed", "zero", "motion")}
        inputs = [f.astype(np.float32) / 255.0 for f in frames8]
        print(f"== {label}")
        for mode, outs in results.items():
            # change between consecutive outputs after undoing the pan (the overlap region only)
            flicker = []
            for k in range(2, count):
                a = outs[k][: height - sy, : width - sx]
                b = outs[k - 1][sy:, sx:]
                ia = inputs[k][: height - sy, : width - sx]
                ib = inputs[k - 1][sy:, sx:]
                flicker.append(np.abs((a - ia) - (b - ib)).mean() * 255)     # change of the *effect*
            to_motion = np.mean([np.abs(outs[k] - results["motion"][k]).mean() * 255 for k in range(2, count)])
            effect = np.mean([np.abs(outs[k] - inputs[k]).mean() * 255 for k in range(2, count)])
            print(f"   {mode:<7} effect {effect:5.2f}/255   frame-to-frame change of the effect {np.mean(flicker):.3f}/255   distance to true-motion result {to_motion:.3f}/255")


if __name__ == "__main__":
    main()
