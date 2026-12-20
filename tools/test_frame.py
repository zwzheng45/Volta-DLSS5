"""Whole-frame checks of the GPU pipeline against the reference pipeline (single frame and temporal)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from vdlss import cuenv
from vdlss.cuenv import cp
from vdlss.engine import Engine
from vdlss.frame import OUT_BGRA8, OUT_DELTA10, FramePipeline, network_extent, pack_bgra, unpack_bgra, unpack_delta10
from vdlss.refcap import TEST_IMAGE, WEIGHTS, use_project_extent


def psnr(a: np.ndarray, b: np.ndarray) -> str:
    d = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    return f"mean|d| {d.mean()*255:.3f}/255  max {d.max()*255:.1f}  PSNR {10*np.log10(1/max(mse, 1e-12)):.1f} dB"


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    width, height = (int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "640x360").split("x"))
    frames_n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    from mlxdlss import NeuralRenderingPipeline
    from mlxdlss.features import NetworkGeometry, make_features
    from mlxdlss.temporal import TemporalOptions, TemporalSession

    use_project_extent()
    ref = NeuralRenderingPipeline.from_safetensors(WEIGHTS[which], device="cuda", precision="reference")
    weights = {name: ref.model.weight(name).float() for name in ref.model._weight_attributes}
    eng = Engine(weights, ref.topology)
    pipe = FramePipeline(eng)
    print(f"model {which}, blend scale {pipe.blend_scale}")

    # a pan across the test screenshot: frame k is the crop shifted by (4k, 2k) pixels
    source = Image.open(TEST_IMAGE).convert("RGB")
    scale = max((width + 64) / source.width, (height + 64) / source.height)
    big = np.asarray(source.resize((int(source.width * scale + 1), int(source.height * scale + 1)), Image.BILINEAR), dtype=np.uint8)
    step_x, step_y = 4, 2
    frames8 = [np.ascontiguousarray(big[k * step_y : k * step_y + height, k * step_x : k * step_x + width]) for k in range(frames_n)]

    # ---- features ---------------------------------------------------------------------------------
    frame = frames8[0].astype(np.float32) / 255.0
    geometry = NetworkGeometry.vendor_aligned(width, height)
    want = make_features(frame, frame_index=3, geometry=geometry)
    color = cp.asarray(pack_bgra(frames8[0]))
    pipe.process(color, frame_index=3)
    got = cp.asnumpy(eng.buf("features", (geometry.network_height, geometry.network_width, 16))).astype(np.float32)
    for name, sl in (("noise", slice(0, 3)), ("colour", slice(4, 10)), ("controls", slice(10, 16)), ("one", slice(3, 4))):
        same = float((got[..., sl] == want[..., sl]).mean()) * 100
        print(f"  features {name:<9} identical {same:6.2f}%  max|d| {np.abs(got[..., sl] - want[..., sl]).max():.3e}")

    # ---- single frame -----------------------------------------------------------------------------
    with torch.no_grad():
        want_image = ref.enhance(frame, frame_index=0).image
    pipe.reset()
    result = cp.asnumpy(pipe.process(color, out_mode=OUT_BGRA8, frame_index=0))
    mine = unpack_bgra(result).astype(np.float32) / 255.0
    want8 = np.round(np.clip(want_image, 0, 1) * 255) / 255.0
    print(f"  single frame, BGRA8 result vs reference: {psnr(mine, want8)}")
    pipe.reset()
    delta = unpack_delta10(cp.asnumpy(pipe.process(color, out_mode=OUT_DELTA10, frame_index=0)))
    print(f"  single frame, delta10 result vs reference: {psnr(np.clip(frame + delta, 0, 1), np.clip(want_image, 0, 1))}")

    # ---- temporal, zero motion ---------------------------------------------------------------------
    for label, temporal, motion_uv in (("zero motion", "zero", None), ("true pan motion", "motion", (step_x / width, step_y / height))):
        session = TemporalSession(ref, options=TemporalOptions(), motion="zero")
        pipe.reset()
        print(f"  temporal ({label}):")
        for k, frame8 in enumerate(frames8):
            f = frame8.astype(np.float32) / 255.0
            motion_np = None
            if motion_uv is not None:
                motion_np = np.empty((height, width, 2), np.float32)
                motion_np[..., 0] = -motion_uv[0]; motion_np[..., 1] = -motion_uv[1]
                # frame k shows the big image at offset (4k, 2k): content moved left/up, history lies to the right/down
                motion_np = -motion_np
            with torch.no_grad():
                want_t = session.process(f, motion=motion_np)
            motion_gpu = cp.asarray(motion_np) if motion_np is not None else None
            out = cp.asnumpy(pipe.process(cp.asarray(pack_bgra(frame8)), temporal=temporal, motion=motion_gpu, out_mode=OUT_BGRA8))
            mine_t = unpack_bgra(out).astype(np.float32) / 255.0
            want_t8 = np.round(np.clip(want_t, 0, 1) * 255) / 255.0
            print(f"    frame {k}: {psnr(mine_t, want_t8)}   | effect {np.abs(want_t8 - f).mean()*255:.2f}/255")

    # ---- timing ------------------------------------------------------------------------------------
    pipe.reset()
    for _ in range(3):
        pipe.process(color, temporal="zero")
    cuenv.sync()
    t0 = time.perf_counter()
    reps = 20
    for _ in range(reps):
        pipe.process(color, temporal="zero")
    cuenv.sync()
    print(f"  whole frame at {width}x{height} (network {'x'.join(str(v) for v in network_extent(width, height))}): "
          f"{(time.perf_counter() - t0) / reps * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
