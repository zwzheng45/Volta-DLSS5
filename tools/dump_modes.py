"""Save input / first-frame result / temporal steady-state result (and zero-motion under a pan) as PNG crops."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from safetensors import safe_open

from vdlss import cuenv
from vdlss.cuenv import cp
from vdlss.engine import Engine
from vdlss.frame import OUT_BGRA8, FramePipeline, pack_bgra, unpack_bgra
from vdlss.refcap import TEST_IMAGE, WEIGHTS


def main() -> None:
    width, height = 1280, 720
    from mlxdlss import topology as T

    with safe_open(str(WEIGHTS["small"]), framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(name) for name in f.keys()}
    topo = T.infer_logical({k: tuple(v.shape) for k, v in weights.items()})
    pipe = FramePipeline(Engine(weights, topo))
    out_dir = cuenv.ROOT / "build" / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    source = Image.open(TEST_IMAGE).convert("RGB")
    scale = max((width + 96) / source.width, (height + 96) / source.height)
    big = np.asarray(source.resize((int(source.width * scale + 1), int(source.height * scale + 1)), Image.BILINEAR), dtype=np.uint8)

    def sequence(sx, sy, count=8):
        return [np.ascontiguousarray(big[k * sy : k * sy + height, k * sx : k * sx + width]) for k in range(count)]

    def last(frames8, temporal, motion_uv=None, **kw):
        pipe.reset()
        out = None
        for frame8 in frames8:
            motion = None
            if temporal == "motion":
                motion = cp.empty((height, width, 2), cp.float32)
                motion[..., 0] = motion_uv[0]; motion[..., 1] = motion_uv[1]
            out = pipe.process(cp.asarray(pack_bgra(frame8)), temporal=temporal, motion=motion, out_mode=OUT_BGRA8, **kw)
        return unpack_bgra(cp.asnumpy(out))

    static = sequence(0, 0)
    pan = sequence(12, 6)
    images = {
        "static_input": static[-1],
        "static_first": last(static, "off", frame_index=0),
        "static_temporal": last(static, "zero"),
        "pan_input": pan[-1],
        "pan_first": last(pan, "off", frame_index=0),
        "pan_zero": last(pan, "zero"),
        "pan_motion": last(pan, "motion", (12 / width, 6 / height)),
    }
    for name, image in images.items():
        Image.fromarray(image).save(out_dir / f"{name}.png")
    # side-by-side crops for a quick look
    for tag, names, box in (("static", ("static_input", "static_first", "static_temporal"), (420, 160, 840, 560)),
                            ("pan", ("pan_input", "pan_zero", "pan_motion"), (420, 160, 840, 560))):
        strip = np.concatenate([images[n][box[1]:box[3], box[0]:box[2]] for n in names], axis=1)
        Image.fromarray(strip).save(out_dir / f"strip_{tag}.png")
    whole = np.concatenate([images["static_input"], images["static_temporal"]], axis=1)
    Image.fromarray(whole).resize((1280, 360), Image.LANCZOS).save(out_dir / "overview.png")
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
