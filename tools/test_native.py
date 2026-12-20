"""Native runtime (vdcli + pack) against the Python prototype on the test screenshot."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from safetensors import safe_open

from vdlss import cuenv
from vdlss.cuenv import cp
from vdlss.engine import Engine
from vdlss.frame import OUT_BGRA8, OUT_DELTA10, FramePipeline, pack_bgra, unpack_bgra
from vdlss.refcap import TEST_IMAGE, WEIGHTS


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    width, height = (int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1920x1080").split("x"))
    pack = cuenv.ROOT / "build" / "packs" / f"vdlss_{which}.pack"
    exe = cuenv.ROOT / "build" / "native" / "vdcli.exe"
    work = cuenv.ROOT / "build" / "native" / "test"
    work.mkdir(parents=True, exist_ok=True)

    image = Image.open(TEST_IMAGE).convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.BILINEAR)
    rgb8 = np.asarray(image, dtype=np.uint8)
    packed = pack_bgra(rgb8)
    (work / "input.bgra").write_bytes(packed.tobytes())

    from mlxdlss import topology as T

    with safe_open(str(WEIGHTS[which]), framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(name) for name in f.keys()}
    topo = T.infer_logical({k: tuple(v.shape) for k, v in weights.items()})
    pipe = FramePipeline(Engine(weights, topo))

    for label, temporal, out_mode, frames in (("single frame, BGRA8", 0, OUT_BGRA8, 1), ("single frame, delta10", 0, OUT_DELTA10, 1),
                                               ("zero-motion history, 5 frames, BGRA8", 1, OUT_BGRA8, 5)):
        out_file = work / "output.bin"
        result = subprocess.run([str(exe), str(pack), str(width), str(height), str(work / "input.bgra"), str(out_file),
                                 str(temporal), str(out_mode), str(frames)], capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(result.stdout + result.stderr)
        native = np.frombuffer(out_file.read_bytes(), dtype=np.uint32).reshape(height, width)
        pipe.reset()
        mine = None
        for _ in range(frames):
            mine = cp.asnumpy(pipe.process(cp.asarray(packed), temporal="zero" if temporal else "off", out_mode=out_mode))
        same = float((native == mine).mean()) * 100
        if out_mode == OUT_BGRA8:
            d = np.abs(unpack_bgra(native).astype(np.int32) - unpack_bgra(mine).astype(np.int32))
            print(f"  {label:<40} identical pixels {same:6.2f}%   max channel difference {d.max()}/255")
        else:
            print(f"  {label:<40} identical pixels {same:6.2f}%")
    print(result.stdout.strip().splitlines()[-1])
    Image.fromarray(unpack_bgra(native)).save(work / "native_output.png")


if __name__ == "__main__":
    main()
