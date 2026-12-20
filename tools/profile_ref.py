"""Steady-state timing + per-block profile of the MLX-DLSS PyTorch reference on this GPU.

Usage: python profile_ref.py [small|ht] [fast|reference] [WxH ...]
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "third_party" / "comfyui-dlss5-pre-rtx" / "examples" / "Screenshot_20260830_105338.png"
WEIGHTS = {
    "small": ROOT / "models" / "weights" / "dlssnr-small-weights-logical.safetensors",
    "ht": ROOT / "models" / "weights" / "dlssnr-weights-logical.safetensors",
}


def sync() -> None:
    torch.cuda.synchronize()


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    precision = sys.argv[2] if len(sys.argv) > 2 else "fast"
    sizes = sys.argv[3:] or ["1920x1080", "1600x900", "1280x720"]

    from mlxdlss import NeuralRenderingPipeline
    from mlxdlss import model as M
    from mlxdlss.features import NetworkGeometry, make_features

    pipe = NeuralRenderingPipeline.from_safetensors(WEIGHTS[which], device="cuda", precision=precision)
    model = pipe.model
    topo = pipe.topology
    print(f"model={which} precision={precision} blocks={topo.block_count} chunk_tokens={M.CHUNK_TOKENS}")

    image = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float32) / 255.0

    # per-block timers
    acc: dict[str, float] = defaultdict(float)
    enabled = {"on": False}

    def wrap(name: str):
        original = getattr(model, name)

        def timed(*args, **kwargs):
            if not enabled["on"]:
                return original(*args, **kwargs)
            index = args[-1] if name != "_window" else args[1]
            if name in ("_downsample_window", "_upsample_window"):
                index = args[-1] if isinstance(args[-1], int) else kwargs.get("index", args[-1])
            sync()
            t0 = time.perf_counter()
            out = original(*args, **kwargs)
            sync()
            block = topo.block(int(index))
            acc[f"{int(index):02d} {block.family:<16} C{block.channels}"] += time.perf_counter() - t0
            return out

        setattr(model, name, timed)

    for size in sizes:
        width, height = (int(v) for v in size.lower().split("x"))
        frame = np.asarray(Image.fromarray((image * 255).astype(np.uint8)).resize((width, height), Image.BILINEAR), dtype=np.float32) / 255.0
        geometry = NetworkGeometry.vendor_aligned(width, height)
        features = make_features(frame, frame_index=0, geometry=geometry)
        tensor = torch.from_numpy(features[None]).to("cuda", pipe.dtype)
        with torch.no_grad():
            for _ in range(2):
                model(tensor)
            sync()
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                model(tensor)
                sync()
                times.append(time.perf_counter() - t0)
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"\n== {size} -> network {geometry.network_width}x{geometry.network_height}: "
              f"steady-state {min(times)*1e3:.1f} ms (median {sorted(times)[2]*1e3:.1f}), peak mem {peak:.2f} GiB")

    # per-block breakdown at the first size (wrapping after the totals so they are unperturbed)
    for name in ("_window", "_split_window", "_global"):
        wrap(name)
    size = sizes[0]
    width, height = (int(v) for v in size.lower().split("x"))
    frame = np.asarray(Image.fromarray((image * 255).astype(np.uint8)).resize((width, height), Image.BILINEAR), dtype=np.float32) / 255.0
    geometry = NetworkGeometry.vendor_aligned(width, height)
    tensor = torch.from_numpy(make_features(frame, frame_index=0, geometry=geometry)[None]).to("cuda", pipe.dtype)
    enabled["on"] = True
    runs = 3
    with torch.no_grad():
        for _ in range(runs):
            model(tensor)
    print(f"\nper-block (ms, mean of {runs}) at {size}:")
    total = 0.0
    for key in sorted(acc):
        ms = acc[key] / runs * 1e3
        total += ms
        print(f"  {key}: {ms:8.2f}")
    print(f"  sum of blocks: {total:.1f} ms")


if __name__ == "__main__":
    main()
