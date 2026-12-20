"""Finer E4M3 ablations: which publication points matter (probabilities vs the rest, exact vs 4-significant-bit)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "third_party" / "comfyui-dlss5-pre-rtx" / "examples" / "Screenshot_20260830_105338.png"
WEIGHTS = ROOT / "models" / "weights" / "dlssnr-small-weights-logical.safetensors"


def round4(value: torch.Tensor) -> torch.Tensor:
    """Round to 4 significant bits (RNE), no subnormal floor, no saturation."""
    v = value.float()
    a = v.abs().clamp_min(1e-30)
    e = torch.floor(torch.log2(a))
    step = torch.pow(2.0, e - 3)
    return (torch.round(v / step) * step).to(value.dtype)


@torch.no_grad()
def main() -> None:
    from mlxdlss import NeuralRenderingPipeline
    from mlxdlss import model as M
    from mlxdlss.composition import compose_head
    from mlxdlss.features import NetworkGeometry, make_features

    image = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float32) / 255.0
    geometry = NetworkGeometry.vendor_aligned(image.shape[1], image.shape[0])
    features = make_features(image, frame_index=0, geometry=geometry)
    pipe = NeuralRenderingPipeline.from_safetensors(WEIGHTS, device="cuda", precision="reference")

    def run() -> np.ndarray:
        return compose_head(geometry.crop(pipe.run_features(features)), image)

    base = run()
    exact = M.e4m3_round_trip
    softmax = M.vendor_approximate_softmax
    state = {"in_softmax": False, "outside": exact, "inside": exact}

    def dispatch(value):
        return (state["inside"] if state["in_softmax"] else state["outside"])(value)

    def wrapped_softmax(value):
        state["in_softmax"] = True
        try:
            return softmax(value)
        finally:
            state["in_softmax"] = False

    M.e4m3_round_trip = dispatch
    M.vendor_approximate_softmax = wrapped_softmax

    def report(tag):
        out = run()
        d = np.abs(out - base)
        mse = float(np.mean((out - base) ** 2))
        psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
        corr = np.corrcoef((out - image).ravel(), (base - image).ravel())[0, 1]
        bias = float((out - base).mean()) * 255
        print(f"  {tag:<52} mean|d| {d.mean()*255:6.3f}/255  max {d.max()*255:5.1f}  PSNR {psnr:5.1f} dB  corr {corr:.4f}  bias {bias:+.3f}")

    ident = lambda v: v  # noqa: E731
    print("=== E4M3 site ablations vs bit-faithful reference ===")
    for tag, outside, inside in (
        ("exact everywhere (sanity, must be 0)", exact, exact),
        ("none outside, exact on probabilities", ident, exact),
        ("exact outside, none on probabilities", exact, ident),
        ("round4 outside, exact on probabilities", round4, exact),
        ("round4 everywhere", round4, round4),
        ("exact outside, round4 on probabilities", exact, round4),
    ):
        state["outside"], state["inside"] = outside, inside
        report(tag)

    # probabilities: flush-to-zero threshold only (no mantissa rounding)
    def flush(value):
        return torch.where(value.abs() < 2.0**-10, torch.zeros_like(value), value)
    state["outside"], state["inside"] = ident, flush
    report("none outside, flush(<2^-10) on probabilities")
    state["outside"], state["inside"] = round4, flush
    report("round4 outside, flush(<2^-10) on probabilities")


if __name__ == "__main__":
    main()
