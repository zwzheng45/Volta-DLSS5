"""Numerics experiments on the reference: which of the vendor's rounding points matter, weight statistics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "third_party" / "comfyui-dlss5-pre-rtx" / "examples" / "Screenshot_20260830_105338.png"
WEIGHTS = ROOT / "models" / "weights" / "dlssnr-small-weights-logical.safetensors"


def stats() -> None:
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        names = sorted(f.keys(), key=lambda n: (int(n.split(".")[0][5:]), n))
        tensors = {n: f.get_tensor(n).float() for n in names}
    print("=== tensors of block 0, 1, 3, 9, 11, 19, 30 ===")
    for n in names:
        b = int(n.split(".")[0][5:])
        if b in (0, 1, 3, 9, 11, 19, 30):
            t = tensors[n]
            print(f"  {n:<48} {str(tuple(t.shape)):<22} min {float(t.min()):+9.4f} max {float(t.max()):+9.4f} mean|.| {float(t.abs().mean()):.4f}")
    print("=== per-block attention scale / bias range / cos ranges ===")
    blocks = sorted({int(n.split(".")[0][5:]) for n in names})
    for b in blocks:
        scale = [tensors[n] for n in names if n.startswith(f"block{b}.") and n.endswith("attn_scale")]
        bias = [tensors[n] for n in names if n.startswith(f"block{b}.") and n.endswith("attn_bias")]
        cos = [(n.split(".", 1)[1], tensors[n]) for n in names if n.startswith(f"block{b}.") and ("cos" in n or n.endswith(".sin") or "sin" in n.split(".")[-1])]
        line = f"  block {b:2d}:"
        if scale:
            s = scale[0].reshape(-1)
            line += f" scale[{s.numel()}] {float(s.min()):.3f}..{float(s.max()):.3f}"
        if bias:
            line += f" bias {float(bias[0].min()):+.2f}..{float(bias[0].max()):+.2f}"
        for name, t in cos:
            line += f" | {name.split('.')[-1]} {float(t.min()):+.3f}..{float(t.max()):+.3f}"
        print(line)


def ablation() -> None:
    from mlxdlss import NeuralRenderingPipeline
    from mlxdlss import model as M
    from mlxdlss.composition import compose_head
    from mlxdlss.features import NetworkGeometry, make_features

    image = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float32) / 255.0
    geometry = NetworkGeometry.vendor_aligned(image.shape[1], image.shape[0])
    features = make_features(image, frame_index=0, geometry=geometry)
    pipe = NeuralRenderingPipeline.from_safetensors(WEIGHTS, device="cuda", precision="reference")

    def run() -> np.ndarray:
        head = geometry.crop(pipe.run_features(features))
        return compose_head(head, image)

    base = run()
    original_e4m3 = M.e4m3_round_trip
    original_norm = M.vendor_cosine_normalize
    original_gate = M.quadratic_gate_activation

    def psnr(a, b):
        mse = float(np.mean((a - b) ** 2))
        return 10 * np.log10(1.0 / max(mse, 1e-12))

    def report(tag, out):
        d = np.abs(out - base)
        eff = np.abs(base - image)
        print(f"  {tag:<46} mean|d| {d.mean()*255:6.3f}/255  max {d.max()*255:6.1f}  PSNR {psnr(out, base):5.1f} dB   "
              f"(effect mean {eff.mean()*255:.2f}/255, corr of effect {np.corrcoef((out-image).ravel(), (base-image).ravel())[0,1]:.4f})")

    print("=== ablations vs bit-faithful reference (1080p test frame) ===")
    M.e4m3_round_trip = lambda v: v.clamp(-448, 448)
    report("no E4M3 rounding (saturate only)", run())
    M.e4m3_round_trip = lambda v: v
    report("no E4M3 rounding, no saturation", run())
    M.e4m3_round_trip = original_e4m3

    def simple_norm(value):
        half = value.float()
        n = half.square().sum(dim=-1, keepdim=True).clamp_min(M.COSINE_NORM_FLOOR)
        return (half * n.rsqrt()).to(value.dtype)
    M.vendor_cosine_normalize = simple_norm
    report("plain float cosine normalisation", run())
    M.vendor_cosine_normalize = original_norm

    def plain_gate(value):
        c = value.clamp(-4, 4)
        return value * (c * (c.abs() * -0.055908203125 + 0.447265625) + 0.89453125)
    M.quadratic_gate_activation = plain_gate
    report("plain float quadratic gate", run())
    M.quadratic_gate_activation = original_gate

    # everything relaxed at once
    M.e4m3_round_trip = lambda v: v
    M.vendor_cosine_normalize = simple_norm
    M.quadratic_gate_activation = plain_gate
    report("all three relaxed", run())
    M.e4m3_round_trip = original_e4m3
    M.vendor_cosine_normalize = original_norm
    M.quadratic_gate_activation = original_gate

    # noise sensitivity: a different frame index is the natural scale of "harmless" variation
    features2 = make_features(image, frame_index=1, geometry=geometry)
    head = geometry.crop(pipe.run_features(features2))
    report("reference with frame_index=1 (noise change only)", compose_head(head, image))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("stats", "all"):
        stats()
    if which in ("ablation", "all"):
        with torch.no_grad():
            ablation()
