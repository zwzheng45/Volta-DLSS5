"""Capture per-block inputs/outputs of the MLX-DLSS PyTorch reference (teacher-forcing oracle)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEST_IMAGE = ROOT / "third_party" / "comfyui-dlss5-pre-rtx" / "examples" / "Screenshot_20260830_105338.png"
WEIGHTS = {
    "small": ROOT / "models" / "weights" / "dlssnr-small-weights-logical.safetensors",
    "ht": ROOT / "models" / "weights" / "dlssnr-weights-logical.safetensors",
}


def use_project_extent(extent=None) -> None:
    """The reference picks its network extent by rounding each axis up to a multiple of 64.  This makes it pick
    this project's instead (vdlss.frame.network_extent unless another rule is given), wherever it picks one."""
    from mlxdlss.features import NetworkGeometry

    if extent is None:
        from .frame import network_extent as extent

    def project_aligned(cls, width: int, height: int):
        wn, hn = extent(width, height)
        return cls(width, height, wn, hn)

    NetworkGeometry.vendor_aligned = classmethod(project_aligned)


def load_test_frame(width: int, height: int) -> np.ndarray:
    image = Image.open(TEST_IMAGE).convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


class ReferenceCapture:
    """Runs the reference once and keeps, per block, its input, raw (unpublished) and final output."""

    def __init__(self, which: str = "small", precision: str = "reference"):
        from mlxdlss import NeuralRenderingPipeline
        from mlxdlss import model as M

        self.M = M
        use_project_extent()
        self.pipe = NeuralRenderingPipeline.from_safetensors(WEIGHTS[which], device="cuda", precision=precision)
        self.model = self.pipe.model
        self.topology = self.pipe.topology
        self.blocks: dict[int, dict[str, torch.Tensor]] = {}
        self.extra: dict[str, torch.Tensor] = {}
        self._current: int | None = None
        self._install()

    def weights(self) -> dict[str, torch.Tensor]:
        return {name: self.model.weight(name).float() for name in self.model._weight_attributes}

    def _install(self) -> None:
        M, model = self.M, self.model

        def wrap_method(name: str, index_position: int):
            original = getattr(model, name)

            def hooked(*args, **kwargs):
                index = int(args[index_position])
                outer = self._current
                self._current = index
                record = self.blocks.setdefault(index, {})
                if name in ("_window", "_split_window", "_global"):
                    record["in"] = args[0].detach().float().clone()
                out = original(*args, **kwargs)
                if name in ("_window", "_split_window", "_global"):
                    record["out"] = out.detach().float().clone()
                else:
                    record[name + "_out"] = out.detach().float().clone()
                    record[name + "_in"] = args[0].detach().float().clone()
                self._current = outer
                return out

            setattr(model, name, hooked)

        wrap_method("_window", 1)
        wrap_method("_split_window", 1)
        wrap_method("_global", 1)
        wrap_method("_downsample_window", 1)
        wrap_method("_upsample_window", 2)

        def wrap_function(name: str):
            original = getattr(M, name)

            def hooked(*args, **kwargs):
                out = original(*args, **kwargs)
                if self._current is not None:
                    self.blocks.setdefault(self._current, {})["raw"] = out.detach().float().clone()
                return out

            setattr(M, name, hooked)

        for name in ("window_block", "branched_window_block", "split_window_block", "global_block"):
            wrap_function(name)

    @torch.no_grad()
    def run(self, width: int, height: int, frame_index: int = 0) -> None:
        from mlxdlss.features import NetworkGeometry, make_features

        self.frame = load_test_frame(width, height)
        self.geometry = NetworkGeometry.vendor_aligned(width, height)
        self.features = make_features(self.frame, frame_index=frame_index, geometry=self.geometry)
        tensor = torch.from_numpy(self.features[None]).to("cuda", self.pipe.dtype)
        self.extra["features"] = tensor.float().clone()
        self.extra["head"] = self.model(tensor).detach().float().clone()


def compare(tag: str, got: torch.Tensor, want: torch.Tensor) -> float:
    got = got.float(); want = want.float()
    err = (got - want).abs()
    scale = float(want.abs().mean())
    rel = float(err.mean()) / max(scale, 1e-12)
    exact = float((got == want).float().mean())
    print(f"  {tag:<34} rel {rel:.3e}  max|d| {float(err.max()):.3e}  mean|ref| {scale:.3e}  identical {exact*100:5.1f}%")
    return rel
