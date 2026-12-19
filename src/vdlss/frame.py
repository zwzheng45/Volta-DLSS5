"""Whole-frame prototype pipeline: packed colour in, packed result out, everything on the GPU.

    colour BGRA8 [Hp][Wp] -> prep -> features [Hn][Wn][16] -> network -> head -> compose -> packed result

The native runtime executes the same launches from an exported plan (see vdlss/export.py).
"""
from __future__ import annotations

import numpy as np

from .cuenv import cp
from .engine import Engine, Param

DEFAULT_BLEND_SCALE = 0.73974609375
OUT_DELTA10 = 0     # R10G10B10A2: result - colour, 512 = zero, 511 per unit
OUT_BGRA8 = 1       # the finished frame


def aligned_extent(extent: int) -> int:
    return (max(320, extent) + 63) // 64 * 64


class FramePipeline:
    def __init__(self, engine: Engine):
        self.eng = engine
        raw = engine.raw.get(f"block{engine.topo.post}.layer0.blend_scale")
        scale = float(raw.reshape(-1)[0]) if raw is not None else DEFAULT_BLEND_SCALE
        self.blend_scale = float(np.float16(scale))
        self.history_valid = False
        self.frame_index = 0

    def reset(self) -> None:
        self.history_valid = False
        self.frame_index = 0

    def process(self, color, *, temporal: str = "off", motion=None, intensity: float = 1.0, style: float = 0.0,
                tone: float = 1.0, structure: float = 1.0, out_mode: int = OUT_BGRA8, frame_index: int | None = None):
        """color: cupy uint32 [Hp][Wp] (BGRA8).  temporal: 'off' (independent frames), 'zero' or 'motion'."""
        eng = self.eng
        hp, wp = (int(v) for v in color.shape)
        hn, wn = aligned_extent(hp), aligned_extent(wp)
        if temporal == "motion" and motion is None:
            raise ValueError("temporal='motion' needs a motion field")
        use_history = temporal != "off" and self.history_valid
        mode = 0 if not use_history else (2 if temporal == "motion" else 1)
        index = self.frame_index if frame_index is None else frame_index
        source = eng.buf("input", (hp, wp), cp.uint32)
        if color is not source:
            source[...] = color
        field = eng._dummy
        if mode == 2:
            field = eng.buf("motion", (hp, wp, 2), cp.float32)
            if motion is not field:
                field[...] = motion
        feats = eng.buf("features", (hn, wn, 16))
        hist = eng.buf("history", (hp, wp, 4))
        eng._launch(f"prep mode{mode}", eng.fn("frame", "prep", PREP_MODE=mode), (-(-hn * wn // 256),), (256,),
                    (source, hist, field, feats, np.int32(hp), np.int32(wp), np.int32(hn), np.int32(wn),
                     Param("frame_index", np.int32(index)), Param("style", np.float32(style)), Param("tone", np.float32(tone)),
                     Param("structure", np.float32(structure))))
        head = eng.forward(feats)
        out = eng.buf("output", (hp, wp), cp.uint32)
        eng._launch(f"compose temporal{int(use_history)} out{out_mode}",
                    eng.fn("frame", "compose", COMPOSE_TEMPORAL=int(use_history), COMPOSE_OUT=out_mode), (-(-hp * wp // 256),), (256,),
                    (head, source, feats, hist, out, np.int32(hp), np.int32(wp), np.int32(wn),
                     Param("intensity", np.float32(intensity)), Param("blend_scale", np.float32(self.blend_scale))))
        self.history_valid = True
        self.frame_index = index + 1
        return out


def pack_bgra(rgb8: np.ndarray) -> np.ndarray:
    """uint8 [H][W][3] RGB -> uint32 [H][W] in B8G8R8A8 memory order."""
    rgb = rgb8.astype(np.uint32)
    return (rgb[..., 2] | (rgb[..., 1] << 8) | (rgb[..., 0] << 16) | np.uint32(0xFF000000)).astype(np.uint32)


def unpack_bgra(packed: np.ndarray) -> np.ndarray:
    """uint32 [H][W] -> uint8 [H][W][3] RGB."""
    return np.stack(((packed >> 16) & 255, (packed >> 8) & 255, packed & 255), axis=-1).astype(np.uint8)


def unpack_delta10(packed: np.ndarray) -> np.ndarray:
    """uint32 [H][W] -> float32 [H][W][3] (result - colour)."""
    channels = np.stack((packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023), axis=-1).astype(np.float32)
    return (channels - 512.0) / 511.0
