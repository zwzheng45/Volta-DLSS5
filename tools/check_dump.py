"""Numeric check of a voltanr --dump: downscale and composite on the display adapter against NumPy."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def bgra(path: Path, w: int, h: int) -> np.ndarray:
    """-> float32 [h][w][3] RGB in [0, 1]"""
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8).reshape(h, w, 4)
    return raw[..., [2, 1, 0]].astype(np.float32) / 255.0


def upsample_bilinear(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = image.shape[:2]
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * h / out_h - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * w / out_w - 0.5
    y0 = np.floor(ys).astype(np.int64); x0 = np.floor(xs).astype(np.int64)
    ty = (ys - y0)[:, None, None]; tx = (xs - x0)[None, :, None]
    y0c = np.clip(y0, 0, h - 1); y1c = np.clip(y0 + 1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1); x1c = np.clip(x0 + 1, 0, w - 1)
    top = image[y0c][:, x0c] * (1 - tx) + image[y0c][:, x1c] * tx
    bottom = image[y1c][:, x0c] * (1 - tx) + image[y1c][:, x1c] * tx
    return top * (1 - ty) + bottom * ty


def main() -> None:
    folder = Path(sys.argv[1])
    dw, dh, ww, wh = (int(v) for v in (folder / "meta.txt").read_text().split())
    source = bgra(folder / "source.bgra", dw, dh)
    result = bgra(folder / "result.bgra", dw, dh)
    work = bgra(folder / "work.bgra", ww, wh)
    packed = np.frombuffer((folder / "delta.r10").read_bytes(), dtype=np.uint32).reshape(wh, ww)
    delta = (np.stack((packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023), axis=-1).astype(np.float32) - 512.0) / 511.0
    print(f"desktop {dw}x{dh}, processing {ww}x{wh}")

    if dw % ww == 0 and dh % wh == 0 and dw // ww == dh // wh:
        f = dw // ww
        box = source.reshape(wh, f, ww, f, 3).mean(axis=(1, 3))
        d = np.abs(box - work) * 255
        print(f"  downscale vs {f}x{f} box filter:   mean {d.mean():.3f}/255  max {d.max():.2f}/255")
    expected = np.clip(source + upsample_bilinear(delta, dh, dw), 0, 1)
    d = np.abs(expected - result) * 255
    print(f"  composite vs source + upsampled delta: mean {d.mean():.3f}/255  max {d.max():.2f}/255")
    effect = np.abs(result - source) * 255
    print(f"  effect of the network on the frame:    mean {effect.mean():.2f}/255  max {effect.max():.1f}/255")
    print(f"  delta statistics: mean |d| {np.abs(delta).mean()*255:.2f}/255, clipped at range ends: {float(((packed & 1023) == 0).mean() + ((packed & 1023) == 1023).mean())*100:.4f}%")


if __name__ == "__main__":
    main()
