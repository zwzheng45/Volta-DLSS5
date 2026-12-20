"""Convert a diagnostic dump into small PNG previews.  python dump_to_png.py <dump dir> [max width]

Handles both kinds: the overlay host's (source.bgra / result.bgra) and the in-process bridge's (source.raw /
result.raw in the back buffer's own pixel format and row pitch).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load(folder: Path) -> dict[str, np.ndarray]:
    meta = [int(v) for v in (folder / "meta.txt").read_text().split()]
    images = {}
    if (folder / "source.raw").exists():
        w, h, pitch, fmt = meta[:4]
        for name in ("source", "result"):
            data = np.frombuffer((folder / f"{name}.raw").read_bytes(), dtype=np.uint8)
            rows = np.lib.stride_tricks.as_strided(data, shape=(h, w * 4), strides=(pitch, 1))
            words = np.ascontiguousarray(rows).view(np.uint32).reshape(h, w)
            if fmt == 2:
                rgb = np.stack((words & 1023, (words >> 10) & 1023, (words >> 20) & 1023), axis=-1).astype(np.float32) * (255.0 / 1023.0)
                images[name] = np.rint(rgb).astype(np.uint8)
            else:
                channels = ((words >> 16) & 255, (words >> 8) & 255, words & 255) if fmt == 0 else (words & 255, (words >> 8) & 255, (words >> 16) & 255)
                images[name] = np.stack(channels, axis=-1).astype(np.uint8)
    else:
        w, h = meta[:2]
        for name in ("source", "result"):
            raw = np.frombuffer((folder / f"{name}.bgra").read_bytes(), dtype=np.uint8).reshape(h, w, 4)
            images[name] = np.ascontiguousarray(raw[..., [2, 1, 0]])
    return images


def main() -> None:
    folder = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1600
    for name, pixels in load(folder).items():
        h, w = pixels.shape[:2]
        image = Image.fromarray(pixels)
        image.resize((min(limit, w), min(limit, w) * h // w), Image.LANCZOS).save(folder / f"{name}_preview.png")
        if name == "result":
            image.crop((w // 2 - 400, h // 2 - 300, w // 2 + 400, h // 2 + 300)).save(folder / "result_centre_crop.png")
            image.crop((0, 0, min(w, 1400), min(h, 260))).save(folder / "result_corner_crop.png")
    print("previews written to", folder)


if __name__ == "__main__":
    main()
