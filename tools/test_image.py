"""The picture the stand-in games show in the bridge, hook and add-on tests: the project's test screenshot as
raw B8G8R8A8 rows, 1920x1080.

    python test_image.py        writes build/native/test/game_1920x1080.bgra if it is not there yet

It is a file of its own, not test_native.py's input.bgra, which that test rewrites at whatever size it is run at.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT = ROOT / "third_party" / "comfyui-dlss5-pre-rtx" / "examples" / "Screenshot_20260830_105338.png"
GAME_WIDTH, GAME_HEIGHT = 1920, 1080


def game_image(width: int = GAME_WIDTH, height: int = GAME_HEIGHT) -> Path:
    """Path of the picture at this size, written first if it is missing or has another size."""
    path = ROOT / "build" / "native" / "test" / f"game_{width}x{height}.bgra"
    if path.is_file() and path.stat().st_size == width * height * 4:
        return path
    from PIL import Image

    image = Image.open(SCREENSHOT).convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.BILINEAR)
    rgb = np.asarray(image, dtype=np.uint8).astype(np.uint32)
    packed = (rgb[..., 2] | (rgb[..., 1] << 8) | (rgb[..., 0] << 16) | np.uint32(0xFF000000)).astype(np.uint32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(packed.tobytes())
    return path


if __name__ == "__main__":
    print(game_image())
