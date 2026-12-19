"""Compare the reference pipeline outputs against the input screenshot and build a grid."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "third_party" / "comfyui-dlss5-pre-rtx" / "examples" / "Screenshot_20260830_105338.png"
REF = ROOT / "build" / "ref"


def main() -> None:
    src = Image.open(SRC).convert("RGB")
    outs = {k: Image.open(REF / f"out_{k}.png").convert("RGB") for k in ("small_fast", "small_reference", "ht_fast")}
    a = np.asarray(src, dtype=np.float32)
    for k, im in outs.items():
        b = np.asarray(im, dtype=np.float32)
        print(f"{k}: mean|d| vs input = {np.abs(a - b).mean():.3f}/255  max = {int(np.abs(a - b).max())}")
    d = np.abs(
        np.asarray(outs["small_fast"], dtype=np.float32) - np.asarray(outs["small_reference"], dtype=np.float32)
    )
    print(f"small fast vs reference: mean {d.mean():.4f} max {int(d.max())} (of 255)")
    w, h = src.size
    grid = Image.new("RGB", (w // 2 * 2, h // 2 * 2))
    grid.paste(src.resize((w // 2, h // 2), Image.LANCZOS), (0, 0))
    grid.paste(outs["small_reference"].resize((w // 2, h // 2), Image.LANCZOS), (w // 2, 0))
    grid.paste(outs["ht_fast"].resize((w // 2, h // 2), Image.LANCZOS), (0, h // 2))
    diff = ImageChops.difference(src, outs["small_reference"]).point(lambda v: min(255, v * 6))
    grid.paste(diff.resize((w // 2, h // 2), Image.LANCZOS), (w // 2, h // 2))
    grid.save(REF / "compare_grid.jpg", quality=88)
    print("saved grid", grid.size)
    # 100% crop from the centre: input | small reference
    cx, cy, cw, ch = w // 2 - 320, h // 2 - 180, 640, 360
    crop = Image.new("RGB", (cw * 2, ch))
    crop.paste(src.crop((cx, cy, cx + cw, cy + ch)), (0, 0))
    crop.paste(outs["small_reference"].crop((cx, cy, cx + cw, cy + ch)), (cw, 0))
    crop.save(REF / "compare_crop.jpg", quality=92)


if __name__ == "__main__":
    main()
