"""Numeric check of a D3D12 bridge dump (fakegame12 --inline ... --dump, or the hook's diagnostic dump) against NumPy.

    python check_shared_dump.py <dump dir> [reference delta from vdcli]

Checks the three stages that only exist in the in-process path:
  shared_down   work.bgra  == exact area average of the back buffer copy
  network       delta.r10  == the delta the ordinary runtime path (vdcli) computes from work.bgra   (optional)
  shared_apply  result.raw == back buffer copy + bilinearly upsampled delta, in the back buffer's format
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

FORMAT_NAMES = {0: "B8G8R8A8", 1: "R8G8B8A8", 2: "R10G10B10A2"}


def decode(words: np.ndarray, fmt: int) -> tuple[np.ndarray, int, int]:
    """uint32 [h][w] -> (integer channels [h][w][3] as RGB, channel maximum, alpha mask)"""
    if fmt == 2:
        return np.stack((words & 1023, (words >> 10) & 1023, (words >> 20) & 1023), axis=-1).astype(np.int32), 1023, 0xC0000000
    first, second, third = words & 255, (words >> 8) & 255, (words >> 16) & 255
    channels = (third, second, first) if fmt == 0 else (first, second, third)
    return np.stack(channels, axis=-1).astype(np.int32), 255, 0xFF000000


def read_rows(path: Path, w: int, h: int, pitch: int) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    rows = np.lib.stride_tricks.as_strided(data, shape=(h, w * 4), strides=(pitch, 1))
    return np.ascontiguousarray(rows).view(np.uint32).reshape(h, w)


def area_matrix(n_in: int, n_out: int) -> np.ndarray:
    """[n_out][n_in] weights of the exact area average"""
    ratio = n_in / n_out
    m = np.zeros((n_out, n_in), dtype=np.float64)
    for i in range(n_out):
        begin, end = i * ratio, (i + 1) * ratio
        first = min(int(np.floor(begin)), n_in - 1)
        last = min(max(int(np.ceil(end)) - 1, first), n_in - 1)
        for j in range(first, last + 1):
            m[i, j] = max(min(j + 1, end) - max(j, begin), 0.0)
        m[i] /= m[i].sum()
    return m


def area_average(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w, c = image.shape
    rows = area_matrix(h, out_h) @ image.reshape(h, w * c).astype(np.float64)
    return (rows.reshape(out_h, w, c).transpose(0, 2, 1) @ area_matrix(w, out_w).T).transpose(0, 2, 1)


def upsample_bilinear(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = image.shape[:2]
    ys = (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * np.float32(h) / np.float32(out_h) - np.float32(0.5)
    xs = (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * np.float32(w) / np.float32(out_w) - np.float32(0.5)
    y0 = np.floor(ys).astype(np.int64); x0 = np.floor(xs).astype(np.int64)
    ty = (ys - y0).astype(np.float32)[:, None, None]; tx = (xs - x0).astype(np.float32)[None, :, None]
    y0c = np.clip(y0, 0, h - 1); y1c = np.clip(y0 + 1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1); x1c = np.clip(x0 + 1, 0, w - 1)
    top = image[y0c][:, x0c] * (1 - tx) + image[y0c][:, x1c] * tx
    bottom = image[y1c][:, x0c] * (1 - tx) + image[y1c][:, x1c] * tx
    return top * (1 - ty) + bottom * ty


def check(folder: Path, reference: Path | None = None) -> bool:
    meta = [int(v) for v in (folder / "meta.txt").read_text().split()]
    w, h, pitch, fmt, ww, wh = meta[:6]
    split_x = meta[6] if len(meta) > 6 else 0
    source_words = read_rows(folder / "source.raw", w, h, pitch)
    result_words = read_rows(folder / "result.raw", w, h, pitch)
    source, top, alpha_mask = decode(source_words, fmt)
    result, _, _ = decode(result_words, fmt)
    work = np.frombuffer((folder / "work.bgra").read_bytes(), dtype=np.uint8).reshape(wh, ww, 4)[..., [2, 1, 0]].astype(np.int32)
    packed = np.frombuffer((folder / "delta.r10").read_bytes(), dtype=np.uint32).reshape(wh, ww)
    delta = (np.stack((packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023), axis=-1).astype(np.float32) - 512.0) / 511.0
    print(f"back buffer {w}x{h} {FORMAT_NAMES[fmt]} (pitch {pitch}), processing {ww}x{wh}" + (f", split at x = {split_x}" if split_x else ""))
    ok = True

    if int(source.max()) == 0:
        print("  FAIL  the source buffer is black: the back buffer copy did not reach CUDA")
        ok = False

    # shared_down
    average = area_average(source, wh, ww) * (255.0 / top)
    error = np.abs(average - work)
    passed = float(error.max()) <= 0.502
    ok &= passed
    print(f"  {'ok  ' if passed else 'FAIL'}  downscale vs exact area average: mean {error.mean():.3f}/255, max {error.max():.3f}/255 (rounding bound 0.5)")

    # network
    if reference is not None:
        expected = np.frombuffer(reference.read_bytes(), dtype=np.uint32).reshape(wh, ww)
        same = float((expected == packed).mean()) * 100
        ref_delta = np.stack((expected & 1023, (expected >> 10) & 1023, (expected >> 20) & 1023), axis=-1).astype(np.int32)
        own_delta = np.stack((packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023), axis=-1).astype(np.int32)
        worst = int(np.abs(ref_delta - own_delta).max())
        passed = worst <= 1 and same > 99.9
        ok &= passed
        print(f"  {'ok  ' if passed else 'FAIL'}  delta vs the ordinary runtime path:  {same:.4f}% identical words, largest difference {worst}/1023")

    # shared_apply
    exact = np.clip(source.astype(np.float32) / top + upsample_bilinear(delta, h, w), 0.0, 1.0) * top
    if split_x > 0:
        exact[:, :split_x] = source[:, :split_x]
        exact[:, max(split_x - 2, 0):split_x] = top
    error = np.abs(exact - result)
    identical = float((np.rint(exact).astype(np.int32) == result).mean()) * 100
    passed = float(error.max()) <= 0.51
    ok &= passed
    print(f"  {'ok  ' if passed else 'FAIL'}  result vs source + upsampled delta: {identical:.4f}% identical after rounding, "
          f"max {error.max():.3f}/{top} (rounding bound 0.5)")
    passed = bool(((source_words & alpha_mask) == (result_words & alpha_mask)).all())
    ok &= passed
    print(f"  {'ok  ' if passed else 'FAIL'}  alpha bits of the back buffer are preserved")

    region = slice(split_x, None)
    effect = np.abs(result[:, region] - source[:, region]) * (255.0 / top)
    clipped = float(((packed & 1023) == 0).mean() + ((packed & 1023) == 1023).mean()) * 100
    print(f"        effect of the network on the frame: mean {effect.mean():.2f}/255, max {effect.max():.1f}/255; "
          f"delta mean |d| {np.abs(delta).mean() * 255:.2f}/255, clipped {clipped:.4f}%")
    if float(effect.max()) == 0.0:
        print("  FAIL  the result equals the source: the network changed nothing")
        ok = False
    return ok


def main() -> None:
    folder = Path(sys.argv[1])
    reference = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    raise SystemExit(0 if check(folder, reference) else 1)


if __name__ == "__main__":
    main()
