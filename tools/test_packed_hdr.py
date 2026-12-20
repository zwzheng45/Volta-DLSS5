"""Check the existing shared.cubin against NumPy. No model or game is needed.

    python tools/test_packed_hdr.py [path/to/shared.cubin]
"""
from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import check_shared_dump as ref

ROOT = Path(__file__).resolve().parents[1]
NEUTRAL = np.uint32(512 | 512 << 10 | 512 << 20)


def check_reference() -> None:
    # Cover every finite code of each channel and every rounding midpoint.
    codes = np.arange(1984, dtype=np.uint32)
    words = codes | ((1983 - codes) << 11) | ((codes % 992) << 22)
    np.testing.assert_array_equal(ref.pack_r11(ref.unpack_r11(words)), words)
    np.testing.assert_array_equal(ref.unpack_r11(np.array([1 | 1 << 11 | 1 << 22], np.uint32)),
                                  [[2**-20, 2**-20, 2**-19]])
    for channel, (shift, count) in enumerate(((0, 1984), (11, 1984), (22, 992))):
        levels = ref.unpack_r11(codes[:count] << shift)
        midpoint = ((levels[1:] + levels[:-1]) / 2).astype(np.float32)
        rounded = (codes[:count - 1] + 1) & np.uint32(0xfffffffe)
        np.testing.assert_array_equal(ref.pack_r11(midpoint), rounded << shift)
        for direction, expected in ((-1, codes[:count - 1]), (1, codes[1:count])):
            adjacent = midpoint.copy()
            adjacent[:, channel] = np.nextafter(midpoint[:, channel], np.float32(direction * np.inf))
            np.testing.assert_array_equal(ref.pack_r11(adjacent), expected << shift)


def main() -> None:
    check_reference()
    sys.path.insert(0, str(ROOT))
    from vdlss.cuenv import cp

    cubin = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/ptx/shared.cubin"
    module = cp.RawModule(path=str(cubin.resolve(strict=True)))
    down = module.get_function("shared_down_r11_v1")
    apply = module.get_function("shared_apply_v2")
    rng = np.random.default_rng(817)
    w, h = 131, 73
    pitch = ((w * 4 + 255) // 256) * 256
    raw = np.full((h, pitch // 4), 0xdeadbeef, np.uint32)
    # Independent channels, from subnormals to values above the roll-off knee.
    raw[:, :w] = ref.pack_r11(2.0 ** rng.uniform(-22, 6, (h, w, 3)))
    raw[0, :5] = [0, 1, 1 << 11, 1 << 22, 1983 | 1983 << 11 | 991 << 22]
    src = cp.asarray(raw)
    sentinel = np.full_like(raw, 0xcccccccc)
    dst = cp.asarray(sentinel)

    def run(delta: np.ndarray, exposure: float, split: int) -> tuple[np.ndarray, np.ndarray]:
        wh, ww = delta.shape
        work = cp.empty((wh, ww), dtype=cp.uint32)
        size = tuple(map(np.int32, (w, h, pitch, ref.R11, wh, ww)))
        transfer = (np.int32(ref.SCENE), np.float32(80 * exposure))
        down(((wh * ww + 255) // 256,), (256,), (src, work, *size, *transfer))
        osd = (np.uint64(0),) + (np.int32(0),) * 5  # no bitmap, flags=0
        apply(((h * w + 255) // 256,), (256,), (src, cp.asarray(delta), dst, *size, np.int32(split), *osd, *transfer))
        output = cp.asnumpy(dst)
        np.testing.assert_array_equal(output[:, w:], sentinel[:, w:])
        bgra = cp.asnumpy(work)
        np.testing.assert_array_equal(bgra >> 24, 255)
        return bgra, output

    with TemporaryDirectory(prefix="volta-r11-") as temp:
        folder = Path(temp)
        raw.tofile(folder / "source.raw")
        for ww, wh, exposure, split in ((w, h, 1.0, 0), (53, 31, 0.25, 0), (59, 24, 2.5, 47)):
            codes = rng.integers(410, 615, (wh, ww, 3), dtype=np.uint32)
            delta = codes[..., 0] | (codes[..., 1] << 10) | (codes[..., 2] << 20)
            delta[wh // 3:wh // 2] = NEUTRAL
            work, result = run(delta, exposure, split)
            work.tofile(folder / "work.bgra")
            result.tofile(folder / "result.raw")
            delta.tofile(folder / "delta.r10")
            meta = (w, h, pitch, ref.R11, ww, wh, split, ref.SCENE, int(80000 * exposure))
            (folder / "meta.txt").write_text(" ".join(map(str, meta)), encoding="ascii")
            if not ref.check(folder):
                raise AssertionError(f"packed HDR mismatch at exposure {exposure}")

    # White marker at the exact midpoint, either side of it, and in subnormals.
    # A preliminary float16 conversion would erase the small offsets.
    neutral = np.full((1, 1), NEUTRAL, np.uint32)
    for exposure in (1 + 1/128, 1 + 3/128, 1 + 1/64, 1 + 3/64, 1 + 1/128 + 2**-16,
                     1 + 3/64 - 2**-16, 2**-21, 3 * 2**-21, 65504):
        _, result = run(neutral, exposure, 3)
        expected = raw.copy()
        expected[:, 1:3] = ref.pack_r11(np.full((1, 3), exposure, np.float32))[0]
        np.testing.assert_array_equal(result[:, :w], expected[:, :w])

    # Non-finite scene pixels must retain their payload even with nonzero delta.
    raw[0, :6] = [1984, 1985, 1984 << 11, 1985 << 11, 992 << 22, 993 << 22]
    src = cp.asarray(raw)
    _, result = run(np.full((1, 1), 0x3fffffff, np.uint32), 1, 0)
    np.testing.assert_array_equal(result[0, :6], raw[0, :6])
    print("Packed HDR downscale, delta, split, rounding and preservation checks passed.")


if __name__ == "__main__":
    main()
