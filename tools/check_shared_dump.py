"""Numeric check of a D3D12 bridge dump (fakegame12 --inline ... --dump, or the hook's diagnostic dump) against NumPy.

    python check_shared_dump.py <dump dir> [reference delta from vdcli]

Checks the three stages that only exist in the in-process path:
  shared_down   work.bgra  == exact area average of the back buffer copy (HDR: of its SDR proxy)
  network       delta.r10  == the delta the ordinary runtime path (vdcli) computes from work.bgra   (optional)
  shared_apply  result.raw == back buffer copy + bilinearly upsampled delta, in the back buffer's format
                (HDR: the delta added to the proxy and the roll-off of the pixel undone, see kernels/shared.cu)

meta.txt: width height pitch format work-width work-height split-x [transfer white-in-thousandths-of-a-nit [mode motion [depth]]]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

R11 = 4
FORMAT_NAMES = {0: "B8G8R8A8", 1: "R8G8B8A8", 2: "R10G10B10A2", 3: "R16G16B16A16_FLOAT", R11: "R11G11B10_FLOAT"}
TRANSFER_NAMES = {0: "SDR", 1: "HDR10", 2: "scRGB", 3: "scene linear"}
SDR, PQ, SCRGB, SCENE = 0, 1, 2, 3

# kernels/shared.cu
KNEE, RATE = 0.75, 4.0
BT2020_TO_709 = np.array([[1.6604910, -0.5876411, -0.0728499], [-0.1245505, 1.1328999, -0.0083494], [-0.0181508, -0.1005789, 1.1187297]])
BT709_TO_2020 = np.array([[0.6274040, 0.3292820, 0.0433136], [0.0690970, 0.9195400, 0.0113612], [0.0163916, 0.0880132, 0.8955950]])
PQ_M1, PQ_M2, PQ_C1, PQ_C2, PQ_C3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
# How well the kernel's float32 arithmetic keeps the light of an HDR pixel, relative to its brightest channel.
FLOAT32_LIGHT = 1e-5


def decode(words: np.ndarray, fmt: int) -> tuple[np.ndarray, int, int]:
    """uint32 [h][w] -> (integer channels [h][w][3] as RGB, channel maximum, alpha mask)"""
    if fmt == 2:
        return np.stack((words & 1023, (words >> 10) & 1023, (words >> 20) & 1023), axis=-1).astype(np.int32), 1023, 0xC0000000
    first, second, third = words & 255, (words >> 8) & 255, (words >> 16) & 255
    channels = (third, second, first) if fmt == 0 else (first, second, third)
    return np.stack(channels, axis=-1).astype(np.int32), 255, 0xFF000000


def unpack_r11(words: np.ndarray) -> np.ndarray:
    """Unsigned RGB with binary16 exponents and 6/6/5 fraction bits, no alpha."""
    halves = np.empty((*words.shape, 3), dtype=np.uint16)
    halves[..., 0] = (words & 2047) << 4
    halves[..., 1] = ((words >> 11) & 2047) << 4
    halves[..., 2] = (words >> 22) << 5
    return halves.view(np.float16).astype(np.float64)


def pack_r11(rgb: np.ndarray) -> np.ndarray:
    """Round directly from float32, ties to even, saturating to finite channel maxima."""
    words = np.zeros(rgb.shape[:-1], dtype=np.uint32)
    for i, (shift, bits) in enumerate(((0, 6), (11, 6), (22, 5))):
        x = np.clip(rgb[..., i], 0, 65024 if bits == 6 else 64512).astype(np.float32)
        # The smallest normal and all subnormals share the same spacing.
        exponent = np.frexp(np.maximum(x, np.float32(2**-14)))[1] - 1
        units = np.rint(np.ldexp(x, bits - exponent)).astype(np.int32)
        code = ((exponent + 14) << bits) + units
        words |= code.astype(np.uint32) << shift
    return words


def read_rows(path: Path, w: int, h: int, pitch: int, pixel_bytes: int = 4) -> np.ndarray:
    """rows `pitch` bytes apart -> uint32 [h][w] (4 bytes a pixel) or uint16 [h][w][4] (8 bytes a pixel)"""
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    rows = np.ascontiguousarray(np.lib.stride_tricks.as_strided(data, shape=(h, w * pixel_bytes), strides=(pitch, 1)))
    return rows.view(np.uint32).reshape(h, w) if pixel_bytes == 4 else rows.view(np.uint16).reshape(h, w, 4)


def area_matrix(n_in: int, n_out: int) -> np.ndarray:
    """[n_out][n_in] weights of the exact area average"""
    m = np.zeros((n_out, n_in), dtype=np.float64)
    for i in range(n_out):
        begin, end = i * n_in, (i + 1) * n_in           # in units of 1/n_out of an input sample
        for j in range(begin // n_out, (end - 1) // n_out + 1):
            m[i, j] = min((j + 1) * n_out, end) - max(j * n_out, begin)
        m[i] /= n_in
    return m


def area_average(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    # Only a handful of taps overlap a pixel. Restrict the reference calculation to those taps
    # instead of running thousands of large, almost entirely zero matrix products for a 4K dump.
    def resample(data: np.ndarray, n: int) -> np.ndarray:
        size = len(data)
        if n == size:
            return data.astype(np.float64, copy=False)
        result = np.empty((n, *data.shape[1:]), dtype=np.float64)
        for i, weights in enumerate(area_matrix(size, n)):
            first, end = i * size // n, ((i + 1) * size + n - 1) // n
            np.einsum("i,ijk->jk", weights[first:end], data[first:end], out=result[i], dtype=np.float64)
        return result

    rows = resample(image, out_h)
    return resample(rows.swapaxes(0, 1), out_w).swapaxes(0, 1)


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


def bilinear(image: np.ndarray, uv: np.ndarray, *, field: bool = False) -> np.ndarray:
    """Clamp at image edges. A motion tap marked (2,2) invalidates the sample if it contributes."""
    h, w = image.shape[:2]
    x, y = np.moveaxis(uv * (w, h) - 0.5, -1, 0)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    tx, ty = x - ix, y - iy
    result = np.zeros((*uv.shape[:-1], image.shape[2]))
    invalid = np.zeros(x.shape, bool)
    for dy, wy in ((0, 1 - ty), (1, ty)):
        for dx, wx in ((0, 1 - tx), (1, tx)):
            tap = image[(iy + dy).clip(0, h - 1), (ix + dx).clip(0, w - 1)]
            weight = wy * wx
            result += tap * weight[..., None]
            if field:
                invalid |= (tap[..., 0] == 2) & (weight > 0)
    result[invalid] = 2
    return result


def inside(uv: np.ndarray) -> np.ndarray:
    return ((uv >= 0) & (uv < 1)).all(axis=-1)


def reproject(delta: np.ndarray, motion: np.ndarray, height: int, width: int) -> np.ndarray:
    """Follow the current frame's cumulative motion to the last full inference. Bound scratch space for 4K."""
    result = np.empty((height, width, 3), dtype=np.float32)
    x = (np.arange(width) + 0.5) / width
    for start in range(0, height, 128):
        end = min(start + 128, height)
        uv = np.stack(np.meshgrid(x, (np.arange(start, end) + 0.5) / height), axis=-1)
        uv += bilinear(motion, uv, field=True)
        result[start:end] = np.where(inside(uv)[..., None], bilinear(delta, uv), 0.0)
    return result


def untouched(delta_words: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """[out_h][out_w] bool: all four deltas the pixel is interpolated from are zero"""
    zero = ((delta_words & 0x3FFFFFFF) == (512 | (512 << 10) | (512 << 20)))
    h, w = zero.shape
    ys = (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * np.float32(h) / np.float32(out_h) - np.float32(0.5)
    xs = (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * np.float32(w) / np.float32(out_w) - np.float32(0.5)
    y0 = np.floor(ys).astype(np.int64); x0 = np.floor(xs).astype(np.int64)
    y0c = np.clip(y0, 0, h - 1); y1c = np.clip(y0 + 1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1); x1c = np.clip(x0 + 1, 0, w - 1)
    return zero[y0c][:, x0c] & zero[y0c][:, x1c] & zero[y1c][:, x0c] & zero[y1c][:, x1c]


# ---- HDR (float64 versions of the functions in kernels/shared.cu) -------------------------------------------

def srgb_encode(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0.0), 1 / 2.4) - 0.055)


def srgb_decode(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power((np.maximum(x, 0.0) + 0.055) / 1.055, 2.4))


def pq_decode(e: np.ndarray) -> np.ndarray:
    x = np.power(e, 1 / PQ_M2)
    return np.power(np.maximum(x - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * x), 1 / PQ_M1)


def pq_encode(light: np.ndarray) -> np.ndarray:
    y = np.power(np.clip(light, 0.0, 1.0), PQ_M1)
    return np.power((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y), PQ_M2)


def hdr_light(source: np.ndarray, transfer: int, white: float) -> np.ndarray:
    """Decode PQ, scale scRGB by reference white, or remove a scene's pre-exposure (white / 80)."""
    if transfer == PQ:
        return (pq_decode(source / 1023.0) * (10000.0 / white)) @ BT2020_TO_709.T
    return np.clip(source.astype(np.float64) * (80.0 / white), -65504.0, 65504.0)


def hdr_proxy(light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (what the network sees, sRGB-encoded in 0..1; the factor that undoes the roll-off of the highlights)"""
    c = np.maximum(light, 0.0)
    m = c.max(axis=-1)
    rolled = KNEE + (1 - KNEE) * (1.0 - np.exp(-RATE * (m - KNEE)))
    expand = np.where(m > KNEE, m / np.where(m > KNEE, rolled, 1.0), 1.0)
    return srgb_encode(np.minimum(c / expand[..., None], 1.0)), expand


def hdr_encode(light: np.ndarray, transfer: int, white: float) -> np.ndarray:
    """-> 10-bit code values before rounding (HDR10) or the float values (scRGB)"""
    if transfer == PQ:
        return pq_encode((light @ BT709_TO_2020.T) * (white / 10000.0)) * 1023.0
    return np.clip(light * (white / 80.0), -65504.0, 65504.0)


def half_ulp(values: np.ndarray) -> np.ndarray:
    """spacing of the half floats around each value"""
    magnitude = np.maximum(np.abs(values), 2.0 ** -14)
    return 2.0 ** (np.floor(np.log2(magnitude)) - 10)


def r11_tolerance(exact: np.ndarray, result: np.ndarray, expand: np.ndarray, exposure: float) -> np.ndarray:
    """Bound rounding in the direction of the observed result, including either side of exponent transitions."""
    allowed = np.empty_like(exact)
    # Limit the temporary arrays when checking 4K dumps. A proxy error near
    # black is scaled by the linear segment of the sRGB decoder.
    for start in range(0, len(exact), 128):
        rows = slice(start, start + 128)
        target = exact[rows]
        slack = FLOAT32_LIGHT * (target + expand[rows, :, None] * (exposure / 12.92))
        below = result[rows] < target
        edge = unpack_r11(pack_r11(target + np.where(below, -slack, slack)))
        allowed[rows] = np.where(below, target - edge, edge - target)
    return allowed


# ---- the check ---------------------------------------------------------------------------------------------

def check(folder: Path, reference: Path | None = None, expect_hdr_content: bool = True) -> bool:
    meta = [int(v) for v in (folder / "meta.txt").read_text().split()]
    w, h, pitch, fmt, ww, wh = meta[:6]
    split_x = meta[6] if len(meta) > 6 else 0
    transfer = meta[7] if len(meta) > 7 else SDR
    white = meta[8] / 1000.0 if len(meta) > 8 and meta[8] > 0 else 203.0
    reuse = len(meta) > 9 and meta[9] == 2
    warped = reuse and len(meta) > 10 and bool(meta[10])
    hdr = transfer != SDR
    work = np.frombuffer((folder / "work.bgra").read_bytes(), dtype=np.uint8).reshape(wh, ww, 4)[..., [2, 1, 0]].astype(np.int32)
    packed = np.frombuffer((folder / "delta.r10").read_bytes(), dtype=np.uint32).reshape(wh, ww)
    delta = (np.stack((packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023), axis=-1).astype(np.float32) - 512.0) / 511.0
    scale = f", pre-exposure {white / 80:g}" if transfer == SCENE else f", white {white:g} nits" if hdr else ""
    print(f"back buffer {w}x{h} {FORMAT_NAMES[fmt]} (pitch {pitch}) {TRANSFER_NAMES[transfer]}" + scale
          + f", processing {ww}x{wh}" + (f", split at x = {split_x}" if split_x else ""))
    ok = True

    def report(passed: bool, text: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(f"  {'ok  ' if passed else 'FAIL'}  {text}")

    if fmt == R11:
        if transfer != SCENE or len(meta) < 9 or meta[8] <= 0:
            report(False, "packed scenes require transfer 3 and a positive pre-exposure")
            return False
        if pitch < w * 4 or pitch % 4 or any((folder / f"{name}.raw").stat().st_size < (h - 1) * pitch + w * 4
                                              for name in ("source", "result")):
            report(False, "invalid packed scene pitch or truncated readback")
            return False
        source_raw = read_rows(folder / "source.raw", w, h, pitch)
        result_raw = read_rows(folder / "result.raw", w, h, pitch)
        source, result = unpack_r11(source_raw), unpack_r11(result_raw)
        same_bits = source_raw == result_raw
        if not np.isfinite(result).all():
            report(False, "the packed result contains non-finite channels")
            return False
    elif fmt == 3:
        source_raw = read_rows(folder / "source.raw", w, h, pitch, 8)
        result_raw = read_rows(folder / "result.raw", w, h, pitch, 8)
        source = source_raw.view(np.float16)[..., :3].astype(np.float64)
        result = result_raw.view(np.float16)[..., :3].astype(np.float64)
        alpha_kept = bool((source_raw[..., 3] == result_raw[..., 3]).all())
        same_bits = (source_raw == result_raw).all(axis=-1)
        top = 1.0
    else:
        source_raw = read_rows(folder / "source.raw", w, h, pitch)
        result_raw = read_rows(folder / "result.raw", w, h, pitch)
        source, top, alpha_mask = decode(source_raw, fmt)
        result, _, _ = decode(result_raw, fmt)
        alpha_kept = bool(((source_raw & alpha_mask) == (result_raw & alpha_mask)).all())
        same_bits = source_raw == result_raw

    if not np.isfinite(source).all():
        report(False, "the source buffer holds values that are not numbers")
        return False
    if float(np.abs(source).max()) == 0.0:
        report(False, "the source buffer is black: the back buffer copy did not reach CUDA")

    # ---- shared_down
    if hdr:
        light = hdr_light(source, transfer, white)
        proxy, expand = hdr_proxy(light)
        peak = np.maximum(light, 0.0).max(axis=-1)
        above_knee, above_white, outside = float((peak > KNEE).mean()), float((peak > 1.0).mean()), float((light < 0.0).any(axis=-1).mean())
        peak_label = f"{peak.max():.4g} x scene white" if transfer == SCENE else f"{peak.max() * white:.0f} nits"
        print(f"        the picture: {above_knee * 100:.1f}% of the pixels above the knee, {above_white * 100:.1f}% brighter than white "
              f"(peak {peak_label}), {outside * 100:.1f}% outside BT.709")
        if expect_hdr_content and fmt == R11:
            report(above_white > 0.01, "the unsigned scene has highlights above white")
        elif expect_hdr_content:
            report(above_white > 0.01 and outside > 0.01, "the test picture has highlights above white and colours outside BT.709")

    if reuse:
        print("        reuse: work.bgra and delta.r10 belong to the previous network pass")
    else:
        average = area_average(proxy if hdr else source, wh, ww) * (255.0 if hdr else 255.0 / top)
        error = np.abs(average - work)
        report(float(error.max()) <= 0.502, f"downscale vs exact area average: mean {error.mean():.3f}/255, max {error.max():.3f}/255 (rounding bound 0.5)")

    # ---- network
    if reference is not None:
        expected = np.frombuffer(reference.read_bytes(), dtype=np.uint32).reshape(wh, ww)
        same = float((expected == packed).mean()) * 100
        ref_delta = np.stack((expected & 1023, (expected >> 10) & 1023, (expected >> 20) & 1023), axis=-1).astype(np.int32)
        own_delta = np.stack((packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023), axis=-1).astype(np.int32)
        worst = int(np.abs(ref_delta - own_delta).max())
        report(worst <= 1 and same > 99.9, f"delta vs the ordinary runtime path:  {same:.4f}% identical words, largest difference {worst}/1023")

    # ---- shared_apply
    # `exact` is the result before it is rounded to what the format holds, `step` the distance between two such
    # values, `allowed` the error a correct kernel may have: half a step of rounding plus what its float32
    # arithmetic costs against the float64 here.
    if warped:
        motion = np.fromfile(folder / "motion.f32", dtype=np.float32).reshape(wh, ww, 2)
        upsampled = reproject(delta, motion, h, w)
    else:
        upsampled = upsample_bilinear(delta, h, w)
    region = slice(split_x, None)
    if hdr:
        after = expand[..., None] * srgb_decode(np.clip(proxy + upsampled, 0.0, 1.0)) + np.minimum(light, 0.0)
        exact = hdr_encode(after, transfer, white)
        marker = hdr_encode(np.ones(3), transfer, white)
        still = (upsampled == 0).all(axis=-1) if warped else untouched(packed, h, w)
        if split_x > 0:
            still[:, :max(split_x - 2, 0)] = True
            still[:, max(split_x - 2, 0):split_x] = False
        del after, light
    else:
        exact = np.clip(source.astype(np.float32) / top + upsampled, 0.0, 1.0) * top
        marker = np.full(3, float(top))
    if split_x > 0:
        exact[:, :split_x] = source[:, :split_x]
        exact[:, max(split_x - 2, 0):split_x] = marker
    if not hdr:
        step = np.ones_like(exact)
        allowed = np.full_like(exact, 0.51)
    elif transfer == PQ:
        # ST.2084 is very steep near black: there a code value is 0.0004 nits. Float32 keeps the light of a pixel
        # to a few millionths of its brightest channel, which for a channel near zero next to a bright one (a
        # saturated colour) is more than a code value. The allowance is that much light, in code values.
        wide = pq_decode(np.clip(exact, 0.0, 1023.0) / 1023.0)
        slack = FLOAT32_LIGHT * wide.max(axis=-1, keepdims=True)
        step = np.ones_like(exact)
        allowed = 0.52 + (pq_encode(wide + slack) - pq_encode(np.maximum(wide - slack, 0.0))) * 1023.0
    elif fmt == R11:
        # Exposure normalization can clip very bright pixels. With zero delta
        # CUDA bypasses this round trip and preserves the original word.
        np.copyto(exact, source, where=still[..., None])
        np.minimum(exact, (65024, 65024, 64512), out=exact)
        step = half_ulp(exact) * (16, 16, 32)
        allowed = r11_tolerance(exact, result, expand, white / 80.0)
    else:
        # A component outside BT.709 is negative light that the pixel keeps; what the network adds on top can
        # cancel it, and near zero the half floats are far finer than float32 is around the two terms.
        step = half_ulp(exact)
        allowed = 0.52 * step + FLOAT32_LIGHT * np.maximum(np.abs(exact), np.abs(source)).max(axis=-1, keepdims=True)
    if split_x > 0:
        allowed[:, :max(split_x - 2, 0)] = 0.0      # the unprocessed side is the source itself
    error = np.abs(exact - result)
    excess = error - allowed
    name = "source + upsampled delta" if not hdr else "the delta applied to the proxy, roll-off undone"
    text = f"result vs {name}: max {(error / step).max():.3f} steps of the format (rounding bound 0.5)"
    if not hdr:
        text += f", {float((np.rint(exact).astype(np.int32) == result).mean()) * 100:.4f}% identical after rounding"
    else:
        beyond = error > 0.52 * step
        text += f"; {int(beyond.sum())} values beyond 0.52 (near-black channels of saturated pixels)"
        if beyond.any():
            text += f", the worst at {float((error / np.maximum(allowed, 1e-30))[beyond].max()) * 100:.0f}% of what float32 accounts for"
    report(float(excess.max()) <= 0.0, text)
    if fmt != R11:
        report(alpha_kept, "alpha of the back buffer is preserved")
    if hdr:
        kept = bool(same_bits[still].all())
        report(kept, f"pixels the network left alone are written back bit for bit ({float(still.mean()) * 100:.1f}% of the frame)")

    if hdr:
        effect = np.abs(hdr_proxy(hdr_light(result, transfer, white))[0][:, region] - proxy[:, region]) * 255.0
    else:
        effect = np.abs(result[:, region] - source[:, region]) * (255.0 / top)
    clipped = float(((packed & 1023) == 0).mean() + ((packed & 1023) == 1023).mean()) * 100
    print(f"        effect of the network on the frame: mean {effect.mean():.2f}/255, max {effect.max():.1f}/255; "
          f"delta mean |d| {np.abs(delta).mean() * 255:.2f}/255, clipped {clipped:.4f}%")
    if float(effect.max()) == 0.0:
        report(False, "the result equals the source: the network changed nothing")
    return ok


def main() -> None:
    folder = Path(sys.argv[1])
    reference = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    raise SystemExit(0 if check(folder, reference, expect_hdr_content=False) else 1)


if __name__ == "__main__":
    main()
