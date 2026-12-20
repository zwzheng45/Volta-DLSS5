"""Check game motion vectors through D3D12, CUDA history and Delta reuse.

    python tools/test_motion.py [build/packs/vdlss_small.pack]

The game uploads real RG16F/RG32F textures, including a padded subrectangle. NumPy checks the
current-to-history UV fields and the presented pixel values. Full passes are also replayed by
FramePipeline with the verified fields, independently of the shared CUDA path.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "native"
sys.path.insert(0, str(ROOT))
from check_shared_dump import bilinear, decode, inside, read_rows  # noqa: E402
from test_image import game_image  # noqa: E402

W, H = 640, 360


def centres(w: int, h: int) -> np.ndarray:
    return np.stack(np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h), axis=-1)


def write_sequence(folder: Path, name: str, count: int, reset: int) -> np.ndarray:
    """Generate the game's raw motion textures and independently point-sample them at work pixel centres."""
    cropped = name == "warp32"
    w, h = (304, 165) if cropped else (320, 180)
    x, y = (7, 5) if cropped else (0, 0)
    tw, th = (321, 175) if cropped else (w, h)
    scale = np.array([-1 / W, 1 / H] if cropped else [1 / W, -1 / H], dtype=np.float32)
    raw = np.full((count, th, tw, 2), np.nan, dtype=np.float32 if cropped else np.float16)
    active = raw[:, y:y + h, x:x + w]
    if name == "pan16":
        # The game pans a 1920x1080 image at 1260 px/s with y speed 0.35x, sampling 80% of each axis.
        # After 1/60 s the previous picture is 8.75 x 3.0625 work pixels to the right and down.
        active[:] = (8.75, -3.0625)
    elif name == "warp32":
        u, v = np.moveaxis(centres(w, h), -1, 0) * np.pi
        for i in range(count):
            active[i, ..., 0] = 12 * np.sin(u) * np.sin(3 * v + 0.6 * i)
            active[i, ..., 1] = 7 * np.sin(v) * np.cos(2 * u - 0.7 * i)
    else:
        # Bad game data and disocclusions on a reuse frame must not leak through subsequent reprojections.
        active[:] = (-2.25, -0.875)
        active[1, 45:72, 35:90, 0] = np.nan
        active[1, 70:100, 120:190, 1] = np.inf
        active[1, 90:130, 210:290, 0] = 3000
    # input.txt: bits per component, texture dimensions, active rectangle (0x0 = whole), UV scales,
    # frame count, reset frame and optional UV jitter correction. input.raw: tightly packed RG pairs.
    fields = (raw.dtype.itemsize * 8, tw, th, x, y, w if cropped else 0, h if cropped else 0,
              float(scale[0]), float(scale[1]), count, reset)
    bias = np.array([0.0625 / W, -0.046875 / H] if cropped else [0, 0], dtype=np.float32)
    if cropped:
        fields += (float(bias[0]), float(bias[1]))
    (folder / "input.txt").write_text(" ".join(map(str, fields)) + "\n", encoding="ascii")
    raw.tofile(folder / "input.raw")
    sx = (2 * np.arange(W) + 1) * w // (2 * W)
    sy = (2 * np.arange(H) + 1) * h // (2 * H)
    return active[:, sy[:, None], sx].astype(np.float32) * scale + bias


def accumulate(current: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """Compose successive movements at the locations they actually reach, up to the last network pass."""
    uv = centres(W, H)
    valid = inside(uv + current)
    total = np.where(valid[..., None], current, 0.0)
    if previous is not None:
        offset = bilinear(previous, uv + total, field=True)
        valid &= offset[..., 0] != 2
        total = total + offset
    total[~valid | ~inside(uv + total)] = 2
    return total


def make_reference():
    from safetensors import safe_open
    from vdlss.cuenv import cp
    from vdlss.engine import Engine
    from vdlss.frame import FramePipeline, OUT_DELTA10
    from vdlss.refcap import WEIGHTS
    from mlxdlss import topology

    class ReferenceEngine(Engine):
        def forward(self, features):
            # For disoccluded pixels, replace history with the current colour. Mirror the mask into the
            # network padding exactly as the frame pipeline mirrors the image.
            if self.invalid.any():
                pad = ((0, features.shape[0] - H), (0, features.shape[1] - W))
                mask = cp.asarray(np.pad(self.invalid, pad, mode="reflect"))
                features[..., 7:10] = cp.where(mask[..., None], features[..., 4:7], features[..., 7:10])
            return super().forward(features)

    with safe_open(str(WEIGHTS["small"]), framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(name) for name in f.keys()}
    engine = ReferenceEngine(weights, topology.infer_logical({k: tuple(v.shape) for k, v in weights.items()}))
    pipe = FramePipeline(engine)

    def replay(work: np.ndarray, motion: np.ndarray, reset: bool) -> np.ndarray:
        if reset:
            pipe.reset()
        engine.invalid = motion[..., 0] == 2
        safe = np.where(engine.invalid[..., None], 0.0, motion)
        return cp.asnumpy(pipe.process(cp.asarray(work), temporal="motion", motion=cp.asarray(safe), out_mode=OUT_DELTA10))

    return replay


def check_output(folder: Path, packed: np.ndarray, motion: np.ndarray | None) -> float:
    w, h, pitch, fmt, ww, wh = map(int, (folder / "meta.txt").read_text().split()[:6])
    if (w, h, fmt, ww, wh) != (2 * W, 2 * H, 0, W, H):
        raise AssertionError("unexpected back buffer or processing layout")
    source = read_rows(folder / "source.raw", w, h, pitch)
    result = read_rows(folder / "result.raw", w, h, pitch)
    rgb = decode(source, fmt)[0]
    if motion is None:
        work = np.fromfile(folder / "work.bgra", np.uint32).reshape(H, W)
        expected = rgb.reshape(H, 2, W, 2, 3).mean(axis=(1, 3))
        np.testing.assert_allclose(decode(work, fmt)[0], expected, atol=0.5, rtol=0)
    delta = (decode(packed, 2)[0] - 512) / 511.0
    uv = centres(w, h)
    if motion is not None:
        uv += bilinear(motion, uv, field=True)
    sampled = bilinear(delta, uv)
    sampled[~inside(uv)] = 0.0
    expected = np.clip(rgb + sampled * 255, 0, 255)
    error = float(np.abs(decode(result, fmt)[0] - expected).max())
    if error > 0.52:
        raise AssertionError(f"result vs reprojected delta: max error {error:.4f}/255")
    np.testing.assert_array_equal(source >> 24, result >> 24)
    return error


def run_case(pack: Path, replay, name: str, count: int, reuse: int, reset: int, folder: Path) -> None:
    print(f"=== {name}, reuse {reuse}, reset {reset} ===", flush=True)
    fields = write_sequence(folder, name, count, reset)
    command = [str(NATIVE / "fakegame12.exe"), str(game_image()), "1920", "1080", "--window", f"{2 * W}x{2 * H}",
               "--format", "bgra8", "--speed", "1260", "--inline", str(pack), "--size", f"{W}x{H}",
               "--motion", str(folder), "--reuse", str(reuse), "--dump", str(folder), "--teardown"]
    subprocess.run(command, check=True, timeout=90)
    previous = last_delta = None
    for i, field in enumerate(fields):
        dump = folder / str(i)
        restart = i == 0 or i == reset
        full = restart or i % (reuse + 1) == 0
        wanted = np.zeros_like(field) if restart else accumulate(field, previous)
        path = dump / "motion.f32"
        motion = np.zeros_like(field) if restart and not path.exists() else np.fromfile(path, np.float32).reshape(H, W, 2)
        # Compare in work pixels. Small floating point differences in accumulated UVs can change the
        # network's rounding, so replay the exact field only after checking it independently.
        np.testing.assert_allclose(motion * (W, H), wanted * (W, H), atol=0.0005, rtol=0, err_msg=f"{name} frame {i}")
        packed = np.fromfile(dump / "delta.r10", np.uint32).reshape(H, W)
        if full:
            work = np.fromfile(dump / "work.bgra", np.uint32).reshape(H, W)
            last_delta = replay(work, motion, restart)
        np.testing.assert_array_equal(packed, last_delta, err_msg=f"{name} frame {i}: expected {'network' if full else 'unchanged'} delta")
        previous = None if full else wanted
        error = check_output(dump, packed, previous)
        print(f"  frame {i}: {'reset' if restart else 'prep2' if full else 'reuse'}, {int((wanted[..., 0] == 2).sum())} invalid, "
              f"delta identical, output max error {error:.4f}/255")


def main() -> None:
    pack = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "packs" / "vdlss_small.pack"
    replay = make_reference()
    # In warp32 the reset falls on a scheduled reuse frame, forcing a fresh network evaluation.
    for case in (("pan16", 3, 0, -1), ("warp32", 7, 2, 4), ("invalid16", 4, 2, -1)):
        with tempfile.TemporaryDirectory(prefix=f"motion_{case[0]}_", dir=NATIVE) as directory:
            run_case(pack, replay, *case, folder=Path(directory))
    print("motion test: all cases passed")


if __name__ == "__main__":
    main()
