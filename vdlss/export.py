"""Export the native runtime's pack file: kernel cubins (sm_70), packed weights and per-resolution launch plans.

    python -m vdlss.export small 1920x1080 1280x720 ... [--tune] [--vendor-extent] [--out build/packs/vdlss_small.pack]
    python -m vdlss.export small --refresh-shared [--out build/packs/vdlss_small.pack]

--vendor-extent gives every plan the network extent of the vendor runtime (see vdlss/frame.py).
--refresh-shared only replaces the kernels the runtime launches by itself (kernels/shared.cu) in a pack that
exists; its plans and weights stay as they are, byte for byte.

File layout:  "VDLSSPK1" | u64 manifest bytes | manifest (text, one record per line) | padding | blobs
Manifest records (offsets are relative to the blob area, sizes in bytes):
    model <name>
    param <name> <i|f> <default>
    module <index> <offset> <size> <variant name>
    weight <index> <offset> <size> <name>
    plan <Hp> <Wp> <Hn> <Wn>
    buffer <index> <size> <name>
    section <name> <launches>
    launch <module> <function> <gx> <gy> <gz> <bx> <by> <bz> <shared> <nargs> <arg>...
    endplan
Arguments: w<weight index> | b<buffer index> | i<int32> | l<int64> | f<float32 bits, hex> | p<i|f>:<param name>
Sections: prep0 (first frame) / prep1 (history at the same pixel) / prep2 (history through motion), net,
compose<temporal><out> with out 0 = R10G10B10A2 delta, 1 = BGRA8 result.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

if not __package__:     # run as a file (python vdlss/export.py ...) instead of python -m vdlss.export
    sys.path[0] = str(Path(__file__).resolve().parents[1])
    __package__ = "vdlss"

from . import build, cuenv, tune
from .cuenv import cp
from .engine import Engine, Param
from .frame import OUT_BGRA8, OUT_DELTA10, FramePipeline, network_extent, vendor_extent
from .refcap import WEIGHTS

MAGIC = b"VDLSSPK1"
# Modules the runtime launches by itself (not part of a recorded plan): the full-resolution stages of the
# in-process path. The runtime finds them by name. They are the last blobs of a pack.
RUNTIME_MODULES = ("shared",)


class Recorder:
    def __init__(self, eng: Engine):
        self.eng = eng
        self.sections: dict[str, list] = {}
        self.closed: set[str] = set()
        self.touched: set[str] = set()

    @staticmethod
    def section_of(label: str) -> str:
        if label.startswith("prep mode"):
            return "prep" + label[len("prep mode"):]
        if label.startswith("compose temporal"):
            return f"compose{label[len('compose temporal')]}{label[-1]}"
        return "net"

    def __call__(self, label, key, grid, block, args, shared_mem) -> None:
        section = self.section_of(label)
        if section in self.closed:
            return
        self.touched.add(section)
        self.sections.setdefault(section, []).append((label, key, tuple(grid), tuple(block), tuple(self.ref(a) for a in args), int(shared_mem)))

    def end_frame(self) -> None:
        self.closed |= self.touched
        self.touched = set()

    def ref(self, a):
        if isinstance(a, Param):
            return ("p", "i" if isinstance(a.value, np.integer) else "f", a.name)
        if isinstance(a, np.int32):
            return ("i", int(a))
        if isinstance(a, np.int64):
            return ("l", int(a))
        if isinstance(a, np.float32):
            return ("f", struct.unpack("<I", struct.pack("<f", float(a)))[0])
        ptr = a.data.ptr
        if ptr == self.eng._dummy.data.ptr:
            return ("w", "_dummy")
        for name, arr in self.eng._buffers.items():
            if arr.data.ptr == ptr:
                return ("b", name)
        for name, arr in self.eng.w.items():
            if hasattr(arr, "data") and arr.data.ptr == ptr:
                return ("w", name)
        raise KeyError("kernel argument is neither a weight nor a pooled buffer")


def record_plan(pipe: FramePipeline, hp: int, wp: int) -> tuple[dict[str, list], dict[str, int]]:
    eng = pipe.eng
    color = cp.zeros((hp, wp), cp.uint32)
    motion = cp.zeros((hp, wp, 2), cp.float32)
    # Warm up once before recording so shared scratch buffers (e.g. gemm16_ks) reach their final size/pointer.
    pipe.reset()
    pipe.process(color, temporal="off", out_mode=OUT_DELTA10)
    cuenv.sync()
    rec = Recorder(eng)
    eng.recorder = rec
    try:
        pipe.reset()
        pipe.process(color, temporal="off", out_mode=OUT_DELTA10); rec.end_frame()                    # prep0, net, compose00
        pipe.process(color, temporal="zero", out_mode=OUT_BGRA8); rec.end_frame()                     # prep1, compose11
        pipe.process(color, temporal="motion", motion=motion, out_mode=OUT_DELTA10); rec.end_frame()  # prep2, compose10
        pipe.reset()
        pipe.process(color, temporal="off", out_mode=OUT_BGRA8); rec.end_frame()                      # compose01
    finally:
        eng.recorder = None
    cuenv.sync()
    used = {ref[1] for launches in rec.sections.values() for launch in launches for ref in launch[4] if ref[0] == "b"}
    buffers = {name: int(eng._buffers[name].nbytes) for name in used}
    return rec.sections, buffers


def export(which: str, sizes: list[tuple[int, int]], out_path: Path, *, do_tune: bool = False, extent=network_extent) -> None:
    from mlxdlss import topology as T
    from safetensors import safe_open

    with safe_open(str(WEIGHTS[which]), framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(name) for name in f.keys()}
    topo = T.infer_logical({k: tuple(v.shape) for k, v in weights.items()})
    eng = Engine(weights, topo)
    pipe = FramePipeline(eng, extent=extent)

    plans = []
    for wp, hp in sizes:
        wn, hn = extent(wp, hp)
        if do_tune:
            print(f"tuning dense layers for the network extent {wn}x{hn}")
            tune.tune(eng, hn, wn, verbose=False, only_missing=True)
        sections, buffers = record_plan(pipe, hp, wp)
        plans.append((hp, wp, hn, wn, sections, buffers))
        print(f"plan {wp}x{hp} (network {wn}x{hn}): {sum(len(v) for v in sections.values())} launches, "
              f"{len(buffers)} buffers, {sum(buffers.values()) / 2**20:.0f} MiB")

    # ---- blobs: kernel modules and weights --------------------------------------------------------
    blobs: list[bytes] = []
    offset = 0

    def add(data: bytes) -> tuple[int, int]:
        nonlocal offset
        start = offset
        blobs.append(data)
        pad = (-len(data)) % 16
        if pad:
            blobs.append(b"\0" * pad)
        offset += len(data) + pad
        return start, len(data)

    lines = [f"model {which}"]
    for name, kind, default in (("frame_index", "i", 0), ("style", "f", 0.0), ("tone", "f", 1.0), ("structure", "f", 1.0),
                                ("intensity", "f", 1.0), ("blend_scale", "f", pipe.blend_scale)):
        lines.append(f"param {name} {kind} {default}")

    module_index: dict[tuple, int] = {}
    weight_index: dict[str, int] = {}
    for *_, sections, _buffers in plans:
        for launches in sections.values():
            for _label, key, _grid, _block, args, _smem in launches:
                variant = (key[0], key[2])
                if variant not in module_index:
                    cubin, _log = build.build(key[0], dict(key[2]))
                    start, size = add(Path(cubin).read_bytes())
                    module_index[variant] = len(module_index)
                    lines.append(f"module {module_index[variant]} {start} {size} {build.variant_name(key[0], dict(key[2]))}")
                for ref in args:
                    if ref[0] == "w" and ref[1] not in weight_index:
                        arr = eng._dummy if ref[1] == "_dummy" else eng.w[ref[1]]
                        start, size = add(cp.asnumpy(arr).tobytes())
                        weight_index[ref[1]] = len(weight_index)
                        lines.append(f"weight {weight_index[ref[1]]} {start} {size} {ref[1]}")
    for extra in RUNTIME_MODULES:
        cubin, _log = build.build(extra, {})
        start, size = add(Path(cubin).read_bytes())
        lines.append(f"module {len(module_index)} {start} {size} {build.variant_name(extra, {})}")
        module_index[(extra, ())] = len(module_index)
    print(f"{len(module_index)} kernel modules, {len(weight_index)} weight tensors, {offset / 2**20:.1f} MiB of blobs")

    # ---- plans -------------------------------------------------------------------------------------
    def token(ref, buffer_index) -> str:
        kind = ref[0]
        if kind == "w":
            return f"w{weight_index[ref[1]]}"
        if kind == "b":
            return f"b{buffer_index[ref[1]]}"
        if kind == "i":
            return f"i{ref[1]}"
        if kind == "l":
            return f"l{ref[1]}"
        if kind == "f":
            return f"f{ref[1]:08x}"
        return f"p{ref[1]}:{ref[2]}"

    for hp, wp, hn, wn, sections, buffers in plans:
        lines.append(f"plan {hp} {wp} {hn} {wn}")
        buffer_index = {name: i for i, name in enumerate(sorted(buffers))}
        for name, i in buffer_index.items():
            lines.append(f"buffer {i} {buffers[name]} {name}")
        for section in sorted(sections):
            launches = sections[section]
            lines.append(f"section {section} {len(launches)}")
            for label, key, grid, block, args, smem in launches:
                g = tuple(grid) + (1,) * (3 - len(grid))
                b = tuple(block) + (1,) * (3 - len(block))
                lines.append(f"# {label}")
                lines.append(f"launch {module_index[(key[0], key[2])]} {key[1]} {g[0]} {g[1]} {g[2]} {b[0]} {b[1]} {b[2]} {smem} {len(args)} "
                             + " ".join(token(ref, buffer_index) for ref in args))
        lines.append("endplan")

    manifest = ("\n".join(lines) + "\n").encode("utf-8")
    header = MAGIC + struct.pack("<Q", len(manifest)) + manifest
    header += b"\0" * ((-len(header)) % 16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for blob in blobs:
            f.write(blob)
    print(f"wrote {out_path} ({out_path.stat().st_size / 2**20:.1f} MiB)")


def refresh_runtime_modules(pack_path: Path) -> None:
    """Builds the runtime's own modules again and puts them in place of those of an existing pack."""
    data = pack_path.read_bytes()
    if data[:8] != MAGIC:
        raise SystemExit(f"{pack_path} is not a pack")
    (manifest_bytes,) = struct.unpack("<Q", data[8:16])
    lines = data[16:16 + manifest_bytes].decode("utf-8").split("\n")
    blob_start = 16 + manifest_bytes
    blob_start += (-blob_start) % 16
    blobs = data[blob_start:]
    names = [build.variant_name(extra, {}) for extra in RUNTIME_MODULES]
    records = {}
    for i, line in enumerate(lines):
        fields = line.split(" ")
        if fields[0] == "module" and fields[4] in names:
            records[fields[4]] = (i, int(fields[1]), int(fields[2]), int(fields[3]))
    if sorted(records) != sorted(names):
        raise SystemExit(f"{pack_path} lacks the modules {names}: export it anew")
    first = min(offset for _, _, offset, _ in records.values())
    if any(line.startswith(("module ", "weight ")) and int(line.split(" ")[2]) > first and line.split(" ")[4] not in names for line in lines):
        raise SystemExit(f"{pack_path}: the runtime's modules are not its last blobs: export it anew")
    blobs = blobs[:first]
    for name, extra in zip(names, RUNTIME_MODULES):
        cubin, _log = build.build(extra, {})
        module = Path(cubin).read_bytes()
        i, index, _offset, _size = records[name]
        lines[i] = f"module {index} {len(blobs)} {len(module)} {name}"
        blobs += module + b"\0" * ((-len(module)) % 16)
    manifest = "\n".join(lines).encode("utf-8")
    header = MAGIC + struct.pack("<Q", len(manifest)) + manifest
    header += b"\0" * ((-len(header)) % 16)
    scratch = pack_path.with_suffix(".pack.new")
    with open(scratch, "wb") as f:
        f.write(header)
        f.write(blobs)
    scratch.replace(pack_path)
    print(f"replaced {', '.join(names)} in {pack_path} ({pack_path.stat().st_size / 2**20:.1f} MiB)")


def main() -> None:
    argv = sys.argv[1:]
    out = None
    do_tune = False
    refresh = False
    extent = network_extent
    positional = []
    i = 0
    while i < len(argv):
        if argv[i] == "--out":
            out = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--tune":
            do_tune = True
            i += 1
        elif argv[i] == "--vendor-extent":
            extent = vendor_extent
            i += 1
        elif argv[i] == "--refresh-shared":
            refresh = True
            i += 1
        else:
            positional.append(argv[i])
            i += 1
    which = positional[0] if positional else "small"
    if refresh:
        refresh_runtime_modules(out or cuenv.ROOT / "build" / "packs" / f"vdlss_{which}.pack")
        return
    sizes = [tuple(int(v) for v in a.split("x")) for a in positional[1:]] or [(1920, 1080)]
    export(which, sizes, out or cuenv.ROOT / "build" / "packs" / f"vdlss_{which}.pack", do_tune=do_tune, extent=extent)


if __name__ == "__main__":
    main()
