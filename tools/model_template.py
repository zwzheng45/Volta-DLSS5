"""Build the weight-free V100 Small template from a locally exported pack and its logical tensors.

    python tools/model_template.py [--pack ...] [--weights ...] [--modules build/ptx] [--out ...]

Only this developer step uses Python. No GPU, PyTorch or third-party Python packages are needed.
The template contains project cubins, a launch plan without model scalars, tensor layout instructions
and checksums. Model data is supplied by the player to model_tool.exe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "build/packs/vdlss_small.pack"
WEIGHTS = ROOT / "models/weights/dlssnr-small-weights-logical.safetensors"
MODULES = ROOT / "build/ptx"
OUT = ROOT / "build/native/vdlss_small.vdt"
MAGIC = b"VDLSST01"
WIN32 = (0, 1, 2, 28, 29, 30)


def require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def recipe(tensors: dict, name: str, size: int) -> str:
    """Describe Engine._prepare in terms of offsets into the logical tensor data section."""
    if name == "_dummy":
        return "zero 0 0 0 0"
    i, layer = name.split(".", 1)
    prefix = f"block{i}."
    small = int(i) in WIN32
    fragment = layer.endswith(".p")
    layer = layer.removesuffix(".p")

    def tensor(suffix: str) -> tuple[int, list[int], int]:
        candidates = [t for key, t in tensors.items() if key.startswith(prefix) and key.endswith("." + suffix)]
        require(len(candidates) == 1, f"{name}: ambiguous or absent tensor {suffix}")
        t = candidates[0]
        start, end = t["data_offsets"]
        require(t["dtype"] == ("F32" if suffix == "attn_scale" else "F16"), f"{name}: unexpected precision")
        return start, t["shape"], end - start

    if name == "30.w_in":
        return f"merge {tensor('inp_merge_sin')[0]} {tensor('inp_merge_cos')[0]} 0 0"
    if name == "30.w_out":
        return f"head {tensor('out_gain')[0]} {tensor('out_conv_weight')[0]} 0 0"
    key = {
        "w_in": "input_adapter_weight", "w1": "weight1" if small else "layer1.weight", "w2": "weight2",
        "w0": "layer0.weight", "w3": "weight3", "w_down": "layer4.weight" if int(i) == 10 else "weight0",
        "w_up": "weight0", "w_conv": "conv_weight", "w_qkv": "qkv_weight", "w_proj": "projection_weight",
        "w_exp": "ffn_expand_weight", "w_bp": "ffn_branch_projection_weight", "w_out": "ffn_output_projection_weight",
        "w_first": "first_projection_weight", "w_ge": "group_expand_weight", "w_gp": "group_project_weight",
        "d_ffn": "ffn_cos_skip", "d_attn": "attn_cos_skip", "bias": "attn_bias", "q_scale": "attn_scale",
        "sin": "inp_upsample_sin" if int(i) == 19 else "sin",
    }[layer]
    offset, shape, length = tensor(key)
    k = n = 0
    if layer in ("d_ffn", "d_attn", "sin"):
        op = "diag" if small and layer != "sin" else "copy"
    elif layer == "bias":
        op = "swizzle" if shape[0] in (1, 16) else "affine"
    elif layer == "q_scale":
        op = "global" if 11 <= int(i) <= 18 else "scale"
    elif layer == "w_exp":
        op, k, n = "expand", shape[2] * shape[3], 128
    elif layer == "w_bp":
        op, k, n = "pack", 128, 32
    else:
        k, n = shape[-2:]
        direct = small and layer not in ("w_down", "w_up")
        op = "pack" if direct or fragment or layer in ("w_ge", "w_gp") or k % 32 or n % 64 else "transpose"
    require(size == (length * 16 if op == "diag" else length), f"{name}: mismatched tensor size")
    return f"{op} {offset} 0 {k} {n}"


def build(pack: Path, weights: Path, modules: Path, output: Path) -> None:
    require(output.resolve() not in (pack.resolve(), weights.resolve()) and output.suffix == ".vdt", "choose a separate .vdt output")
    with weights.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        require(0 < length < 1 << 20, "expected Small logical safetensors")
        tensors = json.loads(f.read(length))
        tensor_hash = hashlib.file_digest(f, "sha256").digest()
    with pack.open("rb") as f:
        require(f.read(8) == b"VDLSSPK1", "expected a locally exported VDLSSPK1 pack")
        length, = struct.unpack("<Q", f.read(8))
        require(0 < length < 16 << 20, "invalid manifest length")
        lines = f.read(length).decode("ascii").splitlines()
        base = (16 + length + 15) & ~15
        require(lines[0] == "model small", "only Small is supported")
        cubes = bytearray()
        recipes = []
        # These seven model scalars occur outside the weight blobs. Preserve only their positions.
        scalars = ["block30.layer0.blend_scale", *(f"block{i}.layer0.attn_scale" for i in WIN32)]
        recipes.append(" ".join(str(tensors[name]["data_offsets"][0]) for name in scalars))
        q = plans = blend = 0
        shared = False
        for i, line in enumerate(lines):
            fields = line.split()
            kind = fields[0]
            if kind in ("module", "weight"):
                _, _, offset, size, name = fields
                if kind == "weight":
                    recipes.append(recipe(tensors, name, int(size)))
                else:
                    # Read from the compiler's output directory, never by copying pack ranges into the template.
                    require(re.fullmatch("[a-zA-Z0-9_]+", name) is not None, "bad module name")
                    code = (modules / (name + ".cubin")).read_bytes()
                    f.seek(base + int(offset))
                    require(len(code) == int(size) and code.startswith(b"\x7fELF") and f.read(len(code)) == code,
                            f"{name} differs from local build. Re-export the reference pack first.")
                    cubes += code
                    shared |= name == "shared"
            elif kind == "param" and fields[1] == "blend_scale":
                lines[i] = "param blend_scale f @B"
                blend += 1
            elif kind == "launch":
                for j in range(11, len(fields)):
                    if fields[j].startswith("f"):
                        require(fields[2] == "win32" and re.fullmatch(r"f[0-9a-f]{8}", fields[j]) is not None,
                                "unrecognised literal in a launch record")
                        fields[j] = f"@Q{q % len(WIN32)}"
                        q += 1
                lines[i] = " ".join(fields)
            elif kind == "plan":
                plans += 1
            elif kind not in ("model", "param", "buffer", "section", "endplan", "#"):
                raise ValueError(f"unknown manifest record: {kind}")
        require(shared and blend == 1 and plans and q == plans * len(WIN32), "unrecognised Small launch plan")
        f.seek(0)
        target_hash = hashlib.file_digest(f, "sha256").digest()
    manifest = ("\n".join(lines) + "\n").encode("ascii")
    instructions = ("\n".join(recipes) + "\n").encode("ascii")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as out:
        out.write(MAGIC + tensor_hash + target_hash + struct.pack("<QQ", len(manifest), len(instructions)))
        out.write(manifest)
        out.write(instructions)
        out.write(cubes)
    print(f"Wrote {output}: {len(recipes) - 1} conversion instructions, {plans} plans, {len(cubes)} bytes of project code")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in (("pack", PACK), ("weights", WEIGHTS), ("modules", MODULES), ("out", OUT)):
        parser.add_argument("--" + flag, type=Path, default=default)
    args = parser.parse_args()
    build(args.pack, args.weights, args.modules, args.out)
