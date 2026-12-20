"""CPU-only tests for model_tool.exe. Example after building the executable and template:

    python tools/test_model_tool.py --old build/packs/vdlss_small-before-motion.pack
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from model_template import MAGIC, MODULES, OUT, PACK, ROOT, WEIGHTS


def digest(path: Path) -> bytes:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def audit(template: bytes, reference: bytes) -> None:
    """Check that the entire payload is accounted for by the public layouts and local compiler outputs."""
    assert template[:8] == MAGIC and template[40:72] == reference
    h, r = struct.unpack_from("<QQ", template, 72)
    header = template[88:88 + h].decode("ascii")
    recipes = template[88 + h:88 + h + r].decode("ascii").splitlines()
    modules = template[88 + h + r:]
    assert "param blend_scale f @B\n" in header
    assert not re.search(r"\bf[0-9a-fA-F]{8}\b", header)
    assert len(recipes) == header.count("\nweight ") + 1
    assert len(recipes[0].split()) == 7 and all(v.isdecimal() for v in recipes[0].split())
    assert all(re.fullmatch(r"(zero|merge|head|copy|diag|scale|global|swizzle|affine|pack|expand|transpose)( \d+){4}", line)
               for line in recipes[1:])
    cursor = 0
    for line in header.splitlines():
        if line.startswith("module "):
            name = line.split()[-1]
            assert re.fullmatch("[a-zA-Z0-9_]+", name)
            code = (MODULES / f"{name}.cubin").read_bytes()
            assert modules[cursor:cursor + len(code)] == code
            cursor += len(code)
    assert cursor == len(modules)
    print("Template contains layout instructions, redacted plan and project cubins only.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=OUT.parent / "model_tool.exe")
    parser.add_argument("--template", type=Path, default=OUT)
    parser.add_argument("--reference", type=Path, default=PACK)
    parser.add_argument("--old", type=Path, default=PACK)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    reference = digest(args.reference)
    template = args.template.read_bytes()
    audit(template, reference)
    work = ROOT / "build/model_tool_test"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        directory = Path(tmp)
        output = directory / "本地模型.pack"

        def run(source: Path, success: bool, layout: Path = args.template) -> None:
            result = subprocess.run([args.exe, source, output, layout], timeout=60, capture_output=True)
            if success:
                assert result.returncode == 0, result.stderr
                assert digest(output) == reference
                print(f"Verified {source.name} -> byte-identical pack.")
            else:
                assert result.returncode == 1, (result.returncode, result.stderr)
                assert not output.with_suffix(".pack.tmp").exists()

        run(args.weights, True)
        run(args.old, False)
        assert digest(output) == reference
        output.unlink()
        run(args.old, True)
        output.unlink()
        run(directory / "not-a-model.dll", False)
        bad = directory / "short.pack"
        bad.write_bytes(b"VDLSSPK1" + b"\xff" * 8)
        run(bad, False)
        bad.write_bytes(struct.pack("<Q", 2) + b"{}bad weights")
        run(bad, False)
        corrupted = directory / "corrupt.vdt"
        corrupted.write_bytes(template[:-1] + bytes([template[-1] ^ 1]))
        run(args.old, False, corrupted)
        assert not output.exists()
        print("Refused overwrite, DLL, malformed sources and damaged template.")


if __name__ == "__main__":
    main()
