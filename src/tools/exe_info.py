"""Read-only facts about executables that matter for injection: requested execution level (manifest), machine type,
imported DLLs and whether the file carries an Authenticode signature.

    python -I exe_info.py <exe> [<exe> ...]
"""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path


def info(path: Path) -> None:
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(4096)
        pe = struct.unpack_from("<I", head, 0x3C)[0]
        machine, sections = struct.unpack_from("<HH", head, pe + 4)
        optional = pe + 24
        magic = struct.unpack_from("<H", head, optional)[0]
        directories = optional + (112 if magic == 0x20B else 96)
        security_offset, security_size = struct.unpack_from("<II", head, directories + 4 * 8)
        import_rva, _ = struct.unpack_from("<II", head, directories + 1 * 8)
        section_table = optional + struct.unpack_from("<H", head, pe + 20)[0]
        f.seek(section_table)
        table = f.read(40 * sections)
        layout = []
        for i in range(sections):
            name = table[i * 40:i * 40 + 8].rstrip(b"\0").decode("latin-1")
            vsize, vaddr, rsize, raddr = struct.unpack_from("<IIII", table, i * 40 + 8)
            layout.append((name, vaddr, vsize, raddr, rsize))

        def at(rva: int) -> int | None:
            for _name, vaddr, vsize, raddr, rsize in layout:
                if vaddr <= rva < vaddr + max(vsize, rsize):
                    return raddr + rva - vaddr
            return None

        imports = []
        offset = at(import_rva) if import_rva else None
        while offset is not None and len(imports) < 200:
            f.seek(offset)
            entry = f.read(20)
            if len(entry) < 20:
                break
            name_rva = struct.unpack_from("<I", entry, 12)[0]
            if not name_rva:
                break
            where = at(name_rva)
            if where is None:
                break
            f.seek(where)
            imports.append(f.read(128).split(b"\0")[0].decode("latin-1"))
            offset += 20

        level = None
        f.seek(0)
        tail_scan = 64 << 20
        blocks = [(0, min(size, tail_scan))] if size <= 2 * tail_scan else [(0, tail_scan), (size - tail_scan, tail_scan)]
        for start, length in blocks:
            f.seek(start)
            data = f.read(length)
            match = re.search(rb"requestedExecutionLevel[^>]*level\s*=\s*[\"']([A-Za-z]+)[\"']", data)
            if match:
                level = match.group(1).decode()
                break
    print(f"{path}")
    print(f"  {size / 2**20:.1f} MiB, machine 0x{machine:04x}, sections: {' '.join(s[0] for s in layout)}")
    print(f"  requested execution level: {level or 'not found in the scanned part'}")
    print(f"  Authenticode signature: {'yes' if security_size else 'no'} ({security_size} bytes)")
    print(f"  imports ({len(imports)}): {', '.join(imports)}")


def main() -> None:
    for arg in sys.argv[1:]:
        try:
            info(Path(arg))
        except Exception as error:  # noqa: BLE001 - a report line per file is more useful than a traceback
            print(f"{arg}\n  unreadable: {error}")


if __name__ == "__main__":
    main()
