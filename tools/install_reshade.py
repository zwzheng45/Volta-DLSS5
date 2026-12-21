"""Install the local Volta ReShade build for one Windows game. Run with --dry-run to inspect changes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from fetch_reshade_sdk import DLL_FILE
import installer_native as sr

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
NATIVE = BUILD / "native"
RESHADE = ROOT / "tools/reshade-sdk" / DLL_FILE[0]
PREVIOUS_ADDON = "6bb2f9dc9a8cc1fe07295578663988164d82e625e2a6ae21cd92f691830a7fe3"
# OptiScaler v10.0.0-pre1_20261217_ce7aba6e (nightly-20261217).
# Both the provider ABI and the INI keys depend on this build.
OPTISCALER_SHA256 = {
    "OptiScaler.dll": "c47e0325d4e684d175dbc25aa3870e959a3bf54fa8154f9fb5e031c3fd244dc2",
    "OptiScaler.ini": "97f5420b8c1bfeb26828e3244f9bec547fddc95d646a951a9e7b8197e5d64865",
    "OptiScaler/amd_fidelityfx_loader_dx12.dll": "e2191d3c0828be45eb8affd4e3ec0378f2293adc345b772a7170edcf3b021ecb",
    "OptiScaler/amd_fidelityfx_upscaler_dx12.dll": "aad4fccccb29084a655f9a4f9f613bd22c8c03fb4a0f8840148cc6543b4ccace",
    "OptiScaler/libxess.dll": "251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7",
}


def digest(source: Path | bytes) -> str:
    if isinstance(source, bytes):
        return hashlib.sha256(source).hexdigest()
    with source.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def update_ini(data: bytes, section: str, changes: dict[str, str]) -> bytes:
    """Replace only the requested keys. Keep comments, language, presets and per-pass controls."""
    lines = data.decode("utf-8-sig").splitlines()
    header = f"[{section}]"
    start = next((i for i, s in enumerate(lines) if s.strip().casefold() == header.casefold()), None)
    if start is None:
        start = len(lines) + 1
        lines.extend(["", header])
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    for key, value in changes.items():
        indices = [i for i in range(start + 1, end) if lines[i].partition("=")[0].strip().lower() == key.lower()]
        if indices:
            for i in indices:
                lines[i] = f"{key}={value}"
        else:
            lines.insert(end, f"{key}={value}")
            end += 1
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def detect(exe: Path, mode: str = "auto") -> bool:
    """Look inside one game only, including the common Unreal Engine plugin layout."""
    if mode != "auto":
        return mode == "dlss"
    return any(name in sr.DLSS for name, _, _ in sr.libraries(exe))


def profile_options(exe):
    return dict(EnableDlssInputs="true", EnableXeSSInputs="false", EnableFsr2Inputs="false",
                EnableFsr3Inputs="false", EnableFfxInputs="false", TargetProcessName=exe.name,
                XeSSPath=str(exe.parent / "OptiScaler/libxess.dll"), LoadReshade="true")


def profile_section(key):
    return {"XeSSPath": "Libraries", "TargetProcessName": "ProcessFilter",
            "LoadReshade": "Plugins"}.get(key, "Inputs")


def profile_errors(exe, text):
    entries = {}
    section = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().casefold()
        elif "=" in line:
            name, _, val = line.partition("=")
            entries.setdefault((section, name.strip().casefold()), []).append(val.strip().casefold())
    for key, value in profile_options(exe).items():
        if entries.get((profile_section(key).casefold(), key.casefold())) != [value.casefold()]:
            yield key


def dlss_files(exe: Path, package: Path, native: Path, reshade: Path, *, repair=False, managed=False) -> dict[str, Path | bytes]:
    """Use only the pinned provider ABI and runtime files, leaving the game's nvngx_dlss.dll alone."""
    def verified(name: str) -> Path:
        file = package / name
        if digest(file) != OPTISCALER_SHA256[name]:
            raise ValueError(f"Unexpected OptiScaler package file: {file}")
        return file

    base = exe.parent
    config = verified("OptiScaler.ini").read_text(encoding="utf-8-sig")
    options = dict(**profile_options(exe), Dx12Upscaler="xess",
                   UseFsr2Inputs="false", UseFsr3Inputs="false", UseFfxInputs="false",
                   FGInput="nofg", FGOutput="nofg",
                   UpscaleRatioOverrideEnabled="false", UpscaleRatioOverrideValue="auto",
                   OverlayMenu="false", LoadAsiPlugins="false", CheckForUpdate="false",
                   LogToFile="true", LogLevel="2", LogToConsole="false", OpenConsole="false",
                   Dxgi="false", Registry="false")
    for key, value in options.items():
        config, count = re.subn(r"(?m)^" + key + r"=.*$", lambda _: f"{key}={value}", config)
        if count != 1:
            raise ValueError(f"Ambiguous or missing OptiScaler setting: {key}")
    fsr = verified("OptiScaler/amd_fidelityfx_upscaler_dx12.dll")
    files = {
        "ReShade64.dll": reshade,
        "OptiScaler.ini": config.encode("utf-8"),
        "OptiScaler/volta_output.ini": b"[Volta]\r\nNative=0\r\n",
        "OptiScaler/libxess.dll": native / "volta_xess_provider.dll",
        "OptiScaler/backend/volta_xess_backend.dll": verified("OptiScaler/libxess.dll"),
        "OptiScaler/amd_fidelityfx_loader_dx12.dll": verified("OptiScaler/amd_fidelityfx_loader_dx12.dll"),
        "OptiScaler/amd_fidelityfx_upscaler_dx12.dll": fsr,
        "OptiScaler/custom/VoltaFSR/ffx/volta_fsr.dll": native / "volta_fsr.dll",
        "OptiScaler/custom/VoltaFSR/ffx/backend/volta_fsr_backend.dll": fsr,
        "dxgi.dll": verified("OptiScaler.dll"),
    }
    # The panel writes the selected backend, native toggle and render ratio.
    # Reinstalling must not undo that choice or reset other OptiScaler options.
    if managed or ((base / "dxgi.dll").is_file() and digest(base / "dxgi.dll") == OPTISCALER_SHA256["OptiScaler.dll"]):
        existing = base / "OptiScaler.ini"
        if existing.is_file():
            text = existing.read_text(encoding="utf-8-sig")
            errors = list(profile_errors(exe, text))
            if errors and not (repair and managed):
                raise ValueError(f"Conflicting OptiScaler profile: {', '.join(errors)} in {existing}")
            fixed = existing.read_bytes()
            for key in errors:
                fixed = update_ini(fixed, profile_section(key), {key: options[key]})
            if list(profile_errors(exe, fixed.decode("utf-8-sig"))):
                raise ValueError(f"Ambiguous OptiScaler profile: {existing}")
            files["OptiScaler.ini"] = fixed if errors else existing
        output = base / "OptiScaler/volta_output.ini"
        if output.is_file():
            files["OptiScaler/volta_output.ini"] = output
    return files


class InstallPlan(dict):
    def __init__(self, mode, dlss, repair):
        super().__init__()
        self.mode, self.dlss, self.repair = mode, dlss, repair
        self.native = {}


def find_native(exe, native, owned, *, repair=False):
    """Return eligible (original, backend) pairs, including already managed adapters."""
    found, unsupported = {}, []
    used = set()
    paths = {name: file for key, name, file in sr.libraries(exe) if key in sr.NATIVE}
    for name, record in owned.items():
        if record.get("native"):
            paths[name] = sr.target(exe, name)
    for name, file in paths.items():
        adapter = sr.NATIVE[file.name.lower()]
        backend = sr.backend_name(name)
        existing = owned.get(name, {}).get("native")
        if not existing and (repair or not file.is_file() or not sr.compatible(file, adapter, native)):
            unsupported.append(name)
            continue
        if backend.casefold() in used or (not existing and sr.target(exe, backend).exists()):
            raise ValueError(f"Conflicting native backend: {sr.target(exe, backend)}")
        used.add(backend.casefold())
        found[name] = (adapter, backend)
    return found, unsupported


def secondary_loader(exe, info):
    """Offer a separate OptiScaler slot only on new installs. Never displace an unknown DXGI."""
    if info:
        return "winmm.dll" in info["files"]
    dxgi = exe.parent / "dxgi.dll"
    return (dxgi.is_file() and digest(dxgi) not in (DLL_FILE[1], OPTISCALER_SHA256["OptiScaler.dll"])
            and not (exe.parent / "winmm.dll").exists())


def preview(exe, mode, native, storage):
    dlss = detect(exe, mode)
    found, unsupported = ({}, []) if mode == "present" else find_native(
        exe, native, read_receipt(exe, storage).get("files", {}))
    labels = (["DLSS → XeSS"] if dlss else []) + sorted({a.label for a, _ in found.values()})
    line = "  +  ".join(labels) or "Present"
    zh, en = [f"预计接入  {line}"], [f"Detected routes  {line}"]
    if dlss:
        zh.append("在游戏画质菜单中选择 DLSS。已安装时保留原后端。")
        en.append("Select DLSS in the game. Your existing backend choice is preserved.")
        if secondary_loader(exe, read_receipt(exe, storage)):
            zh.append("保留已有 dxgi.dll。经确认后使用独立的 winmm.dll 加载 OptiScaler。")
            en.append("Keep the existing dxgi.dll and use winmm.dll for OptiScaler with your approval.")
    for name, (adapter, _) in found.items():
        zh.append(f"原生 {adapter.label}  ·  {name}")
        en.append(f"Native {adapter.label}  ·  {name}")
    if found:
        zh.append("选择游戏原生 FSR 或 XeSS 时自动跟随。调整原库前会单独确认。")
        en.append("Follows the game's native upscaler. File changes require confirmation.")
    for name in unsupported:
        zh.append(f"接口或版本不匹配，保留原件  ·  {name}")
        en.append(f"Unsupported interface or version, left intact  ·  {name}")
    if not labels:
        zh.append("未接入超分时，NR 在 Present 阶段处理最终画面。")
        en.append("Without a connected upscaler, NR processes the final frame at Present.")
    return "\n".join(zh), "\n".join(en)


def plan(exe: Path, pack: Path, package: Path, mode: str, *, native: Path | None = None,
         reshade: Path | None = None, storage: Path | None = None, repair=False) -> InstallPlan:
    if not exe.is_file() or exe.suffix.lower() != ".exe":
        raise ValueError(f"Select the game executable: {exe}")
    base, native, reshade = exe.parent, native or NATIVE, reshade or RESHADE
    info = read_receipt(exe, storage)
    owned = info.get("files", {})
    if repair and not owned:
        raise ValueError(f"No installation record for {exe}")
    previous_dlss = info.get("dlss", "OptiScaler.ini" in owned)
    if repair:
        mode = info.get("mode", "auto")
    dlss = previous_dlss if repair else detect(exe, mode)
    files = InstallPlan(mode, dlss, repair)
    if digest(reshade) != DLL_FILE[1]:
        raise ValueError(f"ReShade checksum mismatch: {reshade}")
    if mode != "present":
        found, unsupported = find_native(exe, native, owned, repair=repair)
        for name in unsupported:
            print("Skipped incompatible or unmanaged native library:", name)
        for name, (adapter, backend) in found.items():
            print(f"Native {adapter.label}:", name)
            original = sr.target(exe, name)
            record = owned.get(name)
            if record:
                original = backup_source(receipt_path(exe, storage), name, record)
                if not original or not sr.compatible(original, adapter, native):
                    raise ValueError(f"Incompatible original backup: {name}")
            files.native[name] = digest(original)
            files[backend] = original
            files[name] = native / adapter.binary
    print(f"{exe.name}: " + ("OptiScaler with DLSS input" if dlss else
          "ReShade with native upscalers" if files.native else "ReShade with Present"))
    if dlss:
        loaders = dlss_files(exe, package, native, reshade, repair=repair, managed="OptiScaler.ini" in owned)
        if secondary_loader(exe, info):
            loaders["winmm.dll"] = loaders.pop("dxgi.dll")
    else:
        loaders = {"dxgi.dll": reshade}
    ini = base / "ReShade.ini"
    data = ini.read_bytes() if ini.exists() else b"[GENERAL]\r\nEffectSearchPaths=.\\reshade-shaders\\Shaders\r\n"
    if dlss or files.native or previous_dlss:
        changes = dict(OptiScalerDlssOnly=str(int(dlss)), ManageDlssOutput=str(int(dlss)))
        if (not owned and not isinstance(loaders.get("OptiScaler.ini"), Path)) or (owned and previous_dlss != dlss):
            changes.update(Route="0", Position="5", Temporal="2")
        data = update_ini(data, "VOLTA-DLSS5", changes)
    files.update({"volta-dlss5.addon64": native / "volta-dlss5.addon64",
                  "reshade-shaders/Shaders/VoltaDLSS5.fx": native / "VoltaDLSS5.fx",
                  "vdlss_small.pack": pack, "ReShade.ini": data, **loaders})
    return files


def require_closed(exe: Path) -> None:
    rows = subprocess.check_output([str(Path(os.environ["SystemRoot"]) / "System32/tasklist.exe"), "/FO", "CSV", "/NH"],
                                   creationflags=subprocess.CREATE_NO_WINDOW).decode("mbcs", errors="replace")
    if any(row and row[0].casefold() == exe.name.casefold() for row in csv.reader(rows.splitlines())):
        raise ValueError(f"Close {exe.name} before installation")


def receipt_path(exe: Path, storage: Path | None = None) -> Path:
    key = hashlib.sha256(str(exe.resolve()).casefold().encode()).hexdigest()
    if not storage:
        storage = Path(os.environ["LOCALAPPDATA"]) / "Volta-DLSS5"
    # Retain the original source installer records during an upgrade.
    old = BUILD / "reshade-backups" / f"{key}.json"
    path = storage / "reshade-backups" / f"{key}.json"
    if not getattr(sys, "frozen", False) and old.is_file() and not path.exists():
        return old
    return path


_TARGETS = {"volta-dlss5.addon64", "reshade-shaders/Shaders/VoltaDLSS5.fx", "vdlss_small.pack", "winmm.dll",
            "ReShade.ini", "dxgi.dll", "ReShade64.dll", "OptiScaler.ini", "OptiScaler/volta_output.ini",
            "OptiScaler/libxess.dll", "OptiScaler/backend/volta_xess_backend.dll",
            "OptiScaler/amd_fidelityfx_loader_dx12.dll", "OptiScaler/amd_fidelityfx_upscaler_dx12.dll",
            "OptiScaler/custom/VoltaFSR/ffx/volta_fsr.dll", "OptiScaler/custom/VoltaFSR/ffx/backend/volta_fsr_backend.dll"}


def validate_targets(exe, names, originals):
    allowed = _TARGETS.copy()
    for name in originals:
        path = sr.target(exe, name)
        if (path.name.lower() not in sr.NATIVE or name in _TARGETS or
                any(part.lower() in sr.SKIP for part in Path(name).parts)):
            raise ValueError(f"Invalid native library: {name}")
        allowed.update((name, sr.backend_name(name)))
    if set(names) - allowed or len({sr.target(exe, n) for n in names}) != len(names):
        raise ValueError("Invalid installation manifest")


def read_receipt(exe, storage=None):
    path = receipt_path(exe, storage)
    if not path.is_file():
        return {}
    info = json.loads(path.read_text(encoding="utf-8"))
    if Path(info["game"]) != exe:
        raise ValueError(f"Wrong game in {path}")
    owned = info["files"]
    originals = {n for n, r in owned.items() if r.get("native")}
    validate_targets(exe, set(owned) | set(info.get("expected", {})), originals)
    for name in originals:
        if not owned[name]["before"] or owned.get(sr.backend_name(name), {}).get("after") != owned[name]["before"]:
            raise ValueError(f"Invalid native library record: {name}")
    return info


def backup_source(receipt, name, record):
    if not record["before"]:
        return None
    folder = receipt.parent / record["backup"]
    original = folder / name
    if (folder.parent != receipt.parent or original.resolve() != original or not original.is_file()
            or digest(original) != record["before"]):
        raise ValueError(f"Missing or invalid original backup: {original}")
    return original


def check(exe: Path, storage=None) -> tuple[bool, str, str]:
    """Read-only audit. Editable settings can change without invalidating binary ownership."""
    info = read_receipt(exe, storage)
    owned = info.get("files", {})
    if not owned:
        raise ValueError(f"No installation record for {exe}")
    expected = info.get("expected", {n: r["after"] for n, r in owned.items()})
    issues = []

    def note(zh, en, name):
        issues.append((f"{zh}  ·  {name}", f"{en}  ·  {name}"))

    for name, sha in expected.items():
        path = sr.target(exe, name)
        if not path.is_file():
            note("文件缺失", "Missing", name)
        elif not name.endswith(".ini") and digest(path) != sha:
            note("版本变化或文件冲突", "Changed file or version conflict", name)
        elif info.get("dlss", "OptiScaler.ini" in owned):
            if name == "OptiScaler.ini":
                for key in profile_errors(exe, path.read_text(encoding="utf-8-sig")):
                    note("接管配置异常", "Integration setting mismatch", f"{name} / {key}")
            elif name == "ReShade.ini":
                text = path.read_text(encoding="utf-8-sig")
                section = re.search(r"(?ims)^\[VOLTA-DLSS5\]\s*$(.*?)(?=^\[|\Z)", text)
                for key in ("OptiScalerDlssOnly", "ManageDlssOutput"):
                    if not section or not re.search(rf"(?im)^{key}\s*=\s*1\s*$", section[1]):
                        note("接管配置异常", "Integration setting mismatch", f"{name} / {key}")
    for name, record in owned.items():
        try:
            backup_source(receipt_path(exe, storage), name, record)
        except (ValueError, OSError):
            note("原始备份损坏或缺失", "Original backup missing or damaged", name)
    if not issues:
        return (False, f"已核对 {len(expected)} 个文件及相关备份，安装完整。实际接入方式请在游戏内查看。",
                f"Verified {len(expected)} files and their backups. Check the active input in the game.")
    return True, "\n".join(x[0] for x in issues), "\n".join(x[1] for x in issues)


def command_confirmation(report, approval=None):
    """Headless operations require the fingerprint of this exact preview, never a saved preference."""
    def confirm(zh, en):
        report(zh + "\n\n" + en)
        token = digest(en.encode("utf-8"))
        report(f"--approve {token}")
        return approval == token
    return confirm


def install(exe: Path, files: dict[str, Path | bytes], dry_run: bool, *,
            remove=False, storage: Path | None = None, confirm=None) -> Path | None:
    """Prepare every original before writing. Roll back the whole change on failure."""
    receipt = receipt_path(exe, storage)
    old_hash = digest(receipt) if receipt.is_file() else None
    info = read_receipt(exe, storage)
    owned = info.get("files", {})
    if remove and not owned:
        raise ValueError(f"No installation record for {exe}")
    originals = getattr(files, "native", {})
    validate_targets(exe, files, originals)
    protected = set(originals) | {n for n, r in owned.items() if r.get("native")}
    pairs = {sr.backend_name(n): n for n in protected}
    desired = {} if remove else dict(files)
    for name, record in owned.items():
        original = backup_source(receipt, name, record)
        if name not in desired:
            desired[name] = original
    changes, expected, adopted = {}, {}, set()
    for name, source in desired.items():
        dst = sr.target(exe, name)
        before = digest(dst) if dst.exists() else None
        after = digest(source) if source is not None else None
        if name in files:
            expected[name] = after
        if name in protected:
            required = owned[name]["after"] if name in owned else originals[name]
            recover_missing = (not before and name in owned and (remove or getattr(files, "repair", False)))
            if before != required and not recover_missing:
                raise ValueError(f"Original DLL changed or missing. No files were written: {dst}")
        if name in pairs and name not in owned and before:
            raise ValueError(f"Conflicting native backend: {dst}")
        if before == after:
            if (name in owned and before != owned[name]["after"] and name in files and not name.endswith(".ini")):
                if name not in {"volta-dlss5.addon64", "vdlss_small.pack", "reshade-shaders/Shaders/VoltaDLSS5.fx"}:
                    raise ValueError(f"Conflicting file, left unchanged: {dst}")
                adopted.add(name)
            continue
        unchanged = name in owned and (before == owned[name]["after"] or name.endswith(".ini"))
        can_repair = (getattr(files, "repair", False) and name in owned and
                      name in {"volta-dlss5.addon64", "vdlss_small.pack", "reshade-shaders/Shaders/VoltaDLSS5.fx"})
        existing_reshade = name == "dxgi.dll" and name not in owned and before == DLL_FILE[1]
        previous_addon = name == "volta-dlss5.addon64" and name not in owned and before == PREVIOUS_ADDON
        if (before and not unchanged and not can_repair and name not in originals and
                name != "ReShade.ini" and not existing_reshade and not previous_addon):
            raise ValueError(f"Conflicting file, left unchanged: {dst}")
        changes[name] = dict(before=before, after=after)
        print("Remove" if source is None else "Update" if before else "Add", dst)
    # Native adapters and their backends are a single consent boundary. The
    # fingerprint binds a CLI preview to game, receipt, paths and file versions.
    affected = sorted(n for n in protected if n in changes or sr.backend_name(n) in changes)
    alternate = "winmm.dll" in changes and "winmm.dll" in files
    if affected or alternate:
        lines = []
        for name in affected:
            op = "Install" if name not in owned else "Update" if name in originals else "Restore"
            lines.append((op, sr.target(exe, name), sr.target(exe, sr.backend_name(name))))
        sign = digest(json.dumps([str(exe), old_hash, changes], sort_keys=True).encode())[:16]
        def describe(en):
            verbs = {"Install": "备份并接入", "Update": "更新或修复", "Restore": "还原"}
            prompt = "Allow these native library changes?" if en else "是否允许以下原版超分库改动？"
            folder = "Backup folder" if en else "备份目录"
            items = [f"{op if en else verbs[op]}  ·  {lib}\n    ↔ {backend}" for op, lib, backend in lines]
            if alternate:
                items.append(("Keep dxgi.dll and load OptiScaler via " if en else
                              "保留 dxgi.dll，另用以下文件加载 OptiScaler\n") + str(exe.parent / "winmm.dll"))
            return "\n\n".join([prompt, str(exe), *items, f"{folder}\n{receipt.parent}", sign])
        yes = confirm and confirm(describe(False), describe(True))
        if not dry_run and not yes:
            raise InterruptedError("Cancelled. Native library changes require approval. No game files written.")
    if dry_run or (not changes and not remove and not adopted):
        return None
    require_closed(exe)
    if (digest(receipt) if receipt.exists() else None) != old_hash:
        raise ValueError("Installation record changed during preview")
    backup = receipt.parent / (exe.stem + datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))
    backup.mkdir(parents=True)
    print("Backup:", backup)
    (backup / "manifest.json").write_text(json.dumps(dict(game=str(exe), files=changes), indent=2), encoding="utf-8")
    active = {name: val for name, val in owned.items() if name in files and not remove}
    for name in adopted:
        active[name] = dict(active[name], after=expected[name])
    for name, entry in changes.items():
        if entry["before"]:
            saved = backup / name
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sr.target(exe, name), saved)
            if digest(saved) != entry["before"]:
                raise ValueError(f"File changed during backup: {name}")
        if name in files and not remove:
            active[name] = dict(owned.get(name, dict(backup=backup.name, before=entry["before"])), after=entry["after"])
            if name in originals:
                active[name]["native"] = True
        if name in pairs and pairs[name] not in owned and name in files:
            desired[name] = backup / pairs[name]
    for name in originals:
        if expected[sr.backend_name(name)] != originals[name]:
            raise ValueError(f"Native library changed during preparation: {name}")
    written = []
    try:
        for name, entry in changes.items():
            target = sr.target(exe, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = desired[name]
            if source is None:
                if digest(target) != entry["before"]:
                    raise ValueError(f"File changed during removal: {target}")
                target.unlink()
                written.append(name)
                continue
            # Keep the rename on the same volume. Windows can still report a
            # staging directory as non-empty just after a successful rename.
            stream = tempfile.NamedTemporaryFile(dir=target.parent, prefix=".volta-", suffix=".tmp", delete=False)
            tmp = Path(stream.name)
            try:
                with stream:
                    if isinstance(source, bytes):
                        stream.write(source)
                    else:
                        with source.open("rb") as src:
                            shutil.copyfileobj(src, stream)
                if digest(tmp) != entry["after"] or (digest(target) if target.exists() else None) != entry["before"]:
                    raise ValueError(f"File changed during installation: {target}")
                os.replace(tmp, target)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            written.append(name)
        if remove:
            receipt.unlink()
        else:
            pending = backup / "active.json"
            data = dict(game=str(exe), mode=getattr(files, "mode", "auto"), dlss=getattr(files, "dlss", False),
                        files=active, expected=expected)
            pending.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(pending, receipt)
    except BaseException:
        for name in reversed(written):
            target = sr.target(exe, name)
            if changes[name]["before"]:
                shutil.copy2(backup / name, target)
            else:
                target.unlink()
        raise
    return backup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--mode", choices=("auto", "dlss", "present"), default="auto")
    parser.add_argument("--optiscaler", type=Path, default=BUILD / "optiscaler-pinned")
    parser.add_argument("--pack", type=Path, default=BUILD / "packs/vdlss_small.pack")
    parser.add_argument("--dry-run", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--uninstall", action="store_true", help="restore the files managed by this installer")
    action.add_argument("--check", action="store_true", help="audit this installation without writes")
    action.add_argument("--repair", action="store_true", help="restore missing managed files")
    parser.add_argument("--approve", help="fingerprint from this operation's --dry-run preview")
    args = parser.parse_args()
    try:
        exe = args.exe.resolve()
        if args.check:
            issues, zh, en = check(exe)
            print(zh, en, sep="\n")
            raise SystemExit(2 if issues else 0)
        files = {} if args.uninstall else plan(exe, args.pack, args.optiscaler, args.mode, repair=args.repair)
        install(exe, files, args.dry_run, remove=args.uninstall, confirm=command_confirmation(print, args.approve))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
