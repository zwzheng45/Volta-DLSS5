"""Build the standard ZIP and, only with --one-click, a separate local offline ZIP."""
import argparse
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import install_reshade as core
from fetch_reshade_sdk import DLL_FILE, fetch

ROOT, BUILD, BIN = core.ROOT, core.BUILD, core.NATIVE
WORK = BUILD / "installer-work"
OUTPUT = BUILD / "Volta-DLSS5-ReShade.zip"
OFFLINE = BUILD / "Volta-DLSS5-ReShade-OneClick.zip"
ADAPTERS = {
    "OptiScaler/custom/VoltaFSR/ffx": "volta_fsr.dll",
    "OptiScaler/XeSS": "volta_xess_provider.dll",
    "NativeFFX": "volta_native_ffx.dll",
    "XeSS": "volta_xess.dll",
    "NGX": "volta_ngx.dll",
    "FSR2": "volta_fsr2.dll",
    "FSR3": "volta_fsr3.dll",
}
SETUP = BUILD / "Volta-Setup.exe"
FILES = {
    "Volta-Setup.exe": SETUP,
    "INSTALLER-NOTICES.txt": WORK / "INSTALLER-NOTICES.txt",
    "LICENSE": ROOT / "LICENSE",
    "volta-dlss5.addon64": BIN / "volta-dlss5.addon64",
    "reshade-shaders/Shaders/VoltaDLSS5.fx": BIN / "VoltaDLSS5.fx",
    "model-tool/model_tool.exe": BIN / "model_tool.exe",
    "model-tool/vdlss_small.vdt": BIN / "vdlss_small.vdt",
    **{f"optional/{folder}/{dll}": BIN / dll for folder, dll in ADAPTERS.items()},
}
README = """# Volta DLSS 5 · ReShade

解压后运行 Volta-Setup.exe，选择游戏主程序和自己的 Small 模型包或逻辑权重。保持自动检测，点击安装。
安装器会按需下载并校验 ReShade 和 OptiScaler。检测到 DLSS 时会默认接管，进游戏后请在画质设置中选 DLSS。
也会检测原生 FSR 和 XeSS。请核对原版 DLL 的改动，确认后才会部署。游戏更新后可选择“检查与修复”。
详见 [插件安装指南](docs/ReShade.md)、[模型生成指南](docs/ModelTool.md) 和 [手动部署超分适配器](docs/UpscaleAdapters.md)。

Extract the ZIP and run Volta-Setup.exe. Select the game EXE and your own Small pack or logical weights.
Leave Automatic selected and click Install. Setup downloads and verifies missing ReShade and OptiScaler files.
If DLSS is detected, select DLSS in the game. Press Home to open the Volta DLSS 5 panel.
Setup also checks native FSR and XeSS. Review the file changes before approving. Use Check & Repair after game updates.
Close the game before installing, updating or uninstalling. Use only with single-player games that allow mods.
See the [ReShade guide](docs/ReShade.en.md), [model pack guide](docs/ModelTool.en.md)
and [D3D12 upscaling adapter guide](docs/UpscaleAdapters.en.md).
"""
QUICK_START = r"""Volta DLSS 5  /  ReShade  /  离线一键包
Windows x64  ·  Tesla V100 / Titan V  ·  D3D11 / D3D12

1. 退出游戏。完整解压到独立文件夹，让 Volta-Setup.exe 和 Volta-Data 保持同级。
2. 运行 Volta-Setup.exe，选择实际运行游戏的 EXE，保持「自动检测」，点击「安装」。
   已含 Small 模型和运行库。安装时无需联网、单独选模型、安装 Python 或 CUDA Toolkit。
3. 如需调整原版超分 DLL，先核对文件和备份位置，再决定是否同意。拒绝会取消本次操作。
4. 在游戏画质菜单选择 DLSS（默认由 XeSS 处理），或使用已接通的原生 FSR、XeSS。
   按 Home 打开 Volta DLSS 5，查看游戏输入、实际后端和 NR 位置。游戏画质设置由你决定。
   兼容的 D3D12 场景在运动和深度稳定后进入超分后处理。启动时没有深度则使用 Present。
   超分后处理期间仅深度中断时，NR 继续用运动矢量对齐，深度恢复后自动重启遮挡检测。

更新、检查与修复或卸载时，退出游戏后重新运行安装器，选择同一个 EXE。检查只读，修复需另行点击。
备份位于 %LOCALAPPDATA%\Volta-DLSS5\reshade-backups。游戏更新后不要用旧备份覆盖新游戏文件。
仅用于允许模组的单机游戏。请保留 Volta-Data 中的文件。遇到其他加载器冲突时，先按原加载器的说明处理。

Volta DLSS 5  /  ReShade  /  Offline setup

1. Close the game. Extract the full ZIP to its own folder. Keep Volta-Data next to Volta-Setup.exe.
2. Run Volta-Setup.exe, select the actual game EXE, leave Automatic selected and click Install.
   The Small model and runtimes are included. No internet, Python installation or CUDA Toolkit is needed.
3. If native libraries need to change, review the paths and backup location. Declining cancels the operation.
4. Select DLSS in the game (XeSS output by default) or use a connected native FSR or XeSS input.
   Press Home to see the active input, backend and NR stage. Setup leaves game graphics settings untouched.
   On D3D12, NR starts at Present until the scene, motion and depth are stable. It then runs after upscaling.
   If only depth drops out, NR keeps using motion at the same stage until depth checks can resume.

To update, check or uninstall, close the game and select the same EXE in setup.
Check & Repair starts with a read-only scan. Choose Repair separately to make changes.
Backups are stored under %LOCALAPPDATA%\Volta-DLSS5\reshade-backups.
Use only in single-player games that allow mods. For existing loaders, follow their removal instructions first.
"""
SOURCES = """Volta DLSS 5 / Offline components
Small model parameters from NVIDIA DLSSNR 310.9.16, Copyright 2026 NVIDIA CORP.
The project MIT license applies to project code only. Third-party components retain their own terms.
ReShade 6.8.0 with full add-on support · https://github.com/crosire/reshade/tree/v6.8.0
OptiScaler v10.0.0-pre1_20261217_ce7aba6e · https://github.com/optiscaler/OptiScaler/tree/ce7aba6e
OptiScaler, XeSS and FidelityFX binaries · https://github.com/optiscaler/OptiScaler-nightly/releases/tag/nightly-20261217
"""


def packaged_guides() -> dict[str, str]:
    # Keep links between guides local. The source tree and its README are not in the ZIP.
    source = "https://github.com/zwzheng45/Volta-DLSS5/blob/master/"
    guides = {}
    for name in ("ReShade", "ModelTool", "UpscaleAdapters"):
        for suffix in (".md", ".en.md"):
            path = f"docs/{name}{suffix}"
            guides[path] = (ROOT / path).read_text(encoding="utf-8").replace("](../", f"]({source}")
    return guides


def third_party() -> str:
    licence = FILES["LICENSE"].read_text(encoding="utf-8")
    grants = licence[licence.index("Permission is hereby granted"):]
    authors = ["ReShade SDK headers — Copyright (C) 2021 Patrick Mours",
               "Dear ImGui — Copyright (c) 2014-2025 Omar Cornut and Dear ImGui contributors",
               "FidelityFX API declarations — Copyright (C) 2026 Advanced Micro Devices, Inc."]
    return "\n".join(authors) + "\n\n" + grants


def write_zip(output: Path, paths: dict[str, Path], text: dict[str, str], folders=()) -> None:
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Missing package input: {path}")
    scratch = output.with_suffix(".zip.tmp")
    try:
        with ZipFile(scratch, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, content in text.items():
                archive.writestr(name, content.encode("utf-8-sig" if name == "README.txt" else "utf-8"))
            for name, path in paths.items():
                archive.write(path, name)
            for folder in folders:
                archive.mkdir(folder)
        with ZipFile(scratch) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise SystemExit(f"Bad CRC for {bad}")
        scratch.replace(output)
    finally:
        scratch.unlink(missing_ok=True)
    print(f"Created {output} ({output.stat().st_size:,} bytes)", flush=True)


def offline_zip(expected: str) -> None:
    from installer_notices import reshade_notices
    opti = BUILD / "optiscaler-pinned"
    pack = BUILD / "packs/vdlss_small.pack"
    for file, sha in [(pack, expected), (core.RESHADE, DLL_FILE[1]),
                      *((opti / name, sha) for name, sha in core.OPTISCALER_SHA256.items())]:
        if core.digest(file) != sha:
            raise SystemExit(f"Unexpected SHA-256 for {file}")
    license_file = WORK / "OptiScaler-LICENSE.txt"
    if not fetch(license_file, "https://raw.githubusercontent.com/optiscaler/OptiScaler/ce7aba6e/LICENSE",
                 "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"):
        raise SystemExit("Missing OptiScaler license")
    # Keep this allowlist separate from the standard release. Include only the ready-to-use pack.
    licenses = "Volta-Data/Licenses/"
    paths = {"Volta-Setup.exe": SETUP, "Volta-Data/vdlss_small.pack": pack, "Volta-Data/ReShade64.dll": core.RESHADE,
             **{f"Volta-Data/optiscaler-pinned/{name}": opti / name for name in core.OPTISCALER_SHA256},
             licenses + "LICENSE": FILES["LICENSE"], licenses + "INSTALLER-NOTICES.txt": FILES["INSTALLER-NOTICES.txt"],
             licenses + license_file.name: license_file}
    for name in ("XeSS_LICENSE.txt", "FidelityFX_v1_LICENSE.md", "FidelityFX_v2_LICENSE.md", "DirectX_LICENSE.txt"):
        paths[licenses + name] = opti / "Licenses" / name
    write_zip(OFFLINE, paths, {"README.txt": QUICK_START, licenses + "THIRD_PARTY.txt": third_party(),
                               licenses + "SOURCES.txt": SOURCES, licenses + "ReShade.txt": reshade_notices(core.RESHADE)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-click", action="store_true", help="also build the local offline ZIP with the Small model")
    parser.add_argument("--inject-one-click", action="store_true",
                        help="also build the local Silver Palace and NTE DX12 ReShade offline ZIPs")
    args = parser.parse_args()
    venv = BUILD / "setup-venv/Scripts/python.exe"
    if venv.is_file() and Path(sys.executable) != venv:
        subprocess.run([venv, "-B", Path(__file__).resolve(), *sys.argv[1:]], check=True)
        return
    with FILES["model-tool/vdlss_small.vdt"].open("rb") as template:
        header = template.read(72)
    if header[:8] != b"VDLSST01" or len(header) != 72:
        raise SystemExit("Expected a weight-free template from tools/model_template.py")
    from build_installer import main as build_setup
    build_setup()
    write_zip(OUTPUT, FILES, {"README.md": README, "THIRD_PARTY.txt": third_party(), **packaged_guides()},
              [f"optional/{folder}/backend/" for folder in ADAPTERS])
    if args.one_click:
        offline_zip(header[40:72].hex())
    if args.inject_one_click:
        from package_inject_packs import main as build_inject_packs
        build_inject_packs([])


if __name__ == "__main__":
    main()
