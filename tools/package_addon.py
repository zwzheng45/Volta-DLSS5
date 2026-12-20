"""Package only the listed project outputs, including the weight-free Small template."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "native"
OUTPUT = ROOT / "build" / "Volta-DLSS5-ReShade.zip"
ADAPTERS = {
    "OptiScaler/custom/VoltaFSR/ffx": "volta_fsr.dll",
    "OptiScaler/XeSS": "volta_xess_provider.dll",
    "NativeFFX": "volta_native_ffx.dll",
    "XeSS": "volta_xess.dll",
    "NGX": "volta_ngx.dll",
    "FSR2": "volta_fsr2.dll",
    "FSR3": "volta_fsr3.dll",
}
FILES = {
    "LICENSE": ROOT / "LICENSE",
    "docs/ReShade.md": ROOT / "docs" / "ReShade.md",
    "docs/ModelTool.md": ROOT / "docs" / "ModelTool.md",
    "docs/UpscaleAdapters.md": ROOT / "docs" / "UpscaleAdapters.md",
    "volta-dlss5.addon64": BIN / "volta-dlss5.addon64",
    "reshade-shaders/Shaders/VoltaDLSS5.fx": BIN / "VoltaDLSS5.fx",
    "model-tool/model_tool.exe": BIN / "model_tool.exe",
    "model-tool/vdlss_small.vdt": BIN / "vdlss_small.vdt",
    **{f"optional/{folder}/{dll}": BIN / dll for folder, dll in ADAPTERS.items()},
}
README = """# Volta DLSS 5 · ReShade

1. 按[模型生成指南](docs/ModelTool.md)准备自己的 Small 权重或兼容的旧模型包，使用 `model-tool/` 下的工具生成 `vdlss_small.pack`。
2. 按[插件安装指南](docs/ReShade.md)安装插件并配置滤镜位置。
3. 需要游戏提供运动矢量和深度时，先查看[超分适配器指南](docs/UpscaleAdapters.md)，再从 `optional/` 选择适合游戏的组件。

发行包不含模型权重、第三方运行库或游戏预设。
"""


def main() -> None:
    for path in FILES.values():
        if not path.is_file():
            raise SystemExit(f"Missing package input: {path}")
    with FILES["model-tool/vdlss_small.vdt"].open("rb") as template:
        if template.read(8) != b"VDLSST01":
            raise SystemExit("Expected a weight-free template from tools/model_template.py")
    licence = FILES["LICENSE"].read_text(encoding="utf-8")
    grants = licence[licence.index("Permission is hereby granted"):]
    authors = ["ReShade SDK headers — Copyright (C) 2021 Patrick Mours",
               "Dear ImGui — Copyright (c) 2014-2025 Omar Cornut and Dear ImGui contributors",
               "FidelityFX API declarations — Copyright (C) 2026 Advanced Micro Devices, Inc."]
    scratch = OUTPUT.with_suffix(".zip.tmp")
    with ZipFile(scratch, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("README.md", README)
        for name, path in FILES.items():
            archive.write(path, name)
        archive.writestr("THIRD_PARTY.txt", "\n".join(authors) + "\n\n" + grants)
        for folder in ADAPTERS:
            archive.mkdir(f"optional/{folder}/backend/")
    with ZipFile(scratch) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise SystemExit(f"Bad CRC for {bad}")
    scratch.replace(OUTPUT)
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
