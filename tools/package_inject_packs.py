"""Build the two local offline DX12 ReShade one-click ZIPs for Silver Palace and Neverness to Everness."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import install_reshade as core
from fetch_reshade_sdk import DLL_FILE
from package_addon import third_party, write_zip

ROOT, BUILD, BIN = core.ROOT, core.BUILD, core.NATIVE
SILVER_ZIP = BUILD / "Volta-DLSS5-SilverPalace-OneClick.zip"
NTE_ZIP = BUILD / "Volta-DLSS5-NTE-OneClick.zip"

GAMES = {
    "sp": {
        "zip": SILVER_ZIP,
        "exe_name": "Volta-SilverPalace",
        "game_id": "sp",
        "zh_name": "白银之城",
        "en_name": "Silver Palace",
        "zh_launcher": "白银之城官方启动器",
        "en_launcher": "Silver Palace Launcher",
        "targets": ["SilverPalaceClient-Win64-Shipping.exe"],
        "preset_ini": "SilverPalace.ini",
    },
    "nte": {
        "zip": NTE_ZIP,
        "exe_name": "Volta-NTE",
        "game_id": "nte",
        "zh_name": "异环",
        "en_name": "Neverness to Everness",
        "zh_launcher": "异环官方启动器",
        "en_launcher": "NTE Launcher",
        "targets": ["HTGame.exe", "HT-Win64-Shipping.exe"],
        "preset_ini": "NTE.ini",
    },
}

INJECT_SOURCES = """Volta DLSS 5 / Offline DX12 injection components
Small model parameters from NVIDIA DLSSNR 310.9.16, Copyright 2026 NVIDIA CORP.
The project MIT license applies to project code only. Third-party components retain their own terms.
ReShade 6.8.0 with full add-on support · https://github.com/crosire/reshade/tree/v6.8.0
"""


def render_readme(spec: dict) -> str:
    exe = f"{spec['exe_name']}.exe"
    zh = spec["zh_name"]
    en = spec["en_name"]
    targets = " / ".join(spec["targets"])
    return (
        f"Volta DLSS 5  /  {zh} ({en})  /  DX12 ReShade 离线一键包\n"
        f"Windows x64  ·  Tesla V100 / Titan V  ·  原生 DX12 外部注入（零改动游戏目录）\n\n"
        f"1. 完全退出《{zh}》。将本压缩包完整解压到独立文件夹，让 {exe} 和 Volta-Data 保持同级。\n"
        f"   已含最新版 Volta DLSS 5 插件（含 NR 皮肤、NR 多遍处理等）、ReShade 6.8.0 与 Small 模型包。\n"
        f"   全程无需联网、无需改模、无需修改游戏目录任何文件、无需安装 Python 或 CUDA Toolkit。\n"
        f"2. 运行 {exe}，等待离线文件校验通过后，点击「开始注入等待」并在弹出的 UAC 窗口点「是」。\n"
        f"3. 在《{zh}》官方启动器点击「启动游戏」。游戏启动瞬间会自动注入 Volta-Data\\ReShade64.asi。\n"
        f"4. 进入游戏后按 Home 打开 ReShade 面板，切换到 Volta DLSS 5 标签页即可调节分辨率、强度、\n"
        f"   风格、NR 皮肤与 NR 多遍处理（Passes）等参数。配置保存在 Volta-Data\\ReShade.ini。\n"
        f"   常用热键（Ctrl+Alt+）：F10 开关 / F11 分屏对比 / F7 性能统计 / F6 导出诊断帧。\n\n"
        f"可选滤镜：如需叠加 ReShade 滤镜，可将 .fx 着色器与纹理分别放入 Volta-Data\\reshade-shaders\\Shaders\n"
        f"与 Textures 目录；内置的 VoltaDLSS5.fx 可用于在滤镜列表中指定 DLSS 5 的自定义执行位置。\n"
        f"无输出计算卡（如 Tesla V100）：请在 Windows「设置 → 系统 → 屏幕 → 显示卡」中将游戏主程序\n"
        f"（{targets}）设为「高性能 GPU」。\n"
        f"卸载方式：本包不修改游戏目录，直接删除解压文件夹即可完全移除。\n"
        f"风险提示：《{zh}》带有反作弊（AntiCheatExpert），带完整插件支持的 ReShade 无数字签名，\n"
        f"在联网游戏中使用存在被反作弊拦截或账号风控的风险，请自行评估并承担责任。\n\n"
        f"Volta DLSS 5  /  {en}  /  DX12 ReShade Offline One-Click Pack\n\n"
        f"1. Close {en} completely. Extract the full ZIP to its own folder. Keep Volta-Data next to {exe}.\n"
        f"   The latest Volta DLSS 5 add-on (with NR Skin & NR Passes), ReShade 6.8.0 and Small model are included.\n"
        f"   No internet, Python, CUDA Toolkit, or modifications inside the game folder are needed.\n"
        f"2. Run {exe}, wait for the checksum check to pass, click Arm Injection and approve the UAC prompt.\n"
        f"3. Launch the game from its official launcher. Volta-Data\\ReShade64.asi is injected automatically at startup.\n"
        f"4. Press Home in-game to open ReShade and select the Volta DLSS 5 tab.\n"
        f"   Hotkeys (Ctrl+Alt+): F10 toggle / F11 split-screen / F7 stats / F6 diagnostic dump.\n\n"
        f"Removal: no files are written to the game directory; delete the extracted folder to remove completely.\n"
        f"Disclaimer: {en} uses AntiCheatExpert (ACE) and ReShade with full add-on support is unsigned.\n"
        f"Use in online games at your own risk.\n"
    )


def render_reshade_ini(preset_ini: str) -> str:
    return (
        "[ADDON]\r\n"
        "AddonPath=.\r\n"
        "\r\n"
        "[GENERAL]\r\n"
        "EffectSearchPaths=.\\reshade-shaders\\Shaders\\**\r\n"
        "TextureSearchPaths=.\\reshade-shaders\\Textures\\**\r\n"
        f"PresetPath=.\\{preset_ini}\r\n"
        "SkipLoadingDisabledEffects=1\r\n"
        "\r\n"
        "[OVERLAY]\r\n"
        "TutorialProgress=4\r\n"
        "\r\n"
        "[VOLTA-DLSS5]\r\n"
        "Enabled=1\r\n"
        "Route=0\r\n"
        "Position=5\r\n"
        "Width=1280\r\n"
        "Height=720\r\n"
        "Reuse=0\r\n"
        "Temporal=2\r\n"
        "ShowStats=1\r\n"
        "Language=zh-CN\r\n"
    )


def render_preset_ini() -> str:
    return "PreprocessorDefinitions=\r\nTechniques=\r\nTechniqueSorting=VoltaDLSS5@VoltaDLSS5.fx\r\n"


def check_freshness(binary: Path, sources: list[Path]) -> None:
    if not binary.is_file():
        raise SystemExit(f"Missing binary: {binary}")
    bin_mtime = binary.stat().st_mtime
    newer = [src for src in sources if src.is_file() and src.stat().st_mtime > bin_mtime]
    if newer:
        names = ", ".join(str(p.relative_to(ROOT)) for p in newer)
        raise SystemExit(f"Stale binary {binary.name}: newer source files found ({names}); rebuild first")


def verified_inputs() -> dict[str, Path]:
    template = BIN / "vdlss_small.vdt"
    with template.open("rb") as stream:
        header = stream.read(72)
    if header[:8] != b"VDLSST01" or len(header) != 72:
        raise SystemExit("Expected a weight-free template from tools/model_template.py")
    expected_pack = header[40:72].hex()

    pack = BUILD / "packs/vdlss_small.pack"
    reshade = core.RESHADE
    dlss5 = BIN / "dlss5.exe"
    addon = BIN / "volta-dlss5.addon64"
    marker = BIN / "VoltaDLSS5.fx"

    check_freshness(dlss5, [ROOT / "native/loader.cpp", ROOT / "native/hook_ipc.h"])
    check_freshness(
        addon,
        [
            ROOT / "native/addon.cpp",
            ROOT / "native/nr_session.cpp",
            ROOT / "native/nr_session.h",
            ROOT / "native/nr_scheduler.cpp",
            ROOT / "native/nr_scheduler.h",
            ROOT / "native/d3d12_bridge.cpp",
            ROOT / "native/d3d11_bridge.cpp",
            ROOT / "native/vdlss.cpp",
            ROOT / "native/vdlss.h",
            ROOT / "kernels/frame.cu",
        ],
    )
    if not marker.is_file():
        raise SystemExit(f"Missing marker shader: {marker}")

    for path, sha in [(pack, expected_pack), (reshade, DLL_FILE[1])]:
        if core.digest(path) != sha:
            raise SystemExit(f"Unexpected SHA-256 for {path}")

    return {"pack": pack, "reshade": reshade, "dlss5": dlss5, "addon": addon, "marker": marker}


def build_one(key: str, inputs: dict[str, Path]) -> Path:
    from build_inject_launchers import WORK, build_launcher
    from installer_notices import reshade_notices

    spec = GAMES[key]
    payload_sha = {
        "dlss5.exe": core.digest(inputs["dlss5"]),
        "ReShade64.asi": core.digest(inputs["reshade"]),
        "volta-dlss5.addon64": core.digest(inputs["addon"]),
        "reshade-shaders/Shaders/VoltaDLSS5.fx": core.digest(inputs["marker"]),
        "vdlss_small.pack": core.digest(inputs["pack"]),
    }
    profile = {
        "game_id": spec["game_id"],
        "zh_name": spec["zh_name"],
        "en_name": spec["en_name"],
        "zh_launcher": spec["zh_launcher"],
        "en_launcher": spec["en_launcher"],
        "targets": spec["targets"],
        "preset_ini": spec["preset_ini"],
        "sha256": payload_sha,
    }
    launcher_exe = build_launcher(spec["exe_name"], profile)
    notices_file = WORK / "LAUNCHER-NOTICES.txt"
    licenses = "Volta-Data/Licenses/"
    paths = {
        f"{spec['exe_name']}.exe": launcher_exe,
        "Volta-Data/dlss5.exe": inputs["dlss5"],
        "Volta-Data/ReShade64.asi": inputs["reshade"],
        "Volta-Data/volta-dlss5.addon64": inputs["addon"],
        "Volta-Data/vdlss_small.pack": inputs["pack"],
        "Volta-Data/reshade-shaders/Shaders/VoltaDLSS5.fx": inputs["marker"],
        licenses + "LICENSE": ROOT / "LICENSE",
        licenses + "LAUNCHER-NOTICES.txt": notices_file,
    }
    text = {
        "README.txt": render_readme(spec),
        "Volta-Data/ReShade.ini": render_reshade_ini(spec["preset_ini"]),
        f"Volta-Data/{spec['preset_ini']}": render_preset_ini(),
        licenses + "THIRD_PARTY.txt": third_party(),
        licenses + "SOURCES.txt": INJECT_SOURCES,
        licenses + "ReShade.txt": reshade_notices(inputs["reshade"]),
    }
    write_zip(spec["zip"], paths, text, folders=("Volta-Data/reshade-shaders/Textures/",))
    return spec["zip"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="*", help="subset of packs to build: sp, nte (default: both)")
    args = parser.parse_args(argv)
    unknown = [g for g in args.games if g not in GAMES]
    if unknown:
        parser.error(f"invalid game(s): {', '.join(unknown)} (expected sp or nte)")
    venv = BUILD / "setup-venv/Scripts/python.exe"
    if venv.is_file() and Path(sys.executable).resolve() != venv.resolve():
        subprocess.run([venv, "-B", Path(__file__).resolve(), *args.games], check=True)
        return
    inputs = verified_inputs()
    for key in args.games or ("sp", "nte"):
        build_one(key, inputs)


if __name__ == "__main__":
    main()
