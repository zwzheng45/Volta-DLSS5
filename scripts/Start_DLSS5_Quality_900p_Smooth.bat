@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ========================================================================
echo  Volta-DLSS5  高画质模式 (900p 平滑低延迟 / 兼容 白银之城 ^& 异环)
echo  - 更高 DLSS 5 内部推理分辨率 (1600x900, V100 ~12.4 ms)
echo  - 快捷键: Ctrl+Alt+F10 开关 ^| F11 分屏对比 ^| F8 切换分辨率
echo            Ctrl+Alt+F4  切换风格 ^| F5 平滑/精确 ^| F7 统计 ^| F9 退出
echo ========================================================================
"%~dp0..\build\native\voltanr.exe" --elevate --size 1600x900 --smooth --stats %*
if errorlevel 1 pause
