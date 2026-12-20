@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ========================================================================
echo  Volta-DLSS5  推荐模式 (720p 平滑低延迟 / 兼容 白银之城 ^& 异环)
echo  - 零进程注入、不修改游戏文件，安全兼容 ACE 反作弊
echo  - 游戏内请使用 [无边框窗口] 并关闭 [HDR]
echo  - 快捷键: Ctrl+Alt+F10 开关 ^| F11 分屏对比 ^| F8 切换分辨率
echo            Ctrl+Alt+F4  切换风格 (Standard/Natural/Cinematic)
echo            Ctrl+Alt+F5  切换平滑/精确模式 ^| F7 性能统计 ^| F9 退出
echo ========================================================================
"%~dp0..\build\native\voltanr.exe" --elevate --size 1280x720 --smooth --stats %*
if errorlevel 1 pause
