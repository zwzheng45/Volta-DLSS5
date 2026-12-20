@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ========================================================================
echo  Volta-DLSS5  精确 1:1 模式 (720p 逐帧严格对齐 / 适合剧情与对比)
echo  - 每一帧均与自身 DLSS 5 Delta 严格对齐，零跨帧重影
echo  - 快捷键: Ctrl+Alt+F10 开关 ^| F11 分屏对比 ^| F8 切换分辨率
echo            Ctrl+Alt+F4  切换风格 ^| F5 平滑/精确 ^| F7 统计 ^| F9 退出
echo ========================================================================
"%~dp0..\build\native\voltanr.exe" --elevate --size 1280x720 --stats %*
if errorlevel 1 pause
