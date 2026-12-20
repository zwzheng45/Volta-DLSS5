# Starts the stand-in game (rendered on the V100, full monitor) and runs the VoltaNR host over it.
#   run_overlay_test.ps1 [-Game <fakegame options>] [-Overlay <voltanr options>] [-GameSeconds n] [-Before <script block>]
param(
    [string[]]$Game = @('--fps', '60'),
    [string[]]$Overlay = @('--seconds', '6'),
    [double]$GameSeconds = 12,
    [switch]$AnyMonitor
)
$root = Split-Path -Parent $PSScriptRoot
$native = Join-Path $root 'build\native'
$image = Join-Path $native 'test\game_1920x1080.bgra'    # written by test_image.py (and by the bridge, hook and add-on tests)
$log = Join-Path $native 'fakegame.log'
$gameArgs = @("`"$image`"", '1920', '1080', '--adapter', 'nvidia', '--seconds', "$GameSeconds") + $Game
$process = Start-Process -FilePath (Join-Path $native 'fakegame.exe') -ArgumentList $gameArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput $log
Start-Sleep -Milliseconds 1500
$target = @('--game', 'fakegame.exe')
if ($AnyMonitor) { $target = @('--any') }
& (Join-Path $native 'voltanr.exe') @target @Overlay
"voltanr exit code $LASTEXITCODE"
$process.WaitForExit(30000) | Out-Null
Get-Content $log
