<#
.SYNOPSIS
    Configures Windows Graphics Settings (UserGpuPreferences) to pin
    Neverness to Everness (HTGame.exe) and Silver Palace (SilverPalaceClient-Win64-Shipping.exe)
    to High Performance GPU (Tesla V100-SXM2-32GB).
.PARAMETER Undo
    Removes the per-game GPU preference entries added by this script.
#>
param(
    [switch]$Undo
)

$regPath = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'
$targets = @(
    @{ Name = '异环 (Neverness to Everness)'; Path = 'D:\Neverness To Everness\Client\WindowsNoEditor\HT\Binaries\Win64\HTGame.exe' },
    @{ Name = '白银之城 (Silver Palace)';     Path = 'D:\SilverPalaceLauncherGlobal\Silver Palace\SilverPalace\Binaries\Win64\SilverPalaceClient-Win64-Shipping.exe' }
)

if (-not (Test-Path $regPath)) {
    New-Item -Path $regPath -Force | Out-Null
}

foreach ($t in $targets) {
    $exe = $t.Path
    if ($Undo) {
        if (Get-ItemProperty -Path $regPath -Name $exe -ErrorAction SilentlyContinue) {
            Remove-ItemProperty -Path $regPath -Name $exe -Force
            Write-Host "[Removed] $($t.Name): $exe" -ForegroundColor Yellow
        } else {
            Write-Host "[Skip]    $($t.Name): entry not present"
        }
    } else {
        if (-not (Test-Path $exe)) {
            Write-Warning "Executable not found at expected path: $exe (still setting preference; adjust path if installed elsewhere)"
        }
        # GpuPreference=2 means Windows "High performance" GPU (Tesla V100).
        Set-ItemProperty -Path $regPath -Name $exe -Value 'GpuPreference=2;' -Type String
        Write-Host "[Pinned -> High Performance / V100] $($t.Name): $exe" -ForegroundColor Green
    }
}

Write-Host "`nCurrent UserGpuPreferences:" -ForegroundColor Cyan
Get-ItemProperty -Path $regPath | Format-List
