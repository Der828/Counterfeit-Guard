# CounterfeitGuard 卸载脚本
$ErrorActionPreference = "Continue"
$Host.UI.RawUI.WindowTitle = "鉴伪卫士 - 卸载程序"

$APP_NAME = "CounterfeitGuard"
$APP_DISPLAY = "鉴伪卫士"
$INSTALL_DIR = "$env:ProgramFiles\CounterfeitGuard"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  鉴伪卫士 卸载程序" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$confirm = Read-Host "确认要卸载鉴伪卫士吗？(Y/N)"
if ($confirm -ne "Y" -and $confirm -ne "y") {
    Write-Host "卸载已取消" -ForegroundColor Yellow
    Read-Host "按 Enter 退出"
    exit
}

Write-Host "[1/3] 正在删除桌面快捷方式..." -ForegroundColor White
$desktopPath = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktopPath "$APP_DISPLAY.lnk"
if (Test-Path $shortcutPath) { Remove-Item -Force $shortcutPath; Write-Host "  已删除" -ForegroundColor Green }

Write-Host "[2/3] 正在删除开始菜单..." -ForegroundColor White
$startMenu = [Environment]::GetFolderPath("Programs")
$startMenuDir = Join-Path $startMenu $APP_DISPLAY
if (Test-Path $startMenuDir) { Remove-Item -Recurse -Force $startMenuDir; Write-Host "  已删除" -ForegroundColor Green }

Write-Host "[3/3] 正在删除程序文件..." -ForegroundColor White
if (Test-Path $INSTALL_DIR) { 
    Remove-Item -Recurse -Force $INSTALL_DIR
    Write-Host "  已删除" -ForegroundColor Green 
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  鉴伪卫士 已完全卸载" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Read-Host "按 Enter 退出"
