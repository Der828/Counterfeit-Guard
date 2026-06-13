# CounterfeitGuard 安装脚本
# 用法: 右键 install.ps1 → "使用 PowerShell 运行" 或管理员终端中执行

$ErrorActionPreference = "Stop"
$Host.UI.RawUI.WindowTitle = "鉴伪卫士 - 安装程序"

$APP_NAME = "CounterfeitGuard"
$APP_DISPLAY = "鉴伪卫士"
$INSTALL_DIR = "$env:ProgramFiles\CounterfeitGuard"
$SOURCE_DIR = Join-Path (Split-Path $PSScriptRoot -Parent) "CounterfeitGuard"

# 若无 PSScriptRoot（直接运行），使用当前目录
if (-not $PSScriptRoot) { $PSScriptRoot = Get-Location }
$SOURCE_DIR = Join-Path $PSScriptRoot "CounterfeitGuard"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  鉴伪卫士 (CounterfeitGuard) 安装程序" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 检查管理员权限
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]"Administrator")
if (-not $isAdmin) {
    Write-Host "[警告] 未以管理员身份运行，快捷方式创建可能失败" -ForegroundColor Yellow
    Write-Host "建议: 右键此脚本 → '使用 PowerShell 运行'（以管理员身份）" -ForegroundColor Yellow
}

# 1. 复制文件
Write-Host "[1/4] 正在安装到 $INSTALL_DIR ..." -ForegroundColor White
if (Test-Path $INSTALL_DIR) {
    Write-Host "  目标目录已存在，正在覆盖..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $INSTALL_DIR -ErrorAction SilentlyContinue
}
Copy-Item -Recurse -Force $SOURCE_DIR $INSTALL_DIR
Write-Host "  文件复制完成" -ForegroundColor Green

# 2. 创建桌面快捷方式
Write-Host "[2/4] 创建桌面快捷方式..." -ForegroundColor White
$desktopPath = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktopPath "$APP_DISPLAY.lnk"
$targetPath = Join-Path $INSTALL_DIR "CounterfeitGuard.exe"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($shortcutPath)
$Shortcut.TargetPath = $targetPath
$Shortcut.WorkingDirectory = $INSTALL_DIR
$Shortcut.Description = "鉴伪卫士 - AI 深度伪造检测工具"
$Shortcut.IconLocation = $targetPath
$Shortcut.Save()
Write-Host "  桌面快捷方式已创建" -ForegroundColor Green

# 3. 创建开始菜单
Write-Host "[3/4] 创建开始菜单条目..." -ForegroundColor White
$startMenu = [Environment]::GetFolderPath("Programs")
$startMenuDir = Join-Path $startMenu $APP_DISPLAY
if (-not (Test-Path $startMenuDir)) { New-Item -ItemType Directory -Force $startMenuDir | Out-Null }

$startShortcut = Join-Path $startMenuDir "$APP_DISPLAY.lnk"
$Shortcut2 = $WshShell.CreateShortcut($startShortcut)
$Shortcut2.TargetPath = $targetPath
$Shortcut2.WorkingDirectory = $INSTALL_DIR
$Shortcut2.Description = "鉴伪卫士 - AI 深度伪造检测工具"
$Shortcut2.IconLocation = $targetPath
$Shortcut2.Save()

# 卸载快捷方式
$uninstallShortcut = Join-Path $startMenuDir "卸载鉴伪卫士.lnk"
$Shortcut3 = $WshShell.CreateShortcut($uninstallShortcut)
$Shortcut3.TargetPath = "powershell.exe"
$Shortcut3.Arguments = "-ExecutionPolicy Bypass -File `"$INSTALL_DIR\uninstall.ps1`""
$Shortcut3.WorkingDirectory = $INSTALL_DIR
$Shortcut3.Description = "卸载鉴伪卫士"
$Shortcut3.Save()
Write-Host "  开始菜单条目已创建" -ForegroundColor Green

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  鉴伪卫士 安装完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "启动方式:" -ForegroundColor White
Write-Host "  - 双击桌面上的 '鉴伪卫士' 图标" -ForegroundColor White
Write-Host "  - 开始菜单 → 鉴伪卫士 → 鉴伪卫士" -ForegroundColor White
Write-Host ""
Write-Host "安装路径: $INSTALL_DIR" -ForegroundColor Gray
Write-Host ""
Read-Host "按 Enter 退出"
