; 鉴伪卫士 (CounterfeitGuard) 安装脚本
; Inno Setup 6.x

#define MyAppName "鉴伪卫士"
#define MyAppNameEn "CounterfeitGuard"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "CG Team"
#define MyAppExeName "CounterfeitGuard.exe"

[Setup]
AppId={{A1B2C3D4-E5F6-7890-ABCD-EF1234567890}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppNameEn}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir=..\dist
OutputBaseFilename=CounterfeitGuard_Setup_{#MyAppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\{#MyAppExeName}

[Messages]
BeveledLabel={#MyAppName}
WelcomeLabel2=即将安装 [name] 到您的电脑。%n%n建议关闭其他程序后再继续。
FinishedHeadingLabel=安装完成
FinishedLabelNoIcons=Setup 已完成安装。
ClickFinish=点击"完成"退出安装程序。

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式(&D)"; GroupDescription: "其他:"

[Files]
Source: "..\dist\CounterfeitGuard\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{group}\卸载{#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "启动鉴伪卫士"; Flags: nowait postinstall skipifsilent
