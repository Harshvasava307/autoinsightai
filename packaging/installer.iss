; Inno Setup Script for AutoInsight AI Windows Installer
; Compile using Inno Setup 6: https://jrsoftware.org/isinfo.php
; Prerequisite: run packaging\build_windows.ps1 first to generate dist\AutoInsightAI

#define MyAppName "AutoInsight AI"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "AutoInsight AI"
#define MyAppExeName "AutoInsightAI.exe"

[Setup]
AppId={{8F3B4A7E-4C1D-4A93-9B2E-12A7C5E80100}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
OutputDir=..\dist\installer
OutputBaseFilename=AutoInsightAI_Setup_{#MyAppVersion}
Compression=lzma
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\AutoInsightAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
