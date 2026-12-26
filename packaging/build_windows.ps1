# Build the AutoInsight AI Windows desktop executable with PyInstaller.
# Usage (from repository root):
#   .\packaging\build_windows.ps1

$ErrorActionPreference = "Stop"

$PythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "Running automated pytest suite before packaging..."
& $PythonExe -m pytest -q
if ($LASTEXITCODE -ne 0) {
    throw "Test suite failed; aborting build."
}

Write-Host "Building AutoInsightAI.exe with PyInstaller..."
& $PythonExe -m PyInstaller --noconfirm --clean "packaging\AutoInsightAI.spec"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

Write-Host "Build complete! Output folder: dist\AutoInsightAI"
Write-Host "To create a Windows installer, compile packaging\installer.iss with Inno Setup."
