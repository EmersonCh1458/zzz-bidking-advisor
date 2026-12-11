param(
    [string]$PythonExe = ".venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Version = (& $PythonExe -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])").Trim()
if (-not $Version) {
    throw "Failed to read version from pyproject.toml"
}

$AppName = "ZZZ-Bidking-Advisor"
$DistDir = Join-Path $RepoRoot "dist\$AppName"
$ZipPath = Join-Path $RepoRoot "dist\$AppName-v$Version-win64.zip"

if (Test-Path $DistDir) { Remove-Item -Recurse -Force $DistDir }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }

& $PythonExe -m PyInstaller `
    --noconfirm `
    --clean `
    packaging\ZZZ-Bidking-Advisor.spec

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

# Remove stale VC++ runtime DLLs (e.g. older MSVCP140.dll from cv2) that crash onnxruntime (0xc0000005).
Remove-Item -Force (Join-Path $DistDir "_internal\MSVCP140*.dll"), (Join-Path $DistDir "_internal\VCRUNTIME140*.dll") -ErrorAction SilentlyContinue

$TargetData = Join-Path $DistDir "data"
if (Test-Path $TargetData) { Remove-Item -Recurse -Force $TargetData }
Copy-Item -Recurse -Force (Join-Path $RepoRoot "data") $TargetData

$RequiredModels = @(
    "jev_student_int8.onnx",
    "zzz_yolo11n_v2_1.onnx"
)
$ModelDirs = @(
    (Join-Path $TargetData "models"),
    (Join-Path $DistDir "_internal\data\models")
)
foreach ($ModelDir in $ModelDirs) {
    foreach ($ModelName in $RequiredModels) {
        $ModelFile = Join-Path $ModelDir $ModelName
        if (-not (Test-Path $ModelFile)) {
            throw "ONNX model missing from release: $ModelFile"
        }
        Write-Host ("ONNX model packaged: {0} ({1:N2} MB)" -f $ModelFile, ((Get-Item $ModelFile).Length / 1MB))
    }
}
$CacheFile = Join-Path $TargetData "calibration_cache.json"
if (Test-Path $CacheFile) { Remove-Item -Force $CacheFile }

Compress-Archive -Path $DistDir -DestinationPath $ZipPath -Force
Write-Host "Built release package: $ZipPath"
