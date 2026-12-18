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
# Models are already bundled once under _internal\data\models by the spec.
# Drop the copy that came with data/ so the release does not carry ~19 MB twice.
$DuplicateModels = Join-Path $TargetData "models"
if (Test-Path $DuplicateModels) { Remove-Item -Recurse -Force $DuplicateModels }

$RequiredModels = @(
    "jev_student_int8.onnx",
    "zzz_yolo11n_v2_1.onnx",
    "zzz_ppg_policy_v5_best.onnx",
    "zzz_ppg_buy_v5_best.onnx",
    "zzz_ppg_auc_v5_best.onnx",
    "zzz_ppg_snipe_v5_best.onnx"
)
$ModelDirs = @(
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

# Supplementary circular avatar variants are copied with data/ and must not be
# dropped from the release package (they share slugs with data/characters).
$VariantsDir = Join-Path $TargetData "characters_variants"
if (-not (Test-Path $VariantsDir)) {
    throw "Character avatar variants directory missing from release: $VariantsDir"
}
$VariantCount = @(Get-ChildItem -Path $VariantsDir -Filter "*.png" -File).Count
if ($VariantCount -lt 25) {
    throw "Expected at least 25 character avatar variant PNGs in release, found $VariantCount"
}
Write-Host "Character avatar variants packaged: $VariantCount PNGs"

Compress-Archive -Path $DistDir -DestinationPath $ZipPath -Force
Write-Host "Built release package: $ZipPath"
