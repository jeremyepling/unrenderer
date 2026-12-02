param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$DatasetRoot,
    [Parameter(Mandatory)][string]$TrainManifest,
    [Parameter(Mandatory)][string]$ValidationManifest,
    [Parameter(Mandatory)][string]$Baseline,
    [Parameter(Mandatory)][string]$Native,
    [Parameter(Mandatory)][string]$Output,
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [switch]$VerifyOnly,
    [switch]$WithIntermediate
)

$ErrorActionPreference = "Stop"
if (-not [IO.Path]::IsPathRooted($Output)) {
    $Output = Join-Path (Get-Location).Path $Output
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$DatasetRoot = (Resolve-Path -LiteralPath $DatasetRoot).Path
$TrainManifest = (Resolve-Path -LiteralPath $TrainManifest).Path
$ValidationManifest = (Resolve-Path -LiteralPath $ValidationManifest).Path
$Baseline = (Resolve-Path -LiteralPath $Baseline).Path
$Native = (Resolve-Path -LiteralPath $Native).Path

$options = @(
    "--root", $DatasetRoot, "--train", $TrainManifest, "--validation", $ValidationManifest,
    "--baseline", $Baseline, "--native", $Native, "--out", $Output,
    "--device", $Device
)
if ($VerifyOnly) {
    $options += "--verify-only"
}
if ($WithIntermediate) {
    $dir = Split-Path -Parent $Native
    $base = [IO.Path]::GetFileNameWithoutExtension($Native)
    $options += "--native-intermediate"
    foreach ($epoch in @(1, 5)) {
        $options += (Resolve-Path -LiteralPath (Join-Path $dir "$base.epoch-$epoch.pt")).Path
    }
}

$previousPythonPath = $env:PYTHONPATH
Push-Location (Join-Path $PSScriptRoot "../..")
try {
    $env:PYTHONPATH = "src;."
    if ($previousPythonPath) {
        $env:PYTHONPATH += ";$previousPythonPath"
    }
    & $Python (Join-Path $PSScriptRoot "evaluate.py") @options
    if ($LASTEXITCODE -ne 0) {
        throw "Realistic V2 evaluation exited with code $LASTEXITCODE"
    }
} finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
