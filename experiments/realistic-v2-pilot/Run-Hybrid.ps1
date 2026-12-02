param(
    [Parameter(Mandatory)][string]$ChartPython,
    [Parameter(Mandatory)][string]$TorchPython,
    [Parameter(Mandatory)][string]$DatasetRoot,
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$NativeScores,
    [ValidateSet("charts", "source", "grade", "source-and-grade")][string]$Phase = "source-and-grade",
    [ValidateSet("cuda", "cpu")][string]$Device = "cuda",
    [int]$Workers = 6,
    [switch]$Smoke,
    [switch]$Stream
)

$ErrorActionPreference = "Stop"
if ($Workers -lt 1) { throw "Use at least one chart worker" }
if ($Smoke -and $Stream) { throw "Complete the three-chart smoke cache before replay" }
$ChartPython = (Resolve-Path -LiteralPath $ChartPython).Path
$TorchPython = (Resolve-Path -LiteralPath $TorchPython).Path
$DatasetRoot = (Resolve-Path -LiteralPath $DatasetRoot).Path
$NativeScores = (Resolve-Path -LiteralPath $NativeScores).Path
$Output = [IO.Path]::GetFullPath($Output, (Get-Location).Path)

$worktree = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$train = Join-Path $worktree "datasets/realistic-v2/train.json"
$validation = Join-Path $worktree "datasets/realistic-v2/validation.json"
$previousEnvironment = @{}
foreach ($name in @("PYTHONDONTWRITEBYTECODE", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "PYTHONPATH")) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}
Push-Location $worktree
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:OMP_NUM_THREADS = "1"
    $env:PYTHONPATH = "src;."
    $optional = @()
    if ($Smoke) { $optional += "--smoke" }
    if ($Phase -eq "charts") {
        $options = @("--root", $DatasetRoot, "--manifest", $validation, "--out", $Output, "--workers", $Workers)
        & $ChartPython (Join-Path $PSScriptRoot "hybrid_charts.py") @options @optional
        if ($LASTEXITCODE -ne 0) { throw "Hybrid chart cache failed with exit code $LASTEXITCODE" }
    }
    if ($Phase -in @("source", "source-and-grade")) {
        $options = @("--root", $DatasetRoot, "--run", $Output, "--device", $Device)
        if ($Stream) { $options += "--stream" }
        & $TorchPython (Join-Path $PSScriptRoot "hybrid_source.py") @options @optional
        if ($LASTEXITCODE -ne 0) { throw "Hybrid source replay failed with exit code $LASTEXITCODE" }
    }
    if ($Phase -in @("grade", "source-and-grade")) {
        $options = @("--root", $DatasetRoot, "--train", $train, "--validation", $validation, "--run", $Output, "--native", $NativeScores)
        & $TorchPython (Join-Path $PSScriptRoot "hybrid_grade.py") @options @optional
        if ($LASTEXITCODE -ne 0) { throw "Hybrid scoring failed with exit code $LASTEXITCODE" }
    }
} finally {
    foreach ($pair in $previousEnvironment.GetEnumerator()) {
        [Environment]::SetEnvironmentVariable($pair.Key, $pair.Value, "Process")
    }
    Pop-Location
}
