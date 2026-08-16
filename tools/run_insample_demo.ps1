param(
    [string]$PythonExecutable = "python",
    [string]$OutputDir = "results\insample_demo",
    [string]$Dataset = "",
    [string]$BaselineCheckpoint = "",
    [string]$PredictiveCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$ConfigPath = Join-Path $RepoRoot "configs\paths.local.json"
if ((-not $Dataset -or -not $BaselineCheckpoint -or -not $PredictiveCheckpoint) -and -not (Test-Path $ConfigPath)) {
    throw "Missing configs\paths.local.json. Copy configs\paths.example.json and set local paths."
}
if (Test-Path $ConfigPath) {
    $Paths = Get-Content $ConfigPath -Raw | ConvertFrom-Json
    if (-not $Dataset) { $Dataset = $Paths.dataset }
    if (-not $BaselineCheckpoint) { $BaselineCheckpoint = $Paths.imagenet_checkpoint }
    if (-not $PredictiveCheckpoint) { $PredictiveCheckpoint = $Paths.predictive_checkpoint }
}

& $PythonExecutable src\build_insample_demo_video.py --dataset $Dataset --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) { throw "In-sample video build failed" }
& $PythonExecutable src\compare_video_models.py --input "$OutputDir\insample_demo_mild.mp4" `
    --baseline-checkpoint $BaselineCheckpoint --predictive-checkpoint $PredictiveCheckpoint `
    --output-dir "$OutputDir\model_pk" --threshold 0.70 --batch 2 --device cuda
if ($LASTEXITCODE -ne 0) { throw "In-sample inference failed" }
& $PythonExecutable src\render_insample_demo.py --video "$OutputDir\insample_demo_mild.mp4" `
    --metadata "$OutputDir\insample_metadata.json" `
    --baseline "$OutputDir\model_pk\baseline_predictions.json" `
    --predictive "$OutputDir\model_pk\predictive_predictions.json" `
    --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) { throw "In-sample rendering failed" }
Write-Host "Finished: $(Resolve-Path "$OutputDir\INSAMPLE_DEMO_REPORT.md")"
