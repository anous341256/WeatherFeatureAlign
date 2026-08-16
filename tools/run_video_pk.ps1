param(
    [string]$InputVideo = "",
    [string]$OutputDirectory = "",
    [double]$Threshold = 0.35,
    [int]$BatchSize = 2,
    [string]$PythonExecutable = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Paths = Get-Content (Join-Path $ProjectRoot "configs/paths.local.json") -Raw | ConvertFrom-Json
if (-not $InputVideo) {
    $InputVideo = Join-Path $ProjectRoot "data/test_videos/pexels_3087697_night_drive_720p.mp4"
}
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $ProjectRoot "results/video_pk/pexels_3087697"
}
$LabeledComparison = Join-Path $ProjectRoot "results/five_class_weather_eval/comparison.json"

& $PythonExecutable (Join-Path $ProjectRoot "src/compare_video_models.py") `
    --input $InputVideo `
    --baseline-checkpoint $Paths.imagenet_checkpoint `
    --predictive-checkpoint $Paths.predictive_checkpoint `
    --output-dir $OutputDirectory `
    --threshold $Threshold `
    --batch $BatchSize `
    --device cuda `
    --labeled-comparison $LabeledComparison

if ($LASTEXITCODE -ne 0) {
    throw "Video comparison failed with exit code $LASTEXITCODE"
}

Write-Host "Video comparison complete: $OutputDirectory"

