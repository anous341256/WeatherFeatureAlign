param(
    [string]$Python = "C:\ProgramData\Anaconda3\envs\yolo_env\python.exe",
    [string]$OutputDir = "results\visual_pk\pexels_5921059_mild",
    [double]$Threshold = 0.70
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

& $Python src\render_day_night_pk.py `
    --day-video data\test_videos\pexels_5921059_day_drive_720p.mp4 `
    --lowlight-video results\synthetic_video_pk\pexels_5921059_mild\synthetic_lowlight.mp4 `
    --day-baseline results\synthetic_video_pk\pexels_5921059\daylight\baseline_predictions.json `
    --day-predictive results\synthetic_video_pk\pexels_5921059\daylight\predictive_predictions.json `
    --lowlight-baseline results\synthetic_video_pk\pexels_5921059_mild\demo_threshold_070\baseline_predictions.json `
    --lowlight-predictive results\synthetic_video_pk\pexels_5921059_mild\demo_threshold_070\predictive_predictions.json `
    --output-dir $OutputDir --threshold $Threshold
if ($LASTEXITCODE -ne 0) { throw "Complete visual PK rendering failed" }
Write-Host "Finished: $(Resolve-Path "$OutputDir\VISUAL_PK_REPORT.md")"
