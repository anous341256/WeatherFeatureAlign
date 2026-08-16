param(
    [string]$PythonExecutable = "python",
    [string]$InputVideo = "data\test_videos\pexels_5921059_day_drive_720p.mp4",
    [string]$OutputDir = "results\synthetic_video_pk\pexels_5921059",
    [string]$BaselineCheckpoint = "",
    [string]$PredictiveCheckpoint = "",
    [double]$Threshold = 0.35,
    [int]$Batch = 2,
    [int]$Seed = 42,
    [ValidateSet("training_sampled", "demo_mild")]
    [string]$Profile = "training_sampled"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$ConfigPath = Join-Path $RepoRoot "configs\paths.local.json"
if ((-not $BaselineCheckpoint -or -not $PredictiveCheckpoint) -and -not (Test-Path $ConfigPath)) {
    throw "Missing configs\paths.local.json. Copy configs\paths.example.json and set local paths."
}
if (Test-Path $ConfigPath) {
    $Paths = Get-Content $ConfigPath -Raw | ConvertFrom-Json
    if (-not $BaselineCheckpoint) { $BaselineCheckpoint = $Paths.imagenet_checkpoint }
    if (-not $PredictiveCheckpoint) { $PredictiveCheckpoint = $Paths.predictive_checkpoint }
}
$Labeled = "results\five_class_weather_eval\comparison.json"
$Lowlight = Join-Path $OutputDir "synthetic_lowlight.mp4"
$Paired = Join-Path $OutputDir "day_vs_lowlight.mp4"
$Metadata = Join-Path $OutputDir "degradation_metadata.json"
$Preview = Join-Path $OutputDir "day_vs_lowlight_preview.jpg"
$DayDir = Join-Path $OutputDir "daylight"
$LowDir = Join-Path $OutputDir "synthetic_lowlight"

& $PythonExecutable src\synthesize_lowlight_video.py --input $InputVideo --output $Lowlight `
    --paired-output $Paired --metadata $Metadata --preview $Preview --seed $Seed `
    --profile $Profile
if ($LASTEXITCODE -ne 0) { throw "Lowlight synthesis failed" }
& $PythonExecutable src\compare_video_models.py --input $InputVideo --baseline-checkpoint $BaselineCheckpoint `
    --predictive-checkpoint $PredictiveCheckpoint --output-dir $DayDir --threshold $Threshold `
    --batch $Batch --device cuda --labeled-comparison $Labeled
if ($LASTEXITCODE -ne 0) { throw "Daylight inference failed" }
& $PythonExecutable src\compare_video_models.py --input $Lowlight --baseline-checkpoint $BaselineCheckpoint `
    --predictive-checkpoint $PredictiveCheckpoint --output-dir $LowDir --threshold $Threshold `
    --batch $Batch --device cuda --labeled-comparison $Labeled
if ($LASTEXITCODE -ne 0) { throw "Lowlight inference failed" }
& $PythonExecutable src\analyze_synthetic_video_pk.py --day-dir $DayDir --lowlight-dir $LowDir `
    --metadata $Metadata --labeled-comparison $Labeled --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) { throw "PK analysis failed" }
Write-Host "Finished: $(Resolve-Path (Join-Path $OutputDir 'REPORT.md'))"
