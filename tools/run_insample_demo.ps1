param(
    [string]$Python = "C:\ProgramData\Anaconda3\envs\yolo_env\python.exe",
    [string]$OutputDir = "results\insample_demo"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$Dataset = "D:\New_research\datasets\kitti_yolo_5cls"
$Baseline = "D:\New_research\runs\downstream_detection_5cls\fasterrcnn_resnet18_imagenet_clean_frozen\best_checkpoint.pth"
$Predictive = "D:\New_research\runs\downstream_detection_5cls\fasterrcnn_resnet18_predictive_clean_frozen\best_checkpoint.pth"

& $Python src\build_insample_demo_video.py --dataset $Dataset --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) { throw "In-sample video build failed" }
& $Python src\compare_video_models.py --input "$OutputDir\insample_demo_mild.mp4" `
    --baseline-checkpoint $Baseline --predictive-checkpoint $Predictive `
    --output-dir "$OutputDir\model_pk" --threshold 0.70 --batch 2 --device cuda
if ($LASTEXITCODE -ne 0) { throw "In-sample inference failed" }
& $Python src\render_insample_demo.py --video "$OutputDir\insample_demo_mild.mp4" `
    --metadata "$OutputDir\insample_metadata.json" `
    --baseline "$OutputDir\model_pk\baseline_predictions.json" `
    --predictive "$OutputDir\model_pk\predictive_predictions.json" `
    --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) { throw "In-sample rendering failed" }
Write-Host "Finished: $(Resolve-Path "$OutputDir\INSAMPLE_DEMO_REPORT.md")"
