param(
    [int]$BatchSize = 2,
    [int]$Workers = 4,
    [string]$Device = "cuda",
    [string]$PythonExecutable = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Paths = Get-Content (Join-Path $ProjectRoot "configs/paths.local.json") -Raw | ConvertFrom-Json
$EvalScript = Join-Path $ProjectRoot "src/eval_fasterrcnn_kitti5_weather.py"
$CompareScript = Join-Path $ProjectRoot "tools/compare_five_class_eval.py"
$OutputRoot = [System.IO.Path]::GetFullPath($Paths.output_root)

$Runs = @(
    @{ Name = "imagenet_frozen"; Checkpoint = $Paths.imagenet_checkpoint },
    @{ Name = "predictive_frozen"; Checkpoint = $Paths.predictive_checkpoint }
)

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

foreach ($Run in $Runs) {
    $RunOutput = Join-Path $OutputRoot $Run.Name
    $Summary = Join-Path $RunOutput "fasterrcnn_weather_eval_summary.json"
    if (Test-Path $Summary) {
        Write-Host "Skipping completed evaluation: $($Run.Name)"
        continue
    }

    New-Item -ItemType Directory -Force -Path $RunOutput | Out-Null
    $Log = Join-Path $RunOutput "console.log"
    # tqdm writes normal progress updates to stderr. Windows PowerShell turns
    # native stderr into ErrorRecord objects, so temporarily allow that stream
    # through the logger and judge success only by the native exit code.
    $PreviousErrorAction = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $PythonExecutable $EvalScript `
        --dataset $Paths.dataset `
        --checkpoint $Run.Checkpoint `
        --output $RunOutput `
        --batch $BatchSize `
        --workers $Workers `
        --device $Device 2>&1 | Tee-Object -FilePath $Log
    $EvaluationExitCode = $LASTEXITCODE
    $ErrorActionPreference = $PreviousErrorAction
    if ($EvaluationExitCode -ne 0) {
        throw "Evaluation failed for $($Run.Name) with exit code $EvaluationExitCode"
    }
}

& $PythonExecutable $CompareScript --root $OutputRoot
if ($LASTEXITCODE -ne 0) {
    throw "Comparison generation failed with exit code $LASTEXITCODE"
}

Write-Host "Five-class evaluation complete: $OutputRoot"
