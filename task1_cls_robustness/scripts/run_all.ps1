$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

Write-Host "[Task 1] Using Python: $Python"
& $Python (Join-Path $RepoRoot "task1_cls_robustness\scripts\prepare_data.py")
& $Python (Join-Path $RepoRoot "task1_cls_robustness\scripts\run_experiments.py") --skip-existing @args
