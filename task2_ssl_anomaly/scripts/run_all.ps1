$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}
if (-not $env:HF_ENDPOINT) {
    $env:HF_ENDPOINT = "https://hf-mirror.com"
}

Write-Host "[Task 2] Using Python: $Python"
& $Python (Join-Path $RepoRoot "task2_ssl_anomaly\scripts\prepare_data.py")
& $Python (Join-Path $RepoRoot "task2_ssl_anomaly\scripts\run_experiments.py") --skip-existing @args
