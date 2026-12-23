# Runs everything on Windows. First: $env:OPENAI_API_KEY="your_key"
Set-Location $PSScriptRoot
if (-not $env:OPENAI_API_KEY) { Write-Error "Set OPENAI_API_KEY first"; exit 1 }
foreach ($step in @("pip install -r requirements.txt", "pytest -q",
                    "run_all.py --provider openai", "make_report.py")) {
    $parts = $step.Split(" ")
    if ($parts[0] -eq "pip" -or $parts[0] -eq "pytest") { python -m $parts } else { python $parts }
    if ($LASTEXITCODE -ne 0) { Write-Error "Stopped at: $step"; exit 1 }
}
