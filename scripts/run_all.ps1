# Rebuild everything and re-run every evaluation. Logs go to logs/, results to results/.
# Prerequisites: Docker Desktop running; Python venv created (see README); an LLM server
# (LM Studio on :1234 by default) for the LLM steps.
#   powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1 [-SkipLlm] [-BaleBeyt C:\path\to\balebeyt]
param(
    [switch]$SkipLlm,
    [string]$BaleBeyt = "$PSScriptRoot\..\..\balebeyt"
)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs, results | Out-Null

function Step($name, [scriptblock]$cmd) {
    Write-Host "==> $name"
    & $cmd 2>&1 | Tee-Object -FilePath "logs\$name.log"
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE); see logs\$name.log" }
}

docker compose up -d --wait

# Part A
Step "listings_ingest" { & $py -m pmsai.listings.ingest }
Step "listings_embed"  { & $py -m pmsai.listings.embed }
Step "listings_recsys" { & $py -m pmsai.listings.recsys }

# Part B/C data: BaleBeyt's generator, run read-only, output into this repo.
$gen = Join-Path $BaleBeyt "tools\test_data\generate_dataset.py"
if (-not (Test-Path "data\raw\pms\landlord_a1.json")) {
    New-Item -ItemType Directory -Force data\raw\pms | Out-Null
    foreach ($spec in @(@("a1", 800, 101), @("b2", 400, 202), @("c3", 150, 303))) {
        $tag, $n, $seed = $spec
        $uid = & $py -I -c "import uuid;print(uuid.uuid5(uuid.NAMESPACE_URL,'pms-ai-lab/landlord/$tag'))"
        Step "pms_generate_$tag" { & $py -I -B $gen $n --seed $seed --as-of 2026-12-07 --user-id $uid --expenses-per-property 2 --output "data\raw\pms\landlord_$tag.json" }
    }
}
Step "portfolio_load" { & $py -m pmsai.portfolio.load }
Step "pytest" { & $py -m pytest -q }

if (-not $SkipLlm) {
    Step "listings_search_eval"    { & $py -m pmsai.listings.search_eval }
    Step "portfolio_text2sql_eval" { & $py -m pmsai.portfolio.evaluate --tag v2 }
    Step "portfolio_text2sql_holdout" { & $py -m pmsai.portfolio.evaluate --tag holdout --questions portfolio_questions_holdout.json --no-adversarial }
    Step "portfolio_answers_strict" { & $py -m pmsai.portfolio.rescore_answers }
    Step "actions_eval"            { & $py -m pmsai.actions.evaluate }
}
Write-Host "Done. Results are in results\."
