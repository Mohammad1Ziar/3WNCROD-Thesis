# =============================================================================
#  Manual runner for Idea A (fuzzy 3WNCROD) -- implementations/9_Fuzzy1
#
#  This script only *drives* the Python runner; it never contains algorithm
#  logic itself.  Run it from the repository root:
#
#      .\implementations\9_Fuzzy1\run_manual.ps1 -Datasets A,MA,TH,W
#
#  Parameters
#  ---------
#  -Datasets      : comma separated family codes or subset names
#                   (A, C, G, H, L, MA, M, MU, TH, W, or A1, MA2, ...).
#                   Default: A,MA,TH,W  (the subsets that regressed most).
#  -Lambdas       : lambda grid, "start:step:stop" or comma separated list.
#                   Default: 0.1:0.1:2.0
#  -Gamma         : symmetric kernel width (0 <= gamma < 1). 0 = crisp limit.
#                   Default: 0.5
#  -GammaGrid     : sweep several gamma values, e.g. "0.25,0.5,0.75".
#                   Overrides -Gamma when given.
#  -OutDir        : output directory. Default: <repo>\result\9_Fuzzy1
#  -Jobs          : parallel worker processes (subsets are independent).
#  -VerifyCrisp   : additionally check gamma=0 against the crisp baseline.
#  -SaveScores    : store the raw MNOF scores under <OutDir>\Scores.
#  -LegacyAB      : reproduce the OLD asymmetric kernel (a=1,b=2). Diagnostic
#                   only -- this kernel inflates the neighbourhood and is the
#                   root cause of the earlier regression.
# =============================================================================

param(
    [string]$Datasets   = "A,MA,TH,W",
    [string]$Lambdas    = "0.1:0.1:2.0",
    [double]$Gamma      = 0.5,
    [string]$GammaGrid  = "",
    [string]$OutDir     = "",
    [int]$Jobs          = 1,
    [switch]$VerifyCrisp,
    [switch]$SaveScores,
    [switch]$LegacyAB
)

$ErrorActionPreference = 'Stop'

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$python   = Join-Path $repoRoot '.venv\Scripts\python.exe'
$runner   = Join-Path $PSScriptRoot 'run_fuzzy1.py'

if (-not (Test-Path $python)) {
    throw "Python interpreter not found at $python"
}
if (-not (Test-Path $runner)) {
    throw "Runner not found at $runner"
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $repoRoot 'result\9_Fuzzy1'
}

$datasetArgs = $Datasets -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$argList = @($runner, '--datasets') + $datasetArgs + @('--lambdas', $Lambdas, '--out-dir', $OutDir)

if (-not [string]::IsNullOrWhiteSpace($GammaGrid)) {
    $gammas = $GammaGrid -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }
    $argList += '--gamma-grid'
    $argList += $gammas
} else {
    $argList += @('--gamma', $Gamma)
}

if ($Jobs -gt 1) { $argList += @('--jobs', $Jobs) }
if ($VerifyCrisp) { $argList += '--verify-crisp' }
if ($SaveScores) { $argList += '--save-scores' }
if ($LegacyAB) { $argList += @('--a', '1', '--b', '2') }

Write-Host "repository : $repoRoot"
Write-Host "datasets   : $($datasetArgs -join ' ')"
Write-Host "lambdas    : $Lambdas"
Write-Host "kernel     : $(if ($LegacyAB) { 'legacy a=1,b=2' } elseif ($GammaGrid) { "gamma=$GammaGrid" } else { "gamma=$Gamma" })"
Write-Host "output dir : $OutDir"
Write-Host ('-' * 78)

Push-Location $repoRoot
try {
    & $python @argList
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}

if ($code -ne 0) {
    Write-Error "run_fuzzy1.py exited with code $code"
    exit $code
}

Write-Host ('-' * 78)
Write-Host "done -- artefacts in $OutDir"
exit 0
