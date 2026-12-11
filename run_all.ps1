param(
    [ValidateSet('S1','S2','S3','S4','S5','S6','S7','S8','S9','S10')]
    [string]$From = 'S1'
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
New-Item -ItemType Directory -Force -Path 'runs' | Out-Null
$LogPath = Join-Path $ProjectRoot 'runs\run_all_log.txt'
"POST-HOC project runner started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'); From=$From" | Set-Content -LiteralPath $LogPath -Encoding utf8
$script:StepStates = [ordered]@{}
$script:StartAt = [int]$From.Substring(1)

function Write-Log([string]$Text) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') $Text"
    Write-Host $line
    Add-Content -LiteralPath $LogPath -Value $line -Encoding utf8
}
function Start-Step([string]$Id,[string]$Description) {
    if ([int]$Id.Substring(1) -lt $script:StartAt) { $script:StepStates[$Id]='SKIPPED'; return $false }
    Write-Log "===== $Id START: $Description ====="
    $script:StepStates[$Id]='RUNNING'
    return $true
}
function Finish-Step([string]$Id,[bool]$Ok) {
    if ($Ok) { $script:StepStates[$Id]='DONE'; Write-Log "===== $Id DONE ====="; return }
    $script:StepStates[$Id]='FAILED'
    Write-Log "===== $Id FAILED; stopping at first failure ====="
    foreach ($k in $script:StepStates.Keys) { Write-Host "$k $($script:StepStates[$k])" }
    exit 1
}
function Invoke-Python([string]$Id,[string[]]$Arguments) {
    Write-Log ("COMMAND: python " + ($Arguments -join ' '))
    $output = @(& python @Arguments 2>&1)
    $code = $LASTEXITCODE
    foreach ($item in $output) { Write-Log ([string]$item) }
    if ($code -ne 0) { Write-Log "Python exited with code $code"; Finish-Step $Id $false; return $null }
    return ,$output
}

if (Start-Step 'S1' 'environment check') { Invoke-Python 'S1' @('src\check_env.py') | Out-Null; Finish-Step 'S1' $true }
if (Start-Step 'S2' 'regenerate realistic injection results') { Invoke-Python 'S2' @('src\inject_realistic.py') | Out-Null; Finish-Step 'S2' $true }
if (Start-Step 'S3' 'compare injection results with committed baseline and check params audit') { Invoke-Python 'S3' @('src\compare_injection_csv.py') | Out-Null; Finish-Step 'S3' $true }
if (Start-Step 'S4' 'save post-hoc drift analysis transcript') {
    Write-Log 'HEADER: POST-HOC drift analysis; uses the previously evaluated O3 test artifact only; no test rerun.'
    $out = @(& python 'src\drift_analysis.py' 2>&1); $code=$LASTEXITCODE
    $content = @('POST-HOC drift analysis output; source: frozen saved O3 test scores.') + @($out | ForEach-Object { [string]$_ })
    $content | Set-Content -LiteralPath 'runs\drift_analysis_output.txt' -Encoding utf8
    foreach ($line in $content) { Write-Log $line }
    if ($code -ne 0) { Write-Log "Python exited with code $code"; Finish-Step 'S4' $false }
    Finish-Step 'S4' $true
}
if (Start-Step 'S5' 'validation-only frozen final_eval and alarm-level check') {
    $out = Invoke-Python 'S5' @('src\final_eval.py')
    $line = @($out | ForEach-Object { [string]$_ } | Where-Object { $_ -match 'alarm levels \(validation 99th percentile\):' }) | Select-Object -First 1
    if (-not $line) { Write-Log 'Could not find the printed validation alarm-level dictionary.'; Finish-Step 'S5' $false }
    $expected = [ordered]@{ simple=1.0807; cnn=0.7878; 'energy-max'=2.8193; 'energy-top5'=2.5209; 'dense-max'=0.8843; 'dense-top5'=0.8331; 'conv-max'=0.8764; 'conv-top5'=0.822 }
    foreach ($key in $expected.Keys) {
        $m=[regex]::Match($line, [regex]::Escape($key) + '[^:]*:\s*([0-9.]+)')
        if (-not $m.Success) { Write-Log "Alarm level missing: $key"; Finish-Step 'S5' $false }
        $actual=[double]::Parse($m.Groups[1].Value,[Globalization.CultureInfo]::InvariantCulture)
        Write-Log ("alarm {0}: actual={1:F4}, expected={2:F4}" -f $key,$actual,$expected[$key])
        if ([Math]::Round($actual,3) -ne [Math]::Round([double]$expected[$key],3)) { Write-Log "Alarm mismatch for $key"; Finish-Step 'S5' $false }
    }
    Finish-Step 'S5' $true
}
if (Start-Step 'S6' 'train dense seed 2 then seed 3 (validation only)') {
    Invoke-Python 'S6' @('src\train_dense.py','config\dense_173k_seed2.json') | Out-Null
    Invoke-Python 'S6' @('src\train_dense.py','config\dense_173k_seed3.json') | Out-Null
    Finish-Step 'S6' $true
}
if (Start-Step 'S7' 'seed robustness check; no O3 test sets') { Invoke-Python 'S7' @('src\seed_check.py') | Out-Null; Finish-Step 'S7' $true }
if (Start-Step 'S8' 'quiet-only O4a adaptation and adapt-test evaluation') {
    Invoke-Python 'S8' @('src\adapt_o4a.py') | Out-Null
    Invoke-Python 'S8' @('src\eval_adapted.py') | Out-Null
    Finish-Step 'S8' $true
}
if (Start-Step 'S9' 'report tables, figures, and CSV-backed summary') {
    Invoke-Python 'S9' @('src\make_report_tables.py') | Out-Null
    Invoke-Python 'S9' @('src\make_figures.py') | Out-Null
    Invoke-Python 'S9' @('src\make_summary.py') | Out-Null
    Finish-Step 'S9' $true
}
if (Start-Step 'S10' 'compile scripts and show git status') {
    $files = @(Get-ChildItem -LiteralPath 'src' -Filter '*.py' -File | ForEach-Object { $_.FullName })
    if ($files.Count -eq 0) { Write-Log 'No Python scripts found in src.'; Finish-Step 'S10' $false }
    Invoke-Python 'S10' (@('-m','py_compile') + $files) | Out-Null
    $status = @(& git status --short 2>&1); $code=$LASTEXITCODE
    foreach ($line in $status) { Write-Log ([string]$line) }
    if ($code -ne 0) { Finish-Step 'S10' $false }
    Finish-Step 'S10' $true
}
Write-Log '===== RUN SUMMARY ====='
foreach ($k in $script:StepStates.Keys) { Write-Log "$k $($script:StepStates[$k])" }
$summary = @(& python 'src\runner_summary.py' 2>&1); $summaryCode=$LASTEXITCODE
foreach ($line in $summary) { Write-Log ([string]$line) }
if ($summaryCode -ne 0) { Write-Log "Summary helper failed with code $summaryCode"; exit 1 }
Write-Log "Full log: $LogPath"
