$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host 'Repository status before submission commits:'
git status --short
Write-Host 'Diff summary:'
git diff --stat

$frozen = @('runs/models/cnn_z64_lr1e-3.pt','runs/models/dense_173k.pt','runs/models/conv1d_c16.pt')
$changed = @(& git status --short -- $frozen)
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect frozen checkpoint status.' }
if ($changed.Count -gt 0) { $changed | ForEach-Object { Write-Host $_ }; throw 'Refusing: a frozen model checkpoint is modified.' }
$tracked = @(& git ls-files -- data __pycache__ '**/__pycache__')
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect tracked data/cache paths.' }
if ($tracked.Count -gt 0) { $tracked | ForEach-Object { Write-Host $_ }; throw 'Refusing: data/ or __pycache__/ is tracked.' }

function Commit-Group([string]$Message,[string[]]$Paths) {
    $present = @($Paths | Where-Object { Test-Path -LiteralPath $_ })
    if ($present.Count -eq 0) { Write-Host "No present paths for '$Message'; skip empty group."; return }
    git add -A -- $present
    if ($LASTEXITCODE -ne 0) { throw "git add failed for '$Message'." }
    $staged = @(& git diff --cached --name-only)
    if ($LASTEXITCODE -ne 0) { throw 'Could not inspect staged changes.' }
    if ($staged.Count -eq 0) { Write-Host "No staged changes for '$Message'; skip empty commit."; return }
    Write-Host "Status before commit: $Message"
    git status --short
    git diff --cached --stat
    git commit -m $Message
    if ($LASTEXITCODE -ne 0) { throw "Commit failed: $Message" }
}

Commit-Group 'Add post-hoc analysis scripts and runner' @('src','config','run_all.ps1','commit_and_tag.ps1','.gitignore')
$resultPaths = @('runs/drift_analysis_output.txt','runs/seed_check.csv','runs/adapt_o4a_results.csv',
    'runs/adapted_injection_results.csv','runs/realistic_injection_params.csv','runs/run_all_log.txt',
    'runs/report_tables','runs/figures')
Commit-Group 'Add post-hoc results and report figures' $resultPaths
Commit-Group 'Document results and failed O4 label attempt' @('README.md','docs','notebooks/LiGO2.ipynb')

git push
if ($LASTEXITCODE -ne 0) { throw 'git push failed.' }
$existingTag = @(& git tag --list 'code-freeze-2026-12-11')
if ($existingTag.Count -gt 0) { throw 'Refusing to overwrite existing tag code-freeze-2026-12-11.' }
git tag code-freeze-2026-12-11
if ($LASTEXITCODE -ne 0) { throw 'Could not create code-freeze-2026-12-11.' }
git push origin code-freeze-2026-12-11
if ($LASTEXITCODE -ne 0) { throw 'Could not push code-freeze-2026-12-11.' }
Write-Host 'Final status:'
git status --short
Write-Host 'Recent commits:'
git log --oneline -10
Write-Host 'Tracked files:'
git ls-files
