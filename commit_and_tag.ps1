$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host 'Repository status before submission commits:'
git status --short
Write-Host 'Diff summary:'
git diff --stat

$preStaged = @(& git diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect the Git index.' }
if ($preStaged.Count -gt 0) { throw 'Refusing to mix pre-staged changes into the submission commits; unstage/review them first.' }
$tracked = @(& git ls-files)
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect tracked paths.' }
$forbiddenTracked = @($tracked | Where-Object { $_ -match '^(data/|\.venv/|runs/models/|__pycache__/|.+/__pycache__/)' })
if ($forbiddenTracked.Count -gt 0) { $forbiddenTracked | ForEach-Object { Write-Host $_ }; throw 'Refusing: data, model checkpoints, virtual-environment, or cache paths are tracked.' }
$changedFrozen = @(& git status --short -- 'runs/models/cnn_z64_lr1e-3.pt' 'runs/models/dense_173k.pt' 'runs/models/conv1d_c16.pt')
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect frozen checkpoint status.' }
if ($changedFrozen.Count -gt 0) { $changedFrozen | ForEach-Object { Write-Host $_ }; throw 'Refusing: a frozen model checkpoint is modified.' }

function Commit-Group([string]$Message,[string[]]$Paths) {
    $present = @($Paths | Where-Object { Test-Path -LiteralPath $_ })
    if ($present.Count -eq 0) { Write-Host "No present paths for '$Message'; skip empty group."; return }
    git add -A -- $present
    if ($LASTEXITCODE -ne 0) { throw "git add failed for '$Message'." }
    $staged = @(& git diff --cached --name-only)
    if ($LASTEXITCODE -ne 0) { throw 'Could not inspect staged changes.' }
    if ($staged.Count -eq 0) { Write-Host "No staged changes for '$Message'; skip empty commit."; return }
    $forbiddenStaged = @($staged | Where-Object { $_ -match '^(data/|\.venv/|runs/models/|__pycache__/|.+/__pycache__/)' })
    if ($forbiddenStaged.Count -gt 0) { $forbiddenStaged | ForEach-Object { Write-Host $_ }; throw 'Refusing to commit a protected local-data/model/cache path.' }
    Write-Host "Status before commit: $Message"
    git status --short
    git diff --cached --stat
    git commit -m $Message
    if ($LASTEXITCODE -ne 0) { throw "Commit failed: $Message" }
}

Commit-Group 'Add post-hoc analysis scripts and runner' @('src','config','run_all.ps1','commit_and_tag.ps1','.gitignore','LICENSE','requirements.txt','requirements-realistic-injection.txt','requirements-data-prep.txt')
$resultPaths = @('runs/drift_analysis_output.txt','runs/seed_check.csv','runs/run_log.csv','runs/adapt_o4a_results.csv',
    'runs/adapted_injection_results.csv','runs/realistic_injection_params.csv','runs/run_all_log.txt',
    'runs/report_tables','runs/figures')
Commit-Group 'Add post-hoc results and report figures' $resultPaths
Commit-Group 'Document results and failed O4 label attempt' @('README.md','docs','notebooks/LiGO2.ipynb')

$branch = (& git branch --show-current).Trim()
if ($LASTEXITCODE -ne 0 -or -not $branch) { throw 'Could not determine the submission branch.' }
$finalTag = @(& git tag --list 'final')
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect local tags.' }
$remoteFinal = @(& git ls-remote --tags origin 'refs/tags/final')
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect remote tags.' }
if ($finalTag.Count -gt 0 -or $remoteFinal.Count -gt 0) { throw 'Refusing to overwrite an existing local or remote tag final.' }
$remoteFreeze = @(& git ls-remote --tags origin 'refs/tags/code-freeze-2026-12-11')
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect the existing code-freeze tag.' }
git tag final
if ($LASTEXITCODE -ne 0) { throw 'Could not create final tag.' }
$freezeTag = @(& git tag --list 'code-freeze-2026-12-11')
if ($freezeTag.Count -eq 0) {
    if ($remoteFreeze.Count -gt 0) {
        git fetch origin tag code-freeze-2026-12-11
        if ($LASTEXITCODE -ne 0) { throw 'Could not preserve the existing remote code-freeze tag locally.' }
    } else {
        git tag code-freeze-2026-12-11
        if ($LASTEXITCODE -ne 0) { throw 'Could not create code-freeze-2026-12-11.' }
    }
}
git push origin $branch
if ($LASTEXITCODE -ne 0) { throw 'git push failed.' }
git push origin final
if ($LASTEXITCODE -ne 0) { throw 'Could not push final tag.' }
if ($remoteFreeze.Count -eq 0) {
    git push origin code-freeze-2026-12-11
    if ($LASTEXITCODE -ne 0) { throw 'Could not push code-freeze-2026-12-11 tag.' }
} else { Write-Host 'Keeping the already-published code-freeze-2026-12-11 tag unchanged.' }
Write-Host 'Final status:'
git status --short
Write-Host 'Recent commits:'
git log --oneline -10
Write-Host 'Tracked files:'
git ls-files
