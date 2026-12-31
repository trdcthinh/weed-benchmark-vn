$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Get-Command git, gh | Out-Null
gh auth status --hostname github.com
if ($LASTEXITCODE -ne 0) { gh auth login --hostname github.com --web --git-protocol https }
$userName = gh api user --jq .login
if ($LASTEXITCODE -ne 0 -or $userName -ne "trdcthinh") { throw "Sign in as trdcthinh." }
gh auth setup-git --hostname github.com
if ($LASTEXITCODE -ne 0) { throw "Git authentication failed." }
if (Test-Path .git) { throw "Extract into a clean folder." }
git init -b main
if ($LASTEXITCODE -ne 0) { throw "Cannot initialize." }
git add -- README.md requirements.txt field.py carrot.py classify.py report.py publish.ps1 field.log class.log carrot.log results samples BaoCaoCoDai.html .gitignore
if ($LASTEXITCODE -ne 0) { throw "Missing files." }
git -c user.name=trdcthinh -c user.email=trdcthinh@users.noreply.github.com commit -m "Add weed image experiments and Vietnamese report"
if ($LASTEXITCODE -ne 0) { throw "Commit failed." }
gh repo create trdcthinh/weed-benchmark-vn --private --source=. --remote=origin --push
if ($LASTEXITCODE -ne 0) { throw "Could not create or push. Check GitHub." }
$remoteHead = gh api repos/trdcthinh/weed-benchmark-vn/commits/main --jq .sha
if ($remoteHead -ne (git rev-parse HEAD)) { throw "Remote verification failed." }
Write-Output "https://github.com/trdcthinh/weed-benchmark-vn"
