param([string]$RepositoryName='E-D3DGS-reproduction', [string]$GhExe='')
$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
if (!$GhExe) {
    if (Test-Path '.runtime/gh/bin/gh.exe') { $GhExe=(Resolve-Path '.runtime/gh/bin/gh.exe').Path }
    else { $GhExe=(Get-Command gh -ErrorAction Stop).Source }
}
& $GhExe auth status
if ($LASTEXITCODE -ne 0) { throw 'Sign in using gh auth login before publishing.' }
if (!(Test-Path 'deployment/results.json')) { throw 'Verified experiment results are required before publishing.' }
if ((git branch --show-current) -ne 'main') { throw 'Expected main branch.' }
if (git status --porcelain) { throw 'Commit the reviewed changes before publishing.' }
$owner=& $GhExe api user --jq .login
if ($LASTEXITCODE -ne 0) { throw 'Could not read authenticated account.' }
& $GhExe repo create "$owner/$RepositoryName" --private --source . --remote origin --push --description 'E-D3DGS Windows reproduction and DTG RGB baseline; pinned upstream and measured results'
if ($LASTEXITCODE -ne 0) { throw 'Repository creation or push failed; no force overwrite attempted.' }
& $GhExe repo edit "$owner/$RepositoryName" --default-branch main
if ($LASTEXITCODE -ne 0) { throw 'Could not set default branch to main.' }
$local=git rev-parse HEAD
$remote=(git ls-remote origin refs/heads/main).Split()[0]
if ($local -ne $remote) { throw 'Remote main does not match local commit.' }
& $GhExe repo view "$owner/$RepositoryName" --json url,nameWithOwner,defaultBranchRef,isPrivate
