param([Parameter(Mandatory=$true)][string]$Attempt)
$ErrorActionPreference = 'Stop'
$taskRoot = 'E:/ThermalGS/FasterGS4D_IR_Research'
$taskDraft = Join-Path $taskRoot 'reports/sh_training_preparation_draft'
if ($Attempt -notmatch '^cpu_attempt[1-9][0-9]*$') { throw 'Invalid attempt name' }
$taskPython = 'E:/ThermalGS/FasterGS4D_IR/.conda/nerficg/python.exe'
$taskScript = Join-Path $taskDraft 'check_cpu.py'
$taskSpec = Join-Path $taskDraft 'README_zh.md'
$taskOut = Join-Path $taskDraft $Attempt
$taskStdout = Join-Path $taskDraft ($Attempt + '.stdout.log')
$taskStderr = Join-Path $taskDraft ($Attempt + '.stderr.log')
$taskReceipt = Join-Path $taskDraft ($Attempt + '.process.json')
foreach ($taskPath in @($taskOut, $taskStdout, $taskStderr, $taskReceipt)) {
    if (Test-Path -LiteralPath $taskPath) { throw "Previous attempt exists: $taskPath" }
}
$taskSpecSha = (Get-FileHash -LiteralPath $taskSpec -Algorithm SHA256).Hash.ToLowerInvariant()
$taskArguments = @('-B', '-u', $taskScript, '--spec-sha256', $taskSpecSha, '--out', $taskOut)
$taskStarted = [DateTime]::UtcNow.ToString('o')
$taskProcess = Start-Process -FilePath $taskPython -ArgumentList $taskArguments -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput $taskStdout -RedirectStandardError $taskStderr -Wait -PassThru
$taskExit = $taskProcess.ExitCode
$taskRecord = [ordered]@{
    schema = 'actual_process.v1'
    command = @($taskPython) + $taskArguments
    cwd = $taskRoot
    pid = $taskProcess.Id
    started_utc = $taskStarted
    finished_utc = [DateTime]::UtcNow.ToString('o')
    actual_exit_code = $taskExit
    stdout_path = $taskStdout
    stderr_path = $taskStderr
    wrapper_path = $PSCommandPath
    wrapper_sha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    checker_sha256 = (Get-FileHash -LiteralPath $taskScript -Algorithm SHA256).Hash.ToLowerInvariant()
    spec_sha256 = $taskSpecSha
}
$taskRecord | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $taskReceipt -Encoding utf8
Get-Content -LiteralPath $taskStdout
if ($taskExit -ne 0) { Get-Content -LiteralPath $taskStderr }
exit $taskExit
