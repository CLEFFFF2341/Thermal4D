param([int]$AfterRound8ProcessId=0,[switch]$PreloadExtension)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskLaunchPrefix=@()
if ($PreloadExtension) {
    $preloadChecks=Get-Content -Raw reports/thermal_v2/canonical_preload_verification.json | ConvertFrom-Json
    if (!$preloadChecks.checks_passed) { throw 'Preload continuation check missing' }
    $taskLaunchPrefix=@('deployment/run_canonical_preloaded.py')
}
$taskPrefix='reports/thermal_v2/round9_unit_prefix500_s0'
$taskManifest=Get-Content -Raw -LiteralPath "$taskPrefix/protocol.json" | ConvertFrom-Json
$taskChecks=Get-Content -Raw -LiteralPath reports/thermal_v2/round9_smoke_summary.json | ConvertFrom-Json
if (!$taskChecks.checks_passed) { throw 'Round 9 smoke checks are not complete' }
function Assert-TaskSources {
    foreach ($entry in $taskManifest.source_sha256.PSObject.Properties) {
        $actual=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $taskRoot $entry.Name)).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "Source changed since the verified prefix: $($entry.Name)" }
    }
}
Assert-TaskSources
$taskCommit=(& git rev-parse HEAD).Trim()
if ($LASTEXITCODE) { throw 'Cannot record source commit' }
$taskRuns=@(
    [ordered]@{name='round9_unit_rgb_s0';mode='rgb';status='queued'},
    [ordered]@{name='round9_unit_shared_s0';mode='shared_opacity';status='queued'},
    [ordered]@{name='round9_unit_private_s0';mode='private_opacity';status='queued'}
)
$taskQueue=[ordered]@{created_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;
    dependency_process_id=$AfterRound8ProcessId;stage='prepared';runs=$taskRuns;preloaded_extension=[bool]$PreloadExtension;bootstrap_sha256=if ($PreloadExtension) {(Get-FileHash deployment/run_canonical_preloaded.py -Algorithm SHA256).Hash.ToLowerInvariant()} else {$null}}
function Save-TaskQueue {
    ConvertTo-Json -InputObject $taskQueue -Depth 7 | Set-Content -LiteralPath reports/thermal_v2/round9_queue.json
}
try {
    if ($AfterRound8ProcessId -gt 0) {
        $taskQueue.stage='awaiting_round8';Save-TaskQueue
        Write-Output "Round 9 queued after round 8 (process $AfterRound8ProcessId)."
        while (!(Test-Path -LiteralPath reports/thermal_v2/round8_final.json)) {
            $dependency=Get-Content -Raw -LiteralPath reports/thermal_v2/round8_queue.json | ConvertFrom-Json
            if (@($dependency | Where-Object { $_.status -eq 'failed' }).Count) { throw 'Round 8 failed; inspect it before starting round 9' }
            if (!(Get-Process -Id $AfterRound8ProcessId -ErrorAction SilentlyContinue)) { throw 'Round 8 process ended without the required final summary' }
            Start-Sleep -Seconds 20
        }
        $dependency=Get-Content -Raw -LiteralPath reports/thermal_v2/round8_queue.json | ConvertFrom-Json
        if (@($dependency | Where-Object { $_.status -eq 'complete' }).Count -ne 3) { throw 'Round 8 summary exists but its three arms are not complete' }
    }
    $taskQueue.stage='running';Save-TaskQueue
    foreach ($taskRun in $taskRuns) {
        Assert-TaskSources
        $taskOut="reports/thermal_v2/$($taskRun.name)"
        if (Test-Path -LiteralPath $taskOut) { throw "Refusing to overwrite experiment: $taskOut" }
        $taskRun.status='running';$taskRun.started_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
        & $taskPython -u -X faulthandler @taskLaunchPrefix deployment/train_canonical_units.py --name $taskRun.name --mode $taskRun.mode --resume $taskPrefix --end 30000 *> "deployment/thermal_v9_$($taskRun.mode).log"
        $taskRun.exit_code=$LASTEXITCODE;$taskRun.finished_utc=[DateTime]::UtcNow.ToString('o')
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$taskOut/complete.json")) {
            $taskRun.status='failed';Save-TaskQueue
            throw "Training failed: $($taskRun.name), exit $($taskRun.exit_code)"
        }
        $taskRun.status='trained';Save-TaskQueue
        & $taskPython -u -X faulthandler @taskLaunchPrefix deployment/inspect_canonical_units.py --run $taskOut --ir-metrics *> "deployment/thermal_v9_$($taskRun.mode)_diagnostics.log"
        if ($LASTEXITCODE) { throw "Diagnostics failed: $($taskRun.name)" }
        $taskRun.status='complete';Save-TaskQueue
        Get-Content -LiteralPath "deployment/thermal_v9_$($taskRun.mode).log" -Tail 3
    }
    & $taskPython deployment/summarize_thermal_v2.py --baseline round9_unit_rgb_s0 --runs round9_unit_rgb_s0 round9_unit_shared_s0 round9_unit_private_s0 --out round9_final
    if ($LASTEXITCODE) { throw 'Round 9 summary failed' }
    & $taskPython deployment/compare_thermal_renders.py --runs round5_rgb_s0 round9_unit_rgb_s0 round9_unit_shared_s0 round9_unit_private_s0 --labels 'Earlier RGB 4DGS' 'Unit canonical RGB' 'Unit shared IR' 'Unit private IR' --out round9_comparison
    if ($LASTEXITCODE) { throw 'Round 9 comparison failed' }
    & $taskPython deployment/plot_thermal_experiments.py --runs round9_unit_rgb_s0 round9_unit_shared_s0 round9_unit_private_s0 round5_rgb_s0 --labels 'Unit canonical RGB' 'Unit shared IR' 'Unit private IR' 'Earlier RGB 4DGS' --out round9_curves
    if ($LASTEXITCODE) { throw 'Round 9 curves failed' }
    $taskQueue.stage='complete';$taskQueue.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
} catch {
    $taskQueue.stage='failed';$taskQueue.error=$_.Exception.Message;Save-TaskQueue
    throw
}
