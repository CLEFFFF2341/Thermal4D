$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskQueuePath='reports/thermal_v2/round9_queue.json'
$taskName='round9_unit_shared_s0'
$taskSegment='round9_unit_shared_resume15000_s0'
$taskOut="reports/thermal_v2/$taskName"
$taskArchive="$taskOut/recovery_before_shared_20261106"
$taskQueue=Get-Content -LiteralPath $taskQueuePath -Raw | ConvertFrom-Json -AsHashtable
$taskManifest=Get-Content -LiteralPath "$taskArchive/protocol.json" -Raw | ConvertFrom-Json
$taskRecovery=Get-Content -LiteralPath "$taskOut/recovery_shared_20261106.json" -Raw | ConvertFrom-Json
if ($taskRecovery.status -ne 'prepared' -or (Test-Path "reports/thermal_v2/$taskSegment")) { throw 'Recovery is not prepared or continuation already exists' }
if ((Get-Content -LiteralPath reports/thermal_v2/round9_unit_rgb_s0/complete.json -Raw | ConvertFrom-Json).completed_steps -ne 30000) { throw 'Completed RGB control is required' }
if (!(Test-Path reports/thermal_v2/round9_unit_rgb_s0/diagnostics/contact_sheet.jpg)) { throw 'RGB diagnostics are missing' }
$taskRuns=@($taskQueue.runs | Where-Object {$_.name -eq $taskName})
if ($taskRuns.Count -ne 1) { throw 'Expected exactly one shared-opacity queue record' }
$taskCurrent=$taskRuns[0]
$taskPrivate=@($taskQueue.runs | Where-Object {$_.name -eq 'round9_unit_private_s0'})
if ($taskPrivate.Count -ne 1 -or $taskPrivate[0].status -ne 'queued') { throw 'Expected the unstarted private-opacity arm' }
$taskExisting=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -eq 'python.exe' -and $_.CommandLine -match 'deployment[/\\]train_canonical_units.py'})
if ($taskExisting.Count) { throw 'A canonical training worker already exists; refusing duplicate launch' }
function Assert-TaskSources {
    foreach ($entry in $taskManifest.source_sha256.PSObject.Properties) {
        $actual=(Get-FileHash -LiteralPath (Join-Path $taskRoot $entry.Name) -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "Frozen training source drift: $($entry.Name)" }
    }
    $bootstrap=(Get-FileHash -LiteralPath deployment/run_canonical_preloaded.py -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($bootstrap -ne $taskQueue.bootstrap_sha256) { throw 'Preload bootstrap has changed' }
    $helper=(Get-FileHash -LiteralPath deployment/recover_round9_shared.py -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($helper -ne $taskRecovery.source_sha256) { throw 'Recovery helper has changed after preparation' }
}
function Assert-GpuMargin {
    $freeMiB=[double]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
    if ($LASTEXITCODE -or $freeMiB -lt 8192) { throw 'Less than 8 GiB GPU memory is free before canonical training' }
    return $freeMiB
}
function Save-TaskQueue {
    $taskQueue | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath "$taskQueuePath.tmp"
    Move-Item -LiteralPath "$taskQueuePath.tmp" -Destination $taskQueuePath -Force
}
function Invoke-TaskPython {
    param([string[]]$Arguments,[string]$Log)
    & $taskPython @Arguments *> $Log
    if ($LASTEXITCODE) { throw "Python task failed ($LASTEXITCODE): $Log" }
}
Assert-TaskSources
$taskFree=Assert-GpuMargin
$taskCommit=(& git rev-parse HEAD).Trim()
if ($LASTEXITCODE) { throw 'Cannot record recovery source commit' }
$taskLock=[System.IO.File]::Open((Join-Path $taskRoot 'reports/thermal_v2/round9_shared_recovery_20261106.lock'),[System.IO.FileMode]::OpenOrCreate,[System.IO.FileAccess]::ReadWrite,[System.IO.FileShare]::None)
$taskQueue.shared_recovery=[ordered]@{started_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;process_id=$PID;
    checkpoint_step=15000;segment=$taskSegment;manifest="$taskOut/recovery_shared_20261106.json";launch_free_vram_mib=$taskFree;
    helper_sha256=$taskRecovery.source_sha256;runner_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant();
    prior_queue_failure_preserved_in="$taskArchive/queue_before.json";strict_uninterrupted_cuda_equivalence_claimed=$false}
$taskQueue.process_id=$PID
try {
    $taskQueue.stage='recovering_shared';$taskQueue.Remove('error');$taskCurrent.status='resuming';Save-TaskQueue
    Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/train_canonical_units.py','--name',$taskSegment,'--mode','shared_opacity','--resume',$taskArchive,'--end','30000') -Log deployment/thermal_v9_shared_resume15000.log
    Invoke-TaskPython -Arguments @('deployment/recover_round9_shared.py','consolidate') -Log deployment/thermal_v9_shared_recovery_consolidate.log
    $taskCurrent.status='trained';$taskCurrent.exit_code=0;$taskCurrent.continuation_segment=$taskSegment
    $taskCurrent.finished_utc=[DateTime]::UtcNow.ToString('o');$taskQueue.stage='shared_diagnostics';Save-TaskQueue
    Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/inspect_canonical_units.py','--run',$taskOut,'--ir-metrics') -Log deployment/thermal_v9_shared_recovered_diagnostics.log
    $taskCurrent.status='complete';Save-TaskQueue
    $taskCurrent=$taskPrivate[0]
    $taskNext='reports/thermal_v2/round9_unit_private_s0'
    if (Test-Path -LiteralPath $taskNext) { throw 'Refusing to overwrite private-opacity output' }
    Assert-TaskSources
    $taskCurrent.launch_free_vram_mib=Assert-GpuMargin
    $taskCurrent.status='running';$taskCurrent.started_utc=[DateTime]::UtcNow.ToString('o');$taskQueue.stage='private_training';Save-TaskQueue
    Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/train_canonical_units.py','--name','round9_unit_private_s0','--mode','private_opacity','--resume','reports/thermal_v2/round9_unit_prefix500_s0','--end','30000') -Log deployment/thermal_v9_private_opacity.log
    if ((Get-Content -LiteralPath "$taskNext/complete.json" -Raw | ConvertFrom-Json).completed_steps -ne 30000) { throw 'Private-opacity final checkpoint did not complete 30k' }
    $taskCurrent.status='trained';$taskCurrent.exit_code=0;$taskCurrent.finished_utc=[DateTime]::UtcNow.ToString('o');$taskQueue.stage='private_diagnostics';Save-TaskQueue
    Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/inspect_canonical_units.py','--run',$taskNext,'--ir-metrics') -Log deployment/thermal_v9_private_opacity_diagnostics.log
    $taskCurrent.status='complete';$taskQueue.stage='summary';Save-TaskQueue
    Invoke-TaskPython -Arguments @('deployment/summarize_thermal_v2.py','--baseline','round9_unit_rgb_s0','--runs','round9_unit_rgb_s0','round9_unit_shared_s0','round9_unit_private_s0','--out','round9_final') -Log deployment/thermal_v9_final_summary.log
    Invoke-TaskPython -Arguments @('deployment/compare_thermal_renders.py','--runs','round5_rgb_s0','round9_unit_rgb_s0','round9_unit_shared_s0','round9_unit_private_s0','--labels','Earlier RGB 4DGS','Unit canonical RGB','Unit shared IR','Unit private IR','--out','round9_comparison') -Log deployment/thermal_v9_final_comparison.log
    Invoke-TaskPython -Arguments @('deployment/plot_thermal_experiments.py','--runs','round9_unit_rgb_s0','round9_unit_shared_s0','round9_unit_private_s0','round5_rgb_s0','--labels','Unit canonical RGB','Unit shared IR','Unit private IR','Earlier RGB 4DGS','--out','round9_curves') -Log deployment/thermal_v9_final_curves.log
    Assert-TaskSources
    $taskQueue.stage='complete';$taskQueue.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
} catch {
    $taskQueue.stage='failed';$taskQueue.error=$_.Exception.Message
    if ($taskCurrent.status -in @('resuming','running')) { $taskCurrent.status='failed' }
    Save-TaskQueue
    throw
} finally {
    $taskLock.Dispose()
}
