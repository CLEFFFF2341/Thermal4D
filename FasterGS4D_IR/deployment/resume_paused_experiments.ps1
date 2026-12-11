param([Parameter(Mandatory=$true)][ValidateSet(9,10)][int]$Round)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskQueuePath="reports/thermal_v2/round${Round}_queue.json"
$taskQueue=Get-Content -Raw $taskQueuePath | ConvertFrom-Json -AsHashtable
$taskName=if ($Round -eq 9) {'round9_unit_rgb_s0'} else {'round10_feature_ir_s0'}
$taskSegment=if ($Round -eq 9) {'round9_unit_rgb_resume25000_s0'} else {'round10_feature_ir_resume25000_s0'}
$taskOut="reports/thermal_v2/$taskName"
$taskArchive="$taskOut/recovery_before_20261106"
$taskManifest=Get-Content -Raw "$taskArchive/protocol.json" | ConvertFrom-Json
$taskRecovery=Get-Content -Raw "$taskOut/recovery_20261106.json" | ConvertFrom-Json
if ($taskRecovery.status -ne 'prepared' -or (Test-Path "reports/thermal_v2/$taskSegment")) { throw 'Recovery is not prepared or continuation output already exists' }
$taskExisting=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match [regex]::Escape($taskName) })
if ($taskExisting.Count) { throw 'An existing worker refers to the original run; inspect before starting another worker' }
function Assert-TaskSources {
    foreach ($entry in $taskManifest.source_sha256.PSObject.Properties) {
        $actual=(Get-FileHash -LiteralPath (Join-Path $taskRoot $entry.Name) -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "Frozen training source drift: $($entry.Name)" }
    }
}
function Save-TaskQueue {
    $taskQueue | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath "$taskQueuePath.tmp"
    Move-Item -LiteralPath "$taskQueuePath.tmp" -Destination $taskQueuePath -Force
}
function Invoke-TaskPython {
    param([string[]]$Arguments,[string]$Log)
    & $taskPython @Arguments *> $Log
    if ($LASTEXITCODE) { throw "Python task failed ($LASTEXITCODE): $Log" }
}
Assert-TaskSources
$taskCommit=(& git rev-parse HEAD).Trim()
if ($LASTEXITCODE) { throw 'Cannot record recovery source commit' }
$taskQueue.recovery=[ordered]@{started_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;
    process_id=$PID;checkpoint_step=25000;segment=$taskSegment;manifest="$taskOut/recovery_20261106.json";
    reason='Previously suspended processes no longer exist; user authorized continuation.'}
$taskQueue.process_id=$PID
$taskCurrent=@($taskQueue.runs | Where-Object {$_.name -eq $taskName})[0]
try {
    $taskQueue.stage='recovering';$taskCurrent.status='resuming';Save-TaskQueue
    if ($Round -eq 9) {
        Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/train_canonical_units.py','--name',$taskSegment,'--mode','rgb','--resume',$taskArchive,'--end','30000') -Log deployment/thermal_v9_rgb_resume25000.log
    } else {
        Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/train_shared_features.py','--name',$taskSegment,'--mode','feature_ir','--resume',$taskArchive,'--end','30000') -Log deployment/thermal_v10_feature_ir_resume25000.log
    }
    Invoke-TaskPython -Arguments @('deployment/recover_paused_experiment.py','consolidate','--round',"$Round") -Log "deployment/thermal_v${Round}_recovery_consolidate.log"
    $taskCurrent.status='trained';$taskCurrent.continuation_segment=$taskSegment
    $taskCurrent.finished_utc=[DateTime]::UtcNow.ToString('o');$taskCurrent.exit_code=0
    $taskQueue.stage='diagnostics';Save-TaskQueue
    if ($Round -eq 9) {
        Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/inspect_canonical_units.py','--run',$taskOut,'--ir-metrics') -Log deployment/thermal_v9_rgb_recovered_diagnostics.log
        $taskCurrent.status='complete';Save-TaskQueue
        foreach ($taskRun in @($taskQueue.runs | Where-Object {$_.status -eq 'queued'})) {
            Assert-TaskSources
            $taskNext="reports/thermal_v2/$($taskRun.name)"
            if (Test-Path -LiteralPath $taskNext) { throw "Refusing to overwrite queued run: $taskNext" }
            $taskRun.status='running';$taskRun.started_utc=[DateTime]::UtcNow.ToString('o')
            $taskQueue.stage='running';Save-TaskQueue
            Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/train_canonical_units.py','--name',$taskRun.name,'--mode',$taskRun.mode,'--resume','reports/thermal_v2/round9_unit_prefix500_s0','--end','30000') -Log "deployment/thermal_v9_$($taskRun.mode).log"
            $taskRun.status='trained';$taskRun.exit_code=0;$taskRun.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
            Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/run_canonical_preloaded.py','deployment/inspect_canonical_units.py','--run',$taskNext,'--ir-metrics') -Log "deployment/thermal_v9_$($taskRun.mode)_diagnostics.log"
            $taskRun.status='complete';Save-TaskQueue
        }
        Invoke-TaskPython -Arguments @('deployment/summarize_thermal_v2.py','--baseline','round9_unit_rgb_s0','--runs','round9_unit_rgb_s0','round9_unit_shared_s0','round9_unit_private_s0','--out','round9_final') -Log deployment/thermal_v9_recovered_summary.log
        Invoke-TaskPython -Arguments @('deployment/compare_thermal_renders.py','--runs','round5_rgb_s0','round9_unit_rgb_s0','round9_unit_shared_s0','round9_unit_private_s0','--labels','Earlier RGB 4DGS','Unit canonical RGB','Unit shared IR','Unit private IR','--out','round9_comparison') -Log deployment/thermal_v9_recovered_comparison.log
        Invoke-TaskPython -Arguments @('deployment/plot_thermal_experiments.py','--runs','round9_unit_rgb_s0','round9_unit_shared_s0','round9_unit_private_s0','round5_rgb_s0','--labels','Unit canonical RGB','Unit shared IR','Unit private IR','Earlier RGB 4DGS','--out','round9_curves') -Log deployment/thermal_v9_recovered_curves.log
    } else {
        Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/inspect_shared_features.py','--run',$taskOut) -Log deployment/thermal_v10_feature_ir_recovered_diagnostics.log
        Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/evaluate_thermal_observation.py','--runs',$taskOut) -Log deployment/thermal_v10_ir_recovered_observation.log
        $taskCurrent.status='complete';Save-TaskQueue
        Invoke-TaskPython -Arguments @('deployment/summarize_thermal_v2.py','--baseline','round10_feature_rgb_s0','--runs','round10_feature_rgb_s0','round10_feature_ir_s0','--out','round10_final') -Log deployment/thermal_v10_recovered_summary.log
        Invoke-TaskPython -Arguments @('deployment/summarize_thermal_v2.py','--baseline','round5_rgb_s0','--runs','round5_rgb_s0','round6_local_hermite_s0','round10_feature_rgb_s0','round10_feature_ir_s0','--out','round10_anchor_comparison') -Log deployment/thermal_v10_recovered_anchor.log
        Invoke-TaskPython -Arguments @('deployment/compare_thermal_renders.py','--runs','round5_rgb_s0','round6_local_hermite_s0','round10_feature_rgb_s0','round10_feature_ir_s0','--labels','Original RGB','Local Hermite IR','Shared-feature RGB','Shared-feature IR','--out','round10_comparison') -Log deployment/thermal_v10_recovered_comparison.log
        Invoke-TaskPython -Arguments @('deployment/plot_thermal_experiments.py','--runs','round10_feature_rgb_s0','round10_feature_ir_s0','round5_rgb_s0','round6_local_hermite_s0','--labels','Shared-feature RGB','Shared-feature IR','Original RGB','Local Hermite IR','--out','round10_curves') -Log deployment/thermal_v10_recovered_curves.log
    }
    $taskQueue.stage='complete';$taskQueue.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
} catch {
    $taskQueue.stage='failed';$taskQueue.error=$_.Exception.Message;Save-TaskQueue
    throw
}
