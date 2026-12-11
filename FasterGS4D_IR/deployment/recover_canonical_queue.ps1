$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskChecks=Get-Content -Raw reports/thermal_v2/canonical_preload_verification.json | ConvertFrom-Json
if (!$taskChecks.checks_passed) { throw 'Preload continuation checks are not complete' }
$taskManifest=Get-Content -Raw reports/thermal_v2/round8_canonical_rgb_s0/protocol.json | ConvertFrom-Json
function Assert-RecoverySources {
    foreach ($entry in $taskManifest.source_sha256.PSObject.Properties) {
        $actual=(Get-FileHash -LiteralPath (Join-Path $taskRoot $entry.Name) -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "Round 8 training source drift: $($entry.Name)" }
    }
}
Assert-RecoverySources
$taskRecords=@(Get-Content -Raw reports/thermal_v2/round8_queue.json | ConvertFrom-Json -AsHashtable)
if ($taskRecords.Count -ne 2) { throw 'Expected exactly the two completed round-8 training arms' }
foreach ($record in $taskRecords) {
    $complete=Get-Content -Raw "reports/thermal_v2/$($record.name)/complete.json" | ConvertFrom-Json
    if ($complete.completed_steps -ne 30000) { throw "Incomplete training checkpoint: $($record.name)" }
    if (!(Test-Path "reports/thermal_v2/$($record.name)/diagnostics/contact_sheet.jpg")) { throw "Missing recovered visualization: $($record.name)" }
}
if (!(Test-Path reports/thermal_v2/round8_canonical_shared_s0/observation_metrics.json)) { throw 'Shared IR diagnostics missing' }
$taskOld9=Get-Content -Raw reports/thermal_v2/round9_queue.json | ConvertFrom-Json
if (@($taskOld9.runs | Where-Object {$_.status -ne 'queued'}).Count) { throw 'Round 9 has already started; inspect before recovering' }
foreach ($name in @('round8_canonical_private_s0','round9_unit_rgb_s0','round9_unit_shared_s0','round9_unit_private_s0')) {
    if (Test-Path "reports/thermal_v2/$name") { throw "Refusing to overwrite existing run: $name" }
}
foreach ($round in @(8,9)) {
    $snapshot="reports/thermal_v2/round${round}_queue_before_import_recovery.json"
    if (Test-Path $snapshot) { throw "Recovery history already exists: $snapshot" }
    Copy-Item -LiteralPath "reports/thermal_v2/round${round}_queue.json" -Destination $snapshot
}
$taskWaiting9=Get-Content -Raw reports/thermal_v2/round9_queue.json | ConvertFrom-Json -AsHashtable
$taskWaiting9.stage='awaiting_round8_recovery'
$taskWaiting9.dependency_process_id=$PID
$taskWaiting9.resumed_utc=[DateTime]::UtcNow.ToString('o')
$taskWaiting9.recovery_note='Original waiting runner stopped before any training. This recovery process will invoke round 9 after the remaining round-8 arm and summary.'
$taskWaiting9 | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath reports/thermal_v2/round9_queue.json
$taskCommit=(& git rev-parse HEAD).Trim()
$taskRecovery=[ordered]@{started_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;
    stage='prepared';completed_training_restarted=$false;bootstrap='deployment/run_canonical_preloaded.py';
    bootstrap_sha256=(Get-FileHash deployment/run_canonical_preloaded.py -Algorithm SHA256).Hash.ToLowerInvariant();
    original_queue_process_exit=1;reason='Round 8 shared training completed; its postprocessing import crashed. Original waiting round 9 stopped without starting training.'}
function Save-Recovery {
    $taskRecovery | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath reports/thermal_v2/canonical_queue_recovery.json
    ConvertTo-Json -InputObject $taskRecords -Depth 7 | Set-Content -LiteralPath reports/thermal_v2/round8_queue.json
}
$taskRecord=[ordered]@{name='round8_canonical_private_s0';mode='private_opacity';status='running';
    started_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;training_source_manifest='round8_canonical_rgb_s0/protocol.json';
    bootstrap='cpp_extension_preloaded';exit_code=$null}
$taskRecords+=$taskRecord
try {
    $taskRecovery.stage='round8_private_training';Save-Recovery
    Assert-RecoverySources
    & $taskPython -u -X faulthandler deployment/run_canonical_preloaded.py deployment/train_canonical_thermal.py --name round8_canonical_private_s0 --mode private_opacity --resume reports/thermal_v2/round8_canonical_prefix500_retry_s0 --end 30000 *> deployment/thermal_v8_private_opacity.log
    $taskRecord.exit_code=$LASTEXITCODE;$taskRecord.finished_utc=[DateTime]::UtcNow.ToString('o')
    if ($LASTEXITCODE -ne 0 -or !(Test-Path reports/thermal_v2/round8_canonical_private_s0/complete.json)) {
        $taskRecord.status='failed';Save-Recovery;throw 'Round 8 private training failed; do not restart completed training automatically'
    }
    $taskRecord.status='trained';$taskRecovery.stage='round8_private_diagnostics';Save-Recovery
    & $taskPython -u -X faulthandler deployment/run_canonical_preloaded.py deployment/inspect_canonical_thermal.py --run reports/thermal_v2/round8_canonical_private_s0 --ir-metrics *> deployment/thermal_v8_private_opacity_diagnostics.log
    $taskRecord.diagnostic_exit_code=$LASTEXITCODE
    if ($LASTEXITCODE) { Save-Recovery;throw 'Round 8 private diagnostics failed; trained checkpoint is retained' }
    $taskRecord.status='complete';$taskRecovery.stage='round8_summary';Save-Recovery
    & $taskPython deployment/summarize_thermal_v2.py --baseline round8_canonical_rgb_s0 --runs round8_canonical_rgb_s0 round8_canonical_shared_s0 round8_canonical_private_s0 --out round8_final
    if ($LASTEXITCODE) { throw 'Round 8 summary failed' }
    & $taskPython deployment/compare_thermal_renders.py --runs round5_rgb_s0 round8_canonical_rgb_s0 round8_canonical_shared_s0 round8_canonical_private_s0 --labels 'Earlier RGB 4DGS' 'Canonical RGB' 'Canonical shared IR' 'Canonical private IR' --out round8_comparison
    if ($LASTEXITCODE) { throw 'Round 8 comparison failed' }
    & $taskPython deployment/plot_thermal_experiments.py --runs round8_canonical_rgb_s0 round8_canonical_shared_s0 round8_canonical_private_s0 round5_rgb_s0 --labels 'Canonical RGB' 'Shared IR opacity' 'Private IR opacity' 'Earlier RGB 4DGS' --out round8_curves
    if ($LASTEXITCODE) { throw 'Round 8 curves failed' }
    $taskRecovery.stage='round9';Save-Recovery
    & "$PSScriptRoot/run_canonical_unit_experiments.ps1" -PreloadExtension
    if ($LASTEXITCODE) { throw 'Round 9 runner failed; inspect its checkpoint and queue record' }
    $taskRecovery.stage='complete';$taskRecovery.finished_utc=[DateTime]::UtcNow.ToString('o');Save-Recovery
} catch {
    $taskRecovery.stage='failed';$taskRecovery.error=$_.Exception.Message;Save-Recovery
    throw
}
