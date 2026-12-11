$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskOut='reports/thermal_v2/round10_feature_ir_s0'
$taskComplete=Get-Content -Raw "$taskOut/complete.json" | ConvertFrom-Json
$taskAudit=Get-Content -Raw reports/thermal_v2/round10_recovered_training_audit_20261106.json | ConvertFrom-Json
if ($taskComplete.completed_steps -ne 30000 -or !$taskAudit.checks_passed) { throw 'Final training state is not verified' }
$taskSnapshot='reports/thermal_v2/round10_queue_before_result_review_20261106.json'
if (Test-Path $taskSnapshot) { throw 'Postprocessing recovery already started; inspect its state' }
Copy-Item -LiteralPath reports/thermal_v2/round10_queue.json -Destination $taskSnapshot
$taskQueue=Get-Content -Raw reports/thermal_v2/round10_queue.json | ConvertFrom-Json -AsHashtable
$taskRun=@($taskQueue.runs | Where-Object {$_.name -eq 'round10_feature_ir_s0'})[0]
$taskQueue.previous_recovery_error=$taskQueue.error
$taskQueue.Remove('error')
$taskQueue.postprocessing_review=[ordered]@{started_utc=[DateTime]::UtcNow.ToString('o');process_id=$PID;source_commit=(& git rev-parse HEAD).Trim();strict_render_equality_failure_preserved=$true}
$taskQueue.process_id=$PID
function Save-TaskQueue {
    $taskQueue | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath reports/thermal_v2/round10_queue.json.tmp
    Move-Item -LiteralPath reports/thermal_v2/round10_queue.json.tmp -Destination reports/thermal_v2/round10_queue.json -Force
}
function Invoke-TaskPython {
    param([string[]]$Arguments,[string]$Log)
    & $taskPython @Arguments *> $Log
    if ($LASTEXITCODE) { throw "Postprocessing failed ($LASTEXITCODE): $Log" }
}
try {
    $taskRun.status='trained';$taskRun.exit_code=0;$taskRun.continuation_segment='round10_feature_ir_resume25000_s0'
    $taskQueue.stage='diagnostics';Save-TaskQueue
    Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/inspect_shared_features.py','--run',$taskOut) -Log deployment/thermal_v10_feature_ir_recovered_diagnostics.log
    Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/evaluate_thermal_observation.py','--runs',$taskOut) -Log deployment/thermal_v10_ir_recovered_observation.log
    Invoke-TaskPython -Arguments @('-u','-X','faulthandler','deployment/diagnose_shared_feature_rendering.py','--runs',$taskOut) -Log deployment/thermal_v10_ir_feature_diagnostics.log
    $taskRun.status='complete';$taskRun.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
    Invoke-TaskPython -Arguments @('deployment/summarize_thermal_v2.py','--baseline','round10_feature_rgb_s0','--runs','round10_feature_rgb_s0','round10_feature_ir_s0','--out','round10_final') -Log deployment/thermal_v10_recovered_summary.log
    Invoke-TaskPython -Arguments @('deployment/summarize_thermal_v2.py','--baseline','round5_rgb_s0','--runs','round5_rgb_s0','round6_local_hermite_s0','round10_feature_rgb_s0','round10_feature_ir_s0','--out','round10_anchor_comparison') -Log deployment/thermal_v10_recovered_anchor.log
    Invoke-TaskPython -Arguments @('deployment/compare_thermal_renders.py','--runs','round5_rgb_s0','round6_local_hermite_s0','round10_feature_rgb_s0','round10_feature_ir_s0','--labels','Original RGB','Local Hermite IR','Shared-feature RGB','Shared-feature IR','--out','round10_comparison') -Log deployment/thermal_v10_recovered_comparison.log
    Invoke-TaskPython -Arguments @('deployment/plot_thermal_experiments.py','--runs','round10_feature_rgb_s0','round10_feature_ir_s0','round5_rgb_s0','round6_local_hermite_s0','--labels','Shared-feature RGB','Shared-feature IR','Original RGB','Local Hermite IR','--out','round10_curves') -Log deployment/thermal_v10_recovered_curves.log
    $taskQueue.stage='complete';$taskQueue.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
} catch {
    $taskQueue.stage='failed';$taskQueue.error=$_.Exception.Message;Save-TaskQueue
    throw
}
