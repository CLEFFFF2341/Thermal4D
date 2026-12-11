$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskPrefix='reports/thermal_v2/round3_prefix500_s0'
$taskName='round11_spatial_feature_ir_s0'
$taskOut="reports/thermal_v2/$taskName"
$taskManifest=Get-Content -Raw reports/thermal_v2/round11_spatial_feature_smoke_s0/protocol.json | ConvertFrom-Json
foreach ($path in @('round11_preflight.json','round11_smoke_audit.json','round11_resume_audit.json','round11_rasterizer_depth_tie_audit.json')) {
    $check=Get-Content -Raw -LiteralPath "reports/thermal_v2/$path" | ConvertFrom-Json
    if (!$check.checks_passed) { throw "Required check did not pass: $path" }
}
foreach ($name in @('round10_feature_rgb_s0','round10_feature_ir_s0')) {
    $complete=Get-Content -Raw -LiteralPath "reports/thermal_v2/$name/complete.json" | ConvertFrom-Json
    if ($complete.completed_steps -ne 30000) { throw "Reference is not complete at 30k: $name" }
    if (!(Test-Path -LiteralPath "reports/thermal_v2/$name/diagnostics/contact_sheet.jpg")) { throw "Reference rendering is missing: $name" }
}
$taskReferenceQueue=Get-Content -Raw reports/thermal_v2/round10_queue.json | ConvertFrom-Json
if ($taskReferenceQueue.stage -ne 'complete' -or !(Test-Path reports/thermal_v2/round10_final.json)) {
    throw 'Finish and inspect the matched round-10 controls before launching this candidate'
}
foreach ($entry in $taskManifest.source_sha256.PSObject.Properties) {
    $actual=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $taskRoot $entry.Name)).Hash.ToLowerInvariant()
    if ($actual -ne $entry.Value) { throw "Source changed after verification: $($entry.Name)" }
}
if ((Test-Path -LiteralPath $taskOut) -or (Test-Path reports/thermal_v2/round11_queue.json)) {
    throw 'Round 11 output or queue already exists; inspect before any recovery'
}
$capacity=Get-Content -Raw reports/thermal_v2/round10_capacity_probe/result.json | ConvertFrom-Json
$preflight=Get-Content -Raw reports/thermal_v2/round11_preflight.json | ConvertFrom-Json
$freeMiB=[double]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
if ($LASTEXITCODE -or $freeMiB -lt ($capacity.peak_allocated_gib*1024+$preflight.observation_buffer_bytes/1MB+4096)) {
    throw 'Insufficient global GPU memory margin for the inherited model plus frozen observation buffers'
}
$taskCommit=(& git rev-parse HEAD).Trim()
if ($LASTEXITCODE) { throw 'Cannot record source commit' }
$taskQueue=[ordered]@{created_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;
    process_id=$PID;stage='prepared';name=$taskName;mode='feature_ir';prefix=$taskPrefix;
    source_sha256=$taskManifest.source_sha256;launch_free_vram_mib=$freeMiB;
    reference_runs=@('round10_feature_rgb_s0','round10_feature_ir_s0');
    observation_artifact_sha256=$preflight.observation_artifact_sha256;
    concurrent_timing_is_not_speed_benchmark=$true;strict_bitwise_resume_not_claimed=$true}
function Save-TaskQueue {
    ConvertTo-Json -InputObject $taskQueue -Depth 8 | Set-Content -LiteralPath reports/thermal_v2/round11_queue.json.tmp
    Move-Item -LiteralPath reports/thermal_v2/round11_queue.json.tmp -Destination reports/thermal_v2/round11_queue.json -Force
}
try {
    $taskQueue.stage='training';Save-TaskQueue
    & $taskPython -u -X faulthandler deployment/train_spatial_shared_features.py --name $taskName --resume $taskPrefix --end 30000 *> deployment/thermal_v11_spatial_feature_ir.log
    $taskQueue.training_exit_code=$LASTEXITCODE
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$taskOut/complete.json")) { throw 'Round 11 training failed; retain and inspect checkpoint' }
    $taskQueue.stage='diagnostics';Save-TaskQueue
    & $taskPython -u -X faulthandler deployment/inspect_shared_features.py --run $taskOut *> deployment/thermal_v11_spatial_feature_ir_diagnostics.log
    if ($LASTEXITCODE) { throw 'Round 11 render inspection failed' }
    & $taskPython -u -X faulthandler deployment/evaluate_thermal_observation.py --runs $taskOut *> deployment/thermal_v11_spatial_feature_ir_observation.log
    if ($LASTEXITCODE) { throw 'Round 11 IR observation evaluation failed' }
    & $taskPython deployment/summarize_thermal_v2.py --baseline round10_feature_rgb_s0 --runs round10_feature_rgb_s0 round10_feature_ir_s0 $taskName --out round11_final
    if ($LASTEXITCODE) { throw 'Round 11 matched summary failed' }
    & $taskPython deployment/summarize_thermal_v2.py --baseline round5_rgb_s0 --runs round5_rgb_s0 round6_local_hermite_s0 round10_feature_rgb_s0 round10_feature_ir_s0 $taskName --out round11_anchor_comparison
    if ($LASTEXITCODE) { throw 'Round 11 anchor summary failed' }
    & $taskPython deployment/compare_thermal_renders.py --runs round5_rgb_s0 round10_feature_rgb_s0 round10_feature_ir_s0 $taskName --labels 'Original RGB' 'Shared-feature RGB' 'Affine IR' 'Spatial IR' --out round11_comparison
    if ($LASTEXITCODE) { throw 'Round 11 render comparison failed' }
    & $taskPython deployment/plot_thermal_experiments.py --runs round10_feature_rgb_s0 round10_feature_ir_s0 $taskName round5_rgb_s0 --labels 'Shared-feature RGB' 'Affine IR' 'Spatial IR' 'Original RGB' --out round11_curves
    if ($LASTEXITCODE) { throw 'Round 11 curve comparison failed' }
    $taskQueue.stage='complete';$taskQueue.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
} catch {
    $taskQueue.stage='failed';$taskQueue.error=$_.Exception.Message;Save-TaskQueue
    throw
}
