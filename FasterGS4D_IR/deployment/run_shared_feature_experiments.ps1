$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskPrefix='reports/thermal_v2/round3_prefix500_s0'
$taskManifest=Get-Content -Raw reports/thermal_v2/round10_feature_ir_verify1200_s0/protocol.json | ConvertFrom-Json
foreach ($path in @('round10_implementation_audit.json','round10_resume_audit.json','round10_capacity_probe/result.json')) {
    $check=Get-Content -Raw -LiteralPath "reports/thermal_v2/$path" | ConvertFrom-Json
    if (!$check.checks_passed) { throw "Required check did not pass: $path" }
}
function Assert-TaskSources {
    foreach ($entry in $taskManifest.source_sha256.PSObject.Properties) {
        $actual=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $taskRoot $entry.Name)).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "Source changed after verification: $($entry.Name)" }
    }
}
Assert-TaskSources
if (Test-Path reports/thermal_v2/round10_queue.json) { throw 'Round 10 queue already exists; inspect its state before recovery' }
$taskCommit=(& git rev-parse HEAD).Trim()
if ($LASTEXITCODE) { throw 'Cannot record source commit' }
$taskRuns=@(
    [ordered]@{name='round10_feature_rgb_s0';mode='feature_rgb';status='queued'},
    [ordered]@{name='round10_feature_ir_s0';mode='feature_ir';status='queued'}
)
$taskQueue=[ordered]@{created_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;
    process_id=$PID;stage='prepared';runs=$taskRuns;prefix=$taskPrefix;
    source_sha256=$taskManifest.source_sha256;concurrent_timing_is_not_speed_benchmark=$true}
function Save-TaskQueue {
    ConvertTo-Json -InputObject $taskQueue -Depth 8 | Set-Content -LiteralPath reports/thermal_v2/round10_queue.json.tmp
    Move-Item -LiteralPath reports/thermal_v2/round10_queue.json.tmp -Destination reports/thermal_v2/round10_queue.json -Force
}
try {
    $taskQueue.stage='running';Save-TaskQueue
    foreach ($taskRun in $taskRuns) {
        Assert-TaskSources
        $taskOut="reports/thermal_v2/$($taskRun.name)"
        if (Test-Path -LiteralPath $taskOut) { throw "Refusing to overwrite experiment: $taskOut" }
        $capacity=Get-Content -Raw reports/thermal_v2/round10_capacity_probe/result.json | ConvertFrom-Json
        $freeMiB=[double]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
        if ($LASTEXITCODE -or $freeMiB -lt ($capacity.peak_allocated_gib*1024+4096)) { throw 'Insufficient current global GPU memory margin' }
        $taskRun.launch_free_vram_mib=$freeMiB
        $taskRun.status='running';$taskRun.started_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
        & $taskPython -u -X faulthandler deployment/train_shared_features.py --name $taskRun.name --mode $taskRun.mode --resume $taskPrefix --end 30000 *> "deployment/thermal_v10_$($taskRun.mode).log"
        $taskRun.exit_code=$LASTEXITCODE;$taskRun.finished_utc=[DateTime]::UtcNow.ToString('o')
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$taskOut/complete.json")) {
            $taskRun.status='failed';Save-TaskQueue
            throw "Training failed: $($taskRun.name), exit $($taskRun.exit_code)"
        }
        $taskRun.status='trained';Save-TaskQueue
        & $taskPython -u -X faulthandler deployment/inspect_shared_features.py --run $taskOut *> "deployment/thermal_v10_$($taskRun.mode)_diagnostics.log"
        if ($LASTEXITCODE) { throw "Diagnostics failed: $($taskRun.name)" }
        if ($taskRun.mode -eq 'feature_ir') {
            & $taskPython -u -X faulthandler deployment/evaluate_thermal_observation.py --runs $taskOut *> deployment/thermal_v10_ir_observation.log
            if ($LASTEXITCODE) { throw 'IR observation evaluation failed' }
        }
        $taskRun.status='complete';Save-TaskQueue
        Get-Content -LiteralPath "deployment/thermal_v10_$($taskRun.mode).log" -Tail 3
    }
    & $taskPython deployment/summarize_thermal_v2.py --baseline round10_feature_rgb_s0 --runs round10_feature_rgb_s0 round10_feature_ir_s0 --out round10_final
    if ($LASTEXITCODE) { throw 'Matched-control summary failed' }
    & $taskPython deployment/summarize_thermal_v2.py --baseline round5_rgb_s0 --runs round5_rgb_s0 round6_local_hermite_s0 round10_feature_rgb_s0 round10_feature_ir_s0 --out round10_anchor_comparison
    if ($LASTEXITCODE) { throw 'Strong-anchor summary failed' }
    & $taskPython deployment/compare_thermal_renders.py --runs round5_rgb_s0 round6_local_hermite_s0 round10_feature_rgb_s0 round10_feature_ir_s0 --labels 'Original RGB' 'Local Hermite IR' 'Shared-feature RGB' 'Shared-feature IR' --out round10_comparison
    if ($LASTEXITCODE) { throw 'Render comparison failed' }
    & $taskPython deployment/plot_thermal_experiments.py --runs round10_feature_rgb_s0 round10_feature_ir_s0 round5_rgb_s0 round6_local_hermite_s0 --labels 'Shared-feature RGB' 'Shared-feature IR' 'Original RGB' 'Local Hermite IR' --out round10_curves
    if ($LASTEXITCODE) { throw 'Curve comparison failed' }
    $taskQueue.stage='complete';$taskQueue.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
} catch {
    $taskQueue.stage='failed';$taskQueue.error=$_.Exception.Message;Save-TaskQueue
    throw
}
