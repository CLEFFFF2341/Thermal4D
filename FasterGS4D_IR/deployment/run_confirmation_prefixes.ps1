$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskQueuePath='reports/thermal_v2/confirmation_prefix_queue.json'
if (Test-Path -LiteralPath $taskQueuePath) { throw 'Existing prefix queue: inspect before recovery' }
$taskRuns=@(
    [ordered]@{name='confirmation_prefix500_s1';seed=1;status='queued'},
    [ordered]@{name='confirmation_prefix500_s2';seed=2;status='queued'}
)
foreach ($taskRun in $taskRuns) {
    if (Test-Path -LiteralPath "reports/thermal_v2/$($taskRun.name)") { throw 'Refusing to overwrite an independent prefix' }
}
$taskSources=@('deployment/train_thermal_v2.py','deployment/run_confirmation_prefixes.ps1',
    'deployment/audit_confirmation_prefixes.py','reports/thermal_v2/shared_feature_confirmation_design.md',
    'src/Framework.py','configs/fastergs4d_hairdryer_dark.yaml','reports/thermal_v2/validation_regions.json')
$taskSources+=@(& rg --files src/Methods/FasterGS4D src/Methods/Base src/Datasets src/Cameras src/Optim -g '*.py')
if ($LASTEXITCODE) { throw 'Could not enumerate training source files' }
$taskHashes=[ordered]@{}
foreach ($taskSource in ($taskSources | Sort-Object -Unique)) {
    $taskHashes[$taskSource]=(Get-FileHash -LiteralPath $taskSource -Algorithm SHA256).Hash.ToLowerInvariant()
}
$taskCommit=(& git rev-parse HEAD).Trim()
if ($LASTEXITCODE) { throw 'Could not record source commit' }
$taskQueue=[ordered]@{created_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;
    process_id=$PID;stage='prepared';runs=$taskRuns;source_sha256=$taskHashes;
    selected_candidate=$null;candidate_confirmation_training_started=$false;
    stage_scope='Prepare independent 500-step RGB prefixes only. Candidate is selected after full development results.';
    concurrent_timing_is_not_speed_benchmark=$true}
function Save-TaskQueue {
    ConvertTo-Json -InputObject $taskQueue -Depth 8 | Set-Content -LiteralPath "$taskQueuePath.tmp"
    Move-Item -LiteralPath "$taskQueuePath.tmp" -Destination $taskQueuePath -Force
}
function Assert-TaskSources {
    foreach ($taskEntry in $taskHashes.GetEnumerator()) {
        $taskActual=(Get-FileHash -LiteralPath $taskEntry.Key -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($taskActual -ne $taskEntry.Value) { throw "Source changed during prefix preparation: $($taskEntry.Key)" }
    }
}
try {
    $taskQueue.stage='running'; Save-TaskQueue
    foreach ($taskRun in $taskRuns) {
        Assert-TaskSources
        $taskFree=[double]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1)
        if ($LASTEXITCODE -or $taskFree -lt 3072) { throw 'Insufficient current global memory for a small prefix plus margin' }
        $taskRun.launch_free_vram_mib=$taskFree
        $taskRun.status='running';$taskRun.started_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
        & $taskPython -u -X faulthandler deployment/train_thermal_v2.py --name $taskRun.name --seed $taskRun.seed --mode rgb --end 500 --hard-budget *> "deployment/$($taskRun.name).log"
        $taskRun.exit_code=$LASTEXITCODE;$taskRun.finished_utc=[DateTime]::UtcNow.ToString('o')
        if ($LASTEXITCODE -ne 0) { throw "Independent prefix failed: $($taskRun.name)" }
        $taskComplete=Get-Content -LiteralPath "reports/thermal_v2/$($taskRun.name)/complete.json" -Raw | ConvertFrom-Json
        if ($taskComplete.completed_steps -ne 500) { throw 'Prefix endpoint differs from declared 500 steps' }
        $taskRun.status='complete';Save-TaskQueue
    }
    Assert-TaskSources
    $taskQueue.stage='audit';Save-TaskQueue
    & $taskPython -u -X faulthandler deployment/audit_confirmation_prefixes.py *> deployment/confirmation_prefix_audit.log
    $taskQueue.audit_exit_code=$LASTEXITCODE
    if ($LASTEXITCODE) { throw 'Prefix audit failed; preserve and inspect artifacts' }
    $taskQueue.stage='complete';$taskQueue.finished_utc=[DateTime]::UtcNow.ToString('o');Save-TaskQueue
} catch {
    $taskQueue.stage='failed';$taskQueue.error=$_.Exception.Message;Save-TaskQueue
    throw
}
