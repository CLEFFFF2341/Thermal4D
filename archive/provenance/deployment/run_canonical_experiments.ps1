$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
$env:PATH="$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg;$env:PATH"
$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME="$taskRoot\.cache\torch"
$taskPython=Join-Path $taskRoot '.conda\nerficg\python.exe'
$taskCommit=(& git rev-parse HEAD).Trim()
$taskRuns=@(
    @{name='round8_canonical_rgb_s0';mode='rgb'},
    @{name='round8_canonical_shared_s0';mode='shared_opacity'},
    @{name='round8_canonical_private_s0';mode='private_opacity'}
)
$taskRecords=[System.Collections.Generic.List[object]]::new()
foreach ($taskRun in $taskRuns) {
    $taskOut="reports/thermal_v2/$($taskRun.name)"
    if (Test-Path -LiteralPath $taskOut) { throw "Refusing to overwrite experiment: $taskOut" }
    $taskRecord=[ordered]@{name=$taskRun.name;mode=$taskRun.mode;status='running';started_utc=[DateTime]::UtcNow.ToString('o');source_commit=$taskCommit;exit_code=$null}
    $taskRecords.Add($taskRecord)
    ConvertTo-Json -InputObject $taskRecords.ToArray() -Depth 5 | Set-Content -LiteralPath reports/thermal_v2/round8_queue.json
    & $taskPython -u deployment/train_canonical_thermal.py --name $taskRun.name --mode $taskRun.mode --resume reports/thermal_v2/round8_canonical_prefix500_retry_s0 --end 30000 *> "deployment/thermal_v8_$($taskRun.mode).log"
    $taskRecord.exit_code=$LASTEXITCODE
    $taskRecord.finished_utc=[DateTime]::UtcNow.ToString('o')
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$taskOut/complete.json")) {
        $taskRecord.status='failed'
        ConvertTo-Json -InputObject $taskRecords.ToArray() -Depth 5 | Set-Content -LiteralPath reports/thermal_v2/round8_queue.json
        throw "Training failed: $($taskRun.name), exit $($taskRecord.exit_code)"
    }
    $taskRecord.status='complete'
    ConvertTo-Json -InputObject $taskRecords.ToArray() -Depth 5 | Set-Content -LiteralPath reports/thermal_v2/round8_queue.json
    & $taskPython deployment/inspect_canonical_thermal.py --run $taskOut --ir-metrics *> "deployment/thermal_v8_$($taskRun.mode)_diagnostics.log"
    if ($LASTEXITCODE) { throw "Diagnostics failed: $($taskRun.name)" }
    Get-Content -LiteralPath "deployment/thermal_v8_$($taskRun.mode).log" -Tail 3
}
& $taskPython deployment/summarize_thermal_v2.py --baseline round8_canonical_rgb_s0 --runs round8_canonical_rgb_s0 round8_canonical_shared_s0 round8_canonical_private_s0 --out round8_final
if ($LASTEXITCODE) { throw 'Round8 summary failed' }
& $taskPython deployment/compare_thermal_renders.py --runs round5_rgb_s0 round8_canonical_rgb_s0 round8_canonical_shared_s0 round8_canonical_private_s0 --labels 'Earlier RGB 4DGS' 'Canonical RGB' 'Canonical shared IR' 'Canonical private IR' --out round8_comparison
if ($LASTEXITCODE) { throw 'Round8 comparison failed' }
& $taskPython deployment/plot_thermal_experiments.py --runs round8_canonical_rgb_s0 round8_canonical_shared_s0 round8_canonical_private_s0 round5_rgb_s0 --labels 'Canonical RGB' 'Shared IR opacity' 'Private IR opacity' 'Earlier RGB 4DGS' --out round8_curves
if ($LASTEXITCODE) { throw 'Round8 curves failed' }
