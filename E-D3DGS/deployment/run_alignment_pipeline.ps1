param(
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [Parameter(Mandatory=$true)][int]$CurrentTrainingPid
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$env:ED3DGS_CPU_THREADS='4'
$statePath='.runtime/alignment_pipeline_status.json'
function Write-Stage([string]$stage,[string]$detail) {
    @{stage=$stage;detail=$detail;updated=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content $statePath
}
function Invoke-Stage([string]$stage,[string[]]$arguments) {
    Write-Stage $stage ($arguments -join ' ')
    & $PythonExe deployment/run.py @arguments *> "deployment/pipeline-$stage.log"
    if ($LASTEXITCODE -ne 0) { throw "Stage failed: $stage; inspect deployment/pipeline-$stage.log" }
}
try {
    Write-Stage 'waiting_hairdryer_training' 'Fixed 30k unit-aware run is already active.'
    while (!(Test-Path 'output/hairdryer_units30k_s0_v4/runtime.json')) {
        if (!(Get-Process -Id $CurrentTrainingPid -ErrorAction SilentlyContinue)) { throw 'HairDryer training stopped before completion.' }
        Start-Sleep -Seconds 10
    }
    Invoke-Stage 'hairdryer_evaluation' @('deployment/finish_aligned_run.py','--model','output/hairdryer_units30k_s0_v4','--config','arguments/hypernerf/hairdryer_units30k.py','--iteration','30000','--test-count','736')
    if (!(Test-Path 'deployment/chicken_download.json')) { throw 'Verified native dataset missing.' }
    Invoke-Stage 'chicken_dense' @('deployment/prepare_chicken_dense.py')
    Invoke-Stage 'chicken_training' @('train.py','-s','data/hypernerf/vrig-chicken','--configs','arguments/hypernerf/chicken_paper60k.py','--model_path','output/chicken_paper60k_s0','-r','1','--save_iterations','10000','20000','30000','40000','50000','60000','--checkpoint_iterations','10000','20000','30000','40000','50000','60000')
    Invoke-Stage 'chicken_evaluation' @('deployment/finish_aligned_run.py','--model','output/chicken_paper60k_s0','--config','arguments/hypernerf/chicken_paper60k.py','--iteration','60000','--test-count','164')
    Invoke-Stage 'report' @('deployment/report_alignment.py')
    Write-Stage 'publishing' 'Both local experiments complete; publishing measured reports only.'
    if ((git branch --show-current) -ne 'main') { throw 'Local experiments complete, but branch changed; automatic publication skipped.' }
    if ((git remote get-url origin) -ne 'https://github.com/CLEFFFF2341/Thermal4DGS.git') { throw 'Remote changed; automatic publication skipped.' }
    git diff --cached --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Other staged changes exist; automatic publication skipped.' }
    git add deployment/hairdryer_units30k_s0_v4_results.json deployment/chicken_paper60k_s0_results.json deployment/chicken_download.json deployment/chicken_dense_manifest.json deployment/alignment_comparison.json deployment/ALIGNMENT_RESULTS_zh.md
    if ($LASTEXITCODE -ne 0) { throw 'Could not stage measured result files.' }
    git commit -m 'Record aligned 30k DTG baseline and native 60k Chicken results'
    if ($LASTEXITCODE -ne 0) { throw 'Could not commit measured result files.' }
    git push origin main
    if ($LASTEXITCODE -ne 0) { throw 'Local experiments completed; result push failed.' }
    Write-Stage 'completed' 'Both fixed endpoints trained, reloaded, rendered, evaluated and checked for finite parameters.'
} catch {
    Write-Stage 'failed' $_.Exception.Message
    throw
}
