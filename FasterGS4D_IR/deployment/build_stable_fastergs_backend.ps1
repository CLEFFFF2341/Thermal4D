$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
if (Test-Path .conda/stable4d_extra) { throw 'Separate backend installation already exists; inspect before rebuilding' }
$taskManifest=Get-Content -Raw reports/thermal_v2/stable_backend_v1/source_manifest.json | ConvertFrom-Json
foreach ($entry in $taskManifest.original_source_sha256.PSObject.Properties) {
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $entry.Name).Hash.ToLowerInvariant() -ne $entry.Value) { throw "Original source changed: $($entry.Name)" }
}
foreach ($entry in $taskManifest.prepared_source_sha256.PSObject.Properties) {
    $taskPath=Join-Path '.cache/StableFasterGS4DCudaBackend' $entry.Name
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $taskPath).Hash.ToLowerInvariant() -ne $entry.Value) { throw "Prepared source changed: $($entry.Name)" }
}
$vsWhere='C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$vsRoot=& $vsWhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vsRoot) { throw 'MSVC v143 was not found' }
$devCmd=Join-Path $vsRoot 'Common7\Tools\VsDevCmd.bat'
$taskDevCommand='call "'+$devCmd+'" -arch=x64 -host_arch=x64 >nul && set'
cmd.exe /d /c $taskDevCommand | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1],$matches[2],'Process') }
}
$env:DISTUTILS_USE_SDK='1'
$env:TORCH_CUDA_ARCH_LIST='8.9'
$env:MAX_JOBS='2'
$env:PIP_DISABLE_PIP_VERSION_CHECK='1'
$env:PYTHONIOENCODING='utf-8'
$env:CUDA_HOME='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:CUDA_PATH=$env:CUDA_HOME
$env:PATH="$env:CUDA_PATH\bin;$taskRoot\.conda\nerficg;$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg\Scripts;$env:PATH"
$env:INCLUDE="$taskRoot\.conda\nerficg\Library\include;$taskRoot\.conda\nerficg\Library\include\torch\csrc\api\include;$env:INCLUDE"
$env:LIB="$taskRoot\.conda\nerficg\Library\lib;$env:LIB"
& .conda/nerficg/python.exe -m pip wheel ./.cache/StableFasterGS4DCudaBackend --no-build-isolation --no-deps --wheel-dir downloads/stable4d_wheels *> deployment/stable4d_backend_build.log
if ($LASTEXITCODE) { Get-Content deployment/stable4d_backend_build.log -Tail 40; throw 'Isolated stable backend build failed' }
$taskWheels=@(Get-ChildItem downloads/stable4d_wheels -Filter '*.whl')
if ($taskWheels.Count -ne 1) { throw 'Expected exactly one isolated wheel' }
$taskWheel=$taskWheels[0]
& .conda/nerficg/python.exe -m pip install --no-deps --target .conda/stable4d_extra $taskWheel.FullName
if ($LASTEXITCODE) { throw 'Isolated backend install failed' }
$taskNative=@(Get-ChildItem .conda/stable4d_extra -Recurse -Filter '*.pyd')
if ($taskNative.Count -ne 1) { throw 'Expected one installed native module' }
$taskRecord=[ordered]@{built_utc=[DateTime]::UtcNow.ToString('o');wheel=$taskWheel.FullName;
    wheel_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $taskWheel.FullName).Hash.ToLowerInvariant();
    native_module=$taskNative[0].FullName;
    native_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $taskNative[0].FullName).Hash.ToLowerInvariant();
    isolated_install_target='.conda/stable4d_extra';cuda_arch='8.9';existing_installation_replaced=$false;
    reconstruction_training_started=$false}
ConvertTo-Json -InputObject $taskRecord -Depth 5 | Set-Content -LiteralPath reports/thermal_v2/stable_backend_v1/build.json
Get-Content -LiteralPath reports/thermal_v2/stable_backend_v1/build.json
