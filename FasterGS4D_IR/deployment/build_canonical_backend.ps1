$ErrorActionPreference='Stop'
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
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
$env:MAX_JOBS='4'
$env:CUDA_HOME='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:CUDA_PATH=$env:CUDA_HOME
$env:PATH="$env:CUDA_PATH\bin;$taskRoot\.conda\nerficg;$taskRoot\.conda\nerficg\Library\bin;$taskRoot\.conda\nerficg\Scripts;$env:PATH"
$env:INCLUDE="$taskRoot\.conda\nerficg\Library\include;$taskRoot\.conda\nerficg\Library\include\torch\csrc\api\include;$env:INCLUDE"
$env:LIB="$taskRoot\.conda\nerficg\Library\lib;$env:LIB"
$revision=& git -C resources/GS3D_rasterizer_reference rev-parse HEAD
if ($revision -ne '59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d') { throw 'Unexpected 3DGS rasterizer source revision' }
& .conda/nerficg/python.exe -m pip wheel ./resources/GS3D_rasterizer_reference --no-build-isolation --no-deps --wheel-dir downloads/gs3d_wheels *> deployment/gs3d_rasterizer_build.log
if ($LASTEXITCODE -ne 0) { Get-Content deployment/gs3d_rasterizer_build.log -Tail 35; throw '3DGS wheel build failed' }
$taskWheel=Get-ChildItem downloads/gs3d_wheels -Filter '*.whl' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
& .conda/nerficg/python.exe -m pip install --no-deps --target .conda/gs3d_extra $taskWheel.FullName
if ($LASTEXITCODE -ne 0) { throw 'Isolated 3DGS extension install failed' }
Get-FileHash -LiteralPath $taskWheel.FullName -Algorithm SHA256
