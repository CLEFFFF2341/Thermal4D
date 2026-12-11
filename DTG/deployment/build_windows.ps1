param([Parameter(Mandatory=$true)][string]$PythonExe)
$ErrorActionPreference='Stop'
$PythonExe=(Get-Item -LiteralPath $PythonExe).FullName
$pythonRoot=Split-Path -Parent $PythonExe
$taskRoot=Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $taskRoot
New-Item -ItemType Directory -Force .runtime/tmp,.runtime/wheels,.runtime/packages | Out-Null
$env:TEMP=Join-Path $taskRoot '.runtime/tmp'
$env:TMP=$env:TEMP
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
$env:PATH="$env:CUDA_PATH\bin;$pythonRoot;$pythonRoot\Library\bin;$pythonRoot\Scripts;$env:PATH"
$env:INCLUDE="$pythonRoot\Library\include;$pythonRoot\Library\include\torch\csrc\api\include;$env:INCLUDE"
$env:LIB="$pythonRoot\Library\lib;$env:LIB"

foreach ($extension in @('standard-gaussian-rasterization','simple-knn')) {
 & $PythonExe -m pip wheel "./submodules/$extension" --no-build-isolation --no-deps --wheel-dir .runtime/wheels *> "deployment/build-$extension.log"
 if ($LASTEXITCODE -ne 0) { Get-Content "deployment/build-$extension.log" -Tail 25; throw "Build failed: $extension" }
}
Get-ChildItem .runtime/wheels/*.whl | ForEach-Object {
 & $PythonExe -m pip install --no-deps --upgrade --target .runtime/packages $_.FullName
 if ($LASTEXITCODE -ne 0) { throw 'Install failed' }
}
