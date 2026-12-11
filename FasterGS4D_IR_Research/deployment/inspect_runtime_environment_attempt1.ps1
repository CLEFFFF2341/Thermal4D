param(
    [string]$Out = 'E:/ThermalGS/FasterGS4D_IR_Research/reports/runtime_fault_environment.json',
    [string]$Prefix = 'E:/ThermalGS/FasterGS4D_IR/.conda/nerficg'
)
# Static files/registry only: never launch Python, import Torch, or load DLLs.
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) { throw 'Refusing to overwrite existing evidence' }
$result = [ordered]@{ collected_at=(Get-Date).ToString('o'); prefix=$Prefix; read_only=$true; python_launched=$false; torch_imported=$false; gpu_used=$false }
$records = @()
foreach ($path in (Get-ChildItem -LiteralPath ($Prefix + '/conda-meta') -Filter '*.json')) {
    if ($path.Name -match '^(python-|pytorch-|libtorch-|numpy-|sympy-|mkl-|vc14_runtime-|vs2015_runtime-)') {
        $item = Get-Content -LiteralPath $path.FullName -Raw | ConvertFrom-Json
        if ($item.name -in @('python','pytorch','libtorch','numpy','sympy','mkl','vc14_runtime','vs2015_runtime')) {
            $records += [ordered]@{name=$item.name; version=$item.version; build=$item.build; channel=$item.channel; subdir=$item.subdir; package_record=$path.FullName; package_record_sha256=(Get-FileHash $path.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
        }
    }
}
$result['conda_packages'] = $records
$result['torch_version_source'] = Get-Content -LiteralPath ($Prefix + '/Lib/site-packages/torch/version.py')
$result['torch_distribution_metadata'] = @(Get-Content -LiteralPath ($Prefix + '/Lib/site-packages/torch-2.8.0.dist-info/METADATA') | Where-Object { $_ -match '^(Name|Version|Requires-Python):' })
$files = @('python.exe','python311.dll','Lib/logging/__init__.py','Lib/logging/__pycache__/__init__.cpython-311.pyc',
    'Lib/site-packages/torch/_ops.py','Lib/site-packages/torch/__pycache__/_ops.cpython-311.pyc',
    'Library/bin/torch_cpu.dll','Library/bin/torch_python.dll')
$result['files'] = @($files | ForEach-Object {
    $path = Join-Path $Prefix $_
    if (Test-Path -LiteralPath $path) {
        $item = Get-Item -LiteralPath $path
        [ordered]@{ relative_path=$_; bytes=$item.Length; last_write_time=$item.LastWriteTime.ToString('o');
            file_version=$item.VersionInfo.FileVersion; product_version=$item.VersionInfo.ProductVersion;
            sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }
    } else { [ordered]@{ relative_path=$_; missing=$true } }
})
$revision = Get-ItemProperty 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name 'Update Revision','Previous Update Revision','Update Status'
$result['cpu_update_registry_raw'] = [ordered]@{}
foreach ($name in @('Update Revision','Previous Update Revision','Update Status')) {
    $value = $revision.$name
    $result.cpu_update_registry_raw[$name] = [ordered]@{ type=$value.GetType().FullName; value=$value }
}
$result['scope'] = 'Current static metadata and current SHA only; no independent trusted distribution comparison, no failure-time memory image, no voltage/XMP/temperature or microcode decoding claim.'
$result['collector_sha256'] = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
$result | ConvertTo-Json -Depth 9 -Compress | Set-Content -LiteralPath $Out -Encoding UTF8
Write-Output ('Saved static environment metadata: ' + $Out)
