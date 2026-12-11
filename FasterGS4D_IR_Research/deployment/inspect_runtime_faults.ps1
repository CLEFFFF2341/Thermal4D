param(
    [string]$Out = 'E:/ThermalGS/FasterGS4D_IR_Research/reports/runtime_fault_system_events.json',
    [int]$Days = 7
)
# Read-only metadata/event collection. Does not import Python/Torch, exercise
# hardware, change configuration, clear caches, or inspect experiment metrics.
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) { throw 'Refusing to overwrite an existing evidence file' }
$started = Get-Date
$script:record = [ordered]@{
    schema = 1
    collected_at = $started.ToString('o')
    powershell = $PSVersionTable.PSVersion.ToString()
    lookback_days = $Days
    read_only = $true
    gpu_used = $false
    queries = [ordered]@{}
}
function Save-Evidence {
    $script:record | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $Out -Encoding UTF8
}
function Collect([string]$Name, [scriptblock]$Read) {
    try {
        $value = @(& $Read)
        $script:record.queries[$Name] = [ordered]@{ status = 'ok'; count = $value.Count; value = $value }
    } catch {
        $script:record.queries[$Name] = [ordered]@{ status = 'query_error'; error = $_.Exception.Message; error_id = $_.FullyQualifiedErrorId }
    }
    Save-Evidence
}
function Compact-Event($Event) {
    $xml = [xml]$Event.ToXml()
    $data = @()
    foreach ($item in $xml.Event.EventData.Data) {
        $value = [string]$item.'#text'
        if (-not $value) { $value = [string]$item.InnerText }
        $length = $value.Length
        if ($length -gt 4096) { $value = $value.Substring(0, 4096) }
        $data += [ordered]@{ name = [string]$item.Name; value = $value; original_chars = $length; truncated = ($length -gt 4096) }
    }
    $message = [string]$Event.Message
    $length = $message.Length
    if ($length -gt 2200) { $message = $message.Substring(0, 2200) }
    [ordered]@{ time = $Event.TimeCreated.ToString('o'); record_id = $Event.RecordId; provider = $Event.ProviderName
        event_id = $Event.Id; level = $Event.LevelDisplayName; data = $data; message = $message
        message_original_chars = $length; message_truncated = ($length -gt 2200) }
}
Save-Evidence
Collect 'cpu_registry' {
    Get-ItemProperty 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString,Identifier |
        Select-Object ProcessorNameString,Identifier
}
Collect 'bios_board_registry' {
    Get-ItemProperty 'HKLM:/HARDWARE/DESCRIPTION/System/BIOS' |
        Select-Object BaseBoardManufacturer,BaseBoardProduct,BIOSVendor,BIOSVersion,BIOSReleaseDate,SystemManufacturer,SystemProductName
}
Collect 'os_registry' {
    Get-ItemProperty 'HKLM:/SOFTWARE/Microsoft/Windows NT/CurrentVersion' |
        Select-Object ProductName,DisplayVersion,CurrentBuild,UBR,BuildLabEx,InstallationType
}
Collect 'physical_memory_cim' {
    Get-CimInstance Win32_PhysicalMemory | Select-Object BankLabel,DeviceLocator,Manufacturer,PartNumber,Capacity,Speed,ConfiguredClockSpeed,DataWidth,TotalWidth,SMBIOSMemoryType
}
Collect 'os_cim' {
    Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,OSArchitecture,LastBootUpTime,TotalVisibleMemorySize,FreePhysicalMemory
}
Collect 'processor_cim' {
    Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,CurrentClockSpeed,Status
}
Collect 'paging_and_crashdump_registry' {
    Get-ItemProperty 'HKLM:/SYSTEM/CurrentControlSet/Control/Session Manager/Memory Management' -Name PagingFiles |
        Select-Object PagingFiles
    Get-ItemProperty 'HKLM:/SYSTEM/CurrentControlSet/Control/CrashControl' |
        Select-Object CrashDumpEnabled,DumpFile,MinidumpDir,AutoReboot,LogEvent
}
$since = $started.AddDays(-$Days)
$queries = @(
    @{ name = 'system_whea'; filter = @{LogName='System'; ProviderName='Microsoft-Windows-WHEA-Logger'; StartTime=$since}; maximum = 40 },
    @{ name = 'system_kernel_power41'; filter = @{LogName='System'; ProviderName='Microsoft-Windows-Kernel-Power'; Id=41; StartTime=$since}; maximum = 20 },
    @{ name = 'system_bugcheck1001'; filter = @{LogName='System'; ProviderName='Microsoft-Windows-WER-SystemErrorReporting'; Id=1001; StartTime=$since}; maximum = 20 },
    @{ name = 'system_memory_diagnostics'; filter = @{LogName='System'; ProviderName='Microsoft-Windows-MemoryDiagnostics-Results'; StartTime=$since}; maximum = 20 },
    @{ name = 'system_volmgr'; filter = @{LogName='System'; ProviderName='volmgr'; Id=46,161; StartTime=$since}; maximum = 20 },
    @{ name = 'application_error1000'; filter = @{LogName='Application'; ProviderName='Application Error'; Id=1000; StartTime=$since}; maximum = 40 },
    @{ name = 'application_wer1001'; filter = @{LogName='Application'; ProviderName='Windows Error Reporting'; Id=1001; StartTime=$since}; maximum = 30 }
)
foreach ($query in $queries) {
    $filter = $query.filter
    $maximum = $query.maximum
    Collect $query.name {
        try { $events = @(Get-WinEvent -FilterHashtable $filter -MaxEvents $maximum) }
        catch {
            if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') { $events = @() }
            else { throw }
        }
        foreach ($event in $events) { Compact-Event $event }
    }
    $script:record.queries[$query.name]['max_events'] = $maximum
    $script:record.queries[$query.name]['possibly_truncated_at_limit'] = ($script:record.queries[$query.name].count -ge $maximum)
    Save-Evidence
}
Collect 'dump_files_inventory_only' {
    foreach ($directory in @('C:/Windows/Minidump','C:/Windows/LiveKernelReports')) {
        if (Test-Path -LiteralPath $directory) {
            Get-ChildItem -LiteralPath $directory -File -Recurse -ErrorAction SilentlyContinue |
                Select-Object -First 20 FullName,Length,LastWriteTime
        }
    }
    if (Test-Path 'C:/Windows/MEMORY.DMP') {
        Get-Item 'C:/Windows/MEMORY.DMP' | Select-Object FullName,Length,LastWriteTime
    }
}
$script:record['completed_at'] = (Get-Date).ToString('o')
$script:record['collector_sha256'] = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
$script:record['scope'] = 'Counts are bounded recent log queries, not exhaustive hardware diagnosis. Empty logs do not rule out instability. No dump contents read.'
Save-Evidence
Write-Output ('Saved read-only evidence: ' + $Out)
