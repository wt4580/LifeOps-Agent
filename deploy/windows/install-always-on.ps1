# Registers a per-user Task Scheduler job that starts LifeOps-Agent at logon
# and supervises it with a restart loop. Run from an elevated PowerShell for
# the most reliable registration; -Uninstall removes the task.
param(
    [string]$TaskName = "LifeOps-Agent",
    [switch]$Uninstall,
    [switch]$StartNow
)

$ErrorActionPreference = "Stop"

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed scheduled task: $TaskName"
    exit 0
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$entry = Join-Path $PSScriptRoot "always-on.ps1"
if (-not (Test-Path -LiteralPath $entry)) {
    throw "Missing supervisor script: $entry"
}

$envFile = Join-Path $repo "app\src\common\env\.env"
if (-not (Test-Path -LiteralPath $envFile)) {
    throw "Missing $envFile. Copy app\src\common\env\.env.example to .env and configure QWEN_API_KEY (or DEMO_MODE=true) before registering the task."
}
$envLines = Get-Content -LiteralPath $envFile
$demoMode = $envLines | Where-Object { $_ -match '^\s*DEMO_MODE\s*=\s*true\s*$' }
$qwenKey = $envLines | Where-Object {
    $_ -match '^\s*QWEN_API_KEY\s*=\s*\S+' -and $_ -notmatch 'your-api-key-here'
}
if (-not $demoMode -and -not $qwenKey) {
    throw "No usable QWEN_API_KEY in $envFile. Set a real key, or set DEMO_MODE=true for an offline demo deployment."
}

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$entry`"" `
    -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive -RunLevel Limited

try {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
        -Settings $settings -Principal $principal -Force `
        -Description "LifeOps-Agent always-on personal agent (web + reminder scheduler)" | Out-Null
} catch {
    throw "Could not register the scheduled task. Run PowerShell as Administrator, or use the Docker/systemd option. $($_.Exception.Message)"
}

if ($StartNow) {
    Start-ScheduledTask -TaskName $TaskName
}
Write-Host "Installed scheduled task '$TaskName'. It starts at user logon."
Write-Host "Run with -StartNow to start it immediately, or -Uninstall to remove it."
