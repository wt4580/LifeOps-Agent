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
