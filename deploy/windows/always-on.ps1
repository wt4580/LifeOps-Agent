# Supervises the LifeOps-Agent web server and scheduler with a restart loop.
# Intended to be started by Task Scheduler (install-always-on.ps1) or manually:
#   powershell -NoProfile -ExecutionPolicy Bypass -File deploy\windows\always-on.ps1
$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $command = Get-Command python -ErrorAction SilentlyContinue
    if (-not $command) {
        throw "Python was not found. Create the virtual environment first (python -m venv .venv) and install requirements-core.txt."
    }
    $python = $command.Source
}

$logDir = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stdoutLog = Join-Path $logDir "lifeops.out.log"
$stderrLog = Join-Path $logDir "lifeops.err.log"

Set-Location -LiteralPath $repo
Write-Host "LifeOps always-on supervisor started: $python"
while ($true) {
    $startedAt = Get-Date
    $process = Start-Process -FilePath $python -ArgumentList @("-m", "app.src") `
        -WorkingDirectory $repo -NoNewWindow -PassThru `
        -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
    $process.WaitForExit()
    $elapsed = (Get-Date) - $startedAt
    Write-Host "LifeOps exited after $([int]$elapsed.TotalSeconds)s (exit code $($process.ExitCode)); restarting."
    if ($elapsed.TotalSeconds -lt 10) {
        Start-Sleep -Seconds 15
    } else {
        Start-Sleep -Seconds 5
    }
}
