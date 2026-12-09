param(
    [ValidateSet("start", "stop", "restart", "status")]
    [string]$Action = "status",
    [switch]$Demo,
    [switch]$Research,
    [switch]$ProductionReadOnly
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$Root = $PSScriptRoot
$WindowsHost = $env:OS -eq "Windows_NT"
$Python = if ($WindowsHost) {
    Join-Path $Root ".venv\Scripts\python.exe"
} else {
    Join-Path $Root ".venv/bin/python"
}
$LogDir = Join-Path $Root "logs\services"
$StateDir = Join-Path $Root "data\services"
$StateFile = Join-Path $StateDir "processes.json"
$LockPath = Join-Path $StateDir "manager.lock"
$StopFile = Join-Path $StateDir "stop.request"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path $StateDir | Out-Null

$Services = [ordered]@{
    "Main AI" = "-m src.bot"
    "Learning and News" = "-m src.research_intelligence"
    "Dashboard" = "-m streamlit run dashboard/app.py --server.headless true --server.address 127.0.0.1"
}

if ($Demo) {
    $Services["Demo Worker"] = "-m src.demo_worker"
}

if ($ProductionReadOnly) {
    $Services["Market Stream"] = "-m src.stream_coordinator"
    $Services["Account Sync"] = "-m src.account_sync --interval 30"
}

if ($Research) {
    $Services["Adaptive AI"] = "-m src.adaptive_ai"
    $Services["Fractional AI"] = "-m src.production_shadow"
    $Services["Research"] = "-m src.research_coordinator"
    $Services["V5 Prediction"] = "-m src.realtime_prediction"
    $Services["V5 Opportunities"] = "-m src.realtime_opportunities"
    $Services["V5 Portfolios"] = "-m src.realtime_portfolios"
    $Services["V5 Evaluation"] = "-m src.realtime_scheduler --task evaluation --interval 60"
    $Services["Growth Forecast"] = "-m src.realtime_scheduler --task growth --interval 60"
}

if ($Action -eq "restart") {
    & $PSCommandPath -Action stop
    $Deadline = (Get-Date).AddSeconds(45)
    while (Test-Path $StopFile) {
        if ((Get-Date) -ge $Deadline) {
            throw "The previous supervisor has not shut down."
        }
        Start-Sleep -Milliseconds 250
    }
    $Action = "start"
}

function Read-State {
    $Result = @{}

    if (Test-Path $StateFile) {
        $Saved = Get-Content $StateFile -Raw |
            ConvertFrom-Json

        foreach ($Property in $Saved.PSObject.Properties) {
            $Result[$Property.Name] = $Property.Value
        }
    }

    return $Result
}

function Save-State {
    $TempFile = "$StateFile.$PID.tmp"

    $script:State |
        ConvertTo-Json -Depth 6 |
        Set-Content $TempFile

    Move-Item $TempFile $StateFile -Force
}

function Get-ProcessIdentity {
    param([System.Diagnostics.Process]$Process)

    if ($WindowsHost) {
        return $Process.StartTime.ToUniversalTime().Ticks.ToString()
    }

    $ProcStat = Get-Content -LiteralPath "/proc/$($Process.Id)/stat" -Raw
    $Fields = $ProcStat.Substring($ProcStat.LastIndexOf(")") + 1).Trim() -split "\s+"
    return $Fields[19]
}

function Get-ServiceProcess {
    param([string]$Name)

    if (-not $script:State.ContainsKey($Name)) {
        return $null
    }

    $Entry = $script:State[$Name]

    $Process = Get-Process `
        -Id $Entry.process_id `
        -ErrorAction SilentlyContinue

    if ($null -eq $Process) {
        return $null
    }

    try {
        if (
            (Get-ProcessIdentity $Process) `
            -ne [string]$Entry.start_ticks
        ) {
            return $null
        }
    }
    catch {
        return $null
    }

    return $Process
}

function Start-AIService {
    param([string]$Name)

    if (Get-ServiceProcess $Name) {
        return
    }

    $SafeName = $Name.Replace(" ", "_").ToLower()
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"

    $Stdout = Join-Path $LogDir "${SafeName}_${Stamp}.log"
    $Stderr = Join-Path $LogDir "${SafeName}_${Stamp}_error.log"

    $Launch = @{
        FilePath = $Python
        ArgumentList = "-u $($Services[$Name])"
        WorkingDirectory = $Root
        RedirectStandardOutput = $Stdout
        RedirectStandardError = $Stderr
        PassThru = $true
    }
    if ($WindowsHost) {
        $Launch.WindowStyle = "Hidden"
    }
    $Process = Start-Process @Launch
    try {
        $StartTicks = Get-ProcessIdentity $Process
    }
    catch {
        Write-Warning "$Name exited during startup. Check $Stderr"
        return
    }

    $script:State[$Name] = @{
        process_id = $Process.Id
        start_ticks = $StartTicks
        stdout = $Stdout
        stderr = $Stderr
        started_at = (Get-Date).ToString("o")
    }

    Save-State

    Write-Host "[STARTED] $Name" -ForegroundColor Green
}

function Show-Status {

    $script:State = Read-State
    $Running = 0

    Write-Host ""
    Write-Host "ETH KALSHI AI - SERVICE STATUS" -ForegroundColor Cyan
    Write-Host "----------------------------------------"

    $KnownNames = @($Services.Keys) + @($script:State.Keys | Where-Object { -not $Services.Contains($_) })
    foreach ($Name in $KnownNames) {

        $Process = Get-ServiceProcess $Name

        if ($Process) {
            $Running++

            Write-Host "[RUNNING] $Name - PID $($Process.Id)" `
                -ForegroundColor Green
        }
        else {
            Write-Host "[STOPPED] $Name" `
                -ForegroundColor Yellow
        }
    }

    Write-Host ""
    Write-Host "Running services: $Running/$($KnownNames.Count)"
    Write-Host "Dashboard: http://localhost:8501"
    Write-Host "Logs: $LogDir"
    Write-Host "Production submission locked. Demo is an optional service."
}

function Stop-AllServices {

    $script:State = Read-State

    if (Test-Path $Python) {
        & $Python -m src.app_preflight --pause
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Unable to persist Pause. Workers will still be stopped."
        }
    }
    $Names = @($script:State.Keys)
    [array]::Reverse($Names)

    foreach ($Name in $Names) {

        $Process = Get-ServiceProcess $Name

        if ($Process) {

            if ($WindowsHost) {
                # Windows venv launchers can have a child Python interpreter.
                $Taskkill = Join-Path $env:SystemRoot "System32/taskkill.exe"
                & $Taskkill /PID $Process.Id /T /F 2>$null | Out-Null
            } else {
                Stop-Process -Id $Process.Id -ErrorAction SilentlyContinue
            }
            Wait-Process -Id $Process.Id -Timeout 10 -ErrorAction SilentlyContinue

            Write-Host "[STOPPED] $Name" `
                -ForegroundColor Yellow
        }
    }

    $script:State = @{}
    Save-State
}

$script:State = Read-State

switch ($Action) {

    "status" {
        Show-Status
    }

    "stop" {

        $StopLock = $null

        try {
            $StopLock = [System.IO.File]::Open(
                $LockPath,
                [System.IO.FileMode]::OpenOrCreate,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::None
            )
        }
        catch {
            New-Item -ItemType File -Force -Path $StopFile |
                Out-Null

            Write-Host "Supervisor shutdown requested." `
                -ForegroundColor Yellow

            return
        }

        try {
            Stop-AllServices
            Remove-Item $StopFile -Force -ErrorAction SilentlyContinue
        }
        finally {
            $StopLock.Dispose()
        }
    }

    "start" {

        if (-not (Test-Path $Python)) {
            throw "Python virtual environment not found."
        }

        try {
            $Lock = [System.IO.File]::Open(
                $LockPath,
                [System.IO.FileMode]::OpenOrCreate,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::None
            )
        }
        catch {
            throw "Another AI service manager may already be running."
        }

        try {

            # Child processes inherit the same profile, including Streamlit.
            $env:ETH_BOT_SERVICE_PROFILE = if ($Demo) { "demo" } else { "paper" }
            if (-not $Demo) { $env:KALSHI_DEMO_AUTOMATION = "0" }
            if ($script:State.Count -gt 0) { Stop-AllServices }
            $env:PYTHONUNBUFFERED = "1"
            $Preflight = @("-m", "src.app_preflight")
            if ($Demo) { $Preflight += "--demo" }
            & $Python @Preflight
            if ($LASTEXITCODE -ne 0) {
                throw "Application preflight failed."
            }
            if ($Research) { $env:ETH_BOT_RESEARCH = "1" }
            Remove-Item $StopFile -Force -ErrorAction SilentlyContinue

            Write-Host ""
            Write-Host "STARTING ETH KALSHI AI" `
                -ForegroundColor Cyan

            Write-Host "$($Services.Count) supervised services."
            Write-Host "Real order submission is not enabled by this script."
            Write-Host "Press Ctrl+C to stop the supervisor."
            Write-Host ""

            foreach ($Name in $Services.Keys) {

                if (Test-Path $StopFile) {
                    break
                }

                Start-AIService $Name

                Start-Sleep -Seconds 3
            }

            Show-Status

            while (-not (Test-Path $StopFile)) {

                Start-Sleep -Seconds 15

                if (Test-Path $StopFile) {
                    break
                }

                $script:State = Read-State

                foreach ($Name in $Services.Keys) {

                    if (Test-Path $StopFile) {
                        break
                    }

                    if (-not (Get-ServiceProcess $Name)) {

                        Write-Host "[RECOVERY] Restarting $Name" `
                            -ForegroundColor Yellow

                        Start-AIService $Name
                    }
                }
            }
        }
        finally {

            try {
                Stop-AllServices

                Remove-Item $StopFile `
                    -Force `
                    -ErrorAction SilentlyContinue
            }
            finally {
                $Lock.Dispose()
            }
        }
    }
}
