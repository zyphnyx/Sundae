[CmdletBinding()]
param(
    [switch]$Install
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"
$python = Join-Path $backendDir "venv\Scripts\python.exe"
$npm = (Get-Command npm.cmd -ErrorAction SilentlyContinue).Source

function Assert-PortAvailable {
    param(
        [Parameter(Mandatory = $true)]
        [int]$Port,
        [Parameter(Mandatory = $true)]
        [string]$Service
    )

    $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    if ($listeners.Port -contains $Port) {
        throw "$Service port $Port is already in use. Stop the existing Sundae process before running '.\dev' again."
    }
}

# Some shells inject both "Path" and "PATH". Windows PowerShell's
# Start-Process rejects that duplicate, so normalize it for this process only.
$pathKeys = [Environment]::GetEnvironmentVariables().Keys |
    Where-Object { $_ -ieq "Path" }
if ($pathKeys -ccontains "Path" -and $pathKeys -ccontains "PATH") {
    [Environment]::SetEnvironmentVariable("PATH", $null, "Process")
}

if (-not $npm) {
    throw "npm was not found. Install Node.js and open a new terminal."
}

if ($Install) {
    if (-not (Test-Path $python)) {
        $systemPython = (Get-Command python.exe -ErrorAction SilentlyContinue).Source
        if (-not $systemPython) {
            throw "Python was not found. Install Python and open a new terminal."
        }

        Write-Host "Creating the backend virtual environment..." -ForegroundColor Cyan
        & $systemPython -m venv (Join-Path $backendDir "venv")
        if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
    }

    Write-Host "Installing backend dependencies..." -ForegroundColor Cyan
    & $python -m pip install -r (Join-Path $backendDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Backend dependency installation failed." }

    Write-Host "Installing frontend dependencies..." -ForegroundColor Cyan
    & $npm install --prefix $frontendDir
    if ($LASTEXITCODE -ne 0) { throw "Frontend dependency installation failed." }
}

if (-not (Test-Path $python)) {
    throw "Backend virtual environment is missing. Run '.\dev -Install' first."
}

if (-not (Test-Path (Join-Path $frontendDir "node_modules"))) {
    throw "Frontend dependencies are missing. Run '.\dev -Install' first."
}

# Fail before starting either service instead of letting Vite silently move to
# another origin that the backend does not trust.
Assert-PortAvailable -Port 8000 -Service "Backend"
Assert-PortAvailable -Port 5173 -Service "Frontend"

$backendProcess = $null
$frontendProcess = $null

try {
    Write-Host "Starting Sundae..." -ForegroundColor Green
    Write-Host "  Frontend: http://localhost:5173"
    Write-Host "  Backend:  http://localhost:8000"
    Write-Host "Press Ctrl+C to stop both servers.`n" -ForegroundColor DarkGray

    $backendProcess = Start-Process `
        -FilePath $python `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--reload", "--port", "8000") `
        -WorkingDirectory $backendDir `
        -NoNewWindow `
        -PassThru

    $frontendProcess = Start-Process `
        -FilePath $npm `
        -ArgumentList @("run", "dev") `
        -WorkingDirectory $frontendDir `
        -NoNewWindow `
        -PassThru

    while (-not $backendProcess.HasExited -and -not $frontendProcess.HasExited) {
        Start-Sleep -Milliseconds 500
    }

    if ($backendProcess.HasExited) {
        throw "Backend stopped unexpectedly (exit code $($backendProcess.ExitCode))."
    }

    throw "Frontend stopped unexpectedly (exit code $($frontendProcess.ExitCode))."
}
finally {
    Write-Host "`nStopping Sundae..." -ForegroundColor Yellow
    foreach ($process in @($backendProcess, $frontendProcess)) {
        if ($process -and -not $process.HasExited) {
            $previousErrorAction = $ErrorActionPreference
            try {
                $ErrorActionPreference = "SilentlyContinue"
                & taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
            }
            finally {
                $ErrorActionPreference = $previousErrorAction
            }

            if (-not $process.HasExited) {
                Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            }
        }
    }
}
