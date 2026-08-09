param(
    [switch]$RunEvaluationSmoke,
    [switch]$KeepLocalStack,
    [int]$TimeoutSeconds = 1800
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$backendRoot = Join-Path $repoRoot "backend"
$python = Join-Path $backendRoot "venv\Scripts\python.exe"
$stackRoot = Join-Path $repoRoot ".clean-install-tmp\project"
$apiLog = Join-Path $repoRoot ".clean-install-tmp\api.log"
$apiErrorLog = Join-Path $repoRoot ".clean-install-tmp\api-error.log"
$workerLog = Join-Path $repoRoot ".clean-install-tmp\worker.log"
$workerErrorLog = Join-Path $repoRoot ".clean-install-tmp\worker-error.log"
$apiProcess = $null
$workerProcess = $null
$stackStarted = $false

function Invoke-CheckedNative {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FilePath exited with code $LASTEXITCODE"
    }
}

if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing project Python environment: $python"
}
if (-not (Get-Command supabase -ErrorAction SilentlyContinue)) {
    throw "Supabase CLI is required for the isolated clean-install test."
}
$toolchain = Get-Content (Join-Path $repoRoot "toolchain.lock.json") -Raw | ConvertFrom-Json
$supabaseVersion = (& supabase --version).Trim()
if ($LASTEXITCODE -ne 0 -or $supabaseVersion -ne $toolchain.supabase_cli) {
    throw "Expected Supabase CLI $($toolchain.supabase_cli), got $supabaseVersion"
}

$parent = Split-Path -Parent $stackRoot
if (Test-Path -LiteralPath $parent) {
    $resolved = (Resolve-Path -LiteralPath $parent).Path
    $expected = (Join-Path $repoRoot ".clean-install-tmp")
    if ($resolved -ne $expected) {
        throw "Refusing cleanup outside the expected local test directory: $resolved"
    }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
New-Item -ItemType Directory -Path $stackRoot -Force | Out-Null

function Set-LocalSupabaseEnvironment {
    $status = & supabase status -o env
    if ($LASTEXITCODE -ne 0) { throw "supabase status exited $LASTEXITCODE" }
    foreach ($line in $status) {
        if ($line -match '^([A-Z0-9_]+)="?(.*?)"?$') {
            $name = $Matches[1]
            $value = $Matches[2].TrimEnd('"')
            Set-Item -Path "Env:$name" -Value $value
        }
    }
    foreach ($required in @("API_URL", "DB_URL", "ANON_KEY", "SERVICE_ROLE_KEY")) {
        if (-not (Get-Item -Path "Env:$required" -ErrorAction SilentlyContinue).Value) {
            throw "supabase status did not provide $required"
        }
    }
    if ($env:API_URL -notmatch '^https?://(127\.0\.0\.1|localhost|\[::1\])(?::|/)') {
        throw "Refusing non-loopback Supabase API: $env:API_URL"
    }
    if ($env:DB_URL -notmatch '^postgres(?:ql)?://[^@]+@(127\.0\.0\.1|localhost|\[::1\])(?::|/)') {
        throw "Refusing non-loopback database: $env:DB_URL"
    }
    $env:SUPABASE_URL = $env:API_URL
    $env:SUPABASE_DB_URL = $env:DB_URL
    $env:SUPABASE_ANON_KEY = $env:ANON_KEY
    $env:SUPABASE_SERVICE_ROLE_KEY = $env:SERVICE_ROLE_KEY
    $env:SUPABASE_JWT_SECRET = if ($env:JWT_SECRET) { $env:JWT_SECRET } else { "local-clean-install-only" }
}

try {
    Push-Location $stackRoot
    Invoke-CheckedNative "supabase" @("init", "--force")
    Invoke-CheckedNative "supabase" @("start")
    $stackStarted = $true
    Set-LocalSupabaseEnvironment
    Pop-Location

    $env:OLLAMA_BASE_URL = if ($env:OLLAMA_BASE_URL) { $env:OLLAMA_BASE_URL } else { "http://127.0.0.1:11434" }
    $env:DOCUMENT_INGESTION_RUNTIME = "external"
    $env:LLM_MODEL = "qwen3.5:9b-q4_K_M"
    $env:QUERY_TRANSFORM_MODEL = "qwen3.5:9b-q4_K_M"

    Push-Location $backendRoot
    Invoke-CheckedNative $python @("-m", "scripts.verify_model_lock", "--check-installed", "--ollama-base-url", $env:OLLAMA_BASE_URL)
    Invoke-CheckedNative $python @("-m", "scripts.migrate", "apply")
    Invoke-CheckedNative $python @("-m", "scripts.migrate", "apply")

    $apiProcess = Start-Process -FilePath $python `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001") `
        -WorkingDirectory $backendRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $apiLog -RedirectStandardError $apiErrorLog
    $workerProcess = Start-Process -FilePath $python `
        -ArgumentList @("-m", "app.ingestion_worker") `
        -WorkingDirectory $backendRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $workerLog -RedirectStandardError $workerErrorLog

    $deadline = [DateTime]::UtcNow.AddMinutes(3)
    do {
        if ($apiProcess.HasExited) {
            throw "API exited during startup. See $apiLog"
        }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:8001/health" -TimeoutSec 5
        } catch {
            $health = $null
        }
        if (-not $health) { Start-Sleep -Seconds 2 }
    } while (-not $health -and [DateTime]::UtcNow -lt $deadline)
    if (-not $health) { throw "API did not become healthy. See $apiLog" }

    $arguments = @("-m", "scripts.clean_install_smoke", "--timeout-seconds", $TimeoutSeconds)
    if ($RunEvaluationSmoke) { $arguments += "--run-evaluation-smoke" }
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "Clean-install smoke exited $LASTEXITCODE" }
    Pop-Location
}
finally {
    if ((Get-Location).Path -eq $backendRoot -or (Get-Location).Path -eq $stackRoot) {
        Pop-Location
    }
    foreach ($process in @($workerProcess, $apiProcess)) {
        if ($null -ne $process -and -not $process.HasExited) {
            Stop-Process -Id $process.Id -Force
        }
    }
    if ($stackStarted -and -not $KeepLocalStack) {
        Push-Location $stackRoot
        & supabase stop --no-backup
        Pop-Location
    }
}
