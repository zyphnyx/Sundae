$ErrorActionPreference = "Stop"

$backendRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $backendRoot "venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Expected project virtual environment at $python"
}

& $python -m piptools compile `
    --generate-hashes `
    --allow-unsafe `
    --resolver=backtracking `
    --strip-extras `
    --output-file (Join-Path $backendRoot "requirements.lock") `
    (Join-Path $backendRoot "requirements.in")

& $python -m piptools compile `
    --generate-hashes `
    --allow-unsafe `
    --resolver=backtracking `
    --strip-extras `
    --output-file (Join-Path $backendRoot "requirements-dev.lock") `
    (Join-Path $backendRoot "requirements-dev.in")
