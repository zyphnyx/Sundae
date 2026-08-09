[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = "Medium")]
param(
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-Sha256Hash {
    param(
        [Parameter(Mandatory = $true)]
        [string]$LiteralPath
    )

    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($LiteralPath)
    try {
        return ([System.BitConverter]::ToString($sha256.ComputeHash($stream))).Replace("-", "")
    }
    finally {
        $stream.Dispose()
        $sha256.Dispose()
    }
}

$frontendRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $frontendRoot "..")).Path
$gitPath = Join-Path $repoRoot ".git"

if (-not (Test-Path -LiteralPath $gitPath)) {
    throw "Safety check failed: repository root was not found at $repoRoot"
}

$appPath = Join-Path $frontendRoot "src\App.tsx"
$originalImport = 'import DashboardPage from "./pages/DashboardPage";'
$redesignImport = 'import DashboardPage from "./pages/DashboardPageRedesign";'
$appContent = [System.IO.File]::ReadAllText($appPath)
$originalImportCount = ([regex]::Matches($appContent, [regex]::Escape($originalImport))).Count
$redesignImportCount = ([regex]::Matches($appContent, [regex]::Escape($redesignImport))).Count

if ($redesignImportCount -gt 1 -or $originalImportCount -gt 1 -or ($redesignImportCount -eq 1 -and $originalImportCount -eq 1)) {
    throw "Safety check failed: dashboard imports in frontend/src/App.tsx are ambiguous."
}

if ($redesignImportCount -eq 1) {
    $updatedContent = $appContent.Replace($redesignImport, $originalImport)
    if ($PSCmdlet.ShouldProcess($appPath, "Restore the original dashboard import")) {
        [System.IO.File]::WriteAllText(
            $appPath,
            $updatedContent,
            [System.Text.UTF8Encoding]::new($false)
        )
        Write-Output "Restored the original dashboard import in frontend/src/App.tsx."
    }
}
elseif ($originalImportCount -eq 1) {
    Write-Output "The original dashboard import is already active."
}
else {
    throw "Safety check failed: the expected dashboard import was not found in frontend/src/App.tsx."
}

$redesignFiles = @(
    @{
        Path = Join-Path $frontendRoot "src\pages\DashboardPageRedesign.tsx"
        Hash = "5C041536944B1FAE9AC7B7702749EDE12DA6EA40E1C031DE972E61BD66CDBAC7"
    },
    @{
        Path = Join-Path $frontendRoot "src\pages\DashboardPage.css"
        Hash = "E5B89431912FF4BD292B7710B9A3ABC6C83A0C60B44DA0A70BD394D155A45EB1"
    },
    @{
        Path = Join-Path $repoRoot ".hallmark\preflight.json"
        Hash = "22FDDD95EFA2466AF21B2389314D1DFE2E516679AE6114EE81A015A374B91BA8"
    },
    @{
        Path = Join-Path $repoRoot ".hallmark\log.json"
        Hash = "ED64640D9355D1A15AE565AF14203B4B9848C543DBD386E16BB60A009F55033F"
    }
)

foreach ($file in $redesignFiles) {
    $targetPath = [System.IO.Path]::GetFullPath($file.Path)
    $insideFrontend = $targetPath.StartsWith(
        $frontendRoot + [System.IO.Path]::DirectorySeparatorChar,
        [System.StringComparison]::OrdinalIgnoreCase
    )
    $insideHallmark = $targetPath.StartsWith(
        (Join-Path $repoRoot ".hallmark") + [System.IO.Path]::DirectorySeparatorChar,
        [System.StringComparison]::OrdinalIgnoreCase
    )

    if (-not ($insideFrontend -or $insideHallmark)) {
        throw "Safety check failed: refusing to remove a path outside the redesign scope: $targetPath"
    }

    if (-not (Test-Path -LiteralPath $targetPath)) {
        continue
    }

    $actualHash = Get-Sha256Hash -LiteralPath $targetPath
    if (-not $Force -and $actualHash -ne $file.Hash) {
        Write-Warning "Kept modified file: $targetPath (use -Force only if you intend to delete it)."
        continue
    }

    if ($PSCmdlet.ShouldProcess($targetPath, "Remove redesign file")) {
        Remove-Item -LiteralPath $targetPath -Force
        Write-Output "Removed $targetPath"
    }
}

$hallmarkPath = Join-Path $repoRoot ".hallmark"
if (Test-Path -LiteralPath $hallmarkPath) {
    $remainingHallmarkFiles = @(Get-ChildItem -LiteralPath $hallmarkPath -Force)
    if ($remainingHallmarkFiles.Count -eq 0) {
        if ($PSCmdlet.ShouldProcess($hallmarkPath, "Remove empty Hallmark directory")) {
            Remove-Item -LiteralPath $hallmarkPath -Force
        }
    }
}

if ($WhatIfPreference) {
    Write-Output "Dashboard rollback dry run complete; no files were changed."
}
else {
    Write-Output "Dashboard rollback complete. This rollback script was kept for auditability."
}
