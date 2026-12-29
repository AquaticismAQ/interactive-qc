$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $project 'dist\windows-x86_64'
if (Test-Path -LiteralPath $destination) {
    throw "The output directory already exists: $destination. Choose a clean destination before packaging."
}
if (-not $env:TBLITE_DIR -or -not [IO.Path]::IsPathRooted($env:TBLITE_DIR)) {
    throw 'Set TBLITE_DIR to an absolute tblite 0.8.x development installation before building.'
}

Push-Location $project
try {
    cargo build --release --locked --bin interactive-qc --target-dir (Join-Path $project 'target')
    if ($LASTEXITCODE -ne 0) { throw 'Application build failed.' }
    cargo build --release --locked --manifest-path launcher/Cargo.toml --target-dir (Join-Path $PSScriptRoot 'target')
    if ($LASTEXITCODE -ne 0) { throw 'Launcher build failed.' }
    New-Item -ItemType Directory -Path $destination -Force | Out-Null
    Copy-Item -LiteralPath 'target\release\interactive-qc.exe' -Destination $destination
    Copy-Item -LiteralPath 'launcher\target\release\interactive-qc-launcher.exe' -Destination (Join-Path $destination 'interactive-qc-launcher.exe')
    Copy-Item -LiteralPath 'LICENSE' -Destination $destination
    Copy-Item -LiteralPath 'README.md' -Destination $destination
    Write-Host "Package created at $destination. Start interactive-qc-launcher.exe."
} finally {
    Pop-Location
}
