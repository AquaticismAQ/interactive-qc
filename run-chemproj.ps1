$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv-pyscf\Scripts\python.exe'
$app = Join-Path $PSScriptRoot 'target\debug\chemproj.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Project-local PySCF environment not found.' }
if (-not (Test-Path -LiteralPath $app)) { throw 'Application executable not found; build with cargo build --bin chemproj.' }
$env:CHEMPROJ_PYSCF_PYTHON = $python
if ([string]::IsNullOrEmpty($env:CHEMPROJ_XTB_EXE)) {
    $xtb = Join-Path $PSScriptRoot '.backends\xtb-6.8.0\stage\bin\xtb.exe'
    if (Test-Path -LiteralPath $xtb) { $env:CHEMPROJ_XTB_EXE = $xtb }
}
$tblite_lib = Join-Path $PSScriptRoot '.backends\tblite-0.8.0\stage\lib'
$legacy_tblite_bin = Join-Path $env:LOCALAPPDATA 'chemproj-native\tblite-env\Library\bin'
if (Test-Path -LiteralPath $tblite_lib) {
    $env:PATH = $tblite_lib + ';' + $env:PATH
} elseif (Test-Path -LiteralPath $legacy_tblite_bin) {
    $env:PATH = $legacy_tblite_bin + ';' + $env:PATH
}
& $app
