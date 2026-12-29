$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Ask([string] $Question) { return (Read-Host "$Question [y/N]") -match '^(y|yes)$' }
function New-InstallDir([string] $Name) {
    $dir = Join-Path $root ($Name + '-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $dir | Out-Null
    return $dir
}
function Download-Checked([string] $Url, [string] $Path, [string] $Sha256) {
    Write-Host "Downloading $Url"
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Path
    $stream = [IO.File]::OpenRead($Path)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        $actual = ([BitConverter]::ToString($hasher.ComputeHash($stream))).Replace('-', '')
    } finally {
        $stream.Dispose()
        $hasher.Dispose()
    }
    if ($actual -ne $Sha256) {
        throw "Checksum failed for $Url. The file was not installed."
    }
}
function Read-InstalledPath([string] $Name) {
    $pointer = Join-Path $root ($Name + '.txt')
    if (Test-Path -LiteralPath $pointer -PathType Leaf) {
        return (Get-Content -LiteralPath $pointer -Raw).Trim()
    }
    return ''
}
function Remember([string] $Name, [string] $Path) {
    Set-Content -LiteralPath (Join-Path $root ($Name + '.txt')) -Value $Path -Encoding UTF8
}
function Test-Tblite([string] $Prefix) {
    if ([string]::IsNullOrWhiteSpace($Prefix)) { return $false }
    $dll = Join-Path $Prefix 'lib\libtblite-0.dll'
    if (-not (Test-Path -LiteralPath $dll -PathType Leaf)) { return $false }
    try {
        if (-not ('InteractiveQcTbliteProbe' -as [type])) {
            Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class InteractiveQcTbliteProbe {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    private static extern IntPtr LoadLibraryEx(string path, IntPtr file, uint flags);
    [DllImport("kernel32.dll", CharSet=CharSet.Ansi, SetLastError=true)]
    private static extern IntPtr GetProcAddress(IntPtr module, string name);
    [DllImport("kernel32.dll")]
    private static extern bool FreeLibrary(IntPtr module);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int GetVersion();
    public static bool Check(string path) {
        IntPtr module = LoadLibraryEx(path, IntPtr.Zero, 8);
        if (module == IntPtr.Zero) return false;
        try {
            IntPtr symbol = GetProcAddress(module, "tblite_get_version");
            if (symbol == IntPtr.Zero) return false;
            int version = ((GetVersion)Marshal.GetDelegateForFunctionPointer(symbol, typeof(GetVersion)))();
            return version >= 800 && version < 900;
        } finally { FreeLibrary(module); }
    }
}
'@
        }
        return [InteractiveQcTbliteProbe]::Check((Resolve-Path -LiteralPath $dll).Path)
    } catch { return $false }
}
function Test-PySCF([string] $Python) {
    if ([string]::IsNullOrWhiteSpace($Python)) { return $false }
    try {
        $result = & $Python -c 'import pyscf; print(pyscf.__version__)' 2>$null
        return ($LASTEXITCODE -eq 0 -and ($result -join '').Trim() -eq '2.15.1')
    } catch { return $false }
}
function Test-Xtb([string] $Xtb) {
    if ([string]::IsNullOrWhiteSpace($Xtb)) { return $false }
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $result = & $Xtb --version 2>&1 | Out-String
        return ($LASTEXITCODE -eq 0 -and $result -match '(?im)\bxtb version\s+6\.8\.0(?:\s|\(|$)')
    } catch { return $false } finally { $ErrorActionPreference = $previousErrorAction }
}
function Find-Python {
    $python = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($python) {
        try {
            & $python.Source -c 'import sys; assert sys.version_info >= (3, 10)' 2>$null
            if ($LASTEXITCODE -eq 0) { return $python.Source }
        } catch { }
    }
    $candidate = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    return ''
}
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Automatic setup currently supports Windows x86-64 only.'
    }
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) { throw 'LOCALAPPDATA is not set.' }
    $root = Join-Path $env:LOCALAPPDATA 'interactive-qc\backends'
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    Write-Host 'interactive-qc: checking backends...'
    $tblite = if ($env:TBLITE_DIR) { $env:TBLITE_DIR } else { Read-InstalledPath 'tblite' }
    if (-not (Test-Tblite $tblite)) {
        if ($env:TBLITE_DIR) { throw "TBLITE_DIR does not contain a loadable tblite 0.8.x library: $tblite" }
        if (-not (Ask 'Install the required tblite 0.8.0 library?')) { throw 'tblite is required to start the application.' }
        $dir = New-InstallDir 'tblite-0.8.0'
        $archive = Join-Path $dir 'tblite.tar.gz'
        Download-Checked 'https://github.com/choutkaj/tblite-rs/releases/download/v0.2.0/tblite-0.8.0-windows-x86_64.tar.gz' $archive '53bf159185800a9b2bdde80f27896d7e0507c01eec6cda489cdf016a35a310f7'
        & tar.exe -xzf $archive -C $dir
        if ($LASTEXITCODE -ne 0) { throw 'Failed to extract tblite.' }
        $tblite = Join-Path $dir 'windows-x86_64'
        if (-not (Test-Tblite $tblite)) { throw 'The installed tblite library could not be loaded or has an unsupported version.' }
        Remember 'tblite' $tblite
    }
    $env:PATH = (Join-Path $tblite 'lib') + ';' + $env:PATH
    Write-Host 'tblite: available'

    $python = if ($env:INTERACTIVE_QC_PYSCF_PYTHON) { $env:INTERACTIVE_QC_PYSCF_PYTHON } else { Read-InstalledPath 'pyscf' }
    if (-not $python -and -not $env:INTERACTIVE_QC_PYSCF_PYTHON) {
        $candidate = Find-Python
        if (Test-PySCF $candidate) { $python = $candidate }
    }
    if (-not (Test-PySCF $python)) {
        if ($env:INTERACTIVE_QC_PYSCF_PYTHON) {
            Write-Warning 'INTERACTIVE_QC_PYSCF_PYTHON does not run PySCF 2.15.1; the app will use that explicit override.'
        } elseif (Ask 'Install PySCF 2.15.1 in a private Python environment?') {
            $basePython = Find-Python
            if (-not $basePython) {
                if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) { throw 'Python 3.10 or later is required. Install Python, then restart the launcher.' }
                if (-not (Ask 'Python was not found. Install Python 3.12 for your user with winget?')) { throw 'Python is required to install PySCF.' }
                & winget.exe install --id Python.Python.3.12 --exact --scope user --accept-package-agreements --accept-source-agreements --disable-interactivity
                if ($LASTEXITCODE -ne 0) { throw 'Python installation failed. Install Python manually and restart the launcher.' }
                $basePython = Find-Python
                if (-not $basePython) { throw 'Python was installed but could not be found. Restart the launcher.' }
            }
            $dir = New-InstallDir 'pyscf-2.15.1'
            $venv = Join-Path $dir 'venv'
            & $basePython -m venv $venv
            if ($LASTEXITCODE -ne 0) { throw 'Could not create the PySCF Python environment.' }
            $python = Join-Path $venv 'Scripts\python.exe'
            & $python -m pip install --no-cache-dir --only-binary=:all: 'pyscf==2.15.1'
            if ($LASTEXITCODE -ne 0 -or -not (Test-PySCF $python)) { throw 'PySCF installation or import check failed.' }
            Remember 'pyscf' $python
        } else { $python = '' }
    }
    if ($python -and -not $env:INTERACTIVE_QC_PYSCF_PYTHON) { $env:INTERACTIVE_QC_PYSCF_PYTHON = $python }
    if (Test-PySCF $python) { Write-Host 'PySCF 2.15.1: available' } else { Write-Host 'PySCF: unavailable or skipped' }

    $xtb = if ($env:INTERACTIVE_QC_XTB_EXE) { $env:INTERACTIVE_QC_XTB_EXE } else { Read-InstalledPath 'xtb' }
    if (-not $xtb) {
        $existing = Get-Command xtb.exe -ErrorAction SilentlyContinue
        if ($existing) { $xtb = $existing.Source }
    }
    if (-not (Test-Xtb $xtb)) {
        if ($env:INTERACTIVE_QC_XTB_EXE) {
            Write-Warning 'INTERACTIVE_QC_XTB_EXE does not run xTB 6.8.0; the app will use that explicit override.'
        } elseif (Ask 'Install native xTB 6.8.0?') {
            $dir = New-InstallDir 'xtb-6.8.0'
            $archive = Join-Path $dir 'xtb.zip'
            Download-Checked 'https://github.com/grimme-lab/xtb/releases/download/v6.8.0/xtb-6.8.0-windows-x86_64-openblas.zip' $archive 'abd7f74d60908925a7e88a030f83d448253ff4e087451f9b13aeda755eb7b98d'
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [IO.Compression.ZipFile]::ExtractToDirectory($archive, $dir)
            $xtb = Join-Path $dir 'stage\bin\xtb.exe'
            if (-not (Test-Xtb $xtb)) { throw 'xTB installation or version check failed.' }
            Remember 'xtb' $xtb
        } else { $xtb = '' }
    }
    if ($xtb -and -not $env:INTERACTIVE_QC_XTB_EXE) { $env:INTERACTIVE_QC_XTB_EXE = $xtb }
    if (Test-Xtb $xtb) { Write-Host 'xTB 6.8.0: available' } else { Write-Host 'xTB: unavailable or skipped' }
    Write-Host 'Starting interactive-qc...'
    Start-Process -FilePath $env:INTERACTIVE_QC_APP_EXE -WorkingDirectory (Split-Path -Parent $env:INTERACTIVE_QC_APP_EXE)
} catch {
    Write-Host "Setup failed: $($_.Exception.Message)" -ForegroundColor Red
    Read-Host 'Press Enter to close' | Out-Null
    exit 1
}
