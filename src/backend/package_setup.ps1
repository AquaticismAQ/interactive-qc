[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('tblite', 'pyscf', 'xtb')]
    [string] $Component,

    [Parameter(Mandatory = $true)]
    [string] $ManagedRoot,

    [switch] $InstallPythonIfMissing
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Download-Checked([string] $Url, [string] $Path, [string] $Sha256) {
    Write-Output "Downloading $Url"
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Path
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
    if ($actual -ne $Sha256.ToLowerInvariant()) {
        throw "Checksum failed for $Url. Expected SHA-256 $Sha256 but got $actual. The file was not installed."
    }
    Write-Output "SHA-256 verified for $(Split-Path -Leaf $Path)"
}

function Invoke-NativeChecked([string] $FilePath, [string[]] $Arguments, [string] $FailureMessage) {
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)"
    }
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

function Get-ComponentDirectoryName([string] $Name) {
    switch ($Name) {
        'tblite' { return 'tblite-0.8.0' }
        'pyscf' { return 'pyscf-2.15.1' }
        'xtb' { return 'xtb-6.8.0' }
        default { throw "Unsupported component $Name" }
    }
}

function Get-ManagedMarkerPaths([string] $Target, [string] $Name) {
    switch ($Name) {
        'tblite' { return @((Join-Path $Target 'windows-x86_64\lib\libtblite-0.dll')) }
        'pyscf' { return @((Join-Path $Target 'Scripts\python.exe')) }
        'xtb' {
            return @(
                (Join-Path $Target 'bin\xtb.exe'),
                (Join-Path $Target 'stage\bin\xtb.exe')
            )
        }
        default { throw "Unsupported component $Name" }
    }
}

function Test-AnyFile([string[]] $Paths) {
    foreach ($path in $Paths) {
        if (Test-Path -LiteralPath $path -PathType Leaf) { return $true }
    }
    return $false
}

function Assert-DirectPath([string] $Path) {
    $item = [IO.Path]::GetFullPath($Path)
    while ($item) {
        if ((Test-Path -LiteralPath $item) -and ((Get-Item -LiteralPath $item -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing to modify redirected path $item."
        }
        $item = Split-Path -Parent $item
    }
}

function Complete-StagedInstall([string] $Staging, [string] $Target) {
    if (Test-Path -LiteralPath $Target) {
        throw "Managed target $Target appeared while installation was in progress; refusing to overwrite it."
    }
    Move-Item -LiteralPath $Staging -Destination $Target
}

function Install-Tblite([string] $Root, [string] $Target) {
    $staging = Join-Path $Root ('.tblite-install-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $staging | Out-Null
    $script:currentStaging = $staging
    $archive = Join-Path $staging 'tblite.tar.gz'
    Download-Checked 'https://github.com/choutkaj/tblite-rs/releases/download/v0.2.0/tblite-0.8.0-windows-x86_64.tar.gz' $archive '53bf159185800a9b2bdde80f27896d7e0507c01eec6cda489cdf016a35a310f7'
    Invoke-NativeChecked (Join-Path $env:SystemRoot 'System32\tar.exe') @('-xzf', $archive, '-C', $staging) 'Failed to extract tblite.'
    $prefix = Join-Path $staging 'windows-x86_64'
    if (-not (Test-Tblite $prefix)) {
        throw 'The extracted tblite library could not be loaded or has an unsupported version.'
    }
    Remove-Item -LiteralPath $archive -Force
    Complete-StagedInstall $staging $Target
    Write-Output 'tblite 0.8.0 installed in the fixed managed layout.'
}

function Install-Xtb([string] $Root, [string] $Target) {
    $staging = Join-Path $Root ('.xtb-install-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $staging | Out-Null
    $script:currentStaging = $staging
    $archive = Join-Path $staging 'xtb.zip'
    Download-Checked 'https://github.com/grimme-lab/xtb/releases/download/v6.8.0/xtb-6.8.0-windows-x86_64-openblas.zip' $archive 'abd7f74d60908925a7e88a030f83d448253ff4e087451f9b13aeda755eb7b98d'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $staging)
    $xtb = Join-Path $staging 'stage\bin\xtb.exe'
    if (-not (Test-Xtb $xtb)) {
        throw 'xTB extraction or version check failed; the extracted executable did not report xtb version 6.8.0.'
    }
    Remove-Item -LiteralPath $archive -Force
    Complete-StagedInstall $staging $Target
    Write-Output 'xTB 6.8.0 installed in the fixed managed layout.'
}

function Install-Pyscf([string] $Root, [string] $Target, [bool] $MayInstallPython) {
    $basePython = Find-Python
    if (-not $basePython) {
        if (-not $MayInstallPython) {
            throw 'Python 3.10 or later was not found. Install Python or enable the optional per-user Python 3.12 winget installation, then retry PySCF installation.'
        }
        if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
            throw 'Python was not found and winget.exe is unavailable. Install Python 3.10 or later manually, then retry PySCF installation.'
        }
        Write-Output 'Installing per-user Python 3.12 with winget...'
        Invoke-NativeChecked 'winget.exe' @('install', '--id', 'Python.Python.3.12', '--exact', '--scope', 'user', '--accept-package-agreements', '--accept-source-agreements', '--disable-interactivity') 'Python installation through winget failed.'
        $basePython = Find-Python
        if (-not $basePython) {
            throw 'Python installation completed or was attempted, but python.exe could not be found in this process. Restart the application or install Python manually, then retry.'
        }
    }

    Write-Output "Creating PySCF virtual environment with $basePython"
    # The fixed managed layout places the venv directly at $Target, so the
    # interpreter is Scripts\python.exe rather than venv\Scripts\python.exe.
    New-Item -ItemType Directory -Path $Target | Out-Null
    $script:createdPyscfTarget = $true
    Invoke-NativeChecked $basePython @('-m', 'venv', $Target) 'Could not create the PySCF Python environment.'
    $python = Join-Path $Target 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "The virtual environment did not produce the fixed interpreter $python."
    }
    Invoke-NativeChecked $python @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-cache-dir', '--only-binary=:all:', 'pyscf==2.15.1') 'PySCF pip installation failed.'
    if (-not (Test-PySCF $python)) {
        throw 'PySCF installation or import check failed; the managed interpreter does not import PySCF 2.15.1.'
    }
    $script:completedPyscfTarget = $true
    Write-Output 'PySCF 2.15.1 installed in the fixed managed layout.'
}

$script:currentStaging = ''
$script:createdPyscfTarget = $false
$script:completedPyscfTarget = $false
$script:target = ''
$script:root = ''

try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Managed backend installation currently supports Windows x86-64 only.'
    }
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw 'LOCALAPPDATA is not set.'
    }

    $expectedRoot = Join-Path $env:LOCALAPPDATA 'interactive-qc\backends'
    $expectedFull = [IO.Path]::GetFullPath($expectedRoot).TrimEnd('\', '/')
    $root = [IO.Path]::GetFullPath($ManagedRoot).TrimEnd('\', '/')
    if (-not [string]::Equals($root, $expectedFull, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to use managed root $root. The only supported root is $expectedFull."
    }
    Assert-DirectPath $root
    $script:root = $root
    New-Item -ItemType Directory -Force -Path $root | Out-Null

    $lockPath = Join-Path $root '.package-operation.lock'
    Assert-DirectPath $lockPath
    $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'Write', 'None')
    $componentDirectory = Get-ComponentDirectoryName $Component
    $target = Join-Path $root $componentDirectory
    Assert-DirectPath $target
    $script:target = $target
    $markers = Get-ManagedMarkerPaths $target $Component

    if (Test-AnyFile $markers) {
        Write-Output "$Component is already installed in the fixed managed layout; no files were changed."
        exit 0
    }
    if (Test-Path -LiteralPath $target) {
        throw "Managed directory $target exists but its fixed marker file is missing. Treating it as incomplete; run the managed uninstall operation before reinstalling. No files were changed."
    }

    Write-Output "Installing managed component $Component into $target"
    switch ($Component) {
        'tblite' { Install-Tblite $root $target }
        'pyscf' { Install-Pyscf $root $target ([bool] $InstallPythonIfMissing) }
        'xtb' { Install-Xtb $root $target }
    }
    if (-not (Test-AnyFile $markers)) {
        throw "Installation finished but no fixed marker file exists below $target."
    }
    exit 0
} catch {
    if ($script:createdPyscfTarget -and -not $script:completedPyscfTarget -and $script:target) {
        # The script reaches PySCF target creation only after proving that the
        # fixed target was absent. A partial target here was created by this
        # run, so removing exactly that fixed directory is safe and prevents a
        # broken venv from blocking a later install attempt.
        Assert-DirectPath $script:target
        Remove-Item -LiteralPath $script:target -Recurse -Force -ErrorAction SilentlyContinue
    }
    [Console]::Error.WriteLine("interactive-qc package setup failed: $($_.Exception.Message)")
    exit 1
} finally {
    if ($script:currentStaging -and (Test-Path -LiteralPath $script:currentStaging)) {
        Assert-DirectPath $script:currentStaging
        Remove-Item -LiteralPath $script:currentStaging -Recurse -Force -ErrorAction SilentlyContinue
    }
    if ($lock) { $lock.Dispose() }
}
