# interactive-qc

interactive-qc is an experimental Rust desktop application for exploring molecular scenes and quantum-chemistry calculations. It uses Bevy and egui for the interface and supports three distinct quantum backends: PySCF, the native xTB executable, and the in-process tblite library.

**The calculations and simulation behavior have not been scientifically validated.** Do not rely on results for predictive or safety-critical use.

## Windows package

Extract the Windows x86-64 ZIP and run **interactive-qc.exe**. The application opens even if all three backends are missing. The compatibility launcher also starts the adjacent application.

1. Expand **Scene/files/preferences/backend** in the bottom panel, then **Manage components**.
2. Choose **Install** beside tblite, PySCF, or xTB and confirm the destination. Setup needs internet access. The installer verifies the native archive checksums and installs PySCF into its own Python environment. If needed, the PySCF popup can also install per-user Python 3.12 with winget.
3. Choose a backend in scene preferences, then use **Restart application**. Save any scene edits you want to keep before confirming. A completed install or removal also offers a restart. After restart, check the backend status for the result of its runtime probe.

**Remove** deletes the selected managed package under `%LOCALAPPDATA%\interactive-qc\backends`. To remove an active backend, select a different backend and restart first. The separate **Default scene and preferences** action lists the two files it deletes. Custom scenes, other backends, and separately installed Python stay in place. Saving a scene or changing preferences can recreate the default files.

The application recognizes v0.1 launcher installations and displays recorded packages as external. To remove a launcher-era installation, use its original installation folder. Explicit `TBLITE_DIR`, `INTERACTIVE_QC_PYSCF_PYTHON`, and `INTERACTIVE_QC_XTB_EXE` overrides continue to take precedence. Correct or unset an invalid override before starting the application again from the updated environment. If a separate PySCF environment appears under PATH, set `INTERACTIVE_QC_PYSCF_PYTHON` to its interpreter to use it.

To build a release package from source on Windows, first install the Rust/MSVC toolchain and the tblite development files described below, set `TBLITE_DIR`, then run:

```powershell
.\launcher\package-windows.ps1
```

The package appears in `dist\windows-x86_64`; the script leaves an existing package directory untouched. The MSVC build still requires the tblite development files.

## Prerequisites

- A Rust toolchain supporting edition 2024, Cargo, and a platform toolchain capable of building Bevy desktop applications. On Windows, use the MSVC Rust target and the matching Visual C++ build tools. A graphical desktop and working graphics drivers are needed to run the application.
- Native **tblite 0.8.x**, including its headers and linker files, is required for every build, even if you intend to select PySCF or xTB at runtime. It is not included in this repository. See [tblite-rs installation](https://github.com/choutkaj/tblite-rs#install).
- Install PySCF or xTB as described below if you want to use that backend. They are separate from tblite and from each other.

The following Windows PowerShell examples use explicit paths. Replace the example paths with your installation paths. Set environment variables in the same terminal before building or launching; PowerShell session variables do not persist in a new terminal.

## 1. Install tblite (required to build)

Install a native tblite 0.8.x distribution compatible with your platform, architecture, and Rust toolchain. On Windows x86-64, a previously exercised option is the `tblite-0.8.0-windows-x86_64.tar.gz` bundle from the [tblite-rs v0.2.0 release](https://github.com/choutkaj/tblite-rs/releases/tag/v0.2.0). Extract it to an installation prefix. The prefix must contain `include/tblite.h` and `lib/pkgconfig/tblite.pc` (or `lib64/pkgconfig/tblite.pc`), along with the matching native libraries. The Windows bundle provides `lib/tblite.lib` and runtime DLLs in `lib`.

In PowerShell, point the build to the **absolute prefix**, and put the DLL directory on the runtime search path:

```powershell
$env:TBLITE_DIR = 'C:\path\to\tblite-prefix'
$env:PATH = (Join-Path $env:TBLITE_DIR 'lib') + ';' + $env:PATH
Test-Path (Join-Path $env:TBLITE_DIR 'include\tblite.h')
Test-Path (Join-Path $env:TBLITE_DIR 'lib\pkgconfig\tblite.pc')
```

Both checks should return `True` for the Windows bundle layout. `tblite-sys` can alternatively discover an installation through pkg-config; make sure its `tblite.pc` is discoverable via `PKG_CONFIG_PATH`. For other platforms, follow the upstream installation instructions and configure the platform's runtime library search path as needed. A Python `tblite` package alone is not a substitute for the native development installation.

The in-process tblite backend uses GFN2-xTB and native defaults. Its capabilities differ from the subprocess backends: an active native call cannot safely be cancelled or timed out, and its numerical controls currently use tblite defaults.

## 2. Install PySCF (optional backend)

The adapter expects **PySCF 2.15.1** and launches an embedded worker with the configured Python interpreter. Follow [PySCF's installation guide](https://pyscf.org/user/install.html) for platform requirements. For example, with an available Python 3 on Windows:

```powershell
py -3 -m venv .venv-pyscf
.\.venv-pyscf\Scripts\python.exe -m pip install --prefer-binary 'pyscf==2.15.1'
.\.venv-pyscf\Scripts\python.exe -c 'import pyscf; print(pyscf.__version__)'
$env:INTERACTIVE_QC_PYSCF_PYTHON = (Resolve-Path .\.venv-pyscf\Scripts\python.exe).Path
```

The version command should print `2.15.1`. On Unix-like systems, the corresponding interpreter is `.venv-pyscf/bin/python`; set `INTERACTIVE_QC_PYSCF_PYTHON` to its absolute path. A nonempty override is authoritative, so correct or unset it if it points to the wrong interpreter. The bundled worker is used by default; `INTERACTIVE_QC_PYSCF_WORKER` is an optional override for a compatible worker, not a required setup step.

## 3. Install native xTB (optional backend)

Install the **native xTB 6.8.0 executable** and its runtime dependencies from the [xTB releases](https://github.com/grimme-lab/xtb/releases/tag/v6.8.0) or follow the [xTB installation documentation](https://xtb-docs.readthedocs.io/en/latest/setup.html). This adapter runs the executable; it is not the Python xTB package or the in-process tblite backend. Confirm the executable reports version 6.8.0, then point the application at it:

```powershell
$env:INTERACTIVE_QC_XTB_EXE = 'C:\path\to\xtb\bin\xtb.exe'
& $env:INTERACTIVE_QC_XTB_EXE --version
```

Alternatively, place `xtb`/`xtb.exe` on `PATH`. A nonempty `INTERACTIVE_QC_XTB_EXE` takes precedence over PATH; correct or unset a stale override. The adapter checks the exact version during its availability probe.

## Build and run

From the repository root, after configuring tblite and any desired subprocess backend:

```powershell
cargo check --all-targets
cargo test --all-targets
cargo run --bin interactive-qc
```

In the application's scene preferences, choose the quantum backend and restart the application to apply the choice. Selecting a backend does not install or validate it. Check the in-app backend status after restart. If a backend is unavailable, verify the paths, versions, native dependencies, and environment in the launching terminal; there is no automatic fallback to another backend. If the tblite probe fails on Windows, verify the selected library and its dependencies or install the managed bundle.

A successful build, backend probe, or test run does not establish scientific correctness. Platform-specific packaging and setup have not been fully verified.

## Project layout

- `src/` contains the application, simulation, backend adapters, and data models.
- `locales/` contains Fluent localization messages.
- `python/` contains the PySCF worker.
- `artifacts/validation/` contains historical screening output, not scientific validation.

The periodic data generation and provenance are documented in `src/data/generate_periodic_data.py` and `src/data/provenance.rs`.

## License

This project is licensed under the GNU General Public License, version 2 only (GPL-2.0-only). See [LICENSE](LICENSE). Third-party components and data may have their own license terms; review their provenance before redistribution.
