//! Blocking subprocess adapter for the pinned native `xtb` executable.
//!
//! This adapter is specifically for the official native `xtb` 6.8.0 executable
//! using GFN2-xTB. It does not invoke `--tblite`, is not an xtb-python adapter,
//! and must not be treated as evidence about any other member of the xTB family.
//!
//! xtb 6.8.0's `xtbout.json` does not contain the nuclear gradient, Wiberg bond
//! orders, or a machine-readable convergence flag for native xTB calculations.
//! The adapter therefore combines the JSON metadata with the documented
//! Turbomole-format `gradient` file, the sparse `wbo` file, and one conservative
//! stdout convergence sentence. The text-file and stdout parsers are deliberately
//! strict about dimensions because they are inherently more fragile than JSON.
//! In particular, native xtb's `wbo` output is thresholded and sparse. Omitted
//! off-diagonal values are not necessarily zero, so they are never materialized
//! as fabricated zeros. The adapter preserves exactly the printed strict
//! upper-triangular pairs together with the signed 0.1 omission upper bound as
//! typed sparse bond-order evidence. Because the pinned native writer prints
//! only values strictly greater than 0.1, an explicitly printed row at or below
//! that boundary is inconsistent with the pinned output contract and is rejected
//! as invalid output; the signed omission bound itself applies only to omitted
//! pairs.

use std::collections::HashSet;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use directories::BaseDirs;
use serde_json::Value;

use crate::backend::element_support::{
    XTB_F_IN_CORE_EXCLUSION_REASON, XTB_GFN2_MAX_ATOMIC_NUMBER, XTB_Z_RANGE_EXCLUSION_REASON,
    xtb_z_is_f_in_core_excluded,
};
use crate::backend::process::{CompletedProcess, run_process_with_input};
use crate::backend::{
    BackendDescriptor, BackendError, BackendKind, BondOrderEvidence, QuantumBackend,
    SinglePointOutput, SinglePointRequest, SparseBondOrderEntry, SparseBondOrderReport,
    validate_no_exactly_coincident_nuclei, validated_xtb_family_gfn2_solvation,
};
use crate::domain::{ImplicitSolvation, ImplicitSolvationModel};

/// Environment variable taking precedence over PATH and the staged installation.
pub const XTB_EXECUTABLE_ENV: &str = "INTERACTIVE_QC_XTB_EXE";

/// Exact native xtb release supported by this adapter.
pub const XTB_PINNED_VERSION: &str = "6.8.0";

/// Method requested for every calculation performed by this adapter.
pub const XTB_METHOD_NAME: &str = "GFN2-xTB";

/// Explicit wall-clock limit for one single-point subprocess.
pub const XTB_SINGLE_POINT_TIMEOUT_SECONDS: u64 = 120;

/// xtb 6.8.0's documented SCC accuracy default for the single-point mode used
/// by this adapter. The adapter leaves `--acc` absent unless explicitly
/// configured, so this value is the effective pinned default rather than a new
/// adapter-imposed numerical policy.
pub const XTB_DEFAULT_ACCURACY: f64 = 1.0;

/// Tightest SCC accuracy value that pinned native xtb 6.8.0 applies exactly.
///
/// The executable silently resets smaller positive values to 0.0001. The
/// adapter rejects them instead of letting requested and effective provenance
/// diverge.
pub const XTB_EFFECTIVE_ACCURACY_MIN: f64 = 1.0e-4;

/// Loosest SCC accuracy value that pinned native xtb 6.8.0 applies exactly.
///
/// The executable silently resets larger positive values to 1000. The adapter
/// rejects them instead of letting requested and effective provenance diverge.
pub const XTB_EFFECTIVE_ACCURACY_MAX: f64 = 1.0e3;

/// xtb 6.8.0's documented default electronic temperature in kelvin.
///
/// The adapter leaves `--etemp` absent unless explicitly configured, so this
/// value is the effective pinned default rather than a new adapter-imposed
/// numerical policy.
pub const XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN: f64 = 300.0;

/// Largest value accepted for the explicit `--parallel` thread count.
///
/// xtb parses this CLI value into a default Fortran integer and passes it to
/// OpenMP's signed-int thread-count API. This bound is representational, not a
/// claim that a machine can usefully schedule that many threads.
pub const XTB_MAX_PARALLEL_THREADS: u32 = i32::MAX as u32;

const XTB_PROBE_TIMEOUT_SECONDS: u64 = 10;
const PINNED_INSTALL_DIRECTORY: &str = "xtb-6.8.0";
const INPUT_FILE_NAME: &str = "input.xyz";
const XTBJSON_FILE_NAME: &str = "xtbout.json";
const GRADIENT_FILE_NAME: &str = "gradient";
const WBO_FILE_NAME: &str = "wbo";
const SCC_NOT_CONVERGED_FILE_NAME: &str = ".sccnotconverged";
const XYZ_COMMENT: &str = "interactive-qc GFN2-xTB single point; coordinates in angstrom";
const CAPTURE_TAIL_CHARS: usize = 1200;
const JSON_GRADIENT_ENERGY_TOLERANCE_EH: f64 = 2.0e-8;

/// Native xtb 6.8.0's sparse `wbo` output uses 0.1 as the signed omission upper
/// bound. Consequently an omitted pair is known only to have a bond order less
/// than or equal to this bound; it is not known to be zero and may even be
/// negative. The bound describes omission semantics only. It is not a scientific
/// validity floor for bond orders in general, but the pinned native writer emits
/// explicit rows only when their value is strictly greater than this threshold:
/// `main_property` calls `print_wbofile(..., 0.1_wp)`, and that writer emits a
/// row only under `wbo(j, i) > thr`. This adapter therefore treats a printed row
/// at or below the threshold as inconsistent with the pinned output contract
/// rather than silently accepting evidence the pinned executable cannot
/// legitimately emit.
const XTB_WBO_OMISSION_UPPER_BOUND: f64 = 0.1;

/// Ångström-to-bohr factor used internally by xtb 6.8.0. In the pinned source
/// (`src/mctc/convert.f90`, commit 4b8c987) `autoaa` is
/// 0.529177210904492434 Å and `aatoau = 1/autoaa`.
const XTB68_ANGSTROM_TO_BOHR: f64 = 1.8897261246204404;

/// Absolute tolerance for cross-validating coordinates echoed in the
/// Turbomole-format `gradient` file. The file prints about 14 decimal places;
/// this tolerance is far above that representation error but far below the
/// roughly 89% discrepancy that using angstroms as bohr would cause.
const GRADIENT_COORDINATE_TOLERANCE_BOHR: f64 = 1.0e-7;

// Native xTB's GFN parameter sets cover elements through radon, but this
// adapter further rejects Ce-Yb below: xTB's f-in-core approximation makes
// the requested total physical spin multiplicity ambiguous for partially
// occupied implicit 4f shells. Extending the element list silently would be
// scientifically wrong: the real 6.8.0 executable was observed to segfault
// for francium rather than producing a clean rejection.
//
// The table length is the shared `XTB_GFN2_MAX_ATOMIC_NUMBER` constant, so
// the input-validation range rejection and the per-element verdict query in
// `crate::backend::element_support` cannot drift apart: changing one side
// without the other is a compile error here.
const ELEMENT_SYMBOLS_Z1_TO_Z86: [&str; XTB_GFN2_MAX_ATOMIC_NUMBER as usize] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn",
];

/// Neutral-atom electron count in xTB 6.8.0's explicitly represented valence
/// space, indexed by Z-1. This is not the physical all-electron count. The
/// values follow the pinned executable's `ncore` table in `src/type/molecule.f90`:
/// the d10 shells of Zn, Cd and Hg are in the effective core (hence valence
/// count 2), and GFN2-xTB's f-in-core lanthanide treatment assigns La-Lu three
/// explicit valence electrons. The table was also cross-checked against the
/// pinned executable's `# electrons` report for every neutral atom H-Rn.
const GFN2_XTB68_VALENCE_ELECTRONS_Z1_TO_Z86: [u16; XTB_GFN2_MAX_ATOMIC_NUMBER as usize] = [
    1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3,
    4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8,
];

/// Immutable snapshot of the numerical execution settings explicit at this adapter boundary.
///
/// Accuracy and electronic temperature have documented xtb defaults, so the
/// snapshot reports those effective values even when the corresponding CLI flag
/// is absent. The explicitness flags distinguish that pinned-default behavior
/// from a caller override. The parallel-thread count is `None` when the adapter
/// deliberately leaves xtb's OpenMP/runtime default unpinned; unlike the other
/// two values there is no single version-fixed numeric default to report. This
/// is the adapter-exposed subset useful to validation harnesses, not a claim
/// that every numerically relevant detail inside xtb, OpenMP, BLAS/LAPACK, or
/// the operating system has been captured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XtbNumericalSettings {
    accuracy: f64,
    accuracy_explicit: bool,
    parallel_threads: Option<u32>,
    electronic_temperature_kelvin: f64,
    electronic_temperature_explicit: bool,
}

impl XtbNumericalSettings {
    /// Effective SCC accuracy level used by xtb.
    ///
    /// Smaller values are tighter in xtb's convention. When
    /// [`Self::accuracy_is_explicit`] is false this is the documented pinned
    /// default, not a hidden adapter override.
    pub const fn accuracy(self) -> f64 {
        self.accuracy
    }

    /// Whether the effective accuracy was explicitly passed with `--acc`.
    pub const fn accuracy_is_explicit(self) -> bool {
        self.accuracy_explicit
    }

    /// Explicit parallel-thread count passed with `--parallel`, or `None` when
    /// threading is deliberately left to xtb/OpenMP runtime defaults.
    pub const fn parallel_threads(self) -> Option<u32> {
        self.parallel_threads
    }

    /// Effective electronic temperature in kelvin.
    ///
    /// When [`Self::electronic_temperature_is_explicit`] is false this is the
    /// documented pinned default, not a hidden adapter override.
    pub const fn electronic_temperature_kelvin(self) -> f64 {
        self.electronic_temperature_kelvin
    }

    /// Whether the effective electronic temperature was explicitly passed with
    /// `--etemp`.
    pub const fn electronic_temperature_is_explicit(self) -> bool {
        self.electronic_temperature_explicit
    }
}

impl Default for XtbNumericalSettings {
    /// Settings corresponding exactly to the adapter's historical CLI behavior:
    /// no `--acc`, no `--parallel`, and no `--etemp` are passed.
    fn default() -> Self {
        Self {
            accuracy: XTB_DEFAULT_ACCURACY,
            accuracy_explicit: false,
            parallel_threads: None,
            electronic_temperature_kelvin: XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN,
            electronic_temperature_explicit: false,
        }
    }
}

fn validate_accuracy(accuracy: f64) -> Result<(), BackendError> {
    if !accuracy.is_finite() || accuracy <= 0.0 {
        return Err(BackendError::Adapter(format!(
            "xtb SCC accuracy {accuracy} must be finite and positive"
        )));
    }
    if !(XTB_EFFECTIVE_ACCURACY_MIN..=XTB_EFFECTIVE_ACCURACY_MAX).contains(&accuracy) {
        return Err(BackendError::Adapter(format!(
            "xtb SCC accuracy {accuracy} is outside the exactly configurable range {XTB_EFFECTIVE_ACCURACY_MIN}..={XTB_EFFECTIVE_ACCURACY_MAX} for pinned native xtb {XTB_PINNED_VERSION}; the executable silently clamps values outside that interval, so accepting them would make numerical provenance ambiguous"
        )));
    }
    Ok(())
}

fn validate_parallel_threads(parallel_threads: u32) -> Result<(), BackendError> {
    if parallel_threads == 0 || parallel_threads > XTB_MAX_PARALLEL_THREADS {
        return Err(BackendError::Adapter(format!(
            "xtb parallel-thread count {parallel_threads} is outside the representable positive range 1..={XTB_MAX_PARALLEL_THREADS}"
        )));
    }
    Ok(())
}

fn validate_electronic_temperature(temperature_kelvin: f64) -> Result<(), BackendError> {
    if !temperature_kelvin.is_finite() || temperature_kelvin <= 0.0 {
        return Err(BackendError::Adapter(format!(
            "xtb electronic temperature {temperature_kelvin} K must be finite and positive"
        )));
    }
    Ok(())
}

/// Explicit immutable configuration for a [`XtbBackend`].
///
/// Construct with [`XtbConfig::new`]. The default configuration reproduces the
/// adapter's historical behavior exactly: no optional numerical CLI flags are
/// passed. Validated consuming builder methods make individual overrides
/// explicit. The method remains fixed to native GFN2-xTB and is not runtime
/// free-form configurable.
#[derive(Clone, Debug, PartialEq)]
pub struct XtbConfig {
    executable: PathBuf,
    numerical_settings: XtbNumericalSettings,
}

impl XtbConfig {
    /// Constructs default explicit configuration for an xtb executable path.
    ///
    /// The path is not required to exist at construction time; probe and
    /// calculation report honest availability errors. No numerical CLI overrides
    /// are enabled by this constructor.
    pub fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
            numerical_settings: XtbNumericalSettings::default(),
        }
    }

    /// Executable path used by this adapter.
    pub fn executable(&self) -> &Path {
        &self.executable
    }

    /// Effective numerical execution settings represented by this configuration.
    ///
    /// The returned snapshot distinguishes documented xtb defaults from explicit
    /// overrides. It is the adapter-exposed subset only, not a complete xtb or
    /// math-library settings inventory.
    pub const fn numerical_settings(&self) -> XtbNumericalSettings {
        self.numerical_settings
    }

    /// Explicitly sets xtb's SCC accuracy level passed as `--acc REAL`.
    ///
    /// Values must be finite, positive, and inside the inclusive pinned range
    /// [`XTB_EFFECTIVE_ACCURACY_MIN`]..=[`XTB_EFFECTIVE_ACCURACY_MAX`]. xtb
    /// silently clamps positive values outside that interval; rejecting them
    /// here keeps requested and effective numerical provenance aligned.
    pub fn with_accuracy(mut self, accuracy: f64) -> Result<Self, BackendError> {
        validate_accuracy(accuracy)?;
        self.numerical_settings.accuracy = accuracy;
        self.numerical_settings.accuracy_explicit = true;
        Ok(self)
    }

    /// Explicitly sets the parallel-thread count passed as `--parallel INT`.
    ///
    /// In addition to the CLI flag, the child process environment explicitly
    /// propagates the same count through `OMP_NUM_THREADS`,
    /// `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` so an ambient math-library
    /// setting cannot silently defeat the requested count in those runtimes.
    /// This is a resource/configuration control, not proof of actual OS
    /// scheduling or of every thread created inside library code.
    pub fn with_parallel_threads(mut self, parallel_threads: u32) -> Result<Self, BackendError> {
        validate_parallel_threads(parallel_threads)?;
        self.numerical_settings.parallel_threads = Some(parallel_threads);
        Ok(self)
    }

    /// Explicitly sets xtb's electronic temperature in kelvin passed as
    /// `--etemp REAL`.
    ///
    /// xtb documents this as a kelvin-valued Fermi-smearing temperature. The
    /// adapter implements it only for finite positive values rather than
    /// passing nonphysical zero/negative or nonfinite values through to the
    /// executable.
    pub fn with_electronic_temperature_kelvin(
        mut self,
        temperature_kelvin: f64,
    ) -> Result<Self, BackendError> {
        validate_electronic_temperature(temperature_kelvin)?;
        self.numerical_settings.electronic_temperature_kelvin = temperature_kelvin;
        self.numerical_settings.electronic_temperature_explicit = true;
        Ok(self)
    }
}

const XTB_THREAD_ENV_VARIABLES: [&str; 3] =
    ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"];

fn configured_numerical_provenance(settings: XtbNumericalSettings) -> String {
    let accuracy_source = if settings.accuracy_is_explicit() {
        "explicit --acc"
    } else {
        "effective xtb default; --acc not supplied"
    };
    let parallel_description = match settings.parallel_threads() {
        Some(threads) => format!(
            "{threads} (explicit --parallel; OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, and MKL_NUM_THREADS are also set to {threads} for the child)"
        ),
        None => "unpinned xtb/OpenMP runtime default (--parallel not supplied; threading environment is inherited unchanged)".to_owned(),
    };
    let temperature_source = if settings.electronic_temperature_is_explicit() {
        "explicit --etemp"
    } else {
        "effective xtb default; --etemp not supplied"
    };

    format!(
        "configured numerics (adapter-exposed subset, not a complete inventory of xtb, math-library, or operating-system numerical settings): scc accuracy={} ({}), parallel threads={}, electronic temperature={} K ({})",
        settings.accuracy(),
        accuracy_source,
        parallel_description,
        settings.electronic_temperature_kelvin(),
        temperature_source
    )
}

/// Native-executable implementation provenance. xtb can optionally delegate some
/// xTB calculations to tblite, but this adapter never passes `--tblite`.
fn native_method_provenance(version: &str) -> String {
    format!("native xtb {version} executable (not tblite or xtb-python)")
}

fn native_method_and_numerics_provenance(version: &str, settings: XtbNumericalSettings) -> String {
    format!(
        "{}; {}",
        native_method_provenance(version),
        configured_numerical_provenance(settings)
    )
}

/// Blocking worker-thread backend for the official native `xtb` executable.
///
/// Construct with [`XtbBackend::new`] or [`XtbBackend::discover`] for normal
/// default discovery, [`XtbBackend::discover_with`] for discovery plus explicit
/// numerical overrides, or [`XtbBackend::from_config`]/
/// [`XtbBackend::from_executable`] for tests and explicitly managed
/// installations. Construction does not claim availability; [`QuantumBackend::probe`]
/// executes the real program and validates the pinned version.
pub struct XtbBackend {
    config: XtbConfig,
    timeout: Duration,
}

impl XtbBackend {
    /// Discovers the configured native xtb executable.
    ///
    /// Discovery order is (1) a non-empty authoritative `INTERACTIVE_QC_XTB_EXE`,
    /// (2) `xtb`/`xtb.exe` in PATH order, and (3) the documented per-user
    /// staged installation below `<local application data>/interactive-qc/backends/xtb-6.8.0`.
    /// A discovered file is only a candidate until [`QuantumBackend::probe`]
    /// executes it and checks the exact version; even a successful probe is not
    /// scientific validation of xTB for a particular system. There is no fallback
    /// to PySCF or to any other quantum backend.
    pub fn new() -> Result<Self, BackendError> {
        Self::discover()
    }

    /// Discovers the configured native xtb executable with default numerical behavior.
    pub fn discover() -> Result<Self, BackendError> {
        Ok(Self::from_config(XtbConfig::new(discover_executable()?)))
    }

    /// Discovers the executable exactly as [`Self::discover`], then applies
    /// caller-supplied numerical configuration overrides.
    ///
    /// The closure receives the fully discovered [`XtbConfig`], so validation
    /// or screening callers do not need to reimplement executable discovery.
    /// It must preserve the discovered executable path; fully explicit
    /// non-discovered execution is available through [`Self::from_config`].
    /// This constructor never probes xtb: availability is still established
    /// only by [`QuantumBackend::probe`] or a calculation. [`Self::discover`]
    /// remains the exact default path and passes no optional numerical flags;
    /// callers that choose this override path must preserve the explicitness
    /// provenance reported by the numerical settings they construct.
    pub fn discover_with<F>(overrides: F) -> Result<Self, BackendError>
    where
        F: FnOnce(XtbConfig) -> Result<XtbConfig, BackendError>,
    {
        let discovered = XtbConfig::new(discover_executable()?);
        Ok(Self::from_config(apply_discovered_config_overrides(
            discovered, overrides,
        )?))
    }

    /// Constructs an adapter from fully explicit configuration.
    pub fn from_config(config: XtbConfig) -> Self {
        Self {
            config,
            timeout: Duration::from_secs(XTB_SINGLE_POINT_TIMEOUT_SECONDS),
        }
    }

    /// Constructs a default-behavior adapter for an explicitly supplied executable path.
    ///
    /// The path is not required to exist at construction time so tests can create
    /// fixtures independently. Probe and calculation return honest `Unavailable`
    /// errors if it is absent, not a file, or not executable. Use
    /// [`XtbBackend::from_config`] when explicit numerical overrides are needed.
    pub fn from_executable(executable: impl Into<PathBuf>) -> Self {
        Self::from_config(XtbConfig::new(executable))
    }

    /// Immutable adapter configuration.
    pub const fn config(&self) -> &XtbConfig {
        &self.config
    }

    /// Effective numerical execution settings represented by this adapter.
    ///
    /// This convenience snapshot is identical to
    /// `self.config().numerical_settings()` and reflects constructor-time
    /// overrides rather than hardcoded production defaults.
    pub const fn numerical_settings(&self) -> XtbNumericalSettings {
        self.config.numerical_settings()
    }

    /// Executable path used by this adapter.
    pub fn executable(&self) -> &Path {
        self.config.executable()
    }

    /// Explicit single-point subprocess timeout.
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }

    fn ensure_executable_available(&self) -> Result<(), BackendError> {
        let executable = self.config.executable();
        if let Some(problem) = executable_path_problem(executable) {
            return Err(BackendError::Unavailable(format!(
                "native xtb executable `{}` is unavailable: {problem}; expected the pinned native xtb {} executable",
                executable.display(),
                XTB_PINNED_VERSION
            )));
        }
        Ok(())
    }
}

impl QuantumBackend for XtbBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Xtb
    }

    fn probe(&self) -> Result<BackendDescriptor, BackendError> {
        self.ensure_executable_available()?;

        let probe_workdir = tempfile::tempdir().map_err(|error| {
            BackendError::Process(format!(
                "could not create temporary directory for native xtb probe: {error}"
            ))
        })?;
        let mut command = Command::new(command_program(self.config.executable()));
        apply_parallel_thread_env(&mut command, self.numerical_settings());
        command.current_dir(probe_workdir.path()).arg("--version");
        let cancel = AtomicBool::new(false);
        let completion = run_process_with_input(
            &mut command,
            None,
            Duration::from_secs(XTB_PROBE_TIMEOUT_SECONDS),
            &cancel,
        )?;

        if !completion.success() {
            return Err(BackendError::Unavailable(format!(
                "native xtb probe `xtb --version` exited with {}{}",
                completion.status(),
                process_diagnostic_suffix(&completion)
            )));
        }

        let Some(version) = parse_xtb_version_banner(completion.stdout()) else {
            return Err(BackendError::Unavailable(format!(
                "could not identify a conservative `xtb version {}` line in native xtb probe output{}",
                XTB_PINNED_VERSION,
                process_diagnostic_suffix(&completion)
            )));
        };

        if version != XTB_PINNED_VERSION {
            return Err(BackendError::Unavailable(format!(
                "native xtb version mismatch: expected exactly {}, found {version}; this adapter is pinned to the official native xtb {} executable{}",
                XTB_PINNED_VERSION,
                XTB_PINNED_VERSION,
                process_diagnostic_suffix(&completion)
            )));
        }

        Ok(BackendDescriptor::new(
            BackendKind::Xtb,
            Some(version.clone()),
            XTB_METHOD_NAME,
            Some(native_method_and_numerics_provenance(
                &version,
                self.numerical_settings(),
            )),
            Some(self.config.executable().to_path_buf()),
        ))
    }

    fn calculate_single_point(
        &self,
        request: &SinglePointRequest,
        cancel: &AtomicBool,
    ) -> Result<SinglePointOutput, BackendError> {
        check_cancel(cancel)?;
        let validated = validate_request(request)?;
        self.ensure_executable_available()?;

        let xyz = serialize_validated_xyz(request);
        let workdir = tempfile::tempdir().map_err(|error| {
            BackendError::Process(format!(
                "could not create per-call native xtb temporary directory: {error}"
            ))
        })?;
        let input_path = workdir.path().join(INPUT_FILE_NAME);
        fs::write(&input_path, xyz).map_err(|error| {
            BackendError::Process(format!(
                "could not write per-call native xtb XYZ input `{}`: {error}",
                input_path.display()
            ))
        })?;

        let mut command = build_single_point_command(
            self.config.executable(),
            workdir.path(),
            request.total_charge_e(),
            validated.unpaired_electrons,
            self.numerical_settings(),
            validated.implicit_solvation,
        );
        let completion = run_process_with_input(&mut command, None, self.timeout, cancel)?;
        check_cancel(cancel)?;

        let convergence = inspect_convergence(completion.stdout());
        let not_converged_marker = workdir.path().join(SCC_NOT_CONVERGED_FILE_NAME).exists();
        if not_converged_marker || matches!(convergence, ConvergenceEvidence::Failed(_)) {
            let evidence = match convergence {
                ConvergenceEvidence::Failed(line) => line,
                _ => format!("`{SCC_NOT_CONVERGED_FILE_NAME}` marker was written"),
            };
            return Err(BackendError::NonConverged(format!(
                "native xtb SCC did not converge ({evidence}){}",
                process_diagnostic_suffix(&completion)
            )));
        }

        if !completion.success() {
            return Err(BackendError::BackendFailed(format!(
                "native xtb exited with {} before producing a validated result{}",
                completion.status(),
                process_diagnostic_suffix(&completion)
            )));
        }

        let parsed = match parse_output_files(
            workdir.path(),
            &validated,
            completion.stdout(),
            completion.stderr(),
        ) {
            Ok(parsed) => parsed,
            Err(error) => return Err(attach_process_diagnostics(error, &completion)),
        };
        check_cancel(cancel)?;

        let bond_order_diagnostic = if parsed.bond_order_evidence.is_some() {
            if parsed.wbo_printed_pair_count == parsed.wbo_required_pair_count {
                format!(
                    "bond orders: complete sparse WBO report ({}/{} off-diagonal atom pairs); omitted-pair handling is vacuous and diagonal entries are not file evidence",
                    parsed.wbo_printed_pair_count, parsed.wbo_required_pair_count
                )
            } else {
                format!(
                    "bond orders: sparse WBO report ({}/{} off-diagonal atom pairs) from native xtb {}; explicitly printed pairs are preserved exactly, omitted pairs are known only to be <= 0.10 as signed values and were not fabricated as zero",
                    parsed.wbo_printed_pair_count,
                    parsed.wbo_required_pair_count,
                    XTB_PINNED_VERSION
                )
            }
        } else {
            format!(
                "bond orders unavailable: native xtb {} did not write `wbo` for this one-atom calculation; no off-diagonal atom pairs exist, but an absent file is not an explicitly empty complete sparse report, so no bond-order evidence was materialized",
                XTB_PINNED_VERSION
            )
        };
        let mut diagnostics = vec![
            format!(
                "implementation: {}",
                native_method_provenance(&parsed.backend_version)
            ),
            configured_numerical_provenance(self.numerical_settings()),
            format!(
                "electronic input provenance: total charge {} e and total spin multiplicity {} came from the authoritative request; xtb `--chrg` was exactly the total charge and `--uhf` was derived exactly as M-1 = {}, not configured independently",
                request.total_charge_e(),
                request.multiplicity(),
                validated.unpaired_electrons
            ),
            format!("scf convergence: {}", parsed.convergence_evidence),
            "termination: normal termination of xtb reported".to_owned(),
            format!(
                "process: exited with {} in {:.3} s",
                completion.status(),
                completion.elapsed().as_secs_f64()
            ),
            format!(
                "xtb electron count: {} (xTB explicit valence-electron convention)",
                parsed.xtb_electron_count
            ),
            bond_order_diagnostic,
            capture_diagnostic("stdout tail", completion.stdout()),
            capture_diagnostic("stderr tail", completion.stderr()),
        ];
        if let Some(solvation) = validated.implicit_solvation {
            diagnostics.push(format!(
                "solvation input provenance: model `{}` and canonical solvent `{}` came from the authoritative request; xtb argv tokens `--{} {}` were appended after `--norestart` with no STATE token, selecting xtb's default gsolv reference state. No gas-phase or substitute-solvent fallback was used",
                solvation.model().identifier(),
                solvation.solvent().identifier(),
                solvation.model().identifier(),
                solvation.solvent().identifier()
            ));
        }
        if validated.unpaired_electrons > 0 {
            diagnostics.push(
                "open-shell note: native GFN2-xTB uses restricted open-shell occupations without spin-polarization energy terms; this is not spGFN2-xTB and spin-state splittings are not spin-polarized results"
                    .to_owned(),
            );
        }
        if request
            .atoms()
            .iter()
            .any(|atom| matches!(atom.atomic_number(), 57 | 71))
        {
            diagnostics.push(
                "lanthanide note: La/Lu are calculated with GFN2-xTB's f-in-core three-valence-electron representation; Ce-Yb are rejected because partially occupied implicit 4f shells have no unambiguous total-spin mapping at this interface"
                    .to_owned(),
            );
        }
        diagnostics.shrink_to_fit();

        let output = SinglePointOutput::new(
            parsed.energy_hartree,
            parsed.gradient_hartree_per_bohr,
            parsed.bond_order_evidence,
            true,
            Some(parsed.backend_version.clone()),
            XTB_METHOD_NAME,
            Some(native_method_and_numerics_provenance(
                &parsed.backend_version,
                self.numerical_settings(),
            )),
            diagnostics,
        );
        if let Err(error) = output.validate_for_atom_count(request.atoms().len()) {
            return Err(attach_process_diagnostics(error, &completion));
        }
        check_cancel(cancel)?;
        Ok(output)
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), BackendError> {
    if cancel.load(Ordering::Relaxed) {
        Err(BackendError::Cancelled)
    } else {
        Ok(())
    }
}

fn xtb_executable_name() -> &'static str {
    if cfg!(windows) { "xtb.exe" } else { "xtb" }
}

/// Documented per-user staged installation roots.
///
/// On Windows `BaseDirs::data_local_dir()` is `%LOCALAPPDATA%`, making the
/// primary root `%LOCALAPPDATA%\\interactive-qc\\backends\\xtb-6.8.0`; this is the
/// location of the owner-staged official Windows archive. On Unix-like systems
/// it is the platform local-data directory with the same `interactive-qc/backends`
/// suffix. This path is a discovery fallback only: finding a file there is not
/// availability or scientific-validation evidence until `probe()` executes it.
fn staged_install_roots() -> Vec<PathBuf> {
    BaseDirs::new()
        .map(|dirs| {
            vec![
                dirs.data_local_dir()
                    .join("interactive-qc")
                    .join("backends")
                    .join(PINNED_INSTALL_DIRECTORY),
            ]
        })
        .unwrap_or_default()
}

/// Executable candidates in exact PATH entry order. This function only
/// constructs candidates; it does not use a shell or invoke PATH lookup with
/// string interpolation.
fn path_executable_candidates(path_value: Option<&OsStr>) -> Vec<PathBuf> {
    path_value
        .map(|value| {
            env::split_paths(value)
                .map(|directory| directory.join(xtb_executable_name()))
                .collect()
        })
        .unwrap_or_default()
}

fn first_usable_executable(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates
        .iter()
        .find(|candidate| executable_path_problem(candidate).is_none())
        .cloned()
}

/// Candidate executable layouts below the pinned installation root.
///
/// The prescribed normalized layout is `bin/xtb.exe` on Windows and `bin/xtb`
/// elsewhere. The official 6.8.0 zip observed on Windows actually unpacks those
/// files under a top-level `stage/` directory; that raw archive layout is checked
/// second so a normalized `bin/` installation always wins.
fn archive_layout_candidates(root: &Path) -> Vec<PathBuf> {
    let executable = xtb_executable_name();
    vec![
        root.join("bin").join(executable),
        root.join("stage").join("bin").join(executable),
    ]
}

fn executable_path_problem(path: &Path) -> Option<String> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Some("path does not exist".to_owned());
        }
        Err(error) => return Some(format!("metadata cannot be read: {error}")),
    };
    if !metadata.is_file() {
        return Some("path is not a regular file".to_owned());
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o111 == 0 {
            return Some("file has no executable permission bit".to_owned());
        }
    }

    None
}

/// Discovery implementation with injectable environment values and staged
/// roots. Keeping this pure apart from filesystem metadata lets unit tests
/// verify precedence without mutating process-wide environment variables.
fn discover_executable_from_values(
    configured: Option<&OsStr>,
    path_value: Option<&OsStr>,
    staged_roots: &[PathBuf],
) -> Result<PathBuf, BackendError> {
    if let Some(value) = configured
        && !value.is_empty()
    {
        let path = PathBuf::from(value);
        if let Some(problem) = executable_path_problem(&path) {
            return Err(BackendError::Unavailable(format!(
                "{XTB_EXECUTABLE_ENV} points to `{}`, but {problem}; because an explicit override is authoritative, neither PATH nor the staged fallback was tried",
                path.display()
            )));
        }
        return Ok(path);
    }

    let path_candidates = path_executable_candidates(path_value);
    if let Some(path) = first_usable_executable(&path_candidates) {
        return Ok(path);
    }

    let staged_candidates: Vec<PathBuf> = staged_roots
        .iter()
        .flat_map(|root| archive_layout_candidates(root))
        .collect();
    if let Some(path) = first_usable_executable(&staged_candidates) {
        return Ok(path);
    }

    for root in staged_roots {
        if let Some(path) = root.parent().and_then(|parent| {
            super::manage::launcher_install(parent, super::manage::ManagedComponent::Xtb)
        }) {
            return Ok(path);
        }
    }
    let staged_description = if staged_candidates.is_empty() {
        "no platform local-data directory was available for the staged fallback".to_owned()
    } else {
        format!(
            "staged fallback candidates [{}] were absent or not executable",
            staged_candidates
                .iter()
                .map(|path| format!("`{}`", path.display()))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    Err(BackendError::Unavailable(format!(
        "native xtb {} executable was not found in {} PATH candidate location(s), and {staged_description}; set {} to the official native xtb executable or place it on PATH. No PySCF or other-backend fallback was attempted",
        XTB_PINNED_VERSION,
        path_candidates.len(),
        XTB_EXECUTABLE_ENV
    )))
}

fn discover_executable() -> Result<PathBuf, BackendError> {
    let staged_roots = staged_install_roots();
    discover_executable_from_values(
        env::var_os(XTB_EXECUTABLE_ENV).as_deref(),
        env::var_os("PATH").as_deref(),
        &staged_roots,
    )
}

fn apply_discovered_config_overrides<F>(
    discovered: XtbConfig,
    overrides: F,
) -> Result<XtbConfig, BackendError>
where
    F: FnOnce(XtbConfig) -> Result<XtbConfig, BackendError>,
{
    let discovered_executable = discovered.executable().to_path_buf();
    let configured = overrides(discovered)?;
    if configured.executable() != discovered_executable.as_path() {
        return Err(BackendError::Adapter(
            "xtb discovery overrides must preserve the discovered executable path; use XtbBackend::from_config for fully explicit non-discovered paths"
                .to_owned(),
        ));
    }
    Ok(configured)
}

fn canonical_symbol(z: u16) -> Option<&'static str> {
    usize::from(z)
        .checked_sub(1)
        .and_then(|index| ELEMENT_SYMBOLS_Z1_TO_Z86.get(index))
        .copied()
}

fn gfn2_valence_electron_count(z: u16) -> Option<u16> {
    usize::from(z)
        .checked_sub(1)
        .and_then(|index| GFN2_XTB68_VALENCE_ELECTRONS_Z1_TO_Z86.get(index))
        .copied()
}

#[derive(Debug)]
struct ValidatedInput {
    unpaired_electrons: u32,
    element_symbols: Vec<&'static str>,
    positions_bohr: Vec<[f64; 3]>,
    xtb_valence_electron_count: u64,
    implicit_solvation: Option<ImplicitSolvation>,
}

fn validate_request(request: &SinglePointRequest) -> Result<ValidatedInput, BackendError> {
    if request.atoms().is_empty() {
        return Err(BackendError::UnsupportedScene(
            "native xtb requires a non-empty molecular system".to_owned(),
        ));
    }
    validate_no_exactly_coincident_nuclei(request.atoms())?;
    let implicit_solvation = validated_xtb_family_gfn2_solvation(
        request.solvation_environment(),
        &format!("native xtb {XTB_PINNED_VERSION}"),
    )?;

    let mut nuclear_charge = 0_i128;
    let mut neutral_valence_electrons = 0_i128;
    let mut element_symbols = Vec::with_capacity(request.atoms().len());
    let mut positions_bohr = Vec::with_capacity(request.atoms().len());
    for (index, atom) in request.atoms().iter().enumerate() {
        let z = atom.atomic_number();
        let Some(canonical) = canonical_symbol(z) else {
            // Shared exact reason clause: `element_backend_verdict` exposes the
            // same static exclusion, and the consistency tests below require
            // the two to agree for every atomic number.
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) has atomic number Z={z}; {XTB_Z_RANGE_EXCLUSION_REASON}",
                index + 1,
                atom.atom_id()
            )));
        };
        if atom.element_symbol() != canonical {
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) has element symbol `{}` but atomic number Z={z} (`{canonical}`); the nuclear identity passed to native xtb would be ambiguous",
                index + 1,
                atom.atom_id(),
                atom.element_symbol()
            )));
        }
        if xtb_z_is_f_in_core_excluded(z) {
            // Shared exact reason clause and shared range predicate: this is
            // the same static exclusion `element_backend_verdict` reports.
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) is {canonical} (Z={z}); {XTB_F_IN_CORE_EXCLUSION_REASON}",
                index + 1,
                atom.atom_id()
            )));
        }
        let valence_count = gfn2_valence_electron_count(z).ok_or_else(|| {
            BackendError::Adapter(format!(
                "element symbol table and GFN2 valence-electron table disagree at Z={z}"
            ))
        })?;
        element_symbols.push(canonical);
        let position_bohr = atom
            .position_array_angstrom()
            .map(|component| component * XTB68_ANGSTROM_TO_BOHR);
        if position_bohr.iter().any(|component| !component.is_finite()) {
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) coordinates are finite in angstroms but overflow when converted to xtb's bohr units",
                index + 1,
                atom.atom_id()
            )));
        }
        positions_bohr.push(position_bohr);
        nuclear_charge += i128::from(z);
        neutral_valence_electrons += i128::from(valence_count);
    }

    let electron_count_i128 = nuclear_charge - i128::from(request.total_charge_e());
    if electron_count_i128 <= 0 {
        return Err(BackendError::UnsupportedScene(format!(
            "total charge {} e together with nuclear charge {} gives {electron_count_i128} physical electrons; native xtb requires at least one electron",
            request.total_charge_e(),
            nuclear_charge
        )));
    }
    let physical_electron_count = u64::try_from(electron_count_i128).map_err(|_| {
        BackendError::UnsupportedScene(format!(
            "physical electron count {electron_count_i128} is outside the adapter's representable range"
        ))
    })?;

    // xtb's `--chrg` is a total molecular charge, but its reported electron
    // count is the number in its explicitly represented valence space. This is
    // deliberately different from the domain model's physical all-electron
    // count (neutral water: 8 in xtb versus 10 physically). Validate both so a
    // sign error or an impossible ionization cannot be mistaken for a result.
    let xtb_valence_count_i128 = neutral_valence_electrons - i128::from(request.total_charge_e());
    if xtb_valence_count_i128 <= 0 {
        return Err(BackendError::UnsupportedScene(format!(
            "total charge {} e leaves {xtb_valence_count_i128} electrons in xtb's explicit GFN2 valence space (neutral-atom count {}); this ionic state is outside the valence method",
            request.total_charge_e(),
            neutral_valence_electrons
        )));
    }
    let xtb_valence_electron_count = u64::try_from(xtb_valence_count_i128).map_err(|_| {
        BackendError::UnsupportedScene(format!(
            "xTB valence electron count {xtb_valence_count_i128} is outside the adapter's representable range"
        ))
    })?;

    let unpaired_electrons = request.multiplicity().checked_sub(1).ok_or_else(|| {
        BackendError::UnsupportedScene(
            "spin multiplicity must be at least 1; multiplicity 0 has no valid --uhf value"
                .to_owned(),
        )
    })?;
    if unpaired_electrons > i32::MAX as u32 {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_electrons} unpaired electrons, outside native xtb's integer --uhf range",
            request.multiplicity()
        )));
    }

    // SinglePointRequest can be constructed directly rather than through the
    // validated domain ElectronicState, so the adapter must independently
    // enforce the integer alpha/beta-electron consistency conditions. xtb
    // internally uses a smaller explicit valence count, but `--uhf` is the
    // requested total spin polarization M-1 crossing this interface.
    let unpaired_u64 = u64::from(unpaired_electrons);
    if unpaired_u64 > physical_electron_count {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_u64} unpaired electrons, exceeding the physical electron count {physical_electron_count}",
            request.multiplicity()
        )));
    }
    if physical_electron_count % 2 != unpaired_u64 % 2 {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_u64} unpaired electrons, which is incompatible with the physical electron count {physical_electron_count}; electron count and unpaired count must have the same parity for integer alpha/beta electron numbers",
            request.multiplicity()
        )));
    }

    // The executable performs its consistency and occupation logic in xTB's
    // explicitly represented valence space. This distinction is normally
    // invisible for main-group and transition-metal elements because the
    // implicit core contains an even number of electrons, but it matters for
    // f-in-core lanthanides. It also matters defensively because xtb 6.8.0
    // does not reject every impossible count: for an odd valence-electron
    // count, `--uhf 0` is silently interpreted as the automatic odd-electron
    // default rather than as an impossible closed-shell request, and counts
    // larger than the electron count can reach occupation logic. Refuse those
    // states here instead of discovering a changed electronic state in the
    // output files.
    if unpaired_u64 > xtb_valence_electron_count {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_u64} unpaired electrons, exceeding xtb's explicit GFN2 valence-electron count {xtb_valence_electron_count}; xtb 6.8.0 cannot represent that electronic state",
            request.multiplicity()
        )));
    }
    if xtb_valence_electron_count % 2 != unpaired_u64 % 2 {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_u64} unpaired electrons, which is incompatible with xtb's explicit GFN2 valence-electron count {xtb_valence_electron_count}; xtb 6.8.0 would change or reject the requested spin state rather than calculate it as written",
            request.multiplicity()
        )));
    }

    Ok(ValidatedInput {
        unpaired_electrons,
        element_symbols,
        positions_bohr,
        xtb_valence_electron_count,
        implicit_solvation,
    })
}

fn serialize_validated_xyz(request: &SinglePointRequest) -> String {
    let mut xyz = String::new();
    writeln!(xyz, "{}", request.atoms().len()).expect("writing to a String cannot fail");
    writeln!(xyz, "{XYZ_COMMENT}").expect("writing to a String cannot fail");
    for atom in request.atoms() {
        let [x, y, z] = atom.position_array_angstrom();
        writeln!(
            xyz,
            "{} {:+.16e} {:+.16e} {:+.16e}",
            atom.element_symbol(),
            x,
            y,
            z
        )
        .expect("writing to a String cannot fail");
    }
    xyz
}

fn single_point_args(
    total_charge_e: i32,
    unpaired_electrons: u32,
    numerical_settings: XtbNumericalSettings,
    implicit_solvation: Option<ImplicitSolvation>,
) -> Vec<String> {
    let mut args = vec![
        INPUT_FILE_NAME.to_owned(),
        "--gfn".to_owned(),
        "2".to_owned(),
        "--chrg".to_owned(),
        total_charge_e.to_string(),
        "--uhf".to_owned(),
        unpaired_electrons.to_string(),
    ];

    // The pinned 6.8.0 help documents both short and long forms. Use the
    // unambiguous long forms; when no override is present the corresponding
    // flag is absent entirely, preserving the historical default invocation.
    if numerical_settings.accuracy_is_explicit() {
        args.push("--acc".to_owned());
        args.push(numerical_settings.accuracy().to_string());
    }
    if let Some(parallel_threads) = numerical_settings.parallel_threads() {
        args.push("--parallel".to_owned());
        args.push(parallel_threads.to_string());
    }
    if numerical_settings.electronic_temperature_is_explicit() {
        args.push("--etemp".to_owned());
        args.push(
            numerical_settings
                .electronic_temperature_kelvin()
                .to_string(),
        );
    }

    args.extend([
        "--grad".to_owned(),
        "--json".to_owned(),
        "--wbo".to_owned(),
        "--norestart".to_owned(),
    ]);

    // xtb's documented spelling is `--alpb Solvent` / `--gbsa Solvent`; pass
    // the model flag and canonical solvent as separate argv tokens rather than
    // shell-interpolating a string. Keeping gas phase absent preserves the
    // historical invocation byte-for-byte and makes the environment explicit
    // in process provenance when it is present.
    if let Some(solvation) = implicit_solvation {
        args.push(
            match solvation.model() {
                ImplicitSolvationModel::Alpb => "--alpb",
                ImplicitSolvationModel::Gbsa => "--gbsa",
            }
            .to_owned(),
        );
        args.push(solvation.solvent().identifier().to_owned());
    }
    args
}

/// Program name passed to `CreateProcess`/`exec` for xtb.
///
/// xtb 6.8.0 writes its program call verbatim into `xtbout.json` without JSON
/// escaping Windows backslashes, so a normal `C:\...\xtb.exe` invocation makes
/// the otherwise machine-readable file invalid JSON. Windows accepts forward
/// slashes as path separators, and using them only for argv[0] avoids that
/// upstream serialization defect. The adapter's stored/provenance executable
/// path remains the original `PathBuf`.
#[cfg(windows)]
fn command_program(executable: &Path) -> OsString {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    let wide: Vec<u16> = executable
        .as_os_str()
        .encode_wide()
        .map(|unit| {
            if unit == u16::from(b'\\') {
                u16::from(b'/')
            } else {
                unit
            }
        })
        .collect();
    OsString::from_wide(&wide)
}

/// Program name passed to `exec` for xtb on platforms whose native paths do
/// not normally trigger the Windows JSON escaping defect described above.
#[cfg(not(windows))]
fn command_program(executable: &Path) -> OsString {
    executable.as_os_str().to_os_string()
}

fn apply_parallel_thread_env(command: &mut Command, numerical_settings: XtbNumericalSettings) {
    if let Some(parallel_threads) = numerical_settings.parallel_threads() {
        // `--parallel` reaches xtb's OpenMP control directly, but the pinned
        // official Windows executable also contains OpenBLAS code whose thread
        // count is controlled independently. Propagate the same explicit count
        // through the standard runtime variables rather than allowing ambient
        // values to contradict the caller's resource choice. These variables
        // are deliberately left untouched when no override was requested.
        let threads = parallel_threads.to_string();
        for variable in XTB_THREAD_ENV_VARIABLES {
            command.env(variable, &threads);
        }
    }
}

fn build_single_point_command(
    executable: &Path,
    workdir: &Path,
    total_charge_e: i32,
    unpaired_electrons: u32,
    numerical_settings: XtbNumericalSettings,
    implicit_solvation: Option<ImplicitSolvation>,
) -> Command {
    let mut command = Command::new(command_program(executable));
    command
        .current_dir(workdir)
        // xtb otherwise searches inherited XTBPATH/XTBHOME/HOME locations for
        // parameter files and a global `.xtbrc`, so two identical requests could
        // silently use different effective calculation settings on different
        // user machines. The fresh per-call directory is the only controlled
        // search location needed by this pinned executable; its built-in GFN2
        // parameters are the authoritative pinned parameters. The dot is data
        // passed directly in the child environment, not shell interpolation.
        .env("XTBPATH", ".")
        .env_remove("XTBHOME")
        .args(single_point_args(
            total_charge_e,
            unpaired_electrons,
            numerical_settings,
            implicit_solvation,
        ));

    apply_parallel_thread_env(&mut command, numerical_settings);
    command
}

fn valid_version_token(token: &str) -> bool {
    let parts: Vec<&str> = token.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}

/// Conservatively parses the real xtb banner. The observed 6.8.0 line is:
/// `   * xtb version 6.8.0 (4b8c987) compiled by '...' on ...`.
/// Additional banner decorations are not required, but the version token itself
/// must be exactly a three-component numeric token before whitespace.
fn parse_xtb_version_banner(stdout: &str) -> Option<String> {
    for line in stdout.lines() {
        let mut text = line.trim_start();
        if let Some(rest) = text.strip_prefix('*') {
            text = rest.trim_start();
        }
        let Some(rest) = text.strip_prefix("xtb version") else {
            continue;
        };
        let Some(token) = rest.split_whitespace().next() else {
            continue;
        };
        if valid_version_token(token) {
            return Some(token.to_owned());
        }
    }
    None
}

fn parse_finite_float(token: &str) -> Option<f64> {
    // Fortran sometimes emits D exponents. Normalizing them here does not change
    // units or precision semantics; it only makes the textual representation
    // acceptable to Rust's parser.
    let normalized = token.replace('D', "E").replace('d', "e");
    normalized
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

#[derive(Debug)]
struct ParsedGradient {
    energy_hartree: f64,
    gradient_hartree_per_bohr: Vec<[f64; 3]>,
}

/// Parses xtb's documented Turbomole-format `gradient` file.
///
/// FRAGILE TEXT FORMAT: this is not JSON. The parser therefore requires exactly
/// one `$grad` record with exactly `3 + 2*n` lines, exact input atom ordering,
/// finite coordinates that agree with the input geometry in bohr, and finite
/// gradient components. The gradient is already in hartree/bohr and is
/// deliberately not unit-converted here.
fn parse_gradient_file(
    text: &str,
    expected_element_symbols: &[&str],
    expected_positions_bohr: &[[f64; 3]],
) -> Result<ParsedGradient, BackendError> {
    if expected_element_symbols.len() != expected_positions_bohr.len() {
        return Err(BackendError::Adapter(format!(
            "gradient cross-validation received {} element symbols but {} coordinate rows",
            expected_element_symbols.len(),
            expected_positions_bohr.len()
        )));
    }
    let atom_count = expected_element_symbols.len();
    let lines: Vec<&str> = text.lines().collect();
    let expected_line_count = 2 * atom_count + 3;
    if lines.len() != expected_line_count {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb gradient file has {} lines; expected exactly {expected_line_count} lines for {atom_count} atoms",
            lines.len()
        )));
    }
    if lines.first().map(|line| line.trim()) != Some("$grad") {
        return Err(BackendError::InvalidOutput(
            "native xtb gradient file does not start with `$grad`".to_owned(),
        ));
    }
    if lines.last().map(|line| line.trim()) != Some("$end") {
        return Err(BackendError::InvalidOutput(
            "native xtb gradient file does not end with `$end`".to_owned(),
        ));
    }

    let energy_tokens: Vec<&str> = lines[1].split_whitespace().collect();
    if energy_tokens.len() != 10
        || energy_tokens[0] != "cycle"
        || energy_tokens[1] != "="
        || energy_tokens[3] != "SCF"
        || energy_tokens[4] != "energy"
        || energy_tokens[5] != "="
        || energy_tokens[7] != "|dE/dxyz|"
        || energy_tokens[8] != "="
    {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb gradient energy line has an unexpected Turbomole shape: `{}`",
            lines[1].trim()
        )));
    }
    if energy_tokens[2].parse::<u32>().is_err() {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb gradient cycle number `{}` is not a nonnegative integer",
            energy_tokens[2]
        )));
    }
    let energy_hartree = parse_finite_float(energy_tokens[6]).ok_or_else(|| {
        BackendError::InvalidOutput(format!(
            "native xtb gradient energy `{}` is not a finite number",
            energy_tokens[6]
        ))
    })?;
    parse_finite_float(energy_tokens[9]).ok_or_else(|| {
        BackendError::InvalidOutput(format!(
            "native xtb gradient norm `{}` is not a finite number",
            energy_tokens[9]
        ))
    })?;

    for (atom_index, expected_symbol) in expected_element_symbols.iter().enumerate() {
        let line_number = atom_index + 3;
        let coordinate_tokens: Vec<&str> = lines[atom_index + 2].split_whitespace().collect();
        if coordinate_tokens.len() != 4 {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb gradient coordinate line {line_number} has {} fields; expected x y z symbol",
                coordinate_tokens.len()
            )));
        }
        let mut actual_position_bohr = [0.0; 3];
        for ((actual_component, token), expected_component) in actual_position_bohr
            .iter_mut()
            .zip(coordinate_tokens[..3].iter())
            .zip(expected_positions_bohr[atom_index].iter())
        {
            *actual_component = parse_finite_float(token).ok_or_else(|| {
                BackendError::InvalidOutput(format!(
                    "native xtb gradient coordinate line {line_number} contains non-finite or malformed coordinate `{token}`"
                ))
            })?;
            let difference = (*actual_component - *expected_component).abs();
            if difference > GRADIENT_COORDINATE_TOLERANCE_BOHR {
                return Err(BackendError::InvalidOutput(format!(
                    "native xtb gradient coordinate line {line_number} differs from the input geometry by {difference} bohr in one component (expected {expected_component} bohr, found {actual_component}); coordinate unit/order validation failed"
                )));
            }
        }
        if coordinate_tokens[3] != *expected_symbol {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb gradient coordinate line {line_number} is for `{}`, expected `{expected_symbol}` in input atom order",
                coordinate_tokens[3]
            )));
        }
    }

    let mut gradient = Vec::with_capacity(atom_count);
    for atom_index in 0..atom_count {
        let line_index = atom_count + 2 + atom_index;
        let line_number = line_index + 1;
        let gradient_tokens: Vec<&str> = lines[line_index].split_whitespace().collect();
        if gradient_tokens.len() != 3 {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb gradient component line {line_number} has {} fields; expected exactly 3",
                gradient_tokens.len()
            )));
        }
        let mut components = [0.0; 3];
        for (component, token) in components.iter_mut().zip(gradient_tokens.iter()) {
            *component = parse_finite_float(token).ok_or_else(|| {
                BackendError::InvalidOutput(format!(
                    "native xtb gradient component `{token}` on line {line_number} is not finite"
                ))
            })?;
        }
        gradient.push(components);
    }

    Ok(ParsedGradient {
        energy_hartree,
        gradient_hartree_per_bohr: gradient,
    })
}

#[derive(Debug)]
struct ParsedWbo {
    /// Exactly the validated sparse pairs printed by xtb, converted to zero-based
    /// indices only after the strict one-based range checks. No omitted pair is
    /// represented here, not even as a zero.
    printed_pairs_zero_based: Vec<SparseBondOrderEntry>,
    printed_pair_count: usize,
    required_pair_count: usize,
}

impl ParsedWbo {
    /// Converts the validated printed pairs into typed sparse evidence carrying
    /// the executable's signed omission upper bound. Completeness is deliberately
    /// not required: omitted pairs remain omitted rather than becoming zeroes.
    fn into_sparse_report(self) -> Result<SparseBondOrderReport, BackendError> {
        SparseBondOrderReport::new(self.printed_pairs_zero_based, XTB_WBO_OMISSION_UPPER_BOUND)
    }
}

/// Parses the sparse `wbo` file without inventing omitted values.
///
/// Native xtb 6.8.0 writes one-based `i j value` triples with `i < j`. Its
/// sparse output has a signed omission upper bound of 0.1: an absent pair can
/// have a small positive or even a negative bond order and must never be
/// materialized as zero. This parser records exactly the printed pairs and
/// their count; the caller preserves them as typed sparse evidence rather than
/// materializing a dense matrix. The executable offers no full-matrix text or
/// JSON output.
///
/// The omission upper bound is not a scientific validity floor for explicit
/// sparse evidence in general. For this pinned native executable, however, the
/// writer emits a row only when its internal value is strictly greater than 0.1.
/// A parsed row at or below 0.1 is therefore rejected as output inconsistent
/// with the pinned backend contract. This xTB-specific provenance check does not
/// rewrite the generic sparse-evidence representation and does not claim that a
/// low or negative bond order would be chemically meaningless if another format
/// could legitimately report it. Malformed and non-finite values also remain
/// invalid output because they are not reliable numeric evidence.
fn parse_wbo_file(text: &str, atom_count: usize) -> Result<ParsedWbo, BackendError> {
    let mut printed_pairs_zero_based = Vec::new();
    let mut seen_pairs = HashSet::new();

    for (line_index, line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() != 3 {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb wbo line {line_number} has {} fields; expected exactly `i j value`",
                tokens.len()
            )));
        }
        if !tokens[0].bytes().all(|byte| byte.is_ascii_digit())
            || !tokens[1].bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb wbo line {line_number} has a non-integer atom index"
            )));
        }
        let first = tokens[0].parse::<usize>().map_err(|_| {
            BackendError::InvalidOutput(format!(
                "native xtb wbo first atom index on line {line_number} is out of range"
            ))
        })?;
        let second = tokens[1].parse::<usize>().map_err(|_| {
            BackendError::InvalidOutput(format!(
                "native xtb wbo second atom index on line {line_number} is out of range"
            ))
        })?;
        // Reject zero and every other non-upper-triangular index pair before
        // converting to zero-based indices. In particular, `0 1 ...` must be an
        // invalid-output error, never a `first - 1` integer-underflow panic.
        if first == 0 || first >= second || second > atom_count {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb wbo indices ({first}, {second}) on line {line_number} are outside strict one-based upper-triangular range for {atom_count} atoms"
            )));
        }
        let first_zero_based = first - 1;
        let second_zero_based = second - 1;
        if !seen_pairs.insert((first, second)) {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb wbo pair ({first}, {second}) is duplicated"
            )));
        }
        let value = parse_finite_float(tokens[2]).ok_or_else(|| {
            BackendError::InvalidOutput(format!(
                "native xtb wbo value `{}` on line {line_number} is not finite",
                tokens[2]
            ))
        })?;
        // The omission upper bound applies only to absent pairs in the generic
        // sparse representation. For pinned native xtb output there is an
        // additional provenance constraint: the writer prints a row only for an
        // internal value strictly greater than 0.1. A smaller, zero, negative,
        // or exactly-threshold parsed row is therefore inconsistent with the
        // executable version this adapter claims to have run. Rejecting it is
        // output-contract validation, not clamping or a scientific claim that
        // such a bond order is impossible.
        if value <= XTB_WBO_OMISSION_UPPER_BOUND {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb wbo value {value} on line {line_number} is not strictly greater than the documented 0.1 print threshold; the file is inconsistent with the pinned sparse-report contract"
            )));
        }
        printed_pairs_zero_based.push(SparseBondOrderEntry::new(
            first_zero_based,
            second_zero_based,
            value,
        )?);
    }

    let required_pair_count = atom_count
        .checked_mul(atom_count.saturating_sub(1))
        .map(|product| product / 2)
        .ok_or_else(|| {
            BackendError::Adapter("atom count overflows the WBO pair count".to_owned())
        })?;

    Ok(ParsedWbo {
        printed_pair_count: printed_pairs_zero_based.len(),
        printed_pairs_zero_based,
        required_pair_count,
    })
}

#[derive(Debug)]
struct XtboutMetadata {
    total_energy_hartree: f64,
    backend_version: String,
    electron_count: u64,
    unpaired_electrons: u64,
    program_call: String,
}

fn required_json_value<'a>(root: &'a Value, key: &str) -> Result<&'a Value, BackendError> {
    root.get(key).ok_or_else(|| {
        BackendError::InvalidOutput(format!(
            "native xtb xtbout.json is missing required key `{key}`"
        ))
    })
}

fn json_string<'a>(root: &'a Value, key: &str) -> Result<&'a str, BackendError> {
    required_json_value(root, key)?.as_str().ok_or_else(|| {
        BackendError::InvalidOutput(format!(
            "native xtb xtbout.json key `{key}` is not a string"
        ))
    })
}

fn json_u64(root: &Value, key: &str) -> Result<u64, BackendError> {
    required_json_value(root, key)?.as_u64().ok_or_else(|| {
        BackendError::InvalidOutput(format!(
            "native xtb xtbout.json key `{key}` is not a nonnegative integer"
        ))
    })
}

fn parse_xtbout_json(
    text: &str,
    expected_atom_count: usize,
) -> Result<XtboutMetadata, BackendError> {
    let root: Value = serde_json::from_str(text).map_err(|error| {
        BackendError::InvalidOutput(format!("native xtb xtbout.json is malformed JSON: {error}"))
    })?;

    // The adapter does not return atomic populations because the common output
    // model has no population field. Nevertheless the partial-charge array is
    // authoritative xtb output with one entry per atom, so validating its shape
    // and finiteness is a useful atom-count cross-check rather than fabricating
    // or exposing unsupported population data.
    let partial_charges = required_json_value(&root, "partial charges")?
        .as_array()
        .ok_or_else(|| {
            BackendError::InvalidOutput(
                "native xtb xtbout.json key `partial charges` is not an array".to_owned(),
            )
        })?;
    if partial_charges.len() != expected_atom_count {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb xtbout.json contains {} partial charges for {expected_atom_count} input atoms",
            partial_charges.len()
        )));
    }
    if partial_charges.iter().any(|value| {
        value
            .as_f64()
            .filter(|component| component.is_finite())
            .is_none()
    }) {
        return Err(BackendError::InvalidOutput(
            "native xtb xtbout.json partial charges contain a non-finite or nonnumeric value"
                .to_owned(),
        ));
    }

    let program_call = json_string(&root, "program call")?;
    if program_call.trim().is_empty() {
        return Err(BackendError::InvalidOutput(
            "native xtb xtbout.json has an empty `program call` provenance string".to_owned(),
        ));
    }

    let total_energy_hartree = required_json_value(&root, "total energy")?
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            BackendError::InvalidOutput(
                "native xtb xtbout.json key `total energy` is not a finite number".to_owned(),
            )
        })?;
    let method = json_string(&root, "method")?;
    if method != XTB_METHOD_NAME {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb xtbout.json reports method `{method}`, expected `{XTB_METHOD_NAME}`"
        )));
    }
    let reported_version = json_string(&root, "xtb version")?;
    let version_token = reported_version.split_whitespace().next().ok_or_else(|| {
        BackendError::InvalidOutput(
            "native xtb xtbout.json has an empty `xtb version` string".to_owned(),
        )
    })?;
    if version_token != XTB_PINNED_VERSION {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb xtbout.json reports xtb version `{reported_version}`, expected exact pinned version {XTB_PINNED_VERSION}"
        )));
    }

    Ok(XtboutMetadata {
        total_energy_hartree,
        backend_version: XTB_PINNED_VERSION.to_owned(),
        electron_count: json_u64(&root, "number of electrons")?,
        unpaired_electrons: json_u64(&root, "number of unpaired electrons")?,
        program_call: program_call.to_owned(),
    })
}

#[derive(Debug)]
enum ConvergenceEvidence {
    Satisfied(String),
    Failed(String),
    Missing,
}

/// Extracts conservative convergence evidence from stdout.
///
/// FRAGILE TEXT FORMAT: xtb 6.8.0 has no convergence field in `xtbout.json`.
/// The exact native sentences observed are `*** convergence criteria satisfied
/// after N iterations ***` and `*** convergence criteria cannot be satisfied
/// within N iterations ***`; fatal iterator text also contains `did not converge`.
/// Matching is case-insensitive but deliberately limited to those explicit
/// convergence statements.
fn inspect_convergence(stdout: &str) -> ConvergenceEvidence {
    let mut satisfied = None;
    let mut failed = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        let lowercase = trimmed.to_ascii_lowercase();
        if lowercase.contains("convergence criteria cannot be satisfied")
            || lowercase.contains("did not converge")
        {
            failed.get_or_insert_with(|| trimmed.to_owned());
        }
        if lowercase.contains("convergence criteria satisfied") {
            satisfied.get_or_insert_with(|| trimmed.to_owned());
        }
    }
    if let Some(line) = failed {
        ConvergenceEvidence::Failed(line)
    } else if let Some(line) = satisfied {
        ConvergenceEvidence::Satisfied(line)
    } else {
        ConvergenceEvidence::Missing
    }
}

/// xtb's Fortran runtime emits `normal termination of xtb` outside the JSON
/// output. On the pinned Windows build it is observed on stderr, but accepting
/// either stream avoids encoding a platform-specific stream choice into the
/// scientific validation contract.
fn reports_normal_termination(stdout: &str, stderr: &str) -> bool {
    stdout.lines().chain(stderr.lines()).any(|line| {
        line.trim()
            .eq_ignore_ascii_case("normal termination of xtb")
    })
}

#[derive(Debug)]
struct ParsedXtbOutput {
    energy_hartree: f64,
    gradient_hartree_per_bohr: Vec<[f64; 3]>,
    bond_order_evidence: Option<BondOrderEvidence>,
    wbo_printed_pair_count: usize,
    wbo_required_pair_count: usize,
    backend_version: String,
    xtb_electron_count: u64,
    convergence_evidence: String,
}

fn read_required_output(workdir: &Path, file_name: &str) -> Result<String, BackendError> {
    let path = workdir.join(file_name);
    fs::read_to_string(&path).map_err(|error| {
        BackendError::InvalidOutput(format!(
            "required native xtb output `{file_name}` is missing or unreadable after a zero-exit process: {error}"
        ))
    })
}

/// Reads the sparse WBO report, with one carefully delimited exception for a
/// one-atom calculation. The pinned native executable was observed to write an
/// explicitly empty `wbo` file for a hydrogen atom: that empty file is a
/// vacuously complete sparse report because a one-atom system has no
/// off-diagonal pairs. If the file is absent instead, there still cannot be any
/// omitted off-diagonal data, so the energy/gradient calculation need not fail;
/// however, absence is not the same output evidence as an explicitly empty file.
/// The caller therefore represents that case as `None` and reports the matrix as
/// unavailable rather than fabricating even a vacuous observed-file claim. For
/// more than one atom a missing file remains invalid output because absent pairs
/// may have nonzero sub-threshold values.
fn read_wbo_output(workdir: &Path, atom_count: usize) -> Result<Option<String>, BackendError> {
    let path = workdir.join(WBO_FILE_NAME);
    match fs::read_to_string(&path) {
        Ok(text) => Ok(Some(text)),
        Err(error) if atom_count == 1 && error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(BackendError::InvalidOutput(format!(
            "required native xtb output `{WBO_FILE_NAME}` is missing or unreadable after a zero-exit process: {error}"
        ))),
    }
}

/// Cross-validates solvation provenance recorded by xtb itself.
///
/// The adapter appends solvation as the final two argv tokens. xtb writes its
/// program call verbatim into `xtbout.json`, so the last two whitespace-separated
/// tokens must be exactly that pair. This prevents a gas-phase or wrong-solvent
/// output file from being accepted merely because its energy, electron count,
/// geometry shape, method and version happen to parse.
fn validate_program_call_solvation(
    program_call: &str,
    implicit_solvation: Option<ImplicitSolvation>,
) -> Result<(), BackendError> {
    let tokens: Vec<&str> = program_call.split_whitespace().collect();
    let solvation_flag_count = tokens
        .iter()
        .filter(|token| matches!(**token, "--alpb" | "--gbsa"))
        .count();

    let Some(solvation) = implicit_solvation else {
        if solvation_flag_count != 0 {
            return Err(BackendError::InvalidOutput(format!(
                "native xtb xtbout.json program call contains {solvation_flag_count} `--alpb`/`--gbsa` token(s) although the validated input is gas phase; output environment provenance does not match the request"
            )));
        }
        return Ok(());
    };

    let expected_flag = match solvation.model() {
        ImplicitSolvationModel::Alpb => "--alpb",
        ImplicitSolvationModel::Gbsa => "--gbsa",
    };
    let expected_solvent = solvation.solvent().identifier();
    let ends_with_exact_pair = tokens.len() >= 2
        && tokens[tokens.len() - 2] == expected_flag
        && tokens[tokens.len() - 1] == expected_solvent;
    if solvation_flag_count != 1 || !ends_with_exact_pair {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb xtbout.json program call does not end with exactly one exact solvation argv pair `{expected_flag} {expected_solvent}` required by the validated input; output environment provenance does not match the request"
        )));
    }
    Ok(())
}

fn parse_output_files(
    workdir: &Path,
    validated: &ValidatedInput,
    stdout: &str,
    stderr: &str,
) -> Result<ParsedXtbOutput, BackendError> {
    if !reports_normal_termination(stdout, stderr) {
        return Err(BackendError::InvalidOutput(
            "native xtb did not emit an explicit `normal termination of xtb` report; partial output after abnormal termination is not accepted"
                .to_owned(),
        ));
    }

    let convergence_evidence = match inspect_convergence(stdout) {
        ConvergenceEvidence::Satisfied(line) => line,
        ConvergenceEvidence::Failed(line) => {
            return Err(BackendError::NonConverged(format!(
                "native xtb SCC did not converge ({line})"
            )));
        }
        ConvergenceEvidence::Missing => {
            return Err(BackendError::InvalidOutput(
                "native xtb stdout did not contain an explicit `convergence criteria satisfied` report; xtbout.json has no machine-readable convergence field"
                    .to_owned(),
            ));
        }
    };

    let atom_count = validated.element_symbols.len();
    let xtbout_text = read_required_output(workdir, XTBJSON_FILE_NAME)?;
    let metadata = parse_xtbout_json(&xtbout_text, atom_count)?;
    validate_program_call_solvation(&metadata.program_call, validated.implicit_solvation)?;
    // xtb's JSON "number of electrons" is its explicit valence-electron count,
    // not the physical all-electron count carried by the domain model (for
    // neutral water xtb reports 8 rather than 10). Compare it with the valence
    // count implied by the pinned GFN2 element table and the signed total
    // charge, never with the domain's all-electron count.
    if metadata.electron_count != validated.xtb_valence_electron_count {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb xtbout.json reports {} explicit valence electrons, expected {} from the validated elements and total charge",
            metadata.electron_count, validated.xtb_valence_electron_count
        )));
    }
    if metadata.unpaired_electrons != u64::from(validated.unpaired_electrons) {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb xtbout.json reports {} unpaired electrons, expected {} from the validated input",
            metadata.unpaired_electrons, validated.unpaired_electrons
        )));
    }

    let gradient_text = read_required_output(workdir, GRADIENT_FILE_NAME)?;
    let gradient = parse_gradient_file(
        &gradient_text,
        &validated.element_symbols,
        &validated.positions_bohr,
    )?;
    let energy_difference = (gradient.energy_hartree - metadata.total_energy_hartree).abs();
    if energy_difference > JSON_GRADIENT_ENERGY_TOLERANCE_EH {
        return Err(BackendError::InvalidOutput(format!(
            "native xtb energy disagreement: xtbout.json reports {} Eh while the gradient file reports {} Eh",
            metadata.total_energy_hartree, gradient.energy_hartree
        )));
    }

    let wbo_text = read_wbo_output(workdir, atom_count)?;
    let (bond_order_evidence, wbo_printed_pair_count, wbo_required_pair_count) = match wbo_text {
        Some(text) => {
            let wbo = parse_wbo_file(&text, atom_count)?;
            let printed_pair_count = wbo.printed_pair_count;
            let required_pair_count = wbo.required_pair_count;
            let sparse_report = wbo.into_sparse_report()?;
            (
                Some(BondOrderEvidence::SparseUpperTriangle(sparse_report)),
                printed_pair_count,
                required_pair_count,
            )
        }
        None => {
            debug_assert_eq!(atom_count, 1);
            // A missing one-atom report has no off-diagonal pairs that could
            // have been omitted, but it is not an explicitly empty report.
            // Keep bond-order evidence unavailable while honestly reporting 0/0 pairs.
            (None, 0, 0)
        }
    };

    Ok(ParsedXtbOutput {
        energy_hartree: gradient.energy_hartree,
        gradient_hartree_per_bohr: gradient.gradient_hartree_per_bohr,
        bond_order_evidence,
        wbo_printed_pair_count,
        wbo_required_pair_count,
        backend_version: metadata.backend_version,
        xtb_electron_count: metadata.electron_count,
        convergence_evidence,
    })
}

fn sanitize_capture(text: &str, max_chars: usize) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let filtered: String = normalized
        .chars()
        .map(|character| {
            if character == '\n' || character == '\t' || !character.is_control() {
                character
            } else {
                ' '
            }
        })
        .collect();
    let trimmed = filtered.trim();
    let character_count = trimmed.chars().count();
    if character_count > max_chars {
        let tail: String = trimmed.chars().skip(character_count - max_chars).collect();
        format!("[truncated] {tail}")
    } else {
        trimmed.to_owned()
    }
}

fn capture_diagnostic(label: &str, text: &str) -> String {
    let sanitized = sanitize_capture(text, CAPTURE_TAIL_CHARS);
    if sanitized.is_empty() {
        format!("{label}: <empty>")
    } else {
        format!("{label}: {sanitized}")
    }
}

fn process_diagnostic_suffix(completion: &CompletedProcess) -> String {
    format!(
        "; {}; {}",
        capture_diagnostic("stdout tail", completion.stdout()),
        capture_diagnostic("stderr tail", completion.stderr())
    )
}

fn attach_process_diagnostics(error: BackendError, completion: &CompletedProcess) -> BackendError {
    let suffix = process_diagnostic_suffix(completion);
    match error {
        BackendError::Unavailable(message) => {
            BackendError::Unavailable(format!("{message}{suffix}"))
        }
        BackendError::UnsupportedScene(message) => {
            BackendError::UnsupportedScene(format!("{message}{suffix}"))
        }
        BackendError::Process(message) => BackendError::Process(format!("{message}{suffix}")),
        BackendError::Timeout(message) => BackendError::Timeout(format!("{message}{suffix}")),
        BackendError::Cancelled => BackendError::Cancelled,
        BackendError::NonConverged(message) => {
            BackendError::NonConverged(format!("{message}{suffix}"))
        }
        BackendError::InvalidOutput(message) => {
            BackendError::InvalidOutput(format!("{message}{suffix}"))
        }
        BackendError::BackendFailed(message) => {
            BackendError::BackendFailed(format!("{message}{suffix}"))
        }
        BackendError::Adapter(message) => BackendError::Adapter(format!("{message}{suffix}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendGeometryAtom;
    use crate::domain::{AtomId, CanonicalSolvent, Position, SolvationEnvironment};
    use std::env;
    use std::ffi::OsStr;

    fn atom(
        id: u64,
        atomic_number: u16,
        symbol: &str,
        x: f64,
        y: f64,
        z: f64,
    ) -> BackendGeometryAtom {
        BackendGeometryAtom::new(
            AtomId::new(id).unwrap(),
            atomic_number,
            symbol,
            Position::new(x, y, z).unwrap(),
        )
    }

    fn h2_request() -> SinglePointRequest {
        SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 0.74),
            ],
            0,
            1,
        )
    }

    fn h2_positions_bohr() -> [[f64; 3]; 2] {
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74 * XTB68_ANGSTROM_TO_BOHR]]
    }

    const H2_XTBOUT_JSON: &str = r#"{
  "total energy": -0.98198369,
  "partial charges": [-0.0, 0.0],
  "number of electrons": 2,
  "number of unpaired electrons": 0,
  "program call": "C:/xtb/xtb.exe input.xyz --gfn 2 --chrg 0 --uhf 0 --grad --json --wbo --norestart",
  "method": "GFN2-xTB",
  "xtb version": "6.8.0 (testhash)"
}
"#;

    const H2_GRADIENT: &str = concat!(
        "$grad\n",
        "  cycle =      0    SCF energy =    -0.98198369467   |dE/dxyz| =  0.029904\n",
        "    0.00000000000000      0.00000000000000      0.00000000000000      H \n",
        "    0.00000000000000      0.00000000000000      1.39839733221913      H \n",
        "   0.0000000000000E+00   0.0000000000000E+00   2.1145212290869E-02\n",
        "   0.0000000000000E+00   0.0000000000000E+00  -2.1145212290869E-02\n",
        "$end\n"
    );

    const H2_WBO: &str = "           1           2   1.0000000000000000     \n";

    fn h1_request() -> SinglePointRequest {
        SinglePointRequest::new(vec![atom(1, 1, "H", 0.0, 0.0, 0.0)], 0, 2)
    }

    fn h2_request_with_solvation(environment: SolvationEnvironment) -> SinglePointRequest {
        let gas = h2_request();
        SinglePointRequest::new_with_solvation(
            gas.atoms().to_vec(),
            gas.total_charge_e(),
            gas.multiplicity(),
            environment,
        )
    }

    fn h2o_request_with_solvation(
        model: ImplicitSolvationModel,
        solvent: CanonicalSolvent,
    ) -> SinglePointRequest {
        SinglePointRequest::new_with_solvation(
            vec![
                atom(1, 8, "O", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.758602, 0.0, 0.504284),
                atom(3, 1, "H", -0.758602, 0.0, 0.504284),
            ],
            0,
            1,
            SolvationEnvironment::implicit(model, solvent),
        )
    }

    const H1_XTBOUT_JSON: &str = r#"{
  "total energy": -0.5,
  "partial charges": [0.0],
  "number of electrons": 1,
  "number of unpaired electrons": 1,
  "program call": "xtb input.xyz --gfn 2 --chrg 0 --uhf 1 --grad --json --wbo --norestart",
  "method": "GFN2-xTB",
  "xtb version": "6.8.0 (testhash)"
}
"#;

    const H1_GRADIENT: &str = concat!(
        "$grad\n",
        "  cycle =      0    SCF energy =    -0.50000000000   |dE/dxyz| =  0.000000\n",
        "    0.00000000000000      0.00000000000000      0.00000000000000      H \n",
        "   0.0000000000000E+00   0.0000000000000E+00   0.0000000000000E+00\n",
        "$end\n"
    );

    #[test]
    fn cli_construction_uses_native_gfn2_charge_uhf_gradient_json_wbo() {
        let executable = Path::new(if cfg!(windows) { "xtb.exe" } else { "xtb" });
        let workdir = Path::new("work");
        let command = build_single_point_command(
            executable,
            workdir,
            -2,
            3,
            XtbNumericalSettings::default(),
            None,
        );
        let args: Vec<String> = command
            .get_args()
            .map(OsStr::to_string_lossy)
            .map(|value| value.into_owned())
            .collect();
        assert_eq!(command.get_program(), OsStr::new(executable));
        assert_eq!(command.get_current_dir(), Some(workdir));
        assert_eq!(
            args,
            vec![
                "input.xyz",
                "--gfn",
                "2",
                "--chrg",
                "-2",
                "--uhf",
                "3",
                "--grad",
                "--json",
                "--wbo",
                "--norestart",
            ]
        );
        assert!(!args.iter().any(|arg| arg == "--tblite"));
        assert!(command.get_envs().any(|(key, value)| {
            key == OsStr::new("XTBPATH") && value == Some(OsStr::new("."))
        }));
        assert!(
            command
                .get_envs()
                .any(|(key, value)| { key == OsStr::new("XTBHOME") && value.is_none() })
        );
        for flag in ["--acc", "-a", "--parallel", "-P", "--etemp"] {
            assert!(
                !args.iter().any(|arg| arg == flag),
                "default invocation must not contain optional numerical flag {flag}"
            );
        }
        for variable in XTB_THREAD_ENV_VARIABLES {
            assert!(
                !command
                    .get_envs()
                    .any(|(key, _)| key == OsStr::new(variable)),
                "default invocation must not rewrite threading environment variable {variable}"
            );
        }
    }

    #[test]
    fn cli_construction_appends_exact_alpb_and_gbsa_solvent_tokens() {
        let executable = Path::new(if cfg!(windows) { "xtb.exe" } else { "xtb" });
        let workdir = Path::new("work");
        for (model, solvent, flag, solvent_token) in [
            (
                ImplicitSolvationModel::Alpb,
                CanonicalSolvent::Water,
                "--alpb",
                "water",
            ),
            (
                ImplicitSolvationModel::Gbsa,
                CanonicalSolvent::Dichloromethane,
                "--gbsa",
                "ch2cl2",
            ),
        ] {
            let solvation = SolvationEnvironment::implicit(model, solvent)
                .implicit_solvation()
                .expect("implicit environment");
            let command = build_single_point_command(
                executable,
                workdir,
                -2,
                3,
                XtbNumericalSettings::default(),
                Some(solvation),
            );
            let args: Vec<String> = command
                .get_args()
                .map(OsStr::to_string_lossy)
                .map(|value| value.into_owned())
                .collect();
            assert_eq!(
                args,
                vec![
                    "input.xyz",
                    "--gfn",
                    "2",
                    "--chrg",
                    "-2",
                    "--uhf",
                    "3",
                    "--grad",
                    "--json",
                    "--wbo",
                    "--norestart",
                    flag,
                    solvent_token,
                ],
                "exact solvation argv for {flag} {solvent_token}"
            );
        }
    }

    #[test]
    fn default_numerical_settings_preserve_implicit_xtb_defaults() {
        let settings = XtbConfig::new("xtb").numerical_settings();
        assert_eq!(settings.accuracy(), XTB_DEFAULT_ACCURACY);
        assert!(!settings.accuracy_is_explicit());
        assert_eq!(settings.parallel_threads(), None);
        assert_eq!(
            settings.electronic_temperature_kelvin(),
            XTB_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN
        );
        assert!(!settings.electronic_temperature_is_explicit());
    }

    #[test]
    fn valid_numerical_overrides_are_recorded_as_explicit_settings() {
        let config = XtbConfig::new("xtb")
            .with_accuracy(0.25)
            .unwrap()
            .with_parallel_threads(3)
            .unwrap()
            .with_electronic_temperature_kelvin(450.5)
            .unwrap();
        assert_eq!(config.executable(), Path::new("xtb"));
        let settings = config.numerical_settings();
        assert_eq!(settings.accuracy(), 0.25);
        assert!(settings.accuracy_is_explicit());
        assert_eq!(settings.parallel_threads(), Some(3));
        assert_eq!(settings.electronic_temperature_kelvin(), 450.5);
        assert!(settings.electronic_temperature_is_explicit());

        let backend = XtbBackend::from_config(config);
        assert_eq!(backend.numerical_settings(), settings);
        assert_eq!(backend.config().numerical_settings(), settings);
    }

    #[test]
    fn accuracy_validation_rejects_nonfinite_nonpositive_or_xtb_clamped_values() {
        let base = XtbConfig::new("xtb");
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = base.clone().with_accuracy(value).unwrap_err();
            assert!(matches!(error, BackendError::Adapter(_)));
            assert!(
                error.to_string().contains("finite and positive"),
                "value {value} should be rejected as nonpositive/nonfinite: {error}"
            );
        }
        for value in [0.99999e-4, 1000.0000001] {
            let error = base.clone().with_accuracy(value).unwrap_err();
            assert!(matches!(error, BackendError::Adapter(_)));
            assert!(
                error.to_string().contains("exactly configurable range"),
                "value {value} should be rejected because xtb would clamp it: {error}"
            );
        }
        assert!(
            base.clone()
                .with_accuracy(XTB_EFFECTIVE_ACCURACY_MIN)
                .is_ok()
        );
        assert!(
            base.clone()
                .with_accuracy(XTB_EFFECTIVE_ACCURACY_MAX)
                .is_ok()
        );
        assert!(base.with_accuracy(0.5).is_ok());
    }

    #[test]
    fn parallel_thread_validation_rejects_zero_or_unrepresentable_values() {
        let base = XtbConfig::new("xtb");
        for threads in [0, XTB_MAX_PARALLEL_THREADS + 1, u32::MAX] {
            let error = base.clone().with_parallel_threads(threads).unwrap_err();
            assert!(matches!(error, BackendError::Adapter(_)));
            assert!(
                error.to_string().contains("representable positive range"),
                "thread count {threads} should be rejected: {error}"
            );
        }
        assert!(base.clone().with_parallel_threads(1).is_ok());
        assert!(base.with_parallel_threads(XTB_MAX_PARALLEL_THREADS).is_ok());
    }

    #[test]
    fn electronic_temperature_validation_rejects_nonfinite_or_nonpositive_values() {
        let base = XtbConfig::new("xtb");
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = base
                .clone()
                .with_electronic_temperature_kelvin(value)
                .unwrap_err();
            assert!(matches!(error, BackendError::Adapter(_)));
            assert!(
                error.to_string().contains("finite and positive"),
                "temperature {value} should be rejected: {error}"
            );
        }
        assert!(
            base.clone()
                .with_electronic_temperature_kelvin(1.0e-9)
                .is_ok()
        );
        assert!(base.with_electronic_temperature_kelvin(300.0).is_ok());
    }

    #[test]
    fn cli_construction_adds_explicit_numerical_overrides_and_thread_env() {
        let executable = Path::new(if cfg!(windows) { "xtb.exe" } else { "xtb" });
        let workdir = Path::new("work");
        let settings = XtbConfig::new(executable)
            .with_accuracy(0.25)
            .unwrap()
            .with_parallel_threads(3)
            .unwrap()
            .with_electronic_temperature_kelvin(450.5)
            .unwrap()
            .numerical_settings();
        let command = build_single_point_command(executable, workdir, -2, 3, settings, None);
        let args: Vec<String> = command
            .get_args()
            .map(OsStr::to_string_lossy)
            .map(|value| value.into_owned())
            .collect();
        assert_eq!(
            args,
            vec![
                "input.xyz",
                "--gfn",
                "2",
                "--chrg",
                "-2",
                "--uhf",
                "3",
                "--acc",
                "0.25",
                "--parallel",
                "3",
                "--etemp",
                "450.5",
                "--grad",
                "--json",
                "--wbo",
                "--norestart",
            ]
        );
        assert!(!args.iter().any(|arg| arg == "--tblite"));
        assert!(command.get_envs().any(|(key, value)| {
            key == OsStr::new("XTBPATH") && value == Some(OsStr::new("."))
        }));
        assert!(
            command
                .get_envs()
                .any(|(key, value)| { key == OsStr::new("XTBHOME") && value.is_none() })
        );
        for variable in XTB_THREAD_ENV_VARIABLES {
            assert!(
                command.get_envs().any(|(key, value)| {
                    key == OsStr::new(variable) && value == Some(OsStr::new("3"))
                }),
                "explicit thread count should set {variable}: {:?}",
                command.get_envs().collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn accuracy_only_override_does_not_rewrite_thread_environment() {
        let executable = Path::new(if cfg!(windows) { "xtb.exe" } else { "xtb" });
        let settings = XtbConfig::new(executable)
            .with_accuracy(0.5)
            .unwrap()
            .numerical_settings();
        let command =
            build_single_point_command(executable, Path::new("work"), 0, 0, settings, None);
        let args: Vec<String> = command
            .get_args()
            .map(OsStr::to_string_lossy)
            .map(|value| value.into_owned())
            .collect();
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "--acc" && pair[1] == "0.5")
        );
        assert!(!args.iter().any(|arg| arg == "--parallel"));
        assert!(!args.iter().any(|arg| arg == "--etemp"));
        for variable in XTB_THREAD_ENV_VARIABLES {
            assert!(
                !command
                    .get_envs()
                    .any(|(key, _)| key == OsStr::new(variable))
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_command_program_uses_forward_slashes_to_keep_xtbout_json_valid() {
        let executable =
            Path::new(r"C:\users\example\interactive-qc\backends\xtb-6.8.0\bin\xtb.exe");
        let command = build_single_point_command(
            executable,
            Path::new("work"),
            0,
            0,
            XtbNumericalSettings::default(),
            None,
        );
        assert_eq!(
            command.get_program(),
            OsStr::new("C:/users/example/interactive-qc/backends/xtb-6.8.0/bin/xtb.exe")
        );
    }

    #[test]
    fn validation_enforces_closed_alpb_and_gbsa_solvent_matrices() {
        for solvent in CanonicalSolvent::ALL {
            let alpb = h2_request_with_solvation(SolvationEnvironment::implicit(
                ImplicitSolvationModel::Alpb,
                solvent,
            ));
            let validated = validate_request(&alpb).unwrap_or_else(|error| {
                panic!(
                    "ALPB canonical solvent {} must validate: {error}",
                    solvent.identifier()
                )
            });
            assert_eq!(
                validated.implicit_solvation.expect("ALPB input").solvent(),
                solvent
            );

            let gbsa = h2_request_with_solvation(SolvationEnvironment::implicit(
                ImplicitSolvationModel::Gbsa,
                solvent,
            ));
            match validate_request(&gbsa) {
                Ok(validated) => {
                    assert!(
                        crate::backend::canonical_solvent_is_gfn2_gbsa_parameterized(solvent),
                        "GBSA unexpectedly accepted ALPB-only canonical solvent {}",
                        solvent.identifier()
                    );
                    assert_eq!(
                        validated.implicit_solvation.expect("GBSA input").solvent(),
                        solvent
                    );
                }
                Err(error) => {
                    assert!(
                        !crate::backend::canonical_solvent_is_gfn2_gbsa_parameterized(solvent),
                        "GBSA-supported canonical solvent {} was rejected: {error}",
                        solvent.identifier()
                    );
                    assert!(matches!(error, BackendError::UnsupportedScene(_)));
                    assert!(
                        error
                            .to_string()
                            .contains("No gas-phase, substitute-solvent")
                    );
                }
            }
        }
    }

    #[test]
    fn program_call_solvation_cross_validation_requires_exact_environment_provenance() {
        let alpb_water =
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water)
                .implicit_solvation();
        assert!(
            validate_program_call_solvation(
                "C:/xtb/xtb.exe input.xyz --gfn 2 --chrg 0 --uhf 0 --grad --json --wbo --norestart --alpb water",
                alpb_water,
            )
            .is_ok()
        );
        assert!(
            validate_program_call_solvation(
                "xtb input.xyz --gfn 2 --chrg 0 --uhf 0 --grad --json --wbo --norestart",
                None,
            )
            .is_ok()
        );

        for (program_call, expected) in [
            (
                "xtb input.xyz --gfn 2 --chrg 0 --uhf 0 --grad --json --wbo --norestart --alpb water",
                None,
            ),
            (
                "xtb input.xyz --gfn 2 --chrg 0 --uhf 0 --grad --json --wbo --norestart --gbsa water",
                alpb_water,
            ),
            (
                "xtb input.xyz --gfn 2 --chrg 0 --uhf 0 --grad --json --wbo --norestart --alpb methanol",
                alpb_water,
            ),
            (
                "xtb input.xyz --gfn 2 --chrg 0 --uhf 0 --grad --json --wbo --norestart --alpb water gsolv",
                alpb_water,
            ),
        ] {
            let error = validate_program_call_solvation(program_call, expected)
                .expect_err("mismatched environment provenance must invalidate output");
            assert!(matches!(error, BackendError::InvalidOutput(_)));
            assert!(
                error
                    .to_string()
                    .contains("output environment provenance does not match")
            );
        }
    }

    #[test]
    fn unsupported_gbsa_solvent_is_rejected_before_executable_availability_or_launch() {
        let request = h2_request_with_solvation(SolvationEnvironment::implicit(
            ImplicitSolvationModel::Gbsa,
            CanonicalSolvent::Ethanol,
        ));
        let backend = XtbBackend::from_executable(
            "definitely-not-a-present-xtb-executable-for-solvation-validation",
        );
        let error = backend
            .calculate_single_point(&request, &AtomicBool::new(false))
            .expect_err("unsupported GBSA input must fail before probing or launching xtb");
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        let message = error.to_string();
        assert!(message.contains("does not support gbsa with canonical solvent `ethanol`"));
        assert!(message.contains("No gas-phase, substitute-solvent"));
    }

    #[test]
    fn xyz_serialization_is_angstrom_and_exact_request_order() {
        let request = SinglePointRequest::new(
            vec![
                atom(1, 8, "O", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.5, -0.25, 1.0),
            ],
            1,
            1,
        );
        validate_request(&request).unwrap();
        let xyz = serialize_validated_xyz(&request);
        assert_eq!(
            xyz,
            concat!(
                "2\n",
                "interactive-qc GFN2-xTB single point; coordinates in angstrom\n",
                "O +0.0000000000000000e0 +0.0000000000000000e0 +0.0000000000000000e0\n",
                "H +5.0000000000000000e-1 -2.5000000000000000e-1 +1.0000000000000000e0\n"
            )
        );
    }

    #[test]
    fn version_banner_parser_is_conservative() {
        let banner = concat!(
            "      -----------------------------------------------------------      \n",
            "   * xtb version 6.8.0 (4b8c987) compiled by 'builder' on 2026-11-05\n"
        );
        assert_eq!(parse_xtb_version_banner(banner).as_deref(), Some("6.8.0"));
        assert_eq!(
            parse_xtb_version_banner("* xtb version 6.7.1 (abc)").as_deref(),
            Some("6.7.1")
        );
        assert_eq!(parse_xtb_version_banner("* xtb version 6.8"), None);
        assert_eq!(parse_xtb_version_banner("* xtb version 6.8.0-rc1"), None);
        assert_eq!(parse_xtb_version_banner("xtb release 6.8.0"), None);
    }

    #[test]
    fn gradient_fixture_parses_energy_gradient_and_input_order() {
        let parsed = parse_gradient_file(H2_GRADIENT, &["H", "H"], &h2_positions_bohr()).unwrap();
        assert!((parsed.energy_hartree - -0.98198369467).abs() < 1.0e-14);
        assert_eq!(parsed.gradient_hartree_per_bohr.len(), 2);
        assert!((parsed.gradient_hartree_per_bohr[0][2] - 0.021145212290869).abs() < 1.0e-15);
        assert!((parsed.gradient_hartree_per_bohr[1][2] - -0.021145212290869).abs() < 1.0e-15);
        assert_eq!(parsed.gradient_hartree_per_bohr[0][0], 0.0);
    }

    #[test]
    fn gradient_coordinates_are_cross_validated_in_bohr() {
        let angstrom_units_not_bohr = H2_GRADIENT.replace("1.39839733221913", "0.74000000000000");
        let error =
            parse_gradient_file(&angstrom_units_not_bohr, &["H", "H"], &h2_positions_bohr())
                .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("coordinate unit/order"));
    }

    #[test]
    fn wbo_fixture_parses_sparse_upper_triangle_in_input_order() {
        let parsed = parse_wbo_file(H2_WBO, 2).unwrap();
        assert_eq!(parsed.printed_pair_count, 1);
        assert_eq!(parsed.required_pair_count, 1);
        let report = parsed.into_sparse_report().unwrap();
        assert_eq!(report.entries().len(), 1);
        assert_eq!(report.entries()[0].first_index(), 0);
        assert_eq!(report.entries()[0].second_index(), 1);
        assert_eq!(report.entries()[0].value(), 1.0);
        assert_eq!(report.omission_upper_bound(), 0.1);
    }

    #[test]
    fn empty_wbo_file_is_incomplete_but_exact_sparse_evidence_for_two_atoms() {
        let parsed = parse_wbo_file("", 2).unwrap();
        assert_eq!(parsed.printed_pair_count, 0);
        assert_eq!(parsed.required_pair_count, 1);
        let report = parsed.into_sparse_report().unwrap();
        assert!(report.entries().is_empty());
        assert_eq!(report.omission_upper_bound(), 0.1);
    }

    #[test]
    fn empty_wbo_file_is_vacuously_complete_sparse_evidence_for_one_atom() {
        let parsed = parse_wbo_file("", 1).unwrap();
        assert_eq!(parsed.printed_pair_count, 0);
        assert_eq!(parsed.required_pair_count, 0);
        let report = parsed.into_sparse_report().unwrap();
        assert!(report.entries().is_empty());
        assert_eq!(report.omission_upper_bound(), 0.1);
    }

    #[test]
    fn stdout_convergence_evidence_distinguishes_success_failure_and_missing() {
        assert!(matches!(
            inspect_convergence("   *** convergence criteria satisfied after 7 iterations ***"),
            ConvergenceEvidence::Satisfied(_)
        ));
        assert!(matches!(
            inspect_convergence(
                "   *** convergence criteria cannot be satisfied within 1 iterations ***"
            ),
            ConvergenceEvidence::Failed(_)
        ));
        assert!(matches!(
            inspect_convergence("ordinary output"),
            ConvergenceEvidence::Missing
        ));
    }

    #[test]
    fn xtbout_json_fixture_parses_metadata() {
        let metadata = parse_xtbout_json(H2_XTBOUT_JSON, 2).unwrap();
        assert!((metadata.total_energy_hartree - -0.98198369).abs() < 1.0e-14);
        assert_eq!(metadata.backend_version, "6.8.0");
        assert_eq!(metadata.electron_count, 2);
        assert_eq!(metadata.unpaired_electrons, 0);
    }

    #[test]
    fn output_cross_validation_rejects_energy_method_version_and_order_mismatch() {
        let wrong_version = H2_XTBOUT_JSON.replace("6.8.0 (testhash)", "6.7.1 (testhash)");
        assert!(matches!(
            parse_xtbout_json(&wrong_version, 2),
            Err(BackendError::InvalidOutput(_))
        ));

        let wrong_method = H2_XTBOUT_JSON.replace("GFN2-xTB", "GFN1-xTB");
        assert!(matches!(
            parse_xtbout_json(&wrong_method, 2),
            Err(BackendError::InvalidOutput(_))
        ));

        assert!(matches!(
            parse_gradient_file(H2_GRADIENT, &["H", "O"], &h2_positions_bohr()),
            Err(BackendError::InvalidOutput(_))
        ));

        let fixture_dir = tempfile::tempdir().unwrap();
        let wrong_energy_json = H2_XTBOUT_JSON.replace("-0.98198369", "-0.9");
        fs::write(fixture_dir.path().join("xtbout.json"), wrong_energy_json).unwrap();
        fs::write(fixture_dir.path().join("gradient"), H2_GRADIENT).unwrap();
        fs::write(fixture_dir.path().join("wbo"), H2_WBO).unwrap();
        let validated = validate_request(&h2_request()).unwrap();
        let error = parse_output_files(
            fixture_dir.path(),
            &validated,
            "*** convergence criteria satisfied after 7 iterations ***",
            "normal termination of xtb\n",
        )
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("energy disagreement"));
    }

    #[test]
    fn complete_files_without_positive_convergence_evidence_are_not_accepted() {
        let fixture_dir = tempfile::tempdir().unwrap();
        fs::write(fixture_dir.path().join("xtbout.json"), H2_XTBOUT_JSON).unwrap();
        fs::write(fixture_dir.path().join("gradient"), H2_GRADIENT).unwrap();
        fs::write(fixture_dir.path().join("wbo"), H2_WBO).unwrap();
        let validated = validate_request(&h2_request()).unwrap();
        let error = parse_output_files(
            fixture_dir.path(),
            &validated,
            "ordinary output",
            "normal termination of xtb\n",
        )
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("convergence criteria satisfied"));
    }

    #[test]
    fn complete_files_without_normal_termination_are_not_accepted() {
        let fixture_dir = tempfile::tempdir().unwrap();
        fs::write(fixture_dir.path().join("xtbout.json"), H2_XTBOUT_JSON).unwrap();
        fs::write(fixture_dir.path().join("gradient"), H2_GRADIENT).unwrap();
        fs::write(fixture_dir.path().join("wbo"), H2_WBO).unwrap();
        let validated = validate_request(&h2_request()).unwrap();
        let error = parse_output_files(
            fixture_dir.path(),
            &validated,
            "*** convergence criteria satisfied after 7 iterations ***",
            "",
        )
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("normal termination"));
    }

    #[test]
    fn incomplete_wbo_report_is_not_materialized_as_zeros() {
        let fixture_dir = tempfile::tempdir().unwrap();
        fs::write(fixture_dir.path().join("xtbout.json"), H2_XTBOUT_JSON).unwrap();
        fs::write(fixture_dir.path().join("gradient"), H2_GRADIENT).unwrap();
        fs::write(fixture_dir.path().join("wbo"), "").unwrap();
        let validated = validate_request(&h2_request()).unwrap();
        let parsed = parse_output_files(
            fixture_dir.path(),
            &validated,
            "*** convergence criteria satisfied after 7 iterations ***",
            "normal termination of xtb\n",
        )
        .unwrap();
        let report = parsed
            .bond_order_evidence
            .as_ref()
            .and_then(BondOrderEvidence::as_sparse_report)
            .expect("an empty sparse file is exact empty sparse evidence, not a dense matrix");
        assert!(report.entries().is_empty());
        assert_eq!(report.omission_upper_bound(), 0.1);
        assert!(parsed.bond_order_evidence.is_some());
        assert_eq!(parsed.wbo_printed_pair_count, 0);
        assert_eq!(parsed.wbo_required_pair_count, 1);
    }

    #[test]
    fn missing_one_atom_wbo_is_unavailable_without_failing_energy_gradient() {
        let fixture_dir = tempfile::tempdir().unwrap();
        fs::write(fixture_dir.path().join("xtbout.json"), H1_XTBOUT_JSON).unwrap();
        fs::write(fixture_dir.path().join("gradient"), H1_GRADIENT).unwrap();
        let validated = validate_request(&h1_request()).unwrap();
        let parsed = parse_output_files(
            fixture_dir.path(),
            &validated,
            "*** convergence criteria satisfied after 3 iterations ***",
            "normal termination of xtb\n",
        )
        .expect("a one-atom system has no off-diagonal WBO data that could be missing");

        assert!(parsed.bond_order_evidence.is_none());
        assert_eq!(parsed.wbo_printed_pair_count, 0);
        assert_eq!(parsed.wbo_required_pair_count, 0);
        assert_eq!(parsed.gradient_hartree_per_bohr.len(), 1);
    }

    #[test]
    fn empty_one_atom_wbo_is_vacuously_complete_sparse_evidence_in_output_files() {
        let fixture_dir = tempfile::tempdir().unwrap();
        fs::write(fixture_dir.path().join("xtbout.json"), H1_XTBOUT_JSON).unwrap();
        fs::write(fixture_dir.path().join("gradient"), H1_GRADIENT).unwrap();
        fs::write(fixture_dir.path().join("wbo"), "").unwrap();
        let validated = validate_request(&h1_request()).unwrap();
        let parsed = parse_output_files(
            fixture_dir.path(),
            &validated,
            "*** convergence criteria satisfied after 3 iterations ***",
            "normal termination of xtb\n",
        )
        .unwrap();

        let report = parsed
            .bond_order_evidence
            .as_ref()
            .and_then(BondOrderEvidence::as_sparse_report)
            .expect("an explicitly empty one-atom file is vacuous sparse evidence");
        assert!(report.entries().is_empty());
        assert_eq!(report.omission_upper_bound(), 0.1);
        assert_eq!(parsed.wbo_printed_pair_count, 0);
        assert_eq!(parsed.wbo_required_pair_count, 0);
    }

    #[test]
    fn xtbout_valence_electron_count_is_cross_validated() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let wrong_electrons =
            H2_XTBOUT_JSON.replace("\"number of electrons\": 2", "\"number of electrons\": 3");
        fs::write(fixture_dir.path().join("xtbout.json"), wrong_electrons).unwrap();
        fs::write(fixture_dir.path().join("gradient"), H2_GRADIENT).unwrap();
        fs::write(fixture_dir.path().join("wbo"), H2_WBO).unwrap();
        let validated = validate_request(&h2_request()).unwrap();
        let error = parse_output_files(
            fixture_dir.path(),
            &validated,
            "*** convergence criteria satisfied after 7 iterations ***",
            "normal termination of xtb\n",
        )
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("explicit valence electrons"));
    }

    #[test]
    fn subthreshold_zero_or_negative_wbo_values_are_rejected_as_contract_inconsistent() {
        // Native xtb 6.8.0's writer uses a strict `wbo > 0.1` print condition.
        // These rows are therefore impossible in authentic pinned output even
        // though small or negative bond orders are not scientifically invalid in
        // the generic sparse representation.
        for value in ["-0.25", "0.0", "0.05", "0.1"] {
            let error = parse_wbo_file(&format!("1 2 {value}\n"), 2).unwrap_err();
            assert!(matches!(error, BackendError::InvalidOutput(_)));
            assert!(
                error
                    .to_string()
                    .contains("not strictly greater than the documented 0.1 print threshold"),
                "value {value} should be rejected as pinned-output-inconsistent: {error}"
            );
        }

        let parsed = parse_wbo_file("1 2 0.100001\n", 2).unwrap();
        assert_eq!(parsed.printed_pair_count, 1);
        assert_eq!(parsed.required_pair_count, 1);
        let report = parsed.into_sparse_report().unwrap();
        assert_eq!(report.entries()[0].value(), 0.100001);
        assert_eq!(report.omission_upper_bound(), 0.1);
    }

    #[test]
    fn malformed_or_nonfinite_wbo_values_are_invalid_output() {
        for token in ["not-a-number", "NaN", "inf", "-inf", "1e999"] {
            let error = parse_wbo_file(&format!("1 2 {token}\n"), 2).unwrap_err();
            assert!(matches!(error, BackendError::InvalidOutput(_)));
            assert!(
                error.to_string().contains("not finite"),
                "token {token} should be rejected as malformed/non-finite evidence: {error}"
            );
        }
    }

    #[test]
    fn partial_wbo_file_leaves_unprinted_pairs_omitted_not_zero() {
        let parsed = parse_wbo_file("1 2 0.7\n", 3).unwrap();
        assert_eq!(parsed.printed_pair_count, 1);
        assert_eq!(parsed.required_pair_count, 3);

        let report = parsed.into_sparse_report().unwrap();
        assert_eq!(report.entries().len(), 1);
        assert_eq!(report.entries()[0].first_index(), 0);
        assert_eq!(report.entries()[0].second_index(), 1);
        assert_eq!(report.entries()[0].value(), 0.7);
        assert_eq!(report.omission_upper_bound(), 0.1);
    }

    #[test]
    fn zero_based_wbo_index_is_rejected_before_zero_based_conversion() {
        // Regression test for the sparse-parser underflow: `0 1 ...` must be a
        // validation error, not a panic when converting xtb's one-based indices.
        let error = parse_wbo_file("0 1 0.5\n", 2).unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("indices (0, 1)"));
        assert!(error.to_string().contains("one-based"));
    }

    #[test]
    fn diagonal_and_lower_triangle_wbo_rows_are_rejected() {
        for (text, indices) in [
            ("1 1 0.5\n", "indices (1, 1)"),
            ("2 1 0.5\n", "indices (2, 1)"),
            ("3 2 0.5\n", "indices (3, 2)"),
        ] {
            let error = parse_wbo_file(text, 3).unwrap_err();
            assert!(matches!(error, BackendError::InvalidOutput(_)));
            assert!(error.to_string().contains(indices));
            assert!(
                error
                    .to_string()
                    .contains("strict one-based upper-triangular")
            );
        }
    }

    #[test]
    fn duplicate_and_out_of_range_wbo_rows_are_rejected() {
        let duplicate = parse_wbo_file("1 2 0.5\n1 2 0.6\n", 3).unwrap_err();
        assert!(matches!(duplicate, BackendError::InvalidOutput(_)));
        assert!(duplicate.to_string().contains("pair (1, 2) is duplicated"));

        let out_of_range = parse_wbo_file("1 4 0.5\n", 3).unwrap_err();
        assert!(matches!(out_of_range, BackendError::InvalidOutput(_)));
        assert!(out_of_range.to_string().contains("indices (1, 4)"));
        assert!(
            out_of_range
                .to_string()
                .contains("strict one-based upper-triangular range for 3 atoms")
        );
    }

    #[test]
    fn malformed_output_shapes_are_invalid_output() {
        assert!(matches!(
            parse_gradient_file("", &["H", "H"], &h2_positions_bohr()),
            Err(BackendError::InvalidOutput(_))
        ));

        let wrong_coordinate_shape = concat!(
            "$grad\n",
            "  cycle = 0 SCF energy = -1.0 |dE/dxyz| = 0.0\n",
            "  0.0 0.0 H\n",
            "  0.0 0.0 0.0 H\n",
            "  0.0 0.0 0.0\n",
            "  0.0 0.0 0.0\n",
            "$end\n"
        );
        assert!(matches!(
            parse_gradient_file(wrong_coordinate_shape, &["H", "H"], &h2_positions_bohr()),
            Err(BackendError::InvalidOutput(_))
        ));

        assert!(matches!(
            parse_wbo_file("1 2\n", 2),
            Err(BackendError::InvalidOutput(_))
        ));
        assert!(matches!(
            parse_wbo_file("1 3 0.5\n", 2),
            Err(BackendError::InvalidOutput(_))
        ));
        let zero_based = parse_wbo_file("0 1 0.5\n", 2).unwrap_err();
        assert!(matches!(zero_based, BackendError::InvalidOutput(_)));
        assert!(zero_based.to_string().contains("one-based"));
        assert!(matches!(
            parse_wbo_file("1 2 0.5\n1 2 0.5\n", 2),
            Err(BackendError::InvalidOutput(_))
        ));
        assert!(matches!(
            parse_xtbout_json("{not json", 2),
            Err(BackendError::InvalidOutput(_))
        ));
        assert!(matches!(
            parse_xtbout_json(H2_XTBOUT_JSON, 3),
            Err(BackendError::InvalidOutput(_))
        ));
    }

    #[test]
    fn validation_rejects_exactly_coincident_nuclei_before_spawning() {
        let request = SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 0.0),
            ],
            0,
            1,
        );
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("exactly coincident nuclei"));
    }

    #[test]
    fn unsupported_atomic_number_is_rejected_before_spawning() {
        let request = SinglePointRequest::new(vec![atom(1, 87, "Fr", 0.0, 0.0, 0.0)], 0, 2);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("1 <= Z <= 86"));
    }

    #[test]
    fn partially_occupied_f_in_core_lanthanides_are_explicitly_unsupported() {
        for (z, symbol) in [(58, "Ce"), (64, "Gd"), (70, "Yb")] {
            let request = SinglePointRequest::new(vec![atom(1, z, symbol, 0.0, 0.0, 0.0)], 0, 1);
            let error = validate_request(&request).unwrap_err();
            assert!(matches!(error, BackendError::UnsupportedScene(_)));
            assert!(error.to_string().contains("f-in-core"));
        }

        // La and Lu are the unambiguous endpoints of the series: their implicit
        // 4f shells are empty or full in xTB's three-valence-electron model, so
        // an odd physical/valence electron count and a doublet state agree.
        for (z, symbol) in [(57, "La"), (71, "Lu")] {
            let request = SinglePointRequest::new(vec![atom(1, z, symbol, 0.0, 0.0, 0.0)], 0, 2);
            validate_request(&request).unwrap();
        }
    }

    #[test]
    fn element_verdict_query_and_validate_request_agree_for_every_atomic_number() {
        use crate::backend::{ElementBackendVerdict, element_backend_verdict};

        // The query is a restatement of this adapter's static input-validation
        // element exclusions from shared constants/helpers. Exhaustive coverage
        // of the entire u16 atomic-number input domain makes any drift between
        // the two a test failure rather than a silent UI inconsistency.
        for z in 0..=u16::MAX {
            let symbol = canonical_symbol(z).unwrap_or("Xx");
            // Neutral atom with the lowest valid multiplicity for its electron
            // parity, so elements without a static exclusion pass input
            // validation completely rather than failing on spin/electron
            // bookkeeping that the per-element verdict does not cover.
            let multiplicity = if z % 2 == 0 { 1 } else { 2 };
            let request =
                SinglePointRequest::new(vec![atom(1, z, symbol, 0.0, 0.0, 0.0)], 0, multiplicity);
            let validation = validate_request(&request);
            match element_backend_verdict(BackendKind::Xtb, z) {
                ElementBackendVerdict::Excluded { reason } => {
                    let error = validation.unwrap_err();
                    assert!(
                        matches!(error, BackendError::UnsupportedScene(_)),
                        "Z={z}: excluded elements must be refused as unsupported input, got {error}"
                    );
                    assert!(
                        error.to_string().contains(reason),
                        "Z={z}: validation error must carry the exact shared exclusion reason `{reason}`, got `{error}`"
                    );
                }
                ElementBackendVerdict::NoKnownExclusion => {
                    assert!(
                        validation.is_ok(),
                        "Z={z}: no static exclusion is pinned, so a valid neutral-atom request must pass input validation (this is still not a support claim); got {}",
                        validation.unwrap_err()
                    );
                }
            }
        }
    }

    #[test]
    fn element_verdict_boundary_values_match_documented_xtb_exclusions() {
        use crate::backend::{ElementBackendVerdict, element_backend_verdict};

        // Boundary-focused documentation test: Z=0 and Z>86 are the range
        // exclusion, Ce-Yb the f-in-core exclusion, and La/Lu plus the rest of
        // 1..=86 carry no known exclusion (never a support claim).
        for z in [0, 87, 118, u16::MAX] {
            assert_eq!(
                element_backend_verdict(BackendKind::Xtb, z),
                ElementBackendVerdict::Excluded {
                    reason: XTB_Z_RANGE_EXCLUSION_REASON
                }
            );
        }
        for z in [58, 64, 70] {
            assert_eq!(
                element_backend_verdict(BackendKind::Xtb, z),
                ElementBackendVerdict::Excluded {
                    reason: XTB_F_IN_CORE_EXCLUSION_REASON
                }
            );
        }
        for z in [1, 30, 57, 71, 86] {
            assert_eq!(
                element_backend_verdict(BackendKind::Xtb, z),
                ElementBackendVerdict::NoKnownExclusion
            );
        }
    }

    #[test]
    fn invalid_multiplicity_is_guarded_without_underflow() {
        let request = SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 0.74),
            ],
            0,
            0,
        );
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("multiplicity"));
    }

    #[test]
    fn physically_incompatible_multiplicity_is_rejected_before_spawning() {
        let parity_invalid = SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 0.74),
            ],
            0,
            2,
        );
        let error = validate_request(&parity_invalid).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("same parity"));

        let too_many_unpaired = SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 0.74),
            ],
            0,
            5,
        );
        let error = validate_request(&too_many_unpaired).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(
            error
                .to_string()
                .contains("exceeding the physical electron count")
        );
    }

    #[test]
    fn xtb_valence_space_spin_state_is_validated_before_spawning() {
        // Neutral Zn has thirty physical electrons, but xTB's d10-in-core
        // representation has only two explicit valence electrons. Four
        // unpaired electrons are compatible with the all-electron parity yet
        // impossible in the calculation xtb actually performs.
        let too_many_valence_unpaired =
            SinglePointRequest::new(vec![atom(1, 30, "Zn", 0.0, 0.0, 0.0)], 0, 5);
        let error = validate_request(&too_many_valence_unpaired).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(
            error
                .to_string()
                .contains("explicit GFN2 valence-electron count")
        );

        // Gd is inside the fixed f-in-core lanthanide range. The adapter
        // rejects it before spawning because total physical multiplicity
        // cannot be mapped unambiguously onto xTB's explicit-valence --uhf.
        let ambiguous_f_in_core =
            SinglePointRequest::new(vec![atom(1, 64, "Gd", 0.0, 0.0, 0.0)], 0, 1);
        let error = validate_request(&ambiguous_f_in_core).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(
            error
                .to_string()
                .contains("no unambiguous spin-state mapping")
        );
    }

    #[test]
    fn charge_leaving_no_xtb_valence_electrons_is_explicitly_unsupported() {
        // O6+ still has two physical 1s electrons, but xTB's explicit valence
        // space has no electrons left (6 neutral valence electrons minus +6).
        let request = SinglePointRequest::new(vec![atom(1, 8, "O", 0.0, 0.0, 0.0)], 6, 1);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("explicit GFN2 valence space"));
    }

    #[test]
    fn valence_electron_table_records_xtb_effective_core_conventions() {
        assert_eq!(gfn2_valence_electron_count(8), Some(6));
        assert_eq!(gfn2_valence_electron_count(30), Some(2));
        assert_eq!(gfn2_valence_electron_count(48), Some(2));
        assert_eq!(gfn2_valence_electron_count(57), Some(3));
        assert_eq!(gfn2_valence_electron_count(71), Some(3));
        assert_eq!(gfn2_valence_electron_count(72), Some(4));
        assert_eq!(gfn2_valence_electron_count(80), Some(2));
        assert_eq!(gfn2_valence_electron_count(86), Some(8));
    }

    #[test]
    fn mismatched_element_symbol_is_rejected() {
        let request = SinglePointRequest::new(vec![atom(1, 1, "He", 0.0, 0.0, 0.0)], 0, 2);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("ambiguous"));
    }

    #[test]
    fn archive_layout_candidates_prefer_normalized_bin_then_raw_stage_bin() {
        let root = Path::new("install-root");
        let executable = xtb_executable_name();
        let candidates = archive_layout_candidates(root);
        assert_eq!(candidates[0], root.join("bin").join(executable));
        assert_eq!(
            candidates[1],
            root.join("stage").join("bin").join(executable)
        );
    }

    fn write_discovery_executable(directory: &Path) -> PathBuf {
        let path = directory.join(xtb_executable_name());
        fs::write(&path, b"discovery fixture").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut permissions = fs::metadata(&path).unwrap().permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(&path, permissions).unwrap();
        }
        path
    }

    #[test]
    fn discovery_precedence_is_env_then_path_then_staged_layout() {
        let env_dir = tempfile::tempdir().unwrap();
        let path_dir = tempfile::tempdir().unwrap();
        let empty_path_dir = tempfile::tempdir().unwrap();
        let stage_root = tempfile::tempdir().unwrap();
        let env_executable = write_discovery_executable(env_dir.path());
        let path_executable = write_discovery_executable(path_dir.path());
        let stage_bin = stage_root.path().join("stage").join("bin");
        fs::create_dir_all(&stage_bin).unwrap();
        let staged_executable = write_discovery_executable(&stage_bin);
        let path_value = env::join_paths([path_dir.path()]).unwrap();
        let empty_path_value = env::join_paths([empty_path_dir.path()]).unwrap();
        let staged_roots = [stage_root.path().to_path_buf()];

        assert_eq!(
            discover_executable_from_values(
                Some(env_executable.as_os_str()),
                Some(path_value.as_os_str()),
                &staged_roots,
            )
            .unwrap(),
            env_executable
        );
        assert_eq!(
            discover_executable_from_values(None, Some(path_value.as_os_str()), &staged_roots)
                .unwrap(),
            path_executable
        );
        assert_eq!(
            discover_executable_from_values(
                None,
                Some(empty_path_value.as_os_str()),
                &staged_roots,
            )
            .unwrap(),
            staged_executable
        );
    }

    #[test]
    fn invalid_explicit_executable_override_does_not_silently_fall_back() {
        let env_dir = tempfile::tempdir().unwrap();
        let path_dir = tempfile::tempdir().unwrap();
        write_discovery_executable(path_dir.path());
        let missing_override = env_dir.path().join("missing-xtb");
        let path_value = env::join_paths([path_dir.path()]).unwrap();
        let error = discover_executable_from_values(
            Some(missing_override.as_os_str()),
            Some(path_value.as_os_str()),
            &[],
        )
        .unwrap_err();
        assert!(matches!(error, BackendError::Unavailable(_)));
        assert!(error.to_string().contains("authoritative"));
    }

    #[test]
    fn discovered_config_overrides_apply_numerics_and_preserve_executable() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let executable = fixture_dir.path().join("xtb");
        let discovered = XtbConfig::new(&executable);
        let overridden = apply_discovered_config_overrides(discovered, |config| {
            config
                .with_accuracy(0.1)?
                .with_parallel_threads(2)?
                .with_electronic_temperature_kelvin(400.0)
        })
        .unwrap();

        assert_eq!(overridden.executable(), executable.as_path());
        let settings = overridden.numerical_settings();
        assert_eq!(settings.accuracy(), 0.1);
        assert!(settings.accuracy_is_explicit());
        assert_eq!(settings.parallel_threads(), Some(2));
        assert_eq!(settings.electronic_temperature_kelvin(), 400.0);
        assert!(settings.electronic_temperature_is_explicit());
    }

    #[test]
    fn discovered_config_overrides_reject_replacing_executable() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let discovered = XtbConfig::new(fixture_dir.path().join("discovered-xtb"));
        let replacement = fixture_dir.path().join("replacement-xtb");
        let error = apply_discovered_config_overrides(discovered, |_config| {
            Ok(XtbConfig::new(replacement.clone()))
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::Adapter(_)));
        assert!(
            error
                .to_string()
                .contains("preserve the discovered executable")
        );
    }

    #[derive(Clone, Copy)]
    enum FakeXtbKind {
        Success,
        MissingOutput,
        MissingWbo,
        NonzeroExit,
        Nonconverged,
        WrongVersion,
    }

    fn write_fake_xtb(directory: &Path, kind: FakeXtbKind) -> PathBuf {
        #[cfg(windows)]
        let (file_name, script) = ("xtb.bat", windows_fake_xtb_script(kind));
        #[cfg(not(windows))]
        let (file_name, script) = ("xtb", unix_fake_xtb_script(kind));

        let path = directory.join(file_name);
        fs::write(&path, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut permissions = fs::metadata(&path).unwrap().permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(&path, permissions).unwrap();
        }
        path
    }

    #[cfg(windows)]
    fn windows_fake_xtb_script(kind: FakeXtbKind) -> String {
        let version = match kind {
            FakeXtbKind::WrongVersion => "6.7.1",
            _ => "6.8.0",
        };
        let mut script = format!(
            "@echo off\r\nif \"%~1\"==\"--version\" (\r\n    echo   * xtb version {version} fake\r\n    exit /b 0\r\n)\r\n"
        );
        match kind {
            FakeXtbKind::Success => script.push_str(concat!(
                "copy /Y \"%~dp0xtbout.fixture\" xtbout.json >nul\r\n",
                "if errorlevel 1 exit /b 1\r\n",
                "copy /Y \"%~dp0gradient.fixture\" gradient >nul\r\n",
                "if errorlevel 1 exit /b 1\r\n",
                "copy /Y \"%~dp0wbo.fixture\" wbo >nul\r\n",
                "if errorlevel 1 exit /b 1\r\n",
                "echo   *** convergence criteria satisfied after 7 iterations ***\r\n",
                "echo normal termination of xtb 1>&2\r\n",
                "exit /b 0\r\n"
            )),
            FakeXtbKind::MissingOutput => script.push_str(concat!(
                "echo   *** convergence criteria satisfied after 7 iterations ***\r\n",
                "echo normal termination of xtb 1>&2\r\n",
                "exit /b 0\r\n"
            )),
            FakeXtbKind::MissingWbo => script.push_str(concat!(
                "copy /Y \"%~dp0xtbout.fixture\" xtbout.json >nul\r\n",
                "if errorlevel 1 exit /b 1\r\n",
                "copy /Y \"%~dp0gradient.fixture\" gradient >nul\r\n",
                "if errorlevel 1 exit /b 1\r\n",
                "echo   *** convergence criteria satisfied after 7 iterations ***\r\n",
                "echo normal termination of xtb 1>&2\r\n",
                "exit /b 0\r\n"
            )),
            FakeXtbKind::NonzeroExit => script.push_str(concat!(
                "echo fatal native xtb failure\r\n",
                "exit /b 7\r\n"
            )),
            FakeXtbKind::Nonconverged => script.push_str(concat!(
                "type nul > .sccnotconverged\r\n",
                "echo   *** convergence criteria cannot be satisfied within 1 iterations ***\r\n",
                "echo -1- scf: Self consistent charge iterator did not converge\r\n",
                "exit /b 1\r\n"
            )),
            FakeXtbKind::WrongVersion => script.push_str("exit /b 0\r\n"),
        }
        script
    }

    #[cfg(not(windows))]
    fn unix_fake_xtb_script(kind: FakeXtbKind) -> String {
        let version = match kind {
            FakeXtbKind::WrongVersion => "6.7.1",
            _ => "6.8.0",
        };
        let mut script = format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n    echo '   * xtb version {version} fake'\n    exit 0\nfi\n"
        );
        match kind {
            FakeXtbKind::Success => script.push_str(concat!(
                "cp \"$(dirname \"$0\")/xtbout.fixture\" xtbout.json || exit 1\n",
                "cp \"$(dirname \"$0\")/gradient.fixture\" gradient || exit 1\n",
                "cp \"$(dirname \"$0\")/wbo.fixture\" wbo || exit 1\n",
                "echo '   *** convergence criteria satisfied after 7 iterations ***'\n",
                "echo 'normal termination of xtb' >&2\n",
                "exit 0\n"
            )),
            FakeXtbKind::MissingOutput => script.push_str(concat!(
                "echo '   *** convergence criteria satisfied after 7 iterations ***'\n",
                "echo 'normal termination of xtb' >&2\n",
                "exit 0\n"
            )),
            FakeXtbKind::MissingWbo => script.push_str(concat!(
                "cp \"$(dirname \"$0\")/xtbout.fixture\" xtbout.json || exit 1\n",
                "cp \"$(dirname \"$0\")/gradient.fixture\" gradient || exit 1\n",
                "echo '   *** convergence criteria satisfied after 7 iterations ***'\n",
                "echo 'normal termination of xtb' >&2\n",
                "exit 0\n"
            )),
            FakeXtbKind::NonzeroExit => {
                script.push_str(concat!("echo fatal native xtb failure\n", "exit 7\n"))
            }
            FakeXtbKind::Nonconverged => script.push_str(concat!(
                "touch .sccnotconverged\n",
                "echo '   *** convergence criteria cannot be satisfied within 1 iterations ***'\n",
                "echo '-1- scf: Self consistent charge iterator did not converge'\n",
                "exit 1\n"
            )),
            FakeXtbKind::WrongVersion => script.push_str("exit 0\n"),
        }
        script
    }

    fn write_success_fixtures(directory: &Path) {
        fs::write(directory.join("xtbout.fixture"), H2_XTBOUT_JSON).unwrap();
        fs::write(directory.join("gradient.fixture"), H2_GRADIENT).unwrap();
        fs::write(directory.join("wbo.fixture"), H2_WBO).unwrap();
    }

    #[test]
    fn probe_fake_xtb_records_exact_native_provenance() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::Success);
        let backend = XtbBackend::from_executable(executable.clone());
        let descriptor = backend.probe().unwrap();
        assert_eq!(descriptor.kind(), BackendKind::Xtb);
        assert_eq!(descriptor.backend_version(), Some("6.8.0"));
        assert_eq!(descriptor.method_name(), "GFN2-xTB");
        assert!(
            descriptor
                .method_version()
                .unwrap()
                .contains("native xtb 6.8.0 executable")
        );
        assert!(descriptor.method_version().unwrap().contains("not tblite"));
        let provenance = descriptor.method_version().unwrap();
        assert!(provenance.contains("scc accuracy=1 (effective xtb default; --acc not supplied)"));
        assert!(provenance.contains("parallel threads=unpinned xtb/OpenMP runtime default"));
        assert!(provenance.contains(
            "electronic temperature=300 K (effective xtb default; --etemp not supplied)"
        ));
        assert!(provenance.contains("not a complete inventory"));
        assert_eq!(descriptor.executable().unwrap(), &executable);
    }

    #[test]
    fn probe_with_custom_numerics_records_explicit_settings_provenance() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::Success);
        let config = XtbConfig::new(executable)
            .with_accuracy(0.25)
            .unwrap()
            .with_parallel_threads(3)
            .unwrap()
            .with_electronic_temperature_kelvin(450.5)
            .unwrap();
        let backend = XtbBackend::from_config(config);
        let descriptor = backend.probe().unwrap();
        let provenance = descriptor.method_version().unwrap();
        assert!(provenance.contains("scc accuracy=0.25 (explicit --acc)"));
        assert!(provenance.contains("parallel threads=3 (explicit --parallel"));
        assert!(provenance.contains("OMP_NUM_THREADS"));
        assert!(provenance.contains("OPENBLAS_NUM_THREADS"));
        assert!(provenance.contains("MKL_NUM_THREADS"));
        assert!(provenance.contains("electronic temperature=450.5 K (explicit --etemp)"));
        assert!(provenance.contains("not a complete inventory"));
    }

    #[test]
    fn probe_rejects_wrong_exact_xtb_version() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::WrongVersion);
        let backend = XtbBackend::from_executable(executable);
        let error = backend.probe().unwrap_err();
        assert!(matches!(error, BackendError::Unavailable(_)));
        assert!(error.to_string().contains("expected exactly 6.8.0"));
        assert!(error.to_string().contains("found 6.7.1"));
    }

    #[test]
    fn successful_fake_calculation_validates_output_shape_and_provenance() {
        let fixture_dir = tempfile::tempdir().unwrap();
        write_success_fixtures(fixture_dir.path());
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::Success);
        let backend = XtbBackend::from_executable(executable);
        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();

        assert!(output.converged());
        assert!((output.energy_hartree() - -0.98198369467).abs() < 1.0e-14);
        assert_eq!(output.gradient_hartree_per_bohr().len(), 2);
        assert_eq!(output.backend_version(), Some("6.8.0"));
        assert_eq!(output.method_name(), "GFN2-xTB");
        assert!(output.method_version().unwrap().contains("not tblite"));
        let report = output
            .bond_order_evidence()
            .and_then(BondOrderEvidence::as_sparse_report)
            .expect("native xtb WBO evidence must remain sparse");
        assert_eq!(report.entries().len(), 1);
        assert_eq!(report.entries()[0].first_index(), 0);
        assert_eq!(report.entries()[0].second_index(), 1);
        assert_eq!(report.entries()[0].value(), 1.0);
        assert_eq!(report.omission_upper_bound(), 0.1);
        assert!(output.bond_order_matrix().is_none());
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("stdout tail"))
        );
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("complete sparse WBO report"))
        );
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("normal termination"))
        );
        assert!(
            output
                .method_version()
                .unwrap()
                .contains("scc accuracy=1 (effective xtb default; --acc not supplied)")
        );
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("configured numerics")
                    && line.contains("not a complete inventory")
                    && line.contains("electronic temperature=300 K"))
        );
        assert!(output.diagnostics().iter().any(
            |line| line.contains("electronic input provenance")
                && line.contains("total charge 0 e")
                && line.contains("total spin multiplicity 1")
                && line.contains("--uhf` was derived exactly as M-1 = 0")
        ));
    }

    #[test]
    fn successful_fake_calculation_records_custom_numerical_settings_provenance() {
        let fixture_dir = tempfile::tempdir().unwrap();
        write_success_fixtures(fixture_dir.path());
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::Success);
        let config = XtbConfig::new(executable)
            .with_accuracy(0.25)
            .unwrap()
            .with_parallel_threads(3)
            .unwrap()
            .with_electronic_temperature_kelvin(450.5)
            .unwrap();
        let backend = XtbBackend::from_config(config);
        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();

        let provenance = output.method_version().unwrap();
        assert!(provenance.contains("scc accuracy=0.25 (explicit --acc)"));
        assert!(provenance.contains("parallel threads=3 (explicit --parallel"));
        assert!(provenance.contains("electronic temperature=450.5 K (explicit --etemp)"));
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("scc accuracy=0.25")
                    && line.contains("parallel threads=3")
                    && line.contains("electronic temperature=450.5 K")
                    && line.contains("not a complete inventory"))
        );
    }

    #[test]
    fn zero_exit_with_missing_required_output_is_invalid_output() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::MissingOutput);
        let backend = XtbBackend::from_executable(executable);
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("xtbout.json"));
        assert!(error.to_string().contains("stdout tail"));
    }

    #[test]
    fn zero_exit_with_missing_wbo_for_two_atoms_is_invalid_output() {
        let fixture_dir = tempfile::tempdir().unwrap();
        write_success_fixtures(fixture_dir.path());
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::MissingWbo);
        let backend = XtbBackend::from_executable(executable);
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("`wbo`"));
        assert!(error.to_string().contains("missing or unreadable"));
    }

    #[test]
    fn nonzero_exit_is_backend_failure_not_success() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::NonzeroExit);
        let backend = XtbBackend::from_executable(executable);
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::BackendFailed(_)));
        assert!(error.to_string().contains("fatal native xtb failure"));
    }

    #[test]
    fn scc_marker_and_stdout_are_nonconvergence_even_before_output_parsing() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let executable = write_fake_xtb(fixture_dir.path(), FakeXtbKind::Nonconverged);
        let backend = XtbBackend::from_executable(executable);
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::NonConverged(_)));
        assert!(error.to_string().contains("did not converge"));
    }

    #[test]
    fn missing_explicit_executable_is_unavailable() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let missing = fixture_dir.path().join("missing-xtb");
        let backend = XtbBackend::from_executable(missing);
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::Unavailable(_)));
        assert!(error.to_string().contains("does not exist"));
    }

    #[test]
    fn cancellation_is_checked_before_any_input_or_executable_work() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let missing = fixture_dir.path().join("missing-xtb");
        let backend = XtbBackend::from_executable(missing);
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(true))
            .unwrap_err();
        assert!(matches!(error, BackendError::Cancelled));
    }

    #[test]
    #[ignore = "requires INTERACTIVE_QC_XTB_EXE to point at the official native xtb 6.8.0 executable"]
    fn real_xtb_probe_and_h2_single_point() {
        let executable = env::var_os(XTB_EXECUTABLE_ENV).expect(
            "set INTERACTIVE_QC_XTB_EXE to the native xtb 6.8.0 executable for this ignored test",
        );
        let backend = XtbBackend::from_executable(PathBuf::from(executable));
        let descriptor = backend.probe().unwrap();
        assert_eq!(descriptor.backend_version(), Some("6.8.0"));

        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();
        assert!(output.converged());
        assert!((output.energy_hartree() - -0.981983694666).abs() < 2.0e-8);
        assert_eq!(output.gradient_hartree_per_bohr().len(), 2);
        let report = output
            .bond_order_evidence()
            .and_then(BondOrderEvidence::as_sparse_report)
            .expect("native xtb WBO evidence must remain sparse");
        assert_eq!(report.entries().len(), 1);
        assert!((report.entries()[0].value() - 1.0).abs() < 1.0e-12);
        assert_eq!(report.entries()[0].first_index(), 0);
        assert_eq!(report.entries()[0].second_index(), 1);
    }

    #[test]
    #[ignore = "requires INTERACTIVE_QC_XTB_EXE to point at the official native xtb 6.8.0 executable"]
    fn real_xtb_explicit_numerical_settings_are_accepted() {
        let executable = env::var_os(XTB_EXECUTABLE_ENV).expect(
            "set INTERACTIVE_QC_XTB_EXE to the native xtb 6.8.0 executable for this ignored test",
        );
        let config = XtbConfig::new(PathBuf::from(executable))
            .with_accuracy(0.5)
            .unwrap()
            .with_parallel_threads(2)
            .unwrap()
            .with_electronic_temperature_kelvin(500.0)
            .unwrap();
        let backend = XtbBackend::from_config(config);
        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();

        assert!(output.converged());
        assert!(output.energy_hartree().is_finite());
        assert_eq!(output.gradient_hartree_per_bohr().len(), 2);
        let provenance = output.method_version().unwrap();
        assert!(provenance.contains("scc accuracy=0.5 (explicit --acc)"));
        assert!(provenance.contains("parallel threads=2 (explicit --parallel"));
        assert!(provenance.contains("electronic temperature=500 K (explicit --etemp)"));
    }

    #[test]
    #[ignore = "requires INTERACTIVE_QC_XTB_EXE to point at the official native xtb 6.8.0 executable"]
    fn real_xtb_charged_open_shell_h2plus_uses_requested_charge_and_uhf() {
        let executable = env::var_os(XTB_EXECUTABLE_ENV).expect(
            "set INTERACTIVE_QC_XTB_EXE to the native xtb 6.8.0 executable for this ignored test",
        );
        let backend = XtbBackend::from_executable(PathBuf::from(executable));
        let request = SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 1.0),
            ],
            1,
            2,
        );
        let output = backend
            .calculate_single_point(&request, &AtomicBool::new(false))
            .unwrap();
        assert!(output.converged());
        assert!((output.energy_hartree() - -0.31729242711).abs() < 2.0e-8);
        assert_eq!(output.gradient_hartree_per_bohr().len(), 2);
        let report = output
            .bond_order_evidence()
            .and_then(BondOrderEvidence::as_sparse_report)
            .expect("native xtb WBO evidence must remain sparse");
        assert_eq!(report.entries().len(), 1);
        assert!((report.entries()[0].value() - 0.5).abs() < 1.0e-12);
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("xtb electron count: 1"))
        );
    }

    #[test]
    #[ignore = "requires INTERACTIVE_QC_XTB_EXE to point at the official native xtb 6.8.0 executable"]
    fn real_xtb_water_sparse_wbo_is_not_fabricated() {
        let executable = env::var_os(XTB_EXECUTABLE_ENV).expect(
            "set INTERACTIVE_QC_XTB_EXE to the native xtb 6.8.0 executable for this ignored test",
        );
        let backend = XtbBackend::from_executable(PathBuf::from(executable));
        let request = SinglePointRequest::new(
            vec![
                atom(1, 8, "O", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.758602, 0.0, 0.504284),
                atom(3, 1, "H", -0.758602, 0.0, 0.504284),
            ],
            0,
            1,
        );
        let output = backend
            .calculate_single_point(&request, &AtomicBool::new(false))
            .unwrap();
        assert!(output.converged());
        assert!(output.energy_hartree().is_finite());
        assert!(output.energy_hartree() < 0.0);
        assert_eq!(output.gradient_hartree_per_bohr().len(), 3);
        let report = output
            .bond_order_evidence()
            .and_then(BondOrderEvidence::as_sparse_report)
            .expect("partial native xtb WBO evidence must remain sparse rather than becoming dense zero-fill");
        assert_eq!(report.entries().len(), 2);
        assert_eq!(report.omission_upper_bound(), 0.1);
        assert!(output.bond_order_matrix().is_none());
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("sparse WBO report (2/3 off-diagonal atom pairs)"))
        );
    }

    fn assert_real_xtb_water_solvation_execution_evidence(
        model: ImplicitSolvationModel,
        expected_flag: &str,
    ) {
        let executable = env::var_os(XTB_EXECUTABLE_ENV).expect(
            "set INTERACTIVE_QC_XTB_EXE to the native xtb 6.8.0 executable for this ignored test",
        );
        let backend = XtbBackend::from_executable(PathBuf::from(executable));
        let request = h2o_request_with_solvation(model, CanonicalSolvent::Water);
        let atom_count = request.atoms().len();
        let output = backend
            .calculate_single_point(&request, &AtomicBool::new(false))
            .unwrap_or_else(|error| {
                panic!(
                    "real native xtb {} water single point must execute successfully: {error}",
                    model.identifier()
                )
            });

        assert!(output.converged());
        assert!(output.energy_hartree().is_finite());
        assert!(output.energy_hartree() < 0.0);
        assert_eq!(output.gradient_hartree_per_bohr().len(), atom_count);
        assert!(
            output
                .gradient_hartree_per_bohr()
                .iter()
                .flatten()
                .all(|component| component.is_finite()),
            "every gradient component must be finite: {:?}",
            output.gradient_hartree_per_bohr()
        );
        assert_eq!(output.backend_version(), Some(XTB_PINNED_VERSION));
        assert_eq!(output.method_name(), XTB_METHOD_NAME);
        let provenance = output
            .method_version()
            .expect("native xtb calculations must carry implementation provenance");
        let expected_provenance_prefix = format!(
            "native xtb {XTB_PINNED_VERSION} executable (not tblite or xtb-python); configured numerics"
        );
        assert!(
            provenance.starts_with(expected_provenance_prefix.as_str()),
            "unexpected implementation provenance: {provenance}"
        );
        assert!(
            output.diagnostics().iter().any(|line| {
                line.starts_with("scf convergence:")
                    && line.contains("convergence criteria satisfied")
            }),
            "missing explicit native convergence evidence in diagnostics: {:?}",
            output.diagnostics()
        );

        let report = output
            .bond_order_evidence()
            .and_then(BondOrderEvidence::as_sparse_report)
            .expect(
                "native xtb WBO evidence must remain sparse rather than becoming dense zero-fill",
            );
        assert_eq!(report.omission_upper_bound(), XTB_WBO_OMISSION_UPPER_BOUND);
        // The robust water fixture exercises partial sparse-report handling without
        // making a numerical bond-order accuracy claim: native xtb prints the two
        // input-order O-H pairs and omits the H-H pair below its print threshold.
        let printed_pairs: Vec<(usize, usize)> = report
            .entries()
            .iter()
            .map(|entry| (entry.first_index(), entry.second_index()))
            .collect();
        assert_eq!(
            printed_pairs,
            vec![(0, 1), (0, 2)],
            "sparse WBO pairs must preserve exact input atom-order mapping and omission behavior"
        );
        for entry in report.entries() {
            assert!(entry.first_index() < entry.second_index());
            assert!(entry.second_index() < atom_count);
            assert!(entry.value().is_finite());
            assert!(
                entry.value() > XTB_WBO_OMISSION_UPPER_BOUND,
                "pinned xtb prints sparse WBO rows only above its documented omission threshold"
            );
        }
        assert!(output.bond_order_matrix().is_none());
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("sparse WBO report (2/3 off-diagonal atom pairs)")),
            "missing sparse-WBO omission-count diagnostic: {:?}",
            output.diagnostics()
        );

        let solvation_line = output
            .diagnostics()
            .iter()
            .find(|line| line.starts_with("solvation input provenance:"))
            .unwrap_or_else(|| {
                panic!(
                    "missing solvation provenance diagnostic: {:?}",
                    output.diagnostics()
                )
            });
        let expected_model = format!("model `{}`", model.identifier());
        let expected_argv = format!("xtb argv tokens `{expected_flag} water`");
        assert!(
            solvation_line.contains(expected_model.as_str()),
            "solvation diagnostic lacks exact model mapping `{expected_model}`: {solvation_line}"
        );
        assert!(
            solvation_line.contains("canonical solvent `water`"),
            "solvation diagnostic lacks canonical water mapping: {solvation_line}"
        );
        assert!(
            solvation_line.contains(expected_argv.as_str()),
            "solvation diagnostic lacks exact argv pair `{expected_argv}`: {solvation_line}"
        );
        assert!(
            solvation_line.contains("xtb's default gsolv reference state"),
            "solvation diagnostic lacks the gsolv reference-state provenance: {solvation_line}"
        );
        assert!(
            solvation_line.contains("No gas-phase or substitute-solvent fallback was used"),
            "solvation diagnostic lacks fail-closed fallback provenance: {solvation_line}"
        );
    }

    #[test]
    #[ignore = "requires INTERACTIVE_QC_XTB_EXE to point at the official native xtb 6.8.0 executable"]
    fn real_xtb_water_alpb_water_single_point_execution_evidence() {
        assert_real_xtb_water_solvation_execution_evidence(ImplicitSolvationModel::Alpb, "--alpb");
    }

    #[test]
    #[ignore = "requires INTERACTIVE_QC_XTB_EXE to point at the official native xtb 6.8.0 executable"]
    fn real_xtb_water_gbsa_water_single_point_execution_evidence() {
        assert_real_xtb_water_solvation_execution_evidence(ImplicitSolvationModel::Gbsa, "--gbsa");
    }
}
