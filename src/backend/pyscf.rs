//! Blocking subprocess adapter for the pinned PySCF Python worker.
//!
//! This adapter implements exactly one conservative electronic-structure method:
//! B3LYP/def2-SVP through PySCF, using RKS when the simple spin mapping has zero
//! unpaired electrons and UKS otherwise. The DFT integration-grid level and
//! pruning setting, SCF convergence controls, memory limit, and native-library
//! thread count are all explicit adapter configuration rather than hidden
//! ambient settings.
//!
//! PySCF is Python-driven. The adapter therefore invokes a pinned versioned
//! worker (the embedded copy of `src/backend/pyscf_worker.py` by default)
//! through a Python interpreter and exchanges strict structured JSON on
//! stdin/stdout. It never parses PySCF log text as authoritative data. Energies
//! are hartree and returned gradients are
//! nuclear gradients in hartree/bohr, matching [`SinglePointOutput`]; conversion
//! to forces is deliberately left downstream.
//!
//! The default probe expects exactly PySCF 2.15.1. This is an implementation pin,
//! not a scientific-validation or cross-platform support claim. PySCF core is
//! Apache-2.0 licensed. No bond-order or population value is fabricated: only a
//! Mayer bond-order matrix actually returned by the worker can appear in the
//! output, and no population analysis is currently implemented.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use directories::{BaseDirs, ProjectDirs};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::backend::element_support::{PYSCF_MAX_ATOMIC_NUMBER, PYSCF_Z_RANGE_EXCLUSION_REASON};
use crate::backend::process::{CompletedProcess, run_process_with_input};
use crate::backend::reference_cases::{
    FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND, PYSCF_FD_DFT_GRID_LEVEL_MINIMUM,
};
use crate::backend::{
    BackendDescriptor, BackendError, BackendKind, BondOrderEvidence, QuantumBackend,
    SinglePointOutput, SinglePointRequest, validate_no_exactly_coincident_nuclei,
};

/// Environment variable selecting the Python interpreter/command.
///
/// The value may be an explicit interpreter path or a bare command name
/// resolvable through `PATH`. Discovery resolves a bare command to the first
/// usable `PATH` candidate and stores that file path, so changing the per-call
/// working directory cannot later reinterpret the command. The adapter invokes
/// it with `-I`, so a virtual-environment interpreter is the supported way to
/// use an isolated package installation; `PYTHONPATH` is deliberately ignored
/// by Python in that mode.
pub const PYSCF_PYTHON_ENV: &str = "INTERACTIVE_QC_PYSCF_PYTHON";

/// Environment variable selecting the pinned Python worker script.
pub const PYSCF_WORKER_ENV: &str = "INTERACTIVE_QC_PYSCF_WORKER";

/// Exact PySCF package version expected by default.
pub const PYSCF_PINNED_VERSION: &str = "2.15.1";

/// Canonical method/basis identifier returned in backend metadata.
pub const PYSCF_METHOD_NAME: &str = "B3LYP/def2-SVP";

/// Default wall-clock limit for one blocking single-point worker process.
pub const PYSCF_SINGLE_POINT_TIMEOUT_SECONDS: u64 = 120;

/// Default wall-clock limit for worker import/probe.
///
/// This is deliberately much longer than a warm-start import. First-use Python
/// and native-library loading on Windows can spend tens of seconds in cold-cache
/// loader, anti-malware scanning, or other first-use operating-system work; a
/// shorter limit can misclassify a healthy cold installation as unavailable
/// before those operating-system caches are warm. With the current
/// sixty-second asynchronous probe watchdog, forty-five seconds is the largest
/// five-second child budget that preserves ten seconds of discovery and
/// result-validation margin after the process runner's five-second termination
/// grace.
pub const PYSCF_PROBE_TIMEOUT_SECONDS: u64 = 45;

/// PySCF's documented default DFT grid level; made explicit here.
pub const PYSCF_DEFAULT_DFT_GRID_LEVEL: u32 = 3;

/// PySCF's documented default DFT grid-pruning callable; made explicit here.
///
/// This preserves the existing production numerical behavior: the worker
/// previously relied on PySCF's `nwchem_prune` default. It is not the setting
/// required by the finite-difference validation metadata and must not be
/// interpreted as a validation claim.
pub const PYSCF_DEFAULT_DFT_GRID_PRUNING: PyscfDftGridPruning = PyscfDftGridPruning::NwchemPrune;

pub const PYSCF_DEFAULT_SCF_CONV_TOL: f64 = 1.0e-9;
pub const PYSCF_DEFAULT_SCF_MAX_CYCLE: u32 = 100;
pub const PYSCF_DEFAULT_MAX_MEMORY_MB: u32 = 1000;

/// Conservative default native-thread count.
///
/// The first native Windows PySCF wheels can allocate large per-thread JK
/// buffers in gradient calculations. One thread is therefore the default; it is
/// explicit configuration and can be increased by the caller.
pub const PYSCF_DEFAULT_OMP_THREADS: u32 = 1;

/// Exact worker JSON interface implemented by this adapter.
///
/// Version 2 makes the DFT grid-pruning setting mandatory in
/// `method.dft_grid.prune`; version 1 had no pruning key and therefore could
/// not honestly prove whether PySCF's implicit default or an unpruned `None`
/// grid was used.
pub const PYSCF_WORKER_INTERFACE_VERSION: u32 = 2;

const PYSCF_WORKER_XC: &str = "b3lyp";
const PYSCF_WORKER_BASIS: &str = "def2-SVP";
const PYSCF_WORKER_PROTOCOL: &str = "pyscf-worker-json/2";

/// Mandatory numerical-grid response flag of the versioned worker protocol.
///
/// PySCF omits the response of the atom-centered DFT integration grid in its
/// default nuclear gradients. Without those terms the returned gradient would
/// not be the derivative of the actually evaluated energy, so the protocol
/// requires `grid_response` to be exactly `true` in both the validated request
/// shape and the echoed method result. The worker rejects any request that
/// omits the key or sets it to `false`.
const PYSCF_WORKER_GRID_RESPONSE: bool = true;
const EMBEDDED_WORKER_SOURCE: &str = include_str!("pyscf_worker.py");
const EMBEDDED_WORKER_FILE_NAME: &str = "pyscf_worker.py";
const DEFAULT_WORKER_RELATIVE_PATH: &str = "src/backend/pyscf_worker.py";
const MAX_DIAGNOSTIC_CHARS: usize = 1200;

// Element identity table used only to detect ambiguous/inconsistent nuclear
// identity. It is not an element-support claim: basis availability is decided
// by PySCF and reported as an explicit unsupported-input error when absent.
//
// The table length is the shared `PYSCF_MAX_ATOMIC_NUMBER` constant, so the
// input-validation identity rejection and the per-element verdict query in
// `crate::backend::element_support` cannot drift apart: changing one side
// without the other is a compile error here.
const ELEMENT_SYMBOLS_Z1_TO_Z118: [&str; PYSCF_MAX_ATOMIC_NUMBER as usize] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

/// The single method implemented by this adapter.
///
/// The enum intentionally has one variant. Adding another method is a protocol
/// and validation decision, not a string substitution.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PyscfMethod {
    /// B3LYP/def2-SVP. RKS is used for spin zero; UKS is used for nonzero spin.
    B3lypDef2Svp,
}

impl PyscfMethod {
    /// Canonical display/provenance method identifier.
    pub const fn method_name(self) -> &'static str {
        match self {
            Self::B3lypDef2Svp => PYSCF_METHOD_NAME,
        }
    }

    /// Exact lowercase PySCF exchange-correlation identifier.
    pub const fn xc(self) -> &'static str {
        match self {
            Self::B3lypDef2Svp => PYSCF_WORKER_XC,
        }
    }

    /// Exact basis identifier used in the versioned worker protocol.
    pub const fn basis(self) -> &'static str {
        match self {
            Self::B3lypDef2Svp => PYSCF_WORKER_BASIS,
        }
    }
}

/// Closed set of DFT grid-pruning settings implemented by the worker protocol.
///
/// PySCF represents pruning as the callable assigned to `grids.prune`; the
/// Python value `None` disables pruning. Python callables cannot cross the JSON
/// process boundary, so the pruned setting is serialized as PySCF's exact
/// predefined function identifier and the unpruned setting as JSON null. Other
/// PySCF pruning callables are deliberately not implemented here: the current
/// production behavior needs `nwchem_prune`, and finite-difference provenance
/// needs the unpruned setting.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PyscfDftGridPruning {
    /// PySCF's documented `pyscf.dft.nwchem_prune` callable, also its default.
    NwchemPrune,
    /// PySCF `None`, meaning no grid pruning.
    None,
}

impl PyscfDftGridPruning {
    /// Exact PySCF setting representation for human-readable provenance.
    pub const fn pyscf_name(self) -> &'static str {
        match self {
            Self::NwchemPrune => "nwchem_prune",
            Self::None => "None",
        }
    }

    /// JSON wire value for the versioned worker protocol.
    ///
    /// JSON null is the faithful representation of PySCF's Python `None`;
    /// a string is the exact predefined pruning-function identifier.
    const fn worker_json_value(self) -> Option<&'static str> {
        match self {
            Self::NwchemPrune => Some("nwchem_prune"),
            Self::None => None,
        }
    }
}

/// Immutable snapshot of the numerical execution settings explicit at this adapter boundary.
///
/// These are the values actually serialized into the versioned worker request
/// and strictly checked in its echo/result provenance. The snapshot is useful
/// to validation harnesses because it follows the configured backend rather
/// than repeating compile-time production defaults. It is deliberately not a
/// claim that every numerically relevant implementation detail inside PySCF,
/// BLAS/LAPACK, or the operating system has been captured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyscfNumericalSettings {
    dft_grid_level: u32,
    dft_grid_pruning: PyscfDftGridPruning,
    dft_grid_response: bool,
    scf_conv_tol_hartree: f64,
    scf_max_cycle: u32,
    max_memory_mb: u32,
    omp_threads: u32,
}

impl PyscfNumericalSettings {
    /// Configured PySCF DFT integration-grid level.
    pub const fn dft_grid_level(self) -> u32 {
        self.dft_grid_level
    }

    /// Configured PySCF DFT grid-pruning setting.
    pub const fn dft_grid_pruning(self) -> PyscfDftGridPruning {
        self.dft_grid_pruning
    }

    /// Whether numerical-grid response terms are required in nuclear gradients.
    ///
    /// Protocol version 2 fixes this to `true`; it is exposed explicitly because
    /// it is numerically essential when comparing analytic gradients with finite
    /// differences of the evaluated energy.
    pub const fn dft_grid_response(self) -> bool {
        self.dft_grid_response
    }

    /// Configured SCF energy convergence tolerance in hartree.
    pub const fn scf_conv_tol_hartree(self) -> f64 {
        self.scf_conv_tol_hartree
    }

    /// Configured maximum SCF cycle count.
    pub const fn scf_max_cycle(self) -> u32 {
        self.scf_max_cycle
    }

    /// Memory value passed to PySCF in MiB.
    pub const fn max_memory_mb(self) -> u32 {
        self.max_memory_mb
    }

    /// Explicit native-library thread count propagated to the worker environment.
    pub const fn omp_threads(self) -> u32 {
        self.omp_threads
    }
}

/// Explicit immutable configuration for a [`PyscfBackend`].
///
/// Construct with [`PyscfConfig::new`]. Optional settings use conservative
/// defaults and can be changed with validated consuming builder methods. The
/// method itself is intentionally not runtime-free-form configurable.
#[derive(Clone, Debug, PartialEq)]
pub struct PyscfConfig {
    python_executable: PathBuf,
    worker_path: PathBuf,
    method: PyscfMethod,
    expected_pyscf_version: Option<String>,
    dft_grid_level: u32,
    dft_grid_pruning: PyscfDftGridPruning,
    scf_conv_tol: f64,
    scf_max_cycle: u32,
    max_memory_mb: u32,
    omp_threads: u32,
    single_point_timeout: Duration,
    probe_timeout: Duration,
}

impl PyscfConfig {
    /// Constructs explicit configuration with conservative defaults.
    pub fn new(python_executable: impl Into<PathBuf>, worker_path: impl Into<PathBuf>) -> Self {
        Self {
            python_executable: python_executable.into(),
            worker_path: worker_path.into(),
            method: PyscfMethod::B3lypDef2Svp,
            expected_pyscf_version: Some(PYSCF_PINNED_VERSION.to_owned()),
            dft_grid_level: PYSCF_DEFAULT_DFT_GRID_LEVEL,
            dft_grid_pruning: PYSCF_DEFAULT_DFT_GRID_PRUNING,
            scf_conv_tol: PYSCF_DEFAULT_SCF_CONV_TOL,
            scf_max_cycle: PYSCF_DEFAULT_SCF_MAX_CYCLE,
            max_memory_mb: PYSCF_DEFAULT_MAX_MEMORY_MB,
            omp_threads: PYSCF_DEFAULT_OMP_THREADS,
            single_point_timeout: Duration::from_secs(PYSCF_SINGLE_POINT_TIMEOUT_SECONDS),
            probe_timeout: Duration::from_secs(PYSCF_PROBE_TIMEOUT_SECONDS),
        }
    }

    /// Python interpreter path or command name.
    pub fn python_executable(&self) -> &Path {
        &self.python_executable
    }

    /// Versioned worker script path.
    pub fn worker_path(&self) -> &Path {
        &self.worker_path
    }

    /// Fixed implemented method.
    pub const fn method(&self) -> PyscfMethod {
        self.method
    }

    /// Exact expected PySCF version, or `None` only after explicit opt-out.
    pub fn expected_pyscf_version(&self) -> Option<&str> {
        self.expected_pyscf_version.as_deref()
    }

    pub const fn dft_grid_level(&self) -> u32 {
        self.dft_grid_level
    }

    /// Explicit DFT grid-pruning setting passed to PySCF.
    pub const fn dft_grid_pruning(&self) -> PyscfDftGridPruning {
        self.dft_grid_pruning
    }

    pub const fn scf_conv_tol(&self) -> f64 {
        self.scf_conv_tol
    }

    pub const fn scf_max_cycle(&self) -> u32 {
        self.scf_max_cycle
    }

    pub const fn max_memory_mb(&self) -> u32 {
        self.max_memory_mb
    }

    pub const fn omp_threads(&self) -> u32 {
        self.omp_threads
    }

    pub const fn single_point_timeout(&self) -> Duration {
        self.single_point_timeout
    }

    pub const fn probe_timeout(&self) -> Duration {
        self.probe_timeout
    }

    /// Returns the numerical execution settings represented by this configuration.
    ///
    /// The returned snapshot is derived from the actual immutable configuration,
    /// including values changed through validated builder methods; it never uses
    /// the production-default constants as surrogates for a customized backend.
    pub const fn numerical_settings(&self) -> PyscfNumericalSettings {
        PyscfNumericalSettings {
            dft_grid_level: self.dft_grid_level,
            dft_grid_pruning: self.dft_grid_pruning,
            dft_grid_response: PYSCF_WORKER_GRID_RESPONSE,
            scf_conv_tol_hartree: self.scf_conv_tol,
            scf_max_cycle: self.scf_max_cycle,
            max_memory_mb: self.max_memory_mb,
            omp_threads: self.omp_threads,
        }
    }

    /// Selects the fixed method explicitly. There is currently exactly one
    /// supported variant; this exists so configuration states that dependency
    /// rather than relying on a mutable free-form method string.
    pub fn with_method(mut self, method: PyscfMethod) -> Self {
        self.method = method;
        self
    }

    /// Pins a different exact PySCF version. The empty string is rejected;
    /// version matching is exact and never normalized.
    pub fn with_expected_pyscf_version(
        mut self,
        version: impl Into<String>,
    ) -> Result<Self, BackendError> {
        let version = version.into();
        if version.is_empty() {
            return Err(BackendError::Adapter(
                "PySCF version pin must not be empty; use accept_any_pyscf_version only as an explicit opt-out"
                    .to_owned(),
            ));
        }
        self.expected_pyscf_version = Some(version);
        Ok(self)
    }

    /// Explicitly accepts any non-empty PySCF version reported by the worker.
    ///
    /// This is an opt-out from the conservative 2.15.1 implementation pin, not
    /// evidence that any other version is validated.
    pub fn accept_any_pyscf_version(mut self) -> Self {
        self.expected_pyscf_version = None;
        self
    }

    /// Sets PySCF's documented predefined DFT grid level, 0 through 9.
    pub fn with_dft_grid_level(mut self, level: u32) -> Result<Self, BackendError> {
        if level > 9 {
            return Err(BackendError::Adapter(format!(
                "PySCF DFT grid level {level} is outside the documented 0..=9 range"
            )));
        }
        self.dft_grid_level = level;
        Ok(self)
    }

    /// Sets the explicit DFT grid-pruning setting passed to PySCF.
    ///
    /// The default remains [`PyscfDftGridPruning::NwchemPrune`], matching the
    /// PySCF default behavior already used by production calculations. Choosing
    /// [`PyscfDftGridPruning::None`] explicitly disables pruning and can make
    /// calculations more expensive; it is numerical provenance plumbing, not a
    /// validation claim by itself.
    pub fn with_dft_grid_pruning(mut self, pruning: PyscfDftGridPruning) -> Self {
        self.dft_grid_pruning = pruning;
        self
    }

    /// Applies the numerical prerequisites for the owner-approved PySCF
    /// finite-difference gradient-screening protocol.
    ///
    /// The caller chooses the grid level and SCF tolerance explicitly. This
    /// method rejects a level outside `5..=9` and a tolerance outside
    /// `0 < conv_tol <= 1e-9` hartree, then disables grid pruning. In particular,
    /// level 5 with tolerance `1e-9` is accepted, as are higher in-range levels
    /// and strictly smaller positive tolerances. This is only configuration
    /// plumbing: it does not execute displaced points, implement a finite-
    /// difference harness, or constitute numerical validation. Production
    /// discovery continues to use level 3 with `nwchem_prune` unless a caller
    /// explicitly applies an override such as this one.
    pub fn with_finite_difference_screening_numerics(
        mut self,
        dft_grid_level: u32,
        scf_conv_tol: f64,
    ) -> Result<Self, BackendError> {
        if !(PYSCF_FD_DFT_GRID_LEVEL_MINIMUM..=9).contains(&dft_grid_level) {
            return Err(BackendError::Adapter(format!(
                "finite-difference PySCF screening requires a DFT grid level in {PYSCF_FD_DFT_GRID_LEVEL_MINIMUM}..=9, got {dft_grid_level}"
            )));
        }
        if !scf_conv_tol.is_finite()
            || scf_conv_tol <= 0.0
            || scf_conv_tol > FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND
        {
            return Err(BackendError::Adapter(format!(
                "finite-difference PySCF screening requires finite 0 < conv_tol <= {FINITE_DIFFERENCE_SCF_CONV_TOL_UPPER_BOUND:e} hartree, got {scf_conv_tol:e}"
            )));
        }

        self.dft_grid_level = dft_grid_level;
        self.dft_grid_pruning = PyscfDftGridPruning::None;
        self.scf_conv_tol = scf_conv_tol;
        Ok(self)
    }

    /// Sets the positive finite SCF energy convergence tolerance.
    pub fn with_scf_conv_tol(mut self, conv_tol: f64) -> Result<Self, BackendError> {
        if !conv_tol.is_finite() || conv_tol <= 0.0 {
            return Err(BackendError::Adapter(format!(
                "PySCF SCF conv_tol {conv_tol} must be finite and positive"
            )));
        }
        self.scf_conv_tol = conv_tol;
        Ok(self)
    }

    pub fn with_scf_max_cycle(mut self, max_cycle: u32) -> Result<Self, BackendError> {
        if max_cycle == 0 {
            return Err(BackendError::Adapter(
                "PySCF SCF max_cycle must be at least 1".to_owned(),
            ));
        }
        self.scf_max_cycle = max_cycle;
        Ok(self)
    }

    /// Sets the memory value passed to PySCF in MiB. PySCF does not guarantee
    /// that every internal routine strictly obeys this as a hard peak-memory cap.
    pub fn with_max_memory_mb(mut self, max_memory_mb: u32) -> Result<Self, BackendError> {
        if max_memory_mb == 0 {
            return Err(BackendError::Adapter(
                "PySCF max_memory_mb must be positive".to_owned(),
            ));
        }
        self.max_memory_mb = max_memory_mb;
        Ok(self)
    }

    /// Sets the explicit native-library thread count propagated through
    /// `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and
    /// `NUMEXPR_NUM_THREADS` and echoed in the worker protocol.
    pub fn with_omp_threads(mut self, omp_threads: u32) -> Result<Self, BackendError> {
        if !(1..=1024).contains(&omp_threads) {
            return Err(BackendError::Adapter(format!(
                "PySCF omp_threads {omp_threads} is outside the protocol range 1..=1024"
            )));
        }
        self.omp_threads = omp_threads;
        Ok(self)
    }

    pub fn with_single_point_timeout(mut self, timeout: Duration) -> Result<Self, BackendError> {
        if timeout.is_zero() {
            return Err(BackendError::Adapter(
                "PySCF single-point timeout must be nonzero".to_owned(),
            ));
        }
        self.single_point_timeout = timeout;
        Ok(self)
    }

    pub fn with_probe_timeout(mut self, timeout: Duration) -> Result<Self, BackendError> {
        if timeout.is_zero() {
            return Err(BackendError::Adapter(
                "PySCF probe timeout must be nonzero".to_owned(),
            ));
        }
        self.probe_timeout = timeout;
        Ok(self)
    }
}

/// Blocking worker-thread backend for PySCF.
///
/// Construction records explicit configuration only. It does not claim that
/// Python or PySCF is installed. [`QuantumBackend::probe`] executes the worker
/// and validates the structured protocol plus exact package/method provenance.
/// Worker-reported interpreter and worker-script path strings are diagnostic
/// only. Single-point calculations invoke the worker independently and validate
/// every response again.
pub struct PyscfBackend {
    config: PyscfConfig,
    process_runner: Arc<dyn ProcessRunner>,
}

impl PyscfBackend {
    /// Discovers configured paths without probing the backend.
    pub fn new() -> Result<Self, BackendError> {
        Self::discover()
    }

    /// Discovers configured paths without probing the backend.
    ///
    /// `INTERACTIVE_QC_PYSCF_PYTHON` and `INTERACTIVE_QC_PYSCF_WORKER` are authoritative
    /// when non-empty. Otherwise the pinned per-user PySCF virtual-environment
    /// candidates and the embedded pinned worker are used. A bare Python command
    /// override is resolved through `PATH` during discovery; an explicit path
    /// override must already name an accessible file. Successful construction is
    /// still not availability evidence: `probe` or calculation execution is the
    /// first proof that the selected interpreter can run the worker.
    pub fn discover() -> Result<Self, BackendError> {
        Ok(Self::from_config(discover_config()?))
    }

    /// Discovers the interpreter and worker exactly as [`Self::discover`], then
    /// applies caller-supplied configuration overrides.
    ///
    /// The override closure receives the fully discovered immutable
    /// [`PyscfConfig`], so validation harnesses do not need to reimplement any
    /// environment-variable, `PATH`, per-user installation, or embedded-worker
    /// discovery logic. The closure must preserve the discovered Python and
    /// worker paths; replacing them is rejected as an adapter invariant violation
    /// because fully explicit non-discovered execution already has the separate
    /// [`Self::from_config`] constructor. Validated numerical builder methods
    /// remain responsible for rejecting impossible or protocol-incompatible
    /// settings. This constructor never probes Python/PySCF: availability is
    /// still established only by [`QuantumBackend::probe`] or a calculation.
    ///
    /// Production code should continue to use [`Self::discover`]. A validation
    /// harness can explicitly opt into finite-difference-suitable numerics with,
    /// for example, `PyscfBackend::discover_with(|config|
    /// config.with_finite_difference_screening_numerics(5, 1.0e-9))`.
    pub fn discover_with<F>(overrides: F) -> Result<Self, BackendError>
    where
        F: FnOnce(PyscfConfig) -> Result<PyscfConfig, BackendError>,
    {
        let discovered = discover_config()?;
        Ok(Self::from_config(apply_discovered_config_overrides(
            discovered, overrides,
        )?))
    }

    /// Constructs an adapter from fully explicit configuration.
    pub fn from_config(config: PyscfConfig) -> Self {
        Self {
            config,
            process_runner: Arc::new(SystemProcessRunner),
        }
    }

    /// Constructs an adapter with an injected process runner.
    ///
    /// This crate-visible seam keeps unit tests independent of Python/PySCF while
    /// the production default still uses the shared cancellable process helper.
    #[cfg(test)]
    pub(crate) fn with_process_runner(
        config: PyscfConfig,
        process_runner: Arc<dyn ProcessRunner>,
    ) -> Self {
        Self {
            config,
            process_runner,
        }
    }

    /// Immutable adapter configuration.
    pub const fn config(&self) -> &PyscfConfig {
        &self.config
    }

    /// Actual numerical execution settings that will be sent to the worker.
    ///
    /// This is a convenience snapshot equivalent to
    /// `self.config().numerical_settings()`. It reflects constructor-time
    /// overrides instead of hardcoded production defaults and remains useful
    /// when the backend is passed around as a configured validation object.
    pub fn numerical_settings(&self) -> PyscfNumericalSettings {
        self.config.numerical_settings()
    }

    fn ensure_worker_available(&self) -> Result<(), BackendError> {
        if uses_embedded_worker(self.config.worker_path()) {
            return Ok(());
        }
        if let Some(problem) = worker_path_problem(self.config.worker_path()) {
            return Err(BackendError::Unavailable(format!(
                "PySCF worker `{}` is unavailable: {problem}; set {PYSCF_WORKER_ENV} or use the embedded pinned worker. Python/PySCF availability is probed separately",
                self.config.worker_path().display()
            )));
        }
        Ok(())
    }

    fn run_worker(
        &self,
        input_json: &Value,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<ProcessOutcome, BackendError> {
        self.ensure_worker_available()?;
        let input = serde_json::to_vec(input_json).map_err(|error| {
            BackendError::Adapter(format!("could not serialize PySCF worker request: {error}"))
        })?;
        let workdir = tempfile::tempdir().map_err(|error| {
            BackendError::Process(format!(
                "could not create per-call PySCF worker temporary directory: {error}"
            ))
        })?;
        let worker_path = if uses_embedded_worker(self.config.worker_path()) {
            let embedded_path = workdir.path().join(EMBEDDED_WORKER_FILE_NAME);
            fs::write(&embedded_path, EMBEDDED_WORKER_SOURCE).map_err(|error| {
                BackendError::Process(format!(
                    "could not write the embedded PySCF worker to `{}`: {error}",
                    embedded_path.display()
                ))
            })?;
            embedded_path
        } else {
            self.config.worker_path().to_path_buf()
        };

        let mut command = Command::new(self.config.python_executable());
        command
            .arg("-I")
            .arg(&worker_path)
            .current_dir(workdir.path());
        let threads = self.config.omp_threads().to_string();
        for variable in [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ] {
            command.env(variable, &threads);
        }

        self.process_runner
            .run(&mut command, Some(&input), timeout, cancel)
    }
}

impl QuantumBackend for PyscfBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Pyscf
    }

    fn probe(&self) -> Result<BackendDescriptor, BackendError> {
        let request = worker_probe_request(&self.config);
        let request_json = serde_json::to_value(&request).map_err(|error| {
            BackendError::Adapter(format!("could not encode PySCF probe request: {error}"))
        })?;
        let cancel = AtomicBool::new(false);
        let completion = self
            .run_worker(&request_json, self.config.probe_timeout(), &cancel)
            .map_err(|error| match error {
                BackendError::Process(message) => BackendError::Unavailable(format!(
                    "could not execute the PySCF worker probe with `{}`: {message}",
                    self.config.python_executable().display()
                )),
                other => other,
            })?;

        if !completion.success {
            return Err(probe_nonzero_error(&completion));
        }
        let response = parse_worker_response(completion.stdout())
            .map_err(|error| attach_stdout_diagnostic(error, completion.stdout()))?;

        if response.kind == KIND_ERROR {
            let worker_error = validate_error_response(
                &response,
                &self.config,
                COMMAND_PROBE,
                &request_json,
                None,
            )?;
            return Err(probe_worker_error(&worker_error));
        }

        let pyscf_version = validate_probe_response(&response, &self.config, &request_json)?;
        Ok(BackendDescriptor::new(
            BackendKind::Pyscf,
            Some(pyscf_version),
            PYSCF_METHOD_NAME,
            Some(format!(
                "PySCF xc='{}', basis='{}', RKS/UKS, {}, worker protocol {}; PySCF core Apache-2.0; implementation probe only, not numerical validation",
                self.config.method().xc(),
                self.config.method().basis(),
                configured_numerical_provenance(&self.config),
                PYSCF_WORKER_INTERFACE_VERSION
            )),
            Some(self.config.python_executable().to_path_buf()),
        ))
    }

    fn calculate_single_point(
        &self,
        request: &SinglePointRequest,
        cancel: &AtomicBool,
    ) -> Result<SinglePointOutput, BackendError> {
        check_cancel(cancel)?;
        let validated = validate_request(request)?;
        let worker_request = worker_single_point_request(request, &self.config, &validated);
        let request_json = serde_json::to_value(&worker_request).map_err(|error| {
            BackendError::Adapter(format!(
                "could not encode PySCF single-point request: {error}"
            ))
        })?;

        let completion =
            self.run_worker(&request_json, self.config.single_point_timeout(), cancel)?;
        check_cancel(cancel)?;

        if !completion.success {
            if let Ok(response) = parse_worker_response(completion.stdout())
                && response.kind == KIND_ERROR
                && let Ok(worker_error) = validate_error_response(
                    &response,
                    &self.config,
                    COMMAND_SINGLE_POINT,
                    &request_json,
                    Some(validated.scf_type),
                )
            {
                return Err(worker_error_to_backend_error(
                    worker_error,
                    &response,
                    &completion,
                    true,
                ));
            }
            return Err(nonzero_completion_error(&completion));
        }

        let response = parse_worker_response(completion.stdout())
            .map_err(|error| attach_stdout_diagnostic(error, completion.stdout()))?;
        if response.kind == KIND_ERROR {
            let worker_error = validate_error_response(
                &response,
                &self.config,
                COMMAND_SINGLE_POINT,
                &request_json,
                Some(validated.scf_type),
            )?;
            return Err(worker_error_to_backend_error(
                worker_error,
                &response,
                &completion,
                false,
            ));
        }

        let valid = validate_single_point_response(
            &response,
            &self.config,
            &request_json,
            request.atoms().len(),
            validated.electron_count,
            validated.scf_type,
        )?;
        check_cancel(cancel)?;

        let method_provenance = format!(
            "PySCF xc='{}'; {}; basis='{}'; {}; worker protocol {}; execution provenance, not numerical validation",
            self.config.method().xc(),
            validated.scf_type,
            self.config.method().basis(),
            configured_numerical_provenance(&self.config),
            PYSCF_WORKER_INTERFACE_VERSION
        );
        let mut diagnostics = vec![
            format!(
                "implementation: PySCF {} through {}; PySCF core is Apache-2.0; no scientific validation is claimed",
                valid.pyscf_version, PYSCF_WORKER_PROTOCOL
            ),
            format!(
                "python/worker paths diagnostic-only (worker-reported, not validated against adapter configuration): {} {} at `{}`; worker `{}`; platform {}",
                response.provenance.python_implementation,
                response.provenance.python_version,
                response.provenance.python_executable,
                response.provenance.worker_path,
                response.provenance.platform
            ),
            format!(
                "scf: {} converged in {} cycles with conv_tol={} and max_cycle={}",
                validated.scf_type,
                valid.scf_cycles,
                self.config.scf_conv_tol(),
                self.config.scf_max_cycle()
            ),
            format!(
                "resources: max_memory_mb={} passed to PySCF; omp_threads={} propagated explicitly (not a guaranteed peak-memory proof)",
                self.config.max_memory_mb(),
                self.config.omp_threads()
            ),
            spin_diagnostic(&response.analysis),
            bond_order_diagnostic(&response.analysis, valid.bond_order_matrix.is_some()),
            format!(
                "process: exited with {} in {:.3} s; worker-reported elapsed {:.3} s",
                completion.status,
                completion.elapsed.as_secs_f64(),
                response.diagnostics.elapsed_seconds
            ),
        ];
        if !response.diagnostics.stdout.trim().is_empty() {
            diagnostics.push(format!(
                "worker captured stdout tail: {}",
                tail_chars(&response.diagnostics.stdout, MAX_DIAGNOSTIC_CHARS)
            ));
        }
        if !response.diagnostics.stderr.trim().is_empty() {
            diagnostics.push(format!(
                "worker captured stderr tail: {}",
                tail_chars(&response.diagnostics.stderr, MAX_DIAGNOSTIC_CHARS)
            ));
        }
        if !completion.stderr.trim().is_empty() {
            diagnostics.push(format!(
                "process stderr tail: {}",
                tail_chars(&completion.stderr, MAX_DIAGNOSTIC_CHARS)
            ));
        }

        let output = SinglePointOutput::new(
            valid.energy_hartree,
            valid.gradient_hartree_per_bohr,
            valid.bond_order_matrix.map(BondOrderEvidence::DenseMatrix),
            true,
            Some(valid.pyscf_version),
            PYSCF_METHOD_NAME,
            Some(method_provenance),
            diagnostics,
        );
        output.validate_for_atom_count(request.atoms().len())?;
        check_cancel(cancel)?;
        Ok(output)
    }
}

/// Crate-visible process outcome abstraction. The production implementation is
/// populated from [`CompletedProcess`]; tests can inject it without constructing
/// private process-helper internals or requiring Python.
#[derive(Debug)]
pub(crate) struct ProcessOutcome {
    success: bool,
    status: String,
    stdout: String,
    stderr: String,
    elapsed: Duration,
}

impl ProcessOutcome {
    #[cfg(test)]
    pub(crate) fn new(
        success: bool,
        status: impl Into<String>,
        stdout: impl Into<String>,
        stderr: impl Into<String>,
        elapsed: Duration,
    ) -> Self {
        Self {
            success,
            status: status.into(),
            stdout: stdout.into(),
            stderr: stderr.into(),
            elapsed,
        }
    }

    fn stdout(&self) -> &str {
        &self.stdout
    }

    fn from_completed(completed: &CompletedProcess) -> Self {
        Self {
            success: completed.success(),
            status: completed.status().to_string(),
            stdout: completed.stdout().to_owned(),
            stderr: completed.stderr().to_owned(),
            elapsed: completed.elapsed(),
        }
    }
}

pub(crate) trait ProcessRunner: Send + Sync {
    fn run(
        &self,
        command: &mut Command,
        input: Option<&[u8]>,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<ProcessOutcome, BackendError>;
}

impl<F> ProcessRunner for F
where
    F: Fn(
            &mut Command,
            Option<&[u8]>,
            Duration,
            &AtomicBool,
        ) -> Result<ProcessOutcome, BackendError>
        + Send
        + Sync,
{
    fn run(
        &self,
        command: &mut Command,
        input: Option<&[u8]>,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<ProcessOutcome, BackendError> {
        self(command, input, timeout, cancel)
    }
}

struct SystemProcessRunner;

impl ProcessRunner for SystemProcessRunner {
    fn run(
        &self,
        command: &mut Command,
        input: Option<&[u8]>,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<ProcessOutcome, BackendError> {
        let completed = run_process_with_input(command, input, timeout, cancel)?;
        Ok(ProcessOutcome::from_completed(&completed))
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), BackendError> {
    if cancel.load(Ordering::Relaxed) {
        Err(BackendError::Cancelled)
    } else {
        Ok(())
    }
}

fn discover_config() -> Result<PyscfConfig, BackendError> {
    let worker_path = discover_worker_path()?;
    let data_dirs = discovery_data_dirs();
    let python_executable = discover_python_executable(
        env::var_os(PYSCF_PYTHON_ENV).as_deref(),
        env::var_os("PATH").as_deref(),
        &data_dirs,
    )?;
    Ok(PyscfConfig::new(python_executable, worker_path))
}

fn apply_discovered_config_overrides<F>(
    discovered: PyscfConfig,
    overrides: F,
) -> Result<PyscfConfig, BackendError>
where
    F: FnOnce(PyscfConfig) -> Result<PyscfConfig, BackendError>,
{
    let discovered_python = discovered.python_executable().to_path_buf();
    let discovered_worker = discovered.worker_path().to_path_buf();
    let configured = overrides(discovered)?;
    if configured.python_executable() != discovered_python.as_path()
        || configured.worker_path() != discovered_worker.as_path()
    {
        return Err(BackendError::Adapter(
            "PySCF discovery overrides must preserve the discovered Python interpreter and worker paths; use PyscfBackend::from_config for fully explicit non-discovered paths"
                .to_owned(),
        ));
    }
    Ok(configured)
}

fn interpreter_path_in_root(root: &Path) -> PathBuf {
    if cfg!(windows) {
        root.join("Scripts").join("python.exe")
    } else {
        root.join("bin").join("python")
    }
}

fn interpreter_file_problem(path: &Path) -> Option<String> {
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => None,
        Ok(_) => Some(format!("`{}` exists but is not a file", path.display())),
        Err(error) => Some(format!("`{}` is not accessible: {error}", path.display())),
    }
}

fn require_interpreter_file(path: &Path, source: &str) -> Result<PathBuf, BackendError> {
    if let Some(problem) = interpreter_file_problem(path) {
        return Err(BackendError::Unavailable(format!(
            "PySCF Python interpreter from {source} is unavailable: {problem}"
        )));
    }
    Ok(path.to_path_buf())
}

fn is_bare_command_name(path: &Path) -> bool {
    path.file_name() == Some(path.as_os_str())
}

fn command_interpreter_problem(path: &Path) -> Option<String> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => return Some(format!("`{}` is not accessible: {error}", path.display())),
    };
    if !metadata.is_file() {
        return Some(format!("`{}` exists but is not a file", path.display()));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o111 == 0 {
            return Some(format!(
                "`{}` has no executable permission bit",
                path.display()
            ));
        }
    }

    None
}

fn path_command_candidate(directory: &Path, command: &OsStr) -> PathBuf {
    let mut candidate = directory.join(command);
    // Rust's Windows process resolver assumes `.exe` for a bare filename with
    // no extension-like dot. Mirror that behavior while resolving through PATH
    // ourselves; a name that already contains a dot is looked up exactly.
    if cfg!(windows) && !command.as_encoded_bytes().contains(&b'.') {
        candidate.set_extension("exe");
    }
    candidate
}

fn resolve_bare_command_in_path(
    command: &OsStr,
    path_value: Option<&OsStr>,
) -> Result<Option<PathBuf>, BackendError> {
    let Some(path_value) = path_value else {
        return Ok(None);
    };
    for directory in env::split_paths(path_value) {
        let candidate = path_command_candidate(&directory, command);
        if command_interpreter_problem(&candidate).is_none() {
            // Preserve the discovered spelling rather than canonicalizing it:
            // Python environment launchers/symlinks can be location-sensitive,
            // and canonicalization is not needed once the executing path is absolute.
            if candidate.is_absolute() {
                return Ok(Some(candidate));
            }
            let absolute = std::path::absolute(&candidate).map_err(|error| {
                BackendError::Unavailable(format!(
                    "PySCF Python command candidate `{}` was found in PATH but could not be made absolute: {error}",
                    candidate.display()
                ))
            })?;
            return Ok(Some(absolute));
        }
    }
    Ok(None)
}

/// Candidate per-user data directories in deterministic discovery order.
///
/// The first entry implements the requested `ProjectDirs` expression exactly.
/// The second recognizes the machine-local staged backend layout shared with
/// xTB. The distinction matters on Windows: the first expression is under
/// roaming application data, while the verified backend virtual environment is
/// under `%LOCALAPPDATA%\interactive-qc`.
fn discovery_data_dirs() -> Vec<PathBuf> {
    let mut data_dirs = Vec::new();
    if let Some(project_dirs) = ProjectDirs::from("dev", "interactive-qc", "interactive-qc") {
        data_dirs.push(project_dirs.data_dir().to_path_buf());
    }
    if let Some(base_dirs) = BaseDirs::new() {
        let staged_data_dir = base_dirs.data_local_dir().join("interactive-qc");
        if !data_dirs.contains(&staged_data_dir) {
            data_dirs.push(staged_data_dir);
        }
    }
    data_dirs
}

fn discover_python_executable(
    env_override: Option<&OsStr>,
    path_value: Option<&OsStr>,
    data_dirs: &[PathBuf],
) -> Result<PathBuf, BackendError> {
    if let Some(value) = env_override
        && !value.is_empty()
    {
        let path = PathBuf::from(value.to_os_string());
        let source = format!("the {PYSCF_PYTHON_ENV} environment variable");
        if is_bare_command_name(&path) {
            if let Some(resolved) = resolve_bare_command_in_path(value, path_value)? {
                return Ok(resolved);
            }
            return Err(BackendError::Unavailable(format!(
                "PySCF Python command `{}` from {source} is not resolvable as an executable through PATH; because the explicit override is authoritative, no per-user PySCF fallback was tried",
                path.display()
            )));
        }
        return require_interpreter_file(&path, &source);
    }

    if data_dirs.is_empty() {
        return Err(BackendError::Unavailable(
            "could not determine any per-user interactive-qc data directory for PySCF discovery"
                .to_owned(),
        ));
    }

    let mut problems = Vec::new();
    for data_dir in data_dirs {
        let backend_root = data_dir
            .join("backends")
            .join(format!("pyscf-{PYSCF_PINNED_VERSION}"));
        let path = interpreter_path_in_root(&backend_root);
        if let Some(problem) = interpreter_file_problem(&path) {
            problems.push(format!(
                "{problem} (per-user data directory `{}`)",
                data_dir.display()
            ));
        } else {
            return Ok(path);
        }
    }

    for data_dir in data_dirs {
        if let Some(path) = super::manage::launcher_install(
            &data_dir.join("backends"),
            super::manage::ManagedComponent::Pyscf,
        ) {
            return Ok(path);
        }
    }
    Err(BackendError::Unavailable(format!(
        "per-user PySCF backend installation is unavailable for pinned version {PYSCF_PINNED_VERSION}: {}",
        problems.join("; ")
    )))
}

fn compile_time_worker_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_WORKER_RELATIVE_PATH)
}

fn uses_embedded_worker(path: &Path) -> bool {
    path == compile_time_worker_path()
}

fn discover_worker_path() -> Result<PathBuf, BackendError> {
    if let Some(value) = env::var_os(PYSCF_WORKER_ENV)
        && !value.as_os_str().is_empty()
    {
        let path = PathBuf::from(value);
        if let Some(problem) = worker_path_problem(&path) {
            return Err(BackendError::Unavailable(format!(
                "{PYSCF_WORKER_ENV} points to `{}`, but {problem}; no secondary worker path was tried",
                path.display()
            )));
        }
        return Ok(path);
    }

    // The default worker is compiled into the adapter with `include_str!` and
    // materialized into each per-call temporary directory. The compile-time
    // path is therefore only a configuration sentinel, not a runtime file
    // dependency. This keeps packaged executions independent of the source
    // tree while exact response/protocol validation still pins the worker.
    Ok(compile_time_worker_path())
}

fn worker_path_problem(path: &Path) -> Option<String> {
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
    None
}

fn canonical_symbol(z: u16) -> Option<&'static str> {
    usize::from(z)
        .checked_sub(1)
        .and_then(|index| ELEMENT_SYMBOLS_Z1_TO_Z118.get(index))
        .copied()
}

#[derive(Debug)]
struct ValidatedInput {
    electron_count: u64,
    spin: u32,
    scf_type: &'static str,
}

fn validate_request(request: &SinglePointRequest) -> Result<ValidatedInput, BackendError> {
    if request.atoms().is_empty() {
        return Err(BackendError::UnsupportedScene(
            "PySCF requires a non-empty molecular system".to_owned(),
        ));
    }
    validate_no_exactly_coincident_nuclei(request.atoms())?;
    if let Some(solvation) = request.solvation_environment().implicit_solvation() {
        return Err(BackendError::UnsupportedScene(format!(
            "PySCF B3LYP/def2-SVP does not implement xTB-family {} implicit solvation with canonical solvent `{}`; the typed environment cannot be silently ignored or converted to a gas-phase calculation. No solvent approximation or fallback was used",
            solvation.model().identifier(),
            solvation.solvent().identifier()
        )));
    }

    let mut nuclear_charge = 0_i128;
    for (index, atom) in request.atoms().iter().enumerate() {
        let z = atom.atomic_number();
        let Some(canonical) = canonical_symbol(z) else {
            // Shared exact reason clause: `element_backend_verdict` exposes the
            // same static exclusion, and the consistency tests below require
            // the two to agree for every atomic number. This is an
            // identity-table rejection only; no basis coverage is decided here.
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) has unsupported/unknown atomic number Z={z}; {PYSCF_Z_RANGE_EXCLUSION_REASON}",
                index + 1,
                atom.atom_id()
            )));
        };
        if atom.element_symbol() != canonical {
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) has element symbol `{}` but atomic number Z={z} (`{canonical}`); nuclear identity passed to PySCF would be ambiguous",
                index + 1,
                atom.atom_id(),
                atom.element_symbol()
            )));
        }
        nuclear_charge += i128::from(z);
    }

    let electron_count_i128 = nuclear_charge - i128::from(request.total_charge_e());
    if electron_count_i128 <= 0 {
        return Err(BackendError::UnsupportedScene(format!(
            "total charge {} e together with nuclear charge {} gives {electron_count_i128} electrons; PySCF requires at least one electron",
            request.total_charge_e(),
            nuclear_charge
        )));
    }
    let electron_count = u64::try_from(electron_count_i128).map_err(|_| {
        BackendError::UnsupportedScene(format!(
            "electron count {electron_count_i128} is outside the protocol's u64 range"
        ))
    })?;

    let spin = request.multiplicity().checked_sub(1).ok_or_else(|| {
        BackendError::UnsupportedScene(
            "spin multiplicity must be at least 1; multiplicity 0 has no PySCF spin value"
                .to_owned(),
        )
    })?;
    let spin_u64 = u64::from(spin);
    if spin_u64 > electron_count || (electron_count - spin_u64) % 2 != 0 {
        return Err(BackendError::UnsupportedScene(format!(
            "electron count {electron_count} and multiplicity {} (spin {spin}) cannot form integer N_alpha/N_beta occupation numbers",
            request.multiplicity()
        )));
    }

    Ok(ValidatedInput {
        electron_count,
        spin,
        scf_type: if spin == 0 { "RKS" } else { "UKS" },
    })
}

#[derive(Clone, Debug, Serialize)]
struct WorkerProbeRequest {
    schema_version: u32,
    command: String,
    method: WorkerMethodSpec,
}

#[derive(Clone, Debug, Serialize)]
struct WorkerSinglePointRequest {
    schema_version: u32,
    command: String,
    atoms: Vec<WorkerAtom>,
    total_charge_e: i32,
    multiplicity: u32,
    spin: u32,
    electron_count: u64,
    method: WorkerMethodSpec,
    scf: WorkerScfSpec,
    resources: WorkerResourcesSpec,
}

#[derive(Clone, Debug, Serialize)]
struct WorkerAtom {
    index: usize,
    atomic_number: u16,
    symbol: String,
    position_angstrom: [f64; 3],
}

#[derive(Clone, Debug, Serialize)]
struct WorkerMethodSpec {
    xc: String,
    basis: String,
    dft_grid: WorkerDftGridSpec,
}

#[derive(Clone, Debug, Serialize)]
struct WorkerDftGridSpec {
    level: u32,
    grid_response: bool,
    // Python callables cannot cross the JSON process boundary. The wire value
    // is the exact predefined PySCF pruning-function identifier, or explicit
    // null for PySCF's unpruned `None` setting. The key is always serialized.
    prune: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
struct WorkerScfSpec {
    conv_tol: f64,
    max_cycle: u32,
}

#[derive(Clone, Debug, Serialize)]
struct WorkerResourcesSpec {
    max_memory_mb: u32,
    omp_threads: u32,
}

fn configured_numerical_provenance(config: &PyscfConfig) -> String {
    let settings = config.numerical_settings();
    format!(
        "configured numerics: grid level {}, grids.prune={}, grid_response={}, scf conv_tol={:e} hartree, max_cycle={}, max_memory_mb={}, omp_threads={}",
        settings.dft_grid_level(),
        settings.dft_grid_pruning().pyscf_name(),
        settings.dft_grid_response(),
        settings.scf_conv_tol_hartree(),
        settings.scf_max_cycle(),
        settings.max_memory_mb(),
        settings.omp_threads()
    )
}

fn worker_method_spec(config: &PyscfConfig) -> WorkerMethodSpec {
    WorkerMethodSpec {
        xc: config.method().xc().to_owned(),
        basis: config.method().basis().to_owned(),
        dft_grid: WorkerDftGridSpec {
            level: config.dft_grid_level(),
            grid_response: PYSCF_WORKER_GRID_RESPONSE,
            prune: config
                .dft_grid_pruning()
                .worker_json_value()
                .map(str::to_owned),
        },
    }
}

fn worker_probe_request(config: &PyscfConfig) -> WorkerProbeRequest {
    WorkerProbeRequest {
        schema_version: PYSCF_WORKER_INTERFACE_VERSION,
        command: COMMAND_PROBE.to_owned(),
        method: worker_method_spec(config),
    }
}

fn worker_single_point_request(
    request: &SinglePointRequest,
    config: &PyscfConfig,
    validated: &ValidatedInput,
) -> WorkerSinglePointRequest {
    WorkerSinglePointRequest {
        schema_version: PYSCF_WORKER_INTERFACE_VERSION,
        command: COMMAND_SINGLE_POINT.to_owned(),
        atoms: request
            .atoms()
            .iter()
            .enumerate()
            .map(|(index, atom)| WorkerAtom {
                index,
                atomic_number: atom.atomic_number(),
                symbol: atom.element_symbol().to_owned(),
                position_angstrom: atom.position_array_angstrom(),
            })
            .collect(),
        total_charge_e: request.total_charge_e(),
        multiplicity: request.multiplicity(),
        spin: validated.spin,
        electron_count: validated.electron_count,
        method: worker_method_spec(config),
        scf: WorkerScfSpec {
            conv_tol: config.scf_conv_tol(),
            max_cycle: config.scf_max_cycle(),
        },
        resources: WorkerResourcesSpec {
            max_memory_mb: config.max_memory_mb(),
            omp_threads: config.omp_threads(),
        },
    }
}

const COMMAND_PROBE: &str = "probe";
const COMMAND_SINGLE_POINT: &str = "single_point";
const KIND_PROBE_RESULT: &str = "probe_result";
const KIND_SINGLE_POINT_RESULT: &str = "single_point_result";
const KIND_ERROR: &str = "error";

/// Mandatory-but-nullable JSON field wrapper. Unlike `Option<T>`, serde treats
/// this as a required key while still accepting an explicit JSON null value.
#[derive(Clone, Debug, PartialEq)]
struct Nullable<T>(Option<T>);

impl<T> Nullable<T> {
    fn as_ref(&self) -> Option<&T> {
        self.0.as_ref()
    }

    fn is_some(&self) -> bool {
        self.0.is_some()
    }
}

impl<'de, T> Deserialize<'de> for Nullable<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Option::<T>::deserialize(deserializer).map(Self)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerResponse {
    schema_version: u32,
    kind: String,
    command: Nullable<String>,
    success: bool,
    input_echo: Nullable<Value>,
    units: WorkerUnits,
    provenance: WorkerProvenance,
    method: Nullable<WorkerMethodResult>,
    convergence: Nullable<WorkerConvergence>,
    energy_hartree: Nullable<f64>,
    gradient_hartree_per_bohr: Nullable<Vec<Vec<f64>>>,
    bond_order_matrix: Nullable<Vec<Vec<f64>>>,
    analysis: WorkerAnalysis,
    diagnostics: WorkerDiagnostics,
    error: Nullable<WorkerError>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerUnits {
    positions: String,
    energy: String,
    gradient: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerProvenance {
    pyscf_version: Nullable<String>,
    python_version: String,
    python_implementation: String,
    python_executable: String,
    platform: String,
    worker_path: String,
    worker_protocol: String,
    license_note: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerMethodResult {
    xc: String,
    basis: String,
    scf_type: Nullable<String>,
    dft_grid: WorkerDftGridResult,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerDftGridResult {
    level: u32,
    grid_response: bool,
    prune: Nullable<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerConvergence {
    converged: bool,
    scf_cycles: Nullable<u32>,
    conv_tol: f64,
    max_cycle: u32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerAnalysis {
    bond_order_method: Nullable<String>,
    bond_order_error: Nullable<String>,
    spin_square: Nullable<WorkerSpinSquare>,
    spin_square_error: Nullable<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerSpinSquare {
    s2: f64,
    multiplicity: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerDiagnostics {
    stdout: String,
    stderr: String,
    elapsed_seconds: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerError {
    category: String,
    message: String,
    stage: Nullable<String>,
    traceback: Nullable<String>,
}

#[derive(Debug)]
struct ValidatedSinglePoint {
    energy_hartree: f64,
    gradient_hartree_per_bohr: Vec<[f64; 3]>,
    bond_order_matrix: Option<Vec<Vec<f64>>>,
    pyscf_version: String,
    scf_cycles: u32,
}

fn parse_worker_response(stdout: &str) -> Result<WorkerResponse, BackendError> {
    if stdout.trim().is_empty() {
        return Err(BackendError::InvalidOutput(
            "PySCF worker stdout is empty; exactly one JSON response is required".to_owned(),
        ));
    }
    serde_json::from_str::<WorkerResponse>(stdout.trim()).map_err(|error| {
        BackendError::InvalidOutput(format!(
            "PySCF worker stdout is not exactly one structurally valid versioned JSON response: {error}"
        ))
    })
}

fn validate_units(units: &WorkerUnits) -> Result<(), BackendError> {
    if units.positions != "angstrom" {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports position units `{}`, expected exactly `angstrom`",
            units.positions
        )));
    }
    if units.energy != "hartree" {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports energy units `{}`, expected exactly `hartree`",
            units.energy
        )));
    }
    if units.gradient != "hartree/bohr" {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports gradient units `{}`, expected exactly `hartree/bohr`",
            units.gradient
        )));
    }
    Ok(())
}

fn validate_provenance(
    config: &PyscfConfig,
    provenance: &WorkerProvenance,
    require_pyscf_version: bool,
) -> Result<Option<String>, BackendError> {
    for (field, value) in [
        ("python_version", &provenance.python_version),
        ("python_implementation", &provenance.python_implementation),
        ("python_executable", &provenance.python_executable),
        ("platform", &provenance.platform),
        ("worker_path", &provenance.worker_path),
        ("license_note", &provenance.license_note),
    ] {
        if value.is_empty() {
            return Err(BackendError::InvalidOutput(format!(
                "PySCF worker provenance field `{field}` is empty"
            )));
        }
    }

    // `python_executable` and `worker_path` are required to be non-empty so the
    // diagnostic record is useful, but they are deliberately not equality-checked
    // against adapter configuration. Python may canonicalize a bare command,
    // venv launcher, symlink, or Windows path spelling differently, and the
    // embedded worker is materialized in a per-call temporary directory rather
    // than executed at the configured sentinel path. Those two fields are
    // therefore diagnostic-only, unlike the exact protocol/version/method checks.
    if provenance.worker_protocol != PYSCF_WORKER_PROTOCOL {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker protocol `{}` does not match expected `{PYSCF_WORKER_PROTOCOL}`; no normalization or compatibility guessing was attempted",
            provenance.worker_protocol
        )));
    }

    let version = provenance.pyscf_version.as_ref().cloned();
    if require_pyscf_version && version.is_none() {
        return Err(BackendError::InvalidOutput(
            "successful PySCF worker response did not report a PySCF version".to_owned(),
        ));
    }
    if let Some(version_text) = &version {
        if version_text.is_empty() {
            return Err(BackendError::InvalidOutput(
                "PySCF worker reported an empty PySCF version".to_owned(),
            ));
        }
        if let Some(expected) = config.expected_pyscf_version()
            && version_text != expected
        {
            return Err(BackendError::Unavailable(format!(
                "PySCF version mismatch: expected exactly {expected}, worker reported {version_text}; no version normalization or compatibility guessing was attempted"
            )));
        }
    }
    Ok(version)
}

fn validate_diagnostics(diagnostics: &WorkerDiagnostics) -> Result<(), BackendError> {
    if !diagnostics.elapsed_seconds.is_finite() || diagnostics.elapsed_seconds < 0.0 {
        return Err(BackendError::InvalidOutput(
            "PySCF worker diagnostics contain a negative or non-finite elapsed time".to_owned(),
        ));
    }
    Ok(())
}

fn validate_echo(response: &WorkerResponse, expected_echo: &Value) -> Result<(), BackendError> {
    let Some(echo) = response.input_echo.as_ref() else {
        return Err(BackendError::InvalidOutput(
            "PySCF worker response does not echo the complete input request".to_owned(),
        ));
    };
    if echo != expected_echo {
        return Err(BackendError::InvalidOutput(
            "PySCF worker input echo differs from the validated request; atom order, units, method, charge, or spin may have been reinterpreted".to_owned(),
        ));
    }
    Ok(())
}

fn validate_common_envelope(
    response: &WorkerResponse,
    config: &PyscfConfig,
    expected_command: &str,
    expected_echo: &Value,
) -> Result<(), BackendError> {
    if response.schema_version != PYSCF_WORKER_INTERFACE_VERSION {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker schema_version {} does not match expected {}; no compatibility fallback was attempted",
            response.schema_version, PYSCF_WORKER_INTERFACE_VERSION
        )));
    }
    if response.command.as_ref().map(String::as_str) != Some(expected_command) {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker response command does not match expected `{expected_command}`"
        )));
    }
    validate_units(&response.units)?;
    validate_provenance(config, &response.provenance, false)?;
    validate_diagnostics(&response.diagnostics)?;
    validate_echo(response, expected_echo)?;
    Ok(())
}

fn validate_method_result(
    config: &PyscfConfig,
    method: &WorkerMethodResult,
    expected_scf_type: Option<&str>,
) -> Result<(), BackendError> {
    if method.xc != PYSCF_WORKER_XC {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports xc `{}`, expected exactly `{PYSCF_WORKER_XC}`; no identifier normalization was attempted",
            method.xc
        )));
    }
    if method.basis != PYSCF_WORKER_BASIS {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports basis `{}`, expected exactly `{PYSCF_WORKER_BASIS}`; no identifier normalization was attempted",
            method.basis
        )));
    }
    if method.dft_grid.level != config.dft_grid_level() {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports DFT grid level {}, expected configured {}",
            method.dft_grid.level,
            config.dft_grid_level()
        )));
    }
    if method.dft_grid.prune.as_ref().map(String::as_str)
        != config.dft_grid_pruning().worker_json_value()
    {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports DFT grid pruning `{}`, expected configured `{}`",
            method
                .dft_grid
                .prune
                .as_ref()
                .map(String::as_str)
                .unwrap_or("None"),
            config.dft_grid_pruning().pyscf_name()
        )));
    }
    if !method.dft_grid.grid_response {
        return Err(BackendError::InvalidOutput(
            "PySCF worker did not confirm numerical-grid response terms in the nuclear gradient"
                .to_owned(),
        ));
    }
    if method.scf_type.as_ref().map(String::as_str) != expected_scf_type {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports scf_type {:?}, expected {:?}",
            method.scf_type.as_ref(),
            expected_scf_type
        )));
    }
    Ok(())
}

fn validate_convergence(
    config: &PyscfConfig,
    convergence: &WorkerConvergence,
    expected_converged: bool,
) -> Result<u32, BackendError> {
    if convergence.converged != expected_converged {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker convergence flag {} does not match expected {expected_converged} for this response kind",
            convergence.converged
        )));
    }
    let Some(cycles) = convergence.scf_cycles.as_ref().copied() else {
        return Err(BackendError::InvalidOutput(
            "PySCF worker convergence record lacks an explicit SCF cycle count".to_owned(),
        ));
    };
    if convergence.conv_tol != config.scf_conv_tol() {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports conv_tol {}, expected configured {}",
            convergence.conv_tol,
            config.scf_conv_tol()
        )));
    }
    if convergence.max_cycle != config.scf_max_cycle() {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports max_cycle {}, expected configured {}",
            convergence.max_cycle,
            config.scf_max_cycle()
        )));
    }
    // In the pinned stock RKS/UKS kernel max_cycle is positive, the iteration
    // loop is range(max_cycle), and mf.cycles is assigned cycle+1 after at
    // least one iteration. The optional conv_check extra diagonalization is
    // deliberately not included in mf.cycles. Consequently zero and
    // max_cycle+1 are not legitimate cycle counts for either converged or
    // explicitly non-converged completions of this protocol's uncustomized kernel.
    if cycles == 0 {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports an impossible zero SCF cycle count for max_cycle {}",
            convergence.max_cycle
        )));
    }
    if cycles > convergence.max_cycle {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker reports {cycles} SCF cycles, exceeding echoed max_cycle {}",
            convergence.max_cycle
        )));
    }
    Ok(cycles)
}

fn validate_analysis_for_success(
    analysis: &WorkerAnalysis,
    bond_order_matrix_present: bool,
    electron_count: u64,
) -> Result<(), BackendError> {
    if bond_order_matrix_present {
        if analysis.bond_order_method.as_ref().map(String::as_str) != Some("mayer") {
            return Err(BackendError::InvalidOutput(
                "PySCF worker returned a bond-order matrix without identifying it exactly as `mayer`".to_owned(),
            ));
        }
        if analysis.bond_order_error.is_some() {
            return Err(BackendError::InvalidOutput(
                "PySCF worker returned both a bond-order matrix and a bond-order error".to_owned(),
            ));
        }
    } else {
        if analysis.bond_order_method.is_some() {
            return Err(BackendError::InvalidOutput(
                "PySCF worker identifies a bond-order method but omits the matrix".to_owned(),
            ));
        }
        let missing_error = analysis
            .bond_order_error
            .as_ref()
            .is_none_or(|message| message.is_empty());
        if missing_error {
            return Err(BackendError::InvalidOutput(
                "PySCF worker omitted the optional bond-order matrix without an explicit error explanation".to_owned(),
            ));
        }
    }

    if let Some(spin_square) = analysis.spin_square.as_ref() {
        // The reported multiplicity is an effective 2S+1 diagnostic derived
        // from measured <S^2>, not a spin-purity proof. Even for a
        // spin-contaminated N-electron determinant it cannot correspond to
        // S<0 or S>N/2, so values outside 1..=N+1 are malformed rather than
        // merely contaminated. No exact comparison with the requested
        // multiplicity is made: UKS spin contamination is physically real.
        let maximum_multiplicity = electron_count.saturating_add(1) as f64;
        if !spin_square.s2.is_finite()
            || spin_square.s2 < 0.0
            || !spin_square.multiplicity.is_finite()
            || !(1.0..=maximum_multiplicity).contains(&spin_square.multiplicity)
        {
            return Err(BackendError::InvalidOutput(format!(
                "PySCF worker spin-square diagnostic has s2={} and multiplicity={}; s2 must be finite and non-negative and multiplicity must be finite in 1..={} for {electron_count} electrons",
                spin_square.s2, spin_square.multiplicity, maximum_multiplicity
            )));
        }
    }
    if analysis.spin_square.is_some() && analysis.spin_square_error.is_some() {
        return Err(BackendError::InvalidOutput(
            "PySCF worker returned both spin-square data and a spin-square error".to_owned(),
        ));
    }
    if analysis.spin_square.as_ref().is_none()
        && analysis
            .spin_square_error
            .as_ref()
            .is_none_or(|message| message.is_empty())
    {
        return Err(BackendError::InvalidOutput(
            "PySCF worker omitted the spin-square diagnostic without an explicit error explanation"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_empty_analysis(analysis: &WorkerAnalysis) -> Result<(), BackendError> {
    if analysis.bond_order_method.is_some()
        || analysis.bond_order_error.is_some()
        || analysis.spin_square.is_some()
        || analysis.spin_square_error.is_some()
    {
        return Err(BackendError::InvalidOutput(
            "PySCF worker probe/error response contains unexpected optional analysis data"
                .to_owned(),
        ));
    }
    Ok(())
}

fn convert_gradient(rows: &[Vec<f64>], atom_count: usize) -> Result<Vec<[f64; 3]>, BackendError> {
    if rows.len() != atom_count {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker gradient has {} rows for {atom_count} input atoms",
            rows.len()
        )));
    }
    let mut gradient = Vec::with_capacity(atom_count);
    for (index, row) in rows.iter().enumerate() {
        if row.len() != 3 {
            return Err(BackendError::InvalidOutput(format!(
                "PySCF worker gradient row {index} has {} components, expected exactly 3",
                row.len()
            )));
        }
        if row.iter().any(|component| !component.is_finite()) {
            return Err(BackendError::InvalidOutput(format!(
                "PySCF worker gradient row {index} contains a non-finite component"
            )));
        }
        gradient.push([row[0], row[1], row[2]]);
    }
    Ok(gradient)
}

fn validate_bond_matrix(
    rows: &[Vec<f64>],
    atom_count: usize,
) -> Result<Vec<Vec<f64>>, BackendError> {
    if rows.len() != atom_count {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker bond-order matrix has {} rows for {atom_count} input atoms",
            rows.len()
        )));
    }
    for (index, row) in rows.iter().enumerate() {
        if row.len() != atom_count {
            return Err(BackendError::InvalidOutput(format!(
                "PySCF worker bond-order matrix row {index} has {} entries for {atom_count} input atoms",
                row.len()
            )));
        }
        if row.iter().any(|value| !value.is_finite()) {
            return Err(BackendError::InvalidOutput(format!(
                "PySCF worker bond-order matrix row {index} contains a non-finite value"
            )));
        }
    }
    Ok(rows.to_vec())
}

fn validate_error_response(
    response: &WorkerResponse,
    config: &PyscfConfig,
    expected_command: &str,
    expected_echo: &Value,
    expected_scf_type: Option<&str>,
) -> Result<WorkerError, BackendError> {
    validate_common_envelope(response, config, expected_command, expected_echo)?;
    if response.kind != KIND_ERROR {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker response kind `{}` is not `error` while validating an error response",
            response.kind
        )));
    }
    if response.success {
        return Err(BackendError::InvalidOutput(
            "PySCF worker error response inconsistently reports success=true".to_owned(),
        ));
    }
    if response.energy_hartree.is_some()
        || response.gradient_hartree_per_bohr.is_some()
        || response.bond_order_matrix.is_some()
    {
        return Err(BackendError::InvalidOutput(
            "PySCF worker error response contains usable energy/gradient/bond-order data"
                .to_owned(),
        ));
    }
    validate_empty_analysis(&response.analysis)?;
    if let Some(method) = response.method.as_ref() {
        validate_method_result(config, method, expected_scf_type)?;
    }
    if let Some(convergence) = response.convergence.as_ref() {
        validate_convergence(config, convergence, false)?;
    }
    let Some(error) = response.error.as_ref() else {
        return Err(BackendError::InvalidOutput(
            "PySCF worker error response lacks the mandatory structured error object".to_owned(),
        ));
    };
    if !matches!(
        error.category.as_str(),
        "invalid_request"
            | "unsupported_input"
            | "import_error"
            | "backend_failure"
            | "non_converged"
            | "internal_error"
    ) {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker returned unknown error category `{}`",
            error.category
        )));
    }
    if error.message.is_empty() {
        return Err(BackendError::InvalidOutput(
            "PySCF worker error message is empty".to_owned(),
        ));
    }
    if error.category == "non_converged" && response.convergence.as_ref().is_none() {
        return Err(BackendError::InvalidOutput(
            "PySCF worker non-convergence error lacks an explicit convergence record".to_owned(),
        ));
    }
    Ok(error.clone())
}

fn validate_probe_response(
    response: &WorkerResponse,
    config: &PyscfConfig,
    expected_echo: &Value,
) -> Result<String, BackendError> {
    validate_common_envelope(response, config, COMMAND_PROBE, expected_echo)?;
    if response.kind != KIND_PROBE_RESULT {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker response kind `{}` is not `{KIND_PROBE_RESULT}`",
            response.kind
        )));
    }
    if !response.success || response.error.is_some() {
        return Err(BackendError::InvalidOutput(
            "PySCF probe success/error state is internally inconsistent".to_owned(),
        ));
    }
    let Some(method) = response.method.as_ref() else {
        return Err(BackendError::InvalidOutput(
            "PySCF probe response lacks method provenance".to_owned(),
        ));
    };
    validate_method_result(config, method, None)?;
    if response.convergence.is_some()
        || response.energy_hartree.is_some()
        || response.gradient_hartree_per_bohr.is_some()
        || response.bond_order_matrix.is_some()
    {
        return Err(BackendError::InvalidOutput(
            "PySCF probe response contains unexpected single-point data".to_owned(),
        ));
    }
    validate_empty_analysis(&response.analysis)?;
    let version = validate_provenance(config, &response.provenance, true)?
        .expect("required PySCF version was validated");
    Ok(version)
}

fn validate_single_point_response(
    response: &WorkerResponse,
    config: &PyscfConfig,
    expected_echo: &Value,
    atom_count: usize,
    electron_count: u64,
    expected_scf_type: &str,
) -> Result<ValidatedSinglePoint, BackendError> {
    validate_common_envelope(response, config, COMMAND_SINGLE_POINT, expected_echo)?;
    if response.kind != KIND_SINGLE_POINT_RESULT {
        return Err(BackendError::InvalidOutput(format!(
            "PySCF worker response kind `{}` is not `{KIND_SINGLE_POINT_RESULT}`",
            response.kind
        )));
    }
    if !response.success || response.error.is_some() {
        return Err(BackendError::InvalidOutput(
            "PySCF single-point success/error state is internally inconsistent".to_owned(),
        ));
    }
    let Some(method) = response.method.as_ref() else {
        return Err(BackendError::InvalidOutput(
            "PySCF single-point response lacks method provenance".to_owned(),
        ));
    };
    validate_method_result(config, method, Some(expected_scf_type))?;
    let Some(convergence) = response.convergence.as_ref() else {
        return Err(BackendError::InvalidOutput(
            "PySCF single-point response lacks explicit convergence representation".to_owned(),
        ));
    };
    let scf_cycles = validate_convergence(config, convergence, true)?;
    let pyscf_version = validate_provenance(config, &response.provenance, true)?
        .expect("required PySCF version was validated");

    let Some(energy_hartree) = response.energy_hartree.as_ref().copied() else {
        return Err(BackendError::InvalidOutput(
            "PySCF single-point response lacks energy_hartree".to_owned(),
        ));
    };
    if !energy_hartree.is_finite() {
        return Err(BackendError::InvalidOutput(
            "PySCF single-point energy is not finite".to_owned(),
        ));
    }
    let Some(gradient_rows) = response.gradient_hartree_per_bohr.as_ref() else {
        return Err(BackendError::InvalidOutput(
            "PySCF single-point response lacks gradient_hartree_per_bohr".to_owned(),
        ));
    };
    let gradient_hartree_per_bohr = convert_gradient(gradient_rows, atom_count)?;
    let bond_order_matrix = match response.bond_order_matrix.as_ref() {
        Some(rows) => Some(validate_bond_matrix(rows, atom_count)?),
        None => None,
    };
    validate_analysis_for_success(
        &response.analysis,
        bond_order_matrix.is_some(),
        electron_count,
    )?;

    Ok(ValidatedSinglePoint {
        energy_hartree,
        gradient_hartree_per_bohr,
        bond_order_matrix,
        pyscf_version,
        scf_cycles,
    })
}

fn probe_worker_error(error: &WorkerError) -> BackendError {
    let detail = worker_error_detail(error);
    match error.category.as_str() {
        "invalid_request" | "internal_error" => BackendError::Adapter(format!(
            "PySCF worker rejected or mishandled the adapter-generated probe request: {detail}"
        )),
        _ => BackendError::Unavailable(format!("PySCF backend probe failed: {detail}")),
    }
}

fn worker_error_detail(error: &WorkerError) -> String {
    let mut detail = bounded_chars(&error.message, MAX_DIAGNOSTIC_CHARS);
    if let Some(stage) = error.stage.as_ref()
        && !stage.is_empty()
    {
        detail.push_str(&format!(" (stage: {stage})"));
    }
    if error
        .traceback
        .as_ref()
        .is_some_and(|traceback| !traceback.is_empty())
    {
        detail.push_str("; the worker captured a bounded traceback diagnostic");
    }
    detail
}

fn worker_error_to_backend_error(
    error: WorkerError,
    response: &WorkerResponse,
    completion: &ProcessOutcome,
    nonzero_process: bool,
) -> BackendError {
    let mut detail = worker_error_detail(&error);
    if nonzero_process {
        detail.push_str(&format!(
            "; worker process also exited with {} although structured errors must use exit status zero",
            completion.status
        ));
    }
    if !response.diagnostics.stderr.trim().is_empty() {
        detail.push_str(&format!(
            "; worker captured stderr tail: {}",
            tail_chars(&response.diagnostics.stderr, MAX_DIAGNOSTIC_CHARS)
        ));
    }
    if !completion.stderr.trim().is_empty() {
        detail.push_str(&format!(
            "; process stderr tail: {}",
            tail_chars(&completion.stderr, MAX_DIAGNOSTIC_CHARS)
        ));
    }

    match error.category.as_str() {
        "import_error" => BackendError::Unavailable(format!(
            "PySCF or a required Python module is unavailable: {detail}"
        )),
        "unsupported_input" => BackendError::UnsupportedScene(detail),
        "non_converged" => BackendError::NonConverged(detail),
        "invalid_request" => BackendError::Adapter(format!(
            "PySCF worker rejected the adapter-generated protocol input: {detail}"
        )),
        "backend_failure" => BackendError::BackendFailed(detail),
        "internal_error" => {
            BackendError::BackendFailed(format!("PySCF worker internal error: {detail}"))
        }
        // Categories are validated before this function is called.
        _ => BackendError::InvalidOutput(format!(
            "PySCF worker returned unhandled error category `{}`",
            error.category
        )),
    }
}

fn probe_nonzero_error(completion: &ProcessOutcome) -> BackendError {
    let mut message = format!(
        "PySCF worker probe process exited with {}; structured probe errors must use exit status zero",
        completion.status
    );
    if !completion.stderr.trim().is_empty() {
        message.push_str(&format!(
            "; process stderr tail: {}",
            tail_chars(&completion.stderr, MAX_DIAGNOSTIC_CHARS)
        ));
    }
    if !completion.stdout.trim().is_empty() {
        message.push_str(&format!(
            "; process stdout tail: {}",
            tail_chars(&completion.stdout, MAX_DIAGNOSTIC_CHARS)
        ));
    }
    BackendError::Unavailable(message)
}

fn nonzero_completion_error(completion: &ProcessOutcome) -> BackendError {
    let mut message = format!(
        "PySCF worker process exited with {}; structured calculation errors must use exit status zero",
        completion.status
    );
    if !completion.stderr.trim().is_empty() {
        message.push_str(&format!(
            "; process stderr tail: {}",
            tail_chars(&completion.stderr, MAX_DIAGNOSTIC_CHARS)
        ));
    }
    if !completion.stdout.trim().is_empty() {
        message.push_str(&format!(
            "; process stdout tail: {}",
            tail_chars(&completion.stdout, MAX_DIAGNOSTIC_CHARS)
        ));
    }
    BackendError::BackendFailed(message)
}

fn attach_stdout_diagnostic(error: BackendError, stdout: &str) -> BackendError {
    if stdout.trim().is_empty() {
        return error;
    }
    let suffix = format!(
        "; worker stdout tail: {}",
        tail_chars(stdout, MAX_DIAGNOSTIC_CHARS)
    );
    match error {
        BackendError::InvalidOutput(message) => BackendError::InvalidOutput(message + &suffix),
        other => other,
    }
}

fn bounded_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let prefix: String = text.chars().take(max_chars).collect();
    format!("{prefix}... [truncated {} characters]", count - max_chars)
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let tail: String = text.chars().skip(count.saturating_sub(max_chars)).collect();
    format!(
        "[truncated {} leading characters] ...{tail}",
        count - max_chars
    )
}

fn spin_diagnostic(analysis: &WorkerAnalysis) -> String {
    if let Some(spin_square) = analysis.spin_square.as_ref() {
        format!(
            "spin diagnostic: worker-reported PySCF spin_square <S^2>={} multiplicity={}; diagnostic only beyond finite/range shape validation, not validated as a pure-spin multiplicity because UKS spin contamination is physically real",
            spin_square.s2, spin_square.multiplicity
        )
    } else {
        format!(
            "spin diagnostic unavailable: {}",
            analysis
                .spin_square_error
                .as_ref()
                .map(String::as_str)
                .unwrap_or("no worker explanation")
        )
    }
}

fn bond_order_diagnostic(analysis: &WorkerAnalysis, matrix_present: bool) -> String {
    if matrix_present {
        "bond orders: Mayer bond-order matrix computed by the pinned worker from PySCF density/overlap matrices using symmetric-by-construction unordered atom-pair evaluation; optional analysis values are not validated chemical bond orders".to_owned()
    } else {
        format!(
            "bond orders unavailable: {}",
            analysis
                .bond_order_error
                .as_ref()
                .map(String::as_str)
                .unwrap_or("no worker explanation")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendGeometryAtom;
    use crate::domain::{
        AtomId, CanonicalSolvent, ImplicitSolvationModel, Position, SolvationEnvironment,
    };
    use serde_json::json;
    use std::sync::Mutex;

    fn atom(id: u64, z: u16, symbol: &str, x: f64, y: f64, z_coord: f64) -> BackendGeometryAtom {
        BackendGeometryAtom::new(
            AtomId::new(id).unwrap(),
            z,
            symbol,
            Position::new(x, y, z_coord).unwrap(),
        )
    }

    fn h2_request() -> SinglePointRequest {
        SinglePointRequest::new(
            vec![
                atom(11, 1, "H", 0.0, 0.0, 0.0),
                atom(7, 1, "H", 0.0, 0.0, 0.74),
            ],
            0,
            1,
        )
    }

    fn li_doublet_request() -> SinglePointRequest {
        SinglePointRequest::new(vec![atom(3, 3, "Li", 0.0, 0.0, 0.0)], 0, 2)
    }

    fn write_executable_fixture(path: &Path) {
        fs::write(path, "test executable fixture\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut permissions = fs::metadata(path).unwrap().permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(path, permissions).unwrap();
        }
    }

    fn test_config(directory: &Path) -> PyscfConfig {
        let worker = directory.join("fake_pyscf_worker.py");
        fs::write(&worker, "# test fixture; not executed\n").unwrap();
        PyscfConfig::new("python-not-used-in-unit-tests", worker)
    }

    fn outcome_success(stdout: String) -> ProcessOutcome {
        ProcessOutcome::new(true, "exit code 0", stdout, "", Duration::from_millis(3))
    }

    fn provenance_json() -> Value {
        json!({
            "pyscf_version": PYSCF_PINNED_VERSION,
            "python_version": "3.13.7",
            "python_implementation": "CPython",
            "python_executable": "test-python",
            "platform": "test-platform",
            "worker_path": "test-worker",
            "worker_protocol": PYSCF_WORKER_PROTOCOL,
            "license_note": "PySCF core is distributed under Apache-2.0; test fixture"
        })
    }

    fn success_response_json(input_echo: &Value) -> Value {
        json!({
            "schema_version": PYSCF_WORKER_INTERFACE_VERSION,
            "kind": KIND_SINGLE_POINT_RESULT,
            "command": COMMAND_SINGLE_POINT,
            "success": true,
            "input_echo": input_echo,
            "units": {"positions":"angstrom","energy":"hartree","gradient":"hartree/bohr"},
            "provenance": provenance_json(),
            "method": {
                "xc": "b3lyp",
                "basis": "def2-SVP",
                "scf_type": "RKS",
                "dft_grid": {"level": 3, "grid_response": true, "prune": "nwchem_prune"}
            },
            "convergence": {
                "converged": true,
                "scf_cycles": 5,
                "conv_tol": 1.0e-9,
                "max_cycle": 100
            },
            "energy_hartree": -1.1734967936863177,
            "gradient_hartree_per_bohr": [
                [0.0, 0.0, 0.015269949742301503],
                [0.0, 0.0, -0.015269949742301336]
            ],
            "bond_order_matrix": [
                [0.0, 0.9999999999999996],
                [0.9999999999999996, 0.0]
            ],
            "analysis": {
                "bond_order_method": "mayer",
                "bond_order_error": null,
                "spin_square": {"s2": 0.0, "multiplicity": 1.0},
                "spin_square_error": null
            },
            "diagnostics": {"stdout":"","stderr":"","elapsed_seconds":0.01},
            "error": null
        })
    }

    fn probe_response_json(input_echo: &Value) -> Value {
        json!({
            "schema_version": PYSCF_WORKER_INTERFACE_VERSION,
            "kind": KIND_PROBE_RESULT,
            "command": COMMAND_PROBE,
            "success": true,
            "input_echo": input_echo,
            "units": {"positions":"angstrom","energy":"hartree","gradient":"hartree/bohr"},
            "provenance": provenance_json(),
            "method": {
                "xc": "b3lyp",
                "basis": "def2-SVP",
                "scf_type": null,
                "dft_grid": {"level": 3, "grid_response": true, "prune": "nwchem_prune"}
            },
            "convergence": null,
            "energy_hartree": null,
            "gradient_hartree_per_bohr": null,
            "bond_order_matrix": null,
            "analysis": {
                "bond_order_method": null,
                "bond_order_error": null,
                "spin_square": null,
                "spin_square_error": null
            },
            "diagnostics": {"stdout":"","stderr":"","elapsed_seconds":0.01},
            "error": null
        })
    }

    /// Makes a fixture response report the same numerical settings that a strict
    /// real worker would report for the supplied request. Tests can then perturb
    /// one field deliberately instead of accidentally relying on production
    /// defaults when the backend configuration is customized.
    fn align_response_numerics_with_request(response: &mut Value, request: &Value) {
        response["method"]["dft_grid"] = request["method"]["dft_grid"].clone();
        if let Some(scf) = request.get("scf")
            && response.get("convergence").is_some_and(Value::is_object)
        {
            response["convergence"]["conv_tol"] = scf["conv_tol"].clone();
            response["convergence"]["max_cycle"] = scf["max_cycle"].clone();
        }
    }

    fn success_response_matching_request(request: &Value) -> Value {
        let mut response = success_response_json(request);
        align_response_numerics_with_request(&mut response, request);
        response
    }

    fn probe_response_matching_request(request: &Value) -> Value {
        let mut response = probe_response_json(request);
        align_response_numerics_with_request(&mut response, request);
        response
    }

    fn error_response_json(input_echo: &Value, category: &str) -> Value {
        let convergence = if category == "non_converged" {
            json!({
                "converged": false,
                "scf_cycles": 100,
                "conv_tol": 1.0e-9,
                "max_cycle": 100
            })
        } else {
            Value::Null
        };
        json!({
            "schema_version": PYSCF_WORKER_INTERFACE_VERSION,
            "kind": KIND_ERROR,
            "command": COMMAND_SINGLE_POINT,
            "success": false,
            "input_echo": input_echo,
            "units": {"positions":"angstrom","energy":"hartree","gradient":"hartree/bohr"},
            "provenance": provenance_json(),
            "method": {
                "xc": "b3lyp",
                "basis": "def2-SVP",
                "scf_type": "RKS",
                "dft_grid": {"level": 3, "grid_response": true, "prune": "nwchem_prune"}
            },
            "convergence": convergence,
            "energy_hartree": null,
            "gradient_hartree_per_bohr": null,
            "bond_order_matrix": null,
            "analysis": {
                "bond_order_method": null,
                "bond_order_error": null,
                "spin_square": null,
                "spin_square_error": null
            },
            "diagnostics": {"stdout":"","stderr":"","elapsed_seconds":0.01},
            "error": {
                "category": category,
                "message": format!("fixture {category}"),
                "stage": "fixture",
                "traceback": null
            }
        })
    }

    fn backend_with_runner<F>(directory: &Path, runner: F) -> PyscfBackend
    where
        F: Fn(
                &mut Command,
                Option<&[u8]>,
                Duration,
                &AtomicBool,
            ) -> Result<ProcessOutcome, BackendError>
            + Send
            + Sync
            + 'static,
    {
        PyscfBackend::with_process_runner(test_config(directory), Arc::new(runner))
    }

    fn backend_with_config_and_runner<F>(config: PyscfConfig, runner: F) -> PyscfBackend
    where
        F: Fn(
                &mut Command,
                Option<&[u8]>,
                Duration,
                &AtomicBool,
            ) -> Result<ProcessOutcome, BackendError>
            + Send
            + Sync
            + 'static,
    {
        PyscfBackend::with_process_runner(config, Arc::new(runner))
    }

    struct PanicProcessRunner;

    impl ProcessRunner for PanicProcessRunner {
        fn run(
            &self,
            _command: &mut Command,
            _input: Option<&[u8]>,
            _timeout: Duration,
            _cancel: &AtomicBool,
        ) -> Result<ProcessOutcome, BackendError> {
            panic!("process runner must not be called after cancellation")
        }
    }

    fn echoing_success_runner<F>(
        decorate: F,
    ) -> impl Fn(
        &mut Command,
        Option<&[u8]>,
        Duration,
        &AtomicBool,
    ) -> Result<ProcessOutcome, BackendError>
    where
        F: FnMut(&mut Value) + Send + Sync + 'static,
    {
        let decorate = Mutex::new(decorate);
        move |_command, input, _timeout, _cancel| {
            let request: Value =
                serde_json::from_slice(input.expect("single-point input")).unwrap();
            let mut response = success_response_json(&request);
            (decorate.lock().unwrap())(&mut response);
            Ok(outcome_success(response.to_string()))
        }
    }

    fn calculate_request_with_decorated_response<F>(
        request: &SinglePointRequest,
        decorate: F,
    ) -> Result<SinglePointOutput, BackendError>
    where
        F: FnMut(&mut Value) + Send + Sync + 'static,
    {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend = backend_with_runner(fixture_dir.path(), echoing_success_runner(decorate));
        backend.calculate_single_point(request, &AtomicBool::new(false))
    }

    fn calculate_with_decorated_response<F>(decorate: F) -> Result<SinglePointOutput, BackendError>
    where
        F: FnMut(&mut Value) + Send + Sync + 'static,
    {
        calculate_request_with_decorated_response(&h2_request(), decorate)
    }

    #[test]
    fn validation_rejects_empty_scene() {
        let request = SinglePointRequest::new(Vec::new(), 0, 1);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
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

        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, _input, _timeout, _cancel| {
                panic!("exactly coincident input must be rejected before process spawn")
            });
        let error = backend
            .calculate_single_point(&request, &AtomicBool::new(false))
            .expect_err("coincident input must not reach the process runner");
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
    }

    #[test]
    fn validation_rejects_xtb_family_implicit_solvation_before_spawning() {
        let gas = h2_request();
        let request = SinglePointRequest::new_with_solvation(
            gas.atoms().to_vec(),
            gas.total_charge_e(),
            gas.multiplicity(),
            SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water),
        );
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(
            error
                .to_string()
                .contains("xTB-family alpb implicit solvation")
        );
        assert!(error.to_string().contains("canonical solvent `water`"));
        assert!(error.to_string().contains("cannot be silently ignored"));

        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, _input, _timeout, _cancel| {
                panic!("implicit-solvation input must be rejected before process spawn")
            });
        let error = backend
            .calculate_single_point(&request, &AtomicBool::new(false))
            .expect_err("implicit-solvation input must not reach the PySCF process runner");
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
    }

    #[test]
    fn validation_rejects_ambiguous_nuclear_identity() {
        let request = SinglePointRequest::new(vec![atom(1, 8, "H", 0.0, 0.0, 0.0)], 0, 2);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("ambiguous"));
    }

    #[test]
    fn validation_rejects_unknown_atomic_number() {
        let request = SinglePointRequest::new(vec![atom(1, 119, "Uue", 0.0, 0.0, 0.0)], 0, 2);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
    }

    #[test]
    fn element_verdict_query_and_validate_request_agree_for_every_atomic_number() {
        use crate::backend::{ElementBackendVerdict, element_backend_verdict};

        // The query is a restatement of this adapter's static input-validation
        // element exclusion from the shared identity-table constant.
        // Exhaustive coverage of the entire u16 atomic-number input domain
        // makes any drift between the two a test failure rather than a silent
        // UI inconsistency.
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
            match element_backend_verdict(BackendKind::Pyscf, z) {
                ElementBackendVerdict::Excluded { reason } => {
                    let error = validation.unwrap_err();
                    assert!(
                        matches!(error, BackendError::UnsupportedScene(_)),
                        "Z={z}: unrepresentable identities must be refused as unsupported input, got {error}"
                    );
                    assert!(
                        error.to_string().contains(reason),
                        "Z={z}: validation error must carry the exact shared exclusion reason `{reason}`, got `{error}`"
                    );
                }
                ElementBackendVerdict::NoKnownExclusion => {
                    assert!(
                        validation.is_ok(),
                        "Z={z}: no static exclusion is pinned, so a valid neutral-atom request must pass input validation (this is still not a support claim; basis availability is delegated to PySCF runtime errors); got {}",
                        validation.unwrap_err()
                    );
                }
            }
        }
    }

    #[test]
    fn element_verdict_excludes_only_identity_table_impossibilities() {
        use crate::backend::{ElementBackendVerdict, element_backend_verdict};

        // Boundary-focused documentation test: only Z=0 and Z>118 are
        // statically excluded, because no exact element identity exists for
        // them. No def2-SVP coverage is encoded here.
        for z in [0, 119, 120, u16::MAX] {
            assert_eq!(
                element_backend_verdict(BackendKind::Pyscf, z),
                ElementBackendVerdict::Excluded {
                    reason: PYSCF_Z_RANGE_EXCLUSION_REASON
                }
            );
        }
        // Every exact identity H..Og has no known exclusion, including the
        // lanthanides: PySCF has no f-in-core spin-mapping restriction at this
        // interface. None of these are support claims.
        for z in [1, 26, 57, 58, 64, 70, 71, 86, 92, 118] {
            assert_eq!(
                element_backend_verdict(BackendKind::Pyscf, z),
                ElementBackendVerdict::NoKnownExclusion
            );
        }
    }

    #[test]
    fn validation_rejects_impossible_electron_spin_parity() {
        // One electron cannot have multiplicity 1 / spin 0 in integer alpha/beta occupations.
        let request = SinglePointRequest::new(vec![atom(1, 1, "H", 0.0, 0.0, 0.0)], 0, 1);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("N_alpha/N_beta"));
    }

    #[test]
    fn validation_rejects_zero_multiplicity_before_underflow() {
        let request = SinglePointRequest::new(vec![atom(1, 1, "H", 0.0, 0.0, 0.0)], 0, 0);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("multiplicity"));
    }

    #[test]
    fn worker_request_uses_indices_not_atom_ids_and_exact_spin_mapping() {
        let observed = Arc::new(Mutex::new(None));
        let observed_clone = Arc::clone(&observed);
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend = backend_with_runner(
            fixture_dir.path(),
            move |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                *observed_clone.lock().unwrap() = Some(request.clone());
                Ok(outcome_success(success_response_json(&request).to_string()))
            },
        );

        backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();
        let request = observed.lock().unwrap().clone().unwrap();
        assert_eq!(request["schema_version"], PYSCF_WORKER_INTERFACE_VERSION);
        assert_eq!(request["command"], COMMAND_SINGLE_POINT);
        assert_eq!(request["total_charge_e"], 0);
        assert_eq!(request["multiplicity"], 1);
        assert_eq!(request["spin"], 0);
        assert_eq!(request["electron_count"], 2);
        assert_eq!(request["resources"]["max_memory_mb"], 1000);
        assert_eq!(request["resources"]["omp_threads"], 1);
        assert_eq!(request["method"]["dft_grid"]["level"], 3);
        assert_eq!(request["method"]["dft_grid"]["prune"], "nwchem_prune");
        let atoms = request["atoms"].as_array().unwrap();
        assert_eq!(atoms.len(), 2);
        assert_eq!(atoms[0]["index"], 0);
        assert_eq!(atoms[1]["index"], 1);
        assert_eq!(atoms[0]["atomic_number"], 1);
        assert_eq!(atoms[0]["symbol"], "H");
        assert!(atoms[0].get("atom_id").is_none());
        assert!(atoms[0].get("id").is_none());
        assert_eq!(atoms[1]["position_angstrom"], json!([0.0, 0.0, 0.74]));
    }

    #[test]
    fn grid_pruning_configuration_is_serialized_in_probe_and_single_point_requests() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let default_config = test_config(fixture_dir.path());
        assert_eq!(
            default_config.dft_grid_pruning(),
            PyscfDftGridPruning::NwchemPrune
        );

        let h2 = h2_request();
        let validated = validate_request(&h2).unwrap();
        for (pruning, expected_json) in [
            (PyscfDftGridPruning::NwchemPrune, json!("nwchem_prune")),
            (PyscfDftGridPruning::None, Value::Null),
        ] {
            let config = test_config(fixture_dir.path())
                .with_dft_grid_level(5)
                .unwrap()
                .with_dft_grid_pruning(pruning);
            for request_json in [
                serde_json::to_value(worker_probe_request(&config)).unwrap(),
                serde_json::to_value(worker_single_point_request(&h2, &config, &validated))
                    .unwrap(),
            ] {
                let grid = request_json["method"]["dft_grid"].as_object().unwrap();
                let serialized_prune = grid
                    .get("prune")
                    .expect("the nullable prune key must be explicitly serialized");
                assert_eq!(serialized_prune, &expected_json);
                assert_eq!(grid["level"], json!(5));
                assert_eq!(grid["grid_response"], json!(true));
            }
        }
    }

    #[test]
    fn production_defaults_and_numerical_settings_snapshot_are_explicit() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config = test_config(fixture_dir.path());
        assert_eq!(config.dft_grid_level(), PYSCF_DEFAULT_DFT_GRID_LEVEL);
        assert_eq!(config.dft_grid_level(), 3);
        assert_eq!(config.dft_grid_pruning(), PyscfDftGridPruning::NwchemPrune);
        assert_eq!(config.scf_conv_tol(), PYSCF_DEFAULT_SCF_CONV_TOL);
        assert_eq!(config.scf_conv_tol(), 1.0e-9);

        let settings = config.numerical_settings();
        assert_eq!(settings.dft_grid_level(), 3);
        assert_eq!(
            settings.dft_grid_pruning(),
            PyscfDftGridPruning::NwchemPrune
        );
        assert!(settings.dft_grid_response());
        assert_eq!(settings.scf_conv_tol_hartree(), 1.0e-9);
        assert_eq!(settings.scf_max_cycle(), PYSCF_DEFAULT_SCF_MAX_CYCLE);
        assert_eq!(settings.max_memory_mb(), PYSCF_DEFAULT_MAX_MEMORY_MB);
        assert_eq!(settings.omp_threads(), PYSCF_DEFAULT_OMP_THREADS);
        assert_eq!(PYSCF_WORKER_INTERFACE_VERSION, 2);
        assert_eq!(PYSCF_WORKER_PROTOCOL, "pyscf-worker-json/2");
        const { assert!(PYSCF_WORKER_GRID_RESPONSE) };
    }

    #[test]
    fn embedded_worker_is_materialized_byte_identically_in_per_call_workdir() {
        let config = PyscfConfig::new("python-not-used-in-unit-tests", compile_time_worker_path());
        let backend = backend_with_config_and_runner(
            config,
            move |command, input, _timeout, _cancel| {
                let args: Vec<&OsStr> = command.get_args().collect();
                assert_eq!(
                    args.len(),
                    2,
                    "Python invocation must be exactly -I plus the worker path"
                );
                assert_eq!(args[0], OsStr::new("-I"));
                let worker_path = Path::new(args[1]).to_path_buf();
                assert_eq!(
                    worker_path.file_name(),
                    Some(OsStr::new(EMBEDDED_WORKER_FILE_NAME))
                );
                assert_ne!(
                    worker_path,
                    compile_time_worker_path(),
                    "the embedded worker must be materialized rather than depend on the source-tree path"
                );
                assert_eq!(
                    command.get_current_dir(),
                    worker_path.parent(),
                    "the per-call temporary directory must be both cwd and worker directory"
                );
                assert_eq!(
                    fs::read(&worker_path)
                        .expect("embedded worker must exist while the process runner is invoked")
                        .as_slice(),
                    EMBEDDED_WORKER_SOURCE.as_bytes(),
                    "the materialized worker must be byte-identical to the embedded pinned source"
                );

                let request: Value = serde_json::from_slice(input.expect("probe input")).unwrap();
                assert_eq!(request["command"], json!(COMMAND_PROBE));
                Ok(outcome_success(
                    probe_response_matching_request(&request).to_string(),
                ))
            },
        );

        backend.probe().unwrap();
    }

    #[test]
    fn explicit_worker_path_is_executed_in_place_not_recopied() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config = test_config(fixture_dir.path());
        let expected_worker = config.worker_path().to_path_buf();
        let backend =
            backend_with_config_and_runner(config, move |command, input, _timeout, _cancel| {
                let args: Vec<&OsStr> = command.get_args().collect();
                assert_eq!(args.len(), 2);
                assert_eq!(Path::new(args[1]), expected_worker.as_path());

                let request: Value = serde_json::from_slice(input.expect("probe input")).unwrap();
                Ok(outcome_success(
                    probe_response_matching_request(&request).to_string(),
                ))
            });

        backend.probe().unwrap();
    }

    #[test]
    fn probe_timeout_default_is_cold_start_tolerant_and_watchdog_compatible() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config = test_config(fixture_dir.path());
        assert_eq!(PYSCF_PROBE_TIMEOUT_SECONDS, 45);
        assert_eq!(
            config.probe_timeout(),
            Duration::from_secs(PYSCF_PROBE_TIMEOUT_SECONDS)
        );
        assert!(
            config.probe_timeout() + Duration::from_secs(15)
                <= crate::backend::probe::BACKEND_PROBE_WATCHDOG_TIMEOUT,
            "the child probe limit must leave ten watchdog seconds after the five-second termination grace"
        );
    }

    #[test]
    fn configured_probe_and_single_point_timeouts_reach_process_runner_independently() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let probe_timeout = Duration::from_secs(37);
        let single_point_timeout = Duration::from_secs(91);
        let config = test_config(fixture_dir.path())
            .with_probe_timeout(probe_timeout)
            .unwrap()
            .with_single_point_timeout(single_point_timeout)
            .unwrap();
        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_clone = Arc::clone(&observed);
        let backend =
            backend_with_config_and_runner(config, move |_command, input, timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.expect("worker input")).unwrap();
                let command = request["command"].as_str().unwrap().to_owned();
                observed_clone
                    .lock()
                    .unwrap()
                    .push((command.clone(), timeout));
                let response = if command == COMMAND_PROBE {
                    probe_response_matching_request(&request)
                } else {
                    assert_eq!(command, COMMAND_SINGLE_POINT);
                    success_response_matching_request(&request)
                };
                Ok(outcome_success(response.to_string()))
            });

        backend.probe().unwrap();
        backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();

        let observed = observed.lock().unwrap();
        assert_eq!(
            observed.as_slice(),
            &[
                (COMMAND_PROBE.to_owned(), probe_timeout),
                (COMMAND_SINGLE_POINT.to_owned(), single_point_timeout),
            ]
        );
    }

    #[test]
    fn finite_difference_screening_numerics_accept_compliant_explicit_values() {
        let fixture_dir = tempfile::tempdir().unwrap();
        for (level, conv_tol) in [(5, 1.0e-9), (6, 5.0e-10), (9, 1.0e-12)] {
            let config = test_config(fixture_dir.path())
                .with_finite_difference_screening_numerics(level, conv_tol)
                .unwrap();
            assert_eq!(config.dft_grid_level(), level);
            assert_eq!(config.dft_grid_pruning(), PyscfDftGridPruning::None);
            assert_eq!(config.scf_conv_tol(), conv_tol);
            let settings = config.numerical_settings();
            assert_eq!(settings.dft_grid_level(), level);
            assert_eq!(settings.dft_grid_pruning(), PyscfDftGridPruning::None);
            assert_eq!(settings.scf_conv_tol_hartree(), conv_tol);
        }
    }

    #[test]
    fn finite_difference_screening_numerics_reject_looser_or_invalid_values() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let base = test_config(fixture_dir.path());
        for level in [0, 4, 10] {
            let error = base
                .clone()
                .with_finite_difference_screening_numerics(level, 1.0e-9)
                .unwrap_err();
            assert!(matches!(error, BackendError::Adapter(_)));
            assert!(error.to_string().contains("DFT grid level"));
        }
        for conv_tol in [0.0, -1.0e-12, f64::NAN, f64::INFINITY, 1.1e-9, 1.0e-8] {
            let error = base
                .clone()
                .with_finite_difference_screening_numerics(5, conv_tol)
                .unwrap_err();
            assert!(matches!(error, BackendError::Adapter(_)));
            assert!(error.to_string().contains("conv_tol"));
        }
    }

    #[test]
    fn discovered_config_overrides_apply_numerics_and_preserve_discovered_paths() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let discovered = test_config(fixture_dir.path());
        let discovered_python = discovered.python_executable().to_path_buf();
        let discovered_worker = discovered.worker_path().to_path_buf();

        let overridden = apply_discovered_config_overrides(discovered, |config| {
            config.with_finite_difference_screening_numerics(6, 5.0e-10)
        })
        .unwrap();

        assert_eq!(overridden.python_executable(), discovered_python);
        assert_eq!(overridden.worker_path(), discovered_worker);
        assert_eq!(overridden.dft_grid_level(), 6);
        assert_eq!(overridden.dft_grid_pruning(), PyscfDftGridPruning::None);
        assert_eq!(overridden.scf_conv_tol(), 5.0e-10);
    }

    #[test]
    fn discovered_config_overrides_reject_replacing_discovery_paths() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let replacement_worker = fixture_dir.path().join("replacement-worker.py");
        fs::write(&replacement_worker, "# replacement fixture\n").unwrap();
        let replacement_python = fixture_dir.path().join("replacement-python");
        let replacement = PyscfConfig::new(&replacement_python, &replacement_worker);

        let error =
            apply_discovered_config_overrides(test_config(fixture_dir.path()), |_discovered| {
                Ok(replacement)
            })
            .unwrap_err();
        assert!(matches!(error, BackendError::Adapter(_)));
        assert!(error.to_string().contains("preserve the discovered Python"));
    }

    #[test]
    fn customized_numerics_are_serialized_snapshoted_and_reflected_in_output_provenance() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config = test_config(fixture_dir.path())
            .with_finite_difference_screening_numerics(6, 5.0e-10)
            .unwrap()
            .with_scf_max_cycle(77)
            .unwrap()
            .with_max_memory_mb(2048)
            .unwrap()
            .with_omp_threads(2)
            .unwrap();
        let expected_settings = config.numerical_settings();
        let expected_conv_provenance = format!(
            "scf conv_tol={:e} hartree",
            expected_settings.scf_conv_tol_hartree()
        );
        let backend =
            backend_with_config_and_runner(config, move |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                assert_eq!(request["method"]["dft_grid"]["level"], json!(6));
                assert_eq!(request["method"]["dft_grid"]["prune"], Value::Null);
                assert_eq!(request["method"]["dft_grid"]["grid_response"], json!(true));
                assert_eq!(request["scf"]["conv_tol"], json!(5.0e-10));
                assert_eq!(request["scf"]["max_cycle"], json!(77));
                assert_eq!(request["resources"]["max_memory_mb"], json!(2048));
                assert_eq!(request["resources"]["omp_threads"], json!(2));
                Ok(outcome_success(
                    success_response_matching_request(&request).to_string(),
                ))
            });

        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();
        assert_eq!(backend.numerical_settings(), expected_settings);
        let provenance = output.method_version().unwrap();
        assert!(provenance.contains("grid level 6"));
        assert!(provenance.contains("grids.prune=None"));
        assert!(provenance.contains("grid_response=true"));
        assert!(provenance.contains(&expected_conv_provenance));
        assert!(provenance.contains("max_cycle=77"));
        assert!(provenance.contains("max_memory_mb=2048"));
        assert!(provenance.contains("omp_threads=2"));
        assert!(provenance.contains("not numerical validation"));
    }

    #[test]
    fn probe_descriptor_uses_customized_numerical_settings() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config = test_config(fixture_dir.path())
            .with_finite_difference_screening_numerics(7, 2.5e-10)
            .unwrap();
        let backend =
            backend_with_config_and_runner(config, move |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                assert_eq!(request["command"], json!(COMMAND_PROBE));
                assert_eq!(request["method"]["dft_grid"]["level"], json!(7));
                assert_eq!(request["method"]["dft_grid"]["prune"], Value::Null);
                Ok(outcome_success(
                    probe_response_matching_request(&request).to_string(),
                ))
            });

        let descriptor = backend.probe().unwrap();
        let provenance = descriptor.method_version().unwrap();
        assert!(provenance.contains("grid level 7"));
        assert!(provenance.contains("grids.prune=None"));
        assert!(provenance.contains("grid_response=true"));
        assert!(provenance.contains("scf conv_tol=2.5e-10 hartree"));
        assert!(provenance.contains("not numerical validation"));
    }

    #[test]
    fn unpruned_grid_configuration_round_trips_worker_output_provenance() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config =
            test_config(fixture_dir.path()).with_dft_grid_pruning(PyscfDftGridPruning::None);
        let backend =
            backend_with_config_and_runner(config, move |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                assert_eq!(
                    request["method"]["dft_grid"].get("prune"),
                    Some(&Value::Null),
                    "PySCF's unpruned None setting must serialize as explicit JSON null"
                );
                let mut response = success_response_json(&request);
                response["method"]["dft_grid"]["prune"] = Value::Null;
                Ok(outcome_success(response.to_string()))
            });

        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();
        let provenance = output.method_version().unwrap();
        assert!(provenance.contains("grids.prune=None"));
        assert!(provenance.contains("not numerical validation"));
    }

    #[test]
    fn mismatched_grid_pruning_echo_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["method"]["dft_grid"]["prune"] = Value::Null;
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("grid pruning"));
    }

    #[test]
    fn missing_grid_pruning_echo_key_is_rejected_during_deserialization() {
        let error = calculate_with_decorated_response(|response| {
            response["method"]["dft_grid"]
                .as_object_mut()
                .unwrap()
                .remove("prune");
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("prune"));
    }

    #[test]
    fn customized_grid_echo_is_strictly_checked_against_configured_values() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config = test_config(fixture_dir.path())
            .with_finite_difference_screening_numerics(6, 5.0e-10)
            .unwrap();
        let backend =
            backend_with_config_and_runner(config, move |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                let mut response = success_response_json(&request);
                // Keep the customized SCF echo correct but leave the grid echo at
                // the production defaults. The adapter must not normalize this
                // back to the configured finite-difference grid.
                response["convergence"]["conv_tol"] = request["scf"]["conv_tol"].clone();
                response["convergence"]["max_cycle"] = request["scf"]["max_cycle"].clone();
                Ok(outcome_success(response.to_string()))
            });

        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("DFT grid level"));
    }

    #[test]
    fn customized_conv_tol_echo_is_strictly_checked_against_configured_value() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let config = test_config(fixture_dir.path())
            .with_finite_difference_screening_numerics(6, 5.0e-10)
            .unwrap();
        let backend =
            backend_with_config_and_runner(config, move |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                let mut response = success_response_json(&request);
                // Keep the customized grid echo correct but leave conv_tol at the
                // production default 1e-9 rather than the configured 5e-10.
                response["method"]["dft_grid"] = request["method"]["dft_grid"].clone();
                Ok(outcome_success(response.to_string()))
            });

        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("conv_tol"));
    }

    #[test]
    fn grid_response_false_is_rejected_even_when_input_echo_matches() {
        let error = calculate_with_decorated_response(|response| {
            response["method"]["dft_grid"]["grid_response"] = json!(false);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("numerical-grid response"));
    }

    #[test]
    fn wrong_worker_schema_version_is_rejected_without_compatibility_fallback() {
        let error = calculate_with_decorated_response(|response| {
            response["schema_version"] = json!(1);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("schema_version"));
    }

    #[test]
    fn wrong_worker_protocol_provenance_is_rejected_without_normalization() {
        let error = calculate_with_decorated_response(|response| {
            response["provenance"]["worker_protocol"] = json!("pyscf-worker-json/1");
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("pyscf-worker-json/2"));
    }

    #[test]
    fn successful_fake_calculation_validates_output_shape_and_provenance() {
        let output = calculate_with_decorated_response(|_| {}).unwrap();
        assert!(output.converged());
        assert_eq!(output.energy_hartree(), -1.1734967936863177);
        assert_eq!(output.gradient_hartree_per_bohr().len(), 2);
        assert_eq!(output.bond_order_matrix().unwrap().len(), 2);
        assert!(matches!(
            output.bond_order_evidence(),
            Some(BondOrderEvidence::DenseMatrix(_))
        ));
        assert_eq!(output.backend_version(), Some(PYSCF_PINNED_VERSION));
        assert_eq!(output.method_name(), PYSCF_METHOD_NAME);
        assert!(output.method_version().unwrap().contains("RKS"));
        assert!(
            output
                .method_version()
                .unwrap()
                .contains("not numerical validation")
        );
        output.validate_for_atom_count(2).unwrap();
    }

    #[test]
    fn missing_successful_scf_cycle_count_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["convergence"]["scf_cycles"] = Value::Null;
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("explicit SCF cycle count"));
    }

    #[test]
    fn zero_successful_scf_cycle_count_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["convergence"]["scf_cycles"] = json!(0);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("zero SCF cycle count"));
    }

    #[test]
    fn scf_cycle_count_above_max_cycle_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["convergence"]["scf_cycles"] = json!(101);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("exceeding echoed max_cycle"));
    }

    #[test]
    fn successful_scf_cycle_count_may_equal_max_cycle() {
        let output = calculate_with_decorated_response(|response| {
            response["convergence"]["scf_cycles"] = json!(100);
        })
        .unwrap();
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("converged in 100 cycles"))
        );
    }

    #[test]
    fn negative_spin_square_s2_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["analysis"]["spin_square"]["s2"] = json!(-1.0e-12);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("finite and non-negative"));
    }

    #[test]
    fn spin_multiplicity_below_one_is_impossible_and_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["analysis"]["spin_square"]["multiplicity"] = json!(0.5);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(
            error
                .to_string()
                .contains("multiplicity must be finite in 1..=")
        );
    }

    #[test]
    fn spin_multiplicity_above_electron_count_plus_one_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["analysis"]["spin_square"]["s2"] = json!(3.75);
            response["analysis"]["spin_square"]["multiplicity"] = json!(4.0);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("for 2 electrons"));
    }

    #[test]
    fn nonfinite_spin_square_values_are_rejected_by_semantic_validation() {
        // Strict JSON cannot represent NaN or infinity, so a wire response with
        // either value is already malformed before semantic validation. This
        // direct validator test keeps the defensive invariant itself covered.
        for (s2, multiplicity) in [
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (f64::NEG_INFINITY, 1.0),
            (0.0, f64::NAN),
            (0.0, f64::INFINITY),
        ] {
            let analysis = WorkerAnalysis {
                bond_order_method: Nullable(Some("mayer".to_owned())),
                bond_order_error: Nullable(None),
                spin_square: Nullable(Some(WorkerSpinSquare { s2, multiplicity })),
                spin_square_error: Nullable(None),
            };
            let error = validate_analysis_for_success(&analysis, true, 2).unwrap_err();
            assert!(matches!(error, BackendError::InvalidOutput(_)));
            assert!(error.to_string().contains("spin-square diagnostic"));
        }
    }

    #[test]
    fn nonfinite_spin_square_json_is_rejected_before_output_use() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                let response_text = success_response_json(&request).to_string();
                let response_text = response_text.replacen("\"s2\":0.0", "\"s2\":NaN", 1);
                assert!(response_text.contains("\"s2\":NaN"));
                Ok(outcome_success(response_text))
            });
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
    }

    #[test]
    fn spin_contaminated_uks_diagnostic_is_not_forced_to_requested_multiplicity() {
        let output = calculate_request_with_decorated_response(&li_doublet_request(), |response| {
            response["method"]["scf_type"] = json!("UKS");
            response["gradient_hartree_per_bohr"] = json!([[0.0, 0.0, 0.0]]);
            response["bond_order_matrix"] = json!([[0.0]]);
            response["analysis"]["spin_square"] = json!({
                "s2": 1.0,
                "multiplicity": 2.23606797749979
            });
        })
        .unwrap();
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("not validated as a pure-spin multiplicity"))
        );
    }

    #[test]
    fn worker_reported_executable_and_worker_paths_are_diagnostic_only() {
        let output = calculate_with_decorated_response(|response| {
            response["provenance"]["python_executable"] = json!("completely-different-python");
            response["provenance"]["worker_path"] = json!("completely-different-worker.py");
        })
        .unwrap();
        assert!(output.diagnostics().iter().any(|line| {
            line.contains("paths diagnostic-only")
                && line.contains("completely-different-python")
                && line.contains("completely-different-worker.py")
        }));
    }

    #[test]
    fn echo_mismatch_is_invalid_output() {
        let error = calculate_with_decorated_response(|response| {
            response["input_echo"]["atoms"][0]["position_angstrom"][2] = json!(0.01);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("input echo"));
    }

    #[test]
    fn wrong_gradient_shape_is_invalid_output() {
        let error = calculate_with_decorated_response(|response| {
            response["gradient_hartree_per_bohr"]
                .as_array_mut()
                .unwrap()
                .pop();
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("gradient"));
    }

    #[test]
    fn wrong_bond_matrix_shape_is_invalid_output() {
        let error = calculate_with_decorated_response(|response| {
            response["bond_order_matrix"] = json!([[0.0]]);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("bond-order matrix"));
    }

    #[test]
    fn uppercase_or_normalized_method_identifier_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["method"]["xc"] = json!("B3LYP");
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("xc"));
    }

    #[test]
    fn wrong_scf_type_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["method"]["scf_type"] = json!("UKS");
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("scf_type"));
    }

    #[test]
    fn wrong_units_are_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["units"]["gradient"] = json!("hartree/angstrom");
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("gradient units"));
    }

    #[test]
    fn pinned_pyscf_version_mismatch_is_unavailable_not_normalized() {
        let error = calculate_with_decorated_response(|response| {
            response["provenance"]["pyscf_version"] = json!("2.15.0");
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::Unavailable(_)));
        assert!(error.to_string().contains("version mismatch"));
    }

    #[test]
    fn missing_spin_diagnostic_explanation_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["analysis"]["spin_square"] = Value::Null;
            response["analysis"]["spin_square_error"] = Value::Null;
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("spin-square"));
    }

    #[test]
    fn absent_bond_matrix_requires_explicit_error() {
        let error = calculate_with_decorated_response(|response| {
            response["bond_order_matrix"] = Value::Null;
            response["analysis"]["bond_order_method"] = Value::Null;
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
        assert!(error.to_string().contains("bond-order matrix"));
    }

    #[test]
    fn bond_matrix_absence_with_error_is_accepted_as_explicitly_unavailable() {
        let output = calculate_with_decorated_response(|response| {
            response["bond_order_matrix"] = Value::Null;
            response["analysis"]["bond_order_method"] = Value::Null;
            response["analysis"]["bond_order_error"] = json!("fixture analysis failure");
        })
        .unwrap();
        assert!(output.bond_order_matrix().is_none());
        assert!(
            output
                .diagnostics()
                .iter()
                .any(|line| line.contains("fixture analysis failure"))
        );
    }

    #[test]
    fn nonconvergence_maps_to_nonconverged_error() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                Ok(outcome_success(
                    error_response_json(&request, "non_converged").to_string(),
                ))
            });
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::NonConverged(_)));
    }

    #[test]
    fn unsupported_input_maps_to_unsupported_scene() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                Ok(outcome_success(
                    error_response_json(&request, "unsupported_input").to_string(),
                ))
            });
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
    }

    #[test]
    fn invalid_request_maps_to_adapter_protocol_error() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                Ok(outcome_success(
                    error_response_json(&request, "invalid_request").to_string(),
                ))
            });
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::Adapter(_)));
    }

    #[test]
    fn malformed_stdout_is_invalid_output() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, _input, _timeout, _cancel| {
                Ok(outcome_success("this is not json".to_owned()))
            });
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
    }

    #[test]
    fn unknown_top_level_key_is_rejected() {
        let error = calculate_with_decorated_response(|response| {
            response["unexpected"] = json!(true);
        })
        .unwrap_err();
        assert!(matches!(error, BackendError::InvalidOutput(_)));
    }

    #[test]
    fn nonzero_exit_without_valid_error_is_backend_failure() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, _input, _timeout, _cancel| {
                Ok(ProcessOutcome::new(
                    false,
                    "exit code 2",
                    "",
                    "native crash",
                    Duration::from_millis(1),
                ))
            });
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(matches!(error, BackendError::BackendFailed(_)));
        assert!(error.to_string().contains("native crash"));
    }

    #[test]
    fn cancellation_is_checked_before_worker_lookup_or_process_start() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let missing_worker = fixture_dir.path().join("missing.py");
        let config = PyscfConfig::new("python-not-used", missing_worker);
        let backend = PyscfBackend::with_process_runner(config, Arc::new(PanicProcessRunner));
        let error = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(true))
            .unwrap_err();
        assert!(matches!(error, BackendError::Cancelled));
    }

    #[test]
    fn fake_probe_returns_exact_descriptor_metadata() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                assert_eq!(request["command"], COMMAND_PROBE);
                Ok(outcome_success(probe_response_json(&request).to_string()))
            });
        let descriptor = backend.probe().unwrap();
        assert_eq!(descriptor.kind(), BackendKind::Pyscf);
        assert_eq!(descriptor.backend_version(), Some(PYSCF_PINNED_VERSION));
        assert_eq!(descriptor.method_name(), PYSCF_METHOD_NAME);
        assert!(descriptor.method_version().unwrap().contains("Apache-2.0"));
        assert!(
            descriptor
                .method_version()
                .unwrap()
                .contains("not numerical validation")
        );
    }

    #[test]
    fn probe_structured_import_error_is_unavailable() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let backend =
            backend_with_runner(fixture_dir.path(), |_command, input, _timeout, _cancel| {
                let request: Value = serde_json::from_slice(input.unwrap()).unwrap();
                let mut response = error_response_json(&request, "import_error");
                response["command"] = json!(COMMAND_PROBE);
                response["method"] = Value::Null;
                Ok(outcome_success(response.to_string()))
            });
        let error = backend.probe().unwrap_err();
        assert!(matches!(error, BackendError::Unavailable(_)));
        assert!(
            error.to_string().contains("import_error") || error.to_string().contains("fixture")
        );
    }

    #[test]
    fn bare_python_command_override_resolves_through_path() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let bin_dir = fixture_dir.path().join("path-bin");
        fs::create_dir(&bin_dir).unwrap();
        let executable_file_name = if cfg!(windows) {
            "python-test.exe"
        } else {
            "python-test"
        };
        let executable = bin_dir.join(executable_file_name);
        write_executable_fixture(&executable);
        let path_value = env::join_paths([bin_dir.as_path()]).unwrap();

        let resolved = discover_python_executable(
            Some(OsStr::new("python-test")),
            Some(path_value.as_os_str()),
            &[],
        )
        .unwrap();
        assert_eq!(resolved, std::path::absolute(&executable).unwrap());
    }

    #[test]
    fn unresolved_bare_python_command_reports_path_resolution_failure() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let empty_bin = fixture_dir.path().join("empty-path-bin");
        fs::create_dir(&empty_bin).unwrap();
        let path_value = env::join_paths([empty_bin.as_path()]).unwrap();

        let error = discover_python_executable(
            Some(OsStr::new("python-test-not-present")),
            Some(path_value.as_os_str()),
            &[],
        )
        .unwrap_err();
        assert!(matches!(error, BackendError::Unavailable(_)));
        let message = error.to_string();
        assert!(message.contains("not resolvable as an executable through PATH"));
        assert!(message.contains("no per-user PySCF fallback"));
    }

    #[test]
    fn explicit_missing_python_path_keeps_explicit_file_error_reporting() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let missing = fixture_dir.path().join("missing-python");
        let bin_dir = fixture_dir.path().join("path-bin");
        fs::create_dir(&bin_dir).unwrap();
        let path_executable_name = if cfg!(windows) {
            "missing-python.exe"
        } else {
            "missing-python"
        };
        write_executable_fixture(&bin_dir.join(path_executable_name));
        let path_value = env::join_paths([bin_dir.as_path()]).unwrap();

        let error = discover_python_executable(
            Some(missing.as_os_str()),
            Some(path_value.as_os_str()),
            &[],
        )
        .unwrap_err();
        assert!(matches!(error, BackendError::Unavailable(_)));
        let message = error.to_string();
        assert!(message.contains(
            "PySCF Python interpreter from the INTERACTIVE_QC_PYSCF_PYTHON environment variable is unavailable"
        ));
        assert!(message.contains(&missing.display().to_string()));
    }

    #[test]
    fn config_validation_rejects_invalid_explicit_settings() {
        let fixture_dir = tempfile::tempdir().unwrap();
        let worker = fixture_dir.path().join("worker.py");
        fs::write(&worker, "# fixture\n").unwrap();
        let config = PyscfConfig::new("python", worker);
        assert!(config.clone().with_dft_grid_level(10).is_err());
        assert!(config.clone().with_scf_conv_tol(0.0).is_err());
        assert!(config.clone().with_scf_max_cycle(0).is_err());
        assert!(config.clone().with_max_memory_mb(0).is_err());
        assert!(config.clone().with_omp_threads(0).is_err());
        assert!(config.clone().with_probe_timeout(Duration::ZERO).is_err());
        assert!(config.with_expected_pyscf_version("").is_err());
    }

    #[test]
    #[ignore = "requires a real explicitly configured PySCF 2.15.1 installation"]
    fn real_pyscf_finite_difference_configuration_single_point_when_explicitly_enabled() {
        if env::var_os("INTERACTIVE_QC_RUN_PYSCF_INTEGRATION").is_none() {
            return;
        }
        let backend = PyscfBackend::discover_with(|config| {
            config.with_finite_difference_screening_numerics(5, 1.0e-9)
        })
        .unwrap();
        assert_eq!(backend.config().dft_grid_level(), 5);
        assert_eq!(
            backend.config().dft_grid_pruning(),
            PyscfDftGridPruning::None
        );
        assert_eq!(backend.config().scf_conv_tol(), 1.0e-9);

        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();
        assert!(output.converged());
        let provenance = output.method_version().unwrap();
        assert!(provenance.contains("grid level 5"));
        assert!(provenance.contains("grids.prune=None"));
        assert!(provenance.contains("grid_response=true"));
        assert!(provenance.contains("scf conv_tol=1e-9 hartree"));
    }

    #[test]
    #[ignore = "requires a real explicitly configured PySCF 2.15.1 installation"]
    fn real_pyscf_h2_single_point_when_explicitly_enabled() {
        if env::var_os("INTERACTIVE_QC_RUN_PYSCF_INTEGRATION").is_none() {
            return;
        }
        let backend = PyscfBackend::discover().unwrap();
        let output = backend
            .calculate_single_point(&h2_request(), &AtomicBool::new(false))
            .unwrap();
        assert!(output.converged());
        assert_eq!(output.gradient_hartree_per_bohr().len(), 2);
        assert!(output.energy_hartree().is_finite());
        let Some(BondOrderEvidence::DenseMatrix(matrix)) = output.bond_order_evidence() else {
            panic!("real converged H2 output should include dense Mayer bond-order evidence");
        };
        assert_eq!(
            matrix[0][1], matrix[1][0],
            "the worker's symmetric-by-construction pair evaluation must emit bitwise-identical transpose values"
        );
    }
}
