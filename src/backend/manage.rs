//! Managed backend package installation, detection and removal.
//!
//! This module is the package-management layer for the Windows x86-64 desktop
//! application. It deliberately separates three facts that are easy to
//! conflate:
//!
//! * a fixed per-user managed installation layout exists;
//! * an external executable/interpreter/library is configured through an
//!   environment variable or discoverable through `PATH`; and
//! * the backend actually works, which can only be established by the real
//!   backend probe in [`crate::backend::probe`].
//!
//! Detection here is intentionally cheap filesystem detection. It never runs a
//! backend and never treats the mere presence of a file as scientific or
//! runtime validation. Conversely, installation uses a non-interactive
//! embedded PowerShell script that verifies the pinned native archive SHA-256
//! checksums before extraction and performs the same basic version/import
//! checks used by the launcher setup script.
//!
//! Managed files are rooted at `<local application data>/interactive-qc/backends`,
//! which is `%LOCALAPPDATA%\interactive-qc\backends` on a normal Windows
//! installation. Removal only ever targets the exact fixed per-component
//! directory below that root. External environment-override or `PATH`
//! installations are detected for user information but are never modified,
//! replaced or deleted.

use std::env;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use bevy::prelude::Resource;
use directories::{BaseDirs, ProjectDirs};

use crate::backend::pyscf::PYSCF_PYTHON_ENV;
use crate::backend::xtb::XTB_EXECUTABLE_ENV;

/// Exact tblite release installed into the managed layout.
pub const MANAGED_TBLITE_VERSION: &str = "0.8.0";
/// Exact PySCF release installed into the managed layout.
pub const MANAGED_PYSCF_VERSION: &str = "2.15.1";
/// Exact native xTB release installed into the managed layout.
pub const MANAGED_XTB_VERSION: &str = "6.8.0";

/// Authoritative tblite installation prefix at build time and on Windows at runtime.
pub const TBLITE_PREFIX_ENV: &str = "TBLITE_DIR";

const MANAGED_APPLICATION_DIRECTORY: &str = "interactive-qc";
const MANAGED_BACKENDS_DIRECTORY: &str = "backends";
const PACKAGE_SETUP_PS1: &str = include_str!("package_setup.ps1");

/// Backend component with a fixed managed installation layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ManagedComponent {
    /// Native tblite 0.8.0 library archive.
    Tblite,
    /// Python virtual environment containing PySCF 2.15.1.
    Pyscf,
    /// Native xTB 6.8.0 executable archive.
    Xtb,
}

impl ManagedComponent {
    /// All managed components in deterministic order.
    pub const ALL: [Self; 3] = [Self::Tblite, Self::Pyscf, Self::Xtb];

    /// Lowercase machine identifier passed to the embedded setup script.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tblite => "tblite",
            Self::Pyscf => "pyscf",
            Self::Xtb => "xtb",
        }
    }

    /// Human-facing component name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Tblite => "tblite",
            Self::Pyscf => "PySCF",
            Self::Xtb => "xTB",
        }
    }

    /// Exact upstream version managed by this package layer.
    pub const fn pinned_version(self) -> &'static str {
        match self {
            Self::Tblite => MANAGED_TBLITE_VERSION,
            Self::Pyscf => MANAGED_PYSCF_VERSION,
            Self::Xtb => MANAGED_XTB_VERSION,
        }
    }

    /// Fixed directory name directly below the managed backend root.
    pub const fn directory_name(self) -> &'static str {
        match self {
            Self::Tblite => "tblite-0.8.0",
            Self::Pyscf => "pyscf-2.15.1",
            Self::Xtb => "xtb-6.8.0",
        }
    }
}

/// Whether automatic package installation is supported on this build target.
///
/// The embedded installer and the fixed Windows executable layouts support
/// Windows x86-64 only. This is a compile-time target fact, not a probe result.
pub const fn package_management_platform_supported() -> bool {
    cfg!(all(windows, target_arch = "x86_64"))
}

/// Coarse filesystem-detection summary for one component.
///
/// `ManagedInstallPresent` means the fixed managed marker file exists. It wins
/// over `ExternallyConfigured` in this summary so a package-management UI can
/// tell that managed files are present; any simultaneous external configuration
/// is still retained in [`ComponentDetection::external_configurations`]. Runtime
/// discovery precedence is a separate adapter concern: for example an xTB or
/// PySCF environment override can take precedence over the managed installation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ComponentInstallStatus {
    /// The fixed managed marker file exists.
    ManagedInstallPresent,
    /// No managed marker exists, but an environment override or suitable PATH
    /// candidate is configured/present. The candidate can still be broken; inspect
    /// [`ExternalConfiguration::problem`].
    ExternallyConfigured,
    /// Neither a fixed managed marker nor external configuration was detected.
    Missing,
    /// This build target is not supported by the package-management installer.
    UnsupportedPlatform,
}

/// Source of one external filesystem-detection candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ExternalConfigurationSource {
    /// An explicit environment variable. The payload is the variable name.
    EnvironmentVariable(&'static str),
    /// The process `PATH` list.
    Path,
    Launcher,
}

impl ExternalConfigurationSource {
    /// Stable display/detection name of the source.
    pub const fn name(self) -> &'static str {
        match self {
            Self::EnvironmentVariable(name) => name,
            Self::Path => "PATH",
            Self::Launcher => "v0.1 launcher",
        }
    }
}

/// One cheap external-installation filesystem candidate.
///
/// `path` is the file actually checked. For `TBLITE_DIR` it is the expected
/// `lib/libtblite-0.dll` below the configured prefix, not merely the prefix.
/// A non-`None` problem means the file is absent or not cheaply usable. The
/// candidate is still reported for an explicit environment override because
/// that override is configuration evidence and may be authoritative for real
/// backend discovery even when broken.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternalConfiguration {
    source: ExternalConfigurationSource,
    path: PathBuf,
    problem: Option<String>,
}

impl ExternalConfiguration {
    /// Environment variable or PATH source.
    pub const fn source(&self) -> ExternalConfigurationSource {
        self.source
    }

    /// File candidate checked by cheap filesystem detection.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Cheap filesystem problem, or `None` when the candidate is a usable file.
    pub fn problem(&self) -> Option<&str> {
        self.problem.as_deref()
    }

    /// Whether the candidate passed the cheap file checks. This is not a
    /// backend probe and says nothing about version or scientific correctness.
    pub fn cheaply_usable(&self) -> bool {
        self.problem.is_none()
    }
}

/// Fixed filesystem layout for one managed component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManagedComponentLayout {
    root: PathBuf,
    directory: PathBuf,
    marker_paths: Vec<PathBuf>,
}

impl ManagedComponentLayout {
    /// Managed backend root supplied to construct this layout.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Fixed per-component directory directly below the root.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Marker files in preferred order. Any one regular file is evidence of
    /// the fixed managed layout. xTB has two markers because both normalized
    /// `bin/` and raw archive `stage/bin/` layouts are recognized.
    pub fn marker_paths(&self) -> &[PathBuf] {
        &self.marker_paths
    }
}

/// Constructs the fixed managed layout for `component` below `root`.
///
/// This function is pure path construction. It does not test whether the
/// paths exist and does not support arbitrary component versions.
pub fn managed_component_layout(
    root: &Path,
    component: ManagedComponent,
) -> ManagedComponentLayout {
    let directory = root.join(component.directory_name());
    let marker_paths = match component {
        ManagedComponent::Tblite => vec![
            directory
                .join("windows-x86_64")
                .join("lib")
                .join("libtblite-0.dll"),
        ],
        ManagedComponent::Pyscf => vec![directory.join("Scripts").join("python.exe")],
        ManagedComponent::Xtb => vec![
            directory.join("bin").join("xtb.exe"),
            directory.join("stage").join("bin").join("xtb.exe"),
        ],
    };
    ManagedComponentLayout {
        root: root.to_path_buf(),
        directory,
        marker_paths,
    }
}

/// Constructs the managed backend root below a platform local-data directory.
///
/// Passing `%LOCALAPPDATA%` on Windows produces exactly
/// `%LOCALAPPDATA%\interactive-qc\backends`.
pub fn managed_root_from_local_app_data(local_app_data: &Path) -> PathBuf {
    local_app_data
        .join(MANAGED_APPLICATION_DIRECTORY)
        .join(MANAGED_BACKENDS_DIRECTORY)
}

/// Read the exact path recorded by the v0.1 launcher. PowerShell 5 writes a UTF-8 BOM.
pub(super) fn launcher_install(root: &Path, component: ManagedComponent) -> Option<PathBuf> {
    let record = fs::read_to_string(root.join(format!("{}.txt", component.as_str()))).ok()?;
    let path = PathBuf::from(record.trim_start_matches('\u{feff}').trim());
    let relative = path.strip_prefix(root).ok()?;
    let mut parts = relative.components();
    let directory = parts.next()?.as_os_str().to_str()?;
    let suffix = directory
        .strip_prefix(component.directory_name())?
        .strip_prefix('-')?;
    if suffix.len() != 32 || !suffix.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let expected = match component {
        ManagedComponent::Tblite => Path::new("windows-x86_64"),
        ManagedComponent::Pyscf => Path::new("venv/Scripts/python.exe"),
        ManagedComponent::Xtb => Path::new("stage/bin/xtb.exe"),
    };
    if parts.as_path() != expected {
        return None;
    }
    let file = if component == ManagedComponent::Tblite {
        path.join("lib/libtblite-0.dll")
    } else {
        path
    };
    file.is_file().then_some(file)
}

/// Environment and platform inputs used by cheap detection.
///
/// The fields are explicit so unit tests and future non-process callers do not
/// need to mutate process-global environment variables. [`Self::for_current_process`]
/// reads the real process state. `local_app_data` is the platform local-data
/// directory itself, not the `interactive-qc` suffix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetectionEnvironment {
    /// Whether this build/target pair supports the managed Windows installer.
    pub platform_supported: bool,
    /// Platform local application-data directory used to derive the managed root.
    pub local_app_data: Option<PathBuf>,
    /// Process PATH value, split using the platform separator.
    pub path: Option<OsString>,
    /// Optional external tblite installation prefix.
    pub tblite_dir: Option<OsString>,
    /// Optional authoritative PySCF Python override.
    pub pyscf_python: Option<OsString>,
    /// Optional authoritative xTB executable override.
    pub xtb_exe: Option<OsString>,
}

impl DetectionEnvironment {
    /// Reads detection inputs for the current process without probing backends.
    ///
    /// `BaseDirs::data_local_dir` is used because that is the same source as
    /// the existing Rust xTB/PySCF discovery. On normal Windows it is exactly
    /// `%LOCALAPPDATA%`.
    pub fn for_current_process() -> Self {
        Self {
            platform_supported: package_management_platform_supported(),
            local_app_data: BaseDirs::new().map(|dirs| dirs.data_local_dir().to_path_buf()),
            path: env::var_os("PATH"),
            tblite_dir: env::var_os(TBLITE_PREFIX_ENV),
            pyscf_python: env::var_os(PYSCF_PYTHON_ENV),
            xtb_exe: env::var_os(XTB_EXECUTABLE_ENV),
        }
    }
}

/// Detailed cheap filesystem detection for one component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComponentDetection {
    component: ManagedComponent,
    status: ComponentInstallStatus,
    managed_root: Option<PathBuf>,
    managed_directory_exists: bool,
    managed_marker_present: Option<PathBuf>,
    managed_marker_paths: Vec<PathBuf>,
    external_configurations: Vec<ExternalConfiguration>,
    notes: Vec<String>,
}

impl ComponentDetection {
    /// Component described by this detection result.
    pub const fn component(&self) -> ManagedComponent {
        self.component
    }

    /// Lossy coarse summary. Inspect the detailed fields when both managed and
    /// external installations can coexist.
    pub const fn status(&self) -> ComponentInstallStatus {
        self.status
    }

    /// Fixed managed root when the platform local-data directory was available.
    pub fn managed_root(&self) -> Option<&Path> {
        self.managed_root.as_deref()
    }

    /// Whether the fixed per-component directory exists, even when incomplete.
    pub const fn managed_directory_exists(&self) -> bool {
        self.managed_directory_exists
    }

    /// First fixed managed marker that is a regular file, in layout preference order.
    pub fn managed_marker_present(&self) -> Option<&Path> {
        self.managed_marker_present.as_deref()
    }

    /// All fixed managed markers in layout preference order.
    pub fn managed_marker_paths(&self) -> &[PathBuf] {
        &self.managed_marker_paths
    }

    /// External environment/PATH candidates. These are never managed or removed.
    pub fn external_configurations(&self) -> &[ExternalConfiguration] {
        &self.external_configurations
    }

    /// Non-fatal detection caveats, such as an incomplete fixed directory or
    /// necessarily incomplete PySCF package evidence.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }
}

/// Derives the managed root for explicit detection inputs.
pub fn managed_root_for_environment(environment: &DetectionEnvironment) -> Option<PathBuf> {
    environment
        .local_app_data
        .as_deref()
        .map(managed_root_from_local_app_data)
}

/// Returns the current process's managed backend root when a platform local
/// data directory is available.
pub fn managed_root() -> Option<PathBuf> {
    managed_root_for_environment(&DetectionEnvironment::for_current_process())
}

fn summarize_status(
    platform_supported: bool,
    managed_present: bool,
    external_configured: bool,
) -> ComponentInstallStatus {
    if !platform_supported {
        ComponentInstallStatus::UnsupportedPlatform
    } else if managed_present {
        ComponentInstallStatus::ManagedInstallPresent
    } else if external_configured {
        ComponentInstallStatus::ExternallyConfigured
    } else {
        ComponentInstallStatus::Missing
    }
}

fn cheap_file_problem(path: &Path) -> Option<String> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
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

fn external_candidate(source: ExternalConfigurationSource, path: PathBuf) -> ExternalConfiguration {
    let problem = cheap_file_problem(&path);
    ExternalConfiguration {
        source,
        path,
        problem,
    }
}

fn path_file_candidates(path_value: Option<&OsStr>, file_name: &str) -> Vec<PathBuf> {
    path_value
        .map(|value| {
            env::split_paths(value)
                .map(|directory| directory.join(file_name))
                .collect()
        })
        .unwrap_or_default()
}

fn first_usable_path_candidate(path_value: Option<&OsStr>, file_name: &str) -> Option<PathBuf> {
    path_file_candidates(path_value, file_name)
        .into_iter()
        .find(|candidate| cheap_file_problem(candidate).is_none())
}

fn is_bare_command_name(path: &Path) -> bool {
    path.file_name() == Some(path.as_os_str())
}

fn path_command_candidate(directory: &Path, command: &OsStr) -> PathBuf {
    let mut candidate = directory.join(command);
    // Match the Windows process-resolution behavior mirrored by the PySCF
    // adapter: a bare extensionless command resolves as `.exe`.
    if cfg!(windows) && !command.as_encoded_bytes().contains(&b'.') {
        candidate.set_extension("exe");
    }
    candidate
}

fn resolve_bare_command_in_path(command: &OsStr, path_value: Option<&OsStr>) -> Option<PathBuf> {
    for directory in path_value.map(env::split_paths).into_iter().flatten() {
        let candidate = path_command_candidate(&directory, command);
        if cheap_file_problem(&candidate).is_none() {
            return if candidate.is_absolute() {
                Some(candidate)
            } else {
                std::path::absolute(&candidate).ok()
            };
        }
    }
    None
}

fn pyscf_exact_dist_info_near_interpreter(python: &Path) -> bool {
    let mut roots = Vec::new();
    if let Some(parent) = python.parent() {
        if parent.file_name() == Some(OsStr::new("Scripts"))
            && let Some(venv_root) = parent.parent()
        {
            roots.push(venv_root.to_path_buf());
        }
        roots.push(parent.to_path_buf());
    }
    roots.into_iter().any(|root| {
        root.join("Lib")
            .join("site-packages")
            .join(format!("pyscf-{MANAGED_PYSCF_VERSION}.dist-info"))
            .is_dir()
    })
}

fn detect_tblite_externals(environment: &DetectionEnvironment) -> Vec<ExternalConfiguration> {
    let mut external = Vec::new();
    if let Some(prefix) = environment.tblite_dir.as_deref()
        && !prefix.is_empty()
    {
        let checked = PathBuf::from(prefix).join("lib").join("libtblite-0.dll");
        external.push(external_candidate(
            ExternalConfigurationSource::EnvironmentVariable(TBLITE_PREFIX_ENV),
            checked,
        ));
    }
    if let Some(path) = first_usable_path_candidate(environment.path.as_deref(), "libtblite-0.dll")
        && !external.iter().any(|candidate| candidate.path == path)
    {
        external.push(external_candidate(ExternalConfigurationSource::Path, path));
    }
    external
}

fn detect_xtb_externals(environment: &DetectionEnvironment) -> Vec<ExternalConfiguration> {
    let mut external = Vec::new();
    if let Some(executable) = environment.xtb_exe.as_deref()
        && !executable.is_empty()
    {
        external.push(external_candidate(
            ExternalConfigurationSource::EnvironmentVariable(XTB_EXECUTABLE_ENV),
            PathBuf::from(executable),
        ));
    }
    if let Some(path) = first_usable_path_candidate(environment.path.as_deref(), "xtb.exe")
        && !external.iter().any(|candidate| candidate.path == path)
    {
        external.push(external_candidate(ExternalConfigurationSource::Path, path));
    }
    external
}

fn detect_pyscf_externals(
    environment: &DetectionEnvironment,
    notes: &mut Vec<String>,
) -> Vec<ExternalConfiguration> {
    let mut external = Vec::new();
    if let Some(configured) = environment.pyscf_python.as_deref()
        && !configured.is_empty()
    {
        let configured_path = PathBuf::from(configured);
        let (checked, resolution_problem) = if is_bare_command_name(&configured_path) {
            match resolve_bare_command_in_path(configured, environment.path.as_deref()) {
                Some(resolved) => (resolved, None),
                None => (
                    configured_path.clone(),
                    Some(format!(
                        "bare command `{configured:?}` is not resolvable as an executable through PATH"
                    )),
                ),
            }
        } else {
            (configured_path, None)
        };
        let mut candidate = external_candidate(
            ExternalConfigurationSource::EnvironmentVariable(PYSCF_PYTHON_ENV),
            checked,
        );
        if candidate.problem.is_none() {
            candidate.problem = resolution_problem;
        }
        external.push(candidate);
    }

    // A python.exe in PATH is not sufficient evidence of a PySCF installation.
    // Look for the exact pinned dist-info directory in the adjacent Windows
    // `Lib/site-packages` layout. This is deliberately conservative because
    // user-site, conda and other layouts cannot be proven by this cheap check.
    let mut saw_path_python = false;
    let mut path_python_with_pyscf = None;
    for candidate in path_file_candidates(environment.path.as_deref(), "python.exe") {
        if cheap_file_problem(&candidate).is_some() {
            continue;
        }
        saw_path_python = true;
        if pyscf_exact_dist_info_near_interpreter(&candidate) {
            path_python_with_pyscf = Some(candidate);
            break;
        }
    }
    if let Some(path) = path_python_with_pyscf {
        if !external.iter().any(|candidate| candidate.path == path) {
            external.push(external_candidate(ExternalConfigurationSource::Path, path));
        }
    } else if saw_path_python {
        notes.push(format!(
            "a usable python.exe was found in PATH, but no adjacent pyscf-{MANAGED_PYSCF_VERSION}.dist-info directory was detected; this cheap check does not prove absence of PySCF in user-site or nonstandard Python layouts, and ordinary PATH Python is not selected by the existing PySCF adapter unless {PYSCF_PYTHON_ENV} is set"
        ));
    }
    external
}

/// Performs cheap filesystem detection for one component using explicit
/// environment inputs.
///
/// No backend process or native library is executed. External candidates and
/// managed marker files are filesystem evidence only; the real backend probe
/// remains authoritative for usability, version and runtime behavior.
pub fn detect_component_with_environment(
    component: ManagedComponent,
    environment: &DetectionEnvironment,
) -> ComponentDetection {
    let managed_root = managed_root_for_environment(environment);
    let mut managed_directory_exists = false;
    let mut managed_marker_present = None;
    let mut managed_marker_paths = Vec::new();
    let mut notes = Vec::new();

    if let Some(root) = managed_root.as_deref() {
        let layout = managed_component_layout(root, component);
        managed_directory_exists = layout.directory().is_dir();
        managed_marker_present = layout
            .marker_paths()
            .iter()
            .find(|path| path.is_file())
            .cloned();
        managed_marker_paths = layout.marker_paths().to_vec();
        if managed_directory_exists && managed_marker_present.is_none() {
            notes.push(format!(
                "the fixed managed directory `{}` exists but none of its fixed marker files is present; treat it as incomplete and remove it through the managed uninstall operation before reinstalling",
                layout.directory().display()
            ));
        }
    } else {
        notes.push(
            "no platform local application-data directory was available for managed-install detection"
                .to_owned(),
        );
    }

    let mut external_configurations = if environment.platform_supported {
        match component {
            ManagedComponent::Tblite => detect_tblite_externals(environment),
            ManagedComponent::Pyscf => detect_pyscf_externals(environment, &mut notes),
            ManagedComponent::Xtb => detect_xtb_externals(environment),
        }
    } else {
        Vec::new()
    };
    if environment.platform_supported
        && let Some(path) = managed_root
            .as_deref()
            .and_then(|root| launcher_install(root, component))
    {
        external_configurations.push(external_candidate(
            ExternalConfigurationSource::Launcher,
            path,
        ));
    }
    let status = summarize_status(
        environment.platform_supported,
        managed_marker_present.is_some(),
        !external_configurations.is_empty(),
    );

    ComponentDetection {
        component,
        status,
        managed_root,
        managed_directory_exists,
        managed_marker_present,
        managed_marker_paths,
        external_configurations,
        notes,
    }
}

/// Performs cheap filesystem detection for one component in the current process.
pub fn detect_component(component: ManagedComponent) -> ComponentDetection {
    detect_component_with_environment(component, &DetectionEnvironment::for_current_process())
}

/// One selectable package-management operation.
///
/// `install_python_if_missing` is meaningful only for a PySCF install: it
/// permits the embedded script to use winget for a per-user Python 3.12 install
/// when no suitable Python is found. It is ignored for tblite and xTB.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PackageOperation {
    /// Install exactly one backend component into its fixed managed directory.
    Install {
        /// Component to install.
        component: ManagedComponent,
        /// Whether PySCF setup may install per-user Python 3.12 through winget.
        install_python_if_missing: bool,
    },
    /// Delete exactly the fixed managed directory for one component.
    Uninstall {
        /// Component whose managed directory is removed.
        component: ManagedComponent,
    },
    /// Delete the application's two known default persistence files and remove
    /// only empty application directories. Managed backend directories are not touched.
    CleanupApplicationData,
}

impl PackageOperation {
    /// Component affected by the operation, when it is component-specific.
    pub const fn component(self) -> Option<ManagedComponent> {
        match self {
            Self::Install { component, .. } | Self::Uninstall { component } => Some(component),
            Self::CleanupApplicationData => None,
        }
    }

    /// Short stable machine description for logs/UI state.
    pub const fn kind_name(self) -> &'static str {
        match self {
            Self::Install { .. } => "install",
            Self::Uninstall { .. } => "uninstall",
            Self::CleanupApplicationData => "cleanup-application-data",
        }
    }
}

/// Terminal outcome of one asynchronous package-management operation.
///
/// For PowerShell installs, `stdout`, `stderr` and `exit_status` are the
/// captured process streams/status. Rust-side uninstall and cleanup operations
/// use `stdout` for an operation log and have no process exit status. Exactly
/// one outcome is produced by one [`PackageOperationHandle`].
#[derive(Clone, Debug)]
pub struct PackageOperationOutcome {
    operation: PackageOperation,
    success: bool,
    message: String,
    stdout: String,
    stderr: String,
    exit_status: Option<i32>,
    elapsed: Duration,
}

impl PackageOperationOutcome {
    /// Operation that produced this outcome.
    pub const fn operation(&self) -> PackageOperation {
        self.operation
    }

    /// Whether the operation completed successfully.
    pub const fn success(&self) -> bool {
        self.success
    }

    /// Short honest terminal summary. Captured output carries details.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Captured standard output or Rust-side operation log.
    pub fn stdout(&self) -> &str {
        &self.stdout
    }

    /// Captured standard error or Rust-side error details.
    pub fn stderr(&self) -> &str {
        &self.stderr
    }

    /// PowerShell process exit code when a process ran. `None` means either no
    /// process was needed or the OS did not report a numeric exit code.
    pub const fn exit_status(&self) -> Option<i32> {
        self.exit_status
    }

    /// Wall-clock operation duration observed by the worker.
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }
}

fn outcome(
    operation: PackageOperation,
    success: bool,
    message: impl Into<String>,
    stdout: impl Into<String>,
    stderr: impl Into<String>,
    exit_status: Option<i32>,
    started: Instant,
) -> PackageOperationOutcome {
    PackageOperationOutcome {
        operation,
        success,
        message: message.into(),
        stdout: stdout.into(),
        stderr: stderr.into(),
        exit_status,
        elapsed: started.elapsed(),
    }
}

fn simple_failure(
    operation: PackageOperation,
    message: impl Into<String>,
    started: Instant,
) -> PackageOperationOutcome {
    let message = message.into();
    outcome(
        operation,
        false,
        message.clone(),
        "",
        message,
        None,
        started,
    )
}

struct OperationReceiverState {
    receiver: mpsc::Receiver<PackageOperationOutcome>,
    terminal_consumed: bool,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Non-blocking handle for one in-flight package-management operation.
///
/// The operation runs on one detached worker thread and reports exactly one
/// terminal outcome through an `mpsc` channel, modeled on the backend probe
/// pattern. Unlike backend probes there is deliberately no watchdog deadline:
/// archive downloads, winget and pip have no honest fixed upper bound, and a
/// detached PowerShell process cannot be force-cancelled by dropping this
/// handle. Dropping the handle therefore does not stop the worker; it only
/// discards the eventual outcome.
#[derive(Resource)]
pub struct PackageOperationHandle {
    operation: PackageOperation,
    receiver: Mutex<OperationReceiverState>,
}

impl PackageOperationHandle {
    /// Starts one package-management operation on a worker thread.
    ///
    /// This call itself performs no installation or deletion. If the OS thread
    /// cannot be spawned, the spawn failure is reported through the same
    /// single-outcome channel.
    pub fn start(operation: PackageOperation) -> Self {
        let started = Instant::now();
        let (sender, receiver) = mpsc::channel();
        let worker_sender = sender.clone();
        let thread_name = format!("backend-package-{}", operation.kind_name());
        let spawn_result = thread::Builder::new()
            .name(thread_name)
            .spawn(move || run_package_operation_worker(operation, worker_sender, started));

        if let Err(error) = spawn_result {
            let _ = sender.send(simple_failure(
                operation,
                format!("could not spawn the package-management worker thread: {error}"),
                started,
            ));
        }

        Self {
            operation,
            receiver: Mutex::new(OperationReceiverState {
                receiver,
                terminal_consumed: false,
            }),
        }
    }

    /// Operation associated with this worker.
    pub const fn operation(&self) -> PackageOperation {
        self.operation
    }

    /// Polls the terminal outcome without blocking.
    ///
    /// At most one outcome is ever returned. Worker disconnection before that
    /// outcome is an explicitly labelled supervision failure. There is no
    /// timeout and no cancellation mechanism; callers that need responsiveness
    /// should keep polling rather than blocking the UI thread.
    pub fn poll(&self) -> Option<PackageOperationOutcome> {
        let mut state = lock_unpoisoned(&self.receiver);
        if state.terminal_consumed {
            return None;
        }
        match state.receiver.try_recv() {
            Ok(outcome) => {
                state.terminal_consumed = true;
                Some(outcome)
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                state.terminal_consumed = true;
                let message = format!(
                    "package-management worker for `{}` disconnected before producing its terminal outcome",
                    self.operation.kind_name()
                );
                Some(outcome(
                    self.operation,
                    false,
                    message.clone(),
                    "",
                    message,
                    None,
                    Instant::now(),
                ))
            }
        }
    }

    /// Starts an install operation for exactly one component.
    pub fn start_install(component: ManagedComponent, install_python_if_missing: bool) -> Self {
        Self::start(PackageOperation::Install {
            component,
            install_python_if_missing,
        })
    }

    /// Starts removal of exactly one fixed managed component directory.
    pub fn start_uninstall(component: ManagedComponent) -> Self {
        Self::start(PackageOperation::Uninstall { component })
    }

    /// Starts conservative cleanup of the known default application-data files.
    pub fn start_application_data_cleanup() -> Self {
        Self::start(PackageOperation::CleanupApplicationData)
    }
}

impl fmt::Debug for PackageOperationHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackageOperationHandle")
            .field("operation", &self.operation)
            .finish_non_exhaustive()
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send + 'static)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

fn run_package_operation_worker(
    operation: PackageOperation,
    sender: mpsc::Sender<PackageOperationOutcome>,
    started: Instant,
) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        perform_package_operation(operation, started)
    }))
    .unwrap_or_else(|payload| {
        simple_failure(
            operation,
            format!(
                "package-management worker panicked before completing: {}",
                panic_payload_message(payload.as_ref())
            ),
            started,
        )
    });
    // A send failure means the handle was dropped; discarding the outcome is
    // then correct and must not panic or terminate the operation.
    let _ = sender.send(result);
}

fn unsupported_failure(operation: PackageOperation, started: Instant) -> PackageOperationOutcome {
    simple_failure(
        operation,
        "managed backend package operations support Windows x86-64 only",
        started,
    )
}

fn perform_package_operation(
    operation: PackageOperation,
    started: Instant,
) -> PackageOperationOutcome {
    if !package_management_platform_supported() {
        return unsupported_failure(operation, started);
    }
    match operation {
        PackageOperation::Install {
            component,
            install_python_if_missing,
        } => perform_install(component, install_python_if_missing, operation, started),
        PackageOperation::Uninstall { component } => {
            perform_uninstall(component, operation, started)
        }
        PackageOperation::CleanupApplicationData => {
            perform_application_data_cleanup(operation, started)
        }
    }
}

fn write_embedded_setup_script() -> Result<tempfile::TempPath, String> {
    let mut file = tempfile::Builder::new()
        .prefix("interactive-qc-package-setup-")
        .suffix(".ps1")
        .tempfile()
        .map_err(|error| format!("could not create a unique temporary PowerShell file: {error}"))?;
    file.write_all(PACKAGE_SETUP_PS1.as_bytes())
        .and_then(|()| file.flush())
        .map_err(|error| format!("could not write the embedded PowerShell installer: {error}"))?;
    Ok(file.into_temp_path())
}

fn perform_install(
    component: ManagedComponent,
    install_python_if_missing: bool,
    operation: PackageOperation,
    started: Instant,
) -> PackageOperationOutcome {
    let Some(root) = managed_root() else {
        return simple_failure(
            operation,
            "could not determine the per-user managed backend root",
            started,
        );
    };
    let script = match write_embedded_setup_script() {
        Ok(script) => script,
        Err(error) => return simple_failure(operation, error, started),
    };

    let Some(system_root) = env::var_os("SystemRoot")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    else {
        return simple_failure(
            operation,
            "Windows system directory is unavailable",
            started,
        );
    };
    let mut command =
        Command::new(system_root.join(r"System32\WindowsPowerShell\v1.0\powershell.exe"));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    command
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script)
        .arg("-Component")
        .arg(component.as_str())
        .arg("-ManagedRoot")
        .arg(&root);
    if install_python_if_missing {
        command.arg("-InstallPythonIfMissing");
    }

    match command.output() {
        Ok(process_output) => {
            let stdout = String::from_utf8_lossy(&process_output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&process_output.stderr).into_owned();
            let status_code = process_output.status.code();
            let success = process_output.status.success();
            let message = if success {
                format!(
                    "{} {} managed installation completed successfully",
                    component.display_name(),
                    component.pinned_version()
                )
            } else {
                format!(
                    "{} {} managed installation failed{}; inspect captured stdout/stderr",
                    component.display_name(),
                    component.pinned_version(),
                    status_code
                        .map(|code| format!(" with PowerShell exit code {code}"))
                        .unwrap_or_else(|| " without a numeric process exit code".to_owned())
                )
            };
            outcome(
                operation,
                success,
                message,
                stdout,
                stderr,
                status_code,
                started,
            )
        }
        Err(error) => outcome(
            operation,
            false,
            format!("could not start powershell.exe for managed installation: {error}"),
            "",
            format!("could not start powershell.exe: {error}"),
            None,
            started,
        ),
    }
}

fn is_fixed_managed_root(root: &Path) -> bool {
    root.is_absolute()
        && root.file_name() == Some(OsStr::new(MANAGED_BACKENDS_DIRECTORY))
        && root.parent().and_then(Path::file_name)
            == Some(OsStr::new(MANAGED_APPLICATION_DIRECTORY))
}

fn refuse_redirected_path(path: &Path) -> Result<(), String> {
    for ancestor in path.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(metadata) => {
                #[cfg(windows)]
                let redirected = {
                    use std::os::windows::fs::MetadataExt;
                    metadata.file_attributes() & 0x400 != 0
                };
                #[cfg(not(windows))]
                let redirected = metadata.file_type().is_symlink();
                if redirected {
                    return Err(format!(
                        "Refusing to modify redirected path {}",
                        ancestor.display()
                    ));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            Err(error) => return Err(format!("Could not inspect {}: {error}", ancestor.display())),
        }
    }
    Ok(())
}

fn validate_uninstall_target(root: &Path, component: ManagedComponent) -> Result<PathBuf, String> {
    if !is_fixed_managed_root(root) {
        return Err(format!(
            "refusing managed uninstall because `{}` is not the exact absolute `<local-data>/interactive-qc/backends` root",
            root.display()
        ));
    }
    let target = managed_component_layout(root, component)
        .directory()
        .to_path_buf();
    if target.parent() != Some(root)
        || target.file_name() != Some(OsStr::new(component.directory_name()))
    {
        return Err(format!(
            "refusing managed uninstall because `{}` is not the exact fixed {} directory below `{}`",
            target.display(),
            component.directory_name(),
            root.display()
        ));
    }
    Ok(target)
}

fn remove_managed_component_dir(
    root: &Path,
    component: ManagedComponent,
) -> Result<String, String> {
    let target = validate_uninstall_target(root, component)?;
    refuse_redirected_path(&target)?;
    // The installer opens this same file exclusively until its cleanup finishes.
    #[cfg(windows)]
    let _lock = if root.is_dir() {
        use std::os::windows::fs::OpenOptionsExt;
        let lock = root.join(".package-operation.lock");
        refuse_redirected_path(&lock)?;
        Some(
            fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(0)
                .open(lock)
                .map_err(|e| format!("Could not reserve the managed backend directory: {e}"))?,
        )
    } else {
        None
    };
    let metadata = match fs::symlink_metadata(&target) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(format!(
                "{} managed directory `{}` is already absent",
                component.display_name(),
                target.display()
            ));
        }
        Err(error) => {
            return Err(format!(
                "could not inspect managed directory `{}`: {error}",
                target.display()
            ));
        }
    };
    if metadata.file_type().is_symlink() {
        return Err(format!(
            "refusing managed uninstall because `{}` is a symlink/reparse point rather than the fixed managed directory itself",
            target.display()
        ));
    }
    if !metadata.is_dir() {
        return Err(format!(
            "refusing managed uninstall because `{}` exists but is not a directory",
            target.display()
        ));
    }

    let canonical_root = fs::canonicalize(root).map_err(|error| {
        format!(
            "could not canonicalize managed backend root `{}`: {error}",
            root.display()
        )
    })?;
    let canonical_target = fs::canonicalize(&target).map_err(|error| {
        format!(
            "could not canonicalize managed directory `{}`: {error}",
            target.display()
        )
    })?;
    if canonical_target.parent() != Some(canonical_root.as_path()) {
        return Err(format!(
            "refusing managed uninstall because canonical path `{}` is not a direct child of canonical managed root `{}`",
            canonical_target.display(),
            canonical_root.display()
        ));
    }

    // Re-check the directory itself immediately before deletion. This does not
    // eliminate every filesystem race on a multi-user machine, but together
    // with the exact lexical and canonical parent checks it prevents the
    // ordinary symlink/junction and wrong-path failure modes without relying on
    // external installs being absent.
    let final_metadata = fs::symlink_metadata(&target).map_err(|error| {
        format!(
            "could not re-inspect managed directory `{}` before deletion: {error}",
            target.display()
        )
    })?;
    if final_metadata.file_type().is_symlink() || !final_metadata.is_dir() {
        return Err(format!(
            "refusing managed uninstall because `{}` changed type before deletion",
            target.display()
        ));
    }
    fs::remove_dir_all(&target).map_err(|error| {
        format!(
            "could not delete managed directory `{}`: {error}",
            target.display()
        )
    })?;
    Ok(format!(
        "deleted {} managed directory `{}`",
        component.display_name(),
        target.display()
    ))
}

fn perform_uninstall(
    component: ManagedComponent,
    operation: PackageOperation,
    started: Instant,
) -> PackageOperationOutcome {
    let Some(root) = managed_root() else {
        return simple_failure(
            operation,
            "could not determine the per-user managed backend root",
            started,
        );
    };
    match remove_managed_component_dir(&root, component) {
        Ok(message) => outcome(
            operation,
            true,
            message.clone(),
            format!("{message}\n"),
            "",
            None,
            started,
        ),
        Err(message) => outcome(
            operation,
            false,
            message.clone(),
            "",
            format!("{message}\n"),
            None,
            started,
        ),
    }
}

/// Known default application-data file locations used by the app shell.
///
/// These are the two files actually written by current persistence integration:
/// the default scene file in `ProjectDirs::data_dir` and the preferences file in
/// `ProjectDirs::config_dir`. User-selected custom paths outside these exact
/// locations are intentionally unknown to and untouched by the cleanup operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ApplicationDataLocations {
    config_dir: PathBuf,
    data_dir: PathBuf,
    scene_file: PathBuf,
    preferences_file: PathBuf,
}

impl ApplicationDataLocations {
    /// Configuration directory containing the default preferences file.
    pub fn config_dir(&self) -> &Path {
        &self.config_dir
    }

    /// Data directory containing the default scene file.
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Default scene file path.
    pub fn scene_file(&self) -> &Path {
        &self.scene_file
    }

    /// Default preferences file path.
    pub fn preferences_file(&self) -> &Path {
        &self.preferences_file
    }
}

/// Constructs application-data locations from explicit directories.
///
/// This pure helper mirrors the filenames hard-coded by the current app shell:
/// `scene.interactive-qc.json` in the data directory and
/// `preferences.interactive-qc.json` in the configuration directory.
pub fn application_data_locations_from_dirs(
    config_dir: &Path,
    data_dir: &Path,
) -> ApplicationDataLocations {
    ApplicationDataLocations {
        config_dir: config_dir.to_path_buf(),
        data_dir: data_dir.to_path_buf(),
        scene_file: data_dir.join("scene.interactive-qc.json"),
        preferences_file: config_dir.join("preferences.interactive-qc.json"),
    }
}

/// Returns the current user's default application-data locations when the
/// platform project directories are available.
pub fn application_data_locations() -> Option<ApplicationDataLocations> {
    ProjectDirs::from("dev", "interactive-qc", "interactive-qc")
        .map(|dirs| application_data_locations_from_dirs(dirs.config_dir(), dirs.data_dir()))
}

fn remove_exact_application_file(
    label: &str,
    path: &Path,
    stdout_lines: &mut Vec<String>,
    stderr_lines: &mut Vec<String>,
) {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.is_dir() {
                stderr_lines.push(format!(
                    "{label} path `{}` is unexpectedly a directory; it was preserved rather than recursively deleted",
                    path.display()
                ));
            } else if let Err(error) = fs::remove_file(path) {
                stderr_lines.push(format!(
                    "could not delete {label} `{}`: {error}",
                    path.display()
                ));
            } else {
                stdout_lines.push(format!("deleted {label} `{}`", path.display()));
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            stdout_lines.push(format!("{label} `{}` is already absent", path.display()));
        }
        Err(error) => {
            stderr_lines.push(format!(
                "could not inspect {label} `{}`: {error}",
                path.display()
            ));
        }
    }
}

fn remove_empty_directory_best_effort(path: &Path, stdout_lines: &mut Vec<String>) {
    match fs::remove_dir(path) {
        Ok(()) => stdout_lines.push(format!(
            "removed empty application-data directory `{}`",
            path.display()
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(_) => stdout_lines.push(format!(
            "preserved application-data directory `{}` because it is not empty or could not be removed as an empty directory",
            path.display()
        )),
    }
}

fn cleanup_application_data_at(locations: &ApplicationDataLocations) -> (Vec<String>, Vec<String>) {
    let mut stdout_lines = Vec::new();
    let mut stderr_lines = Vec::new();
    for path in [locations.scene_file(), locations.preferences_file()] {
        if let Err(error) = refuse_redirected_path(path) {
            return (stdout_lines, vec![error]);
        }
    }
    remove_exact_application_file(
        "default scene file",
        locations.scene_file(),
        &mut stdout_lines,
        &mut stderr_lines,
    );
    remove_exact_application_file(
        "default preferences file",
        locations.preferences_file(),
        &mut stdout_lines,
        &mut stderr_lines,
    );

    // Only empty directories are removed. A directory containing custom scenes,
    // foreign files, crash leftovers or anything else is preserved. No backend
    // path is in this list: managed backends live below the separate local
    // interactive-qc/backends root, not these roaming ProjectDirs locations.
    remove_empty_directory_best_effort(locations.config_dir(), &mut stdout_lines);
    remove_empty_directory_best_effort(locations.data_dir(), &mut stdout_lines);
    if locations.config_dir().parent() == locations.data_dir().parent()
        && let Some(project_root) = locations.config_dir().parent()
    {
        remove_empty_directory_best_effort(project_root, &mut stdout_lines);
    }
    (stdout_lines, stderr_lines)
}

fn perform_application_data_cleanup(
    operation: PackageOperation,
    started: Instant,
) -> PackageOperationOutcome {
    let Some(locations) = application_data_locations() else {
        return simple_failure(
            operation,
            "could not determine the application project directories",
            started,
        );
    };
    let (stdout_lines, stderr_lines) = cleanup_application_data_at(&locations);
    let stdout = stdout_lines.join("\n") + "\n";
    let stderr = stderr_lines.join("\n") + if stderr_lines.is_empty() { "" } else { "\n" };
    let success = stderr_lines.is_empty();
    let message = if success {
        "application-data cleanup completed; managed backend installations were not touched"
            .to_owned()
    } else {
        "application-data cleanup was incomplete; conservative path checks preserved at least one path"
            .to_owned()
    };
    outcome(operation, success, message, stdout, stderr, None, started)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_environment(local_app_data: &Path) -> DetectionEnvironment {
        DetectionEnvironment {
            platform_supported: true,
            local_app_data: Some(local_app_data.to_path_buf()),
            path: None,
            tblite_dir: None,
            pyscf_python: None,
            xtb_exe: None,
        }
    }

    fn create_file(path: &Path) {
        fs::create_dir_all(path.parent().expect("test path has a parent")).expect("create parent");
        fs::write(path, b"test").expect("create test file");
    }

    #[test]
    fn launcher_pointer_recognizes_existing_install_and_rejects_outside_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = managed_root_from_local_app_data(dir.path());
        let python =
            root.join("pyscf-2.15.1-0123456789abcdef0123456789abcdef/venv/Scripts/python.exe");
        create_file(&python);
        let pointer = root.join("pyscf.txt");
        fs::write(&pointer, format!("\u{feff}{}\r\n", python.display())).unwrap();
        assert_eq!(
            launcher_install(&root, ManagedComponent::Pyscf),
            Some(python)
        );
        let external = dir.path().join("private/python.exe");
        create_file(&external);
        fs::write(pointer, external.to_str().unwrap()).unwrap();
        assert_eq!(launcher_install(&root, ManagedComponent::Pyscf), None);
    }

    #[test]
    fn fixed_layouts_match_rust_discovery_contract() {
        let root = Path::new("local").join("interactive-qc").join("backends");

        let tblite = managed_component_layout(&root, ManagedComponent::Tblite);
        assert_eq!(tblite.directory(), root.join("tblite-0.8.0").as_path());
        assert_eq!(
            tblite.marker_paths(),
            &[root
                .join("tblite-0.8.0")
                .join("windows-x86_64")
                .join("lib")
                .join("libtblite-0.dll")]
        );

        let pyscf = managed_component_layout(&root, ManagedComponent::Pyscf);
        assert_eq!(
            pyscf.marker_paths(),
            &[root.join("pyscf-2.15.1").join("Scripts").join("python.exe")]
        );

        let xtb = managed_component_layout(&root, ManagedComponent::Xtb);
        assert_eq!(
            xtb.marker_paths(),
            &[
                root.join("xtb-6.8.0").join("bin").join("xtb.exe"),
                root.join("xtb-6.8.0")
                    .join("stage")
                    .join("bin")
                    .join("xtb.exe"),
            ]
        );
    }

    #[test]
    fn status_summary_is_platform_then_managed_then_external() {
        assert_eq!(
            summarize_status(false, true, true),
            ComponentInstallStatus::UnsupportedPlatform
        );
        assert_eq!(
            summarize_status(true, true, true),
            ComponentInstallStatus::ManagedInstallPresent
        );
        assert_eq!(
            summarize_status(true, false, true),
            ComponentInstallStatus::ExternallyConfigured
        );
        assert_eq!(
            summarize_status(true, false, false),
            ComponentInstallStatus::Missing
        );
    }

    #[test]
    fn managed_tblite_marker_is_detected_without_external_configuration() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = managed_root_from_local_app_data(temp.path());
        let layout = managed_component_layout(&root, ManagedComponent::Tblite);
        create_file(&layout.marker_paths()[0]);

        let detection = detect_component_with_environment(
            ManagedComponent::Tblite,
            &test_environment(temp.path()),
        );
        assert_eq!(
            detection.status(),
            ComponentInstallStatus::ManagedInstallPresent
        );
        assert_eq!(
            detection.managed_marker_present(),
            Some(layout.marker_paths()[0].as_path())
        );
        assert!(detection.external_configurations().is_empty());
        assert!(detection.notes().is_empty());
    }

    #[test]
    fn incomplete_managed_directory_is_not_reported_as_installed() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = managed_root_from_local_app_data(temp.path());
        let layout = managed_component_layout(&root, ManagedComponent::Xtb);
        fs::create_dir_all(layout.directory()).expect("create incomplete directory");

        let detection = detect_component_with_environment(
            ManagedComponent::Xtb,
            &test_environment(temp.path()),
        );
        assert_eq!(detection.status(), ComponentInstallStatus::Missing);
        assert!(detection.managed_directory_exists());
        assert!(detection.managed_marker_present().is_none());
        assert!(
            detection
                .notes()
                .iter()
                .any(|note| note.contains("incomplete"))
        );
    }

    #[test]
    fn xtb_environment_override_and_path_are_reported_as_external() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path_dir = temp.path().join("path-bin");
        let path_xtb = path_dir.join("xtb.exe");
        create_file(&path_xtb);
        let override_xtb = temp.path().join("missing-xtb.exe");

        let mut environment = test_environment(temp.path());
        environment.path = Some(env::join_paths([path_dir.as_path()]).expect("join PATH"));
        environment.xtb_exe = Some(override_xtb.as_os_str().to_os_string());
        let detection = detect_component_with_environment(ManagedComponent::Xtb, &environment);

        assert_eq!(
            detection.status(),
            ComponentInstallStatus::ExternallyConfigured
        );
        assert_eq!(detection.external_configurations().len(), 2);
        assert_eq!(
            detection.external_configurations()[0].source(),
            ExternalConfigurationSource::EnvironmentVariable(XTB_EXECUTABLE_ENV)
        );
        assert!(detection.external_configurations()[0].problem().is_some());
        assert_eq!(
            detection.external_configurations()[1].source(),
            ExternalConfigurationSource::Path
        );
        assert!(detection.external_configurations()[1].cheaply_usable());
    }

    #[test]
    fn pyscf_path_python_requires_exact_nearby_dist_info_evidence() {
        let temp = tempfile::tempdir().expect("tempdir");
        let python_root = temp.path().join("python-install");
        let python = python_root.join("python.exe");
        create_file(&python);
        let path_dir = temp.path().join("path-bin");
        fs::create_dir_all(&path_dir).expect("create PATH dir");
        fs::copy(&python, path_dir.join("python.exe")).expect("copy python fixture");

        let mut environment = test_environment(temp.path());
        environment.path = Some(env::join_paths([path_dir.as_path()]).expect("join PATH"));
        let missing_evidence =
            detect_component_with_environment(ManagedComponent::Pyscf, &environment);
        assert_eq!(missing_evidence.status(), ComponentInstallStatus::Missing);
        assert!(
            missing_evidence
                .notes()
                .iter()
                .any(|note| note.contains("no adjacent pyscf-2.15.1.dist-info"))
        );

        create_file(
            &path_dir
                .join("Lib")
                .join("site-packages")
                .join("pyscf-2.15.1.dist-info")
                .join("METADATA"),
        );
        let detected = detect_component_with_environment(ManagedComponent::Pyscf, &environment);
        assert_eq!(
            detected.status(),
            ComponentInstallStatus::ExternallyConfigured
        );
        assert_eq!(
            detected.external_configurations()[0].path(),
            path_dir.join("python.exe").as_path()
        );
    }

    #[test]
    fn bare_pyscf_override_is_resolved_through_path_for_detection() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path_dir = temp.path().join("python-bin");
        let python = path_dir.join("python.exe");
        create_file(&python);

        let mut environment = test_environment(temp.path());
        environment.path = Some(env::join_paths([path_dir.as_path()]).expect("join PATH"));
        environment.pyscf_python = Some(OsString::from("python"));
        let detection = detect_component_with_environment(ManagedComponent::Pyscf, &environment);

        assert_eq!(
            detection.status(),
            ComponentInstallStatus::ExternallyConfigured
        );
        let external = &detection.external_configurations()[0];
        assert!(external.cheaply_usable());
        assert_eq!(external.path(), python.as_path());
    }

    #[test]
    fn uninstall_deletes_only_the_exact_fixed_managed_directory() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.path().join("interactive-qc").join("backends");
        fs::create_dir_all(&root).expect("create root");
        let target = managed_component_layout(&root, ManagedComponent::Xtb)
            .directory()
            .to_path_buf();
        create_file(&target.join("stage").join("bin").join("xtb.exe"));
        let outside = root.join("external.txt");
        fs::write(&outside, b"external").expect("create outside file");

        let message = remove_managed_component_dir(&root, ManagedComponent::Xtb)
            .expect("uninstall should succeed");
        assert!(message.contains("deleted"));
        assert!(!target.exists());
        assert!(outside.is_file());
    }

    #[test]
    fn uninstall_refuses_a_file_at_the_fixed_component_path() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.path().join("interactive-qc").join("backends");
        let target = managed_component_layout(&root, ManagedComponent::Tblite)
            .directory()
            .to_path_buf();
        create_file(&target);

        let error = remove_managed_component_dir(&root, ManagedComponent::Tblite)
            .expect_err("a file must not be recursively deleted");
        assert!(error.contains("is not a directory"));
        assert!(target.is_file());
    }

    #[test]
    fn uninstall_refuses_a_non_fixed_root() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = temp.path().join("interactive-qc").join("not-backends");
        fs::create_dir_all(&root).expect("create root");
        let error = remove_managed_component_dir(&root, ManagedComponent::Pyscf)
            .expect_err("non-fixed root must be rejected");
        assert!(error.contains("exact absolute"));
    }

    #[test]
    fn application_data_cleanup_removes_default_files_and_preserves_backends() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = temp.path().join("project").join("config");
        let data = temp.path().join("project").join("data");
        let locations = application_data_locations_from_dirs(&config, &data);
        create_file(locations.preferences_file());
        create_file(locations.scene_file());
        let backend_root = managed_root_from_local_app_data(temp.path());
        let backend_file = backend_root.join("xtb-6.8.0").join("bin").join("xtb.exe");
        create_file(&backend_file);

        let (_stdout, stderr) = cleanup_application_data_at(&locations);
        assert!(stderr.is_empty(), "unexpected stderr: {stderr:?}");
        assert!(!locations.preferences_file().exists());
        assert!(!locations.scene_file().exists());
        assert!(backend_file.is_file());
    }

    #[test]
    fn application_data_cleanup_preserves_an_unexpected_directory_at_a_file_path() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = temp.path().join("project").join("config");
        let data = temp.path().join("project").join("data");
        let locations = application_data_locations_from_dirs(&config, &data);
        fs::create_dir_all(locations.preferences_file()).expect("create unexpected directory");

        let (_stdout, stderr) = cleanup_application_data_at(&locations);
        assert!(!stderr.is_empty());
        assert!(locations.preferences_file().is_dir());
    }

    #[test]
    fn embedded_powershell_contains_pinned_download_inputs() {
        assert!(PACKAGE_SETUP_PS1.contains("tblite-0.8.0-windows-x86_64.tar.gz"));
        assert!(
            PACKAGE_SETUP_PS1
                .contains("53bf159185800a9b2bdde80f27896d7e0507c01eec6cda489cdf016a35a310f7")
        );
        assert!(PACKAGE_SETUP_PS1.contains("xtb-6.8.0-windows-x86_64-openblas.zip"));
        assert!(
            PACKAGE_SETUP_PS1
                .contains("abd7f74d60908925a7e88a030f83d448253ff4e087451f9b13aeda755eb7b98d")
        );
        assert!(PACKAGE_SETUP_PS1.contains("pyscf==2.15.1"));
        assert!(!PACKAGE_SETUP_PS1.contains("Read-Host"));
    }
}
