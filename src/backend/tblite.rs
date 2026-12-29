//! In-process adapter for tblite 0.8.x through the `tblite` Rust bindings.
//!
//! This adapter is specifically for the native tblite 0.8.x library using its
//! GFN2-xTB implementation. It is not the native `xtb` executable, does not
//! invoke `xtb --tblite`, is not xtb-python, and must not be treated as
//! evidence about any other member of the xTB family. The Rust adapter is
//! compiled unconditionally, but tblite-rs still links to an externally
//! installed native library. Windows MSVC packages delay-load it on first use.
//!
//! The native library is a library dependency rather than a subprocess. The
//! tblite 0.8.0 C API provides no safe cancellation or deadline callback for a
//! single-point call already running inside native code. The adapter therefore
//! checks cancellation only at conservative Rust-side boundaries before and
//! after construction, the native single-point call, and output extraction.
//! It never claims that a native call can be interrupted.
//!
//! tblite-rs handles are deliberately neither `Send` nor `Sync` and all native
//! calls share one process-wide lock. This backend object stores no native
//! handles. It constructs the `Structure` and `Calculator` on the calling
//! worker thread for every calculation and drops them on that same thread.

use std::sync::atomic::{AtomicBool, Ordering};

use ::tblite::{ReferenceState, SolvationVersion};

use crate::backend::element_support::{
    TBLITE_F_IN_CORE_EXCLUSION_REASON, TBLITE_GFN2_MAX_ATOMIC_NUMBER,
    TBLITE_Z_RANGE_EXCLUSION_REASON, tblite_z_is_f_in_core_excluded,
};
use crate::backend::{
    BackendError, SinglePointRequest, validate_no_exactly_coincident_nuclei,
    validated_xtb_family_gfn2_solvation,
};
use crate::domain::ImplicitSolvationModel;

/// Method requested for every calculation performed by this adapter.
pub const TBLITE_METHOD_NAME: &str = "GFN2-xTB";

/// Exact tblite-rs crate version used by this adapter implementation.
pub const TBLITE_RS_BINDINGS_VERSION: &str = "0.2.0";

/// Exact native major.minor version accepted by tblite-rs 0.2.0.
pub const TBLITE_NATIVE_VERSION_REQUIREMENT: &str = "0.8.x";

/// tblite's documented SCC accuracy multiplier default. The adapter does not
/// override it; this is the effective native default, not a validation claim.
pub const TBLITE_DEFAULT_ACCURACY: f64 = 1.0;

/// tblite's documented maximum SCF iteration count. The adapter does not
/// override it; this is the effective native default, not a validation claim.
pub const TBLITE_DEFAULT_MAX_SCF_ITERATIONS: u32 = 250;

/// Nominal default electronic temperature in kelvin. tblite constructs its
/// default wavefunction temperature as 300 times its embedded Hartree/kelvin
/// constant; the adapter does not override it.
pub const TBLITE_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN: f64 = 300.0;

/// Windows runtime-library preparation for the delay-loaded tblite DLL.
///
/// This module performs no tblite FFI. Its checks are intentionally limited to
/// filesystem discovery and explicit DLL loading so a missing optional
/// runtime can be reported as [`BackendError::Unavailable`] before the first
/// delayed import would otherwise terminate the process with an unrecoverable
/// loader exception.
#[cfg(windows)]
mod windows_tblite_runtime {
    use std::env;
    use std::ffi::{OsStr, OsString};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    use super::BackendError;

    pub(super) const TBLITE_DIR_ENV: &str = "TBLITE_DIR";
    pub(super) const TBLITE_WINDOWS_DLL_NAME: &str = "libtblite-0.dll";
    const MANAGED_FIXED_INSTALL_ROOT: &str = "tblite-0.8.0";
    const LAUNCHER_GENERATED_INSTALL_PREFIX: &str = "tblite-0.8.0-";
    const WINDOWS_ARCHIVE_PREFIX_DIRECTORY: &str = "windows-x86_64";

    /// Trusted location selected before the first tblite FFI call.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) enum RuntimeSource {
        /// Nonempty `TBLITE_DIR`, which is authoritative and disables fallback.
        Override,
        /// The directory containing the running executable, which is already in
        /// the Windows DLL search order and needs no PATH mutation.
        ExecutableDirectory,
        /// A directory already present in the process PATH.
        Path,
        /// `<local app data>/interactive-qc/backends/tblite-0.8.0`.
        ManagedFixed,
        /// `<local app data>/interactive-qc/backends/tblite-0.8.0-<32 hex digits>`
        /// as created by the launcher-era PowerShell installer.
        ManagedLauncher,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(super) struct RuntimeCandidate {
        pub(super) dll_path: PathBuf,
        pub(super) source: RuntimeSource,
    }

    fn existing_candidate(dll_path: PathBuf, source: RuntimeSource) -> Option<RuntimeCandidate> {
        dll_path
            .is_file()
            .then_some(RuntimeCandidate { dll_path, source })
    }

    /// Runtime DLL locations accepted for an authoritative `TBLITE_DIR`
    /// installation prefix. The build-time tblite-sys contract uses the same
    /// Meson-prefix layout: `<prefix>/lib/libtblite-0.dll` on Windows.
    pub(super) fn override_dll_candidates(prefix: &Path) -> Vec<PathBuf> {
        vec![prefix.join("lib").join(TBLITE_WINDOWS_DLL_NAME)]
    }

    /// DLL candidates in exact PATH entry order. This only constructs paths;
    /// filesystem probing happens in the injectable discovery function.
    pub(super) fn path_dll_candidates(path_value: Option<&OsStr>) -> Vec<PathBuf> {
        path_value
            .map(|value| {
                env::split_paths(value)
                    .filter(|directory| directory.is_absolute())
                    .map(|directory| directory.join(TBLITE_WINDOWS_DLL_NAME))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn fixed_install_layout_candidates(install_root: &Path) -> Vec<PathBuf> {
        vec![
            install_root.join("lib").join(TBLITE_WINDOWS_DLL_NAME),
            install_root
                .join(WINDOWS_ARCHIVE_PREFIX_DIRECTORY)
                .join("lib")
                .join(TBLITE_WINDOWS_DLL_NAME),
        ]
    }

    fn launcher_install_layout_candidates(install_root: &Path) -> Vec<PathBuf> {
        vec![
            install_root
                .join(WINDOWS_ARCHIVE_PREFIX_DIRECTORY)
                .join("lib")
                .join(TBLITE_WINDOWS_DLL_NAME),
            install_root.join("lib").join(TBLITE_WINDOWS_DLL_NAME),
        ]
    }

    /// Recognizes the launcher's `NewGuid().ToString('N')` suffix. Restricting
    /// generated-directory recognition to that exact shape avoids treating an
    /// unrelated `tblite-0.8.0-*` file or user scratch directory as managed
    /// runtime evidence.
    pub(super) fn is_launcher_generated_install_dir_name(name: &OsStr) -> bool {
        let Some(text) = name.to_str() else {
            return false;
        };
        let Some(suffix) = text.strip_prefix(LAUNCHER_GENERATED_INSTALL_PREFIX) else {
            return false;
        };
        suffix.len() == 32 && suffix.bytes().all(|byte| byte.is_ascii_hexdigit())
    }

    /// Managed DLL candidates in deterministic trust order: the fixed
    /// documented root first, then launcher-generated GUID directories in
    /// sorted order. The fixed root is included even if directory enumeration
    /// fails, because its candidate paths are fully determined by the root.
    pub(super) fn managed_dll_candidates_from_dir_names(
        backends_root: &Path,
        directory_names: &[OsString],
    ) -> Vec<PathBuf> {
        let fixed_root = backends_root.join(MANAGED_FIXED_INSTALL_ROOT);
        let mut candidates = fixed_install_layout_candidates(&fixed_root);

        let mut generated_roots: Vec<PathBuf> = directory_names
            .iter()
            .filter(|name| is_launcher_generated_install_dir_name(name))
            .map(|name| backends_root.join(name))
            .collect();
        generated_roots.sort();
        generated_roots.dedup();
        for root in generated_roots {
            candidates.extend(launcher_install_layout_candidates(&root));
        }
        candidates
    }

    fn managed_directory_names(backends_root: &Path) -> Vec<OsString> {
        fs::read_dir(backends_root)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.file_name())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Discovery implementation with injectable environment values. It probes
    /// only file metadata and never calls tblite FFI, making precedence and
    /// failure behavior testable without a native runtime.
    pub(super) fn discover_runtime_from_values(
        tblite_dir: Option<&OsStr>,
        executable_dir: Option<&Path>,
        path_value: Option<&OsStr>,
        local_app_data: Option<&OsStr>,
    ) -> Result<RuntimeCandidate, BackendError> {
        if let Some(value) = tblite_dir
            && !value.is_empty()
        {
            let prefix = PathBuf::from(value);
            if !prefix.is_absolute() {
                return Err(BackendError::Unavailable(format!(
                    "{TBLITE_DIR_ENV} is set to the relative path `{}`; tblite-rs requires an absolute installation prefix. Because an explicit override is authoritative, the executable directory, PATH, and managed installation were not tried",
                    prefix.display()
                )));
            }
            let override_candidates = override_dll_candidates(&prefix);
            if let Some(candidate) = override_candidates
                .iter()
                .cloned()
                .find_map(|path| existing_candidate(path, RuntimeSource::Override))
            {
                return Ok(candidate);
            }
            return Err(BackendError::Unavailable(format!(
                "{TBLITE_DIR_ENV} is set to `{}`, but none of its accepted runtime DLL candidates [{}] is a regular file. Because an explicit override is authoritative, the executable directory, PATH, and managed installation were not tried",
                prefix.display(),
                override_candidates
                    .iter()
                    .map(|path| format!("`{}`", path.display()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }

        if let Some(directory) = executable_dir {
            let dll_path = directory.join(TBLITE_WINDOWS_DLL_NAME);
            if let Some(candidate) =
                existing_candidate(dll_path, RuntimeSource::ExecutableDirectory)
            {
                return Ok(candidate);
            }
        }

        let path_candidates = path_dll_candidates(path_value);
        if let Some(candidate) = path_candidates
            .iter()
            .cloned()
            .find_map(|path| existing_candidate(path, RuntimeSource::Path))
        {
            return Ok(candidate);
        }

        let managed_backends_root = local_app_data
            .filter(|value| Path::new(value).is_absolute())
            .map(|value| Path::new(value).join("interactive-qc").join("backends"));
        let managed_candidates = managed_backends_root
            .as_ref()
            .map(|root| managed_dll_candidates_from_dir_names(root, &managed_directory_names(root)))
            .unwrap_or_default();
        if let Some(candidate) = managed_candidates.iter().cloned().find_map(|path| {
            let source = if path
                .components()
                .any(|component| component.as_os_str() == MANAGED_FIXED_INSTALL_ROOT)
            {
                RuntimeSource::ManagedFixed
            } else {
                RuntimeSource::ManagedLauncher
            };
            existing_candidate(path, source)
        }) {
            return Ok(candidate);
        }

        let executable_description = executable_dir
            .map(|path| format!("`{}`", path.display()))
            .unwrap_or_else(|| "unavailable".to_owned());
        let managed_description = managed_backends_root
            .as_ref()
            .map(|path| format!("under `{}`", path.display()))
            .unwrap_or_else(|| "because %LOCALAPPDATA% is unset".to_owned());
        Err(BackendError::Unavailable(format!(
            "native tblite runtime `{TBLITE_WINDOWS_DLL_NAME}` was not found in the application executable directory {executable_description}, in {} PATH candidate location(s), or in the managed per-user installation {managed_description}. Set {TBLITE_DIR_ENV} to an absolute tblite 0.8.x installation prefix containing `lib\\{TBLITE_WINDOWS_DLL_NAME}`, or add that library directory to PATH before starting the application. No PySCF, native xtb, or other-backend substitute was attempted",
            path_candidates.len()
        )))
    }

    fn discover_process_runtime() -> Result<RuntimeCandidate, BackendError> {
        let executable_dir = env::current_exe()
            .ok()
            .and_then(|path| path.parent().map(Path::to_path_buf));
        discover_runtime_from_values(
            env::var_os(TBLITE_DIR_ENV).as_deref(),
            executable_dir.as_deref(),
            env::var_os("PATH").as_deref(),
            env::var_os("LOCALAPPDATA").as_deref(),
        )
    }

    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
    };

    fn load_runtime(path: &Path) -> Result<Library, BackendError> {
        let load_error = |detail: String| {
            BackendError::Unavailable(format!(
                "Could not load native tblite at `{}`: {detail}",
                path.display()
            ))
        };
        let path = fs::canonicalize(path).map_err(|error| load_error(error.to_string()))?;
        // The selected native backend is executable code. Resolve its dependencies
        // beside the DLL and in standard Windows locations. Keep its handle alive
        // so MSVC's delayed import resolves the same module by basename.
        let library = unsafe {
            Library::load_with_flags(
                &path,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        }
        .map_err(|error| load_error(error.to_string()))?;
        unsafe { library.get::<unsafe extern "C" fn() -> i32>(b"tblite_get_version") }
            .map_err(|error| load_error(error.to_string()))?;
        Ok(library)
    }

    pub(super) fn prepare_tblite_runtime() -> Result<(), BackendError> {
        static RUNTIME: OnceLock<Result<Library, BackendError>> = OnceLock::new();
        RUNTIME
            .get_or_init(|| load_runtime(&discover_process_runtime()?.dll_path))
            .as_ref()
            .map(|_| ())
            .map_err(Clone::clone)
    }
}

#[cfg(windows)]
fn prepare_native_runtime() -> Result<(), BackendError> {
    windows_tblite_runtime::prepare_tblite_runtime()
}

/// Non-Windows builds use the platform linker/loader contract directly and are
/// not optional-runtime delay-load targets in this implementation.
#[cfg(not(windows))]
fn prepare_native_runtime() -> Result<(), BackendError> {
    Ok(())
}

// tblite's GFN parameterization covers elements through radon, but this
// adapter further rejects Ce-Yb below: the f-in-core approximation makes the
// requested total physical spin multiplicity ambiguous for partially occupied
// implicit 4f shells. The table length is the shared max-Z constant, so the
// input-validation range rejection and per-element verdict query cannot drift
// apart: changing one side without the other is a compile error here.
const ELEMENT_SYMBOLS_Z1_TO_Z86: [&str; TBLITE_GFN2_MAX_ATOMIC_NUMBER as usize] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn",
];

/// Neutral-atom electron count in tblite 0.8.x's explicitly represented GFN2
/// valence space, indexed by Z-1. This is not the physical all-electron count.
/// The values are the sums of tblite 0.8.0's reference-occupation table in
/// `src/tblite/xtb/gfn2.f90`: transition-metal d occupations are explicit,
/// the d10 shells of Zn, Cd and Hg are in the effective core (valence count
/// 2), and the f-in-core lanthanide treatment assigns La-Lu three explicit
/// valence electrons. Independently duplicating this table here is deliberate:
/// the adapter validates the representation tblite actually receives rather
/// than relying on implementation-specific output text.
const GFN2_TBLITE08_VALENCE_ELECTRONS_Z1_TO_Z86: [u16; TBLITE_GFN2_MAX_ATOMIC_NUMBER as usize] = [
    1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3,
    4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8,
];

/// CODATA 2018 Bohr radius in angstrom used by tblite-rs 0.2.0. The inverse
/// is used for input conversion so coordinates crossing the native boundary
/// are in bohr exactly as tblite-rs documents.
const TBLITE_RS_ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

fn canonical_symbol(z: u16) -> Option<&'static str> {
    if z == 0 {
        None
    } else {
        ELEMENT_SYMBOLS_Z1_TO_Z86.get(usize::from(z - 1)).copied()
    }
}

fn gfn2_valence_electron_count(z: u16) -> Option<u16> {
    if z == 0 {
        None
    } else {
        GFN2_TBLITE08_VALENCE_ELECTRONS_Z1_TO_Z86
            .get(usize::from(z - 1))
            .copied()
    }
}

/// Exact validated implicit-solvent input passed across the tblite-rs API.
///
/// `reference` is deliberately `ReferenceState::Solvation` (the gsolv free
/// energy reference), matching the xtb/tblite CLI default rather than the
/// `Bar1Mol` or `Reference` alternatives. No dielectric-only
/// `Solvation::Dielectric` or Born-kernel override representation is used:
/// tblite-rs documents that `Solvation::Solvent` selects the native
/// parameter/database entry and the appropriate ALPB or GBSA kernel from the
/// explicit version below.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ValidatedTbliteSolvationInput {
    solvent_name: &'static str,
    version: SolvationVersion,
    reference: ReferenceState,
}

#[derive(Debug, PartialEq)]
pub(crate) struct ValidatedTbliteInput {
    atomic_numbers: Vec<i32>,
    positions_bohr: Vec<[f64; 3]>,
    unpaired_electrons: u32,
    physical_electron_count: u64,
    tblite_valence_electron_count: u64,
    solvation: Option<ValidatedTbliteSolvationInput>,
}

/// Validates the exact representation passed to tblite before constructing a
/// native object. This routine is compiled in all builds so the input-domain
/// rules remain testable without the native library.
pub(crate) fn validate_tblite_request(
    request: &SinglePointRequest,
) -> Result<ValidatedTbliteInput, BackendError> {
    if request.atoms().is_empty() {
        return Err(BackendError::UnsupportedScene(
            "tblite requires a non-empty molecular system".to_owned(),
        ));
    }
    validate_no_exactly_coincident_nuclei(request.atoms())?;
    let solvation = validated_xtb_family_gfn2_solvation(
        request.solvation_environment(),
        "native tblite 0.8.x through tblite-rs 0.2.0",
    )?
    .map(|solvation| ValidatedTbliteSolvationInput {
        solvent_name: solvation.solvent().identifier(),
        version: match solvation.model() {
            ImplicitSolvationModel::Alpb => SolvationVersion::AlpbGfn2,
            ImplicitSolvationModel::Gbsa => SolvationVersion::GbsaGfn2,
        },
        reference: ReferenceState::Solvation,
    });

    let mut nuclear_charge = 0_i128;
    let mut neutral_valence_electrons = 0_i128;
    let mut atomic_numbers = Vec::with_capacity(request.atoms().len());
    let mut positions_bohr = Vec::with_capacity(request.atoms().len());
    for (index, atom) in request.atoms().iter().enumerate() {
        let z = atom.atomic_number();
        let Some(canonical) = canonical_symbol(z) else {
            // Shared exact reason clause: `element_backend_verdict` exposes the
            // same static exclusion, and consistency tests require agreement.
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) has atomic number Z={z}; {TBLITE_Z_RANGE_EXCLUSION_REASON}",
                index + 1,
                atom.atom_id()
            )));
        };
        if atom.element_symbol() != canonical {
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) has element symbol `{}` but atomic number Z={z} (`{canonical}`); the nuclear identity passed to tblite would be ambiguous",
                index + 1,
                atom.atom_id(),
                atom.element_symbol()
            )));
        }
        if tblite_z_is_f_in_core_excluded(z) {
            // Shared exact reason clause and shared range predicate: this is
            // the same static exclusion `element_backend_verdict` reports.
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) is {canonical} (Z={z}); {TBLITE_F_IN_CORE_EXCLUSION_REASON}",
                index + 1,
                atom.atom_id()
            )));
        }
        let valence_count = gfn2_valence_electron_count(z).ok_or_else(|| {
            BackendError::Adapter(format!(
                "tblite element symbol table and GFN2 valence-electron table disagree at Z={z}"
            ))
        })?;
        atomic_numbers.push(i32::from(z));
        let position_bohr = atom
            .position_array_angstrom()
            .map(|component| component * TBLITE_RS_ANGSTROM_TO_BOHR);
        if position_bohr.iter().any(|component| !component.is_finite()) {
            return Err(BackendError::UnsupportedScene(format!(
                "atom {} ({}) coordinates are finite in angstroms but overflow when converted to tblite's bohr units",
                index + 1,
                atom.atom_id()
            )));
        }
        positions_bohr.push(position_bohr);
        nuclear_charge += i128::from(z);
        neutral_valence_electrons += i128::from(valence_count);
    }

    let physical_count_i128 = nuclear_charge - i128::from(request.total_charge_e());
    if physical_count_i128 <= 0 {
        return Err(BackendError::UnsupportedScene(format!(
            "total charge {} e together with nuclear charge {} gives {physical_count_i128} physical electrons; tblite requires at least one electron",
            request.total_charge_e(),
            nuclear_charge
        )));
    }
    let physical_electron_count = u64::try_from(physical_count_i128).map_err(|_| {
        BackendError::UnsupportedScene(format!(
            "physical electron count {physical_count_i128} is outside the adapter's representable range"
        ))
    })?;

    // tblite's structure charge is total molecular charge, but its internally
    // counted electrons are in the explicitly represented GFN2 valence space
    // (neutral water: 8 there versus 10 physically). Validate both spaces so
    // an impossible ionic state cannot be silently reinterpreted.
    let valence_count_i128 = neutral_valence_electrons - i128::from(request.total_charge_e());
    if valence_count_i128 <= 0 {
        return Err(BackendError::UnsupportedScene(format!(
            "total charge {} e leaves {valence_count_i128} electrons in tblite's explicit GFN2 valence space (neutral-atom count {}); this ionic state is outside the valence method",
            request.total_charge_e(),
            neutral_valence_electrons
        )));
    }
    let tblite_valence_electron_count = u64::try_from(valence_count_i128).map_err(|_| {
        BackendError::UnsupportedScene(format!(
            "tblite valence electron count {valence_count_i128} is outside the adapter's representable range"
        ))
    })?;

    let unpaired_electrons = request.multiplicity().checked_sub(1).ok_or_else(|| {
        BackendError::UnsupportedScene(
            "spin multiplicity must be at least 1; multiplicity 0 has no valid unpaired-electron count"
                .to_owned(),
        )
    })?;
    if unpaired_electrons > i32::MAX as u32 {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_electrons} unpaired electrons, outside tblite's native 32-bit integer input range",
            request.multiplicity()
        )));
    }

    // The domain-level spin state is expressed in physical electrons. Enforce
    // integer alpha/beta consistency there first rather than delegating this
    // interface contract to a library error.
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

    // tblite executes occupation logic in its explicit valence space. Its
    // library validation is deliberately not sufficient for this interface:
    // nonzero incompatible UHF is fatal, but UHF 0 with odd electron count is
    // silently automatic rather than the impossible closed-shell request the
    // caller wrote. Validate exact representability here and reject rather
    // than returning a changed electronic state.
    if unpaired_u64 > tblite_valence_electron_count {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_u64} unpaired electrons, exceeding tblite's explicit GFN2 valence-electron count {tblite_valence_electron_count}; tblite 0.8.x cannot represent that electronic state",
            request.multiplicity()
        )));
    }
    if tblite_valence_electron_count % 2 != unpaired_u64 % 2 {
        return Err(BackendError::UnsupportedScene(format!(
            "multiplicity {} implies {unpaired_u64} unpaired electrons, which is incompatible with tblite's explicit GFN2 valence-electron count {tblite_valence_electron_count}; tblite 0.8.x would change or reject the requested spin state rather than calculate it as written",
            request.multiplicity()
        )));
    }

    Ok(ValidatedTbliteInput {
        atomic_numbers,
        positions_bohr,
        unpaired_electrons,
        physical_electron_count,
        tblite_valence_electron_count,
        solvation,
    })
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), BackendError> {
    if cancel.load(Ordering::Relaxed) {
        Err(BackendError::Cancelled)
    } else {
        Ok(())
    }
}

mod implementation {
    use std::time::Instant;

    use ::tblite::{
        Calculator, Error as TbliteError, ErrorKind, Method, Solvation, Structure, Tensor,
    };

    use super::*;
    use crate::backend::{
        BackendDescriptor, BackendKind, BondOrderEvidence, QuantumBackend, SinglePointOutput,
    };

    /// In-process tblite backend. This object stores only Rust-owned adapter
    /// state (currently no mutable configuration) and therefore remains
    /// `Send + Sync`; every native handle is constructed and destroyed inside
    /// the calling worker thread as required by tblite-rs.
    #[derive(Debug, Default)]
    pub struct TbliteBackend {
        _private: (),
    }

    impl TbliteBackend {
        /// Constructs the adapter shell. Native loading/version compatibility
        /// is checked by `probe` or the first calculation, not silently here.
        pub const fn new() -> Self {
            Self { _private: () }
        }
    }

    fn native_version_string() -> Result<String, BackendError> {
        prepare_native_runtime()?;
        let (major, minor, patch) = ::tblite::version().map_err(|error| {
            BackendError::Unavailable(format!(
                "tblite-rs could not load or validate the native tblite library: {error}"
            ))
        })?;
        if major != 0 || minor != 8 {
            return Err(BackendError::Unavailable(format!(
                "native tblite version mismatch: tblite-rs 0.2.0 requires a 0.8.x library, found {major}.{minor}.{patch}"
            )));
        }
        Ok(format!("{major}.{minor}.{patch}"))
    }

    fn native_probe(version: &str) -> Result<(), BackendError> {
        prepare_native_runtime()?;
        // Constructing a minimal real GFN2 calculator exercises native library
        // loading, version validation, structure construction and method
        // parameter initialization without claiming a scientific calculation.
        // The deliberately atomic fixture is local to this thread and dropped
        // before probe return, respecting tblite-rs thread-affinity rules.
        let structure = Structure::builder(&[1], &[[0.0, 0.0, 0.0]])
            .unpaired_electrons(1)
            .build()
            .map_err(|error| {
                BackendError::Unavailable(format!(
                    "tblite {version} probe could not construct the minimal hydrogen structure: {error}"
                ))
            })?;
        let _calculator = Calculator::new(structure, Method::Gfn2).map_err(|error| {
            BackendError::Unavailable(format!(
                "tblite {version} probe could not construct a GFN2-xTB calculator: {error}"
            ))
        })?;
        Ok(())
    }

    fn implementation_provenance(version: &str) -> String {
        format!(
            "tblite {version} in-process native library through tblite-rs {TBLITE_RS_BINDINGS_VERSION}; GFN2-xTB implementation. This is not the native xtb executable, xtb --tblite, or xtb-python. Numerical controls left at tblite native defaults: accuracy multiplier {TBLITE_DEFAULT_ACCURACY}, at most {TBLITE_DEFAULT_MAX_SCF_ITERATIONS} SCF iterations, nominal electronic temperature {TBLITE_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN} K, SAD initial guess and Broyden mixing. Defaults are implementation provenance, not validated-accuracy claims."
        )
    }

    fn structure_input_error(error: &TbliteError) -> BackendError {
        match error.kind {
            ErrorKind::InvalidInput => BackendError::UnsupportedScene(format!(
                "tblite rejected the independently validated molecular input: {error}"
            )),
            ErrorKind::UnsupportedVersion => BackendError::Unavailable(format!(
                "tblite-rs rejected the loaded native library version while constructing input: {error}"
            )),
            _ => BackendError::BackendFailed(format!(
                "tblite could not construct the molecular input: {error}"
            )),
        }
    }

    fn calculator_input_error(error: &TbliteError) -> BackendError {
        match error.kind {
            ErrorKind::UnsupportedVersion => BackendError::Unavailable(format!(
                "tblite-rs rejected the loaded native library version while constructing the calculator: {error}"
            )),
            ErrorKind::InvalidInput => BackendError::UnsupportedScene(format!(
                "tblite rejected construction of the GFN2-xTB calculator for this input: {error}"
            )),
            _ => BackendError::BackendFailed(format!(
                "tblite could not construct the GFN2-xTB calculator: {error}"
            )),
        }
    }

    fn solvation_input_error(
        error: &TbliteError,
        input: ValidatedTbliteSolvationInput,
    ) -> BackendError {
        match error.kind {
            ErrorKind::UnsupportedVersion => BackendError::Unavailable(format!(
                "tblite-rs rejected the loaded native library version while attaching implicit solvation: {error}"
            )),
            ErrorKind::InvalidInput | ErrorKind::Native => BackendError::UnsupportedScene(format!(
                "tblite rejected independently validated implicit-solvation input `Solvation::Solvent {{ name: {:?}, version: {:?}, reference: {:?} }}`; exact native diagnostic: {error}. No gas-phase, substitute-solvent, reference-state, or dielectric-only fallback was used",
                input.solvent_name, input.version, input.reference
            )),
            _ => BackendError::BackendFailed(format!(
                "tblite could not attach implicit solvation to the GFN2-xTB calculator: {error}"
            )),
        }
    }

    fn singlepoint_error(error: &TbliteError) -> BackendError {
        let lower = error.message.to_ascii_lowercase();
        if lower.contains("not converged") || lower.contains("failed to converge") {
            BackendError::NonConverged(format!(
                "tblite GFN2-xTB SCF did not converge; exact native diagnostic: {error}"
            ))
        } else {
            BackendError::BackendFailed(format!(
                "tblite GFN2-xTB single point failed; exact native diagnostic: {error}"
            ))
        }
    }

    fn invalid_output(detail: impl Into<String>) -> BackendError {
        BackendError::InvalidOutput(detail.into())
    }

    fn extraction_error(label: &str, error: &TbliteError) -> BackendError {
        invalid_output(format!(
            "tblite returned a successful single point but `{label}` could not be extracted completely: {error}"
        ))
    }

    /// Copies the first bond-order tensor channel into the dense matrix
    /// contract. tblite's post-processing tensor has axes
    /// `[spin-or-total-channel, first atom, second atom]` in row-major order.
    /// For one channel it is the total Wiberg matrix. For two channels tblite
    /// 0.8.x transforms alpha/beta into total/spin-magnetization ordering, so
    /// channel zero is exactly the total matrix; channel one is never mixed in.
    fn dense_bond_orders_from_tensor(
        tensor: &Tensor,
        atom_count: usize,
    ) -> Result<Vec<Vec<f64>>, BackendError> {
        let shape = tensor.shape();
        let channel_count = match shape {
            [channels, first, second] if *first == atom_count && *second == atom_count => *channels,
            _ => {
                return Err(invalid_output(format!(
                    "tblite bond-order tensor shape {shape:?} is not [channels, {atom_count}, {atom_count}]"
                )));
            }
        };
        if !(channel_count == 1 || channel_count == 2) {
            return Err(invalid_output(format!(
                "tblite bond-order tensor has unsupported channel count {channel_count}; expected one total channel or total+spin channels"
            )));
        }
        let matrix_len = atom_count.checked_mul(atom_count).ok_or_else(|| {
            invalid_output("tblite bond-order matrix atom-count product overflows usize")
        })?;
        if tensor.as_slice().len() != matrix_len * channel_count {
            return Err(invalid_output(format!(
                "tblite bond-order tensor has {} values, inconsistent with shape {shape:?}",
                tensor.as_slice().len()
            )));
        }

        // Row-major channel stride is atom_count^2; the first channel occupies
        // the first matrix_len values. Rows remain input atom order. No
        // symmetrization or clamping is performed: exact output validation below
        // must detect any native asymmetry/non-finite value instead.
        let mut matrix = vec![vec![0.0; atom_count]; atom_count];
        for (first, row) in matrix.iter_mut().enumerate() {
            for (second, value) in row.iter_mut().enumerate() {
                *value = tensor.as_slice()[first * atom_count + second];
            }
        }
        Ok(matrix)
    }

    impl QuantumBackend for TbliteBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Tblite
        }

        fn probe(&self) -> Result<BackendDescriptor, BackendError> {
            prepare_native_runtime()?;
            let version = native_version_string()?;
            native_probe(&version)?;
            Ok(BackendDescriptor::new(
                BackendKind::Tblite,
                Some(version.clone()),
                TBLITE_METHOD_NAME,
                Some(implementation_provenance(&version)),
                None,
            ))
        }

        fn calculate_single_point(
            &self,
            request: &SinglePointRequest,
            cancel: &AtomicBool,
        ) -> Result<SinglePointOutput, BackendError> {
            check_cancel(cancel)?;
            let validated = validate_tblite_request(request)?;
            let version = native_version_string()?;

            let structure =
                Structure::builder(&validated.atomic_numbers, &validated.positions_bohr)
                    .charge(f64::from(request.total_charge_e()))
                    .unpaired_electrons(validated.unpaired_electrons as usize)
                    .build()
                    .map_err(|error| structure_input_error(&error))?;
            check_cancel(cancel)?;

            let mut calculator = Calculator::new(structure, Method::Gfn2)
                .map_err(|error| calculator_input_error(&error))?;
            if let Some(solvation) = validated.solvation {
                // tblite-rs names the native constructor `...alpb...` for
                // historical reasons, but `Solvation::Solvent` dispatches on
                // the explicit version. `AlpbGfn2` therefore requests ALPB and
                // `GbsaGfn2` requests GBSA; the solvent name is already the
                // canonical xTB parameter key validated in Rust.
                calculator
                    .add_solvation(Solvation::Solvent {
                        name: solvation.solvent_name.to_owned(),
                        version: solvation.version,
                        reference: solvation.reference,
                    })
                    .map_err(|error| solvation_input_error(&error, solvation))?;
            }
            // tblite 0.8.0 auto-adds bond-order post-processing when no
            // post-processing is configured. Requesting it explicitly makes
            // the adapter contract independent of that default convenience.
            calculator
                .add_post_processing("bond-orders")
                .map_err(|error| {
                    BackendError::BackendFailed(format!(
                        "tblite accepted GFN2-xTB construction but rejected its documented `bond-orders` post-processing: {error}"
                    ))
                })?;
            check_cancel(cancel)?;

            let start = Instant::now();
            let result = calculator
                .singlepoint()
                .map_err(|error| singlepoint_error(&error))?;
            check_cancel(cancel)?;
            let elapsed_seconds = start.elapsed().as_secs_f64();

            let energy_hartree = result
                .energy()
                .map_err(|error| extraction_error("energy", &error))?;
            let gradient_hartree_per_bohr = result
                .gradient()
                .map_err(|error| extraction_error("gradient", &error))?;
            let bond_order_tensor = result
                .bond_orders()
                .map_err(|error| extraction_error("bond-orders", &error))?;
            let bond_order_matrix =
                dense_bond_orders_from_tensor(&bond_order_tensor, request.atoms().len())?;
            // Charges are not part of the interactive-qc typed output contract, but
            // extracting them verifies that the native result object is a
            // complete single-point record rather than silently omitting the
            // documented property most closely tied to charge bookkeeping.
            let _charges = result
                .charges()
                .map_err(|error| extraction_error("Mulliken charges", &error))?;
            check_cancel(cancel)?;

            let bond_shape = bond_order_tensor.shape().to_vec();
            let mut diagnostics = vec![
                format!(
                    "tblite GFN2-xTB in-process single point completed in {elapsed_seconds:.3} s wall time; successful native return after a maximum of {TBLITE_DEFAULT_MAX_SCF_ITERATIONS} SCF iterations means convergence under tblite's native defaults (accuracy multiplier {TBLITE_DEFAULT_ACCURACY}, nominal electronic temperature {TBLITE_DEFAULT_ELECTRONIC_TEMPERATURE_KELVIN} K)"
                ),
                format!(
                    "input charge/spin: total charge {} e, multiplicity {}, {} unpaired electrons; physical electron count {}, tblite explicit GFN2 valence-electron count {}",
                    request.total_charge_e(),
                    request.multiplicity(),
                    validated.unpaired_electrons,
                    validated.physical_electron_count,
                    validated.tblite_valence_electron_count
                ),
                format!(
                    "bond orders: dense Wiberg matrix copied from tblite `bond-orders` tensor shape {bond_shape:?}; channel 0 is the total channel in tblite 0.8.x total/spin ordering, exact input atom order, with no symmetrization or clamping"
                ),
                if validated.unpaired_electrons == 0 {
                    "spin treatment: closed-shell restricted GFN2 occupations (one SCF spin channel); tblite's Wiberg post-processing may internally use alpha/beta channels but reports channel 0 as the total matrix".to_owned()
                } else {
                    "spin treatment: restricted open-shell GFN2 occupations with one SCF spin channel and no spin-polarization energy correction configured; this is not an unrestricted two-spin-channel SCF. tblite's Wiberg post-processing internally uses alpha/beta channels but reports channel 0 as the total matrix".to_owned()
                },
                "cancellation/timeout: the in-process tblite 0.8.x API has no safe cancellation or deadline callback; cancellation is checked before/after construction, the native single point, and extraction, but cannot interrupt native execution, and no artificial timeout is claimed".to_owned(),
                implementation_provenance(&version),
            ];
            if let Some(solvation) = validated.solvation {
                diagnostics.push(format!(
                    "solvation input: canonical solvent `{}` passed as tblite `Solvation::Solvent` with version {:?} and reference {:?} (the gsolv reference state matching the xtb/tblite CLI default); no Born-kernel, reference-state, dielectric-only, gas-phase, or substitute-solvent fallback was used",
                    solvation.solvent_name, solvation.version, solvation.reference
                ));
            }
            let output = SinglePointOutput::new(
                energy_hartree,
                gradient_hartree_per_bohr,
                Some(BondOrderEvidence::DenseMatrix(bond_order_matrix)),
                true,
                Some(version.clone()),
                TBLITE_METHOD_NAME,
                Some(implementation_provenance(&version)),
                diagnostics,
            );
            output.validate_for_atom_count(request.atoms().len())?;
            check_cancel(cancel)?;
            Ok(output)
        }
    }
}

pub use implementation::TbliteBackend;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendGeometryAtom;
    use crate::backend::{
        BackendKind, ElementBackendVerdict, QuantumBackend, element_backend_verdict,
    };
    use crate::domain::{AtomId, CanonicalSolvent, Position, SolvationEnvironment};

    fn atom(id: u64, z: u16, symbol: &str, x: f64, y: f64, zpos: f64) -> BackendGeometryAtom {
        BackendGeometryAtom::new(
            AtomId::new(id).unwrap(),
            z,
            symbol,
            Position::new(x, y, zpos).unwrap(),
        )
    }

    #[cfg(windows)]
    mod windows_runtime_discovery_tests {
        use std::env;
        use std::ffi::OsString;
        use std::fs;
        use std::path::{Path, PathBuf};

        use super::super::windows_tblite_runtime::{
            RuntimeSource, discover_runtime_from_values, managed_dll_candidates_from_dir_names,
            override_dll_candidates, path_dll_candidates,
        };
        use crate::backend::BackendError;

        const DLL: &str = "libtblite-0.dll";
        const GUID_A: &str = "tblite-0.8.0-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const GUID_B: &str = "tblite-0.8.0-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        fn write_dummy_dll(path: &Path) {
            fs::create_dir_all(path.parent().expect("test DLL path has a parent")).unwrap();
            fs::write(path, b"fixture only; never loaded").unwrap();
        }

        #[test]
        fn override_uses_only_the_meson_prefix_lib_layout() {
            assert_eq!(
                override_dll_candidates(Path::new(r"C:\tblite-prefix")),
                vec![Path::new(r"C:\tblite-prefix").join("lib").join(DLL)]
            );
        }

        #[test]
        fn path_candidates_preserve_exact_path_entry_order() {
            let first = PathBuf::from(r"C:\first");
            let second = PathBuf::from(r"D:\second");
            let path_value = env::join_paths([
                first.clone(),
                PathBuf::new(),
                PathBuf::from("relative"),
                second.clone(),
            ])
            .unwrap();
            assert_eq!(
                path_dll_candidates(Some(&path_value)),
                vec![first.join(DLL), second.join(DLL)]
            );
        }

        #[test]
        fn fixed_managed_root_precedes_sorted_launcher_guid_layouts() {
            let backends = Path::new(r"C:\users\example\AppData\Local\interactive-qc\backends");
            let names = vec![
                OsString::from("tblite-0.8.0-not-a-launcher-guid"),
                OsString::from(GUID_B),
                OsString::from(GUID_A),
                OsString::from("unrelated"),
            ];
            let candidates = managed_dll_candidates_from_dir_names(backends, &names);
            let fixed = backends.join("tblite-0.8.0");
            let guid_a = backends.join(GUID_A);
            let guid_b = backends.join(GUID_B);
            assert_eq!(
                candidates,
                vec![
                    fixed.join("lib").join(DLL),
                    fixed.join("windows-x86_64").join("lib").join(DLL),
                    guid_a.join("windows-x86_64").join("lib").join(DLL),
                    guid_a.join("lib").join(DLL),
                    guid_b.join("windows-x86_64").join("lib").join(DLL),
                    guid_b.join("lib").join(DLL),
                ]
            );
        }

        #[test]
        fn authoritative_override_wins_over_path_and_missing_override_disables_fallback() {
            let temp = tempfile::tempdir().unwrap();
            let override_prefix = temp.path().join("override-prefix");
            let override_dll = override_prefix.join("lib").join(DLL);
            let path_dir = temp.path().join("path-lib");
            let path_dll = path_dir.join(DLL);
            write_dummy_dll(&override_dll);
            write_dummy_dll(&path_dll);
            let path_value = env::join_paths([path_dir]).unwrap();

            let selected = discover_runtime_from_values(
                Some(override_prefix.as_os_str()),
                None,
                Some(&path_value),
                None,
            )
            .unwrap();
            assert_eq!(selected.source, RuntimeSource::Override);
            assert_eq!(selected.dll_path, override_dll);

            let missing_prefix = temp.path().join("missing-prefix");
            let error = discover_runtime_from_values(
                Some(missing_prefix.as_os_str()),
                None,
                Some(&path_value),
                None,
            )
            .unwrap_err();
            assert!(matches!(error, BackendError::Unavailable(_)));
            assert!(error.to_string().contains("authoritative"));
        }

        #[test]
        fn executable_directory_wins_over_path_when_no_override_is_set() {
            let temp = tempfile::tempdir().unwrap();
            let executable_dir = temp.path().join("app-dir");
            let executable_dll = executable_dir.join(DLL);
            let path_dir = temp.path().join("path-lib");
            write_dummy_dll(&executable_dll);
            write_dummy_dll(&path_dir.join(DLL));
            let path_value = env::join_paths([path_dir]).unwrap();

            let selected =
                discover_runtime_from_values(None, Some(&executable_dir), Some(&path_value), None)
                    .unwrap();
            assert_eq!(selected.source, RuntimeSource::ExecutableDirectory);
            assert_eq!(selected.dll_path, executable_dll);
        }

        #[test]
        fn launcher_guid_managed_install_is_discovered_below_local_app_data() {
            let temp = tempfile::tempdir().unwrap();
            let local_app_data = temp.path().join("local-app-data");
            let dll = local_app_data
                .join("interactive-qc")
                .join("backends")
                .join(GUID_A)
                .join("windows-x86_64")
                .join("lib")
                .join(DLL);
            write_dummy_dll(&dll);

            let selected =
                discover_runtime_from_values(None, None, None, Some(local_app_data.as_os_str()))
                    .unwrap();
            assert_eq!(selected.source, RuntimeSource::ManagedLauncher);
            assert_eq!(selected.dll_path, dll);
        }

        #[test]
        fn fixed_managed_install_is_preferred_over_launcher_guid_install() {
            let temp = tempfile::tempdir().unwrap();
            let local_app_data = temp.path().join("local-app-data");
            let backends = local_app_data.join("interactive-qc").join("backends");
            let fixed_dll = backends.join("tblite-0.8.0").join("lib").join(DLL);
            let launcher_dll = backends
                .join(GUID_B)
                .join("windows-x86_64")
                .join("lib")
                .join(DLL);
            write_dummy_dll(&fixed_dll);
            write_dummy_dll(&launcher_dll);

            let selected =
                discover_runtime_from_values(None, None, None, Some(local_app_data.as_os_str()))
                    .unwrap();
            assert_eq!(selected.source, RuntimeSource::ManagedFixed);
            assert_eq!(selected.dll_path, fixed_dll);
        }

        #[test]
        fn missing_runtime_is_an_honest_unavailable_error() {
            let error = discover_runtime_from_values(None, None, None, None).unwrap_err();
            assert!(matches!(error, BackendError::Unavailable(_)));
            let message = error.to_string();
            assert!(message.contains("libtblite-0.dll"));
            assert!(message.contains("TBLITE_DIR"));
            assert!(message.contains("No PySCF, native xtb, or other-backend substitute"));
        }
    }

    #[test]
    fn validation_rejects_empty_and_coincident_systems_before_native_construction() {
        let empty = SinglePointRequest::new(Vec::new(), 0, 1);
        assert!(matches!(
            validate_tblite_request(&empty),
            Err(BackendError::UnsupportedScene(_))
        ));

        let coincident = SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 0.0),
            ],
            0,
            1,
        );
        let error = validate_tblite_request(&coincident).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("exactly coincident nuclei"));
    }

    #[test]
    fn valid_hydrogen_input_uses_exact_charge_spin_and_bohr_representation() {
        let request =
            SinglePointRequest::new(vec![atom(1, 1, "H", 0.529177210903, 0.0, 0.0)], 0, 2);
        let validated = validate_tblite_request(&request).unwrap();
        assert_eq!(validated.atomic_numbers, vec![1]);
        assert!((validated.positions_bohr[0][0] - 1.0).abs() < 2.0e-14);
        assert_eq!(validated.unpaired_electrons, 1);
        assert_eq!(validated.physical_electron_count, 1);
        assert_eq!(validated.tblite_valence_electron_count, 1);
    }

    fn solvated_hydrogen_request(
        model: ImplicitSolvationModel,
        solvent: CanonicalSolvent,
    ) -> SinglePointRequest {
        SinglePointRequest::new_with_solvation(
            vec![atom(1, 1, "H", 0.0, 0.0, 0.0)],
            0,
            2,
            SolvationEnvironment::implicit(model, solvent),
        )
    }

    fn solvated_water_request(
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

    #[test]
    fn gas_phase_validation_has_no_solvation_container_and_exact_native_mapping_is_used() {
        let gas = SinglePointRequest::new(vec![atom(1, 1, "H", 0.0, 0.0, 0.0)], 0, 2);
        assert_eq!(validate_tblite_request(&gas).unwrap().solvation, None);

        let alpb = solvated_hydrogen_request(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
        let validated = validate_tblite_request(&alpb).unwrap();
        assert_eq!(
            validated.solvation,
            Some(ValidatedTbliteSolvationInput {
                solvent_name: "water",
                version: SolvationVersion::AlpbGfn2,
                reference: ReferenceState::Solvation,
            })
        );

        let gbsa = solvated_hydrogen_request(
            ImplicitSolvationModel::Gbsa,
            CanonicalSolvent::Dichloromethane,
        );
        let validated = validate_tblite_request(&gbsa).unwrap();
        assert_eq!(
            validated.solvation,
            Some(ValidatedTbliteSolvationInput {
                solvent_name: "ch2cl2",
                version: SolvationVersion::GbsaGfn2,
                reference: ReferenceState::Solvation,
            })
        );
    }

    #[test]
    fn validation_enforces_closed_alpb_and_gbsa_solvent_matrices_before_native_construction() {
        for solvent in CanonicalSolvent::ALL {
            let alpb = solvated_hydrogen_request(ImplicitSolvationModel::Alpb, solvent);
            let validated = validate_tblite_request(&alpb).unwrap_or_else(|error| {
                panic!(
                    "ALPB canonical solvent {} must validate: {error}",
                    solvent.identifier()
                )
            });
            assert_eq!(
                validated.solvation.expect("ALPB input").solvent_name,
                solvent.identifier()
            );

            let gbsa = solvated_hydrogen_request(ImplicitSolvationModel::Gbsa, solvent);
            match validate_tblite_request(&gbsa) {
                Ok(validated) => {
                    assert!(
                        crate::backend::canonical_solvent_is_gfn2_gbsa_parameterized(solvent),
                        "GBSA unexpectedly accepted ALPB-only canonical solvent {}",
                        solvent.identifier()
                    );
                    assert_eq!(
                        validated.solvation.expect("GBSA input").solvent_name,
                        solvent.identifier()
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
    fn unsupported_gbsa_error_is_deterministic_and_names_the_exact_combination() {
        let request =
            solvated_hydrogen_request(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Furan);
        let error = validate_tblite_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        let message = error.to_string();
        assert!(message.contains("native tblite 0.8.x through tblite-rs 0.2.0"));
        assert!(message.contains("does not support gbsa with canonical solvent `furane`"));
        assert!(message.contains("GBSA only for acetone, acetonitrile, benzene"));
        assert!(message.contains("No gas-phase, substitute-solvent"));
    }

    #[test]
    fn unsupported_gbsa_solvent_fails_closed_at_public_backend_input_validation() {
        let request =
            solvated_hydrogen_request(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Furan);
        let error = TbliteBackend::new()
            .calculate_single_point(&request, &AtomicBool::new(false))
            .expect_err("unsupported GBSA/furan must be rejected as input before native execution");
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        let message = error.to_string();
        assert!(message.contains("does not support gbsa with canonical solvent `furane`"));
        assert!(message.contains("No gas-phase, substitute-solvent"));
    }

    #[test]
    fn unsupported_atomic_number_is_rejected_before_native_construction() {
        let request = SinglePointRequest::new(vec![atom(1, 87, "Fr", 0.0, 0.0, 0.0)], 0, 2);
        let error = validate_tblite_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("1 <= Z <= 86"));
    }

    #[test]
    fn partially_occupied_f_in_core_lanthanides_are_explicitly_unsupported() {
        for (z, symbol) in [(58, "Ce"), (64, "Gd"), (70, "Yb")] {
            let request = SinglePointRequest::new(vec![atom(1, z, symbol, 0.0, 0.0, 0.0)], 0, 1);
            let error = validate_tblite_request(&request).unwrap_err();
            assert!(matches!(error, BackendError::UnsupportedScene(_)));
            assert!(error.to_string().contains("f-in-core"));
        }
        for (z, symbol) in [(57, "La"), (71, "Lu")] {
            let request = SinglePointRequest::new(vec![atom(1, z, symbol, 0.0, 0.0, 0.0)], 0, 2);
            validate_tblite_request(&request).unwrap();
        }
    }

    #[test]
    fn element_verdict_query_and_validate_request_agree_for_every_atomic_number() {
        for z in 0..=u16::MAX {
            let symbol = canonical_symbol(z).unwrap_or("Xx");
            let multiplicity = if z % 2 == 0 { 1 } else { 2 };
            let request =
                SinglePointRequest::new(vec![atom(1, z, symbol, 0.0, 0.0, 0.0)], 0, multiplicity);
            let validation = validate_tblite_request(&request);
            match element_backend_verdict(BackendKind::Tblite, z) {
                ElementBackendVerdict::Excluded { reason } => {
                    let error = validation.unwrap_err();
                    assert!(
                        matches!(error, BackendError::UnsupportedScene(_)),
                        "Z={z}: {error}"
                    );
                    assert!(
                        error.to_string().contains(reason),
                        "Z={z}: expected `{reason}` in `{error}`"
                    );
                }
                ElementBackendVerdict::NoKnownExclusion => {
                    assert!(
                        validation.is_ok(),
                        "Z={z}: no static exclusion is pinned (not a support claim); got {}",
                        validation.unwrap_err()
                    );
                }
            }
        }
    }

    #[test]
    fn element_verdict_boundary_values_match_documented_tblite_exclusions() {
        for z in [0, 87, 118, u16::MAX] {
            assert_eq!(
                element_backend_verdict(BackendKind::Tblite, z),
                ElementBackendVerdict::Excluded {
                    reason: TBLITE_Z_RANGE_EXCLUSION_REASON
                }
            );
        }
        for z in [58, 64, 70] {
            assert_eq!(
                element_backend_verdict(BackendKind::Tblite, z),
                ElementBackendVerdict::Excluded {
                    reason: TBLITE_F_IN_CORE_EXCLUSION_REASON
                }
            );
        }
        for z in [1, 30, 57, 71, 86] {
            assert_eq!(
                element_backend_verdict(BackendKind::Tblite, z),
                ElementBackendVerdict::NoKnownExclusion
            );
        }
    }

    #[test]
    fn physically_incompatible_multiplicity_is_rejected_before_native_construction() {
        let parity_invalid = SinglePointRequest::new(
            vec![
                atom(1, 1, "H", 0.0, 0.0, 0.0),
                atom(2, 1, "H", 0.0, 0.0, 0.74),
            ],
            0,
            2,
        );
        let error = validate_tblite_request(&parity_invalid).unwrap_err();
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
        let error = validate_tblite_request(&too_many_unpaired).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(
            error
                .to_string()
                .contains("exceeding the physical electron count")
        );
    }

    #[test]
    fn tblite_valence_space_spin_state_is_validated_before_native_construction() {
        // Neutral Zn has thirty physical electrons, but tblite's d10-in-core
        // representation has only two explicit valence electrons.
        let too_many_valence_unpaired =
            SinglePointRequest::new(vec![atom(1, 30, "Zn", 0.0, 0.0, 0.0)], 0, 5);
        let error = validate_tblite_request(&too_many_valence_unpaired).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(
            error
                .to_string()
                .contains("explicit GFN2 valence-electron count")
        );

        // Oxygen atom: 6 valence electrons. Triplet and the parity-compatible
        // written singlet both pass pre-native validation; scientific meaning
        // still depends entirely on tblite convergence and output validation.
        let valid_triplet = SinglePointRequest::new(vec![atom(1, 8, "O", 0.0, 0.0, 0.0)], 0, 3);
        validate_tblite_request(&valid_triplet).unwrap();
        let valid_singlet = SinglePointRequest::new(vec![atom(1, 8, "O", 0.0, 0.0, 0.0)], 0, 1);
        validate_tblite_request(&valid_singlet).unwrap();
    }

    #[test]
    fn impossible_ionic_valence_state_is_rejected_before_native_construction() {
        let request = SinglePointRequest::new(vec![atom(1, 1, "H", 0.0, 0.0, 0.0)], 1, 1);
        let error = validate_tblite_request(&request).unwrap_err();
        assert!(matches!(error, BackendError::UnsupportedScene(_)));
        assert!(error.to_string().contains("requires at least one electron"));
    }

    #[test]
    fn compiled_adapter_constructs_without_probing_native_library() {
        let backend = TbliteBackend::new();
        assert_eq!(backend.kind(), BackendKind::Tblite);
    }

    // A fresh process exercises the real delay-loader and isolates the OnceLock
    // from other tests. Neither the parent PATH nor its tblite override survives.
    #[cfg(all(windows, target_env = "msvc"))]
    #[test]
    fn unavailable_tblite_is_recoverable_in_a_fresh_process() {
        const CHILD: &str = "INTERACTIVE_QC_TEST_MISSING_TBLITE";
        if std::env::var_os(CHILD).is_some() {
            let backend = TbliteBackend::new();
            assert!(matches!(backend.probe(), Err(BackendError::Unavailable(_))));
            let request = SinglePointRequest::new(vec![atom(1, 1, "H", 0.0, 0.0, 0.0)], 0, 2);
            assert!(matches!(
                backend
                    .calculate_single_point(&request, &std::sync::atomic::AtomicBool::new(false)),
                Err(BackendError::Unavailable(_))
            ));
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let name = std::thread::current().name().unwrap().to_owned();
        for invalid_dll in [false, true] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", &name])
                .current_dir(dir.path())
                .env(CHILD, "1")
                .env_remove("TBLITE_DIR")
                .env("LOCALAPPDATA", dir.path())
                .env("PATH", dir.path());
            if invalid_dll {
                std::fs::create_dir(dir.path().join("lib")).unwrap();
                std::fs::write(dir.path().join("lib/libtblite-0.dll"), b"invalid").unwrap();
                command.env("TBLITE_DIR", dir.path());
            }
            let result = command.output().unwrap();
            assert!(result.status.success(), "{result:?}");
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
        }
    }

    /// Opt-in native smoke test for a host with a complete tblite runtime.
    /// Constructor-only success is intentionally weaker than this probe; it is
    /// still execution/provenance evidence only, not scientific validation.
    #[test]
    #[ignore = "requires a loadable native tblite 0.8.x runtime"]
    fn real_tblite_probe_reports_native_zero_eight_version() {
        let descriptor = TbliteBackend::new()
            .probe()
            .expect("native tblite probe must succeed on a correctly provisioned host");
        assert_eq!(descriptor.kind(), BackendKind::Tblite);
        assert_eq!(descriptor.method_name(), TBLITE_METHOD_NAME);
        assert!(
            descriptor
                .backend_version()
                .is_some_and(|version| version.starts_with("0.8.")),
            "expected native tblite 0.8.x, got {:?}",
            descriptor.backend_version()
        );
    }

    fn assert_real_tblite_water_solvation_execution_evidence(
        model: ImplicitSolvationModel,
        expected_version: SolvationVersion,
    ) {
        let request = solvated_water_request(model, CanonicalSolvent::Water);
        let atom_count = request.atoms().len();
        let output = TbliteBackend::new()
            .calculate_single_point(&request, &AtomicBool::new(false))
            .unwrap_or_else(|error| {
                panic!(
                    "real tblite {} water single point must execute successfully: {error}",
                    model.identifier()
                )
            });

        assert!(output.converged());
        assert!(output.energy_hartree().is_finite());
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
        assert_eq!(output.method_name(), TBLITE_METHOD_NAME);
        let version = output
            .backend_version()
            .expect("tblite calculations must report the loaded native library version");
        assert!(
            version.starts_with("0.8."),
            "expected native tblite 0.8.x execution evidence, got {version}"
        );
        let provenance = output
            .method_version()
            .expect("tblite calculations must carry implementation provenance");
        let expected_implementation = format!(
            "tblite {version} in-process native library through tblite-rs {TBLITE_RS_BINDINGS_VERSION}"
        );
        assert!(
            provenance.contains(expected_implementation.as_str()),
            "implementation provenance lacks the exact native library/bindings version: {provenance}"
        );
        assert!(
            provenance.contains("GFN2-xTB implementation"),
            "implementation provenance lacks the exact method implementation: {provenance}"
        );
        assert!(
            provenance.contains("not the native xtb executable, xtb --tblite, or xtb-python"),
            "implementation provenance must distinguish tblite from other xTB-family implementations: {provenance}"
        );
        assert!(
            output.diagnostics().iter().any(|line| {
                line.starts_with("tblite GFN2-xTB in-process single point completed")
                    && line.contains("successful native return")
                    && line.contains("means convergence")
            }),
            "missing native-success convergence evidence in diagnostics: {:?}",
            output.diagnostics()
        );

        let matrix = output
            .bond_order_matrix()
            .expect("tblite must expose dense bond-order evidence for a multi-atom calculation");
        assert_eq!(matrix.len(), atom_count);
        for row in matrix {
            assert_eq!(row.len(), atom_count);
            assert!(
                row.iter().all(|value| value.is_finite()),
                "every dense bond-order value must be finite: {row:?}"
            );
        }
        for first in 0..atom_count {
            for second in (first + 1)..atom_count {
                assert_eq!(
                    matrix[first][second], matrix[second][first],
                    "dense bond-order output must remain exactly symmetric at ({first}, {second})"
                );
            }
        }

        let solvation_line = output
            .diagnostics()
            .iter()
            .find(|line| line.starts_with("solvation input:"))
            .unwrap_or_else(|| {
                panic!(
                    "missing solvation mapping diagnostic: {:?}",
                    output.diagnostics()
                )
            });
        let expected_mapping = format!(
            "version {expected_version:?} and reference {:?}",
            ReferenceState::Solvation
        );
        assert!(
            solvation_line
                .contains("canonical solvent `water` passed as tblite `Solvation::Solvent`"),
            "solvation diagnostic lacks the exact canonical solvent/native container mapping: {solvation_line}"
        );
        assert!(
            solvation_line.contains(expected_mapping.as_str()),
            "solvation diagnostic lacks exact model/reference mapping `{expected_mapping}`: {solvation_line}"
        );
        assert!(
            solvation_line
                .contains("the gsolv reference state matching the xtb/tblite CLI default"),
            "solvation diagnostic lacks gsolv reference-state provenance: {solvation_line}"
        );
        assert!(
            solvation_line.contains(
                "no Born-kernel, reference-state, dielectric-only, gas-phase, or substitute-solvent fallback was used"
            ),
            "solvation diagnostic lacks fail-closed fallback provenance: {solvation_line}"
        );
    }

    #[test]
    #[ignore = "requires a loadable native tblite 0.8.x runtime"]
    fn real_tblite_water_alpb_water_single_point_execution_evidence() {
        assert_real_tblite_water_solvation_execution_evidence(
            ImplicitSolvationModel::Alpb,
            SolvationVersion::AlpbGfn2,
        );
    }

    #[test]
    #[ignore = "requires a loadable native tblite 0.8.x runtime"]
    fn real_tblite_water_gbsa_water_single_point_execution_evidence() {
        assert_real_tblite_water_solvation_execution_evidence(
            ImplicitSolvationModel::Gbsa,
            SolvationVersion::GbsaGfn2,
        );
    }
}
