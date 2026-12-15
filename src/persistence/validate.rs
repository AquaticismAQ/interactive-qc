//! Document validation: the checks every scene or preferences document must
//! pass before it may replace live state (or be written to disk).
//!
//! # Scope and honesty boundaries
//!
//! This layer validates **file integrity and internal consistency only**:
//! identifier uniqueness and references, numeric finiteness, count signs,
//! total and per-atom-input electronic self-consistency (including the exact
//! input-electron sum invariant), timestep/friction sanity, hysteresis
//! ordering and cache consistency. It deliberately does **not** adjudicate
//! scientific supportability — whether an element exists in the reference
//! data, whether a backend can handle a species/charge/multiplicity, or
//! whether an isotope is known. Those checks belong to the domain, data and
//! backend layers and are never faked here. A document can therefore pass
//! this validation and still be unusable for calculation; conversely every
//! document rejected here is genuinely malformed or inconsistent.
//!
//! A note on non-finite numbers: JSON cannot represent NaN or infinity, and
//! serde_json rejects both the literals and exponent-overflow values like
//! `1e999` at *parse* time, so non-finite values cannot arrive through a file
//! at all. The finiteness checks here nonetheless run on every document
//! because validation also guards the write/adaptation path, where in-memory
//! DTOs built by application code could otherwise be silently serialized
//! with `null` in place of non-finite floats — a corruption this design
//! prevents by construction.
//!
//! Validation collects **all** detectable problems instead of stopping at the
//! first, so users can fix a hand-edited or corrupt file in one pass.

use std::collections::HashSet;
use std::fmt;

use crate::persistence::fingerprint::{
    FINGERPRINT_ALGORITHM, compute_scene_fingerprint, parse_fingerprint,
};
use crate::persistence::preferences::{
    AppPreferencesDto, PREFERENCES_FORMAT_TAG, PREFERENCES_SCHEMA_VERSION, VALID_QUANTUM_BACKENDS,
};
use crate::persistence::scene::{SCENE_FORMAT_TAG, SCENE_SCHEMA_VERSION, SceneDto, ThermostatDto};

/// Machine-readable category of a validation problem, for programmatic
/// handling and tests. The human-actionable detail lives in
/// [`ValidationIssue::message`]; the location in [`ValidationIssue::path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValidationIssueKind {
    /// The `format` tag does not match the document kind being written.
    WrongFormatTag,
    /// The `schema_version` field is not the version this build writes.
    /// (On load, the version probe normally rejects the document before
    /// validation runs; this covers the write path.)
    UnsupportedSchemaVersion,
    /// An atom ID is zero or negative.
    InvalidAtomId,
    /// Two atoms share the same stable ID.
    DuplicateAtomId,
    /// `next_atom_id` is not positive or not strictly greater than every
    /// existing atom ID.
    InvalidIdAllocator,
    /// A count that may not be negative is negative (neutron count, total
    /// electron count).
    NegativeCount,
    /// A configured per-atom input electron count is negative.
    NegativeInputElectronCount,
    /// A configured per-atom input fragment multiplicity is non-positive,
    /// exceeds its input electron count + 1, or has incompatible parity.
    InvalidInputMultiplicity,
    /// The sum of configured per-atom input electron counts differs from the
    /// authoritative total electron count.
    InputElectronSumMismatch,
    /// A proton count is less than 1.
    InvalidProtonCount,
    /// A number that must be finite is NaN or infinite.
    NonFiniteNumber,
    /// Electron count / multiplicity combination is impossible: non-positive
    /// multiplicity, multiplicity exceeding electron count + 1, or parity
    /// incompatible with paired electrons.
    InvalidElectronicState,
    /// Simulation time is negative.
    InvalidSimulationTime,
    /// Timestep is zero or negative.
    InvalidTimestep,
    /// Langevin friction is zero/negative, or bath temperature is negative.
    InvalidThermostatSettings,
    /// Requested speed is zero or negative.
    InvalidRequestedSpeed,
    /// Hysteresis thresholds violate their ordering or sign constraints.
    InvalidBondAnalysisThresholds,
    /// Generator algorithm identifier is empty/blank, or the state words
    /// are empty.
    InvalidGeneratorState,
    /// A version string is present but blank, or present without the entity
    /// it versions.
    InvalidVersionInfo,
    /// A cache bond references an atom ID that does not exist in the scene.
    InvalidAtomReference,
    /// A cache bond connects an atom to itself, duplicates another cache
    /// bond (in either endpoint order), or is otherwise structurally invalid.
    InvalidCacheBond,
    /// The cache generation does not equal the scene's calculation
    /// generation, so the cache cannot describe the saved state.
    InconsistentCacheGeneration,
    /// The cache fingerprint is well-formed hex but does not match the
    /// fingerprint recomputed from the scene's authoritative content.
    CacheFingerprintMismatch,
    /// The cache fingerprint is not exactly 16 hex digits, or the
    /// fingerprint algorithm identifier is unknown.
    MalformedCacheFingerprint,
    /// The `quantum_backend` preference is not one of the canonical lowercase
    /// backend identifiers this build knows. Validation never normalizes or
    /// second-guesses the spelling: an unrecognized value is rejected so a
    /// hand-edit mistake cannot silently select (or silently drop) a backend.
    UnknownQuantumBackend,
    /// The optional xTB electronic temperature override is present but is not
    /// a positive kelvin value. Non-finite values are additionally reported
    /// through [`ValidationIssueKind::NonFiniteNumber`] on the write path.
    InvalidXtbElectronicTemperature,
}

/// One detected validation problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationIssue {
    /// JSON-ish location of the offending value, e.g.
    /// `atoms[2].position_angstrom.x` or `bond_analysis_cache.generation`.
    pub path: String,
    pub kind: ValidationIssueKind,
    /// Plain-language explanation including the offending value and the
    /// constraint it violates.
    pub message: String,
}

impl fmt::Display for ValidationIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

/// The complete set of problems found in a document. Never constructed empty:
/// the validating functions return `Ok(())` when there is nothing to report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationErrors {
    pub issues: Vec<ValidationIssue>,
}

impl ValidationErrors {
    pub fn into_issues(self) -> Vec<ValidationIssue> {
        self.issues
    }

    /// All detected issues of one kind, for programmatic handling.
    pub fn of_kind(&self, kind: ValidationIssueKind) -> impl Iterator<Item = &ValidationIssue> {
        self.issues.iter().filter(move |issue| issue.kind == kind)
    }
}

impl fmt::Display for ValidationErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.issues.len();
        writeln!(
            f,
            "{count} validation problem{} detected:",
            if count == 1 { "" } else { "s" }
        )?;
        for (index, issue) in self.issues.iter().enumerate() {
            writeln!(f, "  {}. {issue}", index + 1)?;
        }
        Ok(())
    }
}

impl std::error::Error for ValidationErrors {}

struct IssueSink {
    issues: Vec<ValidationIssue>,
}

impl IssueSink {
    fn new() -> Self {
        Self { issues: Vec::new() }
    }

    fn push(
        &mut self,
        path: impl Into<String>,
        kind: ValidationIssueKind,
        message: impl Into<String>,
    ) {
        self.issues.push(ValidationIssue {
            path: path.into(),
            kind,
            message: message.into(),
        });
    }

    fn finish(self) -> Result<(), ValidationErrors> {
        if self.issues.is_empty() {
            Ok(())
        } else {
            Err(ValidationErrors {
                issues: self.issues,
            })
        }
    }
}

fn check_finite(sink: &mut IssueSink, path: String, value: f64, what: &str) -> bool {
    if value.is_finite() {
        true
    } else {
        sink.push(
            path,
            ValidationIssueKind::NonFiniteNumber,
            format!("{what} must be a finite number, got {value}"),
        );
        false
    }
}

fn check_vec3_finite(
    sink: &mut IssueSink,
    base_path: &str,
    vec: crate::persistence::scene::Vec3Dto,
    what: &str,
) {
    for (axis, value) in [("x", vec.x), ("y", vec.y), ("z", vec.z)] {
        check_finite(
            sink,
            format!("{base_path}.{axis}"),
            value,
            &format!("{what} {axis} component"),
        );
    }
}

/// Validate a scene document against every format invariant. Returns all
/// detected problems, or `Ok(())` if the document is internally consistent
/// and safe to write or apply. See the module docs for what is deliberately
/// *not* checked here.
pub fn validate_scene(scene: &SceneDto) -> Result<(), ValidationErrors> {
    validate_scene_impl(scene, true)
}

/// Validate only the authoritative scene document invariants, deliberately
/// excluding the disposable bond-analysis display cache. This is used by the
/// explicit cache-recovery load path; writers and ordinary strict readers must
/// use [`validate_scene`] instead.
pub fn validate_scene_authoritative(scene: &SceneDto) -> Result<(), ValidationErrors> {
    validate_scene_impl(scene, false)
}

fn validate_scene_impl(scene: &SceneDto, include_cache: bool) -> Result<(), ValidationErrors> {
    let mut sink = IssueSink::new();

    // Document identity (primarily write-path defense; the load probe
    // rejects mismatches before full parsing).
    if scene.format != SCENE_FORMAT_TAG {
        sink.push(
            "format",
            ValidationIssueKind::WrongFormatTag,
            format!(
                "format must be {SCENE_FORMAT_TAG:?}, got {:?}",
                scene.format
            ),
        );
    }
    if scene.schema_version != SCENE_SCHEMA_VERSION {
        sink.push(
            "schema_version",
            ValidationIssueKind::UnsupportedSchemaVersion,
            format!(
                "schema_version must be {SCENE_SCHEMA_VERSION} for this build, got {}",
                scene.schema_version
            ),
        );
    }

    // Atom identity, nuclear identity, configured input metadata and
    // kinematics.
    let mut seen_ids: HashSet<i64> = HashSet::new();
    let mut max_atom_id: Option<i64> = None;
    // Use a widened exact sum so hostile extremal i64 values in hand-edited
    // files cannot overflow the consistency check.
    let mut input_electron_sum = 0_i128;
    for (index, atom) in scene.atoms.iter().enumerate() {
        let base = format!("atoms[{index}]");

        if atom.id < 1 {
            sink.push(
                format!("{base}.id"),
                ValidationIssueKind::InvalidAtomId,
                format!(
                    "atom ID must be a positive integer (zero is reserved), got {}",
                    atom.id
                ),
            );
        } else {
            max_atom_id = Some(max_atom_id.map_or(atom.id, |m: i64| m.max(atom.id)));
        }
        if !seen_ids.insert(atom.id) {
            sink.push(
                format!("{base}.id"),
                ValidationIssueKind::DuplicateAtomId,
                format!(
                    "atom ID {} is used by more than one atom; stable IDs must be unique",
                    atom.id
                ),
            );
        }

        if atom.proton_count < 1 {
            sink.push(
                format!("{base}.proton_count"),
                ValidationIssueKind::InvalidProtonCount,
                format!(
                    "proton count (Z) must be at least 1; no element has Z = {}",
                    atom.proton_count
                ),
            );
        }
        if atom.neutron_count < 0 {
            sink.push(
                format!("{base}.neutron_count"),
                ValidationIssueKind::NegativeCount,
                format!(
                    "neutron count must be zero or positive, got {}",
                    atom.neutron_count
                ),
            );
        }

        input_electron_sum += i128::from(atom.input_electron_count);
        if atom.input_electron_count < 0 {
            sink.push(
                format!("{base}.input_electron_count"),
                ValidationIssueKind::NegativeInputElectronCount,
                format!(
                    "configured input electron count must be zero or positive, got {}",
                    atom.input_electron_count
                ),
            );
        }

        let input_multiplicity = atom.input_multiplicity;
        let input_electrons = atom.input_electron_count;
        if input_multiplicity < 1 {
            sink.push(
                format!("{base}.input_multiplicity"),
                ValidationIssueKind::InvalidInputMultiplicity,
                format!(
                    "input fragment multiplicity 2S+1 must be a positive integer, got \
                     {input_multiplicity}"
                ),
            );
        } else if input_electrons >= 0 {
            // As for the total state, write the bound as `M - 1 > E` rather
            // than `M > E + 1` so extremal hand-edited integers cannot
            // overflow validation arithmetic.
            if input_multiplicity - 1 > input_electrons {
                sink.push(
                    format!("{base}.input_multiplicity"),
                    ValidationIssueKind::InvalidInputMultiplicity,
                    format!(
                        "input fragment multiplicity {input_multiplicity} requires at least {} \
                         configured input electron(s) (multiplicity may not exceed input \
                         electron count + 1), but this atom has {input_electrons}",
                        input_multiplicity - 1
                    ),
                );
            } else {
                let unpaired = input_multiplicity - 1;
                let paired = input_electrons - unpaired;
                if paired % 2 != 0 {
                    sink.push(
                        format!("{base}.input_multiplicity"),
                        ValidationIssueKind::InvalidInputMultiplicity,
                        format!(
                            "input fragment multiplicity {input_multiplicity} is incompatible with \
                             {input_electrons} configured input electron(s): {unpaired} unpaired \
                             electron(s) leave {paired} electron(s) that cannot be paired evenly; \
                             even input electron counts require odd multiplicity and odd counts \
                             require even multiplicity"
                        ),
                    );
                }
            }
        }

        check_vec3_finite(
            &mut sink,
            &format!("{base}.position_angstrom"),
            atom.position_angstrom,
            "position",
        );
        check_vec3_finite(
            &mut sink,
            &format!("{base}.velocity_angstrom_per_fs"),
            atom.velocity_angstrom_per_fs,
            "velocity",
        );
    }

    // ID allocator state.
    if scene.next_atom_id < 1 {
        sink.push(
            "next_atom_id",
            ValidationIssueKind::InvalidIdAllocator,
            format!(
                "next_atom_id must be a positive integer, got {}",
                scene.next_atom_id
            ),
        );
    } else if let Some(max_id) = max_atom_id
        && scene.next_atom_id <= max_id
    {
        sink.push(
            "next_atom_id",
            ValidationIssueKind::InvalidIdAllocator,
            format!(
                "next_atom_id ({}) must be strictly greater than every existing atom ID \
                 (largest is {max_id}); otherwise reloaded atoms could be assigned \
                 colliding stable IDs",
                scene.next_atom_id
            ),
        );
    }

    // Electronic state self-consistency.
    let electrons = scene.electronic_state.total_electron_count;
    let multiplicity = scene.electronic_state.total_multiplicity;
    if electrons < 0 {
        sink.push(
            "electronic_state.total_electron_count",
            ValidationIssueKind::NegativeCount,
            format!("total electron count must be zero or positive, got {electrons}"),
        );
    }
    if multiplicity < 1 {
        sink.push(
            "electronic_state.total_multiplicity",
            ValidationIssueKind::InvalidElectronicState,
            format!("total multiplicity 2S+1 must be a positive integer, got {multiplicity}"),
        );
    } else if electrons >= 0 {
        // Written as `multiplicity - 1 > electrons` rather than
        // `multiplicity > electrons + 1` so hostile extremal values
        // (e.g. electron count i64::MAX in a hand-edited file) cannot
        // overflow the arithmetic and panic.
        if multiplicity - 1 > electrons {
            sink.push(
                "electronic_state.total_multiplicity",
                ValidationIssueKind::InvalidElectronicState,
                format!(
                    "multiplicity {multiplicity} requires at least {} electrons \
                     (multiplicity may not exceed electron count + 1), but the total \
                     electron count is {electrons}",
                    multiplicity - 1
                ),
            );
        } else {
            let unpaired = multiplicity - 1;
            let paired = electrons - unpaired;
            if paired % 2 != 0 {
                sink.push(
                    "electronic_state.total_multiplicity",
                    ValidationIssueKind::InvalidElectronicState,
                    format!(
                        "multiplicity {multiplicity} is incompatible with {electrons} total \
                         electrons: {unpaired} unpaired electron(s) leave {paired} electron(s) \
                         that cannot be paired evenly; even electron counts require odd \
                         multiplicity and odd counts require even multiplicity"
                    ),
                );
            }
        }
    }

    // Configured per-atom input electron counts are bookkeeping metadata, but
    // their sum is an internal consistency invariant with the authoritative
    // total. A mismatch means the file contradicts itself; it must never be
    // silently reconciled by inventing or redistributing electrons.
    if input_electron_sum != i128::from(electrons) {
        sink.push(
            "electronic_state.total_electron_count",
            ValidationIssueKind::InputElectronSumMismatch,
            format!(
                "per-atom configured input electron counts sum to {input_electron_sum}, but the \
                 authoritative total electron count is {electrons}; these must match exactly so \
                 deletion and charge bookkeeping remain well-defined — edit the atom input counts \
                 or the total so they agree"
            ),
        );
    }

    // Simulation clock and integrator.
    if check_finite(
        &mut sink,
        "simulation_time_fs".to_owned(),
        scene.simulation_time_fs,
        "simulation time",
    ) && scene.simulation_time_fs < 0.0
    {
        sink.push(
            "simulation_time_fs",
            ValidationIssueKind::InvalidSimulationTime,
            format!(
                "simulation time must be zero or positive, got {} fs",
                scene.simulation_time_fs
            ),
        );
    }
    if check_finite(
        &mut sink,
        "timestep_fs".to_owned(),
        scene.timestep_fs,
        "timestep",
    ) && scene.timestep_fs <= 0.0
    {
        sink.push(
            "timestep_fs",
            ValidationIssueKind::InvalidTimestep,
            format!(
                "timestep must be positive, got {} fs; the default for new scenes is 0.5 fs",
                scene.timestep_fs
            ),
        );
    }

    // Thermostat.
    if let ThermostatDto::Langevin(settings) = scene.thermostat {
        if check_finite(
            &mut sink,
            "thermostat.friction_inverse_ps".to_owned(),
            settings.friction_inverse_ps,
            "Langevin friction",
        ) && settings.friction_inverse_ps <= 0.0
        {
            sink.push(
                "thermostat.friction_inverse_ps",
                ValidationIssueKind::InvalidThermostatSettings,
                format!(
                    "Langevin friction must be positive, got {} ps⁻¹; \
                     use \"off\" rather than a zero or negative friction when no \
                     thermostat is wanted",
                    settings.friction_inverse_ps
                ),
            );
        }
        if check_finite(
            &mut sink,
            "thermostat.temperature_kelvin".to_owned(),
            settings.temperature_kelvin,
            "Langevin bath temperature",
        ) && settings.temperature_kelvin < 0.0
        {
            sink.push(
                "thermostat.temperature_kelvin",
                ValidationIssueKind::InvalidThermostatSettings,
                format!(
                    "bath temperature must be zero or positive, got {} K",
                    settings.temperature_kelvin
                ),
            );
        }
    }

    // Scene settings.
    if check_finite(
        &mut sink,
        "settings.requested_speed".to_owned(),
        scene.settings.requested_speed,
        "requested speed",
    ) && scene.settings.requested_speed <= 0.0
    {
        sink.push(
            "settings.requested_speed",
            ValidationIssueKind::InvalidRequestedSpeed,
            format!(
                "requested speed must be positive, got {}",
                scene.settings.requested_speed
            ),
        );
    }

    let bond = scene.settings.bond_analysis;
    let qf_ok = check_finite(
        &mut sink,
        "settings.bond_analysis.quantum_formation_threshold".to_owned(),
        bond.quantum_formation_threshold,
        "quantum formation threshold",
    );
    let qr_ok = check_finite(
        &mut sink,
        "settings.bond_analysis.quantum_removal_threshold".to_owned(),
        bond.quantum_removal_threshold,
        "quantum removal threshold",
    );
    if qf_ok && bond.quantum_formation_threshold < 0.0 {
        sink.push(
            "settings.bond_analysis.quantum_formation_threshold",
            ValidationIssueKind::InvalidBondAnalysisThresholds,
            format!(
                "quantum formation threshold must be zero or positive, got {}",
                bond.quantum_formation_threshold
            ),
        );
    }
    if qr_ok && bond.quantum_removal_threshold < 0.0 {
        sink.push(
            "settings.bond_analysis.quantum_removal_threshold",
            ValidationIssueKind::InvalidBondAnalysisThresholds,
            format!(
                "quantum removal threshold must be zero or positive, got {}",
                bond.quantum_removal_threshold
            ),
        );
    }
    if qf_ok && qr_ok && bond.quantum_removal_threshold >= bond.quantum_formation_threshold {
        sink.push(
            "settings.bond_analysis.quantum_removal_threshold",
            ValidationIssueKind::InvalidBondAnalysisThresholds,
            format!(
                "quantum removal threshold ({}) must be strictly less than the formation \
                 threshold ({}) so hysteresis has a memory region",
                bond.quantum_removal_threshold, bond.quantum_formation_threshold
            ),
        );
    }
    let df_ok = check_finite(
        &mut sink,
        "settings.bond_analysis.distance_formation_factor".to_owned(),
        bond.distance_formation_factor,
        "distance formation factor",
    );
    let dr_ok = check_finite(
        &mut sink,
        "settings.bond_analysis.distance_removal_factor".to_owned(),
        bond.distance_removal_factor,
        "distance removal factor",
    );
    if df_ok && bond.distance_formation_factor <= 0.0 {
        sink.push(
            "settings.bond_analysis.distance_formation_factor",
            ValidationIssueKind::InvalidBondAnalysisThresholds,
            format!(
                "distance formation factor must be positive, got {}",
                bond.distance_formation_factor
            ),
        );
    }
    if dr_ok && bond.distance_removal_factor <= 0.0 {
        sink.push(
            "settings.bond_analysis.distance_removal_factor",
            ValidationIssueKind::InvalidBondAnalysisThresholds,
            format!(
                "distance removal factor must be positive, got {}",
                bond.distance_removal_factor
            ),
        );
    }
    if df_ok && dr_ok && bond.distance_removal_factor <= bond.distance_formation_factor {
        sink.push(
            "settings.bond_analysis.distance_removal_factor",
            ValidationIssueKind::InvalidBondAnalysisThresholds,
            format!(
                "distance removal factor ({}) must be strictly greater than the formation \
                 factor ({}) so hysteresis has a memory region",
                bond.distance_removal_factor, bond.distance_formation_factor
            ),
        );
    }

    // Random generator provenance.
    if scene.random.generator.algorithm.trim().is_empty() {
        sink.push(
            "random.generator.algorithm",
            ValidationIssueKind::InvalidGeneratorState,
            "generator algorithm identifier must be a non-empty string".to_owned(),
        );
    }
    if scene.random.generator.state_words.is_empty() {
        sink.push(
            "random.generator.state_words",
            ValidationIssueKind::InvalidGeneratorState,
            "generator state words must be non-empty; the explicit generator state is \
             required so that reloading continues the exact same random sequence"
                .to_owned(),
        );
    }

    // Method/data version consistency (structural only, never scientific).
    check_optional_version_string(&mut sink, "method.backend", scene.method.backend.as_deref());
    check_optional_version_string(
        &mut sink,
        "method.backend_version",
        scene.method.backend_version.as_deref(),
    );
    check_optional_version_string(
        &mut sink,
        "method.method_name",
        scene.method.method_name.as_deref(),
    );
    check_optional_version_string(
        &mut sink,
        "method.method_version",
        scene.method.method_version.as_deref(),
    );
    check_optional_version_string(
        &mut sink,
        "method.periodic_table_data_version",
        scene.method.periodic_table_data_version.as_deref(),
    );
    if scene.method.backend_version.is_some() && scene.method.backend.is_none() {
        sink.push(
            "method.backend_version",
            ValidationIssueKind::InvalidVersionInfo,
            "a backend version is present but no backend is named; a version string \
             requires the thing it versions"
                .to_owned(),
        );
    }
    if scene.method.method_version.is_some() && scene.method.method_name.is_none() {
        sink.push(
            "method.method_version",
            ValidationIssueKind::InvalidVersionInfo,
            "a method version is present but no method is named; a version string \
             requires the thing it versions"
                .to_owned(),
        );
    }

    // Derived bond-analysis cache: consistency with the authoritative state.
    if include_cache {
        validate_scene_cache_into_sink(
            scene,
            &mut sink,
            FINGERPRINT_ALGORITHM,
            compute_scene_fingerprint(scene),
        );
    }

    sink.finish()
}

/// Validate only the disposable bond-analysis display cache against the
/// scene's authoritative content. This separate entry point lets an explicit
/// recovery loader discard a defective cache while keeping all authoritative
/// validation strict. Ordinary readers and all writers must continue to use
/// [`validate_scene`], which includes these checks.
pub fn validate_scene_cache(scene: &SceneDto) -> Result<(), ValidationErrors> {
    validate_scene_cache_with_algorithm(
        scene,
        FINGERPRINT_ALGORITHM,
        compute_scene_fingerprint(scene),
    )
}

/// Validate the cache against an explicitly selected fingerprint algorithm
/// and value. This crate-visible entry point exists solely so schema-v2 scene
/// migration can prove cache validity under the legacy algorithm before
/// promoting that cache to the current algorithm. Ordinary readers and writers
/// must use [`validate_scene_cache`] instead.
pub(crate) fn validate_scene_cache_with_algorithm(
    scene: &SceneDto,
    expected_algorithm: &'static str,
    expected_fingerprint: u64,
) -> Result<(), ValidationErrors> {
    let mut sink = IssueSink::new();
    validate_scene_cache_into_sink(scene, &mut sink, expected_algorithm, expected_fingerprint);
    sink.finish()
}

fn validate_scene_cache_into_sink(
    scene: &SceneDto,
    sink: &mut IssueSink,
    expected_algorithm: &'static str,
    expected_fingerprint: u64,
) {
    if let Some(cache) = &scene.bond_analysis_cache {
        if cache.generation != scene.calculation_generation {
            sink.push(
                "bond_analysis_cache.generation",
                ValidationIssueKind::InconsistentCacheGeneration,
                format!(
                    "cache generation ({}) does not equal the scene's calculation generation \
                     ({}); a cache from another generation cannot describe the saved state, \
                     and a well-behaved writer never persists one — the cache should have \
                     been dropped or refreshed before saving",
                    cache.generation, scene.calculation_generation
                ),
            );
        }

        if cache.fingerprint_algorithm != expected_algorithm {
            sink.push(
                "bond_analysis_cache.fingerprint_algorithm",
                ValidationIssueKind::MalformedCacheFingerprint,
                format!(
                    "unknown fingerprint algorithm {:?}; this build reads \
                     {expected_algorithm:?}",
                    cache.fingerprint_algorithm
                ),
            );
        }
        match parse_fingerprint(&cache.fingerprint) {
            None => sink.push(
                "bond_analysis_cache.fingerprint",
                ValidationIssueKind::MalformedCacheFingerprint,
                format!(
                    "fingerprint must be exactly 16 hex digits, got {:?}",
                    cache.fingerprint
                ),
            ),
            Some(stored) => {
                if stored != expected_fingerprint {
                    sink.push(
                        "bond_analysis_cache.fingerprint",
                        ValidationIssueKind::CacheFingerprintMismatch,
                        format!(
                            "cache fingerprint {stored:016x} does not match the fingerprint \
                             {expected_fingerprint:016x} recomputed from the scene's authoritative content \
                             (atoms, electronic state, solvation, method identity, analysis settings); \
                             the cache does not describe this scene and must not be trusted"
                        ),
                    );
                }
            }
        }

        let seen_ids: HashSet<i64> = scene.atoms.iter().map(|atom| atom.id).collect();
        let mut seen_pairs: HashSet<(i64, i64)> = HashSet::new();
        for (index, cached) in cache.bonds.iter().enumerate() {
            let base = format!("bond_analysis_cache.bonds[{index}]");
            for (field, endpoint) in [("atom_a", cached.atom_a), ("atom_b", cached.atom_b)] {
                if !seen_ids.contains(&endpoint) {
                    sink.push(
                        format!("{base}.{field}"),
                        ValidationIssueKind::InvalidAtomReference,
                        format!(
                            "bond references atom ID {endpoint}, but no atom with that ID \
                             exists in the scene"
                        ),
                    );
                }
            }
            if cached.atom_a == cached.atom_b {
                sink.push(
                    base.clone(),
                    ValidationIssueKind::InvalidCacheBond,
                    format!(
                        "bond connects atom {} to itself; bonds connect two distinct atoms",
                        cached.atom_a
                    ),
                );
            }
            let pair = if cached.atom_a < cached.atom_b {
                (cached.atom_a, cached.atom_b)
            } else {
                (cached.atom_b, cached.atom_a)
            };
            if cached.atom_a != cached.atom_b && !seen_pairs.insert(pair) {
                sink.push(
                    base.clone(),
                    ValidationIssueKind::InvalidCacheBond,
                    format!(
                        "duplicate bond between atoms {} and {}; an atom pair may appear \
                         only once in the cache",
                        pair.0, pair.1
                    ),
                );
            }
            check_finite(
                sink,
                format!("{base}.bond_order"),
                cached.bond_order,
                "cached bond order",
            );
        }
    }
}

fn check_optional_version_string(sink: &mut IssueSink, path: &str, value: Option<&str>) {
    if let Some(text) = value
        && text.trim().is_empty()
    {
        sink.push(
            path,
            ValidationIssueKind::InvalidVersionInfo,
            "version/identifier strings must be non-empty when present; use null \
             when the value is unknown"
                .to_owned(),
        );
    }
}

/// Validate a preferences document. Checks document identity, that the stored
/// quantum-backend selection is one of the canonical lowercase identifiers this
/// build knows, and that any explicit xTB electronic-temperature override is a
/// finite positive kelvin value. Which backend is actually running, and the
/// restart semantics of changing this preference, are runtime concerns
/// deliberately outside this layer.
pub fn validate_preferences(prefs: &AppPreferencesDto) -> Result<(), ValidationErrors> {
    let mut sink = IssueSink::new();
    if prefs.format != PREFERENCES_FORMAT_TAG {
        sink.push(
            "format",
            ValidationIssueKind::WrongFormatTag,
            format!(
                "format must be {PREFERENCES_FORMAT_TAG:?}, got {:?}",
                prefs.format
            ),
        );
    }
    if prefs.schema_version != PREFERENCES_SCHEMA_VERSION {
        sink.push(
            "schema_version",
            ValidationIssueKind::UnsupportedSchemaVersion,
            format!(
                "schema_version must be {PREFERENCES_SCHEMA_VERSION} for this build, got {}",
                prefs.schema_version
            ),
        );
    }
    if !VALID_QUANTUM_BACKENDS.contains(&prefs.quantum_backend.as_str()) {
        let allowed = VALID_QUANTUM_BACKENDS
            .iter()
            .map(|backend| format!("{backend:?}"))
            .collect::<Vec<_>>()
            .join(" or ");
        sink.push(
            "quantum_backend",
            ValidationIssueKind::UnknownQuantumBackend,
            format!(
                "quantum_backend must be one of the canonical lowercase identifiers \
                 {allowed}, got {:?}",
                prefs.quantum_backend
            ),
        );
    }
    if let Some(temperature) = prefs.xtb_electronic_temperature_override_kelvin {
        let finite = check_finite(
            &mut sink,
            "xtb_electronic_temperature_override_kelvin".to_owned(),
            temperature,
            "xTB electronic temperature override",
        );
        if finite && temperature <= 0.0 {
            sink.push(
                "xtb_electronic_temperature_override_kelvin",
                ValidationIssueKind::InvalidXtbElectronicTemperature,
                format!(
                    "xTB electronic temperature override must be positive kelvin when present, got {temperature}"
                ),
            );
        }
    }
    sink.finish()
}
