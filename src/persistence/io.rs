//! Serialization, parsing and atomic file operations.
//!
//! # Load pipeline (never mutates caller state)
//!
//! [`load_scene_file`] and [`load_preferences_file`] — like their in-memory
//! counterparts [`parse_scene`] and [`parse_preferences`] — run three
//! strictly ordered stages and return a **new, fully validated DTO**:
//!
//! 1. a cheap probe parse extracting `format` and `schema_version`, so that
//!    wrong-file-type and unsupported-version failures are reported precisely
//!    even when the rest of the document cannot even be deserialized by this
//!    build;
//! 2. full deserialization (remaining structural/type corruption becomes
//!    [`FormatError::MalformedJson`] with line/column detail);
//! 3. full validation ([`FormatError::Validation`]).
//!
//! Nothing about the caller or the running application is touched: replacing
//! the live scene is a separate decision made by the integration layer with
//! the returned DTO, so a failed load inherently preserves the current scene.
//!
//! The strict scene pipeline above remains the ordinary contract. Separately,
//! [`parse_scene_recovering_display_cache`] and
//! [`load_scene_file_recovering_display_cache`] implement an explicit recovery
//! policy for defects confined to the disposable display-only bond-analysis
//! cache: they validate every authoritative invariant strictly, drop only a
//! semantically invalid cache, and preserve the cache-validation issues as
//! warnings. They do not weaken type/JSON validation and never repair or
//! fabricate cache content.
//!
//! # Preferences schema migration
//!
//! Preferences schema version 2 added the `quantum_backend` selection, which
//! version 1 could not record. Version 3 added the explicit xTB electronic
//! temperature override, which neither earlier version could record. Version 4
//! adds the `show_bond_orders` display toggle, which versions 1–3 could not
//! record. Version-1, version-2 and version-3 preferences files therefore load
//! through explicit migrations: each legacy shape is parsed strictly, every
//! recorded value is carried over unchanged, absent backend selection is
//! filled with the documented initial default, the absent temperature override
//! remains `None` — exactly the historical no-`--etemp` behavior — and the
//! absent bond-order-label toggle is filled with the documented `false`
//! default. Corrupt legacy JSON is rejected as malformed rather than
//! reinterpreted.
//!
//! # Scene schema migration
//!
//! Scene schema version 3 added the required typed `solvation` field. Version
//! 2 documents load through an explicit one-shot migration: the exact legacy
//! shape is parsed with `deny_unknown_fields` (so a v2 file already carrying
//! a `solvation` key or any other foreign key is malformed input, not
//! migration input), every recorded authoritative value carries over
//! unchanged, and the solvation environment becomes `gas_phase` — the only
//! honest value, because no solvation input pathway existed when v2 files
//! were written and all calculations were gas-phase. A v2 document carrying
//! the implicit-solvent shape is therefore impossible legacy input and is
//! rejected rather than reinterpreted. Schema version 1 scenes are still
//! rejected outright: reconstructing the per-atom input electron-count and
//! fragment-multiplicity metadata added in version 2 would fabricate user
//! input, and no honest migration exists.
//!
//! A v2 document's bond-analysis cache is fingerprinted with the legacy
//! `fnv1a64-scene-v1` algorithm, which has no solvation section. Strict
//! parsing therefore validates the cache under the legacy algorithm first;
//! only a cache proven consistent that way is promoted by recomputing its
//! fingerprint under the current algorithm over the migrated (gas-phase)
//! scene. Because gas phase is exactly what the legacy fingerprint implicitly
//! described, this recomputation is format migration, not fabrication of
//! analysis data. A cache that fails legacy validation fails strict parsing
//! and is only dropped by the explicit cache-recovering entry points, exactly
//! like any other invalid cache.
//!
//! # Pause-on-load
//!
//! Per the binding design decision, **a loaded scene always starts paused**,
//! regardless of the run state when it was saved. The schema therefore has no
//! run-state field at all; see [`crate::persistence::LOADED_SCENE_STARTS_PAUSED`].
//!
//! # Atomic save pipeline
//!
//! [`save_scene_file`] and [`save_preferences_file`]:
//!
//! 1. validate the DTO — an invalid document is never written, so the write
//!    path cannot produce corrupt files (in particular this is what stops
//!    non-finite `f64`s, which JSON cannot represent, from silently becoming
//!    `null`);
//! 2. serialize to pretty-printed JSON with a trailing newline;
//! 3. write the bytes to a uniquely named temporary file **in the target
//!    directory** (same filesystem — a rename across filesystems would not be
//!    atomic), flush and `sync_all`. The temporary file is opened with
//!    `create_new(true)`; a pre-existing candidate is never truncated or
//!    removed. Collisions instead retry a bounded number of fresh candidate
//!    names, and if all candidates are occupied the save fails before touching
//!    either those files or the target;
//! 4. rename/replace over the target. Current Rust `std::fs::rename` uses the
//!    platform replacement mechanism (`rename` on Unix; Windows-specific
//!    move/rename facilities whose exact behavior depends on the Windows
//!    version and filesystem). On ordinary local filesystems this is the
//!    atomic replacement step, but the module deliberately does not extend
//!    that claim to every filesystem driver. Windows can legitimately deny
//!    the replace operation — for example when the destination is a directory
//!    or has the read-only attribute, some open-handle sharing modes or
//!    sandbox filters deny even ordinary renames, and network filesystems
//!    have their own locking and error-reporting rules — in which case the
//!    save must fail with the original file preserved rather than weaken the
//!    atomicity contract.
//!    There is deliberately **no** remove-then-rename fallback: that would
//!    destroy the last good copy before replacement and leave a window in
//!    which no target file existed at all;
//! 5. on any failure before or during replacement that is observed by this
//!    process, the temporary file actually created by this operation is
//!    removed best-effort. Under ordinary local-filesystem replacement
//!    semantics the pre-existing target file is then still exactly as it was.
//!    Collision candidates that this operation failed to create are not
//!    cleaned up: they belong to someone else. Only a successful replacement
//!    loses the previous file, which is the intended save.
//!
//! A durability caveat honestly documented: after a successful rename the
//! parent directory is synced on Unix only; `std` offers no portable way to
//! sync directories on Windows, so a power loss in the wrong instant can in
//! principle lose the directory entry there. This does not corrupt existing
//! data in any scenario we can construct.
//!
//! Crash-interruption boundaries are stated just as explicitly. Cleanup in
//! step 5 can run only when the operation returns an error in a live process;
//! a process crash or power loss cannot execute it. A crash before
//! replacement may therefore leave a complete or partial temporary file.
//! That file is never reused, truncated or treated as authoritative by later
//! saves: it is just another foreign candidate/path and is preserved. A crash
//! inside the operating-system rename itself, filesystem journal recovery,
//! and network-drive error-after-success behavior are outside what portable
//! library code or the filesystem tests can prove. The implementation relies
//! on the platform's rename semantics there rather than pretending that Rust
//! code can make the syscall itself crash-proof.

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::persistence::error::{FormatError, PersistenceError};
use crate::persistence::fingerprint::{
    FINGERPRINT_ALGORITHM, FINGERPRINT_ALGORITHM_V1, compute_scene_fingerprint,
    compute_scene_fingerprint_v1_for_migration, format_fingerprint,
};
use crate::persistence::preferences::{
    AppPreferencesDto, DEFAULT_QUANTUM_BACKEND, DisplayPreferencesDto, PREFERENCES_FORMAT_TAG,
    PREFERENCES_SCHEMA_VERSION, PREFERENCES_SCHEMA_VERSION_V1, PREFERENCES_SCHEMA_VERSION_V2,
    PREFERENCES_SCHEMA_VERSION_V3, PREFERENCES_SCHEMA_VERSION_V4, xtb_temperature_from_json_value,
};
use crate::persistence::scene::{
    AtomDto, BondAnalysisCacheDto, ElectronicStateDto, MethodInfoDto, RandomStateDto,
    SCENE_FORMAT_TAG, SCENE_SCHEMA_VERSION, SCENE_SCHEMA_VERSION_V2, SceneDto, SceneSettingsDto,
    SolvationEnvironmentDto, ThermostatDto,
};
use crate::persistence::validate::{
    ValidationIssue, validate_preferences, validate_scene, validate_scene_authoritative,
    validate_scene_cache, validate_scene_cache_with_algorithm,
};

/// Probe view of the two fields needed for format/version negotiation. All
/// other content is ignored at this stage, which is what lets version
/// negotiation produce precise errors even for documents this build cannot
/// fully parse.
#[derive(Debug, serde::Deserialize)]
struct VersionProbe {
    format: Option<String>,
    schema_version: Option<i64>,
}

/// Probe parse of the two negotiation fields, verifying the document kind and
/// returning the declared schema version. Whether that version is readable —
/// and whether an older version can be migrated — is a per-document-kind
/// decision the caller makes with the returned value, so this function never
/// produces [`FormatError::UnsupportedVersion`] itself.
fn probe_format_and_version(json: &str, expected_format: &'static str) -> Result<i64, FormatError> {
    let probe: VersionProbe = serde_json::from_str(json).map_err(FormatError::MalformedJson)?;

    match probe.format.as_deref() {
        Some(tag) if tag == expected_format => {}
        other => {
            let details = match other {
                Some(tag) => format!(
                    "its `format` field is {tag:?}, not {expected_format:?} — it may be a \
                     different kind of document (for example a preferences file opened as \
                     a scene) or belong to another application"
                ),
                None => "it has no `format` field, so it is not recognized as a document \
                          written by this application"
                    .to_owned(),
            };
            return Err(FormatError::WrongFormat {
                expected: expected_format,
                details,
            });
        }
    }

    match probe.schema_version {
        Some(found) => Ok(found),
        None => Err(FormatError::WrongFormat {
            expected: expected_format,
            details: "its `format` field matches but it has no integer `schema_version` \
                      field, so it is incomplete or corrupt"
                .to_owned(),
        }),
    }
}

const SUPPORTED_SCENE_VERSIONS_DESCRIPTION: &str = "schema version 2 or 3";

fn serialize_document<T: serde::Serialize>(
    document: &T,
    validate: fn(&T) -> Result<(), crate::persistence::validate::ValidationErrors>,
) -> Result<String, FormatError> {
    // Validate before serializing so a corrupt in-memory document can never
    // reach disk. In particular JSON cannot represent NaN or infinite
    // floats: serde_json would silently emit `null` for them, so finiteness
    // must be enforced here rather than discovered on reload.
    validate(document).map_err(FormatError::Validation)?;
    let mut text = serde_json::to_string_pretty(document)
        .expect("serializing a validated DTO of plain data cannot fail");
    text.push('\n');
    Ok(text)
}

/// Serialize a validated scene document to its canonical pretty-printed JSON
/// text. Fails with [`FormatError::Validation`] if the document is invalid;
/// nothing is produced in that case.
pub fn serialize_scene(scene: &SceneDto) -> Result<String, FormatError> {
    serialize_document(scene, validate_scene)
}

/// The exact schema-version-2 scene document shape, retained solely so the
/// load pipeline can migrate honest v2 files. Version 2 is version 3 minus
/// `solvation`: implicit-solvent input did not exist and application
/// calculations were gas-phase only. Unknown or misspelled fields remain
/// malformed rather than migration input.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacySceneDtoV2 {
    format: String,
    schema_version: i64,
    next_atom_id: i64,
    calculation_generation: u64,
    atoms: Vec<AtomDto>,
    electronic_state: ElectronicStateDto,
    random: RandomStateDto,
    method: MethodInfoDto,
    simulation_time_fs: f64,
    timestep_fs: f64,
    thermostat: ThermostatDto,
    settings: SceneSettingsDto,
    bond_analysis_cache: Option<BondAnalysisCacheDto>,
}

impl LegacySceneDtoV2 {
    /// Migrate a fully parsed v2 document to the current schema. Every
    /// recorded authoritative value carries over unchanged. The added
    /// solvation state is explicitly gas phase: schema v2 had no solvation
    /// input and the application's calculations did not pass any solvent model.
    /// The cache is initially carried byte-for-byte; strict parsing must prove
    /// it under the legacy fingerprint algorithm before promoting it.
    fn migrated_to_current(self) -> SceneDto {
        debug_assert_eq!(self.schema_version, SCENE_SCHEMA_VERSION_V2);
        SceneDto {
            format: self.format,
            schema_version: SCENE_SCHEMA_VERSION,
            next_atom_id: self.next_atom_id,
            calculation_generation: self.calculation_generation,
            atoms: self.atoms,
            electronic_state: self.electronic_state,
            solvation: SolvationEnvironmentDto::GasPhase,
            random: self.random,
            method: self.method,
            simulation_time_fs: self.simulation_time_fs,
            timestep_fs: self.timestep_fs,
            thermostat: self.thermostat,
            settings: self.settings,
            bond_analysis_cache: self.bond_analysis_cache,
        }
    }
}

struct VersionedSceneDocument {
    document: SceneDto,
    migrated_from_v2: bool,
}

/// Probe and deserialize either the current shape or the exact migratable v2
/// shape. Validation is deliberately separate so ordinary and cache-recovering
/// readers can apply their different cache policies to the same migration.
fn deserialize_scene_versioned(json: &str) -> Result<VersionedSceneDocument, FormatError> {
    let found = probe_format_and_version(json, SCENE_FORMAT_TAG)?;
    if found == SCENE_SCHEMA_VERSION {
        let document: SceneDto = serde_json::from_str(json).map_err(FormatError::MalformedJson)?;
        return Ok(VersionedSceneDocument {
            document,
            migrated_from_v2: false,
        });
    }
    if found == SCENE_SCHEMA_VERSION_V2 {
        let legacy: LegacySceneDtoV2 =
            serde_json::from_str(json).map_err(FormatError::MalformedJson)?;
        return Ok(VersionedSceneDocument {
            document: legacy.migrated_to_current(),
            migrated_from_v2: true,
        });
    }
    Err(FormatError::UnsupportedVersion {
        found,
        supported: SUPPORTED_SCENE_VERSIONS_DESCRIPTION,
    })
}

fn validate_migrated_v2_cache(document: &SceneDto) -> Result<(), FormatError> {
    validate_scene_cache_with_algorithm(
        document,
        FINGERPRINT_ALGORITHM_V1,
        compute_scene_fingerprint_v1_for_migration(document),
    )
    .map_err(FormatError::Validation)
}

/// Promote a cache only after it has been proved valid under the exact legacy
/// v1 fingerprint contract. Because v2 scenes were gas-phase-only, adding the
/// explicit gas-phase marker does not change the analysis input; recomputing
/// the v2 fingerprint is therefore format migration, not cache fabrication.
fn promote_valid_migrated_v2_cache(document: &mut SceneDto) {
    let fingerprint = format_fingerprint(compute_scene_fingerprint(document));
    if let Some(cache) = document.bond_analysis_cache.as_mut() {
        cache.fingerprint_algorithm = FINGERPRINT_ALGORITHM.to_owned();
        cache.fingerprint = fingerprint;
    }
}

/// Parse and fully validate a scene document from JSON text. On success the
/// returned DTO is guaranteed internally consistent. Nothing else is touched.
/// Schema v2 input is migrated exactly once to explicit gas-phase schema v3;
/// schema v1 and all other versions remain unsupported.
///
/// Remember: a scene loaded this way always starts **paused** — see the
/// module-level documentation.
pub fn parse_scene(json: &str) -> Result<SceneDto, FormatError> {
    let VersionedSceneDocument {
        mut document,
        migrated_from_v2,
    } = deserialize_scene_versioned(json)?;

    if migrated_from_v2 {
        validate_scene_authoritative(&document).map_err(FormatError::Validation)?;
        validate_migrated_v2_cache(&document)?;
        promote_valid_migrated_v2_cache(&mut document);
        // Defense in depth: promotion must produce a cache valid under the
        // current algorithm as well. This also validates the none-case cheaply.
        validate_scene_cache(&document).map_err(FormatError::Validation)?;
    } else {
        validate_scene(&document).map_err(FormatError::Validation)?;
    }
    Ok(document)
}

/// Result of the explicit cache-recovering scene parse.
///
/// The document remains fully validated in every authoritative field. If the
/// optional display-only bond-analysis cache was inconsistent, it has been
/// removed from the document and every cache validation issue is preserved in
/// `discarded_cache_issues`. This recovery never repairs or fabricates cache
/// content and never suppresses an authoritative validation failure.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneDocumentOutcome {
    document: SceneDto,
    discarded_cache_issues: Vec<ValidationIssue>,
}

impl SceneDocumentOutcome {
    fn new(document: SceneDto, discarded_cache_issues: Vec<ValidationIssue>) -> Self {
        Self {
            document,
            discarded_cache_issues,
        }
    }

    /// Scene document with any defective display cache removed.
    pub const fn document(&self) -> &SceneDto {
        &self.document
    }

    /// Cache-validation issues that caused the disposable cache to be dropped.
    pub fn discarded_cache_issues(&self) -> &[ValidationIssue] {
        &self.discarded_cache_issues
    }

    /// Consume the outcome into its document and cache-recovery warnings.
    pub fn into_parts(self) -> (SceneDto, Vec<ValidationIssue>) {
        (self.document, self.discarded_cache_issues)
    }
}

/// Parse a scene document while recovering from defects confined to the
/// disposable display-only bond-analysis cache.
///
/// Authoritative validation remains strict: malformed JSON, unsupported
/// versions, invalid atoms/electronic state/settings/provenance, and every
/// other non-cache inconsistency still fail the parse exactly as
/// [`parse_scene`] does. A semantically invalid cache is dropped and reported
/// because it is derived, disposable display data; type-malformed cache JSON
/// still fails deserialization before this recovery can distinguish it from
/// document corruption.
pub fn parse_scene_recovering_display_cache(
    json: &str,
) -> Result<SceneDocumentOutcome, FormatError> {
    let VersionedSceneDocument {
        mut document,
        migrated_from_v2,
    } = deserialize_scene_versioned(json)?;
    validate_scene_authoritative(&document).map_err(FormatError::Validation)?;

    let mut discarded_cache_issues = Vec::new();
    if document.bond_analysis_cache.is_some() {
        let cache_validation = if migrated_from_v2 {
            validate_migrated_v2_cache(&document)
        } else {
            validate_scene_cache(&document).map_err(FormatError::Validation)
        };
        match cache_validation {
            Ok(()) if migrated_from_v2 => {
                promote_valid_migrated_v2_cache(&mut document);
                debug_assert!(
                    validate_scene_cache(&document).is_ok(),
                    "a proven legacy-valid cache must remain valid after fingerprint migration"
                );
            }
            Ok(()) => {}
            Err(FormatError::Validation(errors)) => {
                discarded_cache_issues = errors.into_issues();
                document.bond_analysis_cache = None;
            }
            Err(other) => return Err(other),
        }
    }

    Ok(SceneDocumentOutcome::new(document, discarded_cache_issues))
}

/// Serialize validated application preferences to canonical JSON text.
pub fn serialize_preferences(prefs: &AppPreferencesDto) -> Result<String, FormatError> {
    serialize_document(prefs, validate_preferences)
}

/// The exact legacy display-toggle shape shared by schema versions 1, 2 and
/// 3: the implemented visualization toggles those versions could record.
/// Version 4 adds `show_bond_orders`, which none of these versions could
/// express; migration therefore fills it with `false` — the same value a
/// fresh install defaults to — rather than inventing user intent.
///
/// `deny_unknown_fields` is load-bearing here exactly as it is for the
/// current shape: a legacy-labeled file that already carries
/// `show_bond_orders` was written by a writer that added the field without
/// bumping the version, and must surface as malformed rather than being
/// silently reinterpreted.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyDisplayPreferencesDto {
    show_bonds: bool,
    color_bonds: bool,
    show_atom_labels: bool,
    show_charge_labels: bool,
}

impl LegacyDisplayPreferencesDto {
    /// Migrate legacy display toggles to the current shape. Every recorded
    /// value carries over unchanged; the only added information is
    /// `show_bond_orders`, which legacy versions could not represent. It is
    /// filled with the documented default (`false`, matching
    /// [`DisplayPreferencesDto::default`]) — not a reinterpretation of
    /// anything in the file, but the same value a fresh install would have
    /// chosen, so the migration invents no user intent.
    fn migrated_to_current(self) -> DisplayPreferencesDto {
        let current_defaults = DisplayPreferencesDto::default();
        debug_assert!(!current_defaults.show_bond_orders);
        DisplayPreferencesDto {
            show_bonds: self.show_bonds,
            color_bonds: self.color_bonds,
            show_bond_orders: current_defaults.show_bond_orders,
            show_atom_labels: self.show_atom_labels,
            show_charge_labels: self.show_charge_labels,
        }
    }
}

/// The exact schema-version-1 preferences document shape, retained solely so
/// the load pipeline can migrate honest v1 files. Version 1 is version 2
/// minus `quantum_backend`: backend selection did not exist yet, so a v1 file
/// carries no backend information whatsoever.
///
/// `deny_unknown_fields` is load-bearing here exactly as it is for the
/// current schema: a corrupt or hand-edited "v1" file — extra keys,
/// misspelled keys, or a `quantum_backend` field a writer added without
/// bumping the version — must surface as malformed JSON rather than being
/// silently reinterpreted into a plausible-looking document.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyPreferencesDtoV1 {
    format: String,
    schema_version: i64,
    periodic_table_panel_open: bool,
    inspector_panel_open: bool,
    guidance_dismissed: bool,
    display: LegacyDisplayPreferencesDto,
}

impl LegacyPreferencesDtoV1 {
    /// Migrate a fully parsed v1 document to the current schema. Every
    /// recorded value carries over unchanged; the only added information is
    /// `quantum_backend`, which v1 could not represent. It is filled with the
    /// documented initial default ([`DEFAULT_QUANTUM_BACKEND`], PySCF per the
    /// owner's decision to evaluate it first) — not a reinterpretation of
    /// anything in the file, but the same value a fresh install would have
    /// chosen, so the migration invents no user intent.
    fn migrated_to_current(self) -> AppPreferencesDto {
        // The version probe selected this migration precisely because the
        // document declared schema version 1; anything else reaching this
        // point is an implementation error in the parse pipeline.
        debug_assert_eq!(self.schema_version, PREFERENCES_SCHEMA_VERSION_V1);
        AppPreferencesDto {
            format: self.format,
            schema_version: PREFERENCES_SCHEMA_VERSION,
            periodic_table_panel_open: self.periodic_table_panel_open,
            inspector_panel_open: self.inspector_panel_open,
            guidance_dismissed: self.guidance_dismissed,
            startup_notice_dismissed: false,
            quantum_backend: DEFAULT_QUANTUM_BACKEND.to_owned(),
            xtb_electronic_temperature_override_kelvin: None,
            display: self.display.migrated_to_current(),
        }
    }
}

/// The exact schema-version-2 preferences document shape, retained solely so
/// the load pipeline can migrate honest v2 files. Version 2 is version 3 minus
/// `xtb_electronic_temperature_override_kelvin`: explicit xTB electronic
/// temperature configuration did not exist yet. Unknown or misspelled fields
/// remain malformed rather than migration input.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyPreferencesDtoV2 {
    format: String,
    schema_version: i64,
    periodic_table_panel_open: bool,
    inspector_panel_open: bool,
    guidance_dismissed: bool,
    quantum_backend: String,
    display: LegacyDisplayPreferencesDto,
}

impl LegacyPreferencesDtoV2 {
    /// Migrate a fully parsed v2 document to the current schema. Every
    /// recorded value carries over unchanged. The added override is `None`,
    /// preserving the historical invocation in which no `--etemp` flag was
    /// supplied; this invents no user intent and does not silently turn the
    /// documented effective default into an explicit override.
    fn migrated_to_current(self) -> AppPreferencesDto {
        debug_assert_eq!(self.schema_version, PREFERENCES_SCHEMA_VERSION_V2);
        AppPreferencesDto {
            format: self.format,
            schema_version: PREFERENCES_SCHEMA_VERSION,
            periodic_table_panel_open: self.periodic_table_panel_open,
            inspector_panel_open: self.inspector_panel_open,
            guidance_dismissed: self.guidance_dismissed,
            startup_notice_dismissed: false,
            quantum_backend: self.quantum_backend,
            xtb_electronic_temperature_override_kelvin: None,
            display: self.display.migrated_to_current(),
        }
    }
}

/// The exact schema-version-3 preferences document shape, retained solely so
/// the load pipeline can migrate honest v3 files. Version 3 is version 4 minus
/// the display `show_bond_orders` toggle: numeric bond-order viewport labels
/// did not exist yet. Unknown or misspelled fields remain malformed rather
/// than migration input.
///
/// Deserialization is custom for the same strictness reason as the current
/// schema: in version 3 the xTB temperature key itself is required, and only
/// an explicit JSON `null` means "no `--etemp` flag". A missing, misspelled
/// or wrongly typed key is structural corruption, not migration input.
#[derive(Debug)]
struct LegacyPreferencesDtoV3 {
    format: String,
    schema_version: i64,
    periodic_table_panel_open: bool,
    inspector_panel_open: bool,
    guidance_dismissed: bool,
    quantum_backend: String,
    xtb_electronic_temperature_override_kelvin: Option<f64>,
    display: LegacyDisplayPreferencesDto,
}

impl<'de> serde::Deserialize<'de> for LegacyPreferencesDtoV3 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawLegacyPreferencesDtoV3 {
            format: String,
            schema_version: i64,
            periodic_table_panel_open: bool,
            inspector_panel_open: bool,
            guidance_dismissed: bool,
            quantum_backend: String,
            xtb_electronic_temperature_override_kelvin: serde_json::Value,
            display: LegacyDisplayPreferencesDto,
        }

        let raw = RawLegacyPreferencesDtoV3::deserialize(deserializer)?;
        let xtb_temperature =
            xtb_temperature_from_json_value(raw.xtb_electronic_temperature_override_kelvin)
                .map_err(serde::de::Error::custom)?;
        Ok(Self {
            format: raw.format,
            schema_version: raw.schema_version,
            periodic_table_panel_open: raw.periodic_table_panel_open,
            inspector_panel_open: raw.inspector_panel_open,
            guidance_dismissed: raw.guidance_dismissed,
            quantum_backend: raw.quantum_backend,
            xtb_electronic_temperature_override_kelvin: xtb_temperature,
            display: raw.display,
        })
    }
}

impl LegacyPreferencesDtoV3 {
    /// Migrate a fully parsed v3 document to the current schema. Every
    /// recorded value — including the exact xTB temperature override
    /// provenance — carries over unchanged. The only added information is
    /// `show_bond_orders`, which v3 could not represent; it is filled with the
    /// documented default rather than a reinterpretation of file content.
    fn migrated_to_current(self) -> AppPreferencesDto {
        debug_assert_eq!(self.schema_version, PREFERENCES_SCHEMA_VERSION_V3);
        AppPreferencesDto {
            format: self.format,
            schema_version: PREFERENCES_SCHEMA_VERSION,
            periodic_table_panel_open: self.periodic_table_panel_open,
            inspector_panel_open: self.inspector_panel_open,
            guidance_dismissed: self.guidance_dismissed,
            startup_notice_dismissed: false,
            quantum_backend: self.quantum_backend,
            xtb_electronic_temperature_override_kelvin: self
                .xtb_electronic_temperature_override_kelvin,
            display: self.display.migrated_to_current(),
        }
    }
}

/// Strict version-4 shape, before the startup notice preference existed.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyPreferencesDtoV4 {
    format: String,
    schema_version: i64,
    periodic_table_panel_open: bool,
    inspector_panel_open: bool,
    guidance_dismissed: bool,
    quantum_backend: String,
    xtb_electronic_temperature_override_kelvin: serde_json::Value,
    display: DisplayPreferencesDto,
}

impl LegacyPreferencesDtoV4 {
    fn migrated_to_current(self) -> Result<AppPreferencesDto, serde_json::Error> {
        debug_assert_eq!(self.schema_version, PREFERENCES_SCHEMA_VERSION_V4);
        let temperature =
            xtb_temperature_from_json_value(self.xtb_electronic_temperature_override_kelvin)
                .map_err(<serde_json::Error as serde::de::Error>::custom)?;
        Ok(AppPreferencesDto {
            format: self.format,
            schema_version: PREFERENCES_SCHEMA_VERSION,
            periodic_table_panel_open: self.periodic_table_panel_open,
            inspector_panel_open: self.inspector_panel_open,
            guidance_dismissed: self.guidance_dismissed,
            startup_notice_dismissed: false,
            quantum_backend: self.quantum_backend,
            xtb_electronic_temperature_override_kelvin: temperature,
            display: self.display,
        })
    }
}

/// Parse and validate application preferences from JSON text.
///
/// Version negotiation is honest in both directions:
///
/// - schema version 5 (the only version this build writes) is deserialized
///   and validated directly;
/// - schema versions 1, 2, 3 and 4 are deserialized against their exact legacy
///   shapes and migrated to the current version; corrupt legacy JSON fails
///   precisely as malformed rather than being silently reinterpreted;
/// - any other version is [`FormatError::UnsupportedVersion`], decided before
///   full deserialization so even unparseable future shapes report the
///   version problem rather than a confusing structural one.
pub fn parse_preferences(json: &str) -> Result<AppPreferencesDto, FormatError> {
    let found = probe_format_and_version(json, PREFERENCES_FORMAT_TAG)?;
    if found == PREFERENCES_SCHEMA_VERSION {
        let document: AppPreferencesDto =
            serde_json::from_str(json).map_err(FormatError::MalformedJson)?;
        validate_preferences(&document).map_err(FormatError::Validation)?;
        Ok(document)
    } else if found == PREFERENCES_SCHEMA_VERSION_V4 {
        let legacy: LegacyPreferencesDtoV4 =
            serde_json::from_str(json).map_err(FormatError::MalformedJson)?;
        let document = legacy
            .migrated_to_current()
            .map_err(FormatError::MalformedJson)?;
        validate_preferences(&document).map_err(FormatError::Validation)?;
        Ok(document)
    } else if found == PREFERENCES_SCHEMA_VERSION_V3 {
        let legacy: LegacyPreferencesDtoV3 =
            serde_json::from_str(json).map_err(FormatError::MalformedJson)?;
        let document = legacy.migrated_to_current();
        validate_preferences(&document).map_err(FormatError::Validation)?;
        Ok(document)
    } else if found == PREFERENCES_SCHEMA_VERSION_V2 {
        let legacy: LegacyPreferencesDtoV2 =
            serde_json::from_str(json).map_err(FormatError::MalformedJson)?;
        let document = legacy.migrated_to_current();
        validate_preferences(&document).map_err(FormatError::Validation)?;
        Ok(document)
    } else if found == PREFERENCES_SCHEMA_VERSION_V1 {
        let legacy: LegacyPreferencesDtoV1 =
            serde_json::from_str(json).map_err(FormatError::MalformedJson)?;
        let document = legacy.migrated_to_current();
        validate_preferences(&document).map_err(FormatError::Validation)?;
        Ok(document)
    } else {
        Err(FormatError::UnsupportedVersion {
            found,
            supported: "schema version 1, 2, 3, 4 or 5",
        })
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Bound the number of exclusive-create attempts. Retries make ordinary stale
/// or racing candidates harmless, but an unbounded scan would let a hostile or
/// pathologically filled directory keep a save looping forever. Exceeding this
/// small bound is reported as a safe create failure instead.
const MAX_TEMP_CREATE_ATTEMPTS: u64 = 64;

/// Test-only visibility for the exhaustion test, which must pre-occupy exactly
/// as many candidates as the implementation tries; production code outside
/// this module cannot depend on the bound.
#[cfg(test)]
pub(crate) const MAX_TEMP_CREATE_ATTEMPTS_FOR_TEST: u64 = MAX_TEMP_CREATE_ATTEMPTS;

/// Build a collision-resistant temporary file name inside the target file's
/// directory. The `.` prefix keeps it out of the way on Unix-ish file
/// browsers; PID + counter + target name make collisions between concurrent
/// saves (within or across processes) unlikely. Collision safety does not
/// depend on the name being unique, though: creation is exclusive, so even a
/// deliberate or stale collision is never truncated.
///
/// The counter is a parameter so tests can inject a chosen starting point and
/// thereby exercise deterministic collisions without relying on the global
/// counter or test scheduling.
fn temp_path_with_counter(target: &Path, counter: u64) -> PathBuf {
    let file_name = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "untitled".to_owned());
    let pid = std::process::id();
    let temp_name = format!(".{file_name}.tmp-{pid}-{counter}");
    target
        .parent()
        .map(|parent| parent.join(&temp_name))
        .unwrap_or_else(|| PathBuf::from(&temp_name))
}

/// Test-only visibility for deterministic collision tests; production code
/// outside this module cannot depend on the temporary naming scheme.
#[cfg(test)]
pub(crate) fn temp_path_with_counter_for_test(target: &Path, counter: u64) -> PathBuf {
    temp_path_with_counter(target, counter)
}

/// Create a new temporary file in `target`'s directory without ever truncating
/// an existing path. Only a successfully created file is returned together
/// with its path; candidates that already existed are left completely alone.
fn create_temp_file(
    target: &Path,
    first_counter: u64,
) -> Result<(fs::File, PathBuf), PersistenceError> {
    let mut attempt = 0;
    loop {
        let counter = first_counter.wrapping_add(attempt);
        let temp_path = temp_path_with_counter(target, counter);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(file) => return Ok((file, temp_path)),
            Err(source) if source.kind() == ErrorKind::AlreadyExists => {
                if attempt + 1 >= MAX_TEMP_CREATE_ATTEMPTS {
                    return Err(PersistenceError::io(
                        "create temporary file without overwriting existing candidates",
                        temp_path,
                        source,
                    ));
                }
            }
            Err(source) => {
                return Err(PersistenceError::io(
                    "create temporary file",
                    temp_path,
                    source,
                ));
            }
        }
        attempt += 1;
    }
}

/// Directory that should be synced after replacing `path` on Unix. Rust
/// represents the parent of a bare relative filename (`"scene.json"`) as the
/// empty path, not as `"."`; opening that empty path always fails, so without
/// normalization the durability hardening silently did nothing for exactly
/// the ordinary relative-path case. Root-like paths have no parent and still
/// return `None`.
#[cfg(unix)]
fn directory_sync_parent(path: &Path) -> Option<&Path> {
    path.parent().map(|parent| {
        if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        }
    })
}

/// Test-only visibility for the relative-path normalization above. This is
/// not part of the production API and exposes no filesystem implementation
/// detail beyond the path selection itself.
#[cfg(all(test, unix))]
pub(crate) fn directory_sync_parent_for_test(path: &Path) -> Option<&Path> {
    directory_sync_parent(path)
}

fn write_temp_bytes(file: &mut fs::File, bytes: &[u8]) -> std::io::Result<()> {
    file.write_all(bytes)
}

fn sync_temp_file(file: &mut fs::File) -> std::io::Result<()> {
    file.sync_all()
}

/// Best-effort owner-only cleanup for the temporary path. The guard also runs
/// during panic unwinding, which the explicit post-error cleanup used alone
/// could not cover. It is not — and cannot be — cleanup after process death:
/// that boundary is documented at the module level rather than hidden here.
struct TempFileCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileCleanupGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Shared implementation for [`atomic_write`], with the I/O operations
/// injectable so tests can deterministically exercise write, sync and
/// replacement failure without relying on platform-specific fault injection.
/// Production callers always pass the trivial std-backed operations above.
fn atomic_write_impl(
    path: &Path,
    bytes: &[u8],
    first_counter: u64,
    write_all: impl FnOnce(&mut fs::File, &[u8]) -> std::io::Result<()>,
    sync_all: impl FnOnce(&mut fs::File) -> std::io::Result<()>,
    replace: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), PersistenceError> {
    // If creation fails, no temporary file belongs to this operation and there
    // is nothing safe to clean up. In particular, colliding candidate paths
    // must not be deleted: they may be user data or another process's temp
    // file.
    let (mut file, temp_path) = create_temp_file(path, first_counter)?;
    let cleanup_guard = TempFileCleanupGuard::new(temp_path.clone());

    // Inner closure so ordinary error exits share one control-flow boundary.
    // The guard above additionally covers panic unwinding; process death
    // remains outside Rust cleanup semantics and is documented as such.
    let write_result = (|| -> Result<(), PersistenceError> {
        write_all(&mut file, bytes)
            .map_err(|source| PersistenceError::io("write temporary file", &temp_path, source))?;
        sync_all(&mut file).map_err(|source| {
            PersistenceError::io("sync temporary file to disk", &temp_path, source)
        })?;
        drop(file);

        // A failure here — including Windows ERROR_ACCESS_DENIED for a
        // directory/read-only target or a restrictive sandbox — must remain a
        // failed save. Removing the target before retrying the rename would
        // destroy the last good copy and is therefore deliberately not a
        // fallback.
        replace(&temp_path, path).map_err(|source| {
            PersistenceError::io("replace existing file atomically", path, source)
        })?;
        Ok(())
    })();

    // An early error return drops the guard, which best-effort removes only
    // the file this operation created. A leftover temp file is ugly but
    // harmless compared to losing the user's original file, and removal can
    // legitimately fail (for example because of antivirus locks on Windows).
    // No collision candidate is ever in scope here: `temp_path` was returned
    // only after exclusive creation succeeded.
    write_result?;

    // Replacement succeeded and therefore consumed/moved the temporary path.
    // Disarm before post-rename directory durability work so a later panic or
    // early return can never delete anything at the old temp name.
    cleanup_guard.disarm();

    // Durability hardening: sync the directory so the rename itself is
    // durable. `std` can open directories for this purpose on Unix only.
    #[cfg(unix)]
    {
        if let Some(parent) = directory_sync_parent(path) {
            if let Ok(dir) = fs::File::open(parent) {
                let _ = dir.sync_all();
            }
        }
    }

    Ok(())
}

/// Write `bytes` to `path` atomically: temporary file in the same directory,
/// flush + sync, then rename over the target. On a failure observed before or
/// during replacement on an ordinary local filesystem, the original target
/// file (if any) is preserved and the temporary file created by this
/// operation is removed best-effort. Crash, power-loss, network-filesystem
/// and platform-specific boundaries are documented at the module level.
fn rename_replacement(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::rename(from, to)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), PersistenceError> {
    let first_counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    atomic_write_impl(
        path,
        bytes,
        first_counter,
        write_temp_bytes,
        sync_temp_file,
        rename_replacement,
    )
}

/// Test-only entry point that makes temporary-name collisions and replacement
/// failures deterministic while still exercising the complete production write
/// pipeline in [`atomic_write_impl`].
#[cfg(test)]
pub(crate) fn atomic_write_for_test(
    path: &Path,
    bytes: &[u8],
    first_counter: u64,
    replace: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), PersistenceError> {
    atomic_write_impl(
        path,
        bytes,
        first_counter,
        write_temp_bytes,
        sync_temp_file,
        replace,
    )
}

/// Test-only entry point for injecting write/sync faults while preserving the
/// production error mapping and cleanup paths. This is cfg(test) so none of
/// the fault injection surface exists in production code.
#[cfg(test)]
pub(crate) fn atomic_write_with_io_injection_for_test(
    path: &Path,
    bytes: &[u8],
    first_counter: u64,
    write_all: impl FnOnce(&mut fs::File, &[u8]) -> std::io::Result<()>,
    sync_all: impl FnOnce(&mut fs::File) -> std::io::Result<()>,
    replace: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), PersistenceError> {
    atomic_write_impl(path, bytes, first_counter, write_all, sync_all, replace)
}

fn write_document(
    path: &Path,
    text_result: Result<String, FormatError>,
) -> Result<(), PersistenceError> {
    let text = text_result.map_err(|source| PersistenceError::content(path, source))?;
    atomic_write(path, text.as_bytes())
}

/// Atomically write pre-serialized UTF-8 text to `path`, replacing any existing
/// file, using the same temporary-file-plus-rename pipeline as the document
/// saves: the target is never truncated in place, and a pre-existing file
/// survives handled pre-replacement and replacement failures under the ordinary
/// local-filesystem semantics documented at the module level. Producing and
/// validating the text is the caller's responsibility; this is the write
/// primitive for serialized content owned outside this module, such as
/// implementation-decision settings snapshots.
pub fn write_text_atomic(path: &Path, text: &str) -> Result<(), PersistenceError> {
    atomic_write(path, text.as_bytes())
}

fn read_document<T>(
    path: &Path,
    parse: fn(&str) -> Result<T, FormatError>,
) -> Result<T, PersistenceError> {
    // Read raw bytes first so that non-UTF-8 content is reported as the
    // content problem it is (a binary/wrong file) rather than masquerading
    // as an I/O failure.
    let bytes = fs::read(path).map_err(|source| PersistenceError::io("read file", path, source))?;
    let text = String::from_utf8(bytes)
        .map_err(|source| PersistenceError::content(path, FormatError::NotUtf8(source)))?;
    parse(&text).map_err(|source| PersistenceError::content(path, source))
}

/// Validate and atomically save a scene document to `path`, replacing any
/// existing file. See the module docs for the exact failure semantics, including
/// crash, power-loss, network-filesystem and platform-specific boundaries.
pub fn save_scene_file(path: &Path, scene: &SceneDto) -> Result<(), PersistenceError> {
    write_document(path, serialize_scene(scene))
}

/// Load and fully validate a scene document from `path` into a **temporary
/// validated DTO**, without touching any caller or application state. The
/// integration layer decides if and when to replace the live scene with the
/// returned document — and must apply it in the **paused** state, see
/// [`crate::persistence::LOADED_SCENE_STARTS_PAUSED`].
///
/// Any failure (missing file, malformed or truncated JSON, wrong document
/// kind, unsupported schema version, validation problems) is reported with a
/// structured error and inherently leaves the current scene intact.
pub fn load_scene_file(path: &Path) -> Result<SceneDto, PersistenceError> {
    read_document(path, parse_scene)
}

/// Load a scene using the explicit display-cache recovery policy described by
/// [`parse_scene_recovering_display_cache`]. The returned document is newly
/// constructed and no caller state is mutated, exactly as for
/// [`load_scene_file`].
pub fn load_scene_file_recovering_display_cache(
    path: &Path,
) -> Result<SceneDocumentOutcome, PersistenceError> {
    read_document(path, parse_scene_recovering_display_cache)
}

/// Validate and atomically save application preferences to `path`.
pub fn save_preferences_file(
    path: &Path,
    prefs: &AppPreferencesDto,
) -> Result<(), PersistenceError> {
    write_document(path, serialize_preferences(prefs))
}

/// Load and validate application preferences from `path`. Preferences are
/// non-critical: applications will typically fall back to defaults when this
/// returns an error, which is application policy outside this module.
pub fn load_preferences_file(path: &Path) -> Result<AppPreferencesDto, PersistenceError> {
    read_document(path, parse_preferences)
}
