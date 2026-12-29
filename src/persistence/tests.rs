//! Integration-style tests for the persistence layer: round trips, malformed
//! and corrupt input, validation matrices, cache consistency and write-path
//! failure semantics.
//!
//! These tests live inside `src/persistence` (rather than the top-level
//! `tests/` directory) because this module is self-contained and must not
//! depend on the rest of the crate — they exercise only the public API of
//! this module plus `serde_json`/`std`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::persistence::LOADED_SCENE_STARTS_PAUSED;
use crate::persistence::error::{FormatError, PersistenceError};
use crate::persistence::fingerprint::{compute_scene_fingerprint, format_fingerprint};
use crate::persistence::io::{
    SceneDocumentOutcome, load_preferences_file, load_scene_file,
    load_scene_file_recovering_display_cache, parse_preferences, parse_scene,
    parse_scene_recovering_display_cache, save_preferences_file, save_scene_file,
    serialize_preferences, serialize_scene, write_text_atomic,
};
use crate::persistence::preferences::{
    AppPreferencesDto, DEFAULT_QUANTUM_BACKEND, PREFERENCES_FORMAT_TAG, PREFERENCES_SCHEMA_VERSION,
    QUANTUM_BACKEND_PYSCF, QUANTUM_BACKEND_TBLITE, QUANTUM_BACKEND_XTB, VALID_QUANTUM_BACKENDS,
};
use crate::persistence::scene::*;
use crate::persistence::validate::{
    ValidationErrors, ValidationIssue, ValidationIssueKind, validate_preferences, validate_scene,
    validate_scene_authoritative, validate_scene_cache,
};

type JsonValueMutation = fn(&mut serde_json::Value);

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

/// Lowest mathematically valid fragment multiplicity for an input electron
/// count: singlet for even counts, doublet for odd counts. Like the production
/// automatic choice, this is not a ground-state claim.
fn lowest_valid_input_multiplicity(electron_count: i64) -> i64 {
    if electron_count % 2 == 0 { 1 } else { 2 }
}

fn atom(id: i64, z: i64, n: i64, x: f64, y: f64, zpos: f64) -> AtomDto {
    atom_with_input(
        id,
        z,
        n,
        z,
        lowest_valid_input_multiplicity(z),
        Vec3Dto { x, y, z: zpos },
    )
}

fn atom_with_input(
    id: i64,
    z: i64,
    n: i64,
    input_electron_count: i64,
    input_multiplicity: i64,
    position: Vec3Dto,
) -> AtomDto {
    AtomDto {
        id,
        proton_count: z,
        neutron_count: n,
        input_electron_count,
        input_multiplicity,
        position_angstrom: position,
        velocity_angstrom_per_fs: Vec3Dto::ZERO,
    }
}

/// Move the test scene's configured input electrons onto the first atom and
/// use automatic fragment multiplicities. The distribution is intentionally
/// arbitrary — persistence validation checks the exact sum, not chemical
/// plausibility — and lets electronic-state tests vary the total freely.
fn concentrate_input_electrons(scene: &mut SceneDto, total: i64) {
    let mut first = true;
    for atom in &mut scene.atoms {
        let count = if first { total } else { 0 };
        atom.input_electron_count = count;
        atom.input_multiplicity = lowest_valid_input_multiplicity(count);
        first = false;
    }
}

/// A valid water-like three-atom scene with the thermostat off and no cache.
fn base_scene() -> SceneDto {
    SceneDto {
        format: SCENE_FORMAT_TAG.to_owned(),
        schema_version: SCENE_SCHEMA_VERSION,
        next_atom_id: 4,
        calculation_generation: 7,
        atoms: vec![
            atom(1, 8, 8, 0.000, 0.000, 0.1173),
            atom(2, 1, 0, 0.000, 0.7572, -0.4692),
            atom(3, 1, 0, 0.000, -0.7572, -0.4692),
        ],
        electronic_state: ElectronicStateDto {
            total_electron_count: 10,
            total_multiplicity: 1,
        },
        solvation: SolvationEnvironmentDto::GasPhase,
        random: RandomStateDto {
            seed: 0x5eed_5eed_5eed_5eed,
            generator: GeneratorStateDto {
                algorithm: "xoshiro256starstar".to_owned(),
                state_words: vec![
                    0x0123_4567_89ab_cdef,
                    0xfeed_face_dead_beef,
                    0x0f0f_0f0f_0f0f_0f0f,
                    0xaaaa_bbbb_cccc_dddd,
                ],
            },
        },
        method: MethodInfoDto {
            backend: None,
            backend_version: None,
            method_name: None,
            method_version: None,
            periodic_table_data_version: Some("reference-data-2026.1".to_owned()),
        },
        simulation_time_fs: 1250.5,
        timestep_fs: DEFAULT_TIMESTEP_FS,
        thermostat: ThermostatDto::Off,
        settings: SceneSettingsDto {
            requested_speed: 1.0,
            bond_analysis: BondAnalysisSettingsDto::default(),
        },
        bond_analysis_cache: None,
    }
}

/// A configured hydroxide-ion-like input scene: oxygen carries the extra
/// input electron (O input charge -1) while hydrogen is neutral. The total
/// authoritative electronic state is ten electrons, singlet. Per-fragment
/// doublet metadata is input intent only; it is not an imposed fragment spin.
fn hydroxide_ion_scene() -> SceneDto {
    let mut scene = base_scene();
    scene.next_atom_id = 3;
    scene.atoms = vec![
        atom_with_input(
            1,
            8,
            8,
            9,
            2,
            Vec3Dto {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        ),
        atom_with_input(
            2,
            1,
            0,
            1,
            2,
            Vec3Dto {
                x: 0.0,
                y: 0.0,
                z: 0.96,
            },
        ),
    ];
    scene.electronic_state = ElectronicStateDto {
        total_electron_count: 10,
        total_multiplicity: 1,
    };
    scene
}

/// Attach a correctly formed cache (right generation, right fingerprint) to
/// the scene; bond pairs reference real atoms.
fn attach_valid_cache(scene: &mut SceneDto) {
    attach_valid_cache_with_bonds(
        scene,
        vec![
            CachedBondDto {
                atom_a: 1,
                atom_b: 2,
                bond_order: 0.92,
            },
            CachedBondDto {
                atom_a: 1,
                atom_b: 3,
                bond_order: 0.91,
            },
        ],
    );
}

fn attach_valid_cache_with_bonds(scene: &mut SceneDto, bonds: Vec<CachedBondDto>) {
    let generation = scene.calculation_generation;
    let fingerprint = format_fingerprint(compute_scene_fingerprint(scene));
    scene.bond_analysis_cache = Some(BondAnalysisCacheDto {
        generation,
        fingerprint_algorithm: crate::persistence::fingerprint::FINGERPRINT_ALGORITHM.to_owned(),
        fingerprint,
        bonds,
    });
}

// ---------------------------------------------------------------------------
// JSON manipulation helpers
// ---------------------------------------------------------------------------

fn scene_json_value(scene: &SceneDto) -> serde_json::Value {
    serde_json::to_value(scene).expect("scene DTOs are plain data")
}

fn value_to_text(value: &serde_json::Value) -> String {
    serde_json::to_string_pretty(value).unwrap()
}

fn mutate(scene: &SceneDto, edit: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut value = scene_json_value(scene);
    edit(&mut value);
    value_to_text(&value)
}

fn prefs_json_value(prefs: &AppPreferencesDto) -> serde_json::Value {
    serde_json::to_value(prefs).expect("preferences DTOs are plain data")
}

#[test]
fn startup_notice_preference_round_trips_and_v4_migrates() {
    let mut prefs = AppPreferencesDto::new_defaults();
    assert!(!prefs.startup_notice_dismissed);
    prefs.startup_notice_dismissed = true;
    let saved = serialize_preferences(&prefs).unwrap();
    assert!(parse_preferences(&saved).unwrap().startup_notice_dismissed);

    let mut v4 = prefs_json_value(&prefs);
    v4["schema_version"] = serde_json::json!(4);
    v4.as_object_mut()
        .unwrap()
        .remove("startup_notice_dismissed");
    let v4_text = value_to_text(&v4);
    let duplicated = v4_text.replace(
        "\"guidance_dismissed\": false,",
        "\"guidance_dismissed\": false, \"guidance_dismissed\": false,",
    );
    assert!(matches!(
        parse_preferences(&duplicated),
        Err(FormatError::MalformedJson(_))
    ));
    let migrated = parse_preferences(&v4_text).unwrap();
    assert!(!migrated.startup_notice_dismissed);
    assert_eq!(migrated.schema_version, PREFERENCES_SCHEMA_VERSION);

    v4["startup_notice_dismissed"] = serde_json::json!(true);
    assert!(matches!(
        parse_preferences(&value_to_text(&v4)),
        Err(FormatError::MalformedJson(_))
    ));
}

fn mutate_prefs(prefs: &AppPreferencesDto, edit: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut value = prefs_json_value(prefs);
    edit(&mut value);
    value_to_text(&value)
}

/// Removes the version-4-only display toggle from a serialized current-schema
/// preferences value. Schema versions 1, 2 and 3 all share the same legacy
/// display shape, which predates numeric bond-order labels entirely; a
/// faithful legacy fixture must not carry the anachronistic key.
fn strip_v4_display_toggle(value: &mut serde_json::Value) {
    value
        .as_object_mut()
        .unwrap()
        .remove("startup_notice_dismissed");
    if let Some(display) = value
        .get_mut("display")
        .and_then(serde_json::Value::as_object_mut)
    {
        display.remove("show_bond_orders");
    }
}

/// Faithful schema-version-1 preferences JSON. The v1 shape predates backend
/// selection and xTB numerical configuration entirely.
fn v1_prefs_text(prefs: &AppPreferencesDto) -> String {
    mutate_prefs(prefs, |v| {
        v["schema_version"] = serde_json::json!(1);
        let object = v.as_object_mut().unwrap();
        object.remove("quantum_backend");
        object.remove("xtb_electronic_temperature_override_kelvin");
        strip_v4_display_toggle(v);
    })
}

/// Faithful schema-version-2 preferences JSON: version 3 minus the explicit
/// xTB electronic-temperature override.
fn v2_prefs_text(prefs: &AppPreferencesDto) -> String {
    mutate_prefs(prefs, |v| {
        v["schema_version"] = serde_json::json!(2);
        v.as_object_mut()
            .unwrap()
            .remove("xtb_electronic_temperature_override_kelvin");
        strip_v4_display_toggle(v);
    })
}

/// Faithful schema-version-3 preferences JSON: version 4 minus the
/// `show_bond_orders` display toggle. Everything else — including the exact
/// xTB electronic-temperature override provenance — is preserved.
fn v3_prefs_text(prefs: &AppPreferencesDto) -> String {
    mutate_prefs(prefs, |v| {
        v["schema_version"] = serde_json::json!(3);
        strip_v4_display_toggle(v);
    })
}

/// Faithful schema-version-2 scene JSON: schema 3 minus the solvation field.
fn v2_scene_text(scene: &SceneDto) -> String {
    mutate(scene, |v| {
        v["schema_version"] = serde_json::json!(2);
        v.as_object_mut().unwrap().remove("solvation");
    })
}

// ---------------------------------------------------------------------------
// Error assertion helpers
// ---------------------------------------------------------------------------

fn expect_validation(err: FormatError) -> ValidationErrors {
    match err {
        FormatError::Validation(errors) => errors,
        other => panic!("expected a validation error, got: {other:?}"),
    }
}

fn expect_kinds(err: FormatError) -> Vec<ValidationIssueKind> {
    expect_validation(err)
        .issues
        .iter()
        .map(|issue| issue.kind)
        .collect()
}

fn file_content_error(err: PersistenceError) -> FormatError {
    match err {
        PersistenceError::Content { source, .. } => source,
        other => panic!("expected a content error, got: {other:?}"),
    }
}

fn assert_has_kind(errors: &ValidationErrors, kind: ValidationIssueKind) {
    assert!(
        errors.of_kind(kind).next().is_some(),
        "expected an issue of kind {kind:?}, got: {:?}",
        errors.issues
    );
}

// ===========================================================================
// Exact localized structural error text and source-chain regressions
// ===========================================================================
//
// These fixtures intentionally construct the error variants directly. The
// hard-coded expected strings are the byte-for-byte default en-US output that
// the pre-Fluent thiserror implementations produced; diagnostic payloads are
// deliberately simple and deterministic so a failure localizes the structural
// prose rather than an upstream parser or validator wording change.

fn malformed_json_fixture() -> serde_json::Error {
    serde_json::from_str::<serde_json::Value>("{")
        .expect_err("a bare opening brace is malformed JSON")
}

fn not_utf8_fixture() -> std::string::FromUtf8Error {
    String::from_utf8(vec![0xff]).expect_err("0xff is not valid UTF-8")
}

fn multiline_validation_fixture() -> ValidationErrors {
    ValidationErrors {
        issues: vec![
            ValidationIssue {
                path: "atoms[1].id".to_owned(),
                kind: ValidationIssueKind::DuplicateAtomId,
                message: "atom id 1 is used by more than one atom".to_owned(),
            },
            ValidationIssue {
                path: "timestep_fs".to_owned(),
                kind: ValidationIssueKind::InvalidTimestep,
                message: "timestep must be positive, got -1".to_owned(),
            },
        ],
    }
}

fn assert_format_error_source_is_empty(error: &FormatError) {
    assert!(
        std::error::Error::source(error).is_none(),
        "FormatError tuple payloads were display data rather than Error::source links in the legacy derive: {error:?}"
    );
}

#[test]
fn format_error_malformed_json_display_matches_default_english_exactly() {
    let serde_error = malformed_json_fixture();
    assert_eq!(
        serde_error.to_string(),
        "EOF while parsing an object at line 1 column 1",
        "serde_json payload changed; audit the exact localized wrapper regression"
    );
    let error = FormatError::MalformedJson(serde_error);
    assert_eq!(
        error.to_string(),
        "malformed JSON: EOF while parsing an object at line 1 column 1"
    );
    assert_format_error_source_is_empty(&error);
}

#[test]
fn format_error_wrong_format_display_matches_default_english_exactly() {
    let error = FormatError::WrongFormat {
        expected: "interactive-qc-scene",
        details: "its `format` field is \"interactive-qc-preferences\", not \"interactive-qc-scene\" — detail payload"
            .to_owned(),
    };
    assert_eq!(
        error.to_string(),
        "not a document of type interactive-qc-scene: its `format` field is \"interactive-qc-preferences\", not \"interactive-qc-scene\" — detail payload"
    );
    assert_format_error_source_is_empty(&error);
}

#[test]
fn format_error_unsupported_version_display_matches_default_english_exactly() {
    let error = FormatError::UnsupportedVersion {
        found: 3,
        supported: "schema version 2 only",
    };
    assert_eq!(
        error.to_string(),
        "unsupported schema version 3; this build reads schema version 2 only. Do not edit the file to force it open: version incompatibility is reported rather than silently reinterpreted"
    );
    assert_format_error_source_is_empty(&error);
}

#[test]
fn format_error_not_utf8_display_matches_default_english_exactly() {
    let utf8_error = not_utf8_fixture();
    assert_eq!(
        utf8_error.to_string(),
        "invalid utf-8 sequence of 1 bytes from index 0",
        "std UTF-8 payload changed; audit the exact localized wrapper regression"
    );
    let error = FormatError::NotUtf8(utf8_error);
    assert_eq!(
        error.to_string(),
        "not valid UTF-8 text (invalid utf-8 sequence of 1 bytes from index 0); documents written by this application are UTF-8 JSON, so this is probably a binary file or belongs to another application"
    );
    assert_format_error_source_is_empty(&error);
}

#[test]
fn format_error_validation_display_preserves_multiline_structure_exactly() {
    let error = FormatError::Validation(multiline_validation_fixture());
    let expected = concat!(
        "validation failed:\n",
        "2 validation problems detected:\n",
        "  1. atoms[1].id: atom id 1 is used by more than one atom\n",
        "  2. timestep_fs: timestep must be positive, got -1\n",
    );
    assert_eq!(error.to_string(), expected);
    assert!(
        error.to_string().ends_with('\n'),
        "the validation payload's trailing newline is part of the legacy byte contract"
    );
    assert_format_error_source_is_empty(&error);
}

#[test]
fn every_format_error_variant_has_an_empty_error_source_as_before() {
    for error in [
        FormatError::MalformedJson(malformed_json_fixture()),
        FormatError::WrongFormat {
            expected: "interactive-qc-scene",
            details: "detail payload".to_owned(),
        },
        FormatError::UnsupportedVersion {
            found: 99,
            supported: "schema version 2 only",
        },
        FormatError::NotUtf8(not_utf8_fixture()),
        FormatError::Validation(multiline_validation_fixture()),
    ] {
        assert_format_error_source_is_empty(&error);
    }
}

#[test]
fn persistence_io_error_display_matches_default_english_and_wraps_path_exactly() {
    let path = PathBuf::from("scene dir/scène `final`.json");
    let error = PersistenceError::io(
        "read file",
        path,
        std::io::Error::new(std::io::ErrorKind::NotFound, "injected missing file"),
    );
    assert_eq!(
        error.to_string(),
        "I/O error while attempting to read file `scene dir/scène `final`.json`: injected missing file"
    );
}

#[test]
fn persistence_content_error_display_preserves_multiline_validation_and_path_exactly() {
    let error = PersistenceError::content(
        PathBuf::from("scenes/corrupt `scene`.json"),
        FormatError::Validation(multiline_validation_fixture()),
    );
    let expected = concat!(
        "invalid content in `scenes/corrupt `scene`.json`: validation failed:\n",
        "2 validation problems detected:\n",
        "  1. atoms[1].id: atom id 1 is used by more than one atom\n",
        "  2. timestep_fs: timestep must be positive, got -1\n",
    );
    assert_eq!(error.to_string(), expected);
}

#[test]
fn persistence_error_sources_match_the_legacy_thiserror_chains() {
    let io_error = PersistenceError::io(
        "replace existing file atomically",
        PathBuf::from("scene.json"),
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "injected replacement failure",
        ),
    );
    let io_source = std::error::Error::source(&io_error)
        .expect("the named io source field was and remains the first source-chain link");
    let io_source = io_source
        .downcast_ref::<std::io::Error>()
        .expect("the Io source must remain the original std::io::Error");
    assert_eq!(io_source.kind(), std::io::ErrorKind::PermissionDenied);
    assert_eq!(io_source.to_string(), "injected replacement failure");

    let content_error = PersistenceError::content(
        PathBuf::from("scene.json"),
        FormatError::Validation(multiline_validation_fixture()),
    );
    let content_source = std::error::Error::source(&content_error)
        .expect("the named content source field was and remains the first source-chain link");
    let format_error = content_source
        .downcast_ref::<FormatError>()
        .expect("the Content source must remain the original FormatError");
    assert!(
        matches!(format_error, FormatError::Validation(_)),
        "unexpected FormatError source variant: {format_error:?}"
    );
    assert_format_error_source_is_empty(format_error);
}

#[test]
fn real_os_io_payload_keeps_stable_structure_without_platform_exact_text() {
    let dir = TestDir::new("missing-os-payload");
    let path = dir.file("absent `scene`.json");
    let error = load_scene_file(&path).unwrap_err();
    let rendered = error.to_string();
    let expected_prefix = format!(
        "I/O error while attempting to read file `{}`: ",
        path.display()
    );
    assert!(
        rendered.starts_with(&expected_prefix),
        "stable localized/path structure changed: {rendered}"
    );
    let os_payload = &rendered[expected_prefix.len()..];
    assert!(
        !os_payload.is_empty(),
        "the platform OS error payload must remain after the stable prefix: {rendered}"
    );

    match error {
        PersistenceError::Io {
            operation,
            path: error_path,
            source,
        } => {
            assert_eq!(operation, "read file");
            assert_eq!(error_path, path);
            assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
        }
        other => panic!("expected Io error, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Temp directory management (std-only; no tempfile crate available)
// ---------------------------------------------------------------------------

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let unique = format!(
            "interactive-qc-persist-test-{tag}-{}-{nanos}-{}",
            std::process::id(),
            DIR_COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).expect("create temp test dir");
        TestDir { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    /// Names of entries directly inside the test dir.
    fn entry_names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.path)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// Names of direct entries that look like atomic-write temporary files.
    /// The scan is intentionally lexical rather than ownership-based: tests
    /// use it to prove both cleanup of owned files and preservation of
    /// foreign/stale files, never to decide what may be deleted.
    fn temp_entry_names(&self) -> Vec<String> {
        self.entry_names()
            .into_iter()
            .filter(|name| name.contains(".tmp-"))
            .collect()
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ===========================================================================
// Round trips
// ===========================================================================

#[test]
fn scene_round_trip_through_string_preserves_everything() {
    let mut scene = base_scene();
    scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        friction_inverse_ps: 1.0,
        temperature_kelvin: 298.15,
    });
    attach_valid_cache(&mut scene);

    let text = serialize_scene(&scene).expect("valid scene serializes");
    let parsed = parse_scene(&text).expect("serialized scene parses");
    assert_eq!(scene, parsed);
}

#[test]
fn scene_round_trip_through_file_preserves_everything() {
    let dir = TestDir::new("roundtrip");
    let path = dir.file("scene.interactive-qc.json");

    let mut scene = base_scene();
    attach_valid_cache(&mut scene);

    save_scene_file(&path, &scene).expect("save succeeds");
    let loaded = load_scene_file(&path).expect("load succeeds");
    assert_eq!(scene, loaded);
}

#[test]
fn configured_ion_input_metadata_round_trips() {
    let scene = hydroxide_ion_scene();
    assert_eq!(scene.atoms[0].input_electron_count, 9);
    assert_eq!(scene.atoms[0].input_multiplicity, 2);
    assert_eq!(scene.atoms[1].input_electron_count, 1);
    assert_eq!(scene.atoms[1].input_multiplicity, 2);

    let text = serialize_scene(&scene).expect("configured ion scene serializes");
    assert!(text.contains("\"input_electron_count\": 9"));
    assert!(text.contains("\"input_multiplicity\": 2"));
    let parsed = parse_scene(&text).expect("configured ion scene parses");
    assert_eq!(scene, parsed);

    // The sum of configured input fragment charges is exact bookkeeping and
    // agrees with the authoritative total charge, without making either
    // per-atom value a calculated population.
    let input_charge_sum: i64 = parsed
        .atoms
        .iter()
        .map(|atom| atom.proton_count - atom.input_electron_count)
        .sum();
    let nuclear_charge_sum: i64 = parsed.atoms.iter().map(|atom| atom.proton_count).sum();
    let authoritative_charge = nuclear_charge_sum - parsed.electronic_state.total_electron_count;
    assert_eq!(input_charge_sum, -1);
    assert_eq!(authoritative_charge, -1);
    assert_eq!(input_charge_sum, authoritative_charge);
}

#[test]
fn empty_scene_round_trip() {
    // The application starts with an empty running scene; an empty atom list
    // with zero electrons must be representable and valid.
    let mut scene = base_scene();
    scene.atoms.clear();
    scene.next_atom_id = 1;
    scene.electronic_state = ElectronicStateDto {
        total_electron_count: 0,
        total_multiplicity: 1,
    };

    let text = serialize_scene(&scene).expect("empty scene serializes");
    let parsed = parse_scene(&text).expect("empty scene parses");
    assert_eq!(scene, parsed);
}

#[test]
fn round_trip_preserves_exact_float_bits() {
    let mut scene = base_scene();
    scene.atoms[0].position_angstrom = Vec3Dto {
        x: -0.0,
        y: 1.0e-300,
        z: 1.2345678901234567e10,
    };
    scene.atoms[1].velocity_angstrom_per_fs = Vec3Dto {
        x: f64::MIN_POSITIVE,
        y: -1.0 / 3.0,
        z: 0.1 + 0.2,
    };
    attach_valid_cache(&mut scene);

    let text = serialize_scene(&scene).unwrap();
    let parsed = parse_scene(&text).unwrap();
    for (original, reloaded) in scene.atoms.iter().zip(parsed.atoms.iter()) {
        assert_eq!(
            original.position_angstrom.x.to_bits(),
            reloaded.position_angstrom.x.to_bits()
        );
        assert_eq!(
            original.velocity_angstrom_per_fs.x.to_bits(),
            reloaded.velocity_angstrom_per_fs.x.to_bits()
        );
    }
    assert_eq!(scene, parsed);
}

#[test]
fn serialized_scene_is_pretty_human_readable_json() {
    let scene = base_scene();
    let text = serialize_scene(&scene).unwrap();
    assert!(text.contains('\n'), "output should be multi-line");
    assert!(text.ends_with('\n'), "output ends with a newline");
    assert!(text.contains("\"format\": \"interactive-qc-scene\""));
    assert!(text.contains("\"schema_version\": 3"));
    assert!(text.contains("\"solvation\": \"gas_phase\""));
    assert!(text.contains("\"input_electron_count\": 8"));
    assert!(text.contains("\"input_multiplicity\": 1"));
    assert!(text.contains("\"position_angstrom\""));
    assert!(text.contains("\"timestep_fs\": 0.5"));
    assert!(text.contains("\"total_electron_count\": 10"));
    // Pin the thermostat representations: bare "off" string, and an object
    // keyed by variant for Langevin.
    assert!(text.contains("\"thermostat\": \"off\""));

    let mut langevin_scene = base_scene();
    langevin_scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        friction_inverse_ps: 1.0,
        temperature_kelvin: 298.15,
    });
    let langevin_text = serialize_scene(&langevin_scene).unwrap();
    assert!(langevin_text.contains("\"langevin\""));
    assert!(langevin_text.contains("\"friction_inverse_ps\": 1.0"));
    assert!(langevin_text.contains("\"temperature_kelvin\": 298.15"));
}

#[test]
fn preferences_round_trip_through_string_and_file() {
    let prefs = AppPreferencesDto::new_defaults();
    let text = crate::persistence::io::serialize_preferences(&prefs).unwrap();
    let parsed = parse_preferences(&text).unwrap();
    assert_eq!(prefs, parsed);

    let dir = TestDir::new("pref-roundtrip");
    let path = dir.file("preferences.json");
    save_preferences_file(&path, &prefs).unwrap();
    let loaded = load_preferences_file(&path).unwrap();
    assert_eq!(prefs, loaded);
}

// Pinning the contract constant is the point of this test, constant or not:
// if anyone ever flips it, the pause-on-load design decision is being
// violated and this test must fail loudly.
#[allow(clippy::assertions_on_constants)]
#[test]
fn pause_on_load_contract_is_explicit() {
    assert!(LOADED_SCENE_STARTS_PAUSED);
    // And the schema carries no run-state field at all: serializing a scene
    // must not produce anything resembling one.
    let text = serialize_scene(&base_scene()).unwrap();
    for forbidden in ["\"running\"", "\"paused\"", "\"is_running\""] {
        assert!(
            !text.contains(forbidden),
            "scene schema must not contain a run-state field ({forbidden})"
        );
    }
}

// ===========================================================================
// Malformed, truncated and wrong-type documents
// ===========================================================================

#[test]
fn garbage_bytes_are_malformed() {
    let err = parse_scene("this is not json at all{{{").unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
}

#[test]
fn truncated_document_is_malformed() {
    let text = serialize_scene(&base_scene()).unwrap();
    let truncated = &text[..text.len() / 2];
    let err = parse_scene(truncated).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");

    // Even a truncation after the complete header must fail: the probe
    // itself cannot parse incomplete JSON.
    let mut header_end = text.find("\"atoms\"").unwrap();
    header_end = header_end.max(10);
    let err = parse_scene(&text[..header_end]).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
}

#[test]
fn binary_non_utf8_file_is_a_content_error_not_io() {
    let dir = TestDir::new("binary");
    let path = dir.file("binary.json");
    fs::write(&path, [0xff, 0xfe, 0x00, 0x01, 0x80]).unwrap();

    let err = load_scene_file(&path).unwrap_err();
    match file_content_error(err) {
        FormatError::NotUtf8(_) => {}
        other => panic!("expected NotUtf8, got {other:?}"),
    }
}

#[test]
fn truncated_file_load_is_reported_with_path() {
    let dir = TestDir::new("truncated");
    let path = dir.file("truncated.json");
    let text = serialize_scene(&base_scene()).unwrap();
    fs::write(&path, &text[..text.len() / 3]).unwrap();

    let err = load_scene_file(&path).unwrap_err();
    match err {
        PersistenceError::Content { path: p, source } => {
            assert_eq!(p, path);
            assert!(matches!(source, FormatError::MalformedJson(_)));
        }
        other => panic!("expected content error, got {other:?}"),
    }
}

#[test]
fn wrong_format_tag_is_rejected_precisely() {
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["format"] = serde_json::json!("some-other-document");
    });
    let err = parse_scene(&text).unwrap_err();
    match err {
        FormatError::WrongFormat { expected, details } => {
            assert_eq!(expected, "interactive-qc-scene");
            assert!(details.contains("some-other-document"));
        }
        other => panic!("expected WrongFormat, got {other:?}"),
    }
}

#[test]
fn preferences_file_opened_as_scene_is_rejected() {
    let prefs = AppPreferencesDto::new_defaults();
    let prefs_text = crate::persistence::io::serialize_preferences(&prefs).unwrap();
    let err = parse_scene(&prefs_text).unwrap_err();
    assert!(
        matches!(err, FormatError::WrongFormat { .. }),
        "got: {err:?}"
    );

    let scene_text = serialize_scene(&base_scene()).unwrap();
    let err = parse_preferences(&scene_text).unwrap_err();
    assert!(
        matches!(err, FormatError::WrongFormat { .. }),
        "got: {err:?}"
    );
}

#[test]
fn missing_format_field_is_rejected() {
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v.as_object_mut().unwrap().remove("format");
    });
    let err = parse_scene(&text).unwrap_err();
    assert!(
        matches!(err, FormatError::WrongFormat { .. }),
        "got: {err:?}"
    );
}

#[test]
fn missing_schema_version_is_rejected() {
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v.as_object_mut().unwrap().remove("schema_version");
    });
    let err = parse_scene(&text).unwrap_err();
    assert!(
        matches!(err, FormatError::WrongFormat { .. }),
        "got: {err:?}"
    );
}

#[test]
fn non_json_top_level_is_rejected() {
    for input in ["42", "\"a string\"", "[1,2,3]", "null", "true"] {
        let err = parse_scene(input).unwrap_err();
        // Either the probe fails to deserialize a struct from a non-object
        // (malformed) or the format check fails — but never a panic and
        // never success.
        assert!(
            matches!(
                err,
                FormatError::MalformedJson(_) | FormatError::WrongFormat { .. }
            ),
            "input {input:?}: got {err:?}"
        );
    }
}

// ===========================================================================
// Schema versions
// ===========================================================================

#[test]
fn unsupported_versions_are_rejected_before_full_parsing() {
    let scene = base_scene();
    for bad_version in [0, 1, 4, 999, -1] {
        let text = mutate(&scene, |v| {
            v["schema_version"] = serde_json::json!(bad_version);
        });
        let err = parse_scene(&text).unwrap_err();
        match err {
            FormatError::UnsupportedVersion { found, supported } => {
                assert_eq!(found, bad_version);
                assert_eq!(supported, "schema version 2 or 3");
            }
            other => panic!("version {bad_version}: expected UnsupportedVersion, got {other:?}"),
        }
    }
}

#[test]
fn schema_v1_is_rejected_even_when_it_lacks_only_the_new_input_fields() {
    // Construct a faithful v1-shaped atom array by removing the fields added
    // in v2. The load probe must reject the document by version before full
    // deserialization; it must not silently migrate it by inventing input
    // metadata.
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["schema_version"] = serde_json::json!(1);
        for atom in v["atoms"].as_array_mut().unwrap() {
            let atom = atom.as_object_mut().unwrap();
            atom.remove("input_electron_count");
            atom.remove("input_multiplicity");
        }
    });

    let err = parse_scene(&text).unwrap_err();
    match err {
        FormatError::UnsupportedVersion { found, .. } => assert_eq!(found, 1),
        other => panic!("expected UnsupportedVersion for schema v1, got {other:?}"),
    }
}

#[test]
fn implicit_solvation_round_trips_with_explicit_closed_shape() {
    let mut scene = base_scene();
    scene.solvation = SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
        model: ImplicitSolvationModelDto::Alpb,
        solvent: CanonicalSolventDto::Water,
    });

    let text = serialize_scene(&scene).expect("implicit solvation scene serializes");
    assert!(text.contains("\"solvation\": {"), "{text}");
    assert!(text.contains("\"implicit\": {"), "{text}");
    assert!(text.contains("\"model\": \"alpb\""), "{text}");
    assert!(text.contains("\"solvent\": \"water\""), "{text}");
    let parsed = parse_scene(&text).expect("implicit solvation scene parses");
    assert_eq!(parsed, scene);
}

#[test]
fn solvation_shape_unknown_fields_models_and_solvents_are_strictly_rejected() {
    let mut scene = base_scene();
    scene.solvation = SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
        model: ImplicitSolvationModelDto::Gbsa,
        solvent: CanonicalSolventDto::Methanol,
    });

    for (name, edit) in [
        (
            "missing v3 solvation",
            (|v: &mut serde_json::Value| {
                v.as_object_mut().unwrap().remove("solvation");
            }) as JsonValueMutation,
        ),
        ("unknown implicit field", |v| {
            v["solvation"]["implicit"]["mystery"] = serde_json::json!(true);
        }),
        ("unknown model", |v| {
            v["solvation"]["implicit"]["model"] = serde_json::json!("cosmo");
        }),
        ("case-varied model", |v| {
            v["solvation"]["implicit"]["model"] = serde_json::json!("GBSA");
        }),
        ("unknown solvent", |v| {
            v["solvation"]["implicit"]["solvent"] = serde_json::json!("liquid nitrogen");
        }),
        ("alias solvent is not canonical", |v| {
            v["solvation"]["implicit"]["solvent"] = serde_json::json!("h2o");
        }),
    ] {
        let text = mutate(&scene, edit);
        let err = parse_scene(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "{name}: expected MalformedJson, got {err:?}"
        );
    }
}

#[test]
fn externally_tagged_unit_variants_accept_canonical_strings_and_reject_object_nulls() {
    assert_eq!(
        serde_json::from_str::<SolvationEnvironmentDto>("\"gas_phase\"")
            .expect("canonical gas-phase spelling parses"),
        SolvationEnvironmentDto::GasPhase
    );
    assert!(
        serde_json::from_str::<SolvationEnvironmentDto>("{\"gas_phase\":null}").is_err(),
        "the object-null gas-phase spelling is not canonical"
    );

    assert_eq!(
        serde_json::from_str::<ThermostatDto>("\"off\"").expect("canonical off spelling parses"),
        ThermostatDto::Off
    );
    assert!(
        serde_json::from_str::<ThermostatDto>("{\"off\":null}").is_err(),
        "the object-null thermostat-off spelling is not canonical"
    );

    for model in [
        ImplicitSolvationModelDto::Alpb,
        ImplicitSolvationModelDto::Gbsa,
    ] {
        let spelling = model.identifier();
        let canonical = format!("\"{spelling}\"");
        assert_eq!(
            serde_json::to_string(&model).expect("implicit model serializes"),
            canonical,
            "implicit-model serialization must remain the canonical string"
        );
        assert_eq!(
            serde_json::from_str::<ImplicitSolvationModelDto>(&canonical)
                .expect("canonical implicit-model spelling parses"),
            model
        );
        let object_null = format!("{{\"{spelling}\":null}}");
        assert!(
            serde_json::from_str::<ImplicitSolvationModelDto>(&object_null).is_err(),
            "object-null implicit-model spelling {object_null} is not canonical"
        );
    }

    for solvent in [
        CanonicalSolventDto::Acetone,
        CanonicalSolventDto::Acetonitrile,
        CanonicalSolventDto::Aniline,
        CanonicalSolventDto::Benzaldehyde,
        CanonicalSolventDto::Benzene,
        CanonicalSolventDto::Dichloromethane,
        CanonicalSolventDto::Chloroform,
        CanonicalSolventDto::CarbonDisulfide,
        CanonicalSolventDto::Dioxane,
        CanonicalSolventDto::Dimethylformamide,
        CanonicalSolventDto::Dimethylsulfoxide,
        CanonicalSolventDto::Ethanol,
        CanonicalSolventDto::DiethylEther,
        CanonicalSolventDto::EthylAcetate,
        CanonicalSolventDto::Furan,
        CanonicalSolventDto::Hexadecane,
        CanonicalSolventDto::Hexane,
        CanonicalSolventDto::Methanol,
        CanonicalSolventDto::Nitromethane,
        CanonicalSolventDto::Octanol,
        CanonicalSolventDto::WetOctanol,
        CanonicalSolventDto::Phenol,
        CanonicalSolventDto::Toluene,
        CanonicalSolventDto::Tetrahydrofuran,
        CanonicalSolventDto::Water,
    ] {
        let spelling = solvent.identifier();
        let canonical = format!("\"{spelling}\"");
        assert_eq!(
            serde_json::to_string(&solvent).expect("canonical solvent serializes"),
            canonical,
            "solvent serialization must remain the canonical string"
        );
        assert_eq!(
            serde_json::from_str::<CanonicalSolventDto>(&canonical)
                .expect("canonical solvent spelling parses"),
            solvent
        );
        let object_null = format!("{{\"{spelling}\":null}}");
        assert!(
            serde_json::from_str::<CanonicalSolventDto>(&object_null).is_err(),
            "object-null solvent spelling {object_null} is not canonical"
        );
    }

    for (spelling, expected) in [
        ("quantum", BondAnalysisModeDto::Quantum),
        ("distance", BondAnalysisModeDto::Distance),
    ] {
        let canonical = format!("\"{spelling}\"");
        assert_eq!(
            serde_json::to_string(&expected).expect("bond-analysis mode serializes"),
            canonical,
            "bond-analysis-mode serialization must remain the canonical string"
        );
        assert_eq!(
            serde_json::from_str::<BondAnalysisModeDto>(&canonical)
                .expect("canonical bond-analysis-mode spelling parses"),
            expected
        );
        let object_null = format!("{{\"{spelling}\":null}}");
        assert!(
            serde_json::from_str::<BondAnalysisModeDto>(&object_null).is_err(),
            "object-null bond-analysis-mode spelling {object_null} is not canonical"
        );
    }
}

#[test]
fn externally_tagged_payload_objects_keep_their_exact_canonical_shape() {
    let solvation_json = r#"{"implicit":{"model":"alpb","solvent":"water"}}"#;
    let solvation = serde_json::from_str::<SolvationEnvironmentDto>(solvation_json)
        .expect("canonical implicit-solvation object parses");
    assert_eq!(
        solvation,
        SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
            model: ImplicitSolvationModelDto::Alpb,
            solvent: CanonicalSolventDto::Water,
        })
    );
    assert_eq!(
        serde_json::to_string(&solvation).expect("solvation serializes"),
        solvation_json,
        "serialization must remain the canonical externally tagged shape"
    );

    let thermostat_json = r#"{"langevin":{"friction_inverse_ps":1.0,"temperature_kelvin":298.15}}"#;
    let thermostat = serde_json::from_str::<ThermostatDto>(thermostat_json)
        .expect("canonical Langevin object parses");
    assert_eq!(
        thermostat,
        ThermostatDto::Langevin(LangevinSettingsDto {
            friction_inverse_ps: 1.0,
            temperature_kelvin: 298.15,
        })
    );
    assert_eq!(
        serde_json::to_string(&thermostat).expect("thermostat serializes"),
        thermostat_json,
        "serialization must remain the canonical externally tagged shape"
    );

    for json in [
        r#"{"implicit":null}"#,
        r#""implicit""#,
        r#"{"gas_phase":{}}"#,
        r#"{"implicit":{"model":"alpb","solvent":"water"},"extra":null}"#,
    ] {
        assert!(
            serde_json::from_str::<SolvationEnvironmentDto>(json).is_err(),
            "noncanonical solvation shape must be rejected: {json}"
        );
    }
    for json in [
        r#"{"langevin":null}"#,
        r#""langevin""#,
        r#"{"off":{}}"#,
        r#"{"langevin":{"friction_inverse_ps":1.0,"temperature_kelvin":298.15},"off":null}"#,
    ] {
        assert!(
            serde_json::from_str::<ThermostatDto>(json).is_err(),
            "noncanonical thermostat shape must be rejected: {json}"
        );
    }
}

#[test]
fn object_null_unit_variant_spellings_are_malformed_in_scene_documents() {
    let scene = base_scene();
    let cases: [(&str, JsonValueMutation); 6] = [
        (
            "gas-phase object-null",
            (|v: &mut serde_json::Value| {
                v["solvation"] = serde_json::json!({"gas_phase": null});
            }) as JsonValueMutation,
        ),
        ("implicit-model object-null", |v| {
            v["solvation"] = serde_json::json!({
                "implicit": {"model": {"alpb": null}, "solvent": "water"}
            });
        }),
        ("solvent object-null", |v| {
            v["solvation"] = serde_json::json!({
                "implicit": {"model": "alpb", "solvent": {"water": null}}
            });
        }),
        ("thermostat-off object-null", |v| {
            v["thermostat"] = serde_json::json!({"off": null});
        }),
        ("quantum-mode object-null", |v| {
            v["settings"]["bond_analysis"]["mode"] = serde_json::json!({"quantum": null});
        }),
        ("distance-mode object-null", |v| {
            v["settings"]["bond_analysis"]["mode"] = serde_json::json!({"distance": null});
        }),
    ];

    for (name, edit) in cases {
        let text = mutate(&scene, edit);
        let err = parse_scene(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "{name}: expected MalformedJson, got {err:?}"
        );
    }
}

#[test]
fn schema_v2_migrates_to_explicit_gas_phase_without_rewriting_authoritative_content() {
    let scene = base_scene();
    let text = v2_scene_text(&scene);
    assert!(text.contains("\"schema_version\": 2"));
    assert!(!text.contains("\"solvation\""));

    let migrated = parse_scene(&text).expect("honest v2 scene migrates");
    assert_eq!(migrated.schema_version, SCENE_SCHEMA_VERSION);
    assert_eq!(migrated.solvation, SolvationEnvironmentDto::GasPhase);
    assert_eq!(migrated.atoms, scene.atoms);
    assert_eq!(migrated.electronic_state, scene.electronic_state);
    assert_eq!(migrated.random, scene.random);
    assert_eq!(migrated.method, scene.method);
    assert_eq!(migrated.settings, scene.settings);
    assert_eq!(migrated.bond_analysis_cache, scene.bond_analysis_cache);

    let reserialized = serialize_scene(&migrated).expect("migrated scene saves as v3");
    assert!(reserialized.contains("\"schema_version\": 3"));
    assert!(reserialized.contains("\"solvation\": \"gas_phase\""));
}

#[test]
fn corrupt_or_anachronistic_v2_solvation_shapes_are_not_migration_input() {
    let scene = base_scene();
    for (name, edit) in [
        (
            "v2 file already carries solvation",
            (|v: &mut serde_json::Value| {
                v["schema_version"] = serde_json::json!(2);
            }) as JsonValueMutation,
        ),
        ("v2 file has an extra unknown key", |v| {
            v["schema_version"] = serde_json::json!(2);
            v.as_object_mut().unwrap().remove("solvation");
            v.as_object_mut()
                .unwrap()
                .insert("mystery".to_owned(), serde_json::json!(true));
        }),
    ] {
        let text = mutate(&scene, edit);
        let err = parse_scene(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "{name}: expected MalformedJson, got {err:?}"
        );
    }
}

#[test]
fn valid_v2_cache_is_proven_with_legacy_fingerprint_then_promoted() {
    let mut scene = base_scene();
    let legacy_fingerprint = format_fingerprint(
        crate::persistence::fingerprint::compute_scene_fingerprint_v1_for_migration(&scene),
    );
    scene.bond_analysis_cache = Some(BondAnalysisCacheDto {
        generation: scene.calculation_generation,
        fingerprint_algorithm: crate::persistence::fingerprint::FINGERPRINT_ALGORITHM_V1.to_owned(),
        fingerprint: legacy_fingerprint,
        bonds: vec![CachedBondDto {
            atom_a: 1,
            atom_b: 2,
            bond_order: 0.9,
        }],
    });

    let migrated = parse_scene(&v2_scene_text(&scene)).expect("valid v2 cache migrates");
    let cache = migrated
        .bond_analysis_cache
        .as_ref()
        .expect("a valid disposable cache is preserved");
    assert_eq!(
        cache.fingerprint_algorithm,
        crate::persistence::fingerprint::FINGERPRINT_ALGORITHM
    );
    assert_eq!(
        cache.fingerprint,
        format_fingerprint(compute_scene_fingerprint(&migrated))
    );
    assert_eq!(migrated.solvation, SolvationEnvironmentDto::GasPhase);
}

#[test]
fn invalid_v2_cache_fails_strict_migration_but_can_be_dropped_by_explicit_recovery() {
    let mut scene = base_scene();
    scene.bond_analysis_cache = Some(BondAnalysisCacheDto {
        generation: scene.calculation_generation,
        fingerprint_algorithm: crate::persistence::fingerprint::FINGERPRINT_ALGORITHM_V1.to_owned(),
        fingerprint: "0000000000000000".to_owned(),
        bonds: vec![CachedBondDto {
            atom_a: 1,
            atom_b: 2,
            bond_order: 0.9,
        }],
    });
    let text = v2_scene_text(&scene);

    let strict_error = parse_scene(&text).unwrap_err();
    assert!(
        matches!(strict_error, FormatError::Validation(_)),
        "got {strict_error:?}"
    );
    let outcome = parse_scene_recovering_display_cache(&text)
        .expect("explicit disposable-cache recovery may drop the invalid cache");
    assert!(outcome.document().bond_analysis_cache.is_none());
    assert!(!outcome.discarded_cache_issues().is_empty());
    assert_eq!(
        outcome.document().solvation,
        SolvationEnvironmentDto::GasPhase
    );
}

#[test]
fn unsupported_version_is_reported_even_when_shape_is_unknown() {
    // Simulate a future-version file whose other fields this build cannot
    // even parse: the version probe must still produce the version error
    // rather than a confusing structural one.
    let text = r#"{
        "format": "interactive-qc-scene",
        "schema_version": 4,
        "atoms": "this shape does not exist in v3",
        "brand_new_field": {"with": ["unknown", "structure"]}
    }"#;
    let err = parse_scene(text).unwrap_err();
    match err {
        FormatError::UnsupportedVersion { found, .. } => assert_eq!(found, 4),
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }
}

#[test]
fn unknown_extra_fields_are_rejected_as_malformed() {
    // Unknown fields must not be silently ignored: they indicate corruption,
    // typos in hand-edited files, or a version the writer failed to bump.
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v.as_object_mut()
            .unwrap()
            .insert("unexpected_field".to_owned(), serde_json::json!(true));
    });
    let err = parse_scene(&text).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
    assert!(
        format!("{err:?}").contains("unexpected_field")
            || err.to_string().contains("unknown field")
    );
}

#[test]
fn write_path_rejects_wrong_format_tag_and_version_in_memory() {
    // The load probe catches these in files, but in-memory DTOs reach
    // validation directly on the write path.
    let mut scene = base_scene();
    scene.format = "interactive-qc-preferences".to_owned();
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::WrongFormatTag);

    let mut scene = base_scene();
    scene.schema_version = 1;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::UnsupportedSchemaVersion);
    // And the write path refuses to serialize it.
    assert!(serialize_scene(&scene).is_err());
}

#[test]
fn wrong_types_are_malformed_not_panics() {
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["timestep_fs"] = serde_json::json!("half a femtosecond");
    });
    let err = parse_scene(&text).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
}

// ===========================================================================
// Atom identity validation
// ===========================================================================

#[test]
fn duplicate_atom_ids_are_rejected() {
    let mut scene = base_scene();
    scene.atoms[1].id = 1; // duplicates the oxygen
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::DuplicateAtomId);
    let issue = errors
        .of_kind(ValidationIssueKind::DuplicateAtomId)
        .next()
        .unwrap();
    assert!(issue.path.starts_with("atoms[1]"), "path: {}", issue.path);
    assert!(issue.message.contains('1'));
}

#[test]
fn zero_and_negative_atom_ids_are_rejected() {
    for bad in [0, -1, i64::MIN] {
        let mut scene = base_scene();
        scene.atoms[0].id = bad;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::InvalidAtomId);
    }
}

#[test]
fn invalid_atom_ids_are_rejected_through_json_load() {
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["atoms"][0]["id"] = serde_json::json!(0);
    });
    let kinds = expect_kinds(parse_scene(&text).unwrap_err());
    assert!(kinds.contains(&ValidationIssueKind::InvalidAtomId));
}

#[test]
fn next_atom_id_must_exceed_all_existing_ids() {
    let mut scene = base_scene();
    scene.next_atom_id = 3; // equals an existing ID
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidIdAllocator);

    scene.next_atom_id = 2; // below the max
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidIdAllocator);

    scene.next_atom_id = 4; // exactly max + 1: valid
    assert!(validate_scene(&scene).is_ok());

    scene.next_atom_id = 0;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidIdAllocator);
}

// ===========================================================================
// Nuclear identity validation
// ===========================================================================

#[test]
fn negative_neutron_count_is_rejected() {
    let mut scene = base_scene();
    scene.atoms[0].neutron_count = -2;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::NegativeCount);
}

#[test]
fn proton_count_below_one_is_rejected() {
    for bad in [0, -6] {
        let mut scene = base_scene();
        scene.atoms[0].proton_count = bad;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::InvalidProtonCount);
    }
}

#[test]
fn unsupported_but_structurally_valid_elements_pass_validation() {
    // Honesty boundary: Z = 119 is not a known element, but rejecting it is a
    // data/backend decision this layer must not fake. The document itself is
    // structurally sound.
    let mut scene = base_scene();
    scene.atoms[0].proton_count = 119;
    assert!(
        validate_scene(&scene).is_ok(),
        "scientific supportability is not persistence's job: {:?}",
        validate_scene(&scene).unwrap_err()
    );
}

// ===========================================================================
// Non-finite numbers
// ===========================================================================

#[test]
fn exponent_overflow_literals_in_files_are_rejected() {
    // JSON has no literal for NaN/Infinity, and serde_json rejects
    // exponent-overflow literals like `1e999` with "number out of range"
    // rather than saturating to infinity. Pin that behavior down: it means
    // non-finite numbers cannot be smuggled into a *file* at all — any
    // attempt fails at the parse stage. The validation layer's finiteness
    // checks therefore fire on the write/adaptation path (in-memory DTOs),
    // which is exactly where silent `null` corruption would otherwise occur;
    // see `nonfinite_values_in_memory_are_rejected_before_writing`.
    let probed = serde_json::from_str::<f64>("1e999");
    assert!(
        probed.is_err(),
        "serde_json behavior changed: it now accepts 1e999 as {probed:?}. \
         Re-audit whether non-finite values can reach validation through \
         files and strengthen this test accordingly."
    );

    let scene = base_scene();
    let text = serialize_scene(&scene).unwrap();
    let needle = "\"x\": 0.0";
    assert!(text.contains(needle), "serialization shape changed");
    for literal in ["1e999", "-1e999"] {
        let injected = text.replacen(needle, &format!("\"x\": {literal}"), 1);
        assert_ne!(injected, text);
        let err = parse_scene(&injected).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "overflow literal {literal} must be rejected, got: {err:?}"
        );
    }

    // `NaN`/`Infinity` literals are not JSON at all.
    for literal in ["NaN", "Infinity", "-Infinity"] {
        let injected = text.replacen(needle, &format!("\"x\": {literal}"), 1);
        let err = parse_scene(&injected).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "literal {literal} must be rejected, got: {err:?}"
        );
    }
}

#[test]
fn nonfinite_values_in_memory_are_rejected_before_writing() {
    // Critical write-path defense: serde_json would silently serialize NaN
    // as `null`, producing a corrupt file. Validation must stop it.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut scene = base_scene();
        scene.atoms[1].velocity_angstrom_per_fs.y = bad;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::NonFiniteNumber);

        let dir = TestDir::new("nonfinite-write");
        let path = dir.file("scene.json");
        let err = save_scene_file(&path, &scene).unwrap_err();
        let format_err = file_content_error(err);
        assert!(matches!(format_err, FormatError::Validation(_)));
        assert!(
            !path.exists(),
            "no file may be written for an invalid scene"
        );
        assert!(
            dir.entry_names().is_empty(),
            "not even a temp file may be left behind: {:?}",
            dir.entry_names()
        );
    }
}

#[test]
fn nonfinite_timestep_speed_and_friction_are_rejected() {
    let mut scene = base_scene();
    scene.timestep_fs = f64::INFINITY;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::NonFiniteNumber);

    let mut scene = base_scene();
    scene.settings.requested_speed = f64::NAN;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::NonFiniteNumber);

    let mut scene = base_scene();
    scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        friction_inverse_ps: f64::NEG_INFINITY,
        temperature_kelvin: 298.15,
    });
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::NonFiniteNumber);

    let mut scene = base_scene();
    scene.simulation_time_fs = f64::NAN;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::NonFiniteNumber);
}

#[test]
fn nonfinite_langevin_temperature_is_rejected_with_exact_path() {
    for bad_temperature in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut scene = base_scene();
        scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
            friction_inverse_ps: 1.0,
            temperature_kelvin: bad_temperature,
        });
        let errors = validate_scene(&scene).unwrap_err();
        let issue = errors
            .of_kind(ValidationIssueKind::NonFiniteNumber)
            .next()
            .unwrap_or_else(|| {
                panic!("temperature {bad_temperature} must produce a non-finite-number issue")
            });
        assert_eq!(issue.path, "thermostat.temperature_kelvin");
    }
}

// ===========================================================================
// Electronic state consistency
// ===========================================================================

#[test]
fn valid_electronic_state_matrix_passes() {
    // (electrons, multiplicity): singlet/doublet rules plus open shells.
    for (electrons, multiplicity) in [
        (0, 1),  // empty system: singlet
        (1, 2),  // doublet
        (2, 1),  // singlet
        (2, 3),  // triplet (two unpaired)
        (3, 2),  // doublet
        (3, 4),  // quartet (three unpaired)
        (10, 1), // water-like singlet
        (11, 2), // doublet anion/cation
        (5, 6),  // all five unpaired: multiplicity = E + 1 boundary
    ] {
        let mut scene = base_scene();
        scene.electronic_state = ElectronicStateDto {
            total_electron_count: electrons,
            total_multiplicity: multiplicity,
        };
        concentrate_input_electrons(&mut scene, electrons);
        assert!(
            validate_scene(&scene).is_ok(),
            "E={electrons} M={multiplicity} should be valid: {:?}",
            validate_scene(&scene).unwrap_err()
        );
    }
}

#[test]
fn inconsistent_electronic_states_are_rejected() {
    // (electrons, multiplicity, why)
    for (electrons, multiplicity, why) in [
        (10, 2, "even electrons cannot have even multiplicity"),
        (1, 1, "odd electrons cannot have odd multiplicity"),
        (2, 2, "doublet impossible for two electrons"),
        (0, 2, "no electrons cannot be a doublet"),
        (3, 5, "multiplicity exceeds electron count + 1"),
        (10, 12, "multiplicity exceeds electron count + 1"),
        (4, 4, "parity: 3 unpaired leaves 1 unpairable electron"),
        (10, 0, "multiplicity must be positive"),
        (10, -3, "multiplicity must be positive"),
    ] {
        let mut scene = base_scene();
        scene.electronic_state = ElectronicStateDto {
            total_electron_count: electrons,
            total_multiplicity: multiplicity,
        };
        concentrate_input_electrons(&mut scene, electrons);
        let errors = validate_scene(&scene).unwrap_err();
        assert!(
            errors
                .of_kind(ValidationIssueKind::InvalidElectronicState)
                .next()
                .is_some(),
            "E={electrons} M={multiplicity} ({why}) should be rejected: {:?}",
            errors.issues
        );
    }
}

#[test]
fn extremal_integer_values_never_panic() {
    // Hostile hand-edited files may contain extremal integers; validation
    // arithmetic must not overflow (debug builds panic on overflow).
    for (electrons, multiplicity) in [
        (i64::MAX, 2),
        (i64::MAX, 1),
        (i64::MAX, i64::MAX),
        (i64::MAX - 1, i64::MAX),
        (0, i64::MAX),
        (1, i64::MAX),
    ] {
        let mut scene = base_scene();
        scene.electronic_state = ElectronicStateDto {
            total_electron_count: electrons,
            total_multiplicity: multiplicity,
        };
        concentrate_input_electrons(&mut scene, electrons);
        // Must not panic; validity depends on the combination.
        let _ = validate_scene(&scene);
    }

    // i64::MAX electrons with doublet multiplicity is actually a consistent
    // (if absurd) combination: structural validation is not the place that
    // rejects absurd-but-possible physics.
    let mut scene = base_scene();
    scene.electronic_state = ElectronicStateDto {
        total_electron_count: i64::MAX,
        total_multiplicity: 2,
    };
    concentrate_input_electrons(&mut scene, i64::MAX);
    assert!(validate_scene(&scene).is_ok());
}

#[test]
fn negative_electron_count_is_rejected() {
    let mut scene = base_scene();
    scene.electronic_state.total_electron_count = -1;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::NegativeCount);
}

#[test]
fn electron_multiplicity_errors_surface_through_json_load() {
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["electronic_state"]["total_multiplicity"] = serde_json::json!(2);
    });
    let kinds = expect_kinds(parse_scene(&text).unwrap_err());
    assert!(kinds.contains(&ValidationIssueKind::InvalidElectronicState));
}

// ===========================================================================
// Configured input electronic metadata
// ===========================================================================

#[test]
fn negative_input_electron_count_is_rejected() {
    for bad in [-1, -8, i64::MIN] {
        let mut scene = base_scene();
        scene.atoms[1].input_electron_count = bad;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::NegativeInputElectronCount);
        let issue = errors
            .of_kind(ValidationIssueKind::NegativeInputElectronCount)
            .next()
            .unwrap();
        assert_eq!(issue.path, "atoms[1].input_electron_count");
        assert!(issue.message.contains("zero or positive"));
    }

    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["atoms"][0]["input_electron_count"] = serde_json::json!(-2);
    });
    let kinds = expect_kinds(parse_scene(&text).unwrap_err());
    assert!(kinds.contains(&ValidationIssueKind::NegativeInputElectronCount));
}

#[test]
fn invalid_input_fragment_multiplicities_are_rejected() {
    for (bad, why) in [
        (0, "multiplicity must be positive"),
        (-2, "multiplicity must be positive"),
        (2, "even input electron count requires odd multiplicity"),
        (4, "even input electron count requires odd multiplicity"),
        (10, "multiplicity exceeds input electron count + 1"),
    ] {
        let mut scene = base_scene();
        // Atom 0 has eight configured input electrons, so odd multiplicities
        // through 9 are valid; the bad even values exercise parity and 10
        // exercises the upper bound.
        scene.atoms[0].input_multiplicity = bad;
        let errors = validate_scene(&scene).unwrap_err();
        assert!(
            errors
                .of_kind(ValidationIssueKind::InvalidInputMultiplicity)
                .next()
                .is_some(),
            "M={bad} ({why}) should be rejected: {:?}",
            errors.issues
        );
        let issue = errors
            .of_kind(ValidationIssueKind::InvalidInputMultiplicity)
            .next()
            .unwrap();
        assert_eq!(issue.path, "atoms[0].input_multiplicity");
    }
}

#[test]
fn valid_input_fragment_multiplicity_matrix_passes() {
    // For eight input electrons, odd multiplicities up to E + 1 = 9 are
    // structurally valid. None of these values is a ground-state claim.
    for multiplicity in [1, 3, 5, 7, 9] {
        let mut scene = base_scene();
        scene.atoms[0].input_multiplicity = multiplicity;
        assert!(
            validate_scene(&scene).is_ok(),
            "fragment multiplicity {multiplicity} should be valid: {:?}",
            validate_scene(&scene).unwrap_err()
        );
    }

    // Zero-electron input fragments are singlets, and one-electron fragments
    // are doublets at the lowest valid automatic choice.
    let mut scene = base_scene();
    concentrate_input_electrons(&mut scene, 10);
    assert_eq!(scene.atoms[1].input_electron_count, 0);
    assert_eq!(scene.atoms[1].input_multiplicity, 1);
    assert!(validate_scene(&scene).is_ok());

    let scene = base_scene();
    assert_eq!(scene.atoms[1].input_electron_count, 1);
    assert_eq!(scene.atoms[1].input_multiplicity, 2);
    assert!(validate_scene(&scene).is_ok());
}

#[test]
fn input_electron_sum_mismatch_is_rejected_without_reconciliation() {
    let mut scene = base_scene();
    // Add one configured input electron to oxygen while keeping its fragment
    // multiplicity valid, but leave the authoritative total unchanged.
    scene.atoms[0].input_electron_count = 9;
    scene.atoms[0].input_multiplicity = 2;

    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InputElectronSumMismatch);
    let issue = errors
        .of_kind(ValidationIssueKind::InputElectronSumMismatch)
        .next()
        .unwrap();
    assert_eq!(issue.path, "electronic_state.total_electron_count");
    assert!(issue.message.contains("sum to 11"));
    assert!(issue.message.contains("total electron count is 10"));
    // Validation borrows the scene and reports the contradiction; it does not
    // repair either side of the invariant.
    assert_eq!(scene.atoms[0].input_electron_count, 9);
    assert_eq!(scene.electronic_state.total_electron_count, 10);

    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["atoms"][0]["input_electron_count"] = serde_json::json!(9);
        v["atoms"][0]["input_multiplicity"] = serde_json::json!(2);
    });
    let kinds = expect_kinds(parse_scene(&text).unwrap_err());
    assert!(kinds.contains(&ValidationIssueKind::InputElectronSumMismatch));
}

#[test]
fn input_metadata_supports_delete_after_load_charge_bookkeeping() {
    // Persistence does not implement domain deletion commands. What it must
    // guarantee is narrower and testable here: the exact input electron count
    // needed by delete-after-load bookkeeping survives the round trip, and a
    // scene updated conceptually with that value still satisfies every
    // persistence invariant without reusing stable IDs.
    let text = serialize_scene(&hydroxide_ion_scene()).unwrap();
    let mut loaded = parse_scene(&text).unwrap();
    let deleted = loaded
        .atoms
        .iter()
        .find(|atom| atom.id == 1)
        .cloned()
        .expect("oxygen is present");
    assert_eq!(deleted.input_electron_count, 9);

    loaded.atoms.retain(|atom| atom.id != deleted.id);
    loaded.electronic_state.total_electron_count -= deleted.input_electron_count;
    loaded.electronic_state.total_multiplicity = 2; // one remaining electron

    assert!(
        validate_scene(&loaded).is_ok(),
        "conceptual deletion bookkeeping should remain valid: {:?}",
        validate_scene(&loaded).unwrap_err()
    );
    assert_eq!(loaded.next_atom_id, 3, "stable IDs are not reused");
    assert_eq!(loaded.atoms.len(), 1);
    assert_eq!(loaded.atoms[0].id, 2);

    let input_sum: i64 = loaded
        .atoms
        .iter()
        .map(|atom| atom.input_electron_count)
        .sum();
    assert_eq!(input_sum, loaded.electronic_state.total_electron_count);

    let input_charge_sum: i64 = loaded
        .atoms
        .iter()
        .map(|atom| atom.proton_count - atom.input_electron_count)
        .sum();
    let nuclear_charge_sum: i64 = loaded.atoms.iter().map(|atom| atom.proton_count).sum();
    let authoritative_charge = nuclear_charge_sum - loaded.electronic_state.total_electron_count;
    assert_eq!(input_charge_sum, authoritative_charge);
    assert_eq!(authoritative_charge, 0);
}

// ===========================================================================
// Timestep, time, thermostat, speed
// ===========================================================================

#[test]
fn bad_timesteps_are_rejected() {
    for bad in [0.0, -0.5, -1.0] {
        let mut scene = base_scene();
        scene.timestep_fs = bad;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::InvalidTimestep);
    }
}

#[test]
fn negative_simulation_time_is_rejected() {
    let mut scene = base_scene();
    scene.simulation_time_fs = -0.001;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidSimulationTime);
}

#[test]
fn bad_langevin_friction_is_rejected() {
    for bad in [0.0, -1.0] {
        let mut scene = base_scene();
        scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
            friction_inverse_ps: bad,
            temperature_kelvin: 298.15,
        });
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::InvalidThermostatSettings);
    }
}

#[test]
fn negative_langevin_temperature_is_rejected_but_zero_is_accepted() {
    let mut scene = base_scene();
    scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        friction_inverse_ps: 1.0,
        temperature_kelvin: -5.0,
    });
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidThermostatSettings);

    scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        friction_inverse_ps: 1.0,
        temperature_kelvin: 0.0,
    });
    assert!(
        validate_scene(&scene).is_ok(),
        "zero-temperature Langevin is degenerate damping but representable"
    );
}

#[test]
fn nonpositive_requested_speed_is_rejected() {
    for bad in [0.0, -2.0] {
        let mut scene = base_scene();
        scene.settings.requested_speed = bad;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::InvalidRequestedSpeed);
    }
}

// ===========================================================================
// Hysteresis thresholds
// ===========================================================================

#[test]
fn quantum_thresholds_must_be_strictly_ordered() {
    for (removal, formation) in [(0.30, 0.30), (0.35, 0.30)] {
        let mut scene = base_scene();
        scene.settings.bond_analysis.quantum_removal_threshold = removal;
        scene.settings.bond_analysis.quantum_formation_threshold = formation;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::InvalidBondAnalysisThresholds);
    }
}

#[test]
fn negative_quantum_thresholds_are_rejected_even_when_hysteresis_ordering_is_correct() {
    for (formation, removal, expected_negative_paths) in [
        (
            -0.10,
            -0.20,
            [
                "settings.bond_analysis.quantum_formation_threshold",
                "settings.bond_analysis.quantum_removal_threshold",
            ]
            .as_slice(),
        ),
        (
            0.20,
            -0.10,
            ["settings.bond_analysis.quantum_removal_threshold"].as_slice(),
        ),
    ] {
        let mut scene = base_scene();
        scene.settings.bond_analysis.quantum_formation_threshold = formation;
        scene.settings.bond_analysis.quantum_removal_threshold = removal;
        assert!(
            removal < formation,
            "test fixture must isolate negativity from ordering validation"
        );

        let errors = validate_scene(&scene).unwrap_err();
        let issue_paths: Vec<&str> = errors
            .of_kind(ValidationIssueKind::InvalidBondAnalysisThresholds)
            .map(|issue| issue.path.as_str())
            .collect();
        assert_eq!(
            issue_paths.len(),
            expected_negative_paths.len(),
            "expected exactly the negative-threshold issues, got {issue_paths:?}"
        );
        for expected_path in expected_negative_paths {
            assert!(
                issue_paths.contains(expected_path),
                "missing negative-threshold issue at {expected_path}; got {issue_paths:?}"
            );
        }
    }
}

#[test]
fn zero_quantum_removal_threshold_remains_valid() {
    let mut scene = base_scene();
    scene.settings.bond_analysis.quantum_formation_threshold = 0.20;
    scene.settings.bond_analysis.quantum_removal_threshold = 0.0;
    validate_scene(&scene).expect("zero is a valid non-negative quantum removal threshold");
}

#[test]
fn distance_thresholds_must_be_strictly_ordered_and_positive() {
    for (removal, formation) in [(1.20, 1.20), (1.10, 1.20)] {
        let mut scene = base_scene();
        scene.settings.bond_analysis.distance_removal_factor = removal;
        scene.settings.bond_analysis.distance_formation_factor = formation;
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::InvalidBondAnalysisThresholds);
    }

    let mut scene = base_scene();
    scene.settings.bond_analysis.distance_formation_factor = -1.0;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidBondAnalysisThresholds);
}

// ===========================================================================
// Generator state and version provenance
// ===========================================================================

#[test]
fn empty_generator_state_is_rejected() {
    let mut scene = base_scene();
    scene.random.generator.algorithm = "  ".to_owned();
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidGeneratorState);

    let mut scene = base_scene();
    scene.random.generator.state_words.clear();
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidGeneratorState);
}

#[test]
fn version_strings_require_their_entity() {
    let mut scene = base_scene();
    scene.method.backend_version = Some("7.1.0".to_owned());
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidVersionInfo);

    let mut scene = base_scene();
    scene.method.method_version = Some("2024a".to_owned());
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidVersionInfo);

    let mut scene = base_scene();
    scene.method.backend = Some("   ".to_owned());
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidVersionInfo);

    // Consistent provenance passes.
    let mut scene = base_scene();
    scene.method.backend = Some("example-backend".to_owned());
    scene.method.backend_version = Some("1.0".to_owned());
    scene.method.method_name = Some("example-method".to_owned());
    scene.method.method_version = Some("2.0".to_owned());
    assert!(validate_scene(&scene).is_ok());
}

// ===========================================================================
// Bond-analysis cache
// ===========================================================================

fn issue_shape(issues: &[ValidationIssue]) -> Vec<(&str, ValidationIssueKind)> {
    issues
        .iter()
        .map(|issue| (issue.path.as_str(), issue.kind))
        .collect()
}

fn flip_first_fingerprint_hex_digit(fingerprint: &mut String) {
    let mut chars: Vec<char> = fingerprint.chars().collect();
    chars[0] = if chars[0] == '0' { '1' } else { '0' };
    *fingerprint = chars.into_iter().collect();
}

fn assert_cache_recovery_outcome(
    outcome: &SceneDocumentOutcome,
    expected_document: &SceneDto,
    expected_issues: &[ValidationIssue],
) {
    assert!(
        outcome.document().bond_analysis_cache.is_none(),
        "recovery must remove the defective disposable cache"
    );
    assert_eq!(
        outcome.discarded_cache_issues(),
        expected_issues,
        "recovery must preserve cache-validation issues exactly, including order and messages"
    );
    assert_eq!(
        outcome.document(),
        expected_document,
        "recovery must drop only the cache and leave the authoritative document byte-for-byte equivalent in DTO form"
    );
}

fn assert_semantic_cache_defect_recovers(
    case: &str,
    corrupt_cache: impl FnOnce(&mut BondAnalysisCacheDto),
    expected_shape: &[(&str, ValidationIssueKind)],
) {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    corrupt_cache(
        scene
            .bond_analysis_cache
            .as_mut()
            .expect("fixture cache should exist"),
    );

    if let Err(errors) = validate_scene_authoritative(&scene) {
        panic!("{case}: cache defect fixture must keep authoritative validation clean: {errors:?}");
    }
    let expected_issues = validate_scene_cache(&scene).unwrap_err().into_issues();
    let actual_shape = issue_shape(&expected_issues);
    assert_eq!(
        actual_shape.as_slice(),
        expected_shape,
        "{case}: test fixture does not produce the intended deterministic cache-issue sequence"
    );

    let strict_dto_issues = validate_scene(&scene).unwrap_err().into_issues();
    assert_eq!(
        strict_dto_issues, expected_issues,
        "{case}: strict in-memory validation must report exactly the cache defects"
    );

    // Bypass write validation intentionally: this is corrupt input as another
    // tool or a hand edit would produce it, not output a compliant writer emits.
    let text = value_to_text(&scene_json_value(&scene));
    let strict_parse_issues = expect_validation(parse_scene(&text).unwrap_err()).into_issues();
    assert_eq!(
        strict_parse_issues, expected_issues,
        "{case}: strict parsing must reject with exactly the cache defects"
    );

    let mut expected_document = scene.clone();
    expected_document.bond_analysis_cache = None;
    let parse_outcome = parse_scene_recovering_display_cache(&text)
        .expect("cache-only corruption should be recoverable");
    assert_cache_recovery_outcome(&parse_outcome, &expected_document, &expected_issues);

    // Exercise the real file-loading pipeline as well as the in-memory parse
    // pipeline; both strict and recovering file APIs share the same validation
    // contract but wrap errors differently.
    let dir = TestDir::new("cache-recovery-matrix");
    let filename = format!("{case}.json");
    let path = dir.file(&filename);
    fs::write(&path, &text).expect("write cache defect fixture");
    let strict_file_issues =
        expect_validation(file_content_error(load_scene_file(&path).unwrap_err())).into_issues();
    assert_eq!(
        strict_file_issues, expected_issues,
        "{case}: strict file loading must reject with exactly the cache defects"
    );
    let file_outcome = load_scene_file_recovering_display_cache(&path)
        .expect("cache-only file corruption should be recoverable");
    assert_cache_recovery_outcome(&file_outcome, &expected_document, &expected_issues);
    assert_eq!(
        fs::read_to_string(&path).expect("fixture remains readable"),
        text,
        "{case}: recovering load must never rewrite the corrupt input file"
    );
}

#[test]
fn a_consistent_cache_validates_and_round_trips() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    assert!(
        validate_scene(&scene).is_ok(),
        "got: {:?}",
        validate_scene(&scene).unwrap_err()
    );
    let text = serialize_scene(&scene).unwrap();
    assert!(text.contains("\"bond_analysis_cache\""));
    let parsed = parse_scene(&text).unwrap();
    assert_eq!(scene, parsed);
}

#[test]
fn cache_generation_mismatch_is_rejected() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    let cache = scene.bond_analysis_cache.as_mut().unwrap();
    cache.generation += 1; // cache claims a generation the scene is not in
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InconsistentCacheGeneration);

    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    scene.calculation_generation += 1; // scene moved on, cache did not
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InconsistentCacheGeneration);
}

#[test]
fn cache_fingerprint_mismatch_is_rejected() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    scene.bond_analysis_cache.as_mut().unwrap().fingerprint = "0000000000000000".to_owned();
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::CacheFingerprintMismatch);
}

#[test]
fn tampering_with_scene_content_invalidates_the_cache_fingerprint() {
    // Move an atom after the cache was written: the fingerprint no longer
    // matches even though the generation is untouched.
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    scene.atoms[0].position_angstrom.x += 0.5;
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::CacheFingerprintMismatch);
}

#[test]
fn malformed_fingerprints_and_unknown_algorithms_are_rejected() {
    for bad in ["", "xyz", "0123456789abcde", "0123456789abcdef00"] {
        let mut scene = base_scene();
        attach_valid_cache(&mut scene);
        scene.bond_analysis_cache.as_mut().unwrap().fingerprint = bad.to_owned();
        let errors = validate_scene(&scene).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::MalformedCacheFingerprint);
    }

    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    scene
        .bond_analysis_cache
        .as_mut()
        .unwrap()
        .fingerprint_algorithm = "sha-whatever".to_owned();
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::MalformedCacheFingerprint);
}

#[test]
fn cache_bond_validation_matrix() {
    // Dangling reference.
    let mut scene = base_scene();
    attach_valid_cache_with_bonds(
        &mut scene,
        vec![CachedBondDto {
            atom_a: 1,
            atom_b: 99,
            bond_order: 1.0,
        }],
    );
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidAtomReference);

    // Self bond.
    let mut scene = base_scene();
    attach_valid_cache_with_bonds(
        &mut scene,
        vec![CachedBondDto {
            atom_a: 2,
            atom_b: 2,
            bond_order: 1.0,
        }],
    );
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidCacheBond);

    // Duplicate pair, reversed order.
    let mut scene = base_scene();
    attach_valid_cache_with_bonds(
        &mut scene,
        vec![
            CachedBondDto {
                atom_a: 1,
                atom_b: 2,
                bond_order: 1.0,
            },
            CachedBondDto {
                atom_a: 2,
                atom_b: 1,
                bond_order: 1.0,
            },
        ],
    );
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::InvalidCacheBond);

    // Non-finite bond order.
    let mut scene = base_scene();
    attach_valid_cache_with_bonds(
        &mut scene,
        vec![CachedBondDto {
            atom_a: 1,
            atom_b: 2,
            bond_order: f64::NAN,
        }],
    );
    let errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::NonFiniteNumber);
}

#[test]
fn cache_inconsistency_errors_surface_through_json_load() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    scene.bond_analysis_cache.as_mut().unwrap().generation = 0;
    let text = serialize_scene(&scene);
    // Note: serialization itself validates and must refuse this scene.
    assert!(
        text.is_err(),
        "inconsistent cache must fail write validation"
    );

    // Construct the corrupt JSON bypassing write validation, as a hand-edit
    // or a bug in another tool would.
    scene.bond_analysis_cache.as_mut().unwrap().generation = scene.calculation_generation;
    let good_text = serialize_scene(&scene).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&good_text).unwrap();
    value["bond_analysis_cache"]["generation"] = serde_json::json!(0);
    let err = parse_scene(&value_to_text(&value)).unwrap_err();
    let kinds = expect_kinds(err);
    assert!(kinds.contains(&ValidationIssueKind::InconsistentCacheGeneration));
}

#[test]
fn cache_validation_can_be_separated_from_authoritative_validation() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    scene.bond_analysis_cache.as_mut().unwrap().generation = 0;

    let strict_errors = validate_scene(&scene).unwrap_err();
    assert_has_kind(
        &strict_errors,
        ValidationIssueKind::InconsistentCacheGeneration,
    );
    assert!(
        validate_scene_authoritative(&scene).is_ok(),
        "cache-only corruption must not contaminate authoritative validation"
    );
    let cache_errors = validate_scene_cache(&scene).unwrap_err();
    assert_has_kind(
        &cache_errors,
        ValidationIssueKind::InconsistentCacheGeneration,
    );
}

#[test]
fn cache_recovery_parse_drops_a_semantically_invalid_cache_with_warnings() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    let good_text = serialize_scene(&scene).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&good_text).unwrap();
    value["bond_analysis_cache"]["generation"] = serde_json::json!(0);
    let text = value_to_text(&value);

    let strict_error = parse_scene(&text).unwrap_err();
    assert!(matches!(strict_error, FormatError::Validation(_)));

    let outcome = parse_scene_recovering_display_cache(&text)
        .expect("cache-only corruption should be recoverable");
    assert!(
        outcome
            .discarded_cache_issues()
            .iter()
            .any(|issue| issue.kind == ValidationIssueKind::InconsistentCacheGeneration)
    );
    assert_eq!(outcome.document().bond_analysis_cache, None);

    scene.bond_analysis_cache = None;
    assert_eq!(outcome.document(), &scene);
}

#[test]
fn cache_recovery_retains_a_valid_cache_and_reports_no_warnings() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    let text = serialize_scene(&scene).unwrap();

    let outcome = parse_scene_recovering_display_cache(&text).expect("valid scene parses");
    assert!(outcome.discarded_cache_issues().is_empty());
    assert_eq!(outcome.document(), &scene);
}

#[test]
fn cache_recovery_file_load_uses_the_same_warnings_and_does_not_mutate_input() {
    let dir = TestDir::new("cache-recovery-load");
    let path = dir.file("scene.interactive-qc.json");
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    let good_text = serialize_scene(&scene).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&good_text).unwrap();
    value["bond_analysis_cache"]["generation"] = serde_json::json!(0);
    let text = value_to_text(&value);
    fs::write(&path, &text).expect("write corrupted cache fixture");

    let outcome = load_scene_file_recovering_display_cache(&path)
        .expect("cache-only corruption should be recoverable");
    assert_eq!(outcome.discarded_cache_issues().len(), 1);
    assert_eq!(outcome.document().bond_analysis_cache, None);
    assert_eq!(
        fs::read_to_string(&path).expect("fixture remains readable"),
        text,
        "load recovery must never rewrite the input file"
    );
}

#[test]
fn cache_recovery_semantic_defect_matrix_preserves_exact_warnings_in_order() {
    assert_semantic_cache_defect_recovers(
        "fingerprint-mismatch",
        |cache| flip_first_fingerprint_hex_digit(&mut cache.fingerprint),
        &[(
            "bond_analysis_cache.fingerprint",
            ValidationIssueKind::CacheFingerprintMismatch,
        )],
    );

    assert_semantic_cache_defect_recovers(
        "malformed-fingerprint-shape",
        |cache| cache.fingerprint = "0123456789abcde".to_owned(),
        &[(
            "bond_analysis_cache.fingerprint",
            ValidationIssueKind::MalformedCacheFingerprint,
        )],
    );

    assert_semantic_cache_defect_recovers(
        "unknown-fingerprint-algorithm",
        |cache| cache.fingerprint_algorithm = "unknown-fingerprint-algorithm".to_owned(),
        &[(
            "bond_analysis_cache.fingerprint_algorithm",
            ValidationIssueKind::MalformedCacheFingerprint,
        )],
    );

    assert_semantic_cache_defect_recovers(
        "invalid-atom-references",
        |cache| {
            cache.bonds = vec![CachedBondDto {
                atom_a: 98,
                atom_b: 99,
                bond_order: 1.0,
            }];
        },
        &[
            (
                "bond_analysis_cache.bonds[0].atom_a",
                ValidationIssueKind::InvalidAtomReference,
            ),
            (
                "bond_analysis_cache.bonds[0].atom_b",
                ValidationIssueKind::InvalidAtomReference,
            ),
        ],
    );

    assert_semantic_cache_defect_recovers(
        "self-pair",
        |cache| {
            cache.bonds = vec![CachedBondDto {
                atom_a: 2,
                atom_b: 2,
                bond_order: 1.0,
            }];
        },
        &[(
            "bond_analysis_cache.bonds[0]",
            ValidationIssueKind::InvalidCacheBond,
        )],
    );

    assert_semantic_cache_defect_recovers(
        "duplicate-pair",
        |cache| {
            cache.bonds = vec![
                CachedBondDto {
                    atom_a: 1,
                    atom_b: 2,
                    bond_order: 1.0,
                },
                CachedBondDto {
                    atom_a: 2,
                    atom_b: 1,
                    bond_order: 0.9,
                },
            ];
        },
        &[(
            "bond_analysis_cache.bonds[1]",
            ValidationIssueKind::InvalidCacheBond,
        )],
    );

    // A simultaneous-defect case pins total aggregation rather than first-error
    // short-circuiting. It also pins the validator's deterministic ordering:
    // generation, fingerprint metadata, then bonds in file order.
    assert_semantic_cache_defect_recovers(
        "multiple-simultaneous-defects",
        |cache| {
            cache.generation += 1;
            cache.fingerprint_algorithm = "unknown-recovery-algorithm".to_owned();
            flip_first_fingerprint_hex_digit(&mut cache.fingerprint);
            cache.bonds = vec![
                CachedBondDto {
                    atom_a: 98,
                    atom_b: 99,
                    bond_order: 1.0,
                },
                CachedBondDto {
                    atom_a: 2,
                    atom_b: 2,
                    bond_order: 1.0,
                },
                CachedBondDto {
                    atom_a: 1,
                    atom_b: 2,
                    bond_order: 1.0,
                },
                CachedBondDto {
                    atom_a: 2,
                    atom_b: 1,
                    bond_order: 0.9,
                },
            ];
        },
        &[
            (
                "bond_analysis_cache.generation",
                ValidationIssueKind::InconsistentCacheGeneration,
            ),
            (
                "bond_analysis_cache.fingerprint_algorithm",
                ValidationIssueKind::MalformedCacheFingerprint,
            ),
            (
                "bond_analysis_cache.fingerprint",
                ValidationIssueKind::CacheFingerprintMismatch,
            ),
            (
                "bond_analysis_cache.bonds[0].atom_a",
                ValidationIssueKind::InvalidAtomReference,
            ),
            (
                "bond_analysis_cache.bonds[0].atom_b",
                ValidationIssueKind::InvalidAtomReference,
            ),
            (
                "bond_analysis_cache.bonds[1]",
                ValidationIssueKind::InvalidCacheBond,
            ),
            (
                "bond_analysis_cache.bonds[3]",
                ValidationIssueKind::InvalidCacheBond,
            ),
        ],
    );
}

#[test]
fn cache_recovery_never_rescues_authoritative_defects_even_when_cache_is_also_bad() {
    for cache_also_bad in [false, true] {
        let case = if cache_also_bad {
            "authoritative-plus-cache-defect"
        } else {
            "authoritative-only-defect"
        };
        let mut scene = base_scene();
        attach_valid_cache(&mut scene);
        scene.timestep_fs = 0.0;
        if cache_also_bad {
            scene
                .bond_analysis_cache
                .as_mut()
                .expect("fixture cache")
                .generation += 1;
        }

        let authoritative_issues = validate_scene_authoritative(&scene)
            .unwrap_err()
            .into_issues();
        assert_eq!(
            issue_shape(&authoritative_issues).as_slice(),
            &[("timestep_fs", ValidationIssueKind::InvalidTimestep)],
            "{case}: fixture should contain exactly one authoritative defect"
        );

        let strict_issues = validate_scene(&scene).unwrap_err().into_issues();
        let expected_strict_len = if cache_also_bad { 2 } else { 1 };
        assert_eq!(
            strict_issues.len(),
            expected_strict_len,
            "{case}: strict validation must include the cache defect only when one is present"
        );
        assert_eq!(
            strict_issues[0], authoritative_issues[0],
            "{case}: strict validation must retain the authoritative defect first"
        );

        let text = value_to_text(&scene_json_value(&scene));
        let strict_parse_issues = expect_validation(parse_scene(&text).unwrap_err()).into_issues();
        assert_eq!(
            strict_parse_issues, strict_issues,
            "{case}: strict parsing must reject the whole document"
        );
        let recovery_parse_issues =
            expect_validation(parse_scene_recovering_display_cache(&text).unwrap_err())
                .into_issues();
        assert_eq!(
            recovery_parse_issues, authoritative_issues,
            "{case}: recovery must fail with exactly the authoritative defects, never downgrade them to cache warnings"
        );

        let dir = TestDir::new("cache-recovery-authoritative");
        let filename = format!("{case}.json");
        let path = dir.file(&filename);
        fs::write(&path, &text).expect("write mixed-validity fixture");
        let strict_file_issues =
            expect_validation(file_content_error(load_scene_file(&path).unwrap_err()))
                .into_issues();
        assert_eq!(strict_file_issues, strict_issues);
        let recovery_file_issues = expect_validation(file_content_error(
            load_scene_file_recovering_display_cache(&path).unwrap_err(),
        ))
        .into_issues();
        assert_eq!(
            recovery_file_issues, authoritative_issues,
            "{case}: file recovery must not rescue or partially return an authoritatively invalid document"
        );
    }
}

fn assert_cache_shape_malformed_in_both_parse_modes(case: &str, text: &str) {
    match parse_scene(text) {
        Err(FormatError::MalformedJson(_)) => {}
        other => panic!("{case}: strict parsing must reject malformed cache JSON, got {other:?}"),
    }
    match parse_scene_recovering_display_cache(text) {
        Err(FormatError::MalformedJson(_)) => {}
        other => panic!(
            "{case}: cache recovery must treat malformed cache JSON as document corruption, got {other:?}"
        ),
    }
}

#[test]
fn type_malformed_cache_json_is_still_document_corruption() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    let cases: [(&str, JsonValueMutation); 3] = [
        ("cache-bonds-wrong-type", |value| {
            value["bond_analysis_cache"]["bonds"] = serde_json::json!("not a bond list");
        }),
        ("cache-generation-wrong-type", |value| {
            value["bond_analysis_cache"]["generation"] = serde_json::json!("7");
        }),
        ("cached-bond-order-null", |value| {
            value["bond_analysis_cache"]["bonds"][0]["bond_order"] = serde_json::Value::Null;
        }),
    ];

    for (case, edit) in cases {
        let text = mutate(&scene, edit);
        assert_cache_shape_malformed_in_both_parse_modes(case, &text);
    }
}

#[test]
fn unknown_cache_fields_are_hard_errors_not_recoverable_cache_warnings() {
    let mut scene = base_scene();
    attach_valid_cache(&mut scene);
    let cases: [(&str, JsonValueMutation); 2] = [
        ("unknown-cache-field", |value| {
            value["bond_analysis_cache"]
                .as_object_mut()
                .expect("cache object")
                .insert("unexpected_cache_field".to_owned(), serde_json::json!(true));
        }),
        ("unknown-cached-bond-field", |value| {
            value["bond_analysis_cache"]["bonds"][0]
                .as_object_mut()
                .expect("cached bond object")
                .insert("runtime_bond_id".to_owned(), serde_json::json!(7));
        }),
    ];

    for (case, edit) in cases {
        let text = mutate(&scene, edit);
        assert_cache_shape_malformed_in_both_parse_modes(case, &text);
    }
}

#[test]
fn nonfinite_cache_bond_order_is_a_cache_defect_but_not_a_recoverable_json_value() {
    // The permissive DTO type can hold NaN/infinity in memory, so semantic cache
    // validation must reject them there. JSON text — the only input recovery
    // accepts — cannot represent those values. serde_json's non-finite float
    // serialization is `null`, which is then type-malformed cache JSON rather
    // than a recoverable semantic warning. Pin that boundary explicitly instead
    // of weakening either the DTO validation or the JSON type contract.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut scene = base_scene();
        attach_valid_cache(&mut scene);
        scene
            .bond_analysis_cache
            .as_mut()
            .expect("fixture cache")
            .bonds[0]
            .bond_order = bad;

        let expected_issues = validate_scene_cache(&scene).unwrap_err().into_issues();
        assert_eq!(
            issue_shape(&expected_issues).as_slice(),
            &[(
                "bond_analysis_cache.bonds[0].bond_order",
                ValidationIssueKind::NonFiniteNumber,
            )]
        );
        assert_eq!(
            validate_scene(&scene).unwrap_err().into_issues(),
            expected_issues,
            "strict in-memory validation must isolate the non-finite value as a cache defect"
        );

        let text = value_to_text(&scene_json_value(&scene));
        assert!(
            text.contains("\"bond_order\": null"),
            "serde_json non-finite float behavior changed; re-audit this representation boundary"
        );
        assert_cache_shape_malformed_in_both_parse_modes("nonfinite-cache-bond-order", &text);
    }
}

#[test]
fn save_rejects_semantically_invalid_cache_without_writing_it() {
    let dir = TestDir::new("invalid-cache-save");
    let existing_path = dir.file("existing-scene.json");
    let new_path = dir.file("new-scene.json");

    let mut valid = base_scene();
    attach_valid_cache(&mut valid);
    save_scene_file(&existing_path, &valid).expect("valid fixture saves");
    let original_bytes = fs::read(&existing_path).expect("read valid fixture");

    let mut corrupt = valid.clone();
    flip_first_fingerprint_hex_digit(
        &mut corrupt
            .bond_analysis_cache
            .as_mut()
            .expect("fixture cache")
            .fingerprint,
    );
    let expected_issues = validate_scene_cache(&corrupt).unwrap_err().into_issues();

    for path in [&existing_path, &new_path] {
        let err = save_scene_file(path, &corrupt).unwrap_err();
        let save_issues = expect_validation(file_content_error(err)).into_issues();
        assert_eq!(
            save_issues, expected_issues,
            "save validation must report exactly the cache defect"
        );
    }
    assert_eq!(
        fs::read(&existing_path).expect("existing file remains readable"),
        original_bytes,
        "an invalid cache must never replace the last good scene"
    );
    assert!(
        !new_path.exists(),
        "an invalid cache must not be written to a new file"
    );
    assert_eq!(
        dir.entry_names(),
        vec!["existing-scene.json".to_owned()],
        "validation failure must happen before even a temporary cache-containing file is written"
    );
}

#[test]
fn absent_cache_is_always_valid() {
    let scene = base_scene(); // no cache at all
    assert!(validate_scene(&scene).is_ok());
    let text = serialize_scene(&scene).unwrap();
    assert!(text.contains("\"bond_analysis_cache\": null"));
    assert!(parse_scene(&text).is_ok());
}

#[test]
fn missing_cache_field_is_equivalent_to_null() {
    // The cache is optional; a document whose writer omitted the field
    // entirely is just as valid as an explicit null.
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v.as_object_mut().unwrap().remove("bond_analysis_cache");
    });
    let parsed = parse_scene(&text).unwrap();
    assert_eq!(parsed.bond_analysis_cache, None);
}

#[test]
fn integer_valued_floats_are_accepted_in_json() {
    // Hand-edited files often write whole-valued floats without a decimal
    // point; serde_json deserializes integer JSON numbers into f64 fine.
    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["timestep_fs"] = serde_json::json!(1);
        v["simulation_time_fs"] = serde_json::json!(0);
    });
    let parsed = parse_scene(&text).unwrap();
    assert_eq!(parsed.timestep_fs, 1.0);
    assert_eq!(parsed.simulation_time_fs, 0.0);
}

// ===========================================================================
// Fingerprint semantics
// ===========================================================================

#[test]
fn fingerprint_is_independent_of_atom_order() {
    let scene_a = base_scene();
    let mut scene_b = base_scene();
    scene_b.atoms.reverse();
    assert_eq!(
        compute_scene_fingerprint(&scene_a),
        compute_scene_fingerprint(&scene_b)
    );
}

#[test]
fn fingerprint_ignores_analysis_irrelevant_state() {
    let reference = compute_scene_fingerprint(&base_scene());

    let mut scene = base_scene();
    scene.atoms[0].velocity_angstrom_per_fs.x = 42.0;
    assert_eq!(
        compute_scene_fingerprint(&scene),
        reference,
        "velocities do not affect bond analysis"
    );

    let mut scene = base_scene();
    scene.simulation_time_fs += 100.0;
    assert_eq!(compute_scene_fingerprint(&scene), reference);

    let mut scene = base_scene();
    scene.timestep_fs = 0.25;
    assert_eq!(compute_scene_fingerprint(&scene), reference);

    let mut scene = base_scene();
    scene.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        friction_inverse_ps: 2.0,
        temperature_kelvin: 300.0,
    });
    assert_eq!(compute_scene_fingerprint(&scene), reference);

    let mut scene = base_scene();
    scene.random.seed = 999;
    assert_eq!(compute_scene_fingerprint(&scene), reference);
}

#[test]
fn fingerprint_reacts_to_analysis_relevant_state() {
    let reference = compute_scene_fingerprint(&base_scene());

    let mut scene = base_scene();
    scene.atoms[0].position_angstrom.z += 1e-9;
    assert_ne!(
        compute_scene_fingerprint(&scene),
        reference,
        "positions matter"
    );

    let mut scene = base_scene();
    scene.electronic_state.total_multiplicity = 3; // triplet oxygen diradical-ish water
    // fix parity validity: 10 electrons triplet is valid (8 paired + 2 unpaired)
    assert_ne!(compute_scene_fingerprint(&scene), reference);

    let mut scene = base_scene();
    scene.settings.bond_analysis.quantum_formation_threshold = 0.31;
    assert_ne!(
        compute_scene_fingerprint(&scene),
        reference,
        "thresholds matter"
    );

    let mut scene = base_scene();
    scene.settings.bond_analysis.mode = BondAnalysisModeDto::Distance;
    assert_ne!(compute_scene_fingerprint(&scene), reference, "mode matters");

    let mut scene = base_scene();
    scene.method.backend = Some("some-backend".to_owned());
    assert_ne!(
        compute_scene_fingerprint(&scene),
        reference,
        "method identity matters"
    );

    let mut scene = base_scene();
    scene.solvation = SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
        model: ImplicitSolvationModelDto::Alpb,
        solvent: CanonicalSolventDto::Water,
    });
    assert_ne!(
        compute_scene_fingerprint(&scene),
        reference,
        "solvation environment is electronic-structure input"
    );

    let mut gbsa_water = scene.clone();
    gbsa_water.solvation = SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
        model: ImplicitSolvationModelDto::Gbsa,
        solvent: CanonicalSolventDto::Water,
    });
    assert_ne!(
        compute_scene_fingerprint(&gbsa_water),
        compute_scene_fingerprint(&scene),
        "solvation model matters"
    );

    let mut scene = base_scene();
    scene.atoms[0].neutron_count = 10; // different isotope
    assert_ne!(compute_scene_fingerprint(&scene), reference);
}

#[test]
fn fingerprints_are_stable_across_serialization() {
    let scene = base_scene();
    let before = compute_scene_fingerprint(&scene);
    let text = serialize_scene(&scene).unwrap();
    let parsed = parse_scene(&text).unwrap();
    assert_eq!(before, compute_scene_fingerprint(&parsed));
}

// ===========================================================================
// Atomic file writes and failure semantics
// ===========================================================================

use crate::persistence::io::{
    MAX_TEMP_CREATE_ATTEMPTS_FOR_TEST, atomic_write_for_test,
    atomic_write_with_io_injection_for_test, temp_path_with_counter_for_test,
};

#[test]
fn write_text_atomic_writes_exact_text_and_replaces_existing_file() {
    let dir = TestDir::new("write-text-atomic");
    let path = dir.file("implementation_decisions.json");

    let first = "{\n  \"implementation_decisions\": {}\n}\n";
    write_text_atomic(&path, first).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), first);

    let second = "{\"unicode\": \"½Å — \"}";
    write_text_atomic(&path, second).unwrap();
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        second,
        "replacement must write exact bytes, including multi-byte UTF-8"
    );
    assert!(
        dir.entry_names().iter().all(|n| !n.contains(".tmp-")),
        "no temp files may survive a successful write: {:?}",
        dir.entry_names()
    );
}

#[test]
fn write_text_atomic_into_a_nonexistent_directory_fails_without_creating_anything() {
    let dir = TestDir::new("write-text-atomic-io-error");
    let path = dir.file("nonexistent-subdir").join("snapshot.json");
    let err = write_text_atomic(&path, "content").unwrap_err();
    match err {
        PersistenceError::Io { operation, .. } => {
            assert!(operation.contains("temporary"), "operation: {operation}");
        }
        other => panic!("expected Io error, got {other:?}"),
    }
    assert!(!path.exists());
}

#[test]
fn saving_over_an_existing_file_replaces_it() {
    let dir = TestDir::new("replace");
    let path = dir.file("scene.json");

    let first = base_scene();
    save_scene_file(&path, &first).unwrap();

    let mut second = base_scene();
    second.simulation_time_fs = 9999.0;
    save_scene_file(&path, &second).unwrap();

    let loaded = load_scene_file(&path).unwrap();
    assert_eq!(loaded, second);
    assert!(
        dir.entry_names().iter().all(|n| !n.contains(".tmp-")),
        "no temp files may survive a successful save: {:?}",
        dir.entry_names()
    );
}

#[test]
fn preexisting_temp_candidate_survives_a_successful_save() {
    let dir = TestDir::new("temp-collision-success");
    let target = dir.file("scene.json");
    let first_counter = 1_200;
    let collision_path = temp_path_with_counter_for_test(&target, first_counter);
    let collision_name = collision_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    fs::write(&collision_path, "pre-existing candidate data").unwrap();

    let scene = base_scene();
    let text = serialize_scene(&scene).unwrap();
    let expected_created_candidate = temp_path_with_counter_for_test(&target, first_counter + 1);
    atomic_write_for_test(&target, text.as_bytes(), first_counter, |from, to| {
        assert_eq!(
            from,
            expected_created_candidate.as_path(),
            "the occupied first candidate must be skipped, not overwritten"
        );
        fs::rename(from, to)
    })
    .unwrap();

    assert_eq!(
        fs::read_to_string(&collision_path).unwrap(),
        "pre-existing candidate data",
        "exclusive creation must never truncate a candidate that already existed"
    );
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        text,
        "the save must retry a fresh candidate and still write the target"
    );
    assert_eq!(load_scene_file(&target).unwrap(), scene);

    let temp_names: Vec<String> = dir
        .entry_names()
        .into_iter()
        .filter(|name| name.contains(".tmp-"))
        .collect();
    assert_eq!(
        temp_names,
        vec![collision_name],
        "the retried temp file must be renamed away, while the foreign collision candidate remains"
    );
}

#[test]
fn replacement_failure_preserves_original_file_and_collision_candidate() {
    let dir = TestDir::new("temp-collision-failure");
    let target = dir.file("scene.json");
    fs::write(&target, "original target bytes").unwrap();

    let first_counter = 2_200;
    let collision_path = temp_path_with_counter_for_test(&target, first_counter);
    let collision_name = collision_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    fs::write(&collision_path, "pre-existing candidate data").unwrap();

    let expected_created_candidate = temp_path_with_counter_for_test(&target, first_counter + 1);
    let err = atomic_write_for_test(&target, b"replacement bytes", first_counter, |from, _| {
        assert_eq!(
            from,
            expected_created_candidate.as_path(),
            "the occupied first candidate must be skipped before replacement is attempted"
        );
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "injected replacement failure",
        ))
    })
    .unwrap_err();
    match err {
        PersistenceError::Io { operation, .. } => {
            assert!(operation.contains("replace"), "operation: {operation}");
        }
        other => panic!("expected Io error, got {other:?}"),
    }

    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "original target bytes",
        "an ordinary pre-existing target file must survive replacement failure byte-for-byte"
    );
    assert_eq!(
        fs::read_to_string(&collision_path).unwrap(),
        "pre-existing candidate data",
        "cleanup must not remove a collision candidate that this save never created"
    );

    let temp_names: Vec<String> = dir
        .entry_names()
        .into_iter()
        .filter(|name| name.contains(".tmp-"))
        .collect();
    assert_eq!(
        temp_names,
        vec![collision_name],
        "the temp file actually created by this save must be cleaned up, no more and no less"
    );
}

#[test]
fn temp_candidate_exhaustion_preserves_target_and_all_foreign_candidates() {
    let dir = TestDir::new("temp-candidate-exhaustion");
    let target = dir.file("scene.json");
    fs::write(&target, "original target bytes").unwrap();

    let first_counter: u64 = 4_400;
    let mut expected_temp_names = Vec::new();
    for offset in 0..MAX_TEMP_CREATE_ATTEMPTS_FOR_TEST {
        let candidate =
            temp_path_with_counter_for_test(&target, first_counter.wrapping_add(offset));
        fs::write(&candidate, format!("foreign candidate {offset}")).unwrap();
        expected_temp_names.push(
            candidate
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
        );
    }

    let err = atomic_write_for_test(&target, b"must never be written", first_counter, |_, _| {
        panic!("replacement must not be attempted when every candidate is occupied")
    })
    .unwrap_err();
    match err {
        PersistenceError::Io { operation, .. } => {
            assert!(
                operation.contains("create temporary file"),
                "operation: {operation}"
            );
        }
        other => panic!("expected Io error, got {other:?}"),
    }

    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "original target bytes",
        "candidate exhaustion must happen before the target is touched"
    );
    for offset in 0..MAX_TEMP_CREATE_ATTEMPTS_FOR_TEST {
        let candidate =
            temp_path_with_counter_for_test(&target, first_counter.wrapping_add(offset));
        assert_eq!(
            fs::read_to_string(&candidate).unwrap(),
            format!("foreign candidate {offset}"),
            "exclusive creation must never truncate or clean up foreign candidate {offset}"
        );
    }

    expected_temp_names.sort();
    let mut actual_temp_names: Vec<String> = dir
        .entry_names()
        .into_iter()
        .filter(|name| name.contains(".tmp-"))
        .collect();
    actual_temp_names.sort();
    assert_eq!(
        actual_temp_names, expected_temp_names,
        "exactly the pre-existing foreign candidates should remain: no truncation, no extras, no cleanup of others' files"
    );
}

#[test]
fn replacement_failure_without_existing_target_leaves_no_target_and_cleans_up() {
    let dir = TestDir::new("replacement-failure-no-target");
    let target = dir.file("new-scene.json");

    let err = atomic_write_for_test(&target, b"replacement bytes", 5_500, |_, _| {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "injected replacement failure",
        ))
    })
    .unwrap_err();
    match err {
        PersistenceError::Io { operation, .. } => {
            assert!(operation.contains("replace"), "operation: {operation}");
        }
        other => panic!("expected Io error, got {other:?}"),
    }

    assert!(
        !target.exists(),
        "a failed replacement must not leave a partially created target"
    );
    let leftovers: Vec<String> = dir
        .entry_names()
        .into_iter()
        .filter(|name| name.contains(".tmp-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "the temporary file created by this operation must be cleaned up: {leftovers:?}"
    );
}

#[test]
fn injected_temp_write_and_sync_failures_cleanup_without_attempting_replacement() {
    let dir = TestDir::new("write-sync-failure-cleanup");
    let target = dir.file("scene.json");
    fs::write(&target, b"original bytes").unwrap();

    for (case, fail_write, fail_sync, expected_operation, first_counter) in [
        (
            "write failure",
            true,
            false,
            "write temporary file",
            6_100_u64,
        ),
        (
            "sync failure",
            false,
            true,
            "sync temporary file to disk",
            6_200_u64,
        ),
    ] {
        let err = atomic_write_with_io_injection_for_test(
            &target,
            b"bytes that must never reach the target",
            first_counter,
            move |file, bytes| {
                if fail_write {
                    // Real write failures can happen after a partial write. Make
                    // that visible to the cleanup path rather than only testing
                    // the easier empty-temp-file case.
                    let partial_len = bytes.len() / 2;
                    std::io::Write::write_all(file, &bytes[..partial_len])?;
                    Err(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "injected write failure after a partial write",
                    ))
                } else {
                    std::io::Write::write_all(file, bytes)
                }
            },
            move |file| {
                if fail_sync {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "injected sync failure",
                    ))
                } else {
                    file.sync_all()
                }
            },
            |_, _| panic!("replacement must not be attempted after {case}"),
        )
        .unwrap_err();
        match err {
            PersistenceError::Io {
                operation, path, ..
            } => {
                assert_eq!(operation, expected_operation, "{case}");
                assert_eq!(
                    path,
                    temp_path_with_counter_for_test(&target, first_counter),
                    "{case} must be attributed to the owned temporary file"
                );
            }
            other => panic!("{case}: expected Io error, got {other:?}"),
        }
        assert_eq!(
            fs::read(&target).unwrap().as_slice(),
            b"original bytes",
            "{case}: the target must remain byte-for-byte intact"
        );
        assert!(
            dir.temp_entry_names().is_empty(),
            "{case}: the temp file created by the failed operation must be cleaned up: {:?}",
            dir.temp_entry_names()
        );
    }
}

#[test]
fn injected_replacement_panic_still_cleans_the_owned_temp_file() {
    // Panics are not expected filesystem outcomes and this is not a crash
    // simulation. It is a narrow regression test for panic-unwind cleanup of
    // the one temporary path owned by this operation. The file handle has
    // already been closed at the replacement boundary, so deletion is not
    // dependent on platform open-handle deletion semantics here.
    let dir = TestDir::new("replacement-panic-cleanup");
    let target = dir.file("scene.json");
    fs::write(&target, b"original bytes").unwrap();

    let panic_payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        atomic_write_for_test(&target, b"replacement bytes", 22_000, |_, _| {
            panic!("injected replacement panic")
        })
        .expect("the injected panic prevents this expectation from running");
    }));
    assert!(
        panic_payload.is_err(),
        "the injected replacement panic must propagate through catch_unwind"
    );
    assert_eq!(
        fs::read(&target).unwrap().as_slice(),
        b"original bytes",
        "a panic before replacement must leave the target byte-for-byte intact"
    );
    assert!(
        !temp_path_with_counter_for_test(&target, 22_000).exists(),
        "panic-unwind cleanup must remove the owned temporary file"
    );
    assert!(
        dir.temp_entry_names().is_empty(),
        "no temporary file may survive the caught replacement panic: {:?}",
        dir.temp_entry_names()
    );
}

// ---------------------------------------------------------------------------
// Interrupted replacement boundaries
// ---------------------------------------------------------------------------
//
// These tests use a child copy of the same test executable and terminate it
// with `process::exit` inside the injected replacement operation. This is a
// controlled abrupt-process-loss simulation at two observable boundaries: it
// is not power-loss simulation, cannot interrupt the OS rename syscall itself,
// and says nothing about filesystem journal recovery. Those boundaries are
// nevertheless useful because they pin exactly what the implementation owns
// before replacement and what the atomic rename has already committed after
// replacement.
const INTERRUPT_CHILD_MODE_ENV: &str = "INTERACTIVE_QC_PERSISTENCE_INTERRUPT_MODE";
const INTERRUPT_CHILD_TARGET_ENV: &str = "INTERACTIVE_QC_PERSISTENCE_INTERRUPT_TARGET";
const INTERRUPT_CHILD_COUNTER_ENV: &str = "INTERACTIVE_QC_PERSISTENCE_INTERRUPT_COUNTER";
const INTERRUPT_CHILD_EXIT_CODE: i32 = 73;
const INTERRUPT_BEFORE_RENAME: &str = "before-rename";
const INTERRUPT_AFTER_RENAME: &str = "after-rename";
const INTERRUPT_CHILD_FILTER: &str = "interrupted_replacement_child_entrypoint";
const INTERRUPT_REPLACEMENT_BYTES: &[u8] =
    b"complete replacement bytes staged before the process disappeared";

/// Subprocess entry point for the interruption tests. During an ordinary test
/// run the mode variable is absent and this test is intentionally inert; the
/// parent test below spawns this same test binary with the variable set. The
/// child exits from inside the replacement closure rather than returning, so
/// Rust cleanup in `atomic_write_impl` never gets a chance to run.
#[test]
fn interrupted_replacement_child_entrypoint() {
    let Ok(mode) = std::env::var(INTERRUPT_CHILD_MODE_ENV) else {
        return;
    };
    let target = PathBuf::from(
        std::env::var_os(INTERRUPT_CHILD_TARGET_ENV)
            .expect("interrupted-replacement child requires a target path"),
    );
    let first_counter: u64 = std::env::var(INTERRUPT_CHILD_COUNTER_ENV)
        .expect("interrupted-replacement child requires a first counter")
        .parse()
        .expect("interrupted-replacement first counter must be a u64");

    let result = atomic_write_for_test(
        &target,
        INTERRUPT_REPLACEMENT_BYTES,
        first_counter,
        |from, to| {
            match mode.as_str() {
                INTERRUPT_BEFORE_RENAME => {}
                INTERRUPT_AFTER_RENAME => fs::rename(from, to)
                    .expect("ordinary replacement in a local temp directory should succeed"),
                other => panic!("unknown interrupted-replacement mode {other:?}"),
            }
            std::process::exit(INTERRUPT_CHILD_EXIT_CODE);
        },
    );
    panic!(
        "interrupted-replacement child returned from atomic_write_impl instead of exiting at the replacement boundary: {result:?}"
    );
}

fn run_interrupted_replacement_child(mode: &str, target: &Path, first_counter: u64) {
    let executable = std::env::current_exe().expect("current test executable path");
    let output = std::process::Command::new(executable)
        .arg("--test-threads=1")
        .arg(INTERRUPT_CHILD_FILTER)
        .env(INTERRUPT_CHILD_MODE_ENV, mode)
        .env(INTERRUPT_CHILD_TARGET_ENV, target.as_os_str())
        .env(INTERRUPT_CHILD_COUNTER_ENV, first_counter.to_string())
        .output()
        .expect("spawn interrupted-replacement child test process");
    assert_eq!(
        output.status.code(),
        Some(INTERRUPT_CHILD_EXIT_CODE),
        "child must terminate exactly at the injected replacement boundary\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn interruption_before_replacement_preserves_original_and_isolates_staged_bytes() {
    let dir = TestDir::new("interrupt-before-rename");
    let target = dir.file("scene.json");
    const ORIGINAL: &[u8] = b"original bytes that must survive interruption";
    fs::write(&target, ORIGINAL).unwrap();

    run_interrupted_replacement_child(INTERRUPT_BEFORE_RENAME, &target, 7_700);

    assert_eq!(
        fs::read(&target).unwrap().as_slice(),
        ORIGINAL,
        "process loss before the rename must leave the original target byte-for-byte intact"
    );
    let staged_names = dir.temp_entry_names();
    assert_eq!(
        staged_names.len(),
        1,
        "the abrupt exit cannot run cleanup, so exactly one staged temp file should remain: {staged_names:?}"
    );
    let staged_path = dir.file(&staged_names[0]);
    assert_eq!(
        fs::read(&staged_path).unwrap().as_slice(),
        INTERRUPT_REPLACEMENT_BYTES,
        "the interruption happened after write+sync, so the staged file is complete but isolated from the target"
    );

    // A later successful save must neither reuse nor sweep the stale file. It
    // is foreign data as far as that later operation is concerned, even though
    // this test created it deliberately.
    write_text_atomic(&target, "a later complete save\n").unwrap();
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "a later complete save\n"
    );
    assert_eq!(
        fs::read(&staged_path).unwrap().as_slice(),
        INTERRUPT_REPLACEMENT_BYTES,
        "later saves preserve crash leftovers rather than deleting another operation's evidence"
    );
}

#[test]
fn interruption_after_successful_replacement_leaves_the_complete_replacement() {
    let dir = TestDir::new("interrupt-after-rename");
    let target = dir.file("scene.json");
    fs::write(&target, b"original bytes replaced before interruption").unwrap();

    run_interrupted_replacement_child(INTERRUPT_AFTER_RENAME, &target, 8_800);

    assert_eq!(
        fs::read(&target).unwrap().as_slice(),
        INTERRUPT_REPLACEMENT_BYTES,
        "once the platform rename has returned success, the visible target is the complete replacement"
    );
    assert!(
        dir.temp_entry_names().is_empty(),
        "the rename moved the staged file, so there is no owned temp file left even though post-rename process cleanup never ran: {:?}",
        dir.temp_entry_names()
    );
}

// ---------------------------------------------------------------------------
// Concurrent writers and foreign-file ownership
// ---------------------------------------------------------------------------

#[test]
fn concurrent_writers_in_replacement_phase_never_leave_torn_output() {
    let dir = TestDir::new("concurrent-atomic-writers");
    let target = dir.file("shared-scene.json");
    let initial = b"initial complete bytes\n".to_vec();
    fs::write(&target, &initial).unwrap();

    // Large deterministic patterns make accidental interleaving or truncation
    // overwhelmingly obvious: the final file must compare equal to one whole
    // input, not merely have a plausible prefix.
    let payload_a: Vec<u8> = (0usize..(128 * 1024))
        .map(|index| 0x41_u8.wrapping_add((index % 17) as u8))
        .collect();
    let payload_b: Vec<u8> = (0usize..(128 * 1024))
        .map(|index| 0x61_u8.wrapping_add((index % 29) as u8))
        .collect();

    let (arrival_tx, arrival_rx) = std::sync::mpsc::channel::<&'static str>();
    let (release_a_tx, release_a_rx) = std::sync::mpsc::channel::<()>();
    let (release_b_tx, release_b_rx) = std::sync::mpsc::channel::<()>();

    let writer_a = {
        let target = target.clone();
        let payload = payload_a.clone();
        let arrival_tx = arrival_tx.clone();
        std::thread::spawn(move || {
            atomic_write_for_test(&target, &payload, 11_000, move |from, to| {
                let _ = arrival_tx.send("writer-a");
                match release_a_rx.recv_timeout(std::time::Duration::from_secs(5)) {
                    Ok(()) => fs::rename(from, to),
                    Err(_) => Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "test rendezvous for writer A was not released",
                    )),
                }
            })
        })
    };
    let writer_b = {
        let target = target.clone();
        let payload = payload_b.clone();
        std::thread::spawn(move || {
            atomic_write_for_test(&target, &payload, 12_000, move |from, to| {
                let _ = arrival_tx.send("writer-b");
                match release_b_rx.recv_timeout(std::time::Duration::from_secs(5)) {
                    Ok(()) => fs::rename(from, to),
                    Err(_) => Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "test rendezvous for writer B was not released",
                    )),
                }
            })
        })
    };

    // Hold both writers in their replacement closures until both have arrived.
    // This deterministically creates overlapping replacement responsibility
    // without assuming which rename wins. If one writer cannot reach that
    // point, release both channels before joining so the test cannot deadlock.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut arrivals = Vec::new();
    while arrivals.len() < 2 {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match arrival_rx.recv_timeout(remaining) {
            Ok(writer) => arrivals.push(writer),
            Err(_) => break,
        }
    }
    let arrival_count = arrivals.len();
    let _ = release_a_tx.send(());
    let _ = release_b_tx.send(());

    let result_a = writer_a.join().expect("writer A thread panicked");
    let result_b = writer_b.join().expect("writer B thread panicked");
    assert_eq!(
        arrival_count, 2,
        "both writers must reach the replacement phase for this concurrency test to be meaningful; outcomes: {result_a:?}, {result_b:?}"
    );
    for (writer, result) in [("writer A", &result_a), ("writer B", &result_b)] {
        if let Err(PersistenceError::Io { operation, .. }) = result {
            assert!(
                operation.contains("replace"),
                "{writer} reached replacement, so any failure should be a replacement failure, got operation {operation:?}"
            );
        } else if let Err(other) = result {
            panic!("{writer} produced a non-I/O persistence error: {other:?}");
        }
    }

    // Do not assert that both writers succeed. Sequential successful renames
    // are normal on supported local filesystems, but a platform-specific lock,
    // sandbox or filesystem filter may legitimately deny one replacement. The
    // portable integrity invariant is stronger and is what must always hold:
    // the target is byte-for-byte one complete generation, never a mixture.
    // Given truthful ordinary-local-filesystem rename outcomes (network-drive
    // error-after-success ambiguity is outside this test), the exact complete
    // generation is also determined by which operations succeeded.
    let final_bytes = fs::read(&target).unwrap();
    let matches_initial = final_bytes.as_slice() == initial.as_slice();
    let matches_a = final_bytes.as_slice() == payload_a.as_slice();
    let matches_b = final_bytes.as_slice() == payload_b.as_slice();
    let outcome_details = || {
        format!(
            "initial/A/B lengths {}/{}/{}; final length {}; outcomes: {result_a:?}, {result_b:?}",
            initial.len(),
            payload_a.len(),
            payload_b.len(),
            final_bytes.len()
        )
    };
    match (result_a.is_ok(), result_b.is_ok()) {
        (true, true) => assert!(
            matches_a || matches_b,
            "both replacements succeeded, so the target must be exactly one complete writer payload: {}",
            outcome_details()
        ),
        (true, false) => assert!(
            matches_a,
            "only writer A reported success, so its complete payload must win: {}",
            outcome_details()
        ),
        (false, true) => assert!(
            matches_b,
            "only writer B reported success, so its complete payload must win: {}",
            outcome_details()
        ),
        (false, false) => assert!(
            matches_initial,
            "both replacements failed, so the initial complete target must survive: {}",
            outcome_details()
        ),
    }
    let leftovers = dir.temp_entry_names();
    assert!(
        leftovers.is_empty(),
        "successful writers rename their temp files away and failed writers clean up their own files: {leftovers:?}"
    );
}

#[test]
fn foreign_files_survive_successful_and_failed_atomic_writes_unchanged() {
    let dir = TestDir::new("foreign-file-preservation");
    let target = dir.file("scene.json");
    let stale_temp = dir.file(".scene.json.tmp-foreign-stale");
    let unrelated_tempish = dir.file(".unrelated.json.tmp-not-the-writer");
    let ordinary_neighbor = dir.file("notes.txt");
    fs::write(&stale_temp, b"foreign staged bytes").unwrap();
    fs::write(&unrelated_tempish, b"foreign temp-looking bytes").unwrap();
    fs::write(&ordinary_neighbor, b"ordinary neighbor").unwrap();

    let first_payload = b"first complete payload";
    atomic_write_for_test(&target, first_payload, 21_000, |from, to| {
        fs::rename(from, to)
    })
    .expect("initial atomic write succeeds");
    for (path, expected) in [
        (&stale_temp, b"foreign staged bytes".as_slice()),
        (&unrelated_tempish, b"foreign temp-looking bytes".as_slice()),
        (&ordinary_neighbor, b"ordinary neighbor".as_slice()),
    ] {
        assert_eq!(
            fs::read(path).unwrap().as_slice(),
            expected,
            "successful replacement must not sweep or modify foreign file {}",
            path.display()
        );
    }

    let failed_payload = b"payload whose replacement is rejected";
    let err = atomic_write_for_test(&target, failed_payload, 21_100, |_, _| {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "injected replacement failure",
        ))
    })
    .unwrap_err();
    match err {
        PersistenceError::Io { operation, .. } => {
            assert!(operation.contains("replace"), "operation: {operation}");
        }
        other => panic!("expected Io error, got {other:?}"),
    }
    assert_eq!(
        fs::read(&target).unwrap().as_slice(),
        first_payload,
        "the failed save must leave the prior target generation intact"
    );
    for (path, expected) in [
        (&stale_temp, b"foreign staged bytes".as_slice()),
        (&unrelated_tempish, b"foreign temp-looking bytes".as_slice()),
        (&ordinary_neighbor, b"ordinary neighbor".as_slice()),
    ] {
        assert_eq!(
            fs::read(path).unwrap().as_slice(),
            expected,
            "failed-save cleanup must remove only the temp file it created, never {}",
            path.display()
        );
    }
    assert!(
        !temp_path_with_counter_for_test(&target, 21_100).exists(),
        "the temp file owned by the failed save itself must have been cleaned up"
    );
}

// ---------------------------------------------------------------------------
// Platform-dependent path and permission boundaries
// ---------------------------------------------------------------------------

#[test]
fn read_only_target_outcome_is_platform_dependent_but_never_tears_content() {
    // Windows commonly denies replacement of a read-only target with
    // ERROR_ACCESS_DENIED. Unix rename semantics generally care about write
    // permission on the containing directory rather than the old file mode,
    // but ACLs, root privileges, sandboxing and filesystem drivers can change
    // either side of that picture. This test deliberately does not predict
    // which outcome a platform produces; it pins the integrity invariant for
    // both outcomes and documents why the outcome is not portable.
    let dir = TestDir::new("readonly-target-platform-boundary");
    let target = dir.file("scene.json");
    let original = "original complete contents\n";
    let replacement = "replacement complete contents\n";
    fs::write(&target, original).unwrap();
    let original_permissions = fs::metadata(&target).unwrap().permissions();
    let mut readonly = original_permissions.clone();
    readonly.set_readonly(true);
    fs::set_permissions(&target, readonly).unwrap();

    let result = write_text_atomic(&target, replacement);
    let final_text = fs::read_to_string(&target).expect("target remains readable");
    let final_readonly = fs::metadata(&target).unwrap().permissions().readonly();
    if final_readonly {
        fs::set_permissions(&target, original_permissions).unwrap();
    }

    match result {
        Ok(()) => assert_eq!(
            final_text, replacement,
            "if the platform permits replacement, the new file must be complete"
        ),
        Err(PersistenceError::Io { operation, .. }) => {
            assert!(
                operation.contains("replace"),
                "a read-only target should be discovered at replacement time, got operation {operation:?}"
            );
            assert_eq!(
                final_text, original,
                "if replacement is denied, the original bytes must survive exactly"
            );
            assert!(
                final_readonly,
                "failed replacement must preserve the original file, including its read-only attribute"
            );
        }
        Err(other) => panic!("write_text_atomic should only fail with I/O here, got {other:?}"),
    }
    assert!(
        dir.temp_entry_names().is_empty(),
        "read-only outcome must not leave the writer's temp file behind: {:?}",
        dir.temp_entry_names()
    );
}

#[cfg(windows)]
#[test]
fn windows_reserved_nul_target_fails_at_replacement_and_cleans_up() {
    // `NUL` is a DOS device name even when used as a path component on
    // Windows. The temporary `.NUL.tmp-*` sibling is a perfectly ordinary
    // filename, so this specifically exercises replacement failure caused by
    // path namespace rules rather than temp-file creation. If a future
    // Windows/Rust combination changes these semantics, this test should be
    // re-audited rather than relaxed into a cross-platform claim.
    let dir = TestDir::new("windows-reserved-nul");
    let target = dir.file("NUL");
    let err = write_text_atomic(&target, "payload\n")
        .expect_err("Windows device-name replacement should fail");
    match err {
        PersistenceError::Io {
            operation, path, ..
        } => {
            assert!(
                operation.contains("replace"),
                "reserved device names should fail at replacement time, got operation {operation:?}"
            );
            assert_eq!(path, target);
        }
        other => panic!("expected Io error, got {other:?}"),
    }
    assert!(
        dir.entry_names().is_empty(),
        "the failed reserved-name write must clean up its temp file and create no target: {:?}",
        dir.entry_names()
    );
}

#[cfg(unix)]
#[test]
fn unix_nul_is_an_ordinary_filename_and_atomic_write_succeeds() {
    // This is the explicit counterpoint to the Windows device-namespace test:
    // on Unix `NUL` has no special path meaning. Encoding the difference in
    // cfg-specific tests is honest; neither test is evidence about the other
    // platform.
    let dir = TestDir::new("unix-ordinary-nul");
    let target = dir.file("NUL");
    write_text_atomic(&target, "payload\n").expect("NUL is an ordinary Unix filename");
    assert_eq!(fs::read_to_string(&target).unwrap(), "payload\n");
    assert!(dir.temp_entry_names().is_empty());
}

#[cfg(unix)]
#[test]
fn unix_non_utf8_target_filename_round_trips_exactly() {
    // Unix filenames are byte strings. The temp-file name is derived with a
    // lossy display conversion, but that conversion affects only the scratch
    // filename; the authoritative target path must round-trip byte-for-byte.
    use std::os::unix::ffi::OsStringExt;

    let dir = TestDir::new("unix-nonutf8-path");
    let target = dir.path.join(std::ffi::OsString::from_vec(
        b"scene-\xff-name.json".to_vec(),
    ));
    write_text_atomic(&target, "non-utf8 path payload\n").expect("non-UTF-8 Unix path writes");
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "non-utf8 path payload\n"
    );
    assert!(dir.temp_entry_names().is_empty());
}

#[cfg(unix)]
#[test]
fn directory_sync_parent_maps_bare_relative_target_to_current_directory() {
    use crate::persistence::io::directory_sync_parent_for_test;

    assert_eq!(
        directory_sync_parent_for_test(Path::new("scene.json")),
        Some(Path::new(".")),
        "Rust reports the parent of a bare relative filename as an empty path; syncing must use the current directory instead"
    );
    assert_eq!(
        directory_sync_parent_for_test(Path::new("dir/scene.json")),
        Some(Path::new("dir"))
    );
    assert_eq!(directory_sync_parent_for_test(Path::new("/")), None);
}

#[test]
fn saving_into_a_nonexistent_directory_fails_without_creating_anything() {
    let dir = TestDir::new("io-error");
    let path = dir.file("nonexistent-subdir").join("scene.json");
    let err = save_scene_file(&path, &base_scene()).unwrap_err();
    match err {
        PersistenceError::Io { operation, .. } => {
            assert!(operation.contains("temporary"), "operation: {operation}");
        }
        other => panic!("expected Io error, got {other:?}"),
    }
    assert!(!path.exists());
}

#[test]
fn replacement_failure_preserves_the_original_and_cleans_up() {
    // A directory sitting at the target path cannot be replaced by a file
    // rename on any supported platform, so this exercises the
    // rename-failure path *after* a fully written and synced temp file. The raw
    // OS error is platform-specific — on Windows this is commonly ERROR_ACCESS_DENIED
    // rather than a directory-specific error — so the assertions check the
    // operation and preservation semantics rather than the OS error number.
    let dir = TestDir::new("rename-failure");
    let target = dir.file("occupied");
    fs::create_dir(&target).unwrap();
    fs::write(target.join("occupant.txt"), "do not lose me").unwrap();

    let err = save_scene_file(&target, &base_scene()).unwrap_err();
    match err {
        PersistenceError::Io { operation, .. } => {
            assert!(operation.contains("replace"), "operation: {operation}");
        }
        other => panic!("expected Io error, got {other:?}"),
    }

    assert!(
        target.is_dir(),
        "the pre-existing directory must survive the failed save"
    );
    assert_eq!(
        fs::read_to_string(target.join("occupant.txt")).unwrap(),
        "do not lose me"
    );
    let leftovers: Vec<String> = dir
        .entry_names()
        .into_iter()
        .filter(|n| n.contains(".tmp-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "temporary files must be cleaned up after failure: {leftovers:?}"
    );
}

#[test]
fn failed_save_validation_preserves_existing_file() {
    let dir = TestDir::new("preserve");
    let path = dir.file("scene.json");

    let good = base_scene();
    save_scene_file(&path, &good).unwrap();
    let original_bytes = fs::read(&path).unwrap();

    let mut corrupt = base_scene();
    corrupt.atoms[0].position_angstrom.x = f64::NAN;
    assert!(save_scene_file(&path, &corrupt).is_err());

    assert_eq!(
        fs::read(&path).unwrap(),
        original_bytes,
        "the existing file must be byte-identical after a rejected save"
    );
}

#[test]
fn loading_a_missing_file_is_an_actionable_io_error() {
    let dir = TestDir::new("missing");
    let err = load_scene_file(&dir.file("nope.json")).unwrap_err();
    match err {
        PersistenceError::Io {
            operation, path, ..
        } => {
            assert!(operation.contains("read"));
            assert!(path.ends_with("nope.json"));
        }
        other => panic!("expected Io error, got {other:?}"),
    }
}

#[test]
fn load_returns_fresh_dtos_without_mutating_anything() {
    // The no-mutation contract is structural — load takes only a path — but
    // pin it down: repeated loads return independent equal values and the
    // file is unchanged.
    let dir = TestDir::new("immutable");
    let path = dir.file("scene.json");
    let scene = base_scene();
    save_scene_file(&path, &scene).unwrap();
    let bytes_before = fs::read(&path).unwrap();

    let first = load_scene_file(&path).unwrap();
    let second = load_scene_file(&path).unwrap();
    assert_eq!(first, second);
    assert_eq!(first, scene);
    assert_eq!(fs::read(&path).unwrap(), bytes_before);

    // Mutating one loaded copy cannot affect another load.
    drop(first);
    let third = load_scene_file(&path).unwrap();
    assert_eq!(third, scene);
}

#[test]
fn corrupt_file_error_messages_are_actionable() {
    // Errors must carry the path, the problem nature, and where applicable
    // the offending location — enough for a user-facing actionable message.
    let dir = TestDir::new("messages");
    let path = dir.file("bad-scene.json");

    let scene = base_scene();
    let text = mutate(&scene, |v| {
        v["atoms"][1]["id"] = serde_json::json!(1);
    });
    fs::write(&path, text).unwrap();

    let err = load_scene_file(&path).unwrap_err();
    let rendered = err.to_string();
    assert!(
        rendered.contains("bad-scene.json"),
        "error must name the file: {rendered}"
    );
    assert!(
        rendered.contains("atoms["),
        "error must locate the problem: {rendered}"
    );
    assert!(
        rendered.contains("unique") || rendered.contains("more than one"),
        "error must explain the problem: {rendered}"
    );
}

#[test]
fn multiple_validation_problems_are_reported_together() {
    let mut scene = base_scene();
    scene.atoms[0].proton_count = 0;
    scene.atoms[1].id = 1; // duplicate
    scene.timestep_fs = -1.0;
    scene.electronic_state.total_multiplicity = 2;
    scene.simulation_time_fs = -5.0;

    let errors = validate_scene(&scene).unwrap_err();
    assert!(errors.issues.len() >= 4, "issues: {:?}", errors.issues);
    assert_has_kind(&errors, ValidationIssueKind::InvalidProtonCount);
    assert_has_kind(&errors, ValidationIssueKind::DuplicateAtomId);
    assert_has_kind(&errors, ValidationIssueKind::InvalidTimestep);
    assert_has_kind(&errors, ValidationIssueKind::InvalidElectronicState);
    assert_has_kind(&errors, ValidationIssueKind::InvalidSimulationTime);
}

// ===========================================================================
// Preferences validation pipeline
// ===========================================================================

#[test]
fn preferences_version_and_format_are_enforced() {
    let prefs = AppPreferencesDto::new_defaults();
    let text = crate::persistence::io::serialize_preferences(&prefs).unwrap();

    let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
    value["schema_version"] = serde_json::json!(99);
    let err = parse_preferences(&value_to_text(&value)).unwrap_err();
    assert!(matches!(
        err,
        FormatError::UnsupportedVersion { found: 99, .. }
    ));

    let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
    value["format"] = serde_json::json!("interactive-qc-scene");
    let err = parse_preferences(&value_to_text(&value)).unwrap_err();
    assert!(matches!(err, FormatError::WrongFormat { .. }));

    assert!(text.contains(PREFERENCES_FORMAT_TAG));
}

#[test]
fn preferences_unknown_fields_are_rejected() {
    let prefs = AppPreferencesDto::new_defaults();
    let text = crate::persistence::io::serialize_preferences(&prefs).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
    value["mystery"] = serde_json::json!(1);
    let err = parse_preferences(&value_to_text(&value)).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)));
}

// ===========================================================================
// Quantum backend preference
// ===========================================================================

#[test]
fn backend_preference_remains_separate_from_scene_method_provenance() {
    // Scene `method.backend` is descriptive provenance for data that already
    // exists. It is not the restart-required backend preference and therefore
    // is intentionally not constrained to the canonical preference identifiers.
    let mut scene = base_scene();
    scene.method.backend = Some("future-provenance-backend".to_owned());
    scene.method.backend_version = Some("0.0-provenance".to_owned());
    validate_scene(&scene)
        .expect("arbitrary non-empty provenance identifiers are structural metadata");
    let scene_text = serialize_scene(&scene).expect("provenance scene serializes");
    assert!(
        !scene_text.contains("\"quantum_backend\""),
        "the scene schema must not contain the restart-required backend preference"
    );
    let parsed = parse_scene(&scene_text).expect("provenance scene parses");
    assert_eq!(
        parsed.method.backend.as_deref(),
        Some("future-provenance-backend")
    );

    // Smuggling the preference into a scene without a schema-version change is
    // corruption, not a second place to store restart-required selection state.
    let scene_with_preference_key = mutate(&scene, |value| {
        value.as_object_mut().unwrap().insert(
            "quantum_backend".to_owned(),
            serde_json::json!(QUANTUM_BACKEND_XTB),
        );
    });
    assert!(matches!(
        parse_scene(&scene_with_preference_key),
        Err(FormatError::MalformedJson(_))
    ));

    // The same unrecognized identifier is rejected in preferences, where the
    // value really is the canonical restart-required selection.
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.quantum_backend = "future-provenance-backend".to_owned();
    let errors = validate_preferences(&prefs).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::UnknownQuantumBackend);
}

#[test]
fn default_backend_is_canonical_pyscf_and_constants_are_consistent() {
    assert_eq!(QUANTUM_BACKEND_PYSCF, "pyscf");
    assert_eq!(QUANTUM_BACKEND_XTB, "xtb");
    assert_eq!(QUANTUM_BACKEND_TBLITE, "tblite");
    assert_eq!(DEFAULT_QUANTUM_BACKEND, QUANTUM_BACKEND_PYSCF);
    assert_eq!(
        VALID_QUANTUM_BACKENDS,
        [
            QUANTUM_BACKEND_PYSCF,
            QUANTUM_BACKEND_XTB,
            QUANTUM_BACKEND_TBLITE,
        ]
    );
    assert!(VALID_QUANTUM_BACKENDS.contains(&DEFAULT_QUANTUM_BACKEND));
    assert_eq!(
        AppPreferencesDto::new_defaults().quantum_backend,
        QUANTUM_BACKEND_PYSCF
    );
}

#[test]
fn xtb_quantum_backend_round_trips_through_string_and_file() {
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.quantum_backend = QUANTUM_BACKEND_XTB.to_owned();

    let text = serialize_preferences(&prefs).expect("xtb preferences serialize");
    assert!(text.contains("\"quantum_backend\": \"xtb\""));
    let parsed = parse_preferences(&text).expect("xtb preferences parse");
    assert_eq!(prefs, parsed);

    let dir = TestDir::new("pref-xtb-roundtrip");
    let path = dir.file("preferences.json");
    save_preferences_file(&path, &prefs).expect("save succeeds");
    let loaded = load_preferences_file(&path).expect("load succeeds");
    assert_eq!(prefs, loaded);
}

#[test]
fn tblite_quantum_backend_round_trips_through_string_and_file() {
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.quantum_backend = QUANTUM_BACKEND_TBLITE.to_owned();

    let text = serialize_preferences(&prefs).expect("tblite preferences serialize");
    assert!(text.contains("\"quantum_backend\": \"tblite\""));
    let parsed = parse_preferences(&text).expect("tblite preferences parse");
    assert_eq!(prefs, parsed);

    let dir = TestDir::new("pref-tblite-roundtrip");
    let path = dir.file("preferences.json");
    save_preferences_file(&path, &prefs).expect("save succeeds");
    let loaded = load_preferences_file(&path).expect("load succeeds");
    assert_eq!(prefs, loaded);
}

#[test]
fn explicit_xtb_temperature_override_round_trips_as_distinct_from_absent_default() {
    // This regression is about invocation provenance only: whether an explicit
    // `--etemp` value is recorded. It makes no claim that 300.0 K changes xTB's
    // numerical behavior relative to the documented effective default.
    let mut explicit_prefs = AppPreferencesDto::new_defaults();
    explicit_prefs.xtb_electronic_temperature_override_kelvin = Some(300.0);
    let absent_prefs = AppPreferencesDto::new_defaults();

    let explicit_text =
        serialize_preferences(&explicit_prefs).expect("explicit override serializes");
    assert!(explicit_text.contains("\"xtb_electronic_temperature_override_kelvin\": 300.0"));
    let explicit_parsed = parse_preferences(&explicit_text).expect("explicit override parses");
    assert_eq!(
        explicit_parsed.xtb_electronic_temperature_override_kelvin,
        Some(300.0)
    );
    assert_eq!(explicit_parsed, explicit_prefs);

    let absent_text = serialize_preferences(&absent_prefs).expect("absent override serializes");
    assert!(absent_text.contains("\"xtb_electronic_temperature_override_kelvin\": null"));
    let absent_parsed = parse_preferences(&absent_text).expect("absent override parses");
    assert_eq!(
        absent_parsed.xtb_electronic_temperature_override_kelvin,
        None
    );
    assert_eq!(absent_parsed, absent_prefs);

    assert_ne!(explicit_text, absent_text);
    assert_ne!(
        explicit_parsed.xtb_electronic_temperature_override_kelvin,
        absent_parsed.xtb_electronic_temperature_override_kelvin
    );

    let dir = TestDir::new("pref-explicit-etemp-roundtrip");
    let path = dir.file("preferences.json");
    save_preferences_file(&path, &explicit_prefs).expect("save succeeds");
    let loaded = load_preferences_file(&path).expect("load succeeds");
    assert_eq!(loaded, explicit_prefs);
    assert_eq!(
        loaded.xtb_electronic_temperature_override_kelvin,
        Some(300.0)
    );
}

#[test]
fn preferences_write_bytes_are_canonical() {
    // Pin the exact canonical bytes of a default preferences document: field
    // order, pretty-printing, schema version 4, the lowercase default backend,
    // the exact null (flag-absent) xTB temperature override, and the defaulted
    // bond-order-label toggle are all part of the on-disk contract.
    let text = serialize_preferences(&AppPreferencesDto::new_defaults()).unwrap();
    let expected = [
        "{",
        "  \"format\": \"interactive-qc-preferences\",",
        "  \"schema_version\": 5,",
        "  \"periodic_table_panel_open\": true,",
        "  \"inspector_panel_open\": true,",
        "  \"guidance_dismissed\": false,",
        "  \"startup_notice_dismissed\": false,",
        "  \"quantum_backend\": \"pyscf\",",
        "  \"xtb_electronic_temperature_override_kelvin\": null,",
        "  \"display\": {",
        "    \"show_bonds\": true,",
        "    \"color_bonds\": false,",
        "    \"show_bond_orders\": false,",
        "    \"show_atom_labels\": false,",
        "    \"show_charge_labels\": false",
        "  }",
        "}",
    ]
    .join("\n");
    assert_eq!(text, format!("{expected}\n"));

    // The file write path produces exactly the same bytes.
    let dir = TestDir::new("pref-canonical-bytes");
    let path = dir.file("preferences.json");
    save_preferences_file(&path, &AppPreferencesDto::new_defaults()).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), text);
}

#[test]
fn unknown_quantum_backend_is_rejected_through_json_load() {
    let prefs = AppPreferencesDto::new_defaults();
    let text = mutate_prefs(&prefs, |v| {
        v["quantum_backend"] = serde_json::json!("gaussian");
    });
    let errors = expect_validation(parse_preferences(&text).unwrap_err());
    assert_has_kind(&errors, ValidationIssueKind::UnknownQuantumBackend);
    let issue = errors
        .of_kind(ValidationIssueKind::UnknownQuantumBackend)
        .next()
        .unwrap();
    assert_eq!(issue.path, "quantum_backend");
    assert_eq!(
        issue.message,
        "quantum_backend must be one of the canonical lowercase identifiers \
         \"pyscf\" or \"xtb\" or \"tblite\", got \"gaussian\""
    );
}

#[test]
fn noncanonical_backend_spellings_are_rejected_without_normalization() {
    // Only the exact canonical lowercase identifiers are valid. Anything else
    // — different case, padding, abbreviations, other engines — is rejected,
    // never silently normalized into a valid file.
    let prefs = AppPreferencesDto::new_defaults();
    for bad in [
        "PySCF", "PYSCF", "pySCF", "XTB", "Xtb", "TBLITE", "Tblite", "tbLite", " pyscf", "pyscf ",
        "pyscf\t", " tblite", "tblite ", "tblite\t", "tb-lite", "", "orca", "pyscf2",
    ] {
        let text = mutate_prefs(&prefs, |v| {
            v["quantum_backend"] = serde_json::json!(bad);
        });
        let err = parse_preferences(&text).unwrap_err();
        let errors = expect_validation(err);
        assert!(
            errors
                .of_kind(ValidationIssueKind::UnknownQuantumBackend)
                .next()
                .is_some(),
            "backend {bad:?} must be rejected"
        );
    }

    // And all three canonical spellings are accepted.
    for good in [
        QUANTUM_BACKEND_PYSCF,
        QUANTUM_BACKEND_XTB,
        QUANTUM_BACKEND_TBLITE,
    ] {
        let text = mutate_prefs(&prefs, |v| {
            v["quantum_backend"] = serde_json::json!(good);
        });
        let parsed = parse_preferences(&text).unwrap_or_else(|err| {
            panic!("canonical backend {good:?} must parse, got {err:?}");
        });
        assert_eq!(parsed.quantum_backend, good);
    }
}

#[test]
fn unknown_quantum_backend_is_rejected_before_writing() {
    // In-memory corruption must never reach disk: validation runs before
    // serialization, and the save path must not create a file at all.
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.quantum_backend = "definitely-not-a-backend".to_owned();

    let errors = validate_preferences(&prefs).unwrap_err();
    assert_has_kind(&errors, ValidationIssueKind::UnknownQuantumBackend);
    assert!(serialize_preferences(&prefs).is_err());

    let dir = TestDir::new("pref-bad-backend-save");
    let path = dir.file("preferences.json");
    assert!(save_preferences_file(&path, &prefs).is_err());
    assert!(
        !path.exists(),
        "a rejected document must not be written in any form"
    );
    assert!(
        dir.entry_names().is_empty(),
        "no temporary files may survive either: {:?}",
        dir.entry_names()
    );
}

#[test]
fn missing_quantum_backend_in_current_schema_is_malformed_not_defaulted() {
    // Since v2 every writer records the backend. A missing field means the
    // file is truncated, hand-edited or mislabeled — it must not silently
    // default, because defaulting on parse is exactly the silent
    // reinterpretation this layer exists to prevent.
    let prefs = AppPreferencesDto::new_defaults();
    let text = mutate_prefs(&prefs, |v| {
        v.as_object_mut().unwrap().remove("quantum_backend");
    });
    let err = parse_preferences(&text).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
}

#[test]
fn misspelled_quantum_backend_field_is_malformed() {
    // A hand-edit typo produces both an unknown key and a missing required
    // key; either way the document is structurally corrupt, not a preferences
    // file with a default backend.
    let prefs = AppPreferencesDto::new_defaults();
    let text = mutate_prefs(&prefs, |v| {
        let object = v.as_object_mut().unwrap();
        let value = object.remove("quantum_backend").unwrap();
        object.insert("quantum_backned".to_owned(), value);
    });
    let err = parse_preferences(&text).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
}

#[test]
fn quantum_backend_with_wrong_json_type_is_malformed() {
    let prefs = AppPreferencesDto::new_defaults();
    for bad in [
        serde_json::json!(42),
        serde_json::json!(null),
        serde_json::json!(["pyscf"]),
        serde_json::json!({"name": "pyscf"}),
        serde_json::json!(true),
    ] {
        let text = mutate_prefs(&prefs, |v| {
            v["quantum_backend"] = bad.clone();
        });
        let err = parse_preferences(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "value {bad}: got {err:?}"
        );
    }
}

// ===========================================================================
// Preferences v1/v2/v3 → v4 migration
// ===========================================================================

#[test]
fn v1_preferences_migrate_to_current_gaining_the_default_backend_and_no_temperature_override() {
    let prefs = AppPreferencesDto::new_defaults();
    let text = v1_prefs_text(&prefs);
    // The fixture really is a faithful v1 document: version 1, with neither
    // the backend key, the newer xTB temperature key, nor the v4 display
    // toggle.
    assert!(text.contains("\"schema_version\": 1"));
    assert!(!text.contains("quantum_backend"));
    assert!(!text.contains("xtb_electronic_temperature_override_kelvin"));
    assert!(!text.contains("show_bond_orders"));

    let parsed = parse_preferences(&text).expect("an honest v1 document must migrate");
    assert_eq!(parsed.schema_version, PREFERENCES_SCHEMA_VERSION);
    // v1 could not record any backend choice, so the only honest value is the
    // documented initial default — PySCF — never a reinterpretation of file
    // content that does not exist.
    assert_eq!(parsed.quantum_backend, QUANTUM_BACKEND_PYSCF);
    assert_eq!(parsed.quantum_backend, DEFAULT_QUANTUM_BACKEND);
    assert_eq!(parsed.xtb_electronic_temperature_override_kelvin, None);
    assert!(parsed.periodic_table_panel_open);
    assert!(parsed.inspector_panel_open);
    assert!(!parsed.guidance_dismissed);
    assert_eq!(parsed.display, prefs.display);
}

#[test]
fn v1_migration_preserves_every_recorded_value() {
    // Every non-default value a v1 file can express must survive migration
    // exactly; only the absent backend, temperature override and bond-order
    // label toggle are added.
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.periodic_table_panel_open = false;
    prefs.inspector_panel_open = false;
    prefs.guidance_dismissed = true;
    prefs.display.show_bonds = false;
    prefs.display.color_bonds = true;
    prefs.display.show_bond_orders = true;
    prefs.display.show_atom_labels = true;
    prefs.display.show_charge_labels = true;

    let parsed = parse_preferences(&v1_prefs_text(&prefs)).expect("v1 document migrates");
    assert_eq!(parsed.schema_version, PREFERENCES_SCHEMA_VERSION);
    assert_eq!(parsed.quantum_backend, DEFAULT_QUANTUM_BACKEND);
    assert_eq!(parsed.xtb_electronic_temperature_override_kelvin, None);
    assert!(!parsed.periodic_table_panel_open);
    assert!(!parsed.inspector_panel_open);
    assert!(parsed.guidance_dismissed);
    assert!(!parsed.display.show_bonds);
    assert!(parsed.display.color_bonds);
    assert!(
        !parsed.display.show_bond_orders,
        "v1 could not record the bond-order label toggle: even a source document \
         conceptually preferring it must migrate to the documented false default \
         rather than carrying a value the legacy shape never expressed"
    );
    assert!(parsed.display.show_atom_labels);
    assert!(parsed.display.show_charge_labels);
}

#[test]
fn v1_preferences_migrate_through_file_load_and_resave_as_current() {
    let dir = TestDir::new("pref-v1-migration");
    let path = dir.file("preferences.json");
    let prefs = AppPreferencesDto::new_defaults();
    fs::write(&path, v1_prefs_text(&prefs)).unwrap();

    let loaded = load_preferences_file(&path).expect("v1 file loads through migration");
    assert_eq!(loaded.schema_version, PREFERENCES_SCHEMA_VERSION);
    assert_eq!(loaded.quantum_backend, QUANTUM_BACKEND_PYSCF);

    // Persisting the migrated document writes canonical version-4 bytes, so
    // the migration happens exactly once rather than on every load.
    save_preferences_file(&path, &loaded).expect("migrated preferences save");
    let disk_text = fs::read_to_string(&path).unwrap();
    assert!(disk_text.contains("\"schema_version\": 5"));
    assert!(disk_text.contains("\"quantum_backend\": \"pyscf\""));
    assert!(disk_text.contains("\"xtb_electronic_temperature_override_kelvin\": null"));
    assert!(disk_text.contains("\"show_bond_orders\": false"));
    let reloaded = load_preferences_file(&path).expect("resaved v4 file loads");
    assert_eq!(reloaded, loaded);
}

#[test]
fn migrated_v1_document_round_trips_as_canonical_current() {
    let migrated =
        parse_preferences(&v1_prefs_text(&AppPreferencesDto::new_defaults())).expect("v1 migrates");
    let text = serialize_preferences(&migrated).expect("migrated document serializes");
    let reparsed = parse_preferences(&text).expect("serialized migration parses");
    assert_eq!(migrated, reparsed);
    // A migrated default document is byte-identical to a fresh default
    // document: migration invents nothing beyond the documented default.
    assert_eq!(
        text,
        serialize_preferences(&AppPreferencesDto::new_defaults()).unwrap()
    );
}

#[test]
fn v2_preferences_migrate_to_current_with_no_xtb_temperature_override() {
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.quantum_backend = QUANTUM_BACKEND_XTB.to_owned();
    prefs.display.color_bonds = true;
    let text = v2_prefs_text(&prefs);
    assert!(text.contains("\"schema_version\": 2"));
    assert!(text.contains("\"quantum_backend\": \"xtb\""));
    assert!(!text.contains("xtb_electronic_temperature_override_kelvin"));
    assert!(!text.contains("show_bond_orders"));

    let parsed = parse_preferences(&text).expect("an honest v2 document must migrate");
    assert_eq!(parsed.schema_version, PREFERENCES_SCHEMA_VERSION);
    assert_eq!(parsed.quantum_backend, QUANTUM_BACKEND_XTB);
    assert_eq!(parsed.xtb_electronic_temperature_override_kelvin, None);
    assert!(parsed.display.color_bonds);
    assert!(!parsed.display.show_bond_orders);
}

#[test]
fn corrupt_v2_preferences_are_not_silently_reinterpreted() {
    let prefs = AppPreferencesDto::new_defaults();
    for (name, text) in [
        (
            "extra unknown key",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(2);
                let object = v.as_object_mut().unwrap();
                object.remove("xtb_electronic_temperature_override_kelvin");
                object.insert("mystery".to_owned(), serde_json::json!(true));
                strip_v4_display_toggle(v);
            }),
        ),
        (
            "v2-labeled file that already carries the v3 temperature key",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(2);
                // Keep only the anachronistic temperature key under test; strip
                // the even newer v4 display toggle so this case isolates the
                // v2/v3 boundary exactly.
                strip_v4_display_toggle(v);
            }),
        ),
        (
            "v2-labeled file that already carries the v4 bond-order toggle",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(2);
                v.as_object_mut()
                    .unwrap()
                    .remove("xtb_electronic_temperature_override_kelvin");
                // The v4-only display key is deliberately not stripped: no v2
                // writer ever produced it, so it is corruption rather than
                // migration input.
            }),
        ),
        (
            "missing backend key",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(2);
                let object = v.as_object_mut().unwrap();
                object.remove("quantum_backend");
                object.remove("xtb_electronic_temperature_override_kelvin");
                strip_v4_display_toggle(v);
            }),
        ),
    ] {
        let err = parse_preferences(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "{name}: expected MalformedJson, got {err:?}"
        );
    }
}

#[test]
fn v3_preferences_migrate_to_current_preserving_the_xtb_temperature_override() {
    // Version 3 already records the explicit xTB temperature provenance, so
    // unlike the v1/v2 migrations nothing about it is invented: the exact
    // override carries over, and only the inexpressible bond-order label
    // toggle is added with the documented false default.
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.quantum_backend = QUANTUM_BACKEND_XTB.to_owned();
    prefs.xtb_electronic_temperature_override_kelvin = Some(1500.0);
    prefs.display.color_bonds = true;
    prefs.display.show_atom_labels = true;
    let text = v3_prefs_text(&prefs);
    assert!(text.contains("\"schema_version\": 3"));
    assert!(text.contains("\"xtb_electronic_temperature_override_kelvin\": 1500.0"));
    assert!(!text.contains("show_bond_orders"));

    let parsed = parse_preferences(&text).expect("an honest v3 document must migrate");
    assert_eq!(parsed.schema_version, PREFERENCES_SCHEMA_VERSION);
    assert_eq!(parsed.quantum_backend, QUANTUM_BACKEND_XTB);
    assert_eq!(
        parsed.xtb_electronic_temperature_override_kelvin,
        Some(1500.0),
        "v3 recorded exact temperature-override provenance; migration must not \
         drop it back to flag-absent or reinterpret it"
    );
    assert!(parsed.display.color_bonds);
    assert!(parsed.display.show_atom_labels);
    assert!(!parsed.display.show_bond_orders);
}

#[test]
fn v3_migration_preserves_flag_absent_temperature_provenance_exactly() {
    // An explicit JSON null in v3 is exact provenance for "no --etemp flag",
    // distinct from an explicit numeric override. Migration must carry that
    // distinction rather than collapsing it.
    let prefs = AppPreferencesDto::new_defaults();
    let text = v3_prefs_text(&prefs);
    assert!(text.contains("\"xtb_electronic_temperature_override_kelvin\": null"));

    let parsed = parse_preferences(&text).expect("an honest v3 document must migrate");
    assert_eq!(parsed.xtb_electronic_temperature_override_kelvin, None);
    assert!(!parsed.display.show_bond_orders);
}

#[test]
fn v3_preferences_migrate_through_file_load_and_resave_as_current() {
    let dir = TestDir::new("pref-v3-migration");
    let path = dir.file("preferences.json");
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.display.show_atom_labels = true;
    fs::write(&path, v3_prefs_text(&prefs)).unwrap();

    let loaded = load_preferences_file(&path).expect("v3 file loads through migration");
    assert_eq!(loaded.schema_version, PREFERENCES_SCHEMA_VERSION);
    assert!(!loaded.display.show_bond_orders);
    assert!(loaded.display.show_atom_labels);

    // Persisting the migrated document writes canonical version-4 bytes, so
    // the migration happens exactly once rather than on every load.
    save_preferences_file(&path, &loaded).expect("migrated preferences save");
    let disk_text = fs::read_to_string(&path).unwrap();
    assert!(disk_text.contains("\"schema_version\": 5"));
    assert!(disk_text.contains("\"show_bond_orders\": false"));
    let reloaded = load_preferences_file(&path).expect("resaved v4 file loads");
    assert_eq!(reloaded, loaded);
}

#[test]
fn corrupt_v3_preferences_are_not_silently_reinterpreted() {
    let mut xtb_prefs = AppPreferencesDto::new_defaults();
    xtb_prefs.xtb_electronic_temperature_override_kelvin = Some(450.0);
    let prefs = AppPreferencesDto::new_defaults();
    for (name, text) in [
        (
            "extra unknown key",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(3);
                v.as_object_mut()
                    .unwrap()
                    .insert("mystery".to_owned(), serde_json::json!(true));
                strip_v4_display_toggle(v);
            }),
        ),
        (
            "v3-labeled file that already carries the v4 bond-order toggle",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(3);
                // The v4-only display key is deliberately not stripped: no v3
                // writer ever produced it, so it is corruption rather than
                // migration input.
            }),
        ),
        (
            "missing xtb temperature key",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(3);
                v.as_object_mut()
                    .unwrap()
                    .remove("xtb_electronic_temperature_override_kelvin");
                strip_v4_display_toggle(v);
            }),
        ),
        (
            "stringly typed xtb temperature value",
            mutate_prefs(&xtb_prefs, |v| {
                v["schema_version"] = serde_json::json!(3);
                v["xtb_electronic_temperature_override_kelvin"] = serde_json::json!("450");
                strip_v4_display_toggle(v);
            }),
        ),
        (
            "missing display section",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(3);
                v.as_object_mut().unwrap().remove("display");
            }),
        ),
        (
            "missing legacy display toggle",
            mutate_prefs(&prefs, |v| {
                v["schema_version"] = serde_json::json!(3);
                strip_v4_display_toggle(v);
                v.get_mut("display")
                    .and_then(serde_json::Value::as_object_mut)
                    .unwrap()
                    .remove("show_atom_labels");
            }),
        ),
    ] {
        let err = parse_preferences(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "{name}: expected MalformedJson, got {err:?}"
        );
    }
}

#[test]
fn v4_bond_order_toggle_round_trips_exactly() {
    let mut prefs = AppPreferencesDto::new_defaults();
    prefs.display.show_bond_orders = true;

    let text = serialize_preferences(&prefs).expect("v4 preferences serialize");
    assert!(text.contains("\"show_bond_orders\": true"));
    let parsed = parse_preferences(&text).expect("v4 preferences parse");
    assert_eq!(parsed, prefs);
    assert!(parsed.display.show_bond_orders);

    let dir = TestDir::new("pref-bond-order-toggle-roundtrip");
    let path = dir.file("preferences.json");
    save_preferences_file(&path, &prefs).expect("save succeeds");
    let loaded = load_preferences_file(&path).expect("load succeeds");
    assert_eq!(loaded, prefs);
}

#[test]
fn missing_bond_order_toggle_in_v4_is_malformed_not_defaulted() {
    // In schema 4 the field is required: a v4 writer always records it.
    // Missing means truncated, hand-edited or mislabeled JSON — never silent
    // evidence that the user left the labels off.
    let prefs = AppPreferencesDto::new_defaults();
    let text = mutate_prefs(&prefs, |v| {
        v.get_mut("display")
            .and_then(serde_json::Value::as_object_mut)
            .unwrap()
            .remove("show_bond_orders");
    });
    let err = parse_preferences(&text).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
}

#[test]
fn bond_order_toggle_with_wrong_json_type_is_malformed() {
    let prefs = AppPreferencesDto::new_defaults();
    for bad in [
        serde_json::json!(1),
        serde_json::json!(null),
        serde_json::json!("yes"),
        serde_json::json!([true]),
        serde_json::json!({"enabled": true}),
    ] {
        let text = mutate_prefs(&prefs, |v| {
            v["display"]["show_bond_orders"] = bad.clone();
        });
        let err = parse_preferences(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "value {bad}: got {err:?}"
        );
    }
}

#[test]
fn missing_xtb_temperature_override_in_current_schema_is_malformed_not_defaulted() {
    // Since schema 3 the field is required even when null: missing means
    // corrupt or hand-edited JSON, not evidence that the user chose
    // flag-absent mode.
    let prefs = AppPreferencesDto::new_defaults();
    let text = mutate_prefs(&prefs, |v| {
        v.as_object_mut()
            .unwrap()
            .remove("xtb_electronic_temperature_override_kelvin");
    });
    let err = parse_preferences(&text).unwrap_err();
    assert!(matches!(err, FormatError::MalformedJson(_)), "got: {err:?}");
}

#[test]
fn xtb_temperature_override_json_types_and_values_are_strict() {
    let prefs = AppPreferencesDto::new_defaults();
    for bad in [
        serde_json::json!("300"),
        serde_json::json!(true),
        serde_json::json!([300.0]),
        serde_json::json!({"kelvin": 300.0}),
    ] {
        let text = mutate_prefs(&prefs, |v| {
            v["xtb_electronic_temperature_override_kelvin"] = bad.clone();
        });
        let err = parse_preferences(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "value {bad}: got {err:?}"
        );
    }

    for bad in [0.0, -1.0, -300.0] {
        let text = mutate_prefs(&prefs, |v| {
            v["xtb_electronic_temperature_override_kelvin"] = serde_json::json!(bad);
        });
        let errors = expect_validation(parse_preferences(&text).unwrap_err());
        assert_has_kind(
            &errors,
            ValidationIssueKind::InvalidXtbElectronicTemperature,
        );
    }

    for good in [0.001, 300.0, 5000.0] {
        let text = mutate_prefs(&prefs, |v| {
            v["xtb_electronic_temperature_override_kelvin"] = serde_json::json!(good);
        });
        let parsed = parse_preferences(&text).expect("positive finite override parses");
        assert_eq!(
            parsed.xtb_electronic_temperature_override_kelvin,
            Some(good)
        );
    }
}

#[test]
fn nonfinite_xtb_temperature_override_is_rejected_before_writing() {
    // JSON cannot represent these values, but in-memory corruption can. The
    // write path validates before serialization and must not normalize them.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut prefs = AppPreferencesDto::new_defaults();
        prefs.xtb_electronic_temperature_override_kelvin = Some(bad);
        let errors = validate_preferences(&prefs).unwrap_err();
        assert_has_kind(&errors, ValidationIssueKind::NonFiniteNumber);
        assert!(serialize_preferences(&prefs).is_err());
    }
}

#[test]
fn corrupt_v1_preferences_are_not_silently_reinterpreted() {
    let prefs = AppPreferencesDto::new_defaults();
    let mut variants: Vec<(&str, String)> = Vec::new();

    // An extra key no v1 writer ever produced.
    variants.push((
        "extra unknown key",
        mutate_prefs(&prefs, |v| {
            v["schema_version"] = serde_json::json!(1);
            let object = v.as_object_mut().unwrap();
            object.remove("quantum_backend");
            object.remove("xtb_electronic_temperature_override_kelvin");
            object.insert("mystery".to_owned(), serde_json::json!(true));
            strip_v4_display_toggle(v);
        }),
    ));

    // A `quantum_backend` key inside a file labeled version 1 is a corrupt or
    // mislabeled document (a writer that added the field without bumping the
    // version), not migration input — the v1 shape never had this key.
    variants.push((
        "v1-labeled file that already carries quantum_backend",
        mutate_prefs(&prefs, |v| {
            v["schema_version"] = serde_json::json!(1);
            // Keep only the anachronistic backend key under test; remove the
            // even newer temperature key and strip the v4 display toggle so
            // this case isolates the v1/v2 boundary exactly.
            v.as_object_mut()
                .unwrap()
                .remove("xtb_electronic_temperature_override_kelvin");
            strip_v4_display_toggle(v);
        }),
    ));

    // A `show_bond_orders` display key inside a file labeled version 1 is
    // equally corrupt migration input: the v1 display shape never had it.
    variants.push((
        "v1-labeled file that already carries the v4 bond-order toggle",
        mutate_prefs(&prefs, |v| {
            v["schema_version"] = serde_json::json!(1);
            let object = v.as_object_mut().unwrap();
            object.remove("quantum_backend");
            object.remove("xtb_electronic_temperature_override_kelvin");
            // The v4-only display key is deliberately not stripped.
        }),
    ));

    // Missing required v1 content.
    variants.push((
        "missing display section",
        mutate_prefs(&prefs, |v| {
            v["schema_version"] = serde_json::json!(1);
            let object = v.as_object_mut().unwrap();
            object.remove("quantum_backend");
            object.remove("xtb_electronic_temperature_override_kelvin");
            object.remove("display");
        }),
    ));
    variants.push((
        "missing panel toggle",
        mutate_prefs(&prefs, |v| {
            v["schema_version"] = serde_json::json!(1);
            let object = v.as_object_mut().unwrap();
            object.remove("quantum_backend");
            object.remove("xtb_electronic_temperature_override_kelvin");
            object.remove("inspector_panel_open");
            strip_v4_display_toggle(v);
        }),
    ));

    // Wrong types inside an otherwise v1-shaped document.
    variants.push((
        "wrong type for a v1 boolean",
        mutate_prefs(&prefs, |v| {
            v["schema_version"] = serde_json::json!(1);
            let object = v.as_object_mut().unwrap();
            object.remove("quantum_backend");
            object.remove("xtb_electronic_temperature_override_kelvin");
            object.insert(
                "guidance_dismissed".to_owned(),
                serde_json::json!("yes, dismissed"),
            );
            strip_v4_display_toggle(v);
        }),
    ));

    for (name, text) in variants {
        let err = parse_preferences(&text).unwrap_err();
        assert!(
            matches!(err, FormatError::MalformedJson(_)),
            "{name}: expected MalformedJson, got {err:?}"
        );
    }
}

#[test]
fn unsupported_preferences_versions_are_rejected_before_full_parsing() {
    // Versions 1, 2 and 3 migrate and version 4 is current; everything else —
    // older, newer or nonsensical — is an explicit unsupported-version error.
    let prefs = AppPreferencesDto::new_defaults();
    for bad_version in [0, 6, 99, -1] {
        let text = mutate_prefs(&prefs, |v| {
            v["schema_version"] = serde_json::json!(bad_version);
        });
        let err = parse_preferences(&text).unwrap_err();
        match err {
            FormatError::UnsupportedVersion { found, supported } => {
                assert_eq!(found, bad_version);
                assert_eq!(supported, "schema version 1, 2, 3, 4 or 5");
            }
            other => panic!("version {bad_version}: expected UnsupportedVersion, got {other:?}"),
        }
    }

    // Even a future-version file whose shape this build cannot parse at all
    // reports the version problem rather than a confusing structural one.
    let future = r#"{
        "format": "interactive-qc-preferences",
        "schema_version": 6,
        "panels": "a shape that does not exist in v5"
    }"#;
    let err = parse_preferences(future).unwrap_err();
    match err {
        FormatError::UnsupportedVersion { found, .. } => assert_eq!(found, 6),
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }
}
