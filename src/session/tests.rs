//! Internal tests for the session aggregate and persistence adapter.

use super::*;
use crate::domain::{
    AnalysisConfidence, AnalysisProvenance, AtomId, AtomSpec, BondAnalysisMode, BondEndpoints,
    BondOrder, CalculationGeneration, CanonicalSolvent, CommandEffect, ConnectivityStatus,
    DomainCommand, ImplicitSolvationModel, Multiplicity, MultiplicitySelection, NuclearSpecies,
    Position, QuantumBondOrderObservation, SolvationEnvironment, UndoRedoDirection, UnitlessRatio,
    Velocity,
};
use crate::persistence::fingerprint::{
    FINGERPRINT_ALGORITHM, compute_scene_fingerprint, format_fingerprint,
};
use crate::persistence::scene::{
    AtomDto, BondAnalysisCacheDto, BondAnalysisSettingsDto, CachedBondDto, CanonicalSolventDto,
    ElectronicStateDto, GeneratorStateDto, ImplicitSolvationDto, ImplicitSolvationModelDto,
    LangevinSettingsDto, MethodInfoDto, RandomStateDto, SCENE_FORMAT_TAG, SCENE_SCHEMA_VERSION,
    SceneDto, SceneSettingsDto, SolvationEnvironmentDto, ThermostatDto, Vec3Dto,
};
use crate::persistence::validate::{
    ValidationIssue, ValidationIssueKind, validate_scene, validate_scene_authoritative,
    validate_scene_cache,
};
use crate::persistence::{FormatError, PersistenceError, ValidationErrors};
use crate::simulation::{
    AchievedSpeedMeasurement, CalculationFailure, CalculationFailureKind, CalculationStatus,
    CalculationToken, CommitStepError, Friction, IntegratorAtomInput, Kelvin, KeyedForce,
    LangevinSettings, PlaybackState, RngStateError, StepWork, ThermostatSettings,
    XOSHIRO256_STAR_STAR_ALGORITHM, langevin_step, sample_langevin_noise_for_atoms,
    validate_cartesian_forces_electronvolt_per_angstrom, velocity_verlet_finish,
    velocity_verlet_positions,
};

type JsonValueMutation = fn(&mut serde_json::Value);

fn atom_dto(
    id: i64,
    proton_count: i64,
    neutron_count: i64,
    input_electron_count: i64,
    input_multiplicity: i64,
    x: f64,
    velocity: Vec3Dto,
) -> AtomDto {
    AtomDto {
        id,
        proton_count,
        neutron_count,
        input_electron_count,
        input_multiplicity,
        position_angstrom: Vec3Dto { x, y: 0.0, z: 0.0 },
        velocity_angstrom_per_fs: velocity,
    }
}

/// Two-atom schema-v2 DTO with two configured input electrons and a singlet
/// total state. The distribution is input bookkeeping only.
fn valid_dto() -> SceneDto {
    SceneDto {
        format: SCENE_FORMAT_TAG.to_owned(),
        schema_version: SCENE_SCHEMA_VERSION,
        next_atom_id: 3,
        calculation_generation: 4,
        atoms: vec![
            atom_dto(
                1,
                1,
                0,
                1,
                2,
                0.0,
                Vec3Dto {
                    x: 0.01,
                    y: -0.02,
                    z: 0.03,
                },
            ),
            atom_dto(2, 1, 0, 1, 2, 0.74, Vec3Dto::ZERO),
        ],
        electronic_state: ElectronicStateDto {
            total_electron_count: 2,
            total_multiplicity: 1,
        },
        solvation: SolvationEnvironmentDto::GasPhase,
        random: RandomStateDto {
            seed: 0x5eed_cafe_f00d_beef,
            generator: GeneratorStateDto {
                algorithm: XOSHIRO256_STAR_STAR_ALGORITHM.to_owned(),
                state_words: vec![1, 2, 3, 4],
            },
        },
        method: MethodInfoDto {
            backend: None,
            backend_version: None,
            method_name: None,
            method_version: None,
            periodic_table_data_version: Some("test-reference-data-v1".to_owned()),
        },
        simulation_time_fs: 12.5,
        timestep_fs: 0.25,
        thermostat: ThermostatDto::Off,
        settings: SceneSettingsDto {
            requested_speed: 1.5,
            bond_analysis: BondAnalysisSettingsDto::default(),
        },
        bond_analysis_cache: None,
    }
}

/// Attach a structurally valid cache. One endpoint pair is deliberately written
/// in reverse order and one scalar is negative: both are representable in the
/// display-only file cache, even though negative orders are not domain
/// `BondOrder` values.
fn attach_valid_cache(dto: &mut SceneDto) {
    dto.bond_analysis_cache = Some(BondAnalysisCacheDto {
        generation: dto.calculation_generation,
        fingerprint_algorithm: FINGERPRINT_ALGORITHM.to_owned(),
        fingerprint: "0000000000000000".to_owned(),
        bonds: vec![CachedBondDto {
            // Deliberately reversed endpoint order; writers canonicalize it.
            atom_a: 2,
            atom_b: 1,
            bond_order: -0.04,
        }],
    });

    let fingerprint = compute_scene_fingerprint(dto);
    if let Some(cache) = &mut dto.bond_analysis_cache {
        cache.fingerprint = format_fingerprint(fingerprint);
    }
}

fn flip_first_fingerprint_hex_digit(fingerprint: &mut String) {
    let mut chars: Vec<char> = fingerprint.chars().collect();
    chars[0] = if chars[0] == '0' { '1' } else { '0' };
    *fingerprint = chars.into_iter().collect();
}

fn validation_issue_shape(issues: &[ValidationIssue]) -> Vec<(&str, ValidationIssueKind)> {
    issues
        .iter()
        .map(|issue| (issue.path.as_str(), issue.kind))
        .collect()
}

fn assert_session_file_error_is_malformed_json(case: &str, error: SessionFileError) {
    match error {
        SessionFileError::Persistence(PersistenceError::Content {
            source: FormatError::MalformedJson(_),
            ..
        }) => {}
        other => panic!("{case}: expected malformed-JSON document corruption, got {other:?}"),
    }
}

fn write_json_value(path: &std::path::Path, value: &serde_json::Value) {
    let mut json = serde_json::to_string_pretty(value).expect("test JSON serializes");
    json.push('\n');
    std::fs::write(path, json).expect("write test scene JSON");
}

fn assert_invalid_scene_has_kind(error: AdapterError, kind: ValidationIssueKind) {
    match error {
        AdapterError::InvalidSceneDto(errors) => {
            assert!(
                errors.of_kind(kind).next().is_some(),
                "expected validation issue kind {kind:?}, got {errors:?}"
            );
        }
        other => panic!("expected InvalidSceneDto, got {other:?}"),
    }
}

fn write_dto_json(path: &std::path::Path, dto: &SceneDto) {
    let mut json = serde_json::to_string_pretty(dto).expect("test DTO serializes");
    json.push('\n');
    std::fs::write(path, json).expect("write test scene JSON");
}

fn manual_atom_spec(
    z: u16,
    neutron_count: u16,
    input_electron_count: u32,
    input_multiplicity: u32,
    position: Position,
    velocity: Velocity,
) -> AtomSpec {
    AtomSpec::manual(
        NuclearSpecies::new(z, neutron_count).expect("valid test species"),
        input_electron_count,
        Multiplicity::new(input_multiplicity).expect("valid test multiplicity"),
        position,
        velocity,
    )
    .expect("valid test atom specification")
}

fn add_manual_atom(
    session: &mut SessionState,
    z: u16,
    neutron_count: u16,
    input_electron_count: u32,
    input_multiplicity: u32,
    position: Position,
    velocity: Velocity,
) -> crate::domain::AtomId {
    let spec = manual_atom_spec(
        z,
        neutron_count,
        input_electron_count,
        input_multiplicity,
        position,
        velocity,
    );
    let outcome = session
        .apply_command(DomainCommand::add_atom(
            spec,
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("test atom addition should be valid");
    match outcome.outcome().effect() {
        CommandEffect::AtomAdded { atom_id } => *atom_id,
        other => panic!("expected AtomAdded effect, got {other:?}"),
    }
}

fn add_neutral_test_atom(
    session: &mut SessionState,
    z: u16,
    neutron_count: u16,
    x: f64,
) -> crate::domain::AtomId {
    let input_multiplicity = if z.is_multiple_of(2) { 1 } else { 2 };
    add_manual_atom(
        session,
        z,
        neutron_count,
        u32::from(z),
        input_multiplicity,
        Position::new(x, 0.0, 0.0).expect("finite test position"),
        Velocity::zero(),
    )
}

/// Publicly inspectable controller state used to prove rejected undo/redo does
/// not mutate scheduling, lifecycle, time or generation bookkeeping.
#[derive(Debug, PartialEq)]
struct ControllerSnapshot {
    playback: PlaybackState,
    timestep_fs: f64,
    requested_speed_ratio: f64,
    backlog_capacity: usize,
    accumulator_remainder_fs: f64,
    queued_steps: Vec<StepWork>,
    calculation: CalculationStatus,
    simulation_time_fs: f64,
    authoritative_generation: u64,
    achieved_speed: AchievedSpeedMeasurement,
}

fn controller_snapshot(session: &SessionState) -> ControllerSnapshot {
    let controller = session.controller();
    ControllerSnapshot {
        playback: controller.playback_state(),
        timestep_fs: controller.timestep().as_femtoseconds(),
        requested_speed_ratio: controller.requested_speed().as_f64(),
        backlog_capacity: controller.backlog_policy().max_uncommitted_steps(),
        accumulator_remainder_fs: controller.accumulator_remainder().as_f64(),
        queued_steps: controller.queued_steps().copied().collect(),
        calculation: controller.calculation_status(),
        simulation_time_fs: controller.simulation_time().as_f64(),
        authoritative_generation: controller.authoritative_generation(),
        achieved_speed: controller.achieved_speed(),
    }
}

// ===========================================================================
// Exact localized session error text and source-chain regressions
// ===========================================================================
//
// These fixtures construct error variants directly. The hard-coded expected
// strings are the byte-for-byte default en-US output produced by the legacy
// thiserror derives. Lower-level error and validation strings are diagnostic
// data payloads: they are asserted here only with small deterministic fixtures
// so the session-layer structural wording cannot drift silently.

fn session_multiline_validation_fixture() -> ValidationErrors {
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

fn assert_no_error_source(error: &impl std::error::Error) {
    assert!(
        std::error::Error::source(error).is_none(),
        "expected an empty Error::source chain, got a source for {error:?}"
    );
}

#[test]
fn adapter_error_display_matches_default_english_exactly_for_every_variant() {
    let cases = [
        (
            AdapterError::WrongFormat {
                expected: "interactive-qc-scene",
                found: "interactive-qc-preferences".to_owned(),
            },
            "not a document of type interactive-qc-scene: format field is \"interactive-qc-preferences\"",
        ),
        (
            AdapterError::UnsupportedSchemaVersion {
                found: 99,
                supported: 3,
            },
            "unsupported scene schema version 99; this adapter supports version 3",
        ),
        (
            AdapterError::InvalidSceneDto(session_multiline_validation_fixture()),
            concat!(
                "scene DTO validation failed:\n",
                "2 validation problems detected:\n",
                "  1. atoms[1].id: atom id 1 is used by more than one atom\n",
                "  2. timestep_fs: timestep must be positive, got -1\n",
            ),
        ),
        (
            AdapterError::IntegerNarrowing {
                path: "atoms[0].proton_count".to_owned(),
                value: i128::MAX,
                target: "u16",
            },
            "atoms[0].proton_count: integer value 170141183460469231731687303715884105727 cannot be represented as u16",
        ),
        (
            AdapterError::InvalidQuantity {
                path: "timestep_fs".to_owned(),
                value: -0.25,
                requirement: "must be positive",
            },
            "timestep_fs: invalid numeric value -0.25: must be positive",
        ),
        (
            AdapterError::InvalidRngAlgorithm {
                expected: XOSHIRO256_STAR_STAR_ALGORITHM,
                found: "not-xoshiro".to_owned(),
            },
            "unsupported random-generator algorithm \"not-xoshiro\"; expected \"xoshiro256starstar\"",
        ),
        (
            AdapterError::InvalidRngStateLength {
                expected: 4,
                found: 3,
            },
            "xoshiro256** state must contain exactly 4 words, got 3",
        ),
        (
            AdapterError::InvalidRngState {
                source: RngStateError::AllZeroState,
            },
            "invalid xoshiro256** state: xoshiro256** state must not be all zero",
        ),
        (
            AdapterError::InvalidCache {
                path: "bond_analysis_cache.bonds[0]".to_owned(),
                reason: "cache endpoint payload remains diagnostic data".to_owned(),
            },
            "bond_analysis_cache.bonds[0]: invalid display connectivity cache: cache endpoint payload remains diagnostic data",
        ),
        (
            AdapterError::InvalidMethodMetadata {
                path: "method.backend_version".to_owned(),
                reason: "version payload remains diagnostic data".to_owned(),
            },
            "method.backend_version: invalid method metadata: version payload remains diagnostic data",
        ),
        (
            AdapterError::DomainValidation {
                path: "atoms[1].velocity".to_owned(),
                source: DomainError::IntegratedAtomStateCountMismatch {
                    expected: 2,
                    supplied: 1,
                },
            },
            "atoms[1].velocity: domain validation failed: integrated atom state count mismatch: scene has 2 atoms but result supplied 1",
        ),
    ];

    assert_eq!(
        cases.len(),
        11,
        "this regression must enumerate every AdapterError variant"
    );
    for (error, expected) in cases {
        assert_eq!(
            error.to_string(),
            expected,
            "display mismatch for {error:?}"
        );
    }
}

#[test]
fn adapter_error_sources_match_the_legacy_thiserror_chains() {
    for error in [
        AdapterError::WrongFormat {
            expected: "interactive-qc-scene",
            found: "other".to_owned(),
        },
        AdapterError::UnsupportedSchemaVersion {
            found: 99,
            supported: 3,
        },
        AdapterError::IntegerNarrowing {
            path: "atoms[0].id".to_owned(),
            value: -1,
            target: "u64",
        },
        AdapterError::InvalidQuantity {
            path: "simulation_time_fs".to_owned(),
            value: -1.0,
            requirement: "must be non-negative",
        },
        AdapterError::InvalidRngAlgorithm {
            expected: XOSHIRO256_STAR_STAR_ALGORITHM,
            found: "other".to_owned(),
        },
        AdapterError::InvalidRngStateLength {
            expected: 4,
            found: 0,
        },
        AdapterError::InvalidCache {
            path: "bond_analysis_cache".to_owned(),
            reason: "cache payload".to_owned(),
        },
        AdapterError::InvalidMethodMetadata {
            path: "method".to_owned(),
            reason: "metadata payload".to_owned(),
        },
    ] {
        assert_no_error_source(&error);
    }

    let validation_error = AdapterError::InvalidSceneDto(session_multiline_validation_fixture());
    let validation_source = std::error::Error::source(&validation_error)
        .expect("InvalidSceneDto's annotated payload was and remains the first source link")
        .downcast_ref::<ValidationErrors>()
        .expect("the InvalidSceneDto source must remain the original ValidationErrors batch");
    assert_eq!(validation_source.issues.len(), 2);
    assert_no_error_source(validation_source);

    let rng_error = AdapterError::InvalidRngState {
        source: RngStateError::AllZeroState,
    };
    let rng_source = std::error::Error::source(&rng_error)
        .expect("the source-named RNG payload was and remains the first source link")
        .downcast_ref::<RngStateError>()
        .expect("the InvalidRngState source must remain the original RngStateError");
    assert_eq!(*rng_source, RngStateError::AllZeroState);
    assert_no_error_source(rng_source);

    let domain_error = AdapterError::DomainValidation {
        path: "scene".to_owned(),
        source: DomainError::NoUndoHistory,
    };
    let domain_source = std::error::Error::source(&domain_error)
        .expect("the source-named domain payload was and remains the first source link")
        .downcast_ref::<DomainError>()
        .expect("the DomainValidation source must remain the original DomainError");
    assert!(matches!(domain_source, DomainError::NoUndoHistory));
    assert_no_error_source(domain_source);
}

#[test]
fn undo_redo_error_display_matches_default_english_exactly_for_every_variant() {
    let simulation_time =
        crate::simulation::Femtoseconds::new(12.5).expect("finite positive test time");
    let cases = [
        (
            SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
                direction: UndoRedoDirection::Undo,
                simulation_time,
            },
            "structural undo is unavailable because committed simulation time is 12.5 fs; undo/redo cannot rewind simulation time. Apply the desired correction as a new forward-time edit.",
        ),
        (
            SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
                direction: UndoRedoDirection::Redo,
                simulation_time,
            },
            "structural redo is unavailable because committed simulation time is 12.5 fs; undo/redo cannot rewind simulation time. Apply the desired correction as a new forward-time edit.",
        ),
        (
            SessionUndoRedoError::Domain(DomainError::NoUndoHistory),
            "there is no command available to undo",
        ),
    ];

    assert_eq!(
        cases.len(),
        3,
        "both undo/redo direction renderings and the transparent Domain variant are covered"
    );
    for (error, expected) in cases {
        assert_eq!(
            error.to_string(),
            expected,
            "display mismatch for {error:?}"
        );
    }
}

#[test]
fn undo_redo_error_sources_and_from_conversion_match_legacy_transparent_behavior() {
    let nonzero = SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
        direction: UndoRedoDirection::Undo,
        simulation_time: crate::simulation::Femtoseconds::new(0.5)
            .expect("finite positive test time"),
    };
    assert_no_error_source(&nonzero);

    let error: SessionUndoRedoError = DomainError::NoUndoHistory.into();
    assert!(matches!(
        &error,
        SessionUndoRedoError::Domain(DomainError::NoUndoHistory)
    ));
    // Transparent thiserror wrappers forward the wrapped error's own source.
    // DomainError currently has no sources, so inserting it as a new link here
    // would violate the legacy observable chain.
    assert_no_error_source(&error);
}

#[test]
fn integration_error_display_matches_default_english_exactly_for_every_variant() {
    let cases = [
        (
            SessionIntegrationError::InvalidIntegratedState(
                DomainError::IntegratedAtomStateCountMismatch {
                    expected: 1,
                    supplied: 0,
                },
            ),
            "invalid integrated atom state: integrated atom state count mismatch: scene has 1 atoms but result supplied 0",
        ),
        (
            SessionIntegrationError::NonEmptyScene { atom_count: 3 },
            "zero-atom step bookkeeping cannot be used for a scene containing 3 atoms",
        ),
        (
            SessionIntegrationError::StepCommit(CommitStepError::PlaybackPaused),
            "simulation step commit failed: playback is paused; the ready step is retained but cannot be committed",
        ),
    ];

    assert_eq!(
        cases.len(),
        3,
        "this regression must enumerate every SessionIntegrationError variant"
    );
    for (error, expected) in cases {
        assert_eq!(
            error.to_string(),
            expected,
            "display mismatch for {error:?}"
        );
    }
}

#[test]
fn integration_error_sources_and_from_conversions_match_the_legacy_thiserror_chains() {
    let domain_error: SessionIntegrationError = DomainError::IntegratedAtomStateCountMismatch {
        expected: 2,
        supplied: 1,
    }
    .into();
    assert!(matches!(
        &domain_error,
        SessionIntegrationError::InvalidIntegratedState(
            DomainError::IntegratedAtomStateCountMismatch {
                expected: 2,
                supplied: 1
            }
        )
    ));
    let domain_source = std::error::Error::source(&domain_error)
        .expect("the #[from] domain payload was and remains the first source link")
        .downcast_ref::<DomainError>()
        .expect("the InvalidIntegratedState source must remain the original DomainError");
    assert!(matches!(
        domain_source,
        DomainError::IntegratedAtomStateCountMismatch {
            expected: 2,
            supplied: 1
        }
    ));
    assert_no_error_source(domain_source);

    let step_error: SessionIntegrationError = CommitStepError::PlaybackPaused.into();
    assert!(matches!(
        &step_error,
        SessionIntegrationError::StepCommit(CommitStepError::PlaybackPaused)
    ));
    let step_source = std::error::Error::source(&step_error)
        .expect("the #[from] commit payload was and remains the first source link")
        .downcast_ref::<CommitStepError>()
        .expect("the StepCommit source must remain the original CommitStepError");
    assert_eq!(*step_source, CommitStepError::PlaybackPaused);
    assert_no_error_source(step_source);

    assert_no_error_source(&SessionIntegrationError::NonEmptyScene { atom_count: 1 });
}

#[test]
fn session_file_error_display_matches_default_english_exactly_for_every_variant() {
    let cases = [
        (
            SessionFileError::Adapter(AdapterError::InvalidSceneDto(
                session_multiline_validation_fixture(),
            )),
            concat!(
                "session conversion failed: scene DTO validation failed:\n",
                "2 validation problems detected:\n",
                "  1. atoms[1].id: atom id 1 is used by more than one atom\n",
                "  2. timestep_fs: timestep must be positive, got -1\n",
            ),
        ),
        (
            SessionFileError::Persistence(PersistenceError::content(
                std::path::PathBuf::from("scenes/corrupt.json"),
                FormatError::Validation(session_multiline_validation_fixture()),
            )),
            concat!(
                "scene file persistence failed: invalid content in `scenes/corrupt.json`: validation failed:\n",
                "2 validation problems detected:\n",
                "  1. atoms[1].id: atom id 1 is used by more than one atom\n",
                "  2. timestep_fs: timestep must be positive, got -1\n",
            ),
        ),
    ];

    assert_eq!(
        cases.len(),
        2,
        "this regression must enumerate every SessionFileError variant"
    );
    for (error, expected) in cases {
        assert_eq!(
            error.to_string(),
            expected,
            "display mismatch for {error:?}"
        );
        assert!(
            error.to_string().ends_with('\n'),
            "the multiline validation payload's trailing newline must survive both wrappers"
        );
    }
}

#[test]
fn session_file_error_sources_and_from_conversions_match_the_legacy_thiserror_chains() {
    let adapter_file_error: SessionFileError = AdapterError::InvalidRngState {
        source: RngStateError::AllZeroState,
    }
    .into();
    assert!(matches!(
        &adapter_file_error,
        SessionFileError::Adapter(AdapterError::InvalidRngState {
            source: RngStateError::AllZeroState
        })
    ));
    let adapter_source = std::error::Error::source(&adapter_file_error)
        .expect("the #[from] adapter payload was and remains the first source link")
        .downcast_ref::<AdapterError>()
        .expect("the SessionFileError::Adapter source must remain the original AdapterError");
    let rng_source = std::error::Error::source(adapter_source)
        .expect("the nested adapter source chain must remain intact")
        .downcast_ref::<RngStateError>()
        .expect("the nested source must remain the original RngStateError");
    assert_eq!(*rng_source, RngStateError::AllZeroState);
    assert_no_error_source(rng_source);

    let persistence_file_error: SessionFileError = PersistenceError::content(
        std::path::PathBuf::from("scene.json"),
        FormatError::Validation(session_multiline_validation_fixture()),
    )
    .into();
    assert!(matches!(
        &persistence_file_error,
        SessionFileError::Persistence(PersistenceError::Content {
            source: FormatError::Validation(_),
            ..
        })
    ));
    let persistence_source = std::error::Error::source(&persistence_file_error)
        .expect("the #[from] persistence payload was and remains the first source link")
        .downcast_ref::<PersistenceError>()
        .expect(
            "the SessionFileError::Persistence source must remain the original PersistenceError",
        );
    let format_source = std::error::Error::source(persistence_source)
        .expect("the nested persistence source chain must remain intact")
        .downcast_ref::<FormatError>()
        .expect("the nested source must remain the original FormatError");
    assert!(matches!(format_source, FormatError::Validation(_)));
    assert_no_error_source(format_source);
}

#[test]
fn display_cache_error_display_matches_default_english_exactly_for_every_variant() {
    let cases = [
        (
            DisplayCacheError::NonFiniteBondOrder,
            "cached display bond order must be finite",
        ),
        (
            DisplayCacheError::DuplicateBondEndpoints {
                first: AtomId::new(1).expect("nonzero atom ID"),
                second: AtomId::new(2).expect("nonzero atom ID"),
            },
            "duplicate cached display bond endpoint pair atom-1-atom-2",
        ),
        (
            DisplayCacheError::MissingAtom {
                id: AtomId::new(7).expect("nonzero atom ID"),
            },
            "cached display bond references missing atom atom-7",
        ),
        (
            DisplayCacheError::StaleGeneration {
                cache_generation: 3,
                current_generation: 4,
            },
            "display cache generation 3 does not match current calculation generation 4",
        ),
    ];

    assert_eq!(
        cases.len(),
        4,
        "this regression must enumerate every DisplayCacheError variant"
    );
    for (error, expected) in cases {
        assert_eq!(
            error.to_string(),
            expected,
            "display mismatch for {error:?}"
        );
        assert_no_error_source(&error);
    }
}

#[test]
fn session_dto_round_trip_preserves_authoritative_state_metadata_and_settings() {
    let mut session = SessionState::new(42);
    let first_position = Position::new(0.1, -0.2, 0.3).expect("finite position");
    let first_velocity = Velocity::new(0.01, -0.02, 0.03).expect("finite velocity");
    let first = add_manual_atom(&mut session, 1, 1, 1, 2, first_position, first_velocity);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);

    let thresholds = crate::domain::BondAnalysisThresholds::new(
        BondOrder::new(0.4).expect("valid bond order"),
        BondOrder::new(0.2).expect("valid bond order"),
        UnitlessRatio::new(1.1).expect("valid ratio"),
        UnitlessRatio::new(1.4).expect("valid ratio"),
    )
    .expect("valid hysteresis thresholds");
    assert!(session.set_bond_analysis_configuration(
        crate::domain::BondAnalysisMode::DistanceFallback,
        thresholds,
    ));
    let method = MethodMetadata::new(
        Some("test-backend".to_owned()),
        Some("1.2.3".to_owned()),
        Some("test-method".to_owned()),
        Some("4.5.6".to_owned()),
        Some("reference-data-test".to_owned()),
    );
    assert!(session.set_method_metadata(method.clone()));

    let friction = Friction::from_per_ps(2.5).expect("valid friction");
    let thermostat = ThermostatSettings::Langevin(LangevinSettings::new(
        Kelvin::new(310.0).expect("valid temperature"),
        friction,
    ));
    session.set_thermostat(thermostat);
    let solvation =
        SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
    session
        .apply_command(DomainCommand::set_solvation_environment(solvation))
        .expect("typed solvation command should apply");
    session
        .controller_mut()
        .set_timestep_fs(0.25)
        .expect("valid timestep");
    session
        .controller_mut()
        .set_requested_speed_ratio(1.25)
        .expect("valid speed");
    for _ in 0..5 {
        let _ = session.rng_mut().next_u64();
    }

    let dto = session_to_scene_dto(&session).expect("session should convert to DTO");
    assert_eq!(dto.schema_version, SCENE_SCHEMA_VERSION);
    assert_eq!(dto.format, SCENE_FORMAT_TAG);
    assert_eq!(dto.atoms.len(), 2);
    assert!(
        dto.atoms
            .iter()
            .all(|atom| atom.input_electron_count == 1 && atom.input_multiplicity == 2)
    );
    validate_scene(&dto).expect("adapter output should be a valid scene document");
    assert_eq!(
        dto.solvation,
        SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
            model: ImplicitSolvationModelDto::Alpb,
            solvent: CanonicalSolventDto::Water,
        })
    );

    let restored = scene_dto_to_session(&dto).expect("valid DTO should convert to session");
    assert_eq!(restored.scene().solvation_environment(), solvation);
    assert_eq!(restored.scene().atom_count(), 2);
    assert_eq!(
        restored.scene().next_atom_id(),
        session.scene().next_atom_id()
    );
    assert_eq!(
        restored.calculation_generation(),
        session.calculation_generation()
    );
    assert_eq!(restored.rng().seed(), session.rng().seed());
    assert_eq!(restored.rng().state(), session.rng().state());
    assert_eq!(restored.bond_analysis_thresholds(), thresholds);
    assert_eq!(
        restored.bond_analysis_mode(),
        crate::domain::BondAnalysisMode::DistanceFallback
    );
    assert_eq!(restored.method_metadata(), &method);

    let restored_first = restored
        .scene()
        .atom(first)
        .expect("first atom should exist");
    assert_eq!(restored_first.position(), first_position);
    assert_eq!(restored_first.velocity(), first_velocity);
    assert_eq!(restored_first.species().z(), 1);
    assert_eq!(restored_first.species().neutron_count(), 1);
    assert_eq!(restored_first.input_electron_count(), 1);
    assert_eq!(restored_first.input_multiplicity().get(), 2);
    assert!(restored.scene().atom(second).is_some());
    assert_eq!(
        restored.scene().electronic_state().total_electron_count(),
        2
    );
    assert_eq!(restored.scene().electronic_state().multiplicity().get(), 1);

    match restored.thermostat() {
        ThermostatSettings::Langevin(settings) => {
            assert!((settings.friction().as_per_ps() - 2.5).abs() < 1.0e-12);
            assert!((settings.target_temperature().as_f64() - 310.0).abs() < 1.0e-12);
        }
        other => panic!("expected Langevin thermostat, got {other:?}"),
    }
    assert!((restored.controller().timestep().as_femtoseconds() - 0.25).abs() < 1.0e-15);
    assert!((restored.controller().requested_speed().as_f64() - 1.25).abs() < 1.0e-15);
}

#[test]
fn empty_session_round_trips_as_valid_zero_electron_state() {
    let session = SessionState::new(9);
    let dto = session_to_scene_dto(&session).expect("empty session should convert");
    validate_scene(&dto).expect("empty session DTO should be valid");
    assert!(dto.atoms.is_empty());
    assert_eq!(dto.electronic_state.total_electron_count, 0);
    assert_eq!(dto.electronic_state.total_multiplicity, 1);

    let restored = scene_dto_to_session(&dto).expect("empty DTO should load");
    assert_eq!(restored.scene().atom_count(), 0);
    assert_eq!(restored.scene().next_atom_id(), 1);
}

#[test]
fn schema_v3_dto_round_trip_is_exact_when_input_is_canonical_and_uncached() {
    let dto = valid_dto();
    let session = scene_dto_to_session(&dto).expect("valid DTO should load");
    let out = session_to_scene_dto(&session).expect("loaded session should convert back");
    assert_eq!(out, dto);
}

#[test]
fn loading_pauses_empties_history_and_leaves_no_in_flight_work() {
    const {
        assert!(
            crate::persistence::LOADED_SCENE_STARTS_PAUSED,
            "the persistence pause-on-load contract must remain enabled"
        );
    }
    let dto = valid_dto();
    let session = scene_dto_to_session(&dto).expect("valid DTO should load");

    assert_eq!(session.controller().playback_state(), PlaybackState::Paused);
    assert_eq!(session.controller().uncommitted_step_count(), 0);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    assert_eq!(session.controller().simulation_time().as_f64(), 12.5);
    assert_eq!(session.controller().accumulator_remainder().as_f64(), 0.0);
    assert_eq!(session.scene().undo_len(), 0);
    assert_eq!(session.scene().redo_len(), 0);
    assert_eq!(session.scene().next_bond_id(), 1);
    assert_eq!(session.scene().structure_revision(), 0);
    assert!(!session.scene().can_undo());
    assert!(!session.scene().can_redo());
}

#[test]
fn exact_rng_state_continues_the_same_sequence() {
    let mut original = SessionState::new(0x1234_5678_9abc_def0);
    for _ in 0..7 {
        let _ = original.rng_mut().next_u64();
    }

    let dto = session_to_scene_dto(&original).expect("session should convert");
    assert_eq!(
        dto.random.generator.algorithm,
        XOSHIRO256_STAR_STAR_ALGORITHM
    );
    assert_eq!(dto.random.generator.state_words.len(), 4);

    let mut restored = scene_dto_to_session(&dto).expect("DTO should load");
    assert_eq!(restored.rng().seed(), original.rng().seed());
    assert_eq!(restored.rng().state(), original.rng().state());
    for _ in 0..64 {
        assert_eq!(original.rng_mut().next_u64(), restored.rng_mut().next_u64());
    }
}

#[test]
fn committed_langevin_step_rng_state_round_trips_exactly_through_file() {
    // This is a deterministic lifecycle test of the session/persistence
    // boundary, not scientific validation of dynamics. The zero force batch is
    // an explicit test input to the numerical kernel; no backend result is
    // fabricated or inferred.
    let seed = 0x1a2b_3c4d_5e6f_7788;
    let mut session = SessionState::new(seed);
    let position = Position::new(0.2, -0.1, 0.3).expect("finite position");
    let velocity = Velocity::new(0.01, -0.02, 0.03).expect("finite velocity");
    let atom_id = add_manual_atom(&mut session, 1, 0, 1, 2, position, velocity);
    let langevin = LangevinSettings::new(
        Kelvin::new(310.0).expect("valid temperature"),
        Friction::from_per_ps(2.5).expect("valid friction"),
    );
    session.set_thermostat(ThermostatSettings::Langevin(langevin));

    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start");

    let atom = session
        .scene()
        .atom(atom_id)
        .expect("test atom should exist");
    let atoms = [IntegratorAtomInput::from_raw_parts(
        atom_id,
        atom.position(),
        atom.velocity(),
        1.007_825_031_9,
    )];

    // Mirror the commit-only RNG ownership contract: sample into a token-bound
    // candidate while the authoritative session RNG remains unchanged until the
    // corresponding step has actually committed.
    let authoritative_rng_before = session.rng().clone();
    let mut commit_candidate_rng = authoritative_rng_before.clone();
    let noise = sample_langevin_noise_for_atoms(&atoms, &mut commit_candidate_rng)
        .expect("one unique atom ID should sample Langevin noise");
    assert_ne!(
        commit_candidate_rng.state(),
        authoritative_rng_before.state(),
        "one atom must consume six standard-normal draws"
    );
    assert_eq!(
        session.rng().state(),
        authoritative_rng_before.state(),
        "sampling the candidate must not advance authoritative RNG state before commit"
    );

    let zero_forces = [KeyedForce::new(atom_id, [0.0, 0.0, 0.0])];
    let states = langevin_step(
        &atoms,
        session.controller().timestep().as_femtoseconds(),
        langevin,
        &noise,
        &zero_forces,
        &zero_forces,
    )
    .expect("deterministic zero-force Langevin test input should integrate");
    let validated_forces =
        validate_cartesian_forces_electronvolt_per_angstrom(&[[0.0, 0.0, 0.0]], 1)
            .expect("one finite zero force is valid for one atom");
    session
        .controller_mut()
        .finish_calculation_with_validated_forces(token, &validated_forces)
        .expect("validated calculation should become ready");
    session
        .commit_integrated_step(token, &states)
        .expect("ready Langevin step should commit");

    // Adoption happens only after the successful commit, matching the
    // integration-layer ownership contract documented by `SessionState::rng_mut`.
    *session.rng_mut() = commit_candidate_rng.clone();
    assert_eq!(session.rng().seed(), seed);
    assert_eq!(session.rng().state(), commit_candidate_rng.state());
    assert_eq!(session.controller().simulation_time().as_f64(), 0.5);
    assert_eq!(session.controller().playback_state(), PlaybackState::Paused);

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("langevin-rng-roundtrip.scene.json");
    save_session(&path, &session).expect("committed Langevin session should save");
    let mut loaded = load_session(&path).expect("saved Langevin session should load");

    assert_eq!(loaded.rng().seed(), seed);
    assert_eq!(loaded.rng().state(), commit_candidate_rng.state());
    match loaded.thermostat() {
        ThermostatSettings::Langevin(settings) => {
            assert_eq!(settings.target_temperature().as_f64(), 310.0);
            assert_eq!(
                settings.friction().as_per_fs(),
                langevin.friction().as_per_fs()
            );
        }
        other => panic!("expected Langevin thermostat after load, got {other:?}"),
    }
    assert_eq!(loaded.controller().simulation_time().as_f64(), 0.5);
    assert_eq!(loaded.controller().playback_state(), PlaybackState::Paused);
    assert!(matches!(
        loaded.controller().calculation_status(),
        CalculationStatus::Idle
    ));

    let mut continuation = commit_candidate_rng;
    for _ in 0..64 {
        assert_eq!(loaded.rng_mut().next_u64(), continuation.next_u64());
    }
}

#[test]
fn undo_and_redo_are_new_invalidating_edits() {
    let mut session = SessionState::new(11);
    add_neutral_test_atom(&mut session, 1, 0, 0.0);
    assert_eq!(session.calculation_generation(), 1);
    assert_eq!(session.scene().atom_count(), 1);

    let undo = session.undo().expect("add should be undoable");
    assert_eq!(
        undo.calculation_invalidation()
            .new_authoritative_generation(),
        2
    );
    assert_eq!(session.scene().atom_count(), 0);
    assert!(session.scene().can_redo());

    let redo = session.redo().expect("undo should be redoable");
    assert_eq!(
        redo.calculation_invalidation()
            .new_authoritative_generation(),
        3
    );
    assert_eq!(session.scene().atom_count(), 1);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
}

#[test]
fn solvation_command_invalidates_calculation_generation_and_display_cache() {
    let mut session = SessionState::new(13);
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
    let display_cache = DisplayConnectivityCache::new(
        session.calculation_generation(),
        vec![DisplayCachedBond::new(endpoints, 1.0).expect("finite display order")],
    )
    .expect("one endpoint pair is not duplicated");
    session
        .set_display_connectivity_cache(display_cache)
        .expect("current display cache should install");
    let generation_before = session.calculation_generation();
    let solvation =
        SolvationEnvironment::implicit(ImplicitSolvationModel::Gbsa, CanonicalSolvent::Water);

    let outcome = session
        .apply_command(DomainCommand::set_solvation_environment(solvation))
        .expect("typed solvation command should apply");
    assert_eq!(
        outcome
            .calculation_invalidation()
            .new_authoritative_generation(),
        generation_before + 1
    );
    assert_eq!(session.calculation_generation(), generation_before + 1);
    assert_eq!(session.scene().solvation_environment(), solvation);
    assert!(session.display_connectivity_cache().is_none());
}

#[test]
fn zero_time_undo_redo_invalidates_calculations_and_connectivity() {
    let mut session = SessionState::new(12);
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let original_position = Position::new(0.0, 0.0, 0.0).expect("finite original position");
    let moved_position = Position::new(0.2, 0.0, 0.0).expect("finite moved position");
    session
        .apply_command(DomainCommand::move_atom(first, moved_position))
        .expect("moving the test atom should be valid");
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);

    let analysis_generation = CalculationGeneration(session.calculation_generation());
    let analyzed_revision = session.scene().structure_revision();
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
    let provenance =
        AnalysisProvenance::quantum_backend("test-backend", "test-backend-version", "test-method")
            .expect("non-empty test provenance");
    let observation = QuantumBondOrderObservation {
        endpoints,
        order: BondOrder::new(1.0).expect("valid test bond order"),
        confidence: AnalysisConfidence::Unknown,
    };
    session
        .update_quantum_connectivity([observation], analysis_generation, provenance)
        .expect("explicit test-double observation should be accepted");
    assert!(matches!(
        session.scene().connectivity_status(),
        ConnectivityStatus::Current {
            generation,
            mode: BondAnalysisMode::Quantum,
        } if generation == analysis_generation
    ));

    let display_bond = DisplayCachedBond::new(endpoints, 1.0).expect("finite display order");
    let display_cache =
        DisplayConnectivityCache::new(session.calculation_generation(), vec![display_bond])
            .expect("one endpoint pair is not duplicated");
    session
        .set_display_connectivity_cache(display_cache)
        .expect("current cache with existing endpoints should install");
    assert!(session.display_connectivity_cache_is_current());

    let generation_before_undo = session.calculation_generation();
    let undo = session.undo().expect("zero-time undo should be available");
    assert_eq!(
        undo.calculation_invalidation()
            .new_authoritative_generation(),
        generation_before_undo + 1
    );
    assert_eq!(session.calculation_generation(), generation_before_undo + 1);
    assert_eq!(
        session.scene().atom(first).unwrap().position(),
        original_position
    );
    assert!(session.display_connectivity_cache().is_none());
    assert!(!session.display_connectivity_cache_is_current());
    assert!(matches!(
        session.scene().connectivity_status(),
        ConnectivityStatus::Stale {
            generation,
            mode: BondAnalysisMode::Quantum,
            analyzed_revision: cached_revision,
            current_revision,
        } if generation == analysis_generation
            && cached_revision == analyzed_revision
            && current_revision == undo.outcome().revision()
    ));
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);

    let generation_before_redo = session.calculation_generation();
    let redo = session.redo().expect("zero-time redo should be available");
    assert_eq!(
        redo.calculation_invalidation()
            .new_authoritative_generation(),
        generation_before_redo + 1
    );
    assert_eq!(session.calculation_generation(), generation_before_redo + 1);
    assert_eq!(
        session.scene().atom(first).unwrap().position(),
        moved_position
    );
    assert!(session.display_connectivity_cache().is_none());
    assert!(matches!(
        session.scene().connectivity_status(),
        ConnectivityStatus::Stale {
            generation,
            mode: BondAnalysisMode::Quantum,
            analyzed_revision: cached_revision,
            current_revision,
        } if generation == analysis_generation
            && cached_revision == analyzed_revision
            && current_revision == redo.outcome().revision()
    ));
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
}

#[test]
fn batch_delete_invalidates_calculation_connectivity_and_display_cache_once() {
    let mut session = SessionState::new(30);
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let retained = add_neutral_test_atom(&mut session, 1, 0, 4.0);

    let analysis_generation = CalculationGeneration(session.calculation_generation());
    let analyzed_revision = session.scene().structure_revision();
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
    let provenance =
        AnalysisProvenance::quantum_backend("test-backend", "test-backend-version", "test-method")
            .expect("non-empty test provenance");
    session
        .update_quantum_connectivity(
            [QuantumBondOrderObservation {
                endpoints,
                order: BondOrder::new(1.0).expect("valid test bond order"),
                confidence: AnalysisConfidence::Unknown,
            }],
            analysis_generation,
            provenance,
        )
        .expect("explicit test-double observation should be accepted");
    let display_cache = DisplayConnectivityCache::new(
        session.calculation_generation(),
        vec![DisplayCachedBond::new(endpoints, 1.0).expect("finite display order")],
    )
    .expect("one endpoint pair is not duplicated");
    session
        .set_display_connectivity_cache(display_cache)
        .expect("current cache with existing endpoints should install");

    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("single-step calculation should begin");
    let generation_before = session.calculation_generation();

    let edit = session
        .apply_command(DomainCommand::delete_atoms(
            [second, first],
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("batch deletion should be valid");
    assert_eq!(session.scene().atom_count(), 1);
    assert!(session.scene().atom(retained).is_some());
    assert_eq!(session.calculation_generation(), generation_before + 1);
    assert!(matches!(
        edit.calculation_invalidation().invalidated_calculation(),
        Some(CalculationStatus::Pending {
            token: invalidated_token,
            ..
        }) if *invalidated_token == token
    ));
    assert!(session.display_connectivity_cache().is_none());
    assert!(matches!(
        session.scene().connectivity_status(),
        ConnectivityStatus::Stale {
            generation,
            mode: BondAnalysisMode::Quantum,
            analyzed_revision: cached_revision,
            current_revision,
        } if generation == analysis_generation
            && cached_revision == analyzed_revision
            && current_revision == edit.outcome().revision()
    ));
    assert!(
        session
            .scene()
            .derived_connectivity()
            .bonds()
            .all(|bond| bond.endpoints().first() != first
                && bond.endpoints().second() != first
                && bond.endpoints().first() != second
                && bond.endpoints().second() != second),
        "incident connectivity cache entries must not dangle after deletion"
    );

    let undo = session
        .undo()
        .expect("zero-time batch deletion should undo");
    assert_eq!(undo.outcome().direction(), UndoRedoDirection::Undo);
    assert_eq!(session.scene().atom_count(), 3);
    assert!(session.scene().atom(first).is_some());
    assert!(session.scene().atom(second).is_some());
    let redo = session
        .redo()
        .expect("zero-time batch deletion should redo");
    assert_eq!(redo.outcome().direction(), UndoRedoDirection::Redo);
    assert_eq!(session.scene().atom_count(), 1);
}

#[test]
fn deleting_all_atoms_produces_valid_empty_electronic_input_as_one_undoable_edit() {
    let mut session = SessionState::new(31);
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    assert_eq!(session.scene().undo_len(), 2);

    let outcome = session
        .apply_command(DomainCommand::delete_atoms(
            [first, second],
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("deleting every atom should be a valid empty-scene edit");

    assert_eq!(session.scene().atom_count(), 0);
    assert_eq!(session.scene().electronic_state().total_electron_count(), 0);
    assert_eq!(session.scene().electronic_state().multiplicity().get(), 1);
    assert_eq!(
        session.scene().undo_len(),
        3,
        "clear-like deletion must append one history entry rather than resetting history"
    );
    assert!(matches!(
        outcome.outcome().effect(),
        CommandEffect::AtomsDeleted { atom_ids } if atom_ids == &vec![first, second]
    ));

    session
        .undo()
        .expect("clear-like batch deletion should undo at zero committed time");
    assert_eq!(session.scene().atom_count(), 2);
    assert_eq!(
        session.scene().undo_len(),
        2,
        "the pre-clear additions remain in undo history after the clear itself is undone"
    );
    session
        .redo()
        .expect("clear-like batch deletion should redo at zero committed time");
    assert_eq!(session.scene().atom_count(), 0);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
}

#[test]
fn deleting_all_atoms_at_nonzero_time_appends_history_without_rewinding_time() {
    let mut session = scene_dto_to_session(&valid_dto()).expect("valid DTO should load");
    let first = AtomId::new(1).expect("nonzero test atom ID");
    let second = AtomId::new(2).expect("nonzero test atom ID");
    assert_eq!(session.controller().simulation_time().as_f64(), 12.5);

    session
        .apply_command(DomainCommand::delete_atoms(
            [first, second],
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("deleting every atom should be a valid empty-scene edit");

    assert_eq!(session.scene().atom_count(), 0);
    assert_eq!(
        session.controller().simulation_time().as_f64(),
        12.5,
        "clear-like deletion is a zero-time edit and must not rewind simulation time"
    );
    assert_eq!(
        session.scene().undo_len(),
        1,
        "the deletion remains a recorded history entry at nonzero time"
    );
    assert!(
        matches!(
            session.undo(),
            Err(SessionUndoRedoError::UnavailableAtNonzeroSimulationTime { .. })
        ),
        "the session's existing monotonic-time rule must reject undo without rewriting history"
    );
    assert_eq!(session.scene().undo_len(), 1);
    assert_eq!(session.controller().simulation_time().as_f64(), 12.5);
}

#[test]
fn method_provenance_update_preserves_calculations_but_invalidates_display_cache() {
    let mut session = SessionState::new(13);
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
    let display_bond = DisplayCachedBond::new(endpoints, 0.8).expect("finite display order");
    let display_cache =
        DisplayConnectivityCache::new(session.calculation_generation(), vec![display_bond])
            .expect("one endpoint pair is not duplicated");
    session
        .set_display_connectivity_cache(display_cache.clone())
        .expect("current cache with existing endpoints should install");
    assert!(session.display_connectivity_cache_is_current());

    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("single-step calculation should begin");
    let generation_before = session.calculation_generation();

    let metadata = MethodMetadata::new(
        Some("test-backend".to_owned()),
        Some("test-backend-version".to_owned()),
        Some("test-method".to_owned()),
        None,
        None,
    );
    assert!(session.set_method_metadata(metadata.clone()));

    assert_eq!(session.method_metadata(), &metadata);
    assert_eq!(session.calculation_generation(), generation_before);
    assert!(session.display_connectivity_cache().is_none());
    assert!(!session.display_connectivity_cache_is_current());
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Pending {
            token: pending_token,
            ..
        } if pending_token == token
    ));

    session
        .set_display_connectivity_cache(display_cache)
        .expect("a cache installed after the provenance change remains generation-current");
    assert!(session.display_connectivity_cache_is_current());
    assert!(!session.set_method_metadata(metadata));
    assert!(
        session.display_connectivity_cache_is_current(),
        "an unchanged provenance value does not alter the cache fingerprint and must not drop the display cache"
    );
}

#[test]
fn analysis_configuration_change_preserves_force_calculation_lifecycle_and_generation() {
    let mut session = SessionState::new(29);
    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("single-step calculation should begin");
    let failure = CalculationFailure::new(
        CalculationFailureKind::BackendFailed,
        "deterministic test backend failure",
    );
    session
        .controller_mut()
        .fail_calculation(token, failure.clone())
        .expect("the pending calculation can be held");
    let generation_before = session.calculation_generation();

    assert!(session.set_bond_analysis_mode(BondAnalysisMode::DistanceFallback));
    assert!(!session.set_bond_analysis_mode(BondAnalysisMode::DistanceFallback));

    assert_eq!(session.calculation_generation(), generation_before);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Held {
            token: held_token,
            failure: held_failure,
            ..
        } if held_token == token && held_failure == failure
    ));
}

#[test]
fn thermostat_change_invalidates_active_calculation_without_dropping_ordered_work() {
    let mut session = SessionState::new(21);
    add_neutral_test_atom(&mut session, 1, 0, 0.0);
    session.controller_mut().pause();
    let step = session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start at zero committed time");

    let invalidation =
        session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::default()));

    match invalidation.invalidated_calculation() {
        Some(CalculationStatus::Pending {
            token: invalidated_token,
            step: invalidated_step,
        }) => {
            assert_eq!(*invalidated_token, token);
            assert_eq!(invalidated_step.sequence(), step.sequence());
        }
        other => panic!("expected the pending calculation to be invalidated, got {other:?}"),
    }
    assert_eq!(invalidation.preserved_uncommitted_step_count(), 1);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    assert_eq!(session.controller().uncommitted_step_count(), 1);
}

#[test]
fn thermostat_change_invalidates_ready_calculation_without_dropping_ordered_work() {
    let mut session = SessionState::new(21);
    add_neutral_test_atom(&mut session, 1, 0, 0.0);
    session.controller_mut().pause();
    let step = session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start at zero committed time");
    let validated_forces =
        validate_cartesian_forces_electronvolt_per_angstrom(&[[0.0, 0.0, 0.0]], 1)
            .expect("one finite zero force is valid for one atom");
    session
        .controller_mut()
        .finish_calculation_with_validated_forces(token, &validated_forces)
        .expect("validated calculation should become ready");

    let invalidation =
        session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::default()));

    match invalidation.invalidated_calculation() {
        Some(CalculationStatus::ReadyToIntegrate {
            token: invalidated_token,
            step: invalidated_step,
            ..
        }) => {
            assert_eq!(*invalidated_token, token);
            assert_eq!(invalidated_step.sequence(), step.sequence());
        }
        other => panic!("expected the ready calculation to be invalidated, got {other:?}"),
    }
    assert_eq!(invalidation.preserved_uncommitted_step_count(), 1);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    assert_eq!(session.controller().uncommitted_step_count(), 1);
}

#[test]
fn thermostat_invalidated_ready_calculation_does_not_reappear_after_save_load() {
    let mut session = SessionState::new(22);
    add_neutral_test_atom(&mut session, 1, 0, 0.0);
    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start at zero committed time");
    let validated_forces =
        validate_cartesian_forces_electronvolt_per_angstrom(&[[0.0, 0.0, 0.0]], 1)
            .expect("one finite zero force is valid for one atom");
    session
        .controller_mut()
        .finish_calculation_with_validated_forces(token, &validated_forces)
        .expect("validated calculation should become ready");
    let rng_before_invalidation = session.rng().clone();

    session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::new(
        Kelvin::new(310.0).expect("valid test temperature"),
        Friction::from_per_ps(2.5).expect("valid test friction"),
    )));
    assert_eq!(
        session.rng().state(),
        rng_before_invalidation.state(),
        "thermostat invalidation must not consume or rewind authoritative RNG state"
    );

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("thermostat-invalidation.scene.json");
    save_session(&path, &session).expect("idle authoritative session should save");
    let loaded = load_session(&path).expect("saved session should load");

    assert_eq!(
        loaded.calculation_generation(),
        session.calculation_generation()
    );
    assert_eq!(loaded.rng().state(), rng_before_invalidation.state());
    assert!(matches!(
        loaded.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    assert_eq!(loaded.controller().uncommitted_step_count(), 0);
    assert_eq!(loaded.controller().simulation_time().as_f64(), 0.0);
    match loaded.thermostat() {
        ThermostatSettings::Langevin(settings) => {
            assert_eq!(settings.target_temperature().as_f64(), 310.0);
            assert_eq!(settings.friction().as_per_fs(), 0.0025);
        }
        other => panic!("expected Langevin thermostat after load, got {other:?}"),
    }
}

#[test]
fn zero_time_undo_and_redo_invalidate_active_calculations_without_dropping_work() {
    let mut session = SessionState::new(21);
    add_neutral_test_atom(&mut session, 1, 0, 0.0);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);

    session.controller_mut().pause();
    let step = session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start at zero committed time");
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Pending { .. }
    ));

    let undo = session.undo().expect("zero-time undo should be available");
    let invalidation = undo.calculation_invalidation();
    assert_eq!(invalidation.new_authoritative_generation(), 2);
    assert_eq!(invalidation.preserved_uncommitted_step_count(), 1);
    match invalidation.invalidated_calculation() {
        Some(CalculationStatus::Pending {
            token: invalidated_token,
            step: invalidated_step,
        }) => {
            assert_eq!(*invalidated_token, token);
            assert_eq!(invalidated_step.sequence(), step.sequence());
        }
        other => panic!("expected the pending calculation to be invalidated, got {other:?}"),
    }
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    assert_eq!(session.controller().uncommitted_step_count(), 1);
    assert_eq!(
        session
            .controller()
            .queued_steps()
            .next()
            .expect("the accepted step must be retained")
            .sequence(),
        step.sequence()
    );
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);

    let redo = session.redo().expect("zero-time redo should be available");
    let redo_invalidation = redo.calculation_invalidation();
    assert_eq!(redo_invalidation.new_authoritative_generation(), 3);
    assert_eq!(redo_invalidation.preserved_uncommitted_step_count(), 1);
    assert!(redo_invalidation.invalidated_calculation().is_none());
    assert_eq!(session.controller().uncommitted_step_count(), 1);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
}

#[test]
fn zero_time_empty_history_errors_remain_domain_errors() {
    let mut session = SessionState::new(13);
    assert!(matches!(
        session.undo(),
        Err(SessionUndoRedoError::Domain(DomainError::NoUndoHistory))
    ));
    assert!(matches!(
        session.redo(),
        Err(SessionUndoRedoError::Domain(DomainError::NoRedoHistory))
    ));
    assert_eq!(session.calculation_generation(), 0);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
}

#[test]
fn nonzero_time_empty_history_errors_remain_domain_errors() {
    let mut session = scene_dto_to_session(&valid_dto()).expect("valid DTO should load");
    assert!(session.controller().simulation_time().as_f64() > 0.0);
    assert_eq!(session.scene().undo_len(), 0);
    assert_eq!(session.scene().redo_len(), 0);

    assert!(matches!(
        session.undo(),
        Err(SessionUndoRedoError::Domain(DomainError::NoUndoHistory))
    ));
    assert!(matches!(
        session.redo(),
        Err(SessionUndoRedoError::Domain(DomainError::NoRedoHistory))
    ));
    assert_eq!(session.calculation_generation(), 4);
    assert_eq!(session.controller().simulation_time().as_f64(), 12.5);
}

#[test]
fn next_atom_id_is_restored_and_future_stable_ids_do_not_collide() {
    let mut dto = valid_dto();
    dto.next_atom_id = 9;
    let mut session = scene_dto_to_session(&dto).expect("DTO should load");
    assert_eq!(session.scene().next_atom_id(), 9);

    let added = add_neutral_test_atom(&mut session, 1, 0, 2.0);
    assert_eq!(added.get(), 9);
    assert_eq!(session.scene().next_atom_id(), 10);

    session
        .apply_command(DomainCommand::delete_atom(
            added,
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("deleting the added test atom should be valid");
    let readded = add_neutral_test_atom(&mut session, 1, 0, 2.5);
    assert_eq!(readded.get(), 10, "deleted stable IDs must not be reused");
    assert_eq!(session.scene().next_atom_id(), 11);

    let out = session_to_scene_dto(&session).expect("edited session should convert");
    assert_eq!(out.next_atom_id, 11);
    assert_eq!(
        out.atoms.iter().map(|atom| atom.id).collect::<Vec<_>>(),
        vec![1, 2, 10]
    );
}

#[test]
fn langevin_friction_is_converted_between_inverse_ps_and_internal_inverse_fs() {
    let mut dto = valid_dto();
    dto.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        friction_inverse_ps: 2.5,
        temperature_kelvin: 310.0,
    });

    let session = scene_dto_to_session(&dto).expect("DTO should load");
    match session.thermostat() {
        ThermostatSettings::Langevin(settings) => {
            assert!((settings.friction().as_per_fs() - 0.0025).abs() < 1.0e-15);
            assert!((settings.target_temperature().as_f64() - 310.0).abs() < 1.0e-12);
        }
        other => panic!("expected Langevin thermostat, got {other:?}"),
    }

    let out = session_to_scene_dto(&session).expect("session should convert back");
    match out.thermostat {
        ThermostatDto::Langevin(settings) => {
            assert!((settings.friction_inverse_ps - 2.5).abs() < 1.0e-12);
            assert_eq!(settings.temperature_kelvin, 310.0);
        }
        other => panic!("expected Langevin thermostat DTO, got {other:?}"),
    }
}

#[test]
fn decimal_langevin_friction_round_trips_within_float_conversion_error() {
    // The schema deliberately stores user-facing inverse picoseconds while the
    // integrator stores inverse femtoseconds. Decimal scaling by 1000 is not a
    // bit-preserving power-of-two operation, so the honest round-trip contract
    // is tight conversion error in the persisted unit rather than bitwise
    // equality for arbitrary decimals.
    for friction_inverse_ps in [0.123, 0.1, 7.777, 1.0e-6] {
        let mut session = SessionState::new(31);
        session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::new(
            Kelvin::new(298.15).expect("valid temperature"),
            Friction::from_per_ps(friction_inverse_ps).expect("valid test friction"),
        )));

        let ThermostatSettings::Langevin(original_settings) = session.thermostat() else {
            panic!("expected Langevin thermostat before round trip");
        };
        let dto = session_to_scene_dto(&session).expect("session should convert");
        let persisted_inverse_ps = match &dto.thermostat {
            ThermostatDto::Langevin(settings) => settings.friction_inverse_ps,
            other => panic!("expected Langevin thermostat DTO, got {other:?}"),
        };
        let persisted_tolerance = 8.0 * f64::EPSILON * friction_inverse_ps;
        assert!(
            (persisted_inverse_ps - friction_inverse_ps).abs() <= persisted_tolerance,
            "friction {friction_inverse_ps} ps^-1 persisted as {persisted_inverse_ps}, outside tolerance {persisted_tolerance}"
        );

        let restored = scene_dto_to_session(&dto).expect("converted DTO should load");
        let ThermostatSettings::Langevin(restored_settings) = restored.thermostat() else {
            panic!("expected Langevin thermostat after round trip");
        };
        let original_inverse_fs = original_settings.friction().as_per_fs();
        let restored_inverse_fs = restored_settings.friction().as_per_fs();
        let internal_tolerance = 8.0 * f64::EPSILON * original_inverse_fs;
        assert!(
            (restored_inverse_fs - original_inverse_fs).abs() <= internal_tolerance,
            "internal friction {original_inverse_fs} fs^-1 round-tripped as {restored_inverse_fs}, outside tolerance {internal_tolerance}"
        );
    }
}

#[test]
fn underflowing_input_friction_conversion_is_a_structured_error() {
    let mut dto = valid_dto();
    dto.thermostat = ThermostatDto::Langevin(LangevinSettingsDto {
        // The least positive subnormal is a valid positive finite DTO value,
        // but division by 1000 underflows to zero in the internal fs^-1 unit.
        friction_inverse_ps: f64::from_bits(1),
        temperature_kelvin: 298.15,
    });

    match scene_dto_to_session(&dto) {
        Err(AdapterError::InvalidQuantity { path, .. }) => {
            assert_eq!(path, "thermostat.friction_inverse_ps")
        }
        other => panic!("expected InvalidQuantity, got {other:?}"),
    }
}

#[test]
fn unrepresentable_output_friction_conversion_is_a_structured_error() {
    let mut session = SessionState::new(1);
    session.set_thermostat(ThermostatSettings::Langevin(LangevinSettings::new(
        Kelvin::new(298.15).expect("valid temperature"),
        Friction::from_per_fs(f64::MAX).expect("finite positive internal friction"),
    )));

    match session_to_scene_dto(&session) {
        Err(AdapterError::InvalidQuantity { path, .. }) => {
            assert_eq!(path, "thermostat.friction_inverse_ps")
        }
        other => panic!("expected InvalidQuantity, got {other:?}"),
    }
}

#[test]
fn invalid_rng_algorithm_state_length_and_all_zero_state_are_rejected() {
    let mut wrong_algorithm = valid_dto();
    wrong_algorithm.random.generator.algorithm = "not-xoshiro".to_owned();
    assert!(matches!(
        scene_dto_to_session(&wrong_algorithm),
        Err(AdapterError::InvalidRngAlgorithm { .. })
    ));

    for state_words in [
        Vec::<u64>::new(),
        vec![1_u64],
        vec![1_u64, 2, 3],
        vec![1_u64, 2, 3, 4, 5],
    ] {
        let mut wrong_length = valid_dto();
        let expected_len = state_words.len();
        wrong_length.random.generator.state_words = state_words;
        match scene_dto_to_session(&wrong_length) {
            Err(AdapterError::InvalidRngStateLength { expected: 4, found }) => {
                assert_eq!(found, expected_len)
            }
            other => panic!("expected InvalidRngStateLength, got {other:?}"),
        }
    }

    let mut all_zero = valid_dto();
    all_zero.random.generator.state_words = vec![0, 0, 0, 0];
    match scene_dto_to_session(&all_zero) {
        Err(AdapterError::InvalidRngState { source }) => {
            assert_eq!(source, RngStateError::AllZeroState)
        }
        other => panic!("expected InvalidRngState, got {other:?}"),
    }
}

#[test]
fn per_atom_input_electron_and_multiplicity_metadata_round_trip_as_input_only() {
    let mut dto = valid_dto();
    // A deliberately non-neutral input distribution: zero electrons/singlet on
    // one atom and two electrons/triplet metadata on the other. The total state
    // remains two electrons/singlet and is the only authoritative electronic state.
    dto.atoms[0].input_electron_count = 0;
    dto.atoms[0].input_multiplicity = 1;
    dto.atoms[1].input_electron_count = 2;
    dto.atoms[1].input_multiplicity = 3;
    validate_scene(&dto).expect("metadata distribution should be format-valid");

    let session = scene_dto_to_session(&dto).expect("valid metadata should load");
    let first = session
        .scene()
        .atom(crate::domain::AtomId::new(1).expect("valid atom ID"))
        .expect("first atom exists");
    let second = session
        .scene()
        .atom(crate::domain::AtomId::new(2).expect("valid atom ID"))
        .expect("second atom exists");
    assert_eq!(first.input_electron_count(), 0);
    assert_eq!(first.input_multiplicity().get(), 1);
    assert_eq!(second.input_electron_count(), 2);
    assert_eq!(second.input_multiplicity().get(), 3);
    assert_eq!(session.scene().electronic_state().total_electron_count(), 2);
    assert_eq!(session.scene().electronic_state().multiplicity().get(), 1);

    let out = session_to_scene_dto(&session).expect("session should convert back");
    assert_eq!(out.atoms[0].input_electron_count, 0);
    assert_eq!(out.atoms[0].input_multiplicity, 1);
    assert_eq!(out.atoms[1].input_electron_count, 2);
    assert_eq!(out.atoms[1].input_multiplicity, 3);
    assert_eq!(out.electronic_state.total_electron_count, 2);
    assert_eq!(out.electronic_state.total_multiplicity, 1);
}

#[test]
fn valid_file_cache_is_display_only_and_not_injected_as_domain_connectivity() {
    let mut dto = valid_dto();
    attach_valid_cache(&mut dto);
    validate_scene(&dto).expect("cache fixture should be valid");

    let session = scene_dto_to_session(&dto).expect("valid cached DTO should load");
    let display_cache = session
        .display_connectivity_cache()
        .expect("display cache should be retained");
    assert_eq!(display_cache.len(), 1);
    assert_eq!(display_cache.bonds()[0].bond_order(), -0.04);
    assert!(session.display_connectivity_cache_is_current());

    // The domain cache is empty because provenance/confidence/mode semantics
    // are not representable in the file cache and must not be fabricated.
    assert_eq!(session.scene().derived_connectivity().len(), 0);
    assert_eq!(session.scene().next_bond_id(), 1);

    let out = session_to_scene_dto(&session).expect("cached session should convert");
    validate_scene(&out).expect("round-tripped cache should remain valid");
    let out_cache = out
        .bond_analysis_cache
        .as_ref()
        .expect("current display cache should be persisted");
    assert_eq!(out_cache.generation, dto.calculation_generation);
    assert_eq!(out_cache.fingerprint_algorithm, FINGERPRINT_ALGORITHM);
    assert_eq!(
        out_cache.fingerprint,
        dto.bond_analysis_cache
            .as_ref()
            .expect("input cache exists")
            .fingerprint
    );
    assert_eq!(out_cache.bonds.len(), 1);
    assert_eq!(out_cache.bonds[0].atom_a, 1);
    assert_eq!(out_cache.bonds[0].atom_b, 2);
    assert_eq!(out_cache.bonds[0].bond_order, -0.04);
}

#[test]
fn quantum_connectivity_mirrors_exact_orders_into_display_only_cache_for_persistence() {
    let mut session = SessionState::new(19);
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
    let provenance =
        AnalysisProvenance::quantum_backend("test-backend", "test-backend-version", "test-method")
            .expect("non-empty test provenance");
    let observation = QuantumBondOrderObservation {
        endpoints,
        order: BondOrder::new(0.82).expect("valid test bond order"),
        confidence: AnalysisConfidence::Unknown,
    };
    let generation = CalculationGeneration(session.calculation_generation());

    session
        .update_quantum_connectivity([observation], generation, provenance)
        .expect("explicit test-double observation should be accepted");

    let display_cache = session
        .display_connectivity_cache()
        .expect("quantum connectivity should mirror into a display-only cache");
    assert_eq!(display_cache.generation(), generation.0);
    assert_eq!(display_cache.len(), 1);
    assert_eq!(display_cache.bonds()[0].endpoints(), endpoints);
    assert_eq!(display_cache.bonds()[0].bond_order(), 0.82);
    assert!(session.display_connectivity_cache_is_current());

    let out = session_to_scene_dto(&session).expect("session should convert to a DTO");
    let persisted = out
        .bond_analysis_cache
        .as_ref()
        .expect("current quantum display cache should be persisted");
    assert_eq!(persisted.generation, generation.0);
    assert_eq!(persisted.bonds.len(), 1);
    assert_eq!(persisted.bonds[0].bond_order, 0.82);
    validate_scene(&out).expect("persisted mirrored cache should remain valid");
}

#[test]
fn method_change_before_connectivity_refresh_drops_cache_instead_of_saving_stale_connectivity() {
    let mut session = SessionState::new(31);
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");

    let initial_method = MethodMetadata::new(
        Some("old-test-backend".to_owned()),
        Some("old-backend-version".to_owned()),
        Some("old-test-method".to_owned()),
        None,
        None,
    );
    assert!(session.set_method_metadata(initial_method));

    let old_provenance = AnalysisProvenance::quantum_backend(
        "old-test-backend",
        "old-backend-version",
        "old-test-method",
    )
    .expect("non-empty old test provenance");
    let observation = QuantumBondOrderObservation {
        endpoints,
        order: BondOrder::new(0.82).expect("valid test bond order"),
        confidence: AnalysisConfidence::Unknown,
    };
    let generation = CalculationGeneration(session.calculation_generation());
    session
        .update_quantum_connectivity([observation], generation, old_provenance)
        .expect("explicit test-double observation should be accepted");
    assert!(session.display_connectivity_cache_is_current());

    let before_method_change = session_to_scene_dto(&session).expect("session should convert");
    let pre_change_fingerprint = before_method_change
        .bond_analysis_cache
        .as_ref()
        .expect("the pre-change fixture must have a persistable display cache")
        .fingerprint
        .clone();

    let new_method = MethodMetadata::new(
        Some("new-test-backend".to_owned()),
        Some("new-backend-version".to_owned()),
        Some("new-test-method".to_owned()),
        None,
        None,
    );
    assert!(session.set_method_metadata(new_method));

    assert!(
        session.display_connectivity_cache().is_none(),
        "method identity is part of the cache fingerprint, so a pre-refresh save must not retain the thin cache"
    );
    assert_eq!(session.calculation_generation(), generation.0);
    assert_eq!(
        session.scene().derived_connectivity().len(),
        1,
        "dropping the display-only cache must not discard fully provenanced domain connectivity"
    );
    assert!(matches!(
        session.scene().connectivity_status(),
        ConnectivityStatus::Current {
            generation: cached_generation,
            mode: BondAnalysisMode::Quantum,
        } if cached_generation == generation
    ));

    // This models the narrow commit-then-save-before-connectivity-refresh
    // window: the method metadata has advanced, but no fresh connectivity
    // update has run yet. The disposable cache must be absent rather than
    // re-fingerprinted under the new method as if the old connectivity matched it.
    let out = session_to_scene_dto(&session).expect("session should convert before refresh");
    assert_ne!(
        pre_change_fingerprint,
        format_fingerprint(compute_scene_fingerprint(&out)),
        "the fixture must exercise a real method-sensitive fingerprint change"
    );
    assert!(out.bond_analysis_cache.is_none());
    validate_scene(&out).expect("a scene without the disposable cache remains valid");

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("method-change-before-refresh.json");
    save_session(&path, &session).expect("session should save before connectivity refresh");
    let saved_text = std::fs::read_to_string(&path).expect("saved scene should be readable");
    let saved_value: serde_json::Value =
        serde_json::from_str(&saved_text).expect("saved scene should be JSON");
    assert!(
        saved_value["bond_analysis_cache"].is_null(),
        "the save must omit stale connectivity instead of writing it with a recomputed method fingerprint"
    );
}

#[test]
fn quantum_update_in_distance_mode_updates_domain_cache_without_mirroring_display_cache() {
    let mut session = SessionState::with_settings(
        29,
        ThermostatSettings::default(),
        BondAnalysisMode::DistanceFallback,
        crate::domain::BondAnalysisThresholds::default(),
        MethodMetadata::default(),
    );
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
    let provenance =
        AnalysisProvenance::quantum_backend("test-backend", "test-backend-version", "test-method")
            .expect("non-empty test provenance");
    let observation = QuantumBondOrderObservation {
        endpoints,
        order: BondOrder::new(0.82).expect("valid test bond order"),
        confidence: AnalysisConfidence::Unknown,
    };
    let generation = CalculationGeneration(session.calculation_generation());

    session
        .update_quantum_connectivity([observation], generation, provenance)
        .expect("explicit quantum observations still update the domain cache");

    assert_eq!(
        session.scene().derived_connectivity().last_mode(),
        Some(BondAnalysisMode::Quantum),
        "the domain cache records the actual provenance mode of the update"
    );
    assert!(
        session.display_connectivity_cache().is_none(),
        "a quantum-order display scalar must not be persisted under a distance-mode analysis fingerprint"
    );
    let out = session_to_scene_dto(&session).expect("session should convert to a DTO");
    assert!(out.bond_analysis_cache.is_none());
}

#[test]
fn distance_connectivity_drops_display_cache_without_inventing_a_scalar() {
    let mut session = SessionState::with_settings(
        23,
        ThermostatSettings::default(),
        BondAnalysisMode::DistanceFallback,
        crate::domain::BondAnalysisThresholds::default(),
        MethodMetadata::default(),
    );
    let first = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    let second = add_neutral_test_atom(&mut session, 1, 0, 0.74);
    let endpoints = BondEndpoints::new(first, second).expect("distinct endpoints");
    let display_cache = DisplayConnectivityCache::new(
        session.calculation_generation(),
        vec![DisplayCachedBond::new(endpoints, 0.5).expect("finite display scalar")],
    )
    .expect("one endpoint pair is not duplicated");
    session
        .set_display_connectivity_cache(display_cache)
        .expect("current cache with existing endpoints should install");

    let provenance = AnalysisProvenance::distance_thresholds("test distance provenance")
        .expect("non-empty test provenance");
    let generation = CalculationGeneration(session.calculation_generation());
    session
        .update_distance_connectivity(&crate::data::ReferenceDataLookup, generation, provenance)
        .expect("packaged hydrogen radii should support this distance update");

    assert!(session.display_connectivity_cache().is_none());
    let out = session_to_scene_dto(&session).expect("session should convert to a DTO");
    assert!(out.bond_analysis_cache.is_none());
}

#[test]
fn authoritative_edit_drops_display_cache_and_save_omits_it() {
    let mut dto = valid_dto();
    attach_valid_cache(&mut dto);
    let mut session = scene_dto_to_session(&dto).expect("cached DTO should load");
    assert!(session.display_connectivity_cache().is_some());

    let added = add_neutral_test_atom(&mut session, 1, 0, 2.0);
    assert_eq!(added.get(), 3);
    assert!(session.display_connectivity_cache().is_none());
    assert!(!session.display_connectivity_cache_is_current());

    let out = session_to_scene_dto(&session).expect("edited session should convert");
    assert!(out.bond_analysis_cache.is_none());
}

#[test]
fn generation_stale_display_cache_is_omitted_even_if_not_cleared() {
    let mut dto = valid_dto();
    attach_valid_cache(&mut dto);
    let mut session = scene_dto_to_session(&dto).expect("cached DTO should load");

    let invalidation = session
        .controller_mut()
        .invalidate_calculation_for_authoritative_edit();
    assert_eq!(invalidation.new_authoritative_generation(), 5);
    assert!(session.display_connectivity_cache().is_some());
    assert!(!session.display_connectivity_cache_is_current());

    let out = session_to_scene_dto(&session).expect("session should convert");
    assert_eq!(out.calculation_generation, 5);
    assert!(out.bond_analysis_cache.is_none());

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("stale-cache-save.json");
    save_session(&path, &session).expect("session with a stale display cache should save");
    let saved_text = std::fs::read_to_string(&path).expect("saved scene should be readable");
    let saved_value: serde_json::Value =
        serde_json::from_str(&saved_text).expect("saved scene should be JSON");
    assert_eq!(saved_value["calculation_generation"].as_u64(), Some(5));
    assert!(
        saved_value["bond_analysis_cache"].is_null(),
        "the save path must omit the stale cache rather than writing it as if current"
    );
}

#[test]
fn display_cache_value_validation_rejects_nonfinite_scalars_and_canonical_duplicates() {
    let atom_1 = AtomId::new(1).expect("valid atom ID");
    let atom_2 = AtomId::new(2).expect("valid atom ID");
    let endpoints = BondEndpoints::new(atom_1, atom_2).expect("distinct endpoints");

    for bad_order in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            DisplayCachedBond::new(endpoints, bad_order),
            Err(DisplayCacheError::NonFiniteBondOrder)
        ));
    }

    let forward = DisplayCachedBond::new(endpoints, 0.5).expect("finite display order");
    let reversed_endpoints = BondEndpoints::new(atom_2, atom_1).expect("distinct endpoints");
    let reversed = DisplayCachedBond::new(reversed_endpoints, 0.6).expect("finite display order");
    match DisplayConnectivityCache::new(4, vec![forward, reversed]) {
        Err(DisplayCacheError::DuplicateBondEndpoints { first, second }) => {
            assert_eq!(first, atom_1);
            assert_eq!(second, atom_2);
        }
        other => {
            panic!("canonical duplicates must be rejected in either input order, got {other:?}")
        }
    }
}

#[test]
fn display_cache_setter_checks_generation_references_and_duplicates() {
    let mut session = scene_dto_to_session(&valid_dto()).expect("DTO should load");
    let atom_1 = AtomId::new(1).expect("valid atom ID");
    let atom_2 = AtomId::new(2).expect("valid atom ID");
    let endpoints = BondEndpoints::new(atom_1, atom_2).expect("distinct endpoints");
    let bond = DisplayCachedBond::new(endpoints, 0.5).expect("finite display order");

    let stale = DisplayConnectivityCache::new(5, vec![bond]).expect("no duplicate bonds");
    match session.set_display_connectivity_cache(stale) {
        Err(DisplayCacheError::StaleGeneration {
            cache_generation,
            current_generation,
        }) => {
            assert_eq!(cache_generation, 5);
            assert_eq!(current_generation, 4);
        }
        other => panic!("expected StaleGeneration, got {other:?}"),
    }

    let missing_atom = AtomId::new(99).expect("valid atom ID");
    let missing_endpoints = BondEndpoints::new(atom_1, missing_atom).expect("distinct endpoints");
    let missing_bond =
        DisplayCachedBond::new(missing_endpoints, 0.5).expect("finite display order");
    let missing_cache =
        DisplayConnectivityCache::new(4, vec![missing_bond]).expect("no duplicates");
    assert!(matches!(
        session.set_display_connectivity_cache(missing_cache),
        Err(DisplayCacheError::MissingAtom { id }) if id == missing_atom
    ));

    assert!(
        DisplayConnectivityCache::new(4, vec![bond, bond]).is_err(),
        "duplicate endpoint pairs must be rejected"
    );

    let current = DisplayConnectivityCache::new(4, vec![bond]).expect("no duplicates");
    session
        .set_display_connectivity_cache(current)
        .expect("current cache with existing endpoints should install");
    assert!(session.display_connectivity_cache_is_current());
}

#[test]
fn malformed_cache_generation_and_fingerprint_are_rejected_before_adaptation() {
    let mut wrong_generation = valid_dto();
    attach_valid_cache(&mut wrong_generation);
    if let Some(cache) = &mut wrong_generation.bond_analysis_cache {
        cache.generation += 1;
    }
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&wrong_generation).expect_err("stale cache generation must fail"),
        ValidationIssueKind::InconsistentCacheGeneration,
    );

    let mut wrong_fingerprint = valid_dto();
    attach_valid_cache(&mut wrong_fingerprint);
    if let Some(cache) = &mut wrong_fingerprint.bond_analysis_cache {
        let mut chars: Vec<char> = cache.fingerprint.chars().collect();
        chars[0] = if chars[0] == '0' { '1' } else { '0' };
        cache.fingerprint = chars.into_iter().collect();
    }
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&wrong_fingerprint).expect_err("fingerprint mismatch must fail"),
        ValidationIssueKind::CacheFingerprintMismatch,
    );

    let mut malformed_fingerprint = valid_dto();
    attach_valid_cache(&mut malformed_fingerprint);
    if let Some(cache) = &mut malformed_fingerprint.bond_analysis_cache {
        cache.fingerprint = "not hex".to_owned();
    }
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&malformed_fingerprint)
            .expect_err("malformed fingerprint text must fail"),
        ValidationIssueKind::MalformedCacheFingerprint,
    );

    let mut unknown_algorithm = valid_dto();
    attach_valid_cache(&mut unknown_algorithm);
    if let Some(cache) = &mut unknown_algorithm.bond_analysis_cache {
        cache.fingerprint_algorithm = "unknown-fingerprint-algorithm".to_owned();
    }
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&unknown_algorithm)
            .expect_err("unknown fingerprint algorithm must fail"),
        ValidationIssueKind::MalformedCacheFingerprint,
    );
}

#[test]
fn malformed_cache_references_and_duplicate_pairs_are_rejected() {
    let mut dangling = valid_dto();
    attach_valid_cache(&mut dangling);
    if let Some(cache) = &mut dangling.bond_analysis_cache {
        cache.bonds[0].atom_b = 99;
    }
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&dangling).expect_err("dangling cache endpoint must fail"),
        ValidationIssueKind::InvalidAtomReference,
    );

    let mut self_bond = valid_dto();
    attach_valid_cache(&mut self_bond);
    if let Some(cache) = &mut self_bond.bond_analysis_cache {
        let atom_a = cache.bonds[0].atom_a;
        cache.bonds[0].atom_b = atom_a;
    }
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&self_bond).expect_err("self bond must fail"),
        ValidationIssueKind::InvalidCacheBond,
    );

    let mut duplicate = valid_dto();
    attach_valid_cache(&mut duplicate);
    if let Some(cache) = &mut duplicate.bond_analysis_cache {
        let copied = cache.bonds[0];
        cache.bonds.push(copied);
    }
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&duplicate).expect_err("duplicate cache pair must fail"),
        ValidationIssueKind::InvalidCacheBond,
    );
}

fn assert_recovering_load_semantic_cache_defect(
    case: &str,
    corrupt_cache: impl FnOnce(&mut BondAnalysisCacheDto),
    expected_shape: &[(&str, ValidationIssueKind)],
) {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("cache-defect-scene.json");
    let mut dto = valid_dto();
    attach_valid_cache(&mut dto);
    corrupt_cache(
        dto.bond_analysis_cache
            .as_mut()
            .expect("fixture cache should exist"),
    );

    if let Err(errors) = validate_scene_authoritative(&dto) {
        panic!("{case}: cache defect fixture must keep authoritative validation clean: {errors:?}");
    }
    let expected_issues = validate_scene_cache(&dto).unwrap_err().into_issues();
    let actual_shape = validation_issue_shape(&expected_issues);
    assert_eq!(
        actual_shape.as_slice(),
        expected_shape,
        "{case}: test fixture does not produce the intended deterministic cache-issue sequence"
    );
    assert_eq!(
        validate_scene(&dto).unwrap_err().into_issues(),
        expected_issues,
        "{case}: strict DTO validation must report exactly the cache defects"
    );
    write_dto_json(&path, &dto);

    match load_session(&path) {
        Err(SessionFileError::Persistence(PersistenceError::Content {
            source: FormatError::Validation(errors),
            ..
        })) => {
            assert_eq!(
                errors.issues, expected_issues,
                "{case}: strict session loading must reject with exactly the cache defects"
            );
        }
        other => panic!("{case}: expected strict validation failure, got {other:?}"),
    }

    let outcome = load_session_recovering_display_cache(&path)
        .expect("cache-only corruption should be recoverable");
    let (session, warnings) = outcome.into_parts();
    assert_eq!(
        warnings, expected_issues,
        "{case}: recovery must forward cache-validation issues exactly, including order and messages"
    );
    assert!(
        session.display_connectivity_cache().is_none(),
        "{case}: the defective display cache must be dropped"
    );
    assert!(!session.display_connectivity_cache_is_current());

    // The recovered authoritative scene must convert back exactly once the
    // disposable cache is removed. In particular, no cache entry may have been
    // repaired, canonicalized into domain connectivity, or otherwise injected
    // into authoritative chemistry.
    let mut expected_dto = dto.clone();
    expected_dto.bond_analysis_cache = None;
    let round_tripped = session_to_scene_dto(&session).expect("recovered session converts back");
    assert_eq!(
        round_tripped, expected_dto,
        "{case}: recovery must preserve all authoritative session state exactly"
    );
    assert_eq!(session.scene().derived_connectivity().len(), 0);
    assert_eq!(session.scene().next_bond_id(), 1);
    assert_eq!(session.scene().atom_count(), 2);
    assert_eq!(session.calculation_generation(), 4);
    assert_eq!(session.controller().playback_state(), PlaybackState::Paused);
    assert_eq!(session.controller().simulation_time().as_f64(), 12.5);
}

#[test]
fn recovering_load_semantic_cache_defect_matrix_preserves_exact_warnings() {
    assert_recovering_load_semantic_cache_defect(
        "fingerprint-mismatch",
        |cache| flip_first_fingerprint_hex_digit(&mut cache.fingerprint),
        &[(
            "bond_analysis_cache.fingerprint",
            ValidationIssueKind::CacheFingerprintMismatch,
        )],
    );

    assert_recovering_load_semantic_cache_defect(
        "malformed-fingerprint-shape",
        |cache| cache.fingerprint = "0123456789abcde".to_owned(),
        &[(
            "bond_analysis_cache.fingerprint",
            ValidationIssueKind::MalformedCacheFingerprint,
        )],
    );

    assert_recovering_load_semantic_cache_defect(
        "unknown-fingerprint-algorithm",
        |cache| cache.fingerprint_algorithm = "unknown-fingerprint-algorithm".to_owned(),
        &[(
            "bond_analysis_cache.fingerprint_algorithm",
            ValidationIssueKind::MalformedCacheFingerprint,
        )],
    );

    assert_recovering_load_semantic_cache_defect(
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

    assert_recovering_load_semantic_cache_defect(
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

    assert_recovering_load_semantic_cache_defect(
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

    // Non-finite bond orders are deliberately not rows in this file-recovery
    // matrix. They are representable in the permissive DTO and rejected by
    // persistence validation, but JSON cannot carry NaN/infinity into this
    // loader. If serialized through serde_json they become null, a hard type
    // error covered below; runtime DisplayCachedBond construction also enforces
    // finiteness rather than weakening its type contract.
    assert_recovering_load_semantic_cache_defect(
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
fn recovering_load_type_malformed_or_unknown_cache_json_is_hard_document_corruption() {
    let cases: [(&str, JsonValueMutation); 5] = [
        ("cache-bonds-wrong-type", |value| {
            value["bond_analysis_cache"]["bonds"] = serde_json::json!("not a bond list");
        }),
        ("cache-generation-wrong-type", |value| {
            value["bond_analysis_cache"]["generation"] = serde_json::json!("4");
        }),
        ("cached-bond-order-null", |value| {
            value["bond_analysis_cache"]["bonds"][0]["bond_order"] = serde_json::Value::Null;
        }),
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
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("malformed-cache-scene.json");
        let mut dto = valid_dto();
        attach_valid_cache(&mut dto);
        let mut value = serde_json::to_value(&dto).expect("test DTO serializes");
        edit(&mut value);
        write_json_value(&path, &value);

        let strict_error =
            load_session(&path).expect_err("strict load must reject malformed cache JSON");
        assert_session_file_error_is_malformed_json(case, strict_error);
        let recovery_error = load_session_recovering_display_cache(&path)
            .expect_err("recovering load must not turn malformed cache JSON into warnings");
        assert_session_file_error_is_malformed_json(case, recovery_error);
    }
}

#[test]
fn recovering_load_retains_a_valid_display_cache_without_warnings() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("cached-scene.json");
    let mut dto = valid_dto();
    attach_valid_cache(&mut dto);
    write_dto_json(&path, &dto);

    let outcome = load_session_recovering_display_cache(&path).expect("valid cached scene loads");
    assert!(outcome.discarded_cache_issues().is_empty());
    let display_cache = outcome
        .session()
        .display_connectivity_cache()
        .expect("a valid disposable cache should survive the recovering load path");
    assert_eq!(display_cache.len(), 1);
    assert_eq!(display_cache.bonds()[0].bond_order(), -0.04);
    assert!(outcome.session().display_connectivity_cache_is_current());
    assert_eq!(
        outcome.session().scene().derived_connectivity().len(),
        0,
        "even a valid file cache must remain display-only and must not be injected as domain connectivity"
    );
    assert_eq!(outcome.session().scene().next_bond_id(), 1);
    assert_eq!(outcome.session().scene().atom_count(), 2);
}

#[test]
fn recovering_load_drops_a_stale_display_cache_but_preserves_authoritative_scene() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("stale-cache-scene.json");
    let mut dto = valid_dto();
    attach_valid_cache(&mut dto);
    if let Some(cache) = &mut dto.bond_analysis_cache {
        cache.generation += 1;
    }
    write_dto_json(&path, &dto);

    assert!(
        load_session(&path).is_err(),
        "the strict load API must continue to reject an inconsistent cache"
    );

    let outcome = load_session_recovering_display_cache(&path)
        .expect("cache-only corruption should not discard the authoritative scene");
    let (session, warnings) = outcome.into_parts();
    assert!(
        warnings
            .iter()
            .any(|issue| issue.kind == ValidationIssueKind::InconsistentCacheGeneration),
        "the recovered load must preserve the cache-validation cause, got {warnings:?}"
    );
    assert!(session.display_connectivity_cache().is_none());
    assert_eq!(session.scene().atom_count(), 2);
    assert_eq!(session.calculation_generation(), 4);
    assert_eq!(session.controller().playback_state(), PlaybackState::Paused);
    assert_eq!(session.controller().simulation_time().as_f64(), 12.5);
}

#[test]
fn recovering_load_still_fails_when_authoritative_scene_content_is_invalid() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("mixed-corruption-scene.json");
    let mut dto = valid_dto();
    attach_valid_cache(&mut dto);
    if let Some(cache) = &mut dto.bond_analysis_cache {
        cache.generation += 1;
    }
    dto.electronic_state.total_electron_count = 3;
    dto.electronic_state.total_multiplicity = 2;
    let expected_authoritative_issues = validate_scene_authoritative(&dto)
        .unwrap_err()
        .into_issues();
    assert_eq!(
        validation_issue_shape(&expected_authoritative_issues).as_slice(),
        &[(
            "electronic_state.total_electron_count",
            ValidationIssueKind::InputElectronSumMismatch,
        )],
        "the mixed-corruption fixture should contain exactly one authoritative defect"
    );
    write_dto_json(&path, &dto);

    match load_session_recovering_display_cache(&path) {
        Err(SessionFileError::Persistence(PersistenceError::Content {
            source: FormatError::Validation(errors),
            ..
        })) => {
            assert_eq!(
                errors.issues, expected_authoritative_issues,
                "recovery must fail with exactly the authoritative defects; the simultaneous cache defect must not be rescued, downgraded, or reported as a warning"
            );
        }
        other => panic!("expected authoritative validation failure, got {other:?}"),
    }
}

#[test]
fn per_atom_input_electron_sum_mismatch_is_rejected_structurally() {
    let mut dto = valid_dto();
    dto.electronic_state.total_electron_count = 3;
    dto.electronic_state.total_multiplicity = 2;
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&dto).expect_err("input electron sum mismatch must fail"),
        ValidationIssueKind::InputElectronSumMismatch,
    );
}

#[test]
fn negative_quantum_bond_order_thresholds_are_format_validation_errors_before_adaptation() {
    let mut negative = valid_dto();
    negative.settings.bond_analysis.quantum_formation_threshold = -0.10;
    negative.settings.bond_analysis.quantum_removal_threshold = -0.20;
    assert!(
        negative.settings.bond_analysis.quantum_removal_threshold
            < negative.settings.bond_analysis.quantum_formation_threshold,
        "the fixture must isolate negativity from hysteresis ordering"
    );
    assert_invalid_scene_has_kind(
        scene_dto_to_session(&negative)
            .expect_err("negative quantum bond-order thresholds must fail validation"),
        ValidationIssueKind::InvalidBondAnalysisThresholds,
    );

    let mut zero_removal = valid_dto();
    let bond_analysis = &mut zero_removal.settings.bond_analysis;
    bond_analysis.quantum_formation_threshold = 0.20;
    bond_analysis.quantum_removal_threshold = 0.0;
    scene_dto_to_session(&zero_removal)
        .expect("zero remains a valid non-negative quantum removal threshold");
}

#[test]
fn oversized_positive_integers_are_narrowed_safely_instead_of_truncated() {
    let mut dto = valid_dto();
    dto.atoms[0].proton_count = i64::MAX;
    match scene_dto_to_session(&dto) {
        Err(AdapterError::IntegerNarrowing {
            path,
            value,
            target,
        }) => {
            assert_eq!(path, "atoms[0].proton_count");
            assert_eq!(value, i128::from(i64::MAX));
            assert!(target.contains("u16"));
        }
        other => panic!("expected IntegerNarrowing, got {other:?}"),
    }
}

#[test]
fn negative_signed_input_integers_are_reported_as_narrowing_failures() {
    let mut dto = valid_dto();
    dto.atoms[0].input_electron_count = -1;
    match scene_dto_to_session(&dto) {
        Err(AdapterError::IntegerNarrowing {
            path,
            value,
            target,
        }) => {
            assert_eq!(path, "atoms[0].input_electron_count");
            assert_eq!(value, -1);
            assert!(target.contains("u32"));
        }
        other => panic!("expected IntegerNarrowing, got {other:?}"),
    }
}

#[test]
fn wrong_format_and_schema_version_are_reported_structurally() {
    let mut wrong_format = valid_dto();
    wrong_format.format = "something-else".to_owned();
    assert!(matches!(
        scene_dto_to_session(&wrong_format),
        Err(AdapterError::WrongFormat { .. })
    ));

    let mut wrong_version = valid_dto();
    wrong_version.schema_version = SCENE_SCHEMA_VERSION + 1;
    match scene_dto_to_session(&wrong_version) {
        Err(AdapterError::UnsupportedSchemaVersion { found, supported }) => {
            assert_eq!(found, SCENE_SCHEMA_VERSION + 1);
            assert_eq!(supported, SCENE_SCHEMA_VERSION);
        }
        other => panic!("expected UnsupportedSchemaVersion, got {other:?}"),
    }
}

#[test]
fn invalid_method_metadata_is_rejected_on_output() {
    let mut session = SessionState::new(1);
    let invalid = MethodMetadata::new(
        None,
        Some("version-without-backend".to_owned()),
        None,
        None,
        None,
    );
    assert!(session.set_method_metadata(invalid));
    assert!(matches!(
        session_to_scene_dto(&session),
        Err(AdapterError::InvalidMethodMetadata { .. })
    ));
}

#[test]
fn save_and_load_round_trip_through_file_returns_paused_session() {
    let directory = tempfile::tempdir().expect("temporary directory should be created");
    let path = directory.path().join("session-round-trip.scene.json");

    let mut session = SessionState::new(77);
    let position = Position::new(0.125, -0.25, 0.5).expect("finite position");
    let velocity = Velocity::new(0.01, -0.02, 0.03).expect("finite velocity");
    let atom_id = add_manual_atom(&mut session, 1, 0, 1, 2, position, velocity);
    for _ in 0..3 {
        let _ = session.rng_mut().next_u64();
    }

    assert_eq!(
        session.controller().playback_state(),
        PlaybackState::Running
    );
    save_session(&path, &session).expect("session should save");
    assert!(path.exists(), "save should create the target file");
    let mut loaded = load_session(&path).expect("saved session should load");

    assert_eq!(loaded.controller().playback_state(), PlaybackState::Paused);
    assert_eq!(loaded.scene().atom_count(), 1);
    let loaded_atom = loaded.scene().atom(atom_id).expect("atom should exist");
    assert_eq!(loaded_atom.position(), position);
    assert_eq!(loaded_atom.velocity(), velocity);
    assert_eq!(loaded.scene().undo_len(), 0);
    assert_eq!(loaded.controller().uncommitted_step_count(), 0);
    assert_eq!(loaded.rng().seed(), session.rng().seed());
    assert_eq!(loaded.rng().state(), session.rng().state());
    assert_eq!(loaded.rng_mut().next_u64(), {
        let mut expected = session.rng().clone();
        expected.next_u64()
    });
}

fn pending_one_atom_session(seed: u64) -> (SessionState, AtomId, CalculationToken) {
    let mut session = SessionState::new(seed);
    let atom_id = add_neutral_test_atom(&mut session, 1, 0, 0.0);
    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start");
    (session, atom_id, token)
}

fn assert_no_runtime_scheduling_keys(value: &serde_json::Value, case: &str) {
    const FORBIDDEN_KEYS: &[&str] = &[
        "playback",
        "playback_state",
        "run_state",
        "calculation",
        "calculation_status",
        "calculation_token",
        "work_queue",
        "queued_steps",
        "in_flight_calculation",
        "cancelled_calculation",
        "held_calculation",
        "next_step_sequence",
        "next_calculation_nonce",
        "accumulator_remainder_fs",
        "achieved_speed",
    ];
    match value {
        serde_json::Value::Object(map) => {
            for (key, nested) in map {
                assert!(
                    !FORBIDDEN_KEYS.contains(&key.as_str()),
                    "{case}: runtime scheduling/lifecycle key {key:?} must not be persisted"
                );
                assert_no_runtime_scheduling_keys(nested, case);
            }
        }
        serde_json::Value::Array(items) => {
            for nested in items {
                assert_no_runtime_scheduling_keys(nested, case);
            }
        }
        _ => {}
    }
}

fn assert_transient_calculation_state_loads_idle(case: &str, session: &SessionState) {
    let dto = session_to_scene_dto(session).unwrap_or_else(|error| {
        panic!("{case}: session with transient calculation state should convert: {error}")
    });
    let serialized = serde_json::to_value(&dto).expect("scene DTO should become a JSON value");
    assert_no_runtime_scheduling_keys(&serialized, case);

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join(format!("{case}.scene.json"));
    save_session(&path, session).unwrap_or_else(|error| {
        panic!("{case}: session with transient calculation state should save: {error}")
    });
    let loaded = load_session(&path)
        .unwrap_or_else(|error| panic!("{case}: saved session should load: {error}"));

    assert_eq!(loaded.controller().playback_state(), PlaybackState::Paused);
    assert!(matches!(
        loaded.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    assert_eq!(loaded.controller().uncommitted_step_count(), 0);
    assert_eq!(loaded.controller().accumulator_remainder().as_f64(), 0.0);
    assert_eq!(
        loaded.calculation_generation(),
        session.calculation_generation(),
        "{case}: only the authoritative generation scalar may round-trip; runtime work may not"
    );
}

#[test]
fn uncommitted_cancelled_and_invalidated_calculation_state_is_not_persisted_as_valid_work() {
    let mut cases: Vec<(&str, SessionState)> = Vec::new();

    let (pending, _, _) = pending_one_atom_session(501);
    assert!(matches!(
        pending.controller().calculation_status(),
        CalculationStatus::Pending { .. }
    ));
    cases.push(("pending-calculation", pending));

    let (mut held, _, token) = pending_one_atom_session(502);
    held.controller_mut()
        .fail_calculation(
            token,
            CalculationFailure::new(
                CalculationFailureKind::BackendFailed,
                "deterministic test failure",
            ),
        )
        .expect("pending calculation should become held");
    assert!(matches!(
        held.controller().calculation_status(),
        CalculationStatus::Held { .. }
    ));
    cases.push(("held-calculation", held));

    let (mut cancelled, _, token) = pending_one_atom_session(503);
    cancelled
        .controller_mut()
        .cancel_calculation(token)
        .expect("pending calculation should cancel");
    assert!(matches!(
        cancelled.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    assert_eq!(cancelled.controller().uncommitted_step_count(), 1);
    cases.push(("cancelled-calculation", cancelled));

    let mut ready = SessionState::new(504);
    let ready_atom = add_neutral_test_atom(&mut ready, 1, 0, 0.0);
    let (_ready_token, _ready_states) = prepare_one_atom_single_step(&mut ready, ready_atom);
    assert!(matches!(
        ready.controller().calculation_status(),
        CalculationStatus::ReadyToIntegrate { .. }
    ));
    cases.push(("ready-to-integrate-calculation", ready));

    let (mut invalidated, atom_id, _) = pending_one_atom_session(505);
    let moved = Position::new(0.35, 0.0, 0.0).expect("finite moved position");
    let edit = invalidated
        .apply_command(DomainCommand::move_atom(atom_id, moved))
        .expect("moving the test atom should invalidate the pending calculation");
    assert!(matches!(
        edit.calculation_invalidation().invalidated_calculation(),
        Some(CalculationStatus::Pending { .. })
    ));
    assert!(matches!(
        invalidated.controller().calculation_status(),
        CalculationStatus::Idle
    ));
    cases.push(("invalidated-stale-calculation", invalidated));

    for (case, session) in &cases {
        assert_transient_calculation_state_loads_idle(case, session);
    }
}

#[test]
fn calculation_tokens_do_not_repeat_across_session_save_load_replacement() {
    // Regression test for cross-session calculation-token reuse. The backend
    // runtime — its in-flight workers, stale-message bookkeeping and detached
    // token list — survives session replacement, while loading reconstructs
    // the controller with step sequences restarted at zero and the persisted
    // authoritative generation restored exactly. Before process-wide nonce
    // allocation, the first post-load attempt at step zero exactly reproduced
    // a pre-load token, so a stale worker's terminal output could be
    // misattributed to the fresh post-load attempt or the fresh attempt's
    // terminal output misdiscarded as detached worker output.
    let (session, _atom_id, pre_load_token) = pending_one_atom_session(7331);
    assert_eq!(pre_load_token.step_sequence(), 0);

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("token-reuse-regression.scene.json");
    save_session(&path, &session).expect("session should save");
    let mut loaded = load_session(&path).expect("saved session should load");
    assert_eq!(
        loaded.calculation_generation(),
        pre_load_token.authoritative_generation(),
        "the persisted generation must round-trip exactly for this regression scenario"
    );

    // The loaded controller starts paused without queued work; the first
    // single-step recreates step sequence zero, so step sequence and
    // authoritative generation of the post-load attempt exactly match the
    // pre-load attempt.
    loaded
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let post_load_token = loaded
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start on the loaded session");

    assert_eq!(
        post_load_token.step_sequence(),
        pre_load_token.step_sequence(),
        "the regression scenario requires identical step sequences"
    );
    assert_eq!(
        post_load_token.authoritative_generation(),
        pre_load_token.authoritative_generation(),
        "the regression scenario requires identical generations"
    );
    assert_ne!(
        post_load_token, pre_load_token,
        "process-wide nonce allocation must make exact token reuse impossible across a reload"
    );
    assert_ne!(post_load_token.nonce(), pre_load_token.nonce());
}

fn prepare_one_atom_single_step(
    session: &mut SessionState,
    atom_id: crate::domain::AtomId,
) -> (
    crate::simulation::CalculationToken,
    Vec<crate::simulation::IntegratedAtomState>,
) {
    let atom = session
        .scene()
        .atom(atom_id)
        .expect("test atom must exist before integration setup");
    let position = atom.position();
    let velocity = atom.velocity();

    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("calculation should start");
    let validated_forces =
        validate_cartesian_forces_electronvolt_per_angstrom(&[[0.0, 0.0, 0.0]], 1)
            .expect("one finite zero force is valid for one atom");
    session
        .controller_mut()
        .finish_calculation_with_validated_forces(token, &validated_forces)
        .expect("validated calculation should become ready");

    let atoms = [IntegratorAtomInput::from_raw_parts(
        atom_id,
        position,
        velocity,
        1.007_825_031_9,
    )];
    let forces = [KeyedForce::new(atom_id, [0.0, 0.0, 0.0])];
    let end_positions = velocity_verlet_positions(&atoms, 0.5, &forces)
        .expect("zero-force position phase should integrate");
    let states = velocity_verlet_finish(&atoms, 0.5, &forces, &end_positions, &forces)
        .expect("zero-force finish phase should integrate");

    (token, states)
}

fn ready_one_atom_integration_session() -> (
    SessionState,
    crate::domain::AtomId,
    crate::simulation::CalculationToken,
    Vec<crate::simulation::IntegratedAtomState>,
) {
    let mut session = SessionState::new(1234);
    let position = Position::new(0.25, -0.5, 0.75).expect("finite position");
    let velocity = Velocity::new(0.01, -0.02, 0.03).expect("finite velocity");
    let atom_id = add_manual_atom(&mut session, 1, 0, 1, 2, position, velocity);
    let (token, states) = prepare_one_atom_single_step(&mut session, atom_id);

    (session, atom_id, token, states)
}

/// Advances exactly one zero-atom bookkeeping step through the session API.
/// This is not fabricated dynamics: an empty scene has no nuclear degrees of
/// freedom, so only controller time bookkeeping is committed.
fn commit_exact_zero_atom_single_step(session: &mut SessionState) {
    assert_eq!(session.scene().atom_count(), 0);
    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("zero-atom bookkeeping should begin");
    let empty_forces = validate_cartesian_forces_electronvolt_per_angstrom(&[], 0)
        .expect("an empty force batch is exact for an empty scene");
    session
        .controller_mut()
        .finish_calculation_with_validated_forces(token, &empty_forces)
        .expect("zero-atom bookkeeping should become ready");
    session
        .commit_zero_atom_step(token)
        .expect("zero-atom bookkeeping should commit through the session");
}

#[test]
fn integrated_step_commit_updates_scene_time_revision_and_generation_atomically() {
    let (mut session, atom_id, token, states) = ready_one_atom_integration_session();
    let original_revision = session.scene().structure_revision();
    let original_generation = session.calculation_generation();
    let undo_len = session.scene().undo_len();

    let outcome = session
        .commit_integrated_step(token, &states)
        .expect("ready validated integration should commit");

    let atom = session.scene().atom(atom_id).expect("atom should remain");
    assert_eq!(atom.position(), states[0].position());
    assert_eq!(atom.velocity(), states[0].velocity());
    assert_eq!(outcome.structure_revision(), original_revision + 1);
    assert_eq!(session.scene().structure_revision(), original_revision + 1);
    assert_eq!(outcome.step_commit().end_time().as_f64(), 0.5);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.5);
    assert_eq!(session.calculation_generation(), original_generation + 1);
    assert_eq!(
        outcome
            .calculation_invalidation()
            .new_authoritative_generation(),
        original_generation + 1
    );
    assert!(
        outcome
            .calculation_invalidation()
            .invalidated_calculation()
            .is_none(),
        "the just-committed calculation is complete, not cancelled stale work"
    );
    assert_eq!(session.scene().undo_len(), undo_len);
    assert_eq!(session.controller().playback_state(), PlaybackState::Paused);
}

#[test]
fn nonzero_time_undo_is_rejected_without_mutating_history_scene_controller_time_or_generation() {
    let (mut session, atom_id, token, states) = ready_one_atom_integration_session();
    session
        .commit_integrated_step(token, &states)
        .expect("ready validated integration should commit");
    assert_eq!(session.controller().simulation_time().as_f64(), 0.5);
    assert!(session.scene().can_undo());
    assert_eq!(session.scene().undo_len(), 1);
    assert_eq!(session.scene().redo_len(), 0);

    // Keep explicit in-flight work in the controller. A rejected undo must not
    // invalidate or otherwise disturb it because no authoritative edit occurs.
    session
        .controller_mut()
        .request_single_step()
        .expect("a second single-step request should be accepted");
    let pending_token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("the second step should enter the calculation lifecycle");
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Pending { token, .. } if token == pending_token
    ));

    let scene_before = session.scene().clone();
    let controller_before = controller_snapshot(&session);
    let undo_len_before = session.scene().undo_len();
    let redo_len_before = session.scene().redo_len();
    let integrated_position = session.scene().atom(atom_id).unwrap().position();
    let integrated_velocity = session.scene().atom(atom_id).unwrap().velocity();

    let error = session
        .undo()
        .expect_err("structural undo must be unavailable at nonzero committed time");
    let message = error.to_string();
    match &error {
        SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
            direction,
            simulation_time,
        } => {
            assert_eq!(*direction, UndoRedoDirection::Undo);
            assert_eq!(simulation_time.as_f64(), 0.5);
        }
        other => panic!("expected nonzero-time undo unavailability, got {other:?}"),
    }
    assert!(message.contains("structural undo is unavailable"));
    assert!(message.contains("cannot rewind simulation time"));
    assert!(message.contains("forward-time edit"));

    assert_eq!(session.scene(), &scene_before);
    assert_eq!(controller_snapshot(&session), controller_before);
    assert_eq!(session.scene().undo_len(), undo_len_before);
    assert_eq!(session.scene().redo_len(), redo_len_before);
    assert!(session.scene().can_undo());
    assert!(!session.scene().can_redo());
    assert_eq!(
        session.calculation_generation(),
        controller_before.authoritative_generation
    );
    assert_eq!(session.controller().simulation_time().as_f64(), 0.5);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::Pending { token, .. } if token == pending_token
    ));
    let atom = session
        .scene()
        .atom(atom_id)
        .expect("atom must not be removed");
    assert_eq!(atom.position(), integrated_position);
    assert_eq!(atom.velocity(), integrated_velocity);
}

#[test]
fn least_positive_nonzero_time_still_disables_structural_undo() {
    let mut dto = valid_dto();
    // The least positive representable f64 is subnormal, but still nonzero.
    let least_positive = f64::from_bits(1);
    dto.simulation_time_fs = least_positive;
    let mut session = scene_dto_to_session(&dto).expect("tiny positive time should load");
    add_neutral_test_atom(&mut session, 1, 0, 2.0);
    assert!(session.scene().can_undo());

    let atom_1 = AtomId::new(1).expect("valid atom ID");
    let atom_2 = AtomId::new(2).expect("valid atom ID");
    let endpoints = BondEndpoints::new(atom_1, atom_2).expect("distinct endpoints");
    let display_bond = DisplayCachedBond::new(endpoints, 0.5).expect("finite display order");
    let display_cache =
        DisplayConnectivityCache::new(session.calculation_generation(), vec![display_bond])
            .expect("one endpoint pair is not duplicated");
    session
        .set_display_connectivity_cache(display_cache)
        .expect("current cache with existing endpoints should install");
    let display_cache_before = session.display_connectivity_cache().cloned();
    let generation_before = session.calculation_generation();

    let error = session
        .undo()
        .expect_err("any nonzero committed time must disable structural undo");
    match &error {
        SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
            direction,
            simulation_time,
        } => {
            assert_eq!(*direction, UndoRedoDirection::Undo);
            assert_eq!(simulation_time.as_f64(), least_positive);
        }
        other => panic!("expected nonzero-time undo unavailability, got {other:?}"),
    }
    assert!(session.scene().can_undo());
    assert_eq!(session.scene().undo_len(), 1);
    assert_eq!(session.calculation_generation(), generation_before);
    assert_eq!(
        session.display_connectivity_cache(),
        display_cache_before.as_ref()
    );
    assert_eq!(
        session.controller().simulation_time().as_f64(),
        least_positive
    );
}

#[test]
fn nonzero_time_redo_is_rejected_and_redo_history_is_preserved() {
    let mut session = SessionState::new(14);
    add_neutral_test_atom(&mut session, 1, 0, 0.0);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
    session
        .undo()
        .expect("zero-time undo should create redo history");
    assert_eq!(session.scene().atom_count(), 0);
    assert_eq!(session.scene().undo_len(), 0);
    assert_eq!(session.scene().redo_len(), 1);

    commit_exact_zero_atom_single_step(&mut session);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.5);
    assert_eq!(
        session.scene().redo_len(),
        1,
        "advancing time must not silently clear redo history"
    );

    let scene_before = session.scene().clone();
    let controller_before = controller_snapshot(&session);
    let error = session
        .redo()
        .expect_err("structural redo must be unavailable at nonzero committed time");
    let message = error.to_string();
    match &error {
        SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
            direction,
            simulation_time,
        } => {
            assert_eq!(*direction, UndoRedoDirection::Redo);
            assert_eq!(simulation_time.as_f64(), 0.5);
        }
        other => panic!("expected nonzero-time redo unavailability, got {other:?}"),
    }
    assert!(message.contains("structural redo is unavailable"));
    assert!(message.contains("cannot rewind simulation time"));
    assert!(message.contains("forward-time edit"));

    assert_eq!(session.scene(), &scene_before);
    assert_eq!(controller_snapshot(&session), controller_before);
    assert_eq!(session.scene().undo_len(), 0);
    assert_eq!(session.scene().redo_len(), 1);
    assert_eq!(session.scene().atom_count(), 0);
    assert_eq!(
        session.calculation_generation(),
        controller_before.authoritative_generation
    );
    assert_eq!(session.controller().simulation_time().as_f64(), 0.5);

    // Rejection is stable and repeatable rather than a one-shot consumption of
    // redo history. There is no session operation that rewinds time back to zero.
    let repeated_error = session
        .redo()
        .expect_err("repeated redo must remain an explicit nonzero-time rejection");
    assert_eq!(repeated_error, error);
    assert_eq!(session.scene(), &scene_before);
    assert_eq!(controller_snapshot(&session), controller_before);
    assert_eq!(session.scene().redo_len(), 1);
}

#[test]
fn rejected_undo_preserves_existing_redo_history_and_rejected_redo_is_explicit() {
    let mut session = SessionState::new(15);
    let position = Position::new(0.1, 0.0, 0.0).expect("finite position");
    let velocity = Velocity::new(0.01, 0.0, 0.0).expect("finite velocity");
    let atom_id = add_manual_atom(&mut session, 1, 0, 1, 2, position, velocity);
    session
        .apply_command(DomainCommand::delete_atom(
            atom_id,
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("deleting the test atom should be valid");
    session
        .undo()
        .expect("zero-time undo of the deletion should restore the atom");
    assert_eq!(session.scene().undo_len(), 1);
    assert_eq!(session.scene().redo_len(), 1);
    assert!(session.scene().atom(atom_id).is_some());

    let (token, states) = prepare_one_atom_single_step(&mut session, atom_id);
    session
        .commit_integrated_step(token, &states)
        .expect("ready validated integration should commit");
    assert_eq!(session.controller().simulation_time().as_f64(), 0.5);
    assert_eq!(session.scene().undo_len(), 1);
    assert_eq!(session.scene().redo_len(), 1);

    let scene_before = session.scene().clone();
    let controller_before = controller_snapshot(&session);
    let undo_error = session
        .undo()
        .expect_err("undo must be rejected at nonzero committed time");
    assert!(matches!(
        &undo_error,
        SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
            direction: UndoRedoDirection::Undo,
            ..
        }
    ));
    assert_eq!(session.scene(), &scene_before);
    assert_eq!(controller_snapshot(&session), controller_before);
    assert_eq!(session.scene().undo_len(), 1);
    assert_eq!(
        session.scene().redo_len(),
        1,
        "rejected undo must not consume, create, or clear redo history"
    );

    let redo_error = session
        .redo()
        .expect_err("redo after the rejected undo must also be an explicit rejection");
    let redo_message = redo_error.to_string();
    assert!(matches!(
        &redo_error,
        SessionUndoRedoError::UnavailableAtNonzeroSimulationTime {
            direction: UndoRedoDirection::Redo,
            ..
        }
    ));
    assert!(redo_message.contains("structural redo is unavailable"));
    assert!(redo_message.contains("cannot rewind simulation time"));
    assert_eq!(session.scene(), &scene_before);
    assert_eq!(controller_snapshot(&session), controller_before);
    assert_eq!(session.scene().undo_len(), 1);
    assert_eq!(session.scene().redo_len(), 1);
}

#[test]
fn integrated_step_domain_rejection_leaves_scene_and_controller_unmutated() {
    let (mut session, atom_id, token, states) = ready_one_atom_integration_session();
    let original_scene = session.scene().clone();
    let original_revision = session.scene().structure_revision();
    let original_generation = session.calculation_generation();

    let error = session
        .commit_integrated_step(token, &states[..0])
        .expect_err("an incomplete keyed state batch must be rejected");
    assert!(matches!(
        error,
        SessionIntegrationError::InvalidIntegratedState(
            DomainError::IntegratedAtomStateCountMismatch {
                expected: 1,
                supplied: 0
            }
        )
    ));

    assert_eq!(session.scene(), &original_scene);
    assert_eq!(session.scene().structure_revision(), original_revision);
    assert_eq!(session.calculation_generation(), original_generation);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::ReadyToIntegrate { .. }
    ));
    assert!(session.scene().atom(atom_id).is_some());
}

#[test]
fn stale_integrated_step_token_rejection_leaves_scene_unmutated() {
    let mut session = SessionState::new(99);
    let position = Position::new(0.0, 0.0, 0.0).expect("finite position");
    let velocity = Velocity::zero();
    let atom_id = add_manual_atom(&mut session, 1, 0, 1, 2, position, velocity);
    session.controller_mut().pause();
    session
        .controller_mut()
        .request_single_step()
        .expect("single-step request should be accepted");
    let stale_token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("first calculation should start");
    session
        .controller_mut()
        .cancel_calculation(stale_token)
        .expect("first calculation should cancel");
    let current_token = session
        .controller_mut()
        .begin_next_calculation()
        .expect("retry should receive a fresh nonce");
    let validated_forces =
        validate_cartesian_forces_electronvolt_per_angstrom(&[[0.0, 0.0, 0.0]], 1)
            .expect("valid force batch");
    session
        .controller_mut()
        .finish_calculation_with_validated_forces(current_token, &validated_forces)
        .expect("current calculation should become ready");

    let atoms = [IntegratorAtomInput::from_raw_parts(
        atom_id, position, velocity, 1.0,
    )];
    let forces = [KeyedForce::new(atom_id, [0.0, 0.0, 0.0])];
    let end_positions = velocity_verlet_positions(&atoms, 0.5, &forces).unwrap();
    let states = velocity_verlet_finish(&atoms, 0.5, &forces, &end_positions, &forces).unwrap();
    let original_scene = session.scene().clone();
    let original_generation = session.calculation_generation();

    let error = session
        .commit_integrated_step(stale_token, &states)
        .expect_err("stale token must not commit");
    assert!(matches!(
        error,
        SessionIntegrationError::StepCommit(CommitStepError::TokenMismatch { .. })
    ));
    assert_eq!(session.scene(), &original_scene);
    assert_eq!(session.calculation_generation(), original_generation);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::ReadyToIntegrate { .. }
    ));
}

#[test]
fn paused_ready_integration_is_retained_without_scene_mutation() {
    let (mut session, _atom_id, token, states) = ready_one_atom_integration_session();
    session.controller_mut().pause();
    let original_scene = session.scene().clone();
    let original_generation = session.calculation_generation();

    let error = session
        .commit_integrated_step(token, &states)
        .expect_err("paused playback must retain rather than commit a ready step");
    assert!(matches!(
        error,
        SessionIntegrationError::StepCommit(CommitStepError::PlaybackPaused)
    ));
    assert_eq!(session.scene(), &original_scene);
    assert_eq!(session.calculation_generation(), original_generation);
    assert_eq!(session.controller().simulation_time().as_f64(), 0.0);
    assert!(matches!(
        session.controller().calculation_status(),
        CalculationStatus::ReadyToIntegrate { .. }
    ));
}
