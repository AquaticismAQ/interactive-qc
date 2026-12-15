//! Domain unit tests.
//!
//! Scientific-looking numbers in lookup fixtures are deliberately simple,
//! self-contained test values. They are not periodic-table or isotope data and
//! are never used by production domain logic.

use std::collections::BTreeSet;

use super::*;

struct TestData;

impl ElementSymbolLookup for TestData {
    fn element_symbol(&self, z: u16) -> Option<&str> {
        match z {
            1 => Some("H"),
            6 => Some("C"),
            7 => Some("N"),
            8 => Some("O"),
            _ => None,
        }
    }
}

impl IsotopeMassLookup for TestData {
    fn isotope_mass_u(&self, z: u16, neutron_count: u16) -> Option<f64> {
        // Artificial linear fixture values, not scientific isotope masses.
        match z {
            1 | 6 | 7 | 8 => Some(10.0 * f64::from(z) + f64::from(neutron_count)),
            _ => None,
        }
    }
}

impl CovalentRadiusLookup for TestData {
    fn covalent_radius_angstrom(&self, z: u16) -> Option<f64> {
        // Artificial uniform fixture radius used only to exercise arithmetic.
        match z {
            1 | 6 | 7 | 8 => Some(1.0),
            _ => None,
        }
    }
}

struct InvalidRadiusData;

impl CovalentRadiusLookup for InvalidRadiusData {
    fn covalent_radius_angstrom(&self, _z: u16) -> Option<f64> {
        Some(f64::NAN)
    }
}

struct InfiniteRadiusData;

impl CovalentRadiusLookup for InfiniteRadiusData {
    fn covalent_radius_angstrom(&self, _z: u16) -> Option<f64> {
        Some(f64::INFINITY)
    }
}

struct NonPositiveRadiusData;

impl CovalentRadiusLookup for NonPositiveRadiusData {
    fn covalent_radius_angstrom(&self, _z: u16) -> Option<f64> {
        Some(0.0)
    }
}

struct LargeRadiusData;

impl CovalentRadiusLookup for LargeRadiusData {
    fn covalent_radius_angstrom(&self, _z: u16) -> Option<f64> {
        Some(1.0e306)
    }
}

struct InvalidMassData;

impl IsotopeMassLookup for InvalidMassData {
    fn isotope_mass_u(&self, _z: u16, _neutron_count: u16) -> Option<f64> {
        Some(f64::NAN)
    }
}

fn species(z: u16, neutrons: u16) -> NuclearSpecies {
    NuclearSpecies::new(z, neutrons).expect("test species should be valid")
}

fn position(x: f64) -> Position {
    Position::new(x, 0.0, 0.0).expect("test position should be finite")
}

fn position3(x: f64, y: f64, z: f64) -> Position {
    Position::new(x, y, z).expect("test position should be finite")
}

fn assert_position_close(actual: Position, expected: Position, tolerance: f64) {
    for (label, actual, expected) in [
        ("x", actual.x().value(), expected.x().value()),
        ("y", actual.y().value(), expected.y().value()),
        ("z", actual.z().value(), expected.z().value()),
    ] {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label} coordinate mismatch: actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }
}

fn velocity(x: f64, y: f64, z: f64) -> Velocity {
    Velocity::new(x, y, z).expect("test velocity should be finite")
}

fn atom_with_kinematics(
    z: u16,
    neutrons: u16,
    electrons: u32,
    position: Position,
    velocity: Velocity,
) -> AtomSpec {
    AtomSpec::automatic(species(z, neutrons), electrons, position, velocity)
}

fn atom(z: u16, neutrons: u16, electrons: u32, x: f64) -> AtomSpec {
    AtomSpec::automatic(
        species(z, neutrons),
        electrons,
        position(x),
        Velocity::zero(),
    )
}

fn neutral_atom(z: u16, neutrons: u16, x: f64) -> AtomSpec {
    AtomSpec::neutral(species(z, neutrons), position(x), Velocity::zero())
}

fn add_atom(scene: &mut ChemicalScene, atom: AtomSpec) -> AtomId {
    let outcome = scene
        .apply_command(DomainCommand::add_atom(
            atom,
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("add atom should succeed");
    match outcome.effect() {
        CommandEffect::AtomAdded { atom_id } => *atom_id,
        other => panic!("unexpected command effect: {other:?}"),
    }
}

fn kinematic_snapshot(scene: &ChemicalScene) -> Vec<(AtomId, Position, Velocity)> {
    scene
        .atoms()
        .map(|atom| (atom.id(), atom.position(), atom.velocity()))
        .collect()
}

fn distance_provenance() -> AnalysisProvenance {
    AnalysisProvenance::distance_thresholds("self-contained unit-test radii fixture v1")
        .expect("test provenance should be valid")
}

fn quantum_provenance() -> AnalysisProvenance {
    AnalysisProvenance::quantum_backend(
        "unit-test backend double",
        "0.0-test",
        "orders supplied directly by test; no prediction",
    )
    .expect("test provenance should be valid")
}

fn update_distance(scene: &mut ChemicalScene, generation: u64) -> DistanceConnectivityReport {
    scene
        .update_distance_connectivity(
            &TestData,
            CalculationGeneration(generation),
            &BondAnalysisThresholds::default(),
            distance_provenance(),
        )
        .expect("distance update should succeed")
}

fn update_quantum(
    scene: &mut ChemicalScene,
    endpoints: BondEndpoints,
    order: f64,
    generation: u64,
) -> QuantumConnectivityReport {
    scene
        .update_quantum_connectivity(
            [QuantumBondOrderObservation {
                endpoints,
                order: BondOrder::new(order).expect("test order should be valid"),
                confidence: AnalysisConfidence::Unknown,
            }],
            CalculationGeneration(generation),
            &BondAnalysisThresholds::default(),
            quantum_provenance(),
        )
        .expect("quantum observation update should succeed")
}

#[test]
fn nuclear_species_isotope_arithmetic_charge_and_bounds() {
    let carbon12 = species(6, 6);
    assert_eq!(carbon12.z(), 6);
    assert_eq!(carbon12.neutron_count(), 6);
    assert_eq!(carbon12.mass_number(), 12);
    assert_eq!(carbon12.neutral_electron_count(), 6);
    assert_eq!(carbon12.input_charge_e(6), 0);
    assert_eq!(carbon12.input_charge_e(4), 2);
    assert_eq!(carbon12.input_charge_e(8), -2);

    let protium = species(1, 0);
    assert_eq!(protium.mass_number(), 1);

    assert!(matches!(
        NuclearSpecies::new(0, 0),
        Err(DomainError::InvalidAtomicNumber { z: 0 })
    ));
    assert!(serde_json::from_str::<NuclearSpecies>(r#"{"z":0,"neutron_count":0}"#).is_err());
}

#[test]
fn multiplicity_bounds_and_parity_are_enforced() {
    let singlet = Multiplicity::new(1).unwrap();
    let doublet = Multiplicity::new(2).unwrap();
    let triplet = Multiplicity::new(3).unwrap();
    let quartet = Multiplicity::new(4).unwrap();

    validate_multiplicity(2, singlet).unwrap();
    validate_multiplicity(2, triplet).unwrap();
    validate_multiplicity(1, doublet).unwrap();
    validate_multiplicity(0, singlet).unwrap();

    assert!(matches!(
        validate_multiplicity(2, doublet),
        Err(DomainError::MultiplicityParityMismatch { .. })
    ));
    assert!(matches!(
        validate_multiplicity(1, singlet),
        Err(DomainError::MultiplicityParityMismatch { .. })
    ));
    assert!(matches!(
        validate_multiplicity(2, quartet),
        Err(DomainError::MultiplicityExceedsElectronCount { .. })
    ));
    assert!(matches!(
        Multiplicity::new(0),
        Err(DomainError::NonPositiveMultiplicity)
    ));

    assert_eq!(lowest_valid_multiplicity(0).get(), 1);
    assert_eq!(lowest_valid_multiplicity(1).get(), 2);
    assert_eq!(lowest_valid_multiplicity(2).get(), 1);
}

#[test]
fn atom_fragment_multiplicity_is_input_metadata_with_same_validity_rules() {
    let hydrogen = species(1, 0);
    let automatic = AtomSpec::automatic(hydrogen, 1, position(0.0), Velocity::zero());
    assert_eq!(automatic.input_multiplicity().get(), 2);

    let doublet = Multiplicity::new(2).unwrap();
    let manual = AtomSpec::manual(hydrogen, 1, doublet, position(0.0), Velocity::zero())
        .expect("doublet is valid for one input electron");
    assert_eq!(manual.input_multiplicity(), doublet);

    let singlet = Multiplicity::new(1).unwrap();
    assert!(matches!(
        AtomSpec::manual(hydrogen, 1, singlet, position(0.0), Velocity::zero()),
        Err(DomainError::MultiplicityParityMismatch { .. })
    ));
}

#[test]
fn finite_numeric_validation_rejects_nan_and_infinity() {
    assert!(matches!(
        Position::new(f64::NAN, 0.0, 0.0),
        Err(DomainError::NonFinite { .. })
    ));
    assert!(matches!(
        Position::new(0.0, f64::INFINITY, 0.0),
        Err(DomainError::NonFinite { .. })
    ));
    assert!(matches!(
        Velocity::new(0.0, 0.0, f64::NEG_INFINITY),
        Err(DomainError::NonFinite { .. })
    ));
    assert!(matches!(
        Angstrom::new(f64::NAN),
        Err(DomainError::NonFinite { .. })
    ));
    assert!(matches!(
        BondOrder::new(f64::NAN),
        Err(DomainError::NonFinite { .. })
    ));
    assert!(matches!(
        UnitlessRatio::new(0.0),
        Err(DomainError::NonPositive { .. })
    ));

    let far_positive = Position::new(f64::MAX, 0.0, 0.0).unwrap();
    let far_negative = Position::new(-f64::MAX, 0.0, 0.0).unwrap();
    assert!(matches!(
        far_positive.displacement_to(far_negative),
        Err(DomainError::NonFiniteCalculation { .. })
    ));
}

#[test]
fn adding_atoms_updates_total_electronic_state_with_explicit_automatic_semantics() {
    let mut scene = ChemicalScene::new();
    assert_eq!(scene.electronic_state().total_electron_count(), 0);
    assert_eq!(scene.electronic_state().multiplicity().get(), 1);

    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    assert_eq!(scene.electronic_state().total_electron_count(), 1);
    assert_eq!(scene.electronic_state().multiplicity().get(), 2);

    add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    assert_eq!(scene.electronic_state().total_electron_count(), 2);
    assert_eq!(scene.electronic_state().multiplicity().get(), 1);
}

#[test]
fn manual_resulting_multiplicity_is_accepted_when_spin_compatible() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let triplet = Multiplicity::new(3).unwrap();
    let outcome = scene
        .apply_command(DomainCommand::add_atom(
            neutral_atom(1, 0, 2.0),
            MultiplicitySelection::Manual(triplet),
        ))
        .expect("triplet is positive, odd, and within the two-electron bound");
    assert!(matches!(outcome.effect(), CommandEffect::AtomAdded { .. }));
    assert_eq!(scene.electronic_state().total_electron_count(), 2);
    assert_eq!(scene.electronic_state().multiplicity(), triplet);
}

#[test]
fn invalid_commands_are_rejected_atomically() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let before = scene.clone();

    let invalid_doublet_for_two_electrons = Multiplicity::new(2).unwrap();
    let result = scene.apply_command(DomainCommand::add_atom(
        neutral_atom(1, 0, 2.0),
        MultiplicitySelection::Manual(invalid_doublet_for_two_electrons),
    ));
    assert!(matches!(
        result,
        Err(DomainError::MultiplicityParityMismatch { .. })
    ));
    assert_eq!(scene, before);

    let missing = AtomId::new(999).unwrap();
    assert!(matches!(
        scene.apply_command(DomainCommand::move_atom(missing, position(5.0))),
        Err(DomainError::AtomNotFound { id }) if id == missing
    ));
    assert_eq!(scene, before);

    assert!(matches!(
        scene.apply_command(DomainCommand::delete_atom(
            missing,
            MultiplicitySelection::AutomaticLowestValid,
        )),
        Err(DomainError::AtomNotFound { id }) if id == missing
    ));
    assert_eq!(scene, before);

    let invalid_singlet_for_one_electron = Multiplicity::new(1).unwrap();
    assert!(matches!(
        scene.apply_command(DomainCommand::set_total_multiplicity(
            invalid_singlet_for_one_electron,
        )),
        Err(DomainError::MultiplicityParityMismatch { .. })
    ));
    assert_eq!(scene, before);
}

#[test]
fn move_command_undo_redo_and_redo_invalidation() {
    let mut scene = ChemicalScene::new();
    let atom_id = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let moved = position(3.5);
    let move_revision = scene
        .apply_command(DomainCommand::move_atom(atom_id, moved))
        .unwrap()
        .revision();
    assert_eq!(scene.atom(atom_id).unwrap().position(), moved);

    let undo = scene.undo().expect("move should be undoable");
    assert_eq!(undo.direction(), UndoRedoDirection::Undo);
    assert_eq!(
        undo.simulation_time_effect(),
        SimulationTimeEffect::NotRewound
    );
    assert!(undo.revision() > move_revision);
    assert_eq!(scene.atom(atom_id).unwrap().position(), position(0.0));

    let redo = scene.redo().expect("move should be redoable");
    assert_eq!(redo.direction(), UndoRedoDirection::Redo);
    assert_eq!(
        redo.simulation_time_effect(),
        SimulationTimeEffect::NotRewound
    );
    assert_eq!(scene.atom(atom_id).unwrap().position(), moved);

    scene.undo().unwrap();
    assert!(scene.can_redo());
    add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    assert!(!scene.can_redo(), "a new edit must invalidate redo history");
}

#[test]
fn delete_command_undo_redo_restores_atom_and_electronic_state() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));

    scene
        .apply_command(DomainCommand::delete_atom(
            second,
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .unwrap();
    assert_eq!(scene.atom_count(), 1);
    assert!(scene.atom(first).is_some());
    assert_eq!(scene.electronic_state().total_electron_count(), 1);
    assert_eq!(scene.electronic_state().multiplicity().get(), 2);

    scene.undo().unwrap();
    assert_eq!(scene.atom_count(), 2);
    assert_eq!(scene.atom(second).unwrap().id(), second);
    assert_eq!(scene.electronic_state().total_electron_count(), 2);
    assert_eq!(scene.electronic_state().multiplicity().get(), 1);

    scene.redo().unwrap();
    assert_eq!(scene.atom_count(), 1);
    assert!(scene.atom(second).is_none());
    assert_eq!(scene.electronic_state().total_electron_count(), 1);
}

#[test]
fn stable_atom_ids_are_not_reused_after_deletion_and_new_edit() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    assert_eq!(first.get(), 1);
    assert_eq!(second.get(), 2);

    scene
        .apply_command(DomainCommand::delete_atom(
            second,
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .unwrap();
    let third = add_atom(&mut scene, neutral_atom(1, 0, 4.0));
    assert_eq!(
        third.get(),
        3,
        "a fresh edit must not reuse deleted stable IDs"
    );
    assert!(matches!(
        AtomId::new(0),
        Err(DomainError::InvalidStableId { .. })
    ));
}

#[test]
fn delete_atoms_rejects_empty_duplicate_unknown_and_invalid_state_atomically() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let before = scene.clone();

    assert!(matches!(
        scene.apply_command(DomainCommand::delete_atoms(
            [],
            MultiplicitySelection::AutomaticLowestValid,
        )),
        Err(DomainError::EmptyAtomIdSet)
    ));
    assert_eq!(scene, before);

    assert!(matches!(
        scene.apply_command(DomainCommand::delete_atoms(
            [first, first],
            MultiplicitySelection::AutomaticLowestValid,
        )),
        Err(DomainError::DuplicateAtomId { id }) if id == first
    ));
    assert_eq!(scene, before);

    let missing = AtomId::new(999).unwrap();
    assert!(matches!(
        scene.apply_command(DomainCommand::delete_atoms(
            [first, missing, second],
            MultiplicitySelection::AutomaticLowestValid,
        )),
        Err(DomainError::AtomNotFound { id }) if id == missing
    ));
    assert_eq!(
        scene, before,
        "one unknown member must reject the whole batch without partial deletion"
    );

    let invalid_singlet_for_one_remaining_electron = Multiplicity::new(1).unwrap();
    assert!(matches!(
        scene.apply_command(DomainCommand::delete_atoms(
            [first],
            MultiplicitySelection::Manual(invalid_singlet_for_one_remaining_electron),
        )),
        Err(DomainError::MultiplicityParityMismatch { .. })
    ));
    assert_eq!(scene, before);
}

#[test]
fn delete_atoms_is_one_history_entry_and_undo_redo_restores_exact_input_state() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, position3(0.0, 0.1, 0.2), velocity(0.1, 0.0, 0.0)),
    );
    let carbon = add_atom(
        &mut scene,
        atom_with_kinematics(6, 6, 6, position3(2.0, 0.0, 0.0), velocity(0.0, 0.2, 0.0)),
    );
    let third = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, position3(4.0, -0.1, 0.0), velocity(0.0, 0.0, 0.3)),
    );
    let before_delete = kinematic_snapshot(&scene);
    let electronic_before = scene.electronic_state();
    let delete_revision = scene.structure_revision() + 1;

    let outcome = scene
        .apply_command(DomainCommand::delete_atoms(
            // Deliberately non-canonical input order: the stored edit/effect is canonical.
            [third, first],
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("unique existing atoms should delete as one batch");
    assert_eq!(outcome.revision(), delete_revision);
    assert_eq!(
        outcome.effect(),
        &CommandEffect::AtomsDeleted {
            atom_ids: vec![first, third],
        }
    );
    assert_eq!(scene.atom_count(), 1);
    assert!(scene.atom(carbon).is_some());
    assert_eq!(scene.electronic_state().total_electron_count(), 6);
    assert_eq!(scene.electronic_state().multiplicity().get(), 1);

    let undo = scene.undo().expect("the batch must have one inverse edit");
    assert_eq!(undo.direction(), UndoRedoDirection::Undo);
    assert!(undo.revision() > outcome.revision());
    assert_eq!(kinematic_snapshot(&scene), before_delete);
    assert_eq!(scene.electronic_state(), electronic_before);
    assert_eq!(scene.atom(third).unwrap().id(), third);

    let redo = scene.redo().expect("the batch inverse must be redoable");
    assert_eq!(redo.direction(), UndoRedoDirection::Redo);
    assert!(redo.revision() > undo.revision());
    assert_eq!(scene.atom_count(), 1);
    assert!(scene.atom(first).is_none());
    assert!(scene.atom(third).is_none());
    assert!(scene.atom(carbon).is_some());
    assert_eq!(scene.electronic_state().total_electron_count(), 6);
}

#[test]
fn delete_atoms_removes_incident_derived_connectivity_without_dangling_references() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 0.5));
    let retained = add_atom(&mut scene, neutral_atom(1, 0, 8.0));
    update_distance(&mut scene, 1);
    assert_eq!(scene.derived_connectivity().len(), 1);

    scene
        .apply_command(DomainCommand::delete_atoms(
            [first, second],
            MultiplicitySelection::AutomaticLowestValid,
        ))
        .expect("batch deletion should be valid");

    assert!(scene.derived_connectivity().is_empty());
    assert!(scene.atom(retained).is_some());
    scene
        .validate()
        .expect("dependent cache entries must not reference deleted atoms");
}

#[test]
fn delete_atoms_command_serde_round_trip_preserves_atom_id_set() {
    let first = AtomId::new(1).unwrap();
    let second = AtomId::new(2).unwrap();
    let command =
        DomainCommand::delete_atoms([second, first], MultiplicitySelection::AutomaticLowestValid);

    let json = serde_json::to_string(&command).expect("command should serialize");
    assert!(
        json.contains("delete_atoms"),
        "command JSON should use the snake-case variant name: {json}"
    );
    let restored: DomainCommand = serde_json::from_str(&json).expect("command should deserialize");
    assert_eq!(restored, command);
}

#[test]
fn manual_multiplicity_can_be_set_and_undone_within_spin_rules() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let triplet = Multiplicity::new(3).unwrap();

    scene
        .apply_command(DomainCommand::set_total_multiplicity(triplet))
        .unwrap();
    assert_eq!(scene.electronic_state().multiplicity(), triplet);
    scene.undo().unwrap();
    assert_eq!(scene.electronic_state().multiplicity().get(), 1);
    scene.redo().unwrap();
    assert_eq!(scene.electronic_state().multiplicity(), triplet);
}

#[test]
fn canonical_solvent_inventory_has_unique_stable_lowercase_identifiers() {
    let identifiers: Vec<_> = CanonicalSolvent::ALL
        .iter()
        .map(|solvent| solvent.identifier())
        .collect();
    assert_eq!(identifiers.len(), 25);
    let unique: BTreeSet<_> = identifiers.iter().collect();
    assert_eq!(unique.len(), identifiers.len());
    for identifier in identifiers {
        assert!(!identifier.is_empty());
        assert_eq!(identifier, identifier.to_ascii_lowercase());
        assert!(
            identifier
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        );
    }
    assert_eq!(CanonicalSolvent::Dichloromethane.identifier(), "ch2cl2");
    assert_eq!(CanonicalSolvent::Furan.identifier(), "furane");
    assert_eq!(CanonicalSolvent::WetOctanol.identifier(), "woctanol");
    assert_eq!(CanonicalSolvent::Water.identifier(), "water");
}

#[test]
fn solvation_serde_uses_explicit_closed_machine_readable_shapes() {
    let gas = SolvationEnvironment::GasPhase;
    assert_eq!(
        serde_json::to_value(gas).unwrap(),
        serde_json::json!("gas_phase")
    );

    let implicit =
        SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Water);
    let value = serde_json::to_value(implicit).unwrap();
    assert_eq!(
        value,
        serde_json::json!({"implicit": {"model": "alpb", "solvent": "water"}})
    );
    assert_eq!(
        serde_json::from_value::<SolvationEnvironment>(value).unwrap(),
        implicit
    );

    for bad in [
        serde_json::json!("implicit"),
        serde_json::json!({"implicit": {"model": "alpb", "solvent": "water", "extra": true}}),
        serde_json::json!({"implicit": {"model": "ALPB", "solvent": "water"}}),
        serde_json::json!({"implicit": {"model": "alpb", "solvent": "h2o"}}),
        serde_json::json!({"implicit": {"model": "alpb", "solvent": "user supplied"}}),
    ] {
        assert!(
            serde_json::from_value::<SolvationEnvironment>(bad.clone()).is_err(),
            "non-canonical shape must be rejected: {bad}"
        );
    }
}

#[test]
fn solvation_command_is_atomic_undoable_and_restores_exact_prior_state() {
    let mut scene = ChemicalScene::new();
    assert_eq!(
        scene.solvation_environment(),
        SolvationEnvironment::GasPhase
    );
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    update_distance(&mut scene, 1);
    let analyzed_revision = scene.structure_revision();
    let before = scene.clone();
    let implicit = SolvationEnvironment::implicit(
        ImplicitSolvationModel::Gbsa,
        CanonicalSolvent::Dimethylsulfoxide,
    );

    let outcome = scene
        .apply_command(DomainCommand::set_solvation_environment(implicit))
        .expect("typed solvation command is valid independent of backend support");
    assert_eq!(outcome.revision(), analyzed_revision + 1);
    assert_eq!(
        outcome.effect(),
        &CommandEffect::SolvationEnvironmentSet {
            environment: implicit,
        }
    );
    assert_eq!(scene.solvation_environment(), implicit);
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Stale {
            analyzed_revision: cached,
            current_revision,
            ..
        } if cached == analyzed_revision && current_revision == outcome.revision()
    ));

    let undo = scene.undo().expect("solvation edit should be undoable");
    assert_eq!(undo.direction(), UndoRedoDirection::Undo);
    assert_eq!(
        scene.solvation_environment(),
        SolvationEnvironment::GasPhase
    );
    assert_eq!(
        scene.atoms().copied().collect::<Vec<_>>(),
        before.atoms().copied().collect::<Vec<_>>()
    );
    assert_eq!(scene.electronic_state(), before.electronic_state());

    scene.redo().expect("solvation undo should be redoable");
    assert_eq!(scene.solvation_environment(), implicit);
    assert!(scene.atom(first).is_some());
    assert!(scene.atom(second).is_some());
}

#[test]
fn solvation_command_round_trips_through_command_serde() {
    let environment = SolvationEnvironment::implicit(
        ImplicitSolvationModel::Alpb,
        CanonicalSolvent::Tetrahydrofuran,
    );
    let command = DomainCommand::set_solvation_environment(environment);
    let json = serde_json::to_string(&command).unwrap();
    assert!(json.contains("set_solvation_environment"), "{json}");
    let restored: DomainCommand = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, command);
}

#[test]
fn from_parts_and_scene_serde_preserve_solvation_environment() {
    let atom = AtomRecord::new(AtomId::new(1).unwrap(), neutral_atom(1, 0, 0.0));
    let solvation =
        SolvationEnvironment::implicit(ImplicitSolvationModel::Alpb, CanonicalSolvent::Ethanol);
    let scene = ChemicalScene::from_parts(
        vec![atom],
        ElectronicState::automatic_lowest_valid(1),
        solvation,
        DerivedConnectivity::default(),
        2,
        1,
        0,
    )
    .expect("valid typed parts should construct");
    assert_eq!(scene.solvation_environment(), solvation);

    let json = serde_json::to_string(&scene).unwrap();
    assert!(json.contains("\"solvation_environment\""), "{json}");
    assert!(
        !json.contains("\"furane\""),
        "wrong solvent must not appear: {json}"
    );
    let restored: ChemicalScene = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.solvation_environment(), solvation);
    assert_eq!(restored, scene);
}

#[test]
fn total_charge_uses_nuclei_and_simulation_level_electron_count() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, atom(1, 0, 0, 0.0)); // proton input, +1
    add_atom(&mut scene, neutral_atom(1, 0, 2.0)); // neutral input

    assert_eq!(scene.electronic_state().total_electron_count(), 1);
    assert_eq!(scene.total_charge_e(), 1);
    assert_eq!(scene.total_input_charge_e(), 1);
}

#[test]
fn distance_connectivity_uses_binding_hysteresis_and_stable_bond_ids() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));

    let report = update_distance(&mut scene, 1);
    assert_eq!(report.update().bond_count(), 1);
    assert_eq!(
        scene.derived_connectivity().last_thresholds(),
        Some(BondAnalysisThresholds::default())
    );
    let first_bond = scene.derived_connectivity().bonds().next().unwrap().id();
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Current {
            generation: CalculationGeneration(1),
            mode: BondAnalysisMode::DistanceFallback
        }
    ));

    // Fixture radius sum = 2 Å: formation <= 2.4 Å, removal > 2.6 Å.
    scene
        .apply_command(DomainCommand::move_atom(second, position(2.5)))
        .unwrap();
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Stale { .. }
    ));
    let report = update_distance(&mut scene, 2);
    assert_eq!(report.update().bond_count(), 1);
    assert_eq!(
        scene.derived_connectivity().bonds().next().unwrap().id(),
        first_bond,
        "a continuously retained endpoint pair keeps its stable ID"
    );

    scene
        .apply_command(DomainCommand::move_atom(second, position(2.7)))
        .unwrap();
    let report = update_distance(&mut scene, 3);
    assert_eq!(report.update().bond_count(), 0);

    scene
        .apply_command(DomainCommand::move_atom(second, position(2.5)))
        .unwrap();
    let report = update_distance(&mut scene, 4);
    assert_eq!(
        report.update().bond_count(),
        0,
        "prior absence is preserved between thresholds"
    );

    scene
        .apply_command(DomainCommand::move_atom(second, position(2.3)))
        .unwrap();
    let report = update_distance(&mut scene, 5);
    assert_eq!(report.update().bond_count(), 1);
    let new_bond = scene.derived_connectivity().bonds().next().unwrap().id();
    assert_ne!(
        new_bond, first_bond,
        "reformation after removal is a new derived entity"
    );

    let endpoints = scene
        .derived_connectivity()
        .bonds()
        .next()
        .unwrap()
        .endpoints();
    assert_eq!(endpoints, BondEndpoints::new(first, second).unwrap());
    assert!((scene.bond_length(new_bond).unwrap().value() - 2.3).abs() < 1e-12);
}

#[test]
fn quantum_hysteresis_bookkeeping_does_not_fabricate_orders() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let endpoints = BondEndpoints::new(first, second).unwrap();

    let report = update_quantum(&mut scene, endpoints, 0.20, 1);
    assert_eq!(report.update().bond_count(), 0);
    let report = update_quantum(&mut scene, endpoints, 0.29, 2);
    assert_eq!(report.update().bond_count(), 0);

    let report = update_quantum(&mut scene, endpoints, 0.30, 3);
    assert_eq!(report.formed_count(), 1);
    assert_eq!(report.update().bond_count(), 1);
    let bond = scene.derived_connectivity().bonds().next().unwrap();
    assert_eq!(bond.mode(), BondAnalysisMode::Quantum);
    assert_eq!(bond.order().unwrap().value(), 0.30);
    assert_eq!(bond.confidence(), AnalysisConfidence::Unknown);
    assert_eq!(bond.generation(), CalculationGeneration(3));

    let report = update_quantum(&mut scene, endpoints, 0.27, 4);
    assert_eq!(report.retained_count(), 1);
    assert_eq!(report.update().bond_count(), 1);
    let report = update_quantum(&mut scene, endpoints, 0.24, 5);
    assert_eq!(report.removed_observed_count(), 1);
    assert_eq!(report.update().bond_count(), 0);
}

fn update_quantum_many(
    scene: &mut ChemicalScene,
    observations: &[(BondEndpoints, f64)],
    generation: u64,
) -> QuantumConnectivityReport {
    let observations: Vec<QuantumBondOrderObservation> = observations
        .iter()
        .map(|(endpoints, order)| QuantumBondOrderObservation {
            endpoints: *endpoints,
            order: BondOrder::new(*order).expect("test order should be valid"),
            confidence: AnalysisConfidence::Unknown,
        })
        .collect();
    scene
        .update_quantum_connectivity(
            observations,
            CalculationGeneration(generation),
            &BondAnalysisThresholds::default(),
            quantum_provenance(),
        )
        .expect("quantum observation update should succeed")
}

#[test]
fn quantum_sparse_omission_is_unobserved_removal_not_observed_removal() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let third = add_atom(&mut scene, neutral_atom(1, 0, 4.0));
    let first_second = BondEndpoints::new(first, second).unwrap();
    let second_third = BondEndpoints::new(second, third).unwrap();

    let report = update_quantum_many(&mut scene, &[(first_second, 0.5), (second_third, 0.5)], 1);
    assert_eq!(report.formed_count(), 2);
    assert_eq!(report.update().bond_count(), 2);
    let first_second_bond = scene
        .derived_connectivity()
        .find_by_endpoints(first_second)
        .expect("first-second bond should be cached")
        .id();

    // Sparse evidence: the second update reports only second-third and omits
    // first-second entirely. The omitted pair must be dropped, but it was
    // never measured below the removal threshold, so it is an unobserved
    // removal and not an observed one.
    let report = update_quantum_many(&mut scene, &[(second_third, 0.5)], 2);
    assert_eq!(report.update().bond_count(), 1);
    assert_eq!(report.retained_count(), 1);
    assert_eq!(report.formed_count(), 0);
    assert_eq!(
        report.removed_observed_count(),
        0,
        "an omitted pair is not evidence of a below-threshold order"
    );
    assert_eq!(
        report.removed_unobserved_count(),
        1,
        "the omitted previously present pair is dropped as an unobserved removal"
    );
    assert_eq!(report.update().removed_bond_count(), 1);
    assert_eq!(
        report.update().removed_bond_count(),
        report.removed_observed_count() + report.removed_unobserved_count(),
        "quantum-to-quantum cache removals partition into observed and unobserved"
    );
    assert!(
        scene
            .derived_connectivity()
            .find_by_endpoints(first_second)
            .is_none(),
        "omitted pairs do not survive cache replacement"
    );
    assert!(
        scene
            .derived_connectivity()
            .bond(first_second_bond)
            .is_none(),
        "the dropped bond ID leaves the cache with its endpoint pair"
    );
    assert_eq!(
        scene
            .derived_connectivity()
            .find_by_endpoints(second_third)
            .expect("second-third bond should survive")
            .endpoints(),
        second_third
    );
}

#[test]
fn quantum_sparse_update_partitions_observed_and_unobserved_removals() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let third = add_atom(&mut scene, neutral_atom(1, 0, 4.0));
    let first_second = BondEndpoints::new(first, second).unwrap();
    let second_third = BondEndpoints::new(second, third).unwrap();

    update_quantum_many(&mut scene, &[(first_second, 0.5), (second_third, 0.5)], 1);

    // first-second is explicitly observed below the 0.25 removal threshold
    // while second-third is omitted: one removal of each kind in one update.
    let report = update_quantum_many(&mut scene, &[(first_second, 0.24)], 2);
    assert_eq!(report.update().bond_count(), 0);
    assert_eq!(report.removed_observed_count(), 1);
    assert_eq!(report.removed_unobserved_count(), 1);
    assert_eq!(report.update().removed_bond_count(), 2);
    assert_eq!(
        report.update().removed_bond_count(),
        report.removed_observed_count() + report.removed_unobserved_count()
    );

    // Empty evidence is the extreme sparse case: every previously present
    // pair is dropped without any measurement.
    update_quantum_many(&mut scene, &[(first_second, 0.5), (second_third, 0.5)], 3);
    assert_eq!(scene.derived_connectivity().len(), 2);
    let report = update_quantum_many(&mut scene, &[], 4);
    assert_eq!(report.update().bond_count(), 0);
    assert_eq!(report.removed_observed_count(), 0);
    assert_eq!(report.removed_unobserved_count(), 2);
    assert_eq!(report.update().removed_bond_count(), 2);
}

#[test]
fn quantum_mode_switch_prior_pairs_are_not_unobserved_removals() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let distance_report = update_distance(&mut scene, 1);
    assert_eq!(distance_report.update().bond_count(), 1);

    // Hysteresis prior presence is mode-specific: the distance-mode cache
    // pair is not a quantum prior, so its disappearance is neither an
    // observed nor an unobserved quantum removal. It appears only in the
    // mode-agnostic cache bookkeeping of ConnectivityUpdate.
    let report = update_quantum_many(&mut scene, &[], 2);
    assert_eq!(report.removed_observed_count(), 0);
    assert_eq!(report.removed_unobserved_count(), 0);
    assert_eq!(report.formed_count(), 0);
    assert_eq!(report.update().bond_count(), 0);
    assert_eq!(
        report.update().removed_bond_count(),
        1,
        "the dropped distance-mode pair remains visible in cache-level counts"
    );
}

#[test]
fn quantum_hysteresis_honors_prior_presence_from_stale_cache() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let endpoints = BondEndpoints::new(first, second).unwrap();

    let report = update_quantum(&mut scene, endpoints, 0.5, 1);
    assert_eq!(report.formed_count(), 1);

    // Moving an atom advances the authoritative structure revision, so the
    // quantum cache is stale before the next analysis.
    scene
        .apply_command(DomainCommand::move_atom(second, position(2.1)))
        .unwrap();
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Stale {
            mode: BondAnalysisMode::Quantum,
            ..
        }
    ));

    // 0.27 lies between removal (0.25) and formation (0.30): it cannot form a
    // bond, but prior presence is still read from the stale cache contents,
    // so the pair is retained rather than dropped.
    let report = update_quantum(&mut scene, endpoints, 0.27, 2);
    assert_eq!(report.retained_count(), 1);
    assert_eq!(report.formed_count(), 0);
    assert_eq!(report.update().bond_count(), 1);
    assert!(
        scene
            .derived_connectivity()
            .find_by_endpoints(endpoints)
            .is_some(),
        "stale-cache prior presence is honored across generations and revisions"
    );
}

#[test]
fn quantum_connectivity_one_atom_scene_is_vacuous() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));

    // A single atom has no endpoint pairs, so the only honest evidence is
    // empty and every counter is vacuously zero. The update still commits the
    // analysis mode and generation rather than fabricating connectivity.
    let report = update_quantum_many(&mut scene, &[], 1);
    assert_eq!(report.update().bond_count(), 0);
    assert_eq!(report.update().retained_bond_count(), 0);
    assert_eq!(report.update().new_bond_count(), 0);
    assert_eq!(report.update().removed_bond_count(), 0);
    assert_eq!(report.formed_count(), 0);
    assert_eq!(report.retained_count(), 0);
    assert_eq!(report.removed_observed_count(), 0);
    assert_eq!(report.removed_unobserved_count(), 0);
    assert!(scene.derived_connectivity().is_empty());
    assert_eq!(
        scene.derived_connectivity().last_mode(),
        Some(BondAnalysisMode::Quantum)
    );
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Current {
            generation: CalculationGeneration(1),
            mode: BondAnalysisMode::Quantum
        }
    ));
    assert_eq!(scene.connected_components().len(), 1);
}

#[test]
fn threshold_ordering_and_boundary_semantics_are_enforced() {
    let order_025 = BondOrder::new(0.25).unwrap();
    let order_03 = BondOrder::new(0.30).unwrap();
    let ratio_120 = UnitlessRatio::new(1.2).unwrap();
    let ratio_130 = UnitlessRatio::new(1.3).unwrap();

    assert!(matches!(
        BondAnalysisThresholds::new(order_025, order_03, ratio_120, ratio_130),
        Err(DomainError::InvalidQuantumThresholds)
    ));
    assert!(matches!(
        BondAnalysisThresholds::new(order_03, order_025, ratio_130, ratio_120),
        Err(DomainError::InvalidDistanceThresholds)
    ));

    let thresholds = BondAnalysisThresholds::default();
    assert!(quantum_pair_is_bonded(
        false,
        BondOrder::new(0.30).unwrap(),
        &thresholds
    ));
    assert!(!quantum_pair_is_bonded(
        false,
        BondOrder::new(0.299).unwrap(),
        &thresholds
    ));
    assert!(quantum_pair_is_bonded(
        true,
        BondOrder::new(0.25).unwrap(),
        &thresholds
    ));
    assert!(!quantum_pair_is_bonded(
        true,
        BondOrder::new(0.249).unwrap(),
        &thresholds
    ));

    let radius = Angstrom::new(1.0).unwrap();
    assert!(
        distance_pair_is_bonded(
            false,
            Angstrom::new(2.4).unwrap(),
            radius,
            radius,
            &thresholds,
        )
        .unwrap()
    );
    assert!(
        distance_pair_is_bonded(
            true,
            Angstrom::new(2.6).unwrap(),
            radius,
            radius,
            &thresholds,
        )
        .unwrap()
    );
    assert!(
        !distance_pair_is_bonded(
            true,
            Angstrom::new(2.600001).unwrap(),
            radius,
            radius,
            &thresholds,
        )
        .unwrap()
    );
}

#[test]
fn analysis_provenance_requires_auditable_nonempty_fields() {
    assert!(matches!(
        AnalysisProvenance::quantum_backend("", "1", "method"),
        Err(DomainError::EmptyProvenanceField { field: "backend" })
    ));
    assert!(matches!(
        AnalysisProvenance::quantum_backend("backend", " ", "method"),
        Err(DomainError::EmptyProvenanceField { field: "version" })
    ));
    assert!(matches!(
        AnalysisProvenance::distance_thresholds(""),
        Err(DomainError::EmptyProvenanceField {
            field: "radii_source"
        })
    ));
}

#[test]
fn missing_or_invalid_radii_are_explicit_and_update_is_atomic() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    add_atom(&mut scene, neutral_atom(2, 2, 1.5));
    add_atom(&mut scene, neutral_atom(3, 4, 3.0));

    let report = update_distance(&mut scene, 1);
    assert_eq!(report.update().bond_count(), 0);
    assert_eq!(report.missing_radii().len(), 2);
    assert_eq!(report.missing_radii()[0].atomic_number(), 2);
    assert_eq!(report.missing_radii()[1].atomic_number(), 3);

    let before = scene.derived_connectivity().clone();
    let result = scene.update_distance_connectivity(
        &InvalidRadiusData,
        CalculationGeneration(2),
        &BondAnalysisThresholds::default(),
        distance_provenance(),
    );
    assert!(matches!(
        result,
        Err(DomainError::InvalidLookupValue {
            field: "covalent radius"
        })
    ));
    assert_eq!(scene.derived_connectivity(), &before);
}

#[test]
fn invalid_distance_observation_shape_is_rejected_without_replacing_cache() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let endpoints = BondEndpoints::new(first, second).unwrap();
    let before = scene.derived_connectivity().clone();

    let result = scene.replace_derived_connectivity(
        BondAnalysisMode::DistanceFallback,
        CalculationGeneration(1),
        &BondAnalysisThresholds::default(),
        distance_provenance(),
        [BondObservation {
            endpoints,
            order: Some(BondOrder::new(1.0).unwrap()),
            confidence: AnalysisConfidence::Unknown,
        }],
    );
    assert!(matches!(
        result,
        Err(DomainError::InvalidDerivedBond { .. })
    ));
    assert_eq!(scene.derived_connectivity(), &before);
}

#[test]
fn connected_components_formulas_masses_and_charges_are_derived() {
    let mut scene = ChemicalScene::new();
    let h1 = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let o = add_atom(&mut scene, neutral_atom(8, 8, 1.5));
    let h2 = add_atom(&mut scene, neutral_atom(1, 0, 3.0));
    let carbon = add_atom(&mut scene, neutral_atom(6, 6, 20.0));
    update_distance(&mut scene, 1);

    let components = scene.connected_components();
    assert_eq!(components.len(), 2);
    let water_component = components
        .iter()
        .find(|component| component.len() == 3)
        .expect("water component should exist");
    assert_eq!(water_component, &vec![h1, o, h2]);
    assert!(
        components
            .iter()
            .any(|component| component == &vec![carbon])
    );

    assert_eq!(scene.molecular_formula(&TestData).unwrap(), "CH2O");
    assert_eq!(scene.total_charge_e(), 0);

    let inventory = scene.mass_inventory(&TestData).unwrap();
    assert!(inventory.is_complete());
    // Artificial fixture: H=10, O(neutron 8)=88, C(neutron 6)=66.
    assert_eq!(
        inventory.total_mass_u().unwrap().value(),
        10.0 + 88.0 + 10.0 + 66.0
    );

    let summaries = scene.molecule_summaries(&TestData, &TestData).unwrap();
    assert_eq!(summaries.len(), 2);
    let water = summaries
        .iter()
        .find(|summary| summary.atom_ids().len() == 3)
        .unwrap();
    assert_eq!(water.molecular_formula(), "H2O");
    assert_eq!(water.input_charge_e(), 0);
    assert_eq!(water.bond_ids().len(), 2);
    assert_eq!(
        water.mass_inventory().total_mass_u().unwrap().value(),
        108.0
    );
    assert!(matches!(
        water.connectivity_status(),
        ConnectivityStatus::Current {
            generation: CalculationGeneration(1),
            mode: BondAnalysisMode::DistanceFallback
        }
    ));

    let carbon_summary = summaries
        .iter()
        .find(|summary| summary.atom_ids().len() == 1)
        .unwrap();
    assert_eq!(carbon_summary.molecular_formula(), "C");
    assert_eq!(carbon_summary.bond_ids().len(), 0);
}

#[test]
fn missing_and_invalid_isotope_masses_are_not_fabricated() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    add_atom(&mut scene, neutral_atom(2, 2, 5.0));
    add_atom(&mut scene, neutral_atom(2, 2, 9.0));

    let inventory = scene.mass_inventory(&TestData).unwrap();
    assert!(!inventory.is_complete());
    assert_eq!(inventory.total_mass_u(), None);
    assert_eq!(inventory.missing_species().len(), 1);
    assert_eq!(inventory.missing_species()[0].species().z(), 2);
    assert_eq!(inventory.missing_species()[0].atom_count(), 2);
    assert_eq!(inventory.known_mass_u().value(), 10.0);

    let invalid = mass_inventory_for_species([species(1, 0)], &InvalidMassData).unwrap();
    assert_eq!(invalid.total_mass_u(), None);
    assert_eq!(invalid.invalid_species().len(), 1);
    assert_eq!(invalid.invalid_species()[0].atom_count(), 1);
}

#[test]
fn missing_element_symbols_prevent_formula_generation() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(2, 2, 0.0));
    assert!(matches!(
        scene.molecular_formula(&TestData),
        Err(DomainError::MissingElementSymbols { ref atomic_numbers })
            if atomic_numbers == &vec![2]
    ));
}

#[test]
fn empty_scene_has_empty_components_and_complete_zero_mass_inventory() {
    let scene = ChemicalScene::new();
    assert!(scene.connected_components().is_empty());
    assert_eq!(scene.molecular_formula(&TestData).unwrap(), "");
    let inventory = scene.mass_inventory(&TestData).unwrap();
    assert!(inventory.is_complete());
    assert_eq!(inventory.total_mass_u().unwrap().value(), 0.0);
}

#[test]
fn manual_intervention_geometry_uses_midpoint_axis_and_binding_distances() {
    let first = position(0.0);
    let second = position(4.0);
    let radius = Angstrom::new(1.0).unwrap();

    let (formed_first, formed_second) =
        manual_bond_formation_positions(first, second, radius, radius).unwrap();
    assert_eq!(formed_first, position(1.0));
    assert_eq!(formed_second, position(3.0));
    assert_eq!(formed_first.midpoint(formed_second).unwrap(), position(2.0));

    let (cleaved_first, cleaved_second) =
        manual_bond_cleavage_positions(first, position(1.0), radius, radius).unwrap();
    assert_eq!(cleaved_first, position(-1.5));
    assert_eq!(cleaved_second, position(2.5));
    assert_eq!(
        cleaved_first.midpoint(cleaved_second).unwrap(),
        position(0.5)
    );

    let coincident = position(2.0);
    let (left, right) =
        manual_bond_formation_positions(coincident, coincident, radius, radius).unwrap();
    assert_eq!(left, position(1.0));
    assert_eq!(right, position(3.0));

    assert!(matches!(
        manual_bond_formation_positions(first, second, Angstrom::new(0.0).unwrap(), radius),
        Err(DomainError::NonPositive {
            field: "covalent radius"
        })
    ));
}

#[test]
fn manual_bond_formation_geometry_executes_lookup_plan_and_preserves_nonposition_state() {
    let mut scene = ChemicalScene::new();
    let first_initial = position3(1.0, 2.0, 3.0);
    let second_initial = position3(4.0, 6.0, 3.0);
    let first_velocity = velocity(0.1, -0.2, 0.3);
    let second_velocity = velocity(-0.4, 0.5, -0.6);
    let first = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, first_initial, first_velocity),
    );
    let second = add_atom(
        &mut scene,
        atom_with_kinematics(8, 8, 8, second_initial, second_velocity),
    );

    let atoms_before: Vec<AtomRecord> = scene.atoms().copied().collect();
    let electronic_before = scene.electronic_state();
    let total_charge_before = scene.total_charge_e();
    let total_input_charge_before = scene.total_input_charge_e();
    let connectivity_before = scene.derived_connectivity().clone();
    let next_atom_id_before = scene.next_atom_id();
    let next_bond_id_before = scene.next_bond_id();
    let atom_count_before = scene.atom_count();
    let revision_before = scene.structure_revision();
    let undo_len_before = scene.undo_len();

    let planned = scene
        .plan_manual_bond_formation_geometry(first, second, &TestData)
        .expect("valid endpoints and fixture radii should plan geometry");
    let (planned_first, planned_second) = match planned {
        DomainCommand::ManualBondFormation {
            first_atom_id,
            second_atom_id,
            first_new_position,
            second_new_position,
        } => {
            assert_eq!(first_atom_id, first);
            assert_eq!(second_atom_id, second);
            (first_new_position, second_new_position)
        }
        other => panic!("unexpected formation geometry command: {other:?}"),
    };

    // The initial axis is (3, 4, 0) / 5 and the fixture radius sum is 2 Å.
    assert_position_close(planned_first, position3(1.9, 3.2, 3.0), 1.0e-12);
    assert_position_close(planned_second, position3(3.1, 4.8, 3.0), 1.0e-12);
    let separation = planned_first
        .distance_to(planned_second)
        .expect("planned positions should have finite separation")
        .value();
    assert!(
        (separation - 2.0).abs() <= 1.0e-12,
        "separation {separation} should equal the radius sum within tight tolerance"
    );
    assert_position_close(
        planned_first
            .midpoint(planned_second)
            .expect("planned midpoint should be finite"),
        first_initial
            .midpoint(second_initial)
            .expect("initial midpoint should be finite"),
        1.0e-12,
    );

    let outcome = scene
        .execute_manual_bond_formation_geometry(first, second, &TestData)
        .expect("valid formation geometry should execute");
    assert_eq!(outcome.revision(), revision_before + 1);
    assert!(matches!(
        outcome.effect(),
        CommandEffect::ManualBondFormationGeometryApplied {
            first_atom_id,
            second_atom_id,
        } if *first_atom_id == first && *second_atom_id == second
    ));
    assert_eq!(scene.atom(first).unwrap().position(), planned_first);
    assert_eq!(scene.atom(second).unwrap().position(), planned_second);
    assert_eq!(scene.undo_len(), undo_len_before + 1);
    assert_eq!(scene.redo_len(), 0);

    for before in atoms_before {
        let after = scene
            .atom(before.id())
            .expect("formation geometry must not add or remove atoms");
        assert_eq!(after.velocity(), before.velocity());
        assert_eq!(after.input_electron_count(), before.input_electron_count());
        assert_eq!(after.input_multiplicity(), before.input_multiplicity());
        assert_eq!(after.species(), before.species());
    }
    assert_eq!(scene.electronic_state(), electronic_before);
    assert_eq!(scene.total_charge_e(), total_charge_before);
    assert_eq!(scene.total_input_charge_e(), total_input_charge_before);
    assert_eq!(scene.atom_count(), atom_count_before);
    assert_eq!(scene.next_atom_id(), next_atom_id_before);
    assert_eq!(scene.next_bond_id(), next_bond_id_before);
    assert_eq!(scene.derived_connectivity(), &connectivity_before);
    assert_eq!(
        scene.derived_connectivity().bonds().count(),
        0,
        "geometry execution must not insert or claim a derived bond"
    );
}

#[test]
fn manual_bond_formation_coincident_endpoints_use_world_x_and_preserve_midpoint() {
    let mut scene = ChemicalScene::new();
    let shared = position3(2.0, -1.0, 0.5);
    let first = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, shared, Velocity::zero()),
    );
    let second = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, shared, Velocity::zero()),
    );

    scene
        .execute_manual_bond_formation_geometry(first, second, &TestData)
        .expect("coincident distinct endpoints should plan along world X");

    let first_after = scene.atom(first).unwrap().position();
    let second_after = scene.atom(second).unwrap().position();
    assert_position_close(first_after, position3(1.0, -1.0, 0.5), 1.0e-12);
    assert_position_close(second_after, position3(3.0, -1.0, 0.5), 1.0e-12);
    assert_position_close(first_after.midpoint(second_after).unwrap(), shared, 1.0e-12);
    let separation = first_after.distance_to(second_after).unwrap().value();
    assert!((separation - 2.0).abs() <= 1.0e-12);
}

#[test]
fn manual_bond_formation_rejects_indistinct_and_missing_endpoints_atomically() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 3.0));
    let missing = AtomId::new(999).unwrap();
    let before = scene.clone();

    assert!(matches!(
        scene.execute_manual_bond_formation_geometry(first, first, &TestData),
        Err(DomainError::IndistinctBondEndpoints)
    ));
    assert_eq!(scene, before);
    assert_eq!(
        scene.manual_bond_formation_geometry_availability(first, first, &TestData),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::IndistinctEndpoints,
        }
    );

    for (first_endpoint, second_endpoint, missing_id) in
        [(first, missing, missing), (missing, second, missing)]
    {
        assert!(matches!(
            scene.execute_manual_bond_formation_geometry(first_endpoint, second_endpoint, &TestData),
            Err(DomainError::AtomNotFound { id }) if id == missing_id
        ));
        assert_eq!(scene, before);
        assert_eq!(
            scene.manual_bond_formation_geometry_availability(
                first_endpoint,
                second_endpoint,
                &TestData,
            ),
            InterventionAvailability::Disabled {
                reason: InterventionDisabledReason::AtomNotFound(missing_id),
            }
        );
    }

    let direct_command =
        DomainCommand::manual_bond_formation(first, first, position(0.0), position(2.0));
    assert!(matches!(
        scene.apply_command(direct_command),
        Err(DomainError::IndistinctBondEndpoints)
    ));
    assert_eq!(scene, before);

    let direct_missing =
        DomainCommand::manual_bond_formation(first, missing, position(0.0), position(2.0));
    assert!(matches!(
        scene.apply_command(direct_missing),
        Err(DomainError::AtomNotFound { id }) if id == missing
    ));
    assert_eq!(scene, before);
}

#[test]
fn manual_bond_formation_radius_data_errors_are_explicit_and_atomic() {
    let mut scene = ChemicalScene::new();
    let hydrogen = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let helium = add_atom(&mut scene, neutral_atom(2, 2, 3.0));
    let before = scene.clone();

    assert!(matches!(
        scene.execute_manual_bond_formation_geometry(hydrogen, helium, &TestData),
        Err(DomainError::MissingCovalentRadius {
            atom_id,
            atomic_number: 2,
        }) if atom_id == helium
    ));
    assert_eq!(scene, before);
    assert_eq!(
        scene.manual_bond_formation_geometry_availability(hydrogen, helium, &TestData),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::MissingCovalentRadius {
                atom_id: helium,
                atomic_number: 2,
            },
        }
    );

    let nan_radius = InvalidRadiusData;
    let infinite_radius = InfiniteRadiusData;
    for lookup in [
        &nan_radius as &dyn CovalentRadiusLookup,
        &infinite_radius as &dyn CovalentRadiusLookup,
    ] {
        assert!(matches!(
            scene.execute_manual_bond_formation_geometry(hydrogen, helium, lookup),
            Err(DomainError::NonFiniteCovalentRadius {
                atom_id,
                atomic_number: 1,
            }) if atom_id == hydrogen
        ));
        assert_eq!(scene, before);
        assert_eq!(
            scene.manual_bond_formation_geometry_availability(hydrogen, helium, lookup),
            InterventionAvailability::Disabled {
                reason: InterventionDisabledReason::NonFiniteCovalentRadius {
                    atom_id: hydrogen,
                    atomic_number: 1,
                },
            }
        );
    }

    assert!(matches!(
        scene.execute_manual_bond_formation_geometry(hydrogen, helium, &NonPositiveRadiusData),
        Err(DomainError::NonPositiveCovalentRadius {
            atom_id,
            atomic_number: 1,
        }) if atom_id == hydrogen
    ));
    assert_eq!(scene, before);
    assert_eq!(
        scene.manual_bond_formation_geometry_availability(hydrogen, helium, &NonPositiveRadiusData),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::NonPositiveCovalentRadius {
                atom_id: hydrogen,
                atomic_number: 1,
            },
        }
    );
}

#[test]
fn manual_bond_formation_geometry_availability_is_plannable_but_not_end_to_end() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 3.0));

    assert_eq!(
        scene.manual_bond_formation_geometry_availability(first, second, &TestData),
        InterventionAvailability::GeometryPlannable
    );
    assert_eq!(
        scene.manual_intervention_availability(ManualBondIntervention::FormBond { first, second }),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::NoElectronicStructureBackend,
        },
        "geometry planning must not be reinterpreted as backend-dependent operational availability"
    );
}

#[test]
fn manual_bond_formation_makes_connectivity_stale_without_rewriting_or_claiming_it() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.2));
    update_distance(&mut scene, 1);
    assert_eq!(scene.derived_connectivity().bonds().count(), 1);
    let connectivity_before = scene.derived_connectivity().clone();
    let analyzed_revision = scene.structure_revision();
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Current { .. }
    ));

    scene
        .execute_manual_bond_formation_geometry(first, second, &TestData)
        .expect("formation geometry should execute");

    assert_eq!(scene.derived_connectivity(), &connectivity_before);
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Stale {
            analyzed_revision: cached_revision,
            current_revision,
            ..
        } if cached_revision == analyzed_revision && current_revision == scene.structure_revision()
    ));
}

#[test]
fn manual_bond_formation_undo_redo_restores_and_reapplies_both_positions_as_one_entry() {
    let mut scene = ChemicalScene::new();
    let first_initial = position3(0.25, -0.5, 2.0);
    let second_initial = position3(3.75, 3.5, 2.0);
    let first = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, first_initial, Velocity::zero()),
    );
    let second = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, second_initial, Velocity::zero()),
    );
    let undo_len_before = scene.undo_len();

    scene
        .execute_manual_bond_formation_geometry(first, second, &TestData)
        .expect("formation geometry should execute");
    assert_eq!(
        scene.undo_len(),
        undo_len_before + 1,
        "the two-atom reposition must be one history entry"
    );
    assert_eq!(scene.redo_len(), 0);
    let first_formed = scene.atom(first).unwrap().position();
    let second_formed = scene.atom(second).unwrap().position();
    assert_ne!(first_formed, first_initial);
    assert_ne!(second_formed, second_initial);

    let undo = scene.undo().expect("formation geometry should be undoable");
    assert_eq!(undo.direction(), UndoRedoDirection::Undo);
    assert!(matches!(
        undo.command(),
        DomainCommand::ManualBondFormation { .. }
    ));
    assert!(matches!(
        undo.effect(),
        CommandEffect::ManualBondFormationGeometryApplied { .. }
    ));
    assert_eq!(
        scene.atom(first).unwrap().position(),
        first_initial,
        "one undo must restore the first exact prior position"
    );
    assert_eq!(
        scene.atom(second).unwrap().position(),
        second_initial,
        "the same undo must restore the second exact prior position"
    );
    assert!(scene.can_redo());

    let redo = scene.redo().expect("formation geometry should be redoable");
    assert_eq!(redo.direction(), UndoRedoDirection::Redo);
    assert_eq!(scene.atom(first).unwrap().position(), first_formed);
    assert_eq!(scene.atom(second).unwrap().position(), second_formed);
}

#[test]
fn manual_bond_formation_overflow_is_rejected_without_partial_mutation() {
    let mut scene = ChemicalScene::new();
    let far = position3(f64::MAX, 0.0, 0.0);
    let first = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, far, Velocity::zero()),
    );
    let second = add_atom(
        &mut scene,
        atom_with_kinematics(1, 0, 1, far, Velocity::zero()),
    );
    let before = scene.clone();

    assert!(matches!(
        scene.execute_manual_bond_formation_geometry(first, second, &LargeRadiusData),
        Err(DomainError::NonFiniteCalculation { .. })
    ));
    assert_eq!(scene, before);
    assert_eq!(scene.atom(first).unwrap().position(), far);
    assert_eq!(scene.atom(second).unwrap().position(), far);
    assert_eq!(
        scene.manual_bond_formation_geometry_availability(first, second, &LargeRadiusData),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::GeometryCalculationFailed,
        }
    );
}

#[test]
fn manual_bond_formation_command_serde_round_trip_preserves_precomputed_positions() {
    let first = AtomId::new(1).unwrap();
    let second = AtomId::new(2).unwrap();
    let first_new_position = position3(1.25, -2.5, 3.75);
    let second_new_position = position3(4.25, 1.5, -0.25);
    let command = DomainCommand::manual_bond_formation(
        first,
        second,
        first_new_position,
        second_new_position,
    );

    let json = serde_json::to_string(&command).expect("command should serialize");
    assert!(
        json.contains("manual_bond_formation"),
        "command JSON should use the snake-case variant name: {json}"
    );
    let restored: DomainCommand = serde_json::from_str(&json).expect("command should deserialize");
    assert_eq!(restored, command);

    // JSON cannot spell NaN/infinity, and out-of-range finite literals must not
    // be coerced to infinite position components. `Position`/`Angstrom` also
    // reject non-finite values at their typed deserialization boundary.
    let nonfinite_position_json = json.replacen("\"x\":1.25", "\"x\":1e999", 1);
    assert_ne!(
        nonfinite_position_json, json,
        "test fixture should replace the first x coordinate"
    );
    assert!(
        serde_json::from_str::<DomainCommand>(&nonfinite_position_json).is_err(),
        "non-representable/non-finite command positions must be rejected"
    );
}

#[test]
fn manual_interventions_are_disabled_instead_of_fake_backend_operations() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    update_distance(&mut scene, 1);
    let bond = scene.derived_connectivity().bonds().next().unwrap().id();

    assert_eq!(
        scene.manual_intervention_availability(ManualBondIntervention::FormBond { first, second }),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::NoElectronicStructureBackend,
        }
    );
    assert_eq!(
        scene.manual_intervention_availability(ManualBondIntervention::CleaveHomolytic { bond }),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::NoElectronicStructureBackend,
        }
    );
    assert_eq!(
        scene.manual_intervention_availability(ManualBondIntervention::CleaveHeterolytic {
            bond,
            recipient: first,
        }),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::NoElectronicStructureBackend,
        }
    );
    assert_eq!(
        scene.manual_intervention_availability(ManualBondIntervention::CleaveHeterolytic {
            bond,
            recipient: second,
        }),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::NoElectronicStructureBackend,
        }
    );

    let before = scene.clone();
    assert!(matches!(
        scene.execute_manual_intervention(ManualBondIntervention::FormBond { first, second }),
        Err(DomainError::ManualInterventionUnavailable)
    ));
    assert!(matches!(
        scene.execute_manual_intervention(ManualBondIntervention::CleaveHomolytic { bond }),
        Err(DomainError::ManualInterventionUnavailable)
    ));
    assert!(matches!(
        scene.execute_manual_intervention(ManualBondIntervention::CleaveHeterolytic {
            bond,
            recipient: first,
        }),
        Err(DomainError::ManualInterventionUnavailable)
    ));
    assert_eq!(scene, before, "disabled intervention must not mutate state");

    assert_eq!(
        scene.manual_intervention_availability(ManualBondIntervention::FormBond {
            first,
            second: first,
        }),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::IndistinctEndpoints,
        }
    );
    assert_eq!(
        scene.manual_intervention_availability(ManualBondIntervention::CleaveHeterolytic {
            bond,
            recipient: AtomId::new(999).unwrap(),
        }),
        InterventionAvailability::Disabled {
            reason: InterventionDisabledReason::RecipientNotEndpoint {
                bond,
                recipient: AtomId::new(999).unwrap(),
            },
        }
    );
}

#[test]
fn scene_serde_round_trip_preserves_authoritative_state_and_derived_cache() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    update_distance(&mut scene, 7);

    let json = serde_json::to_string(&scene).expect("scene should serialize");
    let restored: ChemicalScene = serde_json::from_str(&json).expect("scene should deserialize");
    restored.validate().unwrap();

    assert_eq!(restored.atom_count(), 2);
    assert!(restored.atom(first).is_some());
    assert!(restored.atom(second).is_some());
    assert_eq!(restored.atom(first).unwrap().input_multiplicity().get(), 2);
    assert_eq!(restored.electronic_state(), scene.electronic_state());
    assert_eq!(restored.structure_revision(), scene.structure_revision());
    assert_eq!(
        restored.derived_connectivity(),
        scene.derived_connectivity()
    );
    assert!(
        !restored.can_undo(),
        "deserialization does not restore session-local edit history"
    );
}

#[test]
fn scene_deserialization_rejects_incompatible_fragment_multiplicity() {
    let mut scene = ChemicalScene::new();
    add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let mut value = serde_json::to_value(&scene).expect("scene should serialize");
    value["atoms"][0]["input_multiplicity"] = serde_json::json!(1);

    let error = serde_json::from_value::<ChemicalScene>(value).unwrap_err();
    assert!(error.to_string().contains("incompatible with the parity"));
}

#[test]
fn scene_deserialization_rejects_inconsistent_total_electron_count() {
    let value = serde_json::json!({
        "units": {
            "position": "angstrom",
            "velocity": "angstrom_per_femtosecond",
            "time": "femtosecond",
            "mass": "unified_atomic_mass_unit",
            "charge": "elementary_charge"
        },
        "atoms": [{
            "id": 1,
            "species": {"z": 1, "neutron_count": 0},
            "input_electron_count": 1,
            "input_multiplicity": 2,
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "velocity": {"x": 0.0, "y": 0.0, "z": 0.0}
        }],
        "electronic_state": {
            "total_electron_count": 2,
            "multiplicity": 1
        },
        "solvation_environment": "gas_phase",
        "derived_connectivity": {
            "bonds": {},
            "last_mode": null,
            "last_generation": null,
            "analyzed_structure_revision": null
        },
        "next_atom_id": 2,
        "next_bond_id": 1,
        "structure_revision": 0
    });

    let error = serde_json::from_value::<ChemicalScene>(value).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not match total electronic state")
    );
}

#[test]
fn bond_endpoints_are_canonical_and_distinct() {
    let high = AtomId::new(9).unwrap();
    let low = AtomId::new(2).unwrap();
    let endpoints = BondEndpoints::new(high, low).unwrap();
    assert_eq!(endpoints.first(), low);
    assert_eq!(endpoints.second(), high);
    assert!(endpoints.contains(high));
    assert!(matches!(
        BondEndpoints::new(high, high),
        Err(DomainError::IndistinctBondEndpoints)
    ));
}

#[test]
fn atom_kinematic_state_constructor_exposes_supplied_values() {
    let atom_id = AtomId::new(7).unwrap();
    let state = AtomKinematicState::new(atom_id, position(1.5), velocity(0.1, -0.2, 0.3));
    assert_eq!(state.atom_id(), atom_id);
    assert_eq!(state.position(), position(1.5));
    assert_eq!(state.velocity(), velocity(0.1, -0.2, 0.3));
}

#[test]
fn integrated_state_updates_all_atoms_and_advances_revision_exactly_once() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let revision_before = scene.structure_revision();

    let first_velocity = velocity(0.1, -0.2, 0.3);
    let second_velocity = velocity(-0.4, 0.5, -0.6);
    let new_revision = scene
        .apply_integrated_state(&[
            AtomKinematicState::new(first, position(0.5), first_velocity),
            AtomKinematicState::new(second, position(2.5), second_velocity),
        ])
        .expect("a complete validated batch should apply");

    assert_eq!(
        new_revision,
        revision_before + 1,
        "one integration step advances the revision exactly once"
    );
    assert_eq!(scene.structure_revision(), revision_before + 1);
    assert_eq!(scene.atom(first).unwrap().position(), position(0.5));
    assert_eq!(scene.atom(first).unwrap().velocity(), first_velocity);
    assert_eq!(scene.atom(second).unwrap().position(), position(2.5));
    assert_eq!(scene.atom(second).unwrap().velocity(), second_velocity);

    let second_step_revision = scene
        .apply_integrated_state(&[
            AtomKinematicState::new(first, position(0.75), first_velocity),
            AtomKinematicState::new(second, position(2.75), second_velocity),
        ])
        .expect("a second complete batch should apply");
    assert_eq!(second_step_revision, revision_before + 2);
    assert_eq!(scene.structure_revision(), revision_before + 2);
    assert_eq!(scene.atom(first).unwrap().position(), position(0.75));
    assert_eq!(scene.atom(second).unwrap().position(), position(2.75));
}

#[test]
fn integrated_state_input_order_does_not_affect_keyed_application() {
    let mut ordered_scene = ChemicalScene::new();
    let ordered_first = add_atom(&mut ordered_scene, neutral_atom(1, 0, 0.0));
    let ordered_second = add_atom(&mut ordered_scene, neutral_atom(1, 0, 2.0));
    let mut reversed_scene = ChemicalScene::new();
    let reversed_first = add_atom(&mut reversed_scene, neutral_atom(1, 0, 0.0));
    let reversed_second = add_atom(&mut reversed_scene, neutral_atom(1, 0, 2.0));
    assert_eq!(ordered_first, reversed_first);
    assert_eq!(ordered_second, reversed_second);

    let first_state =
        AtomKinematicState::new(ordered_first, position(0.5), velocity(0.1, -0.2, 0.3));
    let second_state =
        AtomKinematicState::new(ordered_second, position(2.5), velocity(-0.4, 0.5, -0.6));
    ordered_scene
        .apply_integrated_state(&[first_state, second_state])
        .expect("scene-order batch should apply");
    reversed_scene
        .apply_integrated_state(&[second_state, first_state])
        .expect("reversed keyed batch should apply");

    assert_eq!(
        ordered_scene, reversed_scene,
        "input order must be irrelevant because states are applied by AtomId"
    );
    assert_eq!(
        ordered_scene.atom(ordered_first).unwrap().position(),
        position(0.5)
    );
    assert_eq!(
        ordered_scene.atom(ordered_second).unwrap().position(),
        position(2.5)
    );
}

#[test]
fn integrated_state_leaves_undo_redo_history_lengths_unchanged() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    scene
        .apply_command(DomainCommand::move_atom(first, position(1.0)))
        .unwrap();
    scene.undo().unwrap();
    let undo_before = scene.undo_len();
    let redo_before = scene.redo_len();
    assert_eq!(undo_before, 2);
    assert_eq!(redo_before, 1);

    scene
        .apply_integrated_state(&[
            AtomKinematicState::new(first, position(0.5), velocity(0.1, 0.0, 0.0)),
            AtomKinematicState::new(second, position(2.5), velocity(-0.1, 0.0, 0.0)),
        ])
        .expect("a complete validated batch should apply");

    assert_eq!(
        scene.undo_len(),
        undo_before,
        "integration is not recorded as an undoable edit"
    );
    assert_eq!(
        scene.redo_len(),
        redo_before,
        "integration must not invalidate redo history"
    );
    assert!(
        scene.can_redo(),
        "the undone move remains redoable because integration is not an edit"
    );
}

#[test]
fn integrated_state_rejects_wrong_atom_count_without_mutation() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let before = scene.clone();
    let revision_before = scene.structure_revision();
    let kinematics_before = kinematic_snapshot(&scene);

    let missing_all = scene.apply_integrated_state(&[]);
    assert!(matches!(
        missing_all,
        Err(DomainError::IntegratedAtomStateCountMismatch {
            expected: 2,
            supplied: 0,
        })
    ));

    let too_few = scene.apply_integrated_state(&[AtomKinematicState::new(
        first,
        position(5.0),
        velocity(1.0, 0.0, 0.0),
    )]);
    assert!(matches!(
        too_few,
        Err(DomainError::IntegratedAtomStateCountMismatch {
            expected: 2,
            supplied: 1,
        })
    ));

    let too_many = scene.apply_integrated_state(&[
        AtomKinematicState::new(first, position(5.0), velocity(1.0, 0.0, 0.0)),
        AtomKinematicState::new(second, position(6.0), velocity(1.0, 0.0, 0.0)),
        AtomKinematicState::new(first, position(7.0), velocity(1.0, 0.0, 0.0)),
    ]);
    assert!(matches!(
        too_many,
        Err(DomainError::IntegratedAtomStateCountMismatch {
            expected: 2,
            supplied: 3,
        })
    ));

    assert_eq!(
        scene.structure_revision(),
        revision_before,
        "rejected batches must not advance the revision"
    );
    assert_eq!(kinematic_snapshot(&scene), kinematics_before);
    assert_eq!(scene, before, "rejected batches must not mutate the scene");
}

#[test]
fn integrated_state_rejects_unknown_atom_without_mutating_valid_entries() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let before = scene.clone();
    let revision_before = scene.structure_revision();
    let kinematics_before = kinematic_snapshot(&scene);
    let missing = AtomId::new(999).unwrap();

    // The leading valid entry would change the first atom if the batch were
    // not validated completely before any mutation.
    let result = scene.apply_integrated_state(&[
        AtomKinematicState::new(first, position(5.0), velocity(1.0, 1.0, 1.0)),
        AtomKinematicState::new(missing, position(6.0), velocity(1.0, 1.0, 1.0)),
    ]);
    assert!(matches!(
        result,
        Err(DomainError::AtomNotFound { id }) if id == missing
    ));

    assert_eq!(scene.structure_revision(), revision_before);
    assert_eq!(
        kinematic_snapshot(&scene),
        kinematics_before,
        "even the valid leading entry must remain unapplied"
    );
    assert_eq!(
        scene, before,
        "rejected batches must not mutate any scene state"
    );
}

#[test]
fn integrated_state_rejects_duplicate_atom_ids_without_mutation() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let before = scene.clone();
    let revision_before = scene.structure_revision();
    let kinematics_before = kinematic_snapshot(&scene);

    // The count matches only because the second atom is missing while the
    // first atom appears twice.
    let result = scene.apply_integrated_state(&[
        AtomKinematicState::new(first, position(5.0), velocity(1.0, 1.0, 1.0)),
        AtomKinematicState::new(first, position(6.0), velocity(2.0, 2.0, 2.0)),
    ]);
    assert!(matches!(
        result,
        Err(DomainError::DuplicateAtomId { id }) if id == first
    ));

    assert_eq!(scene.structure_revision(), revision_before);
    assert_eq!(kinematic_snapshot(&scene), kinematics_before);
    assert_eq!(
        scene, before,
        "rejected batches must not mutate any scene state"
    );
}

#[test]
fn integrated_state_missing_atom_is_rejected_through_exact_set_validation() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    let before = scene.clone();
    let unknown = AtomId::new(999).unwrap();

    // A missing scene atom cannot be the only defect in a correct-count batch:
    // some other ID must be duplicated or unknown in its place. Both forms are
    // rejected before mutation, which is what exact-set validation requires.
    let duplicate_substitute = scene.apply_integrated_state(&[
        AtomKinematicState::new(first, position(5.0), velocity(1.0, 0.0, 0.0)),
        AtomKinematicState::new(first, position(6.0), velocity(2.0, 0.0, 0.0)),
    ]);
    assert!(matches!(
        duplicate_substitute,
        Err(DomainError::DuplicateAtomId { id }) if id == first
    ));
    assert!(
        scene.atom(second).is_some(),
        "the omitted atom must still be present and unchanged"
    );
    assert_eq!(scene, before);

    let unknown_substitute = scene.apply_integrated_state(&[
        AtomKinematicState::new(first, position(5.0), velocity(1.0, 0.0, 0.0)),
        AtomKinematicState::new(unknown, position(6.0), velocity(2.0, 0.0, 0.0)),
    ]);
    assert!(matches!(
        unknown_substitute,
        Err(DomainError::AtomNotFound { id }) if id == unknown
    ));
    assert!(
        scene.atom(second).is_some(),
        "the omitted atom must still be present and unchanged"
    );
    assert_eq!(scene, before);
}

#[test]
fn integrated_state_empty_batch_exactly_matches_empty_scene() {
    let mut scene = ChemicalScene::new();

    let revision = scene
        .apply_integrated_state(&[])
        .expect("the empty keyed batch exactly matches an empty scene");
    assert_eq!(revision, 1);
    assert_eq!(scene.structure_revision(), 1);
    assert_eq!(scene.atom_count(), 0);
    assert_eq!(scene.electronic_state().total_electron_count(), 0);
    assert_eq!(scene.undo_len(), 0);

    let before = scene.clone();
    let unknown = AtomId::new(1).unwrap();
    let result = scene.apply_integrated_state(&[AtomKinematicState::new(
        unknown,
        position(0.0),
        Velocity::zero(),
    )]);
    assert!(matches!(
        result,
        Err(DomainError::IntegratedAtomStateCountMismatch {
            expected: 0,
            supplied: 1,
        })
    ));
    assert_eq!(scene, before);
}

#[test]
fn integrated_state_preserves_nuclear_electronic_and_stable_id_metadata() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(8, 8, 2.0));
    let manual_total_multiplicity = Multiplicity::new(4).unwrap();
    scene
        .apply_command(DomainCommand::set_total_multiplicity(
            manual_total_multiplicity,
        ))
        .expect("quartet is valid for the nine-electron test scene");

    let electronic_before = scene.electronic_state();
    let metadata_before: Vec<_> = scene
        .atoms()
        .map(|atom| {
            (
                atom.id(),
                atom.species(),
                atom.input_electron_count(),
                atom.input_multiplicity(),
            )
        })
        .collect();

    let first_velocity = velocity(0.01, 0.02, 0.03);
    let second_velocity = velocity(-0.03, -0.02, -0.01);
    scene
        .apply_integrated_state(&[
            AtomKinematicState::new(first, position(0.25), first_velocity),
            AtomKinematicState::new(second, position(2.25), second_velocity),
        ])
        .expect("a complete validated batch should apply");

    let metadata_after: Vec<_> = scene
        .atoms()
        .map(|atom| {
            (
                atom.id(),
                atom.species(),
                atom.input_electron_count(),
                atom.input_multiplicity(),
            )
        })
        .collect();
    assert_eq!(metadata_after, metadata_before);
    assert_eq!(scene.electronic_state(), electronic_before);
    assert_eq!(scene.atom(first).unwrap().id(), first);
    assert_eq!(scene.atom(second).unwrap().id(), second);
    assert_eq!(scene.atom(first).unwrap().position(), position(0.25));
    assert_eq!(scene.atom(first).unwrap().velocity(), first_velocity);
    assert_eq!(scene.atom(second).unwrap().position(), position(2.25));
    assert_eq!(scene.atom(second).unwrap().velocity(), second_velocity);
}

#[test]
fn integrated_state_revision_overflow_is_rejected_without_mutation() {
    let atom_id = AtomId::new(1).unwrap();
    let atom = AtomRecord::new(atom_id, neutral_atom(1, 0, 0.0));
    let mut scene = ChemicalScene::from_parts(
        vec![atom],
        ElectronicState::automatic_lowest_valid(1),
        SolvationEnvironment::GasPhase,
        DerivedConnectivity::default(),
        2,
        1,
        u64::MAX,
    )
    .expect("test scene at the revision boundary should be valid");
    let before = scene.clone();

    let result = scene.apply_integrated_state(&[AtomKinematicState::new(
        atom_id,
        position(1.0),
        velocity(0.1, 0.0, 0.0),
    )]);
    assert!(matches!(
        result,
        Err(DomainError::StructureRevisionOverflow)
    ));
    assert_eq!(scene.structure_revision(), u64::MAX);
    assert_eq!(
        scene, before,
        "revision overflow is checked before any atom state is replaced"
    );
}

#[test]
fn integrated_state_makes_existing_connectivity_stale_through_revision_freshness() {
    let mut scene = ChemicalScene::new();
    let first = add_atom(&mut scene, neutral_atom(1, 0, 0.0));
    let second = add_atom(&mut scene, neutral_atom(1, 0, 2.0));
    update_distance(&mut scene, 1);
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Current {
            generation: CalculationGeneration(1),
            mode: BondAnalysisMode::DistanceFallback
        }
    ));
    let analyzed_revision = scene.structure_revision();

    scene
        .apply_integrated_state(&[
            AtomKinematicState::new(first, position(0.25), velocity(0.1, 0.0, 0.0)),
            AtomKinematicState::new(second, position(2.25), velocity(-0.1, 0.0, 0.0)),
        ])
        .expect("a complete validated batch should apply");

    assert_eq!(
        scene.connectivity_status(),
        ConnectivityStatus::Stale {
            generation: CalculationGeneration(1),
            mode: BondAnalysisMode::DistanceFallback,
            analyzed_revision,
            current_revision: analyzed_revision + 1,
        },
        "integration advances the authoritative revision so the cache is stale"
    );

    // Re-analysis at the new revision restores freshness; integration never
    // erases the inspectable cache itself.
    update_distance(&mut scene, 2);
    assert!(matches!(
        scene.connectivity_status(),
        ConnectivityStatus::Current {
            generation: CalculationGeneration(2),
            mode: BondAnalysisMode::DistanceFallback
        }
    ));
}

#[test]
fn domain_error_display_exact_default_english_matrix() {
    let atom3 = AtomId::new(3).unwrap();
    let atom7 = AtomId::new(7).unwrap();

    // One construction for every DomainError variant. Large integer values are
    // deliberate: localization must never introduce grouping separators or
    // otherwise alter scientific/machine data. Multiline reason payloads are
    // also deliberate; they are diagnostic data and must pass through verbatim.
    let cases: [(DomainError, &str); 35] = [
        (
            DomainError::NonFinite { field: "position.x" },
            "position.x must be finite",
        ),
        (
            DomainError::NonPositive {
                field: "covalent radius",
            },
            "covalent radius must be positive",
        ),
        (
            DomainError::Negative {
                field: "solvation temperature",
            },
            "solvation temperature must be non-negative",
        ),
        (
            DomainError::InvalidAtomicNumber { z: 0 },
            "atomic number Z must be at least 1, got 0",
        ),
        (
            DomainError::NonPositiveMultiplicity,
            "multiplicity must be a positive integer",
        ),
        (
            DomainError::MultiplicityExceedsElectronCount {
                multiplicity: 5,
                electron_count: 2,
            },
            "multiplicity 5 exceeds electron count 2 plus one",
        ),
        (
            DomainError::MultiplicityParityMismatch {
                multiplicity: 2,
                electron_count: 2,
            },
            "multiplicity 2 is incompatible with the parity of electron count 2",
        ),
        (
            DomainError::ElectronicStateElectronMismatch {
                atom_electron_sum: u64::MAX,
                state_electron_count: 0,
            },
            "atom input electron sum 18446744073709551615 does not match total electronic state electron count 0",
        ),
        (
            DomainError::InvalidStableId { kind: "atom" },
            "atom IDs must be nonzero",
        ),
        (
            DomainError::AtomNotFound {
                id: AtomId::new(999).unwrap(),
            },
            "atom atom-999 does not exist",
        ),
        (
            DomainError::BondNotFound {
                id: BondId::new(123456789).unwrap(),
            },
            "bond bond-123456789 does not exist",
        ),
        (
            DomainError::EmptyAtomIdSet,
            "at least one atom ID is required",
        ),
        (
            DomainError::DuplicateAtomId {
                id: AtomId::new(42).unwrap(),
            },
            "duplicate atom ID atom-42",
        ),
        (
            DomainError::DuplicateBondId {
                id: BondId::new(42).unwrap(),
            },
            "duplicate bond ID bond-42",
        ),
        (
            DomainError::DuplicateBondEndpoints {
                first: atom3,
                second: atom7,
            },
            "duplicate derived bond endpoint pair AtomId(3)-AtomId(7)",
        ),
        (
            DomainError::IndistinctBondEndpoints,
            "bond endpoints must be distinct atoms",
        ),
        (
            DomainError::BondEndpointNotFound {
                bond_id: BondId::new(9).unwrap(),
                atom_id: AtomId::new(10).unwrap(),
            },
            "derived bond bond-9 references missing atom atom-10",
        ),
        (
            DomainError::IdOverflow { kind: "bond" },
            "stable bond ID allocator overflowed",
        ),
        (
            DomainError::InvalidQuantumThresholds,
            "quantum removal threshold must be lower than the formation threshold",
        ),
        (
            DomainError::InvalidDistanceThresholds,
            "distance removal threshold must be greater than the formation threshold",
        ),
        (
            DomainError::EmptyProvenanceField {
                field: "radii_source",
            },
            "radii_source must not be empty",
        ),
        (
            DomainError::InvalidDerivedBond {
                reason: "endpoint order is not canonical\nendpoints: AtomId(7), AtomId(3)",
            },
            "invalid derived bond record: endpoint order is not canonical\nendpoints: AtomId(7), AtomId(3)",
        ),
        (
            DomainError::InvalidConnectivity {
                reason: "analysis provenance does not match requested mode",
            },
            "invalid derived connectivity cache: analysis provenance does not match requested mode",
        ),
        (
            DomainError::MissingElementSymbols {
                atomic_numbers: vec![0, 1, 65535],
            },
            "missing element symbols for atomic numbers [0, 1, 65535]",
        ),
        (
            DomainError::InvalidLookupValue {
                field: "covalent radius",
            },
            "scientific lookup value for covalent radius must be finite and positive",
        ),
        (
            DomainError::MissingCovalentRadius {
                atom_id: AtomId::new(2).unwrap(),
                atomic_number: 118,
            },
            "missing covalent radius for atom atom-2 (atomic number 118)",
        ),
        (
            DomainError::NonFiniteCovalentRadius {
                atom_id: atom3,
                atomic_number: 119,
            },
            "covalent radius for atom atom-3 (atomic number 119) must be finite",
        ),
        (
            DomainError::NonPositiveCovalentRadius {
                atom_id: AtomId::new(4).unwrap(),
                atomic_number: 120,
            },
            "covalent radius for atom atom-4 (atomic number 120) must be positive",
        ),
        (
            DomainError::NonFiniteCalculation {
                field: "displacement length",
            },
            "calculation for displacement length did not produce a finite value",
        ),
        (
            DomainError::NoUndoHistory,
            "there is no command available to undo",
        ),
        (
            DomainError::NoRedoHistory,
            "there is no command available to redo",
        ),
        (
            DomainError::StructureRevisionOverflow,
            "structure revision counter overflowed",
        ),
        (
            DomainError::IntegratedAtomStateCountMismatch {
                expected: 17,
                supplied: 0,
            },
            "integrated atom state count mismatch: scene has 17 atoms but result supplied 0",
        ),
        (
            DomainError::ManualInterventionUnavailable,
            "manual bond interventions are unavailable because no validated backend-aware electron-allocation pathway is integrated",
        ),
        (
            DomainError::InvalidScene {
                reason: "atom map key does not match record ID\nnext atom ID would reuse an existing stable ID".to_owned(),
            },
            "invalid chemical scene: atom map key does not match record ID\nnext atom ID would reuse an existing stable ID",
        ),
    ];

    for (error, expected) in cases {
        assert_eq!(error.to_string(), expected);
        assert!(
            std::error::Error::source(&error).is_none(),
            "DomainError variants have no source-chain links"
        );
    }
}
