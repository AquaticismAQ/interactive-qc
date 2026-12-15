//! Conversion between session runtime state and the versioned scene DTO.
//!
//! This module is the explicit unit and type boundary. DTO positions are
//! angstroms, velocities Å/fs, time and timestep fs, and Langevin friction
//! ps⁻¹. Runtime constructors are used rather than casts or reinterpretation,
//! and every integer narrowing is checked.

use std::path::Path;

use crate::domain::{
    AtomId, AtomRecord, AtomSpec, BondAnalysisMode, BondAnalysisThresholds, BondEndpoints,
    BondOrder, CanonicalSolvent, ChemicalScene, DerivedConnectivity, DomainError, ElectronicState,
    ImplicitSolvationModel, Multiplicity, NuclearSpecies, Position, SolvationEnvironment,
    UnitlessRatio, Velocity,
};
use crate::persistence::fingerprint::{
    FINGERPRINT_ALGORITHM, compute_scene_fingerprint, format_fingerprint,
};
use crate::persistence::io::{
    load_scene_file, load_scene_file_recovering_display_cache, save_scene_file,
};
use crate::persistence::scene::{
    AtomDto, BondAnalysisCacheDto, BondAnalysisModeDto, CachedBondDto, CanonicalSolventDto,
    ElectronicStateDto, GeneratorStateDto, ImplicitSolvationDto, ImplicitSolvationModelDto,
    LangevinSettingsDto, RandomStateDto, SCENE_FORMAT_TAG, SCENE_SCHEMA_VERSION, SceneDto,
    SceneSettingsDto, SolvationEnvironmentDto, ThermostatDto, Vec3Dto,
};
use crate::persistence::validate::{ValidationIssue, validate_scene};
use crate::session::{
    AdapterError, DisplayCachedBond, DisplayConnectivityCache, SessionFileError, SessionState,
};
use crate::simulation::{
    BacklogPolicy, Femtoseconds, Friction, Kelvin, LangevinSettings, SimulationController,
    SpeedRatio, ThermostatSettings, Timestep, XOSHIRO256_STAR_STAR_ALGORITHM, Xoshiro256StarStar,
};

/// Converts a session aggregate to a validated scene DTO.
///
/// A display cache is written only when its generation still equals the
/// session's current calculation generation. Stale caches are omitted rather
/// than written as if current. Method provenance and analysis-settings
/// mutation paths are responsible for dropping the thin cache because its
/// generation alone does not encode those other fingerprint inputs. Even a
/// written cache remains display-only and invalidatable; it is not
/// authoritative chemistry.
///
/// # Errors
///
/// Returns structured [`AdapterError`] variants if runtime integer values
/// cannot be represented by the signed file format, if method metadata is
/// structurally invalid, if cache endpoint IDs cannot be represented, or if the
/// assembled DTO unexpectedly fails validation.
pub fn session_to_scene_dto(session: &SessionState) -> Result<SceneDto, AdapterError> {
    session.method_metadata().validate()?;

    let atoms = session
        .scene()
        .atoms()
        .enumerate()
        .map(|(index, atom)| atom_to_dto(index, atom))
        .collect::<Result<Vec<_>, _>>()?;

    let electronic = session.scene().electronic_state();
    let electronic_state = ElectronicStateDto {
        total_electron_count: narrow_u64_to_i64(
            electronic.total_electron_count(),
            "electronic_state.total_electron_count",
        )?,
        total_multiplicity: i64::from(electronic.multiplicity().get()),
    };

    let solvation = solvation_to_dto(session.scene().solvation_environment());
    let next_atom_id = narrow_u64_to_i64(session.scene().next_atom_id(), "next_atom_id")?;
    let calculation_generation = session.calculation_generation();
    let thermostat = thermostat_to_dto(session.thermostat())?;
    let bond_analysis = bond_analysis_to_dto(session);
    let method = session.method_metadata().to_dto();

    let mut dto = SceneDto {
        format: SCENE_FORMAT_TAG.to_owned(),
        schema_version: SCENE_SCHEMA_VERSION,
        next_atom_id,
        calculation_generation,
        atoms,
        electronic_state,
        solvation,
        random: RandomStateDto {
            seed: session.rng().seed(),
            generator: GeneratorStateDto {
                algorithm: XOSHIRO256_STAR_STAR_ALGORITHM.to_owned(),
                state_words: session.rng().state().to_vec(),
            },
        },
        method,
        simulation_time_fs: session.controller().simulation_time().as_f64(),
        timestep_fs: session.controller().timestep().as_femtoseconds(),
        thermostat,
        settings: SceneSettingsDto {
            requested_speed: session.controller().requested_speed().as_f64(),
            bond_analysis,
        },
        bond_analysis_cache: None,
    };

    if let Some(cache) = session.display_connectivity_cache()
        && cache.generation() == calculation_generation
    {
        let bonds = cache
            .bonds()
            .iter()
            .enumerate()
            .map(|(index, bond)| display_bond_to_dto(index, *bond))
            .collect::<Result<Vec<_>, _>>()?;
        let fingerprint = format_fingerprint(compute_scene_fingerprint(&dto));
        dto.bond_analysis_cache = Some(BondAnalysisCacheDto {
            generation: cache.generation(),
            fingerprint_algorithm: FINGERPRINT_ALGORITHM.to_owned(),
            fingerprint,
            bonds,
        });
    }

    // Conversion should never produce an invalid document. Re-running the same
    // validation used by the file writer is deliberate defense in depth and
    // also verifies the fingerprint/generation contract of any cache.
    validate_scene(&dto).map_err(AdapterError::InvalidSceneDto)?;
    Ok(dto)
}

/// Converts a scene DTO into a paused session with empty undo history and no
/// in-flight calculation jobs.
///
/// The adapter checks the document identity, exact runtime RNG contract and
/// integer representability, applies the persistence validator, and only then
/// constructs runtime values through unit-aware constructors. Positions are
/// interpreted as Å, velocities as Å/fs, timestep/time as fs and Langevin
/// friction as ps⁻¹ exactly as named in the schema. The random-generator
/// algorithm must be `xoshiro256starstar` and must have exactly four state
/// words.
///
/// The domain scene is reconstructed with an empty derived-connectivity cache,
/// structure revision zero and next bond ID one. Persisted cache entries are
/// retained only in [`crate::session::DisplayConnectivityCache`], never as
/// provenanced domain analysis and never as authoritative chemistry.
///
/// # Errors
///
/// Returns structured [`AdapterError`] variants for format/version mismatch,
/// validation failures, integer narrowing failures, invalid unit values,
/// unrecognized RNG algorithms, incorrect RNG state lengths, invalid xoshiro
/// state, malformed display caches and domain invariant failures.
pub fn scene_dto_to_session(dto: &SceneDto) -> Result<SessionState, AdapterError> {
    if dto.format != SCENE_FORMAT_TAG {
        return Err(AdapterError::WrongFormat {
            expected: SCENE_FORMAT_TAG,
            found: dto.format.clone(),
        });
    }
    if dto.schema_version != SCENE_SCHEMA_VERSION {
        return Err(AdapterError::UnsupportedSchemaVersion {
            found: dto.schema_version,
            supported: SCENE_SCHEMA_VERSION,
        });
    }
    // RNG algorithm and word-count are runtime constraints stricter than the
    // self-contained persistence validator. Check them up front so every wrong
    // length — including an empty state vector — receives the precise adapter
    // error rather than only the format validator's more generic missing-state
    // issue.
    let rng = rng_from_dto(dto)?;
    // Negative and oversized signed file integers are representability errors
    // at this adapter boundary, not silent truncation. Precheck them without
    // constructing runtime objects so `IntegerNarrowing` is precise even though
    // full persistence validation would also reject many negative values.
    precheck_integer_representability(dto)?;
    validate_scene(dto).map_err(AdapterError::InvalidSceneDto)?;

    let atoms = dto
        .atoms
        .iter()
        .enumerate()
        .map(|(index, atom)| atom_from_dto(index, atom))
        .collect::<Result<Vec<_>, _>>()?;
    let electronic_state = electronic_state_from_dto(&dto.electronic_state)?;
    let solvation_environment = solvation_from_dto(dto.solvation);
    let next_atom_id: u64 = narrow_i64(dto.next_atom_id, "next_atom_id", "u64 atom-ID allocator")?;

    // `ChemicalScene::from_parts` validates atom IDs/references/electronic
    // invariants and constructs a scene with empty undo history. Runtime bond
    // IDs are session-lifetime only. Because the persisted cache is deliberately
    // not injected as domain connectivity, the cache starts empty and the next
    // runtime bond ID is one.
    let scene = ChemicalScene::from_parts(
        atoms,
        electronic_state,
        solvation_environment,
        DerivedConnectivity::default(),
        next_atom_id,
        1,
        0,
    )
    .map_err(|error| domain_validation("scene", error))?;

    let timestep = Timestep::new(dto.timestep_fs).map_err(|_| {
        invalid_quantity(
            "timestep_fs",
            dto.timestep_fs,
            "timestep must be positive and finite femtoseconds",
        )
    })?;
    let requested_speed = SpeedRatio::new(dto.settings.requested_speed).map_err(|_| {
        invalid_quantity(
            "settings.requested_speed",
            dto.settings.requested_speed,
            "requested speed must be positive and finite",
        )
    })?;
    let simulation_time = Femtoseconds::new(dto.simulation_time_fs).map_err(|_| {
        invalid_quantity(
            "simulation_time_fs",
            dto.simulation_time_fs,
            "simulation time must be non-negative and finite femtoseconds",
        )
    })?;
    let controller = SimulationController::restored_paused(
        timestep,
        requested_speed,
        BacklogPolicy::default(),
        simulation_time,
        dto.calculation_generation,
    );

    let thermostat = thermostat_from_dto(&dto.thermostat)?;
    let (bond_analysis_mode, bond_analysis_thresholds) =
        bond_analysis_from_dto(&dto.settings.bond_analysis)?;
    let method_metadata = crate::session::MethodMetadata::from_dto(&dto.method);
    let display_cache = dto
        .bond_analysis_cache
        .as_ref()
        .map(display_cache_from_dto)
        .transpose()?;

    let mut session = SessionState::from_restored_parts(
        scene,
        controller,
        thermostat,
        rng,
        bond_analysis_mode,
        bond_analysis_thresholds,
        method_metadata,
        None,
    );

    if let Some(cache) = display_cache {
        session
            .set_display_connectivity_cache(cache)
            .map_err(|error| AdapterError::InvalidCache {
                path: "bond_analysis_cache".to_owned(),
                reason: error.to_string(),
            })?;
    }

    Ok(session)
}

/// Result of loading a scene through the explicit display-cache recovery
/// policy.
///
/// The session is fully reconstructed and paused exactly as for [`load_session`].
/// If a defective disposable display cache was removed before conversion, the
/// original cache-validation issues are retained here so the caller can surface
/// the loss honestly. No cache content is repaired, fabricated, or promoted to
/// domain connectivity.
#[derive(Debug)]
pub struct SessionLoadOutcome {
    session: SessionState,
    discarded_cache_issues: Vec<ValidationIssue>,
}

impl SessionLoadOutcome {
    /// Newly constructed paused session.
    pub const fn session(&self) -> &SessionState {
        &self.session
    }

    /// Cache-validation issues that caused the disposable cache to be dropped.
    pub fn discarded_cache_issues(&self) -> &[ValidationIssue] {
        &self.discarded_cache_issues
    }

    /// Consume the outcome into the paused session and cache-recovery warnings.
    pub fn into_parts(self) -> (SessionState, Vec<ValidationIssue>) {
        (self.session, self.discarded_cache_issues)
    }
}

/// Validates, converts and atomically saves a session scene. The atomic write
/// semantics are those of [`crate::persistence::io::save_scene_file`].
pub fn save_session(path: &Path, session: &SessionState) -> Result<(), SessionFileError> {
    let dto = session_to_scene_dto(session)?;
    save_scene_file(path, &dto)?;
    Ok(())
}

/// Loads a scene file into a temporary validated DTO and then converts it to a
/// paused session. A failure mutates no existing session because this function
/// only returns a newly constructed value.
pub fn load_session(path: &Path) -> Result<SessionState, SessionFileError> {
    let dto = load_scene_file(path)?;
    Ok(scene_dto_to_session(&dto)?)
}

/// Loads a scene file while recovering from defects confined to the optional
/// display-only connectivity cache.
///
/// This is an explicit lossy-cache policy, not lenient scene validation: every
/// authoritative invariant remains strict and a cache defect plus any
/// authoritative defect still fails the whole load. When recovery succeeds, a
/// defective cache is absent from the returned session and its validation
/// issues are preserved in [`SessionLoadOutcome`]. Type-malformed cache JSON
/// still fails deserialization as document corruption.
pub fn load_session_recovering_display_cache(
    path: &Path,
) -> Result<SessionLoadOutcome, SessionFileError> {
    let outcome = load_scene_file_recovering_display_cache(path)?;
    let (dto, discarded_cache_issues) = outcome.into_parts();
    let session = scene_dto_to_session(&dto)?;
    Ok(SessionLoadOutcome {
        session,
        discarded_cache_issues,
    })
}

fn atom_to_dto(index: usize, atom: &AtomRecord) -> Result<AtomDto, AdapterError> {
    let base = format!("atoms[{index}]");
    Ok(AtomDto {
        id: narrow_u64_to_i64(atom.id().get(), format!("{base}.id"))?,
        proton_count: i64::from(atom.species().z()),
        neutron_count: i64::from(atom.species().neutron_count()),
        input_electron_count: i64::from(atom.input_electron_count()),
        input_multiplicity: i64::from(atom.input_multiplicity().get()),
        position_angstrom: Vec3Dto {
            x: atom.position().x().value(),
            y: atom.position().y().value(),
            z: atom.position().z().value(),
        },
        velocity_angstrom_per_fs: Vec3Dto {
            x: atom.velocity().x().value(),
            y: atom.velocity().y().value(),
            z: atom.velocity().z().value(),
        },
    })
}

fn atom_from_dto(index: usize, atom: &AtomDto) -> Result<AtomRecord, AdapterError> {
    let base = format!("atoms[{index}]");
    let id_raw: u64 = narrow_i64(atom.id, format!("{base}.id"), "u64 atom ID")?;
    let id = AtomId::new(id_raw).map_err(|error| domain_validation(format!("{base}.id"), error))?;

    let proton_count: u16 = narrow_i64(
        atom.proton_count,
        format!("{base}.proton_count"),
        "u16 proton count",
    )?;
    let neutron_count: u16 = narrow_i64(
        atom.neutron_count,
        format!("{base}.neutron_count"),
        "u16 neutron count",
    )?;
    let species = NuclearSpecies::new(proton_count, neutron_count)
        .map_err(|error| domain_validation(format!("{base}.proton_count"), error))?;

    let input_electron_count: u32 = narrow_i64(
        atom.input_electron_count,
        format!("{base}.input_electron_count"),
        "u32 configured input electron count",
    )?;
    let input_multiplicity_raw: u32 = narrow_i64(
        atom.input_multiplicity,
        format!("{base}.input_multiplicity"),
        "u32 configured input multiplicity",
    )?;
    let input_multiplicity = Multiplicity::new(input_multiplicity_raw)
        .map_err(|error| domain_validation(format!("{base}.input_multiplicity"), error))?;

    let position = position_from_dto(atom.position_angstrom, &format!("{base}.position_angstrom"))?;
    let velocity = velocity_from_dto(
        atom.velocity_angstrom_per_fs,
        &format!("{base}.velocity_angstrom_per_fs"),
    )?;

    let spec = AtomSpec::manual(
        species,
        input_electron_count,
        input_multiplicity,
        position,
        velocity,
    )
    .map_err(|error| domain_validation(base.clone(), error))?;
    Ok(AtomRecord::new(id, spec))
}

fn electronic_state_from_dto(dto: &ElectronicStateDto) -> Result<ElectronicState, AdapterError> {
    let electron_count: u64 = narrow_i64(
        dto.total_electron_count,
        "electronic_state.total_electron_count",
        "u64 total electron count",
    )?;
    let multiplicity_raw: u32 = narrow_i64(
        dto.total_multiplicity,
        "electronic_state.total_multiplicity",
        "u32 total multiplicity",
    )?;
    let multiplicity = Multiplicity::new(multiplicity_raw)
        .map_err(|error| domain_validation("electronic_state.total_multiplicity", error))?;
    ElectronicState::new(electron_count, multiplicity)
        .map_err(|error| domain_validation("electronic_state", error))
}

fn solvation_to_dto(environment: SolvationEnvironment) -> SolvationEnvironmentDto {
    match environment {
        SolvationEnvironment::GasPhase => SolvationEnvironmentDto::GasPhase,
        SolvationEnvironment::Implicit(implicit) => {
            SolvationEnvironmentDto::Implicit(ImplicitSolvationDto {
                model: match implicit.model() {
                    ImplicitSolvationModel::Alpb => ImplicitSolvationModelDto::Alpb,
                    ImplicitSolvationModel::Gbsa => ImplicitSolvationModelDto::Gbsa,
                },
                solvent: solvent_to_dto(implicit.solvent()),
            })
        }
    }
}

fn solvent_to_dto(solvent: CanonicalSolvent) -> CanonicalSolventDto {
    match solvent {
        CanonicalSolvent::Acetone => CanonicalSolventDto::Acetone,
        CanonicalSolvent::Acetonitrile => CanonicalSolventDto::Acetonitrile,
        CanonicalSolvent::Aniline => CanonicalSolventDto::Aniline,
        CanonicalSolvent::Benzaldehyde => CanonicalSolventDto::Benzaldehyde,
        CanonicalSolvent::Benzene => CanonicalSolventDto::Benzene,
        CanonicalSolvent::Dichloromethane => CanonicalSolventDto::Dichloromethane,
        CanonicalSolvent::Chloroform => CanonicalSolventDto::Chloroform,
        CanonicalSolvent::CarbonDisulfide => CanonicalSolventDto::CarbonDisulfide,
        CanonicalSolvent::Dioxane => CanonicalSolventDto::Dioxane,
        CanonicalSolvent::Dimethylformamide => CanonicalSolventDto::Dimethylformamide,
        CanonicalSolvent::Dimethylsulfoxide => CanonicalSolventDto::Dimethylsulfoxide,
        CanonicalSolvent::Ethanol => CanonicalSolventDto::Ethanol,
        CanonicalSolvent::DiethylEther => CanonicalSolventDto::DiethylEther,
        CanonicalSolvent::EthylAcetate => CanonicalSolventDto::EthylAcetate,
        CanonicalSolvent::Furan => CanonicalSolventDto::Furan,
        CanonicalSolvent::Hexadecane => CanonicalSolventDto::Hexadecane,
        CanonicalSolvent::Hexane => CanonicalSolventDto::Hexane,
        CanonicalSolvent::Methanol => CanonicalSolventDto::Methanol,
        CanonicalSolvent::Nitromethane => CanonicalSolventDto::Nitromethane,
        CanonicalSolvent::Octanol => CanonicalSolventDto::Octanol,
        CanonicalSolvent::WetOctanol => CanonicalSolventDto::WetOctanol,
        CanonicalSolvent::Phenol => CanonicalSolventDto::Phenol,
        CanonicalSolvent::Toluene => CanonicalSolventDto::Toluene,
        CanonicalSolvent::Tetrahydrofuran => CanonicalSolventDto::Tetrahydrofuran,
        CanonicalSolvent::Water => CanonicalSolventDto::Water,
    }
}

fn solvation_from_dto(environment: SolvationEnvironmentDto) -> SolvationEnvironment {
    match environment {
        SolvationEnvironmentDto::GasPhase => SolvationEnvironment::GasPhase,
        SolvationEnvironmentDto::Implicit(implicit) => SolvationEnvironment::implicit(
            match implicit.model {
                ImplicitSolvationModelDto::Alpb => ImplicitSolvationModel::Alpb,
                ImplicitSolvationModelDto::Gbsa => ImplicitSolvationModel::Gbsa,
            },
            solvent_from_dto(implicit.solvent),
        ),
    }
}

fn solvent_from_dto(solvent: CanonicalSolventDto) -> CanonicalSolvent {
    match solvent {
        CanonicalSolventDto::Acetone => CanonicalSolvent::Acetone,
        CanonicalSolventDto::Acetonitrile => CanonicalSolvent::Acetonitrile,
        CanonicalSolventDto::Aniline => CanonicalSolvent::Aniline,
        CanonicalSolventDto::Benzaldehyde => CanonicalSolvent::Benzaldehyde,
        CanonicalSolventDto::Benzene => CanonicalSolvent::Benzene,
        CanonicalSolventDto::Dichloromethane => CanonicalSolvent::Dichloromethane,
        CanonicalSolventDto::Chloroform => CanonicalSolvent::Chloroform,
        CanonicalSolventDto::CarbonDisulfide => CanonicalSolvent::CarbonDisulfide,
        CanonicalSolventDto::Dioxane => CanonicalSolvent::Dioxane,
        CanonicalSolventDto::Dimethylformamide => CanonicalSolvent::Dimethylformamide,
        CanonicalSolventDto::Dimethylsulfoxide => CanonicalSolvent::Dimethylsulfoxide,
        CanonicalSolventDto::Ethanol => CanonicalSolvent::Ethanol,
        CanonicalSolventDto::DiethylEther => CanonicalSolvent::DiethylEther,
        CanonicalSolventDto::EthylAcetate => CanonicalSolvent::EthylAcetate,
        CanonicalSolventDto::Furan => CanonicalSolvent::Furan,
        CanonicalSolventDto::Hexadecane => CanonicalSolvent::Hexadecane,
        CanonicalSolventDto::Hexane => CanonicalSolvent::Hexane,
        CanonicalSolventDto::Methanol => CanonicalSolvent::Methanol,
        CanonicalSolventDto::Nitromethane => CanonicalSolvent::Nitromethane,
        CanonicalSolventDto::Octanol => CanonicalSolvent::Octanol,
        CanonicalSolventDto::WetOctanol => CanonicalSolvent::WetOctanol,
        CanonicalSolventDto::Phenol => CanonicalSolvent::Phenol,
        CanonicalSolventDto::Toluene => CanonicalSolvent::Toluene,
        CanonicalSolventDto::Tetrahydrofuran => CanonicalSolvent::Tetrahydrofuran,
        CanonicalSolventDto::Water => CanonicalSolvent::Water,
    }
}

fn position_from_dto(dto: Vec3Dto, path: &str) -> Result<Position, AdapterError> {
    Position::new(dto.x, dto.y, dto.z).map_err(|error| domain_validation(path, error))
}

fn velocity_from_dto(dto: Vec3Dto, path: &str) -> Result<Velocity, AdapterError> {
    Velocity::new(dto.x, dto.y, dto.z).map_err(|error| domain_validation(path, error))
}

fn rng_from_dto(dto: &SceneDto) -> Result<Xoshiro256StarStar, AdapterError> {
    let generator = &dto.random.generator;
    if generator.algorithm != XOSHIRO256_STAR_STAR_ALGORITHM {
        return Err(AdapterError::InvalidRngAlgorithm {
            expected: XOSHIRO256_STAR_STAR_ALGORITHM,
            found: generator.algorithm.clone(),
        });
    }
    if generator.state_words.len() != 4 {
        return Err(AdapterError::InvalidRngStateLength {
            expected: 4,
            found: generator.state_words.len(),
        });
    }
    let state = [
        generator.state_words[0],
        generator.state_words[1],
        generator.state_words[2],
        generator.state_words[3],
    ];
    Xoshiro256StarStar::from_parts(dto.random.seed, state)
        .map_err(|source| AdapterError::InvalidRngState { source })
}

fn thermostat_from_dto(dto: &ThermostatDto) -> Result<ThermostatSettings, AdapterError> {
    match *dto {
        ThermostatDto::Off => Ok(ThermostatSettings::Off),
        ThermostatDto::Langevin(settings) => {
            // The DTO unit is explicitly ps^-1. Never reinterpret it as the
            // internal fs^-1 representation.
            let friction = Friction::from_per_ps(settings.friction_inverse_ps).map_err(|_| {
                invalid_quantity(
                    "thermostat.friction_inverse_ps",
                    settings.friction_inverse_ps,
                    "Langevin friction must be positive and finite in inverse picoseconds",
                )
            })?;
            let temperature = Kelvin::new(settings.temperature_kelvin).map_err(|_| {
                invalid_quantity(
                    "thermostat.temperature_kelvin",
                    settings.temperature_kelvin,
                    "Langevin bath temperature must be non-negative and finite kelvin",
                )
            })?;
            Ok(ThermostatSettings::Langevin(LangevinSettings::new(
                temperature,
                friction,
            )))
        }
    }
}

fn thermostat_to_dto(settings: ThermostatSettings) -> Result<ThermostatDto, AdapterError> {
    match settings {
        ThermostatSettings::Off => Ok(ThermostatDto::Off),
        ThermostatSettings::Langevin(settings) => {
            // Convert explicitly back to the schema's ps^-1 unit rather than
            // serializing the internal fs^-1 representation. A runtime value
            // constructed directly in fs^-1 can be finite internally yet overflow
            // the ps^-1 representation; that conversion failure must be explicit.
            let friction_inverse_ps = settings.friction().as_per_ps();
            if !friction_inverse_ps.is_finite() || friction_inverse_ps <= 0.0 {
                return Err(invalid_quantity(
                    "thermostat.friction_inverse_ps",
                    friction_inverse_ps,
                    "internal fs^-1 friction must remain positive and finite after conversion to inverse picoseconds",
                ));
            }
            Ok(ThermostatDto::Langevin(LangevinSettingsDto {
                friction_inverse_ps,
                temperature_kelvin: settings.target_temperature().as_f64(),
            }))
        }
    }
}

fn bond_analysis_from_dto(
    dto: &crate::persistence::BondAnalysisSettingsDto,
) -> Result<(BondAnalysisMode, BondAnalysisThresholds), AdapterError> {
    let quantum_formation = BondOrder::new(dto.quantum_formation_threshold).map_err(|error| {
        domain_validation("settings.bond_analysis.quantum_formation_threshold", error)
    })?;
    let quantum_removal = BondOrder::new(dto.quantum_removal_threshold).map_err(|error| {
        domain_validation("settings.bond_analysis.quantum_removal_threshold", error)
    })?;
    let distance_formation =
        UnitlessRatio::new(dto.distance_formation_factor).map_err(|error| {
            domain_validation("settings.bond_analysis.distance_formation_factor", error)
        })?;
    let distance_removal = UnitlessRatio::new(dto.distance_removal_factor).map_err(|error| {
        domain_validation("settings.bond_analysis.distance_removal_factor", error)
    })?;
    let thresholds = BondAnalysisThresholds::new(
        quantum_formation,
        quantum_removal,
        distance_formation,
        distance_removal,
    )
    .map_err(|error| domain_validation("settings.bond_analysis", error))?;
    let mode = match dto.mode {
        BondAnalysisModeDto::Quantum => BondAnalysisMode::Quantum,
        BondAnalysisModeDto::Distance => BondAnalysisMode::DistanceFallback,
    };
    Ok((mode, thresholds))
}

fn bond_analysis_to_dto(session: &SessionState) -> crate::persistence::BondAnalysisSettingsDto {
    let thresholds = session.bond_analysis_thresholds();
    crate::persistence::BondAnalysisSettingsDto {
        mode: match session.bond_analysis_mode() {
            BondAnalysisMode::Quantum => BondAnalysisModeDto::Quantum,
            BondAnalysisMode::DistanceFallback => BondAnalysisModeDto::Distance,
        },
        quantum_formation_threshold: thresholds.quantum_formation_order().value(),
        quantum_removal_threshold: thresholds.quantum_removal_order().value(),
        distance_formation_factor: thresholds.distance_formation_ratio().value(),
        distance_removal_factor: thresholds.distance_removal_ratio().value(),
    }
}

fn display_cache_from_dto(
    cache: &BondAnalysisCacheDto,
) -> Result<DisplayConnectivityCache, AdapterError> {
    if cache.fingerprint_algorithm != FINGERPRINT_ALGORITHM {
        return Err(AdapterError::InvalidCache {
            path: "bond_analysis_cache.fingerprint_algorithm".to_owned(),
            reason: format!(
                "unknown fingerprint algorithm {:?}; expected {FINGERPRINT_ALGORITHM:?}",
                cache.fingerprint_algorithm
            ),
        });
    }

    let mut bonds = Vec::with_capacity(cache.bonds.len());
    for (index, cached) in cache.bonds.iter().enumerate() {
        let base = format!("bond_analysis_cache.bonds[{index}]");
        let atom_a: u64 = narrow_i64(cached.atom_a, format!("{base}.atom_a"), "u64 atom ID")?;
        let atom_b: u64 = narrow_i64(cached.atom_b, format!("{base}.atom_b"), "u64 atom ID")?;
        let atom_a = AtomId::new(atom_a)
            .map_err(|error| domain_validation(format!("{base}.atom_a"), error))?;
        let atom_b = AtomId::new(atom_b)
            .map_err(|error| domain_validation(format!("{base}.atom_b"), error))?;
        let endpoints = BondEndpoints::new(atom_a, atom_b)
            .map_err(|error| domain_validation(base.clone(), error))?;
        let bond = DisplayCachedBond::new(endpoints, cached.bond_order).map_err(|error| {
            AdapterError::InvalidCache {
                path: format!("{base}.bond_order"),
                reason: error.to_string(),
            }
        })?;
        bonds.push(bond);
    }

    DisplayConnectivityCache::new(cache.generation, bonds).map_err(|error| {
        AdapterError::InvalidCache {
            path: "bond_analysis_cache.bonds".to_owned(),
            reason: error.to_string(),
        }
    })
}

fn display_bond_to_dto(
    index: usize,
    bond: DisplayCachedBond,
) -> Result<CachedBondDto, AdapterError> {
    let base = format!("bond_analysis_cache.bonds[{index}]");
    Ok(CachedBondDto {
        atom_a: narrow_u64_to_i64(bond.endpoints().first().get(), format!("{base}.atom_a"))?,
        atom_b: narrow_u64_to_i64(bond.endpoints().second().get(), format!("{base}.atom_b"))?,
        bond_order: bond.bond_order(),
    })
}

fn precheck_integer_representability(dto: &SceneDto) -> Result<(), AdapterError> {
    let _: u64 = narrow_i64(dto.next_atom_id, "next_atom_id", "u64 atom-ID allocator")?;
    let _: u64 = narrow_i64(
        dto.electronic_state.total_electron_count,
        "electronic_state.total_electron_count",
        "u64 total electron count",
    )?;
    let _: u32 = narrow_i64(
        dto.electronic_state.total_multiplicity,
        "electronic_state.total_multiplicity",
        "u32 total multiplicity",
    )?;

    for (index, atom) in dto.atoms.iter().enumerate() {
        let base = format!("atoms[{index}]");
        let _: u64 = narrow_i64(atom.id, format!("{base}.id"), "u64 atom ID")?;
        let _: u16 = narrow_i64(
            atom.proton_count,
            format!("{base}.proton_count"),
            "u16 proton count",
        )?;
        let _: u16 = narrow_i64(
            atom.neutron_count,
            format!("{base}.neutron_count"),
            "u16 neutron count",
        )?;
        let _: u32 = narrow_i64(
            atom.input_electron_count,
            format!("{base}.input_electron_count"),
            "u32 configured input electron count",
        )?;
        let _: u32 = narrow_i64(
            atom.input_multiplicity,
            format!("{base}.input_multiplicity"),
            "u32 configured input multiplicity",
        )?;
    }

    if let Some(cache) = &dto.bond_analysis_cache {
        for (index, bond) in cache.bonds.iter().enumerate() {
            let base = format!("bond_analysis_cache.bonds[{index}]");
            let _: u64 = narrow_i64(bond.atom_a, format!("{base}.atom_a"), "u64 atom ID")?;
            let _: u64 = narrow_i64(bond.atom_b, format!("{base}.atom_b"), "u64 atom ID")?;
        }
    }
    Ok(())
}

fn narrow_i64<T>(
    value: i64,
    path: impl Into<String>,
    target: &'static str,
) -> Result<T, AdapterError>
where
    T: TryFrom<i64>,
{
    T::try_from(value).map_err(|_| AdapterError::IntegerNarrowing {
        path: path.into(),
        value: i128::from(value),
        target,
    })
}

fn narrow_u64_to_i64(value: u64, path: impl Into<String>) -> Result<i64, AdapterError> {
    i64::try_from(value).map_err(|_| AdapterError::IntegerNarrowing {
        path: path.into(),
        value: i128::from(value),
        target: "i64 persistence integer",
    })
}

fn invalid_quantity(
    path: impl Into<String>,
    value: f64,
    requirement: &'static str,
) -> AdapterError {
    AdapterError::InvalidQuantity {
        path: path.into(),
        value,
        requirement,
    }
}

fn domain_validation(path: impl Into<String>, source: DomainError) -> AdapterError {
    AdapterError::DomainValidation {
        path: path.into(),
        source,
    }
}
