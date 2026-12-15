//! Fixed-step simulation state and dynamics boundaries.
//!
//! This module contains backend-independent control and numerical integration
//! infrastructure only: explicit time units, playback state, fixed-step
//! scheduling, bounded backpressure, reproducible randomness, initial-velocity
//! sampling, finite-system kinetic-temperature diagnostics, velocity-Verlet
//! integration, exact Ornstein–Uhlenbeck thermostat updates, and numerical
//! validation types. It does not implement or fake a quantum backend,
//! electronic-structure forces, backend selection, or claims of predictive
//! validation.

pub mod control;
pub mod integrator;
pub mod kinetic_temperature;
pub mod langevin;
pub mod maxwell;
pub mod rng;
pub mod stability;
pub mod thermostat;
pub mod units;

pub use control::{
    AchievedSpeedMeasurement, AuthoritativeEditInvalidation, BacklogPolicy, BacklogPolicyError,
    BeginCalculationError, CalculationFailure, CalculationFailureKind, CalculationStatus,
    CalculationToken, CancelCalculationError, CommitStepError, DEFAULT_BACKLOG_CAPACITY,
    DEFAULT_REQUESTED_SPEED_RATIO, DEFAULT_TIMESTEP_FS, FailReadyCalculationError,
    FinishCalculationError, PlaybackState, ResumeError, RetryHeldStepError, SimulationController,
    SingleStepError, StepCommit, StepOrigin, StepWork, TickReport, Timestep,
    TimestepValidationError,
};
pub use integrator::{
    ANGSTROM_METERS, BOHR_ANGSTROMS, ELECTRONVOLT_JOULES,
    EV_PER_ANGSTROM_PER_U_TO_ANGSTROM_PER_FS_SQUARED, ForceEvaluation, GradientConversionError,
    HARTREE_ELECTRONVOLTS, HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM, IntegratedAtomState,
    IntegratedPosition, IntegrationError, IntegratorAtomInput, KeyedForce, KeyedGradient,
    METERS_PER_SECOND_SQUARED_TO_ANGSTROM_PER_FEMTOSECOND_SQUARED,
    keyed_gradient_hartree_per_bohr_to_force_ev_per_angstrom,
    keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom, velocity_verlet_finish,
    velocity_verlet_positions,
};
pub use kinetic_temperature::{
    CenterOfMassMotion, KELVIN_PER_U_ANGSTROM_SQUARED_PER_FEMTOSECOND_SQUARED,
    KineticTemperatureAtomInput, KineticTemperatureDiagnostics, KineticTemperatureError,
    instantaneous_kinetic_temperature,
};
pub use langevin::{
    LangevinIntegrationError, LangevinPositionStep, langevin_finish, langevin_positions,
    langevin_step, sample_langevin_noise_for_atoms,
};
pub use maxwell::{
    INITIAL_TEMPERATURE_KELVIN, MaxwellSamplingError, VelocityVectorAngstromPerFemtosecond,
    component_sigma_angstrom_per_fs, sample_initial_velocity_components,
    sample_velocity_components,
};
pub use rng::{RngStateError, XOSHIRO256_STAR_STAR_ALGORITHM, Xoshiro256StarStar};
pub use stability::{
    CartesianForceComponents, ForceValidationError, NonFiniteForcePolicy, NumericalStabilityPolicy,
    ValidatedForceBatch, validate_cartesian_forces_electronvolt_per_angstrom,
};
pub use thermostat::{
    DEFAULT_LANGEVIN_FRICTION_PER_PS, Friction, KeyedLangevinNoise,
    LANGEVIN_STANDARD_NORMAL_DRAWS_PER_ATOM, LangevinNoisePhase, LangevinSettings,
    OrnsteinUhlenbeckError, ThermostatAtomInput, ThermostatSettings,
    ornstein_uhlenbeck_velocity_update, sample_langevin_noise,
};
pub use units::{
    ANGSTROM_PER_FEMTOSECOND_TO_METERS_PER_SECOND, AtomicMass, BOLTZMANN_CONSTANT_J_PER_K,
    FEMTOSECONDS_PER_PICOSECOND, FEMTOSECONDS_PER_SECOND, Femtoseconds, Kelvin,
    METERS_PER_SECOND_TO_ANGSTROM_PER_FEMTOSECOND, QuantityError, SpeedRatio,
    UNIFIED_ATOMIC_MASS_UNIT_KG, wall_clock_to_simulation_fs,
};
