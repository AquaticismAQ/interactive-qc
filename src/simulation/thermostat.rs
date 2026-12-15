//! Langevin thermostat settings and the exact Ornstein–Uhlenbeck velocity kernel.
//!
//! The settings types describe target temperature and friction. The numerical
//! kernel in this module applies the exact velocity update of the
//! Ornstein–Uhlenbeck (OU) process over a caller-specified time interval:
//!
//! ```text
//! v' = c v + s ξ
//! c = exp(-γ τ)
//! σ = sqrt(k_B T / m)        (in Å/fs)
//! s = σ sqrt(1 - c²)
//! ```
//!
//! where each Cartesian component of `ξ` is an independent standard-normal
//! variate. The noise-scale factor is computed as `-expm1(-2 γ τ)` before the
//! square root, avoiding catastrophic cancellation for small `γ τ`.
//!
//! This module deliberately does not integrate positions and does not calculate
//! forces. The `O(dt/2)-VV(dt)-O(dt/2)` splitting that brackets velocity Verlet
//! with two half-interval OU updates lives in [`crate::simulation::langevin`].
//! Randomness is supplied as keyed input rather than generated inside the
//! update, so validation and replay semantics are explicit.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::domain::{AtomId, Velocity};
use crate::i18n::tr_args;
use crate::simulation::maxwell::{INITIAL_TEMPERATURE_KELVIN, component_sigma_angstrom_per_fs};
use crate::simulation::rng::Xoshiro256StarStar;
use crate::simulation::units::{AtomicMass, FEMTOSECONDS_PER_PICOSECOND, Kelvin, QuantityError};
use serde::{Deserialize, Serialize};

/// Binding default Langevin friction when the thermostat is enabled: 1 ps⁻¹.
pub const DEFAULT_LANGEVIN_FRICTION_PER_PS: f64 = 1.0;

/// Number of standard-normal variates consumed for each atom in one full
/// Langevin step: three pre-step components followed by three post-step
/// components.
pub const LANGEVIN_STANDARD_NORMAL_DRAWS_PER_ATOM: usize = 6;

/// Positive finite friction coefficient stored internally in fs⁻¹.
///
/// Construct with [`Friction::from_per_ps`] or [`Friction::from_per_fs`] so
/// the input unit is explicit.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Friction(f64);

impl Friction {
    /// Constructs friction from a value in inverse picoseconds (ps⁻¹).
    pub fn from_per_ps(value: f64) -> Result<Self, QuantityError> {
        validate_positive_finite(value)?;
        Self::from_per_fs_unchecked_conversion(value / FEMTOSECONDS_PER_PICOSECOND)
    }

    /// Constructs friction from a value in inverse femtoseconds (fs⁻¹).
    pub fn from_per_fs(value: f64) -> Result<Self, QuantityError> {
        validate_positive_finite(value)?;
        Ok(Self(value))
    }

    fn from_per_fs_unchecked_conversion(value: f64) -> Result<Self, QuantityError> {
        // The conversion is a division by a finite positive constant. Validate
        // again defensively in case this helper is changed in the future.
        validate_positive_finite(value)?;
        Ok(Self(value))
    }

    /// Returns friction in inverse picoseconds (ps⁻¹).
    pub const fn as_per_ps(self) -> f64 {
        self.0 * FEMTOSECONDS_PER_PICOSECOND
    }

    /// Returns friction in inverse femtoseconds (fs⁻¹).
    pub const fn as_per_fs(self) -> f64 {
        self.0
    }
}

impl<'de> serde::Deserialize<'de> for Friction {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value_per_fs = <f64 as Deserialize>::deserialize(deserializer)?;
        Self::from_per_fs(value_per_fs).map_err(serde::de::Error::custom)
    }
}

fn validate_positive_finite(value: f64) -> Result<(), QuantityError> {
    if !value.is_finite() {
        return Err(QuantityError::NonFinite);
    }
    if value <= 0.0 {
        return Err(QuantityError::NonPositive);
    }
    Ok(())
}

/// Parameters for Langevin dynamics when the thermostat is enabled.
///
/// These settings are used by the exact OU kernel in this module. They still do
/// not imply or fabricate a force backend.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LangevinSettings {
    #[serde(rename = "target_temperature_kelvin")]
    target_temperature: Kelvin,
    #[serde(rename = "friction_per_fs")]
    friction: Friction,
}

impl LangevinSettings {
    /// Constructs settings from already validated quantities.
    pub const fn new(target_temperature: Kelvin, friction: Friction) -> Self {
        Self {
            target_temperature,
            friction,
        }
    }

    /// Target temperature in kelvin.
    pub const fn target_temperature(self) -> Kelvin {
        self.target_temperature
    }

    /// Friction coefficient. Use [`Friction::as_per_ps`] or
    /// [`Friction::as_per_fs`] to select an explicit output unit.
    pub const fn friction(self) -> Friction {
        self.friction
    }
}

impl Default for LangevinSettings {
    /// Default enabled settings: 298.15 K and friction 1 ps⁻¹.
    fn default() -> Self {
        Self {
            target_temperature: Kelvin::new(INITIAL_TEMPERATURE_KELVIN)
                .expect("the binding initial temperature constant is valid"),
            friction: Friction::from_per_ps(DEFAULT_LANGEVIN_FRICTION_PER_PS)
                .expect("the binding default friction constant is valid"),
        }
    }
}

/// Thermostat selection for a scene.
///
/// The default is off, matching the binding implementation decision. The
/// Langevin variant stores the settings consumed by the numerical thermostat
/// kernel. Enabling the setting in an application is a separate integration
/// concern; this module never fabricates backend forces.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum ThermostatSettings {
    /// No thermostat is applied.
    #[default]
    Off,
    /// Langevin thermostat parameters for the exact OU velocity kernel.
    Langevin(LangevinSettings),
}

impl ThermostatSettings {
    /// Returns true when no thermostat is enabled.
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }

    /// Returns Langevin settings when enabled.
    pub const fn langevin(self) -> Option<LangevinSettings> {
        match self {
            Self::Off => None,
            Self::Langevin(settings) => Some(settings),
        }
    }
}

/// Which half of a full Langevin step a keyed noise vector belongs to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LangevinNoisePhase {
    /// Noise consumed by the OU half-step before velocity Verlet.
    PreStep,
    /// Noise consumed by the OU half-step after velocity Verlet.
    PostStep,
}

impl fmt::Display for LangevinNoisePhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PreStep => write!(f, "pre-step"),
            Self::PostStep => write!(f, "post-step"),
        }
    }
}

/// Six standard-normal noise components for one atom in one full Langevin step.
///
/// A noise record is input for one step only; reusing it for multiple steps
/// correlates what should be independent OU noise. The pre-step vector
/// `[x, y, z]` is consumed by the OU half-step before
/// velocity Verlet; the post-step vector is consumed after velocity Verlet.
/// Construction deliberately does not validate finiteness. Batch validation in
/// [`ornstein_uhlenbeck_velocity_update`] checks all six components in a
/// deterministic order and reports the phase and component index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyedLangevinNoise {
    atom_id: AtomId,
    pre_step_standard_normal: [f64; 3],
    post_step_standard_normal: [f64; 3],
}

impl KeyedLangevinNoise {
    /// Creates keyed standard-normal noise for one full Langevin step.
    pub const fn new(
        atom_id: AtomId,
        pre_step_standard_normal: [f64; 3],
        post_step_standard_normal: [f64; 3],
    ) -> Self {
        Self {
            atom_id,
            pre_step_standard_normal,
            post_step_standard_normal,
        }
    }

    /// Stable atom identifier.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// Standard-normal components `[x, y, z]` for the pre-Verlet OU half-step.
    pub const fn pre_step_standard_normal(self) -> [f64; 3] {
        self.pre_step_standard_normal
    }

    /// Standard-normal components `[x, y, z]` for the post-Verlet OU half-step.
    pub const fn post_step_standard_normal(self) -> [f64; 3] {
        self.post_step_standard_normal
    }

    /// Standard-normal components for the requested phase.
    pub const fn components_for_phase(self, phase: LangevinNoisePhase) -> [f64; 3] {
        match phase {
            LangevinNoisePhase::PreStep => self.pre_step_standard_normal,
            LangevinNoisePhase::PostStep => self.post_step_standard_normal,
        }
    }
}

/// Velocity and mass state needed by the exact OU thermostat kernel.
///
/// Positions are intentionally absent because the OU update is velocity-only.
/// Mass is stored as a raw scalar, following [`crate::simulation::integrator`],
/// so batch validation can report the stable atom ID for non-positive or
/// non-finite values. The mass is the neutral atomic mass in unified atomic
/// mass units appropriate for classical translational motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermostatAtomInput {
    atom_id: AtomId,
    velocity: Velocity,
    mass_atomic_mass_units: f64,
}

impl ThermostatAtomInput {
    /// Creates a thermostat input record. Mass validation is deferred to the
    /// batch update so errors can be reported together with the atom ID.
    pub const fn from_raw_parts(
        atom_id: AtomId,
        velocity: Velocity,
        mass_atomic_mass_units: f64,
    ) -> Self {
        Self {
            atom_id,
            velocity,
            mass_atomic_mass_units,
        }
    }

    /// Stable atom identifier.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// Velocity in Å/fs.
    pub const fn velocity(self) -> Velocity {
        self.velocity
    }

    /// Explicit mass in unified atomic mass units.
    pub const fn mass_atomic_mass_units(self) -> f64 {
        self.mass_atomic_mass_units
    }
}

/// Validation or numerical failure during exact OU thermostat operations.
#[derive(Clone, Debug, PartialEq)]
pub enum OrnsteinUhlenbeckError {
    /// The OU time interval was NaN or infinite.
    NonFiniteInterval {
        /// Rejected interval in femtoseconds.
        value: f64,
    },

    /// The OU time interval was zero or negative.
    NonPositiveInterval {
        /// Rejected interval in femtoseconds.
        value: f64,
    },

    /// An atom mass was NaN or infinite.
    NonFiniteMass {
        /// Stable atom whose mass was invalid.
        atom_id: AtomId,
        /// Rejected mass in unified atomic mass units.
        value: f64,
    },

    /// An atom mass was zero or negative.
    NonPositiveMass {
        /// Stable atom whose mass was invalid.
        atom_id: AtomId,
        /// Rejected mass in unified atomic mass units.
        value: f64,
    },

    /// The atom batch contained the same stable ID twice.
    DuplicateInputAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },

    /// An input velocity component was not finite. Domain velocities already
    /// enforce finiteness, so this is a defensive invariant check.
    NonFiniteInputVelocityComponent {
        /// Stable atom whose velocity was invalid.
        atom_id: AtomId,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
        /// Rejected velocity component in Å/fs.
        value: f64,
    },

    /// The keyed noise batch had the wrong number of records.
    NoiseCountMismatch {
        /// Expected atom/noise-record count.
        expected: usize,
        /// Actual noise-record count supplied.
        actual: usize,
    },

    /// The keyed noise batch contained the same stable atom ID twice.
    DuplicateNoiseAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },

    /// A standard-normal noise component was NaN or infinite.
    NonFiniteNoiseComponent {
        /// Stable atom whose noise was invalid.
        atom_id: AtomId,
        /// Whether the invalid component was pre-step or post-step noise.
        phase: LangevinNoisePhase,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
        /// Rejected standard-normal component.
        value: f64,
    },

    /// Noise was supplied for an atom absent from the thermostat input batch.
    UnexpectedNoiseAtomId {
        /// Unknown atom ID.
        atom_id: AtomId,
    },

    /// No noise record was supplied for an input atom.
    MissingNoiseAtomId {
        /// Atom ID without noise.
        atom_id: AtomId,
    },

    /// The equilibrium width `sqrt(k_B T / m)` was zero or non-finite for a
    /// positive temperature, or otherwise could not be represented usefully.
    UnrepresentableEquilibriumVelocityWidth {
        /// Stable atom whose equilibrium width failed.
        atom_id: AtomId,
    },

    /// The OU decay coefficient was not finite.
    NonFiniteDecayCoefficient {
        /// Stable atom whose coefficient failed.
        atom_id: AtomId,
    },

    /// The OU noise scale was not finite.
    NonFiniteNoiseScale {
        /// Stable atom whose coefficient failed.
        atom_id: AtomId,
    },

    /// Damping, random scaling, or addition overflowed or otherwise became
    /// non-finite while calculating an updated velocity component.
    NonFiniteUpdatedVelocityComponent {
        /// Stable atom whose velocity calculation failed.
        atom_id: AtomId,
        /// Whether the failing update was pre-step or post-step.
        phase: LangevinNoisePhase,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },

    /// The domain velocity constructor rejected a calculated velocity. This is
    /// unreachable when all component arithmetic checks succeed, but the error
    /// is still mapped explicitly rather than panic.
    VelocityConstructionRejected {
        /// Stable atom whose calculated velocity could not be represented.
        atom_id: AtomId,
    },
}

impl fmt::Display for OrnsteinUhlenbeckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NonFiniteInterval { value } => tr_args(
                "simulation-error-ou-interval-must-be-finite",
                &crate::i18n_args!(
                    "algorithm" => "Ornstein-Uhlenbeck",
                    "value" => value.to_string(),
                    "time-unit" => "fs",
                ),
            ),
            Self::NonPositiveInterval { value } => tr_args(
                "simulation-error-ou-interval-must-be-positive",
                &crate::i18n_args!(
                    "algorithm" => "Ornstein-Uhlenbeck",
                    "value" => value.to_string(),
                    "time-unit" => "fs",
                ),
            ),
            Self::NonFiniteMass { atom_id, value } => tr_args(
                "simulation-error-atom-mass-must-be-finite",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "value" => value.to_string(),
                    "mass-unit" => "u",
                ),
            ),
            Self::NonPositiveMass { atom_id, value } => tr_args(
                "simulation-error-atom-mass-must-be-positive",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "value" => value.to_string(),
                    "mass-unit" => "u",
                ),
            ),
            Self::DuplicateInputAtomId { atom_id } => tr_args(
                "simulation-error-duplicate-input-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::NonFiniteInputVelocityComponent {
                atom_id,
                component_index,
                value,
            } => tr_args(
                "simulation-error-ou-input-velocity-component-must-be-finite",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                    "value" => value.to_string(),
                    "velocity-unit" => "Å/fs",
                ),
            ),
            Self::NoiseCountMismatch { expected, actual } => tr_args(
                "simulation-error-langevin-noise-count-mismatch",
                &crate::i18n_args!(
                    "algorithm" => "Langevin",
                    "actual" => actual.to_string(),
                    "expected" => expected.to_string(),
                ),
            ),
            Self::DuplicateNoiseAtomId { atom_id } => tr_args(
                "simulation-error-duplicate-langevin-noise-atom-id",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "algorithm" => "Langevin",
                ),
            ),
            Self::NonFiniteNoiseComponent {
                atom_id,
                phase,
                component_index,
                value,
            } => tr_args(
                "simulation-error-langevin-noise-component-must-be-finite",
                &crate::i18n_args!(
                    "phase" => phase.to_string(),
                    "algorithm" => "Langevin",
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                    "value" => value.to_string(),
                ),
            ),
            Self::UnexpectedNoiseAtomId { atom_id } => tr_args(
                "simulation-error-unexpected-langevin-noise-atom-id",
                &crate::i18n_args!(
                    "algorithm" => "Langevin",
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::MissingNoiseAtomId { atom_id } => tr_args(
                "simulation-error-missing-langevin-noise-atom-id",
                &crate::i18n_args!(
                    "algorithm" => "Langevin",
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::UnrepresentableEquilibriumVelocityWidth { atom_id } => tr_args(
                "simulation-error-ou-equilibrium-velocity-width-unrepresentable",
                &crate::i18n_args!(
                    "algorithm" => "Ornstein-Uhlenbeck",
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::NonFiniteDecayCoefficient { atom_id } => tr_args(
                "simulation-error-ou-decay-coefficient-non-finite",
                &crate::i18n_args!(
                    "algorithm" => "Ornstein-Uhlenbeck",
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::NonFiniteNoiseScale { atom_id } => tr_args(
                "simulation-error-ou-noise-scale-non-finite",
                &crate::i18n_args!(
                    "algorithm" => "Ornstein-Uhlenbeck",
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::NonFiniteUpdatedVelocityComponent {
                atom_id,
                phase,
                component_index,
            } => tr_args(
                "simulation-error-ou-updated-velocity-component-non-finite",
                &crate::i18n_args!(
                    "phase" => phase.to_string(),
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::VelocityConstructionRejected { atom_id } => tr_args(
                "simulation-error-ou-velocity-construction-rejected",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for OrnsteinUhlenbeckError {}

/// Samples keyed pre/post Langevin noise in stable atom-ID order.
///
/// The input IDs are first sorted by their stable `AtomId` ordering. Thus the
/// random stream assignment does not depend on the caller's slice ordering. For
/// each atom, exactly six fresh standard-normal draws are consumed in this
/// fixed order:
///
/// ```text
/// pre x, pre y, pre z, post x, post y, post z
/// ```
///
/// No randomness is consumed if a duplicate input ID is detected. An empty ID
/// slice is valid, produces an empty batch, and consumes no randomness. The
/// returned vector is in stable atom-ID order. Application of the noise is
/// keyed, so its slice order is irrelevant to the update function.
pub fn sample_langevin_noise(
    atom_ids: &[AtomId],
    rng: &mut Xoshiro256StarStar,
) -> Result<Vec<KeyedLangevinNoise>, OrnsteinUhlenbeckError> {
    let mut ordered_atom_ids = atom_ids.to_vec();
    ordered_atom_ids.sort_unstable();
    for pair in ordered_atom_ids.windows(2) {
        if pair[0] == pair[1] {
            return Err(OrnsteinUhlenbeckError::DuplicateInputAtomId { atom_id: pair[0] });
        }
    }

    let mut noise = Vec::with_capacity(ordered_atom_ids.len());
    for atom_id in ordered_atom_ids {
        // Deliberately write out all six draws so the component order cannot be
        // changed accidentally by array construction or iterator reordering.
        let pre_x = rng.standard_normal();
        let pre_y = rng.standard_normal();
        let pre_z = rng.standard_normal();
        let post_x = rng.standard_normal();
        let post_y = rng.standard_normal();
        let post_z = rng.standard_normal();
        noise.push(KeyedLangevinNoise::new(
            atom_id,
            [pre_x, pre_y, pre_z],
            [post_x, post_y, post_z],
        ));
    }
    Ok(noise)
}

#[derive(Clone, Copy, Debug)]
struct OrnsteinUhlenbeckCoefficients {
    decay_coefficient: f64,
    noise_scale_angstrom_per_fs: f64,
}

fn require_finite(
    value: f64,
    make_error: impl FnOnce() -> OrnsteinUhlenbeckError,
) -> Result<f64, OrnsteinUhlenbeckError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(make_error())
    }
}

fn validate_interval(interval_fs: f64) -> Result<f64, OrnsteinUhlenbeckError> {
    if !interval_fs.is_finite() {
        return Err(OrnsteinUhlenbeckError::NonFiniteInterval { value: interval_fs });
    }
    if interval_fs <= 0.0 {
        return Err(OrnsteinUhlenbeckError::NonPositiveInterval { value: interval_fs });
    }
    Ok(interval_fs)
}

fn validated_mass(
    atom_id: AtomId,
    mass_atomic_mass_units: f64,
) -> Result<AtomicMass, OrnsteinUhlenbeckError> {
    AtomicMass::new(mass_atomic_mass_units).map_err(|error| match error {
        QuantityError::NonFinite => OrnsteinUhlenbeckError::NonFiniteMass {
            atom_id,
            value: mass_atomic_mass_units,
        },
        QuantityError::Negative | QuantityError::NonPositive => {
            OrnsteinUhlenbeckError::NonPositiveMass {
                atom_id,
                value: mass_atomic_mass_units,
            }
        }
    })
}

fn velocity_components(velocity: Velocity) -> [f64; 3] {
    [
        velocity.x().value(),
        velocity.y().value(),
        velocity.z().value(),
    ]
}

fn validate_atom_batch(
    atoms: &[ThermostatAtomInput],
) -> Result<BTreeSet<AtomId>, OrnsteinUhlenbeckError> {
    let mut atom_ids = BTreeSet::new();
    for atom in atoms {
        let _ = validated_mass(atom.atom_id, atom.mass_atomic_mass_units)?;
        for (component_index, value) in velocity_components(atom.velocity)
            .iter()
            .copied()
            .enumerate()
        {
            if !value.is_finite() {
                return Err(OrnsteinUhlenbeckError::NonFiniteInputVelocityComponent {
                    atom_id: atom.atom_id,
                    component_index,
                    value,
                });
            }
        }
        if !atom_ids.insert(atom.atom_id) {
            return Err(OrnsteinUhlenbeckError::DuplicateInputAtomId {
                atom_id: atom.atom_id,
            });
        }
    }
    Ok(atom_ids)
}

fn validate_keyed_noise(
    noise: &[KeyedLangevinNoise],
    atom_ids: &BTreeSet<AtomId>,
) -> Result<BTreeMap<AtomId, KeyedLangevinNoise>, OrnsteinUhlenbeckError> {
    if noise.len() != atom_ids.len() {
        return Err(OrnsteinUhlenbeckError::NoiseCountMismatch {
            expected: atom_ids.len(),
            actual: noise.len(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for keyed_noise in noise {
        if !seen_ids.insert(keyed_noise.atom_id) {
            return Err(OrnsteinUhlenbeckError::DuplicateNoiseAtomId {
                atom_id: keyed_noise.atom_id,
            });
        }
    }

    for keyed_noise in noise {
        for phase in [LangevinNoisePhase::PreStep, LangevinNoisePhase::PostStep] {
            for (component_index, value) in keyed_noise
                .components_for_phase(phase)
                .iter()
                .copied()
                .enumerate()
            {
                if !value.is_finite() {
                    return Err(OrnsteinUhlenbeckError::NonFiniteNoiseComponent {
                        atom_id: keyed_noise.atom_id,
                        phase,
                        component_index,
                        value,
                    });
                }
            }
        }
    }

    for keyed_noise in noise {
        if !atom_ids.contains(&keyed_noise.atom_id) {
            return Err(OrnsteinUhlenbeckError::UnexpectedNoiseAtomId {
                atom_id: keyed_noise.atom_id,
            });
        }
    }

    let mut noise_by_atom = BTreeMap::new();
    for keyed_noise in noise {
        let previous = noise_by_atom.insert(keyed_noise.atom_id, *keyed_noise);
        debug_assert!(previous.is_none(), "duplicate IDs were rejected above");
    }

    for atom_id in atom_ids {
        if !noise_by_atom.contains_key(atom_id) {
            return Err(OrnsteinUhlenbeckError::MissingNoiseAtomId { atom_id: *atom_id });
        }
    }

    Ok(noise_by_atom)
}

fn coefficients(
    settings: LangevinSettings,
    neutral_atomic_mass: AtomicMass,
    interval_fs: f64,
    atom_id: AtomId,
) -> Result<OrnsteinUhlenbeckCoefficients, OrnsteinUhlenbeckError> {
    let gamma_dt = settings.friction().as_per_fs() * interval_fs;

    // For finite positive inputs, gamma_dt is either finite or +inf because of
    // multiplication overflow. The +inf limiting case is meaningful for the OU
    // update: exp(-inf) is zero and -expm1(-inf) is one. The coefficients
    // themselves are still required to be finite below.
    let decay_coefficient = (-gamma_dt).exp();
    if !decay_coefficient.is_finite() {
        return Err(OrnsteinUhlenbeckError::NonFiniteDecayCoefficient { atom_id });
    }

    let equilibrium_sigma_angstrom_per_fs =
        component_sigma_angstrom_per_fs(neutral_atomic_mass, settings.target_temperature())
            .map_err(
                |_| OrnsteinUhlenbeckError::UnrepresentableEquilibriumVelocityWidth { atom_id },
            )?;

    // 1 - c^2 = 1 - exp(-2 gamma_dt) = -expm1(-2 gamma_dt).
    // Forming 1 - c*c directly loses all precision when gamma_dt is small. The
    // exp_m1 form remains accurate down to the smallest representable positive
    // reduced damping and has the correct large-gamma_dt limit of one.
    let one_minus_decay_squared = -(-2.0 * gamma_dt).exp_m1();
    let noise_scale_angstrom_per_fs =
        equilibrium_sigma_angstrom_per_fs * one_minus_decay_squared.sqrt();
    if !noise_scale_angstrom_per_fs.is_finite() {
        return Err(OrnsteinUhlenbeckError::NonFiniteNoiseScale { atom_id });
    }

    Ok(OrnsteinUhlenbeckCoefficients {
        decay_coefficient,
        noise_scale_angstrom_per_fs,
    })
}

fn updated_velocity_component(
    initial_velocity: f64,
    standard_normal: f64,
    coefficients: OrnsteinUhlenbeckCoefficients,
    atom_id: AtomId,
    phase: LangevinNoisePhase,
    component_index: usize,
) -> Result<f64, OrnsteinUhlenbeckError> {
    // Fixed operation order: damping multiplication, noise multiplication,
    // then addition. Every result is checked before the next arithmetic step.
    let damped_velocity =
        require_finite(coefficients.decay_coefficient * initial_velocity, || {
            OrnsteinUhlenbeckError::NonFiniteUpdatedVelocityComponent {
                atom_id,
                phase,
                component_index,
            }
        })?;
    let random_velocity = require_finite(
        coefficients.noise_scale_angstrom_per_fs * standard_normal,
        || OrnsteinUhlenbeckError::NonFiniteUpdatedVelocityComponent {
            atom_id,
            phase,
            component_index,
        },
    )?;
    require_finite(damped_velocity + random_velocity, || {
        OrnsteinUhlenbeckError::NonFiniteUpdatedVelocityComponent {
            atom_id,
            phase,
            component_index,
        }
    })
}

fn construct_velocity(
    atom_id: AtomId,
    components: [f64; 3],
) -> Result<Velocity, OrnsteinUhlenbeckError> {
    Velocity::new(components[0], components[1], components[2])
        .map_err(|_| OrnsteinUhlenbeckError::VelocityConstructionRejected { atom_id })
}

/// Applies one exact Ornstein–Uhlenbeck velocity update over `interval_fs`.
///
/// For every atom and Cartesian component, the update is
/// `v' = c v + s ξ` with `c = exp(-γ interval)` and
/// `s = sqrt(k_B T / m) sqrt(1 - c²)`. The noise component is selected from
/// `noise` according to `phase`; passing [`LangevinNoisePhase::PreStep`] or
/// [`LangevinNoisePhase::PostStep`] does not change the length of the interval,
/// it only selects which keyed vector is consumed conceptually.
///
/// The returned vector follows the input `atoms` order. The keyed noise batch
/// must contain exactly the same atom IDs as `atoms`, but its slice order is
/// irrelevant. Empty atom and noise batches form a valid zero-atom update.
///
/// Validation order is interval, atom masses/velocity finiteness/duplicate IDs,
/// noise count, duplicate noise IDs, noise-component finiteness, unknown noise
/// IDs, and missing noise IDs. No partially updated output batch is produced.
pub fn ornstein_uhlenbeck_velocity_update(
    atoms: &[ThermostatAtomInput],
    interval_fs: f64,
    settings: LangevinSettings,
    noise: &[KeyedLangevinNoise],
    phase: LangevinNoisePhase,
) -> Result<Vec<ThermostatAtomInput>, OrnsteinUhlenbeckError> {
    let interval_fs = validate_interval(interval_fs)?;
    let atom_ids = validate_atom_batch(atoms)?;
    let noise_by_atom = validate_keyed_noise(noise, &atom_ids)?;

    let mut updated_atoms = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let mass = validated_mass(atom.atom_id, atom.mass_atomic_mass_units)?;
        let coefficients = coefficients(settings, mass, interval_fs, atom.atom_id)?;
        let keyed_noise = noise_by_atom.get(&atom.atom_id).copied().ok_or(
            OrnsteinUhlenbeckError::MissingNoiseAtomId {
                atom_id: atom.atom_id,
            },
        )?;
        let noise_components = keyed_noise.components_for_phase(phase);
        let initial_velocity = velocity_components(atom.velocity);
        let mut updated_velocity = [0.0; 3];
        for (component_index, output) in updated_velocity.iter_mut().enumerate() {
            *output = updated_velocity_component(
                initial_velocity[component_index],
                noise_components[component_index],
                coefficients,
                atom.atom_id,
                phase,
                component_index,
            )?;
        }

        updated_atoms.push(ThermostatAtomInput::from_raw_parts(
            atom.atom_id,
            construct_velocity(atom.atom_id, updated_velocity)?,
            atom.mass_atomic_mass_units,
        ));
    }

    Ok(updated_atoms)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom_id(raw_id: u64) -> AtomId {
        AtomId::new(raw_id).expect("test IDs are nonzero")
    }

    fn velocity(components: [f64; 3]) -> Velocity {
        Velocity::new(components[0], components[1], components[2])
            .expect("test velocities are finite")
    }

    fn thermostat_atom(
        raw_id: u64,
        velocity_components: [f64; 3],
        mass_atomic_mass_units: f64,
    ) -> ThermostatAtomInput {
        ThermostatAtomInput::from_raw_parts(
            atom_id(raw_id),
            velocity(velocity_components),
            mass_atomic_mass_units,
        )
    }

    fn zero_noise(raw_id: u64) -> KeyedLangevinNoise {
        KeyedLangevinNoise::new(atom_id(raw_id), [0.0; 3], [0.0; 3])
    }

    fn velocity_array(domain_velocity: Velocity) -> [f64; 3] {
        [
            domain_velocity.x().value(),
            domain_velocity.y().value(),
            domain_velocity.z().value(),
        ]
    }

    fn settings(temperature_kelvin: f64, friction_per_fs: f64) -> LangevinSettings {
        LangevinSettings::new(
            Kelvin::new(temperature_kelvin).expect("test temperature is valid"),
            Friction::from_per_fs(friction_per_fs).expect("test friction is valid"),
        )
    }

    fn stable_noise_scale(
        temperature_kelvin: f64,
        mass_atomic_mass_units: f64,
        friction_per_fs: f64,
        interval_fs: f64,
    ) -> f64 {
        let sigma = component_sigma_angstrom_per_fs(
            AtomicMass::new(mass_atomic_mass_units).expect("test mass is valid"),
            Kelvin::new(temperature_kelvin).expect("test temperature is valid"),
        )
        .expect("test width is representable");
        let gamma_dt = friction_per_fs * interval_fs;
        sigma * (-(-2.0 * gamma_dt).exp_m1()).sqrt()
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }

    #[test]
    fn thermostat_is_off_by_default() {
        assert_eq!(ThermostatSettings::default(), ThermostatSettings::Off);
        assert!(ThermostatSettings::default().is_off());
        assert_eq!(ThermostatSettings::default().langevin(), None);
    }

    #[test]
    fn enabled_langevin_defaults_to_298_15_k_and_one_inverse_picosecond() {
        let settings = LangevinSettings::default();

        assert_eq!(
            settings.target_temperature().as_f64(),
            INITIAL_TEMPERATURE_KELVIN
        );
        assert!((settings.friction().as_per_ps() - 1.0).abs() < 1.0e-15);
        assert!((settings.friction().as_per_fs() - 0.001).abs() < 1.0e-15);
    }

    #[test]
    fn friction_unit_conversions_are_explicit_and_round_trip() {
        let friction = Friction::from_per_ps(2.5).unwrap();
        assert!((friction.as_per_fs() - 0.0025).abs() < 1.0e-15);

        let round_trip = Friction::from_per_fs(friction.as_per_fs()).unwrap();
        assert!((round_trip.as_per_ps() - 2.5).abs() < 1.0e-14);
    }

    #[test]
    fn invalid_friction_is_rejected() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(Friction::from_per_ps(value).is_err(), "accepted {value}");
            assert!(Friction::from_per_fs(value).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn thermostat_settings_serialize_and_validate_on_deserialize() {
        let settings = ThermostatSettings::Langevin(LangevinSettings::default());
        let encoded = serde_json::to_string(&settings).unwrap();
        assert!(encoded.contains("target_temperature_kelvin"));
        assert!(encoded.contains("friction_per_fs"));
        let decoded: ThermostatSettings = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, settings);

        let invalid_friction =
            r#"{"Langevin":{"target_temperature_kelvin":298.15,"friction_per_fs":0.0}}"#;
        assert!(serde_json::from_str::<ThermostatSettings>(invalid_friction).is_err());
    }

    #[test]
    fn noise_sampling_is_deterministic_uses_stable_id_order_and_six_draws_per_atom() {
        let unordered_ids = vec![atom_id(9), atom_id(2), atom_id(7)];
        let mut rng = Xoshiro256StarStar::seed_from_u64(42);
        let sampled = sample_langevin_noise(&unordered_ids, &mut rng).unwrap();

        assert_eq!(
            sampled
                .iter()
                .map(|noise| noise.atom_id())
                .collect::<Vec<_>>(),
            vec![atom_id(2), atom_id(7), atom_id(9)]
        );

        let mut expected_rng = Xoshiro256StarStar::seed_from_u64(42);
        for expected_id in [2_u64, 7, 9] {
            let pre_x = expected_rng.standard_normal();
            let pre_y = expected_rng.standard_normal();
            let pre_z = expected_rng.standard_normal();
            let post_x = expected_rng.standard_normal();
            let post_y = expected_rng.standard_normal();
            let post_z = expected_rng.standard_normal();
            let record = sampled
                .iter()
                .find(|noise| noise.atom_id() == atom_id(expected_id))
                .expect("sampled batch contains every atom");
            assert_eq!(record.pre_step_standard_normal(), [pre_x, pre_y, pre_z]);
            assert_eq!(record.post_step_standard_normal(), [post_x, post_y, post_z]);
        }

        // Matching the manually advanced state proves that sampling consumed
        // exactly the documented six standard-normal calls per atom, no more
        // and no fewer (apart from the negligible zero-uniform redraw behavior
        // inside standard_normal itself, which the manual sequence shares).
        assert_eq!(rng.state(), expected_rng.state());

        let mut replay_rng = Xoshiro256StarStar::seed_from_u64(42);
        let replayed = sample_langevin_noise(&unordered_ids, &mut replay_rng).unwrap();
        assert_eq!(sampled, replayed);
        assert_eq!(rng.state(), replay_rng.state());

        // Because the canonical sampling order is stable atom-ID order, a
        // permutation of the input IDs does not permute random-stream assignment.
        let ordered_ids = vec![atom_id(2), atom_id(7), atom_id(9)];
        let mut permutation_rng = Xoshiro256StarStar::seed_from_u64(42);
        let permuted = sample_langevin_noise(&ordered_ids, &mut permutation_rng).unwrap();
        assert_eq!(sampled, permuted);
    }

    #[test]
    fn noise_sampling_rejects_duplicate_ids_before_consuming_randomness() {
        let ids = vec![atom_id(2), atom_id(2)];
        let mut rng = Xoshiro256StarStar::seed_from_u64(7);
        let state_before = rng.state();

        assert_eq!(
            sample_langevin_noise(&ids, &mut rng).unwrap_err(),
            OrnsteinUhlenbeckError::DuplicateInputAtomId {
                atom_id: atom_id(2)
            }
        );
        assert_eq!(rng.state(), state_before);
    }

    #[test]
    fn small_gamma_dt_uses_stable_exp_m1_noise_scale() {
        let temperature = 300.0;
        let mass = 12.0;
        let friction_per_fs = 1.0e-6;
        let interval = 1.0e-12;
        let gamma_dt: f64 = friction_per_fs * interval;
        assert!(gamma_dt < 1.0e-17);

        // At this reduced damping exp(-gamma_dt) rounds to exactly one, so the
        // naive 1-c^2 expression loses the entire noise scale. The exp_m1 form
        // remains positive and proportional to sqrt(2 gamma_dt).
        assert_eq!((-gamma_dt).exp(), 1.0);
        let stable_scale = stable_noise_scale(temperature, mass, friction_per_fs, interval);
        assert!(stable_scale > 0.0);

        let atoms = vec![thermostat_atom(1, [0.0, 0.0, 0.0], mass)];
        let noise = vec![KeyedLangevinNoise::new(
            atom_id(1),
            [1.0, 0.0, 0.0],
            [0.0; 3],
        )];
        let updated = ornstein_uhlenbeck_velocity_update(
            &atoms,
            interval,
            settings(temperature, friction_per_fs),
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap();

        assert_close(
            velocity_array(updated[0].velocity())[0],
            stable_scale,
            stable_scale * 1.0e-14,
        );

        let expected_decay = (-gamma_dt).exp();
        assert_eq!(expected_decay, 1.0);
    }

    #[test]
    fn small_gamma_dt_damps_velocity_by_exponential_coefficient() {
        let temperature = 300.0;
        let mass = 12.0;
        let friction_per_fs = 0.001;
        let interval = 0.25;
        let gamma_dt: f64 = friction_per_fs * interval;
        let initial = [0.1, -0.2, 0.3];
        let atoms = vec![thermostat_atom(1, initial, mass)];
        let noise = vec![zero_noise(1)];

        let updated = ornstein_uhlenbeck_velocity_update(
            &atoms,
            interval,
            settings(temperature, friction_per_fs),
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap();
        let actual = velocity_array(updated[0].velocity());
        let expected_decay = (-gamma_dt).exp();
        for component in 0..3 {
            assert_close(
                actual[component],
                expected_decay * initial[component],
                2.0e-15,
            );
        }
    }

    #[test]
    fn large_gamma_dt_saturates_to_equilibrium_noise() {
        let temperature = 300.0;
        let mass = 12.0;
        let friction_per_fs = 1.0e6;
        let interval = 0.5;
        let gamma_dt: f64 = friction_per_fs * interval;
        assert!((-gamma_dt).exp() == 0.0);

        let atoms = vec![thermostat_atom(1, [100.0, -100.0, 25.0], mass)];
        let standard_normal = [1.0, -2.0, 0.5];
        let noise = vec![KeyedLangevinNoise::new(
            atom_id(1),
            standard_normal,
            [0.0; 3],
        )];
        let updated = ornstein_uhlenbeck_velocity_update(
            &atoms,
            interval,
            settings(temperature, friction_per_fs),
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap();

        let sigma = component_sigma_angstrom_per_fs(
            AtomicMass::new(mass).unwrap(),
            Kelvin::new(temperature).unwrap(),
        )
        .unwrap();
        let actual = velocity_array(updated[0].velocity());
        for component in 0..3 {
            assert_close(
                actual[component],
                sigma * standard_normal[component],
                sigma * 1.0e-14,
            );
        }
    }

    #[test]
    fn overflowed_large_gamma_dt_product_uses_saturated_damping_limit() {
        // gamma and the interval are finite, but their product overflows to
        // +inf. The OU coefficients have a well-defined limiting value there:
        // complete decorrelation (c=0) and full equilibrium noise width (s=sigma).
        let temperature = 300.0;
        let mass = 12.0;
        let friction_per_fs = f64::MAX;
        let interval = 2.0;
        assert_eq!(friction_per_fs * interval, f64::INFINITY);

        let atoms = vec![thermostat_atom(1, [1.0e100, -1.0e100, 0.0], mass)];
        let noise = vec![KeyedLangevinNoise::new(
            atom_id(1),
            [1.0, -1.0, 0.5],
            [0.0; 3],
        )];
        let updated = ornstein_uhlenbeck_velocity_update(
            &atoms,
            interval,
            settings(temperature, friction_per_fs),
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap();

        let sigma = component_sigma_angstrom_per_fs(
            AtomicMass::new(mass).unwrap(),
            Kelvin::new(temperature).unwrap(),
        )
        .unwrap();
        let actual = velocity_array(updated[0].velocity());
        assert_close(actual[0], sigma, sigma * 1.0e-14);
        assert_close(actual[1], -sigma, sigma * 1.0e-14);
        assert_close(actual[2], 0.5 * sigma, sigma * 1.0e-14);
    }

    #[test]
    fn zero_temperature_produces_zero_noise_scale_but_preserves_damping() {
        let friction_per_fs = 0.001;
        let interval = 0.5;
        let initial = [0.2, -0.1, 0.05];
        let atoms = vec![thermostat_atom(1, initial, 12.0)];
        let noise = vec![KeyedLangevinNoise::new(
            atom_id(1),
            [1.0e4, -1.0e4, 3.0],
            [0.0; 3],
        )];

        let updated = ornstein_uhlenbeck_velocity_update(
            &atoms,
            interval,
            settings(0.0, friction_per_fs),
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap();
        let expected_decay = (-friction_per_fs * interval).exp();
        let actual = velocity_array(updated[0].velocity());
        for component in 0..3 {
            assert_close(
                actual[component],
                expected_decay * initial[component],
                2.0e-15,
            );
        }
    }

    #[test]
    fn keyed_noise_order_is_irrelevant_but_output_follows_atom_order() {
        let interval = 0.5;
        let thermostat_settings = settings(300.0, 0.001);
        let atoms = vec![
            thermostat_atom(2, [0.0, 0.0, 0.0], 12.0),
            thermostat_atom(1, [0.0, 0.0, 0.0], 12.0),
        ];
        let noise = vec![
            KeyedLangevinNoise::new(atom_id(1), [1.0, 0.0, 0.0], [0.0; 3]),
            KeyedLangevinNoise::new(atom_id(2), [2.0, 0.0, 0.0], [0.0; 3]),
        ];

        let updated = ornstein_uhlenbeck_velocity_update(
            &atoms,
            interval,
            thermostat_settings,
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap();

        assert_eq!(updated[0].atom_id(), atom_id(2));
        assert_eq!(updated[1].atom_id(), atom_id(1));
        let atom2_x = velocity_array(updated[0].velocity())[0];
        let atom1_x = velocity_array(updated[1].velocity())[0];
        assert_close(atom2_x, 2.0 * atom1_x, atom1_x.abs() * 1.0e-14);
        assert!(atom1_x > 0.0);
    }

    #[test]
    fn keyed_noise_count_duplicate_unknown_and_nonfinite_entries_are_rejected() {
        let atoms = vec![
            thermostat_atom(1, [0.0, 0.0, 0.0], 12.0),
            thermostat_atom(2, [0.0, 0.0, 0.0], 12.0),
        ];
        let thermostat_settings = settings(300.0, 0.001);

        assert_eq!(
            ornstein_uhlenbeck_velocity_update(
                &atoms,
                0.5,
                thermostat_settings,
                &[],
                LangevinNoisePhase::PreStep,
            )
            .unwrap_err(),
            OrnsteinUhlenbeckError::NoiseCountMismatch {
                expected: 2,
                actual: 0,
            }
        );

        let duplicate_noise = vec![
            zero_noise(1),
            KeyedLangevinNoise::new(atom_id(1), [0.0; 3], [0.0; 3]),
        ];
        assert_eq!(
            ornstein_uhlenbeck_velocity_update(
                &atoms,
                0.5,
                thermostat_settings,
                &duplicate_noise,
                LangevinNoisePhase::PreStep,
            )
            .unwrap_err(),
            OrnsteinUhlenbeckError::DuplicateNoiseAtomId {
                atom_id: atom_id(1),
            }
        );

        let unknown_noise = vec![zero_noise(1), zero_noise(3)];
        assert_eq!(
            ornstein_uhlenbeck_velocity_update(
                &atoms,
                0.5,
                thermostat_settings,
                &unknown_noise,
                LangevinNoisePhase::PreStep,
            )
            .unwrap_err(),
            OrnsteinUhlenbeckError::UnexpectedNoiseAtomId {
                atom_id: atom_id(3),
            }
        );

        let nonfinite_noise = vec![
            KeyedLangevinNoise::new(atom_id(1), [0.0, f64::NAN, 0.0], [0.0; 3]),
            zero_noise(2),
        ];
        match ornstein_uhlenbeck_velocity_update(
            &atoms,
            0.5,
            thermostat_settings,
            &nonfinite_noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap_err()
        {
            OrnsteinUhlenbeckError::NonFiniteNoiseComponent {
                atom_id: rejected_atom,
                phase,
                component_index,
                value,
            } => {
                assert_eq!(rejected_atom, atom_id(1));
                assert_eq!(phase, LangevinNoisePhase::PreStep);
                assert_eq!(component_index, 1);
                assert!(value.is_nan());
            }
            other => panic!("expected nonfinite noise rejection, got {other:?}"),
        }

        let nonfinite_post_noise = vec![
            KeyedLangevinNoise::new(atom_id(1), [0.0; 3], [0.0, 0.0, f64::INFINITY]),
            zero_noise(2),
        ];
        match ornstein_uhlenbeck_velocity_update(
            &atoms,
            0.5,
            thermostat_settings,
            &nonfinite_post_noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap_err()
        {
            OrnsteinUhlenbeckError::NonFiniteNoiseComponent {
                phase,
                component_index,
                ..
            } => {
                assert_eq!(phase, LangevinNoisePhase::PostStep);
                assert_eq!(component_index, 2);
            }
            other => panic!("expected post-step nonfinite noise rejection, got {other:?}"),
        }
    }

    #[test]
    fn invalid_intervals_masses_and_atom_ids_are_rejected() {
        let atoms = vec![thermostat_atom(1, [0.0, 0.0, 0.0], 12.0)];
        let noise = vec![zero_noise(1)];
        let thermostat_settings = settings(300.0, 0.001);

        for interval in [f64::NAN, f64::INFINITY] {
            match ornstein_uhlenbeck_velocity_update(
                &atoms,
                interval,
                thermostat_settings,
                &noise,
                LangevinNoisePhase::PreStep,
            )
            .unwrap_err()
            {
                OrnsteinUhlenbeckError::NonFiniteInterval { value } => {
                    if interval.is_nan() {
                        assert!(value.is_nan());
                    } else {
                        assert_eq!(value, interval);
                    }
                }
                other => panic!("expected nonfinite interval rejection, got {other:?}"),
            }
        }
        for interval in [0.0, -1.0] {
            assert_eq!(
                ornstein_uhlenbeck_velocity_update(
                    &atoms,
                    interval,
                    thermostat_settings,
                    &noise,
                    LangevinNoisePhase::PreStep,
                )
                .unwrap_err(),
                OrnsteinUhlenbeckError::NonPositiveInterval { value: interval }
            );
        }

        for mass in [0.0, -1.0] {
            let invalid_atoms = vec![thermostat_atom(1, [0.0, 0.0, 0.0], mass)];
            assert_eq!(
                ornstein_uhlenbeck_velocity_update(
                    &invalid_atoms,
                    0.5,
                    thermostat_settings,
                    &noise,
                    LangevinNoisePhase::PreStep,
                )
                .unwrap_err(),
                OrnsteinUhlenbeckError::NonPositiveMass {
                    atom_id: atom_id(1),
                    value: mass,
                }
            );
        }

        let nan_mass_atoms = vec![thermostat_atom(1, [0.0, 0.0, 0.0], f64::NAN)];
        match ornstein_uhlenbeck_velocity_update(
            &nan_mass_atoms,
            0.5,
            thermostat_settings,
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap_err()
        {
            OrnsteinUhlenbeckError::NonFiniteMass {
                atom_id: rejected,
                value,
            } => {
                assert_eq!(rejected, atom_id(1));
                assert!(value.is_nan());
            }
            other => panic!("expected nonfinite mass rejection, got {other:?}"),
        }

        let duplicate_atoms = vec![
            thermostat_atom(1, [0.0, 0.0, 0.0], 12.0),
            thermostat_atom(1, [0.0, 0.0, 0.0], 12.0),
        ];
        assert_eq!(
            ornstein_uhlenbeck_velocity_update(
                &duplicate_atoms,
                0.5,
                thermostat_settings,
                &noise,
                LangevinNoisePhase::PreStep,
            )
            .unwrap_err(),
            OrnsteinUhlenbeckError::DuplicateInputAtomId {
                atom_id: atom_id(1)
            }
        );
    }

    #[test]
    fn unrepresentable_positive_temperature_width_is_rejected() {
        let smallest_positive_mass = f64::from_bits(1);
        let atoms = vec![thermostat_atom(1, [0.0, 0.0, 0.0], smallest_positive_mass)];
        let noise = vec![zero_noise(1)];

        assert_eq!(
            ornstein_uhlenbeck_velocity_update(
                &atoms,
                0.5,
                settings(f64::MAX, 0.001),
                &noise,
                LangevinNoisePhase::PreStep,
            )
            .unwrap_err(),
            OrnsteinUhlenbeckError::UnrepresentableEquilibriumVelocityWidth {
                atom_id: atom_id(1)
            }
        );
    }

    #[test]
    fn overflowing_noise_multiplication_is_rejected_as_nonfinite_output() {
        // Use a high but finite equilibrium width so scaling f64::MAX certainly
        // overflows. At ordinary temperatures the small noise scale can
        // legitimately bring even f64::MAX back into the finite range.
        let atoms = vec![thermostat_atom(1, [0.0, 0.0, 0.0], 1.0)];
        let noise = vec![KeyedLangevinNoise::new(
            atom_id(1),
            [f64::MAX, 0.0, 0.0],
            [0.0; 3],
        )];

        match ornstein_uhlenbeck_velocity_update(
            &atoms,
            0.5,
            settings(1.0e12, 0.001),
            &noise,
            LangevinNoisePhase::PreStep,
        )
        .unwrap_err()
        {
            OrnsteinUhlenbeckError::NonFiniteUpdatedVelocityComponent {
                atom_id: rejected,
                phase,
                component_index,
            } => {
                assert_eq!(rejected, atom_id(1));
                assert_eq!(phase, LangevinNoisePhase::PreStep);
                assert_eq!(component_index, 0);
            }
            other => panic!("expected nonfinite updated velocity rejection, got {other:?}"),
        }
    }

    #[test]
    fn empty_batches_are_valid_and_return_empty_output() {
        let updated = ornstein_uhlenbeck_velocity_update(
            &[],
            0.5,
            settings(300.0, 0.001),
            &[],
            LangevinNoisePhase::PreStep,
        )
        .unwrap();
        assert!(updated.is_empty());
    }

    #[test]
    fn one_step_mean_and_variance_match_ornstein_uhlenbeck_moments() {
        let raw_id = 1;
        let temperature = 300.0;
        let mass = 12.0;
        let friction_per_fs = 0.001;
        let interval = 0.5;
        let initial_velocity = 0.01;
        let atoms = vec![thermostat_atom(raw_id, [initial_velocity, 0.0, 0.0], mass)];
        let thermostat_settings = settings(temperature, friction_per_fs);
        let ids = vec![atom_id(raw_id)];
        let trials = 4096_usize;
        let mut rng = Xoshiro256StarStar::seed_from_u64(0x5eed_u64);
        let mut sum = 0.0;
        let mut sum_squares = 0.0;

        for _ in 0..trials {
            let noise = sample_langevin_noise(&ids, &mut rng).unwrap();
            let updated = ornstein_uhlenbeck_velocity_update(
                &atoms,
                interval,
                thermostat_settings,
                &noise,
                LangevinNoisePhase::PreStep,
            )
            .unwrap();
            let x = velocity_array(updated[0].velocity())[0];
            sum += x;
            sum_squares += x * x;
        }

        let count = trials as f64;
        let mean = sum / count;
        let variance = sum_squares / count - mean * mean;
        let gamma_dt: f64 = friction_per_fs * interval;
        let expected_mean = (-gamma_dt).exp() * initial_velocity;
        let sigma = component_sigma_angstrom_per_fs(
            AtomicMass::new(mass).unwrap(),
            Kelvin::new(temperature).unwrap(),
        )
        .unwrap();
        let expected_variance = sigma * sigma * (-(-2.0 * gamma_dt).exp_m1());

        // These are smoke tolerances, not a substitute for a statistical test
        // suite. With the fixed seed they are deterministic; the variance bound
        // is several standard errors wide to avoid a brittle test.
        let mean_tolerance = 6.0 * (expected_variance / count).sqrt();
        assert!(
            (mean - expected_mean).abs() <= mean_tolerance,
            "mean {mean}, expected {expected_mean}, tolerance {mean_tolerance}"
        );
        assert!(
            (variance - expected_variance).abs() <= 0.12 * expected_variance,
            "variance {variance}, expected approximately {expected_variance}"
        );
    }

    #[test]
    fn ornstein_uhlenbeck_error_display_matches_default_english_exactly() {
        let id = atom_id(7);
        for (error, expected) in [
            (
                OrnsteinUhlenbeckError::NonFiniteInterval { value: f64::NAN },
                "Ornstein-Uhlenbeck interval must be finite, got NaN fs",
            ),
            (
                OrnsteinUhlenbeckError::NonPositiveInterval { value: 0.0 },
                "Ornstein-Uhlenbeck interval must be positive, got 0 fs",
            ),
            (
                OrnsteinUhlenbeckError::NonFiniteMass {
                    atom_id: id,
                    value: f64::INFINITY,
                },
                "mass for atom atom-7 must be finite, got inf u",
            ),
            (
                OrnsteinUhlenbeckError::NonPositiveMass {
                    atom_id: id,
                    value: -0.5,
                },
                "mass for atom atom-7 must be positive, got -0.5 u",
            ),
            (
                OrnsteinUhlenbeckError::DuplicateInputAtomId { atom_id: id },
                "duplicate input atom ID atom-7",
            ),
            (
                OrnsteinUhlenbeckError::NonFiniteInputVelocityComponent {
                    atom_id: id,
                    component_index: 1,
                    value: f64::NAN,
                },
                "input velocity component 1 for atom atom-7 must be finite, got NaN Å/fs",
            ),
            (
                OrnsteinUhlenbeckError::NoiseCountMismatch {
                    expected: 2,
                    actual: 1,
                },
                "Langevin noise batch has 1 records but 2 were expected",
            ),
            (
                OrnsteinUhlenbeckError::DuplicateNoiseAtomId { atom_id: id },
                "duplicate atom ID atom-7 in Langevin noise batch",
            ),
            (
                OrnsteinUhlenbeckError::NonFiniteNoiseComponent {
                    atom_id: id,
                    phase: LangevinNoisePhase::PreStep,
                    component_index: 2,
                    value: f64::NAN,
                },
                "pre-step Langevin noise component 2 for atom atom-7 must be finite, got NaN",
            ),
            (
                OrnsteinUhlenbeckError::UnexpectedNoiseAtomId { atom_id: id },
                "Langevin noise batch contains atom atom-7, which is not in the input atom list",
            ),
            (
                OrnsteinUhlenbeckError::MissingNoiseAtomId { atom_id: id },
                "Langevin noise batch is missing a record for atom atom-7",
            ),
            (
                OrnsteinUhlenbeckError::UnrepresentableEquilibriumVelocityWidth { atom_id: id },
                "equilibrium Ornstein-Uhlenbeck velocity width for atom atom-7 is not representable",
            ),
            (
                OrnsteinUhlenbeckError::NonFiniteDecayCoefficient { atom_id: id },
                "Ornstein-Uhlenbeck decay coefficient for atom atom-7 is not finite",
            ),
            (
                OrnsteinUhlenbeckError::NonFiniteNoiseScale { atom_id: id },
                "Ornstein-Uhlenbeck noise scale for atom atom-7 is not finite",
            ),
            (
                OrnsteinUhlenbeckError::NonFiniteUpdatedVelocityComponent {
                    atom_id: id,
                    phase: LangevinNoisePhase::PostStep,
                    component_index: 0,
                },
                "calculation of post-step thermostatted velocity component 0 for atom atom-7 did not produce a finite value",
            ),
            (
                OrnsteinUhlenbeckError::VelocityConstructionRejected { atom_id: id },
                "domain velocity constructor rejected thermostatted components for atom atom-7",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
