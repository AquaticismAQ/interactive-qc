//! Finite-system instantaneous kinetic-temperature diagnostics.
//!
//! This module evaluates a mechanical diagnostic from explicitly supplied
//! per-atom neutral isotope masses and authoritative Cartesian nuclear
//! velocities. Masses are measured in unified atomic mass units (u) and
//! velocities in angstrom per femtosecond (Å/fs). The module never looks up a
//! mass from a nuclear species, never uses an integer mass number as a mass,
//! and never fabricates a missing mass.
//!
//! # Exact finite-system semantics
//!
//! For `N` atoms with positive neutral isotope masses `m_i` and velocity
//! vectors `v_i`, the mass-weighted center-of-mass velocity is
//!
//! ```text
//! V_com = (sum_i m_i v_i) / (sum_i m_i).
//! ```
//!
//! The caller explicitly chooses one of two finite-system counting modes:
//!
//! * [`CenterOfMassMotion::Include`] uses `w_i = v_i` and `f = 3 N` Cartesian
//!   degrees of freedom. This mode requires `N >= 1`.
//! * [`CenterOfMassMotion::Subtract`] uses `w_i = v_i - V_com` and
//!   `f = 3 N - 3` degrees of freedom. Exactly three translational degrees of
//!   freedom are removed, whether or not `V_com` is zero. This mode requires
//!   `N >= 2` so that `f` is positive.
//!
//! In both modes the diagnostic is
//!
//! ```text
//! S = sum_i m_i |w_i|^2                         [u (Å/fs)^2]
//! T_inst = S * u_kg * (1e5 m/s per Å/fs)^2 / (f k_B).
//! ```
//!
//! The factor of two in the equipartition-style denominator cancels the factor
//! of one half in the classical kinetic energy. No rotational, vibrational, or
//! constraint correction is applied: positions are not inputs, angular motion
//! is not removed, and all Cartesian nuclear motion selected by the chosen
//! center-of-mass mode contributes.
//!
//! `T_inst` is an instantaneous finite-system mechanical diagnostic. It is not
//! a thermodynamic equilibrium temperature, does not demonstrate equipartition
//! or a Maxwell–Boltzmann distribution, and is not necessarily the target
//! temperature of a thermostat.
//!
//! # Validation, rounding, and reproducibility
//!
//! Every input mass must be finite and strictly positive; every velocity
//! component must be finite. Arithmetic is checked after each stage. Overflow
//! or a nonzero intermediate that underflows to zero is reported as an error
//! rather than being replaced by infinity, NaN, or an exact zero. A zero
//! result therefore means that the selected mass-weighted squared-velocity sum
//! is exactly zero in the documented arithmetic.
//!
//! Mass, momentum, and squared-velocity sums use Neumaier compensation in input
//! slice order. Cartesian components are processed in `x, y, z` order, and the
//! squared speed is formed as `(x^2 + y^2) + z^2`. Repeated calls with the same
//! input bit patterns in the same order are deterministic. Reordering atoms is
//! mathematically equivalent but may change the last floating-point bit.
//! Validation and arithmetic errors are reported in calculation order. No
//! partial diagnostic is returned, and an invalid batch is never silently
//! repaired.

use std::fmt;

use crate::domain::{AtomRecord, Velocity};
use crate::i18n::{tr, tr_args};
use crate::simulation::units::{
    ANGSTROM_PER_FEMTOSECOND_TO_METERS_PER_SECOND, AtomicMass, BOLTZMANN_CONSTANT_J_PER_K,
    UNIFIED_ATOMIC_MASS_UNIT_KG,
};

/// Conversion factor in kelvin per `u (Å/fs)^2` for the mass-weighted
/// squared-velocity sum.
///
/// This derived conversion is exactly the ratio formed from the shared
/// simulation constants:
///
/// ```text
/// u_kg * (1e5 m/s per Å/fs)^2 / k_B
/// ```
///
/// The Boltzmann constant is the exact SI defining constant. The unified
/// atomic mass unit in kilograms is the CODATA 2022 central value used by the
/// Maxwell–Boltzmann sampler; it is a measured conversion constant, not an
/// exact SI definition.
pub const KELVIN_PER_U_ANGSTROM_SQUARED_PER_FEMTOSECOND_SQUARED: f64 = UNIFIED_ATOMIC_MASS_UNIT_KG
    * ANGSTROM_PER_FEMTOSECOND_TO_METERS_PER_SECOND
    * ANGSTROM_PER_FEMTOSECOND_TO_METERS_PER_SECOND
    / BOLTZMANN_CONSTANT_J_PER_K;

/// Explicit per-atom input to the finite-system kinetic-temperature diagnostic.
///
/// The mass is the mass of the neutral isotope in unified atomic mass units,
/// even when the domain atom has a non-neutral configured input electron count.
/// No electron mass is added or subtracted here. The velocity is the
/// authoritative nuclear velocity in Å/fs.
///
/// [`Self::new`] stores raw values and deliberately defers validation to
/// [`instantaneous_kinetic_temperature`] so validation errors can report the
/// atom index in the complete batch. Use [`Self::from_authoritative_velocity`]
/// or [`Self::from_atom_record`] to copy an already validated domain velocity.
/// Neither constructor performs an isotope lookup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KineticTemperatureAtomInput {
    neutral_isotope_mass_u: f64,
    velocity_angstrom_per_fs: [f64; 3],
}

impl KineticTemperatureAtomInput {
    /// Creates a raw input record from an explicit mass in u and velocity
    /// components `[x, y, z]` in Å/fs.
    ///
    /// Validation is deferred to the batch diagnostic. This constructor does
    /// not interpret the mass as a mass number, atomic weight, or species lookup
    /// result.
    pub const fn new(neutral_isotope_mass_u: f64, velocity_angstrom_per_fs: [f64; 3]) -> Self {
        Self {
            neutral_isotope_mass_u,
            velocity_angstrom_per_fs,
        }
    }

    /// Creates an input record from an explicit validated neutral isotope mass
    /// and an already validated authoritative domain velocity.
    pub fn from_authoritative_velocity(
        neutral_isotope_mass: AtomicMass,
        velocity: Velocity,
    ) -> Self {
        Self::new(
            neutral_isotope_mass.as_atomic_mass_units(),
            [
                velocity.x().value(),
                velocity.y().value(),
                velocity.z().value(),
            ],
        )
    }

    /// Copies the authoritative velocity from `atom` and pairs it with an
    /// explicit validated neutral isotope mass.
    ///
    /// The atom's species is intentionally not inspected for mass data. The
    /// caller remains responsible for supplying the correct sourced neutral
    /// isotope mass for that atom.
    pub fn from_atom_record(atom: &AtomRecord, neutral_isotope_mass: AtomicMass) -> Self {
        Self::from_authoritative_velocity(neutral_isotope_mass, atom.velocity())
    }

    /// Explicit neutral isotope mass in unified atomic mass units.
    pub const fn neutral_isotope_mass_u(self) -> f64 {
        self.neutral_isotope_mass_u
    }

    /// Cartesian velocity components `[x, y, z]` in Å/fs.
    pub const fn velocity_angstrom_per_fs(self) -> [f64; 3] {
        self.velocity_angstrom_per_fs
    }
}

/// Explicit finite-system treatment of center-of-mass translation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CenterOfMassMotion {
    /// Include center-of-mass translation and use `3 N` degrees of freedom.
    Include,
    /// Subtract the mass-weighted center-of-mass velocity and use `3 N - 3`
    /// degrees of freedom.
    Subtract,
}

/// Validation or numerical failure of a kinetic-temperature calculation.
#[derive(Clone, Debug, PartialEq)]
pub enum KineticTemperatureError {
    /// The input slice contained no atoms.
    EmptySystem,
    /// Center-of-mass subtraction left no positive degrees of freedom.
    InsufficientDegreesOfFreedom {
        /// Number of input atoms.
        atom_count: usize,
    },
    /// The degree-of-freedom count itself overflowed `usize`.
    DegreesOfFreedomOverflow {
        /// Number of input atoms.
        atom_count: usize,
    },
    /// A mass was NaN or infinite.
    NonFiniteMass {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Rejected mass in u.
        value: f64,
    },
    /// A mass was zero or negative.
    NonPositiveMass {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Rejected mass in u.
        value: f64,
    },
    /// A velocity component was NaN or infinite.
    NonFiniteVelocityComponent {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
        /// Rejected velocity component in Å/fs.
        value: f64,
    },
    /// The finite accumulated total mass overflowed.
    CenterOfMassMassOverflow,
    /// A momentum product or accumulation overflowed.
    CenterOfMassMomentumOverflow {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// A mathematically nonzero momentum contribution rounded exactly to zero.
    CenterOfMassMomentumUnderflow {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// A compensated momentum sum was not finite at completion.
    CenterOfMassMomentumSumNotRepresentable {
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// Division by total mass did not produce a finite center-of-mass velocity.
    NonFiniteCenterOfMassVelocity {
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// A mathematically nonzero center-of-mass velocity component rounded exactly to zero.
    CenterOfMassVelocityUnderflow {
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// Subtracting the center-of-mass velocity overflowed.
    CenterOfMassResidualOverflow {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// Squaring a finite velocity component overflowed.
    VelocitySquareOverflow {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// Squaring a nonzero velocity component rounded exactly to zero.
    VelocitySquareUnderflow {
        /// Zero-based input atom index.
        atom_index: usize,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
    /// Adding squared velocity components overflowed.
    SquaredSpeedOverflow {
        /// Zero-based input atom index.
        atom_index: usize,
    },
    /// Multiplying a squared speed by mass overflowed.
    MassWeightedSquaredVelocityOverflow {
        /// Zero-based input atom index.
        atom_index: usize,
    },
    /// A mathematically nonzero mass-weighted squared velocity rounded exactly to zero.
    MassWeightedSquaredVelocityUnderflow {
        /// Zero-based input atom index.
        atom_index: usize,
    },
    /// The system sum of mass-weighted squared velocities overflowed.
    MassWeightedSquaredVelocitySumOverflow {
        /// Zero-based input atom index.
        atom_index: usize,
    },
    /// The compensated system sum was negative or nonfinite at completion.
    MassWeightedSquaredVelocitySumNotRepresentable,
    /// Conversion to kelvin overflowed the finite `f64` range.
    TemperatureOverflow,
    /// A positive temperature rounded exactly to zero during conversion.
    TemperatureUnderflow,
}

impl fmt::Display for KineticTemperatureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::EmptySystem => tr("simulation-error-kinetic-temperature-empty-system"),
            Self::InsufficientDegreesOfFreedom { atom_count } => tr_args(
                "simulation-error-kinetic-temperature-insufficient-degrees-of-freedom",
                &crate::i18n_args!(
                    "degrees-expression" => "3N - 3",
                    "atom-count" => atom_count.to_string(),
                ),
            ),
            Self::DegreesOfFreedomOverflow { atom_count } => tr_args(
                "simulation-error-kinetic-temperature-degrees-of-freedom-overflow",
                &crate::i18n_args!("atom-count" => atom_count.to_string()),
            ),
            Self::NonFiniteMass { atom_index, value } => tr_args(
                "simulation-error-kinetic-temperature-mass-must-be-finite",
                &crate::i18n_args!(
                    "atom-index" => atom_index.to_string(),
                    "value" => value.to_string(),
                    "mass-unit" => "u",
                ),
            ),
            Self::NonPositiveMass { atom_index, value } => tr_args(
                "simulation-error-kinetic-temperature-mass-must-be-positive",
                &crate::i18n_args!(
                    "atom-index" => atom_index.to_string(),
                    "value" => value.to_string(),
                    "mass-unit" => "u",
                ),
            ),
            Self::NonFiniteVelocityComponent {
                atom_index,
                component_index,
                value,
            } => tr_args(
                "simulation-error-kinetic-temperature-velocity-component-must-be-finite",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-index" => atom_index.to_string(),
                    "value" => value.to_string(),
                    "velocity-unit" => "Å/fs",
                ),
            ),
            Self::CenterOfMassMassOverflow => {
                tr("simulation-error-center-of-mass-total-mass-accumulation-overflowed")
            }
            Self::CenterOfMassMomentumOverflow {
                atom_index,
                component_index,
            } => tr_args(
                "simulation-error-center-of-mass-momentum-overflowed",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-index" => atom_index.to_string(),
                ),
            ),
            Self::CenterOfMassMomentumUnderflow {
                atom_index,
                component_index,
            } => tr_args(
                "simulation-error-center-of-mass-momentum-underflowed",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-index" => atom_index.to_string(),
                ),
            ),
            Self::CenterOfMassMomentumSumNotRepresentable { component_index } => tr_args(
                "simulation-error-center-of-mass-momentum-sum-not-representable",
                &crate::i18n_args!("component-index" => component_index.to_string()),
            ),
            Self::NonFiniteCenterOfMassVelocity { component_index } => tr_args(
                "simulation-error-center-of-mass-velocity-not-finite",
                &crate::i18n_args!("component-index" => component_index.to_string()),
            ),
            Self::CenterOfMassVelocityUnderflow { component_index } => tr_args(
                "simulation-error-center-of-mass-velocity-underflowed",
                &crate::i18n_args!("component-index" => component_index.to_string()),
            ),
            Self::CenterOfMassResidualOverflow {
                atom_index,
                component_index,
            } => tr_args(
                "simulation-error-center-of-mass-residual-overflowed",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-index" => atom_index.to_string(),
                ),
            ),
            Self::VelocitySquareOverflow {
                atom_index,
                component_index,
            } => tr_args(
                "simulation-error-velocity-square-overflowed",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-index" => atom_index.to_string(),
                ),
            ),
            Self::VelocitySquareUnderflow {
                atom_index,
                component_index,
            } => tr_args(
                "simulation-error-velocity-square-underflowed",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-index" => atom_index.to_string(),
                ),
            ),
            Self::SquaredSpeedOverflow { atom_index } => tr_args(
                "simulation-error-squared-speed-accumulation-overflowed",
                &crate::i18n_args!("atom-index" => atom_index.to_string()),
            ),
            Self::MassWeightedSquaredVelocityOverflow { atom_index } => tr_args(
                "simulation-error-mass-weighted-squared-velocity-overflowed",
                &crate::i18n_args!("atom-index" => atom_index.to_string()),
            ),
            Self::MassWeightedSquaredVelocityUnderflow { atom_index } => tr_args(
                "simulation-error-mass-weighted-squared-velocity-underflowed",
                &crate::i18n_args!("atom-index" => atom_index.to_string()),
            ),
            Self::MassWeightedSquaredVelocitySumOverflow { atom_index } => tr_args(
                "simulation-error-mass-weighted-squared-velocity-sum-overflowed",
                &crate::i18n_args!("atom-index" => atom_index.to_string()),
            ),
            Self::MassWeightedSquaredVelocitySumNotRepresentable => {
                tr("simulation-error-mass-weighted-squared-velocity-sum-not-representable")
            }
            Self::TemperatureOverflow => tr_args(
                "simulation-error-kinetic-temperature-overflowed",
                &crate::i18n_args!("float-type" => "f64"),
            ),
            Self::TemperatureUnderflow => tr("simulation-error-kinetic-temperature-underflowed"),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for KineticTemperatureError {}

/// Completed finite-system instantaneous kinetic-temperature diagnostic.
///
/// All scalar values are finite. `temperature_kelvin` is nonnegative. The
/// temperature is a mechanical state diagnostic only; see the module-level
/// semantics for the precise non-equilibrium meaning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KineticTemperatureDiagnostics {
    temperature_kelvin: f64,
    atom_count: usize,
    degrees_of_freedom: usize,
    center_of_mass_motion: CenterOfMassMotion,
    center_of_mass_velocity_angstrom_per_fs: [f64; 3],
    total_mass_u: f64,
    mass_weighted_squared_velocity_sum: f64,
}

impl KineticTemperatureDiagnostics {
    /// Instantaneous kinetic-temperature diagnostic in kelvin.
    ///
    /// This is not a thermodynamic equilibrium temperature.
    pub const fn temperature_kelvin(self) -> f64 {
        self.temperature_kelvin
    }

    /// Number of atoms in the finite system.
    pub const fn atom_count(self) -> usize {
        self.atom_count
    }

    /// Exact Cartesian degree-of-freedom count used in the denominator.
    pub const fn degrees_of_freedom(self) -> usize {
        self.degrees_of_freedom
    }

    /// Center-of-mass treatment selected by the caller.
    pub const fn center_of_mass_motion(self) -> CenterOfMassMotion {
        self.center_of_mass_motion
    }

    /// Mass-weighted center-of-mass velocity `[x, y, z]` in Å/fs.
    ///
    /// This is reported in both modes. It is subtracted from the per-atom
    /// velocities only when [`CenterOfMassMotion::Subtract`] is selected.
    pub const fn center_of_mass_velocity_angstrom_per_fs(self) -> [f64; 3] {
        self.center_of_mass_velocity_angstrom_per_fs
    }

    /// Accumulated total mass in unified atomic mass units.
    pub const fn total_mass_u(self) -> f64 {
        self.total_mass_u
    }

    /// Mass-weighted squared-velocity sum `S` in `u (Å/fs)^2`.
    ///
    /// The sum uses the velocities selected by the center-of-mass mode: raw
    /// velocities for [`CenterOfMassMotion::Include`] or center-of-mass
    /// residuals for [`CenterOfMassMotion::Subtract`].
    pub const fn mass_weighted_squared_velocity_sum(self) -> f64 {
        self.mass_weighted_squared_velocity_sum
    }
}

/// Computes the finite-system instantaneous kinetic-temperature diagnostic.
///
/// `atoms` supplies one explicit neutral isotope mass and one authoritative
/// velocity per atom. The function performs no species or isotope lookup. See
/// the module documentation for the exact equations, degree-of-freedom counts,
/// numerical ordering, and non-equilibrium meaning.
pub fn instantaneous_kinetic_temperature(
    atoms: &[KineticTemperatureAtomInput],
    center_of_mass_motion: CenterOfMassMotion,
) -> Result<KineticTemperatureDiagnostics, KineticTemperatureError> {
    if atoms.is_empty() {
        return Err(KineticTemperatureError::EmptySystem);
    }

    validate_atom_inputs(atoms)?;
    let degrees_of_freedom = degrees_of_freedom(atoms.len(), center_of_mass_motion)?;
    let (total_mass_u, center_of_mass_velocity) = center_of_mass_velocity(atoms)?;

    let mut system_sum = CompensatedSum::default();
    for (atom_index, atom) in atoms.iter().copied().enumerate() {
        let velocity = atom.velocity_angstrom_per_fs();
        let mass = atom.neutral_isotope_mass_u();
        let mut residual = velocity;

        if center_of_mass_motion == CenterOfMassMotion::Subtract {
            for component_index in 0..3 {
                residual[component_index] =
                    velocity[component_index] - center_of_mass_velocity[component_index];
                if !residual[component_index].is_finite() {
                    return Err(KineticTemperatureError::CenterOfMassResidualOverflow {
                        atom_index,
                        component_index,
                    });
                }
            }
        }

        let mut squared_components = [0.0; 3];
        for component_index in 0..3 {
            let component = residual[component_index];
            let square = component * component;
            if !square.is_finite() {
                return Err(KineticTemperatureError::VelocitySquareOverflow {
                    atom_index,
                    component_index,
                });
            }
            if component != 0.0 && square == 0.0 {
                return Err(KineticTemperatureError::VelocitySquareUnderflow {
                    atom_index,
                    component_index,
                });
            }
            squared_components[component_index] = square;
        }

        let xy_squared = squared_components[0] + squared_components[1];
        if !xy_squared.is_finite() {
            return Err(KineticTemperatureError::SquaredSpeedOverflow { atom_index });
        }
        let squared_speed = xy_squared + squared_components[2];
        if !squared_speed.is_finite() {
            return Err(KineticTemperatureError::SquaredSpeedOverflow { atom_index });
        }

        let mass_weighted = mass * squared_speed;
        if !mass_weighted.is_finite() {
            return Err(
                KineticTemperatureError::MassWeightedSquaredVelocityOverflow { atom_index },
            );
        }
        if squared_speed != 0.0 && mass_weighted == 0.0 {
            return Err(
                KineticTemperatureError::MassWeightedSquaredVelocityUnderflow { atom_index },
            );
        }
        system_sum.add(mass_weighted).map_err(|_| {
            KineticTemperatureError::MassWeightedSquaredVelocitySumOverflow { atom_index }
        })?;
    }

    let mass_weighted_squared_velocity_sum = system_sum
        .finish()
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or(KineticTemperatureError::MassWeightedSquaredVelocitySumNotRepresentable)?;

    let conversion_per_degree =
        KELVIN_PER_U_ANGSTROM_SQUARED_PER_FEMTOSECOND_SQUARED / degrees_of_freedom as f64;
    let temperature_kelvin = mass_weighted_squared_velocity_sum * conversion_per_degree;
    if !temperature_kelvin.is_finite() {
        return Err(KineticTemperatureError::TemperatureOverflow);
    }
    if mass_weighted_squared_velocity_sum != 0.0 && temperature_kelvin == 0.0 {
        return Err(KineticTemperatureError::TemperatureUnderflow);
    }

    Ok(KineticTemperatureDiagnostics {
        temperature_kelvin,
        atom_count: atoms.len(),
        degrees_of_freedom,
        center_of_mass_motion,
        center_of_mass_velocity_angstrom_per_fs: center_of_mass_velocity,
        total_mass_u,
        mass_weighted_squared_velocity_sum,
    })
}

fn validate_atom_inputs(
    atoms: &[KineticTemperatureAtomInput],
) -> Result<(), KineticTemperatureError> {
    for (atom_index, atom) in atoms.iter().copied().enumerate() {
        let mass = atom.neutral_isotope_mass_u();
        if !mass.is_finite() {
            return Err(KineticTemperatureError::NonFiniteMass {
                atom_index,
                value: mass,
            });
        }
        if mass <= 0.0 {
            return Err(KineticTemperatureError::NonPositiveMass {
                atom_index,
                value: mass,
            });
        }

        for (component_index, value) in atom.velocity_angstrom_per_fs().into_iter().enumerate() {
            if !value.is_finite() {
                return Err(KineticTemperatureError::NonFiniteVelocityComponent {
                    atom_index,
                    component_index,
                    value,
                });
            }
        }
    }
    Ok(())
}

fn degrees_of_freedom(
    atom_count: usize,
    center_of_mass_motion: CenterOfMassMotion,
) -> Result<usize, KineticTemperatureError> {
    let cartesian_degrees = atom_count
        .checked_mul(3)
        .ok_or(KineticTemperatureError::DegreesOfFreedomOverflow { atom_count })?;

    match center_of_mass_motion {
        CenterOfMassMotion::Include => Ok(cartesian_degrees),
        CenterOfMassMotion::Subtract => cartesian_degrees
            .checked_sub(3)
            .filter(|degrees| *degrees > 0)
            .ok_or(KineticTemperatureError::InsufficientDegreesOfFreedom { atom_count }),
    }
}

fn center_of_mass_velocity(
    atoms: &[KineticTemperatureAtomInput],
) -> Result<(f64, [f64; 3]), KineticTemperatureError> {
    let first_velocity = atoms[0].velocity_angstrom_per_fs();
    let uniform_velocity = atoms
        .iter()
        .all(|atom| atom.velocity_angstrom_per_fs() == first_velocity)
        .then_some(first_velocity);

    let mut total_mass_sum = CompensatedSum::default();
    let mut momentum_sums = [
        CompensatedSum::default(),
        CompensatedSum::default(),
        CompensatedSum::default(),
    ];

    for (atom_index, atom) in atoms.iter().copied().enumerate() {
        let mass = atom.neutral_isotope_mass_u();
        total_mass_sum
            .add(mass)
            .map_err(|_| KineticTemperatureError::CenterOfMassMassOverflow)?;

        // For exactly uniform motion the common velocity is already the exact
        // center-of-mass velocity. Skipping momentum accumulation preserves
        // exact subtraction of pure translation and avoids irrelevant overflow.
        if uniform_velocity.is_none() {
            for (component_index, component) in
                atom.velocity_angstrom_per_fs().into_iter().enumerate()
            {
                let momentum_contribution = mass * component;
                if !momentum_contribution.is_finite() {
                    return Err(KineticTemperatureError::CenterOfMassMomentumOverflow {
                        atom_index,
                        component_index,
                    });
                }
                if component != 0.0 && momentum_contribution == 0.0 {
                    return Err(KineticTemperatureError::CenterOfMassMomentumUnderflow {
                        atom_index,
                        component_index,
                    });
                }
                momentum_sums[component_index]
                    .add(momentum_contribution)
                    .map_err(|_| KineticTemperatureError::CenterOfMassMomentumOverflow {
                        atom_index,
                        component_index,
                    })?;
            }
        }
    }

    let total_mass = total_mass_sum
        .finish()
        .filter(|mass| mass.is_finite() && *mass > 0.0)
        .ok_or(KineticTemperatureError::CenterOfMassMassOverflow)?;

    if let Some(velocity) = uniform_velocity {
        return Ok((total_mass, velocity));
    }

    let mut center_of_mass_velocity = [0.0; 3];
    for component_index in 0..3 {
        let momentum = momentum_sums[component_index].finish().ok_or(
            KineticTemperatureError::CenterOfMassMomentumSumNotRepresentable { component_index },
        )?;
        let component = momentum / total_mass;
        if !component.is_finite() {
            return Err(KineticTemperatureError::NonFiniteCenterOfMassVelocity { component_index });
        }
        if momentum != 0.0 && component == 0.0 {
            return Err(KineticTemperatureError::CenterOfMassVelocityUnderflow { component_index });
        }
        center_of_mass_velocity[component_index] = component;
    }

    Ok((total_mass, center_of_mass_velocity))
}

/// Neumaier compensated summation with explicit finite-operand checking.
///
/// The implementation is intentionally small and deterministic: no reordering,
/// threading, or width-dependent vectorization is used.
#[derive(Clone, Copy, Debug, Default)]
struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) -> Result<(), ()> {
        debug_assert!(value.is_finite());
        let new_sum = self.sum + value;
        if !new_sum.is_finite() {
            return Err(());
        }

        let correction = if self.sum.abs() >= value.abs() {
            (self.sum - new_sum) + value
        } else {
            (value - new_sum) + self.sum
        };
        if !correction.is_finite() {
            return Err(());
        }

        let new_compensation = self.compensation + correction;
        if !new_compensation.is_finite() {
            return Err(());
        }

        self.sum = new_sum;
        self.compensation = new_compensation;
        Ok(())
    }

    fn finish(self) -> Option<f64> {
        let total = self.sum + self.compensation;
        total.is_finite().then_some(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{AtomId, AtomSpec, NuclearSpecies, Position, Velocity};

    fn input(mass_u: f64, velocity: [f64; 3]) -> KineticTemperatureAtomInput {
        KineticTemperatureAtomInput::new(mass_u, velocity)
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual:e}, expected {expected:e}, tolerance {tolerance:e}"
        );
    }

    #[test]
    fn conversion_constant_matches_shared_boltzmann_and_atomic_mass_unit_values() {
        assert_close(
            KELVIN_PER_U_ANGSTROM_SQUARED_PER_FEMTOSECOND_SQUARED,
            1_202_723.551_691_994,
            1.0e-9,
        );
    }

    #[test]
    fn one_atom_include_mode_has_regression_temperature_and_metadata() {
        let atoms = [input(12.0, [0.01, 0.0, 0.0])];
        let diagnostic =
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include).unwrap();

        assert_eq!(diagnostic.atom_count(), 1);
        assert_eq!(diagnostic.degrees_of_freedom(), 3);
        assert_eq!(
            diagnostic.center_of_mass_motion(),
            CenterOfMassMotion::Include
        );
        assert_eq!(
            diagnostic.center_of_mass_velocity_angstrom_per_fs(),
            [0.01, 0.0, 0.0]
        );
        assert_eq!(diagnostic.total_mass_u(), 12.0);
        assert_close(
            diagnostic.mass_weighted_squared_velocity_sum(),
            0.0012,
            1.0e-18,
        );
        assert_close(
            diagnostic.temperature_kelvin(),
            481.089_420_676_797_6,
            2.0e-12,
        );
    }

    #[test]
    fn two_atom_regression_values_distinguish_include_and_subtract_modes() {
        let atoms = [
            input(1.0, [0.01, 0.02, 0.03]),
            input(1.0, [0.03, -0.02, 0.01]),
        ];

        let included =
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include).unwrap();
        assert_eq!(included.degrees_of_freedom(), 6);
        assert_close(
            included.center_of_mass_velocity_angstrom_per_fs()[0],
            0.02,
            1.0e-17,
        );
        assert_close(
            included.center_of_mass_velocity_angstrom_per_fs()[1],
            0.0,
            1.0e-17,
        );
        assert_close(
            included.center_of_mass_velocity_angstrom_per_fs()[2],
            0.02,
            1.0e-17,
        );
        assert_close(
            included.mass_weighted_squared_velocity_sum(),
            0.0028,
            2.0e-18,
        );
        assert_close(
            included.temperature_kelvin(),
            561.270_990_789_597_2,
            2.0e-12,
        );

        let subtracted =
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Subtract).unwrap();
        assert_eq!(subtracted.degrees_of_freedom(), 3);
        assert_close(
            subtracted.mass_weighted_squared_velocity_sum(),
            0.0012,
            2.0e-18,
        );
        assert_close(
            subtracted.temperature_kelvin(),
            481.089_420_676_797_6,
            2.0e-12,
        );
    }

    #[test]
    fn zero_atoms_is_rejected_in_both_modes() {
        for mode in [CenterOfMassMotion::Include, CenterOfMassMotion::Subtract] {
            assert!(matches!(
                instantaneous_kinetic_temperature(&[], mode),
                Err(KineticTemperatureError::EmptySystem)
            ));
        }
    }

    #[test]
    fn one_atom_is_valid_with_com_motion_but_too_small_without_it() {
        let atoms = [input(1.007_825_031_9, [0.01, 0.0, 0.0])];

        let included =
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include).unwrap();
        assert_eq!(included.degrees_of_freedom(), 3);
        assert!(included.temperature_kelvin() > 0.0);

        assert!(matches!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Subtract),
            Err(KineticTemperatureError::InsufficientDegreesOfFreedom { atom_count: 1 })
        ));
    }

    #[test]
    fn exactly_uniform_motion_is_removed_exactly_in_subtract_mode() {
        let velocity = [0.02, -0.01, 0.03];
        let atoms = [input(1.25, velocity), input(2.5, velocity)];

        let subtracted =
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Subtract).unwrap();
        assert_eq!(subtracted.degrees_of_freedom(), 3);
        assert_eq!(
            subtracted.center_of_mass_velocity_angstrom_per_fs(),
            velocity
        );
        assert_eq!(subtracted.mass_weighted_squared_velocity_sum().to_bits(), 0);
        assert_eq!(subtracted.temperature_kelvin().to_bits(), 0);

        let included =
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include).unwrap();
        assert_eq!(included.degrees_of_freedom(), 6);
        assert!(included.temperature_kelvin() > 0.0);
    }

    #[test]
    fn adding_exact_center_of_mass_translation_leaves_subtracted_result_unchanged() {
        let base = [input(2.0, [-0.5, 0.0, 0.0]), input(2.0, [0.5, 0.0, 0.0])];
        let shifted = [
            input(2.0, [-0.25, 0.25, 0.25]),
            input(2.0, [0.75, 0.25, 0.25]),
        ];

        let base_subtracted =
            instantaneous_kinetic_temperature(&base, CenterOfMassMotion::Subtract).unwrap();
        let shifted_subtracted =
            instantaneous_kinetic_temperature(&shifted, CenterOfMassMotion::Subtract).unwrap();

        assert_eq!(
            base_subtracted
                .mass_weighted_squared_velocity_sum()
                .to_bits(),
            shifted_subtracted
                .mass_weighted_squared_velocity_sum()
                .to_bits()
        );
        assert_eq!(
            base_subtracted.temperature_kelvin().to_bits(),
            shifted_subtracted.temperature_kelvin().to_bits()
        );
        assert_eq!(
            shifted_subtracted.center_of_mass_velocity_angstrom_per_fs(),
            [0.25, 0.25, 0.25]
        );

        let shifted_included =
            instantaneous_kinetic_temperature(&shifted, CenterOfMassMotion::Include).unwrap();
        assert!(
            shifted_included.mass_weighted_squared_velocity_sum()
                > shifted_subtracted.mass_weighted_squared_velocity_sum()
        );
        assert_ne!(
            shifted_included.temperature_kelvin().to_bits(),
            shifted_subtracted.temperature_kelvin().to_bits(),
            "including center-of-mass motion changes both the sum and degree count"
        );
    }

    #[test]
    fn zero_velocities_return_exact_zero_when_degrees_of_freedom_exist() {
        let atoms = [
            input(1.007_825_031_9, [0.0, 0.0, 0.0]),
            input(15.994_914_619_56, [0.0, 0.0, 0.0]),
        ];

        for mode in [CenterOfMassMotion::Include, CenterOfMassMotion::Subtract] {
            let diagnostic = instantaneous_kinetic_temperature(&atoms, mode).unwrap();
            assert_eq!(diagnostic.mass_weighted_squared_velocity_sum().to_bits(), 0);
            assert_eq!(diagnostic.temperature_kelvin().to_bits(), 0);
        }
    }

    #[test]
    fn input_record_copies_authoritative_domain_velocity_and_explicit_mass() {
        let species = NuclearSpecies::new(6, 6).unwrap();
        let velocity = Velocity::new(0.01, -0.02, 0.03).unwrap();
        let spec = AtomSpec::neutral(species, Position::origin(), velocity);
        let atom = crate::domain::AtomRecord::new(AtomId::new(1).unwrap(), spec);
        let mass = AtomicMass::new(12.0).unwrap();

        let record = KineticTemperatureAtomInput::from_atom_record(&atom, mass);
        assert_eq!(record.neutral_isotope_mass_u(), 12.0);
        assert_eq!(record.velocity_angstrom_per_fs(), [0.01, -0.02, 0.03]);

        let direct = KineticTemperatureAtomInput::from_authoritative_velocity(mass, velocity);
        assert_eq!(record, direct);
    }

    #[test]
    fn invalid_masses_are_rejected_with_atom_index_and_kind() {
        let valid = input(12.0, [0.0, 0.0, 0.0]);

        for mass in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let atoms = [valid, input(mass, [0.0, 0.0, 0.0])];
            match instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include) {
                Err(KineticTemperatureError::NonFiniteMass { atom_index, value }) => {
                    assert_eq!(atom_index, 1);
                    if mass.is_nan() {
                        assert!(value.is_nan());
                    } else {
                        assert_eq!(value, mass);
                    }
                }
                other => panic!("expected nonfinite mass rejection, got {other:?}"),
            }
        }

        for mass in [0.0, -0.0, -1.0] {
            let atoms = [valid, input(mass, [0.0, 0.0, 0.0])];
            match instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include) {
                Err(KineticTemperatureError::NonPositiveMass { atom_index, value }) => {
                    assert_eq!(atom_index, 1);
                    assert_eq!(value.to_bits(), mass.to_bits());
                }
                other => panic!("expected nonpositive mass rejection, got {other:?}"),
            }
        }
    }

    #[test]
    fn nonfinite_velocity_components_are_rejected_with_location() {
        for component_index in 0..3 {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut velocity = [0.0; 3];
                velocity[component_index] = value;
                let atoms = [input(12.0, [0.0, 0.0, 0.0]), input(12.0, velocity)];

                match instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include) {
                    Err(KineticTemperatureError::NonFiniteVelocityComponent {
                        atom_index,
                        component_index: rejected_component,
                        value: rejected_value,
                    }) => {
                        assert_eq!(atom_index, 1);
                        assert_eq!(rejected_component, component_index);
                        if value.is_nan() {
                            assert!(rejected_value.is_nan());
                        } else {
                            assert_eq!(rejected_value, value);
                        }
                    }
                    other => panic!("expected nonfinite velocity rejection, got {other:?}"),
                }
            }
        }
    }

    #[test]
    fn repeated_evaluation_is_bitwise_reproducible_for_the_same_input_order() {
        let atoms = [
            input(1.007_825_031_9, [0.012, -0.004, 0.008]),
            input(15.994_914_619_56, [-0.002, 0.010, -0.003]),
            input(12.0, [0.005, 0.006, -0.007]),
        ];

        let first =
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Subtract).unwrap();
        for _ in 0..8 {
            let repeated =
                instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Subtract).unwrap();
            assert_eq!(repeated, first);
            assert_eq!(
                repeated.temperature_kelvin().to_bits(),
                first.temperature_kelvin().to_bits()
            );
        }
    }

    #[test]
    fn velocity_square_overflow_is_reported() {
        let atoms = [input(1.0, [f64::MAX, 0.0, 0.0])];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::VelocitySquareOverflow {
                atom_index: 0,
                component_index: 0
            })
        );
    }

    #[test]
    fn squared_speed_addition_overflow_is_reported() {
        let atoms = [input(1.0, [1.3e154, 1.3e154, 0.0])];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::SquaredSpeedOverflow { atom_index: 0 })
        );
    }

    #[test]
    fn mass_weighted_product_overflow_is_reported() {
        let atoms = [input(f64::MAX, [1.0, 1.0, 0.0])];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::MassWeightedSquaredVelocityOverflow { atom_index: 0 })
        );
    }

    #[test]
    fn temperature_conversion_overflow_is_reported() {
        let atoms = [input(1.0e308, [0.01, 0.0, 0.0])];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::TemperatureOverflow)
        );
    }

    #[test]
    fn center_of_mass_momentum_overflow_is_reported() {
        let atoms = [
            input(1.0e200, [1.0e200, 0.0, 0.0]),
            input(1.0e200, [2.0e200, 0.0, 0.0]),
        ];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::CenterOfMassMomentumOverflow {
                atom_index: 0,
                component_index: 0
            })
        );
    }

    #[test]
    fn center_of_mass_residual_overflow_is_reported_before_squaring() {
        let atoms = [
            input(0.25, [-f64::MAX, 0.0, 0.0]),
            input(0.75, [f64::MAX, 0.0, 0.0]),
        ];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Subtract),
            Err(KineticTemperatureError::CenterOfMassResidualOverflow {
                atom_index: 0,
                component_index: 0
            })
        );
    }

    #[test]
    fn nonzero_center_of_mass_momentum_underflow_is_reported() {
        let atoms = [
            input(f64::MIN_POSITIVE, [1.0e-100, 0.0, 0.0]),
            input(1.0, [0.0, 0.0, 0.0]),
        ];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::CenterOfMassMomentumUnderflow {
                atom_index: 0,
                component_index: 0
            })
        );
    }

    #[test]
    fn nonzero_center_of_mass_velocity_underflow_is_reported() {
        let atoms = [
            input(1.0, [1.0e-300, 0.0, 0.0]),
            input(1.0e308, [0.0, 0.0, 0.0]),
        ];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::CenterOfMassVelocityUnderflow { component_index: 0 })
        );
    }

    #[test]
    fn nonzero_square_underflow_is_reported() {
        let atoms = [input(1.0, [1.0e-200, 0.0, 0.0])];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::VelocitySquareUnderflow {
                atom_index: 0,
                component_index: 0
            })
        );
    }

    #[test]
    fn nonzero_mass_weighted_product_underflow_is_reported() {
        let atoms = [input(f64::MIN_POSITIVE, [1.0e-100, 0.0, 0.0])];
        assert_eq!(
            instantaneous_kinetic_temperature(&atoms, CenterOfMassMotion::Include),
            Err(KineticTemperatureError::MassWeightedSquaredVelocityUnderflow { atom_index: 0 })
        );
    }

    #[test]
    fn kinetic_temperature_error_display_matches_default_english_exactly() {
        for (error, expected) in [
            (
                KineticTemperatureError::EmptySystem,
                "instantaneous kinetic temperature requires at least one atom",
            ),
            (
                KineticTemperatureError::InsufficientDegreesOfFreedom { atom_count: 1 },
                "subtracting center-of-mass motion requires at least two atoms so 3N - 3 is positive, got 1 atom(s)",
            ),
            (
                KineticTemperatureError::DegreesOfFreedomOverflow { atom_count: 2 },
                "degrees-of-freedom count overflowed for 2 atoms",
            ),
            (
                KineticTemperatureError::NonFiniteMass {
                    atom_index: 3,
                    value: f64::NAN,
                },
                "neutral isotope mass for atom index 3 must be finite, got NaN u",
            ),
            (
                KineticTemperatureError::NonPositiveMass {
                    atom_index: 4,
                    value: 0.0,
                },
                "neutral isotope mass for atom index 4 must be positive, got 0 u",
            ),
            (
                KineticTemperatureError::NonFiniteVelocityComponent {
                    atom_index: 5,
                    component_index: 1,
                    value: f64::INFINITY,
                },
                "velocity component 1 for atom index 5 must be finite, got inf Å/fs",
            ),
            (
                KineticTemperatureError::CenterOfMassMassOverflow,
                "center-of-mass total-mass accumulation overflowed",
            ),
            (
                KineticTemperatureError::CenterOfMassMomentumOverflow {
                    atom_index: 6,
                    component_index: 0,
                },
                "center-of-mass momentum component 0 overflowed at atom index 6",
            ),
            (
                KineticTemperatureError::CenterOfMassMomentumUnderflow {
                    atom_index: 7,
                    component_index: 1,
                },
                "nonzero center-of-mass momentum component 1 underflowed to zero at atom index 7",
            ),
            (
                KineticTemperatureError::CenterOfMassMomentumSumNotRepresentable {
                    component_index: 2,
                },
                "center-of-mass momentum component 2 is not representable",
            ),
            (
                KineticTemperatureError::NonFiniteCenterOfMassVelocity { component_index: 0 },
                "center-of-mass velocity component 0 is not finite",
            ),
            (
                KineticTemperatureError::CenterOfMassVelocityUnderflow { component_index: 1 },
                "nonzero center-of-mass velocity component 1 underflowed to zero",
            ),
            (
                KineticTemperatureError::CenterOfMassResidualOverflow {
                    atom_index: 8,
                    component_index: 2,
                },
                "center-of-mass residual velocity component 2 overflowed for atom index 8",
            ),
            (
                KineticTemperatureError::VelocitySquareOverflow {
                    atom_index: 9,
                    component_index: 0,
                },
                "square of velocity component 0 overflowed for atom index 9",
            ),
            (
                KineticTemperatureError::VelocitySquareUnderflow {
                    atom_index: 10,
                    component_index: 1,
                },
                "square of nonzero velocity component 1 underflowed to zero for atom index 10",
            ),
            (
                KineticTemperatureError::SquaredSpeedOverflow { atom_index: 11 },
                "squared-speed accumulation overflowed for atom index 11",
            ),
            (
                KineticTemperatureError::MassWeightedSquaredVelocityOverflow { atom_index: 12 },
                "mass-weighted squared velocity overflowed for atom index 12",
            ),
            (
                KineticTemperatureError::MassWeightedSquaredVelocityUnderflow { atom_index: 13 },
                "nonzero mass-weighted squared velocity underflowed to zero for atom index 13",
            ),
            (
                KineticTemperatureError::MassWeightedSquaredVelocitySumOverflow { atom_index: 14 },
                "mass-weighted squared-velocity system accumulation overflowed at atom index 14",
            ),
            (
                KineticTemperatureError::MassWeightedSquaredVelocitySumNotRepresentable,
                "mass-weighted squared-velocity system sum is not representable",
            ),
            (
                KineticTemperatureError::TemperatureOverflow,
                "instantaneous kinetic temperature overflowed the finite f64 range",
            ),
            (
                KineticTemperatureError::TemperatureUnderflow,
                "positive instantaneous kinetic temperature underflowed to zero",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
