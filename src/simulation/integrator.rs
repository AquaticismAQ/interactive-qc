//! Deterministic velocity-Verlet integration core.
//!
//! This module is the backend-independent numerical kernel required for the
//! fixed-timestep dynamics implementation. It does not calculate forces, does
//! not know about PySCF, xTB, thermostats, scenes, sessions, or rendering, and
//! never fabricates a missing force. Callers supply the complete initial state
//! and forces obtained from their own force evaluation boundary.
//!
//! # Units
//!
//! * Positions are authoritative domain [`Position`] values in angstroms (Å).
//! * Velocities are authoritative domain [`Velocity`] values in Å/fs.
//! * The timestep is measured in femtoseconds (fs) and must be positive and
//!   finite.
//! * Masses are measured in unified atomic mass units (u) and must be positive
//!   and finite.
//! * Forces are measured in electronvolts per angstrom (eV/Å).
//! * Backend gradients converted by the helpers below are measured in
//!   Hartree/Bohr.
//!
//! # Keyed force representation
//!
//! Forces are represented by [`KeyedForce`], not by positional correspondence
//! with the atom slice. Every force vector carries the stable [`AtomId`] whose
//! force it describes. Integration requires the force batch to contain exactly
//! the same set of IDs as the atom batch: the vector count must match, IDs must
//! not be duplicated, no force may name an unknown atom, and every atom must
//! have a force. Input order within a force batch is therefore irrelevant. The
//! returned positions and states always follow the input atom slice order, so
//! output ordering remains deterministic even if a caller supplies keyed forces
//! in a different order. End positions passed to [`velocity_verlet_finish`] use
//! the same keyed-set validation rule.
//!
//! # Genuine two-phase velocity Verlet
//!
//! The position phase uses only the initial acceleration `a0 = F0/m`:
//!
//! ```text
//! x1 = x0 + v0 dt + 0.5 a0 dt²
//! ```
//!
//! After a caller evaluates forces `F1` at those end positions, the finish
//! phase uses both accelerations:
//!
//! ```text
//! v1 = v0 + 0.5 (a0 + a1) dt
//! ```
//!
//! The finish phase is not a constant-force Euler update and does not reuse
//! `F0` as if it were the end-of-step force. Both phases must be given the same
//! initial atom state, the same `F0`, and the same timestep. The end positions
//! passed to the finish phase must be the positions produced by the position
//! phase for that same step. This module validates IDs and numerical values but
//! cannot prove that a caller complied with that temporal data-flow contract.
//!
//! Floating-point arithmetic is not associative, so the implementation fixes
//! one evaluation order. Acceleration components are `(F / m) * C`, where `C`
//! is [`EV_PER_ANGSTROM_PER_U_TO_ANGSTROM_PER_FS_SQUARED`]. Position components
//! are evaluated as
//! `(x0 + (v0 * dt)) + ((0.5 * a0) * (dt * dt))`, and velocity components as
//! `v0 + ((0.5 * (a0 + a1)) * dt)`. Every multiplication, division, and addition
//! result is checked before the next arithmetic step and before constructing a
//! domain [`Position`] or [`Velocity`]. Overflow, NaN, and infinities are
//! returned as [`IntegrationError`] values; no partially integrated batch is
//! produced.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::domain::{AtomId, Position, Velocity};
use crate::i18n::tr_args;
use crate::simulation::units::UNIFIED_ATOMIC_MASS_UNIT_KG;

/// Exact SI energy of one electronvolt in joules.
///
/// Since the 2019 SI revision fixed the elementary charge exactly,
/// `1 eV = 1.602176634e-19 J` exactly.
pub const ELECTRONVOLT_JOULES: f64 = 1.602_176_634e-19;

/// Exact length of one angstrom in meters.
pub const ANGSTROM_METERS: f64 = 1.0e-10;

/// Multiply an acceleration in m/s² by this exact factor to obtain Å/fs².
///
/// One meter is exactly `1e10` Å and one second is exactly `1e15` fs, so
/// `1 m/s² = 1e10 / (1e15)² Å/fs² = 1e-20 Å/fs²`.
pub const METERS_PER_SECOND_SQUARED_TO_ANGSTROM_PER_FEMTOSECOND_SQUARED: f64 = 1.0e-20;

/// Acceleration in Å/fs² produced by a force-to-mass ratio of
/// `(1 eV/Å) / (1 u)`.
///
/// The derived coefficient is
///
/// ```text
/// (1.602176634e-19 J/eV / 1e-10 m/Å)
///   * (1e-20 (Å/fs²)/(m/s²))
///   / UNIFIED_ATOMIC_MASS_UNIT_KG
/// ```
///
/// The unified atomic mass unit conversion is the shared CODATA 2022 central
/// value from [`crate::simulation::units`]. It is deliberately not duplicated
/// here so integrator units cannot drift from the other simulation-unit
/// calculations. Acceleration components are calculated as `(F/m) * C`, not by
/// multiplying force directly by a differently rounded composite constant. With
/// the shared CODATA 2022 mass central value, the coefficient evaluates to
/// approximately `0.0096485332021850074` Å/fs² per `(eV/Å)/u`.
pub const EV_PER_ANGSTROM_PER_U_TO_ANGSTROM_PER_FS_SQUARED: f64 = ELECTRONVOLT_JOULES
    / ANGSTROM_METERS
    * METERS_PER_SECOND_SQUARED_TO_ANGSTROM_PER_FEMTOSECOND_SQUARED
    / UNIFIED_ATOMIC_MASS_UNIT_KG;

/// CODATA-derived energy of one Hartree in electronvolts.
///
/// This is the CODATA conversion central value `27.211386245988 eV`. Its
/// experimental uncertainty is irrelevant for this screening implementation;
/// the value is treated as the fixed documented conversion constant used by
/// this crate.
pub const HARTREE_ELECTRONVOLTS: f64 = 27.211_386_245_988;

/// CODATA-derived length of one Bohr in angstroms.
///
/// This is the CODATA conversion central value `0.529177210903 Å`. Its
/// experimental uncertainty is irrelevant for this screening implementation;
/// the value is treated as the fixed documented conversion constant used by
/// this crate.
pub const BOHR_ANGSTROMS: f64 = 0.529_177_210_903;

/// Multiply a Hartree/Bohr gradient magnitude by this factor to obtain the
/// corresponding energy-gradient magnitude in eV/Å, before applying the force
/// sign convention `F = -dE/dx`. With the documented central values above, the
/// factor is approximately `51.422067476325886` eV/Å per Hartree/Bohr.
pub const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = HARTREE_ELECTRONVOLTS / BOHR_ANGSTROMS;

/// One atom's initial state for integration.
///
/// The position and velocity are already validated finite domain values. The
/// mass is deliberately stored as a raw scalar so the integrator can validate
/// the complete batch uniformly and report the stable atom ID if it is not
/// positive and finite. No species lookup or missing-mass substitution is
/// performed here; supplying the correct explicit mass is the caller's
/// responsibility.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegratorAtomInput {
    atom_id: AtomId,
    position: Position,
    velocity: Velocity,
    mass_atomic_mass_units: f64,
}

impl IntegratorAtomInput {
    /// Creates an integrator input record from authoritative state and an
    /// explicit mass in unified atomic mass units.
    ///
    /// Validation of the mass is deferred to the integration functions. They
    /// reject zero, negative, NaN, and infinite masses before any arithmetic.
    pub const fn from_raw_parts(
        atom_id: AtomId,
        position: Position,
        velocity: Velocity,
        mass_atomic_mass_units: f64,
    ) -> Self {
        Self {
            atom_id,
            position,
            velocity,
            mass_atomic_mass_units,
        }
    }

    /// Stable atom identifier.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// Initial position in angstroms.
    pub const fn position(self) -> Position {
        self.position
    }

    /// Initial velocity in Å/fs.
    pub const fn velocity(self) -> Velocity {
        self.velocity
    }

    /// Explicit mass in unified atomic mass units.
    pub const fn mass_atomic_mass_units(self) -> f64 {
        self.mass_atomic_mass_units
    }
}

/// A Cartesian force vector in eV/Å keyed by the stable atom it acts on.
///
/// Component layout is `[x, y, z]`. Construction does not validate component
/// finiteness; batch validation in the integration functions does so in a
/// deterministic order and reports the force-evaluation phase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyedForce {
    atom_id: AtomId,
    force_ev_per_angstrom: [f64; 3],
}

impl KeyedForce {
    /// Creates a keyed force record with components `[x, y, z]` in eV/Å.
    pub const fn new(atom_id: AtomId, force_ev_per_angstrom: [f64; 3]) -> Self {
        Self {
            atom_id,
            force_ev_per_angstrom,
        }
    }

    /// Stable atom identifier.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// Cartesian force components `[x, y, z]` in eV/Å.
    pub const fn force_ev_per_angstrom(self) -> [f64; 3] {
        self.force_ev_per_angstrom
    }
}

/// A Cartesian energy gradient in Hartree/Bohr keyed by stable atom ID.
///
/// Component layout is `[dE/dx, dE/dy, dE/dz]`. This is an energy gradient,
/// not a force. Conversion helpers apply both the unit conversion and the
/// physical sign convention `F = -gradient`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyedGradient {
    atom_id: AtomId,
    gradient_hartree_per_bohr: [f64; 3],
}

impl KeyedGradient {
    /// Creates a keyed energy-gradient record with Hartree/Bohr components.
    pub const fn new(atom_id: AtomId, gradient_hartree_per_bohr: [f64; 3]) -> Self {
        Self {
            atom_id,
            gradient_hartree_per_bohr,
        }
    }

    /// Stable atom identifier.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// Cartesian energy-gradient components in Hartree/Bohr.
    pub const fn gradient_hartree_per_bohr(self) -> [f64; 3] {
        self.gradient_hartree_per_bohr
    }
}

/// An end-of-step position produced by the first velocity-Verlet phase.
///
/// The type carries the stable atom ID so the finish phase can validate the
/// complete keyed position set rather than relying on slice ordering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegratedPosition {
    atom_id: AtomId,
    position: Position,
}

impl IntegratedPosition {
    const fn new(atom_id: AtomId, position: Position) -> Self {
        Self { atom_id, position }
    }

    /// Stable atom identifier.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// End-of-step position in angstroms.
    pub const fn position(self) -> Position {
        self.position
    }
}

/// Final integrated state for one atom at the end of one velocity-Verlet step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegratedAtomState {
    atom_id: AtomId,
    position: Position,
    velocity: Velocity,
}

impl IntegratedAtomState {
    const fn new(atom_id: AtomId, position: Position, velocity: Velocity) -> Self {
        Self {
            atom_id,
            position,
            velocity,
        }
    }

    /// Stable atom identifier.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// End-of-step position in angstroms.
    pub const fn position(self) -> Position {
        self.position
    }

    /// End-of-step velocity in Å/fs.
    pub const fn velocity(self) -> Velocity {
        self.velocity
    }

    /// Returns this state with only the velocity replaced.
    ///
    /// The position and stable atom ID are preserved. This constructor is used
    /// by operator-splitting integrators that apply a velocity-only update after
    /// the velocity-Verlet finish phase. The replacement is already a validated
    /// finite domain [`Velocity`].
    pub const fn with_velocity(self, velocity: Velocity) -> Self {
        Self {
            atom_id: self.atom_id,
            position: self.position,
            velocity,
        }
    }
}

/// Which force-evaluation point a batch belongs to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ForceEvaluation {
    /// Forces evaluated at the initial positions, conventionally `F0`.
    InitialPositions,
    /// Forces evaluated at the end positions, conventionally `F1`.
    EndPositions,
}

impl fmt::Display for ForceEvaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InitialPositions => write!(f, "initial-position"),
            Self::EndPositions => write!(f, "end-position"),
        }
    }
}

/// Validation or numerical failure during velocity-Verlet integration.
#[derive(Clone, Debug, PartialEq)]
pub enum IntegrationError {
    /// The timestep was NaN or infinite.
    NonFiniteTimestep {
        /// Rejected timestep in femtoseconds.
        value: f64,
    },

    /// The timestep was zero or negative.
    NonPositiveTimestep {
        /// Rejected timestep in femtoseconds.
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

    /// The initial atom batch contained the same stable ID twice.
    DuplicateInputAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },

    /// A force batch had the wrong number of vectors.
    ForceCountMismatch {
        /// Whether this was the initial or end-position force batch.
        evaluation: ForceEvaluation,
        /// Expected atom/vector count.
        expected: usize,
        /// Actual vector count supplied.
        actual: usize,
    },

    /// A force batch contained the same stable atom ID twice.
    DuplicateForceAtomId {
        /// Whether this was the initial or end-position force batch.
        evaluation: ForceEvaluation,
        /// Duplicated atom ID.
        atom_id: AtomId,
    },

    /// A force vector contained a NaN or infinite component.
    NonFiniteForceComponent {
        /// Whether this was the initial or end-position force batch.
        evaluation: ForceEvaluation,
        /// Stable atom whose force was invalid.
        atom_id: AtomId,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
        /// Rejected force component in eV/Å.
        value: f64,
    },

    /// A force was supplied for an atom absent from the initial atom batch.
    UnexpectedForceAtomId {
        /// Whether this was the initial or end-position force batch.
        evaluation: ForceEvaluation,
        /// Unknown atom ID.
        atom_id: AtomId,
    },

    /// No force was supplied for an initial atom.
    MissingForceAtomId {
        /// Whether this was the initial or end-position force batch.
        evaluation: ForceEvaluation,
        /// Atom ID without a force.
        atom_id: AtomId,
    },

    /// The end-position batch had the wrong number of positions.
    EndPositionCountMismatch {
        /// Expected atom/position count.
        expected: usize,
        /// Actual position count supplied.
        actual: usize,
    },

    /// The end-position batch contained the same stable atom ID twice.
    DuplicateEndPositionAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },

    /// An end position was supplied for an atom absent from the initial batch.
    UnexpectedEndPositionAtomId {
        /// Unknown atom ID.
        atom_id: AtomId,
    },

    /// No end position was supplied for an initial atom.
    MissingEndPositionAtomId {
        /// Atom ID without an end position.
        atom_id: AtomId,
    },

    /// Force-to-acceleration arithmetic overflowed or otherwise became
    /// non-finite.
    NonFiniteAccelerationComponent {
        /// Whether this was the initial or end-position force batch.
        evaluation: ForceEvaluation,
        /// Stable atom whose acceleration failed.
        atom_id: AtomId,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },

    /// Position integration arithmetic overflowed or otherwise became
    /// non-finite.
    NonFinitePositionCalculation {
        /// Stable atom whose position calculation failed.
        atom_id: AtomId,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },

    /// The domain position constructor rejected a calculated position. This is
    /// unreachable when all component arithmetic checks succeed, but the error
    /// is still mapped explicitly rather than panic.
    PositionConstructionRejected {
        /// Stable atom whose calculated position could not be represented.
        atom_id: AtomId,
    },

    /// Velocity integration arithmetic overflowed or otherwise became
    /// non-finite.
    NonFiniteVelocityCalculation {
        /// Stable atom whose velocity calculation failed.
        atom_id: AtomId,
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

impl fmt::Display for IntegrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NonFiniteTimestep { value } => tr_args(
                "simulation-error-integration-timestep-must-be-finite",
                &crate::i18n_args!(
                    "value" => value.to_string(),
                    "time-unit" => "fs",
                ),
            ),
            Self::NonPositiveTimestep { value } => tr_args(
                "simulation-error-integration-timestep-must-be-positive",
                &crate::i18n_args!(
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
            Self::ForceCountMismatch {
                evaluation,
                expected,
                actual,
            } => tr_args(
                "simulation-error-force-count-mismatch",
                &crate::i18n_args!(
                    "evaluation" => evaluation.to_string(),
                    "actual" => actual.to_string(),
                    "expected" => expected.to_string(),
                ),
            ),
            Self::DuplicateForceAtomId {
                evaluation,
                atom_id,
            } => tr_args(
                "simulation-error-duplicate-force-atom-id",
                &crate::i18n_args!(
                    "atom-id" => atom_id.to_string(),
                    "evaluation" => evaluation.to_string(),
                ),
            ),
            Self::NonFiniteForceComponent {
                evaluation,
                atom_id,
                component_index,
                value,
            } => tr_args(
                "simulation-error-non-finite-force-component",
                &crate::i18n_args!(
                    "evaluation" => evaluation.to_string(),
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                    "value" => value.to_string(),
                    "force-unit" => "eV/Å",
                ),
            ),
            Self::UnexpectedForceAtomId {
                evaluation,
                atom_id,
            } => tr_args(
                "simulation-error-unexpected-force-atom-id",
                &crate::i18n_args!(
                    "evaluation" => evaluation.to_string(),
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::MissingForceAtomId {
                evaluation,
                atom_id,
            } => tr_args(
                "simulation-error-missing-force-atom-id",
                &crate::i18n_args!(
                    "evaluation" => evaluation.to_string(),
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::EndPositionCountMismatch { expected, actual } => tr_args(
                "simulation-error-end-position-count-mismatch",
                &crate::i18n_args!(
                    "actual" => actual.to_string(),
                    "expected" => expected.to_string(),
                ),
            ),
            Self::DuplicateEndPositionAtomId { atom_id } => tr_args(
                "simulation-error-duplicate-end-position-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::UnexpectedEndPositionAtomId { atom_id } => tr_args(
                "simulation-error-unexpected-end-position-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::MissingEndPositionAtomId { atom_id } => tr_args(
                "simulation-error-missing-end-position-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::NonFiniteAccelerationComponent {
                evaluation,
                atom_id,
                component_index,
            } => tr_args(
                "simulation-error-non-finite-acceleration-component",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                    "evaluation" => evaluation.to_string(),
                ),
            ),
            Self::NonFinitePositionCalculation {
                atom_id,
                component_index,
            } => tr_args(
                "simulation-error-non-finite-position-calculation",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::PositionConstructionRejected { atom_id } => tr_args(
                "simulation-error-position-construction-rejected",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::NonFiniteVelocityCalculation {
                atom_id,
                component_index,
            } => tr_args(
                "simulation-error-non-finite-velocity-calculation",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                ),
            ),
            Self::VelocityConstructionRejected { atom_id } => tr_args(
                "simulation-error-velocity-construction-rejected",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for IntegrationError {}

/// Validation or numerical failure during Hartree/Bohr gradient conversion.
#[derive(Clone, Debug, PartialEq)]
pub enum GradientConversionError {
    /// The expected atom-ID shape itself contained a duplicate.
    DuplicateExpectedAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },

    /// The gradient batch had the wrong number of vectors.
    GradientCountMismatch {
        /// Expected atom/vector count.
        expected: usize,
        /// Actual vector count supplied.
        actual: usize,
    },

    /// A gradient batch contained the same stable atom ID twice.
    DuplicateGradientAtomId {
        /// Duplicated atom ID.
        atom_id: AtomId,
    },

    /// A gradient vector contained a NaN or infinite component.
    NonFiniteGradientComponent {
        /// Stable atom whose gradient was invalid.
        atom_id: AtomId,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
        /// Rejected gradient component in Hartree/Bohr.
        value: f64,
    },

    /// A gradient was supplied for an atom absent from the expected ID list.
    UnexpectedGradientAtomId {
        /// Unknown atom ID.
        atom_id: AtomId,
    },

    /// No gradient was supplied for an expected atom.
    MissingGradientAtomId {
        /// Atom ID without a gradient.
        atom_id: AtomId,
    },

    /// A finite gradient was large enough that conversion to eV/Å overflowed.
    NonFiniteConvertedForceComponent {
        /// Stable atom whose converted force failed.
        atom_id: AtomId,
        /// Zero-based Cartesian component index (`0=x`, `1=y`, `2=z`).
        component_index: usize,
    },
}

impl fmt::Display for GradientConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::DuplicateExpectedAtomId { atom_id } => tr_args(
                "simulation-error-duplicate-expected-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::GradientCountMismatch { expected, actual } => tr_args(
                "simulation-error-gradient-count-mismatch",
                &crate::i18n_args!(
                    "actual" => actual.to_string(),
                    "expected" => expected.to_string(),
                ),
            ),
            Self::DuplicateGradientAtomId { atom_id } => tr_args(
                "simulation-error-duplicate-gradient-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::NonFiniteGradientComponent {
                atom_id,
                component_index,
                value,
            } => tr_args(
                "simulation-error-non-finite-gradient-component",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                    "value" => value.to_string(),
                    "gradient-unit" => "Hartree/Bohr",
                ),
            ),
            Self::UnexpectedGradientAtomId { atom_id } => tr_args(
                "simulation-error-unexpected-gradient-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::MissingGradientAtomId { atom_id } => tr_args(
                "simulation-error-missing-gradient-atom-id",
                &crate::i18n_args!("atom-id" => atom_id.to_string()),
            ),
            Self::NonFiniteConvertedForceComponent {
                atom_id,
                component_index,
            } => tr_args(
                "simulation-error-non-finite-converted-force-component",
                &crate::i18n_args!(
                    "component-index" => component_index.to_string(),
                    "atom-id" => atom_id.to_string(),
                    "force-unit" => "eV/Å",
                ),
            ),
        };
        f.write_str(&text)
    }
}

impl std::error::Error for GradientConversionError {}

fn require_finite(
    value: f64,
    make_error: impl FnOnce() -> IntegrationError,
) -> Result<f64, IntegrationError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(make_error())
    }
}

fn validate_timestep(timestep_fs: f64) -> Result<f64, IntegrationError> {
    if !timestep_fs.is_finite() {
        return Err(IntegrationError::NonFiniteTimestep { value: timestep_fs });
    }
    if timestep_fs <= 0.0 {
        return Err(IntegrationError::NonPositiveTimestep { value: timestep_fs });
    }
    Ok(timestep_fs)
}

fn validate_mass(atom_id: AtomId, mass_atomic_mass_units: f64) -> Result<(), IntegrationError> {
    if !mass_atomic_mass_units.is_finite() {
        return Err(IntegrationError::NonFiniteMass {
            atom_id,
            value: mass_atomic_mass_units,
        });
    }
    if mass_atomic_mass_units <= 0.0 {
        return Err(IntegrationError::NonPositiveMass {
            atom_id,
            value: mass_atomic_mass_units,
        });
    }
    Ok(())
}

fn validate_atom_batch(
    atoms: &[IntegratorAtomInput],
) -> Result<BTreeSet<AtomId>, IntegrationError> {
    let mut atom_ids = BTreeSet::new();
    for atom in atoms {
        validate_mass(atom.atom_id, atom.mass_atomic_mass_units)?;
        if !atom_ids.insert(atom.atom_id) {
            return Err(IntegrationError::DuplicateInputAtomId {
                atom_id: atom.atom_id,
            });
        }
    }
    Ok(atom_ids)
}

fn validate_keyed_forces(
    evaluation: ForceEvaluation,
    forces: &[KeyedForce],
    atom_ids: &BTreeSet<AtomId>,
) -> Result<BTreeMap<AtomId, [f64; 3]>, IntegrationError> {
    if forces.len() != atom_ids.len() {
        return Err(IntegrationError::ForceCountMismatch {
            evaluation,
            expected: atom_ids.len(),
            actual: forces.len(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for force in forces {
        if !seen_ids.insert(force.atom_id) {
            return Err(IntegrationError::DuplicateForceAtomId {
                evaluation,
                atom_id: force.atom_id,
            });
        }
    }

    for force in forces {
        for (component_index, value) in force.force_ev_per_angstrom.iter().copied().enumerate() {
            if !value.is_finite() {
                return Err(IntegrationError::NonFiniteForceComponent {
                    evaluation,
                    atom_id: force.atom_id,
                    component_index,
                    value,
                });
            }
        }
    }

    for force in forces {
        if !atom_ids.contains(&force.atom_id) {
            return Err(IntegrationError::UnexpectedForceAtomId {
                evaluation,
                atom_id: force.atom_id,
            });
        }
    }

    let mut forces_by_atom = BTreeMap::new();
    for force in forces {
        let previous = forces_by_atom.insert(force.atom_id, force.force_ev_per_angstrom);
        debug_assert!(previous.is_none(), "duplicate IDs were rejected above");
    }

    for atom_id in atom_ids {
        if !forces_by_atom.contains_key(atom_id) {
            return Err(IntegrationError::MissingForceAtomId {
                evaluation,
                atom_id: *atom_id,
            });
        }
    }

    Ok(forces_by_atom)
}

fn validate_end_positions(
    end_positions: &[IntegratedPosition],
    atom_ids: &BTreeSet<AtomId>,
) -> Result<BTreeMap<AtomId, Position>, IntegrationError> {
    if end_positions.len() != atom_ids.len() {
        return Err(IntegrationError::EndPositionCountMismatch {
            expected: atom_ids.len(),
            actual: end_positions.len(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for end_position in end_positions {
        if !seen_ids.insert(end_position.atom_id) {
            return Err(IntegrationError::DuplicateEndPositionAtomId {
                atom_id: end_position.atom_id,
            });
        }
    }

    for end_position in end_positions {
        if !atom_ids.contains(&end_position.atom_id) {
            return Err(IntegrationError::UnexpectedEndPositionAtomId {
                atom_id: end_position.atom_id,
            });
        }
    }

    let mut positions_by_atom = BTreeMap::new();
    for end_position in end_positions {
        let previous = positions_by_atom.insert(end_position.atom_id, end_position.position);
        debug_assert!(previous.is_none(), "duplicate IDs were rejected above");
    }

    for atom_id in atom_ids {
        if !positions_by_atom.contains_key(atom_id) {
            return Err(IntegrationError::MissingEndPositionAtomId { atom_id: *atom_id });
        }
    }

    Ok(positions_by_atom)
}

fn acceleration_component(
    force_component_ev_per_angstrom: f64,
    mass_atomic_mass_units: f64,
    atom_id: AtomId,
    component_index: usize,
    evaluation: ForceEvaluation,
) -> Result<f64, IntegrationError> {
    // This operation order is deliberate and documented: force/mass first,
    // then conversion into Å/fs². It makes both division overflow and
    // conversion overflow observable instead of relying on a precombined mass
    // conversion whose rounding would be harder to explain.
    let force_per_mass = require_finite(
        force_component_ev_per_angstrom / mass_atomic_mass_units,
        || IntegrationError::NonFiniteAccelerationComponent {
            evaluation,
            atom_id,
            component_index,
        },
    )?;
    require_finite(
        force_per_mass * EV_PER_ANGSTROM_PER_U_TO_ANGSTROM_PER_FS_SQUARED,
        || IntegrationError::NonFiniteAccelerationComponent {
            evaluation,
            atom_id,
            component_index,
        },
    )
}

fn end_position_component(
    initial_position: f64,
    initial_velocity: f64,
    initial_acceleration: f64,
    timestep_fs: f64,
    atom_id: AtomId,
    component_index: usize,
) -> Result<f64, IntegrationError> {
    let velocity_displacement = require_finite(initial_velocity * timestep_fs, || {
        IntegrationError::NonFinitePositionCalculation {
            atom_id,
            component_index,
        }
    })?;
    let timestep_squared = require_finite(timestep_fs * timestep_fs, || {
        IntegrationError::NonFinitePositionCalculation {
            atom_id,
            component_index,
        }
    })?;
    let half_acceleration = require_finite(0.5 * initial_acceleration, || {
        IntegrationError::NonFinitePositionCalculation {
            atom_id,
            component_index,
        }
    })?;
    let acceleration_displacement = require_finite(half_acceleration * timestep_squared, || {
        IntegrationError::NonFinitePositionCalculation {
            atom_id,
            component_index,
        }
    })?;
    let position_after_drift = require_finite(initial_position + velocity_displacement, || {
        IntegrationError::NonFinitePositionCalculation {
            atom_id,
            component_index,
        }
    })?;
    require_finite(position_after_drift + acceleration_displacement, || {
        IntegrationError::NonFinitePositionCalculation {
            atom_id,
            component_index,
        }
    })
}

fn finish_velocity_component(
    initial_velocity: f64,
    initial_acceleration: f64,
    end_acceleration: f64,
    timestep_fs: f64,
    atom_id: AtomId,
    component_index: usize,
) -> Result<f64, IntegrationError> {
    let acceleration_sum = require_finite(initial_acceleration + end_acceleration, || {
        IntegrationError::NonFiniteVelocityCalculation {
            atom_id,
            component_index,
        }
    })?;
    let mean_acceleration = require_finite(0.5 * acceleration_sum, || {
        IntegrationError::NonFiniteVelocityCalculation {
            atom_id,
            component_index,
        }
    })?;
    let velocity_change = require_finite(mean_acceleration * timestep_fs, || {
        IntegrationError::NonFiniteVelocityCalculation {
            atom_id,
            component_index,
        }
    })?;
    require_finite(initial_velocity + velocity_change, || {
        IntegrationError::NonFiniteVelocityCalculation {
            atom_id,
            component_index,
        }
    })
}

fn construct_position(atom_id: AtomId, components: [f64; 3]) -> Result<Position, IntegrationError> {
    for (component_index, value) in components.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(IntegrationError::NonFinitePositionCalculation {
                atom_id,
                component_index,
            });
        }
    }
    Position::new(components[0], components[1], components[2])
        .map_err(|_| IntegrationError::PositionConstructionRejected { atom_id })
}

fn construct_velocity(atom_id: AtomId, components: [f64; 3]) -> Result<Velocity, IntegrationError> {
    for (component_index, value) in components.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(IntegrationError::NonFiniteVelocityCalculation {
                atom_id,
                component_index,
            });
        }
    }
    Velocity::new(components[0], components[1], components[2])
        .map_err(|_| IntegrationError::VelocityConstructionRejected { atom_id })
}

/// Computes end positions for one velocity-Verlet step.
///
/// This is only the first half of velocity Verlet. It deliberately cannot
/// produce final velocities because forces at the end positions do not exist
/// yet. `initial_forces` must be `F0`, evaluated at the initial positions, and
/// uses the keyed representation documented at the module level.
///
/// The returned vector follows `atoms` order. Empty atom and force slices form
/// a valid zero-atom integration step and return an empty vector.
///
/// Validation is deterministic: timestep, atom masses/duplicate IDs, force
/// count, duplicate force IDs, force component finiteness, unknown force IDs,
/// and missing force IDs are checked in that order before any integration
/// arithmetic begins.
pub fn velocity_verlet_positions(
    atoms: &[IntegratorAtomInput],
    timestep_fs: f64,
    initial_forces: &[KeyedForce],
) -> Result<Vec<IntegratedPosition>, IntegrationError> {
    let timestep_fs = validate_timestep(timestep_fs)?;
    let atom_ids = validate_atom_batch(atoms)?;
    let initial_forces_by_atom =
        validate_keyed_forces(ForceEvaluation::InitialPositions, initial_forces, &atom_ids)?;

    let mut end_positions = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let force = initial_forces_by_atom.get(&atom.atom_id).copied().ok_or(
            IntegrationError::MissingForceAtomId {
                evaluation: ForceEvaluation::InitialPositions,
                atom_id: atom.atom_id,
            },
        )?;

        let mut acceleration = [0.0; 3];
        for (component_index, force_component) in force.iter().copied().enumerate() {
            acceleration[component_index] = acceleration_component(
                force_component,
                atom.mass_atomic_mass_units,
                atom.atom_id,
                component_index,
                ForceEvaluation::InitialPositions,
            )?;
        }

        let initial_position = [
            atom.position.x().value(),
            atom.position.y().value(),
            atom.position.z().value(),
        ];
        let initial_velocity = [
            atom.velocity.x().value(),
            atom.velocity.y().value(),
            atom.velocity.z().value(),
        ];
        let mut end_position_components = [0.0; 3];
        for (component_index, output) in end_position_components.iter_mut().enumerate() {
            *output = end_position_component(
                initial_position[component_index],
                initial_velocity[component_index],
                acceleration[component_index],
                timestep_fs,
                atom.atom_id,
                component_index,
            )?;
        }

        end_positions.push(IntegratedPosition::new(
            atom.atom_id,
            construct_position(atom.atom_id, end_position_components)?,
        ));
    }

    Ok(end_positions)
}

/// Finishes one velocity-Verlet step after end-position forces are known.
///
/// `atoms`, `timestep_fs`, and `initial_forces` must be the same values used
/// for [`velocity_verlet_positions`]. `end_positions` must be the keyed end
/// positions produced by that call, and `final_forces` must be `F1` evaluated
/// at those end positions. The final position carried into each output state is
/// copied from `end_positions`; this phase does not recompute or correct it.
///
/// The returned vector follows `atoms` order. Empty input batches form a valid
/// zero-atom step and return an empty vector.
///
/// All input shape and value validation is completed before any arithmetic.
/// Validation order is timestep, atom masses/duplicate IDs, initial-force
/// batch, end-position batch, and end-force batch, with the keyed-batch checks
/// in the order documented for [`velocity_verlet_positions`].
pub fn velocity_verlet_finish(
    atoms: &[IntegratorAtomInput],
    timestep_fs: f64,
    initial_forces: &[KeyedForce],
    end_positions: &[IntegratedPosition],
    final_forces: &[KeyedForce],
) -> Result<Vec<IntegratedAtomState>, IntegrationError> {
    let timestep_fs = validate_timestep(timestep_fs)?;
    let atom_ids = validate_atom_batch(atoms)?;
    let initial_forces_by_atom =
        validate_keyed_forces(ForceEvaluation::InitialPositions, initial_forces, &atom_ids)?;
    let end_positions_by_atom = validate_end_positions(end_positions, &atom_ids)?;
    let final_forces_by_atom =
        validate_keyed_forces(ForceEvaluation::EndPositions, final_forces, &atom_ids)?;

    let mut integrated_states = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let initial_force = initial_forces_by_atom.get(&atom.atom_id).copied().ok_or(
            IntegrationError::MissingForceAtomId {
                evaluation: ForceEvaluation::InitialPositions,
                atom_id: atom.atom_id,
            },
        )?;
        let final_force = final_forces_by_atom.get(&atom.atom_id).copied().ok_or(
            IntegrationError::MissingForceAtomId {
                evaluation: ForceEvaluation::EndPositions,
                atom_id: atom.atom_id,
            },
        )?;
        let end_position = end_positions_by_atom.get(&atom.atom_id).copied().ok_or(
            IntegrationError::MissingEndPositionAtomId {
                atom_id: atom.atom_id,
            },
        )?;

        let initial_velocity = [
            atom.velocity.x().value(),
            atom.velocity.y().value(),
            atom.velocity.z().value(),
        ];
        let mut end_velocity_components = [0.0; 3];
        for (component_index, output) in end_velocity_components.iter_mut().enumerate() {
            let initial_acceleration = acceleration_component(
                initial_force[component_index],
                atom.mass_atomic_mass_units,
                atom.atom_id,
                component_index,
                ForceEvaluation::InitialPositions,
            )?;
            let end_acceleration = acceleration_component(
                final_force[component_index],
                atom.mass_atomic_mass_units,
                atom.atom_id,
                component_index,
                ForceEvaluation::EndPositions,
            )?;
            *output = finish_velocity_component(
                initial_velocity[component_index],
                initial_acceleration,
                end_acceleration,
                timestep_fs,
                atom.atom_id,
                component_index,
            )?;
        }

        integrated_states.push(IntegratedAtomState::new(
            atom.atom_id,
            end_position,
            construct_velocity(atom.atom_id, end_velocity_components)?,
        ));
    }

    Ok(integrated_states)
}

/// Converts one keyed Hartree/Bohr energy gradient to a keyed force in eV/Å.
///
/// The conversion is `F = -gradient * (eV per Hartree) / (Å per Bohr)` using
/// [`HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM`]. Component finiteness is validated
/// before multiplication, and overflow of the converted force is rejected.
pub fn keyed_gradient_hartree_per_bohr_to_force_ev_per_angstrom(
    keyed_gradient: KeyedGradient,
) -> Result<KeyedForce, GradientConversionError> {
    let mut force_ev_per_angstrom = [0.0; 3];
    for (component_index, gradient_component) in keyed_gradient
        .gradient_hartree_per_bohr
        .iter()
        .copied()
        .enumerate()
    {
        if !gradient_component.is_finite() {
            return Err(GradientConversionError::NonFiniteGradientComponent {
                atom_id: keyed_gradient.atom_id,
                component_index,
                value: gradient_component,
            });
        }

        let converted_force_component = -(gradient_component * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM);
        if !converted_force_component.is_finite() {
            return Err(GradientConversionError::NonFiniteConvertedForceComponent {
                atom_id: keyed_gradient.atom_id,
                component_index,
            });
        }
        force_ev_per_angstrom[component_index] = converted_force_component;
    }

    Ok(KeyedForce::new(
        keyed_gradient.atom_id,
        force_ev_per_angstrom,
    ))
}

/// Converts a keyed Hartree/Bohr gradient batch to keyed forces in eV/Å.
///
/// `expected_atom_ids` defines the required shape and the output order. The
/// gradient batch itself may be in any order but must contain exactly that set
/// of IDs once each. The expected-ID list is checked for duplicates first,
/// followed by gradient count, duplicate gradient IDs, component finiteness,
/// unknown IDs, and missing IDs. Conversion arithmetic starts only after this
/// shape validation is complete. Empty expected and gradient slices are valid
/// and return an empty force vector.
pub fn keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(
    expected_atom_ids: &[AtomId],
    keyed_gradients: &[KeyedGradient],
) -> Result<Vec<KeyedForce>, GradientConversionError> {
    let mut expected_id_set = BTreeSet::new();
    for atom_id in expected_atom_ids {
        if !expected_id_set.insert(*atom_id) {
            return Err(GradientConversionError::DuplicateExpectedAtomId { atom_id: *atom_id });
        }
    }

    if keyed_gradients.len() != expected_atom_ids.len() {
        return Err(GradientConversionError::GradientCountMismatch {
            expected: expected_atom_ids.len(),
            actual: keyed_gradients.len(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for gradient in keyed_gradients {
        if !seen_ids.insert(gradient.atom_id) {
            return Err(GradientConversionError::DuplicateGradientAtomId {
                atom_id: gradient.atom_id,
            });
        }
    }

    for gradient in keyed_gradients {
        for (component_index, value) in gradient
            .gradient_hartree_per_bohr
            .iter()
            .copied()
            .enumerate()
        {
            if !value.is_finite() {
                return Err(GradientConversionError::NonFiniteGradientComponent {
                    atom_id: gradient.atom_id,
                    component_index,
                    value,
                });
            }
        }
    }

    for gradient in keyed_gradients {
        if !expected_id_set.contains(&gradient.atom_id) {
            return Err(GradientConversionError::UnexpectedGradientAtomId {
                atom_id: gradient.atom_id,
            });
        }
    }

    let mut gradients_by_atom = BTreeMap::new();
    for gradient in keyed_gradients {
        let previous =
            gradients_by_atom.insert(gradient.atom_id, gradient.gradient_hartree_per_bohr);
        debug_assert!(previous.is_none(), "duplicate IDs were rejected above");
    }

    for atom_id in expected_atom_ids {
        if !gradients_by_atom.contains_key(atom_id) {
            return Err(GradientConversionError::MissingGradientAtomId { atom_id: *atom_id });
        }
    }

    let mut converted_forces = Vec::with_capacity(expected_atom_ids.len());
    for atom_id in expected_atom_ids {
        let gradient = gradients_by_atom
            .get(atom_id)
            .copied()
            .ok_or(GradientConversionError::MissingGradientAtomId { atom_id: *atom_id })?;
        converted_forces.push(keyed_gradient_hartree_per_bohr_to_force_ev_per_angstrom(
            KeyedGradient::new(*atom_id, gradient),
        )?);
    }

    Ok(converted_forces)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ACCELERATION_COEFFICIENT: f64 = 0.009_648_533_202_185_007;
    const TEST_GRADIENT_CONVERSION: f64 = 51.422_067_476_325_886;

    fn atom(
        raw_id: u64,
        position: [f64; 3],
        velocity: [f64; 3],
        mass_atomic_mass_units: f64,
    ) -> IntegratorAtomInput {
        IntegratorAtomInput::from_raw_parts(
            AtomId::new(raw_id).expect("test IDs are nonzero"),
            Position::new(position[0], position[1], position[2])
                .expect("test positions are finite"),
            Velocity::new(velocity[0], velocity[1], velocity[2])
                .expect("test velocities are finite"),
            mass_atomic_mass_units,
        )
    }

    fn atom_id(raw_id: u64) -> AtomId {
        AtomId::new(raw_id).expect("test IDs are nonzero")
    }

    fn force(raw_id: u64, components: [f64; 3]) -> KeyedForce {
        KeyedForce::new(atom_id(raw_id), components)
    }

    fn gradient(raw_id: u64, components: [f64; 3]) -> KeyedGradient {
        KeyedGradient::new(atom_id(raw_id), components)
    }

    fn end_position(raw_id: u64, position: [f64; 3]) -> IntegratedPosition {
        IntegratedPosition::new(
            atom_id(raw_id),
            Position::new(position[0], position[1], position[2])
                .expect("test end positions are finite"),
        )
    }

    fn position_components(position: Position) -> [f64; 3] {
        [
            position.x().value(),
            position.y().value(),
            position.z().value(),
        ]
    }

    fn velocity_components(velocity: Velocity) -> [f64; 3] {
        [
            velocity.x().value(),
            velocity.y().value(),
            velocity.z().value(),
        ]
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }

    #[test]
    fn acceleration_and_gradient_conversion_constants_match_documented_values() {
        assert_close(
            EV_PER_ANGSTROM_PER_U_TO_ANGSTROM_PER_FS_SQUARED,
            TEST_ACCELERATION_COEFFICIENT,
            1.0e-17,
        );
        assert_close(
            HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
            TEST_GRADIENT_CONVERSION,
            1.0e-12,
        );
    }

    #[test]
    fn constant_acceleration_matches_analytic_position_and_velocity() {
        let atoms = vec![atom(1, [1.0, -2.0, 0.5], [0.1, -0.2, 0.3], 2.0)];
        let initial_forces = vec![force(1, [2.0, -4.0, 0.0])];
        let end_forces = initial_forces.clone();
        let dt = 0.5;

        let positions = velocity_verlet_positions(&atoms, dt, &initial_forces).unwrap();
        let states =
            velocity_verlet_finish(&atoms, dt, &initial_forces, &positions, &end_forces).unwrap();

        assert_eq!(positions.len(), 1);
        assert_eq!(states.len(), 1);
        assert_eq!(positions[0].atom_id(), atom_id(1));
        assert_eq!(states[0].atom_id(), atom_id(1));

        // F/m is [1, -2, 0] (eV/Å)/u, so acceleration is the conversion
        // coefficient times those values.
        let ax = TEST_ACCELERATION_COEFFICIENT;
        let ay = -2.0 * TEST_ACCELERATION_COEFFICIENT;
        let expected_position = [
            1.0 + 0.1 * dt + 0.5 * ax * dt * dt,
            -2.0 - 0.2 * dt + 0.5 * ay * dt * dt,
            0.5 + 0.3 * dt,
        ];
        let expected_velocity = [0.1 + ax * dt, -0.2 + ay * dt, 0.3];

        let actual_position = position_components(states[0].position());
        let actual_velocity = velocity_components(states[0].velocity());
        for component in 0..3 {
            assert_close(
                position_components(positions[0].position())[component],
                expected_position[component],
                2.0e-15,
            );
            assert_close(
                actual_position[component],
                expected_position[component],
                2.0e-15,
            );
            assert_close(
                actual_velocity[component],
                expected_velocity[component],
                2.0e-15,
            );
        }
    }

    #[test]
    fn zero_forces_preserve_velocity_and_produce_inertial_positions() {
        let atoms = vec![atom(1, [1.0, 2.0, 3.0], [0.01, -0.02, 0.03], 12.0)];
        let zero_forces = vec![force(1, [0.0, 0.0, 0.0])];
        let dt = 0.5;

        let positions = velocity_verlet_positions(&atoms, dt, &zero_forces).unwrap();
        let states =
            velocity_verlet_finish(&atoms, dt, &zero_forces, &positions, &zero_forces).unwrap();

        let expected_position = [1.005, 1.99, 3.015];
        let expected_velocity = [0.01, -0.02, 0.03];
        for component in 0..3 {
            assert_close(
                position_components(states[0].position())[component],
                expected_position[component],
                1.0e-15,
            );
            assert_close(
                velocity_components(states[0].velocity())[component],
                expected_velocity[component],
                1.0e-15,
            );
        }
    }

    #[test]
    fn integrated_atom_state_with_velocity_replaces_only_velocity() {
        let atoms = vec![atom(1, [1.0, 2.0, 3.0], [0.01, -0.02, 0.03], 12.0)];
        let zero_forces = vec![force(1, [0.0, 0.0, 0.0])];
        let positions = velocity_verlet_positions(&atoms, 0.5, &zero_forces).unwrap();
        let states =
            velocity_verlet_finish(&atoms, 0.5, &zero_forces, &positions, &zero_forces).unwrap();
        let replacement_velocity = Velocity::new(-0.4, 0.5, -0.6).unwrap();

        let replaced = states[0].with_velocity(replacement_velocity);

        assert_eq!(replaced.atom_id(), states[0].atom_id());
        assert_eq!(replaced.position(), states[0].position());
        assert_eq!(replaced.velocity(), replacement_velocity);
    }

    #[test]
    fn finish_uses_half_of_end_force_rather_than_constant_initial_force() {
        let atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0)];
        let initial_forces = vec![force(1, [0.0, 0.0, 0.0])];
        let end_forces = vec![force(1, [1.0, 0.0, 0.0])];
        let dt = 0.5;

        let positions = velocity_verlet_positions(&atoms, dt, &initial_forces).unwrap();
        assert_close(
            position_components(positions[0].position())[0],
            0.0,
            1.0e-18,
        );

        let states =
            velocity_verlet_finish(&atoms, dt, &initial_forces, &positions, &end_forces).unwrap();
        let half_end_force_velocity = 0.5 * TEST_ACCELERATION_COEFFICIENT * dt;
        let full_end_force_velocity = TEST_ACCELERATION_COEFFICIENT * dt;
        let actual = velocity_components(states[0].velocity())[0];

        assert_close(actual, half_end_force_velocity, 1.0e-15);
        assert!(
            (actual - full_end_force_velocity).abs() > 1.0e-6,
            "using the full end force would double the correct velocity change"
        );
        assert!(
            actual.abs() > 1.0e-6,
            "a constant-force/Euler update using only zero F0 would leave velocity unchanged"
        );
    }

    #[test]
    fn keyed_force_order_is_irrelevant_but_output_follows_atom_order() {
        let atoms = vec![
            atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            atom(2, [10.0, 0.0, 0.0], [0.0, 0.0, 0.0], 2.0),
        ];
        // Deliberately reverse the keyed force order.
        let initial_forces = vec![force(2, [4.0, 0.0, 0.0]), force(1, [1.0, 0.0, 0.0])];
        let end_forces = vec![force(2, [4.0, 0.0, 0.0]), force(1, [1.0, 0.0, 0.0])];
        let dt = 0.5;

        let positions = velocity_verlet_positions(&atoms, dt, &initial_forces).unwrap();
        // End positions are keyed too: reversing their slice order must not
        // change which position belongs to which atom.
        let reversed_positions = positions.iter().rev().copied().collect::<Vec<_>>();
        let states = velocity_verlet_finish(
            &atoms,
            dt,
            &initial_forces,
            &reversed_positions,
            &end_forces,
        )
        .unwrap();

        assert_eq!(positions[0].atom_id(), atom_id(1));
        assert_eq!(positions[1].atom_id(), atom_id(2));
        assert_eq!(states[0].atom_id(), atom_id(1));
        assert_eq!(states[1].atom_id(), atom_id(2));

        let dt2 = dt * dt;
        let atom1_dx = 0.5 * TEST_ACCELERATION_COEFFICIENT * dt2;
        let atom2_dx = 0.5 * (2.0 * TEST_ACCELERATION_COEFFICIENT) * dt2;
        assert_close(
            position_components(positions[0].position())[0],
            atom1_dx,
            2.0e-15,
        );
        assert_close(
            position_components(positions[1].position())[0],
            10.0 + atom2_dx,
            2.0e-15,
        );
    }

    #[test]
    fn duplicate_input_atom_ids_are_rejected() {
        let atoms = vec![
            atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            atom(1, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
        ];
        let forces = vec![force(1, [0.0, 0.0, 0.0]), force(1, [0.0, 0.0, 0.0])];

        assert_eq!(
            velocity_verlet_positions(&atoms, 0.5, &forces).unwrap_err(),
            IntegrationError::DuplicateInputAtomId {
                atom_id: atom_id(1)
            }
        );
    }

    #[test]
    fn force_count_duplicate_unknown_and_nonfinite_entries_are_rejected() {
        let atoms = vec![
            atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            atom(2, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
        ];

        assert_eq!(
            velocity_verlet_positions(&atoms, 0.5, &[]).unwrap_err(),
            IntegrationError::ForceCountMismatch {
                evaluation: ForceEvaluation::InitialPositions,
                expected: 2,
                actual: 0,
            }
        );

        let duplicate_forces = vec![force(1, [0.0, 0.0, 0.0]), force(1, [0.0, 0.0, 0.0])];
        assert_eq!(
            velocity_verlet_positions(&atoms, 0.5, &duplicate_forces).unwrap_err(),
            IntegrationError::DuplicateForceAtomId {
                evaluation: ForceEvaluation::InitialPositions,
                atom_id: atom_id(1),
            }
        );

        let unknown_forces = vec![force(1, [0.0, 0.0, 0.0]), force(3, [0.0, 0.0, 0.0])];
        assert_eq!(
            velocity_verlet_positions(&atoms, 0.5, &unknown_forces).unwrap_err(),
            IntegrationError::UnexpectedForceAtomId {
                evaluation: ForceEvaluation::InitialPositions,
                atom_id: atom_id(3),
            }
        );

        let nonfinite_forces = vec![force(1, [0.0, f64::NAN, 0.0]), force(2, [0.0, 0.0, 0.0])];
        match velocity_verlet_positions(&atoms, 0.5, &nonfinite_forces).unwrap_err() {
            IntegrationError::NonFiniteForceComponent {
                evaluation,
                atom_id: rejected_atom,
                component_index,
                value,
            } => {
                assert_eq!(evaluation, ForceEvaluation::InitialPositions);
                assert_eq!(rejected_atom, atom_id(1));
                assert_eq!(component_index, 1);
                assert!(value.is_nan());
            }
            other => panic!("expected nonfinite force rejection, got {other:?}"),
        }
    }

    #[test]
    fn finish_reports_end_force_batch_errors_with_end_evaluation_phase() {
        let atoms = vec![
            atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            atom(2, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
        ];
        let initial_forces = vec![force(1, [0.0, 0.0, 0.0]), force(2, [0.0, 0.0, 0.0])];
        let positions = velocity_verlet_positions(&atoms, 0.5, &initial_forces).unwrap();
        let short_end_forces = vec![force(1, [0.0, 0.0, 0.0])];

        assert_eq!(
            velocity_verlet_finish(&atoms, 0.5, &initial_forces, &positions, &short_end_forces)
                .unwrap_err(),
            IntegrationError::ForceCountMismatch {
                evaluation: ForceEvaluation::EndPositions,
                expected: 2,
                actual: 1,
            }
        );
    }

    #[test]
    fn end_position_count_duplicate_and_unknown_entries_are_rejected() {
        let atoms = vec![
            atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
            atom(2, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0),
        ];
        let zero_forces = vec![force(1, [0.0, 0.0, 0.0]), force(2, [0.0, 0.0, 0.0])];

        let short_positions = vec![end_position(1, [0.0, 0.0, 0.0])];
        assert_eq!(
            velocity_verlet_finish(&atoms, 0.5, &zero_forces, &short_positions, &zero_forces)
                .unwrap_err(),
            IntegrationError::EndPositionCountMismatch {
                expected: 2,
                actual: 1,
            }
        );

        let duplicate_positions = vec![
            end_position(1, [0.0, 0.0, 0.0]),
            end_position(1, [0.0, 0.0, 0.0]),
        ];
        assert_eq!(
            velocity_verlet_finish(
                &atoms,
                0.5,
                &zero_forces,
                &duplicate_positions,
                &zero_forces
            )
            .unwrap_err(),
            IntegrationError::DuplicateEndPositionAtomId {
                atom_id: atom_id(1),
            }
        );

        let unknown_positions = vec![
            end_position(1, [0.0, 0.0, 0.0]),
            end_position(3, [0.0, 0.0, 0.0]),
        ];
        assert_eq!(
            velocity_verlet_finish(&atoms, 0.5, &zero_forces, &unknown_positions, &zero_forces)
                .unwrap_err(),
            IntegrationError::UnexpectedEndPositionAtomId {
                atom_id: atom_id(3),
            }
        );
    }

    #[test]
    fn invalid_timesteps_and_masses_are_rejected_before_integration() {
        let atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0)];
        let forces = vec![force(1, [0.0, 0.0, 0.0])];

        match velocity_verlet_positions(&atoms, f64::NAN, &forces).unwrap_err() {
            IntegrationError::NonFiniteTimestep { value } => assert!(value.is_nan()),
            other => panic!("expected nonfinite timestep rejection, got {other:?}"),
        }
        assert_eq!(
            velocity_verlet_positions(&atoms, f64::INFINITY, &forces).unwrap_err(),
            IntegrationError::NonFiniteTimestep {
                value: f64::INFINITY
            }
        );
        assert_eq!(
            velocity_verlet_positions(&atoms, 0.0, &forces).unwrap_err(),
            IntegrationError::NonPositiveTimestep { value: 0.0 }
        );
        assert_eq!(
            velocity_verlet_positions(&atoms, -0.5, &forces).unwrap_err(),
            IntegrationError::NonPositiveTimestep { value: -0.5 }
        );

        for bad_mass in [0.0, -1.0] {
            let bad_atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], bad_mass)];
            assert_eq!(
                velocity_verlet_positions(&bad_atoms, 0.5, &forces).unwrap_err(),
                IntegrationError::NonPositiveMass {
                    atom_id: atom_id(1),
                    value: bad_mass,
                }
            );
        }

        let nan_mass_atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], f64::NAN)];
        match velocity_verlet_positions(&nan_mass_atoms, 0.5, &forces).unwrap_err() {
            IntegrationError::NonFiniteMass {
                atom_id: rejected_atom,
                value,
            } => {
                assert_eq!(rejected_atom, atom_id(1));
                assert!(value.is_nan());
            }
            other => panic!("expected nonfinite mass rejection, got {other:?}"),
        }

        let infinite_mass_atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], f64::INFINITY)];
        assert_eq!(
            velocity_verlet_positions(&infinite_mass_atoms, 0.5, &forces).unwrap_err(),
            IntegrationError::NonFiniteMass {
                atom_id: atom_id(1),
                value: f64::INFINITY,
            }
        );
    }

    #[test]
    fn arithmetic_overflow_is_rejected_before_domain_construction() {
        let zero_force = vec![force(1, [0.0, 0.0, 0.0])];
        let huge_position_atoms = vec![atom(1, [f64::MAX, 0.0, 0.0], [f64::MAX, 0.0, 0.0], 1.0)];
        match velocity_verlet_positions(&huge_position_atoms, 2.0, &zero_force).unwrap_err() {
            IntegrationError::NonFinitePositionCalculation {
                atom_id: rejected_atom,
                component_index,
            } => {
                assert_eq!(rejected_atom, atom_id(1));
                assert_eq!(component_index, 0);
            }
            other => panic!("expected position overflow rejection, got {other:?}"),
        }

        let tiny_mass_atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0e-300)];
        let huge_force = vec![force(1, [1.0e300, 0.0, 0.0])];
        assert_eq!(
            velocity_verlet_positions(&tiny_mass_atoms, 0.5, &huge_force).unwrap_err(),
            IntegrationError::NonFiniteAccelerationComponent {
                evaluation: ForceEvaluation::InitialPositions,
                atom_id: atom_id(1),
                component_index: 0,
            }
        );

        let normal_atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0)];
        let moderate_force = vec![force(1, [1.0e300, 0.0, 0.0])];
        let positions = vec![end_position(1, [0.0, 0.0, 0.0])];
        assert_eq!(
            velocity_verlet_finish(
                &normal_atoms,
                1.0e300,
                &moderate_force,
                &positions,
                &moderate_force,
            )
            .unwrap_err(),
            IntegrationError::NonFiniteVelocityCalculation {
                atom_id: atom_id(1),
                component_index: 0,
            }
        );
    }

    #[test]
    fn gradient_conversion_applies_negative_sign_and_documented_units() {
        let converted =
            keyed_gradient_hartree_per_bohr_to_force_ev_per_angstrom(gradient(1, [1.0, -2.0, 0.5]))
                .unwrap();

        assert_eq!(converted.atom_id(), atom_id(1));
        let expected = [
            -TEST_GRADIENT_CONVERSION,
            2.0 * TEST_GRADIENT_CONVERSION,
            -0.5 * TEST_GRADIENT_CONVERSION,
        ];
        for (actual, expected) in converted.force_ev_per_angstrom().into_iter().zip(expected) {
            assert_close(actual, expected, 1.0e-12);
        }
    }

    #[test]
    fn keyed_gradient_batch_validates_shape_and_outputs_expected_order() {
        let expected_ids = vec![atom_id(1), atom_id(2)];
        let gradients = vec![gradient(2, [0.0, -1.0, 0.0]), gradient(1, [0.5, 0.0, 0.0])];
        let converted =
            keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(&expected_ids, &gradients)
                .unwrap();

        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0].atom_id(), atom_id(1));
        assert_eq!(converted[1].atom_id(), atom_id(2));
        assert_close(
            converted[0].force_ev_per_angstrom()[0],
            -0.5 * TEST_GRADIENT_CONVERSION,
            1.0e-12,
        );
        assert_close(
            converted[1].force_ev_per_angstrom()[1],
            TEST_GRADIENT_CONVERSION,
            1.0e-12,
        );

        assert_eq!(
            keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(&expected_ids, &[])
                .unwrap_err(),
            GradientConversionError::GradientCountMismatch {
                expected: 2,
                actual: 0,
            }
        );

        let duplicate_expected_ids = vec![atom_id(1), atom_id(1)];
        assert_eq!(
            keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(
                &duplicate_expected_ids,
                &gradients,
            )
            .unwrap_err(),
            GradientConversionError::DuplicateExpectedAtomId {
                atom_id: atom_id(1),
            }
        );

        let duplicates = vec![gradient(1, [0.0, 0.0, 0.0]), gradient(1, [0.0, 0.0, 0.0])];
        assert_eq!(
            keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(&expected_ids, &duplicates)
                .unwrap_err(),
            GradientConversionError::DuplicateGradientAtomId {
                atom_id: atom_id(1),
            }
        );

        let unknown = vec![gradient(1, [0.0, 0.0, 0.0]), gradient(3, [0.0, 0.0, 0.0])];
        assert_eq!(
            keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(&expected_ids, &unknown)
                .unwrap_err(),
            GradientConversionError::UnexpectedGradientAtomId {
                atom_id: atom_id(3),
            }
        );

        let nonfinite = vec![
            gradient(1, [0.0, f64::INFINITY, 0.0]),
            gradient(2, [0.0, 0.0, 0.0]),
        ];
        match keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(&expected_ids, &nonfinite)
            .unwrap_err()
        {
            GradientConversionError::NonFiniteGradientComponent {
                atom_id: rejected_atom,
                component_index,
                value,
            } => {
                assert_eq!(rejected_atom, atom_id(1));
                assert_eq!(component_index, 1);
                assert_eq!(value, f64::INFINITY);
            }
            other => panic!("expected nonfinite gradient rejection, got {other:?}"),
        }
    }

    #[test]
    fn finite_gradient_conversion_overflow_is_rejected() {
        assert_eq!(
            keyed_gradient_hartree_per_bohr_to_force_ev_per_angstrom(gradient(
                1,
                [f64::MAX, 0.0, 0.0],
            ))
            .unwrap_err(),
            GradientConversionError::NonFiniteConvertedForceComponent {
                atom_id: atom_id(1),
                component_index: 0,
            }
        );
    }

    #[test]
    fn hydrogen_mass_scale_is_physically_reasonable() {
        // Mass of the most abundant hydrogen isotope, ^1H, in unified atomic
        // mass units. A 1 eV/Å force is large on molecular scales, and over a
        // 0.5 fs step it should produce displacement on the order of 1e-3 Å,
        // not angstrom-scale or femtoscale numerical motion.
        let hydrogen_mass_u = 1.007_825_032_23;
        let atoms = vec![atom(1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], hydrogen_mass_u)];
        let forces = vec![force(1, [1.0, 0.0, 0.0])];
        let dt = 0.5;

        let positions = velocity_verlet_positions(&atoms, dt, &forces).unwrap();
        let states = velocity_verlet_finish(&atoms, dt, &forces, &positions, &forces).unwrap();

        let x = position_components(states[0].position())[0];
        let vx = velocity_components(states[0].velocity())[0];
        assert_close(x, 0.001_196_702_415_303_656, 2.0e-15);
        assert_close(vx, 0.004_786_809_661_214_624, 2.0e-15);
        assert!((0.001..0.0015).contains(&x));
        assert!((0.0045..0.005).contains(&vx));
    }

    #[test]
    fn zero_atom_step_is_valid_and_deterministic() {
        let positions = velocity_verlet_positions(&[], 0.5, &[]).unwrap();
        assert!(positions.is_empty());
        let states = velocity_verlet_finish(&[], 0.5, &[], &positions, &[]).unwrap();
        assert!(states.is_empty());

        let converted =
            keyed_gradients_hartree_per_bohr_to_forces_ev_per_angstrom(&[], &[]).unwrap();
        assert!(converted.is_empty());
    }

    #[test]
    fn integration_error_display_matches_default_english_exactly() {
        let id = atom_id(7);
        for (error, expected) in [
            (
                IntegrationError::NonFiniteTimestep { value: f64::NAN },
                "timestep must be finite, got NaN fs",
            ),
            (
                IntegrationError::NonPositiveTimestep { value: 0.0 },
                "timestep must be positive, got 0 fs",
            ),
            (
                IntegrationError::NonFiniteMass {
                    atom_id: id,
                    value: f64::INFINITY,
                },
                "mass for atom atom-7 must be finite, got inf u",
            ),
            (
                IntegrationError::NonPositiveMass {
                    atom_id: id,
                    value: -0.5,
                },
                "mass for atom atom-7 must be positive, got -0.5 u",
            ),
            (
                IntegrationError::DuplicateInputAtomId { atom_id: id },
                "duplicate input atom ID atom-7",
            ),
            (
                IntegrationError::ForceCountMismatch {
                    evaluation: ForceEvaluation::InitialPositions,
                    expected: 2,
                    actual: 1,
                },
                "initial-position force batch has 1 vectors but 2 were expected",
            ),
            (
                IntegrationError::DuplicateForceAtomId {
                    evaluation: ForceEvaluation::EndPositions,
                    atom_id: id,
                },
                "duplicate atom ID atom-7 in end-position force batch",
            ),
            (
                IntegrationError::NonFiniteForceComponent {
                    evaluation: ForceEvaluation::InitialPositions,
                    atom_id: id,
                    component_index: 1,
                    value: f64::NAN,
                },
                "initial-position force component 1 for atom atom-7 must be finite, got NaN eV/Å",
            ),
            (
                IntegrationError::UnexpectedForceAtomId {
                    evaluation: ForceEvaluation::EndPositions,
                    atom_id: id,
                },
                "end-position force batch contains atom atom-7, which is not in the input atom list",
            ),
            (
                IntegrationError::MissingForceAtomId {
                    evaluation: ForceEvaluation::InitialPositions,
                    atom_id: id,
                },
                "initial-position force batch is missing a force for atom atom-7",
            ),
            (
                IntegrationError::EndPositionCountMismatch {
                    expected: 2,
                    actual: 1,
                },
                "end-position batch has 1 positions but 2 were expected",
            ),
            (
                IntegrationError::DuplicateEndPositionAtomId { atom_id: id },
                "duplicate atom ID atom-7 in end-position batch",
            ),
            (
                IntegrationError::UnexpectedEndPositionAtomId { atom_id: id },
                "end-position batch contains atom atom-7, which is not in the input atom list",
            ),
            (
                IntegrationError::MissingEndPositionAtomId { atom_id: id },
                "end-position batch is missing a position for atom atom-7",
            ),
            (
                IntegrationError::NonFiniteAccelerationComponent {
                    evaluation: ForceEvaluation::EndPositions,
                    atom_id: id,
                    component_index: 2,
                },
                "acceleration component 2 for atom atom-7 from the end-position force batch did not produce a finite value",
            ),
            (
                IntegrationError::NonFinitePositionCalculation {
                    atom_id: id,
                    component_index: 0,
                },
                "calculation of end-position component 0 for atom atom-7 did not produce a finite value",
            ),
            (
                IntegrationError::PositionConstructionRejected { atom_id: id },
                "domain position constructor rejected calculated coordinates for atom atom-7",
            ),
            (
                IntegrationError::NonFiniteVelocityCalculation {
                    atom_id: id,
                    component_index: 1,
                },
                "calculation of end-velocity component 1 for atom atom-7 did not produce a finite value",
            ),
            (
                IntegrationError::VelocityConstructionRejected { atom_id: id },
                "domain velocity constructor rejected calculated components for atom atom-7",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }

    #[test]
    fn gradient_conversion_error_display_matches_default_english_exactly() {
        let id = atom_id(7);
        for (error, expected) in [
            (
                GradientConversionError::DuplicateExpectedAtomId { atom_id: id },
                "expected atom ID list contains duplicate atom ID atom-7",
            ),
            (
                GradientConversionError::GradientCountMismatch {
                    expected: 2,
                    actual: 1,
                },
                "gradient batch has 1 vectors but 2 were expected",
            ),
            (
                GradientConversionError::DuplicateGradientAtomId { atom_id: id },
                "duplicate atom ID atom-7 in gradient batch",
            ),
            (
                GradientConversionError::NonFiniteGradientComponent {
                    atom_id: id,
                    component_index: 1,
                    value: f64::NAN,
                },
                "gradient component 1 for atom atom-7 must be finite, got NaN Hartree/Bohr",
            ),
            (
                GradientConversionError::UnexpectedGradientAtomId { atom_id: id },
                "gradient batch contains atom atom-7, which is not in the expected atom ID list",
            ),
            (
                GradientConversionError::MissingGradientAtomId { atom_id: id },
                "gradient batch is missing a gradient for atom atom-7",
            ),
            (
                GradientConversionError::NonFiniteConvertedForceComponent {
                    atom_id: id,
                    component_index: 2,
                },
                "conversion of gradient component 2 for atom atom-7 to eV/Å did not produce a finite force component",
            ),
        ] {
            assert_eq!(error.to_string(), expected, "variant {error:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
