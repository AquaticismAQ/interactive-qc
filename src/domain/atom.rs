//! Atom input records.
//!
//! Atom electron counts and fragment multiplicities are configured input
//! metadata. Their electron-count sum is kept consistent with the
//! simulation-level total electronic state by domain commands, but individual
//! `Z - E` values and fragment spin settings must not be displayed as
//! calculated partial charges or imposed spins after electronic relaxation.

use serde::{Deserialize, Serialize};

use crate::domain::{
    AtomId, DomainError, Multiplicity, NuclearSpecies, Position, Velocity,
    lowest_valid_multiplicity, validate_multiplicity,
};

/// Data required to add one atom, before a stable ID is assigned.
///
/// `input_multiplicity` describes the configured input fragment only. A future
/// backend may be unable to impose that fragment spin on the combined system;
/// the simulation-level total multiplicity remains the quantity that controls
/// the combined calculation.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtomSpec {
    species: NuclearSpecies,
    input_electron_count: u32,
    input_multiplicity: Multiplicity,
    position: Position,
    velocity: Velocity,
}

impl AtomSpec {
    /// Creates an atom input specification using the lowest mathematically
    /// valid fragment multiplicity for its configured electron count.
    ///
    /// This automatic choice is singlet for an even fragment electron count
    /// and doublet for an odd count. It is not a claim about the fragment's
    /// ground state.
    pub const fn automatic(
        species: NuclearSpecies,
        input_electron_count: u32,
        position: Position,
        velocity: Velocity,
    ) -> Self {
        Self {
            species,
            input_electron_count,
            input_multiplicity: lowest_valid_multiplicity(input_electron_count as u64),
            position,
            velocity,
        }
    }

    /// Creates an atom input specification with an explicitly validated
    /// fragment multiplicity. The same positivity, upper-bound and parity rules
    /// are applied to the fragment electron count.
    pub fn manual(
        species: NuclearSpecies,
        input_electron_count: u32,
        input_multiplicity: Multiplicity,
        position: Position,
        velocity: Velocity,
    ) -> Result<Self, DomainError> {
        validate_multiplicity(u64::from(input_electron_count), input_multiplicity)?;
        Ok(Self {
            species,
            input_electron_count,
            input_multiplicity,
            position,
            velocity,
        })
    }

    /// Creates the neutral input configuration `E = Z` with the automatic
    /// lowest-valid fragment multiplicity described by [`Self::automatic`].
    pub const fn neutral(species: NuclearSpecies, position: Position, velocity: Velocity) -> Self {
        Self::automatic(
            species,
            species.neutral_electron_count(),
            position,
            velocity,
        )
    }

    /// Validates the fragment spin metadata. Vector components are finite by
    /// construction/deserialization of their unit types.
    pub fn validate(&self) -> Result<(), DomainError> {
        validate_multiplicity(
            u64::from(self.input_electron_count),
            self.input_multiplicity,
        )
    }

    /// Nuclear species `(Z, N)`.
    pub const fn species(self) -> NuclearSpecies {
        self.species
    }

    /// Configured input electron count `E`.
    pub const fn input_electron_count(self) -> u32 {
        self.input_electron_count
    }

    /// Configured input fragment multiplicity. This is initial intent/input
    /// metadata, not a calculated or imposed spin of the combined system.
    pub const fn input_multiplicity(self) -> Multiplicity {
        self.input_multiplicity
    }

    /// Input fragment charge `Z - E` in units of elementary charge.
    ///
    /// This is not a calculated partial atomic population.
    pub const fn input_charge_e(self) -> i64 {
        self.species.input_charge_e(self.input_electron_count)
    }

    /// Position in angstroms.
    pub const fn position(self) -> Position {
        self.position
    }

    /// Velocity in Å/fs.
    pub const fn velocity(self) -> Velocity {
        self.velocity
    }
}

/// Authoritative atom record with a stable ID.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtomRecord {
    id: AtomId,
    species: NuclearSpecies,
    input_electron_count: u32,
    input_multiplicity: Multiplicity,
    position: Position,
    velocity: Velocity,
}

impl AtomRecord {
    /// Creates a record from an input specification and stable ID. The spec is
    /// normally validated by the command path before this constructor is used.
    pub const fn new(id: AtomId, spec: AtomSpec) -> Self {
        Self {
            id,
            species: spec.species(),
            input_electron_count: spec.input_electron_count(),
            input_multiplicity: spec.input_multiplicity(),
            position: spec.position(),
            velocity: spec.velocity(),
        }
    }

    /// Validates fragment electron/multiplicity compatibility.
    pub fn validate(&self) -> Result<(), DomainError> {
        validate_multiplicity(
            u64::from(self.input_electron_count),
            self.input_multiplicity,
        )
    }

    /// Stable atom ID.
    pub const fn id(self) -> AtomId {
        self.id
    }

    /// Nuclear species `(Z, N)`.
    pub const fn species(self) -> NuclearSpecies {
        self.species
    }

    /// Configured input electron count `E`.
    pub const fn input_electron_count(self) -> u32 {
        self.input_electron_count
    }

    /// Configured input fragment multiplicity. This is input intent only and
    /// may not be imposeable by a backend on the combined electronic state.
    pub const fn input_multiplicity(self) -> Multiplicity {
        self.input_multiplicity
    }

    /// Isotope mass number `A = Z + N`.
    pub const fn mass_number(self) -> u32 {
        self.species.mass_number()
    }

    /// Input fragment charge `Z - E` in units of elementary charge.
    ///
    /// This is exact input bookkeeping, not a calculated population.
    pub const fn input_charge_e(self) -> i64 {
        self.species.input_charge_e(self.input_electron_count)
    }

    /// Position in angstroms.
    pub const fn position(self) -> Position {
        self.position
    }

    /// Velocity in Å/fs.
    pub const fn velocity(self) -> Velocity {
        self.velocity
    }

    pub(crate) fn set_position(&mut self, position: Position) {
        self.position = position;
    }

    pub(crate) fn set_velocity(&mut self, velocity: Velocity) {
        self.velocity = velocity;
    }
}

/// Complete kinematic state for one atom after a validated dynamics step.
///
/// This type is used only for integrator output application. It is not a user
/// edit command and is not recorded in undo/redo history.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AtomKinematicState {
    atom_id: AtomId,
    position: Position,
    velocity: Velocity,
}

impl AtomKinematicState {
    /// Constructs an integrated state from already validated domain vectors.
    pub const fn new(atom_id: AtomId, position: Position, velocity: Velocity) -> Self {
        Self {
            atom_id,
            position,
            velocity,
        }
    }

    /// Stable atom ID.
    pub const fn atom_id(self) -> AtomId {
        self.atom_id
    }

    /// Integrated position in angstroms.
    pub const fn position(self) -> Position {
        self.position
    }

    /// Integrated velocity in Å/fs.
    pub const fn velocity(self) -> Velocity {
        self.velocity
    }
}
