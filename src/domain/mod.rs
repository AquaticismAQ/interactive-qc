//! Authoritative chemistry domain types and validated commands.
//!
//! # Authority and unit boundaries
//!
//! * Atom positions are measured in **angstroms (Å)**.
//! * Atom velocities are measured in **angstroms per femtosecond (Å/fs)**.
//! * Time quantities are measured in **femtoseconds (fs)**.
//! * Isotope masses are measured in **unified atomic mass units (u)**.
//! * Charges are integer multiples of the elementary charge `e`.
//!
//! Nuclear identity `(Z, N)`, configured input electron counts and fragment
//! multiplicities, positions, velocities, the simulation-level total
//! electronic state and the typed solvation environment are authoritative
//! input state. Bonds, molecular components, formulas, masses and individual
//! charge distributions are derived. In particular, `Z - E` is exact input
//! bookkeeping only and must not be labeled as a calculated atomic population;
//! fragment spin is input intent only and may not be imposeable on the
//! combined backend state.
//!
//! # Scientific honesty boundaries
//!
//! This module contains no electronic-structure backend and never fabricates
//! one. It can store validated externally supplied quantum bond orders with
//! provenance, and it can perform the explicitly approximate distance-threshold
//! fallback when the data layer supplies sourced covalent radii. Missing
//! isotope masses, missing element symbols and missing radii remain explicit
//! data gaps. Manual bond formation/cleavage has geometry-only helpers here;
//! execution is disabled because electron allocation must be accepted by a
//! real backend before it can be scientifically operative.
//!
//! # Undo/redo and time
//!
//! Commands mutate atom/electronic input state atomically after validation.
//! Undo/redo apply inverse or forward edits as new edits. They do not rewind
//! simulation time, restore backend jobs, or make stale connectivity current;
//! this is encoded by [`SimulationTimeEffect::NotRewound`].

mod atom;
mod bond;
mod commands;
mod electronic;
mod errors;
mod graph;
mod ids;
mod interventions;
mod scene;
mod solvation;
mod species;
mod units;

pub use atom::{AtomKinematicState, AtomRecord, AtomSpec};
pub use bond::{
    AnalysisConfidence, AnalysisProvenance, BondAnalysisMode, BondAnalysisThresholds,
    BondEndpoints, BondObservation, BondOrder, CalculationGeneration, DerivedBond,
    DerivedConnectivity, QuantumBondOrderObservation, UnitlessRatio, distance_pair_is_bonded,
    quantum_pair_is_bonded,
};
pub use commands::{
    CommandEffect, CommandOutcome, DomainCommand, SimulationTimeEffect, UndoRedoDirection,
    UndoRedoOutcome,
};
pub use electronic::{
    ElectronicState, Multiplicity, MultiplicitySelection, lowest_valid_multiplicity,
    validate_multiplicity,
};
pub use errors::DomainError;
pub use graph::{
    MassInventory, SpeciesMassGap, mass_inventory_for_species, molecular_formula_for_species,
};
pub use ids::{AtomId, BondId};
pub use interventions::{
    InterventionAvailability, InterventionDisabledReason, ManualBondIntervention,
    manual_bond_cleavage_positions, manual_bond_formation_positions,
};
pub use scene::{
    ChemicalScene, ConnectivityStatus, ConnectivityUpdate, DistanceConnectivityReport,
    MissingCovalentRadii, MoleculeSummary, QuantumConnectivityReport,
};
pub use solvation::{
    CanonicalSolvent, ImplicitSolvation, ImplicitSolvationModel, SolvationEnvironment,
};
pub use species::{CovalentRadiusLookup, ElementSymbolLookup, IsotopeMassLookup, NuclearSpecies};
pub use units::{
    Angstrom, AngstromPerFemtosecond, Displacement, Femtosecond, Position, UnifiedAtomicMassUnit,
    UnitVector, Velocity,
};

#[cfg(test)]
mod tests;
