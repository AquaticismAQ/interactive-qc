//! Authoritative chemical scene state, commands, connectivity cache and
//! aggregate derivations.
//!
//! Authority boundaries are deliberate:
//!
//! * atoms, nuclear species, positions, velocities, the total electronic
//!   state and the typed solvation environment are authoritative input state;
//! * derived bonds are an invalidatable analysis cache, never authoritative;
//! * calculated atomic populations are absent until a real backend supplies
//!   them and are never approximated from input fragment charges;
//! * undo/redo invert edit state only and never rewind simulation time.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::domain::commands::{CommandEffect, CommandHistory, CommandRecord, StateEdit};
use crate::domain::graph::{
    connected_components_from_edges, mass_inventory_for_species, molecular_formula_for_species,
};
use crate::domain::{
    AnalysisConfidence, AnalysisProvenance, Angstrom, AtomId, AtomKinematicState, AtomRecord,
    BondAnalysisMode, BondAnalysisThresholds, BondEndpoints, BondId, BondObservation,
    CalculationGeneration, CommandOutcome, CovalentRadiusLookup, DerivedBond, DerivedConnectivity,
    DomainCommand, DomainError, ElectronicState, ElementSymbolLookup, InterventionAvailability,
    InterventionDisabledReason, IsotopeMassLookup, ManualBondIntervention, MassInventory,
    MultiplicitySelection, QuantumBondOrderObservation, SolvationEnvironment, UndoRedoDirection,
    UndoRedoOutcome, distance_pair_is_bonded, manual_bond_formation_positions,
    quantum_pair_is_bonded,
};

type PlannedAtomRemoval = (Vec<StateEdit>, Vec<StateEdit>, Vec<AtomId>);

/// Connectivity-cache freshness relative to the authoritative structural edit
/// revision. `Stale` means the cache may still be inspectable as a cache, but
/// it must not be presented as current analysis.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ConnectivityStatus {
    /// No connectivity analysis has ever been committed.
    NeverAnalyzed,
    /// The cache describes the current authoritative structure revision.
    Current {
        /// Analysis generation.
        generation: CalculationGeneration,
        /// Analysis mode.
        mode: BondAnalysisMode,
    },
    /// The cache describes an older authoritative structure revision.
    Stale {
        /// Analysis generation.
        generation: CalculationGeneration,
        /// Analysis mode.
        mode: BondAnalysisMode,
        /// Revision described by the cache.
        analyzed_revision: u64,
        /// Current authoritative revision.
        current_revision: u64,
    },
}

/// Counts from replacing the derived connectivity cache.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ConnectivityUpdate {
    bond_count: usize,
    retained_bond_count: usize,
    new_bond_count: usize,
    removed_bond_count: usize,
}

impl ConnectivityUpdate {
    /// Total bonds in the new cache.
    pub const fn bond_count(self) -> usize {
        self.bond_count
    }

    /// Existing endpoint pairs whose stable bond IDs were retained.
    pub const fn retained_bond_count(self) -> usize {
        self.retained_bond_count
    }

    /// Newly appearing endpoint pairs.
    pub const fn new_bond_count(self) -> usize {
        self.new_bond_count
    }

    /// Previously cached endpoint pairs absent from the new cache. This is
    /// mode-agnostic bookkeeping; quantum updates additionally partition it
    /// into observed versus unobserved removals on
    /// [`QuantumConnectivityReport`].
    pub const fn removed_bond_count(self) -> usize {
        self.removed_bond_count
    }
}

/// Atom(s) for which covalent-radius data were unavailable in distance mode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MissingCovalentRadii {
    atomic_number: u16,
    atom_ids: Vec<AtomId>,
}

impl MissingCovalentRadii {
    /// Atomic number lacking a radius.
    pub const fn atomic_number(&self) -> u16 {
        self.atomic_number
    }

    /// Atoms of this element affected by the missing data.
    pub fn atom_ids(&self) -> &[AtomId] {
        &self.atom_ids
    }
}

/// Result of a local distance-threshold connectivity update.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceConnectivityReport {
    update: ConnectivityUpdate,
    missing_radii: Vec<MissingCovalentRadii>,
}

impl DistanceConnectivityReport {
    /// Cache replacement counts.
    pub const fn update(&self) -> ConnectivityUpdate {
        self.update
    }

    /// Explicit unavailable-radius inventory. Pairs involving these atoms were
    /// not evaluated and therefore were not retained or formed by fiat.
    pub fn missing_radii(&self) -> &[MissingCovalentRadii] {
        &self.missing_radii
    }
}

/// Result of applying hysteresis to externally supplied quantum bond orders.
///
/// Removal bookkeeping deliberately distinguishes evidence from absence of
/// evidence. [`Self::removed_observed_count`] counts pairs the supplied
/// evidence explicitly reported below the removal threshold, while
/// [`Self::removed_unobserved_count`] counts previously present pairs the
/// (possibly sparse) evidence omitted entirely: those bonds are dropped
/// because omitted pairs do not survive cache replacement, not because any
/// measurement showed them weakened. Both counters use the same mode-specific
/// prior-presence rule as hysteresis itself, so for a quantum-to-quantum
/// update their sum equals [`ConnectivityUpdate::removed_bond_count`]. After
/// a mode switch the prior cache is not a quantum hysteresis prior at all;
/// any such dropped pairs appear only in the mode-agnostic
/// [`ConnectivityUpdate::removed_bond_count`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct QuantumConnectivityReport {
    update: ConnectivityUpdate,
    formed_count: usize,
    retained_count: usize,
    removed_observed_count: usize,
    removed_unobserved_count: usize,
}

impl QuantumConnectivityReport {
    /// Cache replacement counts.
    pub const fn update(&self) -> ConnectivityUpdate {
        self.update
    }

    /// Observed pairs absent before that crossed the formation threshold.
    pub const fn formed_count(self) -> usize {
        self.formed_count
    }

    /// Observed pairs present before that remained above the removal threshold.
    pub const fn retained_count(self) -> usize {
        self.retained_count
    }

    /// Observed pairs present before that fell below the removal threshold.
    pub const fn removed_observed_count(self) -> usize {
        self.removed_observed_count
    }

    /// Previously present pairs dropped solely because the supplied evidence
    /// omitted them. No bond-order value was reported for these pairs, so
    /// their removal is sparse-evidence bookkeeping, not an observed
    /// below-threshold measurement.
    pub const fn removed_unobserved_count(self) -> usize {
        self.removed_unobserved_count
    }
}

/// Derived summary for one connected component. Formula and mass availability
/// are derived at query time; `input_charge_e` is the sum of configured input
/// fragment charges and is not a calculated atomic population distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct MoleculeSummary {
    atom_ids: Vec<AtomId>,
    bond_ids: Vec<BondId>,
    molecular_formula: String,
    input_charge_e: i128,
    mass_inventory: MassInventory,
    connectivity_status: ConnectivityStatus,
}

impl MoleculeSummary {
    /// Component atom IDs in deterministic order.
    pub fn atom_ids(&self) -> &[AtomId] {
        &self.atom_ids
    }

    /// Derived cached bond IDs inside this component.
    pub fn bond_ids(&self) -> &[BondId] {
        &self.bond_ids
    }

    /// Hill-system formula generated from sourced element symbols.
    pub fn molecular_formula(&self) -> &str {
        &self.molecular_formula
    }

    /// Sum of configured input fragment charges in elementary-charge units.
    /// This is exact input bookkeeping, not a calculated charge distribution.
    pub const fn input_charge_e(&self) -> i128 {
        self.input_charge_e
    }

    /// Explicit isotope-mass availability inventory.
    pub fn mass_inventory(&self) -> &MassInventory {
        &self.mass_inventory
    }

    /// Freshness/mode/generation of the connectivity cache from which this
    /// component and bond list were derived.
    pub const fn connectivity_status(&self) -> ConnectivityStatus {
        self.connectivity_status
    }
}

/// Authoritative chemical scene state.
///
/// Positions are angstroms and velocities Å/fs. Solvation is typed
/// authoritative chemistry input alongside the total electronic state. The
/// scene intentionally does not store simulation time: time integration
/// belongs to the simulation module. Consequently undo/redo cannot rewind
/// time, and history outcomes
/// explicitly report [`crate::domain::SimulationTimeEffect::NotRewound`].
///
/// Serialization here is a validated domain representation, not yet the
/// versioned application save-file schema owned by the persistence module.
#[derive(Clone, Debug, PartialEq)]
pub struct ChemicalScene {
    atoms: BTreeMap<AtomId, AtomRecord>,
    electronic_state: ElectronicState,
    solvation_environment: SolvationEnvironment,
    derived_connectivity: DerivedConnectivity,
    next_atom_id: u64,
    next_bond_id: u64,
    structure_revision: u64,
    history: CommandHistory,
}

impl Default for ChemicalScene {
    fn default() -> Self {
        Self::new()
    }
}

impl ChemicalScene {
    /// Creates an empty scene. The empty input state has zero electrons and
    /// multiplicity one, the lowest mathematically valid value; this is a
    /// bookkeeping choice for an empty system, not an electronic prediction.
    pub fn new() -> Self {
        Self {
            atoms: BTreeMap::new(),
            electronic_state: ElectronicState::automatic_lowest_valid(0),
            solvation_environment: SolvationEnvironment::GasPhase,
            derived_connectivity: DerivedConnectivity::default(),
            next_atom_id: 1,
            next_bond_id: 1,
            structure_revision: 0,
            history: CommandHistory::default(),
        }
    }

    /// Reconstructs a scene from already-typed authoritative parts.
    ///
    /// This constructor is intended for persistence adapters. It rejects
    /// duplicate atom IDs, validates every atom/cache invariant through
    /// [`Self::validate`], and always starts with empty undo/redo history. The
    /// supplied connectivity remains an invalidatable derived cache; it is not
    /// promoted to authoritative state.
    pub fn from_parts(
        atoms: Vec<AtomRecord>,
        electronic_state: ElectronicState,
        solvation_environment: SolvationEnvironment,
        derived_connectivity: DerivedConnectivity,
        next_atom_id: u64,
        next_bond_id: u64,
        structure_revision: u64,
    ) -> Result<Self, DomainError> {
        let mut atom_map = BTreeMap::new();
        for atom in atoms {
            let id = atom.id();
            if atom_map.insert(id, atom).is_some() {
                return Err(DomainError::DuplicateAtomId { id });
            }
        }

        let scene = Self {
            atoms: atom_map,
            electronic_state,
            solvation_environment,
            derived_connectivity,
            next_atom_id,
            next_bond_id,
            structure_revision,
            history: CommandHistory::default(),
        };
        scene.validate()?;
        Ok(scene)
    }

    /// Number of authoritative atoms.
    pub fn atom_count(&self) -> usize {
        self.atoms.len()
    }

    /// Iterate over atoms in stable ID order.
    pub fn atoms(&self) -> impl Iterator<Item = &AtomRecord> + '_ {
        self.atoms.values()
    }

    /// Get an atom by stable ID.
    pub fn atom(&self, id: AtomId) -> Option<&AtomRecord> {
        self.atoms.get(&id)
    }

    /// Simulation-level authoritative electronic input state.
    pub const fn electronic_state(&self) -> ElectronicState {
        self.electronic_state
    }

    /// Authoritative solvation environment. The typed value is chemistry input;
    /// it does not assert that any particular backend supports the selected
    /// model/solvent combination.
    pub const fn solvation_environment(&self) -> SolvationEnvironment {
        self.solvation_environment
    }

    /// Latest derived connectivity cache. Inspect [`Self::connectivity_status`]
    /// before presenting it as current.
    pub const fn derived_connectivity(&self) -> &DerivedConnectivity {
        &self.derived_connectivity
    }

    /// Monotonic authoritative structural/edit revision. Undo and redo are
    /// themselves new edits and therefore advance this revision.
    pub const fn structure_revision(&self) -> u64 {
        self.structure_revision
    }

    /// Next never-yet-issued atom ID. Persistence uses this to avoid stable-ID
    /// reuse after atoms have been deleted.
    pub const fn next_atom_id(&self) -> u64 {
        self.next_atom_id
    }

    /// Next never-yet-issued derived-bond cache ID for this session.
    pub const fn next_bond_id(&self) -> u64 {
        self.next_bond_id
    }

    /// Whether the inverse history is non-empty.
    pub fn can_undo(&self) -> bool {
        self.history.can_undo()
    }

    /// Whether the redo history is non-empty.
    pub fn can_redo(&self) -> bool {
        self.history.can_redo()
    }

    /// Number of undoable edit commands.
    pub fn undo_len(&self) -> usize {
        self.history.undo_len()
    }

    /// Number of redoable edit commands.
    pub fn redo_len(&self) -> usize {
        self.history.redo_len()
    }

    /// Connectivity cache freshness.
    pub fn connectivity_status(&self) -> ConnectivityStatus {
        let (Some(mode), Some(generation), Some(analyzed_revision)) = (
            self.derived_connectivity.last_mode(),
            self.derived_connectivity.last_generation(),
            self.derived_connectivity.analyzed_structure_revision(),
        ) else {
            return ConnectivityStatus::NeverAnalyzed;
        };

        if analyzed_revision == self.structure_revision {
            ConnectivityStatus::Current { generation, mode }
        } else {
            ConnectivityStatus::Stale {
                generation,
                mode,
                analyzed_revision,
                current_revision: self.structure_revision,
            }
        }
    }

    /// Authoritative total charge in units of elementary charge:
    /// sum of nuclear `Z` minus the simulation-level total electron count.
    pub fn total_charge_e(&self) -> i128 {
        let nuclear_charge: i128 = self
            .atoms
            .values()
            .map(|atom| i128::from(atom.species().z()))
            .sum();
        nuclear_charge - self.electronic_state.total_electron_count() as i128
    }

    /// Sum of configured per-atom input fragment charges. Scene validation
    /// keeps this equal to [`Self::total_charge_e`], but the per-atom values
    /// are not calculated populations.
    pub fn total_input_charge_e(&self) -> i128 {
        self.atoms
            .values()
            .map(|atom| i128::from(atom.input_charge_e()))
            .sum()
    }

    /// Validate all scene invariants. Persistence implementations should call
    /// this after constructing a scene even if individual types already
    /// validate their local numeric ranges.
    pub fn validate(&self) -> Result<(), DomainError> {
        AtomId::new(self.next_atom_id)?;
        BondId::new(self.next_bond_id)?;

        let mut input_electron_sum = 0_u64;
        let mut max_atom_id = 0_u64;
        for (key, atom) in &self.atoms {
            if *key != atom.id() {
                return Err(DomainError::InvalidScene {
                    reason: "atom map key does not match record ID".to_owned(),
                });
            }
            atom.validate()?;
            input_electron_sum = input_electron_sum
                .checked_add(u64::from(atom.input_electron_count()))
                .ok_or_else(|| DomainError::InvalidScene {
                    reason: "configured input electron count overflow".to_owned(),
                })?;
            max_atom_id = max_atom_id.max(atom.id().get());
        }

        if input_electron_sum != self.electronic_state.total_electron_count() {
            return Err(DomainError::ElectronicStateElectronMismatch {
                atom_electron_sum: input_electron_sum,
                state_electron_count: self.electronic_state.total_electron_count(),
            });
        }
        if max_atom_id >= self.next_atom_id {
            return Err(DomainError::InvalidScene {
                reason: "next atom ID would reuse an existing stable ID".to_owned(),
            });
        }

        self.derived_connectivity.validate()?;
        let mut max_bond_id = 0_u64;
        for bond in self.derived_connectivity.bonds() {
            max_bond_id = max_bond_id.max(bond.id().get());
            for endpoint in [bond.endpoints().first(), bond.endpoints().second()] {
                if !self.atoms.contains_key(&endpoint) {
                    return Err(DomainError::BondEndpointNotFound {
                        bond_id: bond.id(),
                        atom_id: endpoint,
                    });
                }
            }
        }
        if max_bond_id >= self.next_bond_id {
            return Err(DomainError::InvalidScene {
                reason: "next bond ID would reuse an existing stable ID".to_owned(),
            });
        }
        if let Some(analyzed) = self.derived_connectivity.analyzed_structure_revision()
            && analyzed > self.structure_revision
        {
            return Err(DomainError::InvalidScene {
                reason: "connectivity cache claims a future structure revision".to_owned(),
            });
        }
        Ok(())
    }

    /// Applies a validated command atomically and records it for undo/redo.
    pub fn apply_command(&mut self, command: DomainCommand) -> Result<CommandOutcome, DomainError> {
        let record = self.plan_command(&command)?;
        let new_revision = self.checked_next_revision()?;
        let new_next_atom_id = if matches!(command, DomainCommand::AddAtom { .. }) {
            Some(
                self.next_atom_id
                    .checked_add(1)
                    .ok_or(DomainError::IdOverflow { kind: "atom" })?,
            )
        } else {
            None
        };

        self.apply_edit_set_transactional(&record.forward, new_revision, new_next_atom_id)?;
        let effect = record.effect.clone();
        self.history.push_new(record);
        Ok(CommandOutcome::new(new_revision, effect))
    }

    /// Applies the result of one validated dynamics integration step.
    ///
    /// The keyed batch must contain exactly the scene's stable atom IDs: the
    /// count must match, no ID may be duplicated, no ID may be unknown, and no
    /// scene atom may be omitted. Input order is irrelevant. An empty batch is
    /// valid for an empty scene because the two empty ID sets match exactly.
    ///
    /// This is not a user edit command: it is deliberately absent from undo/redo
    /// history, no history entry is pushed or invalidated, and it does not
    /// advance simulation time (the simulation controller owns time
    /// bookkeeping). Positions nevertheless remain
    /// authoritative state, so the structural revision advances exactly once per
    /// successful application and existing connectivity becomes stale through
    /// the normal freshness rules. The complete batch is validated, and revision
    /// overflow is checked, before any atom is mutated. Positions and velocities
    /// need no further numeric validation here because their unit-aware types
    /// already guarantee finite values. On success the returned value is the new
    /// structural revision.
    pub fn apply_integrated_state(
        &mut self,
        states: &[AtomKinematicState],
    ) -> Result<u64, DomainError> {
        if states.len() != self.atoms.len() {
            return Err(DomainError::IntegratedAtomStateCountMismatch {
                expected: self.atoms.len(),
                supplied: states.len(),
            });
        }

        let mut seen = BTreeSet::new();
        for state in states {
            let atom_id = state.atom_id();
            if !seen.insert(atom_id) {
                return Err(DomainError::DuplicateAtomId { id: atom_id });
            }
        }
        for state in states {
            let atom_id = state.atom_id();
            if !self.atoms.contains_key(&atom_id) {
                return Err(DomainError::AtomNotFound { id: atom_id });
            }
        }
        // With equal counts, unique input IDs, and no unknown IDs, the input ID
        // set is a same-cardinality subset of the scene ID set. It is therefore
        // exactly the scene set, so no atom can be missing at this point.
        debug_assert!(self.atoms.keys().all(|atom_id| seen.contains(atom_id)));

        let new_revision = self.checked_next_revision()?;

        // Build the replacement atom map before installing it. In practice the
        // writes themselves are infallible after validation, but keeping `self`
        // untouched until every record has been updated makes the atomicity
        // boundary explicit rather than incidental.
        let mut updated_atoms = self.atoms.clone();
        for state in states {
            let atom = updated_atoms
                .get_mut(&state.atom_id())
                .expect("integrated-state validation proved the atom exists");
            atom.set_position(state.position());
            atom.set_velocity(state.velocity());
        }
        self.atoms = updated_atoms;
        self.structure_revision = new_revision;
        Ok(new_revision)
    }

    /// Undo the most recent edit. This applies the inverse edit as a new edit;
    /// it does not rewind simulation time, restore the revision counter, or
    /// validate electronic structure with a backend.
    pub fn undo(&mut self) -> Result<UndoRedoOutcome, DomainError> {
        let record = self.history.pop_undo().ok_or(DomainError::NoUndoHistory)?;
        let new_revision = match self.checked_next_revision() {
            Ok(revision) => revision,
            Err(error) => {
                self.history.push_undo_without_clearing_redo(record);
                return Err(error);
            }
        };
        if let Err(error) = self.apply_edit_set_transactional(&record.inverse, new_revision, None) {
            self.history.push_undo_without_clearing_redo(record);
            return Err(error);
        }
        let outcome = UndoRedoOutcome::new(
            UndoRedoDirection::Undo,
            record.command.clone(),
            new_revision,
            record.effect.clone(),
        );
        self.history.push_redo(record);
        Ok(outcome)
    }

    /// Redo the most recently undone edit. Like undo, this is a new edit and
    /// never rewinds simulation time.
    pub fn redo(&mut self) -> Result<UndoRedoOutcome, DomainError> {
        let record = self.history.pop_redo().ok_or(DomainError::NoRedoHistory)?;
        let new_revision = match self.checked_next_revision() {
            Ok(revision) => revision,
            Err(error) => {
                self.history.push_redo(record);
                return Err(error);
            }
        };
        if let Err(error) = self.apply_edit_set_transactional(&record.forward, new_revision, None) {
            self.history.push_redo(record);
            return Err(error);
        }
        let outcome = UndoRedoOutcome::new(
            UndoRedoDirection::Redo,
            record.command.clone(),
            new_revision,
            record.effect.clone(),
        );
        self.history.push_undo_without_clearing_redo(record);
        Ok(outcome)
    }

    fn checked_next_revision(&self) -> Result<u64, DomainError> {
        self.structure_revision
            .checked_add(1)
            .ok_or(DomainError::StructureRevisionOverflow)
    }

    /// Plans removal of a non-empty unique atom-ID set as one edit set.
    ///
    /// All IDs are checked for duplicates and existence before the electronic
    /// post-state is computed. The edit order is canonicalized by atom ID so a
    /// caller's ordering cannot affect the stored history transaction, while
    /// the inverse insertion order is the exact reverse of that removal order.
    /// Incident derived-connectivity cache entries are removed by the ordinary
    /// `RemoveAtom` edit implementation as stale-cache bookkeeping.
    fn plan_atom_removal(
        &self,
        atom_ids: &[AtomId],
        resulting_multiplicity: &MultiplicitySelection,
    ) -> Result<PlannedAtomRemoval, DomainError> {
        if atom_ids.is_empty() {
            return Err(DomainError::EmptyAtomIdSet);
        }

        let mut unique = BTreeSet::new();
        let mut removed_atoms = Vec::with_capacity(atom_ids.len());
        for atom_id in atom_ids {
            if !unique.insert(*atom_id) {
                return Err(DomainError::DuplicateAtomId { id: *atom_id });
            }
            let atom = self
                .atoms
                .get(atom_id)
                .copied()
                .ok_or(DomainError::AtomNotFound { id: *atom_id })?;
            removed_atoms.push((*atom_id, atom));
        }
        removed_atoms.sort_by_key(|(atom_id, _)| *atom_id);

        let mut removed_electrons = 0_u64;
        for (_, atom) in &removed_atoms {
            removed_electrons = removed_electrons
                .checked_add(u64::from(atom.input_electron_count()))
                .ok_or_else(|| DomainError::InvalidScene {
                    reason: "removed atom input electron sum overflowed".to_owned(),
                })?;
        }
        let post_electrons = self
            .electronic_state
            .total_electron_count()
            .checked_sub(removed_electrons)
            .ok_or(DomainError::ElectronicStateElectronMismatch {
                atom_electron_sum: removed_electrons,
                state_electron_count: self.electronic_state.total_electron_count(),
            })?;
        let multiplicity = resulting_multiplicity.resolve(post_electrons)?;
        let post_state = ElectronicState::new(post_electrons, multiplicity)?;

        let canonical_ids = removed_atoms
            .iter()
            .map(|(atom_id, _)| *atom_id)
            .collect::<Vec<_>>();
        let mut forward = canonical_ids
            .iter()
            .copied()
            .map(StateEdit::RemoveAtom)
            .collect::<Vec<_>>();
        forward.push(StateEdit::SetElectronicState(post_state));
        let mut inverse = removed_atoms
            .iter()
            .rev()
            .map(|(_, atom)| StateEdit::InsertAtom(*atom))
            .collect::<Vec<_>>();
        inverse.push(StateEdit::SetElectronicState(self.electronic_state));
        Ok((forward, inverse, canonical_ids))
    }

    fn plan_command(&self, command: &DomainCommand) -> Result<CommandRecord, DomainError> {
        match command {
            DomainCommand::AddAtom {
                atom,
                resulting_multiplicity,
            } => {
                atom.validate()?;
                let atom_id = AtomId::new(self.next_atom_id)?;
                let record = AtomRecord::new(atom_id, *atom);
                let post_electrons = self
                    .electronic_state
                    .total_electron_count()
                    .checked_add(u64::from(atom.input_electron_count()))
                    .ok_or_else(|| DomainError::InvalidScene {
                        reason: "total electron count overflow while adding atom".to_owned(),
                    })?;
                let multiplicity = resulting_multiplicity.resolve(post_electrons)?;
                let post_state = ElectronicState::new(post_electrons, multiplicity)?;
                Ok(CommandRecord {
                    command: command.clone(),
                    forward: vec![
                        StateEdit::InsertAtom(record),
                        StateEdit::SetElectronicState(post_state),
                    ],
                    inverse: vec![
                        StateEdit::RemoveAtom(atom_id),
                        StateEdit::SetElectronicState(self.electronic_state),
                    ],
                    effect: CommandEffect::AtomAdded { atom_id },
                })
            }
            DomainCommand::MoveAtom { atom_id, position } => {
                let atom = self
                    .atoms
                    .get(atom_id)
                    .copied()
                    .ok_or(DomainError::AtomNotFound { id: *atom_id })?;
                Ok(CommandRecord {
                    command: command.clone(),
                    forward: vec![StateEdit::SetAtomPosition {
                        atom_id: *atom_id,
                        position: *position,
                    }],
                    inverse: vec![StateEdit::SetAtomPosition {
                        atom_id: *atom_id,
                        position: atom.position(),
                    }],
                    effect: CommandEffect::AtomMoved { atom_id: *atom_id },
                })
            }
            DomainCommand::ManualBondFormation {
                first_atom_id,
                second_atom_id,
                first_new_position,
                second_new_position,
            } => {
                if first_atom_id == second_atom_id {
                    return Err(DomainError::IndistinctBondEndpoints);
                }
                for (position, field) in [
                    (*first_new_position, "first manual bond formation position"),
                    (
                        *second_new_position,
                        "second manual bond formation position",
                    ),
                ] {
                    if ![
                        position.x().value(),
                        position.y().value(),
                        position.z().value(),
                    ]
                    .into_iter()
                    .all(f64::is_finite)
                    {
                        return Err(DomainError::NonFinite { field });
                    }
                }
                let first = self
                    .atoms
                    .get(first_atom_id)
                    .copied()
                    .ok_or(DomainError::AtomNotFound { id: *first_atom_id })?;
                let second =
                    self.atoms
                        .get(second_atom_id)
                        .copied()
                        .ok_or(DomainError::AtomNotFound {
                            id: *second_atom_id,
                        })?;

                // `Position` values are finite by construction and validated
                // deserialization, including when this command round-trips
                // through serde. Storing both endpoint positions makes the
                // inverse edit exact rather than a recomputation.
                Ok(CommandRecord {
                    command: command.clone(),
                    forward: vec![
                        StateEdit::SetAtomPosition {
                            atom_id: *first_atom_id,
                            position: *first_new_position,
                        },
                        StateEdit::SetAtomPosition {
                            atom_id: *second_atom_id,
                            position: *second_new_position,
                        },
                    ],
                    inverse: vec![
                        StateEdit::SetAtomPosition {
                            atom_id: *second_atom_id,
                            position: second.position(),
                        },
                        StateEdit::SetAtomPosition {
                            atom_id: *first_atom_id,
                            position: first.position(),
                        },
                    ],
                    effect: CommandEffect::ManualBondFormationGeometryApplied {
                        first_atom_id: *first_atom_id,
                        second_atom_id: *second_atom_id,
                    },
                })
            }
            DomainCommand::DeleteAtom {
                atom_id,
                resulting_multiplicity,
            } => {
                let (forward, inverse, _) =
                    self.plan_atom_removal(&[*atom_id], resulting_multiplicity)?;
                Ok(CommandRecord {
                    command: command.clone(),
                    forward,
                    inverse,
                    effect: CommandEffect::AtomDeleted { atom_id: *atom_id },
                })
            }
            DomainCommand::DeleteAtoms {
                atom_ids,
                resulting_multiplicity,
            } => {
                let (forward, inverse, canonical_ids) =
                    self.plan_atom_removal(atom_ids, resulting_multiplicity)?;
                Ok(CommandRecord {
                    command: command.clone(),
                    forward,
                    inverse,
                    effect: CommandEffect::AtomsDeleted {
                        atom_ids: canonical_ids,
                    },
                })
            }
            DomainCommand::SetTotalMultiplicity { multiplicity } => {
                let post_state = ElectronicState::new(
                    self.electronic_state.total_electron_count(),
                    *multiplicity,
                )?;
                Ok(CommandRecord {
                    command: command.clone(),
                    forward: vec![StateEdit::SetElectronicState(post_state)],
                    inverse: vec![StateEdit::SetElectronicState(self.electronic_state)],
                    effect: CommandEffect::TotalMultiplicitySet {
                        multiplicity: *multiplicity,
                    },
                })
            }
            DomainCommand::SetSolvationEnvironment { environment } => Ok(CommandRecord {
                command: command.clone(),
                forward: vec![StateEdit::SetSolvationEnvironment(*environment)],
                inverse: vec![StateEdit::SetSolvationEnvironment(
                    self.solvation_environment,
                )],
                effect: CommandEffect::SolvationEnvironmentSet {
                    environment: *environment,
                },
            }),
        }
    }

    fn validate_edit(&self, edit: &StateEdit) -> Result<(), DomainError> {
        match edit {
            StateEdit::InsertAtom(atom) => {
                if self.atoms.contains_key(&atom.id()) {
                    Err(DomainError::DuplicateAtomId { id: atom.id() })
                } else {
                    Ok(())
                }
            }
            StateEdit::RemoveAtom(atom_id) | StateEdit::SetAtomPosition { atom_id, .. } => {
                if self.atoms.contains_key(atom_id) {
                    Ok(())
                } else {
                    Err(DomainError::AtomNotFound { id: *atom_id })
                }
            }
            StateEdit::SetElectronicState(state) => crate::domain::validate_multiplicity(
                state.total_electron_count(),
                state.multiplicity(),
            ),
            // Solvation values are closed typed input. Backend/method support is
            // deliberately outside domain command validation, so there is no
            // additional scene-local precondition to check here.
            StateEdit::SetSolvationEnvironment(_) => Ok(()),
        }
    }

    /// Applies edits transactionally. All edit preconditions and the fully
    /// assembled post-state are validated before `self` is mutated, so even an
    /// unexpected cross-state invariant failure cannot leave a partial edit.
    fn apply_edit_set_transactional(
        &mut self,
        edits: &[StateEdit],
        new_revision: u64,
        new_next_atom_id: Option<u64>,
    ) -> Result<(), DomainError> {
        let mut trial = Self {
            atoms: self.atoms.clone(),
            electronic_state: self.electronic_state,
            solvation_environment: self.solvation_environment,
            derived_connectivity: self.derived_connectivity.clone(),
            next_atom_id: self.next_atom_id,
            next_bond_id: self.next_bond_id,
            structure_revision: self.structure_revision,
            history: CommandHistory::default(),
        };
        // Validate each operation against the transactional state in the order
        // it will be applied. No failure can mutate `self`, and sequential
        // dependencies are therefore represented correctly.
        for edit in edits {
            trial.validate_edit(edit)?;
            trial.apply_edit_unchecked(edit);
        }
        trial.structure_revision = new_revision;
        if let Some(next) = new_next_atom_id {
            trial.next_atom_id = next;
        }
        trial.validate()?;

        self.atoms = trial.atoms;
        self.electronic_state = trial.electronic_state;
        self.solvation_environment = trial.solvation_environment;
        self.derived_connectivity = trial.derived_connectivity;
        self.next_atom_id = trial.next_atom_id;
        self.next_bond_id = trial.next_bond_id;
        self.structure_revision = trial.structure_revision;
        Ok(())
    }

    /// Applies one prevalidated edit. This is intentionally private and is
    /// used only on transactional trial state after every edit precondition has
    /// already been checked.
    fn apply_edit_unchecked(&mut self, edit: &StateEdit) {
        match edit {
            StateEdit::InsertAtom(atom) => {
                self.atoms.insert(atom.id(), *atom);
            }
            StateEdit::RemoveAtom(atom_id) => {
                self.atoms.remove(atom_id);
                // A cache cannot reference a missing atom. Removing these
                // entries is invalidation bookkeeping, not an authoritative
                // assertion about chemistry.
                self.derived_connectivity.remove_incident_to(*atom_id);
            }
            StateEdit::SetAtomPosition { atom_id, position } => {
                if let Some(atom) = self.atoms.get_mut(atom_id) {
                    atom.set_position(*position);
                }
            }
            StateEdit::SetElectronicState(state) => {
                self.electronic_state = *state;
            }
            StateEdit::SetSolvationEnvironment(environment) => {
                self.solvation_environment = *environment;
            }
        }
    }

    /// Replace the derived connectivity cache with caller-supplied
    /// observations after validating endpoint existence, mode/order shape,
    /// provenance and duplicate endpoint pairs.
    ///
    /// This method does not calculate electronic structure. Quantum
    /// observations must originate outside the domain; distance observations
    /// are geometric approximations. Existing endpoint pairs keep their stable
    /// bond IDs across cache replacement; genuinely new pairs allocate fresh
    /// IDs.
    pub fn replace_derived_connectivity<I>(
        &mut self,
        mode: BondAnalysisMode,
        generation: CalculationGeneration,
        thresholds: &BondAnalysisThresholds,
        provenance: AnalysisProvenance,
        observations: I,
    ) -> Result<ConnectivityUpdate, DomainError>
    where
        I: IntoIterator<Item = BondObservation>,
    {
        provenance.validate()?;
        if provenance.mode() != mode {
            return Err(DomainError::InvalidConnectivity {
                reason: "analysis provenance does not match requested mode",
            });
        }

        let previous_pairs: BTreeMap<BondEndpoints, BondId> = self
            .derived_connectivity
            .bonds()
            .map(|bond| (bond.endpoints(), bond.id()))
            .collect();
        let previous_count = previous_pairs.len();
        let mut seen_pairs = BTreeSet::new();
        let mut next_bond_id = self.next_bond_id;
        let mut new_count = 0_usize;
        let mut retained_count = 0_usize;
        let mut bonds = BTreeMap::new();

        for observation in observations {
            if !seen_pairs.insert(observation.endpoints) {
                return Err(DomainError::DuplicateBondEndpoints {
                    first: observation.endpoints.first(),
                    second: observation.endpoints.second(),
                });
            }
            for endpoint in [
                observation.endpoints.first(),
                observation.endpoints.second(),
            ] {
                if !self.atoms.contains_key(&endpoint) {
                    return Err(DomainError::AtomNotFound { id: endpoint });
                }
            }

            let (bond_id, reused) =
                if let Some(existing) = previous_pairs.get(&observation.endpoints) {
                    (*existing, true)
                } else {
                    let id = BondId::new(next_bond_id)?;
                    next_bond_id = next_bond_id
                        .checked_add(1)
                        .ok_or(DomainError::IdOverflow { kind: "bond" })?;
                    (id, false)
                };
            if reused {
                retained_count += 1;
            } else {
                new_count += 1;
            }

            let bond = DerivedBond::new(
                bond_id,
                observation.endpoints,
                observation.order,
                mode,
                provenance.clone(),
                generation,
                observation.confidence,
            )?;
            if bonds.insert(bond_id, bond).is_some() {
                return Err(DomainError::DuplicateBondId { id: bond_id });
            }
        }

        let bond_count = bonds.len();
        let removed_count = previous_count.saturating_sub(retained_count);
        self.derived_connectivity.replace(
            bonds,
            mode,
            generation,
            *thresholds,
            self.structure_revision,
        );
        self.next_bond_id = next_bond_id;
        Ok(ConnectivityUpdate {
            bond_count,
            retained_bond_count: retained_count,
            new_bond_count: new_count,
            removed_bond_count: removed_count,
        })
    }

    /// Update connectivity with the approximate distance-threshold fallback.
    ///
    /// Covalent radii must come from caller-supplied sourced data. No radius or
    /// scientific confidence is invented: pairs involving missing radii are not
    /// evaluated and are listed in the report, while invalid non-finite or
    /// non-positive radius values reject the update atomically. Hysteresis
    /// prior state is mode-specific: after switching modes, a pair starts
    /// absent unless it crosses the new mode's formation threshold. Prior
    /// presence is read from cache contents as they stand even when the cache
    /// is stale (older generation or analyzed structure revision); staleness
    /// is reported separately through [`ConnectivityStatus`] and is never
    /// re-interpreted as absence here. Endpoint
    /// IDs are still stable when the new analysis continuously reports that
    /// pair as present.
    pub fn update_distance_connectivity<L>(
        &mut self,
        lookup: &L,
        generation: CalculationGeneration,
        thresholds: &BondAnalysisThresholds,
        provenance: AnalysisProvenance,
    ) -> Result<DistanceConnectivityReport, DomainError>
    where
        L: CovalentRadiusLookup + ?Sized,
    {
        if provenance.mode() != BondAnalysisMode::DistanceFallback {
            return Err(DomainError::InvalidConnectivity {
                reason: "distance connectivity requires distance-mode provenance",
            });
        }
        provenance.validate()?;

        let atom_ids: Vec<AtomId> = self.atoms.keys().copied().collect();
        let mut missing: BTreeMap<u16, Vec<AtomId>> = BTreeMap::new();
        let mut observations = Vec::new();

        for first_index in 0..atom_ids.len() {
            for second_index in (first_index + 1)..atom_ids.len() {
                let first_id = atom_ids[first_index];
                let second_id = atom_ids[second_index];
                let first = self.atoms[&first_id];
                let second = self.atoms[&second_id];

                let first_radius = match lookup.covalent_radius_angstrom(first.species().z()) {
                    Some(value) if value.is_finite() && value > 0.0 => Some(Angstrom::new(value)?),
                    Some(_) => {
                        return Err(DomainError::InvalidLookupValue {
                            field: "covalent radius",
                        });
                    }
                    None => {
                        missing
                            .entry(first.species().z())
                            .or_default()
                            .push(first_id);
                        None
                    }
                };
                let second_radius = match lookup.covalent_radius_angstrom(second.species().z()) {
                    Some(value) if value.is_finite() && value > 0.0 => Some(Angstrom::new(value)?),
                    Some(_) => {
                        return Err(DomainError::InvalidLookupValue {
                            field: "covalent radius",
                        });
                    }
                    None => {
                        missing
                            .entry(second.species().z())
                            .or_default()
                            .push(second_id);
                        None
                    }
                };
                let (Some(first_radius), Some(second_radius)) = (first_radius, second_radius)
                else {
                    continue;
                };

                let endpoints = BondEndpoints::new(first_id, second_id)?;
                let previously_present = self.derived_connectivity.last_mode()
                    == Some(BondAnalysisMode::DistanceFallback)
                    && self
                        .derived_connectivity
                        .find_by_endpoints(endpoints)
                        .is_some();
                let distance = first.position().distance_to(second.position())?;
                if distance_pair_is_bonded(
                    previously_present,
                    distance,
                    first_radius,
                    second_radius,
                    thresholds,
                )? {
                    observations.push(BondObservation {
                        endpoints,
                        order: None,
                        confidence: AnalysisConfidence::Unknown,
                    });
                }
            }
        }

        let update = self.replace_derived_connectivity(
            BondAnalysisMode::DistanceFallback,
            generation,
            thresholds,
            provenance,
            observations,
        )?;
        let missing_radii = missing
            .into_iter()
            .map(|(atomic_number, mut atom_ids)| {
                atom_ids.sort_unstable();
                atom_ids.dedup();
                MissingCovalentRadii {
                    atomic_number,
                    atom_ids,
                }
            })
            .collect();
        Ok(DistanceConnectivityReport {
            update,
            missing_radii,
        })
    }

    /// Apply hysteresis to quantum bond orders supplied by an external backend
    /// or test double, then replace the derived cache.
    ///
    /// This method does not predict or fabricate bond orders. It is only
    /// bookkeeping for validated external observations and remains unused until
    /// a real calculation lifecycle exists. The supplied observations replace
    /// the cache for their generation; omitted pairs do not survive as current
    /// bonds.
    ///
    /// Hysteresis prior-state policy: prior presence is mode-specific, meaning
    /// it is honored only when the previous cache was also quantum-mode, and
    /// it is read from the cache contents as they stand even when that cache
    /// is stale — that is, even when its generation is older than the incoming
    /// one or its analyzed structure revision no longer matches the current
    /// authoritative revision. Hysteresis is a property of the analysis
    /// sequence, not of structure freshness; freshness is reported separately
    /// through [`ConnectivityStatus`] and never silently re-interpreted here.
    /// After a mode switch every pair therefore starts absent unless it
    /// crosses the formation threshold.
    ///
    /// Because sparse backend evidence may omit pairs entirely, the report
    /// separates removals into [`QuantumConnectivityReport::removed_observed_count`]
    /// (explicitly observed below the removal threshold) and
    /// [`QuantumConnectivityReport::removed_unobserved_count`] (dropped only
    /// because the evidence omitted them). An omitted previously present pair
    /// is never re-interpreted as an observed removal, and an observed
    /// below-threshold pair is never re-interpreted as unobserved.
    pub fn update_quantum_connectivity<I>(
        &mut self,
        observations: I,
        generation: CalculationGeneration,
        thresholds: &BondAnalysisThresholds,
        provenance: AnalysisProvenance,
    ) -> Result<QuantumConnectivityReport, DomainError>
    where
        I: IntoIterator<Item = QuantumBondOrderObservation>,
    {
        if provenance.mode() != BondAnalysisMode::Quantum {
            return Err(DomainError::InvalidConnectivity {
                reason: "quantum connectivity requires quantum-backend provenance",
            });
        }
        provenance.validate()?;

        // Mode-specific prior presence, read from cache contents as they stand
        // (even if the cache is stale; see the method-level policy). Every
        // prior pair left in this set after the observation loop was omitted
        // from the supplied evidence entirely.
        let mut unobserved_prior_pairs: BTreeSet<BondEndpoints> =
            if self.derived_connectivity.last_mode() == Some(BondAnalysisMode::Quantum) {
                self.derived_connectivity
                    .bonds()
                    .map(|bond| bond.endpoints())
                    .collect()
            } else {
                BTreeSet::new()
            };

        let mut output = Vec::new();
        let mut formed_count = 0_usize;
        let mut retained_count = 0_usize;
        let mut removed_observed_count = 0_usize;
        for observation in observations {
            unobserved_prior_pairs.remove(&observation.endpoints);
            let previously_present = self.derived_connectivity.last_mode()
                == Some(BondAnalysisMode::Quantum)
                && self
                    .derived_connectivity
                    .find_by_endpoints(observation.endpoints)
                    .is_some();
            let present = quantum_pair_is_bonded(previously_present, observation.order, thresholds);
            match (previously_present, present) {
                (false, true) => formed_count += 1,
                (true, true) => retained_count += 1,
                (true, false) => removed_observed_count += 1,
                (false, false) => {}
            }
            if present {
                output.push(BondObservation {
                    endpoints: observation.endpoints,
                    order: Some(observation.order),
                    confidence: observation.confidence,
                });
            }
        }
        let removed_unobserved_count = unobserved_prior_pairs.len();

        let update = self.replace_derived_connectivity(
            BondAnalysisMode::Quantum,
            generation,
            thresholds,
            provenance,
            output,
        )?;
        Ok(QuantumConnectivityReport {
            update,
            formed_count,
            retained_count,
            removed_observed_count,
            removed_unobserved_count,
        })
    }

    /// Connected components of the latest connectivity cache, including
    /// isolated atoms as one-atom components.
    ///
    /// This uses the cache even when it is stale so callers can inspect the
    /// last available derivation. Use [`Self::connectivity_status`] to label or
    /// reject stale results; do not treat the graph as authoritative bonding.
    pub fn connected_components(&self) -> Vec<Vec<AtomId>> {
        connected_components_from_edges(
            self.atoms.keys().copied(),
            self.derived_connectivity
                .bonds()
                .map(DerivedBond::endpoints),
        )
    }

    /// Length in angstroms of a currently cached derived bond.
    pub fn bond_length(&self, bond_id: BondId) -> Result<Angstrom, DomainError> {
        let bond = self
            .derived_connectivity
            .bond(bond_id)
            .ok_or(DomainError::BondNotFound { id: bond_id })?;
        let first = self
            .atoms
            .get(&bond.endpoints().first())
            .ok_or(DomainError::AtomNotFound {
                id: bond.endpoints().first(),
            })?;
        let second =
            self.atoms
                .get(&bond.endpoints().second())
                .ok_or(DomainError::AtomNotFound {
                    id: bond.endpoints().second(),
                })?;
        first.position().distance_to(second.position())
    }

    /// Hill-system stoichiometric formula for all atoms, requiring external
    /// element symbols.
    pub fn molecular_formula<L>(&self, lookup: &L) -> Result<String, DomainError>
    where
        L: ElementSymbolLookup + ?Sized,
    {
        molecular_formula_for_species(self.atoms.values().map(|atom| atom.species()), lookup)
    }

    /// Explicit isotope-mass inventory for all atoms.
    pub fn mass_inventory<L>(&self, lookup: &L) -> Result<MassInventory, DomainError>
    where
        L: IsotopeMassLookup + ?Sized,
    {
        mass_inventory_for_species(self.atoms.values().map(|atom| atom.species()), lookup)
    }

    /// Complete total mass in unified atomic mass units, or `None` when any
    /// isotope mass is missing/invalid. No mass-number fallback is used.
    pub fn total_mass_u<L>(
        &self,
        lookup: &L,
    ) -> Result<Option<crate::domain::UnifiedAtomicMassUnit>, DomainError>
    where
        L: IsotopeMassLookup + ?Sized,
    {
        Ok(self.mass_inventory(lookup)?.total_mass_u())
    }

    /// Derived summaries for each connected component using the latest cache.
    /// Formula symbols and isotope masses must be supplied externally.
    pub fn molecule_summaries<S, M>(
        &self,
        symbol_lookup: &S,
        mass_lookup: &M,
    ) -> Result<Vec<MoleculeSummary>, DomainError>
    where
        S: ElementSymbolLookup + ?Sized,
        M: IsotopeMassLookup + ?Sized,
    {
        let connectivity_status = self.connectivity_status();
        let mut summaries = Vec::new();
        for component in self.connected_components() {
            let component_set: BTreeSet<AtomId> = component.iter().copied().collect();
            let atoms: Vec<AtomRecord> = component
                .iter()
                .filter_map(|id| self.atoms.get(id).copied())
                .collect();
            let formula = molecular_formula_for_species(
                atoms.iter().map(|atom| atom.species()),
                symbol_lookup,
            )?;
            let mass_inventory =
                mass_inventory_for_species(atoms.iter().map(|atom| atom.species()), mass_lookup)?;
            let input_charge = atoms
                .iter()
                .map(|atom| i128::from(atom.input_charge_e()))
                .sum();
            let bond_ids = self
                .derived_connectivity
                .bonds()
                .filter(|bond| {
                    component_set.contains(&bond.endpoints().first())
                        && component_set.contains(&bond.endpoints().second())
                })
                .map(DerivedBond::id)
                .collect();
            summaries.push(MoleculeSummary {
                atom_ids: component,
                bond_ids,
                molecular_formula: formula,
                input_charge_e: input_charge,
                mass_inventory,
                connectivity_status,
            });
        }
        Ok(summaries)
    }

    /// Plans the domain-local nuclear-position geometry for approximate manual
    /// bond formation without mutating the scene.
    ///
    /// The two endpoints must be distinct existing atoms. Their covalent radii
    /// are looked up by atomic number from caller-supplied sourced data; missing,
    /// non-finite or non-positive radii are explicit validation errors and are
    /// never replaced with fallback values. On success the returned command
    /// stores precomputed endpoint positions whose separation target is the sum
    /// of the two radii. The current connecting axis and midpoint are preserved;
    /// exactly coincident endpoints are separated along world X.
    ///
    /// This is only the geometric portion of the user-imposed intervention. The
    /// command does not allocate electron pairs, alter total charge/electron
    /// count/multiplicity, insert a derived bond, claim that a bond exists, or
    /// establish backend acceptance. Backend validation and reanalysis must be
    /// orchestrated outside the domain.
    pub fn plan_manual_bond_formation_geometry<L>(
        &self,
        first_atom_id: AtomId,
        second_atom_id: AtomId,
        lookup: &L,
    ) -> Result<DomainCommand, DomainError>
    where
        L: CovalentRadiusLookup + ?Sized,
    {
        if first_atom_id == second_atom_id {
            return Err(DomainError::IndistinctBondEndpoints);
        }
        let first = self
            .atoms
            .get(&first_atom_id)
            .ok_or(DomainError::AtomNotFound { id: first_atom_id })?;
        let second = self
            .atoms
            .get(&second_atom_id)
            .ok_or(DomainError::AtomNotFound { id: second_atom_id })?;

        let first_radius = Self::manual_bond_formation_radius(first, lookup)?;
        let second_radius = Self::manual_bond_formation_radius(second, lookup)?;
        let (first_new_position, second_new_position) = manual_bond_formation_positions(
            first.position(),
            second.position(),
            first_radius,
            second_radius,
        )?;

        Ok(DomainCommand::manual_bond_formation(
            first_atom_id,
            second_atom_id,
            first_new_position,
            second_new_position,
        ))
    }

    /// Executes the domain-local nuclear-position geometry for approximate
    /// manual bond formation as one undoable command.
    ///
    /// A successful call mutates exactly the two endpoint positions, plus the
    /// normal monotonic structure revision and edit-history effects. Velocities,
    /// configured atom electron counts, total electron count, total charge,
    /// multiplicity and all other authoritative state are deliberately unchanged.
    /// Existing derived connectivity is not updated or treated as evidence of a
    /// bond; it becomes stale only through the ordinary revision freshness rules.
    ///
    /// The word `geometry` in this method name is intentional: this is not the
    /// complete backend-aware manual formation workflow, and it neither performs
    /// nor fakes electron allocation or backend acceptance.
    pub fn execute_manual_bond_formation_geometry<L>(
        &mut self,
        first_atom_id: AtomId,
        second_atom_id: AtomId,
        lookup: &L,
    ) -> Result<CommandOutcome, DomainError>
    where
        L: CovalentRadiusLookup + ?Sized,
    {
        let command =
            self.plan_manual_bond_formation_geometry(first_atom_id, second_atom_id, lookup)?;
        self.apply_command(command)
    }

    /// Domain-local geometry-planning availability for approximate manual bond
    /// formation.
    ///
    /// [`InterventionAvailability::GeometryPlannable`] means only that the domain
    /// can construct the nuclear-position command from the current endpoints and
    /// supplied radii. It is not end-to-end operational availability: backend
    /// readiness, electron allocation, wavefunction acceptance, reanalysis and
    /// any claim of bond formation remain outside the domain. Disabled results
    /// distinguish missing, non-finite and non-positive radius data explicitly.
    pub fn manual_bond_formation_geometry_availability<L>(
        &self,
        first_atom_id: AtomId,
        second_atom_id: AtomId,
        lookup: &L,
    ) -> InterventionAvailability
    where
        L: CovalentRadiusLookup + ?Sized,
    {
        match self.plan_manual_bond_formation_geometry(first_atom_id, second_atom_id, lookup) {
            Ok(_) => InterventionAvailability::geometry_plannable(),
            Err(error) => InterventionAvailability::Disabled {
                reason: Self::manual_bond_formation_disabled_reason(error),
            },
        }
    }

    fn manual_bond_formation_radius<L>(
        atom: &AtomRecord,
        lookup: &L,
    ) -> Result<Angstrom, DomainError>
    where
        L: CovalentRadiusLookup + ?Sized,
    {
        let atom_id = atom.id();
        let atomic_number = atom.species().z();
        match lookup.covalent_radius_angstrom(atomic_number) {
            None => Err(DomainError::MissingCovalentRadius {
                atom_id,
                atomic_number,
            }),
            Some(value) if !value.is_finite() => Err(DomainError::NonFiniteCovalentRadius {
                atom_id,
                atomic_number,
            }),
            Some(value) if value <= 0.0 => Err(DomainError::NonPositiveCovalentRadius {
                atom_id,
                atomic_number,
            }),
            Some(value) => Angstrom::new(value).map_err(|_| DomainError::NonFiniteCovalentRadius {
                atom_id,
                atomic_number,
            }),
        }
    }

    fn manual_bond_formation_disabled_reason(error: DomainError) -> InterventionDisabledReason {
        match error {
            DomainError::IndistinctBondEndpoints => InterventionDisabledReason::IndistinctEndpoints,
            DomainError::AtomNotFound { id } => InterventionDisabledReason::AtomNotFound(id),
            DomainError::MissingCovalentRadius {
                atom_id,
                atomic_number,
            } => InterventionDisabledReason::MissingCovalentRadius {
                atom_id,
                atomic_number,
            },
            DomainError::NonFiniteCovalentRadius {
                atom_id,
                atomic_number,
            } => InterventionDisabledReason::NonFiniteCovalentRadius {
                atom_id,
                atomic_number,
            },
            DomainError::NonPositiveCovalentRadius {
                atom_id,
                atomic_number,
            } => InterventionDisabledReason::NonPositiveCovalentRadius {
                atom_id,
                atomic_number,
            },
            _ => InterventionDisabledReason::GeometryCalculationFailed,
        }
    }

    /// Explicit disabled operational availability for a backend-dependent manual
    /// intervention. Reference errors are surfaced when present, but every
    /// otherwise valid intervention is still disabled because no validated
    /// backend-aware electron-allocation/intervention pathway is integrated.
    /// This says nothing about whether an ordinary force/energy
    /// backend is otherwise available. For the implemented formation geometry
    /// subset, use [`Self::manual_bond_formation_geometry_availability`].
    pub fn manual_intervention_availability(
        &self,
        intervention: ManualBondIntervention,
    ) -> InterventionAvailability {
        if let Err(reason) = self.validate_manual_intervention_references(intervention) {
            return InterventionAvailability::Disabled { reason };
        }
        InterventionAvailability::no_backend()
    }

    /// Attempting the complete backend-dependent intervention is always an
    /// error in this domain layer. Formation's implemented nuclear-position
    /// geometry is available only through the explicitly named
    /// [`Self::execute_manual_bond_formation_geometry`] method; homolytic and
    /// heterolytic cleavage remain unavailable because electron allocation and
    /// backend acceptance are not implemented or faked.
    pub fn execute_manual_intervention(
        &mut self,
        intervention: ManualBondIntervention,
    ) -> Result<CommandOutcome, DomainError> {
        self.validate_manual_intervention_reference_errors(intervention)?;
        Err(DomainError::ManualInterventionUnavailable)
    }

    fn validate_manual_intervention_references(
        &self,
        intervention: ManualBondIntervention,
    ) -> Result<(), InterventionDisabledReason> {
        match intervention {
            ManualBondIntervention::FormBond { first, second } => {
                if first == second {
                    return Err(InterventionDisabledReason::IndistinctEndpoints);
                }
                if !self.atoms.contains_key(&first) {
                    return Err(InterventionDisabledReason::AtomNotFound(first));
                }
                if !self.atoms.contains_key(&second) {
                    return Err(InterventionDisabledReason::AtomNotFound(second));
                }
                Ok(())
            }
            ManualBondIntervention::CleaveHomolytic { bond } => {
                if self.derived_connectivity.bond(bond).is_none() {
                    return Err(InterventionDisabledReason::BondNotFound(bond));
                }
                Ok(())
            }
            ManualBondIntervention::CleaveHeterolytic { bond, recipient } => {
                let Some(record) = self.derived_connectivity.bond(bond) else {
                    return Err(InterventionDisabledReason::BondNotFound(bond));
                };
                if !record.endpoints().contains(recipient) {
                    return Err(InterventionDisabledReason::RecipientNotEndpoint {
                        bond,
                        recipient,
                    });
                }
                Ok(())
            }
        }
    }

    fn validate_manual_intervention_reference_errors(
        &self,
        intervention: ManualBondIntervention,
    ) -> Result<(), DomainError> {
        match intervention {
            ManualBondIntervention::FormBond { first, second } => {
                if first == second {
                    return Err(DomainError::IndistinctBondEndpoints);
                }
                if !self.atoms.contains_key(&first) {
                    return Err(DomainError::AtomNotFound { id: first });
                }
                if !self.atoms.contains_key(&second) {
                    return Err(DomainError::AtomNotFound { id: second });
                }
                Ok(())
            }
            ManualBondIntervention::CleaveHomolytic { bond } => {
                if self.derived_connectivity.bond(bond).is_none() {
                    return Err(DomainError::BondNotFound { id: bond });
                }
                Ok(())
            }
            ManualBondIntervention::CleaveHeterolytic { bond, recipient } => {
                let record = self
                    .derived_connectivity
                    .bond(bond)
                    .ok_or(DomainError::BondNotFound { id: bond })?;
                if !record.endpoints().contains(recipient) {
                    return Err(DomainError::InvalidScene {
                        reason: format!(
                            "heterolysis recipient {recipient} is not an endpoint of bond {bond}"
                        ),
                    });
                }
                Ok(())
            }
        }
    }
}

/// Unit labels embedded at the domain serialization boundary. These labels
/// are part of the representation contract; mismatched labels are rejected
/// rather than silently reinterpreting numeric values.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DomainUnitLabelsWire {
    position: String,
    velocity: String,
    time: String,
    mass: String,
    charge: String,
}

impl Default for DomainUnitLabelsWire {
    fn default() -> Self {
        Self {
            position: "angstrom".to_owned(),
            velocity: "angstrom_per_femtosecond".to_owned(),
            time: "femtosecond".to_owned(),
            mass: "unified_atomic_mass_unit".to_owned(),
            charge: "elementary_charge".to_owned(),
        }
    }
}

impl DomainUnitLabelsWire {
    fn validate(&self) -> Result<(), DomainError> {
        if *self == Self::default() {
            Ok(())
        } else {
            Err(DomainError::InvalidScene {
                reason: format!(
                    "unsupported serialized unit labels; expected {:?}, got {:?}",
                    Self::default(),
                    self
                ),
            })
        }
    }
}

#[derive(Serialize, Deserialize)]
struct ChemicalSceneWire {
    units: DomainUnitLabelsWire,
    atoms: Vec<AtomRecord>,
    electronic_state: ElectronicState,
    solvation_environment: SolvationEnvironment,
    derived_connectivity: DerivedConnectivity,
    next_atom_id: u64,
    next_bond_id: u64,
    structure_revision: u64,
}

impl Serialize for ChemicalScene {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let wire = ChemicalSceneWire {
            units: DomainUnitLabelsWire::default(),
            atoms: self.atoms.values().copied().collect(),
            electronic_state: self.electronic_state,
            solvation_environment: self.solvation_environment,
            derived_connectivity: self.derived_connectivity.clone(),
            next_atom_id: self.next_atom_id,
            next_bond_id: self.next_bond_id,
            structure_revision: self.structure_revision,
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ChemicalScene {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ChemicalSceneWire::deserialize(deserializer)?;
        Self::from_wire(wire).map_err(serde::de::Error::custom)
    }
}

impl ChemicalScene {
    fn from_wire(value: ChemicalSceneWire) -> Result<Self, DomainError> {
        value.units.validate()?;
        let mut atoms = BTreeMap::new();
        for atom in value.atoms {
            if atoms.insert(atom.id(), atom).is_some() {
                return Err(DomainError::DuplicateAtomId { id: atom.id() });
            }
        }
        let scene = Self {
            atoms,
            electronic_state: value.electronic_state,
            solvation_environment: value.solvation_environment,
            derived_connectivity: value.derived_connectivity,
            next_atom_id: value.next_atom_id,
            next_bond_id: value.next_bond_id,
            structure_revision: value.structure_revision,
            // Undo history is session-local and intentionally not restored by
            // this representation. Loading therefore cannot imply time travel.
            history: CommandHistory::default(),
        };
        scene.validate()?;
        Ok(scene)
    }
}
