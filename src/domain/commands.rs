//! Validated atomic commands and undo/redo bookkeeping.
//!
//! Undo and redo invert authoritative **edit state** only. They do not rewind
//! simulation time, undo thermalization/velocity history, restore a backend
//! process state, or make stale derived connectivity current. Simulation time
//! is owned by the simulation layer; the domain encodes that explicitly in
//! [`SimulationTimeEffect`].

use serde::{Deserialize, Serialize};

use crate::domain::{
    AtomId, AtomRecord, AtomSpec, ElectronicState, Multiplicity, MultiplicitySelection, Position,
    SolvationEnvironment,
};

/// User/edit-level command accepted by [`crate::domain::ChemicalScene`].
///
/// Commands are validated completely before mutation. Invalid commands are
/// rejected atomically without partial changes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainCommand {
    /// Add an atom and explicitly select the resulting total multiplicity.
    AddAtom {
        /// Atom input specification.
        atom: AtomSpec,
        /// Automatic-lowest-valid or manual resulting multiplicity.
        resulting_multiplicity: MultiplicitySelection,
    },
    /// Move an atom to a new authoritative position in angstroms. Velocity is
    /// deliberately unchanged by this pure repositioning command.
    MoveAtom {
        /// Atom to move.
        atom_id: AtomId,
        /// New finite position in angstroms.
        position: Position,
    },
    /// Reposition exactly two atoms for a user-requested manual bond-formation
    /// geometry intervention.
    ///
    /// This variant is named by user intent, but the authoritative edit is only
    /// a pair of nuclear-position changes. It does not allocate electrons,
    /// insert a derived bond, claim that a bond exists, or establish that any
    /// backend accepted the intervention. The two new positions are stored in
    /// the command so the inverse edit can restore the two prior positions
    /// exactly as one undoable history entry.
    ManualBondFormation {
        /// First atom endpoint.
        first_atom_id: AtomId,
        /// Second atom endpoint.
        second_atom_id: AtomId,
        /// Precomputed new finite position of the first atom in angstroms.
        first_new_position: Position,
        /// Precomputed new finite position of the second atom in angstroms.
        second_new_position: Position,
    },
    /// Delete an atom and explicitly select the resulting total multiplicity.
    DeleteAtom {
        /// Atom to delete.
        atom_id: AtomId,
        /// Automatic-lowest-valid or manual resulting multiplicity.
        resulting_multiplicity: MultiplicitySelection,
    },
    /// Delete several atoms as one atomic, single-history-entry edit and
    /// explicitly select the resulting total multiplicity.
    ///
    /// The command carries the exact atom-ID set rather than a molecule,
    /// connectivity, or selection object. Derived connectivity is not
    /// authoritative input; incident cache entries are removed as invalidation
    /// bookkeeping. Validation rejects an empty set, duplicate IDs, unknown
    /// IDs, and invalid resulting electronic states before any mutation.
    DeleteAtoms {
        /// Non-empty, duplicate-free atoms to delete in one transaction.
        atom_ids: Vec<AtomId>,
        /// Automatic-lowest-valid or manual resulting multiplicity.
        resulting_multiplicity: MultiplicitySelection,
    },
    /// Change only the simulation-level total multiplicity.
    SetTotalMultiplicity {
        /// New multiplicity validated against the unchanged electron count.
        multiplicity: Multiplicity,
    },
    /// Change only the authoritative solvation environment.
    ///
    /// The new value is already fully typed, so support for a particular
    /// backend/method combination is deliberately not decided here. Backend
    /// adapters must reject unsupported combinations explicitly rather than
    /// normalizing or ignoring this authoritative input.
    SetSolvationEnvironment {
        /// New typed solvation environment.
        environment: SolvationEnvironment,
    },
}

impl DomainCommand {
    /// Convenience constructor for an add-atom command.
    pub const fn add_atom(atom: AtomSpec, resulting_multiplicity: MultiplicitySelection) -> Self {
        Self::AddAtom {
            atom,
            resulting_multiplicity,
        }
    }

    /// Convenience constructor for a move command.
    pub const fn move_atom(atom_id: AtomId, position: Position) -> Self {
        Self::MoveAtom { atom_id, position }
    }

    /// Convenience constructor for a manual bond-formation geometry command.
    ///
    /// The caller supplies precomputed positions. Use
    /// [`crate::domain::ChemicalScene::plan_manual_bond_formation_geometry`] to
    /// compute them from sourced covalent radii rather than inventing radii or
    /// geometry in integration code.
    pub const fn manual_bond_formation(
        first_atom_id: AtomId,
        second_atom_id: AtomId,
        first_new_position: Position,
        second_new_position: Position,
    ) -> Self {
        Self::ManualBondFormation {
            first_atom_id,
            second_atom_id,
            first_new_position,
            second_new_position,
        }
    }

    /// Convenience constructor for a single-atom delete command.
    pub const fn delete_atom(
        atom_id: AtomId,
        resulting_multiplicity: MultiplicitySelection,
    ) -> Self {
        Self::DeleteAtom {
            atom_id,
            resulting_multiplicity,
        }
    }

    /// Convenience constructor for an atomic multi-atom delete command.
    ///
    /// The IDs are preserved exactly so validation can report duplicates in
    /// caller-supplied order. Scene command planning canonicalizes the edit
    /// set after proving that the IDs are unique.
    pub fn delete_atoms<I>(atom_ids: I, resulting_multiplicity: MultiplicitySelection) -> Self
    where
        I: IntoIterator<Item = AtomId>,
    {
        Self::DeleteAtoms {
            atom_ids: atom_ids.into_iter().collect(),
            resulting_multiplicity,
        }
    }

    /// Convenience constructor for a multiplicity command.
    pub const fn set_total_multiplicity(multiplicity: Multiplicity) -> Self {
        Self::SetTotalMultiplicity { multiplicity }
    }

    /// Convenience constructor for a solvation-environment command.
    pub const fn set_solvation_environment(environment: SolvationEnvironment) -> Self {
        Self::SetSolvationEnvironment { environment }
    }
}

/// Concrete state operations generated after complete validation. Keeping
/// forward and inverse edit sets is what makes redo restore the original stable
/// atom ID rather than allocating a new one.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StateEdit {
    InsertAtom(AtomRecord),
    RemoveAtom(AtomId),
    SetAtomPosition { atom_id: AtomId, position: Position },
    SetElectronicState(ElectronicState),
    SetSolvationEnvironment(SolvationEnvironment),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CommandRecord {
    pub command: DomainCommand,
    pub forward: Vec<StateEdit>,
    pub inverse: Vec<StateEdit>,
    pub effect: CommandEffect,
}

/// User-visible effect of a successfully applied command.
#[derive(Clone, Debug, PartialEq)]
pub enum CommandEffect {
    /// An atom was inserted with this stable ID.
    AtomAdded {
        /// Assigned stable atom ID.
        atom_id: AtomId,
    },
    /// An atom was repositioned.
    AtomMoved {
        /// Moved atom ID.
        atom_id: AtomId,
    },
    /// Two atoms were repositioned for manual bond-formation geometry.
    ///
    /// This effect reports only the completed nuclear-position edit. It is not
    /// evidence that a chemical bond exists or that backend electronic-structure
    /// validation accepted the user intervention.
    ManualBondFormationGeometryApplied {
        /// First repositioned atom ID.
        first_atom_id: AtomId,
        /// Second repositioned atom ID.
        second_atom_id: AtomId,
    },
    /// An atom was deleted.
    AtomDeleted {
        /// Deleted atom ID.
        atom_id: AtomId,
    },
    /// Several atoms were deleted in one atomic edit.
    AtomsDeleted {
        /// Deleted atom IDs in the canonical order used by the edit.
        atom_ids: Vec<AtomId>,
    },
    /// Total multiplicity changed.
    TotalMultiplicitySet {
        /// New multiplicity.
        multiplicity: Multiplicity,
    },
    /// Solvation environment changed.
    SolvationEnvironmentSet {
        /// New typed solvation environment.
        environment: SolvationEnvironment,
    },
}

/// Result of applying a new command.
#[derive(Clone, Debug, PartialEq)]
pub struct CommandOutcome {
    revision: u64,
    effect: CommandEffect,
}

impl CommandOutcome {
    pub(crate) const fn new(revision: u64, effect: CommandEffect) -> Self {
        Self { revision, effect }
    }

    /// New monotonic structural/edit revision.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Effect, including any assigned stable atom ID.
    pub fn effect(&self) -> &CommandEffect {
        &self.effect
    }
}

/// Direction of a history operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UndoRedoDirection {
    /// Inverse edit was applied.
    Undo,
    /// Forward edit was reapplied.
    Redo,
}

/// Explicit simulation-time effect of undo/redo.
///
/// There is intentionally only one value: undo/redo **never rewinds simulation
/// time**. The clock is external to this edit history and continues unaffected.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimulationTimeEffect {
    /// Simulation time was not rewound or otherwise changed.
    NotRewound,
}

/// Result of undo or redo.
#[derive(Clone, Debug, PartialEq)]
pub struct UndoRedoOutcome {
    direction: UndoRedoDirection,
    command: DomainCommand,
    revision: u64,
    effect: CommandEffect,
    simulation_time_effect: SimulationTimeEffect,
}

impl UndoRedoOutcome {
    pub(crate) const fn new(
        direction: UndoRedoDirection,
        command: DomainCommand,
        revision: u64,
        effect: CommandEffect,
    ) -> Self {
        Self {
            direction,
            command,
            revision,
            effect,
            simulation_time_effect: SimulationTimeEffect::NotRewound,
        }
    }

    /// Whether this was undo or redo.
    pub const fn direction(&self) -> UndoRedoDirection {
        self.direction
    }

    /// Command whose forward or inverse edit was applied.
    pub fn command(&self) -> &DomainCommand {
        &self.command
    }

    /// New monotonic structural/edit revision. Undo itself is a new edit; it
    /// does not restore an old revision counter or time value.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Effect of the original command.
    pub fn effect(&self) -> &CommandEffect {
        &self.effect
    }

    /// Always [`SimulationTimeEffect::NotRewound`].
    pub const fn simulation_time_effect(&self) -> SimulationTimeEffect {
        self.simulation_time_effect
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CommandHistory {
    undo_stack: Vec<CommandRecord>,
    redo_stack: Vec<CommandRecord>,
}

impl CommandHistory {
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    pub fn push_new(&mut self, record: CommandRecord) {
        self.undo_stack.push(record);
        self.redo_stack.clear();
    }

    pub fn pop_undo(&mut self) -> Option<CommandRecord> {
        self.undo_stack.pop()
    }

    pub fn pop_redo(&mut self) -> Option<CommandRecord> {
        self.redo_stack.pop()
    }

    pub fn push_undo_without_clearing_redo(&mut self, record: CommandRecord) {
        self.undo_stack.push(record);
    }

    pub fn push_redo(&mut self, record: CommandRecord) {
        self.redo_stack.push(record);
    }
}
