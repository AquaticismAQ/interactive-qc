//! Selection focus model and graph-change reconciliation.
//!
//! Interaction selection is deliberately single-focus: multi-selection is
//! deferred by the design.  A click replaces the current focus rather than
//! adding to it.  The model distinguishes:
//!
//! - molecule focus, anchored at the atom through which it was selected;
//! - atom focus;
//! - bond focus; and
//! - empty focus.
//!
//! Modifier policy is explicit and deterministic.  For a left click, Shift on
//! an atom selects that atom; Ctrl on a bond selects that bond.  Ctrl+Shift on
//! an atom still selects the atom, and Ctrl+Shift on a bond still selects the
//! bond.  Ctrl alone does not change atom semantics, and Shift alone does not
//! change bond semantics.  Empty viewport space clears focus; UI hits are
//! ignored so clicking UI never affects focus.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use super::ids::{AtomId, BondId};
use super::input::PointerModifiers;
use super::picking::HitTarget;

/// Unordered endpoints of a bond, canonically ordered by atom ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BondEndpoints {
    /// Lower-ordered endpoint.
    pub first: AtomId,
    /// Higher-ordered endpoint.
    pub second: AtomId,
}

impl BondEndpoints {
    /// Creates canonical endpoint ordering for an undirected bond.
    pub fn new(a: AtomId, b: AtomId) -> Self {
        if a <= b {
            Self {
                first: a,
                second: b,
            }
        } else {
            Self {
                first: b,
                second: a,
            }
        }
    }

    /// Whether `atom` is one of the endpoints.
    pub const fn contains(&self, atom: AtomId) -> bool {
        self.first.0 == atom.0 || self.second.0 == atom.0
    }
}

/// Validation error for an interaction graph snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// The same stable atom ID appeared more than once.
    DuplicateAtomId(AtomId),
    /// The same stable bond ID appeared more than once.
    DuplicateBondId(BondId),
    /// A bond used an atom not present in the atom set.
    MissingEndpoint {
        /// Bond containing the invalid endpoint.
        bond: BondId,
        /// Missing endpoint atom.
        endpoint: AtomId,
    },
    /// A bond connected an atom to itself.
    IdenticalEndpoints {
        /// Invalid bond.
        bond: BondId,
        /// Repeated atom.
        atom: AtomId,
    },
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateAtomId(atom) => write!(formatter, "duplicate {atom}"),
            Self::DuplicateBondId(bond) => write!(formatter, "duplicate {bond}"),
            Self::MissingEndpoint { bond, endpoint } => {
                write!(formatter, "{bond} references missing {endpoint}")
            }
            Self::IdenticalEndpoints { bond, atom } => {
                write!(formatter, "{bond} connects {atom} to itself")
            }
        }
    }
}

impl std::error::Error for GraphError {}

/// Immutable connectivity snapshot used by focus logic.
///
/// This is not authoritative chemistry state.  Integration builds it from the
/// current derived/manual bond graph whenever hit interpretation or
/// reconciliation is needed.  Low atom counts make its simple adjacency
/// reconstruction inexpensive and predictable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSnapshot {
    atoms: BTreeSet<AtomId>,
    bonds: BTreeMap<BondId, BondEndpoints>,
}

impl GraphSnapshot {
    /// Creates a validated graph snapshot.
    ///
    /// `bonds` entries are `(bond_id, endpoint_a, endpoint_b)`.  Endpoint order
    /// is not significant and is canonicalized.
    pub fn new(atoms: &[AtomId], bonds: &[(BondId, AtomId, AtomId)]) -> Result<Self, GraphError> {
        let mut atom_set = BTreeSet::new();
        for &atom in atoms {
            if !atom_set.insert(atom) {
                return Err(GraphError::DuplicateAtomId(atom));
            }
        }
        let mut bond_map = BTreeMap::new();

        for &(bond, endpoint_a, endpoint_b) in bonds {
            if bond_map.contains_key(&bond) {
                return Err(GraphError::DuplicateBondId(bond));
            }
            if endpoint_a == endpoint_b {
                return Err(GraphError::IdenticalEndpoints {
                    bond,
                    atom: endpoint_a,
                });
            }
            for endpoint in [endpoint_a, endpoint_b] {
                if !atom_set.contains(&endpoint) {
                    return Err(GraphError::MissingEndpoint { bond, endpoint });
                }
            }
            bond_map.insert(bond, BondEndpoints::new(endpoint_a, endpoint_b));
        }

        Ok(Self {
            atoms: atom_set,
            bonds: bond_map,
        })
    }

    /// Empty graph containing no atoms or bonds.
    pub fn empty() -> Self {
        Self {
            atoms: BTreeSet::new(),
            bonds: BTreeMap::new(),
        }
    }

    /// Number of atoms in the snapshot.
    pub fn atom_count(&self) -> usize {
        self.atoms.len()
    }

    /// Number of bonds in the snapshot.
    pub fn bond_count(&self) -> usize {
        self.bonds.len()
    }

    /// Whether an atom ID exists.
    pub fn contains_atom(&self, atom: AtomId) -> bool {
        self.atoms.contains(&atom)
    }

    /// Whether a bond ID exists.
    pub fn contains_bond(&self, bond: BondId) -> bool {
        self.bonds.contains_key(&bond)
    }

    /// Canonical endpoints for a bond if it exists.
    pub fn bond_endpoints(&self, bond: BondId) -> Option<BondEndpoints> {
        self.bonds.get(&bond).copied()
    }

    /// Iterates atom IDs in stable order.
    pub fn atoms(&self) -> impl Iterator<Item = AtomId> + '_ {
        self.atoms.iter().copied()
    }

    /// Iterates bonds in stable ID order.
    pub fn bonds(&self) -> impl Iterator<Item = (BondId, BondEndpoints)> + '_ {
        self.bonds
            .iter()
            .map(|(bond, endpoints)| (*bond, *endpoints))
    }

    /// Computes the connected component containing `anchor`.
    ///
    /// An isolated valid atom produces a one-member component.  Returns `None`
    /// if the anchor atom is absent.
    pub fn connected_component(&self, anchor: AtomId) -> Option<BTreeSet<AtomId>> {
        if !self.contains_atom(anchor) {
            return None;
        }

        let mut adjacency: BTreeMap<AtomId, Vec<AtomId>> =
            self.atoms.iter().map(|atom| (*atom, Vec::new())).collect();
        for endpoints in self.bonds.values() {
            adjacency
                .entry(endpoints.first)
                .or_default()
                .push(endpoints.second);
            adjacency
                .entry(endpoints.second)
                .or_default()
                .push(endpoints.first);
        }

        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::from([anchor]);
        visited.insert(anchor);

        while let Some(atom) = queue.pop_front() {
            if let Some(neighbors) = adjacency.get(&atom) {
                for &neighbor in neighbors {
                    if visited.insert(neighbor) {
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        Some(visited)
    }
}

/// Current single-object viewport focus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Focus {
    /// No focused object.
    Empty,
    /// A molecule connected component.  `anchor` is the atom through which the
    /// molecule was selected and is the stable identity followed after graph
    /// changes.  `members` is the component snapshot at selection or last
    /// reconciliation and always includes the anchor when constructed by this
    /// module.
    Molecule {
        /// Anchor atom used to follow component identity.
        anchor: AtomId,
        /// Atoms in the anchored connected component.
        members: BTreeSet<AtomId>,
    },
    /// One focused atom.
    Atom(AtomId),
    /// One focused bond.
    Bond(BondId),
}

impl Focus {
    /// Whether focus is empty.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

/// High-level interpretation of a click before graph membership is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClickIntent {
    /// Focus the connected molecule anchored at this atom.  If the atom is
    /// isolated, application of the intent produces atom focus instead.
    FocusMolecule {
        /// Atom anchoring the molecule focus.
        anchor: AtomId,
    },
    /// Focus one atom.
    FocusAtom {
        /// Atom to focus.
        atom: AtomId,
    },
    /// Focus one bond.
    FocusBond {
        /// Bond to focus.
        bond: BondId,
    },
    /// Clear focus because empty viewport space was clicked.
    ClearFocus,
    /// Leave focus unchanged, for example for a UI hit or a bond hit without
    /// its required modifier.
    Ignore,
}

impl ClickIntent {
    /// Interprets a left-click hit with explicit Shift/Ctrl modifiers.
    ///
    /// Deterministic precedence:
    ///
    /// - bond + Ctrl (with or without Shift) → bond focus;
    /// - atom + Shift (with or without Ctrl) → atom focus;
    /// - atom without Shift → molecule focus anchored at the atom;
    /// - bond without Ctrl and all UI hits → ignored;
    /// - no hit → clear focus, regardless of modifiers.
    pub fn from_left_click(hit: Option<HitTarget>, modifiers: PointerModifiers) -> Self {
        match hit {
            Some(HitTarget::Bond(bond)) if modifiers.ctrl => Self::FocusBond { bond },
            Some(HitTarget::Atom(atom)) if modifiers.shift => Self::FocusAtom { atom },
            Some(HitTarget::Atom(anchor)) => Self::FocusMolecule { anchor },
            Some(HitTarget::Bond(_)) | Some(HitTarget::Ui) => Self::Ignore,
            None => Self::ClearFocus,
        }
    }

    /// Interprets the object target for a right-click context-menu activation.
    ///
    /// A context menu is object-centric: atoms use ordinary molecule/atom focus
    /// rules, while bonds are focused directly so a bond menu can correspond to
    /// the object under the pointer.  Empty space and UI do not alter focus.
    pub fn from_context_menu_target(hit: Option<HitTarget>) -> Self {
        match hit {
            Some(HitTarget::Atom(anchor)) => Self::FocusMolecule { anchor },
            Some(HitTarget::Bond(bond)) => Self::FocusBond { bond },
            Some(HitTarget::Ui) | None => Self::Ignore,
        }
    }
}

/// Kind of transition produced by applying a click intent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusTransitionKind {
    /// Focus was already in the requested state.
    Unchanged,
    /// Molecule focus was established or replaced.
    FocusedMolecule,
    /// Atom focus was established or replaced.
    FocusedAtom,
    /// Bond focus was established or replaced.
    FocusedBond,
    /// Focus was cleared.
    Cleared,
    /// Input was deliberately ignored.
    Ignored,
}

/// Before/after record for a selection operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusTransition {
    /// Focus before the operation.
    pub previous: Focus,
    /// Focus after the operation.
    pub current: Focus,
    /// Classification of the operation.
    pub kind: FocusTransitionKind,
}

impl FocusTransition {
    /// Whether focus changed.
    pub fn changed(&self) -> bool {
        self.previous != self.current
    }
}

/// Action taken during graph reconciliation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReconciliationAction {
    /// Empty focus remained empty.
    RetainedEmpty,
    /// Molecule focus already matched the anchor's current component.
    RetainedMolecule,
    /// Molecule focus followed the component currently containing its anchor.
    FollowedMoleculeAnchor,
    /// Atom focus remained valid.
    RetainedAtom,
    /// Bond focus remained valid.
    RetainedBond,
    /// Atom focus was cleared because the atom ID no longer exists.
    ClearedMissingAtom,
    /// Bond focus was cleared because the bond ID no longer exists.
    ClearedMissingBond,
    /// Molecule focus was cleared because its anchor atom no longer exists.
    ClearedMissingMoleculeAnchor,
}

/// Before/after record for graph reconciliation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusReconciliation {
    /// Focus before reconciliation.
    pub previous: Focus,
    /// Focus after reconciliation.
    pub current: Focus,
    /// Rule that was applied.
    pub action: ReconciliationAction,
}

impl FocusReconciliation {
    /// Whether reconciliation changed focus.
    pub fn changed(&self) -> bool {
        self.previous != self.current
    }

    /// Whether reconciliation cleared focus.
    pub fn cleared(&self) -> bool {
        !self.previous.is_empty() && self.current.is_empty()
    }
}

/// Stateful owner of the current single focus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusModel {
    focus: Focus,
}

impl Default for FocusModel {
    fn default() -> Self {
        Self::new()
    }
}

impl FocusModel {
    /// Creates an empty focus model.
    pub const fn new() -> Self {
        Self {
            focus: Focus::Empty,
        }
    }

    /// Current focus.
    pub fn focus(&self) -> &Focus {
        &self.focus
    }

    /// Replaces focus directly.
    ///
    /// This is primarily useful for integration restore/migration paths.  Use
    /// click application or reconciliation for ordinary interaction behavior.
    pub fn set_focus(&mut self, focus: Focus) {
        self.focus = focus;
    }

    /// Clears focus.
    pub fn clear(&mut self) {
        self.focus = Focus::Empty;
    }

    /// Applies a left-click hit and explicit modifiers against a graph
    /// snapshot.  Multi-selection is intentionally not represented.
    pub fn apply_click(
        &mut self,
        hit: Option<HitTarget>,
        modifiers: PointerModifiers,
        graph: &GraphSnapshot,
    ) -> FocusTransition {
        let intent = ClickIntent::from_left_click(hit, modifiers);
        self.apply_intent(intent, graph)
    }

    /// Applies the object focus required before opening a right-click context
    /// menu.  Empty space and UI leave focus unchanged.
    pub fn apply_context_menu_target(
        &mut self,
        hit: Option<HitTarget>,
        graph: &GraphSnapshot,
    ) -> FocusTransition {
        if let Some(hit_target) = hit {
            let previous = self.focus.clone();
            let already_focused = match (hit_target, &previous) {
                (HitTarget::Atom(atom), Focus::Atom(focused_atom)) => {
                    atom == *focused_atom && graph.contains_atom(atom)
                }
                (HitTarget::Atom(atom), Focus::Molecule { anchor, .. }) => graph
                    .connected_component(*anchor)
                    .is_some_and(|component| component.contains(&atom)),
                (HitTarget::Bond(bond), Focus::Bond(focused_bond)) => {
                    bond == *focused_bond && graph.contains_bond(bond)
                }
                _ => false,
            };
            if already_focused {
                let current = match &previous {
                    Focus::Molecule { anchor, .. } => graph
                        .connected_component(*anchor)
                        .map(|members| Focus::Molecule {
                            anchor: *anchor,
                            members,
                        })
                        .unwrap_or(Focus::Empty),
                    _ => previous.clone(),
                };
                let kind = if current == previous {
                    FocusTransitionKind::Unchanged
                } else {
                    match current {
                        Focus::Empty => FocusTransitionKind::Cleared,
                        Focus::Molecule { .. } => FocusTransitionKind::FocusedMolecule,
                        Focus::Atom(_) => FocusTransitionKind::FocusedAtom,
                        Focus::Bond(_) => FocusTransitionKind::FocusedBond,
                    }
                };
                self.focus = current.clone();
                return FocusTransition {
                    previous,
                    current,
                    kind,
                };
            }
        }

        let intent = ClickIntent::from_context_menu_target(hit);
        self.apply_intent(intent, graph)
    }

    /// Reconciles focus after any atom/bond graph change.
    ///
    /// Rules are intentionally simple and deterministic:
    ///
    /// - valid atom and bond IDs are retained even if connectivity changes;
    /// - molecule focus follows the connected component containing its anchor;
    /// - focus whose required atom, bond, or molecule anchor no longer exists
    ///   is cleared.
    ///
    /// A molecule focus is *not* converted to atom focus merely because a split
    /// leaves its anchor isolated.  Atom focus and molecule focus record
    /// different user intent; the component snapshot simply becomes a
    /// one-member molecule component in that case.
    pub fn reconcile(&mut self, graph: &GraphSnapshot) -> FocusReconciliation {
        let previous = self.focus.clone();
        let (current, action) = match &previous {
            Focus::Empty => (Focus::Empty, ReconciliationAction::RetainedEmpty),
            Focus::Atom(atom) => {
                if graph.contains_atom(*atom) {
                    (previous.clone(), ReconciliationAction::RetainedAtom)
                } else {
                    (Focus::Empty, ReconciliationAction::ClearedMissingAtom)
                }
            }
            Focus::Bond(bond) => {
                if graph.contains_bond(*bond) {
                    (previous.clone(), ReconciliationAction::RetainedBond)
                } else {
                    (Focus::Empty, ReconciliationAction::ClearedMissingBond)
                }
            }
            Focus::Molecule { anchor, .. } => {
                if let Some(component) = graph.connected_component(*anchor) {
                    let next = Focus::Molecule {
                        anchor: *anchor,
                        members: component,
                    };
                    let action = if next == previous {
                        ReconciliationAction::RetainedMolecule
                    } else {
                        ReconciliationAction::FollowedMoleculeAnchor
                    };
                    (next, action)
                } else {
                    (
                        Focus::Empty,
                        ReconciliationAction::ClearedMissingMoleculeAnchor,
                    )
                }
            }
        };

        self.focus = current.clone();
        FocusReconciliation {
            previous,
            current,
            action,
        }
    }

    fn apply_intent(&mut self, intent: ClickIntent, graph: &GraphSnapshot) -> FocusTransition {
        let previous = self.focus.clone();
        if matches!(intent, ClickIntent::Ignore) {
            return FocusTransition {
                current: previous.clone(),
                previous,
                kind: FocusTransitionKind::Ignored,
            };
        }

        let next = match intent {
            ClickIntent::FocusMolecule { anchor } => molecule_or_atom_focus(anchor, graph),
            ClickIntent::FocusAtom { atom } => {
                if graph.contains_atom(atom) {
                    Focus::Atom(atom)
                } else {
                    Focus::Empty
                }
            }
            ClickIntent::FocusBond { bond } => {
                if graph.contains_bond(bond) {
                    Focus::Bond(bond)
                } else {
                    Focus::Empty
                }
            }
            ClickIntent::ClearFocus => Focus::Empty,
            ClickIntent::Ignore => unreachable!("ignore returned before focus resolution"),
        };

        let kind = if next == previous {
            FocusTransitionKind::Unchanged
        } else {
            match next {
                Focus::Empty => FocusTransitionKind::Cleared,
                Focus::Molecule { .. } => FocusTransitionKind::FocusedMolecule,
                Focus::Atom(_) => FocusTransitionKind::FocusedAtom,
                Focus::Bond(_) => FocusTransitionKind::FocusedBond,
            }
        };

        self.focus = next.clone();
        FocusTransition {
            previous,
            current: next,
            kind,
        }
    }
}

fn molecule_or_atom_focus(anchor: AtomId, graph: &GraphSnapshot) -> Focus {
    let Some(component) = graph.connected_component(anchor) else {
        return Focus::Empty;
    };

    if component.len() == 1 {
        Focus::Atom(anchor)
    } else {
        Focus::Molecule {
            anchor,
            members: component,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn atom(raw: u64) -> AtomId {
        AtomId::new(raw)
    }

    fn bond(raw: u64) -> BondId {
        BondId::new(raw)
    }

    fn atom_hit(raw: u64) -> HitTarget {
        HitTarget::Atom(atom(raw))
    }

    fn bond_hit(raw: u64) -> HitTarget {
        HitTarget::Bond(bond(raw))
    }

    fn graph(atoms: &[u64], bonds: &[(u64, u64, u64)]) -> GraphSnapshot {
        let atoms: Vec<_> = atoms.iter().copied().map(AtomId::new).collect();
        let bonds: Vec<_> = bonds
            .iter()
            .map(|&(bond, a, b)| (BondId::new(bond), AtomId::new(a), AtomId::new(b)))
            .collect();
        GraphSnapshot::new(&atoms, &bonds).expect("test graph should be valid")
    }

    fn member_set(raw: &[u64]) -> BTreeSet<AtomId> {
        raw.iter().copied().map(AtomId::new).collect()
    }

    fn assert_molecule_focus(focus: &Focus, anchor: u64, members: &[u64]) {
        let Focus::Molecule {
            anchor: actual_anchor,
            members: actual_members,
        } = focus
        else {
            panic!("expected molecule focus, got {focus:?}");
        };
        assert_eq!(*actual_anchor, atom(anchor));
        assert_eq!(*actual_members, member_set(members));
    }

    #[test]
    fn graph_validation_rejects_duplicate_missing_and_self_connected_bonds() {
        let atoms = [atom(1), atom(2)];

        assert!(matches!(
            GraphSnapshot::new(&[atom(1), atom(1)], &[]),
            Err(GraphError::DuplicateAtomId(_))
        ));
        assert!(matches!(
            GraphSnapshot::new(&atoms, &[(bond(1), atom(1), atom(1))]),
            Err(GraphError::IdenticalEndpoints { .. })
        ));
        assert!(matches!(
            GraphSnapshot::new(&atoms, &[(bond(1), atom(1), atom(3))]),
            Err(GraphError::MissingEndpoint { .. })
        ));
        assert!(matches!(
            GraphSnapshot::new(
                &atoms,
                &[(bond(1), atom(1), atom(2)), (bond(1), atom(2), atom(1)),],
            ),
            Err(GraphError::DuplicateBondId(_))
        ));
    }

    #[test]
    fn connected_component_includes_isolated_atoms_and_follows_undirected_bonds() {
        let graph = graph(&[1, 2, 3, 4], &[(10, 1, 2), (11, 2, 3)]);

        assert_eq!(
            graph.connected_component(atom(1)).unwrap(),
            member_set(&[1, 2, 3])
        );
        assert_eq!(
            graph.connected_component(atom(4)).unwrap(),
            member_set(&[4])
        );
        assert!(graph.connected_component(atom(99)).is_none());
    }

    #[test]
    fn click_modifier_matrix_is_explicit() {
        let atom_target = Some(atom_hit(1));
        let bond_target = Some(bond_hit(7));

        assert_eq!(
            ClickIntent::from_left_click(atom_target, PointerModifiers::NONE),
            ClickIntent::FocusMolecule { anchor: atom(1) }
        );
        assert_eq!(
            ClickIntent::from_left_click(atom_target, PointerModifiers::SHIFT),
            ClickIntent::FocusAtom { atom: atom(1) }
        );
        assert_eq!(
            ClickIntent::from_left_click(atom_target, PointerModifiers::CTRL),
            ClickIntent::FocusMolecule { anchor: atom(1) }
        );
        assert_eq!(
            ClickIntent::from_left_click(atom_target, PointerModifiers::SHIFT_CTRL),
            ClickIntent::FocusAtom { atom: atom(1) }
        );

        assert_eq!(
            ClickIntent::from_left_click(bond_target, PointerModifiers::NONE),
            ClickIntent::Ignore
        );
        assert_eq!(
            ClickIntent::from_left_click(bond_target, PointerModifiers::SHIFT),
            ClickIntent::Ignore
        );
        assert_eq!(
            ClickIntent::from_left_click(bond_target, PointerModifiers::CTRL),
            ClickIntent::FocusBond { bond: bond(7) }
        );
        assert_eq!(
            ClickIntent::from_left_click(bond_target, PointerModifiers::SHIFT_CTRL),
            ClickIntent::FocusBond { bond: bond(7) }
        );

        for modifiers in [
            PointerModifiers::NONE,
            PointerModifiers::SHIFT,
            PointerModifiers::CTRL,
            PointerModifiers::SHIFT_CTRL,
        ] {
            assert_eq!(
                ClickIntent::from_left_click(None, modifiers),
                ClickIntent::ClearFocus
            );
        }
    }

    #[test]
    fn plain_click_atom_inside_molecule_focuses_molecule_with_atom_anchor() {
        let graph = graph(&[1, 2, 3], &[(10, 1, 2), (11, 2, 3)]);
        let mut model = FocusModel::new();

        let transition = model.apply_click(Some(atom_hit(2)), PointerModifiers::NONE, &graph);

        assert_eq!(transition.kind, FocusTransitionKind::FocusedMolecule);
        assert_molecule_focus(model.focus(), 2, &[1, 2, 3]);
    }

    #[test]
    fn plain_click_isolated_atom_focuses_atom_not_one_member_molecule() {
        let graph = graph(&[1], &[]);
        let mut model = FocusModel::new();

        model.apply_click(Some(atom_hit(1)), PointerModifiers::NONE, &graph);

        assert_eq!(*model.focus(), Focus::Atom(atom(1)));
    }

    #[test]
    fn shift_click_focuses_atom_and_later_shift_click_replaces_it() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let mut model = FocusModel::new();

        model.apply_click(Some(atom_hit(1)), PointerModifiers::SHIFT, &graph);
        assert_eq!(*model.focus(), Focus::Atom(atom(1)));

        model.apply_click(Some(atom_hit(2)), PointerModifiers::SHIFT_CTRL, &graph);
        assert_eq!(*model.focus(), Focus::Atom(atom(2)));
    }

    #[test]
    fn ctrl_click_bond_focuses_bond_but_unmodified_bond_click_is_ignored() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let mut model = FocusModel::new();
        model.set_focus(Focus::Atom(atom(1)));

        let ignored = model.apply_click(Some(bond_hit(10)), PointerModifiers::NONE, &graph);
        assert_eq!(ignored.kind, FocusTransitionKind::Ignored);
        assert_eq!(*model.focus(), Focus::Atom(atom(1)));

        let focused = model.apply_click(Some(bond_hit(10)), PointerModifiers::CTRL, &graph);
        assert_eq!(focused.kind, FocusTransitionKind::FocusedBond);
        assert_eq!(*model.focus(), Focus::Bond(bond(10)));
    }

    #[test]
    fn empty_viewport_click_clears_focus_but_ui_hit_does_not() {
        let graph = graph(&[1], &[]);
        let mut model = FocusModel::new();
        model.set_focus(Focus::Atom(atom(1)));

        let ui = model.apply_click(Some(HitTarget::Ui), PointerModifiers::NONE, &graph);
        assert_eq!(ui.kind, FocusTransitionKind::Ignored);
        assert_eq!(*model.focus(), Focus::Atom(atom(1)));

        let empty = model.apply_click(None, PointerModifiers::SHIFT_CTRL, &graph);
        assert_eq!(empty.kind, FocusTransitionKind::Cleared);
        assert!(model.focus().is_empty());
    }

    #[test]
    fn context_menu_target_focuses_bond_directly_but_empty_space_leaves_focus() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let mut model = FocusModel::new();
        model.set_focus(Focus::Atom(atom(1)));

        model.apply_context_menu_target(None, &graph);
        assert_eq!(*model.focus(), Focus::Atom(atom(1)));

        model.apply_context_menu_target(Some(bond_hit(10)), &graph);
        assert_eq!(*model.focus(), Focus::Bond(bond(10)));
    }

    #[test]
    fn context_menu_preserves_already_focused_bonded_atom() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let mut model = FocusModel::new();
        model.apply_click(Some(atom_hit(1)), PointerModifiers::SHIFT, &graph);
        assert_eq!(*model.focus(), Focus::Atom(atom(1)));

        let transition = model.apply_context_menu_target(Some(atom_hit(1)), &graph);

        assert_eq!(transition.kind, FocusTransitionKind::Unchanged);
        assert_eq!(*model.focus(), Focus::Atom(atom(1)));
    }

    #[test]
    fn context_menu_preserves_molecule_focus_for_click_inside_component() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let mut model = FocusModel::new();
        model.apply_click(Some(atom_hit(1)), PointerModifiers::NONE, &graph);
        assert_molecule_focus(model.focus(), 1, &[1, 2]);

        let transition = model.apply_context_menu_target(Some(atom_hit(2)), &graph);

        assert_eq!(transition.kind, FocusTransitionKind::Unchanged);
        assert_molecule_focus(model.focus(), 1, &[1, 2]);
    }

    #[test]
    fn context_menu_uses_molecule_rule_for_unfocused_atom() {
        let graph = graph(&[1, 2, 3], &[(10, 1, 2)]);
        let mut model = FocusModel::new();
        model.apply_click(Some(atom_hit(1)), PointerModifiers::SHIFT, &graph);

        let transition = model.apply_context_menu_target(Some(atom_hit(2)), &graph);

        assert_eq!(transition.kind, FocusTransitionKind::FocusedMolecule);
        assert_molecule_focus(model.focus(), 2, &[1, 2]);
    }

    #[test]
    fn stale_click_target_clears_instead_of_creating_dangling_focus() {
        let graph = graph(&[1], &[]);
        let mut model = FocusModel::new();
        model.set_focus(Focus::Atom(atom(1)));

        model.apply_click(Some(atom_hit(99)), PointerModifiers::SHIFT, &graph);
        assert!(model.focus().is_empty());
    }

    #[test]
    fn atom_and_bond_focus_are_retained_after_connectivity_changes_when_ids_exist() {
        let initial = graph(&[1, 2], &[(10, 1, 2)]);
        let changed = graph(&[1, 2, 3], &[(10, 1, 2), (11, 2, 3)]);

        let mut atom_model = FocusModel::new();
        atom_model.apply_click(Some(atom_hit(1)), PointerModifiers::SHIFT, &initial);
        let atom_result = atom_model.reconcile(&changed);
        assert_eq!(atom_result.action, ReconciliationAction::RetainedAtom);
        assert_eq!(*atom_model.focus(), Focus::Atom(atom(1)));

        let mut bond_model = FocusModel::new();
        bond_model.apply_click(Some(bond_hit(10)), PointerModifiers::CTRL, &initial);
        let bond_result = bond_model.reconcile(&changed);
        assert_eq!(bond_result.action, ReconciliationAction::RetainedBond);
        assert_eq!(*bond_model.focus(), Focus::Bond(bond(10)));
    }

    #[test]
    fn invalid_atom_bond_or_molecule_anchor_focus_is_cleared_after_graph_change() {
        let initial = graph(&[1, 2], &[(10, 1, 2)]);
        let reduced = graph(&[2], &[]);

        let mut atom_model = FocusModel::new();
        atom_model.set_focus(Focus::Atom(atom(1)));
        let atom_result = atom_model.reconcile(&reduced);
        assert_eq!(atom_result.action, ReconciliationAction::ClearedMissingAtom);
        assert!(atom_result.cleared());

        let mut bond_model = FocusModel::new();
        bond_model.set_focus(Focus::Bond(bond(10)));
        let bond_result = bond_model.reconcile(&reduced);
        assert_eq!(bond_result.action, ReconciliationAction::ClearedMissingBond);
        assert!(bond_result.cleared());

        let mut molecule_model = FocusModel::new();
        molecule_model.apply_click(Some(atom_hit(1)), PointerModifiers::NONE, &initial);
        let molecule_result = molecule_model.reconcile(&reduced);
        assert_eq!(
            molecule_result.action,
            ReconciliationAction::ClearedMissingMoleculeAnchor
        );
        assert!(molecule_result.cleared());
    }

    #[test]
    fn molecule_focus_follows_anchor_component_after_split_even_if_anchor_is_isolated() {
        let initial = graph(&[1, 2, 3], &[(10, 1, 2), (11, 2, 3)]);
        let split = graph(&[1, 2, 3], &[(11, 2, 3)]);
        let mut model = FocusModel::new();
        model.apply_click(Some(atom_hit(1)), PointerModifiers::NONE, &initial);
        assert_molecule_focus(model.focus(), 1, &[1, 2, 3]);

        let reconciliation = model.reconcile(&split);

        assert_eq!(
            reconciliation.action,
            ReconciliationAction::FollowedMoleculeAnchor
        );
        // The user's molecule intent is retained even though the anchor now
        // forms a one-atom connected component; it is not rewritten as if the
        // user had Shift-clicked an isolated atom.
        assert_molecule_focus(model.focus(), 1, &[1]);
    }

    #[test]
    fn molecule_focus_follows_anchor_component_after_merge() {
        let initial = graph(&[1, 2, 3, 4], &[(10, 1, 2), (11, 3, 4)]);
        let merged = graph(&[1, 2, 3, 4], &[(10, 1, 2), (11, 3, 4), (12, 2, 3)]);
        let mut model = FocusModel::new();
        model.apply_click(Some(atom_hit(1)), PointerModifiers::NONE, &initial);
        assert_molecule_focus(model.focus(), 1, &[1, 2]);

        let reconciliation = model.reconcile(&merged);

        assert_eq!(
            reconciliation.action,
            ReconciliationAction::FollowedMoleculeAnchor
        );
        assert_molecule_focus(model.focus(), 1, &[1, 2, 3, 4]);
    }

    #[test]
    fn unchanged_molecule_component_is_reported_as_retained() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let mut model = FocusModel::new();
        model.apply_click(Some(atom_hit(1)), PointerModifiers::NONE, &graph);

        let reconciliation = model.reconcile(&graph);

        assert_eq!(
            reconciliation.action,
            ReconciliationAction::RetainedMolecule
        );
        assert!(!reconciliation.changed());
    }

    #[test]
    fn empty_focus_reconciles_as_retained_empty() {
        let graph = graph(&[], &[]);
        let mut model = FocusModel::new();

        let reconciliation = model.reconcile(&graph);

        assert_eq!(reconciliation.action, ReconciliationAction::RetainedEmpty);
        assert!(!reconciliation.changed());
    }
}
