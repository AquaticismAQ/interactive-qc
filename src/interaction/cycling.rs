//! Deterministic keyboard cycling between interaction objects.
//!
//! This module is a pure interaction-layer model.  It does not read keyboard
//! devices, decide which keys mean forward or reverse, inspect UI focus, or
//! mutate authoritative chemistry state.  Shell/integration code remains
//! responsible for key bindings, key-repeat policy, UI keyboard-capture routing,
//! product routing relative to other shortcuts, and for applying a returned
//! [`Focus`] to its selection model.
//!
//! # Object inventory and ordering
//!
//! A [`CycleCatalog`] is built from one immutable [`GraphSnapshot`].  It treats
//! every bond ID present in that snapshot as cyclable; the interaction snapshot
//! does not record whether an individual bond was derived or manually
//! represented, so integration controls that distinction when it constructs the
//! snapshot.  Object order is deliberately type-grouped and stable:
//!
//! 1. atoms in the snapshot's ascending [`AtomId`] order;
//! 2. bonds in the snapshot's ascending [`BondId`] order; then
//! 3. molecule components in ascending canonical-anchor order.
//!
//! This is not a spatial ordering.  It is deterministic because it depends only
//! on stable IDs and connectivity in the snapshot, never on insertion order,
//! hash iteration, pointer position, or rendering state.
//!
//! # Molecule identity and singleton components
//!
//! A molecule component is a connected component of the snapshot.  Its cycling
//! identity is its *canonical anchor*: the lowest [`AtomId`] in the component.
//! That anchor is deterministic for a snapshot, but it is not persistent scene
//! identity across edits; components are recomputed whenever a catalog is built.
//!
//! Structurally, an isolated atom and a one-member molecule are the same kind of
//! connected component.  The snapshot alone cannot recover whether the user
//! originally intended atom focus or molecule focus.  The default molecule
//! handling therefore follows the existing click-selection rule: isolated atoms
//! are atom objects, and molecule cycling targets are components with at least
//! two atoms.  Consequently [`CyclingMode::ConcreteObjectsAndMolecules`] does
//! not silently duplicate every isolated atom as both an atom and a molecule.
//! In that inclusive mode, atoms inside multi-member molecules intentionally
//! remain reachable both as individual atom targets and through their molecule
//! target; the two kinds represent different selection intent.  A custom
//! [`CycleFilter`] can explicitly set
//! `include_singleton_molecules`; in that mode singleton molecule targets are
//! separate logical objects and may deliberately duplicate the reachability of
//! an isolated atom when atom targets are also enabled.
//!
//! # Current focus and stale focus
//!
//! Atom and bond focus match by stable ID.  Molecule focus matches through its
//! anchor atom: the focus-membership snapshot is intentionally ignored because
//! it may predate a merge or split.  If the anchor belongs to a molecule target
//! in the catalog, that target is the current cycle position.  If a molecule
//! anchor is missing, belongs only to a singleton component while singleton
//! molecules are excluded, or the focus kind is excluded by the selected mode,
//! the focus is unavailable for cycling.
//!
//! Forward cycling with empty or unavailable focus selects the first target;
//! reverse cycling selects the last target.  The model does not try to infer a
//! successor for a deleted object because stable-ID ordering is not meaningful
//! scene proximity.  If the catalog is empty, focus is left unchanged, even if
//! it is stale; graph reconciliation remains responsible for clearing invalid
//! selection state.  In particular, an empty graph has no targets in every
//! mode, a bondless graph still has atom targets in concrete-object mode, and
//! molecule-only mode has no targets when every component is a singleton.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::ids::{AtomId, BondId};
use super::selection::{Focus, GraphSnapshot};

/// Forward or reverse direction through a cycle catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CycleDirection {
    /// Move toward larger catalog indices, wrapping from the last target to
    /// the first.
    Forward,
    /// Move toward smaller catalog indices, wrapping from the first target to
    /// the last.
    Reverse,
}

impl CycleDirection {
    /// Returns the opposite direction.
    pub const fn opposite(self) -> Self {
        match self {
            Self::Forward => Self::Reverse,
            Self::Reverse => Self::Forward,
        }
    }
}

/// Inclusion filter for cyclable object kinds.
///
/// `include_singleton_molecules` is meaningful only when
/// `include_molecules` is true.  When both are true, every isolated atom is a
/// one-member molecule component and receives a molecule target.  That is an
/// explicit opt-in representation of distinct atom/molecule intent, not the
/// default behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CycleFilter {
    /// Include every atom present in the graph snapshot.
    pub include_atoms: bool,
    /// Include every bond present in the graph snapshot.
    pub include_bonds: bool,
    /// Include molecule connected components.
    pub include_molecules: bool,
    /// Include one-member molecule components when molecules are enabled.
    pub include_singleton_molecules: bool,
}

impl CycleFilter {
    /// Atoms and bonds only.
    pub const CONCRETE_OBJECTS: Self = Self {
        include_atoms: true,
        include_bonds: true,
        include_molecules: false,
        include_singleton_molecules: false,
    };

    /// Atoms, bonds, and molecule components containing at least two atoms.
    pub const CONCRETE_OBJECTS_AND_MOLECULES: Self = Self {
        include_atoms: true,
        include_bonds: true,
        include_molecules: true,
        include_singleton_molecules: false,
    };

    /// Multi-member molecule components only.
    pub const MOLECULES: Self = Self {
        include_atoms: false,
        include_bonds: false,
        include_molecules: true,
        include_singleton_molecules: false,
    };
}

/// Documented cycling modes for common product behavior.
///
/// The default is deliberately limited to atoms and bonds because those are
/// explicitly selectable concrete targets in the existing selection model.
/// Molecule-inclusive behavior is available as a separate explicit mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CyclingMode {
    /// Cycle atoms and bonds only.  This is the default.
    #[default]
    ConcreteObjects,
    /// Cycle atoms, bonds, and multi-member molecule components.
    ConcreteObjectsAndMolecules,
    /// Cycle multi-member molecule components only.
    Molecules,
    /// Use an explicit custom object-kind filter.
    Custom(CycleFilter),
}

impl CyclingMode {
    /// Returns the concrete inclusion filter represented by this mode.
    pub const fn filter(self) -> CycleFilter {
        match self {
            Self::ConcreteObjects => CycleFilter::CONCRETE_OBJECTS,
            Self::ConcreteObjectsAndMolecules => CycleFilter::CONCRETE_OBJECTS_AND_MOLECULES,
            Self::Molecules => CycleFilter::MOLECULES,
            Self::Custom(filter) => filter,
        }
    }
}

/// A connected molecule component with deterministic cycling identity.
///
/// The canonical anchor is always the lowest atom ID in `members`.  Component
/// membership is stored in sorted order by [`BTreeSet`].  Instances are never
/// empty when constructed through [`Self::new`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoleculeComponent {
    anchor: AtomId,
    members: BTreeSet<AtomId>,
}

impl MoleculeComponent {
    /// Creates a component from non-empty membership, choosing the lowest atom
    /// ID as canonical anchor.  Returns `None` for an empty set.
    pub fn new(members: BTreeSet<AtomId>) -> Option<Self> {
        let anchor = members.iter().next().copied()?;
        Some(Self { anchor, members })
    }

    /// Canonical lowest atom ID used as deterministic component identity.
    pub const fn anchor(&self) -> AtomId {
        self.anchor
    }

    /// Sorted component membership.
    pub fn members(&self) -> &BTreeSet<AtomId> {
        &self.members
    }

    /// Number of atoms in the component.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Whether this component is empty.  This is always false for a valid
    /// component but is provided for conventional collection-like usage.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Whether this component contains exactly one atom.
    pub fn is_singleton(&self) -> bool {
        self.members.len() == 1
    }
}

/// Computes every connected component in a graph snapshot.
///
/// The result includes singleton components and is sorted by canonical anchor.
/// Filtering singleton molecules is a cycling-mode decision; this inventory
/// function reports the complete structural partition.
pub fn molecule_components(graph: &GraphSnapshot) -> Vec<MoleculeComponent> {
    let mut adjacency: BTreeMap<AtomId, Vec<AtomId>> =
        graph.atoms().map(|atom| (atom, Vec::new())).collect();
    for (_, endpoints) in graph.bonds() {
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
    let mut components = Vec::new();

    // Atoms are iterated in stable ascending order.  Because components are a
    // partition, the first unvisited atom that discovers a component is always
    // its lowest member, so the output is ordered by canonical anchor.
    for start in graph.atoms() {
        if visited.contains(&start) {
            continue;
        }

        let mut members = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);

        while let Some(atom) = queue.pop_front() {
            members.insert(atom);
            if let Some(neighbors) = adjacency.get(&atom) {
                for &neighbor in neighbors {
                    if visited.insert(neighbor) {
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        let component = MoleculeComponent::new(members)
            .expect("a connected component contains its starting atom");
        components.push(component);
    }

    components
}

/// Kind of object represented by a cycle target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CycleTargetKind {
    /// One atom.
    Atom,
    /// One bond present in the graph snapshot.
    Bond,
    /// One connected molecule component.
    Molecule,
}

/// Stable identity key of a cycle target.
///
/// Molecule keys use the canonical component anchor, not a user-click anchor or
/// a membership snapshot.  The enum declaration order matches the catalog's
/// type-grouped ordering: atoms, then bonds, then molecules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CycleTargetKey {
    /// Stable atom identity.
    Atom(AtomId),
    /// Stable bond identity.
    Bond(BondId),
    /// Canonical molecule component anchor.
    Molecule(AtomId),
}

/// One object that can be reached by keyboard cycling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CycleTarget {
    /// One atom.
    Atom(AtomId),
    /// One bond present in the graph snapshot.
    Bond(BondId),
    /// One connected molecule component.
    Molecule(MoleculeComponent),
}

impl CycleTarget {
    /// Object kind represented by this target.
    pub const fn kind(&self) -> CycleTargetKind {
        match self {
            Self::Atom(_) => CycleTargetKind::Atom,
            Self::Bond(_) => CycleTargetKind::Bond,
            Self::Molecule(_) => CycleTargetKind::Molecule,
        }
    }

    /// Stable identity key used for catalog lookup.
    pub const fn key(&self) -> CycleTargetKey {
        match self {
            Self::Atom(atom) => CycleTargetKey::Atom(*atom),
            Self::Bond(bond) => CycleTargetKey::Bond(*bond),
            Self::Molecule(component) => CycleTargetKey::Molecule(component.anchor()),
        }
    }

    /// Converts this target to the interaction selection focus representation.
    ///
    /// Molecule output always uses the canonical component anchor.  Keyboard
    /// cycling has no pointer-selected atom, so preserving a historical click
    /// anchor would be neither deterministic nor meaningful.
    pub fn to_focus(&self) -> Focus {
        match self {
            Self::Atom(atom) => Focus::Atom(*atom),
            Self::Bond(bond) => Focus::Bond(*bond),
            Self::Molecule(component) => Focus::Molecule {
                anchor: component.anchor(),
                members: component.members().clone(),
            },
        }
    }
}

/// Classification of one cycling operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CycleTransitionKind {
    /// The catalog contained no targets.  Focus was left unchanged.
    NoTargets,
    /// Focus was empty, so the direction-dependent boundary target was chosen:
    /// first for forward cycling or last for reverse cycling.
    StartedFromEmpty,
    /// Non-empty focus did not resolve to any target in the current catalog or
    /// mode, so cycling restarted at the same direction-dependent boundary used
    /// for empty focus.  Causes include a deleted atom/bond/anchor, a focus
    /// kind excluded by the mode, or a singleton molecule while singleton
    /// molecule targets are disabled.
    RestartedFromUnavailableFocus,
    /// A valid current target advanced to the next target without wrapping.
    Advanced,
    /// A valid current target crossed a catalog boundary.  A one-target catalog
    /// wraps to itself in either direction, so this kind does not imply that
    /// focus changed.
    Wrapped,
}

/// Before/after record for one deterministic cycling operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CycleTransition {
    /// Focus before cycling.
    pub previous: Focus,
    /// Focus after cycling.  For [`CycleTransitionKind::NoTargets`] this is
    /// exactly the previous focus.
    pub current: Focus,
    /// Classification of the operation.
    pub kind: CycleTransitionKind,
    /// Direction requested by the caller.
    pub direction: CycleDirection,
    /// Mode used to construct the catalog.
    pub mode: CyclingMode,
    /// Total number of cyclable targets.
    pub target_count: usize,
    /// Zero-based catalog index of the resolved previous target, if any.
    pub previous_index: Option<usize>,
    /// Zero-based catalog index of the new target, if any.
    pub current_index: Option<usize>,
}

impl CycleTransition {
    /// Whether the focus representation changed.
    pub fn changed(&self) -> bool {
        self.previous != self.current
    }

    /// Whether the operation crossed a catalog boundary.
    pub const fn wrapped(&self) -> bool {
        matches!(self.kind, CycleTransitionKind::Wrapped)
    }
}

/// Immutable ordered inventory of cyclable objects for one graph snapshot.
///
/// Build a new catalog whenever the graph or desired mode changes.  The catalog
/// owns molecule membership snapshots and therefore can resolve focus without
/// re-reading mutable scene state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CycleCatalog {
    mode: CyclingMode,
    targets: Vec<CycleTarget>,
}

impl CycleCatalog {
    /// Builds a deterministic target catalog for `graph` and `mode`.
    pub fn new(graph: &GraphSnapshot, mode: CyclingMode) -> Self {
        let filter = mode.filter();
        let mut targets = Vec::new();

        if filter.include_atoms {
            targets.extend(graph.atoms().map(CycleTarget::Atom));
        }
        if filter.include_bonds {
            targets.extend(graph.bonds().map(|(bond, _)| CycleTarget::Bond(bond)));
        }
        if filter.include_molecules {
            targets.extend(
                molecule_components(graph)
                    .into_iter()
                    .filter(|component| {
                        !component.is_singleton() || filter.include_singleton_molecules
                    })
                    .map(CycleTarget::Molecule),
            );
        }

        Self { mode, targets }
    }

    /// Mode used to construct this catalog.
    pub const fn mode(&self) -> CyclingMode {
        self.mode
    }

    /// Number of cyclable targets.
    pub fn len(&self) -> usize {
        self.targets.len()
    }

    /// Whether the catalog has no cyclable targets.
    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    /// Ordered targets.  See the module documentation for ordering semantics.
    pub fn targets(&self) -> &[CycleTarget] {
        &self.targets
    }

    /// Finds the zero-based index of a target identity key.
    pub fn index_of_key(&self, key: CycleTargetKey) -> Option<usize> {
        self.targets.iter().position(|target| target.key() == key)
    }

    /// Resolves current focus to a zero-based index in this catalog.
    ///
    /// Atom and bond focus match exact IDs.  Molecule focus matches the catalog
    /// component containing its anchor; the focus membership snapshot is not
    /// compared because it may predate connectivity edits.  A molecule anchor
    /// in a singleton component resolves only when singleton molecule targets
    /// were included in this catalog.
    pub fn resolve_focus(&self, focus: &Focus) -> Option<usize> {
        match focus {
            Focus::Empty => None,
            Focus::Atom(atom) => self.index_of_key(CycleTargetKey::Atom(*atom)),
            Focus::Bond(bond) => self.index_of_key(CycleTargetKey::Bond(*bond)),
            Focus::Molecule { anchor, .. } => self.targets.iter().position(|target| match target {
                CycleTarget::Molecule(component) => component.members().contains(anchor),
                CycleTarget::Atom(_) | CycleTarget::Bond(_) => false,
            }),
        }
    }

    /// Computes one forward or reverse cycling step without mutating any
    /// external selection model.
    ///
    /// Integration can apply `transition.current` to its selection model when
    /// it chooses to consume the result.  See the module documentation for the
    /// exact empty, stale-focus, reverse, and wrapping rules.
    pub fn cycle(&self, current_focus: &Focus, direction: CycleDirection) -> CycleTransition {
        let previous = current_focus.clone();
        if self.targets.is_empty() {
            return CycleTransition {
                current: previous.clone(),
                previous,
                kind: CycleTransitionKind::NoTargets,
                direction,
                mode: self.mode,
                target_count: 0,
                previous_index: None,
                current_index: None,
            };
        }

        let len = self.targets.len();
        let previous_index = self.resolve_focus(current_focus);
        let (current_index, kind) = match previous_index {
            Some(index) => {
                let next = match direction {
                    CycleDirection::Forward => (index + 1) % len,
                    CycleDirection::Reverse => (index + len - 1) % len,
                };
                let wrapped = match direction {
                    CycleDirection::Forward => next == 0,
                    CycleDirection::Reverse => next == len - 1,
                };
                let kind = if wrapped {
                    CycleTransitionKind::Wrapped
                } else {
                    CycleTransitionKind::Advanced
                };
                (next, kind)
            }
            None => {
                let boundary = match direction {
                    CycleDirection::Forward => 0,
                    CycleDirection::Reverse => len - 1,
                };
                let kind = if current_focus.is_empty() {
                    CycleTransitionKind::StartedFromEmpty
                } else {
                    CycleTransitionKind::RestartedFromUnavailableFocus
                };
                (boundary, kind)
            }
        };

        let current = self.targets[current_index].to_focus();
        CycleTransition {
            previous,
            current,
            kind,
            direction,
            mode: self.mode,
            target_count: len,
            previous_index,
            current_index: Some(current_index),
        }
    }
}

/// Convenience helper that builds a catalog for `graph` and computes one step.
///
/// This is the normal integration entry point when cycling is handled as a
/// discrete keypress rather than a persistent interaction resource.
pub fn cycle_focus(
    graph: &GraphSnapshot,
    current_focus: &Focus,
    mode: CyclingMode,
    direction: CycleDirection,
) -> CycleTransition {
    CycleCatalog::new(graph, mode).cycle(current_focus, direction)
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

    fn graph(atoms: &[u64], bonds: &[(u64, u64, u64)]) -> GraphSnapshot {
        let atoms: Vec<_> = atoms.iter().copied().map(AtomId::new).collect();
        let bonds: Vec<_> = bonds
            .iter()
            .map(|&(bond, a, b)| (BondId::new(bond), AtomId::new(a), AtomId::new(b)))
            .collect();
        GraphSnapshot::new(&atoms, &bonds).expect("test graph should be valid")
    }

    fn members(raw: &[u64]) -> BTreeSet<AtomId> {
        raw.iter().copied().map(AtomId::new).collect()
    }

    fn molecule_focus(anchor: u64, raw_members: &[u64]) -> Focus {
        Focus::Molecule {
            anchor: atom(anchor),
            members: members(raw_members),
        }
    }

    fn target_keys(catalog: &CycleCatalog) -> Vec<CycleTargetKey> {
        catalog.targets().iter().map(CycleTarget::key).collect()
    }

    #[test]
    fn concrete_catalog_orders_atoms_then_bonds_using_stable_ids() {
        // Deliberately unsorted inputs exercise the stable ordering owned by
        // GraphSnapshot rather than insertion order.
        let graph = graph(&[3, 1, 2], &[(20, 2, 3), (10, 1, 2)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjects);

        assert_eq!(
            target_keys(&catalog),
            vec![
                CycleTargetKey::Atom(atom(1)),
                CycleTargetKey::Atom(atom(2)),
                CycleTargetKey::Atom(atom(3)),
                CycleTargetKey::Bond(bond(10)),
                CycleTargetKey::Bond(bond(20)),
            ]
        );
        assert_eq!(catalog.len(), 5);
    }

    #[test]
    fn concrete_mode_excludes_molecule_components_by_default() {
        let graph = graph(&[1, 2, 3], &[(10, 1, 2)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::default());

        assert!(
            catalog
                .targets()
                .iter()
                .all(|target| { matches!(target, CycleTarget::Atom(_) | CycleTarget::Bond(_)) })
        );
        assert_eq!(catalog.len(), 4);
    }

    #[test]
    fn molecule_components_use_lowest_member_as_canonical_anchor_and_sorted_order() {
        let graph = graph(&[1, 2, 3, 4, 5, 6], &[(50, 5, 6), (10, 2, 3), (11, 3, 4)]);

        let components = molecule_components(&graph);

        assert_eq!(components.len(), 3);
        assert_eq!(components[0].anchor(), atom(1));
        assert_eq!(components[0].members(), &members(&[1]));
        assert_eq!(components[1].anchor(), atom(2));
        assert_eq!(components[1].members(), &members(&[2, 3, 4]));
        assert_eq!(components[2].anchor(), atom(5));
        assert_eq!(components[2].members(), &members(&[5, 6]));
    }

    #[test]
    fn molecule_inclusive_mode_appends_multi_member_components_after_concrete_objects() {
        let graph = graph(&[1, 2, 3, 4], &[(20, 3, 4), (10, 1, 2)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjectsAndMolecules);

        assert_eq!(
            target_keys(&catalog),
            vec![
                CycleTargetKey::Atom(atom(1)),
                CycleTargetKey::Atom(atom(2)),
                CycleTargetKey::Atom(atom(3)),
                CycleTargetKey::Atom(atom(4)),
                CycleTargetKey::Bond(bond(10)),
                CycleTargetKey::Bond(bond(20)),
                CycleTargetKey::Molecule(atom(1)),
                CycleTargetKey::Molecule(atom(3)),
            ]
        );
    }

    #[test]
    fn default_molecule_modes_do_not_duplicate_isolated_atoms_as_singleton_molecules() {
        let graph = graph(&[1, 2, 3], &[(10, 1, 2)]);

        let inclusive = CycleCatalog::new(&graph, CyclingMode::ConcreteObjectsAndMolecules);
        assert!(!target_keys(&inclusive).contains(&CycleTargetKey::Molecule(atom(3))));
        assert!(target_keys(&inclusive).contains(&CycleTargetKey::Molecule(atom(1))));

        let molecules = CycleCatalog::new(&graph, CyclingMode::Molecules);
        assert_eq!(
            target_keys(&molecules),
            vec![CycleTargetKey::Molecule(atom(1))]
        );
    }

    #[test]
    fn custom_filter_can_explicitly_include_singleton_molecules() {
        let graph = graph(&[1, 2, 3], &[(10, 1, 2)]);
        let catalog = CycleCatalog::new(
            &graph,
            CyclingMode::Custom(CycleFilter {
                include_atoms: true,
                include_bonds: false,
                include_molecules: true,
                include_singleton_molecules: true,
            }),
        );

        let keys = target_keys(&catalog);
        assert!(keys.contains(&CycleTargetKey::Atom(atom(3))));
        assert!(keys.contains(&CycleTargetKey::Molecule(atom(3))));
        assert!(keys.contains(&CycleTargetKey::Molecule(atom(1))));
    }

    #[test]
    fn custom_filter_can_include_singleton_molecules_without_atom_duplication() {
        let graph = graph(&[1, 2, 3], &[(10, 1, 2)]);
        let catalog = CycleCatalog::new(
            &graph,
            CyclingMode::Custom(CycleFilter {
                include_atoms: false,
                include_bonds: false,
                include_molecules: true,
                include_singleton_molecules: true,
            }),
        );

        assert_eq!(
            target_keys(&catalog),
            vec![
                CycleTargetKey::Molecule(atom(1)),
                CycleTargetKey::Molecule(atom(3)),
            ]
        );
    }

    #[test]
    fn forward_from_empty_starts_at_first_target_and_reverse_at_last() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjects);

        let forward = catalog.cycle(&Focus::Empty, CycleDirection::Forward);
        assert_eq!(forward.kind, CycleTransitionKind::StartedFromEmpty);
        assert_eq!(forward.current, Focus::Atom(atom(1)));
        assert_eq!(forward.current_index, Some(0));

        let reverse = catalog.cycle(&Focus::Empty, CycleDirection::Reverse);
        assert_eq!(reverse.kind, CycleTransitionKind::StartedFromEmpty);
        assert_eq!(reverse.current, Focus::Bond(bond(10)));
        assert_eq!(reverse.current_index, Some(2));
    }

    #[test]
    fn forward_and_reverse_advance_within_type_grouped_order() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjects);

        let forward = catalog.cycle(&Focus::Atom(atom(1)), CycleDirection::Forward);
        assert_eq!(forward.kind, CycleTransitionKind::Advanced);
        assert_eq!(forward.previous_index, Some(0));
        assert_eq!(forward.current_index, Some(1));
        assert_eq!(forward.current, Focus::Atom(atom(2)));

        let reverse = catalog.cycle(&Focus::Atom(atom(2)), CycleDirection::Reverse);
        assert_eq!(reverse.kind, CycleTransitionKind::Advanced);
        assert_eq!(reverse.current, Focus::Atom(atom(1)));

        let into_bond = catalog.cycle(&Focus::Atom(atom(2)), CycleDirection::Forward);
        assert_eq!(into_bond.current, Focus::Bond(bond(10)));
    }

    #[test]
    fn forward_and_reverse_wrap_at_catalog_boundaries() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjects);

        let forward = catalog.cycle(&Focus::Bond(bond(10)), CycleDirection::Forward);
        assert_eq!(forward.kind, CycleTransitionKind::Wrapped);
        assert!(forward.wrapped());
        assert_eq!(forward.current, Focus::Atom(atom(1)));
        assert_eq!(forward.current_index, Some(0));

        let reverse = catalog.cycle(&Focus::Atom(atom(1)), CycleDirection::Reverse);
        assert_eq!(reverse.kind, CycleTransitionKind::Wrapped);
        assert_eq!(reverse.current, Focus::Bond(bond(10)));
        assert_eq!(reverse.current_index, Some(2));
    }

    #[test]
    fn one_target_catalog_wraps_to_itself_without_changing_focus() {
        let graph = graph(&[7], &[]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjects);

        let transition = catalog.cycle(&Focus::Atom(atom(7)), CycleDirection::Forward);

        assert_eq!(transition.kind, CycleTransitionKind::Wrapped);
        assert!(!transition.changed());
        assert_eq!(transition.current, Focus::Atom(atom(7)));
        assert_eq!(transition.previous_index, Some(0));
        assert_eq!(transition.current_index, Some(0));
    }

    #[test]
    fn empty_graph_has_no_targets_and_preserves_even_stale_focus() {
        let graph = graph(&[], &[]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjectsAndMolecules);
        let stale = Focus::Atom(atom(99));

        let transition = catalog.cycle(&stale, CycleDirection::Forward);

        assert_eq!(transition.kind, CycleTransitionKind::NoTargets);
        assert_eq!(transition.current, stale);
        assert!(!transition.changed());
        assert_eq!(transition.target_count, 0);
        assert_eq!(transition.current_index, None);
    }

    #[test]
    fn atoms_without_bonds_are_still_cyclable_in_concrete_mode() {
        let graph = graph(&[2, 1], &[]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjects);

        assert_eq!(
            target_keys(&catalog),
            vec![CycleTargetKey::Atom(atom(1)), CycleTargetKey::Atom(atom(2))]
        );
        let transition = catalog.cycle(&Focus::Atom(atom(1)), CycleDirection::Forward);
        assert_eq!(transition.current, Focus::Atom(atom(2)));
    }

    #[test]
    fn molecule_mode_is_empty_when_graph_has_no_multi_member_components() {
        let graph = graph(&[1, 2, 3], &[]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::Molecules);

        assert!(catalog.is_empty());
        let transition = catalog.cycle(&Focus::Empty, CycleDirection::Forward);
        assert_eq!(transition.kind, CycleTransitionKind::NoTargets);
    }

    #[test]
    fn molecule_mode_cycles_components_by_canonical_anchor() {
        let graph = graph(&[1, 2, 3, 4, 5], &[(30, 4, 5), (10, 1, 2), (20, 2, 3)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::Molecules);

        let first = catalog.cycle(&Focus::Empty, CycleDirection::Forward);
        assert_eq!(first.current, molecule_focus(1, &[1, 2, 3]));

        let second = catalog.cycle(&first.current, CycleDirection::Forward);
        assert_eq!(second.current, molecule_focus(4, &[4, 5]));

        let wrapped = catalog.cycle(&second.current, CycleDirection::Forward);
        assert_eq!(wrapped.kind, CycleTransitionKind::Wrapped);
        assert_eq!(wrapped.current, molecule_focus(1, &[1, 2, 3]));
    }

    #[test]
    fn molecule_focus_with_noncanonical_click_anchor_resolves_to_canonical_target() {
        let graph = graph(&[1, 2, 3], &[(10, 1, 2), (11, 2, 3)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::Molecules);
        let clicked_focus = molecule_focus(3, &[1, 2, 3]);

        let index = catalog.resolve_focus(&clicked_focus);
        assert_eq!(index, Some(0));

        let transition = catalog.cycle(&clicked_focus, CycleDirection::Forward);
        assert_eq!(transition.kind, CycleTransitionKind::Wrapped);
        // Cycling output canonicalizes the anchor because keyboard selection
        // has no atom through which the molecule was clicked.
        assert_eq!(transition.current, molecule_focus(1, &[1, 2, 3]));
    }

    #[test]
    fn molecule_resolution_uses_anchor_not_stale_membership_snapshot() {
        let graph = graph(&[1, 2, 3, 4], &[(10, 1, 2), (11, 2, 3), (12, 3, 4)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::Molecules);
        // The stored members predate a merge, but the anchor still identifies
        // the current connected component, matching selection reconciliation.
        let stale_membership = molecule_focus(2, &[1, 2]);

        assert_eq!(catalog.resolve_focus(&stale_membership), Some(0));
        let transition = catalog.cycle(&stale_membership, CycleDirection::Forward);
        assert_eq!(transition.current, molecule_focus(1, &[1, 2, 3, 4]));
    }

    #[test]
    fn singleton_molecule_focus_is_unavailable_when_singletons_are_excluded() {
        let graph = graph(&[1], &[]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjectsAndMolecules);
        let focus = molecule_focus(1, &[1]);

        let transition = catalog.cycle(&focus, CycleDirection::Forward);

        assert_eq!(
            transition.kind,
            CycleTransitionKind::RestartedFromUnavailableFocus
        );
        assert_eq!(transition.current, Focus::Atom(atom(1)));
    }

    #[test]
    fn singleton_molecule_focus_resolves_when_explicitly_included() {
        let graph = graph(&[1], &[]);
        let catalog = CycleCatalog::new(
            &graph,
            CyclingMode::Custom(CycleFilter {
                include_atoms: false,
                include_bonds: false,
                include_molecules: true,
                include_singleton_molecules: true,
            }),
        );
        let focus = molecule_focus(1, &[1]);

        assert_eq!(catalog.resolve_focus(&focus), Some(0));
        let transition = catalog.cycle(&focus, CycleDirection::Reverse);
        assert_eq!(transition.kind, CycleTransitionKind::Wrapped);
        assert_eq!(transition.current, focus);
    }

    #[test]
    fn missing_atom_bond_or_molecule_anchor_restarts_at_direction_boundary() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let catalog = CycleCatalog::new(&graph, CyclingMode::ConcreteObjects);

        for stale in [
            Focus::Atom(atom(99)),
            Focus::Bond(bond(99)),
            molecule_focus(99, &[99]),
        ] {
            let forward = catalog.cycle(&stale, CycleDirection::Forward);
            assert_eq!(
                forward.kind,
                CycleTransitionKind::RestartedFromUnavailableFocus
            );
            assert_eq!(forward.current, Focus::Atom(atom(1)));

            let reverse = catalog.cycle(&stale, CycleDirection::Reverse);
            assert_eq!(
                reverse.kind,
                CycleTransitionKind::RestartedFromUnavailableFocus
            );
            assert_eq!(reverse.current, Focus::Bond(bond(10)));
        }
    }

    #[test]
    fn valid_focus_excluded_by_mode_is_unavailable_for_that_catalog() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let molecules = CycleCatalog::new(&graph, CyclingMode::Molecules);

        let transition = molecules.cycle(&Focus::Atom(atom(1)), CycleDirection::Forward);

        assert_eq!(
            transition.kind,
            CycleTransitionKind::RestartedFromUnavailableFocus
        );
        assert_eq!(transition.current, molecule_focus(1, &[1, 2]));
    }

    #[test]
    fn transition_reports_mode_direction_target_count_and_indices() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let mode = CyclingMode::ConcreteObjects;
        let catalog = CycleCatalog::new(&graph, mode);

        let transition = catalog.cycle(&Focus::Atom(atom(2)), CycleDirection::Reverse);

        assert_eq!(transition.mode, mode);
        assert_eq!(transition.direction, CycleDirection::Reverse);
        assert_eq!(transition.target_count, 3);
        assert_eq!(transition.previous_index, Some(1));
        assert_eq!(transition.current_index, Some(0));
    }

    #[test]
    fn catalog_construction_is_deterministic_for_equivalent_input_order() {
        let first = graph(&[3, 1, 2, 4], &[(20, 3, 4), (10, 1, 2)]);
        let second = graph(&[4, 2, 3, 1], &[(10, 2, 1), (20, 4, 3)]);

        assert_eq!(
            CycleCatalog::new(&first, CyclingMode::ConcreteObjectsAndMolecules),
            CycleCatalog::new(&second, CyclingMode::ConcreteObjectsAndMolecules)
        );
    }

    #[test]
    fn cycle_focus_convenience_matches_catalog_cycle() {
        let graph = graph(&[1, 2], &[(10, 1, 2)]);
        let focus = Focus::Atom(atom(1));
        let mode = CyclingMode::ConcreteObjects;

        assert_eq!(
            cycle_focus(&graph, &focus, mode, CycleDirection::Forward),
            CycleCatalog::new(&graph, mode).cycle(&focus, CycleDirection::Forward)
        );
    }

    #[test]
    fn cycle_direction_opposite_is_exact() {
        assert_eq!(CycleDirection::Forward.opposite(), CycleDirection::Reverse);
        assert_eq!(CycleDirection::Reverse.opposite(), CycleDirection::Forward);
    }

    #[test]
    fn molecule_component_rejects_empty_membership() {
        assert_eq!(MoleculeComponent::new(BTreeSet::new()), None);
    }
}
