//! Backend-independent picking-hit resolution.
//!
//! Hit generation is intentionally outside this module: render or physics
//! integration projects a pointer ray, gathers intersections with stable atom
//! and bond IDs, and converts them into [`PickHit`] values.  This module only
//! defines deterministic ordering and eligibility rules.
//!
//! UI hits are never returned as world picks.  Visible world hits form the
//! first priority tier and the nearest one wins.  A hidden-bond hit target is
//! a fallback tier: it is selectable only when no visible world hit is present
//! along the same pointer ray.  This preserves the requirement that overlapping
//! hits resolve to the nearest *visible* object while still allowing hidden
//! bond targets to remain usable in otherwise empty parts of the ray.
//! [`HitVisibility::Occluded`] hits are diagnostic and never participate.

use core::cmp::Ordering;

use super::ids::{AtomId, BondId};

/// Entity represented by a picking intersection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HitTarget {
    /// Atom hit target.  Atoms sort before bonds for deterministic exact ties.
    Atom(AtomId),
    /// Bond hit target.  Bonds sort before UI for deterministic exact ties.
    Bond(BondId),
    /// UI hit target.  UI hits are useful for capture decisions but are never
    /// eligible as world picks.
    Ui,
}

/// Eligibility/visibility representation attached to a generated hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HitVisibility {
    /// The hit belongs to a visible world object or visible UI target.
    Visible,
    /// The hit target represents a bond whose rendered geometry is hidden.
    ///
    /// This representation is valid only for [`HitTarget::Bond`].  It remains
    /// pickable only when there is no visible world hit along the ray.
    HiddenBond,
    /// The hit is known to be occluded or otherwise not user-visible.
    ///
    /// Occluded hits never participate in resolution.  Backends may omit them
    /// instead; this variant makes the exclusion explicit and testable.
    Occluded,
}

/// One backend-generated intersection along a pointer ray.
///
/// `distance` is measured in world units from the ray origin and must be
/// finite and non-negative to be eligible.  The struct deliberately uses only
/// plain Copy data and interaction IDs so tests do not need Bevy picking,
/// meshes, windows, or a renderer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickHit {
    /// Entity represented by the hit.
    pub target: HitTarget,
    /// Non-negative distance along the pointer ray.
    pub distance: f32,
    /// Visibility/eligibility representation.
    pub visibility: HitVisibility,
}

impl PickHit {
    /// Creates a visible hit for any target.
    pub const fn visible(target: HitTarget, distance: f32) -> Self {
        Self {
            target,
            distance,
            visibility: HitVisibility::Visible,
        }
    }

    /// Creates a hidden hit target for a bond whose geometry is not drawn.
    pub const fn hidden_bond(bond: BondId, distance: f32) -> Self {
        Self {
            target: HitTarget::Bond(bond),
            distance,
            visibility: HitVisibility::HiddenBond,
        }
    }

    /// Creates an explicitly occluded diagnostic hit.
    pub const fn occluded(target: HitTarget, distance: f32) -> Self {
        Self {
            target,
            distance,
            visibility: HitVisibility::Occluded,
        }
    }

    /// Whether distance data is finite and non-negative.
    pub fn has_valid_distance(&self) -> bool {
        self.distance.is_finite() && self.distance >= 0.0
    }

    fn is_visible_world_hit(&self) -> bool {
        self.has_valid_distance()
            && self.visibility == HitVisibility::Visible
            && !matches!(self.target, HitTarget::Ui)
    }

    fn is_hidden_bond_hit(&self) -> bool {
        self.has_valid_distance()
            && self.visibility == HitVisibility::HiddenBond
            && matches!(self.target, HitTarget::Bond(_))
    }
}

/// Copyable result of deterministic hit resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedHit {
    /// Resolved entity.
    pub target: HitTarget,
    /// Distance along the pointer ray.
    pub distance: f32,
    /// Visibility representation that participated in resolution.
    pub visibility: HitVisibility,
}

impl ResolvedHit {
    /// Whether the result is a fallback hidden-bond target.
    pub fn is_hidden_bond_fallback(&self) -> bool {
        self.visibility == HitVisibility::HiddenBond
    }
}

impl From<PickHit> for ResolvedHit {
    fn from(hit: PickHit) -> Self {
        Self {
            target: hit.target,
            distance: hit.distance,
            visibility: hit.visibility,
        }
    }
}

/// Resolves the pick according to the interaction ordering rules.
///
/// Returns the nearest visible non-UI hit when one exists.  If no visible
/// non-UI hit exists, returns the nearest valid hidden-bond target.  Occluded,
/// UI, negative-distance, and non-finite hits are ignored.
pub fn resolve_pick(hits: &[PickHit]) -> Option<ResolvedHit> {
    nearest_visible_hit(hits).or_else(|| nearest_hidden_bond_hit(hits))
}

/// Returns the nearest visible non-UI hit without considering hidden-bond
/// fallback targets.
pub fn nearest_visible_hit(hits: &[PickHit]) -> Option<ResolvedHit> {
    hits.iter()
        .copied()
        .filter(PickHit::is_visible_world_hit)
        .min_by(compare_hit_order)
        .map(ResolvedHit::from)
}

/// Returns the nearest valid hidden-bond hit, ignoring every other target.
pub fn nearest_hidden_bond_hit(hits: &[PickHit]) -> Option<ResolvedHit> {
    hits.iter()
        .copied()
        .filter(PickHit::is_hidden_bond_hit)
        .min_by(compare_hit_order)
        .map(ResolvedHit::from)
}

/// Returns all eligible world hits in deterministic resolution order.
///
/// All visible hits are ordered before all hidden-bond fallback hits.  Within
/// each tier hits sort by ascending distance.  Exact distance ties sort by
/// target variant (`Atom`, then `Bond`) and then raw stable ID.  This removes
/// dependence on backend hit enumeration order.
pub fn ordered_pickable_hits(hits: &[PickHit]) -> Vec<ResolvedHit> {
    let mut visible: Vec<_> = hits
        .iter()
        .copied()
        .filter(PickHit::is_visible_world_hit)
        .collect();
    visible.sort_by(compare_hit_order);

    let mut hidden_bonds: Vec<_> = hits
        .iter()
        .copied()
        .filter(PickHit::is_hidden_bond_hit)
        .collect();
    hidden_bonds.sort_by(compare_hit_order);

    visible
        .into_iter()
        .chain(hidden_bonds)
        .map(ResolvedHit::from)
        .collect()
}

/// Whether a valid UI hit is present in a raw hit set.
///
/// This helper is intentionally separate from world-hit resolution.  Input
/// integration can use it as one input to an [`crate::interaction::input::InputGate`]
/// while still guaranteeing that UI hits are excluded from object picking.
pub fn contains_ui_hit(hits: &[PickHit]) -> bool {
    hits.iter().any(|hit| {
        hit.has_valid_distance()
            && matches!(hit.target, HitTarget::Ui)
            && hit.visibility != HitVisibility::Occluded
    })
}

fn compare_hit_order(left: &PickHit, right: &PickHit) -> Ordering {
    left.distance
        .total_cmp(&right.distance)
        .then_with(|| left.target.cmp(&right.target))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(raw: u64) -> HitTarget {
        HitTarget::Atom(AtomId::new(raw))
    }

    fn bond(raw: u64) -> HitTarget {
        HitTarget::Bond(BondId::new(raw))
    }

    #[test]
    fn nearest_visible_hit_wins_regardless_of_input_order() {
        let hits = [
            PickHit::visible(atom(1), 10.0),
            PickHit::visible(bond(2), 4.0),
            PickHit::visible(atom(3), 7.0),
        ];

        let resolved = resolve_pick(&hits).expect("a visible hit should resolve");

        assert_eq!(resolved.target, bond(2));
        assert_eq!(resolved.distance, 4.0);
    }

    #[test]
    fn atom_wins_when_it_is_nearer_than_a_bond() {
        let hits = [
            PickHit::visible(bond(1), 5.0),
            PickHit::visible(atom(1), 3.0),
        ];

        assert_eq!(resolve_pick(&hits).unwrap().target, atom(1));
    }

    #[test]
    fn exact_distance_tie_prefers_atom_over_bond_deterministically() {
        let hits = [
            PickHit::visible(bond(1), 4.0),
            PickHit::visible(atom(1), 4.0),
        ];

        assert_eq!(resolve_pick(&hits).unwrap().target, atom(1));
    }

    #[test]
    fn exact_distance_tie_between_same_target_type_uses_stable_id_order() {
        let hits = [
            PickHit::visible(atom(9), 4.0),
            PickHit::visible(atom(2), 4.0),
        ];

        assert_eq!(resolve_pick(&hits).unwrap().target, atom(2));
    }

    #[test]
    fn ui_hits_are_excluded_even_when_nearest() {
        let hits = [
            PickHit::visible(HitTarget::Ui, 0.1),
            PickHit::visible(atom(1), 8.0),
        ];

        let resolved = resolve_pick(&hits).unwrap();
        assert_eq!(resolved.target, atom(1));
        assert!(contains_ui_hit(&hits));
    }

    #[test]
    fn only_ui_hits_resolve_to_empty_world_pick() {
        let hits = [PickHit::visible(HitTarget::Ui, 0.0)];

        assert!(resolve_pick(&hits).is_none());
        assert!(contains_ui_hit(&hits));
    }

    #[test]
    fn explicitly_occluded_hits_never_participate() {
        let hits = [
            PickHit::occluded(atom(1), 0.5),
            PickHit::visible(bond(1), 10.0),
        ];

        assert_eq!(resolve_pick(&hits).unwrap().target, bond(1));
    }

    #[test]
    fn hidden_bond_is_fallback_when_no_visible_world_hit_exists() {
        let hits = [
            PickHit::hidden_bond(BondId::new(8), 2.0),
            PickHit::visible(HitTarget::Ui, 0.1),
            PickHit::occluded(atom(2), 1.0),
        ];

        let resolved = resolve_pick(&hits).expect("hidden bond fallback should resolve");
        assert_eq!(resolved.target, bond(8));
        assert!(resolved.is_hidden_bond_fallback());
    }

    #[test]
    fn any_visible_world_hit_beats_even_a_closer_hidden_bond() {
        let hits = [
            PickHit::hidden_bond(BondId::new(8), 0.5),
            PickHit::visible(atom(1), 20.0),
        ];

        let resolved = resolve_pick(&hits).unwrap();
        assert_eq!(resolved.target, atom(1));
        assert!(!resolved.is_hidden_bond_fallback());
    }

    #[test]
    fn nearest_hidden_bond_wins_inside_fallback_tier() {
        let hits = [
            PickHit::hidden_bond(BondId::new(1), 8.0),
            PickHit::hidden_bond(BondId::new(2), 3.0),
        ];

        assert_eq!(resolve_pick(&hits).unwrap().target, bond(2));
    }

    #[test]
    fn hidden_bond_visibility_on_non_bond_target_is_invalid_and_ignored() {
        let hits = [PickHit {
            target: atom(1),
            distance: 1.0,
            visibility: HitVisibility::HiddenBond,
        }];

        assert!(resolve_pick(&hits).is_none());
    }

    #[test]
    fn negative_nan_and_infinite_distances_are_ignored() {
        let hits = [
            PickHit::visible(atom(1), -0.1),
            PickHit::visible(atom(2), f32::NAN),
            PickHit::visible(atom(3), f32::INFINITY),
        ];

        assert!(resolve_pick(&hits).is_none());
    }

    #[test]
    fn zero_distance_is_valid_when_finite() {
        let hits = [PickHit::visible(atom(1), 0.0)];

        assert_eq!(resolve_pick(&hits).unwrap().distance, 0.0);
    }

    #[test]
    fn ordering_is_visible_hits_first_then_hidden_bonds() {
        let hits = [
            PickHit::hidden_bond(BondId::new(9), 0.1),
            PickHit::visible(atom(3), 8.0),
            PickHit::visible(atom(1), 2.0),
            PickHit::visible(bond(2), 5.0),
        ];

        let ordered = ordered_pickable_hits(&hits);
        let targets: Vec<_> = ordered.iter().map(|hit| hit.target).collect();

        assert_eq!(targets, vec![atom(1), bond(2), atom(3), bond(9)]);
        assert!(ordered[3].is_hidden_bond_fallback());
    }

    #[test]
    fn occluded_ui_hit_does_not_count_as_ui_capture_evidence() {
        let hits = [PickHit::occluded(HitTarget::Ui, 0.0)];

        assert!(!contains_ui_hit(&hits));
    }
}
