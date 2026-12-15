//! Context-menu model and egui popup adapter.
//!
//! The menu is target-driven rather than chemistry-driving. Hit resolution in
//! the interaction/viewport layer supplies a [`ContextMenuTarget`]; this module
//! turns that target plus the current [`Focus`] and authoritative/derived scene
//! state into explicit enabled or disabled rows. Empty space deliberately has
//! no object actions.
//!
//! Manual bond formation/cleavage is represented as a **user-imposed
//! approximate intervention**, never as a predicted reaction. Because this
//! crate currently has no validated electronic-structure backend, those rows
//! are disabled and carry the domain's explicit reason. The menu does not move
//! nuclei, allocate electrons, pause the simulation, or execute undo/redo; it
//! emits [`ContextMenuAction`] values for application integration.

use crate::i18n::{tr, tr_args};
use std::collections::BTreeSet;

use bevy_egui::egui::{self, Align, Color32, Layout, PopupKind, Pos2};

use crate::data::element_by_number;
use crate::domain::{
    AtomId, BondAnalysisMode, BondId, CalculationGeneration, ChemicalScene, ConnectivityStatus,
    InterventionAvailability, InterventionDisabledReason, ManualBondIntervention,
};
use crate::interaction::{AtomId as InteractionAtomId, BondId as InteractionBondId, Focus};
use crate::presentation::ui_common::{bond_analysis_mode_name, connectivity_status_text};

/// Required plain-language boundary for all manual interventions.
pub fn manual_intervention_not_a_prediction() -> String {
    tr("menu-manual-intervention-not-a-prediction")
}

/// Required whole-connection meaning of cleavage actions.
pub fn whole_connection_cleavage_explanation() -> String {
    tr("menu-whole-connection-cleavage-explanation")
}

/// Object represented by the right-click hit target.
///
/// Integration constructs this from the resolved hit and any hit-to-focus
/// interpretation it owns. The menu never guesses a molecule or bond target
/// from screen proximity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextMenuTarget {
    /// Empty viewport space.
    EmptySpace,
    /// One atom hit target.
    Atom(InteractionAtomId),
    /// One derived-bond hit target.
    Bond(InteractionBondId),
    /// One molecule/connected-component target.
    Molecule {
        /// Atom through which the component is anchored.
        anchor: InteractionAtomId,
        /// Current member snapshot supplied by integration.
        members: BTreeSet<InteractionAtomId>,
    },
}

impl ContextMenuTarget {
    fn object_kind(&self) -> String {
        match self {
            Self::EmptySpace => tr("presentation-empty-space"),
            Self::Atom(_) => tr("presentation-atom"),
            Self::Bond(_) => tr("presentation-derived-bond"),
            Self::Molecule { .. } => tr("presentation-molecule-component"),
        }
    }
}

/// Whether current focus exactly corresponds to the right-click target.
pub fn target_matches_focus(target: &ContextMenuTarget, focus: &Focus) -> bool {
    match (target, focus) {
        (ContextMenuTarget::EmptySpace, Focus::Empty) => true,
        (ContextMenuTarget::Atom(target), Focus::Atom(focused)) => target == focused,
        (ContextMenuTarget::Bond(target), Focus::Bond(focused)) => target == focused,
        (
            ContextMenuTarget::Molecule {
                anchor: target_anchor,
                members: target_members,
            },
            Focus::Molecule {
                anchor: focus_anchor,
                members: focus_members,
            },
        ) => target_anchor == focus_anchor && target_members == focus_members,
        _ => false,
    }
}

/// Stable semantic IDs for menu rows. These IDs are intentionally independent
/// of visual ordering so tests and integration do not need to parse labels.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContextMenuItemId {
    /// Focus or clear focus for the target.
    FocusTarget,
    /// Undo latest supported edit.
    Undo,
    /// Redo latest undone edit.
    Redo,
    /// Manual bond formation.
    FormBond,
    /// Homolytic whole-connection cleavage.
    CleaveHomolytic,
    /// Heterolytic whole-connection cleavage to one recipient endpoint.
    CleaveHeterolytic {
        /// Interaction ID of the endpoint identified as recipient.
        recipient: InteractionAtomId,
    },
    /// Explanatory empty-space row.
    EmptySpaceHasNoObjectActions,
    /// Explanatory molecule-target row.
    MoleculeHasNoDirectBondIntervention,
}

/// Action the application shell may perform after a menu click.
#[derive(Clone, Debug, PartialEq)]
pub enum ContextMenuAction {
    /// Replace viewport focus with the menu target (or clear it for empty space).
    FocusTarget(ContextMenuTarget),
    /// Undo the latest supported edit. Undo applies a new inverse edit; it does
    /// not rewind simulation time.
    Undo,
    /// Redo the latest undone edit. Redo does not rewind simulation time.
    Redo,
    /// Request a manual intervention. This variant is included for forward
    /// integration completeness, but no current menu row enables it because the
    /// domain disables execution without a real backend.
    ManualIntervention(ManualBondIntervention),
}

/// Menu row grouping.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ContextMenuSection {
    /// Focus synchronization rows.
    Focus,
    /// Object-specific manual intervention rows.
    Interventions,
    /// Undo/redo rows.
    History,
    /// Non-action explanatory rows.
    Notes,
}

/// Whether a row is a clickable action or purely explanatory text.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ContextMenuItemRole {
    /// A button-like row. It may still be disabled.
    Action,
    /// Plain explanatory text, not an action.
    Explanation,
}

/// One target-aware context-menu row.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextMenuItem {
    /// Stable semantic row ID.
    pub id: ContextMenuItemId,
    /// Row grouping.
    pub section: ContextMenuSection,
    /// Button or explanation role.
    pub role: ContextMenuItemRole,
    /// User-visible label.
    pub label: String,
    /// Whether the row can be activated.
    pub enabled: bool,
    /// Explicit reason/effect text. This is rendered visibly for disabled rows
    /// rather than being hidden only in a tooltip.
    pub explanation: String,
    /// Enabled activation, if any.
    pub activation: Option<ContextMenuAction>,
    /// Manual intervention represented by a disabled row, when well-formed
    /// enough to construct. This is diagnostic/test metadata; it is not executable.
    pub represented_intervention: Option<ManualBondIntervention>,
}

impl ContextMenuItem {
    fn action(
        id: ContextMenuItemId,
        section: ContextMenuSection,
        label: impl Into<String>,
        enabled: bool,
        explanation: impl Into<String>,
        activation: Option<ContextMenuAction>,
    ) -> Self {
        Self {
            id,
            section,
            role: ContextMenuItemRole::Action,
            label: label.into(),
            enabled,
            explanation: explanation.into(),
            activation,
            represented_intervention: None,
        }
    }

    fn explanation(
        id: ContextMenuItemId,
        section: ContextMenuSection,
        label: impl Into<String>,
        explanation: impl Into<String>,
    ) -> Self {
        Self {
            id,
            section,
            role: ContextMenuItemRole::Explanation,
            label: label.into(),
            enabled: false,
            explanation: explanation.into(),
            activation: None,
            represented_intervention: None,
        }
    }

    fn intervention(
        id: ContextMenuItemId,
        label: impl Into<String>,
        explanation: impl Into<String>,
        intervention: Option<ManualBondIntervention>,
    ) -> Self {
        Self {
            id,
            section: ContextMenuSection::Interventions,
            role: ContextMenuItemRole::Action,
            label: label.into(),
            enabled: false,
            explanation: explanation.into(),
            activation: None,
            represented_intervention: intervention,
        }
    }
}

/// UI-independent context-menu content.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextMenuModel {
    /// Right-click target.
    pub target: ContextMenuTarget,
    /// Menu title.
    pub title: String,
    /// Authority/approximation subtitle.
    pub subtitle: String,
    /// Whether focus and target are exactly the same object.
    pub target_matches_focus: bool,
    /// Warnings shown before rows.
    pub warnings: Vec<String>,
    /// Rows in display order.
    pub items: Vec<ContextMenuItem>,
}

fn to_domain_atom_id(id: InteractionAtomId) -> Option<AtomId> {
    AtomId::new(id.raw()).ok()
}

fn to_domain_bond_id(id: InteractionBondId) -> Option<BondId> {
    BondId::new(id.raw()).ok()
}

fn atom_label(scene: &ChemicalScene, atom_id: AtomId) -> String {
    let Some(atom) = scene.atom(atom_id) else {
        return tr_args(
            "menu-atom-label-missing",
            &crate::i18n_args!("atom-id" => atom_id.to_string()),
        );
    };
    let z = atom.species().z();
    if let Ok(z_u8) = u8::try_from(z)
        && let Some(element) = element_by_number(z_u8)
    {
        tr_args(
            "menu-atom-label-with-element",
            &crate::i18n_args!(
                "atom-id" => atom_id.to_string(),
                "symbol" => element.symbol,
                "name" => element.name,
            ),
        )
    } else {
        tr_args(
            "menu-atom-label-element-unavailable",
            &crate::i18n_args!("atom-id" => atom_id.to_string()),
        )
    }
}

/// User-presentable text for an intervention disabled reason.
pub fn intervention_disabled_reason_text(reason: &InterventionDisabledReason) -> String {
    match reason {
        InterventionDisabledReason::NoElectronicStructureBackend => tr(
            "presentation-no-electronic-structure-backend-is-configured-so-electron-allocation-and",
        ),
        InterventionDisabledReason::AtomNotFound(atom) => tr_args(
            "menu-reason-referenced-atom-missing",
            &crate::i18n_args!("atom" => atom.to_string()),
        ),
        InterventionDisabledReason::BondNotFound(bond) => tr_args(
            "menu-reason-referenced-bond-missing",
            &crate::i18n_args!("bond" => bond.to_string()),
        ),
        InterventionDisabledReason::RecipientNotEndpoint { bond, recipient } => tr_args(
            "menu-reason-recipient-not-endpoint",
            &crate::i18n_args!(
                "recipient" => recipient.to_string(),
                "bond" => bond.to_string(),
            ),
        ),
        InterventionDisabledReason::IndistinctEndpoints => {
            tr("presentation-the-endpoints-are-identical-and-cannot-define-a-connection")
        }
        InterventionDisabledReason::MissingCovalentRadius {
            atom_id,
            atomic_number,
        } => tr_args(
            "menu-reason-missing-covalent-radius",
            &crate::i18n_args!(
                "atom-id" => atom_id.to_string(),
                "atomic-number" => atomic_number.to_string(),
            ),
        ),
        InterventionDisabledReason::NonFiniteCovalentRadius {
            atom_id,
            atomic_number,
        } => tr_args(
            "menu-reason-nonfinite-covalent-radius",
            &crate::i18n_args!(
                "atom-id" => atom_id.to_string(),
                "atomic-number" => atomic_number.to_string(),
            ),
        ),
        InterventionDisabledReason::NonPositiveCovalentRadius {
            atom_id,
            atomic_number,
        } => tr_args(
            "menu-reason-nonpositive-covalent-radius",
            &crate::i18n_args!(
                "atom-id" => atom_id.to_string(),
                "atomic-number" => atomic_number.to_string(),
            ),
        ),
        InterventionDisabledReason::GeometryCalculationFailed => tr(
            "presentation-the-intervention-geometry-calculation-failed-no-fallback-geometry-was-invent",
        ),
    }
}

fn intervention_availability_text(availability: &InterventionAvailability) -> String {
    match availability {
        InterventionAvailability::Disabled { reason } => intervention_disabled_reason_text(reason),
        InterventionAvailability::GeometryPlannable => {
            tr("presentation-the-nuclear-position-geometry-can-be-planned-from-sourced-radii")
        }
    }
}

fn target_exists(scene: &ChemicalScene, target: &ContextMenuTarget) -> bool {
    match target {
        ContextMenuTarget::EmptySpace => true,
        ContextMenuTarget::Atom(atom) => {
            to_domain_atom_id(*atom).is_some_and(|atom_id| scene.atom(atom_id).is_some())
        }
        ContextMenuTarget::Bond(bond) => to_domain_bond_id(*bond)
            .is_some_and(|bond_id| scene.derived_connectivity().bond(bond_id).is_some()),
        ContextMenuTarget::Molecule { anchor, .. } => {
            to_domain_atom_id(*anchor).is_some_and(|atom_id| scene.atom(atom_id).is_some())
        }
    }
}

fn target_title(scene: &ChemicalScene, target: &ContextMenuTarget) -> String {
    match target {
        ContextMenuTarget::EmptySpace => tr("presentation-empty-viewport-space"),
        ContextMenuTarget::Atom(atom) => to_domain_atom_id(*atom).map_or_else(
            || {
                tr_args(
                    "menu-atom-target-invalid",
                    &crate::i18n_args!("atom" => atom.to_string()),
                )
            },
            |atom_id| {
                tr_args(
                    "menu-atom-target-with-label",
                    &crate::i18n_args!("label" => atom_label(scene, atom_id)),
                )
            },
        ),
        ContextMenuTarget::Bond(bond) => tr_args(
            "menu-derived-bond-target",
            &crate::i18n_args!("bond" => bond.to_string()),
        ),
        ContextMenuTarget::Molecule { anchor, members } => tr_args(
            "menu-molecule-target-title",
            &crate::i18n_args!(
                "anchor" => anchor.to_string(),
                "member-count" => members.len().to_string(),
            ),
        ),
    }
}

fn focus_row(
    scene: &ChemicalScene,
    target: &ContextMenuTarget,
    focus: &Focus,
) -> Option<ContextMenuItem> {
    if target_matches_focus(target, focus) {
        return None;
    }

    let exists = target_exists(scene, target);
    let label = match target {
        ContextMenuTarget::EmptySpace => tr("presentation-clear-object-focus"),
        _ => tr_args(
            "menu-focus-this-object",
            &crate::i18n_args!("object-kind" => target.object_kind()),
        ),
    };
    let explanation = if exists {
        match target {
            ContextMenuTarget::EmptySpace => {
                tr("presentation-the-right-click-target-is-empty-space-activating-this-clears")
            }
            _ => {
                tr("presentation-the-right-click-target-differs-from-the-current-focus-activating")
            }
        }
    } else {
        tr("presentation-the-target-no-longer-exists-in-the-authoritative-scene-or")
    };
    let activation = exists.then(|| ContextMenuAction::FocusTarget(target.clone()));
    Some(ContextMenuItem::action(
        ContextMenuItemId::FocusTarget,
        ContextMenuSection::Focus,
        label,
        exists,
        explanation,
        activation,
    ))
}

fn history_rows(scene: &ChemicalScene) -> Vec<ContextMenuItem> {
    let undo_enabled = scene.can_undo();
    let redo_enabled = scene.can_redo();
    vec![
        ContextMenuItem::action(
            ContextMenuItemId::Undo,
            ContextMenuSection::History,
            if undo_enabled {
                tr_args(
                    "menu-undo-latest-supported-edit",
                    &crate::i18n_args!("count" => scene.undo_len().to_string()),
                )
            } else {
                tr("presentation-undo-unavailable-no-session-edit-history")
            },
            undo_enabled,
            if undo_enabled {
                tr("presentation-undo-applies-the-inverse-edit-as-a-new-validated-edit")
            } else {
                tr("presentation-there-is-no-undoable-edit-in-this-session-undo-history")
            },
            undo_enabled.then_some(ContextMenuAction::Undo),
        ),
        ContextMenuItem::action(
            ContextMenuItemId::Redo,
            ContextMenuSection::History,
            if redo_enabled {
                tr_args(
                    "menu-redo-latest-undone-edit",
                    &crate::i18n_args!("count" => scene.redo_len().to_string()),
                )
            } else {
                tr("presentation-redo-unavailable-no-undone-edit")
            },
            redo_enabled,
            if redo_enabled {
                tr("presentation-redo-reapplies-the-stored-forward-edit-as-a-new-validated")
            } else {
                tr("presentation-there-is-no-redoable-undone-edit-in-this-session")
            },
            redo_enabled.then_some(ContextMenuAction::Redo),
        ),
    ]
}

fn atom_intervention_rows(
    scene: &ChemicalScene,
    target_atom: InteractionAtomId,
    focus: &Focus,
) -> Vec<ContextMenuItem> {
    let target_domain = to_domain_atom_id(target_atom);
    let focused_atom = match focus {
        Focus::Atom(atom) if *atom != target_atom => Some(*atom),
        _ => None,
    };
    let focused_domain = focused_atom.and_then(to_domain_atom_id);

    let (label, reason, intervention) = match (target_domain, focused_atom, focused_domain) {
        (Some(first), Some(_), Some(second)) => {
            let intervention = ManualBondIntervention::FormBond { first, second };
            let availability = scene.manual_intervention_availability(intervention);
            (
                tr_args(
                    "menu-form-bond-with-focused-atom-unavailable",
                    &crate::i18n_args!("focused-atom" => atom_label(scene, second)),
                ),
                intervention_availability_text(&availability),
                Some(intervention),
            )
        }
        (Some(_), Some(focused), None) => (
            tr_args(
                "menu-form-bond-with-invalid-focused-atom",
                &crate::i18n_args!("focused" => focused.to_string()),
            ),
            tr("presentation-the-focused-atom-id-is-not-a-valid-nonzero-domain"),
            None,
        ),
        (Some(_), None, _) => {
            let explanation = match focus {
                Focus::Atom(atom) if *atom == target_atom => tr(
                    "presentation-manual-bond-formation-requires-two-distinct-atom-endpoints-the-focused",
                ),
                _ => tr(
                    "presentation-manual-bond-formation-requires-this-target-atom-plus-one-other",
                ),
            };
            (
                tr("presentation-form-bond-from-this-atom-unavailable"),
                explanation,
                None,
            )
        }
        (None, _, _) => (
            tr("presentation-form-bond-from-this-atom-unavailable"),
            tr("presentation-the-target-atom-id-is-not-a-valid-nonzero-domain"),
            None,
        ),
    };

    let explanation = tr_args(
        "menu-form-bond-explanation",
        &crate::i18n_args!(
            "manual-intervention" => manual_intervention_not_a_prediction(),
            "reason" => reason,
        ),
    );
    vec![ContextMenuItem::intervention(
        ContextMenuItemId::FormBond,
        label,
        explanation,
        intervention,
    )]
}

fn bond_intervention_rows(
    scene: &ChemicalScene,
    target_bond: InteractionBondId,
) -> Vec<ContextMenuItem> {
    let Some(domain_bond) = to_domain_bond_id(target_bond) else {
        return vec![ContextMenuItem::intervention(
            ContextMenuItemId::CleaveHomolytic,
            tr("presentation-cleave-whole-connection-unavailable"),
            tr_args(
                "menu-invalid-target-bond-explanation",
                &crate::i18n_args!(
                    "manual-intervention" => manual_intervention_not_a_prediction(),
                ),
            ),
            None,
        )];
    };
    let Some(record) = scene.derived_connectivity().bond(domain_bond) else {
        let intervention = ManualBondIntervention::CleaveHomolytic { bond: domain_bond };
        let availability = scene.manual_intervention_availability(intervention);
        return vec![ContextMenuItem::intervention(
            ContextMenuItemId::CleaveHomolytic,
            tr("presentation-cleave-whole-connection-homolytically-unavailable"),
            tr_args(
                "menu-cleavage-disabled-explanation",
                &crate::i18n_args!(
                    "manual-intervention" => manual_intervention_not_a_prediction(),
                    "reason" => intervention_availability_text(&availability),
                ),
            ),
            Some(intervention),
        )];
    };

    let first = record.endpoints().first();
    let second = record.endpoints().second();
    let mut rows = Vec::new();

    let homolytic = ManualBondIntervention::CleaveHomolytic { bond: domain_bond };
    let homolytic_availability = scene.manual_intervention_availability(homolytic);
    rows.push(ContextMenuItem::intervention(
        ContextMenuItemId::CleaveHomolytic,
        tr_args(
            "menu-cleave-homolytically-unavailable-label",
            &crate::i18n_args!(
                "first" => atom_label(scene, first),
                "second" => atom_label(scene, second),
            ),
        ),
        tr_args(
            "menu-cleavage-explanation",
            &crate::i18n_args!(
                "manual-intervention" => manual_intervention_not_a_prediction(),
                "whole-connection" => whole_connection_cleavage_explanation(),
                "reason" => intervention_availability_text(&homolytic_availability),
            ),
        ),
        Some(homolytic),
    ));

    for recipient in [first, second] {
        let recipient_interaction = InteractionAtomId::new(recipient.get());
        let heterolytic = ManualBondIntervention::CleaveHeterolytic {
            bond: domain_bond,
            recipient,
        };
        let availability = scene.manual_intervention_availability(heterolytic);
        rows.push(ContextMenuItem::intervention(
            ContextMenuItemId::CleaveHeterolytic {
                recipient: recipient_interaction,
            },
            tr_args(
                "menu-cleave-heterolytically-unavailable-label",
                &crate::i18n_args!("recipient" => atom_label(scene, recipient)),
            ),
            tr_args(
                "menu-heterolytic-cleavage-explanation",
                &crate::i18n_args!(
                    "manual-intervention" => manual_intervention_not_a_prediction(),
                    "whole-connection" => whole_connection_cleavage_explanation(),
                    "recipient" => atom_label(scene, recipient),
                    "reason" => intervention_availability_text(&availability),
                ),
            ),
            Some(heterolytic),
        ));
    }
    rows
}

fn object_rows(
    scene: &ChemicalScene,
    target: &ContextMenuTarget,
    focus: &Focus,
) -> Vec<ContextMenuItem> {
    match target {
        ContextMenuTarget::EmptySpace => vec![ContextMenuItem::explanation(
            ContextMenuItemId::EmptySpaceHasNoObjectActions,
            ContextMenuSection::Interventions,
            tr("presentation-no-object-actions-for-empty-space"),
            tr("presentation-the-right-click-target-is-empty-viewport-space-so-atom"),
        )],
        ContextMenuTarget::Atom(atom) => atom_intervention_rows(scene, *atom, focus),
        ContextMenuTarget::Bond(bond) => bond_intervention_rows(scene, *bond),
        ContextMenuTarget::Molecule { .. } => vec![ContextMenuItem::explanation(
            ContextMenuItemId::MoleculeHasNoDirectBondIntervention,
            ContextMenuSection::Interventions,
            tr("presentation-no-direct-bond-intervention-for-a-whole-component"),
            tr("presentation-manual-formation-is-an-atom-pair-action-and-manual-cleavage"),
        )],
    }
}

/// Active analysis configuration against which connectivity-cache currentness
/// is judged for menu warnings.
///
/// [`ConnectivityStatus::Current`] only certifies that the derived cache
/// matches the scene structural revision. It does not certify that the cache
/// was computed under the currently active [`BondAnalysisMode`] or the current
/// [`CalculationGeneration`]: threshold, mode or configuration invalidation
/// advances the calculation generation without touching the structural
/// revision, so a structurally fresh cache can still describe superseded or
/// wrong-mode analysis input. Integration constructs this value from the
/// session's active bond-analysis mode and current calculation generation so
/// the menu never presents such connectivity as current.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ConnectivityCurrentnessCriteria {
    /// Currently active approximate bond-analysis mode.
    pub active_mode: BondAnalysisMode,
    /// Current calculation generation owned by the calculation coordinator.
    pub current_generation: CalculationGeneration,
}

impl ConnectivityCurrentnessCriteria {
    /// Constructs criteria from the active mode and current calculation generation.
    pub const fn new(
        active_mode: BondAnalysisMode,
        current_generation: CalculationGeneration,
    ) -> Self {
        Self {
            active_mode,
            current_generation,
        }
    }

    /// Whether a connectivity status may be presented as current analysis
    /// under these criteria.
    ///
    /// All three currentness aspects must hold simultaneously: the cache must
    /// describe the current structural revision (the status is
    /// [`ConnectivityStatus::Current`] rather than `NeverAnalyzed` or `Stale`),
    /// it must have been computed in the active mode, and its generation must
    /// equal the current calculation generation. Any single mismatch means the
    /// cached analysis must not be presented as current.
    pub fn is_current(&self, status: ConnectivityStatus) -> bool {
        matches!(
            status,
            ConnectivityStatus::Current { generation, mode }
                if mode == self.active_mode && generation == self.current_generation
        )
    }
}

/// Warning text for connectivity that must not be presented as current, or
/// `None` when the status satisfies the currentness criteria.
///
/// `NeverAnalyzed` and `Stale` already carry honest wording through
/// [`connectivity_status_text`]. A structurally fresh cache that mismatches
/// the active mode or generation requires dedicated wording: the generic
/// status text would misleadingly report it as "current".
pub fn connectivity_currentness_warning(
    status: ConnectivityStatus,
    criteria: ConnectivityCurrentnessCriteria,
) -> Option<String> {
    if criteria.is_current(status) {
        return None;
    }
    match status {
        ConnectivityStatus::Current { generation, mode } => Some(tr_args(
            "menu-connectivity-configuration-mismatch-warning",
            &crate::i18n_args!(
                "cached-generation" => generation.0.to_string(),
                "cached-mode" => bond_analysis_mode_name(mode),
                "active-generation" => criteria.current_generation.0.to_string(),
                "active-mode" => bond_analysis_mode_name(criteria.active_mode),
            ),
        )),
        _ => Some(connectivity_status_text(status)),
    }
}

/// Build a target-aware, UI-independent context-menu model.
///
/// `connectivity_criteria` supplies the active bond-analysis mode and current
/// calculation generation so bond and molecule targets are warned about
/// whenever the connectivity cache is absent, stale, or structurally fresh but
/// computed for a superseded generation or a different analysis mode.
pub fn build_context_menu_model(
    scene: &ChemicalScene,
    target: &ContextMenuTarget,
    current_focus: &Focus,
    connectivity_criteria: ConnectivityCurrentnessCriteria,
) -> ContextMenuModel {
    let matches = target_matches_focus(target, current_focus);
    let mut warnings = Vec::new();
    if !matches {
        warnings.push(tr(
            "presentation-the-right-click-target-and-current-focus-differ-object-rows",
        ));
    }
    if matches!(
        target,
        ContextMenuTarget::Bond(_) | ContextMenuTarget::Molecule { .. }
    ) && let Some(warning) =
        connectivity_currentness_warning(scene.connectivity_status(), connectivity_criteria)
    {
        warnings.push(warning);
    }
    warnings.push(tr(
        "presentation-derived-displayed-bonds-do-not-establish-predictive-chemistry-they-are",
    ));
    warnings.push(manual_intervention_not_a_prediction());

    let mut items = Vec::new();
    if let Some(row) = focus_row(scene, target, current_focus) {
        items.push(row);
    }
    items.extend(object_rows(scene, target, current_focus));
    items.extend(history_rows(scene));

    ContextMenuModel {
        target: target.clone(),
        title: target_title(scene, target),
        subtitle: tr(
            "presentation-object-rows-correspond-to-the-right-click-target-disabled-manual",
        ),
        target_matches_focus: matches,
        warnings,
        items,
    }
}

/// egui popup state owned by application integration.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextMenuState {
    /// Whether the menu is open.
    pub open: bool,
    /// Menu anchor in egui logical points. Integration converts viewport or
    /// window coordinates into the same egui coordinate space.
    pub position: Pos2,
    /// Target captured when the menu opened.
    pub target: Option<ContextMenuTarget>,
    /// Whether initial keyboard focus has been moved into the currently open menu.
    pub keyboard_focus_initialized: bool,
}

impl Default for ContextMenuState {
    fn default() -> Self {
        Self {
            open: false,
            position: Pos2::ZERO,
            target: None,
            keyboard_focus_initialized: false,
        }
    }
}

impl ContextMenuState {
    /// Open the menu for an explicit target at an egui logical position.
    pub fn open_at(&mut self, target: ContextMenuTarget, position: Pos2) {
        self.open = true;
        self.position = position;
        self.target = Some(target);
        self.keyboard_focus_initialized = false;
    }

    /// Close and clear the target.
    pub fn close(&mut self) {
        self.open = false;
        self.target = None;
        self.keyboard_focus_initialized = false;
    }
}

fn section_title(section: ContextMenuSection) -> String {
    match section {
        ContextMenuSection::Focus => tr("presentation-focus"),
        ContextMenuSection::Interventions => tr("presentation-manual-interventions-unavailable"),
        ContextMenuSection::History => tr("presentation-edit-history"),
        ContextMenuSection::Notes => tr("presentation-notes"),
    }
}

fn show_menu_item(
    ui: &mut egui::Ui,
    item: &ContextMenuItem,
    focus_first_enabled: bool,
    actions: &mut Vec<ContextMenuAction>,
    close_requested: &mut bool,
) {
    match item.role {
        ContextMenuItemRole::Explanation => {
            ui.label(&item.label);
            ui.small(&item.explanation);
        }
        ContextMenuItemRole::Action => {
            let response = ui.add_enabled(item.enabled, egui::Button::new(&item.label));
            if focus_first_enabled {
                response.request_focus();
            }
            if item.enabled {
                response.clone().on_hover_text(&item.explanation);
            } else {
                response.clone().on_disabled_hover_text(&item.explanation);
            }
            if response.clicked()
                && let Some(action) = &item.activation
            {
                actions.push(action.clone());
                *close_requested = true;
            }
            // The explanation is visible, not merely a tooltip, because disabled
            // reasons and scientific caveats must not depend on hover access.
            ui.small(&item.explanation);
        }
    }
}

/// Render an open context-menu popup.
///
/// The popup uses egui's menu positioning logic so it stays within the window
/// where possible and closes on Escape or outside click. The first enabled row
/// receives keyboard focus once when opened; ordinary Tab/Shift+Tab order then
/// follows egui widget order. Integration remains responsible for returning
/// focus to an appropriate viewport/panel control after dismissal because egui
/// does not model viewport keyboard focus for it.
pub fn show_context_menu_popup(
    ui: &mut egui::Ui,
    state: &mut ContextMenuState,
    model: &ContextMenuModel,
) -> Vec<ContextMenuAction> {
    let mut actions = Vec::new();
    if !state.open {
        return actions;
    }

    let mut open = state.open;
    let mut close_requested = false;
    let popup_id = ui.id().with("chemical_context_menu");
    let popup = egui::Popup::new(popup_id, ui.ctx().clone(), state.position, ui.layer_id())
        .kind(PopupKind::Menu)
        .layout(Layout::top_down_justified(Align::Min))
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .open_bool(&mut open)
        .width(390.0);

    let mut initialize_focus = !state.keyboard_focus_initialized;
    let shown = popup.show(|ui| {
        egui::ScrollArea::vertical()
            .id_salt("chemical_context_menu_scroll")
            .max_height(430.0)
            .show(ui, |ui| {
                ui.heading(&model.title);
                ui.small(&model.subtitle);
                for warning in &model.warnings {
                    ui.colored_label(
                        Color32::LIGHT_RED,
                        tr_args(
                            "presentation-warning-with-message",
                            &crate::i18n_args!("warning" => warning.clone()),
                        ),
                    );
                }
                ui.separator();

                let mut previous_section = None;
                let mut focused_enabled_row = false;
                for item in &model.items {
                    if previous_section != Some(item.section) {
                        if previous_section.is_some() {
                            ui.separator();
                        }
                        ui.weak(section_title(item.section));
                        previous_section = Some(item.section);
                    }
                    let focus_this = initialize_focus
                        && !focused_enabled_row
                        && item.enabled
                        && item.role == ContextMenuItemRole::Action;
                    if focus_this {
                        focused_enabled_row = true;
                    }
                    show_menu_item(ui, item, focus_this, &mut actions, &mut close_requested);
                }
                initialize_focus = false;
            });
    });

    state.open = open && !close_requested;
    if shown.is_some() || close_requested {
        state.keyboard_focus_initialized = true;
    }
    if close_requested {
        state.target = None;
    }
    actions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ReferenceDataLookup;
    use crate::domain::{
        AnalysisProvenance, AtomSpec, BondAnalysisMode, BondAnalysisThresholds,
        CalculationGeneration, CommandEffect, DomainCommand, MultiplicitySelection, NuclearSpecies,
        Position, Velocity,
    };

    fn add_hydrogen(scene: &mut ChemicalScene, x: f64) -> AtomId {
        let species = NuclearSpecies::new(1, 0).expect("valid hydrogen species");
        let position = Position::new(x, 0.0, 0.0).expect("finite test position");
        let spec = AtomSpec::neutral(species, position, Velocity::zero());
        let outcome = scene
            .apply_command(DomainCommand::add_atom(
                spec,
                MultiplicitySelection::AutomaticLowestValid,
            ))
            .expect("hydrogen addition is valid");
        match outcome.effect() {
            CommandEffect::AtomAdded { atom_id } => *atom_id,
            other => panic!("unexpected command effect: {other:?}"),
        }
    }

    fn scene_with_two_hydrogens() -> (ChemicalScene, AtomId, AtomId) {
        let mut scene = ChemicalScene::new();
        let first = add_hydrogen(&mut scene, 0.0);
        let second = add_hydrogen(&mut scene, 4.0);
        (scene, first, second)
    }

    fn distance_provenance() -> AnalysisProvenance {
        AnalysisProvenance::distance_thresholds("menu unit-test sourced data use")
            .expect("valid provenance")
    }

    /// Scene with two close hydrogens whose distance-fallback connectivity was
    /// committed at generation 1 and no later structural edit.
    fn scene_with_committed_distance_bond() -> (ChemicalScene, BondId) {
        let mut scene = ChemicalScene::new();
        add_hydrogen(&mut scene, 0.0);
        add_hydrogen(&mut scene, 0.5);
        scene
            .update_distance_connectivity(
                &ReferenceDataLookup,
                CalculationGeneration(1),
                &BondAnalysisThresholds::default(),
                distance_provenance(),
            )
            .expect("close hydrogens form a distance fallback cache bond");
        let bond = scene
            .derived_connectivity()
            .bonds()
            .next()
            .expect("one derived bond")
            .id();
        (scene, bond)
    }

    /// Model warnings that describe connectivity currentness, excluding the
    /// static approximation/intervention warnings every model carries.
    fn connectivity_warnings(model: &ContextMenuModel) -> Vec<&str> {
        model
            .warnings
            .iter()
            .filter(|warning| warning.contains("connectivity"))
            .map(String::as_str)
            .collect()
    }

    #[test]
    fn empty_space_has_no_object_actions_and_undo_is_explicitly_unavailable() {
        let scene = ChemicalScene::new();
        let model = build_context_menu_model(
            &scene,
            &ContextMenuTarget::EmptySpace,
            &Focus::Empty,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            ),
        );
        assert!(model.target_matches_focus);
        assert!(
            model
                .items
                .iter()
                .any(|item| item.id == ContextMenuItemId::EmptySpaceHasNoObjectActions)
        );
        assert!(!model.items.iter().any(|item| matches!(
            &item.id,
            ContextMenuItemId::FormBond
                | ContextMenuItemId::CleaveHomolytic
                | ContextMenuItemId::CleaveHeterolytic { .. }
        )));
        let undo = model
            .items
            .iter()
            .find(|item| item.id == ContextMenuItemId::Undo)
            .expect("undo row exists");
        assert!(!undo.enabled);
        assert!(undo.label.contains("unavailable"));
        assert!(undo.explanation.contains("session-local"));
    }

    #[test]
    fn distinct_focused_atom_formation_is_disabled_for_backend_reason() {
        let (scene, first, second) = scene_with_two_hydrogens();
        let target = ContextMenuTarget::Atom(InteractionAtomId::new(first.get()));
        let focus = Focus::Atom(InteractionAtomId::new(second.get()));
        let model = build_context_menu_model(
            &scene,
            &target,
            &focus,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            ),
        );
        let formation = model
            .items
            .iter()
            .find(|item| item.id == ContextMenuItemId::FormBond)
            .expect("formation row exists");
        assert!(!formation.enabled);
        assert!(formation.activation.is_none());
        assert_eq!(
            formation.represented_intervention,
            Some(ManualBondIntervention::FormBond { first, second })
        );
        assert!(formation.explanation.contains("approximate user-imposed"));
        assert!(formation.explanation.contains("not a predicted reaction"));
        assert!(
            formation
                .explanation
                .contains("no electronic-structure backend")
        );
    }

    #[test]
    fn same_atom_formation_explains_distinct_endpoint_requirement() {
        let (scene, first, _second) = scene_with_two_hydrogens();
        let interaction = InteractionAtomId::new(first.get());
        let model = build_context_menu_model(
            &scene,
            &ContextMenuTarget::Atom(interaction),
            &Focus::Atom(interaction),
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            ),
        );
        let formation = model
            .items
            .iter()
            .find(|item| item.id == ContextMenuItemId::FormBond)
            .expect("formation row exists");
        assert!(!formation.enabled);
        assert!(formation.represented_intervention.is_none());
        assert!(
            formation
                .explanation
                .contains("two distinct atom endpoints")
        );
    }

    #[test]
    fn bond_menu_identifies_recipients_and_whole_connection_semantics() {
        let mut scene = ChemicalScene::new();
        let first = add_hydrogen(&mut scene, 0.0);
        let second = add_hydrogen(&mut scene, 0.5);
        scene
            .update_distance_connectivity(
                &ReferenceDataLookup,
                CalculationGeneration(1),
                &BondAnalysisThresholds::default(),
                distance_provenance(),
            )
            .expect("close hydrogens form a distance fallback cache bond");
        let bond = scene
            .derived_connectivity()
            .bonds()
            .next()
            .expect("one derived bond")
            .id();
        let target = ContextMenuTarget::Bond(InteractionBondId::new(bond.get()));
        let model = build_context_menu_model(
            &scene,
            &target,
            &Focus::Empty,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            ),
        );

        let homolytic = model
            .items
            .iter()
            .find(|item| item.id == ContextMenuItemId::CleaveHomolytic)
            .expect("homolysis row exists");
        assert!(!homolytic.enabled);
        assert!(homolytic.explanation.contains("whole connection"));
        assert!(homolytic.explanation.contains("multiple bond"));
        assert!(homolytic.explanation.contains("one electron of each pair"));

        let hetero = model
            .items
            .iter()
            .filter(|item| matches!(&item.id, ContextMenuItemId::CleaveHeterolytic { .. }))
            .collect::<Vec<_>>();
        assert_eq!(hetero.len(), 2);
        assert!(hetero.iter().any(|item| matches!(
            &item.id,
            ContextMenuItemId::CleaveHeterolytic { recipient } if recipient.raw() == first.get()
        )));
        assert!(hetero.iter().any(|item| matches!(
            &item.id,
            ContextMenuItemId::CleaveHeterolytic { recipient } if recipient.raw() == second.get()
        )));
        assert!(
            hetero
                .iter()
                .all(|item| item.explanation.contains("Selected recipient"))
        );
        assert!(hetero.iter().all(|item| {
            item.explanation
                .contains("every pair is initially assigned")
        }));
    }

    #[test]
    fn target_focus_matching_requires_exact_molecule_snapshot() {
        let atom = InteractionAtomId::new(1);
        let members = BTreeSet::from([atom]);
        let target = ContextMenuTarget::Molecule {
            anchor: atom,
            members: members.clone(),
        };
        let focus = Focus::Molecule {
            anchor: atom,
            members,
        };
        assert!(target_matches_focus(&target, &focus));
        assert!(!target_matches_focus(&target, &Focus::Atom(atom)));
    }

    #[test]
    fn currentness_criteria_requires_matching_mode_generation_and_freshness() {
        let criteria = ConnectivityCurrentnessCriteria::new(
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(3),
        );
        assert!(criteria.is_current(ConnectivityStatus::Current {
            generation: CalculationGeneration(3),
            mode: BondAnalysisMode::DistanceFallback,
        }));
        assert!(!criteria.is_current(ConnectivityStatus::Current {
            generation: CalculationGeneration(2),
            mode: BondAnalysisMode::DistanceFallback,
        }));
        assert!(!criteria.is_current(ConnectivityStatus::Current {
            generation: CalculationGeneration(3),
            mode: BondAnalysisMode::Quantum,
        }));
        assert!(!criteria.is_current(ConnectivityStatus::Stale {
            generation: CalculationGeneration(3),
            mode: BondAnalysisMode::DistanceFallback,
            analyzed_revision: 1,
            current_revision: 2,
        }));
        assert!(!criteria.is_current(ConnectivityStatus::NeverAnalyzed));
    }

    #[test]
    fn exact_generation_mismatch_warns_despite_structurally_current_cache() {
        let (scene, bond) = scene_with_committed_distance_bond();
        assert!(matches!(
            scene.connectivity_status(),
            ConnectivityStatus::Current { .. }
        ));
        let target = ContextMenuTarget::Bond(InteractionBondId::new(bond.get()));
        let model = build_context_menu_model(
            &scene,
            &target,
            &Focus::Empty,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(2),
            ),
        );
        let warnings = connectivity_warnings(&model);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("active analysis configuration"));
        assert!(warnings[0].contains("cached generation 1"));
        assert!(warnings[0].contains("active generation 2"));
        assert!(warnings[0].contains("must not be presented as current"));
    }

    #[test]
    fn exact_mode_mismatch_warns_despite_structurally_current_cache() {
        let (scene, bond) = scene_with_committed_distance_bond();
        assert!(matches!(
            scene.connectivity_status(),
            ConnectivityStatus::Current { .. }
        ));
        let target = ContextMenuTarget::Bond(InteractionBondId::new(bond.get()));
        let model = build_context_menu_model(
            &scene,
            &target,
            &Focus::Empty,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::Quantum,
                CalculationGeneration(1),
            ),
        );
        let warnings = connectivity_warnings(&model);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("active analysis configuration"));
        assert!(warnings[0].contains("distance-threshold fallback"));
        assert!(warnings[0].contains("quantum bond-order mode"));
        assert!(warnings[0].contains("must not be presented as current"));
    }

    #[test]
    fn correct_mode_and_generation_produce_no_connectivity_warning() {
        let (scene, bond) = scene_with_committed_distance_bond();
        let target = ContextMenuTarget::Bond(InteractionBondId::new(bond.get()));
        let model = build_context_menu_model(
            &scene,
            &target,
            &Focus::Empty,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            ),
        );
        assert!(connectivity_warnings(&model).is_empty());
        assert!(
            model
                .warnings
                .iter()
                .any(|warning| warning.contains("approximate analysis output"))
        );
    }

    #[test]
    fn never_analyzed_connectivity_warns_for_bond_and_molecule_targets() {
        let (scene, first, _second) = scene_with_two_hydrogens();
        assert_eq!(
            scene.connectivity_status(),
            ConnectivityStatus::NeverAnalyzed
        );
        let criteria = ConnectivityCurrentnessCriteria::new(
            BondAnalysisMode::DistanceFallback,
            CalculationGeneration(1),
        );

        let bond_target = ContextMenuTarget::Bond(InteractionBondId::new(1));
        let bond_model = build_context_menu_model(&scene, &bond_target, &Focus::Empty, criteria);
        let bond_warnings = connectivity_warnings(&bond_model);
        assert_eq!(bond_warnings.len(), 1);
        assert!(bond_warnings[0].contains("never been analyzed"));

        let molecule_target = ContextMenuTarget::Molecule {
            anchor: InteractionAtomId::new(first.get()),
            members: BTreeSet::from([InteractionAtomId::new(first.get())]),
        };
        let molecule_model =
            build_context_menu_model(&scene, &molecule_target, &Focus::Empty, criteria);
        let molecule_warnings = connectivity_warnings(&molecule_model);
        assert_eq!(molecule_warnings.len(), 1);
        assert!(molecule_warnings[0].contains("never been analyzed"));
    }

    #[test]
    fn stale_connectivity_warns_even_when_mode_and_generation_match() {
        let (mut scene, bond) = scene_with_committed_distance_bond();
        add_hydrogen(&mut scene, 9.0);
        assert!(matches!(
            scene.connectivity_status(),
            ConnectivityStatus::Stale { .. }
        ));
        let target = ContextMenuTarget::Bond(InteractionBondId::new(bond.get()));
        let model = build_context_menu_model(
            &scene,
            &target,
            &Focus::Empty,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            ),
        );
        let warnings = connectivity_warnings(&model);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("stale"));
    }

    #[test]
    fn manual_intervention_rows_stay_disabled_for_current_connectivity() {
        let (scene, bond) = scene_with_committed_distance_bond();
        let target = ContextMenuTarget::Bond(InteractionBondId::new(bond.get()));
        let model = build_context_menu_model(
            &scene,
            &target,
            &Focus::Empty,
            ConnectivityCurrentnessCriteria::new(
                BondAnalysisMode::DistanceFallback,
                CalculationGeneration(1),
            ),
        );
        let interventions = model
            .items
            .iter()
            .filter(|item| {
                matches!(
                    &item.id,
                    ContextMenuItemId::CleaveHomolytic
                        | ContextMenuItemId::CleaveHeterolytic { .. }
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(interventions.len(), 3);
        assert!(interventions.iter().all(|item| !item.enabled));
        assert!(interventions.iter().all(|item| item.activation.is_none()));
        assert!(
            interventions
                .iter()
                .all(|item| { item.explanation.contains("no electronic-structure backend") })
        );
    }
}
