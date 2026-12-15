//! Backend-independent implementation-decision settings model.
//!
//! These settings are implementation-process controls, not runtime chemistry or
//! product settings. A checked checkbox means `skip` and an unchecked checkbox
//! means `ask`. Skipping suppresses a question; it never supplies a default,
//! selects or configures a backend, authorizes an approximation, passes the
//! backend hard stop, or permits incomplete validation, accessibility, or
//! platform verification to be claimed as complete. Dependent work remains
//! blocked or unavailable instead. Owner decisions already recorded in the
//! implementation plan remain binding regardless of these controls.
//!
//! The model is deliberately independent of egui, AccessKit, YAML, JSON, and
//! file I/O. The serde DTOs mirror the internal hierarchical representation,
//! while [`ImplementationDecisionSettingsState`] is a pure state machine that a
//! UI can adapt to any toolkit.

use serde::{Deserialize, Serialize};

use crate::i18n::{tr, tr_args};

/// Serialized identifier of the top-level implementation-decisions node.
pub const IMPLEMENTATION_DECISIONS_KEY: &str = "implementation_decisions";

/// Concise owner-facing explanation required by the implementation plan.
pub fn skip_blocks_dependent_work_explanation() -> String {
    tr("settings-skip-blocks-dependent-work-explanation")
}

/// Owner-facing behavior when a leaf is unchecked (`ask`).
pub fn ask_effect_summary() -> String {
    tr("settings-ask-effect-summary")
}

/// The binary decision policy represented by a checkbox.
///
/// `Skip` is checked and `Ask` is unchecked. There is intentionally no
/// "invent a reasonable default" state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum DecisionValue {
    /// Ask the owner when the decision becomes relevant.
    #[default]
    Ask,
    /// Suppress the question and leave dependent work blocked or unavailable.
    Skip,
}

impl DecisionValue {
    /// Convert a checkbox checked value into the documented policy.
    pub const fn from_checked(checked: bool) -> Self {
        if checked { Self::Skip } else { Self::Ask }
    }

    /// Whether this policy is represented by a checked checkbox.
    pub const fn is_checked(self) -> bool {
        matches!(self, Self::Skip)
    }

    /// Serialized internal representation (`ask` or `skip`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Skip => "skip",
        }
    }

    /// Opposite binary policy. Parent nodes use aggregate toggle semantics
    /// instead of calling this directly.
    pub const fn toggled(self) -> Self {
        match self {
            Self::Ask => Self::Skip,
            Self::Skip => Self::Ask,
        }
    }
}

/// Exact group identifiers in the implementation-decision hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupId {
    ScientificValidation,
    Backend,
    Simulation,
    Product,
    Delivery,
}

impl GroupId {
    /// Groups in the exact order used by the implementation plan.
    pub const ALL: [Self; 5] = [
        Self::ScientificValidation,
        Self::Backend,
        Self::Simulation,
        Self::Product,
        Self::Delivery,
    ];

    /// Exact serialized group identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScientificValidation => "scientific_validation",
            Self::Backend => "backend",
            Self::Simulation => "simulation",
            Self::Product => "product",
            Self::Delivery => "delivery",
        }
    }

    /// Static metadata for this group.
    pub fn spec(self) -> &'static GroupSpec {
        &GROUP_SPECS[self as usize]
    }

    /// Leaves belonging to this group, in plan order.
    pub fn leaves(self) -> &'static [LeafId] {
        self.spec().leaves
    }
}

/// Exact leaf identifiers in the implementation-decision hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafId {
    ReferenceSources,
    ReferenceTolerances,
    ValidationCoverageChanges,
    FeasibilityComparison,
    BackendSelection,
    BackendConfiguration,
    IntegratorDetails,
    UnsupportedStateBehavior,
    ManualInterventionDetails,
    AccessibilityTarget,
    UnspecifiedInteractions,
    PlatformVerification,
    ReleaseScope,
}

impl LeafId {
    /// Leaves in the exact order used by the implementation plan.
    pub const ALL: [Self; 13] = [
        Self::ReferenceSources,
        Self::ReferenceTolerances,
        Self::ValidationCoverageChanges,
        Self::FeasibilityComparison,
        Self::BackendSelection,
        Self::BackendConfiguration,
        Self::IntegratorDetails,
        Self::UnsupportedStateBehavior,
        Self::ManualInterventionDetails,
        Self::AccessibilityTarget,
        Self::UnspecifiedInteractions,
        Self::PlatformVerification,
        Self::ReleaseScope,
    ];

    /// Exact serialized leaf identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReferenceSources => "reference_sources",
            Self::ReferenceTolerances => "reference_tolerances",
            Self::ValidationCoverageChanges => "validation_coverage_changes",
            Self::FeasibilityComparison => "feasibility_comparison",
            Self::BackendSelection => "backend_selection",
            Self::BackendConfiguration => "backend_configuration",
            Self::IntegratorDetails => "integrator_details",
            Self::UnsupportedStateBehavior => "unsupported_state_behavior",
            Self::ManualInterventionDetails => "manual_intervention_details",
            Self::AccessibilityTarget => "accessibility_target",
            Self::UnspecifiedInteractions => "unspecified_interactions",
            Self::PlatformVerification => "platform_verification",
            Self::ReleaseScope => "release_scope",
        }
    }

    /// Group containing this leaf.
    pub const fn group(self) -> GroupId {
        match self {
            Self::ReferenceSources
            | Self::ReferenceTolerances
            | Self::ValidationCoverageChanges => GroupId::ScientificValidation,
            Self::FeasibilityComparison | Self::BackendSelection | Self::BackendConfiguration => {
                GroupId::Backend
            }
            Self::IntegratorDetails
            | Self::UnsupportedStateBehavior
            | Self::ManualInterventionDetails => GroupId::Simulation,
            Self::AccessibilityTarget | Self::UnspecifiedInteractions => GroupId::Product,
            Self::PlatformVerification | Self::ReleaseScope => GroupId::Delivery,
        }
    }

    /// Static metadata for this leaf.
    pub fn spec(self) -> &'static LeafSpec {
        &LEAF_SPECS[self as usize]
    }
}

/// Static owner-facing and behavioral metadata for one leaf.
///
/// The string fields are stable Fluent message keys rather than embedded
/// English text. Call the corresponding methods for localized owner-facing
/// wording in the active runtime locale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafSpec {
    pub id: LeafId,
    /// Stable Fluent key for the short accessible label.
    pub label_key: &'static str,
    /// Stable Fluent key for the subject of the owner decision.
    pub decision_key: &'static str,
    /// Stable Fluent key for the honest consequence when the request is
    /// skipped. This text deliberately describes blocked or disabled work
    /// rather than a substitute default.
    pub skip_consequence_key: &'static str,
}

impl LeafSpec {
    /// Localized short accessible label.
    pub fn label(&self) -> String {
        tr(self.label_key)
    }

    /// Localized subject of the owner decision.
    pub fn decision(&self) -> String {
        tr(self.decision_key)
    }

    /// Localized blocked-work consequence when the request is skipped.
    pub fn skip_consequence(&self) -> String {
        tr(self.skip_consequence_key)
    }
}

/// Leaf metadata in exact hierarchy order.
pub static LEAF_SPECS: [LeafSpec; 13] = [
    LeafSpec {
        id: LeafId::ReferenceSources,
        label_key: "settings-leaf-reference-sources-label",
        decision_key: "settings-leaf-reference-sources-decision",
        skip_consequence_key: "settings-leaf-reference-sources-skip-consequence",
    },
    LeafSpec {
        id: LeafId::ReferenceTolerances,
        label_key: "settings-leaf-reference-tolerances-label",
        decision_key: "settings-leaf-reference-tolerances-decision",
        skip_consequence_key: "settings-leaf-reference-tolerances-skip-consequence",
    },
    LeafSpec {
        id: LeafId::ValidationCoverageChanges,
        label_key: "settings-leaf-validation-coverage-changes-label",
        decision_key: "settings-leaf-validation-coverage-changes-decision",
        skip_consequence_key: "settings-leaf-validation-coverage-changes-skip-consequence",
    },
    LeafSpec {
        id: LeafId::FeasibilityComparison,
        label_key: "settings-leaf-feasibility-comparison-label",
        decision_key: "settings-leaf-feasibility-comparison-decision",
        skip_consequence_key: "settings-leaf-feasibility-comparison-skip-consequence",
    },
    LeafSpec {
        id: LeafId::BackendSelection,
        label_key: "settings-leaf-backend-selection-label",
        decision_key: "settings-leaf-backend-selection-decision",
        skip_consequence_key: "settings-leaf-backend-selection-skip-consequence",
    },
    LeafSpec {
        id: LeafId::BackendConfiguration,
        label_key: "settings-leaf-backend-configuration-label",
        decision_key: "settings-leaf-backend-configuration-decision",
        skip_consequence_key: "settings-leaf-backend-configuration-skip-consequence",
    },
    LeafSpec {
        id: LeafId::IntegratorDetails,
        label_key: "settings-leaf-integrator-details-label",
        decision_key: "settings-leaf-integrator-details-decision",
        skip_consequence_key: "settings-leaf-integrator-details-skip-consequence",
    },
    LeafSpec {
        id: LeafId::UnsupportedStateBehavior,
        label_key: "settings-leaf-unsupported-state-behavior-label",
        decision_key: "settings-leaf-unsupported-state-behavior-decision",
        skip_consequence_key: "settings-leaf-unsupported-state-behavior-skip-consequence",
    },
    LeafSpec {
        id: LeafId::ManualInterventionDetails,
        label_key: "settings-leaf-manual-intervention-details-label",
        decision_key: "settings-leaf-manual-intervention-details-decision",
        skip_consequence_key: "settings-leaf-manual-intervention-details-skip-consequence",
    },
    LeafSpec {
        id: LeafId::AccessibilityTarget,
        label_key: "settings-leaf-accessibility-target-label",
        decision_key: "settings-leaf-accessibility-target-decision",
        skip_consequence_key: "settings-leaf-accessibility-target-skip-consequence",
    },
    LeafSpec {
        id: LeafId::UnspecifiedInteractions,
        label_key: "settings-leaf-unspecified-interactions-label",
        decision_key: "settings-leaf-unspecified-interactions-decision",
        skip_consequence_key: "settings-leaf-unspecified-interactions-skip-consequence",
    },
    LeafSpec {
        id: LeafId::PlatformVerification,
        label_key: "settings-leaf-platform-verification-label",
        decision_key: "settings-leaf-platform-verification-decision",
        skip_consequence_key: "settings-leaf-platform-verification-skip-consequence",
    },
    LeafSpec {
        id: LeafId::ReleaseScope,
        label_key: "settings-leaf-release-scope-label",
        decision_key: "settings-leaf-release-scope-decision",
        skip_consequence_key: "settings-leaf-release-scope-skip-consequence",
    },
];

/// Exact scientific-validation leaf order.
pub static SCIENTIFIC_VALIDATION_LEAVES: [LeafId; 3] = [
    LeafId::ReferenceSources,
    LeafId::ReferenceTolerances,
    LeafId::ValidationCoverageChanges,
];
/// Exact backend leaf order.
pub static BACKEND_LEAVES: [LeafId; 3] = [
    LeafId::FeasibilityComparison,
    LeafId::BackendSelection,
    LeafId::BackendConfiguration,
];
/// Exact simulation leaf order.
pub static SIMULATION_LEAVES: [LeafId; 3] = [
    LeafId::IntegratorDetails,
    LeafId::UnsupportedStateBehavior,
    LeafId::ManualInterventionDetails,
];
/// Exact product leaf order.
pub static PRODUCT_LEAVES: [LeafId; 2] =
    [LeafId::AccessibilityTarget, LeafId::UnspecifiedInteractions];
/// Exact delivery leaf order.
pub static DELIVERY_LEAVES: [LeafId; 2] = [LeafId::PlatformVerification, LeafId::ReleaseScope];

/// Static metadata for one checkbox group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupSpec {
    pub id: GroupId,
    /// Stable Fluent key for the short accessible label.
    pub label_key: &'static str,
    /// Exact leaf children in hierarchy order.
    pub leaves: &'static [LeafId],
}

impl GroupSpec {
    /// Localized short accessible label.
    pub fn label(&self) -> String {
        tr(self.label_key)
    }
}

/// Group metadata in exact hierarchy order.
pub static GROUP_SPECS: [GroupSpec; 5] = [
    GroupSpec {
        id: GroupId::ScientificValidation,
        label_key: "settings-group-scientific-validation-label",
        leaves: &SCIENTIFIC_VALIDATION_LEAVES,
    },
    GroupSpec {
        id: GroupId::Backend,
        label_key: "settings-group-backend-label",
        leaves: &BACKEND_LEAVES,
    },
    GroupSpec {
        id: GroupId::Simulation,
        label_key: "settings-group-simulation-label",
        leaves: &SIMULATION_LEAVES,
    },
    GroupSpec {
        id: GroupId::Product,
        label_key: "settings-group-product-label",
        leaves: &PRODUCT_LEAVES,
    },
    GroupSpec {
        id: GroupId::Delivery,
        label_key: "settings-group-delivery-label",
        leaves: &DELIVERY_LEAVES,
    },
];

/// Checkbox node in the hierarchy. Parent nodes aggregate descendants; only
/// leaves carry individual owner-decision selections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecisionNodeId {
    /// `implementation_decisions`, the top-level checkbox for all specifications.
    Root,
    /// One of the five exact groups.
    Group(GroupId),
    /// One of the thirteen exact leaves.
    Leaf(LeafId),
}

static ROOT_CHILDREN: [DecisionNodeId; 5] = [
    DecisionNodeId::Group(GroupId::ScientificValidation),
    DecisionNodeId::Group(GroupId::Backend),
    DecisionNodeId::Group(GroupId::Simulation),
    DecisionNodeId::Group(GroupId::Product),
    DecisionNodeId::Group(GroupId::Delivery),
];
static SCIENTIFIC_VALIDATION_CHILDREN: [DecisionNodeId; 3] = [
    DecisionNodeId::Leaf(LeafId::ReferenceSources),
    DecisionNodeId::Leaf(LeafId::ReferenceTolerances),
    DecisionNodeId::Leaf(LeafId::ValidationCoverageChanges),
];
static BACKEND_CHILDREN: [DecisionNodeId; 3] = [
    DecisionNodeId::Leaf(LeafId::FeasibilityComparison),
    DecisionNodeId::Leaf(LeafId::BackendSelection),
    DecisionNodeId::Leaf(LeafId::BackendConfiguration),
];
static SIMULATION_CHILDREN: [DecisionNodeId; 3] = [
    DecisionNodeId::Leaf(LeafId::IntegratorDetails),
    DecisionNodeId::Leaf(LeafId::UnsupportedStateBehavior),
    DecisionNodeId::Leaf(LeafId::ManualInterventionDetails),
];
static PRODUCT_CHILDREN: [DecisionNodeId; 2] = [
    DecisionNodeId::Leaf(LeafId::AccessibilityTarget),
    DecisionNodeId::Leaf(LeafId::UnspecifiedInteractions),
];
static DELIVERY_CHILDREN: [DecisionNodeId; 2] = [
    DecisionNodeId::Leaf(LeafId::PlatformVerification),
    DecisionNodeId::Leaf(LeafId::ReleaseScope),
];

impl DecisionNodeId {
    /// Exact local key for this node.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Root => IMPLEMENTATION_DECISIONS_KEY,
            Self::Group(group) => group.as_str(),
            Self::Leaf(leaf) => leaf.as_str(),
        }
    }

    /// Stable Fluent key for the short accessible label of this node.
    pub fn label_key(self) -> &'static str {
        match self {
            Self::Root => "settings-root-label",
            Self::Group(group) => group.spec().label_key,
            Self::Leaf(leaf) => leaf.spec().label_key,
        }
    }

    /// Localized short accessible label for this node.
    pub fn label(self) -> String {
        tr(self.label_key())
    }

    /// Parent node, if any.
    pub const fn parent(self) -> Option<Self> {
        match self {
            Self::Root => None,
            Self::Group(_) => Some(Self::Root),
            Self::Leaf(leaf) => Some(Self::Group(leaf.group())),
        }
    }

    /// Whether this node can have checkbox descendants and expansion state.
    pub const fn is_parent(self) -> bool {
        !matches!(self, Self::Leaf(_))
    }

    /// Direct children in exact hierarchy order. Leaves return an empty slice.
    pub fn children(self) -> &'static [DecisionNodeId] {
        match self {
            Self::Root => &ROOT_CHILDREN,
            Self::Group(GroupId::ScientificValidation) => &SCIENTIFIC_VALIDATION_CHILDREN,
            Self::Group(GroupId::Backend) => &BACKEND_CHILDREN,
            Self::Group(GroupId::Simulation) => &SIMULATION_CHILDREN,
            Self::Group(GroupId::Product) => &PRODUCT_CHILDREN,
            Self::Group(GroupId::Delivery) => &DELIVERY_CHILDREN,
            Self::Leaf(_) => &[],
        }
    }
}

/// One preorder entry in the exact hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HierarchyEntry {
    pub node: DecisionNodeId,
    pub depth: usize,
    pub parent: Option<DecisionNodeId>,
}

/// All checkbox nodes in exact preorder, independent of expansion state.
pub fn hierarchy_entries() -> Vec<HierarchyEntry> {
    let mut entries = vec![HierarchyEntry {
        node: DecisionNodeId::Root,
        depth: 0,
        parent: None,
    }];

    for group in GroupId::ALL {
        let group_node = DecisionNodeId::Group(group);
        entries.push(HierarchyEntry {
            node: group_node,
            depth: 1,
            parent: Some(DecisionNodeId::Root),
        });
        for &leaf in group.leaves() {
            entries.push(HierarchyEntry {
                node: DecisionNodeId::Leaf(leaf),
                depth: 2,
                parent: Some(group_node),
            });
        }
    }

    entries
}

/// Scientific-validation settings using the internal inheritance representation.
///
/// `None` means "not supplied at this level" and inherits from the nearest
/// ancestor. [`ImplementationDecisionSettings::default`] deliberately supplies
/// explicit `ask` values everywhere, matching the plan's illustrative YAML.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScientificValidationSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_sources: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_tolerances: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_coverage_changes: Option<DecisionValue>,
}

impl ScientificValidationSettings {
    /// Sparse group value inheriting everything from its parent.
    pub fn inherited() -> Self {
        Self::default()
    }

    /// Explicit uniform value for the group default and every leaf.
    pub fn explicit(value: DecisionValue) -> Self {
        Self {
            default: Some(value),
            reference_sources: Some(value),
            reference_tolerances: Some(value),
            validation_coverage_changes: Some(value),
        }
    }
}

/// Backend settings using the internal inheritance representation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feasibility_comparison: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_selection: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_configuration: Option<DecisionValue>,
}

impl BackendSettings {
    /// Sparse group value inheriting everything from its parent.
    pub fn inherited() -> Self {
        Self::default()
    }

    /// Explicit uniform value for the group default and every leaf.
    pub fn explicit(value: DecisionValue) -> Self {
        Self {
            default: Some(value),
            feasibility_comparison: Some(value),
            backend_selection: Some(value),
            backend_configuration: Some(value),
        }
    }
}

/// Simulation settings using the internal inheritance representation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integrator_details: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsupported_state_behavior: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manual_intervention_details: Option<DecisionValue>,
}

impl SimulationSettings {
    /// Sparse group value inheriting everything from its parent.
    pub fn inherited() -> Self {
        Self::default()
    }

    /// Explicit uniform value for the group default and every leaf.
    pub fn explicit(value: DecisionValue) -> Self {
        Self {
            default: Some(value),
            integrator_details: Some(value),
            unsupported_state_behavior: Some(value),
            manual_intervention_details: Some(value),
        }
    }
}

/// Product settings using the internal inheritance representation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accessibility_target: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unspecified_interactions: Option<DecisionValue>,
}

impl ProductSettings {
    /// Sparse group value inheriting everything from its parent.
    pub fn inherited() -> Self {
        Self::default()
    }

    /// Explicit uniform value for the group default and every leaf.
    pub fn explicit(value: DecisionValue) -> Self {
        Self {
            default: Some(value),
            accessibility_target: Some(value),
            unspecified_interactions: Some(value),
        }
    }
}

/// Delivery settings using the internal inheritance representation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliverySettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform_verification: Option<DecisionValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_scope: Option<DecisionValue>,
}

impl DeliverySettings {
    /// Sparse group value inheriting everything from its parent.
    pub fn inherited() -> Self {
        Self::default()
    }

    /// Explicit uniform value for the group default and every leaf.
    pub fn explicit(value: DecisionValue) -> Self {
        Self {
            default: Some(value),
            platform_verification: Some(value),
            release_scope: Some(value),
        }
    }
}

fn inherited_scientific_validation_settings() -> ScientificValidationSettings {
    ScientificValidationSettings::inherited()
}

fn inherited_backend_settings() -> BackendSettings {
    BackendSettings::inherited()
}

fn inherited_simulation_settings() -> SimulationSettings {
    SimulationSettings::inherited()
}

fn inherited_product_settings() -> ProductSettings {
    ProductSettings::inherited()
}

fn inherited_delivery_settings() -> DeliverySettings {
    DeliverySettings::inherited()
}

/// Internal hierarchical representation of implementation decisions.
///
/// Resolution follows the plan exactly: a supplied leaf overrides its group,
/// and a supplied group default overrides `implementation_decisions.default`.
/// `None` denotes an unspecified level. The checkbox state of a parent is an
/// aggregate of effective descendant leaf values; it is not an independent
/// thirteenth-or-later decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImplementationDecisionSettings {
    /// Top-level fallback. Defaults to `ask` when omitted.
    #[serde(default)]
    pub default: DecisionValue,
    #[serde(default = "inherited_scientific_validation_settings")]
    pub scientific_validation: ScientificValidationSettings,
    #[serde(default = "inherited_backend_settings")]
    pub backend: BackendSettings,
    #[serde(default = "inherited_simulation_settings")]
    pub simulation: SimulationSettings,
    #[serde(default = "inherited_product_settings")]
    pub product: ProductSettings,
    #[serde(default = "inherited_delivery_settings")]
    pub delivery: DeliverySettings,
}

impl ImplementationDecisionSettings {
    /// Sparse settings with root default `ask` and no supplied group or leaf
    /// overrides.
    pub fn inherited() -> Self {
        Self {
            default: DecisionValue::Ask,
            scientific_validation: ScientificValidationSettings::inherited(),
            backend: BackendSettings::inherited(),
            simulation: SimulationSettings::inherited(),
            product: ProductSettings::inherited(),
            delivery: DeliverySettings::inherited(),
        }
    }

    /// Explicit uniform settings at every level. With `Ask` this exactly
    /// matches the illustrative hierarchy in the implementation plan.
    pub fn explicit_uniform(value: DecisionValue) -> Self {
        Self {
            default: value,
            scientific_validation: ScientificValidationSettings::explicit(value),
            backend: BackendSettings::explicit(value),
            simulation: SimulationSettings::explicit(value),
            product: ProductSettings::explicit(value),
            delivery: DeliverySettings::explicit(value),
        }
    }

    /// Serialize these settings under the exact `implementation_decisions` key.
    /// Sparse inheritance information is preserved.
    pub fn to_document(&self) -> ImplementationDecisionSettingsDocument {
        ImplementationDecisionSettingsDocument {
            implementation_decisions: self.clone(),
        }
    }

    /// Serialize a canonical document in which every group default and leaf is
    /// explicit. This is the safest form for saving checkbox selections because
    /// effective individual values do not depend on future edits to defaults.
    pub fn canonical_document(&self) -> ImplementationDecisionSettingsDocument {
        self.canonicalized().to_document()
    }

    /// Return a copy with every missing group default and leaf filled in with
    /// its currently effective inherited value.
    pub fn canonicalized(&self) -> Self {
        let mut result = self.clone();
        for group in GroupId::ALL {
            let group_value = result.effective_group_default(group);
            result.set_group_default(group, Some(group_value));
            for &leaf in group.leaves() {
                if result.leaf_override(leaf).is_none() {
                    result.set_leaf_override(leaf, Some(group_value));
                }
            }
        }
        result
    }

    /// Supplied group default, if any.
    pub fn group_default(&self, group: GroupId) -> Option<DecisionValue> {
        match group {
            GroupId::ScientificValidation => self.scientific_validation.default,
            GroupId::Backend => self.backend.default,
            GroupId::Simulation => self.simulation.default,
            GroupId::Product => self.product.default,
            GroupId::Delivery => self.delivery.default,
        }
    }

    /// Set or clear the supplied group default. Clearing restores inheritance
    /// from the top-level default; it does not alter leaf overrides.
    pub fn set_group_default(&mut self, group: GroupId, value: Option<DecisionValue>) {
        match group {
            GroupId::ScientificValidation => self.scientific_validation.default = value,
            GroupId::Backend => self.backend.default = value,
            GroupId::Simulation => self.simulation.default = value,
            GroupId::Product => self.product.default = value,
            GroupId::Delivery => self.delivery.default = value,
        }
    }

    /// Effective group fallback after applying top-level inheritance.
    pub fn effective_group_default(&self, group: GroupId) -> DecisionValue {
        self.group_default(group).unwrap_or(self.default)
    }

    /// Supplied leaf value, if any. `None` means the leaf inherits its group.
    pub fn leaf_override(&self, leaf: LeafId) -> Option<DecisionValue> {
        match leaf {
            LeafId::ReferenceSources => self.scientific_validation.reference_sources,
            LeafId::ReferenceTolerances => self.scientific_validation.reference_tolerances,
            LeafId::ValidationCoverageChanges => {
                self.scientific_validation.validation_coverage_changes
            }
            LeafId::FeasibilityComparison => self.backend.feasibility_comparison,
            LeafId::BackendSelection => self.backend.backend_selection,
            LeafId::BackendConfiguration => self.backend.backend_configuration,
            LeafId::IntegratorDetails => self.simulation.integrator_details,
            LeafId::UnsupportedStateBehavior => self.simulation.unsupported_state_behavior,
            LeafId::ManualInterventionDetails => self.simulation.manual_intervention_details,
            LeafId::AccessibilityTarget => self.product.accessibility_target,
            LeafId::UnspecifiedInteractions => self.product.unspecified_interactions,
            LeafId::PlatformVerification => self.delivery.platform_verification,
            LeafId::ReleaseScope => self.delivery.release_scope,
        }
    }

    fn leaf_override_mut(&mut self, leaf: LeafId) -> &mut Option<DecisionValue> {
        match leaf {
            LeafId::ReferenceSources => &mut self.scientific_validation.reference_sources,
            LeafId::ReferenceTolerances => &mut self.scientific_validation.reference_tolerances,
            LeafId::ValidationCoverageChanges => {
                &mut self.scientific_validation.validation_coverage_changes
            }
            LeafId::FeasibilityComparison => &mut self.backend.feasibility_comparison,
            LeafId::BackendSelection => &mut self.backend.backend_selection,
            LeafId::BackendConfiguration => &mut self.backend.backend_configuration,
            LeafId::IntegratorDetails => &mut self.simulation.integrator_details,
            LeafId::UnsupportedStateBehavior => &mut self.simulation.unsupported_state_behavior,
            LeafId::ManualInterventionDetails => &mut self.simulation.manual_intervention_details,
            LeafId::AccessibilityTarget => &mut self.product.accessibility_target,
            LeafId::UnspecifiedInteractions => &mut self.product.unspecified_interactions,
            LeafId::PlatformVerification => &mut self.delivery.platform_verification,
            LeafId::ReleaseScope => &mut self.delivery.release_scope,
        }
    }

    /// Set or clear a leaf override. Clearing restores group inheritance.
    pub fn set_leaf_override(&mut self, leaf: LeafId, value: Option<DecisionValue>) {
        *self.leaf_override_mut(leaf) = value;
    }

    /// Set an individual leaf checkbox selection.
    pub fn set_leaf(&mut self, leaf: LeafId, value: DecisionValue) {
        self.set_leaf_override(leaf, Some(value));
    }

    /// Resolve a leaf using leaf-over-group-over-root precedence.
    pub fn effective_leaf(&self, leaf: LeafId) -> DecisionValue {
        self.leaf_override(leaf)
            .or_else(|| self.group_default(leaf.group()))
            .unwrap_or(self.default)
    }

    /// Effective owner-visible behavior for a leaf.
    pub fn effective_behavior(&self, leaf: LeafId) -> EffectiveBehavior {
        EffectiveBehavior::from_value(self.effective_leaf(leaf))
    }

    /// Aggregate checkbox state for a node. Leaves are never mixed; parents are
    /// mixed exactly when some effective descendants are `skip` and others `ask`.
    pub fn checkbox_state(&self, node: DecisionNodeId) -> CheckboxState {
        match node {
            DecisionNodeId::Leaf(leaf) => CheckboxState::from_value(self.effective_leaf(leaf)),
            DecisionNodeId::Group(group) => {
                aggregate_values(group.leaves().iter().map(|&leaf| self.effective_leaf(leaf)))
            }
            DecisionNodeId::Root => {
                aggregate_values(LeafId::ALL.iter().map(|&leaf| self.effective_leaf(leaf)))
            }
        }
    }

    /// Toggle a checkbox using the required semantics and return the new target
    /// policy. An unchecked or mixed node targets `skip`; a fully checked node
    /// targets `ask`. Parent targets are written to every descendant leaf, so
    /// one click checks or unchecks the complete subtree.
    pub fn toggle_node(&mut self, node: DecisionNodeId) -> DecisionValue {
        let target = self.checkbox_state(node).toggle_target();
        match node {
            DecisionNodeId::Leaf(leaf) => self.set_leaf(leaf, target),
            DecisionNodeId::Group(group) => self.set_group_uniform(group, target),
            DecisionNodeId::Root => self.set_all_uniform(target),
        }
        target
    }

    /// Set a group default and every leaf in that group explicitly.
    pub fn set_group_uniform(&mut self, group: GroupId, value: DecisionValue) {
        match group {
            GroupId::ScientificValidation => {
                self.scientific_validation = ScientificValidationSettings::explicit(value)
            }
            GroupId::Backend => self.backend = BackendSettings::explicit(value),
            GroupId::Simulation => self.simulation = SimulationSettings::explicit(value),
            GroupId::Product => self.product = ProductSettings::explicit(value),
            GroupId::Delivery => self.delivery = DeliverySettings::explicit(value),
        }
    }

    /// Set the root default, all group defaults, and all leaves explicitly.
    pub fn set_all_uniform(&mut self, value: DecisionValue) {
        *self = Self::explicit_uniform(value);
    }

    /// Preview the effective behavior represented by these settings. No leaf is
    /// marked as changed because there is no applied baseline in this method.
    pub fn behavior_preview(&self) -> EffectiveBehaviorPreview {
        EffectiveBehaviorPreview::comparing(self, self)
    }
}

impl Default for ImplementationDecisionSettings {
    /// Default settings are explicit `ask` at every level, as shown in the
    /// implementation plan's illustrative internal YAML.
    fn default() -> Self {
        Self::explicit_uniform(DecisionValue::Ask)
    }
}

/// Top-level serde document using the exact internal root key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImplementationDecisionSettingsDocument {
    pub implementation_decisions: ImplementationDecisionSettings,
}

fn aggregate_values(values: impl IntoIterator<Item = DecisionValue>) -> CheckboxState {
    let mut saw_ask = false;
    let mut saw_skip = false;
    for value in values {
        match value {
            DecisionValue::Ask => saw_ask = true,
            DecisionValue::Skip => saw_skip = true,
        }
    }

    match (saw_ask, saw_skip) {
        (true, true) => CheckboxState::Mixed,
        (false, true) => CheckboxState::Checked,
        _ => CheckboxState::Unchecked,
    }
}

/// Aggregate or leaf checkbox state exposed to a UI/accessibility adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CheckboxState {
    /// Every effective descendant is `ask`; the checkbox is unchecked.
    Unchecked,
    /// Every effective descendant is `skip`; the checkbox is checked.
    Checked,
    /// Some effective descendants are `ask` and some are `skip`.
    Mixed,
}

impl CheckboxState {
    /// State for a binary leaf value.
    pub const fn from_value(value: DecisionValue) -> Self {
        match value {
            DecisionValue::Ask => Self::Unchecked,
            DecisionValue::Skip => Self::Checked,
        }
    }

    /// Accessible value text. The mixed wording intentionally uses the common
    /// assistive-technology term rather than pretending the parent is a leaf.
    pub fn value_text(self) -> String {
        match self {
            Self::Unchecked => tr("settings-checkbox-value-unchecked-ask"),
            Self::Checked => tr("settings-checkbox-value-checked-skip"),
            Self::Mixed => tr("settings-checkbox-value-mixed"),
        }
    }

    /// Target policy when the checkbox is clicked or Space is pressed.
    /// Mixed parents target checked/`skip`, as required.
    pub const fn toggle_target(self) -> DecisionValue {
        match self {
            Self::Checked => DecisionValue::Ask,
            Self::Unchecked | Self::Mixed => DecisionValue::Skip,
        }
    }
}

/// Accessibility information for one tree checkbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessibilityInfo {
    pub node: DecisionNodeId,
    /// Exact machine identifier (`reference_sources`, `backend`, ...).
    pub identifier: &'static str,
    /// Short non-empty localized accessible label.
    pub label: String,
    pub state: CheckboxState,
    /// Localized state text suitable for an accessibility-value or description.
    pub value_text: String,
    /// Live-region announcement, including explicit mixed-state wording.
    pub announcement: String,
}

/// Construct backend-independent accessibility text for a node in the supplied
/// settings. UI adapters should expose `label` as the accessible name,
/// `value_text` as the checkbox state, and `announcement` in a polite live
/// region when focus or state changes.
pub fn accessibility_info(
    settings: &ImplementationDecisionSettings,
    node: DecisionNodeId,
) -> AccessibilityInfo {
    let state = settings.checkbox_state(node);
    let label = node.label();
    let label_args = crate::i18n_args!("label" => label.clone());
    let announcement = match (state, node) {
        (CheckboxState::Mixed, _) => {
            tr_args("settings-accessibility-mixed-announcement", &label_args)
        }
        (CheckboxState::Checked, DecisionNodeId::Leaf(leaf)) => {
            let args = crate::i18n_args!(
                "label" => label.clone(),
                "skip-consequence" => leaf.spec().skip_consequence(),
            );
            tr_args("settings-accessibility-leaf-checked-announcement", &args)
        }
        (CheckboxState::Checked, _) => tr_args(
            "settings-accessibility-parent-checked-announcement",
            &label_args,
        ),
        (CheckboxState::Unchecked, DecisionNodeId::Leaf(_)) => tr_args(
            "settings-accessibility-leaf-unchecked-announcement",
            &label_args,
        ),
        (CheckboxState::Unchecked, _) => tr_args(
            "settings-accessibility-parent-unchecked-announcement",
            &label_args,
        ),
    };

    AccessibilityInfo {
        node,
        identifier: node.key(),
        label,
        state,
        value_text: state.value_text(),
        announcement,
    }
}

/// Effective behavior categories; there is no behavior that silently invents
/// scientific, backend, product, or delivery decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectiveBehavior {
    /// Ask the owner at the relevant point.
    AskOwner,
    /// Suppress the question and report or enforce blocked dependent work.
    SkipAndBlockDependentWork,
}

impl EffectiveBehavior {
    pub const fn from_value(value: DecisionValue) -> Self {
        match value {
            DecisionValue::Ask => Self::AskOwner,
            DecisionValue::Skip => Self::SkipAndBlockDependentWork,
        }
    }
}

/// Effective behavior for one leaf in a preview.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafEffectiveBehavior {
    pub leaf: LeafId,
    pub selection: DecisionValue,
    pub behavior: EffectiveBehavior,
    /// Localized owner-facing effect of the draft value. For `skip`, this is
    /// the leaf's specific blocked-work consequence, not a substitute default.
    pub effect_summary: String,
    /// Whether the draft effective leaf differs from the applied settings.
    pub changed_from_applied: bool,
}

/// Preview of what the draft will do if the owner applies it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveBehaviorPreview {
    /// Required concise localized explanation of skip semantics.
    pub explanation: String,
    pub has_unapplied_changes: bool,
    pub entries: Vec<LeafEffectiveBehavior>,
}

impl EffectiveBehaviorPreview {
    /// Compare draft settings against the currently applied settings.
    pub fn comparing(
        draft: &ImplementationDecisionSettings,
        applied: &ImplementationDecisionSettings,
    ) -> Self {
        let entries = LeafId::ALL
            .iter()
            .map(|&leaf| {
                let selection = draft.effective_leaf(leaf);
                let effect_summary = match selection {
                    DecisionValue::Ask => ask_effect_summary(),
                    DecisionValue::Skip => leaf.spec().skip_consequence(),
                };
                LeafEffectiveBehavior {
                    leaf,
                    selection,
                    behavior: EffectiveBehavior::from_value(selection),
                    effect_summary,
                    changed_from_applied: selection != applied.effective_leaf(leaf),
                }
            })
            .collect::<Vec<_>>();
        let has_unapplied_changes = entries.iter().any(|entry| entry.changed_from_applied);

        Self {
            explanation: skip_blocks_dependent_work_explanation(),
            has_unapplied_changes,
            entries,
        }
    }

    /// Number of leaves whose effective behavior differs from the baseline.
    pub fn changed_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.changed_from_applied)
            .count()
    }
}

/// Expansion state for the root and groups. It is deliberately orthogonal to
/// checkbox values: mutating these booleans can never mutate decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpansionState {
    pub implementation_decisions: bool,
    pub scientific_validation: bool,
    pub backend: bool,
    pub simulation: bool,
    pub product: bool,
    pub delivery: bool,
}

impl ExpansionState {
    pub const fn all_expanded() -> Self {
        Self {
            implementation_decisions: true,
            scientific_validation: true,
            backend: true,
            simulation: true,
            product: true,
            delivery: true,
        }
    }

    pub const fn all_collapsed() -> Self {
        Self {
            implementation_decisions: false,
            scientific_validation: false,
            backend: false,
            simulation: false,
            product: false,
            delivery: false,
        }
    }

    /// Whether a parent node is expanded. Leaves always report false.
    pub fn is_expanded(&self, node: DecisionNodeId) -> bool {
        match node {
            DecisionNodeId::Root => self.implementation_decisions,
            DecisionNodeId::Group(GroupId::ScientificValidation) => self.scientific_validation,
            DecisionNodeId::Group(GroupId::Backend) => self.backend,
            DecisionNodeId::Group(GroupId::Simulation) => self.simulation,
            DecisionNodeId::Group(GroupId::Product) => self.product,
            DecisionNodeId::Group(GroupId::Delivery) => self.delivery,
            DecisionNodeId::Leaf(_) => false,
        }
    }

    /// Set a parent expansion value. Returns whether it changed. Leaf nodes are
    /// ignored and therefore cannot affect decisions or expansion.
    pub fn set_expanded(&mut self, node: DecisionNodeId, expanded: bool) -> bool {
        let field = match node {
            DecisionNodeId::Root => &mut self.implementation_decisions,
            DecisionNodeId::Group(GroupId::ScientificValidation) => &mut self.scientific_validation,
            DecisionNodeId::Group(GroupId::Backend) => &mut self.backend,
            DecisionNodeId::Group(GroupId::Simulation) => &mut self.simulation,
            DecisionNodeId::Group(GroupId::Product) => &mut self.product,
            DecisionNodeId::Group(GroupId::Delivery) => &mut self.delivery,
            DecisionNodeId::Leaf(_) => return false,
        };
        let changed = *field != expanded;
        *field = expanded;
        changed
    }

    /// Toggle a parent expansion value. Returns false for leaves.
    pub fn toggle_expanded(&mut self, node: DecisionNodeId) -> bool {
        if !node.is_parent() {
            return false;
        }
        let expanded = !self.is_expanded(node);
        self.set_expanded(node, expanded)
    }
}

impl Default for ExpansionState {
    fn default() -> Self {
        Self::all_expanded()
    }
}

/// Keyboard input understood by the settings state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SettingsKey {
    /// Toggle the focused checkbox. Parents use the same all-descendant and
    /// mixed-state semantics as pointer activation.
    Space,
    ArrowDown,
    ArrowUp,
    ArrowRight,
    ArrowLeft,
}

/// Pure input events for the settings state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsEvent {
    /// Pointer or programmatic checkbox activation.
    ToggleNode(DecisionNodeId),
    /// Keyboard input while the tree has focus.
    KeyPressed(SettingsKey),
    /// Move keyboard focus. `None` represents no focused row.
    FocusNode(Option<DecisionNodeId>),
    /// Expand or collapse a parent without changing any checkbox value.
    SetExpanded {
        node: DecisionNodeId,
        expanded: bool,
    },
    /// Toggle expansion of a parent without changing any checkbox value.
    ToggleExpanded(DecisionNodeId),
    /// Commit the draft to the applied settings.
    Apply,
    /// Discard unapplied draft edits.
    ResetDraft,
}

/// Complete backend-independent editing state.
///
/// `draft` is what checkbox events mutate and what previews describe. `applied`
/// remains unchanged until the `Apply` event or [`Self::apply`] method is used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplementationDecisionSettingsState {
    applied: ImplementationDecisionSettings,
    draft: ImplementationDecisionSettings,
    expansion: ExpansionState,
    focus: Option<DecisionNodeId>,
}

impl ImplementationDecisionSettingsState {
    /// Create editing state with initially identical applied and draft values,
    /// all groups expanded, and focus on the top-level checkbox.
    pub fn new(settings: ImplementationDecisionSettings) -> Self {
        Self {
            applied: settings.clone(),
            draft: settings,
            expansion: ExpansionState::default(),
            focus: Some(DecisionNodeId::Root),
        }
    }

    /// Restore editing state from a saved serde document.
    pub fn restore(document: ImplementationDecisionSettingsDocument) -> Self {
        Self::new(document.implementation_decisions)
    }

    /// Applied settings, which are the only settings consumers should use for
    /// implementation behavior.
    pub fn applied(&self) -> &ImplementationDecisionSettings {
        &self.applied
    }

    /// Unapplied draft settings shown in the checkbox tree and preview.
    pub fn draft(&self) -> &ImplementationDecisionSettings {
        &self.draft
    }

    /// Expansion state, independent of checkbox values.
    pub fn expansion(&self) -> ExpansionState {
        self.expansion
    }

    /// Focused tree node, if any.
    pub fn focused_node(&self) -> Option<DecisionNodeId> {
        self.focus
    }

    /// Visible rows in preorder. Children of collapsed parents are hidden.
    pub fn visible_nodes(&self) -> Vec<DecisionNodeId> {
        let mut nodes = vec![DecisionNodeId::Root];
        if !self.expansion.is_expanded(DecisionNodeId::Root) {
            return nodes;
        }

        for group in GroupId::ALL {
            let group_node = DecisionNodeId::Group(group);
            nodes.push(group_node);
            if self.expansion.is_expanded(group_node) {
                nodes.extend(
                    group
                        .leaves()
                        .iter()
                        .map(|&leaf| DecisionNodeId::Leaf(leaf)),
                );
            }
        }
        nodes
    }

    /// Leaves whose effective draft behavior differs from applied behavior.
    pub fn pending_changes(&self) -> Vec<LeafId> {
        LeafId::ALL
            .iter()
            .copied()
            .filter(|&leaf| self.draft.effective_leaf(leaf) != self.applied.effective_leaf(leaf))
            .collect()
    }

    /// Preview the effective behavior of the draft before applying it.
    pub fn preview_effective_behavior(&self) -> EffectiveBehaviorPreview {
        EffectiveBehaviorPreview::comparing(&self.draft, &self.applied)
    }

    /// Save canonical applied settings. Canonicalization makes each individual
    /// effective leaf selection explicit, so restoring it cannot be changed by
    /// inheritance from a later-edited parent default.
    pub fn saved_document(&self) -> ImplementationDecisionSettingsDocument {
        self.applied.canonical_document()
    }

    /// Commit the draft. Returns whether the complete serialized representation
    /// changed; use [`Self::preview_effective_behavior`] for behavior changes.
    pub fn apply(&mut self) -> bool {
        let changed = self.draft != self.applied;
        self.applied = self.draft.clone();
        changed
    }

    /// Discard draft edits and restore the applied settings.
    pub fn reset_draft(&mut self) -> bool {
        let changed = self.draft != self.applied;
        self.draft = self.applied.clone();
        changed
    }

    /// Apply one event through the pure transition function and return the
    /// announcement generated by that transition.
    pub fn reduce(&mut self, event: SettingsEvent) -> Option<String> {
        let (next, announcement) = transition(self.clone(), event);
        *self = next;
        announcement
    }
}

/// Pure state-machine transition: the output state and announcement depend only
/// on the input state and event. It performs no input/output, randomness, time
/// access, rendering, or backend interaction.
pub fn transition(
    mut state: ImplementationDecisionSettingsState,
    event: SettingsEvent,
) -> (ImplementationDecisionSettingsState, Option<String>) {
    let announcement = match event {
        SettingsEvent::ToggleNode(node) => toggle_node_transition(&mut state, node),
        SettingsEvent::KeyPressed(key) => key_transition(&mut state, key),
        SettingsEvent::FocusNode(focus) => focus_transition(&mut state, focus),
        SettingsEvent::SetExpanded { node, expanded } => {
            set_expanded_transition(&mut state, node, expanded)
        }
        SettingsEvent::ToggleExpanded(node) => {
            let expanded = !state.expansion.is_expanded(node);
            set_expanded_transition(&mut state, node, expanded)
        }
        SettingsEvent::Apply => apply_transition(&mut state),
        SettingsEvent::ResetDraft => reset_transition(&mut state),
    };
    (state, announcement)
}

fn toggle_node_transition(
    state: &mut ImplementationDecisionSettingsState,
    node: DecisionNodeId,
) -> Option<String> {
    let target = state.draft.toggle_node(node);
    let args = crate::i18n_args!("label" => node.label());
    let announcement = match (target, node.is_parent()) {
        (DecisionValue::Skip, true) => tr_args("settings-toggle-parent-skip-announcement", &args),
        (DecisionValue::Skip, false) => tr_args("settings-toggle-leaf-skip-announcement", &args),
        (DecisionValue::Ask, true) => tr_args("settings-toggle-parent-ask-announcement", &args),
        (DecisionValue::Ask, false) => tr_args("settings-toggle-leaf-ask-announcement", &args),
    };
    Some(announcement)
}

fn focus_transition(
    state: &mut ImplementationDecisionSettingsState,
    focus: Option<DecisionNodeId>,
) -> Option<String> {
    state.focus = focus;
    focus.map(|node| accessibility_info(&state.draft, node).announcement)
}

fn set_expanded_transition(
    state: &mut ImplementationDecisionSettingsState,
    node: DecisionNodeId,
    expanded: bool,
) -> Option<String> {
    if !node.is_parent() || state.expansion.is_expanded(node) == expanded {
        return None;
    }

    state.expansion.set_expanded(node, expanded);
    if !expanded
        && let Some(focus) = state.focus
        && focus != node
        && is_descendant(focus, node)
    {
        state.focus = Some(node);
    }

    let args = crate::i18n_args!("label" => node.label());
    let announcement = if expanded {
        tr_args("settings-expansion-expanded-announcement", &args)
    } else {
        tr_args("settings-expansion-collapsed-announcement", &args)
    };
    Some(announcement)
}

fn apply_transition(state: &mut ImplementationDecisionSettingsState) -> Option<String> {
    let preview = state.preview_effective_behavior();
    let changed = state.apply();
    if changed {
        let args = crate::i18n_args!("count" => preview.changed_count());
        Some(tr_args("settings-apply-changed-announcement", &args))
    } else {
        Some(tr("settings-apply-unchanged-announcement"))
    }
}

fn reset_transition(state: &mut ImplementationDecisionSettingsState) -> Option<String> {
    if state.reset_draft() {
        Some(tr("settings-reset-discarded-announcement"))
    } else {
        None
    }
}

fn key_transition(
    state: &mut ImplementationDecisionSettingsState,
    key: SettingsKey,
) -> Option<String> {
    match key {
        SettingsKey::Space => {
            let focus = state.focus?;
            toggle_node_transition(state, focus)
        }
        SettingsKey::ArrowDown => move_focus(state, true),
        SettingsKey::ArrowUp => move_focus(state, false),
        SettingsKey::ArrowRight => arrow_right_transition(state),
        SettingsKey::ArrowLeft => arrow_left_transition(state),
    }
}

fn move_focus(state: &mut ImplementationDecisionSettingsState, forward: bool) -> Option<String> {
    let visible = state.visible_nodes();
    if visible.is_empty() {
        return None;
    }

    let current = state
        .focus
        .and_then(|focus| visible.iter().position(|&node| node == focus));
    let next = match (current, forward) {
        (Some(index), true) if index + 1 < visible.len() => index + 1,
        (Some(index), false) if index > 0 => index - 1,
        (None, _) => 0,
        _ => return None,
    };

    state.focus = Some(visible[next]);
    Some(accessibility_info(&state.draft, visible[next]).announcement)
}

fn arrow_right_transition(state: &mut ImplementationDecisionSettingsState) -> Option<String> {
    let focus = state.focus?;
    if !focus.is_parent() {
        return None;
    }
    if !state.expansion.is_expanded(focus) {
        return set_expanded_transition(state, focus, true);
    }

    let first_child = *focus.children().first()?;
    state.focus = Some(first_child);
    Some(accessibility_info(&state.draft, first_child).announcement)
}

fn arrow_left_transition(state: &mut ImplementationDecisionSettingsState) -> Option<String> {
    let focus = state.focus?;
    if focus.is_parent() && state.expansion.is_expanded(focus) {
        return set_expanded_transition(state, focus, false);
    }

    let parent = focus.parent()?;
    state.focus = Some(parent);
    Some(accessibility_info(&state.draft, parent).announcement)
}

fn is_descendant(node: DecisionNodeId, ancestor: DecisionNodeId) -> bool {
    let mut parent = node.parent();
    while let Some(candidate) = parent {
        if candidate == ancestor {
            return true;
        }
        parent = candidate.parent();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf_settings(settings: &ImplementationDecisionSettings) -> Vec<DecisionValue> {
        LeafId::ALL
            .iter()
            .map(|&leaf| settings.effective_leaf(leaf))
            .collect()
    }

    #[test]
    fn all_dynamic_localization_keys_resolve_to_nonempty_text() {
        let assert_resolves = |text: String, context: String| {
            assert!(!text.is_empty(), "{context} must not be empty");
            assert!(
                !text.starts_with("⟦missing i18n key:"),
                "{context} resolved to a missing-key fallback: {text}"
            );
            assert!(
                !text.starts_with("⟦broken i18n message:"),
                "{context} resolved to a broken-message fallback: {text}"
            );
        };

        assert_resolves(
            skip_blocks_dependent_work_explanation(),
            "skip explanation".to_owned(),
        );
        assert_resolves(ask_effect_summary(), "ask effect summary".to_owned());
        assert_resolves(DecisionNodeId::Root.label(), "root label".to_owned());
        for group in GroupId::ALL {
            assert_resolves(
                group.spec().label(),
                format!("group label for {}", group.as_str()),
            );
        }
        for leaf in LeafId::ALL {
            let spec = leaf.spec();
            assert_resolves(spec.label(), format!("leaf label for {}", leaf.as_str()));
            assert_resolves(
                spec.decision(),
                format!("decision subject for {}", leaf.as_str()),
            );
            assert_resolves(
                spec.skip_consequence(),
                format!("skip consequence for {}", leaf.as_str()),
            );
        }
        for state in [
            CheckboxState::Unchecked,
            CheckboxState::Checked,
            CheckboxState::Mixed,
        ] {
            assert_resolves(state.value_text(), format!("checkbox state {state:?}"));
        }
    }

    #[test]
    fn hierarchy_matches_plan_exactly() {
        assert_eq!(
            GroupId::ALL
                .iter()
                .map(|group| group.as_str())
                .collect::<Vec<_>>(),
            [
                "scientific_validation",
                "backend",
                "simulation",
                "product",
                "delivery",
            ]
        );
        assert_eq!(
            LeafId::ALL
                .iter()
                .map(|leaf| leaf.as_str())
                .collect::<Vec<_>>(),
            [
                "reference_sources",
                "reference_tolerances",
                "validation_coverage_changes",
                "feasibility_comparison",
                "backend_selection",
                "backend_configuration",
                "integrator_details",
                "unsupported_state_behavior",
                "manual_intervention_details",
                "accessibility_target",
                "unspecified_interactions",
                "platform_verification",
                "release_scope",
            ]
        );
        assert_eq!(
            GroupId::ScientificValidation.leaves(),
            SCIENTIFIC_VALIDATION_LEAVES
        );
        assert_eq!(GroupId::Backend.leaves(), BACKEND_LEAVES);
        assert_eq!(GroupId::Simulation.leaves(), SIMULATION_LEAVES);
        assert_eq!(GroupId::Product.leaves(), PRODUCT_LEAVES);
        assert_eq!(GroupId::Delivery.leaves(), DELIVERY_LEAVES);

        let actual = hierarchy_entries()
            .iter()
            .map(|entry| {
                (
                    entry.node.key(),
                    entry.depth,
                    entry.parent.map(|parent| parent.key()),
                )
            })
            .collect::<Vec<_>>();
        let expected = vec![
            ("implementation_decisions", 0, None),
            ("scientific_validation", 1, Some("implementation_decisions")),
            ("reference_sources", 2, Some("scientific_validation")),
            ("reference_tolerances", 2, Some("scientific_validation")),
            (
                "validation_coverage_changes",
                2,
                Some("scientific_validation"),
            ),
            ("backend", 1, Some("implementation_decisions")),
            ("feasibility_comparison", 2, Some("backend")),
            ("backend_selection", 2, Some("backend")),
            ("backend_configuration", 2, Some("backend")),
            ("simulation", 1, Some("implementation_decisions")),
            ("integrator_details", 2, Some("simulation")),
            ("unsupported_state_behavior", 2, Some("simulation")),
            ("manual_intervention_details", 2, Some("simulation")),
            ("product", 1, Some("implementation_decisions")),
            ("accessibility_target", 2, Some("product")),
            ("unspecified_interactions", 2, Some("product")),
            ("delivery", 1, Some("implementation_decisions")),
            ("platform_verification", 2, Some("delivery")),
            ("release_scope", 2, Some("delivery")),
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn parent_toggle_sets_all_descendants() {
        let mut settings = ImplementationDecisionSettings::default();
        assert!(
            leaf_settings(&settings)
                .iter()
                .all(|&value| value == DecisionValue::Ask)
        );

        let target = settings.toggle_node(DecisionNodeId::Group(GroupId::Backend));
        assert_eq!(target, DecisionValue::Skip);
        assert!(
            GroupId::Backend
                .leaves()
                .iter()
                .all(|&leaf| settings.effective_leaf(leaf) == DecisionValue::Skip)
        );
        assert_eq!(settings.backend.default, Some(DecisionValue::Skip));
        assert!(
            GroupId::ScientificValidation
                .leaves()
                .iter()
                .all(|&leaf| settings.effective_leaf(leaf) == DecisionValue::Ask)
        );

        let target = settings.toggle_node(DecisionNodeId::Group(GroupId::Backend));
        assert_eq!(target, DecisionValue::Ask);
        assert!(
            GroupId::Backend
                .leaves()
                .iter()
                .all(|&leaf| settings.effective_leaf(leaf) == DecisionValue::Ask)
        );

        let target = settings.toggle_node(DecisionNodeId::Root);
        assert_eq!(target, DecisionValue::Skip);
        assert!(
            leaf_settings(&settings)
                .iter()
                .all(|&value| value == DecisionValue::Skip)
        );
        assert_eq!(settings.default, DecisionValue::Skip);
        assert!(
            GroupId::ALL
                .iter()
                .all(|&group| settings.group_default(group) == Some(DecisionValue::Skip))
        );

        let target = settings.toggle_node(DecisionNodeId::Root);
        assert_eq!(target, DecisionValue::Ask);
        assert!(
            leaf_settings(&settings)
                .iter()
                .all(|&value| value == DecisionValue::Ask)
        );
    }

    #[test]
    fn indeterminate_parent_and_click_checks_all_descendants() {
        let mut settings = ImplementationDecisionSettings::default();
        settings.set_leaf(LeafId::ReferenceSources, DecisionValue::Skip);

        assert_eq!(
            settings.checkbox_state(DecisionNodeId::Group(GroupId::ScientificValidation)),
            CheckboxState::Mixed
        );
        assert_eq!(
            settings.checkbox_state(DecisionNodeId::Root),
            CheckboxState::Mixed
        );
        assert_eq!(
            settings.checkbox_state(DecisionNodeId::Group(GroupId::Backend)),
            CheckboxState::Unchecked
        );

        let target = settings.toggle_node(DecisionNodeId::Group(GroupId::ScientificValidation));
        assert_eq!(target, DecisionValue::Skip);
        assert!(
            GroupId::ScientificValidation
                .leaves()
                .iter()
                .all(|&leaf| settings.effective_leaf(leaf) == DecisionValue::Skip)
        );
        assert_eq!(
            settings.checkbox_state(DecisionNodeId::Group(GroupId::ScientificValidation)),
            CheckboxState::Checked
        );

        settings.set_leaf(LeafId::ReferenceSources, DecisionValue::Ask);
        assert_eq!(
            settings.checkbox_state(DecisionNodeId::Root),
            CheckboxState::Mixed
        );
        let target = settings.toggle_node(DecisionNodeId::Root);
        assert_eq!(target, DecisionValue::Skip);
        assert!(
            leaf_settings(&settings)
                .iter()
                .all(|&value| value == DecisionValue::Skip)
        );
    }

    #[test]
    fn expand_and_collapse_are_independent_of_values() {
        let mut settings = ImplementationDecisionSettings::default();
        settings.set_leaf(LeafId::BackendSelection, DecisionValue::Skip);
        let mut state = ImplementationDecisionSettingsState::new(settings);
        let before = state.draft().clone();

        let announcement = state.reduce(SettingsEvent::SetExpanded {
            node: DecisionNodeId::Root,
            expanded: false,
        });
        assert!(announcement.is_some());
        assert!(!state.expansion().is_expanded(DecisionNodeId::Root));
        assert_eq!(state.visible_nodes(), vec![DecisionNodeId::Root]);
        assert_eq!(state.draft(), &before);

        let announcement = state.reduce(SettingsEvent::ToggleExpanded(DecisionNodeId::Root));
        assert!(announcement.is_some());
        assert!(state.expansion().is_expanded(DecisionNodeId::Root));
        assert_eq!(state.draft(), &before);
        assert_eq!(
            state.draft().effective_leaf(LeafId::BackendSelection),
            DecisionValue::Skip
        );

        let unchanged = state.reduce(SettingsEvent::SetExpanded {
            node: DecisionNodeId::Leaf(LeafId::BackendSelection),
            expanded: false,
        });
        assert!(unchanged.is_none());
        assert_eq!(state.draft(), &before);
    }

    #[test]
    fn space_key_toggles_focused_checkbox_through_pure_transition() {
        let before =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        let (after, announcement) = transition(
            before.clone(),
            SettingsEvent::KeyPressed(SettingsKey::Space),
        );
        assert!(announcement.is_some());
        assert!(
            leaf_settings(before.draft())
                .iter()
                .all(|&value| value == DecisionValue::Ask)
        );
        assert!(
            leaf_settings(after.draft())
                .iter()
                .all(|&value| value == DecisionValue::Skip)
        );

        let mut mixed = ImplementationDecisionSettings::default();
        mixed.set_leaf(LeafId::ReferenceSources, DecisionValue::Skip);
        let mut state = ImplementationDecisionSettingsState::new(mixed);
        state.reduce(SettingsEvent::FocusNode(Some(DecisionNodeId::Group(
            GroupId::ScientificValidation,
        ))));
        state.reduce(SettingsEvent::KeyPressed(SettingsKey::Space));
        assert!(
            GroupId::ScientificValidation
                .leaves()
                .iter()
                .all(|&leaf| state.draft().effective_leaf(leaf) == DecisionValue::Skip)
        );

        state.reduce(SettingsEvent::FocusNode(Some(DecisionNodeId::Leaf(
            LeafId::FeasibilityComparison,
        ))));
        state.reduce(SettingsEvent::KeyPressed(SettingsKey::Space));
        assert_eq!(
            state.draft().effective_leaf(LeafId::FeasibilityComparison),
            DecisionValue::Skip
        );
        assert_eq!(
            state.draft().effective_leaf(LeafId::BackendSelection),
            DecisionValue::Ask
        );
    }

    #[test]
    fn serde_round_trip_restores_individual_selections_and_exact_keys() {
        let mut settings = ImplementationDecisionSettings::default();
        settings.set_leaf(LeafId::ReferenceSources, DecisionValue::Skip);
        settings.set_leaf(LeafId::BackendSelection, DecisionValue::Skip);
        settings.set_leaf(LeafId::ReleaseScope, DecisionValue::Skip);

        let document = settings.canonical_document();
        let serialized = serde_json::to_string_pretty(&document).unwrap();
        for leaf in LeafId::ALL {
            let key = format!("\"{}\"", leaf.as_str());
            assert!(serialized.contains(&key), "missing serialized key {key}");
        }
        assert!(serialized.contains("\"implementation_decisions\""));
        assert!(serialized.contains("\"default\""));

        let restored: ImplementationDecisionSettingsDocument =
            serde_json::from_str(&serialized).unwrap();
        assert_eq!(restored, document);
        assert_eq!(
            restored
                .implementation_decisions
                .effective_leaf(LeafId::ReferenceSources),
            DecisionValue::Skip
        );
        assert_eq!(
            restored
                .implementation_decisions
                .effective_leaf(LeafId::ReferenceTolerances),
            DecisionValue::Ask
        );
        assert_eq!(
            restored
                .implementation_decisions
                .effective_leaf(LeafId::BackendSelection),
            DecisionValue::Skip
        );
        assert_eq!(
            restored
                .implementation_decisions
                .effective_leaf(LeafId::ReleaseScope),
            DecisionValue::Skip
        );

        let state = ImplementationDecisionSettingsState::new(settings);
        assert_eq!(state.saved_document(), document);
    }

    #[test]
    fn sparse_restore_uses_leaf_then_group_then_root_precedence() {
        let serialized = r#"
        {
          "implementation_decisions": {
            "default": "skip",
            "scientific_validation": {
              "default": "ask",
              "reference_sources": "skip"
            }
          }
        }
        "#;
        let restored: ImplementationDecisionSettingsDocument =
            serde_json::from_str(serialized).unwrap();
        let settings = &restored.implementation_decisions;

        assert_eq!(
            settings.effective_leaf(LeafId::ReferenceSources),
            DecisionValue::Skip,
            "leaf overrides group"
        );
        assert_eq!(
            settings.effective_leaf(LeafId::ReferenceTolerances),
            DecisionValue::Ask,
            "group overrides root"
        );
        assert_eq!(
            settings.effective_leaf(LeafId::FeasibilityComparison),
            DecisionValue::Skip,
            "missing group inherits root"
        );
        assert_eq!(
            settings.checkbox_state(DecisionNodeId::Root),
            CheckboxState::Mixed
        );
    }

    #[test]
    fn preview_shows_draft_effects_before_and_after_apply() {
        let mut state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        state.reduce(SettingsEvent::FocusNode(Some(DecisionNodeId::Leaf(
            LeafId::ReferenceSources,
        ))));
        state.reduce(SettingsEvent::KeyPressed(SettingsKey::Space));

        let preview = state.preview_effective_behavior();
        assert!(preview.has_unapplied_changes);
        assert_eq!(preview.changed_count(), 1);
        assert_eq!(
            preview.explanation,
            "Checking a box skips the decision request: dependent work remains blocked or unavailable rather than receiving a default, an invented decision, or permission to claim completion."
        );
        let entry = preview
            .entries
            .iter()
            .find(|entry| entry.leaf == LeafId::ReferenceSources)
            .unwrap();
        assert_eq!(entry.selection, DecisionValue::Skip);
        assert_eq!(entry.behavior, EffectiveBehavior::SkipAndBlockDependentWork);
        assert!(entry.changed_from_applied);
        assert_eq!(
            entry.effect_summary,
            LeafId::ReferenceSources.spec().skip_consequence()
        );
        assert!(entry.effect_summary.contains("must not be asserted"));
        assert_eq!(
            state.applied().effective_leaf(LeafId::ReferenceSources),
            DecisionValue::Ask,
            "preview must not mutate applied behavior"
        );

        let announcement = state.reduce(SettingsEvent::Apply).unwrap();
        assert!(announcement.contains("applied"));
        assert_eq!(
            state.applied().effective_leaf(LeafId::ReferenceSources),
            DecisionValue::Skip
        );
        assert!(!state.preview_effective_behavior().has_unapplied_changes);
        assert_eq!(state.preview_effective_behavior().changed_count(), 0);
    }

    #[test]
    fn accessibility_text_includes_labels_and_mixed_state() {
        let mut settings = ImplementationDecisionSettings::default();
        settings.set_leaf(LeafId::ValidationCoverageChanges, DecisionValue::Skip);

        let group_info = accessibility_info(
            &settings,
            DecisionNodeId::Group(GroupId::ScientificValidation),
        );
        assert_eq!(group_info.identifier, "scientific_validation");
        assert_eq!(group_info.label, "Scientific validation decisions");
        assert_eq!(group_info.state, CheckboxState::Mixed);
        assert_eq!(group_info.value_text, "mixed");
        assert!(group_info.announcement.contains("mixed"));
        assert!(group_info.announcement.contains("Some descendants"));
        assert!(
            group_info
                .announcement
                .contains("Press Space to check all descendants")
        );

        let leaf_info = accessibility_info(
            &settings,
            DecisionNodeId::Leaf(LeafId::ValidationCoverageChanges),
        );
        assert_eq!(leaf_info.identifier, "validation_coverage_changes");
        assert_eq!(leaf_info.label, "Validation coverage changes");
        assert_eq!(leaf_info.state, CheckboxState::Checked);
        assert!(leaf_info.announcement.contains("checked"));
        assert!(leaf_info.announcement.contains("skipped"));
        assert!(
            leaf_info
                .announcement
                .contains("do not silently add or remove")
        );
    }

    #[test]
    fn reset_draft_discards_only_unapplied_changes() {
        let mut state =
            ImplementationDecisionSettingsState::new(ImplementationDecisionSettings::default());
        state.reduce(SettingsEvent::ToggleNode(DecisionNodeId::Leaf(
            LeafId::PlatformVerification,
        )));
        assert_eq!(state.pending_changes(), vec![LeafId::PlatformVerification]);
        assert_eq!(
            state.applied().effective_leaf(LeafId::PlatformVerification),
            DecisionValue::Ask
        );

        let announcement = state.reduce(SettingsEvent::ResetDraft);
        assert!(announcement.is_some());
        assert!(state.pending_changes().is_empty());
        assert_eq!(
            state.draft().effective_leaf(LeafId::PlatformVerification),
            DecisionValue::Ask
        );
    }
}
